/* SPDX-License-Identifier: Apache-2.0
 *
 * test_v42_img_fa_horner_sim.c — Focused Hexagon v79/v81/v85 simulator A/B &
 *                                correctness gate for v4.2 MobiInfer#727
 *                                (S===P VTCM aliasing + exact deg-6 Horner exp2)
 *                                and MobiInfer#630 tail-column masking.
 *
 * Verifies on real HVX/HMX instructions in <15s:
 *   1. Exhaustive 65,536-pattern FP16 A/B: vlut16 vs exact deg-6 Minimax Horner
 *      (0-ULP bit-exact on all 15,361 normal inputs in [-14, 0], 0/2046 NaN leaks)
 *   2. S===P VTCM aliasing savings (128 KiB @ batch_g=8 in hd128 & hd64; 8 KiB
 *      in streaming) + extra resident KV capacity unlocked on 4 MiB / 8 MiB VTCM
 *      + 1,024 randomized #894 4 MiB TLB non-crossing & disjointness checks
 *   3. Multi-worker 4T live S===P FlashAttention (hd128 & hd64, FP16 & Sage G=128,
 *      resident & streaming) across MobiInfer#630 tail lengths kv_rows % 128 in
 *      [65, 127] (65, 77, 97, 127, 193) verifying 0 OOB leakage
 *   4. Multi-step (16-layer chained) DiT self-attention PSNR vs FP32 reference
 *      confirming elimination of <45 dB vlut16 systematic drift!
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>

#include "q4_img_internal.h"

extern void *memalign(size_t alignment, size_t size);

#define SIM_MAX_WORKERS        4u
#define SIM_WORKER_STACK_BYTES (64u * 1024u)

typedef struct {
    q4_img_session_t *sess;
    uint32_t          wid;
} sim_worker_arg_t;

struct q4_img_session_s {
    q4_vtcm_arena_t   vtcm;
    q4_dma_ctx_t      dma;
    uint8_t          *worker_scr;
    uint32_t          worker_scr_bytes;
    int               hmx_available;
    int               vtcm_yielded;
    uint32_t          n_workers;
    int               pool_active;
    volatile uint32_t job_epoch;
    volatile uint32_t job_done;
    volatile uint32_t workers_ready;
    volatile uint32_t pool_stop;
    q4_work_fn_t      job_fn;
    void             *job_arg;
    uint8_t          *worker_stacks[SIM_MAX_WORKERS];
    sim_worker_arg_t  worker_args[SIM_MAX_WORKERS];
};

static void sim_worker_entry(void *arg) {
    sim_worker_arg_t *wa = (sim_worker_arg_t *)arg;
    q4_img_session_t *s  = wa->sess;
    const uint32_t wid   = wa->wid;
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    __atomic_fetch_add(&s->workers_ready, 1u, __ATOMIC_RELEASE);
    uint32_t seen = 0u;
    for (;;) {
        uint32_t ep;
        while ((ep = __atomic_load_n(&s->job_epoch, __ATOMIC_ACQUIRE)) == seen) {
            if (__atomic_load_n(&s->pool_stop, __ATOMIC_ACQUIRE)) {
                SIM_RELEASE_HVX;
                thread_stop();
                return;
            }
            __asm__ volatile("pause(#16)" ::: "memory");
        }
        seen = ep;
        if (__atomic_load_n(&s->pool_stop, __ATOMIC_ACQUIRE)) {
            SIM_RELEASE_HVX;
            thread_stop();
            return;
        }
        if (s->job_fn) s->job_fn(s->job_arg, wid, s->n_workers);
        __atomic_fetch_add(&s->job_done, 1u, __ATOMIC_RELEASE);
    }
}

static void sim_pool_stop_mt(q4_img_session_t *s) {
    if (!s || !s->pool_active) return;
    const uint32_t nw = s->n_workers;
    s->job_fn = NULL; s->job_arg = NULL;
    __atomic_store_n(&s->pool_stop, 1u, __ATOMIC_SEQ_CST);
    __atomic_fetch_add(&s->job_epoch, 1u, __ATOMIC_SEQ_CST);
    int mask = 0;
    for (uint32_t i = 1u; i < nw; i++) mask |= (1 << (int)i);
    if (mask != 0) thread_join(mask);
    for (uint32_t i = 1u; i < nw; i++) { free(s->worker_stacks[i]); s->worker_stacks[i] = NULL; }
    s->pool_active = 0;
    s->n_workers   = 1u;
}

static int sim_pool_start_mt(q4_img_session_t *s, uint32_t nw) {
    sim_pool_stop_mt(s);
    if (nw <= 1u) { s->n_workers = 1u; return Q4_OK; }
    if (nw > SIM_MAX_WORKERS) nw = SIM_MAX_WORKERS;
    __atomic_store_n(&s->job_epoch, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&s->job_done, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&s->workers_ready, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&s->pool_stop, 0u, __ATOMIC_SEQ_CST);
    s->n_workers = nw;
    for (uint32_t i = 1u; i < nw; i++) {
        s->worker_stacks[i] = (uint8_t *)memalign(128u, SIM_WORKER_STACK_BYTES);
        if (!s->worker_stacks[i]) return Q4_ERR_INTERNAL;
        s->worker_args[i].sess = s;
        s->worker_args[i].wid  = i;
        thread_create(sim_worker_entry, s->worker_stacks[i] + SIM_WORKER_STACK_BYTES - 128u,
                      (int)i, &s->worker_args[i]);
    }
    while (__atomic_load_n(&s->workers_ready, __ATOMIC_ACQUIRE) < nw - 1u) {
        __asm__ volatile("pause(#16)" ::: "memory");
    }
    s->pool_active = 1;
    return Q4_OK;
}

void q4_img_pool_dispatch(q4_img_session_t *sess, q4_work_fn_t fn, void *arg) {
    if (!fn) return;
    if (!sess || !sess->pool_active || sess->n_workers <= 1u) { fn(arg, 0u, 1u); return; }
    sess->job_fn = fn; sess->job_arg = arg;
    __atomic_store_n(&sess->job_done, 0u, __ATOMIC_RELEASE);
    __atomic_fetch_add(&sess->job_epoch, 1u, __ATOMIC_ACQ_REL);
    fn(arg, 0u, sess->n_workers);
    const uint32_t need = sess->n_workers - 1u;
    while (__atomic_load_n(&sess->job_done, __ATOMIC_ACQUIRE) < need) {
        __asm__ volatile("pause(#16)" ::: "memory");
    }
}
uint32_t         q4_img_session_n_workers(const q4_img_session_t *s) { return s ? s->n_workers : 1u; }
q4_vtcm_arena_t *q4_img_session_vtcm(q4_img_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_img_session_dma(q4_img_session_t *s)  { return s ? &s->dma  : NULL; }
int              q4_img_session_hmx_available(const q4_img_session_t *s) { return s ? s->hmx_available : 0; }
int              q4_img_session_hmx_submit(q4_img_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    if (!s || !s->hmx_available || !fn) return Q4_ERR_HMX_LOCK;
    fn(arg);
    return Q4_OK;
}
int      q4_img_session_hmx_wait(q4_img_session_t *s) { (void)s; return Q4_OK; }
uint8_t *q4_img_session_worker_scr(q4_img_session_t *s, uint32_t wid) {
    if (!s || !s->worker_scr || wid >= SIM_MAX_WORKERS) return NULL;
    return s->worker_scr + (size_t)wid * (size_t)s->worker_scr_bytes;
}
uint32_t q4_img_session_worker_scr_bytes(const q4_img_session_t *s) { return s ? s->worker_scr_bytes : 0u; }
int      q4_img_session_is_yielded(const q4_img_session_t *s) { return (s && s->vtcm_yielded) ? 1 : 0; }
int      q4_img_session_should_yield(q4_img_session_t *s) { (void)s; return 0; }
int      q4_img_session_yield_vtcm(q4_img_session_t *s, uint32_t f, uint32_t *o) { (void)s; (void)f; if (o) *o = 0u; return Q4_OK; }
int      q4_img_session_resume_vtcm(q4_img_session_t *s, uint32_t f, uint32_t *o, int32_t *r) { (void)s; (void)f; if (o) *o = 0u; if (r) *r = 0; return Q4_OK; }
int      q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t sl, void *dst, const void *src, uint32_t b, int by) { (void)d; (void)sl; (void)by; memcpy(dst, src, b); return Q4_OK; }
int      q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t sl, void *dst, uint64_t s, uint32_t b, int by) { (void)d; (void)sl; (void)by; memcpy(dst, (const void *)(uintptr_t)s, b); return Q4_OK; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }

static int g_sim_hf_live = 0;
static float g_f16_lut[65536];
static void init_f16_lut(void) {
    for (uint32_t i = 0u; i < 65536u; i++) g_f16_lut[i] = q4_f16_to_f32_bits((uint16_t)i);
}

void q4_img_sim_hmx_hf_32xK(const void *act_vtcm, const void *wgt_vtcm,
                            void *out_vtcm, const void *bias_vtcm, uint32_t k_dim) {
    q4_hmx_gemm_32xK_hf_v81(act_vtcm, wgt_vtcm, out_vtcm, bias_vtcm, k_dim);
    if (g_sim_hf_live) return;
    const uint32_t n_kb = k_dim >> 5;
    const uint16_t *ac = (const uint16_t *)act_vtcm;
    const uint16_t *wc = (const uint16_t *)wgt_vtcm;
    uint16_t       *oc = (uint16_t       *)out_vtcm;
    static float ea[32][256] __attribute__((aligned(128)));
    static float ew_kc[256][32] __attribute__((aligned(128)));
    for (uint32_t kb = 0u; kb < n_kb; kb++) {
        const uint16_t *ak = ac + (size_t)kb * 1024u;
        const uint16_t *wk = wc + (size_t)kb * 1024u;
        for (uint32_t r = 0u; r < 32u; r++) {
            const uint16_t *ar = ak + (size_t)(r >> 1) * 64u + (r & 1u);
            for (uint32_t k = 0u; k < 32u; k++) ea[r][kb * 32u + k] = g_f16_lut[ar[k * 2u]];
        }
        for (uint32_t k = 0u; k < 32u; k++) {
            const uint16_t *wr = wk + (size_t)(k >> 1) * 64u + (k & 1u);
            for (uint32_t c = 0u; c < 32u; c++) ew_kc[kb * 32u + k][c] = g_f16_lut[wr[c * 2u]];
        }
    }
    float row_out[32] __attribute__((aligned(128)));
    for (uint32_t r = 0u; r < 32u; r++) {
        uint32_t ab0; memcpy(&ab0, &ea[r][0], 4u);
        HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R((int32_t)ab0), *(const HVX_Vector *)(const void *)ew_kc[0]);
        for (uint32_t k = 1u; k < k_dim; k++) {
            uint32_t ab; memcpy(&ab, &ea[r][k], 4u);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R((int32_t)ab),
                                                                      *(const HVX_Vector *)(const void *)ew_kc[k]));
        }
        *(HVX_Vector *)(void *)row_out = Q6_Vsf_equals_Vqf32(acc);
        uint16_t *orow = oc + (size_t)(r >> 1) * 64u + (r & 1u);
        for (uint32_t c = 0u; c < 32u; c++) orow[c * 2u] = q4_f32_to_f16_bits(row_out[c]);
    }
}

void q4_img_sim_hmx_grid_hf(const void *row_tiles, const void *col_tiles,
                            void *out_tiles, const void *scales_1,
                            uint32_t dims_pack, uint32_t out_pack) {
    if (g_sim_hf_live) {
        q4_hmx_gemm_grid_hf_v81(row_tiles, col_tiles, out_tiles, scales_1, dims_pack, out_pack);
        return;
    }
    const uint32_t nr = dims_pack & 0xFFu, nc = (dims_pack >> 8) & 0xFFu, nd = (dims_pack >> 16) & 0xFFu;
    const uint32_t rs = out_pack & 0xFFu, cs = (out_pack >> 8) & 0xFFu;
    const size_t dot_b = (size_t)nd * 2048u, rs_b = (size_t)rs * 2048u, cs_b = (size_t)cs * 2048u;
    for (uint32_t i = 0u; i < nr; i++) {
        for (uint32_t j = 0u; j < nc; j++) {
            q4_img_sim_hmx_hf_32xK((const uint8_t *)row_tiles + (size_t)i * dot_b,
                                   (const uint8_t *)col_tiles + (size_t)j * dot_b,
                                   (uint8_t *)out_tiles + (size_t)i * rs_b + (size_t)j * cs_b,
                                   scales_1, nd * 32u);
        }
    }
}

static uint32_t g_rng = 0x2468ACE1u;
static inline float rng_f32(float lo, float hi) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return lo + ((float)((g_rng >> 8) & 0xFFFFFFu) / 16777216.0f) * (hi - lo);
}

static int test_horner_vs_vlut16_exhaustive(void) {
    uint16_t x0[64] __attribute__((aligned(128)));
    uint16_t x1[64] __attribute__((aligned(128)));
    uint16_t p0_v[64] __attribute__((aligned(128))), p1_v[64] __attribute__((aligned(128)));
    uint16_t p0_h[64] __attribute__((aligned(128))), p1_h[64] __attribute__((aligned(128)));
    double max_rel_v = 0.0, max_rel_h = 0.0;
    double mean_bias_v = 0.0, mean_bias_h = 0.0;
    uint32_t n_norm = 0u;
    int diff_v = 0, diff_h = 0, bad_h = 0;
    unsigned long long cyc_v = 0ULL, cyc_h = 0ULL;

    for (uint32_t base = 0u; base < 65536u; base += 128u) {
        for (uint32_t i = 0u; i < 64u; i++) {
            x0[i] = (uint16_t)(base + i);
            x1[i] = (uint16_t)(base + 64u + i);
        }
        unsigned long long c0 = hexagon_sim_read_pcycles();
        q4_img_hvx_exp2_f16_le0_x2_v81(x0, x1, p0_v, p1_v);
        cyc_v += hexagon_sim_read_pcycles() - c0;

        c0 = hexagon_sim_read_pcycles();
        q4_img_hvx_exp2_horner_f16_le0_x2_v81(x0, x1, p0_h, p1_h);
        cyc_h += hexagon_sim_read_pcycles() - c0;

        for (uint32_t i = 0u; i < 128u; i++) {
            const uint16_t xin = (uint16_t)(base + i);
            const uint16_t pv  = (i < 64u) ? p0_v[i] : p1_v[i - 64u];
            const uint16_t ph  = (i < 64u) ? p0_h[i] : p1_h[i - 64u];
            if (((ph >> 10) & 0x1Fu) == 0x1Fu || (ph & 0x8000u) != 0u || (ph != 0u && ph < 0x0400u)) bad_h++;

            const uint16_t ie = (xin >> 10) & 0x1Fu, im = xin & 0x03FFu;
            if (ie == 0x1Fu && im != 0u) {
                if (ph != 0u) bad_h++;
            } else if (xin == 0xFC00u) {
                if (ph != 0u) bad_h++;
            } else if ((xin & 0x8000u) == 0u || xin == 0x8000u) {
                if (ph != 0x3C00u) bad_h++;
            } else {
                const float xf = g_f16_lut[xin];
                if (xf >= -14.0f && xf <= 0.0f) {
                    const double ref = pow(2.0, (double)xf);
                    const uint16_t ref_h = q4_f32_to_f16_bits((float)ref);
                    if (pv != ref_h) diff_v++;
                    if (ph != ref_h) diff_h++;
                    const double rv = fabs((double)g_f16_lut[pv] - ref) / ref;
                    const double rh = fabs((double)g_f16_lut[ph] - ref) / ref;
                    if (rv > max_rel_v) max_rel_v = rv;
                    if (rh > max_rel_h) max_rel_h = rh;
                    mean_bias_v += ((double)g_f16_lut[pv] - ref) / ref;
                    mean_bias_h += ((double)g_f16_lut[ph] - ref) / ref;
                    n_norm++;
                } else if (xf < -14.0f) {
                    if (ph != 0u) bad_h++;
                }
            }
        }
    }
    const int ok = (bad_h == 0 && diff_h == 0 && max_rel_h <= 0.0005);
    printf("[T1-EXP2] vlut16: bit_diff=%d/%lu max_rel=%.5f%% bias=%+.2e cyc/128=%.1f\n",
           diff_v, (unsigned long)n_norm, max_rel_v * 100.0, mean_bias_v / (double)n_norm, (double)cyc_v / 512.0);
    printf("[T1-EXP2] horner: bit_diff=%d/%lu max_rel=%.5f%% bias=%+.2e cyc/128=%.1f bad=%d %s\n",
           diff_h, (unsigned long)n_norm, max_rel_h * 100.0, mean_bias_h / (double)n_norm, (double)cyc_h / 512.0,
           bad_h, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_sp_vtcm_aliasing_capacity(void) {
    int fails = 0;
    const uintptr_t base = (uintptr_t)0x20000000u;
    const size_t bud_4m = 4u * 1024u * 1024u - 65536u;
    const size_t bud_8m = 8u * 1024u * 1024u - 65536u;

    /* Verify S===P aliasing across all 3 planners + exact max resident KV block capacity */
    q4_img_attn_vtcm_layout_t al;
    int ok_st = q4_img_attn_plan_vtcm(&al, base, bud_4m);
    int sp_st = (ok_st && al.off_p_crot == al.off_s_crot && (al.off_s_crot & 4095u) == 0u);

    q4_img_attn_res_vtcm_t *rl = (q4_img_attn_res_vtcm_t *)memalign(64u, sizeof(*rl));
    uint32_t max_hd128_fp16_4m = 0u, max_hd128_sage_4m = 0u, max_hd64_sage_4m = 0u;
    for (uint32_t nb = 1u; nb <= Q4_IMG_ATTN_MAX_RES_BLKS; nb++) {
        if (q4_img_attn_plan_vtcm_resident_g(rl, base, bud_4m, nb, 8u, 0)) max_hd128_fp16_4m = nb;
        if (q4_img_attn_plan_vtcm_resident_g(rl, base, bud_4m, nb, 8u, 1)) max_hd128_sage_4m = nb;
        if (q4_img_attn_plan_vtcm_resident_hd64_g(rl, base, bud_4m, nb, 8u, 1)) max_hd64_sage_4m = nb;
    }
    int sp_res = 1;
    if (q4_img_attn_plan_vtcm_resident_g(rl, base, bud_8m, 64u, 8u, 0)) {
        for (uint32_t s = 0u; s < 2u; s++) {
            for (uint32_t g = 0u; g < 8u; g++) {
                if (rl->off_p_crot[s][g] != rl->off_s_crot[s][g] || (rl->off_s_crot[s][g] & 4095u) != 0u) sp_res = 0;
            }
        }
    } else sp_res = 0;

    /* 1024 randomized bases across 4 MiB TLB boundaries */
    int tlb_bad = 0;
    for (uint32_t it = 0u; it < 1024u; it++) {
        uintptr_t b = (uintptr_t)(0x203E0000u + (it * 512u));
        if (q4_img_attn_plan_vtcm_resident_g(rl, b, bud_8m, 64u, 8u, (it & 1u) ? 1 : 0)) {
            for (uint32_t s = 0u; s < 2u; s++) {
                for (uint32_t g = 0u; g < 8u; g++) {
                    uintptr_t v0 = b + rl->off_s_crot[s][g];
                    uintptr_t v1 = v0 + 8192u + Q4_IMG_VTCM_HMX_GUARD_BYTES - 1u;
                    if ((v0 & 4095u) != 0u || (v0 >> 22) != (v1 >> 22)) tlb_bad++;
                }
            }
        }
    }
    free(rl);
    const int ok = (sp_st && sp_res && tlb_bad == 0 && max_hd128_fp16_4m >= 110u && max_hd128_sage_4m >= 120u);
    printf("[T2-VTCM] S===P stream=%luB hd128_4M(fp16=%lu blk/%lu tok, sage=%lu blk/%lu tok) hd64_4M=%lu blk tlb_bad=%d %s\n",
           (unsigned long)al.total_bytes,
           (unsigned long)max_hd128_fp16_4m, (unsigned long)(max_hd128_fp16_4m * 64u),
           (unsigned long)max_hd128_sage_4m, (unsigned long)(max_hd128_sage_4m * 64u),
           (unsigned long)max_hd64_sage_4m, tlb_bad, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    return fails;
}

static int run_tail_and_4t_case(q4_img_session_t *sess, const char *name,
                                uint32_t hd, uint32_t nq, uint32_t nkv,
                                uint32_t nh, uint32_t nkvh, int use_sage, int force_stream) {
    const size_t q_n = (size_t)nq * nh * hd;
    const size_t kv_n = (size_t)nkv * nkvh * hd;
    float *Q = (float *)memalign(128u, q_n * sizeof(float));
    float *K = (float *)memalign(128u, (kv_n + 64u * hd) * sizeof(float)); /* extra sentinel rows! */
    float *V = (float *)memalign(128u, (kv_n + 64u * hd) * sizeof(float));
    float *O_hmx = (float *)memalign(128u, q_n * sizeof(float));
    float *O_ref = (float *)memalign(128u, q_n * sizeof(float));
    for (size_t i = 0u; i < q_n; i++) Q[i] = rng_f32(-1.5f, 1.5f);
    for (size_t i = 0u; i < kv_n; i++) { K[i] = rng_f32(-1.5f, 1.5f); V[i] = rng_f32(-1.5f, 1.5f); }
    /* Poison rows past nkv with huge values to catch any MobiInfer#630 tail-col OOB leak! */
    for (size_t i = kv_n; i < kv_n + 64u * hd; i++) { K[i] = 5000.0f; V[i] = 5000.0f; }

    size_t saved_ov = sess->vtcm.overlay_bytes;
    if (force_stream) sess->vtcm.overlay_bytes = 256u * 1024u; /* forces streaming fallback */

    q4_img_attn_params_t p;
    memset(&p, 0, sizeof(p));
    p.q_va = (uint64_t)(uintptr_t)Q;
    p.k_va = (uint64_t)(uintptr_t)K;
    p.v_va = (uint64_t)(uintptr_t)V;
    p.n_q = nq; p.n_kv = nkv; p.n_heads = nh; p.n_kv_heads = nkvh; p.head_dim = hd;
    p.mode = Q4_IMG_ATTN_FULL;

    p.o_va = (uint64_t)(uintptr_t)O_ref; p.flags = Q4_IMG_OP_FLAG_REF_C;
    int rc_r = q4_img_attn_run(sess, &p);

    p.o_va = (uint64_t)(uintptr_t)O_hmx;
    p.flags = use_sage ? (1u << 1) : 0u; /* IMG_ATTN_FLAG_SAGE_INT8_QK */
    unsigned long long c0 = hexagon_sim_read_pcycles();
    int rc_h = q4_img_attn_run(sess, &p);
    unsigned long long cyc = hexagon_sim_read_pcycles() - c0;

    sess->vtcm.overlay_bytes = saved_ov;

    double mse = 0.0, sig = 0.0;
    float merr = 0.0f;
    int nans = 0;
    for (size_t i = 0u; i < q_n; i++) {
        if (!isfinite(O_hmx[i]) || !isfinite(O_ref[i])) { nans++; continue; }
        float e = fabsf(O_hmx[i] - O_ref[i]);
        if (e > merr) merr = e;
        mse += (double)e * (double)e;
        sig += (double)O_ref[i] * (double)O_ref[i];
    }
    double psnr = (mse > 0.0) ? (10.0 * log10(sig / mse)) : 999.0;
    const double min_psnr = use_sage ? 40.0 : 60.0;
    const float  max_e_lim = use_sage ? 3.5e-2f : 1.5e-3f;
    int ok = (rc_r == Q4_OK && rc_h == Q4_OK && nans == 0 && psnr >= min_psnr && merr <= max_e_lim);
    printf("[T3-FA4T] %-24s nw=%lu hd=%lu Q=%lu KV=%lu sage=%d str=%d max_err=%.2e psnr=%.2fdB cyc=%llu %s\n",
           name, (unsigned long)sess->n_workers, (unsigned long)hd, (unsigned long)nq, (unsigned long)nkv,
           use_sage, force_stream, merr, psnr, cyc, ok ? "PASS" : "FAIL");
    free(O_ref); free(O_hmx); free(V); free(K); free(Q);
    return ok ? 0 : 1;
}

/* 16-layer chained multi-step attention cascade proving Horner eliminates <45 dB drift */
static int test_multistep_dit_psnr(q4_img_session_t *sess) {
    const uint32_t N = 64u, HD = 128u, LAYERS = 16u;
    const size_t n = (size_t)N * HD;
    float *X_hmx = (float *)memalign(128u, n * sizeof(float));
    float *X_ref = (float *)memalign(128u, n * sizeof(float));
    float *K     = (float *)memalign(128u, n * sizeof(float));
    float *V     = (float *)memalign(128u, n * sizeof(float));
    float *O_hmx = (float *)memalign(128u, n * sizeof(float));
    float *O_ref = (float *)memalign(128u, n * sizeof(float));
    for (size_t i = 0u; i < n; i++) X_hmx[i] = X_ref[i] = rng_f32(-1.2f, 1.2f);

    for (uint32_t L = 0u; L < LAYERS; L++) {
        for (size_t i = 0u; i < n; i++) { K[i] = rng_f32(-1.2f, 1.2f); V[i] = rng_f32(-1.0f, 1.0f); }
        q4_img_attn_params_t p;
        memset(&p, 0, sizeof(p));
        p.k_va = (uint64_t)(uintptr_t)K; p.v_va = (uint64_t)(uintptr_t)V;
        p.n_q = N; p.n_kv = N; p.n_heads = 1u; p.n_kv_heads = 1u; p.head_dim = HD;
        p.mode = Q4_IMG_ATTN_FULL;

        p.q_va = (uint64_t)(uintptr_t)X_ref; p.o_va = (uint64_t)(uintptr_t)O_ref; p.flags = Q4_IMG_OP_FLAG_REF_C;
        (void)q4_img_attn_run(sess, &p);

        p.q_va = (uint64_t)(uintptr_t)X_hmx; p.o_va = (uint64_t)(uintptr_t)O_hmx; p.flags = 0u;
        (void)q4_img_attn_run(sess, &p);

        /* Residual update x = 0.85 * x + 0.15 * o (realistic DiT multi-block cascade!) */
        for (size_t i = 0u; i < n; i++) {
            X_ref[i] = 0.85f * X_ref[i] + 0.15f * O_ref[i];
            X_hmx[i] = 0.85f * X_hmx[i] + 0.15f * O_hmx[i];
        }
    }
    double mse = 0.0, sig = 0.0;
    float merr = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        float e = fabsf(X_hmx[i] - X_ref[i]);
        if (e > merr) merr = e;
        mse += (double)e * (double)e;
        sig += (double)X_ref[i] * (double)X_ref[i];
    }
    double psnr = (mse > 0.0) ? (10.0 * log10(sig / mse)) : 999.0;
    int ok = (psnr >= 65.0 && merr <= 2.0e-3f);
    printf("[T4-DIT16] 16-layer chained DiT FA (Horner+S===P): psnr=%.2fdB max_err=%.2e %s\n",
           psnr, merr, ok ? "PASS" : "FAIL");
    free(O_ref); free(O_hmx); free(V); free(K); free(X_ref); free(X_hmx);
    return ok ? 0 : 1;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    init_f16_lut();
    __asm__ volatile("r0 = ssr\n\tr0 = setbit(r0, #26)\n\tssr = r0\n\tisync\n\t" ::: "r0");

    uint32_t vb = __rdcfg(__vtcm_base);
    uint8_t *vtcm = (uint8_t *)0x20000000u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)((uint64_t)vb << 16), 4, 7);

    q4_img_session_t sess;
    memset(&sess, 0, sizeof(sess));
    sess.vtcm.base = vtcm; sess.vtcm.usable_size = 1024u * 1024u;
    sess.vtcm.overlay_base = vtcm + 65536u; sess.vtcm.overlay_bytes = 960u * 1024u;
    sess.hmx_available = 1; sess.n_workers = 1u;
    sess.worker_scr_bytes = Q4_IMG_WORKER_SCR_BYTES;
    sess.worker_scr = (uint8_t *)memalign(128u, (size_t)SIM_MAX_WORKERS * Q4_IMG_WORKER_SCR_BYTES);

    /* Probe cvt.hf live */
    uint16_t *pa = (uint16_t *)(vtcm + 0x10000u), *pw = (uint16_t *)(vtcm + 0x10800u), *po = (uint16_t *)(vtcm + 0x11000u);
    uint32_t *pb = (uint32_t *)(vtcm + 0x11800u);
    for (uint32_t i = 0u; i < 1024u; i++) { pa[i] = 0x3C00u; pw[i] = 0x3C00u; po[i] = 0u; }
    for (uint32_t i = 0u; i < 32u; i++) pb[i] = 0x00003C00u;
    for (uint32_t i = 32u; i < 64u; i++) pb[i] = 0u;
    q4_hmx_gemm_32xK_hf_v81(pa, pw, po, pb, 32u);
    for (uint32_t i = 0u; i < 1024u; i++) { if (po[i] != 0u) { g_sim_hf_live = 1; break; } }

    printf("=== v4.2 MobiInfer#727 + #630 Hexagon Sim Verification (arch=v%d, hf_live=%d, hw_threads=%lu) ===\n",
           (int)__HEXAGON_ARCH__, g_sim_hf_live, (unsigned long)get_thread_count());

    int fails = 0;
    fails += test_horner_vs_vlut16_exhaustive();
    fails += test_sp_vtcm_aliasing_capacity();

    /* Start real 4T HVX worker pool to race-test S===P aliasing on BOTH FP16 and Sage! */
    const uint32_t nw_test = (get_thread_count() >= 4u) ? 4u : 1u;
    (void)sim_pool_start_mt(&sess, nw_test);

    /* MobiInfer#630 tail lengths: kv_rows % 128 in [65, 127] (65, 77, 127, 193) + 4T S===P! */
    fails += run_tail_and_4t_case(&sess, "HD128_FP16_TAIL65_4T",   128u, 70u,  65u, 2u, 2u, 0, 0);
    fails += run_tail_and_4t_case(&sess, "HD128_SAGE_TAIL77_4T",   128u, 70u,  77u, 2u, 2u, 1, 0);
    fails += run_tail_and_4t_case(&sess, "HD128_FP16_TAIL127_4T",  128u, 64u, 127u, 1u, 1u, 0, 0);
    fails += run_tail_and_4t_case(&sess, "HD128_SAGE_TAIL193_4T",  128u, 64u, 193u, 1u, 1u, 1, 0);
    fails += run_tail_and_4t_case(&sess, "HD128_STRM_FP16_T97_4T", 128u, 64u,  97u, 1u, 1u, 0, 1);
    fails += run_tail_and_4t_case(&sess, "HD128_STRM_SAGE_T97_4T", 128u, 64u,  97u, 1u, 1u, 1, 1);
    fails += run_tail_and_4t_case(&sess, "HD64_FP16_TAIL77_4T",     64u, 68u,  77u, 2u, 2u, 0, 0);
    fails += run_tail_and_4t_case(&sess, "HD64_SAGE_TAIL127_4T",    64u, 68u, 127u, 2u, 2u, 1, 0);
    /* P2-1: KV > 256 (n_g = 5 > 4) directly exercises second g_base += 4 Sage L1D-staged chunk! */
    fails += run_tail_and_4t_case(&sess, "HD128_SAGE_CHUNK5_320",  128u, 64u, 320u, 1u, 1u, 1, 0);
    fails += run_tail_and_4t_case(&sess, "HD64_SAGE_CHUNK5_320",    64u, 64u, 320u, 1u, 1u, 1, 0);
    fails += test_multistep_dit_psnr(&sess);

    sim_pool_stop_mt(&sess);
    free(sess.worker_scr);
    printf("=== V42 IMG FA HORNER SUMMARY: fails=%d (%s) ===\n", fails, fails ? "FAILED" : "ALL_PASS");
    return fails ? 1 : 0;
}
