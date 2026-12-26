/* SPDX-License-Identifier: Apache-2.0
 *
 * test_v41_etn2_swiglu_sim.c — Hexagon v81 Gate-2 Simulator Verification &
 *                              PMU Timing A/B Proof for Harmony v4.1 Track 5B-FLUX2
 *                              (ET_N/2=32 Interleaved W_gate|W_up + Fused HVX SwiGLU +
 *                              blk128 A8/U8/G64-U8/F32 Quantizer).
 *
 * Proves inside hexagon-sim --mv81 on REAL Hexagon HVX + HMX instructions:
 *   1. #894 4 MiB VTCM TLB page-safe stress across 1,024 randomized bases for
 *      q4_img_cv2_plan_vtcm_etn2(..., out_tiles_per_slot=4) (0 crossings, 0 vbuf).
 *   2. S8_CHAINED Direct-VTCM 4-tile Zero-DDR path (1T & 4T MT, tail M=77, FWHT64,
 *      epi_mul != 1.0f) across all 4 output modes (F32, A8_BLK128, U8_BLK128, U8_G64)
 *      + q4_img_gemm_run(Q4_IMG_OP_FLAG_ETN2_SWIGLU_F32) + OOB canary.
 *   3. S8_G64 & W4_G64_CROT + SVD-r32 L2-hot blk128 tile-streaming paths (1T & 4T MT,
 *      tail M=77) across all 4 output modes.
 *   4. Bit-exact (max_i8_diff == 0, sc_diff == 0, sum_diff == 0, max_u8_diff == 0)
 *      head-to-head parity vs shipped unfused path at real FLUX.2-klein-4B (4x9216)
 *      and Qwen3-4B TE (4x9728) widths, plus isolated PMU CLI modes for
 *      `hexagon-sim --mv81 --timing --pmu_statsfile=...` measurement!
 *   5. Fail-closed header / dim / flag / NULL-pointer validation checks.
 */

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
#include "img_hmx_crouton_v2.h"
#include "hvx_fitq2_v81.h"

extern void *memalign(size_t alignment, size_t size);

/* =========================================================================
 * Standalone hexagon-sim Session Shim (1T + 4T persistent HVX worker pool)
 * ========================================================================= */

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
        q4_work_fn_t fn = s->job_fn;
        void        *ja = s->job_arg;
        if (fn) fn(ja, wid, s->n_workers);
        __atomic_fetch_add(&s->job_done, 1u, __ATOMIC_RELEASE);
    }
}

static void sim_pool_stop_mt(q4_img_session_t *s) {
    if (!s || !s->pool_active) return;
    const uint32_t nw = s->n_workers;
    s->job_fn  = NULL;
    s->job_arg = NULL;
    __atomic_store_n(&s->pool_stop, 1u, __ATOMIC_SEQ_CST);
    __atomic_fetch_add(&s->job_epoch, 1u, __ATOMIC_SEQ_CST);
    int mask = 0;
    for (uint32_t i = 1u; i < nw; i++) mask |= (1 << (int)i);
    if (mask != 0) thread_join(mask);
    for (uint32_t i = 1u; i < nw; i++) {
        free(s->worker_stacks[i]);
        s->worker_stacks[i] = NULL;
    }
    s->pool_active = 0;
    s->n_workers   = 1u;
}

static int sim_pool_start_mt(q4_img_session_t *s, uint32_t n_workers) {
    if (!s) return Q4_ERR_INVALID_ARG;
    sim_pool_stop_mt(s);
    if (n_workers <= 1u) { s->n_workers = 1u; return Q4_OK; }
    if (n_workers > SIM_MAX_WORKERS) n_workers = SIM_MAX_WORKERS;

    __atomic_store_n(&s->job_epoch,     0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&s->job_done,      0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&s->workers_ready, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&s->pool_stop,     0u, __ATOMIC_SEQ_CST);
    s->job_fn    = NULL;
    s->job_arg   = NULL;
    s->n_workers = n_workers;

    for (uint32_t i = 1u; i < n_workers; i++) {
        s->worker_stacks[i] = (uint8_t *)memalign(128u, SIM_WORKER_STACK_BYTES);
        if (!s->worker_stacks[i]) {
            s->n_workers   = i;
            s->pool_active = (i > 1u) ? 1 : 0;
            sim_pool_stop_mt(s);
            return Q4_ERR_INTERNAL;
        }
        s->worker_args[i].sess = s;
        s->worker_args[i].wid  = i;
        void *sp_top = (void *)(s->worker_stacks[i] + SIM_WORKER_STACK_BYTES - 128u);
        thread_create(sim_worker_entry, sp_top, (int)i, &s->worker_args[i]);
    }
    while (__atomic_load_n(&s->workers_ready, __ATOMIC_ACQUIRE) < (n_workers - 1u)) {
        __asm__ volatile("pause(#16)" ::: "memory");
    }
    s->pool_active = 1;
    return Q4_OK;
}

void q4_img_pool_dispatch(q4_img_session_t *sess, q4_work_fn_t fn, void *arg) {
    if (!fn) return;
    if (!sess || !sess->pool_active || sess->n_workers <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    sess->job_fn  = fn;
    sess->job_arg = arg;
    __atomic_store_n(&sess->job_done, 0u, __ATOMIC_RELEASE);
    __atomic_fetch_add(&sess->job_epoch, 1u, __ATOMIC_ACQ_REL);
    fn(arg, 0u, sess->n_workers);
    const uint32_t need = sess->n_workers - 1u;
    while (__atomic_load_n(&sess->job_done, __ATOMIC_ACQUIRE) < need) {
        __asm__ volatile("pause(#16)" ::: "memory");
    }
}
uint32_t         q4_img_session_n_workers(const q4_img_session_t *s) { return (s && s->n_workers > 0u) ? s->n_workers : 1u; }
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
int q4_img_session_is_yielded(const q4_img_session_t *s) { (void)s; return 0; }
int q4_img_session_should_yield(q4_img_session_t *s) { (void)s; return 0; }
int q4_img_session_yield_vtcm(q4_img_session_t *s, uint32_t flags, uint32_t *out_rel) {
    (void)s; (void)flags; if (out_rel) *out_rel = 0u; return Q4_OK;
}
int q4_img_session_resume_vtcm(q4_img_session_t *s, uint32_t flags, uint32_t *out_locked, int32_t *out_hmx_rc) {
    (void)s; (void)flags; if (out_locked) *out_locked = s ? s->vtcm.usable_size : 0u; if (out_hmx_rc) *out_hmx_rc = 0; return Q4_OK;
}

int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                         const void *src_ddr, uint32_t bytes, int bypass_l2) {
    (void)slot; (void)bypass_l2;
    if (!d || !dst_vtcm || !src_ddr || bytes == 0u) return Q4_ERR_DMA_FAULT;
    if ((bytes & 127u) == 0u && ((((uintptr_t)dst_vtcm | (uintptr_t)src_ddr) & 127u) == 0u)) {
        q4_hvx_copy_vecs_v81(dst_vtcm, src_ddr, bytes >> 7);
    } else {
        memcpy(dst_vtcm, src_ddr, bytes);
    }
    return Q4_OK;
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                              uint64_t src_va64, uint32_t bytes, int bypass_l2) {
    if (!d || !dst_vtcm || src_va64 == 0ULL || (src_va64 >> 32) != 0ULL || bytes == 0u) {
        return Q4_ERR_DMA_FAULT;
    }
    return q4_dma_copy_async_1d(d, slot, dst_vtcm, (const void *)(uintptr_t)src_va64, bytes, bypass_l2);
}
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }

void q4_img_sim_hmx_hf_32xK(const void *a, const void *w, void *o, const void *b, uint32_t k) {
    q4_hmx_gemm_32xK_hf_v81(a, w, o, b, k);
}
void q4_img_sim_hmx_grid_hf(const void *r, const void *c, void *o, const void *s, uint32_t dp, uint32_t op) {
    q4_hmx_gemm_grid_hf_v81(r, c, o, s, dp, op);
}

/* =========================================================================
 * Deterministic PRNG, Metrics & ET_N/2=32 Interleaved Q4C2 Blob Builders
 * ========================================================================= */

static uint32_t g_rng = 0x20261226u;
static inline uint32_t rng_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
static inline float rng_f32(float lo, float hi) {
    float u = (float)((rng_u32() >> 8) & 0xFFFFFFu) / 16777216.0f;
    return lo + u * (hi - lo);
}
static inline int fast_round_i32(float v) {
    return (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
}

static void fwht64_fwd_row(float *dst, const float *src, uint32_t K) {
    const uint64_t sign_lo = Q4_FWHT_SIGN_LO;
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        float buf[64];
        for (uint32_t i = 0u; i < 64u; i++) {
            float v = src[k0 + i];
            if ((sign_lo >> i) & 1ULL) v = -v;
            buf[i] = v;
        }
        for (uint32_t step = 1u; step < 64u; step <<= 1) {
            for (uint32_t base = 0u; base < 64u; base += (step << 1)) {
                for (uint32_t j = 0u; j < step; j++) {
                    float a = buf[base + j], b = buf[base + j + step];
                    buf[base + j] = a + b; buf[base + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0u; i < 64u; i++) dst[k0 + i] = buf[i] * 0.125f;
    }
}

static void compute_f32_metrics(const float *a, const float *b, size_t n,
                                double *cos_out, float *max_err_out, int *nan_out) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float merr = 0.0f;
    int nans = 0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) { nans++; continue; }
        double va = (double)a[i], vb = (double)b[i];
        dot += va * vb; na += va * va; nb += vb * vb;
        float e = fabsf(a[i] - b[i]);
        if (e > merr) merr = e;
    }
    *cos_out     = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
    *max_err_out = merr;
    *nan_out     = nans;
}

static double dequant_a8_cos(const int8_t *q, const float *sc, const float *ref_f32,
                             uint32_t M, uint32_t N_out) {
    const uint32_t nb = N_out >> 7;
    double dot = 0.0, na = 0.0, nb2 = 0.0;
    for (uint32_t m = 0u; m < M; m++) {
        for (uint32_t b = 0u; b < nb; b++) {
            const float s = sc[(size_t)m * nb + b];
            for (uint32_t c = 0u; c < 128u; c++) {
                double va = (double)q[(size_t)m * N_out + b * 128u + c] * (double)s;
                double vb = (double)ref_f32[(size_t)m * N_out + b * 128u + c];
                dot += va * vb; na += va * va; nb2 += vb * vb;
            }
        }
    }
    return (na > 0.0 && nb2 > 0.0) ? (dot / (sqrt(na) * sqrt(nb2))) : 0.0;
}

static double dequant_u8_cos(const uint8_t *q, const float *sc, const float *ref_f32,
                             uint32_t M, uint32_t N_out, uint32_t g_sz) {
    const uint32_t ng = N_out / g_sz;
    double dot = 0.0, na = 0.0, nb2 = 0.0;
    for (uint32_t m = 0u; m < M; m++) {
        for (uint32_t g = 0u; g < ng; g++) {
            const float s = sc[(size_t)m * ng + g];
            for (uint32_t c = 0u; c < g_sz; c++) {
                int8_t qi = (int8_t)(q[(size_t)m * N_out + g * g_sz + c] ^ 0x80u);
                double va = (double)qi * (double)s;
                double vb = (double)ref_f32[(size_t)m * N_out + g * g_sz + c];
                dot += va * vb; na += va * va; nb2 += vb * vb;
            }
        }
    }
    return (na > 0.0 && nb2 > 0.0) ? (dot / (sqrt(na) * sqrt(nb2))) : 0.0;
}

static uint8_t *build_etn2_s8_chained(const float *W_interleaved, uint32_t N, uint32_t K,
                                      uint32_t k_tile, int use_fwht, uint32_t *out_bytes) {
    const uint32_t n_blk64    = N >> 6;
    const uint32_t n_k_chunks = K / k_tile;
    const uint32_t n_units    = n_blk64 * n_k_chunks;
    const uint32_t stride     = 64u * k_tile;
    const uint32_t wgt_off    = 128u;
    const uint32_t wgt_b      = n_units * stride;
    const uint32_t bias_off   = (wgt_off + wgt_b + 255u) & ~255u;
    const uint32_t bias_b     = n_units * Q4_HMX_CV2_BIAS_HILO_BYTES;
    const uint32_t sc_off     = (bias_off + bias_b + 127u) & ~127u;
    const uint32_t sc_b       = n_units * Q4_HMX_CV2_SCEFF_BYTES;
    const uint32_t total      = (sc_off + sc_b + 127u) & ~127u;

    uint8_t *blob = (uint8_t *)memalign(128u, total);
    float   *W_wk = (float   *)memalign(128u, (size_t)N * K * sizeof(float));
    int8_t  *w_s8 = (int8_t  *)memalign(128u, (size_t)N * K);
    float   *s_r  = (float   *)memalign(128u, (size_t)N * sizeof(float));
    memset(blob, 0, total);

    for (uint32_t n = 0u; n < N; n++) {
        if (use_fwht) fwht64_fwd_row(W_wk + (size_t)n * K, W_interleaved + (size_t)n * K, K);
        else          memcpy(W_wk + (size_t)n * K, W_interleaved + (size_t)n * K, (size_t)K * sizeof(float));
        float am = 0.0f;
        for (uint32_t k = 0u; k < K; k++) { float a = fabsf(W_wk[(size_t)n * K + k]); if (a > am) am = a; }
        s_r[n] = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
        float inv = (s_r[n] > 0.0f) ? (1.0f / s_r[n]) : 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            int q = fast_round_i32(W_wk[(size_t)n * K + k] * inv);
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            w_s8[(size_t)n * K + k] = (int8_t)q;
        }
    }

    q4_hmx_cv2_hdr_t *h = (q4_hmx_cv2_hdr_t *)blob;
    h->magic          = Q4_HMX_CV2_MAGIC;
    h->version        = Q4_HMX_CV2_VERSION;
    h->fmt            = (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED;
    h->flags          = Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF |
                        Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT | Q4_HMX_CV2_FLAG_ETN2_SWIGLU |
                        (use_fwht ? Q4_HMX_CV2_FLAG_FWHT64 : 0u);
    h->n_rows         = N;
    h->k_cols         = K;
    h->k_tile         = k_tile;
    h->n_blk64        = n_blk64;
    h->n_k_chunks     = n_k_chunks;
    h->wgt_off        = wgt_off;
    h->wgt_bytes      = wgt_b;
    h->bias_off       = bias_off;
    h->bias_bytes     = bias_b;
    h->sceff_off      = sc_off;
    h->sceff_bytes    = sc_b;
    h->fwht_seed      = use_fwht ? Q4_FWHT_SEED_CANONICAL : 0u;
    h->total_bytes    = total;
    h->blk_wgt_stride = stride;

    const uint32_t ng = k_tile >> 6;
    for (uint32_t b = 0u; b < n_blk64; b++) {
        for (uint32_t ki = 0u; ki < n_k_chunks; ki++) {
            const uint32_t unit = b * n_k_chunks + ki;
            uint8_t  *wd = blob + wgt_off + (size_t)unit * stride;
            uint32_t *bd = (uint32_t *)(blob + bias_off + (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES);
            float    *sd = (float    *)(blob + sc_off   + (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES);
            for (uint32_t half = 0u; half < 2u; half++) {
                int32_t sw[32]; uint32_t l1[32], ps[32];
                memset(sw, 0, sizeof(sw)); memset(l1, 0, sizeof(l1));
                int8_t *wh = (int8_t *)(wd + (size_t)half * 32u * k_tile);
                for (uint32_t g = 0u; g < ng; g++) {
                    int8_t *cg = wh + (size_t)g * 2048u;
                    for (uint32_t c = 0u; c < 32u; c++) {
                        const uint32_t row = b * 64u + half * 32u + c;
                        for (uint32_t k = 0u; k < 64u; k++) {
                            int8_t v = w_s8[(size_t)row * K + ki * k_tile + g * 64u + k];
                            cg[q4_hmx_cv2_s8_crot_idx(c, k)] = v;
                            sw[c] += (int32_t)v;
                            l1[c] += (uint32_t)(v < 0 ? -(int32_t)v : (int32_t)v);
                        }
                    }
                }
                for (uint32_t c = 0u; c < 32u; c++) {
                    ps[c] = q4_hmx_cv2_calc_p_shift(l1[c]);
                    sd[half * 32u + c] = s_r[b * 64u + half * 32u + c] * ldexpf(1.0f, (int)ps[c]);
                }
                q4_hmx_cv2_fill_bias_half_scalar(bd + (size_t)half * 128u, sw, ps);
            }
        }
    }
    free(s_r); free(w_s8); free(W_wk);
    *out_bytes = total;
    return blob;
}

static uint8_t *build_etn2_s8_g64(const float *W_interleaved, uint32_t N, uint32_t K, uint32_t *out_bytes) {
    const uint32_t n_blk64  = N >> 6;
    const uint32_t ng       = K >> 6;
    const uint32_t n_units  = n_blk64 * ng;
    const uint32_t wgt_off  = 128u;
    const uint32_t wgt_b    = n_units * 4096u;
    const uint32_t bias_off = (wgt_off + wgt_b + 255u) & ~255u;
    const uint32_t bias_b   = n_units * 1024u;
    const uint32_t sc_off   = (bias_off + bias_b + 127u) & ~127u;
    const uint32_t sc_b     = n_units * 256u;
    const uint32_t total    = (sc_off + sc_b + 127u) & ~127u;

    uint8_t *blob = (uint8_t *)memalign(128u, total);
    memset(blob, 0, total);
    q4_hmx_cv2_hdr_t *h = (q4_hmx_cv2_hdr_t *)blob;
    h->magic          = Q4_HMX_CV2_MAGIC;
    h->version        = Q4_HMX_CV2_VERSION;
    h->fmt            = (uint16_t)Q4_HMX_CV2_FMT_S8_G64;
    h->flags          = Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF |
                        Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT | Q4_HMX_CV2_FLAG_ETN2_SWIGLU;
    h->n_rows         = N;
    h->k_cols         = K;
    h->k_tile         = 64u;
    h->n_blk64        = n_blk64;
    h->n_k_chunks     = ng;
    h->wgt_off        = wgt_off;
    h->wgt_bytes      = wgt_b;
    h->bias_off       = bias_off;
    h->bias_bytes     = bias_b;
    h->sceff_off      = sc_off;
    h->sceff_bytes    = sc_b;
    h->group_size     = 64u;
    h->total_bytes    = total;
    h->blk_wgt_stride = 4096u;

    for (uint32_t b = 0u; b < n_blk64; b++) {
        for (uint32_t g = 0u; g < ng; g++) {
            const uint32_t unit = b * ng + g;
            uint8_t  *wd = blob + wgt_off + (size_t)unit * 4096u;
            uint32_t *bd = (uint32_t *)(blob + bias_off + (size_t)unit * 1024u);
            float    *sd = (float    *)(blob + sc_off   + (size_t)unit * 256u);
            for (uint32_t half = 0u; half < 2u; half++) {
                int8_t *cg = (int8_t *)(wd + (size_t)half * 2048u);
                int32_t sw[32]; uint32_t ps[32];
                for (uint32_t c = 0u; c < 32u; c++) {
                    const float *wr = W_interleaved + (size_t)(b * 64u + half * 32u + c) * K + g * 64u;
                    float am = 0.0f;
                    for (uint32_t k = 0u; k < 64u; k++) { float a = fabsf(wr[k]); if (a > am) am = a; }
                    float s = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
                    float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    int32_t ssum = 0; uint32_t l1 = 0u;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        int q = fast_round_i32(wr[k] * inv);
                        if (q < -127) q = -127;
                        if (q >  127) q =  127;
                        cg[q4_hmx_cv2_s8_crot_idx(c, k)] = (int8_t)q;
                        ssum += q; l1 += (uint32_t)(q < 0 ? -q : q);
                    }
                    sw[c] = ssum;
                    ps[c] = q4_hmx_cv2_calc_p_shift(l1);
                    sd[half * 32u + c] = s * ldexpf(1.0f, (int)ps[c]);
                }
                q4_hmx_cv2_fill_bias_half_scalar(bd + (size_t)half * 128u, sw, ps);
            }
        }
    }
    *out_bytes = total;
    return blob;
}

static uint8_t *build_etn2_w4_svd(const float *W_interleaved, uint32_t N, uint32_t K,
                                  uint32_t svd_rank, uint32_t *out_bytes) {
    const uint32_t n_blk64 = N >> 6;
    const uint32_t ng      = K >> 6;
    const uint32_t n_units = n_blk64 * ng;
    const uint32_t wgt_off = 128u;
    const uint32_t wgt_b   = n_units * 2048u;
    const uint32_t sc_off  = (wgt_off + wgt_b + 127u) & ~127u;
    const uint32_t sc_b    = n_units * Q4_HMX_CV2_W4_META_BYTES;
    const uint32_t a_b     = svd_rank ? (N * svd_rank * 2u) : 0u;
    const uint32_t b_b     = svd_rank ? (svd_rank * K * 2u) : 0u;
    const uint32_t a_off   = svd_rank ? ((sc_off + sc_b + 127u) & ~127u) : 0u;
    const uint32_t b_off   = svd_rank ? ((a_off + a_b + 127u) & ~127u) : 0u;
    const uint32_t total   = svd_rank ? ((b_off + b_b + 127u) & ~127u) : ((sc_off + sc_b + 127u) & ~127u);

    uint8_t *blob  = (uint8_t *)memalign(128u, total);
    float   *W_res = (float   *)memalign(128u, (size_t)N * K * sizeof(float));
    memset(blob, 0, total);
    memcpy(W_res, W_interleaved, (size_t)N * K * sizeof(float));

    q4_hmx_cv2_hdr_t *h = (q4_hmx_cv2_hdr_t *)blob;
    h->magic          = Q4_HMX_CV2_MAGIC;
    h->version        = Q4_HMX_CV2_VERSION;
    h->fmt            = (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT;
    h->flags          = Q4_HMX_CV2_FLAG_HAS_W4_COMPACT | Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT |
                        Q4_HMX_CV2_FLAG_ETN2_SWIGLU | (svd_rank ? Q4_HMX_CV2_FLAG_HAS_SVD : 0u);
    h->n_rows         = N;
    h->k_cols         = K;
    h->k_tile         = 64u;
    h->n_blk64        = n_blk64;
    h->n_k_chunks     = ng;
    h->wgt_off        = wgt_off;
    h->wgt_bytes      = wgt_b;
    h->sceff_off      = sc_off;
    h->sceff_bytes    = sc_b;
    h->svd_a_off      = a_off;
    h->svd_b_off      = b_off;
    h->svd_rank       = (uint16_t)svd_rank;
    h->svd_qtype      = svd_rank ? (uint16_t)Q4_QT_F16 : 0u;
    h->scale_exp_bias = 7;
    h->group_size     = 64u;
    h->total_bytes    = total;
    h->blk_wgt_stride = 2048u;

    if (svd_rank > 0u) {
        uint16_t *A = (uint16_t *)(blob + a_off);
        uint16_t *B = (uint16_t *)(blob + b_off);
        for (uint32_t i = 0u; i < N * svd_rank; i++) A[i] = q4_f32_to_f16_bits(rng_f32(-0.08f, 0.08f));
        for (uint32_t i = 0u; i < svd_rank * K; i++) B[i] = q4_f32_to_f16_bits(rng_f32(-0.08f, 0.08f));
        for (uint32_t n = 0u; n < N; n++) {
            for (uint32_t k = 0u; k < K; k++) {
                float lr = 0.0f;
                for (uint32_t r = 0u; r < svd_rank; r++) {
                    lr += q4_f16_to_f32_bits(A[(size_t)n * svd_rank + r]) *
                          q4_f16_to_f32_bits(B[(size_t)r * K + k]);
                }
                W_res[(size_t)n * K + k] -= lr;
            }
        }
    }

    const float sh_mul = 128.0f;
    for (uint32_t b = 0u; b < n_blk64; b++) {
        for (uint32_t g = 0u; g < ng; g++) {
            const uint32_t unit = b * ng + g;
            uint8_t  *wd   = blob + wgt_off + (size_t)unit * 2048u;
            uint16_t *meta = (uint16_t *)(blob + sc_off + (size_t)unit * Q4_HMX_CV2_W4_META_BYTES);
            for (uint32_t half = 0u; half < 2u; half++) {
                uint8_t *wh = wd + (size_t)half * 1024u;
                uint8_t q_crot[2048];
                memset(q_crot, 0, sizeof(q_crot));
                for (uint32_t c = 0u; c < 32u; c++) {
                    const float *wr = W_res + (size_t)(b * 64u + half * 32u + c) * K + g * 64u;
                    float am = 0.0f;
                    for (uint32_t k = 0u; k < 64u; k++) { float a = fabsf(wr[k]); if (a > am) am = a; }
                    float s = (am > 1e-12f) ? (am / 15.0f) : 0.0f;
                    uint16_t s16 = q4_f32_to_f16_bits(s * sh_mul);
                    float s_eff = q4_f16_to_f32_bits(s16) / sh_mul;
                    float inv = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
                    int32_t sw = 0; uint32_t l1 = 0u;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        int q4 = fast_round_i32((wr[k] * inv + 15.0f) * 0.5f);
                        if (q4 < 0) q4 = 0;
                        if (q4 > 15) q4 = 15;
                        int s8 = 2 * q4 - 15;
                        q_crot[q4_hmx_cv2_s8_crot_idx(c, k)] = (uint8_t)q4;
                        sw += s8; l1 += (uint32_t)(s8 < 0 ? -s8 : s8);
                    }
                    meta[half * 32u + c]       = s16;
                    meta[64u + half * 32u + c] = q4_hmx_cv2_pack_w4_meta(q4_hmx_cv2_calc_p_shift(l1), sw);
                }
                for (uint32_t i = 0u; i < 8u; i++) {
                    for (uint32_t lane = 0u; lane < 128u; lane++) {
                        wh[i * 128u + lane] = (uint8_t)((q_crot[(2u * i) * 128u + lane] & 0x0Fu) |
                                                        ((q_crot[(2u * i + 1u) * 128u + lane] & 0x0Fu) << 4));
                    }
                }
            }
        }
    }
    free(W_res);
    *out_bytes = total;
    return blob;
}

/* =========================================================================
 * Test 1: #894 4 MiB VTCM TLB Stress for 4-Tile ETN2 Direct Planner
 * ========================================================================= */

static int check_no_page_cross(uintptr_t base_va, size_t off, size_t len, size_t guard) {
    uintptr_t s = base_va + (uintptr_t)off;
    uintptr_t e = s + (uintptr_t)len + (uintptr_t)guard - 1u;
    return ((s >> 22) == (e >> 22)) ? 1 : 0;
}

static int test_etn2_vtcm_894_stress(void) {
    int fails = 0, cross = 0;
    const size_t budgets[3] = { 4u * 1024u * 1024u, 8u * 1024u * 1024u, 12u * 1024u * 1024u };
    for (int bi = 0; bi < 3; bi++) {
        for (int iter = 0; iter < 342; iter++) {
            uintptr_t base = (uintptr_t)(0x40000000u + ((rng_u32() & 0x3FFFFu) << 7));
            q4_img_cv2_vtcm_layout_t L;
            if (!q4_img_cv2_select_plan_etn2(&L, base, budgets[bi],
                                             Q4_HMX_CV2_FMT_S8_CHAINED, 1024u, 3072u, 3072u, 4u)) {
                fails++;
                continue;
            }
            if (!L.valid || !L.zero_vbuf || L.out_tiles_per_slot != 4u || L.total_bytes > budgets[bi]) {
                fails++;
                continue;
            }
            const size_t g = Q4_IMG_VTCM_HMX_GUARD_BYTES;
            for (uint32_t i = 0u; i < L.n_m64_slots * L.n_k_tiles; i++) {
                if (!check_no_page_cross(base, L.off_act[i], L.act_slot_bytes, g)) cross++;
            }
            for (uint32_t i = 0u; i < 2u; i++) {
                if (!check_no_page_cross(base, L.off_wgt[i], L.wgt_slot_bytes, g)) cross++;
                if (!check_no_page_cross(base, L.off_out[i], L.out_slot_bytes, g)) cross++;
                if (!check_no_page_cross(base, L.off_bias[i], L.bias_slot_bytes, g)) cross++;
            }
        }
    }
    int ok = (fails == 0 && cross == 0);
    printf("[ETN2-1] 4-tile Direct-VTCM #894 stress (1026 bases): fails=%d page_cross=%d %s\n",
           fails, cross, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/* =========================================================================
 * Helper: Verify ALL 4 Output Modes (F32, A8, U8, G64-U8) on 1T & 4T MT
 * ========================================================================= */

static int run_swiglu_4modes_1t_4t(q4_img_session_t *sess, const char *tag,
                                   const uint8_t *blob, uint32_t blob_bytes,
                                   const float *X, uint32_t M, uint32_t N_out,
                                   float epi_mul, double min_cos) {
    const uint32_t nb128 = N_out >> 7;
    const uint32_t ng64  = N_out >> 6;
    const uint32_t canary = 0xCAFEBABEu;

    float   *y_ref_f32 = (float   *)memalign(128u, (size_t)M * N_out * sizeof(float));
    float   *y_1t_f32  = (float   *)memalign(128u, (size_t)(M + 1u) * N_out * sizeof(float));
    float   *y_4t_f32  = (float   *)memalign(128u, (size_t)M * N_out * sizeof(float));
    int8_t  *a8_1t     = (int8_t  *)memalign(128u, (size_t)M * N_out);
    int8_t  *a8_4t     = (int8_t  *)memalign(128u, (size_t)M * N_out);
    float   *sc_1t     = (float   *)memalign(128u, (size_t)M * ng64 * sizeof(float));
    float   *sc_4t     = (float   *)memalign(128u, (size_t)M * ng64 * sizeof(float));
    int32_t *sm_1t     = (int32_t *)memalign(128u, (size_t)M * nb128 * sizeof(int32_t));
    int32_t *sm_4t     = (int32_t *)memalign(128u, (size_t)M * nb128 * sizeof(int32_t));
    uint8_t *u8_1t     = (uint8_t *)memalign(128u, (size_t)M * N_out);
    uint8_t *u8_4t     = (uint8_t *)memalign(128u, (size_t)M * N_out);
    uint8_t *g64_1t    = (uint8_t *)memalign(128u, (size_t)M * N_out);
    uint8_t *g64_4t    = (uint8_t *)memalign(128u, (size_t)M * N_out);
    float   *gsc_1t    = (float   *)memalign(128u, (size_t)M * ng64 * sizeof(float));
    float   *gsc_4t    = (float   *)memalign(128u, (size_t)M * ng64 * sizeof(float));
    for (uint32_t i = 0u; i < N_out; i++) memcpy(&y_1t_f32[(size_t)M * N_out + i], &canary, 4u);

    q4_img_cv2_swiglu_params_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.blob_va64    = (uint64_t)(uintptr_t)blob;
    sp.blob_bytes   = blob_bytes;
    sp.x_va         = (uint64_t)(uintptr_t)X;
    sp.m_tokens     = M;
    sp.y_stride     = N_out;
    sp.epilogue_mul = epi_mul;

    /* 1. C Reference F32 */
    sp.out_mode = (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_F32;
    sp.y_va     = (uint64_t)(uintptr_t)y_ref_f32;
    sp.op_flags = Q4_IMG_OP_FLAG_REF_C;
    int rc = q4_img_crouton_v2_swiglu_run(sess, &sp, NULL);

    /* 2. 1T Hexagon HMX+HVX across all 4 modes */
    sp.op_flags = 0u;
    sp.y_va     = (uint64_t)(uintptr_t)y_1t_f32;
    if (rc == Q4_OK) rc = q4_img_crouton_v2_swiglu_run(sess, &sp, NULL);

    sp.out_mode   = (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_A8_BLK128;
    sp.y_va       = (uint64_t)(uintptr_t)a8_1t;
    sp.sc_out_va  = (uint64_t)(uintptr_t)sc_1t;
    sp.sum_out_va = (uint64_t)(uintptr_t)sm_1t;
    sp.sc_stride  = nb128;
    sp.sum_stride = nb128;
    if (rc == Q4_OK) rc = q4_img_crouton_v2_swiglu_run(sess, &sp, NULL);

    sp.out_mode   = (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_U8_BLK128;
    sp.y_va       = (uint64_t)(uintptr_t)u8_1t;
    sp.sc_out_va  = (uint64_t)(uintptr_t)sc_4t; /* temp holder for u8_1t sc */
    sp.sum_out_va = 0ULL;
    if (rc == Q4_OK) rc = q4_img_crouton_v2_swiglu_run(sess, &sp, NULL);
    /* Verify u8_1t == a8_1t ^ 0x80 bit-exact! */
    int u8_xor_diff = 0;
    for (size_t i = 0u; i < (size_t)M * N_out; i++) {
        if (u8_1t[i] != (uint8_t)((uint8_t)a8_1t[i] ^ 0x80u)) u8_xor_diff++;
    }

    sp.out_mode   = (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_U8_G64;
    sp.y_va       = (uint64_t)(uintptr_t)g64_1t;
    sp.sc_out_va  = (uint64_t)(uintptr_t)gsc_1t;
    sp.sc_stride  = ng64;
    if (rc == Q4_OK) rc = q4_img_crouton_v2_swiglu_run(sess, &sp, NULL);

    /* 3. 4T Multi-Threaded Hexagon HMX+HVX across all 4 modes */
    (void)sim_pool_start_mt(sess, 4u);

    sp.out_mode   = (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_F32;
    sp.y_va       = (uint64_t)(uintptr_t)y_4t_f32;
    sp.sc_out_va  = 0ULL;
    sp.sum_out_va = 0ULL;
    sp.sc_stride  = 0u;
    sp.sum_stride = 0u;
    if (rc == Q4_OK) rc = q4_img_crouton_v2_swiglu_run(sess, &sp, NULL);

    sp.out_mode   = (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_A8_BLK128;
    sp.y_va       = (uint64_t)(uintptr_t)a8_4t;
    sp.sc_out_va  = (uint64_t)(uintptr_t)sc_4t;
    sp.sum_out_va = (uint64_t)(uintptr_t)sm_4t;
    sp.sc_stride  = nb128;
    sp.sum_stride = nb128;
    if (rc == Q4_OK) rc = q4_img_crouton_v2_swiglu_run(sess, &sp, NULL);

    sp.out_mode   = (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_U8_BLK128;
    sp.y_va       = (uint64_t)(uintptr_t)u8_4t;
    sp.sc_out_va  = (uint64_t)(uintptr_t)gsc_4t;
    sp.sum_out_va = 0ULL;
    if (rc == Q4_OK) rc = q4_img_crouton_v2_swiglu_run(sess, &sp, NULL);

    sp.out_mode   = (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_U8_G64;
    sp.y_va       = (uint64_t)(uintptr_t)g64_4t;
    sp.sc_out_va  = (uint64_t)(uintptr_t)gsc_4t;
    sp.sc_stride  = ng64;
    if (rc == Q4_OK) rc = q4_img_crouton_v2_swiglu_run(sess, &sp, NULL);

    sim_pool_stop_mt(sess);

    /* Verify exact sum_a consistency & 4T vs 1T 0-bit diff & OOB canary */
    int sum_bad = 0;
    for (uint32_t m = 0u; m < M; m++) {
        for (uint32_t b = 0u; b < nb128; b++) {
            int32_t s = 0;
            for (uint32_t c = 0u; c < 128u; c++) s += (int32_t)a8_1t[(size_t)m * N_out + b * 128u + c];
            if (s != sm_1t[(size_t)m * nb128 + b]) sum_bad++;
        }
    }
    int oob = 0;
    for (uint32_t i = 0u; i < N_out; i++) {
        uint32_t v = 0u; memcpy(&v, &y_1t_f32[(size_t)M * N_out + i], 4u);
        if (v != canary) oob++;
    }
    int mt_diff = (memcmp(y_1t_f32, y_4t_f32, (size_t)M * N_out * sizeof(float)) != 0) +
                  (memcmp(a8_1t,    a8_4t,    (size_t)M * N_out) != 0) +
                  (memcmp(sc_1t,    sc_4t,    (size_t)M * nb128 * sizeof(float)) != 0) +
                  (memcmp(sm_1t,    sm_4t,    (size_t)M * nb128 * sizeof(int32_t)) != 0) +
                  (memcmp(u8_1t,    u8_4t,    (size_t)M * N_out) != 0) +
                  (memcmp(g64_1t,   g64_4t,   (size_t)M * N_out) != 0) +
                  (memcmp(gsc_1t,   gsc_4t,   (size_t)M * ng64 * sizeof(float)) != 0);

    double cos_f32 = 0.0; float merr_f32 = 0.0f; int nan_f32 = 0;
    compute_f32_metrics(y_1t_f32, y_ref_f32, (size_t)M * N_out, &cos_f32, &merr_f32, &nan_f32);
    double cos_a8  = dequant_a8_cos(a8_1t, sc_1t, y_ref_f32, M, N_out);
    double cos_u8  = dequant_u8_cos(u8_1t, sc_1t, y_ref_f32, M, N_out, 128u);
    double cos_g64 = dequant_u8_cos(g64_1t, gsc_1t, y_ref_f32, M, N_out, 64u);

    int ok = (rc == Q4_OK && nan_f32 == 0 && oob == 0 && sum_bad == 0 &&
              u8_xor_diff == 0 && mt_diff == 0 &&
              cos_f32 >= min_cos && cos_a8 >= (min_cos - 0.002) &&
              cos_u8 >= (min_cos - 0.002) && cos_g64 >= (min_cos - 0.001));
    printf("[%s] M=%lu N_out=%lu | cos(F32=%.6f A8=%.6f U8=%.6f G64=%.6f) | 4T_diff=%d u8_xor=%d sum_bad=%d oob=%d %s\n",
           tag, (unsigned long)M, (unsigned long)N_out,
           cos_f32, cos_a8, cos_u8, cos_g64,
           mt_diff, u8_xor_diff, sum_bad, oob, ok ? "PASS" : "FAIL");

    free(gsc_4t); free(gsc_1t); free(g64_4t); free(g64_1t);
    free(u8_4t); free(u8_1t); free(sm_4t); free(sm_1t); free(sc_4t); free(sc_1t);
    free(a8_4t); free(a8_1t); free(y_4t_f32); free(y_1t_f32); free(y_ref_f32);
    return ok ? 0 : 1;
}

/* =========================================================================
 * Test 4: Bit-Exact (max_i8_diff == 0) A/B Proof at FLUX.2 (4x9216) & Qwen3 (4x9728)
 * ========================================================================= */

typedef enum ab_mode_e {
    AB_ALL_CHECK = 0,
    AB_UNFUSED,
    AB_ETN2_A8,
    AB_ETN2_U8,
    AB_ETN2_F32
} ab_mode_t;

static int run_etn2_ab_width(q4_img_session_t *sess, const char *label,
                             uint32_t N_out, ab_mode_t mode) {
    const uint32_t M         = 4u;
    const uint32_t nb128     = N_out >> 7;
    const uint32_t n_tiles64 = N_out >> 6;
    const uint32_t str_b     = N_out * (uint32_t)sizeof(float);

    /* Real VTCM banks:
     *   [0..32 KiB)  = om_il4 (4 interleaved ET_N/2=32 tiles)
     *   [32..64 KiB) = om_g0, om_g1, om_u0, om_u1 (exact same values, non-interleaved!) */
    uint8_t *vtcm_il4 = sess->vtcm.overlay_base + 0u;
    uint8_t *vtcm_g0  = sess->vtcm.overlay_base + 32768u;
    uint8_t *vtcm_g1  = sess->vtcm.overlay_base + 40960u;
    uint8_t *vtcm_u0  = sess->vtcm.overlay_base + 49152u;
    uint8_t *vtcm_u1  = sess->vtcm.overlay_base + 57344u;

    uint8_t *init_buf = (uint8_t *)memalign(128u, 65536u);
    uint8_t *om_il4   = init_buf + 0u;
    uint8_t *om_g0    = init_buf + 32768u;
    uint8_t *om_g1    = init_buf + 40960u;
    uint8_t *om_u0    = init_buf + 49152u;
    uint8_t *om_u1    = init_buf + 57344u;
    for (uint32_t i = 0u; i < 8192u; i++) {
        om_g0[i] = (uint8_t)(0x78u + (rng_u32() & 15u));
        om_g1[i] = (uint8_t)(0x78u + (rng_u32() & 15u));
        om_u0[i] = (uint8_t)(0x78u + (rng_u32() & 15u));
        om_u1[i] = (uint8_t)(0x78u + (rng_u32() & 15u));
    }
    memcpy(om_il4 + 0u * 8192u +    0u, om_g0 +    0u, 4096u);
    memcpy(om_il4 + 0u * 8192u + 4096u, om_u0 +    0u, 4096u);
    memcpy(om_il4 + 1u * 8192u +    0u, om_g0 + 4096u, 4096u);
    memcpy(om_il4 + 1u * 8192u + 4096u, om_u0 + 4096u, 4096u);
    memcpy(om_il4 + 2u * 8192u +    0u, om_g1 +    0u, 4096u);
    memcpy(om_il4 + 2u * 8192u + 4096u, om_u1 +    0u, 4096u);
    memcpy(om_il4 + 3u * 8192u +    0u, om_g1 + 4096u, 4096u);
    memcpy(om_il4 + 3u * 8192u + 4096u, om_u1 + 4096u, 4096u);
    q4_hvx_copy_vecs_v81(vtcm_il4, init_buf, 65536u >> 7);

    float   *sc_g     = (float   *)memalign(128u, (size_t)N_out * sizeof(float));
    float   *sc_u     = (float   *)memalign(128u, (size_t)N_out * sizeof(float));
    float   *sc_il    = (float   *)memalign(128u, (size_t)2u * N_out * sizeof(float));
    float   *sx_4     = (float   *)memalign(128u, 128u);
    float   *gate_ddr = (float   *)memalign(128u, (size_t)M * N_out * sizeof(float));
    float   *up_ddr   = (float   *)memalign(128u, (size_t)M * N_out * sizeof(float));
    int8_t  *q_ref    = (int8_t  *)memalign(128u, (size_t)M * N_out);
    float   *sc_ref   = (float   *)memalign(128u, (size_t)M * nb128 * sizeof(float));
    int32_t *sm_ref   = (int32_t *)memalign(128u, (size_t)M * nb128 * sizeof(int32_t));
    int8_t  *q_fused  = (int8_t  *)memalign(128u, (size_t)M * N_out);
    uint8_t *u_fused  = (uint8_t *)memalign(128u, (size_t)M * N_out);
    float   *f_fused  = (float   *)memalign(128u, (size_t)M * N_out * sizeof(float));
    float   *sc_fused = (float   *)memalign(128u, (size_t)M * nb128 * sizeof(float));
    int32_t *sm_fused = (int32_t *)memalign(128u, (size_t)M * nb128 * sizeof(int32_t));

    sx_4[0] = 0.011f; sx_4[1] = 0.009f; sx_4[2] = 0.013f; sx_4[3] = 0.007f;
    for (uint32_t i = 0u; i < N_out; i++) {
        sc_g[i] = 0.0005f + 0.000017f * (float)(i & 31u);
        sc_u[i] = 0.0004f + 0.000013f * (float)((i + 7u) & 31u);
    }
    for (uint32_t t = 0u; t < N_out / 32u; t++) {
        memcpy(sc_il + (size_t)t * 64u +  0u, sc_g + (size_t)t * 32u, 32u * sizeof(float));
        memcpy(sc_il + (size_t)t * 64u + 32u, sc_u + (size_t)t * 32u, 32u * sizeof(float));
    }

    int rc_fail = 0;
    if (mode == AB_UNFUSED) {
        unsigned long long c0 = hexagon_sim_read_pcycles();
        for (uint32_t ti = 0u; ti < n_tiles64; ti++) {
            const void *om = (ti & 1u) ? vtcm_g1 : vtcm_g0;
            q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_g + (size_t)ti * 64u, sx_4,
                                                  gate_ddr + (size_t)ti * 64u, str_b, 4u, NULL);
        }
        for (uint32_t ti = 0u; ti < n_tiles64; ti++) {
            const void *om = (ti & 1u) ? vtcm_u1 : vtcm_u0;
            q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_u + (size_t)ti * 64u, sx_4,
                                                  up_ddr + (size_t)ti * 64u, str_b, 4u, NULL);
        }
        for (uint32_t r = 0u; r < 4u; r++) {
            q4_hvx_silu_mul_f32_v81(gate_ddr + (size_t)r * N_out, up_ddr + (size_t)r * N_out, N_out);
        }
        for (uint32_t r = 0u; r < 4u; r++) {
            q4_hvx_fitq2_quant_blk128_i8_sum_v81(gate_ddr + (size_t)r * N_out, nb128,
                                                 q_ref + (size_t)r * N_out,
                                                 sc_ref + (size_t)r * nb128,
                                                 sm_ref + (size_t)r * nb128);
        }
        unsigned long long cyc = hexagon_sim_read_pcycles() - c0;
        printf("[AB-%s-UNFUSED] M=%lu N_out=%lu pcyc=%llu\n", label, (unsigned long)M, (unsigned long)N_out, cyc);
    } else if (mode == AB_ETN2_A8 || mode == AB_ETN2_U8 || mode == AB_ETN2_F32) {
        q4_img_etn2_quad128_arg_t arg;
        memset(&arg, 0, sizeof(arg));
        arg.om_base       = vtcm_il4;
        arg.om_tile_str_b = 8192u;
        arg.om_blk_str_b  = 0u;
        arg.sc_w_base     = sc_il;
        arg.sx_4          = sx_4;
        arg.n_blk128      = nb128;
        if (mode == AB_ETN2_A8) {
            arg.q_r0 = q_fused; arg.q_stride_b = N_out;
            arg.sc_r0 = sc_fused; arg.sc_stride_b = nb128 * sizeof(float);
            arg.sum_r0 = sm_fused; arg.sum_stride_b = nb128 * sizeof(int32_t);
            arg.n_rows_flags = 4u | Q4_IMG_ETN2_MODE_A8_BLK128 | Q4_IMG_ETN2_FLAG_NT_STORE;
        } else if (mode == AB_ETN2_U8) {
            arg.q_r0 = u_fused; arg.q_stride_b = N_out;
            arg.sc_r0 = sc_fused; arg.sc_stride_b = nb128 * sizeof(float);
            arg.n_rows_flags = 4u | Q4_IMG_ETN2_MODE_U8_BLK128 | Q4_IMG_ETN2_FLAG_NT_STORE;
        } else {
            arg.q_r0 = f_fused; arg.q_stride_b = N_out * sizeof(float);
            arg.n_rows_flags = 4u | Q4_IMG_ETN2_MODE_F32 | Q4_IMG_ETN2_FLAG_NT_STORE;
        }
        unsigned long long c0 = hexagon_sim_read_pcycles();
        q4_img_hmx_epi_etn2_swiglu_quad128_v81(&arg);
        unsigned long long cyc = hexagon_sim_read_pcycles() - c0;
        const char *mname = (mode == AB_ETN2_A8) ? "ETN2_A8" : ((mode == AB_ETN2_U8) ? "ETN2_U8" : "ETN2_F32");
        printf("[AB-%s-%s] M=%lu N_out=%lu pcyc=%llu\n", label, mname, (unsigned long)M, (unsigned long)N_out, cyc);
    } else {
        /* Full 0-ULP parity + cycle comparison (pure HVX baseline vs ET_N/2=32 fused!) */
        unsigned long long c0 = hexagon_sim_read_pcycles();
        for (uint32_t ti = 0u; ti < n_tiles64; ti++) {
            const void *om = (ti & 1u) ? vtcm_g1 : vtcm_g0;
            q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_g + (size_t)ti * 64u, sx_4,
                                                  gate_ddr + (size_t)ti * 64u, str_b, 4u, NULL);
        }
        for (uint32_t ti = 0u; ti < n_tiles64; ti++) {
            const void *om = (ti & 1u) ? vtcm_u1 : vtcm_u0;
            q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_u + (size_t)ti * 64u, sx_4,
                                                  up_ddr + (size_t)ti * 64u, str_b, 4u, NULL);
        }
        for (uint32_t r = 0u; r < 4u; r++) {
            q4_hvx_silu_mul_f32_v81(gate_ddr + (size_t)r * N_out, up_ddr + (size_t)r * N_out, N_out);
        }
        for (uint32_t r = 0u; r < 4u; r++) {
            q4_hvx_fitq2_quant_blk128_i8_sum_v81(gate_ddr + (size_t)r * N_out, nb128,
                                                 q_ref + (size_t)r * N_out,
                                                 sc_ref + (size_t)r * nb128,
                                                 sm_ref + (size_t)r * nb128);
        }
        unsigned long long cyc_unfused = hexagon_sim_read_pcycles() - c0;

        q4_img_etn2_quad128_arg_t arg;
        memset(&arg, 0, sizeof(arg));
        arg.om_base       = vtcm_il4;
        arg.om_tile_str_b = 8192u;
        arg.om_blk_str_b  = 0u;
        arg.sc_w_base     = sc_il;
        arg.sx_4          = sx_4;
        arg.q_r0          = q_fused;
        arg.q_stride_b    = N_out;
        arg.sc_r0         = sc_fused;
        arg.sc_stride_b   = nb128 * sizeof(float);
        arg.sum_r0        = sm_fused;
        arg.sum_stride_b  = nb128 * sizeof(int32_t);
        arg.n_blk128      = nb128;
        arg.n_rows_flags  = 4u | Q4_IMG_ETN2_MODE_A8_BLK128 | Q4_IMG_ETN2_FLAG_NT_STORE;
        c0 = hexagon_sim_read_pcycles();
        q4_img_hmx_epi_etn2_swiglu_quad128_v81(&arg);
        unsigned long long cyc_fused = hexagon_sim_read_pcycles() - c0;

        arg.q_r0 = f_fused; arg.q_stride_b = N_out * sizeof(float);
        arg.sc_r0 = NULL; arg.sum_r0 = NULL;
        arg.n_rows_flags = 4u | Q4_IMG_ETN2_MODE_F32 | Q4_IMG_ETN2_FLAG_NT_STORE;
        q4_img_hmx_epi_etn2_swiglu_quad128_v81(&arg);

        int max_i8 = 0, sc_diff = 0, sm_diff = 0, f32_bits_diff = 0;
        for (size_t i = 0u; i < (size_t)M * N_out; i++) {
            int d = (int)q_fused[i] - (int)q_ref[i];
            if (d < 0) d = -d;
            if (d > max_i8) max_i8 = d;
            uint32_t a_u, b_u;
            memcpy(&a_u, &f_fused[i], 4u); memcpy(&b_u, &gate_ddr[i], 4u);
            if (a_u != b_u) f32_bits_diff++;
        }
        for (size_t i = 0u; i < (size_t)M * nb128; i++) {
            uint32_t a_u, b_u;
            memcpy(&a_u, &sc_fused[i], 4u); memcpy(&b_u, &sc_ref[i], 4u);
            if (a_u != b_u) sc_diff++;
            if (sm_fused[i] != sm_ref[i]) sm_diff++;
        }
        int ok = (max_i8 == 0 && sc_diff == 0 && sm_diff == 0 && f32_bits_diff == 0 &&
                  cyc_fused < cyc_unfused);
        printf("[ETN2-4-%s] 4x%lu | max_i8=%d sc_diff=%d sm_diff=%d f32_bits_diff=%d | unfused=%llu vs fused=%llu %s\n",
               label, (unsigned long)N_out, max_i8, sc_diff, sm_diff, f32_bits_diff,
               cyc_unfused, cyc_fused, ok ? "PASS" : "FAIL");
        rc_fail = ok ? 0 : 1;
    }

    free(sm_fused); free(sc_fused); free(f_fused); free(u_fused); free(q_fused);
    free(sm_ref); free(sc_ref); free(q_ref); free(up_ddr); free(gate_ddr);
    free(sx_4); free(sc_il); free(sc_u); free(sc_g); free(init_buf);
    return rc_fail;
}

/* =========================================================================
 * Test 5: Fail-Closed Validation
 * ========================================================================= */

static int test_etn2_fail_closed(q4_img_session_t *sess, const uint8_t *valid_blob, uint32_t valid_bytes) {
    float   *X   = (float   *)memalign(128u, 4u * 512u * sizeof(float));
    float   *Y   = (float   *)memalign(128u, 4u * 256u * sizeof(float));
    uint8_t *bad = (uint8_t *)memalign(128u, valid_bytes);
    memset(X, 0, 4u * 512u * sizeof(float));
    memset(Y, 0, 4u * 256u * sizeof(float));

    q4_img_cv2_swiglu_params_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.blob_va64  = (uint64_t)(uintptr_t)bad;
    sp.blob_bytes = valid_bytes;
    sp.x_va       = (uint64_t)(uintptr_t)X;
    sp.y_va       = (uint64_t)(uintptr_t)Y;
    sp.m_tokens   = 4u;
    sp.out_mode   = (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_F32;

    /* 5a. Non-ETN2 blob rejected by swiglu_run */
    memcpy(bad, valid_blob, valid_bytes);
    ((q4_hmx_cv2_hdr_t *)bad)->flags &= ~Q4_HMX_CV2_FLAG_ETN2_SWIGLU;
    int rc_no_flag = q4_img_crouton_v2_swiglu_run(sess, &sp, NULL);

    /* 5b. Unknown future flag bit rejected by validate_hdr */
    q4_hmx_cv2_hdr_t h_unk;
    memcpy(&h_unk, valid_blob, sizeof(h_unk));
    h_unk.flags |= (1u << 15);
    int rc_unk_flag = q4_hmx_cv2_validate_hdr(&h_unk, valid_bytes);

    /* 5c. Bad ETN2 dims: N=192 (odd N/32, N%256!=0) and N=128 (N_out=64, N_out%128!=0) */
    int d_192 = q4_hmx_cv2_etn2_dims_valid(192u);
    int d_128 = q4_hmx_cv2_etn2_dims_valid(128u);
    int d_256 = q4_hmx_cv2_etn2_dims_valid(256u);

    /* 5d. NULL sc_out / sum_out rejected in A8_BLK128 mode */
    memcpy(bad, valid_blob, valid_bytes);
    sp.out_mode = (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_A8_BLK128;
    int rc_null_sc = q4_img_crouton_v2_swiglu_run(sess, &sp, NULL);

    /* 5e. ACCUM_Y rejected with ETN2_SWIGLU_F32 via gemm_run */
    q4_img_cv2_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.blob_va64  = (uint64_t)(uintptr_t)bad;
    gp.blob_bytes = valid_bytes;
    gp.x_va       = (uint64_t)(uintptr_t)X;
    gp.y_va       = (uint64_t)(uintptr_t)Y;
    gp.m_tokens   = 4u;
    gp.op_flags   = Q4_IMG_OP_FLAG_ETN2_SWIGLU_F32 | Q4_IMG_OP_FLAG_ACCUM_Y;
    int rc_accum = q4_img_crouton_v2_gemm_run(sess, &gp, NULL);

    /* 5f. q4_img_gemm_prep_rowslice_out MUST reject Q4_LAYOUT_HMX_CROTON_V2 (Round-1 P1 #4) */
    q4_img_weight_ref_t w_cv2;
    memset(&w_cv2, 0, sizeof(w_cv2));
    w_cv2.base_va64   = (uint64_t)(uintptr_t)bad;
    w_cv2.n_rows      = 256u;
    w_cv2.k_cols      = 512u;
    w_cv2.qtype       = Q4_QT_HVX_Q8_G64;
    w_cv2.layout_mode = Q4_LAYOUT_HMX_CROTON_V2;
    w_cv2.reserved1   = valid_bytes;
    q4_img_gemm_multi_out_t rs_out;
    memset(&rs_out, 0, sizeof(rs_out));
    int rc_rowslice = q4_img_gemm_prep_rowslice_out(&w_cv2, 0u, 128u, &rs_out);

    /* 5g. img_gemm_run MUST reject upper-32b base_va64 when is_va40==0 and misaligned +64B base_va64 */
    q4_img_gemm_params_t igp;
    memset(&igp, 0, sizeof(igp));
    igp.w        = w_cv2;
    igp.x_va     = (uint64_t)(uintptr_t)X;
    igp.y_va     = (uint64_t)(uintptr_t)Y;
    igp.m_tokens = 4u;
    igp.y_stride = 128u;
    igp.flags    = Q4_IMG_OP_FLAG_ETN2_SWIGLU_F32;
    igp.w.base_va64 = ((uint64_t)(uintptr_t)bad) | (1ULL << 33);
    int rc_hi32 = q4_img_gemm_run(sess, &igp);
    igp.w.base_va64 = ((uint64_t)(uintptr_t)bad) + 64ULL;
    int rc_unaligned = q4_img_gemm_run(sess, &igp);

    int ok = (rc_no_flag == Q4_ERR_INVALID_ARG && rc_unk_flag != 0 &&
              d_192 == 0 && d_128 == 0 && d_256 == 1 &&
              rc_null_sc == Q4_ERR_INVALID_ARG && rc_accum == Q4_ERR_INVALID_ARG &&
              rc_rowslice == Q4_ERR_INVALID_ARG && rc_hi32 == Q4_ERR_INVALID_ARG &&
              rc_unaligned == Q4_ERR_INVALID_ARG);
    printf("[ETN2-5] Fail-closed (no_flag=%d unk=%d d192=%d d128=%d d256=%d null_sc=%d accum=%d rowslice=%d hi32=%d unal=%d) %s\n",
           rc_no_flag, rc_unk_flag, d_192, d_128, d_256, rc_null_sc, rc_accum,
           rc_rowslice, rc_hi32, rc_unaligned, ok ? "PASS" : "FAIL");

    free(bad); free(Y); free(X);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;

    __asm__ volatile(
        "r0 = ssr\n\t"
        "r0 = setbit(r0, #26)\n\t"
        "ssr = r0\n\t"
        "isync\n\t"
        : : : "r0");

    uint32_t vb      = __rdcfg(__vtcm_base);
    uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm    = (uint8_t *)0x20000000u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)vtcm_pa, 4, 7);

    q4_img_session_t sess;
    memset(&sess, 0, sizeof(sess));
    sess.vtcm.base          = vtcm;
    sess.vtcm.usable_size   = 1024u * 1024u;
    sess.vtcm.overlay_base  = vtcm + 65536u;
    sess.vtcm.overlay_bytes = 960u * 1024u;
    sess.dma.udma_enabled   = 1;
    sess.hmx_available      = 1;
    sess.n_workers          = 1u;
    sess.worker_scr_bytes   = Q4_IMG_WORKER_SCR_BYTES;
    sess.worker_scr         = (uint8_t *)memalign(128u, (size_t)SIM_MAX_WORKERS * Q4_IMG_WORKER_SCR_BYTES);

    /* Optional isolated PMU timing CLI modes for --timing --pmu_statsfile */
    if (argc >= 2) {
        int rc = 0;
        if      (strcmp(argv[1], "--ab-flux2-unfused") == 0) rc = run_etn2_ab_width(&sess, "FLUX2", 9216u, AB_UNFUSED);
        else if (strcmp(argv[1], "--ab-flux2-etn2-a8") == 0) rc = run_etn2_ab_width(&sess, "FLUX2", 9216u, AB_ETN2_A8);
        else if (strcmp(argv[1], "--ab-flux2-etn2-u8") == 0) rc = run_etn2_ab_width(&sess, "FLUX2", 9216u, AB_ETN2_U8);
        else if (strcmp(argv[1], "--ab-flux2-etn2-f32") == 0) rc = run_etn2_ab_width(&sess, "FLUX2", 9216u, AB_ETN2_F32);
        else if (strcmp(argv[1], "--ab-qwen3-unfused") == 0) rc = run_etn2_ab_width(&sess, "QWEN3", 9728u, AB_UNFUSED);
        else if (strcmp(argv[1], "--ab-qwen3-etn2-a8") == 0) rc = run_etn2_ab_width(&sess, "QWEN3", 9728u, AB_ETN2_A8);
        else if (strcmp(argv[1], "--ab-qwen3-etn2-u8") == 0) rc = run_etn2_ab_width(&sess, "QWEN3", 9728u, AB_ETN2_U8);
        else if (strcmp(argv[1], "--ab-qwen3-etn2-f32") == 0) rc = run_etn2_ab_width(&sess, "QWEN3", 9728u, AB_ETN2_F32);
        else { printf("Unknown mode: %s\n", argv[1]); rc = 1; }
        free(sess.worker_scr);
        SIM_RELEASE_HVX;
        return rc;
    }

    printf("=== Harmony v4.1 Track 5B-FLUX2 ET_N/2=32 Fused SwiGLU Simulator Gate ===\n");
    int fails = 0;
    fails += test_etn2_vtcm_894_stress();

    const uint32_t M = 77u, N = 256u, N_out = 128u, K = 512u;
    float *X = (float *)memalign(128u, (size_t)M * K * sizeof(float));
    float *W = (float *)memalign(128u, (size_t)N * K * sizeof(float));
    const float inv_s = 1.0f / sqrtf((float)K);
    for (size_t i = 0u; i < (size_t)M * K; i++) X[i] = rng_f32(-1.4f, 1.4f);
    for (size_t i = 0u; i < (size_t)N * K; i++) W[i] = rng_f32(-inv_s, inv_s);

    uint32_t b_s8c = 0u;
    uint8_t *blob_s8c = build_etn2_s8_chained(W, N, K, K, 1, &b_s8c);
    fails += run_swiglu_4modes_1t_4t(&sess, "ETN2-2a S8_CHAINED+FWHT64 Direct-VTCM",
                                     blob_s8c, b_s8c, X, M, N_out, 1.25f, 0.9990);

    /* Also verify gemm_run(Q4_IMG_OP_FLAG_ETN2_SWIGLU_F32) delegation parity */
    {
        float *y_gemm = (float *)memalign(128u, (size_t)M * N_out * sizeof(float));
        float *y_ref  = (float *)memalign(128u, (size_t)M * N_out * sizeof(float));
        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w.base_va64   = (uint64_t)(uintptr_t)blob_s8c;
        gp.w.n_rows      = N;
        gp.w.k_cols      = K;
        gp.w.qtype       = Q4_QT_HVX_Q8_G64;
        gp.w.layout_mode = Q4_LAYOUT_HMX_CROTON_V2;
        gp.w.scale_group = Q4_SWZ_HMX_CROTON_V2_S8_ETN2;
        gp.w.reserved1   = b_s8c;
        gp.x_va          = (uint64_t)(uintptr_t)X;
        gp.y_va          = (uint64_t)(uintptr_t)y_gemm;
        gp.m_tokens      = M;
        gp.y_stride      = N_out;
        gp.flags         = Q4_IMG_OP_FLAG_ETN2_SWIGLU_F32;
        int rc_g = q4_img_gemm_run(&sess, &gp);
        gp.y_va  = (uint64_t)(uintptr_t)y_ref;
        gp.flags = Q4_IMG_OP_FLAG_ETN2_SWIGLU_F32 | Q4_IMG_OP_FLAG_REF_C;
        int rc_r = q4_img_gemm_run(&sess, &gp);
        double cg = 0.0; float eg = 0.0f; int ng_nan = 0;
        compute_f32_metrics(y_gemm, y_ref, (size_t)M * N_out, &cg, &eg, &ng_nan);
        int ok = (rc_g == Q4_OK && rc_r == Q4_OK && ng_nan == 0 && cg >= 0.9990);
        printf("[ETN2-2b] img_gemm_run(Q4_LAYOUT_HMX_CROTON_V2 + ETN2_SWIGLU_F32): cos=%.6f %s\n",
               cg, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(y_ref); free(y_gemm);
    }

    uint32_t b_s8g = 0u;
    uint8_t *blob_s8g = build_etn2_s8_g64(W, N, K, &b_s8g);
    fails += run_swiglu_4modes_1t_4t(&sess, "ETN2-3a S8_G64 L2-Hot Tile-Stream",
                                     blob_s8g, b_s8g, X, M, N_out, 1.0f, 0.9990);

    uint32_t b_w4 = 0u;
    uint8_t *blob_w4 = build_etn2_w4_svd(W, N, K, 32u, &b_w4);
    fails += run_swiglu_4modes_1t_4t(&sess, "ETN2-3b W4_G64_CROT+SVD-r32 L2-Hot",
                                     blob_w4, b_w4, X, M, N_out, 1.0f, 0.9950);

    fails += run_etn2_ab_width(&sess, "FLUX2", 9216u, AB_ALL_CHECK);
    fails += run_etn2_ab_width(&sess, "QWEN3", 9728u, AB_ALL_CHECK);
    fails += test_etn2_fail_closed(&sess, blob_s8c, b_s8c);

    printf("=== SUMMARY: v4.1 ET_N/2=32 SwiGLU sim fails=%d (%s) ===\n",
           fails, fails == 0 ? "ALL_PASS" : "FAILED");

    free(blob_w4); free(blob_s8g); free(blob_s8c); free(W); free(X);
    sim_pool_stop_mt(&sess);
    free(sess.worker_scr);
    SIM_RELEASE_HVX;
    return (fails == 0) ? 0 : 1;
}
