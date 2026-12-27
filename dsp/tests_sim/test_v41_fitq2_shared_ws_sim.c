/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_fitq2_shared_ws_sim.c
 *
 * Hexagon v81 simulator A/B + parity harness for the V7-FITQ2 prefill shared expert
 * (q4_moe_eval_shared_ws -> q4_moe_eval_shared_ws_fused_w8a8 FITQ2 sibling).
 *
 *   - Loads REAL FTQ2 shared-expert blobs (w_sg, gate, up, down) of one layer from a
 *     record file extracted offline from a .q4rm (per tensor: 128 B q4_tensor_desc_t,
 *     u32 blob length + 124 B pad, blob padded to 128 B).
 *   - Runs the production entrypoint q4_moe_eval_shared_ws(ctx, 0, x, s_tok, USE_HMX, ...)
 *     and reports pcycles + HMX submit count (link against the base or the patched objects
 *     to get the before/after A/B with identical harness code).
 *   - --ref: parity vs an FP32 dequantized reference (rot_in/rot_out, SiLU, sigmoid gate)
 *     on sampled tokens; --replica: also runs the unfused fallback sequence explicitly
 *     (pair_ws gate/up -> SiLU*u -> ws down -> sigmoid gate) and compares on ALL tokens.
 *
 * Usage: hexagon-sim --mv81nc_1 [--timing] test.elf -- <weights.bin> [s_tok ...] [--ref] [--replica] [--no-sg]
 * (mv81nc_1 exposes 4 MiB VTCM in both functional and --timing modes; default dgb_1 has only 2 MiB.)
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_protos.h>
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#include <hexagon_types.h>
extern void *memalign(size_t alignment, size_t size);
#endif

#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#include "../../hw_quant/v4/fitq2_ref.h"

static int g_pass = 0;
static int g_fail = 0;

#define SHW_CHECK(cond, msg)                                                  \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            printf("  [FAIL] line %d: %s\n", __LINE__, (msg));                \
        }                                                                     \
    } while (0)

static void *xalloc128_raw(size_t sz) {
    if (sz == 0u) sz = 128u;
    size_t asz = (sz + 127u) & ~(size_t)127u;
#ifdef __hexagon__
    void *p = memalign(128u, asz);
#else
    void *p = NULL;
    if (posix_memalign(&p, 128u, asz) != 0) p = NULL;
#endif
    if (!p) {
        printf("[FATAL] OOM allocating %lu bytes\n", (unsigned long)asz);
        exit(2);
    }
    return p;
}

static void *xalloc128(size_t sz) {
    size_t asz = (sz == 0u) ? 128u : ((sz + 127u) & ~(size_t)127u);
    void *p = xalloc128_raw(asz);
    memset(p, 0, asz);
    return p;
}

static uint32_t xs32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float rand_sym_u(uint32_t *st) {
    /* Fast 3-sum Irwin-Hall approx Gaussian in ~[-1.5, 1.5] with ZERO libm calls. */
    const int32_t a = (int32_t)(xs32(st) & 0xFFFFu) - 32768;
    const int32_t b = (int32_t)(xs32(st) & 0xFFFFu) - 32768;
    const int32_t c = (int32_t)(xs32(st) & 0xFFFFu) - 32768;
    return (float)(a + b + c) * (1.0f / 65536.0f);
}

static void calc_err(const float *got, const float *ref, size_t n,
                     double *max_abs_out, double *rel_l2_out, double *cos_out) {
    double ma = 0.0, d2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double g = (double)got[i], r = (double)ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *max_abs_out = 1e30;
            *rel_l2_out  = 1e30;
            *cos_out     = -1.0;
            return;
        }
        double d = fabs(g - r);
        if (d > ma) ma = d;
        d2  += d * d;
        r2  += r * r;
        g2  += g * g;
        dot += g * r;
    }
    *max_abs_out = ma;
    *rel_l2_out  = (r2 > 0.0) ? sqrt(d2 / r2) : sqrt(d2);
    *cos_out     = (r2 > 0.0 && g2 > 0.0) ? (dot / sqrt(r2 * g2)) : ((r2 == 0.0 && g2 == 0.0) ? 1.0 : 0.0);
}

#ifdef __hexagon__
/* ---- Standalone Hexagon-sim runtime stubs (single worker, inline HMX submit) ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

static uint32_t g_hmx_submits = 0u;

const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128))) = {
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u
};

void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t scale_fp16, uint16_t bias_fp16) {
    uint32_t packed = ((uint32_t)bias_fp16 << 16) | (uint32_t)scale_fp16;
    for (uint32_t c = 0u; c < 32u; c++) dst_256b[c] = packed;
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_hmx_fill_bias_per_ch(uint32_t *dst_256b, const uint16_t *scale_32, const uint16_t *bias_32) {
    for (uint32_t c = 0u; c < 32u; c++) {
        uint16_t s = scale_32 ? scale_32[c] : 0x3C00u;
        uint16_t b = bias_32  ? bias_32[c]  : 0x0000u;
        dst_256b[c] = ((uint32_t)b << 16) | (uint32_t)s;
    }
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_dcache_invalidate(const void *p, size_t n) { (void)p; (void)n; }
void q4_dcache_clean(const void *p, size_t n)      { (void)p; (void)n; }
void q4_dcache_flush_inv(const void *p, size_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_1d(const void *p, uint32_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) {
    (void)p; (void)w; (void)h; (void)s;
}
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    memcpy(dst, src, n);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t n, void *dst, const void *src, uint32_t bytes, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, n, dst, src, bytes, sb);
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, uint64_t dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    memcpy((void *)(uintptr_t)dst, src, n);
    return Q4_OK;
}
int q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src,
                              uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)d; (void)s; (void)sb;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src;
    uint8_t *dp = (uint8_t *)dst;
    for (uint32_t r = 0u; r < h; ++r) memcpy(dp + (size_t)r * ds, sp + (size_t)r * ss, w);
    return Q4_OK;
}
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    uint32_t nw = sess ? sess->n_workers : 1u;
    if (nw == 0u) nw = 1u;
    for (uint32_t w = 0u; w < nw; ++w) fn(arg, w, nw);
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *s)      { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)          { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s)         { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)          { return s ? &s->dma : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s)                 { return (s && s->hmx_avail) ? Q4_OK : Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s)               { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s)      { return (s && s->hmx_avail) ? 1 : 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s;
    g_hmx_submits++;
    if (fn) fn(arg);
    return Q4_OK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s)                 { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s)    { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }
#endif

/* ---- Real-weight record loader ---- */
typedef struct {
    q4_tensor_desc_t td;
    q4_tensor_view_t tv;
    uint8_t         *blob;
    uint32_t         bytes;
} shw_tensor_t;

static int load_records(const char *path, shw_tensor_t *t4) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("[FATAL] cannot open %s\n", path);
        return -1;
    }
    for (int i = 0; i < 4; ++i) {
        uint8_t hdr[256];
        if (fread(hdr, 1u, 256u, f) != 256u) { fclose(f); return -1; }
        memcpy(&t4[i].td, hdr, 128u);
        uint32_t len = 0u;
        memcpy(&len, hdr + 128, 4u);
        const uint32_t padded = (len + 127u) & ~127u;
        t4[i].blob  = (uint8_t *)xalloc128_raw(padded);
        t4[i].bytes = len;
        if (fread(t4[i].blob, 1u, padded, f) != padded) { fclose(f); return -1; }
        q4_tensor_view_t *tv = &t4[i].tv;
        const q4_tensor_desc_t *td = &t4[i].td;
        memset(tv, 0, sizeof(*tv));
        tv->data            = t4[i].blob;
        tv->desc            = td;
        memcpy(tv->plane_off, td->plane_off, sizeof(tv->plane_off));
        tv->k_cols          = td->dims[0];
        tv->n_rows          = (td->n_dims >= 2u && td->dims[1]) ? td->dims[1] : 1u;
        tv->flags           = td->flags;
        tv->fwht_seed       = td->fwht_seed;
        tv->qtype           = td->qtype;
        tv->fwht_block_size = td->fwht_block_size;
        tv->layout_mode     = td->layout_mode;
        tv->scale_exp_bias  = td->scale_exp_bias;
    }
    fclose(f);
    return 0;
}

/* ---- FP32 dequantized reference (exact ring decode, 16x deduped) ---- */
static float *deq_ftq2(const uint8_t *blob) {
    q4_fitq2_mat_hdr_t h;
    memcpy(&h, blob, sizeof(h));
    const uint32_t K = h.n_cols, N = h.n_rows;
    float *Wf = (float *)xalloc128((size_t)N * K * sizeof(float));
    const fitq2_code_t *c = &FITQ2_CODES[h.code_id];
    const uint32_t W = h.tile_words;
    const uint32_t n_kt = K >> 4;
    const uint32_t nb = (N + 511u) >> 9;
    const uint32_t *tiles_all = (const uint32_t *)(const void *)(blob + h.tiles_off);
    const float *sr_all = (const float *)(const void *)(blob + h.srow_off);
    uint32_t tw[FITQ2_MAX_TILE_WORDS];
    uint8_t q256[256];
    memset(tw, 0, sizeof(tw));
    memset(q256, 0, sizeof(q256));
    for (uint32_t bi = 0u; bi < nb; ++bi) {
        const uint32_t *bt = tiles_all + (size_t)bi * n_kt * W * 32u;
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                for (uint32_t w = 0u; w < W; ++w) tw[w] = bt[(size_t)kt * W * 32u + w * 32u + lane];
                if (fitq2_decode_ring_s8(c, tw, 256u, q256, NULL) != FITQ2_OK) {
                    printf("[FATAL] fitq2_decode_ring_s8 failed\n");
                    exit(2);
                }
                for (uint32_t rr = 0u; rr < 16u; ++rr) {
                    const uint32_t r = bi * 512u + lane * 16u + rr;
                    if (r >= N) continue;
                    const float sc = sr_all[r] * h.unit_f32;
                    float *dst = Wf + (size_t)r * K + (size_t)kt * 16u;
                    for (uint32_t kk = 0u; kk < 16u; ++kk) dst[kk] = ((float)q256[rr * 16u + kk] - h.centre_f32) * sc;
                }
            }
        }
    }
    return Wf;
}

static float ref_dot(const float *a, const float *b, uint32_t n) {
#ifdef __hexagon__
    return q4_hvx_dot_f32_f32_v81(a, b, n);
#else
    double acc = 0.0;
    for (uint32_t i = 0u; i < n; ++i) acc += (double)a[i] * (double)b[i];
    return (float)acc;
#endif
}

static void ref_token(const shw_tensor_t *t4, const float *Wg, const float *Wu, const float *Wd,
                      const float *xt, float *y_out, float *s_x, float *s_g, float *s_u, float *s_y) {
    q4_fitq2_mat_hdr_t hg, hu, hd;
    memcpy(&hg, t4[1].blob, sizeof(hg));
    memcpy(&hu, t4[2].blob, sizeof(hu));
    memcpy(&hd, t4[3].blob, sizeof(hd));
    const uint8_t *gi = (hg.flags & Q4_FITQ2_FLAG_IN_SIGNS)  ? t4[1].blob + hg.insign_off  : NULL;
    const uint8_t *go = (hg.flags & Q4_FITQ2_FLAG_OUT_SIGNS) ? t4[1].blob + hg.outsign_off : NULL;
    const uint8_t *ui = (hu.flags & Q4_FITQ2_FLAG_IN_SIGNS)  ? t4[2].blob + hu.insign_off  : NULL;
    const uint8_t *uo = (hu.flags & Q4_FITQ2_FLAG_OUT_SIGNS) ? t4[2].blob + hu.outsign_off : NULL;
    const uint8_t *di = (hd.flags & Q4_FITQ2_FLAG_IN_SIGNS)  ? t4[3].blob + hd.insign_off  : NULL;
    const uint8_t *dout = (hd.flags & Q4_FITQ2_FLAG_OUT_SIGNS) ? t4[3].blob + hd.outsign_off : NULL;
    float sg = 1.0f;
    if (t4[0].tv.data) {
        double dp = 0.0;
        const float *sgw = (const float *)(const void *)t4[0].blob;
        for (uint32_t k = 0u; k < 2048u; ++k) dp += (double)sgw[k] * (double)xt[k];
        sg = (float)(1.0 / (1.0 + exp(-dp)));
    }
    memcpy(s_x, xt, 2048u * sizeof(float));
    q4_fitq_rot_in_inplace(s_x, 2048u, hg.rot_in, gi);
    for (uint32_t r = 0u; r < 512u; ++r) s_g[r] = ref_dot(Wg + (size_t)r * 2048u, s_x, 2048u);
    if (hg.rot_out > 1u || go) q4_fitq_rot_out_inplace(s_g, 512u, hg.rot_out, go);
    memcpy(s_x, xt, 2048u * sizeof(float));
    q4_fitq_rot_in_inplace(s_x, 2048u, hu.rot_in, ui);
    for (uint32_t r = 0u; r < 512u; ++r) s_u[r] = ref_dot(Wu + (size_t)r * 2048u, s_x, 2048u);
    if (hu.rot_out > 1u || uo) q4_fitq_rot_out_inplace(s_u, 512u, hu.rot_out, uo);
    for (uint32_t r = 0u; r < 512u; ++r) {
        const float g = s_g[r];
        s_g[r] = (g / (1.0f + expf(-g))) * s_u[r];
    }
    q4_fitq_rot_in_inplace(s_g, 512u, hd.rot_in, di);
    for (uint32_t r = 0u; r < 2048u; ++r) s_y[r] = ref_dot(Wd + (size_t)r * 512u, s_g, 512u);
    if (hd.rot_out > 1u || dout) q4_fitq_rot_out_inplace(s_y, 2048u, hd.rot_out, dout);
    for (uint32_t r = 0u; r < 2048u; ++r) y_out[r] = sg * s_y[r];
}

/* Explicit replica of the unfused moe_fused.c fallback (pair_ws -> SiLU*u -> ws down -> gate). */
static void run_replica(q4_engine_ctx_t *ctx, const shw_tensor_t *t4, const float *x, uint32_t s_tok,
                        float *scratch, float *y) {
    float *g_buf = scratch;
    float *u_buf = scratch + (size_t)s_tok * 512u;
    q4_linear_pair_ws_f32(ctx, &t4[1].tv, 512u, g_buf, 512u, &t4[2].tv, 512u, u_buf, 512u,
                          x, s_tok, Q4_STEP_FLAG_USE_HMX);
#ifdef __hexagon__
    q4_hvx_silu_mul_f32_v81(g_buf, u_buf, s_tok * 512u);
#else
    for (size_t i = 0u; i < (size_t)s_tok * 512u; ++i) g_buf[i] = (g_buf[i] / (1.0f + expf(-g_buf[i]))) * u_buf[i];
#endif
    q4_linear_ws_f32(ctx, &t4[3].tv, g_buf, s_tok, 0u, 2048u, Q4_STEP_FLAG_USE_HMX, y, 2048u);
    if (t4[0].tv.data) {
        const float *sgw = (const float *)(const void *)t4[0].blob;
        for (uint32_t t = 0u; t < s_tok; ++t) {
            const float dp = ref_dot(sgw, x + (size_t)t * 2048u, 2048u);
            const float sg = 1.0f / (1.0f + expf(-dp));
            float *yr = y + (size_t)t * 2048u;
            for (uint32_t r = 0u; r < 2048u; ++r) yr[r] *= sg;
        }
    }
}

static q4_engine_ctx_t g_ctx;

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *wpath = NULL;
    uint32_t stoks[8];
    uint32_t n_st = 0u;
    int do_ref = 0, do_rep = 0, no_sg = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--") == 0) continue;
        if (strcmp(argv[i], "--ref") == 0) do_ref = 1;
        else if (strcmp(argv[i], "--replica") == 0) do_rep = 1;
        else if (strcmp(argv[i], "--no-sg") == 0) no_sg = 1;
        else if (!wpath) wpath = argv[i];
        else if (n_st < 8u) stoks[n_st++] = (uint32_t)strtoul(argv[i], NULL, 10);
    }
    if (!wpath) {
        printf("usage: %s <shexp_L.bin> [s_tok ...] [--ref] [--replica]\n", argv[0]);
        return 2;
    }
    if (n_st == 0u) { stoks[0] = 512u; stoks[1] = 2048u; n_st = 2u; }

    q4_dsp_session_t *sess_ptr = NULL;
#ifdef __hexagon__
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    __asm__ volatile(
        "r0 = ssr\n\t"
        "r0 = setbit(r0, #26)\n\t"
        "ssr = r0\n\t"
        "isync\n\t"
        : : : "r0");
    const uint32_t vb      = __rdcfg(__vtcm_base);
    const uint32_t tcm_kb  = __rdcfg(__tcm_size) & 0xFFFFu;
    const uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm          = (uint8_t *)0x20000000u;
    uint32_t vtcm_mb       = tcm_kb >> 10;
    if (vtcm_mb > 8u) vtcm_mb = 8u;
    /* Map VTCM using 4 MiB TLB pages (page_size=0x20, matching SM8850 QuRT) so 4 MiB-page
     * VTCM planners (ws_slab_ex and shared_ws_fused_w8a8) never cross a 1 MiB page boundary. */
    if ((vtcm_mb & 3u) == 0u && vtcm_mb >= 4u) {
        for (uint32_t pg = 0u; pg < (vtcm_mb >> 2); ++pg) {
            add_translation_extended((int)(2u + pg), vtcm + (pg << 22),
                                     vtcm_pa + ((uint64_t)pg << 22),
                                     0x20u, 7u, 4u, 0u, 0u, 3u);
        }
    } else {
        for (uint32_t m = 0u; m < vtcm_mb; ++m) {
            add_translation_fixed((int)(2u + m), vtcm + (m << 20),
                                  (void *)(uint32_t)(vtcm_pa + ((uint64_t)m << 20)), 4, 7);
        }
    }
    printf("[SIM] vtcm_pa=0x%llx tcm_cfg_kb=%u mapped=%u MiB\n",
           (unsigned long long)vtcm_pa, (unsigned)tcm_kb, (unsigned)vtcm_mb);
    static struct q4_dsp_session sess;
    memset(&sess, 0, sizeof(sess));
    sess.n_workers           = 1u;
    sess.hmx_avail           = 1;
    sess.dma.udma_enabled    = 1;
    sess.vtcm.raw_ptr        = vtcm;
    sess.vtcm.raw_size       = vtcm_mb << 20;
    sess.vtcm.base           = vtcm;
    sess.vtcm.usable_size    = vtcm_mb << 20;
    sess.vtcm.overlay_base   = vtcm;
    sess.vtcm.overlay_bytes  = vtcm_mb << 20;
    sess.vtcm.pinned_scratch = vtcm;
    sess.vtcm.pinned_stride  = 8u * 1024u;
    sess_ptr = &sess;
#endif

    shw_tensor_t t4[4];
    memset(t4, 0, sizeof(t4));
    if (load_records(wpath, t4) != 0) {
        printf("[FATAL] bad weight record file\n");
        return 2;
    }
    for (int i = 1; i < 4; ++i) {
        q4_fitq2_mat_hdr_t h;
        memcpy(&h, t4[i].blob, sizeof(h));
        printf("[W] tid=%u qtype=%u layout=%u N=%u K=%u code=%u rot_in=%u rot_out=%u flags=0x%x W=%u\n",
               (unsigned)t4[i].td.tensor_id, (unsigned)t4[i].tv.qtype, (unsigned)t4[i].tv.layout_mode,
               (unsigned)t4[i].tv.n_rows, (unsigned)t4[i].tv.k_cols, (unsigned)h.code_id,
               (unsigned)h.rot_in, (unsigned)h.rot_out, (unsigned)h.flags, (unsigned)h.tile_words);
    }
    if (no_sg || t4[0].tv.qtype != Q4_QT_F32) {
        printf("[W] w_sg disabled (%s)\n", no_sg ? "--no-sg" : "non-F32");
        t4[0].tv.data = NULL;
    }

    static q4_rm_header_t rh;
    static q4_state_desc_t st;
    memset(&rh, 0, sizeof(rh));
    rh.magic = Q4_MAGIC_RM;
    rh.version = Q4_FORMAT_VERSION;
    rh.header_bytes = sizeof(rh);
    rh.n_layers = 1u;
    rh.hidden_size = 2048u;
    rh.expert_inter_size = 512u;
    rh.shared_inter_size = 512u;
    memset(&st, 0, sizeof(st));
    st.rm_header_vaddr = (uint64_t)(uintptr_t)&rh;

    q4_engine_ctx_t *ctx = &g_ctx;
    memset(ctx, 0, sizeof(*ctx));
    ctx->sess                = sess_ptr;
    ctx->state               = &st;
    ctx->rm_hdr              = &rh;
    ctx->max_batch_k         = 128u;
#ifdef __hexagon__
    ctx->hmx_i8_verified     = 1;
#endif
    ctx->buf_fwht_cap_elems  = 81920u;
    ctx->buf_fwht_rot        = (float *)xalloc128_raw((size_t)ctx->buf_fwht_cap_elems * sizeof(float));
    ctx->buf_qkvz_pool_elems = 5u * 1024u * 1024u / 4u;
    ctx->buf_qkvz            = (float *)xalloc128_raw(ctx->buf_qkvz_pool_elems * sizeof(float));
    ctx->buf_tmp_a           = ctx->buf_qkvz;
    ctx->worker_dq           = (float *)xalloc128_raw((size_t)Q4_DSP_MAX_WORKERS * 12288u * sizeof(float));
    ctx->buf_out             = (float *)xalloc128_raw((size_t)Q4_MAX_BATCH_K * 2048u * sizeof(float));
    ctx->layer_t[0][Q4_TID_FFN_GATE_INP_SHEXP] = t4[0].tv;
    ctx->layer_t[0][Q4_TID_FFN_GATE_SHEXP]     = t4[1].tv;
    ctx->layer_t[0][Q4_TID_FFN_UP_SHEXP]       = t4[2].tv;
    ctx->layer_t[0][Q4_TID_FFN_DOWN_SHEXP]     = t4[3].tv;

    float *Wg = NULL, *Wu = NULL, *Wd = NULL;
    float *s_x = NULL, *s_g = NULL, *s_u = NULL, *s_y = NULL;
    if (do_ref) {
        Wg = deq_ftq2(t4[1].blob);
        Wu = deq_ftq2(t4[2].blob);
        Wd = deq_ftq2(t4[3].blob);
        s_x = (float *)xalloc128(2048u * sizeof(float));
        s_g = (float *)xalloc128(512u * sizeof(float));
        s_u = (float *)xalloc128(512u * sizeof(float));
        s_y = (float *)xalloc128(2048u * sizeof(float));
    }

    for (uint32_t si = 0u; si < n_st; ++si) {
        const uint32_t S = stoks[si];
        uint32_t rng = 0x5EED0000u ^ S;
        float *x  = (float *)xalloc128_raw((size_t)S * 2048u * sizeof(float));
        float *sc = (float *)xalloc128_raw((size_t)S * 1024u * sizeof(float));
        float *y  = (float *)xalloc128_raw((size_t)S * 2048u * sizeof(float));
        /* Fast realistic heavy-tailed hidden state (16 distinct tokens + HVX-tiled across S,
         * ZERO libm calls -> <0.5M init pcycles even at S=2048 under --timing!). */
        static float ch_sc[2048];
        for (uint32_t c = 0u; c < 2048u; ++c) {
            float g = rand_sym_u(&rng);
            float sc_c = 1.0f + 0.5f * g + 0.125f * g * g;
            if (sc_c < 0.2f) sc_c = 0.2f;
            if ((c & 255u) == 17u) sc_c *= 8.0f;
            ch_sc[c] = sc_c;
        }
        const uint32_t n_seed = (do_ref || do_rep) ? ((S < 16u) ? S : 16u) : ((S < 4u) ? S : 4u);
        for (uint32_t t = 0u; t < n_seed; ++t) {
            float *xr = x + (size_t)t * 2048u;
            for (uint32_t c = 0u; c < 2048u; ++c) xr[c] = rand_sym_u(&rng) * ch_sc[c];
        }
        for (uint32_t t = n_seed; t < S; ++t) {
            const float *src = x + (size_t)(t % n_seed) * 2048u;
            float       *dst = x + (size_t)t * 2048u;
#ifdef __hexagon__
            q4_hvx_memcpy_128b_v81(dst, src, 64u);
#else
            memcpy(dst, src, 2048u * sizeof(float));
#endif
        }
        /* Sentinel in scratch[0..3]: fused path NEVER touches g_buf/u_buf DDR scratch! */
        const uint32_t sent = 0x5A5AA5A5u;
        memcpy(sc, &sent, sizeof(sent));
#ifdef __hexagon__
        printf("[INIT] s_tok=%u ready @pcyc=%llu\n", (unsigned)S, hexagon_sim_read_pcycles());
        const uint32_t sub0 = g_hmx_submits;
        const unsigned long long c0 = hexagon_sim_read_pcycles();
#endif
        int rc = q4_moe_eval_shared_ws(ctx, 0u, x, S, Q4_STEP_FLAG_USE_HMX, sc, y, NULL);
        uint32_t sc0_after = 0u;
        memcpy(&sc0_after, sc, sizeof(sc0_after));
        const int took_fused = (sc0_after == sent) ? 1 : 0;
#ifdef __hexagon__
        const unsigned long long cyc = hexagon_sim_read_pcycles() - c0;
        const uint32_t subs = g_hmx_submits - sub0;
        printf("[PMU] s_tok=%u q4_moe_eval_shared_ws rc=%d pcycles=%llu (%.0f cyc/tok) hmx_submits=%u [%s]\n",
               (unsigned)S, rc, cyc, (double)cyc / (double)S, (unsigned)subs,
               took_fused ? "FITQ2 fused path" : "unfused fallback");
#else
        printf("[HOST] s_tok=%u q4_moe_eval_shared_ws rc=%d [%s]\n",
               (unsigned)S, rc, took_fused ? "FITQ2 fused path" : "unfused fallback");
#endif
        SHW_CHECK(rc == Q4_OK, "q4_moe_eval_shared_ws returned Q4_OK");

        if (do_ref) {
            const uint32_t n_ref = 8u;
            float *yr = (float *)xalloc128((size_t)n_ref * 2048u * sizeof(float));
            float *yg = (float *)xalloc128((size_t)n_ref * 2048u * sizeof(float));
            for (uint32_t i = 0u; i < n_ref; ++i) {
                const uint32_t t = (i + 1u == n_ref) ? (S - 1u) : (i * (S / n_ref) + (i * 7u) % 13u);
                ref_token(t4, Wg, Wu, Wd, x + (size_t)t * 2048u, yr + (size_t)i * 2048u, s_x, s_g, s_u, s_y);
                memcpy(yg + (size_t)i * 2048u, y + (size_t)t * 2048u, 2048u * sizeof(float));
            }
            double ma, rl, cs;
            calc_err(yg, yr, (size_t)n_ref * 2048u, &ma, &rl, &cs);
            double rmax = 0.0;
            for (size_t i = 0u; i < (size_t)n_ref * 2048u; ++i) if (fabs((double)yr[i]) > rmax) rmax = fabs((double)yr[i]);
            printf("[REF] s_tok=%u vs FP32 ref (%u sampled tokens): cos=%.7f rel_l2=%.3e max_abs=%.4e (ref max |y|=%.4e)\n",
                   (unsigned)S, (unsigned)n_ref, cs, rl, ma, rmax);
            SHW_CHECK(cs >= 0.9995, "shared expert parity vs FP32 reference (cos >= 0.9995)");
            free(yg); free(yr);
        }
        if (do_rep) {
            float *y2 = (float *)xalloc128((size_t)S * 2048u * sizeof(float));
#ifdef __hexagon__
            const unsigned long long r0 = hexagon_sim_read_pcycles();
#endif
            run_replica(ctx, t4, x, S, sc, y2);
#ifdef __hexagon__
            printf("[PMU] s_tok=%u explicit unfused replica pcycles=%llu\n", (unsigned)S,
                   hexagon_sim_read_pcycles() - r0);
#endif
            double ma, rl, cs;
            calc_err(y, y2, (size_t)S * 2048u, &ma, &rl, &cs);
            printf("[A/B] s_tok=%u production vs unfused replica (ALL %u tokens): cos=%.7f rel_l2=%.3e max_abs=%.4e\n",
                   (unsigned)S, (unsigned)S, cs, rl, ma);
            SHW_CHECK(cs >= 0.9995, "production vs unfused replica cos >= 0.9995");
            free(y2);
        }
        free(y); free(sc); free(x);
    }
    free(s_y); free(s_u); free(s_g); free(s_x);
    free(Wd); free(Wu); free(Wg);
    free(ctx->buf_out); free(ctx->worker_dq); free(ctx->buf_qkvz); free(ctx->buf_fwht_rot);
    for (int i = 0; i < 4; ++i) free(t4[i].blob);
    printf("\nV41 FITQ2 SHARED_WS SIM SUMMARY: passed=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
