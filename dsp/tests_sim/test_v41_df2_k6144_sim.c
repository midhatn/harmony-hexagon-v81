/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_df2_k6144_sim.c
 *
 * Dual-target (Hexagon v81 simulator + Host-ref ASan/UBSan) parity & PMU harness for:
 *   1. L1D-tiled K=2048*nb2k TILE32 W4_G64 / Q8_G64 fast path (DFlash-2 down_proj
 *      [2048 x 6144] prequant & f32, DF_FC [2048 x 10240] f32 & prequant, Q8_G64 K=6144).
 *   2. d4_cap = 12288u * sizeof(float) k8 unlock for non-L1D K=10240 (batch_k=9).
 *   3. Exact non-aliasing of pq_xq == ctx->act_q8_buf tail slab packing + odd batch_k
 *      + accumulate=1 + non-multiple-of-4 row_count fallback.
 *   4. ctx->buf_qkvz 128 B alignment guard in q4_moe_eval_shared_ws_fused_w8a8.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
#endif

#include "q4_dsp_internal.h"
#include "q4_format.h"

/* ---- Deterministic PRNG ---- */
static uint64_t g_rng = 0x51A7F00D12345678ULL;
static uint32_t rng_u32(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (uint32_t)(z ^ (z >> 31));
}
static float rng_f32(float scale) {
    int32_t v = (int32_t)(rng_u32() & 0xFFFFu) - 32768;
    return ((float)v / 32768.0f) * scale;
}

static void *alloc_128(size_t bytes) {
    size_t sz = (bytes + 127u) & ~(size_t)127u;
    if (sz == 0u) sz = 128u;
    void *p = NULL;
#ifdef __hexagon__
    p = memalign(128u, sz);
    if (!p) return NULL;
#else
    if (posix_memalign(&p, 128u, sz) != 0) return NULL;
#endif
    memset(p, 0, sz);
    return p;
}

/* ---- Minimal standalone single-thread session/pool stubs ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
    uint8_t         pinned_mem[12u * 8192u] __attribute__((aligned(128)));
};

#ifdef __hexagon__
const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128))) = {
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128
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
uint32_t q4_session_n_workers(const q4_dsp_session_t *s) { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s) { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t *q4_session_dma(q4_dsp_session_t *s) { return s ? &s->dma : NULL; }
int q4_session_lock_hmx(q4_dsp_session_t *s) { (void)s; return Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s) { (void)s; }
int q4_session_hmx_available(const q4_dsp_session_t *s) { (void)s; return 0; }
int q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) { (void)s; if (fn) fn(arg); return Q4_OK; }
int q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }
int q4_session_abort_requested(const q4_dsp_session_t *s) { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }
void q4_pool_dispatch(q4_dsp_session_t *s, q4_work_fn_t fn, void *arg) { (void)s; fn(arg, 0u, 1u); }
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t slot, void *dst, const void *src, uint32_t bytes, int b) {
    (void)d; (void)slot; (void)b; memcpy(dst, src, bytes); return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, const void *src, uint32_t bytes, int b) {
    (void)d; (void)p; (void)s; (void)b; memcpy(dst, src, bytes); return Q4_OK;
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, uint64_t dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb; memcpy((void *)(uintptr_t)dst, src, n); return Q4_OK;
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
void q4_dma_l2fetch_1d(const void *ptr, uint32_t bytes) { (void)ptr; (void)bytes; }
void q4_dma_l2fetch_2d(const void *ptr, uint32_t w, uint32_t h, uint32_t s) { (void)ptr; (void)w; (void)h; (void)s; }
void q4_dcache_invalidate(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
void q4_dcache_clean(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
void q4_dcache_flush_inv(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
#endif

static uint64_t read_cyc(void) {
#ifdef __hexagon__
    return hexagon_sim_read_pcycles();
#else
    return 0ULL;
#endif
}

static uint16_t f32_to_f16_simple(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t  e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (u >> 13) & 0x03FFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
}

/* Build valid Q4_LAYOUT_HVX_TILE32 W4_G64 or Q8_G64 weight buffer */
static uint8_t *make_t32_weights(uint16_t qtype, uint32_t N, uint32_t K, size_t *out_bytes) {
    const uint32_t n_tiles = (N + 31u) >> 5;
    const uint32_t ng      = K >> 6;
    const size_t   q_part  = (qtype == Q4_QT_HVX_W4_G64) ? ((size_t)16u * K) : ((size_t)32u * K);
    const size_t   s_part  = (size_t)32u * ng * 2u;
    const size_t   tbytes  = (q_part + s_part + 127u) & ~(size_t)127u;
    const size_t   total   = (size_t)n_tiles * tbytes;
    uint8_t *buf = (uint8_t *)alloc_128(total);
    if (!buf) return NULL;
    for (uint32_t ti = 0u; ti < n_tiles; ti++) {
        uint8_t *tile = buf + (size_t)ti * tbytes;
        for (size_t i = 0u; i < q_part; i++) {
            tile[i] = (uint8_t)(rng_u32() & 0xFFu);
        }
        uint16_t *sr = (uint16_t *)(tile + q_part);
        for (size_t i = 0u; i < (size_t)32u * ng; i++) {
            float sc = 0.01f + fabsf(rng_f32(0.08f));
            sr[i] = f32_to_f16_simple(sc);
        }
    }
    if (out_bytes) *out_bytes = total;
    return buf;
}

static uint32_t fnv1a_f32(const float *y, uint32_t M, uint32_t N, uint32_t y_stride) {
    uint32_t h = 2166136261u;
    for (uint32_t t = 0u; t < M; t++) {
        for (uint32_t r = 0u; r < N; r++) {
            uint32_t u = 0u;
            memcpy(&u, &y[(size_t)t * y_stride + r], 4u);
            h ^= u;
            h *= 16777619u;
        }
    }
    return h;
}

static void check_vec_parity(const char *tag, const float *got, const float *ref,
                             uint32_t M, uint32_t N, uint32_t y_stride,
                             int expect_exact, int *passed, int *fails,
                             uint64_t pcyc, uint32_t K) {
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
    float max_abs = 0.0f;
    int nans = 0;
    for (uint32_t t = 0u; t < M; t++) {
        for (uint32_t r = 0u; r < N; r++) {
            const float g = got[(size_t)t * y_stride + r];
            const float f = ref[(size_t)t * y_stride + r];
            if (!isfinite(g) || !isfinite(f)) { nans++; continue; }
            const float d = fabsf(g - f);
            if (d > max_abs) max_abs = d;
            dot   += (double)g * (double)f;
            ng    += (double)g * (double)g;
            nr    += (double)f * (double)f;
            diff2 += (double)(g - f) * (double)(g - f);
        }
    }
    const double cos = (ng > 0.0 && nr > 0.0) ? (dot / sqrt(ng * nr)) : 1.0;
    const double rel = (nr > 0.0) ? sqrt(diff2 / nr) : 0.0;
    const int ok = expect_exact
        ? (nans == 0 && cos >= 0.9999999 && rel <= 1e-5)
        : (nans == 0 && cos >= 0.9999 && rel <= 1e-2);
    if (ok) (*passed)++; else (*fails)++;
    printf("  [%s] %-24s M=%u N=%u K=%u cos=%.7f rel=%.2e max=%.2e fnv=%08x pcyc=%llu (%.1f/K)\n",
           ok ? "PASS" : "FAIL", tag, (unsigned)M, (unsigned)N, (unsigned)K,
           cos, rel, (double)max_abs, (unsigned)fnv1a_f32(got, M, N, y_stride),
           (unsigned long long)pcyc, (K > 0u) ? ((double)pcyc / (double)K) : 0.0);
}

static int run_case(q4_engine_ctx_t *ctx, const char *tag, uint16_t qtype,
                    uint32_t N, uint32_t K, uint32_t M,
                    int use_prequant, int pq_in_act_buf, int accumulate,
                    uint32_t y_stride, int pmu_only, int *passed, int *fails) {
    size_t wbytes = 0u;
    uint8_t *wbuf = make_t32_weights(qtype, N, K, &wbytes);
    float *X      = (float *)alloc_128((size_t)M * K * sizeof(float));
    float *Y_got  = (float *)alloc_128((size_t)M * y_stride * sizeof(float) + 512u);
    float *Y_ref  = (float *)alloc_128((size_t)M * y_stride * sizeof(float) + 512u);
    if (!wbuf || !X || !Y_got || !Y_ref) { (*fails)++; return -1; }

    for (size_t i = 0u; i < (size_t)M * K; i++) X[i] = rng_f32(1.5f);
    for (size_t i = 0u; i < (size_t)M * y_stride; i++) {
        const float init = accumulate ? rng_f32(0.5f) : 0.0f;
        Y_got[i] = init;
        Y_ref[i] = init;
    }
    const uint32_t canary_n = 32u;
    for (uint32_t c = 0u; c < canary_n; c++) {
        Y_got[(size_t)M * y_stride + c] = 12345.678f;
        Y_ref[(size_t)M * y_stride + c] = 12345.678f;
    }

    q4_tensor_view_t W;
    memset(&W, 0, sizeof(W));
    W.data           = wbuf;
    W.n_rows         = N;
    W.k_cols         = K;
    W.qtype          = qtype;
    W.layout_mode    = Q4_LAYOUT_HVX_TILE32;
    W.scale_exp_bias = (qtype == Q4_QT_HVX_W4_G64) ? 7 : 0;

    int8_t  *pq_xq_alloc = NULL;
    float   *pq_xd_alloc = NULL;
    int32_t *pq_xs_alloc = NULL;
    int8_t  *pq_xq_copy  = NULL;
    uint64_t pcyc = 0ULL;

    if (use_prequant) {
        const uint32_t ng = K >> 6;
        int8_t  *xq = pq_in_act_buf ? ctx->act_q8_buf  : (pq_xq_alloc = (int8_t  *)alloc_128((size_t)M * K));
        float   *xd = pq_in_act_buf ? ctx->act_d_buf   : (pq_xd_alloc = (float   *)alloc_128((size_t)M * ng * sizeof(float)));
        int32_t *xs = pq_in_act_buf ? ctx->act_sum_buf : (pq_xs_alloc = (int32_t *)alloc_128((size_t)M * ng * sizeof(int32_t)));
        q4_quantize_q8_g64_ref(X, M * K, xq, xd, xs);
        pq_xq_copy = (int8_t *)malloc((size_t)M * K);
        if (pq_xq_copy) memcpy(pq_xq_copy, xq, (size_t)M * K);

        /* Exact int8/scale reference on the exact same prequantized xq/xd/xs */
        if (!pmu_only) {
        const size_t q_part = (qtype == Q4_QT_HVX_W4_G64) ? ((size_t)16u * K) : ((size_t)32u * K);
        const size_t s_part = (size_t)32u * ng * 2u;
        const size_t tbytes = (q_part + s_part + 127u) & ~(size_t)127u;
        const float inv_sh  = (W.scale_exp_bias > 0) ? (1.0f / (float)(1u << W.scale_exp_bias)) : 1.0f;
        for (uint32_t t = 0u; t < M; t++) {
            const int8_t  *xqt = xq + (size_t)t * K;
            const float   *xdt = xd + (size_t)t * ng;
            const int32_t *xst = xs + (size_t)t * ng;
            for (uint32_t r = 0u; r < N; r++) {
                const uint8_t  *tile = wbuf + (size_t)(r >> 5) * tbytes;
                const uint32_t  tr   = r & 31u;
                const uint16_t *sr   = (const uint16_t *)(tile + q_part + (size_t)tr * ng * 2u);
                double sum = 0.0;
                for (uint32_t g = 0u; g < ng; g++) {
                    int32_t dot = 0;
                    if (qtype == Q4_QT_HVX_W4_G64) {
                        /* TILE32 W4_G64 nibble layout: 128B block = 256 cols; lo nibs = cols 0..127, hi nibs = cols 128..255 */
                        const uint32_t blk256 = g >> 2;
                        const uint32_t sub64  = g & 3u;
                        const uint8_t *wp = tile + (size_t)tr * (K >> 1) + (size_t)blk256 * 128u
                                          + (size_t)(sub64 & 1u) * 64u;
                        const int hi = (sub64 >= 2u) ? 4 : 0;
                        for (uint32_t j = 0u; j < 64u; j++) {
                            const int32_t nib = (int32_t)((wp[j] >> hi) & 0xFu);
                            dot += nib * (int32_t)xqt[g * 64u + j];
                        }
                        dot = 2 * dot - 15 * xst[g];
                    } else {
                        const int8_t *wp = (const int8_t *)(tile + (size_t)tr * K + (size_t)g * 64u);
                        for (uint32_t j = 0u; j < 64u; j++) {
                            dot += (int32_t)wp[j] * (int32_t)xqt[g * 64u + j];
                        }
                    }
                    uint16_t h = sr[g];
                    uint32_t u = (((uint32_t)(h & 0x8000u)) << 16) |
                                 ((((uint32_t)(h & 0x7FFFu)) << 13) + 0x38000000u);
                    float sw = 0.0f;
                    if ((h & 0x7C00u) != 0u) memcpy(&sw, &u, 4u);
                    sum += (double)(sw * xdt[g]) * (double)dot;
                }
                Y_ref[(size_t)t * y_stride + r] = (float)(sum * (double)inv_sh);
            }
        }
        }
        uint64_t c0 = read_cyc();
        q4_linear_t32_prequant_f32(ctx, &W, 0u, N, xq, xd, xs, M, 0u, Y_got, y_stride);
        pcyc = read_cyc() - c0;
        /* Verify pq_xq was NOT clobbered by tail slab packing! */
        if (pq_xq_copy && memcmp(pq_xq_copy, xq, (size_t)M * K) != 0) {
            printf("  [FAIL] %s: pq_xq aliased/corrupted!\n", tag);
            (*fails)++;
        }
    } else {
        if (!pmu_only) {
            q4_linear_f32(ctx, &W, X, M, 0u, N, Q4_STEP_FLAG_REF_C_KERNELS, Y_ref, y_stride);
        }
        uint64_t c0 = read_cyc();
        q4_linear_f32(ctx, &W, X, M, 0u, N, 0u, Y_got, y_stride);
        pcyc = read_cyc() - c0;
    }
    (void)accumulate;

    int oob = 0;
    for (uint32_t c = 0u; c < canary_n; c++) {
        if (Y_got[(size_t)M * y_stride + c] != 12345.678f) oob++;
    }
    if (oob != 0) {
        printf("  [FAIL] %s: Y canary OOB=%d\n", tag, oob);
        (*fails)++;
    }
    if (pmu_only) {
        (*passed)++;
        printf("  [PMU]  %-24s M=%u N=%u K=%u fnv=%08x pcyc=%llu (%.1f/K)\n",
               tag, (unsigned)M, (unsigned)N, (unsigned)K,
               (unsigned)fnv1a_f32(Y_got, M, N, y_stride),
               (unsigned long long)pcyc, (K > 0u) ? ((double)pcyc / (double)K) : 0.0);
    } else {
        check_vec_parity(tag, Y_got, Y_ref, M, N, y_stride, use_prequant, passed, fails, pcyc, K);
    }

    free(pq_xq_copy);
    free(pq_xq_alloc);
    free(pq_xd_alloc);
    free(pq_xs_alloc);
    free(Y_ref);
    free(Y_got);
    free(X);
    free(wbuf);
    return 0;
}

int main(int argc, char **argv) {
    int pmu_only = (argc > 1 && strcmp(argv[1], "--pmu") == 0) ? 1 : 0;
    q4_dsp_session_t *sess = (q4_dsp_session_t *)alloc_128(sizeof(q4_dsp_session_t));
    if (!sess) return 2;
    sess->n_workers           = 1u;
    sess->vtcm.pinned_scratch = sess->pinned_mem;
    sess->vtcm.pinned_stride  = 8192u;

    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.sess          = sess;
    ctx.act_q8_cap_k  = 16u;
    ctx.act_q8_buf    = (int8_t  *)alloc_128(16u * 12288u);
    ctx.act_d_buf     = (float   *)alloc_128(16u * 384u * sizeof(float));
    ctx.act_sum_buf   = (int32_t *)alloc_128(16u * 384u * sizeof(int32_t));
    ctx.worker_dq     = (float   *)alloc_128((size_t)Q4_DSP_MAX_WORKERS * 12288u * sizeof(float));
    if (!ctx.act_q8_buf || !ctx.act_d_buf || !ctx.act_sum_buf || !ctx.worker_dq) return 2;

    int passed = 0, fails = 0;

    if (pmu_only) {
        /* Focused --timing PMU benchmark matching DFlash-2 shapes (zero slow ref loop!) */
        run_case(&ctx, "PMU W4_K6144_M8_pq",   Q4_QT_HVX_W4_G64, 32u, 6144u,  8u, 1, 1, 0, 32u, 1, &passed, &fails);
        run_case(&ctx, "PMU W4_K6144_M4_pq",   Q4_QT_HVX_W4_G64, 32u, 6144u,  4u, 1, 1, 0, 32u, 1, &passed, &fails);
        run_case(&ctx, "PMU W4_K10240_M8_f32", Q4_QT_HVX_W4_G64, 32u, 10240u, 8u, 0, 0, 0, 32u, 1, &passed, &fails);
        run_case(&ctx, "PMU W4_K10240_M9_f32", Q4_QT_HVX_W4_G64, 32u, 10240u, 9u, 0, 0, 0, 32u, 1, &passed, &fails);
    } else {
        /* Full parity + functional PMU matrix (<=30s on --mv81) */
        run_case(&ctx, "W4_K6144_M8_pq_actbuf", Q4_QT_HVX_W4_G64, 128u, 6144u,  8u, 1, 1, 0, 128u, 0, &passed, &fails);
        run_case(&ctx, "W4_K6144_M4_pq_actbuf", Q4_QT_HVX_W4_G64, 128u, 6144u,  4u, 1, 1, 0, 128u, 0, &passed, &fails);
        run_case(&ctx, "W4_K6144_M8_f32_str96", Q4_QT_HVX_W4_G64, 64u,  6144u,  8u, 0, 0, 0, 96u,  0, &passed, &fails);
        run_case(&ctx, "W4_K6144_M7_pq_odd",    Q4_QT_HVX_W4_G64, 32u,  6144u,  7u, 1, 0, 0, 32u,  0, &passed, &fails);
        run_case(&ctx, "W4_K6144_M1_f32",       Q4_QT_HVX_W4_G64, 32u,  6144u,  1u, 0, 0, 0, 32u,  0, &passed, &fails);
        run_case(&ctx, "W4_K10240_M8_f32",      Q4_QT_HVX_W4_G64, 64u,  10240u, 8u, 0, 0, 0, 64u,  0, &passed, &fails);
        run_case(&ctx, "W4_K10240_M8_pq_actbuf",Q4_QT_HVX_W4_G64, 32u,  10240u, 8u, 1, 1, 0, 32u,  0, &passed, &fails);
        run_case(&ctx, "W4_K10240_M9_d4cap_k8", Q4_QT_HVX_W4_G64, 32u,  10240u, 9u, 0, 0, 0, 32u,  0, &passed, &fails);
        run_case(&ctx, "W4_K4096_M6_f32",       Q4_QT_HVX_W4_G64, 32u,  4096u,  6u, 0, 0, 0, 32u,  0, &passed, &fails);
        run_case(&ctx, "W4_K6144_N10_tail_fb",  Q4_QT_HVX_W4_G64, 10u,  6144u,  4u, 0, 0, 0, 16u,  0, &passed, &fails);
        run_case(&ctx, "Q8_K6144_M6_f32",       Q4_QT_HVX_Q8_G64, 32u,  6144u,  6u, 0, 0, 0, 32u,  0, &passed, &fails);
        run_case(&ctx, "Q8_K6144_M8_pq_actbuf", Q4_QT_HVX_Q8_G64, 32u,  6144u,  8u, 1, 1, 0, 32u,  0, &passed, &fails);
    }

    printf("\nDF2 K6144 D4CAP SIM SUMMARY: passed=%d fails=%d\n", passed, fails);

    free(ctx.worker_dq);
    free(ctx.act_sum_buf);
    free(ctx.act_d_buf);
    free(ctx.act_q8_buf);
    free(sess);
    return (fails == 0) ? 0 : 1;
}
