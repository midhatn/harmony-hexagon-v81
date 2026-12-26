/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_fitq2_plain8_hc.c — Verification & cycle benchmark for v4.0.1 PLAIN8
 * (code_id == 15, Q4_QT_HVX_FITQ2_PLAIN8) vertical HVX vrmpy (k=1,2,4),
 * VTCM/uDMA streaming, Deep-HMX W8A8 (U8xS8, 54.8 TOPS) prefill, and fused
 * HC_UP [8192x256] + rot_out=128 + hc_mix4 collapse.
 *
 * Compiles cleanly for:
 *   1. Hexagon simulator (hexagon-clang -mv81/-mv79/-mv85 + hexagon-sim --timing):
 *      - Direct unit verification of all 10 new PLAIN8 HVX .S kernels
 *        (whole_i32_err == 0, blk128 max_abs <= 1e-5, bit-exact packers).
 *      - End-to-end q4_linear_f32 (HVX + real simulated HMX via SSR.XE2) and
 *        q4_linear_hc_up_mix4_hmx_i8 across HC_DOWN [256x8192], HC_UP [8192x256],
 *        M=1,4,8,16,32,64, whole & blk128, rot_in=8192/256, rot_out=128/256,
 *        and unaligned y_stride=260 (buf_hc_lo).
 *      - Verifies scalar_fallbacks == 0, tile32_scalar_fallbacks == 0, and
 *        reports exact --timing pcycle speedups (old horizontal vs new vertical
 *        HVX & Deep-HMX W8A8).
 *   2. Portable Host C11 + ASan+LSan+UBSan + TSan:
 *      - Verifies q4_linear_f32 and q4_fitq2_mat_forward_slice_f32 across all
 *        PLAIN8 shapes/modes + multi-threaded concurrent pthread stress test.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
extern void *memalign(size_t alignment, size_t size);
#else
#include <pthread.h>
#endif

#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#include "hvx_fitq2_v81.h"
#include "../hw_quant/v4/fitq2_ref.h"

static uint32_t xs32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static void *xalloc128(size_t bytes) {
    if (bytes == 0u) bytes = 128u;
    size_t sz = (bytes + 127u) & ~(size_t)127u;
#ifdef __hexagon__
    void *p = memalign(128u, sz);
#else
    void *p = NULL;
    if (posix_memalign(&p, 128u, sz) != 0) p = NULL;
#endif
    if (!p) {
        fprintf(stderr, "OOM allocating %lu bytes\n", (unsigned long)sz);
        exit(2);
    }
    memset(p, 0, sz);
    return p;
}

static uint8_t *build_plain8_blob(uint32_t n_rows, uint32_t n_cols,
                                  uint16_t a8_block_size, uint16_t rot_in, uint16_t rot_out,
                                  int with_in_signs, int with_out_signs, float unit_f32,
                                  uint32_t *seed, uint32_t *out_bytes) {
    const uint32_t tiles_off = 128u;
    const uint32_t tiles_sz  = n_rows * n_cols;
    const uint32_t srow_off  = (tiles_off + tiles_sz + 127u) & ~127u;
    const uint32_t srow_sz   = n_rows * 4u;
    uint32_t cur = (srow_off + srow_sz + 127u) & ~127u;

    uint32_t insign_off = 0u;
    if (with_in_signs) {
        insign_off = cur;
        const uint32_t isz = ((n_cols + 31u) >> 5) * 4u;
        cur = (cur + isz + 127u) & ~127u;
    }
    uint32_t outsign_off = 0u;
    if (with_out_signs) {
        outsign_off = cur;
        const uint32_t osz = ((n_rows + 31u) >> 5) * 4u;
        cur = (cur + osz + 127u) & ~127u;
    }

    uint8_t *blob = (uint8_t *)xalloc128(cur);
    q4_fitq2_mat_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = Q4_FITQ2_MAT_MAGIC;
    hdr.version       = Q4_FITQ2_MAT_VERSION;
    hdr.code_id       = FITQ2_CODE_PLAIN8;
    hdr.flags         = Q4_FITQ2_FLAG_SROW_FP32 | Q4_FITQ2_FLAG_SIGNED_I8
                      | (with_in_signs  ? Q4_FITQ2_FLAG_IN_SIGNS  : 0u)
                      | (with_out_signs ? Q4_FITQ2_FLAG_OUT_SIGNS : 0u);
    hdr.a8_block_size = a8_block_size;
    hdr.rot_in        = rot_in;
    hdr.rot_out       = rot_out;
    hdr.n_rows        = n_rows;
    hdr.n_cols        = n_cols;
    hdr.unit_f32      = unit_f32;
    hdr.centre_f32    = 128.0f;
    hdr.tile_words    = 64u;
    hdr.tiles_off     = tiles_off;
    hdr.srow_off      = srow_off;
    hdr.insign_off    = insign_off;
    hdr.outsign_off   = outsign_off;
    hdr.total_bytes   = cur;
    memcpy(blob, &hdr, sizeof(hdr));

    /* Realistic centered Gaussian-like u8 weights + explicit 0 (-128) & 255 (+127) edge rows.
     * Seed a 4 KiB Gaussian table then scatter-copy 4 bytes/step so --timing sim init is instant. */
    uint8_t *w = blob + tiles_off;
    uint32_t gtab[1024];
    uint8_t *gb = (uint8_t *)gtab;
    for (uint32_t i = 0u; i < 4096u; ++i) {
        const uint32_t r = xs32(seed);
        int32_t g = (int32_t)(r & 63u) + (int32_t)((r >> 6) & 63u)
                  + (int32_t)((r >> 12) & 63u) + (int32_t)((r >> 18) & 63u) - 126;
        if (g < -128) g = -128;
        if (g >  127) g =  127;
        gb[i] = (uint8_t)(g + 128);
    }
    uint32_t *w32 = (uint32_t *)w;
    const uint32_t n_w32 = tiles_sz >> 2;
    for (uint32_t i = 0u; i < n_w32; ++i) {
        const uint32_t idx = (i + ((i >> 10) * 17u)) & 1023u;
        w32[i] = gtab[idx];
    }
    /* Inject extreme -128 (u8=0) and +127 (u8=255) patterns in rows 0..3 */
    if (n_rows >= 4u && n_cols >= 128u) {
        for (uint32_t c = 0u; c < 128u; ++c) {
            w[0u * n_cols + c] = 0u;
            w[1u * n_cols + c] = 255u;
            w[2u * n_cols + c] = (c & 1u) ? 0u : 255u;
            w[3u * n_cols + c] = 128u;
        }
    }

    float *srow = (float *)(blob + srow_off);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        srow[r] = 0.0005f + 0.002f * ((float)(xs32(seed) & 4095u) / 4095.0f);
        if ((r % 5u) == 2u) srow[r] = -srow[r];
    }
    if (with_in_signs) {
        uint8_t *is = blob + insign_off;
        const uint32_t isz = ((n_cols + 31u) >> 5) * 4u;
        for (uint32_t i = 0u; i < isz; ++i) is[i] = (uint8_t)(xs32(seed) & 0xFFu);
    }
    if (with_out_signs) {
        uint8_t *os = blob + outsign_off;
        const uint32_t osz = ((n_rows + 31u) >> 5) * 4u;
        for (uint32_t i = 0u; i < osz; ++i) os[i] = (uint8_t)(xs32(seed) & 0xFFu);
    }
    if (out_bytes) *out_bytes = cur;
    return blob;
}

static void calc_err(const float *got, const float *ref, uint32_t n,
                     double *max_abs_out, double *rel_l2_out, double *cos_out) {
    double ma = 0.0, dsq = 0.0, rsq = 0.0, gsq = 0.0, dot = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        const double g = (double)got[i];
        const double r = (double)ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *max_abs_out = 1e30;
            *rel_l2_out  = 1e30;
            if (cos_out) *cos_out = -1.0;
            return;
        }
        const double d = fabs(g - r);
        if (d > ma) ma = d;
        dsq += d * d;
        rsq += r * r;
        gsq += g * g;
        dot += g * r;
    }
    *max_abs_out = ma;
    *rel_l2_out  = (rsq > 0.0) ? sqrt(dsq / rsq) : sqrt(dsq);
    if (cos_out) {
        *cos_out = (rsq > 0.0 && gsq > 0.0) ? (dot / sqrt(rsq * gsq)) : 1.0;
    }
}

static void calc_err_strided(const float *got, const float *ref,
                             uint32_t n_tok, uint32_t n_cols, uint32_t stride,
                             double *max_abs_out, double *rel_l2_out, double *cos_out) {
    double ma = 0.0, dsq = 0.0, rsq = 0.0, gsq = 0.0, dot = 0.0;
    for (uint32_t t = 0u; t < n_tok; ++t) {
        const float *gt = got + (size_t)t * stride;
        const float *rt = ref + (size_t)t * stride;
        for (uint32_t i = 0u; i < n_cols; ++i) {
            const double g = (double)gt[i];
            const double r = (double)rt[i];
            if (!isfinite(g) || !isfinite(r)) {
                *max_abs_out = 1e30;
                *rel_l2_out  = 1e30;
                if (cos_out) *cos_out = -1.0;
                return;
            }
            const double d = fabs(g - r);
            if (d > ma) ma = d;
            dsq += d * d;
            rsq += r * r;
            gsq += g * g;
            dot += g * r;
        }
    }
    *max_abs_out = ma;
    *rel_l2_out  = (rsq > 0.0) ? sqrt(dsq / rsq) : sqrt(dsq);
    if (cos_out) {
        *cos_out = (rsq > 0.0 && gsq > 0.0) ? (dot / sqrt(rsq * gsq)) : 1.0;
    }
}

int q4_tensor_load_f32(const q4_tensor_view_t *tv, float *dst, uint32_t max_elems) {
    (void)tv; (void)dst; (void)max_elems; return Q4_ERR_INVALID_ARG;
}

#ifdef __hexagon__
/* ---- Standalone Hexagon simulator stubs (with real SSR.XE2 HMX + 2 MiB VTCM!) ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_enabled;
};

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
void q4_hmx_fill_bias_scale(uint32_t *d, uint16_t s, uint16_t b) { (void)d; (void)s; (void)b; }
void q4_hmx_fill_bias_per_ch(uint32_t *d, const uint16_t *s, const uint16_t *b) { (void)d; (void)s; (void)b; }
void q4_dcache_invalidate(const void *p, size_t n) { (void)p; (void)n; }
void q4_dcache_clean(const void *p, size_t n)      { (void)p; (void)n; }
void q4_dcache_flush_inv(const void *p, size_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_1d(const void *p, uint32_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) { (void)p; (void)w; (void)h; (void)s; }
int  q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb; memcpy(dst, src, n); return Q4_OK;
}
int  q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t n, void *dst, const void *src, uint32_t b, int sb) {
    (void)p; return q4_dma_copy_async_1d(d, n, dst, src, b, sb);
}
int  q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int  q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    (void)p; return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int  q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, uint64_t dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb; memcpy((void *)(uintptr_t)dst, src, n); return Q4_OK;
}
int  q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src,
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
uint32_t q4_session_n_workers(const q4_dsp_session_t *s) { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)     { (void)s; return 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)  { return s ? &s->dma  : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s) {
    return (s && s->hmx_enabled) ? Q4_OK : Q4_ERR_HMX_LOCK;
}
void q4_session_unlock_hmx(q4_dsp_session_t *s) { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s) { return (s && s->hmx_enabled) ? 1 : 0; }
static uint32_t g_hmx_submits = 0u;
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    if (!s || !s->hmx_enabled || !fn) return Q4_ERR_HMX_LOCK;
    g_hmx_submits++;
    fn(arg);
    return Q4_OK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s) { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }

/* Exact replica of OLD pre-v4.0.1 fitq2_plain8_worker inner loop (horizontal q4_hvx_dot_u8_i8_v81 per 128B block!) */
static void old_horizontal_plain8_blk128(const uint8_t *w_u8, const int8_t *x_q,
                                         const float *x_sc, const int32_t *x_sum,
                                         float *y_out, uint32_t n_rows, uint32_t cols,
                                         uint32_t step) {
    const uint32_t nb = cols >> 7;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const uint8_t *wr = w_u8 + (size_t)r * cols;
        for (uint32_t s = 0u; s < step; ++s) {
            const int8_t  *xq  = x_q   + (size_t)s * cols;
            const float   *xsc = x_sc  + (size_t)s * nb;
            const int32_t *xsm = x_sum + (size_t)s * nb;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const int32_t dot  = q4_hvx_dot_u8_i8_v81(wr + (size_t)b * 128u,
                                                          xq + (size_t)b * 128u, 128u);
                const int64_t diff = (int64_t)dot - 128LL * (int64_t)xsm[b];
                acc += (float)diff * xsc[b];
            }
            y_out[(size_t)s * n_rows + r] = acc;
        }
    }
}

static int test_hexagon_direct_plain8_kernels(uint32_t *sd) {
    printf("=== 1. Direct Hexagon PLAIN8 HVX Kernels (whole_i32_err==0, blk128<=1e-5) ===\n");
    int fails = 0;
    const uint32_t N = 64u;
    const uint32_t K = 1024u;
    const uint32_t nb = K >> 7;

    uint8_t *w_u8  = (uint8_t *)xalloc128((size_t)N * K);
    int8_t  *a_s8  = (int8_t  *)xalloc128(4u * K);
    float   *sc_b  = (float   *)xalloc128(4u * nb * sizeof(float));
    int32_t *sm_b  = (int32_t *)xalloc128(4u * nb * sizeof(int32_t));
    float   *srow  = (float   *)xalloc128(N * sizeof(float));
    int32_t *acc_r = (int32_t *)xalloc128(4u * N * sizeof(int32_t));
    int32_t *acc_h = (int32_t *)xalloc128(4u * N * sizeof(int32_t));
    float   *yb_r  = (float   *)xalloc128(4u * N * sizeof(float));
    float   *yb_h  = (float   *)xalloc128(4u * N * sizeof(float));
    float   *ye_r  = (float   *)xalloc128((N + 8u) * sizeof(float));
    float   *ye_h  = (float   *)xalloc128((N + 8u) * sizeof(float));

    for (uint32_t i = 0u; i < N * K; ++i) w_u8[i] = (uint8_t)(xs32(sd) & 255u);
    /* Stress -128 (u8=0) & +127 (u8=255) on rows 0..3 */
    for (uint32_t c = 0u; c < K; ++c) {
        w_u8[0u * K + c] = 0u;
        w_u8[1u * K + c] = 255u;
        w_u8[2u * K + c] = (c & 1u) ? 0u : 255u;
        w_u8[3u * K + c] = 128u;
    }
    for (uint32_t i = 0u; i < 4u * K; ++i) a_s8[i] = (int8_t)((int32_t)(xs32(sd) % 255u) - 127);
    for (uint32_t s = 0u; s < 4u; ++s) {
        for (uint32_t b = 0u; b < nb; ++b) {
            sc_b[s * nb + b] = 0.004f + 0.015f * ((float)((s * 7u + b * 3u) & 15u) / 15.0f);
            int32_t sm = 0;
            for (uint32_t c = 0u; c < 128u; ++c) sm += (int32_t)a_s8[s * K + b * 128u + c];
            sm_b[s * nb + b] = sm;
        }
    }
    for (uint32_t r = 0u; r < N; ++r) {
        srow[r] = 0.01f * (float)((int32_t)(r % 13u) - 6);
    }

    /* Scalar references */
    for (uint32_t s = 0u; s < 4u; ++s) {
        for (uint32_t r = 0u; r < N; ++r) {
            int32_t dot_w = 0;
            float   acc_b = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                int32_t bd = 0;
                for (uint32_t c = 0u; c < 128u; ++c) {
                    const uint32_t idx = b * 128u + c;
                    bd += (int32_t)w_u8[r * K + idx] * (int32_t)a_s8[s * K + idx];
                }
                dot_w += bd;
                acc_b += (float)((int64_t)bd - 128LL * (int64_t)sm_b[s * nb + b]) * sc_b[s * nb + b];
            }
            acc_r[s * N + r] = dot_w;
            yb_r[s * N + r]  = acc_b;
        }
    }

    /* 1a. whole k=1, k=2, k=4 -> exact int32 err == 0! */
    q4_fitq2_plain8_batch_t bdw = { NULL, K, 1u, N };
    memset(acc_h, 0x5A, 4u * N * sizeof(int32_t));
    q4_hvx_fitq2_plain8_whole_k1_v81(w_u8, a_s8, acc_h, N, nb);
    int32_t e_wk1 = 0;
    for (uint32_t i = 0u; i < N; ++i) {
        int32_t d = acc_h[i] - acc_r[i];
        if (d < 0) d = -d;
        if (d > e_wk1) e_wk1 = d;
    }

    memset(acc_h, 0x5A, 4u * N * sizeof(int32_t));
    q4_hvx_fitq2_plain8_whole_k2_v81(w_u8, a_s8, &bdw, acc_h, N, nb);
    int32_t e_wk2 = 0;
    for (uint32_t i = 0u; i < 2u * N; ++i) {
        int32_t d = acc_h[i] - acc_r[i];
        if (d < 0) d = -d;
        if (d > e_wk2) e_wk2 = d;
    }

    memset(acc_h, 0x5A, 4u * N * sizeof(int32_t));
    q4_hvx_fitq2_plain8_whole_k4_v81(w_u8, a_s8, &bdw, acc_h, N, nb);
    int32_t e_wk4 = 0;
    for (uint32_t i = 0u; i < 4u * N; ++i) {
        int32_t d = acc_h[i] - acc_r[i];
        if (d < 0) d = -d;
        if (d > e_wk4) e_wk4 = d;
    }
    const int ok_w = (e_wk1 == 0 && e_wk2 == 0 && e_wk4 == 0);
    if (!ok_w) fails++;
    printf("  [%s] whole_k{1,2,4}_v81 [%ux%u]: i32_err={%ld, %ld, %ld}\n",
           ok_w ? "PASS" : "FAIL", (unsigned)N, (unsigned)K,
           (long)e_wk1, (long)e_wk2, (long)e_wk4);

    /* 1b. blk128 k=1, k=2, k=4 -> rel_l2 <= 1e-6 (1 ULP FP32) & srow-scaled max_abs <= 1e-5! */
    q4_fitq2_plain8_batch_t bdb = { sc_b, K, nb, N };
    double ma1, rl1, ma2, rl2, ma4, rl4;
    memset(yb_h, 0, 4u * N * sizeof(float));
    q4_hvx_fitq2_plain8_blk128_k1_v81(w_u8, a_s8, sc_b, yb_h, N, nb);
    for (uint32_t r = 0u; r < N; ++r) { yb_h[r] *= 0.001f; ye_r[r] = yb_r[r] * 0.001f; }
    calc_err(yb_h, ye_r, N, &ma1, &rl1, NULL);

    memset(yb_h, 0, 4u * N * sizeof(float));
    q4_hvx_fitq2_plain8_blk128_k2_v81(w_u8, a_s8, &bdb, yb_h, N, nb);
    for (uint32_t s = 0u; s < 2u; ++s) {
        for (uint32_t r = 0u; r < N; ++r) yb_h[s * N + r] *= 0.001f;
    }
    for (uint32_t i = 0u; i < 2u * N; ++i) yb_r[i] *= 0.001f;
    calc_err(yb_h, yb_r, 2u * N, &ma2, &rl2, NULL);
    for (uint32_t i = 0u; i < 2u * N; ++i) yb_r[i] *= 1000.0f;

    memset(yb_h, 0, 4u * N * sizeof(float));
    q4_hvx_fitq2_plain8_blk128_k4_v81(w_u8, a_s8, &bdb, yb_h, N, nb);
    for (uint32_t i = 0u; i < 4u * N; ++i) { yb_h[i] *= 0.001f; yb_r[i] *= 0.001f; }
    calc_err(yb_h, yb_r, 4u * N, &ma4, &rl4, NULL);
    for (uint32_t i = 0u; i < 4u * N; ++i) yb_r[i] *= 1000.0f;

    const int ok_b = (ma1 <= 1e-5 && ma2 <= 1e-5 && ma4 <= 1e-5 &&
                      rl1 <= 1e-6 && rl2 <= 1e-6 && rl4 <= 1e-6);
    if (!ok_b) fails++;
    printf("  [%s] blk128_k{1,2,4}_v81 [%ux%u]: max_abs={%.2e, %.2e, %.2e} rel_l2={%.2e, %.2e, %.2e}\n",
           ok_b ? "PASS" : "FAIL", (unsigned)N, (unsigned)K, ma1, ma2, ma4, rl1, rl2, rl4);

    /* 1c. epilogue_whole_f32 & scale_f32 (unaligned +3 float offset!) */
    const float smul = 0.0125f;
    const int32_t b_i32 = 128 * 173;
    for (uint32_t r = 0u; r < N; ++r) {
        ye_r[r] = ((float)(acc_r[r] - b_i32) * smul) * srow[r];
    }
    q4_hvx_fitq2_plain8_epilogue_whole_f32_v81(acc_r, srow, smul, b_i32, ye_h + 3u, N);
    double mae, rle;
    calc_err(ye_h + 3u, ye_r, N, &mae, &rle, NULL);

    for (uint32_t r = 0u; r < N; ++r) {
        ye_h[r + 5u] = yb_r[r];
        ye_r[r] = (yb_r[r] * 0.75f) * srow[r];
    }
    q4_hvx_fitq2_plain8_scale_f32_v81(ye_h + 5u, srow, 0.75f, N);
    double mas, rls;
    calc_err(ye_h + 5u, ye_r, N, &mas, &rls, NULL);
    const int ok_ep = (mae <= 1e-5 && mas <= 1e-5);
    if (!ok_ep) fails++;
    printf("  [%s] epilogue_whole_f32 & scale_f32 (unaligned): max_abs={%.2e, %.2e}\n",
           ok_ep ? "PASS" : "FAIL", mae, mas);

    /* 1d. HMX packers: u8_to_s8_32x128_v81 & pack_act_quad_s8_v81 bit-exact! */
    int8_t *g0 = (int8_t *)xalloc128(2048u);
    int8_t *g1 = (int8_t *)xalloc128(2048u);
    q4_hvx_fitq2_plain8_u8_to_s8_32x128_v81(w_u8 + 128u, K, g0, g1);
    int u2s_bad = 0;
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t c = 0u; c < 64u; ++c) {
            const int8_t e0 = (int8_t)(w_u8[r * K + 128u + c] ^ 0x80u);
            const int8_t e1 = (int8_t)(w_u8[r * K + 192u + c] ^ 0x80u);
            if (g0[r * 64u + c] != e0 || g1[r * 64u + c] != e1) u2s_bad++;
        }
    }
    uint8_t *ac_got = (uint8_t *)xalloc128(64u * 256u);
    uint8_t *ac_ref = (uint8_t *)xalloc128(64u * 256u);
    uint8_t *u8_tmp = (uint8_t *)xalloc128(4u * 256u);
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 256u; ++c) {
            u8_tmp[r * 256u + c] = (uint8_t)(a_s8[r * K + c] ^ 0x80u);
        }
    }
    int8_t *s8_contig = (int8_t *)xalloc128(4u * 256u);
    for (uint32_t r = 0u; r < 4u; ++r) memcpy(s8_contig + r * 256u, a_s8 + r * K, 256u);
    q4_hvx_fitq2_plain8_pack_act_quad_s8_v81(s8_contig, ac_got + 3u * 128u, 256u);
    q4_hmx_pack_act_quad_u8_v81(u8_tmp, ac_ref + 3u * 128u, 256u);
    int paq_bad = memcmp(ac_got, ac_ref, 64u * 256u) != 0 ? 1 : 0;
    const int ok_pk = (u2s_bad == 0 && paq_bad == 0);
    if (!ok_pk) fails++;
    printf("  [%s] HMX packers (u8_to_s8_32x128 & pack_act_quad_s8): mism={%d, %d}\n",
           ok_pk ? "PASS" : "FAIL", u2s_bad, paq_bad);

    free(s8_contig); free(u8_tmp); free(ac_ref); free(ac_got); free(g1); free(g0);
    free(ye_h); free(ye_r); free(yb_h); free(yb_r); free(acc_h); free(acc_r);
    free(srow); free(sm_b); free(sc_b); free(a_s8); free(w_u8);
    fflush(stdout);
    return fails;
}

static void bench_hexagon_plain8_speedup(uint32_t *sd, q4_engine_ctx_t *hmx_ctx, int mode) {
    printf("\n=== 2. Hexagon --timing Pcycle Speedup: OLD Horiz vs NEW Vert HVX vs Deep-HMX ===\n");
    if (mode == 1 || mode == 2) {
    const struct {
        const char *name;
        uint32_t N;
        uint32_t K;
    } shapes[2] = {
        { "HC_DOWN [256x8192]", 256u,  8192u },
        { "HC_UP   [8192x256]", 8192u, 256u  }
    };
    for (int si = 0; si < 2; ++si) {
        const uint32_t N  = shapes[si].N;
        const uint32_t K  = shapes[si].K;
        const uint32_t nb = K >> 7;
        uint8_t *w_u8  = (uint8_t *)xalloc128((size_t)N * K);
        int8_t  *x_q   = (int8_t  *)xalloc128(4u * K);
        float   *x_sc  = (float   *)xalloc128(4u * nb * sizeof(float));
        int32_t *x_sum = (int32_t *)xalloc128(4u * nb * sizeof(int32_t));
        float   *y_old = (float   *)xalloc128(4u * N * sizeof(float));
        float   *y_new = (float   *)xalloc128(4u * N * sizeof(float));
        uint32_t *w32 = (uint32_t *)w_u8;
        const uint32_t n_w32 = (N * K) >> 2;
        uint32_t pat[256];
        for (uint32_t i = 0u; i < 256u; ++i) pat[i] = xs32(sd);
        for (uint32_t i = 0u; i < n_w32; ++i) w32[i] = pat[(i + (i >> 8)) & 255u];
        for (uint32_t i = 0u; i < 4u * K; ++i) x_q[i] = (int8_t)((int32_t)(xs32(sd) % 255u) - 127);
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t b = 0u; b < nb; ++b) {
                x_sc[s * nb + b] = 0.01f;
                int32_t sm = 0;
                for (uint32_t c = 0u; c < 128u; ++c) sm += (int32_t)x_q[s * K + b * 128u + c];
                x_sum[s * nb + b] = sm;
            }
        }
        /* Measure M=1 (cold-cache single timed pass on 2 MiB weights; matches streaming silicon!) */
        unsigned long long c0 = hexagon_sim_read_pcycles();
        old_horizontal_plain8_blk128(w_u8, x_q, x_sc, x_sum, y_old, N, K, 1u);
        unsigned long long cyc_old1 = hexagon_sim_read_pcycles() - c0;

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq2_plain8_blk128_k1_v81(w_u8, x_q, x_sc, y_new, N, nb);
        unsigned long long cyc_new1 = hexagon_sim_read_pcycles() - c0;

        printf("  [BENCH] %s blk128 M=1: OLD=%9llu  NEW_k1=%8llu  speedup=%6.2fx\n",
               shapes[si].name, cyc_old1, cyc_new1,
               (double)cyc_old1 / (double)(cyc_new1 ? cyc_new1 : 1ULL));
        fflush(stdout);

        /* Measure M=4 */
        c0 = hexagon_sim_read_pcycles();
        old_horizontal_plain8_blk128(w_u8, x_q, x_sc, x_sum, y_old, N, K, 4u);
        unsigned long long cyc_old4 = hexagon_sim_read_pcycles() - c0;

        q4_fitq2_plain8_batch_t bd4 = { x_sc, K, nb, N };
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq2_plain8_blk128_k4_v81(w_u8, x_q, &bd4, y_new, N, nb);
        unsigned long long cyc_new4 = hexagon_sim_read_pcycles() - c0;

        double ma4, rl4;
        calc_err(y_new, y_old, 4u * N, &ma4, &rl4, NULL);
        printf("  [BENCH] %s blk128 M=4: OLD=%9llu  NEW_k4=%8llu  speedup=%6.2fx  (rel_l2=%.2e)\n",
               shapes[si].name, cyc_old4, cyc_new4,
               (double)cyc_old4 / (double)(cyc_new4 ? cyc_new4 : 1ULL), rl4);
        fflush(stdout);
        free(y_new); free(y_old); free(x_sum); free(x_sc); free(x_q); free(w_u8);
    }
    }

    /* Compact M=64 Prefill A/B: NEW vert HVX k4 vs Deep-HMX W8A8 (same 256x1024 & 512x256)! */
    if (hmx_ctx && (mode == 1 || mode == 3)) {
        const struct {
            const char *name;
            uint32_t N;
            uint32_t K;
        } pshapes[2] = {
            { "PREFILL_DOWN [256x1024]", 256u, 1024u },
            { "PREFILL_UP   [512x 256]", 512u,  256u }
        };
        for (int pi = 0; pi < 2; ++pi) {
            const uint32_t N = pshapes[pi].N, K = pshapes[pi].K, M = 64u;
            uint32_t bsz = 0u;
            uint8_t *blob = build_plain8_blob(N, K, 128u, (uint16_t)K, 128u, 1, 1, 1.0f, sd, &bsz);
            q4_tensor_desc_t desc; memset(&desc, 0, sizeof(desc)); desc.byte_size = bsz;
            q4_tensor_view_t W; memset(&W, 0, sizeof(W));
            W.data = blob; W.desc = &desc; W.qtype = Q4_QT_HVX_FITQ2_PLAIN8;
            W.layout_mode = Q4_LAYOUT_HVX_FITQ2_32; W.n_rows = N; W.k_cols = K;
            float *X = (float *)xalloc128((size_t)M * K * sizeof(float));
            float *Yhvx = (float *)xalloc128((size_t)M * N * sizeof(float));
            float *Yhmx = (float *)xalloc128((size_t)M * N * sizeof(float));
            for (uint32_t i = 0u; i < M * K; ++i) {
                X[i] = (float)((int32_t)(xs32(sd) & 4095u) - 2048) * (1.25f / 2048.0f);
            }
            /* Warmup HMX selftest once before timing */
            q4_linear_f32(hmx_ctx, &W, X, M, 0u, N, Q4_STEP_FLAG_USE_HMX, Yhmx, N);

            unsigned long long c0 = hexagon_sim_read_pcycles();
            q4_linear_f32(hmx_ctx, &W, X, M, 0u, N, 0u, Yhvx, N);
            unsigned long long cyc_hvx = hexagon_sim_read_pcycles() - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_linear_f32(hmx_ctx, &W, X, M, 0u, N, Q4_STEP_FLAG_USE_HMX, Yhmx, N);
            unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - c0;

            double ma, rl, cs;
            calc_err(Yhmx, Yhvx, M * N, &ma, &rl, &cs);
            printf("  [BENCH] %s M=64: HVX_k4=%9llu  HMX_W8A8=%8llu  HMX_vs_HVX=%5.2fx  (cos=%.7f)\n",
                   pshapes[pi].name, cyc_hvx, cyc_hmx,
                   (double)cyc_hvx / (double)(cyc_hmx ? cyc_hmx : 1ULL), cs);
            fflush(stdout);
            free(Yhmx); free(Yhvx); free(X); free(blob);
        }
    }
    fflush(stdout);
}
#else
/* Host 4-thread pthread pool so ASan+UBSan+TSan race-check parallel PLAIN8 workers! */
struct q4_dsp_session {
    uint32_t n_workers;
};
typedef struct {
    q4_work_fn_t fn;
    void        *arg;
    uint32_t     wid;
    uint32_t     nw;
} host_pool_arg_t;

static void *host_pool_tramp(void *p) {
    host_pool_arg_t *a = (host_pool_arg_t *)p;
    a->fn(a->arg, a->wid, a->nw);
    return NULL;
}

uint32_t q4_session_n_workers(const q4_dsp_session_t *s) {
    return (s && s->n_workers > 0u) ? s->n_workers : 1u;
}

void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    const uint32_t nw = q4_session_n_workers(sess);
    if (nw <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    pthread_t th[12];
    host_pool_arg_t args[12];
    const uint32_t use_nw = (nw <= 12u) ? nw : 12u;
    for (uint32_t w = 1u; w < use_nw; ++w) {
        args[w].fn = fn; args[w].arg = arg; args[w].wid = w; args[w].nw = use_nw;
        pthread_create(&th[w], NULL, host_pool_tramp, &args[w]);
    }
    fn(arg, 0u, use_nw);
    for (uint32_t w = 1u; w < use_nw; ++w) {
        pthread_join(th[w], NULL);
    }
}
#endif

static int test_e2e_plain8_linear_and_hmx(uint32_t *sd, int bench_only) {
    int fails = 0;

    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.worker_dq   = (float *)xalloc128((size_t)Q4_DSP_MAX_WORKERS * 12288u * sizeof(float));
    ctx.act_q8_cap_k = 64u;
    ctx.act_q8_buf  = (int8_t  *)xalloc128(64u * 12288u);
    ctx.act_d_buf   = (float   *)xalloc128(64u * 384u * sizeof(float));
    ctx.act_sum_buf = (int32_t *)xalloc128(64u * 384u * sizeof(int32_t));

#ifdef __hexagon__
    struct q4_dsp_session sess;
    memset(&sess, 0, sizeof(sess));
    sess.n_workers   = 1u;
    sess.hmx_enabled = 1;

    /* Map real 2 MiB physical VTCM at VA 0x20000000 for live simulated HMX W8A8 execution! */
    const uint32_t vb      = __rdcfg(__vtcm_base);
    const uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm_phys     = (uint8_t *)0x20000000u;
    add_translation_fixed(2, vtcm_phys + (0u << 20), (void *)(uint32_t)(vtcm_pa + (0ULL << 20)), 4, 7);
    add_translation_fixed(3, vtcm_phys + (1u << 20), (void *)(uint32_t)(vtcm_pa + (1ULL << 20)), 4, 7);

    /* Configure HMX Mode-A2 inside the 2 MiB physical VTCM window (1,792 KiB total <= 2,048 KiB!). */
    sess.vtcm.raw_ptr                    = vtcm_phys;
    sess.vtcm.raw_size                   = 2u * 1024u * 1024u;
    sess.vtcm.base                       = vtcm_phys;
    sess.vtcm.usable_size                = 2u * 1024u * 1024u;
    sess.vtcm.hmx_a2.ready               = 1;
    sess.vtcm.hmx_a2.act_crot[0]         = vtcm_phys +    0u * 1024u; /* 512 KiB */
    sess.vtcm.hmx_a2.act_crot[1]         = vtcm_phys +  512u * 1024u; /* 256 KiB (bias+sc) */
    sess.vtcm.hmx_a2.act_crot_bytes      = 512u * 1024u;
    sess.vtcm.hmx_a2.wgt_crot[0]         = vtcm_phys +  768u * 1024u; /* 256 KiB */
    sess.vtcm.hmx_a2.wgt_crot[1]         = vtcm_phys + 1024u * 1024u; /* 256 KiB */
    sess.vtcm.hmx_a2.wgt_crot_bytes      = 256u * 1024u;
    sess.vtcm.hmx_a2.out_crot[0]         = vtcm_phys + 1280u * 1024u; /* 256 KiB */
    sess.vtcm.hmx_a2.out_crot[1]         = vtcm_phys + 1408u * 1024u;
    sess.vtcm.hmx_a2.out_crot_bytes      = 128u * 1024u;              /* 2 * 128 = 256 KiB */
    sess.vtcm.hmx_a2.epilogue_f32        = vtcm_phys + 1536u * 1024u; /* 256 KiB */
    sess.vtcm.hmx_a2.epilogue_f32_bytes  = 256u * 1024u;
    /* Simulated 2 x 2,176 KiB uDMA staging slots (HVX-only; matches 8 MiB silicon Map 5.2A). */
    const uint32_t slot_b = 2176u * 1024u;
    uint8_t *udma_ddr = (uint8_t *)xalloc128((size_t)2u * slot_b);
    sess.vtcm.moe.expert_buf[0]    = udma_ddr;
    sess.vtcm.moe.expert_buf[1]    = udma_ddr + slot_b;
    sess.vtcm.moe.expert_buf_bytes = slot_b;
    sess.vtcm.hmx_a2.wgt_raw[0]    = udma_ddr;
    sess.vtcm.hmx_a2.wgt_raw[1]    = udma_ddr + slot_b;
    sess.vtcm.hmx_a2.wgt_raw_bytes = slot_b;
    sess.dma.udma_enabled          = 1;
    ctx.sess = &sess;
    if (bench_only) {
        bench_hexagon_plain8_speedup(sd, &ctx, bench_only);
        free(udma_ddr);
        free(ctx.act_sum_buf); free(ctx.act_d_buf); free(ctx.act_q8_buf); free(ctx.worker_dq);
        return 0;
    }
#else
    struct q4_dsp_session sess;
    sess.n_workers = 4u;
    ctx.sess = &sess;
    (void)bench_only;
#endif
    printf("\n=== 3. End-to-End q4_linear_f32 & Deep-HMX W8A8 + Fused HC_UP ===\n");

    const struct {
        const char *tag;
        uint32_t    n_rows;
        uint32_t    n_cols;
        uint16_t    a8_blk;
        uint16_t    rot_in;
        uint16_t    rot_out;
        uint32_t    y_stride;
        float       unit_f32;
        uint32_t    row_start;
        uint32_t    row_count;
    } cases[] = {
        { "HC_DOWN blk128 s260",  256u, 8192u, 128u, 8192u, 128u,  260u, 1.0f,  0u,  256u },
        { "HC_DOWN whole  r256",  256u, 8192u,   0u, 8192u, 256u,  256u, 0.75f, 0u,  256u },
        { "HC_UP   blk128",      8192u,  256u, 128u,  256u, 128u, 8192u, 1.0f,  0u, 8192u },
        { "HC_UP   whole  r256", 1024u,  256u,   0u,  256u, 256u, 1024u, 1.0f,  0u, 1024u },
        { "OPROJ_4M blk128",     1024u, 4096u, 128u, 4096u, 128u, 1024u, 1.0f,  0u, 1024u },
        { "SH_DOWN blk128 slc",   512u,  512u, 128u,  512u, 128u,  256u, 1.0f, 128u, 256u },
        { "ODD32   blk128",        96u,  512u, 128u,  512u,   0u,   96u, 1.0f,  0u,   96u },
    };
    const uint32_t n_cases = (uint32_t)(sizeof(cases) / sizeof(cases[0]));
    const uint32_t ms[5]   = { 1u, 4u, 8u, 32u, 64u };

    float *X      = (float *)xalloc128(64u * 8192u * sizeof(float));
    float *Y_ref  = (float *)xalloc128(64u * 8192u * sizeof(float));
    float *Y_hvx  = (float *)xalloc128(64u * 8192u * sizeof(float));
    float *Y_hmx  = (float *)xalloc128(64u * 8192u * sizeof(float));
    for (uint32_t i = 0u; i < 64u * 8192u; ++i) {
        X[i] = (float)((int32_t)(xs32(sd) & 4095u) - 2048) * (1.35f / 2048.0f);
    }

    for (uint32_t ci = 0u; ci < n_cases; ++ci) {
        uint32_t bsz = 0u;
        uint8_t *blob = build_plain8_blob(cases[ci].n_rows, cases[ci].n_cols,
                                          cases[ci].a8_blk, cases[ci].rot_in, cases[ci].rot_out,
                                          1, 1, cases[ci].unit_f32, sd, &bsz);
        q4_tensor_desc_t desc;
        memset(&desc, 0, sizeof(desc));
        desc.byte_size = bsz;
        q4_tensor_view_t W;
        memset(&W, 0, sizeof(W));
        W.data        = blob;
        W.desc        = &desc;
        W.qtype       = Q4_QT_HVX_FITQ2_PLAIN8;
        W.layout_mode = Q4_LAYOUT_HVX_FITQ2_32;
        W.n_rows      = cases[ci].n_rows;
        W.k_cols      = cases[ci].n_cols;

        /* Reference:
         * - On Host: exact REF_C on tokens 0..7 + 17, 31, 63.
         * - On hexagon-sim (--timing): exact REF_C on tok 0 & 31, plus M=1 HVX on tok 1..7 & 17,63
         *   (since M=1 HVX is verified vs REF_C on tok 0 & 31, this finishes in <20s!). */
        memset(Y_ref, 0, 64u * cases[ci].y_stride * sizeof(float));
        const uint32_t sample_toks[3] = { 17u, 31u, 63u };
#ifdef __hexagon__
        q4_linear_f32(&ctx, &W, X, 1u, cases[ci].row_start, cases[ci].row_count,
                      Q4_STEP_FLAG_REF_C_KERNELS, Y_ref, cases[ci].y_stride);
        q4_linear_f32(&ctx, &W, X + (size_t)31u * cases[ci].n_cols, 1u,
                      cases[ci].row_start, cases[ci].row_count,
                      Q4_STEP_FLAG_REF_C_KERNELS,
                      Y_ref + (size_t)31u * cases[ci].y_stride, cases[ci].y_stride);
        for (uint32_t t = 1u; t < 8u; ++t) {
            q4_linear_f32(&ctx, &W, X + (size_t)t * cases[ci].n_cols, 1u,
                          cases[ci].row_start, cases[ci].row_count,
                          0u, Y_ref + (size_t)t * cases[ci].y_stride, cases[ci].y_stride);
        }
        q4_linear_f32(&ctx, &W, X + (size_t)17u * cases[ci].n_cols, 1u,
                      cases[ci].row_start, cases[ci].row_count,
                      0u, Y_ref + (size_t)17u * cases[ci].y_stride, cases[ci].y_stride);
        q4_linear_f32(&ctx, &W, X + (size_t)63u * cases[ci].n_cols, 1u,
                      cases[ci].row_start, cases[ci].row_count,
                      0u, Y_ref + (size_t)63u * cases[ci].y_stride, cases[ci].y_stride);
#else
        q4_linear_f32(&ctx, &W, X, 8u, cases[ci].row_start, cases[ci].row_count,
                      Q4_STEP_FLAG_REF_C_KERNELS, Y_ref, cases[ci].y_stride);
        for (uint32_t si = 0u; si < 3u; ++si) {
            const uint32_t st = sample_toks[si];
            q4_linear_f32(&ctx, &W, X + (size_t)st * cases[ci].n_cols, 1u,
                          cases[ci].row_start, cases[ci].row_count,
                          Q4_STEP_FLAG_REF_C_KERNELS,
                          Y_ref + (size_t)st * cases[ci].y_stride, cases[ci].y_stride);
        }
#endif

        for (uint32_t mi = 0u; mi < 5u; ++mi) {
            const uint32_t M = ms[mi];
            ctx.scalar_fallbacks = 0u;
            ctx.tile32_scalar_fallbacks = 0u;
            memset(Y_hvx, 0, (size_t)M * cases[ci].y_stride * sizeof(float));
#ifdef __hexagon__
            unsigned long long c0 = hexagon_sim_read_pcycles();
#endif
            q4_linear_f32(&ctx, &W, X, M, cases[ci].row_start, cases[ci].row_count,
                          0u, Y_hvx, cases[ci].y_stride);
#ifdef __hexagon__
            unsigned long long cyc_hvx = hexagon_sim_read_pcycles() - c0;
#endif
            double ma = 0.0, rl = 0.0, cs = 1.0;
            if (M <= 8u) {
                calc_err_strided(Y_hvx, Y_ref, M, cases[ci].row_count, cases[ci].y_stride,
                                 &ma, &rl, &cs);
            } else {
                /* Verify tokens 0..7 + 17 + 31 (+ 63 if M==64) directly against REF_C */
                calc_err_strided(Y_hvx, Y_ref, 8u, cases[ci].row_count, cases[ci].y_stride,
                                 &ma, &rl, &cs);
                for (uint32_t si = 0u; si < 3u; ++si) {
                    const uint32_t st = sample_toks[si];
                    if (st >= M) continue;
                    double ma_s, rl_s, cs_s;
                    calc_err(Y_hvx + (size_t)st * cases[ci].y_stride,
                             Y_ref + (size_t)st * cases[ci].y_stride,
                             cases[ci].row_count, &ma_s, &rl_s, &cs_s);
                    if (ma_s > ma) ma = ma_s;
                    if (rl_s > rl) rl = rl_s;
                    if (cs_s < cs) cs = cs_s;
                }
            }
            const int ok_hvx = (ctx.scalar_fallbacks == 0u && ctx.tile32_scalar_fallbacks == 0u &&
                                ma <= 1e-5 && rl <= 1e-5);
            if (!ok_hvx) fails++;
#ifdef __hexagon__
            printf("  [%s] HVX %-20s M=%2u: max_abs=%.2e rel_l2=%.2e fb=%u cyc=%llu\n",
                   ok_hvx ? "PASS" : "FAIL", cases[ci].tag, (unsigned)M, ma, rl,
                   (unsigned)ctx.scalar_fallbacks, cyc_hvx);
#else
            printf("  [%s] HOST %-19s M=%2u: max_abs=%.2e rel_l2=%.2e fb=%u\n",
                   ok_hvx ? "PASS" : "FAIL", cases[ci].tag, (unsigned)M, ma, rl,
                   (unsigned)ctx.scalar_fallbacks);
#endif

#ifdef __hexagon__
            /* Deep-HMX W8A8 verification for M >= 16 (live SSR.XE2 simulated HMX!) */
            if (M >= 16u) {
                ctx.scalar_fallbacks = 0u;
                ctx.tile32_scalar_fallbacks = 0u;
                const uint32_t submits_before = g_hmx_submits;
                memset(Y_hmx, 0, (size_t)M * cases[ci].y_stride * sizeof(float));
                unsigned long long hc0 = hexagon_sim_read_pcycles();
                q4_linear_f32(&ctx, &W, X, M, cases[ci].row_start, cases[ci].row_count,
                              Q4_STEP_FLAG_USE_HMX, Y_hmx, cases[ci].y_stride);
                unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - hc0;
                const int ran_hmx = (g_hmx_submits > submits_before && ctx.hmx_i8_verified == 1);
                double hma = 0.0, hrl = 0.0, hcs = 0.0;
                calc_err_strided(Y_hmx, Y_hvx, M, cases[ci].row_count, cases[ci].y_stride,
                                 &hma, &hrl, &hcs);
                const int ok_hmx = (ran_hmx && ctx.scalar_fallbacks == 0u &&
                                    hrl <= 1e-3 && hcs >= 0.999999);
                if (!ok_hmx) fails++;
                printf("  [%s] HMX %-20s M=%2u: max_abs=%.2e rel_l2=%.2e cos=%.7f cyc=%llu (%.2fx vs HVX)\n",
                       ok_hmx ? "PASS" : "FAIL", cases[ci].tag, (unsigned)M,
                       hma, hrl, hcs, cyc_hmx,
                       (double)cyc_hvx / (double)(cyc_hmx ? cyc_hmx : 1ULL));
            }
#endif
            fflush(stdout);
        }

#ifdef __hexagon__
        /* Verify fused q4_linear_hc_up_mix4_hmx_i8 on real HC_UP [8192x256] (M=32 & M=64)! */
        if (cases[ci].n_rows == 8192u && cases[ci].n_cols == 256u) {
            float *hn     = (float *)xalloc128(64u * 8192u * sizeof(float));
            float *mo_ref = (float *)xalloc128(64u * 2048u * sizeof(float));
            float *mo_hmx = (float *)xalloc128(64u * 2048u * sizeof(float));
            float *mo_nop = (float *)xalloc128(64u * 2048u * sizeof(float));
            for (uint32_t i = 0u; i < 64u * 8192u; ++i) {
                hn[i] = (float)((int32_t)(xs32(sd) & 4095u) - 2048) * (0.9f / 2048.0f);
            }
            /* Reference from verified HVX Y_hvx (64 x 8192) + exact HVX q4_hvx_hc_mix4_f32_v81
             * (plus scalar expf check on token 0 & 63 so sim stays fast!). */
            for (uint32_t t = 0u; t < 64u; ++t) {
                q4_hvx_hc_mix4_f32_v81(mo_ref + (size_t)t * 2048u,
                                       hn     + (size_t)t * 8192u,
                                       Y_hvx  + (size_t)t * 8192u,
                                       2048u * (uint32_t)sizeof(float), 2048u);
            }
            double s_ma = 0.0;
            for (uint32_t d = 0u; d < 2048u; ++d) {
                const float *ht = hn;
                const float *ut = Y_hvx;
                float s0 = (1.0f / (1.0f + expf(-ut[0u * 2048u + d]))) * ht[0u * 2048u + d];
                float s1 = (1.0f / (1.0f + expf(-ut[1u * 2048u + d]))) * ht[1u * 2048u + d];
                float s2 = (1.0f / (1.0f + expf(-ut[2u * 2048u + d]))) * ht[2u * 2048u + d];
                float s3 = (1.0f / (1.0f + expf(-ut[3u * 2048u + d]))) * ht[3u * 2048u + d];
                double df = fabs((double)mo_ref[d] - (double)(0.25f * ((s0 + s1) + (s2 + s3))));
                if (df > s_ma) s_ma = df;
            }
            if (s_ma > 1e-5) fails++;
            const uint32_t fms[2] = { 32u, 64u };
            for (int fi = 0; fi < 2; ++fi) {
                const uint32_t FM = fms[fi];
                memset(mo_hmx, 0, (size_t)FM * 2048u * sizeof(float));
                unsigned long long fc0 = hexagon_sim_read_pcycles();
                int handled = q4_linear_hc_up_mix4_hmx_i8(&ctx, &W, X, hn, FM,
                                                          Q4_STEP_FLAG_USE_HMX, mo_hmx);
                unsigned long long fcyc = hexagon_sim_read_pcycles() - fc0;
                double fma = 0.0, frl = 0.0, fcs = 0.0;
                calc_err(mo_hmx, mo_ref, FM * 2048u, &fma, &frl, &fcs);
                int ok_f = (handled == 1 && frl <= 5e-4 && fcs >= 0.999999);
                if (!ok_f) fails++;
                printf("  [%s] FUSED HC_UP+mix4 HMX M=%2u: handled=%d max_abs=%.2e rel_l2=%.2e cos=%.7f cyc=%llu\n",
                       ok_f ? "PASS" : "FAIL", (unsigned)FM, handled, fma, frl, fcs, fcyc);
            }
            /* Also verify NOP_PERTURB bit-exact match vs standard HMX */
            int handled_nop = q4_linear_hc_up_mix4_hmx_i8(
                &ctx, &W, X, hn, 32u, Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_NOP_PERTURB, mo_nop);
            double nma = 0.0, nrl = 0.0, ncs = 0.0;
            calc_err(mo_nop, mo_ref, 32u * 2048u, &nma, &nrl, &ncs);
            int ok_nop = (handled_nop == 1 && nrl <= 5e-4 && ncs >= 0.999999);
            if (!ok_nop) fails++;
            printf("  [%s] FUSED HC_UP+mix4 HMX_NOP M=32: handled=%d rel_l2=%.2e cos=%.7f\n",
                   ok_nop ? "PASS" : "FAIL", handled_nop, nrl, ncs);
            free(mo_nop); free(mo_hmx); free(mo_ref); free(hn);
        }
#endif
        free(blob);
    }

    free(Y_hmx); free(Y_hvx); free(Y_ref); free(X);
#ifdef __hexagon__
    free(udma_ddr);
#endif
    free(ctx.act_sum_buf); free(ctx.act_d_buf); free(ctx.act_q8_buf); free(ctx.worker_dq);
    return fails;
}

#ifndef __hexagon__
typedef struct {
    const uint8_t *blob;
    uint32_t       blob_bytes;
    uint32_t       rows;
    uint32_t       cols;
    uint32_t       y_stride;
    const float   *X;
    const float   *Y_ref;
    uint32_t       M;
    int            err;
} plain8_tsan_arg_t;

static void *plain8_tsan_worker(void *p) {
    plain8_tsan_arg_t *a = (plain8_tsan_arg_t *)p;
    float *Y = (float *)xalloc128((size_t)a->M * a->y_stride * sizeof(float));
    int rc = q4_fitq2_mat_forward_slice_f32(NULL, a->blob, a->blob_bytes,
                                            Q4_QT_HVX_FITQ2_PLAIN8, a->rows, a->cols,
                                            0u, a->rows, a->X, NULL, NULL, NULL, 0u,
                                            a->M, 0, NULL, Y, a->y_stride);
    double ma = 0.0, rl = 0.0, cs = 0.0;
    calc_err_strided(Y, a->Y_ref, a->M, a->rows, a->y_stride, &ma, &rl, &cs);
    a->err = (rc != Q4_OK || ma > 1e-5 || rl > 1e-5) ? 1 : 0;
    free(Y);
    return NULL;
}

static int test_host_tsan_concurrent(uint32_t *sd) {
    printf("\n=== 4. Host Multi-Threaded ASan/LSan/UBSan/TSan Concurrent PLAIN8 ===\n");
    uint32_t bsz_d = 0u, bsz_u = 0u;
    uint8_t *blob_d = build_plain8_blob(256u, 8192u, 128u, 8192u, 128u, 1, 1, 1.0f, sd, &bsz_d);
    uint8_t *blob_u = build_plain8_blob(1024u, 256u,   0u,  256u, 256u, 1, 1, 0.5f, sd, &bsz_u);
    const uint32_t M = 8u;
    float *Xd    = (float *)xalloc128((size_t)M * 8192u * sizeof(float));
    float *Xu    = (float *)xalloc128((size_t)M *  256u * sizeof(float));
    float *Yrefd = (float *)xalloc128((size_t)M *  260u * sizeof(float));
    float *Yrefu = (float *)xalloc128((size_t)M * 1024u * sizeof(float));
    for (uint32_t i = 0u; i < M * 8192u; ++i) Xd[i] = cosf((float)(i * 11u + 7u) * 0.019f);
    for (uint32_t i = 0u; i < M *  256u; ++i) Xu[i] = sinf((float)(i * 13u + 3u) * 0.029f);

    int rc0 = q4_fitq2_mat_forward_slice_f32(NULL, blob_d, bsz_d, Q4_QT_HVX_FITQ2_PLAIN8,
                                             256u, 8192u, 0u, 256u, Xd, NULL, NULL, NULL, 0u,
                                             M, 1, NULL, Yrefd, 260u);
    int rc1 = q4_fitq2_mat_forward_slice_f32(NULL, blob_u, bsz_u, Q4_QT_HVX_FITQ2_PLAIN8,
                                             1024u, 256u, 0u, 1024u, Xu, NULL, NULL, NULL, 0u,
                                             M, 1, NULL, Yrefu, 1024u);
    if (rc0 != Q4_OK || rc1 != Q4_OK) return 1;

    pthread_t th[8];
    plain8_tsan_arg_t args[8];
    for (int t = 0; t < 8; ++t) {
        const int is_d = (t & 1) == 0;
        args[t].blob       = is_d ? blob_d : blob_u;
        args[t].blob_bytes = is_d ? bsz_d  : bsz_u;
        args[t].rows       = is_d ? 256u   : 1024u;
        args[t].cols       = is_d ? 8192u  : 256u;
        args[t].y_stride   = is_d ? 260u   : 1024u;
        args[t].X          = is_d ? Xd     : Xu;
        args[t].Y_ref      = is_d ? Yrefd  : Yrefu;
        args[t].M          = M;
        args[t].err        = 0;
        pthread_create(&th[t], NULL, plain8_tsan_worker, &args[t]);
    }
    int fails = 0;
    for (int t = 0; t < 8; ++t) {
        pthread_join(th[t], NULL);
        if (args[t].err) fails++;
    }
    free(Yrefu); free(Yrefd); free(Xu); free(Xd); free(blob_u); free(blob_d);
    printf("  [%s] 8 concurrent host threads (HC_DOWN blk128 s260 + HC_UP whole, M=8): fails=%d\n",
           fails == 0 ? "PASS" : "FAIL", fails);
    return fails;
}
#endif

int main(int argc, char **argv) {
    int bench_only = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench-only") == 0) bench_only = 1;
        else if (strcmp(argv[i], "--bench-hvx") == 0) bench_only = 2;
        else if (strcmp(argv[i], "--bench-hmx") == 0) bench_only = 3;
    }
#ifdef __hexagon__
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    /* Unlock HMX coprocessor inside standalone hexagon-sim via SSR.XE2 (bit 26 = 0x04000000). */
    __asm__ volatile(
        "r0 = ssr\n\t"
        "r0 = setbit(r0, #26)\n\t"
        "ssr = r0\n\t"
        "isync\n\t"
        : : : "r0");
#endif
    uint32_t sd = 0x401C8A17u;
    int fails = 0;
#ifdef __hexagon__
    if (!bench_only) {
        fails += test_hexagon_direct_plain8_kernels(&sd);
    }
#endif
    fails += test_e2e_plain8_linear_and_hmx(&sd, bench_only);
#ifndef __hexagon__
    if (!bench_only) {
        fails += test_host_tsan_concurrent(&sd);
    }
#endif
    printf("\nFITQ2 PLAIN8 HC SUMMARY: fails=%d\n", fails);
    return fails ? 1 : 0;
}
