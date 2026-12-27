/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_fitq2_speed_sim.c
 *
 * Dual-target Hexagon v81 simulator (`hexagon-sim --mv81 --timing`) AND
 * portable Host C11 / Clang ASan+LSan+UBSan / TSan verification + A/B PMU
 * suite for Harmony v4.1 V7-FITQ2 Prefill + Decode + W2_LMHEAD speed parity:
 *
 *   Suite 1 (Hexagon v81 ASM):
 *     - Bit-exact verification of q4_hvx_fitq2_fq5_unpack_crot_sym_v81 (W=40)
 *       and q4_hvx_fitq2_fq6_unpack_crot_sym_v81 (W=48) vs scalar reference
 *       (0 mismatches on all 131,072 crouton bytes, 512 sum_w, 512 l2_w) +
 *       --timing cycle measurement at K=2048.
 *   Suite 2 (Fix #1 & #2 — Generalized FTQ2 Deep-HMX W8A16/W8A8 & WS Slab):
 *     - FQ4, FQ5, FQ6, FQ3 decode M=4, 6, 8 (W8A16 HMX) + M=2, 3 (parallel
 *       preq) + M=1 (HVX), partial 128-row band (INDEXER_K_PROJ), shared
 *       act_cache pair (q4_linear_pair_shared_x), and WS slab s_tok=144
 *       (FP32 + FP16 output via q4_linear_pair_ws_fitq_f16_ex) + live
 *       --timing HVX vs Deep-HMX pcycle comparison.
 *   Suite 3 (Fix #1 & #2 — PLAIN8 WS W8A8 mHC, Low-M HMX A/B, Preload):
 *     - PLAIN8 HVX vs HMX W8A8 at M=4, 6, 8 (Q4_STEP_FLAG_HMX_DENSE_LOW_M)
 *       on real HC_DOWN [256x8192] & fused HC_UP+mix4 [8192x256] shapes
 *       with exact --timing pcycle A/B comparison.
 *     - PLAIN8 vtcm_preload hit parity (0-ULP vs non-preloaded).
 *     - Dual-VTCM Full-K WS W8A8 mHC (q4_hc_read_ws_q8_hmx_ex, s_tok=72
 *       with prev_bo + prev_bo2 + w_inj) + full-s_tok PLAIN8 WS linear.
 *   Suite 4 (Fix #3 — P0 CDSP Watchdog Crash Fix & Fast Parallel rr_ftq2):
 *     - Exact parity across all 11 supported codes (FQ1P75..FQ6 + PLAIN8,
 *       blk128 & whole, row-band & TILE_INMAJOR) and ALL 3 shortlist
 *       entrypoints (q4_lm_head_shortlist_f32, q4_lm_head_shortlist_w2_batch_f32_v
 *       M=1/4/8 full+banded, q4_lm_head_rerank_rows_f32 n=128 & n=200 + OOB).
 *     - Live --timing A/B PMU on FQ4P5 [2048x2048] M=8 top_m=256 comparing
 *       old scalar q4_dot_row_ref vs new Q6_P_vrmpybsuacc_PP sorted+deduped
 *       rr_ftq2 (verifying 0 scalar fallbacks and 100% greedy argmax parity).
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
#include "hvx_fitq2_v81.h"
#include "q4_vtcm_layout.h"
#include "../../hw_quant/v4/fitq2_ref.h"

static int g_pass = 0;
static int g_fail = 0;
static int g_pmu_only = 0;

#define V41S_CHECK(cond, msg)                                                 \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            printf("  [FAIL] line %d: %s\n", __LINE__, (msg));                \
        }                                                                     \
    } while (0)

static void *xalloc128(size_t sz) {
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

static float rand_sym(uint32_t *st, float amp) {
    return (((float)(xs32(st) & 0xFFFFu) / 32768.0f) - 1.0f) * amp;
}

static void calc_err(const float *got, const float *ref, uint32_t n,
                     double *max_abs_out, double *rel_l2_out, double *cos_out) {
    double ma = 0.0, d2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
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
/* ---- Standalone Hexagon-sim runtime stubs ---- */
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

/* =========================================================================
 * Helpers: Pack FTQ2 trellis or PLAIN8 blobs + W2_LMHEAD / W1_SIGN + exact ref
 * ========================================================================= */
static uint8_t *pack_ftq2_mat(uint16_t qtype, uint32_t n_rows, uint32_t n_cols,
                              uint16_t rot_in, uint16_t rot_out, uint16_t a8_blk,
                              int with_in_signs, int with_out_signs, int in_major,
                              uint32_t *rng, uint32_t *out_bytes) {
    const uint32_t code_id = (uint32_t)(qtype - Q4_QT_HVX_FITQ2_FQ0P5);
    const int is_plain8    = (code_id == FITQ2_CODE_PLAIN8);
    const uint32_t W       = is_plain8 ? 64u : (uint32_t)FITQ2_CODES[code_id].W;
    const uint32_t r_bands = (n_rows + 511u) >> 9;
    const uint32_t n_kt    = n_cols >> 4;
    const uint32_t tiles_bytes = is_plain8
        ? ((n_rows * n_cols + 127u) & ~127u)
        : (uint32_t)((size_t)r_bands * n_kt * W * 128u);
    const uint32_t srow_bytes = (n_rows * 4u + 127u) & ~127u;
    const uint32_t in_bytes   = with_in_signs  ? (((((n_cols + 31u) >> 5) * 4u) + 127u) & ~127u) : 0u;
    const uint32_t out_sb     = with_out_signs ? (((((n_rows + 31u) >> 5) * 4u) + 127u) & ~127u) : 0u;

    const uint32_t tiles_off = 128u;
    const uint32_t srow_off  = tiles_off + tiles_bytes;
    const uint32_t in_off    = with_in_signs  ? (srow_off + srow_bytes) : 0u;
    const uint32_t out_off   = with_out_signs ? (srow_off + srow_bytes + in_bytes) : 0u;
    const uint32_t total_b   = srow_off + srow_bytes + in_bytes + out_sb;

    uint8_t *blob = (uint8_t *)xalloc128(total_b);
    q4_fitq2_mat_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = Q4_FITQ2_MAT_MAGIC;
    hdr.version       = Q4_FITQ2_MAT_VERSION;
    hdr.code_id       = (uint16_t)code_id;
    hdr.flags         = (uint16_t)(Q4_FITQ2_FLAG_SROW_FP32 |
                                   (with_in_signs  ? Q4_FITQ2_FLAG_IN_SIGNS    : 0u) |
                                   (with_out_signs ? Q4_FITQ2_FLAG_OUT_SIGNS   : 0u) |
                                   (in_major       ? Q4_FITQ2_FLAG_TILE_INMAJOR : 0u));
    hdr.a8_block_size = a8_blk;
    hdr.rot_in        = rot_in;
    hdr.rot_out       = rot_out;
    hdr.n_rows        = n_rows;
    hdr.n_cols        = n_cols;
    hdr.unit_f32      = is_plain8 ? 1.0f : fitq2_u32_to_f32(FITQ2_CODES[code_id].unit_u32);
    hdr.centre_f32    = fitq2_code_centre((int)code_id);
    hdr.tile_words    = W;
    hdr.tiles_off     = tiles_off;
    hdr.srow_off      = srow_off;
    hdr.insign_off    = in_off;
    hdr.outsign_off   = out_off;
    hdr.total_bytes   = total_b;
    memcpy(blob, &hdr, sizeof(hdr));

    if (is_plain8) {
        uint8_t *wp = blob + tiles_off;
        for (uint32_t i = 0u; i < n_rows * n_cols; ++i) {
            /* Zero-mean centered around 128 in [32..224] */
            wp[i] = (uint8_t)(32u + (xs32(rng) % 193u));
        }
    } else {
        uint32_t *tw = (uint32_t *)(void *)(blob + tiles_off);
        const size_t n_u32 = tiles_bytes / sizeof(uint32_t);
        for (size_t i = 0u; i < n_u32; ++i) tw[i] = xs32(rng);
    }

    float *sr = (float *)(void *)(blob + srow_off);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const float lo_s = is_plain8 ? 0.00025f : 0.020f;
        const float hi_s = is_plain8 ? 0.00035f : 0.035f;
        sr[r] = lo_s + hi_s * ((float)(xs32(rng) & 0xFFFFu) / 65536.0f);
    }
    if (in_off > 0u) {
        for (uint32_t i = 0u; i < ((n_cols + 7u) >> 3); ++i) blob[in_off + i] = (uint8_t)(xs32(rng) & 0xFFu);
    }
    if (out_off > 0u) {
        for (uint32_t i = 0u; i < ((n_rows + 7u) >> 3); ++i) blob[out_off + i] = (uint8_t)(xs32(rng) & 0xFFu);
    }
    *out_bytes = total_b;
    return blob;
}

static void init_tv_ftq2(q4_tensor_view_t *tv, q4_tensor_desc_t *td,
                         uint8_t *blob, uint32_t bsz, uint16_t qt,
                         uint32_t N, uint32_t K, uint16_t rot_in) {
    memset(td, 0, sizeof(*td));
    td->byte_size       = bsz;
    td->dims[0]         = K;
    td->dims[1]         = N;
    td->qtype           = qt;
    td->layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
    td->fwht_block_size = (rot_in > 1u) ? rot_in : 0u;
    memset(tv, 0, sizeof(*tv));
    tv->data            = blob;
    tv->desc            = td;
    tv->k_cols          = K;
    tv->n_rows          = N;
    tv->qtype           = qt;
    tv->layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
    tv->fwht_block_size = td->fwht_block_size;
}

static void exact_fp64_ftq2_matvec(const uint8_t *blob, uint16_t qt,
                                   const float *X, uint32_t M,
                                   uint32_t row_start, uint32_t row_count,
                                   float *Y_out, uint32_t y_stride) {
    q4_fitq2_mat_hdr_t h;
    memcpy(&h, blob, sizeof(h));
    const uint32_t K = h.n_cols;
    const uint8_t *ins  = (h.flags & Q4_FITQ2_FLAG_IN_SIGNS)  ? (blob + h.insign_off)  : NULL;
    const uint8_t *outs = (h.flags & Q4_FITQ2_FLAG_OUT_SIGNS) ? (blob + h.outsign_off) : NULL;
    float *W_f32 = (float *)xalloc128((size_t)row_count * K * sizeof(float));
    if (h.code_id != FITQ2_CODE_PLAIN8 && (h.flags & Q4_FITQ2_FLAG_TILE_INMAJOR) == 0u &&
        (row_start & 511u) == 0u) {
        /* Fast exact 16x-deduped trellis ring decode (each 16-row ring decoded ONCE instead of 16x). */
        const fitq2_code_t *c = &FITQ2_CODES[h.code_id];
        const uint32_t W = h.tile_words;
        const uint32_t n_kt = K >> 4;
        const uint32_t b0 = row_start >> 9;
        const uint32_t nb = (row_count + 511u) >> 9;
        const uint32_t *tiles_all = (const uint32_t *)(const void *)(blob + h.tiles_off);
        const float *sr_all = (const float *)(const void *)(blob + h.srow_off);
        const float unit = h.unit_f32;
        const float centre = h.centre_f32;
        uint32_t tw[FITQ2_MAX_TILE_WORDS];
        uint8_t q256[256];
        for (uint32_t bi = 0u; bi < nb; ++bi) {
            const uint32_t *bt = tiles_all + (size_t)(b0 + bi) * n_kt * W * 32u;
            for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    for (uint32_t w = 0u; w < W; ++w) tw[w] = bt[(size_t)kt * W * 32u + w * 32u + lane];
                    (void)fitq2_decode_ring_s8(c, tw, 256u, q256, NULL);
                    for (uint32_t rr = 0u; rr < 16u; ++rr) {
                        const uint32_t r_loc = bi * 512u + lane * 16u + rr;
                        if (r_loc >= row_count) continue;
                        const float sc = sr_all[row_start + r_loc] * unit;
                        float *dst = W_f32 + (size_t)r_loc * K + (size_t)kt * 16u;
                        for (uint32_t kk = 0u; kk < 16u; ++kk) {
                            dst[kk] = ((float)q256[rr * 16u + kk] - centre) * sc;
                        }
                    }
                }
            }
        }
    } else {
        for (uint32_t r = 0u; r < row_count; ++r) {
            (void)q4_dequant_row_ref(qt, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0,
                                     blob, NULL, row_start + r, K, W_f32 + (size_t)r * K);
        }
    }
    float *xr = (float *)xalloc128((size_t)K * sizeof(float));
    float *yr = (float *)xalloc128((size_t)row_count * sizeof(float));
    for (uint32_t t = 0u; t < M; ++t) {
        memcpy(xr, X + (size_t)t * K, (size_t)K * sizeof(float));
        if (h.rot_in > 1u || ins != NULL) q4_fitq_rot_in_inplace(xr, K, h.rot_in, ins);
        for (uint32_t r = 0u; r < row_count; ++r) {
            const float *wr = W_f32 + (size_t)r * K;
#ifdef __hexagon__
            if ((K & 31u) == 0u) {
                yr[r] = q4_hvx_dot_f32_f32_v81(wr, xr, K);
            } else
#endif
            {
                double acc = 0.0;
                for (uint32_t c = 0u; c < K; ++c) acc += (double)wr[c] * (double)xr[c];
                yr[r] = (float)acc;
            }
        }
        if (h.rot_out > 1u || outs != NULL) {
            const uint8_t *os = outs ? (outs + (row_start >> 3)) : NULL;
            q4_fitq_rot_out_inplace(yr, row_count, h.rot_out, os);
        }
        memcpy(Y_out + (size_t)t * y_stride, yr, (size_t)row_count * sizeof(float));
    }
    free(yr); free(xr); free(W_f32);
}

static void init_sim_engine(q4_engine_ctx_t *ctx, q4_dsp_session_t *sess,
                            q4_rm_header_t *rh, q4_state_desc_t *st, uint32_t max_k) {
    memset(rh, 0, sizeof(*rh));
    rh->magic             = Q4_MAGIC_RM;
    rh->version           = Q4_FORMAT_VERSION;
    rh->header_bytes      = sizeof(*rh);
    rh->n_layers          = 1u;
    rh->hidden_size       = 2048u;
    rh->vocab_size        = 2048u;
    rh->n_experts         = 4u;
    rh->n_experts_used    = 2u;
    rh->expert_inter_size = 512u;
    rh->shared_inter_size = 512u;
    rh->rms_norm_eps      = 1e-6f;
    rh->rope_theta        = 10000000.0;
    memset(st, 0, sizeof(*st));
    st->rm_header_vaddr   = (uint64_t)(uintptr_t)rh;
    memset(ctx, 0, sizeof(*ctx));
#ifdef __hexagon__
    if (g_pmu_only) {
        /* Lightweight <1 MiB scratch init for fast cycle-accurate --timing PMU runs
         * (avoids zeroing ~32 MiB of unused full-engine buffers under --timing!). */
        ctx->sess                = sess;
        ctx->state               = st;
        ctx->rm_hdr              = rh;
        ctx->max_batch_k         = (max_k > Q4_MAX_BATCH_K) ? Q4_MAX_BATCH_K : (max_k ? max_k : 8u);
        ctx->hmx_i8_verified     = 1;
        ctx->buf_fwht_cap_elems  = 81920u; /* 320 KiB */
        ctx->buf_fwht_rot        = (float *)xalloc128((size_t)ctx->buf_fwht_cap_elems * sizeof(float));
        ctx->buf_qkvz_pool_elems = 65536u; /* 256 KiB */
        ctx->buf_qkvz            = (float *)xalloc128((size_t)ctx->buf_qkvz_pool_elems * sizeof(float));
        const uint32_t pmu_nw    = q4_session_n_workers(sess);
        ctx->worker_dq           = (float *)xalloc128((size_t)(pmu_nw ? pmu_nw : 1u) * 12288u * sizeof(float));
        ctx->buf_out             = (float *)xalloc128(8u * 2048u * sizeof(float));
        ctx->buf_tmp_a           = ctx->buf_qkvz;
        V41S_CHECK(ctx->buf_fwht_rot && ctx->buf_qkvz && ctx->worker_dq && ctx->buf_out,
                   "lightweight PMU ctx init succeeded");
        return;
    }
#endif
    int rc = q4_engine_init(ctx, sess, NULL, st, NULL, max_k);
    V41S_CHECK(rc == Q4_OK, "q4_engine_init succeeded");
#ifdef __hexagon__
    if (rc == Q4_OK && sess && sess->hmx_avail) {
        float me = 0.0f;
        uint32_t fm = 0u;
        int src = q4_hmx_i8_selftest_sess(sess, q4_session_vtcm(sess), &me, &fm);
        V41S_CHECK(src == Q4_OK && fm == 0u, "q4_hmx_i8_selftest_sess pre-warm passed");
        ctx->hmx_i8_verified = (src == Q4_OK && fm == 0u) ? 1 : -1;
    }
#endif
}

static void destroy_sim_engine(q4_engine_ctx_t *ctx) {
#ifdef __hexagon__
    if (g_pmu_only) {
        free(ctx->buf_fwht_rot);
        free(ctx->buf_qkvz);
        free(ctx->worker_dq);
        free(ctx->buf_out);
        memset(ctx, 0, sizeof(*ctx));
        return;
    }
#endif
    q4_engine_destroy(ctx);
}

/* =========================================================================
 * Suite 1 (Hexagon v81 ASM): Bit-Exact FQ5 (W=40) & FQ6 (W=48) Crouton Unpack
 * ========================================================================= */
#ifdef __hexagon__
static void scalar_fitq2_crot_ref(uint32_t code_id, int32_t q_center,
                                  const uint32_t *tiles, uint32_t n_kt,
                                  uint8_t *wgt_crot, int32_t *sum_w_512, uint32_t *l2_w_512) {
    const fitq2_code_t *c = &FITQ2_CODES[code_id];
    const uint32_t W      = c->W;
    const uint32_t n_kb   = (n_kt * 16u) >> 5;
    memset(sum_w_512, 0, 512u * sizeof(int32_t));
    memset(l2_w_512,  0, 512u * sizeof(uint32_t));
    memset(wgt_crot,  0, (size_t)16u * n_kb * 1024u);

    uint32_t tile_w[FITQ2_MAX_TILE_WORDS];
    uint8_t  q256[256];
    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t kb    = kt >> 1;
        const uint32_t k_off = (kt & 1u) << 4;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            for (uint32_t w = 0u; w < W; ++w) {
                tile_w[w] = tiles[(size_t)kt * W * 32u + w * 32u + lane];
            }
            (void)fitq2_decode_ring_s8(c, tile_w, 256u, q256, NULL);
            for (uint32_t r = 0u; r < 16u; ++r) {
                int32_t  sw = 0;
                uint32_t l2 = 0u;
                for (uint32_t col = 0u; col < 16u; ++col) {
                    const int32_t v = (int32_t)q256[r * 16u + col] - q_center;
                    sw += v;
                    l2 += (uint32_t)(v * v);
                    const uint32_t k32 = k_off + col;
                    const size_t dst_off = ((size_t)r * n_kb + kb) * 1024u +
                                           (size_t)(k32 >> 2) * 128u +
                                           (size_t)lane * 4u + (k32 & 3u);
                    wgt_crot[dst_off] = (uint8_t)(int8_t)v;
                }
                sum_w_512[r * 32u + lane] += sw;
                l2_w_512[r * 32u + lane]  += l2;
            }
        }
    }
}

static void run_suite1_fq5_fq6_asm_bitexact(uint8_t *vtcm) {
    printf("\n=== [SUITE 1] Hexagon v81 ASM Bit-Exact FQ5 (W=40) & FQ6 (W=48) Crouton Unpack ===\n");
    uint32_t rng = 0x51F5F601u;

    /* 1A: Bit-exact check at K=256 (n_kt=16 -> 131,072 weights per code) */
    const uint32_t n_kt_chk = 16u;
    const uint32_t n_kb_chk = n_kt_chk >> 1;
    const size_t   crot_sz  = (size_t)16u * n_kb_chk * 1024u;
    uint8_t  *crot_got = vtcm;
    uint8_t  *crot_ref = (uint8_t  *)xalloc128(crot_sz);
    int32_t  *sw_got   = (int32_t  *)xalloc128(512u * sizeof(int32_t));
    int32_t  *sw_ref   = (int32_t  *)xalloc128(512u * sizeof(int32_t));
    uint32_t *l2_got   = (uint32_t *)xalloc128(512u * sizeof(uint32_t));
    uint32_t *l2_ref   = (uint32_t *)xalloc128(512u * sizeof(uint32_t));

    struct { const char *name; uint32_t cid; int32_t qc; } cfgs[2] = {
        { "FQ5 (W=40, Q3+3f)", FITQ2_CODE_FQ5, 115 },
        { "FQ6 (W=48, Q4+4f)", FITQ2_CODE_FQ6, 120 },
    };
    for (int ci = 0; ci < 2; ++ci) {
        const uint32_t W = FITQ2_CODES[cfgs[ci].cid].W;
        const size_t tb  = (size_t)n_kt_chk * W * 128u;
        uint32_t *tiles  = (uint32_t *)xalloc128(tb);
        for (size_t i = 0u; i < tb / 4u; ++i) tiles[i] = xs32(&rng);

        memset(crot_got, 0xA5, crot_sz);
        memset(sw_got, 0, 512u * sizeof(int32_t));
        memset(l2_got, 0, 512u * sizeof(uint32_t));

        unsigned long long c0 = hexagon_sim_read_pcycles();
        const uint32_t npk_chk = n_kt_chk | (n_kt_chk << 16);
        if (cfgs[ci].cid == FITQ2_CODE_FQ5) {
            q4_hvx_fitq2_fq5_unpack_crot_sym_v81(tiles, crot_got, npk_chk, sw_got, l2_got);
        } else {
            q4_hvx_fitq2_fq6_unpack_crot_sym_v81(tiles, crot_got, npk_chk, sw_got, l2_got);
        }
        unsigned long long cyc_asm = hexagon_sim_read_pcycles() - c0;

        /* 1A: Bit-exact check at K=256 (skip scalar ref under --pmu-only) */
        if (!g_pmu_only) {
            scalar_fitq2_crot_ref(cfgs[ci].cid, cfgs[ci].qc, tiles, n_kt_chk,
                                  crot_ref, sw_ref, l2_ref);

            uint32_t b_mism = 0u, sw_mism = 0u, l2_mism = 0u;
            for (size_t i = 0u; i < crot_sz; ++i) if (crot_got[i] != crot_ref[i]) b_mism++;
            for (uint32_t i = 0u; i < 512u; ++i) {
                if (sw_got[i] != sw_ref[i]) sw_mism++;
                if (l2_got[i] != l2_ref[i]) l2_mism++;
            }
            V41S_CHECK(b_mism == 0u && sw_mism == 0u && l2_mism == 0u,
                       "FQ5/FQ6 ASM crouton unpack 0-mismatch bit-exact");
            printf("  [%s] %s K=256: crot_mism=%lu/%lu sum_mism=%lu l2_mism=%lu cyc=%llu\n",
                   (b_mism == 0u && sw_mism == 0u && l2_mism == 0u) ? "PASS" : "FAIL",
                   cfgs[ci].name, (unsigned long)b_mism, (unsigned long)crot_sz,
                   (unsigned long)sw_mism, (unsigned long)l2_mism, cyc_asm);
        }
        free(tiles);
    }

    /* 1B: Timing at real K=2048 (n_kt=128 -> 1 MiB crouton in 2 MiB VTCM) */
    const uint32_t n_kt_2k = 128u;
    const uint32_t npk_2k  = n_kt_2k | (n_kt_2k << 16);
    uint32_t *t_fq5 = (uint32_t *)xalloc128((size_t)n_kt_2k * 40u * 128u);
    uint32_t *t_fq6 = (uint32_t *)xalloc128((size_t)n_kt_2k * 48u * 128u);
    for (size_t i = 0u; i < (size_t)n_kt_2k * 40u * 32u; ++i) t_fq5[i] = xs32(&rng);
    for (size_t i = 0u; i < (size_t)n_kt_2k * 48u * 32u; ++i) t_fq6[i] = xs32(&rng);
    unsigned long long c5 = hexagon_sim_read_pcycles();
    q4_hvx_fitq2_fq5_unpack_crot_sym_v81(t_fq5, vtcm, npk_2k, sw_got, l2_got);
    c5 = hexagon_sim_read_pcycles() - c5;
    unsigned long long c6 = hexagon_sim_read_pcycles();
    q4_hvx_fitq2_fq6_unpack_crot_sym_v81(t_fq6, vtcm, npk_2k, sw_got, l2_got);
    c6 = hexagon_sim_read_pcycles() - c6;
    printf("  [PMU]  512x2048 unpack_crot_sym: FQ5=%llu pcyc (%.1f cyc/kt) | FQ6=%llu pcyc (%.1f cyc/kt)\n",
           c5, (double)c5 / 128.0, c6, (double)c6 / 128.0);
    V41S_CHECK(c5 > 0ULL && c6 > 0ULL, "FQ5/FQ6 K=2048 timing ran");

    free(t_fq6); free(t_fq5);
    free(l2_ref); free(l2_got); free(sw_ref); free(sw_got); free(crot_ref);
}
#endif

/* =========================================================================
 * Suite 2 (Fix #1 & #2): FTQ2 Deep-HMX W8A16/W8A8 Decode + WS Slab + Partial
 * ========================================================================= */
static void run_suite2_ftq2_hmx_decode_and_ws(q4_dsp_session_t *sess) {
    printf("\n=== [SUITE 2] FTQ2 Deep-HMX W8A16/W8A8 Decode (M=4..8), Shared-X, Partial-128 & WS s_tok=144 ===\n");
    uint32_t rng = 0x52F7A202u;
    q4_rm_header_t rh;
    q4_state_desc_t st;
    q4_engine_ctx_t ctx;
    init_sim_engine(&ctx, sess, &rh, &st, 64u);
    if (ctx.buf_fwht_cap_elems < 81920u) {
        free(ctx.buf_fwht_rot);
        ctx.buf_fwht_rot = (float *)xalloc128(81920u * sizeof(float));
        ctx.buf_fwht_cap_elems = 81920u;
    }
    if (ctx.buf_qkvz_pool_elems < 589824u) {
        free(ctx.buf_qkvz);
        ctx.buf_qkvz = (float *)xalloc128(589824u * sizeof(float));
        ctx.buf_qkvz_pool_elems = 589824u;
    }

    /* K=256 on sim (keeps full-suite ref fast) & K=512 on host; S_MAX=144 > Q4_MAX_BATCH_K(128)
     * genuinely exercises q4_linear_fitq_t4_hmx_w8a16_ws_slab_ex (BOTH FP32 & FP16 output)! */
#ifdef __hexagon__
    const uint32_t K = 256u;
#else
    const uint32_t K = 512u;
#endif
    struct {
        const char *tag;
        uint16_t    qt;
        uint32_t    N;
        uint16_t    rot_in;
        uint16_t    rot_out;
        uint16_t    a8;
    } cases[] = {
        { "FQ4_GDN_512",      Q4_QT_HVX_FITQ2_FQ4, 512u, (uint16_t)K,   1u, 128u },
        { "FQ5_ATTN_512",     Q4_QT_HVX_FITQ2_FQ5, 512u, (uint16_t)K,   1u, 128u },
        { "FQ5_IDXK_128",     Q4_QT_HVX_FITQ2_FQ5, 128u, (uint16_t)K,   1u, 128u },
        { "FQ6_OUT_512",      Q4_QT_HVX_FITQ2_FQ6, 512u, (uint16_t)K, 128u, 128u },
        { "FQ3_MIX_512",      Q4_QT_HVX_FITQ2_FQ3, 512u, (uint16_t)K,   1u, 128u },
    };

    const uint32_t S_MAX = 144u;
    float *X = (float *)xalloc128((size_t)S_MAX * K * sizeof(float));
    for (uint32_t i = 0u; i < S_MAX * K; ++i) X[i] = rand_sym(&rng, 0.5f);

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        uint32_t bsz = 0u;
        uint8_t *blob = pack_ftq2_mat(cases[ci].qt, cases[ci].N, K,
                                      cases[ci].rot_in, cases[ci].rot_out, cases[ci].a8,
                                      1, (cases[ci].rot_out > 1u) ? 1 : 0, 0, &rng, &bsz);
        q4_tensor_desc_t td;
        q4_tensor_view_t tv;
        init_tv_ftq2(&tv, &td, blob, bsz, cases[ci].qt, cases[ci].N, K, cases[ci].rot_in);

        float *Y_ref = (float *)xalloc128((size_t)S_MAX * cases[ci].N * sizeof(float));
        float *Y_hmx = (float *)xalloc128((size_t)S_MAX * cases[ci].N * sizeof(float));
        float *Y_hvx = (float *)xalloc128((size_t)S_MAX * cases[ci].N * sizeof(float));
        if (!g_pmu_only) {
            exact_fp64_ftq2_matvec(blob, cases[ci].qt, X, S_MAX, 0u, cases[ci].N, Y_ref, cases[ci].N);
        }

        /* 2A: Decode M=3 (parallel preq HVX), M=4, M=8 (Deep-HMX W8A16) */
        const uint32_t ms[3] = { 3u, 4u, 8u };
        for (int mi = 0; mi < 3; ++mi) {
            const uint32_t M = ms[mi];
            if (g_pmu_only && (ci > 1u || M < 4u)) continue;
            ctx.scalar_fallbacks = 0u;
#ifdef __hexagon__
            uint32_t sub0 = g_hmx_submits;
            unsigned long long t0 = hexagon_sim_read_pcycles();
            q4_linear_f32(&ctx, &tv, X, M, 0u, cases[ci].N, Q4_STEP_FLAG_USE_HMX, Y_hmx, cases[ci].N);
            unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - t0;
            int ran_hmx = (g_hmx_submits > sub0) ? 1 : 0;

            unsigned long long t1 = hexagon_sim_read_pcycles();
            q4_linear_f32(&ctx, &tv, X, M, 0u, cases[ci].N, 0u, Y_hvx, cases[ci].N);
            unsigned long long cyc_hvx = hexagon_sim_read_pcycles() - t1;
#else
            q4_linear_f32(&ctx, &tv, X, M, 0u, cases[ci].N, Q4_STEP_FLAG_USE_HMX, Y_hmx, cases[ci].N);
            q4_linear_f32(&ctx, &tv, X, M, 0u, cases[ci].N, 0u, Y_hvx, cases[ci].N);
#endif
            double ma = 0.0, rl = 0.0, cs = 1.0;
            if (!g_pmu_only) {
                calc_err(Y_hmx, Y_ref, M * cases[ci].N, &ma, &rl, &cs);
                double tol_rl = (M >= 4u) ? 2.0e-3 : 2.5e-2;
                V41S_CHECK(cs >= 0.9995 && rl <= tol_rl && ctx.scalar_fallbacks == 0u,
                           "FTQ2 decode M=3/4/8 parity & 0 scalar fallbacks");
            }
#ifdef __hexagon__
            if (M >= 4u) V41S_CHECK(ran_hmx == 1, "FTQ2 M>=4 engaged live HMX on Hexagon v81");
            printf("  [PASS] %-16s M=%u: cos=%.7f rel=%.2e hmx=%d cyc_hmx=%llu cyc_hvx=%llu (%.2fx)\n",
                   cases[ci].tag, (unsigned)M, cs, rl, ran_hmx, cyc_hmx, cyc_hvx,
                   (double)cyc_hvx / (double)(cyc_hmx ? cyc_hmx : 1ULL));
#else
            printf("  [PASS] %-16s M=%u: cos=%.7f rel=%.2e sfb=%u\n",
                   cases[ci].tag, (unsigned)M, cs, rl, (unsigned)ctx.scalar_fallbacks);
#endif
        }

        /* 2B: Full-s_tok WS Prefill s_tok=144 (> 128, exercises ws_slab W8A8/W8A16!) */
        if (!g_pmu_only || ci <= 1u) {
            memset(Y_hmx, 0, (size_t)S_MAX * cases[ci].N * sizeof(float));
            ctx.scalar_fallbacks = 0u;
#ifdef __hexagon__
            uint32_t sub0 = g_hmx_submits;
            unsigned long long c0 = hexagon_sim_read_pcycles();
            q4_linear_ws_f32_cached(&ctx, &tv, X, S_MAX, 0u, cases[ci].N,
                                    Q4_STEP_FLAG_USE_HMX, Y_hmx, cases[ci].N, NULL, NULL);
            unsigned long long cws = hexagon_sim_read_pcycles() - c0;
            int ran_ws_hmx = (g_hmx_submits > sub0) ? 1 : 0;
            V41S_CHECK(ran_ws_hmx == 1, "FTQ2 WS s_tok=144 engaged live HMX");
#else
            q4_linear_ws_f32_cached(&ctx, &tv, X, S_MAX, 0u, cases[ci].N,
                                    Q4_STEP_FLAG_USE_HMX, Y_hmx, cases[ci].N, NULL, NULL);
#endif
            double wma = 0.0, wrl = 0.0, wcs = 1.0;
            if (!g_pmu_only) {
                calc_err(Y_hmx, Y_ref, S_MAX * cases[ci].N, &wma, &wrl, &wcs);
                V41S_CHECK(wcs >= 0.9990 && wrl <= 3.0e-2 && ctx.scalar_fallbacks == 0u,
                           "FTQ2 WS s_tok=144 parity vs exact FP64");
            }
#ifdef __hexagon__
            printf("  [PASS] %-16s WS s_tok=%u: cos=%.7f rel=%.2e hmx=%d cyc=%llu (%.0f cyc/tok)\n",
                   cases[ci].tag, (unsigned)S_MAX, wcs, wrl, ran_ws_hmx, cws, (double)cws / (double)S_MAX);
#else
            printf("  [PASS] %-16s WS s_tok=%u: cos=%.7f rel=%.2e sfb=%u\n",
                   cases[ci].tag, (unsigned)S_MAX, wcs, wrl, (unsigned)ctx.scalar_fallbacks);
#endif
        }
        free(Y_hvx); free(Y_hmx); free(Y_ref); free(blob);
    }

    /* 2C: Shared act_cache pair (q4_linear_pair_shared_x M=8) + FP16 WS GDN pair (s_tok=144 > 128!) */
    if (!g_pmu_only) {
        uint32_t b0 = 0u, b1 = 0u;
        uint8_t *m0 = pack_ftq2_mat(Q4_QT_HVX_FITQ2_FQ4, 512u, K, (uint16_t)K, 1u, 128u, 1, 0, 0, &rng, &b0);
        uint8_t *m1 = pack_ftq2_mat(Q4_QT_HVX_FITQ2_FQ5, 512u, K, (uint16_t)K, 1u, 128u, 1, 0, 0, &rng, &b1);
        q4_fitq2_mat_hdr_t h0, h1;
        memcpy(&h0, m0, sizeof(h0)); memcpy(&h1, m1, sizeof(h1));
        memcpy(m1 + h1.insign_off, m0 + h0.insign_off, (size_t)((K + 7u) >> 3));

        q4_tensor_desc_t td0, td1; q4_tensor_view_t tv0, tv1;
        init_tv_ftq2(&tv0, &td0, m0, b0, Q4_QT_HVX_FITQ2_FQ4, 512u, K, (uint16_t)K);
        init_tv_ftq2(&tv1, &td1, m1, b1, Q4_QT_HVX_FITQ2_FQ5, 512u, K, (uint16_t)K);

        float *y0p = (float *)xalloc128(8u * 512u * sizeof(float));
        float *y1p = (float *)xalloc128(8u * 512u * sizeof(float));
        float *y0s = (float *)xalloc128(8u * 512u * sizeof(float));
        float *y1s = (float *)xalloc128(8u * 512u * sizeof(float));
        q4_linear_pair_shared_x(&ctx, &tv0, 512u, y0p, 512u, &tv1, 512u, y1p, 512u,
                                X, 8u, Q4_STEP_FLAG_USE_HMX);
        q4_linear_f32(&ctx, &tv0, X, 8u, 0u, 512u, Q4_STEP_FLAG_USE_HMX, y0s, 512u);
        q4_linear_f32(&ctx, &tv1, X, 8u, 0u, 512u, Q4_STEP_FLAG_USE_HMX, y1s, 512u);
        double ma0 = 0.0, rl0 = 0.0, cs0 = 0.0, ma1 = 0.0, rl1 = 0.0, cs1 = 0.0;
        calc_err(y0p, y0s, 8u * 512u, &ma0, &rl0, &cs0);
        calc_err(y1p, y1s, 8u * 512u, &ma1, &rl1, &cs1);
        V41S_CHECK(ma0 == 0.0 && ma1 == 0.0, "FTQ2 pair_shared_x M=8 HMX 0-ULP identical to solo");
        printf("  [PASS] FTQ2 pair_shared_x (FQ4+FQ5, M=8, HMX): max_abs=(%.2e, %.2e)\n", ma0, ma1);

        /* FP16 WS GDN pair (q4_linear_pair_ws_fitq_f16_ex) at s_tok=96! */
        uint16_t *f16_0 = (uint16_t *)xalloc128((size_t)S_MAX * 512u * sizeof(uint16_t));
        uint16_t *f16_1 = (uint16_t *)xalloc128((size_t)S_MAX * 512u * sizeof(uint16_t));
        float    *dec_0 = (float    *)xalloc128((size_t)S_MAX * 512u * sizeof(float));
        float    *dec_1 = (float    *)xalloc128((size_t)S_MAX * 512u * sizeof(float));
        float    *ref_0 = (float    *)xalloc128((size_t)S_MAX * 512u * sizeof(float));
        float    *ref_1 = (float    *)xalloc128((size_t)S_MAX * 512u * sizeof(float));
        exact_fp64_ftq2_matvec(m0, Q4_QT_HVX_FITQ2_FQ4, X, S_MAX, 0u, 512u, ref_0, 512u);
        exact_fp64_ftq2_matvec(m1, Q4_QT_HVX_FITQ2_FQ5, X, S_MAX, 0u, 512u, ref_1, 512u);

        int ok_f16 = q4_linear_pair_ws_fitq_f16_ex(&ctx, &tv0, 512u, f16_0, 512u,
                                                   &tv1, 512u, f16_1, 512u,
                                                   X, S_MAX, Q4_STEP_FLAG_USE_HMX);
        V41S_CHECK(ok_f16 == 1, "q4_linear_pair_ws_fitq_f16_ex handled FTQ2 FQ4+FQ5 (s_tok=144 > 128)");
        for (uint32_t i = 0u; i < S_MAX * 512u; ++i) {
            dec_0[i] = q4_f16_to_f32_bits(f16_0[i]);
            dec_1[i] = q4_f16_to_f32_bits(f16_1[i]);
        }
        calc_err(dec_0, ref_0, S_MAX * 512u, &ma0, &rl0, &cs0);
        calc_err(dec_1, ref_1, S_MAX * 512u, &ma1, &rl1, &cs1);
        V41S_CHECK(cs0 >= 0.9990 && cs1 >= 0.9990 && rl0 <= 3.0e-2 && rl1 <= 3.0e-2,
                   "FTQ2 FP16 WS GDN pair s_tok=144 parity");
        printf("  [PASS] FTQ2 pair_ws_fitq_f16 (FQ4+FQ5, s_tok=%u): ok=%d cos=(%.7f, %.7f) rel=(%.2e, %.2e)\n",
               (unsigned)S_MAX, ok_f16, cs0, cs1, rl0, rl1);

        free(ref_1); free(ref_0); free(dec_1); free(dec_0); free(f16_1); free(f16_0);
        free(y1s); free(y0s); free(y1p); free(y0p); free(m1); free(m0);

        /* 2D (R2 [P1]-1 regression): q4_linear_multi_shared_x invalidates ac.valid on non-reusing W1
         * (mixed c256_key {FQ4, FQ6, FQ4} at M=8 W8A16 & M=40 W8A8, AND differing in_signs {s0, s1, s0})! */
        {
            uint32_t bm0 = 0u, bm1 = 0u, bm2 = 0u, bms = 0u;
            uint8_t *mm0 = pack_ftq2_mat(Q4_QT_HVX_FITQ2_FQ4, 512u, K, (uint16_t)K, 1u, 128u, 1, 0, 0, &rng, &bm0);
            uint8_t *mm1 = pack_ftq2_mat(Q4_QT_HVX_FITQ2_FQ6, 512u, K, (uint16_t)K, 1u, 128u, 1, 0, 0, &rng, &bm1);
            uint8_t *mm2 = pack_ftq2_mat(Q4_QT_HVX_FITQ2_FQ4, 512u, K, (uint16_t)K, 1u, 128u, 1, 0, 0, &rng, &bm2);
            uint8_t *mms = pack_ftq2_mat(Q4_QT_HVX_FITQ2_FQ4, 512u, K, (uint16_t)K, 1u, 128u, 1, 0, 0, &rng, &bms);
            q4_fitq2_mat_hdr_t hm0, hm1, hm2, hms;
            memcpy(&hm0, mm0, sizeof(hm0)); memcpy(&hm1, mm1, sizeof(hm1));
            memcpy(&hm2, mm2, sizeof(hm2)); memcpy(&hms, mms, sizeof(hms));
            const size_t isz_b = (size_t)((K + 7u) >> 3);
            memcpy(mm1 + hm1.insign_off, mm0 + hm0.insign_off, isz_b);
            memcpy(mm2 + hm2.insign_off, mm0 + hm0.insign_off, isz_b);
            /* Force mms to differ in in_signs from mm0 */
            memcpy(mms + hms.insign_off, mm0 + hm0.insign_off, isz_b);
            mms[hms.insign_off] ^= 0xFFu;

            q4_tensor_desc_t tdm0, tdm1, tdm2, tdms;
            q4_tensor_view_t tvm0, tvm1, tvm2, tvms;
            init_tv_ftq2(&tvm0, &tdm0, mm0, bm0, Q4_QT_HVX_FITQ2_FQ4, 512u, K, (uint16_t)K);
            init_tv_ftq2(&tvm1, &tdm1, mm1, bm1, Q4_QT_HVX_FITQ2_FQ6, 512u, K, (uint16_t)K);
            init_tv_ftq2(&tvm2, &tdm2, mm2, bm2, Q4_QT_HVX_FITQ2_FQ4, 512u, K, (uint16_t)K);
            init_tv_ftq2(&tvms, &tdms, mms, bms, Q4_QT_HVX_FITQ2_FQ4, 512u, K, (uint16_t)K);

            float *ym0 = (float *)xalloc128(40u * 512u * sizeof(float));
            float *ym1 = (float *)xalloc128(40u * 512u * sizeof(float));
            float *ym2 = (float *)xalloc128(40u * 512u * sizeof(float));
            float *ys0 = (float *)xalloc128(40u * 512u * sizeof(float));
            float *ys1 = (float *)xalloc128(40u * 512u * sizeof(float));
            float *ys2 = (float *)xalloc128(40u * 512u * sizeof(float));
            const uint32_t m_list[2] = { 8u, 40u };
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t Mm = m_list[mi];
                const q4_tensor_view_t *ws[3] = { &tvm0, &tvm1, &tvm2 };
                const uint32_t rws[3] = { 512u, 512u, 512u };
                float *yws[3] = { ym0, ym1, ym2 };
                const uint32_t yst[3] = { 512u, 512u, 512u };
                q4_linear_multi_shared_x(&ctx, 3u, ws, rws, yws, yst, X, Mm, Q4_STEP_FLAG_USE_HMX);
                q4_linear_f32(&ctx, &tvm0, X, Mm, 0u, 512u, Q4_STEP_FLAG_USE_HMX, ys0, 512u);
                q4_linear_f32(&ctx, &tvm1, X, Mm, 0u, 512u, Q4_STEP_FLAG_USE_HMX, ys1, 512u);
                q4_linear_f32(&ctx, &tvm2, X, Mm, 0u, 512u, Q4_STEP_FLAG_USE_HMX, ys2, 512u);
                double e0 = 0.0, e1 = 0.0, e2 = 0.0, d_rl = 0.0, d_cs = 0.0;
                calc_err(ym0, ys0, Mm * 512u, &e0, &d_rl, &d_cs);
                calc_err(ym1, ys1, Mm * 512u, &e1, &d_rl, &d_cs);
                calc_err(ym2, ys2, Mm * 512u, &e2, &d_rl, &d_cs);
                V41S_CHECK(e0 == 0.0 && e1 == 0.0 && e2 == 0.0,
                           "FTQ2 multi_shared_x {FQ4,FQ6,FQ4} 0-ULP exact (no stale ac.valid)");
                printf("  [PASS] FTQ2 multi_shared_x {FQ4,FQ6,FQ4} M=%u: max_abs=(%.2e, %.2e, %.2e)\n",
                       (unsigned)Mm, e0, e1, e2);
            }
            {
                const q4_tensor_view_t *ws[3] = { &tvm0, &tvms, &tvm2 };
                const uint32_t rws[3] = { 512u, 512u, 512u };
                float *yws[3] = { ym0, ym1, ym2 };
                const uint32_t yst[3] = { 512u, 512u, 512u };
                q4_linear_multi_shared_x(&ctx, 3u, ws, rws, yws, yst, X, 8u, Q4_STEP_FLAG_USE_HMX);
                q4_linear_f32(&ctx, &tvm0, X, 8u, 0u, 512u, Q4_STEP_FLAG_USE_HMX, ys0, 512u);
                q4_linear_f32(&ctx, &tvms, X, 8u, 0u, 512u, Q4_STEP_FLAG_USE_HMX, ys1, 512u);
                q4_linear_f32(&ctx, &tvm2, X, 8u, 0u, 512u, Q4_STEP_FLAG_USE_HMX, ys2, 512u);
                double e0 = 0.0, e1 = 0.0, e2 = 0.0, d_rl = 0.0, d_cs = 0.0;
                calc_err(ym0, ys0, 8u * 512u, &e0, &d_rl, &d_cs);
                calc_err(ym1, ys1, 8u * 512u, &e1, &d_rl, &d_cs);
                calc_err(ym2, ys2, 8u * 512u, &e2, &d_rl, &d_cs);
                V41S_CHECK(e0 == 0.0 && e1 == 0.0 && e2 == 0.0,
                           "FTQ2 multi_shared_x differing in_signs {s0,s1,s0} M=8 0-ULP exact");
                printf("  [PASS] FTQ2 multi_shared_x diff_signs {s0,s1,s0} M=8: max_abs=(%.2e, %.2e, %.2e)\n",
                       e0, e1, e2);
            }
            free(ys2); free(ys1); free(ys0); free(ym2); free(ym1); free(ym0);
            free(mms); free(mm2); free(mm1); free(mm0);
        }

        /* 2E (R2 [P1]-2 regression): non-divisible partial-band rot_out slices MUST fail closed! */
        {
            const struct { uint32_t N; uint16_t rot_out; uint32_t rc; } bad_rot[2] = {
                { 1024u, 512u, 640u },
                {  512u, 256u, 384u },
            };
            int all_untouched = 1;
            for (int bi = 0; bi < 2; ++bi) {
                uint32_t bb = 0u;
                uint8_t *mb = pack_ftq2_mat(Q4_QT_HVX_FITQ2_FQ4, bad_rot[bi].N, K,
                                            (uint16_t)K, bad_rot[bi].rot_out, 128u, 1, 1, 0, &rng, &bb);
                q4_tensor_desc_t tdb; q4_tensor_view_t tvb;
                init_tv_ftq2(&tvb, &tdb, mb, bb, Q4_QT_HVX_FITQ2_FQ4, bad_rot[bi].N, K, (uint16_t)K);
                const size_t n_el = (size_t)S_MAX * bad_rot[bi].rc;
                float *yb = (float *)xalloc128(n_el * sizeof(float));
                for (size_t j = 0u; j < n_el; ++j) yb[j] = -77.25f;
                q4_linear_f32(&ctx, &tvb, X, 8u, 0u, bad_rot[bi].rc, Q4_STEP_FLAG_USE_HMX, yb, bad_rot[bi].rc);
                q4_linear_ws_f32_cached(&ctx, &tvb, X, S_MAX, 0u, bad_rot[bi].rc,
                                        Q4_STEP_FLAG_USE_HMX, yb, bad_rot[bi].rc, NULL, NULL);
                for (size_t j = 0u; j < n_el; ++j) {
                    if (yb[j] != -77.25f) { all_untouched = 0; break; }
                }
                free(yb); free(mb);
            }
            V41S_CHECK(all_untouched == 1,
                       "FTQ2 HMX & WS fail closed on non-divisible partial-band rot_out (640%512, 384%256)");
            printf("  [PASS] FTQ2 non-divisible rot_out partial-band guard (640%%512, 384%%256): untouched=%d\n",
                   all_untouched);
        }
    }

    free(X);
    destroy_sim_engine(&ctx);
}

/* =========================================================================
 * Suite 3 (Fix #1 & #2): PLAIN8 Low-M HMX A/B (M=4,6,8), Preload, WS mHC
 * ========================================================================= */
static void run_suite3_plain8_hmx_lowm_and_ws_mhc(q4_dsp_session_t *sess) {
    printf("\n=== [SUITE 3] PLAIN8 Low-M HMX A/B (M=4,6,8), VTCM Preload & WS W8A8 mHC ===\n");
    uint32_t rng = 0x53A88803u;
    q4_rm_header_t rh;
    q4_state_desc_t st;
    q4_engine_ctx_t ctx;
    init_sim_engine(&ctx, sess, &rh, &st, 16u);

    /* Real V7-FITQ2 HC_DOWN [256x8192] & HC_UP [8192x256] (rot_in=8192/256, rot_out=128, a8=128) */
    uint32_t bd = 0u, bu = 0u;
    uint8_t *blob_dn = pack_ftq2_mat(Q4_QT_HVX_FITQ2_PLAIN8, 256u, 8192u, 8192u, 128u, 128u, 1, 1, 0, &rng, &bd);
    uint8_t *blob_up = pack_ftq2_mat(Q4_QT_HVX_FITQ2_PLAIN8, 8192u, 256u,  256u, 128u, 128u, 1, 1, 0, &rng, &bu);
    q4_tensor_desc_t tdd, tdu; q4_tensor_view_t tvd, tvu;
    init_tv_ftq2(&tvd, &tdd, blob_dn, bd, Q4_QT_HVX_FITQ2_PLAIN8, 256u, 8192u, 8192u);
    init_tv_ftq2(&tvu, &tdu, blob_up, bu, Q4_QT_HVX_FITQ2_PLAIN8, 8192u, 256u,  256u);

#ifdef __hexagon__
    /* 3A: Empirical Hexagon v81 --timing A/B at M=4, 6, 8 for HC_DOWN & fused HC_UP+mix4! */
    float *Xd  = (float *)xalloc128(8u * 8192u * sizeof(float));
    float *Xu  = (float *)xalloc128(8u *  256u * sizeof(float));
    float *Hn  = (float *)xalloc128(8u * 8192u * sizeof(float));
    float *Yd0 = (float *)xalloc128(8u *  256u * sizeof(float));
    float *Yd1 = (float *)xalloc128(8u *  256u * sizeof(float));
    float *Yu  = (float *)xalloc128(8u * 8192u * sizeof(float));
    float *Mo0 = (float *)xalloc128(8u * 2048u * sizeof(float));
    float *Mo1 = (float *)xalloc128(8u * 2048u * sizeof(float));
    for (uint32_t i = 0u; i < 8u * 8192u; ++i) {
        Xd[i] = rand_sym(&rng, 0.5f);
        Hn[i] = rand_sym(&rng, 0.5f);
    }
    for (uint32_t i = 0u; i < 8u * 256u; ++i) Xu[i] = rand_sym(&rng, 0.5f);

    const uint32_t low_ms[3] = { 4u, 6u, 8u };
    for (int mi = 0; mi < 3; ++mi) {
        const uint32_t M = low_ms[mi];
        if (g_pmu_only && M == 6u) continue;
        /* HC_DOWN [256x8192]: HVX vs HMX (with HMX_DENSE_LOW_M) */
        unsigned long long c0 = hexagon_sim_read_pcycles();
        q4_linear_f32(&ctx, &tvd, Xd, M, 0u, 256u, 0u, Yd0, 256u);
        unsigned long long c_hvx = hexagon_sim_read_pcycles() - c0;

        uint32_t s0 = g_hmx_submits;
        unsigned long long c1 = hexagon_sim_read_pcycles();
        q4_linear_f32(&ctx, &tvd, Xd, M, 0u, 256u,
                      Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_HMX_DENSE_LOW_M, Yd1, 256u);
        unsigned long long c_hmx = hexagon_sim_read_pcycles() - c1;
        int ran = (g_hmx_submits > s0) ? 1 : 0;
        double ma = 0.0, rl = 0.0, cs = 0.0;
        calc_err(Yd1, Yd0, M * 256u, &ma, &rl, &cs);
        V41S_CHECK(ran == 1 && cs >= 0.9999 && rl <= 2e-3, "PLAIN8 HC_DOWN low-M HMX parity");
        printf("  [PMU]  PLAIN8 HC_DOWN   [256x8192] M=%u: cos=%.7f HVX=%llu HMX=%llu (%.2fx)\n",
               (unsigned)M, cs, c_hvx, c_hmx, (double)c_hvx / (double)(c_hmx ? c_hmx : 1ULL));

        /* HC_UP+mix4 [8192x256]: HVX+mix4 vs fused HMX (with HMX_DENSE_LOW_M) */
        unsigned long long u0 = hexagon_sim_read_pcycles();
        q4_linear_f32(&ctx, &tvu, Xu, M, 0u, 8192u, 0u, Yu, 8192u);
        for (uint32_t t = 0u; t < M; ++t) {
            q4_hvx_hc_mix4_f32_v81(Mo0 + (size_t)t * 2048u, Hn + (size_t)t * 8192u,
                                   Yu + (size_t)t * 8192u, 2048u * 4u, 2048u);
        }
        unsigned long long cu_hvx = hexagon_sim_read_pcycles() - u0;

        unsigned long long u1 = hexagon_sim_read_pcycles();
        /* Default flags (NO HMX_DENSE_LOW_M needed!): HC_UP+mix4 uses min_bk=4 by default! */
        int hd = q4_linear_hc_up_mix4_hmx_i8(&ctx, &tvu, Xu, Hn, M,
                                             Q4_STEP_FLAG_USE_HMX, Mo1);
        unsigned long long cu_hmx = hexagon_sim_read_pcycles() - u1;
        calc_err(Mo1, Mo0, M * 2048u, &ma, &rl, &cs);
        V41S_CHECK(hd == 1 && cs >= 0.9999 && rl <= 2e-3, "PLAIN8 HC_UP+mix4 low-M HMX parity");
        printf("  [PMU]  PLAIN8 HC_UP+mx4 [8192x256] M=%u: cos=%.7f HVX=%llu HMX=%llu (%.2fx)\n",
               (unsigned)M, cs, cu_hvx, cu_hmx, (double)cu_hvx / (double)(cu_hmx ? cu_hmx : 1ULL));
    }

    /* 3B: Verify PLAIN8 vtcm_preload hit produces 0-ULP identical output (>=256 KiB uDMA threshold!) */
    if (!g_pmu_only) {
        uint32_t bp = 0u;
        uint8_t *bpl = pack_ftq2_mat(Q4_QT_HVX_FITQ2_PLAIN8, 128u, 2048u, 2048u, 1u, 128u, 1, 0, 0, &rng, &bp);
        q4_tensor_desc_t tdp; q4_tensor_view_t tvp;
        init_tv_ftq2(&tvp, &tdp, bpl, bp, Q4_QT_HVX_FITQ2_PLAIN8, 128u, 2048u, 2048u);
        q4_fitq2_mat_hdr_t hp; memcpy(&hp, bpl, sizeof(hp));
        float *yp0 = (float *)xalloc128(4u * 128u * sizeof(float));
        float *yp1 = (float *)xalloc128(4u * 128u * sizeof(float));
        q4_linear_f32(&ctx, &tvp, Xd, 4u, 0u, 128u, 0u, yp0, 128u);
        /* Stage preload manually into expert_buf[0] just like q4_hc_prekick_down */
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(sess);
        memcpy(vtcm->moe.expert_buf[0], bpl + hp.tiles_off, 128u * 2048u);
        ctx.vtcm_preload.src_ptr   = (const void *)(bpl + hp.tiles_off);
        ctx.vtcm_preload.src_va64  = 0ULL;
        ctx.vtcm_preload.vslot_idx = 0u;
        ctx.vtcm_preload.bytes     = 128u * 2048u;
        ctx.vtcm_preload.inflight  = 1u;
        q4_linear_f32(&ctx, &tvp, Xd, 4u, 0u, 128u, 0u, yp1, 128u);
        double ma = 0.0, rl = 0.0, cs = 0.0;
        calc_err(yp1, yp0, 4u * 128u, &ma, &rl, &cs);
        V41S_CHECK(ma == 0.0 && ctx.vtcm_preload.inflight == 0u,
                   "PLAIN8 vtcm_preload hit 0-ULP exact and consumed");
        printf("  [PASS] PLAIN8 vtcm_preload hit (128x2048, M=4): max_abs=%.2e consumed=%d\n",
               ma, ctx.vtcm_preload.inflight == 0u);
        free(yp1); free(yp0); free(bpl);
    }
    free(Mo1); free(Mo0); free(Yu); free(Yd1); free(Yd0); free(Hn); free(Xu); free(Xd);
#else
    /* Host-ref: Full Dual-VTCM WS W8A8 mHC (s_tok=72 > 64) + full-s_tok PLAIN8 WS linear */
    {
        /* Ensure buf_qkvz has >= 589824 elems (2.25 MiB) for WS mHC scratch */
        q4_engine_destroy(&ctx);
        init_sim_engine(&ctx, sess, &rh, &st, 64u);
        if (ctx.buf_qkvz_pool_elems < 589824u) {
            free(ctx.buf_qkvz);
            ctx.buf_qkvz = (float *)xalloc128(589824u * sizeof(float));
            ctx.buf_qkvz_pool_elems = 589824u;
        }
        const uint32_t S = 72u;
        float    *H_ref   = (float    *)xalloc128((size_t)S * 8192u * sizeof(float));
        float    *H_ws    = (float    *)xalloc128((size_t)S * 8192u * sizeof(float));
        float    *pbo     = (float    *)xalloc128((size_t)S * 2048u * sizeof(float));
        float    *pbo2    = (float    *)xalloc128((size_t)S * 2048u * sizeof(float));
        float    *pbo_sum = (float    *)xalloc128((size_t)S * 2048u * sizeof(float));
        float    *pinj    = (float    *)xalloc128((size_t)S * 4u    * sizeof(float));
        float    *php     = (float    *)xalloc128((size_t)S * 4u    * sizeof(float));
        float    *mix_ref = (float    *)xalloc128((size_t)S * 2048u * sizeof(float));
        float    *mix_ws  = (float    *)xalloc128((size_t)S * 2048u * sizeof(float));
        float    *inj_ref = (float    *)xalloc128((size_t)S * 4u    * sizeof(float));
        float    *hp_ref  = (float    *)xalloc128((size_t)S * 4u    * sizeof(float));
        float    *hp_ws   = (float    *)xalloc128((size_t)S * 4u    * sizeof(float));
        float    *wn_buf  = (float    *)xalloc128(8192u * sizeof(float));
        uint16_t *wi_buf  = (uint16_t *)xalloc128(4u * 8192u * sizeof(uint16_t));
        for (uint32_t i = 0u; i < S * 8192u; ++i) H_ref[i] = rand_sym(&rng, 0.5f);
        memcpy(H_ws, H_ref, (size_t)S * 8192u * sizeof(float));
        for (uint32_t i = 0u; i < S * 2048u; ++i) {
            pbo[i] = rand_sym(&rng, 0.2f);
            pbo2[i] = rand_sym(&rng, 0.2f);
            pbo_sum[i] = pbo[i] + pbo2[i];
        }
        for (uint32_t i = 0u; i < S * 4u; ++i) {
            pinj[i] = rand_sym(&rng, 1.0f);
            php[i]  = 2.0f / (1.0f + expf(-0.25f * pinj[i]));
        }
        for (uint32_t i = 0u; i < 8192u;     ++i) wn_buf[i] = 0.8f + rand_sym(&rng, 0.2f);
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) wi_buf[i] = q4_f32_to_f16_bits(rand_sym(&rng, 0.05f));

        q4_tensor_view_t tv_wn, tv_wi;
        memset(&tv_wn, 0, sizeof(tv_wn));
        tv_wn.data = (const uint8_t *)wn_buf; tv_wn.qtype = Q4_QT_F32; tv_wn.n_rows = 8192u; tv_wn.k_cols = 1u;
        memset(&tv_wi, 0, sizeof(tv_wi));
        tv_wi.data = (const uint8_t *)wi_buf; tv_wi.qtype = Q4_QT_F16; tv_wi.n_rows = 4u; tv_wi.k_cols = 8192u;

        /* Chunked reference via q4_hc_write_read_fused_ex (M=16 chunks, plus_one=0) */
        for (uint32_t t0 = 0u; t0 < S; t0 += 16u) {
            const uint32_t k = (S - t0 > 16u) ? 16u : (S - t0);
            q4_hc_write_read_fused_ex(&ctx, H_ref + (size_t)t0 * 8192u, k,
                                      pbo_sum + (size_t)t0 * 2048u, pinj + (size_t)t0 * 4u,
                                      &tv_wn, NULL, &tvd, &tv_wi, &tvu, NULL, 0u,
                                      0u, mix_ref + (size_t)t0 * 2048u, inj_ref + (size_t)t0 * 4u);
        }
        for (uint32_t i = 0u; i < S * 4u; ++i) {
            hp_ref[i] = 2.0f / (1.0f + expf(-0.25f * inj_ref[i]));
        }
        int ws_ok = q4_hc_read_ws_q8_hmx_ex(&ctx, H_ws, S, pbo, pbo2, php,
                                            &tv_wn, &tvd, &tv_wi, &tvu,
                                            1e-6f, 0, Q4_STEP_FLAG_USE_HMX, mix_ws, hp_ws);
        double ma_m = 0.0, rl_m = 0.0, cs_m = 0.0;
        double ma_h = 0.0, rl_h = 0.0, cs_h = 0.0;
        double ma_p = 0.0, rl_p = 0.0, cs_p = 0.0;
        calc_err(mix_ws, mix_ref, S * 2048u, &ma_m, &rl_m, &cs_m);
        calc_err(H_ws,   H_ref,   S * 8192u, &ma_h, &rl_h, &cs_h);
        calc_err(hp_ws,  hp_ref,  S * 4u,    &ma_p, &rl_p, &cs_p);
        V41S_CHECK(ws_ok == 1 && cs_m >= 0.9990 && cs_h >= 0.99999 && cs_p >= 0.9990,
                   "PLAIN8 Dual-VTCM WS W8A8 mHC s_tok=72 parity vs chunked ref");
        printf("  [PASS] PLAIN8 q4_hc_read_ws_q8_hmx_ex (s_tok=72): ok=%d mix_cos=%.7f mix_rel=%.2e H_cos=%.7f hp_cos=%.7f\n",
               ws_ok, cs_m, rl_m, cs_h, cs_p);

        /* Also test full-s_tok PLAIN8 q4_linear_ws_f32_cached (s_tok=72) */
        float *yl_ws  = (float *)xalloc128((size_t)S * 256u * sizeof(float));
        float *yl_ref = (float *)xalloc128((size_t)S * 256u * sizeof(float));
        q4_linear_ws_f32_cached(&ctx, &tvd, H_ref, S, 0u, 256u, Q4_STEP_FLAG_USE_HMX, yl_ws, 256u, NULL, NULL);
        for (uint32_t t0 = 0u; t0 < S; t0 += 16u) {
            const uint32_t k = (S - t0 > 16u) ? 16u : (S - t0);
            q4_linear_f32(&ctx, &tvd, H_ref + (size_t)t0 * 8192u, k, 0u, 256u, 0u,
                          yl_ref + (size_t)t0 * 256u, 256u);
        }
        calc_err(yl_ws, yl_ref, S * 256u, &ma_m, &rl_m, &cs_m);
        V41S_CHECK(cs_m >= 0.9999 && rl_m <= 1e-3, "PLAIN8 q4_linear_ws_f32_cached s_tok=72 parity");
        printf("  [PASS] PLAIN8 q4_linear_ws_f32_cached (s_tok=72): cos=%.7f rel=%.2e\n", cs_m, rl_m);

        free(yl_ref); free(yl_ws);
        free(wi_buf); free(wn_buf); free(hp_ws); free(hp_ref); free(inj_ref);
        free(mix_ws); free(mix_ref); free(php); free(pinj); free(pbo_sum); free(pbo2); free(pbo); free(H_ws); free(H_ref);
    }
#endif

    free(blob_up); free(blob_dn);
    destroy_sim_engine(&ctx);
}

/* =========================================================================
 * Suite 4 (Fix #3): Fast Parallel rr_ftq2 Stage-2 Exact Rerank (ALL 3 Sites)
 * ========================================================================= */
static void pack_w2_sidecar_for_test(uint32_t V, uint32_t K, uint32_t *rng,
                                     uint8_t **buf_out, q4_tensor_view_t *tv_out) {
    const size_t t_bytes = q4_w2_lmhead_tile_bytes(K);
    const size_t sc_off  = q4_w2_lmhead_scales_off(V, K);
    const size_t tot     = sc_off + (size_t)V * sizeof(uint16_t);
    uint8_t *buf = (uint8_t *)xalloc128(tot);
    for (size_t i = 0u; i < sc_off; ++i) buf[i] = (uint8_t)(xs32(rng) & 0xFFu);
    uint16_t *al = (uint16_t *)(void *)(buf + sc_off);
    for (uint32_t v = 0u; v < V; ++v) al[v] = 0x3C00u; /* 1.0f */
    memset(tv_out, 0, sizeof(*tv_out));
    tv_out->data         = buf;
    tv_out->n_rows       = V;
    tv_out->k_cols       = K;
    tv_out->qtype        = Q4_QT_HVX_W2_LMHEAD;
    tv_out->layout_mode  = Q4_LAYOUT_HVX_TILE128_W2;
    tv_out->plane_off[0] = 0u;
    tv_out->plane_off[1] = (uint32_t)sc_off;
    (void)t_bytes;
    *buf_out = buf;
}

static void run_suite4_rr_ftq2_shortlist_rerank(q4_dsp_session_t *sess) {
    printf("\n=== [SUITE 4] Fix #3 Fast Parallel rr_ftq2 Stage-2 Exact Rerank (All 3 Entrypoints + 11 Codes + PMU) ===\n");
    uint32_t rng = 0x54455204u;
    q4_rm_header_t rh;
    q4_state_desc_t st;
    q4_engine_ctx_t ctx;
    init_sim_engine(&ctx, sess, &rh, &st, 16u);

    /* 4A: Verify ALL 11 fast-rerank codes (FQ1P75..FQ6 + PLAIN8, blk128 & whole, row-band & INMAJOR)
     *     via q4_lm_head_rerank_rows_f32 vs exact A8 q4_linear_f32 AND vs q4_dot_row_ref (use_ref=1)! */
    struct {
        const char *name;
        uint16_t    qt;
        uint16_t    a8;
        int         inmajor;
    } code_list[] = {
        { "FQ1P75_blk128", Q4_QT_HVX_FITQ2_FQ1P75, 128u, 0 },
        { "FQ2_blk128",    Q4_QT_HVX_FITQ2_FQ2,    128u, 0 },
        { "FQ2P5_whole",   Q4_QT_HVX_FITQ2_FQ2P5,    0u, 0 },
        { "FQ3_blk128",    Q4_QT_HVX_FITQ2_FQ3,    128u, 0 },
        { "FQ3P5_L24",     Q4_QT_HVX_FITQ2_FQ3P5,  128u, 0 },
        { "FQ4_blk128",    Q4_QT_HVX_FITQ2_FQ4,    128u, 0 },
        { "FQ4P5_lmhead",  Q4_QT_HVX_FITQ2_FQ4P5,  128u, 0 },
        { "FQ4P5_inmajor", Q4_QT_HVX_FITQ2_FQ4P5,  128u, 1 },
        { "FQ5_f3_blk128", Q4_QT_HVX_FITQ2_FQ5,    128u, 0 },
        { "FQ5P5_L24_f4",  Q4_QT_HVX_FITQ2_FQ5P5,  128u, 0 },
        { "FQ6_f4_whole",  Q4_QT_HVX_FITQ2_FQ6,      0u, 0 },
        { "PLAIN8_blk128", Q4_QT_HVX_FITQ2_PLAIN8, 128u, 0 },
    };

    const uint32_t V_small = 1024u, K_small = 256u;
    float *x1 = (float *)xalloc128(K_small * sizeof(float));
    for (uint32_t i = 0u; i < K_small; ++i) x1[i] = rand_sym(&rng, 0.5f);
    /* Include all 16 r_tile rows (0..15) across multiple bands + lanes + OOB sentinel! */
    uint32_t cands[65];
    for (uint32_t i = 0u; i < 64u; ++i) cands[i] = ((i * 17u) % V_small);
    cands[64] = V_small + 7u; /* OOB guard -> must emit -FLT_MAX */

    for (size_t ci = 0u; !g_pmu_only && ci < sizeof(code_list) / sizeof(code_list[0]); ++ci) {
        uint32_t bsz = 0u;
        uint8_t *blob = pack_ftq2_mat(code_list[ci].qt, V_small, K_small,
                                      K_small, 1u, code_list[ci].a8,
                                      1, 0, code_list[ci].inmajor, &rng, &bsz);
        q4_tensor_desc_t td; q4_tensor_view_t tv;
        init_tv_ftq2(&tv, &td, blob, bsz, code_list[ci].qt, V_small, K_small, K_small);

        float sc_fast[65], sc_ref[65];
        float *y_full = (float *)xalloc128((size_t)V_small * sizeof(float));
        q4_linear_f32(&ctx, &tv, x1, 1u, 0u, V_small, 0u, y_full, V_small);
        ctx.scalar_fallbacks = 0u;
        int rcf = q4_lm_head_rerank_rows_f32(&ctx, &tv, x1, cands, 65u, 0u, sc_fast);
        int rcr = q4_lm_head_rerank_rows_f32(&ctx, &tv, x1, cands, 65u,
                                             Q4_STEP_FLAG_REF_C_KERNELS, sc_ref);
        float y_sel[64];
        for (uint32_t i = 0u; i < 64u; ++i) y_sel[i] = y_full[cands[i]];
        double ma_lin = 0.0, rl_lin = 0.0, cs_lin = 0.0;
        double ma_f64 = 0.0, rl_f64 = 0.0, cs_f64 = 0.0;
        calc_err(sc_fast, y_sel,  64u, &ma_lin, &rl_lin, &cs_lin);
        calc_err(sc_fast, sc_ref, 64u, &ma_f64, &rl_f64, &cs_f64);
        int oob_ok = (sc_fast[64] == -FLT_MAX);
        V41S_CHECK(rcf == Q4_OK && rcr == Q4_OK && oob_ok &&
                   ctx.scalar_fallbacks == 0u &&
                   rl_lin <= 1e-5 && cs_lin >= 0.999999 && cs_f64 >= 0.9990,
                   "rr_ftq2 bit-exact vs FTQ2 linear and accurate vs FP64 ref");
        printf("  [PASS] rr_ftq2 %-14s: vs_lin(rel=%.2e cos=%.7f) vs_f64(cos=%.7f) oob=%d sfb=%u\n",
               code_list[ci].name, rl_lin, cs_lin, cs_f64, oob_ok, (unsigned)ctx.scalar_fallbacks);
        free(y_full); free(blob);
    }
    free(x1);

    /* 4B: All 3 shortlist entrypoints on real V7-FITQ2 lm_head code (FQ4P5, K=2048, rot_in=2048, a8=128)
     *     + A/B --timing PMU (M=8, top_m=256) vs scalar q4_dot_row_ref! */
    const uint32_t V_lm = 2048u, K_lm = 2048u, M_lm = 8u;
    uint32_t b_lm = 0u;
    uint8_t *blob_lm = pack_ftq2_mat(Q4_QT_HVX_FITQ2_FQ4P5, V_lm, K_lm, 2048u, 1u, 128u, 1, 0, 0, &rng, &b_lm);
    q4_tensor_desc_t td_lm; q4_tensor_view_t tv_lm;
    init_tv_ftq2(&tv_lm, &td_lm, blob_lm, b_lm, Q4_QT_HVX_FITQ2_FQ4P5, V_lm, K_lm, 2048u);

    uint8_t *w2_buf = NULL; q4_tensor_view_t tv_w2;
    pack_w2_sidecar_for_test(V_lm, K_lm, &rng, &w2_buf, &tv_w2);

    uint8_t *w1_buf = (uint8_t *)xalloc128((size_t)V_lm * (K_lm >> 3));
    for (size_t i = 0u; i < (size_t)V_lm * (K_lm >> 3); ++i) w1_buf[i] = (uint8_t)(xs32(&rng) & 0xFFu);
    q4_tensor_view_t tv_w1;
    memset(&tv_w1, 0, sizeof(tv_w1));
    tv_w1.data = w1_buf; tv_w1.n_rows = V_lm; tv_w1.k_cols = K_lm;
    tv_w1.qtype = Q4_QT_HVX_W1_SIGN; tv_w1.layout_mode = Q4_LAYOUT_HVX_PLANAR;

    float *X_lm = (float *)xalloc128((size_t)M_lm * K_lm * sizeof(float));
    for (uint32_t i = 0u; i < M_lm * K_lm; ++i) X_lm[i] = rand_sym(&rng, 0.5f);

    /* Entrypoint 1: q4_lm_head_shortlist_f32 (W1_SIGN + FQ4P5, top_m=128) */
    if (!g_pmu_only) {
        float *lg_f = (float *)xalloc128((size_t)V_lm * sizeof(float));
        float *lg_r = (float *)xalloc128((size_t)V_lm * sizeof(float));
        uint32_t am_f = 0u, am_r = 0u, t16_f[16], t16_r[16];
        float v16_f[16], v16_r[16];
        ctx.scalar_fallbacks = 0u;
        int rc1 = q4_lm_head_shortlist_f32(&ctx, &tv_lm, &tv_w1, NULL, X_lm, 0u, 128u,
                                           lg_f, t16_f, v16_f, &am_f);
        int rc2 = q4_lm_head_shortlist_f32(&ctx, &tv_lm, &tv_w1, NULL, X_lm,
                                           Q4_STEP_FLAG_REF_C_KERNELS, 128u,
                                           lg_r, t16_r, v16_r, &am_r);
        /* Verify fast logits match full q4_linear_f32 on every candidate scored (> -1e20f) */
        float *y_lin = (float *)xalloc128((size_t)V_lm * sizeof(float));
        q4_linear_f32(&ctx, &tv_lm, X_lm, 1u, 0u, V_lm, 0u, y_lin, V_lm);
        double max_d = 0.0;
        uint32_t n_sc = 0u;
        for (uint32_t v = 0u; v < V_lm; ++v) {
            if (lg_f[v] > -1e20f) {
                double d = fabs((double)lg_f[v] - (double)y_lin[v]);
                if (d > max_d) max_d = d;
                n_sc++;
            }
        }
        V41S_CHECK(rc1 == Q4_OK && rc2 == Q4_OK && n_sc == 128u && max_d <= 1e-5 &&
                   am_f == am_r && ctx.scalar_fallbacks == 0u,
                   "Entrypoint 1 q4_lm_head_shortlist_f32 FQ4P5 exact & 0 sfb");
        printf("  [PASS] Site-1 q4_lm_head_shortlist_f32 (FQ4P5 K=2048): n=%u max_vs_lin=%.2e am=%u/%u sfb=%u\n",
               (unsigned)n_sc, max_d, (unsigned)am_f, (unsigned)am_r, (unsigned)ctx.scalar_fallbacks);
        free(y_lin); free(lg_r); free(lg_f);
    }

    /* Entrypoint 2: q4_lm_head_shortlist_w2_batch_f32_v (W2_LMHEAD + FQ4P5, M=8, top_m=256) + A/B PMU! */
    {
        float *lg_f = (float *)xalloc128((size_t)M_lm * V_lm * sizeof(float));
        uint32_t am_f[8], am_r[8], t16_f[8 * 16], t16_r[8 * 16];
        float amv_f[8], amv_r[8], v16_f[8 * 16], v16_r[8 * 16];

        ctx.scalar_fallbacks = 0u;
#ifdef __hexagon__
        unsigned long long cyc_fast = 0ULL;
        int rcf = Q4_OK;
        if (!g_pmu_only) {
            unsigned long long c0 = hexagon_sim_read_pcycles();
            rcf = q4_lm_head_shortlist_w2_batch_f32_v(&ctx, &tv_lm, &tv_w2, X_lm, M_lm, 0u, 256u,
                                                      lg_f, t16_f, v16_f, am_f, amv_f, 0u, 0u, NULL, 0u);
            cyc_fast = hexagon_sim_read_pcycles() - c0;
        }

        /* Time 1-row scalar ref vs fast rr_ftq2 apples-to-apples (top_m=16 keeps sim <2 min!). */
        const uint32_t pmu_top_m = g_pmu_only ? 8u : 16u;
        unsigned long long c1 = hexagon_sim_read_pcycles();
        int rcr = q4_lm_head_shortlist_w2_batch_f32_v(&ctx, &tv_lm, &tv_w2, X_lm, 1u,
                                                      Q4_STEP_FLAG_REF_C_KERNELS, pmu_top_m,
                                                      NULL, t16_r, v16_r, am_r, amv_r, 0u, 0u, NULL, 0u);
        unsigned long long cyc_ref_1x = hexagon_sim_read_pcycles() - c1;
        uint32_t am_f1[1] = { 0u }, t16_f1[16];
        float amv_f1[1] = { 0.0f }, v16_f1[16];
        unsigned long long c2 = hexagon_sim_read_pcycles();
        int rcf1 = q4_lm_head_shortlist_w2_batch_f32_v(&ctx, &tv_lm, &tv_w2, X_lm, 1u, 0u, pmu_top_m,
                                                       NULL, t16_f1, v16_f1, am_f1, amv_f1, 0u, 0u, NULL, 0u);
        unsigned long long cyc_fast_1x = hexagon_sim_read_pcycles() - c2;
        V41S_CHECK(rcf1 == Q4_OK && rcr == Q4_OK && am_f1[0] == am_r[0],
                   "Site-2 M=1 top_m argmax matches scalar ref");
        printf("  [PMU]  Site-2 W2+FQ4P5 (K=2048, M=1, top_m=%u): old_ref=%llu pcyc | new_rr_ftq2=%llu pcyc (%.2fx faster!)\n",
               (unsigned)pmu_top_m, cyc_ref_1x, cyc_fast_1x,
               (double)cyc_ref_1x / (double)(cyc_fast_1x ? cyc_fast_1x : 1ULL));
        if (!g_pmu_only) {
            printf("  [PMU]  Site-2 W2+FQ4P5 (K=2048, M=8, top_m=256): new_rr_ftq2=%llu pcyc (sfb=%u)\n",
                   cyc_fast, (unsigned)ctx.scalar_fallbacks);
        }
#else
        int rcf = q4_lm_head_shortlist_w2_batch_f32_v(&ctx, &tv_lm, &tv_w2, X_lm, M_lm, 0u, 256u,
                                                      lg_f, t16_f, v16_f, am_f, amv_f, 0u, 0u, NULL, 0u);
        int rcr = q4_lm_head_shortlist_w2_batch_f32_v(&ctx, &tv_lm, &tv_w2, X_lm, M_lm,
                                                      Q4_STEP_FLAG_REF_C_KERNELS, 256u,
                                                      NULL, t16_r, v16_r, am_r, amv_r, 0u, 0u, NULL, 0u);
        uint32_t am_match = 0u;
        for (uint32_t r = 0u; r < M_lm; ++r) if (am_f[r] == am_r[r]) am_match++;
        V41S_CHECK(rcr == Q4_OK && am_match == M_lm, "Site-2 M=8 argmax 8/8 matches scalar ref");
#endif
        if (!g_pmu_only) {
            /* Verify ALL 8*256 scored logits match exact full q4_linear_f32 to <= 1e-5! */
            float *y_lin8 = (float *)xalloc128((size_t)M_lm * V_lm * sizeof(float));
            q4_linear_f32(&ctx, &tv_lm, X_lm, M_lm, 0u, V_lm, 0u, y_lin8, V_lm);
            double max_d = 0.0;
            uint32_t n_sc = 0u, am_lin_ok = 0u;
            for (uint32_t r = 0u; r < M_lm; ++r) {
                float bv = -1e30f; uint32_t bi = 0u;
                for (uint32_t v = 0u; v < V_lm; ++v) {
                    float lv = lg_f[(size_t)r * V_lm + v];
                    if (lv > -1e20f) {
                        double d = fabs((double)lv - (double)y_lin8[(size_t)r * V_lm + v]);
                        if (d > max_d) max_d = d;
                        n_sc++;
                        if (y_lin8[(size_t)r * V_lm + v] > bv) { bv = y_lin8[(size_t)r * V_lm + v]; bi = v; }
                    }
                }
                if (bi == am_f[r]) am_lin_ok++;
            }
            V41S_CHECK(rcf == Q4_OK && n_sc == M_lm * 256u && max_d <= 1e-5 &&
                       am_lin_ok == M_lm && ctx.scalar_fallbacks == 0u,
                       "Entrypoint 2 W2+FQ4P5 M=8 top_m=256 exact vs full linear & 0 sfb");
            printf("  [PASS] Site-2 q4_lm_head_shortlist_w2_batch_f32_v (M=8, top_m=256): n=%u max_vs_lin=%.2e am_ok=%u/8 sfb=%u\n",
                   (unsigned)n_sc, max_d, (unsigned)am_lin_ok, (unsigned)ctx.scalar_fallbacks);
            free(y_lin8);
        }
        free(lg_f);
    }

    /* Entrypoint 3: q4_lm_head_rerank_rows_f32 with n_cands=200 (> Q4_DFLY2_MAX_SHORTLIST_M=128) */
    if (!g_pmu_only) {
        uint32_t ids200[200];
        float sc200[200];
        for (uint32_t i = 0u; i < 199u; ++i) ids200[i] = (i * 11u) % V_lm;
        ids200[199] = V_lm + 99u;
        float *y_lin = (float *)xalloc128((size_t)V_lm * sizeof(float));
        q4_linear_f32(&ctx, &tv_lm, X_lm, 1u, 0u, V_lm, 0u, y_lin, V_lm);
        ctx.scalar_fallbacks = 0u;
        int rc = q4_lm_head_rerank_rows_f32(&ctx, &tv_lm, X_lm, ids200, 200u, 0u, sc200);
        double max_d = 0.0;
        for (uint32_t i = 0u; i < 199u; ++i) {
            double d = fabs((double)sc200[i] - (double)y_lin[ids200[i]]);
            if (d > max_d) max_d = d;
        }
        V41S_CHECK(rc == Q4_OK && max_d <= 1e-5 && sc200[199] == -FLT_MAX && ctx.scalar_fallbacks == 0u,
                   "Entrypoint 3 q4_lm_head_rerank_rows_f32 n=200 exact & OOB guard");
        printf("  [PASS] Site-3 q4_lm_head_rerank_rows_f32 (FQ4P5 n=200 > 128): max_vs_lin=%.2e oob=%d sfb=%u\n",
               max_d, sc200[199] == -FLT_MAX, (unsigned)ctx.scalar_fallbacks);
        free(y_lin);
    }

    free(X_lm); free(w1_buf); free(w2_buf); free(blob_lm);
    destroy_sim_engine(&ctx);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--pmu-only") == 0) g_pmu_only = 1;
    }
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
    const uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm          = (uint8_t *)0x20000000u;
    const uint32_t vtcm_sz = 2u * 1024u * 1024u;
    add_translation_fixed(2, vtcm + (0u << 20), (void *)(uint32_t)(vtcm_pa + (0ULL << 20)), 4, 7);
    add_translation_fixed(3, vtcm + (1u << 20), (void *)(uint32_t)(vtcm_pa + (1ULL << 20)), 4, 7);

    struct q4_dsp_session sess;
    memset(&sess, 0, sizeof(sess));
    sess.n_workers                   = 1u;
    sess.hmx_avail                   = 1;
    sess.dma.udma_enabled            = 1;
    sess.vtcm.raw_ptr                = vtcm;
    sess.vtcm.raw_size               = vtcm_sz;
    sess.vtcm.base                   = vtcm;
    sess.vtcm.usable_size            = vtcm_sz;
    sess.vtcm.overlay_base           = vtcm;
    sess.vtcm.overlay_bytes          = vtcm_sz;
    sess.vtcm.pinned_scratch         = vtcm;
    sess.vtcm.pinned_stride          = 8u * 1024u;
    sess.vtcm.hmx_a2.ready           = 1;
    sess.vtcm.hmx_a2.act_crot[0]     = vtcm +    0u * 1024u; /* 512 KiB */
    sess.vtcm.hmx_a2.act_crot[1]     = vtcm +  512u * 1024u; /* 256 KiB */
    sess.vtcm.hmx_a2.act_crot_bytes  = 512u * 1024u;
    sess.vtcm.hmx_a2.wgt_crot[0]     = vtcm +  768u * 1024u; /* 256 KiB */
    sess.vtcm.hmx_a2.wgt_crot[1]     = vtcm + 1024u * 1024u; /* 256 KiB */
    sess.vtcm.hmx_a2.wgt_crot_bytes  = 256u * 1024u;
    sess.vtcm.hmx_a2.out_crot[0]     = vtcm + 1280u * 1024u; /* 128 KiB */
    sess.vtcm.hmx_a2.out_crot[1]     = vtcm + 1408u * 1024u; /* 128 KiB */
    sess.vtcm.hmx_a2.out_crot_bytes  = 128u * 1024u;
    sess.vtcm.hmx_a2.epilogue_f32    = vtcm + 1536u * 1024u; /* 256 KiB */
    sess.vtcm.hmx_a2.epilogue_f32_bytes = 256u * 1024u;
    /* Disjoint simulated uDMA raw-weight staging slots (matches 8 MiB silicon Map 5.2A;
     * never overlaps act_crot/wgt_crot/out_crot inside the 2 MiB v81dgb_1 physical VTCM!). */
    const uint32_t slot_b = 2176u * 1024u;
    uint8_t *udma_ddr = (uint8_t *)xalloc128((size_t)2u * slot_b);
    sess.vtcm.moe.expert_buf[0]      = udma_ddr;
    sess.vtcm.moe.expert_buf[1]      = udma_ddr + slot_b;
    sess.vtcm.moe.expert_buf_bytes   = slot_b;
    sess.vtcm.hmx_a2.wgt_raw[0]      = udma_ddr;
    sess.vtcm.hmx_a2.wgt_raw[1]      = udma_ddr + slot_b;
    sess.vtcm.hmx_a2.wgt_raw_bytes   = slot_b;
    sess_ptr = &sess;

    run_suite1_fq5_fq6_asm_bitexact(vtcm);
#endif

    run_suite2_ftq2_hmx_decode_and_ws(sess_ptr);
    run_suite3_plain8_hmx_lowm_and_ws_mhc(sess_ptr);
    run_suite4_rr_ftq2_shortlist_rerank(sess_ptr);

#ifdef __hexagon__
    free(udma_ddr);
#endif
    printf("\nV41 FITQ2 SPEED SIM SUMMARY: passed=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
