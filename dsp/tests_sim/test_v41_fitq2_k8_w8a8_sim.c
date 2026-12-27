/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_fitq2_k8_w8a8_sim.c
 *
 * Dual-target (Hexagon v81 simulator + Host C11 reference dumper) A/B parity & PMU
 * harness for FITQ2 dense decode Deep-HMX at small batch_k (4, 6, 8, 12, 16):
 * W8A8 (forced via -DQ4_FITQ_HMX_W8A8_MIN_BK=4u) vs W8A16 (default 33u) vs HVX
 * barbell/slice path (`flags = 0`), on real FTQ2 weight blobs extracted from a .q4rm.
 *
 * Compile-time knobs (pass identically to dsp/q4_matmul.c and this file):
 *   -DQ4_FITQ_HMX_W8A8_MIN_BK=33u (W8A16 default) or 4u (forced W8A8)
 *   -DQ4_FITQ_HMX_STAGE_PROF      (enables 5-stage pcycle split on __hexagon__)
 *
 * Usage:
 *   Host C11 ref generator (0.2s):
 *     <host_bin> --dump-ref <ftq2_blob.bin> <ref_y.bin>
 *   Hexagon v81 simulator:
 *     hexagon-sim --mv81na_2 <elf> -- parity <blob.bin> <tag> [ref_y.bin]
 *       Full live-HMX run in real 8 MiB VTCM: exact cos/max_abs/rel_l2 vs FP64 ref +
 *       functional pcycles + shared_x act_cache reuse check at batch_k=8.
 *     hexagon-sim --mv81na_2 --timing <elf> -- pmu_pipe <blob.bin> <tag> [max_rows] [bk]
 *       Cycle-accurate --timing on real 8 MiB VTCM for the live decode pipe's HVX stages
 *       (act prep, weight unpack, bias build, fused epilogue); HMX callback is stubbed
 *       because standalone hexagon-sim --timing leaves HMX_CLK=0 and stalls on
 *       CU_MXFIFO_FULL_CYCLES after 4 HMX ops (even on Qualcomm qhblas_hmx).
 *       Optional [bk] (4..16) runs a single batch_k per process to avoid L2 state carryover.
 *     hexagon-sim --mv81 --timing <elf> -- pmu_hvx <blob.bin> <tag> [max_rows] [bk]
 *       Cycle-accurate --timing on default v81dgb_1 for the non-HMX HVX path (flags=0).
 *     hexagon-sim --mv81 --timing <elf> -- pmu_stages <blob.bin> <tag>
 *       Cycle-accurate --timing on default v81dgb_1 (2 MiB VTCM) for isolated per-band
 *       Stage 0 (act prep), Stage 1 (weight unpack), Stage 2 (bias), Stage 4 (epilogue)
 *       and 1-call HMX enqueue (explicitly noting standalone HMX_CLK=0 caveat).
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

#ifndef Q4_FITQ_HMX_W8A8_MIN_BK
#define Q4_FITQ_HMX_W8A8_MIN_BK 33u
#endif
#if defined(Q4_FITQ_HMX_STAGE_PROF) && defined(__hexagon__)
extern uint64_t q4_fitq_hmx_stage_pcyc[5];
#endif

#ifdef __hexagon__
static int g_fail = 0;
#endif

static void *xalloc128(size_t sz) {
    size_t asz = ((sz ? sz : 128u) + 127u) & ~(size_t)127u;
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

static void *xcalloc128(size_t sz) {
    void *p = xalloc128(sz);
    memset(p, 0, sz);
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

static float urand(uint32_t *st) {
    return ((float)(xs32(st) >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

#ifdef __hexagon__
static void calc_err(const float *got, const float *ref, uint32_t n,
                     double *max_abs_out, double *rel_l2_out, double *cos_out) {
    double ma = 0.0, d2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double g = (double)got[i], r = (double)ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *max_abs_out = 1e30; *rel_l2_out = 1e30; *cos_out = -1.0;
            return;
        }
        double d = fabs(g - r);
        if (d > ma) ma = d;
        d2 += d * d; r2 += r * r; g2 += g * g; dot += g * r;
    }
    *max_abs_out = ma;
    *rel_l2_out  = (r2 > 0.0) ? sqrt(d2 / r2) : sqrt(d2);
    *cos_out     = (r2 > 0.0 && g2 > 0.0) ? (dot / sqrt(r2 * g2)) : 0.0;
}
#endif

/* Realistic decode activations: per-channel gamma in [0.3, 1.7], Laplacian body,
 * 1% outlier channels x16, per-token RMS-normalized then scaled by [0.5, 2.0]. */
static void make_acts(float *X, uint32_t M, uint32_t K, uint32_t seed) {
    uint32_t rng = seed;
    float *gam = (float *)xalloc128((size_t)K * sizeof(float));
    for (uint32_t c = 0u; c < K; ++c) {
        gam[c] = 0.3f + 1.4f * urand(&rng);
        if ((xs32(&rng) % 100u) == 0u) gam[c] *= 16.0f;
    }
    for (uint32_t t = 0u; t < M; ++t) {
        float *x = X + (size_t)t * K;
        double ss = 0.0;
        for (uint32_t c = 0u; c < K; ++c) {
            float u = urand(&rng);
            float l = (u < 0.5f) ? logf(2.0f * u) : -logf(2.0f - 2.0f * u);
            x[c] = l * gam[c];
            ss += (double)x[c] * x[c];
        }
        const float sc = (0.5f + 1.5f * urand(&rng)) / (float)sqrt(ss / (double)K + 1e-12);
        for (uint32_t c = 0u; c < K; ++c) x[c] *= sc;
    }
    free(gam);
}

static uint8_t *load_blob(const char *path, uint32_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { printf("[FATAL] cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)xalloc128((size_t)n);
    if (fread(b, 1u, (size_t)n, f) != (size_t)n) { printf("[FATAL] short read %s\n", path); exit(2); }
    fclose(f);
    *out_bytes = (uint32_t)n;
    return b;
}

/* Exact FP64-accumulated reference from raw FTQ2 trellis tiles + s_row + rot_in/rot_out. */
static void ref_ftq2_fp64(const uint8_t *blob, const float *X, uint32_t M,
                          uint32_t row_count, float *Y, uint32_t ys) {
    q4_fitq2_mat_hdr_t h;
    memcpy(&h, blob, sizeof(h));
    const uint32_t K = h.n_cols;
    const uint32_t N = (row_count && row_count <= h.n_rows) ? row_count : h.n_rows;
    const fitq2_code_t *c = &FITQ2_CODES[h.code_id];
    const uint32_t W = h.tile_words, n_kt = K >> 4, nb = (N + 511u) >> 9;
    const uint32_t *tiles_all = (const uint32_t *)(const void *)(blob + h.tiles_off);
    const float *sr_all = (const float *)(const void *)(blob + h.srow_off);
    const uint8_t *ins  = (h.flags & Q4_FITQ2_FLAG_IN_SIGNS)  ? (blob + h.insign_off)  : NULL;
    const uint8_t *outs = (h.flags & Q4_FITQ2_FLAG_OUT_SIGNS) ? (blob + h.outsign_off) : NULL;

    float *xr = (float *)xalloc128((size_t)M * K * sizeof(float));
    for (uint32_t t = 0u; t < M; ++t) {
        memcpy(xr + (size_t)t * K, X + (size_t)t * K, (size_t)K * sizeof(float));
        if (h.rot_in > 1u || ins) q4_fitq_rot_in_inplace(xr + (size_t)t * K, K, h.rot_in, ins);
    }
    float *Wb = (float *)xalloc128((size_t)512u * K * sizeof(float));
    float *yb = (float *)xalloc128(512u * sizeof(float));
    uint32_t tw[FITQ2_MAX_TILE_WORDS];
    uint8_t q256[256];
    for (uint32_t bi = 0u; bi < nb; ++bi) {
        const uint32_t *bt = tiles_all + (size_t)bi * n_kt * W * 32u;
        const uint32_t rows_b = (bi * 512u + 512u <= N) ? 512u : (N - bi * 512u);
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                for (uint32_t w = 0u; w < W; ++w) tw[w] = bt[(size_t)kt * W * 32u + w * 32u + lane];
                (void)fitq2_decode_ring_s8(c, tw, 256u, q256, NULL);
                for (uint32_t rr = 0u; rr < 16u; ++rr) {
                    const uint32_t r_loc = lane * 16u + rr;
                    if (r_loc >= rows_b) continue;
                    const float sc = sr_all[bi * 512u + r_loc] * h.unit_f32;
                    float *dst = Wb + (size_t)r_loc * K + (size_t)kt * 16u;
                    for (uint32_t kk = 0u; kk < 16u; ++kk) {
                        dst[kk] = ((float)q256[rr * 16u + kk] - h.centre_f32) * sc;
                    }
                }
            }
        }
        for (uint32_t t = 0u; t < M; ++t) {
            const float *xt = xr + (size_t)t * K;
            for (uint32_t r = 0u; r < rows_b; ++r) {
                const float *wr = Wb + (size_t)r * K;
                double acc = 0.0;
                for (uint32_t kk = 0u; kk < K; ++kk) acc += (double)wr[kk] * (double)xt[kk];
                yb[r] = (float)acc;
            }
            if (h.rot_out > 1u || outs) {
                q4_fitq_rot_out_inplace(yb, rows_b, h.rot_out, outs ? (outs + bi * 64u) : NULL);
            }
            memcpy(Y + (size_t)t * ys + bi * 512u, yb, (size_t)rows_b * sizeof(float));
        }
    }
    free(yb); free(Wb); free(xr);
}

#ifndef __hexagon__
uint32_t q4_session_n_workers(const q4_dsp_session_t *s) { (void)s; return 1u; }
void q4_pool_dispatch(q4_dsp_session_t *s, q4_work_fn_t fn, void *arg) { (void)s; fn(arg, 0u, 1u); }

/* Host C11 helper: dump exact FP64 Y_ref[16][N] for fast Hexagon parity verification. */
int main(int argc, char **argv) {
    if (argc < 4 || strcmp(argv[1], "--dump-ref") != 0) {
        printf("usage: %s --dump-ref <ftq2_blob.bin> <ref_y.bin>\n", argv[0]);
        return 2;
    }
    uint32_t bsz = 0u;
    uint8_t *blob = load_blob(argv[2], &bsz);
    q4_fitq2_mat_hdr_t h;
    memcpy(&h, blob, sizeof(h));
    if (h.magic != Q4_FITQ2_MAT_MAGIC) { printf("[FATAL] bad FTQ2 magic\n"); return 2; }
    const uint32_t MMAX = 16u, N = h.n_rows, K = h.n_cols;
    float *X = (float *)xalloc128((size_t)MMAX * K * sizeof(float));
    float *Y = (float *)xcalloc128((size_t)MMAX * N * sizeof(float));
    make_acts(X, MMAX, K, 0xC0FFEE11u ^ K);
    ref_ftq2_fp64(blob, X, MMAX, N, Y, N);
    FILE *fo = fopen(argv[3], "wb");
    if (!fo) { printf("[FATAL] cannot write %s\n", argv[3]); return 2; }
    if (fwrite(Y, sizeof(float), (size_t)MMAX * N, fo) != (size_t)MMAX * N) {
        printf("[FATAL] short write %s\n", argv[3]); return 2;
    }
    fclose(fo);
    printf("DUMP_REF_OK %s -> %s (M=%u N=%u K=%u code=%u)\n",
           argv[2], argv[3], (unsigned)MMAX, (unsigned)N, (unsigned)K, (unsigned)h.code_id);
    free(Y); free(X); free(blob);
    return 0;
}
#else

/* ---- Standalone Hexagon-sim runtime stubs ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};
static uint32_t g_hmx_submits = 0u;
static int      g_skip_hmx_cb = 0;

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
    if (fn && !g_skip_hmx_cb) fn(arg);
    return Q4_OK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s)                 { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s)    { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }

static void init_tv(q4_tensor_view_t *tv, q4_tensor_desc_t *td, uint8_t *blob, uint32_t bsz,
                    const q4_fitq2_mat_hdr_t *h) {
    const uint16_t qt = (uint16_t)(Q4_QT_HVX_FITQ2_FQ0P5 + h->code_id);
    memset(td, 0, sizeof(*td));
    td->byte_size       = bsz;
    td->dims[0]         = h->n_cols;
    td->dims[1]         = h->n_rows;
    td->qtype           = qt;
    td->layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
    td->fwht_block_size = (h->rot_in > 1u) ? h->rot_in : 0u;
    memset(tv, 0, sizeof(*tv));
    tv->data            = blob;
    tv->desc            = td;
    tv->k_cols          = h->n_cols;
    tv->n_rows          = h->n_rows;
    tv->qtype           = qt;
    tv->layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
    tv->fwht_block_size = td->fwht_block_size;
}

static void init_ctx(q4_engine_ctx_t *ctx, q4_dsp_session_t *sess,
                     q4_rm_header_t *rh, q4_state_desc_t *st, uint32_t max_n) {
    memset(rh, 0, sizeof(*rh));
    rh->magic = Q4_MAGIC_RM; rh->version = Q4_FORMAT_VERSION; rh->header_bytes = sizeof(*rh);
    rh->n_layers = 1u; rh->hidden_size = 2048u; rh->vocab_size = 2048u; rh->rms_norm_eps = 1e-6f;
    memset(st, 0, sizeof(*st));
    st->rm_header_vaddr = (uint64_t)(uintptr_t)rh;
    memset(ctx, 0, sizeof(*ctx));
    ctx->sess                = sess;
    ctx->state               = st;
    ctx->rm_hdr              = rh;
    ctx->max_batch_k         = 16u;
    ctx->hmx_i8_verified     = 1;
    ctx->buf_fwht_cap_elems  = 81920u;
    ctx->buf_fwht_rot        = (float *)xalloc128((size_t)ctx->buf_fwht_cap_elems * sizeof(float));
    ctx->buf_qkvz_pool_elems = 65536u;
    ctx->buf_qkvz            = (float *)xalloc128((size_t)ctx->buf_qkvz_pool_elems * sizeof(float));
    /* worker_dq must be >= 112 KiB*4 (576 KiB) for HVX barbell staging (offsets +86016/+110592/+111616). */
    ctx->worker_dq           = (float *)xalloc128((size_t)Q4_DSP_MAX_WORKERS * 12288u * sizeof(float));
    ctx->buf_out             = (float *)xalloc128((size_t)16u * max_n * sizeof(float));
    ctx->buf_tmp_a           = ctx->buf_qkvz;
}

static uint32_t map_physical_vtcm(uint8_t **vtcm_out) {
    const uint32_t vb    = __rdcfg(__vtcm_base);
    const uint32_t sz_kb = __rdcfg(__tcm_size) & 0xFFFFu;
    const uint64_t pa    = (uint64_t)vb << 16;
    uint8_t *vtcm        = (uint8_t *)0x20000000u;
    uint32_t mapped_b    = 2u * 1024u * 1024u;
    if (sz_kb >= 8192u) {
        (void)add_translation_extended(2, vtcm + 0x000000u, pa + 0x000000ULL, 0x20u, 7u, 4u, 0u, 0u, 3u);
        (void)add_translation_extended(3, vtcm + 0x400000u, pa + 0x400000ULL, 0x20u, 7u, 4u, 0u, 0u, 3u);
        mapped_b = 8096u * 1024u;
    } else if (sz_kb >= 4096u) {
        (void)add_translation_extended(2, vtcm + 0x000000u, pa + 0x000000ULL, 0x20u, 7u, 4u, 0u, 0u, 3u);
        mapped_b = 4096u * 1024u;
    } else {
        add_translation_fixed(2, vtcm + 0x000000u, (void *)(uint32_t)(pa + 0x000000ULL), 4, 7);
        add_translation_fixed(3, vtcm + 0x100000u, (void *)(uint32_t)(pa + 0x100000ULL), 4, 7);
        mapped_b = 2048u * 1024u;
    }
    *vtcm_out = vtcm;
    return mapped_b;
}

/* Isolated 1-band cycle-accurate stage micro-benchmark strictly inside 2 MiB VTCM (--mv81 --timing). */
static void run_pmu_stages(const uint8_t *blob, const q4_fitq2_mat_hdr_t *h,
                           const char *tag, uint8_t *vtcm, uint32_t vtcm_b) {
    const uint32_t K = h->n_cols, N = h->n_rows, n_kt = K >> 4;
    const uint32_t n_bands = (N + 511u) >> 9;
    const uint8_t *tiles = blob + h->tiles_off;
    const float *srow = (const float *)(const void *)(blob + h->srow_off);
    const uint8_t *ins  = (h->flags & Q4_FITQ2_FLAG_IN_SIGNS)  ? (blob + h->insign_off)  : NULL;
    const uint8_t *outs = (h->flags & Q4_FITQ2_FLAG_OUT_SIGNS) ? (blob + h->outsign_off) : NULL;
    const uint32_t MMAX = 16u;

    float *X       = (float *)xalloc128((size_t)MMAX * K * sizeof(float));
    float *l1_xrot = (float *)xalloc128((size_t)K * sizeof(float));
    uint8_t *l1_q  = (uint8_t *)xalloc128((size_t)4u * K); /* 4xK u8 or 2xK u16 */
    float *l1_swz  = (float *)xalloc128(2048u * sizeof(float));
    float *l1_y    = (float *)xalloc128(512u * sizeof(float));
    float *Y_out   = (float *)xalloc128((size_t)MMAX * 512u * sizeof(float));
    int32_t *sw    = (int32_t *)xcalloc128(512u * sizeof(int32_t));
    uint32_t *l2   = (uint32_t *)xcalloc128(512u * sizeof(uint32_t));
    float *sc_dc   = (float *)xcalloc128(1024u * sizeof(float));
    float *sx_tok  = (float *)xcalloc128(64u * sizeof(float));
    float *dc_tok  = (float *)xcalloc128(64u * sizeof(float));
    float srow32[32] __attribute__((aligned(128)));
    float bp[2] = { 10.0f, h->unit_f32 };
    make_acts(X, MMAX, K, 0xC0FFEE11u ^ K);

    /* VTCM layout strictly inside 2 MiB:
     * act=256K @0, out=64K @256K, bias=8K @320K, wgt=1024K @512K (for K=4096 unpack 2 halves of 128 kt). */
    uint8_t *v_act  = vtcm + 0u;
    uint8_t *v_out  = vtcm + 256u * 1024u;
    uint32_t *v_bi  = (uint32_t *)(vtcm + 320u * 1024u);
    uint8_t *v_wgt  = vtcm + 512u * 1024u;
    (void)vtcm_b;

    /* Stage 1: Real 1-band HVX crouton unpack (for K=4096, 2x 128-kt halves = exact 256-kt work). */
    const uint32_t kt_chunk = (n_kt > 128u) ? 128u : n_kt;
    const uint32_t n_chunks = n_kt / kt_chunk;
    const uint32_t npk = kt_chunk | (kt_chunk << 16);
    unsigned long long c_unp = 0ULL;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t *src = (const uint32_t *)(const void *)tiles + (size_t)ch * kt_chunk * h->tile_words * 32u;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        if (h->code_id == FITQ2_CODE_FQ4)      q4_hvx_fitq_t4_unpack_crot_sym_v81(src, v_wgt, npk, sw, l2);
        else if (h->code_id == FITQ2_CODE_FQ5) q4_hvx_fitq2_fq5_unpack_crot_sym_v81(src, v_wgt, npk, sw, l2);
        else if (h->code_id == FITQ2_CODE_FQ6) q4_hvx_fitq2_fq6_unpack_crot_sym_v81(src, v_wgt, npk, sw, l2);
        c_unp += hexagon_sim_read_pcycles() - c0;
    }

    /* Stage 2: 1-band bias build (16 tiles) W8A16 vs W8A8. */
    unsigned long long c_bi16 = 0ULL, c_bi8 = 0ULL;
    {
        unsigned long long c0 = hexagon_sim_read_pcycles();
        for (uint32_t tr = 0u; tr < 16u; ++tr) {
            for (uint32_t l = 0u; l < 32u; ++l) srow32[l] = srow[l * 16u + tr];
            q4_hmx_build_fitq2_bias_w8a16_f32_v81(v_bi + tr * 64u, sw + tr * 32u, l2 + tr * 32u,
                                                  srow32, sc_dc + tr * 64u, bp);
        }
        c_bi16 = hexagon_sim_read_pcycles() - c0;

        unsigned long long c1 = hexagon_sim_read_pcycles();
        for (uint32_t tr = 0u; tr < 16u; ++tr) {
            for (uint32_t l = 0u; l < 32u; ++l) srow32[l] = srow[l * 16u + tr];
            q4_hmx_build_fitq2_bias_w8a8_f32_v81(v_bi + tr * 128u, sw + tr * 32u, l2 + tr * 32u,
                                                 srow32, sc_dc + tr * 64u, bp);
        }
        c_bi8 = hexagon_sim_read_pcycles() - c1;
    }

    printf("STAGE_BAND tag=%s N=%lu K=%lu bands=%lu unpack_1band=%llu bias_w8a16_1band=%llu bias_w8a8_1band=%llu\n",
           tag, (unsigned long)N, (unsigned long)K, (unsigned long)n_bands, c_unp, c_bi16, c_bi8);

    const uint32_t bks[5] = { 4u, 6u, 8u, 12u, 16u };
    for (int bi = 0; bi < 5; ++bi) {
        const uint32_t M = bks[bi];
        /* Stage 0: Act prep W8A16 (16 row-pairs) vs W8A8 (16 quads), EXACTLY matching q4_fitq_hmx_pipe_worker. */
        unsigned long long ca0 = hexagon_sim_read_pcycles();
        for (uint32_t rp = 0u; rp < 16u; ++rp) {
            uint16_t *u16 = (uint16_t *)(void *)l1_q;
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t t = rp * 2u + s;
                uint16_t *dst = u16 + (size_t)s * K;
                if (t < M) {
                    memcpy(l1_xrot, X + (size_t)t * K, (size_t)K * sizeof(float));
                    q4_fitq_rot_in_inplace(l1_xrot, K, h->rot_in, ins);
                    int32_t sa = 0; float l2a = 0.0f;
                    q4_hmx_quant_act_u16_full_v81(l1_xrot, K, dst, &sx_tok[t], &sa, &l2a);
                    dc_tok[t] = (0.5f / 256.0f) * (float)sa;
                } else {
                    for (uint32_t c = 0u; c < K; ++c) dst[c] = 0x8000u;
                    sx_tok[t] = 0.0f; dc_tok[t] = 0.0f;
                }
            }
            q4_hmx_pack_row_32xK_hf_pairs_v81(u16, v_act + (size_t)rp * 128u, K, 1u);
        }
        unsigned long long c_act16 = hexagon_sim_read_pcycles() - ca0;

        unsigned long long ca1 = hexagon_sim_read_pcycles();
        for (uint32_t q = 0u; q < 16u; ++q) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t t = q * 4u + s;
                uint8_t *dst = l1_q + (size_t)s * K;
                if (t < M) {
                    memcpy(l1_xrot, X + (size_t)t * K, (size_t)K * sizeof(float));
                    q4_fitq_rot_in_inplace(l1_xrot, K, h->rot_in, ins);
                    int32_t sa = 0; float l2a = 0.0f;
                    q4_hmx_quant_act_u8_full_v81(l1_xrot, K, dst, &sx_tok[t], &sa, &l2a);
                    dc_tok[t] = 0.5f * (float)sa;
                } else {
                    memset(dst, 0x80, K);
                    sx_tok[t] = 0.0f; dc_tok[t] = 0.0f;
                }
            }
            q4_hmx_pack_act_quad_u8_v81(l1_q, v_act + (size_t)q * 128u, K);
        }
        unsigned long long c_act8 = hexagon_sim_read_pcycles() - ca1;

        /* Stage 4: 1-band fused epilogue + deswizzle + rot_out + NT store, W8A16 vs W8A8. */
        unsigned long long ce0 = hexagon_sim_read_pcycles();
        const uint32_t tot_rp = (M + 1u) >> 1;
        for (uint32_t rp = 0u; rp < tot_rp; ++rp) {
            uint32_t t0 = rp * 2u;
            q4_hmx_epi_fitq_w8a16_rowpair_v81((const uint16_t *)(v_out + (size_t)rp * 128u), sc_dc,
                                              sx_tok + t0, dc_tok + t0, l1_swz);
            uint32_t nv = (t0 + 1u < M) ? 2u : 1u;
            for (uint32_t s = 0u; s < nv; ++s) {
                q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, l1_y);
                q4_fitq_rot_out_inplace(l1_y, 512u, h->rot_out, outs);
                q4_hvx_memcpy_128b_nt_dst_v81(Y_out + (size_t)(t0 + s) * 512u, l1_y, 16u);
            }
        }
        unsigned long long c_epi16 = hexagon_sim_read_pcycles() - ce0;

        unsigned long long ce1 = hexagon_sim_read_pcycles();
        const uint32_t tot_q = (M + 3u) >> 2;
        for (uint32_t q = 0u; q < tot_q; ++q) {
            uint32_t t0 = q * 4u;
            q4_hmx_epi_fitq_w8a8_quad_v81(v_out + (size_t)q * 128u, sc_dc,
                                          sx_tok + t0, dc_tok + t0, l1_swz);
            uint32_t rem = M - t0, nv = (rem >= 4u) ? 4u : rem;
            for (uint32_t s = 0u; s < nv; ++s) {
                q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, l1_y);
                q4_fitq_rot_out_inplace(l1_y, 512u, h->rot_out, outs);
                q4_hvx_memcpy_128b_nt_dst_v81(Y_out + (size_t)(t0 + s) * 512u, l1_y, 16u);
            }
        }
        unsigned long long c_epi8 = hexagon_sim_read_pcycles() - ce1;

        unsigned long long tot16 = c_act16 + (unsigned long long)n_bands * (c_unp + c_bi16 + c_epi16);
        unsigned long long tot8  = c_act8  + (unsigned long long)n_bands * (c_unp + c_bi8  + c_epi8);
        printf("STAGES tag=%s bk=%lu act16=%llu act8=%llu epi16_1b=%llu epi8_1b=%llu hvx_tot16=%llu hvx_tot8=%llu diff=%lld\n",
               tag, (unsigned long)M, c_act16, c_act8, c_epi16, c_epi8, tot16, tot8,
               (long long)tot8 - (long long)tot16);
    }

    free(dc_tok); free(sx_tok); free(sc_dc); free(l2); free(sw);
    free(Y_out); free(l1_y); free(l1_swz); free(l1_q); free(l1_xrot); free(X);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        printf("usage: %s <parity|pmu_pipe|pmu_hvx|pmu_stages> <blob.bin> <tag> [ref_y.bin | max_rows]\n", argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    const char *path = argv[2];
    const char *tag  = argv[3];
    const char *variant = (Q4_FITQ_HMX_W8A8_MIN_BK <= 4u) ? "W8A8" : "W8A16";

    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    __asm__ volatile("r0 = ssr\n\t" "r0 = setbit(r0, #26)\n\t" "ssr = r0\n\t" "isync\n\t" : : : "r0");

    uint8_t *vtcm = NULL;
    const uint32_t vtcm_b = map_physical_vtcm(&vtcm);

    uint32_t bsz = 0u;
    uint8_t *blob = load_blob(path, &bsz);
    q4_fitq2_mat_hdr_t h;
    memcpy(&h, blob, sizeof(h));
    if (h.magic != Q4_FITQ2_MAT_MAGIC) { printf("[FATAL] bad FTQ2 magic\n"); return 2; }

    printf("META mode=%s tag=%s variant=%s min_bk=%lu vtcm_kb=%lu code=%lu N=%lu K=%lu rot_in=%lu rot_out=%lu flags=0x%lx a8=%lu\n",
           mode, tag, variant, (unsigned long)Q4_FITQ_HMX_W8A8_MIN_BK, (unsigned long)(vtcm_b >> 10),
           (unsigned long)h.code_id, (unsigned long)h.n_rows, (unsigned long)h.n_cols,
           (unsigned long)h.rot_in, (unsigned long)h.rot_out, (unsigned long)h.flags, (unsigned long)h.a8_block_size);

    if (strcmp(mode, "pmu_stages") == 0) {
        run_pmu_stages(blob, &h, tag, vtcm, vtcm_b);
        free(blob);
        printf("K8W8A8 SIM SUMMARY: mode=%s tag=%s variant=%s fails=0\n", mode, tag, variant);
        return 0;
    }

    const int is_parity   = (strcmp(mode, "parity") == 0);
    const int is_pmu_pipe = (strcmp(mode, "pmu_pipe") == 0);
    const int is_pmu_hvx  = (strcmp(mode, "pmu_hvx") == 0);
    if (!is_parity && !is_pmu_pipe && !is_pmu_hvx) {
        printf("[FATAL] unknown mode %s\n", mode);
        return 2;
    }

    const uint32_t K = h.n_cols;
    uint32_t N_run = h.n_rows;
    uint32_t only_bk = 0u;
    const char *ref_path = NULL;
    if (is_parity && argc >= 5) ref_path = argv[4];
    else if (!is_parity && argc >= 5) {
        uint32_t v = (uint32_t)atoi(argv[4]);
        if (v >= 4u && v <= 16u) only_bk = v;
        else if (v >= 512u && v <= h.n_rows && (v & 511u) == 0u) N_run = v;
    }
    if (!is_parity && argc >= 6) {
        uint32_t v = (uint32_t)atoi(argv[5]);
        if (v >= 4u && v <= 16u) only_bk = v;
    }

    struct q4_dsp_session sess;
    memset(&sess, 0, sizeof(sess));
    sess.n_workers          = 1u;
    sess.hmx_avail          = 1;
    sess.dma.udma_enabled   = 0; /* memcpy-stub uDMA would bill async DMA as CPU cycles */
    sess.vtcm.raw_ptr       = vtcm;
    sess.vtcm.raw_size      = vtcm_b;
    sess.vtcm.base          = vtcm;
    sess.vtcm.usable_size   = vtcm_b;
    sess.vtcm.overlay_base  = vtcm;
    sess.vtcm.overlay_bytes = vtcm_b;

    q4_tensor_desc_t td;
    q4_tensor_view_t tv;
    init_tv(&tv, &td, blob, bsz, &h);
    q4_rm_header_t rh;
    q4_state_desc_t st;
    q4_engine_ctx_t ctx;
    init_ctx(&ctx, &sess, &rh, &st, h.n_rows);

    const uint32_t MMAX = 16u;
    float *X     = (float *)xalloc128((size_t)MMAX * K * sizeof(float));
    float *Y_out = (float *)xalloc128((size_t)MMAX * N_run * sizeof(float));
    float *Y_hvx = is_parity ? (float *)xalloc128((size_t)MMAX * N_run * sizeof(float)) : NULL;
    float *Y_ref = is_parity ? (float *)xalloc128((size_t)MMAX * h.n_rows * sizeof(float)) : NULL;
    make_acts(X, MMAX, K, 0xC0FFEE11u ^ K);

    if (is_parity) {
        if (ref_path) {
            FILE *fr = fopen(ref_path, "rb");
            if (!fr) { printf("[FATAL] cannot open ref %s\n", ref_path); return 2; }
            if (fread(Y_ref, sizeof(float), (size_t)MMAX * h.n_rows, fr) != (size_t)MMAX * h.n_rows) {
                printf("[FATAL] short read ref %s\n", ref_path); return 2;
            }
            fclose(fr);
        } else {
            ref_ftq2_fp64(blob, X, MMAX, N_run, Y_ref, h.n_rows);
        }
    }

    g_skip_hmx_cb = is_pmu_pipe ? 1 : 0;

    const uint32_t bks[5] = { 4u, 6u, 8u, 12u, 16u };
    for (int bi = 0; bi < 5; ++bi) {
        const uint32_t M = bks[bi];
        if (only_bk != 0u && M != only_bk) continue;
        if (is_pmu_hvx) {
            unsigned long long t0 = hexagon_sim_read_pcycles();
            q4_linear_f32(&ctx, &tv, X, M, 0u, N_run, 0u, Y_out, N_run);
            unsigned long long cyc_hvx = hexagon_sim_read_pcycles() - t0;
            printf("PMU_HVX tag=%s bk=%lu rows=%lu/%lu hvx_pcyc=%llu\n",
                   tag, (unsigned long)M, (unsigned long)N_run, (unsigned long)h.n_rows, cyc_hvx);
            continue;
        }
#ifdef Q4_FITQ_HMX_STAGE_PROF
        memset(q4_fitq_hmx_stage_pcyc, 0, sizeof(q4_fitq_hmx_stage_pcyc));
#endif
        const uint32_t sub0 = g_hmx_submits;
        unsigned long long t0 = hexagon_sim_read_pcycles();
        q4_linear_f32(&ctx, &tv, X, M, 0u, N_run, Q4_STEP_FLAG_USE_HMX, Y_out, N_run);
        unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - t0;
        const uint32_t n_sub = g_hmx_submits - sub0;
        unsigned long long s5[5] = { 0, 0, 0, 0, 0 };
#ifdef Q4_FITQ_HMX_STAGE_PROF
        for (int i = 0; i < 5; ++i) s5[i] = (unsigned long long)q4_fitq_hmx_stage_pcyc[i];
#endif
        if (n_sub == 0u) g_fail++;

        if (is_parity) {
            unsigned long long t1 = hexagon_sim_read_pcycles();
            q4_linear_f32(&ctx, &tv, X, M, 0u, N_run, 0u, Y_hvx, N_run);
            unsigned long long cyc_hvx = hexagon_sim_read_pcycles() - t1;
            double ma_h = 0, rl_h = 0, cs_h = 0, ma_v = 0, rl_v = 0, cs_v = 0;
            calc_err(Y_out, Y_ref, M * N_run, &ma_h, &rl_h, &cs_h);
            calc_err(Y_hvx, Y_ref, M * N_run, &ma_v, &rl_v, &cs_v);
            printf("PARITY tag=%s variant=%s bk=%lu submits=%lu func_hmx=%llu act=%llu unp=%llu bias=%llu hmx=%llu epi=%llu "
                   "func_hvx=%llu cos_hmx=%.7f max_hmx=%.4e rel_hmx=%.3e cos_hvx=%.7f max_hvx=%.4e rel_hvx=%.3e\n",
                   tag, variant, (unsigned long)M, (unsigned long)n_sub, cyc_hmx,
                   s5[0], s5[1], s5[2], s5[3], s5[4], cyc_hvx, cs_h, ma_h, rl_h, cs_v, ma_v, rl_v);
        } else {
            printf("PMU_PIPE tag=%s variant=%s bk=%lu rows=%lu/%lu submits=%lu pipe_hvx_pcyc=%llu act=%llu unp=%llu bias=%llu hmx_stub=%llu epi=%llu\n",
                   tag, variant, (unsigned long)M, (unsigned long)N_run, (unsigned long)h.n_rows,
                   (unsigned long)n_sub, cyc_hmx, s5[0], s5[1], s5[2], s5[3], s5[4]);
        }
    }

    /* Shared-X act_cache reuse check at batch_k=8 (parity & pmu_pipe modes):
     * Calling pair_shared_x(W, W) and multi_shared_x({W, W, W}) on the first 512 rows must execute
     * Stage 0 (act prep) ONCE instead of 2x / 3x and match solo output 0-ULP! */
    if ((is_parity || (is_pmu_pipe && (only_bk == 0u || only_bk == 8u))) && N_run >= 512u) {
        const uint32_t M = 8u;
        float *yp0 = (float *)xalloc128((size_t)M * 512u * sizeof(float));
        float *yp1 = (float *)xalloc128((size_t)M * 512u * sizeof(float));
        float *yp2 = (float *)xalloc128((size_t)M * 512u * sizeof(float));
        float *ys  = (float *)xalloc128((size_t)M * 512u * sizeof(float));

#ifdef Q4_FITQ_HMX_STAGE_PROF
        memset(q4_fitq_hmx_stage_pcyc, 0, sizeof(q4_fitq_hmx_stage_pcyc));
#endif
        q4_linear_f32(&ctx, &tv, X, M, 0u, 512u, Q4_STEP_FLAG_USE_HMX, ys, 512u);
        unsigned long long act_solo = 0ULL;
#ifdef Q4_FITQ_HMX_STAGE_PROF
        act_solo = (unsigned long long)q4_fitq_hmx_stage_pcyc[0];
        memset(q4_fitq_hmx_stage_pcyc, 0, sizeof(q4_fitq_hmx_stage_pcyc));
#endif
        q4_linear_pair_shared_x(&ctx, &tv, 512u, yp0, 512u, &tv, 512u, yp1, 512u, X, M, Q4_STEP_FLAG_USE_HMX);
        unsigned long long act_pair = 0ULL;
#ifdef Q4_FITQ_HMX_STAGE_PROF
        act_pair = (unsigned long long)q4_fitq_hmx_stage_pcyc[0];
        memset(q4_fitq_hmx_stage_pcyc, 0, sizeof(q4_fitq_hmx_stage_pcyc));
#endif
        const q4_tensor_view_t *wa[3] = { &tv, &tv, &tv };
        const uint32_t ra[3] = { 512u, 512u, 512u };
        float *ya[3] = { yp0, yp1, yp2 };
        q4_linear_multi_shared_x(&ctx, 3u, wa, ra, ya, ra, X, M, Q4_STEP_FLAG_USE_HMX);
        unsigned long long act_multi = 0ULL;
#ifdef Q4_FITQ_HMX_STAGE_PROF
        act_multi = (unsigned long long)q4_fitq_hmx_stage_pcyc[0];
#endif
        double ma0 = 0, ma1 = 0, ma2 = 0, rl = 0, cs = 0;
        if (is_parity) {
            calc_err(yp0, ys, M * 512u, &ma0, &rl, &cs);
            calc_err(yp1, ys, M * 512u, &ma1, &rl, &cs);
            calc_err(yp2, ys, M * 512u, &ma2, &rl, &cs);
            if (ma0 != 0.0 || ma1 != 0.0 || ma2 != 0.0) g_fail++;
        }
        printf("SHAREDX mode=%s tag=%s variant=%s bk=8 act_solo=%llu act_pair=%llu act_multi3=%llu max_abs=(%.2e,%.2e,%.2e)\n",
               mode, tag, variant, act_solo, act_pair, act_multi, ma0, ma1, ma2);
        if (is_parity) {
            /* Odd batch_k=5 check exercises half-padded row-pair (W8A16) & partial quad (W8A8). */
            float *y5 = (float *)xalloc128(5u * 512u * sizeof(float));
            q4_linear_f32(&ctx, &tv, X, 5u, 0u, 512u, Q4_STEP_FLAG_USE_HMX, y5, 512u);
            double ma5 = 0.0, rl5 = 0.0, cs5 = 0.0;
            for (uint32_t t = 0u; t < 5u; ++t) {
                double m = 0.0, r = 0.0, c = 0.0;
                calc_err(y5 + (size_t)t * 512u, Y_ref + (size_t)t * h.n_rows, 512u, &m, &r, &c);
                if (m > ma5) ma5 = m;
                if (t == 0u || c < cs5) cs5 = c;
                if (r > rl5) rl5 = r;
            }
            if (cs5 < 0.9995) g_fail++;
            printf("ODD_BK5 tag=%s variant=%s min_cos=%.7f max_abs=%.4e max_rel=%.3e\n",
                   tag, variant, cs5, ma5, rl5);
            free(y5);
        }
        free(ys); free(yp2); free(yp1); free(yp0);
    }

    free(Y_ref); free(Y_hvx); free(Y_out); free(X);
    free(ctx.buf_fwht_rot); free(ctx.buf_qkvz); free(ctx.worker_dq); free(ctx.buf_out);
    free(blob);
    printf("K8W8A8 SIM SUMMARY: mode=%s tag=%s variant=%s fails=%d\n", mode, tag, variant, g_fail);
    return g_fail ? 1 : 0;
}
#endif
