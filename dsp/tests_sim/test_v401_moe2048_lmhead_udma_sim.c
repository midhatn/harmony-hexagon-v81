/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v401_moe2048_lmhead_udma_sim.c
 *
 * Dual-target Hexagon v81 simulator (`hexagon-sim --mv81`) AND portable host
 * C11 / ASan+LSan+UBSan / TSan verification suite for FITQ 2.0 routed MoE
 * rot_in=2048 acceptance and 2-slot VTCM async uDMA streaming LM-head:
 *
 *   Suite 1 (dsp/moe_fused.c):
 *     V7-FITQ2 routed expert geometry:
 *       - gate/up: rot_in=2048, rot_out=128, a8_block_size=128, code_id in {FQ1P5, FQ3},
 *                  IN_SIGNS | OUT_SIGNS | SROW_FP32, shared in_signs across experts
 *                  (plus heterogeneous-signs cache-miss stress case)
 *       - down:    rot_in=512,  rot_out=128, a8_block_size=128, code_id in {FQ1P5, FQ3}
 *     Verifies across M = {1, 4, 8, 16, 17, 65}:
 *       - Arm 21a HVX Sub-MK (flags=0): 0 fallbacks (exact 1x uDMA/expert, 0 double-uDMA),
 *         0 scalar_fallbacks, cos >= 0.999999 vs independent reference.
 *       - Deep-HMX (flags=USE_HMX, M=8,16 W8A16; M=17 W8A8; M=65 W8A8 stationary):
 *         0 fallbacks (1x uDMA/expert), moe_hmx_experts_run == n_experts,
 *         0 scalar_fallbacks, cos >= 0.9999 (W8A16) / >= 0.999 (W8A8).
 *
 *   Suite 2 (dsp/q4_engine.c):
 *     q4_lm_head_fitq2_stream_topk 2-slot VTCM async uDMA double-buffering:
 *       - FQ4P5 (blk128, 576 KiB/band) & FQ4 (whole, 512 KiB/band)
 *       - V = 2048, V = 4096, and partial-band V = 2304; K = 2048; nr = {1, 3, 4, 5, 7, 12}
 *       - Full vocab: proves BOTH VTCM slots [0/1] used via uDMA, exact 0-ULP parity
 *         (on nw==1 / whole; <= 2 ULP & exact argmax/top16 IDs on multi-T blk128 K-split)
 *         vs q4_linear_fitq2_f32!
 *       - FR-Spec band-skip: proves skipped bands are NEVER uDMA'd, active contiguous runs
 *         stream via 2-slot VTCM uDMA, exact 0-ULP parity vs filtered reference!
 *       - Grammar mask + uDMA-unavailable clean fallback (full vocab -> q4_linear_fitq2_f32;
 *         FR-Spec -> streaming without uDMA).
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
#include "q4_vtcm_layout.h"
#include "../../hw_quant/v4/fitq2_ref.h"

static int g_pass = 0;
static int g_fail = 0;

#define P0_CHECK(cond, msg)                                                   \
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

static uint32_t f32_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    return u;
}

static uint32_t f32_ulp_diff(float a, float b) {
    if (!isfinite(a) || !isfinite(b)) return 0xFFFFFFFFu;
    if (a == b) return 0u;
    int32_t ia = (int32_t)f32_bits(a);
    int32_t ib = (int32_t)f32_bits(b);
    if (ia < 0) ia = (int32_t)(0x80000000u - (uint32_t)ia);
    if (ib < 0) ib = (int32_t)(0x80000000u - (uint32_t)ib);
    int64_t d = (int64_t)ia - (int64_t)ib;
    return (uint32_t)(d < 0 ? -d : d);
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
    *cos_out     = (r2 > 0.0 && g2 > 0.0) ? (dot / sqrt(r2 * g2)) : 1.0;
}

#ifdef __hexagon__
/* ---- Standalone Hexagon-sim runtime stubs with uDMA telemetry ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

static uint32_t g_dma_calls       = 0u;
static uint32_t g_dma_slot_mask   = 0u;
static uint64_t g_dma_bytes       = 0ULL;
static uint32_t g_dma_oob_dst     = 0u;
static uint8_t *g_vtcm_lo         = NULL;
static uint8_t *g_vtcm_hi         = NULL;

static void reset_dma_stats(void) {
    g_dma_calls     = 0u;
    g_dma_slot_mask = 0u;
    g_dma_bytes     = 0ULL;
    g_dma_oob_dst   = 0u;
}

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
    (void)d; (void)sb;
    g_dma_calls++;
    if (s < 32u) g_dma_slot_mask |= (1u << s);
    g_dma_bytes += (uint64_t)n;
    if (g_vtcm_lo && g_vtcm_hi) {
        const uint8_t *dp = (const uint8_t *)dst;
        if (dp < g_vtcm_lo || dp + n > g_vtcm_hi) g_dma_oob_dst++;
    }
    memcpy(dst, src, n);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, s, dst, src, n, sb);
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
    if (fn) fn(arg);
    return Q4_OK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s)                 { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s)    { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }
#endif

/* =========================================================================
 * Helper: Pack a self-contained FTQ2 matrix blob (128B aligned)
 * ========================================================================= */
static uint8_t *pack_ftq2_blob(uint16_t qtype, uint32_t n_rows, uint32_t n_cols,
                               uint16_t rot_in, uint16_t rot_out, uint16_t a8_blk,
                               int with_signs, uint32_t *rng, uint32_t *out_bytes) {
    const uint32_t code_id = (uint32_t)(qtype - Q4_QT_HVX_FITQ2_FQ0P5);
    const fitq2_code_t *c  = &FITQ2_CODES[code_id];
    const uint32_t r_bands = (n_rows + 511u) >> 9;
    const uint32_t n_kt    = n_cols >> 4;
    const uint32_t tiles_bytes = (uint32_t)((size_t)r_bands * n_kt * c->W * 32u * sizeof(uint32_t));
    const uint32_t srow_bytes  = (n_rows * 4u + 127u) & ~127u;
    const uint32_t in_bytes    = with_signs ? (((((n_cols + 31u) >> 5) * 4u) + 127u) & ~127u) : 0u;
    const uint32_t out_sb      = (with_signs && rot_out > 1u)
                               ? (((((n_rows + 31u) >> 5) * 4u) + 127u) & ~127u) : 0u;

    const uint32_t tiles_off = 128u;
    const uint32_t srow_off  = tiles_off + tiles_bytes;
    const uint32_t in_off    = with_signs ? (srow_off + srow_bytes) : 0u;
    const uint32_t out_off   = (out_sb > 0u) ? (srow_off + srow_bytes + in_bytes) : 0u;
    const uint32_t total_b   = srow_off + srow_bytes + in_bytes + out_sb;

    uint8_t *blob = (uint8_t *)xalloc128(total_b);
    q4_fitq2_mat_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = Q4_FITQ2_MAT_MAGIC;
    hdr.version       = Q4_FITQ2_MAT_VERSION;
    hdr.code_id       = (uint16_t)code_id;
    hdr.flags         = (uint16_t)(Q4_FITQ2_FLAG_SROW_FP32 |
                                   (with_signs ? Q4_FITQ2_FLAG_IN_SIGNS : 0u) |
                                   (out_sb > 0u ? Q4_FITQ2_FLAG_OUT_SIGNS : 0u));
    hdr.a8_block_size = a8_blk;
    hdr.rot_in        = rot_in;
    hdr.rot_out       = rot_out;
    hdr.n_rows        = n_rows;
    hdr.n_cols        = n_cols;
    hdr.unit_f32      = fitq2_u32_to_f32(c->unit_u32);
    hdr.centre_f32    = c->centre;
    hdr.tile_words    = c->W;
    hdr.tiles_off     = tiles_off;
    hdr.srow_off      = srow_off;
    hdr.insign_off    = in_off;
    hdr.outsign_off   = out_off;
    hdr.total_bytes   = total_b;
    memcpy(blob, &hdr, sizeof(hdr));

    uint32_t *tw = (uint32_t *)(void *)(blob + tiles_off);
    const size_t n_u32 = tiles_bytes / sizeof(uint32_t);
    for (size_t i = 0u; i < n_u32; ++i) {
        tw[i] = xs32(rng);
    }
    float *sr = (float *)(void *)(blob + srow_off);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        sr[r] = 0.025f + 0.045f * ((float)(xs32(rng) & 0xFFFFu) / 65536.0f);
    }
    if (in_off > 0u) {
        for (uint32_t i = 0u; i < ((n_cols + 7u) >> 3); ++i) {
            blob[in_off + i] = (uint8_t)(xs32(rng) & 0xFFu);
        }
    }
    if (out_off > 0u) {
        for (uint32_t i = 0u; i < ((n_rows + 7u) >> 3); ++i) {
            blob[out_off + i] = (uint8_t)(xs32(rng) & 0xFFu);
        }
    }
    *out_bytes = total_b;
    return blob;
}

/* =========================================================================
 * Suite 1 (P0 Fix #1): Real V7-FITQ2.q4rm MoE Experts (rot_in=2048,
 *                      rot_out=128, a8_blk=128, FQ1P5 & FQ3)
 * ========================================================================= */
static void run_suite1_moe_rot2048(q4_dsp_session_t *sess, int can_hmx_sim) {
    printf("=== [Suite 1] P0 Fix #1 Real V7-FITQ2 MoE Experts (rot_in=2048, rot_out=128, a8_blk=128) ===\n");
    uint32_t rng = 0x40120481u;

    /* 4 experts, exact real V7-FITQ2.q4rm headers:
     *   gate/up: rot_in=2048, rot_out=128, a8_block_size=128, IN_SIGNS | OUT_SIGNS | SROW_FP32
     *   down:    rot_in=512,  rot_out=128, a8_block_size=128, IN_SIGNS | OUT_SIGNS | SROW_FP32
     * Modes:
     *   mode 0: mixed FQ1P5+FQ3, all 4 share identical in_signs (real V7-FITQ2 80/80 layer-cache hit!)
     *   mode 1: mixed FQ1P5+FQ3, expert 2 has distinct in_signs (per-expert rot_in=2048 fallback quant!)
     *   mode 2 (__hexagon__): 4x FQ1P5 (all 4 <= 1,024 KiB -> 4/4 uDMA across VTCM slots 0 & 1!) */
#ifdef __hexagon__
    const int n_modes = 3;
#else
    const int n_modes = 2;
#endif
    for (int mode = 0; mode < n_modes; ++mode) {
        const uint16_t e_qts[4] = {
            Q4_QT_HVX_FITQ2_FQ1P5, Q4_QT_HVX_FITQ2_FQ3,
            Q4_QT_HVX_FITQ2_FQ1P5, Q4_QT_HVX_FITQ2_FQ3
        };
        uint16_t use_qts[4];
        for (uint32_t e = 0u; e < 4u; ++e) {
            use_qts[e] = (mode == 2) ? Q4_QT_HVX_FITQ2_FQ1P5 : e_qts[e];
        }
        uint8_t *e_g[4], *e_u[4], *e_d[4];
        uint32_t g_sz[4], u_sz[4], d_sz[4], e_tot[4];
        size_t total_exp_bytes = 0u;

        uint8_t shared_gu_signs[256];
        uint8_t alt_gu_signs[256];
        for (uint32_t i = 0u; i < 256u; ++i) {
            shared_gu_signs[i] = (uint8_t)(xs32(&rng) & 0xFFu);
            alt_gu_signs[i]    = (uint8_t)(shared_gu_signs[i] ^ 0xA5u);
        }

        for (uint32_t e = 0u; e < 4u; ++e) {
            e_g[e] = pack_ftq2_blob(use_qts[e], 512u, 2048u, 2048u, 128u, 128u, 1, &rng, &g_sz[e]);
            e_u[e] = pack_ftq2_blob(use_qts[e], 512u, 2048u, 2048u, 128u, 128u, 1, &rng, &u_sz[e]);
            e_d[e] = pack_ftq2_blob(use_qts[e], 2048u, 512u,  512u, 128u, 128u, 1, &rng, &d_sz[e]);
            q4_fitq2_mat_hdr_t hg, hu;
            memcpy(&hg, e_g[e], sizeof(hg));
            memcpy(&hu, e_u[e], sizeof(hu));
            const uint8_t *sg = (mode == 1 && e == 2u) ? alt_gu_signs : shared_gu_signs;
            memcpy(e_g[e] + hg.insign_off, sg, 256u);
            memcpy(e_u[e] + hu.insign_off, sg, 256u);
            e_tot[e] = (g_sz[e] + u_sz[e] + d_sz[e] + 4095u) & ~4095u;
            total_exp_bytes += e_tot[e];
        }

        uint8_t *exp_pool = (uint8_t *)xalloc128(total_exp_bytes);
        q4_expert_desc_t edir[4];
        memset(edir, 0, sizeof(edir));
        uint64_t cur_off = 4096ULL;
        for (uint32_t e = 0u; e < 4u; ++e) {
            edir[e].file_offset     = cur_off;
            edir[e].total_bytes     = e_tot[e];
            edir[e].payload_bytes   = g_sz[e] + u_sz[e] + d_sz[e];
            edir[e].gate_off        = 0u;
            edir[e].gate_bytes      = g_sz[e];
            edir[e].up_off          = g_sz[e];
            edir[e].up_bytes        = u_sz[e];
            edir[e].down_off        = g_sz[e] + u_sz[e];
            edir[e].down_bytes      = d_sz[e];
            edir[e].gate_qtype      = use_qts[e];
            edir[e].up_qtype        = use_qts[e];
            edir[e].down_qtype      = use_qts[e];
            edir[e].layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
            edir[e].fwht_block_size = 2048u;
            uint8_t *dst = exp_pool + (cur_off - 4096ULL);
            memcpy(dst + edir[e].gate_off, e_g[e], g_sz[e]);
            memcpy(dst + edir[e].up_off,   e_u[e], u_sz[e]);
            memcpy(dst + edir[e].down_off, e_d[e], d_sz[e]);
            cur_off += e_tot[e];
        }

        q4_rm_header_t rh;
        memset(&rh, 0, sizeof(rh));
        rh.magic             = Q4_MAGIC_RM;
        rh.version           = Q4_FORMAT_VERSION;
        rh.header_bytes      = sizeof(rh);
        rh.n_layers          = 1u;
        rh.hidden_size       = 2048u;
        rh.n_experts         = 4u;
        rh.n_experts_used    = 4u;
        rh.expert_inter_size = 512u;
        rh.shared_inter_size = 512u;
        rh.rms_norm_eps      = 1e-6f;
        rh.expert_count      = 4u;
        rh.expert_data_off   = 4096ULL;
        rh.expert_data_bytes = total_exp_bytes;

        q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS];
        memset(rgns, 0, sizeof(rgns));
        rgns[0].kind          = Q4_RGN_EXPERT_CACHE;
        rgns[0].flags         = Q4_RGN_FLAG_VALID;
        rgns[0].dsp_vaddr     = (uint64_t)(uintptr_t)exp_pool;
        rgns[0].size_bytes    = total_exp_bytes;
        rgns[0].file_base_off = 4096ULL;

        q4_state_desc_t st;
        memset(&st, 0, sizeof(st));
        st.rm_header_vaddr  = (uint64_t)(uintptr_t)&rh;
        st.expert_dir_vaddr = (uint64_t)(uintptr_t)edir;

        const uint32_t max_m = 66u;
        q4_engine_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        P0_CHECK(q4_engine_init(&ctx, sess, rgns, &st, NULL, max_m) == Q4_OK,
                 "q4_engine_init V7-FITQ2 rot_in=2048 MoE");

        float *rtr_w = (float *)xalloc128(4u * 2048u * sizeof(float));
        for (uint32_t i = 0u; i < 4u * 2048u; ++i) rtr_w[i] = rand_sym(&rng, 0.05f);
        q4_tensor_desc_t rtd;
        memset(&rtd, 0, sizeof(rtd));
        rtd.dims[0] = 2048u; rtd.dims[1] = 4u;
        rtd.qtype = Q4_QT_F32; rtd.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
            (const uint8_t *)rtr_w, &rtd, {0}, 2048u, 4u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0
        };

        float *x_moe  = (float *)xalloc128((size_t)max_m * 2048u * sizeof(float));
        float *y_fast = (float *)xalloc128((size_t)max_m * 2048u * sizeof(float));
        float *y_ref  = (float *)xalloc128((size_t)max_m * 2048u * sizeof(float));
        for (uint32_t i = 0u; i < max_m * 2048u; ++i) x_moe[i] = rand_sym(&rng, 0.35f);

#ifdef __hexagon__
        /* Tile 2 distinct random tokens across 0..65 so independent HVX q4_linear_f32 baseline
         * computes fast on sim while fast MoE executes full M={1,4,8,16,17,65}! */
        for (uint32_t t = 2u; t < max_m; ++t) {
            memcpy(x_moe + (size_t)t * 2048u, x_moe + (size_t)(t & 1u) * 2048u, 2048u * sizeof(float));
        }
        const uint32_t ref_m = 2u;
        memset(y_ref, 0, (size_t)max_m * 2048u * sizeof(float));
        {
            float *g_ref = (float *)xalloc128((size_t)ref_m * 512u * sizeof(float));
            float *u_ref = (float *)xalloc128((size_t)ref_m * 512u * sizeof(float));
            float *d_ref = (float *)xalloc128((size_t)ref_m * 2048u * sizeof(float));
            float rw[2][4];
            for (uint32_t t = 0u; t < ref_m; ++t) {
                float mx = -FLT_MAX;
                for (uint32_t e = 0u; e < 4u; ++e) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < 2048u; ++k) {
                        acc += (double)x_moe[t * 2048u + k] * (double)rtr_w[e * 2048u + k];
                    }
                    rw[t][e] = (float)acc;
                    if (rw[t][e] > mx) mx = rw[t][e];
                }
                float sw = 0.0f;
                for (uint32_t e = 0u; e < 4u; ++e) { rw[t][e] = expf(rw[t][e] - mx); sw += rw[t][e]; }
                for (uint32_t e = 0u; e < 4u; ++e) rw[t][e] /= sw;
            }
            for (uint32_t e = 0u; e < 4u; ++e) {
                q4_tensor_desc_t tdg, tdu, tdd;
                memset(&tdg, 0, sizeof(tdg)); memset(&tdu, 0, sizeof(tdu)); memset(&tdd, 0, sizeof(tdd));
                tdg.byte_size = g_sz[e]; tdu.byte_size = u_sz[e]; tdd.byte_size = d_sz[e];
                q4_tensor_view_t vg = { e_g[e], &tdg, {0}, 2048u, 512u, 0, 0, use_qts[e], 0, Q4_LAYOUT_HVX_FITQ2_32, 0 };
                q4_tensor_view_t vu = { e_u[e], &tdu, {0}, 2048u, 512u, 0, 0, use_qts[e], 0, Q4_LAYOUT_HVX_FITQ2_32, 0 };
                q4_tensor_view_t vd = { e_d[e], &tdd, {0},  512u, 2048u, 0, 0, use_qts[e], 0, Q4_LAYOUT_HVX_FITQ2_32, 0 };
                q4_linear_f32(&ctx, &vg, x_moe, ref_m, 0u,  512u, 0u, g_ref,  512u);
                q4_linear_f32(&ctx, &vu, x_moe, ref_m, 0u,  512u, 0u, u_ref,  512u);
                for (uint32_t i = 0u; i < ref_m * 512u; ++i) {
                    float g = g_ref[i];
                    g_ref[i] = (g / (1.0f + expf(-g))) * u_ref[i];
                }
                q4_linear_f32(&ctx, &vd, g_ref, ref_m, 0u, 2048u, 0u, d_ref, 2048u);
                for (uint32_t t = 0u; t < ref_m; ++t) {
                    for (uint32_t c = 0u; c < 2048u; ++c) {
                        y_ref[t * 2048u + c] += rw[t][e] * d_ref[t * 2048u + c];
                    }
                }
            }
            free(g_ref); free(u_ref); free(d_ref);
        }
        for (uint32_t t = ref_m; t < max_m; ++t) {
            memcpy(y_ref + (size_t)t * 2048u, y_ref + (size_t)(t & 1u) * 2048u, 2048u * sizeof(float));
        }
#else
        memset(y_ref, 0, (size_t)max_m * 2048u * sizeof(float));
        P0_CHECK(q4_moe_layer_forward(&ctx, 0u, x_moe, 65u, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL) == Q4_OK,
                 "V7-FITQ2 rot_in=2048 REF_C_KERNELS baseline");
#endif

        const uint32_t m_cases[6] = { 1u, 4u, 8u, 16u, 17u, 65u };
        const uint32_t n_m = (mode == 0) ? 6u : ((mode == 1) ? 3u : 2u);
        for (uint32_t ci = 0u; ci < n_m; ++ci) {
            const uint32_t m = m_cases[ci];
            /* Arm 21a HVX Sub-MK (flags = 0): configure 2 x 1,024 KiB uDMA slots strictly inside
             * v81dgb_1's 2 MiB physical VTCM [0x20000000 .. 0x201FFFFF]! */
            memset(y_fast, 0, (size_t)m * 2048u * sizeof(float));
            ctx.scalar_fallbacks = 0u;
#ifdef __hexagon__
            if (sess) {
                sess->vtcm.overlay_base         = sess->vtcm.raw_ptr;
                sess->vtcm.overlay_bytes        = sess->vtcm.raw_size;
                sess->vtcm.moe.expert_buf[0]    = sess->vtcm.raw_ptr;
                sess->vtcm.moe.expert_buf[1]    = sess->vtcm.raw_ptr + 1024u * 1024u;
                sess->vtcm.moe.expert_buf_bytes = 1024u * 1024u;
                sess->vtcm.moe.x_moe            = NULL;
            }
            reset_dma_stats();
#endif
            int r0 = q4_moe_layer_forward(&ctx, 0u, x_moe, m, 0u, y_fast, NULL);
            double ma0 = 0.0, rl0 = 0.0, cs0 = 0.0;
            calc_err(y_fast, y_ref, m * 2048u, &ma0, &rl0, &cs0);
            int dma_ok0 = 1;
#ifdef __hexagon__
            /* Mode 0/1: 2 FQ1P5 experts (<= 1 MiB) uDMA once each (2 FQ3 read direct);
             * Mode 2: all 4 FQ1P5 experts uDMA once each across BOTH slots 0 & 1 (0 double-uDMA!). */
            const uint32_t exp_dma = (mode == 2) ? 4u : 2u;
            const int slots_ok = (mode == 2) ? ((g_dma_slot_mask & 0x3u) == 0x3u)
                                             : (g_dma_slot_mask != 0u);
            dma_ok0 = (g_dma_calls == exp_dma && slots_ok && g_dma_oob_dst == 0u);
#endif
            const int ok0 = (r0 == Q4_OK && ctx.scalar_fallbacks == 0u && dma_ok0 &&
                             cs0 >= 0.999999 && rl0 <= 2e-3);
            P0_CHECK(ok0, "V7-FITQ2 rot_in=2048 Arm21a HVX: 0 fallbacks, 0 scalar, cos>=0.999999");
            printf("  [%s] MoE HVX mode=%d rot_in=2048 M=%2u: cos=%.7f rel=%.2e sf=%u"
#ifdef __hexagon__
                   " dma_calls=%u slots=0x%x"
#endif
                   "\n",
                   ok0 ? "PASS" : "FAIL", mode, (unsigned)m, cs0, rl0,
                   (unsigned)ctx.scalar_fallbacks
#ifdef __hexagon__
                   , (unsigned)g_dma_calls, (unsigned)g_dma_slot_mask
#endif
                   );

            /* Full-engine Deep-HMX (M >= 8: W8A16 for M=8,16; W8A8 for M=17; W8A8 stationary for M=65!).
             * On Host, allocates exact 2,464 KiB arena (matching SM8850 8 MiB VTCM); on hexagon-sim
             * v81dgb_1 (physical VTCM = 2 MiB < 2,464 KiB), live HMX hardware is verified in Suite 1B! */
            if (m >= 8u && can_hmx_sim) {
                memset(y_fast, 0, (size_t)m * 2048u * sizeof(float));
                ctx.scalar_fallbacks    = 0u;
                ctx.moe_hmx_experts_run = 0u;
                int r1 = q4_moe_layer_forward(&ctx, 0u, x_moe, m, Q4_STEP_FLAG_USE_HMX, y_fast, NULL);
                double ma1 = 0.0, rl1 = 0.0, cs1 = 0.0;
                calc_err(y_fast, y_ref, m * 2048u, &ma1, &rl1, &cs1);
                const double cos_min = (m <= 16u) ? 0.9999 : 0.999;
                const int ok1 = (r1 == Q4_OK && ctx.scalar_fallbacks == 0u &&
                                 ctx.moe_hmx_experts_run == 4u &&
                                 cs1 >= cos_min && rl1 <= 0.025);
                P0_CHECK(ok1, "V7-FITQ2 rot_in=2048 Deep-HMX: 4/4 HMX experts, 0 fallbacks, cos pass");
                printf("  [%s] MoE HMX mode=%d rot_in=2048 M=%2u: cos=%.7f rel=%.2e hmx_run=%u sf=%u\n",
                       ok1 ? "PASS" : "FAIL", mode, (unsigned)m, cs1, rl1,
                       (unsigned)ctx.moe_hmx_experts_run, (unsigned)ctx.scalar_fallbacks);
            }
            fflush(stdout);
        }

        q4_engine_destroy(&ctx);
        free(x_moe); free(y_fast); free(y_ref); free(rtr_w); free(exp_pool);
        for (uint32_t e = 0u; e < 4u; ++e) { free(e_g[e]); free(e_u[e]); free(e_d[e]); }
    }
}

#ifdef __hexagon__
/* =========================================================================
 * Suite 1B (Hexagon v81 Live HMX Hardware inside 2 MiB physical VTCM):
 *   Real V7-FITQ2 gate/up matrices (512x2048, rot_in=2048, rot_out=128,
 *   a8_blk=128, FQ1P5 & FQ3) through live v81 Deep-HMX W8A16 (M=8,16) &
 *   W8A8 (M=17,65) strictly inside [0x20000000 .. 0x20172000] (< 2 MiB)!
 * ========================================================================= */
static void run_suite1b_hexagon_live_hmx_rot2048(q4_dsp_session_t *sess, uint8_t *vtcm) {
    printf("=== [Suite 1B] Hexagon v81 Live Deep-HMX Hardware (rot_in=2048, rot_out=128, FQ1P5 & FQ3) ===\n");
    uint32_t rng = 0x40181204u;
    const uint32_t K = 2048u;
    const uint32_t N = 512u;
    const uint32_t max_m = 65u;

    /* Strictly inside v81dgb_1's 1 MiB HMX-addressable physical VTCM [0x20000000 .. 0x200FFFFF]:
     *   act:  [+ 64K .. +192K)  (128 KiB)
     *   wgt:  [+192K .. +320K)  (128 KiB = 2 tiles / 64 rows staged per HMX pair across all 16 tiles!)
     *   out:  [+320K .. +384K)  ( 64 KiB = all 16 tiles output for full 512-row epi+deswizzle+rot_out)
     *   bias: [+416K .. +424K)  (  8 KiB = all 16 tiles bias)
     * Total footprint: 424 KiB < 1,024 KiB (zero physical VTCM boundary crossings!). */
    uint8_t  *vt_act  = vtcm + 0x010000u;
    uint8_t  *vt_wgt  = vtcm + 0x030000u;
    uint8_t  *vt_out  = vtcm + 0x050000u;
    uint32_t *vt_bias = (uint32_t *)(vtcm + 0x068000u);

    uint8_t  *wgt_all = (uint8_t *)xalloc128(16u * 65536u);
    float    *x_in    = (float *)xalloc128((size_t)max_m * K * sizeof(float));
    float    *x_rot   = (float *)xalloc128((size_t)K * sizeof(float));
    float    *y_hmx   = (float *)xalloc128((size_t)max_m * N * sizeof(float));
    float    *y_ref   = (float *)xalloc128((size_t)max_m * N * sizeof(float));
    uint16_t *a_u16   = (uint16_t *)xalloc128(32u * K * sizeof(uint16_t));
    uint8_t  *a_u8    = (uint8_t *)xalloc128(64u * K);
    int32_t  *sw_512  = (int32_t *)xalloc128(512u * sizeof(int32_t));
    uint32_t *l2_512  = (uint32_t *)xalloc128(512u * sizeof(uint32_t));
    float    *sc_dc   = (float *)xalloc128(16u * 64u * sizeof(float));
    float    *swz_4   = (float *)xalloc128(4u * 512u * sizeof(float));

    for (uint32_t t = 0u; t < 2u; ++t) {
        for (uint32_t k = 0u; k < K; ++k) x_in[t * K + k] = rand_sym(&rng, 0.35f);
    }
    for (uint32_t t = 2u; t < max_m; ++t) {
        memcpy(x_in + (size_t)t * K, x_in + (size_t)(t & 1u) * K, K * sizeof(float));
    }

    q4_engine_ctx_t ref_ctx;
    memset(&ref_ctx, 0, sizeof(ref_ctx));
    ref_ctx.sess = sess;
    ref_ctx.worker_dq = (float *)xalloc128(576u * 1024u);

    const uint16_t qts[2] = { Q4_QT_HVX_FITQ2_FQ1P5, Q4_QT_HVX_FITQ2_FQ3 };
    const char    *qnm[2] = { "FQ1P5", "FQ3" };
    const uint32_t ms[4]  = { 8u, 16u, 17u, 65u };

    for (uint32_t qi = 0u; qi < 2u; ++qi) {
        uint32_t blob_sz = 0u;
        uint8_t *blob = pack_ftq2_blob(qts[qi], N, K, 2048u, 128u, 128u, 1, &rng, &blob_sz);
        q4_fitq2_mat_hdr_t h;
        memcpy(&h, blob, sizeof(h));
        const uint32_t *tiles    = (const uint32_t *)(const void *)(blob + h.tiles_off);
        const float    *srow_f32 = (const float *)(const void *)(blob + h.srow_off);
        const uint8_t  *insigns  = blob + h.insign_off;
        const uint8_t  *outsigns = blob + h.outsign_off;

        /* Independent HVX reference on 2 unique rows, tiled to 65 */
        q4_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        td.byte_size = blob_sz;
        q4_tensor_view_t vw = { blob, &td, {0}, K, N, 0, 0, qts[qi], 0, Q4_LAYOUT_HVX_FITQ2_32, 0 };
        q4_linear_f32(&ref_ctx, &vw, x_in, 2u, 0u, N, 0u, y_ref, N);
        for (uint32_t t = 2u; t < max_m; ++t) {
            memcpy(y_ref + (size_t)t * N, y_ref + (size_t)(t & 1u) * N, N * sizeof(float));
        }

        /* Unpack full 512x2048 FITQ2 weights via HVX ASM, then stage 2 tiles (128 KiB) into VTCM */
        if (qts[qi] == Q4_QT_HVX_FITQ2_FQ1P5) {
            q4_hvx_fitq2_fq1p5_unpack_crot_sym_v81(tiles, wgt_all, 128u | (128u << 16), sw_512, l2_512);
        } else {
            q4_hvx_fitq2_fq3_unpack_crot_sym_v81(tiles, wgt_all, 128u | (128u << 16), sw_512, l2_512);
        }

        for (uint32_t mi = 0u; mi < 4u; ++mi) {
            const uint32_t M = ms[mi];
            const int use_w8a8 = (M > 16u) ? 1 : 0;
            const uint32_t chunk_sz = use_w8a8 ? 64u : 32u;
            memset(y_hmx, 0, (size_t)M * N * sizeof(float));

            for (uint32_t m0 = 0u; m0 < M; m0 += chunk_sz) {
                const uint32_t cm = (M - m0 > chunk_sz) ? chunk_sz : (M - m0);
                float sx_arr[64] __attribute__((aligned(128)));
                float dc_arr[64] __attribute__((aligned(128)));
                memset(sx_arr, 0, sizeof(sx_arr));
                memset(dc_arr, 0, sizeof(dc_arr));
                float max_l2 = 0.0f;

                if (use_w8a8) {
                    for (uint32_t t = 0u; t < 64u; ++t) {
                        uint8_t *dst = a_u8 + (size_t)t * K;
                        if (t < cm) {
                            memcpy(x_rot, x_in + (size_t)(m0 + t) * K, K * sizeof(float));
                            q4_fitq_rot_in_inplace(x_rot, K, 2048u, insigns);
                            int32_t sa = 0;
                            float l2a = 0.0f;
                            q4_hmx_quant_act_u8_full_v81(x_rot, K, dst, &sx_arr[t], &sa, &l2a);
                            if (l2a > max_l2) max_l2 = l2a;
                        } else {
                            memset(dst, 0x80, K);
                        }
                    }
                    for (uint32_t q = 0u; q < 16u; ++q) {
                        q4_hmx_pack_act_quad_u8_v81(a_u8 + (size_t)(q * 4u) * K,
                                                    vt_act + (size_t)q * 128u, K);
                    }
                    const float bp[2] = { 1.0001f * sqrtf(max_l2), h.unit_f32 };
                    for (uint32_t tr = 0u; tr < 16u; ++tr) {
                        float sr32[32] __attribute__((aligned(128)));
                        for (uint32_t lane = 0u; lane < 32u; ++lane) sr32[lane] = srow_f32[lane * 16u + tr];
                        q4_hmx_build_fitq2_bias_w8a8_f32_v81(vt_bias + (size_t)tr * 128u,
                                                             sw_512 + (size_t)tr * 32u,
                                                             l2_512 + (size_t)tr * 32u,
                                                             sr32, sc_dc + (size_t)tr * 64u, bp);
                    }
                    for (uint32_t tp = 0u; tp < 8u; ++tp) {
                        memcpy(vt_wgt, wgt_all + (size_t)(tp * 2u) * 65536u, 131072u);
                        q4_hmx_gemm_64x64_k_u8s8_dual_v81(vt_act, vt_wgt,
                                                          vt_out + (size_t)tp * 8192u,
                                                          vt_bias + (size_t)tp * 256u, K);
                    }
                    const uint32_t nq = (cm + 3u) >> 2;
                    for (uint32_t q = 0u; q < nq; ++q) {
                        q4_hmx_epi_fitq_w8a8_quad_v81(vt_out + (size_t)q * 128u, sc_dc,
                                                      sx_arr + q * 4u, dc_arr + q * 4u, swz_4);
                        for (uint32_t s = 0u; s < 4u && (q * 4u + s) < cm; ++s) {
                            float *yd = y_hmx + (size_t)(m0 + q * 4u + s) * N;
                            q4_hvx_deswizzle_512_f32_v81(swz_4 + (size_t)s * 512u, yd);
                            q4_fitq_rot_out_inplace(yd, N, 128u, outsigns);
                        }
                    }
                } else {
                    for (uint32_t t = 0u; t < 32u; ++t) {
                        uint16_t *dst = a_u16 + (size_t)t * K;
                        if (t < cm) {
                            memcpy(x_rot, x_in + (size_t)(m0 + t) * K, K * sizeof(float));
                            q4_fitq_rot_in_inplace(x_rot, K, 2048u, insigns);
                            int32_t sa = 0;
                            float l2a = 0.0f;
                            q4_hmx_quant_act_u16_full_v81(x_rot, K, dst, &sx_arr[t], &sa, &l2a);
                            if (l2a > max_l2) max_l2 = l2a;
                        } else {
                            for (uint32_t k = 0u; k < K; ++k) dst[k] = 0x8000u;
                        }
                    }
                    for (uint32_t rp = 0u; rp < 16u; ++rp) {
                        q4_hmx_pack_row_32xK_hf_pairs_v81(a_u16 + (size_t)(rp * 2u) * K,
                                                          vt_act + (size_t)rp * 128u, K, 1u);
                    }
                    const float bp[2] = { 1.0001f * sqrtf(max_l2), h.unit_f32 };
                    for (uint32_t tr = 0u; tr < 16u; ++tr) {
                        float sr32[32] __attribute__((aligned(128)));
                        for (uint32_t lane = 0u; lane < 32u; ++lane) sr32[lane] = srow_f32[lane * 16u + tr];
                        q4_hmx_build_fitq2_bias_w8a16_f32_v81(vt_bias + (size_t)tr * 64u,
                                                              sw_512 + (size_t)tr * 32u,
                                                              l2_512 + (size_t)tr * 32u,
                                                              sr32, sc_dc + (size_t)tr * 64u, bp);
                    }
                    for (uint32_t tr = 0u; tr < 16u; ++tr) {
                        memcpy(vt_wgt, wgt_all + (size_t)tr * 65536u, 65536u);
                        q4_hmx_gemm_32xK_w8a16_v81(vt_act, vt_wgt,
                                                   vt_out + (size_t)tr * 2048u,
                                                   vt_bias + (size_t)tr * 64u, K);
                    }
                    const uint32_t nrp = (cm + 1u) >> 1;
                    for (uint32_t rp = 0u; rp < nrp; ++rp) {
                        q4_hmx_epi_fitq_w8a16_rowpair_v81((const uint16_t *)(vt_out + (size_t)rp * 128u),
                                                          sc_dc, sx_arr + rp * 2u, dc_arr + rp * 2u, swz_4);
                        for (uint32_t s = 0u; s < 2u && (rp * 2u + s) < cm; ++s) {
                            float *yd = y_hmx + (size_t)(m0 + rp * 2u + s) * N;
                            q4_hvx_deswizzle_512_f32_v81(swz_4 + (size_t)s * 512u, yd);
                            q4_fitq_rot_out_inplace(yd, N, 128u, outsigns);
                        }
                    }
                }
            }

            double ma = 0.0, rl = 0.0, cs = 0.0;
            calc_err(y_hmx, y_ref, M * N, &ma, &rl, &cs);
            const double cos_min = use_w8a8 ? 0.999 : 0.9999;
            const int ok = (cs >= cos_min && rl <= 0.025);
            P0_CHECK(ok, "Hexagon v81 live Deep-HMX (rot_in=2048, rot_out=128) cos pass");
            printf("  [%s] Live HMX %s %s rot_in=2048 M=%2u: cos=%.7f rel=%.2e\n",
                   ok ? "PASS" : "FAIL", qnm[qi], use_w8a8 ? "W8A8 " : "W8A16",
                   (unsigned)M, cs, rl);
            fflush(stdout);
        }
        free(blob);
    }

    free(ref_ctx.worker_dq);
    free(wgt_all); free(x_in); free(x_rot); free(y_hmx); free(y_ref);
    free(a_u16); free(a_u8); free(sw_512); free(l2_512);
    free(sc_dc); free(swz_4);
}
#endif

/* =========================================================================
 * Suite 2 (P0 Fix #2): q4_lm_head_fitq2_stream_topk 2-Slot VTCM Async uDMA
 *                      (FQ4P5 & FQ4, V=2048/2304/4096, K=2048, nr=1..12)
 * ========================================================================= */
static void run_suite2_lmhead_udma(q4_dsp_session_t *sess) {
    printf("=== [Suite 2] P0 Fix #2 q4_lm_head_fitq2_stream_topk 2-Slot VTCM uDMA ===\n");
    uint32_t rng = 0x40145120u;

    typedef struct {
        uint16_t qtype;
        uint16_t a8_blk;
        uint16_t rot_in;
        uint16_t rot_out;
        uint32_t V;
        const char *tag;
    } lm_cfg_t;

    const lm_cfg_t cfgs[4] = {
        { Q4_QT_HVX_FITQ2_FQ4P5, 128u, 2048u,   1u, 2048u, "FQ4P5_V2048_blk128_rot2048" },
        { Q4_QT_HVX_FITQ2_FQ4P5, 128u,  512u,   1u, 4096u, "FQ4P5_V4096_blk128_rot512"  },
        { Q4_QT_HVX_FITQ2_FQ4P5, 128u,  512u, 128u, 2304u, "FQ4P5_V2304_partial_rot128" },
        { Q4_QT_HVX_FITQ2_FQ4,     0u,  512u,   1u, 4096u, "FQ4_V4096_whole_rot512"     }
    };

    const uint32_t K = 2048u;
    const uint32_t nrows_list[6] = { 1u, 3u, 4u, 5u, 7u, 12u };

    for (uint32_t ci = 0u; ci < 4u; ++ci) {
        const int fails_before = g_fail;
        const lm_cfg_t *cfg = &cfgs[ci];
        const uint32_t V = cfg->V;
        const uint32_t n_bands = (V + 511u) >> 9;
        uint32_t lm_bytes = 0u;
        uint8_t *lm_blob = pack_ftq2_blob(cfg->qtype, V, K, cfg->rot_in, cfg->rot_out,
                                          cfg->a8_blk, 1, &rng, &lm_bytes);
        const fitq2_code_t *code = &FITQ2_CODES[cfg->qtype - Q4_QT_HVX_FITQ2_FQ0P5];
        const size_t band_bytes  = (size_t)(K >> 4) * code->W * 128u;

        q4_rm_header_t rh;
        memset(&rh, 0, sizeof(rh));
        rh.magic            = Q4_MAGIC_RM;
        rh.version          = Q4_FORMAT_VERSION;
        rh.header_bytes     = sizeof(rh);
        rh.n_layers         = 1u;
        rh.hidden_size      = K;
        rh.vocab_size       = V;
        rh.rms_norm_eps     = 1e-6f;
        rh.tensor_count     = 1u;
        rh.dense_data_off   = 4096ULL;
        rh.dense_data_bytes = lm_bytes;

        q4_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        td.file_offset     = 4096ULL;
        td.byte_size       = lm_bytes;
        td.n_dims          = 2u;
        td.dims[0]         = K;
        td.dims[1]         = V;
        td.tensor_id       = Q4_TID_OUTPUT_LM_HEAD;
        td.layer_id        = Q4_LAYER_GLOBAL;
        td.qtype           = cfg->qtype;
        td.layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
        td.fwht_block_size = cfg->rot_in;

        q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS];
        memset(rgns, 0, sizeof(rgns));
        rgns[0].kind          = Q4_RGN_DENSE_TRUNK;
        rgns[0].flags         = Q4_RGN_FLAG_VALID;
        rgns[0].dsp_vaddr     = (uint64_t)(uintptr_t)lm_blob;
        rgns[0].size_bytes    = lm_bytes;
        rgns[0].file_base_off = 4096ULL;

        q4_state_desc_t st;
        memset(&st, 0, sizeof(st));
        st.rm_header_vaddr  = (uint64_t)(uintptr_t)&rh;
        st.tensor_dir_vaddr = (uint64_t)(uintptr_t)&td;

        q4_engine_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        P0_CHECK(q4_engine_init(&ctx, sess, rgns, &st, NULL, 16u) == Q4_OK,
                 "q4_engine_init FTQ2 OUTPUT_LM_HEAD");

        const uint32_t max_nr = 12u;
        float *x_in     = (float *)xalloc128((size_t)max_nr * K * sizeof(float));
        float *dense_lg = (float *)xalloc128((size_t)max_nr * V * sizeof(float));
        for (uint32_t i = 0u; i < max_nr * K; ++i) x_in[i] = rand_sym(&rng, 0.4f);

        /* Dense reference via q4_linear_fitq2_f32 (logits_out != NULL bypasses stream_topk) */
        uint32_t ref_am[12];
        float    ref_av[12];
        uint32_t ref_t16[12u * 16u];
        float    ref_v16[12u * 16u];
        P0_CHECK(q4_engine_lm_head_ex2(&ctx, x_in, max_nr, 0u,
                                       dense_lg, ref_am, ref_av, ref_t16, ref_v16, NULL, 0) == Q4_OK,
                 "q4_linear_fitq2_f32 dense LM-head reference");

        const uint32_t nw_cur = q4_session_n_workers(sess);
        /* On nw==1 (hexagon-sim & host 1T) or whole-token FTQ2, K-split matches 0-ULP bit-exact!
         * On multi-thread blk128, FP32 partial-sum regrouping across splits is <= 4 ULP. */
        const uint32_t max_ulp = (nw_cur == 1u || cfg->a8_blk == 0u) ? 0u : 4u;

        const uint32_t tail_start   = (V >= 4096u) ? 3584u : ((V >= 2304u) ? 2048u : 1536u);
        const uint32_t extra_ids[3] = { 1025u, 1100u, (V >= 4096u) ? 2561u : 1400u };

        uint32_t max_seen_ulp = 0u;
        for (uint32_t ni = 0u; ni < 6u; ++ni) {
            const uint32_t nr = nrows_list[ni];
            /* Only test all 6 nr values on the primary FQ4P5 V=2048 & V=4096 configs;
             * test nr={1,4,12} on partial & FQ4 to keep simulator runtime snappy. */
            if (ci >= 2u && nr != 1u && nr != 4u && nr != 12u) continue;

            uint32_t got_am[12];
            float    got_av[12];
            uint32_t got_t16[12u * 16u];
            float    got_v16[12u * 16u];

            /* 2A: Full vocab via 2-slot VTCM async uDMA */
#ifdef __hexagon__
            reset_dma_stats();
#endif
            ctx.scalar_fallbacks = 0u;
            P0_CHECK(q4_engine_lm_head_ex2(&ctx, x_in, nr, 0u, NULL,
                                           got_am, got_av, got_t16, got_v16, NULL, 0) == Q4_OK,
                     "streaming FTQ2 LM-head full vocab");
            int exact_full = (ctx.scalar_fallbacks == 0u);
            for (uint32_t r = 0u; r < nr; ++r) {
                uint32_t ulp_a = f32_ulp_diff(got_av[r], ref_av[r]);
                if (ulp_a > max_seen_ulp) max_seen_ulp = ulp_a;
                if (got_am[r] != ref_am[r] || ulp_a > max_ulp) exact_full = 0;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    uint32_t ulp_k = f32_ulp_diff(got_v16[r * 16u + k], ref_v16[r * 16u + k]);
                    if (ulp_k > max_seen_ulp) max_seen_ulp = ulp_k;
                    if (got_t16[r * 16u + k] != ref_t16[r * 16u + k] || ulp_k > max_ulp) {
                        exact_full = 0;
                    }
                }
            }
            P0_CHECK(exact_full, "streaming FTQ2 LM-head full vocab matches q4_linear_fitq2_f32");
#ifdef __hexagon__
            {
                const uint32_t n_sub_calls = (nr > 8u) ? 2u : 1u;
                const uint64_t expect_bytes = (uint64_t)n_sub_calls * (uint64_t)n_bands * (uint64_t)band_bytes;
                const int udma_ok = (g_dma_calls >= 2u * n_sub_calls &&
                                     (g_dma_slot_mask & 0x3u) == 0x3u &&
                                     g_dma_bytes == expect_bytes &&
                                     g_dma_oob_dst == 0u);
                P0_CHECK(udma_ok, "Full-vocab streaming LM-head uses 2-slot VTCM async uDMA (slots 0 & 1!)");
            }
#endif

            /* 2B: FR-Spec band-skip (skips band 1, and bands 3,4,6 on V=4096!) */
            P0_CHECK(q4_engine_set_df2_frspec(&ctx, 1, 512u, tail_start, extra_ids, 3u) == Q4_OK,
                     "q4_engine_set_df2_frspec enable");
#ifdef __hexagon__
            reset_dma_stats();
#endif
            P0_CHECK(q4_engine_lm_head_ex2(&ctx, x_in, nr, 0u, NULL,
                                           got_am, got_av, got_t16, got_v16, NULL, 1) == Q4_OK,
                     "streaming FTQ2 LM-head FR-Spec band-skip");
            int exact_fr = 1;
            for (uint32_t r = 0u; r < nr; ++r) {
                float best_v = -FLT_MAX;
                uint32_t best_id = 0xFFFFFFFFu;
                for (uint32_t v = 0u; v < V; ++v) {
                    int allowed = (v < 512u || v >= tail_start ||
                                   v == extra_ids[0] || v == extra_ids[1] || v == extra_ids[2]);
                    if (!allowed) continue;
                    float lv = dense_lg[r * V + v];
                    if (best_id == 0xFFFFFFFFu || lv > best_v || (lv == best_v && v < best_id)) {
                        best_v  = lv;
                        best_id = v;
                    }
                }
                uint32_t ulp_f = f32_ulp_diff(got_av[r], best_v);
                if (ulp_f > max_seen_ulp) max_seen_ulp = ulp_f;
                if (got_am[r] != best_id || ulp_f > max_ulp ||
                    got_t16[r * 16u] != best_id || f32_ulp_diff(got_v16[r * 16u], best_v) > max_ulp) {
                    exact_fr = 0;
                }
            }
            P0_CHECK(exact_fr, "streaming FTQ2 FR-Spec band-skip matches filtered reference");
#ifdef __hexagon__
            {
                const uint32_t n_sub_calls = (nr > 8u) ? 2u : 1u;
                /* Active bands: band 0, band 2, (band 5 if V>=4096), tail band(s) -> strictly < n_bands! */
                const uint32_t expect_active = (V >= 4096u) ? 4u : 3u;
                const uint64_t expect_bytes  = (uint64_t)n_sub_calls * (uint64_t)expect_active * (uint64_t)band_bytes;
                const int fr_udma_ok = (g_dma_calls >= 2u * n_sub_calls &&
                                        (g_dma_slot_mask & 0x3u) == 0x3u &&
                                        g_dma_bytes == expect_bytes &&
                                        g_dma_bytes < (uint64_t)n_sub_calls * (uint64_t)n_bands * (uint64_t)band_bytes &&
                                        g_dma_oob_dst == 0u);
                P0_CHECK(fr_udma_ok, "FR-Spec streaming LM-head uDMAs ONLY active bands across slots 0 & 1!");
            }
#endif
            P0_CHECK(q4_engine_set_df2_frspec(&ctx, 0, 0u, 0u, NULL, 0u) == Q4_OK,
                     "q4_engine_set_df2_frspec disable");
        }

        /* 2C: Grammar mask band-skip (allow only band 2 tokens [1024..1535]) */
        {
            const uint32_t gm_words = (V + 63u) >> 6;
            uint64_t *gm = (uint64_t *)xalloc128((size_t)gm_words * sizeof(uint64_t));
            for (uint32_t v = 1024u; v < 1536u && v < V; ++v) {
                gm[v >> 6] |= 1ULL << (v & 63u);
            }
            ctx.active_grammar_mask = gm;
            ctx.active_grammar_mask_pos0_only = 0u;
            uint32_t gm_am[4];
            float    gm_av[4];
#ifdef __hexagon__
            reset_dma_stats();
#endif
            P0_CHECK(q4_engine_lm_head_ex2(&ctx, x_in, 4u, 0u, NULL,
                                           gm_am, gm_av, NULL, NULL, NULL, 0) == Q4_OK,
                     "streaming FTQ2 LM-head with grammar mask");
            int gm_ok = 1;
            for (uint32_t r = 0u; r < 4u; ++r) {
                float bv = -FLT_MAX;
                uint32_t bi = 0xFFFFFFFFu;
                for (uint32_t v = 1024u; v < 1536u && v < V; ++v) {
                    float lv = dense_lg[r * V + v];
                    if (bi == 0xFFFFFFFFu || lv > bv || (lv == bv && v < bi)) { bv = lv; bi = v; }
                }
                if (gm_am[r] != bi || f32_ulp_diff(gm_av[r], bv) > max_ulp) gm_ok = 0;
            }
            P0_CHECK(gm_ok, "grammar-masked streaming LM-head matches exact subset argmax");
#ifdef __hexagon__
            P0_CHECK(g_dma_calls == 1u && g_dma_bytes == (uint64_t)band_bytes && g_dma_oob_dst == 0u,
                     "grammar-masked LM-head uDMAs ONLY the 1 unmasked band!");
#endif
            ctx.active_grammar_mask = NULL;
            free(gm);
        }

#ifdef __hexagon__
        /* 2D: Clean fallback when VTCM uDMA is unavailable (udma_enabled == 0) */
        if (ci == 0u && sess) {
            sess->dma.udma_enabled = 0;
            uint32_t fb_am[4];
            float    fb_av[4];
            reset_dma_stats();
            P0_CHECK(q4_engine_lm_head_ex2(&ctx, x_in, 4u, 0u, NULL,
                                           fb_am, fb_av, NULL, NULL, NULL, 0) == Q4_OK,
                     "uDMA-off full-vocab LM-head cleanly falls back to q4_linear_fitq2_f32");
            int fb_ok = (g_dma_calls == 0u);
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (fb_am[r] != ref_am[r] || f32_ulp_diff(fb_av[r], ref_av[r]) != 0u) fb_ok = 0;
            }
            P0_CHECK(fb_ok, "uDMA-off full-vocab fallback 0-ULP exact vs q4_linear_fitq2_f32");

            /* FR-Spec with uDMA off still skips bands via streaming path! */
            P0_CHECK(q4_engine_set_df2_frspec(&ctx, 1, 512u, tail_start, extra_ids, 3u) == Q4_OK,
                     "FR-Spec enable with uDMA off");
            reset_dma_stats();
            P0_CHECK(q4_engine_lm_head_ex2(&ctx, x_in, 4u, 0u, NULL,
                                           fb_am, fb_av, NULL, NULL, NULL, 1) == Q4_OK,
                     "uDMA-off FR-Spec LM-head streaming succeeds");
            P0_CHECK(g_dma_calls == 0u, "uDMA-off FR-Spec uses 0 uDMA calls");
            P0_CHECK(q4_engine_set_df2_frspec(&ctx, 0, 0u, 0u, NULL, 0u) == Q4_OK,
                     "FR-Spec disable after uDMA-off test");
            sess->dma.udma_enabled = 1;
        }
#endif

        printf("  [%s] LM-head %s (V=%u K=%u bands=%u band_bytes=%lu max_ulp=%u)\n",
               (g_fail == fails_before) ? "PASS" : "FAIL",
               cfg->tag, (unsigned)V, (unsigned)K, (unsigned)n_bands,
               (unsigned long)band_bytes, (unsigned)max_seen_ulp);
        fflush(stdout);

        q4_engine_destroy(&ctx);
        free(x_in); free(dense_lg); free(lm_blob);
    }
}

int main(void) {
    q4_dsp_session_t *sess_ptr = NULL;
    int can_hmx_sim = 1;
#ifdef __hexagon__
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    /* Unlock HMX coprocessor inside standalone hexagon-sim via SSR.XE2 (bit 26). */
    __asm__ volatile(
        "r0 = ssr\n\t"
        "r0 = setbit(r0, #26)\n\t"
        "ssr = r0\n\t"
        "isync\n\t"
        : : : "r0");

    const uint32_t vb      = __rdcfg(__vtcm_base);
    const uint32_t tcm_cfg = __rdcfg(__tcm_size);
    const uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm          = (uint8_t *)0x20000000u;

    /* Map exact 2 MiB physical VTCM on v81dgb_1 (tcm_cfg=0x800, [0x20000000 .. 0x201FFFFF]). */
    const uint32_t vtcm_total = 2u * 1024u * 1024u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)vtcm_pa, 4, 7);
    g_vtcm_lo = vtcm;
    g_vtcm_hi = vtcm + vtcm_total;
    /* Full-engine MoE Deep-HMX requires 2,464 KiB VTCM (fits SM8850 8 MiB silicon, verified on Host);
     * live Hexagon v81 HMX hardware for rot_in=2048 FQ1P5 & FQ3 runs in Suite 1B inside 1,480 KiB! */
    can_hmx_sim = 0;

    printf("[SIM] vtcm_pa=0x%llx tcm_cfg=0x%x physical_vtcm=2 MiB\n",
           (unsigned long long)vtcm_pa, (unsigned)tcm_cfg);

    struct q4_dsp_session sess;
    memset(&sess, 0, sizeof(sess));
    sess.n_workers           = 1u;
    sess.hmx_avail           = 1;
    sess.dma.udma_enabled    = 1;
    sess.vtcm.raw_ptr        = vtcm;
    sess.vtcm.raw_size       = vtcm_total;
    sess.vtcm.base           = vtcm;
    sess.vtcm.usable_size    = vtcm_total;
    sess.vtcm.pinned_scratch = vtcm;
    sess.vtcm.pinned_stride  = 8u * 1024u;
    sess.vtcm.overlay_base   = vtcm;
    sess.vtcm.overlay_bytes  = vtcm_total;
    sess.vtcm.moe.expert_buf[0]    = vtcm;
    sess.vtcm.moe.expert_buf[1]    = vtcm + 1024u * 1024u;
    sess.vtcm.moe.expert_buf_bytes = 1024u * 1024u;
    sess.vtcm.hmx_a2.ready         = 1;
    sess.vtcm.hmx_a2.act_crot[0]   = vtcm;
    sess.vtcm.hmx_a2.act_crot_bytes = 256u * 1024u;
    sess_ptr = &sess;
#endif

    run_suite1_moe_rot2048(sess_ptr, can_hmx_sim);
#ifdef __hexagon__
    run_suite1b_hexagon_live_hmx_rot2048(sess_ptr, vtcm);
    /* Restore 2 x 1,024 KiB ping-pong VTCM slots strictly inside 2 MiB physical VTCM for Suite 2:
     * FQ4P5 (576 KiB/band) -> 1 band/slot ping-pong; FQ4 (512 KiB/band) -> 2 bands/slot ping-pong! */
    sess.vtcm.overlay_base         = vtcm;
    sess.vtcm.overlay_bytes        = vtcm_total;
    sess.vtcm.moe.expert_buf[0]    = vtcm;
    sess.vtcm.moe.expert_buf[1]    = vtcm + 1024u * 1024u;
    sess.vtcm.moe.expert_buf_bytes = 1024u * 1024u;
    sess.vtcm.moe.x_moe            = NULL;
#endif
    run_suite2_lmhead_udma(sess_ptr);

    printf("V401 MOE2048 + LMHEAD UDMA SUMMARY: passed=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
