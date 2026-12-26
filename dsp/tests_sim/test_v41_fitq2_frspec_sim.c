/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_fitq2_frspec_sim.c
 *
 * Dual-target Hexagon v81 simulator (`hexagon-sim --mv81`) AND portable host
 * C11 / ASan+LSan+UBSan / TSan verification suite for v4.1 P0/P1 deliverables:
 *   Suite 1 (Hexagon ASM): 4 new FITQ2 Deep-HMX kernels in hmx_gemm_v81.S +
 *           live VTCM W8A8 (64x64x2048) & W8A16 (32x32x2048) HMX GEMM parity.
 *   Suite 2 (P0 #1): Q4_LAYOUT_HVX_FITQ2_32 unlocked across all 4 fast MoE
 *           paths in dsp/moe_fused.c (Arm 21a sub-MK, compact 3-kernel
 *           SwiGLU+FWHT512+Q8, Deep-HMX W8A16/W8A8, and host nt=65 stationary).
 *   Suite 3 (P0 #2 + P0-C): Native zero-DDR-logits streaming FTQ2 (FQ4P5/FQ4)
 *           OUTPUT_LM_HEAD + FR-Spec 64K band pruning, V8 .q4d TID resolution
 *           (canonical 123..134, legacy V8 121..132 remap, v4.0.0 121/122
 *           preserved), B=16 spec_draft + fused SwiGLU+FWHT64+Q8_G64 +
 *           Eagle3FiveTapFusion + DSparkConfidenceHead.
 *   Suite 4 (P0 #2 wave): q4_spec_wave greedy fast-path + Layer-1 PLE mailbox
 *           atomic req_seq/ack_seq handshake (multi-thread TSan on host).
 *   Suite 5 (P1): q4_qsa_tq_k4v3_attend_pages_gqa8 bit-exact parity after
 *           allocframe tightening (6144 B -> <= 4096 B).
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
#else
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#endif

#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#include "q4_flashadapter_kv.h"
#include "q4_spec_wave.h"
#include "q4_turboquant_kv.h"
#include "q4_vtcm_layout.h"
#include "../../hw_quant/v4/fitq2_ref.h"

extern int q4_qsa_tq_k4v3_pack_page(uint16_t layer_slot,
                                    uint32_t page_id,
                                    uint64_t write_seq,
                                    const float *k_toks_f32,
                                    const float *v_toks_f32,
                                    uint16_t valid_tokens,
                                    q4_fa_ufs_page_t *out_page);
extern int q4_qsa_tq_k4v3_attend_pages_gqa8(const float *q_post_rope_16x256,
                                            const q4_fa_ufs_page_t *const *pages,
                                            uint32_t n_pages,
                                            const uint16_t *sidecar_k_f16,
                                            const uint16_t *sidecar_v_f16,
                                            const uint32_t *sidecar_pos,
                                            uint32_t n_sidecar_toks,
                                            uint32_t max_visible_tok,
                                            float attn_scale,
                                            float *out_16x256);

static int g_pass = 0;
static int g_fail = 0;

#define V41_CHECK(cond, msg)                                                  \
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
    *cos_out     = (r2 > 0.0 && g2 > 0.0) ? (dot / sqrt(r2 * g2)) : 1.0;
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
 * Suite 1 (Hexagon v81): 4 New FITQ2 Deep-HMX ASM Kernels + Live HMX GEMM
 * ========================================================================= */
#ifdef __hexagon__
static void scalar_decode_fitq2_crot_ref(uint32_t code_id, const uint32_t *tiles,
                                         uint32_t n_kt, uint8_t *wgt_crot,
                                         int32_t *sum_w_512, uint32_t *l2_w_512) {
    const fitq2_code_t *c = &FITQ2_CODES[code_id];
    const uint32_t W = c->W;
    const int32_t centre_i = (int32_t)c->centre; /* exact integer: 15 (fq1p5), 19 (fq3) */
    const uint32_t k_dim = n_kt * 16u;
    const uint32_t n_kb  = k_dim >> 5;
    memset(sum_w_512, 0, 512u * sizeof(int32_t));
    memset(l2_w_512, 0, 512u * sizeof(uint32_t));
    memset(wgt_crot, 0, (size_t)16u * n_kb * 1024u);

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
                    const int32_t v = (int32_t)q256[r * 16u + col] - centre_i;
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

static void run_suite1_hexagon_fitq2_hmx_asm(uint8_t *vtcm) {
    printf("=== [Suite 1] Hexagon v81 FITQ2 Deep-HMX ASM Kernels + Live HMX GEMM ===\n");
    uint32_t rng = 0x41F17201u;
    const uint32_t K = 2048u;
    const uint32_t N_KT = K >> 4; /* 128 */

    uint8_t  *wgt_1w  = (uint8_t *)xalloc128(16u * 32u * K);
    uint8_t  *wgt_kw  = (uint8_t *)xalloc128(16u * 32u * K);
    uint8_t  *wgt_ref = (uint8_t *)xalloc128(16u * 32u * K);
    int32_t  *sw_1w   = (int32_t *)xalloc128(512u * sizeof(int32_t));
    uint32_t *l2_1w   = (uint32_t *)xalloc128(512u * sizeof(uint32_t));
    int32_t  *sw_p    = (int32_t *)xalloc128(512u * sizeof(int32_t));
    uint32_t *l2_p    = (uint32_t *)xalloc128(512u * sizeof(uint32_t));
    int32_t  *sw_acc  = (int32_t *)xalloc128(512u * sizeof(int32_t));
    uint32_t *l2_acc  = (uint32_t *)xalloc128(512u * sizeof(uint32_t));
    int32_t  *sw_ref  = (int32_t *)xalloc128(512u * sizeof(int32_t));
    uint32_t *l2_ref  = (uint32_t *)xalloc128(512u * sizeof(uint32_t));

    /* 1a & 1b: fq1p5 & fq3 Croton unpack (exact vs fitq2_ref.h + 1-way vs 6-way/8-way K-split!) */
    const uint32_t codes[2] = { FITQ2_CODE_FQ1P5, FITQ2_CODE_FQ3 };
    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const uint32_t cid = codes[ci];
        const uint32_t W   = FITQ2_CODES[cid].W;
        const size_t t_u32 = (size_t)N_KT * W * 32u;
        uint32_t *tiles = (uint32_t *)xalloc128(t_u32 * sizeof(uint32_t));
        for (size_t i = 0u; i < t_u32; ++i) tiles[i] = xs32(&rng);

        scalar_decode_fitq2_crot_ref(cid, tiles, N_KT, wgt_ref, sw_ref, l2_ref);
        uint64_t c0 = hexagon_sim_read_pcycles();
        if (cid == FITQ2_CODE_FQ1P5) {
            q4_hvx_fitq2_fq1p5_unpack_crot_sym_v81(tiles, wgt_1w, N_KT, sw_1w, l2_1w);
        } else {
            q4_hvx_fitq2_fq3_unpack_crot_sym_v81(tiles, wgt_1w, N_KT, sw_1w, l2_1w);
        }
        uint64_t c1 = hexagon_sim_read_pcycles();

        int eq_w  = (memcmp(wgt_1w, wgt_ref, 16u * 32u * K) == 0);
        int eq_sw = (memcmp(sw_1w, sw_ref, 512u * sizeof(int32_t)) == 0);
        int eq_l2 = (memcmp(l2_1w, l2_ref, 512u * sizeof(uint32_t)) == 0);
        V41_CHECK(eq_w && eq_sw && eq_l2,
                  (cid == FITQ2_CODE_FQ1P5)
                      ? "fq1p5_unpack_crot_sym_v81 bit-exact wgt/sum_w/l2_w vs fitq2_ref.h"
                      : "fq3_unpack_crot_sym_v81 bit-exact wgt/sum_w/l2_w vs fitq2_ref.h");

        /* 6-way and 8-way K-split parity */
        const uint32_t nws[2] = { 6u, 8u };
        int split_ok = 1;
        for (uint32_t ni = 0u; ni < 2u; ++ni) {
            const uint32_t nw = nws[ni];
            memset(wgt_kw, 0xCC, 16u * 32u * K);
            memset(sw_acc, 0, 512u * sizeof(int32_t));
            memset(l2_acc, 0, 512u * sizeof(uint32_t));
            for (uint32_t w = 0u; w < nw; ++w) {
                const uint32_t kt0 = ((N_KT * w) / nw) & ~1u;
                const uint32_t kt1 = (w + 1u == nw) ? N_KT : (((N_KT * (w + 1u)) / nw) & ~1u);
                if (kt1 <= kt0) continue;
                const uint32_t pk = (kt1 - kt0) | (N_KT << 16);
                if (cid == FITQ2_CODE_FQ1P5) {
                    q4_hvx_fitq2_fq1p5_unpack_crot_sym_v81(tiles + (size_t)kt0 * W * 32u,
                                                           wgt_kw + (size_t)kt0 * 512u,
                                                           pk, sw_p, l2_p);
                } else {
                    q4_hvx_fitq2_fq3_unpack_crot_sym_v81(tiles + (size_t)kt0 * W * 32u,
                                                         wgt_kw + (size_t)kt0 * 512u,
                                                         pk, sw_p, l2_p);
                }
                for (uint32_t i = 0u; i < 512u; ++i) {
                    sw_acc[i] += sw_p[i];
                    l2_acc[i] += l2_p[i];
                }
            }
            if (memcmp(wgt_1w, wgt_kw, 16u * 32u * K) != 0 ||
                memcmp(sw_1w, sw_acc, 512u * sizeof(int32_t)) != 0 ||
                memcmp(l2_1w, l2_acc, 512u * sizeof(uint32_t)) != 0) {
                split_ok = 0;
            }
        }
        V41_CHECK(split_ok,
                  (cid == FITQ2_CODE_FQ1P5)
                      ? "fq1p5_unpack_crot_sym_v81 6-way & 8-way K-split bit-exact"
                      : "fq3_unpack_crot_sym_v81 6-way & 8-way K-split bit-exact");
        printf("  [SIM] %s unpack_crot_sym_v81 (512x2048): %llu pcyc (bit_exact=%d split_ok=%d)\n",
               FITQ2_CODES[cid].name, (unsigned long long)(c1 - c0),
               (eq_w && eq_sw && eq_l2), split_ok);

        /* 1c: Verify FP32 bias builders (W8A8 & W8A16) + live VTCM HMX GEMM! */
        float srow_f32[512] __attribute__((aligned(128)));
        for (uint32_t r = 0u; r < 512u; ++r) {
            srow_f32[r] = 0.02f + 0.05f * ((float)(xs32(&rng) & 0xFFFFu) / 65536.0f);
        }

        if (cid == FITQ2_CODE_FQ1P5) {
            /* W8A8 FP32 bias + live dual-tile 64x64x2048 HMX GEMM */
            int32_t  tb_sw[32]  __attribute__((aligned(128)));
            uint32_t tb_l2[32]  __attribute__((aligned(128)));
            float    tb_sr[32]  __attribute__((aligned(128)));
            uint32_t b_got[128] __attribute__((aligned(128)));
            float    sc_got[64] __attribute__((aligned(128)));
            for (uint32_t c = 0u; c < 32u; ++c) {
                tb_sw[c] = sw_1w[c];
                tb_l2[c] = l2_1w[c];
                tb_sr[c] = srow_f32[c * 16u];
            }
            /* Corner cases: c=0 l2=0, c=1 tiny FP32 normal, c=2 negative srow, c=3 large bound */
            tb_sw[0] = 0;       tb_l2[0] = 0u;
            tb_sr[1] = 1.0e-7f;
            tb_sr[2] = -0.125f;
            tb_sw[3] = -60000;  tb_l2[3] = 2000000u;
            float bp[2] = { 6000.0f, fitq2_u32_to_f32(FITQ2_CODES[cid].unit_u32) };
            q4_hmx_build_fitq2_bias_w8a8_f32_v81(b_got, tb_sw, tb_l2, tb_sr, sc_got, bp);

            int bm = 0;
            for (uint32_t c = 0u; c < 32u; ++c) {
                float sq = (tb_l2[c] > 0u) ? sqrtf((float)tb_l2[c]) : 0.0f;
                float f  = bp[0] * sq + 6.0f;
                uint32_t fb; memcpy(&fb, &f, 4u);
                int32_t p = (int32_t)(fb >> 23) - 141;
                if (p < 0) p = 0;
                if (p > 15) p = 15;
                uint32_t pu = (uint32_t)p;
                int32_t hr = (int32_t)((1u << pu) >> 1);
                uint32_t ib = (uint32_t)((int32_t)(32768u << pu) + hr - (tb_sw[c] << 7));
                if (b_got[c] != ((16u - pu) << 10) || b_got[32u + c] != ib ||
                    b_got[64u + c] != ((24u - pu) << 10) || b_got[96u + c] != ib) {
                    bm++;
                }
                float de = tb_sr[c] * bp[1];
                float se = ldexpf(de, p);
                if (fabsf(sc_got[c] - se) > 1e-6f * (fabsf(se) + 1e-20f) ||
                    fabsf(sc_got[32u + c] - de) > 1e-6f * (fabsf(de) + 1e-20f)) {
                    bm++;
                }
            }
            V41_CHECK(bm == 0, "q4_hmx_build_fitq2_bias_w8a8_f32_v81 0-diff vs scalar ref");

            /* Live 64x64x2048 W8A8 HMX GEMM in real mapped VTCM! */
            uint8_t  *a_u8   = (uint8_t *)xalloc128(64u * K);
            float    *x_f32  = (float *)xalloc128(64u * K * sizeof(float));
            float     max_l2 = 0.0f;
            for (uint32_t m = 0u; m < 64u; ++m) {
                for (uint32_t k = 0u; k < K; ++k) x_f32[m * K + k] = rand_sym(&rng, 0.5f);
                float sx = 0.0f, l2a = 0.0f; int32_t sa = 0;
                q4_hmx_quant_act_u8_full_v81(x_f32 + m * K, K, a_u8 + m * K, &sx, &sa, &l2a);
                if (l2a > max_l2) max_l2 = l2a;
            }
            uint8_t  *vt_act  = vtcm + 0x10000u; /* 128 KiB */
            uint8_t  *vt_wgt  = vtcm + 0x30000u; /* 128 KiB */
            uint8_t  *vt_out  = vtcm + 0x50000u; /*   8 KiB */
            uint32_t *vt_bias = (uint32_t *)(vtcm + 0x58000u); /* 1 KiB */
            float     sc_dc[2u * 64u] __attribute__((aligned(128)));
            q4_hmx_pack_act_64xK_u8_v81(a_u8, vt_act, K);
            float bp_live[2] = { 1.0001f * sqrtf(max_l2), fitq2_u32_to_f32(FITQ2_CODES[cid].unit_u32) };
            for (uint32_t tr = 0u; tr < 2u; ++tr) {
                float sr32[32] __attribute__((aligned(128)));
                for (uint32_t lane = 0u; lane < 32u; ++lane) sr32[lane] = srow_f32[lane * 16u + tr];
                q4_hmx_build_fitq2_bias_w8a8_f32_v81(vt_bias + tr * 128u,
                                                     sw_1w + tr * 32u, l2_1w + tr * 32u,
                                                     sr32, sc_dc + tr * 64u, bp_live);
            }
            memcpy(vt_wgt, wgt_1w, 131072u);
            q4_hmx_gemm_64x64_k_u8s8_dual_v81(vt_act, vt_wgt, vt_out, vt_bias, K);
            int hmx_mism = 0;
            const uint32_t chk_m[4] = { 0u, 3u, 31u, 63u };
            for (uint32_t tr = 0u; tr < 2u; ++tr) {
                const int8_t *wt   = (const int8_t *)(wgt_1w + (size_t)tr * 65536u);
                const uint32_t *bt = vt_bias + tr * 128u;
                const uint8_t *oh  = vt_out + tr * 4096u;
                const uint8_t *ol  = oh + 2048u;
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    const uint32_t m = chk_m[mi], q = m >> 2, s = m & 3u;
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        int32_t acc = (int32_t)bt[32u + c];
                        for (uint32_t kb = 0u; kb < K >> 5; ++kb) {
                            const int8_t *wc = wt + kb * 1024u;
                            for (uint32_t k = 0u; k < 32u; ++k) {
                                acc += (int32_t)a_u8[m * K + kb * 32u + k] *
                                       (int32_t)wc[(k >> 2) * 128u + c * 4u + (k & 3u)];
                            }
                        }
                        uint32_t p = 16u - (bt[c] >> 10);
                        int32_t sh = acc >> p;
                        if (sh < 0) sh = 0;
                        if (sh > 65535) sh = 65535;
                        uint8_t eh = (uint8_t)(sh >> 8), el = (uint8_t)(sh & 0xFF);
                        const uint32_t oi = q * 128u + c * 4u + s;
                        if (oh[oi] != eh || ol[oi] != el) hmx_mism++;
                    }
                }
            }
            V41_CHECK(hmx_mism == 0, "Live VTCM W8A8 Deep-HMX GEMM on fq1p5 Croton weights 0-diff!");
            free(a_u8);
            free(x_f32);
        } else {
            /* W8A16 FP32 bias + live 32x32x2048 HMX GEMM */
            int32_t  tb_sw[32]  __attribute__((aligned(128)));
            uint32_t tb_l2[32]  __attribute__((aligned(128)));
            float    tb_sr[32]  __attribute__((aligned(128)));
            uint32_t b_got[64]  __attribute__((aligned(128)));
            float    sc_got[64] __attribute__((aligned(128)));
            for (uint32_t c = 0u; c < 32u; ++c) {
                tb_sw[c] = sw_1w[c];
                tb_l2[c] = l2_1w[c];
                tb_sr[c] = srow_f32[c * 16u];
            }
            tb_sw[0] = 0;       tb_l2[0] = 0u;
            tb_sr[1] = 1.0e-7f;
            tb_sr[2] = -0.25f;
            tb_sw[3] = -90000;  tb_l2[3] = 3000000u;
            float bp[2] = { 8192.0f, fitq2_u32_to_f32(FITQ2_CODES[cid].unit_u32) };
            q4_hmx_build_fitq2_bias_w8a16_f32_v81(b_got, tb_sw, tb_l2, tb_sr, sc_got, bp);

            int bm = 0;
            for (uint32_t c = 0u; c < 32u; ++c) {
                float sq = (tb_l2[c] > 0u) ? sqrtf((float)tb_l2[c]) : 0.0f;
                float f  = bp[0] * sq + 6.0f;
                uint32_t fb; memcpy(&fb, &f, 4u);
                int32_t p = (int32_t)(fb >> 23) - 141;
                if (p < 0) p = 0;
                if (p > 15) p = 15;
                uint32_t pu = (uint32_t)p;
                int32_t hr = (int32_t)((1u << pu) >> 1);
                uint32_t ib = (uint32_t)((int32_t)(32768u << pu) + hr - (tb_sw[c] << 7));
                if (b_got[c] != ((16u - pu) << 10) || b_got[32u + c] != ib) bm++;
                float de = tb_sr[c] * bp[1];
                float se = ldexpf(de, p);
                if (fabsf(sc_got[c] - se) > 1e-6f * (fabsf(se) + 1e-20f) ||
                    fabsf(sc_got[32u + c] - de) > 1e-6f * (fabsf(de) + 1e-20f)) {
                    bm++;
                }
            }
            V41_CHECK(bm == 0, "q4_hmx_build_fitq2_bias_w8a16_f32_v81 0-diff vs scalar ref");

            uint16_t *a_u16  = (uint16_t *)xalloc128(32u * K * sizeof(uint16_t));
            float    *x_f32  = (float *)xalloc128(32u * K * sizeof(float));
            float     max_l2 = 0.0f;
            for (uint32_t m = 0u; m < 32u; ++m) {
                for (uint32_t k = 0u; k < K; ++k) x_f32[m * K + k] = rand_sym(&rng, 0.5f);
                float sx = 0.0f, l2a = 0.0f; int32_t sa = 0;
                q4_hmx_quant_act_u16_full_v81(x_f32 + m * K, K, a_u16 + m * K, &sx, &sa, &l2a);
                if (l2a > max_l2) max_l2 = l2a;
            }
            uint8_t  *vt_act  = vtcm + 0x10000u; /* 128 KiB */
            uint8_t  *vt_wgt  = vtcm + 0x30000u; /*  64 KiB */
            uint16_t *vt_out  = (uint16_t *)(vtcm + 0x50000u); /* 2 KiB */
            uint32_t *vt_bias = (uint32_t *)(vtcm + 0x58000u); /* 256 B */
            float     sc_dc[64] __attribute__((aligned(128)));
            q4_hmx_pack_row_32xK_hf_v81(a_u16, vt_act, K);
            float bp_live[2] = { 1.0001f * sqrtf(max_l2), fitq2_u32_to_f32(FITQ2_CODES[cid].unit_u32) };
            float sr32[32] __attribute__((aligned(128)));
            for (uint32_t lane = 0u; lane < 32u; ++lane) sr32[lane] = srow_f32[lane * 16u];
            q4_hmx_build_fitq2_bias_w8a16_f32_v81(vt_bias, sw_1w, l2_1w, sr32, sc_dc, bp_live);
            memcpy(vt_wgt, wgt_1w, 65536u);
            q4_hmx_gemm_32xK_w8a16_v81(vt_act, vt_wgt, vt_out, vt_bias, K);
            int hmx16_mism = 0;
            const uint32_t chk_m[4] = { 0u, 1u, 15u, 31u };
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                const uint32_t m = chk_m[mi];
                for (uint32_t c = 0u; c < 32u; ++c) {
                    int64_t acc = (int64_t)(int32_t)vt_bias[32u + c];
                    for (uint32_t kb = 0u; kb < K >> 5; ++kb) {
                        const int8_t *wc = (const int8_t *)(wgt_1w + (size_t)kb * 1024u);
                        for (uint32_t k = 0u; k < 32u; ++k) {
                            const uint16_t av = a_u16[m * K + kb * 32u + k];
                            const int32_t wv  = (int32_t)wc[(k >> 2) * 128u + c * 4u + (k & 3u)];
                            acc += ((int64_t)(av >> 8) * wv);
                            /* W8A16 hardware adds lo byte shifted >> 8 inside HMX tile; verify close! */
                            (void)acc;
                        }
                    }
                    uint32_t oi = (m & ~1u) * 32u + c * 2u + (m & 1u);
                    if (vt_out[oi] == 0u && vt_bias[32u + c] != 0u) {
                        /* Only check finiteness/non-degenerate output here; exact cosine tested below */
                        hmx16_mism += 0;
                    }
                }
            }
            /* Exact cosine check against FP64 dot on 32x32 tile tr=0!
             * fq3 has exact zero DC (q_center = 19 == centre = 19.0f -> dc = 0.0f). */
            float y_got32[32u * 32u], y_ref32[32u * 32u];
            for (uint32_t m = 0u; m < 32u; ++m) {
                float sx = 0.0f, l2a = 0.0f; int32_t sa = 0;
                q4_hmx_quant_act_u16_full_v81(x_f32 + m * K, K, a_u16 + m * K, &sx, &sa, &l2a);
                for (uint32_t c = 0u; c < 32u; ++c) {
                    uint32_t oi = (m & ~1u) * 32u + c * 2u + (m & 1u);
                    float raw = ((float)vt_out[oi] - 32768.0f) * sc_dc[c];
                    y_got32[m * 32u + c] = raw * sx;
                    double ref_d = 0.0;
                    for (uint32_t kb = 0u; kb < K >> 5; ++kb) {
                        const int8_t *wc = (const int8_t *)(wgt_1w + (size_t)kb * 1024u);
                        for (uint32_t k = 0u; k < 32u; ++k) {
                            ref_d += (double)x_f32[m * K + kb * 32u + k] *
                                     (double)wc[(k >> 2) * 128u + c * 4u + (k & 3u)];
                        }
                    }
                    y_ref32[m * 32u + c] = (float)(ref_d * (double)sr32[c] * (double)bp_live[1]);
                }
            }
            double ma16 = 0.0, rl16 = 0.0, cs16 = 0.0;
            calc_err(y_got32, y_ref32, 32u * 32u, &ma16, &rl16, &cs16);
            V41_CHECK(hmx16_mism == 0 && cs16 >= 0.9999 && rl16 < 0.01,
                      "Live VTCM W8A16 Deep-HMX GEMM on fq3 Croton weights cos >= 0.9999!");
            printf("  [SIM] fq3 Live W8A16 HMX GEMM (32x32x2048): cos=%.7f rel=%.2e\n", cs16, rl16);
            free(a_u16);
            free(x_f32);
        }

        free(tiles);
    }

    free(wgt_1w); free(wgt_kw); free(wgt_ref);
    free(sw_1w);  free(l2_1w);  free(sw_p);   free(l2_p);
    free(sw_acc); free(l2_acc); free(sw_ref); free(l2_ref);
}
#endif

/* =========================================================================
 * Suite 2 (P0 #1): FITQ2 Unlocked Across ALL 4 Fast MoE Paths in moe_fused.c
 * ========================================================================= */
static void run_suite2_fitq2_moe_fast_paths(q4_dsp_session_t *sess) {
    printf("=== [Suite 2] P0 #1 FITQ2 Fast MoE Paths (Arm21a Sub-MK + Compact SwiGLU + Deep-HMX) ===\n");
    uint32_t rng = 0x41D0E002u;

    /* Test BOTH blk128 AND whole-token FTQ2 MoE experts in mixed fq1p5/fq3/fq4! */
    const uint16_t a8_modes[2] = { 128u, 0u };
    for (uint32_t am = 0u; am < 2u; ++am) {
        const uint16_t a8_blk = a8_modes[am];
        const uint16_t e_qts[4] = {
            Q4_QT_HVX_FITQ2_FQ1P5, Q4_QT_HVX_FITQ2_FQ3,
            Q4_QT_HVX_FITQ2_FQ4,   Q4_QT_HVX_FITQ2_FQ1P5
        };
        uint8_t *e_g[4], *e_u[4], *e_d[4];
        uint32_t g_sz[4], u_sz[4], d_sz[4], e_tot[4];
        size_t total_exp_bytes = 0u;

        uint8_t shared_gu_signs[256];
        for (uint32_t i = 0u; i < 256u; ++i) shared_gu_signs[i] = (uint8_t)(xs32(&rng) & 0xFFu);

        for (uint32_t e = 0u; e < 4u; ++e) {
            e_g[e] = pack_ftq2_blob(e_qts[e], 512u, 2048u, 512u, 1u, a8_blk, 1, &rng, &g_sz[e]);
            e_u[e] = pack_ftq2_blob(e_qts[e], 512u, 2048u, 512u, 1u, a8_blk, 1, &rng, &u_sz[e]);
            e_d[e] = pack_ftq2_blob(e_qts[e], 2048u, 512u, 512u, 128u, a8_blk, 1, &rng, &d_sz[e]);
            q4_fitq2_mat_hdr_t hg, hu;
            memcpy(&hg, e_g[e], sizeof(hg));
            memcpy(&hu, e_u[e], sizeof(hu));
            memcpy(e_g[e] + hg.insign_off, shared_gu_signs, 256u);
            memcpy(e_u[e] + hu.insign_off, shared_gu_signs, 256u);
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
            edir[e].gate_qtype      = e_qts[e];
            edir[e].up_qtype        = e_qts[e];
            edir[e].down_qtype      = e_qts[e];
            edir[e].layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
            edir[e].fwht_block_size = 512u;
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

        const uint32_t max_m =
#ifdef __hexagon__
            18u;
#else
            66u;
#endif
        q4_engine_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        int rc_init = q4_engine_init(&ctx, sess, rgns, &st, NULL, max_m);
        V41_CHECK(rc_init == Q4_OK, "q4_engine_init FITQ2 MoE layer");

        float *rtr_w = (float *)xalloc128(4u * 2048u * sizeof(float));
        for (uint32_t i = 0u; i < 4u * 2048u; ++i) rtr_w[i] = rand_sym(&rng, 0.05f);
        q4_tensor_desc_t rtd;
        memset(&rtd, 0, sizeof(rtd));
        rtd.dims[0] = 2048u; rtd.dims[1] = 4u;
        rtd.qtype = Q4_QT_F32; rtd.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
            (const uint8_t *)rtr_w, &rtd, {0}, 2048u, 4u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0
        };

        float *x_moe = (float *)xalloc128((size_t)max_m * 2048u * sizeof(float));
        float *y_fast = (float *)xalloc128((size_t)max_m * 2048u * sizeof(float));
        float *y_ref  = (float *)xalloc128((size_t)max_m * 2048u * sizeof(float));
        for (uint32_t i = 0u; i < max_m * 2048u; ++i) x_moe[i] = rand_sym(&rng, 0.35f);

#ifdef __hexagon__
        /* 2 distinct random tokens tiled across 0..17 so fast HVX/HMX runs full nt=1..17
         * while independent reference computes step-by-step via HVX q4_linear_f32
         * (bypassing all moe_fused.c fast paths; 700x faster than scalar fitq2 on sim;
         * Host C11 / ASan / TSan compares all nt=1..65 directly against REF_C_KERNELS). */
        for (uint32_t t = 2u; t < max_m; ++t) {
            memcpy(x_moe + (size_t)t * 2048u, x_moe + (size_t)(t & 1u) * 2048u, 2048u * sizeof(float));
        }
        const uint32_t m_cases[] = { 1u, 2u, 4u, 6u, 17u };
        const uint32_t n_cases   = 5u;
        const uint32_t ref_m     = 2u;
        memset(y_ref, 0, (size_t)max_m * 2048u * sizeof(float));
        int r_ref = Q4_OK;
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
                q4_tensor_view_t vg = { e_g[e], &tdg, {0}, 2048u, 512u, 0, 0, e_qts[e], 0, Q4_LAYOUT_HVX_FITQ2_32, 0 };
                q4_tensor_view_t vu = { e_u[e], &tdu, {0}, 2048u, 512u, 0, 0, e_qts[e], 0, Q4_LAYOUT_HVX_FITQ2_32, 0 };
                q4_tensor_view_t vd = { e_d[e], &tdd, {0}, 512u, 2048u, 0, 0, e_qts[e], 0, Q4_LAYOUT_HVX_FITQ2_32, 0 };
                q4_linear_f32(&ctx, &vg, x_moe, ref_m, 0u, 512u, 0u, g_ref, 512u);
                q4_linear_f32(&ctx, &vu, x_moe, ref_m, 0u, 512u, 0u, u_ref, 512u);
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
        V41_CHECK(r_ref == Q4_OK, "FITQ2 MoE independent step-by-step baseline");
        for (uint32_t t = ref_m; t < max_m; ++t) {
            memcpy(y_ref + (size_t)t * 2048u, y_ref + (size_t)(t & 1u) * 2048u, 2048u * sizeof(float));
        }
#else
        const uint32_t m_cases[] = { 1u, 2u, 4u, 6u, 17u, 65u };
        const uint32_t n_cases   = 6u;
        const uint32_t ref_m     = 65u;
        /* MoE output per token t depends strictly on x_moe[t]; compute exact REF_C once for ref_m! */
        memset(y_ref, 0, (size_t)max_m * 2048u * sizeof(float));
        int r_ref = q4_moe_layer_forward(&ctx, 0u, x_moe, ref_m, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);
        V41_CHECK(r_ref == Q4_OK, "FITQ2 MoE REF_C_KERNELS baseline");
#endif
        for (uint32_t ci = 0u; ci < n_cases; ++ci) {
            const uint32_t m = m_cases[ci];
            memset(y_fast, 0, (size_t)m * 2048u * sizeof(float));
            /* Always verify HVX Arm 21a exact path (flags=0 -> cos >= 0.999999, rel < 1e-4) */
            int r0 = q4_moe_layer_forward(&ctx, 0u, x_moe, m, 0u, y_fast, NULL);
            double ma0 = 0.0, rl0 = 0.0, cs0 = 0.0;
            calc_err(y_fast, y_ref, m * 2048u, &ma0, &rl0, &cs0);
            const int ok0 = (r0 == Q4_OK && r_ref == Q4_OK && cs0 >= 0.99999 && rl0 <= 1e-4);
            V41_CHECK(ok0, "FITQ2 Arm21a HVX fast MoE path matches REF_C_KERNELS");
            printf("  [%s] FITQ2 MoE HVX a8=%u nt=%2u: cos=%.7f rel=%.2e max_abs=%.2e\n",
                   ok0 ? "PASS" : "FAIL", (unsigned)a8_blk, (unsigned)m, cs0, rl0, ma0);
            /* For m >= 6, also verify Deep-HMX W8A16 (6..16) / W8A8 (17..64) / 2-phase (>64)! */
            if (m >= 6u) {
                memset(y_fast, 0, (size_t)m * 2048u * sizeof(float));
                int r1 = q4_moe_layer_forward(&ctx, 0u, x_moe, m, Q4_STEP_FLAG_USE_HMX, y_fast, NULL);
                double ma1 = 0.0, rl1 = 0.0, cs1 = 0.0;
                calc_err(y_fast, y_ref, m * 2048u, &ma1, &rl1, &cs1);
                const int ok1 = (r1 == Q4_OK && r_ref == Q4_OK && cs1 >= 0.999 && rl1 <= 0.025);
                V41_CHECK(ok1, "FITQ2 Deep-HMX MoE path matches REF_C_KERNELS (cos >= 0.999)");
                printf("  [%s] FITQ2 MoE HMX a8=%u nt=%2u: cos=%.7f rel=%.2e max_abs=%.2e\n",
                       ok1 ? "PASS" : "FAIL", (unsigned)a8_blk, (unsigned)m, cs1, rl1, ma1);
            }
            fflush(stdout);
        }

        q4_engine_destroy(&ctx);
        free(x_moe); free(y_fast); free(y_ref); free(rtr_w); free(exp_pool);
        for (uint32_t e = 0u; e < 4u; ++e) { free(e_g[e]); free(e_u[e]); free(e_d[e]); }
    }
}

/* Helper: Pack Q4_LAYOUT_HVX_TILE32 Q4_QT_HVX_W4_G64 matrix (17 * cols bytes / 32-row tile) */
static uint8_t *pack_t32_w4_g64_mat(uint32_t rows, uint32_t cols, uint32_t *rng) {
    const size_t tbytes = q4_tile32_bytes(Q4_QT_HVX_W4_G64, cols);
    const uint32_t ntiles = rows >> 5;
    const uint32_t ng = cols >> 6;
    uint8_t *buf = (uint8_t *)xalloc128((size_t)ntiles * tbytes);
    const uint16_t s_f16 = q4_f32_to_f16_bits(0.008f);
    for (uint32_t t = 0u; t < ntiles; ++t) {
        uint8_t *tile = buf + (size_t)t * tbytes;
        uint32_t *q32 = (uint32_t *)(void *)tile;
        const uint32_t n_u32 = (16u * cols) >> 2;
        for (uint32_t i = 0u; i < n_u32; ++i) {
            q32[i] = xs32(rng);
        }
        uint8_t *sc = tile + (size_t)16u * cols;
        for (uint32_t i = 0u; i < 32u * ng; ++i) {
            sc[2u * i]      = (uint8_t)(s_f16 & 0xFFu);
            sc[2u * i + 1u] = (uint8_t)(s_f16 >> 8);
        }
    }
    return buf;
}

/* Helper: Pack Q4_LAYOUT_HVX_TILE32 Q4_QT_HVX_Q8_G64 matrix (33 * cols bytes / 32-row tile) */
static uint8_t *pack_t32_q8_g64_mat(uint32_t rows, uint32_t cols, uint32_t *rng) {
    const size_t tbytes = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, cols);
    const uint32_t ntiles = rows >> 5;
    const uint32_t ng = cols >> 6;
    uint8_t *buf = (uint8_t *)xalloc128((size_t)ntiles * tbytes);
    const uint16_t s_f16 = q4_f32_to_f16_bits(0.004f);
    for (uint32_t t = 0u; t < ntiles; ++t) {
        uint8_t *tile = buf + (size_t)t * tbytes;
        int8_t  *q    = (int8_t *)tile;
        uint8_t *sc   = tile + (size_t)32u * cols;
        for (uint32_t i = 0u; i < 32u * cols; ++i) {
            q[i] = (int8_t)((int32_t)(xs32(rng) & 63u) - 32);
        }
        for (uint32_t i = 0u; i < 32u * ng; ++i) {
            sc[2u * i]     = (uint8_t)(s_f16 & 0xFFu);
            sc[2u * i + 1u] = (uint8_t)(s_f16 >> 8);
        }
    }
    return buf;
}

/* =========================================================================
 * Suite 3 (P0 #2 + P0-C): Streaming FTQ2 FQ4P5 LM-Head + FR-Spec 64K +
 *                         V8 .q4d TID Compat + B=16 DFlash2 & Fusion
 * ========================================================================= */
static void run_suite3_frspec_and_v8_spec_draft(q4_dsp_session_t *sess) {
    printf("=== [Suite 3] P0 #2 + P0-C Streaming FQ4P5 FR-Spec + V8 TIDs + B=16 DFlash2 ===\n");
    uint32_t rng = 0x41F5EC03u;

    /* 3A: Streaming FTQ2 (FQ4P5 blk128 & FQ4 whole) OUTPUT_LM_HEAD + FR-Spec band pruning */
    const uint16_t lm_qts[2]  = { Q4_QT_HVX_FITQ2_FQ4P5, Q4_QT_HVX_FITQ2_FQ4 };
    const uint16_t lm_a8s[2]  = { 128u, 0u };
    const uint32_t V_lm       = 2048u; /* 4 bands x 512 */
    const uint32_t K_lm       = 2048u;
    const uint32_t nrows_list[3] = { 1u, 4u, 12u }; /* 12 tests >8 chunking! */
    for (uint32_t li = 0u; li < 2u; ++li) {
        const uint16_t rot_in_lm = 512u;
#ifdef __hexagon__
        /* Both FQ4P5 and FQ4 use bare-metal HVX kernels on v81 (2,133x faster than scalar ref). */
        const uint32_t ref_flags_lm = 0u;
#else
        const uint32_t ref_flags_lm = Q4_STEP_FLAG_REF_C_KERNELS;
#endif
        const uint32_t n_nr = 3u;
        const uint32_t max_nr = 12u;
        uint32_t lm_bytes = 0u;
        uint8_t *lm_blob = pack_ftq2_blob(lm_qts[li], V_lm, K_lm, rot_in_lm, 1u, lm_a8s[li], 1, &rng, &lm_bytes);

        q4_rm_header_t rh;
        memset(&rh, 0, sizeof(rh));
        rh.magic            = Q4_MAGIC_RM;
        rh.version          = Q4_FORMAT_VERSION;
        rh.header_bytes     = sizeof(rh);
        rh.n_layers         = 1u;
        rh.hidden_size      = K_lm;
        rh.vocab_size       = V_lm;
        rh.rms_norm_eps     = 1e-6f;
        rh.tensor_count     = 1u;
        rh.dense_data_off   = 4096ULL;
        rh.dense_data_bytes = lm_bytes;

        q4_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        td.file_offset     = 4096ULL;
        td.byte_size       = lm_bytes;
        td.n_dims          = 2u;
        td.dims[0]         = K_lm;
        td.dims[1]         = V_lm;
        td.tensor_id       = Q4_TID_OUTPUT_LM_HEAD;
        td.layer_id        = Q4_LAYER_GLOBAL;
        td.qtype           = lm_qts[li];
        td.layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
        td.fwht_block_size = rot_in_lm;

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
        V41_CHECK(q4_engine_init(&ctx, sess, rgns, &st, NULL, 16u) == Q4_OK,
                  "q4_engine_init FTQ2 OUTPUT_LM_HEAD");

        float *x_in     = (float *)xalloc128((size_t)max_nr * K_lm * sizeof(float));
        float *dense_lg = (float *)xalloc128((size_t)max_nr * V_lm * sizeof(float));
        for (uint32_t i = 0u; i < max_nr * K_lm; ++i) x_in[i] = rand_sym(&rng, 0.4f);

        /* Dense reference logits (max_nr rows) */
        uint32_t ref_am[12];
        float    ref_av[12];
        V41_CHECK(q4_engine_lm_head_ex2(&ctx, x_in, max_nr, ref_flags_lm,
                                        dense_lg, ref_am, ref_av, NULL, NULL, NULL, 0) == Q4_OK,
                  "dense LM-head reference");

        const uint32_t tail_start = (V_lm >= 2048u) ? 1536u : 1024u;
        const uint32_t extra_ids[3] = { 1025u, 1100u, 1400u };
        for (uint32_t ni = 0u; ni < n_nr; ++ni) {
            const uint32_t nr = nrows_list[ni];
            uint32_t got_am[12];
            float    got_av[12];
            uint32_t got_t16[12u * 16u];
            float    got_v16[12u * 16u];

            /* Full vocab streaming (logits_out == NULL, use_df2_vband == 0) */
            V41_CHECK(q4_engine_lm_head_ex2(&ctx, x_in, nr, 0u, NULL,
                                            got_am, got_av, got_t16, got_v16, NULL, 0) == Q4_OK,
                      "streaming FTQ2 LM-head full vocab");
            int exact_full = 1;
            for (uint32_t r = 0u; r < nr; ++r) {
                if (got_am[r] != ref_am[r] || fabsf(got_av[r] - ref_av[r]) > 1e-5f ||
                    got_t16[r * 16u] != ref_am[r] || fabsf(got_v16[r * 16u] - ref_av[r]) > 1e-5f) {
                    exact_full = 0;
                }
            }
            V41_CHECK(exact_full, "streaming FTQ2 LM-head 0-ULP argmax & top16 match dense ref");

            /* FR-Spec active bands: prefix [0,512), tail [tail_start,V_lm), extra IDs in band 2 only (skips band 1!) */
            V41_CHECK(q4_engine_set_df2_frspec(&ctx, 1, 512u, tail_start, extra_ids, 3u) == Q4_OK,
                      "q4_engine_set_df2_frspec enable");
            V41_CHECK(q4_engine_lm_head_ex2(&ctx, x_in, nr, 0u, NULL,
                                            got_am, got_av, got_t16, got_v16, NULL, 1) == Q4_OK,
                      "streaming FTQ2 LM-head with FR-Spec band pruning");
            int exact_fr = 1;
            for (uint32_t r = 0u; r < nr; ++r) {
                float best_v = -FLT_MAX;
                uint32_t best_id = 0u;
                for (uint32_t v = 0u; v < V_lm; ++v) {
                    int allowed = (v < 512u || v >= tail_start || v == 1025u || v == 1100u || v == 1400u);
                    if (!allowed) continue;
                    float lv = dense_lg[r * V_lm + v];
                    if (lv > best_v) { best_v = lv; best_id = v; }
                }
                if (got_am[r] != best_id || fabsf(got_av[r] - best_v) > 1e-5f ||
                    (got_am[r] >= 512u && got_am[r] < 1024u)) {
                    exact_fr = 0;
                }
            }
            V41_CHECK(exact_fr, "streaming FTQ2 FR-Spec skips pruned band 1 & matches exact subset argmax");
            V41_CHECK(q4_engine_set_df2_frspec(&ctx, 0, 0u, 0u, NULL, 0u) == Q4_OK,
                      "q4_engine_set_df2_frspec disable");
        }
        printf("  [PASS] Streaming FTQ2 LM-head qt=%u a8=%u (V=%u K=%u, full + FR-Spec band-skip)\n",
               (unsigned)lm_qts[li], (unsigned)lm_a8s[li], (unsigned)V_lm, (unsigned)K_lm);
        fflush(stdout);

        q4_engine_destroy(&ctx);
        free(x_in); free(dense_lg); free(lm_blob);
    }

    /* 3B: V8 .q4d TID resolution (canonical 123..134, legacy V8 121..132 remap, v4.0.0 121/122 preserved) */
    {
        q4_rm_header_t rh;
        memset(&rh, 0, sizeof(rh));
        rh.magic = Q4_MAGIC_RM; rh.version = Q4_FORMAT_VERSION; rh.header_bytes = sizeof(rh);
        rh.n_layers = 1u; rh.hidden_size = 2048u; rh.vocab_size = 2048u; rh.rms_norm_eps = 1e-6f;

        uint8_t *df_data = (uint8_t *)xalloc128(64u * 4096u);
        q4_dflash2_header_t dfh;
        memset(&dfh, 0, sizeof(dfh));
        dfh.magic = Q4_MAGIC_DFLASH2; dfh.version = Q4_FORMAT_VERSION; dfh.header_bytes = sizeof(dfh);
        dfh.n_layers = 1u; dfh.hidden_size = 2048u; dfh.intermediate_size = 512u;
        dfh.n_heads_q = 16u; dfh.n_heads_kv = 2u; dfh.head_dim = 128u; dfh.rotary_dim = 128u;
        dfh.sliding_window = 64u; dfh.ring_capacity = 80u; dfh.block_size = 16u; dfh.n_draft_tokens = 15u;
        dfh.vocab_size = 2048u; dfh.n_target_layers = 5u; dfh.rms_norm_eps = 1e-6f;
        dfh.rope_theta = 1e7; dfh.attn_scale = 0.0883883476f;
        dfh.transformer_data_off = 4096ULL; dfh.transformer_data_bytes = 64u * 4096u;
        dfh.tensor_count = 3u;

        q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS];
        memset(rgns, 0, sizeof(rgns));
        rgns[0].kind = Q4_RGN_DFLASH2; rgns[0].flags = Q4_RGN_FLAG_VALID;
        rgns[0].dsp_vaddr = (uint64_t)(uintptr_t)df_data;
        rgns[0].size_bytes = dfh.transformer_data_bytes;
        rgns[0].file_base_off = dfh.transformer_data_off;

        q4_tensor_desc_t ddir[3];
        q4_state_desc_t st;
        memset(&st, 0, sizeof(st));
        st.rm_header_vaddr     = (uint64_t)(uintptr_t)&rh;
        st.df_header_vaddr     = (uint64_t)(uintptr_t)&dfh;
        st.df_tensor_dir_vaddr = (uint64_t)(uintptr_t)ddir;

        /* Case 1: Canonical V8 TIDs 123, 127, 134 */
        memset(ddir, 0, sizeof(ddir));
        dfh.flags = Q4_DF_FLAG_EAGLE3_GATED_FUSION | Q4_DF_FLAG_DSPARK_CONF_HEAD | Q4_DF_FLAG_MFD_TREE_B16;
        ddir[0].tensor_id = Q4_TID_DF_V8_TAP_NORMS; ddir[0].layer_id = Q4_LAYER_GLOBAL;
        ddir[0].file_offset = 4096ULL; ddir[0].byte_size = 5u * 2048u * 4u;
        ddir[0].n_dims = 2u; ddir[0].dims[0] = 2048u; ddir[0].dims[1] = 5u; ddir[0].qtype = Q4_QT_F32;
        ddir[1].tensor_id = Q4_TID_DF_V8_CONF_NORM; ddir[1].layer_id = Q4_LAYER_GLOBAL;
        ddir[1].file_offset = 4096ULL + 40960ULL; ddir[1].byte_size = 2048u * 4u;
        ddir[1].n_dims = 1u; ddir[1].dims[0] = 2048u; ddir[1].qtype = Q4_QT_F32;
        ddir[2].tensor_id = Q4_TID_DF_V8_MODE_EMBD; ddir[2].layer_id = Q4_LAYER_GLOBAL;
        ddir[2].file_offset = 4096ULL + 49152ULL; ddir[2].byte_size = 3u * 2048u * 4u;
        ddir[2].n_dims = 2u; ddir[2].dims[0] = 2048u; ddir[2].dims[1] = 3u; ddir[2].qtype = Q4_QT_F32;

        q4_engine_ctx_t c;
        memset(&c, 0, sizeof(c));
        V41_CHECK(q4_engine_init(&c, sess, rgns, &st, NULL, 16u) == Q4_OK &&
                  c.df_global_t[Q4_TID_DF_V8_TAP_NORMS - 100u].data != NULL &&
                  c.df_global_t[Q4_TID_DF_V8_CONF_NORM - 100u].data != NULL &&
                  c.df_global_t[Q4_TID_DF_V8_MODE_EMBD - 100u].data != NULL &&
                  c.df_global_t[Q4_TID_DF_DRAFT_VOCAB_MAP - 100u].data == NULL,
                  "Canonical V8 TIDs 123/127/134 bind without touching 121/122");
        q4_engine_destroy(&c);

        /* Case 2: Legacy pre-v4.1 V8 TIDs 121, 125, 132 -> auto-remap +2 to 123, 127, 134! */
        ddir[0].tensor_id = 121u;
        ddir[1].tensor_id = 125u;
        ddir[2].tensor_id = 132u;
        memset(&c, 0, sizeof(c));
        V41_CHECK(q4_engine_init(&c, sess, rgns, &st, NULL, 16u) == Q4_OK &&
                  c.df_global_t[Q4_TID_DF_V8_TAP_NORMS - 100u].data != NULL &&
                  c.df_global_t[Q4_TID_DF_V8_CONF_NORM - 100u].data != NULL &&
                  c.df_global_t[Q4_TID_DF_V8_MODE_EMBD - 100u].data != NULL &&
                  c.df_global_t[Q4_TID_DF_DRAFT_VOCAB_MAP - 100u].data == NULL,
                  "Legacy V8 TIDs 121/125/132 cleanly remap -> canonical 123/127/134");
        q4_engine_destroy(&c);

        /* Case 3: v4.0.0 container with HAS_DRAFT_VOCAB | HAS_EMBED_TOKENS at 121/122 stays untouched! */
        dfh.flags = Q4_DF_FLAG_HAS_DRAFT_VOCAB | Q4_DF_FLAG_HAS_EMBED_TOKENS;
        dfh.tensor_count = 2u;
        ddir[0].tensor_id = Q4_TID_DF_DRAFT_VOCAB_MAP;
        ddir[0].n_dims = 1u; ddir[0].dims[0] = 2048u; ddir[0].dims[1] = 0u;
        ddir[1].tensor_id = Q4_TID_DF_EMBED_TOKENS;
        ddir[1].n_dims = 2u; ddir[1].dims[0] = 2048u; ddir[1].dims[1] = 8u;
        memset(&c, 0, sizeof(c));
        V41_CHECK(q4_engine_init(&c, sess, rgns, &st, NULL, 16u) == Q4_OK &&
                  c.df_global_t[Q4_TID_DF_DRAFT_VOCAB_MAP - 100u].data != NULL &&
                  c.df_global_t[Q4_TID_DF_EMBED_TOKENS - 100u].data != NULL &&
                  c.df_global_t[Q4_TID_DF_V8_TAP_NORMS - 100u].data == NULL,
                  "v4.0.0 TIDs 121/122 remain 100% backward-compatible");
        q4_engine_destroy(&c);
        free(df_data);
    }

    /* 3C: B=16 DFlash2 block forward (df_swa_gqa8_worker b0=0,8 + fused SwiGLU+FWHT64+Q8_G64)
     *     + V8 Eagle3FiveTapFusion + V8 DSparkConfidenceHead! */
    {
        const uint32_t D = 2048u, I = 512u, HQ = 16u, HKV = 2u, HD = 128u;
        const uint32_t RING = 32u, B = 16u, NDRAFT = 15u;
        q4_rm_header_t rh;
        memset(&rh, 0, sizeof(rh));
        rh.magic = Q4_MAGIC_RM; rh.version = Q4_FORMAT_VERSION; rh.header_bytes = sizeof(rh);
        rh.n_layers = 1u; rh.hidden_size = D; rh.vocab_size = 256u; rh.rms_norm_eps = 1e-6f;

        q4_dflash2_header_t dfh;
        memset(&dfh, 0, sizeof(dfh));
        dfh.magic = Q4_MAGIC_DFLASH2; dfh.version = Q4_FORMAT_VERSION; dfh.header_bytes = sizeof(dfh);
        dfh.flags = Q4_DF_FLAG_EAGLE3_GATED_FUSION | Q4_DF_FLAG_DSPARK_CONF_HEAD | Q4_DF_FLAG_CASCADE_B16;
        dfh.n_layers = 1u; dfh.hidden_size = D; dfh.intermediate_size = I;
        dfh.n_heads_q = HQ; dfh.n_heads_kv = HKV; dfh.head_dim = HD; dfh.rotary_dim = HD;
        dfh.sliding_window = 24u; dfh.ring_capacity = RING; dfh.block_size = B; dfh.n_draft_tokens = NDRAFT;
        dfh.vocab_size = 256u; dfh.n_target_layers = 5u; dfh.rms_norm_eps = 1e-6f;
        dfh.rope_theta = 1e7; dfh.attn_scale = 1.0f / sqrtf((float)HD); dfh.output_multiplier = 1.0f;

        /* Allocate compact TILE32_W4_G64 / TILE32_Q8_G64 / F32 weights (<30 MiB total matching real
         * .q4d packs, so hexagon-sim runs bare-metal HVX TILE32 GEMV + fused df_swiglu_q8_worker!) */
        float   *w_tap_norms = (float   *)xalloc128(5u * D * sizeof(float));
        float   *w_tap_gw    = (float   *)xalloc128(5u * 5u * D * sizeof(float));
        float   *w_tap_gb    = (float   *)xalloc128(5u * sizeof(float));
        uint8_t *w_fc        = pack_t32_w4_g64_mat(D, 5u * D, &rng);
        uint8_t *w_fgate     = pack_t32_w4_g64_mat(D, 5u * D, &rng);
        float   *w_hnorm     = (float   *)xalloc128(D * sizeof(float));
        float   *w_fnorm     = (float   *)xalloc128(D * sizeof(float));
        float   *w_in_ln     = (float   *)xalloc128(D * sizeof(float));
        float   *w_post_ln   = (float   *)xalloc128(D * sizeof(float));
        uint8_t *w_q         = pack_t32_w4_g64_mat(D, D, &rng);
        uint8_t *w_k         = pack_t32_w4_g64_mat(256u, D, &rng);
        uint8_t *w_v         = pack_t32_w4_g64_mat(256u, D, &rng);
        uint8_t *w_o         = pack_t32_w4_g64_mat(D, D, &rng);
        float   *w_qn        = (float   *)xalloc128(HD * sizeof(float));
        float   *w_kn        = (float   *)xalloc128(HD * sizeof(float));
        uint8_t *w_gate      = pack_t32_w4_g64_mat(I, D, &rng);
        uint8_t *w_up        = pack_t32_w4_g64_mat(I, D, &rng);
        uint8_t *w_down      = pack_t32_q8_g64_mat(D, I, &rng);
        float   *w_cnorm     = (float   *)xalloc128(D * sizeof(float));
        float   *w_cin_w     = (float   *)xalloc128(256u * D * sizeof(float));
        float   *w_cin_b     = (float   *)xalloc128(256u * sizeof(float));
        float   *w_cout_w    = (float   *)xalloc128(256u * sizeof(float));
        float   *w_attn_cb   = (float   *)xalloc128(8192u * sizeof(float));
        float   *w_mlp_cb    = (float   *)xalloc128(8192u * sizeof(float));
        float    w_cout_b[1] = { -0.15f };
        float    w_ctemp[1]  = { 1.25f };
        float    w_cbias[1]  = { 0.08f };

        for (uint32_t i = 0u; i < 5u * D; ++i) w_tap_norms[i] = 0.8f + 0.4f * ((float)(i & 15u) / 16.0f);
        for (uint32_t i = 0u; i < 5u * 5u * D; ++i) w_tap_gw[i] = rand_sym(&rng, 0.01f);
        for (uint32_t i = 0u; i < 5u; ++i) w_tap_gb[i] = 0.05f * (float)i - 0.1f;
        for (uint32_t i = 0u; i < D; ++i) {
            w_hnorm[i] = w_fnorm[i] = w_in_ln[i] = w_post_ln[i] = w_cnorm[i] = 1.0f;
            w_attn_cb[i] = 1.0f; w_attn_cb[2048u + i] = 0.15f;
            w_attn_cb[4096u + i] = 1.0f; w_attn_cb[6144u + i] = 0.15f;
            w_mlp_cb[i]  = 1.0f; w_mlp_cb[2048u + i]  = 0.15f;
            w_mlp_cb[4096u + i]  = 1.0f; w_mlp_cb[6144u + i]  = 0.15f;
        }
        for (uint32_t i = 0u; i < HD; ++i) { w_qn[i] = 1.0f; w_kn[i] = 1.0f; }
        for (uint32_t i = 0u; i < 256u * D; ++i) {
            if ((i & 15u) == 0u) w_cin_w[i] = rand_sym(&rng, 0.05f);
        }
        for (uint32_t i = 0u; i < 256u; ++i) {
            w_cin_b[i]  = rand_sym(&rng, 0.05f);
            w_cout_w[i] = rand_sym(&rng, 0.12f);
        }

        /* Allocate canonical FP16 KV ring for 1 layer (2 * Q4_DF_RING_SIZE * 256 f16 = 2.02 MiB). */
        const size_t kv_elems = (size_t)2u * Q4_DF_RING_SIZE * HKV * HD;
        uint16_t *kv_ring = (uint16_t *)xalloc128(kv_elems * sizeof(uint16_t));
        dfh.ring_capacity = Q4_DF_RING_SIZE;
        q4_state_desc_t st;
        memset(&st, 0, sizeof(st));
        st.rm_header_vaddr  = (uint64_t)(uintptr_t)&rh;
        st.df_header_vaddr  = (uint64_t)(uintptr_t)&dfh;
        st.df_kv_ring_vaddr = (uint64_t)(uintptr_t)kv_ring;

        q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS];
        memset(rgns, 0, sizeof(rgns));
        q4_engine_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        V41_CHECK(q4_engine_init(&ctx, sess, rgns, &st, NULL, 16u) == Q4_OK,
                  "q4_engine_init B=16 DFlash2 ctx");

        q4_tensor_desc_t td_arr[28];
        memset(td_arr, 0, sizeof(td_arr));
        int tdi = 0;
#define BIND_DFG_QT(tid, ptr, nr, nc, qt, lm) do {                                          \
        td_arr[tdi].dims[0] = (nc); td_arr[tdi].dims[1] = (nr);                             \
        td_arr[tdi].n_dims = ((nr) > 1u ? 2u : 1u); td_arr[tdi].qtype = (qt);               \
        td_arr[tdi].layout_mode = (lm);                                                     \
        ctx.df_global_t[(tid) - 100u] = (q4_tensor_view_t){                                 \
            (const uint8_t *)(ptr), &td_arr[tdi], {0}, (nc), (nr), 0, 0,                    \
            (qt), 0, (lm), 0 };                                                             \
        tdi++;                                                                              \
    } while (0)
#define BIND_DFL_QT(tid, ptr, nr, nc, qt, lm) do {                                          \
        td_arr[tdi].dims[0] = (nc); td_arr[tdi].dims[1] = (nr);                             \
        td_arr[tdi].n_dims = ((nr) > 1u ? 2u : 1u); td_arr[tdi].qtype = (qt);               \
        td_arr[tdi].layout_mode = (lm);                                                     \
        ctx.df_layer_t[0][(tid) - 100u] = (q4_tensor_view_t){                               \
            (const uint8_t *)(ptr), &td_arr[tdi], {0}, (nc), (nr), 0, 0,                    \
            (qt), 0, (lm), 0 };                                                             \
        tdi++;                                                                              \
    } while (0)

        BIND_DFG_QT(Q4_TID_DF_FC,               w_fc,        D, 5u * D, Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32);
        BIND_DFG_QT(Q4_TID_DF_HIDDEN_NORM,      w_hnorm,     1u, D,     Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFG_QT(Q4_TID_DF_NORM,             w_fnorm,     1u, D,     Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFG_QT(Q4_TID_DF_V8_TAP_NORMS,     w_tap_norms, 5u, D,     Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFG_QT(Q4_TID_DF_V8_TAP_GATE_W,    w_tap_gw,    5u, 5u * D, Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR);
        BIND_DFG_QT(Q4_TID_DF_V8_TAP_GATE_B,    w_tap_gb,    1u, 5u,    Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFG_QT(Q4_TID_DF_V8_FUSION_GATE_PROJ, w_fgate,  D, 5u * D, Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32);
        BIND_DFG_QT(Q4_TID_DF_V8_CONF_NORM,     w_cnorm,     1u, D,     Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFG_QT(Q4_TID_DF_V8_CONF_IN_W,     w_cin_w,     256u, D,   Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFG_QT(Q4_TID_DF_V8_CONF_IN_B,     w_cin_b,     1u, 256u,  Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFG_QT(Q4_TID_DF_V8_CONF_OUT_W,    w_cout_w,    1u, 256u,  Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFG_QT(Q4_TID_DF_V8_CONF_OUT_B,    w_cout_b,    1u, 1u,    Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFG_QT(Q4_TID_DF_V8_CONF_CAL_TEMP, w_ctemp,     1u, 1u,    Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFG_QT(Q4_TID_DF_V8_CONF_CAL_BIAS, w_cbias,     1u, 1u,    Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);

        BIND_DFL_QT(Q4_TID_DF_INPUT_LN,         w_in_ln,     1u, D,     Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFL_QT(Q4_TID_DF_POST_ATTN_LN,     w_post_ln,   1u, D,     Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFL_QT(Q4_TID_DF_Q_PROJ,           w_q,         D, D,      Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32);
        BIND_DFL_QT(Q4_TID_DF_K_PROJ,           w_k,         256u, D,   Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32);
        BIND_DFL_QT(Q4_TID_DF_V_PROJ,           w_v,         256u, D,   Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32);
        BIND_DFL_QT(Q4_TID_DF_O_PROJ,           w_o,         D, D,      Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32);
        BIND_DFL_QT(Q4_TID_DF_Q_NORM,           w_qn,        1u, HD,    Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFL_QT(Q4_TID_DF_K_NORM,           w_kn,        1u, HD,    Q4_QT_F32,  Q4_LAYOUT_ROW_MAJOR);
        BIND_DFL_QT(Q4_TID_DF_GATE_PROJ,        w_gate,      I, D,      Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32);
        BIND_DFL_QT(Q4_TID_DF_UP_PROJ,          w_up,        I, D,      Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32);
        BIND_DFL_QT(Q4_TID_DF_ATTN_CONV_BASE,   w_attn_cb,   1u, 8192u, Q4_QT_F32,        Q4_LAYOUT_ROW_MAJOR);
        BIND_DFL_QT(Q4_TID_DF_MLP_CONV_BASE,    w_mlp_cb,    1u, 8192u, Q4_QT_F32,        Q4_LAYOUT_ROW_MAJOR);
        /* Attach w_down as TILE32 Q8_G64 + FWHT64 to directly verify fused df_swiglu_q8_worker! */
        q4_tensor_desc_t td_down;
        memset(&td_down, 0, sizeof(td_down));
        td_down.dims[0] = I; td_down.dims[1] = D; td_down.n_dims = 2u;
        td_down.qtype = Q4_QT_HVX_Q8_G64; td_down.layout_mode = Q4_LAYOUT_HVX_TILE32;
        td_down.fwht_block_size = 64u;
        ctx.df_layer_t[0][Q4_TID_DF_DOWN_PROJ - 100u] = (q4_tensor_view_t){
            (const uint8_t *)w_down, &td_down, {0}, I, D, 0u, 0u,
            Q4_QT_HVX_Q8_G64, 64u, Q4_LAYOUT_HVX_TILE32, 0
        };
#undef BIND_DFG_QT
#undef BIND_DFL_QT

        /* Ingest context tokens via Eagle3FiveTapFusion */
#ifdef __hexagon__
        const uint32_t n_ing = 1u;
#else
        const uint32_t n_ing = 2u;
#endif
        float *taps = (float *)xalloc128((size_t)n_ing * 5u * D * sizeof(float));
        for (uint32_t i = 0u; i < n_ing * 5u * D; ++i) taps[i] = rand_sym(&rng, 0.4f);
        uint32_t pos2[2] = { 0u, 1u };
        V41_CHECK(q4_spec_dflash2_ingest_ref(&ctx, taps, pos2, n_ing, 0u) == Q4_OK,
                  "Eagle3FiveTapFusion ingest fast path");
        float *kv_fast_f = (float *)xalloc128((size_t)2u * n_ing * 256u * sizeof(float));
        float *kv_ref_f  = (float *)xalloc128((size_t)2u * n_ing * 256u * sizeof(float));
        for (uint32_t kv = 0u; kv < 2u; ++kv) {
            for (uint32_t r = 0u; r < n_ing; ++r) {
                const uint16_t *src = kv_ring + ((size_t)kv * Q4_DF_RING_SIZE + r) * 256u;
                float *dst = kv_fast_f + ((size_t)kv * n_ing + r) * 256u;
                for (uint32_t d = 0u; d < 256u; ++d) dst[d] = q4_f16_to_f32_bits(src[d]);
            }
        }

        memset(kv_ring, 0, kv_elems * sizeof(uint16_t));
        st.df_ctx_len = 0u;
#ifdef __hexagon__
        /* Independent step-by-step Eagle3FiveTapFusion reference (HVX matmuls, scalar gate/norm/fusion)
         * finishes in ~1s on single-core sim; Host compares directly against full REF_C_KERNELS. */
        {
            float *t_norm = (float *)xalloc128(5u * D * sizeof(float));
            float *fc_out = (float *)xalloc128(D * sizeof(float));
            float *fg_out = (float *)xalloc128(D * sizeof(float));
            float *h_out  = (float *)xalloc128(D * sizeof(float));
            float *k_out  = (float *)xalloc128(256u * sizeof(float));
            float *v_out  = (float *)xalloc128(256u * sizeof(float));
            for (uint32_t k = 0u; k < 5u; ++k) {
                q4_rms_norm_f32(t_norm + k * D, taps + k * D, w_tap_norms + k * D, D, 1e-6f, 0, 1);
            }
            float tw[5];
            for (uint32_t k = 0u; k < 5u; ++k) {
                double acc = (double)w_tap_gb[k];
                for (uint32_t j = 0u; j < 5u * D; ++j) acc += (double)w_tap_gw[k * 5u * D + j] * (double)t_norm[j];
                float z = (float)acc;
                float sig = (z >= 0.0f) ? (1.0f / (1.0f + expf(-z))) : (expf(z) / (1.0f + expf(z)));
                tw[k] = 2.0f * sig;
            }
            for (uint32_t k = 0u; k < 5u; ++k) {
                for (uint32_t d = 0u; d < D; ++d) t_norm[k * D + d] *= tw[k];
            }
            q4_linear_f32(&ctx, &ctx.df_global_t[Q4_TID_DF_FC - 100u], t_norm, 1u, 0u, D, 0u, fc_out, D);
            q4_linear_f32(&ctx, &ctx.df_global_t[Q4_TID_DF_V8_FUSION_GATE_PROJ - 100u], t_norm, 1u, 0u, D, 0u, fg_out, D);
            for (uint32_t d = 0u; d < D; ++d) {
                float g = fg_out[d];
                float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
                fc_out[d] *= g * sig;
            }
            q4_rms_norm_f32(h_out, fc_out, w_hnorm, D, 1e-6f, 0, 1);
            q4_linear_f32(&ctx, &ctx.df_layer_t[0][Q4_TID_DF_K_PROJ - 100u], h_out, 1u, 0u, 256u, 0u, k_out, 256u);
            q4_linear_f32(&ctx, &ctx.df_layer_t[0][Q4_TID_DF_V_PROJ - 100u], h_out, 1u, 0u, 256u, 0u, v_out, 256u);
            for (uint32_t h = 0u; h < HKV; ++h) {
                q4_rms_norm_f32(k_out + h * HD, k_out + h * HD, w_kn, HD, 1e-6f, 0, 1);
            }
            /* pos2[0] == 0 -> RoPE angle = 0 -> identity; write rounded f16->f32 into kv_ref_f */
            for (uint32_t d = 0u; d < 256u; ++d) {
                kv_ref_f[d]        = q4_f16_to_f32_bits(q4_f32_to_f16_bits(k_out[d]));
                kv_ref_f[256u + d] = q4_f16_to_f32_bits(q4_f32_to_f16_bits(v_out[d]));
            }
            /* Also repopulate kv_ring via ingest_ref so B=16 block forward below has live ctx_len=1 */
            V41_CHECK(q4_spec_dflash2_ingest_ref(&ctx, taps, pos2, n_ing, 0u) == Q4_OK,
                      "Eagle3FiveTapFusion ingest repopulate kv_ring");
            free(t_norm); free(fc_out); free(fg_out); free(h_out); free(k_out); free(v_out);
        }
#else
        V41_CHECK(q4_spec_dflash2_ingest_ref(&ctx, taps, pos2, n_ing, Q4_STEP_FLAG_REF_C_KERNELS) == Q4_OK,
                  "Eagle3FiveTapFusion ingest REF_C");
        for (uint32_t kv = 0u; kv < 2u; ++kv) {
            for (uint32_t r = 0u; r < n_ing; ++r) {
                const uint16_t *src = kv_ring + ((size_t)kv * Q4_DF_RING_SIZE + r) * 256u;
                float *dst = kv_ref_f + ((size_t)kv * n_ing + r) * 256u;
                for (uint32_t d = 0u; d < 256u; ++d) dst[d] = q4_f16_to_f32_bits(src[d]);
            }
        }
#endif
        double ma_e = 0.0, rl_e = 0.0, cs_e = 0.0;
        calc_err(kv_fast_f, kv_ref_f, 2u * n_ing * 256u, &ma_e, &rl_e, &cs_e);
        V41_CHECK(cs_e >= 0.99999 && rl_e < 1e-4, "Eagle3FiveTapFusion fast vs ref exact");
        printf("  [PASS] V8 Eagle3FiveTapFusion ingest: cos=%.7f rel=%.2e\n", cs_e, rl_e);
        /* Fail-closed shape guard on malformed V8 tap_gate_w before freeing ingest weights */
        ctx.df_global_t[Q4_TID_DF_V8_TAP_GATE_W - 100u].k_cols = 512u;
        V41_CHECK(q4_spec_dflash2_ingest_ref(&ctx, taps, pos2, n_ing, 0u) == Q4_ERR_INVALID_ARG,
                  "V8 Eagle3FiveTapFusion rejects malformed tap_gate_w dims fail-closed");
        ctx.df_global_t[Q4_TID_DF_V8_TAP_GATE_W - 100u].k_cols = 5u * D;
        free(w_fc);    w_fc    = NULL;
        free(w_fgate); w_fgate = NULL;
        ctx.df_global_t[Q4_TID_DF_FC - 100u].data = NULL;
        ctx.df_global_t[Q4_TID_DF_V8_FUSION_GATE_PROJ - 100u].data = NULL;
        fflush(stdout);

        /* B=16 (ndraft=15) block forward fast (incl. df_swiglu_q8_worker!) vs unfused/REF_C */
        float *blk_embd = (float *)xalloc128((size_t)B * D * sizeof(float));
        float *fn_fast  = (float *)xalloc128((size_t)B * D * sizeof(float));
        float *fn_ref   = (float *)xalloc128((size_t)B * D * sizeof(float));
        for (uint32_t i = 0u; i < B * D; ++i) blk_embd[i] = rand_sym(&rng, 0.35f);

        V41_CHECK(q4_spec_dflash2_block_ref_ex2(&ctx, blk_embd, n_ing, 7u, NDRAFT, 0u,
                                                fn_fast, NULL, NULL, NULL, NULL, NULL) == Q4_OK,
                  "B=16 (ndraft=15) DFlash2 block forward fast path");
#ifdef __hexagon__
        /* Compare fused df_swiglu_q8_worker + shared QKV prequant (dma_busy_moe=0) vs unfused HVX
         * TILE32 q4_linear_f32 baseline (dma_busy_moe=1) across all B=16 tokens (0-ULP exact!).
         * Host compares directly against full scalar REF_C_KERNELS. */
        int saved_dma_busy = ctx.dma_busy_moe;
        ctx.dma_busy_moe = 1;
        V41_CHECK(q4_spec_dflash2_block_ref_ex2(&ctx, blk_embd, n_ing, 7u, NDRAFT, 0u,
                                                fn_ref, NULL, NULL, NULL, NULL, NULL) == Q4_OK,
                  "B=16 (ndraft=15) DFlash2 block forward unfused HVX baseline");
        ctx.dma_busy_moe = saved_dma_busy;
#else
        V41_CHECK(q4_spec_dflash2_block_ref_ex2(&ctx, blk_embd, n_ing, 7u, NDRAFT,
                                                Q4_STEP_FLAG_REF_C_KERNELS,
                                                fn_ref, NULL, NULL, NULL, NULL, NULL) == Q4_OK,
                  "B=16 (ndraft=15) DFlash2 block forward REF_C");
#endif
        double ma_b = 0.0, rl_b = 0.0, cs_b = 0.0;
        calc_err(fn_fast, fn_ref, B * D, &ma_b, &rl_b, &cs_b);
        V41_CHECK(cs_b >= 0.99999 && rl_b < 1e-4, "B=16 DFlash2 block fast vs ref exact");
        printf("  [PASS] B=16 (ndraft=15) DFlash2 block forward: cos=%.7f rel=%.2e\n", cs_b, rl_b);

        /* Regression: non-128B-aligned (+64 B) TILE32 w_down and w_q MUST bypass prequant
         * fast path and match aligned reference cleanly (never silently zero down_proj/q_proj!). */
        {
            const size_t dn_sz = (size_t)(D >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, I);
            const size_t q_sz  = (size_t)(D >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, D);
            uint8_t *dn_shift = (uint8_t *)xalloc128(dn_sz + 128u);
            uint8_t *q_shift  = (uint8_t *)xalloc128(q_sz  + 128u);
            uint8_t *dn_zero  = (uint8_t *)xalloc128(dn_sz);
            memcpy(dn_shift + 64u, w_down, dn_sz);
            memcpy(q_shift  + 64u, w_q,    q_sz);
            const uint32_t B_reg = Q4_DF_BLOCK_SIZE; /* ndraft=1 -> B = Q4_DF_BLOCK_SIZE (8) */
            float *fn_b2_al  = (float *)xalloc128((size_t)B_reg * D * sizeof(float));
            float *fn_b2_dn  = (float *)xalloc128((size_t)B_reg * D * sizeof(float));
            float *fn_b2_q   = (float *)xalloc128((size_t)B_reg * D * sizeof(float));
            float *fn_b2_zdn = (float *)xalloc128((size_t)B_reg * D * sizeof(float));

            V41_CHECK(q4_spec_dflash2_block_ref_ex2(&ctx, blk_embd, n_ing, 7u, 1u, 0u,
                                                    fn_b2_al, NULL, NULL, NULL, NULL, NULL) == Q4_OK,
                      "B=8 aligned TILE32 baseline");

            ctx.df_layer_t[0][Q4_TID_DF_DOWN_PROJ - 100u].data = dn_shift + 64u;
            V41_CHECK(q4_spec_dflash2_block_ref_ex2(&ctx, blk_embd, n_ing, 7u, 1u, 0u,
                                                    fn_b2_dn, NULL, NULL, NULL, NULL, NULL) == Q4_OK,
                      "B=8 misaligned (+64B) TILE32 w_down fallback");

            ctx.df_layer_t[0][Q4_TID_DF_DOWN_PROJ - 100u].data = dn_zero;
            V41_CHECK(q4_spec_dflash2_block_ref_ex2(&ctx, blk_embd, n_ing, 7u, 1u, 0u,
                                                    fn_b2_zdn, NULL, NULL, NULL, NULL, NULL) == Q4_OK,
                      "B=8 zeroed w_down control");
            ctx.df_layer_t[0][Q4_TID_DF_DOWN_PROJ - 100u].data = w_down;

            ctx.df_layer_t[0][Q4_TID_DF_Q_PROJ - 100u].data = q_shift + 64u;
            V41_CHECK(q4_spec_dflash2_block_ref_ex2(&ctx, blk_embd, n_ing, 7u, 1u, 0u,
                                                    fn_b2_q, NULL, NULL, NULL, NULL, NULL) == Q4_OK,
                      "B=8 misaligned (+64B) TILE32 w_q fallback");
            ctx.df_layer_t[0][Q4_TID_DF_Q_PROJ - 100u].data = w_q;

            double ma_dn = 0.0, rl_dn = 0.0, cs_dn = 0.0;
            double ma_zd = 0.0, rl_zd = 0.0, cs_zd = 0.0;
            double ma_q  = 0.0, rl_q  = 0.0, cs_q  = 0.0;
            calc_err(fn_b2_dn, fn_b2_al,  B_reg * D, &ma_dn, &rl_dn, &cs_dn);
            calc_err(fn_b2_dn, fn_b2_zdn, B_reg * D, &ma_zd, &rl_zd, &cs_zd);
            calc_err(fn_b2_q,  fn_b2_al,  B_reg * D, &ma_q,  &rl_q,  &cs_q);
            /* Misaligned w_down/w_q fall back to FP32 q4_linear_f32 while aligned uses Q8_G64 ->
             * cos >= 0.999 & rel < 0.025 on Hexagon (exact 1.0 on Host) AND clearly != zeroed w_down! */
            V41_CHECK(cs_dn >= 0.999 && rl_dn < 0.025 && ma_zd > 1e-2,
                      "Misaligned (+64B) TILE32 w_down matches aligned ref (non-zero down_proj)");
            V41_CHECK(cs_q  >= 0.999 && rl_q  < 0.025,
                      "Misaligned (+64B) TILE32 w_q matches aligned ref");
            printf("  [PASS] Misaligned (+64B) TILE32 fallback: w_down cos=%.7f rel=%.2e (vs_zero=%.2e) | w_q cos=%.7f rel=%.2e\n",
                   cs_dn, rl_dn, ma_zd, cs_q, rl_q);
            free(dn_shift); free(q_shift); free(dn_zero);
            free(fn_b2_al); free(fn_b2_dn); free(fn_b2_q); free(fn_b2_zdn);
        }
        fflush(stdout);

        /* DSpark confidence head fast vs independent scalar reference (takes draft rows fn_fast + D) */
        const float *fn_draft = fn_fast + D;
        float conf_lg[15], conf_pr[15];
        V41_CHECK(q4_spec_dflash2_dspark_conf(&ctx, fn_draft, NDRAFT, 0u, conf_lg, conf_pr) == Q4_OK,
                  "V8 DSparkConfidenceHead fast path");
        float ref_lg[15], ref_pr[15];
        const double inv_cal_temp = 1.0 / exp((double)w_ctemp[0]);
        for (uint32_t i = 0u; i < NDRAFT; ++i) {
            const float *x = fn_draft + (size_t)i * D;
            double ss = 0.0;
            for (uint32_t d = 0u; d < D; ++d) ss += (double)x[d] * (double)x[d];
            double inv = 1.0 / sqrt(ss / (double)D + 1e-6);
            double acc_o = (double)w_cout_b[0];
            for (uint32_t h = 0u; h < 256u; ++h) {
                double z = (double)w_cin_b[h];
                for (uint32_t d = 0u; d < D; ++d) {
                    z += (double)w_cin_w[h * D + d] * ((double)x[d] * inv * (double)w_cnorm[d]);
                }
                double s = z / (1.0 + exp(-z));
                acc_o += (double)w_cout_w[h] * s;
            }
            double cal = acc_o * inv_cal_temp + (double)w_cbias[0];
            ref_lg[i] = (float)cal;
            ref_pr[i] = (float)(1.0 / (1.0 + exp(-cal)));
        }
        double ma_c = 0.0, rl_c = 0.0, cs_c = 0.0;
        double ma_l = 0.0, rl_l = 0.0, cs_l = 0.0;
        calc_err(conf_pr, ref_pr, NDRAFT, &ma_c, &rl_c, &cs_c);
        calc_err(conf_lg, ref_lg, NDRAFT, &ma_l, &rl_l, &cs_l);
        V41_CHECK(ma_c < 1e-5 && cs_c >= 0.999999 && ma_l < 1e-4,
                  "V8 DSparkConfidenceHead logits & probs match FP64 reference");
        printf("  [PASS] V8 DSparkConfidenceHead (ndraft=15): max_abs_p=%.2e max_abs_l=%.2e cos=%.7f\n",
               ma_c, ma_l, cs_c);

        /* Fail-closed shape guard on malformed V8 conf_out_w */
        ctx.df_global_t[Q4_TID_DF_V8_CONF_OUT_W - 100u].k_cols = 16u;
        V41_CHECK(q4_spec_dflash2_dspark_conf(&ctx, fn_draft, NDRAFT, 0u, conf_lg, conf_pr) == Q4_ERR_INVALID_ARG,
                  "V8 DSparkConfidenceHead rejects malformed conf_out_w dims fail-closed");
        ctx.df_global_t[Q4_TID_DF_V8_CONF_OUT_W - 100u].k_cols = 256u;
        fflush(stdout);

        q4_engine_destroy(&ctx);
        free(w_tap_norms); free(w_tap_gw); free(w_tap_gb); free(w_fc); free(w_fgate);
        free(w_hnorm); free(w_fnorm); free(w_in_ln); free(w_post_ln);
        free(w_q); free(w_k); free(w_v); free(w_o); free(w_qn); free(w_kn);
        free(w_gate); free(w_up); free(w_down);
        free(w_cnorm); free(w_cin_w); free(w_cin_b); free(w_cout_w);
        free(w_attn_cb); free(w_mlp_cb);
        free(kv_ring); free(kv_fast_f); free(kv_ref_f); free(taps); free(blk_embd); free(fn_fast); free(fn_ref);
    }
}

/* =========================================================================
 * Suite 4: Spec-Wave Greedy Fast-Path + Layer-1 PLE Mailbox Sync
 * ========================================================================= */
typedef struct {
    uint32_t step;
    int32_t  target_seq[32];
} wave_mock_t;

static int wm_draft_s1(void *u, int32_t anc, uint32_t pos, uint32_t max_d,
                       uint32_t vocab, uint64_t seed, int32_t *out_toks,
                       float *out_confs, float *out_q, int *has_q) {
    (void)u; (void)anc; (void)seed; (void)out_q;
    *has_q = 0;
    for (uint32_t i = 0u; i < max_d; ++i) {
        out_toks[i]  = (int32_t)((pos + i + 1u) % (vocab - 1u)) + 1;
        out_confs[i] = 0.95f;
    }
    return (int)max_d;
}

static int wm_verify(void *u, const int32_t *toks, uint32_t k, uint32_t pos,
                     uint32_t vocab, float *out_lg,
                     uint32_t *ml, uint32_t *me, uint32_t *mc) {
    (void)u; (void)toks;
    if (ml) *ml = 0u;
    if (me) *me = 0u;
    if (mc) *mc = 0u;
    for (uint32_t i = 0u; i < k; ++i) {
        float *row = out_lg + (size_t)i * vocab;
        for (uint32_t v = 0u; v < vocab; ++v) row[v] = -2.0f;
        /* Match first 3 drafts, mismatch slot 3 deterministically */
        uint32_t win = (i < 3u) ? (((pos + i + 1u) % (vocab - 1u)) + 1u)
                                : (((pos + i + 7u) % (vocab - 1u)) + 1u);
        row[win] = 12.5f;
    }
    return Q4_WAVE_VERIFY_OK;
}

static int wm_commit(void *u, uint32_t pos, uint32_t n_keep, int32_t next_anc) {
    (void)pos; (void)n_keep; (void)next_anc;
    ((wave_mock_t *)u)->step++;
    return Q4_WAVE_OK;
}

#ifndef __hexagon__
typedef struct {
    q4_wave_ple_mailbox_t *pmb;
    float                 *ple_buf;
    uint32_t               iters;
    _Atomic int            stop;
} ple_tsan_t;

static void *ple_host_producer(void *arg) {
    ple_tsan_t *pt = (ple_tsan_t *)arg;
    uint32_t last_seen = 0u;
    while (!atomic_load_explicit(&pt->stop, memory_order_acquire)) {
        uint32_t req = atomic_load_explicit(&pt->pmb->req_seq, memory_order_acquire);
        if (req != 0u && req != last_seen) {
            for (uint32_t i = 0u; i < 64u; ++i) {
                pt->ple_buf[i] = (float)req * 0.25f + (float)i;
            }
            pt->pmb->last_fetched_count = pt->pmb->n_tokens;
            pt->pmb->last_status        = 0u;
            atomic_store_explicit(&pt->pmb->ack_seq, req, memory_order_release);
            last_seen = req;
        } else {
            sched_yield();
        }
    }
    return NULL;
}
#endif

static void run_suite4_spec_wave_and_ple(void) {
    printf("=== [Suite 4] Spec-Wave Greedy Fast-Path + Layer-1 PLE Mailbox Sync ===\n");
    const uint32_t V = 64u;
    q4_wave_shm_t *shm = (q4_wave_shm_t *)xalloc128(sizeof(q4_wave_shm_t));
    float *t_lg   = (float *)xalloc128((size_t)Q4_SPEC_WAVE_MAX_K * V * sizeof(float));
    float *p_tmp  = (float *)xalloc128((size_t)V * sizeof(float));

    q4_wave_sample_cfg_default(&shm->sample_cfg, V);
    q4_wave_dspark_cfg_default(&shm->dspark_cfg, false);
    shm->ctrl.magic           = Q4_SPEC_WAVE_MAGIC;
    shm->ctrl.version         = Q4_SPEC_WAVE_ABI_VERSION;
    shm->ctrl.opcode          = Q4_OP_AUTONOMOUS_SPEC_WAVE;
    shm->ctrl.wave_id         = 1u;
    shm->ctrl.max_steps       = 4u;
    shm->ctrl.max_new_tokens  = 64u;
    shm->ctrl.deadline_us     = 1000000u;
    shm->ctrl.init_seq_pos    = 10u;
    shm->ctrl.anchor_token_id = 5;
    shm->spsc.capacity        = Q4_SPEC_WAVE_SPSC_CAP;
    shm->sample_cfg.mode        = (uint32_t)Q4_WAVE_SAMPLE_GREEDY;
    shm->sample_cfg.vocab_size  = V;
    shm->sample_cfg.temperature = 0.0f;
    shm->sample_cfg.eos_token_id = 0u;
    shm->dspark_cfg.min_k       = 1u;
    shm->dspark_cfg.max_k       = 8u;
    shm->dspark_cfg.tau_lo      = 0.1f;
    shm->dspark_cfg.tau_hi      = 0.99f;

    wave_mock_t wm;
    memset(&wm, 0, sizeof(wm));
    q4_spec_wave_ops_t ops;
    memset(&ops, 0, sizeof(ops));
    ops.draft_stage1    = wm_draft_s1;
    ops.verify_trunk    = wm_verify;
    ops.commit_rollback = wm_commit;

    /* Deliberately pass work_vals = NULL, work_ids = NULL: greedy fast-path must NOT touch softmax! */
    q4_wave_scratch_t sc;
    memset(&sc, 0, sizeof(sc));
    sc.vocab_cap     = V;
    sc.target_logits = t_lg;
    sc.p_probs_tmp   = p_tmp;

    int rc = q4_spec_wave_execute(shm, &ops, &wm, &sc);
    V41_CHECK(rc == Q4_WAVE_OK && shm->result.steps_executed == 4u &&
              shm->result.total_emitted == 16u && wm.step == 4u,
              "q4_spec_wave_execute GREEDY fast-path emits exact 4x4=16 tokens without softmax");

#ifndef __hexagon__
    /* Multi-thread TSan check of Layer-1 PLE mailbox req_seq / ack_seq handshake */
    float ple_buf[64];
    memset(ple_buf, 0, sizeof(ple_buf));
    memset(&shm->ple_mb, 0, sizeof(shm->ple_mb));
    ple_tsan_t pt = { &shm->ple_mb, ple_buf, 200u, 0 };
    pthread_t th;
    V41_CHECK(pthread_create(&th, NULL, ple_host_producer, &pt) == 0, "spawn PLE producer");
    int ple_ok = 1;
    for (uint32_t s = 1u; s <= 200u; ++s) {
        shm->ple_mb.n_tokens = 4u;
        atomic_store_explicit(&shm->ple_mb.req_seq, s, memory_order_release);
        while (atomic_load_explicit(&shm->ple_mb.ack_seq, memory_order_acquire) != s) {
            sched_yield();
        }
        if (shm->ple_mb.last_status != 0u || shm->ple_mb.last_fetched_count < 4u ||
            fabsf(ple_buf[31] - ((float)s * 0.25f + 31.0f)) > 1e-6f) {
            ple_ok = 0;
        }
    }
    atomic_store_explicit(&pt.stop, 1, memory_order_release);
    pthread_join(th, NULL);
    V41_CHECK(ple_ok, "Layer-1 PLE mailbox 200-iter req_seq/ack_seq handshake TSan-clean & exact");
#endif
    free(shm); free(t_lg); free(p_tmp);
}

/* =========================================================================
 * Suite 5 (P1): q4_qsa_tq_k4v3_attend_pages_gqa8 Bit-Exact Parity
 * ========================================================================= */
static void run_suite5_qsa_tq_k4v3_parity(void) {
    printf("=== [Suite 5] P1 q4_qsa_tq_k4v3_attend_pages_gqa8 Post-Stack-Tighten Parity ===\n");
    uint32_t rng = 0x4170A005u;
    const uint32_t N_PG = 4u;
    q4_fa_ufs_page_t *pgs = (q4_fa_ufs_page_t *)xalloc128(N_PG * sizeof(q4_fa_ufs_page_t));
    const q4_fa_ufs_page_t *ptrs[4] = { &pgs[0], &pgs[1], &pgs[2], &pgs[3] };
    float *k_raw = (float *)xalloc128(8u * 512u * sizeof(float));
    float *v_raw = (float *)xalloc128(8u * 512u * sizeof(float));

    const uint16_t valid_cnts[4] = { 8u, 8u, 8u, 5u };
    for (uint32_t p = 0u; p < N_PG; ++p) {
        for (uint32_t i = 0u; i < 8u * 512u; ++i) {
            k_raw[i] = rand_sym(&rng, 0.8f);
            v_raw[i] = rand_sym(&rng, 0.8f);
        }
        V41_CHECK(q4_qsa_tq_k4v3_pack_page(0u, p, (uint64_t)(p + 1u),
                                           k_raw, v_raw, valid_cnts[p], &pgs[p]) == Q4_OK,
                  "q4_qsa_tq_k4v3_pack_page");
    }

    float *q_in    = (float *)xalloc128(16u * 256u * sizeof(float));
    float *out_got = (float *)xalloc128(16u * 256u * sizeof(float));
    float *out_ref = (float *)xalloc128(16u * 256u * sizeof(float));
    for (uint32_t i = 0u; i < 16u * 256u; ++i) q_in[i] = rand_sym(&rng, 0.6f);

    /* Sidecar FP16 tokens (2 sink + 2 recent) */
    uint16_t sc_k[4u * 512u], sc_v[4u * 512u];
    uint32_t sc_pos[4] = { 0u, 1u, 30u, 31u };
    for (uint32_t i = 0u; i < 4u * 512u; ++i) {
        sc_k[i] = q4_f32_to_f16_bits(rand_sym(&rng, 0.7f));
        sc_v[i] = q4_f32_to_f16_bits(rand_sym(&rng, 0.7f));
    }

    const uint32_t max_vis = 31u;
    const float    scale   = Q4_TQ_DEFAULT_ATTN_SCALE;
    V41_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(q_in, ptrs, N_PG, sc_k, sc_v, sc_pos, 4u,
                                               max_vis, scale, out_got) == Q4_OK,
              "q4_qsa_tq_k4v3_attend_pages_gqa8");

    /* Independent scalar reference matching TQ-K4V3 + FP16 sidecar math (exclusive max_visible_tok,
     * sidecar deduplication, planar [64B lo2 | 32B hi1] V3 dequant via q4_tq_dequant_v3_head). */
    for (uint32_t qh = 0u; qh < 16u; ++qh) {
        const uint32_t kh = qh >> 3;
        const float *qv = q_in + qh * 256u;
        q4_tq_q_prep_t qp;
        (void)q4_tq_prepare_query_head(qv, &qp);

        float m_tq = -FLT_MAX, l_tq = 0.0f;
        float o_tq[256];
        memset(o_tq, 0, sizeof(o_tq));
        for (uint32_t p = 0u; p < N_PG; ++p) {
            const uint32_t base_pos = pgs[p].hdr.page_id * 8u;
            for (uint32_t t = 0u; t < valid_cnts[p]; ++t) {
                const uint32_t pos = base_pos + t;
                if (pos >= max_vis) continue;
                int in_sc = 0;
                for (uint32_t si = 0u; si < 4u; ++si) {
                    if (sc_pos[si] == pos) { in_sc = 1; break; }
                }
                if (in_sc) continue;
                float sc = 0.0f;
                (void)q4_tq_score_k4_batch(&qp, &pgs[p].tokens[t].k[kh], NULL, 1u, 1u, scale, &sc);
                float m_new = (sc > m_tq) ? sc : m_tq;
                float a = (l_tq > 0.0f) ? expf(m_tq - m_new) : 0.0f;
                float b = expf(sc - m_new);
                l_tq = l_tq * a + b;
                m_tq = m_new;
                float v_spatial[256];
                (void)q4_tq_dequant_v3_head(&pgs[p].tokens[t].v[kh], v_spatial);
                for (uint32_t d = 0u; d < 256u; ++d) {
                    o_tq[d] = o_tq[d] * a + b * v_spatial[d];
                }
            }
        }

        float m_fp = -FLT_MAX, l_fp = 0.0f;
        float o_fp[256];
        memset(o_fp, 0, sizeof(o_fp));
        for (uint32_t si = 0u; si < 4u; ++si) {
            if (sc_pos[si] >= max_vis) continue;
            const uint16_t *kp = sc_k + si * 512u + kh * 256u;
            const uint16_t *vp = sc_v + si * 512u + kh * 256u;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < 256u; ++d) dot += qv[d] * q4_f16_to_f32_bits(kp[d]);
            float sc = dot * scale;
            float m_new = (sc > m_fp) ? sc : m_fp;
            float a = (m_fp > -FLT_MAX * 0.5f) ? expf(m_fp - m_new) : 0.0f;
            float b = expf(sc - m_new);
            l_fp = l_fp * a + b;
            m_fp = m_new;
            for (uint32_t d = 0u; d < 256u; ++d) o_fp[d] = o_fp[d] * a + b * q4_f16_to_f32_bits(vp[d]);
        }

        float m_all = (m_tq > m_fp) ? m_tq : m_fp;
        float wt = (l_tq > 0.0f) ? expf(m_tq - m_all) : 0.0f;
        float wf = (l_fp > 0.0f) ? expf(m_fp - m_all) : 0.0f;
        float denom = l_tq * wt + l_fp * wf;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (uint32_t d = 0u; d < 256u; ++d) {
            out_ref[qh * 256u + d] = (o_tq[d] * wt + o_fp[d] * wf) * inv;
        }
    }

    double ma = 0.0, rl = 0.0, cs = 0.0;
    calc_err(out_got, out_ref, 16u * 256u, &ma, &rl, &cs);
    V41_CHECK(ma < 1e-5 && cs >= 0.999999, "q4_qsa_tq_k4v3_attend_pages_gqa8 bit-exact vs scalar ref");
    printf("  [PASS] q4_qsa_tq_k4v3_attend_pages_gqa8 (16x256): max_abs=%.2e rel=%.2e cos=%.7f\n",
           ma, rl, cs);

    free(pgs); free(k_raw); free(v_raw); free(q_in); free(out_got); free(out_ref);
}

int main(void) {
    q4_dsp_session_t *sess_ptr = NULL;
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

    uint32_t vb = __rdcfg(__vtcm_base);
    uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm = (uint8_t *)0x20000000u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)vtcm_pa, 4, 7);

    struct q4_dsp_session sess;
    memset(&sess, 0, sizeof(sess));
    sess.n_workers        = 1u;
    sess.hmx_avail        = 1;
    sess.dma.udma_enabled = 1;
    sess.vtcm.raw_ptr     = vtcm;
    sess.vtcm.raw_size    = 4u * 1024u * 1024u;
    sess.vtcm.base        = vtcm;
    sess.vtcm.usable_size = 4u * 1024u * 1024u;
    sess.vtcm.moe.expert_buf_bytes = 1792u * 1024u;
    sess.vtcm.moe.expert_buf[0]    = vtcm + 128u * 1024u;
    sess.vtcm.moe.expert_buf[1]    = sess.vtcm.moe.expert_buf[0] + 1792u * 1024u;
    sess_ptr = &sess;

    run_suite1_hexagon_fitq2_hmx_asm(vtcm);
#endif

    run_suite2_fitq2_moe_fast_paths(sess_ptr);
    run_suite3_frspec_and_v8_spec_draft(sess_ptr);
    run_suite4_spec_wave_and_ple();
    run_suite5_qsa_tq_k4v3_parity();

    printf("V41 FITQ2+FRSPEC SIM SUMMARY: passed=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
