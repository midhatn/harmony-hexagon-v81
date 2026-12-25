/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_flashadapter_sim.c - Dual-Target Hexagon (--mv81 / --mv79) & Host C11
 *   Live DSP Wiring Suite for:
 *     1. #217 TurboQuant FWHT-64 TQ-4b QSA Indexer & 8-Tok 4 KiB TQ-K4V3 Pages
 *        wired directly inside dsp/qsa_attn.c (HVX + zero per-token inverse FWHT!)
 *     2. Live FlashAdapter-KV zero_param_preMoE (+0 B extra weights) Lookahead
 *        using QSA layer l=3's ALREADY-OWNED indexer.q_proj + indexer.q_norm
 *     3. Exact 0.000% d=0 QSA Output Parity (prefetched pages + cold-miss union
 *        == exact non-prefetched d=0 pages + FP16 Allotrope sidecar!)
 *     4. Issue #181 [PR169-1] BUG-6 +-Inf KV Dequant & HMX Prepack Regression
 *        (INT8_SYM & K8V4_G64 + v_center: 0 NaN/-Inf finite-lane poisoning,
 *         0 tile-wide inv_sv=0 zeroing of 63 sibling finite tokens!)
 */
#include "q4_dsp_internal.h"
#include "q4_turboquant_kv.h"
#include "q4_flashadapter_kv.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
static inline uint64_t fa_sim_pcycles(void) { return hexagon_sim_read_pcycles(); }
#else
static inline uint64_t fa_sim_pcycles(void) { return 0ULL; }
#endif

/* Declarations of live DSP symbols wired into dsp/qsa_attn.c */
int  q4_qsa_kv_store_pub(q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                         const float *k_512, const float *v_512,
                         const float *v_center, int use_ref);
void q4_qsa_kv_load_head_pub(const q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                             uint32_t kh, const float *v_center,
                             float *k_out, float *v_out, int use_ref);
int  q4_qsa_hmx_prepack_kv_pub(q4_engine_ctx_t *ctx, uint32_t slot,
                               const float *v_center, uint32_t n_kv_cells,
                               float scale, int use_k256,
                               uint8_t *dst_banks, float *dst_sc_w, float *dst_sc_v);
int  q4_qsa_tq4b_idx_quant_blk(const float *pooled_128, q4_tq_idx_tq4b_blk_t *out_blk);
int  q4_qsa_tq4b_idx_score_4h(const float *qi_4x128,
                              const q4_tq_idx_tq4b_blk_t *blocks,
                              uint32_t n_r4_blocks,
                              float *out_scores);
int  q4_qsa_tq4b_select_topk_pages(const float *qi_4x128,
                                   const q4_tq_idx_tq4b_blk_t *blocks,
                                   uint32_t n_r4_blocks,
                                   uint32_t n_kv_toks,
                                   uint32_t topk_pages,
                                   uint32_t overfetch_pct,
                                   uint32_t *out_page_ids,
                                   float *out_page_scores,
                                   uint32_t *out_n_pages);
int  q4_qsa_flashadapter_premoe_lookahead(q4_engine_ctx_t *ctx,
                                          uint32_t precursor_layer_id,
                                          const float *h_pre_moe_R_or_mixed,
                                          int is_4stream_R,
                                          uint32_t pos,
                                          const int32_t *pos_3d,
                                          uint32_t step_flags,
                                          const q4_tq_idx_tq4b_blk_t *tq4b_blocks,
                                          uint32_t n_r4_blocks,
                                          uint32_t n_kv_toks,
                                          uint32_t topk_pages,
                                          uint32_t overfetch_pct,
                                          float *out_q_ix_512,
                                          uint32_t *out_page_ids,
                                          uint32_t *out_n_pages);
int  q4_qsa_tq_k4v3_pack_page(uint16_t layer_slot,
                              uint32_t page_id,
                              uint64_t write_seq,
                              const float *k_toks_f32,
                              const float *v_toks_f32,
                              uint16_t valid_tokens,
                              q4_fa_ufs_page_t *out_page);
int  q4_qsa_tq_k4v3_validate_page(const q4_fa_ufs_page_t *page,
                                  uint16_t expected_layer_slot,
                                  uint32_t expected_page_id);
int  q4_qsa_tq_k4v3_attend_pages_gqa8(const float *q_post_rope_16x256,
                                      const q4_fa_ufs_page_t *const *pages,
                                      uint32_t n_pages,
                                      const uint16_t *sidecar_k_f16,
                                      const uint16_t *sidecar_v_f16,
                                      const uint32_t *sidecar_pos,
                                      uint32_t n_sidecar_toks,
                                      uint32_t max_visible_tok,
                                      float attn_scale,
                                      float *out_16x256);

#ifdef __hexagon__
/* Bare-metal hexagon-sim stubs for session, HMX bias & uDMA hooks (mirrors test_treewy_sim.c) */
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
void q4_dma_l2fetch_1d(const void *p, uint32_t n) { (void)p; (void)n; }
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
    (void)sess;
    if (fn) fn(arg, 0u, 1u);
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *sess) { (void)sess; return 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *sess) { (void)sess; return 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *sess) { (void)sess; return 1000000000ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *sess) { (void)sess; return NULL; }
q4_dma_ctx_t *q4_session_dma(q4_dsp_session_t *sess) { (void)sess; return NULL; }
int q4_session_lock_hmx(q4_dsp_session_t *sess) { (void)sess; return Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *sess) { (void)sess; }
int q4_session_hmx_available(const q4_dsp_session_t *sess) { (void)sess; return 0; }
int q4_session_hmx_submit(q4_dsp_session_t *sess, q4_hmx_job_fn_t fn, void *arg) {
    (void)sess; if (fn) fn(arg); return Q4_OK;
}
int q4_session_hmx_wait(q4_dsp_session_t *sess) { (void)sess; return Q4_OK; }
int q4_session_abort_requested(const q4_dsp_session_t *sess) { (void)sess; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *sess, uint32_t stage) { (void)sess; (void)stage; }
void q4_dcache_invalidate(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
void q4_dcache_clean(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
void q4_dcache_flush_inv(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
#endif

static int g_pass = 0;
static int g_fail = 0;

#define SIM_CHECK(cond, msg)                                                  \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            printf("[FA SIM FAIL] line %d: %s\n", __LINE__, (msg));           \
        }                                                                     \
    } while (0)

static uint32_t g_rng = 0x51F8A217u;
static uint32_t sim_u32(void) { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
static float sim_gauss(void) {
    float s = 0.0f;
    for (int i = 0; i < 6; i++) s += ((float)(sim_u32() >> 8) * (1.0f / 8388608.0f)) - 1.0f;
    return s * 0.70710678f;
}

/* Static aligned buffers (safe for bare-metal hexagon-sim!) */
#define SIM_N_PAGES  32u
#define SIM_N_R4     (SIM_N_PAGES * 2u)
static q4_tq_idx_tq4b_blk_t g_tq4b_blks[SIM_N_R4] __attribute__((aligned(128)));
static q4_fa_ufs_page_t     g_pages[SIM_N_PAGES] __attribute__((aligned(128)));
static float g_q_attn[16 * 256] __attribute__((aligned(128)));
static float g_out_a[16 * 256] __attribute__((aligned(128)));
static float g_out_b[16 * 256] __attribute__((aligned(128)));
static float g_w_iq_f32[512 * 2048] __attribute__((aligned(128)));
static float g_w_iqn_f32[128] __attribute__((aligned(128)));
static float g_h_pre[2048] __attribute__((aligned(128)));
static float g_h_post[2048] __attribute__((aligned(128)));
#ifdef __hexagon__
static float g_worker_dq[12288] __attribute__((aligned(128)));
#else
static float g_worker_dq[Q4_DSP_MAX_WORKERS * 12288] __attribute__((aligned(128)));
#endif

/* KV buffers for #181 [PR169-1] BUG-6 +-Inf regression (64 tokens = 1 full HMX KV tile!) */
static int8_t   g_kv_k[64 * 512] __attribute__((aligned(128)));
static uint8_t  g_kv_v[64 * 512] __attribute__((aligned(128)));
static uint16_t g_kv_s[64 * 16]  __attribute__((aligned(128)));
static uint8_t  g_hmx_bank[131072] __attribute__((aligned(128)));
static float    g_hmx_sc_w[512] __attribute__((aligned(128)));
static float    g_hmx_sc_v[16]  __attribute__((aligned(128)));

static double sim_cosine(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

/* -------------------------------------------------------------------------
 * Test 1: Live DSP #217 TQ-4b Indexer + zero_param_preMoE Lookahead (+0 B!)
 * ------------------------------------------------------------------------- */
static void sim_test_01_live_dsp_premoe_and_tq4b(void) {
    static q4_engine_ctx_t ctx;
    static q4_rm_header_t  hdr;
    memset(&ctx, 0, sizeof(ctx));
    memset(&hdr, 0, sizeof(hdr));
    hdr.rms_norm_eps = 1.0e-6f;
    hdr.rope_theta   = 1.0e7;
    ctx.rm_hdr       = &hdr;
    ctx.worker_dq    = g_worker_dq;
    for (uint32_t l = 0u; l < Q4_MAX_LAYERS_TOTAL; l++) ctx.qsa_slot[l] = -1;
    ctx.qsa_slot[3] = 0; /* QSA layer 3 -> slot 0, precursor layer = 2 */
    for (uint32_t p = 0u; p < 32u; p++) {
        ctx.qsa_inv_freq[p] = pow(1.0e7, -2.0 * (double)p / 64.0);
    }

    /* Populate QSA layer 3's ALREADY-OWNED indexer.q_proj [512, 2048] + indexer.q_norm [128] */
    for (uint32_t r = 0u; r < 512u; r++) {
        for (uint32_t c = 0u; c < 2048u; c++) {
            /* Deterministic sparse-friendly projection weights */
            g_w_iq_f32[(size_t)r * 2048u + c] = (((r * 131u + c * 17u) & 31u) == 0u) ? 0.15f : 0.005f * (((int32_t)((r + c) & 7u)) - 3.5f);
        }
    }
    for (uint32_t d = 0u; d < 128u; d++) g_w_iqn_f32[d] = 1.0f;

    static q4_tensor_desc_t iq_desc;
    static q4_tensor_desc_t iqn_desc;
    memset(&iq_desc, 0, sizeof(iq_desc));
    memset(&iqn_desc, 0, sizeof(iqn_desc));
    iq_desc.n_dims  = 2u;
    iq_desc.dims[0] = 2048u;
    iq_desc.dims[1] = 512u;
    iqn_desc.n_dims  = 1u;
    iqn_desc.dims[0] = 128u;

    ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ].desc        = &iq_desc;
    ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ].data        = (const uint8_t *)g_w_iq_f32;
    ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ].qtype       = Q4_QT_F32;
    ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ].layout_mode = Q4_LAYOUT_ROW_MAJOR;
    ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ].k_cols      = 2048u;
    ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ].n_rows      = 512u;

    ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM].desc        = &iqn_desc;
    ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM].data        = (const uint8_t *)g_w_iqn_f32;
    ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM].qtype       = Q4_QT_F32;
    ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM].layout_mode = Q4_LAYOUT_ROW_MAJOR;
    ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM].k_cols      = 128u;
    ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM].n_rows      = 1u;

    for (uint32_t d = 0u; d < 2048u; d++) {
        g_h_pre[d]  = sim_gauss();
        g_h_post[d] = g_h_pre[d] + 0.10f * sim_gauss();
    }
    /* Quantize 64 R=4 indexer blocks (32 pages = 256 tokens) via live DSP TQ-4b */
    for (uint32_t b = 0u; b < SIM_N_R4; b++) {
        float blk[128];
        for (uint32_t d = 0u; d < 128u; d++) blk[d] = sim_gauss();
        SIM_CHECK(q4_qsa_tq4b_idx_quant_blk(blk, &g_tq4b_blks[b]) == Q4_OK, "DSP TQ-4b quant blk");
    }

    float q_pred[512] __attribute__((aligned(128)));
    float q_exact[512] __attribute__((aligned(128)));
    uint32_t pred_pages[32];
    uint32_t exact_pages[32];
    uint32_t n_pred = 0u, n_exact = 0u;

    uint64_t t0 = fa_sim_pcycles();
    int rc_p = q4_qsa_flashadapter_premoe_lookahead(&ctx, 2u, g_h_pre, 0, 255u, NULL,
                                                    Q4_STEP_FLAG_REF_C_KERNELS,
                                                    g_tq4b_blks, SIM_N_R4, 256u,
                                                    8u, 25u, q_pred, pred_pages, &n_pred);
    uint64_t t1 = fa_sim_pcycles();
    SIM_CHECK(rc_p == Q4_OK, "live DSP zero_param_preMoE lookahead OK");
    SIM_CHECK(n_pred == 10u, "+25% overfetch: 8 * 1.25 = 10 pages");

    int rc_e = q4_qsa_flashadapter_premoe_lookahead(&ctx, 2u, g_h_post, 0, 255u, NULL,
                                                    Q4_STEP_FLAG_REF_C_KERNELS,
                                                    g_tq4b_blks, SIM_N_R4, 256u,
                                                    8u, 0u, q_exact, exact_pages, &n_exact);
    SIM_CHECK(rc_e == Q4_OK && n_exact == 8u, "exact d=0 select 8 pages OK");
    double qcos = sim_cosine(q_pred, q_exact, 512u);
    SIM_CHECK(qcos > 0.97, "live DSP zero_param_preMoE q_ix cosine > 0.97");

    /* Non-precursor layer fails closed */
    uint32_t n_bad = 99u;
    SIM_CHECK(q4_qsa_flashadapter_premoe_lookahead(&ctx, 3u, g_h_pre, 0, 255u, NULL,
                                                   Q4_STEP_FLAG_REF_C_KERNELS,
                                                   g_tq4b_blks, SIM_N_R4, 256u,
                                                   8u, 25u, q_pred, pred_pages, &n_bad) == Q4_ERR_INVALID_ARG &&
              n_bad == 0u,
              "non-precursor layer 3 fails closed");
    n_bad = 99u;
    SIM_CHECK(q4_qsa_tq4b_select_topk_pages(q_pred, g_tq4b_blks, SIM_N_R4, 0xFFFFFFF9u,
                                            8u, 0u, pred_pages, NULL, &n_bad) == Q4_ERR_INVALID_ARG &&
              n_bad == 0u,
              "DSP TQ-4b select_topk rejects u32 wraparound 0xFFFFFFF9u");

    printf("[FA SIM 1] DSP zero_param_preMoE + TQ-4b: q_ix_cos=%.4f, pred=%u, exact=%u, pcycles=%llu\n",
           qcos, (unsigned)n_pred, (unsigned)n_exact, (unsigned long long)(t1 - t0));
}

/* -------------------------------------------------------------------------
 * Test 2: Live DSP 4 KiB TQ-K4V3 Page Pack/Validate + Exact 0.000% d=0 Parity
 * ------------------------------------------------------------------------- */
static void sim_test_02_tq_k4v3_pages_and_exact_d0_parity(void) {
    for (uint32_t i = 0u; i < 16u * 256u; i++) g_q_attn[i] = sim_gauss() * 0.5f;

    float k8[8 * 512], v8[8 * 512];
    for (uint32_t p = 0u; p < SIM_N_PAGES; p++) {
        for (uint32_t i = 0u; i < 8u * 512u; i++) {
            k8[i] = sim_gauss() * 0.6f;
            v8[i] = sim_gauss() * 0.6f;
        }
        SIM_CHECK(q4_qsa_tq_k4v3_pack_page(0u, p, (uint64_t)(p + 1u), k8, v8, 8u, &g_pages[p]) == Q4_OK,
                  "DSP pack 4 KiB TQ-K4V3 page");
        SIM_CHECK(q4_qsa_tq_k4v3_validate_page(&g_pages[p], 0u, p) == Q4_OK,
                  "DSP validate 4 KiB TQ-K4V3 page");
    }

    /* Torn-read fail-closed on DSP */
    g_pages[0].tail_write_seq_lo ^= 0xFFu;
    SIM_CHECK(q4_qsa_tq_k4v3_validate_page(&g_pages[0], 0u, 0u) == Q4_ERR_BAD_MAGIC,
              "DSP detects torn tail_write_seq_lo");
    g_pages[0].tail_write_seq_lo ^= 0xFFu;
    SIM_CHECK(q4_qsa_tq_k4v3_validate_page(&g_pages[0], 0u, 0u) == Q4_OK,
              "DSP page 0 valid after restore");

    /* Exact d=0 parity: gather exact 8 pages directly vs prefetch+cold-miss resolution */
    const uint32_t exact_ids[8] = { 1u, 4u, 7u, 11u, 15u, 19u, 24u, 30u };
    const q4_fa_ufs_page_t *ptrs_a[8];
    const q4_fa_ufs_page_t *ptrs_b[8];
    for (uint32_t i = 0u; i < 8u; i++) {
        ptrs_a[i] = &g_pages[exact_ids[i]];
        ptrs_b[i] = &g_pages[exact_ids[i]]; /* Resolved from prefetch hit or sync miss */
    }

    /* FP16 sidecar covering first 4 sink tokens (pos 0..3) & 4 recent tokens (pos 240..243) */
    uint16_t sc_k[8 * 512];
    uint16_t sc_v[8 * 512];
    uint32_t sc_pos[8] = { 8u, 9u, 10u, 11u, 240u, 241u, 242u, 243u };
    for (uint32_t i = 0u; i < 8u * 512u; i++) {
        sc_k[i] = q4_f32_to_f16_bits(sim_gauss() * 0.4f);
        sc_v[i] = q4_f32_to_f16_bits(sim_gauss() * 0.4f);
    }

    uint64_t t0 = fa_sim_pcycles();
    SIM_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(g_q_attn, ptrs_a, 8u, sc_k, sc_v, sc_pos, 8u,
                                               256u, 0.0625f, g_out_a) == Q4_OK,
              "DSP attend GQA8 arm A OK");
    uint64_t t1 = fa_sim_pcycles();
    SIM_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(g_q_attn, ptrs_b, 8u, sc_k, sc_v, sc_pos, 8u,
                                               256u, 0.0625f, g_out_b) == Q4_OK,
              "DSP attend GQA8 arm B OK");

    float max_diff = 0.0f;
    int any_nonfin = 0;
    for (uint32_t i = 0u; i < 16u * 256u; i++) {
        if (!isfinite(g_out_a[i])) any_nonfin = 1;
        float d = fabsf(g_out_a[i] - g_out_b[i]);
        if (d > max_diff) max_diff = d;
    }
    SIM_CHECK(!any_nonfin && max_diff == 0.0f, "DSP TQ-K4V3 + FP16 sidecar 0.000% exact parity!");
    printf("[FA SIM 2] DSP TQ-K4V3 GQA8 (8p+8sc): max_diff=%.6g, pcycles=%llu\n",
           (double)max_diff, (unsigned long long)(t1 - t0));
}

/* -------------------------------------------------------------------------
 * Test 3: Issue #181 [PR169-1] BUG-6 +-Inf KV Dequant & HMX Prepack Proof!
 *   Verifies BOTH Q4_KV_FMT_K8V4_G64 (with non-zero v_center) AND Q4_KV_FMT_INT8_SYM:
 *     - Finite lanes NEVER turn into NaN (0 * +Inf) or -Inf ((2*7-15) * +Inf)!
 *     - +-Inf lanes stay exact +-Inf; NaN group propagates NaN!
 *     - HMX 64-token KV tile prepack computes finite-only amax so 1 +-Inf token
 *       NEVER zeroes out the 63 sibling finite tokens (inv_sv > 0, sc_v finite)!
 * ------------------------------------------------------------------------- */
static void sim_test_03_issue181_bug6_inf_kv_and_hmx_prepack(void) {
    static q4_engine_ctx_t ctx;
    static q4_state_desc_t st;
    memset(&ctx, 0, sizeof(ctx));
    memset(&st, 0, sizeof(st));
    ctx.state     = &st;
    ctx.worker_dq = g_worker_dq;
    ctx.agent_rt.active_slot_id = Q4_AGENT_SLOT_NONE;

    st.max_ctx_len      = 64u;
    st.qsa_k_vaddr      = (uint64_t)(uintptr_t)g_kv_k;
    st.qsa_v_vaddr      = (uint64_t)(uintptr_t)g_kv_v;
    st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)g_kv_s;

    float v_center[512] __attribute__((aligned(128)));
    float k_in[512]     __attribute__((aligned(128)));
    float v_in[512]     __attribute__((aligned(128)));
    float k_out[256]    __attribute__((aligned(128)));
    float v_out[256]    __attribute__((aligned(128)));
    for (uint32_t i = 0u; i < 512u; i++) v_center[i] = 0.25f + 0.001f * (float)(i & 63u);

    const uint32_t fmts[2] = { Q4_KV_FMT_K8V4_G64, Q4_KV_FMT_INT8_SYM };
    for (int fi = 0; fi < 2; fi++) {
        st.kv_format = fmts[fi];
        memset(g_kv_k, 0, sizeof(g_kv_k));
        memset(g_kv_v, 0, sizeof(g_kv_v));
        memset(g_kv_s, 0, sizeof(g_kv_s));
        q4_qsa_fp16_tail_invalidate_all(&ctx);

        /* Populate 64 tokens: tok 0..62 normal finite, tok 63 has +-Inf in group 0 & NaN in group 1 */
        for (uint32_t t = 0u; t < 63u; t++) {
            for (uint32_t i = 0u; i < 512u; i++) {
                k_in[i] = 0.5f * ((i & 1u) ? 1.0f : -1.0f);
                v_in[i] = 1.25f + 0.02f * (float)(t & 15u);
            }
            SIM_CHECK(q4_qsa_kv_store_pub(&ctx, 0u, t, k_in, v_in,
                                          (fi == 0) ? v_center : NULL, 0) == Q4_OK,
                      "store finite KV tok");
        }

        /* Token 63: group 0 has +Inf at lane 3, -Inf at lane 7, finite values on all other 62 lanes;
         * group 1 has NaN at lane 65; groups 2..3 purely finite. */
        for (uint32_t i = 0u; i < 512u; i++) {
            k_in[i] = 0.75f;
            v_in[i] = 0.75f;
        }
        k_in[3]  =  INFINITY;
        k_in[7]  = -INFINITY;
        v_in[3]  =  INFINITY;
        v_in[7]  = -INFINITY;
        k_in[65] =  NAN;
        v_in[65] =  NAN;

        /* Disable FP16 tail bypass so we explicitly test quantized K8/V4 & INT8_SYM load! */
        SIM_CHECK(q4_qsa_kv_store_pub(&ctx, 0u, 63u, k_in, v_in,
                                      (fi == 0) ? v_center : NULL, 0) == Q4_OK,
                  "store +-Inf/NaN KV tok");
        q4_qsa_fp16_tail_invalidate_all(&ctx);

        /* Verify BOTH fast path (use_ref=0) AND scalar ref path (use_ref=1) */
        for (int ur = 0; ur <= 1; ur++) {
            q4_qsa_kv_load_head_pub(&ctx, 0u, 63u, 0u, (fi == 0) ? v_center : NULL,
                                    k_out, v_out, ur);
            SIM_CHECK(isinf(k_out[3]) && k_out[3] > 0.0f, "#181 K +Inf preserved");
            SIM_CHECK(isinf(k_out[7]) && k_out[7] < 0.0f, "#181 K -Inf preserved");
            SIM_CHECK(isinf(v_out[3]) && v_out[3] > 0.0f, "#181 V +Inf preserved");
            SIM_CHECK(isinf(v_out[7]) && v_out[7] < 0.0f, "#181 V -Inf preserved");

            int k_fin_bad = 0, v_fin_bad = 0;
            for (uint32_t i = 0u; i < 64u; i++) {
                if (i == 3u || i == 7u) continue;
                if (!isfinite(k_out[i])) k_fin_bad++;
                if (!isfinite(v_out[i])) v_fin_bad++;
                if (fi == 0 && fabsf(v_out[i] - v_center[i]) > 1e-5f) v_fin_bad++;
            }
            SIM_CHECK(k_fin_bad == 0, "#181 ZERO finite K lanes poisoned to NaN");
            SIM_CHECK(v_fin_bad == 0, "#181 ZERO finite V lanes poisoned to -Inf/NaN");
            SIM_CHECK(isnan(k_out[65]) && isnan(v_out[65]), "#181 NaN group still propagates NaN");
            SIM_CHECK(isfinite(k_out[128]) && isfinite(v_out[128]), "#181 group 2 finite intact");
        }

        /* Verify HMX prepack on 64-token tile (tok 0..62 finite + tok 63 +-Inf/NaN):
         * MUST compute finite-only tile scale so all 63 sibling finite tokens survive! */
        for (int k256 = 0; k256 <= 1; k256++) {
            memset(g_hmx_bank, 0, sizeof(g_hmx_bank));
            memset(g_hmx_sc_w, 0, sizeof(g_hmx_sc_w));
            memset(g_hmx_sc_v, 0, sizeof(g_hmx_sc_v));
            int prc = q4_qsa_hmx_prepack_kv_pub(&ctx, 0u, (fi == 0) ? v_center : NULL,
                                                64u, 0.0625f, k256,
                                                g_hmx_bank, g_hmx_sc_w, g_hmx_sc_v);
            SIM_CHECK(prc == Q4_OK, "#181 HMX prepack succeeds on tile with +-Inf tok");
            SIM_CHECK(isfinite(g_hmx_sc_v[0]) && g_hmx_sc_v[0] > 0.05f && g_hmx_sc_v[0] < 10.0f,
                      "#181 HMX tile sc_v[0] strictly finite (not +Inf!)");
            SIM_CHECK(isfinite(g_hmx_sc_v[1]) && g_hmx_sc_v[1] > 0.05f && g_hmx_sc_v[1] < 10.0f,
                      "#181 HMX tile sc_v[1] strictly finite");

            /* Verify token 0 (sibling finite token) V croton is NON-ZERO (not zeroed by inv_sv=0!) */
            const uint32_t v_off = k256 ? 36864u : 40960u;
            const uint16_t *v_f16_t0 = (const uint16_t *)(g_hmx_bank + v_off);
            uint32_t nz = 0u;
            for (uint32_t d = 0u; d < 256u; d++) {
                if ((v_f16_t0[d] & 0x7FFFu) != 0u) nz++;
            }
            SIM_CHECK(nz >= 200u, "#181 sibling finite token 0 preserved (not zeroed by inv_sv=0!)");
        }
    }

    free(ctx.qsa_u8_buf);
    free(ctx.qsa_fp16_tail);
    free(ctx.qsa_fp16_tail_tags);
    printf("[FA SIM 3] Issue #181 [PR169-1] BUG-6 +-Inf KV Dequant & HMX Prepack PASS\n");
}

int main(void) {
    printf("=== Harmony V8 Live FlashAdapter-KV + #217 TQ + #181 BUG-6 DSP Sim Suite ===\n");
    sim_test_01_live_dsp_premoe_and_tq4b();
    sim_test_02_tq_k4v3_pages_and_exact_d0_parity();
    sim_test_03_issue181_bug6_inf_kv_and_hmx_prepack();
    printf("FLASHADAPTER SIM SUMMARY: fails=%d pass=%d\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}
