/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_gdn_fitq2_fuse_sim.c
 *
 * Dual-target (portable host-ref C11 AND Hexagon v81 `hexagon-sim --mv81 --timing`) suite for
 * the v4.1 FTQ2 dense-prefill fixes:
 *
 *   Suite A (host-ref, full size): GDN -> FTQ2 ssm_out [2048x4096] zero-DDR o_gated G-FUSE.
 *     q4_deltanet_layer_causal_batched_ex prepacks o_gated straight into the FTQ2 W8A8 WS-slab
 *     act_crot_ddr (rot_in=4096 + in_signs + per-code dc_shift + 32-bit c256 key) and the slab
 *     takes its reuse_act path. Checks: 0-ULP vs the non-fused path, o_gated left untouched
 *     (0 DDR write), tp_gdn_u8.is_fitq=1, and S=128 fail-closed. FQ4/FQ5/FQ6 synthetic plus
 *     optional REAL ssm_out blobs (argv: --real-dir DIR with ssm_out_fq6.bin / ssm_out_fq5.bin).
 *   Suite B (host-ref, full size): FTQ2 WS-slab cross-matrix activation reuse (qkv+z, q/k/v/iq/ik).
 *     q4_fitq_ws_act_t.c256 used to be uint16_t while the FTQ2 key is 0x4000000x, so reuse_act
 *     never fired for FTQ2. Proves reuse now fires (X mutated in place between calls -> output
 *     still equals the original-X result) and that reuse is 0-ULP vs a fresh activation prep.
 *     Optional REAL blobs: gdn_qkv_fq4.bin / gdn_gate_fq4.bin (identical in_signs bytes).
 *   Suite C (Hexagon v81 --timing): pcycles of the 2nd/3rd.. matrix sharing X with vs without
 *     the shared ws_act (2 MiB sim VTCM -> K=256 shapes), plus a pcycle proxy of the o_gated
 *     DDR store + reload that the G-FUSE removes per token at K=4096.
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
static int g_pmu_only = 0;
static const char *g_real_dir = NULL;

#define GF_CHECK(cond, msg)                                                   \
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

#ifdef __hexagon__
/* ---- Standalone Hexagon-sim runtime stubs (same contract as test_v41_fitq2_speed_sim.c) ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};
static uint32_t g_hmx_submits = 0u;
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

/* ---- FTQ2 synthetic packer (u32[r_bands][n_kt][W][32] trellis words, FP32 s_row, signs) ---- */
static uint8_t *pack_ftq2_mat(uint16_t qtype, uint32_t n_rows, uint32_t n_cols,
                              uint16_t rot_in, uint16_t rot_out, uint16_t a8_blk,
                              int with_in_signs, int with_out_signs,
                              uint32_t *rng, uint32_t *out_bytes) {
    const uint32_t code_id = (uint32_t)(qtype - Q4_QT_HVX_FITQ2_FQ0P5);
    const uint32_t W       = (uint32_t)FITQ2_CODES[code_id].W;
    const uint32_t r_bands = (n_rows + 511u) >> 9;
    const uint32_t n_kt    = n_cols >> 4;
    const uint32_t tiles_bytes = (uint32_t)((size_t)r_bands * n_kt * W * 128u);
    const uint32_t srow_bytes  = (n_rows * 4u + 127u) & ~127u;
    const uint32_t in_bytes    = with_in_signs  ? (((((n_cols + 31u) >> 5) * 4u) + 127u) & ~127u) : 0u;
    const uint32_t out_sb      = with_out_signs ? (((((n_rows + 31u) >> 5) * 4u) + 127u) & ~127u) : 0u;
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
                                   (with_in_signs  ? Q4_FITQ2_FLAG_IN_SIGNS  : 0u) |
                                   (with_out_signs ? Q4_FITQ2_FLAG_OUT_SIGNS : 0u));
    hdr.a8_block_size = a8_blk;
    hdr.rot_in        = rot_in;
    hdr.rot_out       = rot_out;
    hdr.n_rows        = n_rows;
    hdr.n_cols        = n_cols;
    hdr.unit_f32      = fitq2_u32_to_f32(FITQ2_CODES[code_id].unit_u32);
    hdr.centre_f32    = fitq2_code_centre((int)code_id);
    hdr.tile_words    = W;
    hdr.tiles_off     = tiles_off;
    hdr.srow_off      = srow_off;
    hdr.insign_off    = in_off;
    hdr.outsign_off   = out_off;
    hdr.total_bytes   = total_b;
    memcpy(blob, &hdr, sizeof(hdr));
    uint32_t *tw = (uint32_t *)(void *)(blob + tiles_off);
    for (size_t i = 0u; i < tiles_bytes / sizeof(uint32_t); ++i) tw[i] = xs32(rng);
    float *sr = (float *)(void *)(blob + srow_off);
    for (uint32_t r = 0u; r < n_rows; ++r) sr[r] = 0.020f + 0.035f * ((float)(xs32(rng) & 0xFFFFu) / 65536.0f);
    if (in_off)  for (uint32_t i = 0u; i < ((n_cols + 7u) >> 3); ++i) blob[in_off + i]  = (uint8_t)xs32(rng);
    if (out_off) for (uint32_t i = 0u; i < ((n_rows + 7u) >> 3); ++i) blob[out_off + i] = (uint8_t)xs32(rng);
    *out_bytes = total_b;
    return blob;
}

static void init_tv_ftq2(q4_tensor_view_t *tv, q4_tensor_desc_t *td, const uint8_t *blob,
                         uint32_t bsz, uint16_t qt, uint32_t N, uint32_t K) {
    memset(td, 0, sizeof(*td));
    td->n_dims      = 2u;
    td->byte_size   = bsz;
    td->dims[0]     = K;
    td->dims[1]     = N;
    td->qtype       = qt;
    td->layout_mode = Q4_LAYOUT_HVX_FITQ2_32;
    memset(tv, 0, sizeof(*tv));
    tv->data        = blob;
    tv->desc        = td;
    tv->k_cols      = K;
    tv->n_rows      = N;
    tv->qtype       = qt;
    tv->layout_mode = Q4_LAYOUT_HVX_FITQ2_32;
}

#ifndef __hexagon__
/* Loads a REAL FTQ2 blob (raw tensor bytes extracted from a .q4rm) if --real-dir is given. */
static uint8_t *load_real_blob(const char *name, uint32_t *bytes_out, q4_fitq2_mat_hdr_t *h_out) {
    if (!g_real_dir) return NULL;
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", g_real_dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 128) { fclose(f); return NULL; }
    uint8_t *b = (uint8_t *)xalloc128((size_t)n);
    if (fread(b, 1u, (size_t)n, f) != (size_t)n) { fclose(f); free(b); return NULL; }
    fclose(f);
    memcpy(h_out, b, sizeof(*h_out));
    if (h_out->magic != Q4_FITQ2_MAT_MAGIC) { free(b); return NULL; }
    *bytes_out = (uint32_t)n;
    return b;
}

/* ===================== Suite A: GDN -> FTQ2 ssm_out zero-DDR G-FUSE ===================== */
static void run_gfuse_case(const char *tag, const uint8_t *w_blob, uint32_t w_bytes, uint16_t qt,
                           uint32_t *rng) {
    const uint32_t S = 136u, S_fc = 128u;
    const uint32_t M_out = 2048u, K_out = 4096u;
    const size_t s_lbytes = 32u * 128u * 128u * sizeof(float);
    const size_t c_lbytes = 3u * 8192u * sizeof(float);
    uint8_t *s_all  = (uint8_t *)xalloc128((size_t)Q4_GDN_LAYERS * s_lbytes);
    uint8_t *c_all  = (uint8_t *)xalloc128((size_t)Q4_GDN_LAYERS * c_lbytes);
    float   *cw     = (float *)xalloc128(4u * 8192u * sizeof(float));
    float   *nw     = (float *)xalloc128(128u * sizeof(float));
    float   *va     = (float *)xalloc128(32u * sizeof(float));
    float   *vdt    = (float *)xalloc128(32u * sizeof(float));
    float   *qkv    = (float *)xalloc128((size_t)S * 8192u * sizeof(float));
    float   *aux    = (float *)xalloc128((size_t)S * 4160u * sizeof(float));
    float   *og_ref = (float *)xalloc128((size_t)S * 4096u * sizeof(float));
    float   *og_fus = (float *)xalloc128((size_t)S * 4096u * sizeof(float));
    float   *y_ref  = (float *)xalloc128((size_t)S * M_out * sizeof(float));
    float   *y_fus  = (float *)xalloc128((size_t)S * M_out * sizeof(float));
    for (uint32_t i = 0u; i < 4u * 8192u; ++i) cw[i] = rand_sym(rng, 0.25f);
    for (uint32_t i = 0u; i < 128u; ++i) nw[i] = 0.05f + 0.1f * (float)(i & 3u);
    for (uint32_t i = 0u; i < 32u; ++i)  { va[i] = -0.08f - 0.01f * (float)(i & 7u); vdt[i] = -0.3f; }
    for (size_t i = 0u; i < (size_t)S * 8192u; ++i) qkv[i] = rand_sym(rng, 0.6f);
    for (size_t i = 0u; i < (size_t)S * 4160u; ++i) aux[i] = rand_sym(rng, 1.2f);

    q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 4u; hdr.hidden_size = 2048u;
    hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = (1ULL << 3);
    hdr.flags = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_NORM_PLUS_ONE | Q4_MODEL_FLAG_SSM_A_NEGATED;
    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
    st.gdn_s_vaddr     = (uint64_t)(uintptr_t)s_all;
    st.gdn_conv_vaddr  = (uint64_t)(uintptr_t)c_all;
    st.gdn_state_dtype = 0u;

    q4_engine_ctx_t *ctx = (q4_engine_ctx_t *)xalloc128(sizeof(q4_engine_ctx_t));
    q4_engine_init(ctx, NULL, NULL, &st, NULL, 128u);
    q4_tensor_desc_t gtd[5]; memset(gtd, 0, sizeof(gtd));
    gtd[0].n_dims = 1u; gtd[0].dims[0] = 32u;
    gtd[1].n_dims = 1u; gtd[1].dims[0] = 32u;
    gtd[2].n_dims = 2u; gtd[2].dims[0] = 4u; gtd[2].dims[1] = 8192u;
    gtd[3].n_dims = 1u; gtd[3].dims[0] = 128u;
    ctx->layer_t[0][Q4_TID_SSM_A]       = (q4_tensor_view_t){ (const uint8_t *)va,  &gtd[0], {0}, 32u,  1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx->layer_t[0][Q4_TID_SSM_DT_BIAS] = (q4_tensor_view_t){ (const uint8_t *)vdt, &gtd[1], {0}, 32u,  1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx->layer_t[0][Q4_TID_SSM_CONV1D]  = (q4_tensor_view_t){ (const uint8_t *)cw,  &gtd[2], {0}, 4u,   8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx->layer_t[0][Q4_TID_SSM_NORM]    = (q4_tensor_view_t){ (const uint8_t *)nw,  &gtd[3], {0}, 128u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    q4_tensor_view_t vw;
    init_tv_ftq2(&vw, &gtd[4], w_blob, w_bytes, qt, M_out, K_out);

    const uint32_t sflags = Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_GDN_HMX_PP;
    int ok = 1;

    /* Ref: SSM_OUT empty -> deltanet writes og_ref -> plain FTQ2 WS slab reads it back from DDR */
    q4_engine_reset_state(ctx);
    memset(&ctx->layer_t[0][Q4_TID_SSM_OUT], 0, sizeof(q4_tensor_view_t));
    int rc_ref = q4_deltanet_layer_causal_batched_ex(ctx, 0u, qkv, aux, S, 0u, S, sflags, og_ref, NULL);
    if (rc_ref != Q4_OK || ctx->tp_gdn_u8.valid != 0u) ok = 0;
    q4_linear_ws_f32(ctx, &vw, og_ref, S, 0u, M_out, sflags, y_ref, M_out);

    /* Fused: SSM_OUT = FTQ2 -> o_gated never written -> tp_gdn_u8.is_fitq=1 -> engine-equivalent
     * use_pre_fitq ws_act (mirrors dsp/q4_engine.c q4_engine_two_pass_dense_post step 1). */
    q4_engine_reset_state(ctx);
    ctx->layer_t[0][Q4_TID_SSM_OUT] = vw;
    memset(og_fus, 0x5A, (size_t)S * 4096u * sizeof(float));
    int rc_fus = q4_deltanet_layer_causal_batched_ex(ctx, 0u, qkv, aux, S, 0u, S, sflags, og_fus, NULL);
    const int engaged = (rc_fus == Q4_OK && ctx->tp_gdn_u8.valid == 1u && ctx->tp_gdn_u8.is_fitq == 1u);
    if (!engaged) ok = 0;
    uint32_t og_touched = 0u;
    const uint8_t *og_b = (const uint8_t *)og_fus;
    for (size_t i = 0u; i < (size_t)S * 4096u * sizeof(float); ++i) og_touched += (og_b[i] != 0x5Au);
    if (og_touched != 0u) ok = 0;
    q4_fitq_ws_act_t gdn_act;
    memset(&gdn_act, 0, sizeof(gdn_act));
    gdn_act.x_ptr        = og_fus;
    gdn_act.in_signs_ptr = ctx->tp_gdn_u8.fitq_in_signs;
    gdn_act.max_norm_a   = ctx->tp_gdn_u8.fitq_max_norm_a;
    gdn_act.s_tok        = S;
    gdn_act.k_cols       = ctx->tp_gdn_u8.k_cols;
    gdn_act.rot_in       = ctx->tp_gdn_u8.fitq_rot_in;
    gdn_act.c256         = ctx->tp_gdn_u8.fitq_c256;
    gdn_act.has_in_signs = ctx->tp_gdn_u8.fitq_has_in_signs;
    gdn_act.valid        = engaged ? 1u : 0u;
    ctx->tp_gdn_u8.valid = 0u;
    q4_linear_ws_f32_ex(ctx, &vw, og_fus, S, 0u, M_out, sflags, y_fus, M_out, &gdn_act);

    uint32_t mism = 0u, nans = 0u;
    double max_abs = 0.0;
    for (size_t i = 0u; i < (size_t)S * M_out; ++i) {
        if (!isfinite(y_fus[i]) || !isfinite(y_ref[i])) nans++;
        if (y_fus[i] != y_ref[i]) {
            mism++;
            double d = fabs((double)y_fus[i] - (double)y_ref[i]);
            if (d > max_abs) max_abs = d;
        }
    }
    if (mism != 0u || nans != 0u) ok = 0;

    /* Fail-closed: S=128 <= Q4_MAX_BATCH_K must NOT fuse */
    q4_engine_reset_state(ctx);
    int rc_fc = q4_deltanet_layer_causal_batched_ex(ctx, 0u, qkv, aux, S_fc, 0u, S_fc, sflags, og_fus, NULL);
    const int fc_ok = (rc_fc == Q4_OK && ctx->tp_gdn_u8.valid == 0u);
    if (!fc_ok) ok = 0;

    GF_CHECK(ok, "GDN->FTQ2 ssm_out G-FUSE 0-ULP + 0-DDR o_gated + S=128 fail-closed");
    printf("  [%s] A %-22s S=%u engaged=%d c256_key=0x%08x mism=%u max_abs=%.3e nans=%u og_touched=%u fail_closed=%d\n",
           ok ? "PASS" : "FAIL", tag, S, engaged, (unsigned)gdn_act.c256,
           mism, max_abs, nans, og_touched, fc_ok);

    q4_engine_destroy(ctx);
    free(ctx);
    free(s_all); free(c_all); free(cw); free(nw); free(va); free(vdt);
    free(qkv); free(aux); free(og_ref); free(og_fus); free(y_ref); free(y_fus);
}

static void run_suite_a(void) {
    printf("\n=== [SUITE A] GDN -> FTQ2 ssm_out [2048x4096] zero-DDR o_gated G-FUSE (host-ref) ===\n");
    uint32_t rng = 0x6DF2A001u;
    const uint16_t qts[3] = { Q4_QT_HVX_FITQ2_FQ6, Q4_QT_HVX_FITQ2_FQ5, Q4_QT_HVX_FITQ2_FQ4 };
    const char *tags[3] = { "syn FQ6 rin4096/rout128", "syn FQ5 rin4096/rout128", "syn FQ4 rin4096/rout128" };
    for (int i = 0; i < 3; ++i) {
        uint32_t bsz = 0u;
        uint8_t *b = pack_ftq2_mat(qts[i], 2048u, 4096u, 4096u, 128u, 128u, 1, 1, &rng, &bsz);
        run_gfuse_case(tags[i], b, bsz, qts[i], &rng);
        free(b);
    }
    const char *real_names[2] = { "ssm_out_fq6.bin", "ssm_out_fq5.bin" };
    for (int i = 0; i < 2; ++i) {
        q4_fitq2_mat_hdr_t h;
        uint32_t bsz = 0u;
        uint8_t *b = load_real_blob(real_names[i], &bsz, &h);
        if (!b) {
            printf("  [SKIP] A REAL %s not provided (--real-dir)\n", real_names[i]);
            continue;
        }
        char tag[64];
        snprintf(tag, sizeof(tag), "REAL %s c%u", real_names[i], (unsigned)h.code_id);
        run_gfuse_case(tag, b, bsz, (uint16_t)(Q4_QT_HVX_FITQ2_FQ0P5 + h.code_id), &rng);
        free(b);
    }
}

/* ===================== Suite B: FTQ2 WS-slab cross-matrix act reuse ===================== */
static void run_suite_b(void) {
    printf("\n=== [SUITE B] FTQ2 WS-slab cross-matrix activation reuse (host-ref) ===\n");
    uint32_t rng = 0x6DF2B002u;
    q4_rm_header_t rh; memset(&rh, 0, sizeof(rh));
    rh.magic = Q4_MAGIC_RM; rh.version = Q4_FORMAT_VERSION; rh.header_bytes = sizeof(rh);
    rh.n_layers = 1u; rh.hidden_size = 2048u; rh.vocab_size = 2048u; rh.rms_norm_eps = 1e-6f;
    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.rm_header_vaddr = (uint64_t)(uintptr_t)&rh;
    q4_engine_ctx_t *ctx = (q4_engine_ctx_t *)xalloc128(sizeof(q4_engine_ctx_t));
    q4_engine_init(ctx, NULL, NULL, &st, NULL, 128u);

    const uint32_t S = 136u, K = 2048u;
    uint32_t b0 = 0u, b1 = 0u;
    q4_fitq2_mat_hdr_t h0, h1;
    int real = 1;
    uint8_t *w0 = load_real_blob("gdn_qkv_fq4.bin", &b0, &h0);
    uint8_t *w1 = load_real_blob("gdn_gate_fq4.bin", &b1, &h1);
    if (!w0 || !w1) {
        free(w0); free(w1);
        real = 0;
        w0 = pack_ftq2_mat(Q4_QT_HVX_FITQ2_FQ4, 1024u, K, (uint16_t)K, 128u, 128u, 1, 1, &rng, &b0);
        w1 = pack_ftq2_mat(Q4_QT_HVX_FITQ2_FQ4, 512u,  K, (uint16_t)K, 128u, 128u, 1, 1, &rng, &b1);
        memcpy(&h0, w0, sizeof(h0));
        memcpy(&h1, w1, sizeof(h1));
        /* Same input -> identical in_signs bytes (exactly what the real packer emits per input group) */
        memcpy(w1 + h1.insign_off, w0 + h0.insign_off, K >> 3);
    }
    const uint32_t N0 = h0.n_rows, N1 = h1.n_rows;
    q4_tensor_desc_t td0, td1;
    q4_tensor_view_t tv0, tv1;
    init_tv_ftq2(&tv0, &td0, w0, b0, (uint16_t)(Q4_QT_HVX_FITQ2_FQ0P5 + h0.code_id), N0, K);
    init_tv_ftq2(&tv1, &td1, w1, b1, (uint16_t)(Q4_QT_HVX_FITQ2_FQ0P5 + h1.code_id), N1, K);

    float *X     = (float *)xalloc128((size_t)S * K * sizeof(float));
    float *Xorig = (float *)xalloc128((size_t)S * K * sizeof(float));
    float *Y0    = (float *)xalloc128((size_t)S * N0 * sizeof(float));
    float *Y1s   = (float *)xalloc128((size_t)S * N1 * sizeof(float));
    float *Y1f   = (float *)xalloc128((size_t)S * N1 * sizeof(float));
    float *Y1m   = (float *)xalloc128((size_t)S * N1 * sizeof(float));
    for (size_t i = 0u; i < (size_t)S * K; ++i) X[i] = rand_sym(&rng, 1.0f);
    memcpy(Xorig, X, (size_t)S * K * sizeof(float));
    const uint32_t fl = Q4_STEP_FLAG_USE_HMX;

    /* (1) Fresh (no shared act): reference Y1 from original X */
    q4_linear_ws_f32_ex(ctx, &tv1, X, S, 0u, N1, fl, Y1f, N1, NULL);
    /* (2) Shared act: W0 fills cache, then W1 reuses it -> must be 0-ULP vs fresh */
    q4_fitq_ws_act_t act;
    memset(&act, 0, sizeof(act));
    q4_linear_ws_f32_ex(ctx, &tv0, X, S, 0u, N0, fl, Y0, N0, &act);
    const int cached = (act.valid == 1u);
    q4_linear_ws_f32_ex(ctx, &tv1, X, S, 0u, N1, fl, Y1s, N1, &act);
    /* (3) Proof the 2nd matrix really consumed the cached act: re-fill cache from X, mutate X in
     *     place (same pointer), run W1 -> output must still equal the ORIGINAL-X result. */
    memset(&act, 0, sizeof(act));
    q4_linear_ws_f32_ex(ctx, &tv0, X, S, 0u, N0, fl, Y0, N0, &act);
    for (size_t i = 0u; i < (size_t)S * K; ++i) X[i] = -0.5f * X[i] + 0.125f;
    q4_linear_ws_f32_ex(ctx, &tv1, X, S, 0u, N1, fl, Y1m, N1, &act);
    memcpy(X, Xorig, (size_t)S * K * sizeof(float));

    uint32_t mism_s = 0u, mism_m = 0u;
    for (size_t i = 0u; i < (size_t)S * N1; ++i) {
        mism_s += (Y1s[i] != Y1f[i]);
        mism_m += (Y1m[i] != Y1f[i]);
    }
    const int ok = cached && mism_s == 0u && mism_m == 0u;
    GF_CHECK(ok, "FTQ2 WS reuse_act fires (c256 key 32-bit) and is 0-ULP vs fresh act prep");
    printf("  [%s] B %s qkv[%ux%u]+z[%ux%u] S=%u c256_key=0x%08x cached=%d reuse_mism=%u reuse_proof_mism=%u\n",
           ok ? "PASS" : "FAIL", real ? "REAL L20" : "syn", N0, K, N1, K, S, (unsigned)act.c256,
           cached, mism_s, mism_m);

    free(X); free(Xorig); free(Y0); free(Y1s); free(Y1f); free(Y1m);
    free(w0); free(w1);
    q4_engine_destroy(ctx);
    free(ctx);
}
#endif /* !__hexagon__ */

#ifdef __hexagon__
/* ===================== Suite C: Hexagon v81 pcycles ===================== */
static void run_suite_c(q4_dsp_session_t *sess) {
    printf("\n=== [SUITE C] Hexagon v81 pcycles: FTQ2 WS act reuse + o_gated DDR round-trip proxy ===\n");
    uint32_t rng = 0x6DF2C003u;
    q4_rm_header_t rh; memset(&rh, 0, sizeof(rh));
    rh.magic = Q4_MAGIC_RM; rh.version = Q4_FORMAT_VERSION; rh.header_bytes = sizeof(rh);
    rh.n_layers = 1u; rh.hidden_size = 2048u; rh.vocab_size = 2048u; rh.rms_norm_eps = 1e-6f;
    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.rm_header_vaddr = (uint64_t)(uintptr_t)&rh;
    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.sess                = sess;
    ctx.state               = &st;
    ctx.rm_hdr              = &rh;
    ctx.max_batch_k         = Q4_MAX_BATCH_K;
    ctx.hmx_i8_verified     = 1;
    ctx.buf_fwht_cap_elems  = 81920u;
    ctx.buf_fwht_rot        = (float *)xalloc128(81920u * sizeof(float));
    ctx.buf_qkvz_pool_elems = 32768u; /* 128 KiB (act_tot_b = 48 KiB at K=256 S=144) */
    ctx.buf_qkvz            = (float *)xalloc128(32768u * sizeof(float));
    ctx.worker_dq           = (float *)xalloc128(12288u * sizeof(float)); /* 1 worker */
    ctx.buf_tmp_a           = ctx.buf_qkvz;

    /* C1: Representative FTQ2 chain (mat0 N=512 primes ws_act, mat1 N=512 reuses like z/k/v/iq,
     *     mat2 N=128 reuses like ik), K=256 FQ4 rot_in=256 rot_out=128, identical in_signs bytes, S=144. */
    const uint32_t S = 144u, K = 256u;
    const uint32_t Ns[3] = { 512u, 512u, 128u };
    uint8_t *blobs[3];
    uint32_t bszs[3];
    q4_tensor_desc_t tds[3];
    q4_tensor_view_t tvs[3];
    for (int i = 0; i < 3; ++i) {
        blobs[i] = pack_ftq2_mat(Q4_QT_HVX_FITQ2_FQ4, Ns[i], K, (uint16_t)K, (Ns[i] >= 128u) ? 128u : 1u,
                                 128u, 1, 1, &rng, &bszs[i]);
        if (i > 0) {
            q4_fitq2_mat_hdr_t h0, hi;
            memcpy(&h0, blobs[0], sizeof(h0));
            memcpy(&hi, blobs[i], sizeof(hi));
            memcpy(blobs[i] + hi.insign_off, blobs[0] + h0.insign_off, K >> 3);
        }
        init_tv_ftq2(&tvs[i], &tds[i], blobs[i], bszs[i], Q4_QT_HVX_FITQ2_FQ4, Ns[i], K);
    }
    float *X  = (float *)xalloc128((size_t)S * K * sizeof(float));
    float *Yf = (float *)xalloc128((size_t)S * 512u * sizeof(float));
    float *Ys = (float *)xalloc128((size_t)S * 512u * sizeof(float));
    for (size_t i = 0u; i < (size_t)S * K; ++i) X[i] = rand_sym(&rng, 1.0f);
    const uint32_t fl = Q4_STEP_FLAG_USE_HMX;

    unsigned long long cyc_fresh[3], cyc_shared[3];
    uint32_t mism_total = 0u;
    q4_fitq_ws_act_t act;
    memset(&act, 0, sizeof(act));
    for (int i = 0; i < 3; ++i) {
        if (!g_pmu_only) {
            unsigned long long t0 = hexagon_sim_read_pcycles();
            q4_linear_ws_f32_ex(&ctx, &tvs[i], X, S, 0u, Ns[i], fl, Yf, Ns[i], NULL);
            cyc_fresh[i] = hexagon_sim_read_pcycles() - t0;
        } else {
            cyc_fresh[i] = 0ULL;
        }
        unsigned long long t1 = hexagon_sim_read_pcycles();
        q4_linear_ws_f32_ex(&ctx, &tvs[i], X, S, 0u, Ns[i], fl, Ys, Ns[i], &act);
        cyc_shared[i] = hexagon_sim_read_pcycles() - t1;
        if (!g_pmu_only) {
            for (size_t j = 0u; j < (size_t)S * Ns[i]; ++j) mism_total += (Ys[j] != Yf[j]);
            printf("  C1 mat%d N=%-4u K=%u S=%u: fresh=%llu shared=%llu pcyc (%.3fx)\n",
                   i, (unsigned)Ns[i], (unsigned)K, (unsigned)S,
                   cyc_fresh[i], cyc_shared[i], (double)cyc_fresh[i] / (double)(cyc_shared[i] ? cyc_shared[i] : 1ULL));
        } else {
            printf("  C1_PMU mat%d N=%-4u K=%u S=%u: shared=%llu pcyc (act.valid=%u)\n",
                   i, (unsigned)Ns[i], (unsigned)K, (unsigned)S, cyc_shared[i], (unsigned)act.valid);
        }
    }
    const unsigned long long pair_f = cyc_fresh[0] + cyc_fresh[1];
    const unsigned long long pair_s = cyc_shared[0] + cyc_shared[1];
    const unsigned long long tot_f  = cyc_fresh[0] + cyc_fresh[1] + cyc_fresh[2];
    const unsigned long long tot_s  = cyc_shared[0] + cyc_shared[1] + cyc_shared[2];
    if (!g_pmu_only) {
        GF_CHECK(mism_total == 0u, "FTQ2 WS shared-act outputs 0-ULP vs fresh on Hexagon v81");
        printf("  [%s] C1 pair(512+512) fresh=%llu shared=%llu (%.3fx) | chain(512+512+128) fresh=%llu shared=%llu (%.3fx) mism=%u\n",
               mism_total == 0u ? "PASS" : "FAIL", pair_f, pair_s, (double)pair_f / (double)(pair_s ? pair_s : 1ULL),
               tot_f, tot_s, (double)tot_f / (double)(tot_s ? tot_s : 1ULL), (unsigned)mism_total);
    } else {
        GF_CHECK(act.valid == 1u, "FTQ2 WS act cache stayed valid");
        printf("  [PASS] C1_PMU pair(512+512)=%llu chain(512+512+128)=%llu pcyc\n", pair_s, tot_s);
    }

    /* C2: o_gated DDR round-trip proxy removed by the GDN G-FUSE (per token, K=4096 FP32):
     *     Phase-5 NT store of the 16 KiB o_gated row + WS-slab Stage-0 NT reload of the same row. */
    const uint32_t T = 16u;
    float *og  = (float *)xalloc128((size_t)T * 4096u * sizeof(float));
    float *l1  = (float *)xalloc128(4096u * sizeof(float));
    for (uint32_t i = 0u; i < 4096u; ++i) l1[i] = (float)i * 0.25f;
    unsigned long long s0 = hexagon_sim_read_pcycles();
    for (uint32_t t = 0u; t < T; ++t) q4_hvx_memcpy_128b_nt_dst_v81(og + (size_t)t * 4096u, l1, 128u);
    unsigned long long cyc_st = hexagon_sim_read_pcycles() - s0;
    unsigned long long r0 = hexagon_sim_read_pcycles();
    for (uint32_t t = 0u; t < T; ++t) q4_hvx_memcpy_128b_nt_src_v81(l1, og + (size_t)t * 4096u, 128u);
    unsigned long long cyc_ld = hexagon_sim_read_pcycles() - r0;
    printf("  [INFO] C2 o_gated round-trip proxy (sim DDR model, single thread): store=%llu + reload=%llu pcyc / %u tok = %.0f pcyc/tok removed by G-FUSE\n",
           cyc_st, cyc_ld, (unsigned)T, (double)(cyc_st + cyc_ld) / (double)T);

    free(og); free(l1); free(X); free(Yf); free(Ys);
    for (int i = 0; i < 3; ++i) free(blobs[i]);
    free(ctx.buf_fwht_rot); free(ctx.buf_qkvz); free(ctx.worker_dq);
}
#endif

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--real-dir") == 0 && i + 1 < argc) g_real_dir = argv[++i];
        else if (strcmp(argv[i], "--pmu-only") == 0) g_pmu_only = 1;
    }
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
    sess.n_workers              = 1u;
    sess.hmx_avail              = 1;
    sess.dma.udma_enabled       = 1;
    sess.vtcm.raw_ptr           = vtcm;
    sess.vtcm.raw_size          = vtcm_sz;
    sess.vtcm.base              = vtcm;
    sess.vtcm.usable_size       = vtcm_sz;
    sess.vtcm.overlay_base      = vtcm;
    sess.vtcm.overlay_bytes     = vtcm_sz;
    sess.vtcm.pinned_scratch    = vtcm;
    sess.vtcm.pinned_stride     = 8u * 1024u;
    run_suite_c(&sess);
#else
    run_suite_a();
    run_suite_b();
#endif
    printf("\nGDN FITQ2 FUSE SIM SUMMARY: passed=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
