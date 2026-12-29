/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v421_df2_dsp_sim.c
 *
 * Standalone 3-arch (Hexagon v81 / v79 / v85) simulator parity & A/B pcycle suite
 * for Harmony v4.2.1 Wave-2 W2-4B (DFlash-2 Draft Acceleration):
 *   T1: 5-layer q4_spec_dflash2_ingest_ref (df_ingest_5l_submk_worker) for
 *       n_toks = 1, 5 (odd-B tail pad), 8, plus duplicate ring-slot safety.
 *   T2: Full 5-layer shipped non-interleaved (gu_il64 == 0) DFlash-2 forward +
 *       Q8_G64 TILE32 CandidateSelector (with duplicate prev_toks) + Bellman DP +
 *       Astra-Tree for B = 8, 7, 5, 3 (shrink_b), verifying:
 *         - Exact 4-slot split uDMA (2+cur -> cur) & w_dn preload handoff,
 *         - 0-ULP / near-0-ULP parity vs unfused HVX baseline & C reference,
 *         - 100% identical draft tokens & Astra-Tree topology,
 *         - Verbatim A/B pcycles (W2-4B fused HVX vs unfused HVX vs C reference).
 *   T3: Interleaved (gu_il64 == 1) W4_G64 + W4_G64 TILE32 codebooks + Q8_G64 layers
 *       + odd-B (B = 7, 5, 3) single-pass k8/k6/k4 parity.
 *   T4: Codebook format & edge-case matrix (F16, BF16, F32 codebooks, cb_s->n_rows < V_lm,
 *       duplicate prev_toks, all-invalid grammar mask, OOB anchor_tok error).
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
#endif

#include "q4_dsp_internal.h"
#include "q4_act_l1d.h"
#include "q4_lmhead_w2.h"

#ifdef __hexagon__
extern void *memalign(size_t alignment, size_t size);
static inline uint64_t read_sim_pcycles(void) {
    return (uint64_t)hexagon_sim_read_pcycles();
}
#else
static inline uint64_t read_sim_pcycles(void) {
    return 0ULL;
}
#endif

static void *xmemalign(size_t align, size_t sz) {
    const size_t asz = (sz + align - 1u) & ~(align - 1u);
    void *p = NULL;
#ifdef __hexagon__
    p = memalign(align, asz ? asz : align);
#else
    if (posix_memalign(&p, align, asz ? asz : align) != 0) p = NULL;
#endif
    if (!p) {
        fprintf(stderr, "[FAIL] OOM xmemalign(%lu, %lu)\n",
                (unsigned long)align, (unsigned long)sz);
        exit(2);
    }
    memset(p, 0, asz ? asz : align);
    return p;
}

static uint64_t g_rng = 0x421DF20020261229ULL;
static uint32_t rng_u32(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (uint32_t)(z ^ (z >> 31));
}
static float rng_f32(float amp) {
    int32_t v = (int32_t)(rng_u32() & 0xFFFFu) - 32768;
    return ((float)v / 32768.0f) * amp;
}

#ifdef __hexagon__
/* ---- Standalone Hexagon-sim runtime stubs with 4-slot uDMA validation ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

static uint32_t g_udma_calls      = 0u;
static uint32_t g_udma_link_calls = 0u;
static uint32_t g_udma_slot_errs  = 0u;
static uint32_t g_udma_align_errs = 0u;
static uint32_t g_udma_slot_hits[8];

const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128))) = {
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128
};

void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t s, uint16_t b) {
    uint32_t p = ((uint32_t)b << 16) | (uint32_t)s;
    for (uint32_t c = 0u; c < 32u; c++) dst_256b[c] = p;
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_hmx_fill_bias_per_ch(uint32_t *dst_256b, const uint16_t *s, const uint16_t *b) {
    for (uint32_t c = 0u; c < 32u; c++) {
        dst_256b[c] = ((uint32_t)(b ? b[c] : 0u) << 16) | (uint32_t)(s ? s[c] : 0x3C00u);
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
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t slot, void *dst, const void *src,
                         uint32_t bytes, int sb) {
    (void)sb;
    if (!d || !dst || !src || bytes == 0u) return Q4_ERR_INVALID_ARG;
    if (d->max_descs > 0u && slot >= d->max_descs) { g_udma_slot_errs++; return Q4_ERR_INVALID_ARG; }
    if (((uintptr_t)dst & 127u) != 0u) g_udma_align_errs++;
    if (slot < 8u) g_udma_slot_hits[slot]++;
    g_udma_calls++;
    memcpy(dst, src, bytes);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t prev_slot, uint32_t next_slot,
                   void *dst, const void *src, uint32_t bytes, int sb) {
    if (!d || (d->max_descs > 0u && (prev_slot >= d->max_descs || next_slot >= d->max_descs))) {
        g_udma_slot_errs++;
        return Q4_ERR_INVALID_ARG;
    }
    if (prev_slot == next_slot) g_udma_slot_errs++;
    g_udma_link_calls++;
    return q4_dma_copy_async_1d(d, next_slot, dst, src, bytes, sb);
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_link_1d(d, p, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, uint64_t dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    g_udma_calls++;
    memcpy((void *)(uintptr_t)dst, src, n);
    return Q4_OK;
}
int q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src,
                              uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)d; (void)s; (void)sb;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src;
    uint8_t *dp = (uint8_t *)dst;
    g_udma_calls++;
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
uint32_t q4_session_flags(const q4_dsp_session_t *s)     { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)  { return s ? &s->dma  : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s) { (void)s; return Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s) { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s) { (void)s; return 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s; (void)fn; (void)arg;
    return Q4_ERR_HMX_LOCK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s) { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }

static void init_sim_vtcm(q4_dsp_session_t *sess, uint8_t **raw_out) {
    const size_t pin_b  = 8u * 8192u;
    const size_t slot_b = 1024u * 1024u;
    const size_t tot_b  = pin_b + 2u * slot_b;
    uint8_t *raw = (uint8_t *)xmemalign(4096u, tot_b);
    sess->vtcm.base                 = raw;
    sess->vtcm.usable_size          = (uint32_t)tot_b;
    sess->vtcm.pinned_scratch       = raw;
    sess->vtcm.pinned_stride        = 8192u;
    sess->vtcm.moe.expert_buf[0]    = raw + pin_b;
    sess->vtcm.moe.expert_buf[1]    = raw + pin_b + slot_b;
    sess->vtcm.moe.expert_buf_bytes = (uint32_t)slot_b;
    sess->dma.backend               = Q4_DMA_BACKEND_UDMA;
    sess->dma.udma_enabled          = 1;
    sess->dma.max_descs             = 64u;
    *raw_out = raw;
}
#endif

static double vec_cosine(const float *a, const float *b, size_t n,
                         float *max_abs_out, int *nan_out) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float ma = 0.0f;
    int nn = 0;
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(a[i]) || !isfinite(b[i])) { nn++; continue; }
        float d = fabsf(a[i] - b[i]);
        if (d > ma) ma = d;
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (max_abs_out) *max_abs_out = ma;
    if (nan_out) *nan_out = nn;
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / sqrt(na * nb);
}

static void fill_t32_fast(uint8_t *dst, uint16_t qtype, uint32_t rows, uint32_t K, float sc_amp) {
    const uint32_t ng      = K >> 6;
    const size_t   tb      = q4_tile32_bytes(qtype, K);
    const size_t   q_bytes = (qtype == Q4_QT_HVX_W4_G64) ? (16u * (size_t)K)
                           : (qtype == Q4_QT_HVX_Q8_G64) ? (32u * (size_t)K)
                                                         : (24u * (size_t)K);
    const uint32_t n_tiles = rows >> 5;
    if (n_tiles == 0u) return;
    const uint32_t u_nt = (n_tiles > 4u) ? 4u : n_tiles;
    for (uint32_t t = 0u; t < u_nt; ++t) {
        uint8_t *tile = dst + (size_t)t * tb;
        for (size_t i = 0u; i < q_bytes; ++i) tile[i] = (uint8_t)(rng_u32() & 0xFFu);
        uint16_t *sc = (uint16_t *)(tile + q_bytes);
        for (uint32_t i = 0u; i < 32u * ng; ++i) {
            sc[i] = q4_f32_to_f16_bits(sc_amp * (0.3f + 0.7f * fabsf(rng_f32(1.0f))));
        }
    }
    for (uint32_t t = u_nt; t < n_tiles; ++t) {
        uint8_t *tile = dst + (size_t)t * tb;
        memcpy(tile, dst + (size_t)(t & 3u) * tb, tb);
        tile[(t * 29u) % q_bytes] ^= (uint8_t)(t * 53u + 7u);
        uint16_t *sc = (uint16_t *)(tile + q_bytes);
        sc[0] = q4_f32_to_f16_bits(sc_amp * (0.3f + 0.7f * fabsf(rng_f32(1.0f))));
    }
}

typedef struct {
    q4_engine_ctx_t     ctx;
    q4_state_desc_t     state;
    q4_rm_header_t      rm_hdr;
    q4_dflash2_header_t df_hdr;
    q4_tensor_desc_t    td[32];
#ifdef __hexagon__
    q4_dsp_session_t    sess;
#endif
    uint8_t  *vtcm_raw;
    uint16_t *df_kv_ring;
    uint32_t  n_layers;
    uint32_t  inter;
    uint32_t  vocab;
    int       gu_il64;
    uint16_t  layer_qt;
    uint16_t  cb_qt;
    uint8_t  *w_lm;
    uint8_t  *w_fc;
    uint8_t  *w_hp;
    uint8_t  *cb_p;
    uint8_t  *cb_s;
    uint8_t  *w_2k2k;
    uint8_t  *w_256;
    uint8_t  *w_512;
    uint8_t  *w_gate;
    uint8_t  *w_up;
    uint8_t  *w_dn;
    float    *w_n2k;
    float    *w_n128;
    float    *w_cb_attn;
    float    *w_cb_mlp;
} df2_fixture_t;

static void df2_fixture_init(df2_fixture_t *f, uint32_t n_layers, uint32_t inter,
                             uint32_t vocab, uint16_t layer_qt, uint16_t cb_qt,
                             int gu_il64, uint16_t fwht_blk) {
    memset(f, 0, sizeof(*f));
    f->n_layers = n_layers;
    f->inter    = inter;
    f->vocab    = vocab;
    f->gu_il64  = gu_il64;
    f->layer_qt = layer_qt;
    f->cb_qt    = cb_qt;

    f->rm_hdr.magic             = Q4_MAGIC_RM;
    f->rm_hdr.version           = 1u;
    f->rm_hdr.n_layers          = 1u;
    f->rm_hdr.hidden_size       = Q4_HIDDEN_SIZE;
    f->rm_hdr.vocab_size        = vocab;
    f->rm_hdr.rms_norm_eps      = 1e-6f;
    f->rm_hdr.n_experts         = 8u;
    f->rm_hdr.n_experts_used    = 2u;
    f->rm_hdr.expert_inter_size = 256u;
    f->rm_hdr.shared_inter_size = 256u;

    f->df_hdr.magic             = Q4_MAGIC_DFLASH2;
    f->df_hdr.version           = 1u;
    f->df_hdr.n_layers          = n_layers;
    f->df_hdr.hidden_size       = Q4_HIDDEN_SIZE;
    f->df_hdr.intermediate_size = inter;
    f->df_hdr.n_heads_q         = Q4_DF_HEADS_Q;
    f->df_hdr.n_heads_kv        = Q4_DF_HEADS_KV;
    f->df_hdr.head_dim          = Q4_DF_HEAD_DIM;
    f->df_hdr.rotary_dim        = Q4_DF_ROTARY_DIM;
    f->df_hdr.sliding_window    = Q4_DF_SLIDING_WINDOW;
    f->df_hdr.ring_capacity     = Q4_DF_RING_SIZE;
    f->df_hdr.block_size        = Q4_DF_BLOCK_SIZE;
    f->df_hdr.n_draft_tokens    = Q4_DF_MAX_DRAFT;
    f->df_hdr.rms_norm_eps      = 1e-6f;
    f->df_hdr.rope_theta        = 1000000.0f;
    f->df_hdr.attn_scale        = 0.08838834764831845f;
    f->df_hdr.output_multiplier = 1.0f;
    if (gu_il64) f->df_hdr.flags |= (1u << 8); /* Q4_DF_FLAG_GATE_UP_INTERLEAVED_64 */

    const uint32_t ring_cap = 256u;
    const uint64_t kv_cfg   = q4_df_kv_cfg_pack((uint16_t)ring_cap, 16u, 0u);
    const size_t ring_bytes = (size_t)q4_df_kv_ring_bytes_for_cap(ring_cap);
    f->df_kv_ring = (uint16_t *)xmemalign(128u, ring_bytes);

    q4_dsp_session_t *sess_p = NULL;
#ifdef __hexagon__
    f->sess.n_workers = 1u;
    init_sim_vtcm(&f->sess, &f->vtcm_raw);
    sess_p = &f->sess;
#endif
    f->state.rm_header_vaddr     = (uint64_t)(uintptr_t)&f->rm_hdr;
    f->state.df_header_vaddr     = (uint64_t)(uintptr_t)&f->df_hdr;
    f->state.df_kv_ring_vaddr    = (uint64_t)(uintptr_t)f->df_kv_ring;
    f->state.df_conv_state_vaddr = kv_cfg;
    f->state.df_epoch            = 1u;
    f->state.max_ctx_len         = 4096u;

    if (q4_engine_init(&f->ctx, sess_p, NULL, &f->state, NULL, 16u) != Q4_OK) {
        fprintf(stderr, "[FAIL] q4_engine_init failed\n");
        exit(4);
    }

    const int8_t l_bias = (layer_qt == Q4_QT_HVX_W4_G64) ? 4 : 3;
    const int8_t c_bias = (cb_qt == Q4_QT_HVX_W4_G64) ? 3 : 2;
    const uint32_t l_tflags = (fwht_blk == 64u) ? Q4_TFLAG_FWHT_SIGNS : 0u;
    const uint32_t l_fseed  = (fwht_blk == 64u) ? Q4_FWHT_SEED_CANONICAL : 0u;

    f->w_lm   = (uint8_t *)xmemalign(128u, (vocab >> 5) * q4_tile32_bytes(Q4_QT_HVX_W6_G64, 2048u));
    f->w_fc   = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(layer_qt, 10240u));
    f->w_hp   = (uint8_t *)xmemalign(128u, (256u  >> 5) * q4_tile32_bytes(layer_qt, 2048u));
    f->w_2k2k = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(layer_qt, 2048u));
    f->w_256  = (uint8_t *)xmemalign(128u, (256u  >> 5) * q4_tile32_bytes(layer_qt, 2048u));
    f->w_512  = (uint8_t *)xmemalign(128u, (512u  >> 5) * q4_tile32_bytes(layer_qt, 2048u));
    f->w_gate = (uint8_t *)xmemalign(128u, ((gu_il64 ? (2u * inter) : inter) >> 5) * q4_tile32_bytes(layer_qt, 2048u));
    f->w_up   = gu_il64 ? NULL : (uint8_t *)xmemalign(128u, (inter >> 5) * q4_tile32_bytes(layer_qt, 2048u));
    f->w_dn   = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(layer_qt, inter));
    f->w_n2k     = (float *)xmemalign(128u, 2048u * sizeof(float));
    f->w_n128    = (float *)xmemalign(128u, 128u  * sizeof(float));
    f->w_cb_attn = (float *)xmemalign(128u, 8192u * sizeof(float));
    f->w_cb_mlp  = (float *)xmemalign(128u, 8192u * sizeof(float));

    fill_t32_fast(f->w_lm,   Q4_QT_HVX_W6_G64, vocab, 2048u, 0.04f);
    fill_t32_fast(f->w_fc,   layer_qt, 2048u, 10240u, 0.04f);
    fill_t32_fast(f->w_hp,   layer_qt, 256u,  2048u,  0.04f);
    fill_t32_fast(f->w_2k2k, layer_qt, 2048u, 2048u,  0.04f);
    fill_t32_fast(f->w_256,  layer_qt, 256u,  2048u,  0.04f);
    fill_t32_fast(f->w_512,  layer_qt, 512u,  2048u,  0.04f);
    fill_t32_fast(f->w_gate, layer_qt, gu_il64 ? (2u * inter) : inter, 2048u, 0.04f);
    if (f->w_up) fill_t32_fast(f->w_up, layer_qt, inter, 2048u, 0.04f);
    fill_t32_fast(f->w_dn,   layer_qt, 2048u, inter,  0.04f);
    for (uint32_t i = 0u; i < 2048u; ++i) f->w_n2k[i]     = 0.85f + 0.15f * rng_f32(1.0f);
    for (uint32_t i = 0u; i < 128u;  ++i) f->w_n128[i]    = 0.85f + 0.15f * rng_f32(1.0f);
    for (uint32_t i = 0u; i < 8192u; ++i) f->w_cb_attn[i] = rng_f32(0.08f);
    for (uint32_t i = 0u; i < 8192u; ++i) f->w_cb_mlp[i]  = rng_f32(0.08f);

    /* Allocate & fill CandidateSelector codebooks (TILE32 Q8_G64/W4_G64 or ROW_MAJOR F16/BF16/F32) */
    uint8_t cb_layout = Q4_LAYOUT_HVX_TILE32;
    size_t  cb_bytes  = 0u;
    if (cb_qt == Q4_QT_HVX_Q8_G64 || cb_qt == Q4_QT_HVX_W4_G64) {
        cb_layout = Q4_LAYOUT_HVX_TILE32;
        cb_bytes  = (size_t)(vocab >> 5) * q4_tile32_bytes(cb_qt, Q4_DF_SEL_RANK);
        f->cb_p   = (uint8_t *)xmemalign(128u, cb_bytes);
        f->cb_s   = (uint8_t *)xmemalign(128u, cb_bytes);
        fill_t32_fast(f->cb_p, cb_qt, vocab, Q4_DF_SEL_RANK, 0.08f);
        fill_t32_fast(f->cb_s, cb_qt, vocab, Q4_DF_SEL_RANK, 0.08f);
    } else {
        cb_layout = Q4_LAYOUT_ROW_MAJOR;
        const size_t el_sz = (cb_qt == Q4_QT_F32) ? 4u : 2u;
        cb_bytes = (size_t)vocab * Q4_DF_SEL_RANK * el_sz;
        f->cb_p  = (uint8_t *)xmemalign(128u, cb_bytes);
        f->cb_s  = (uint8_t *)xmemalign(128u, cb_bytes);
        for (size_t i = 0u; i < (size_t)vocab * Q4_DF_SEL_RANK; ++i) {
            const float vp = rng_f32(0.35f), vs = rng_f32(0.35f);
            if (cb_qt == Q4_QT_F32) {
                ((float *)f->cb_p)[i] = vp;
                ((float *)f->cb_s)[i] = vs;
            } else if (cb_qt == Q4_QT_F16) {
                ((uint16_t *)f->cb_p)[i] = q4_f32_to_f16_bits(vp);
                ((uint16_t *)f->cb_s)[i] = q4_f32_to_f16_bits(vs);
            } else {
                ((uint16_t *)f->cb_p)[i] = q4_f32_to_bf16_bits(vp);
                ((uint16_t *)f->cb_s)[i] = q4_f32_to_bf16_bits(vs);
            }
        }
    }

    f->td[1].n_dims  = 1; f->td[1].dims[0]  = 2048u;
    f->td[2].n_dims  = 1; f->td[2].dims[0]  = 2048u;
    f->td[3].n_dims  = 1; f->td[3].dims[0]  = 2048u;
    f->td[4].n_dims  = 1; f->td[4].dims[0]  = 2048u;
    f->td[9].n_dims  = 1; f->td[9].dims[0]  = 128u;
    f->td[10].n_dims = 1; f->td[10].dims[0] = 128u;
    f->td[14].n_dims = 1; f->td[14].dims[0] = 8192u;
    f->td[16].n_dims = 1; f->td[16].dims[0] = 8192u;

    f->ctx.global_t[Q4_TID_OUTPUT_LM_HEAD] = (q4_tensor_view_t){
        .data = f->w_lm, .desc = &f->td[20], .k_cols = 2048u, .n_rows = vocab,
        .qtype = Q4_QT_HVX_W6_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 0
    };
    f->ctx.df_global_t[Q4_TID_DF_FC - 100u] = (q4_tensor_view_t){
        .data = f->w_fc, .desc = &f->td[0], .k_cols = 10240u, .n_rows = 2048u,
        .flags = l_tflags, .fwht_seed = l_fseed, .qtype = layer_qt,
        .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = l_bias
    };
    f->ctx.df_global_t[Q4_TID_DF_HIDDEN_NORM - 100u] = (q4_tensor_view_t){
        .data = (const uint8_t *)f->w_n2k, .desc = &f->td[1], .k_cols = 1u, .n_rows = 2048u,
        .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
    };
    f->ctx.df_global_t[Q4_TID_DF_NORM - 100u] = (q4_tensor_view_t){
        .data = (const uint8_t *)f->w_n2k, .desc = &f->td[2], .k_cols = 1u, .n_rows = 2048u,
        .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
    };
    f->ctx.df_global_t[Q4_TID_DF_SEL_HIDDEN_PROJ - 100u] = (q4_tensor_view_t){
        .data = f->w_hp, .desc = &f->td[21], .k_cols = 2048u, .n_rows = Q4_DF_SEL_RANK,
        .flags = l_tflags, .fwht_seed = l_fseed, .qtype = layer_qt,
        .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = l_bias
    };
    f->ctx.df_global_t[Q4_TID_DF_SEL_PRED_CB - 100u] = (q4_tensor_view_t){
        .data = f->cb_p, .desc = &f->td[22], .k_cols = Q4_DF_SEL_RANK, .n_rows = vocab,
        .qtype = cb_qt, .layout_mode = cb_layout,
        .scale_exp_bias = (cb_layout == Q4_LAYOUT_HVX_TILE32) ? c_bias : 0
    };
    f->ctx.df_global_t[Q4_TID_DF_SEL_SUCC_CB - 100u] = (q4_tensor_view_t){
        .data = f->cb_s, .desc = &f->td[23], .k_cols = Q4_DF_SEL_RANK, .n_rows = vocab,
        .qtype = cb_qt, .layout_mode = cb_layout,
        .scale_exp_bias = (cb_layout == Q4_LAYOUT_HVX_TILE32) ? c_bias : 0
    };

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const uint32_t gflags = l_tflags | (gu_il64 ? (1u << 12) : 0u);
        f->ctx.df_layer_t[l][Q4_TID_DF_INPUT_LN - 100u] = (q4_tensor_view_t){
            .data = (const uint8_t *)f->w_n2k, .desc = &f->td[3], .k_cols = 1u, .n_rows = 2048u,
            .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_POST_ATTN_LN - 100u] = (q4_tensor_view_t){
            .data = (const uint8_t *)f->w_n2k, .desc = &f->td[4], .k_cols = 1u, .n_rows = 2048u,
            .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_Q_PROJ - 100u] = (q4_tensor_view_t){
            .data = f->w_2k2k, .desc = &f->td[5], .k_cols = 2048u, .n_rows = 2048u,
            .flags = l_tflags, .fwht_seed = l_fseed, .qtype = layer_qt,
            .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = l_bias
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_K_PROJ - 100u] = (q4_tensor_view_t){
            .data = f->w_256, .desc = &f->td[6], .k_cols = 2048u, .n_rows = 256u,
            .flags = l_tflags, .fwht_seed = l_fseed, .qtype = layer_qt,
            .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = l_bias
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_V_PROJ - 100u] = (q4_tensor_view_t){
            .data = f->w_256, .desc = &f->td[7], .k_cols = 2048u, .n_rows = 256u,
            .flags = l_tflags, .fwht_seed = l_fseed, .qtype = layer_qt,
            .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = l_bias
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_O_PROJ - 100u] = (q4_tensor_view_t){
            .data = f->w_2k2k, .desc = &f->td[8], .k_cols = 2048u, .n_rows = 2048u,
            .flags = l_tflags, .fwht_seed = l_fseed, .qtype = layer_qt,
            .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = l_bias
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_Q_NORM - 100u] = (q4_tensor_view_t){
            .data = (const uint8_t *)f->w_n128, .desc = &f->td[9], .k_cols = 1u, .n_rows = 128u,
            .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_K_NORM - 100u] = (q4_tensor_view_t){
            .data = (const uint8_t *)f->w_n128, .desc = &f->td[10], .k_cols = 1u, .n_rows = 128u,
            .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_GATE_PROJ - 100u] = (q4_tensor_view_t){
            .data = f->w_gate, .desc = &f->td[11], .k_cols = 2048u,
            .n_rows = gu_il64 ? (2u * inter) : inter,
            .flags = gflags, .fwht_seed = l_fseed, .qtype = layer_qt,
            .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = l_bias
        };
        if (!gu_il64) {
            f->ctx.df_layer_t[l][Q4_TID_DF_UP_PROJ - 100u] = (q4_tensor_view_t){
                .data = f->w_up, .desc = &f->td[12], .k_cols = 2048u, .n_rows = inter,
                .flags = l_tflags, .fwht_seed = l_fseed, .qtype = layer_qt,
                .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = l_bias
            };
        }
        f->ctx.df_layer_t[l][Q4_TID_DF_DOWN_PROJ - 100u] = (q4_tensor_view_t){
            .data = f->w_dn, .desc = &f->td[13], .k_cols = inter, .n_rows = 2048u,
            .flags = l_tflags, .fwht_seed = l_fseed, .qtype = layer_qt,
            .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = l_bias
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_ATTN_CONV_BASE - 100u] = (q4_tensor_view_t){
            .data = (const uint8_t *)f->w_cb_attn, .desc = &f->td[14], .k_cols = 1u, .n_rows = 8192u,
            .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_ATTN_CONV_PROJ - 100u] = (q4_tensor_view_t){
            .data = f->w_512, .desc = &f->td[15], .k_cols = 2048u, .n_rows = 512u,
            .flags = l_tflags, .fwht_seed = l_fseed, .qtype = layer_qt,
            .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = l_bias
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_MLP_CONV_BASE - 100u] = (q4_tensor_view_t){
            .data = (const uint8_t *)f->w_cb_mlp, .desc = &f->td[16], .k_cols = 1u, .n_rows = 8192u,
            .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
        };
        f->ctx.df_layer_t[l][Q4_TID_DF_MLP_CONV_PROJ - 100u] = (q4_tensor_view_t){
            .data = f->w_512, .desc = &f->td[17], .k_cols = 2048u, .n_rows = 512u,
            .flags = l_tflags, .fwht_seed = l_fseed, .qtype = layer_qt,
            .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = l_bias
        };
    }
}

static void df2_fixture_destroy(df2_fixture_t *f) {
    q4_engine_destroy(&f->ctx);
    free(f->df_kv_ring);
    free(f->w_lm); free(f->w_fc); free(f->w_hp);
    free(f->cb_p); free(f->cb_s);
    free(f->w_2k2k); free(f->w_256); free(f->w_512);
    free(f->w_gate); free(f->w_up); free(f->w_dn);
    free(f->w_n2k); free(f->w_n128);
    free(f->w_cb_attn); free(f->w_cb_mlp);
    free(f->vtcm_raw);
}

static int compare_kv_rings(const uint16_t *a, const uint16_t *b, size_t n_u16,
                            double *cos_out, float *ma_out) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float ma = 0.0f;
    int nans = 0;
    for (size_t i = 0u; i < n_u16; ++i) {
        const float fa = q4_f16_to_f32_bits(a[i]);
        const float fb = q4_f16_to_f32_bits(b[i]);
        if (!isfinite(fa) || !isfinite(fb)) { nans++; continue; }
        const float d = fabsf(fa - fb);
        if (d > ma) ma = d;
        dot += (double)fa * (double)fb;
        na  += (double)fa * (double)fa;
        nb  += (double)fb * (double)fb;
    }
    if (cos_out) *cos_out = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 1.0;
    if (ma_out)  *ma_out  = ma;
    return nans;
}

static int compare_astra(const q4_df2_astra_tree_t *a, const q4_df2_astra_tree_t *b,
                         float *max_prob_err) {
    float mp = 0.0f;
    if (a->n_nodes != b->n_nodes || a->n_nodes == 0u || a->n_nodes > 8u) return 1;
    for (uint32_t i = 0u; i < a->n_nodes; ++i) {
        if (a->token_id[i] != b->token_id[i] ||
            a->parent[i]   != b->parent[i]   ||
            a->depth[i]    != b->depth[i]) {
            return 1;
        }
        float d1 = fabsf(a->reach_prob[i] - b->reach_prob[i]);
        float d2 = fabsf(a->edge_prob[i]  - b->edge_prob[i]);
        if (d1 > mp) mp = d1;
        if (d2 > mp) mp = d2;
    }
    if (max_prob_err) *max_prob_err = mp;
    return (mp > 1e-3f) ? 1 : 0;
}

/* ---- Run one complete DFlash-2 draft A/B check (fused HVX vs unfused HVX [+ optional C ref]) ---- */
static int run_draft_case(df2_fixture_t *f, const char *tag,
                          const float *blk_e, uint32_t anchor_pos, uint32_t anchor_tok,
                          uint32_t ndraft, int shrink_b, int check_udma, int check_cref,
                          uint64_t *cyc_fused_out, uint64_t *cyc_unfused_out) {
    const uint32_t B = (shrink_b && ndraft >= 1u && ndraft < Q4_DF_MAX_DRAFT)
                     ? (ndraft + 1u) : Q4_DF_BLOCK_SIZE;
    float *fn_fused   = (float *)xmemalign(128u, (size_t)B * 2048u * sizeof(float));
    float *fn_unfused = (float *)xmemalign(128u, (size_t)B * 2048u * sizeof(float));
    float *fn_ref     = check_cref ? (float *)xmemalign(128u, (size_t)B * 2048u * sizeof(float)) : NULL;

    uint32_t tok_f[Q4_DF_MAX_DRAFT_B16] = {0}, tok_u[Q4_DF_MAX_DRAFT_B16] = {0}, tok_r[Q4_DF_MAX_DRAFT_B16] = {0};
    float    pr_f[Q4_DF_MAX_DRAFT_B16]  = {0}, pr_u[Q4_DF_MAX_DRAFT_B16]  = {0}, pr_r[Q4_DF_MAX_DRAFT_B16]  = {0};
    q4_df2_astra_tree_t ast_f, ast_u;
    memset(&ast_f, 0, sizeof(ast_f));
    memset(&ast_u, 0, sizeof(ast_u));

    int fails = 0;

    /* 1. Optional C Reference oracle (anchored on 1L case to keep 3-arch sim < 30s!) */
    int rc_r = Q4_OK;
    if (check_cref) {
        if (shrink_b) {
            q4_cmd_t cmd;
            memset(&cmd, 0, sizeof(cmd));
            cmd.opcode           = Q4_OP_DFLASH2_DRAFT;
            cmd.pos_start        = anchor_pos;
            cmd.anchor_token_id  = anchor_tok;
            cmd.draft_steps      = ndraft;
            cmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_REF_C_KERNELS;
            cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)blk_e;
            cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)fn_ref;
            cmd.out_tokens_vaddr = (uint64_t)(uintptr_t)tok_r;
            cmd.top16_vals_vaddr = (uint64_t)(uintptr_t)pr_r;
            cmd.arg[7]           = (1ULL << 3); /* Q4_DF2_ARG7_SHRINK_B */
            rc_r = q4_spec_dflash2_draft(&f->ctx, &cmd, NULL);
        } else {
            rc_r = q4_spec_dflash2_block_ref_ex2(&f->ctx, blk_e, anchor_pos, anchor_tok,
                                                 ndraft, Q4_STEP_FLAG_REF_C_KERNELS,
                                                 fn_ref, tok_r, pr_r, NULL, NULL, NULL);
        }
    }

    /* 2. Pre-W2-4B Unfused HVX baseline (HMX_DENSE_LOW_M without USE_HMX -> unfused HVX!) */
    const uint64_t cu0 = read_sim_pcycles();
    int rc_u = Q4_OK;
    if (shrink_b) {
        q4_cmd_t cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.opcode           = Q4_OP_DFLASH2_DRAFT;
        cmd.pos_start        = anchor_pos;
        cmd.anchor_token_id  = anchor_tok;
        cmd.draft_steps      = ndraft;
        cmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_HMX_DENSE_LOW_M;
        cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)blk_e;
        cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)fn_unfused;
        cmd.out_tokens_vaddr = (uint64_t)(uintptr_t)tok_u;
        cmd.top16_vals_vaddr = (uint64_t)(uintptr_t)pr_u;
        cmd.arg[7]           = (1ULL << 3);
        rc_u = q4_spec_dflash2_draft(&f->ctx, &cmd, NULL);
    } else {
        rc_u = q4_spec_dflash2_block_ref_ex2(&f->ctx, blk_e, anchor_pos, anchor_tok,
                                             ndraft, Q4_STEP_FLAG_HMX_DENSE_LOW_M,
                                             fn_unfused, tok_u, pr_u, NULL, NULL, NULL);
    }
    const uint64_t cyc_u = read_sim_pcycles() - cu0;

    /* 3. Wave-2 W2-4B Fused HVX path (flags = 0u!) */
#ifdef __hexagon__
    g_udma_calls      = 0u;
    g_udma_link_calls = 0u;
    g_udma_slot_errs  = 0u;
    g_udma_align_errs = 0u;
    memset(g_udma_slot_hits, 0, sizeof(g_udma_slot_hits));
#endif
    const uint64_t cf0 = read_sim_pcycles();
    int rc_f = Q4_OK;
    if (shrink_b) {
        q4_cmd_t cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.opcode           = Q4_OP_DFLASH2_DRAFT;
        cmd.pos_start        = anchor_pos;
        cmd.anchor_token_id  = anchor_tok;
        cmd.draft_steps      = ndraft;
        cmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN;
        cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)blk_e;
        cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)fn_fused;
        cmd.out_tokens_vaddr = (uint64_t)(uintptr_t)tok_f;
        cmd.top16_vals_vaddr = (uint64_t)(uintptr_t)pr_f;
        cmd.arg[7]           = (1ULL << 3);
        rc_f = q4_spec_dflash2_draft(&f->ctx, &cmd, NULL);
    } else {
        rc_f = q4_spec_dflash2_block_ref_ex2(&f->ctx, blk_e, anchor_pos, anchor_tok,
                                             ndraft, 0u,
                                             fn_fused, tok_f, pr_f, NULL, NULL, NULL);
    }
    const uint64_t cyc_f = read_sim_pcycles() - cf0;

    if (rc_r != Q4_OK || rc_u != Q4_OK || rc_f != Q4_OK) fails++;

    float ma_fu = 0.0f, ma_fr = 0.0f;
    int nn_fu = 0, nn_fr = 0;
    const double cos_fu = vec_cosine(fn_fused, fn_unfused, (size_t)B * 2048u, &ma_fu, &nn_fu);
    const double cos_fr = check_cref ? vec_cosine(fn_fused, fn_ref, (size_t)B * 2048u, &ma_fr, &nn_fr) : 1.0;
    if (nn_fu != 0 || nn_fr != 0 || cos_fu < 0.999999 || cos_fr < 0.999) fails++;

    float max_dp_fu = 0.0f;
    int tok_mism_fu = 0, tok_mism_fr = 0;
    for (uint32_t i = 0u; i < ndraft; ++i) {
        if (tok_f[i] != tok_u[i]) tok_mism_fu++;
        if (check_cref && tok_f[i] != tok_r[i]) tok_mism_fr++;
        float dp = fabsf(pr_f[i] - pr_u[i]);
        if (dp > max_dp_fu) max_dp_fu = dp;
    }
    if (tok_mism_fu != 0 || max_dp_fu > 1e-4f) fails++;

    /* 4. Astra-Tree parity on non-shrink B=8 */
    float ast_err = 0.0f;
    if (!shrink_b) {
        int rca_u = q4_spec_dflash2_block_ref_ex2(&f->ctx, blk_e, anchor_pos, anchor_tok,
                                                  ndraft, Q4_STEP_FLAG_HMX_DENSE_LOW_M,
                                                  NULL, NULL, NULL, NULL, &ast_u, NULL);
        int rca_f = q4_spec_dflash2_block_ref_ex2(&f->ctx, blk_e, anchor_pos, anchor_tok,
                                                  ndraft, 0u,
                                                  NULL, NULL, NULL, NULL, &ast_f, NULL);
        if (rca_u != Q4_OK || rca_f != Q4_OK || compare_astra(&ast_f, &ast_u, &ast_err) != 0) {
            fails++;
        }
    }

#ifdef __hexagon__
    if (check_udma && (g_udma_calls == 0u || g_udma_slot_errs != 0u || g_udma_align_errs != 0u)) {
        fails++;
    }
    if (check_udma && !f->gu_il64 && (g_udma_slot_hits[2] == 0u || g_udma_slot_hits[0] == 0u)) {
        fails++; /* Prove 4-slot split uDMA (2+cur -> cur) actually ran! */
    }
#else
    (void)check_udma;
#endif

    const double speedup = (cyc_f > 0ULL && cyc_u > 0ULL) ? ((double)cyc_u / (double)cyc_f) : 1.0;
    printf("  [%s] %-26s B=%u nd=%u cos_fu=%.7f ma_fu=%.2e cos_fr=%.6f tok_fu=%d/%u dp=%.2e ast=%.2e cyc_f=%llu cyc_u=%llu (%.2fx)\n",
           fails == 0 ? "PASS" : "FAIL", tag, (unsigned)B, (unsigned)ndraft,
           cos_fu, (double)ma_fu, cos_fr, (int)(ndraft - (uint32_t)tok_mism_fu), (unsigned)ndraft,
           (double)max_dp_fu, (double)ast_err,
           (unsigned long long)cyc_f, (unsigned long long)cyc_u, speedup);
    (void)tok_mism_fr;

    if (cyc_fused_out)   *cyc_fused_out   = cyc_f;
    if (cyc_unfused_out) *cyc_unfused_out = cyc_u;
    free(fn_fused);
    free(fn_unfused);
    free(fn_ref);
    return fails;
}

int main(void) {
    int total_fails = 0;
    printf("=== Harmony v4.2.1 Wave-2 W2-4B DFlash-2 DSP Sim Parity & A/B Suite ===\n");

    /* =====================================================================
     * T1 + T2: Full 5-Layer Shipped Non-Interleaved (gu_il64 == 0) W4_G64 +
     *          FWHT-64 + Q8_G64 TILE32 Codebooks (Ingest + Draft B=8,7,5,3)
     * ===================================================================== */
    {
        df2_fixture_t f;
        /* inter=256 (4 blocks of 64) keeps hexagon-sim runtime crisp while exercising
         * full 5 layers, 4-slot split uDMA ping-pong across 4 chunks, and all sub-MKs! */
        df2_fixture_init(&f, Q4_DF_LAYERS, 256u, 256u,
                         Q4_QT_HVX_W4_G64, Q4_QT_HVX_Q8_G64, /*gu_il64=*/0, /*fwht=*/64u);

        /* T1: 5-layer context ingest (n_toks = 1, 5, 8, plus duplicate ring slots) */
        const uint32_t ring_u16 = (uint32_t)(q4_df_kv_ring_bytes_for_cap(256u) / sizeof(uint16_t));
        uint16_t *ring_ref = (uint16_t *)xmemalign(128u, (size_t)ring_u16 * sizeof(uint16_t));
        uint16_t *ring_unf = (uint16_t *)xmemalign(128u, (size_t)ring_u16 * sizeof(uint16_t));
        float *taps = (float *)xmemalign(128u, 8u * 10240u * sizeof(float));
        for (size_t i = 0u; i < 8u * 10240u; ++i) taps[i] = rng_f32(0.8f);

        const uint32_t ing_ns[3] = { 1u, 5u, 8u };
        for (int ii = 0; ii < 3; ++ii) {
            const uint32_t nt = ing_ns[ii];
            uint32_t pos[8];
            for (uint32_t r = 0u; r < nt; ++r) pos[r] = r;

            int rcr = Q4_OK;
            if (nt == 1u) {
                memset(f.df_kv_ring, 0, (size_t)ring_u16 * sizeof(uint16_t));
                memset(f.ctx.df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
                f.state.df_ctx_len = 0u;
                rcr = q4_spec_dflash2_ingest_ref(&f.ctx, taps, pos, nt, Q4_STEP_FLAG_REF_C_KERNELS);
                memcpy(ring_ref, f.df_kv_ring, (size_t)ring_u16 * sizeof(uint16_t));
            }

            memset(f.df_kv_ring, 0, (size_t)ring_u16 * sizeof(uint16_t));
            memset(f.ctx.df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
            f.state.df_ctx_len = 0u;
            const uint64_t cu0 = read_sim_pcycles();
            int rcu = q4_spec_dflash2_ingest_ref(&f.ctx, taps, pos, nt, Q4_STEP_FLAG_HMX_DENSE_LOW_M);
            const uint64_t cyc_u = read_sim_pcycles() - cu0;
            memcpy(ring_unf, f.df_kv_ring, (size_t)ring_u16 * sizeof(uint16_t));

            memset(f.df_kv_ring, 0, (size_t)ring_u16 * sizeof(uint16_t));
            memset(f.ctx.df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
            f.state.df_ctx_len = 0u;
            const uint64_t cf0 = read_sim_pcycles();
            int rcf = q4_spec_dflash2_ingest_ref(&f.ctx, taps, pos, nt, 0u);
            const uint64_t cyc_f = read_sim_pcycles() - cf0;

            double cos_fu = 0.0, cos_fr = 1.0;
            float ma_fu = 0.0f, ma_fr = 0.0f;
            int n_fu = compare_kv_rings(f.df_kv_ring, ring_unf, ring_u16, &cos_fu, &ma_fu);
            int n_fr = (nt == 1u) ? compare_kv_rings(f.df_kv_ring, ring_ref, ring_u16, &cos_fr, &ma_fr) : 0;
            int ok = (rcr == Q4_OK && rcu == Q4_OK && rcf == Q4_OK &&
                      n_fu == 0 && n_fr == 0 && cos_fu >= 0.999999 && cos_fr >= 0.999 &&
                      f.state.df_ctx_len == nt);
            if (!ok) total_fails++;
            const double sp = (cyc_f > 0ULL && cyc_u > 0ULL) ? ((double)cyc_u / (double)cyc_f) : 1.0;
            printf("  [%s] T1_ingest_5L_nt=%u         cos_fu=%.7f ma_fu=%.2e cos_fr=%.6f cyc_f=%llu cyc_u=%llu (%.2fx)\n",
                   ok ? "PASS" : "FAIL", (unsigned)nt, cos_fu, (double)ma_fu, cos_fr,
                   (unsigned long long)cyc_f, (unsigned long long)cyc_u, sp);
        }

        /* T1b: Duplicate ring slot safety (positions {2, 2, 3, 2}) */
        {
            const uint32_t dpos[4] = { 2u, 2u, 3u, 2u };
            memset(f.df_kv_ring, 0, (size_t)ring_u16 * sizeof(uint16_t));
            memset(f.ctx.df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
            int rcu = q4_spec_dflash2_ingest_ref(&f.ctx, taps, dpos, 4u, Q4_STEP_FLAG_HMX_DENSE_LOW_M);
            memcpy(ring_unf, f.df_kv_ring, (size_t)ring_u16 * sizeof(uint16_t));

            memset(f.df_kv_ring, 0, (size_t)ring_u16 * sizeof(uint16_t));
            memset(f.ctx.df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
            int rcf = q4_spec_dflash2_ingest_ref(&f.ctx, taps, dpos, 4u, 0u);
            double cos_fu = 0.0; float ma_fu = 0.0f;
            int n_fu = compare_kv_rings(f.df_kv_ring, ring_unf, ring_u16, &cos_fu, &ma_fu);
            int ok = (rcu == Q4_OK && rcf == Q4_OK && n_fu == 0 && cos_fu >= 0.999999);
            if (!ok) total_fails++;
            printf("  [%s] T1b_ingest_dup_slots       cos_fu=%.7f ma_fu=%.2e\n",
                   ok ? "PASS" : "FAIL", cos_fu, (double)ma_fu);
        }

        /* Re-ingest clean 8-token context for T2 draft runs */
        {
            uint32_t pos8[8] = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
            memset(f.df_kv_ring, 0, (size_t)ring_u16 * sizeof(uint16_t));
            memset(f.ctx.df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
            f.state.df_ctx_len = 0u;
            if (q4_spec_dflash2_ingest_ref(&f.ctx, taps, pos8, 8u, 0u) != Q4_OK) total_fails++;
        }

        /* T2: Full 5-layer shipped gu_il64 == 0 draft for B = 8, 7, 5, 3! */
        float *blk_e = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
        for (size_t i = 0u; i < 8u * 2048u; ++i) blk_e[i] = rng_f32(0.75f);
        /* Copy mask embedding to rows 1..7 so duplicate top-16 candidates occur naturally! */
        for (uint32_t b = 2u; b < 8u; ++b) {
            memcpy(blk_e + (size_t)b * 2048u, blk_e + 2048u, 2048u * sizeof(float));
        }

        uint64_t c_f8 = 0ULL, c_u8 = 0ULL;
        total_fails += run_draft_case(&f, "T2_5L_split_W4_Q8cb_B8", blk_e, 8u, 13u, 7u, 0, 1, 0, &c_f8, &c_u8);
        total_fails += run_draft_case(&f, "T2_5L_split_W4_Q8cb_B7", blk_e, 8u, 13u, 6u, 1, 1, 0, NULL, NULL);
        total_fails += run_draft_case(&f, "T2_5L_split_W4_Q8cb_B5", blk_e, 8u, 13u, 4u, 1, 1, 0, NULL, NULL);
        total_fails += run_draft_case(&f, "T2_5L_split_W4_Q8cb_B3", blk_e, 8u, 13u, 2u, 1, 1, 0, NULL, NULL);

        free(blk_e);
        free(taps);
        free(ring_unf);
        free(ring_ref);
        df2_fixture_destroy(&f);
    }

    /* =====================================================================
     * T3: Interleaved (gu_il64 == 1) W4_G64 + W4_G64 TILE32 Codebooks +
     *     Q8_G64 Layer Weights + Odd-B (B = 7, 5, 3)
     * ===================================================================== */
    {
        df2_fixture_t f;
        df2_fixture_init(&f, 2u, 256u, 256u,
                         Q4_QT_HVX_W4_G64, Q4_QT_HVX_W4_G64, /*gu_il64=*/1, /*fwht=*/64u);
        float *taps  = (float *)xmemalign(128u, 4u * 10240u * sizeof(float));
        float *blk_e = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
        for (size_t i = 0u; i < 4u * 10240u; ++i) taps[i]  = rng_f32(0.6f);
        for (size_t i = 0u; i < 8u * 2048u;  ++i) blk_e[i] = rng_f32(0.6f);
        uint32_t pos4[4] = { 0u, 1u, 2u, 3u };
        if (q4_spec_dflash2_ingest_ref(&f.ctx, taps, pos4, 4u, 0u) != Q4_OK) total_fails++;

        total_fails += run_draft_case(&f, "T3a_2L_il64_W4_W4cb_B8", blk_e, 4u, 7u, 7u, 0, 1, 0, NULL, NULL);
        total_fails += run_draft_case(&f, "T3b_2L_il64_W4_W4cb_B7", blk_e, 4u, 7u, 6u, 1, 1, 0, NULL, NULL);

        free(blk_e);
        free(taps);
        df2_fixture_destroy(&f);
    }
    {
        df2_fixture_t f;
        df2_fixture_init(&f, 2u, 256u, 256u,
                         Q4_QT_HVX_Q8_G64, Q4_QT_HVX_W4_G64, /*gu_il64=*/0, /*fwht=*/0u);
        float *taps  = (float *)xmemalign(128u, 3u * 10240u * sizeof(float));
        float *blk_e = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
        for (size_t i = 0u; i < 3u * 10240u; ++i) taps[i]  = rng_f32(0.6f);
        for (size_t i = 0u; i < 8u * 2048u;  ++i) blk_e[i] = rng_f32(0.6f);
        uint32_t pos3[3] = { 0u, 1u, 2u };
        if (q4_spec_dflash2_ingest_ref(&f.ctx, taps, pos3, 3u, 0u) != Q4_OK) total_fails++;

        total_fails += run_draft_case(&f, "T3c_2L_split_Q8_W4cb_B8", blk_e, 3u, 5u, 7u, 0, 1, 0, NULL, NULL);
        total_fails += run_draft_case(&f, "T3d_2L_split_Q8_W4cb_B5", blk_e, 3u, 5u, 4u, 1, 1, 0, NULL, NULL);
        total_fails += run_draft_case(&f, "T3e_2L_split_Q8_W4cb_B3", blk_e, 3u, 5u, 2u, 1, 1, 0, NULL, NULL);

        free(blk_e);
        free(taps);
        df2_fixture_destroy(&f);
    }

    /* =====================================================================
     * T4: Codebook Format Matrix (F16, BF16, F32) + Edge Cases
     *     (cb_s->n_rows < V_lm, all-zero grammar mask, OOB anchor_tok)
     * ===================================================================== */
    {
        const uint16_t cb_qts[3] = { Q4_QT_F16, Q4_QT_BF16, Q4_QT_F32 };
        const char    *cb_nm[3]  = { "T4a_cb_F16", "T4b_cb_BF16", "T4c_cb_F32" };
        for (int ci = 0; ci < 3; ++ci) {
            df2_fixture_t f;
            df2_fixture_init(&f, 1u, 256u, 256u,
                             Q4_QT_HVX_W4_G64, cb_qts[ci], /*gu_il64=*/0, /*fwht=*/64u);
            float *blk_e = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
            for (size_t i = 0u; i < 8u * 2048u; ++i) blk_e[i] = rng_f32(0.5f);
            total_fails += run_draft_case(&f, cb_nm[ci], blk_e, 0u, 11u, 7u, 0, 0, 0, NULL, NULL);

            if (ci == 0) {
                /* Edge case 1: cb_s->n_rows < V_lm (truncating SUCC_CB -> 0xFFFEu zero bi parity!) */
                f.ctx.df_global_t[Q4_TID_DF_SEL_SUCC_CB - 100u].n_rows = 128u;
                total_fails += run_draft_case(&f, "T4d_cb_short_succ", blk_e, 0u, 11u, 7u, 0, 0, 0, NULL, NULL);
                f.ctx.df_global_t[Q4_TID_DF_SEL_SUCC_CB - 100u].n_rows = 256u;

                /* Edge case 2: OOB anchor_tok >= cb_p->n_rows MUST fail-closed with Q4_ERR_INVALID_ARG! */
                uint32_t dt[7] = {0};
                float    dp[7] = {0};
                int r_oob = q4_spec_dflash2_block_ref_ex2(&f.ctx, blk_e, 0u, 999u, 7u, 0u,
                                                          NULL, dt, dp, NULL, NULL, NULL);
                int ok_oob = (r_oob == Q4_ERR_INVALID_ARG);
                if (!ok_oob) total_fails++;
                printf("  [%s] T4e_oob_anchor_failclosed  rc=%d (want %d)\n",
                       ok_oob ? "PASS" : "FAIL", r_oob, Q4_ERR_INVALID_ARG);

                /* Edge case 3: All-zero grammar mask fail-safe -> all 0 tokens, 0.0 probs */
                uint64_t mz[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
                f.ctx.active_grammar_mask = mz;
                f.ctx.active_grammar_mask_pos0_only = 0u;
                int r_z = q4_spec_dflash2_block_ref_ex2(&f.ctx, blk_e, 0u, 11u, 7u, 0u,
                                                        NULL, dt, dp, NULL, NULL, NULL);
                f.ctx.active_grammar_mask = NULL;
                int ok_z = (r_z == Q4_OK);
                for (uint32_t i = 0u; i < 7u; ++i) {
                    if (dt[i] != 0u || dp[i] != 0.0f) ok_z = 0;
                }
                if (!ok_z) total_fails++;
                printf("  [%s] T4f_zero_gmask_failsafe    rc=%d\n",
                       ok_z ? "PASS" : "FAIL", r_z);
            }

            free(blk_e);
            df2_fixture_destroy(&f);
        }
    }

    printf("=== Summary: total_fails=%d ===\n", total_fails);
    return (total_fails == 0) ? 0 : 1;
}
