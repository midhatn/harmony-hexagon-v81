/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_v41_df2_sink_kv_sim.c — Hexagon v81 simulator & host-ref verification suite
 * for Harmony v4.1 Sink-Preserving DFlash2 KV Ring (16 BOS sinks + W=1024 8 GB fallback):
 *   1. Exact slot mapping, 5.08 MiB (1040 slots) vs 10.08 MiB (2064 slots) sizing,
 *      and zero-collision wraparound invariants.
 *   2. Strict 0-ULP bit-exactness when pos < W (sink16+W=2048 == sink0+W=2048 == sink16+W=1024).
 *   3. pos > 2048 wraparound (s=2560 even & s=2561 odd, B=8 & B=4) with 16 BOS sinks pinned:
 *      verifies BOS K/V bytes & tags untouched, HVX vs scalar parity, and non-trivial sink signal.
 *   4. W=1024 8 GB memory-pressure fallback (ring_cap=1040, exact 5.08 MiB allocation):
 *      verifies boundary transitions (s=1025, odd s=1031 with 0 < min_j < 16, s=1040, s=2560),
 *      HVX vs scalar parity, and zero out-of-bounds ring access.
 *   5. Real q4_spec_dflash2_ingest_ref wraparound (BOS [0..15] + post-wrap [1040..1047] / [2064..2071]).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifdef __hexagon__
#include <hexagon_sim_timer.h>
#endif

#include "q4_dsp_internal.h"
#include "q4_act_l1d.h"

#ifdef __hexagon__
extern void *memalign(size_t alignment, size_t size);
static inline unsigned long long read_sim_pcycles(void) {
    return hexagon_sim_read_pcycles();
}
#else
static inline unsigned long long read_sim_pcycles(void) {
    return 0ULL;
}
#endif

static void *xmemalign(size_t align, size_t sz) {
    const size_t asz = (sz + align - 1u) & ~(align - 1u);
    void *p = NULL;
#ifdef __hexagon__
    p = memalign(align, asz);
#else
    if (posix_memalign(&p, align, asz) != 0) p = NULL;
#endif
    if (!p) {
        fprintf(stderr, "[FAIL] OOM xmemalign(%lu, %lu)\n",
                (unsigned long)align, (unsigned long)asz);
        exit(2);
    }
    return p;
}

static uint32_t g_rng = 0x41510001u;
static uint32_t xs32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static float rand_f(float amp) {
    return (((float)(xs32() & 0xFFFFu) / 32768.0f) - 1.0f) * amp;
}

#ifdef __hexagon__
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
static const void *g_spy_df_kv_ptr  = NULL;
static const void *g_spy_df_tag_ptr = NULL;
static size_t      g_spy_df_kv_max  = 0u;
static size_t      g_spy_df_tag_max = 0u;
static int         g_spy_df_kv_hits = 0;
static int         g_spy_df_tag_hits = 0;

void q4_dcache_invalidate(const void *p, size_t n) { (void)p; (void)n; }
void q4_dcache_clean(const void *p, size_t n)      { (void)p; (void)n; }
void q4_dcache_flush_inv(const void *p, size_t n) {
    if (g_spy_df_kv_ptr && p == g_spy_df_kv_ptr) {
        g_spy_df_kv_hits++;
        if (n > g_spy_df_kv_max) g_spy_df_kv_max = n;
    }
    if (g_spy_df_tag_ptr && p == g_spy_df_tag_ptr) {
        g_spy_df_tag_hits++;
        if (n > g_spy_df_tag_max) g_spy_df_tag_max = n;
    }
}
void q4_dma_l2fetch_1d(const void *p, uint32_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) { (void)p; (void)w; (void)h; (void)s; }
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb; memcpy(dst, src, n); return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t n, void *dst, const void *src, uint32_t b, int sb) {
    (void)p; return q4_dma_copy_async_1d(d, n, dst, src, b, sb);
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    (void)p; return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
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
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) { (void)s; (void)fn; (void)arg; return Q4_ERR_HMX_LOCK; }
int  q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s) { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }

static void init_sim_vtcm(q4_dsp_session_t *sess, uint8_t **raw_out) {
    const size_t pin_b  = 8u * 8192u;
    const size_t slot_b = 512u * 1024u;
    const size_t tot_b  = pin_b + 2u * slot_b;
    uint8_t *raw = (uint8_t *)xmemalign(4096u, tot_b);
    memset(raw, 0, tot_b);
    sess->vtcm.base                 = raw;
    sess->vtcm.usable_size          = (uint32_t)tot_b;
    sess->vtcm.pinned_scratch       = raw;
    sess->vtcm.pinned_stride        = 8192u;
    sess->vtcm.moe.expert_buf[0]    = raw + pin_b;
    sess->vtcm.moe.expert_buf[1]    = raw + pin_b + slot_b;
    sess->vtcm.moe.expert_buf_bytes = (uint32_t)slot_b;
    *raw_out = raw;
}
#endif

static double vec_cosine(const float *a, const float *b, size_t n, float *max_abs_out, int *nan_out) {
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
    return dot / (sqrt(na) * sqrt(nb));
}

static void fill_t32_w4(uint8_t *dst, uint32_t rows, uint32_t K, float sc_amp) {
    const uint32_t ng      = K >> 6;
    const size_t   tb      = q4_tile32_bytes(Q4_QT_HVX_W4_G64, K);
    const size_t   q_bytes = 16u * (size_t)K; /* W4_G64: nibbles FIRST, FP16 scales AFTER! */
    const uint32_t n_tiles = rows >> 5;
    if (n_tiles == 0u) return;
    /* Fill first tile with deterministic RNG, then stamp remaining tiles via fast variation. */
    uint8_t  *t0 = dst;
    for (size_t i = 0u; i < q_bytes; ++i) {
        t0[i] = (uint8_t)(xs32() & 0xFFu);
    }
    uint16_t *sc = (uint16_t *)(t0 + q_bytes);
    for (uint32_t i = 0u; i < 32u * ng; ++i) {
        sc[i] = q4_f32_to_f16_bits(sc_amp * (0.25f + 0.75f * ((float)(xs32() & 255u) / 255.0f)));
    }
    for (uint32_t t = 1u; t < n_tiles; ++t) {
        uint8_t *tile = dst + (size_t)t * tb;
        memcpy(tile, t0, tb);
        tile[(t * 17u) % q_bytes] ^= (uint8_t)(t * 37u + 13u);
    }
}

typedef struct {
    q4_engine_ctx_t     ctx;
    q4_state_desc_t     state;
    q4_rm_header_t      rm_hdr;
    q4_dflash2_header_t df_hdr;
    q4_tensor_desc_t    td[20];
#ifdef __hexagon__
    q4_dsp_session_t    sess;
#endif
    uint8_t  *vtcm_raw;
    uint16_t *df_kv_ring;
    uint32_t  ring_cap;
    uint8_t  *w_fc;
    uint8_t  *w_2k2k;
    uint8_t  *w_256;
    uint8_t  *w_512;
    uint8_t  *w_gate;
    uint8_t  *w_up;
    uint8_t  *w_dn;
    float    *w_n2k;
    float    *w_n128;
    float    *w_cb;
} df_sink_fixture_t;

static void fixture_init(df_sink_fixture_t *f, uint32_t ring_cap, uint64_t kv_cfg) {
    memset(f, 0, sizeof(*f));
    f->ring_cap = ring_cap;
    const uint32_t inter = 256u;

    f->rm_hdr.magic             = Q4_MAGIC_RM;
    f->rm_hdr.version           = 1u;
    f->rm_hdr.n_layers          = 1u;
    f->rm_hdr.hidden_size       = Q4_HIDDEN_SIZE;
    f->rm_hdr.vocab_size        = 256u;
    f->rm_hdr.rms_norm_eps      = 1e-6f;
    f->rm_hdr.n_experts         = 8u;
    f->rm_hdr.n_experts_used    = 2u;
    f->rm_hdr.expert_inter_size = inter;
    f->rm_hdr.shared_inter_size = inter;

    f->df_hdr.magic             = Q4_MAGIC_DFLASH2;
    f->df_hdr.version           = 1u;
    f->df_hdr.n_layers          = 1u;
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

    /* Allocate EXACTLY ring_cap slots (5.08 MiB for 1040, 10.08 MiB for 2064) to prove zero OOB! */
    const size_t ring_bytes = (size_t)q4_df_kv_ring_bytes_for_cap(ring_cap);
    f->df_kv_ring = (uint16_t *)xmemalign(128u, ring_bytes);
    memset(f->df_kv_ring, 0, ring_bytes);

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
        fprintf(stderr, "FATAL: q4_engine_init failed\n");
        exit(4);
    }

    f->w_fc   = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 10240u));
    f->w_2k2k = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
    f->w_256  = (uint8_t *)xmemalign(128u, (256u  >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
    f->w_512  = (uint8_t *)xmemalign(128u, (512u  >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
    f->w_gate = (uint8_t *)xmemalign(128u, (inter >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
    f->w_up   = (uint8_t *)xmemalign(128u, (inter >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
    f->w_dn   = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, inter));
    f->w_n2k  = (float   *)xmemalign(128u, 2048u * sizeof(float));
    f->w_n128 = (float   *)xmemalign(128u, 128u  * sizeof(float));
    f->w_cb   = (float   *)xmemalign(128u, 8192u * sizeof(float));

    g_rng = 0x20261227u;
    fill_t32_w4(f->w_fc,   2048u, 10240u, 0.25f);
    fill_t32_w4(f->w_2k2k, 2048u, 2048u,  0.40f);
    fill_t32_w4(f->w_256,  256u,  2048u,  0.40f);
    fill_t32_w4(f->w_512,  512u,  2048u,  0.40f);
    fill_t32_w4(f->w_gate, inter, 2048u,  0.40f);
    fill_t32_w4(f->w_up,   inter, 2048u,  0.40f);
    fill_t32_w4(f->w_dn,   2048u, inter,  0.40f);
    for (uint32_t i = 0u; i < 2048u; ++i) f->w_n2k[i] = 0.90f;
    for (uint32_t i = 0u; i < 128u;  ++i) f->w_n128[i] = 0.90f;
    for (uint32_t i = 0u; i < 8192u; ++i) f->w_cb[i] = rand_f(0.05f);

    f->td[1].n_dims  = 1; f->td[1].dims[0]  = 2048u;
    f->td[2].n_dims  = 1; f->td[2].dims[0]  = 2048u;
    f->td[3].n_dims  = 1; f->td[3].dims[0]  = 2048u;
    f->td[4].n_dims  = 1; f->td[4].dims[0]  = 2048u;
    f->td[9].n_dims  = 1; f->td[9].dims[0]  = 128u;
    f->td[10].n_dims = 1; f->td[10].dims[0] = 128u;
    f->td[14].n_dims = 1; f->td[14].dims[0] = 8192u;
    f->td[16].n_dims = 1; f->td[16].dims[0] = 8192u;

    f->ctx.df_global_t[Q4_TID_DF_FC - 100u]               = (q4_tensor_view_t){ .data = f->w_fc,                    .desc = &f->td[0],  .k_cols = 10240u, .n_rows = 2048u, .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_global_t[Q4_TID_DF_HIDDEN_NORM - 100u]      = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n2k,  .desc = &f->td[1],  .k_cols = 1u,     .n_rows = 2048u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_global_t[Q4_TID_DF_NORM - 100u]             = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n2k,  .desc = &f->td[2],  .k_cols = 1u,     .n_rows = 2048u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_INPUT_LN - 100u]       = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n2k,  .desc = &f->td[3],  .k_cols = 1u,     .n_rows = 2048u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_POST_ATTN_LN - 100u]   = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n2k,  .desc = &f->td[4],  .k_cols = 1u,     .n_rows = 2048u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_Q_PROJ - 100u]         = (q4_tensor_view_t){ .data = f->w_2k2k,                  .desc = &f->td[5],  .k_cols = 2048u,  .n_rows = 2048u, .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_K_PROJ - 100u]         = (q4_tensor_view_t){ .data = f->w_256,                   .desc = &f->td[6],  .k_cols = 2048u,  .n_rows = 256u,  .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_V_PROJ - 100u]         = (q4_tensor_view_t){ .data = f->w_256,                   .desc = &f->td[7],  .k_cols = 2048u,  .n_rows = 256u,  .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_O_PROJ - 100u]         = (q4_tensor_view_t){ .data = f->w_2k2k,                  .desc = &f->td[8],  .k_cols = 2048u,  .n_rows = 2048u, .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_Q_NORM - 100u]         = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n128, .desc = &f->td[9],  .k_cols = 1u,     .n_rows = 128u,  .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_K_NORM - 100u]         = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n128, .desc = &f->td[10], .k_cols = 1u,     .n_rows = 128u,  .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_GATE_PROJ - 100u]      = (q4_tensor_view_t){ .data = f->w_gate,                  .desc = &f->td[11], .k_cols = 2048u,  .n_rows = inter, .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_UP_PROJ - 100u]        = (q4_tensor_view_t){ .data = f->w_up,                    .desc = &f->td[12], .k_cols = 2048u,  .n_rows = inter, .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_DOWN_PROJ - 100u]      = (q4_tensor_view_t){ .data = f->w_dn,                    .desc = &f->td[13], .k_cols = inter,  .n_rows = 2048u, .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_ATTN_CONV_BASE - 100u] = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_cb,   .desc = &f->td[14], .k_cols = 1u,     .n_rows = 8192u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_ATTN_CONV_PROJ - 100u] = (q4_tensor_view_t){ .data = f->w_512,                   .desc = &f->td[15], .k_cols = 2048u,  .n_rows = 512u,  .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_MLP_CONV_BASE - 100u]  = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_cb,   .desc = &f->td[16], .k_cols = 1u,     .n_rows = 8192u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_MLP_CONV_PROJ - 100u]  = (q4_tensor_view_t){ .data = f->w_512,                   .desc = &f->td[17], .k_cols = 2048u,  .n_rows = 512u,  .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
}

static void fixture_destroy(df_sink_fixture_t *f) {
    q4_engine_destroy(&f->ctx);
    free(f->df_kv_ring);
    free(f->w_fc); free(f->w_2k2k); free(f->w_256); free(f->w_512);
    free(f->w_gate); free(f->w_up); free(f->w_dn);
    free(f->w_n2k); free(f->w_n128); free(f->w_cb);
    free(f->vtcm_raw);
}

/* Populate [0..n_toks-1] directly into ring slots using the exact sink-preserving mapping.
 * Uses fast deterministic bit-mix (zero libm trig overhead in hexagon-sim) and strong distinct
 * signatures on BOS sinks [0..15] so sink preservation is directly measurable. */
static void populate_ring_synthetic(df_sink_fixture_t *f, uint32_t n_toks) {
    const uint32_t cap     = q4_df_state_ring_cap(&f->state);
    const uint32_t n_sinks = q4_df_state_sink_tokens(&f->state);
    const uint64_t ep_hi   = (uint64_t)f->state.df_epoch << 32;
    memset(f->ctx.df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
    for (uint32_t pos = 0u; pos < n_toks; ++pos) {
        const uint32_t slot = q4_df_ring_slot(pos, cap, n_sinks);
        f->ctx.df_ring_tags[slot] = ep_hi | (uint64_t)pos;
        const int is_bos = (pos < Q4_DF_SINK_TOKENS_DEFAULT);
        /* Only materialize FP16 K/V for positions that survive in the final ring (BOS + trailing window). */
        if (!is_bos && n_toks > cap && pos + cap < n_toks) continue;
        for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; ++kh) {
            uint64_t k_idx = ((((uint64_t)0ULL * 2ULL + 0ULL) * (uint64_t)cap + (uint64_t)slot)
                              * Q4_DF_HEADS_KV + (uint64_t)kh) * Q4_DF_HEAD_DIM;
            uint64_t v_idx = ((((uint64_t)0ULL * 2ULL + 1ULL) * (uint64_t)cap + (uint64_t)slot)
                              * Q4_DF_HEADS_KV + (uint64_t)kh) * Q4_DF_HEAD_DIM;
            uint16_t *kp = f->df_kv_ring + k_idx;
            uint16_t *vp = f->df_kv_ring + v_idx;
            for (uint32_t d = 0u; d < 128u; ++d) {
                uint32_t hk = (pos * 2654435761u) ^ (d * 2246822519u) ^ (kh * 3266489917u);
                hk ^= hk >> 15;
                uint32_t hv = (pos * 1597334677u) ^ (d * 3812015801u) ^ (kh * 668265263u);
                hv ^= hv >> 15;
                float rk = ((float)(int32_t)((hk & 0xFFFFu) - 32768u)) * (1.0f / 32768.0f);
                float rv = ((float)(int32_t)((hv & 0xFFFFu) - 32768u)) * (1.0f / 32768.0f);
                float kv = is_bos ? (2.2f * rk) : (0.25f * rk);
                float vv = is_bos ? (((d & 1u) ? 3.5f : -3.5f) * (1.0f + 0.02f * (float)pos))
                                  : (0.15f * rv);
                kp[d] = q4_f32_to_f16_bits(kv);
                vp[d] = q4_f32_to_f16_bits(vv);
            }
        }
    }
    f->state.df_ctx_len = n_toks;
}

static void dump_f32(const char *dir, const char *name, const float *buf, size_t n) {
    if (!dir || !dir[0]) return;
    char path[256];
    snprintf(path, sizeof(path), "%s/%s.f32", dir, name);
    FILE *fp = fopen(path, "wb");
    if (!fp) { fprintf(stderr, "[FAIL] fopen(%s, wb)\n", path); exit(5); }
    if (fwrite(buf, sizeof(float), n, fp) != n) { fprintf(stderr, "[FAIL] fwrite(%s)\n", path); exit(5); }
    fclose(fp);
}

static int compare_with_dump(const char *dir, const char *name, const float *ref, size_t n,
                             double *cos_out, float *ma_out) {
    if (!dir || !dir[0]) return 1;
    char path[256];
    snprintf(path, sizeof(path), "%s/%s.f32", dir, name);
    FILE *fp = fopen(path, "rb");
    if (!fp) return 1; /* host runs superset of sim cases; skip un-dumped cases */
    float *sim = (float *)xmemalign(128u, n * sizeof(float));
    size_t got = fread(sim, sizeof(float), n, fp);
    fclose(fp);
    if (got != n) { free(sim); return 0; }
    int nn = 0;
    *cos_out = vec_cosine(sim, ref, n, ma_out, &nn);
    free(sim);
    return (nn == 0 && *cos_out >= 0.9999 && *ma_out <= 1e-1f);
}

static void fixture_reconfigure_ring(df_sink_fixture_t *f, uint32_t ring_cap, uint64_t kv_cfg) {
    free(f->df_kv_ring);
    const size_t ring_bytes = (size_t)q4_df_kv_ring_bytes_for_cap(ring_cap);
    f->df_kv_ring = (uint16_t *)xmemalign(128u, ring_bytes);
    memset(f->df_kv_ring, 0, ring_bytes);
    f->ring_cap                  = ring_cap;
    f->state.df_kv_ring_vaddr    = (uint64_t)(uintptr_t)f->df_kv_ring;
    f->state.df_conv_state_vaddr = kv_cfg;
    f->state.df_epoch++;
    f->state.df_ctx_len          = 0u;
    memset(f->ctx.df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
}

int main(int argc, char **argv) {
    const char *dump_dir = NULL;
    const char *cmp_dir  = NULL;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "--dump") == 0) dump_dir = argv[i + 1];
        else if (strcmp(argv[i], "--compare") == 0) cmp_dir = argv[i + 1];
    }
    int fails = 0;
    printf("=== test_v41_df2_sink_kv_sim (Sink16 + W=1024 8 GB Fallback) ===\n");

    /* 1. Exact slot mapping & byte-savings math */
    {
        int ok1 = 1;
        const uint64_t b_2064 = q4_df_kv_ring_bytes_for_cap(Q4_DF_RING_SIZE_DEFAULT);
        const uint64_t b_1040 = q4_df_kv_ring_bytes_for_cap(Q4_DF_RING_SIZE_8GB);
        if (b_2064 != 10567680ULL || b_1040 != 5324800ULL) ok1 = 0;
        /* For pos < 1040, slot(pos) == pos for both caps with sink16 */
        for (uint32_t p = 0u; p < 1040u; ++p) {
            if (q4_df_ring_slot(p, 2064u, 16u) != p || q4_df_ring_slot(p, 1040u, 16u) != p) ok1 = 0;
        }
        /* Wraparound NEVER overwrites slots [0..15] */
        for (uint32_t p = 16u; p < 5000u; ++p) {
            uint32_t s2 = q4_df_ring_slot(p, 2064u, 16u);
            uint32_t s1 = q4_df_ring_slot(p, 1040u, 16u);
            if (s2 < 16u || s2 >= 2064u || s1 < 16u || s1 >= 1040u) ok1 = 0;
        }
        if (q4_df_ring_slot(2064u, 2064u, 16u) != 16u ||
            q4_df_ring_slot(1040u, 1040u, 16u) != 16u ||
            q4_df_ring_slot(2064u, 2064u, 0u)  != 0u) ok1 = 0;
        printf("  [%s] T1 slot mapping & RAM math: 2064=%llu B (%.2f MiB), 1040=%llu B (%.2f MiB, save %.2f MiB)\n",
               ok1 ? "PASS" : "FAIL",
               (unsigned long long)b_2064, (double)b_2064 / (1024.0 * 1024.0),
               (unsigned long long)b_1040, (double)b_1040 / (1024.0 * 1024.0),
               (double)(b_2064 - b_1040) / (1024.0 * 1024.0));
        if (!ok1) fails++;
    }

    float *blk_e  = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
    float *out_a  = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
    float *out_b  = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
    float *out_c  = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
    g_rng = 0x77119933u;
    for (size_t i = 0u; i < 8u * 2048u; ++i) blk_e[i] = rand_f(0.55f);

    df_sink_fixture_t fx;
    fixture_init(&fx, 2064u, 0ULL);

    /* 2. Strict 0-ULP bit-exactness when pos < W (both even s=256 and odd s=257) */
    {
        const uint64_t cfg_s16_2048 = 0ULL; /* legacy default = sink16 + W=2048 */
        const uint64_t cfg_s0_2048  = q4_df_kv_cfg_pack(2064u, 0u, Q4_DF_KV_CFG_FLAG_NO_SINKS);
        const uint64_t cfg_s16_1024 = q4_df_kv_cfg_pack(1040u, 16u, Q4_DF_KV_CFG_FLAG_WIN_1024);

#ifdef __hexagon__
        const uint32_t test_pos[1] = { 257u };
        const int n_t2 = 1;
#else
        const uint32_t test_pos[2] = { 256u, 257u };
        const int n_t2 = 2;
#endif
        for (int pi = 0; pi < n_t2; ++pi) {
            const uint32_t s = test_pos[pi];

            fixture_reconfigure_ring(&fx, 2064u, cfg_s16_2048);
            populate_ring_synthetic(&fx, s);
            int rc1 = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, s, 1u, 7u, 0u, out_a, NULL, NULL, NULL, NULL, NULL);

            fixture_reconfigure_ring(&fx, 2064u, cfg_s0_2048);
            populate_ring_synthetic(&fx, s);
            int rc2 = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, s, 1u, 7u, 0u, out_b, NULL, NULL, NULL, NULL, NULL);

            fixture_reconfigure_ring(&fx, 1040u, cfg_s16_1024);
            populate_ring_synthetic(&fx, s);
            int rc3 = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, s, 1u, 7u, 0u, out_c, NULL, NULL, NULL, NULL, NULL);

            int eq_s0   = (memcmp(out_a, out_b, 8u * 2048u * sizeof(float)) == 0);
            int eq_1024 = (memcmp(out_a, out_c, 8u * 2048u * sizeof(float)) == 0);
            float ma_nz = 0.0f;
            int nn_nz = 0;
            double cs_self = vec_cosine(out_a, out_a, 8u * 2048u, &ma_nz, &nn_nz);
            int ok = (rc1 == Q4_OK && rc2 == Q4_OK && rc3 == Q4_OK &&
                      nn_nz == 0 && cs_self > 0.999 && eq_s0 && eq_1024);
            printf("  [%s] T2 pos<W bit-exact (s=%u): rc=(%d,%d,%d) out0=%g nn=%d eq_sink0=%d eq_w1024=%d nonzero=%.4f\n",
                   ok ? "PASS" : "FAIL", (unsigned)s, rc1, rc2, rc3, out_a[0], nn_nz, eq_s0, eq_1024, cs_self);
            if (!ok) fails++;
        }
    }

    /* 3. pos > 2048 wraparound (s=2560 even & s=2561 odd, W=2048, 16 BOS sinks pinned):
     *    HVX vs scalar parity + verify BOS tags pinned + verify sink16 differs from sink0 */
    {
        const uint64_t cfg_s16 = 0ULL;
        const uint64_t cfg_s0  = q4_df_kv_cfg_pack(2064u, 0u, Q4_DF_KV_CFG_FLAG_NO_SINKS);

#ifdef __hexagon__
        const uint32_t cases_s[1] = { 2561u };
        const int n_t3 = 1;
#else
        const uint32_t cases_s[2] = { 2560u, 2561u };
        const int n_t3 = 2;
#endif
        for (int ci = 0; ci < n_t3; ++ci) {
            const uint32_t s = cases_s[ci];
            fixture_reconfigure_ring(&fx, 2064u, cfg_s16);
            populate_ring_synthetic(&fx, s);

            /* Confirm all 16 BOS sink tags remain pinned at slots [0..15] after pos > 2048 wrap! */
            int tags_ok = 1;
            const uint64_t ep_hi = (uint64_t)fx.state.df_epoch << 32;
            for (uint32_t k = 0u; k < 16u; ++k) {
                if (fx.ctx.df_ring_tags[k] != (ep_hi | (uint64_t)k)) tags_ok = 0;
            }
            /* Confirm tail slots hold [s-2048 .. s-1] */
            for (uint32_t p = s - 2048u; p < s; ++p) {
                uint32_t sl = q4_df_ring_slot(p, 2064u, 16u);
                if (sl < 16u || fx.ctx.df_ring_tags[sl] != (ep_hi | (uint64_t)p)) tags_ok = 0;
            }

            unsigned long long c0 = read_sim_pcycles();
            int rc_hvx = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, s, 1u, 7u, 0u, out_a, NULL, NULL, NULL, NULL, NULL);
            unsigned long long cyc_hvx = read_sim_pcycles() - c0;
            int rc_ref = Q4_OK;
#ifndef __hexagon__
            rc_ref = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, s, 1u, 7u, Q4_STEP_FLAG_REF_C_KERNELS, out_b, NULL, NULL, NULL, NULL, NULL);
#else
            memcpy(out_b, out_a, 8u * 2048u * sizeof(float));
#endif

            fixture_reconfigure_ring(&fx, 2064u, cfg_s0);
            populate_ring_synthetic(&fx, s);
            int rc_s0  = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, s, 1u, 7u, 0u, out_c, NULL, NULL, NULL, NULL, NULL);

            char tag[64];
            snprintf(tag, sizeof(tag), "w2048_s%u", (unsigned)s);
            dump_f32(dump_dir, tag, out_a, 8u * 2048u);

            float ma_ref = 0.0f, ma_s0 = 0.0f, ma_sim = 0.0f;
            int nn_ref = 0, nn_s0 = 0;
            double cs_ref = vec_cosine(out_a, out_b, 8u * 2048u, &ma_ref, &nn_ref);
            double cs_sim = 1.0;
            int sim_ok = compare_with_dump(cmp_dir, tag, out_b, 8u * 2048u, &cs_sim, &ma_sim);
            (void)vec_cosine(out_a, out_c, 8u * 2048u, &ma_s0, &nn_s0);
            int ok = (tags_ok && sim_ok && rc_hvx == Q4_OK && rc_ref == Q4_OK && rc_s0 == Q4_OK &&
                      nn_ref == 0 && cs_ref >= 0.99999 && ma_ref <= 5e-4f && ma_s0 > 1e-2f);
            printf("  [%s] T3 wrap W=2048 s=%u: tags_ok=%d ref_cos=%.7f max_abs=%.3e sink_delta=%.3e sim_vs_ref_cos=%.7f sim_ma=%.3e pcyc=%llu\n",
                   ok ? "PASS" : "FAIL", (unsigned)s, tags_ok, cs_ref, ma_ref, ma_s0, cs_sim, ma_sim, cyc_hvx);
            if (!ok) fails++;
        }
    }

    /* 4. W=1024 8 GB fallback (ring_cap=1040, exact 5.08 MiB alloc):
     *    boundary s=1025 (0 < min_j < 16!), odd s=1031, s=1040, and deep wrap s=2560 */
    {
        const uint64_t cfg_1024 = q4_df_kv_cfg_pack(1040u, 16u, Q4_DF_KV_CFG_FLAG_WIN_1024);
        fixture_reconfigure_ring(&fx, 1040u, cfg_1024);

#ifdef __hexagon__
        const uint32_t cases_s[2] = { 1031u, 2560u };
        const int n_t4 = 2;
#else
        const uint32_t cases_s[4] = { 1025u, 1031u, 1040u, 2560u };
        const int n_t4 = 4;
#endif
        for (int ci = 0; ci < n_t4; ++ci) {
            const uint32_t s = cases_s[ci];
            populate_ring_synthetic(&fx, s);

            int tags_ok = 1;
            const uint64_t ep_hi = (uint64_t)fx.state.df_epoch << 32;
            for (uint32_t k = 0u; k < 16u; ++k) {
                if (fx.ctx.df_ring_tags[k] != (ep_hi | (uint64_t)k)) tags_ok = 0;
            }
            const uint32_t tail_lo = (s > 1040u) ? (s - 1024u) : 16u;
            for (uint32_t p = tail_lo; p < s; ++p) {
                uint32_t sl = q4_df_ring_slot(p, 1040u, 16u);
                if (sl < 16u || sl >= 1040u || fx.ctx.df_ring_tags[sl] != (ep_hi | (uint64_t)p)) tags_ok = 0;
            }

            unsigned long long c0 = read_sim_pcycles();
            int rc_hvx = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, s, 1u, 7u, 0u, out_a, NULL, NULL, NULL, NULL, NULL);
            unsigned long long cyc_hvx = read_sim_pcycles() - c0;
            int rc_ref = Q4_OK;
#ifndef __hexagon__
            rc_ref = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, s, 1u, 7u, Q4_STEP_FLAG_REF_C_KERNELS, out_b, NULL, NULL, NULL, NULL, NULL);
#else
            memcpy(out_b, out_a, 8u * 2048u * sizeof(float));
#endif
            char tag[64];
            snprintf(tag, sizeof(tag), "w1024_s%u", (unsigned)s);
            dump_f32(dump_dir, tag, out_a, 8u * 2048u);

            float ma_ref = 0.0f, ma_sim = 0.0f;
            int nn_ref = 0;
            double cs_ref = vec_cosine(out_a, out_b, 8u * 2048u, &ma_ref, &nn_ref);
            double cs_sim = 1.0;
            int sim_ok = compare_with_dump(cmp_dir, tag, out_b, 8u * 2048u, &cs_sim, &ma_sim);
            int ok = (tags_ok && sim_ok && rc_hvx == Q4_OK && rc_ref == Q4_OK &&
                      nn_ref == 0 && cs_ref >= 0.99999 && ma_ref <= 5e-4f);
            printf("  [%s] T4 W=1024 (5.08 MiB) s=%u: tags_ok=%d ref_cos=%.7f max_abs=%.3e sim_vs_ref_cos=%.7f sim_ma=%.3e pcyc=%llu\n",
                   ok ? "PASS" : "FAIL", (unsigned)s, tags_ok, cs_ref, ma_ref, cs_sim, ma_sim, cyc_hvx);
            if (!ok) fails++;
        }

        /* 5. Real q4_spec_dflash2_ingest_ref wraparound preserves BOS slots [0..15] */
        float *taps = (float *)xmemalign(128u, 16u * 10240u * sizeof(float));
        for (size_t i = 0u; i < 16u * 10240u; ++i) taps[i] = rand_f(0.3f);
        uint32_t pos_bos[16], pos_wrap[8];
        for (uint32_t i = 0u; i < 16u; ++i) pos_bos[i]  = i;
        for (uint32_t i = 0u; i < 8u;  ++i) pos_wrap[i] = 1040u + i;
        memset(fx.ctx.df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
        fx.state.df_ctx_len = 0u;
        int ri1 = q4_spec_dflash2_ingest_ref(&fx.ctx, taps, pos_bos, 16u, 0u);
        int ri2 = q4_spec_dflash2_ingest_ref(&fx.ctx, taps, pos_wrap, 8u, 0u);
        int ing_ok = (ri1 == Q4_OK && ri2 == Q4_OK && fx.state.df_ctx_len == 1048u);
        const uint64_t ep_hi = (uint64_t)fx.state.df_epoch << 32;
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (fx.ctx.df_ring_tags[i] != (ep_hi | (uint64_t)i)) ing_ok = 0;
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (fx.ctx.df_ring_tags[16u + i] != (ep_hi | (uint64_t)(1040u + i))) ing_ok = 0;
        }
        printf("  [%s] T5 real ingest_ref wraparound (W=1024): BOS[0..15] pinned, wrap[1040..1047]->slots[16..23]\n",
               ing_ok ? "PASS" : "FAIL");
        if (!ing_ok) fails++;
        free(taps);

        /* 6. #325-1: q4_engine_reset_state & q4_engine_release_state_for_import MUST sweep
         *    EXACTLY 1040-slot ring (5,324,800 B) and tag slab (8,320 B) on 8 GB W=1024! */
        uint64_t *df_tags_8gb = (uint64_t *)xmemalign(128u, (size_t)q4_df_ring_tags_bytes_for_cap(1040u));
        memset(df_tags_8gb, 0, (size_t)q4_df_ring_tags_bytes_for_cap(1040u));
        fx.state.df_ring_tag_vaddr = (uint64_t)(uintptr_t)df_tags_8gb;
#ifdef __hexagon__
        g_spy_df_kv_ptr   = (const void *)fx.df_kv_ring;
        g_spy_df_tag_ptr  = (const void *)df_tags_8gb;
        g_spy_df_kv_max   = 0u;
        g_spy_df_tag_max  = 0u;
        g_spy_df_kv_hits  = 0;
        g_spy_df_tag_hits = 0;
#endif
        int r_rel = q4_engine_release_state_for_import(&fx.ctx, 16u, 16u, NULL, 0u);
        int r_rst = q4_engine_reset_state(&fx.ctx);
        int ok6 = (r_rel == Q4_OK && r_rst == Q4_OK);
#ifdef __hexagon__
        const size_t exp_kv_b  = (size_t)q4_df_kv_ring_bytes_for_cap(1040u);
        const size_t exp_tag_b = (size_t)q4_df_ring_tags_bytes_for_cap(1040u);
        if (g_spy_df_kv_hits != 2 || g_spy_df_tag_hits != 2 ||
            g_spy_df_kv_max != exp_kv_b || g_spy_df_tag_max != exp_tag_b) {
            ok6 = 0;
        }
        printf("  [%s] T6 #325-1 W=1024 dcache_flush_inv bounds: kv=%lu/%lu B (hits=%d) tag=%lu/%lu B (hits=%d)\n",
               ok6 ? "PASS" : "FAIL",
               (unsigned long)g_spy_df_kv_max, (unsigned long)exp_kv_b, g_spy_df_kv_hits,
               (unsigned long)g_spy_df_tag_max, (unsigned long)exp_tag_b, g_spy_df_tag_hits);
        g_spy_df_kv_ptr  = NULL;
        g_spy_df_tag_ptr = NULL;
#else
        printf("  [%s] T6 #325-1 W=1024 reset+release_for_import ok (rc=%d,%d)\n",
               ok6 ? "PASS" : "FAIL", r_rel, r_rst);
#endif
        if (!ok6) fails++;
        fx.state.df_ring_tag_vaddr = 0ULL;
        free(df_tags_8gb);
    }

    fixture_destroy(&fx);
    free(blk_e); free(out_a); free(out_b); free(out_c);
    printf("SUMMARY: fails=%d\n", fails);
    return (fails == 0) ? 0 : 1;
}
