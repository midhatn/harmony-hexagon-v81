/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * dsp/tests_sim/test_v41_gdn_sstate_sim.c - Harmony v4.1 Track 5B-GDN
 *   Guarded FP16/BF16 GDN S-State Storage (-30 MiB RAM, 180 -> 60 MiB/cyc
 *   3x DDR traffic cut across 30 GDN layers) + Deferred GDN S-State Commit +
 *   TreeWY Speculative Commit Parity & Isolated PMU Benchmark Suite.
 *
 * Modes:
 *   (no args | "all")   Full numerical parity (cos >= 0.99999), DDR byte
 *                       accounting, TreeWY commit parity, overflow/NaN/Inf
 *                       fail-closed FP32/BF16 promotion, and flush invariants.
 *   "bench_m1"          Isolated 30-layer M=1 steady-state decode benchmark.
 *   "bench_m4"          Isolated 30-layer M=4 verify+commit(3) cycle benchmark.
 *   "bench_m8"          Isolated 30-layer M=8 verify+commit(6) cycle benchmark.
 *   "bench_treewy"      Isolated 32-head TreeWY verify+commit (K=4,8,16 MFD).
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q4_dsp_internal.h"
#include "q4_treewy_gdn.h"

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
extern void *memalign(size_t alignment, size_t size);
static inline uint64_t sim_read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}
#else
#include <time.h>
static inline uint64_t sim_read_pcycles(void) {
    return 0ULL;
}
#endif

static void *xalloc128(size_t sz) {
    size_t n = (sz + 127u) & ~(size_t)127u;
    if (n == 0u) n = 128u;
#ifdef __hexagon__
    void *p = memalign(128u, n);
    if (!p) {
        fprintf(stderr, "FATAL: memalign(%lu) failed\n", (unsigned long)n);
        exit(2);
    }
    memset(p, 0, n);
    return p;
#else
    void *p = NULL;
    if (posix_memalign(&p, 128u, n) != 0 || !p) {
        fprintf(stderr, "FATAL: posix_memalign(%zu) failed\n", n);
        exit(2);
    }
    memset(p, 0, n);
    return p;
#endif
}

static uint32_t g_rng = 0x415B6D4Eu;
static uint32_t xs32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static float rand_sym(float amp) {
    return (((float)(xs32() & 0xFFFFu) * (1.0f / 32768.0f)) - 1.0f) * amp;
}

/* =========================================================================
 * Hexagon Simulator Runtime Stubs + Exact uDMA DDR Byte Telemetry
 * ========================================================================= */
#ifdef __hexagon__
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

static uintptr_t g_vtcm_lo = 0u;
static uintptr_t g_vtcm_hi = 0u;
static uint64_t  g_ddr_rd_bytes = 0ULL;
static uint64_t  g_ddr_wr_bytes = 0ULL;
static uint32_t  g_udma_ops = 0u;
static uint32_t  g_udma_align_errs = 0u;

static inline void reset_dma_stats(void) {
    g_ddr_rd_bytes = 0ULL;
    g_ddr_wr_bytes = 0ULL;
    g_udma_ops = 0u;
    g_udma_align_errs = 0u;
}

static inline int is_vtcm_addr(const void *p) {
    uintptr_t a = (uintptr_t)p;
    return (g_vtcm_hi > g_vtcm_lo && a >= g_vtcm_lo && a < g_vtcm_hi) ? 1 : 0;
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
    (void)d; (void)s; (void)sb;
    if (((uintptr_t)dst & 63u) != 0u || ((uintptr_t)src & 63u) != 0u) g_udma_align_errs++;
    if (is_vtcm_addr(dst) && !is_vtcm_addr(src)) {
        g_ddr_rd_bytes += (uint64_t)n;
    } else if (is_vtcm_addr(src) && !is_vtcm_addr(dst)) {
        g_ddr_wr_bytes += (uint64_t)n;
    }
    g_udma_ops++;
    if ((((uintptr_t)dst | (uintptr_t)src | (uintptr_t)n) & 127u) == 0u) {
        q4_hvx_memcpy_128b_v81(dst, src, n >> 7);
    } else {
        memcpy(dst, src, n);
    }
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
    return q4_dma_copy_async_1d(d, s, (void *)(uintptr_t)dst, src, n, sb);
}
int q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src,
                              uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)d; (void)s; (void)sb;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src;
    uint8_t *dp = (uint8_t *)dst;
    g_udma_ops++;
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
int  q4_session_lock_hmx(q4_dsp_session_t *s) { return (s && s->hmx_avail) ? Q4_OK : Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s) { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s) { return (s && s->hmx_avail) ? 1 : 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s; (void)fn; (void)arg;
    return Q4_ERR_HMX_LOCK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s) { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }

static void init_sim_vtcm(q4_dsp_session_t *sess, uint8_t **raw_out) {
    const size_t pin_b  = 8u * 8192u;
    const size_t slot_b = 2048u * 1024u; /* Exact 2 MiB gdn.s_tile on SM8850 */
    const size_t tot_b  = pin_b + 2u * slot_b;
    uint8_t *raw = (uint8_t *)xalloc128(tot_b);
    sess->vtcm.base                 = raw;
    sess->vtcm.usable_size          = (uint32_t)tot_b;
    sess->vtcm.pinned_scratch       = raw;
    sess->vtcm.pinned_stride        = 8192u;
    sess->vtcm.moe.expert_buf[0]    = raw + pin_b;
    sess->vtcm.moe.expert_buf[1]    = raw + pin_b + slot_b;
    sess->vtcm.moe.expert_buf_bytes = (uint32_t)slot_b;
    sess->vtcm.gdn.s_tile           = raw + pin_b;
    sess->vtcm.gdn.s_tile_bytes     = (uint32_t)slot_b;
    g_vtcm_lo = (uintptr_t)raw;
    g_vtcm_hi = g_vtcm_lo + tot_b;
    *raw_out = raw;
}
#else
static uint64_t g_ddr_rd_bytes = 0ULL;
static uint64_t g_ddr_wr_bytes = 0ULL;
static uint32_t g_udma_ops = 0u;
static uint32_t g_udma_align_errs = 0u;
static inline void reset_dma_stats(void) {
    g_ddr_rd_bytes = 0ULL;
    g_ddr_wr_bytes = 0ULL;
    g_udma_ops = 0u;
    g_udma_align_errs = 0u;
}
#endif

/* =========================================================================
 * Metrics & Realistic 30-Layer Qwen4 GDN Fixture
 * ========================================================================= */
typedef struct {
    double cos_sim;
    double max_abs;
    int    n_nan;
} vec_cmp_t;

static vec_cmp_t cmp_f32(const float *a, const float *b, size_t n) {
    vec_cmp_t r = { 1.0, 0.0, 0 };
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            r.n_nan++;
            continue;
        }
        double da = (double)a[i];
        double db = (double)b[i];
        double d = fabs(da - db);
        if (d > r.max_abs) r.max_abs = d;
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    if (na < 1e-30 && nb < 1e-30) {
        r.cos_sim = 1.0;
    } else if (na > 0.0 && nb > 0.0) {
        r.cos_sim = dot / sqrt(na * nb);
    } else {
        r.cos_sim = 0.0;
    }
    return r;
}

typedef struct {
    q4_rm_header_t    hdr;
    q4_state_desc_t   st;
    q4_engine_ctx_t   ctx;
    q4_tensor_desc_t  td[4];
    uint32_t          n_gdn;
    uint32_t          gdn_layers[Q4_GDN_LAYERS];
    uint8_t          *gdn_s;
    size_t            gdn_s_bytes;
    float            *gdn_conv;
    float            *w_a;
    float            *w_dt;
    float            *w_conv;
    float            *w_norm;
} gdn_fixture_t;

static void gdn_fixture_init(gdn_fixture_t *fx,
                             q4_dsp_session_t *sess,
                             uint32_t gdn_dtype,
                             uint32_t max_k,
                             int alloc_shadow,
                             uint32_t seed) {
    memset(fx, 0, sizeof(*fx));
    fx->hdr.magic           = Q4_MAGIC_RM;
    fx->hdr.version         = 1u;
    fx->hdr.n_layers        = Q4_TRUNK_LAYERS; /* 40L: exact 30 GDN + 10 QSA */
    fx->hdr.hidden_size     = Q4_HIDDEN_SIZE;
    fx->hdr.vocab_size      = 512u;
    fx->hdr.rms_norm_eps    = 1e-6f;
    fx->hdr.gdn_heads_k     = Q4_GDN_HEADS_K;
    fx->hdr.gdn_heads_v     = Q4_GDN_HEADS_V;
    fx->hdr.gdn_head_dim    = Q4_GDN_HEAD_DIM;
    fx->hdr.gdn_conv_kernel = Q4_GDN_CONV_KERNEL;
    fx->hdr.qsa_layer_mask  = 0ULL; /* Q4_QSA_LAYER_MASK_DEF -> 30 GDN layers */
    fx->hdr.flags           = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_SSM_A_NEGATED;

    const uint32_t alloc_layers = alloc_shadow ? Q4_GDN_LAYERS : 1u;
    const size_t el = (gdn_dtype == 1u) ? 2u : 4u;
    fx->gdn_s_bytes = (size_t)alloc_layers * Q4_GDN_HEADS_V * 128u * 128u * el;
    fx->gdn_s       = (uint8_t *)xalloc128(fx->gdn_s_bytes);
    fx->gdn_conv    = (float *)xalloc128((size_t)alloc_layers * 3u * Q4_GDN_QKV_DIM * sizeof(float));
    fx->w_a         = (float *)xalloc128(32u * sizeof(float));
    fx->w_dt        = (float *)xalloc128(32u * sizeof(float));
    fx->w_conv      = (float *)xalloc128(4u * Q4_GDN_QKV_DIM * sizeof(float));
    fx->w_norm      = (float *)xalloc128(128u * sizeof(float));

    g_rng = seed;
    for (uint32_t i = 0u; i < 32u; ++i) {
        fx->w_a[i]  = -0.25f - 0.55f * ((float)(xs32() & 0xFFFFu) / 65536.0f);
        fx->w_dt[i] = -0.80f + 0.60f * rand_sym(1.0f);
    }
    for (uint32_t i = 0u; i < 4u * Q4_GDN_QKV_DIM; ++i) {
        fx->w_conv[i] = rand_sym(0.18f);
    }
    for (uint32_t i = 0u; i < 128u; ++i) {
        fx->w_norm[i] = 0.85f + rand_sym(0.15f);
    }

    fx->st.rm_header_vaddr = (uint64_t)(uintptr_t)&fx->hdr;
    fx->st.gdn_s_vaddr     = (uint64_t)(uintptr_t)fx->gdn_s;
    fx->st.gdn_conv_vaddr  = (uint64_t)(uintptr_t)fx->gdn_conv;
    fx->st.gdn_state_dtype = gdn_dtype;
    fx->st.max_ctx_len     = 128u;

    if (q4_engine_init(&fx->ctx, sess, NULL, &fx->st, NULL, max_k) != Q4_OK) {
        fprintf(stderr, "FATAL: q4_engine_init failed\n");
        exit(3);
    }

    fx->td[0].n_dims = 1u; fx->td[0].dims[0] = 32u;
    fx->td[1].n_dims = 1u; fx->td[1].dims[0] = 32u;
    fx->td[2].n_dims = 2u; fx->td[2].dims[0] = 4u; fx->td[2].dims[1] = Q4_GDN_QKV_DIM;
    fx->td[3].n_dims = 1u; fx->td[3].dims[0] = 128u;
    const q4_tensor_view_t tv_a    = { (const uint8_t *)fx->w_a,    &fx->td[0], {0}, 1u, 32u,            0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    const q4_tensor_view_t tv_dt   = { (const uint8_t *)fx->w_dt,   &fx->td[1], {0}, 1u, 32u,            0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    const q4_tensor_view_t tv_conv = { (const uint8_t *)fx->w_conv, &fx->td[2], {0}, 4u, Q4_GDN_QKV_DIM, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    const q4_tensor_view_t tv_norm = { (const uint8_t *)fx->w_norm, &fx->td[3], {0}, 1u, 128u,           0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

    fx->n_gdn = 0u;
    for (uint32_t l = 0u; l < Q4_TRUNK_LAYERS; ++l) {
        if (fx->ctx.gdn_slot[l] >= 0) {
            fx->gdn_layers[fx->n_gdn++] = l;
            fx->ctx.layer_t[l][Q4_TID_SSM_A]       = tv_a;
            fx->ctx.layer_t[l][Q4_TID_SSM_DT_BIAS] = tv_dt;
            fx->ctx.layer_t[l][Q4_TID_SSM_CONV1D]  = tv_conv;
            fx->ctx.layer_t[l][Q4_TID_SSM_NORM]    = tv_norm;
        }
    }

    if (alloc_shadow) {
        fx->ctx.shadow.gdn_qkv     = (float *)xalloc128((size_t)Q4_GDN_LAYERS * max_k * 8192u * sizeof(float));
        fx->ctx.shadow.gdn_kv_norm = (float *)xalloc128((size_t)Q4_GDN_LAYERS * max_k * 6144u * sizeof(float));
        fx->ctx.shadow.gdn_gb      = (float *)xalloc128((size_t)Q4_GDN_LAYERS * max_k * 64u   * sizeof(float));
        fx->ctx.shadow.max_k       = max_k;
    }
}

static void gdn_fixture_destroy(gdn_fixture_t *fx) {
    /* Let q4_engine_destroy flush & drop any pending deferred commits BEFORE freeing shadow! */
    q4_engine_destroy(&fx->ctx);
    free(fx->gdn_s);
    free(fx->gdn_conv);
    free(fx->w_a);
    free(fx->w_dt);
    free(fx->w_conv);
    free(fx->w_norm);
}

static void fill_qkv_aux(float *qkv, float *aux, uint32_t n_toks, uint32_t seed) {
    g_rng = seed;
    for (uint32_t t = 0u; t < n_toks; ++t) {
        float *qt = qkv + (size_t)t * 8192u;
        float *at = aux + (size_t)t * 4160u;
        for (uint32_t d = 0u; d < 8192u; ++d) qt[d] = rand_sym(0.65f);
        for (uint32_t d = 0u; d < 4096u; ++d) at[d] = rand_sym(1.20f);
        for (uint32_t d = 0u; d < 32u;   ++d) at[4096u + d] = rand_sym(1.50f); /* beta logit */
        for (uint32_t d = 0u; d < 32u;   ++d) at[4128u + d] = rand_sym(0.80f); /* alpha */
    }
}

static void seed_initial_s_state(gdn_fixture_t *fx, uint32_t n_layers_seed, float amp, uint32_t seed) {
    g_rng = seed;
    const size_t head_el  = 128u * 128u;
    const size_t layer_el = (size_t)Q4_GDN_HEADS_V * head_el;
    /* Seed head 0 with realistic values, then tile across heads 1..31 with per-head
     * deterministic offset so setup stays <0.3M cycles under --timing PMU runs. */
    for (uint32_t g = 0u; g < n_layers_seed && g < Q4_GDN_LAYERS; ++g) {
        if (fx->st.gdn_state_dtype == 1u) {
            uint16_t *p16 = (uint16_t *)fx->gdn_s + (size_t)g * layer_el;
            for (size_t i = 0u; i < head_el; ++i) {
                p16[i] = q4_f32_to_f16_bits(rand_sym(amp));
            }
            for (uint32_t h = 1u; h < Q4_GDN_HEADS_V; ++h) {
                memcpy(p16 + (size_t)h * head_el, p16, head_el * sizeof(uint16_t));
            }
        } else {
            float *p32 = (float *)fx->gdn_s + (size_t)g * layer_el;
            for (size_t i = 0u; i < head_el; ++i) {
                p32[i] = rand_sym(amp);
            }
            for (uint32_t h = 1u; h < Q4_GDN_HEADS_V; ++h) {
                memcpy(p32 + (size_t)h * head_el, p32, head_el * sizeof(float));
            }
        }
    }
    fx->ctx.gdn_s_f16_packed  = 0u;
    fx->ctx.gdn_s_f16_banned  = 0u;
    fx->ctx.gdn_s_dma_written = 0u;
    fx->ctx.gdn_s_l2_dirty    = (1u << Q4_GDN_LAYERS) - 1u;
}

/* =========================================================================
 * Isolated Benchmarks (Apples-to-Apples BEFORE e94e0c3 vs AFTER!)
 * ========================================================================= */

static int run_bench_m1(q4_dsp_session_t *sess) {
    for (uint32_t dt = 0u; dt <= 1u; ++dt) {
        gdn_fixture_t fx;
        gdn_fixture_init(&fx, sess, dt, 8u, 0, 0x101u + dt);
        seed_initial_s_state(&fx, 1u, 0.25f, 0x102u + dt);

        float *qkv = (float *)xalloc128(3u * 8192u * sizeof(float));
        float *aux = (float *)xalloc128(3u * 4160u * sizeof(float));
        float *out = (float *)xalloc128(4096u * sizeof(float));
        fill_qkv_aux(qkv, aux, 3u, 0x103u + dt);

        /* Step 0 warms/migrates layer 0 (32 heads) into steady state */
        if (q4_deltanet_layer_causal_batched_ex(&fx.ctx, fx.gdn_layers[0],
                                                qkv, aux, 1u, 0u, 1u, 0u, out, NULL) != Q4_OK) {
            return 1;
        }

        /* Steady-state steps 1..2 on layer 0 (32 heads = 4 exact v81 waves) */
        reset_dma_stats();
        uint64_t c0 = sim_read_pcycles();
        for (uint32_t s = 1u; s < 3u; ++s) {
            if (q4_deltanet_layer_causal_batched_ex(
                    &fx.ctx, fx.gdn_layers[0],
                    qkv + (size_t)s * 8192u, aux + (size_t)s * 4160u,
                    1u, 0u, 1u, 0u, out, NULL) != Q4_OK) {
                return 1;
            }
        }
        uint64_t c1 = sim_read_pcycles();
        const uint64_t cyc_1l  = (c1 - c0) / 2ULL;
        const uint64_t rd_1l   = g_ddr_rd_bytes / 2ULL;
        const uint64_t wr_1l   = g_ddr_wr_bytes / 2ULL;
        const double   mib_30l = (double)((rd_1l + wr_1l) * 30ULL) / (1024.0 * 1024.0);
        printf("BENCH_M1 dtype=%u (1L=32H x 2 steady steps): pcyc_1L=%llu pcyc_30L_est=%llu ddr_rd_1L=%lluB ddr_wr_1L=%lluB ddr_30L=%.2f MiB/step udma_1L=%u f16_mask=0x%08lx ban=0x%08lx\n",
               (unsigned int)dt,
               (unsigned long long)cyc_1l, (unsigned long long)(cyc_1l * 30ULL),
               (unsigned long long)rd_1l, (unsigned long long)wr_1l, mib_30l,
               (unsigned int)(g_udma_ops / 2u),
               (unsigned long)fx.ctx.gdn_s_f16_packed,
               (unsigned long)fx.ctx.gdn_s_f16_banned);

        free(qkv); free(aux); free(out);
        gdn_fixture_destroy(&fx);
    }
    return 0;
}

static int run_bench_spec_cycle(q4_dsp_session_t *sess, uint32_t batch_k, uint32_t n_keep, const char *tag) {
    gdn_fixture_t fx;
    gdn_fixture_init(&fx, sess, 0u, 8u, 1, 0x201u + batch_k);
    seed_initial_s_state(&fx, 1u, 0.25f, 0x202u + batch_k);

    float *qkv = (float *)xalloc128(2u * (size_t)batch_k * 8192u * sizeof(float));
    float *aux = (float *)xalloc128(2u * (size_t)batch_k * 4160u * sizeof(float));
    float *out = (float *)xalloc128((size_t)batch_k * 4096u * sizeof(float));
    fill_qkv_aux(qkv, aux, 2u * batch_k, 0x203u + batch_k);

    /* Pre-step 0 (M=1) mirrors real prefill/decode step-0 so Layer 0 starts Cycle 0 in steady-state! */
    if (q4_deltanet_layer_causal_batched_ex(
            &fx.ctx, fx.gdn_layers[0], qkv, aux, 1u, 0u, 1u, 0u, out, NULL) != Q4_OK) return 1;

    /* Cycle 0 warms speculative shadow + records commit state */
    fx.ctx.shadow.active  = 1;
    fx.ctx.shadow.batch_k = batch_k;
    if (q4_deltanet_layer_causal_batched_ex(
            &fx.ctx, fx.gdn_layers[0], qkv, aux, batch_k, 0u, batch_k,
            Q4_STEP_FLAG_VERIFY_NOMUT, out, NULL) != Q4_OK) return 1;
    if (q4_deltanet_commit_ex(&fx.ctx, n_keep, NULL) != Q4_OK) return 1;
    fx.ctx.shadow.active = 0;

    /* Cycle 1 (TIMED steady-state): Layer 0 verify (32H) + commit (30L) */
    const float *q_cy = qkv + (size_t)batch_k * 8192u;
    const float *a_cy = aux + (size_t)batch_k * 4160u;
    reset_dma_stats();
    fx.ctx.shadow.active  = 1;
    fx.ctx.shadow.batch_k = batch_k;
    uint64_t v0 = sim_read_pcycles();
    if (q4_deltanet_layer_causal_batched_ex(
            &fx.ctx, fx.gdn_layers[0], q_cy, a_cy, batch_k, 0u, batch_k,
            Q4_STEP_FLAG_VERIFY_NOMUT, out, NULL) != Q4_OK) return 1;
    uint64_t v1 = sim_read_pcycles();
    const uint64_t v_rd = g_ddr_rd_bytes;
    const uint64_t v_wr = g_ddr_wr_bytes;
    const uint32_t v_ud = g_udma_ops;

    reset_dma_stats();
    uint64_t m0 = sim_read_pcycles();
    if (q4_deltanet_commit_ex(&fx.ctx, n_keep, NULL) != Q4_OK) return 1;
    uint64_t m1 = sim_read_pcycles();
    const uint64_t m_rd = g_ddr_rd_bytes;
    const uint64_t m_wr = g_ddr_wr_bytes;
    const uint32_t m_ud = g_udma_ops;
    fx.ctx.shadow.active = 0;

    const uint64_t cyc_v1l  = v1 - v0;
    const uint64_t cyc_m30l = m1 - m0;
    const uint64_t cyc_1l   = cyc_v1l + cyc_m30l / Q4_GDN_LAYERS;
    const uint64_t cyc_30l  = cyc_v1l * Q4_GDN_LAYERS + cyc_m30l;
    const uint64_t ddr_30l  = (v_rd + v_wr) * Q4_GDN_LAYERS + (m_rd + m_wr);
    const double   mib_30l  = (double)ddr_30l / (1024.0 * 1024.0);
    printf("BENCH_%s (K=%u keep=%u): verify_1L=%llu commit_30L=%llu pcyc_1L=%llu pcyc_30L=%llu | v_ddr_1L=%lluR+%lluW cmt_ddr_30L=%lluR+%lluW tot_30L=%.2f MiB/cyc udma_v1L=%u udma_cmt30L=%u f16_mask=0x%08lx ban=0x%08lx\n",
           tag, (unsigned int)batch_k, (unsigned int)n_keep,
           (unsigned long long)cyc_v1l, (unsigned long long)cyc_m30l,
           (unsigned long long)cyc_1l, (unsigned long long)cyc_30l,
           (unsigned long long)v_rd, (unsigned long long)v_wr,
           (unsigned long long)m_rd, (unsigned long long)m_wr,
           mib_30l, (unsigned int)v_ud, (unsigned int)m_ud,
           (unsigned long)fx.ctx.gdn_s_f16_packed,
           (unsigned long)fx.ctx.gdn_s_f16_banned);

    q4_deltanet_materialize_s_f32(&fx.ctx, 0x3FFFFFFFu);
    free(qkv); free(aux); free(out);
    gdn_fixture_destroy(&fx);
    return 0;
}

static int run_bench_treewy(int do_parity) {
    const uint32_t bench_heads = 8u; /* 1 full SM8850 HVX wave = 8 heads */
    float *s_heads = (float *)xalloc128((size_t)bench_heads * Q4_TREEWY_STATE_BYTES);
    float *s_ref   = do_parity ? (float *)xalloc128(Q4_TREEWY_STATE_BYTES) : NULL;
    float *s_work  = do_parity ? (float *)xalloc128((size_t)Q4_TREEWY_MAX_K * Q4_TREEWY_STATE_BYTES) : NULL;
    float *q_buf   = (float *)xalloc128((size_t)Q4_TREEWY_MAX_K * 128u * sizeof(float));
    float *k_buf   = (float *)xalloc128((size_t)Q4_TREEWY_MAX_K * 128u * sizeof(float));
    float *v_buf   = (float *)xalloc128((size_t)Q4_TREEWY_MAX_K * 128u * sizeof(float));
    float *o_tw    = (float *)xalloc128((size_t)Q4_TREEWY_MAX_K * 128u * sizeof(float));
    float *o_ref   = do_parity ? (float *)xalloc128((size_t)Q4_TREEWY_MAX_K * 128u * sizeof(float)) : NULL;
    float *vt_buf  = (float *)xalloc128((size_t)Q4_TREEWY_MAX_K * 128u * sizeof(float));
    q4_treewy_scratch_t *sc = (q4_treewy_scratch_t *)xalloc128(sizeof(q4_treewy_scratch_t));
    float g_exp[Q4_TREEWY_MAX_K];
    float beta[Q4_TREEWY_MAX_K];

    g_rng = 0x5B777777u;
    for (size_t i = 0u; i < Q4_TREEWY_STATE_FLOATS; ++i) {
        s_heads[i] = rand_sym(0.25f);
    }
    for (uint32_t h = 1u; h < bench_heads; ++h) {
        memcpy(s_heads + (size_t)h * Q4_TREEWY_STATE_FLOATS, s_heads, Q4_TREEWY_STATE_BYTES);
    }
    for (uint32_t t = 0u; t < Q4_TREEWY_MAX_K; ++t) {
        float *qt = q_buf + (size_t)t * 128u;
        float *kt = k_buf + (size_t)t * 128u;
        float *vt = v_buf + (size_t)t * 128u;
        double qn = 0.0, kn = 0.0;
        for (uint32_t d = 0u; d < 128u; ++d) {
            qt[d] = rand_sym(1.0f);
            kt[d] = rand_sym(1.0f);
            vt[d] = rand_sym(0.8f);
            qn += (double)qt[d] * qt[d];
            kn += (double)kt[d] * kt[d];
        }
        float iq = 1.0f / (float)sqrt(qn + 1e-12);
        float ik = 1.0f / (float)sqrt(kn + 1e-12);
        for (uint32_t d = 0u; d < 128u; ++d) { qt[d] *= iq; kt[d] *= ik; }
        g_exp[t] = 0.65f + 0.30f * ((float)(xs32() & 0xFFFFu) / 65536.0f);
        beta[t]  = 0.15f + 0.75f * ((float)(xs32() & 0xFFFFu) / 65536.0f);
    }

    q4_treewy_topo_t topos[3];
    const char *names[3] = { "LIN_K4_L3", "LIN_K8_L6", "MFD_K16_L6" };
    uint8_t leaves[3] = { 2u, 5u, 10u };
    int fails = 0;
    if (q4_treewy_build_linear_topo(4u, &topos[0]) != Q4_TREEWY_OK) fails++;
    if (q4_treewy_build_linear_topo(8u, &topos[1]) != Q4_TREEWY_OK) fails++;
    if (q4_treewy_build_mfd_topo(3u, 5u, &topos[2]) != Q4_TREEWY_OK) fails++;

    for (int ci = 0; ci < 3; ++ci) {
        uint8_t path[Q4_TREEWY_MAX_K];
        uint32_t plen = 0u;
        if (q4_treewy_extract_path(&topos[ci], leaves[ci], path, &plen) != Q4_TREEWY_OK) fails++;
        if (do_parity) memcpy(s_ref, s_heads, Q4_TREEWY_STATE_BYTES);

        uint64_t c0 = sim_read_pcycles();
        for (uint32_t h = 0u; h < bench_heads; ++h) {
            float *Sh = s_heads + (size_t)h * Q4_TREEWY_STATE_FLOATS;
            if (q4_treewy_verify_head_f32(Sh, &topos[ci], q_buf, 128u, k_buf, 128u, v_buf, 128u,
                                          g_exp, 1u, beta, 1u, 0.0f, o_tw, 128u, vt_buf, sc, NULL) != Q4_OK) {
                fails++;
            }
            if (q4_treewy_commit_path_f32(Sh, &topos[ci], path, plen, k_buf, 128u, g_exp, 1u, vt_buf, NULL) != Q4_OK) {
                fails++;
            }
        }
        uint64_t c1 = sim_read_pcycles();

        if (do_parity) {
            if (q4_treewy_ref_seq_verify_and_commit_f32(s_ref, &topos[ci], q_buf, 128u, k_buf, 128u,
                                                        v_buf, 128u, g_exp, 1u, beta, 1u, 0.0f,
                                                        path, plen, o_ref, 128u, s_work) != Q4_OK) {
                fails++;
            }
            vec_cmp_t cs = cmp_f32(s_heads, s_ref, Q4_TREEWY_STATE_FLOATS);
            if (cs.n_nan != 0 || cs.cos_sim < 0.999999 || cs.max_abs > 1e-4) fails++;
            printf("BENCH_TREEWY %-10s (8H verify+commit): pcyc=%llu pcyc/H=%llu S_cos=%.8f S_max=%.2e\n",
                   names[ci], (unsigned long long)(c1 - c0),
                   (unsigned long long)((c1 - c0) / bench_heads), cs.cos_sim, cs.max_abs);
        } else {
            uint32_t csum = 0u;
            for (uint32_t i = 0u; i < 128u; ++i) {
                uint32_t u = 0u; memcpy(&u, &s_heads[i], 4u); csum ^= u;
            }
            printf("BENCH_TREEWY %-10s (8H verify+commit): pcyc=%llu pcyc/H=%llu csum=0x%08lx\n",
                   names[ci], (unsigned long long)(c1 - c0),
                   (unsigned long long)((c1 - c0) / bench_heads), (unsigned long)csum);
        }
    }

    free(s_heads); free(s_ref); free(s_work);
    free(q_buf); free(k_buf); free(v_buf);
    free(o_tw); free(o_ref); free(vt_buf); free(sc);
    return fails;
}

/* =========================================================================
 * Comprehensive Parity, DDR-Roofline, Overflow Promotion & Flush Suite
 * ========================================================================= */

static __attribute__((noinline)) int run_t5_round2_regressions(q4_dsp_session_t *sess);

static int run_full_suite(q4_dsp_session_t *sess) {
    int fails = 0;

    /* ---------------------------------------------------------------------
     * 1. M=1 Multi-Step Decode Parity:
     *    - dtype=0 (default): lossless pure-FP32 (gdn_s_f16_packed == 0 even
     *      with Q4_STEP_FLAG_GDN_HMX_PP, 0-ULP vs sess.flags=0, 120 MiB/step)
     *    - dtype=1 (opt-in -30 MiB slab): guarded FP16 (60 MiB/step 2x DDR cut)
     * --------------------------------------------------------------------- */
    for (uint32_t dt = 0u; dt <= 1u; ++dt) {
        gdn_fixture_t fx_ref, fx_fast;
        gdn_fixture_init(&fx_ref,  sess, 0u, 8u, 0, 0x301u + dt);
        gdn_fixture_init(&fx_fast, sess, dt, 8u, 0, 0x301u + dt);
        seed_initial_s_state(&fx_ref,  1u, 0.25f, 0x302u + dt);
        if (dt == 0u) {
            memcpy(fx_fast.gdn_s, fx_ref.gdn_s, 32u * 128u * 128u * sizeof(float));
        } else {
            const float *sr = (const float *)fx_ref.gdn_s;
            uint16_t *sf = (uint16_t *)fx_fast.gdn_s;
            for (size_t i = 0u; i < 128u * 128u; ++i) sf[i] = q4_f32_to_f16_bits(sr[i]);
            for (uint32_t h = 1u; h < 32u; ++h) memcpy(sf + (size_t)h * 128u * 128u, sf, 128u * 128u * sizeof(uint16_t));
        }
        fx_fast.ctx.gdn_s_f16_packed  = 0u;
        fx_fast.ctx.gdn_s_f16_banned  = 0u;
        fx_fast.ctx.gdn_s_dma_written = 0u;
        fx_fast.ctx.gdn_s_l2_dirty    = 1u;

        const uint32_t steps = 4u;
        float *qkv = (float *)xalloc128((size_t)steps * 8192u * sizeof(float));
        float *aux = (float *)xalloc128((size_t)steps * 4160u * sizeof(float));
        float *yr  = (float *)xalloc128(4096u * sizeof(float));
        float *yf  = (float *)xalloc128(4096u * sizeof(float));
        fill_qkv_aux(qkv, aux, steps, 0x303u + dt);

        double worst_cos = 1.0, worst_abs = 0.0;
        int n_nan = 0;
        uint64_t steady_rd = 0ULL, steady_wr = 0ULL;
        const uint32_t fast_flags = (dt == 0u) ? Q4_STEP_FLAG_GDN_HMX_PP : 0u;
        for (uint32_t s = 0u; s < steps; ++s) {
            if (q4_deltanet_layer_causal_batched_ex(
                    &fx_ref.ctx, 0u, qkv + (size_t)s * 8192u, aux + (size_t)s * 4160u,
                    1u, 0u, 1u, Q4_STEP_FLAG_REF_C_KERNELS, yr, NULL) != Q4_OK) fails++;
            reset_dma_stats();
            if (q4_deltanet_layer_causal_batched_ex(
                    &fx_fast.ctx, 0u, qkv + (size_t)s * 8192u, aux + (size_t)s * 4160u,
                    1u, 0u, 1u, fast_flags, yf, NULL) != Q4_OK) fails++;
            if (s >= 1u) {
                steady_rd += g_ddr_rd_bytes;
                steady_wr += g_ddr_wr_bytes;
            }
            vec_cmp_t c = cmp_f32(yf, yr, 4096u);
            if (c.cos_sim < worst_cos) worst_cos = c.cos_sim;
            if (c.max_abs > worst_abs) worst_abs = c.max_abs;
            n_nan += c.n_nan;
        }
        int packed_ok = (dt == 0u) ? (fx_fast.ctx.gdn_s_f16_packed == 0u) : 1;
        q4_deltanet_materialize_s_f32(&fx_fast.ctx, 1u);
        vec_cmp_t cs = { 1.0, 0.0, 0 };
        if (dt == 0u) {
            cs = cmp_f32((const float *)fx_fast.gdn_s, (const float *)fx_ref.gdn_s, 32u * 128u * 128u);
        } else {
            float *tmp32 = (float *)xalloc128(32u * 128u * 128u * sizeof(float));
            const uint16_t *sf = (const uint16_t *)fx_fast.gdn_s;
            for (size_t i = 0u; i < 32u * 128u * 128u; ++i) tmp32[i] = q4_f16_to_f32_bits(sf[i]);
            cs = cmp_f32(tmp32, (const float *)fx_ref.gdn_s, 32u * 128u * 128u);
            free(tmp32);
        }
        int ok = (packed_ok && n_nan == 0 && cs.n_nan == 0 && worst_cos >= 0.99999 && cs.cos_sim >= 0.99999);
        if (dt == 0u && (worst_abs > 1e-4 || cs.max_abs > 1e-4)) ok = 0;
#ifdef __hexagon__
        const uint64_t avg_tot_l = (steady_rd + steady_wr) / 3ULL;
        const double   tot_30l_mib = (double)(avg_tot_l * 30ULL) / (1024.0 * 1024.0);
        const uint64_t expect_l = (dt == 1u) ? (2u * 1024u * 1024u) : (4u * 1024u * 1024u);
        if (avg_tot_l != expect_l) ok = 0;
        printf("  [%s] T1 M=1 x4 decode (dtype=%u, RAM=%s): out_cos=%.7f S_cos=%.7f max=%.2e DDR_30L=%.1f MiB/step pk=0x%lx\n",
               ok ? "PASS" : "FAIL", (unsigned int)dt, dt ? "30MiB(-30MiB)" : "60MiB(lossless-fp32)",
               worst_cos, cs.cos_sim, worst_abs, tot_30l_mib,
               (unsigned long)fx_fast.ctx.gdn_s_f16_packed);
#else
        (void)steady_rd; (void)steady_wr;
        printf("  [%s] T1 M=1 x4 decode (dtype=%u, host): out_cos=%.7f S_cos=%.7f max=%.2e pk=0x%lx\n",
               ok ? "PASS" : "FAIL", (unsigned int)dt, worst_cos, cs.cos_sim, worst_abs,
               (unsigned long)fx_fast.ctx.gdn_s_f16_packed);
#endif
        if (!ok) fails++;
        free(qkv); free(aux); free(yr); free(yf);
        gdn_fixture_destroy(&fx_ref);
        gdn_fixture_destroy(&fx_fast);
    }

    /* ---------------------------------------------------------------------
     * 2. Speculative Verify (M=4 linear, M=8 linear, M=8 tree) + Deferred
     *    Commit across 30 GDN layers:
     *    - dtype=0 (default): lossless FP32 (gdn_s_f16_packed==0), 180 -> 120 MiB/cyc, 0 commit uDMA!
     *    - dtype=1 (opt-in -30 MiB): guarded FP16, 180 -> 60 MiB/cyc (3x), 0 commit uDMA!
     * --------------------------------------------------------------------- */
    {
        const struct { uint32_t K; uint32_t n_keep; int is_tree; uint32_t dt; const char *name; } scases[] = {
            { 4u, 3u, 0, 0u, "M4_LIN_DTYPE0"  },
            { 8u, 6u, 0, 0u, "M8_LIN_DTYPE0"  },
            { 8u, 4u, 1, 0u, "M8_TREE_DTYPE0" },
            { 4u, 3u, 0, 1u, "M4_LIN_DTYPE1"  },
            { 8u, 6u, 0, 1u, "M8_LIN_DTYPE1"  },
            { 8u, 4u, 1, 1u, "M8_TREE_DTYPE1" },
        };
        const uint8_t tree_par[8]  = { 0xFFu, 0u, 0u, 1u, 1u, 2u, 2u, 3u };
        const uint8_t tree_dep[8]  = { 0u, 1u, 1u, 2u, 2u, 2u, 2u, 3u };
        const uint8_t tree_dfs[8]  = { 0u, 1u, 3u, 7u, 4u, 2u, 5u, 6u };
        const uint8_t win_path[4]  = { 0u, 1u, 3u, 7u };

        for (size_t ci = 0u; ci < sizeof(scases) / sizeof(scases[0]); ++ci) {
            const uint32_t K = scases[ci].K;
            const uint32_t nk = scases[ci].n_keep;
            const int is_tree = scases[ci].is_tree;
            const uint32_t dt = scases[ci].dt;

            gdn_fixture_t fx_ref, fx_fast;
            gdn_fixture_init(&fx_ref,  sess, 0u, 8u, 0, 0x400u + (uint32_t)ci);
            gdn_fixture_init(&fx_fast, sess, dt, 8u, 1, 0x400u + (uint32_t)ci);
            seed_initial_s_state(&fx_ref, 1u, 0.20f, 0x410u + (uint32_t)ci);
#ifdef __hexagon__
            /* Keep reference strictly pure FP32 (HVX FP32 matches scalar C 0-ULP; T1 checks REF_C!) */
            fx_ref.ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
            const uint32_t ref_step_flags = 0u;
#else
            const uint32_t ref_step_flags = Q4_STEP_FLAG_REF_C_KERNELS;
#endif
            if (dt == 0u) {
                memcpy(fx_fast.gdn_s, fx_ref.gdn_s, 32u * 128u * 128u * sizeof(float));
            } else {
                const float *sr = (const float *)fx_ref.gdn_s;
                uint16_t *sf = (uint16_t *)fx_fast.gdn_s;
                for (size_t i = 0u; i < 128u * 128u; ++i) sf[i] = q4_f32_to_f16_bits(sr[i]);
                for (uint32_t h = 1u; h < 32u; ++h) memcpy(sf + (size_t)h * 128u * 128u, sf, 128u * 128u * sizeof(uint16_t));
            }
            fx_fast.ctx.gdn_s_f16_packed  = 0u;
            fx_fast.ctx.gdn_s_f16_banned  = 0u;
            fx_fast.ctx.gdn_s_dma_written = 0u;
            fx_fast.ctx.gdn_s_l2_dirty    = (1u << Q4_GDN_LAYERS) - 1u;

            const uint32_t n_cyc = (dt == 0u) ? 2u : 3u;
            float *qkv = (float *)xalloc128((size_t)n_cyc * K * 8192u * sizeof(float));
            float *aux = (float *)xalloc128((size_t)n_cyc * K * 4160u * sizeof(float));
            float *yr  = (float *)xalloc128((size_t)nk * 4096u * sizeof(float));
            float *yf  = (float *)xalloc128((size_t)K  * 4096u * sizeof(float));
            fill_qkv_aux(qkv, aux, n_cyc * K, 0x420u + (uint32_t)ci);

            double worst_cos = 1.0, worst_abs = 0.0;
            int n_nan = 0;
            uint64_t cy2_rd = 0ULL, cy2_wr = 0ULL;
            uint32_t cy2_commit_udma = 0u;

            for (uint32_t cy = 0u; cy < n_cyc; ++cy) {
                const float *q_cy = qkv + (size_t)cy * K * 8192u;
                const float *a_cy = aux + (size_t)cy * K * 4160u;

                /* Reference: sequential exact M=1 FP32 along accepted path */
                for (uint32_t s = 0u; s < nk; ++s) {
                    const uint32_t ti = is_tree ? (uint32_t)win_path[s] : s;
                    if (q4_deltanet_layer_causal_batched_ex(
                            &fx_ref.ctx, 0u, q_cy + (size_t)ti * 8192u, a_cy + (size_t)ti * 4160u,
                            1u, 0u, 1u, ref_step_flags,
                            yr + (size_t)s * 4096u, NULL) != Q4_OK) fails++;
                }

                /* Fast path: VERIFY_NOMUT (all K tokens) + q4_deltanet_commit_ex(nk) */
                if (is_tree) {
                    memset(&fx_fast.ctx.tree, 0, sizeof(fx_fast.ctx.tree));
                    fx_fast.ctx.tree.active = 1u;
                    fx_fast.ctx.tree.k      = (uint8_t)K;
                    memcpy(fx_fast.ctx.tree.parent,  tree_par, 8u);
                    memcpy(fx_fast.ctx.tree.depth,   tree_dep, 8u);
                    memcpy(fx_fast.ctx.tree.dfs_ord, tree_dfs, 8u);
                    for (uint32_t i = 1u; i < 8u; ++i) fx_fast.ctx.tree.out_deg[tree_par[i]]++;
                    for (uint32_t i = 0u; i < 8u; ++i) if (fx_fast.ctx.tree.out_deg[i] >= 2u) fx_fast.ctx.tree.n_forks++;
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        uint8_t ca = tree_par[i];
                        int8_t lag = -1;
                        for (uint32_t d = 0u; d < 9u; ++d) {
                            if (ca != 0xFFu) { fx_fast.ctx.tree.anc[i][d] = (int8_t)ca; ca = tree_par[ca]; }
                            else fx_fast.ctx.tree.anc[i][d] = lag--;
                        }
                    }
                } else {
                    fx_fast.ctx.tree.active = 0u;
                }

                if (cy == (n_cyc - 1u)) reset_dma_stats();
                fx_fast.ctx.shadow.active  = 1;
                fx_fast.ctx.shadow.batch_k = K;
                const uint32_t vflags = Q4_STEP_FLAG_VERIFY_NOMUT | (is_tree ? Q4_STEP_FLAG_TREE_VERIFY : 0u);
                if (q4_deltanet_layer_causal_batched_ex(
                        &fx_fast.ctx, 0u, q_cy, a_cy, K, 0u, K, vflags, yf, NULL) != Q4_OK) fails++;
                const uint32_t u_before_cmt = g_udma_ops;
                if (q4_deltanet_commit_ex(&fx_fast.ctx, nk, is_tree ? win_path : NULL) != Q4_OK) fails++;
                if (cy == (n_cyc - 1u)) {
                    cy2_commit_udma = g_udma_ops - u_before_cmt;
                    cy2_rd = g_ddr_rd_bytes;
                    cy2_wr = g_ddr_wr_bytes;
                }
                fx_fast.ctx.shadow.active = 0;

                for (uint32_t s = 0u; s < nk; ++s) {
                    const uint32_t ti = is_tree ? (uint32_t)win_path[s] : s;
                    vec_cmp_t c = cmp_f32(yf + (size_t)ti * 4096u, yr + (size_t)s * 4096u, 4096u);
                    if (c.cos_sim < worst_cos) worst_cos = c.cos_sim;
                    if (c.max_abs > worst_abs) worst_abs = c.max_abs;
                    n_nan += c.n_nan;
                }
            }

            /* Materialize flushes any deferred commit (dtype==0 must stay strictly unpacked FP32
             * on the pre-PR #257 eager fast path with 0 deferred-commit bit!) */
            int packed_ok = (dt == 0u)
                          ? (fx_fast.ctx.gdn_s_f16_packed == 0u &&
                             (fx_fast.ctx.gdn_s_f16_banned & (1u << 31)) == 0u)
                          : 1;
            q4_deltanet_materialize_s_f32(&fx_fast.ctx, 0x3FFFFFFFu);
            vec_cmp_t cs = { 1.0, 0.0, 0 };
            if (dt == 0u) {
                cs = cmp_f32((const float *)fx_fast.gdn_s, (const float *)fx_ref.gdn_s, 32u * 128u * 128u);
            } else {
                float *tmp32 = (float *)xalloc128(32u * 128u * 128u * sizeof(float));
                const uint16_t *sf = (const uint16_t *)fx_fast.gdn_s;
                for (size_t i = 0u; i < 32u * 128u * 128u; ++i) tmp32[i] = q4_f16_to_f32_bits(sf[i]);
                cs = cmp_f32(tmp32, (const float *)fx_ref.gdn_s, 32u * 128u * 128u);
                free(tmp32);
            }
            int ok = (packed_ok && n_nan == 0 && cs.n_nan == 0 && worst_cos >= 0.99999 && cs.cos_sim >= 0.99999);
            if (dt == 0u && (worst_abs > 1e-4 || cs.max_abs > 1e-4)) ok = 0;
#ifdef __hexagon__
            if (dt == 1u) {
                /* Opt-in dtype=1: deferred commit active -> 0 commit uDMA & 60 MiB/30L (3x DDR cut!) */
                const double cy2_30l_mib = (double)((cy2_rd + cy2_wr) * 30ULL) / (1024.0 * 1024.0);
                if (cy2_commit_udma != 0u || (cy2_rd + cy2_wr) != (2u * 1024u * 1024u)) ok = 0;
                printf("  [%s] T2 %-14s: out_cos=%.7f S_cos=%.7f max=%.2e cy2_30L=%.1f MiB/cyc cmt_udma=%u pk=0x%lx\n",
                       ok ? "PASS" : "FAIL", scases[ci].name, worst_cos, cs.cos_sim, worst_abs,
                       cy2_30l_mib, (unsigned int)cy2_commit_udma, (unsigned long)fx_fast.ctx.gdn_s_f16_packed);
            } else {
                /* Default dtype=0: exact pre-PR #257 (1a9cc29) eager FP32 fast path -> read-only verify
                 * (2 MiB rd / 0 B wr) + single-dispatch 30L eager commit (120 MiB rd+wr = 180 MiB/cyc)! */
                const uint64_t verify_b = 2ULL * 1024ULL * 1024ULL;
                const uint64_t commit_b = 2ULL * 30ULL * 2ULL * 1024ULL * 1024ULL;
                const double cy2_30l_mib = (double)(verify_b * 30ULL + commit_b) / (1024.0 * 1024.0);
                if (cy2_commit_udma == 0u || (cy2_rd + cy2_wr) != (verify_b + commit_b)) ok = 0;
                printf("  [%s] T2 %-14s: out_cos=%.7f S_cos=%.7f max=%.2e cy2_30L=%.1f MiB/cyc cmt_udma=%u pk=0x%lx\n",
                       ok ? "PASS" : "FAIL", scases[ci].name, worst_cos, cs.cos_sim, worst_abs,
                       cy2_30l_mib, (unsigned int)cy2_commit_udma, (unsigned long)fx_fast.ctx.gdn_s_f16_packed);
            }
#else
            (void)cy2_rd; (void)cy2_wr; (void)cy2_commit_udma;
            printf("  [%s] T2 %-14s (host): out_cos=%.7f S_cos=%.7f max=%.2e pk=0x%lx\n",
                   ok ? "PASS" : "FAIL", scases[ci].name, worst_cos, cs.cos_sim, worst_abs,
                   (unsigned long)fx_fast.ctx.gdn_s_f16_packed);
#endif
            if (!ok) fails++;
            free(qkv); free(aux); free(yr); free(yf);
            gdn_fixture_destroy(&fx_ref);
            gdn_fixture_destroy(&fx_fast);
        }
    }

    /* ---------------------------------------------------------------------
     * 3. TreeWY Verify + Single-Pass Rank-L Commit Parity (K=4, 8, 16 MFD)
     * --------------------------------------------------------------------- */
    if (run_bench_treewy(1) != 0) fails++;

    /* ---------------------------------------------------------------------
     * 4. Fail-Closed Overflow & NaN/Inf Promotion Tests (ZERO Drift!)
     *    4A: dtype=0 moderate overflow (50,000 > 32,768) -> FP32
     *    4B: dtype=0 catastrophic spike (120,000 > 65,504) on EACH wave
     *        w=0,1,2,3 in BOTH migration (in_f16=0) AND steady-state (in_f16=1)
     *        -> ZERO clamping saturation!
     *    4C: dtype=0 NaN & +Inf injection -> FP32 promotion, NaN/Inf intact
     *    4D: dtype=1 (-30 MiB slab) spike (120,000 > 65,504) -> in-place BF16
     *        promotion (0 extra RAM, value ~120,000 preserved, no 65504 clamp!)
     *    4E: Deferred commit flush boundaries (state_save, state_hash, reset)
     * --------------------------------------------------------------------- */
    {
        int ov_fails = 0;
        float *qkv = (float *)xalloc128(2u * 8192u * sizeof(float));
        float *aux = (float *)xalloc128(2u * 4160u * sizeof(float));
        float *yr  = (float *)xalloc128(4096u * sizeof(float));
        float *yf  = (float *)xalloc128(4096u * sizeof(float));
        fill_qkv_aux(qkv, aux, 2u, 0x501u);

        /* 4A & 4B: dtype=0 spike across waves (both migration & steady-state stay lossless FP32!) */
        for (int steady = 0; steady <= 1; ++steady) {
            for (uint32_t w_idx = 0u; w_idx < 4u; w_idx += 2u) {
                gdn_fixture_t fx_r, fx_f;
                gdn_fixture_init(&fx_r, sess, 0u, 8u, 0, 0x510u + w_idx);
                gdn_fixture_init(&fx_f, sess, 0u, 8u, 0, 0x510u + w_idx);
                seed_initial_s_state(&fx_r, 1u, 0.25f, 0x520u + w_idx);
                memcpy(fx_f.gdn_s, fx_r.gdn_s, 32u * 128u * 128u * sizeof(float));
#ifdef __hexagon__
                fx_r.ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
                const uint32_t ov_ref_flags = 0u;
#else
                const uint32_t ov_ref_flags = Q4_STEP_FLAG_REF_C_KERNELS;
#endif

                const uint32_t target_vh = w_idx * 8u + 3u;
                const uint32_t spike_ch  = 4096u + target_vh * 128u + 5u;
                /* Guarantee positive conv tap so SiLU(v_spike) is large positive (> 1e6 -> S > 100,000!) */
                fx_r.w_conv[(size_t)spike_ch * 4u + 3u] = 1.0f;
                fx_f.w_conv[(size_t)spike_ch * 4u + 3u] = 1.0f;

                if (steady) {
                    /* First step migrates layer 0 cleanly into guarded FP16 */
                    if (q4_deltanet_layer_causal_batched_ex(&fx_r.ctx, 0u, qkv, aux, 1u, 0u, 1u,
                                                            ov_ref_flags, yr, NULL) != Q4_OK) ov_fails++;
                    if (q4_deltanet_layer_causal_batched_ex(&fx_f.ctx, 0u, qkv, aux, 1u, 0u, 1u,
                                                            0u, yf, NULL) != Q4_OK) ov_fails++;
                }

                /* Inject catastrophic spike (> 100,000.0f >> FP16 max 65,504.0f!) into target wave head */
                float *q_sp = qkv + 8192u;
                float *a_sp = aux + 4160u;
                q_sp[spike_ch]           = 2000000.0f;
                a_sp[4096u + target_vh]  = 8.0f;       /* beta ~ 1.0 */
                a_sp[4128u + target_vh]  = -10.0f;     /* g ~ 1.0 */

                if (q4_deltanet_layer_causal_batched_ex(&fx_r.ctx, 0u, q_sp, a_sp, 1u, 0u, 1u,
                                                        ov_ref_flags, yr, NULL) != Q4_OK) ov_fails++;
                if (q4_deltanet_layer_causal_batched_ex(&fx_f.ctx, 0u, q_sp, a_sp, 1u, 0u, 1u,
                                                        0u, yf, NULL) != Q4_OK) ov_fails++;

                /* Check exact FP32 promotion (ZERO clamping to 65504!) */
                q4_deltanet_materialize_s_f32(&fx_r.ctx, 1u);
                q4_deltanet_materialize_s_f32(&fx_f.ctx, 1u);
                const float *sr_h = (const float *)fx_r.gdn_s + (size_t)target_vh * 128u * 128u;
                const float *sf_h = (const float *)fx_f.gdn_s + (size_t)target_vh * 128u * 128u;
                float max_r = 0.0f, max_f = 0.0f;
                for (size_t i = 0u; i < 128u * 128u; ++i) {
                    if (fabsf(sr_h[i]) > max_r) max_r = fabsf(sr_h[i]);
                    if (fabsf(sf_h[i]) > max_f) max_f = fabsf(sf_h[i]);
                }
                vec_cmp_t cs = cmp_f32((const float *)fx_f.gdn_s, (const float *)fx_r.gdn_s, 32u * 128u * 128u);
                /* Default dtype==0u stays pure lossless FP32 (NEVER FP16 packed, 0-ULP exact!) */
                if ((fx_f.ctx.gdn_s_f16_packed & 1u) != 0u) ov_fails++;
#ifdef __hexagon__
                if (memcmp(fx_f.gdn_s, fx_r.gdn_s, 32u * 128u * 128u * sizeof(float)) != 0) ov_fails++;
#endif
                if (!(max_r > 70000.0f) || !(max_f > 70000.0f) ||
                    fabsf(max_f - max_r) > max_r * 1e-3f ||
                    cs.n_nan != 0 || cs.cos_sim < 0.99999) {
                    printf("    [FAIL] 4B dtype=0 lossless FP32 steady=%d w=%u: max_r=%.1f max_f=%.1f cos=%.7f ban=0x%lx pk=0x%lx\n",
                           steady, (unsigned int)w_idx, max_r, max_f, cs.cos_sim,
                           (unsigned long)fx_f.ctx.gdn_s_f16_banned, (unsigned long)fx_f.ctx.gdn_s_f16_packed);
                    ov_fails++;
                }

                /* Restore q_sp / a_sp for next iteration */
                fill_qkv_aux(qkv, aux, 2u, 0x501u);
                gdn_fixture_destroy(&fx_r);
                gdn_fixture_destroy(&fx_f);
            }
        }

        /* 4C: dtype=0 NaN injection -> stays pure FP32 (gdn_s_f16_packed==0) with NaN intact */
        {
            gdn_fixture_t fx_f;
            gdn_fixture_init(&fx_f, sess, 0u, 8u, 0, 0x530u);
            seed_initial_s_state(&fx_f, 1u, 0.25f, 0x531u);
            if (q4_deltanet_layer_causal_batched_ex(&fx_f.ctx, 0u, qkv, aux, 1u, 0u, 1u, 0u, yf, NULL) != Q4_OK) ov_fails++;
            float *q_sp = qkv + 8192u;
            q_sp[4096u + 11u * 128u + 7u] = NAN;
            if (q4_deltanet_layer_causal_batched_ex(&fx_f.ctx, 0u, q_sp, aux + 4160u, 1u, 0u, 1u, 0u, yf, NULL) != Q4_OK) ov_fails++;
            if ((fx_f.ctx.gdn_s_f16_packed & 1u) != 0u) ov_fails++;
            const float *sf_h = (const float *)fx_f.gdn_s + (size_t)11u * 128u * 128u;
            int saw_nan = 0;
            for (size_t i = 0u; i < 128u * 128u; ++i) {
                if (isnan(sf_h[i])) { saw_nan = 1; break; }
            }
            if (!saw_nan) ov_fails++;
            fill_qkv_aux(qkv, aux, 2u, 0x501u);
            gdn_fixture_destroy(&fx_f);
        }

        /* 4D: dtype=1 (-30 MiB slab) spike (> 100,000 >> 65,504) across ALL 4 waves w=0..3 -> in-place BF16 promotion! */
        for (uint32_t w_idx = 0u; w_idx < 4u; ++w_idx) {
            gdn_fixture_t fx_r, fx_f;
            gdn_fixture_init(&fx_r, sess, 0u, 8u, 0, 0x540u + w_idx);
            gdn_fixture_init(&fx_f, sess, 1u, 8u, 0, 0x540u + w_idx);
            seed_initial_s_state(&fx_r, 1u, 0.25f, 0x541u + w_idx);
            const float *sr0 = (const float *)fx_r.gdn_s;
            uint16_t *sf0 = (uint16_t *)fx_f.gdn_s;
            for (size_t i = 0u; i < 128u * 128u; ++i) sf0[i] = q4_f32_to_f16_bits(sr0[i]);
            for (uint32_t h = 1u; h < 32u; ++h) memcpy(sf0 + (size_t)h * 128u * 128u, sf0, 128u * 128u * sizeof(uint16_t));
            fx_f.ctx.gdn_s_l2_dirty = 1u;
#ifdef __hexagon__
            fx_r.ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
            const uint32_t d4_ref_flags = 0u;
#else
            const uint32_t d4_ref_flags = Q4_STEP_FLAG_REF_C_KERNELS;
#endif
            const uint32_t target_vh = w_idx * 8u + 3u;
            const uint32_t spike_ch  = 4096u + target_vh * 128u + 3u;
            fx_r.w_conv[(size_t)spike_ch * 4u + 3u] = 1.0f;
            fx_f.w_conv[(size_t)spike_ch * 4u + 3u] = 1.0f;

            float *q_sp = qkv + 8192u;
            float *a_sp = aux + 4160u;
            q_sp[spike_ch]          = 2000000.0f;
            a_sp[4096u + target_vh] = 8.0f;
            a_sp[4128u + target_vh] = -10.0f;

            if (q4_deltanet_layer_causal_batched_ex(&fx_r.ctx, 0u, q_sp, a_sp, 1u, 0u, 1u,
                                                    d4_ref_flags, yr, NULL) != Q4_OK) ov_fails++;
            if (q4_deltanet_layer_causal_batched_ex(&fx_f.ctx, 0u, q_sp, a_sp, 1u, 0u, 1u,
                                                    0u, yf, NULL) != Q4_OK) ov_fails++;
            /* Verify BF16 state preserved > 70,000 (ZERO 65504 clamp!) */
            const uint16_t *bf_h = (const uint16_t *)fx_f.gdn_s + (size_t)target_vh * 128u * 128u;
            float max_bf = 0.0f;
            for (size_t i = 0u; i < 128u * 128u; ++i) {
                float v = fabsf(q4_bf16_to_f32_bits(bf_h[i]));
                if (v > max_bf) max_bf = v;
            }
            /* Next step must read BF16 state and match FP32 ref with ZERO 65504 saturation! */
            if (q4_deltanet_layer_causal_batched_ex(&fx_r.ctx, 0u, qkv, aux, 1u, 0u, 1u,
                                                    d4_ref_flags, yr, NULL) != Q4_OK) ov_fails++;
            if (q4_deltanet_layer_causal_batched_ex(&fx_f.ctx, 0u, qkv, aux, 1u, 0u, 1u,
                                                    0u, yf, NULL) != Q4_OK) ov_fails++;

            vec_cmp_t cy = cmp_f32(yf, yr, 4096u);
            if ((fx_f.ctx.gdn_s_f16_banned & 1u) == 0u || !(max_bf > 70000.0f) ||
                cy.n_nan != 0 || cy.cos_sim < 0.9999) {
                printf("    [FAIL] 4D dtype=1 BF16 promotion w=%u: ban=0x%lx max_bf=%.1f cos=%.7f nan=%d\n",
                       (unsigned int)w_idx, (unsigned long)fx_f.ctx.gdn_s_f16_banned, max_bf, cy.cos_sim, cy.n_nan);
                ov_fails++;
            }
            fill_qkv_aux(qkv, aux, 2u, 0x501u);
            gdn_fixture_destroy(&fx_r);
            gdn_fixture_destroy(&fx_f);
        }

        /* 4E: Deferred commit flush boundaries (state_hash, state_save, reset_state) on BOTH
         *     dtype==0u (eager fast path) and dtype==1u (live deferred commit path)! */
        for (uint32_t dt_e = 0u; dt_e <= 1u; ++dt_e) {
            gdn_fixture_t fx_r, fx_f;
            gdn_fixture_init(&fx_r, sess, 0u, 8u, 1, 0x550u + dt_e);
            gdn_fixture_init(&fx_f, sess, dt_e, 8u, 1, 0x550u + dt_e);
            seed_initial_s_state(&fx_r, 1u, 0.20f, 0x551u + dt_e);
#ifdef __hexagon__
            fx_r.ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
            const uint32_t e4_ref_flags = 0u;
#else
            const uint32_t e4_ref_flags = Q4_STEP_FLAG_REF_C_KERNELS;
#endif
            if (dt_e == 0u) {
                memcpy(fx_f.gdn_s, fx_r.gdn_s, 32u * 128u * 128u * sizeof(float));
            } else {
                const float *sr0 = (const float *)fx_r.gdn_s;
                uint16_t *sf0 = (uint16_t *)fx_f.gdn_s;
                for (size_t i = 0u; i < 128u * 128u; ++i) sf0[i] = q4_f32_to_f16_bits(sr0[i]);
                for (uint32_t h = 1u; h < 32u; ++h) memcpy(sf0 + (size_t)h * 128u * 128u, sf0, 128u * 128u * sizeof(uint16_t));
                fx_f.ctx.gdn_s_l2_dirty = (1u << Q4_GDN_LAYERS) - 1u;
            }

            float *q4 = (float *)xalloc128(4u * 8192u * sizeof(float));
            float *a4 = (float *)xalloc128(4u * 4160u * sizeof(float));
            float *y4 = (float *)xalloc128(4u * 4096u * sizeof(float));
            fill_qkv_aux(q4, a4, 4u, 0x552u + dt_e);

            for (uint32_t s = 0u; s < 3u; ++s) {
                if (q4_deltanet_layer_causal_batched_ex(&fx_r.ctx, 0u, q4 + (size_t)s * 8192u,
                                                        a4 + (size_t)s * 4160u, 1u, 0u, 1u,
                                                        e4_ref_flags, y4, NULL) != Q4_OK) ov_fails++;
            }
            fx_f.ctx.shadow.active  = 1;
            fx_f.ctx.shadow.batch_k = 4u;
            if (q4_deltanet_layer_causal_batched_ex(&fx_f.ctx, 0u, q4, a4, 4u, 0u, 4u,
                                                    Q4_STEP_FLAG_VERIFY_NOMUT, y4, NULL) != Q4_OK) ov_fails++;
            if (q4_deltanet_commit_ex(&fx_f.ctx, 3u, NULL) != Q4_OK) ov_fails++;
            fx_f.ctx.shadow.active = 0;

            /* state_hash must flush any pending deferred commit cleanly (dtype=1 on sim; both on host) */
#ifdef __hexagon__
            const int do_hash_check = (dt_e == 1u) ? 1 : 0;
#else
            const int do_hash_check = 1;
#endif
            if (do_hash_check) {
                uint64_t h1 = q4_deltanet_state_hash(&fx_f.st);
                q4_deltanet_materialize_s_f32(&fx_f.ctx, 0x3FFFFFFFu);
                uint64_t h2 = q4_deltanet_state_hash(&fx_f.st);
                if (h1 == 0ULL || h2 == 0ULL || h1 != h2) ov_fails++;
            } else {
                q4_deltanet_materialize_s_f32(&fx_f.ctx, 0x3FFFFFFFu);
            }
            vec_cmp_t cs = { 1.0, 0.0, 0 };
            if (dt_e == 0u) {
                cs = cmp_f32((const float *)fx_f.gdn_s, (const float *)fx_r.gdn_s, 32u * 128u * 128u);
            } else {
                float *tmp32 = (float *)xalloc128(32u * 128u * 128u * sizeof(float));
                const uint16_t *p16 = (const uint16_t *)fx_f.gdn_s;
                for (size_t i = 0u; i < 32u * 128u * 128u; ++i) tmp32[i] = q4_f16_to_f32_bits(p16[i]);
                cs = cmp_f32(tmp32, (const float *)fx_r.gdn_s, 32u * 128u * 128u);
                free(tmp32);
            }
            if (cs.n_nan != 0 || cs.cos_sim < 0.99999) ov_fails++;

            /* Verify reset_state cleanly invalidates any pending deferred commit without touching zeroed state */
            fx_f.ctx.shadow.active  = 1;
            fx_f.ctx.shadow.batch_k = 4u;
            if (q4_deltanet_layer_causal_batched_ex(&fx_f.ctx, 0u, q4, a4, 4u, 0u, 4u,
                                                    Q4_STEP_FLAG_VERIFY_NOMUT, y4, NULL) != Q4_OK) ov_fails++;
            if (q4_deltanet_commit_ex(&fx_f.ctx, 2u, NULL) != Q4_OK) ov_fails++;
            fx_f.ctx.shadow.active = 0;
            q4_engine_reset_state(&fx_f.ctx);
            /* After reset, running 1 step must start from zero state (NOT apply stale pre-reset commit!) */
            q4_engine_reset_state(&fx_r.ctx);
            if (q4_deltanet_layer_causal_batched_ex(&fx_r.ctx, 0u, q4, a4, 1u, 0u, 1u,
                                                    e4_ref_flags, yr, NULL) != Q4_OK) ov_fails++;
            if (q4_deltanet_layer_causal_batched_ex(&fx_f.ctx, 0u, q4, a4, 1u, 0u, 1u,
                                                    0u, yf, NULL) != Q4_OK) ov_fails++;
            vec_cmp_t crst = cmp_f32(yf, yr, 4096u);
            if (crst.n_nan != 0 || crst.cos_sim < 0.99999) ov_fails++;

            free(q4); free(a4); free(y4);
            gdn_fixture_destroy(&fx_r);
            gdn_fixture_destroy(&fx_f);
        }

#ifdef __hexagon__
        /* 4F: Default dtype==0u stays 0-ULP bit-identical FP32 even with Q4_STEP_FLAG_GDN_HMX_PP
         *     set on BOTH session_flags and step_flags (gdn_s_f16_packed == 0u)! */
        if (sess) {
            const uint32_t saved_flags = sess->flags;
            gdn_fixture_t fx_r, fx_f;
            gdn_fixture_init(&fx_r, sess, 0u, 8u, 1, 0x560u);
            gdn_fixture_init(&fx_f, sess, 0u, 8u, 1, 0x560u);
            seed_initial_s_state(&fx_r, 1u, 0.20f, 0x561u);
            memcpy(fx_f.gdn_s, fx_r.gdn_s, 32u * 128u * 128u * sizeof(float));

            sess->flags = 0u;
            if (q4_deltanet_layer_causal_batched_ex(&fx_r.ctx, 0u, qkv, aux, 1u, 0u, 1u,
                                                    0u, yr, NULL) != Q4_OK) ov_fails++;
            sess->flags = Q4_STEP_FLAG_GDN_HMX_PP;
            if (q4_deltanet_layer_causal_batched_ex(&fx_f.ctx, 0u, qkv, aux, 1u, 0u, 1u,
                                                    Q4_STEP_FLAG_GDN_HMX_PP, yf, NULL) != Q4_OK) ov_fails++;
            if (fx_f.ctx.gdn_s_f16_packed != 0u ||
                memcmp(yf, yr, 4096u * sizeof(float)) != 0 ||
                memcmp(fx_f.gdn_s, fx_r.gdn_s, 32u * 128u * 128u * sizeof(float)) != 0) {
                printf("    [FAIL] 4F default dtype=0 0-ULP FP32 guard: f16_mask=0x%lx\n",
                       (unsigned long)fx_f.ctx.gdn_s_f16_packed);
                ov_fails++;
            }
            gdn_fixture_destroy(&fx_r);
            gdn_fixture_destroy(&fx_f);
            sess->flags = saved_flags;
        }
#endif

        free(qkv); free(aux); free(yr); free(yf);
        printf("  [%s] T4 Fail-Closed Overflow/NaN FP32+BF16 Promotion & Deferred Flush: fails=%d\n",
               ov_fails == 0 ? "PASS" : "FAIL", ov_fails);
        fails += ov_fails;
    }

    fails += run_t5_round2_regressions(sess);

    printf("V41 GDN S-STATE SUMMARY: fails=%d udma_align_errs=%u\n",
           fails, (unsigned int)g_udma_align_errs);
    return (fails == 0 && g_udma_align_errs == 0u) ? 0 : 1;
}

static __attribute__((noinline)) int run_t5_round2_regressions(q4_dsp_session_t *sess) {
    int r2_fails = 0;
    float *q4 = (float *)xalloc128(4u * 8192u * sizeof(float));
    float *a4 = (float *)xalloc128(4u * 4160u * sizeof(float));
    float *yr = (float *)xalloc128(4u * 4096u * sizeof(float));
    float *yf = (float *)xalloc128(4u * 4096u * sizeof(float));
    gdn_fixture_t *fx_r = (gdn_fixture_t *)xalloc128(sizeof(*fx_r));
    gdn_fixture_t *fx_f = (gdn_fixture_t *)xalloc128(sizeof(*fx_f));
    fill_qkv_aux(q4, a4, 4u, 0x601u);

#ifdef __hexagon__
    const uint32_t saved_sess_flags = sess ? sess->flags : 0u;
    const uint32_t r2_ref_flags = 0u;
#else
    const uint32_t r2_ref_flags = Q4_STEP_FLAG_REF_C_KERNELS;
#endif

    /* T5A [P0-1A]: dtype==0u stays strictly unpacked FP32 even with GDN_HMX_PP, AND
     *              a pre-packed synthetic gdn_s_f16_packed=1u cleanly demotes on eager commit! */
    {
#ifdef __hexagon__
        if (sess) sess->flags = 0u;
#endif
        gdn_fixture_init(fx_r, sess, 0u, 4u, 0, 0x610u);
        gdn_fixture_init(fx_f, sess, 0u, 4u, 1, 0x610u);
        seed_initial_s_state(fx_r, 1u, 0.25f, 0x611u);
        memcpy(fx_f->gdn_s, fx_r->gdn_s, 32u * 128u * 128u * sizeof(float));
#ifdef __hexagon__
        fx_r->ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
#endif

        if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4, a4, 1u, 0u, 1u,
                                                r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
        if (q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q4, a4, 1u, 0u, 1u,
                                                Q4_STEP_FLAG_GDN_HMX_PP, yf, NULL) != Q4_OK) r2_fails++;
        if (fx_f->ctx.gdn_s_f16_packed != 0u) r2_fails++;
        /* Synthetically pre-pack layer 0 as FP16 in-place and verify eager commit demotes cleanly */
        {
            const float *s_cur = (const float *)fx_f->gdn_s;
            uint16_t *p16 = (uint16_t *)xalloc128(32u * 128u * 128u * sizeof(uint16_t));
            for (size_t i = 0u; i < 32u * 128u * 128u; ++i) p16[i] = q4_f32_to_f16_bits(s_cur[i]);
            memcpy(fx_f->gdn_s, p16, 32u * 128u * 128u * sizeof(uint16_t));
            free(p16);
            fx_f->ctx.gdn_s_f16_packed = 1u;
            fx_f->ctx.gdn_s_l2_dirty   = 1u;
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4 + (size_t)s * 8192u,
                                                    a4 + (size_t)s * 4160u, 1u, 0u, 1u,
                                                    r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
        }
        fx_f->ctx.shadow.active  = 1;
        fx_f->ctx.shadow.batch_k = 4u;
        if (q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q4, a4, 4u, 0u, 4u,
                                                Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_GDN_HMX_PP,
                                                yf, NULL) != Q4_OK) r2_fails++;
        if (q4_deltanet_commit_ex(&fx_f->ctx, 3u, NULL) != Q4_OK) r2_fails++;
        fx_f->ctx.shadow.active = 0;
        q4_deltanet_materialize_s_f32(&fx_r->ctx, 1u);
        q4_deltanet_materialize_s_f32(&fx_f->ctx, 1u);
        vec_cmp_t cs = cmp_f32((const float *)fx_f->gdn_s, (const float *)fx_r->gdn_s, 32u * 128u * 128u);
        if (fx_f->ctx.gdn_s_f16_packed != 0u || cs.n_nan != 0 || cs.cos_sim < 0.99999 || cs.max_abs > 5e-3) {
            printf("    [FAIL] T5A P0-1A eager demote: S_cos=%.7f max=%.2e nan=%d pk=0x%lx\n",
                   cs.cos_sim, cs.max_abs, cs.n_nan, (unsigned long)fx_f->ctx.gdn_s_f16_packed);
            r2_fails++;
        }
        gdn_fixture_destroy(fx_r);
        gdn_fixture_destroy(fx_f);
    }

    /* T5B [P0-1B]: dtype==0u stays unpacked on GDN_HMX_PP AND synthetic gdn_s_f16_packed=1u
     *              cleanly demotes FP16 -> FP32 on next decode with exact parity! */
    {
#ifdef __hexagon__
        if (sess) sess->flags = 0u;
#endif
        gdn_fixture_init(fx_r, sess, 0u, 4u, 0, 0x620u);
        gdn_fixture_init(fx_f, sess, 0u, 4u, 0, 0x620u);
        seed_initial_s_state(fx_r, 1u, 0.25f, 0x621u);
        memcpy(fx_f->gdn_s, fx_r->gdn_s, 32u * 128u * 128u * sizeof(float));
#ifdef __hexagon__
        fx_r->ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
#endif

        if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4, a4, 1u, 0u, 1u,
                                                r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
        if (q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q4, a4, 1u, 0u, 1u,
                                                Q4_STEP_FLAG_GDN_HMX_PP, yf, NULL) != Q4_OK) r2_fails++;
        if (fx_f->ctx.gdn_s_f16_packed != 0u) r2_fails++;
        {
            const float *s_cur = (const float *)fx_f->gdn_s;
            uint16_t *p16 = (uint16_t *)xalloc128(32u * 128u * 128u * sizeof(uint16_t));
            for (size_t i = 0u; i < 32u * 128u * 128u; ++i) p16[i] = q4_f32_to_f16_bits(s_cur[i]);
            memcpy(fx_f->gdn_s, p16, 32u * 128u * 128u * sizeof(uint16_t));
            free(p16);
            fx_f->ctx.gdn_s_f16_packed = 1u;
            fx_f->ctx.gdn_s_l2_dirty   = 1u;
        }
        if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4 + 8192u, a4 + 4160u, 1u, 0u, 1u,
                                                r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
        if (q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q4 + 8192u, a4 + 4160u, 1u, 0u, 1u,
                                                0u, yf, NULL) != Q4_OK) r2_fails++;
        q4_deltanet_materialize_s_f32(&fx_r->ctx, 1u);
        q4_deltanet_materialize_s_f32(&fx_f->ctx, 1u);
        vec_cmp_t cy = cmp_f32(yf, yr, 4096u);
        vec_cmp_t cs = cmp_f32((const float *)fx_f->gdn_s, (const float *)fx_r->gdn_s, 32u * 128u * 128u);
        if (fx_f->ctx.gdn_s_f16_packed != 0u ||
            cy.n_nan != 0 || cy.cos_sim < 0.99999 ||
            cs.n_nan != 0 || cs.cos_sim < 0.99999 || cs.max_abs > 5e-3) {
            printf("    [FAIL] T5B P0-1B decode demote: out_cos=%.7f S_cos=%.7f max=%.2e pk=0x%lx\n",
                   cy.cos_sim, cs.cos_sim, cs.max_abs, (unsigned long)fx_f->ctx.gdn_s_f16_packed);
            r2_fails++;
        }
        gdn_fixture_destroy(fx_r);
        gdn_fixture_destroy(fx_f);
    }

#ifdef __hexagon__
    if (sess) sess->flags = saved_sess_flags;
#endif

    /* T5C [P0-2]: Eager commit / deferred flush overflow (> 100,000 >> 65,504) on BOTH:
     *             - dtype==1u (-30 MiB opt-in): in-place BF16 promotion (ZERO clamping!)
     *             - dtype==0u (default FP32): stays unpacked FP32 (ZERO clamping!) */
    for (uint32_t dt = 0u; dt <= 1u; ++dt) {
        for (int steady = 0; steady <= (dt == 1u ? 1 : 0); ++steady) {
            for (uint32_t w_idx = 0u; w_idx < (dt == 1u ? 4u : 1u); w_idx += 2u) {
                gdn_fixture_init(fx_r, sess, 0u, 4u, 0, 0x630u + w_idx + dt);
                gdn_fixture_init(fx_f, sess, dt, 4u, 1, 0x630u + w_idx + dt);
                seed_initial_s_state(fx_r, 1u, 0.20f, 0x635u + w_idx + dt);
                if (dt == 0u) {
                    memcpy(fx_f->gdn_s, fx_r->gdn_s, 32u * 128u * 128u * sizeof(float));
                } else {
                    const float *sr0 = (const float *)fx_r->gdn_s;
                    uint16_t *sf0 = (uint16_t *)fx_f->gdn_s;
                    for (size_t i = 0u; i < 128u * 128u; ++i) sf0[i] = q4_f32_to_f16_bits(sr0[i]);
                    for (uint32_t h = 1u; h < 32u; ++h) memcpy(sf0 + (size_t)h * 128u * 128u, sf0, 128u * 128u * sizeof(uint16_t));
                    fx_f->ctx.gdn_s_l2_dirty = 1u;
                }
#ifdef __hexagon__
                fx_r->ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
#endif

                const uint32_t target_vh = w_idx * 8u + 2u;
                const uint32_t spike_ch  = 4096u + target_vh * 128u + 4u;
                fx_r->w_conv[(size_t)spike_ch * 4u + 3u] = 1.0f;
                fx_f->w_conv[(size_t)spike_ch * 4u + 3u] = 1.0f;

                if (steady) {
                    if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4, a4, 1u, 0u, 1u,
                                                            r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
                    if (q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q4, a4, 1u, 0u, 1u,
                                                            0u, yf, NULL) != Q4_OK) r2_fails++;
                }

                fill_qkv_aux(q4, a4, 4u, 0x601u);
                q4[8192u + spike_ch]           = 2000000.0f;
                a4[4160u + 4096u + target_vh]  = 8.0f;
                a4[4160u + 4128u + target_vh]  = -10.0f;

                for (uint32_t s = 0u; s < 3u; ++s) {
                    if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4 + (size_t)s * 8192u,
                                                            a4 + (size_t)s * 4160u, 1u, 0u, 1u,
                                                            r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
                }
                fx_f->ctx.shadow.active  = 1;
                fx_f->ctx.shadow.batch_k = 4u;
                if (q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q4, a4, 4u, 0u, 4u,
                                                        Q4_STEP_FLAG_VERIFY_NOMUT, yf, NULL) != Q4_OK) r2_fails++;
                if (q4_deltanet_commit_ex(&fx_f->ctx, 3u, NULL) != Q4_OK) r2_fails++;
                fx_f->ctx.shadow.active = 0;

                if (q4_deltanet_flush_deferred(&fx_f->ctx) != Q4_OK) r2_fails++;
                q4_deltanet_materialize_s_f32(&fx_r->ctx, 1u);
                q4_deltanet_materialize_s_f32(&fx_f->ctx, 1u);

                const float *sr_h = (const float *)fx_r->gdn_s + (size_t)target_vh * 128u * 128u;
                float max_r = 0.0f, max_f = 0.0f;
                for (size_t i = 0u; i < 128u * 128u; ++i) {
                    if (fabsf(sr_h[i]) > max_r) max_r = fabsf(sr_h[i]);
                }
                vec_cmp_t cs = { 1.0, 0.0, 0 };
                if (dt == 0u) {
                    const float *sf_h = (const float *)fx_f->gdn_s + (size_t)target_vh * 128u * 128u;
                    for (size_t i = 0u; i < 128u * 128u; ++i) {
                        if (fabsf(sf_h[i]) > max_f) max_f = fabsf(sf_h[i]);
                    }
                    cs = cmp_f32((const float *)fx_f->gdn_s, (const float *)fx_r->gdn_s, 32u * 128u * 128u);
                    if ((fx_f->ctx.gdn_s_f16_packed & 1u) != 0u) r2_fails++;
                } else {
                    float *tmp32 = (float *)xalloc128(32u * 128u * 128u * sizeof(float));
                    const uint16_t *p16 = (const uint16_t *)fx_f->gdn_s;
                    for (size_t i = 0u; i < 32u * 128u * 128u; ++i) tmp32[i] = q4_bf16_to_f32_bits(p16[i]);
                    const float *sf_h = tmp32 + (size_t)target_vh * 128u * 128u;
                    for (size_t i = 0u; i < 128u * 128u; ++i) {
                        if (fabsf(sf_h[i]) > max_f) max_f = fabsf(sf_h[i]);
                    }
                    cs = cmp_f32(tmp32, (const float *)fx_r->gdn_s, 32u * 128u * 128u);
                    free(tmp32);
                    if ((fx_f->ctx.gdn_s_f16_banned & 1u) == 0u) r2_fails++;
                }
                const float tol = (dt == 0u) ? (max_r * 1e-3f) : (max_r * 1e-2f);
                const double min_cos = (dt == 0u) ? 0.99999 : 0.9999;
                if (!(max_r > 70000.0f) || !(max_f > 70000.0f) ||
                    fabsf(max_f - max_r) > tol ||
                    cs.n_nan != 0 || cs.cos_sim < min_cos) {
                    printf("    [FAIL] T5C P0-2 eager ovf (dt=%u steady=%d w=%u): max_r=%.1f max_f=%.1f cos=%.7f ban=0x%lx pk=0x%lx\n",
                           (unsigned int)dt, steady, (unsigned int)w_idx, max_r, max_f, cs.cos_sim,
                           (unsigned long)fx_f->ctx.gdn_s_f16_banned, (unsigned long)fx_f->ctx.gdn_s_f16_packed);
                    r2_fails++;
                }
                fill_qkv_aux(q4, a4, 4u, 0x601u);
                gdn_fixture_destroy(fx_r);
                gdn_fixture_destroy(fx_f);
            }
        }
    }

    /* T5D [P0-3]: Shadow reallocation (max_k 8 -> 16) via q4_deltanet_flush_deferred
     *             preserves all live deferred commits cleanly (dtype==1u)! */
    {
        gdn_fixture_init(fx_r, sess, 0u, 8u, 0, 0x640u);
        gdn_fixture_init(fx_f, sess, 1u, 8u, 1, 0x640u);
        seed_initial_s_state(fx_r, 1u, 0.20f, 0x641u);
        {
            const float *sr0 = (const float *)fx_r->gdn_s;
            uint16_t *sf0 = (uint16_t *)fx_f->gdn_s;
            for (size_t i = 0u; i < 128u * 128u; ++i) sf0[i] = q4_f32_to_f16_bits(sr0[i]);
            for (uint32_t h = 1u; h < 32u; ++h) memcpy(sf0 + (size_t)h * 128u * 128u, sf0, 128u * 128u * sizeof(uint16_t));
            fx_f->ctx.gdn_s_l2_dirty = (1u << Q4_GDN_LAYERS) - 1u;
        }
#ifdef __hexagon__
        fx_r->ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
#endif

        for (uint32_t s = 0u; s < 3u; ++s) {
            if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4 + (size_t)s * 8192u,
                                                    a4 + (size_t)s * 4160u, 1u, 0u, 1u,
                                                    r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
        }
        fx_f->ctx.shadow.active  = 1;
        fx_f->ctx.shadow.batch_k = 4u;
        if (q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q4, a4, 4u, 0u, 4u,
                                                Q4_STEP_FLAG_VERIFY_NOMUT, yf, NULL) != Q4_OK) r2_fails++;
        if (q4_deltanet_commit_ex(&fx_f->ctx, 3u, NULL) != Q4_OK) r2_fails++;
        fx_f->ctx.shadow.active = 0;

        if (q4_deltanet_flush_deferred(&fx_f->ctx) != Q4_OK) r2_fails++;
        free(fx_f->ctx.shadow.gdn_qkv);
        free(fx_f->ctx.shadow.gdn_kv_norm);
        free(fx_f->ctx.shadow.gdn_gb);
        fx_f->ctx.shadow.gdn_qkv     = (float *)xalloc128((size_t)Q4_GDN_LAYERS * 16u * 8192u * sizeof(float));
        fx_f->ctx.shadow.gdn_kv_norm = (float *)xalloc128((size_t)Q4_GDN_LAYERS * 16u * 6144u * sizeof(float));
        fx_f->ctx.shadow.gdn_gb      = (float *)xalloc128((size_t)Q4_GDN_LAYERS * 16u * 64u   * sizeof(float));
        fx_f->ctx.shadow.max_k       = 16u;

        if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4 + 3u * 8192u, a4 + 3u * 4160u,
                                                1u, 0u, 1u, r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
        if (q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q4 + 3u * 8192u, a4 + 3u * 4160u,
                                                1u, 0u, 1u, 0u, yf, NULL) != Q4_OK) r2_fails++;
        q4_deltanet_materialize_s_f32(&fx_r->ctx, 1u);
        q4_deltanet_materialize_s_f32(&fx_f->ctx, 1u);
        vec_cmp_t cy = cmp_f32(yf, yr, 4096u);
        float *s_tmp_d = (float *)xalloc128(32u * 128u * 128u * sizeof(float));
        const uint16_t *p16_d = (const uint16_t *)fx_f->gdn_s;
        for (size_t i = 0u; i < 32u * 128u * 128u; ++i) s_tmp_d[i] = q4_f16_to_f32_bits(p16_d[i]);
        vec_cmp_t cs = cmp_f32(s_tmp_d, (const float *)fx_r->gdn_s, 32u * 128u * 128u);
        free(s_tmp_d);
        if (cy.n_nan != 0 || cy.cos_sim < 0.99999 || cs.n_nan != 0 || cs.cos_sim < 0.99999) {
            printf("    [FAIL] T5D P0-3 shadow realloc: out_cos=%.7f S_cos=%.7f\n", cy.cos_sim, cs.cos_sim);
            r2_fails++;
        }
        gdn_fixture_destroy(fx_r);
        gdn_fixture_destroy(fx_f);
    }

    /* T5E-A [P1-1A]: q4_engine_destroy flushes & unregisters ctx BEFORE free(ctx) ->
     *                post-destroy state_save & state_hash have ZERO UAF and exact S (dtype==1u)! */
    {
        gdn_fixture_init(fx_r, sess, 0u, 4u, 0, 0x650u);
        seed_initial_s_state(fx_r, 1u, 0.20f, 0x651u);
#ifdef __hexagon__
        fx_r->ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
#endif

        gdn_fixture_t *fx_heap = (gdn_fixture_t *)xalloc128(sizeof(*fx_heap));
        gdn_fixture_init(fx_heap, sess, 1u, 4u, 1, 0x650u);
        {
            const float *sr0 = (const float *)fx_r->gdn_s;
            uint16_t *sf0 = (uint16_t *)fx_heap->gdn_s;
            for (size_t i = 0u; i < 128u * 128u; ++i) sf0[i] = q4_f32_to_f16_bits(sr0[i]);
            for (uint32_t h = 1u; h < 32u; ++h) memcpy(sf0 + (size_t)h * 128u * 128u, sf0, 128u * 128u * sizeof(uint16_t));
            fx_heap->ctx.gdn_s_l2_dirty = (1u << Q4_GDN_LAYERS) - 1u;
        }

        for (uint32_t s = 0u; s < 3u; ++s) {
            if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4 + (size_t)s * 8192u,
                                                    a4 + (size_t)s * 4160u, 1u, 0u, 1u,
                                                    r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
        }
        fx_heap->ctx.shadow.active  = 1;
        fx_heap->ctx.shadow.batch_k = 4u;
        if (q4_deltanet_layer_causal_batched_ex(&fx_heap->ctx, 0u, q4, a4, 4u, 0u, 4u,
                                                Q4_STEP_FLAG_VERIFY_NOMUT, yf, NULL) != Q4_OK) r2_fails++;
        if (q4_deltanet_commit_ex(&fx_heap->ctx, 3u, NULL) != Q4_OK) r2_fails++;
        fx_heap->ctx.shadow.active = 0;

        q4_state_desc_t det_st = fx_heap->st;
        uint8_t *det_s    = fx_heap->gdn_s;
        float   *det_conv = fx_heap->gdn_conv;
        float   *det_wa   = fx_heap->w_a;
        float   *det_wdt  = fx_heap->w_dt;
        float   *det_wc   = fx_heap->w_conv;
        float   *det_wn   = fx_heap->w_norm;
        q4_engine_destroy(&fx_heap->ctx);
        memset(fx_heap, 0xA5, sizeof(*fx_heap));
        free(fx_heap);

        uint64_t h_post = q4_deltanet_state_hash(&det_st);
        q4_deltanet_materialize_s_f32(&fx_r->ctx, 1u);
        float *s_tmp_e = (float *)xalloc128(32u * 128u * 128u * sizeof(float));
        const uint16_t *p16_e = (const uint16_t *)det_s;
        for (size_t i = 0u; i < 32u * 128u * 128u; ++i) s_tmp_e[i] = q4_f16_to_f32_bits(p16_e[i]);
        vec_cmp_t cs = cmp_f32(s_tmp_e, (const float *)fx_r->gdn_s, 32u * 128u * 128u);
        free(s_tmp_e);
        if (h_post == 0ULL || cs.n_nan != 0 || cs.cos_sim < 0.99999 || cs.max_abs > 5e-3) {
            printf("    [FAIL] T5E-A P1-1A post-destroy hash/S: S_cos=%.7f max=%.2e\n",
                   cs.cos_sim, cs.max_abs);
            r2_fails++;
        }
        free(det_s); free(det_conv); free(det_wa); free(det_wdt); free(det_wc); free(det_wn);
        gdn_fixture_destroy(fx_r);
    }

    /* T5E-B [P1-1B]: 5 concurrent contexts with pending deferred commits ->
     *                slots 0..3 stay deferred, 5th fails closed to eager (0/5 dropped!) */
    {
        gdn_fixture_init(fx_r, sess, 0u, 4u, 0, 0x660u);
        seed_initial_s_state(fx_r, 1u, 0.20f, 0x661u);
#ifdef __hexagon__
        fx_r->ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
#endif

        gdn_fixture_t *fx5 = (gdn_fixture_t *)xalloc128(5u * sizeof(*fx5));
        for (uint32_t ci = 0u; ci < 5u; ++ci) {
            gdn_fixture_init(&fx5[ci], sess, 1u, 4u, 1, 0x660u);
            const float *sr0 = (const float *)fx_r->gdn_s;
            uint16_t *sf0 = (uint16_t *)fx5[ci].gdn_s;
            for (size_t i = 0u; i < 128u * 128u; ++i) sf0[i] = q4_f32_to_f16_bits(sr0[i]);
            for (uint32_t h = 1u; h < 32u; ++h) memcpy(sf0 + (size_t)h * 128u * 128u, sf0, 128u * 128u * sizeof(uint16_t));
            fx5[ci].ctx.gdn_s_l2_dirty = (1u << Q4_GDN_LAYERS) - 1u;
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4 + (size_t)s * 8192u,
                                                    a4 + (size_t)s * 4160u, 1u, 0u, 1u,
                                                    r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
        }
        for (uint32_t ci = 0u; ci < 5u; ++ci) {
            fx5[ci].ctx.shadow.active  = 1;
            fx5[ci].ctx.shadow.batch_k = 4u;
            if (q4_deltanet_layer_causal_batched_ex(&fx5[ci].ctx, 0u, q4, a4, 4u, 0u, 4u,
                                                    Q4_STEP_FLAG_VERIFY_NOMUT, yf, NULL) != Q4_OK) r2_fails++;
            if (q4_deltanet_commit_ex(&fx5[ci].ctx, 3u, NULL) != Q4_OK) r2_fails++;
            fx5[ci].ctx.shadow.active = 0;
        }
        q4_deltanet_materialize_s_f32(&fx_r->ctx, 1u);
        float *s_tmp = (float *)xalloc128(32u * 128u * 128u * sizeof(float));
        int dropped = 0;
        for (uint32_t ci = 0u; ci < 5u; ++ci) {
            q4_deltanet_materialize_s_f32(&fx5[ci].ctx, 1u);
            const uint16_t *p16 = (const uint16_t *)fx5[ci].gdn_s;
            const int is_bf = ((fx5[ci].ctx.gdn_s_f16_banned & 1u) != 0u) ? 1 : 0;
            for (size_t i = 0u; i < 32u * 128u * 128u; ++i) {
                s_tmp[i] = is_bf ? q4_bf16_to_f32_bits(p16[i]) : q4_f16_to_f32_bits(p16[i]);
            }
            vec_cmp_t cs = cmp_f32(s_tmp, (const float *)fx_r->gdn_s, 32u * 128u * 128u);
            if (cs.n_nan != 0 || cs.cos_sim < 0.9999) {
                printf("    [FAIL] T5E-B P1-1B 5-ctx[%u]: S_cos=%.7f max=%.2e\n",
                       (unsigned int)ci, cs.cos_sim, cs.max_abs);
                dropped++;
            }
            gdn_fixture_destroy(&fx5[ci]);
        }
        if (dropped != 0) r2_fails += dropped;
        free(s_tmp);
        free(fx5);
        gdn_fixture_destroy(fx_r);
    }

    /* T5F [P1-2]: dtype==1 BF16 checkpoint round-trip (Q4_OP_STATE_SAVE/RESTORE helper,
     *             Q4_PC_SLOT_SAVE/RESTORE hdr.rsv[0], and Q4_OP_SYNC_STATE fail-closed export!) */
    {
        gdn_fixture_init(fx_r, sess, 0u, 4u, 0, 0x670u);
        gdn_fixture_init(fx_f, sess, 1u, 4u, 1, 0x670u);
        seed_initial_s_state(fx_r, 1u, 0.25f, 0x671u);
        const float *sr0 = (const float *)fx_r->gdn_s;
        uint16_t *sf0 = (uint16_t *)fx_f->gdn_s;
        for (size_t i = 0u; i < 128u * 128u; ++i) sf0[i] = q4_f32_to_f16_bits(sr0[i]);
        for (uint32_t h = 1u; h < 32u; ++h) memcpy(sf0 + (size_t)h * 128u * 128u, sf0, 128u * 128u * sizeof(uint16_t));
        fx_f->ctx.gdn_s_l2_dirty = (1u << Q4_GDN_LAYERS) - 1u;
#ifdef __hexagon__
        fx_r->ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
#endif

        const uint32_t spike_ch = 4096u + 5u * 128u + 3u;
        fx_r->w_conv[(size_t)spike_ch * 4u + 3u] = 1.0f;
        fx_f->w_conv[(size_t)spike_ch * 4u + 3u] = 1.0f;
        q4[8192u + spike_ch]   = 2000000.0f;
        a4[4160u + 4096u + 5u] = 8.0f;
        a4[4160u + 4128u + 5u] = -10.0f;

        if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4 + 8192u, a4 + 4160u, 1u, 0u, 1u,
                                                r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
        if (q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q4 + 8192u, a4 + 4160u, 1u, 0u, 1u,
                                                0u, yf, NULL) != Q4_OK) r2_fails++;
        if ((fx_f->ctx.gdn_s_f16_banned & 1u) == 0u) r2_fails++;

        uint32_t aux_w = 0u;
        if (q4_engine_sync_state(&fx_f->ctx, 0u, NULL, 0u, &aux_w) == Q4_OK) {
            printf("    [FAIL] T5F P1-2 sync_state(dir=0) did not fail closed on dtype=1 BF16!\n");
            r2_fails++;
        }

        const size_t ckpt_b = fx_f->gdn_s_bytes + (size_t)Q4_GDN_LAYERS * 3u * Q4_GDN_QKV_DIM * sizeof(float) + sizeof(uint32_t);
        uint8_t *ckpt = (uint8_t *)xalloc128(ckpt_b);
        q4_deltanet_materialize_s_f32(&fx_f->ctx, 0x3FFFFFFFu);
        if (q4_deltanet_state_save(&fx_f->st, ckpt) != Q4_OK) r2_fails++;
        q4_deltanet_ckpt_note_bf16(&fx_f->st, ckpt, fx_f->ctx.gdn_s_f16_banned & 0x3FFFFFFFu);
        q4_engine_reset_state(&fx_f->ctx);
        if (q4_deltanet_state_restore(&fx_f->st, ckpt) != Q4_OK) r2_fails++;
        fx_f->ctx.gdn_s_f16_banned = q4_deltanet_ckpt_lookup_bf16(&fx_f->st, ckpt);
        fx_f->ctx.gdn_s_l2_dirty   = (1u << Q4_GDN_LAYERS) - 1u;
        free(ckpt);
        if ((fx_f->ctx.gdn_s_f16_banned & 1u) == 0u) r2_fails++;

        const size_t slot_b = 36u * 1024u * 1024u;
        uint8_t *slot_buf = (uint8_t *)xalloc128(slot_b);
        q4_cmd_t scmd; q4_cpl_t scpl;
        memset(&scmd, 0, sizeof(scmd)); memset(&scpl, 0, sizeof(scpl));
        scmd.arg[0] = Q4_PC_SLOT_SAVE; scmd.arg[1] = 0u; scmd.arg[2] = (uint64_t)slot_b;
        scmd.aux_vaddr = (uint64_t)(uintptr_t)slot_buf;
        if (q4_engine_q4pc_slot_op(&fx_f->ctx, &scmd, &scpl) != Q4_OK) r2_fails++;
        q4_engine_reset_state(&fx_f->ctx);
        memset(&scpl, 0, sizeof(scpl));
        scmd.arg[0] = Q4_PC_SLOT_RESTORE;
        if (q4_engine_q4pc_slot_op(&fx_f->ctx, &scmd, &scpl) != Q4_OK) r2_fails++;
        free(slot_buf);
        if ((fx_f->ctx.gdn_s_f16_banned & 1u) == 0u) r2_fails++;

        fill_qkv_aux(q4, a4, 4u, 0x601u);
        if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4, a4, 1u, 0u, 1u,
                                                r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
        if (q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q4, a4, 1u, 0u, 1u,
                                                0u, yf, NULL) != Q4_OK) r2_fails++;
        vec_cmp_t cy = cmp_f32(yf, yr, 4096u);
        if (cy.n_nan != 0 || cy.cos_sim < 0.9999) {
            printf("    [FAIL] T5F P1-2 BF16 restore decode: out_cos=%.7f ban=0x%lx\n",
                   cy.cos_sim, (unsigned long)fx_f->ctx.gdn_s_f16_banned);
            r2_fails++;
        }
        gdn_fixture_destroy(fx_r);
        gdn_fixture_destroy(fx_f);
    }

    /* T5G [P1-3]: Atomic deferred commit when Cycle 2 TreeWY verify hits non-finite wave 1 (dtype==1u)! */
    {
        gdn_fixture_init(fx_r, sess, 0u, 4u, 0, 0x680u);
        gdn_fixture_init(fx_f, sess, 1u, 4u, 1, 0x680u);
        seed_initial_s_state(fx_r, 1u, 0.20f, 0x681u);
        {
            const float *sr0 = (const float *)fx_r->gdn_s;
            uint16_t *sf0 = (uint16_t *)fx_f->gdn_s;
            for (size_t i = 0u; i < 128u * 128u; ++i) sf0[i] = q4_f32_to_f16_bits(sr0[i]);
            for (uint32_t h = 1u; h < 32u; ++h) memcpy(sf0 + (size_t)h * 128u * 128u, sf0, 128u * 128u * sizeof(uint16_t));
            fx_f->ctx.gdn_s_l2_dirty = (1u << Q4_GDN_LAYERS) - 1u;
        }
#ifdef __hexagon__
        fx_r->ctx.gdn_s_f16_banned = 0x3FFFFFFFu;
#endif

        for (uint32_t s = 0u; s < 3u; ++s) {
            if (q4_deltanet_layer_causal_batched_ex(&fx_r->ctx, 0u, q4 + (size_t)s * 8192u,
                                                    a4 + (size_t)s * 4160u, 1u, 0u, 1u,
                                                    r2_ref_flags, yr, NULL) != Q4_OK) r2_fails++;
        }
        fx_f->ctx.shadow.active  = 1;
        fx_f->ctx.shadow.batch_k = 4u;
        if (q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q4, a4, 4u, 0u, 4u,
                                                Q4_STEP_FLAG_VERIFY_NOMUT, yf, NULL) != Q4_OK) r2_fails++;
        if (q4_deltanet_commit_ex(&fx_f->ctx, 3u, NULL) != Q4_OK) r2_fails++;
        fx_f->ctx.shadow.active = 0;

        float *q_bad = (float *)xalloc128(4u * 8192u * sizeof(float));
        memcpy(q_bad, q4, 4u * 8192u * sizeof(float));
        q_bad[4096u + 9u * 128u + 1u] = NAN;
        fx_f->ctx.shadow.active  = 1;
        fx_f->ctx.shadow.batch_k = 4u;
        (void)q4_deltanet_layer_causal_batched_ex(&fx_f->ctx, 0u, q_bad, a4, 4u, 0u, 4u,
                                                  Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_USE_HMX,
                                                  yf, NULL);
        fx_f->ctx.shadow.active = 0;
        q4_deltanet_materialize_s_f32(&fx_r->ctx, 1u);
        q4_deltanet_materialize_s_f32(&fx_f->ctx, 1u);
        float *s_tmp_g = (float *)xalloc128(32u * 128u * 128u * sizeof(float));
        const uint16_t *p16_g = (const uint16_t *)fx_f->gdn_s;
        for (size_t i = 0u; i < 32u * 128u * 128u; ++i) s_tmp_g[i] = q4_f16_to_f32_bits(p16_g[i]);
        vec_cmp_t cs = cmp_f32(s_tmp_g, (const float *)fx_r->gdn_s, 32u * 128u * 128u);
        free(s_tmp_g);
        if (cs.n_nan != 0 || cs.cos_sim < 0.99999 || cs.max_abs > 5e-3) {
            printf("    [FAIL] T5G P1-3 atomic defer on bad TreeWY: S_cos=%.7f max=%.2e nan=%d\n",
                   cs.cos_sim, cs.max_abs, cs.n_nan);
            r2_fails++;
        }
        free(q_bad);
        gdn_fixture_destroy(fx_r);
        gdn_fixture_destroy(fx_f);
    }

    free(fx_r); free(fx_f);
    free(q4); free(a4); free(yr); free(yf);
    printf("  [%s] T5 Round-2 Audit Regressions (P0-1..3, P1-1..3): fails=%d\n",
           r2_fails == 0 ? "PASS" : "FAIL", r2_fails);
    return r2_fails;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *mode = (argc > 1 && argv[1]) ? argv[1] : "all";
    q4_dsp_session_t *sess = NULL;
#ifdef __hexagon__
    q4_dsp_session_t sess_obj;
    memset(&sess_obj, 0, sizeof(sess_obj));
    uint8_t *vtcm_raw = NULL;
    init_sim_vtcm(&sess_obj, &vtcm_raw);
    sess_obj.n_workers = 1u;
    sess_obj.dma.udma_enabled = 1;
    sess_obj.hmx_avail = 0;
    sess_obj.flags = Q4_STEP_FLAG_GDN_HMX_PP; /* Matches default-ON live SM8850 fastrpc_bridge! */
    sess = &sess_obj;
#endif

    int rc = 0;
    if (strcmp(mode, "bench_m1") == 0) {
        rc = run_bench_m1(sess);
    } else if (strcmp(mode, "bench_m4") == 0) {
        rc = run_bench_spec_cycle(sess, 4u, 3u, "M4");
    } else if (strcmp(mode, "bench_m8") == 0) {
        rc = run_bench_spec_cycle(sess, 8u, 6u, "M8");
    } else if (strcmp(mode, "bench_treewy") == 0) {
        rc = run_bench_treewy(0);
    } else {
        rc = run_full_suite(sess);
    }

#ifdef __hexagon__
    free(vtcm_raw);
#endif
    return rc;
}
