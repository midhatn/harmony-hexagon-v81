/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * dsp/tests_sim/test_v421_gdn_b8_treewy_sim.c - Harmony v4.2.1 W3-GDN-B8
 *   Dual-Target (Hexagon v81/v79/v85 --timing & Host C11) Verification &
 *   Benchmark Suite for:
 *     - Tier 1A: Fast HVX TreeWY Phase 1+2+4 (0-BIT DIFF) + HVX finite check
 *     - Tier 1B: 8T Parallel HVX conv_hist Commit overlapped with Wave-0 uDMA
 *     - Tier 1C: Single-Dispatch B=1..15 Decode Sub-MK (4 -> 1 wakeups/layer)
 *     - Tier 2:  TreeWY Rank-L Commit + Zero-RAM Head-Major v_tilde Reuse
 *                (gated behind Q4_GDN_TREEWY_COMMIT_DEFAULT & bit-27 kill-switch
 *                 Q4_ACCEL_NO_TREEWY_COMMIT = 1u<<27)
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q4_dsp_internal.h"
#include "q4_treewy_gdn.h"

#ifndef Q4_ACCEL_NO_TREEWY_COMMIT
#define Q4_ACCEL_NO_TREEWY_COMMIT (1u << 27)
#endif

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
extern void *memalign(size_t alignment, size_t size);
static inline uint64_t read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}
#else
static inline uint64_t read_pcycles(void) {
    return 0ULL;
}
#endif

static int g_pass = 0;
static int g_fail = 0;

#define W3_CHECK(cond, msg)                                                   \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            printf("[W3 FAIL] line %d: %s\n", __LINE__, (msg));               \
        }                                                                     \
    } while (0)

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

static uint32_t g_rng = 0x4218B87Eu;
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

static uint64_t fnv1a_bytes(const void *ptr, size_t nbytes) {
    const uint8_t *p = (const uint8_t *)ptr;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct {
    double cos_sim;
    double max_abs;
    int    n_nan;
} cmp_res_t;

static cmp_res_t cmp_f32(const float *a, const float *b, size_t n) {
    cmp_res_t r = { 1.0, 0.0, 0 };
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
        na  += da * da;
        nb  += db * db;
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

/* =========================================================================
 * Hexagon Simulator Runtime Stubs
 * ========================================================================= */
#ifdef __hexagon__
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

static uint32_t g_pool_dispatches = 0u;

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
    for (uint32_t r = 0u; r < h; ++r) memcpy(dp + (size_t)r * ds, sp + (size_t)r * ss, w);
    return Q4_OK;
}
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    g_pool_dispatches++;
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
    const size_t slot_b = 2048u * 1024u;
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
    *raw_out = raw;
}
#endif

/* =========================================================================
 * GDN Layer Fixture (supports both pre_qkv AND full layer_forward!)
 * ========================================================================= */
typedef struct {
    q4_rm_header_t    hdr;
    q4_state_desc_t   st;
    q4_engine_ctx_t   ctx;
    q4_tensor_desc_t  td[4];
    uint32_t          n_gdn;
    uint32_t          gdn_layers[Q4_GDN_LAYERS];
    float            *gdn_s;
    size_t            gdn_s_bytes;
    float            *gdn_conv;
    float            *w_a;
    float            *w_dt;
    float            *w_conv;
    float            *w_norm;
} w3_fixture_t;

/* Static 128B-aligned BSS slab for 30-layer GDN S-state (60 MiB) so standalone
 * Hexagon simulator runs need ZERO special --defsym=HEAP_SIZE linker flags! */
static float g_w3_s_bss[(size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * 128u * 128u]
    __attribute__((aligned(128)));

static void w3_fixture_init(w3_fixture_t *fx, q4_dsp_session_t *sess,
                            uint32_t max_k, uint32_t seed, int single_layer_s) {
    memset(fx, 0, sizeof(*fx));
    fx->hdr.magic           = Q4_MAGIC_RM;
    fx->hdr.version         = 1u;
    fx->hdr.n_layers        = Q4_TRUNK_LAYERS;
    fx->hdr.hidden_size     = Q4_HIDDEN_SIZE;
    fx->hdr.vocab_size      = 512u;
    fx->hdr.rms_norm_eps    = 1e-6f;
    fx->hdr.gdn_heads_k     = Q4_GDN_HEADS_K;
    fx->hdr.gdn_heads_v     = Q4_GDN_HEADS_V;
    fx->hdr.gdn_head_dim    = Q4_GDN_HEAD_DIM;
    fx->hdr.gdn_conv_kernel = Q4_GDN_CONV_KERNEL;
    fx->hdr.qsa_layer_mask  = 0ULL;
    fx->hdr.flags           = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_SSM_A_NEGATED;

    const uint32_t s_layers = single_layer_s ? 2u : Q4_GDN_LAYERS;
    fx->gdn_s_bytes = (size_t)s_layers * Q4_GDN_HEADS_V * 128u * 128u * sizeof(float);
    fx->gdn_s       = g_w3_s_bss;
    /* Only zero active layers being tested (avoids 60 MiB simulator memset overhead!) */
    memset(fx->gdn_s, 0, (size_t)(single_layer_s ? 2u : 4u) * Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));
    fx->gdn_conv    = (float *)xalloc128((size_t)Q4_GDN_LAYERS * 3u * Q4_GDN_QKV_DIM * sizeof(float));
    fx->w_a         = (float *)xalloc128(32u * sizeof(float));
    fx->w_dt        = (float *)xalloc128(32u * sizeof(float));
    fx->w_conv      = (float *)xalloc128(4u * Q4_GDN_QKV_DIM * sizeof(float));
    fx->w_norm      = (float *)xalloc128(128u * sizeof(float));

    g_rng = seed;
    for (uint32_t i = 0u; i < 32u; ++i) {
        fx->w_a[i]  = -0.25f - 0.55f * ((float)(xs32() & 0xFFFFu) / 65536.0f);
        fx->w_dt[i] = -0.80f + 0.60f * rand_sym(1.0f);
    }
    for (uint32_t i = 0u; i < 4u * Q4_GDN_QKV_DIM; ++i) fx->w_conv[i] = rand_sym(0.18f);
    for (uint32_t i = 0u; i < 128u; ++i) fx->w_norm[i] = 0.85f + rand_sym(0.15f);

    fx->st.rm_header_vaddr = (uint64_t)(uintptr_t)&fx->hdr;
    fx->st.gdn_s_vaddr     = (uint64_t)(uintptr_t)fx->gdn_s;
    fx->st.gdn_conv_vaddr  = (uint64_t)(uintptr_t)fx->gdn_conv;
    fx->st.gdn_state_dtype = 0u;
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

    fx->ctx.shadow.gdn_qkv     = (float *)xalloc128((size_t)Q4_GDN_LAYERS * max_k * 8192u * sizeof(float));
    fx->ctx.shadow.gdn_kv_norm = (float *)xalloc128((size_t)Q4_GDN_LAYERS * max_k * 6144u * sizeof(float));
    fx->ctx.shadow.gdn_gb      = (float *)xalloc128((size_t)Q4_GDN_LAYERS * max_k * 64u   * sizeof(float));
    fx->ctx.shadow.max_k       = max_k;
}

static void w3_fixture_destroy(w3_fixture_t *fx) {
    q4_engine_destroy(&fx->ctx);
    free(fx->gdn_conv);
    free(fx->w_a);
    free(fx->w_dt);
    free(fx->w_conv);
    free(fx->w_norm);
}

static void seed_s_and_conv(w3_fixture_t *fx, uint32_t n_layers_seed, uint32_t seed) {
    g_rng = seed;
    const size_t head_el  = 128u * 128u;
    const size_t layer_el = (size_t)Q4_GDN_HEADS_V * head_el;
    for (uint32_t g = 0u; g < n_layers_seed && g < Q4_GDN_LAYERS; ++g) {
        float *p32 = fx->gdn_s + (size_t)g * layer_el;
        for (size_t i = 0u; i < head_el; ++i) p32[i] = rand_sym(0.25f);
        for (uint32_t h = 1u; h < Q4_GDN_HEADS_V; ++h) {
            for (size_t i = 0u; i < head_el; ++i) {
                p32[(size_t)h * head_el + i] = p32[i] * (0.85f + 0.01f * (float)h);
            }
        }
        float *ch = fx->gdn_conv + (size_t)g * 3u * 8192u;
        for (size_t i = 0u; i < 3u * 8192u; ++i) ch[i] = rand_sym(0.30f);
    }
    fx->ctx.gdn_s_f16_packed  = 0u;
    fx->ctx.gdn_s_f16_banned  = 0u;
    fx->ctx.gdn_s_dma_written = 0u;
    fx->ctx.gdn_s_l2_dirty    = (1u << Q4_GDN_LAYERS) - 1u;
}

static void fill_qkv_aux(float *qkv, float *aux, uint32_t n_toks, uint32_t seed) {
    g_rng = seed;
    for (uint32_t t = 0u; t < n_toks; ++t) {
        float *qt = qkv + (size_t)t * 8192u;
        float *at = aux + (size_t)t * 4160u;
        for (uint32_t d = 0u; d < 8192u; ++d) qt[d] = rand_sym(0.65f);
        for (uint32_t d = 0u; d < 4096u; ++d) at[d] = rand_sym(1.20f);
        for (uint32_t d = 0u; d < 32u;   ++d) at[4096u + d] = rand_sym(1.50f);
        for (uint32_t d = 0u; d < 32u;   ++d) at[4128u + d] = rand_sym(0.80f);
    }
}

/* =========================================================================
 * T1: Tier 1A TreeWY Verify Parity + Unaligned + Timing (--mv81)
 * ========================================================================= */
static void test_t1_treewy_verify_and_timing(void) {
    printf("=== T1: Tier 1A TreeWY Verify Parity + Unaligned + Timing ===\n");
    float *s0      = (float *)xalloc128(Q4_TREEWY_STATE_FLOATS * sizeof(float));
    float *s_ref   = (float *)xalloc128(Q4_TREEWY_STATE_FLOATS * sizeof(float));
    float *s_tw    = (float *)xalloc128(Q4_TREEWY_STATE_FLOATS * sizeof(float));
    float *q_buf   = (float *)xalloc128((Q4_TREEWY_MAX_K * 128u + 8u) * sizeof(float));
    float *k_buf   = (float *)xalloc128((Q4_TREEWY_MAX_K * 128u + 8u) * sizeof(float));
    float *v_buf   = (float *)xalloc128((Q4_TREEWY_MAX_K * 128u + 8u) * sizeof(float));
    float *o_tw    = (float *)xalloc128((Q4_TREEWY_MAX_K * 128u + 8u) * sizeof(float));
    float *o_ref   = (float *)xalloc128((Q4_TREEWY_MAX_K * 128u + 8u) * sizeof(float));
    float *vt_buf  = (float *)xalloc128((Q4_TREEWY_MAX_K * 128u + 8u) * sizeof(float));
    float *ref_wrk = (float *)xalloc128(Q4_TREEWY_MAX_K * Q4_TREEWY_STATE_FLOATS * sizeof(float));
    q4_treewy_scratch_t *scr = (q4_treewy_scratch_t *)xalloc128(sizeof(q4_treewy_scratch_t));
    float gexp[Q4_TREEWY_MAX_K], beta[Q4_TREEWY_MAX_K];

    g_rng = 0x11112222u;
    for (uint32_t i = 0u; i < Q4_TREEWY_STATE_FLOATS; ++i) s0[i] = rand_sym(0.25f);
    for (uint32_t t = 0u; t < Q4_TREEWY_MAX_K; ++t) {
        double qn = 0.0, kn = 0.0;
        for (uint32_t d = 0u; d < 128u; ++d) {
            float qv = rand_sym(1.0f), kv = rand_sym(1.0f);
            q_buf[t * 128u + d] = qv;
            k_buf[t * 128u + d] = kv;
            v_buf[t * 128u + d] = rand_sym(0.8f);
            qn += (double)qv * (double)qv;
            kn += (double)kv * (double)kv;
        }
        float iq = 1.0f / (float)sqrt(qn + 1e-12);
        float ik = 1.0f / (float)sqrt(kn + 1e-12);
        for (uint32_t d = 0u; d < 128u; ++d) {
            q_buf[t * 128u + d] *= iq;
            k_buf[t * 128u + d] *= ik;
        }
        gexp[t] = expf(-0.05f - 1.2f * ((float)(xs32() & 0xFFFFu) / 65536.0f));
        beta[t] = 0.10f + 0.85f * ((float)(xs32() & 0xFFFFu) / 65536.0f);
    }

    /* Verify across K=2, 4, 8 (linear), K=8 (Astra-Tree), K=16 (MFD 1+3x5), AND unaligned! */
    const uint8_t astra8_p[8] = { Q4_TREEWY_NO_PARENT, 0, 1, 2, 3, 4, 0, 1 };
    q4_treewy_topo_t topos[5];
    W3_CHECK(q4_treewy_build_linear_topo(2u, &topos[0]) == Q4_TREEWY_OK, "topo lin2");
    W3_CHECK(q4_treewy_build_linear_topo(4u, &topos[1]) == Q4_TREEWY_OK, "topo lin4");
    W3_CHECK(q4_treewy_build_linear_topo(8u, &topos[2]) == Q4_TREEWY_OK, "topo lin8");
    W3_CHECK(q4_treewy_build_topo(astra8_p, 8u, &topos[3]) == Q4_TREEWY_OK, "topo astra8");
    W3_CHECK(q4_treewy_build_mfd_topo(3u, 5u, &topos[4]) == Q4_TREEWY_OK, "topo mfd16");

    const char *names[5] = { "lin2", "lin4", "lin8", "astra8", "mfd16" };
    for (int ti = 0; ti < 5; ++ti) {
        const q4_treewy_topo_t *tp = &topos[ti];
        uint8_t path[Q4_TREEWY_MAX_K];
        uint32_t plen = 0u;
        W3_CHECK(q4_treewy_extract_path(tp, (uint8_t)(tp->k - 1u), path, &plen) == Q4_TREEWY_OK, "extract path");

        /* Aligned verify + commit */
        memcpy(s_tw,  s0, Q4_TREEWY_STATE_BYTES);
        memcpy(s_ref, s0, Q4_TREEWY_STATE_BYTES);
        q4_treewy_stats_t st;
        int rc = q4_treewy_verify_head_f32(s0, tp,
                                           q_buf, 128u, k_buf, 128u, v_buf, 128u,
                                           gexp, 1u, beta, 1u, 0.0f,
                                           o_tw, 128u, vt_buf, scr, &st);
        W3_CHECK(rc == Q4_TREEWY_OK, "verify aligned ok");
        rc = q4_treewy_commit_path_f32(s_tw, tp, path, plen,
                                       k_buf, 128u, gexp, 1u, vt_buf, &st);
        W3_CHECK(rc == Q4_TREEWY_OK, "commit aligned ok");
        rc = q4_treewy_ref_seq_verify_and_commit_f32(s_ref, tp,
                                                     q_buf, 128u, k_buf, 128u, v_buf, 128u,
                                                     gexp, 1u, beta, 1u, 0.0f,
                                                     path, plen, o_ref, 128u, ref_wrk);
        W3_CHECK(rc == Q4_TREEWY_OK, "ref seq ok");

        cmp_res_t co = cmp_f32(o_tw, o_ref, (size_t)tp->k * 128u);
        cmp_res_t cs = cmp_f32(s_tw, s_ref, Q4_TREEWY_STATE_FLOATS);
        W3_CHECK(co.n_nan == 0 && co.cos_sim >= 0.999999 && co.max_abs < 2e-5, "verify o parity");
        W3_CHECK(cs.n_nan == 0 && cs.cos_sim >= 0.9999999 && cs.max_abs < 2e-5, "commit s parity");

        /* Unaligned pointer (+1 float = 4 B shift!) MUST produce 0-BIT DIFF vs aligned! */
        float *qu = q_buf + 1u;
        float *ku = k_buf + 1u;
        float *vu = v_buf + 1u;
        float *ou = o_tw  + 1u;
        float *vtu = vt_buf + 1u;
        float *q_save = (float *)xalloc128((size_t)tp->k * 128u * sizeof(float));
        float *k_save = (float *)xalloc128((size_t)tp->k * 128u * sizeof(float));
        float *v_save = (float *)xalloc128((size_t)tp->k * 128u * sizeof(float));
        float *o_aligned_copy = (float *)xalloc128((size_t)tp->k * 128u * sizeof(float));
        float *vt_aligned_copy = (float *)xalloc128((size_t)tp->k * 128u * sizeof(float));
        memcpy(q_save, q_buf, (size_t)tp->k * 128u * sizeof(float));
        memcpy(k_save, k_buf, (size_t)tp->k * 128u * sizeof(float));
        memcpy(v_save, v_buf, (size_t)tp->k * 128u * sizeof(float));
        memcpy(o_aligned_copy, o_tw, (size_t)tp->k * 128u * sizeof(float));
        memcpy(vt_aligned_copy, vt_buf, (size_t)tp->k * 128u * sizeof(float));

        memmove(qu, q_save, (size_t)tp->k * 128u * sizeof(float));
        memmove(ku, k_save, (size_t)tp->k * 128u * sizeof(float));
        memmove(vu, v_save, (size_t)tp->k * 128u * sizeof(float));
        rc = q4_treewy_verify_head_f32(s0, tp, qu, 128u, ku, 128u, vu, 128u,
                                       gexp, 1u, beta, 1u, 0.0f, ou, 128u, vtu, scr, NULL);
        W3_CHECK(rc == Q4_TREEWY_OK, "verify unaligned ok");
        W3_CHECK(memcmp(ou,  o_aligned_copy,  (size_t)tp->k * 128u * sizeof(float)) == 0,
                 "unaligned o 0-BIT DIFF vs aligned");
        W3_CHECK(memcmp(vtu, vt_aligned_copy, (size_t)tp->k * 128u * sizeof(float)) == 0,
                 "unaligned vt 0-BIT DIFF vs aligned");

        /* Restore aligned q/k/v buffers */
        memcpy(q_buf, q_save, (size_t)tp->k * 128u * sizeof(float));
        memcpy(k_buf, k_save, (size_t)tp->k * 128u * sizeof(float));
        memcpy(v_buf, v_save, (size_t)tp->k * 128u * sizeof(float));
        free(q_save); free(k_save); free(v_save); free(o_aligned_copy); free(vt_aligned_copy);

        /* Warm + Timed 1-head verify (with and without vt_out) + commit on --mv81 */
        uint64_t h_o = fnv1a_bytes(o_tw, (size_t)tp->k * 128u * sizeof(float));
        uint64_t h_s = fnv1a_bytes(s_tw, Q4_TREEWY_STATE_BYTES);
        uint64_t t0 = read_pcycles();
        (void)q4_treewy_verify_head_f32(s0, tp, q_buf, 128u, k_buf, 128u, v_buf, 128u,
                                        gexp, 1u, beta, 1u, 0.0f, o_tw, 128u, NULL, scr, NULL);
        uint64_t t1 = read_pcycles();
        (void)q4_treewy_verify_head_f32(s0, tp, q_buf, 128u, k_buf, 128u, v_buf, 128u,
                                        gexp, 1u, beta, 1u, 0.0f, o_tw, 128u, vt_buf, scr, NULL);
        uint64_t t2 = read_pcycles();
        memcpy(s_tw, s0, Q4_TREEWY_STATE_BYTES);
        uint64_t tc0 = read_pcycles();
        (void)q4_treewy_commit_path_f32(s_tw, tp, path, plen,
                                        k_buf, 128u, gexp, 1u, vt_buf, NULL);
        uint64_t tc1 = read_pcycles();
        printf("  T1 %-6s K=%2u L=%2u: o_cos=%.9f maxd=%.2e s_cos=%.9f no_vt=%llu with_vt=%llu cmt_tw=%llu h_o=%016llx h_s=%016llx\n",
               names[ti], (unsigned)tp->k, (unsigned)plen, co.cos_sim, co.max_abs, cs.cos_sim,
               (unsigned long long)(t1 - t0), (unsigned long long)(t2 - t1),
               (unsigned long long)(tc1 - tc0),
               (unsigned long long)h_o, (unsigned long long)h_s);
    }

    free(s0); free(s_ref); free(s_tw);
    free(q_buf); free(k_buf); free(v_buf);
    free(o_tw); free(o_ref); free(vt_buf); free(ref_wrk); free(scr);
}

/* =========================================================================
 * T2 & T3: End-to-End B=8 Linear + Astra-Tree Verify+Commit (Tier 1 vs Tier 2)
 *          + Timing + Kill-Switch (bit 27) + Safety Guards!
 * ========================================================================= */
static void test_t2_t3_end_to_end_b8(q4_dsp_session_t *sess) {
    printf("=== T2/T3: End-to-End B=8 Linear & Astra-Tree (Tier 1 vs Tier 2 + Kill-Switch) ===\n");
    const uint32_t K = 8u;
    float *qkv = (float *)xalloc128((size_t)K * 8192u * sizeof(float));
    float *aux = (float *)xalloc128((size_t)K * 4160u * sizeof(float));
    float *o_t1 = (float *)xalloc128((size_t)K * 4096u * sizeof(float));
    float *o_t2 = (float *)xalloc128((size_t)K * 4096u * sizeof(float));
    fill_qkv_aux(qkv, aux, K, 0x33334444u);

    const uint32_t keep_cases[4] = { 1u, 3u, 6u, 8u };
    /* Allocate ONE 30-layer fixture at a time to stay comfortably inside Hexagon sim heap! */
    w3_fixture_t *fx = (w3_fixture_t *)xalloc128(sizeof(w3_fixture_t));
    float *s1_snap   = (float *)xalloc128(2u * Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));
    float *c1_snap   = (float *)xalloc128(2u * 3u * 8192u * sizeof(float));
    for (int ci = 0; ci < 4; ++ci) {
        const uint32_t n_keep = keep_cases[ci];
        const uint32_t n_v_layers = 2u;
        const uint32_t vflags = Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_USE_HMX;
        uint64_t vt1_0, vt1_1, ct1_0, ct1_1, vt2_0, vt2_1, ct2_0, ct2_1;

        /* Pass 1 (fx1): Legacy commit via bit-27 kill-switch Q4_ACCEL_NO_TREEWY_COMMIT! */
        w3_fixture_init(fx, sess, K, 0x55556666u + (uint32_t)ci, 0);
        seed_s_and_conv(fx, n_v_layers, 0x77778888u + (uint32_t)ci);
        fx->ctx.moe_accel_mask = Q4_ACCEL_NO_TREEWY_COMMIT;
        fx->ctx.shadow.active  = 1;
        fx->ctx.shadow.batch_k = K;
        vt1_0 = read_pcycles();
        for (uint32_t gi = 0u; gi < n_v_layers; ++gi) {
            int rc = q4_deltanet_layer_causal_batched_ex(
                &fx->ctx, fx->gdn_layers[gi], qkv, aux, K, 0u, K, vflags, o_t1, NULL);
            W3_CHECK(rc == Q4_OK, "fx1 verify ok");
        }
        vt1_1 = read_pcycles();
        ct1_0 = read_pcycles();
        W3_CHECK(q4_deltanet_commit_ex(&fx->ctx, n_keep, NULL) == Q4_OK, "fx1 commit ok");
        ct1_1 = read_pcycles();
        fx->ctx.shadow.active = 0;
        memcpy(s1_snap, fx->gdn_s,    2u * Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));
        memcpy(c1_snap, fx->gdn_conv, 2u * 3u * 8192u * sizeof(float));
        uint64_t conv_h1 = fnv1a_bytes(fx->gdn_conv, (size_t)n_v_layers * 3u * 8192u * sizeof(float));
        w3_fixture_destroy(fx);

        /* Pass 2 (fx2): Tier 2 TreeWY commit + zero-RAM head-major v_tilde reuse! */
        w3_fixture_init(fx, sess, K, 0x55556666u + (uint32_t)ci, 0);
        seed_s_and_conv(fx, n_v_layers, 0x77778888u + (uint32_t)ci);
        fx->ctx.moe_accel_mask = 0u;
        fx->ctx.shadow.active  = 1;
        fx->ctx.shadow.batch_k = K;
        vt2_0 = read_pcycles();
        for (uint32_t gi = 0u; gi < n_v_layers; ++gi) {
            int rc = q4_deltanet_layer_causal_batched_ex(
                &fx->ctx, fx->gdn_layers[gi], qkv, aux, K, 0u, K, vflags, o_t2, NULL);
            W3_CHECK(rc == Q4_OK, "fx2 verify ok");
        }
        vt2_1 = read_pcycles();
        W3_CHECK(memcmp(o_t1, o_t2, (size_t)K * 4096u * sizeof(float)) == 0,
                 "Tier2 verify output 0-BIT DIFF vs Tier1");
        ct2_0 = read_pcycles();
        W3_CHECK(q4_deltanet_commit_ex(&fx->ctx, n_keep, NULL) == Q4_OK, "fx2 commit ok");
        ct2_1 = read_pcycles();
        fx->ctx.shadow.active = 0;

        uint64_t conv_h2 = fnv1a_bytes(fx->gdn_conv, (size_t)n_v_layers * 3u * 8192u * sizeof(float));
        W3_CHECK(conv_h1 == conv_h2 && memcmp(c1_snap, fx->gdn_conv, 2u * 3u * 8192u * sizeof(float)) == 0,
                 "conv_hist 0-BIT DIFF Tier2 vs Tier1");
        cmp_res_t cs = cmp_f32(s1_snap, fx->gdn_s, 2u * Q4_GDN_HEADS_V * 128u * 128u);
        W3_CHECK(cs.n_nan == 0 && cs.cos_sim >= 0.9999999 && cs.max_abs < 5e-6,
                 "Tier2 commit S-state cos >= 0.9999999");

        const double spd = (ct2_1 > ct2_0) ? ((double)(ct1_1 - ct1_0) / (double)(ct2_1 - ct2_0)) : 0.0;
        printf("  T2/T3 lin8 n_keep=%u (%uL): S_cos=%.9f maxd=%.2e verify_t1=%llu verify_t2=%llu commit_t1=%llu commit_t2=%llu (%.2fx)\n",
               (unsigned)n_keep, (unsigned)n_v_layers, cs.cos_sim, cs.max_abs,
               (unsigned long long)(vt1_1 - vt1_0), (unsigned long long)(vt2_1 - vt2_0),
               (unsigned long long)(ct1_1 - ct1_0), (unsigned long long)(ct2_1 - ct2_0), spd);

        w3_fixture_destroy(fx);
    }

    /* Astra-Tree B=8 with forked win_path = {0, 1, 7} (depth 3 on fork branch!) */
    {
        const uint8_t astra_p[8] = { Q4_TREEWY_NO_PARENT, 0, 1, 2, 3, 4, 0, 1 };
        const uint8_t wpath[3]   = { 0u, 1u, 7u };
        q4_tree_verify_t tv;
        memset(&tv, 0, sizeof(tv));
        tv.active = 1u;
        tv.k      = (uint8_t)K;
        memcpy(tv.parent, astra_p, K);
        for (uint32_t t = 0u; t < K; ++t) {
            tv.depth[t] = (t == 0u) ? 0u : (uint8_t)(tv.depth[astra_p[t]] + 1u);
            if (t > 0u) tv.out_deg[astra_p[t]]++;
            int cur = (int)t;
            int hist_lag = 1;
            for (uint32_t d = 0u; d < 9u; ++d) {
                if (cur > 0 && astra_p[cur] != Q4_TREEWY_NO_PARENT) {
                    cur = (int)astra_p[cur];
                    tv.anc[t][d] = (int8_t)cur;
                } else {
                    tv.anc[t][d] = (int8_t)(-hist_lag);
                    hist_lag++;
                }
            }
        }

        w3_fixture_init(fx, sess, K, 0x9999AAAAu, 0);
        seed_s_and_conv(fx, 2u, 0xBBBBCCCCu);
        fx->ctx.tree = tv;
        fx->ctx.moe_accel_mask = Q4_ACCEL_NO_TREEWY_COMMIT;
        fx->ctx.shadow.active = 1; fx->ctx.shadow.batch_k = K;
        for (uint32_t gi = 0u; gi < 2u; ++gi) {
            W3_CHECK(q4_deltanet_layer_causal_batched_ex(
                         &fx->ctx, fx->gdn_layers[gi], qkv, aux, K, 0u, K,
                         Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_USE_HMX, o_t1, NULL) == Q4_OK,
                     "astra fx1 verify ok");
        }
        W3_CHECK(q4_deltanet_commit_ex(&fx->ctx, 3u, wpath) == Q4_OK, "astra fx1 commit");
        memcpy(s1_snap, fx->gdn_s,    2u * Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));
        memcpy(c1_snap, fx->gdn_conv, 2u * 3u * 8192u * sizeof(float));
        w3_fixture_destroy(fx);

        w3_fixture_init(fx, sess, K, 0x9999AAAAu, 0);
        seed_s_and_conv(fx, 2u, 0xBBBBCCCCu);
        fx->ctx.tree = tv;
        fx->ctx.moe_accel_mask = 0u;
        fx->ctx.shadow.active = 1; fx->ctx.shadow.batch_k = K;
        for (uint32_t gi = 0u; gi < 2u; ++gi) {
            W3_CHECK(q4_deltanet_layer_causal_batched_ex(
                         &fx->ctx, fx->gdn_layers[gi], qkv, aux, K, 0u, K,
                         Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_USE_HMX, o_t2, NULL) == Q4_OK,
                     "astra fx2 verify ok");
        }
        W3_CHECK(memcmp(o_t1, o_t2, (size_t)K * 4096u * sizeof(float)) == 0,
                 "astra verify o 0-BIT DIFF");
        W3_CHECK(q4_deltanet_commit_ex(&fx->ctx, 3u, wpath) == Q4_OK, "astra fx2 commit");
        W3_CHECK(memcmp(c1_snap, fx->gdn_conv, 2u * 3u * 8192u * sizeof(float)) == 0,
                 "astra conv_hist 0-BIT DIFF");
        cmp_res_t cs = cmp_f32(s1_snap, fx->gdn_s, 2u * Q4_GDN_HEADS_V * 128u * 128u);
        W3_CHECK(cs.n_nan == 0 && cs.cos_sim >= 0.9999999 && cs.max_abs < 5e-6,
                 "astra Tier2 commit S_cos >= 0.9999999");
        printf("  T3 Astra-Tree B=8 wpath={0,1,7}: S_cos=%.9f maxd=%.2e\n", cs.cos_sim, cs.max_abs);
        w3_fixture_destroy(fx);
    }

    free(fx); free(s1_snap); free(c1_snap);
    free(qkv); free(aux); free(o_t1); free(o_t2);
}

/* =========================================================================
 * T4: Adversarial Safety Guards (1 fixture live at a time for sim heap!)
 * ========================================================================= */
static void test_t4_safety_and_lifecycle(q4_dsp_session_t *sess) {
    printf("=== T4: Safety, NaN Fail-Closed, Loop-Bound & Lifecycle Guards ===\n");
    const uint32_t K = 4u;
    float *qkv  = (float *)xalloc128((size_t)K * 8192u * sizeof(float));
    float *aux  = (float *)xalloc128((size_t)K * 4160u * sizeof(float));
    float *out1 = (float *)xalloc128((size_t)K * 4096u * sizeof(float));
    float *out2 = (float *)xalloc128((size_t)K * 4096u * sizeof(float));
    float *s0_snap = (float *)xalloc128(Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));
    w3_fixture_t *fx = (w3_fixture_t *)xalloc128(sizeof(w3_fixture_t));
    fill_qkv_aux(qkv, aux, K, 0xDDDD1111u);

    /* T4A: NaN in head 9 of qkv -> HVX finite check triggers fail-closed fallback,
     * restores legacy [max_k, 6144] k+v, and matches kill-switch baseline 0-BIT DIFF! */
    {
        float *q_nan = (float *)xalloc128((size_t)K * 8192u * sizeof(float));
        memcpy(q_nan, qkv, (size_t)K * 8192u * sizeof(float));
        q_nan[4096u + 9u * 128u + 3u] = NAN;

        w3_fixture_init(fx, sess, K, 0xEEEE2222u, 0);
        seed_s_and_conv(fx, 1u, 0xFFFF3333u);
        fx->ctx.moe_accel_mask = Q4_ACCEL_NO_TREEWY_COMMIT;
        fx->ctx.shadow.active = 1; fx->ctx.shadow.batch_k = K;
        W3_CHECK(q4_deltanet_layer_causal_batched_ex(
                     &fx->ctx, 0u, q_nan, aux, K, 0u, K,
                     Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_USE_HMX, out1, NULL) == Q4_OK,
                 "T4A fx1 verify ok");
        uint64_t kv_h1 = fnv1a_bytes(fx->ctx.shadow.gdn_kv_norm, (size_t)K * 6144u * sizeof(float));
        W3_CHECK(q4_deltanet_commit_ex(&fx->ctx, 3u, NULL) == Q4_OK, "T4A fx1 commit");
        memcpy(s0_snap, fx->gdn_s, 128u * 128u * sizeof(float));
        w3_fixture_destroy(fx);

        w3_fixture_init(fx, sess, K, 0xEEEE2222u, 0);
        seed_s_and_conv(fx, 1u, 0xFFFF3333u);
        fx->ctx.moe_accel_mask = 0u;
        fx->ctx.shadow.active = 1; fx->ctx.shadow.batch_k = K;
        W3_CHECK(q4_deltanet_layer_causal_batched_ex(
                     &fx->ctx, 0u, q_nan, aux, K, 0u, K,
                     Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_USE_HMX, out2, NULL) == Q4_OK,
                 "T4A fx2 verify ok");
        uint64_t kv_h2 = fnv1a_bytes(fx->ctx.shadow.gdn_kv_norm, (size_t)K * 6144u * sizeof(float));
        W3_CHECK(kv_h1 == kv_h2, "T4A NaN fallback restores exact legacy shadow gdn_kv_norm");
        W3_CHECK(q4_deltanet_commit_ex(&fx->ctx, 3u, NULL) == Q4_OK, "T4A fx2 commit");
        W3_CHECK(memcmp(s0_snap, fx->gdn_s, 128u * 128u * sizeof(float)) == 0,
                 "T4A NaN fallback head 0 0-BIT DIFF after commit");
        w3_fixture_destroy(fx);
        free(q_nan);
    }

    /* T4B: loop_rt.bound == 1 keeps raw v in gdn_kv_norm (exact hash vs kill-switch!) */
    {
        w3_fixture_init(fx, sess, K, 0xABCD0001u, 0);
        seed_s_and_conv(fx, 1u, 0xABCD0002u);
        fx->ctx.moe_accel_mask = Q4_ACCEL_NO_TREEWY_COMMIT;
        fx->ctx.shadow.active = 1; fx->ctx.shadow.batch_k = K;
        W3_CHECK(q4_deltanet_layer_causal_batched_ex(
                     &fx->ctx, 0u, qkv, aux, K, 0u, K,
                     Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_USE_HMX, out1, NULL) == Q4_OK,
                 "T4B fx1 ok");
        uint64_t kv_h1 = fnv1a_bytes(fx->ctx.shadow.gdn_kv_norm, (size_t)K * 6144u * sizeof(float));
        w3_fixture_destroy(fx);

        w3_fixture_init(fx, sess, K, 0xABCD0001u, 0);
        seed_s_and_conv(fx, 1u, 0xABCD0002u);
        fx->ctx.moe_accel_mask = 0u;
        fx->ctx.loop_rt.bound  = 1;
        fx->ctx.shadow.active = 1; fx->ctx.shadow.batch_k = K;
        W3_CHECK(q4_deltanet_layer_causal_batched_ex(
                     &fx->ctx, 0u, qkv, aux, K, 0u, K,
                     Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_USE_HMX, out2, NULL) == Q4_OK,
                 "T4B fx2 ok");
        uint64_t kv_h2 = fnv1a_bytes(fx->ctx.shadow.gdn_kv_norm, (size_t)K * 6144u * sizeof(float));
        W3_CHECK(kv_h1 == kv_h2, "T4B loop_rt.bound preserves raw v in shadow gdn_kv_norm");
        w3_fixture_destroy(fx);
    }

    /* T4D + T4E: invalid win_path fails closed; mid-cycle flag flip stays consistent! */
    {
        w3_fixture_init(fx, sess, K, 0xABCD0011u, 0);
        seed_s_and_conv(fx, 1u, 0xABCD0012u);
        fx->ctx.moe_accel_mask = Q4_ACCEL_NO_TREEWY_COMMIT;
        fx->ctx.shadow.active  = 1; fx->ctx.shadow.batch_k = K;
        W3_CHECK(q4_deltanet_layer_causal_batched_ex(
                     &fx->ctx, 0u, qkv, aux, K, 0u, K,
                     Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_USE_HMX, out1, NULL) == Q4_OK,
                 "T4E fx1 verify");
        W3_CHECK(q4_deltanet_commit_ex(&fx->ctx, 3u, NULL) == Q4_OK, "T4E fx1 commit");
        memcpy(s0_snap, fx->gdn_s, Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));
        w3_fixture_destroy(fx);

        /* T4D: Invalid win_path {0, 2} fails closed with Q4_ERR_INVALID_ARG! */
        w3_fixture_init(fx, sess, K, 0xABCD0011u, 0);
        seed_s_and_conv(fx, 1u, 0xABCD0012u);
        fx->ctx.moe_accel_mask = 0u;
        fx->ctx.shadow.active  = 1; fx->ctx.shadow.batch_k = K;
        W3_CHECK(q4_deltanet_layer_causal_batched_ex(
                     &fx->ctx, 0u, qkv, aux, K, 0u, K,
                     Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_USE_HMX, out2, NULL) == Q4_OK,
                 "T4D verify ok");
        const uint8_t bad_path[2] = { 0u, 2u };
        int bad_rc = q4_deltanet_commit_ex(&fx->ctx, 2u, bad_path);
#if defined(Q4_GDN_TREEWY_COMMIT_DEFAULT) && (Q4_GDN_TREEWY_COMMIT_DEFAULT != 0)
        W3_CHECK(bad_rc == Q4_ERR_INVALID_ARG, "T4D invalid win_path fails closed");
#else
        (void)bad_rc;
#endif
        /* T4E: Flip moe_accel_mask |= Q4_ACCEL_NO_TREEWY_COMMIT AFTER verify -> commit still succeeds! */
        seed_s_and_conv(fx, 1u, 0xABCD0012u);
        fx->ctx.moe_accel_mask = 0u;
        W3_CHECK(q4_deltanet_layer_causal_batched_ex(
                     &fx->ctx, 0u, qkv, aux, K, 0u, K,
                     Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_USE_HMX, out2, NULL) == Q4_OK,
                 "T4E fx2 verify");
        fx->ctx.moe_accel_mask = Q4_ACCEL_NO_TREEWY_COMMIT; /* mid-cycle flip! */
        W3_CHECK(q4_deltanet_commit_ex(&fx->ctx, 3u, NULL) == Q4_OK, "T4E fx2 commit");
        cmp_res_t cs = cmp_f32(s0_snap, fx->gdn_s, Q4_GDN_HEADS_V * 128u * 128u);
        W3_CHECK(cs.n_nan == 0 && cs.cos_sim >= 0.9999999,
                 "T4E mid-cycle flag flip stays consistent");
        w3_fixture_destroy(fx);
    }

    free(fx); free(s0_snap);
    free(qkv); free(aux); free(out1); free(out2);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const int bench_t1_only = (argc > 1 && argv[1] && strcmp(argv[1], "bench_t1") == 0) ? 1 : 0;
    q4_dsp_session_t *sess = NULL;
#ifdef __hexagon__
    q4_dsp_session_t sess_obj;
    memset(&sess_obj, 0, sizeof(sess_obj));
    uint8_t *vtcm_raw = NULL;
    init_sim_vtcm(&sess_obj, &vtcm_raw);
    sess_obj.n_workers        = 1u;
    sess_obj.dma.udma_enabled = 1;
    sess_obj.hmx_avail        = 0;
    sess_obj.flags            = 0u;
    sess = &sess_obj;
#endif

    test_t1_treewy_verify_and_timing();
    if (!bench_t1_only) {
        test_t2_t3_end_to_end_b8(sess);
        test_t4_safety_and_lifecycle(sess);
    }

#ifdef __hexagon__
    free(vtcm_raw);
#endif
    printf("=== W3-GDN-B8 SUMMARY: PASS=%d FAIL=%d ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
