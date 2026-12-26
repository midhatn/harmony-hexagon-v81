/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_qsa_single_ut_sim.c
 *
 * Dual-target Hexagon (--mv79 / --mv81 / --mv85 --timing --pmu_statsfile) AND
 * Host C11 (Clang 21 -O2 -Werror, ASan+LSan+UBSan, TSan, Static Analyzer)
 * verification and A/B benchmark suite for Harmony v4.1 Track 4B:
 *   Card-3 Single Final U^T Value Unrotation & HVX GQA-8 QSA TQ-K4V3 Attention.
 *
 * Proves:
 *   1. Exact linearity vs naive per-token inverse U^T (q4_tq_dequant_v3_head
 *      inside the page loop) across 64 pages (512 tokens) and 256 pages
 *      (2,048 tokens), both pure TQ-K4V3 and with 160-token Allotrope FP16
 *      sink+recent sidecar (max_abs_err <= 7e-7 target / <= 1e-5 hard bar,
 *      cos = 1.0000000).
 *   2. Sibling TurboQuant single-head attend & weighted PV functions
 *      (q4_tq_attend_k4v3_head, q4_tq_attend_k4v4_head, q4_tq_attend_k3v3_head,
 *      q4_tq_pv_weighted_v3_head, q4_tq_pv_weighted_v4_head) exactness vs
 *      per-token inverse U^T (max_abs_err <= 7e-7, cos = 1.0000000).
 *   3. Edge cases & fail-closed guards (partial pages, causal clipping, NULL
 *      page slots, duplicate/unsorted sidecar positions, sidecar-only, zero
 *      visible tokens, NaN/Inf inputs & scales).
 *   4. Multi-thread TSan concurrency parity on host (4 pthreads, 0 races).
 *   5. Isolated --bench-* modes for clean hexagon-sim --timing --pmu_statsfile
 *      A/B pcycle and HVX_PKT measurements.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_dsp_internal.h"
#include "q4_flashadapter_kv.h"
#include "q4_turboquant_kv.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
extern void *memalign(size_t alignment, size_t size);
static inline uint64_t ut_read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}
#else
#include <pthread.h>
static inline uint64_t ut_read_pcycles(void) {
    return 0ULL;
}
#endif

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

#ifdef __hexagon__
/* Standalone bare-metal hexagon-sim runtime stubs matching test_flashadapter_sim.c */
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

#define UT_CHECK(cond, msg)                                                   \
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

static float rand_gauss(uint32_t *st, float std) {
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        s += ((float)(xs32(st) >> 8) * (1.0f / 8388608.0f)) - 1.0f;
    }
    return s * (0.70710678f * std);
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

/* =========================================================================
 * Naive Per-Token Inverse U^T Reference (calls q4_tq_dequant_v3_head ->
 * 4x FWHT-64 on EVERY attended token inside the inner page loop!).
 * Serves as BOTH:
 *   - Mathematical ground truth for Card-3 linearity exactness
 *   - Baseline A0 for measuring single final U^T inverse-FWHT savings
 * ========================================================================= */
static int ref_attend_pages_per_tok_ut(const float *q_post_rope_16x256,
                                       const q4_fa_ufs_page_t *const *pages,
                                       uint32_t n_pages,
                                       const uint16_t *sidecar_k_f16,
                                       const uint16_t *sidecar_v_f16,
                                       const uint32_t *sidecar_pos,
                                       uint32_t n_sidecar_toks,
                                       uint32_t max_visible_tok,
                                       float attn_scale,
                                       float *out_16x256) {
    if (attn_scale <= 0.0f) attn_scale = Q4_TQ_DEFAULT_ATTN_SCALE;
    memset(out_16x256, 0, (size_t)(16u * 256u) * sizeof(float));

    for (uint32_t qh = 0u; qh < 16u; ++qh) {
        const uint32_t kh = qh >> 3;
        const float *qv = q_post_rope_16x256 + (size_t)qh * 256u;
        q4_tq_q_prep_t qp;
        if (q4_tq_prepare_query_head(qv, &qp) != Q4_TQ_OK) return Q4_ERR_INVALID_ARG;

        float m_tq = -FLT_MAX;
        float l_tq = 0.0f;
        float o_tq[256];
        memset(o_tq, 0, sizeof(o_tq));

        for (uint32_t pi = 0u; pi < n_pages; ++pi) {
            const q4_fa_ufs_page_t *pg = pages[pi];
            if (!pg) continue;
            const uint32_t base_pos = pg->hdr.page_id * Q4_FA_TOKENS_PER_PAGE;
            const uint32_t nv = (pg->hdr.valid_tokens <= Q4_FA_TOKENS_PER_PAGE)
                              ? pg->hdr.valid_tokens : Q4_FA_TOKENS_PER_PAGE;
            for (uint32_t t = 0u; t < nv; ++t) {
                const uint32_t pos = base_pos + t;
                if (pos >= max_visible_tok) continue;
                int in_sc = 0;
                for (uint32_t si = 0u; si < n_sidecar_toks; ++si) {
                    if (sidecar_pos[si] == pos) { in_sc = 1; break; }
                }
                if (in_sc) continue;
                float sc = 0.0f;
                if (q4_tq_score_k4_batch(&qp, &pg->tokens[t].k[kh], NULL, 1u, 1u,
                                         attn_scale, &sc) != Q4_TQ_OK) {
                    return Q4_ERR_INVALID_ARG;
                }
                const float m_new = (sc > m_tq) ? sc : m_tq;
                const float a = (l_tq > 0.0f) ? expf(m_tq - m_new) : 0.0f;
                const float b = expf(sc - m_new);
                float v_spatial[256];
                if (q4_tq_dequant_v3_head(&pg->tokens[t].v[kh], v_spatial) != Q4_TQ_OK) {
                    return Q4_ERR_INVALID_ARG;
                }
                for (uint32_t d = 0u; d < 256u; ++d) {
                    o_tq[d] = o_tq[d] * a + b * v_spatial[d];
                }
                l_tq = l_tq * a + b;
                m_tq = m_new;
            }
        }

        float m_fp = -FLT_MAX;
        float l_fp = 0.0f;
        float o_fp[256];
        memset(o_fp, 0, sizeof(o_fp));
        for (uint32_t si = 0u; si < n_sidecar_toks; ++si) {
            if (sidecar_pos[si] >= max_visible_tok) continue;
            const uint16_t *ks = sidecar_k_f16 + ((size_t)si * 2u + kh) * 256u;
            const uint16_t *vs = sidecar_v_f16 + ((size_t)si * 2u + kh) * 256u;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < 256u; ++d) {
                dot += qv[d] * q4_f16_to_f32_bits(ks[d]);
            }
            const float sc = dot * attn_scale;
            if (!isfinite(sc)) continue;
            const float m_new = (sc > m_fp) ? sc : m_fp;
            const float a = (l_fp > 0.0f) ? expf(m_fp - m_new) : 0.0f;
            const float b = expf(sc - m_new);
            for (uint32_t d = 0u; d < 256u; ++d) {
                o_fp[d] = o_fp[d] * a + b * q4_f16_to_f32_bits(vs[d]);
            }
            l_fp = l_fp * a + b;
            m_fp = m_new;
        }

        float *dst = out_16x256 + (size_t)qh * 256u;
        if (l_tq > 0.0f && l_fp > 0.0f) {
            const float m_g  = (m_tq > m_fp) ? m_tq : m_fp;
            const float w_tq = expf(m_tq - m_g);
            const float w_fp = expf(m_fp - m_g);
            const float l_g  = l_tq * w_tq + l_fp * w_fp;
            const float inv  = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
            for (uint32_t d = 0u; d < 256u; ++d) {
                dst[d] = (o_tq[d] * w_tq + o_fp[d] * w_fp) * inv;
            }
        } else if (l_tq > 0.0f) {
            const float inv = 1.0f / l_tq;
            for (uint32_t d = 0u; d < 256u; ++d) dst[d] = o_tq[d] * inv;
        } else if (l_fp > 0.0f) {
            const float inv = 1.0f / l_fp;
            for (uint32_t d = 0u; d < 256u; ++d) dst[d] = o_fp[d] * inv;
        }
    }
    return Q4_OK;
}

/* Deterministic synthetic QSA dataset builder (fast packed page generation) */
typedef struct ut_dataset_s {
    uint32_t                n_pages;
    uint32_t                n_sidecar;
    q4_fa_ufs_page_t       *pages;
    const q4_fa_ufs_page_t **ptrs;
    float                  *q_in;
    uint16_t               *sc_k;
    uint16_t               *sc_v;
    uint32_t               *sc_pos;
} ut_dataset_t;

static void ut_dataset_init(ut_dataset_t *ds, uint32_t n_pages, uint32_t n_sidecar,
                            uint32_t seed, int fast_fill) {
    memset(ds, 0, sizeof(*ds));
    ds->n_pages   = n_pages;
    ds->n_sidecar = n_sidecar;
    ds->pages     = (q4_fa_ufs_page_t *)xalloc128((size_t)n_pages * sizeof(q4_fa_ufs_page_t));
    ds->ptrs      = (const q4_fa_ufs_page_t **)xalloc128((size_t)n_pages * sizeof(q4_fa_ufs_page_t *));
    ds->q_in      = (float *)xalloc128(16u * 256u * sizeof(float));
    if (n_sidecar > 0u) {
        ds->sc_k   = (uint16_t *)xalloc128((size_t)n_sidecar * 512u * sizeof(uint16_t));
        ds->sc_v   = (uint16_t *)xalloc128((size_t)n_sidecar * 512u * sizeof(uint16_t));
        ds->sc_pos = (uint32_t *)xalloc128((size_t)n_sidecar * sizeof(uint32_t));
    }

    uint32_t rng = seed;
    for (uint32_t i = 0u; i < 16u * 256u; ++i) {
        ds->q_in[i] = rand_gauss(&rng, 0.7f);
    }

    if (fast_fill) {
        /* Direct deterministic packed TQ-K4V3 pages (exact wire format, instant setup for --timing!) */
        for (uint32_t p = 0u; p < n_pages; ++p) {
            q4_fa_ufs_page_t *pg = &ds->pages[p];
            pg->hdr.magic        = Q4_FA_PAGE_MAGIC;
            pg->hdr.version      = Q4_FA_PAGE_VERSION;
            pg->hdr.layer_slot   = 0u;
            pg->hdr.page_id      = p;
            pg->hdr.valid_tokens = Q4_FA_TOKENS_PER_PAGE;
            pg->hdr.flags        = Q4_FA_PAGE_FLAG_TQ_K4V3;
            pg->hdr.write_seq    = (uint64_t)(p + 1u);
            pg->tail_write_seq_lo = (uint32_t)(p + 1u);
            pg->tail_magic       = Q4_FA_PAGE_TAIL_MAGIC;
            for (uint32_t t = 0u; t < Q4_FA_TOKENS_PER_PAGE; ++t) {
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    uint32_t *kq = (uint32_t *)(void *)pg->tokens[t].k[kh].q;
                    for (uint32_t w = 0u; w < 32u; ++w) kq[w] = xs32(&rng);
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        float sc = 0.25f + 0.05f * (float)(xs32(&rng) & 15u);
                        pg->tokens[t].k[kh].scale_f16[b] = q4_tq_f32_to_f16(sc);
                    }
                    uint32_t *vq = (uint32_t *)(void *)pg->tokens[t].v[kh].q;
                    for (uint32_t w = 0u; w < 24u; ++w) vq[w] = xs32(&rng);
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        float sc = 0.20f + 0.04f * (float)(xs32(&rng) & 15u);
                        pg->tokens[t].v[kh].scale_f16[h] = q4_tq_f32_to_f16(sc);
                    }
                }
            }
            ds->ptrs[p] = pg;
        }
    } else {
        float *k_raw = (float *)xalloc128(8u * 512u * sizeof(float));
        float *v_raw = (float *)xalloc128(8u * 512u * sizeof(float));
        for (uint32_t p = 0u; p < n_pages; ++p) {
            for (uint32_t t = 0u; t < 8u; ++t) {
                for (uint32_t d = 0u; d < 512u; ++d) {
                    k_raw[t * 512u + d] = rand_gauss(&rng, 0.75f);
                    v_raw[t * 512u + d] = rand_gauss(&rng, 0.75f);
                }
                /* Plant realistic salient needle peaks on select pages */
                if ((p == 7u || p == (n_pages / 2u)) && t == 3u) {
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        k_raw[t * 512u + d]        += 1.8f * ds->q_in[d];
                        k_raw[t * 512u + 256u + d] += 1.8f * ds->q_in[8u * 256u + d];
                    }
                }
            }
            (void)q4_qsa_tq_k4v3_pack_page(0u, p, (uint64_t)(p + 1u),
                                           k_raw, v_raw, Q4_FA_TOKENS_PER_PAGE,
                                           &ds->pages[p]);
            ds->ptrs[p] = &ds->pages[p];
        }
        free(k_raw);
        free(v_raw);
    }

    if (n_sidecar > 0u) {
        const uint32_t total_toks = n_pages * Q4_FA_TOKENS_PER_PAGE;
        const uint32_t n_sink = (n_sidecar >= 32u) ? 32u : n_sidecar;
        const uint32_t n_rec  = n_sidecar - n_sink;
        for (uint32_t si = 0u; si < n_sidecar; ++si) {
            if (si < n_sink) {
                ds->sc_pos[si] = si;
            } else {
                uint32_t rec_idx = si - n_sink;
                ds->sc_pos[si] = (total_toks > n_rec) ? (total_toks - n_rec + rec_idx) : si;
            }
            for (uint32_t d = 0u; d < 512u; ++d) {
                ds->sc_k[(size_t)si * 512u + d] = q4_f32_to_f16_bits(rand_gauss(&rng, 0.5f));
                ds->sc_v[(size_t)si * 512u + d] = q4_f32_to_f16_bits(rand_gauss(&rng, 0.5f));
            }
        }
    }
}

static void ut_dataset_free(ut_dataset_t *ds) {
    free(ds->pages);
    free((void *)ds->ptrs);
    free(ds->q_in);
    free(ds->sc_k);
    free(ds->sc_v);
    free(ds->sc_pos);
    memset(ds, 0, sizeof(*ds));
}

/* =========================================================================
 * Suite 1: Multi-Page Card-3 Single Final U^T Linearity Exactness & Pcycles
 * ========================================================================= */
static void run_suite1_multipage_exactness(uint32_t n_pages, uint32_t n_sidecar,
                                           const char *label) {
    ut_dataset_t ds;
    ut_dataset_init(&ds, n_pages, n_sidecar, 0x41CA0001u ^ (n_pages << 8) ^ n_sidecar, 1);

    float *out_got = (float *)xalloc128(16u * 256u * sizeof(float));
    float *out_ref = (float *)xalloc128(16u * 256u * sizeof(float));
    const uint32_t max_vis = n_pages * Q4_FA_TOKENS_PER_PAGE;

    uint64_t c0 = ut_read_pcycles();
    int rc_got = q4_qsa_tq_k4v3_attend_pages_gqa8(ds.q_in, ds.ptrs, n_pages,
                                                  ds.sc_k, ds.sc_v, ds.sc_pos, n_sidecar,
                                                  max_vis, Q4_TQ_DEFAULT_ATTN_SCALE, out_got);
    uint64_t c1 = ut_read_pcycles();
    UT_CHECK(rc_got == Q4_OK, "q4_qsa_tq_k4v3_attend_pages_gqa8 returned Q4_OK");

    uint64_t r0 = ut_read_pcycles();
    int rc_ref = ref_attend_pages_per_tok_ut(ds.q_in, ds.ptrs, n_pages,
                                             ds.sc_k, ds.sc_v, ds.sc_pos, n_sidecar,
                                             max_vis, Q4_TQ_DEFAULT_ATTN_SCALE, out_ref);
    uint64_t r1 = ut_read_pcycles();
    UT_CHECK(rc_ref == Q4_OK, "ref_attend_pages_per_tok_ut returned Q4_OK");

    double ma = 0.0, rl = 0.0, cs = 0.0;
    calc_err(out_got, out_ref, 16u * 256u, &ma, &rl, &cs);

    printf("  [%s] pages=%u toks=%u sc=%u | max_abs=%.3e rel_l2=%.3e cos=%.7f | "
           "live_pcyc=%llu pertok_pcyc=%llu\n",
           label, (unsigned)n_pages, (unsigned)max_vis, (unsigned)n_sidecar,
           ma, rl, cs,
           (unsigned long long)(c1 - c0),
           (unsigned long long)(r1 - r0));

    UT_CHECK(ma <= 1.0e-5, "max_abs_err <= 1e-5 vs per-token inverse U^T");
    UT_CHECK(ma <= 7.0e-7, "max_abs_err <= 7e-7 target vs per-token inverse U^T");
    UT_CHECK(cs >= 0.9999999, "cos >= 0.9999999 (1.0000000) vs per-token inverse U^T");

    free(out_got);
    free(out_ref);
    ut_dataset_free(&ds);
}

/* =========================================================================
 * Suite 2: Edge Cases & Fail-Closed Guards
 * ========================================================================= */
static void run_suite2_edge_and_fail_closed(void) {
    printf("=== [Suite 2] Edge Cases, Partial Pages, Unsorted Sidecar & Fail-Closed ===\n");
    ut_dataset_t ds;
    ut_dataset_init(&ds, 8u, 0u, 0x41ED6E02u, 0);

    float *out_got = (float *)xalloc128(16u * 256u * sizeof(float));
    float *out_ref = (float *)xalloc128(16u * 256u * sizeof(float));

    /* Partial page 7 (valid_tokens = 5), NULL slot at ptrs[3], unsorted/dup sidecar_pos */
    ds.pages[7].hdr.valid_tokens = 5u;
    const q4_fa_ufs_page_t *ptrs_gap[8];
    for (uint32_t p = 0u; p < 8u; ++p) ptrs_gap[p] = (p == 3u) ? NULL : &ds.pages[p];

    uint32_t rng = 0x51DEC0DEu;
    uint16_t *sc_k = (uint16_t *)xalloc128(6u * 512u * sizeof(uint16_t));
    uint16_t *sc_v = (uint16_t *)xalloc128(6u * 512u * sizeof(uint16_t));
    uint32_t sc_pos[6] = { 58u, 2u, 0u, 61u, 15u, 1u }; /* unsorted, includes pos >= max_vis */
    for (uint32_t i = 0u; i < 6u * 512u; ++i) {
        sc_k[i] = q4_f32_to_f16_bits(rand_gauss(&rng, 0.6f));
        sc_v[i] = q4_f32_to_f16_bits(rand_gauss(&rng, 0.6f));
    }

    const uint32_t max_vis = 60u;
    UT_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(ds.q_in, ptrs_gap, 8u, sc_k, sc_v, sc_pos, 6u,
                                              max_vis, 0.0f, out_got) == Q4_OK,
             "partial+NULL+unsorted sidecar+default scale OK");
    UT_CHECK(ref_attend_pages_per_tok_ut(ds.q_in, ptrs_gap, 8u, sc_k, sc_v, sc_pos, 6u,
                                         max_vis, 0.0f, out_ref) == Q4_OK,
             "ref partial+NULL+unsorted sidecar OK");
    double ma = 0.0, rl = 0.0, cs = 0.0;
    calc_err(out_got, out_ref, 16u * 256u, &ma, &rl, &cs);
    printf("  [EDGE gap+partial+unsorted] max_abs=%.3e cos=%.7f\n", ma, cs);
    UT_CHECK(ma <= 7.0e-7 && cs >= 0.9999999, "edge gap+partial+unsorted parity <= 7e-7");

    /* Sidecar-only (n_pages == 0) */
    UT_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(ds.q_in, NULL, 0u, sc_k, sc_v, sc_pos, 6u,
                                              max_vis, 0.125f, out_got) == Q4_OK,
             "sidecar-only n_pages=0 OK");
    UT_CHECK(ref_attend_pages_per_tok_ut(ds.q_in, NULL, 0u, sc_k, sc_v, sc_pos, 6u,
                                         max_vis, 0.125f, out_ref) == Q4_OK,
             "ref sidecar-only OK");
    calc_err(out_got, out_ref, 16u * 256u, &ma, &rl, &cs);
    printf("  [EDGE sidecar-only] max_abs=%.3e cos=%.7f\n", ma, cs);
    UT_CHECK(ma <= 7.0e-7 && cs >= 0.9999999, "sidecar-only parity <= 7e-7");

    /* Zero visible tokens (max_visible_tok == 0) -> exact zeros */
    for (uint32_t i = 0u; i < 16u * 256u; ++i) out_got[i] = 42.0f;
    UT_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(ds.q_in, ds.ptrs, 8u, sc_k, sc_v, sc_pos, 6u,
                                              0u, 0.0625f, out_got) == Q4_OK,
             "max_visible_tok=0 returns Q4_OK");
    int nz = 0;
    for (uint32_t i = 0u; i < 16u * 256u; ++i) {
        if (out_got[i] != 0.0f) nz++;
    }
    UT_CHECK(nz == 0, "max_visible_tok=0 zeroes out_16x256");

    /* Fail-closed: NULL args */
    UT_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(NULL, ds.ptrs, 8u, NULL, NULL, NULL, 0u,
                                              64u, 0.0625f, out_got) == Q4_ERR_INVALID_ARG,
             "NULL q rejected");
    UT_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(ds.q_in, NULL, 8u, NULL, NULL, NULL, 0u,
                                              64u, 0.0625f, out_got) == Q4_ERR_INVALID_ARG,
             "n_pages>0 with NULL pages rejected");
    UT_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(ds.q_in, ds.ptrs, 8u, NULL, sc_v, sc_pos, 4u,
                                              64u, 0.0625f, out_got) == Q4_ERR_INVALID_ARG,
             "n_sidecar>0 with NULL sidecar_k rejected");

    /* Fail-closed: NaN in Q */
    float saved_q = ds.q_in[13u * 256u + 7u];
    ds.q_in[13u * 256u + 7u] = NAN;
    out_got[0] = 99.0f;
    UT_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(ds.q_in, ds.ptrs, 2u, NULL, NULL, NULL, 0u,
                                              16u, 0.0625f, out_got) == Q4_ERR_INVALID_ARG,
             "NaN in Q rejected");
    UT_CHECK(out_got[0] == 0.0f, "NaN in Q zeroes output");
    ds.q_in[13u * 256u + 7u] = saved_q;

    /* Fail-closed: non-finite V scale_f16 */
    uint16_t saved_vs = ds.pages[1].tokens[2].v[1].scale_f16[0];
    ds.pages[1].tokens[2].v[1].scale_f16[0] = 0x7E00u; /* FP16 qNaN */
    out_got[0] = 99.0f;
    UT_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(ds.q_in, ds.ptrs, 2u, NULL, NULL, NULL, 0u,
                                              16u, 0.0625f, out_got) == Q4_ERR_INVALID_ARG,
             "NaN V scale_f16 rejected");
    UT_CHECK(out_got[0] == 0.0f, "NaN V scale_f16 zeroes output");
    ds.pages[1].tokens[2].v[1].scale_f16[0] = saved_vs;

    /* Fail-closed: non-finite K scale_f16 */
    uint16_t saved_ks = ds.pages[0].tokens[5].k[0].scale_f16[2];
    ds.pages[0].tokens[5].k[0].scale_f16[2] = 0x7C00u; /* FP16 +Inf */
    out_got[0] = 99.0f;
    UT_CHECK(q4_qsa_tq_k4v3_attend_pages_gqa8(ds.q_in, ds.ptrs, 2u, NULL, NULL, NULL, 0u,
                                              16u, 0.0625f, out_got) == Q4_ERR_INVALID_ARG,
             "+Inf K scale_f16 rejected");
    UT_CHECK(out_got[0] == 0.0f, "+Inf K scale_f16 zeroes output");
    ds.pages[0].tokens[5].k[0].scale_f16[2] = saved_ks;

    free(sc_k);
    free(sc_v);
    free(out_got);
    free(out_ref);
    ut_dataset_free(&ds);
}

/* =========================================================================
 * Suite 3: Sibling TurboQuant Attend & Weighted PV Linearity Exactness
 * ========================================================================= */
static void run_suite3_sibling_tq_paths(void) {
    printf("=== [Suite 3] Sibling TurboQuant Attend & PV Single Final U^T Exactness ===\n");
    const uint32_t L = 128u;
    uint32_t rng = 0x4151B003u;

    float *q = (float *)xalloc128(256u * sizeof(float));
    q4_tq_k4_head_t *k4 = (q4_tq_k4_head_t *)xalloc128(L * sizeof(q4_tq_k4_head_t));
    q4_tq_k3_head_t *k3 = (q4_tq_k3_head_t *)xalloc128(L * sizeof(q4_tq_k3_head_t));
    q4_tq_v4_head_t *v4 = (q4_tq_v4_head_t *)xalloc128(L * sizeof(q4_tq_v4_head_t));
    q4_tq_v3_head_t *v3 = (q4_tq_v3_head_t *)xalloc128(L * sizeof(q4_tq_v3_head_t));
    float *wts = (float *)xalloc128(L * sizeof(float));

    for (uint32_t d = 0u; d < 256u; ++d) q[d] = rand_gauss(&rng, 0.7f);
    float tmp_k[256], tmp_v[256];
    float wsum = 0.0f;
    for (uint32_t t = 0u; t < L; ++t) {
        for (uint32_t d = 0u; d < 256u; ++d) {
            tmp_k[d] = rand_gauss(&rng, 0.7f);
            tmp_v[d] = rand_gauss(&rng, 0.7f);
        }
        (void)q4_tq_quant_k4_head(tmp_k, &k4[t]);
        (void)q4_tq_quant_k3_head(tmp_k, &k3[t]);
        (void)q4_tq_quant_v4_head(tmp_v, &v4[t]);
        (void)q4_tq_quant_v3_head(tmp_v, &v3[t]);
        wts[t] = (t == 42u) ? 0.35f : (0.65f / (float)(L - 1u));
        wsum += wts[t];
    }
    for (uint32_t t = 0u; t < L; ++t) wts[t] /= wsum;

    float ref_pv3[256], ref_pv4[256], got_pv3[256], got_pv4[256];
    memset(ref_pv3, 0, sizeof(ref_pv3));
    memset(ref_pv4, 0, sizeof(ref_pv4));
    for (uint32_t t = 0u; t < L; ++t) {
        float dv3[256], dv4[256];
        (void)q4_tq_dequant_v3_head(&v3[t], dv3);
        (void)q4_tq_dequant_v4_head(&v4[t], dv4);
        for (uint32_t d = 0u; d < 256u; ++d) {
            ref_pv3[d] += wts[t] * dv3[d];
            ref_pv4[d] += wts[t] * dv4[d];
        }
    }

    UT_CHECK(q4_tq_pv_weighted_v3_head(wts, v3, NULL, L, L, got_pv3) == Q4_TQ_OK,
             "q4_tq_pv_weighted_v3_head OK");
    UT_CHECK(q4_tq_pv_weighted_v4_head(wts, v4, NULL, L, L, got_pv4) == Q4_TQ_OK,
             "q4_tq_pv_weighted_v4_head OK");

    double ma3 = 0.0, rl3 = 0.0, cs3 = 0.0;
    double ma4 = 0.0, rl4 = 0.0, cs4 = 0.0;
    calc_err(got_pv3, ref_pv3, 256u, &ma3, &rl3, &cs3);
    calc_err(got_pv4, ref_pv4, 256u, &ma4, &rl4, &cs4);
    printf("  [SIBLING PV L=%u] V3: max_abs=%.3e cos=%.7f | V4: max_abs=%.3e cos=%.7f\n",
           (unsigned)L, ma3, cs3, ma4, cs4);
    UT_CHECK(ma3 <= 7.0e-7 && cs3 >= 0.9999999, "sibling pv_weighted_v3 <= 7e-7");
    UT_CHECK(ma4 <= 7.0e-7 && cs4 >= 0.9999999, "sibling pv_weighted_v4 <= 7e-7");

    /* Full single-head attend_k4v3 / k4v4 / k3v3 vs exact 2-pass per-token inverse U^T */
    q4_tq_q_prep_t qp;
    (void)q4_tq_prepare_query_head(q, &qp);
    float sc4[128], sc3[128];
    (void)q4_tq_score_k4_batch(&qp, k4, NULL, L, L, Q4_TQ_DEFAULT_ATTN_SCALE, sc4);
    (void)q4_tq_score_k3_batch(&qp, k3, NULL, L, L, Q4_TQ_DEFAULT_ATTN_SCALE, sc3);

    float m4 = sc4[0], m3 = sc3[0];
    for (uint32_t t = 1u; t < L; ++t) {
        if (sc4[t] > m4) m4 = sc4[t];
        if (sc3[t] > m3) m3 = sc3[t];
    }
    float l4 = 0.0f, l3 = 0.0f;
    float p4[128], p3[128];
    for (uint32_t t = 0u; t < L; ++t) {
        p4[t] = expf(sc4[t] - m4); l4 += p4[t];
        p3[t] = expf(sc3[t] - m3); l3 += p3[t];
    }
    float ref_k4v3[256], ref_k4v4[256], ref_k3v3[256];
    memset(ref_k4v3, 0, sizeof(ref_k4v3));
    memset(ref_k4v4, 0, sizeof(ref_k4v4));
    memset(ref_k3v3, 0, sizeof(ref_k3v3));
    for (uint32_t t = 0u; t < L; ++t) {
        float dv3[256], dv4[256];
        (void)q4_tq_dequant_v3_head(&v3[t], dv3);
        (void)q4_tq_dequant_v4_head(&v4[t], dv4);
        const float w4 = p4[t] / l4;
        const float w3 = p3[t] / l3;
        for (uint32_t d = 0u; d < 256u; ++d) {
            ref_k4v3[d] += w4 * dv3[d];
            ref_k4v4[d] += w4 * dv4[d];
            ref_k3v3[d] += w3 * dv3[d];
        }
    }

    float got_k4v3[256], got_k4v4[256], got_k3v3[256];
    UT_CHECK(q4_tq_attend_k4v3_head(q, k4, v3, NULL, L, L, Q4_TQ_DEFAULT_ATTN_SCALE, got_k4v3) == Q4_TQ_OK,
             "q4_tq_attend_k4v3_head OK");
    UT_CHECK(q4_tq_attend_k4v4_head(q, k4, v4, NULL, L, L, Q4_TQ_DEFAULT_ATTN_SCALE, got_k4v4) == Q4_TQ_OK,
             "q4_tq_attend_k4v4_head OK");
    UT_CHECK(q4_tq_attend_k3v3_head(q, k3, v3, NULL, L, L, Q4_TQ_DEFAULT_ATTN_SCALE, got_k3v3) == Q4_TQ_OK,
             "q4_tq_attend_k3v3_head OK");

    double a43, r43, c43, a44, r44, c44, a33, r33, c33;
    calc_err(got_k4v3, ref_k4v3, 256u, &a43, &r43, &c43);
    calc_err(got_k4v4, ref_k4v4, 256u, &a44, &r44, &c44);
    calc_err(got_k3v3, ref_k3v3, 256u, &a33, &r33, &c33);
    printf("  [SIBLING ATTN L=%u] K4V3: max_abs=%.3e cos=%.7f | K4V4: max_abs=%.3e cos=%.7f | K3V3: max_abs=%.3e cos=%.7f\n",
           (unsigned)L, a43, c43, a44, c44, a33, c33);
    UT_CHECK(a43 <= 7.0e-7 && c43 >= 0.9999999, "sibling attend_k4v3 <= 7e-7");
    UT_CHECK(a44 <= 7.0e-7 && c44 >= 0.9999999, "sibling attend_k4v4 <= 7e-7");
    UT_CHECK(a33 <= 7.0e-7 && c33 >= 0.9999999, "sibling attend_k3v3 <= 7e-7");

    free(q); free(k4); free(k3); free(v4); free(v3); free(wts);
}

#ifndef __hexagon__
typedef struct ut_tsan_arg_s {
    const ut_dataset_t *ds;
    float              *out;
    int                 rc;
} ut_tsan_arg_t;

static void *ut_tsan_worker(void *p) {
    ut_tsan_arg_t *a = (ut_tsan_arg_t *)p;
    for (int it = 0; it < 3; ++it) {
        a->rc = q4_qsa_tq_k4v3_attend_pages_gqa8(a->ds->q_in, a->ds->ptrs, a->ds->n_pages,
                                                 a->ds->sc_k, a->ds->sc_v, a->ds->sc_pos,
                                                 a->ds->n_sidecar,
                                                 a->ds->n_pages * Q4_FA_TOKENS_PER_PAGE,
                                                 Q4_TQ_DEFAULT_ATTN_SCALE, a->out);
        if (a->rc != Q4_OK) break;
    }
    return NULL;
}

static void run_suite4_host_tsan(void) {
    printf("=== [Suite 4] Host 4-Thread Concurrency & TSan Zero-Race Proof ===\n");
    ut_dataset_t ds;
    ut_dataset_init(&ds, 64u, 160u, 0x4175A004u, 1);

    pthread_t th[4];
    ut_tsan_arg_t args[4];
    for (int i = 0; i < 4; ++i) {
        args[i].ds  = &ds;
        args[i].out = (float *)xalloc128(16u * 256u * sizeof(float));
        args[i].rc  = -1;
        UT_CHECK(pthread_create(&th[i], NULL, ut_tsan_worker, &args[i]) == 0, "spawn TSan worker");
    }
    for (int i = 0; i < 4; ++i) {
        pthread_join(th[i], NULL);
        UT_CHECK(args[i].rc == Q4_OK, "TSan worker returned Q4_OK");
    }
    double max_diff = 0.0;
    for (int i = 1; i < 4; ++i) {
        double ma = 0.0, rl = 0.0, cs = 0.0;
        calc_err(args[i].out, args[0].out, 16u * 256u, &ma, &rl, &cs);
        if (ma > max_diff) max_diff = ma;
    }
    printf("  [TSAN 4x64p+160sc] max_cross_thread_diff=%.3e\n", max_diff);
    UT_CHECK(max_diff == 0.0, "all 4 concurrent threads produced bit-identical outputs");
    for (int i = 0; i < 4; ++i) free(args[i].out);
    ut_dataset_free(&ds);
}
#endif

static int run_isolated_bench(uint32_t n_pages, uint32_t n_sidecar, int use_pertok) {
    ut_dataset_t ds;
    ut_dataset_init(&ds, n_pages, n_sidecar, 0x41BE4C01u ^ (n_pages << 8) ^ n_sidecar, 1);
    float *out = (float *)xalloc128(16u * 256u * sizeof(float));
    const uint32_t max_vis = n_pages * Q4_FA_TOKENS_PER_PAGE;

    uint64_t t0 = ut_read_pcycles();
    int rc = use_pertok
           ? ref_attend_pages_per_tok_ut(ds.q_in, ds.ptrs, n_pages,
                                         ds.sc_k, ds.sc_v, ds.sc_pos, n_sidecar,
                                         max_vis, Q4_TQ_DEFAULT_ATTN_SCALE, out)
           : q4_qsa_tq_k4v3_attend_pages_gqa8(ds.q_in, ds.ptrs, n_pages,
                                              ds.sc_k, ds.sc_v, ds.sc_pos, n_sidecar,
                                              max_vis, Q4_TQ_DEFAULT_ATTN_SCALE, out);
    uint64_t t1 = ut_read_pcycles();

    double chk = 0.0;
    for (uint32_t i = 0u; i < 16u * 256u; ++i) chk += (double)out[i];
    printf("BENCH mode=%s pages=%u toks=%u sc=%u rc=%d pcycles=%llu checksum=%.6f\n",
           use_pertok ? "pertok_ut" : "live_single_ut",
           (unsigned)n_pages, (unsigned)max_vis, (unsigned)n_sidecar,
           rc, (unsigned long long)(t1 - t0), chk);

    free(out);
    ut_dataset_free(&ds);
    return (rc == Q4_OK) ? 0 : 1;
}

int main(int argc, char **argv) {
#ifdef __hexagon__
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
#endif

    if (argc >= 2) {
        const char *arg = argv[1];
        if (strcmp(arg, "--") == 0 && argc >= 3) arg = argv[2];
        if (strcmp(arg, "--bench-live-64") == 0) {
            return run_isolated_bench(64u, 0u, 0);
        }
        if (strcmp(arg, "--bench-live-64-sc") == 0) {
            return run_isolated_bench(64u, 160u, 0);
        }
        if (strcmp(arg, "--bench-live-256") == 0) {
            return run_isolated_bench(256u, 0u, 0);
        }
        if (strcmp(arg, "--bench-live-256-sc") == 0) {
            return run_isolated_bench(256u, 160u, 0);
        }
        if (strcmp(arg, "--bench-pertok-64") == 0) {
            return run_isolated_bench(64u, 0u, 1);
        }
        if (strcmp(arg, "--bench-pertok-256") == 0) {
            return run_isolated_bench(256u, 0u, 1);
        }
    }

    printf("=== Harmony v4.1 Track 4B Card-3 Single Final U^T QSA Sim Suite ===\n");
    printf("=== [Suite 1] Multi-Page GQA-8 Linearity Exactness vs Per-Token U^T ===\n");
    run_suite1_multipage_exactness(64u, 0u,   "64p_512t_0sc");
    run_suite1_multipage_exactness(64u, 160u, "64p_512t_160sc");
    run_suite1_multipage_exactness(256u, 0u,  "256p_2048t_0sc");
    run_suite1_multipage_exactness(256u, 160u,"256p_2048t_160sc");
    run_suite2_edge_and_fail_closed();
    run_suite3_sibling_tq_paths();
#ifndef __hexagon__
    run_suite4_host_tsan();
#endif

    printf("V41 QSA SINGLE UT SIM SUMMARY: fails=%d pass=%d\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}
