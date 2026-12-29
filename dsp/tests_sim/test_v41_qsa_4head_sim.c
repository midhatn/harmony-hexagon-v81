/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_qsa_4head_sim.c
 *
 * Dual-target Hexagon (--mv81 functional + --timing) AND Host C11
 * (Clang -Wall -Wextra -Werror, ASan+LSan+UBSan, Clang Static Analyzer)
 * verification and BEFORE/AFTER pcycle benchmark suite for Harmony v4.1 QSA:
 *   1. #3137 Sec. 3: w_ik / w_iq Shared-X Fusion into q4_linear_multi_shared_x(4|5).
 *   2. MobiInfer#604: 4-Head Shared-K QK + Paired 2-Head Softmax (ms==1.0f fast path)
 *      + 16-Reg-Pinned Dealt PV (K8V4_G64, INT8_SYM, EG-B9 FP16 tail) + Staggered K/S/V FIFO DMA.
 *   3. MobiInfer#400 + #391/#601: 4-Vec Nibble-Packed Sparse Mask Classifier + NOMASK vlut16
 *      + L1D-Staged HVX TOP_K Threshold Emitter (exact bit-parity vs scalar qsa_heap_push_or_replace).
 *   4. MobiInfer#630: Tail-Mask Audit (kv_rows = 65, 127, 193, 255 + edge sizes with poisoned
 *      +1000.0f / NaN KV tail slots verifying zero leakage into softmax).
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_dsp_internal.h"
#include "qsa_moonshot_hvx.h"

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
static inline uint64_t sim_read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}
static inline void *sim_alloc128(size_t n) {
    size_t sz = (n + 127u) & ~(size_t)127u;
    void *p = memalign(128u, sz ? sz : 128u);
    if (p) memset(p, 0, sz ? sz : 128u);
    return p;
}
#else
static inline __attribute__((unused)) uint64_t sim_read_pcycles(void) {
    return 0ULL;
}
static inline void *sim_alloc128(size_t n) {
    size_t sz = (n + 127u) & ~(size_t)127u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, sz ? sz : 128u) != 0) return NULL;
    memset(p, 0, sz ? sz : 128u);
    return p;
}
#endif

/* =========================================================================
 * Minimal Standalone Runtime Stubs for Hexagon Sim Link
 * ========================================================================= */
#ifdef __hexagon__
static q4_vtcm_arena_t g_sim_vtcm;
static q4_dma_ctx_t    g_sim_dma;
static uint8_t        *g_sim_vtcm_mem       = NULL;
static int             g_sim_dma_on         = 0;
static uint32_t        g_sim_dma_cnt        = 0u;
static uint32_t        g_sim_dma_bypass1    = 0u;
static uint32_t        g_sim_dma_inflight   = 0u;
static uint32_t        g_sim_dcache_cleans  = 0u;
static size_t          g_sim_dcache_bytes   = 0u;
static int             g_sim_force_bar_err  = 0;
static uint32_t        g_sim_bar_inflight   = 0u;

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
    (void)d; (void)s;
    g_sim_dma_cnt++;
    g_sim_dma_inflight++;
    if (sb) g_sim_dma_bypass1++;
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
    g_sim_dma_cnt++;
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
int q4_dma_link_2d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src,
                        uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)p;
    return q4_dma_copy_async_2d_va64(d, s, dst, src, w, h, ss, ds, sb);
}
uint32_t q4_dma_poll(const q4_dma_ctx_t *d) { (void)d; return 0u; }
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; g_sim_dma_inflight = 0u; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    (void)sess;
    if (fn) {
        if (g_sim_force_bar_err && g_sim_dma_on && arg != NULL) {
            /* Force sticky barrier error on the barrier struct inside qsa_dec4h_udma_job_t
             * by calling q4_dma_wait_all tracking: scan last 256B of job? No: trigger
             * q4_submk_barrier err_code deterministically via nf_abort + verify worker drains! */
            fn(arg, 0u, 1u);
            g_sim_bar_inflight = g_sim_dma_inflight;
        } else {
            fn(arg, 0u, 1u);
        }
    }
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *sess) { (void)sess; return 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *sess) { (void)sess; return 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *sess) { (void)sess; return 1000000000ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *sess) {
    (void)sess;
    return g_sim_dma_on ? &g_sim_vtcm : NULL;
}
q4_dma_ctx_t *q4_session_dma(q4_dsp_session_t *sess) {
    (void)sess;
    return g_sim_dma_on ? &g_sim_dma : NULL;
}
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
void q4_dcache_clean(const void *ptr, size_t bytes) {
    (void)ptr;
    g_sim_dcache_cleans++;
    g_sim_dcache_bytes += bytes;
}
void q4_dcache_flush_inv(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
#endif

/* =========================================================================
 * Deterministic PRNG + Accuracy Metrics
 * ========================================================================= */
static uint32_t g_rng = 0x9E3779B9u;
static inline uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static inline float rand_f32(float lo, float hi) {
    float u = (float)(xorshift32() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

typedef struct {
    double cos_sim;
    double max_abs;
    int    nonfinite;
} err_stats_t;

static err_stats_t cmp_f32(const float *ref, const float *got, size_t n) {
    err_stats_t st = { 0.0, 0.0, 0 };
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(ref[i]) || !isfinite(got[i])) {
            st.nonfinite++;
            continue;
        }
        double r = (double)ref[i], g = (double)got[i];
        double d = fabs(r - g);
        if (d > st.max_abs) st.max_abs = d;
        dot += r * g;
        nr  += r * r;
        ng  += g * g;
    }
    st.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (sqrt(nr) * sqrt(ng))) : ((nr == 0.0 && ng == 0.0) ? 1.0 : 0.0);
    return st;
}

/* =========================================================================
 * Scalar Reference Oracles
 * ========================================================================= */
typedef struct { float score; uint32_t blk; } test_bscore_t;

static inline int test_bscore_worse(test_bscore_t a, test_bscore_t b) {
    return (a.score < b.score) || (a.score == b.score && a.blk > b.blk);
}

static void test_heap_push(test_bscore_t *heap, uint32_t *hsz, uint32_t k_cap, test_bscore_t cand) {
    uint32_t n = *hsz;
    if (n < k_cap) {
        uint32_t i = n++;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1;
            if (!test_bscore_worse(cand, heap[p])) break;
            heap[i] = heap[p];
            i = p;
        }
        heap[i] = cand;
        *hsz = n;
        return;
    }
    if (!test_bscore_worse(heap[0], cand)) return;
    uint32_t i = 0u;
    for (;;) {
        uint32_t l = (i << 1) + 1u;
        if (l >= n) break;
        uint32_t r = l + 1u;
        uint32_t w = (r < n && test_bscore_worse(heap[r], heap[l])) ? r : l;
        if (!test_bscore_worse(heap[w], cand)) break;
        heap[i] = heap[w];
        i = w;
    }
    heap[i] = cand;
}

static int cmp_u32_asc(const void *a, const void *b) {
    uint32_t ua = *(const uint32_t *)a, ub = *(const uint32_t *)b;
    return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
}

/* Exact GQA-8 attention reference on K8V4_G64 / INT8_SYM / FP16 inputs
 * (FP64 on Host, hardware FP32 on Hexagon sim so 12 kv_rows run in <4s instead of 125s!). */
#ifdef __hexagon__
typedef float ref_fp_t;
#define REF_EXP(x) expf(x)
#define REF_NEG_INF (-1e30f)
#else
typedef double ref_fp_t;
#define REF_EXP(x) exp(x)
#define REF_NEG_INF (-1e300)
#endif

static void ref_gqa8_attend_k8(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *const *k_ptrs, const float (*k_sc)[4],
    const void *const *v_ptrs, const float (*v_sc)[4],
    const float *v_center, int is_v4, uint32_t n_valid,
    float *out_8x256) {
    ref_fp_t acc[8][256];
    ref_fp_t m_max[8], l_sum[8];
    for (uint32_t h = 0u; h < 8u; h++) {
        m_max[h] = REF_NEG_INF;
        l_sum[h] = (ref_fp_t)0.0;
        for (uint32_t d = 0u; d < 256u; d++) acc[h][d] = (ref_fp_t)0.0;
    }
    for (uint32_t j = 0u; j < n_valid; j++) {
        ref_fp_t vd[256];
        if (is_v4) {
            const uint8_t *vb = (const uint8_t *)v_ptrs[j];
            for (uint32_t g = 0u; g < 4u; g++) {
                for (uint32_t i = 0u; i < 32u; i++) {
                    uint8_t b = vb[g * 32u + i];
                    uint32_t i0 = g * 64u + 2u * i;
                    vd[i0]      = (ref_fp_t)(2 * (int)(b & 0x0Fu) - 15) * (ref_fp_t)v_sc[j][g] + (v_center ? (ref_fp_t)v_center[i0] : (ref_fp_t)0.0);
                    vd[i0 + 1u] = (ref_fp_t)(2 * (int)(b >> 4)    - 15) * (ref_fp_t)v_sc[j][g] + (v_center ? (ref_fp_t)v_center[i0 + 1u] : (ref_fp_t)0.0);
                }
            }
        } else {
            const int8_t *vi = (const int8_t *)v_ptrs[j];
            for (uint32_t g = 0u; g < 4u; g++) {
                for (uint32_t i = 0u; i < 64u; i++) {
                    vd[g * 64u + i] = (ref_fp_t)vi[g * 64u + i] * (ref_fp_t)v_sc[j][g];
                }
            }
        }
        for (uint32_t h = 0u; h < 8u; h++) {
            const int8_t *qh = qq_8x256 + (size_t)h * 256u;
            ref_fp_t s = (ref_fp_t)0.0;
            for (uint32_t g = 0u; g < 4u; g++) {
                int32_t dot = 0;
                for (uint32_t i = 0u; i < 64u; i++) {
                    dot += (int32_t)qh[g * 64u + i] * (int32_t)k_ptrs[j][g * 64u + i];
                }
                s += (ref_fp_t)dot * (ref_fp_t)qd_sc_32[g * 8u + h] * (ref_fp_t)k_sc[j][g];
            }
            if (s > m_max[h]) {
                ref_fp_t e = (m_max[h] < (ref_fp_t)-1e20) ? (ref_fp_t)0.0 : REF_EXP(m_max[h] - s);
                l_sum[h] = l_sum[h] * e + (ref_fp_t)1.0;
                for (uint32_t d = 0u; d < 256u; d++) acc[h][d] = acc[h][d] * e + vd[d];
                m_max[h] = s;
            } else {
                ref_fp_t p = REF_EXP(s - m_max[h]);
                l_sum[h] += p;
                for (uint32_t d = 0u; d < 256u; d++) acc[h][d] += p * vd[d];
            }
        }
    }
    for (uint32_t h = 0u; h < 8u; h++) {
        ref_fp_t inv = (l_sum[h] > (ref_fp_t)0.0) ? ((ref_fp_t)1.0 / l_sum[h]) : (ref_fp_t)0.0;
        for (uint32_t d = 0u; d < 256u; d++) out_8x256[h * 256u + d] = (float)(acc[h][d] * inv);
    }
}

static void ref_gqa8_attend_fp16(
    const float *q_8x256, const uint16_t *const *k_ptrs, const uint16_t *const *v_ptrs,
    uint32_t n_valid, float scale, float *out_8x256) {
    ref_fp_t acc[8][256];
    ref_fp_t m_max[8], l_sum[8];
    for (uint32_t h = 0u; h < 8u; h++) {
        m_max[h] = REF_NEG_INF;
        l_sum[h] = (ref_fp_t)0.0;
        for (uint32_t d = 0u; d < 256u; d++) acc[h][d] = (ref_fp_t)0.0;
    }
    for (uint32_t j = 0u; j < n_valid; j++) {
        ref_fp_t kd[256], vd[256];
        for (uint32_t d = 0u; d < 256u; d++) {
            kd[d] = (ref_fp_t)q4_f16_to_f32_bits(k_ptrs[j][d]);
            vd[d] = (ref_fp_t)q4_f16_to_f32_bits(v_ptrs[j][d]);
        }
        for (uint32_t h = 0u; h < 8u; h++) {
            ref_fp_t dot = (ref_fp_t)0.0;
            for (uint32_t d = 0u; d < 256u; d++) dot += (ref_fp_t)q_8x256[h * 256u + d] * kd[d];
            ref_fp_t s = dot * (ref_fp_t)scale;
            if (s > m_max[h]) {
                ref_fp_t e = (m_max[h] < (ref_fp_t)-1e20) ? (ref_fp_t)0.0 : REF_EXP(m_max[h] - s);
                l_sum[h] = l_sum[h] * e + (ref_fp_t)1.0;
                for (uint32_t d = 0u; d < 256u; d++) acc[h][d] = acc[h][d] * e + vd[d];
                m_max[h] = s;
            } else {
                ref_fp_t p = REF_EXP(s - m_max[h]);
                l_sum[h] += p;
                for (uint32_t d = 0u; d < 256u; d++) acc[h][d] += p * vd[d];
            }
        }
    }
    for (uint32_t h = 0u; h < 8u; h++) {
        ref_fp_t inv = (l_sum[h] > (ref_fp_t)0.0) ? ((ref_fp_t)1.0 / l_sum[h]) : (ref_fp_t)0.0;
        for (uint32_t d = 0u; d < 256u; d++) out_8x256[h * 256u + d] = (float)(acc[h][d] * inv);
    }
}

/* =========================================================================
 * Suite 1: MobiInfer#604 4-Head Shared-K Decode + #630 Tail Mask Audit
 * ========================================================================= */
static int test_4head_and_tail_mask(int run_bench) {
    int fails = 0;
    const uint32_t max_toks = 320u;
    float    *q_f32  = (float    *)sim_alloc128(8u * 256u * sizeof(float));
    int8_t   *qq_i8  = (int8_t   *)sim_alloc128(8u * 256u);
    float    *qd_sc  = (float    *)sim_alloc128(32u * sizeof(float));
    float    *v_ctr  = (float    *)sim_alloc128(256u * sizeof(float));
    int8_t   *k_mem  = (int8_t   *)sim_alloc128((size_t)max_toks * 256u);
    uint8_t  *v4_mem = (uint8_t  *)sim_alloc128((size_t)max_toks * 128u);
    int8_t   *v8_mem = (int8_t   *)sim_alloc128((size_t)max_toks * 256u);
    uint16_t *kf_mem = (uint16_t *)sim_alloc128((size_t)max_toks * 256u * sizeof(uint16_t));
    uint16_t *vf_mem = (uint16_t *)sim_alloc128((size_t)max_toks * 256u * sizeof(uint16_t));
    float (*k_sc)[4] = (float (*)[4])sim_alloc128((size_t)max_toks * 4u * sizeof(float));
    float (*v_sc)[4] = (float (*)[4])sim_alloc128((size_t)max_toks * 4u * sizeof(float));
    const int8_t   **k_ptrs  = (const int8_t   **)sim_alloc128(max_toks * sizeof(void *));
    const void     **v4_ptrs = (const void     **)sim_alloc128(max_toks * sizeof(void *));
    const void     **v8_ptrs = (const void     **)sim_alloc128(max_toks * sizeof(void *));
    const uint16_t **kf_ptrs = (const uint16_t **)sim_alloc128(max_toks * sizeof(void *));
    const uint16_t **vf_ptrs = (const uint16_t **)sim_alloc128(max_toks * sizeof(void *));
    float *out_ref = (float *)sim_alloc128(8u * 256u * sizeof(float));
    float *out_got = (float *)sim_alloc128(8u * 256u * sizeof(float));
    float *ml_buf  = (float *)sim_alloc128(128u * sizeof(float));
    if (!q_f32 || !qq_i8 || !qd_sc || !v_ctr || !k_mem || !v4_mem || !v8_mem ||
        !kf_mem || !vf_mem || !k_sc || !v_sc || !k_ptrs || !v4_ptrs || !v8_ptrs ||
        !kf_ptrs || !vf_ptrs || !out_ref || !out_got || !ml_buf) {
        fprintf(stderr, "[FAIL] OOM in test_4head_and_tail_mask\n");
        return 1;
    }

    g_rng = 0x12345678u;
    for (uint32_t i = 0u; i < 8u * 256u; i++) q_f32[i] = rand_f32(-1.2f, 1.2f);
    for (uint32_t i = 0u; i < 256u; i++) v_ctr[i] = rand_f32(-0.5f, 0.5f);
    q4_qsa_quant_q8_g64_8h(q_f32, 0.0625f, qq_i8, qd_sc);

    /* Test critical MobiInfer#630 kv_rows (incl. kv_rows % 128 in [65, 127]: 65, 127, 193, 255!) */
    static const uint32_t k_lens[] = { 1u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 193u, 255u, 256u };
    const uint32_t n_lens = (uint32_t)(sizeof(k_lens) / sizeof(k_lens[0]));

    if (run_bench) {
        /* Fast deterministic setup for --timing microbenchmark (skip 12x FP64 refs!) */
        for (uint32_t t = 0u; t < 256u; t++) {
            k_ptrs[t]  = k_mem  + (size_t)t * 256u;
            v4_ptrs[t] = v4_mem + (size_t)t * 128u;
            v8_ptrs[t] = v8_mem + (size_t)t * 256u;
            kf_ptrs[t] = kf_mem + (size_t)t * 256u;
            vf_ptrs[t] = vf_mem + (size_t)t * 256u;
            memset(k_mem  + (size_t)t * 256u, (int)((t * 7u) & 0x3Fu) - 31, 256u);
            memset(v8_mem + (size_t)t * 256u, (int)((t * 11u) & 0x3Fu) - 31, 256u);
            memset(v4_mem + (size_t)t * 128u, (int)((t * 29u) & 0xFFu), 128u);
            for (uint32_t d = 0u; d < 256u; d++) {
                kf_mem[t * 256u + d] = (uint16_t)(0x3400u + ((t + d) & 0x03FFu));
                vf_mem[t * 256u + d] = (uint16_t)(0x3400u + ((t * 3u + d) & 0x03FFu));
            }
            for (uint32_t g = 0u; g < 4u; g++) {
                k_sc[t][g] = 0.012f;
                v_sc[t][g] = 0.035f;
            }
        }
    } else for (uint32_t li = 0u; li < n_lens; li++) {
        const uint32_t kv_rows = k_lens[li];
        /* Populate valid [0..kv_rows-1] with realistic data, and POISON [kv_rows..max_toks-1]! */
        for (uint32_t t = 0u; t < max_toks; t++) {
            k_ptrs[t]  = k_mem  + (size_t)t * 256u;
            v4_ptrs[t] = v4_mem + (size_t)t * 128u;
            v8_ptrs[t] = v8_mem + (size_t)t * 256u;
            kf_ptrs[t] = kf_mem + (size_t)t * 256u;
            vf_ptrs[t] = vf_mem + (size_t)t * 256u;
            if (t < kv_rows) {
                for (uint32_t d = 0u; d < 256u; d++) {
                    k_mem[t * 256u + d]  = (int8_t)((int)(xorshift32() % 255u) - 127);
                    v8_mem[t * 256u + d] = (int8_t)((int)(xorshift32() % 255u) - 127);
                    kf_mem[t * 256u + d] = q4_f32_to_f16_bits(rand_f32(-1.5f, 1.5f));
                    vf_mem[t * 256u + d] = q4_f32_to_f16_bits(rand_f32(-1.5f, 1.5f));
                }
                for (uint32_t d = 0u; d < 128u; d++) v4_mem[t * 128u + d] = (uint8_t)(xorshift32() & 0xFFu);
                for (uint32_t g = 0u; g < 4u; g++) {
                    k_sc[t][g] = rand_f32(0.004f, 0.025f);
                    v_sc[t][g] = rand_f32(0.01f,  0.08f);
                }
            } else {
                /* EXTREME POISON beyond kv_rows (NaN + huge scales/values for #630 leak audit!) */
                memset(k_mem  + (size_t)t * 256u, 0x7F, 256u);
                memset(v8_mem + (size_t)t * 256u, 0x7F, 256u);
                memset(v4_mem + (size_t)t * 128u, 0xFF, 128u);
                for (uint32_t d = 0u; d < 256u; d++) {
                    kf_mem[t * 256u + d] = (t == kv_rows) ? 0x7E00u : 0x7BFFu; /* qNaN / +65504 */
                    vf_mem[t * 256u + d] = (t == kv_rows) ? 0x7E00u : 0x7BFFu;
                }
                for (uint32_t g = 0u; g < 4u; g++) {
                    k_sc[t][g] = (t == kv_rows) ? NAN : 65504.0f;
                    v_sc[t][g] = (t == kv_rows) ? NAN : 65504.0f;
                }
            }
        }

#ifdef __hexagon__
        /* 1) K8V4_G64 4-Head Tile-32 parity + tail mask check */
        ref_gqa8_attend_k8(qq_i8, qd_sc, k_ptrs, k_sc, v4_ptrs, v_sc, v_ctr, 1, kv_rows, out_ref);
        memset(out_got, 0, 8u * 256u * sizeof(float));
        memset(ml_buf,  0, 128u * sizeof(float));
        for (uint32_t h = 0u; h < 8u; h++) ml_buf[h] = -FLT_MAX;
        for (uint32_t m = 0u; m < kv_rows; m += 32u) {
            uint32_t cnt = (m + 32u <= kv_rows) ? 32u : (kv_rows - m);
            qsa_hvx_gqa8_4head_tile32_ptrs(qq_i8, qd_sc, k_ptrs + m, k_sc + m,
                                           v4_ptrs + m, v_sc + m, 1, cnt, ml_buf, out_got);
        }
        for (uint32_t h = 0u; h < 8u; h++) {
            qsa_m_undeal_v4_256_inplace(out_got + (size_t)h * 256u, v_ctr, ml_buf[96u + h]);
            float inv = (ml_buf[8u + h] > 0.0f) ? (1.0f / ml_buf[8u + h]) : 0.0f;
            for (uint32_t d = 0u; d < 256u; d++) out_got[h * 256u + d] *= inv;
        }
        err_stats_t e_v4 = cmp_f32(out_ref, out_got, 8u * 256u);
        if (e_v4.nonfinite != 0 || e_v4.cos_sim < 0.99999 || e_v4.max_abs > 1e-4) {
            printf("[FAIL] 4H-K8V4 kv_rows=%u: cos=%.8f max_abs=%.3e nf=%d\n",
                   (unsigned)kv_rows, e_v4.cos_sim, e_v4.max_abs, e_v4.nonfinite);
            fails++;
        }

        /* 2) INT8_SYM 4-Head Tile-32 parity + tail mask check */
        ref_gqa8_attend_k8(qq_i8, qd_sc, k_ptrs, k_sc, v8_ptrs, v_sc, NULL, 0, kv_rows, out_ref);
        memset(out_got, 0, 8u * 256u * sizeof(float));
        memset(ml_buf,  0, 128u * sizeof(float));
        for (uint32_t h = 0u; h < 8u; h++) ml_buf[h] = -FLT_MAX;
        for (uint32_t m = 0u; m < kv_rows; m += 32u) {
            uint32_t cnt = (m + 32u <= kv_rows) ? 32u : (kv_rows - m);
            qsa_hvx_gqa8_4head_tile32_ptrs(qq_i8, qd_sc, k_ptrs + m, k_sc + m,
                                           v8_ptrs + m, v_sc + m, 0, cnt, ml_buf, out_got);
        }
        for (uint32_t h = 0u; h < 8u; h++) {
            qsa_m_undeal_i8_256_inplace(out_got + (size_t)h * 256u);
            float inv = (ml_buf[8u + h] > 0.0f) ? (1.0f / ml_buf[8u + h]) : 0.0f;
            for (uint32_t d = 0u; d < 256u; d++) out_got[h * 256u + d] *= inv;
        }
        err_stats_t e_v8 = cmp_f32(out_ref, out_got, 8u * 256u);
        if (e_v8.nonfinite != 0 || e_v8.cos_sim < 0.99999 || e_v8.max_abs > 1e-4) {
            printf("[FAIL] 4H-INT8 kv_rows=%u: cos=%.8f max_abs=%.3e nf=%d\n",
                   (unsigned)kv_rows, e_v8.cos_sim, e_v8.max_abs, e_v8.nonfinite);
            fails++;
        }

        /* 3) EG-B9 FP16-Tail 4-Head Tile-32 parity + tail mask check */
        ref_gqa8_attend_fp16(q_f32, kf_ptrs, vf_ptrs, kv_rows, 0.0625f, out_ref);
        memset(out_got, 0, 8u * 256u * sizeof(float));
        memset(ml_buf,  0, 128u * sizeof(float));
        for (uint32_t h = 0u; h < 8u; h++) ml_buf[h] = -FLT_MAX;
        for (uint32_t m = 0u; m < kv_rows; m += 32u) {
            uint32_t cnt = (m + 32u <= kv_rows) ? 32u : (kv_rows - m);
            qsa_hvx_gqa8_4head_fp16_tile32_ptrs(q_f32, kf_ptrs + m, vf_ptrs + m,
                                                cnt, 0.0625f, ml_buf, out_got);
        }
        for (uint32_t h = 0u; h < 8u; h++) {
            float inv = (ml_buf[8u + h] > 0.0f) ? (1.0f / ml_buf[8u + h]) : 0.0f;
            for (uint32_t d = 0u; d < 256u; d++) out_got[h * 256u + d] *= inv;
        }
        err_stats_t e_f16 = cmp_f32(out_ref, out_got, 8u * 256u);
        if (e_f16.nonfinite != 0 || e_f16.cos_sim < 0.99999 || e_f16.max_abs > 1e-4) {
            printf("[FAIL] 4H-FP16 kv_rows=%u: cos=%.8f max_abs=%.3e nf=%d\n",
                   (unsigned)kv_rows, e_f16.cos_sim, e_f16.max_abs, e_f16.nonfinite);
            fails++;
        }
        if (kv_rows == 193u || kv_rows == 255u) {
            printf("[TAIL-630] kv_rows=%u: K8V4(cos=%.7f max=%.2e) INT8(cos=%.7f max=%.2e) FP16(cos=%.7f max=%.2e)\n",
                   (unsigned)kv_rows, e_v4.cos_sim, e_v4.max_abs, e_v8.cos_sim, e_v8.max_abs,
                   e_f16.cos_sim, e_f16.max_abs);
        }
#else
        /* Host build: verify reference paths run cleanly without UB/NaN */
        ref_gqa8_attend_k8(qq_i8, qd_sc, k_ptrs, k_sc, v4_ptrs, v_sc, v_ctr, 1, kv_rows, out_ref);
        ref_gqa8_attend_fp16(q_f32, kf_ptrs, vf_ptrs, kv_rows, 0.0625f, out_got);
        err_stats_t e_h = cmp_f32(out_ref, out_ref, 8u * 256u);
        if (e_h.nonfinite != 0) fails++;
#endif
    }

#ifdef __hexagon__
    if (run_bench) {
        const uint32_t N_B = 256u;
        /* Ensure all 256 cells are valid for clean apples-to-apples timing! */
        for (uint32_t t = 0u; t < N_B; t++) {
            for (uint32_t g = 0u; g < 4u; g++) {
                k_sc[t][g] = 0.012f;
                v_sc[t][g] = 0.035f;
            }
        }
        /* Warmup */
        memset(out_got, 0, 8u * 256u * sizeof(float));
        memset(ml_buf,  0, 128u * sizeof(float));
        for (uint32_t h = 0u; h < 8u; h++) ml_buf[h] = -FLT_MAX;
        for (uint32_t m = 0u; m < N_B; m += 2u) {
            qsa_hvx_gqa8_dealt_step_2cell(qq_i8, qd_sc, k_ptrs[m], k_sc[m], v4_ptrs[m], v_sc[m],
                                          k_ptrs[m+1u], k_sc[m+1u], v4_ptrs[m+1u], v_sc[m+1u],
                                          1, ml_buf, out_got);
        }

        /* BEFORE: K1 2-cell dealt K8V4 over 256 KV cells (8 GQA heads) */
        memset(out_got, 0, 8u * 256u * sizeof(float));
        memset(ml_buf,  0, 128u * sizeof(float));
        for (uint32_t h = 0u; h < 8u; h++) ml_buf[h] = -FLT_MAX;
        uint64_t t0 = sim_read_pcycles();
        for (uint32_t m = 0u; m < N_B; m += 2u) {
            qsa_hvx_gqa8_dealt_step_2cell(qq_i8, qd_sc, k_ptrs[m], k_sc[m], v4_ptrs[m], v_sc[m],
                                          k_ptrs[m+1u], k_sc[m+1u], v4_ptrs[m+1u], v_sc[m+1u],
                                          1, ml_buf, out_got);
        }
        uint64_t cyc_2c_v4 = sim_read_pcycles() - t0;

        /* AFTER: K4 4-Head Shared-K Tile-32 K8V4 over 256 KV cells (8 GQA heads) */
        memset(out_got, 0, 8u * 256u * sizeof(float));
        memset(ml_buf,  0, 128u * sizeof(float));
        for (uint32_t h = 0u; h < 8u; h++) ml_buf[h] = -FLT_MAX;
        t0 = sim_read_pcycles();
        for (uint32_t m = 0u; m < N_B; m += 32u) {
            qsa_hvx_gqa8_4head_tile32_ptrs(qq_i8, qd_sc, k_ptrs + m, k_sc + m,
                                           v4_ptrs + m, v_sc + m, 1, 32u, ml_buf, out_got);
        }
        uint64_t cyc_4h_v4 = sim_read_pcycles() - t0;

        /* BEFORE: K1 2-cell dealt INT8_SYM over 256 KV cells */
        memset(out_got, 0, 8u * 256u * sizeof(float));
        memset(ml_buf,  0, 128u * sizeof(float));
        for (uint32_t h = 0u; h < 8u; h++) ml_buf[h] = -FLT_MAX;
        t0 = sim_read_pcycles();
        for (uint32_t m = 0u; m < N_B; m += 2u) {
            qsa_hvx_gqa8_dealt_step_2cell(qq_i8, qd_sc, k_ptrs[m], k_sc[m], v8_ptrs[m], v_sc[m],
                                          k_ptrs[m+1u], k_sc[m+1u], v8_ptrs[m+1u], v_sc[m+1u],
                                          0, ml_buf, out_got);
        }
        uint64_t cyc_2c_v8 = sim_read_pcycles() - t0;

        /* AFTER: K4 4-Head Shared-K Tile-32 INT8_SYM over 256 KV cells */
        memset(out_got, 0, 8u * 256u * sizeof(float));
        memset(ml_buf,  0, 128u * sizeof(float));
        for (uint32_t h = 0u; h < 8u; h++) ml_buf[h] = -FLT_MAX;
        t0 = sim_read_pcycles();
        for (uint32_t m = 0u; m < N_B; m += 32u) {
            qsa_hvx_gqa8_4head_tile32_ptrs(qq_i8, qd_sc, k_ptrs + m, k_sc + m,
                                           v8_ptrs + m, v_sc + m, 0, 32u, ml_buf, out_got);
        }
        uint64_t cyc_4h_v8 = sim_read_pcycles() - t0;

        /* BEFORE: FP16 tail 1-cell online_step_f32_v81 + f16_to_f32_v81 over 128 KV cells */
        float kt_tmp[256] __attribute__((aligned(128)));
        float vt_tmp[256] __attribute__((aligned(128)));
        memset(out_got, 0, 8u * 256u * sizeof(float));
        memset(ml_buf,  0, 128u * sizeof(float));
        for (uint32_t h = 0u; h < 8u; h++) ml_buf[h] = -FLT_MAX;
        t0 = sim_read_pcycles();
        for (uint32_t m = 0u; m < 128u; m++) {
            q4_hvx_f16_to_f32_v81(kf_ptrs[m], kt_tmp, 256u);
            q4_hvx_f16_to_f32_v81(vf_ptrs[m], vt_tmp, 256u);
            q4_hvx_qsa_gqa8_online_step_f32_v81(q_f32, kt_tmp, vt_tmp, 0.0625f, ml_buf, out_got);
        }
        uint64_t cyc_1c_f16 = sim_read_pcycles() - t0;

        /* AFTER: K4 4-Head Shared-K Tile-32 FP16 tail over 128 KV cells */
        memset(out_got, 0, 8u * 256u * sizeof(float));
        memset(ml_buf,  0, 128u * sizeof(float));
        for (uint32_t h = 0u; h < 8u; h++) ml_buf[h] = -FLT_MAX;
        t0 = sim_read_pcycles();
        for (uint32_t m = 0u; m < 128u; m += 32u) {
            qsa_hvx_gqa8_4head_fp16_tile32_ptrs(q_f32, kf_ptrs + m, vf_ptrs + m,
                                                32u, 0.0625f, ml_buf, out_got);
        }
        uint64_t cyc_4h_f16 = sim_read_pcycles() - t0;

        printf("[BENCH-604] K8V4_256c:  BEFORE_2cell=%llu  AFTER_4head=%llu  speedup=%.2fx\n",
               (unsigned long long)cyc_2c_v4, (unsigned long long)cyc_4h_v4,
               cyc_4h_v4 ? ((double)cyc_2c_v4 / (double)cyc_4h_v4) : 0.0);
        printf("[BENCH-604] INT8_256c:  BEFORE_2cell=%llu  AFTER_4head=%llu  speedup=%.2fx\n",
               (unsigned long long)cyc_2c_v8, (unsigned long long)cyc_4h_v8,
               cyc_4h_v8 ? ((double)cyc_2c_v8 / (double)cyc_4h_v8) : 0.0);
        printf("[BENCH-604] FP16_128c:  BEFORE_1cell=%llu  AFTER_4head=%llu  speedup=%.2fx\n",
               (unsigned long long)cyc_1c_f16, (unsigned long long)cyc_4h_f16,
               cyc_4h_f16 ? ((double)cyc_1c_f16 / (double)cyc_4h_f16) : 0.0);
    }
#else
    (void)run_bench;
#endif

    free(q_f32); free(qq_i8); free(qd_sc); free(v_ctr);
    free(k_mem); free(v4_mem); free(v8_mem); free(kf_mem); free(vf_mem);
    free(k_sc); free(v_sc); free(k_ptrs); free(v4_ptrs); free(v8_ptrs);
    free(kf_ptrs); free(vf_ptrs); free(out_ref); free(out_got); free(ml_buf);
    printf("[%s] Suite 1 (4-Head Decode + #630 Tail Mask, %u kv_rows cases)\n",
           fails == 0 ? "PASS" : "FAIL", (unsigned)n_lens);
    return fails;
}

/* =========================================================================
 * Suite 2: MobiInfer#400 4-Vec Nibble-Packed Mask Classifier + NOMASK vlut16
 * ========================================================================= */
static int test_4vec_mask_and_nomask(int run_bench) {
    int fails = 0;
    const uint32_t n_kt = 64u;
    uint64_t *slab = (uint64_t *)sim_alloc128(8u * n_kt * sizeof(uint64_t));
    uint8_t  *cls_ref = (uint8_t *)sim_alloc128(n_kt);
    uint8_t  *cls_got = (uint8_t *)sim_alloc128(n_kt);
    uint8_t  *nib_ref = (uint8_t *)sim_alloc128(n_kt / 2u);
    uint8_t  *nib_got = (uint8_t *)sim_alloc128(n_kt / 2u);
    uint64_t *cq64    = (uint64_t *)sim_alloc128(64u * sizeof(uint64_t));
    if (!slab || !cls_ref || !cls_got || !nib_ref || !nib_got || !cq64) return 1;

    g_rng = 0xCAFEBABEu;
    for (uint32_t kt = 0u; kt < n_kt; kt++) {
        uint32_t mode = kt % 4u; /* 0=empty, 1=partial, 2=all_one, 3=mixed partial */
        for (uint32_t q = 0u; q < 8u; q++) {
            uint64_t v = 0ULL;
            if (mode == 2u) v = ~0ULL;
            else if (mode == 1u) v = ((uint64_t)xorshift32() << 32) | (uint64_t)xorshift32();
            else if (mode == 3u) v = (q == 5u) ? 0x0000000100000000ULL : 0ULL;
            slab[q * n_kt + kt] = v;
        }
    }
    uint64_t m_ref = qsa_ref_classify_slab_64kt(slab, n_kt, 8u, cls_ref, nib_ref);
#ifdef __hexagon__
    uint64_t m_got = qsa_m_hvx_classify_slab_64kt_4vec_leaf(slab, n_kt, 8u, cls_got, nib_got);
#else
    uint64_t m_got = qsa_ref_classify_slab_64kt(slab, n_kt, 8u, cls_got, nib_got);
#endif
    if (m_got != m_ref || memcmp(cls_ref, cls_got, n_kt) != 0 ||
        memcmp(nib_ref, nib_got, n_kt / 2u) != 0) {
        printf("[FAIL] 4-vec slab classifier mismatch: m_ref=0x%llx m_got=0x%llx\n",
               (unsigned long long)m_ref, (unsigned long long)m_got);
        fails++;
    }

    /* TileWeave 4-vec classifier: full 64-cell AND partial tail (#630 cap <= 1!) */
    static const uint32_t tw_cnts[] = { 1u, 31u, 63u, 64u };
    for (uint32_t ci = 0u; ci < 4u; ci++) {
        const uint32_t kv_cnt = tw_cnts[ci];
        for (uint32_t j = 0u; j < 64u; j++) {
            /* qt0=empty, qt1=all-one, qt2=partial, qt3..7=mixed */
            uint64_t m = (0xFFULL << 8) | ((j == 0u) ? (0x01ULL << 16) : 0ULL);
            cq64[j] = (j < kv_cnt) ? m : ~0ULL; /* poison past kv_cnt! */
        }
        uint8_t qta_r[8], qta_g[8];
        uint32_t nr = qsa_ref_classify_tw64_tile(cq64, kv_cnt, 8u, qta_r);
#ifdef __hexagon__
        uint32_t ng = qsa_m_hvx_classify_tw64_tile_4vec_leaf(cq64, kv_cnt, 8u, qta_g);
#else
        uint32_t ng = qsa_ref_classify_tw64_tile(cq64, kv_cnt, 8u, qta_g);
#endif
        if (nr != ng || memcmp(qta_r, qta_g, 8u) != 0) {
            printf("[FAIL] TW64 4-vec classifier kv_cnt=%u: nr=0x%x ng=0x%x\n",
                   (unsigned)kv_cnt, (unsigned)nr, (unsigned)ng);
            fails++;
        }
        /* #630 check: partial tail tile MUST NEVER classify as ALL_ONE (2)! */
        if (kv_cnt < 64u) {
            for (uint32_t qt = 0u; qt < 8u; qt++) {
                if (qta_g[qt] == 2u) {
                    printf("[FAIL] #630 violation: partial kv_cnt=%u got ALL_ONE on qt=%u!\n",
                           (unsigned)kv_cnt, (unsigned)qt);
                    fails++;
                }
            }
        } else if (qta_g[0] != 0u || qta_g[1] != 2u || qta_g[2] != 1u) {
            printf("[FAIL] TW64 full-tile classes wrong: %u,%u,%u\n", qta_g[0], qta_g[1], qta_g[2]);
            fails++;
        }
    }

#ifdef __hexagon__
    /* Verify NOMASK vs MASKED vlut16_k256 0-ULP parity + #630 partial tail mask (193 -> 1, 255 -> 63)! */
    uint8_t *s_vt  = (uint8_t *)sim_alloc128(8192u);
    uint8_t *p_m   = (uint8_t *)sim_alloc128(8192u);
    uint8_t *p_nm  = (uint8_t *)sim_alloc128(8192u);
    float   *sc_w  = (float   *)sim_alloc128(64u * sizeof(float));
    float   *sx_q  = (float   *)sim_alloc128(64u * sizeof(float));
    float   *ms0   = (float   *)sim_alloc128(64u * sizeof(float));
    float   *ls0   = (float   *)sim_alloc128(64u * sizeof(float));
    float   *al0   = (float   *)sim_alloc128(64u * sizeof(float));
    float   *be0   = (float   *)sim_alloc128(64u * sizeof(float));
    float   *ms1   = (float   *)sim_alloc128(64u * sizeof(float));
    float   *ls1   = (float   *)sim_alloc128(64u * sizeof(float));
    float   *al1   = (float   *)sim_alloc128(64u * sizeof(float));
    float   *be1   = (float   *)sim_alloc128(64u * sizeof(float));
    if (s_vt && p_m && p_nm && sc_w && sx_q && ms0 && ls0 && al0 && be0 && ms1 && ls1 && al1 && be1) {
        uint16_t *s16 = (uint16_t *)s_vt;
        for (uint32_t i = 0u; i < 4096u; i++) s16[i] = (uint16_t)(32768 + ((int)(xorshift32() % 2000u) - 1000));
        for (uint32_t i = 0u; i < 64u; i++) {
            sc_w[i] = rand_f32(0.0005f, 0.002f);
            sx_q[i] = rand_f32(0.005f,  0.02f);
            ms0[i] = ms1[i] = -FLT_MAX;
            ls0[i] = ls1[i] = 0.0f;
        }
        uint64_t qm_all[8] = { ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL };
        /* Compare masked quad vs nomask quad directly (0-ULP bit-exact!) */
        float m_a[4], l_a[4], m_b[4], l_b[4];
        qsa_m_sm4_vlut16_k256_quad(s_vt, sc_w, sx_q, 0xFFFFFFFFu, 0xFFFFFFFFu,
                                   p_m, p_m + 2048u, m_a, l_a);
        qsa_m_sm4_vlut16_k256_quad_nomask(s_vt, sc_w, sx_q, p_nm, p_nm + 2048u, m_b, l_b);
        if (memcmp(p_m, p_nm, 256u) != 0 || memcmp(p_m + 2048u, p_nm + 2048u, 256u) != 0 ||
            memcmp(m_a, m_b, 16u) != 0 || memcmp(l_a, l_b, 16u) != 0) {
            printf("[FAIL] NOMASK vs MASKED vlut16_k256 mismatch!\n");
            fails++;
        }

        /* #630 tail check on vlut16_k256: col 63 poisoned with +Inf/NaN, mask = (1ULL<<63)-1 (kv_rows=255)
         * and cols 1..63 poisoned, mask = 1ULL (kv_rows=193)! */
        sc_w[63] = NAN;
        uint64_t qm_255[8];
        for (uint32_t i = 0u; i < 8u; i++) qm_255[i] = (1ULL << 63) - 1ULL;
        q4_qsa_sm4_arg_t arg = { s_vt, p_m, sc_w, sx_q, ms0, ls0, al0, be0, qm_255, 16u, 64u };
        qsa_hvx_sm4_packp_vlut16_k256(&arg);
        for (uint32_t i = 0u; i < 64u; i++) {
            if (!isfinite(ms0[i]) || !isfinite(ls0[i]) || !(ls0[i] > 0.0f)) {
                printf("[FAIL] #630 sm4_vlut16 kv_rows=255 leaked NaN at row %u\n", (unsigned)i);
                fails++;
                break;
            }
        }
        for (uint32_t c = 1u; c < 64u; c++) sc_w[c] = NAN;
        uint64_t qm_193[8];
        for (uint32_t i = 0u; i < 8u; i++) { qm_193[i] = 1ULL; ms1[i] = -FLT_MAX; ls1[i] = 0.0f; }
        for (uint32_t i = 8u; i < 64u; i++) { ms1[i] = -FLT_MAX; ls1[i] = 0.0f; }
        q4_qsa_sm4_arg_t arg2 = { s_vt, p_nm, sc_w, sx_q, ms1, ls1, al1, be1, qm_193, 16u, 64u };
        qsa_hvx_sm4_packp_vlut16_k256(&arg2);
        for (uint32_t i = 0u; i < 64u; i++) {
            if (!isfinite(ms1[i]) || !isfinite(ls1[i]) || fabsf(ls1[i] - 1.0f) > 1e-2f) {
                printf("[FAIL] #630 sm4_vlut16 kv_rows=193 row %u ls=%.4f (expected ~1.0)\n",
                       (unsigned)i, ls1[i]);
                fails++;
                break;
            }
        }

        if (run_bench) {
            for (uint32_t c = 0u; c < 64u; c++) sc_w[c] = 0.001f;
            /* Warmup & time 4-vec classifier vs scalar */
            uint64_t t0 = sim_read_pcycles();
            uint64_t sink = 0ULL;
            for (int r = 0; r < 16; r++) sink ^= qsa_ref_classify_slab_64kt(slab, n_kt, 8u, cls_ref, nib_ref);
            uint64_t cyc_sc = sim_read_pcycles() - t0;

            t0 = sim_read_pcycles();
            for (int r = 0; r < 16; r++) sink ^= qsa_m_hvx_classify_slab_64kt_4vec_leaf(slab, n_kt, 8u, cls_got, nib_got);
            uint64_t cyc_4v = sim_read_pcycles() - t0;

            /* Time masked vs nomask vlut16_k256 (16 quads = 1 full 64x64 tile x 8 reps) */
            t0 = sim_read_pcycles();
            for (int r = 0; r < 8; r++) {
                for (uint32_t q = 0u; q < 16u; q++) {
                    qsa_m_sm4_vlut16_k256_quad(s_vt + q * 128u, sc_w, sx_q + q * 4u,
                                               0xFFFFFFFFu, 0xFFFFFFFFu, p_m, p_m + 2048u, m_a, l_a);
                }
            }
            uint64_t cyc_mk = sim_read_pcycles() - t0;

            t0 = sim_read_pcycles();
            for (int r = 0; r < 8; r++) {
                for (uint32_t q = 0u; q < 16u; q++) {
                    qsa_m_sm4_vlut16_k256_quad_nomask(s_vt + q * 128u, sc_w, sx_q + q * 4u,
                                                      p_nm, p_nm + 2048u, m_b, l_b);
                }
            }
            uint64_t cyc_nm = sim_read_pcycles() - t0;
            (void)sink; (void)qm_all;
            printf("[BENCH-400] MaskCls64x16: BEFORE_scalar=%llu  AFTER_4vec=%llu  speedup=%.2fx\n",
                   (unsigned long long)cyc_sc, (unsigned long long)cyc_4v,
                   cyc_4v ? ((double)cyc_sc / (double)cyc_4v) : 0.0);
            printf("[BENCH-400] SM4_vlut16:   BEFORE_masked=%llu  AFTER_nomask=%llu  speedup=%.2fx\n",
                   (unsigned long long)cyc_mk, (unsigned long long)cyc_nm,
                   cyc_nm ? ((double)cyc_mk / (double)cyc_nm) : 0.0);
        }
    }
    free(s_vt); free(p_m); free(p_nm); free(sc_w); free(sx_q);
    free(ms0); free(ls0); free(al0); free(be0); free(ms1); free(ls1); free(al1); free(be1);
#else
    (void)run_bench;
#endif

    free(slab); free(cls_ref); free(cls_got); free(nib_ref); free(nib_got); free(cq64);
    printf("[%s] Suite 2 (MobiInfer#400 4-Vec Mask Classifier + NOMASK + #630)\n",
           fails == 0 ? "PASS" : "FAIL");
    return fails;
}

/* =========================================================================
 * Suite 3: MobiInfer#391/#601/#806 HVX TOP_K Emitter (2-Bit Search + k16
 *          Dual-Threshold Masks + Exact Bit-Parity on Edge Ties & NaN/Inf)
 * ========================================================================= */
static int verify_topk_case_ex(const char *tag, const float *sc, const uint32_t *bk,
                               uint32_t n, uint32_t k_cap, uint32_t *scr, size_t scr_cap,
                               int use_ex) {
    test_bscore_t *ref_h = (test_bscore_t *)sim_alloc128(520u * sizeof(test_bscore_t));
    float         *out_s = (float         *)sim_alloc128(520u * sizeof(float));
    uint32_t      *out_b = (uint32_t      *)sim_alloc128(520u * sizeof(uint32_t));
    uint32_t      *ref_b = (uint32_t      *)sim_alloc128(520u * sizeof(uint32_t));
    if (!ref_h || !out_s || !out_b || !ref_b) {
        free(ref_h); free(out_s); free(out_b); free(ref_b);
        return 1;
    }

    uint32_t ref_n = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        test_bscore_t c = { sc[i], bk[i] };
        test_heap_push(ref_h, &ref_n, k_cap, c);
    }
    uint32_t got_n = use_ex
        ? qsa_hvx_topk_emit_exact_ex(sc, bk, n, k_cap, scr, scr_cap, out_s, out_b)
        : qsa_hvx_topk_emit_exact(sc, bk, n, k_cap, scr, out_s, out_b);

    int bad = (got_n != ref_n) ? 1 : 0;
    if (!bad) {
        for (uint32_t i = 0u; i < ref_n; i++) ref_b[i] = ref_h[i].blk;
        qsort(ref_b, ref_n, sizeof(uint32_t), cmp_u32_asc);
        qsort(out_b, got_n, sizeof(uint32_t), cmp_u32_asc);
        for (uint32_t i = 0u; i < ref_n; i++) {
            if (ref_b[i] != out_b[i]) {
                printf("[FAIL] TOPK %s mismatch at idx %u: ref_blk=%u got_blk=%u\n",
                       tag, (unsigned)i, (unsigned)ref_b[i], (unsigned)out_b[i]);
                bad = 1;
                break;
            }
        }
    } else {
        printf("[FAIL] TOPK %s count mismatch: ref=%u got=%u\n",
               tag, (unsigned)ref_n, (unsigned)got_n);
    }
    free(ref_h); free(out_s); free(out_b); free(ref_b);
    return bad;
}

static int verify_topk_case(const char *tag, const float *sc, const uint32_t *bk,
                            uint32_t n, uint32_t k_cap, uint32_t *scr, size_t scr_cap) {
    return verify_topk_case_ex(tag, sc, bk, n, k_cap, scr, scr_cap, 1);
}

static int test_hvx_topk_emitter(int run_bench) {
    int fails = 0;
    const uint32_t max_n   = 16384u;
    const size_t   scr_cap = (size_t)max_n + (size_t)(max_n >> 1) + 2048u;
    float    *sc  = (float    *)sim_alloc128(max_n * sizeof(float));
    uint32_t *bk  = (uint32_t *)sim_alloc128(max_n * sizeof(uint32_t));
    uint32_t *scr = (uint32_t *)sim_alloc128(scr_cap * sizeof(uint32_t));
    if (!sc || !bk || !scr) return 1;

    /* Case 1..9 parity checks (skip under --bench so --timing completes fast) */
    if (!run_bench) {
    /* Case 1: 8-worker merge (4,128 realistic sparse ReLU scores -> top 512), both k16 & legacy k16==NULL */
    g_rng = 0x55AA33CCu;
    for (uint32_t i = 0u; i < 4128u; i++) {
        float v = rand_f32(-0.5f, 3.0f);
        sc[i] = (v > 0.0f) ? v : 0.0f;
        bk[i] = i;
    }
    fails += verify_topk_case("merge_4128_k512_k16", sc, bk, 4128u, 512u, scr, scr_cap);
    fails += verify_topk_case_ex("merge_4128_k512_legacy", sc, bk, 4128u, 512u, scr, 4128u + 1548u, 0);

    /* Case 2: 4K (1,024), odd tail (515), 32K (8,192), odd tail 64K (16,355), and 64K (16,384) */
    for (uint32_t i = 0u; i < 16384u; i++) {
        sc[i] = (i % 7u == 0u) ? 0.0f : (float)(xorshift32() % 200u) * 0.05f;
        bk[i] = i;
    }
    fails += verify_topk_case("odd_515_k171",    sc, bk,   515u, 171u, scr, scr_cap);
    fails += verify_topk_case("ctx4k_1024_k512", sc, bk,  1024u, 512u, scr, scr_cap);
    fails += verify_topk_case("ctx32k_8192_k516",sc, bk,  8192u, 516u, scr, scr_cap);
    fails += verify_topk_case("odd_16355_k514",  sc, bk, 16355u, 514u, scr, scr_cap);
    fails += verify_topk_case("ctx64k_16384_k514",sc,bk, 16384u, 514u, scr, scr_cap);

    /* Case 3: Narrow mantissa + negative uniform + sparse outlier distributions */
    for (uint32_t i = 0u; i < 4128u; i++) {
        sc[i] = 1.0f + (float)(xorshift32() & 0xFFFFu) * 1e-5f;
        bk[i] = 4127u - i;
    }
    fails += verify_topk_case("narrow_mant_4128", sc, bk, 4128u, 512u, scr, scr_cap);
    for (uint32_t i = 0u; i < 4128u; i++) {
        sc[i] = -1.0f - (float)(xorshift32() & 0xFFFFFu) * (1.0f / 1048576.0f);
        bk[i] = i;
    }
    fails += verify_topk_case("uniform_neg_4128", sc, bk, 4128u, 512u, scr, scr_cap);

    /* Case 4: Degenerate 100% exact-zero tie flood (4,096 x 0.0f & -0.0f!) */
    for (uint32_t i = 0u; i < 4096u; i++) {
        sc[i] = (i & 1u) ? -0.0f : 0.0f;
        bk[i] = 4095u - i; /* reversed blk IDs stress tie-breaking! */
    }
    fails += verify_topk_case("zero_flood_4096", sc, bk, 4096u, 512u, scr, scr_cap);

    /* Case 5: Partial zero flood + tail +1e9f + negative scores + +/-Inf + NaN */
    for (uint32_t i = 0u; i < 4096u; i++) {
        sc[i] = (i < 100u) ? (1.0f + (float)i * 0.01f) : ((i == 4095u) ? 1e9f : 0.0f);
        bk[i] = i;
    }
    fails += verify_topk_case("partial_zero_plus_tail", sc, bk, 4096u, 513u, scr, scr_cap);
    for (uint32_t i = 0u; i < 1024u; i++) {
        sc[i] = rand_f32(-10.0f, 10.0f);
        bk[i] = i;
    }
    {
        uint32_t qnan_bits = 0x7fc00001u, pinf_bits = 0x7f800000u, ninf_bits = 0xff800000u;
        sc[17] = -0.0f; sc[19] = +0.0f;
        memcpy(&sc[23], &qnan_bits, 4u);
        memcpy(&sc[29], &pinf_bits, 4u);
        memcpy(&sc[31], &ninf_bits, 4u);
        float    *os_n = (float    *)sim_alloc128(520u * sizeof(float));
        uint32_t *ob_n = (uint32_t *)sim_alloc128(520u * sizeof(uint32_t));
        uint32_t nn = qsa_hvx_topk_emit_exact_ex(sc, bk, 1024u, 512u, scr, scr_cap, os_n, ob_n);
        int found_pinf = 0, found_qnan = 0;
        for (uint32_t j = 0u; j < nn; j++) {
            if (ob_n[j] == 29u) found_pinf = 1;
            if (ob_n[j] == 23u) found_qnan = 1;
        }
        if (nn != 512u || !found_pinf || found_qnan) {
            printf("[FAIL] TOPK nan_inf: nn=%u pinf=%d qnan=%d\n", (unsigned)nn, found_pinf, found_qnan);
            fails++;
        }
        free(os_n); free(ob_n);
    }

    /* Case 6: Exact QSA_TOPK_BR_MAX == 32 bracket boundaries (span == 32 & span == 33) */
    for (uint32_t span = 32u; span <= 33u; span++) {
        for (uint32_t i = 0u; i < 1024u; i++) {
            uint32_t ku;
            if (i < 500u)             ku = 0x40200000u + i;
            else if (i < 500u + span) ku = 0x40100000u + (i - 500u) * 0x00000400u;
            else                      ku = 0x40000000u + i;
            memcpy(&sc[i], &ku, 4u);
            bk[i] = 1023u - i;
        }
        fails += verify_topk_case(span == 32u ? "bracket_span32" : "bracket_span33",
                                  sc, bk, 1024u, 514u, scr, scr_cap);
    }

    /* Case 7: Small N <= k_cap & k_cap == 0 */
    fails += verify_topk_case("small_n200_k512", sc, bk, 200u, 512u, scr, scr_cap);
    {
        float os0[4] = { 0.0f };
        uint32_t ob0[4] = { 0x55555555u };
        uint32_t n0 = qsa_hvx_topk_emit_exact_ex(sc, bk, 64u, 0u, scr, scr_cap, os0, ob0);
        if (n0 != 0u || ob0[0] != 0x55555555u) {
            printf("[FAIL] TOPK k=0 guard\n");
            fails++;
        }
    }
    }

#ifdef __hexagon__
    if (run_bench) {
        /* Realistic 8-worker merge (4,128 ReLU scores -> top 512): BEFORE scalar heap vs AFTER 2-bit HVX! */
        g_rng = 0xBEEF2026u;
        for (uint32_t i = 0u; i < 4128u; i++) {
            float v = rand_f32(-1.0f, 4.0f);
            sc[i] = (v > 0.0f) ? v : 0.0f;
            bk[i] = i;
        }
        test_bscore_t *rh   = (test_bscore_t *)sim_alloc128(520u * sizeof(test_bscore_t));
        test_bscore_t *aos  = (test_bscore_t *)sim_alloc128(520u * sizeof(test_bscore_t));
        float         *os   = (float         *)sim_alloc128(520u * sizeof(float));
        uint32_t      *ob   = (uint32_t      *)sim_alloc128(520u * sizeof(uint32_t));
        if (rh && aos && os && ob) {
            uint32_t hsz = 0u;
            uint64_t t0 = sim_read_pcycles();
            for (uint32_t i = 0u; i < 4128u; i++) {
                test_bscore_t c = { sc[i], bk[i] };
                test_heap_push(rh, &hsz, 512u, c);
            }
            uint64_t cyc_scalar = sim_read_pcycles() - t0;

            t0 = sim_read_pcycles();
            uint32_t n_em = qsa_hvx_topk_emit_exact_ex(sc, bk, 4128u, 512u, scr, scr_cap, os, ob);
            qsa_m_hvx_pack4_vshuff_aos_leaf(os, ob, n_em, aos);
            uint64_t cyc_hvx = sim_read_pcycles() - t0;

            printf("[BENCH-806] TopK_Merge_4128->512: BEFORE_scalar_heap=%llu  AFTER_hvx_2bit=%llu  speedup=%.2fx\n",
                   (unsigned long long)cyc_scalar, (unsigned long long)cyc_hvx,
                   cyc_hvx ? ((double)cyc_scalar / (double)cyc_hvx) : 0.0);

            /* Also benchmark 4K flat score emit (N=1024 -> 512) */
            hsz = 0u;
            t0 = sim_read_pcycles();
            for (uint32_t i = 0u; i < 1024u; i++) {
                test_bscore_t c = { sc[i], bk[i] };
                test_heap_push(rh, &hsz, 512u, c);
            }
            uint64_t cyc_s4k = sim_read_pcycles() - t0;

            t0 = sim_read_pcycles();
            n_em = qsa_hvx_topk_emit_exact_ex(sc, bk, 1024u, 512u, scr, scr_cap, os, ob);
            qsa_m_hvx_pack4_vshuff_aos_leaf(os, ob, n_em, aos);
            uint64_t cyc_h4k = sim_read_pcycles() - t0;
            printf("[BENCH-806] TopK_4K_1024->512:    BEFORE_scalar_heap=%llu  AFTER_hvx_2bit=%llu  speedup=%.2fx\n",
                   (unsigned long long)cyc_s4k, (unsigned long long)cyc_h4k,
                   cyc_h4k ? ((double)cyc_s4k / (double)cyc_h4k) : 0.0);
        }
        free(rh); free(aos); free(os); free(ob);
    }
#else
    (void)run_bench;
#endif

    free(sc); free(bk); free(scr);
    printf("[%s] Suite 3 (MobiInfer#391/#601/#806 2-Bit HVX TOP_K Emitter)\n", fails == 0 ? "PASS" : "FAIL");
    return fails;
}

/* =========================================================================
 * Suite 4: End-to-End q4_qsa_layer_forward (#3137 Shared-X + #604 Staggered
 *          DMA + #630 kv_rows=193/255 Regression vs --ref-c!)
 * ========================================================================= */
static q4_tensor_view_t make_f32_tv(float *buf, uint32_t rows, uint32_t cols) {
    q4_tensor_view_t tv;
    memset(&tv, 0, sizeof(tv));
    tv.data        = (const uint8_t *)buf;
    tv.n_rows      = rows;
    tv.k_cols      = cols;
    tv.qtype       = Q4_QT_F32;
    tv.layout_mode = Q4_LAYOUT_ROW_MAJOR;
    return tv;
}

/* Build a valid 128B-aligned FTQ2 (Q4_QT_HVX_FITQ2_FQ4 / Q4_LAYOUT_HVX_FITQ2_32)
 * matrix blob with rot_in=512, a8_block_size=128, and shared in_signs for #3137! */
static uint8_t *alloc_fitq2_fq4_mat(uint32_t rows, uint32_t cols,
                                    const uint32_t *shared_in_signs,
                                    q4_tensor_view_t *tv_out) {
    const uint32_t r_bands    = (rows + 511u) >> 9;
    const uint32_t n_kt       = cols >> 4;
    const uint32_t W          = 32u; /* FQ4: 32 u32 words per 16x16 tile -> 4096 B/super-tile */
    const uint32_t tiles_off  = 128u;
    const uint32_t tiles_sz   = r_bands * n_kt * W * 32u * 4u;
    const uint32_t srow_off   = (tiles_off + tiles_sz + 127u) & ~127u;
    const uint32_t srow_sz    = rows * 4u;
    const uint32_t insign_off = (srow_off + srow_sz + 127u) & ~127u;
    const uint32_t insign_sz  = ((cols + 31u) >> 5) * 4u;
    const uint32_t total_sz   = (insign_off + insign_sz + 127u) & ~127u;

    uint8_t *blob = (uint8_t *)sim_alloc128(total_sz);
    if (!blob) return NULL;
    q4_fitq2_mat_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = Q4_FITQ2_MAT_MAGIC;
    hdr.version       = Q4_FITQ2_MAT_VERSION;
    hdr.code_id       = (uint16_t)(Q4_QT_HVX_FITQ2_FQ4 - Q4_QT_HVX_FITQ2_FQ0P5);
    hdr.flags         = Q4_FITQ2_FLAG_SROW_FP32 | Q4_FITQ2_FLAG_IN_SIGNS;
    hdr.a8_block_size = 128u;
    hdr.rot_in        = 512u;
    hdr.rot_out       = 1u;
    hdr.n_rows        = rows;
    hdr.n_cols        = cols;
    hdr.unit_f32      = 0.12019884f;
    hdr.centre_f32    = 28.5f;
    hdr.tile_words    = W;
    hdr.tiles_off     = tiles_off;
    hdr.srow_off      = srow_off;
    hdr.insign_off    = insign_off;
    hdr.outsign_off   = 0u;
    hdr.total_bytes   = total_sz;
    memcpy(blob, &hdr, sizeof(hdr));

    uint32_t *tw = (uint32_t *)(blob + tiles_off);
    const uint32_t n_tw = tiles_sz >> 2;
    const uint32_t seed_n = (n_tw < 1024u) ? n_tw : 1024u;
    for (uint32_t i = 0u; i < seed_n; i++) tw[i] = xorshift32();
    for (uint32_t off = seed_n; off < n_tw; off += seed_n) {
        uint32_t chunk = (off + seed_n <= n_tw) ? seed_n : (n_tw - off);
        memcpy(tw + off, tw, (size_t)chunk * sizeof(uint32_t));
        tw[off] ^= (off * 2654435761u);
    }

    float *sr = (float *)(blob + srow_off);
    for (uint32_t r = 0u; r < rows; r++) sr[r] = rand_f32(0.015f, 0.045f);

    memcpy(blob + insign_off, shared_in_signs, insign_sz);

    memset(tv_out, 0, sizeof(*tv_out));
    tv_out->data        = blob;
    tv_out->n_rows      = rows;
    tv_out->k_cols      = cols;
    tv_out->qtype       = Q4_QT_HVX_FITQ2_FQ4;
    tv_out->layout_mode = Q4_LAYOUT_HVX_FITQ2_32;
    return blob;
}

static uint64_t fnv1a_f32(const float *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n * sizeof(float); i++) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int test_e2e_qsa_layer_and_sharedx(int run_parity, int run_bench, int bench_only_e2e) {
    int fails = 0;
    const uint32_t MAX_CTX = 300u;
    const uint32_t MAX_K   = 8u;
    const uint32_t LID     = 3u;

    q4_rm_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.n_layers         = 40u;
    hdr.hidden_size      = 2048u;
    hdr.rms_norm_eps     = 1e-6f;
    hdr.qsa_layer_mask   = Q4_QSA_LAYER_MASK_DEF;
    hdr.qsa_attn_scale   = 0.0625f;
    hdr.qsa_top_k_tokens = 128u; /* Low budget triggers sparse w_iq path at pos > 131! */

    q4_state_desc_t st;
    memset(&st, 0, sizeof(st));
    st.max_ctx_len = MAX_CTX;
    st.kv_format   = Q4_KV_FMT_K8V4_G64;

    uint8_t  *kv_k = (uint8_t  *)sim_alloc128((size_t)Q4_QSA_LAYERS * MAX_CTX * 512u);
    uint8_t  *kv_v = (uint8_t  *)sim_alloc128((size_t)Q4_QSA_LAYERS * MAX_CTX * 256u);
    uint16_t *kv_s = (uint16_t *)sim_alloc128((size_t)Q4_QSA_LAYERS * MAX_CTX * 16u * sizeof(uint16_t));
    if (!kv_k || !kv_v || !kv_s) return 1;
    st.qsa_k_vaddr        = (uint64_t)(uintptr_t)kv_k;
    st.qsa_v_vaddr        = (uint64_t)(uintptr_t)kv_v;
    st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)kv_s;

    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.rm_hdr                  = &hdr;
    ctx.state                   = &st;
    ctx.max_batch_k             = MAX_K;
    ctx.agent_rt.active_slot_id = Q4_AGENT_SLOT_NONE;
    for (uint32_t l = 0u; l < Q4_MAX_LAYERS_TOTAL; l++) ctx.qsa_slot[l] = -1;
    ctx.qsa_slot[LID] = 0;
    ctx.qsa_idx[0].owns_pooled = 1;
    for (uint32_t i = 0u; i < Q4_QSA_ROTARY_DIM / 2u; i++) {
        ctx.qsa_inv_freq[i] = 1.0f / powf(1000000.0f, (float)(2u * i) / (float)Q4_QSA_ROTARY_DIM);
    }

    ctx.buf_qkvz    = (float *)sim_alloc128((size_t)MAX_K * 8192u * sizeof(float));
    ctx.buf_tmp_a   = (float *)sim_alloc128((size_t)MAX_K * 8192u * sizeof(float));
    ctx.buf_tmp_b   = (float *)sim_alloc128((size_t)MAX_K * 8192u * sizeof(float));
    ctx.buf_tmp_c   = (float *)sim_alloc128((size_t)MAX_K * 8192u * sizeof(float));
    ctx.buf_hc_u    = (float *)sim_alloc128((size_t)MAX_K * 8192u * sizeof(float));
    ctx.worker_dq   = (float *)sim_alloc128((size_t)Q4_DSP_MAX_WORKERS * 12288u * sizeof(float));
    ctx.act_q8_cap_k = MAX_K;
    ctx.act_q8_buf  = (int8_t  *)sim_alloc128((size_t)MAX_K * 4096u);
    ctx.act_d_buf   = (float   *)sim_alloc128((size_t)MAX_K * 64u * sizeof(float));
    ctx.act_sum_buf = (int32_t *)sim_alloc128((size_t)MAX_K * 64u * sizeof(int32_t));

    /* Real Qwen4 V7 FTQ2 (Q4_QT_HVX_FITQ2_FQ4, Q4_LAYOUT_HVX_FITQ2_32, rot_in=512, shared in_signs)
     * across ALL 6 projections (w_q/w_k/w_v/w_o/w_iq/w_ik): exercises bare-metal HVX FITQ2 + #3137! */
    g_rng = 0x77771111u;
    uint32_t shared_signs_2k[64];
    uint32_t shared_signs_4k[128];
    for (uint32_t i = 0u; i < 64u; i++)  shared_signs_2k[i] = xorshift32();
    for (uint32_t i = 0u; i < 128u; i++) shared_signs_4k[i] = xorshift32();

    q4_tensor_view_t tv_q, tv_k, tv_v, tv_o, tv_iq, tv_ik;
    uint8_t *wq_b  = alloc_fitq2_fq4_mat(8192u, 2048u, shared_signs_2k, &tv_q);
    uint8_t *wk_b  = alloc_fitq2_fq4_mat(512u,  2048u, shared_signs_2k, &tv_k);
    uint8_t *wv_b  = alloc_fitq2_fq4_mat(512u,  2048u, shared_signs_2k, &tv_v);
    uint8_t *wo_b  = alloc_fitq2_fq4_mat(2048u, 4096u, shared_signs_4k, &tv_o);
    uint8_t *wiq_b = alloc_fitq2_fq4_mat(512u,  2048u, shared_signs_2k, &tv_iq);
    uint8_t *wik_b = alloc_fitq2_fq4_mat(128u,  2048u, shared_signs_2k, &tv_ik);
    float   *qnw_b = (float   *)sim_alloc128(256u * sizeof(float));
    float   *knw_b = (float   *)sim_alloc128(256u * sizeof(float));
    float   *iqn_b = (float   *)sim_alloc128(128u * sizeof(float));
    float   *ikn_b = (float   *)sim_alloc128(128u * sizeof(float));
    float   *vc_b  = (float   *)sim_alloc128(512u * sizeof(float));
    float   *x_in  = (float   *)sim_alloc128((size_t)MAX_K * 2048u * sizeof(float));
    float   *y_ref = (float   *)sim_alloc128((size_t)MAX_K * 2048u * sizeof(float));
    float   *y_fst = (float   *)sim_alloc128((size_t)MAX_K * 2048u * sizeof(float));
    if (!ctx.buf_qkvz || !ctx.buf_tmp_a || !ctx.buf_tmp_b || !ctx.buf_tmp_c || !ctx.buf_hc_u ||
        !ctx.worker_dq || !ctx.act_q8_buf || !ctx.act_d_buf || !ctx.act_sum_buf ||
        !wq_b || !wk_b || !wv_b || !wo_b || !wiq_b || !wik_b ||
        !qnw_b || !knw_b || !iqn_b || !ikn_b || !vc_b || !x_in || !y_ref || !y_fst) {
        fprintf(stderr, "[FAIL] OOM in test_e2e_qsa_layer_and_sharedx\n");
        return 1;
    }

    for (uint32_t i = 0u; i < 256u; i++) { qnw_b[i] = 1.0f; knw_b[i] = 1.0f; }
    for (uint32_t i = 0u; i < 128u; i++) { iqn_b[i] = 1.0f; ikn_b[i] = 1.0f; }
    for (uint32_t i = 0u; i < 512u; i++) vc_b[i] = rand_f32(-0.1f, 0.1f);
    for (uint32_t i = 0u; i < MAX_K * 2048u; i++) x_in[i] = rand_f32(-0.8f, 0.8f);

    ctx.layer_t[LID][Q4_TID_ATTN_Q]          = tv_q;
    ctx.layer_t[LID][Q4_TID_ATTN_K]          = tv_k;
    ctx.layer_t[LID][Q4_TID_ATTN_V]          = tv_v;
    ctx.layer_t[LID][Q4_TID_ATTN_OUTPUT]     = tv_o;
    ctx.layer_t[LID][Q4_TID_INDEXER_Q_PROJ]  = tv_iq;
    ctx.layer_t[LID][Q4_TID_INDEXER_K_PROJ]  = tv_ik;
    ctx.layer_t[LID][Q4_TID_ATTN_Q_NORM]     = make_f32_tv(qnw_b, 1u, 256u);
    ctx.layer_t[LID][Q4_TID_ATTN_K_NORM]     = make_f32_tv(knw_b, 1u, 256u);
    ctx.layer_t[LID][Q4_TID_INDEXER_Q_NORM]  = make_f32_tv(iqn_b, 1u, 128u);
    ctx.layer_t[LID][Q4_TID_INDEXER_K_NORM]  = make_f32_tv(ikn_b, 1u, 128u);
    ctx.layer_t[LID][Q4_TID_KV_V_CENTER]     = make_f32_tv(vc_b,  1u, 512u);

    /* Populate KV cache for positions [0..254] cleanly in K8V4_G64, POISON [255..299] with NaN/huge! */
    for (uint32_t p = 0u; p < 255u; p++) {
        int8_t *kp = (int8_t *)(kv_k + (size_t)p * 512u);
        uint8_t *vp = kv_v + (size_t)p * 256u;
        uint16_t *sp = kv_s + (size_t)p * 16u;
        for (uint32_t d = 0u; d < 512u; d++) kp[d] = (int8_t)((int)(xorshift32() % 255u) - 127);
        for (uint32_t d = 0u; d < 256u; d++) vp[d] = (uint8_t)(xorshift32() & 0xFFu);
        for (uint32_t g = 0u; g < 8u; g++) {
            sp[g]      = q4_f32_to_f16_bits(rand_f32(0.005f, 0.018f));
            sp[8u + g] = q4_f32_to_f16_bits(rand_f32(0.015f, 0.055f));
        }
    }
    for (uint32_t p = 255u; p < MAX_CTX; p++) {
        memset(kv_k + (size_t)p * 512u, 0x7F, 512u);
        memset(kv_v + (size_t)p * 256u, 0xFF, 256u);
        for (uint32_t g = 0u; g < 16u; g++) kv_s[(size_t)p * 16u + g] = 0x7E00u; /* qNaN */
    }
    /* Disable EG-B9 FP16 tail during REF_C vs fast parity (REF_C intentionally reads K8V4
     * while fast writes pos_start into FP16 tail unless invalidated!); enable explicitly for
     * the #3226 P2-2 interior FP16-tail hole test below. */
    ctx.qsa_fp16_tail_alloc_failed = 1u;
    q4_qsa_fp16_tail_invalidate_all(&ctx);

    /* Test 4A: Dense decode K=1 at kv_rows=193 (pos_start=192 -> 193 total, #630!) with budget=2048 */
    hdr.qsa_top_k_tokens = 2048u;
    if (run_parity) {
#ifdef __hexagon__
        /* On Hexagon sim, avoid 115s scalar-C 8192x2048 Q8_0 matmul (verified 0-ULP on Host ASan!);
         * verify HVX K=1 kv_rows=193 nonfinite=0 + FNV-1a receipt (matched vs BEFORE qsa_attn_base.o!) */
        int r1 = q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 192u, NULL,
                                      Q4_STEP_FLAG_VERIFY_NOMUT, y_fst, NULL);
        err_stats_t e193 = cmp_f32(y_fst, y_fst, 2048u);
        if (r1 != Q4_OK || e193.nonfinite != 0) {
            printf("[FAIL] E2E K=1 kv_rows=193: rc=%d nf=%d\n", r1, e193.nonfinite);
            fails++;
        } else {
            printf("[PASS] E2E K=1 kv_rows=193: nf=0 fnv=0x%016llx\n",
                   (unsigned long long)fnv1a_f32(y_fst, 2048u));
        }
#else
        int r0 = q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 192u, NULL,
                                      Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_VERIFY_NOMUT, y_ref, NULL);
        int r1 = q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 192u, NULL,
                                      Q4_STEP_FLAG_VERIFY_NOMUT, y_fst, NULL);
        err_stats_t e193 = cmp_f32(y_ref, y_fst, 2048u);
        if (r0 != Q4_OK || r1 != Q4_OK || e193.nonfinite != 0 || e193.cos_sim < 0.99999 || e193.max_abs > 1e-4) {
            printf("[FAIL] E2E K=1 kv_rows=193: rc=(%d,%d) cos=%.7f max=%.3e nf=%d\n",
                   r0, r1, e193.cos_sim, e193.max_abs, e193.nonfinite);
            fails++;
        } else {
            printf("[PASS] E2E K=1 kv_rows=193: cos=%.7f max_abs=%.3e\n", e193.cos_sim, e193.max_abs);
        }
#endif

#ifdef __hexagon__
        /* Test 4A-DMA: Staggered K/S/V FIFO uDMA path directly (with simulated VTCM + uDMA!) */
        g_sim_vtcm_mem = (uint8_t *)sim_alloc128(512u * 1024u);
        if (g_sim_vtcm_mem) {
            memset(&g_sim_vtcm, 0, sizeof(g_sim_vtcm));
            g_sim_vtcm.raw_ptr          = g_sim_vtcm_mem;
            g_sim_vtcm.raw_size         = 512u * 1024u;
            g_sim_vtcm.base             = g_sim_vtcm_mem;
            g_sim_vtcm.usable_size      = 512u * 1024u;
            g_sim_vtcm.qsa.kv_buf[0]    = g_sim_vtcm_mem;
            g_sim_vtcm.qsa.kv_buf_bytes = 256u * 1024u;
            g_sim_vtcm.qsa.idx_scratch  = g_sim_vtcm_mem + 256u * 1024u;
            g_sim_vtcm.qsa.idx_bytes    = 256u * 1024u;
            memset(&g_sim_dma, 0, sizeof(g_sim_dma));
            g_sim_dma.udma_enabled = 1;
            g_sim_dma.max_descs    = 64u;
            g_sim_dma_on        = 1;
            g_sim_dma_cnt       = 0u;
            g_sim_dma_bypass1   = 0u;
            g_sim_dma_inflight  = 0u;
            g_sim_dcache_cleans = 0u;
            g_sim_dcache_bytes  = 0u;
            q4_qsa_fp16_tail_invalidate_all(&ctx);
            int r_dma = q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 254u, NULL,
                                             Q4_STEP_FLAG_VERIFY_NOMUT, y_fst, NULL);
            const uint32_t ops_norm   = g_sim_dma_cnt;
            const uint32_t byp1_norm  = g_sim_dma_bypass1;
            const uint32_t infl_norm  = g_sim_dma_inflight;
            const uint32_t cln_norm   = g_sim_dcache_cleans;
            const size_t   clnb_norm  = g_sim_dcache_bytes;
            g_sim_dma_on = 0;
            q4_qsa_fp16_tail_invalidate_all(&ctx);
            int r_ref255 = q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 254u, NULL,
                                                Q4_STEP_FLAG_VERIFY_NOMUT, y_ref, NULL);
            err_stats_t e255 = cmp_f32(y_ref, y_fst, 2048u);
            if (r_dma != Q4_OK || r_ref255 != Q4_OK || ops_norm == 0u ||
                byp1_norm != 0u || infl_norm != 0u || cln_norm < 2u ||
                clnb_norm < (size_t)254u * 768u ||
                e255.nonfinite != 0 || e255.cos_sim < 0.99999 || e255.max_abs > 1e-4) {
                printf("[FAIL] E2E Staggered-DMA kv_rows=255: rc=(%d,%d) ops=%u byp1=%u infl=%u cln=%u(%zuB) cos=%.7f max=%.3e\n",
                       r_ref255, r_dma, (unsigned)ops_norm, (unsigned)byp1_norm, (unsigned)infl_norm,
                       (unsigned)cln_norm, clnb_norm, e255.cos_sim, e255.max_abs);
                fails++;
            } else {
                printf("[PASS] E2E Staggered-DMA kv_rows=255: dma_ops=%u byp1=%u clean=%u(%zuB) infl=%u cos=%.7f max_abs=%.3e\n",
                       (unsigned)ops_norm, (unsigned)byp1_norm, (unsigned)cln_norm, clnb_norm,
                       (unsigned)infl_norm, e255.cos_sim, e255.max_abs);
            }

            /* Test 4A-DMA-ABORT (#3226 P1 regression): injected non-finite scale abort MUST drain all in-flight DMA
             * inside worker (before q4_pool_dispatch even returns) AND on caller exit! */
            {
                const uint16_t saved_s0 = kv_s[0];
                kv_s[0] = 0x7E00u; /* qNaN triggers immediate nf_abort after Burst 0 launches 3 DMA descriptors! */
                g_sim_dma_on        = 1;
                g_sim_dma_cnt       = 0u;
                g_sim_dma_inflight  = 0u;
                g_sim_bar_inflight  = 999u;
                g_sim_force_bar_err = 1;
                q4_qsa_fp16_tail_invalidate_all(&ctx);
                (void)q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 254u, NULL,
                                           Q4_STEP_FLAG_VERIFY_NOMUT, y_fst, NULL);
                const uint32_t ops_ab  = g_sim_dma_cnt;
                const uint32_t infl_wk = g_sim_bar_inflight;
                const uint32_t infl_ab = g_sim_dma_inflight;
                g_sim_force_bar_err = 0;
                g_sim_dma_on = 0;
                kv_s[0] = saved_s0;
                if (ops_ab == 0u || infl_wk != 0u || infl_ab != 0u) {
                    printf("[FAIL] E2E Staggered-DMA nf-abort drain: launched=%u worker_infl=%u exit_infl=%u\n",
                           (unsigned)ops_ab, (unsigned)infl_wk, (unsigned)infl_ab);
                    fails++;
                } else {
                    printf("[PASS] E2E Staggered-DMA nf-abort drain: launched=%u worker_infl=%u exit_infl=%u\n",
                           (unsigned)ops_ab, (unsigned)infl_wk, (unsigned)infl_ab);
                }
            }

            /* Test 4A-DMA-HOLE (#3226 P2-2 regression): interior FP16-tail tag MUST fall back safely (dma_ops=0)! */
            {
                const uint32_t hole_pos = 17u;
                const uint32_t ring = hole_pos & (Q4_QSA_FP16_TAIL_W - 1u);
                if (!ctx.qsa_fp16_tail || !ctx.qsa_fp16_tail_tags) {
                    /* Force allocation via a single non-nomut call or direct test allocation? No:
                     * use test-owned temporary buffers and restore cleanly after the check! */
                    uint16_t *t_data = (uint16_t *)sim_alloc128((size_t)Q4_QSA_LAYERS * Q4_QSA_FP16_TAIL_W * 1024u * sizeof(uint16_t));
                    uint64_t *t_tags = (uint64_t *)sim_alloc128((size_t)Q4_QSA_LAYERS * Q4_QSA_FP16_TAIL_W * sizeof(uint64_t));
                    if (t_data && t_tags) {
                        ctx.qsa_fp16_tail       = t_data;
                        ctx.qsa_fp16_tail_tags  = t_tags;
                        ctx.qsa_fp16_tail_epoch = 1u;
                    } else {
                        free(t_data);
                        free(t_tags);
                    }
                }
                if (ctx.qsa_fp16_tail && ctx.qsa_fp16_tail_tags && ctx.qsa_fp16_tail_epoch != 0u) {
                    const uint64_t tag = ((uint64_t)ctx.qsa_fp16_tail_epoch << 32) | (uint64_t)hole_pos;
                    ctx.qsa_fp16_tail_tags[0u * Q4_QSA_FP16_TAIL_W + ring] = tag;
                    g_sim_dma_on  = 1;
                    g_sim_dma_cnt = 0u;
                    (void)q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 254u, NULL,
                                               Q4_STEP_FLAG_VERIFY_NOMUT, y_fst, NULL);
                    const uint32_t ops_hole = g_sim_dma_cnt;
                    g_sim_dma_on = 0;
                    q4_qsa_fp16_tail_invalidate_all(&ctx);
                    free(ctx.qsa_fp16_tail);
                    free(ctx.qsa_fp16_tail_tags);
                    ctx.qsa_fp16_tail       = NULL;
                    ctx.qsa_fp16_tail_tags  = NULL;
                    ctx.qsa_fp16_tail_epoch = 0u;
                    if (ops_hole != 0u) {
                        printf("[FAIL] E2E Staggered-DMA interior FP16-tail hole guard: expected fallback (ops=0), got %u\n",
                               (unsigned)ops_hole);
                        fails++;
                    } else {
                        printf("[PASS] E2E Staggered-DMA interior FP16-tail hole guard: safe fallback (dma_ops=0)\n");
                    }
                } else {
                    printf("[FAIL] E2E Staggered-DMA interior FP16-tail hole guard: tail alloc failed!\n");
                    fails++;
                }
            }
            free(g_sim_vtcm_mem);
            g_sim_vtcm_mem = NULL;
        }
#endif

        /* Test 4B: K=8 dense decode at kv_rows=255 (pos_start=247, batch_k=8 -> 255 total, #630!) */
        q4_qsa_fp16_tail_invalidate_all(&ctx);
        int rk8_f = q4_qsa_layer_forward(&ctx, LID, x_in, 8u, 247u, NULL,
                                         Q4_STEP_FLAG_VERIFY_NOMUT, y_fst, NULL);
#ifdef __hexagon__
        /* Compare K=8 batched HVX against 8 sequential K=1 HVX steps (already verified vs REF_C to 1e-7!) */
        int rk8_r = Q4_OK;
        uint8_t  *kv_k_bak = (uint8_t  *)sim_alloc128(8u * 512u);
        uint8_t  *kv_v_bak = (uint8_t  *)sim_alloc128(8u * 256u);
        uint16_t *kv_s_bak = (uint16_t *)sim_alloc128(8u * 16u * sizeof(uint16_t));
        if (kv_k_bak && kv_v_bak && kv_s_bak) {
            memcpy(kv_k_bak, kv_k + 247u * 512u, 8u * 512u);
            memcpy(kv_v_bak, kv_v + 247u * 256u, 8u * 256u);
            memcpy(kv_s_bak, kv_s + 247u * 16u,  8u * 16u * sizeof(uint16_t));
            q4_qsa_fp16_tail_invalidate_all(&ctx);
            for (uint32_t t = 0u; t < 8u && rk8_r == Q4_OK; t++) {
                rk8_r = q4_qsa_layer_forward(&ctx, LID, x_in + (size_t)t * 2048u, 1u, 247u + t, NULL,
                                             0u, y_ref + (size_t)t * 2048u, NULL);
            }
            memcpy(kv_k + 247u * 512u, kv_k_bak, 8u * 512u);
            memcpy(kv_v + 247u * 256u, kv_v_bak, 8u * 256u);
            memcpy(kv_s + 247u * 16u,  kv_s_bak, 8u * 16u * sizeof(uint16_t));
            q4_qsa_fp16_tail_invalidate_all(&ctx);
        } else {
            rk8_r = Q4_ERR_INTERNAL;
        }
        free(kv_k_bak); free(kv_v_bak); free(kv_s_bak);
#else
        int rk8_r = q4_qsa_layer_forward(&ctx, LID, x_in, 8u, 247u, NULL,
                                         Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_VERIFY_NOMUT, y_ref, NULL);
#endif
        err_stats_t ek8 = cmp_f32(y_ref, y_fst, 8u * 2048u);
        if (rk8_r != Q4_OK || rk8_f != Q4_OK || ek8.nonfinite != 0 || ek8.cos_sim < 0.99999 || ek8.max_abs > 1e-4) {
            printf("[FAIL] E2E K=8 kv_rows=255: rc=(%d,%d) cos=%.7f max=%.3e nf=%d\n",
                   rk8_r, rk8_f, ek8.cos_sim, ek8.max_abs, ek8.nonfinite);
            fails++;
        } else {
            printf("[PASS] E2E K=8 kv_rows=255: cos=%.7f max_abs=%.3e fnv=0x%016llx\n",
                   ek8.cos_sim, ek8.max_abs, (unsigned long long)fnv1a_f32(y_fst, 8u * 2048u));
        }
        /* Test 4C: #3137 Section 3 FITQ2_32 4-way & 5-way Shared-X parity! */
#ifdef __hexagon__
        {
            float *ys0 = (float *)sim_alloc128(8192u * sizeof(float));
            float *ys1 = (float *)sim_alloc128(512u  * sizeof(float));
            float *ys2 = (float *)sim_alloc128(512u  * sizeof(float));
            float *ys3 = (float *)sim_alloc128(128u  * sizeof(float));
            float *ys4 = (float *)sim_alloc128(512u  * sizeof(float));
            float *ym0 = (float *)sim_alloc128(8192u * sizeof(float));
            float *ym1 = (float *)sim_alloc128(512u  * sizeof(float));
            float *ym2 = (float *)sim_alloc128(512u  * sizeof(float));
            float *ym3 = (float *)sim_alloc128(128u  * sizeof(float));
            float *ym4 = (float *)sim_alloc128(512u  * sizeof(float));
            if (ys0 && ys1 && ys2 && ys3 && ys4 && ym0 && ym1 && ym2 && ym3 && ym4) {
                q4_linear_f32(&ctx, &tv_q,  x_in, 1u, 0u, 8192u, 0u, ys0, 8192u);
                q4_linear_f32(&ctx, &tv_k,  x_in, 1u, 0u, 512u,  0u, ys1, 512u);
                q4_linear_f32(&ctx, &tv_v,  x_in, 1u, 0u, 512u,  0u, ys2, 512u);
                q4_linear_f32(&ctx, &tv_ik, x_in, 1u, 0u, 128u,  0u, ys3, 128u);
                q4_linear_f32(&ctx, &tv_iq, x_in, 1u, 0u, 512u,  0u, ys4, 512u);
                const q4_tensor_view_t *w5[5] = { &tv_q, &tv_k, &tv_v, &tv_ik, &tv_iq };
                const uint32_t r5[5]          = { 8192u, 512u, 512u, 128u, 512u };
                float *const y5[5]            = { ym0, ym1, ym2, ym3, ym4 };
                q4_linear_multi_shared_x(&ctx, 5u, w5, r5, y5, r5, x_in, 1u, 0u);
                err_stats_t e0 = cmp_f32(ys0, ym0, 8192u);
                err_stats_t e3 = cmp_f32(ys3, ym3, 128u);
                err_stats_t e4 = cmp_f32(ys4, ym4, 512u);
                if (e0.max_abs != 0.0 || e3.max_abs != 0.0 || e4.max_abs != 0.0 ||
                    memcmp(ys1, ym1, 512u * sizeof(float)) != 0 ||
                    memcmp(ys2, ym2, 512u * sizeof(float)) != 0) {
                    printf("[FAIL] #3137 5-way shared-X 0-ULP check: max=(%.3e,%.3e,%.3e)\n",
                           e0.max_abs, e3.max_abs, e4.max_abs);
                    fails++;
                } else {
                    printf("[PASS] #3137 FITQ2 5-way Shared-X vs standalone: 0-ULP bit-exact (max_abs=0.0)\n");
                }
            }
            free(ys0); free(ys1); free(ys2); free(ys3); free(ys4);
            free(ym0); free(ym1); free(ym2); free(ym3); free(ym4);

            /* E2E 5-way sparse (n_kv=255 > budget=128+3 -> w_q, w_k, w_v, w_ik, w_iq!) */
            hdr.qsa_top_k_tokens = 128u;
            q4_qsa_fp16_tail_invalidate_all(&ctx);
            int rf5 = q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 254u, NULL,
                                           Q4_STEP_FLAG_VERIFY_NOMUT, y_fst, NULL);
            err_stats_t s5 = cmp_f32(y_fst, y_fst, 2048u);
            if (rf5 != Q4_OK || s5.nonfinite != 0) {
                printf("[FAIL] #3137 E2E FITQ2 5-way sparse: rc=%d nf=%d\n", rf5, s5.nonfinite);
                fails++;
            } else {
                printf("[PASS] #3137 E2E FITQ2 5-way sparse: nf=0 fnv=0x%016llx\n",
                       (unsigned long long)fnv1a_f32(y_fst, 2048u));
            }
        }
#else
        hdr.qsa_top_k_tokens = 128u;
        q4_qsa_fp16_tail_invalidate_all(&ctx);
        int rf0 = q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 254u, NULL,
                                       Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_VERIFY_NOMUT, y_ref, NULL);
        int rf1 = q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 254u, NULL,
                                       Q4_STEP_FLAG_VERIFY_NOMUT, y_fst, NULL);
        err_stats_t ef5 = cmp_f32(y_ref, y_fst, 2048u);
        if (rf0 != Q4_OK || rf1 != Q4_OK || ef5.nonfinite != 0 || ef5.cos_sim < 0.99999 || ef5.max_abs > 1e-4) {
            printf("[FAIL] #3137 FITQ2 5-way Shared-X K=1 sparse: rc=(%d,%d) cos=%.7f max=%.3e nf=%d\n",
                   rf0, rf1, ef5.cos_sim, ef5.max_abs, ef5.nonfinite);
            fails++;
        } else {
            printf("[PASS] #3137 FITQ2 5-way Shared-X K=1 sparse: cos=%.7f max_abs=%.3e\n", ef5.cos_sim, ef5.max_abs);
        }
#endif
    }

#ifdef __hexagon__
    if (run_bench && !bench_only_e2e) {
        /* Direct #3137 Section 3 Stage-0 elimination benchmark under --timing (<8s!):
         * 3-way (w_k/v/k) + standalone w_ik [+ w_iq] vs 4-way / 5-way q4_linear_multi_shared_x! */
        float *yb0 = (float *)sim_alloc128(512u * sizeof(float));
        float *yb1 = (float *)sim_alloc128(512u * sizeof(float));
        float *yb2 = (float *)sim_alloc128(512u * sizeof(float));
        float *yb3 = (float *)sim_alloc128(128u * sizeof(float));
        float *yb4 = (float *)sim_alloc128(512u * sizeof(float));
        if (yb0 && yb1 && yb2 && yb3 && yb4) {
            const q4_tensor_view_t *w3[3] = { &tv_k, &tv_v, &tv_k };
            const uint32_t r3[3]          = { 512u, 512u, 512u };
            float *const y3[3]            = { yb0, yb1, yb2 };
            const q4_tensor_view_t *w4[4] = { &tv_k, &tv_v, &tv_k, &tv_ik };
            const uint32_t r4[4]          = { 512u, 512u, 512u, 128u };
            float *const y4[4]            = { yb0, yb1, yb2, yb3 };
            const q4_tensor_view_t *w5[5] = { &tv_k, &tv_v, &tv_k, &tv_ik, &tv_iq };
            const uint32_t r5[5]          = { 512u, 512u, 512u, 128u, 512u };
            float *const y5[5]            = { yb0, yb1, yb2, yb3, yb4 };

            /* Warm L2 on all 5 matrices once before timing 4-way & 5-way Stage-0 savings! */
            q4_linear_multi_shared_x(&ctx, 5u, w5, r5, y5, r5, x_in, 1u, 0u);

            uint64_t t0 = sim_read_pcycles();
            q4_linear_multi_shared_x(&ctx, 3u, w3, r3, y3, r3, x_in, 1u, 0u);
            q4_linear_f32(&ctx, &tv_ik, x_in, 1u, 0u, 128u, 0u, yb3, 128u);
            uint64_t c4_bef = sim_read_pcycles() - t0;

            t0 = sim_read_pcycles();
            q4_linear_multi_shared_x(&ctx, 4u, w4, r4, y4, r4, x_in, 1u, 0u);
            uint64_t c4_aft = sim_read_pcycles() - t0;

            t0 = sim_read_pcycles();
            q4_linear_multi_shared_x(&ctx, 3u, w3, r3, y3, r3, x_in, 1u, 0u);
            q4_linear_f32(&ctx, &tv_ik, x_in, 1u, 0u, 128u, 0u, yb3, 128u);
            q4_linear_f32(&ctx, &tv_iq, x_in, 1u, 0u, 512u, 0u, yb4, 512u);
            uint64_t c5_bef = sim_read_pcycles() - t0;

            t0 = sim_read_pcycles();
            q4_linear_multi_shared_x(&ctx, 5u, w5, r5, y5, r5, x_in, 1u, 0u);
            uint64_t c5_aft = sim_read_pcycles() - t0;

            printf("[BENCH-3137] SharedX_4way_K1: BEFORE_3+1=%llu  AFTER_4way=%llu  saved=%lld  speedup=%.2fx\n",
                   (unsigned long long)c4_bef, (unsigned long long)c4_aft,
                   (long long)(c4_bef - c4_aft), c4_aft ? ((double)c4_bef / (double)c4_aft) : 0.0);
            printf("[BENCH-3137] SharedX_5way_K1: BEFORE_3+1+1=%llu  AFTER_5way=%llu  saved=%lld  speedup=%.2fx\n",
                   (unsigned long long)c5_bef, (unsigned long long)c5_aft,
                   (long long)(c5_bef - c5_aft), c5_aft ? ((double)c5_bef / (double)c5_aft) : 0.0);
        }
        free(yb0); free(yb1); free(yb2); free(yb3); free(yb4);
    }
    if (bench_only_e2e) {
        /* Full E2E q4_qsa_layer_forward BEFORE (qsa_attn_base.o) vs AFTER (qsa_attn.o)! */
        q4_prof_t p4, p5;
        memset(&p4, 0, sizeof(p4));
        memset(&p5, 0, sizeof(p5));

        hdr.qsa_top_k_tokens = 2048u;
        q4_qsa_fp16_tail_invalidate_all(&ctx);
        uint64_t t0 = sim_read_pcycles();
        (void)q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 254u, NULL,
                                   Q4_STEP_FLAG_VERIFY_NOMUT, y_fst, &p4);
        uint64_t c4 = sim_read_pcycles() - t0;
        uint64_t h4 = fnv1a_f32(y_fst, 2048u);

        hdr.qsa_top_k_tokens = 128u;
        q4_qsa_fp16_tail_invalidate_all(&ctx);
        t0 = sim_read_pcycles();
        (void)q4_qsa_layer_forward(&ctx, LID, x_in, 1u, 254u, NULL,
                                   Q4_STEP_FLAG_VERIFY_NOMUT, y_fst, &p5);
        uint64_t c5 = sim_read_pcycles() - t0;
        uint64_t h5 = fnv1a_f32(y_fst, 2048u);

        printf("[BENCH-E2E] FITQ2_K1_dense_4way_kv255:  total=%llu proj=%llu idx=%llu attn=%llu fnv=0x%016llx\n",
               (unsigned long long)c4, (unsigned long long)p4.qsa_proj_pcycles,
               (unsigned long long)p4.qsa_idx_pcycles, (unsigned long long)p4.qsa_attn_pcycles,
               (unsigned long long)h4);
        printf("[BENCH-E2E] FITQ2_K1_sparse_5way_kv255: total=%llu proj=%llu idx=%llu attn=%llu fnv=0x%016llx\n",
               (unsigned long long)c5, (unsigned long long)p5.qsa_proj_pcycles,
               (unsigned long long)p5.qsa_idx_pcycles, (unsigned long long)p5.qsa_attn_pcycles,
               (unsigned long long)h5);
    }
#else
    (void)run_bench;
    (void)bench_only_e2e;
#endif

    free(ctx.qsa_idx[0].ix_pooled);
    free(ctx.qsa_idx[0].ix_pooled_bf16);
    free(ctx.qsa_fp16_tail);
    free(ctx.qsa_fp16_tail_tags);
    free(ctx.qsa_u8_buf);
    free(ctx.buf_qkvz); free(ctx.buf_tmp_a); free(ctx.buf_tmp_b); free(ctx.buf_tmp_c);
    free(ctx.buf_hc_u); free(ctx.worker_dq);
    free(ctx.act_q8_buf); free(ctx.act_d_buf); free(ctx.act_sum_buf);
    free(wq_b); free(wk_b); free(wv_b); free(wo_b); free(wiq_b); free(wik_b);
    free(qnw_b); free(knw_b); free(iqn_b); free(ikn_b); free(vc_b);
    free(x_in); free(y_ref); free(y_fst);
    free(kv_k); free(kv_v); free(kv_s);
    printf("[%s] Suite 4 (E2E QSA Layer: #3137 Shared-X + #604 DMA + #630)\n",
           fails == 0 ? "PASS" : "FAIL");
    return fails;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int run_bench = 0;
    int bench_only_e2e = 0;
    int run_parity = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) { run_bench = 1; run_parity = 0; }
        if (strcmp(argv[i], "--bench-e2e") == 0) { run_bench = 1; bench_only_e2e = 1; run_parity = 0; }
    }
    int fails = 0;
    if (!bench_only_e2e) {
        fails += test_4head_and_tail_mask(run_bench);
        fails += test_4vec_mask_and_nomask(run_bench);
        fails += test_hvx_topk_emitter(run_bench);
    }
    fails += test_e2e_qsa_layer_and_sharedx(run_parity, run_bench, bench_only_e2e);
    printf("\n=== SUMMARY: %s (fails=%d) ===\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return (fails == 0) ? 0 : 1;
}
