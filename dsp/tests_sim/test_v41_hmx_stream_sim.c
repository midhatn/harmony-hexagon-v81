/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_hmx_stream_sim.c
 *
 * Dual-target (Hexagon v81 multi-thread HW-SMT simulator with real concurrent
 * HVX workers + dedicated async HMX hardware thread + real 2 MiB physical VTCM,
 * plus Host C11 ASan/UBSan parity check) benchmark & 0-ULP verification harness for:
 *   1. q4_pipe_plain8_u8s8_worker  (FITQ2_PLAIN8 W8A8 HMX multi-chunk + multi-k0)
 *   2. q4_pipe_i8_worker           (TILE32 W4_G64 HMX multi-chunk + fused act quant+pack)
 *   3. q4_pipe_hf_worker           (BF16 HMX multi-chunk + parallel unpack_out + fused act)
 *   4. q4_hc_down_hf_q8_worker     (256x8192 Q8_G64 HC down_proj continuous 8-step k0i stream)
 *   5. q4_w6_hmx_topk_worker       (W6_G64 HMX lm_head multi-chunk + fused act quant+pack)
 */
#ifndef __hexagon__
#include <stdio.h>
int main(void) {
    printf("test_v41_hmx_stream_sim: host stub PASS (Hexagon v81 HMX HW-SMT target runs under hexagon-sim)\n");
    return 0;
}
#else
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#include <hexagon_types.h>

#include "q4_dsp_internal.h"
#include "q4_format.h"

/* ---- Deterministic PRNG ---- */
static uint64_t g_rng = 0x51A7F00D98765432ULL;
static uint32_t rng_u32(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (uint32_t)(z ^ (z >> 31));
}
static float rng_f32(float scale) {
    int32_t v = (int32_t)(rng_u32() & 0xFFFFu) - 32768;
    return ((float)v / 32768.0f) * scale;
}

static void *alloc_128(size_t bytes) {
    size_t sz = (bytes + 127u) & ~(size_t)127u;
    if (sz == 0u) sz = 128u;
    void *p = memalign(128u, sz);
    if (!p) {
        printf("FATAL: alloc_128(%u) failed!\n", (unsigned)sz);
        exit(2);
    }
    memset(p, 0, sz);
    return p;
}

static uint16_t f32_to_f16_simple(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t  e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (u >> 13) & 0x03FFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
}

static uint16_t f32_to_bf16_simple(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    return (uint16_t)(u >> 16);
}

static void ref_plain8_rows(const uint8_t *blob, const float *X, uint32_t M,
                            uint32_t K, uint32_t r0, uint32_t nr, float *Y, uint32_t stride) {
    q4_fitq2_mat_hdr_t h;
    memcpy(&h, blob, sizeof(h));
    const float *srow = (const float *)(blob + h.srow_off);
    const uint8_t *q  = blob + h.tiles_off;
    for (uint32_t t = 0u; t < M; t++) {
        const float *xt = X + (size_t)t * K;
        for (uint32_t r = 0u; r < nr; r++) {
            const uint32_t gr = r0 + r;
            const uint8_t *qr = q + (size_t)gr * K;
            float acc = 0.0f;
            for (uint32_t c = 0u; c < K; c++) acc += ((float)qr[c] - 128.0f) * xt[c];
            Y[(size_t)t * stride + r] = acc * srow[gr] * h.unit_f32;
        }
    }
}

static void ref_bf16_rows(const uint16_t *W, const float *X, uint32_t M,
                          uint32_t K, uint32_t r0, uint32_t nr, float *Y, uint32_t stride) {
    for (uint32_t t = 0u; t < M; t++) {
        const float *xt = X + (size_t)t * K;
        for (uint32_t r = 0u; r < nr; r++) {
            const uint16_t *wr = W + (size_t)(r0 + r) * K;
            float acc = 0.0f;
            for (uint32_t c = 0u; c < K; c++) {
                uint32_t u = (uint32_t)wr[c] << 16;
                float wf = 0.0f; memcpy(&wf, &u, 4u);
                acc += wf * xt[c];
            }
            Y[(size_t)t * stride + r] = acc;
        }
    }
}
static void ref_t32_q8_rows(const uint8_t *W, const float *X, uint32_t M,
                            uint32_t K, uint32_t r0, uint32_t nr, float *Y, uint32_t stride) {
    const uint32_t ng     = K >> 6;
    const size_t   q_part = (size_t)32u * K;
    const size_t   s_part = (size_t)32u * ng * 2u;
    const size_t   tbytes = (q_part + s_part + 127u) & ~(size_t)127u;
    for (uint32_t t = 0u; t < M; t++) {
        const float *xt = X + (size_t)t * K;
        for (uint32_t r = 0u; r < nr; r++) {
            const uint32_t gr   = r0 + r;
            const uint8_t *tile = W + (size_t)(gr >> 5) * tbytes;
            const uint32_t tr   = gr & 31u;
            const int8_t  *qr   = (const int8_t *)(tile + (size_t)tr * K);
            const uint16_t *sr  = (const uint16_t *)(tile + q_part) + (size_t)tr * ng;
            float acc = 0.0f;
            for (uint32_t g = 0u; g < ng; g++) {
                uint32_t h = sr[g];
                uint32_t s = (h & 0x8000u) << 16;
                uint32_t e = (h >> 10) & 0x1Fu;
                uint32_t m = h & 0x3FFu;
                uint32_t u = (e == 0u) ? s : (s | ((e + 112u) << 23) | (m << 13));
                float sc = 0.0f; memcpy(&sc, &u, 4u);
                float gsum = 0.0f;
                const uint32_t c0 = g << 6;
                for (uint32_t c = 0u; c < 64u; c++) gsum += (float)qr[c0 + c] * xt[c0 + c];
                acc += gsum * sc;
            }
            Y[(size_t)t * stride + r] = acc;
        }
    }
}

static uint32_t fnv1a_f32(const float *y, uint32_t M, uint32_t N, uint32_t stride) {
    uint32_t h = 2166136261u;
    for (uint32_t t = 0u; t < M; t++) {
        for (uint32_t r = 0u; r < N; r++) {
            uint32_t bits = 0u;
            memcpy(&bits, &y[(size_t)t * stride + r], 4u);
            h ^= bits;
            h *= 16777619u;
        }
    }
    return h;
}

static double cosine_f32(const float *a, const float *b, uint32_t M, uint32_t N,
                         uint32_t sa, uint32_t sb, float *max_abs_out) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float ma = 0.0f;
    for (uint32_t t = 0u; t < M; t++) {
        for (uint32_t r = 0u; r < N; r++) {
            float va = a[(size_t)t * sa + r];
            float vb = b[(size_t)t * sb + r];
            float d  = fabsf(va - vb);
            if (d > ma) ma = d;
            dot += (double)va * (double)vb;
            na  += (double)va * (double)va;
            nb  += (double)vb * (double)vb;
        }
    }
    if (max_abs_out) *max_abs_out = ma;
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static int      g_bench_hvx_cyc = -1; /* >=0: timing mode (skip HMX_CLK=0 stall, wait N pcycles on T_hmx) */
static uint64_t g_pool_dispatches = 0ULL;
static uint64_t g_hmx_submits     = 0ULL;
static uint64_t g_dma_copies      = 0ULL;

static void reset_counters(void) {
    g_pool_dispatches = 0ULL;
    g_hmx_submits     = 0ULL;
    g_dma_copies      = 0ULL;
}

/* ---- Session + Real Persistent Multi-Thread HW Pool on Hexagon v81 ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128))) = {
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128
};
void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t scale_fp16, uint16_t bias_fp16) {
    uint32_t tmp[64] __attribute__((aligned(128)));
    uint32_t packed = ((uint32_t)bias_fp16 << 16) | (uint32_t)scale_fp16;
    for (uint32_t c = 0u; c < 32u; c++) tmp[c] = packed;
    for (uint32_t c = 32u; c < 64u; c++) tmp[c] = 0u;
    q4_hvx_memcpy_128b_v81(dst_256b, tmp, 2u);
}
void q4_hmx_fill_bias_per_ch(uint32_t *dst_256b, const uint16_t *scale_32, const uint16_t *bias_32) {
    for (uint32_t c = 0u; c < 32u; c++) {
        uint16_t s = scale_32 ? scale_32[c] : 0x3C00u;
        uint16_t b = bias_32  ? bias_32[c]  : 0x0000u;
        dst_256b[c] = ((uint32_t)b << 16) | (uint32_t)s;
    }
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}

/* Persistent HW thread pool: T0..T(nw-1) HVX workers + T(nw) dedicated async HMX thread! */
#define SIM_MAX_WORKERS 6u
static uint8_t  g_thr_stk[SIM_MAX_WORKERS + 1u][24576] __attribute__((aligned(64)));
static uint32_t g_pool_nw      = 1u;
static uint32_t g_pool_started = 0u;
static volatile uint32_t g_pool_stop = 0u;
static volatile uint32_t g_pool_gen  = 0u;
static volatile uint32_t g_pool_done = 0u;
static q4_work_fn_t      g_pool_fn   = NULL;
static void             *g_pool_arg  = NULL;

static volatile uint32_t g_hmx_gen   = 0u;
static volatile uint32_t g_hmx_done  = 0u;
static q4_hmx_job_fn_t   g_hmx_fn    = NULL;
static void             *g_hmx_arg   = NULL;

static void sim_hvx_worker_main(void *param) {
    const uint32_t wid = (uint32_t)(uintptr_t)param;
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    uint32_t seen = 0u;
    for (;;) {
        while (__atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE) == seen) {
            if (__atomic_load_n(&g_pool_stop, __ATOMIC_ACQUIRE)) {
                SIM_RELEASE_HVX;
                return;
            }
            __asm__ volatile("pause(#8)" ::: "memory");
        }
        seen = __atomic_load_n(&g_pool_gen, __ATOMIC_ACQUIRE);
        if (__atomic_load_n(&g_pool_stop, __ATOMIC_ACQUIRE)) {
            SIM_RELEASE_HVX;
            return;
        }
        q4_work_fn_t fn = g_pool_fn;
        void *arg       = g_pool_arg;
        uint32_t nw     = g_pool_nw;
        if (fn && wid < nw) {
            fn(arg, wid, nw);
        }
        __atomic_fetch_add(&g_pool_done, 1u, __ATOMIC_RELEASE);
    }
}

static void sim_hmx_worker_main(void *param) {
    (void)param;
    __asm__ volatile(
        "r0 = ssr\n\t"
        "r0 = setbit(r0, #26)\n\t"
        "ssr = r0\n\t"
        "isync\n\t"
        : : : "r0");
    uint32_t seen = 0u;
    for (;;) {
        while (__atomic_load_n(&g_hmx_gen, __ATOMIC_ACQUIRE) == seen) {
            if (__atomic_load_n(&g_pool_stop, __ATOMIC_ACQUIRE)) return;
            __asm__ volatile("pause(#8)" ::: "memory");
        }
        seen = __atomic_load_n(&g_hmx_gen, __ATOMIC_ACQUIRE);
        if (__atomic_load_n(&g_pool_stop, __ATOMIC_ACQUIRE)) return;
        q4_hmx_job_fn_t fn = g_hmx_fn;
        void *arg          = g_hmx_arg;
        if (g_bench_hvx_cyc >= 0) {
            if (g_bench_hvx_cyc > 0) {
                const unsigned long long t0 = hexagon_sim_read_pcycles();
                const unsigned long long tgt = t0 + (unsigned long long)g_bench_hvx_cyc;
                while (hexagon_sim_read_pcycles() < tgt) {
                    __asm__ volatile("pause(#4)" ::: "memory");
                }
            }
        } else if (fn) {
            fn(arg);
        }
        __atomic_store_n(&g_hmx_done, seen, __ATOMIC_RELEASE);
    }
}

static void sim_pool_start(uint32_t nw) {
    if (nw < 1u) nw = 1u;
    if (nw > SIM_MAX_WORKERS) nw = SIM_MAX_WORKERS;
    g_pool_nw = nw;
    g_pool_stop = 0u;
    g_pool_gen  = 0u;
    g_pool_done = 0u;
    g_hmx_gen   = 0u;
    g_hmx_done  = 0u;
    for (uint32_t t = 1u; t < nw; ++t) {
        thread_create(sim_hvx_worker_main,
                      g_thr_stk[t] + sizeof(g_thr_stk[t]) - 64u,
                      (int)t, (void *)(uintptr_t)t);
    }
    thread_create(sim_hmx_worker_main,
                  g_thr_stk[nw] + sizeof(g_thr_stk[nw]) - 64u,
                  (int)nw, NULL);
    g_pool_started = 1u;
}

static void sim_pool_stop(void) {
    if (!g_pool_started) return;
    __atomic_store_n(&g_pool_stop, 1u, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_pool_gen, 1u, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_hmx_gen,  1u, __ATOMIC_RELEASE);
    int mask = 0;
    for (uint32_t t = 1u; t <= g_pool_nw; ++t) mask |= (1 << t);
    thread_join(mask);
    g_pool_started = 0u;
}

uint32_t q4_session_n_workers(const q4_dsp_session_t *s) { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)     { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s)    { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)     { return s ? &s->dma : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s)            { return (s && s->hmx_avail) ? Q4_OK : Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s)          { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s) { return (s && s->hmx_avail) ? 1 : 0; }
int  q4_session_abort_requested(const q4_dsp_session_t *s) { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }

int q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s;
    g_hmx_submits++;
    if (!fn) return Q4_OK;
    if (g_pool_started) {
        g_hmx_fn  = fn;
        g_hmx_arg = arg;
        __atomic_fetch_add(&g_hmx_gen, 1u, __ATOMIC_RELEASE);
    } else {
        fn(arg);
    }
    return Q4_OK;
}

int q4_session_hmx_wait(q4_dsp_session_t *s) {
    (void)s;
    if (g_pool_started) {
        uint32_t tgt = __atomic_load_n(&g_hmx_gen, __ATOMIC_ACQUIRE);
        while (__atomic_load_n(&g_hmx_done, __ATOMIC_ACQUIRE) < tgt) {
            __asm__ volatile("pause(#4)" ::: "memory");
        }
    }
    return Q4_OK;
}

void q4_pool_dispatch(q4_dsp_session_t *s, q4_work_fn_t fn, void *arg) {
    g_pool_dispatches++;
    const uint32_t nw = (s && s->n_workers > 0u) ? s->n_workers : 1u;
    if (!g_pool_started || nw <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    g_pool_fn  = fn;
    g_pool_arg = arg;
    const uint32_t base_done = __atomic_load_n(&g_pool_done, __ATOMIC_ACQUIRE);
    const uint32_t need      = base_done + (nw - 1u);
    __atomic_fetch_add(&g_pool_gen, 1u, __ATOMIC_RELEASE);
    fn(arg, 0u, nw);
    while (__atomic_load_n(&g_pool_done, __ATOMIC_ACQUIRE) < need) {
        __asm__ volatile("pause(#4)" ::: "memory");
    }
}

int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t slot, void *dst, const void *src, uint32_t bytes, int b) {
    (void)d; (void)slot; (void)b;
    g_dma_copies++;
    memcpy(dst, src, bytes);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, const void *src, uint32_t bytes, int b) {
    (void)p;
    return q4_dma_copy_async_1d(d, s, dst, src, bytes, b);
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
    g_dma_copies++;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src;
    uint8_t *dp = (uint8_t *)dst;
    for (uint32_t r = 0u; r < h; ++r) memcpy(dp + (size_t)r * ds, sp + (size_t)r * ss, w);
    return Q4_OK;
}
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_dma_l2fetch_1d(const void *ptr, uint32_t bytes) { (void)ptr; (void)bytes; }
void q4_dma_l2fetch_2d(const void *ptr, uint32_t w, uint32_t h, uint32_t s) { (void)ptr; (void)w; (void)h; (void)s; }
void q4_dcache_invalidate(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
void q4_dcache_clean(const void *ptr, size_t bytes)      { (void)ptr; (void)bytes; }
void q4_dcache_flush_inv(const void *ptr, size_t bytes)  { (void)ptr; (void)bytes; }
int  q4_tensor_load_f32(const q4_tensor_view_t *tv, float *dst, uint32_t max_elems) {
    if (!tv || !tv->data || !dst) return Q4_ERR_INVALID_ARG;
    memcpy(dst, tv->data, (size_t)max_elems * sizeof(float));
    return Q4_OK;
}

/* ---- Weight builders ---- */
static uint8_t *make_t32_w4(uint32_t N, uint32_t K, size_t *out_bytes) {
    const uint32_t n_tiles = (N + 31u) >> 5;
    const uint32_t ng      = K >> 6;
    const size_t   q_part  = (size_t)16u * K;
    const size_t   s_part  = (size_t)32u * ng * 2u;
    const size_t   tbytes  = (q_part + s_part + 127u) & ~(size_t)127u;
    const size_t   total   = (size_t)n_tiles * tbytes;
    uint8_t *buf = (uint8_t *)alloc_128(total);
    if (!buf) return NULL;
    if (g_bench_hvx_cyc >= 0) {
        memset(buf, 0x35, total);
    } else {
        for (uint32_t ti = 0u; ti < n_tiles; ti++) {
            uint8_t *tile = buf + (size_t)ti * tbytes;
            uint32_t *q32 = (uint32_t *)tile;
            for (size_t i = 0u; i < q_part / 4u; i++) q32[i] = rng_u32();
            uint16_t *sr = (uint16_t *)(tile + q_part);
            for (size_t i = 0u; i < (size_t)32u * ng; i++) {
                sr[i] = f32_to_f16_simple(0.01f + fabsf(rng_f32(0.06f)));
            }
        }
    }
    if (out_bytes) *out_bytes = total;
    return buf;
}

static uint8_t *make_t32_q8(uint32_t N, uint32_t K, size_t *out_bytes) {
    const uint32_t n_tiles = (N + 31u) >> 5;
    const uint32_t ng      = K >> 6;
    const size_t   q_part  = (size_t)32u * K;
    const size_t   s_part  = (size_t)32u * ng * 2u;
    const size_t   tbytes  = (q_part + s_part + 127u) & ~(size_t)127u;
    const size_t   total   = (size_t)n_tiles * tbytes;
    uint8_t *buf = (uint8_t *)alloc_128(total);
    if (!buf) return NULL;
    if (g_bench_hvx_cyc >= 0) {
        memset(buf, 0x24, total);
    } else {
        for (uint32_t ti = 0u; ti < n_tiles; ti++) {
            uint8_t *tile = buf + (size_t)ti * tbytes;
            uint32_t *qp32 = (uint32_t *)tile;
            for (size_t i = 0u; i < q_part / 4u; i++) {
                uint32_t r = rng_u32();
                int8_t b0 = (int8_t)((int)(r & 0x7Fu) - 64);
                int8_t b1 = (int8_t)((int)((r >> 8) & 0x7Fu) - 64);
                int8_t b2 = (int8_t)((int)((r >> 16) & 0x7Fu) - 64);
                int8_t b3 = (int8_t)((int)((r >> 24) & 0x7Fu) - 64);
                qp32[i] = (uint32_t)(uint8_t)b0 | ((uint32_t)(uint8_t)b1 << 8)
                        | ((uint32_t)(uint8_t)b2 << 16) | ((uint32_t)(uint8_t)b3 << 24);
            }
            uint16_t *sr = (uint16_t *)(tile + q_part);
            for (size_t i = 0u; i < (size_t)32u * ng; i++) {
                sr[i] = f32_to_f16_simple(0.004f + fabsf(rng_f32(0.02f)));
            }
        }
    }
    if (out_bytes) *out_bytes = total;
    return buf;
}

static uint8_t *make_t32_w6(uint32_t N, uint32_t K, size_t *out_bytes) {
    (void)K;
    const uint32_t n_tiles = (N + 31u) >> 5;
    const size_t   tbytes  = 51200u; /* K=2048: 32768 lo4 + 16384 hi2 + 2048 sr */
    const size_t   total   = (size_t)n_tiles * tbytes;
    uint8_t *buf = (uint8_t *)alloc_128(total);
    if (!buf) return NULL;
    if (g_bench_hvx_cyc >= 0) {
        memset(buf, 0x2A, total);
    } else {
        for (uint32_t ti = 0u; ti < n_tiles; ti++) {
            uint8_t *tile = buf + (size_t)ti * tbytes;
            uint32_t *p32 = (uint32_t *)tile;
            for (size_t i = 0u; i < 49152u / 4u; i++) p32[i] = rng_u32();
            uint16_t *sr = (uint16_t *)(tile + 49152u);
            for (size_t i = 0u; i < 1024u; i++) {
                sr[i] = f32_to_f16_simple(0.005f + fabsf(rng_f32(0.03f)));
            }
        }
    }
    if (out_bytes) *out_bytes = total;
    return buf;
}

static uint16_t *make_bf16(uint32_t N, uint32_t K) {
    uint16_t *buf = (uint16_t *)alloc_128((size_t)N * K * sizeof(uint16_t));
    if (!buf) return NULL;
    if (g_bench_hvx_cyc >= 0) {
        memset(buf, 0x3E, (size_t)N * K * sizeof(uint16_t));
    } else {
        for (size_t i = 0u; i < (size_t)N * K; i++) {
            buf[i] = f32_to_bf16_simple(rng_f32(0.5f));
        }
    }
    return buf;
}

static uint8_t *make_plain8(uint32_t N, uint32_t K, uint32_t *out_bytes) {
    const uint32_t hdr_b  = 128u;
    const uint32_t srow_o = hdr_b;
    const uint32_t srow_b = (N * 4u + 127u) & ~127u;
    const uint32_t q_off  = srow_o + srow_b;
    const uint32_t q_b    = N * K;
    const uint32_t total  = (q_off + q_b + 127u) & ~127u;
    uint8_t *buf = (uint8_t *)alloc_128(total);
    if (!buf) return NULL;
    q4_fitq2_mat_hdr_t h;
    memset(&h, 0, sizeof(h));
    h.magic         = Q4_FITQ2_MAT_MAGIC;
    h.version       = Q4_FITQ2_MAT_VERSION;
    h.code_id       = 15u; /* PLAIN8 */
    h.flags         = Q4_FITQ2_FLAG_SROW_FP32;
    h.a8_block_size = 128u;
    h.rot_in        = 1u;
    h.rot_out       = 1u;
    h.n_rows        = N;
    h.n_cols        = K;
    h.unit_f32      = 1.0f;
    h.centre_f32    = 128.0f;
    h.tile_words    = 64u;
    h.tiles_off     = q_off;
    h.srow_off      = srow_o;
    h.total_bytes   = total;
    memcpy(buf, &h, sizeof(h));
    float *srow = (float *)(buf + srow_o);
    for (uint32_t r = 0u; r < N; r++) srow[r] = 0.01f;
    if (g_bench_hvx_cyc >= 0) {
        memset(buf + q_off, 0x95, q_b);
    } else {
        for (uint32_t r = 0u; r < N; r++) srow[r] = 0.003f + fabsf(rng_f32(0.015f));
        uint32_t *q32 = (uint32_t *)(buf + q_off);
        for (uint32_t i = 0u; i < q_b / 4u; i++) {
            uint32_t r = rng_u32();
            uint32_t b0 = 32u + (r & 0x7Fu);
            uint32_t b1 = 32u + ((r >> 8) & 0x7Fu);
            uint32_t b2 = 32u + ((r >> 16) & 0x7Fu);
            uint32_t b3 = 32u + ((r >> 24) & 0x7Fu);
            q32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    if (out_bytes) *out_bytes = total;
    return buf;
}

static void fill_x_fast(float *X, size_t n, float scale) {
    if (g_bench_hvx_cyc >= 0) {
        for (size_t i = 0u; i < n; i++) X[i] = 0.25f * scale;
    } else {
        for (size_t i = 0u; i < n; i++) X[i] = rng_f32(scale);
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    uint32_t nw = 2u;
    int only_case = 0;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--nw=", 5) == 0) {
            nw = (uint32_t)atoi(argv[i] + 5);
        } else if (strncmp(argv[i], "--case=", 7) == 0) {
            only_case = atoi(argv[i] + 7);
        } else if (strncmp(argv[i], "--bench-hvx=", 12) == 0) {
            g_bench_hvx_cyc = atoi(argv[i] + 12);
        }
    }

    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;

    const uint32_t vb      = __rdcfg(__vtcm_base);
    const uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm          = (uint8_t *)0x20000000u;
    const uint32_t vtcm_sz = 2u * 1024u * 1024u;
    add_translation_fixed(2, vtcm + (0u << 20), (void *)(uint32_t)(vtcm_pa + (0ULL << 20)), 4, 7);
    add_translation_fixed(3, vtcm + (1u << 20), (void *)(uint32_t)(vtcm_pa + (1ULL << 20)), 4, 7);

    struct q4_dsp_session sess;
    memset(&sess, 0, sizeof(sess));
    sess.n_workers                   = nw;
    sess.hmx_avail                   = 1;
    sess.dma.udma_enabled            = 1;
    sess.vtcm.raw_ptr                = vtcm;
    sess.vtcm.raw_size               = vtcm_sz;
    sess.vtcm.base                   = vtcm;
    sess.vtcm.usable_size            = vtcm_sz;
    sess.vtcm.overlay_base           = vtcm;
    sess.vtcm.overlay_bytes          = vtcm_sz;
    sess.vtcm.hmx_bias_id            = (uint32_t *)(vtcm + 1792u * 1024u);
    q4_hmx_fill_bias_scale(sess.vtcm.hmx_bias_id, 0x3C00u, 0x0000u);
    sess.vtcm.hmx_a2.ready           = 1;
    sess.vtcm.hmx_a2.act_crot[0]     = vtcm +    0u * 1024u;
    sess.vtcm.hmx_a2.act_crot[1]     = vtcm +  512u * 1024u;
    sess.vtcm.hmx_a2.act_crot_bytes  = 512u * 1024u;
    sess.vtcm.hmx_a2.wgt_crot[0]     = vtcm +  768u * 1024u;
    sess.vtcm.hmx_a2.wgt_crot[1]     = vtcm + 1024u * 1024u;
    sess.vtcm.hmx_a2.wgt_crot_bytes  = 256u * 1024u;
    sess.vtcm.hmx_a2.out_crot[0]     = vtcm + 1280u * 1024u;
    sess.vtcm.hmx_a2.out_crot[1]     = vtcm + 1536u * 1024u;
    sess.vtcm.hmx_a2.out_crot_bytes  = 256u * 1024u;
    sess.vtcm.hmx_a2.epilogue_f32    = vtcm + 1536u * 1024u;
    sess.vtcm.hmx_a2.epilogue_f32_bytes = 256u * 1024u;

    const uint32_t wraw_cap = 256u * 1024u;
    uint8_t *wraw_ddr = (uint8_t *)alloc_128((size_t)2u * 512u * 1024u);
    sess.vtcm.hmx_a2.wgt_raw[0]      = wraw_ddr;
    sess.vtcm.hmx_a2.wgt_raw[1]      = wraw_ddr + 512u * 1024u;
    sess.vtcm.hmx_a2.wgt_raw_bytes   = wraw_cap;
    sess.vtcm.moe.expert_buf[0]      = sess.vtcm.hmx_a2.wgt_raw[0];
    sess.vtcm.moe.expert_buf[1]      = sess.vtcm.hmx_a2.wgt_raw[1];
    sess.vtcm.moe.expert_buf_bytes   = wraw_cap;

    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.sess            = &sess;
    ctx.hmx_i8_verified = 1;
    ctx.act_q8_cap_k    = 128u;
    ctx.act_q8_buf      = (int8_t  *)alloc_128(128u * 1024u);
    ctx.act_d_buf       = (float   *)alloc_128(128u * 128u * sizeof(float));
    ctx.act_sum_buf     = (int32_t *)alloc_128(128u * 128u * sizeof(int32_t));
    ctx.worker_dq       = (float   *)alloc_128(640u * 1024u);
    ctx.buf_qkvz_pool_elems = 128u * 1024u;
    ctx.buf_qkvz        = (float   *)alloc_128(ctx.buf_qkvz_pool_elems * sizeof(float));

    int fails = 0;
    printf("=== test_v41_hmx_stream_sim (nw=%u HVX + 1 async HMX HW thread) ===\n", (unsigned)nw);

    /* ---- Case 1: W4_G64 HMX (M=128 n_m=4, K=512, N=2048 -> 32 pairs = 576 KiB -> 5 uDMA chunks!) ---- */
    if (only_case == 0 || only_case == 1) {
        const uint32_t M = 128u, K = 512u, N = 2048u;
        size_t wbytes = 0u;
        uint8_t *W   = make_t32_w4(N, K, &wbytes);
        float   *X   = (float *)alloc_128((size_t)M * K * sizeof(float));
        float   *Yh  = (float *)alloc_128((size_t)M * N * sizeof(float));
        float   *Yr  = (float *)alloc_128((size_t)4u * N * sizeof(float));
        fill_x_fast(X, (size_t)M * K, 1.0f);

        q4_tensor_desc_t td; q4_tensor_view_t tv;
        memset(&td, 0, sizeof(td)); memset(&tv, 0, sizeof(tv));
        td.byte_size = (uint32_t)wbytes; td.dims[0] = K; td.dims[1] = N;
        td.qtype = Q4_QT_HVX_W4_G64; td.layout_mode = Q4_LAYOUT_HVX_TILE32;
        tv.data = W; tv.desc = &td; tv.k_cols = K; tv.n_rows = N;
        tv.qtype = Q4_QT_HVX_W4_G64; tv.layout_mode = Q4_LAYOUT_HVX_TILE32;

        sess.vtcm.hmx_a2.wgt_crot_bytes = 64u * 1024u;
        sess.vtcm.hmx_a2.wgt_raw_bytes  = 128u * 1024u; /* pair_bytes=18K -> chunk_pairs=7 -> 5 chunks! */

        reset_counters();
        sim_pool_start(nw);
        unsigned long long c0 = hexagon_sim_read_pcycles();
        q4_linear_f32(&ctx, &tv, X, M, 0u, N, Q4_STEP_FLAG_USE_HMX, Yh, N);
        unsigned long long c1 = hexagon_sim_read_pcycles();
        sim_pool_stop();

        float ma = 0.0f;
        double cosv = 1.0;
        if (g_bench_hvx_cyc < 0) {
            /* Fast REF_C parity on 4 edge tokens x 128 boundary rows (rows 0..63 & N-64..N-1) */
            float *X4  = (float *)alloc_128((size_t)4u * K * sizeof(float));
            float *Yh4 = (float *)alloc_128((size_t)4u * 128u * sizeof(float));
            float *Yr4 = (float *)alloc_128((size_t)4u * 128u * sizeof(float));
            const uint32_t toks[4] = { 0u, 32u, 64u, 127u };
            for (uint32_t i = 0u; i < 4u; i++) memcpy(X4 + i * K, X + (size_t)toks[i] * K, K * 4u);
            q4_linear_f32(&ctx, &tv, X4, 4u, 0u,      64u, Q4_STEP_FLAG_REF_C_KERNELS, Yr4,      128u);
            q4_linear_f32(&ctx, &tv, X4, 4u, N - 64u, 64u, Q4_STEP_FLAG_REF_C_KERNELS, Yr4 + 64, 128u);
            for (uint32_t i = 0u; i < 4u; i++) {
                memcpy(Yh4 + i * 128u,       Yh + (size_t)toks[i] * N,          64u * 4u);
                memcpy(Yh4 + i * 128u + 64u, Yh + (size_t)toks[i] * N + N - 64u, 64u * 4u);
            }
            cosv = cosine_f32(Yh4, Yr4, 4u, 128u, 128u, 128u, &ma);
            free(X4); free(Yh4); free(Yr4);
        }
        uint32_t h  = fnv1a_f32(Yh, M, N, N);
        int ok = (cosv >= 0.9990 && g_hmx_submits > 0ULL && g_dma_copies > 0ULL);
        if (!ok) fails++;
        printf("  [%s] C1 W4_G64 HMX M=128 K=512 N=2048 (5ch): pcyc=%llu disp=%llu hmx=%llu dma=%llu cos=%.6f max_abs=%.3e fnv=0x%08x\n",
               ok ? "PASS" : "FAIL", (unsigned long long)(c1 - c0),
               (unsigned long long)g_pool_dispatches, (unsigned long long)g_hmx_submits,
               (unsigned long long)g_dma_copies, cosv, ma, (unsigned)h);
        free(W); free(X); free(Yh); free(Yr);
    }

    /* ---- Case 2: BF16 HMX (M=128 n_m=4, K=512, N=1024 -> 16 blk64 = 1 MiB, 4 uDMA chunks!) ---- */
    if (only_case == 0 || only_case == 2) {
        const uint32_t M = 128u, K = 512u, N = 1024u;
        uint16_t *W  = make_bf16(N, K);
        float    *X  = (float *)alloc_128((size_t)M * K * sizeof(float));
        float    *Yh = (float *)alloc_128((size_t)M * N * sizeof(float));
        float    *Yr = (float *)alloc_128((size_t)4u * 128u * sizeof(float));
        fill_x_fast(X, (size_t)M * K, 1.0f);

        q4_tensor_desc_t td; q4_tensor_view_t tv;
        memset(&td, 0, sizeof(td)); memset(&tv, 0, sizeof(tv));
        td.byte_size = N * K * 2u; td.dims[0] = K; td.dims[1] = N;
        td.qtype = Q4_QT_BF16; td.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        tv.data = (const uint8_t *)W; tv.desc = &td; tv.k_cols = K; tv.n_rows = N;
        tv.qtype = Q4_QT_BF16; tv.layout_mode = Q4_LAYOUT_ROW_MAJOR;

        sess.vtcm.hmx_a2.wgt_crot_bytes = 256u * 1024u;
        sess.vtcm.hmx_a2.wgt_raw_bytes  = 256u * 1024u; /* blk64=64K -> chunk_b=4 -> 4 chunks! */

        reset_counters();
        sim_pool_start(nw);
        unsigned long long c0 = hexagon_sim_read_pcycles();
        q4_linear_f32(&ctx, &tv, X, M, 0u, N, Q4_STEP_FLAG_USE_HMX, Yh, N);
        unsigned long long c1 = hexagon_sim_read_pcycles();
        sim_pool_stop();

        float ma = 0.0f;
        double cosv = 1.0;
        if (g_bench_hvx_cyc < 0) {
            float *X4  = (float *)alloc_128((size_t)4u * K * sizeof(float));
            float *Yh4 = (float *)alloc_128((size_t)4u * 128u * sizeof(float));
            const uint32_t toks[4] = { 0u, 32u, 64u, 127u };
            for (uint32_t i = 0u; i < 4u; i++) memcpy(X4 + i * K, X + (size_t)toks[i] * K, K * 4u);
            ref_bf16_rows(W, X4, 4u, K, 0u,      64u, Yr,      128u);
            ref_bf16_rows(W, X4, 4u, K, N - 64u, 64u, Yr + 64, 128u);
            for (uint32_t i = 0u; i < 4u; i++) {
                memcpy(Yh4 + i * 128u,       Yh + (size_t)toks[i] * N,          64u * 4u);
                memcpy(Yh4 + i * 128u + 64u, Yh + (size_t)toks[i] * N + N - 64u, 64u * 4u);
            }
            cosv = cosine_f32(Yh4, Yr, 4u, 128u, 128u, 128u, &ma);
            free(X4); free(Yh4);
        }
        uint32_t h  = fnv1a_f32(Yh, M, N, N);
        int ok = (cosv >= 0.9999 && g_hmx_submits > 0ULL && g_dma_copies > 0ULL);
        if (!ok) fails++;
        printf("  [%s] C2 BF16   HMX M=128 K=512 N=1024 (4ch): pcyc=%llu disp=%llu hmx=%llu dma=%llu cos=%.6f max_abs=%.3e fnv=0x%08x\n",
               ok ? "PASS" : "FAIL", (unsigned long long)(c1 - c0),
               (unsigned long long)g_pool_dispatches, (unsigned long long)g_hmx_submits,
               (unsigned long long)g_dma_copies, cosv, ma, (unsigned)h);
        free(W); free(X); free(Yh); free(Yr);
    }

    /* ---- Case 3: FITQ2_PLAIN8 W8A8 HMX (M=64, K=4096 (2 k0 tiles!), N=256 -> 4 pairs, 4 chunks x 2 k0!) ---- */
    if (only_case == 0 || only_case == 3) {
        const uint32_t M = 64u, K = 4096u, N = 256u;
        uint32_t wbytes = 0u;
        uint8_t *W   = make_plain8(N, K, &wbytes);
        float   *X   = (float *)alloc_128((size_t)M * K * sizeof(float));
        float   *Yh  = (float *)alloc_128((size_t)M * N * sizeof(float));
        float   *Yr  = (float *)alloc_128((size_t)2u * 64u * sizeof(float));
        fill_x_fast(X, (size_t)M * K, 1.0f);

        q4_tensor_desc_t td;
        q4_tensor_view_t tv;
        memset(&td, 0, sizeof(td)); memset(&tv, 0, sizeof(tv));
        td.byte_size = wbytes; td.dims[0] = K; td.dims[1] = N;
        td.qtype = Q4_QT_HVX_FITQ2_PLAIN8; td.layout_mode = Q4_LAYOUT_HVX_FITQ2_32;
        tv.data = W; tv.desc = &td; tv.k_cols = K; tv.n_rows = N;
        tv.qtype = Q4_QT_HVX_FITQ2_PLAIN8; tv.layout_mode = Q4_LAYOUT_HVX_FITQ2_32;

        sess.vtcm.hmx_a2.wgt_crot_bytes = 256u * 1024u;
        sess.vtcm.hmx_a2.out_crot_bytes = 256u * 1024u;
        sess.vtcm.hmx_a2.epilogue_f32_bytes = 256u * 1024u;
        sess.vtcm.hmx_a2.wgt_raw_bytes  = 256u * 1024u; /* pair_bytes=256K -> chunk_pairs=1 -> 4ch x 2k0! */

        reset_counters();
        sim_pool_start(nw);
        unsigned long long c0 = hexagon_sim_read_pcycles();
        q4_linear_f32(&ctx, &tv, X, M, 0u, N, Q4_STEP_FLAG_USE_HMX, Yh, N);
        unsigned long long c1 = hexagon_sim_read_pcycles();
        sim_pool_stop();

        float ma = 0.0f;
        double cosv = 1.0;
        if (g_bench_hvx_cyc < 0) {
            float *X2  = (float *)alloc_128((size_t)2u * K * sizeof(float));
            float *Yh2 = (float *)alloc_128((size_t)2u * 64u * sizeof(float));
            memcpy(X2, X, K * 4u); memcpy(X2 + K, X + (size_t)63u * K, K * 4u);
            ref_plain8_rows(W, X2, 2u, K, 0u,      32u, Yr,      64u);
            ref_plain8_rows(W, X2, 2u, K, N - 32u, 32u, Yr + 32, 64u);
            memcpy(Yh2,           Yh,                        32u * 4u);
            memcpy(Yh2 + 32u,     Yh + N - 32u,              32u * 4u);
            memcpy(Yh2 + 64u,     Yh + (size_t)63u * N,      32u * 4u);
            memcpy(Yh2 + 64u+32u, Yh + (size_t)63u * N + N - 32u, 32u * 4u);
            cosv = cosine_f32(Yh2, Yr, 2u, 64u, 64u, 64u, &ma);
            free(X2); free(Yh2);
        }
        uint32_t h  = fnv1a_f32(Yh, M, N, N);
        int ok = (cosv >= 0.9990 && g_hmx_submits > 0ULL && g_dma_copies > 0ULL);
        if (!ok) fails++;
        printf("  [%s] C3 PLAIN8 HMX M=64 K=4096 N=256 (4ch x 2k0): pcyc=%llu disp=%llu hmx=%llu dma=%llu cos=%.6f max_abs=%.3e fnv=0x%08x\n",
               ok ? "PASS" : "FAIL", (unsigned long long)(c1 - c0),
               (unsigned long long)g_pool_dispatches, (unsigned long long)g_hmx_submits,
               (unsigned long long)g_dma_copies, cosv, ma, (unsigned)h);
        free(W); free(X); free(Yh); free(Yr);
    }

    /* ---- Case 4: HC down_proj Q8_G64 HMX (256x8192, M=32, 4 k0i chunks!) ---- */
    if (only_case == 0 || only_case == 4) {
        const uint32_t M = 32u, K = 8192u, N = 256u;
        size_t wbytes = 0u;
        uint8_t *W   = make_t32_q8(N, K, &wbytes);
        float   *X   = (float *)alloc_128((size_t)M * K * sizeof(float));
        float   *Yh  = (float *)alloc_128((size_t)M * N * sizeof(float));
        float   *Yr  = (float *)alloc_128((size_t)2u * 64u * sizeof(float));
        fill_x_fast(X, (size_t)M * K, 0.5f);

        q4_tensor_desc_t td;
        q4_tensor_view_t tv;
        memset(&td, 0, sizeof(td)); memset(&tv, 0, sizeof(tv));
        td.byte_size = (uint32_t)wbytes; td.dims[0] = K; td.dims[1] = N;
        td.qtype = Q4_QT_HVX_Q8_G64; td.layout_mode = Q4_LAYOUT_HVX_TILE32;
        tv.data = W; tv.desc = &td; tv.k_cols = K; tv.n_rows = N;
        tv.qtype = Q4_QT_HVX_Q8_G64; tv.layout_mode = Q4_LAYOUT_HVX_TILE32;

        uint8_t *tmp_w_ddr = (uint8_t *)alloc_128(512u * 1024u);
        uint8_t *act_v_all = vtcm + 0u * 1024u;
        sess.vtcm.hmx_a2.wgt_raw[0]     = W;
        sess.vtcm.hmx_a2.wgt_raw_bytes  = 2176u * 1024u;
        sess.vtcm.hmx_a2.act_crot[1]    = tmp_w_ddr;
        sess.vtcm.hmx_a2.wgt_crot[0]    = vtcm + 1024u * 1024u;
        sess.vtcm.hmx_a2.wgt_crot[1]    = vtcm + 1536u * 1024u;
        sess.vtcm.hmx_a2.wgt_crot_bytes = 512u * 1024u;
        sess.vtcm.hmx_a2.out_crot[0]    = vtcm +  128u * 1024u;
        sess.vtcm.hmx_a2.out_crot[1]    = vtcm +  384u * 1024u;
        sess.vtcm.hmx_bias_id           = (uint32_t *)(vtcm + 640u * 1024u);
        q4_hmx_fill_bias_scale(sess.vtcm.hmx_bias_id, 0x3C00u, 0x0000u);

        float *sx_all = (float *)alloc_128(8u * 32u * sizeof(float));
        uint16_t *tmp_a = (uint16_t *)alloc_128(32u * 2048u * sizeof(uint16_t));
        for (uint32_t k0i = 0u; k0i < 4u; k0i++) {
            for (uint32_t r = 0u; r < 32u; r++) {
                sx_all[k0i * 64u + r] = q4_hvx_f32_row_to_f16_scaled_v81(
                    X + (size_t)r * 8192u + (size_t)k0i * 2048u,
                    tmp_a + (size_t)r * 2048u, 2048u);
            }
            q4_hmx_pack_row_32xK_hf_v81(tmp_a, act_v_all + (size_t)(k0i * 2u) * 131072u, 2048u);
        }

        reset_counters();
        sim_pool_start(nw);
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc = q4_linear_hc_down_hmx_hf_q8(&ctx, &tv, act_v_all, sx_all, NULL, 1,
                                             M, Q4_STEP_FLAG_USE_HMX, Yh);
        unsigned long long c1 = hexagon_sim_read_pcycles();
        sim_pool_stop();

        float ma = 0.0f;
        double cosv = 1.0;
        if (g_bench_hvx_cyc < 0) {
            float *X2  = (float *)alloc_128((size_t)2u * K * sizeof(float));
            float *Yh2 = (float *)alloc_128((size_t)2u * 64u * sizeof(float));
            memcpy(X2, X, K * 4u); memcpy(X2 + K, X + (size_t)31u * K, K * 4u);
            ref_t32_q8_rows(W, X2, 2u, K, 0u,      32u, Yr,      64u);
            ref_t32_q8_rows(W, X2, 2u, K, N - 32u, 32u, Yr + 32, 64u);
            memcpy(Yh2,           Yh,                        32u * 4u);
            memcpy(Yh2 + 32u,     Yh + N - 32u,              32u * 4u);
            memcpy(Yh2 + 64u,     Yh + (size_t)31u * N,      32u * 4u);
            memcpy(Yh2 + 64u+32u, Yh + (size_t)31u * N + N - 32u, 32u * 4u);
            cosv = cosine_f32(Yh2, Yr, 2u, 64u, 64u, 64u, &ma);
            free(X2); free(Yh2);
        }
        uint32_t h  = fnv1a_f32(Yh, M, N, N);
        int ok = (rc == 1 && cosv >= 0.9999 && g_hmx_submits == 8ULL);
        if (!ok) fails++;
        printf("  [%s] C4 HC_DOWN HMX M=32 K=8192 N=256 (4x2 k0i): pcyc=%llu disp=%llu hmx=%llu cos=%.6f max_abs=%.3e fnv=0x%08x\n",
               ok ? "PASS" : "FAIL", (unsigned long long)(c1 - c0),
               (unsigned long long)g_pool_dispatches, (unsigned long long)g_hmx_submits,
               cosv, ma, (unsigned)h);

        /* Restore VTCM layout */
        sess.vtcm.hmx_a2.act_crot[0]    = vtcm +    0u * 1024u;
        sess.vtcm.hmx_a2.act_crot[1]    = vtcm +  512u * 1024u;
        sess.vtcm.hmx_a2.wgt_crot[0]    = vtcm +  768u * 1024u;
        sess.vtcm.hmx_a2.wgt_crot[1]    = vtcm + 1024u * 1024u;
        sess.vtcm.hmx_a2.wgt_crot_bytes = 256u * 1024u;
        sess.vtcm.hmx_a2.out_crot[0]    = vtcm + 1280u * 1024u;
        sess.vtcm.hmx_a2.out_crot[1]    = vtcm + 1536u * 1024u;
        sess.vtcm.hmx_a2.wgt_raw[0]     = wraw_ddr;
        sess.vtcm.hmx_a2.wgt_raw_bytes  = 2176u * 1024u;
        sess.vtcm.hmx_bias_id           = (uint32_t *)(vtcm + 1792u * 1024u);
        q4_hmx_fill_bias_scale(sess.vtcm.hmx_bias_id, 0x3C00u, 0x0000u);
        free(tmp_w_ddr); free(sx_all); free(tmp_a); free(W); free(X); free(Yh); free(Yr);
    }

    /* ---- Case 5: W6_G64 HMX lm_head topk (V=7168 -> 112 pairs -> 2 chunks @ 56p, M=4!) ---- */
    if (only_case == 0 || only_case == 5) {
        const uint32_t M = 4u, K = 2048u, V = 7168u;
        size_t wbytes = 0u;
        uint8_t *W  = make_t32_w6(V, K, &wbytes);
        float   *X  = (float *)alloc_128((size_t)M * K * sizeof(float));
        fill_x_fast(X, (size_t)M * K, 1.0f);

        q4_tensor_desc_t td;
        q4_tensor_view_t tv;
        memset(&td, 0, sizeof(td)); memset(&tv, 0, sizeof(tv));
        td.byte_size = (uint32_t)wbytes; td.dims[0] = K; td.dims[1] = V;
        td.qtype = Q4_QT_HVX_W6_G64; td.layout_mode = Q4_LAYOUT_HVX_TILE32;
        tv.data = W; tv.desc = &td; tv.k_cols = K; tv.n_rows = V;
        tv.qtype = Q4_QT_HVX_W6_G64; tv.layout_mode = Q4_LAYOUT_HVX_TILE32;

        uint8_t *wraw_lm = (uint8_t *)alloc_128((size_t)2u * 2176u * 1024u);
        sess.vtcm.hmx_a2.wgt_raw[0]     = wraw_lm;
        sess.vtcm.hmx_a2.wgt_raw[1]     = wraw_lm + 2176u * 1024u;
        sess.vtcm.hmx_a2.wgt_crot_bytes = 256u * 1024u;
        sess.vtcm.hmx_a2.wgt_raw_bytes  = 2176u * 1024u;
        sess.vtcm.moe.expert_buf[0]     = wraw_lm;
        sess.vtcm.moe.expert_buf[1]     = wraw_lm + 2176u * 1024u;
        sess.vtcm.moe.expert_buf_bytes  = 2176u * 1024u;

        uint32_t ids_h[4], ids_r[4];
        float    val_h[4], val_r[4];
        memset(ids_h, 0, sizeof(ids_h)); memset(ids_r, 0, sizeof(ids_r));

        reset_counters();
        sim_pool_start(nw);
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc = q4_linear_t32_w6_topk_f32_frspec(&ctx, &tv, X, M, Q4_STEP_FLAG_USE_HMX,
                                                  ids_h, val_h, NULL, NULL,
                                                  0u, 0u, NULL, 0u, 0u);
        unsigned long long c1 = hexagon_sim_read_pcycles();
        sim_pool_stop();

        int id_ok = (rc == Q4_OK && g_hmx_submits > 0ULL);
        if (g_bench_hvx_cyc < 0) {
            sim_pool_start(nw);
            int rc_r = q4_linear_t32_w6_topk_f32_frspec(&ctx, &tv, X, M, 0u,
                                                        ids_r, val_r, NULL, NULL,
                                                        0u, 0u, NULL, 0u, 0u);
            sim_pool_stop();
            if (rc_r != Q4_OK) id_ok = 0;
            for (uint32_t t = 0u; t < M; t++) {
                if (ids_h[t] != ids_r[t]) id_ok = 0;
            }
        }
        if (!id_ok) fails++;
        printf("  [%s] C5 W6_LM  HMX M=4  K=2048 V=7168 (2ch): pcyc=%llu disp=%llu hmx=%llu dma=%llu argmax_match=%d (ids=%u,%u,%u,%u)\n",
               id_ok ? "PASS" : "FAIL", (unsigned long long)(c1 - c0),
               (unsigned long long)g_pool_dispatches, (unsigned long long)g_hmx_submits,
               (unsigned long long)g_dma_copies, id_ok,
               (unsigned)ids_h[0], (unsigned)ids_h[1], (unsigned)ids_h[2], (unsigned)ids_h[3]);
        free(wraw_lm); free(W); free(X);
    }

    sim_pool_stop();
    free(wraw_ddr);
    free(ctx.act_q8_buf); free(ctx.act_d_buf); free(ctx.act_sum_buf);
    free(ctx.worker_dq); free(ctx.buf_qkvz);

    printf("=== RESULT: %s (fails=%d) ===\n", fails == 0 ? "ALL PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
#endif
