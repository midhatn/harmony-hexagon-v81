/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_math.c — Shared Multi-Threaded CPU/NEON & Hexagon HMX Neural Primitives
 *
 * Exact FP32-accumulated linear algebra for Harmony Image Engine v1.5.0:
 *   - Quantized GEMM: BF16, FP8_E4M3 (per-row / G64), HVX_Q8_G64, HVX_W4_G64
 *     with automatic Hexagon HMX FastRPC offload + 8-thread blocked 4x4 CPU/NEON.
 *   - Exact RMSNorm, affine-free LayerNorm, SiLU, SwiGLU.
 *   - Interleaved 3D/4D mRoPE, full 1D NeoX RoPE, and Partial-64 NeoX RoPE
 *     (BailingMoeV2 partial_rotary_factor = 0.5).
 *   - Multi-head / GQA Flash-style FP32 attention (full bidirectional, causal,
 *     zero-masked padding) with Hexagon SageAttention v1 offload.
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"
#include "q4_img_flux2k_v8.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * 1. Exact IEEE FP16 / FP8_E4M3FN / Scale Exponent Decoding Tables
 * ========================================================================= */

static float          g_fp8_e4m3_lut[256];
static pthread_once_t g_fp8_lut_once = PTHREAD_ONCE_INIT;

static void init_fp8_e4m3_lut(void) {
    for (uint32_t code = 0u; code < 256u; code++) {
        const float sign = (code & 0x80u) ? -1.0f : 1.0f;
        const uint32_t exp = (code >> 3) & 0x0Fu;
        const uint32_t man = code & 0x07u;
        float val = 0.0f;
        if (exp == 0x0Fu && man == 0x07u) {
            val = 0.0f; /* E4M3FN NaN sanitized to 0 (matches HVX kernel) */
        } else if (exp == 0u) {
            val = ldexpf((float)man, -9); /* subnormal: man * 2^-9 */
        } else {
            val = ldexpf((float)(8u + man), (int)exp - 10); /* (1 + man/8) * 2^(exp-7) */
        }
        g_fp8_e4m3_lut[code] = sign * val;
    }
}

float q4_img_fp8_e4m3_to_f32(uint8_t code) {
    pthread_once(&g_fp8_lut_once, init_fp8_e4m3_lut);
    return g_fp8_e4m3_lut[code];
}

float q4_img_fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t frac = (uint32_t)(h & 0x03FFu);
    uint32_t fbits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            fbits = sign;
        } else {
            float v = ldexpf((float)frac, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        fbits = sign | 0x7F800000u | (frac << 13);
    } else {
        fbits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    memcpy(&out, &fbits, sizeof(out));
    return out;
}

static float exp2_neg_bias(int8_t bias) {
    return (bias == 0) ? 1.0f : ldexpf(1.0f, -(int)bias);
}

static uint16_t rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static float rd_f32_le(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* =========================================================================
 * 2. Lightweight Portable Thread Count & Parallel Worker Helper
 * ========================================================================= */

uint32_t q4_img_num_cpu_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1L) return 1u;
    if (n > 8L) return 8u;
    return (uint32_t)n;
}

typedef void (*par_fn_t)(void *arg, uint32_t tid, uint32_t n_threads);

typedef struct par_slot {
    par_fn_t fn;
    void    *arg;
    uint32_t tid;
    uint32_t n_threads;
} par_slot_t;

static void *par_trampoline(void *p) {
    par_slot_t *s = (par_slot_t *)p;
    s->fn(s->arg, s->tid, s->n_threads);
    return NULL;
}

/* Persistent 7-worker CPU thread pool: eliminates >5,000 pthread_create/join stalls! */
typedef struct img_tpool {
    pthread_mutex_t dispatch_mu;
    pthread_mutex_t mu;
    pthread_cond_t  start_cv;
    pthread_cond_t  done_cv;
    pthread_t       ths[7];
    uint32_t        n_workers;
    uint64_t        gen;
    par_fn_t        fn;
    void           *arg;
    uint32_t        active_nt;
    uint32_t        done_cnt;
    bool            inited;
} img_tpool_t;

static img_tpool_t    g_img_pool;
static pthread_once_t g_img_pool_once = PTHREAD_ONCE_INIT;

static void *img_tpool_worker(void *p) {
    const uint32_t tid = (uint32_t)(uintptr_t)p;
    uint64_t seen_gen = 0ULL;
    for (;;) {
        pthread_mutex_lock(&g_img_pool.mu);
        while (g_img_pool.gen == seen_gen) {
            pthread_cond_wait(&g_img_pool.start_cv, &g_img_pool.mu);
        }
        seen_gen = g_img_pool.gen;
        par_fn_t fn      = g_img_pool.fn;
        void    *arg     = g_img_pool.arg;
        uint32_t nt      = g_img_pool.active_nt;
        pthread_mutex_unlock(&g_img_pool.mu);

        if (tid < nt && fn) {
            fn(arg, tid, nt);
        }

        pthread_mutex_lock(&g_img_pool.mu);
        g_img_pool.done_cnt++;
        if (g_img_pool.done_cnt >= g_img_pool.n_workers) {
            pthread_cond_signal(&g_img_pool.done_cv);
        }
        pthread_mutex_unlock(&g_img_pool.mu);
    }
    return NULL;
}

static void img_tpool_init_once(void) {
    memset(&g_img_pool, 0, sizeof(g_img_pool));
    pthread_mutex_init(&g_img_pool.dispatch_mu, NULL);
    pthread_mutex_init(&g_img_pool.mu, NULL);
    pthread_cond_init(&g_img_pool.start_cv, NULL);
    pthread_cond_init(&g_img_pool.done_cv, NULL);
    uint32_t nt = q4_img_num_cpu_threads();
    if (nt > 8u) nt = 8u;
    uint32_t nw = (nt > 1u) ? (nt - 1u) : 0u;
    for (uint32_t i = 0u; i < nw; i++) {
        if (pthread_create(&g_img_pool.ths[i], NULL, img_tpool_worker,
                           (void *)(uintptr_t)(i + 1u)) != 0) {
            break;
        }
        pthread_detach(g_img_pool.ths[i]);
        g_img_pool.n_workers++;
    }
    g_img_pool.inited = true;
}

static void run_parallel(uint32_t n_tasks, par_fn_t fn, void *arg) {
    uint32_t nt = q4_img_num_cpu_threads();
    if (n_tasks < nt) nt = n_tasks;
    if (nt <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    pthread_once(&g_img_pool_once, img_tpool_init_once);
    if (g_img_pool.inited && g_img_pool.n_workers > 0u &&
        pthread_mutex_trylock(&g_img_pool.dispatch_mu) == 0) {
        if (nt > g_img_pool.n_workers + 1u) nt = g_img_pool.n_workers + 1u;
        pthread_mutex_lock(&g_img_pool.mu);
        g_img_pool.fn        = fn;
        g_img_pool.arg       = arg;
        g_img_pool.active_nt = nt;
        g_img_pool.done_cnt  = 0u;
        g_img_pool.gen++;
        pthread_cond_broadcast(&g_img_pool.start_cv);
        pthread_mutex_unlock(&g_img_pool.mu);

        fn(arg, 0u, nt);

        pthread_mutex_lock(&g_img_pool.mu);
        while (g_img_pool.done_cnt < g_img_pool.n_workers) {
            pthread_cond_wait(&g_img_pool.done_cv, &g_img_pool.mu);
        }
        pthread_mutex_unlock(&g_img_pool.mu);
        pthread_mutex_unlock(&g_img_pool.dispatch_mu);
        return;
    }

    /* Fallback if called reentrantly/concurrently while pool is active */
    pthread_t  ths[8];
    par_slot_t slots[8];
    for (uint32_t t = 1u; t < nt; t++) {
        slots[t].fn        = fn;
        slots[t].arg       = arg;
        slots[t].tid       = t;
        slots[t].n_threads = nt;
        if (pthread_create(&ths[t], NULL, par_trampoline, &slots[t]) != 0) {
            for (uint32_t j = 1u; j < t; j++) pthread_join(ths[j], NULL);
            for (uint32_t j = t; j < nt; j++) fn(arg, j, nt);
            fn(arg, 0u, nt);
            return;
        }
    }
    fn(arg, 0u, nt);
    for (uint32_t t = 1u; t < nt; t++) {
        pthread_join(ths[t], NULL);
    }
}

void q4_img_parallel_run(uint32_t n_tasks, q4_img_par_fn fn, void *arg) {
    if (!fn || n_tasks == 0u) return;
    run_parallel(n_tasks, fn, arg);
}

/* =========================================================================
 * 3. Row Dequantizers (Exact Match to dsp_img/img_gemm.c & pack_image_q4img.py)
 * ========================================================================= */

static inline bool q4_img_mul_u64_ok(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool q4_img_add_u64_ok(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline bool q4_img_align128_u64_ok(uint64_t v, uint64_t *out) {
    if (v > UINT64_MAX - 127ULL) return false;
    *out = (v + 127ULL) & ~127ULL;
    return true;
}

/* Compute exact minimum valid byte size for non-CROTON_V2 2D weight tensors.
 * Returns false on invalid/unknown qtype, zero dimensions, or 64-bit overflow. */
static bool q4_img_td_min_bytes(const q4_img_tensor_desc_t *td, uint64_t *out_min_bytes) {
    if (!td || !out_min_bytes) return false;
    const uint64_t N = (uint64_t)td->dims[0];
    const uint64_t K = (uint64_t)td->dims[1];
    if (N == 0ULL || K == 0ULL) return false;

    if (td->qtype == (uint16_t)Q4_QT_F32) {
        uint64_t nk = 0ULL, tot = 0ULL;
        if (!q4_img_mul_u64_ok(N, K, &nk) || !q4_img_mul_u64_ok(nk, (uint64_t)sizeof(float), &tot)) {
            return false;
        }
        *out_min_bytes = tot;
        return true;
    }
    if (td->qtype == (uint16_t)Q4_QT_BF16) {
        uint64_t nk = 0ULL, tot = 0ULL;
        if (!q4_img_mul_u64_ok(N, K, &nk) || !q4_img_mul_u64_ok(nk, (uint64_t)sizeof(uint16_t), &tot)) {
            return false;
        }
        *out_min_bytes = tot;
        return true;
    }
    if (td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3 ||
        (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 && td->layout_mode == (uint8_t)Q4_LAYOUT_ROW_MAJOR)) {
        uint64_t q_bytes = 0ULL, scale_off = 0ULL, s_cnt = 0ULL, s_bytes = 0ULL, s_end = 0ULL;
        if (!q4_img_mul_u64_ok(N, K, &q_bytes)) return false;
        if (td->plane_off[1] != 0u) {
            scale_off = (uint64_t)td->plane_off[1];
        } else {
            if (!q4_img_align128_u64_ok(q_bytes, &scale_off)) return false;
        }
        if (td->plane_off[2] == 64u) {
            const uint64_t ng = (K + 63ULL) >> 6;
            if (!q4_img_mul_u64_ok(N, ng, &s_cnt)) return false;
        } else {
            s_cnt = N;
        }
        if (!q4_img_mul_u64_ok(s_cnt, (uint64_t)sizeof(float), &s_bytes) ||
            !q4_img_add_u64_ok(scale_off, s_bytes, &s_end)) {
            return false;
        }
        *out_min_bytes = (s_end > q_bytes) ? s_end : q_bytes;
        return true;
    }
    if (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64) {
        const uint64_t ng       = (K + 63ULL) >> 6;
        const uint64_t tile_q_b = 32ULL * K;
        const uint64_t tile_s_b = 32ULL * ng * 2ULL;
        uint64_t tile_b = 0ULL, last_tile_off = 0ULL, sr_base = 0ULL, sr_end = 0ULL;
        if (!q4_img_add_u64_ok(tile_q_b, tile_s_b, &tile_b)) return false;
        const uint64_t last_tile = (N - 1ULL) >> 5;
        const uint64_t last_r1   = ((N - 1ULL) & 31ULL) + 1ULL;
        if (!q4_img_mul_u64_ok(last_tile, tile_b, &last_tile_off) ||
            !q4_img_add_u64_ok(last_tile_off, tile_q_b, &sr_base) ||
            !q4_img_add_u64_ok(sr_base, last_r1 * ng * 2ULL, &sr_end)) {
            return false;
        }
        *out_min_bytes = sr_end;
        return true;
    }
    if (td->qtype == (uint16_t)Q4_QT_HVX_W4_G64) {
        const uint64_t ng       = (K + 63ULL) >> 6;
        const uint64_t row_q_b  = (K + 1ULL) >> 1;
        const uint64_t tile_q_b = 32ULL * row_q_b;
        const uint64_t tile_s_b = 32ULL * ng * 2ULL;
        uint64_t tile_b = 0ULL, last_tile_off = 0ULL, sr_base = 0ULL, sr_end = 0ULL;
        if (!q4_img_add_u64_ok(tile_q_b, tile_s_b, &tile_b)) return false;
        const uint64_t last_tile = (N - 1ULL) >> 5;
        const uint64_t last_r1   = ((N - 1ULL) & 31ULL) + 1ULL;
        if (!q4_img_mul_u64_ok(last_tile, tile_b, &last_tile_off) ||
            !q4_img_add_u64_ok(last_tile_off, tile_q_b, &sr_base) ||
            !q4_img_add_u64_ok(sr_base, last_r1 * ng * 2ULL, &sr_end)) {
            return false;
        }
        *out_min_bytes = sr_end;
        return true;
    }
    return false;
}

void q4_img_dequant_weight_row(const q4_img_tensor_desc_t *td,
                               const uint8_t *w_bytes,
                               uint32_t row,
                               float *out_row) {
    if (!td || !w_bytes || !out_row || td->dims[1] == 0u) return;
    const uint32_t K = td->dims[1];
    /* Fail closed on zero/overflowing byte_size or out-of-range row (never widen 0 -> SIZE_MAX). */
    if (td->byte_size == 0ULL || td->byte_size > (uint64_t)SIZE_MAX ||
        (td->dims[0] > 0u && row >= td->dims[0])) {
        memset(out_row, 0, (size_t)K * sizeof(float));
        return;
    }
    const float inv_sh = exp2_neg_bias(td->scale_exp_bias);
    const size_t max_bytes = (size_t)td->byte_size;

    if (td->qtype == (uint16_t)Q4_QT_F32) {
        const uint64_t row_b = (uint64_t)K * (uint64_t)sizeof(float);
        uint64_t off = 0ULL;
        if (!q4_img_mul_u64_ok((uint64_t)row, row_b, &off) ||
            off > (uint64_t)max_bytes || row_b > (uint64_t)max_bytes - off) {
            memset(out_row, 0, (size_t)K * sizeof(float));
            return;
        }
        memcpy(out_row, w_bytes + (size_t)off, (size_t)row_b);
        return;
    }
    if (td->qtype == (uint16_t)Q4_QT_BF16) {
        const uint64_t row_b = (uint64_t)K * (uint64_t)sizeof(uint16_t);
        uint64_t off = 0ULL;
        if (!q4_img_mul_u64_ok((uint64_t)row, row_b, &off) ||
            off > (uint64_t)max_bytes || row_b > (uint64_t)max_bytes - off) {
            memset(out_row, 0, (size_t)K * sizeof(float));
            return;
        }
        const uint16_t *src = (const uint16_t *)(w_bytes + (size_t)off);
        for (uint32_t k = 0u; k < K; k++) out_row[k] = q4_img_bf16_to_f32(src[k]);
        return;
    }
    if (td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3) {
        uint64_t q_off = 0ULL;
        if (!q4_img_mul_u64_ok((uint64_t)row, (uint64_t)K, &q_off) ||
            q_off > (uint64_t)max_bytes || (uint64_t)K > (uint64_t)max_bytes - q_off) {
            memset(out_row, 0, (size_t)K * sizeof(float));
            return;
        }
        const uint8_t *qrow = w_bytes + (size_t)q_off;
        uint64_t scale_off = 0ULL;
        if (td->plane_off[1] != 0u) {
            scale_off = (uint64_t)td->plane_off[1];
        } else {
            uint64_t nk = 0ULL;
            if (!q4_img_mul_u64_ok((uint64_t)td->dims[0], (uint64_t)K, &nk) ||
                !q4_img_align128_u64_ok(nk, &scale_off)) {
                memset(out_row, 0, (size_t)K * sizeof(float));
                return;
            }
        }
        const uint32_t sg = td->plane_off[2];
        if (sg == 64u) {
            const uint32_t ng = (uint32_t)(((uint64_t)K + 63ULL) >> 6);
            uint64_t row_s_b = 0ULL, sr_off = 0ULL;
            if (!q4_img_mul_u64_ok((uint64_t)row, (uint64_t)ng * (uint64_t)sizeof(float), &row_s_b) ||
                !q4_img_add_u64_ok(scale_off, row_s_b, &sr_off)) {
                memset(out_row, 0, (size_t)K * sizeof(float));
                return;
            }
            for (uint32_t g = 0u; g < ng; g++) {
                const uint32_t c0  = g * 64u;
                const uint32_t rem = K - c0;
                const uint32_t cnt = (rem < 64u) ? rem : 64u;
                uint64_t s_pos = 0ULL;
                if (q4_img_add_u64_ok(sr_off, (uint64_t)g * (uint64_t)sizeof(float), &s_pos) &&
                    s_pos <= (uint64_t)max_bytes &&
                    (uint64_t)sizeof(float) <= (uint64_t)max_bytes - s_pos) {
                    const float s = rd_f32_le(w_bytes + (size_t)s_pos) * inv_sh;
                    q4_arm64_fp8_e4m3_unpack_f32(qrow + c0, out_row + c0, cnt, s);
                } else {
                    memset(out_row + c0, 0, (size_t)cnt * sizeof(float));
                }
            }
        } else {
            uint64_t s_pos = 0ULL;
            if (q4_img_add_u64_ok(scale_off, (uint64_t)row * (uint64_t)sizeof(float), &s_pos) &&
                s_pos <= (uint64_t)max_bytes &&
                (uint64_t)sizeof(float) <= (uint64_t)max_bytes - s_pos) {
                const float s = rd_f32_le(w_bytes + (size_t)s_pos) * inv_sh;
                q4_arm64_fp8_e4m3_unpack_f32(qrow, out_row, K, s);
            } else {
                memset(out_row, 0, (size_t)K * sizeof(float));
            }
        }
        return;
    }
    if (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64) {
        if (td->layout_mode == (uint8_t)Q4_LAYOUT_ROW_MAJOR) {
            /* #1199/#1200 Chained-K Q8_ROW (+ optional FWHT-64):
             * int8_t[N, K] at plane_off[0]=0, float32 scales at plane_off[1]=align128(N*K) */
            uint64_t q_off = 0ULL;
            if (!q4_img_mul_u64_ok((uint64_t)row, (uint64_t)K, &q_off) ||
                q_off > (uint64_t)max_bytes || (uint64_t)K > (uint64_t)max_bytes - q_off) {
                memset(out_row, 0, (size_t)K * sizeof(float));
                return;
            }
            const int8_t *qrow = (const int8_t *)(w_bytes + (size_t)q_off);
            uint64_t scale_off = 0ULL;
            if (td->plane_off[1] != 0u) {
                scale_off = (uint64_t)td->plane_off[1];
            } else {
                uint64_t nk = 0ULL;
                if (!q4_img_mul_u64_ok((uint64_t)td->dims[0], (uint64_t)K, &nk) ||
                    !q4_img_align128_u64_ok(nk, &scale_off)) {
                    memset(out_row, 0, (size_t)K * sizeof(float));
                    return;
                }
            }
            const uint32_t sg = td->plane_off[2];
            if (sg == 64u) {
                const uint32_t ng = (uint32_t)(((uint64_t)K + 63ULL) >> 6);
                uint64_t row_s_b = 0ULL, sr_off = 0ULL;
                if (!q4_img_mul_u64_ok((uint64_t)row, (uint64_t)ng * (uint64_t)sizeof(float), &row_s_b) ||
                    !q4_img_add_u64_ok(scale_off, row_s_b, &sr_off)) {
                    memset(out_row, 0, (size_t)K * sizeof(float));
                    return;
                }
                for (uint32_t g = 0u; g < ng; g++) {
                    const uint32_t c0  = g * 64u;
                    const uint32_t rem = K - c0;
                    const uint32_t cnt = (rem < 64u) ? rem : 64u;
                    uint64_t s_pos = 0ULL;
                    if (q4_img_add_u64_ok(sr_off, (uint64_t)g * (uint64_t)sizeof(float), &s_pos) &&
                        s_pos <= (uint64_t)max_bytes &&
                        (uint64_t)sizeof(float) <= (uint64_t)max_bytes - s_pos) {
                        const float s = rd_f32_le(w_bytes + (size_t)s_pos) * inv_sh;
                        const int8_t *qg = qrow + c0;
                        float *og = out_row + c0;
                        for (uint32_t i = 0u; i < cnt; i++) og[i] = (float)qg[i] * s;
                    } else {
                        memset(out_row + c0, 0, (size_t)cnt * sizeof(float));
                    }
                }
            } else {
                uint64_t s_pos = 0ULL;
                if (q4_img_add_u64_ok(scale_off, (uint64_t)row * (uint64_t)sizeof(float), &s_pos) &&
                    s_pos <= (uint64_t)max_bytes &&
                    (uint64_t)sizeof(float) <= (uint64_t)max_bytes - s_pos) {
                    const float s = rd_f32_le(w_bytes + (size_t)s_pos) * inv_sh;
                    for (uint32_t k = 0u; k < K; k++) out_row[k] = (float)qrow[k] * s;
                } else {
                    memset(out_row, 0, (size_t)K * sizeof(float));
                }
            }
            return;
        }
        const uint32_t tile_idx = row >> 5;
        const uint32_t r        = row & 31u;
        const uint64_t ng64     = ((uint64_t)K + 63ULL) >> 6;
        const uint32_t ng       = (uint32_t)ng64;
        const uint64_t tile_q_b = 32ULL * (uint64_t)K;
        const uint64_t tile_s_b = 32ULL * ng64 * 2ULL;
        uint64_t tile_b = 0ULL, tile_off = 0ULL, qr_off = 0ULL, sr_off = 0ULL;
        memset(out_row, 0, (size_t)K * sizeof(float));
        if (!q4_img_add_u64_ok(tile_q_b, tile_s_b, &tile_b) ||
            !q4_img_mul_u64_ok((uint64_t)tile_idx, tile_b, &tile_off) ||
            !q4_img_add_u64_ok(tile_off, (uint64_t)r * (uint64_t)K, &qr_off) ||
            !q4_img_add_u64_ok(tile_off, tile_q_b + (uint64_t)r * ng64 * 2ULL, &sr_off)) {
            return;
        }
        for (uint32_t g = 0u; g < ng; g++) {
            const uint32_t c0  = g * 64u;
            const uint32_t rem = K - c0;
            const uint32_t cnt = (rem < 64u) ? rem : 64u;
            uint64_t s_pos = 0ULL, q_pos = 0ULL;
            if (!q4_img_add_u64_ok(sr_off, (uint64_t)g * 2ULL, &s_pos) ||
                !q4_img_add_u64_ok(qr_off, (uint64_t)c0, &q_pos) ||
                s_pos > (uint64_t)max_bytes || 2ULL > (uint64_t)max_bytes - s_pos ||
                q_pos > (uint64_t)max_bytes || (uint64_t)cnt > (uint64_t)max_bytes - q_pos) {
                continue;
            }
            const float s = q4_img_fp16_to_f32(rd_u16_le(w_bytes + (size_t)s_pos)) * inv_sh;
            const int8_t *qg = (const int8_t *)(w_bytes + (size_t)q_pos);
            float *og = out_row + c0;
            for (uint32_t i = 0u; i < cnt; i++) og[i] = (float)qg[i] * s;
        }
        return;
    }
    if (td->qtype == (uint16_t)Q4_QT_HVX_W4_G64) {
        const uint32_t tile_idx = row >> 5;
        const uint32_t r        = row & 31u;
        const uint64_t ng64     = ((uint64_t)K + 63ULL) >> 6;
        const uint32_t ng       = (uint32_t)ng64;
        const uint64_t row_q_b  = ((uint64_t)K + 1ULL) >> 1;
        const uint64_t tile_q_b = 32ULL * row_q_b;
        const uint64_t tile_s_b = 32ULL * ng64 * 2ULL;
        uint64_t tile_b = 0ULL, tile_off = 0ULL, qr_off = 0ULL, sr_off = 0ULL;
        memset(out_row, 0, (size_t)K * sizeof(float));
        if (!q4_img_add_u64_ok(tile_q_b, tile_s_b, &tile_b) ||
            !q4_img_mul_u64_ok((uint64_t)tile_idx, tile_b, &tile_off) ||
            !q4_img_add_u64_ok(tile_off, (uint64_t)r * row_q_b, &qr_off) ||
            !q4_img_add_u64_ok(tile_off, tile_q_b + (uint64_t)r * ng64 * 2ULL, &sr_off) ||
            qr_off >= (uint64_t)max_bytes) {
            return;
        }
        const uint64_t avail_row_b = (uint64_t)max_bytes - qr_off;
        const uint64_t row_end = qr_off + ((row_q_b < avail_row_b) ? row_q_b : avail_row_b);
        for (uint32_t c = 0u; c < K; c += 256u) {
            const uint32_t g0      = c >> 6;
            const uint64_t blk_off = qr_off + (uint64_t)(c >> 1);
            if (blk_off >= row_end) break;
            const size_t rem_b = (size_t)(row_end - blk_off);

            float sc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t j = 0u; j < 4u; j++) {
                if (g0 + j < ng) {
                    uint64_t s_pos = 0ULL;
                    if (q4_img_add_u64_ok(sr_off, (uint64_t)(g0 + j) * 2ULL, &s_pos) &&
                        s_pos <= (uint64_t)max_bytes && 2ULL <= (uint64_t)max_bytes - s_pos) {
                        sc[j] = q4_img_fp16_to_f32(rd_u16_le(w_bytes + (size_t)s_pos)) * inv_sh;
                    }
                }
            }

            const uint8_t *blk = w_bytes + (size_t)blk_off;
            if (c + 256u <= K && rem_b >= 128u) {
                for (uint32_t i = 0u; i < 64u; i++) {
                    const uint8_t b0 = blk[i];
                    const uint8_t b1 = blk[i + 64u];
                    out_row[c + i]        = sc[0] * (float)(2 * (int)(b0 & 0x0Fu) - 15);
                    out_row[c + 64u + i]  = sc[1] * (float)(2 * (int)(b1 & 0x0Fu) - 15);
                    out_row[c + 128u + i] = sc[2] * (float)(2 * (int)(b0 >> 4)    - 15);
                    out_row[c + 192u + i] = sc[3] * (float)(2 * (int)(b1 >> 4)    - 15);
                }
            } else if (rem_b >= 128u) {
                for (uint32_t i = 0u; i < 64u; i++) {
                    const uint8_t b0 = blk[i];
                    const uint8_t b1 = blk[i + 64u];
                    if (c + i < K)        out_row[c + i]        = sc[0] * (float)(2 * (int)(b0 & 0x0Fu) - 15);
                    if (c + 64u + i < K)  out_row[c + 64u + i]  = sc[1] * (float)(2 * (int)(b1 & 0x0Fu) - 15);
                    if (c + 128u + i < K) out_row[c + 128u + i] = sc[2] * (float)(2 * (int)(b0 >> 4)    - 15);
                    if (c + 192u + i < K) out_row[c + 192u + i] = sc[3] * (float)(2 * (int)(b1 >> 4)    - 15);
                }
            } else {
                const uint32_t rem_k = K - c;
                for (uint32_t j = 0u; j < rem_k; j++) {
                    const size_t bi = (size_t)(j >> 1);
                    if (bi >= rem_b) break;
                    const uint8_t bv = blk[bi];
                    const int q = (j & 1u) ? (int)(bv >> 4) : (int)(bv & 0x0Fu);
                    const uint32_t gj = j >> 6;
                    out_row[c + j] = sc[gj] * (float)(2 * q - 15);
                }
            }
        }
        return;
    }
    memset(out_row, 0, (size_t)K * sizeof(float));
}

/* =========================================================================
 * 4. Multi-Threaded Blocked 4x4 FP32 GEMM (CPU/NEON) & Quantized Dispatch
 * ========================================================================= */

typedef struct f32_gemm_job {
    const float *X;       /* [M, K] */
    const float *W;       /* [N, K] */
    const float *bias;    /* optional [N] */
    float       *Y;       /* [M, y_stride] */
    uint32_t     M;
    uint32_t     N;
    uint32_t     K;
    uint32_t     y_stride;
    bool         accum;
} f32_gemm_job_t;

static void f32_gemm_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f32_gemm_job_t *j = (const f32_gemm_job_t *)arg;
    const uint32_t M = j->M, N = j->N, K = j->K, ys = j->y_stride;
    const uint32_t n_start = (uint32_t)(((uint64_t)N * tid) / nt);
    const uint32_t n_end   = (uint32_t)(((uint64_t)N * (tid + 1u)) / nt);

    uint32_t n = n_start;
    for (; n + 4u <= n_end; n += 4u) {
        const float *w0 = j->W + (size_t)(n + 0u) * K;
        const float *w1 = j->W + (size_t)(n + 1u) * K;
        const float *w2 = j->W + (size_t)(n + 2u) * K;
        const float *w3 = j->W + (size_t)(n + 3u) * K;
        const float b0 = j->bias ? j->bias[n + 0u] : 0.0f;
        const float b1 = j->bias ? j->bias[n + 1u] : 0.0f;
        const float b2 = j->bias ? j->bias[n + 2u] : 0.0f;
        const float b3 = j->bias ? j->bias[n + 3u] : 0.0f;

        uint32_t m = 0u;
        for (; m + 4u <= M; m += 4u) {
            const float *x0 = j->X + (size_t)(m + 0u) * K;
            const float *x1 = j->X + (size_t)(m + 1u) * K;
            const float *x2 = j->X + (size_t)(m + 2u) * K;
            const float *x3 = j->X + (size_t)(m + 3u) * K;

            float c00 = b0, c01 = b1, c02 = b2, c03 = b3;
            float c10 = b0, c11 = b1, c12 = b2, c13 = b3;
            float c20 = b0, c21 = b1, c22 = b2, c23 = b3;
            float c30 = b0, c31 = b1, c32 = b2, c33 = b3;
            uint32_t k = 0u;
#if defined(__aarch64__)
            float32x4_t v00 = vdupq_n_f32(0.0f), v01 = v00, v02 = v00, v03 = v00;
            float32x4_t v10 = v00, v11 = v00, v12 = v00, v13 = v00;
            float32x4_t v20 = v00, v21 = v00, v22 = v00, v23 = v00;
            float32x4_t v30 = v00, v31 = v00, v32 = v00, v33 = v00;
            for (; k + 4u <= K; k += 4u) {
                const float32x4_t a0 = vld1q_f32(x0 + k);
                const float32x4_t a1 = vld1q_f32(x1 + k);
                const float32x4_t a2 = vld1q_f32(x2 + k);
                const float32x4_t a3 = vld1q_f32(x3 + k);
                const float32x4_t r0 = vld1q_f32(w0 + k);
                const float32x4_t r1 = vld1q_f32(w1 + k);
                const float32x4_t r2 = vld1q_f32(w2 + k);
                const float32x4_t r3 = vld1q_f32(w3 + k);
                v00 = vfmaq_f32(v00, a0, r0); v01 = vfmaq_f32(v01, a0, r1);
                v02 = vfmaq_f32(v02, a0, r2); v03 = vfmaq_f32(v03, a0, r3);
                v10 = vfmaq_f32(v10, a1, r0); v11 = vfmaq_f32(v11, a1, r1);
                v12 = vfmaq_f32(v12, a1, r2); v13 = vfmaq_f32(v13, a1, r3);
                v20 = vfmaq_f32(v20, a2, r0); v21 = vfmaq_f32(v21, a2, r1);
                v22 = vfmaq_f32(v22, a2, r2); v23 = vfmaq_f32(v23, a2, r3);
                v30 = vfmaq_f32(v30, a3, r0); v31 = vfmaq_f32(v31, a3, r1);
                v32 = vfmaq_f32(v32, a3, r2); v33 = vfmaq_f32(v33, a3, r3);
            }
            c00 += vaddvq_f32(v00); c01 += vaddvq_f32(v01); c02 += vaddvq_f32(v02); c03 += vaddvq_f32(v03);
            c10 += vaddvq_f32(v10); c11 += vaddvq_f32(v11); c12 += vaddvq_f32(v12); c13 += vaddvq_f32(v13);
            c20 += vaddvq_f32(v20); c21 += vaddvq_f32(v21); c22 += vaddvq_f32(v22); c23 += vaddvq_f32(v23);
            c30 += vaddvq_f32(v30); c31 += vaddvq_f32(v31); c32 += vaddvq_f32(v32); c33 += vaddvq_f32(v33);
#endif
            for (; k < K; k++) {
                const float a0 = x0[k], a1 = x1[k], a2 = x2[k], a3 = x3[k];
                const float v0 = w0[k], v1 = w1[k], v2 = w2[k], v3 = w3[k];
                c00 += a0 * v0; c01 += a0 * v1; c02 += a0 * v2; c03 += a0 * v3;
                c10 += a1 * v0; c11 += a1 * v1; c12 += a1 * v2; c13 += a1 * v3;
                c20 += a2 * v0; c21 += a2 * v1; c22 += a2 * v2; c23 += a2 * v3;
                c30 += a3 * v0; c31 += a3 * v1; c32 += a3 * v2; c33 += a3 * v3;
            }
            float *y0 = j->Y + (size_t)(m + 0u) * ys + n;
            float *y1 = j->Y + (size_t)(m + 1u) * ys + n;
            float *y2 = j->Y + (size_t)(m + 2u) * ys + n;
            float *y3 = j->Y + (size_t)(m + 3u) * ys + n;
            if (j->accum) {
                y0[0] += c00; y0[1] += c01; y0[2] += c02; y0[3] += c03;
                y1[0] += c10; y1[1] += c11; y1[2] += c12; y1[3] += c13;
                y2[0] += c20; y2[1] += c21; y2[2] += c22; y2[3] += c23;
                y3[0] += c30; y3[1] += c31; y3[2] += c32; y3[3] += c33;
            } else {
                y0[0] = c00; y0[1] = c01; y0[2] = c02; y0[3] = c03;
                y1[0] = c10; y1[1] = c11; y1[2] = c12; y1[3] = c13;
                y2[0] = c20; y2[1] = c21; y2[2] = c22; y2[3] = c23;
                y3[0] = c30; y3[1] = c31; y3[2] = c32; y3[3] = c33;
            }
        }
        for (; m < M; m++) {
            const float *xm = j->X + (size_t)m * K;
            float c0 = b0, c1 = b1, c2 = b2, c3 = b3;
            uint32_t k = 0u;
#if defined(__aarch64__)
            float32x4_t q0 = vdupq_n_f32(0.0f), q1 = q0, q2 = q0, q3 = q0;
            for (; k + 4u <= K; k += 4u) {
                const float32x4_t ax = vld1q_f32(xm + k);
                q0 = vfmaq_f32(q0, ax, vld1q_f32(w0 + k));
                q1 = vfmaq_f32(q1, ax, vld1q_f32(w1 + k));
                q2 = vfmaq_f32(q2, ax, vld1q_f32(w2 + k));
                q3 = vfmaq_f32(q3, ax, vld1q_f32(w3 + k));
            }
            c0 += vaddvq_f32(q0); c1 += vaddvq_f32(q1); c2 += vaddvq_f32(q2); c3 += vaddvq_f32(q3);
#endif
            for (; k < K; k++) {
                const float ax = xm[k];
                c0 += ax * w0[k]; c1 += ax * w1[k]; c2 += ax * w2[k]; c3 += ax * w3[k];
            }
            float *ym = j->Y + (size_t)m * ys + n;
            if (j->accum) { ym[0] += c0; ym[1] += c1; ym[2] += c2; ym[3] += c3; }
            else          { ym[0]  = c0; ym[1]  = c1; ym[2]  = c2; ym[3]  = c3; }
        }
    }
    for (; n < n_end; n++) {
        const float *wn = j->W + (size_t)n * K;
        const float bn = j->bias ? j->bias[n] : 0.0f;
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = j->X + (size_t)m * K;
            float acc = bn;
            uint32_t k = 0u;
#if defined(__aarch64__)
            float32x4_t q = vdupq_n_f32(0.0f);
            for (; k + 4u <= K; k += 4u) q = vfmaq_f32(q, vld1q_f32(xm + k), vld1q_f32(wn + k));
            acc += vaddvq_f32(q);
#endif
            for (; k < K; k++) acc += xm[k] * wn[k];
            if (j->accum) j->Y[(size_t)m * ys + n] += acc;
            else          j->Y[(size_t)m * ys + n]  = acc;
        }
    }
}

void q4_img_gemm_f32_mt(const float *X,
                        const float *W,
                        const float *bias,
                        float *Y,
                        uint32_t M,
                        uint32_t N,
                        uint32_t K,
                        uint32_t y_stride,
                        bool accum) {
    if (!X || !W || !Y || M == 0u || N == 0u || K == 0u) return;
    if (y_stride < N) y_stride = N;
    f32_gemm_job_t job = { X, W, bias, Y, M, N, K, y_stride, accum };
    const uint32_t work = (N >= 16u) ? (N / 4u) : 1u;
    run_parallel(work, f32_gemm_worker, &job);
}

/* Tile-wise streaming dequant + 4x4 GEMM: keeps scratch <= 32*K*4 B (~1.5 MB) per thread! */
typedef struct qgemm_job {
    const q4_img_tensor_desc_t *td;
    const uint8_t              *w_bytes;
    const float                *X;
    const float                *bias;
    float                      *Y;
    uint32_t                    M;
    uint32_t                    N;
    uint32_t                    K;
    uint32_t                    y_stride;
    bool                        accum;
    _Atomic int                 err;
} qgemm_job_t;

static void qgemm_worker(void *arg, uint32_t tid, uint32_t nt) {
    qgemm_job_t *j = (qgemm_job_t *)arg;
    const uint32_t M = j->M, N = j->N, K = j->K, ys = j->y_stride;
    const uint32_t n_start = (uint32_t)(((uint64_t)N * tid) / nt);
    const uint32_t n_end   = (uint32_t)(((uint64_t)N * (tid + 1u)) / nt);
    if (n_start >= n_end) return;

    /* Direct zero-scratch ARM64 NEON W4_G64 dot fast path for low-batch (M <= 4) */
    if (j->td->qtype == (uint16_t)Q4_QT_HVX_W4_G64 && M <= 4u && (K & 255u) == 0u) {
        const float inv_sh = exp2_neg_bias(j->td->scale_exp_bias);
        const uint32_t ng  = K >> 6;
        const size_t tile_b = (size_t)17u * K;
        for (uint32_t n = n_start; n < n_end; n++) {
            const uint32_t tile_idx = n >> 5;
            const uint32_t r        = n & 31u;
            const uint8_t *tile     = j->w_bytes + (size_t)tile_idx * tile_b;
            const uint8_t *qr       = tile + (size_t)r * (K >> 1);
            const uint16_t *sr      = (const uint16_t *)(tile + (size_t)16u * K + (size_t)r * ng * 2u);
            const float bn          = j->bias ? j->bias[n] : 0.0f;
            for (uint32_t m = 0u; m < M; m++) {
                float acc = bn + q4_arm64_dequant_w4g64_dot_f32(qr, sr, j->X + (size_t)m * K, K, inv_sh);
                if (j->accum) j->Y[(size_t)m * ys + n] += acc;
                else          j->Y[(size_t)m * ys + n]  = acc;
            }
        }
        return;
    }

    /* Direct zero-scratch 8T ARM64 NEON BF16 matvec fast path for low-batch (M <= 4,
     * e.g. Ming M=1 adaLN_w 15360x256: ~0.08 ms on 8T Oryon vs ~1.5 ms FastRPC BF16-HMX!) */
    if (j->td->qtype == (uint16_t)Q4_QT_BF16 && M <= 4u) {
        const uint16_t *w_rows = (const uint16_t *)j->w_bytes + (size_t)n_start * K;
        const float    *b_rows = j->bias ? (j->bias + n_start) : NULL;
        const uint32_t  nr     = n_end - n_start;
        for (uint32_t m = 0u; m < M; m++) {
            q4_arm64_bf16_matvec_f32(w_rows,
                                     j->X + (size_t)m * K,
                                     b_rows,
                                     j->Y + (size_t)m * ys + n_start,
                                     nr, K, j->accum ? 1u : 0u);
        }
        return;
    }

    float *w_blk = (float *)malloc((size_t)4u * K * sizeof(float));
    if (!w_blk) {
        atomic_store_explicit(&j->err, Q4_IMG_ERR_OOM, memory_order_relaxed);
        return;
    }

    uint32_t n = n_start;
    for (; n + 4u <= n_end; n += 4u) {
        float *w0 = w_blk + (size_t)0u * K;
        float *w1 = w_blk + (size_t)1u * K;
        float *w2 = w_blk + (size_t)2u * K;
        float *w3 = w_blk + (size_t)3u * K;
        q4_img_dequant_weight_row(j->td, j->w_bytes, n + 0u, w0);
        q4_img_dequant_weight_row(j->td, j->w_bytes, n + 1u, w1);
        q4_img_dequant_weight_row(j->td, j->w_bytes, n + 2u, w2);
        q4_img_dequant_weight_row(j->td, j->w_bytes, n + 3u, w3);
        const float b0 = j->bias ? j->bias[n + 0u] : 0.0f;
        const float b1 = j->bias ? j->bias[n + 1u] : 0.0f;
        const float b2 = j->bias ? j->bias[n + 2u] : 0.0f;
        const float b3 = j->bias ? j->bias[n + 3u] : 0.0f;

        uint32_t m = 0u;
        for (; m + 4u <= M; m += 4u) {
            const float *x0 = j->X + (size_t)(m + 0u) * K;
            const float *x1 = j->X + (size_t)(m + 1u) * K;
            const float *x2 = j->X + (size_t)(m + 2u) * K;
            const float *x3 = j->X + (size_t)(m + 3u) * K;
            float c00 = b0, c01 = b1, c02 = b2, c03 = b3;
            float c10 = b0, c11 = b1, c12 = b2, c13 = b3;
            float c20 = b0, c21 = b1, c22 = b2, c23 = b3;
            float c30 = b0, c31 = b1, c32 = b2, c33 = b3;
            uint32_t k = 0u;
#if defined(__aarch64__)
            float32x4_t v00 = vdupq_n_f32(0.0f), v01 = v00, v02 = v00, v03 = v00;
            float32x4_t v10 = v00, v11 = v00, v12 = v00, v13 = v00;
            float32x4_t v20 = v00, v21 = v00, v22 = v00, v23 = v00;
            float32x4_t v30 = v00, v31 = v00, v32 = v00, v33 = v00;
            for (; k + 4u <= K; k += 4u) {
                const float32x4_t a0 = vld1q_f32(x0 + k);
                const float32x4_t a1 = vld1q_f32(x1 + k);
                const float32x4_t a2 = vld1q_f32(x2 + k);
                const float32x4_t a3 = vld1q_f32(x3 + k);
                const float32x4_t r0 = vld1q_f32(w0 + k);
                const float32x4_t r1 = vld1q_f32(w1 + k);
                const float32x4_t r2 = vld1q_f32(w2 + k);
                const float32x4_t r3 = vld1q_f32(w3 + k);
                v00 = vfmaq_f32(v00, a0, r0); v01 = vfmaq_f32(v01, a0, r1);
                v02 = vfmaq_f32(v02, a0, r2); v03 = vfmaq_f32(v03, a0, r3);
                v10 = vfmaq_f32(v10, a1, r0); v11 = vfmaq_f32(v11, a1, r1);
                v12 = vfmaq_f32(v12, a1, r2); v13 = vfmaq_f32(v13, a1, r3);
                v20 = vfmaq_f32(v20, a2, r0); v21 = vfmaq_f32(v21, a2, r1);
                v22 = vfmaq_f32(v22, a2, r2); v23 = vfmaq_f32(v23, a2, r3);
                v30 = vfmaq_f32(v30, a3, r0); v31 = vfmaq_f32(v31, a3, r1);
                v32 = vfmaq_f32(v32, a3, r2); v33 = vfmaq_f32(v33, a3, r3);
            }
            c00 += vaddvq_f32(v00); c01 += vaddvq_f32(v01); c02 += vaddvq_f32(v02); c03 += vaddvq_f32(v03);
            c10 += vaddvq_f32(v10); c11 += vaddvq_f32(v11); c12 += vaddvq_f32(v12); c13 += vaddvq_f32(v13);
            c20 += vaddvq_f32(v20); c21 += vaddvq_f32(v21); c22 += vaddvq_f32(v22); c23 += vaddvq_f32(v23);
            c30 += vaddvq_f32(v30); c31 += vaddvq_f32(v31); c32 += vaddvq_f32(v32); c33 += vaddvq_f32(v33);
#endif
            for (; k < K; k++) {
                const float a0 = x0[k], a1 = x1[k], a2 = x2[k], a3 = x3[k];
                const float v0 = w0[k], v1 = w1[k], v2 = w2[k], v3 = w3[k];
                c00 += a0 * v0; c01 += a0 * v1; c02 += a0 * v2; c03 += a0 * v3;
                c10 += a1 * v0; c11 += a1 * v1; c12 += a1 * v2; c13 += a1 * v3;
                c20 += a2 * v0; c21 += a2 * v1; c22 += a2 * v2; c23 += a2 * v3;
                c30 += a3 * v0; c31 += a3 * v1; c32 += a3 * v2; c33 += a3 * v3;
            }
            float *y0 = j->Y + (size_t)(m + 0u) * ys + n;
            float *y1 = j->Y + (size_t)(m + 1u) * ys + n;
            float *y2 = j->Y + (size_t)(m + 2u) * ys + n;
            float *y3 = j->Y + (size_t)(m + 3u) * ys + n;
            if (j->accum) {
                y0[0] += c00; y0[1] += c01; y0[2] += c02; y0[3] += c03;
                y1[0] += c10; y1[1] += c11; y1[2] += c12; y1[3] += c13;
                y2[0] += c20; y2[1] += c21; y2[2] += c22; y2[3] += c23;
                y3[0] += c30; y3[1] += c31; y3[2] += c32; y3[3] += c33;
            } else {
                y0[0] = c00; y0[1] = c01; y0[2] = c02; y0[3] = c03;
                y1[0] = c10; y1[1] = c11; y1[2] = c12; y1[3] = c13;
                y2[0] = c20; y2[1] = c21; y2[2] = c22; y2[3] = c23;
                y3[0] = c30; y3[1] = c31; y3[2] = c32; y3[3] = c33;
            }
        }
        for (; m < M; m++) {
            const float *xm = j->X + (size_t)m * K;
            float c0 = b0, c1 = b1, c2 = b2, c3 = b3;
            uint32_t k = 0u;
#if defined(__aarch64__)
            float32x4_t q0 = vdupq_n_f32(0.0f), q1 = q0, q2 = q0, q3 = q0;
            for (; k + 4u <= K; k += 4u) {
                const float32x4_t ax = vld1q_f32(xm + k);
                q0 = vfmaq_f32(q0, ax, vld1q_f32(w0 + k));
                q1 = vfmaq_f32(q1, ax, vld1q_f32(w1 + k));
                q2 = vfmaq_f32(q2, ax, vld1q_f32(w2 + k));
                q3 = vfmaq_f32(q3, ax, vld1q_f32(w3 + k));
            }
            c0 += vaddvq_f32(q0); c1 += vaddvq_f32(q1); c2 += vaddvq_f32(q2); c3 += vaddvq_f32(q3);
#endif
            for (; k < K; k++) {
                const float ax = xm[k];
                c0 += ax * w0[k]; c1 += ax * w1[k]; c2 += ax * w2[k]; c3 += ax * w3[k];
            }
            float *ym = j->Y + (size_t)m * ys + n;
            if (j->accum) { ym[0] += c0; ym[1] += c1; ym[2] += c2; ym[3] += c3; }
            else          { ym[0]  = c0; ym[1]  = c1; ym[2]  = c2; ym[3]  = c3; }
        }
    }
    for (; n < n_end; n++) {
        q4_img_dequant_weight_row(j->td, j->w_bytes, n, w_blk);
        const float bn = j->bias ? j->bias[n] : 0.0f;
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = j->X + (size_t)m * K;
            float acc = bn;
            uint32_t k = 0u;
#if defined(__aarch64__)
            float32x4_t q = vdupq_n_f32(0.0f);
            for (; k + 4u <= K; k += 4u) q = vfmaq_f32(q, vld1q_f32(xm + k), vld1q_f32(w_blk + k));
            acc += vaddvq_f32(q);
#endif
            for (; k < K; k++) acc += xm[k] * w_blk[k];
            if (j->accum) j->Y[(size_t)m * ys + n] += acc;
            else          j->Y[(size_t)m * ys + n]  = acc;
        }
    }
    free(w_blk);
}

static inline float cv2_read_svd_u16_host(const uint8_t *p, uint16_t svd_qtype) {
    uint16_t bits = 0u;
    memcpy(&bits, p, sizeof(bits));
    return (svd_qtype == (uint16_t)Q4_QT_BF16)
         ? q4_img_bf16_to_f32(bits)
         : q4_img_flux2k_v8_f16_to_f32(bits);
}

static inline float cv2_dot_f32_neon(const float *a, const float *b, uint32_t K) {
    float acc = 0.0f;
    uint32_t k = 0u;
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (; k + 8u <= K; k += 8u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + k),      vld1q_f32(b + k));
        s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4u), vld1q_f32(b + k + 4u));
    }
    s0 = vaddq_f32(s0, s1);
    for (; k + 4u <= K; k += 4u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + k), vld1q_f32(b + k));
    }
    acc = vaddvq_f32(s0);
#endif
    for (; k < K; k++) acc += a[k] * b[k];
    return acc;
}

typedef struct cv2_svd_proj_host_job {
    const float *X;       /* [M, K] */
    const float *b_row;   /* [K] */
    float       *Z;       /* [M, R] */
    uint32_t     M;
    uint32_t     K;
    uint32_t     R;
    uint32_t     r_idx;
} cv2_svd_proj_host_job_t;

static void cv2_svd_proj_host_worker(void *arg, uint32_t tid, uint32_t nt) {
    const cv2_svd_proj_host_job_t *j = (const cv2_svd_proj_host_job_t *)arg;
    const uint32_t m0 = (uint32_t)(((uint64_t)j->M * tid) / nt);
    const uint32_t m1 = (uint32_t)(((uint64_t)j->M * (tid + 1u)) / nt);
    for (uint32_t m = m0; m < m1; m++) {
        j->Z[(size_t)m * j->R + j->r_idx] = cv2_dot_f32_neon(j->X + (size_t)m * j->K, j->b_row, j->K);
    }
}

static int cv2_svd_proj_b_cpu_mt(const float *X, const uint8_t *b_base, float *Z,
                                 uint32_t M, uint32_t K, uint32_t R, uint16_t svd_qtype) {
    float *b_f32 = (float *)calloc((size_t)K, sizeof(float));
    if (!b_f32) return Q4_IMG_ERR_OOM;
    for (uint32_t r = 0u; r < R; r++) {
        const uint8_t *br = b_base + (size_t)r * K * 2u;
        for (uint32_t k = 0u; k < K; k++) {
            b_f32[k] = cv2_read_svd_u16_host(br + (size_t)k * 2u, svd_qtype);
        }
        cv2_svd_proj_host_job_t job = { X, b_f32, Z, M, K, R, r };
        q4_img_parallel_run((M >= 16u) ? M : 1u, cv2_svd_proj_host_worker, &job);
    }
    free(b_f32);
    return Q4_IMG_OK;
}

typedef struct cv2_stream_gemm_job {
    const q4_hmx_cv2_hdr_t *h;
    const uint8_t          *blob;
    const float            *bias;
    const float            *X;       /* [M, K] */
    const float            *Z;       /* optional [M, R] */
    float                  *Y;       /* [M, y_stride] */
    uint32_t                M;
    uint32_t                N;
    uint32_t                K;
    uint32_t                y_stride;
    bool                    accum;
    _Atomic int             err;
} cv2_stream_gemm_job_t;

static void cv2_stream_gemm_worker(void *arg, uint32_t tid, uint32_t nt) {
    cv2_stream_gemm_job_t *j = (cv2_stream_gemm_job_t *)arg;
    const uint32_t N  = j->N;
    const uint32_t K  = j->K;
    const uint32_t M  = j->M;
    const uint32_t ys = j->y_stride;
    const uint32_t R  = ((j->h->flags & Q4_HMX_CV2_FLAG_HAS_SVD) != 0u) ? (uint32_t)j->h->svd_rank : 0u;
    const bool use_fwht = ((j->h->flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u);
    const uint32_t r0 = (uint32_t)(((uint64_t)N * tid) / nt);
    const uint32_t r1 = (uint32_t)(((uint64_t)N * (tid + 1u)) / nt);
    if (r0 >= r1) return;

    /* Per-thread tiny row-tile buffer: 4 * K * 4 B (48 KiB @ K=3072 -> < 512 KiB across 8T!). */
    const size_t w_floats = (size_t)4u * K;
    float *w_tile = (float *)calloc(w_floats + (use_fwht ? (size_t)K : 0u), sizeof(float));
    if (!w_tile) {
        atomic_store_explicit(&j->err, Q4_IMG_ERR_OOM, memory_order_release);
        return;
    }
    float *tmp_k = use_fwht ? (w_tile + w_floats) : NULL;
    float  a_tile[4][128] = { { 0.0f } };
    const uint8_t *a_base = (R > 0u) ? (j->blob + j->h->svd_a_off) : NULL;

    for (uint32_t n = r0; n < r1; n += 4u) {
        const uint32_t nr = (n + 4u <= r1) ? 4u : (r1 - n);
        for (uint32_t t = 0u; t < nr; t++) {
            if (q4_img_flux2k_v8_dequant_cv2_row(j->h, j->blob, n + t,
                                                 w_tile + (size_t)t * K, tmp_k) != Q4_OK) {
                atomic_store_explicit(&j->err, Q4_IMG_ERR_FORMAT, memory_order_release);
                free(w_tile);
                return;
            }
            if (R > 0u && R <= 128u) {
                const uint8_t *an = a_base + (size_t)(n + t) * R * 2u;
                for (uint32_t ri = 0u; ri < R; ri++) {
                    a_tile[t][ri] = cv2_read_svd_u16_host(an + (size_t)ri * 2u, j->h->svd_qtype);
                }
            }
        }
        const float *w0 = w_tile;
        const float *w1 = (nr > 1u) ? (w_tile + (size_t)1u * K) : w0;
        const float *w2 = (nr > 2u) ? (w_tile + (size_t)2u * K) : w0;
        const float *w3 = (nr > 3u) ? (w_tile + (size_t)3u * K) : w0;
        const float b0 = j->bias ? j->bias[n + 0u] : 0.0f;
        const float b1 = (j->bias && nr > 1u) ? j->bias[n + 1u] : 0.0f;
        const float b2 = (j->bias && nr > 2u) ? j->bias[n + 2u] : 0.0f;
        const float b3 = (j->bias && nr > 3u) ? j->bias[n + 3u] : 0.0f;

        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = j->X + (size_t)m * K;
            float s0 = b0, s1 = b1, s2 = b2, s3 = b3;
            uint32_t k = 0u;
#if defined(__aarch64__)
            if (nr == 4u) {
                float32x4_t q0 = vdupq_n_f32(0.0f), q1 = q0, q2 = q0, q3 = q0;
                for (; k + 4u <= K; k += 4u) {
                    float32x4_t vx = vld1q_f32(xm + k);
                    q0 = vfmaq_f32(q0, vx, vld1q_f32(w0 + k));
                    q1 = vfmaq_f32(q1, vx, vld1q_f32(w1 + k));
                    q2 = vfmaq_f32(q2, vx, vld1q_f32(w2 + k));
                    q3 = vfmaq_f32(q3, vx, vld1q_f32(w3 + k));
                }
                s0 += vaddvq_f32(q0); s1 += vaddvq_f32(q1);
                s2 += vaddvq_f32(q2); s3 += vaddvq_f32(q3);
            }
#endif
            for (; k < K; k++) {
                const float xk = xm[k];
                s0 += xk * w0[k];
                if (nr > 1u) s1 += xk * w1[k];
                if (nr > 2u) s2 += xk * w2[k];
                if (nr > 3u) s3 += xk * w3[k];
            }
            if (R > 0u && j->Z) {
                const float *zm = j->Z + (size_t)m * R;
                if (R <= 128u) {
                    s0 += cv2_dot_f32_neon(zm, a_tile[0], R);
                    if (nr > 1u) s1 += cv2_dot_f32_neon(zm, a_tile[1], R);
                    if (nr > 2u) s2 += cv2_dot_f32_neon(zm, a_tile[2], R);
                    if (nr > 3u) s3 += cv2_dot_f32_neon(zm, a_tile[3], R);
                } else {
                    for (uint32_t t = 0u; t < nr; t++) {
                        const uint8_t *an = a_base + (size_t)(n + t) * R * 2u;
                        float sv = 0.0f;
                        for (uint32_t ri = 0u; ri < R; ri++) {
                            sv += zm[ri] * cv2_read_svd_u16_host(an + (size_t)ri * 2u, j->h->svd_qtype);
                        }
                        if (t == 0u) s0 += sv;
                        else if (t == 1u) s1 += sv;
                        else if (t == 2u) s2 += sv;
                        else s3 += sv;
                    }
                }
            }
            float *ym = j->Y + (size_t)m * ys + n;
            if (j->accum) {
                ym[0] += s0;
                if (nr > 1u) ym[1] += s1;
                if (nr > 2u) ym[2] += s2;
                if (nr > 3u) ym[3] += s3;
            } else {
                ym[0] = s0;
                if (nr > 1u) ym[1] = s1;
                if (nr > 2u) ym[2] = s2;
                if (nr > 3u) ym[3] = s3;
            }
        }
    }
    free(w_tile);
}

static int cv2_gemm_cpu_streaming_mt(const q4_hmx_cv2_hdr_t *chdr,
                                     const uint8_t *blob,
                                     const float *bias_f32,
                                     const float *X,
                                     float *Y,
                                     uint32_t M,
                                     uint32_t y_stride,
                                     bool accum) {
    const uint32_t N = chdr->n_rows;
    const uint32_t K = chdr->k_cols;
    const uint32_t R = ((chdr->flags & Q4_HMX_CV2_FLAG_HAS_SVD) != 0u) ? (uint32_t)chdr->svd_rank : 0u;

    /* Bound Z scratch strictly <= 256 KiB (e.g. R=32 -> m_chunk=2048 -> 1 single pass!). */
    uint32_t m_chunk = M;
    float   *Z_buf   = NULL;
    if (R > 0u) {
        const uint32_t cap_m = (256u * 1024u) / (R * (uint32_t)sizeof(float));
        m_chunk = (cap_m > 0u && cap_m < M) ? cap_m : M;
        Z_buf = (float *)malloc((size_t)m_chunk * R * sizeof(float));
        if (!Z_buf) return Q4_IMG_ERR_OOM;
    }

    int rc = Q4_IMG_OK;
    for (uint32_t m0 = 0u; m0 < M && rc == Q4_IMG_OK; m0 += m_chunk) {
        const uint32_t mc = (m0 + m_chunk <= M) ? m_chunk : (M - m0);
        const float   *Xm = X + (size_t)m0 * K;
        float         *Ym = Y + (size_t)m0 * y_stride;
        if (R > 0u) {
            rc = cv2_svd_proj_b_cpu_mt(Xm, blob + chdr->svd_b_off, Z_buf, mc, K, R, chdr->svd_qtype);
            if (rc != Q4_IMG_OK) break;
        }
        cv2_stream_gemm_job_t job;
        job.h        = chdr;
        job.blob     = blob;
        job.bias     = bias_f32;
        job.X        = Xm;
        job.Z        = Z_buf;
        job.Y        = Ym;
        job.M        = mc;
        job.N        = N;
        job.K        = K;
        job.y_stride = y_stride;
        job.accum    = accum;
        atomic_init(&job.err, Q4_IMG_OK);
        q4_img_parallel_run((N >= 16u) ? (N >> 2) : 1u, cv2_stream_gemm_worker, &job);
        rc = atomic_load_explicit(&job.err, memory_order_acquire);
    }

    free(Z_buf);
    return rc;
}

typedef struct cv2_etn2_cpu_job {
    const q4_hmx_cv2_hdr_t *h;
    const uint8_t          *blob;
    const float            *X;       /* [M, K] */
    const float            *Z;       /* optional [M, R] */
    float                  *Y_out;   /* [M, y_stride] */
    uint32_t                M;
    uint32_t                y_stride;
    _Atomic int             err;
} cv2_etn2_cpu_job_t;

static void cv2_etn2_cpu_worker(void *arg, uint32_t tid, uint32_t nt) {
    cv2_etn2_cpu_job_t *j = (cv2_etn2_cpu_job_t *)arg;
    const uint32_t n_blk64 = j->h->n_blk64;
    const uint32_t K       = j->h->k_cols;
    const uint32_t M       = j->M;
    const uint32_t ys      = j->y_stride;
    const uint32_t R       = ((j->h->flags & Q4_HMX_CV2_FLAG_HAS_SVD) != 0u) ? (uint32_t)j->h->svd_rank : 0u;
    const bool use_fwht    = ((j->h->flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u);
    const uint32_t b0      = (uint32_t)(((uint64_t)n_blk64 * tid) / nt);
    const uint32_t b1      = (uint32_t)(((uint64_t)n_blk64 * (tid + 1u)) / nt);
    if (b0 >= b1) return;

    /* Per-thread streaming buffer: 2 * K * 4 B (24 KiB @ K=3072 -> < 320 KiB across 8T!). */
    float *w_buf = (float *)calloc((size_t)2u * K + (use_fwht ? (size_t)K : 0u), sizeof(float));
    if (!w_buf) {
        atomic_store_explicit(&j->err, Q4_IMG_ERR_OOM, memory_order_release);
        return;
    }
    float *wg    = w_buf;
    float *wu    = w_buf + K;
    float *tmp_k = use_fwht ? (w_buf + (size_t)2u * K) : NULL;
    float  ag[128] = { 0.0f }, au[128] = { 0.0f };
    const uint8_t *a_base = (R > 0u) ? (j->blob + j->h->svd_a_off) : NULL;

    for (uint32_t b = b0; b < b1; b++) {
        for (uint32_t c = 0u; c < 32u; c++) {
            const uint32_t row_g = b * 64u + c;
            const uint32_t row_u = b * 64u + 32u + c;
            const uint32_t col_o = b * 32u + c;
            if (q4_img_flux2k_v8_dequant_cv2_row(j->h, j->blob, row_g, wg, tmp_k) != Q4_OK ||
                q4_img_flux2k_v8_dequant_cv2_row(j->h, j->blob, row_u, wu, tmp_k) != Q4_OK) {
                atomic_store_explicit(&j->err, Q4_IMG_ERR_FORMAT, memory_order_release);
                free(w_buf);
                return;
            }
            if (R > 0u && R <= 128u) {
                const uint8_t *ang = a_base + (size_t)row_g * R * 2u;
                const uint8_t *anu = a_base + (size_t)row_u * R * 2u;
                for (uint32_t ri = 0u; ri < R; ri++) {
                    ag[ri] = cv2_read_svd_u16_host(ang + (size_t)ri * 2u, j->h->svd_qtype);
                    au[ri] = cv2_read_svd_u16_host(anu + (size_t)ri * 2u, j->h->svd_qtype);
                }
            }
            for (uint32_t m = 0u; m < M; m++) {
                const float *xm = j->X + (size_t)m * K;
                float g = 0.0f, u = 0.0f;
                uint32_t k = 0u;
#if defined(__aarch64__)
                float32x4_t vg0 = vdupq_n_f32(0.0f), vu0 = vg0;
                for (; k + 4u <= K; k += 4u) {
                    float32x4_t vx = vld1q_f32(xm + k);
                    vg0 = vfmaq_f32(vg0, vx, vld1q_f32(wg + k));
                    vu0 = vfmaq_f32(vu0, vx, vld1q_f32(wu + k));
                }
                g = vaddvq_f32(vg0);
                u = vaddvq_f32(vu0);
#endif
                for (; k < K; k++) {
                    const float xk = xm[k];
                    g += xk * wg[k];
                    u += xk * wu[k];
                }
                if (R > 0u && j->Z) {
                    const float *zm = j->Z + (size_t)m * R;
                    if (R <= 128u) {
                        g += cv2_dot_f32_neon(zm, ag, R);
                        u += cv2_dot_f32_neon(zm, au, R);
                    } else {
                        const uint8_t *ang = a_base + (size_t)row_g * R * 2u;
                        const uint8_t *anu = a_base + (size_t)row_u * R * 2u;
                        for (uint32_t ri = 0u; ri < R; ri++) {
                            g += zm[ri] * cv2_read_svd_u16_host(ang + (size_t)ri * 2u, j->h->svd_qtype);
                            u += zm[ri] * cv2_read_svd_u16_host(anu + (size_t)ri * 2u, j->h->svd_qtype);
                        }
                    }
                }
                j->Y_out[(size_t)m * ys + col_o] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
    free(w_buf);
}

int q4_img_cv2_etn2_swiglu_f32(q4_img_fastrpc_t *rpc,
                               const q4_img_tensor_desc_t *td,
                               const uint8_t *w_host,
                               uint64_t w_dsp_va,
                               bool w_is_va40,
                               const float *X,
                               float *Y_out,
                               uint32_t M,
                               uint32_t y_stride,
                               uint64_t *io_pcycles) {
    if (!td || !w_host || !X || !Y_out || M == 0u) return Q4_IMG_ERR_ARG;
    if (td->layout_mode != (uint8_t)Q4_LAYOUT_HMX_CROTON_V2 ||
        td->byte_size < Q4_HMX_CV2_HDR_BYTES || td->byte_size > (uint64_t)SIZE_MAX) {
        return Q4_IMG_ERR_FORMAT;
    }
    const uint32_t N = td->dims[0];
    const uint32_t K = td->dims[1];
    if (N == 0u || K == 0u || !q4_hmx_cv2_etn2_dims_valid(N)) return Q4_IMG_ERR_FORMAT;
    const uint32_t N_out = N >> 1;
    if (y_stride < N_out) y_stride = N_out;

    uint32_t m_done = 0u;
    if (rpc && w_dsp_va != 0ULL && (w_dsp_va & 127ULL) == 0ULL &&
        td->byte_size <= (uint64_t)UINT32_MAX && (K & 127u) == 0u) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(rpc, &caps);
        if (caps.dsp_active) {
            const size_t row_b = ((size_t)K + (size_t)y_stride) * sizeof(float);
            uint32_t m_chunk = (row_b > 0u) ? (uint32_t)((32u * 1024u * 1024u) / row_b) : M;
            if (m_chunk == 0u) m_chunk = 1u;
            if (m_chunk > M)   m_chunk = M;
            if (m_chunk > 64u && m_chunk < M) m_chunk &= ~63u;

            for (uint32_t m0 = 0u; m0 < M; m0 += m_chunk) {
                const uint32_t mc      = (m0 + m_chunk <= M) ? m_chunk : (M - m0);
                const size_t   x_bytes = (size_t)mc * K * sizeof(float);
                const size_t   y_bytes = (size_t)mc * y_stride * sizeof(float);
                const size_t   x_al    = (x_bytes + 4095u) & ~(size_t)4095u;
                const size_t   y_al    = (y_bytes + 4095u) & ~(size_t)4095u;
                void    *io_h  = NULL;
                uint64_t io_va = 0ULL;
                bool     io_40 = false;
                if (q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_ACT, x_al + y_al, false,
                                               &io_h, &io_va, &io_40) != Q4_IMG_OK ||
                    !io_h || io_va == 0ULL || io_40) {
                    break;
                }
                uint8_t *base = (uint8_t *)io_h;
                memcpy(base, X + (size_t)m0 * K, x_bytes);
                q4_img_fastrpc_sync_scratch_rw(rpc, Q4_IMG_RPC_SCRATCH_ACT);

                q4_img_gemm_params_t gp;
                memset(&gp, 0, sizeof(gp));
                gp.w.base_va64      = w_dsp_va;
                gp.w.n_rows         = N;
                gp.w.k_cols         = K;
                gp.w.qtype          = td->qtype;
                gp.w.layout_mode    = td->layout_mode;
                gp.w.scale_exp_bias = td->scale_exp_bias;
                gp.w.flags          = td->flags;
                gp.w.fwht_seed      = td->fwht_seed;
                gp.w.is_va40        = w_is_va40 ? 1u : 0u;
                gp.w.scale_group    = (uint32_t)td->swizzle_id;
                gp.w.reserved1      = (uint32_t)td->byte_size;
                gp.x_va             = io_va;
                gp.y_va             = io_va + x_al;
                gp.m_tokens         = mc;
                gp.y_stride         = y_stride;
                gp.flags            = Q4_IMG_OP_FLAG_ETN2_SWIGLU_F32;

                uint64_t pc = 0ULL;
                int drc = q4_img_fastrpc_gemm(rpc, &gp, &pc);
                if (drc == Q4_IMG_OK) {
                    q4_img_fastrpc_sync_scratch_read(rpc, Q4_IMG_RPC_SCRATCH_ACT);
                    memcpy(Y_out + (size_t)m0 * y_stride, base + x_al, y_bytes);
                    if (io_pcycles) *io_pcycles += pc;
                    m_done = m0 + mc;
                } else if (drc == Q4_IMG_ERR_PREEMPTED || drc == Q4_IMG_ERR_YIELDED) {
                    return drc;
                } else {
                    int32_t err_aee = 0, err_st = 0;
                    q4_img_fastrpc_get_last_error(rpc, &err_aee, &err_st);
                    fprintf(stderr,
                            "[q4-img][WARN] q4_img_fastrpc_gemm(ETN2) failed: rc=%d aee=%d dsp_status=%d "
                            "M=%u(chunk=%u) N=%u K=%u va40=%d (streaming CPU fallback)\n",
                            drc, (int)err_aee, (int)err_st, M, mc, N, K, w_is_va40 ? 1 : 0);
                    break;
                }
            }
            if (m_done == M) return Q4_IMG_OK;
        }
    }

    q4_hmx_cv2_hdr_t chdr;
    if (q4_img_flux2k_v8_verify_cv2_blob(w_host, (size_t)td->byte_size, &chdr) != Q4_OK ||
        chdr.n_rows != N || chdr.k_cols != K ||
        (chdr.flags & Q4_HMX_CV2_FLAG_ETN2_SWIGLU) == 0u) {
        return Q4_IMG_ERR_FORMAT;
    }

    const uint32_t R = ((chdr.flags & Q4_HMX_CV2_FLAG_HAS_SVD) != 0u) ? (uint32_t)chdr.svd_rank : 0u;
    const uint32_t rem_m = M - m_done;
    uint32_t m_chunk = rem_m;
    float   *Z_buf   = NULL;
    if (R > 0u) {
        const uint32_t cap_m = (256u * 1024u) / (R * (uint32_t)sizeof(float));
        m_chunk = (cap_m > 0u && cap_m < rem_m) ? cap_m : rem_m;
        Z_buf = (float *)malloc((size_t)m_chunk * R * sizeof(float));
        if (!Z_buf) return Q4_IMG_ERR_OOM;
    }

    int rc = Q4_IMG_OK;
    for (uint32_t m0 = m_done; m0 < M && rc == Q4_IMG_OK; m0 += m_chunk) {
        const uint32_t mc = (m0 + m_chunk <= M) ? m_chunk : (M - m0);
        const float   *Xm = X + (size_t)m0 * K;
        float         *Ym = Y_out + (size_t)m0 * y_stride;
        if (R > 0u) {
            rc = cv2_svd_proj_b_cpu_mt(Xm, w_host + chdr.svd_b_off, Z_buf, mc, K, R, chdr.svd_qtype);
            if (rc != Q4_IMG_OK) break;
        }
        cv2_etn2_cpu_job_t job;
        job.h        = &chdr;
        job.blob     = w_host;
        job.X        = Xm;
        job.Z        = Z_buf;
        job.Y_out    = Ym;
        job.M        = mc;
        job.y_stride = y_stride;
        atomic_init(&job.err, Q4_IMG_OK);
        q4_img_parallel_run((chdr.n_blk64 >= 2u) ? chdr.n_blk64 : 1u, cv2_etn2_cpu_worker, &job);
        rc = atomic_load_explicit(&job.err, memory_order_acquire);
    }

    free(Z_buf);
    return rc;
}

int q4_img_linear_q(q4_img_fastrpc_t *rpc,
                    const q4_img_tensor_desc_t *td,
                    const uint8_t *w_host,
                    uint64_t w_dsp_va,
                    bool w_is_va40,
                    const float *bias_f32,
                    const float *X,
                    float *Y,
                    uint32_t M,
                    uint32_t y_stride,
                    bool accum,
                    uint64_t *io_pcycles) {
    if (!td || !w_host || !X || !Y || M == 0u) return Q4_IMG_ERR_ARG;
    const uint32_t N = td->dims[0];
    const uint32_t K = td->dims[1];
    if (N == 0u || K == 0u) return Q4_IMG_ERR_ARG;
    if (y_stride < N) y_stride = N;

    /* Q4_HMX_CROTON_V2 (Q4C2) self-describing pre-croutonized blob:
     * 1. Dispatch directly to Hexagon HMX via q4_img_fastrpc_gemm when DSP is active!
     * 2. On genuine CPU-only fallback: verify CRC32 + non-FTZ invariants fail-closed
     *    and execute multi-threaded row-tiled streaming dequant+GEMM (< 1 MiB scratch,
     *    NEVER a 340 MiB full-matrix FP32 malloc!). */
    if (td->layout_mode == (uint8_t)Q4_LAYOUT_HMX_CROTON_V2) {
        if (td->byte_size < Q4_HMX_CV2_HDR_BYTES || td->byte_size > (uint64_t)SIZE_MAX) {
            return Q4_IMG_ERR_FORMAT;
        }
        uint32_t m_done = 0u;
        if (rpc && w_dsp_va != 0ULL && (w_dsp_va & 127ULL) == 0ULL &&
            td->byte_size <= (uint64_t)UINT32_MAX &&
            (N & 63u) == 0u && (K & 127u) == 0u) {
            q4_img_dsp_caps_t caps;
            q4_img_fastrpc_get_caps(rpc, &caps);
            if (caps.dsp_active) {
                const size_t b_bytes = bias_f32 ? ((size_t)N * sizeof(float)) : 0u;
                const size_t b_al    = (b_bytes + 4095u) & ~(size_t)4095u;
                const size_t row_b   = ((size_t)K + (size_t)y_stride) * sizeof(float);
                const size_t budget  = (32u * 1024u * 1024u > b_al + 8192u)
                                     ? (32u * 1024u * 1024u - b_al) : (16u * 1024u * 1024u);
                uint32_t m_chunk = (row_b > 0u) ? (uint32_t)(budget / row_b) : M;
                if (m_chunk == 0u) m_chunk = 1u;
                if (m_chunk > M)   m_chunk = M;
                if (m_chunk > 64u && m_chunk < M) m_chunk &= ~63u;

                for (uint32_t m0 = 0u; m0 < M; m0 += m_chunk) {
                    const uint32_t mc      = (m0 + m_chunk <= M) ? m_chunk : (M - m0);
                    const size_t   x_bytes = (size_t)mc * K * sizeof(float);
                    const size_t   y_bytes = (size_t)mc * y_stride * sizeof(float);
                    const size_t   x_al    = (x_bytes + 4095u) & ~(size_t)4095u;
                    const size_t   y_al    = (y_bytes + 4095u) & ~(size_t)4095u;
                    void    *io_h  = NULL;
                    uint64_t io_va = 0ULL;
                    bool     io_40 = false;
                    if (q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_ACT, x_al + y_al + b_al, false,
                                                   &io_h, &io_va, &io_40) != Q4_IMG_OK ||
                        !io_h || io_va == 0ULL || io_40) {
                        break;
                    }
                    uint8_t *base = (uint8_t *)io_h;
                    memcpy(base, X + (size_t)m0 * K, x_bytes);
                    if (accum) memcpy(base + x_al, Y + (size_t)m0 * y_stride, y_bytes);
                    if (bias_f32) memcpy(base + x_al + y_al, bias_f32, b_bytes);
                    q4_img_fastrpc_sync_scratch_rw(rpc, Q4_IMG_RPC_SCRATCH_ACT);

                    q4_img_gemm_params_t gp;
                    memset(&gp, 0, sizeof(gp));
                    gp.w.base_va64      = w_dsp_va;
                    gp.w.bias_va64      = bias_f32 ? (io_va + x_al + y_al) : 0ULL;
                    gp.w.n_rows         = N;
                    gp.w.k_cols         = K;
                    gp.w.qtype          = td->qtype;
                    gp.w.layout_mode    = td->layout_mode;
                    gp.w.scale_exp_bias = td->scale_exp_bias;
                    gp.w.flags          = td->flags;
                    gp.w.fwht_seed      = td->fwht_seed;
                    gp.w.is_va40        = w_is_va40 ? 1u : 0u;
                    gp.w.scale_group    = (uint32_t)td->swizzle_id;
                    gp.w.reserved1      = (uint32_t)td->byte_size;
                    gp.x_va             = io_va;
                    gp.y_va             = io_va + x_al;
                    gp.m_tokens         = mc;
                    gp.y_stride         = y_stride;
                    gp.flags            = accum ? Q4_IMG_OP_FLAG_ACCUM_Y : 0u;

                    uint64_t pc = 0ULL;
                    int drc = q4_img_fastrpc_gemm(rpc, &gp, &pc);
                    if (drc == Q4_IMG_OK) {
                        q4_img_fastrpc_sync_scratch_read(rpc, Q4_IMG_RPC_SCRATCH_ACT);
                        memcpy(Y + (size_t)m0 * y_stride, base + x_al, y_bytes);
                        if (io_pcycles) *io_pcycles += pc;
                        m_done = m0 + mc;
                    } else if (drc == Q4_IMG_ERR_PREEMPTED || drc == Q4_IMG_ERR_YIELDED) {
                        return drc;
                    } else {
                        int32_t err_aee = 0, err_st = 0;
                        q4_img_fastrpc_get_last_error(rpc, &err_aee, &err_st);
                        fprintf(stderr,
                                "[q4-img][WARN] q4_img_linear_q(Q4C2) FastRPC failed: rc=%d aee=%d dsp_status=%d "
                                "M=%u(chunk=%u) N=%u K=%u va40=%d (streaming CPU fallback)\n",
                                drc, (int)err_aee, (int)err_st, M, mc, N, K, w_is_va40 ? 1 : 0);
                        break;
                    }
                }
                if (m_done == M) return Q4_IMG_OK;
            }
        }

        q4_hmx_cv2_hdr_t chdr;
        if (q4_img_flux2k_v8_verify_cv2_blob(w_host, (size_t)td->byte_size, &chdr) != Q4_OK) {
            return Q4_IMG_ERR_FORMAT;
        }
        if (chdr.n_rows != N || chdr.k_cols != K) return Q4_IMG_ERR_FORMAT;
        return cv2_gemm_cpu_streaming_mt(&chdr, w_host, bias_f32,
                                         X + (size_t)m_done * K,
                                         Y + (size_t)m_done * y_stride,
                                         M - m_done, y_stride, accum);
    }

    /* Fail-closed weight payload bounds validation for all non-CROTON_V2 weights
     * (protects both DSP dispatch, M<=4 NEON fast paths, and row-dequant GEMM workers). */
    {
        uint64_t min_w_bytes = 0ULL;
        if (!q4_img_td_min_bytes(td, &min_w_bytes) ||
            td->byte_size < min_w_bytes ||
            td->byte_size > (uint64_t)SIZE_MAX) {
            return Q4_IMG_ERR_FORMAT;
        }
    }

    /* Tiny M<=4 W4_G64 MoE experts & M<=4 BF16 projections (e.g. M=1 adaLN_w 15360x256)
     * run faster on 8T Oryon ARM64 NEON than 32-row padded FastRPC! */
    const bool cpu_tiny_w4   = (td->qtype == (uint16_t)Q4_QT_HVX_W4_G64 && M <= 4u && (K & 255u) == 0u);
    const bool cpu_tiny_bf16 = (td->qtype == (uint16_t)Q4_QT_BF16 && M <= 4u);
    /* Opportunistic Hexagon HMX dispatch when weight is already mapped in cDSP VA */
    if (!cpu_tiny_w4 && !cpu_tiny_bf16 && rpc && w_dsp_va != 0ULL) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(rpc, &caps);
        const bool k_ok = (td->qtype == (uint16_t)Q4_QT_BF16)
                        ? ((K & 31u) == 0u)
                        : ((K & 63u) == 0u);
        const bool qt_ok = (td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3 ||
                            td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 ||
                            td->qtype == (uint16_t)Q4_QT_HVX_W4_G64 ||
                            td->qtype == (uint16_t)Q4_QT_BF16);
        if (caps.dsp_active && qt_ok && k_ok && (N & 31u) == 0u && M >= 1u) {
            const size_t x_bytes = (size_t)M * K * sizeof(float);
            const size_t y_bytes = (size_t)M * y_stride * sizeof(float);
            const size_t b_bytes = bias_f32 ? ((size_t)N * sizeof(float)) : 0u;
            const size_t x_al    = (x_bytes + 4095u) & ~(size_t)4095u;
            const size_t y_al    = (y_bytes + 4095u) & ~(size_t)4095u;
            const size_t b_al    = (b_bytes + 4095u) & ~(size_t)4095u;
            void *io_h = NULL;
            uint64_t io_va = 0ULL;
            bool io_40 = false;
            if (q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_ACT, x_al + y_al + b_al, false,
                                           &io_h, &io_va, &io_40) == Q4_IMG_OK &&
                io_h && io_va != 0ULL && !io_40) {
                uint8_t *base = (uint8_t *)io_h;
                memcpy(base, X, x_bytes);
                if (accum) memcpy(base + x_al, Y, y_bytes);
                if (bias_f32) memcpy(base + x_al + y_al, bias_f32, b_bytes);
                q4_img_fastrpc_sync_scratch_rw(rpc, Q4_IMG_RPC_SCRATCH_ACT);

                q4_img_gemm_params_t gp;
                memset(&gp, 0, sizeof(gp));
                gp.w.base_va64      = w_dsp_va;
                gp.w.bias_va64      = bias_f32 ? (io_va + x_al + y_al) : 0ULL;
                gp.w.n_rows         = N;
                gp.w.k_cols         = K;
                gp.w.qtype          = td->qtype;
                gp.w.layout_mode    = td->layout_mode;
                gp.w.scale_exp_bias = td->scale_exp_bias;
                gp.w.flags          = td->flags;
                gp.w.fwht_seed      = td->fwht_seed;
                gp.w.is_va40        = w_is_va40 ? 1u : 0u;
                gp.w.scale_group    = td->plane_off[2];
                gp.x_va             = io_va;
                gp.y_va             = io_va + x_al;
                gp.m_tokens         = M;
                gp.y_stride         = y_stride;
                gp.flags            = accum ? Q4_IMG_OP_FLAG_ACCUM_Y : 0u;

                uint64_t pc = 0ULL;
                int drc = q4_img_fastrpc_gemm(rpc, &gp, &pc);
                if (drc == Q4_IMG_OK) {
                    q4_img_fastrpc_sync_scratch_read(rpc, Q4_IMG_RPC_SCRATCH_ACT);
                    memcpy(Y, base + x_al, y_bytes);
                    if (io_pcycles) *io_pcycles += pc;
                    return Q4_IMG_OK;
                }
                if (drc == Q4_IMG_ERR_PREEMPTED || drc == Q4_IMG_ERR_YIELDED) {
                    return drc;
                }
            }
        }
    }

    const float *x_cpu = X;
    float *x_rot = NULL;
    if ((td->flags & Q4_IMG_TFLAG_FWHT64) != 0u && (K & 63u) == 0u) {
        x_rot = (float *)malloc((size_t)M * K * sizeof(float));
        if (!x_rot) return Q4_IMG_ERR_OOM;
        float signs[64];
        const bool use_signs = (td->fwht_seed != 0u);
        if (use_signs) {
            if (td->fwht_seed == Q4_FWHT_SEED_CANONICAL) {
                for (uint32_t i = 0u; i < 64u; i++) {
                    signs[i] = ((Q4_FWHT_SIGN_LO >> i) & 1ULL) ? -1.0f : 1.0f;
                }
            } else {
                uint64_t st = (uint64_t)td->fwht_seed;
                for (uint32_t i = 0u; i < 64u; i++) {
                    uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                    z ^= (z >> 31);
                    signs[i] = (z & 1ULL) ? -1.0f : 1.0f;
                }
            }
        }
        for (uint32_t m = 0u; m < M; m++) {
            float *dst = x_rot + (size_t)m * K;
            memcpy(dst, X + (size_t)m * K, (size_t)K * sizeof(float));
            for (uint32_t b = 0u; b < K; b += 64u) {
                float *p = dst + b;
                if (use_signs) {
                    for (uint32_t i = 0u; i < 64u; i++) p[i] *= signs[i];
                }
                for (uint32_t len = 1u; len < 64u; len <<= 1) {
                    for (uint32_t i = 0u; i < 64u; i += (len << 1)) {
                        for (uint32_t j = 0u; j < len; j++) {
                            float a = p[i + j];
                            float c = p[i + j + len];
                            p[i + j]       = a + c;
                            p[i + j + len] = a - c;
                        }
                    }
                }
                for (uint32_t i = 0u; i < 64u; i++) p[i] *= 0.125f;
            }
        }
        x_cpu = x_rot;
    }

    qgemm_job_t job = { td, w_host, x_cpu, bias_f32, Y, M, N, K, y_stride, accum, 0 };
    atomic_init(&job.err, Q4_IMG_OK);
    const uint32_t work = (N >= 16u) ? (N / 4u) : 1u;
    run_parallel(work, qgemm_worker, &job);
    free(x_rot);
    const int werr = atomic_load_explicit(&job.err, memory_order_relaxed);
    return (werr != Q4_IMG_OK) ? werr : Q4_IMG_OK;
}

/* =========================================================================
 * 5. Exact Norms, Activations, RoPE & Multi-Head / GQA Attention
 * ========================================================================= */

typedef struct rms_rows_job {
    const float *x;
    const float *gamma;
    float       *y;
    uint32_t     n_rows;
    uint32_t     dim;
    float        eps;
    double       inv_d;
} rms_rows_job_t;

static void rms_rows_worker(void *arg, uint32_t tid, uint32_t nt) {
    const rms_rows_job_t *j = (const rms_rows_job_t *)arg;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->n_rows * tid) / nt);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->n_rows * (tid + 1u)) / nt);
    const uint32_t dim = j->dim;
    for (uint32_t r = r0; r < r1; r++) {
        const float *xr = j->x + (size_t)r * dim;
        float       *yr = j->y + (size_t)r * dim;
        double sum_sq = 0.0;
        for (uint32_t i = 0u; i < dim; i++) {
            double v = (double)xr[i];
            sum_sq += v * v;
        }
        const float inv = (float)(1.0 / sqrt(sum_sq * j->inv_d + (double)j->eps));
        uint32_t i = 0u;
#if defined(__aarch64__)
        const float32x4_t v_inv = vdupq_n_f32(inv);
        if (j->gamma) {
            for (; i + 4u <= dim; i += 4u) {
                float32x4_t vx = vld1q_f32(xr + i);
                float32x4_t vg = vld1q_f32(j->gamma + i);
                vst1q_f32(yr + i, vmulq_f32(vmulq_f32(vx, v_inv), vg));
            }
        } else {
            for (; i + 4u <= dim; i += 4u) {
                vst1q_f32(yr + i, vmulq_f32(vld1q_f32(xr + i), v_inv));
            }
        }
#endif
        if (j->gamma) {
            for (; i < dim; i++) yr[i] = xr[i] * inv * j->gamma[i];
        } else {
            for (; i < dim; i++) yr[i] = xr[i] * inv;
        }
    }
}

void q4_img_rmsnorm_rows(const float *x,
                         const float *gamma,
                         float *y,
                         uint32_t n_rows,
                         uint32_t dim,
                         float eps) {
    if (!x || !y || n_rows == 0u || dim == 0u) return;
    rms_rows_job_t job = { x, gamma, y, n_rows, dim, eps, 1.0 / (double)dim };
    run_parallel((n_rows >= 32u) ? 8u : 1u, rms_rows_worker, &job);
}

typedef struct ln_rows_job {
    const float *x;
    float       *y;
    uint32_t     n_rows;
    uint32_t     dim;
    float        eps;
    double       inv_d;
} ln_rows_job_t;

static void ln_rows_worker(void *arg, uint32_t tid, uint32_t nt) {
    const ln_rows_job_t *j = (const ln_rows_job_t *)arg;
    const uint32_t r0  = (uint32_t)(((uint64_t)j->n_rows * tid) / nt);
    const uint32_t r1  = (uint32_t)(((uint64_t)j->n_rows * (tid + 1u)) / nt);
    const uint32_t dim = j->dim;
    for (uint32_t r = r0; r < r1; r++) {
        const float *xr = j->x + (size_t)r * dim;
        float       *yr = j->y + (size_t)r * dim;
        /* Chan-shifted double reduction prevents catastrophic cancellation at +-1e5! */
        const double x_ref = (double)xr[0];
        double sum_d = 0.0;
        for (uint32_t i = 0u; i < dim; i++) sum_d += (double)xr[i] - x_ref;
        const double mean = x_ref + sum_d * j->inv_d;
        double var = 0.0;
        for (uint32_t i = 0u; i < dim; i++) {
            const double d = (double)xr[i] - mean;
            var += d * d;
        }
        const double inv = 1.0 / sqrt(var * j->inv_d + (double)j->eps);
        uint32_t i = 0u;
#if defined(__aarch64__)
        /* NEON fast apply when mean fits safely within FP32 precision without cancellation */
        if (fabs(mean) < 1.0e4) {
            const float32x4_t vm = vdupq_n_f32((float)mean);
            const float32x4_t vi = vdupq_n_f32((float)inv);
            for (; i + 4u <= dim; i += 4u) {
                vst1q_f32(yr + i, vmulq_f32(vsubq_f32(vld1q_f32(xr + i), vm), vi));
            }
        }
#endif
        for (; i < dim; i++) {
            yr[i] = (float)(((double)xr[i] - mean) * inv);
        }
    }
}

void q4_img_layernorm_noaffine_rows(const float *x,
                                    float *y,
                                    uint32_t n_rows,
                                    uint32_t dim,
                                    float eps) {
    if (!x || !y || n_rows == 0u || dim == 0u) return;
    ln_rows_job_t job = { x, y, n_rows, dim, eps, 1.0 / (double)dim };
    run_parallel((n_rows >= 32u) ? 8u : 1u, ln_rows_worker, &job);
}

typedef struct silu_job {
    float  *x;
    size_t  n;
} silu_job_t;

static void silu_worker(void *arg, uint32_t tid, uint32_t nt) {
    const silu_job_t *j = (const silu_job_t *)arg;
    const size_t i0 = (j->n * tid) / nt;
    const size_t i1 = (j->n * (tid + 1u)) / nt;
    q4_arm64_silu_f32(j->x + i0, i1 - i0);
}

void q4_img_silu_inplace(float *x, size_t n) {
    if (!x || n == 0u) return;
    if (n < 4096u) {
        q4_arm64_silu_f32(x, n);
        return;
    }
    silu_job_t job = { x, n };
    run_parallel(8u, silu_worker, &job);
}

/* =========================================================================
 * 5b. Portable C11 Fallbacks for ARM64 NEON Assembly Routines (non-aarch64)
 * ========================================================================= */
#if !defined(__aarch64__)

void q4_arm64_wan_rmsnorm_chw_f32(const float *x,
                                  const float *gamma,
                                  float *y,
                                  uint32_t C,
                                  size_t sp,
                                  size_t p_begin,
                                  size_t p_end) {
    if (!x || !gamma || !y || C == 0u || p_begin >= p_end) return;
    const double sqrt_c = sqrt((double)C);
    double sum_sq[64];
    float  sc[64];
    for (size_t pb = p_begin; pb < p_end; pb += 64u) {
        const size_t n = (pb + 64u <= p_end) ? 64u : (p_end - pb);
        for (size_t k = 0u; k < n; k++) sum_sq[k] = 0.0;
        for (uint32_t c = 0u; c < C; c++) {
            const float *xp = x + (size_t)c * sp + pb;
            for (size_t k = 0u; k < n; k++) {
                const double v = (double)xp[k];
                sum_sq[k] += v * v;
            }
        }
        for (size_t k = 0u; k < n; k++) {
            double denom = sqrt(sum_sq[k]);
            if (denom < 1e-12) denom = 1e-12;
            sc[k] = (float)(sqrt_c / denom);
        }
        for (uint32_t c = 0u; c < C; c++) {
            const float *xp = x + (size_t)c * sp + pb;
            float       *yp = y + (size_t)c * sp + pb;
            const float  gc = gamma[c];
            for (size_t k = 0u; k < n; k++) {
                yp[k] = xp[k] * sc[k] * gc;
            }
        }
    }
}

void q4_arm64_silu_f32(float *x, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

void q4_arm64_im2col_3x3_f32(const float *r0,
                             const float *r1,
                             const float *r2,
                             float *dst,
                             size_t dst_stride_floats,
                             uint32_t count) {
    float *dc = dst;
    for (uint32_t k = 0u; k < count; k++) {
        dc[0] = r0[(int)k - 1]; dc[1] = r0[k]; dc[2] = r0[k + 1u];
        dc[3] = r1[(int)k - 1]; dc[4] = r1[k]; dc[5] = r1[k + 1u];
        dc[6] = r2[(int)k - 1]; dc[7] = r2[k]; dc[8] = r2[k + 1u];
        dc += dst_stride_floats;
    }
}

static uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

void q4_arm64_im2col_3x3_f32_to_bf16(const float *r0,
                                     const float *r1,
                                     const float *r2,
                                     uint16_t *dst,
                                     size_t dst_stride_u16,
                                     uint32_t count) {
    uint16_t *dc = dst;
    for (uint32_t k = 0u; k < count; k++) {
        dc[0] = f32_to_bf16_rne(r0[(int)k - 1]);
        dc[1] = f32_to_bf16_rne(r0[k]);
        dc[2] = f32_to_bf16_rne(r0[k + 1u]);
        dc[3] = f32_to_bf16_rne(r1[(int)k - 1]);
        dc[4] = f32_to_bf16_rne(r1[k]);
        dc[5] = f32_to_bf16_rne(r1[k + 1u]);
        dc[6] = f32_to_bf16_rne(r2[(int)k - 1]);
        dc[7] = f32_to_bf16_rne(r2[k]);
        dc[8] = f32_to_bf16_rne(r2[k + 1u]);
        dc += dst_stride_u16;
    }
}

void q4_arm64_scatter_add_f32(const float *y_blk,
                              const float *res_chw,
                              float *y_chw,
                              size_t y_blk_stride,
                              size_t chw_stride,
                              uint32_t c_count,
                              uint32_t m_count) {
    for (uint32_t cb = 0u; cb < c_count; cb += 16u) {
        const uint32_t ce = (cb + 16u <= c_count) ? (cb + 16u) : c_count;
        for (uint32_t mb = 0u; mb < m_count; mb += 64u) {
            const uint32_t me = (mb + 64u <= m_count) ? (mb + 64u) : m_count;
            for (uint32_t co = cb; co < ce; co++) {
                float *yo = y_chw + (size_t)co * chw_stride;
                const float *ro = res_chw ? (res_chw + (size_t)co * chw_stride) : NULL;
                if (ro) {
                    for (uint32_t m = mb; m < me; m++) yo[m] = y_blk[(size_t)m * y_blk_stride + co] + ro[m];
                } else {
                    for (uint32_t m = mb; m < me; m++) yo[m] = y_blk[(size_t)m * y_blk_stride + co];
                }
            }
        }
    }
}

float q4_arm64_dequant_w4g64_dot_f32(const uint8_t *qr,
                                     const uint16_t *sr_fp16,
                                     const float *x,
                                     uint32_t K,
                                     float inv_sh) {
    double acc = 0.0;
    for (uint32_t c = 0u; c + 256u <= K; c += 256u) {
        const uint8_t *blk = qr + (c >> 1);
        const uint32_t g0  = c >> 6;
        const float s0 = q4_img_fp16_to_f32(sr_fp16[g0 + 0u]) * inv_sh;
        const float s1 = q4_img_fp16_to_f32(sr_fp16[g0 + 1u]) * inv_sh;
        const float s2 = q4_img_fp16_to_f32(sr_fp16[g0 + 2u]) * inv_sh;
        const float s3 = q4_img_fp16_to_f32(sr_fp16[g0 + 3u]) * inv_sh;
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        for (uint32_t i = 0u; i < 64u; i++) {
            const uint8_t b0 = blk[i];
            const uint8_t b1 = blk[i + 64u];
            a0 += (double)(2 * (int)(b0 & 0x0Fu) - 15) * (double)x[c + i];
            a1 += (double)(2 * (int)(b1 & 0x0Fu) - 15) * (double)x[c + 64u + i];
            a2 += (double)(2 * (int)(b0 >> 4)    - 15) * (double)x[c + 128u + i];
            a3 += (double)(2 * (int)(b1 >> 4)    - 15) * (double)x[c + 192u + i];
        }
        acc += a0 * (double)s0 + a1 * (double)s1 + a2 * (double)s2 + a3 * (double)s3;
    }
    return (float)acc;
}

void q4_arm64_fp8_e4m3_unpack_f32(const uint8_t *src_fp8,
                                  float *dst_f32,
                                  uint32_t n,
                                  float scale) {
    pthread_once(&g_fp8_lut_once, init_fp8_e4m3_lut);
    for (uint32_t i = 0u; i < n; i++) {
        dst_f32[i] = g_fp8_e4m3_lut[src_fp8[i]] * scale;
    }
}

void q4_arm64_bf16_matvec_f32(const uint16_t *w_bf16,
                              const float *x,
                              const float *bias_opt,
                              float *y,
                              uint32_t n_rows,
                              uint32_t K,
                              uint32_t accum) {
    for (uint32_t r = 0u; r < n_rows; r++) {
        const uint16_t *wr = w_bf16 + (size_t)r * K;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        uint32_t k = 0u;
        for (; k + 4u <= K; k += 4u) {
            s0 += q4_img_bf16_to_f32(wr[k + 0u]) * x[k + 0u];
            s1 += q4_img_bf16_to_f32(wr[k + 1u]) * x[k + 1u];
            s2 += q4_img_bf16_to_f32(wr[k + 2u]) * x[k + 2u];
            s3 += q4_img_bf16_to_f32(wr[k + 3u]) * x[k + 3u];
        }
        float sum = (s0 + s1) + (s2 + s3);
        for (; k < K; k++) sum += q4_img_bf16_to_f32(wr[k]) * x[k];
        if (bias_opt) sum += bias_opt[r];
        if (accum) y[r] += sum;
        else       y[r]  = sum;
    }
}

#endif /* !defined(__aarch64__) */

typedef struct rope_interleaved_job {
    float       *x;
    const float *cos_tab;
    const float *sin_tab;
    uint32_t     n_tok;
    uint32_t     n_heads;
    uint32_t     head_dim;
} rope_interleaved_job_t;

static void rope_interleaved_worker(void *arg, uint32_t tid, uint32_t nt) {
    const rope_interleaved_job_t *j = (const rope_interleaved_job_t *)arg;
    const uint32_t t0   = (uint32_t)(((uint64_t)j->n_tok * tid) / nt);
    const uint32_t t1   = (uint32_t)(((uint64_t)j->n_tok * (tid + 1u)) / nt);
    const uint32_t nh   = j->n_heads;
    const uint32_t hd   = j->head_dim;
    const uint32_t half = hd >> 1;

    for (uint32_t t = t0; t < t1; t++) {
        const float *ct = j->cos_tab + (size_t)t * half;
        const float *st = j->sin_tab + (size_t)t * half;
        float       *xt = j->x + (size_t)t * nh * hd;
        for (uint32_t h = 0u; h < nh; h++) {
            float *xh = xt + (size_t)h * hd;
            uint32_t i = 0u;
#if defined(__aarch64__)
            for (; i + 4u <= half; i += 4u) {
                const float32x4x2_t v = vld2q_f32(xh + 2u * i);
                const float32x4_t   c = vld1q_f32(ct + i);
                const float32x4_t   s = vld1q_f32(st + i);
                float32x4x2_t o;
                o.val[0] = vfmsq_f32(vmulq_f32(v.val[0], c), v.val[1], s);
                o.val[1] = vfmaq_f32(vmulq_f32(v.val[0], s), v.val[1], c);
                vst2q_f32(xh + 2u * i, o);
            }
#endif
            for (; i < half; i++) {
                const float x0 = xh[2u * i + 0u];
                const float x1 = xh[2u * i + 1u];
                const float c  = ct[i];
                const float s  = st[i];
                xh[2u * i + 0u] = x0 * c - x1 * s;
                xh[2u * i + 1u] = x0 * s + x1 * c;
            }
        }
    }
}

void q4_img_apply_rope_interleaved(float *x,
                                   const float *cos_tab,
                                   const float *sin_tab,
                                   uint32_t n_tok,
                                   uint32_t n_heads,
                                   uint32_t head_dim) {
    if (!x || !cos_tab || !sin_tab || n_tok == 0u || n_heads == 0u || head_dim < 2u) return;
    rope_interleaved_job_t job = { x, cos_tab, sin_tab, n_tok, n_heads, head_dim };
    run_parallel((n_tok >= 32u) ? 8u : 1u, rope_interleaved_worker, &job);
}

/* NeoX half-split RoPE: rotates [0..rot_dim/2 - 1] with [rot_dim/2..rot_dim - 1]
 * and leaves [rot_dim..head_dim - 1] strictly untouched (rot_dim=64 for BailingMoeV2,
 * rot_dim=128 for Qwen2 connector!). */
void q4_img_apply_rope_neox_partial(float *x,
                                    uint32_t n_tok,
                                    uint32_t n_heads,
                                    uint32_t head_dim,
                                    uint32_t rot_dim,
                                    float rope_theta) {
    if (!x || n_tok == 0u || n_heads == 0u || rot_dim == 0u || rot_dim > head_dim || (rot_dim & 1u) != 0u) {
        return;
    }
    const uint32_t half = rot_dim >> 1;
    double inv_freq[64];
    if (half > 64u) return;
    for (uint32_t i = 0u; i < half; i++) {
        inv_freq[i] = 1.0 / pow((double)rope_theta, (double)(2u * i) / (double)rot_dim);
    }
    for (uint32_t t = 0u; t < n_tok; t++) {
        float c_v[64], s_v[64];
        for (uint32_t i = 0u; i < half; i++) {
            double ang = (double)t * inv_freq[i];
            c_v[i] = (float)cos(ang);
            s_v[i] = (float)sin(ang);
        }
        for (uint32_t h = 0u; h < n_heads; h++) {
            float *xh = x + ((size_t)t * n_heads + h) * head_dim;
            for (uint32_t i = 0u; i < half; i++) {
                const float x0 = xh[i];
                const float x1 = xh[i + half];
                xh[i]        = x0 * c_v[i] - x1 * s_v[i];
                xh[i + half] = x1 * c_v[i] + x0 * s_v[i];
            }
        }
    }
}

typedef struct attn_job {
    const float *Q;        /* [n_q, n_heads, head_dim] */
    const float *K;        /* [n_kv, n_kv_heads, head_dim] */
    const float *V;        /* [n_kv, n_kv_heads, head_dim] */
    float       *O;        /* [n_q, n_heads, head_dim] */
    const uint8_t *kv_mask;/* optional [n_kv]: 1=valid, 0=masked pad */
    uint32_t     n_q;
    uint32_t     n_kv;
    uint32_t     n_heads;
    uint32_t     n_kv_heads;
    uint32_t     head_dim;
    bool         causal;
    float        scale;
    _Atomic int  err;
} attn_job_t;

static void attn_worker(void *arg, uint32_t tid, uint32_t nt) {
    attn_job_t *j = (attn_job_t *)arg;
    const uint32_t n_q = j->n_q, n_kv = j->n_kv, hd = j->head_dim;
    const uint32_t gqa = j->n_heads / j->n_kv_heads;

    float *scores = (float *)malloc((size_t)n_kv * sizeof(float));
    if (!scores) {
        atomic_store_explicit(&j->err, Q4_IMG_ERR_OOM, memory_order_relaxed);
        return;
    }

    for (uint32_t h = tid; h < j->n_heads; h += nt) {
        const uint32_t kvh = h / gqa;
        for (uint32_t qi = 0u; qi < n_q; qi++) {
            const float *qh = j->Q + ((size_t)qi * j->n_heads + h) * hd;
            float       *oh = j->O + ((size_t)qi * j->n_heads + h) * hd;
            const uint32_t k_lim = j->causal ? ((qi + 1u < n_kv) ? (qi + 1u) : n_kv) : n_kv;

            float max_s = -1e30f;
            for (uint32_t ki = 0u; ki < k_lim; ki++) {
                if (j->kv_mask && !j->kv_mask[ki]) {
                    scores[ki] = -1e30f;
                    continue;
                }
                const float *kh = j->K + ((size_t)ki * j->n_kv_heads + kvh) * hd;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < hd; d++) dot += qh[d] * kh[d];
                float s = dot * j->scale;
                scores[ki] = s;
                if (s > max_s) max_s = s;
            }

            double sum_e = 0.0;
            for (uint32_t ki = 0u; ki < k_lim; ki++) {
                if (j->kv_mask && !j->kv_mask[ki]) {
                    scores[ki] = 0.0f;
                    continue;
                }
                float e = expf(scores[ki] - max_s);
                scores[ki] = e;
                sum_e += (double)e;
            }
            const float inv_e = (sum_e > 1e-30) ? (float)(1.0 / sum_e) : 0.0f;

            memset(oh, 0, (size_t)hd * sizeof(float));
            for (uint32_t ki = 0u; ki < k_lim; ki++) {
                const float w = scores[ki] * inv_e;
                if (w == 0.0f) continue;
                const float *vh = j->V + ((size_t)ki * j->n_kv_heads + kvh) * hd;
                for (uint32_t d = 0u; d < hd; d++) oh[d] += w * vh[d];
            }
        }
    }
    free(scores);
}

int q4_img_gqa_attention(q4_img_fastrpc_t *rpc,
                         const float *Q,
                         const float *K,
                         const float *V,
                         float *O,
                         const uint8_t *kv_mask,
                         uint32_t n_q,
                         uint32_t n_kv,
                         uint32_t n_heads,
                         uint32_t n_kv_heads,
                         uint32_t head_dim,
                         bool causal,
                         bool use_sage_int8,
                         uint64_t *io_pcycles) {
    if (!Q || !K || !V || !O || n_q == 0u || n_kv == 0u ||
        n_heads == 0u || n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u || head_dim == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const float scale = 1.0f / sqrtf((float)head_dim);

    /* Opportunistic Hexagon FlashAttn / SageAttention v1 offload when unmasked & head_dim==128 */
    if (rpc && !kv_mask && head_dim == 128u) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(rpc, &caps);
        if (caps.dsp_active) {
            const size_t q_b = (size_t)n_q * n_heads * head_dim * sizeof(float);
            const size_t k_b = (size_t)n_kv * n_kv_heads * head_dim * sizeof(float);
            const size_t q_al = (q_b + 4095u) & ~(size_t)4095u;
            const size_t k_al = (k_b + 4095u) & ~(size_t)4095u;
            const size_t tot  = q_al * 2u + k_al * 2u;
            void *buf = NULL;
            uint64_t va = 0ULL;
            bool is40 = false;
            if (q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_ACT, tot, false,
                                           &buf, &va, &is40) == Q4_IMG_OK &&
                buf && va != 0ULL && !is40) {
                uint8_t *b = (uint8_t *)buf;
                memcpy(b, Q, q_b);
                memcpy(b + q_al, K, k_b);
                memcpy(b + q_al + k_al, V, k_b);
                q4_img_fastrpc_sync_scratch_rw(rpc, Q4_IMG_RPC_SCRATCH_ACT);
                q4_img_attn_params_t ap;
                memset(&ap, 0, sizeof(ap));
                ap.q_va       = va;
                ap.k_va       = va + q_al;
                ap.v_va       = va + q_al + k_al;
                ap.o_va       = va + q_al + 2u * k_al;
                ap.n_q        = n_q;
                ap.n_kv       = n_kv;
                ap.n_heads    = n_heads;
                ap.n_kv_heads = n_kv_heads;
                ap.head_dim   = head_dim;
                ap.mode       = causal ? (uint32_t)Q4_IMG_ATTN_CAUSAL : (uint32_t)Q4_IMG_ATTN_FULL;
                ap.attn_scale = scale;
                ap.flags      = use_sage_int8 ? IMG_ATTN_FLAG_SAGE_INT8_QK : 0u;
                uint64_t pc = 0ULL;
                int arc = q4_img_fastrpc_attn(rpc, &ap, &pc);
                if (arc == Q4_IMG_OK) {
                    q4_img_fastrpc_sync_scratch_read(rpc, Q4_IMG_RPC_SCRATCH_ACT);
                    memcpy(O, b + q_al + 2u * k_al, q_b);
                    if (io_pcycles) *io_pcycles += pc;
                    return Q4_IMG_OK;
                }
                if (arc == Q4_IMG_ERR_PREEMPTED || arc == Q4_IMG_ERR_YIELDED) {
                    return arc;
                }
            }
        }
    }

    attn_job_t job = { Q, K, V, O, kv_mask, n_q, n_kv, n_heads, n_kv_heads, head_dim, causal, scale, 0 };
    atomic_init(&job.err, Q4_IMG_OK);
    run_parallel(n_heads, attn_worker, &job);
    const int werr = atomic_load_explicit(&job.err, memory_order_relaxed);
    return (werr != Q4_IMG_OK) ? werr : Q4_IMG_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
