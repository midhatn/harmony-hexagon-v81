/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_math.c — High-Throughput ARM64 I8MM/SDOT/NEON Math, Spin-Pool & HW SHA-256
 *
 * Implements:
 *   - Hybrid spin-then-park C11 atomic pthread pool with dynamic work-stealing
 *     (zero futex wake overhead during inference, 0% idle CPU when parked,
 *     auto-balances heterogeneous Prime + Perf cores)
 *   - Runtime AT_HWCAP / AT_HWCAP2 detection (arm64_i8mm / arm64_sdot / HWCAP_SHA2)
 *   - One-time Q8_ROW weight pre-packing for zero-repack SMMLA/SDOT GEMM
 *   - Fused zero-malloc L1D-resident Q8 Conv2d (1x1 NEON transpose + 3x3 im2col +
 *     SMMLA + fused act + optional ResBlock add + NEON 4x4 NCHW scatter)
 *   - Direct NCHW-native NEON FP32 1x1, 3x3, Depthwise 3x3/5x5, and ConvTranspose 2x2 s=2
 *   - Vectorized NEON fast_exp & exact minimax-erf GELU (< 2e-7 abs error vs erff)
 *   - Hardware ARMv8-A SHA256 crypto acceleration (AT_HWCAP & HWCAP_SHA2)
 */

#define _GNU_SOURCE
#include "q4_ocr.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2    (1UL << 6)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM   (1UL << 13)
#endif
#endif
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static inline void ocr_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

/* =========================================================================
 * 1. Timing & Runtime CPU Capability Detection
 * ========================================================================= */

uint64_t q4_ocr_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

const char *q4_ocr_backend_name(q4_ocr_backend_t b) {
    switch (b) {
        case Q4_OCR_BACKEND_ARM64_I8MM: return "arm64_i8mm";
        case Q4_OCR_BACKEND_ARM64_SDOT: return "arm64_sdot";
        default:                        return "cpu_scalar";
    }
}

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
static pthread_once_t g_ocr_hwcap_once = PTHREAD_ONCE_INIT;
static unsigned long  g_ocr_hwcap1     = 0UL;
static unsigned long  g_ocr_hwcap2     = 0UL;

static void ocr_init_hwcap_once(void) {
    g_ocr_hwcap1 = getauxval(AT_HWCAP);
    g_ocr_hwcap2 = getauxval(AT_HWCAP2);
}

static void ocr_get_hwcaps(unsigned long *out_hw1, unsigned long *out_hw2) {
    pthread_once(&g_ocr_hwcap_once, ocr_init_hwcap_once);
    if (out_hw1) *out_hw1 = g_ocr_hwcap1;
    if (out_hw2) *out_hw2 = g_ocr_hwcap2;
}
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__GNUC__) && !defined(__clang__)
#define OCR_NO_FMA_OPT __attribute__((optimize("fp-contract=off")))
#else
#define OCR_NO_FMA_OPT
#endif
enum {
    OCR_X86_CAP_AVX2       = 1u << 0,
    OCR_X86_CAP_AVX512VNNI = 1u << 1
};
static pthread_once_t g_ocr_x86_cap_once = PTHREAD_ONCE_INIT;
static uint32_t       g_ocr_x86_caps     = 0u;

static void ocr_init_x86_caps_once(void) {
    uint32_t caps = 0u;
    if (__builtin_cpu_supports("avx2")) caps |= OCR_X86_CAP_AVX2;
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
    (defined(__clang__) && __clang_major__ >= 10)
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vnni")) {
        caps |= OCR_X86_CAP_AVX512VNNI;
    }
#endif
    g_ocr_x86_caps = caps;
}

static inline uint32_t ocr_get_x86_caps(void) {
    pthread_once(&g_ocr_x86_cap_once, ocr_init_x86_caps_once);
    return g_ocr_x86_caps;
}

#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
    (defined(__clang__) && __clang_major__ >= 10)
/* Precompute 128 * sum_{k=0}^{K_vec-1} a[k] ONCE per A row outside the N loop! */
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static int32_t ocr_i8_row_bias128_vnni(const int8_t *a, uint32_t K) {
    const __m512i v80 = _mm512_set1_epi8((char)0x80);
    __m512i acc = _mm512_setzero_si512();
    uint32_t k = 0u;
    for (; k + 64u <= K; k += 64u) {
        acc = _mm512_dpbusd_epi32(acc, v80, _mm512_loadu_si512((const void *)(a + k)));
    }
    return _mm512_reduce_add_epi32(acc);
}

__attribute__((target("avx512f,avx512bw,avx512vnni,avx2")))
static inline __m128i ocr_vnni_hsum4(__m512i v0, __m512i v1, __m512i v2, __m512i v3) {
    const __m256i y0 = _mm256_add_epi32(_mm512_castsi512_si256(v0), _mm512_extracti64x4_epi64(v0, 1));
    const __m256i y1 = _mm256_add_epi32(_mm512_castsi512_si256(v1), _mm512_extracti64x4_epi64(v1, 1));
    const __m256i y2 = _mm256_add_epi32(_mm512_castsi512_si256(v2), _mm512_extracti64x4_epi64(v2, 1));
    const __m256i y3 = _mm256_add_epi32(_mm512_castsi512_si256(v3), _mm512_extracti64x4_epi64(v3, 1));
    const __m128i x0 = _mm_add_epi32(_mm256_castsi256_si128(y0), _mm256_extracti128_si256(y0, 1));
    const __m128i x1 = _mm_add_epi32(_mm256_castsi256_si128(y1), _mm256_extracti128_si256(y1, 1));
    const __m128i x2 = _mm_add_epi32(_mm256_castsi256_si128(y2), _mm256_extracti128_si256(y2, 1));
    const __m128i x3 = _mm_add_epi32(_mm256_castsi256_si128(y3), _mm256_extracti128_si256(y3, 1));
    const __m128i t01 = _mm_hadd_epi32(x0, x1);
    const __m128i t23 = _mm_hadd_epi32(x2, x3);
    return _mm_hadd_epi32(t01, t23);
}

/* Exact 0-ULP 4x4 signed INT8xINT8->INT32 via AVX-512 VNNI vpdpbusd with hoisted A-row bias!
 * Uses only 16 ZMM accumulators (0 spills!), 20% fewer VNNI ops, and 4-way combined reduction! */
__attribute__((target("avx512f,avx512bw,avx512vnni,avx2")))
static void ocr_i8_dot_4x4_vnni_ab(const int8_t *a0, const int8_t *a1,
                                   const int8_t *a2, const int8_t *a3,
                                   const int32_t abias[4],
                                   const int8_t *b0, const int8_t *b1,
                                   const int8_t *b2, const int8_t *b3,
                                   uint32_t K, int32_t out[4][4]) {
    const __m512i v80 = _mm512_set1_epi8((char)0x80);
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
    __m512i c02 = _mm512_setzero_si512(), c03 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
    __m512i c12 = _mm512_setzero_si512(), c13 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
    __m512i c22 = _mm512_setzero_si512(), c23 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
    __m512i c32 = _mm512_setzero_si512(), c33 = _mm512_setzero_si512();

    uint32_t k = 0u;
    for (; k + 64u <= K; k += 64u) {
        const __m512i va0 = _mm512_loadu_si512((const void *)(a0 + k));
        const __m512i va1 = _mm512_loadu_si512((const void *)(a1 + k));
        const __m512i va2 = _mm512_loadu_si512((const void *)(a2 + k));
        const __m512i va3 = _mm512_loadu_si512((const void *)(a3 + k));
        const __m512i vb0 = _mm512_xor_si512(_mm512_loadu_si512((const void *)(b0 + k)), v80);
        const __m512i vb1 = _mm512_xor_si512(_mm512_loadu_si512((const void *)(b1 + k)), v80);
        const __m512i vb2 = _mm512_xor_si512(_mm512_loadu_si512((const void *)(b2 + k)), v80);
        const __m512i vb3 = _mm512_xor_si512(_mm512_loadu_si512((const void *)(b3 + k)), v80);

        c00 = _mm512_dpbusd_epi32(c00, vb0, va0); c01 = _mm512_dpbusd_epi32(c01, vb1, va0);
        c02 = _mm512_dpbusd_epi32(c02, vb2, va0); c03 = _mm512_dpbusd_epi32(c03, vb3, va0);
        c10 = _mm512_dpbusd_epi32(c10, vb0, va1); c11 = _mm512_dpbusd_epi32(c11, vb1, va1);
        c12 = _mm512_dpbusd_epi32(c12, vb2, va1); c13 = _mm512_dpbusd_epi32(c13, vb3, va1);
        c20 = _mm512_dpbusd_epi32(c20, vb0, va2); c21 = _mm512_dpbusd_epi32(c21, vb1, va2);
        c22 = _mm512_dpbusd_epi32(c22, vb2, va2); c23 = _mm512_dpbusd_epi32(c23, vb3, va2);
        c30 = _mm512_dpbusd_epi32(c30, vb0, va3); c31 = _mm512_dpbusd_epi32(c31, vb1, va3);
        c32 = _mm512_dpbusd_epi32(c32, vb2, va3); c33 = _mm512_dpbusd_epi32(c33, vb3, va3);
    }

    const __m128i r0 = _mm_sub_epi32(ocr_vnni_hsum4(c00, c01, c02, c03), _mm_set1_epi32(abias[0]));
    const __m128i r1 = _mm_sub_epi32(ocr_vnni_hsum4(c10, c11, c12, c13), _mm_set1_epi32(abias[1]));
    const __m128i r2 = _mm_sub_epi32(ocr_vnni_hsum4(c20, c21, c22, c23), _mm_set1_epi32(abias[2]));
    const __m128i r3 = _mm_sub_epi32(ocr_vnni_hsum4(c30, c31, c32, c33), _mm_set1_epi32(abias[3]));
    _mm_storeu_si128((__m128i *)(void *)out[0], r0);
    _mm_storeu_si128((__m128i *)(void *)out[1], r1);
    _mm_storeu_si128((__m128i *)(void *)out[2], r2);
    _mm_storeu_si128((__m128i *)(void *)out[3], r3);

    if (k < K) {
        int32_t s00 = out[0][0], s01 = out[0][1], s02 = out[0][2], s03 = out[0][3];
        int32_t s10 = out[1][0], s11 = out[1][1], s12 = out[1][2], s13 = out[1][3];
        int32_t s20 = out[2][0], s21 = out[2][1], s22 = out[2][2], s23 = out[2][3];
        int32_t s30 = out[3][0], s31 = out[3][1], s32 = out[3][2], s33 = out[3][3];
        for (; k < K; k++) {
            const int32_t t0 = (int32_t)a0[k], t1 = (int32_t)a1[k];
            const int32_t t2 = (int32_t)a2[k], t3 = (int32_t)a3[k];
            const int32_t w0 = (int32_t)b0[k], w1 = (int32_t)b1[k];
            const int32_t w2 = (int32_t)b2[k], w3 = (int32_t)b3[k];
            s00 += t0 * w0; s01 += t0 * w1; s02 += t0 * w2; s03 += t0 * w3;
            s10 += t1 * w0; s11 += t1 * w1; s12 += t1 * w2; s13 += t1 * w3;
            s20 += t2 * w0; s21 += t2 * w1; s22 += t2 * w2; s23 += t2 * w3;
            s30 += t3 * w0; s31 += t3 * w1; s32 += t3 * w2; s33 += t3 * w3;
        }
        out[0][0] = s00; out[0][1] = s01; out[0][2] = s02; out[0][3] = s03;
        out[1][0] = s10; out[1][1] = s11; out[1][2] = s12; out[1][3] = s13;
        out[2][0] = s20; out[2][1] = s21; out[2][2] = s22; out[2][3] = s23;
        out[3][0] = s30; out[3][1] = s31; out[3][2] = s32; out[3][3] = s33;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vnni,avx2")))
static void ocr_i8_dot_1x4_vnni(const int8_t *a0,
                                const int8_t *b0, const int8_t *b1,
                                const int8_t *b2, const int8_t *b3,
                                uint32_t K, int32_t out[4]) {
    const __m512i v80 = _mm512_set1_epi8((char)0x80);
    __m512i c0 = _mm512_setzero_si512(), c1 = _mm512_setzero_si512();
    __m512i c2 = _mm512_setzero_si512(), c3 = _mm512_setzero_si512();
    __m512i ab = _mm512_setzero_si512();
    uint32_t k = 0u;
    for (; k + 64u <= K; k += 64u) {
        const __m512i va  = _mm512_loadu_si512((const void *)(a0 + k));
        const __m512i vb0 = _mm512_xor_si512(_mm512_loadu_si512((const void *)(b0 + k)), v80);
        const __m512i vb1 = _mm512_xor_si512(_mm512_loadu_si512((const void *)(b1 + k)), v80);
        const __m512i vb2 = _mm512_xor_si512(_mm512_loadu_si512((const void *)(b2 + k)), v80);
        const __m512i vb3 = _mm512_xor_si512(_mm512_loadu_si512((const void *)(b3 + k)), v80);
        ab = _mm512_dpbusd_epi32(ab, v80, va);
        c0 = _mm512_dpbusd_epi32(c0, vb0, va);
        c1 = _mm512_dpbusd_epi32(c1, vb1, va);
        c2 = _mm512_dpbusd_epi32(c2, vb2, va);
        c3 = _mm512_dpbusd_epi32(c3, vb3, va);
    }
    const int32_t abias = _mm512_reduce_add_epi32(ab);
    const __m128i r = _mm_sub_epi32(ocr_vnni_hsum4(c0, c1, c2, c3), _mm_set1_epi32(abias));
    _mm_storeu_si128((__m128i *)(void *)out, r);
    for (; k < K; k++) {
        const int32_t a = (int32_t)a0[k];
        out[0] += a * (int32_t)b0[k]; out[1] += a * (int32_t)b1[k];
        out[2] += a * (int32_t)b2[k]; out[3] += a * (int32_t)b3[k];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static int32_t ocr_i8_dot_1x1_vnni(const int8_t *a0, const int8_t *b0, uint32_t K) {
    const __m512i v80 = _mm512_set1_epi8((char)0x80);
    __m512i c0 = _mm512_setzero_si512(), bb0 = _mm512_setzero_si512();
    uint32_t k = 0u;
    for (; k + 64u <= K; k += 64u) {
        const __m512i va = _mm512_xor_si512(_mm512_loadu_si512((const void *)(a0 + k)), v80);
        const __m512i vb = _mm512_loadu_si512((const void *)(b0 + k));
        bb0 = _mm512_dpbusd_epi32(bb0, v80, vb);
        c0  = _mm512_dpbusd_epi32(c0, va, vb);
    }
    int32_t s = _mm512_reduce_add_epi32(_mm512_sub_epi32(c0, bb0));
    for (; k < K; k++) s += (int32_t)a0[k] * (int32_t)b0[k];
    return s;
}
#endif

__attribute__((target("avx2")))
static inline int32_t ocr_hsum_epi32_avx2(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

/* Exact 0-ULP 4x4 signed INT8xINT8->INT32 via AVX2 vpmaddwd (ZERO saturation!) */
__attribute__((target("avx2")))
static void ocr_i8_dot_4x4_avx2(const int8_t *a0, const int8_t *a1,
                                const int8_t *a2, const int8_t *a3,
                                const int8_t *b0, const int8_t *b1,
                                const int8_t *b2, const int8_t *b3,
                                uint32_t K, int32_t out[4][4]) {
    __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
    __m256i c02 = _mm256_setzero_si256(), c03 = _mm256_setzero_si256();
    __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
    __m256i c12 = _mm256_setzero_si256(), c13 = _mm256_setzero_si256();
    __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
    __m256i c22 = _mm256_setzero_si256(), c23 = _mm256_setzero_si256();
    __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
    __m256i c32 = _mm256_setzero_si256(), c33 = _mm256_setzero_si256();
    uint32_t k = 0u;
    for (; k + 16u <= K; k += 16u) {
        const __m256i va0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a0 + k)));
        const __m256i va1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a1 + k)));
        const __m256i va2 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a2 + k)));
        const __m256i va3 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a3 + k)));
        const __m256i vb0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b0 + k)));
        const __m256i vb1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b1 + k)));
        const __m256i vb2 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b2 + k)));
        const __m256i vb3 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b3 + k)));
        c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(va0, vb0));
        c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(va0, vb1));
        c02 = _mm256_add_epi32(c02, _mm256_madd_epi16(va0, vb2));
        c03 = _mm256_add_epi32(c03, _mm256_madd_epi16(va0, vb3));
        c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(va1, vb0));
        c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(va1, vb1));
        c12 = _mm256_add_epi32(c12, _mm256_madd_epi16(va1, vb2));
        c13 = _mm256_add_epi32(c13, _mm256_madd_epi16(va1, vb3));
        c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(va2, vb0));
        c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(va2, vb1));
        c22 = _mm256_add_epi32(c22, _mm256_madd_epi16(va2, vb2));
        c23 = _mm256_add_epi32(c23, _mm256_madd_epi16(va2, vb3));
        c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(va3, vb0));
        c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(va3, vb1));
        c32 = _mm256_add_epi32(c32, _mm256_madd_epi16(va3, vb2));
        c33 = _mm256_add_epi32(c33, _mm256_madd_epi16(va3, vb3));
    }
    int32_t s00 = ocr_hsum_epi32_avx2(c00), s01 = ocr_hsum_epi32_avx2(c01);
    int32_t s02 = ocr_hsum_epi32_avx2(c02), s03 = ocr_hsum_epi32_avx2(c03);
    int32_t s10 = ocr_hsum_epi32_avx2(c10), s11 = ocr_hsum_epi32_avx2(c11);
    int32_t s12 = ocr_hsum_epi32_avx2(c12), s13 = ocr_hsum_epi32_avx2(c13);
    int32_t s20 = ocr_hsum_epi32_avx2(c20), s21 = ocr_hsum_epi32_avx2(c21);
    int32_t s22 = ocr_hsum_epi32_avx2(c22), s23 = ocr_hsum_epi32_avx2(c23);
    int32_t s30 = ocr_hsum_epi32_avx2(c30), s31 = ocr_hsum_epi32_avx2(c31);
    int32_t s32 = ocr_hsum_epi32_avx2(c32), s33 = ocr_hsum_epi32_avx2(c33);
    for (; k < K; k++) {
        const int32_t r0 = (int32_t)a0[k], r1 = (int32_t)a1[k];
        const int32_t r2 = (int32_t)a2[k], r3 = (int32_t)a3[k];
        const int32_t w0 = (int32_t)b0[k], w1 = (int32_t)b1[k];
        const int32_t w2 = (int32_t)b2[k], w3 = (int32_t)b3[k];
        s00 += r0 * w0; s01 += r0 * w1; s02 += r0 * w2; s03 += r0 * w3;
        s10 += r1 * w0; s11 += r1 * w1; s12 += r1 * w2; s13 += r1 * w3;
        s20 += r2 * w0; s21 += r2 * w1; s22 += r2 * w2; s23 += r2 * w3;
        s30 += r3 * w0; s31 += r3 * w1; s32 += r3 * w2; s33 += r3 * w3;
    }
    out[0][0] = s00; out[0][1] = s01; out[0][2] = s02; out[0][3] = s03;
    out[1][0] = s10; out[1][1] = s11; out[1][2] = s12; out[1][3] = s13;
    out[2][0] = s20; out[2][1] = s21; out[2][2] = s22; out[2][3] = s23;
    out[3][0] = s30; out[3][1] = s31; out[3][2] = s32; out[3][3] = s33;
}

__attribute__((target("avx2")))
static void ocr_i8_dot_1x4_avx2(const int8_t *a0,
                                const int8_t *b0, const int8_t *b1,
                                const int8_t *b2, const int8_t *b3,
                                uint32_t K, int32_t out[4]) {
    __m256i c0 = _mm256_setzero_si256(), c1 = _mm256_setzero_si256();
    __m256i c2 = _mm256_setzero_si256(), c3 = _mm256_setzero_si256();
    uint32_t k = 0u;
    for (; k + 16u <= K; k += 16u) {
        const __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a0 + k)));
        c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b0 + k)))));
        c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b1 + k)))));
        c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b2 + k)))));
        c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b3 + k)))));
    }
    int32_t s0 = ocr_hsum_epi32_avx2(c0), s1 = ocr_hsum_epi32_avx2(c1);
    int32_t s2 = ocr_hsum_epi32_avx2(c2), s3 = ocr_hsum_epi32_avx2(c3);
    for (; k < K; k++) {
        const int32_t a = (int32_t)a0[k];
        s0 += a * (int32_t)b0[k]; s1 += a * (int32_t)b1[k];
        s2 += a * (int32_t)b2[k]; s3 += a * (int32_t)b3[k];
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

__attribute__((target("avx2")))
static int32_t ocr_i8_dot_1x1_avx2(const int8_t *a0, const int8_t *b0, uint32_t K) {
    __m256i c0 = _mm256_setzero_si256();
    uint32_t k = 0u;
    for (; k + 16u <= K; k += 16u) {
        const __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a0 + k)));
        const __m256i vb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b0 + k)));
        c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(va, vb));
    }
    int32_t s = ocr_hsum_epi32_avx2(c0);
    for (; k < K; k++) s += (int32_t)a0[k] * (int32_t)b0[k];
    return s;
}
#endif

static void ocr_i8_dot_4x4(uint32_t xcaps,
                           const int8_t *a0, const int8_t *a1,
                           const int8_t *a2, const int8_t *a3,
                           const int32_t abias[4],
                           const int8_t *b0, const int8_t *b1,
                           const int8_t *b2, const int8_t *b3,
                           uint32_t K, int32_t out[4][4]) {
    (void)xcaps;
    (void)abias;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
    (defined(__clang__) && __clang_major__ >= 10)
    if ((xcaps & OCR_X86_CAP_AVX512VNNI) != 0u && K >= 64u) {
        ocr_i8_dot_4x4_vnni_ab(a0, a1, a2, a3, abias, b0, b1, b2, b3, K, out);
        return;
    }
#endif
    if ((xcaps & OCR_X86_CAP_AVX2) != 0u && K >= 16u) {
        ocr_i8_dot_4x4_avx2(a0, a1, a2, a3, b0, b1, b2, b3, K, out);
        return;
    }
#endif
    int32_t s00 = 0, s01 = 0, s02 = 0, s03 = 0;
    int32_t s10 = 0, s11 = 0, s12 = 0, s13 = 0;
    int32_t s20 = 0, s21 = 0, s22 = 0, s23 = 0;
    int32_t s30 = 0, s31 = 0, s32 = 0, s33 = 0;
    uint32_t k = 0u;
#if defined(__aarch64__)
    /* Base ARMv8.0-A AdvSIMD 4x4 tiled fallback (vmull_s8 + vpadalq_s16; ZERO SDOT/I8MM!) */
    int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
    int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
    int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
    int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
    for (; k + 8u <= K; k += 8u) {
        const int8x8_t va0 = vld1_s8(a0 + k), va1 = vld1_s8(a1 + k);
        const int8x8_t va2 = vld1_s8(a2 + k), va3 = vld1_s8(a3 + k);
        const int8x8_t vb0 = vld1_s8(b0 + k), vb1 = vld1_s8(b1 + k);
        const int8x8_t vb2 = vld1_s8(b2 + k), vb3 = vld1_s8(b3 + k);
        c00 = vpadalq_s16(c00, vmull_s8(va0, vb0)); c01 = vpadalq_s16(c01, vmull_s8(va0, vb1));
        c02 = vpadalq_s16(c02, vmull_s8(va0, vb2)); c03 = vpadalq_s16(c03, vmull_s8(va0, vb3));
        c10 = vpadalq_s16(c10, vmull_s8(va1, vb0)); c11 = vpadalq_s16(c11, vmull_s8(va1, vb1));
        c12 = vpadalq_s16(c12, vmull_s8(va1, vb2)); c13 = vpadalq_s16(c13, vmull_s8(va1, vb3));
        c20 = vpadalq_s16(c20, vmull_s8(va2, vb0)); c21 = vpadalq_s16(c21, vmull_s8(va2, vb1));
        c22 = vpadalq_s16(c22, vmull_s8(va2, vb2)); c23 = vpadalq_s16(c23, vmull_s8(va2, vb3));
        c30 = vpadalq_s16(c30, vmull_s8(va3, vb0)); c31 = vpadalq_s16(c31, vmull_s8(va3, vb1));
        c32 = vpadalq_s16(c32, vmull_s8(va3, vb2)); c33 = vpadalq_s16(c33, vmull_s8(va3, vb3));
    }
    s00 = vaddvq_s32(c00); s01 = vaddvq_s32(c01); s02 = vaddvq_s32(c02); s03 = vaddvq_s32(c03);
    s10 = vaddvq_s32(c10); s11 = vaddvq_s32(c11); s12 = vaddvq_s32(c12); s13 = vaddvq_s32(c13);
    s20 = vaddvq_s32(c20); s21 = vaddvq_s32(c21); s22 = vaddvq_s32(c22); s23 = vaddvq_s32(c23);
    s30 = vaddvq_s32(c30); s31 = vaddvq_s32(c31); s32 = vaddvq_s32(c32); s33 = vaddvq_s32(c33);
#endif
    for (; k < K; k++) {
        const int32_t r0 = (int32_t)a0[k], r1 = (int32_t)a1[k];
        const int32_t r2 = (int32_t)a2[k], r3 = (int32_t)a3[k];
        const int32_t w0 = (int32_t)b0[k], w1 = (int32_t)b1[k];
        const int32_t w2 = (int32_t)b2[k], w3 = (int32_t)b3[k];
        s00 += r0 * w0; s01 += r0 * w1; s02 += r0 * w2; s03 += r0 * w3;
        s10 += r1 * w0; s11 += r1 * w1; s12 += r1 * w2; s13 += r1 * w3;
        s20 += r2 * w0; s21 += r2 * w1; s22 += r2 * w2; s23 += r2 * w3;
        s30 += r3 * w0; s31 += r3 * w1; s32 += r3 * w2; s33 += r3 * w3;
    }
    out[0][0] = s00; out[0][1] = s01; out[0][2] = s02; out[0][3] = s03;
    out[1][0] = s10; out[1][1] = s11; out[1][2] = s12; out[1][3] = s13;
    out[2][0] = s20; out[2][1] = s21; out[2][2] = s22; out[2][3] = s23;
    out[3][0] = s30; out[3][1] = s31; out[3][2] = s32; out[3][3] = s33;
}

static void ocr_i8_dot_1x4(uint32_t xcaps,
                           const int8_t *a0,
                           const int8_t *b0, const int8_t *b1,
                           const int8_t *b2, const int8_t *b3,
                           uint32_t K, int32_t out[4]) {
    (void)xcaps;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
    (defined(__clang__) && __clang_major__ >= 10)
    if ((xcaps & OCR_X86_CAP_AVX512VNNI) != 0u && K >= 64u) {
        ocr_i8_dot_1x4_vnni(a0, b0, b1, b2, b3, K, out);
        return;
    }
#endif
    if ((xcaps & OCR_X86_CAP_AVX2) != 0u && K >= 16u) {
        ocr_i8_dot_1x4_avx2(a0, b0, b1, b2, b3, K, out);
        return;
    }
#endif
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    uint32_t k = 0u;
#if defined(__aarch64__)
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
    for (; k + 16u <= K; k += 16u) {
        const int8x16_t av = vld1q_s8(a0 + k);
        const int8x8_t  al = vget_low_s8(av);
        const int8x8_t  ah = vget_high_s8(av);
        const int8x16_t v0 = vld1q_s8(b0 + k);
        const int8x16_t v1 = vld1q_s8(b1 + k);
        const int8x16_t v2 = vld1q_s8(b2 + k);
        const int8x16_t v3 = vld1q_s8(b3 + k);
        acc0 = vpadalq_s16(acc0, vmull_s8(al, vget_low_s8(v0)));
        acc0 = vpadalq_s16(acc0, vmull_s8(ah, vget_high_s8(v0)));
        acc1 = vpadalq_s16(acc1, vmull_s8(al, vget_low_s8(v1)));
        acc1 = vpadalq_s16(acc1, vmull_s8(ah, vget_high_s8(v1)));
        acc2 = vpadalq_s16(acc2, vmull_s8(al, vget_low_s8(v2)));
        acc2 = vpadalq_s16(acc2, vmull_s8(ah, vget_high_s8(v2)));
        acc3 = vpadalq_s16(acc3, vmull_s8(al, vget_low_s8(v3)));
        acc3 = vpadalq_s16(acc3, vmull_s8(ah, vget_high_s8(v3)));
    }
    for (; k + 8u <= K; k += 8u) {
        const int8x8_t av = vld1_s8(a0 + k);
        acc0 = vpadalq_s16(acc0, vmull_s8(av, vld1_s8(b0 + k)));
        acc1 = vpadalq_s16(acc1, vmull_s8(av, vld1_s8(b1 + k)));
        acc2 = vpadalq_s16(acc2, vmull_s8(av, vld1_s8(b2 + k)));
        acc3 = vpadalq_s16(acc3, vmull_s8(av, vld1_s8(b3 + k)));
    }
    s0 = vaddvq_s32(acc0); s1 = vaddvq_s32(acc1);
    s2 = vaddvq_s32(acc2); s3 = vaddvq_s32(acc3);
#endif
    for (; k < K; k++) {
        const int32_t a = (int32_t)a0[k];
        s0 += a * (int32_t)b0[k]; s1 += a * (int32_t)b1[k];
        s2 += a * (int32_t)b2[k]; s3 += a * (int32_t)b3[k];
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static int32_t ocr_i8_dot_1x1(uint32_t xcaps, const int8_t *a0, const int8_t *b0, uint32_t K) {
    (void)xcaps;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
    (defined(__clang__) && __clang_major__ >= 10)
    if ((xcaps & OCR_X86_CAP_AVX512VNNI) != 0u && K >= 64u) {
        return ocr_i8_dot_1x1_vnni(a0, b0, K);
    }
#endif
    if ((xcaps & OCR_X86_CAP_AVX2) != 0u && K >= 16u) {
        return ocr_i8_dot_1x1_avx2(a0, b0, K);
    }
#endif
    int32_t s = 0;
    uint32_t k = 0u;
#if defined(__aarch64__)
    int32x4_t acc = vdupq_n_s32(0);
    for (; k + 16u <= K; k += 16u) {
        const int8x16_t av = vld1q_s8(a0 + k);
        const int8x16_t bv = vld1q_s8(b0 + k);
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(av),  vget_low_s8(bv)));
        acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(av), vget_high_s8(bv)));
    }
    for (; k + 8u <= K; k += 8u) {
        acc = vpadalq_s16(acc, vmull_s8(vld1_s8(a0 + k), vld1_s8(b0 + k)));
    }
    s = vaddvq_s32(acc);
#endif
    for (; k < K; k++) s += (int32_t)a0[k] * (int32_t)b0[k];
    return s;
}

q4_ocr_backend_t q4_ocr_detect_cpu_backend(void) {
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    unsigned long hw1 = 0UL, hw2 = 0UL;
    ocr_get_hwcaps(&hw1, &hw2);
    if ((hw2 & HWCAP2_I8MM) && (hw1 & HWCAP_ASIMDDP)) return Q4_OCR_BACKEND_ARM64_I8MM;
    if (hw1 & HWCAP_ASIMDDP) return Q4_OCR_BACKEND_ARM64_SDOT;
#endif
    return Q4_OCR_BACKEND_SCALAR;
}

static inline q4_ocr_backend_t ocr_clamp_backend(q4_ocr_backend_t req) {
    const q4_ocr_backend_t avail = q4_ocr_detect_cpu_backend();
    if (req != Q4_OCR_BACKEND_SCALAR &&
        req != Q4_OCR_BACKEND_ARM64_SDOT &&
        req != Q4_OCR_BACKEND_ARM64_I8MM) {
        return Q4_OCR_BACKEND_SCALAR;
    }
    return ((int)req > (int)avail) ? avail : req;
}

/* =========================================================================
 * 2. Hybrid Spin-Then-Park Thread Pool with Dynamic Work-Stealing
 * ========================================================================= */

#define Q4_OCR_MAX_THREADS  8u
#define Q4_OCR_SPIN_ITERS   16384u

struct q4_ocr_tpool {
    pthread_mutex_t  dispatch_mu;
    pthread_mutex_t  mu;
    pthread_cond_t   start_cv;
    pthread_cond_t   done_cv;
    pthread_t        ths[Q4_OCR_MAX_THREADS];
    uint32_t         n_workers;   /* total threads = n_workers + 1 (caller) */
    uint32_t         pin_cpus[Q4_OCR_MAX_THREADS];
    uint32_t         n_pin_cpus;

    _Atomic bool     stop;
    _Atomic uint64_t gen;
    _Atomic uint32_t done_cnt;
    _Atomic uint32_t next_task;
    _Atomic uint32_t sleeping;
    _Atomic uint32_t main_waiting;

    bool             is_dyn;
    uint32_t         active_nt;
    uint32_t         dyn_n;
    q4_ocr_par_fn    fn;
    q4_ocr_dyn_fn    dyn_fn;
    void            *arg;
};

/* O6: Opt-in homogeneous non-Prime Perf cluster pinning (HARMONY_OCR_PIN_PERF=1).
 * Default OFF (0): SM8850 ABBA proved including 4.4-4.6 GHz Prime cores is +22.8% faster
 * on Nuqta-0.8B and +4.6% faster on Waraqa v1 than restricting to Perf-only [0..5]. */
static uint32_t ocr_init_perf_cluster(uint32_t num_threads, uint32_t out_cpus[Q4_OCR_MAX_THREADS]) {
#if defined(__linux__) || defined(__ANDROID__)
    const char *env = getenv("HARMONY_OCR_PIN_PERF");
    if (!env || env[0] != '1' || env[1] != '\0') return 0u;
    uint32_t freqs[32] = { 0 };
    uint32_t n_cpus = 0u;
    uint32_t top_freq = 0u;
    for (uint32_t c = 0u; c < 32u; c++) {
        char path[96];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", c);
        FILE *fp = fopen(path, "r");
        if (!fp) continue;
        unsigned long f = 0UL;
        if (fscanf(fp, "%lu", &f) != 1) f = 0UL;
        fclose(fp);
        freqs[c] = (uint32_t)f;
        if (freqs[c] > top_freq) top_freq = freqs[c];
        n_cpus = c + 1u;
    }
    if (n_cpus < 2u || top_freq == 0u) return 0u;

    uint32_t sec_freq = 0u;
    for (uint32_t c = 0u; c < n_cpus; c++) {
        if (freqs[c] < top_freq && freqs[c] > sec_freq) sec_freq = freqs[c];
    }
    if (sec_freq == 0u) return 0u; /* Homogeneous CPUs: no pinning needed */

    uint32_t cnt = 0u;
    for (uint32_t c = 0u; c < n_cpus && cnt < Q4_OCR_MAX_THREADS; c++) {
        if (freqs[c] == sec_freq) out_cpus[cnt++] = c;
    }
    if (cnt < num_threads) return 0u;
    return cnt;
#else
    (void)num_threads;
    (void)out_cpus;
    return 0u;
#endif
}

typedef struct ocr_worker_arg {
    q4_ocr_tpool_t *pool;
    uint32_t        tid;
} ocr_worker_arg_t;

static void *ocr_tpool_worker(void *p) {
    ocr_worker_arg_t *wa = (ocr_worker_arg_t *)p;
    q4_ocr_tpool_t *pool = wa->pool;
    const uint32_t tid   = wa->tid;
    free(wa);

#if defined(__linux__) || defined(__ANDROID__)
    if (pool->n_pin_cpus > 0u) {
        const uint32_t cpu_id = pool->pin_cpus[tid % pool->n_pin_cpus];
        if (cpu_id < (uint32_t)CPU_SETSIZE) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(cpu_id, &cs);
            (void)sched_setaffinity(0, sizeof(cs), &cs);
        }
    }
#endif

    uint64_t seen = 0ULL;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&pool->gen, memory_order_acquire);
        if (cur == seen) {
            uint32_t spins = 0u;
            while (cur == seen &&
                   !atomic_load_explicit(&pool->stop, memory_order_acquire) &&
                   spins < Q4_OCR_SPIN_ITERS) {
                ocr_cpu_relax();
                cur = atomic_load_explicit(&pool->gen, memory_order_acquire);
                spins++;
            }
            if (cur == seen && !atomic_load_explicit(&pool->stop, memory_order_acquire)) {
                pthread_mutex_lock(&pool->mu);
                atomic_fetch_add_explicit(&pool->sleeping, 1u, memory_order_seq_cst);
                while (!atomic_load_explicit(&pool->stop, memory_order_seq_cst) &&
                       atomic_load_explicit(&pool->gen, memory_order_seq_cst) == seen) {
                    pthread_cond_wait(&pool->start_cv, &pool->mu);
                }
                atomic_fetch_sub_explicit(&pool->sleeping, 1u, memory_order_seq_cst);
                pthread_mutex_unlock(&pool->mu);
                cur = atomic_load_explicit(&pool->gen, memory_order_acquire);
            }
        }
        if (atomic_load_explicit(&pool->stop, memory_order_acquire)) break;
        seen = cur;

        if (pool->is_dyn) {
            const uint32_t n   = pool->dyn_n;
            q4_ocr_dyn_fn  dfn = pool->dyn_fn;
            void          *arg = pool->arg;
            if (dfn) {
                for (;;) {
                    const uint32_t idx = atomic_fetch_add_explicit(&pool->next_task, 1u, memory_order_relaxed);
                    if (idx >= n) break;
                    dfn(arg, idx);
                }
            }
        } else if (tid < pool->active_nt && pool->fn) {
            pool->fn(pool->arg, tid, pool->active_nt);
        }

        const uint32_t prev = atomic_fetch_add_explicit(&pool->done_cnt, 1u, memory_order_seq_cst);
        if (prev + 1u >= pool->n_workers) {
            if (atomic_load_explicit(&pool->main_waiting, memory_order_seq_cst) != 0u) {
                pthread_mutex_lock(&pool->mu);
                pthread_cond_signal(&pool->done_cv);
                pthread_mutex_unlock(&pool->mu);
            }
        }
    }
    return NULL;
}

q4_ocr_tpool_t *q4_ocr_tpool_create(uint32_t num_threads) {
    if (num_threads == 0u) num_threads = 4u;
    if (num_threads > Q4_OCR_MAX_THREADS) num_threads = Q4_OCR_MAX_THREADS;

    q4_ocr_tpool_t *pool = (q4_ocr_tpool_t *)calloc(1u, sizeof(*pool));
    if (!pool) return NULL;
    pthread_mutex_init(&pool->dispatch_mu, NULL);
    pthread_mutex_init(&pool->mu, NULL);
    pthread_cond_init(&pool->start_cv, NULL);
    pthread_cond_init(&pool->done_cv, NULL);
    atomic_init(&pool->stop, false);
    atomic_init(&pool->gen, 0ULL);
    atomic_init(&pool->done_cnt, 0u);
    atomic_init(&pool->next_task, 0u);
    atomic_init(&pool->sleeping, 0u);
    atomic_init(&pool->main_waiting, 0u);
    pool->n_pin_cpus = ocr_init_perf_cluster(num_threads, pool->pin_cpus);

    const uint32_t nw = (num_threads > 1u) ? (num_threads - 1u) : 0u;
    for (uint32_t i = 0u; i < nw; i++) {
        ocr_worker_arg_t *wa = (ocr_worker_arg_t *)malloc(sizeof(*wa));
        if (!wa) break;
        wa->pool = pool;
        wa->tid  = i + 1u;
        if (pthread_create(&pool->ths[pool->n_workers], NULL, ocr_tpool_worker, wa) != 0) {
            free(wa);
            break;
        }
        pool->n_workers++;
    }
    return pool;
}

void q4_ocr_tpool_destroy(q4_ocr_tpool_t *pool) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    atomic_store_explicit(&pool->stop, true, memory_order_seq_cst);
    pthread_cond_broadcast(&pool->start_cv);
    pthread_mutex_unlock(&pool->mu);
    for (uint32_t i = 0u; i < pool->n_workers; i++) {
        pthread_join(pool->ths[i], NULL);
    }
    pthread_cond_destroy(&pool->done_cv);
    pthread_cond_destroy(&pool->start_cv);
    pthread_mutex_destroy(&pool->mu);
    pthread_mutex_destroy(&pool->dispatch_mu);
    free(pool);
}

uint32_t q4_ocr_tpool_size(const q4_ocr_tpool_t *pool) {
    return pool ? (pool->n_workers + 1u) : 1u;
}

static void tpool_wait_workers(q4_ocr_tpool_t *pool) {
    uint32_t spins = 0u;
    while (atomic_load_explicit(&pool->done_cnt, memory_order_acquire) < pool->n_workers &&
           spins < Q4_OCR_SPIN_ITERS) {
        ocr_cpu_relax();
        spins++;
    }
    if (atomic_load_explicit(&pool->done_cnt, memory_order_acquire) < pool->n_workers) {
        pthread_mutex_lock(&pool->mu);
        atomic_store_explicit(&pool->main_waiting, 1u, memory_order_seq_cst);
        while (atomic_load_explicit(&pool->done_cnt, memory_order_seq_cst) < pool->n_workers) {
            pthread_cond_wait(&pool->done_cv, &pool->mu);
        }
        atomic_store_explicit(&pool->main_waiting, 0u, memory_order_seq_cst);
        pthread_mutex_unlock(&pool->mu);
    }
}

void q4_ocr_tpool_run(q4_ocr_tpool_t *pool, uint32_t n_tasks, q4_ocr_par_fn fn, void *arg) {
    if (!fn || n_tasks == 0u) return;
    if (!pool || pool->n_workers == 0u || n_tasks <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    uint32_t nt = pool->n_workers + 1u;
    if (n_tasks < nt) nt = n_tasks;

    if (pthread_mutex_trylock(&pool->dispatch_mu) != 0) {
        fn(arg, 0u, 1u);
        return;
    }
    pool->is_dyn    = false;
    pool->fn        = fn;
    pool->dyn_fn    = NULL;
    pool->arg       = arg;
    pool->active_nt = nt;
    atomic_store_explicit(&pool->done_cnt, 0u, memory_order_relaxed);

    const uint64_t next_gen = atomic_load_explicit(&pool->gen, memory_order_relaxed) + 1ULL;
    atomic_store_explicit(&pool->gen, next_gen, memory_order_seq_cst);
    if (atomic_load_explicit(&pool->sleeping, memory_order_seq_cst) > 0u) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->start_cv);
        pthread_mutex_unlock(&pool->mu);
    }

    fn(arg, 0u, nt);
    tpool_wait_workers(pool);
    pthread_mutex_unlock(&pool->dispatch_mu);
}

void q4_ocr_tpool_run_dyn(q4_ocr_tpool_t *pool, uint32_t n_tasks, q4_ocr_dyn_fn fn, void *arg) {
    if (!fn || n_tasks == 0u) return;
    if (!pool || pool->n_workers == 0u || n_tasks <= 1u) {
        for (uint32_t i = 0u; i < n_tasks; i++) fn(arg, i);
        return;
    }
    if (pthread_mutex_trylock(&pool->dispatch_mu) != 0) {
        for (uint32_t i = 0u; i < n_tasks; i++) fn(arg, i);
        return;
    }
    pool->is_dyn = true;
    pool->fn     = NULL;
    pool->dyn_fn = fn;
    pool->dyn_n  = n_tasks;
    pool->arg    = arg;
    atomic_store_explicit(&pool->done_cnt, 0u, memory_order_relaxed);
    atomic_store_explicit(&pool->next_task, 0u, memory_order_relaxed);

    const uint64_t next_gen = atomic_load_explicit(&pool->gen, memory_order_relaxed) + 1ULL;
    atomic_store_explicit(&pool->gen, next_gen, memory_order_seq_cst);
    if (atomic_load_explicit(&pool->sleeping, memory_order_seq_cst) > 0u) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->start_cv);
        pthread_mutex_unlock(&pool->mu);
    }

    for (;;) {
        const uint32_t idx = atomic_fetch_add_explicit(&pool->next_task, 1u, memory_order_relaxed);
        if (idx >= n_tasks) break;
        fn(arg, idx);
    }

    tpool_wait_workers(pool);
    pthread_mutex_unlock(&pool->dispatch_mu);
}

/* =========================================================================
 * 3. Fast Vectorized NEON / Scalar Exp, GELU & Activations (< 2e-7 err)
 * ========================================================================= */

static inline float fast_exp_scalar(float x) {
    if (isnan(x)) return x;
    if (x < -87.336544f) return 0.0f;
    if (x >  88.376262f) x = 88.376262f;
    const float log2e  = 1.4426950408889634f;
    const float ln2_hi = 0.693359375f;
    const float ln2_lo = -2.12194440e-4f;
    const float fx     = floorf(x * log2e + 0.5f);
    const float r      = (x - fx * ln2_hi) - fx * ln2_lo;
    const float p      = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
                         r * (0.041666668f + r * (0.008333334f + r * 0.001388889f)))));
    const int32_t n    = (int32_t)fx;
    uint32_t bits      = (uint32_t)(n + 127) << 23;
    float pow2n;
    memcpy(&pow2n, &bits, sizeof(pow2n));
    return p * pow2n;
}

static inline float fast_gelu_scalar(float x) {
    if (isnan(x)) return x;
    /* Exact Abramowitz-Stegun 7.1.26 erf approximation: max abs err < 2e-7 */
    const float inv_sqrt2 = 0.70710678118654752440f;
    float z = fabsf(x) * inv_sqrt2;
    if (z > 6.0f) z = 6.0f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    const float poly = t * (0.254829592f + t * (-0.284496736f +
                       t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    const float erf_abs = 1.0f - poly * fast_exp_scalar(-z * z);
    const float erf_x   = (x >= 0.0f) ? erf_abs : -erf_abs;
    return 0.5f * x * (1.0f + erf_x);
}

#if defined(__aarch64__)
static inline float32x4_t fast_exp_f32x4(float32x4_t x) {
    const float32x4_t v_lo    = vdupq_n_f32(-87.336544f);
    const float32x4_t v_hi    = vdupq_n_f32(88.376262f);
    const float32x4_t v_log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t v_ln2h  = vdupq_n_f32(0.693359375f);
    const float32x4_t v_ln2l  = vdupq_n_f32(-2.12194440e-4f);

    x = vmaxq_f32(vminq_f32(x, v_hi), v_lo);
    const float32x4_t fx = vrndnq_f32(vmulq_f32(x, v_log2e));
    float32x4_t r = vfmsq_f32(x, fx, v_ln2h);
    r = vfmsq_f32(r, fx, v_ln2l);

    float32x4_t p = vdupq_n_f32(0.001388889f);
    p = vfmaq_f32(vdupq_n_f32(0.008333334f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.041666668f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.16666667f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);

    const int32x4_t ni    = vaddq_s32(vcvtnq_s32_f32(fx), vdupq_n_s32(127));
    const float32x4_t p2n = vreinterpretq_f32_s32(vshlq_n_s32(ni, 23));
    return vmulq_f32(p, p2n);
}

static inline float32x4_t fast_gelu_f32x4(float32x4_t x) {
    const float32x4_t v_isq2 = vdupq_n_f32(0.70710678118654752440f);
    const float32x4_t v_six  = vdupq_n_f32(6.0f);
    const float32x4_t v_one  = vdupq_n_f32(1.0f);
    const float32x4_t v_half = vdupq_n_f32(0.5f);
    const uint32x4_t  v_sign = vdupq_n_u32(0x80000000u);

    float32x4_t z = vminq_f32(vmulq_f32(vabsq_f32(x), v_isq2), v_six);
    float32x4_t t = vdivq_f32(v_one, vfmaq_f32(v_one, z, vdupq_n_f32(0.3275911f)));

    float32x4_t poly = vdupq_n_f32(1.061405429f);
    poly = vfmaq_f32(vdupq_n_f32(-1.453152027f), poly, t);
    poly = vfmaq_f32(vdupq_n_f32(1.421413741f),  poly, t);
    poly = vfmaq_f32(vdupq_n_f32(-0.284496736f), poly, t);
    poly = vfmaq_f32(vdupq_n_f32(0.254829592f),  poly, t);
    poly = vmulq_f32(poly, t);

    const float32x4_t e       = fast_exp_f32x4(vnegq_f32(vmulq_f32(z, z)));
    const float32x4_t erf_abs = vfmsq_f32(v_one, poly, e);
    const float32x4_t erf_x   = vbslq_f32(v_sign, x, erf_abs);
    return vmulq_f32(vmulq_f32(v_half, x), vaddq_f32(v_one, erf_x));
}

static inline float32x4_t apply_act_f32x4(float32x4_t v, q4_ocr_act_t act, float p0, float p1) {
    switch (act) {
        case Q4_OCR_ACT_RELU:
            return vmaxq_f32(v, vdupq_n_f32(0.0f));
        case Q4_OCR_ACT_GELU:
            return fast_gelu_f32x4(v);
        case Q4_OCR_ACT_SIGMOID: {
            const float32x4_t v1 = vdupq_n_f32(1.0f);
            return vdivq_f32(v1, vaddq_f32(v1, fast_exp_f32x4(vnegq_f32(v))));
        }
        case Q4_OCR_ACT_HARDSIGMOID: {
            float32x4_t hs = vfmaq_f32(vdupq_n_f32(p1), v, vdupq_n_f32(p0));
            return vminq_f32(vmaxq_f32(hs, vdupq_n_f32(0.0f)), vdupq_n_f32(1.0f));
        }
        case Q4_OCR_ACT_HARDSWISH_AFFINE: {
            float32x4_t hs = vfmaq_f32(vdupq_n_f32(0.5f), v, vdupq_n_f32(1.0f / 6.0f));
            hs = vminq_f32(vmaxq_f32(hs, vdupq_n_f32(0.0f)), vdupq_n_f32(1.0f));
            return vfmaq_f32(vdupq_n_f32(p1), vmulq_f32(v, hs), vdupq_n_f32(p0));
        }
        default:
            return v;
    }
}
#endif

static inline float apply_act_scalar(float v, q4_ocr_act_t act, float p0, float p1) {
    switch (act) {
        case Q4_OCR_ACT_RELU:
            return (v > 0.0f) ? v : 0.0f;
        case Q4_OCR_ACT_GELU:
            return fast_gelu_scalar(v);
        case Q4_OCR_ACT_SIGMOID:
            return 1.0f / (1.0f + fast_exp_scalar(-v));
        case Q4_OCR_ACT_HARDSIGMOID: {
            float hs = v * p0 + p1;
            if (hs < 0.0f) hs = 0.0f;
            if (hs > 1.0f) hs = 1.0f;
            return hs;
        }
        case Q4_OCR_ACT_HARDSWISH_AFFINE: {
            float hs = v * (1.0f / 6.0f) + 0.5f;
            if (hs < 0.0f) hs = 0.0f;
            if (hs > 1.0f) hs = 1.0f;
            return p0 * (v * hs) + p1;
        }
        default:
            return v;
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
__attribute__((target("avx2"))) OCR_NO_FMA_OPT
static inline __m256 fast_exp_f32x8_avx2(__m256 x) {
    const __m256 v_lo    = _mm256_set1_ps(-87.336544f);
    const __m256 v_hi    = _mm256_set1_ps(88.376262f);
    const __m256 v_zero  = _mm256_setzero_ps();
    const __m256 v_half  = _mm256_set1_ps(0.5f);
    const __m256 v_one   = _mm256_set1_ps(1.0f);
    const __m256 v_log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 v_ln2h  = _mm256_set1_ps(0.693359375f);
    const __m256 v_ln2l  = _mm256_set1_ps(-2.12194440e-4f);

    const __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    const __m256 lt_lo  = _mm256_cmp_ps(x, v_lo, _CMP_LT_OQ);
    const __m256 gt_hi  = _mm256_cmp_ps(x, v_hi, _CMP_GT_OQ);
    __m256 xc = _mm256_blendv_ps(x, v_hi, gt_hi);
    xc = _mm256_blendv_ps(xc, v_lo, _mm256_or_ps(is_nan, lt_lo));

    const __m256 fx = _mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(xc, v_log2e), v_half));
    const __m256 r  = _mm256_sub_ps(_mm256_sub_ps(xc, _mm256_mul_ps(fx, v_ln2h)),
                                    _mm256_mul_ps(fx, v_ln2l));
    __m256 p = _mm256_set1_ps(0.001388889f);
    p = _mm256_add_ps(_mm256_set1_ps(0.008333334f), _mm256_mul_ps(r, p));
    p = _mm256_add_ps(_mm256_set1_ps(0.041666668f), _mm256_mul_ps(r, p));
    p = _mm256_add_ps(_mm256_set1_ps(0.16666667f),  _mm256_mul_ps(r, p));
    p = _mm256_add_ps(v_half,                       _mm256_mul_ps(r, p));
    p = _mm256_add_ps(v_one,                        _mm256_mul_ps(r, p));
    p = _mm256_add_ps(v_one,                        _mm256_mul_ps(r, p));

    const __m256i ni = _mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127));
    const __m256 p2n = _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23));
    __m256 res = _mm256_mul_ps(p, p2n);
    res = _mm256_blendv_ps(res, v_zero, lt_lo);
    res = _mm256_blendv_ps(res, x, is_nan);
    return res;
}

__attribute__((target("avx2"))) OCR_NO_FMA_OPT
static inline __m256 fast_gelu_f32x8_avx2(__m256 x) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one  = _mm256_set1_ps(1.0f);
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_six  = _mm256_set1_ps(6.0f);
    const __m256 v_isq2 = _mm256_set1_ps(0.70710678118654752440f);
    const __m256 v_abs  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v_sign = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));

    const __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    __m256 z = _mm256_mul_ps(_mm256_and_ps(x, v_abs), v_isq2);
    z = _mm256_blendv_ps(z, v_six, _mm256_cmp_ps(z, v_six, _CMP_GT_OQ));
    z = _mm256_blendv_ps(z, v_zero, is_nan);

    const __m256 t = _mm256_div_ps(v_one, _mm256_add_ps(v_one, _mm256_mul_ps(_mm256_set1_ps(0.3275911f), z)));
    __m256 poly = _mm256_set1_ps(1.061405429f);
    poly = _mm256_add_ps(_mm256_set1_ps(-1.453152027f), _mm256_mul_ps(t, poly));
    poly = _mm256_add_ps(_mm256_set1_ps(1.421413741f),  _mm256_mul_ps(t, poly));
    poly = _mm256_add_ps(_mm256_set1_ps(-0.284496736f), _mm256_mul_ps(t, poly));
    poly = _mm256_add_ps(_mm256_set1_ps(0.254829592f),  _mm256_mul_ps(t, poly));
    poly = _mm256_mul_ps(t, poly);

    const __m256 nz2     = _mm256_xor_ps(_mm256_mul_ps(z, z), v_sign);
    const __m256 erf_abs = _mm256_sub_ps(v_one, _mm256_mul_ps(poly, fast_exp_f32x8_avx2(nz2)));
    const __m256 neg_erf = _mm256_xor_ps(erf_abs, v_sign);
    const __m256 ge0     = _mm256_cmp_ps(x, v_zero, _CMP_GE_OQ);
    const __m256 erf_x   = _mm256_blendv_ps(neg_erf, erf_abs, ge0);
    const __m256 res     = _mm256_mul_ps(_mm256_mul_ps(v_half, x), _mm256_add_ps(v_one, erf_x));
    return _mm256_blendv_ps(res, x, is_nan);
}

__attribute__((target("avx2"))) OCR_NO_FMA_OPT
static inline __m256 apply_act_f32x8_avx2(__m256 v, q4_ocr_act_t act, float p0, float p1) {
    switch (act) {
        case Q4_OCR_ACT_RELU:
            return _mm256_blendv_ps(_mm256_setzero_ps(), v, _mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_GT_OQ));
        case Q4_OCR_ACT_GELU:
            return fast_gelu_f32x8_avx2(v);
        case Q4_OCR_ACT_SIGMOID: {
            const __m256 v1 = _mm256_set1_ps(1.0f);
            const __m256 nv = _mm256_xor_ps(v, _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u)));
            return _mm256_div_ps(v1, _mm256_add_ps(v1, fast_exp_f32x8_avx2(nv)));
        }
        case Q4_OCR_ACT_HARDSIGMOID: {
            const __m256 v0 = _mm256_setzero_ps();
            const __m256 v1 = _mm256_set1_ps(1.0f);
            __m256 hs = _mm256_add_ps(_mm256_mul_ps(v, _mm256_set1_ps(p0)), _mm256_set1_ps(p1));
            hs = _mm256_blendv_ps(hs, v0, _mm256_cmp_ps(hs, v0, _CMP_LT_OQ));
            hs = _mm256_blendv_ps(hs, v1, _mm256_cmp_ps(hs, v1, _CMP_GT_OQ));
            return hs;
        }
        case Q4_OCR_ACT_HARDSWISH_AFFINE: {
            const __m256 v0 = _mm256_setzero_ps();
            const __m256 v1 = _mm256_set1_ps(1.0f);
            __m256 hs = _mm256_add_ps(_mm256_mul_ps(v, _mm256_set1_ps(1.0f / 6.0f)), _mm256_set1_ps(0.5f));
            hs = _mm256_blendv_ps(hs, v0, _mm256_cmp_ps(hs, v0, _CMP_LT_OQ));
            hs = _mm256_blendv_ps(hs, v1, _mm256_cmp_ps(hs, v1, _CMP_GT_OQ));
            return _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(p0), _mm256_mul_ps(v, hs)), _mm256_set1_ps(p1));
        }
        default:
            return v;
    }
}

__attribute__((target("avx2"))) OCR_NO_FMA_OPT
static void ocr_fast_exp_vec_avx2(const float *in, float *out, size_t n) {
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(out + i, fast_exp_f32x8_avx2(_mm256_loadu_ps(in + i)));
    }
    for (; i < n; i++) out[i] = fast_exp_scalar(in[i]);
}

__attribute__((target("avx2"))) OCR_NO_FMA_OPT
static void ocr_apply_act_vec_avx2(float *x, size_t n, q4_ocr_act_t act, float p0, float p1) {
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(x + i, apply_act_f32x8_avx2(_mm256_loadu_ps(x + i), act, p0, p1));
    }
    for (; i < n; i++) x[i] = apply_act_scalar(x[i], act, p0, p1);
}

__attribute__((target("avx2"))) OCR_NO_FMA_OPT
static void ocr_quantize_row_avx2(const float *src, uint32_t K, int8_t *dst, float *out_scale) {
    const __m256 v_abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vm0 = _mm256_setzero_ps(), vm1 = _mm256_setzero_ps();
    uint32_t k = 0u;
    for (; k + 16u <= K; k += 16u) {
        vm0 = _mm256_max_ps(vm0, _mm256_and_ps(_mm256_loadu_ps(src + k),      v_abs));
        vm1 = _mm256_max_ps(vm1, _mm256_and_ps(_mm256_loadu_ps(src + k + 8u), v_abs));
    }
    vm0 = _mm256_max_ps(vm0, vm1);
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm0), _mm256_extractf128_ps(vm0, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    float max_abs = _mm_cvtss_f32(m4);
    for (; k < K; k++) {
        const float v = fabsf(src[k]);
        if (v > max_abs) max_abs = v;
    }
    if (max_abs < 1e-12f) {
        *out_scale = 0.0f;
        memset(dst, 0, K);
        return;
    }
    const float sc     = max_abs * (1.0f / 127.0f);
    const float inv_sc = 127.0f / max_abs;
    *out_scale = sc;

    const __m256  v_inv  = _mm256_set1_ps(inv_sc);
    const __m256i v_p127 = _mm256_set1_epi32(127);
    const __m256i v_m127 = _mm256_set1_epi32(-127);
    k = 0u;
    for (; k + 16u <= K; k += 16u) {
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + k),      v_inv));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + k + 8u), v_inv));
        q0 = _mm256_min_epi32(_mm256_max_epi32(q0, v_m127), v_p127);
        q1 = _mm256_min_epi32(_mm256_max_epi32(q1, v_m127), v_p127);
        const __m256i p16 = _mm256_packs_epi32(q0, q1);
        const __m128i lo  = _mm256_castsi256_si128(p16);
        const __m128i hi  = _mm256_extracti128_si256(p16, 1);
        /* p16 lanes: lo=[q0[0..3], q1[0..3]], hi=[q0[4..7], q1[4..7]] -> reorder to [q0[0..7], q1[0..7]] */
        const __m128i q0_16 = _mm_unpacklo_epi64(lo, hi);
        const __m128i q1_16 = _mm_unpackhi_epi64(lo, hi);
        _mm_storeu_si128((__m128i *)(void *)(dst + k), _mm_packs_epi16(q0_16, q1_16));
    }
    for (; k < K; k++) {
        int32_t q = (int32_t)lrintf(src[k] * inv_sc);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[k] = (int8_t)q;
    }
}
#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#endif
#endif

void q4_ocr_fast_exp_vec(const float *in, float *out, size_t n) {
    size_t i = 0u;
#if defined(__aarch64__)
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(out + i, fast_exp_f32x4(vld1q_f32(in + i)));
    }
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (n >= 8u && (ocr_get_x86_caps() & OCR_X86_CAP_AVX2) != 0u) {
        ocr_fast_exp_vec_avx2(in, out, n);
        return;
    }
#endif
    for (; i < n; i++) out[i] = fast_exp_scalar(in[i]);
}

void q4_ocr_apply_act_inplace(float *x, size_t n, q4_ocr_act_t act, float p0, float p1) {
    if (act == Q4_OCR_ACT_NONE || n == 0u) return;
    size_t i = 0u;
#if defined(__aarch64__)
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(x + i, apply_act_f32x4(vld1q_f32(x + i), act, p0, p1));
    }
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (n >= 8u && (ocr_get_x86_caps() & OCR_X86_CAP_AVX2) != 0u) {
        ocr_apply_act_vec_avx2(x, n, act, p0, p1);
        return;
    }
#endif
    for (; i < n; i++) x[i] = apply_act_scalar(x[i], act, p0, p1);
}

typedef struct ocr_act_job {
    float       *x;
    size_t       n;
    q4_ocr_act_t act;
    float        p0, p1;
} ocr_act_job_t;

static void ocr_act_worker(void *arg, uint32_t tid, uint32_t nt) {
    const ocr_act_job_t *j = (const ocr_act_job_t *)arg;
    const size_t i0 = (j->n * tid) / nt;
    const size_t i1 = (j->n * (tid + 1u)) / nt;
    if (i0 < i1) q4_ocr_apply_act_inplace(j->x + i0, i1 - i0, j->act, j->p0, j->p1);
}

void q4_ocr_apply_act_par(q4_ocr_tpool_t *pool, float *x, size_t n, q4_ocr_act_t act, float p0, float p1) {
    if (act == Q4_OCR_ACT_NONE || n == 0u) return;
    if (!pool || n < 4096u) {
        q4_ocr_apply_act_inplace(x, n, act, p0, p1);
        return;
    }
    ocr_act_job_t aj = { x, n, act, p0, p1 };
    q4_ocr_tpool_run(pool, q4_ocr_tpool_size(pool), ocr_act_worker, &aj);
}

void q4_ocr_gelu_inplace(float *x, size_t n) {
    q4_ocr_apply_act_inplace(x, n, Q4_OCR_ACT_GELU, 0.0f, 0.0f);
}

void q4_ocr_gelu_inplace_par(q4_ocr_tpool_t *pool, float *x, size_t n) {
    q4_ocr_apply_act_par(pool, x, n, Q4_OCR_ACT_GELU, 0.0f, 0.0f);
}

void q4_ocr_relu_inplace(float *x, size_t n) {
    q4_ocr_apply_act_inplace(x, n, Q4_OCR_ACT_RELU, 0.0f, 0.0f);
}

void q4_ocr_hardsigmoid_inplace(float *x, size_t n) {
    q4_ocr_apply_act_inplace(x, n, Q4_OCR_ACT_HARDSIGMOID, 1.0f / 6.0f, 0.5f);
}

void q4_ocr_hardswish_inplace(float *x, size_t n) {
    q4_ocr_apply_act_inplace(x, n, Q4_OCR_ACT_HARDSWISH_AFFINE, 1.0f, 0.0f);
}

void q4_ocr_sigmoid_inplace(float *x, size_t n) {
    q4_ocr_apply_act_inplace(x, n, Q4_OCR_ACT_SIGMOID, 0.0f, 0.0f);
}

/* =========================================================================
 * 4. Dynamic Per-Row INT8 Quantization, Q8 Weight Packing & SMMLA/SDOT GEMM
 * ========================================================================= */

static void quantize_row_f32_to_i8(const float *src, uint32_t K, int8_t *dst, float *out_scale) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (K >= 16u && (ocr_get_x86_caps() & OCR_X86_CAP_AVX2) != 0u) {
        ocr_quantize_row_avx2(src, K, dst, out_scale);
        return;
    }
#endif
    float max_abs = 0.0f;
    uint32_t k = 0u;
#if defined(__aarch64__)
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    for (; k + 8u <= K; k += 8u) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(src + k)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(src + k + 4u)));
    }
    vmax0   = vmaxq_f32(vmax0, vmax1);
    max_abs = vmaxvq_f32(vmax0);
#endif
    for (; k < K; k++) {
        const float v = fabsf(src[k]);
        if (v > max_abs) max_abs = v;
    }
    if (max_abs < 1e-12f) {
        *out_scale = 0.0f;
        memset(dst, 0, K);
        return;
    }
    const float sc     = max_abs * (1.0f / 127.0f);
    const float inv_sc = 127.0f / max_abs;
    *out_scale = sc;

    k = 0u;
#if defined(__aarch64__)
    const float32x4_t v_inv = vdupq_n_f32(inv_sc);
    for (; k + 8u <= K; k += 8u) {
        int32x4_t q0  = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + k), v_inv));
        int32x4_t q1  = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + k + 4u), v_inv));
        int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        vst1_s8(dst + k, vqmovn_s16(q16));
    }
#endif
    for (; k < K; k++) {
        int32_t q = (int32_t)lrintf(src[k] * inv_sc);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[k] = (int8_t)q;
    }
}

/* Pack 8 rows of [K] int8 into SMMLA layout: [k_blk8][4 pairs][2 rows x 8 bytes] */
static void pack_8rows_smmla(const int8_t *src_rows, uint32_t n_valid, uint32_t K,
                             uint32_t k_blk8, int8_t *dst) {
    if (n_valid == 8u && (K & 7u) == 0u) {
        const int8_t *r0 = src_rows + (size_t)0u * K;
        const int8_t *r1 = src_rows + (size_t)1u * K;
        const int8_t *r2 = src_rows + (size_t)2u * K;
        const int8_t *r3 = src_rows + (size_t)3u * K;
        const int8_t *r4 = src_rows + (size_t)4u * K;
        const int8_t *r5 = src_rows + (size_t)5u * K;
        const int8_t *r6 = src_rows + (size_t)6u * K;
        const int8_t *r7 = src_rows + (size_t)7u * K;
        uint32_t kb = 0u;
#if defined(__aarch64__)
        /* Base ARMv8.0-A AdvSIMD 2-K-block (16B) vector zipper: 2x fewer loads & stores */
        for (; kb + 2u <= k_blk8; kb += 2u) {
            const size_t k0 = (size_t)kb * 8u;
            int8_t *out0 = dst + (size_t)kb * 64u;
            int8_t *out1 = out0 + 64u;
            const int64x2_t v0 = vreinterpretq_s64_s8(vld1q_s8(r0 + k0));
            const int64x2_t v1 = vreinterpretq_s64_s8(vld1q_s8(r1 + k0));
            const int64x2_t v2 = vreinterpretq_s64_s8(vld1q_s8(r2 + k0));
            const int64x2_t v3 = vreinterpretq_s64_s8(vld1q_s8(r3 + k0));
            const int64x2_t v4 = vreinterpretq_s64_s8(vld1q_s8(r4 + k0));
            const int64x2_t v5 = vreinterpretq_s64_s8(vld1q_s8(r5 + k0));
            const int64x2_t v6 = vreinterpretq_s64_s8(vld1q_s8(r6 + k0));
            const int64x2_t v7 = vreinterpretq_s64_s8(vld1q_s8(r7 + k0));
            vst1q_s8(out0 +  0u, vreinterpretq_s8_s64(vzip1q_s64(v0, v1)));
            vst1q_s8(out0 + 16u, vreinterpretq_s8_s64(vzip1q_s64(v2, v3)));
            vst1q_s8(out0 + 32u, vreinterpretq_s8_s64(vzip1q_s64(v4, v5)));
            vst1q_s8(out0 + 48u, vreinterpretq_s8_s64(vzip1q_s64(v6, v7)));
            vst1q_s8(out1 +  0u, vreinterpretq_s8_s64(vzip2q_s64(v0, v1)));
            vst1q_s8(out1 + 16u, vreinterpretq_s8_s64(vzip2q_s64(v2, v3)));
            vst1q_s8(out1 + 32u, vreinterpretq_s8_s64(vzip2q_s64(v4, v5)));
            vst1q_s8(out1 + 48u, vreinterpretq_s8_s64(vzip2q_s64(v6, v7)));
        }
#endif
        for (; kb < k_blk8; kb++) {
            const size_t k0 = (size_t)kb * 8u;
            int8_t *out     = dst + (size_t)kb * 64u;
            memcpy(out +  0u, r0 + k0, 8u);
            memcpy(out +  8u, r1 + k0, 8u);
            memcpy(out + 16u, r2 + k0, 8u);
            memcpy(out + 24u, r3 + k0, 8u);
            memcpy(out + 32u, r4 + k0, 8u);
            memcpy(out + 40u, r5 + k0, 8u);
            memcpy(out + 48u, r6 + k0, 8u);
            memcpy(out + 56u, r7 + k0, 8u);
        }
        return;
    }
    for (uint32_t kb = 0u; kb < k_blk8; kb++) {
        const uint32_t k0  = kb * 8u;
        const uint32_t rem = (k0 < K) ? ((K - k0 >= 8u) ? 8u : (K - k0)) : 0u;
        int8_t *out = dst + (size_t)kb * 64u;
        for (uint32_t r = 0u; r < 8u; r++) {
            int8_t *orow = out + (size_t)r * 8u;
            if (r < n_valid && rem == 8u) {
                memcpy(orow, src_rows + (size_t)r * K + k0, 8u);
            } else if (r < n_valid && rem > 0u) {
                memcpy(orow, src_rows + (size_t)r * K + k0, rem);
                memset(orow + rem, 0, 8u - rem);
            } else {
                memset(orow, 0, 8u);
            }
        }
    }
}

/* Pack 8 rows of [K] int8 into SDOT layout: [k_blk4][2 quads][4 rows x 4 bytes] */
static void pack_8rows_sdot(const int8_t *src_rows, uint32_t n_valid, uint32_t K,
                            uint32_t k_blk4, int8_t *dst) {
    if (n_valid == 8u && (K & 3u) == 0u) {
        const int8_t *r0 = src_rows + (size_t)0u * K;
        const int8_t *r1 = src_rows + (size_t)1u * K;
        const int8_t *r2 = src_rows + (size_t)2u * K;
        const int8_t *r3 = src_rows + (size_t)3u * K;
        const int8_t *r4 = src_rows + (size_t)4u * K;
        const int8_t *r5 = src_rows + (size_t)5u * K;
        const int8_t *r6 = src_rows + (size_t)6u * K;
        const int8_t *r7 = src_rows + (size_t)7u * K;
        for (uint32_t kb = 0u; kb < k_blk4; kb++) {
            const size_t k0 = (size_t)kb * 4u;
            int8_t *out     = dst + (size_t)kb * 32u;
            memcpy(out +  0u, r0 + k0, 4u);
            memcpy(out +  4u, r1 + k0, 4u);
            memcpy(out +  8u, r2 + k0, 4u);
            memcpy(out + 12u, r3 + k0, 4u);
            memcpy(out + 16u, r4 + k0, 4u);
            memcpy(out + 20u, r5 + k0, 4u);
            memcpy(out + 24u, r6 + k0, 4u);
            memcpy(out + 28u, r7 + k0, 4u);
        }
        return;
    }
    for (uint32_t kb = 0u; kb < k_blk4; kb++) {
        const uint32_t k0  = kb * 4u;
        const uint32_t rem = (k0 < K) ? ((K - k0 >= 4u) ? 4u : (K - k0)) : 0u;
        int8_t *out = dst + (size_t)kb * 32u;
        for (uint32_t r = 0u; r < 8u; r++) {
            int8_t *orow = out + (size_t)r * 4u;
            if (r < n_valid && rem == 4u) {
                memcpy(orow, src_rows + (size_t)r * K + k0, 4u);
            } else if (r < n_valid && rem > 0u) {
                memcpy(orow, src_rows + (size_t)r * K + k0, rem);
                memset(orow + rem, 0, 4u - rem);
            } else {
                memset(orow, 0, 4u);
            }
        }
    }
}

static inline bool ocr_math_mul_sz(size_t a, size_t b, size_t *out) {
    if (a == 0u || b == 0u) { *out = 0u; return true; }
    if (b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

size_t q4_ocr_q8_packed_bytes(q4_ocr_backend_t backend, uint32_t N, uint32_t K) {
    if (N == 0u || K == 0u) return 0u;
    backend = ocr_clamp_backend(backend);
    if (backend == Q4_OCR_BACKEND_ARM64_I8MM) {
        if (N > UINT32_MAX - 7u || K > UINT32_MAX - 7u) return 0u;
        const size_t n8 = (size_t)((N + 7u) & ~7u);
        const size_t k8 = (size_t)((K + 7u) & ~7u);
        if (n8 > SIZE_MAX / k8) return 0u;
        return n8 * k8;
    }
    if (backend == Q4_OCR_BACKEND_ARM64_SDOT) {
        if (N > UINT32_MAX - 7u || K > UINT32_MAX - 3u) return 0u;
        const size_t n8 = (size_t)((N + 7u) & ~7u);
        const size_t k4 = (size_t)((K + 3u) & ~3u);
        if (n8 > SIZE_MAX / k4) return 0u;
        return n8 * k4;
    }
    return 0u;
}

void q4_ocr_q8_pack_weights(q4_ocr_backend_t backend,
                            const int8_t *B_i8,
                            uint32_t N,
                            uint32_t K,
                            int8_t *dst_packed) {
    if (!B_i8 || !dst_packed || N == 0u || K == 0u) return;
    backend = ocr_clamp_backend(backend);
    if (backend == Q4_OCR_BACKEND_ARM64_I8MM) {
        if (N > UINT32_MAX - 7u || K > UINT32_MAX - 7u) return;
        const uint32_t k_pad = (K + 7u) & ~7u;
        const uint32_t k_blk = k_pad / 8u;
        const size_t   p_sz  = (size_t)8u * k_pad;
        for (uint32_t n = 0u; n < N; n += 8u) {
            const uint32_t nr = (n + 8u <= N) ? 8u : (N - n);
            pack_8rows_smmla(B_i8 + (size_t)n * K, nr, K, k_blk, dst_packed + (size_t)(n / 8u) * p_sz);
        }
    } else if (backend == Q4_OCR_BACKEND_ARM64_SDOT) {
        if (N > UINT32_MAX - 7u || K > UINT32_MAX - 3u) return;
        const uint32_t k_pad = (K + 3u) & ~3u;
        const uint32_t k_blk = k_pad / 4u;
        const size_t   p_sz  = (size_t)8u * k_pad;
        for (uint32_t n = 0u; n < N; n += 8u) {
            const uint32_t nr = (n + 8u <= N) ? 8u : (N - n);
            pack_8rows_sdot(B_i8 + (size_t)n * K, nr, K, k_blk, dst_packed + (size_t)(n / 8u) * p_sz);
        }
    }
}

/* --- Dynamic 2D-tiled Q8_ROW GEMM --- */

typedef struct ocr_quant_a_dyn_job {
    q4_ocr_backend_t backend;
    const float     *A_f32;
    int8_t          *A_out;
    float           *a_scales;
    uint32_t         M, K, k_pad;
    _Atomic int     *err;
} ocr_quant_a_dyn_job_t;

static void ocr_quant_a_dyn_worker(void *arg, uint32_t mt) {
    const ocr_quant_a_dyn_job_t *j = (const ocr_quant_a_dyn_job_t *)arg;
    if (atomic_load_explicit(j->err, memory_order_relaxed) != Q4_OCR_OK) return;
    const uint32_t m0 = mt * 8u;
    const uint32_t mr = (m0 + 8u <= j->M) ? 8u : (j->M - m0);
#if defined(__aarch64__)
    if (j->backend == Q4_OCR_BACKEND_ARM64_I8MM || j->backend == Q4_OCR_BACKEND_ARM64_SDOT) {
        int8_t row_stack[8u * 2048u];
        const size_t need = (size_t)8u * j->K;
        int8_t *tmp_rows = (need <= sizeof(row_stack)) ? row_stack : (int8_t *)malloc(need);
        if (!tmp_rows) {
            atomic_store_explicit(j->err, Q4_OCR_ERR_OOM, memory_order_relaxed);
            return;
        }
        for (uint32_t r = 0u; r < mr; r++) {
            quantize_row_f32_to_i8(j->A_f32 + (size_t)(m0 + r) * j->K,
                                   j->K, tmp_rows + (size_t)r * j->K,
                                   &j->a_scales[m0 + r]);
        }
        for (uint32_t r = mr; r < 8u; r++) j->a_scales[m0 + r] = 0.0f;
        int8_t *dst = j->A_out + (size_t)mt * 8u * j->k_pad;
        if (j->backend == Q4_OCR_BACKEND_ARM64_I8MM) {
            pack_8rows_smmla(tmp_rows, mr, j->K, j->k_pad / 8u, dst);
        } else {
            pack_8rows_sdot(tmp_rows, mr, j->K, j->k_pad / 4u, dst);
        }
        if (tmp_rows != row_stack) free(tmp_rows);
        return;
    }
#endif
    for (uint32_t r = 0u; r < mr; r++) {
        quantize_row_f32_to_i8(j->A_f32 + (size_t)(m0 + r) * j->K,
                               j->K, j->A_out + (size_t)(m0 + r) * j->K,
                               &j->a_scales[m0 + r]);
    }
}

typedef struct ocr_qgemm_dyn_job {
    q4_ocr_backend_t backend;
    const int8_t    *A_buf;
    const float     *a_scales;
    const int8_t    *B_i8;
    const int8_t    *B_packed;
    const float     *b_scales;
    const float     *b_scales_pad;
    const float     *bias_opt;
    float           *C;
    uint32_t         M, N, K, k_pad;
    size_t           ldc;
    q4_ocr_act_t     act;
    bool             add_to_c;
    uint32_t         n_blk;       /* columns per dynamic task (multiple of 24 for SMMLA, else 8) */
    uint32_t         m_blk;       /* rows per dynamic task (multiple of 8) */
    uint32_t         m_groups;
    uint32_t         n_groups;
    uint32_t         x86_caps;
    _Atomic int     *err;
} ocr_qgemm_dyn_job_t;

/* Branchless ruy-style 2D Hilbert + U-order block-map bijection:
 * maps linear task_idx in [0, m_groups * n_groups) -> (mg, ng) preserving
 * 2D L2 cache locality across adjacent tasks without heap/table overhead. */
void q4_ocr_blockmap_mng(uint32_t task_idx,
                         uint32_t m_groups,
                         uint32_t n_groups,
                         uint32_t *out_mg,
                         uint32_t *out_ng) {
    if (m_groups == 0u || n_groups == 0u) {
        if (out_mg) *out_mg = 0u;
        if (out_ng) *out_ng = 0u;
        return;
    }
    const uint32_t min_d = (m_groups < n_groups) ? m_groups : n_groups;
    uint32_t side = 1u;
    while ((side << 1) <= min_d) side <<= 1;

    const uint32_t mb = m_groups / side;
    const uint32_t nb = n_groups / side;
    const uint32_t sq = side * side;
    const uint32_t main_tasks = mb * nb * sq;

    if (task_idx < main_tasks) {
        const uint32_t blk = task_idx / sq;
        const uint32_t d   = task_idx % sq;
        const uint32_t bm  = blk / nb;
        const uint32_t bnr = blk % nb;
        const uint32_t bn  = (bm & 1u) ? (nb - 1u - bnr) : bnr;
        uint32_t x = 0u, y = 0u, t = d;
        for (uint32_t s = 1u; s < side; s <<= 1) {
            const uint32_t rx     = 1u & (t >> 1);
            const uint32_t ry     = 1u & (t ^ rx);
            const uint32_t m_ry0  = 0u - (ry ^ 1u);
            const uint32_t m_flip = m_ry0 & (0u - rx);
            const uint32_t sm1    = s - 1u;
            x = (x & ~m_flip) | ((sm1 - x) & m_flip);
            y = (y & ~m_flip) | ((sm1 - y) & m_flip);
            const uint32_t x_sw   = (x & ~m_ry0) | (y & m_ry0);
            const uint32_t y_sw   = (y & ~m_ry0) | (x & m_ry0);
            x = x_sw + s * rx;
            y = y_sw + s * ry;
            t >>= 2;
        }
        const uint32_t m_rev = 0u - (bm & 1u);
        x = (x & ~m_rev) | ((side - 1u - x) & m_rev);
        *out_mg = bm * side + y;
        *out_ng = bn * side + x;
        return;
    }

    const uint32_t rem_idx = task_idx - main_tasks;
    const uint32_t main_m  = mb * side;
    const uint32_t main_n  = nb * side;
    const uint32_t rem_n   = n_groups - main_n;
    const uint32_t right_tasks = main_m * rem_n;
    if (rem_idx < right_tasks) {
        const uint32_t rm  = rem_idx / rem_n;
        const uint32_t rnc = rem_idx % rem_n;
        *out_mg = rm;
        *out_ng = main_n + ((rm & 1u) ? (rem_n - 1u - rnc) : rnc);
        return;
    }

    const uint32_t bot_idx = rem_idx - right_tasks;
    const uint32_t rm  = bot_idx / n_groups;
    const uint32_t rnc = bot_idx % n_groups;
    *out_mg = main_m + rm;
    *out_ng = (rm & 1u) ? (n_groups - 1u - rnc) : rnc;
}

/* Opt-in 8x12 SMMLA toggle (default OFF: SM8850 ABBA showed 8x8 SMMLA beats 8x12
 * on Waraqa v1 N=192..768 shapes because 8-col B panels avoid half-panel re-reads). */
static inline bool ocr_smmla_8x12_opt_in(void) {
    const char *env = getenv("HARMONY_OCR_SMMLA_8X12");
    return (env != NULL && env[0] == '1' && env[1] == '\0');
}

#if defined(__aarch64__)
static inline void ocr_store_smmla_8x12_tile_neon(const float *c_tmp,
                                                  float *C_base, size_t ldc,
                                                  uint32_t m, uint32_t n,
                                                  uint32_t mr, uint32_t nr,
                                                  q4_ocr_act_t act, bool add_to_c) {
    float buf[8 * 12];
    const float *src_mat = c_tmp;
    if (act != Q4_OCR_ACT_NONE) {
        for (uint32_t idx = 0u; idx < mr * 12u; idx += 4u) {
            vst1q_f32(buf + idx, apply_act_f32x4(vld1q_f32(c_tmp + idx), act, 0.0f, 0.0f));
        }
        src_mat = buf;
    }
    if (add_to_c) {
        for (uint32_t r = 0u; r < mr; r++) {
            float *dst = C_base + (size_t)(m + r) * ldc + n;
            const float *src = src_mat + (size_t)r * 12u;
            if (nr == 12u) {
                vst1q_f32(dst,      vaddq_f32(vld1q_f32(dst),      vld1q_f32(src)));
                vst1q_f32(dst + 4u, vaddq_f32(vld1q_f32(dst + 4u), vld1q_f32(src + 4u)));
                vst1q_f32(dst + 8u, vaddq_f32(vld1q_f32(dst + 8u), vld1q_f32(src + 8u)));
            } else {
                for (uint32_t c = 0u; c < nr; c++) dst[c] += src[c];
            }
        }
    } else {
        for (uint32_t r = 0u; r < mr; r++) {
            memcpy(C_base + (size_t)(m + r) * ldc + n, src_mat + (size_t)r * 12u, nr * sizeof(float));
        }
    }
}

/* Convert 8x12 SMMLA-ordered int32 accumulator [24][4] -> FP32 [8][12] (0-ULP exact!) */
static inline void ocr_finish_smmla_8x12_i32_neon(const int32_t *c_i32,
                                                  const float *a_sc,
                                                  const float *b_sc,
                                                  const float *bias_opt,
                                                  float *c_out_8x12) {
    const float32x4_t vb0 = vld1q_f32(b_sc);
    const float32x4_t vb1 = vld1q_f32(b_sc + 4u);
    const float32x4_t vb2 = vld1q_f32(b_sc + 8u);
    const float32x4_t bi0 = bias_opt ? vld1q_f32(bias_opt)      : vdupq_n_f32(0.0f);
    const float32x4_t bi1 = bias_opt ? vld1q_f32(bias_opt + 4u) : vdupq_n_f32(0.0f);
    const float32x4_t bi2 = bias_opt ? vld1q_f32(bias_opt + 8u) : vdupq_n_f32(0.0f);

    for (uint32_t rp = 0u; rp < 4u; rp++) {
        const int32_t *p = c_i32 + (size_t)rp * 24u;
        const uint64x2_t q0 = vreinterpretq_u64_s32(vld1q_s32(p +  0u));
        const uint64x2_t q1 = vreinterpretq_u64_s32(vld1q_s32(p +  4u));
        const uint64x2_t q2 = vreinterpretq_u64_s32(vld1q_s32(p +  8u));
        const uint64x2_t q3 = vreinterpretq_u64_s32(vld1q_s32(p + 12u));
        const uint64x2_t q4 = vreinterpretq_u64_s32(vld1q_s32(p + 16u));
        const uint64x2_t q5 = vreinterpretq_u64_s32(vld1q_s32(p + 20u));

        const float32x4_t ae = vdupq_n_f32(a_sc[rp * 2u + 0u]);
        float32x4_t e0 = vcvtq_f32_s32(vreinterpretq_s32_u64(vtrn1q_u64(q0, q1)));
        float32x4_t e1 = vcvtq_f32_s32(vreinterpretq_s32_u64(vtrn1q_u64(q2, q3)));
        float32x4_t e2 = vcvtq_f32_s32(vreinterpretq_s32_u64(vtrn1q_u64(q4, q5)));
        e0 = vaddq_f32(vmulq_f32(e0, vmulq_f32(vb0, ae)), bi0);
        e1 = vaddq_f32(vmulq_f32(e1, vmulq_f32(vb1, ae)), bi1);
        e2 = vaddq_f32(vmulq_f32(e2, vmulq_f32(vb2, ae)), bi2);
        float *de = c_out_8x12 + (size_t)(rp * 2u + 0u) * 12u;
        vst1q_f32(de, e0); vst1q_f32(de + 4u, e1); vst1q_f32(de + 8u, e2);

        const float32x4_t ao = vdupq_n_f32(a_sc[rp * 2u + 1u]);
        float32x4_t o0 = vcvtq_f32_s32(vreinterpretq_s32_u64(vtrn2q_u64(q0, q1)));
        float32x4_t o1 = vcvtq_f32_s32(vreinterpretq_s32_u64(vtrn2q_u64(q2, q3)));
        float32x4_t o2 = vcvtq_f32_s32(vreinterpretq_s32_u64(vtrn2q_u64(q4, q5)));
        o0 = vaddq_f32(vmulq_f32(o0, vmulq_f32(vb0, ao)), bi0);
        o1 = vaddq_f32(vmulq_f32(o1, vmulq_f32(vb1, ao)), bi1);
        o2 = vaddq_f32(vmulq_f32(o2, vmulq_f32(vb2, ao)), bi2);
        float *do_p = c_out_8x12 + (size_t)(rp * 2u + 1u) * 12u;
        vst1q_f32(do_p, o0); vst1q_f32(do_p + 4u, o1); vst1q_f32(do_p + 8u, o2);
    }
}

/* Dedicated pre-packed SMMLA 8x8 (default) / opt-in 8x12 + SDOT GEMM worker */
static void ocr_qgemm_asm_packed_worker(void *arg, uint32_t task_idx) {
    const ocr_qgemm_dyn_job_t *j = (const ocr_qgemm_dyn_job_t *)arg;
    uint32_t mg = 0u, ng = 0u;
    q4_ocr_blockmap_mng(task_idx, j->m_groups, j->n_groups, &mg, &ng);
    const uint32_t m0 = mg * j->m_blk;
    uint32_t       m1 = m0 + j->m_blk;
    if (m1 > j->M) m1 = j->M;
    const uint32_t n0 = ng * j->n_blk;
    uint32_t       n1 = n0 + j->n_blk;
    if (n1 > j->N) n1 = j->N;

    const bool     use_smmla = (j->backend == Q4_OCR_BACKEND_ARM64_I8MM);
    const uint32_t k_blocks  = use_smmla ? (j->k_pad / 8u) : (j->k_pad / 4u);
    const size_t   panel_b   = (size_t)8u * j->k_pad;
    float bsc_pad[8];
    float bias_pad[8];
    float c_tmp[96];

    uint32_t n = n0;

    /* Opt-in 8x12 SMMLA path (24 accumulators, KC=1024 blocking when k_pad > 1024) */
    if (use_smmla && ocr_smmla_8x12_opt_in() && (n & 7u) == 0u) {
        const uint32_t n_mt = (m1 - m0 + 7u) / 8u;
        while (n + 24u <= n1 || (n + 12u == n1)) {
            const uint32_t n_sub = (n + 24u <= n1) ? 2u : 1u;
            for (uint32_t sub = 0u; sub < n_sub; sub++) {
                const uint32_t nc = n + sub * 12u;
                const uint32_t p0 = nc / 8u;
                const int8_t *bp0, *bp1, *bp2;
                if ((nc & 7u) == 0u) {
                    bp0 = j->B_packed + (size_t)p0 * panel_b;
                    bp1 = bp0 + 32u;
                    bp2 = j->B_packed + (size_t)(p0 + 1u) * panel_b;
                } else {
                    bp0 = j->B_packed + (size_t)p0 * panel_b + 32u;
                    bp1 = j->B_packed + (size_t)(p0 + 1u) * panel_b;
                    bp2 = bp1 + 32u;
                }
                const float *bsc_ptr  = j->b_scales + nc;
                const float *bias_ptr = j->bias_opt ? (j->bias_opt + nc) : NULL;

                if (k_blocks > 128u && n_mt <= 4u) {
                    /* KC = 1024 (128 K-blocks) L1D-resident blocking with exact int32 accumulation! */
                    int32_t c_i32[4][96];
                    for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 128u) {
                        uint32_t kb_cnt = k_blocks - kb0;
                        if (kb_cnt > 128u) kb_cnt = 128u;
                        const size_t k_off = (size_t)kb0 * 64u;
                        const uint32_t acc_flag = (kb0 > 0u) ? 1u : 0u;
                        for (uint32_t mt = 0u; mt < n_mt; mt++) {
                            const uint32_t m = m0 + mt * 8u;
                            const int8_t *ap = j->A_buf + (size_t)(m / 8u) * panel_b + k_off;
                            q4ocr_gemm_i8_smmla_8x12_i32_aarch64(ap, bp0 + k_off, bp1 + k_off, bp2 + k_off,
                                                                 c_i32[mt], kb_cnt, acc_flag);
                        }
                    }
                    for (uint32_t mt = 0u; mt < n_mt; mt++) {
                        const uint32_t m  = m0 + mt * 8u;
                        const uint32_t mr = (m + 8u <= m1) ? 8u : (m1 - m);
                        ocr_finish_smmla_8x12_i32_neon(c_i32[mt], j->a_scales + m, bsc_ptr, bias_ptr, c_tmp);
                        ocr_store_smmla_8x12_tile_neon(c_tmp, j->C, j->ldc, m, nc, mr, 12u, j->act, j->add_to_c);
                    }
                } else {
                    for (uint32_t m = m0; m < m1; m += 8u) {
                        const uint32_t mr    = (m + 8u <= m1) ? 8u : (m1 - m);
                        const int8_t  *ap    = j->A_buf + (size_t)(m / 8u) * panel_b;
                        const float   *asc_p = j->a_scales + m;
                        const bool direct    = (mr == 8u && !j->add_to_c && j->act == Q4_OCR_ACT_NONE);
                        if (direct) {
                            q4ocr_gemm_i8_smmla_8x12_aarch64(ap, bp0, bp1, bp2,
                                                             j->C + (size_t)m * j->ldc + nc,
                                                             k_blocks, j->ldc, asc_p, bsc_ptr, bias_ptr);
                        } else {
                            q4ocr_gemm_i8_smmla_8x12_aarch64(ap, bp0, bp1, bp2,
                                                             c_tmp, k_blocks, 12u, asc_p, bsc_ptr, bias_ptr);
                            ocr_store_smmla_8x12_tile_neon(c_tmp, j->C, j->ldc, m, nc, mr, 12u, j->act, j->add_to_c);
                        }
                    }
                }
            }
            n += n_sub * 12u;
        }
    }

    for (; n < n1; n += 8u) {
        const uint32_t nr = (n + 8u <= n1) ? 8u : (n1 - n);
        const int8_t  *bp = j->B_packed + (size_t)(n / 8u) * panel_b;

        const float *bsc_ptr;
        if (nr == 8u) {
            bsc_ptr = j->b_scales + n;
        } else if (j->b_scales_pad) {
            bsc_ptr = j->b_scales_pad + n;
        } else {
            for (uint32_t i = 0u; i < 8u; i++) bsc_pad[i] = (i < nr) ? j->b_scales[n + i] : 0.0f;
            bsc_ptr = bsc_pad;
        }

        const float *bias_ptr = NULL;
        if (j->bias_opt) {
            if (nr == 8u) {
                bias_ptr = j->bias_opt + n;
            } else {
                for (uint32_t i = 0u; i < 8u; i++) bias_pad[i] = (i < nr) ? j->bias_opt[n + i] : 0.0f;
                bias_ptr = bias_pad;
            }
        }

        for (uint32_t m = m0; m < m1; m += 8u) {
            const uint32_t mr    = (m + 8u <= m1) ? 8u : (m1 - m);
            const int8_t  *ap    = j->A_buf + (size_t)(m / 8u) * panel_b;
            const float   *asc_p = j->a_scales + m;
            const bool direct    = (mr == 8u && nr == 8u && !j->add_to_c && j->act == Q4_OCR_ACT_NONE);
            if (direct) {
                float *dst = j->C + (size_t)m * j->ldc + n;
                if (use_smmla) q4ocr_gemm_i8_smmla_aarch64(ap, bp, dst, k_blocks, j->ldc, asc_p, bsc_ptr, bias_ptr);
                else           q4ocr_gemm_i8_sdot_aarch64(ap, bp, dst, k_blocks, j->ldc, asc_p, bsc_ptr, bias_ptr);
            } else {
                if (use_smmla) q4ocr_gemm_i8_smmla_aarch64(ap, bp, c_tmp, k_blocks, 8u, asc_p, bsc_ptr, bias_ptr);
                else           q4ocr_gemm_i8_sdot_aarch64(ap, bp, c_tmp, k_blocks, 8u, asc_p, bsc_ptr, bias_ptr);
                if (j->act != Q4_OCR_ACT_NONE) {
                    for (uint32_t idx = 0u; idx < mr * 8u; idx += 4u) {
                        vst1q_f32(c_tmp + idx, apply_act_f32x4(vld1q_f32(c_tmp + idx), j->act, 0.0f, 0.0f));
                    }
                }
                if (j->add_to_c) {
                    for (uint32_t r = 0u; r < mr; r++) {
                        float *dst = j->C + (size_t)(m + r) * j->ldc + n;
                        const float *src = c_tmp + (size_t)r * 8u;
                        if (nr == 8u) {
                            vst1q_f32(dst,      vaddq_f32(vld1q_f32(dst),      vld1q_f32(src)));
                            vst1q_f32(dst + 4u, vaddq_f32(vld1q_f32(dst + 4u), vld1q_f32(src + 4u)));
                        } else {
                            for (uint32_t c = 0u; c < nr; c++) dst[c] += src[c];
                        }
                    }
                } else {
                    for (uint32_t r = 0u; r < mr; r++) {
                        memcpy(j->C + (size_t)(m + r) * j->ldc + n, c_tmp + (size_t)r * 8u, nr * sizeof(float));
                    }
                }
            }
        }
    }
}

__attribute__((noinline))
static void ocr_qgemm_asm_unpacked_worker(void *arg, uint32_t task_idx) {
    const ocr_qgemm_dyn_job_t *j = (const ocr_qgemm_dyn_job_t *)arg;
    if (atomic_load_explicit(j->err, memory_order_relaxed) != Q4_OCR_OK) return;
    uint32_t mg = 0u, ng = 0u;
    q4_ocr_blockmap_mng(task_idx, j->m_groups, j->n_groups, &mg, &ng);
    const uint32_t m0 = mg * j->m_blk;
    uint32_t       m1 = m0 + j->m_blk;
    if (m1 > j->M) m1 = j->M;
    const uint32_t n0 = ng * j->n_blk;
    uint32_t       n1 = n0 + j->n_blk;
    if (n1 > j->N) n1 = j->N;

    const bool     use_smmla = (j->backend == Q4_OCR_BACKEND_ARM64_I8MM);
    const uint32_t k_blocks  = use_smmla ? (j->k_pad / 8u) : (j->k_pad / 4u);
    const size_t   panel_b   = (size_t)8u * j->k_pad;
    int8_t         b_stack[8u * 2048u];
    int8_t        *b_tmp     = (panel_b <= sizeof(b_stack)) ? b_stack : (int8_t *)malloc(panel_b);
    if (!b_tmp) {
        atomic_store_explicit(j->err, Q4_OCR_ERR_OOM, memory_order_relaxed);
        return;
    }
    float bsc_pad[8];
    float bias_pad[8];
    float c_tmp[64];

    for (uint32_t n = n0; n < n1; n += 8u) {
        const uint32_t nr = (n + 8u <= n1) ? 8u : (n1 - n);
        if (use_smmla) pack_8rows_smmla(j->B_i8 + (size_t)n * j->K, nr, j->K, k_blocks, b_tmp);
        else           pack_8rows_sdot(j->B_i8 + (size_t)n * j->K, nr, j->K, k_blocks, b_tmp);

        const float *bsc_ptr;
        if (nr == 8u) {
            bsc_ptr = j->b_scales + n;
        } else if (j->b_scales_pad) {
            bsc_ptr = j->b_scales_pad + n;
        } else {
            for (uint32_t i = 0u; i < 8u; i++) bsc_pad[i] = (i < nr) ? j->b_scales[n + i] : 0.0f;
            bsc_ptr = bsc_pad;
        }

        const float *bias_ptr = NULL;
        if (j->bias_opt) {
            if (nr == 8u) {
                bias_ptr = j->bias_opt + n;
            } else {
                for (uint32_t i = 0u; i < 8u; i++) bias_pad[i] = (i < nr) ? j->bias_opt[n + i] : 0.0f;
                bias_ptr = bias_pad;
            }
        }

        for (uint32_t m = m0; m < m1; m += 8u) {
            const uint32_t mr    = (m + 8u <= m1) ? 8u : (m1 - m);
            const int8_t  *ap    = j->A_buf + (size_t)(m / 8u) * panel_b;
            const float   *asc_p = j->a_scales + m;
            const bool direct    = (mr == 8u && nr == 8u && !j->add_to_c && j->act == Q4_OCR_ACT_NONE);
            if (direct) {
                float *dst = j->C + (size_t)m * j->ldc + n;
                if (use_smmla) q4ocr_gemm_i8_smmla_aarch64(ap, b_tmp, dst, k_blocks, j->ldc, asc_p, bsc_ptr, bias_ptr);
                else           q4ocr_gemm_i8_sdot_aarch64(ap, b_tmp, dst, k_blocks, j->ldc, asc_p, bsc_ptr, bias_ptr);
            } else {
                if (use_smmla) q4ocr_gemm_i8_smmla_aarch64(ap, b_tmp, c_tmp, k_blocks, 8u, asc_p, bsc_ptr, bias_ptr);
                else           q4ocr_gemm_i8_sdot_aarch64(ap, b_tmp, c_tmp, k_blocks, 8u, asc_p, bsc_ptr, bias_ptr);
                if (j->act != Q4_OCR_ACT_NONE) {
                    for (uint32_t idx = 0u; idx < mr * 8u; idx += 4u) {
                        vst1q_f32(c_tmp + idx, apply_act_f32x4(vld1q_f32(c_tmp + idx), j->act, 0.0f, 0.0f));
                    }
                }
                if (j->add_to_c) {
                    for (uint32_t r = 0u; r < mr; r++) {
                        float *dst = j->C + (size_t)(m + r) * j->ldc + n;
                        const float *src = c_tmp + (size_t)r * 8u;
                        if (nr == 8u) {
                            vst1q_f32(dst,      vaddq_f32(vld1q_f32(dst),      vld1q_f32(src)));
                            vst1q_f32(dst + 4u, vaddq_f32(vld1q_f32(dst + 4u), vld1q_f32(src + 4u)));
                        } else {
                            for (uint32_t c = 0u; c < nr; c++) dst[c] += src[c];
                        }
                    }
                } else {
                    for (uint32_t r = 0u; r < mr; r++) {
                        memcpy(j->C + (size_t)(m + r) * j->ldc + n, c_tmp + (size_t)r * 8u, nr * sizeof(float));
                    }
                }
            }
        }
    }
    if (b_tmp != b_stack) free(b_tmp);
}
#endif

__attribute__((noinline))
static void ocr_qgemm_fallback_worker(void *arg, uint32_t task_idx) {
    const ocr_qgemm_dyn_job_t *j = (const ocr_qgemm_dyn_job_t *)arg;
    if (atomic_load_explicit(j->err, memory_order_relaxed) != Q4_OCR_OK) return;
    uint32_t mg = 0u, ng = 0u;
    q4_ocr_blockmap_mng(task_idx, j->m_groups, j->n_groups, &mg, &ng);
    const uint32_t m0 = mg * j->m_blk;
    uint32_t       m1 = m0 + j->m_blk;
    if (m1 > j->M) m1 = j->M;
    const uint32_t n0 = ng * j->n_blk;
    uint32_t       n1 = n0 + j->n_blk;
    if (n1 > j->N) n1 = j->N;

    const uint32_t K = j->K;
    const uint32_t xcaps = j->x86_caps;
    uint32_t m = m0;
    /* 4x4 M x N register-tiled INT8 GEMM (AVX-512 VNNI / AVX2 / Base ARMv8.0-A NEON; 0-ULP!) */
    for (; m + 4u <= m1; m += 4u) {
        const int8_t *ar0 = j->A_buf + (size_t)(m + 0u) * K;
        const int8_t *ar1 = j->A_buf + (size_t)(m + 1u) * K;
        const int8_t *ar2 = j->A_buf + (size_t)(m + 2u) * K;
        const int8_t *ar3 = j->A_buf + (size_t)(m + 3u) * K;
        int32_t abias[4] = { 0, 0, 0, 0 };
#if defined(__x86_64__) && ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
                            (defined(__clang__) && __clang_major__ >= 10))
        if ((xcaps & OCR_X86_CAP_AVX512VNNI) != 0u && K >= 64u) {
            abias[0] = ocr_i8_row_bias128_vnni(ar0, K);
            abias[1] = ocr_i8_row_bias128_vnni(ar1, K);
            abias[2] = ocr_i8_row_bias128_vnni(ar2, K);
            abias[3] = ocr_i8_row_bias128_vnni(ar3, K);
        }
#endif
        const float   sa[4] = { j->a_scales[m + 0u], j->a_scales[m + 1u],
                                j->a_scales[m + 2u], j->a_scales[m + 3u] };
        float        *cr[4] = { j->C + (size_t)(m + 0u) * j->ldc,
                                j->C + (size_t)(m + 1u) * j->ldc,
                                j->C + (size_t)(m + 2u) * j->ldc,
                                j->C + (size_t)(m + 3u) * j->ldc };
        uint32_t n = n0;
        for (; n + 4u <= n1; n += 4u) {
            const int8_t *b0 = j->B_i8 + (size_t)(n + 0u) * K;
            const int8_t *b1 = j->B_i8 + (size_t)(n + 1u) * K;
            const int8_t *b2 = j->B_i8 + (size_t)(n + 2u) * K;
            const int8_t *b3 = j->B_i8 + (size_t)(n + 3u) * K;
            int32_t s[4][4];
            ocr_i8_dot_4x4(xcaps, ar0, ar1, ar2, ar3, abias, b0, b1, b2, b3, K, s);
            const float bs[4] = { j->b_scales[n + 0u], j->b_scales[n + 1u],
                                  j->b_scales[n + 2u], j->b_scales[n + 3u] };
            const float bi[4] = { j->bias_opt ? j->bias_opt[n + 0u] : 0.0f,
                                  j->bias_opt ? j->bias_opt[n + 1u] : 0.0f,
                                  j->bias_opt ? j->bias_opt[n + 2u] : 0.0f,
                                  j->bias_opt ? j->bias_opt[n + 3u] : 0.0f };
            float vbuf[16];
            for (uint32_t r = 0u; r < 4u; r++) {
                vbuf[r * 4u + 0u] = (float)s[r][0] * (sa[r] * bs[0]) + bi[0];
                vbuf[r * 4u + 1u] = (float)s[r][1] * (sa[r] * bs[1]) + bi[1];
                vbuf[r * 4u + 2u] = (float)s[r][2] * (sa[r] * bs[2]) + bi[2];
                vbuf[r * 4u + 3u] = (float)s[r][3] * (sa[r] * bs[3]) + bi[3];
            }
            if (j->act != Q4_OCR_ACT_NONE) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if ((xcaps & OCR_X86_CAP_AVX2) != 0u) {
                    ocr_apply_act_vec_avx2(vbuf, 16u, j->act, 0.0f, 0.0f);
                } else
#elif defined(__aarch64__)
                {
                    for (uint32_t idx = 0u; idx < 16u; idx += 4u) {
                        vst1q_f32(vbuf + idx, apply_act_f32x4(vld1q_f32(vbuf + idx), j->act, 0.0f, 0.0f));
                    }
                }
                if (0)
#endif
                {
                    for (uint32_t idx = 0u; idx < 16u; idx++) {
                        vbuf[idx] = apply_act_scalar(vbuf[idx], j->act, 0.0f, 0.0f);
                    }
                }
            }
            if (j->add_to_c) {
                for (uint32_t r = 0u; r < 4u; r++) {
                    cr[r][n + 0u] += vbuf[r * 4u + 0u]; cr[r][n + 1u] += vbuf[r * 4u + 1u];
                    cr[r][n + 2u] += vbuf[r * 4u + 2u]; cr[r][n + 3u] += vbuf[r * 4u + 3u];
                }
            } else {
                for (uint32_t r = 0u; r < 4u; r++) {
                    memcpy(cr[r] + n, vbuf + r * 4u, 16u);
                }
            }
        }
        for (; n < n1; n++) {
            const int8_t *bn = j->B_i8 + (size_t)n * K;
            int32_t sv[4];
            ocr_i8_dot_1x4(xcaps, bn, ar0, ar1, ar2, ar3, K, sv);
            const float bsc = j->b_scales[n];
            const float bi  = j->bias_opt ? j->bias_opt[n] : 0.0f;
            for (uint32_t r = 0u; r < 4u; r++) {
                float v = (float)sv[r] * (sa[r] * bsc) + bi;
                if (j->act != Q4_OCR_ACT_NONE) v = apply_act_scalar(v, j->act, 0.0f, 0.0f);
                if (j->add_to_c) cr[r][n] += v; else cr[r][n] = v;
            }
        }
    }
    for (; m < m1; m++) {
        const int8_t *ar = j->A_buf + (size_t)m * K;
        const float   sa = j->a_scales[m];
        float        *cr = j->C + (size_t)m * j->ldc;
        uint32_t n = n0;
        for (; n + 4u <= n1; n += 4u) {
            int32_t sv[4];
            ocr_i8_dot_1x4(xcaps, ar,
                           j->B_i8 + (size_t)(n + 0u) * K,
                           j->B_i8 + (size_t)(n + 1u) * K,
                           j->B_i8 + (size_t)(n + 2u) * K,
                           j->B_i8 + (size_t)(n + 3u) * K, K, sv);
            float v0 = (float)sv[0] * (sa * j->b_scales[n + 0u]) + (j->bias_opt ? j->bias_opt[n + 0u] : 0.0f);
            float v1 = (float)sv[1] * (sa * j->b_scales[n + 1u]) + (j->bias_opt ? j->bias_opt[n + 1u] : 0.0f);
            float v2 = (float)sv[2] * (sa * j->b_scales[n + 2u]) + (j->bias_opt ? j->bias_opt[n + 2u] : 0.0f);
            float v3 = (float)sv[3] * (sa * j->b_scales[n + 3u]) + (j->bias_opt ? j->bias_opt[n + 3u] : 0.0f);
            if (j->act != Q4_OCR_ACT_NONE) {
                v0 = apply_act_scalar(v0, j->act, 0.0f, 0.0f);
                v1 = apply_act_scalar(v1, j->act, 0.0f, 0.0f);
                v2 = apply_act_scalar(v2, j->act, 0.0f, 0.0f);
                v3 = apply_act_scalar(v3, j->act, 0.0f, 0.0f);
            }
            if (j->add_to_c) {
                cr[n + 0u] += v0; cr[n + 1u] += v1; cr[n + 2u] += v2; cr[n + 3u] += v3;
            } else {
                cr[n + 0u]  = v0; cr[n + 1u]  = v1; cr[n + 2u]  = v2; cr[n + 3u]  = v3;
            }
        }
        for (; n < n1; n++) {
            const int32_t s = ocr_i8_dot_1x1(xcaps, ar, j->B_i8 + (size_t)n * K, K);
            float v = (float)s * (sa * j->b_scales[n]) + (j->bias_opt ? j->bias_opt[n] : 0.0f);
            if (j->act != Q4_OCR_ACT_NONE) v = apply_act_scalar(v, j->act, 0.0f, 0.0f);
            if (j->add_to_c) cr[n] += v; else cr[n] = v;
        }
    }
}

int q4_ocr_gemm_i8_f32_ex(q4_ocr_tpool_t *pool,
                          q4_ocr_backend_t backend,
                          const float *A_f32,
                          const int8_t *B_i8,
                          const int8_t *B_packed_opt,
                          const float *b_scales,
                          const float *b_scales_pad_opt,
                          const float *bias_opt,
                          float *C_f32,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K,
                          size_t ldc,
                          q4_ocr_act_t act,
                          bool add_to_c,
                          int8_t *a_scratch_opt,
                          size_t a_scratch_bytes,
                          float *asc_scratch_opt,
                          uint32_t asc_scratch_cap) {
    if (!A_f32 || (!B_i8 && !B_packed_opt) || !b_scales || !C_f32 || M == 0u || N == 0u || K == 0u) {
        return Q4_OCR_ERR_ARG;
    }
    if (ldc < (size_t)N) ldc = (size_t)N;
    const q4_ocr_backend_t req_backend = backend;
    backend = ocr_clamp_backend(backend);
    if (backend != req_backend) {
        /* Caller-supplied packed layout may target an unsupported ISA; re-pack/read raw B_i8 */
        B_packed_opt = NULL;
    }
    if (!B_i8 && (backend == Q4_OCR_BACKEND_SCALAR || !B_packed_opt)) {
        return Q4_OCR_ERR_ARG;
    }
    if (M > UINT32_MAX - 7u) return Q4_OCR_ERR_OOM;
    const uint32_t m_tiles = ((M - 1u) / 8u) + 1u;
    const uint32_t m_pad8  = m_tiles * 8u;
    if (m_pad8 < M) return Q4_OCR_ERR_OOM;
    uint32_t k_pad = K;
    if (backend == Q4_OCR_BACKEND_ARM64_I8MM) {
        if (K > UINT32_MAX - 7u) return Q4_OCR_ERR_OOM;
        k_pad = (K + 7u) & ~7u;
        if (k_pad < K) return Q4_OCR_ERR_OOM;
    } else if (backend == Q4_OCR_BACKEND_ARM64_SDOT) {
        if (K > UINT32_MAX - 3u) return Q4_OCR_ERR_OOM;
        k_pad = (K + 3u) & ~3u;
        if (k_pad < K) return Q4_OCR_ERR_OOM;
    }

    size_t a_sc_bytes = 0u, a_bytes = 0u;
    if (!ocr_math_mul_sz((size_t)m_pad8, sizeof(float), &a_sc_bytes) || a_sc_bytes == 0u) return Q4_OCR_ERR_OOM;
    if (backend == Q4_OCR_BACKEND_SCALAR) {
        if (!ocr_math_mul_sz((size_t)M, (size_t)K, &a_bytes) || a_bytes == 0u) return Q4_OCR_ERR_OOM;
    } else {
        if (!ocr_math_mul_sz((size_t)m_pad8, (size_t)k_pad, &a_bytes) || a_bytes == 0u) return Q4_OCR_ERR_OOM;
    }
    int8_t *A_buf = (a_scratch_opt && a_scratch_bytes >= a_bytes) ? a_scratch_opt : (int8_t *)malloc(a_bytes);
    float  *a_sc  = (asc_scratch_opt && asc_scratch_cap >= m_pad8) ? asc_scratch_opt : (float *)malloc(a_sc_bytes);
    if (!A_buf || !a_sc) {
        if (A_buf != a_scratch_opt) free(A_buf);
        if (a_sc  != asc_scratch_opt) free(a_sc);
        return Q4_OCR_ERR_OOM;
    }

    _Atomic int worker_err;
    atomic_init(&worker_err, Q4_OCR_OK);

    ocr_quant_a_dyn_job_t qj = { backend, A_f32, A_buf, a_sc, M, K, k_pad, &worker_err };
    if (m_tiles >= 4u) {
        q4_ocr_tpool_run_dyn(pool, m_tiles, ocr_quant_a_dyn_worker, &qj);
    } else {
        for (uint32_t mt = 0u; mt < m_tiles; mt++) ocr_quant_a_dyn_worker(&qj, mt);
    }
    int rc = atomic_load_explicit(&worker_err, memory_order_acquire);
    if (rc != Q4_OCR_OK) {
        if (A_buf != a_scratch_opt) free(A_buf);
        if (a_sc  != asc_scratch_opt) free(a_sc);
        return rc;
    }

    /* Choose 2D tile granularity (64/32 for default 8x8 SMMLA; 48/24 when opt-in 8x12 enabled) */
    uint32_t n_blk;
    if (backend == Q4_OCR_BACKEND_ARM64_I8MM && B_packed_opt && ocr_smmla_8x12_opt_in()) {
        n_blk = (N >= 192u) ? 48u : 24u;
    } else {
        n_blk = (N >= 192u) ? 64u : 32u;
    }
    const uint32_t m_blk    = (M >= 128u) ? 32u : 16u;
    const uint32_t n_groups = (N + n_blk - 1u) / n_blk;
    const uint32_t m_groups = (M + m_blk - 1u) / m_blk;

    uint32_t xcaps = 0u;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    xcaps = ocr_get_x86_caps();
#endif
    ocr_qgemm_dyn_job_t gj = {
        backend, A_buf, a_sc, B_i8, B_packed_opt, b_scales, b_scales_pad_opt,
        bias_opt, C_f32, M, N, K, k_pad, ldc, act, add_to_c, n_blk, m_blk,
        m_groups, n_groups, xcaps, &worker_err
    };
#if defined(__aarch64__)
    const q4_ocr_dyn_fn gemm_fn =
        (backend == Q4_OCR_BACKEND_ARM64_I8MM || backend == Q4_OCR_BACKEND_ARM64_SDOT)
        ? (B_packed_opt ? ocr_qgemm_asm_packed_worker : ocr_qgemm_asm_unpacked_worker)
        : ocr_qgemm_fallback_worker;
#else
    const q4_ocr_dyn_fn gemm_fn = ocr_qgemm_fallback_worker;
#endif
    q4_ocr_tpool_run_dyn(pool, m_groups * n_groups, gemm_fn, &gj);
    rc = atomic_load_explicit(&worker_err, memory_order_acquire);

    if (A_buf != a_scratch_opt) free(A_buf);
    if (a_sc  != asc_scratch_opt) free(a_sc);
    return rc;
}

int q4_ocr_gemm_i8_f32(q4_ocr_tpool_t *pool,
                       q4_ocr_backend_t backend,
                       const float *A_f32,
                       const int8_t *B_i8,
                       const float *b_scales,
                       const float *bias_opt,
                       float *C_f32,
                       uint32_t M,
                       uint32_t N,
                       uint32_t K,
                       size_t ldc) {
    return q4_ocr_gemm_i8_f32_ex(pool, backend, A_f32, B_i8, NULL, b_scales, NULL, bias_opt,
                                 C_f32, M, N, K, ldc, Q4_OCR_ACT_NONE, false,
                                 NULL, 0u, NULL, 0u);
}

/* =========================================================================
 * 5. Vectorized NEON / C11 FP32 GEMM (4x4 Tiled)
 * ========================================================================= */

typedef struct ocr_fgemm_job {
    const float *A, *B, *bias;
    float       *C;
    uint32_t     M, N, K;
    size_t       ldc;
    bool         split_m;
} ocr_fgemm_job_t;

static void ocr_fgemm_worker(void *arg, uint32_t tid, uint32_t nt) {
    const ocr_fgemm_job_t *j = (const ocr_fgemm_job_t *)arg;
    const uint32_t K = j->K;
    const size_t ldc = j->ldc;
    uint32_t m0 = 0u, m1 = j->M, n0 = 0u, n1 = j->N;

    if (j->split_m) {
        m0 = (uint32_t)(((uint64_t)j->M * tid) / nt);
        m1 = (uint32_t)(((uint64_t)j->M * (tid + 1u)) / nt);
        if (m0 >= m1) return;
    } else {
        n0 = (uint32_t)(((uint64_t)j->N * tid) / nt);
        n1 = (uint32_t)(((uint64_t)j->N * (tid + 1u)) / nt);
        if (n0 >= n1) return;
    }

    uint32_t n = n0;
    for (; n + 4u <= n1; n += 4u) {
        const float *w0 = j->B + (size_t)(n + 0u) * K;
        const float *w1 = j->B + (size_t)(n + 1u) * K;
        const float *w2 = j->B + (size_t)(n + 2u) * K;
        const float *w3 = j->B + (size_t)(n + 3u) * K;
        const float  b0 = j->bias ? j->bias[n + 0u] : 0.0f;
        const float  b1 = j->bias ? j->bias[n + 1u] : 0.0f;
        const float  b2 = j->bias ? j->bias[n + 2u] : 0.0f;
        const float  b3 = j->bias ? j->bias[n + 3u] : 0.0f;

        uint32_t m = m0;
        for (; m + 4u <= m1; m += 4u) {
            const float *x0 = j->A + (size_t)(m + 0u) * K;
            const float *x1 = j->A + (size_t)(m + 1u) * K;
            const float *x2 = j->A + (size_t)(m + 2u) * K;
            const float *x3 = j->A + (size_t)(m + 3u) * K;
            float c00 = b0, c01 = b1, c02 = b2, c03 = b3;
            float c10 = b0, c11 = b1, c12 = b2, c13 = b3;
            float c20 = b0, c21 = b1, c22 = b2, c23 = b3;
            float c30 = b0, c31 = b1, c32 = b2, c33 = b3;
            uint32_t k = 0u;
#if defined(__aarch64__)
            float32x4_t v00 = vdupq_n_f32(0.0f), v01 = vdupq_n_f32(0.0f), v02 = vdupq_n_f32(0.0f), v03 = vdupq_n_f32(0.0f);
            float32x4_t v10 = vdupq_n_f32(0.0f), v11 = vdupq_n_f32(0.0f), v12 = vdupq_n_f32(0.0f), v13 = vdupq_n_f32(0.0f);
            float32x4_t v20 = vdupq_n_f32(0.0f), v21 = vdupq_n_f32(0.0f), v22 = vdupq_n_f32(0.0f), v23 = vdupq_n_f32(0.0f);
            float32x4_t v30 = vdupq_n_f32(0.0f), v31 = vdupq_n_f32(0.0f), v32 = vdupq_n_f32(0.0f), v33 = vdupq_n_f32(0.0f);
            for (; k + 4u <= K; k += 4u) {
                float32x4_t ax0 = vld1q_f32(x0 + k), ax1 = vld1q_f32(x1 + k);
                float32x4_t ax2 = vld1q_f32(x2 + k), ax3 = vld1q_f32(x3 + k);
                float32x4_t bw0 = vld1q_f32(w0 + k), bw1 = vld1q_f32(w1 + k);
                float32x4_t bw2 = vld1q_f32(w2 + k), bw3 = vld1q_f32(w3 + k);
                v00 = vfmaq_f32(v00, ax0, bw0); v01 = vfmaq_f32(v01, ax0, bw1);
                v02 = vfmaq_f32(v02, ax0, bw2); v03 = vfmaq_f32(v03, ax0, bw3);
                v10 = vfmaq_f32(v10, ax1, bw0); v11 = vfmaq_f32(v11, ax1, bw1);
                v12 = vfmaq_f32(v12, ax1, bw2); v13 = vfmaq_f32(v13, ax1, bw3);
                v20 = vfmaq_f32(v20, ax2, bw0); v21 = vfmaq_f32(v21, ax2, bw1);
                v22 = vfmaq_f32(v22, ax2, bw2); v23 = vfmaq_f32(v23, ax2, bw3);
                v30 = vfmaq_f32(v30, ax3, bw0); v31 = vfmaq_f32(v31, ax3, bw1);
                v32 = vfmaq_f32(v32, ax3, bw2); v33 = vfmaq_f32(v33, ax3, bw3);
            }
            c00 += vaddvq_f32(v00); c01 += vaddvq_f32(v01); c02 += vaddvq_f32(v02); c03 += vaddvq_f32(v03);
            c10 += vaddvq_f32(v10); c11 += vaddvq_f32(v11); c12 += vaddvq_f32(v12); c13 += vaddvq_f32(v13);
            c20 += vaddvq_f32(v20); c21 += vaddvq_f32(v21); c22 += vaddvq_f32(v22); c23 += vaddvq_f32(v23);
            c30 += vaddvq_f32(v30); c31 += vaddvq_f32(v31); c32 += vaddvq_f32(v32); c33 += vaddvq_f32(v33);
#endif
            for (; k < K; k++) {
                const float a0 = x0[k], a1 = x1[k], a2 = x2[k], a3 = x3[k];
                const float r0 = w0[k], r1 = w1[k], r2 = w2[k], r3 = w3[k];
                c00 += a0 * r0; c01 += a0 * r1; c02 += a0 * r2; c03 += a0 * r3;
                c10 += a1 * r0; c11 += a1 * r1; c12 += a1 * r2; c13 += a1 * r3;
                c20 += a2 * r0; c21 += a2 * r1; c22 += a2 * r2; c23 += a2 * r3;
                c30 += a3 * r0; c31 += a3 * r1; c32 += a3 * r2; c33 += a3 * r3;
            }
            float *y0 = j->C + (size_t)(m + 0u) * ldc + n;
            float *y1 = j->C + (size_t)(m + 1u) * ldc + n;
            float *y2 = j->C + (size_t)(m + 2u) * ldc + n;
            float *y3 = j->C + (size_t)(m + 3u) * ldc + n;
            y0[0] = c00; y0[1] = c01; y0[2] = c02; y0[3] = c03;
            y1[0] = c10; y1[1] = c11; y1[2] = c12; y1[3] = c13;
            y2[0] = c20; y2[1] = c21; y2[2] = c22; y2[3] = c23;
            y3[0] = c30; y3[1] = c31; y3[2] = c32; y3[3] = c33;
        }
        for (; m < m1; m++) {
            const float *xm = j->A + (size_t)m * K;
            float c0 = b0, c1 = b1, c2 = b2, c3 = b3;
            for (uint32_t k = 0u; k < K; k++) {
                const float a = xm[k];
                c0 += a * w0[k]; c1 += a * w1[k]; c2 += a * w2[k]; c3 += a * w3[k];
            }
            float *ym = j->C + (size_t)m * ldc + n;
            ym[0] = c0; ym[1] = c1; ym[2] = c2; ym[3] = c3;
        }
    }
    for (; n < n1; n++) {
        const float *wn = j->B + (size_t)n * K;
        const float  bn = j->bias ? j->bias[n] : 0.0f;
        for (uint32_t m = m0; m < m1; m++) {
            const float *xm = j->A + (size_t)m * K;
            float acc = bn;
            for (uint32_t k = 0u; k < K; k++) acc += xm[k] * wn[k];
            j->C[(size_t)m * ldc + n] = acc;
        }
    }
}

void q4_ocr_gemm_f32(q4_ocr_tpool_t *pool,
                     const float *A,
                     const float *B,
                     const float *bias_opt,
                     float *C,
                     uint32_t M,
                     uint32_t N,
                     uint32_t K,
                     size_t ldc) {
    if (!A || !B || !C || M == 0u || N == 0u || K == 0u) return;
    if (ldc < (size_t)N) ldc = (size_t)N;
    const uint32_t nt = q4_ocr_tpool_size(pool);
    const bool split_m = (N < nt * 4u && M > N);
    ocr_fgemm_job_t fj = { A, B, bias_opt, C, M, N, K, ldc, split_m };
    q4_ocr_tpool_run(pool, split_m ? M : N, ocr_fgemm_worker, &fj);
}

/* =========================================================================
 * 6. High-Speed Fused Multi-Threaded Conv2d & ConvTranspose2d
 * ========================================================================= */

/* --- Path 1: Vectorized NEON Depthwise Conv2d (3x3 & 5x5 fast paths + fused act) --- */

typedef struct ocr_dw_conv2d_job {
    const float  *in_nchw;
    const void   *w_data;
    bool          w_is_q8;
    const float  *w_scales;
    const float  *bias;
    const float  *res_add;
    float        *out_nchw;
    uint32_t      C, H_in, W_in, H_out, W_out;
    uint32_t      kH, kW, sh, sw, ph, pw;
    q4_ocr_act_t  act;
    float         act_p0, act_p1;
    uint32_t      y_blk;
    uint32_t      y_groups;
} ocr_dw_conv2d_job_t;

static void ocr_dw_conv2d_dyn_worker(void *arg, uint32_t task_idx) {
    const ocr_dw_conv2d_job_t *j = (const ocr_dw_conv2d_job_t *)arg;
    const uint32_t c  = task_idx / j->y_groups;
    const uint32_t yg = task_idx % j->y_groups;
    const uint32_t y0 = yg * j->y_blk;
    uint32_t       y1 = y0 + j->y_blk;
    if (y1 > j->H_out) y1 = j->H_out;

    const size_t   sp_in  = (size_t)j->H_in * j->W_in;
    const size_t   sp_out = (size_t)j->H_out * j->W_out;
    if (j->kH == 0u || j->kW == 0u) return;
    const uint64_t ksz64  = (uint64_t)j->kH * (uint64_t)j->kW;
    if (ksz64 == 0ULL || ksz64 > (uint64_t)UINT32_MAX) return;
    const uint32_t ksz    = (uint32_t)ksz64;
    const float   *xin    = j->in_nchw + (size_t)c * sp_in;
    float         *yo     = j->out_nchw + (size_t)c * sp_out;
    const float   *res    = j->res_add ? (j->res_add + (size_t)c * sp_out) : NULL;
    const float    bc     = j->bias ? j->bias[c] : 0.0f;

    float wf[49] = { 0.0f };
    if (ksz <= 49u) {
        if (j->w_is_q8) {
            const int8_t *wq = (const int8_t *)j->w_data + (size_t)c * ksz;
            const float   sc = j->w_scales[c];
            for (uint32_t i = 0u; i < ksz; i++) wf[i] = (float)wq[i] * sc;
        } else {
            memcpy(wf, (const float *)j->w_data + (size_t)c * ksz, (size_t)ksz * sizeof(float));
        }
    }

    const bool fast_3x3_s1 = (j->kH == 3u && j->kW == 3u && j->sw == 1u && j->pw == 1u && j->W_in >= 6u);
    const bool fast_3x3_s2 = (j->kH == 3u && j->kW == 3u && j->sw == 2u && j->pw == 1u && j->W_out >= 6u);
    const bool fast_5x5_s1 = (j->kH == 5u && j->kW == 5u && j->sw == 1u && j->pw == 2u && j->W_in >= 10u);
    const bool fast_5x5_s2 = (j->kH == 5u && j->kW == 5u && j->sw == 2u && j->pw == 2u && j->W_out >= 6u);

    for (uint32_t oy = y0; oy < y1; oy++) {
        const int32_t iy0 = (int32_t)(oy * j->sh) - (int32_t)j->ph;
        float       *yorow = yo + (size_t)oy * j->W_out;
        const float *rrow  = res ? (res + (size_t)oy * j->W_out) : NULL;

#if defined(__aarch64__)
        if (fast_3x3_s1 && iy0 >= 0 && (uint32_t)(iy0 + 2) < j->H_in) {
            const float *r0 = xin + (size_t)(iy0 + 0) * j->W_in;
            const float *r1 = xin + (size_t)(iy0 + 1) * j->W_in;
            const float *r2 = xin + (size_t)(iy0 + 2) * j->W_in;
            const float32x4_t vb = vdupq_n_f32(bc);
            const float32x4_t w0 = vdupq_n_f32(wf[0]), w1 = vdupq_n_f32(wf[1]), w2 = vdupq_n_f32(wf[2]);
            const float32x4_t w3 = vdupq_n_f32(wf[3]), w4 = vdupq_n_f32(wf[4]), w5 = vdupq_n_f32(wf[5]);
            const float32x4_t w6 = vdupq_n_f32(wf[6]), w7 = vdupq_n_f32(wf[7]), w8 = vdupq_n_f32(wf[8]);
            /* Left border ox = 0 */
            {
                float a = bc + r0[0]*wf[1] + r0[1]*wf[2] + r1[0]*wf[4] + r1[1]*wf[5] + r2[0]*wf[7] + r2[1]*wf[8];
                if (rrow) a += rrow[0];
                yorow[0] = apply_act_scalar(a, j->act, j->act_p0, j->act_p1);
            }
            uint32_t ox = 1u;
            const uint32_t ox_end = j->W_out - 1u;
            for (; ox + 4u <= ox_end; ox += 4u) {
                float32x4_t acc = vb;
                acc = vfmaq_f32(acc, vld1q_f32(r0 + ox - 1u), w0);
                acc = vfmaq_f32(acc, vld1q_f32(r0 + ox),      w1);
                acc = vfmaq_f32(acc, vld1q_f32(r0 + ox + 1u), w2);
                acc = vfmaq_f32(acc, vld1q_f32(r1 + ox - 1u), w3);
                acc = vfmaq_f32(acc, vld1q_f32(r1 + ox),      w4);
                acc = vfmaq_f32(acc, vld1q_f32(r1 + ox + 1u), w5);
                acc = vfmaq_f32(acc, vld1q_f32(r2 + ox - 1u), w6);
                acc = vfmaq_f32(acc, vld1q_f32(r2 + ox),      w7);
                acc = vfmaq_f32(acc, vld1q_f32(r2 + ox + 1u), w8);
                if (rrow) acc = vaddq_f32(acc, vld1q_f32(rrow + ox));
                if (j->act != Q4_OCR_ACT_NONE) acc = apply_act_f32x4(acc, j->act, j->act_p0, j->act_p1);
                vst1q_f32(yorow + ox, acc);
            }
            for (; ox < ox_end; ox++) {
                float a = bc + r0[ox-1u]*wf[0] + r0[ox]*wf[1] + r0[ox+1u]*wf[2]
                             + r1[ox-1u]*wf[3] + r1[ox]*wf[4] + r1[ox+1u]*wf[5]
                             + r2[ox-1u]*wf[6] + r2[ox]*wf[7] + r2[ox+1u]*wf[8];
                if (rrow) a += rrow[ox];
                yorow[ox] = apply_act_scalar(a, j->act, j->act_p0, j->act_p1);
            }
            /* Right border ox = W_out - 1 */
            if (ox_end > 0u) {
                const uint32_t rx = ox_end;
                float a = bc + r0[rx-1u]*wf[0] + r0[rx]*wf[1] + r1[rx-1u]*wf[3] + r1[rx]*wf[4] + r2[rx-1u]*wf[6] + r2[rx]*wf[7];
                if (rx + 1u < j->W_in) a += r0[rx+1u]*wf[2] + r1[rx+1u]*wf[5] + r2[rx+1u]*wf[8];
                if (rrow) a += rrow[rx];
                yorow[rx] = apply_act_scalar(a, j->act, j->act_p0, j->act_p1);
            }
            continue;
        }
        if (fast_3x3_s2 && iy0 >= 0 && (uint32_t)(iy0 + 2) < j->H_in) {
            const float *r0 = xin + (size_t)(iy0 + 0) * j->W_in;
            const float *r1 = xin + (size_t)(iy0 + 1) * j->W_in;
            const float *r2 = xin + (size_t)(iy0 + 2) * j->W_in;
            const float32x4_t vb = vdupq_n_f32(bc);
            const float32x4_t w0 = vdupq_n_f32(wf[0]), w1 = vdupq_n_f32(wf[1]), w2 = vdupq_n_f32(wf[2]);
            const float32x4_t w3 = vdupq_n_f32(wf[3]), w4 = vdupq_n_f32(wf[4]), w5 = vdupq_n_f32(wf[5]);
            const float32x4_t w6 = vdupq_n_f32(wf[6]), w7 = vdupq_n_f32(wf[7]), w8 = vdupq_n_f32(wf[8]);
            {
                float a = bc + r0[0]*wf[1] + r0[1]*wf[2] + r1[0]*wf[4] + r1[1]*wf[5] + r2[0]*wf[7] + r2[1]*wf[8];
                if (rrow) a += rrow[0];
                yorow[0] = apply_act_scalar(a, j->act, j->act_p0, j->act_p1);
            }
            uint32_t ox = 1u;
            for (; ox + 4u <= j->W_out && (ox + 3u) * 2u + 2u < j->W_in; ox += 4u) {
                const uint32_t ix = ox * 2u;
                float32x4x2_t a0 = vld2q_f32(r0 + ix - 1u); /* val[0]=ix-1,+1,+3,+5; val[1]=ix,+2,+4,+6 */
                float32x4x2_t b0 = vld2q_f32(r0 + ix + 1u); /* val[0]=ix+1,+3,+5,+7 */
                float32x4x2_t a1 = vld2q_f32(r1 + ix - 1u);
                float32x4x2_t b1 = vld2q_f32(r1 + ix + 1u);
                float32x4x2_t a2 = vld2q_f32(r2 + ix - 1u);
                float32x4x2_t b2 = vld2q_f32(r2 + ix + 1u);
                float32x4_t acc = vb;
                acc = vfmaq_f32(acc, a0.val[0], w0); acc = vfmaq_f32(acc, a0.val[1], w1); acc = vfmaq_f32(acc, b0.val[0], w2);
                acc = vfmaq_f32(acc, a1.val[0], w3); acc = vfmaq_f32(acc, a1.val[1], w4); acc = vfmaq_f32(acc, b1.val[0], w5);
                acc = vfmaq_f32(acc, a2.val[0], w6); acc = vfmaq_f32(acc, a2.val[1], w7); acc = vfmaq_f32(acc, b2.val[0], w8);
                if (rrow) acc = vaddq_f32(acc, vld1q_f32(rrow + ox));
                if (j->act != Q4_OCR_ACT_NONE) acc = apply_act_f32x4(acc, j->act, j->act_p0, j->act_p1);
                vst1q_f32(yorow + ox, acc);
            }
            for (; ox < j->W_out; ox++) {
                const int32_t ix0 = (int32_t)(ox * 2u) - 1;
                float a = bc;
                for (int ky = 0; ky < 3; ky++) {
                    const float *xr = xin + (size_t)(iy0 + ky) * j->W_in;
                    for (int kx = 0; kx < 3; kx++) {
                        const int32_t ix = ix0 + kx;
                        if (ix >= 0 && (uint32_t)ix < j->W_in) a += xr[ix] * wf[ky * 3 + kx];
                    }
                }
                if (rrow) a += rrow[ox];
                yorow[ox] = apply_act_scalar(a, j->act, j->act_p0, j->act_p1);
            }
            continue;
        }
        if (fast_5x5_s1 && iy0 >= 0 && (uint32_t)(iy0 + 4) < j->H_in) {
            const float *rows[5];
            for (int k = 0; k < 5; k++) rows[k] = xin + (size_t)(iy0 + k) * j->W_in;
            for (uint32_t ox = 0u; ox < 2u; ox++) {
                const int32_t ix0 = (int32_t)ox - 2;
                float a = bc;
                for (int ky = 0; ky < 5; ky++)
                    for (int kx = 0; kx < 5; kx++) {
                        const int32_t ix = ix0 + kx;
                        if (ix >= 0 && (uint32_t)ix < j->W_in) a += rows[ky][ix] * wf[ky * 5 + kx];
                    }
                if (rrow) a += rrow[ox];
                yorow[ox] = apply_act_scalar(a, j->act, j->act_p0, j->act_p1);
            }
            uint32_t ox = 2u;
            const uint32_t ox_end = j->W_out - 2u;
            const float32x4_t vb = vdupq_n_f32(bc);
            for (; ox + 4u <= ox_end; ox += 4u) {
                float32x4_t acc = vb;
                for (int ky = 0; ky < 5; ky++) {
                    const float *rr = rows[ky] + ox - 2u;
                    const float *wk = wf + ky * 5;
                    acc = vfmaq_f32(acc, vld1q_f32(rr + 0u), vdupq_n_f32(wk[0]));
                    acc = vfmaq_f32(acc, vld1q_f32(rr + 1u), vdupq_n_f32(wk[1]));
                    acc = vfmaq_f32(acc, vld1q_f32(rr + 2u), vdupq_n_f32(wk[2]));
                    acc = vfmaq_f32(acc, vld1q_f32(rr + 3u), vdupq_n_f32(wk[3]));
                    acc = vfmaq_f32(acc, vld1q_f32(rr + 4u), vdupq_n_f32(wk[4]));
                }
                if (rrow) acc = vaddq_f32(acc, vld1q_f32(rrow + ox));
                if (j->act != Q4_OCR_ACT_NONE) acc = apply_act_f32x4(acc, j->act, j->act_p0, j->act_p1);
                vst1q_f32(yorow + ox, acc);
            }
            for (; ox < j->W_out; ox++) {
                const int32_t ix0 = (int32_t)ox - 2;
                float a = bc;
                for (int ky = 0; ky < 5; ky++)
                    for (int kx = 0; kx < 5; kx++) {
                        const int32_t ix = ix0 + kx;
                        if (ix >= 0 && (uint32_t)ix < j->W_in) a += rows[ky][ix] * wf[ky * 5 + kx];
                    }
                if (rrow) a += rrow[ox];
                yorow[ox] = apply_act_scalar(a, j->act, j->act_p0, j->act_p1);
            }
            continue;
        }
        if (fast_5x5_s2 && iy0 >= 0 && (uint32_t)(iy0 + 4) < j->H_in) {
            const float *rows[5];
            for (int k = 0; k < 5; k++) rows[k] = xin + (size_t)(iy0 + k) * j->W_in;
            {
                float a = bc;
                for (int ky = 0; ky < 5; ky++)
                    for (int kx = 0; kx < 5; kx++) {
                        const int32_t ix = kx - 2;
                        if (ix >= 0 && (uint32_t)ix < j->W_in) a += rows[ky][ix] * wf[ky * 5 + kx];
                    }
                if (rrow) a += rrow[0];
                yorow[0] = apply_act_scalar(a, j->act, j->act_p0, j->act_p1);
            }
            uint32_t ox = 1u;
            const float32x4_t vb = vdupq_n_f32(bc);
            for (; ox + 4u <= j->W_out && (ox + 3u) * 2u + 3u < j->W_in; ox += 4u) {
                const uint32_t ix = ox * 2u;
                float32x4_t acc = vb;
                for (int ky = 0; ky < 5; ky++) {
                    const float *rr = rows[ky];
                    const float *wk = wf + ky * 5;
                    float32x4x2_t p0 = vld2q_f32(rr + ix - 2u); /* [0]=ix-2,+0,+2,+4; [1]=ix-1,+1,+3,+5 */
                    float32x4x2_t p1 = vld2q_f32(rr + ix);      /* [0]=ix,+2,+4,+6;   [1]=ix+1,+3,+5,+7 */
                    float32x4x2_t p2 = vld2q_f32(rr + ix + 2u); /* [0]=ix+2,+4,+6,+8 */
                    acc = vfmaq_f32(acc, p0.val[0], vdupq_n_f32(wk[0]));
                    acc = vfmaq_f32(acc, p0.val[1], vdupq_n_f32(wk[1]));
                    acc = vfmaq_f32(acc, p1.val[0], vdupq_n_f32(wk[2]));
                    acc = vfmaq_f32(acc, p1.val[1], vdupq_n_f32(wk[3]));
                    acc = vfmaq_f32(acc, p2.val[0], vdupq_n_f32(wk[4]));
                }
                if (rrow) acc = vaddq_f32(acc, vld1q_f32(rrow + ox));
                if (j->act != Q4_OCR_ACT_NONE) acc = apply_act_f32x4(acc, j->act, j->act_p0, j->act_p1);
                vst1q_f32(yorow + ox, acc);
            }
            for (; ox < j->W_out; ox++) {
                const int32_t ix0 = (int32_t)(ox * 2u) - 2;
                float a = bc;
                for (int ky = 0; ky < 5; ky++)
                    for (int kx = 0; kx < 5; kx++) {
                        const int32_t ix = ix0 + kx;
                        if (ix >= 0 && (uint32_t)ix < j->W_in) a += rows[ky][ix] * wf[ky * 5 + kx];
                    }
                if (rrow) a += rrow[ox];
                yorow[ox] = apply_act_scalar(a, j->act, j->act_p0, j->act_p1);
            }
            continue;
        }
#else
        (void)fast_3x3_s1; (void)fast_3x3_s2; (void)fast_5x5_s1; (void)fast_5x5_s2;
#endif

        /* Exact general boundary / arbitrary kernel path */
        for (uint32_t ox = 0u; ox < j->W_out; ox++) {
            const int32_t ix0 = (int32_t)(ox * j->sw) - (int32_t)j->pw;
            float acc = bc;
            for (uint32_t ky = 0u; ky < j->kH; ky++) {
                const int32_t iy = iy0 + (int32_t)ky;
                if (iy < 0 || (uint32_t)iy >= j->H_in) continue;
                const float *xrow = xin + (size_t)iy * j->W_in;
                for (uint32_t kx = 0u; kx < j->kW; kx++) {
                    const int32_t ix = ix0 + (int32_t)kx;
                    if (ix < 0 || (uint32_t)ix >= j->W_in) continue;
                    const uint32_t ki = ky * j->kW + kx;
                    float wv;
                    if (ksz <= 49u && ki < 49u) wv = wf[ki];
                    else if (j->w_is_q8) wv = (float)((const int8_t *)j->w_data)[(size_t)c * ksz + ki] * j->w_scales[c];
                    else wv = ((const float *)j->w_data)[(size_t)c * ksz + ki];
                    acc += xrow[ix] * wv;
                }
            }
            if (rrow) acc += rrow[ox];
            yorow[ox] = apply_act_scalar(acc, j->act, j->act_p0, j->act_p1);
        }
    }
}

/* --- Path 2: Fused L1D-Resident Q8 Standard Conv2d (1x1 & 3x3, ZERO global im2col!) --- */

typedef struct ocr_q8_conv2d_job {
    q4_ocr_backend_t backend;
    const float     *in_nchw;
    const int8_t    *w_i8;
    const int8_t    *w_packed;
    const float     *w_scales;
    const float     *w_scales_pad;
    const float     *bias_opt;
    const float     *res_add_opt;
    float           *out_nchw;
    uint32_t         C_in, H_in, W_in, C_out, H_out, W_out, sp_out;
    uint32_t         kH, kW, sh, sw, ph, pw;
    uint32_t         K, k_pad;
    q4_ocr_act_t     act;
    float            act_p0, act_p1;
    uint32_t         p_chunk;
    uint32_t         x86_caps;
    _Atomic int     *err;
} ocr_q8_conv2d_job_t;

static inline void im2col_one_pixel(const ocr_q8_conv2d_job_t *j, uint32_t p, float *dst) {
    const size_t sp_in = (size_t)j->H_in * j->W_in;
    if (j->kH == 1u && j->kW == 1u && j->sh == 1u && j->sw == 1u && j->ph == 0u && j->pw == 0u) {
        for (uint32_t c = 0u; c < j->C_in; c++) dst[c] = j->in_nchw[(size_t)c * sp_in + p];
        return;
    }
    const uint32_t oy  = p / j->W_out;
    const uint32_t ox  = p % j->W_out;
    const int32_t  iy0 = (int32_t)(oy * j->sh) - (int32_t)j->ph;
    const int32_t  ix0 = (int32_t)(ox * j->sw) - (int32_t)j->pw;
    const bool interior = (iy0 >= 0 && (uint32_t)(iy0 + (int32_t)j->kH) <= j->H_in &&
                           ix0 >= 0 && (uint32_t)(ix0 + (int32_t)j->kW) <= j->W_in);
    if (interior && j->kH == 3u && j->kW == 3u) {
        const size_t base0 = (size_t)iy0 * j->W_in + (size_t)ix0;
        const size_t w_in  = (size_t)j->W_in;
        for (uint32_t c = 0u; c < j->C_in; c++) {
            const float *xc = j->in_nchw + (size_t)c * sp_in + base0;
            dst[0] = xc[0];          dst[1] = xc[1];          dst[2] = xc[2];
            dst[3] = xc[w_in + 0u];  dst[4] = xc[w_in + 1u];  dst[5] = xc[w_in + 2u];
            dst[6] = xc[2u*w_in+0u]; dst[7] = xc[2u*w_in+1u]; dst[8] = xc[2u*w_in+2u];
            dst += 9u;
        }
        return;
    }
    if (interior) {
        for (uint32_t c = 0u; c < j->C_in; c++) {
            const float *xc = j->in_nchw + (size_t)c * sp_in + (size_t)iy0 * j->W_in + (size_t)ix0;
            for (uint32_t ky = 0u; ky < j->kH; ky++) {
                const float *xr = xc + (size_t)ky * j->W_in;
                for (uint32_t kx = 0u; kx < j->kW; kx++) *dst++ = xr[kx];
            }
        }
        return;
    }
    for (uint32_t c = 0u; c < j->C_in; c++) {
        const float *xc = j->in_nchw + (size_t)c * sp_in;
        for (uint32_t ky = 0u; ky < j->kH; ky++) {
            const int32_t iy = iy0 + (int32_t)ky;
            if (iy < 0 || (uint32_t)iy >= j->H_in) {
                for (uint32_t kx = 0u; kx < j->kW; kx++) *dst++ = 0.0f;
                continue;
            }
            const float *xr = xc + (size_t)iy * j->W_in;
            for (uint32_t kx = 0u; kx < j->kW; kx++) {
                const int32_t ix = ix0 + (int32_t)kx;
                *dst++ = (ix >= 0 && (uint32_t)ix < j->W_in) ? xr[ix] : 0.0f;
            }
        }
    }
}

#if defined(__aarch64__)
/* Transpose 4x4 float block in NEON: rows r0..r3 -> cols c0..c3 */
static inline void transpose_4x4_f32(float32x4_t *r0, float32x4_t *r1,
                                     float32x4_t *r2, float32x4_t *r3) {
    float32x4_t t0 = vtrn1q_f32(*r0, *r1);
    float32x4_t t1 = vtrn2q_f32(*r0, *r1);
    float32x4_t t2 = vtrn1q_f32(*r2, *r3);
    float32x4_t t3 = vtrn2q_f32(*r2, *r3);
    *r0 = vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2));
    *r1 = vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3));
    *r2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
    *r3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
}

/* Fast NEON gather of 8 consecutive pixels for 1x1 s=1 p=0 conv into 8 contiguous rows [8, C_in] */
static void gather_1x1_8pix_neon(const float *in_nchw, uint32_t C_in, size_t sp_in,
                                 uint32_t p0, float *col8) {
    uint32_t c = 0u;
    for (; c + 4u <= C_in; c += 4u) {
        const float *p_c0 = in_nchw + (size_t)(c + 0u) * sp_in + p0;
        const float *p_c1 = in_nchw + (size_t)(c + 1u) * sp_in + p0;
        const float *p_c2 = in_nchw + (size_t)(c + 2u) * sp_in + p0;
        const float *p_c3 = in_nchw + (size_t)(c + 3u) * sp_in + p0;
        /* Pixels 0..3 */
        float32x4_t a0 = vld1q_f32(p_c0), a1 = vld1q_f32(p_c1);
        float32x4_t a2 = vld1q_f32(p_c2), a3 = vld1q_f32(p_c3);
        transpose_4x4_f32(&a0, &a1, &a2, &a3);
        vst1q_f32(col8 + (size_t)0u * C_in + c, a0);
        vst1q_f32(col8 + (size_t)1u * C_in + c, a1);
        vst1q_f32(col8 + (size_t)2u * C_in + c, a2);
        vst1q_f32(col8 + (size_t)3u * C_in + c, a3);
        /* Pixels 4..7 */
        float32x4_t b0 = vld1q_f32(p_c0 + 4u), b1 = vld1q_f32(p_c1 + 4u);
        float32x4_t b2 = vld1q_f32(p_c2 + 4u), b3 = vld1q_f32(p_c3 + 4u);
        transpose_4x4_f32(&b0, &b1, &b2, &b3);
        vst1q_f32(col8 + (size_t)4u * C_in + c, b0);
        vst1q_f32(col8 + (size_t)5u * C_in + c, b1);
        vst1q_f32(col8 + (size_t)6u * C_in + c, b2);
        vst1q_f32(col8 + (size_t)7u * C_in + c, b3);
    }
    for (; c < C_in; c++) {
        const float *pc = in_nchw + (size_t)c * sp_in + p0;
        for (uint32_t r = 0u; r < 8u; r++) col8[(size_t)r * C_in + c] = pc[r];
    }
}

/* Store 8x8 tile c_tile[8 pixels, 8 chans] -> out_nchw[n..n+7, p..p+7] using NEON 4x4 transpose */
static void scatter_8x8_nchw_neon(const float c_tile[64], float *out_nchw, size_t sp_out,
                                  uint32_t n, uint32_t p, const float *res_add,
                                  q4_ocr_act_t act, float p0, float p1) {
    /* Top-left 4x4: pixels 0..3, chans 0..3 */
    float32x4_t tl0 = vld1q_f32(c_tile +  0u), tl1 = vld1q_f32(c_tile +  8u);
    float32x4_t tl2 = vld1q_f32(c_tile + 16u), tl3 = vld1q_f32(c_tile + 24u);
    transpose_4x4_f32(&tl0, &tl1, &tl2, &tl3);
    /* Bottom-left 4x4: pixels 4..7, chans 0..3 */
    float32x4_t bl0 = vld1q_f32(c_tile + 32u), bl1 = vld1q_f32(c_tile + 40u);
    float32x4_t bl2 = vld1q_f32(c_tile + 48u), bl3 = vld1q_f32(c_tile + 56u);
    transpose_4x4_f32(&bl0, &bl1, &bl2, &bl3);
    /* Top-right 4x4: pixels 0..3, chans 4..7 */
    float32x4_t tr0 = vld1q_f32(c_tile +  4u), tr1 = vld1q_f32(c_tile + 12u);
    float32x4_t tr2 = vld1q_f32(c_tile + 20u), tr3 = vld1q_f32(c_tile + 28u);
    transpose_4x4_f32(&tr0, &tr1, &tr2, &tr3);
    /* Bottom-right 4x4: pixels 4..7, chans 4..7 */
    float32x4_t br0 = vld1q_f32(c_tile + 36u), br1 = vld1q_f32(c_tile + 44u);
    float32x4_t br2 = vld1q_f32(c_tile + 52u), br3 = vld1q_f32(c_tile + 60u);
    transpose_4x4_f32(&br0, &br1, &br2, &br3);

    float32x4_t lo[8] = { tl0, tl1, tl2, tl3, tr0, tr1, tr2, tr3 };
    float32x4_t hi[8] = { bl0, bl1, bl2, bl3, br0, br1, br2, br3 };
    for (uint32_t dc = 0u; dc < 8u; dc++) {
        const size_t off = (size_t)(n + dc) * sp_out + p;
        float32x4_t v0 = lo[dc], v1 = hi[dc];
        if (res_add) {
            v0 = vaddq_f32(v0, vld1q_f32(res_add + off));
            v1 = vaddq_f32(v1, vld1q_f32(res_add + off + 4u));
        }
        if (act != Q4_OCR_ACT_NONE) {
            v0 = apply_act_f32x4(v0, act, p0, p1);
            v1 = apply_act_f32x4(v1, act, p0, p1);
        }
        vst1q_f32(out_nchw + off,      v0);
        vst1q_f32(out_nchw + off + 4u, v1);
    }
}
#endif

/* Channel-outer 8-pixel 3x3 im2col + dynamic per-row INT8 quantization (0-ULP exact, ZERO row_buf!).
 * Handles sw==1 and sw==2, pad==1, including top/bottom border rows (oy==0 / oy==H_out-1). */
#if defined(__aarch64__)
static inline bool can_gather_3x3_8pix(const ocr_q8_conv2d_job_t *j, uint32_t p, uint32_t mr) {
    if (mr != 8u || j->kH != 3u || j->kW != 3u || j->pw != 1u || (j->sw != 1u && j->sw != 2u)) {
        return false;
    }
    const uint32_t ox = p % j->W_out;
    if (ox < 1u || ox + 8u > j->W_out) return false;
    if (j->sw == 1u) return (ox + 8u < j->W_in);
    return ((ox + 7u) * 2u + 1u < j->W_in);
}

static void gather_3x3_8pix_q8_neon(const ocr_q8_conv2d_job_t *j, uint32_t p,
                                    int8_t *q8_8, float sc_out[8]) {
    const uint32_t C_in  = j->C_in;
    const uint32_t K     = j->K;
    const size_t   sp_in = (size_t)j->H_in * j->W_in;
    const size_t   w_in  = (size_t)j->W_in;
    const uint32_t oy    = p / j->W_out;
    const uint32_t ox    = p % j->W_out;
    const int32_t  iy0   = (int32_t)(oy * j->sh) - (int32_t)j->ph;
    const uint32_t ix0   = ox * j->sw - 1u;
    const bool has_top   = (iy0 >= 0 && (uint32_t)iy0 < j->H_in);
    const bool has_mid   = (iy0 + 1 >= 0 && (uint32_t)(iy0 + 1) < j->H_in);
    const bool has_bot   = (iy0 + 2 >= 0 && (uint32_t)(iy0 + 2) < j->H_in);
    const size_t off_top = has_top ? ((size_t)iy0 * w_in + ix0) : 0u;
    const size_t off_mid = has_mid ? ((size_t)(iy0 + 1) * w_in + ix0) : 0u;
    const size_t off_bot = has_bot ? ((size_t)(iy0 + 2) * w_in + ix0) : 0u;

    /* Pass 1: channel-outer max_abs across all 8 pixels simultaneously */
    float32x4_t vmax_lo = vdupq_n_f32(0.0f);
    float32x4_t vmax_hi = vdupq_n_f32(0.0f);
    if (j->sw == 1u) {
        for (uint32_t c = 0u; c < C_in; c++) {
            const float *xc = j->in_nchw + (size_t)c * sp_in;
            if (has_top) {
                const float *r = xc + off_top;
                const float32x4_t a0 = vabsq_f32(vld1q_f32(r));
                const float32x4_t a1 = vabsq_f32(vld1q_f32(r + 4u));
                const float32x4_t at = vsetq_lane_f32(fabsf(r[9]), vsetq_lane_f32(fabsf(r[8]), vdupq_n_f32(0.0f), 0), 1);
                vmax_lo = vmaxq_f32(vmax_lo, vmaxq_f32(a0, vmaxq_f32(vextq_f32(a0, a1, 1), vextq_f32(a0, a1, 2))));
                vmax_hi = vmaxq_f32(vmax_hi, vmaxq_f32(a1, vmaxq_f32(vextq_f32(a1, at, 1), vextq_f32(a1, at, 2))));
            }
            if (has_mid) {
                const float *r = xc + off_mid;
                const float32x4_t a0 = vabsq_f32(vld1q_f32(r));
                const float32x4_t a1 = vabsq_f32(vld1q_f32(r + 4u));
                const float32x4_t at = vsetq_lane_f32(fabsf(r[9]), vsetq_lane_f32(fabsf(r[8]), vdupq_n_f32(0.0f), 0), 1);
                vmax_lo = vmaxq_f32(vmax_lo, vmaxq_f32(a0, vmaxq_f32(vextq_f32(a0, a1, 1), vextq_f32(a0, a1, 2))));
                vmax_hi = vmaxq_f32(vmax_hi, vmaxq_f32(a1, vmaxq_f32(vextq_f32(a1, at, 1), vextq_f32(a1, at, 2))));
            }
            if (has_bot) {
                const float *r = xc + off_bot;
                const float32x4_t a0 = vabsq_f32(vld1q_f32(r));
                const float32x4_t a1 = vabsq_f32(vld1q_f32(r + 4u));
                const float32x4_t at = vsetq_lane_f32(fabsf(r[9]), vsetq_lane_f32(fabsf(r[8]), vdupq_n_f32(0.0f), 0), 1);
                vmax_lo = vmaxq_f32(vmax_lo, vmaxq_f32(a0, vmaxq_f32(vextq_f32(a0, a1, 1), vextq_f32(a0, a1, 2))));
                vmax_hi = vmaxq_f32(vmax_hi, vmaxq_f32(a1, vmaxq_f32(vextq_f32(a1, at, 1), vextq_f32(a1, at, 2))));
            }
        }
    } else {
        for (uint32_t c = 0u; c < C_in; c++) {
            const float *xc = j->in_nchw + (size_t)c * sp_in;
            if (has_top) {
                const float *r = xc + off_top;
                const float32x4x2_t d0 = vld2q_f32(r);
                const float32x4x2_t d1 = vld2q_f32(r + 8u);
                const float32x4_t b00 = vabsq_f32(d0.val[0]), b01 = vabsq_f32(d0.val[1]);
                const float32x4_t b10 = vabsq_f32(d1.val[0]), b11 = vabsq_f32(d1.val[1]);
                const float32x4_t r16 = vdupq_n_f32(fabsf(r[16]));
                vmax_lo = vmaxq_f32(vmax_lo, vmaxq_f32(b00, vmaxq_f32(b01, vextq_f32(b00, b10, 1))));
                vmax_hi = vmaxq_f32(vmax_hi, vmaxq_f32(b10, vmaxq_f32(b11, vextq_f32(b10, r16, 1))));
            }
            if (has_mid) {
                const float *r = xc + off_mid;
                const float32x4x2_t d0 = vld2q_f32(r);
                const float32x4x2_t d1 = vld2q_f32(r + 8u);
                const float32x4_t b00 = vabsq_f32(d0.val[0]), b01 = vabsq_f32(d0.val[1]);
                const float32x4_t b10 = vabsq_f32(d1.val[0]), b11 = vabsq_f32(d1.val[1]);
                const float32x4_t r16 = vdupq_n_f32(fabsf(r[16]));
                vmax_lo = vmaxq_f32(vmax_lo, vmaxq_f32(b00, vmaxq_f32(b01, vextq_f32(b00, b10, 1))));
                vmax_hi = vmaxq_f32(vmax_hi, vmaxq_f32(b10, vmaxq_f32(b11, vextq_f32(b10, r16, 1))));
            }
            if (has_bot) {
                const float *r = xc + off_bot;
                const float32x4x2_t d0 = vld2q_f32(r);
                const float32x4x2_t d1 = vld2q_f32(r + 8u);
                const float32x4_t b00 = vabsq_f32(d0.val[0]), b01 = vabsq_f32(d0.val[1]);
                const float32x4_t b10 = vabsq_f32(d1.val[0]), b11 = vabsq_f32(d1.val[1]);
                const float32x4_t r16 = vdupq_n_f32(fabsf(r[16]));
                vmax_lo = vmaxq_f32(vmax_lo, vmaxq_f32(b00, vmaxq_f32(b01, vextq_f32(b00, b10, 1))));
                vmax_hi = vmaxq_f32(vmax_hi, vmaxq_f32(b10, vmaxq_f32(b11, vextq_f32(b10, r16, 1))));
            }
        }
    }

    float max8[8], inv8[8];
    vst1q_f32(max8,      vmax_lo);
    vst1q_f32(max8 + 4u, vmax_hi);
    bool any_nz = false;
    for (uint32_t r = 0u; r < 8u; r++) {
        if (max8[r] < 1e-12f) {
            sc_out[r] = 0.0f;
            inv8[r]   = 0.0f;
        } else {
            sc_out[r] = max8[r] * (1.0f / 127.0f);
            inv8[r]   = 127.0f / max8[r];
            any_nz    = true;
        }
    }
    if (!any_nz) {
        memset(q8_8, 0, (size_t)8u * K);
        return;
    }

    /* Pass 2: quantize directly into q8_8[8][K] via 8x8 byte transpose in NEON registers */
    const float32x4_t vinv_lo = vld1q_f32(inv8);
    const float32x4_t vinv_hi = vld1q_f32(inv8 + 4u);
    const int8x8_t    vz8     = vdup_n_s8(0);
    int8_t *dst0 = q8_8 + (size_t)0u * K, *dst1 = q8_8 + (size_t)1u * K;
    int8_t *dst2 = q8_8 + (size_t)2u * K, *dst3 = q8_8 + (size_t)3u * K;
    int8_t *dst4 = q8_8 + (size_t)4u * K, *dst5 = q8_8 + (size_t)5u * K;
    int8_t *dst6 = q8_8 + (size_t)6u * K, *dst7 = q8_8 + (size_t)7u * K;

#define OCR_Q8_PACK_TAP(lo_v, hi_v) \
    vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32((lo_v), vinv_lo))), \
                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32((hi_v), vinv_hi)))))

    for (uint32_t c = 0u; c < C_in; c++) {
        const float *xc = j->in_nchw + (size_t)c * sp_in;
        int8x8_t q0 = vz8, q1 = vz8, q2 = vz8;
        int8x8_t q3 = vz8, q4 = vz8, q5 = vz8;
        int8x8_t q6 = vz8, q7 = vz8, q8 = vz8;

        if (j->sw == 1u) {
            if (has_top) {
                const float *r = xc + off_top;
                const float32x4_t v0 = vld1q_f32(r), v1 = vld1q_f32(r + 4u);
                const float32x4_t vt = vsetq_lane_f32(r[9], vsetq_lane_f32(r[8], vdupq_n_f32(0.0f), 0), 1);
                q0 = OCR_Q8_PACK_TAP(v0, v1);
                q1 = OCR_Q8_PACK_TAP(vextq_f32(v0, v1, 1), vextq_f32(v1, vt, 1));
                q2 = OCR_Q8_PACK_TAP(vextq_f32(v0, v1, 2), vextq_f32(v1, vt, 2));
            }
            if (has_mid) {
                const float *r = xc + off_mid;
                const float32x4_t v0 = vld1q_f32(r), v1 = vld1q_f32(r + 4u);
                const float32x4_t vt = vsetq_lane_f32(r[9], vsetq_lane_f32(r[8], vdupq_n_f32(0.0f), 0), 1);
                q3 = OCR_Q8_PACK_TAP(v0, v1);
                q4 = OCR_Q8_PACK_TAP(vextq_f32(v0, v1, 1), vextq_f32(v1, vt, 1));
                q5 = OCR_Q8_PACK_TAP(vextq_f32(v0, v1, 2), vextq_f32(v1, vt, 2));
            }
            if (has_bot) {
                const float *r = xc + off_bot;
                const float32x4_t v0 = vld1q_f32(r), v1 = vld1q_f32(r + 4u);
                const float32x4_t vt = vsetq_lane_f32(r[9], vsetq_lane_f32(r[8], vdupq_n_f32(0.0f), 0), 1);
                q6 = OCR_Q8_PACK_TAP(v0, v1);
                q7 = OCR_Q8_PACK_TAP(vextq_f32(v0, v1, 1), vextq_f32(v1, vt, 1));
                q8 = OCR_Q8_PACK_TAP(vextq_f32(v0, v1, 2), vextq_f32(v1, vt, 2));
            }
        } else {
            if (has_top) {
                const float *r = xc + off_top;
                const float32x4x2_t d0 = vld2q_f32(r), d1 = vld2q_f32(r + 8u);
                const float32x4_t r16 = vdupq_n_f32(r[16]);
                q0 = OCR_Q8_PACK_TAP(d0.val[0], d1.val[0]);
                q1 = OCR_Q8_PACK_TAP(d0.val[1], d1.val[1]);
                q2 = OCR_Q8_PACK_TAP(vextq_f32(d0.val[0], d1.val[0], 1), vextq_f32(d1.val[0], r16, 1));
            }
            if (has_mid) {
                const float *r = xc + off_mid;
                const float32x4x2_t d0 = vld2q_f32(r), d1 = vld2q_f32(r + 8u);
                const float32x4_t r16 = vdupq_n_f32(r[16]);
                q3 = OCR_Q8_PACK_TAP(d0.val[0], d1.val[0]);
                q4 = OCR_Q8_PACK_TAP(d0.val[1], d1.val[1]);
                q5 = OCR_Q8_PACK_TAP(vextq_f32(d0.val[0], d1.val[0], 1), vextq_f32(d1.val[0], r16, 1));
            }
            if (has_bot) {
                const float *r = xc + off_bot;
                const float32x4x2_t d0 = vld2q_f32(r), d1 = vld2q_f32(r + 8u);
                const float32x4_t r16 = vdupq_n_f32(r[16]);
                q6 = OCR_Q8_PACK_TAP(d0.val[0], d1.val[0]);
                q7 = OCR_Q8_PACK_TAP(d0.val[1], d1.val[1]);
                q8 = OCR_Q8_PACK_TAP(vextq_f32(d0.val[0], d1.val[0], 1), vextq_f32(d1.val[0], r16, 1));
            }
        }

        /* 8x8 byte transpose: q0..q7 (tap-major) -> r0..r7 (pixel-major) */
        const int16x4_t a0 = vreinterpret_s16_s8(vtrn1_s8(q0, q1));
        const int16x4_t a1 = vreinterpret_s16_s8(vtrn2_s8(q0, q1));
        const int16x4_t a2 = vreinterpret_s16_s8(vtrn1_s8(q2, q3));
        const int16x4_t a3 = vreinterpret_s16_s8(vtrn2_s8(q2, q3));
        const int16x4_t a4 = vreinterpret_s16_s8(vtrn1_s8(q4, q5));
        const int16x4_t a5 = vreinterpret_s16_s8(vtrn2_s8(q4, q5));
        const int16x4_t a6 = vreinterpret_s16_s8(vtrn1_s8(q6, q7));
        const int16x4_t a7 = vreinterpret_s16_s8(vtrn2_s8(q6, q7));

        const int32x2_t b0 = vreinterpret_s32_s16(vtrn1_s16(a0, a2));
        const int32x2_t b1 = vreinterpret_s32_s16(vtrn2_s16(a0, a2));
        const int32x2_t b2 = vreinterpret_s32_s16(vtrn1_s16(a1, a3));
        const int32x2_t b3 = vreinterpret_s32_s16(vtrn2_s16(a1, a3));
        const int32x2_t b4 = vreinterpret_s32_s16(vtrn1_s16(a4, a6));
        const int32x2_t b5 = vreinterpret_s32_s16(vtrn2_s16(a4, a6));
        const int32x2_t b6 = vreinterpret_s32_s16(vtrn1_s16(a5, a7));
        const int32x2_t b7 = vreinterpret_s32_s16(vtrn2_s16(a5, a7));

        const size_t kc = (size_t)c * 9u;
        vst1_s8(dst0 + kc, vreinterpret_s8_s32(vtrn1_s32(b0, b4))); dst0[kc + 8u] = vget_lane_s8(q8, 0);
        vst1_s8(dst1 + kc, vreinterpret_s8_s32(vtrn1_s32(b2, b6))); dst1[kc + 8u] = vget_lane_s8(q8, 1);
        vst1_s8(dst2 + kc, vreinterpret_s8_s32(vtrn1_s32(b1, b5))); dst2[kc + 8u] = vget_lane_s8(q8, 2);
        vst1_s8(dst3 + kc, vreinterpret_s8_s32(vtrn1_s32(b3, b7))); dst3[kc + 8u] = vget_lane_s8(q8, 3);
        vst1_s8(dst4 + kc, vreinterpret_s8_s32(vtrn2_s32(b0, b4))); dst4[kc + 8u] = vget_lane_s8(q8, 4);
        vst1_s8(dst5 + kc, vreinterpret_s8_s32(vtrn2_s32(b2, b6))); dst5[kc + 8u] = vget_lane_s8(q8, 5);
        vst1_s8(dst6 + kc, vreinterpret_s8_s32(vtrn2_s32(b1, b5))); dst6[kc + 8u] = vget_lane_s8(q8, 6);
        vst1_s8(dst7 + kc, vreinterpret_s8_s32(vtrn2_s32(b3, b7))); dst7[kc + 8u] = vget_lane_s8(q8, 7);
    }
#undef OCR_Q8_PACK_TAP
}

/* Out-of-line 1x1 8-pixel gather+quantize helper so 3x3 hot path keeps a smaller stack frame */
__attribute__((noinline))
static void ocr_q8_conv2d_gather_1x1_tile_neon(const ocr_q8_conv2d_job_t *j, uint32_t p,
                                               int8_t *q8_8, float sc_out[8]) {
    const uint32_t K = j->K;
    float col1x1_stack[8u * 640u];
    float *col1x1 = NULL;
    size_t need = 0u;
    if (ocr_math_mul_sz((size_t)K, 8u * sizeof(float), &need)) {
        col1x1 = (need <= sizeof(col1x1_stack)) ? col1x1_stack : (float *)malloc(need);
    }
    if (!col1x1) {
        for (uint32_t r = 0u; r < 8u; r++) {
            float row_s[1280u];
            float *rb = NULL;
            size_t rb_bytes = 0u;
            if (K <= 1280u) {
                rb = row_s;
            } else if (ocr_math_mul_sz((size_t)K, sizeof(float), &rb_bytes)) {
                rb = (float *)malloc(rb_bytes);
            }
            if (!rb) { atomic_store_explicit(j->err, Q4_OCR_ERR_OOM, memory_order_relaxed); return; }
            im2col_one_pixel(j, p + r, rb);
            quantize_row_f32_to_i8(rb, K, q8_8 + (size_t)r * K, &sc_out[r]);
            if (rb != row_s) free(rb);
        }
        return;
    }
    gather_1x1_8pix_neon(j->in_nchw, j->C_in, (size_t)j->H_in * j->W_in, p, col1x1);
    for (uint32_t r = 0u; r < 8u; r++) {
        quantize_row_f32_to_i8(col1x1 + (size_t)r * K, K, q8_8 + (size_t)r * K, &sc_out[r]);
    }
    if (col1x1 != col1x1_stack) free(col1x1);
}

/* Dedicated ARM64 SMMLA/SDOT Q8 Conv2d worker (zero fallback code bloat, minimal stack!) */
static void ocr_q8_conv2d_asm_worker(void *arg, uint32_t task_idx) {
    const ocr_q8_conv2d_job_t *j = (const ocr_q8_conv2d_job_t *)arg;
    if (atomic_load_explicit(j->err, memory_order_relaxed) != Q4_OCR_OK) return;
    const uint32_t p_start = task_idx * j->p_chunk;
    uint32_t       p_end   = p_start + j->p_chunk;
    if (p_end > j->sp_out) p_end = j->sp_out;
    if (p_start >= p_end) return;

    const uint32_t K = j->K;
    const size_t   sp_out = (size_t)j->sp_out;
    const bool     is_1x1 = (j->kH == 1u && j->kW == 1u && j->sh == 1u && j->sw == 1u && j->ph == 0u && j->pw == 0u);
    if (K == 0u || (uint64_t)j->C_in * (uint64_t)j->kH * (uint64_t)j->kW != (uint64_t)K) return;

    const bool     use_smmla = (j->backend == Q4_OCR_BACKEND_ARM64_I8MM);
    const uint32_t k_blocks  = use_smmla ? (j->k_pad / 8u) : (j->k_pad / 4u);
    const size_t   panel_b   = (size_t)8u * j->k_pad;

    float   row_stack[1280u];
    int8_t  q8_stack[8u * 1280u];
    int8_t  ap4_stack[4u * 8u * 1280u];
    const size_t ap4_need = (size_t)4u * panel_b;
    float  *row_buf = (K <= 1280u) ? row_stack : (float *)calloc((size_t)K, sizeof(float));
    int8_t *q8_8    = (K <= 1280u) ? q8_stack  : (int8_t *)malloc((size_t)8u * K);
    int8_t *ap4     = (ap4_need <= sizeof(ap4_stack)) ? ap4_stack : (int8_t *)malloc(ap4_need);
    int8_t *b_tmp   = (!j->w_packed) ? (int8_t *)malloc(panel_b) : NULL;
    if (!row_buf || !q8_8 || !ap4 || (!j->w_packed && !b_tmp)) {
        atomic_store_explicit(j->err, Q4_OCR_ERR_OOM, memory_order_relaxed);
        free(b_tmp);
        if (ap4     != ap4_stack) free(ap4);
        if (q8_8    != q8_stack)  free(q8_8);
        if (row_buf != row_stack) free(row_buf);
        return;
    }

    float a_sc[32];
    float c_tile[64];
    float bsc_pad[8], bias_pad[8];

    for (uint32_t p_grp = p_start; p_grp < p_end; p_grp += 32u) {
        uint32_t p_g_end = p_grp + 32u;
        if (p_g_end > p_end) p_g_end = p_end;
        const uint32_t n_mt = (p_g_end - p_grp + 7u) / 8u;

        /* 1. Build & pack all n_mt (<= 4) A tiles into L1D */
        for (uint32_t mt = 0u; mt < n_mt; mt++) {
            const uint32_t p  = p_grp + mt * 8u;
            const uint32_t mr = (p + 8u <= p_g_end) ? 8u : (p_g_end - p);
            float *sc_t = a_sc + mt * 8u;
            if (can_gather_3x3_8pix(j, p, mr)) {
                gather_3x3_8pix_q8_neon(j, p, q8_8, sc_t);
            } else if (is_1x1 && mr == 8u) {
                ocr_q8_conv2d_gather_1x1_tile_neon(j, p, q8_8, sc_t);
                if (atomic_load_explicit(j->err, memory_order_relaxed) != Q4_OCR_OK) {
                    goto cleanup;
                }
            } else {
                for (uint32_t r = 0u; r < mr; r++) {
                    im2col_one_pixel(j, p + r, row_buf);
                    quantize_row_f32_to_i8(row_buf, K, q8_8 + (size_t)r * K, &sc_t[r]);
                }
                for (uint32_t r = mr; r < 8u; r++) sc_t[r] = 0.0f;
            }
            int8_t *ap_t = ap4 + (size_t)mt * panel_b;
            if (use_smmla) pack_8rows_smmla(q8_8, mr, K, k_blocks, ap_t);
            else           pack_8rows_sdot(q8_8, mr, K, k_blocks, ap_t);
        }

        /* 2. Stream each pre-packed B panel ONCE across all n_mt L1D-resident A tiles (4x reuse!) */
        for (uint32_t n = 0u; n < j->C_out; n += 8u) {
            const uint32_t nr = (n + 8u <= j->C_out) ? 8u : (j->C_out - n);
            const int8_t *bp;
            if (j->w_packed) {
                bp = j->w_packed + (size_t)(n / 8u) * panel_b;
            } else {
                if (use_smmla) pack_8rows_smmla(j->w_i8 + (size_t)n * K, nr, K, k_blocks, b_tmp);
                else           pack_8rows_sdot(j->w_i8 + (size_t)n * K, nr, K, k_blocks, b_tmp);
                bp = b_tmp;
            }
            const float *bsc_p = (nr == 8u) ? (j->w_scales + n) : (j->w_scales_pad ? (j->w_scales_pad + n) : bsc_pad);
            if (bsc_p == bsc_pad) {
                for (uint32_t i = 0u; i < 8u; i++) bsc_pad[i] = (i < nr) ? j->w_scales[n + i] : 0.0f;
            }
            const float *bias_p = NULL;
            if (j->bias_opt) {
                if (nr == 8u) {
                    bias_p = j->bias_opt + n;
                } else {
                    for (uint32_t i = 0u; i < 8u; i++) bias_pad[i] = (i < nr) ? j->bias_opt[n + i] : 0.0f;
                    bias_p = bias_pad;
                }
            }

            for (uint32_t mt = 0u; mt < n_mt; mt++) {
                const uint32_t p  = p_grp + mt * 8u;
                const uint32_t mr = (p + 8u <= p_g_end) ? 8u : (p_g_end - p);
                const int8_t *ap_t = ap4 + (size_t)mt * panel_b;
                const float  *sc_t = a_sc + mt * 8u;
                if (use_smmla) q4ocr_gemm_i8_smmla_aarch64(ap_t, bp, c_tile, k_blocks, 8u, sc_t, bsc_p, bias_p);
                else           q4ocr_gemm_i8_sdot_aarch64(ap_t, bp, c_tile, k_blocks, 8u, sc_t, bsc_p, bias_p);

                if (mr == 8u && nr == 8u) {
                    scatter_8x8_nchw_neon(c_tile, j->out_nchw, sp_out, n, p,
                                          j->res_add_opt, j->act, j->act_p0, j->act_p1);
                } else {
                    for (uint32_t dc = 0u; dc < nr; dc++) {
                        float *dst = j->out_nchw + (size_t)(n + dc) * sp_out + p;
                        const float *res = j->res_add_opt ? (j->res_add_opt + (size_t)(n + dc) * sp_out + p) : NULL;
                        for (uint32_t r = 0u; r < mr; r++) {
                            float v = c_tile[r * 8u + dc];
                            if (res) v += res[r];
                            dst[r] = apply_act_scalar(v, j->act, j->act_p0, j->act_p1);
                        }
                    }
                }
            }
        }
    }

cleanup:
    free(b_tmp);
    if (ap4     != ap4_stack) free(ap4);
    if (q8_8    != q8_stack)  free(q8_8);
    if (row_buf != row_stack) free(row_buf);
}
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static inline bool can_gather_3x3_8pix_x86(const ocr_q8_conv2d_job_t *j, uint32_t p, uint32_t mr) {
    if (mr != 8u || j->kH != 3u || j->kW != 3u || j->pw != 1u || (j->sw != 1u && j->sw != 2u)) {
        return false;
    }
    const uint32_t ox = p % j->W_out;
    if (ox < 1u || ox + 8u > j->W_out) return false;
    if (j->sw == 1u) return (ox + 8u < j->W_in);
    return ((ox + 7u) * 2u + 1u < j->W_in);
}

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
__attribute__((target("avx2"))) OCR_NO_FMA_OPT
static inline __m128i ocr_q8_pack8_avx2(__m256 v, __m256 vinv, __m256i vm127, __m256i vp127) {
    __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(v, vinv));
    q = _mm256_min_epi32(_mm256_max_epi32(q, vm127), vp127);
    const __m128i lo = _mm256_castsi256_si128(q);
    const __m128i hi = _mm256_extracti128_si256(q, 1);
    const __m128i p16 = _mm_packs_epi32(lo, hi);
    return _mm_packs_epi16(p16, p16);
}

__attribute__((target("avx2"))) OCR_NO_FMA_OPT
static inline void ocr_load_s2_row8_avx2(const float *r, __m256 *v0, __m256 *v1, __m256 *v2) {
    const __m128 a = _mm_loadu_ps(r);
    const __m128 b = _mm_loadu_ps(r + 4u);
    const __m128 c = _mm_loadu_ps(r + 8u);
    const __m128 d = _mm_loadu_ps(r + 12u);
    const __m128 ev_lo = _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
    const __m128 od_lo = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
    const __m128 ev_hi = _mm_shuffle_ps(c, d, _MM_SHUFFLE(2, 0, 2, 0));
    const __m128 od_hi = _mm_shuffle_ps(c, d, _MM_SHUFFLE(3, 1, 3, 1));
    const __m128 ev2_lo = _mm_blend_ps(_mm_shuffle_ps(ev_lo, ev_lo, _MM_SHUFFLE(0, 3, 2, 1)),
                                       _mm_shuffle_ps(ev_hi, ev_hi, _MM_SHUFFLE(0, 0, 0, 0)), 0x8);
    const __m128 ev2_hi = _mm_blend_ps(_mm_shuffle_ps(ev_hi, ev_hi, _MM_SHUFFLE(0, 3, 2, 1)),
                                       _mm_set1_ps(r[16]), 0x8);
    *v0 = _mm256_insertf128_ps(_mm256_castps128_ps256(ev_lo),  ev_hi,  1);
    *v1 = _mm256_insertf128_ps(_mm256_castps128_ps256(od_lo),  od_hi,  1);
    *v2 = _mm256_insertf128_ps(_mm256_castps128_ps256(ev2_lo), ev2_hi, 1);
}

__attribute__((target("avx2"))) OCR_NO_FMA_OPT
static void gather_3x3_8pix_q8_avx2(const ocr_q8_conv2d_job_t *j, uint32_t p,
                                    int8_t *q8_8, float sc_out[8]) {
    const uint32_t C_in  = j->C_in;
    const uint32_t K     = j->K;
    const size_t   sp_in = (size_t)j->H_in * j->W_in;
    const size_t   w_in  = (size_t)j->W_in;
    const uint32_t oy    = p / j->W_out;
    const uint32_t ox    = p % j->W_out;
    const int32_t  iy0   = (int32_t)(oy * j->sh) - (int32_t)j->ph;
    const uint32_t ix0   = ox * j->sw - 1u;
    const bool has_top   = (iy0 >= 0 && (uint32_t)iy0 < j->H_in);
    const bool has_mid   = (iy0 + 1 >= 0 && (uint32_t)(iy0 + 1) < j->H_in);
    const bool has_bot   = (iy0 + 2 >= 0 && (uint32_t)(iy0 + 2) < j->H_in);
    const size_t off_top = has_top ? ((size_t)iy0 * w_in + ix0) : 0u;
    const size_t off_mid = has_mid ? ((size_t)(iy0 + 1) * w_in + ix0) : 0u;
    const size_t off_bot = has_bot ? ((size_t)(iy0 + 2) * w_in + ix0) : 0u;

    const __m256 v_abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    if (j->sw == 1u) {
        for (uint32_t c = 0u; c < C_in; c++) {
            const float *xc = j->in_nchw + (size_t)c * sp_in;
            if (has_top) {
                const float *r = xc + off_top;
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(r + 0u), v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(r + 1u), v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(r + 2u), v_abs));
            }
            if (has_mid) {
                const float *r = xc + off_mid;
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(r + 0u), v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(r + 1u), v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(r + 2u), v_abs));
            }
            if (has_bot) {
                const float *r = xc + off_bot;
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(r + 0u), v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(r + 1u), v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(r + 2u), v_abs));
            }
        }
    } else {
        for (uint32_t c = 0u; c < C_in; c++) {
            const float *xc = j->in_nchw + (size_t)c * sp_in;
            __m256 v0, v1, v2;
            if (has_top) {
                ocr_load_s2_row8_avx2(xc + off_top, &v0, &v1, &v2);
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v0, v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v1, v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v2, v_abs));
            }
            if (has_mid) {
                ocr_load_s2_row8_avx2(xc + off_mid, &v0, &v1, &v2);
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v0, v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v1, v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v2, v_abs));
            }
            if (has_bot) {
                ocr_load_s2_row8_avx2(xc + off_bot, &v0, &v1, &v2);
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v0, v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v1, v_abs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v2, v_abs));
            }
        }
    }

    float max8[8], inv8[8];
    _mm256_storeu_ps(max8, vmax);
    bool any_nz = false;
    for (uint32_t r = 0u; r < 8u; r++) {
        if (max8[r] < 1e-12f) {
            sc_out[r] = 0.0f;
            inv8[r]   = 0.0f;
        } else {
            sc_out[r] = max8[r] * (1.0f / 127.0f);
            inv8[r]   = 127.0f / max8[r];
            any_nz    = true;
        }
    }
    if (!any_nz) {
        memset(q8_8, 0, (size_t)8u * K);
        return;
    }

    const __m256  vinv  = _mm256_loadu_ps(inv8);
    const __m256i vm127 = _mm256_set1_epi32(-127);
    const __m256i vp127 = _mm256_set1_epi32(127);
    const __m128i vz    = _mm_setzero_si128();
    int8_t *dst0 = q8_8 + (size_t)0u * K, *dst1 = q8_8 + (size_t)1u * K;
    int8_t *dst2 = q8_8 + (size_t)2u * K, *dst3 = q8_8 + (size_t)3u * K;
    int8_t *dst4 = q8_8 + (size_t)4u * K, *dst5 = q8_8 + (size_t)5u * K;
    int8_t *dst6 = q8_8 + (size_t)6u * K, *dst7 = q8_8 + (size_t)7u * K;

    for (uint32_t c = 0u; c < C_in; c++) {
        const float *xc = j->in_nchw + (size_t)c * sp_in;
        __m128i q0 = vz, q1 = vz, q2 = vz, q3 = vz, q4 = vz, q5 = vz, q6 = vz, q7 = vz, q8 = vz;
        if (j->sw == 1u) {
            if (has_top) {
                const float *r = xc + off_top;
                q0 = ocr_q8_pack8_avx2(_mm256_loadu_ps(r + 0u), vinv, vm127, vp127);
                q1 = ocr_q8_pack8_avx2(_mm256_loadu_ps(r + 1u), vinv, vm127, vp127);
                q2 = ocr_q8_pack8_avx2(_mm256_loadu_ps(r + 2u), vinv, vm127, vp127);
            }
            if (has_mid) {
                const float *r = xc + off_mid;
                q3 = ocr_q8_pack8_avx2(_mm256_loadu_ps(r + 0u), vinv, vm127, vp127);
                q4 = ocr_q8_pack8_avx2(_mm256_loadu_ps(r + 1u), vinv, vm127, vp127);
                q5 = ocr_q8_pack8_avx2(_mm256_loadu_ps(r + 2u), vinv, vm127, vp127);
            }
            if (has_bot) {
                const float *r = xc + off_bot;
                q6 = ocr_q8_pack8_avx2(_mm256_loadu_ps(r + 0u), vinv, vm127, vp127);
                q7 = ocr_q8_pack8_avx2(_mm256_loadu_ps(r + 1u), vinv, vm127, vp127);
                q8 = ocr_q8_pack8_avx2(_mm256_loadu_ps(r + 2u), vinv, vm127, vp127);
            }
        } else {
            __m256 v0, v1, v2;
            if (has_top) {
                ocr_load_s2_row8_avx2(xc + off_top, &v0, &v1, &v2);
                q0 = ocr_q8_pack8_avx2(v0, vinv, vm127, vp127);
                q1 = ocr_q8_pack8_avx2(v1, vinv, vm127, vp127);
                q2 = ocr_q8_pack8_avx2(v2, vinv, vm127, vp127);
            }
            if (has_mid) {
                ocr_load_s2_row8_avx2(xc + off_mid, &v0, &v1, &v2);
                q3 = ocr_q8_pack8_avx2(v0, vinv, vm127, vp127);
                q4 = ocr_q8_pack8_avx2(v1, vinv, vm127, vp127);
                q5 = ocr_q8_pack8_avx2(v2, vinv, vm127, vp127);
            }
            if (has_bot) {
                ocr_load_s2_row8_avx2(xc + off_bot, &v0, &v1, &v2);
                q6 = ocr_q8_pack8_avx2(v0, vinv, vm127, vp127);
                q7 = ocr_q8_pack8_avx2(v1, vinv, vm127, vp127);
                q8 = ocr_q8_pack8_avx2(v2, vinv, vm127, vp127);
            }
        }

        const __m128i u0 = _mm_unpacklo_epi8(q0, q1);
        const __m128i u1 = _mm_unpacklo_epi8(q2, q3);
        const __m128i u2 = _mm_unpacklo_epi8(q4, q5);
        const __m128i u3 = _mm_unpacklo_epi8(q6, q7);
        const __m128i s0 = _mm_unpacklo_epi16(u0, u1);
        const __m128i s1 = _mm_unpackhi_epi16(u0, u1);
        const __m128i s2 = _mm_unpacklo_epi16(u2, u3);
        const __m128i s3 = _mm_unpackhi_epi16(u2, u3);
        const __m128i w0 = _mm_unpacklo_epi32(s0, s2);
        const __m128i w1 = _mm_unpackhi_epi32(s0, s2);
        const __m128i w2 = _mm_unpacklo_epi32(s1, s3);
        const __m128i w3 = _mm_unpackhi_epi32(s1, s3);

        int8_t t8[16];
        _mm_storeu_si128((__m128i *)(void *)t8, q8);
        const size_t kc = (size_t)c * 9u;
        int64_t x0, x1;
        x0 = _mm_cvtsi128_si64(w0); x1 = _mm_cvtsi128_si64(_mm_srli_si128(w0, 8));
        memcpy(dst0 + kc, &x0, 8u); dst0[kc + 8u] = t8[0];
        memcpy(dst1 + kc, &x1, 8u); dst1[kc + 8u] = t8[1];
        x0 = _mm_cvtsi128_si64(w1); x1 = _mm_cvtsi128_si64(_mm_srli_si128(w1, 8));
        memcpy(dst2 + kc, &x0, 8u); dst2[kc + 8u] = t8[2];
        memcpy(dst3 + kc, &x1, 8u); dst3[kc + 8u] = t8[3];
        x0 = _mm_cvtsi128_si64(w2); x1 = _mm_cvtsi128_si64(_mm_srli_si128(w2, 8));
        memcpy(dst4 + kc, &x0, 8u); dst4[kc + 8u] = t8[4];
        memcpy(dst5 + kc, &x1, 8u); dst5[kc + 8u] = t8[5];
        x0 = _mm_cvtsi128_si64(w3); x1 = _mm_cvtsi128_si64(_mm_srli_si128(w3, 8));
        memcpy(dst6 + kc, &x0, 8u); dst6[kc + 8u] = t8[6];
        memcpy(dst7 + kc, &x1, 8u); dst7[kc + 8u] = t8[7];
    }
}
#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#endif
#endif

__attribute__((noinline))
static void ocr_q8_conv2d_fallback_worker(void *arg, uint32_t task_idx) {
    const ocr_q8_conv2d_job_t *j = (const ocr_q8_conv2d_job_t *)arg;
    if (atomic_load_explicit(j->err, memory_order_relaxed) != Q4_OCR_OK) return;
    const uint32_t p_start = task_idx * j->p_chunk;
    uint32_t       p_end   = p_start + j->p_chunk;
    if (p_end > j->sp_out) p_end = j->sp_out;
    if (p_start >= p_end) return;

    const uint32_t K = j->K;
    const size_t   sp_out = (size_t)j->sp_out;
    if (K == 0u || (uint64_t)j->C_in * (uint64_t)j->kH * (uint64_t)j->kW != (uint64_t)K) return;

    float  row_stack[1280u];
    int8_t q8_stack[8u * 1280u];
    float *row_buf;
    if (K <= 1280u) {
        memset(row_stack, 0, (size_t)K * sizeof(float));
        row_buf = row_stack;
    } else {
        row_buf = (float *)calloc((size_t)K, sizeof(float));
    }
    int8_t *q8_8 = (K <= 1280u) ? q8_stack : (int8_t *)malloc((size_t)8u * K);
    if (!row_buf || !q8_8) {
        atomic_store_explicit(j->err, Q4_OCR_ERR_OOM, memory_order_relaxed);
        if (row_buf != row_stack) free(row_buf);
        if (q8_8    != q8_stack)  free(q8_8);
        return;
    }

    float a_sc[8];
    const uint32_t xcaps = j->x86_caps;
    for (uint32_t p = p_start; p < p_end; p += 8u) {
        const uint32_t mr = (p + 8u <= p_end) ? 8u : (p_end - p);
        int32_t abias8[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if ((xcaps & OCR_X86_CAP_AVX2) != 0u && can_gather_3x3_8pix_x86(j, p, mr)) {
            gather_3x3_8pix_q8_avx2(j, p, q8_8, a_sc);
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
    (defined(__clang__) && __clang_major__ >= 10)
            if ((xcaps & OCR_X86_CAP_AVX512VNNI) != 0u && K >= 64u) {
                for (uint32_t r = 0u; r < 8u; r++) {
                    abias8[r] = ocr_i8_row_bias128_vnni(q8_8 + (size_t)r * K, K);
                }
            }
#endif
        } else
#endif
        {
            for (uint32_t r = 0u; r < mr; r++) {
                im2col_one_pixel(j, p + r, row_buf);
                quantize_row_f32_to_i8(row_buf, K, q8_8 + (size_t)r * K, &a_sc[r]);
#if defined(__x86_64__) && ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
                            (defined(__clang__) && __clang_major__ >= 10))
                if ((xcaps & OCR_X86_CAP_AVX512VNNI) != 0u && K >= 64u) {
                    abias8[r] = ocr_i8_row_bias128_vnni(q8_8 + (size_t)r * K, K);
                }
#endif
            }
            for (uint32_t r = mr; r < 8u; r++) a_sc[r] = 0.0f;
        }

        /* 4x4 M x N tiled fallback (AVX-512 VNNI / AVX2 / Base ARMv8.0-A NEON; 0-ULP!) */
        uint32_t n = 0u;
        for (; n + 4u <= j->C_out; n += 4u) {
            const int8_t *w0 = j->w_i8 + (size_t)(n + 0u) * K;
            const int8_t *w1 = j->w_i8 + (size_t)(n + 1u) * K;
            const int8_t *w2 = j->w_i8 + (size_t)(n + 2u) * K;
            const int8_t *w3 = j->w_i8 + (size_t)(n + 3u) * K;
            const float   bs[4] = { j->w_scales[n + 0u], j->w_scales[n + 1u],
                                    j->w_scales[n + 2u], j->w_scales[n + 3u] };
            const float   bi[4] = { j->bias_opt ? j->bias_opt[n + 0u] : 0.0f,
                                    j->bias_opt ? j->bias_opt[n + 1u] : 0.0f,
                                    j->bias_opt ? j->bias_opt[n + 2u] : 0.0f,
                                    j->bias_opt ? j->bias_opt[n + 3u] : 0.0f };
            float *dst0 = j->out_nchw + (size_t)(n + 0u) * sp_out + p;
            float *dst1 = j->out_nchw + (size_t)(n + 1u) * sp_out + p;
            float *dst2 = j->out_nchw + (size_t)(n + 2u) * sp_out + p;
            float *dst3 = j->out_nchw + (size_t)(n + 3u) * sp_out + p;
            const float *res0 = j->res_add_opt ? (j->res_add_opt + (size_t)(n + 0u) * sp_out + p) : NULL;
            const float *res1 = j->res_add_opt ? (j->res_add_opt + (size_t)(n + 1u) * sp_out + p) : NULL;
            const float *res2 = j->res_add_opt ? (j->res_add_opt + (size_t)(n + 2u) * sp_out + p) : NULL;
            const float *res3 = j->res_add_opt ? (j->res_add_opt + (size_t)(n + 3u) * sp_out + p) : NULL;
            float *dsts[4]       = { dst0, dst1, dst2, dst3 };
            const float *ress[4] = { res0, res1, res2, res3 };

            uint32_t r = 0u;
            for (; r + 4u <= mr; r += 4u) {
                int32_t s[4][4];
                ocr_i8_dot_4x4(xcaps,
                               q8_8 + (size_t)(r + 0u) * K,
                               q8_8 + (size_t)(r + 1u) * K,
                               q8_8 + (size_t)(r + 2u) * K,
                               q8_8 + (size_t)(r + 3u) * K,
                               abias8 + r,
                               w0, w1, w2, w3, K, s);
                float vbuf[16];
                for (uint32_t dc = 0u; dc < 4u; dc++) {
                    const float *res = ress[dc];
                    for (uint32_t dr = 0u; dr < 4u; dr++) {
                        float v = (float)s[dr][dc] * (a_sc[r + dr] * bs[dc]) + bi[dc];
                        if (res) v += res[r + dr];
                        vbuf[dc * 4u + dr] = v;
                    }
                }
                if (j->act != Q4_OCR_ACT_NONE) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                    if ((xcaps & OCR_X86_CAP_AVX2) != 0u) {
                        ocr_apply_act_vec_avx2(vbuf, 16u, j->act, j->act_p0, j->act_p1);
                    } else
#elif defined(__aarch64__)
                    {
                        for (uint32_t idx = 0u; idx < 16u; idx += 4u) {
                            vst1q_f32(vbuf + idx, apply_act_f32x4(vld1q_f32(vbuf + idx), j->act, j->act_p0, j->act_p1));
                        }
                    }
                    if (0)
#endif
                    {
                        for (uint32_t idx = 0u; idx < 16u; idx++) {
                            vbuf[idx] = apply_act_scalar(vbuf[idx], j->act, j->act_p0, j->act_p1);
                        }
                    }
                }
                for (uint32_t dc = 0u; dc < 4u; dc++) {
                    memcpy(dsts[dc] + r, vbuf + dc * 4u, 16u);
                }
            }
            for (; r < mr; r++) {
                int32_t sv[4];
                ocr_i8_dot_1x4(xcaps, q8_8 + (size_t)r * K, w0, w1, w2, w3, K, sv);
                for (uint32_t dc = 0u; dc < 4u; dc++) {
                    float v = (float)sv[dc] * (a_sc[r] * bs[dc]) + bi[dc];
                    if (ress[dc]) v += ress[dc][r];
                    dsts[dc][r] = apply_act_scalar(v, j->act, j->act_p0, j->act_p1);
                }
            }
        }
        for (; n < j->C_out; n++) {
            const int8_t *wn  = j->w_i8 + (size_t)n * K;
            const float   bsc = j->w_scales[n];
            const float   bi  = j->bias_opt ? j->bias_opt[n] : 0.0f;
            float        *dst = j->out_nchw + (size_t)n * sp_out + p;
            const float  *res = j->res_add_opt ? (j->res_add_opt + (size_t)n * sp_out + p) : NULL;
            uint32_t r = 0u;
            for (; r + 4u <= mr; r += 4u) {
                int32_t sv[4];
                ocr_i8_dot_1x4(xcaps, wn,
                               q8_8 + (size_t)(r + 0u) * K,
                               q8_8 + (size_t)(r + 1u) * K,
                               q8_8 + (size_t)(r + 2u) * K,
                               q8_8 + (size_t)(r + 3u) * K, K, sv);
                for (uint32_t dr = 0u; dr < 4u; dr++) {
                    float v = (float)sv[dr] * (a_sc[r + dr] * bsc) + bi;
                    if (res) v += res[r + dr];
                    dst[r + dr] = apply_act_scalar(v, j->act, j->act_p0, j->act_p1);
                }
            }
            for (; r < mr; r++) {
                const int32_t s = ocr_i8_dot_1x1(xcaps, q8_8 + (size_t)r * K, wn, K);
                float v = (float)s * (a_sc[r] * bsc) + bi;
                if (res) v += res[r];
                dst[r] = apply_act_scalar(v, j->act, j->act_p0, j->act_p1);
            }
        }
    }

    if (row_buf != row_stack) free(row_buf);
    if (q8_8    != q8_stack)  free(q8_8);
}

/* --- Path 3: Direct NCHW-Native Multi-Threaded NEON FP32 1x1 Conv2d (ZERO im2col!) --- */

typedef struct ocr_f32_1x1_job {
    const float  *in_nchw;
    const float  *w_f32;
    const float  *bias_opt;
    const float  *res_add_opt;
    float        *out_nchw;
    uint32_t      C_in, C_out, sp;
    q4_ocr_act_t  act;
    float         act_p0, act_p1;
    uint32_t      p_chunk;
} ocr_f32_1x1_job_t;

static void ocr_f32_1x1_dyn_worker(void *arg, uint32_t task_idx) {
    const ocr_f32_1x1_job_t *j = (const ocr_f32_1x1_job_t *)arg;
    const uint32_t p0 = task_idx * j->p_chunk;
    uint32_t       p1 = p0 + j->p_chunk;
    if (p1 > j->sp) p1 = j->sp;
    if (p0 >= p1) return;

    const size_t sp = (size_t)j->sp;
    uint32_t co = 0u;
#if defined(__aarch64__)
    for (; co + 4u <= j->C_out; co += 4u) {
        const float *w0 = j->w_f32 + (size_t)(co + 0u) * j->C_in;
        const float *w1 = j->w_f32 + (size_t)(co + 1u) * j->C_in;
        const float *w2 = j->w_f32 + (size_t)(co + 2u) * j->C_in;
        const float *w3 = j->w_f32 + (size_t)(co + 3u) * j->C_in;
        const float32x4_t vb0 = vdupq_n_f32(j->bias_opt ? j->bias_opt[co + 0u] : 0.0f);
        const float32x4_t vb1 = vdupq_n_f32(j->bias_opt ? j->bias_opt[co + 1u] : 0.0f);
        const float32x4_t vb2 = vdupq_n_f32(j->bias_opt ? j->bias_opt[co + 2u] : 0.0f);
        const float32x4_t vb3 = vdupq_n_f32(j->bias_opt ? j->bias_opt[co + 3u] : 0.0f);
        float *y0 = j->out_nchw + (size_t)(co + 0u) * sp;
        float *y1 = j->out_nchw + (size_t)(co + 1u) * sp;
        float *y2 = j->out_nchw + (size_t)(co + 2u) * sp;
        float *y3 = j->out_nchw + (size_t)(co + 3u) * sp;

        uint32_t p = p0;
        for (; p + 8u <= p1; p += 8u) {
            float32x4_t a0 = vb0, b0 = vb0;
            float32x4_t a1 = vb1, b1 = vb1;
            float32x4_t a2 = vb2, b2 = vb2;
            float32x4_t a3 = vb3, b3 = vb3;
            for (uint32_t ci = 0u; ci < j->C_in; ci++) {
                const float *xp = j->in_nchw + (size_t)ci * sp + p;
                const float32x4_t x0 = vld1q_f32(xp);
                const float32x4_t x1 = vld1q_f32(xp + 4u);
                const float32x4_t k0 = vdupq_n_f32(w0[ci]);
                const float32x4_t k1 = vdupq_n_f32(w1[ci]);
                const float32x4_t k2 = vdupq_n_f32(w2[ci]);
                const float32x4_t k3 = vdupq_n_f32(w3[ci]);
                a0 = vfmaq_f32(a0, x0, k0); b0 = vfmaq_f32(b0, x1, k0);
                a1 = vfmaq_f32(a1, x0, k1); b1 = vfmaq_f32(b1, x1, k1);
                a2 = vfmaq_f32(a2, x0, k2); b2 = vfmaq_f32(b2, x1, k2);
                a3 = vfmaq_f32(a3, x0, k3); b3 = vfmaq_f32(b3, x1, k3);
            }
            if (j->res_add_opt) {
                a0 = vaddq_f32(a0, vld1q_f32(j->res_add_opt + (size_t)(co + 0u) * sp + p));
                b0 = vaddq_f32(b0, vld1q_f32(j->res_add_opt + (size_t)(co + 0u) * sp + p + 4u));
                a1 = vaddq_f32(a1, vld1q_f32(j->res_add_opt + (size_t)(co + 1u) * sp + p));
                b1 = vaddq_f32(b1, vld1q_f32(j->res_add_opt + (size_t)(co + 1u) * sp + p + 4u));
                a2 = vaddq_f32(a2, vld1q_f32(j->res_add_opt + (size_t)(co + 2u) * sp + p));
                b2 = vaddq_f32(b2, vld1q_f32(j->res_add_opt + (size_t)(co + 2u) * sp + p + 4u));
                a3 = vaddq_f32(a3, vld1q_f32(j->res_add_opt + (size_t)(co + 3u) * sp + p));
                b3 = vaddq_f32(b3, vld1q_f32(j->res_add_opt + (size_t)(co + 3u) * sp + p + 4u));
            }
            if (j->act != Q4_OCR_ACT_NONE) {
                a0 = apply_act_f32x4(a0, j->act, j->act_p0, j->act_p1);
                b0 = apply_act_f32x4(b0, j->act, j->act_p0, j->act_p1);
                a1 = apply_act_f32x4(a1, j->act, j->act_p0, j->act_p1);
                b1 = apply_act_f32x4(b1, j->act, j->act_p0, j->act_p1);
                a2 = apply_act_f32x4(a2, j->act, j->act_p0, j->act_p1);
                b2 = apply_act_f32x4(b2, j->act, j->act_p0, j->act_p1);
                a3 = apply_act_f32x4(a3, j->act, j->act_p0, j->act_p1);
                b3 = apply_act_f32x4(b3, j->act, j->act_p0, j->act_p1);
            }
            vst1q_f32(y0 + p, a0); vst1q_f32(y0 + p + 4u, b0);
            vst1q_f32(y1 + p, a1); vst1q_f32(y1 + p + 4u, b1);
            vst1q_f32(y2 + p, a2); vst1q_f32(y2 + p + 4u, b2);
            vst1q_f32(y3 + p, a3); vst1q_f32(y3 + p + 4u, b3);
        }
        for (; p < p1; p++) {
            float s0 = j->bias_opt ? j->bias_opt[co + 0u] : 0.0f;
            float s1 = j->bias_opt ? j->bias_opt[co + 1u] : 0.0f;
            float s2 = j->bias_opt ? j->bias_opt[co + 2u] : 0.0f;
            float s3 = j->bias_opt ? j->bias_opt[co + 3u] : 0.0f;
            for (uint32_t ci = 0u; ci < j->C_in; ci++) {
                const float xv = j->in_nchw[(size_t)ci * sp + p];
                s0 += xv * w0[ci]; s1 += xv * w1[ci]; s2 += xv * w2[ci]; s3 += xv * w3[ci];
            }
            if (j->res_add_opt) {
                s0 += j->res_add_opt[(size_t)(co + 0u) * sp + p];
                s1 += j->res_add_opt[(size_t)(co + 1u) * sp + p];
                s2 += j->res_add_opt[(size_t)(co + 2u) * sp + p];
                s3 += j->res_add_opt[(size_t)(co + 3u) * sp + p];
            }
            y0[p] = apply_act_scalar(s0, j->act, j->act_p0, j->act_p1);
            y1[p] = apply_act_scalar(s1, j->act, j->act_p0, j->act_p1);
            y2[p] = apply_act_scalar(s2, j->act, j->act_p0, j->act_p1);
            y3[p] = apply_act_scalar(s3, j->act, j->act_p0, j->act_p1);
        }
    }
#endif
    for (; co < j->C_out; co++) {
        const float *wc = j->w_f32 + (size_t)co * j->C_in;
        const float  bc = j->bias_opt ? j->bias_opt[co] : 0.0f;
        float       *yc = j->out_nchw + (size_t)co * sp;
        const float *rc = j->res_add_opt ? (j->res_add_opt + (size_t)co * sp) : NULL;
        for (uint32_t p = p0; p < p1; p++) {
            float acc = bc;
            for (uint32_t ci = 0u; ci < j->C_in; ci++) acc += j->in_nchw[(size_t)ci * sp + p] * wc[ci];
            if (rc) acc += rc[p];
            yc[p] = apply_act_scalar(acc, j->act, j->act_p0, j->act_p1);
        }
    }
}

/* --- Path 4: Direct Multi-Threaded 4-Channel Tiled NEON/AVX2 FP32 3x3 Conv2d (stem.0 & DBNet op[0]) --- */

typedef struct ocr_f32_3x3_job {
    const float  *in_nchw;
    const float  *w_f32;
    const float  *bias_opt;
    const float  *res_add_opt;
    float        *out_nchw;
    uint32_t      C_in, H_in, W_in, C_out, H_out, W_out;
    uint32_t      sh, sw, ph, pw;
    q4_ocr_act_t  act;
    float         act_p0, act_p1;
    uint32_t      y_blk;
    uint32_t      y_groups;
    uint32_t      x86_caps;
} ocr_f32_3x3_job_t;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
__attribute__((target("avx2"))) OCR_NO_FMA_OPT
static void ocr_f32_3x3_4ch_s2_row_avx2(const ocr_f32_3x3_job_t *j, uint32_t co0,
                                        uint32_t oy, int32_t iy0) {
    const size_t sp_in  = (size_t)j->H_in * j->W_in;
    const size_t sp_out = (size_t)j->H_out * j->W_out;
    const size_t w_ch   = (size_t)j->C_in * 9u;
    const float *w0 = j->w_f32 + (size_t)(co0 + 0u) * w_ch;
    const float *w1 = w0 + w_ch;
    const float *w2 = w1 + w_ch;
    const float *w3 = w2 + w_ch;
    const float b0 = j->bias_opt ? j->bias_opt[co0 + 0u] : 0.0f;
    const float b1 = j->bias_opt ? j->bias_opt[co0 + 1u] : 0.0f;
    const float b2 = j->bias_opt ? j->bias_opt[co0 + 2u] : 0.0f;
    const float b3 = j->bias_opt ? j->bias_opt[co0 + 3u] : 0.0f;
    float *y0 = j->out_nchw + (size_t)(co0 + 0u) * sp_out + (size_t)oy * j->W_out;
    float *y1 = j->out_nchw + (size_t)(co0 + 1u) * sp_out + (size_t)oy * j->W_out;
    float *y2 = j->out_nchw + (size_t)(co0 + 2u) * sp_out + (size_t)oy * j->W_out;
    float *y3 = j->out_nchw + (size_t)(co0 + 3u) * sp_out + (size_t)oy * j->W_out;
    const float *r0 = j->res_add_opt ? (j->res_add_opt + (size_t)(co0 + 0u) * sp_out + (size_t)oy * j->W_out) : NULL;
    const float *r1 = j->res_add_opt ? (j->res_add_opt + (size_t)(co0 + 1u) * sp_out + (size_t)oy * j->W_out) : NULL;
    const float *r2 = j->res_add_opt ? (j->res_add_opt + (size_t)(co0 + 2u) * sp_out + (size_t)oy * j->W_out) : NULL;
    const float *r3 = j->res_add_opt ? (j->res_add_opt + (size_t)(co0 + 3u) * sp_out + (size_t)oy * j->W_out) : NULL;

    /* Left edge ox = 0 */
    {
        float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
        for (uint32_t ci = 0u; ci < j->C_in; ci++) {
            const float *xc = j->in_nchw + (size_t)ci * sp_in;
            const size_t ck = (size_t)ci * 9u;
            for (int ky = 0; ky < 3; ky++) {
                const int32_t iy = iy0 + ky;
                if (iy < 0 || (uint32_t)iy >= j->H_in) continue;
                const float *xr = xc + (size_t)iy * j->W_in;
                const float x0 = xr[0];
                const size_t kw = ck + (size_t)ky * 3u;
                a0 += x0 * w0[kw + 1u];
                a1 += x0 * w1[kw + 1u];
                a2 += x0 * w2[kw + 1u];
                a3 += x0 * w3[kw + 1u];
                if (1u < j->W_in) {
                    const float x1 = xr[1];
                    a0 += x1 * w0[kw + 2u];
                    a1 += x1 * w1[kw + 2u];
                    a2 += x1 * w2[kw + 2u];
                    a3 += x1 * w3[kw + 2u];
                }
            }
        }
        if (r0) { a0 += r0[0]; a1 += r1[0]; a2 += r2[0]; a3 += r3[0]; }
        y0[0] = apply_act_scalar(a0, j->act, j->act_p0, j->act_p1);
        y1[0] = apply_act_scalar(a1, j->act, j->act_p0, j->act_p1);
        y2[0] = apply_act_scalar(a2, j->act, j->act_p0, j->act_p1);
        y3[0] = apply_act_scalar(a3, j->act, j->act_p0, j->act_p1);
    }

    const __m256 vb0 = _mm256_set1_ps(b0), vb1 = _mm256_set1_ps(b1);
    const __m256 vb2 = _mm256_set1_ps(b2), vb3 = _mm256_set1_ps(b3);
    uint32_t ox = 1u;
    for (; ox + 8u <= j->W_out && (ox + 7u) * 2u + 1u < j->W_in; ox += 8u) {
        const uint32_t ix0 = ox * 2u - 1u;
        __m256 a0 = vb0, a1 = vb1, a2 = vb2, a3 = vb3;
        for (uint32_t ci = 0u; ci < j->C_in; ci++) {
            const float *xc = j->in_nchw + (size_t)ci * sp_in;
            const size_t ck = (size_t)ci * 9u;
            for (int ky = 0; ky < 3; ky++) {
                const int32_t iy = iy0 + ky;
                if (iy < 0 || (uint32_t)iy >= j->H_in) continue;
                __m256 x0, x1, x2;
                ocr_load_s2_row8_avx2(xc + (size_t)iy * j->W_in + ix0, &x0, &x1, &x2);
                const size_t kw = ck + (size_t)ky * 3u;
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(x0, _mm256_set1_ps(w0[kw + 0u])));
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(x1, _mm256_set1_ps(w0[kw + 1u])));
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(x2, _mm256_set1_ps(w0[kw + 2u])));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(x0, _mm256_set1_ps(w1[kw + 0u])));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(x1, _mm256_set1_ps(w1[kw + 1u])));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(x2, _mm256_set1_ps(w1[kw + 2u])));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(x0, _mm256_set1_ps(w2[kw + 0u])));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(x1, _mm256_set1_ps(w2[kw + 1u])));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(x2, _mm256_set1_ps(w2[kw + 2u])));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(x0, _mm256_set1_ps(w3[kw + 0u])));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(x1, _mm256_set1_ps(w3[kw + 1u])));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(x2, _mm256_set1_ps(w3[kw + 2u])));
            }
        }
        if (r0) {
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(r0 + ox));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(r1 + ox));
            a2 = _mm256_add_ps(a2, _mm256_loadu_ps(r2 + ox));
            a3 = _mm256_add_ps(a3, _mm256_loadu_ps(r3 + ox));
        }
        if (j->act != Q4_OCR_ACT_NONE) {
            a0 = apply_act_f32x8_avx2(a0, j->act, j->act_p0, j->act_p1);
            a1 = apply_act_f32x8_avx2(a1, j->act, j->act_p0, j->act_p1);
            a2 = apply_act_f32x8_avx2(a2, j->act, j->act_p0, j->act_p1);
            a3 = apply_act_f32x8_avx2(a3, j->act, j->act_p0, j->act_p1);
        }
        _mm256_storeu_ps(y0 + ox, a0);
        _mm256_storeu_ps(y1 + ox, a1);
        _mm256_storeu_ps(y2 + ox, a2);
        _mm256_storeu_ps(y3 + ox, a3);
    }
    for (; ox < j->W_out; ox++) {
        const int32_t ix0 = (int32_t)(ox * 2u) - 1;
        float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
        for (uint32_t ci = 0u; ci < j->C_in; ci++) {
            const float *xc = j->in_nchw + (size_t)ci * sp_in;
            const size_t ck = (size_t)ci * 9u;
            for (int ky = 0; ky < 3; ky++) {
                const int32_t iy = iy0 + ky;
                if (iy < 0 || (uint32_t)iy >= j->H_in) continue;
                const float *xr = xc + (size_t)iy * j->W_in;
                const size_t kw = ck + (size_t)ky * 3u;
                for (int kx = 0; kx < 3; kx++) {
                    const int32_t ix = ix0 + kx;
                    if (ix >= 0 && (uint32_t)ix < j->W_in) {
                        const float xv = xr[ix];
                        a0 += xv * w0[kw + (size_t)kx];
                        a1 += xv * w1[kw + (size_t)kx];
                        a2 += xv * w2[kw + (size_t)kx];
                        a3 += xv * w3[kw + (size_t)kx];
                    }
                }
            }
        }
        if (r0) { a0 += r0[ox]; a1 += r1[ox]; a2 += r2[ox]; a3 += r3[ox]; }
        y0[ox] = apply_act_scalar(a0, j->act, j->act_p0, j->act_p1);
        y1[ox] = apply_act_scalar(a1, j->act, j->act_p0, j->act_p1);
        y2[ox] = apply_act_scalar(a2, j->act, j->act_p0, j->act_p1);
        y3[ox] = apply_act_scalar(a3, j->act, j->act_p0, j->act_p1);
    }
}
#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#endif
#endif

static void ocr_f32_3x3_dyn_worker(void *arg, uint32_t task_idx) {
    const ocr_f32_3x3_job_t *j = (const ocr_f32_3x3_job_t *)arg;
    const uint32_t cg  = task_idx / j->y_groups;
    const uint32_t yg  = task_idx % j->y_groups;
    const uint32_t co0 = cg * 4u;
    uint32_t       co1 = co0 + 4u;
    if (co1 > j->C_out) co1 = j->C_out;
    const uint32_t y0  = yg * j->y_blk;
    uint32_t       y1  = y0 + j->y_blk;
    if (y1 > j->H_out) y1 = j->H_out;
    if (co0 >= co1 || y0 >= y1) return;

    const size_t sp_in  = (size_t)j->H_in * j->W_in;
    const size_t sp_out = (size_t)j->H_out * j->W_out;

    if (co1 - co0 == 4u && j->sw == 2u && j->pw == 1u && j->W_out >= 6u) {
#if defined(__aarch64__)
        const size_t w_ch = (size_t)j->C_in * 9u;
        const float *w0 = j->w_f32 + (size_t)(co0 + 0u) * w_ch;
        const float *w1 = w0 + w_ch;
        const float *w2 = w1 + w_ch;
        const float *w3 = w2 + w_ch;
        const float b0 = j->bias_opt ? j->bias_opt[co0 + 0u] : 0.0f;
        const float b1 = j->bias_opt ? j->bias_opt[co0 + 1u] : 0.0f;
        const float b2 = j->bias_opt ? j->bias_opt[co0 + 2u] : 0.0f;
        const float b3 = j->bias_opt ? j->bias_opt[co0 + 3u] : 0.0f;
        const float32x4_t vb0 = vdupq_n_f32(b0), vb1 = vdupq_n_f32(b1);
        const float32x4_t vb2 = vdupq_n_f32(b2), vb3 = vdupq_n_f32(b3);

        for (uint32_t oy = y0; oy < y1; oy++) {
            const int32_t iy0 = (int32_t)(oy * j->sh) - (int32_t)j->ph;
            float *yor0 = j->out_nchw + (size_t)(co0 + 0u) * sp_out + (size_t)oy * j->W_out;
            float *yor1 = j->out_nchw + (size_t)(co0 + 1u) * sp_out + (size_t)oy * j->W_out;
            float *yor2 = j->out_nchw + (size_t)(co0 + 2u) * sp_out + (size_t)oy * j->W_out;
            float *yor3 = j->out_nchw + (size_t)(co0 + 3u) * sp_out + (size_t)oy * j->W_out;
            const float *rr0 = j->res_add_opt ? (j->res_add_opt + (size_t)(co0 + 0u) * sp_out + (size_t)oy * j->W_out) : NULL;
            const float *rr1 = j->res_add_opt ? (j->res_add_opt + (size_t)(co0 + 1u) * sp_out + (size_t)oy * j->W_out) : NULL;
            const float *rr2 = j->res_add_opt ? (j->res_add_opt + (size_t)(co0 + 2u) * sp_out + (size_t)oy * j->W_out) : NULL;
            const float *rr3 = j->res_add_opt ? (j->res_add_opt + (size_t)(co0 + 3u) * sp_out + (size_t)oy * j->W_out) : NULL;

            /* Left edge ox = 0 */
            {
                float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
                for (uint32_t ci = 0u; ci < j->C_in; ci++) {
                    const float *xc = j->in_nchw + (size_t)ci * sp_in;
                    const size_t ck = (size_t)ci * 9u;
                    for (int ky = 0; ky < 3; ky++) {
                        const int32_t iy = iy0 + ky;
                        if (iy < 0 || (uint32_t)iy >= j->H_in) continue;
                        const float *xr = xc + (size_t)iy * j->W_in;
                        const float x0 = xr[0];
                        const size_t kw = ck + (size_t)ky * 3u;
                        a0 += x0 * w0[kw + 1u];
                        a1 += x0 * w1[kw + 1u];
                        a2 += x0 * w2[kw + 1u];
                        a3 += x0 * w3[kw + 1u];
                        if (1u < j->W_in) {
                            const float x1 = xr[1];
                            a0 += x1 * w0[kw + 2u];
                            a1 += x1 * w1[kw + 2u];
                            a2 += x1 * w2[kw + 2u];
                            a3 += x1 * w3[kw + 2u];
                        }
                    }
                }
                if (rr0) { a0 += rr0[0]; a1 += rr1[0]; a2 += rr2[0]; a3 += rr3[0]; }
                yor0[0] = apply_act_scalar(a0, j->act, j->act_p0, j->act_p1);
                yor1[0] = apply_act_scalar(a1, j->act, j->act_p0, j->act_p1);
                yor2[0] = apply_act_scalar(a2, j->act, j->act_p0, j->act_p1);
                yor3[0] = apply_act_scalar(a3, j->act, j->act_p0, j->act_p1);
            }

            uint32_t ox = 1u;
            for (; ox + 4u <= j->W_out && (ox + 3u) * 2u + 2u < j->W_in; ox += 4u) {
                const uint32_t ix = ox * 2u;
                float32x4_t a0 = vb0, a1 = vb1, a2 = vb2, a3 = vb3;
                for (uint32_t ci = 0u; ci < j->C_in; ci++) {
                    const float *xc = j->in_nchw + (size_t)ci * sp_in;
                    const size_t ck = (size_t)ci * 9u;
                    for (int ky = 0; ky < 3; ky++) {
                        const int32_t iy = iy0 + ky;
                        if (iy < 0 || (uint32_t)iy >= j->H_in) continue;
                        const float *xr = xc + (size_t)iy * j->W_in;
                        const float32x4x2_t d0 = vld2q_f32(xr + ix - 1u);
                        const float32x4x2_t d1 = vld2q_f32(xr + ix + 1u);
                        const float32x4_t x0 = d0.val[0], x1 = d0.val[1], x2 = d1.val[0];
                        const size_t kw = ck + (size_t)ky * 3u;
                        a0 = vfmaq_f32(a0, x0, vdupq_n_f32(w0[kw + 0u]));
                        a0 = vfmaq_f32(a0, x1, vdupq_n_f32(w0[kw + 1u]));
                        a0 = vfmaq_f32(a0, x2, vdupq_n_f32(w0[kw + 2u]));
                        a1 = vfmaq_f32(a1, x0, vdupq_n_f32(w1[kw + 0u]));
                        a1 = vfmaq_f32(a1, x1, vdupq_n_f32(w1[kw + 1u]));
                        a1 = vfmaq_f32(a1, x2, vdupq_n_f32(w1[kw + 2u]));
                        a2 = vfmaq_f32(a2, x0, vdupq_n_f32(w2[kw + 0u]));
                        a2 = vfmaq_f32(a2, x1, vdupq_n_f32(w2[kw + 1u]));
                        a2 = vfmaq_f32(a2, x2, vdupq_n_f32(w2[kw + 2u]));
                        a3 = vfmaq_f32(a3, x0, vdupq_n_f32(w3[kw + 0u]));
                        a3 = vfmaq_f32(a3, x1, vdupq_n_f32(w3[kw + 1u]));
                        a3 = vfmaq_f32(a3, x2, vdupq_n_f32(w3[kw + 2u]));
                    }
                }
                if (rr0) {
                    a0 = vaddq_f32(a0, vld1q_f32(rr0 + ox));
                    a1 = vaddq_f32(a1, vld1q_f32(rr1 + ox));
                    a2 = vaddq_f32(a2, vld1q_f32(rr2 + ox));
                    a3 = vaddq_f32(a3, vld1q_f32(rr3 + ox));
                }
                if (j->act != Q4_OCR_ACT_NONE) {
                    a0 = apply_act_f32x4(a0, j->act, j->act_p0, j->act_p1);
                    a1 = apply_act_f32x4(a1, j->act, j->act_p0, j->act_p1);
                    a2 = apply_act_f32x4(a2, j->act, j->act_p0, j->act_p1);
                    a3 = apply_act_f32x4(a3, j->act, j->act_p0, j->act_p1);
                }
                vst1q_f32(yor0 + ox, a0);
                vst1q_f32(yor1 + ox, a1);
                vst1q_f32(yor2 + ox, a2);
                vst1q_f32(yor3 + ox, a3);
            }
            for (; ox < j->W_out; ox++) {
                const int32_t ix0 = (int32_t)(ox * 2u) - 1;
                float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
                for (uint32_t ci = 0u; ci < j->C_in; ci++) {
                    const float *xc = j->in_nchw + (size_t)ci * sp_in;
                    const size_t ck = (size_t)ci * 9u;
                    for (int ky = 0; ky < 3; ky++) {
                        const int32_t iy = iy0 + ky;
                        if (iy < 0 || (uint32_t)iy >= j->H_in) continue;
                        const float *xr = xc + (size_t)iy * j->W_in;
                        const size_t kw = ck + (size_t)ky * 3u;
                        for (int kx = 0; kx < 3; kx++) {
                            const int32_t ix = ix0 + kx;
                            if (ix >= 0 && (uint32_t)ix < j->W_in) {
                                const float xv = xr[ix];
                                a0 += xv * w0[kw + (size_t)kx];
                                a1 += xv * w1[kw + (size_t)kx];
                                a2 += xv * w2[kw + (size_t)kx];
                                a3 += xv * w3[kw + (size_t)kx];
                            }
                        }
                    }
                }
                if (rr0) { a0 += rr0[ox]; a1 += rr1[ox]; a2 += rr2[ox]; a3 += rr3[ox]; }
                yor0[ox] = apply_act_scalar(a0, j->act, j->act_p0, j->act_p1);
                yor1[ox] = apply_act_scalar(a1, j->act, j->act_p0, j->act_p1);
                yor2[ox] = apply_act_scalar(a2, j->act, j->act_p0, j->act_p1);
                yor3[ox] = apply_act_scalar(a3, j->act, j->act_p0, j->act_p1);
            }
        }
        return;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if ((j->x86_caps & OCR_X86_CAP_AVX2) != 0u && j->W_out >= 10u) {
            for (uint32_t oy = y0; oy < y1; oy++) {
                const int32_t iy0 = (int32_t)(oy * j->sh) - (int32_t)j->ph;
                ocr_f32_3x3_4ch_s2_row_avx2(j, co0, oy, iy0);
            }
            return;
        }
#endif
    }

    for (uint32_t co = co0; co < co1; co++) {
        const float *wc  = j->w_f32 + (size_t)co * j->C_in * 9u;
        const float  bc  = j->bias_opt ? j->bias_opt[co] : 0.0f;
        float       *yo  = j->out_nchw + (size_t)co * sp_out;
        const float *res = j->res_add_opt ? (j->res_add_opt + (size_t)co * sp_out) : NULL;

        for (uint32_t oy = y0; oy < y1; oy++) {
            const int32_t iy0  = (int32_t)(oy * j->sh) - (int32_t)j->ph;
            float       *yorow = yo + (size_t)oy * j->W_out;
            const float *rrow  = res ? (res + (size_t)oy * j->W_out) : NULL;

            for (uint32_t ox = 0u; ox < j->W_out; ox++) {
                const int32_t ix0 = (int32_t)(ox * j->sw) - (int32_t)j->pw;
                float acc = bc;
                for (uint32_t ci = 0u; ci < j->C_in; ci++) {
                    const float *xc = j->in_nchw + (size_t)ci * sp_in;
                    const float *wk = wc + (size_t)ci * 9u;
                    for (int ky = 0; ky < 3; ky++) {
                        const int32_t iy = iy0 + ky;
                        if (iy < 0 || (uint32_t)iy >= j->H_in) continue;
                        const float *xr = xc + (size_t)iy * j->W_in;
                        for (int kx = 0; kx < 3; kx++) {
                            const int32_t ix = ix0 + kx;
                            if (ix >= 0 && (uint32_t)ix < j->W_in) acc += xr[ix] * wk[ky * 3 + kx];
                        }
                    }
                }
                if (rrow) acc += rrow[ox];
                yorow[ox] = apply_act_scalar(acc, j->act, j->act_p0, j->act_p1);
            }
        }
    }
}

/* General fallback im2col for unusual grouped / large-kernel FP32 convs */
static void im2col_rows_nchw(const float *in_nchw,
                             uint32_t C_g, uint32_t H_in, uint32_t W_in,
                             uint32_t H_out, uint32_t W_out,
                             uint32_t kH, uint32_t kW,
                             uint32_t sh, uint32_t sw,
                             uint32_t ph, uint32_t pw,
                             uint32_t p0, uint32_t p1,
                             float *col_mk) {
    (void)H_out;
    const size_t K     = (size_t)C_g * (size_t)kH * (size_t)kW;
    const size_t sp_in = (size_t)H_in * W_in;
    for (uint32_t p = p0; p < p1; p++) {
        const uint32_t oy  = p / W_out;
        const uint32_t ox  = p % W_out;
        const int32_t  iy0 = (int32_t)(oy * sh) - (int32_t)ph;
        const int32_t  ix0 = (int32_t)(ox * sw) - (int32_t)pw;
        float         *dst = col_mk + (size_t)(p - p0) * K;
        for (uint32_t c = 0u; c < C_g; c++) {
            const float *xc = in_nchw + (size_t)c * sp_in;
            for (uint32_t ky = 0u; ky < kH; ky++) {
                const int32_t iy = iy0 + (int32_t)ky;
                if (iy < 0 || (uint32_t)iy >= H_in) {
                    for (uint32_t kx = 0u; kx < kW; kx++) *dst++ = 0.0f;
                    continue;
                }
                const float *xr = xc + (size_t)iy * W_in;
                for (uint32_t kx = 0u; kx < kW; kx++) {
                    const int32_t ix = ix0 + (int32_t)kx;
                    *dst++ = (ix >= 0 && (uint32_t)ix < W_in) ? xr[ix] : 0.0f;
                }
            }
        }
    }
}

int q4_ocr_conv2d_ex(q4_ocr_tpool_t *pool,
                     q4_ocr_backend_t backend,
                     const float *in_nchw,
                     uint32_t C_in, uint32_t H_in, uint32_t W_in,
                     const void *w_data, bool w_is_q8,
                     const int8_t *w_packed_opt,
                     const float *w_scales_opt,
                     const float *w_scales_pad_opt,
                     const float *bias_opt,
                     uint32_t C_out, uint32_t kH, uint32_t kW,
                     uint32_t stride_h, uint32_t stride_w,
                     uint32_t pad_h, uint32_t pad_w,
                     uint32_t groups,
                     q4_ocr_act_t act, float act_p0, float act_p1,
                     const float *res_add_opt,
                     float *out_nchw,
                     uint32_t *out_H, uint32_t *out_W) {
    if (!in_nchw || (!w_data && !w_packed_opt) || !out_nchw || C_in == 0u || C_out == 0u ||
        H_in == 0u || W_in == 0u || kH == 0u || kW == 0u ||
        stride_h == 0u || stride_w == 0u || groups == 0u ||
        (C_in % groups) != 0u || (C_out % groups) != 0u) {
        return Q4_OCR_ERR_ARG;
    }
    if (w_is_q8 && !w_scales_opt) return Q4_OCR_ERR_ARG;
    if ((uint64_t)H_in + 2ULL * (uint64_t)pad_h < (uint64_t)kH ||
        (uint64_t)W_in + 2ULL * (uint64_t)pad_w < (uint64_t)kW) {
        return Q4_OCR_ERR_ARG;
    }

    const uint64_t k_hw64 = (uint64_t)kH * (uint64_t)kW;
    if (k_hw64 == 0ULL || k_hw64 > (uint64_t)UINT32_MAX) {
        return Q4_OCR_ERR_ARG;
    }

    const uint64_t h_out64 = ((uint64_t)H_in + 2ULL * (uint64_t)pad_h - (uint64_t)kH) / (uint64_t)stride_h + 1ULL;
    const uint64_t w_out64 = ((uint64_t)W_in + 2ULL * (uint64_t)pad_w - (uint64_t)kW) / (uint64_t)stride_w + 1ULL;
    if (h_out64 == 0ULL || w_out64 == 0ULL ||
        h_out64 > (uint64_t)UINT32_MAX || w_out64 > (uint64_t)UINT32_MAX ||
        h_out64 * w_out64 > (uint64_t)UINT32_MAX) {
        return Q4_OCR_ERR_ARG;
    }
    const uint32_t H_out  = (uint32_t)h_out64;
    const uint32_t W_out  = (uint32_t)w_out64;
    const uint32_t sp_out = H_out * W_out;
    if (sp_out == 0u) return Q4_OCR_ERR_ARG;
    if (out_H) *out_H = H_out;
    if (out_W) *out_W = W_out;

    const q4_ocr_backend_t req_backend = backend;
    backend = ocr_clamp_backend(backend);
    if (backend != req_backend) {
        w_packed_opt = NULL;
    }

    /* Path 1: Depthwise Conv2d (all 14 DBNet DW Convs) */
    if (groups == C_in && C_in == C_out) {
        if (!w_data) return Q4_OCR_ERR_ARG;
        const uint32_t y_blk    = (H_out >= 32u) ? 16u : H_out;
        const uint32_t y_groups = (H_out + y_blk - 1u) / y_blk;
        ocr_dw_conv2d_job_t dj = {
            in_nchw, w_data, w_is_q8, w_scales_opt, bias_opt, res_add_opt, out_nchw,
            C_in, H_in, W_in, H_out, W_out, kH, kW, stride_h, stride_w, pad_h, pad_w,
            act, act_p0, act_p1, y_blk, y_groups
        };
        q4_ocr_tpool_run_dyn(pool, C_in * y_groups, ocr_dw_conv2d_dyn_worker, &dj);
        return Q4_OCR_OK;
    }

    /* Path 2: Fused L1D-Resident Q8 Standard Conv2d (all 23 DBNet Q8 + 7 Reader Stem Q8!) */
    if (w_is_q8 && groups == 1u) {
        if (!w_data && (backend == Q4_OCR_BACKEND_SCALAR || !w_packed_opt)) {
            return Q4_OCR_ERR_ARG;
        }
        if ((uint64_t)C_in > (uint64_t)UINT32_MAX / k_hw64) return Q4_OCR_ERR_ARG;
        const uint32_t K = (uint32_t)((uint64_t)C_in * k_hw64);
        if (K == 0u || K > UINT32_MAX - 7u) return Q4_OCR_ERR_ARG;
        uint32_t k_pad = K;
        if (backend == Q4_OCR_BACKEND_ARM64_I8MM)      k_pad = (K + 7u) & ~7u;
        else if (backend == Q4_OCR_BACKEND_ARM64_SDOT) k_pad = (K + 3u) & ~3u;

        /* 32..64 pixels per task gives 50..1000 dynamic tasks across 8 heterogeneous cores */
        uint32_t p_chunk = (sp_out >= 2048u) ? 64u : 32u;
        if (sp_out < 256u) p_chunk = 16u;
        const uint32_t n_tasks = (sp_out + p_chunk - 1u) / p_chunk;

        _Atomic int worker_err;
        atomic_init(&worker_err, Q4_OCR_OK);
        uint32_t xcaps = 0u;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        xcaps = ocr_get_x86_caps();
#endif
        ocr_q8_conv2d_job_t qj = {
            backend, in_nchw, (const int8_t *)w_data, w_packed_opt,
            w_scales_opt, w_scales_pad_opt, bias_opt, res_add_opt, out_nchw,
            C_in, H_in, W_in, C_out, H_out, W_out, sp_out,
            kH, kW, stride_h, stride_w, pad_h, pad_w,
            K, k_pad, act, act_p0, act_p1, p_chunk, xcaps, &worker_err
        };
#if defined(__aarch64__)
        const q4_ocr_dyn_fn conv_fn =
            (backend == Q4_OCR_BACKEND_ARM64_I8MM || backend == Q4_OCR_BACKEND_ARM64_SDOT)
            ? ocr_q8_conv2d_asm_worker
            : ocr_q8_conv2d_fallback_worker;
#else
        const q4_ocr_dyn_fn conv_fn = ocr_q8_conv2d_fallback_worker;
#endif
        q4_ocr_tpool_run_dyn(pool, n_tasks, conv_fn, &qj);
        return atomic_load_explicit(&worker_err, memory_order_acquire);
    }

    if (!w_data) return Q4_OCR_ERR_ARG;

    /* Path 3: Direct NCHW-Native NEON FP32 1x1 Conv2d (24 of 25 DBNet FP32 Convs!) */
    if (!w_is_q8 && groups == 1u && kH == 1u && kW == 1u &&
        stride_h == 1u && stride_w == 1u && pad_h == 0u && pad_w == 0u) {
        const uint32_t p_chunk = (sp_out >= 1024u) ? 128u : 64u;
        const uint32_t n_tasks = (sp_out + p_chunk - 1u) / p_chunk;
        ocr_f32_1x1_job_t fj = {
            in_nchw, (const float *)w_data, bias_opt, res_add_opt, out_nchw,
            C_in, C_out, sp_out, act, act_p0, act_p1, p_chunk
        };
        q4_ocr_tpool_run_dyn(pool, n_tasks, ocr_f32_1x1_dyn_worker, &fj);
        return Q4_OCR_OK;
    }

    /* Path 4: Direct Multi-Threaded 4-Channel Tiled NEON/AVX2 FP32 3x3 Conv2d (stem.0 & DBNet op[0]) */
    if (!w_is_q8 && groups == 1u && kH == 3u && kW == 3u && C_in <= 4u) {
        const uint32_t c_groups = (C_out + 3u) / 4u;
        const uint32_t y_blk    = (H_out >= 32u) ? 16u : H_out;
        const uint32_t y_groups = (H_out + y_blk - 1u) / y_blk;
        uint32_t xcaps = 0u;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        xcaps = ocr_get_x86_caps();
#endif
        ocr_f32_3x3_job_t f3 = {
            in_nchw, (const float *)w_data, bias_opt, res_add_opt, out_nchw,
            C_in, H_in, W_in, C_out, H_out, W_out,
            stride_h, stride_w, pad_h, pad_w, act, act_p0, act_p1,
            y_blk, y_groups, xcaps
        };
        q4_ocr_tpool_run_dyn(pool, c_groups * y_groups, ocr_f32_3x3_dyn_worker, &f3);
        return Q4_OCR_OK;
    }

    /* Path 5: General fallback (grouped or large-kernel) */
    const uint32_t C_in_g  = C_in / groups;
    const uint32_t C_out_g = C_out / groups;
    if (C_in_g == 0u || C_out_g == 0u ||
        (uint64_t)C_in_g > (uint64_t)UINT32_MAX / k_hw64) {
        return Q4_OCR_ERR_ARG;
    }
    const uint32_t K       = (uint32_t)((uint64_t)C_in_g * k_hw64);
    const size_t   sp_in   = (size_t)H_in * W_in;
    if (K == 0u) return Q4_OCR_ERR_ARG;

    uint32_t tile_m = (uint32_t)((1024u * 1024u) / K);
    if (tile_m < 64u)    tile_m = 64u;
    if (tile_m > 1024u)  tile_m = 1024u;
    if (tile_m > sp_out) tile_m = sp_out;
    tile_m = (tile_m + 7u) & ~7u;
    if (tile_m > sp_out) tile_m = sp_out;
    if (tile_m == 0u)    tile_m = 1u;

    if ((size_t)tile_m > SIZE_MAX / (size_t)K / sizeof(float) ||
        (size_t)tile_m > SIZE_MAX / (size_t)C_out_g / sizeof(float)) {
        return Q4_OCR_ERR_OOM;
    }

    float *col_buf = (float *)malloc((size_t)tile_m * (size_t)K * sizeof(float));
    float *out_tmp = (float *)malloc((size_t)tile_m * (size_t)C_out_g * sizeof(float));
    if (!col_buf || !out_tmp) { free(col_buf); free(out_tmp); return Q4_OCR_ERR_OOM; }

    int rc = Q4_OCR_OK;
    for (uint32_t g = 0u; g < groups && rc == Q4_OCR_OK; g++) {
        const float *in_g   = in_nchw + (size_t)g * C_in_g * sp_in;
        float       *out_g  = out_nchw + (size_t)g * C_out_g * sp_out;
        const float *res_g  = res_add_opt ? (res_add_opt + (size_t)g * C_out_g * sp_out) : NULL;
        const float *bias_g = bias_opt ? (bias_opt + (size_t)g * C_out_g) : NULL;
        const float *sc_g   = w_scales_opt ? (w_scales_opt + (size_t)g * C_out_g) : NULL;
        const size_t w_off  = (size_t)g * C_out_g * K;

        for (uint32_t p0 = 0u; p0 < sp_out; p0 += tile_m) {
            const uint32_t pm = (p0 + tile_m <= sp_out) ? tile_m : (sp_out - p0);
            im2col_rows_nchw(in_g, C_in_g, H_in, W_in, H_out, W_out,
                             kH, kW, stride_h, stride_w, pad_h, pad_w,
                             p0, p0 + pm, col_buf);
            if (w_is_q8) {
                rc = q4_ocr_gemm_i8_f32(pool, backend, col_buf,
                                        (const int8_t *)w_data + w_off, sc_g, bias_g,
                                        out_tmp, pm, C_out_g, K, C_out_g);
                if (rc != Q4_OCR_OK) break;
            } else {
                q4_ocr_gemm_f32(pool, col_buf, (const float *)w_data + w_off, bias_g,
                                out_tmp, pm, C_out_g, K, C_out_g);
            }
            for (uint32_t c = 0u; c < C_out_g; c++) {
                float *dst = out_g + (size_t)c * sp_out + p0;
                const float *rs = res_g ? (res_g + (size_t)c * sp_out + p0) : NULL;
                for (uint32_t i = 0u; i < pm; i++) {
                    float v = out_tmp[(size_t)i * C_out_g + c];
                    if (rs) v += rs[i];
                    dst[i] = apply_act_scalar(v, act, act_p0, act_p1);
                }
            }
        }
    }
    free(col_buf);
    free(out_tmp);
    return rc;
}

int q4_ocr_conv2d(q4_ocr_tpool_t *pool,
                  q4_ocr_backend_t backend,
                  const float *in_nchw,
                  uint32_t C_in, uint32_t H_in, uint32_t W_in,
                  const void *w_data, bool w_is_q8,
                  const float *w_scales_opt,
                  const float *bias_opt,
                  uint32_t C_out, uint32_t kH, uint32_t kW,
                  uint32_t stride_h, uint32_t stride_w,
                  uint32_t pad_h, uint32_t pad_w,
                  uint32_t groups,
                  float *out_nchw,
                  uint32_t *out_H, uint32_t *out_W) {
    return q4_ocr_conv2d_ex(pool, backend, in_nchw, C_in, H_in, W_in,
                            w_data, w_is_q8, NULL, w_scales_opt, NULL, bias_opt,
                            C_out, kH, kW, stride_h, stride_w, pad_h, pad_w, groups,
                            Q4_OCR_ACT_NONE, 0.0f, 0.0f, NULL, out_nchw, out_H, out_W);
}

/* --- Multi-Threaded NEON ConvTranspose2d (fast k=2 s=2 p=0 for DBNet op[100..101]) --- */

typedef struct ocr_convt_2x2_job {
    const float  *in_nchw;
    const float  *w_f32;       /* [C_in, C_out, 2, 2] */
    const float  *bias_opt;
    float        *out_nchw;
    uint32_t      C_in, H_in, W_in, C_out, H_out, W_out;
    q4_ocr_act_t  act;
    float         act_p0, act_p1;
    uint32_t      y_blk;
    uint32_t      y_groups;
    _Atomic int  *err;
} ocr_convt_2x2_job_t;

static void ocr_convt_2x2_dyn_worker(void *arg, uint32_t task_idx) {
    const ocr_convt_2x2_job_t *j = (const ocr_convt_2x2_job_t *)arg;
    if (atomic_load_explicit(j->err, memory_order_relaxed) != Q4_OCR_OK) return;
    const uint32_t co = task_idx / j->y_groups;
    const uint32_t yg = task_idx % j->y_groups;
    const uint32_t y0 = yg * j->y_blk;
    uint32_t       y1 = y0 + j->y_blk;
    if (y1 > j->H_in) y1 = j->H_in;

    const size_t sp_in  = (size_t)j->H_in * j->W_in;
    const size_t sp_out = (size_t)j->H_out * j->W_out;
    const float  bc     = j->bias_opt ? j->bias_opt[co] : 0.0f;
    float       *yo     = j->out_nchw + (size_t)co * sp_out;

    /* Extract small [C_in * 4] weights for this co into L1D */
    float w00[64], w01[64], w10[64], w11[64];
    float *pw00 = w00, *pw01 = w01, *pw10 = w10, *pw11 = w11;
    float *heap_w = NULL;
    if (j->C_in > 64u) {
        heap_w = (float *)malloc((size_t)j->C_in * 4u * sizeof(float));
        if (!heap_w) {
            atomic_store_explicit(j->err, Q4_OCR_ERR_OOM, memory_order_relaxed);
            return;
        }
        pw00 = heap_w; pw01 = heap_w + j->C_in;
        pw10 = heap_w + 2u * j->C_in; pw11 = heap_w + 3u * j->C_in;
    }
    for (uint32_t ci = 0u; ci < j->C_in; ci++) {
        const size_t wb = ((size_t)ci * j->C_out + co) * 4u;
        pw00[ci] = j->w_f32[wb + 0u];
        pw01[ci] = j->w_f32[wb + 1u];
        pw10[ci] = j->w_f32[wb + 2u];
        pw11[ci] = j->w_f32[wb + 3u];
    }

    for (uint32_t iy = y0; iy < y1; iy++) {
        float *row0 = yo + (size_t)(iy * 2u + 0u) * j->W_out;
        float *row1 = yo + (size_t)(iy * 2u + 1u) * j->W_out;
        uint32_t ix = 0u;
#if defined(__aarch64__)
        const float32x4_t vb = vdupq_n_f32(bc);
        for (; ix + 4u <= j->W_in; ix += 4u) {
            float32x4_t a00 = vb, a01 = vb, a10 = vb, a11 = vb;
            const size_t in_off = (size_t)iy * j->W_in + ix;
            for (uint32_t ci = 0u; ci < j->C_in; ci++) {
                const float32x4_t xv = vld1q_f32(j->in_nchw + (size_t)ci * sp_in + in_off);
                a00 = vfmaq_f32(a00, xv, vdupq_n_f32(pw00[ci]));
                a01 = vfmaq_f32(a01, xv, vdupq_n_f32(pw01[ci]));
                a10 = vfmaq_f32(a10, xv, vdupq_n_f32(pw10[ci]));
                a11 = vfmaq_f32(a11, xv, vdupq_n_f32(pw11[ci]));
            }
            if (j->act != Q4_OCR_ACT_NONE) {
                a00 = apply_act_f32x4(a00, j->act, j->act_p0, j->act_p1);
                a01 = apply_act_f32x4(a01, j->act, j->act_p0, j->act_p1);
                a10 = apply_act_f32x4(a10, j->act, j->act_p0, j->act_p1);
                a11 = apply_act_f32x4(a11, j->act, j->act_p0, j->act_p1);
            }
            float32x4x2_t p0 = { { a00, a01 } };
            float32x4x2_t p1 = { { a10, a11 } };
            vst2q_f32(row0 + ix * 2u, p0);
            vst2q_f32(row1 + ix * 2u, p1);
        }
#endif
        for (; ix < j->W_in; ix++) {
            float s00 = bc, s01 = bc, s10 = bc, s11 = bc;
            const size_t in_off = (size_t)iy * j->W_in + ix;
            for (uint32_t ci = 0u; ci < j->C_in; ci++) {
                const float xv = j->in_nchw[(size_t)ci * sp_in + in_off];
                s00 += xv * pw00[ci]; s01 += xv * pw01[ci];
                s10 += xv * pw10[ci]; s11 += xv * pw11[ci];
            }
            row0[ix * 2u + 0u] = apply_act_scalar(s00, j->act, j->act_p0, j->act_p1);
            row0[ix * 2u + 1u] = apply_act_scalar(s01, j->act, j->act_p0, j->act_p1);
            row1[ix * 2u + 0u] = apply_act_scalar(s10, j->act, j->act_p0, j->act_p1);
            row1[ix * 2u + 1u] = apply_act_scalar(s11, j->act, j->act_p0, j->act_p1);
        }
    }
    free(heap_w);
}

int q4_ocr_conv_transpose2d_ex(q4_ocr_tpool_t *pool,
                               const float *in_nchw,
                               uint32_t C_in, uint32_t H_in, uint32_t W_in,
                               const void *w_data, bool w_is_q8,
                               const float *w_scales_opt,
                               const float *bias_opt,
                               uint32_t C_out, uint32_t kH, uint32_t kW,
                               uint32_t stride_h, uint32_t stride_w,
                               uint32_t pad_h, uint32_t pad_w,
                               q4_ocr_act_t act, float act_p0, float act_p1,
                               float *out_nchw,
                               uint32_t *out_H, uint32_t *out_W) {
    if (!in_nchw || !w_data || !out_nchw ||
        C_in == 0u || C_out == 0u || H_in == 0u || W_in == 0u ||
        kH == 0u || kW == 0u || stride_h == 0u || stride_w == 0u) {
        return Q4_OCR_ERR_ARG;
    }
    if (w_is_q8 && !w_scales_opt) return Q4_OCR_ERR_ARG;

    const uint64_t h_num = (uint64_t)(H_in - 1u) * (uint64_t)stride_h + (uint64_t)kH;
    const uint64_t w_num = (uint64_t)(W_in - 1u) * (uint64_t)stride_w + (uint64_t)kW;
    if (h_num <= 2ULL * (uint64_t)pad_h || w_num <= 2ULL * (uint64_t)pad_w) {
        return Q4_OCR_ERR_ARG;
    }
    const uint64_t h_out64 = h_num - 2ULL * (uint64_t)pad_h;
    const uint64_t w_out64 = w_num - 2ULL * (uint64_t)pad_w;
    if (h_out64 > (uint64_t)UINT32_MAX || w_out64 > (uint64_t)UINT32_MAX) {
        return Q4_OCR_ERR_ARG;
    }
    const uint32_t H_out = (uint32_t)h_out64;
    const uint32_t W_out = (uint32_t)w_out64;
    if (out_H) *out_H = H_out;
    if (out_W) *out_W = W_out;

    if (!w_is_q8 && kH == 2u && kW == 2u && stride_h == 2u && stride_w == 2u && pad_h == 0u && pad_w == 0u) {
        const uint32_t y_blk    = (H_in >= 32u) ? 16u : H_in;
        const uint32_t y_groups = (H_in + y_blk - 1u) / y_blk;
        _Atomic int worker_err;
        atomic_init(&worker_err, Q4_OCR_OK);
        ocr_convt_2x2_job_t cj = {
            in_nchw, (const float *)w_data, bias_opt, out_nchw,
            C_in, H_in, W_in, C_out, H_out, W_out,
            act, act_p0, act_p1, y_blk, y_groups, &worker_err
        };
        q4_ocr_tpool_run_dyn(pool, C_out * y_groups, ocr_convt_2x2_dyn_worker, &cj);
        return atomic_load_explicit(&worker_err, memory_order_acquire);
    }

    const size_t sp_in  = (size_t)H_in * W_in;
    const size_t sp_out = (size_t)H_out * W_out;
    for (uint32_t co = 0u; co < C_out; co++) {
        const float b = bias_opt ? bias_opt[co] : 0.0f;
        float *dst = out_nchw + (size_t)co * sp_out;
        for (size_t i = 0u; i < sp_out; i++) dst[i] = b;
    }
    for (uint32_t ci = 0u; ci < C_in; ci++) {
        const float *xin = in_nchw + (size_t)ci * sp_in;
        for (uint32_t co = 0u; co < C_out; co++) {
            float *yo = out_nchw + (size_t)co * sp_out;
            const size_t wbase = ((size_t)ci * C_out + co) * kH * kW;
            const float  sc    = w_is_q8 ? w_scales_opt[ci] : 1.0f;
            for (uint32_t iy = 0u; iy < H_in; iy++) {
                for (uint32_t ix = 0u; ix < W_in; ix++) {
                    const float xv = xin[(size_t)iy * W_in + ix];
                    for (uint32_t ky = 0u; ky < kH; ky++) {
                        const int32_t oy = (int32_t)(iy * stride_h + ky) - (int32_t)pad_h;
                        if (oy < 0 || (uint32_t)oy >= H_out) continue;
                        for (uint32_t kx = 0u; kx < kW; kx++) {
                            const int32_t ox = (int32_t)(ix * stride_w + kx) - (int32_t)pad_w;
                            if (ox < 0 || (uint32_t)ox >= W_out) continue;
                            const size_t wi = wbase + (size_t)ky * kW + kx;
                            const float  wv = w_is_q8 ? ((float)((const int8_t *)w_data)[wi] * sc)
                                                      : ((const float *)w_data)[wi];
                            yo[(size_t)oy * W_out + (uint32_t)ox] += xv * wv;
                        }
                    }
                }
            }
        }
    }
    if (act != Q4_OCR_ACT_NONE) {
        q4_ocr_apply_act_par(pool, out_nchw, (size_t)C_out * sp_out, act, act_p0, act_p1);
    }
    return Q4_OCR_OK;
}

int q4_ocr_conv_transpose2d(const float *in_nchw,
                            uint32_t C_in, uint32_t H_in, uint32_t W_in,
                            const void *w_data, bool w_is_q8,
                            const float *w_scales_opt,
                            const float *bias_opt,
                            uint32_t C_out, uint32_t kH, uint32_t kW,
                            uint32_t stride_h, uint32_t stride_w,
                            uint32_t pad_h, uint32_t pad_w,
                            float *out_nchw,
                            uint32_t *out_H, uint32_t *out_W) {
    return q4_ocr_conv_transpose2d_ex(NULL, in_nchw, C_in, H_in, W_in,
                                      w_data, w_is_q8, w_scales_opt, bias_opt,
                                      C_out, kH, kW, stride_h, stride_w, pad_h, pad_w,
                                      Q4_OCR_ACT_NONE, 0.0f, 0.0f, out_nchw, out_H, out_W);
}

/* =========================================================================
 * 7. Vectorized Multi-Threaded DW Conv1d(k=9), LayerNorm, Softmax, GAP, Resize
 * ========================================================================= */

typedef struct ocr_dw1d_job {
    const float *x_tc, *w_9c, *b_c;
    float       *y_tc;
    uint32_t     T, C;
} ocr_dw1d_job_t;

static void ocr_dw1d_worker(void *arg, uint32_t tid, uint32_t nt) {
    const ocr_dw1d_job_t *j = (const ocr_dw1d_job_t *)arg;
    const uint32_t t0 = (uint32_t)(((uint64_t)j->T * tid) / nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)j->T * (tid + 1u)) / nt);
    const uint32_t C  = j->C;

    for (uint32_t t = t0; t < t1; t++) {
        float       *yo = j->y_tc + (size_t)t * C;
        const float *xc = j->x_tc + (size_t)t * C;
        uint32_t c = 0u;
#if defined(__aarch64__)
        for (; c + 4u <= C; c += 4u) {
            float32x4_t acc = vld1q_f32(xc + c);
            if (j->b_c) acc = vaddq_f32(acc, vld1q_f32(j->b_c + c));
            for (int32_t k = 0; k < 9; k++) {
                const int32_t st = (int32_t)t + k - 4;
                if (st >= 0 && (uint32_t)st < j->T) {
                    acc = vfmaq_f32(acc, vld1q_f32(j->w_9c + (size_t)k * C + c),
                                    vld1q_f32(j->x_tc + (size_t)st * C + c));
                }
            }
            vst1q_f32(yo + c, acc);
        }
#endif
        for (; c < C; c++) {
            float acc = xc[c] + (j->b_c ? j->b_c[c] : 0.0f);
            for (int32_t k = 0; k < 9; k++) {
                const int32_t st = (int32_t)t + k - 4;
                if (st >= 0 && (uint32_t)st < j->T) {
                    acc += j->w_9c[(size_t)k * C + c] * j->x_tc[(size_t)st * C + c];
                }
            }
            yo[c] = acc;
        }
    }
}

void q4_ocr_dw_conv1d_k9_add_fast(q4_ocr_tpool_t *pool,
                                  const float *x_tc,
                                  const float *w_9c,
                                  const float *b_c,
                                  float *y_tc,
                                  uint32_t T,
                                  uint32_t C) {
    if (!x_tc || !w_9c || !y_tc || T == 0u || C == 0u) return;
    ocr_dw1d_job_t dj = { x_tc, w_9c, b_c, y_tc, T, C };
    if (pool && T >= 32u) q4_ocr_tpool_run(pool, T, ocr_dw1d_worker, &dj);
    else ocr_dw1d_worker(&dj, 0u, 1u);
}

void q4_ocr_dw_conv1d_k9_add(const float *x_tc,
                             const float *w_c9,
                             const float *b_c,
                             float *y_tc,
                             uint32_t T,
                             uint32_t C) {
    for (uint32_t t = 0u; t < T; t++) {
        float *yo = y_tc + (size_t)t * C;
        const float *xc = x_tc + (size_t)t * C;
        for (uint32_t c = 0u; c < C; c++) {
            float acc = xc[c] + (b_c ? b_c[c] : 0.0f);
            const float *wc = w_c9 + (size_t)c * 9u;
            for (int32_t k = 0; k < 9; k++) {
                const int32_t src_t = (int32_t)t + k - 4;
                if (src_t >= 0 && (uint32_t)src_t < T) {
                    acc += wc[k] * x_tc[(size_t)src_t * C + c];
                }
            }
            yo[c] = acc;
        }
    }
}

typedef struct ocr_ln_job {
    const float *x, *gamma, *beta;
    float       *y;
    uint32_t     rows, dim;
    float        eps;
} ocr_ln_job_t;

static void ocr_ln_worker(void *arg, uint32_t tid, uint32_t nt) {
    const ocr_ln_job_t *j = (const ocr_ln_job_t *)arg;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->rows * tid) / nt);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->rows * (tid + 1u)) / nt);
    const uint32_t dim = j->dim;
    const float inv_d  = 1.0f / (float)dim;

    for (uint32_t r = r0; r < r1; r++) {
        const float *xr = j->x + (size_t)r * dim;
        float       *yr = j->y + (size_t)r * dim;

        float sum = 0.0f;
        uint32_t d = 0u;
#if defined(__aarch64__)
        float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
        for (; d + 8u <= dim; d += 8u) {
            vs0 = vaddq_f32(vs0, vld1q_f32(xr + d));
            vs1 = vaddq_f32(vs1, vld1q_f32(xr + d + 4u));
        }
        sum = vaddvq_f32(vaddq_f32(vs0, vs1));
#endif
        for (; d < dim; d++) sum += xr[d];
        const float mean = sum * inv_d;

        float var = 0.0f;
        d = 0u;
#if defined(__aarch64__)
        const float32x4_t vm = vdupq_n_f32(mean);
        float32x4_t vv0 = vdupq_n_f32(0.0f), vv1 = vdupq_n_f32(0.0f);
        for (; d + 8u <= dim; d += 8u) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(xr + d),      vm);
            float32x4_t d1 = vsubq_f32(vld1q_f32(xr + d + 4u), vm);
            vv0 = vfmaq_f32(vv0, d0, d0);
            vv1 = vfmaq_f32(vv1, d1, d1);
        }
        var = vaddvq_f32(vaddq_f32(vv0, vv1));
#endif
        for (; d < dim; d++) {
            const float dv = xr[d] - mean;
            var += dv * dv;
        }
        const float istd = 1.0f / sqrtf(var * inv_d + j->eps);

        d = 0u;
#if defined(__aarch64__)
        const float32x4_t vistd = vdupq_n_f32(istd);
        for (; d + 4u <= dim; d += 4u) {
            float32x4_t v = vmulq_f32(vsubq_f32(vld1q_f32(xr + d), vm), vistd);
            if (j->gamma) v = vmulq_f32(v, vld1q_f32(j->gamma + d));
            if (j->beta)  v = vaddq_f32(v, vld1q_f32(j->beta  + d));
            vst1q_f32(yr + d, v);
        }
#endif
        for (; d < dim; d++) {
            float v = (xr[d] - mean) * istd;
            if (j->gamma) v *= j->gamma[d];
            if (j->beta)  v += j->beta[d];
            yr[d] = v;
        }
    }
}

void q4_ocr_layernorm_rows_par(q4_ocr_tpool_t *pool,
                               const float *x,
                               const float *gamma,
                               const float *beta,
                               float *y,
                               uint32_t rows,
                               uint32_t dim,
                               float eps) {
    if (!x || !y || rows == 0u || dim == 0u) return;
    if (eps <= 0.0f) eps = 1e-5f;
    ocr_ln_job_t lj = { x, gamma, beta, y, rows, dim, eps };
    if (pool && rows >= 16u) q4_ocr_tpool_run(pool, rows, ocr_ln_worker, &lj);
    else ocr_ln_worker(&lj, 0u, 1u);
}

void q4_ocr_layernorm_rows(const float *x,
                           const float *gamma,
                           const float *beta,
                           float *y,
                           uint32_t rows,
                           uint32_t dim,
                           float eps) {
    q4_ocr_layernorm_rows_par(NULL, x, gamma, beta, y, rows, dim, eps);
}

void q4_ocr_softmax_rows(float *x, uint32_t rows, uint32_t cols) {
    if (!x || rows == 0u || cols == 0u) return;
    for (uint32_t r = 0u; r < rows; r++) {
        float *xr = x + (size_t)r * cols;
        float mx = xr[0];
        for (uint32_t c = 1u; c < cols; c++) {
            if (xr[c] > mx) mx = xr[c];
        }
        float sum = 0.0f;
        uint32_t c = 0u;
#if defined(__aarch64__)
        const float32x4_t vmx = vdupq_n_f32(mx);
        float32x4_t vs = vdupq_n_f32(0.0f);
        for (; c + 4u <= cols; c += 4u) {
            float32x4_t e = fast_exp_f32x4(vsubq_f32(vld1q_f32(xr + c), vmx));
            vst1q_f32(xr + c, e);
            vs = vaddq_f32(vs, e);
        }
        sum = vaddvq_f32(vs);
#endif
        for (; c < cols; c++) {
            const float e = fast_exp_scalar(xr[c] - mx);
            xr[c] = e;
            sum += e;
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        c = 0u;
#if defined(__aarch64__)
        const float32x4_t vi = vdupq_n_f32(inv);
        for (; c + 4u <= cols; c += 4u) vst1q_f32(xr + c, vmulq_f32(vld1q_f32(xr + c), vi));
#endif
        for (; c < cols; c++) xr[c] *= inv;
    }
}

void q4_ocr_global_avg_pool_nchw(const float *x, float *y, uint32_t C, uint32_t H, uint32_t W) {
    const size_t sp = (size_t)H * W;
    if (sp == 0u) return;
    const float inv = 1.0f / (float)sp;
    for (uint32_t c = 0u; c < C; c++) {
        const float *xc = x + (size_t)c * sp;
        size_t i = 0u;
        float fsum = 0.0f;
#if defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        for (; i + 8u <= sp; i += 8u) {
            s0 = vaddq_f32(s0, vld1q_f32(xc + i));
            s1 = vaddq_f32(s1, vld1q_f32(xc + i + 4u));
        }
        fsum = vaddvq_f32(vaddq_f32(s0, s1));
#endif
        for (; i < sp; i++) fsum += xc[i];
        y[c] = fsum * inv;
    }
}

void q4_ocr_channel_scale_nchw(float *x, const float *scale, uint32_t C, uint32_t H, uint32_t W) {
    const size_t sp = (size_t)H * W;
    for (uint32_t c = 0u; c < C; c++) {
        float *xc = x + (size_t)c * sp;
        const float s = scale[c];
        size_t i = 0u;
#if defined(__aarch64__)
        const float32x4_t vs = vdupq_n_f32(s);
        for (; i + 8u <= sp; i += 8u) {
            vst1q_f32(xc + i,      vmulq_f32(vld1q_f32(xc + i),      vs));
            vst1q_f32(xc + i + 4u, vmulq_f32(vld1q_f32(xc + i + 4u), vs));
        }
#endif
        for (; i < sp; i++) xc[i] *= s;
    }
}

void q4_ocr_resize_nearest_2x_nchw(const float *in_nchw,
                                   float *out_nchw,
                                   uint32_t C,
                                   uint32_t H,
                                   uint32_t W,
                                   uint32_t out_H,
                                   uint32_t out_W) {
    if (!in_nchw || !out_nchw || C == 0u || H == 0u || W == 0u || out_H == 0u || out_W == 0u) {
        return;
    }
    if ((size_t)H > SIZE_MAX / (size_t)W || (size_t)out_H > SIZE_MAX / (size_t)out_W) {
        return;
    }
    const size_t sp_in  = (size_t)H * (size_t)W;
    const size_t sp_out = (size_t)out_H * (size_t)out_W;
    if ((size_t)C > SIZE_MAX / sp_in || (size_t)C > SIZE_MAX / sp_out) {
        return;
    }
    if ((uint64_t)out_H == (uint64_t)H * 2ULL && (uint64_t)out_W == (uint64_t)W * 2ULL) {
        for (uint32_t c = 0u; c < C; c++) {
            const float *src = in_nchw + (size_t)c * sp_in;
            float       *dst = out_nchw + (size_t)c * sp_out;
            for (uint32_t iy = 0u; iy < H; iy++) {
                const float *srow = src + (size_t)iy * (size_t)W;
                float       *d0   = dst + ((size_t)iy * 2u + 0u) * (size_t)out_W;
                float       *d1   = dst + ((size_t)iy * 2u + 1u) * (size_t)out_W;
                uint32_t ix = 0u;
#if defined(__aarch64__)
                for (; ix + 4u <= W; ix += 4u) {
                    const float32x4_t v = vld1q_f32(srow + ix);
                    float32x4x2_t dup   = { { v, v } };
                    vst2q_f32(d0 + (size_t)ix * 2u, dup);
                }
#endif
                for (; ix < W; ix++) {
                    const float v = srow[ix];
                    d0[(size_t)ix * 2u + 0u] = v;
                    d0[(size_t)ix * 2u + 1u] = v;
                }
                memcpy(d1, d0, (size_t)out_W * sizeof(float));
            }
        }
        return;
    }
    for (uint32_t c = 0u; c < C; c++) {
        const float *src = in_nchw + (size_t)c * sp_in;
        float       *dst = out_nchw + (size_t)c * sp_out;
        for (uint32_t oy = 0u; oy < out_H; oy++) {
            const uint64_t iy64 = ((uint64_t)oy * (uint64_t)H) / (uint64_t)out_H;
            const uint32_t iy   = (iy64 < (uint64_t)H) ? (uint32_t)iy64 : (H - 1u);
            const float *srow = src + (size_t)iy * (size_t)W;
            float       *drow = dst + (size_t)oy * (size_t)out_W;
            for (uint32_t ox = 0u; ox < out_W; ox++) {
                const uint64_t ix64 = ((uint64_t)ox * (uint64_t)W) / (uint64_t)out_W;
                const uint32_t ix   = (ix64 < (uint64_t)W) ? (uint32_t)ix64 : (W - 1u);
                drow[ox] = srow[ix];
            }
        }
    }
}

void q4_ocr_batchnorm_nchw(float *x,
                           const float *gamma,
                           const float *beta,
                           const float *mean,
                           const float *var,
                           uint32_t C,
                           uint32_t H,
                           uint32_t W,
                           float eps) {
    const size_t sp = (size_t)H * W;
    for (uint32_t c = 0u; c < C; c++) {
        const float sc = gamma[c] / sqrtf(var[c] + eps);
        const float sh = beta[c] - mean[c] * sc;
        float *xc = x + (size_t)c * sp;
        size_t i = 0u;
#if defined(__aarch64__)
        const float32x4_t vsc = vdupq_n_f32(sc);
        const float32x4_t vsh = vdupq_n_f32(sh);
        for (; i + 4u <= sp; i += 4u) vst1q_f32(xc + i, vfmaq_f32(vsh, vld1q_f32(xc + i), vsc));
#endif
        for (; i < sp; i++) xc[i] = xc[i] * sc + sh;
    }
}

/* =========================================================================
 * 8. FIPS 180-4 SHA-256 (ARMv8-A HW Crypto SHA2 + Portable Scalar Fallback)
 * ========================================================================= */

static const uint32_t k_sha256_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_block_scalar(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4 + 0] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8)  |  (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1  = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch  = (e & f) ^ ((~e) & g);
        uint32_t t1  = h + S1 + ch + k_sha256_K[i] + w[i];
        uint32_t S0  = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2  = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

void q4_ocr_sha256(const uint8_t *data, size_t len, uint8_t out_digest[32]) {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const size_t nblocks = len / 64u;
    size_t off = nblocks * 64u;

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    unsigned long hw1 = 0UL;
    ocr_get_hwcaps(&hw1, NULL);
    const bool use_hw_sha2 = ((hw1 & HWCAP_SHA2) != 0UL);
    if (use_hw_sha2 && nblocks > 0u) {
        q4ocr_sha256_blocks_arm64(st, data, nblocks, k_sha256_K);
    } else
#endif
    {
        for (size_t b = 0u; b < nblocks; b++) {
            sha256_block_scalar(st, data + b * 64u);
        }
    }

    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    const size_t rem = len - off;
    if (rem > 0u) memcpy(tail, data + off, rem);
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56u) ? 64u : 128u;
    const uint64_t bits  = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) {
        tail[pad_len - 8u + (size_t)i] = (uint8_t)(bits >> (56 - i * 8));
    }
    sha256_block_scalar(st, tail);
    if (pad_len == 128u) sha256_block_scalar(st, tail + 64u);

    for (int i = 0; i < 8; i++) {
        out_digest[i * 4 + 0] = (uint8_t)(st[i] >> 24);
        out_digest[i * 4 + 1] = (uint8_t)(st[i] >> 16);
        out_digest[i * 4 + 2] = (uint8_t)(st[i] >> 8);
        out_digest[i * 4 + 3] = (uint8_t)(st[i]);
    }
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
