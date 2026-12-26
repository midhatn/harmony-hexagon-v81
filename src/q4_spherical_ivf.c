/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_spherical_ivf.c - Harmony v4.1 Track 4B-IVF:
 *   Pure-C11 + Base ARMv8.0-A NEON SphericalIVFIndex + Pi_B Q_4 Semantic KV Indexer
 *
 * Zero mutable globals, zero heap allocations during query, bounded <= 22 MiB
 * @ 128K across 10 QSA layers x 2 KV heads, fail-closed bounds & NaN/Inf guards,
 * and base ARMv8.0-A NEON (no-dotprod, no-i8mm, no-fullfp16 -> 0 ISA leaks).
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "q4_spherical_ivf.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* Strictly enforce base ARMv8.0-A ISA across every function in this TU (0 ISA leaks!).
 * Use explicit <arm_neon.h> base ARMv8.0-A intrinsics under -march=armv8-a, and fall back
 * cleanly to pragma-guarded auto-vectorized C11 if a caller forces +dotprod/+fp16 CLI flags
 * (avoiding Clang's arm_neon.h always_inline target-feature mismatch error). */
#if defined(__aarch64__) && defined(__ARM_NEON) && \
    !defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#define Q4_SIVF_USE_ARM64_NEON 1
#else
#define Q4_SIVF_USE_ARM64_NEON 0
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define Q4_SIVF_NONE_U16         0xFFFFu
#define Q4_SIVF_NORM_FLOOR_D     1.0e-30
#define Q4_SIVF_SPAN_FLOOR_D     1.0e-12
#define Q4_SIVF_FP16_MAX_FINITE  65504.0f
#define Q4_SIVF_CARD2_128K_MIB   239.10

/* =========================================================================
 * 1. Overflow-Safe Arithmetic, Finite Checks & Exact IEEE-754 FP16 Helpers
 * ========================================================================= */

static inline bool sivf_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool sivf_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline bool sivf_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool sivf_f32_nonfinite(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return (u & 0x7F800000u) == 0x7F800000u;
}

static inline bool sivf_f64_nonfinite(double x) {
    uint64_t u = 0ULL;
    memcpy(&u, &x, sizeof(u));
    return (u & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL;
}

static inline bool sivf_buf_has_nonfinite(const float *x, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (sivf_f32_nonfinite(x[i])) return true;
    }
    return false;
}

/* Deterministic round-to-nearest-even to [0..15] nibble (portable across x86/ARM64/ILP32). */
static inline uint8_t sivf_round_clamp_u4(double v) {
    if (v <= 0.0) return 0u;
    if (v >= 15.0) return 15u;
    double fl = floor(v);
    double frac = v - fl;
    int32_t iv = (int32_t)fl;
    if (frac > 0.5) {
        iv += 1;
    } else if (frac == 0.5 && (iv & 1) != 0) {
        iv += 1;
    }
    if (iv < 0) iv = 0;
    if (iv > 15) iv = 15;
    return (uint8_t)iv;
}

/* Exact portable IEEE-754 binary32 -> binary16 (round-to-nearest-even, finite clamp). */
uint16_t q4_sivf_f32_to_f16(float x) {
    if (sivf_f32_nonfinite(x)) return 0u;
    if (x > Q4_SIVF_FP16_MAX_FINITE) x = Q4_SIVF_FP16_MAX_FINITE;
    if (x < -Q4_SIVF_FP16_MAX_FINITE) x = -Q4_SIVF_FP16_MAX_FINITE;

    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16u) & 0x8000u;
    uint32_t exp  = (bits >> 23u) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0u) {
        return (uint16_t)sign;
    }

    int32_t h_exp = (int32_t)exp - 127 + 15;
    if (h_exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    if (h_exp <= 0) {
        if (h_exp < -10) {
            return (uint16_t)sign;
        }
        uint32_t m = mant | 0x00800000u;
        uint32_t shift = (uint32_t)(14 - h_exp);
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t mask = (1u << shift) - 1u;
        uint32_t rem = m & mask;
        uint32_t q = m >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
            q += 1u;
        }
        return (uint16_t)(sign | q);
    }

    uint32_t round_rem = mant & 0x00001FFFu;
    uint32_t h_mant = mant >> 13u;
    if (round_rem > 0x00001000u || (round_rem == 0x00001000u && (h_mant & 1u) != 0u)) {
        h_mant += 1u;
        if (h_mant >= 0x0400u) {
            h_mant = 0u;
            h_exp += 1;
            if (h_exp >= 31) {
                return (uint16_t)(sign | 0x7BFFu);
            }
        }
    }
    return (uint16_t)(sign | ((uint32_t)h_exp << 10u) | (h_mant & 0x03FFu));
}

/* Exact portable IEEE-754 binary16 -> binary32 (normal, subnormal, signed zero). */
float q4_sivf_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    uint32_t exp  = (uint32_t)((h >> 10u) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t out_bits = 0u;

    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                e -= 1;
            }
            mant &= 0x03FFu;
            out_bits = sign | ((uint32_t)(e + 127) << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        /* Fail closed: treat any corrupt NaN/Inf FP16 payload as 0.0f */
        out_bits = 0u;
    } else {
        out_bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }

    float f = 0.0f;
    memcpy(&f, &out_bits, sizeof(f));
    return f;
}

/* =========================================================================
 * 2. Base ARMv8.0-A NEON Hot Dot-Product Kernels (0 ISA Leaks!)
 * ========================================================================= */

/* Kernel A: FP32 x FP32 dot product (used during batch spherical k-means & parity). */
static float sivf_dot_f32_f32(const float *a, const float *b, uint32_t n) {
#if Q4_SIVF_USE_ARM64_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    for (; i + 4u <= n; i += 4u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint32_t i = 0u;
    for (; i + 2u <= n; i += 2u) {
        sum0 += a[i] * b[i];
        sum1 += a[i + 1u] * b[i + 1u];
    }
    if (i < n) {
        sum0 += a[i] * b[i];
    }
    return sum0 + sum1;
#endif
}

/* Kernel B: Level-1 centroid cosine dot product (FP32 query x FP16 unit centroid).
 * Uses ONLY base ARMv8.0-A AdvSIMD fcvtl (vcvt_f32_f16) + fmla (vfmaq_f32):
 * zero fullfp16 arithmetic, zero dotprod, zero i8mm! */
static float sivf_dot_f32_f16(const float *q, const uint16_t *c_f16, uint32_t n) {
#if Q4_SIVF_USE_ARM64_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t raw = vld1q_u16(c_f16 + i);
        float32x4_t c0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(raw)));
        float32x4_t c1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(raw)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + i), c0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + i + 4u), c1);
    }
    for (; i + 4u <= n; i += 4u) {
        uint16x4_t raw = vld1_u16(c_f16 + i);
        float32x4_t c0 = vcvt_f32_f16(vreinterpret_f16_u16(raw));
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + i), c0);
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) {
        sum += q[i] * q4_sivf_f16_to_f32(c_f16[i]);
    }
    return sum;
#else
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint32_t i = 0u;
    for (; i + 2u <= n; i += 2u) {
        sum0 += q[i] * q4_sivf_f16_to_f32(c_f16[i]);
        sum1 += q[i + 1u] * q4_sivf_f16_to_f32(c_f16[i + 1u]);
    }
    if (i < n) {
        sum0 += q[i] * q4_sivf_f16_to_f32(c_f16[i]);
    }
    return sum0 + sum1;
#endif
}

/* Kernel C: Level-2 Pi_B Q_4 nibble dot product against pre-split query (q_even, q_odd).
 * Scores 16 active IR dimensions per 8-byte load using strictly base ARMv8.0-A NEON
 * (vld1_u8, vand_u8, vshr_n_u8, vmovl_u8, vmovl_u16, vcvtq_f32_u32, vfmaq_f32). */
static float sivf_dot_split_q_pib_q4(const float *q_even,
                                     const float *q_odd,
                                     const uint8_t *codes,
                                     uint32_t n_pairs,
                                     bool has_odd_tail,
                                     float q_last) {
#if Q4_SIVF_USE_ARM64_NEON
    const uint8x8_t mask0f = vdup_n_u8(0x0Fu);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n_pairs; i += 8u) {
        uint8x8_t raw  = vld1_u8(codes + i);
        uint8x8_t lo8  = vand_u8(raw, mask0f);
        uint8x8_t hi8  = vshr_n_u8(raw, 4);
        uint16x8_t lo16 = vmovl_u8(lo8);
        uint16x8_t hi16 = vmovl_u8(hi8);

        float32x4_t lo_f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
        float32x4_t lo_f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
        float32x4_t hi_f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
        float32x4_t hi_f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));

        acc0 = vfmaq_f32(acc0, lo_f0, vld1q_f32(q_even + i));
        acc1 = vfmaq_f32(acc1, lo_f1, vld1q_f32(q_even + i + 4u));
        acc2 = vfmaq_f32(acc2, hi_f0, vld1q_f32(q_odd + i));
        acc3 = vfmaq_f32(acc3, hi_f1, vld1q_f32(q_odd + i + 4u));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    for (; i < n_pairs; ++i) {
        uint8_t byte_val = codes[i];
        sum += (float)(byte_val & 0x0Fu) * q_even[i] +
               (float)(byte_val >> 4u) * q_odd[i];
    }
#else
    float sum_e = 0.0f;
    float sum_o = 0.0f;
    for (uint32_t i = 0u; i < n_pairs; ++i) {
        uint8_t byte_val = codes[i];
        sum_e += (float)(byte_val & 0x0Fu) * q_even[i];
        sum_o += (float)(byte_val >> 4u) * q_odd[i];
    }
    float sum = sum_e + sum_o;
#endif
    if (has_odd_tail) {
        sum += (float)(codes[n_pairs] & 0x0Fu) * q_last;
    }
    return sum;
}

/* =========================================================================
 * 3. Nyquist Frequency Mask (Pi_B) & Clean Pi_B Q_4 Quantization Primitives
 * ========================================================================= */

uint32_t q4_sivf_recommended_clusters(uint32_t context_len_toks, uint32_t block_tokens) {
    if (block_tokens == 0u) block_tokens = Q4_SIVF_BLOCK_TOKENS_DEFAULT;
    uint32_t n_blocks = (context_len_toks + block_tokens - 1u) / block_tokens;
    if (n_blocks == 0u) return Q4_SIVF_MIN_CLUSTERS;
    uint32_t rec = Q4_SIVF_CLUSTERS_128K_DEFAULT;
    if (context_len_toks <= 40000u) {
        rec = Q4_SIVF_CLUSTERS_32K_DEFAULT;
    } else if (context_len_toks <= 70000u) {
        rec = Q4_SIVF_CLUSTERS_64K_DEFAULT;
    }
    if (rec > n_blocks) rec = n_blocks;
    if (rec < Q4_SIVF_MIN_CLUSTERS) rec = Q4_SIVF_MIN_CLUSTERS;
    if (rec > Q4_SIVF_MAX_CLUSTERS) rec = Q4_SIVF_MAX_CLUSTERS;
    return rec;
}

uint32_t q4_sivf_recommended_nprobe(uint32_t n_clusters) {
    if (n_clusters == 0u) return 1u;
    uint32_t p = n_clusters / 5u;
    if (p < 12u) p = 12u;
    if (p > n_clusters) p = n_clusters;
    return p;
}

static bool sivf_mask_is_valid(const q4_sivf_ir_mask_t *mask) {
    if (!mask) return false;
    if (mask->head_dim == 0u || mask->head_dim > Q4_SIVF_MAX_HEAD_DIM) return false;
    if (mask->n_ir_dims == 0u || mask->n_ir_dims > mask->head_dim) return false;
    if (mask->packed_q4_bytes != (mask->n_ir_dims + 1u) / 2u) return false;
    for (uint32_t k = 0u; k < mask->n_ir_dims; ++k) {
        if ((uint32_t)mask->active_idx[k] >= mask->head_dim) return false;
    }
    return true;
}

int q4_sivf_build_nyquist_mask(uint32_t head_dim,
                               uint32_t rotary_dim,
                               double rope_theta,
                               uint32_t block_tokens,
                               q4_sivf_rope_layout_t layout,
                               q4_sivf_ir_mask_t *out_mask) {
    if (!out_mask) return Q4_SIVF_ERR_INVALID_ARG;
    memset(out_mask, 0, sizeof(*out_mask));

    if (head_dim < 2u || head_dim > Q4_SIVF_MAX_HEAD_DIM || (head_dim & 1u) != 0u ||
        rotary_dim > head_dim || (rotary_dim & 1u) != 0u || block_tokens == 0u ||
        (layout != Q4_SIVF_ROPE_HALF_SPLIT && layout != Q4_SIVF_ROPE_INTERLEAVED)) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (rotary_dim > 0u) {
        if (sivf_f64_nonfinite(rope_theta) || rope_theta <= 1.0) {
            return Q4_SIVF_ERR_INVALID_ARG;
        }
    }

    const uint32_t n_pairs = rotary_dim / 2u;
    const double span = (double)(block_tokens - 1u);
    const double nyquist_lim = M_PI * 0.5;
    uint32_t n_ir_pairs = 0u;

    for (uint32_t m = 0u; m < n_pairs; ++m) {
        double inv_freq = pow(rope_theta, -2.0 * (double)m / (double)rotary_dim);
        bool active = (inv_freq * span) < nyquist_lim;
        if (active) {
            n_ir_pairs++;
            if (layout == Q4_SIVF_ROPE_HALF_SPLIT) {
                out_mask->mask[m]           = 1u;
                out_mask->mask[m + n_pairs] = 1u;
            } else {
                out_mask->mask[2u * m]      = 1u;
                out_mask->mask[2u * m + 1u] = 1u;
            }
        }
    }

    /* All NoPE dimensions [rotary_dim .. head_dim-1] have theta=0 -> strictly IR active. */
    for (uint32_t d = rotary_dim; d < head_dim; ++d) {
        out_mask->mask[d] = 1u;
    }

    uint32_t n_active = 0u;
    for (uint32_t d = 0u; d < head_dim; ++d) {
        if (out_mask->mask[d] != 0u) {
            out_mask->active_idx[n_active++] = (uint16_t)d;
        }
    }
    if (n_active == 0u) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }

    out_mask->head_dim        = head_dim;
    out_mask->rotary_dim      = rotary_dim;
    out_mask->block_tokens    = block_tokens;
    out_mask->n_ir_rot_pairs  = n_ir_pairs;
    out_mask->n_ir_dims       = n_active;
    out_mask->packed_q4_bytes = (n_active + 1u) / 2u;
    out_mask->rope_layout     = (uint32_t)layout;
    out_mask->rope_theta      = rope_theta;
    return Q4_SIVF_OK;
}

int q4_sivf_build_custom_mask(const uint8_t *mask_bytes,
                              uint32_t head_dim,
                              uint32_t block_tokens,
                              q4_sivf_ir_mask_t *out_mask) {
    if (!mask_bytes || !out_mask) return Q4_SIVF_ERR_INVALID_ARG;
    memset(out_mask, 0, sizeof(*out_mask));
    if (head_dim < 2u || head_dim > Q4_SIVF_MAX_HEAD_DIM || (head_dim & 1u) != 0u ||
        block_tokens == 0u) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }

    uint32_t n_active = 0u;
    for (uint32_t d = 0u; d < head_dim; ++d) {
        uint8_t bit = (mask_bytes[d] != 0u) ? 1u : 0u;
        out_mask->mask[d] = bit;
        if (bit != 0u) {
            out_mask->active_idx[n_active++] = (uint16_t)d;
        }
    }
    if (n_active == 0u) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }

    out_mask->head_dim        = head_dim;
    out_mask->rotary_dim      = 0u;
    out_mask->block_tokens    = block_tokens;
    out_mask->n_ir_rot_pairs  = 0u;
    out_mask->n_ir_dims       = n_active;
    out_mask->packed_q4_bytes = (n_active + 1u) / 2u;
    out_mask->rope_layout     = (uint32_t)Q4_SIVF_ROPE_HALF_SPLIT;
    out_mask->rope_theta      = 0.0;
    return Q4_SIVF_OK;
}

int q4_sivf_apply_ir_mask(const q4_sivf_ir_mask_t *mask,
                          const float *in_vec,
                          float *out_vec) {
    if (!sivf_mask_is_valid(mask) || !in_vec || !out_vec) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (sivf_buf_has_nonfinite(in_vec, mask->head_dim)) {
        memset(out_vec, 0, (size_t)mask->head_dim * sizeof(float));
        return Q4_SIVF_ERR_NONFINITE;
    }
    for (uint32_t d = 0u; d < mask->head_dim; ++d) {
        out_vec[d] = (mask->mask[d] != 0u) ? in_vec[d] : 0.0f;
    }
    return Q4_SIVF_OK;
}

/* Internal clean Pi_B Q_4 quantizer producing compact unit-sphere (codes, a_f16, s_f16)
 * plus optional raw (xmin_f16, scale_f16) and reconstructed unit FP32 active vector. */
static int sivf_quant_pib_q4_core(const q4_sivf_ir_mask_t *mask,
                                  const float *in_vec,
                                  uint8_t *out_codes,
                                  uint16_t *out_unit_a_f16,
                                  uint16_t *out_unit_s_f16,
                                  uint16_t *out_raw_xmin_f16_opt,
                                  uint16_t *out_raw_scale_f16_opt,
                                  uint8_t *out_is_zero_opt,
                                  float *out_unit_act_opt) {
    if (sivf_buf_has_nonfinite(in_vec, mask->head_dim)) {
        return Q4_SIVF_ERR_NONFINITE;
    }

    const uint32_t n_ir = mask->n_ir_dims;
    const uint32_t packed_bytes = mask->packed_q4_bytes;

    /* Find max abs across active IR dims for overflow-proof double L2 norm. */
    double max_abs = 0.0;
    double raw_min = DBL_MAX;
    double raw_max = -DBL_MAX;
    for (uint32_t k = 0u; k < n_ir; ++k) {
        double v = (double)in_vec[mask->active_idx[k]];
        double av = fabs(v);
        if (av > max_abs) max_abs = av;
        if (v < raw_min) raw_min = v;
        if (v > raw_max) raw_max = v;
    }

    if (max_abs <= Q4_SIVF_NORM_FLOOR_D) {
        memset(out_codes, 0, packed_bytes);
        *out_unit_a_f16 = 0u;
        *out_unit_s_f16 = 0u;
        if (out_raw_xmin_f16_opt)  *out_raw_xmin_f16_opt  = 0u;
        if (out_raw_scale_f16_opt) *out_raw_scale_f16_opt = 0u;
        if (out_is_zero_opt)       *out_is_zero_opt       = 1u;
        if (out_unit_act_opt)      memset(out_unit_act_opt, 0, (size_t)n_ir * sizeof(float));
        return Q4_SIVF_OK;
    }

    double inv_max = 1.0 / max_abs;
    double sum_sq = 0.0;
    for (uint32_t k = 0u; k < n_ir; ++k) {
        double s = (double)in_vec[mask->active_idx[k]] * inv_max;
        sum_sq += s * s;
    }
    double norm_raw = max_abs * sqrt(sum_sq);
    if (sivf_f64_nonfinite(norm_raw) || norm_raw <= Q4_SIVF_NORM_FLOOR_D) {
        memset(out_codes, 0, packed_bytes);
        *out_unit_a_f16 = 0u;
        *out_unit_s_f16 = 0u;
        if (out_raw_xmin_f16_opt)  *out_raw_xmin_f16_opt  = 0u;
        if (out_raw_scale_f16_opt) *out_raw_scale_f16_opt = 0u;
        if (out_is_zero_opt)       *out_is_zero_opt       = 1u;
        if (out_unit_act_opt)      memset(out_unit_act_opt, 0, (size_t)n_ir * sizeof(float));
        return Q4_SIVF_OK;
    }

    /* Scale-invariant unit-sphere projection before 4-bit affine quantization:
     * guarantees zero FP16 overflow/underflow for keys of any magnitude (1e-28..1e30). */
    double u_vals[Q4_SIVF_MAX_HEAD_DIM];
    double u_min = DBL_MAX;
    double u_max = -DBL_MAX;
    const double inv_norm = 1.0 / norm_raw;
    for (uint32_t k = 0u; k < n_ir; ++k) {
        double u = (double)in_vec[mask->active_idx[k]] * inv_norm;
        u_vals[k] = u;
        if (u < u_min) u_min = u;
        if (u > u_max) u_max = u;
    }

    const double u_span = u_max - u_min;
    const double u_sc = (u_span > Q4_SIVF_SPAN_FLOOR_D) ? (u_span / 15.0) : 0.0;
    const double inv_u_sc = (u_sc > 0.0) ? (1.0 / u_sc) : 0.0;

    uint8_t q_unpacked[Q4_SIVF_MAX_HEAD_DIM];
    double hat_sum_sq = 0.0;
    for (uint32_t k = 0u; k < n_ir; ++k) {
        uint8_t qk = (u_sc > 0.0) ? sivf_round_clamp_u4((u_vals[k] - u_min) * inv_u_sc) : 0u;
        q_unpacked[k] = qk;
        double h = u_min + (double)qk * u_sc;
        hat_sum_sq += h * h;
    }

    double hat_norm = sqrt(hat_sum_sq);
    double inv_hat_norm = (hat_norm > Q4_SIVF_NORM_FLOOR_D) ? (1.0 / hat_norm) : 0.0;
    uint16_t a_f16 = q4_sivf_f32_to_f16((float)(u_min * inv_hat_norm));
    uint16_t s_f16 = q4_sivf_f32_to_f16((float)(u_sc * inv_hat_norm));

    const uint32_t n_pairs = n_ir / 2u;
    for (uint32_t i = 0u; i < n_pairs; ++i) {
        out_codes[i] = (uint8_t)((q_unpacked[2u * i] & 0x0Fu) |
                                 ((q_unpacked[2u * i + 1u] & 0x0Fu) << 4u));
    }
    if ((n_ir & 1u) != 0u) {
        out_codes[n_pairs] = (uint8_t)(q_unpacked[n_ir - 1u] & 0x0Fu);
    }

    *out_unit_a_f16 = a_f16;
    *out_unit_s_f16 = s_f16;
    if (out_raw_xmin_f16_opt) {
        *out_raw_xmin_f16_opt = q4_sivf_f32_to_f16((float)raw_min);
    }
    if (out_raw_scale_f16_opt) {
        double rspan = raw_max - raw_min;
        double rsc = (rspan > Q4_SIVF_SPAN_FLOOR_D) ? (rspan / 15.0) : 0.0;
        *out_raw_scale_f16_opt = q4_sivf_f32_to_f16((float)rsc);
    }
    if (out_is_zero_opt) {
        *out_is_zero_opt = 0u;
    }
    if (out_unit_act_opt) {
        float af = q4_sivf_f16_to_f32(a_f16);
        float sf = q4_sivf_f16_to_f32(s_f16);
        for (uint32_t k = 0u; k < n_ir; ++k) {
            out_unit_act_opt[k] = af + (float)q_unpacked[k] * sf;
        }
    }
    return Q4_SIVF_OK;
}

int q4_sivf_quant_pib_q4(const q4_sivf_ir_mask_t *mask,
                         const float *in_vec,
                         q4_sivf_pib_q4_blk_t *out_blk) {
    if (!sivf_mask_is_valid(mask) || !in_vec || !out_blk) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    memset(out_blk, 0, sizeof(*out_blk));
    out_blk->n_ir_dims = (uint16_t)mask->n_ir_dims;

    int rc = sivf_quant_pib_q4_core(mask,
                                    in_vec,
                                    out_blk->codes,
                                    &out_blk->unit_xmin_f16,
                                    &out_blk->unit_scale_f16,
                                    &out_blk->xmin_f16,
                                    &out_blk->scale_f16,
                                    &out_blk->is_zero,
                                    NULL);
    if (rc != Q4_SIVF_OK) {
        memset(out_blk, 0, sizeof(*out_blk));
    }
    return rc;
}

static void sivf_dequant_active_from_packed(const uint8_t *codes,
                                            uint32_t n_ir,
                                            uint16_t a_f16,
                                            uint16_t s_f16,
                                            float *out_act) {
    if (a_f16 == 0u && s_f16 == 0u) {
        memset(out_act, 0, (size_t)n_ir * sizeof(float));
        return;
    }
    const float a = q4_sivf_f16_to_f32(a_f16);
    const float s = q4_sivf_f16_to_f32(s_f16);
    const uint32_t n_pairs = n_ir / 2u;
    for (uint32_t i = 0u; i < n_pairs; ++i) {
        uint8_t byte_val = codes[i];
        out_act[2u * i]      = a + (float)(byte_val & 0x0Fu) * s;
        out_act[2u * i + 1u] = a + (float)(byte_val >> 4u) * s;
    }
    if ((n_ir & 1u) != 0u) {
        out_act[n_ir - 1u] = a + (float)(codes[n_pairs] & 0x0Fu) * s;
    }
}

int q4_sivf_dequant_pib_q4(const q4_sivf_ir_mask_t *mask,
                           const q4_sivf_pib_q4_blk_t *blk,
                           float *out_vec) {
    if (!sivf_mask_is_valid(mask) || !blk || !out_vec ||
        (uint32_t)blk->n_ir_dims != mask->n_ir_dims) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    /* Hard-zero full output first -> strictly guarantees max|UV_after_quant| == 0.0f! */
    memset(out_vec, 0, (size_t)mask->head_dim * sizeof(float));
    if (blk->is_zero != 0u) {
        return Q4_SIVF_OK;
    }
    float act[Q4_SIVF_MAX_HEAD_DIM];
    sivf_dequant_active_from_packed(blk->codes, mask->n_ir_dims,
                                    blk->xmin_f16, blk->scale_f16, act);
    for (uint32_t k = 0u; k < mask->n_ir_dims; ++k) {
        out_vec[mask->active_idx[k]] = act[k];
    }
    return Q4_SIVF_OK;
}

int q4_sivf_dequant_pib_q4_unit(const q4_sivf_ir_mask_t *mask,
                                const q4_sivf_pib_q4_blk_t *blk,
                                float *out_vec) {
    if (!sivf_mask_is_valid(mask) || !blk || !out_vec ||
        (uint32_t)blk->n_ir_dims != mask->n_ir_dims) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    memset(out_vec, 0, (size_t)mask->head_dim * sizeof(float));
    if (blk->is_zero != 0u) {
        return Q4_SIVF_OK;
    }
    float act[Q4_SIVF_MAX_HEAD_DIM];
    sivf_dequant_active_from_packed(blk->codes, mask->n_ir_dims,
                                    blk->unit_xmin_f16, blk->unit_scale_f16, act);
    for (uint32_t k = 0u; k < mask->n_ir_dims; ++k) {
        out_vec[mask->active_idx[k]] = act[k];
    }
    return Q4_SIVF_OK;
}

/* Prepare a single query head into L2-unit active vector + pre-split (even, odd) + sum. */
static bool sivf_prepare_query_vec(const q4_sivf_ir_mask_t *mask,
                                   const float *q_pre_rope,
                                   float *out_q_act,
                                   float *out_q_even,
                                   float *out_q_odd,
                                   float *out_q_last,
                                   float *out_q_sum) {
    const uint32_t n_ir = mask->n_ir_dims;
    const uint32_t n_pairs = n_ir / 2u;

    double max_abs = 0.0;
    for (uint32_t k = 0u; k < n_ir; ++k) {
        double av = fabs((double)q_pre_rope[mask->active_idx[k]]);
        if (av > max_abs) max_abs = av;
    }
    if (max_abs <= Q4_SIVF_NORM_FLOOR_D) {
        memset(out_q_act, 0, (size_t)n_ir * sizeof(float));
        memset(out_q_even, 0, (size_t)n_pairs * sizeof(float));
        memset(out_q_odd, 0, (size_t)n_pairs * sizeof(float));
        *out_q_last = 0.0f;
        *out_q_sum  = 0.0f;
        return false;
    }

    double inv_max = 1.0 / max_abs;
    double sum_sq = 0.0;
    for (uint32_t k = 0u; k < n_ir; ++k) {
        double s = (double)q_pre_rope[mask->active_idx[k]] * inv_max;
        sum_sq += s * s;
    }
    double norm = max_abs * sqrt(sum_sq);
    if (sivf_f64_nonfinite(norm) || norm <= Q4_SIVF_NORM_FLOOR_D) {
        memset(out_q_act, 0, (size_t)n_ir * sizeof(float));
        memset(out_q_even, 0, (size_t)n_pairs * sizeof(float));
        memset(out_q_odd, 0, (size_t)n_pairs * sizeof(float));
        *out_q_last = 0.0f;
        *out_q_sum  = 0.0f;
        return false;
    }

    const double inv_norm = 1.0 / norm;
    double q_sum_d = 0.0;
    for (uint32_t k = 0u; k < n_ir; ++k) {
        double u = (double)q_pre_rope[mask->active_idx[k]] * inv_norm;
        out_q_act[k] = (float)u;
        q_sum_d += u;
    }
    for (uint32_t i = 0u; i < n_pairs; ++i) {
        out_q_even[i] = out_q_act[2u * i];
        out_q_odd[i]  = out_q_act[2u * i + 1u];
    }
    *out_q_last = ((n_ir & 1u) != 0u) ? out_q_act[n_ir - 1u] : 0.0f;
    *out_q_sum  = (float)q_sum_d;
    return true;
}

int q4_sivf_cosine_pib_q4(const q4_sivf_ir_mask_t *mask,
                          const float *q_pre_rope,
                          const q4_sivf_pib_q4_blk_t *blk,
                          float *out_cosine) {
    if (!sivf_mask_is_valid(mask) || !q_pre_rope || !blk || !out_cosine ||
        (uint32_t)blk->n_ir_dims != mask->n_ir_dims) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (sivf_buf_has_nonfinite(q_pre_rope, mask->head_dim)) {
        *out_cosine = 0.0f;
        return Q4_SIVF_ERR_NONFINITE;
    }
    if (blk->is_zero != 0u || (blk->unit_xmin_f16 == 0u && blk->unit_scale_f16 == 0u)) {
        *out_cosine = 0.0f;
        return Q4_SIVF_OK;
    }

    float q_act[Q4_SIVF_MAX_HEAD_DIM];
    float q_even[Q4_SIVF_MAX_HEAD_DIM / 2u];
    float q_odd[Q4_SIVF_MAX_HEAD_DIM / 2u];
    float q_last = 0.0f;
    float q_sum  = 0.0f;
    if (!sivf_prepare_query_vec(mask, q_pre_rope, q_act, q_even, q_odd, &q_last, &q_sum)) {
        *out_cosine = 0.0f;
        return Q4_SIVF_OK;
    }

    const uint32_t n_ir    = mask->n_ir_dims;
    const uint32_t n_pairs = n_ir / 2u;
    const bool has_odd     = (n_ir & 1u) != 0u;
    const float a = q4_sivf_f16_to_f32(blk->unit_xmin_f16);
    const float s = q4_sivf_f16_to_f32(blk->unit_scale_f16);
    float qdot = sivf_dot_split_q_pib_q4(q_even, q_odd, blk->codes, n_pairs, has_odd, q_last);
    *out_cosine = a * q_sum + s * qdot;
    return Q4_SIVF_OK;
}

/* =========================================================================
 * 4. FlashAdapter-KV Page Mapping & Overflow-Safe Budget Planner
 * ========================================================================= */

int q4_sivf_blocks_to_fa_pages(const uint32_t *block_ids,
                               uint32_t n_blocks,
                               uint32_t block_tokens,
                               uint32_t sink_tokens,
                               uint32_t max_page_id_excl,
                               uint32_t *out_page_ids,
                               uint32_t out_page_cap,
                               uint32_t *out_n_pages) {
    if (!out_n_pages || block_tokens == 0u ||
        (block_tokens % Q4_SIVF_FA_TOKENS_PER_PAGE) != 0u ||
        (sink_tokens % Q4_SIVF_FA_TOKENS_PER_PAGE) != 0u) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    *out_n_pages = 0u;
    if (n_blocks == 0u) {
        return Q4_SIVF_OK;
    }
    if (!block_ids || !out_page_ids) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }

    const uint32_t pages_per_blk = block_tokens / Q4_SIVF_FA_TOKENS_PER_PAGE;
    const uint32_t sink_pages    = sink_tokens / Q4_SIVF_FA_TOKENS_PER_PAGE;
    uint32_t count = 0u;

    for (uint32_t i = 0u; i < n_blocks; ++i) {
        uint64_t base_p = (uint64_t)sink_pages + (uint64_t)block_ids[i] * (uint64_t)pages_per_blk;
        if (base_p > (uint64_t)UINT32_MAX - (uint64_t)pages_per_blk) {
            return Q4_SIVF_ERR_OVERFLOW;
        }
        for (uint32_t sub = 0u; sub < pages_per_blk; ++sub) {
            uint32_t pid = (uint32_t)(base_p + (uint64_t)sub);
            if (max_page_id_excl != 0u && pid >= max_page_id_excl) {
                continue;
            }
            bool dup = false;
            for (uint32_t j = 0u; j < count; ++j) {
                if (out_page_ids[j] == pid) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            if (count >= out_page_cap) {
                return Q4_SIVF_ERR_FULL;
            }
            out_page_ids[count++] = pid;
        }
    }

    *out_n_pages = count;
    return Q4_SIVF_OK;
}

/* =========================================================================
 * 5. Internal Runtime Structures (Zero Mutable Globals)
 * ========================================================================= */

typedef struct q4_sivf_head_s {
    pthread_rwlock_t rwlock;
    bool             rwlock_inited;

    uint32_t         max_blocks;
    uint32_t         max_clusters;
    uint32_t         n_blocks;
    uint32_t         n_active_clusters;
    uint64_t         rebalance_count;

    /* Compact Structure-of-Arrays (SoA) storage -> zero padding & zero unaligned UB! */
    uint8_t         *blk_codes;      /* [max_blocks * packed_q4_bytes] */
    uint16_t        *blk_a_f16;      /* [max_blocks] unit-sphere xmin FP16 */
    uint16_t        *blk_s_f16;      /* [max_blocks] unit-sphere scale FP16 */
    uint8_t         *blk_cluster;    /* [max_blocks] cluster assignment in [0..M_c-1] */
    uint16_t        *blk_next;       /* [max_blocks] intrusive inverted-list next ptr */
    uint16_t        *centroids_f16;  /* [max_clusters * n_ir_dims] unit centroids FP16 */
    uint16_t        *cluster_head;   /* [max_clusters] head block_id or Q4_SIVF_NONE_U16 */
    uint32_t        *cluster_count;  /* [max_clusters] exact member count per cluster */

    /* Lock-free atomic read telemetry (100% TSan-clean under concurrent rdlock!) */
    _Atomic uint64_t total_queries;
    _Atomic uint64_t total_centroids_scanned;
    _Atomic uint64_t total_blocks_scanned;
} q4_sivf_head_t;

struct q4_sivf_index {
    uint32_t          n_layers;
    uint32_t          n_kv_heads;
    uint32_t          max_blocks;
    uint32_t          max_clusters;
    uint32_t          default_rebalance_iters;
    uint64_t          total_allocated_bytes;
    q4_sivf_ir_mask_t ir_mask;
    q4_sivf_head_t   *heads; /* [n_layers * n_kv_heads] */
};

void q4_sivf_config_default(q4_sivf_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_layers        = Q4_SIVF_QSA_LAYERS;
    cfg->n_kv_heads      = Q4_SIVF_KV_HEADS;
    cfg->head_dim        = Q4_SIVF_HEAD_DIM_DEFAULT;
    cfg->rotary_dim      = Q4_SIVF_ROTARY_DIM_DEFAULT;
    cfg->block_tokens    = Q4_SIVF_BLOCK_TOKENS_DEFAULT;
    cfg->max_ctx_toks    = Q4_SIVF_128K_CTX_TOKENS;
    cfg->max_clusters    = Q4_SIVF_CLUSTERS_128K_DEFAULT;
    cfg->rope_theta      = Q4_SIVF_ROPE_THETA_DEFAULT;
    cfg->rope_layout     = Q4_SIVF_ROPE_HALF_SPLIT;
    cfg->rebalance_iters = Q4_SIVF_DEFAULT_REBALANCE_ITERS;
}

int q4_sivf_validate_config(const q4_sivf_config_t *cfg) {
    if (!cfg) return Q4_SIVF_ERR_INVALID_ARG;
    if (cfg->n_layers == 0u || cfg->n_layers > Q4_SIVF_MAX_QSA_LAYERS) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (cfg->n_kv_heads == 0u || cfg->n_kv_heads > Q4_SIVF_MAX_KV_HEADS) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (cfg->head_dim < 2u || cfg->head_dim > Q4_SIVF_MAX_HEAD_DIM || (cfg->head_dim & 1u) != 0u) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (cfg->rotary_dim > cfg->head_dim || (cfg->rotary_dim & 1u) != 0u) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (cfg->block_tokens == 0u || cfg->block_tokens > cfg->max_ctx_toks) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (cfg->max_ctx_toks == 0u || cfg->max_ctx_toks > Q4_SIVF_MAX_CTX_TOKENS) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (cfg->max_clusters < Q4_SIVF_MIN_CLUSTERS || cfg->max_clusters > Q4_SIVF_MAX_CLUSTERS) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (cfg->rope_layout != Q4_SIVF_ROPE_HALF_SPLIT &&
        cfg->rope_layout != Q4_SIVF_ROPE_INTERLEAVED) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (cfg->rotary_dim > 0u &&
        (sivf_f64_nonfinite(cfg->rope_theta) || cfg->rope_theta <= 1.0)) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (cfg->rebalance_iters > Q4_SIVF_MAX_REBALANCE_ITERS) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }

    uint64_t max_blks_u64 = ((uint64_t)cfg->max_ctx_toks + (uint64_t)cfg->block_tokens - 1ULL)
                          / (uint64_t)cfg->block_tokens;
    if (max_blks_u64 == 0ULL || max_blks_u64 > (uint64_t)Q4_SIVF_MAX_BLOCKS) {
        return Q4_SIVF_ERR_OVERFLOW;
    }
    return Q4_SIVF_OK;
}

int q4_sivf_plan_budget(const q4_sivf_config_t *cfg, q4_sivf_budget_plan_t *out_plan) {
    if (!cfg || !out_plan) return Q4_SIVF_ERR_INVALID_ARG;
    memset(out_plan, 0, sizeof(*out_plan));

    int vrc = q4_sivf_validate_config(cfg);
    if (vrc != Q4_SIVF_OK) return vrc;

    q4_sivf_ir_mask_t mask;
    int mrc = q4_sivf_build_nyquist_mask(cfg->head_dim, cfg->rotary_dim,
                                         cfg->rope_theta, cfg->block_tokens,
                                         cfg->rope_layout, &mask);
    if (mrc != Q4_SIVF_OK) return mrc;

    const uint64_t total_heads = (uint64_t)cfg->n_layers * (uint64_t)cfg->n_kv_heads;
    const uint64_t max_blks    = ((uint64_t)cfg->max_ctx_toks + (uint64_t)cfg->block_tokens - 1ULL)
                               / (uint64_t)cfg->block_tokens;
    const uint64_t m_c         = (uint64_t)cfg->max_clusters;
    const uint64_t n_ir        = (uint64_t)mask.n_ir_dims;
    const uint64_t q4_bytes    = (uint64_t)mask.packed_q4_bytes;

    uint64_t desc_per_head = 0ULL;
    uint64_t assign_per_head = 0ULL;
    uint64_t inv_per_head = 0ULL;
    uint64_t cent_per_head = 0ULL;
    uint64_t tmp0 = 0ULL;
    uint64_t tmp1 = 0ULL;

    /* Per-head descriptors: max_blks * (q4_bytes + 4 B for unit a_f16 & s_f16) */
    if (!sivf_add_u64(q4_bytes, 4ULL, &tmp0) ||
        !sivf_mul_u64(max_blks, tmp0, &desc_per_head)) {
        return Q4_SIVF_ERR_OVERFLOW;
    }
    assign_per_head = max_blks;

    /* Per-head inverted list: max_blks * 2 B (next_blk) + m_c * 6 B (head + count) */
    if (!sivf_mul_u64(max_blks, 2ULL, &tmp0) ||
        !sivf_mul_u64(m_c, 6ULL, &tmp1) ||
        !sivf_add_u64(tmp0, tmp1, &inv_per_head)) {
        return Q4_SIVF_ERR_OVERFLOW;
    }

    /* Per-head FP16 unit centroids: m_c * n_ir * 2 B */
    if (!sivf_mul_u64(m_c, n_ir, &tmp0) ||
        !sivf_mul_u64(tmp0, 2ULL, &cent_per_head)) {
        return Q4_SIVF_ERR_OVERFLOW;
    }

    uint64_t desc_b = 0ULL, assign_b = 0ULL, inv_b = 0ULL, cent_b = 0ULL;
    uint64_t ovh_b = 0ULL, core_b = 0ULL, total_b = 0ULL;

    if (!sivf_mul_u64(total_heads, desc_per_head, &desc_b) ||
        !sivf_mul_u64(total_heads, assign_per_head, &assign_b) ||
        !sivf_mul_u64(total_heads, inv_per_head, &inv_b) ||
        !sivf_mul_u64(total_heads, cent_per_head, &cent_b) ||
        !sivf_mul_u64(total_heads, (uint64_t)sizeof(q4_sivf_head_t), &tmp0) ||
        !sivf_add_u64(tmp0, (uint64_t)sizeof(struct q4_sivf_index), &ovh_b) ||
        !sivf_add_u64(desc_b, assign_b, &tmp0) ||
        !sivf_add_u64(tmp0, cent_b, &core_b) ||
        !sivf_add_u64(core_b, inv_b, &tmp0) ||
        !sivf_add_u64(tmp0, ovh_b, &total_b)) {
        return Q4_SIVF_ERR_OVERFLOW;
    }

    out_plan->n_layers                  = cfg->n_layers;
    out_plan->n_kv_heads                = cfg->n_kv_heads;
    out_plan->context_len_toks          = cfg->max_ctx_toks;
    out_plan->block_tokens              = cfg->block_tokens;
    out_plan->max_blocks_per_head       = (uint32_t)max_blks;
    out_plan->max_clusters              = cfg->max_clusters;
    out_plan->n_ir_dims                 = mask.n_ir_dims;
    out_plan->packed_q4_bytes_per_blk   = mask.packed_q4_bytes;
    out_plan->descriptors_bytes         = desc_b;
    out_plan->assignments_bytes         = assign_b;
    out_plan->inverted_list_bytes       = inv_b;
    out_plan->centroids_bytes           = cent_b;
    out_plan->overhead_bytes            = ovh_b;
    out_plan->core_index_bytes          = core_b;
    out_plan->total_allocated_bytes     = total_b;
    out_plan->core_index_mib            = (double)core_b / (1024.0 * 1024.0);
    out_plan->total_allocated_mib       = (double)total_b / (1024.0 * 1024.0);
    out_plan->compression_vs_card2_128k = (out_plan->total_allocated_mib > 0.0)
                                        ? (Q4_SIVF_CARD2_128K_MIB / out_plan->total_allocated_mib)
                                        : 0.0;
    out_plan->within_128k_22mib_cap     = (total_b <= Q4_SIVF_128K_DRAM_BUDGET_CAP_B);
    return Q4_SIVF_OK;
}

/* =========================================================================
 * 6. Lifecycle: Create, Destroy, Reset (Fail-Closed Partial-OOM Cleanup)
 * ========================================================================= */

static void sivf_head_reset_locked(q4_sivf_head_t *h, uint32_t n_ir_dims) {
    h->n_blocks          = 0u;
    h->n_active_clusters = 0u;
    h->rebalance_count   = 0ULL;
    for (uint32_t c = 0u; c < h->max_clusters; ++c) {
        h->cluster_head[c]  = Q4_SIVF_NONE_U16;
        h->cluster_count[c] = 0u;
    }
    memset(h->centroids_f16, 0, (size_t)h->max_clusters * (size_t)n_ir_dims * sizeof(uint16_t));
    atomic_store_explicit(&h->total_queries, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&h->total_centroids_scanned, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&h->total_blocks_scanned, 0ULL, memory_order_relaxed);
}

static void sivf_head_free(q4_sivf_head_t *h) {
    if (!h) return;
    if (h->rwlock_inited) {
        (void)pthread_rwlock_destroy(&h->rwlock);
        h->rwlock_inited = false;
    }
    free(h->blk_codes);
    free(h->blk_a_f16);
    free(h->blk_s_f16);
    free(h->blk_cluster);
    free(h->blk_next);
    free(h->centroids_f16);
    free(h->cluster_head);
    free(h->cluster_count);
    h->blk_codes     = NULL;
    h->blk_a_f16     = NULL;
    h->blk_s_f16     = NULL;
    h->blk_cluster   = NULL;
    h->blk_next      = NULL;
    h->centroids_f16 = NULL;
    h->cluster_head  = NULL;
    h->cluster_count = NULL;
}

q4_sivf_index_t *q4_sivf_create(const q4_sivf_config_t *cfg) {
    q4_sivf_budget_plan_t plan;
    if (q4_sivf_plan_budget(cfg, &plan) != Q4_SIVF_OK) {
        return NULL;
    }

    q4_sivf_index_t *idx = (q4_sivf_index_t *)calloc(1u, sizeof(*idx));
    if (!idx) return NULL;

    if (q4_sivf_build_nyquist_mask(cfg->head_dim, cfg->rotary_dim,
                                   cfg->rope_theta, cfg->block_tokens,
                                   cfg->rope_layout, &idx->ir_mask) != Q4_SIVF_OK) {
        free(idx);
        return NULL;
    }

    idx->n_layers                = cfg->n_layers;
    idx->n_kv_heads              = cfg->n_kv_heads;
    idx->max_blocks              = plan.max_blocks_per_head;
    idx->max_clusters            = cfg->max_clusters;
    idx->default_rebalance_iters = (cfg->rebalance_iters > 0u)
                                 ? cfg->rebalance_iters
                                 : Q4_SIVF_DEFAULT_REBALANCE_ITERS;
    idx->total_allocated_bytes   = plan.total_allocated_bytes;

    size_t total_heads = 0u;
    if (!sivf_mul_size((size_t)idx->n_layers, (size_t)idx->n_kv_heads, &total_heads)) {
        free(idx);
        return NULL;
    }

    idx->heads = (q4_sivf_head_t *)calloc(total_heads, sizeof(q4_sivf_head_t));
    if (!idx->heads) {
        free(idx);
        return NULL;
    }

    size_t codes_sz = 0u;
    size_t cent_elems = 0u;
    if (!sivf_mul_size((size_t)idx->max_blocks, (size_t)idx->ir_mask.packed_q4_bytes, &codes_sz) ||
        !sivf_mul_size((size_t)idx->max_clusters, (size_t)idx->ir_mask.n_ir_dims, &cent_elems)) {
        q4_sivf_destroy(idx);
        return NULL;
    }

    for (size_t hi = 0u; hi < total_heads; ++hi) {
        q4_sivf_head_t *h = &idx->heads[hi];
        h->max_blocks   = idx->max_blocks;
        h->max_clusters = idx->max_clusters;

        if (pthread_rwlock_init(&h->rwlock, NULL) != 0) {
            q4_sivf_destroy(idx);
            return NULL;
        }
        h->rwlock_inited = true;

        h->blk_codes     = (uint8_t *)calloc(codes_sz, 1u);
        h->blk_a_f16     = (uint16_t *)calloc((size_t)idx->max_blocks, sizeof(uint16_t));
        h->blk_s_f16     = (uint16_t *)calloc((size_t)idx->max_blocks, sizeof(uint16_t));
        h->blk_cluster   = (uint8_t *)calloc((size_t)idx->max_blocks, sizeof(uint8_t));
        h->blk_next      = (uint16_t *)calloc((size_t)idx->max_blocks, sizeof(uint16_t));
        h->centroids_f16 = (uint16_t *)calloc(cent_elems, sizeof(uint16_t));
        h->cluster_head  = (uint16_t *)calloc((size_t)idx->max_clusters, sizeof(uint16_t));
        h->cluster_count = (uint32_t *)calloc((size_t)idx->max_clusters, sizeof(uint32_t));

        if (!h->blk_codes || !h->blk_a_f16 || !h->blk_s_f16 || !h->blk_cluster ||
            !h->blk_next || !h->centroids_f16 || !h->cluster_head || !h->cluster_count) {
            q4_sivf_destroy(idx);
            return NULL;
        }
        sivf_head_reset_locked(h, idx->ir_mask.n_ir_dims);
    }

    return idx;
}

void q4_sivf_destroy(q4_sivf_index_t *idx) {
    if (!idx) return;
    if (idx->heads) {
        const size_t total_heads = (size_t)idx->n_layers * (size_t)idx->n_kv_heads;
        for (size_t hi = 0u; hi < total_heads; ++hi) {
            sivf_head_free(&idx->heads[hi]);
        }
        free(idx->heads);
    }
    free(idx);
}

static inline q4_sivf_head_t *sivf_get_head(q4_sivf_index_t *idx,
                                            uint32_t layer,
                                            uint32_t kv_head) {
    if (!idx || layer >= idx->n_layers || kv_head >= idx->n_kv_heads) return NULL;
    return &idx->heads[(size_t)layer * (size_t)idx->n_kv_heads + (size_t)kv_head];
}

int q4_sivf_reset_head(q4_sivf_index_t *idx, uint32_t layer, uint32_t kv_head) {
    q4_sivf_head_t *h = sivf_get_head(idx, layer, kv_head);
    if (!h) return Q4_SIVF_ERR_INVALID_ARG;
    if (pthread_rwlock_wrlock(&h->rwlock) != 0) return Q4_SIVF_ERR_INVALID_ARG;
    sivf_head_reset_locked(h, idx->ir_mask.n_ir_dims);
    (void)pthread_rwlock_unlock(&h->rwlock);
    return Q4_SIVF_OK;
}

void q4_sivf_reset(q4_sivf_index_t *idx) {
    if (!idx) return;
    for (uint32_t l = 0u; l < idx->n_layers; ++l) {
        for (uint32_t kh = 0u; kh < idx->n_kv_heads; ++kh) {
            (void)q4_sivf_reset_head(idx, l, kh);
        }
    }
}

uint64_t q4_sivf_allocated_bytes(const q4_sivf_index_t *idx) {
    return idx ? idx->total_allocated_bytes : 0ULL;
}

const q4_sivf_ir_mask_t *q4_sivf_get_ir_mask(const q4_sivf_index_t *idx) {
    return idx ? &idx->ir_mask : NULL;
}

/* =========================================================================
 * 7. Online Spherical K-Means Insertion & Deterministic Batch Rebalance
 * ========================================================================= */

static bool sivf_centroid_is_nonzero_f16(const uint16_t *c_f16, uint32_t n_ir) {
    for (uint32_t k = 0u; k < n_ir; ++k) {
        if ((c_f16[k] & 0x7FFFu) != 0u) return true;
    }
    return false;
}

static void sivf_write_unit_centroid_f16(const float *u_act, uint32_t n_ir, uint16_t *dst_f16) {
    double sum_sq = 0.0;
    for (uint32_t k = 0u; k < n_ir; ++k) {
        double v = (double)u_act[k];
        sum_sq += v * v;
    }
    double norm = sqrt(sum_sq);
    if (norm <= Q4_SIVF_NORM_FLOOR_D) {
        memset(dst_f16, 0, (size_t)n_ir * sizeof(uint16_t));
        return;
    }
    double inv_norm = 1.0 / norm;
    for (uint32_t k = 0u; k < n_ir; ++k) {
        dst_f16[k] = q4_sivf_f32_to_f16((float)((double)u_act[k] * inv_norm));
    }
}

/* Online MacQueen spherical k-means centroid update: mu <- norm(w * mu + x). */
static void sivf_online_update_centroid_f16(uint16_t *c_f16,
                                            uint32_t existing_count,
                                            const float *u_act,
                                            uint32_t n_ir) {
    if (existing_count == 0u || !sivf_centroid_is_nonzero_f16(c_f16, n_ir)) {
        sivf_write_unit_centroid_f16(u_act, n_ir, c_f16);
        return;
    }
    double acc[Q4_SIVF_MAX_HEAD_DIM];
    const double w = (double)existing_count;
    double sum_sq = 0.0;
    for (uint32_t k = 0u; k < n_ir; ++k) {
        double v = w * (double)q4_sivf_f16_to_f32(c_f16[k]) + (double)u_act[k];
        acc[k] = v;
        sum_sq += v * v;
    }
    double norm = sqrt(sum_sq);
    /* Fail closed on antipodal cancellation: preserve existing unit centroid cleanly. */
    if (sivf_f64_nonfinite(norm) || norm <= 1.0e-12) {
        return;
    }
    double inv_norm = 1.0 / norm;
    for (uint32_t k = 0u; k < n_ir; ++k) {
        c_f16[k] = q4_sivf_f32_to_f16((float)(acc[k] * inv_norm));
    }
}

int q4_sivf_add_block(q4_sivf_index_t *idx,
                      uint32_t layer,
                      uint32_t kv_head,
                      const float *block_k_mean_f32,
                      uint32_t *out_block_id_opt) {
    q4_sivf_head_t *h = sivf_get_head(idx, layer, kv_head);
    if (!h || !block_k_mean_f32) return Q4_SIVF_ERR_INVALID_ARG;

    const q4_sivf_ir_mask_t *mask = &idx->ir_mask;
    const uint32_t n_ir = mask->n_ir_dims;
    const uint32_t packed_bytes = mask->packed_q4_bytes;

    /* Quantize & validate BEFORE acquiring write lock so readers see zero lock delay
     * and invalid NaN/Inf inputs fail closed without touching lock or state! */
    uint8_t  codes_tmp[Q4_SIVF_MAX_HEAD_DIM / 2u];
    uint16_t a_f16 = 0u;
    uint16_t s_f16 = 0u;
    uint8_t  is_zero = 0u;
    float    u_act[Q4_SIVF_MAX_HEAD_DIM];

    int qrc = sivf_quant_pib_q4_core(mask, block_k_mean_f32, codes_tmp,
                                     &a_f16, &s_f16, NULL, NULL, &is_zero, u_act);
    if (qrc != Q4_SIVF_OK) return qrc;

    if (pthread_rwlock_wrlock(&h->rwlock) != 0) return Q4_SIVF_ERR_INVALID_ARG;

    if (h->n_blocks >= h->max_blocks) {
        (void)pthread_rwlock_unlock(&h->rwlock);
        return Q4_SIVF_ERR_FULL;
    }

    const uint32_t b = h->n_blocks;
    memcpy(h->blk_codes + (size_t)b * (size_t)packed_bytes, codes_tmp, packed_bytes);
    h->blk_a_f16[b] = a_f16;
    h->blk_s_f16[b] = s_f16;

    uint32_t assigned_c = 0u;
    if (is_zero != 0u) {
        /* Zero-norm block: attach to cluster 0 without corrupting any unit centroid. */
        if (h->n_active_clusters == 0u) {
            h->n_active_clusters = 1u;
            memset(h->centroids_f16, 0, (size_t)n_ir * sizeof(uint16_t));
            h->cluster_head[0]  = Q4_SIVF_NONE_U16;
            h->cluster_count[0] = 0u;
        }
        assigned_c = 0u;
    } else if (h->n_active_clusters == 1u &&
               !sivf_centroid_is_nonzero_f16(h->centroids_f16, n_ir)) {
        /* Cluster 0 only held prior zero-norm blocks: seed cluster 0 cleanly now. */
        assigned_c = 0u;
        sivf_write_unit_centroid_f16(u_act, n_ir, h->centroids_f16);
    } else if (h->n_active_clusters < h->max_clusters) {
        /* Seed next open cluster with unit vector u_act. */
        assigned_c = h->n_active_clusters++;
        h->cluster_head[assigned_c]  = Q4_SIVF_NONE_U16;
        h->cluster_count[assigned_c] = 0u;
        sivf_write_unit_centroid_f16(u_act, n_ir,
                                     h->centroids_f16 + (size_t)assigned_c * (size_t)n_ir);
    } else {
        /* All M_c clusters active: route to argmax cosine centroid + online spherical update. */
        float best_sim = -FLT_MAX;
        uint32_t best_c = 0u;
        for (uint32_t c = 0u; c < h->n_active_clusters; ++c) {
            float sim = sivf_dot_f32_f16(u_act,
                                         h->centroids_f16 + (size_t)c * (size_t)n_ir,
                                         n_ir);
            if (sim > best_sim) {
                best_sim = sim;
                best_c = c;
            }
        }
        assigned_c = best_c;
        sivf_online_update_centroid_f16(h->centroids_f16 + (size_t)assigned_c * (size_t)n_ir,
                                        h->cluster_count[assigned_c],
                                        u_act, n_ir);
    }

    h->blk_cluster[b]            = (uint8_t)assigned_c;
    h->blk_next[b]               = h->cluster_head[assigned_c];
    h->cluster_head[assigned_c]  = (uint16_t)b;
    h->cluster_count[assigned_c] += 1u;
    h->n_blocks                  = b + 1u;

    (void)pthread_rwlock_unlock(&h->rwlock);

    if (out_block_id_opt) {
        *out_block_id_opt = b;
    }
    return Q4_SIVF_OK;
}

int q4_sivf_add_tokens_mean(q4_sivf_index_t *idx,
                            uint32_t layer,
                            uint32_t kv_head,
                            const float *k_tokens_f32,
                            uint32_t n_toks,
                            uint32_t *out_block_id_opt) {
    if (!idx || !k_tokens_f32 || n_toks == 0u ||
        layer >= idx->n_layers || kv_head >= idx->n_kv_heads) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    const uint32_t hd = idx->ir_mask.head_dim;
    double mean_d[Q4_SIVF_MAX_HEAD_DIM];
    memset(mean_d, 0, (size_t)hd * sizeof(double));

    for (uint32_t t = 0u; t < n_toks; ++t) {
        const float *row = k_tokens_f32 + (size_t)t * (size_t)hd;
        for (uint32_t d = 0u; d < hd; ++d) {
            if (sivf_f32_nonfinite(row[d])) {
                return Q4_SIVF_ERR_NONFINITE;
            }
            mean_d[d] += (double)row[d];
        }
    }

    float mean_f[Q4_SIVF_MAX_HEAD_DIM];
    const double inv_n = 1.0 / (double)n_toks;
    for (uint32_t d = 0u; d < hd; ++d) {
        mean_f[d] = (float)(mean_d[d] * inv_n);
    }
    return q4_sivf_add_block(idx, layer, kv_head, mean_f, out_block_id_opt);
}

/* Deterministic batch spherical k-means (matches coherence-llm spherical_kmeans_per_head).
 * Caller MUST hold wrlock on h. Fail-closed on OOM before mutating h's cluster state. */
static int sivf_rebalance_head_locked(q4_sivf_head_t *h,
                                      const q4_sivf_ir_mask_t *mask,
                                      uint32_t n_iters) {
    const uint32_t n_blocks = h->n_blocks;
    const uint32_t n_ir     = mask->n_ir_dims;
    const uint32_t packed_b = mask->packed_q4_bytes;

    if (n_blocks == 0u) {
        h->n_active_clusters = 0u;
        for (uint32_t c = 0u; c < h->max_clusters; ++c) {
            h->cluster_head[c]  = Q4_SIVF_NONE_U16;
            h->cluster_count[c] = 0u;
        }
        return Q4_SIVF_OK;
    }

    const uint32_t c_eff = (h->max_clusters < n_blocks) ? h->max_clusters : n_blocks;
    const uint32_t iters = (n_iters == 0u) ? 1u
                         : ((n_iters > Q4_SIVF_MAX_REBALANCE_ITERS)
                            ? Q4_SIVF_MAX_REBALANCE_ITERS : n_iters);

    /* Allocate transient single-head scratch (~280 KiB max) BEFORE mutating head state. */
    size_t cent_elems = (size_t)c_eff * (size_t)n_ir;
    float    *cent_f32  = (float *)calloc(cent_elems, sizeof(float));
    float    *sum_f32   = (float *)calloc(cent_elems, sizeof(float));
    uint32_t *cnt_tmp   = (uint32_t *)calloc((size_t)c_eff, sizeof(uint32_t));
    uint8_t  *assign    = (uint8_t *)calloc((size_t)n_blocks, sizeof(uint8_t));
    float    *best_sims = (float *)calloc((size_t)n_blocks, sizeof(float));
    if (!cent_f32 || !sum_f32 || !cnt_tmp || !assign || !best_sims) {
        free(cent_f32);
        free(sum_f32);
        free(cnt_tmp);
        free(assign);
        free(best_sims);
        return Q4_SIVF_ERR_OOM;
    }

    /* Uniformly spaced deterministic seed indices matching torch.linspace(0, N-1, C).round(). */
    for (uint32_t c = 0u; c < c_eff; ++c) {
        uint32_t seed_b = 0u;
        if (c_eff > 1u) {
            double pos = (double)c * (double)(n_blocks - 1u) / (double)(c_eff - 1u);
            double fl = floor(pos);
            double frac = pos - fl;
            uint32_t idx_b = (uint32_t)fl;
            if (frac > 0.5 || (frac == 0.5 && (idx_b & 1u) != 0u)) {
                idx_b += 1u;
            }
            if (idx_b >= n_blocks) idx_b = n_blocks - 1u;
            seed_b = idx_b;
        }

        /* If seed_b is zero-norm, scan forward cleanly for a non-zero block if one exists. */
        uint32_t chosen = seed_b;
        for (uint32_t probe = 0u; probe < n_blocks; ++probe) {
            uint32_t cand = (seed_b + probe) % n_blocks;
            if (h->blk_a_f16[cand] != 0u || h->blk_s_f16[cand] != 0u) {
                chosen = cand;
                break;
            }
        }

        float *dst_c = cent_f32 + (size_t)c * (size_t)n_ir;
        sivf_dequant_active_from_packed(h->blk_codes + (size_t)chosen * (size_t)packed_b,
                                        n_ir, h->blk_a_f16[chosen], h->blk_s_f16[chosen], dst_c);
        double sq = 0.0;
        for (uint32_t k = 0u; k < n_ir; ++k) sq += (double)dst_c[k] * (double)dst_c[k];
        double nm = sqrt(sq);
        if (nm > Q4_SIVF_NORM_FLOOR_D) {
            float inv = (float)(1.0 / nm);
            for (uint32_t k = 0u; k < n_ir; ++k) dst_c[k] *= inv;
        }
    }

    float u_b[Q4_SIVF_MAX_HEAD_DIM];
    for (uint32_t it = 0u; it < iters; ++it) {
        memset(sum_f32, 0, cent_elems * sizeof(float));
        memset(cnt_tmp, 0, (size_t)c_eff * sizeof(uint32_t));

        for (uint32_t b = 0u; b < n_blocks; ++b) {
            if (h->blk_a_f16[b] == 0u && h->blk_s_f16[b] == 0u) {
                assign[b] = 0u;
                best_sims[b] = FLT_MAX;
                continue;
            }
            sivf_dequant_active_from_packed(h->blk_codes + (size_t)b * (size_t)packed_b,
                                            n_ir, h->blk_a_f16[b], h->blk_s_f16[b], u_b);
            float best_sim = -FLT_MAX;
            uint32_t best_c = 0u;
            for (uint32_t c = 0u; c < c_eff; ++c) {
                float sim = sivf_dot_f32_f32(u_b, cent_f32 + (size_t)c * (size_t)n_ir, n_ir);
                if (sim > best_sim) {
                    best_sim = sim;
                    best_c = c;
                }
            }
            assign[b] = (uint8_t)best_c;
            best_sims[b] = best_sim;
            cnt_tmp[best_c] += 1u;
            float *sc = sum_f32 + (size_t)best_c * (size_t)n_ir;
            for (uint32_t k = 0u; k < n_ir; ++k) {
                sc[k] += u_b[k];
            }
        }

        for (uint32_t c = 0u; c < c_eff; ++c) {
            if (cnt_tmp[c] == 0u) {
                /* Deterministic empty-cluster outlier re-seeding:
                 * claim the worst-represented non-zero block (minimum cosine to its centroid)
                 * on non-final iterations so rare semantic needles never lose cluster coverage. */
                if (it + 1u < iters) {
                    float min_sim = FLT_MAX;
                    uint32_t worst_b = n_blocks;
                    for (uint32_t b = 0u; b < n_blocks; ++b) {
                        if (best_sims[b] < min_sim) {
                            min_sim = best_sims[b];
                            worst_b = b;
                        }
                    }
                    if (worst_b < n_blocks) {
                        best_sims[worst_b] = FLT_MAX;
                        float *dst_c = cent_f32 + (size_t)c * (size_t)n_ir;
                        sivf_dequant_active_from_packed(
                            h->blk_codes + (size_t)worst_b * (size_t)packed_b,
                            n_ir, h->blk_a_f16[worst_b], h->blk_s_f16[worst_b], dst_c);
                        double sq = 0.0;
                        for (uint32_t k = 0u; k < n_ir; ++k) {
                            sq += (double)dst_c[k] * (double)dst_c[k];
                        }
                        double nm = sqrt(sq);
                        if (nm > Q4_SIVF_NORM_FLOOR_D) {
                            float inv = (float)(1.0 / nm);
                            for (uint32_t k = 0u; k < n_ir; ++k) dst_c[k] *= inv;
                        }
                    }
                }
                continue;
            }
            const float *sc = sum_f32 + (size_t)c * (size_t)n_ir;
            double sq = 0.0;
            for (uint32_t k = 0u; k < n_ir; ++k) sq += (double)sc[k] * (double)sc[k];
            double nm = sqrt(sq);
            if (nm > 1.0e-12) {
                float inv = (float)(1.0 / nm);
                float *dst_c = cent_f32 + (size_t)c * (size_t)n_ir;
                for (uint32_t k = 0u; k < n_ir; ++k) dst_c[k] = sc[k] * inv;
            }
        }
    }

    /* Commit FP16 unit centroids and ascending-order inverted lists atomically under wrlock. */
    for (uint32_t c = 0u; c < c_eff; ++c) {
        sivf_write_unit_centroid_f16(cent_f32 + (size_t)c * (size_t)n_ir, n_ir,
                                     h->centroids_f16 + (size_t)c * (size_t)n_ir);
    }
    if (c_eff < h->max_clusters) {
        memset(h->centroids_f16 + (size_t)c_eff * (size_t)n_ir, 0,
               (size_t)(h->max_clusters - c_eff) * (size_t)n_ir * sizeof(uint16_t));
    }

    for (uint32_t c = 0u; c < h->max_clusters; ++c) {
        h->cluster_head[c]  = Q4_SIVF_NONE_U16;
        h->cluster_count[c] = 0u;
    }

    /* Reverse prepend so every cluster's inverted list traverses block IDs in ascending order! */
    for (uint32_t rev = n_blocks; rev > 0u; --rev) {
        uint32_t b = rev - 1u;
        uint32_t c = (uint32_t)assign[b];
        h->blk_cluster[b]   = (uint8_t)c;
        h->blk_next[b]      = h->cluster_head[c];
        h->cluster_head[c]  = (uint16_t)b;
        h->cluster_count[c] += 1u;
    }

    h->n_active_clusters = c_eff;
    h->rebalance_count  += 1ULL;

    free(cent_f32);
    free(sum_f32);
    free(cnt_tmp);
    free(assign);
    free(best_sims);
    return Q4_SIVF_OK;
}

int q4_sivf_rebalance_head(q4_sivf_index_t *idx,
                           uint32_t layer,
                           uint32_t kv_head,
                           uint32_t n_iters) {
    q4_sivf_head_t *h = sivf_get_head(idx, layer, kv_head);
    if (!h) return Q4_SIVF_ERR_INVALID_ARG;
    uint32_t iters = (n_iters == 0u) ? idx->default_rebalance_iters : n_iters;
    if (iters > Q4_SIVF_MAX_REBALANCE_ITERS) return Q4_SIVF_ERR_INVALID_ARG;

    if (pthread_rwlock_wrlock(&h->rwlock) != 0) return Q4_SIVF_ERR_INVALID_ARG;
    int rc = sivf_rebalance_head_locked(h, &idx->ir_mask, iters);
    (void)pthread_rwlock_unlock(&h->rwlock);
    return rc;
}

int q4_sivf_rebalance_all(q4_sivf_index_t *idx, uint32_t n_iters) {
    if (!idx) return Q4_SIVF_ERR_INVALID_ARG;
    uint32_t iters = (n_iters == 0u) ? idx->default_rebalance_iters : n_iters;
    if (iters > Q4_SIVF_MAX_REBALANCE_ITERS) return Q4_SIVF_ERR_INVALID_ARG;

    for (uint32_t l = 0u; l < idx->n_layers; ++l) {
        for (uint32_t kh = 0u; kh < idx->n_kv_heads; ++kh) {
            int rc = q4_sivf_rebalance_head(idx, l, kh, iters);
            if (rc != Q4_SIVF_OK) return rc;
        }
    }
    return Q4_SIVF_OK;
}

int q4_sivf_build_head_batch(q4_sivf_index_t *idx,
                             uint32_t layer,
                             uint32_t kv_head,
                             const float *block_means_f32,
                             uint32_t n_blocks,
                             uint32_t n_iters) {
    q4_sivf_head_t *h = sivf_get_head(idx, layer, kv_head);
    if (!h) return Q4_SIVF_ERR_INVALID_ARG;
    if (n_blocks > h->max_blocks) return Q4_SIVF_ERR_FULL;
    if (n_blocks > 0u && !block_means_f32) return Q4_SIVF_ERR_INVALID_ARG;
    uint32_t iters = (n_iters == 0u) ? idx->default_rebalance_iters : n_iters;
    if (iters > Q4_SIVF_MAX_REBALANCE_ITERS) return Q4_SIVF_ERR_INVALID_ARG;

    const q4_sivf_ir_mask_t *mask = &idx->ir_mask;
    const uint32_t hd = mask->head_dim;
    const uint32_t packed_b = mask->packed_q4_bytes;

    /* Pre-validate finiteness BEFORE acquiring wrlock so any NaN/Inf leaves head untouched! */
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        if (sivf_buf_has_nonfinite(block_means_f32 + (size_t)b * (size_t)hd, hd)) {
            return Q4_SIVF_ERR_NONFINITE;
        }
    }

    if (pthread_rwlock_wrlock(&h->rwlock) != 0) return Q4_SIVF_ERR_INVALID_ARG;

    sivf_head_reset_locked(h, mask->n_ir_dims);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const float *row = block_means_f32 + (size_t)b * (size_t)hd;
        int qrc = sivf_quant_pib_q4_core(mask, row,
                                         h->blk_codes + (size_t)b * (size_t)packed_b,
                                         &h->blk_a_f16[b], &h->blk_s_f16[b],
                                         NULL, NULL, NULL, NULL);
        if (qrc != Q4_SIVF_OK) {
            sivf_head_reset_locked(h, mask->n_ir_dims);
            (void)pthread_rwlock_unlock(&h->rwlock);
            return qrc;
        }
    }
    h->n_blocks = n_blocks;
    int rc = sivf_rebalance_head_locked(h, mask, iters);
    if (rc != Q4_SIVF_OK) {
        /* Fail closed: ensure inverted lists are still consistent if rebalance OOMs. */
        sivf_head_reset_locked(h, mask->n_ir_dims);
    }

    (void)pthread_rwlock_unlock(&h->rwlock);
    return rc;
}

/* =========================================================================
 * 8. Zero-Malloc Deterministic Top-K Min-Heap & Query Execution
 * ========================================================================= */

/* True iff (s_a, id_a) is strictly better than (s_b, id_b) for descending top-k. */
static inline bool sivf_entry_better(float s_a, uint32_t id_a, float s_b, uint32_t id_b) {
    return (s_a > s_b) || (s_a == s_b && id_a < id_b);
}

/* Min-heap invariant: heap[0] is the WORST element among the current top-k. */
static void sivf_heap_sift_down(uint32_t *ids, float *scores, uint32_t size, uint32_t pos) {
    while (true) {
        uint32_t left = (pos * 2u) + 1u;
        if (left >= size) break;
        uint32_t right = left + 1u;
        uint32_t worst = left;
        if (right < size && sivf_entry_better(scores[left], ids[left], scores[right], ids[right])) {
            worst = right;
        }
        if (sivf_entry_better(scores[worst], ids[worst], scores[pos], ids[pos])) {
            break;
        }
        uint32_t tid = ids[pos];
        float    tsc = scores[pos];
        ids[pos]     = ids[worst];
        scores[pos]  = scores[worst];
        ids[worst]   = tid;
        scores[worst] = tsc;
        pos = worst;
    }
}

static void sivf_heap_push(uint32_t *ids,
                           float *scores,
                           uint32_t *cur_size,
                           uint32_t cap,
                           uint32_t id,
                           float score) {
    uint32_t sz = *cur_size;
    if (sz < cap) {
        uint32_t pos = sz;
        ids[pos]    = id;
        scores[pos] = score;
        *cur_size   = sz + 1u;
        while (pos > 0u) {
            uint32_t par = (pos - 1u) / 2u;
            if (sivf_entry_better(scores[pos], ids[pos], scores[par], ids[par])) {
                break;
            }
            uint32_t tid = ids[par];
            float    tsc = scores[par];
            ids[par]     = ids[pos];
            scores[par]  = scores[pos];
            ids[pos]     = tid;
            scores[pos]  = tsc;
            pos = par;
        }
    } else if (cap > 0u && sivf_entry_better(score, id, scores[0], ids[0])) {
        ids[0]    = id;
        scores[0] = score;
        sivf_heap_sift_down(ids, scores, cap, 0u);
    }
}

/* Sort min-heap in-place into deterministic descending-score / ascending-id order! */
static void sivf_heap_finalize_desc(uint32_t *ids, float *scores, uint32_t size) {
    for (uint32_t end = size; end > 1u; --end) {
        uint32_t last = end - 1u;
        uint32_t tid = ids[0];
        float    tsc = scores[0];
        ids[0]       = ids[last];
        scores[0]    = scores[last];
        ids[last]    = tid;
        scores[last] = tsc;
        sivf_heap_sift_down(ids, scores, last, 0u);
    }
}

typedef struct sivf_q_group_scratch_s {
    float q_act[Q4_SIVF_MAX_GQA_GROUP][Q4_SIVF_MAX_HEAD_DIM];
    float q_even[Q4_SIVF_MAX_GQA_GROUP][Q4_SIVF_MAX_HEAD_DIM / 2u];
    float q_odd[Q4_SIVF_MAX_GQA_GROUP][Q4_SIVF_MAX_HEAD_DIM / 2u];
    float q_last[Q4_SIVF_MAX_GQA_GROUP];
    float q_sum[Q4_SIVF_MAX_GQA_GROUP];
    bool  q_valid[Q4_SIVF_MAX_GQA_GROUP];
} sivf_q_group_scratch_t;

/* Score one Pi_B Q_4 block against GQA group [0..n_g-1] taking max cosine across heads. */
static inline float sivf_score_block_gqa(const q4_sivf_head_t *h,
                                         uint32_t b,
                                         uint32_t packed_b,
                                         uint32_t n_pairs,
                                         bool has_odd,
                                         uint32_t n_g,
                                         const sivf_q_group_scratch_t *qg) {
    const uint16_t a_f16 = h->blk_a_f16[b];
    const uint16_t s_f16 = h->blk_s_f16[b];
    if (a_f16 == 0u && s_f16 == 0u) {
        return 0.0f;
    }
    const float a = q4_sivf_f16_to_f32(a_f16);
    const float s = q4_sivf_f16_to_f32(s_f16);
    const uint8_t *codes = h->blk_codes + (size_t)b * (size_t)packed_b;

    float best = -FLT_MAX;
    bool any_valid = false;
    for (uint32_t g = 0u; g < n_g; ++g) {
        if (!qg->q_valid[g]) continue;
        any_valid = true;
        float qdot = sivf_dot_split_q_pib_q4(qg->q_even[g], qg->q_odd[g], codes,
                                             n_pairs, has_odd, qg->q_last[g]);
        float sc = a * qg->q_sum[g] + s * qdot;
        if (sc > best) best = sc;
    }
    return any_valid ? best : 0.0f;
}

static int sivf_query_gqa_impl(q4_sivf_index_t *idx,
                               uint32_t layer,
                               uint32_t kv_head,
                               const float *q_pre_rope_gqa,
                               uint32_t n_q_heads_in_group,
                               bool use_ivf,
                               uint32_t n_probe,
                               uint32_t topk,
                               uint32_t *out_block_ids,
                               float *out_scores_opt,
                               q4_sivf_query_stats_t *out_stats_opt) {
    q4_sivf_head_t *h = sivf_get_head(idx, layer, kv_head);
    if (!h || !q_pre_rope_gqa) return Q4_SIVF_ERR_INVALID_ARG;
    if (n_q_heads_in_group == 0u || n_q_heads_in_group > Q4_SIVF_MAX_GQA_GROUP) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (use_ivf && n_probe == 0u) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (topk > 0u && !out_block_ids) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }
    if (!out_scores_opt && topk > Q4_SIVF_QUERY_STACK_SCORE_CAP) {
        return Q4_SIVF_ERR_INVALID_ARG;
    }

    const q4_sivf_ir_mask_t *mask = &idx->ir_mask;
    const uint32_t hd       = mask->head_dim;
    const uint32_t n_ir     = mask->n_ir_dims;
    const uint32_t n_pairs  = n_ir / 2u;
    const bool     has_odd  = (n_ir & 1u) != 0u;
    const uint32_t packed_b = mask->packed_q4_bytes;

    /* Pre-validate and normalize all GQA query heads ONCE on stack (ZERO malloc!). */
    sivf_q_group_scratch_t qg_scr;
    bool any_q_valid = false;

    for (uint32_t g = 0u; g < n_q_heads_in_group; ++g) {
        const float *qg_vec = q_pre_rope_gqa + (size_t)g * (size_t)hd;
        if (sivf_buf_has_nonfinite(qg_vec, hd)) {
            return Q4_SIVF_ERR_NONFINITE;
        }
        qg_scr.q_valid[g] = sivf_prepare_query_vec(mask, qg_vec,
                                                   qg_scr.q_act[g],
                                                   qg_scr.q_even[g],
                                                   qg_scr.q_odd[g],
                                                   &qg_scr.q_last[g],
                                                   &qg_scr.q_sum[g]);
        if (qg_scr.q_valid[g]) any_q_valid = true;
    }

    float stack_scores[Q4_SIVF_QUERY_STACK_SCORE_CAP];
    float *heap_scores = out_scores_opt ? out_scores_opt : stack_scores;

    if (pthread_rwlock_rdlock(&h->rwlock) != 0) return Q4_SIVF_ERR_INVALID_ARG;

    const uint32_t total_blocks    = h->n_blocks;
    const uint32_t active_clusters = h->n_active_clusters;
    const uint32_t k_eff = (topk < total_blocks) ? topk : total_blocks;

    uint32_t clusters_probed = 0u;
    uint32_t scanned_blocks  = 0u;
    uint32_t heap_sz         = 0u;

    if (total_blocks > 0u && k_eff > 0u) {
        if (!use_ivf || active_clusters == 0u) {
            /* Full linear scan reference over all Pi_B Q_4 blocks. */
            for (uint32_t b = 0u; b < total_blocks; ++b) {
                float sc = sivf_score_block_gqa(h, b, packed_b, n_pairs, has_odd,
                                                n_q_heads_in_group, &qg_scr);
                sivf_heap_push(out_block_ids, heap_scores, &heap_sz, k_eff, b, sc);
            }
            scanned_blocks = total_blocks;
        } else {
            /* Level 1: score all active unit centroids -> select top p_eff clusters. */
            const uint32_t p_eff = (n_probe < active_clusters) ? n_probe : active_clusters;
            clusters_probed = p_eff;

            uint32_t top_c_ids[Q4_SIVF_MAX_CLUSTERS];
            float    top_c_sc[Q4_SIVF_MAX_CLUSTERS];
            uint32_t c_heap_sz = 0u;

            for (uint32_t c = 0u; c < active_clusters; ++c) {
                float c_sc = 0.0f;
                if (any_q_valid) {
                    const uint16_t *cent = h->centroids_f16 + (size_t)c * (size_t)n_ir;
                    float best = -FLT_MAX;
                    for (uint32_t g = 0u; g < n_q_heads_in_group; ++g) {
                        if (!qg_scr.q_valid[g]) continue;
                        float dot = sivf_dot_f32_f16(qg_scr.q_act[g], cent, n_ir);
                        if (dot > best) best = dot;
                    }
                    c_sc = best;
                }
                sivf_heap_push(top_c_ids, top_c_sc, &c_heap_sz, p_eff, c, c_sc);
            }
            sivf_heap_finalize_desc(top_c_ids, top_c_sc, c_heap_sz);

            /* Level 2: score ONLY member blocks in the p_eff probed clusters! */
            for (uint32_t ci = 0u; ci < c_heap_sz; ++ci) {
                uint32_t c = top_c_ids[ci];
                uint16_t cur = h->cluster_head[c];
                uint32_t guard = 0u;
                while (cur != Q4_SIVF_NONE_U16 && guard < total_blocks) {
                    uint32_t b = (uint32_t)cur;
                    float sc = sivf_score_block_gqa(h, b, packed_b, n_pairs, has_odd,
                                                    n_q_heads_in_group, &qg_scr);
                    sivf_heap_push(out_block_ids, heap_scores, &heap_sz, k_eff, b, sc);
                    scanned_blocks++;
                    cur = h->blk_next[b];
                    guard++;
                }
            }
        }
        sivf_heap_finalize_desc(out_block_ids, heap_scores, heap_sz);
    }

    const uint32_t cent_scanned = (use_ivf && total_blocks > 0u && k_eff > 0u) ? active_clusters : 0u;
    if (use_ivf) {
        (void)atomic_fetch_add_explicit(&h->total_queries, 1ULL, memory_order_relaxed);
        (void)atomic_fetch_add_explicit(&h->total_centroids_scanned,
                                        (uint64_t)cent_scanned, memory_order_relaxed);
        (void)atomic_fetch_add_explicit(&h->total_blocks_scanned,
                                        (uint64_t)scanned_blocks, memory_order_relaxed);
    }

    (void)pthread_rwlock_unlock(&h->rwlock);

    if (out_stats_opt) {
        const uint32_t total_nodes = cent_scanned + scanned_blocks;
        out_stats_opt->total_blocks        = total_blocks;
        out_stats_opt->active_clusters     = active_clusters;
        out_stats_opt->clusters_probed     = clusters_probed;
        out_stats_opt->scanned_blocks      = scanned_blocks;
        out_stats_opt->total_nodes_scanned = total_nodes;
        out_stats_opt->returned_blocks     = heap_sz;
        out_stats_opt->scan_reduction_x    = (total_nodes > 0u)
                                           ? ((double)total_blocks / (double)total_nodes)
                                           : 0.0;
    }
    return Q4_SIVF_OK;
}

int q4_sivf_query_gqa(q4_sivf_index_t *idx,
                      uint32_t layer,
                      uint32_t kv_head,
                      const float *q_pre_rope_gqa,
                      uint32_t n_q_heads_in_group,
                      uint32_t n_probe,
                      uint32_t topk,
                      uint32_t *out_block_ids,
                      float *out_scores_opt,
                      q4_sivf_query_stats_t *out_stats_opt) {
    return sivf_query_gqa_impl(idx, layer, kv_head, q_pre_rope_gqa,
                               n_q_heads_in_group, true, n_probe, topk,
                               out_block_ids, out_scores_opt, out_stats_opt);
}

int q4_sivf_query_head(q4_sivf_index_t *idx,
                       uint32_t layer,
                       uint32_t kv_head,
                       const float *q_pre_rope,
                       uint32_t n_probe,
                       uint32_t topk,
                       uint32_t *out_block_ids,
                       float *out_scores_opt,
                       q4_sivf_query_stats_t *out_stats_opt) {
    return sivf_query_gqa_impl(idx, layer, kv_head, q_pre_rope,
                               1u, true, n_probe, topk,
                               out_block_ids, out_scores_opt, out_stats_opt);
}

int q4_sivf_query_gqa_linear(q4_sivf_index_t *idx,
                             uint32_t layer,
                             uint32_t kv_head,
                             const float *q_pre_rope_gqa,
                             uint32_t n_q_heads_in_group,
                             uint32_t topk,
                             uint32_t *out_block_ids,
                             float *out_scores_opt,
                             q4_sivf_query_stats_t *out_stats_opt) {
    return sivf_query_gqa_impl(idx, layer, kv_head, q_pre_rope_gqa,
                               n_q_heads_in_group, false, 1u, topk,
                               out_block_ids, out_scores_opt, out_stats_opt);
}

/* =========================================================================
 * 9. Thread-Safe Inspection & Diagnostics
 * ========================================================================= */

int q4_sivf_get_head_stats(q4_sivf_index_t *idx,
                           uint32_t layer,
                           uint32_t kv_head,
                           q4_sivf_head_stats_t *out_stats) {
    q4_sivf_head_t *h = sivf_get_head(idx, layer, kv_head);
    if (!h || !out_stats) return Q4_SIVF_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));

    if (pthread_rwlock_rdlock(&h->rwlock) != 0) return Q4_SIVF_ERR_INVALID_ARG;

    out_stats->n_blocks        = h->n_blocks;
    out_stats->max_blocks      = h->max_blocks;
    out_stats->active_clusters = h->n_active_clusters;
    out_stats->max_clusters    = h->max_clusters;
    out_stats->rebalance_count = h->rebalance_count;

    if (h->n_active_clusters > 0u) {
        uint32_t min_sz = UINT32_MAX;
        uint32_t max_sz = 0u;
        for (uint32_t c = 0u; c < h->n_active_clusters; ++c) {
            uint32_t cnt = h->cluster_count[c];
            if (cnt < min_sz) min_sz = cnt;
            if (cnt > max_sz) max_sz = cnt;
        }
        out_stats->min_cluster_size = min_sz;
        out_stats->max_cluster_size = max_sz;
    }

    out_stats->total_queries           = atomic_load_explicit(&h->total_queries, memory_order_relaxed);
    out_stats->total_centroids_scanned = atomic_load_explicit(&h->total_centroids_scanned, memory_order_relaxed);
    out_stats->total_blocks_scanned    = atomic_load_explicit(&h->total_blocks_scanned, memory_order_relaxed);

    (void)pthread_rwlock_unlock(&h->rwlock);
    return Q4_SIVF_OK;
}

int q4_sivf_dequant_block(q4_sivf_index_t *idx,
                          uint32_t layer,
                          uint32_t kv_head,
                          uint32_t block_id,
                          float *out_unit_vec_head_dim) {
    q4_sivf_head_t *h = sivf_get_head(idx, layer, kv_head);
    if (!h || !out_unit_vec_head_dim) return Q4_SIVF_ERR_INVALID_ARG;

    const q4_sivf_ir_mask_t *mask = &idx->ir_mask;
    const uint32_t n_ir = mask->n_ir_dims;
    const uint32_t hd   = mask->head_dim;
    if (pthread_rwlock_rdlock(&h->rwlock) != 0) return Q4_SIVF_ERR_INVALID_ARG;

    if (block_id >= h->n_blocks) {
        (void)pthread_rwlock_unlock(&h->rwlock);
        return Q4_SIVF_ERR_RANGE;
    }

    float act[Q4_SIVF_MAX_HEAD_DIM] = { 0.0f };
    sivf_dequant_active_from_packed(h->blk_codes + (size_t)block_id * (size_t)mask->packed_q4_bytes,
                                    n_ir,
                                    h->blk_a_f16[block_id], h->blk_s_f16[block_id], act);
    (void)pthread_rwlock_unlock(&h->rwlock);

    memset(out_unit_vec_head_dim, 0, (size_t)hd * sizeof(float));
    for (uint32_t k = 0u; k < n_ir; ++k) {
        out_unit_vec_head_dim[mask->active_idx[k]] = act[k];
    }
    return Q4_SIVF_OK;
}

int q4_sivf_get_centroid(q4_sivf_index_t *idx,
                         uint32_t layer,
                         uint32_t kv_head,
                         uint32_t cluster_id,
                         float *out_unit_vec_head_dim,
                         uint32_t *out_member_count_opt) {
    q4_sivf_head_t *h = sivf_get_head(idx, layer, kv_head);
    if (!h || !out_unit_vec_head_dim) return Q4_SIVF_ERR_INVALID_ARG;

    const q4_sivf_ir_mask_t *mask = &idx->ir_mask;
    const uint32_t n_ir = mask->n_ir_dims;
    const uint32_t hd   = mask->head_dim;
    if (pthread_rwlock_rdlock(&h->rwlock) != 0) return Q4_SIVF_ERR_INVALID_ARG;

    if (cluster_id >= h->n_active_clusters) {
        (void)pthread_rwlock_unlock(&h->rwlock);
        return Q4_SIVF_ERR_RANGE;
    }

    const uint16_t *src = h->centroids_f16 + (size_t)cluster_id * (size_t)n_ir;
    float act[Q4_SIVF_MAX_HEAD_DIM] = { 0.0f };
    for (uint32_t k = 0u; k < n_ir; ++k) {
        act[k] = q4_sivf_f16_to_f32(src[k]);
    }
    uint32_t cnt = h->cluster_count[cluster_id];
    (void)pthread_rwlock_unlock(&h->rwlock);

    memset(out_unit_vec_head_dim, 0, (size_t)hd * sizeof(float));
    for (uint32_t k = 0u; k < n_ir; ++k) {
        out_unit_vec_head_dim[mask->active_idx[k]] = act[k];
    }
    if (out_member_count_opt) {
        *out_member_count_opt = cnt;
    }
    return Q4_SIVF_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
