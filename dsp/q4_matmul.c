/* q4_matmul.c - Unified parallel matrix-vector & matrix-matrix dispatcher.
 *   Stage 1: Exact scalar C11 reference (Q4_STEP_FLAG_REF_C_KERNELS) — 0-bit-diff parity.
 *   Stage 2: Deep-HMX FP16 K<=1024-chained GEMM (:deep, 26.97 TFLOPS) for batch_k >= 16
 *            with direct HVX 0-ULP magic-bias unpack & single-insn vdeal(-2) unpack.
 *   Stage 3: 8-thread Hexagon v81 HVX .S kernels — ZERO scalar fallback on:
 *            - Native Harmony Q4_LAYOUT_HVX_TILE32 (Q8/W6/W4/W3/W2_G64, W1_SIGN)
 *              incl. dense, MoE, shared, lm_head, shortlist rerank, HMX tail rows,
 *              MTP blk.40 fused eh_proj column slices, and DFlash2 (B=8).
 *            - Uncompressed F32, BF16 (exact qf32 w/ FP32 acts!), F16.
 *            - Legacy GGML HVX_PLANAR & GGML_RAW: Q8_0, Q4_0, IQ4_NL, IQ4_XS,
 *              Q4_K, Q5_K, Q6_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S.
 *   Safety:  Supports Q4_STEP_FLAG_NOP_PERTURB conservative timing variant (#23 3d).
 *            NO qf32 branch PHIs in C code (#34016 erratum).
 *            Tracks non-ref scalar fallbacks via ctx->{scalar,tile32_scalar}_fallbacks
 *            exported in q4_prof_t.{scalar_fallbacks,tile32_scalar_fallbacks}.
 */
#include "q4_dsp_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef __hexagon__
static inline float q4_exp2_neg_i32(int32_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float q4_exp2_neg(int8_t bias) {
    return q4_exp2_neg_i32((int32_t)bias);
}

static inline uint16_t rd_u16_m(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t rd_u32_m(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void get_scale_min_k4_m(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63u);
        *m = (uint8_t)(q[j + 4] & 63u);
    } else {
        *d = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j] >> 6) << 4));
    }
}

static inline uint16_t q4_clamp_f32_to_f16(float v) {
    /* Clamp FP16 inputs below +/-65504 per llama.cpp#32198 erratum. */
    if (v >  65500.0f) v =  65500.0f;
    if (v < -65500.0f) v = -65500.0f;
    return q4_f32_to_f16_bits(v);
}

static inline uint64_t q4_sm64_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void q4_note_scalar_fallback(q4_engine_ctx_t *ctx, uint8_t layout_mode,
                                           uint16_t qtype, uint32_t count) {
    if (!ctx || count == 0u) return;
    if (layout_mode == Q4_LAYOUT_HVX_TILE32 || qtype == Q4_QT_HVX_W1_SIGN) {
        __atomic_fetch_add(&ctx->tile32_scalar_fallbacks, count, __ATOMIC_RELAXED);
    } else {
        __atomic_fetch_add(&ctx->scalar_fallbacks, count, __ATOMIC_RELAXED);
    }
}

/* Fast 128B-aligned HVX FWHT-64 (supports canonical/SplitMix64 Rademacher & Rudin-Shapiro signs). */
static void q4_fwht64_apply_hvx(float *x, uint32_t k_cols, uint32_t tflags, uint32_t fwht_seed) {
    if (tflags & Q4_TFLAG_FWHT_RUDIN_SHAPIRO) {
        float sg[64];
        for (uint32_t i = 0u; i < 64u; i++) {
            sg[i] = (__builtin_popcount(i & (i >> 1)) & 1) ? -1.0f : 1.0f;
        }
        for (uint32_t off = 0u; off < k_cols; off += 64u) {
            for (uint32_t i = 0u; i < 64u; i++) x[off + i] *= sg[i];
        }
    } else if ((tflags & Q4_TFLAG_FWHT_SIGNS) && fwht_seed == Q4_FWHT_SEED_CANONICAL) {
        float sg[64];
        for (uint32_t i = 0u; i < 64u; i++) {
            sg[i] = ((Q4_FWHT_SIGN_LO >> i) & 1ULL) ? -1.0f : 1.0f;
        }
        for (uint32_t off = 0u; off < k_cols; off += 64u) {
            for (uint32_t i = 0u; i < 64u; i++) x[off + i] *= sg[i];
        }
    } else if ((tflags & Q4_TFLAG_FWHT_SIGNS) && fwht_seed != 0u) {
        float sg[64];
        uint64_t st = (uint64_t)fwht_seed;
        for (uint32_t i = 0u; i < 64u; i++) {
            sg[i] = (q4_sm64_next(&st) & 1ULL) ? -1.0f : 1.0f;
        }
        for (uint32_t off = 0u; off < k_cols; off += 64u) {
            for (uint32_t i = 0u; i < 64u; i++) x[off + i] *= sg[i];
        }
    }
    q4_hvx_fwht64_f32_v81(x, k_cols >> 6);
}

static inline int q4_can_tile32_slice(uint16_t qtype, uint8_t layout_mode,
                                      const uint8_t *base, uint32_t K,
                                      uint32_t c_start, uint32_t c_count) {
    if (layout_mode != Q4_LAYOUT_HVX_TILE32 || !base || c_count == 0u) return 0;
    if (((uintptr_t)base & 127u) != 0u) return 0;
    if (c_start + c_count > K) return 0;
    if (q4_tile32_bytes(qtype, K) == 0u) return 0;
    if (qtype == Q4_QT_HVX_Q8_G64 || qtype == Q4_QT_HVX_W4_G64) {
        return ((c_start & 255u) == 0u && (c_count & 255u) == 0u) ? 1 : 0;
    }
    return ((c_start & 511u) == 0u && (c_count & 511u) == 0u) ? 1 : 0;
}

static inline int q4_can_legacy_hvx_slice(uint16_t qtype, uint8_t layout_mode,
                                          const uint32_t *plane_off, uint32_t K,
                                          uint32_t c_start, uint32_t c_count,
                                          int has_vtcm) {
    if (layout_mode != Q4_LAYOUT_HVX_PLANAR && layout_mode != Q4_LAYOUT_GGML_RAW) return 0;
    if (layout_mode == Q4_LAYOUT_HVX_PLANAR && !plane_off) return 0;
    if (c_count == 0u || c_start + c_count > K) return 0;
    if ((K & 255u) != 0u || (c_start & 255u) != 0u || (c_count & 255u) != 0u) return 0;
    switch (qtype) {
        case Q4_QT_Q8_0:
        case Q4_QT_Q4_0:
        case Q4_QT_IQ4_NL:
        case Q4_QT_IQ4_XS:
        case Q4_QT_Q4_K:
        case Q4_QT_Q5_K:
        case Q4_QT_Q6_K:
            return 1;
        case Q4_QT_IQ3_S:
        case Q4_QT_IQ3_XXS:
        case Q4_QT_IQ2_S:
        case Q4_QT_IQ2_XS:
        case Q4_QT_IQ2_XXS:
        case Q4_QT_IQ1_M:
        case Q4_QT_IQ1_S:
            return has_vtcm ? 1 : 0;
        default:
            return 0;
    }
}

static inline void q4_store_row_batch(float *Y, uint32_t y_stride, uint32_t r_out,
                                      uint32_t batch_k, const float *acc,
                                      float mul, int accumulate) {
    if (accumulate) {
        for (uint32_t t = 0u; t < batch_k; t++) {
            Y[(size_t)t * y_stride + r_out] += acc[t] * mul;
        }
    } else {
        for (uint32_t t = 0u; t < batch_k; t++) {
            Y[(size_t)t * y_stride + r_out] = acc[t] * mul;
        }
    }
}

/* Helper: check whether ptr lies outside VTCM so l2fetch only targets DDR lines. */
static inline int q4_ptr_is_ddr(const q4_vtcm_arena_t *vtcm, const void *ptr) {
    if (!ptr) return 0;
    if (!vtcm || !vtcm->raw_ptr || vtcm->raw_size == 0u) return 1;
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t b = (uintptr_t)vtcm->raw_ptr;
    return (p < b || p >= b + (uintptr_t)vtcm->raw_size) ? 1 : 0;
}

/* Prefetch one Harmony TILE32 row slice into CDSP L2 (safe, strictly in-bounds!). */
static inline void q4_prefetch_tile32_row(uint16_t qtype, const uint8_t *base,
                                          uint32_t row_idx, uint32_t K,
                                          uint32_t c_start, uint32_t c_count) {
    const size_t tbytes = q4_tile32_bytes(qtype, K);
    const uint8_t *tile = base + (size_t)(row_idx >> 5) * tbytes;
    const uint32_t r    = row_idx & 31u;
    const uint32_t ng_k = K >> 6;
    const uint32_t gw0  = c_start >> 6;
    const uint32_t sb   = (c_count >> 6) * 2u;
    if (qtype == Q4_QT_HVX_Q8_G64) {
        q4_dma_l2fetch_1d(tile + (size_t)r * K + c_start, c_count);
        q4_dma_l2fetch_1d(tile + (size_t)32u * K + ((size_t)r * ng_k + gw0) * 2u, sb);
    } else if (qtype == Q4_QT_HVX_W4_G64) {
        q4_dma_l2fetch_1d(tile + (size_t)r * (K >> 1) + (c_start >> 1), c_count >> 1);
        q4_dma_l2fetch_1d(tile + (size_t)16u * K + ((size_t)r * ng_k + gw0) * 2u, sb);
    } else if (qtype == Q4_QT_HVX_W6_G64) {
        q4_dma_l2fetch_1d(tile + (size_t)r * (K >> 1) + (c_start >> 1), c_count >> 1);
        q4_dma_l2fetch_1d(tile + (size_t)16u * K + (size_t)r * (K >> 2) + (c_start >> 2), c_count >> 2);
        q4_dma_l2fetch_1d(tile + (size_t)24u * K + ((size_t)r * ng_k + gw0) * 2u, sb);
    } else if (qtype == Q4_QT_HVX_W3_G64) {
        q4_dma_l2fetch_1d(tile + (size_t)r * (K >> 2) + (c_start >> 2), c_count >> 2);
        q4_dma_l2fetch_1d(tile + (size_t)8u * K + (size_t)(r >> 1) * (K >> 2) + (c_start >> 2), c_count >> 2);
        q4_dma_l2fetch_1d(tile + (size_t)12u * K + ((size_t)r * ng_k + gw0) * 2u, sb);
    } else if (qtype == Q4_QT_HVX_W2_G64) {
        q4_dma_l2fetch_1d(tile + (size_t)r * (K >> 2) + (c_start >> 2), c_count >> 2);
        q4_dma_l2fetch_1d(tile + (size_t)8u * K + ((size_t)r * ng_k + gw0) * 2u, sb);
    }
}

/* 0-ULP bit-exact non-FTZ IEEE-754 FP16->FP32 with single-cycle normal fast path
 * (exp5 in 1..30 -> 3 integer ALU ops; subnormal/0/Inf/NaN fall back to exact ref!). */
static inline float q4_f16_to_f32_fast(uint16_t h) {
    uint32_t e = (uint32_t)(h & 0x7C00u);
    if (__builtin_expect((uint32_t)(e - 0x0400u) < 0x7800u, 1)) {
        uint32_t u = (((uint32_t)(h & 0x8000u)) << 16) |
                     ((((uint32_t)(h & 0x7FFFu)) << 13) + 0x38000000u);
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
    return q4_f16_to_f32_bits(h);
}

/* Vectorized group-64 FP16-scale + bias-correction combiner over a full row slice.
 * Uses q4_hvx_scale_dot_g64_32_v81 (0-ULP non-FTZ integer+Sterbenz FP16) whenever
 * ng_x is 32 (K=2048) or an even multiple of 32 (K=4096, 8192) and inputs are aligned;
 * fast 4-way unrolled normal FP16 path for small ng_x (e.g. w_up K=256 ng_x=4, down K=512 ng_x=8)! */
static inline float q4_combine_t32_g64_row(const int32_t *dots, const int32_t *xs,
                                           const uint8_t *sr_cur, const float *xd,
                                           int32_t bias_c, uint32_t ng_x,
                                           int8_t scale_exp_bias) {
    if (scale_exp_bias >= 0 && ng_x >= 32u && (ng_x & 31u) == 0u &&
        ((uintptr_t)dots & 127u) == 0u && ((uintptr_t)xd & 127u) == 0u &&
        (bias_c == 0 || ((uintptr_t)xs & 127u) == 0u)) {
        uint32_t nv32 = ng_x >> 5;
        if (nv32 == 1u && ((uintptr_t)sr_cur & 63u) == 0u) {
            const uint16_t *sr128 = (const uint16_t *)((uintptr_t)sr_cur & ~(uintptr_t)127u);
            uint32_t hi = (((uintptr_t)sr_cur & 64u) != 0u) ? 0x80000000u : 0u;
            return q4_hvx_scale_dot_g64_32_v81(dots, xs, sr128, xd, bias_c, 1u | hi);
        }
        if ((nv32 & 1u) == 0u && ((uintptr_t)sr_cur & 127u) == 0u) {
            return q4_hvx_scale_dot_g64_32_v81(dots, xs, (const uint16_t *)sr_cur, xd, bias_c, nv32);
        }
    }
    const uint16_t *sr16 = (const uint16_t *)sr_cur;
    if (ng_x == 4u && (((uintptr_t)sr_cur & 1u) == 0u)) {
        float w0 = q4_f16_to_f32_fast(sr16[0]) * xd[0];
        float w1 = q4_f16_to_f32_fast(sr16[1]) * xd[1];
        float w2 = q4_f16_to_f32_fast(sr16[2]) * xd[2];
        float w3 = q4_f16_to_f32_fast(sr16[3]) * xd[3];
        if (bias_c == 0) {
            return (w0 * (float)dots[0] + w1 * (float)dots[1]) +
                   (w2 * (float)dots[2] + w3 * (float)dots[3]);
        }
        return (w0 * (float)(2 * dots[0] - bias_c * xs[0]) +
                w1 * (float)(2 * dots[1] - bias_c * xs[1])) +
               (w2 * (float)(2 * dots[2] - bias_c * xs[2]) +
                w3 * (float)(2 * dots[3] - bias_c * xs[3]));
    }
    float sum0 = 0.0f, sum1 = 0.0f;
    uint32_t s = 0u;
    if (bias_c == 0) {
        for (; s + 2u <= ng_x; s += 2u) {
            float sw0 = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * s));
            float sw1 = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * (s + 1u)));
            sum0 += (sw0 * xd[s])      * (float)dots[s];
            sum1 += (sw1 * xd[s + 1u]) * (float)dots[s + 1u];
        }
        for (; s < ng_x; s++) {
            float sw = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * s));
            sum0 += (sw * xd[s]) * (float)dots[s];
        }
    } else {
        for (; s + 2u <= ng_x; s += 2u) {
            float sw0 = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * s));
            float sw1 = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * (s + 1u)));
            sum0 += (sw0 * xd[s])      * (float)(2 * dots[s]      - bias_c * xs[s]);
            sum1 += (sw1 * xd[s + 1u]) * (float)(2 * dots[s + 1u] - bias_c * xs[s + 1u]);
        }
        for (; s < ng_x; s++) {
            float sw = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * s));
            sum0 += (sw * xd[s]) * (float)(2 * dots[s] - bias_c * xs[s]);
        }
    }
    return sum0 + sum1;
}

/* Fast Hexagon v81 HVX TILE32 full-row-slice dot (#136 #1 fused in-register .S!).
 *   sum((2*q - C) * qx) = 2 * sum(q * qx) - C * sum(qx)  (0 inner-loop bias subtraction!)
 *   - Q8_G64: 1 call to 2x-unrolled q4_hvx_dot_i8_g64_pairs_v81 + HVX scale-dot!
 *   - W4_G64: 1 call to fused q4_hvx_dot_t32_w4_g64_v81 (0 VTCM scratch I/O!) + HVX scale-dot!
 *   - W6_G64: 1 call to fused q4_hvx_dot_t32_w6_g64_v81 (0 VTCM scratch I/O!) + HVX scale-dot!
 *   - W2_G64 / W3_G64: batch-amortized unpack + full-row HVX scale-dot! */
static void q4_dot_tile32_row_batch_hvx(uint16_t qtype, int8_t scale_exp_bias,
                                        const uint8_t *base, uint32_t row_idx,
                                        uint32_t K, uint32_t c_start, uint32_t c_count,
                                        const int8_t *Xq, const float *Xd, const int32_t *Xsum,
                                        uint32_t batch_k, uint8_t *scratch_512,
                                        float *acc_out) {
    const size_t tbytes = q4_tile32_bytes(qtype, K);
    const uint8_t *tile = base + (size_t)(row_idx >> 5) * tbytes;
    const uint32_t r    = row_idx & 31u;
    const uint32_t ng_k = K >> 6;
    const uint32_t ng_x = c_count >> 6;
    const uint32_t c_end = c_start + c_count;
    const float inv_sh  = q4_exp2_neg(scale_exp_bias);
    int32_t dots[192] __attribute__((aligned(128))); /* up to K=12288 (192 g64 groups = 768 B) */

    if (qtype == Q4_QT_HVX_Q8_G64 && ng_x <= 192u) {
        const int8_t  *qr = (const int8_t *)(tile + (size_t)r * K + c_start);
        const uint8_t *sr = tile + (size_t)32u * K + ((size_t)r * ng_k + (c_start >> 6)) * 2u;
        const uint32_t nvec = c_count >> 7;
        for (uint32_t t = 0u; t < batch_k; t++) {
            const int8_t *xq = Xq + (size_t)t * c_count;
            const float  *xd = Xd + (size_t)t * ng_x;
            q4_hvx_dot_i8_g64_pairs_v81(qr, xq, nvec, dots);
            acc_out[t] = q4_combine_t32_g64_row(dots, NULL, sr, xd, 0, ng_x, scale_exp_bias);
        }
    } else if (qtype == Q4_QT_HVX_W4_G64 && ng_x <= 192u) {
        const uint8_t *qr = tile + (size_t)r * (K >> 1) + (c_start >> 1);
        const uint8_t *sr = tile + (size_t)16u * K + ((size_t)r * ng_k + (c_start >> 6)) * 2u;
        const uint32_t nchk = c_count >> 8;
        for (uint32_t t = 0u; t < batch_k; t++) {
            const int8_t  *xq = Xq   + (size_t)t * c_count;
            const float   *xd = Xd   + (size_t)t * ng_x;
            const int32_t *xs = Xsum + (size_t)t * ng_x;
            q4_hvx_dot_t32_w4_g64_v81(qr, xq, nchk, dots);
            acc_out[t] = q4_combine_t32_g64_row(dots, xs, sr, xd, 15, ng_x, scale_exp_bias);
        }
    } else if (qtype == Q4_QT_HVX_W6_G64 && ng_x <= 192u && batch_k <= 4u) {
        const uint8_t *l4 = tile + (size_t)r * (K >> 1) + (c_start >> 1);
        const uint8_t *h2 = tile + (size_t)16u * K + (size_t)r * (K >> 2) + (c_start >> 2);
        const uint8_t *sr = tile + (size_t)24u * K + ((size_t)r * ng_k + (c_start >> 6)) * 2u;
        const uint32_t nchk = c_count >> 9;
        for (uint32_t t = 0u; t < batch_k; t++) {
            const int8_t  *xq = Xq   + (size_t)t * c_count;
            const float   *xd = Xd   + (size_t)t * ng_x;
            const int32_t *xs = Xsum + (size_t)t * ng_x;
            q4_hvx_dot_t32_w6_g64_v81(l4, h2, xq, nchk, dots);
            acc_out[t] = q4_combine_t32_g64_row(dots, xs, sr, xd, 63, ng_x, scale_exp_bias);
        }
    } else if (qtype == Q4_QT_HVX_W6_G64) {
        float sw[8];
        for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] = 0.0f;
        const uint8_t *l4 = tile + (size_t)r * (K >> 1);
        const uint8_t *h2 = tile + (size_t)16u * K + (size_t)r * (K >> 2);
        const uint8_t *sr = tile + (size_t)24u * K + (size_t)r * ng_k * 2u;
        for (uint32_t c = c_start; c < c_end; c += 512u) {
            q4_hvx_unpack_tile32_w6_u8_v81(scratch_512, l4 + (c >> 1), h2 + (c >> 2));
            uint32_t gw0 = c >> 6;
            uint32_t gx0 = (c - c_start) >> 6;
            for (uint32_t s = 0u; s < 8u; s++) {
                sw[s] = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (gw0 + s)));
            }
            for (uint32_t t = 0u; t < batch_k; t++) {
                const int8_t  *xq = Xq   + (size_t)t * c_count + (c - c_start);
                const float   *xd = Xd   + (size_t)t * ng_x + gx0;
                const int32_t *xs = Xsum + (size_t)t * ng_x + gx0;
                q4_hvx_dot_u8_g64_pairs_v81(scratch_512, xq, 4u, dots);
                float sum = 0.0f;
                for (uint32_t s = 0u; s < 8u; s++) {
                    sum += (sw[s] * xd[s]) * (float)(2 * dots[s] - 63 * xs[s]);
                }
                acc_out[t] += sum;
            }
        }
    } else if (qtype == Q4_QT_HVX_W2_G64) {
        const uint8_t *qr = tile + (size_t)r * (K >> 2);
        const uint8_t *sr = tile + (size_t)8u * K + (size_t)r * ng_k * 2u;
        if (batch_k == 1u && ng_x <= 192u) {
            for (uint32_t c = c_start; c < c_end; c += 512u) {
                q4_hvx_unpack_tile32_w2_u8_v81(scratch_512, qr + (c >> 2));
                uint32_t gx0 = (c - c_start) >> 6;
                q4_hvx_dot_u8_g64_pairs_v81(scratch_512, Xq + (c - c_start), 4u, dots + gx0);
            }
            acc_out[0] = q4_combine_t32_g64_row(dots, Xsum, sr + 2u * (c_start >> 6),
                                                Xd, 3, ng_x, scale_exp_bias);
        } else {
            float sw[8];
            for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] = 0.0f;
            for (uint32_t c = c_start; c < c_end; c += 512u) {
                q4_hvx_unpack_tile32_w2_u8_v81(scratch_512, qr + (c >> 2));
                uint32_t gw0 = c >> 6;
                uint32_t gx0 = (c - c_start) >> 6;
                for (uint32_t s = 0u; s < 8u; s++) {
                    sw[s] = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (gw0 + s)));
                }
                for (uint32_t t = 0u; t < batch_k; t++) {
                    const int8_t  *xq = Xq   + (size_t)t * c_count + (c - c_start);
                    const float   *xd = Xd   + (size_t)t * ng_x + gx0;
                    const int32_t *xs = Xsum + (size_t)t * ng_x + gx0;
                    q4_hvx_dot_u8_g64_pairs_v81(scratch_512, xq, 4u, dots);
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        sum += (sw[s] * xd[s]) * (float)(2 * dots[s] - 3 * xs[s]);
                    }
                    acc_out[t] += sum;
                }
            }
        }
    } else if (qtype == Q4_QT_HVX_W3_G64) {
        const uint8_t *lor = tile + (size_t)r * (K >> 2);
        const uint8_t *hir = tile + (size_t)8u * K + (size_t)(r >> 1) * (K >> 2);
        const uint8_t *sr  = tile + (size_t)12u * K + (size_t)r * ng_k * 2u;
        uint32_t odd = r & 1u;
        if (batch_k == 1u && ng_x <= 192u) {
            for (uint32_t c = c_start; c < c_end; c += 512u) {
                q4_hvx_unpack_tile32_w3_u8_v81(scratch_512, lor + (c >> 2), hir + (c >> 2), odd);
                uint32_t gx0 = (c - c_start) >> 6;
                q4_hvx_dot_u8_g64_pairs_v81(scratch_512, Xq + (c - c_start), 4u, dots + gx0);
            }
            acc_out[0] = q4_combine_t32_g64_row(dots, Xsum, sr + 2u * (c_start >> 6),
                                                Xd, 7, ng_x, scale_exp_bias);
        } else {
            float sw[8];
            for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] = 0.0f;
            for (uint32_t c = c_start; c < c_end; c += 512u) {
                q4_hvx_unpack_tile32_w3_u8_v81(scratch_512, lor + (c >> 2), hir + (c >> 2), odd);
                uint32_t gw0 = c >> 6;
                uint32_t gx0 = (c - c_start) >> 6;
                for (uint32_t s = 0u; s < 8u; s++) {
                    sw[s] = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (gw0 + s)));
                }
                for (uint32_t t = 0u; t < batch_k; t++) {
                    const int8_t  *xq = Xq   + (size_t)t * c_count + (c - c_start);
                    const float   *xd = Xd   + (size_t)t * ng_x + gx0;
                    const int32_t *xs = Xsum + (size_t)t * ng_x + gx0;
                    q4_hvx_dot_u8_g64_pairs_v81(scratch_512, xq, 4u, dots);
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        sum += (sw[s] * xd[s]) * (float)(2 * dots[s] - 7 * xs[s]);
                    }
                    acc_out[t] += sum;
                }
            }
        }
    } else {
        for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] = 0.0f;
    }

    if (inv_sh != 1.0f) {
        for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] *= inv_sh;
    }
}

/* Vectorized Hexagon v81 HVX legacy GGML row-slice dot (HVX_PLANAR & GGML_RAW).
 * Uses Q8_G32 (group-32 INT8 activations — 8x finer than GGML Q8_K!) + vrmpy +
 * pinned VTCM IQ LUTs (vgather.w). Unpacks each weight chunk ONCE for all batch_k!
 * vscr must be 128B aligned, >= 2048 B (residing in VTCM for IQ3/IQ2/IQ1 formats). */
static void q4_dot_legacy_row_batch_hvx(uint16_t qtype, uint8_t layout_mode,
                                        int8_t scale_exp_bias,
                                        const uint8_t *base, const uint32_t *plane_off,
                                        uint32_t row_idx, uint32_t K,
                                        uint32_t c_start, uint32_t c_count,
                                        const int8_t *Xq, const float *Xd, const int32_t *Xsum,
                                        uint32_t batch_k, const q4_vtcm_luts_t *luts,
                                        uint8_t *vscr, float *acc_out) {
    const int is_p = (layout_mode == Q4_LAYOUT_HVX_PLANAR);
    const float bias_mul = q4_exp2_neg(scale_exp_bias);
    const uint32_t ng_x  = c_count >> 5;
    const int8_t  *iq4_lut = (luts && luts->kvalues_iq4nl) ? luts->kvalues_iq4nl : q4_kvalues_iq4nl;
    const uint8_t *ksigns  = (luts && luts->ksigns_iq2xs)  ? luts->ksigns_iq2xs  : q4_ksigns_iq2xs;
    int32_t dots[32];
    float   dl[32];
    float   ml[32];

    for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] = 0.0f;

    switch (qtype) {
        case Q4_QT_Q8_0: {
            const uint32_t nb_k = K >> 5;
            const uint32_t nb_s = c_count >> 5;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 5);
            const uint8_t *dp_b = is_p ? (base + plane_off[0] + b0 * 2u)  : NULL;
            const int8_t  *qp_b = is_p ? (const int8_t *)(base + plane_off[1] + b0 * 32u) : NULL;
            for (uint32_t ib = 0u; ib < nb_s; ib += 16u) {
                uint32_t nc = (nb_s - ib >= 16u) ? 16u : (nb_s - ib); /* mult of 8 (256 elems) */
                uint32_t nv = nc >> 2;
                const int8_t *qp_use;
                if (is_p && (((uintptr_t)(qp_b + ib * 32u) & 127u) == 0u)) {
                    for (uint32_t s = 0u; s < nc; s++) {
                        dl[s] = q4_f16_to_f32_bits(rd_u16_m(dp_b + (ib + s) * 2u));
                    }
                    qp_use = qp_b + (size_t)ib * 32u;
                } else {
                    for (uint32_t s = 0u; s < nc; s++) {
                        const uint8_t *dp = is_p ? (dp_b + (ib + s) * 2u) : (base + (b0 + ib + s) * 34u);
                        const uint8_t *qp = is_p ? ((const uint8_t *)qp_b + (ib + s) * 32u) : (dp + 2u);
                        dl[s] = q4_f16_to_f32_bits(rd_u16_m(dp));
                        memcpy(vscr + s * 32u, qp, 32u);
                    }
                    qp_use = (const int8_t *)vscr;
                }
                uint32_t c_off = ib << 5;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81(qp_use, Xq + (size_t)t * c_count + c_off, nv, dots);
                    const float *xd = Xd + (size_t)t * ng_x + ib;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < nc; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_Q4_0:
        case Q4_QT_IQ4_NL: {
            const uint32_t nb_k = K >> 5;
            const uint32_t nb_s = c_count >> 5; /* multiple of 8 (256 elems) */
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 5);
            const uint8_t *dp_b = is_p ? (base + plane_off[0] + b0 * 2u)  : NULL;
            const uint8_t *qp_b = is_p ? (base + plane_off[1] + b0 * 16u) : NULL;
            for (uint32_t ib = 0u; ib < nb_s; ib += 32u) {
                uint32_t nc = (nb_s - ib >= 32u) ? 32u : (nb_s - ib); /* mult of 8 */
                uint32_t n256 = nc >> 3;
                const uint8_t *qs_use;
                if (is_p && (((uintptr_t)(qp_b + ib * 16u) & 127u) == 0u)) {
                    for (uint32_t s = 0u; s < nc; s++) {
                        dl[s] = q4_f16_to_f32_bits(rd_u16_m(dp_b + (ib + s) * 2u));
                    }
                    qs_use = qp_b + (size_t)ib * 16u;
                } else {
                    uint8_t *qtmp = vscr + 1024u;
                    for (uint32_t s = 0u; s < nc; s++) {
                        const uint8_t *dp = is_p ? (dp_b + (ib + s) * 2u) : (base + (b0 + ib + s) * 18u);
                        const uint8_t *qp = is_p ? (qp_b + (ib + s) * 16u) : (dp + 2u);
                        dl[s] = q4_f16_to_f32_bits(rd_u16_m(dp));
                        memcpy(qtmp + s * 16u, qp, 16u);
                    }
                    qs_use = qtmp;
                }
                if (qtype == Q4_QT_Q4_0) {
                    q4_hvx_unpack_q4_0_blk_i8_v81((int8_t *)vscr, qs_use, n256);
                } else {
                    q4_hvx_unpack_iq4_xs_i8_v81((int8_t *)vscr, qs_use, iq4_lut, n256);
                }
                uint32_t c_off = ib << 5;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, n256 * 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + ib;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < nc; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ4_XS: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            for (uint32_t ib = 0u; ib < nb_s; ib += 4u) {
                uint32_t nc = (nb_s - ib >= 4u) ? 4u : (nb_s - ib);
                const uint8_t *qs0 = is_p ? (base + plane_off[3] + (b0 + ib) * 128u) : NULL;
                int direct = is_p && (((uintptr_t)qs0 & 127u) == 0u);
                uint8_t *qtmp = vscr + 1024u;
                for (uint32_t b = 0u; b < nc; b++) {
                    size_t bi = b0 + ib + b;
                    const uint8_t *raw = base + bi * 136u;
                    const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u) : raw;
                    const uint8_t *shp = is_p ? (base + plane_off[1] + bi * 2u) : (raw + 2u);
                    const uint8_t *sl  = is_p ? (base + plane_off[2] + bi * 4u) : (raw + 4u);
                    if (!direct) {
                        const uint8_t *qs = is_p ? (base + plane_off[3] + bi * 128u) : (raw + 8u);
                        memcpy(qtmp + b * 128u, qs, 128u);
                    }
                    float d = q4_f16_to_f32_bits(rd_u16_m(dp));
                    uint16_t sh = rd_u16_m(shp);
                    for (int s = 0; s < 8; s++) {
                        int ls = ((sl[s >> 1] >> (4 * (s & 1))) & 15) | (((sh >> (2 * s)) & 3) << 4);
                        dl[b * 8u + (uint32_t)s] = d * (float)(ls - 32);
                    }
                }
                q4_hvx_unpack_iq4_xs_i8_v81((int8_t *)vscr, direct ? qs0 : qtmp, iq4_lut, nc);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, nc * 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < nc * 8u; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_Q4_K: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            for (uint32_t ib = 0u; ib < nb_s; ib += 4u) {
                uint32_t nc = (nb_s - ib >= 4u) ? 4u : (nb_s - ib);
                const uint8_t *qs0 = is_p ? (base + plane_off[2] + (b0 + ib) * 128u) : NULL;
                int direct = is_p && (((uintptr_t)qs0 & 127u) == 0u);
                uint8_t *qtmp = vscr + 1024u;
                for (uint32_t b = 0u; b < nc; b++) {
                    size_t bi = b0 + ib + b;
                    const uint8_t *raw = base + bi * 144u;
                    const uint8_t *dm  = is_p ? (base + plane_off[0] + bi * 4u)  : raw;
                    const uint8_t *sc  = is_p ? (base + plane_off[1] + bi * 12u) : (raw + 4u);
                    if (!direct) {
                        const uint8_t *qs = is_p ? (base + plane_off[2] + bi * 128u) : (raw + 16u);
                        memcpy(qtmp + b * 128u, qs, 128u);
                    }
                    float d    = q4_f16_to_f32_bits(rd_u16_m(dm));
                    float dmin = q4_f16_to_f32_bits(rd_u16_m(dm + 2u));
                    for (int s = 0; s < 8; s++) {
                        uint8_t sv, mv;
                        get_scale_min_k4_m(s, sc, &sv, &mv);
                        dl[b * 8u + (uint32_t)s] = d * (float)sv;
                        ml[b * 8u + (uint32_t)s] = dmin * (float)mv;
                    }
                }
                q4_hvx_unpack_q4_k_u8_v81(vscr, direct ? qs0 : qtmp, nc);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_u8_g32_quads_v81(vscr, Xq + (size_t)t * c_count + c_off, nc * 2u, dots);
                    const float   *xd = Xd   + (size_t)t * ng_x + g0;
                    const int32_t *xs = Xsum + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < nc * 8u; s++) {
                        sum += xd[s] * (dl[s] * (float)dots[s] - ml[s] * (float)xs[s]);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_Q5_K: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            for (uint32_t ib = 0u; ib < nb_s; ib += 4u) {
                uint32_t nc = (nb_s - ib >= 4u) ? 4u : (nb_s - ib);
                const uint8_t *qs0 = is_p ? (base + plane_off[2] + (b0 + ib) * 128u) : NULL;
                const uint8_t *qh0 = is_p ? (base + plane_off[3] + (b0 + ib) * 32u)  : NULL;
                int dir_qs = is_p && (((uintptr_t)qs0 & 127u) == 0u);
                int dir_qh = is_p && (nc == 4u) && (((uintptr_t)qh0 & 127u) == 0u);
                uint8_t *qhtmp = vscr + 1024u;
                uint8_t *qstmp = vscr + 1152u;
                for (uint32_t b = 0u; b < nc; b++) {
                    size_t bi = b0 + ib + b;
                    const uint8_t *raw = base + bi * 176u;
                    const uint8_t *dm  = is_p ? (base + plane_off[0] + bi * 4u)  : raw;
                    const uint8_t *sc  = is_p ? (base + plane_off[1] + bi * 12u) : (raw + 4u);
                    if (!dir_qh) {
                        const uint8_t *qh = is_p ? (base + plane_off[3] + bi * 32u) : (raw + 16u);
                        memcpy(qhtmp + b * 32u, qh, 32u);
                    }
                    if (!dir_qs) {
                        const uint8_t *qs = is_p ? (base + plane_off[2] + bi * 128u) : (raw + 48u);
                        memcpy(qstmp + b * 128u, qs, 128u);
                    }
                    float d    = q4_f16_to_f32_bits(rd_u16_m(dm));
                    float dmin = q4_f16_to_f32_bits(rd_u16_m(dm + 2u));
                    for (int s = 0; s < 8; s++) {
                        uint8_t sv, mv;
                        get_scale_min_k4_m(s, sc, &sv, &mv);
                        dl[b * 8u + (uint32_t)s] = d * (float)sv;
                        ml[b * 8u + (uint32_t)s] = dmin * (float)mv;
                    }
                }
                q4_hvx_unpack_q5_k_u8_v81(vscr, dir_qs ? qs0 : qstmp, dir_qh ? qh0 : qhtmp, nc);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_u8_g32_quads_v81(vscr, Xq + (size_t)t * c_count + c_off, nc * 2u, dots);
                    const float   *xd = Xd   + (size_t)t * ng_x + g0;
                    const int32_t *xs = Xsum + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < nc * 8u; s++) {
                        sum += xd[s] * (dl[s] * (float)dots[s] - ml[s] * (float)xs[s]);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_Q6_K: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            const int8_t  *sc_ptr[2];
            float          db_v[2];
            for (uint32_t ib = 0u; ib < nb_s; ib += 2u) {
                uint32_t nc = (nb_s - ib >= 2u) ? 2u : 1u;
                const uint8_t *ql0 = is_p ? (base + plane_off[2] + (b0 + ib) * 128u) : NULL;
                const uint8_t *qh0 = is_p ? (base + plane_off[3] + (b0 + ib) * 64u)  : NULL;
                int dir_ql = is_p && (((uintptr_t)ql0 & 127u) == 0u);
                int dir_qh = is_p && (nc == 2u) && (((uintptr_t)qh0 & 127u) == 0u);
                uint8_t *qhtmp = vscr + 1024u;
                uint8_t *qltmp = vscr + 1152u;
                for (uint32_t b = 0u; b < nc; b++) {
                    size_t bi = b0 + ib + b;
                    const uint8_t *raw = base + bi * 210u;
                    const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u) : (raw + 208u);
                    sc_ptr[b] = (const int8_t *)(is_p ? (base + plane_off[1] + bi * 16u) : (raw + 192u));
                    db_v[b]   = q4_f16_to_f32_bits(rd_u16_m(dp));
                    if (!dir_qh) {
                        const uint8_t *qh = is_p ? (base + plane_off[3] + bi * 64u) : (raw + 128u);
                        memcpy(qhtmp + b * 64u, qh, 64u);
                    }
                    if (!dir_ql) {
                        const uint8_t *ql = is_p ? (base + plane_off[2] + bi * 128u) : raw;
                        memcpy(qltmp + b * 128u, ql, 128u);
                    }
                }
                q4_hvx_unpack_q6_k_i8_v81((int8_t *)vscr, dir_ql ? ql0 : qltmp, dir_qh ? qh0 : qhtmp, nc);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g16_octs_v81((const int8_t *)vscr,
                                               Xq + (size_t)t * c_count + c_off, nc * 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t b = 0u; b < nc; b++) {
                        const int8_t  *sc = sc_ptr[b];
                        const int32_t *dt = dots + b * 16u;
                        const float   *xb = xd   + b * 8u;
                        float bsum = 0.0f;
                        for (uint32_t g = 0u; g < 8u; g++) {
                            int32_t p = (int32_t)sc[2u * g] * dt[2u * g]
                                      + (int32_t)sc[2u * g + 1u] * dt[2u * g + 1u];
                            bsum += xb[g] * (float)p;
                        }
                        sum += db_v[b] * bsum;
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ3_S: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint8_t *qstmp = vscr + 512u;
            uint8_t *sgtmp = vscr + 640u;
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw   = base + bi * 110u;
                const uint8_t *dp    = is_p ? (base + plane_off[0] + bi * 2u)  : raw;
                const uint8_t *qs    = is_p ? (base + plane_off[1] + bi * 64u) : (raw + 2u);
                const uint8_t *signs = is_p ? (base + plane_off[2] + bi * 32u) : (raw + 74u);
                const uint8_t *qh    = is_p ? (base + plane_off[3] + bi * 8u)  : (raw + 66u);
                const uint8_t *sc    = is_p ? (base + plane_off[4] + bi * 4u)  : (raw + 106u);
                const uint8_t *qs_al;
                uint32_t qs_off;
                if (is_p && ((uintptr_t)qs & 63u) == 0u && ((nb_s & 1u) == 0u || ib + 1u < nb_s)) {
                    qs_al  = (const uint8_t *)((uintptr_t)qs & ~(uintptr_t)127u);
                    qs_off = (uint32_t)((uintptr_t)qs & 127u);
                } else {
                    memcpy(qstmp, qs, 64u);
                    qs_al  = qstmp;
                    qs_off = 0u;
                }
                const uint8_t *sg_al;
                uint32_t sg_off;
                if (is_p && ((uintptr_t)signs & 31u) == 0u &&
                    (((uintptr_t)signs & 127u) + (size_t)(nb_s - ib) * 32u >= 128u)) {
                    sg_al  = (const uint8_t *)((uintptr_t)signs & ~(uintptr_t)127u);
                    sg_off = (uint32_t)((uintptr_t)signs & 127u);
                } else {
                    memcpy(sgtmp, signs, 32u);
                    sg_al  = sgtmp;
                    sg_off = 0u;
                }
                q4_hvx_unpack_iq3_s_i8_v81((int8_t *)vscr, luts->iq3s, qs_al, qs_off,
                                           rd_u32_m(qh), rd_u32_m(qh + 4u));
                q4_hvx_apply_signs_256_v81((int8_t *)vscr, sg_al, sg_off);
                float d = q4_f16_to_f32_bits(rd_u16_m(dp));
                for (int s = 0; s < 8; s++) {
                    uint8_t s4 = (s & 1) ? (sc[s >> 1] >> 4) : (sc[s >> 1] & 0xFu);
                    dl[s] = d * (float)(1 + 2 * (int)s4);
                }
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ3_XXS: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint8_t *qstmp = vscr + 512u;
            uint8_t *sgtmp = vscr + 640u;
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw = base + bi * 98u;
                const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u)  : raw;
                const uint8_t *qs  = is_p ? (base + plane_off[1] + bi * 64u) : (raw + 2u);
                const uint8_t *ss  = is_p ? (base + plane_off[2] + bi * 32u) : (raw + 66u);
                const uint8_t *qs_al;
                uint32_t qs_off;
                if (is_p && ((uintptr_t)qs & 63u) == 0u && ((nb_s & 1u) == 0u || ib + 1u < nb_s)) {
                    qs_al  = (const uint8_t *)((uintptr_t)qs & ~(uintptr_t)127u);
                    qs_off = (uint32_t)((uintptr_t)qs & 127u);
                } else {
                    memcpy(qstmp, qs, 64u);
                    qs_al  = qstmp;
                    qs_off = 0u;
                }
                float d5 = q4_f16_to_f32_bits(rd_u16_m(dp)) * 0.5f;
                for (int s = 0; s < 8; s++) {
                    uint32_t aux = rd_u32_m(ss + 4 * s);
                    dl[s] = d5 * (0.5f + (float)(aux >> 28));
                    sgtmp[4 * s + 0] = ksigns[(aux >>  0) & 127u];
                    sgtmp[4 * s + 1] = ksigns[(aux >>  7) & 127u];
                    sgtmp[4 * s + 2] = ksigns[(aux >> 14) & 127u];
                    sgtmp[4 * s + 3] = ksigns[(aux >> 21) & 127u];
                }
                q4_hvx_unpack_iq3_s_i8_v81((int8_t *)vscr, luts->iq3xxs, qs_al, qs_off, 0u, 0u);
                q4_hvx_apply_signs_256_v81((int8_t *)vscr, sgtmp, 0u);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ2_S: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint32_t *vg_tmp = (uint32_t *)(vscr + 256u);
            uint32_t *offs   = (uint32_t *)(vscr + 512u);
            uint8_t  *sgtmp  = vscr + 640u;
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw   = base + bi * 82u;
                const uint8_t *dp    = is_p ? (base + plane_off[0] + bi * 2u)  : raw;
                const uint8_t *glo   = is_p ? (base + plane_off[1] + bi * 32u) : (raw + 2u);
                const uint8_t *signs = is_p ? (base + plane_off[2] + bi * 32u) : (raw + 34u);
                const uint8_t *qh    = is_p ? (base + plane_off[3] + bi * 8u)  : (raw + 66u);
                const uint8_t *sc    = is_p ? (base + plane_off[4] + bi * 8u)  : (raw + 74u);
                float d25 = q4_f16_to_f32_bits(rd_u16_m(dp)) * 0.25f;
                for (int s = 0; s < 8; s++) {
                    dl[2 * s + 0] = d25 * (0.5f + (float)(sc[s] & 0xFu));
                    dl[2 * s + 1] = d25 * (0.5f + (float)(sc[s] >> 4));
                    uint32_t h = (uint32_t)qh[s];
                    offs[4 * s + 0] = ((uint32_t)glo[4 * s + 0] | ((h << 8) & 0x300u)) << 2;
                    offs[4 * s + 1] = ((uint32_t)glo[4 * s + 1] | ((h << 6) & 0x300u)) << 2;
                    offs[4 * s + 2] = ((uint32_t)glo[4 * s + 2] | ((h << 4) & 0x300u)) << 2;
                    offs[4 * s + 3] = ((uint32_t)glo[4 * s + 3] | ((h << 2) & 0x300u)) << 2;
                }
                const uint8_t *sg_al;
                uint32_t sg_off;
                if (is_p && ((uintptr_t)signs & 31u) == 0u &&
                    (((uintptr_t)signs & 127u) + (size_t)(nb_s - ib) * 32u >= 128u)) {
                    sg_al  = (const uint8_t *)((uintptr_t)signs & ~(uintptr_t)127u);
                    sg_off = (uint32_t)((uintptr_t)signs & 127u);
                } else {
                    memcpy(sgtmp, signs, 32u);
                    sg_al  = sgtmp;
                    sg_off = 0u;
                }
                q4_hvx_vgather_u64_i8_v81((int8_t *)vscr, luts->iq2s_lo, luts->iq2s_hi,
                                          4095u, offs, vg_tmp);
                q4_hvx_apply_signs_256_v81((int8_t *)vscr, sg_al, sg_off);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g16_octs_v81((const int8_t *)vscr,
                                               Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        sum += xd[s] * (dl[2u * s] * (float)dots[2u * s]
                                      + dl[2u * s + 1u] * (float)dots[2u * s + 1u]);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ2_XS: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint32_t *vg_tmp = (uint32_t *)(vscr + 256u);
            uint32_t *offs   = (uint32_t *)(vscr + 512u);
            uint8_t  *sgtmp  = vscr + 640u;
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw = base + bi * 74u;
                const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u)  : raw;
                const uint8_t *qs  = is_p ? (base + plane_off[1] + bi * 64u) : (raw + 2u);
                const uint8_t *sc  = is_p ? (base + plane_off[2] + bi * 8u)  : (raw + 66u);
                float d25 = q4_f16_to_f32_bits(rd_u16_m(dp)) * 0.25f;
                for (int s = 0; s < 8; s++) {
                    dl[2 * s + 0] = d25 * (0.5f + (float)(sc[s] & 0xFu));
                    dl[2 * s + 1] = d25 * (0.5f + (float)(sc[s] >> 4));
                }
                for (int k = 0; k < 32; k++) {
                    uint16_t qv = rd_u16_m(qs + 2 * k);
                    offs[k]  = (uint32_t)(qv & 511u) << 2;
                    sgtmp[k] = ksigns[qv >> 9];
                }
                q4_hvx_vgather_u64_i8_v81((int8_t *)vscr, luts->iq2xs_lo, luts->iq2xs_hi,
                                          2047u, offs, vg_tmp);
                q4_hvx_apply_signs_256_v81((int8_t *)vscr, sgtmp, 0u);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g16_octs_v81((const int8_t *)vscr,
                                               Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        sum += xd[s] * (dl[2u * s] * (float)dots[2u * s]
                                      + dl[2u * s + 1u] * (float)dots[2u * s + 1u]);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ2_XXS: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint32_t *vg_tmp = (uint32_t *)(vscr + 256u);
            uint32_t *offs   = (uint32_t *)(vscr + 512u);
            uint8_t  *sgtmp  = vscr + 640u;
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw = base + bi * 66u;
                const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u) : raw;
                float d25 = q4_f16_to_f32_bits(rd_u16_m(dp)) * 0.25f;
                for (int s = 0; s < 8; s++) {
                    uint32_t gw = is_p ? rd_u32_m(base + plane_off[1] + bi * 32u + 4 * s)
                                       : rd_u32_m(raw + 2u + 8 * s);
                    uint32_t sw = is_p ? rd_u32_m(base + plane_off[2] + bi * 32u + 4 * s)
                                       : rd_u32_m(raw + 6u + 8 * s);
                    dl[s] = d25 * (0.5f + (float)(sw >> 28));
                    offs[4 * s + 0]  = ((gw >>  0) & 0xFFu) << 2;
                    offs[4 * s + 1]  = ((gw >>  8) & 0xFFu) << 2;
                    offs[4 * s + 2]  = ((gw >> 16) & 0xFFu) << 2;
                    offs[4 * s + 3]  = ((gw >> 24) & 0xFFu) << 2;
                    sgtmp[4 * s + 0] = ksigns[(sw >>  0) & 127u];
                    sgtmp[4 * s + 1] = ksigns[(sw >>  7) & 127u];
                    sgtmp[4 * s + 2] = ksigns[(sw >> 14) & 127u];
                    sgtmp[4 * s + 3] = ksigns[(sw >> 21) & 127u];
                }
                q4_hvx_vgather_u64_i8_v81((int8_t *)vscr, luts->iq2xxs_lo, luts->iq2xxs_hi,
                                          1023u, offs, vg_tmp);
                q4_hvx_apply_signs_256_v81((int8_t *)vscr, sgtmp, 0u);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ1_M: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint32_t *vg_tmp = (uint32_t *)(vscr + 256u);
            uint32_t *offs   = (uint32_t *)(vscr + 512u);
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw = base + bi * 56u;
                const uint8_t *qs  = is_p ? (base + plane_off[0] + bi * 32u) : raw;
                const uint8_t *qh  = is_p ? (base + plane_off[1] + bi * 16u) : (raw + 32u);
                const uint8_t *scp = is_p ? (base + plane_off[2] + bi * 8u)  : (raw + 48u);
                uint16_t sc[4] = { rd_u16_m(scp), rd_u16_m(scp + 2u),
                                   rd_u16_m(scp + 4u), rd_u16_m(scp + 6u) };
                uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                          ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                float d = q4_f16_to_f32_bits(d16);
                for (int s = 0; s < 8; s++) {
                    uint16_t sw = sc[s >> 1];
                    int sh = 6 * (s & 1);
                    dl[2 * s + 0] = d * (float)(2u * ((sw >> (sh + 0)) & 7u) + 1u);
                    dl[2 * s + 1] = d * (float)(2u * ((sw >> (sh + 3)) & 7u) + 1u);
                    uint8_t q0 = qh[2 * s + 0], q1 = qh[2 * s + 1];
                    offs[4 * s + 0] = ((uint32_t)qs[4 * s + 0] | (((uint32_t)q0 << 8) & 0x700u)) << 2;
                    offs[4 * s + 1] = ((uint32_t)qs[4 * s + 1] | (((uint32_t)q0 << 4) & 0x700u)) << 2;
                    offs[4 * s + 2] = ((uint32_t)qs[4 * s + 2] | (((uint32_t)q1 << 8) & 0x700u)) << 2;
                    offs[4 * s + 3] = ((uint32_t)qs[4 * s + 3] | (((uint32_t)q1 << 4) & 0x700u)) << 2;
                    ml[4 * s + 0] = (q0 & 0x08u) ? -0.125f : 0.125f;
                    ml[4 * s + 1] = (q0 & 0x80u) ? -0.125f : 0.125f;
                    ml[4 * s + 2] = (q1 & 0x08u) ? -0.125f : 0.125f;
                    ml[4 * s + 3] = (q1 & 0x80u) ? -0.125f : 0.125f;
                }
                q4_hvx_vgather_u64_i8_v81((int8_t *)vscr, luts->iq1s_lo, luts->iq1s_hi,
                                          8191u, offs, vg_tmp);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    const int8_t *xq = Xq + (size_t)t * c_count + c_off;
                    q4_hvx_dot_i8_g16_octs_v81((const int8_t *)vscr, xq, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        const int8_t *xs8 = xq + s * 32u;
                        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        for (uint32_t j = 0u; j < 8u; j++) {
                            s0 += xs8[j];
                            s1 += xs8[j + 8u];
                            s2 += xs8[j + 16u];
                            s3 += xs8[j + 24u];
                        }
                        float p0 = (float)dots[2u * s]      + ml[4u * s] * (float)s0      + ml[4u * s + 1u] * (float)s1;
                        float p1 = (float)dots[2u * s + 1u] + ml[4u * s + 2u] * (float)s2 + ml[4u * s + 3u] * (float)s3;
                        sum += xd[s] * (dl[2u * s] * p0 + dl[2u * s + 1u] * p1);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ1_S: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint32_t *vg_tmp = (uint32_t *)(vscr + 256u);
            uint32_t *offs   = (uint32_t *)(vscr + 512u);
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw = base + bi * 50u;
                const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u)  : raw;
                const uint8_t *qs  = is_p ? (base + plane_off[1] + bi * 32u) : (raw + 2u);
                const uint8_t *qh  = is_p ? (base + plane_off[2] + bi * 16u) : (raw + 34u);
                float d = q4_f16_to_f32_bits(rd_u16_m(dp));
                for (int s = 0; s < 8; s++) {
                    uint16_t h = rd_u16_m(qh + 2 * s);
                    dl[s] = d * (float)(2u * ((h >> 12) & 7u) + 1u);
                    ml[s] = (h & 0x8000u) ? -0.125f : 0.125f;
                    for (int l = 0; l < 4; l++) {
                        uint32_t idx = (uint32_t)qs[4 * s + l] | ((((uint32_t)h >> (3 * l)) & 7u) << 8);
                        offs[4 * s + l] = idx << 2;
                    }
                }
                q4_hvx_vgather_u64_i8_v81((int8_t *)vscr, luts->iq1s_lo, luts->iq1s_hi,
                                          8191u, offs, vg_tmp);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float   *xd = Xd   + (size_t)t * ng_x + g0;
                    const int32_t *xs = Xsum + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        sum += (dl[s] * xd[s]) * ((float)dots[s] + ml[s] * (float)xs[s]);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        default:
            break;
    }

    if (bias_mul != 1.0f) {
        for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] *= bias_mul;
    }
}

/* Parallel 8-thread HVX weight-tile prep: dequantizes 64 rows [row0..row0+63],
 * slice [k0..k0+k_tile) into transposed [k_tile, 64] FP16 in VTCM for HMX col pack.
 * Uses zero-vshuff HVX .S unpackers (incl. 0-ULP W4 magic-bias) for Q4_LAYOUT_HVX_TILE32! */
typedef struct {
    q4_engine_ctx_t *ctx;
    uint16_t         qtype;
    uint8_t          layout_mode;
    uint32_t         qmode;
    int8_t           scale_exp_bias;
    const uint8_t   *base;
    const uint32_t  *plane_off;
    uint32_t         k_cols;
    uint32_t         k0;
    uint32_t         k_tile;
    uint32_t         row0;
    uint16_t        *tmp_w_rm; /* [k_tile, 64] FP16 in vtcm->moe.y_moe */
} q4_hmx_prep_w_job_t;

static void q4_dequant_tile32_slice_hvx_f16(uint16_t qtype, int8_t scale_exp_bias,
                                            const uint8_t *base, uint32_t row_idx,
                                            uint32_t K, uint32_t k0, uint32_t k_tile,
                                            uint16_t *tmp_w_rm, uint32_t j_col,
                                            uint8_t *scratch_512) {
    const size_t tbytes = q4_tile32_bytes(qtype, K);
    const uint8_t *tile = base + (size_t)(row_idx >> 5) * tbytes;
    const uint32_t r    = row_idx & 31u;
    const uint32_t ng   = K >> 6;
    const float inv_sh  = q4_exp2_neg(scale_exp_bias);
    const uint32_t kend = k0 + k_tile;

    if (qtype == Q4_QT_HVX_W4_G64) {
        const uint8_t *qr = tile + (size_t)r * (K >> 1);
        const uint8_t *sr = tile + (size_t)16u * K + (size_t)r * ng * 2u;
        /* q4_hvx_unpack_tile32_w4_f16_magic_v81 yields exact 0-ULP (2*q - 15) * 2^-7! */
        const float adj = q4_exp2_neg_i32((int32_t)scale_exp_bias - 7);
        uint16_t *f16_256 = (uint16_t *)scratch_512;
        for (uint32_t c = k0; c < kend; c += 256u) {
            q4_hvx_unpack_tile32_w4_f16_magic_v81(f16_256, qr + (c >> 1));
            uint32_t g0 = c >> 6;
            for (uint32_t s = 0u; s < 4u; s++) {
                float sc = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (g0 + s))) * adj;
                uint32_t base_c = (c - k0) + (s << 6);
                const uint16_t *src = f16_256 + (s << 6);
                for (uint32_t i = 0u; i < 64u; i++) {
                    tmp_w_rm[(size_t)(base_c + i) * 64u + j_col] =
                        q4_clamp_f32_to_f16(q4_f16_to_f32_bits(src[i]) * sc);
                }
            }
        }
        return;
    }
    if (qtype == Q4_QT_HVX_Q8_G64) {
        const int8_t  *qr = (const int8_t *)(tile + (size_t)r * K);
        const uint8_t *sr = tile + (size_t)32u * K + (size_t)r * ng * 2u;
        for (uint32_t c = k0; c < kend; c += 64u) {
            float sc = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (c >> 6))) * inv_sh;
            uint32_t base_c = c - k0;
            for (uint32_t i = 0u; i < 64u; i++) {
                tmp_w_rm[(size_t)(base_c + i) * 64u + j_col] =
                    q4_clamp_f32_to_f16((float)qr[c + i] * sc);
            }
        }
        return;
    }
    if (qtype == Q4_QT_HVX_W6_G64) {
        const uint8_t *l4 = tile + (size_t)r * (K >> 1);
        const uint8_t *h2 = tile + (size_t)16u * K + (size_t)r * (K >> 2);
        const uint8_t *sr = tile + (size_t)24u * K + (size_t)r * ng * 2u;
        for (uint32_t c = k0; c < kend; c += 512u) {
            q4_hvx_unpack_tile32_w6_u8_v81(scratch_512, l4 + (c >> 1), h2 + (c >> 2));
            uint32_t g0 = c >> 6;
            for (uint32_t s = 0u; s < 8u; s++) {
                float sc = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (g0 + s))) * inv_sh;
                uint32_t base_c = (c - k0) + (s << 6);
                const uint8_t *src = scratch_512 + (s << 6);
                for (uint32_t i = 0u; i < 64u; i++) {
                    tmp_w_rm[(size_t)(base_c + i) * 64u + j_col] =
                        q4_clamp_f32_to_f16((float)(2 * (int)src[i] - 63) * sc);
                }
            }
        }
        return;
    }
    if (qtype == Q4_QT_HVX_W3_G64) {
        const uint8_t *lor = tile + (size_t)r * (K >> 2);
        const uint8_t *hir = tile + (size_t)8u * K + (size_t)(r >> 1) * (K >> 2);
        const uint8_t *sr  = tile + (size_t)12u * K + (size_t)r * ng * 2u;
        uint32_t odd = r & 1u;
        for (uint32_t c = k0; c < kend; c += 512u) {
            q4_hvx_unpack_tile32_w3_u8_v81(scratch_512, lor + (c >> 2), hir + (c >> 2), odd);
            uint32_t g0 = c >> 6;
            for (uint32_t s = 0u; s < 8u; s++) {
                float sc = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (g0 + s))) * inv_sh;
                uint32_t base_c = (c - k0) + (s << 6);
                const uint8_t *src = scratch_512 + (s << 6);
                for (uint32_t i = 0u; i < 64u; i++) {
                    tmp_w_rm[(size_t)(base_c + i) * 64u + j_col] =
                        q4_clamp_f32_to_f16((float)(2 * (int)src[i] - 7) * sc);
                }
            }
        }
        return;
    }
    if (qtype == Q4_QT_HVX_W2_G64) {
        const uint8_t *qr = tile + (size_t)r * (K >> 2);
        const uint8_t *sr = tile + (size_t)8u * K + (size_t)r * ng * 2u;
        for (uint32_t c = k0; c < kend; c += 512u) {
            q4_hvx_unpack_tile32_w2_u8_v81(scratch_512, qr + (c >> 2));
            uint32_t g0 = c >> 6;
            for (uint32_t s = 0u; s < 8u; s++) {
                float sc = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (g0 + s))) * inv_sh;
                uint32_t base_c = (c - k0) + (s << 6);
                const uint8_t *src = scratch_512 + (s << 6);
                for (uint32_t i = 0u; i < 64u; i++) {
                    tmp_w_rm[(size_t)(base_c + i) * 64u + j_col] =
                        q4_clamp_f32_to_f16((float)(2 * (int)src[i] - 3) * sc);
                }
            }
        }
    }
}

static void q4_hmx_prep_w_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hmx_prep_w_job_t *j = (const q4_hmx_prep_w_job_t *)arg;
    const uint32_t per = (64u + nw - 1u) / nw;
    const uint32_t j0  = wid * per;
    if (j0 >= 64u) return;
    const uint32_t j1  = (j0 + per < 64u) ? (j0 + per) : 64u;

    const int fast_t32 = q4_can_tile32_slice(j->qtype, j->layout_mode, j->base,
                                             j->k_cols, j->k0, j->k_tile);
    const int fast_uncomp = (!fast_t32 && j->layout_mode == Q4_LAYOUT_ROW_MAJOR &&
                             (j->qtype == Q4_QT_BF16 || j->qtype == Q4_QT_F16 || j->qtype == Q4_QT_F32));
    uint8_t scratch_u8[512] __attribute__((aligned(128)));
    float *row_f32 = j->ctx->worker_dq + (size_t)wid * 12288u;

    if (!fast_t32 && !fast_uncomp) {
        q4_note_scalar_fallback(j->ctx, j->layout_mode, j->qtype, j1 - j0);
    }

    const float uncomp_mul = fast_uncomp ? q4_exp2_neg(j->scale_exp_bias) : 1.0f;
    for (uint32_t jc = j0; jc < j1; jc++) {
        if (fast_t32) {
            q4_dequant_tile32_slice_hvx_f16(j->qtype, j->scale_exp_bias, j->base,
                                            j->row0 + jc, j->k_cols, j->k0, j->k_tile,
                                            j->tmp_w_rm, jc, scratch_u8);
        } else if (fast_uncomp && j->qtype == Q4_QT_BF16) {
            const uint16_t *src = (const uint16_t *)j->base + (size_t)(j->row0 + jc) * j->k_cols + j->k0;
            for (uint32_t c = 0u; c < j->k_tile; c++) {
                j->tmp_w_rm[(size_t)c * 64u + jc] = q4_clamp_f32_to_f16(q4_bf16_to_f32_bits(src[c]) * uncomp_mul);
            }
        } else if (fast_uncomp && j->qtype == Q4_QT_F16) {
            const uint16_t *src = (const uint16_t *)j->base + (size_t)(j->row0 + jc) * j->k_cols + j->k0;
            if (uncomp_mul == 1.0f) {
                for (uint32_t c = 0u; c < j->k_tile; c++) {
                    j->tmp_w_rm[(size_t)c * 64u + jc] = src[c];
                }
            } else {
                for (uint32_t c = 0u; c < j->k_tile; c++) {
                    j->tmp_w_rm[(size_t)c * 64u + jc] = q4_clamp_f32_to_f16(q4_f16_to_f32_bits(src[c]) * uncomp_mul);
                }
            }
        } else if (fast_uncomp && j->qtype == Q4_QT_F32) {
            const float *src = (const float *)j->base + (size_t)(j->row0 + jc) * j->k_cols + j->k0;
            for (uint32_t c = 0u; c < j->k_tile; c++) {
                j->tmp_w_rm[(size_t)c * 64u + jc] = q4_clamp_f32_to_f16(src[c] * uncomp_mul);
            }
        } else {
            (void)q4_dequant_row_ref(j->qtype, j->layout_mode, j->qmode, j->scale_exp_bias,
                                     j->base, j->plane_off, j->row0 + jc, j->k_cols, row_f32);
            const float *rs = row_f32 + j->k0;
            for (uint32_t c = 0u; c < j->k_tile; c++) {
                j->tmp_w_rm[(size_t)c * 64u + jc] = q4_clamp_f32_to_f16(rs[c]);
            }
        }
    }
}
#endif /* __hexagon__ */

/* Unified parallel row/column-slice worker (handles full rows, MTP eh_proj slices,
 * and HMX prefill tail rows without any duplicate dispatch code!). */
typedef struct {
    q4_engine_ctx_t *ctx;
    uint16_t         qtype;
    uint8_t          layout_mode;
    uint32_t         qmode;
    int8_t           scale_exp_bias;
    const uint8_t   *base;
    const uint32_t  *plane_off;
    uint32_t         k_cols;
    uint32_t         col_start;
    uint32_t         col_count;
    uint32_t         row_start;
    uint32_t         row_count;
    const float     *X;         /* [batch_k, col_count] */
    const uint16_t  *Xf16;      /* optional [batch_k, col_count] FP16 (for Q4_QT_F16) */
    const int8_t    *Xq;        /* [batch_k, col_count] Q8_G64 (TILE32) or Q8_G32 (legacy) */
    const float     *Xd;
    const int32_t   *Xsum;
    uint32_t         batch_k;
    uint32_t         step_flags;
    int              use_legacy_hvx;
    int              accumulate;
    float           *Y;
    uint32_t         y_stride;
} q4_lin_job_t;

static void q4_lin_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_lin_job_t *j = (const q4_lin_job_t *)arg;
    const uint32_t chunk = (j->row_count + nw - 1u) / nw;
    const uint32_t r0 = wid * chunk;
    if (r0 >= j->row_count) return;
    const uint32_t r1 = (r0 + chunk < j->row_count) ? (r0 + chunk) : j->row_count;
    const uint32_t K  = j->k_cols;
    const uint32_t cs = j->col_start;
    const uint32_t cc = j->col_count;
    const int use_ref = (j->step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;

#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(j->ctx->sess);
    uint8_t *vscr = (vtcm && vtcm->pinned_scratch && vtcm->pinned_stride >= 2048u && wid < Q4_DSP_MAX_WORKERS)
                  ? (vtcm->pinned_scratch + (size_t)wid * vtcm->pinned_stride)
                  : NULL;
    float acc[Q4_MAX_BATCH_K];

    /* 1. Native Harmony Q4_LAYOUT_HVX_TILE32 (fused full-row vrmpy + DDR l2fetch!) */
    if (!use_ref && j->Xq && ((uintptr_t)j->Xq & 127u) == 0u &&
        q4_can_tile32_slice(j->qtype, j->layout_mode, j->base, K, cs, cc)) {
        uint8_t fb_512[512] __attribute__((aligned(128)));
        uint8_t *scr = vscr ? vscr : fb_512;
        const int do_pf = q4_ptr_is_ddr(vtcm, j->base);
        const uint32_t pf_ahead = 4u;
        if (do_pf) {
            uint32_t p_end = (r0 + pf_ahead < r1) ? (r0 + pf_ahead) : r1;
            for (uint32_t pr = r0; pr < p_end; pr++) {
                q4_prefetch_tile32_row(j->qtype, j->base, j->row_start + pr, K, cs, cc);
            }
        }
        for (uint32_t r = r0; r < r1; r++) {
            if (do_pf && r + pf_ahead < r1) {
                q4_prefetch_tile32_row(j->qtype, j->base, j->row_start + r + pf_ahead, K, cs, cc);
            }
            q4_dot_tile32_row_batch_hvx(j->qtype, j->scale_exp_bias, j->base,
                                        j->row_start + r, K, cs, cc,
                                        j->Xq, j->Xd, j->Xsum, j->batch_k, scr, acc);
            q4_store_row_batch(j->Y, j->y_stride, r, j->batch_k, acc, 1.0f, j->accumulate);
        }
        return;
    }

    /* 2. Vectorized legacy GGML (HVX_PLANAR & GGML_RAW, Q8_G32 + vrmpy + VTCM vgather!) */
    if (!use_ref && j->use_legacy_hvx && j->Xq && ((uintptr_t)j->Xq & 127u) == 0u) {
        uint8_t *scr = vscr ? vscr : (uint8_t *)(j->ctx->worker_dq + (size_t)wid * 12288u);
        const q4_vtcm_luts_t *luts = (vtcm && vtcm->luts.base) ? &vtcm->luts : NULL;
        const int do_pf = (j->layout_mode == Q4_LAYOUT_HVX_PLANAR && j->plane_off &&
                           q4_ptr_is_ddr(vtcm, j->base));
        for (uint32_t r = r0; r < r1; r++) {
            if (do_pf && r + 2u < r1) {
                uint32_t pr = j->row_start + r + 2u;
                if (j->qtype == Q4_QT_Q8_0) {
                    q4_dma_l2fetch_1d(j->base + j->plane_off[1] + (size_t)pr * K + cs, cc);
                } else if (j->qtype == Q4_QT_Q4_K || j->qtype == Q4_QT_Q5_K || j->qtype == Q4_QT_Q6_K) {
                    q4_dma_l2fetch_1d(j->base + j->plane_off[0] + (size_t)pr * (K >> 1) + (cs >> 1), cc >> 1);
                }
            }
            q4_dot_legacy_row_batch_hvx(j->qtype, j->layout_mode, j->scale_exp_bias,
                                        j->base, j->plane_off, j->row_start + r, K, cs, cc,
                                        j->Xq, j->Xd, j->Xsum, j->batch_k, luts, scr, acc);
            q4_store_row_batch(j->Y, j->y_stride, r, j->batch_k, acc, 1.0f, j->accumulate);
        }
        return;
    }

    /* 3. Exact uncompressed F32 / BF16 (qf32 w/ FP32 acts!) / F16 HVX dots */
    if (!use_ref && j->qtype == Q4_QT_F32 && (K & 31u) == 0u &&
        (cs & 31u) == 0u && (cc & 31u) == 0u &&
        ((uintptr_t)j->base & 127u) == 0u && ((uintptr_t)j->X & 127u) == 0u) {
        const float *wf = (const float *)j->base;
        const int do_pf = q4_ptr_is_ddr(vtcm, j->base);
        for (uint32_t r = r0; r < r1; r++) {
            if (do_pf && r + 2u < r1) {
                q4_dma_l2fetch_1d(wf + (size_t)(j->row_start + r + 2u) * K + cs, cc * 4u);
            }
            const float *wr = wf + (size_t)(j->row_start + r) * K + cs;
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                float v = q4_hvx_dot_f32_f32_v81(wr, j->X + (size_t)t * cc, cc);
                if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += v;
                else               j->Y[(size_t)t * j->y_stride + r]  = v;
            }
        }
        return;
    }
    if (!use_ref && j->qtype == Q4_QT_BF16 && (K & 63u) == 0u &&
        (cs & 63u) == 0u && (cc & 63u) == 0u &&
        ((uintptr_t)j->base & 127u) == 0u && ((uintptr_t)j->X & 127u) == 0u) {
        const uint16_t *wb = (const uint16_t *)j->base;
        const float inv_sh = q4_exp2_neg(j->scale_exp_bias);
        const int do_pf = q4_ptr_is_ddr(vtcm, j->base);
        for (uint32_t r = r0; r < r1; r++) {
            if (do_pf && r + 2u < r1) {
                q4_dma_l2fetch_1d(wb + (size_t)(j->row_start + r + 2u) * K + cs, cc * 2u);
            }
            const uint16_t *wr = wb + (size_t)(j->row_start + r) * K + cs;
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                float v = q4_hvx_dot_bf16_f32_v81(wr, j->X + (size_t)t * cc, cc) * inv_sh;
                if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += v;
                else               j->Y[(size_t)t * j->y_stride + r]  = v;
            }
        }
        return;
    }
    if (!use_ref && j->qtype == Q4_QT_F16 && j->Xf16 && (K & 63u) == 0u &&
        (cs & 63u) == 0u && (cc & 63u) == 0u &&
        ((uintptr_t)j->base & 127u) == 0u && ((uintptr_t)j->Xf16 & 127u) == 0u) {
        const uint16_t *wh = (const uint16_t *)j->base;
        const float inv_sh = q4_exp2_neg(j->scale_exp_bias);
        const int do_pf = q4_ptr_is_ddr(vtcm, j->base);
        for (uint32_t r = r0; r < r1; r++) {
            if (do_pf && r + 2u < r1) {
                q4_dma_l2fetch_1d(wh + (size_t)(j->row_start + r + 2u) * K + cs, cc * 2u);
            }
            const uint16_t *wr = wh + (size_t)(j->row_start + r) * K + cs;
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                float v = q4_hvx_dot_f16_f16_v81(wr, j->Xf16 + (size_t)t * cc, cc) * inv_sh;
                if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += v;
                else               j->Y[(size_t)t * j->y_stride + r]  = v;
            }
        }
        return;
    }

    if (!use_ref) {
        q4_note_scalar_fallback(j->ctx, j->layout_mode, j->qtype, r1 - r0);
    }
#endif
    (void)use_ref;

    /* Exact scalar C11 reference path (Q4_STEP_FLAG_REF_C_KERNELS or unvectorized rare edge case). */
    float *tmp = j->ctx->worker_dq + (size_t)wid * 12288u;
    for (uint32_t r = r0; r < r1; r++) {
        (void)q4_dequant_row_ref(j->qtype, j->layout_mode, j->qmode, j->scale_exp_bias,
                                 j->base, j->plane_off, j->row_start + r, K, tmp);
        const float *ws = tmp + cs;
        for (uint32_t t = 0u; t < j->batch_k; t++) {
            const float *xr = j->X + (size_t)t * cc;
            float sum;
#ifdef __hexagon__
            if (!use_ref && (cc & 31u) == 0u &&
                ((uintptr_t)ws & 127u) == 0u && ((uintptr_t)xr & 127u) == 0u) {
                sum = q4_hvx_dot_f32_f32_v81(ws, xr, cc);
            } else
#endif
            {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                uint32_t c = 0u;
                for (; c + 4u <= cc; c += 4u) {
                    acc0 += ws[c + 0u] * xr[c + 0u];
                    acc1 += ws[c + 1u] * xr[c + 1u];
                    acc2 += ws[c + 2u] * xr[c + 2u];
                    acc3 += ws[c + 3u] * xr[c + 3u];
                }
                sum = (acc0 + acc1) + (acc2 + acc3);
                for (; c < cc; c++) sum += ws[c] * xr[c];
            }
            if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += sum;
            else               j->Y[(size_t)t * j->y_stride + r]  = sum;
        }
    }
}

#ifdef __hexagon__
/* Bit-exact 8-thread parallel activation quantization for group-64 / group-32. */
typedef struct {
    const float *x;
    int8_t      *q_out;
    float       *d_out;
    int32_t     *sum_out;
    uint32_t     total_groups;
    int          is_g64;
} q4_act_quant_job_t;

static void q4_act_quant_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_act_quant_job_t *j = (const q4_act_quant_job_t *)arg;
    const uint32_t gpw = (j->total_groups + nw - 1u) / nw;
    const uint32_t g0  = wid * gpw;
    if (g0 >= j->total_groups) return;
    const uint32_t g1  = (g0 + gpw < j->total_groups) ? (g0 + gpw) : j->total_groups;
    const uint32_t ng  = g1 - g0;
    if (j->is_g64) {
        q4_quantize_q8_g64_ref(j->x + (size_t)g0 * 64u, ng * 64u,
                               j->q_out + (size_t)g0 * 64u,
                               j->d_out + g0, j->sum_out + g0);
    } else {
        q4_quantize_q8_g32_ref(j->x + (size_t)g0 * 32u, ng * 32u,
                               j->q_out + (size_t)g0 * 32u,
                               j->d_out + g0, j->sum_out + g0);
    }
}
#endif

static void q4_linear_dispatch(q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
                               uint32_t qmode, int8_t scale_exp_bias,
                               const uint8_t *base, const uint32_t *plane_off,
                               uint32_t k_cols, uint32_t col_start, uint32_t col_count,
                               uint32_t row_start, uint32_t row_count,
                               const float *X, uint32_t batch_k, uint32_t step_flags,
                               float *Y, uint32_t y_stride, int accumulate) {
    if (!ctx || !base || !X || !Y || k_cols == 0u || col_count == 0u ||
        row_count == 0u || batch_k == 0u) {
        return;
    }

    const uint32_t cap_k = (ctx->act_q8_cap_k > 0u) ? ctx->act_q8_cap_k : Q4_MAX_BATCH_K;
    uint32_t step_k = (cap_k < Q4_MAX_BATCH_K) ? cap_k : Q4_MAX_BATCH_K;

#ifdef __hexagon__
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    const int has_vtcm = (vtcm && vtcm->luts.base && vtcm->pinned_scratch &&
                          vtcm->pinned_stride >= 2048u) ? 1 : 0;
    const int want_t32 = (!use_ref && col_count <= 12288u && ctx->act_q8_buf &&
                          q4_can_tile32_slice(qtype, layout_mode, base, k_cols, col_start, col_count));
    const int want_leg = (!use_ref && !want_t32 && col_count <= 12288u && ctx->act_q8_buf &&
                          q4_can_legacy_hvx_slice(qtype, layout_mode, plane_off, k_cols,
                                                  col_start, col_count, has_vtcm));
    const int need_align_x = (!use_ref && !want_t32 && !want_leg &&
                              (qtype == Q4_QT_F32 || qtype == Q4_QT_BF16) &&
                              ((uintptr_t)X & 127u) != 0u &&
                              ((qtype == Q4_QT_F32) ? ((col_count & 31u) == 0u)
                                                    : ((col_count & 63u) == 0u)));
    const int want_f16 = (!use_ref && qtype == Q4_QT_F16 && (k_cols & 63u) == 0u &&
                          (col_start & 63u) == 0u && (col_count & 63u) == 0u &&
                          ((uintptr_t)base & 127u) == 0u);
    if (!want_t32 && !want_leg) step_k = Q4_MAX_BATCH_K;
#endif

    for (uint32_t t0 = 0u; t0 < batch_k; t0 += step_k) {
        uint32_t bk = (batch_k - t0 > step_k) ? step_k : (batch_k - t0);
        const float    *x_blk = X + (size_t)t0 * col_count;
        float          *x_al  = NULL;
        uint16_t       *xf16  = NULL;
        const int8_t   *xq    = NULL;
        const float    *xd    = NULL;
        const int32_t  *xsum  = NULL;
        int             leg_ok = 0;

#ifdef __hexagon__
        if (want_t32) {
            const uint32_t ng_tot = bk * (col_count >> 6);
            if (ng_tot >= 32u && q4_session_n_workers(ctx->sess) > 1u) {
                q4_act_quant_job_t qj;
                qj.x            = x_blk;
                qj.q_out        = ctx->act_q8_buf;
                qj.d_out        = ctx->act_d_buf;
                qj.sum_out      = ctx->act_sum_buf;
                qj.total_groups = ng_tot;
                qj.is_g64       = 1;
                q4_pool_dispatch(ctx->sess, q4_act_quant_worker, &qj);
            } else {
                q4_quantize_q8_g64_ref(x_blk, bk * col_count,
                                       ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
            }
            xq   = ctx->act_q8_buf;
            xd   = ctx->act_d_buf;
            xsum = ctx->act_sum_buf;
        } else if (want_leg) {
            const uint32_t ng_tot = bk * (col_count >> 5);
            if (ng_tot >= 64u && q4_session_n_workers(ctx->sess) > 1u) {
                q4_act_quant_job_t qj;
                qj.x            = x_blk;
                qj.q_out        = ctx->act_q8_buf;
                qj.d_out        = ctx->act_d_buf;
                qj.sum_out      = ctx->act_sum_buf;
                qj.total_groups = ng_tot;
                qj.is_g64       = 0;
                q4_pool_dispatch(ctx->sess, q4_act_quant_worker, &qj);
            } else {
                q4_quantize_q8_g32_ref(x_blk, bk * col_count,
                                       ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
            }
            xq     = ctx->act_q8_buf;
            xd     = ctx->act_d_buf;
            xsum   = ctx->act_sum_buf;
            leg_ok = 1;
        } else if (need_align_x) {
            size_t xb = (size_t)bk * col_count * sizeof(float);
            size_t ab = (xb + 127u) & ~(size_t)127u;
            x_al = (float *)memalign(128u, ab);
            if (x_al) {
                memcpy(x_al, x_blk, xb);
                x_blk = x_al;
            }
        } else if (want_f16) {
            size_t nb = (size_t)bk * col_count;
            size_t ab = (nb * 2u + 127u) & ~(size_t)127u;
            xf16 = (uint16_t *)memalign(128u, ab);
            if (xf16) {
                for (size_t i = 0; i < nb; i++) xf16[i] = q4_clamp_f32_to_f16(x_blk[i]);
            }
        }
#endif

        q4_lin_job_t job;
        job.ctx            = ctx;
        job.qtype          = qtype;
        job.layout_mode    = layout_mode;
        job.qmode          = qmode;
        job.scale_exp_bias = scale_exp_bias;
        job.base           = base;
        job.plane_off      = plane_off;
        job.k_cols         = k_cols;
        job.col_start      = col_start;
        job.col_count      = col_count;
        job.row_start      = row_start;
        job.row_count      = row_count;
        job.X              = x_blk;
        job.Xf16           = xf16;
        job.Xq             = xq;
        job.Xd             = xd;
        job.Xsum           = xsum;
        job.batch_k        = bk;
        job.step_flags     = step_flags;
        job.use_legacy_hvx = leg_ok;
        job.accumulate     = accumulate;
        job.Y              = Y + (size_t)t0 * y_stride;
        job.y_stride       = y_stride;

        int dispatched = 0;
#ifdef __hexagon__
        /* Arm 3: Hardware uDMA srcbypass=1 double-buffered ping-pong into 2x 2.1 MiB VTCM
         * for ALL dense projections (hc, shared, gdn, qsa, lm_head, router, mtp, dflash2)!
         * Keeps quantized activations hot inside vtcm->moe.x_moe (512 KiB).
         * Guarded by !ctx->dma_busy_moe so active MoE expert ping-pong DMA is NEVER aliased. */
        q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
        if (!use_ref && !ctx->dma_busy_moe && col_start == 0u && col_count == k_cols &&
            vtcm && dma && dma->udma_enabled &&
            vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
            ((uintptr_t)vtcm->moe.expert_buf[0] & 127u) == 0u &&
            ((uintptr_t)vtcm->moe.expert_buf[1] & 127u) == 0u &&
            ((uintptr_t)base & 127u) == 0u && q4_ptr_is_ddr(vtcm, base)) {
            const uint32_t slot_cap = (vtcm->moe.expert_buf_bytes < 0x00FFFFFFu)
                                    ? vtcm->moe.expert_buf_bytes : 0x00FFFFFFu;
            uint8_t *vbuf[2] = { vtcm->moe.expert_buf[0], vtcm->moe.expert_buf[1] };
            float *y_blk = Y + (size_t)t0 * y_stride;

            /* Stage quantized or float activations into disjoint vtcm->moe.x_moe if they fit. */
            if (vtcm->moe.x_moe && ((uintptr_t)vtcm->moe.x_moe & 127u) == 0u) {
                if (want_t32 && xq && xd && xsum) {
                    size_t qb = ((size_t)bk * col_count + 127u) & ~(size_t)127u;
                    size_t gb = ((size_t)bk * (col_count >> 6) * sizeof(float) + 127u) & ~(size_t)127u;
                    if (qb + 2u * gb <= (size_t)vtcm->moe.x_moe_bytes) {
                        uint8_t *vp = vtcm->moe.x_moe;
                        memcpy(vp, xq, (size_t)bk * col_count);
                        memcpy(vp + qb, xd, (size_t)bk * (col_count >> 6) * sizeof(float));
                        memcpy(vp + qb + gb, xsum, (size_t)bk * (col_count >> 6) * sizeof(int32_t));
                        job.Xq   = (const int8_t  *)vp;
                        job.Xd   = (const float   *)(vp + qb);
                        job.Xsum = (const int32_t *)(vp + qb + gb);
                    }
                } else if (!want_leg && (qtype == Q4_QT_F32 || qtype == Q4_QT_BF16)) {
                    size_t xb = (size_t)bk * col_count * sizeof(float);
                    if (xb <= (size_t)vtcm->moe.x_moe_bytes) {
                        memcpy(vtcm->moe.x_moe, x_blk, xb);
                        job.X = (const float *)vtcm->moe.x_moe;
                    }
                } else if (want_f16 && xf16) {
                    size_t hb = (size_t)bk * col_count * sizeof(uint16_t);
                    if (hb <= (size_t)vtcm->moe.x_moe_bytes) {
                        memcpy(vtcm->moe.x_moe, xf16, hb);
                        job.Xf16 = (const uint16_t *)vtcm->moe.x_moe;
                    }
                }
            }

            if (want_t32 && (row_start & 31u) == 0u) {
                const size_t tbytes = q4_tile32_bytes(qtype, k_cols);
                const uint32_t total_tiles = (row_count + 31u) >> 5;
                const uint64_t total_bytes = (uint64_t)total_tiles * (uint64_t)tbytes;
                if (total_tiles >= 2u && total_bytes >= 65536ULL &&
                    tbytes > 0u && (tbytes & 127u) == 0u && tbytes <= (size_t)slot_cap) {
                    const uint32_t target = (total_bytes >= 4ULL * 1024ULL * 1024ULL)
                                          ? (512u * 1024u) : (256u * 1024u);
                    uint32_t chunk_tiles = target / (uint32_t)tbytes;
                    if (chunk_tiles == 0u) chunk_tiles = 1u;
                    uint32_t max_tiles = slot_cap / (uint32_t)tbytes;
                    if (chunk_tiles > max_tiles) chunk_tiles = max_tiles;
                    if (chunk_tiles > (total_tiles >> 1)) chunk_tiles = total_tiles >> 1;
                    if (chunk_tiles == 0u) chunk_tiles = 1u;

                    const uint32_t t_base = row_start >> 5;
                    uint32_t c0_tiles = (chunk_tiles < total_tiles) ? chunk_tiles : total_tiles;
                    if (q4_dma_copy_async_1d(dma, 0u, vbuf[0],
                                             base + (size_t)t_base * tbytes,
                                             c0_tiles * (uint32_t)tbytes, 1) == Q4_OK) {
                        uint32_t ci = 0u;
                        for (uint32_t ti = 0u; ti < total_tiles; ti += chunk_tiles, ci++) {
                            const uint32_t cur = ci & 1u;
                            const uint32_t nxt = cur ^ 1u;
                            const uint32_t cur_t = (total_tiles - ti < chunk_tiles)
                                                 ? (total_tiles - ti) : chunk_tiles;
                            const uint32_t r_off = ti << 5;
                            const uint32_t cur_r = (row_count - r_off < (cur_t << 5))
                                                 ? (row_count - r_off) : (cur_t << 5);
                            (void)q4_dma_wait_all(dma);
                            const uint32_t nti = ti + chunk_tiles;
                            if (nti < total_tiles) {
                                const uint32_t nxt_t = (total_tiles - nti < chunk_tiles)
                                                     ? (total_tiles - nti) : chunk_tiles;
                                (void)q4_dma_copy_async_1d(dma, nxt, vbuf[nxt],
                                                           base + (size_t)(t_base + nti) * tbytes,
                                                           nxt_t * (uint32_t)tbytes, 1);
                            }
                            job.base      = vbuf[cur];
                            job.row_start = 0u;
                            job.row_count = cur_r;
                            job.Y         = y_blk + r_off;
                            q4_pool_dispatch(ctx->sess, q4_lin_worker, &job);
                        }
                        dispatched = 1;
                    }
                }
            } else if (!want_t32 && !want_leg && layout_mode == Q4_LAYOUT_ROW_MAJOR &&
                       ((qtype == Q4_QT_F32 && (k_cols & 31u) == 0u) ||
                        (qtype == Q4_QT_BF16 && (k_cols & 63u) == 0u) ||
                        (qtype == Q4_QT_F16 && want_f16 && job.Xf16))) {
                const size_t rbytes = (size_t)k_cols * ((qtype == Q4_QT_F32) ? 4u : 2u);
                const uint64_t total_bytes = (uint64_t)row_count * (uint64_t)rbytes;
                if (row_count >= 16u && total_bytes >= 65536ULL &&
                    rbytes > 0u && (rbytes & 127u) == 0u && rbytes <= (size_t)slot_cap) {
                    const uint32_t target = (total_bytes >= 4ULL * 1024ULL * 1024ULL)
                                          ? (512u * 1024u) : (256u * 1024u);
                    uint32_t chunk_rows = (target / (uint32_t)rbytes) & ~7u;
                    if (chunk_rows == 0u) chunk_rows = target / (uint32_t)rbytes;
                    if (chunk_rows == 0u) chunk_rows = 1u;
                    uint32_t max_rows = slot_cap / (uint32_t)rbytes;
                    if (chunk_rows > max_rows) chunk_rows = max_rows;
                    if (chunk_rows > (row_count >> 1)) chunk_rows = row_count >> 1;
                    if (chunk_rows == 0u) chunk_rows = 1u;

                    uint32_t c0_rows = (chunk_rows < row_count) ? chunk_rows : row_count;
                    if (q4_dma_copy_async_1d(dma, 0u, vbuf[0],
                                             base + (size_t)row_start * rbytes,
                                             c0_rows * (uint32_t)rbytes, 1) == Q4_OK) {
                        uint32_t ci = 0u;
                        for (uint32_t ri = 0u; ri < row_count; ri += chunk_rows, ci++) {
                            const uint32_t cur = ci & 1u;
                            const uint32_t nxt = cur ^ 1u;
                            const uint32_t cur_r = (row_count - ri < chunk_rows)
                                                 ? (row_count - ri) : chunk_rows;
                            (void)q4_dma_wait_all(dma);
                            const uint32_t nri = ri + chunk_rows;
                            if (nri < row_count) {
                                const uint32_t nxt_r = (row_count - nri < chunk_rows)
                                                     ? (row_count - nri) : chunk_rows;
                                (void)q4_dma_copy_async_1d(dma, nxt, vbuf[nxt],
                                                           base + (size_t)(row_start + nri) * rbytes,
                                                           nxt_r * (uint32_t)rbytes, 1);
                            }
                            job.base      = vbuf[cur];
                            job.row_start = 0u;
                            job.row_count = cur_r;
                            job.Y         = y_blk + ri;
                            q4_pool_dispatch(ctx->sess, q4_lin_worker, &job);
                        }
                        dispatched = 1;
                    }
                }
            }
        }
#endif
        if (!dispatched) {
            q4_pool_dispatch(ctx->sess, q4_lin_worker, &job);
        }
        free(x_al);
        free(xf16);
    }
}

#ifdef __hexagon__
/* Stage 2: Deep-HMX FP16 GEMM (K <= 1024 chained, 26.97 TFLOPS on SM8850!)
 * Computes Y[batch_k, row_count] = X[batch_k, K] @ W[row_start..+row_count, K]^T
 * for K % 64 == 0 (K <= 12288 via 4096-col K-tiling!) and batch_k >= 16 when HMX lock
 * succeeds. Uses strictly disjoint Mode-A VTCM slots (x_moe=512K, y_moe=512K,
 * hmx_act=256K, hmx_wgt=512K, hmx_out=16K) — zero aliasing even inside MoE at K=4096!
 * Tail rows (e.g. hc_down_inject=260 -> 256+4) route through vectorized q4_linear_dispatch! */
static int q4_linear_try_hmx_fp16(q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
                                  uint32_t qmode, int8_t scale_exp_bias,
                                  const uint8_t *base, const uint32_t *plane_off,
                                  uint32_t k_cols, uint32_t row_start, uint32_t row_count,
                                  const float *X, uint32_t batch_k,
                                  uint32_t step_flags, float *Y, uint32_t y_stride) {
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) {
        return 0;
    }
    if (batch_k < 16u || (k_cols & 63u) != 0u || k_cols == 0u || k_cols > 12288u) return 0;
    if (row_count < 64u) return 0;

    /* For legacy GGML/HVX_PLANAR quants, avoid scalar q4_dequant_row_ref inside HMX prep
     * when batch_k < 32 unless TILE32 fast unpack applies; wait: HMX stays enabled for all
     * TILE32 formats (fast_t32 == 1 -> zero scalar fallback!) and >=16 F32/BF16/F16. */
    if (layout_mode != Q4_LAYOUT_HVX_TILE32 &&
        qtype != Q4_QT_F32 && qtype != Q4_QT_F16 && qtype != Q4_QT_BF16) {
        return 0;
    }

    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->moe.hmx_act || !vtcm->moe.hmx_wgt || !vtcm->moe.hmx_out ||
        !vtcm->moe.x_moe || !vtcm->moe.y_moe) {
        return 0;
    }
    const uint32_t max_k_tile = (k_cols > 4096u) ? 4096u : k_cols;
    if ((size_t)32u * max_k_tile * 2u > 256u * 1024u)          return 0; /* hmx_act = 256 KiB */
    if ((size_t)max_k_tile * 64u * 2u > 512u * 1024u)          return 0; /* hmx_wgt = 512 KiB */
    if ((size_t)32u * max_k_tile * 2u > vtcm->moe.x_moe_bytes) return 0; /* tmp_a_rm = 512 KiB */
    if ((size_t)max_k_tile * 64u * 2u > vtcm->moe.y_moe_bytes) return 0; /* tmp_w_rm = 512 KiB */

    if (q4_session_lock_hmx(ctx->sess) != Q4_OK) return 0;

    uint8_t  *act_croton = vtcm->moe.hmx_act;
    uint8_t  *wgt_croton = vtcm->moe.hmx_wgt;
    uint8_t  *out_croton = vtcm->moe.hmx_out;
    uint16_t *tmp_a_rm   = (uint16_t *)vtcm->moe.x_moe;           /* disjoint 512 KiB */
    uint16_t *tmp_w_rm   = (uint16_t *)vtcm->moe.y_moe;           /* disjoint 512 KiB */
    uint16_t *tmp_o_rm   = (uint16_t *)(vtcm->moe.hmx_out + 8192u);
    const int use_nop    = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    const uint32_t n_hmx = row_count & ~63u;

    for (uint32_t m0 = 0u; m0 < batch_k; m0 += 32u) {
        uint32_t mb = (batch_k - m0 > 32u) ? 32u : (batch_k - m0);
        for (uint32_t k0 = 0u; k0 < k_cols; k0 += 4096u) {
            uint32_t k_tile = (k_cols - k0 > 4096u) ? 4096u : (k_cols - k0);
            const uint32_t wgt_half_bytes = k_tile * 64u; /* k_tile * 32 * 2 bytes */

            for (uint32_t r = 0u; r < 32u; r++) {
                uint16_t *dst = tmp_a_rm + (size_t)r * k_tile;
                if (r < mb) {
                    const float *src = X + (size_t)(m0 + r) * k_cols + k0;
                    for (uint32_t c = 0u; c < k_tile; c++) {
                        dst[c] = q4_clamp_f32_to_f16(src[c]);
                    }
                } else {
                    memset(dst, 0, (size_t)k_tile * 2u);
                }
            }
            q4_hmx_pack_row_32xK_hf_v81(tmp_a_rm, act_croton, k_tile);

            for (uint32_t n0 = 0u; n0 < n_hmx; n0 += 64u) {
                /* 8-thread HVX dequant + transpose [k_tile, 64] FP16 -> HMX col crotons */
                q4_hmx_prep_w_job_t wj;
                wj.ctx            = ctx;
                wj.qtype          = qtype;
                wj.layout_mode    = layout_mode;
                wj.qmode          = qmode;
                wj.scale_exp_bias = scale_exp_bias;
                wj.base           = base;
                wj.plane_off      = plane_off;
                wj.k_cols         = k_cols;
                wj.k0             = k0;
                wj.k_tile         = k_tile;
                wj.row0           = row_start + n0;
                wj.tmp_w_rm       = tmp_w_rm;
                q4_pool_dispatch(ctx->sess, q4_hmx_prep_w_worker, &wj);
                q4_hmx_pack_col_Kx64_hf_v81(tmp_w_rm, wgt_croton, k_tile, 64u);

                /* Two K<=1024-chained Deep-HMX [32xk_tile]*[k_tilex32] -> [32x32] crotons */
                if (use_nop) {
                    q4_hmx_gemm_32xK_hf_nop_v81(act_croton, wgt_croton,
                                                out_croton, vtcm->hmx_bias_id, k_tile);
                    q4_hmx_gemm_32xK_hf_nop_v81(act_croton, wgt_croton + wgt_half_bytes,
                                                out_croton + 2048u, vtcm->hmx_bias_id, k_tile);
                } else {
                    q4_hmx_gemm_32xK_hf_v81(act_croton, wgt_croton,
                                            out_croton, vtcm->hmx_bias_id, k_tile);
                    q4_hmx_gemm_32xK_hf_v81(act_croton, wgt_croton + wgt_half_bytes,
                                            out_croton + 2048u, vtcm->hmx_bias_id, k_tile);
                }
                /* Single-instruction vdeal(-2) unpack [32, 64] FP16 */
                q4_hmx_unpack_out_32x64_hf_v81(out_croton, tmp_o_rm, 64u);
                for (uint32_t r = 0u; r < mb; r++) {
                    float *yr = Y + (size_t)(m0 + r) * y_stride + n0;
                    const uint16_t *orow = tmp_o_rm + (size_t)r * 64u;
                    if (k0 == 0u) {
                        for (uint32_t j = 0u; j < 64u; j++) yr[j] = q4_f16_to_f32_bits(orow[j]);
                    } else {
                        for (uint32_t j = 0u; j < 64u; j++) yr[j] += q4_f16_to_f32_bits(orow[j]);
                    }
                }
            }
        }
    }

    q4_session_unlock_hmx(ctx->sess);

    /* Vectorized HVX tail rows when row_count % 64 != 0 (e.g. hc_down_inject=260 -> 4 rows). */
    if (n_hmx < row_count) {
        q4_linear_dispatch(ctx, qtype, layout_mode, qmode, scale_exp_bias,
                           base, plane_off, k_cols, 0u, k_cols,
                           row_start + n_hmx, row_count - n_hmx,
                           X, batch_k, step_flags, Y + n_hmx, y_stride, 0);
    }
    return 1;
}
#endif /* __hexagon__ */

static float *q4_alloc_fwht_rot(const float *X, uint32_t batch_k, uint32_t k_cols,
                                uint16_t fwht_blk, uint32_t tflags, uint32_t fwht_seed,
                                uint32_t step_flags) {
    if (fwht_blk == 0u) return NULL;
    const size_t bytes = (size_t)batch_k * k_cols * sizeof(float);
#ifdef __hexagon__
    /* 128B alignment is MANDATORY for HVX vmem in q4_hvx_fwht64_f32_v81! */
    size_t abytes = (bytes + 127u) & ~(size_t)127u;
    float *rot = (float *)memalign(128u, abytes);
#else
    float *rot = (float *)malloc(bytes);
    (void)step_flags;
#endif
    if (!rot) return NULL;
    memcpy(rot, X, bytes);
    for (uint32_t t = 0u; t < batch_k; t++) {
        float *row = rot + (size_t)t * k_cols;
#ifdef __hexagon__
        if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && fwht_blk == 64u &&
            (k_cols & 63u) == 0u && ((uintptr_t)row & 127u) == 0u) {
            q4_fwht64_apply_hvx(row, k_cols, tflags, fwht_seed);
            continue;
        }
#endif
        (void)q4_fwht_apply_ref(row, k_cols, fwht_blk, tflags, fwht_seed);
    }
    return rot;
}

void q4_linear_raw_f32(q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
                       uint32_t tflags, uint16_t fwht_blk, uint32_t fwht_seed,
                       int8_t scale_exp_bias, const uint8_t *base,
                       const uint32_t *plane_off, uint32_t k_cols, uint32_t n_rows,
                       const float *X, uint32_t batch_k, uint32_t step_flags,
                       float *Y, uint32_t y_stride) {
    if (!ctx || !base || !X || !Y || k_cols == 0u || n_rows == 0u || batch_k == 0u) return;

    float *x_rot_alloc = q4_alloc_fwht_rot(X, batch_k, k_cols, fwht_blk, tflags, fwht_seed, step_flags);
    const float *x_use = x_rot_alloc ? x_rot_alloc : X;

#ifdef __hexagon__
    if (q4_linear_try_hmx_fp16(ctx, qtype, layout_mode, tflags & Q4_QMODE_MASK,
                               scale_exp_bias, base, plane_off, k_cols,
                               0u, n_rows, x_use, batch_k, step_flags, Y, y_stride)) {
        free(x_rot_alloc);
        return;
    }
#endif

    q4_linear_dispatch(ctx, qtype, layout_mode, tflags & Q4_QMODE_MASK, scale_exp_bias,
                       base, plane_off, k_cols, 0u, k_cols,
                       0u, n_rows, x_use, batch_k, step_flags, Y, y_stride, 0);
    free(x_rot_alloc);
}

void q4_linear_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                   const float *X, uint32_t batch_k,
                   uint32_t row_start, uint32_t row_count,
                   uint32_t flags, float *Y, uint32_t y_stride) {
    if (!ctx || !W || !W->data || !X || !Y || row_count == 0u || batch_k == 0u) return;

    float *x_rot_alloc = q4_alloc_fwht_rot(X, batch_k, W->k_cols, W->fwht_block_size,
                                           W->flags, W->fwht_seed, flags);
    const float *x_use = x_rot_alloc ? x_rot_alloc : X;

#ifdef __hexagon__
    if (q4_linear_try_hmx_fp16(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK,
                               W->scale_exp_bias, W->data, W->plane_off, W->k_cols,
                               row_start, row_count, x_use, batch_k, flags, Y, y_stride)) {
        free(x_rot_alloc);
        return;
    }
#endif

    q4_linear_dispatch(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK, W->scale_exp_bias,
                       W->data, W->plane_off, W->k_cols, 0u, W->k_cols,
                       row_start, row_count, x_use, batch_k, flags, Y, y_stride, 0);
    free(x_rot_alloc);
}

/* Parallel 8-thread HVX column-slice matvec (used for fused blk.40.nextn.eh_proj [4096, 2048]
 * split into E=[0:2048] & H=[2048:4096]). Block-diagonal FWHT stays exact when aligned! */
void q4_linear_col_slice_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                             const float *X, uint32_t batch_k,
                             uint32_t col_start, uint32_t col_count,
                             uint32_t flags, float *Y, int accumulate) {
    if (!ctx || !W || !W->data || !X || !Y || col_count == 0u || batch_k == 0u) return;

    float *x_rot_alloc = NULL;
    if (W->fwht_block_size != 0u &&
        (col_start % W->fwht_block_size) == 0u &&
        (col_count % W->fwht_block_size) == 0u) {
        x_rot_alloc = q4_alloc_fwht_rot(X, batch_k, col_count, W->fwht_block_size,
                                        W->flags, W->fwht_seed, flags);
    }
    const float *x_use = x_rot_alloc ? x_rot_alloc : X;

    q4_linear_dispatch(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK, W->scale_exp_bias,
                       W->data, W->plane_off, W->k_cols, col_start, col_count,
                       0u, W->n_rows, x_use, batch_k, flags, Y, W->n_rows, accumulate);
    free(x_rot_alloc);
}

/* 1-bit FWHT-64 lm_head shortlist (63.6 MB W1_SIGN + optional 485 KB rnorm) ->
 * top-M exact rerank (default M=1024; 7.7x cheaper draft lm_head read!). */
typedef struct {
    float    score;
    uint32_t id;
} q4_cand_t;

static inline void minheap_push(q4_cand_t *h, uint32_t *sz, uint32_t cap, float sc, uint32_t id) {
    uint32_t n = *sz;
    if (n < cap) {
        h[n].score = sc;
        h[n].id    = id;
        (*sz) = n + 1u;
        uint32_t i = n;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1;
            if (h[p].score < h[i].score || (h[p].score == h[i].score && h[p].id > h[i].id)) break;
            q4_cand_t tmp = h[p]; h[p] = h[i]; h[i] = tmp;
            i = p;
        }
        return;
    }
    if (sc < h[0].score || (sc == h[0].score && id > h[0].id)) return;
    h[0].score = sc;
    h[0].id    = id;
    uint32_t i = 0u;
    for (;;) {
        uint32_t l = 2u * i + 1u, r = l + 1u, sm = i;
        if (l < cap && (h[l].score < h[sm].score || (h[l].score == h[sm].score && h[l].id > h[sm].id))) sm = l;
        if (r < cap && (h[r].score < h[sm].score || (h[r].score == h[sm].score && h[r].id > h[sm].id))) sm = r;
        if (sm == i) break;
        q4_cand_t tmp = h[i]; h[i] = h[sm]; h[sm] = tmp;
        i = sm;
    }
}

typedef struct {
    q4_engine_ctx_t *ctx;
    const uint8_t   *w1;
    const uint8_t   *x_bits;
    const uint16_t  *rn16;
    const float     *rn32;
    uint32_t         K;
    uint32_t         V;
    uint32_t         row_bytes;
    uint32_t         top_m;
    uint8_t          layout_mode;
    int              use_ref;
    q4_cand_t       *worker_heaps; /* [Q4_DSP_MAX_WORKERS * top_m] */
    uint32_t         worker_hsz[Q4_DSP_MAX_WORKERS];
} q4_w1_scan_job_t;

static void q4_w1_scan_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_w1_scan_job_t *j = (q4_w1_scan_job_t *)arg;
    if (wid >= Q4_DSP_MAX_WORKERS) return;
    const uint32_t chunk = (j->V + nw - 1u) / nw;
    const uint32_t v0 = wid * chunk;
    if (v0 >= j->V) { j->worker_hsz[wid] = 0u; return; }
    const uint32_t v1 = (v0 + chunk < j->V) ? (v0 + chunk) : j->V;
    q4_cand_t *lh = j->worker_heaps + (size_t)wid * j->top_m;
    uint32_t hsz = 0u;
    const uint32_t rb = j->row_bytes;
    const uint32_t K  = j->K;
    const uint8_t *w1 = j->w1;
    const uint8_t *xb = j->x_bits;
    const uint16_t *rn16 = j->rn16;
    const float    *rn32 = j->rn32;
    const int fast_w1 = (!j->use_ref && (rb & 127u) == 0u && ((uintptr_t)w1 & 127u) == 0u);
#ifdef __hexagon__
    if (!j->use_ref && !fast_w1) {
        q4_note_scalar_fallback(j->ctx, j->layout_mode, Q4_QT_HVX_W1_SIGN, v1 - v0);
    }
    if (v0 + 16u <= v1) {
        q4_dma_l2fetch_1d(w1 + (size_t)v0 * rb, 16u * rb);
    }
#else
    (void)fast_w1;
#endif
    for (uint32_t v = v0; v < v1; v++) {
#ifdef __hexagon__
        if (((v - v0) & 15u) == 0u && v + 16u < v1) {
            uint32_t cnt = (v + 32u <= v1) ? 16u : (v1 - (v + 16u));
            q4_dma_l2fetch_1d(w1 + (size_t)(v + 16u) * rb, cnt * rb);
        }
#endif
        const uint8_t *wr = w1 + (size_t)v * rb;
        int32_t corr;
#ifdef __hexagon__
        if (fast_w1) {
            corr = q4_hvx_xnor_popcnt_w1_v81(wr, xb, rb);
        } else
#endif
        {
            uint32_t mismatches = 0u;
            const uint64_t *a64 = (const uint64_t *)wr;
            const uint64_t *b64 = (const uint64_t *)xb;
            for (uint32_t q = 0u; q < (rb >> 3); q++) {
                mismatches += (uint32_t)__builtin_popcountll(a64[q] ^ b64[q]);
            }
            corr = (int32_t)K - 2 * (int32_t)mismatches;
        }
        float sc = (float)corr;
        if (rn16)      sc *= q4_f16_to_f32_bits(rn16[v]);
        else if (rn32) sc *= rn32[v];
        minheap_push(lh, &hsz, j->top_m, sc, v);
    }
    j->worker_hsz[wid] = hsz;
}

int q4_lm_head_shortlist_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                             const q4_tensor_view_t *W_1bit,
                             const q4_tensor_view_t *W_rnorm,
                             const float *x_row, uint32_t step_flags,
                             uint32_t top_m, float *logits_out,
                             uint32_t *top16_ids, float *top16_vals,
                             uint32_t *argmax_out) {
    if (!ctx || !W_full || !W_full->data || !W_1bit || !W_1bit->data || !x_row) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t K = W_1bit->k_cols;
    const uint32_t V = W_1bit->n_rows;
    if (top_m == 0u || top_m > V) top_m = (V < Q4_SHORTLIST_TOP_K) ? V : Q4_SHORTLIST_TOP_K;

    if (K > Q4_HIDDEN_SIZE || W_full->k_cols > Q4_HIDDEN_SIZE) return Q4_ERR_INVALID_ARG;
#ifdef __hexagon__
    float *x_rot = (float *)memalign(128u, Q4_HIDDEN_SIZE * sizeof(float));
#else
    float *x_rot = (float *)malloc(Q4_HIDDEN_SIZE * sizeof(float));
#endif
    if (!x_rot) return Q4_ERR_INTERNAL;
    memcpy(x_rot, x_row, (size_t)K * sizeof(float));
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    if (W_1bit->fwht_block_size) {
#ifdef __hexagon__
        if (!use_ref && W_1bit->fwht_block_size == 64u && (K & 63u) == 0u) {
            q4_fwht64_apply_hvx(x_rot, K, W_1bit->flags, W_1bit->fwht_seed);
        } else
#endif
        {
            (void)q4_fwht_apply_ref(x_rot, K, W_1bit->fwht_block_size, W_1bit->flags, W_1bit->fwht_seed);
        }
    }
    uint8_t x_bits[Q4_HIDDEN_SIZE / 8u] __attribute__((aligned(128)));
    q4_pack_w1_sign_f32(x_rot, K, x_bits);

    q4_cand_t *heap = (q4_cand_t *)malloc((size_t)top_m * sizeof(q4_cand_t));
    if (!heap) { free(x_rot); return Q4_ERR_INTERNAL; }
    uint32_t hsz = 0u;
    const uint32_t row_bytes = K >> 3;
    const uint8_t *w1 = W_1bit->data;
    const uint16_t *rn16 = (W_rnorm && W_rnorm->data && W_rnorm->qtype == Q4_QT_F16)
                         ? (const uint16_t *)W_rnorm->data : NULL;
    const float    *rn32 = (W_rnorm && W_rnorm->data && W_rnorm->qtype == Q4_QT_F32)
                         ? (const float *)W_rnorm->data : NULL;

    q4_cand_t *wheaps = (V >= 4096u)
                      ? (q4_cand_t *)malloc((size_t)Q4_DSP_MAX_WORKERS * top_m * sizeof(q4_cand_t))
                      : NULL;
    if (wheaps) {
        q4_w1_scan_job_t sj;
        memset(&sj, 0, sizeof(sj));
        sj.ctx          = ctx;
        sj.w1           = w1;
        sj.x_bits       = x_bits;
        sj.rn16         = rn16;
        sj.rn32         = rn32;
        sj.K            = K;
        sj.V            = V;
        sj.row_bytes    = row_bytes;
        sj.top_m        = top_m;
        sj.layout_mode  = W_1bit->layout_mode;
        sj.use_ref      = use_ref;
        sj.worker_heaps = wheaps;
        q4_pool_dispatch(ctx->sess, q4_w1_scan_worker, &sj);
        for (uint32_t w = 0u; w < Q4_DSP_MAX_WORKERS; w++) {
            const q4_cand_t *lh = wheaps + (size_t)w * top_m;
            uint32_t n = sj.worker_hsz[w];
            for (uint32_t i = 0u; i < n; i++) {
                minheap_push(heap, &hsz, top_m, lh[i].score, lh[i].id);
            }
        }
        free(wheaps);
    } else {
        for (uint32_t v = 0u; v < V; v++) {
            const uint8_t *wr = w1 + (size_t)v * row_bytes;
            int32_t corr;
#ifdef __hexagon__
            if (!use_ref && (row_bytes & 127u) == 0u && ((uintptr_t)wr & 127u) == 0u) {
                corr = q4_hvx_xnor_popcnt_w1_v81(wr, x_bits, row_bytes);
            } else
#endif
            {
#ifdef __hexagon__
                if (!use_ref && v == 0u) q4_note_scalar_fallback(ctx, W_1bit->layout_mode, Q4_QT_HVX_W1_SIGN, V);
#endif
                uint32_t mismatches = 0u;
                const uint64_t *a64 = (const uint64_t *)wr;
                const uint64_t *b64 = (const uint64_t *)x_bits;
                for (uint32_t q = 0u; q < (row_bytes >> 3); q++) {
                    mismatches += (uint32_t)__builtin_popcountll(a64[q] ^ b64[q]);
                }
                corr = (int32_t)K - 2 * (int32_t)mismatches;
            }
            float sc = (float)corr;
            if (rn16)      sc *= q4_f16_to_f32_bits(rn16[v]);
            else if (rn32) sc *= rn32[v];
            minheap_push(heap, &hsz, top_m, sc, v);
        }
    }

    if (logits_out) {
        for (uint32_t v = 0u; v < V; v++) logits_out[v] = -1e30f;
    }

    /* Exact rerank of top-M candidates against full-precision W_full (HVX-vectorized!) */
    float *x_full = x_rot;
    const uint32_t Kf = W_full->k_cols;
    memcpy(x_full, x_row, (size_t)Kf * sizeof(float));
    if (W_full->fwht_block_size) {
#ifdef __hexagon__
        if (!use_ref && W_full->fwht_block_size == 64u && (Kf & 63u) == 0u) {
            q4_fwht64_apply_hvx(x_full, Kf, W_full->flags, W_full->fwht_seed);
        } else
#endif
        {
            (void)q4_fwht_apply_ref(x_full, Kf, W_full->fwht_block_size,
                                    W_full->flags, W_full->fwht_seed);
        }
    }

#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    const int has_vtcm = (vtcm && vtcm->luts.base && vtcm->pinned_scratch &&
                          vtcm->pinned_stride >= 2048u) ? 1 : 0;
    const int rr_t32 = (!use_ref && ctx->act_q8_buf &&
                        q4_can_tile32_slice(W_full->qtype, W_full->layout_mode,
                                            W_full->data, Kf, 0u, Kf));
    const int rr_leg = (!use_ref && !rr_t32 && ctx->act_q8_buf &&
                        q4_can_legacy_hvx_slice(W_full->qtype, W_full->layout_mode,
                                                W_full->plane_off, Kf, 0u, Kf, has_vtcm));
    const int rr_f32 = (!use_ref && W_full->qtype == Q4_QT_F32 && (Kf & 31u) == 0u &&
                        ((uintptr_t)W_full->data & 127u) == 0u);
    const int rr_bf16 = (!use_ref && W_full->qtype == Q4_QT_BF16 && (Kf & 63u) == 0u &&
                         ((uintptr_t)W_full->data & 127u) == 0u);
    const float rr_inv_sh = q4_exp2_neg(W_full->scale_exp_bias);
    uint8_t *vscr = has_vtcm ? vtcm->pinned_scratch : (uint8_t *)ctx->worker_dq;
    const q4_vtcm_luts_t *luts = has_vtcm ? &vtcm->luts : NULL;
    if (rr_t32) {
        q4_quantize_q8_g64_ref(x_full, Kf, ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
    } else if (rr_leg) {
        q4_quantize_q8_g32_ref(x_full, Kf, ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
    } else if (!use_ref && !rr_f32 && !rr_bf16 && hsz > 0u) {
        q4_note_scalar_fallback(ctx, W_full->layout_mode, W_full->qtype, hsz);
    }
#endif

    float *tmp = ctx->worker_dq;
    float best_v = -1e30f;
    uint32_t best_id = 0u;
    q4_cand_t t16[16];
    uint32_t t16_sz = 0u;

    for (uint32_t i = 0u; i < hsz; i++) {
        uint32_t vid = heap[i].id;
        float val;
#ifdef __hexagon__
        if (rr_t32) {
            q4_dot_tile32_row_batch_hvx(W_full->qtype, W_full->scale_exp_bias, W_full->data,
                                        vid, Kf, 0u, Kf, ctx->act_q8_buf, ctx->act_d_buf,
                                        ctx->act_sum_buf, 1u, vscr, &val);
        } else if (rr_leg) {
            q4_dot_legacy_row_batch_hvx(W_full->qtype, W_full->layout_mode, W_full->scale_exp_bias,
                                        W_full->data, W_full->plane_off, vid, Kf, 0u, Kf,
                                        ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                                        1u, luts, vscr, &val);
        } else if (rr_f32) {
            val = q4_hvx_dot_f32_f32_v81((const float *)W_full->data + (size_t)vid * Kf, x_full, Kf);
        } else if (rr_bf16) {
            val = q4_hvx_dot_bf16_f32_v81((const uint16_t *)W_full->data + (size_t)vid * Kf, x_full, Kf) * rr_inv_sh;
        } else
#endif
        {
            val = q4_dot_row_ref(W_full->qtype, W_full->layout_mode, W_full->flags & Q4_QMODE_MASK,
                                 W_full->scale_exp_bias, W_full->data, W_full->plane_off,
                                 vid, Kf, x_full, tmp);
        }
        if (logits_out) logits_out[vid] = val;
        if (val > best_v || (val == best_v && vid < best_id)) {
            best_v  = val;
            best_id = vid;
        }
        if (top16_ids && top16_vals) {
            minheap_push(t16, &t16_sz, 16u, val, vid);
        }
    }

    if (argmax_out) *argmax_out = best_id;
    if (top16_ids && top16_vals) {
        /* Sort descending (lowest ID breaks ties) */
        for (uint32_t i = 0u; i < t16_sz; i++) {
            for (uint32_t k = i + 1u; k < t16_sz; k++) {
                if (t16[k].score > t16[i].score ||
                    (t16[k].score == t16[i].score && t16[k].id < t16[i].id)) {
                    q4_cand_t s = t16[i]; t16[i] = t16[k]; t16[k] = s;
                }
            }
            top16_ids[i]  = t16[i].id;
            top16_vals[i] = t16[i].score;
        }
    }

    (void)use_ref;
    free(heap);
    free(x_rot);
    return Q4_OK;
}
