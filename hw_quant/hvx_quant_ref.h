/*
 * hvx_quant_ref.h - Q4-RM11-HVX Standalone C11 Reference Codec & FWHT-64/128 (v1.1)
 *
 * Synced to include\q4_format.h (q4_qtype_t = 40..44) and upgraded
 * with Diamond v2/v3 verified techniques (2^b FP16 scale-shift, 0-ULP FP16 magic-bias
 * unpack constants, strict subnormal/overflow ScaleAuditStats, zero-scale guard).
 *
 * Strictly valid ISO C11 (compilable by hexagon-clang -mv81, aarch64-linux-android35-clang,
 * x86_64 gcc/clang). Zero external dependencies beyond <stdint.h>, <stddef.h>, <math.h>.
 *
 * Tile layout (Q4_LAYOUT_HVX_TILE32): N_TILE = 32 rows, GROUP_SIZE = 64 weights.
 *   - Q4_QT_HVX_Q8_G64 (40, 8.25 bpw): int8 [-127..127],      uniform scale_exp_bias = +7 (128x)
 *   - Q4_QT_HVX_W6_G64 (41, 6.25 bpw): mid-riser (2*q - 63),  uniform scale_exp_bias = +7 (128x)
 *   - Q4_QT_HVX_W4_G64 (42, 4.25 bpw): mid-riser (2*q - 15),  uniform scale_exp_bias = +7 (128x)
 *   - Q4_QT_HVX_W3_G64 (43, 3.25 bpw): mid-riser (2*q -  7),  uniform scale_exp_bias = +7 (128x)
 *   - Q4_QT_HVX_W2_G64 (44, 2.25 bpw): mid-riser (2*q -  3),  uniform scale_exp_bias = +7 (128x)
 *
 * Scale shift convention (Diamond v2, unified bias = +7 for mixed-precision q4_expert_desc_t):
 *   stored_scale = FP16(true_d * 2^scale_exp_bias), where canonical scale_exp_bias = +7 (128x).
 *     w = stored_scale * (q_signed / 128.0f)       [for Q8]
 *     w = stored_scale * ((2*q - bias) / 128.0f)   [for W2..W6]
 *   Why uniform +7?
 *     1. Single q4_expert_desc_t.scale_exp_bias = +7 works unambiguously even when gate!=down!
 *     2. Matches include/q4_format.h comment "(0, +7, +8)" with ZERO ABI changes.
 *     3. ONE shared FP16 magic-bias OR-mask (0x4801 for W2..W6, 0x4800 for Q8), 0-ULP in binary16!
 *     4. Eliminates subnormals across Qwen4 trunk/experts and cuts DFlash2 succ_cb subnormals -83.5%
 *        (max |d*128| << 65504 with >200x headroom; audited fail-closed via q4_scale_audit_t).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef Q4_HVX_QUANT_REF_H
#define Q4_HVX_QUANT_REF_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Match include/q4_format.h if not already included */
#ifndef Q4_FORMAT_H
enum q4_hvx_qtype_compat {
    Q4_QT_HVX_Q8_G64 = 40, /* 8.25 bpw, K % 256 == 0, N % 32 == 0 */
    Q4_QT_HVX_W6_G64 = 41, /* 6.25 bpw, K % 512 == 0, N % 32 == 0 */
    Q4_QT_HVX_W4_G64 = 42, /* 4.25 bpw, K % 256 == 0, N % 32 == 0 */
    Q4_QT_HVX_W3_G64 = 43, /* 3.25 bpw, K % 512 == 0, N % 32 == 0 */
    Q4_QT_HVX_W2_G64 = 44, /* 2.25 bpw, K % 512 == 0, N % 32 == 0 */
    Q4_QT_HVX_W1_SIGN = 49 /* 1.00 bpw, 1-bit FWHT lm_head shortlist */
};
enum q4_hvx_layout_compat {
    Q4_LAYOUT_HVX_TILE32 = 5 /* Self-contained 32-row, 128B-chunked planar tiles */
};
enum q4_hvx_swizzle_compat {
    Q4_SWZ_HVX_TILE32 = 5
};
#define Q4_TFLAG_FWHT_SIGNS       (1u << 7)
#define Q4_EFLAG_FWHT_SIGNS       (1u << 6)
#endif

/* Canonical uniform Diamond-v2 scale_exp_bias = +7 (128x) stored in
 * q4_{tensor,expert}_desc_t.scale_exp_bias: stored_d = true_d * 2^(scale_exp_bias).
 * NOTE: General decoder supports ANY scale_exp_bias via ldexpf(1.0f, -bias).
 * NOTE: Do NOT reuse bit 10 of flags — include/q4_format.h assigns (1u<<10) to Q4_TFLAG_FWHT_RUDIN_SHAPIRO! */
#define Q4_HVX_CANONICAL_EXP_BIAS 7

static inline int8_t q4_hvx_default_scale_exp_bias(uint32_t qtype) {
    switch (qtype) {
        case Q4_QT_HVX_Q8_G64:
        case Q4_QT_HVX_W6_G64:
        case Q4_QT_HVX_W4_G64:
        case Q4_QT_HVX_W3_G64:
        case Q4_QT_HVX_W2_G64: return (int8_t)Q4_HVX_CANONICAL_EXP_BIAS;
        default:               return 0;
    }
}

static inline float q4_hvx_inv_scale_bias(int8_t scale_exp_bias) {
    return (scale_exp_bias == 0) ? 1.0f : ldexpf(1.0f, -(int)scale_exp_bias);
}

#define Q4_HVX_TILE_ROWS          32u
#define Q4_HVX_GROUP_SIZE         64u
#ifndef Q4_FWHT_SEED_CANONICAL
#define Q4_FWHT_SEED_CANONICAL    0x5134524Du /* "Q4RM" -> selects Q4_FWHT_SIGN_LO/HI */
#endif

/* Balanced Rademacher sign masks (exact popcount = 32 each; zero DC bias; +0.98 dB on hc_attn_up) */
#ifndef Q4_FWHT_SIGN_LO
#define Q4_FWHT_SIGN_LO           0x9D36C6A3596AC534ULL /* popcount = 32 */
#endif
#ifndef Q4_FWHT_SIGN_HI
#define Q4_FWHT_SIGN_HI           0x6A953C5AC356995AULL /* popcount = 32 */
#endif

/* Exhaustively verified 0-ULP FP16 magic-bias constants for UNIFORM scale_exp_bias = +7 (128x).
 * Every code uses IEEE-754 binary16 exp=18 (8.0, ULP=2^-7=1/128), so Sterbenz subtraction is 0-ULP! */
#define Q4_MAGIC_Q8_OR            0x4800u /* (0x4800 | (q_s8+128)) + (-9.0h)     == q_s8 / 128.0 */
#define Q4_MAGIC_Q8_SUB_F16       0xC880u /* -9.0h     = -(8 + 128/128) */
#define Q4_MAGIC_W6_OR            0x4801u /* (0x4801 | (q<<1))     + (-8.5h)     == (2q-63) / 128.0 */
#define Q4_MAGIC_W6_SUB_F16       0xC840u /* -8.5h     = -(8 +  64/128) */
#define Q4_MAGIC_W4_OR            0x4801u /* (0x4801 | (q<<1))     + (-8.125h)   == (2q-15) / 128.0 */
#define Q4_MAGIC_W4_SUB_F16       0xC810u /* -8.125h   = -(8 +  16/128) */
#define Q4_MAGIC_W3_OR            0x4801u /* (0x4801 | (q<<1))     + (-8.0625h)  == (2q-7) / 128.0 */
#define Q4_MAGIC_W3_SUB_F16       0xC808u /* -8.0625h  = -(8 +   8/128) */
#define Q4_MAGIC_W2_OR            0x4801u /* (0x4801 | (q<<1))     + (-8.03125h) == (2q-3) / 128.0 */
#define Q4_MAGIC_W2_SUB_F16       0xC804u /* -8.03125h = -(8 +   4/128) */

/* Scale-shift factor when scale_exp_bias matches q4_hvx_default_scale_exp_bias(qtype) (+7 => 1/128) */
static inline float q4_hvx_inv_scale_shift(uint32_t qtype, int scale_shifted) {
    if (!scale_shifted) return 1.0f;
    return q4_hvx_inv_scale_bias(q4_hvx_default_scale_exp_bias(qtype));
}

/* IEEE-754 binary16 <-> binary32 software helpers (exact round-to-nearest-even, non-FTZ!) */
static inline float q4_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cvt;
    cvt.u = bits;
    return cvt.f;
}

static inline uint16_t q4_f32_to_fp16(float x) {
    union { float f; uint32_t u; } cvt;
    cvt.f = x;
    uint32_t u = cvt.u;
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? (mant >> 13) | 1u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t rb = 1u << (shift - 1);
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > rb || (rem == rb && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x0400u) {
            m = 0;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

/* Diamond-style FP16 Scale Audit record (fail closed on nan_or_inf > 0) */
typedef struct q4_hvx_scale_audit_s {
    uint64_t total_scales;
    uint64_t zero_count;
    uint64_t subnormal_count;
    uint64_t nan_or_inf_count;
    float    nonzero_min;
    float    nonzero_max;
} q4_hvx_scale_audit_t;

static inline void q4_audit_fp16_scales(const uint16_t *scales, size_t count, q4_hvx_scale_audit_t *st) {
    st->total_scales = count;
    st->zero_count = 0;
    st->subnormal_count = 0;
    st->nan_or_inf_count = 0;
    st->nonzero_min = 1e30f;
    st->nonzero_max = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        uint16_t h = scales[i];
        uint16_t e = (uint16_t)((h >> 10) & 0x1Fu);
        uint16_t m = (uint16_t)(h & 0x03FFu);
        if (e == 31u) { st->nan_or_inf_count++; continue; }
        if (e == 0u && m == 0u) { st->zero_count++; continue; }
        if (e == 0u) st->subnormal_count++;
        float v = fabsf(q4_fp16_to_f32(h));
        if (v < st->nonzero_min) st->nonzero_min = v;
        if (v > st->nonzero_max) st->nonzero_max = v;
    }
    if (st->nonzero_max == 0.0f) st->nonzero_min = 0.0f;
}

/* Exact byte size of one 32-row tile (0 if unsupported qtype/alignment) */
static inline size_t q4_hvx_tile_bytes(uint32_t qtype, uint32_t K) {
    switch (qtype) {
        case Q4_QT_HVX_Q8_G64: return (K % 256u) ? 0u : (size_t)33u * K;
        case Q4_QT_HVX_W6_G64: return (K % 512u) ? 0u : (size_t)25u * K;
        case Q4_QT_HVX_W4_G64: return (K % 256u) ? 0u : (size_t)17u * K;
        case Q4_QT_HVX_W3_G64: return (K % 512u) ? 0u : (size_t)13u * K;
        case Q4_QT_HVX_W2_G64: return (K % 512u) ? 0u : (size_t)9u  * K;
        default:               return 0u;
    }
}

static inline size_t q4_hvx_matrix_bytes(uint32_t qtype, uint32_t N, uint32_t K) {
    if (N % Q4_HVX_TILE_ROWS) return 0u;
    return (size_t)(N / Q4_HVX_TILE_ROWS) * q4_hvx_tile_bytes(qtype, K);
}

/* Orthonormal in-place Sylvester FWHT (B=64 -> exact 0.125f scale, or B=128) */
static inline void q4_fwht_f32_inplace(float *vec, uint32_t K, uint32_t B, int apply_sign) {
    if (B == 0u) return;
    const float inv_sqrt_b = (B == 64u) ? 0.125f : (1.0f / sqrtf((float)B));
    for (uint32_t base = 0; base < K; base += B) {
        float *x = vec + base;
        if (apply_sign) {
            for (uint32_t i = 0; i < B; ++i) {
                uint64_t mask = (i < 64u) ? Q4_FWHT_SIGN_LO : Q4_FWHT_SIGN_HI;
                if ((mask >> (i & 63u)) & 1ULL) x[i] = -x[i];
            }
        }
        for (uint32_t step = 1u; step < B; step <<= 1) {
            uint32_t jump = step << 1;
            for (uint32_t i = 0; i < B; i += jump) {
                for (uint32_t j = 0; j < step; ++j) {
                    float a = x[i + j];
                    float b = x[i + j + step];
                    x[i + j]        = a + b;
                    x[i + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0; i < B; ++i) x[i] *= inv_sqrt_b;
    }
}

/* --- Reference Dequantizers (single 32-row tile -> float[32 * K] row-major) --- */

static inline void q4_dequant_tile_q8_g64(const uint8_t *tile, uint32_t K, int scale_shifted, float *out) {
    const int8_t   *q_plane = (const int8_t *)tile;
    const uint16_t *scales  = (const uint16_t *)(tile + (size_t)32u * K);
    const uint32_t ng = K / 64u;
    const float inv_sh = q4_hvx_inv_scale_shift(Q4_QT_HVX_Q8_G64, scale_shifted);
    for (uint32_t r = 0; r < 32u; ++r) {
        const int8_t   *qr = q_plane + (size_t)r * K;
        const uint16_t *sr = scales  + (size_t)r * ng;
        float          *orow = out   + (size_t)r * K;
        for (uint32_t g = 0; g < ng; ++g) {
            float s = q4_fp16_to_f32(sr[g]) * inv_sh;
            for (uint32_t i = 0; i < 64u; ++i) orow[g * 64u + i] = (float)qr[g * 64u + i] * s;
        }
    }
}

static inline void q4_dequant_tile_w4_g64(const uint8_t *tile, uint32_t K, int scale_shifted, float *out) {
    const uint8_t  *q_plane = tile;
    const uint16_t *scales  = (const uint16_t *)(tile + (size_t)16u * K);
    const uint32_t ng = K / 64u;
    const float inv_sh = q4_hvx_inv_scale_shift(Q4_QT_HVX_W4_G64, scale_shifted);
    for (uint32_t r = 0; r < 32u; ++r) {
        const uint8_t  *qr = q_plane + (size_t)r * (K / 2u);
        const uint16_t *sr = scales  + (size_t)r * ng;
        float          *orow = out   + (size_t)r * K;
        for (uint32_t c = 0; c < K; c += 256u) {
            const uint8_t *blk = qr + (c >> 1);
            float s0 = q4_fp16_to_f32(sr[(c >> 6) + 0u]) * inv_sh;
            float s1 = q4_fp16_to_f32(sr[(c >> 6) + 1u]) * inv_sh;
            float s2 = q4_fp16_to_f32(sr[(c >> 6) + 2u]) * inv_sh;
            float s3 = q4_fp16_to_f32(sr[(c >> 6) + 3u]) * inv_sh;
            for (uint32_t i = 0; i < 64u; ++i) {
                uint8_t b0 = blk[i], b1 = blk[i + 64u];
                orow[c + i]        = s0 * (float)(2 * (int)(b0 & 0x0Fu) - 15);
                orow[c + 64u + i]  = s1 * (float)(2 * (int)(b1 & 0x0Fu) - 15);
                orow[c + 128u + i] = s2 * (float)(2 * (int)(b0 >> 4)    - 15);
                orow[c + 192u + i] = s3 * (float)(2 * (int)(b1 >> 4)    - 15);
            }
        }
    }
}

static inline void q4_dequant_tile_w2_g64(const uint8_t *tile, uint32_t K, int scale_shifted, float *out) {
    const uint8_t  *q_plane = tile;
    const uint16_t *scales  = (const uint16_t *)(tile + (size_t)8u * K);
    const uint32_t ng = K / 64u;
    const float inv_sh = q4_hvx_inv_scale_shift(Q4_QT_HVX_W2_G64, scale_shifted);
    for (uint32_t r = 0; r < 32u; ++r) {
        const uint8_t  *qr = q_plane + (size_t)r * (K / 4u);
        const uint16_t *sr = scales  + (size_t)r * ng;
        float          *orow = out   + (size_t)r * K;
        for (uint32_t c = 0; c < K; c += 512u) {
            const uint8_t *blk = qr + (c >> 2);
            for (uint32_t seg = 0; seg < 4u; ++seg) {
                uint32_t shift = seg * 2u;
                float sa = q4_fp16_to_f32(sr[(c >> 6) + seg * 2u + 0u]) * inv_sh;
                float sb = q4_fp16_to_f32(sr[(c >> 6) + seg * 2u + 1u]) * inv_sh;
                for (uint32_t i = 0; i < 64u; ++i) {
                    int qa = (blk[i]       >> shift) & 0x03;
                    int qb = (blk[i + 64u] >> shift) & 0x03;
                    orow[c + seg * 128u + i]       = sa * (float)(2 * qa - 3);
                    orow[c + seg * 128u + 64u + i] = sb * (float)(2 * qb - 3);
                }
            }
        }
    }
}

static inline void q4_dequant_tile_w3_g64(const uint8_t *tile, uint32_t K, int scale_shifted, float *out) {
    const uint8_t  *lo2_plane = tile;
    const uint8_t  *hi1_plane = tile + (size_t)8u * K;
    const uint16_t *scales    = (const uint16_t *)(tile + (size_t)12u * K);
    const uint32_t ng = K / 64u;
    const float inv_sh = q4_hvx_inv_scale_shift(Q4_QT_HVX_W3_G64, scale_shifted);
    for (uint32_t r = 0; r < 32u; ++r) {
        const uint8_t  *lor = lo2_plane + (size_t)r * (K / 4u);
        const uint8_t  *hir = hi1_plane + (size_t)(r >> 1) * (K / 4u);
        const uint32_t  hi_base = (r & 1u) * 4u;
        const uint16_t *sr = scales + (size_t)r * ng;
        float          *orow = out  + (size_t)r * K;
        for (uint32_t c = 0; c < K; c += 512u) {
            const uint8_t *blo = lor + (c >> 2);
            const uint8_t *bhi = hir + (c >> 2);
            for (uint32_t seg = 0; seg < 4u; ++seg) {
                uint32_t lsh = seg * 2u, hsh = hi_base + seg;
                float sa = q4_fp16_to_f32(sr[(c >> 6) + seg * 2u + 0u]) * inv_sh;
                float sb = q4_fp16_to_f32(sr[(c >> 6) + seg * 2u + 1u]) * inv_sh;
                for (uint32_t i = 0; i < 64u; ++i) {
                    int qa = ((blo[i]       >> lsh) & 0x03) | (((bhi[i]       >> hsh) & 0x01) << 2);
                    int qb = ((blo[i + 64u] >> lsh) & 0x03) | (((bhi[i + 64u] >> hsh) & 0x01) << 2);
                    orow[c + seg * 128u + i]       = sa * (float)(2 * qa - 7);
                    orow[c + seg * 128u + 64u + i] = sb * (float)(2 * qb - 7);
                }
            }
        }
    }
}

static inline void q4_dequant_tile_w6_g64(const uint8_t *tile, uint32_t K, int scale_shifted, float *out) {
    const uint8_t  *lo4_plane = tile;
    const uint8_t  *hi2_plane = tile + (size_t)16u * K;
    const uint16_t *scales    = (const uint16_t *)(tile + (size_t)24u * K);
    const uint32_t ng = K / 64u;
    const float inv_sh = q4_hvx_inv_scale_shift(Q4_QT_HVX_W6_G64, scale_shifted);
    for (uint32_t r = 0; r < 32u; ++r) {
        const uint8_t  *l4 = lo4_plane + (size_t)r * (K / 2u);
        const uint8_t  *h2 = hi2_plane + (size_t)r * (K / 4u);
        const uint16_t *sr = scales    + (size_t)r * ng;
        float          *orow = out     + (size_t)r * K;
        for (uint32_t c = 0; c < K; c += 512u) {
            const uint8_t *bh = h2 + (c >> 2);
            for (uint32_t seg = 0; seg < 4u; ++seg) {
                const uint8_t *bl = l4 + ((c + (seg & 2u) * 128u) >> 1);
                uint32_t nsh = (seg & 1u) * 4u, hsh = seg * 2u;
                float sa = q4_fp16_to_f32(sr[(c >> 6) + seg * 2u + 0u]) * inv_sh;
                float sb = q4_fp16_to_f32(sr[(c >> 6) + seg * 2u + 1u]) * inv_sh;
                for (uint32_t i = 0; i < 64u; ++i) {
                    int qa = ((bl[i]       >> nsh) & 0x0F) | (((bh[i]       >> hsh) & 0x03) << 4);
                    int qb = ((bl[i + 64u] >> nsh) & 0x0F) | (((bh[i + 64u] >> hsh) & 0x03) << 4);
                    orow[c + seg * 128u + i]       = sa * (float)(2 * qa - 63);
                    orow[c + seg * 128u + 64u + i] = sb * (float)(2 * qb - 63);
                }
            }
        }
    }
}

/* Pack pre-quantized codes into 32-row tile (caller pre-multiplies scales by 2^b if shifted) */
static inline void q4_pack_tile_w4_g64(const uint8_t *q, const uint16_t *scales, uint32_t K, uint8_t *tile) {
    uint8_t *qp = tile;
    uint16_t *sp = (uint16_t *)(tile + (size_t)16u * K);
    const uint32_t ng = K / 64u;
    for (uint32_t r = 0; r < 32u; ++r) {
        const uint8_t *qr = q + (size_t)r * K;
        uint8_t *dst = qp + (size_t)r * (K / 2u);
        for (uint32_t c = 0; c < K; c += 256u) {
            uint8_t *blk = dst + (c >> 1);
            for (uint32_t i = 0; i < 128u; ++i)
                blk[i] = (uint8_t)((qr[c + i] & 0x0Fu) | ((qr[c + 128u + i] & 0x0Fu) << 4));
        }
        for (uint32_t g = 0; g < ng; ++g) sp[r * ng + g] = scales[r * ng + g];
    }
}

static inline void q4_pack_tile_w2_g64(const uint8_t *q, const uint16_t *scales, uint32_t K, uint8_t *tile) {
    uint8_t *qp = tile;
    uint16_t *sp = (uint16_t *)(tile + (size_t)8u * K);
    const uint32_t ng = K / 64u;
    for (uint32_t r = 0; r < 32u; ++r) {
        const uint8_t *qr = q + (size_t)r * K;
        uint8_t *dst = qp + (size_t)r * (K / 4u);
        for (uint32_t c = 0; c < K; c += 512u) {
            uint8_t *blk = dst + (c >> 2);
            for (uint32_t i = 0; i < 128u; ++i)
                blk[i] = (uint8_t)(((qr[c + i] & 3u) << 0) | ((qr[c + 128u + i] & 3u) << 2) |
                                   ((qr[c + 256u + i] & 3u) << 4) | ((qr[c + 384u + i] & 3u) << 6));
        }
        for (uint32_t g = 0; g < ng; ++g) sp[r * ng + g] = scales[r * ng + g];
    }
}

static inline void q4_pack_tile_w3_g64(const uint8_t *q, const uint16_t *scales, uint32_t K, uint8_t *tile) {
    uint8_t *lp = tile, *hp = tile + (size_t)8u * K;
    uint16_t *sp = (uint16_t *)(tile + (size_t)12u * K);
    const uint32_t ng = K / 64u;
    for (uint32_t r = 0; r < 32u; ++r) {
        const uint8_t *qr = q + (size_t)r * K;
        uint8_t *dlo = lp + (size_t)r * (K / 4u);
        for (uint32_t c = 0; c < K; c += 512u) {
            uint8_t *blk = dlo + (c >> 2);
            for (uint32_t i = 0; i < 128u; ++i)
                blk[i] = (uint8_t)(((qr[c + i] & 3u) << 0) | ((qr[c + 128u + i] & 3u) << 2) |
                                   ((qr[c + 256u + i] & 3u) << 4) | ((qr[c + 384u + i] & 3u) << 6));
        }
        for (uint32_t g = 0; g < ng; ++g) sp[r * ng + g] = scales[r * ng + g];
    }
    for (uint32_t p = 0; p < 16u; ++p) {
        const uint8_t *q0 = q + (size_t)(2u * p) * K, *q1 = q + (size_t)(2u * p + 1u) * K;
        uint8_t *dhi = hp + (size_t)p * (K / 4u);
        for (uint32_t c = 0; c < K; c += 512u) {
            uint8_t *blk = dhi + (c >> 2);
            for (uint32_t i = 0; i < 128u; ++i) {
                blk[i] = (uint8_t)(
                    (((q0[c +        i] >> 2) & 1u) << 0) | (((q0[c + 128u + i] >> 2) & 1u) << 1) |
                    (((q0[c + 256u + i] >> 2) & 1u) << 2) | (((q0[c + 384u + i] >> 2) & 1u) << 3) |
                    (((q1[c +        i] >> 2) & 1u) << 4) | (((q1[c + 128u + i] >> 2) & 1u) << 5) |
                    (((q1[c + 256u + i] >> 2) & 1u) << 6) | (((q1[c + 384u + i] >> 2) & 1u) << 7));
            }
        }
    }
}

static inline void q4_pack_tile_w6_g64(const uint8_t *q, const uint16_t *scales, uint32_t K, uint8_t *tile) {
    uint8_t *l4 = tile, *h2 = tile + (size_t)16u * K;
    uint16_t *sp = (uint16_t *)(tile + (size_t)24u * K);
    const uint32_t ng = K / 64u;
    for (uint32_t r = 0; r < 32u; ++r) {
        const uint8_t *qr = q + (size_t)r * K;
        uint8_t *d4 = l4 + (size_t)r * (K / 2u), *d2 = h2 + (size_t)r * (K / 4u);
        for (uint32_t c = 0; c < K; c += 256u) {
            uint8_t *blk = d4 + (c >> 1);
            for (uint32_t i = 0; i < 128u; ++i)
                blk[i] = (uint8_t)((qr[c + i] & 0x0Fu) | ((qr[c + 128u + i] & 0x0Fu) << 4));
        }
        for (uint32_t c = 0; c < K; c += 512u) {
            uint8_t *blk = d2 + (c >> 2);
            for (uint32_t i = 0; i < 128u; ++i)
                blk[i] = (uint8_t)((((qr[c + i] >> 4) & 3u) << 0) | (((qr[c + 128u + i] >> 4) & 3u) << 2) |
                                   (((qr[c + 256u + i] >> 4) & 3u) << 4) | (((qr[c + 384u + i] >> 4) & 3u) << 6));
        }
        for (uint32_t g = 0; g < ng; ++g) sp[r * ng + g] = scales[r * ng + g];
    }
}

static inline void q4_pack_tile_q8_g64(const int8_t *q, const uint16_t *scales, uint32_t K, uint8_t *tile) {
    int8_t *qp = (int8_t *)tile;
    uint16_t *sp = (uint16_t *)(tile + (size_t)32u * K);
    const size_t nq = (size_t)32u * K, ns = (size_t)32u * (K / 64u);
    for (size_t i = 0; i < nq; ++i) qp[i] = q[i];
    for (size_t i = 0; i < ns; ++i) sp[i] = scales[i];
}

/* Unsigned vrmpy identity: fold inv_scale_shift into s_x once per group (0 extra K-loop ops!) */
static inline float q4_group64_vrmpy_midriser(
    const uint8_t q[64], const int8_t qx[64], int32_t sum_qx,
    float s_w_stored, float s_x_times_inv_shift, int32_t bias)
{
    int32_t acc = 0;
    for (int i = 0; i < 64; ++i) acc += (int32_t)q[i] * (int32_t)qx[i];
    return (s_w_stored * s_x_times_inv_shift) * (float)(2 * acc - bias * sum_qx);
}

/* Generic Q4_LAYOUT_HVX_TILE32 single-tile dequantizer accepting arbitrary scale_exp_bias */
static inline int q4_dequant_tile_hvx(
    uint16_t qtype, const uint8_t *tile, uint32_t K, int8_t scale_exp_bias, float *out)
{
    if (q4_hvx_tile_bytes(qtype, K) == 0u) return -1;
    switch (qtype) {
        case Q4_QT_HVX_Q8_G64: q4_dequant_tile_q8_g64(tile, K, 0, out); break;
        case Q4_QT_HVX_W6_G64: q4_dequant_tile_w6_g64(tile, K, 0, out); break;
        case Q4_QT_HVX_W4_G64: q4_dequant_tile_w4_g64(tile, K, 0, out); break;
        case Q4_QT_HVX_W3_G64: q4_dequant_tile_w3_g64(tile, K, 0, out); break;
        case Q4_QT_HVX_W2_G64: q4_dequant_tile_w2_g64(tile, K, 0, out); break;
        default: return -1;
    }
    if (scale_exp_bias != 0) {
        /* Exact binary exponent shift (0 rounding error on normal FP32 outputs) */
        const float inv = q4_hvx_inv_scale_bias(scale_exp_bias);
        const size_t n = (size_t)32u * K;
        for (size_t i = 0; i < n; ++i) out[i] *= inv;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_HVX_QUANT_REF_H */
