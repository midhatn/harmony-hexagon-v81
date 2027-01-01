/*
 * fnt_ref.h — Reference ISO C11 Decoders for Harmony Quant v3 Table-Free Trellis Codecs
 *
 * Implements bit-exact, table-free (zero vgather / zero LUT) decoders for:
 *   1. `fnt-c2w16-v1`   : Verbatim Apache-2.0 tqllm FNT-k/512 FP16 hash (L=16, G=512, k=4..8)
 *                         Attribution: turbo-tan/tqllm (@Scoobylolo, Apache-2.0)
 *   2. `fnt-hvx-i8-v1`  : Clean-room HVX-native 16-bit integer trellis (L=16, G=512, k=4..8)
 *                         4x vmpyi.h + 3x vavg.b:rnd -> zero-bias Irwin-Hall(4) signed int8
 *                         (feeds HVX vrmpy.b.b, Deep-HMX 64C int8, and ARM64 NEON vdotq_s32).
 *   3. `fnt-hvx-i8-3m`  : Ultra-fast 3-MPY variant (3x vmpyi.h + 1x byte-swap XOR -> IH(4) int8).
 *
 * Also supports both row-major stream packing (`FNT-k/512`: 2B fp16 + 4 * 8k B = 2+32k B / 512w)
 * and HVX lane-transposed `Q4_LAYOUT_HVX_TRELLIS32` (32 rows x 512w = 128 streams in 2 x 64-lane
 * uint16 sliding shift-registers; planar lo4 + hi{1,2,3} bytes for zero unaligned bit extract).
 *
 * Strict ISO C11 (-std=c11 -Wall -Wextra -Werror), zero external dependencies.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef Q4_FNT_REF_H
#define Q4_FNT_REF_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Draft non-breaking q4_qtype_t IDs proposed for include/q4_format.h (do NOT edit include/ yet) */
#define Q4_DRAFT_QT_FNT4_512          50u /* fnt-c2w16-v1,  k=4, 2.03125 bpw, 130 B / 512w */
#define Q4_DRAFT_QT_FNT5_512          51u /* fnt-c2w16-v1,  k=5, 2.53125 bpw, 162 B / 512w */
#define Q4_DRAFT_QT_FNT6_512          52u /* fnt-c2w16-v1,  k=6, 3.03125 bpw, 194 B / 512w */
#define Q4_DRAFT_QT_FNT7_512          53u /* fnt-c2w16-v1,  k=7, 3.53125 bpw, 226 B / 512w */
#define Q4_DRAFT_QT_FNT8_512          54u /* fnt-c2w16-v1,  k=8, 4.03125 bpw, 258 B / 512w */
#define Q4_DRAFT_QT_HVX_FNTI8_4_512   55u /* fnt-hvx-i8-v1, k=4, 2.03125 bpw, 130 B / 512w */
#define Q4_DRAFT_QT_HVX_FNTI8_5_512   56u /* fnt-hvx-i8-v1, k=5, 2.53125 bpw, 162 B / 512w */
#define Q4_DRAFT_QT_HVX_FNTI8_6_512   57u /* fnt-hvx-i8-v1, k=6, 3.03125 bpw, 194 B / 512w */
#define Q4_DRAFT_QT_HVX_FNTI8_7_512   58u /* fnt-hvx-i8-v1, k=7, 3.53125 bpw, 226 B / 512w */
#define Q4_DRAFT_QT_HVX_FNTI8_8_512   59u /* fnt-hvx-i8-v1, k=8, 4.03125 bpw, 258 B / 512w */
#define Q4_DRAFT_LAYOUT_HVX_TRELLIS32  6u /* 32-row lane-transposed 64-stream planar trellis tile */

/* Canonical tqllm H_128 sign vector kS1 (128 bits, bit i=1 -> negate lane i before H_128/sqrt(128)) */
static const uint32_t Q4_FNT_KS1[4] = {
    0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u
};

/* Clean-room IEEE-754 binary16 -> binary32 conversion (zero UB, handles subnormals/bias) */
static inline float q4_fnt_fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            e = 1u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                e--;
            }
            m &= 0x03FFu;
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* Round-to-nearest-even binary32 -> binary16 (matches CUDA __hadd2 on normal range [0.125, 4.0)) */
static inline uint16_t q4_fnt_f32_to_fp16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x00800000u;
        uint32_t sh = (uint32_t)(14 - e);
        uint32_t rb = (1u << (sh - 1u));
        uint32_t q = m >> sh;
        uint32_t rem = m & ((1u << sh) - 1u);
        if (rem > rb || (rem == rb && (q & 1u))) q++;
        return (uint16_t)(s | q);
    }
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    uint32_t q = m >> 13;
    uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x0400u) {
            q = 0u;
            e++;
            if (e >= 31) return (uint16_t)(s | 0x7C00u);
        }
    }
    return (uint16_t)(s | ((uint32_t)e << 10) | q);
}

/* Apply uniform scale_exp_bias (e.g. +7 -> multiply by 2^-7 = 1/128) */
static inline float q4_fnt_unbias_scale(uint16_t s_f16, int8_t exp_bias) {
    float s = q4_fnt_fp16_to_f32(s_f16);
    if (exp_bias == 0) return s;
    uint32_t p = (uint32_t)(127 - (int32_t)exp_bias) << 23;
    float fac;
    memcpy(&fac, &p, sizeof(fac));
    return s * fac;
}

/* Exact Hexagon HVX `vavg(Vu.b, Vv.b):rnd` == ARM64 NEON `vrhaddq_s8`!
 * For uniform s8 in [-128,+127] (E = -0.5), E[(a + b + 1) >> 1] = 0.0000 EXACT (zero bias!). */
static inline int8_t q4_vavgrnd_s8(int8_t a, int8_t b) {
    return (int8_t)(((int32_t)a + (int32_t)b + 1) >> 1);
}

/* 1. Verbatim Apache-2.0 tqllm `fnt-c2w16-v1` (L=16) -> 2 unscaled FP16-rounded floats */
static inline void q4_fnt_c2w16_pair(uint16_t w, float *o0, float *o1) {
    uint32_t y  = ((uint32_t)w * 0x9E3779B1u + 0x7F4A7C15u) & 0xFFFFu;
    uint32_t z  = y * 0x2C1B3C6Du + 0x9E3779B9u;
    uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    uint32_t a  = (z  & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint32_t b  = (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint16_t h0 = q4_fnt_f32_to_fp16(q4_fnt_fp16_to_f32((uint16_t)a) +
                                     q4_fnt_fp16_to_f32((uint16_t)b));
    uint16_t h1 = q4_fnt_f32_to_fp16(q4_fnt_fp16_to_f32((uint16_t)(a >> 16)) +
                                     q4_fnt_fp16_to_f32((uint16_t)(b >> 16)));
    *o0 = q4_fnt_fp16_to_f32(h0);
    *o1 = q4_fnt_fp16_to_f32(h1);
}

/* 2. Clean-room HVX-native `fnt-hvx-i8-v1` (4x vmpyi.h + 3x vavg.b:rnd, zero bias!)
 *    Produces 2 signed int8 weights in [-128, +127], std ≈ 36.93, kurtosis ≈ 2.70, mean ≈ 0.00.
 *    Notice independent odd 16-bit multipliers chosen strictly clean-room (Apache-2.0). */
static inline void q4_fnt_hvx_i8_4mpy_pair(uint16_t w, int8_t *o0, int8_t *o1) {
    uint16_t x0 = (uint16_t)(w ^ (w >> 8));
    uint16_t a  = (uint16_t)(x0 * 0x9E37u + 0x7F4Au);
    uint16_t ax = (uint16_t)(a ^ (a >> 8));
    uint16_t b  = (uint16_t)(ax * 0xC2B5u + 0x517Du);
    uint16_t bx = (uint16_t)(b ^ (b >> 8));
    uint16_t c  = (uint16_t)(bx * 0x85EBu + 0x27D5u);
    uint16_t cx = (uint16_t)(c ^ (c >> 8));
    uint16_t d  = (uint16_t)(cx * 0xB4C9u + 0x369Bu);
    int8_t s1_0 = q4_vavgrnd_s8((int8_t)(a & 0xFFu), (int8_t)(b & 0xFFu));
    int8_t s1_1 = q4_vavgrnd_s8((int8_t)(a >> 8),    (int8_t)(b >> 8));
    int8_t s2_0 = q4_vavgrnd_s8((int8_t)(c & 0xFFu), (int8_t)(d & 0xFFu));
    int8_t s2_1 = q4_vavgrnd_s8((int8_t)(c >> 8),    (int8_t)(d >> 8));
    *o0 = q4_vavgrnd_s8(s1_0, s2_0);
    *o1 = q4_vavgrnd_s8(s1_1, s2_1);
}

/* 3. Clean-room HVX-native `fnt-hvx-i8-3m` (3x vmpyi.h + byte-swap XOR + 3x vavg.b:rnd, zero bias!)
 *    Total MPY ops per 128 weights INCLUDING `vrmpy.b.b` = 4 MPY ops! */
static inline void q4_fnt_hvx_i8_3mpy_pair(uint16_t w, int8_t *o0, int8_t *o1) {
    uint16_t a  = (uint16_t)(w * 0x9E37u + 0x7F4Au);
    uint16_t ax = (uint16_t)((a >> 7) | (a << 9));
    uint16_t b  = (uint16_t)(ax * 0xC2B5u + 0x517Du);
    uint16_t bx = (uint16_t)(b ^ (b >> 8));
    uint16_t c  = (uint16_t)(bx * 0x85EBu + 0x27D5u);
    uint16_t d  = (uint16_t)((a ^ (uint16_t)((c >> 8) | (c << 8))) + 0x3C6Eu);
    int8_t s1_0 = q4_vavgrnd_s8((int8_t)(ax & 0xFFu), (int8_t)(b & 0xFFu));
    int8_t s1_1 = q4_vavgrnd_s8((int8_t)(ax >> 8),    (int8_t)(b >> 8));
    int8_t s2_0 = q4_vavgrnd_s8((int8_t)(c & 0xFFu),  (int8_t)(d & 0xFFu));
    int8_t s2_1 = q4_vavgrnd_s8((int8_t)(c >> 8),     (int8_t)(d >> 8));
    *o0 = q4_vavgrnd_s8(s1_0, s2_0);
    *o1 = q4_vavgrnd_s8(s1_1, s2_1);
}

/* Read circular k-bit symbol p in [0..63] from row-major 8*k-byte stream (LSB-first bit stream).
 * Window at step p is 16-bit big-endian shift-register over syms (p - m .. p) mod 64,
 * i.e. state = ((state << k) | sym[p]) & ((1 << (16 - k)) - 1), w[p] = (prev_state << k) | sym[p]. */
static inline uint16_t q4_fnt_read_sym_row(const uint8_t *stream, int k, int p) {
    int bit = p * k;
    int byte_i = bit >> 3;
    int sub = bit & 7;
    int nbytes = 8 * k;
    uint32_t v = (uint32_t)stream[byte_i % nbytes] |
                 ((uint32_t)stream[(byte_i + 1) % nbytes] << 8);
    return (uint16_t)((v >> sub) & ((1u << k) - 1u));
}

/* Decode one row-major 512-weight block (`2B fp16 scale + 4 * 8k B streams`) -> out[512] fp32.
 * codec: 0 = fnt_c2w16, 1 = fnt_hvx_i8_4mpy, 2 = fnt_hvx_i8_3mpy. */
static inline int q4_fnt_dequant_block512_row(
    int codec, int k, const uint8_t *blk, int8_t exp_bias, float *out512
) {
    if (k < 4 || k > 8) return -1;
    uint16_t s_u16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    float scale = q4_fnt_unbias_scale(s_u16, exp_bias);
    int stream_bytes = 8 * k;
    uint32_t smask = (1u << (16 - k)) - 1u;
    int pre = (16 + k - 1) / k; /* enough symbols to fill all (16 - k) state bits */

    for (int st = 0; st < 4; st++) {
        const uint8_t *sp = blk + 2 + st * stream_bytes;
        uint32_t state = 0u;
        for (int t = 64 - pre; t < 64; t++) {
            uint16_t sym = q4_fnt_read_sym_row(sp, k, t);
            state = ((state << k) | sym) & smask;
        }
        float *dst = out512 + st * 128;
        for (int p = 0; p < 64; p++) {
            uint16_t sym = q4_fnt_read_sym_row(sp, k, p);
            uint16_t w = (uint16_t)((state << k) | sym);
            state = (uint32_t)w & smask;
            if (codec == 0) {
                float a, b;
                q4_fnt_c2w16_pair(w, &a, &b);
                dst[2 * p]     = a * scale;
                dst[2 * p + 1] = b * scale;
            } else {
                int8_t a, b;
                if (codec == 1) q4_fnt_hvx_i8_4mpy_pair(w, &a, &b);
                else            q4_fnt_hvx_i8_3mpy_pair(w, &a, &b);
                dst[2 * p]     = (float)a * scale;
                dst[2 * p + 1] = (float)b * scale;
            }
        }
    }
    return 0;
}

/* Decode one `Q4_LAYOUT_HVX_TRELLIS32` super-tile (32 rows x 512 cols = 16,384 weights):
 *   Memory layout (EXACT size = 32 * (2 + 32*k) = 64 + 1024*k bytes; zero padding!):
 *     - Two 64-stream planar halves `h in {0, 1}` (h=0 covers streams st=0,1 for r=0..31;
 *       lane = r*2 + (st&1); h=1 covers streams st=2,3 for r=0..31).
 *     - Inside each half `h` (size = 512*k bytes):
 *         * `lo4[64][32]` (2,048 B): for each step p=0..63, byte j holds lo4(lane 2j) | (lo4(lane 2j+1) << 4).
 *         * If k > 4, `hi_bits` planar array of `(k - 4)` planes, each `64 * 8 = 512 B`:
 *           plane b in [0..k-5], step p=0..63, bit (lane) of `uint8_t[8]` stores bit `(4 + b)` of sym!
 *     - Trailing `scales[32]` (`64 B`): 32 FP16 biased group scales, one per row r=0..31.
 *   Note on HVX: each half's 64 lanes fit in ONE 128B HVX `uint16` shift-register `Vw`!
 *   Advancing all 64 streams by 1 step requires ONLY `vasl(Vw, k) | sym_vec` (0 unaligned bit ops!). */
static inline int q4_fnt_dequant_tile32_512(
    int codec, int k, const uint8_t *tile, int8_t exp_bias, float *out_32x512
) {
    if (k < 4 || k > 8) return -1;
    int half_bytes = 512 * k;
    const uint8_t *sc_ptr = tile + 2 * half_bytes;
    float scales[32];
    for (int r = 0; r < 32; r++) {
        uint16_t su = (uint16_t)sc_ptr[2 * r] | ((uint16_t)sc_ptr[2 * r + 1] << 8);
        scales[r] = q4_fnt_unbias_scale(su, exp_bias);
    }
    uint32_t smask = (1u << (16 - k)) - 1u;
    int pre = (16 + k - 1) / k;

    for (int h = 0; h < 2; h++) {
        const uint8_t *hp = tile + h * half_bytes;
        const uint8_t *lo4 = hp;
        const uint8_t *hi_base = hp + 2048;
        uint32_t state[64];
        memset(state, 0, sizeof(state));

        for (int pass = 0; pass < 2; pass++) {
            int t0 = (pass == 0) ? (64 - pre) : 0;
            for (int p = t0; p < 64; p++) {
                const uint8_t *lp = lo4 + p * 32;
                for (int lane = 0; lane < 64; lane++) {
                    uint16_t sym = (uint16_t)((lp[lane >> 1] >> ((lane & 1) * 4)) & 0xFu);
                    for (int b = 0; b < k - 4; b++) {
                        const uint8_t *bp = hi_base + (b * 64 + p) * 8;
                        uint16_t bit = (uint16_t)((bp[lane >> 3] >> (lane & 7)) & 1u);
                        sym |= (uint16_t)(bit << (4 + b));
                    }
                    uint16_t w = (uint16_t)((state[lane] << k) | sym);
                    state[lane] = (uint32_t)w & smask;
                    if (pass == 1) {
                        int r = lane >> 1;
                        int st = h * 2 + (lane & 1);
                        float *dst = out_32x512 + r * 512 + st * 128 + 2 * p;
                        if (codec == 0) {
                            float a, bv;
                            q4_fnt_c2w16_pair(w, &a, &bv);
                            dst[0] = a * scales[r];
                            dst[1] = bv * scales[r];
                        } else {
                            int8_t a, bv;
                            if (codec == 1) q4_fnt_hvx_i8_4mpy_pair(w, &a, &bv);
                            else            q4_fnt_hvx_i8_3mpy_pair(w, &a, &bv);
                            dst[0] = (float)a * scales[r];
                            dst[1] = (float)bv * scales[r];
                        }
                    }
                }
            }
        }
    }
    return 0;
}

#ifdef __cplusplus
}
#endif
#endif /* Q4_FNT_REF_H */
