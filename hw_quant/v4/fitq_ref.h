/*
 * fitq_ref.h — Clean-room ISO C11 bit-exact scalar reference decoders for
 * Harmony Quant v4 FITQ zero-LUT direct-INT8 trellis codecs (t2, t2p5, t3, t4).
 *
 * Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
 * Apache-2.0 / CC-BY-4.0 (FORMAT.md §6.2, §6.3, §9.3 & Issue #1 signed-i8 identity).
 *
 * Zero GPL/AGPL/LGPL/OOML/CC-BY-NC code. Zero LUTs. Zero dynamic allocation.
 * Tile geometry: 16x16 weights (256 weights = 64 steps x V=4 consecutive cols).
 *   step t in [0..63] -> row r = t >> 2, col c0 = (t & 3) << 2.
 * Circular MSB-first bit-stream of B = 64 * kS bits (W = B / 32 u32 words).
 * Step t reads the 32-bit tail-biting window ending before bit (t + 1) * kS mod B.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef HARMONY_FITQ_REF_H
#define HARMONY_FITQ_REF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum fitq_code_id {
    FITQ_CODE_T2   = 0, /* SyAv, kS=8  (byte-aligned), W=16 u32 (64 B/tile),  2.0 bpw */
    FITQ_CODE_T2P5 = 1, /* SyAv, kS=10,                W=20 u32 (80 B/tile),  2.5 bpw */
    FITQ_CODE_T3   = 2, /* SyAv, kS=12,                W=24 u32 (96 B/tile),  3.0 bpw */
    FITQ_CODE_T4   = 3  /* Q3 split, kS=8c+8f=16,      W=32 u32 (128 B/tile), 4.0 bpw */
} fitq_code_id_t;

/* Normative FITQ 1.0 multipliers (FORMAT.md §6.2 & §6.3) */
static const uint32_t FITQ_SYA_K[4] = {
    0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu
};

static const uint32_t FITQ_Q3_K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};

static const uint32_t FITQ_Q3_K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

/* Exact centre scaled by 256 (c256) and default UNIT constants (FORMAT.md §6.2/§6.3) */
#define FITQ_SYAV_C256      32347   /* 126.35546875 * 256 */
#define FITQ_SYAV_S8_BIAS   421     /* 32768 - 32347 (after q ^ 0x80u) */
#define FITQ_T4_C256        7296    /* 28.5 * 256; q in [0..57], already signed int8! */

#define FITQ_UNIT_T2P5_F32  0.020539f
#define FITQ_UNIT_T3_F32    0.020900f
#define FITQ_UNIT_T4_F32    0.120199f

static inline uint32_t fitq_ks_coarse(int code_id) {
    switch (code_id) {
        case FITQ_CODE_T2:   return 8u;
        case FITQ_CODE_T2P5: return 10u;
        case FITQ_CODE_T3:   return 12u;
        case FITQ_CODE_T4:   return 8u;
        default:             return 0u;
    }
}

static inline uint32_t fitq_tile_words(int code_id) {
    switch (code_id) {
        case FITQ_CODE_T2:   return 16u; /*  64 B */
        case FITQ_CODE_T2P5: return 20u; /*  80 B */
        case FITQ_CODE_T3:   return 24u; /*  96 B */
        case FITQ_CODE_T4:   return 32u; /* 128 B (16 coarse + 16 fine) */
        default:             return 0u;
    }
}

static inline int32_t fitq_c256(int code_id) {
    return (code_id == FITQ_CODE_T4) ? FITQ_T4_C256 : FITQ_SYAV_C256;
}

/* Extract circular 32-bit MSB-first window ending before bit (t + 1) * kS mod (64 * kS). */
static inline uint32_t fitq_read_win32_msb(const uint32_t *words, uint32_t n_words,
                                           uint32_t step_t, uint32_t kS) {
    const uint32_t total_bits = n_words * 32u;
    const uint32_t end_bit = ((step_t + 1u) * kS) % total_bits;
    const uint32_t start_bit = (end_bit + total_bits - 32u) % total_bits;
    const uint32_t wi = start_bit >> 5;
    const uint32_t bo = start_bit & 31u;
    if (bo == 0u) {
        return words[wi];
    }
    const uint32_t w0 = words[wi];
    const uint32_t w1 = words[(wi + 1u) % n_words];
    return (w0 << bo) | (w1 >> (32u - bo));
}

/* Exact 3-op SyAv decode: 32-bit circular window -> 4 packed uint8 weights in [0..255]. */
static inline uint32_t fitq_syav_step_u32(uint32_t x, uint32_t step_t) {
    const uint32_t r1 = x * FITQ_SYA_K[step_t & 3u];
    const uint32_t y  = r1 & 0x87878787u;
    return y * 0x11u + r1; /* Bit-exact mod 2^32 to: r1 + y + (y << 4) */
}

/* Shift-add equivalent verified bit-exact for Hexagon v81 HVX (no 2nd 32-bit vmpyi). */
static inline uint32_t fitq_syav_step_hvx_u32(uint32_t x, uint32_t step_t) {
    const uint32_t r1 = x * FITQ_SYA_K[step_t & 3u];
    const uint32_t y  = r1 & 0x87878787u;
    return r1 + y + (y << 4);
}

/* Exact Q3 split-trellis decode (t4: sc=1, delta=4, q in [0..57]).
 * fine_byte packs four 2-bit fine codes: f[v] = (fine_byte >> (2*v)) & 3u. */
static inline uint32_t fitq_t4_step_u32(uint32_t x, uint32_t step_t, uint8_t fine_byte) {
    const uint32_t phase = step_t & 3u;
    const uint32_t A = x * FITQ_Q3_K0[phase];
    const uint32_t B = x * FITQ_Q3_K1[phase];
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t f_word =
        ((uint32_t)((fine_byte >> 0) & 3u) <<  0) |
        ((uint32_t)((fine_byte >> 2) & 3u) <<  8) |
        ((uint32_t)((fine_byte >> 4) & 3u) << 16) |
        ((uint32_t)((fine_byte >> 6) & 3u) << 24);
    return c + (f_word << 2);
}

/* Decode one 16x16 FITQ tile into row-major uint8 out_u8[256].
 * If out_s8 != NULL, also emit signed int8 form for i8xi8 dot products:
 *   - SyAv (t2/t2p5/t3): q_s = (int8_t)(q_u ^ 0x80u)  [use bias +(32768 - c256) * sum_a]
 *   - Q3 (t4):           q_s = (int8_t)q_u            [q_u <= 57, 0 extra ops, -c256 * sum_a]
 */
static inline int fitq_decode_tile_16x16(
    const uint32_t *tile_words,
    int code_id,
    uint8_t *out_u8,
    int8_t *out_s8
) {
    const uint32_t kS = fitq_ks_coarse(code_id);
    if (kS == 0u || !tile_words || !out_u8) {
        return -1;
    }
    const uint32_t n_coarse = (64u * kS) / 32u;
    const uint32_t *fine_words = (code_id == FITQ_CODE_T4) ? (tile_words + 16u) : NULL;

    for (uint32_t t = 0u; t < 64u; ++t) {
        const uint32_t x = fitq_read_win32_msb(tile_words, n_coarse, t, kS);
        uint32_t packed;
        if (code_id == FITQ_CODE_T4) {
            const uint8_t fb = (uint8_t)((fine_words[t >> 2] >> (8u * (t & 3u))) & 0xFFu);
            packed = fitq_t4_step_u32(x, t, fb);
        } else {
            packed = fitq_syav_step_u32(x, t);
        }
        const uint32_t base = t * 4u;
        for (uint32_t v = 0u; v < 4u; ++v) {
            const uint8_t q = (uint8_t)((packed >> (8u * v)) & 0xFFu);
            out_u8[base + v] = q;
            if (out_s8) {
                out_s8[base + v] = (code_id == FITQ_CODE_T4)
                    ? (int8_t)q
                    : (int8_t)(q ^ 0x80u);
            }
        }
    }
    return 0;
}

/* Decode one tile packed in Harmony HVX-lockstep TILE32 format (32 consecutive tiles
 * transposed as u32[W][32] so lane i in 0..31 reads tile i word w with scalar SYA_K[t&3]). */
static inline int fitq_decode_tile32_lane(
    const uint32_t *tile32_words,
    uint32_t lane,
    int code_id,
    uint8_t *out_u8,
    int8_t *out_s8
) {
    const uint32_t nw = fitq_tile_words(code_id);
    if (nw == 0u || lane >= 32u || !tile32_words) {
        return -1;
    }
    uint32_t tmp[32];
    for (uint32_t w = 0u; w < nw; ++w) {
        tmp[w] = tile32_words[w * 32u + lane];
    }
    return fitq_decode_tile_16x16(tmp, code_id, out_u8, out_s8);
}

/* Bit-exact FORMAT.md §9.3 integer accumulator dot check:
 * Compares direct u8 x s8 with -c256*sum_a against signed s8 x s8 (XOR 0x80 for SyAv).
 * Returns exact (256 * acc_u8 - c256 * sum_a) as int64_t. */
static inline int64_t fitq_dot_row_exact_i64(
    const uint8_t *q_u8,
    const int8_t *a_s8,
    size_t K,
    int code_id,
    int64_t *out_s8_check
) {
    int64_t acc_u = 0;
    int64_t acc_s = 0;
    int64_t sum_a = 0;
    for (size_t j = 0; j < K; ++j) {
        const int64_t a = (int64_t)a_s8[j];
        const uint8_t qu = q_u8[j];
        sum_a += a;
        acc_u += (int64_t)qu * a;
        const int8_t qs = (code_id == FITQ_CODE_T4) ? (int8_t)qu : (int8_t)(qu ^ 0x80u);
        acc_s += (int64_t)qs * a;
    }
    const int64_t res_u = 256LL * acc_u - (int64_t)fitq_c256(code_id) * sum_a;
    if (out_s8_check) {
        *out_s8_check = (code_id == FITQ_CODE_T4)
            ? (256LL * acc_s - (int64_t)FITQ_T4_C256 * sum_a)
            : (256LL * acc_s + (int64_t)FITQ_SYAV_S8_BIAS * sum_a);
    }
    return res_u;
}

#ifdef __cplusplus
}
#endif

#endif /* HARMONY_FITQ_REF_H */
