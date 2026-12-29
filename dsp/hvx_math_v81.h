/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/hvx_math_v81.h — Engine v4.2.1 PR-F1 Exotic FP Math & Hardware Nonlinearities
 *
 * Clean-room Apache-2.0 implementation targeting Snapdragon SM8850 (Hexagon v81)
 * with full v79/v81/v85 + portable host C11 parity:
 *   1. FlashNorm (arXiv:2407.09577) single-pass fused RMSNorm + PreSign +
 *      FWHT-128 + blk128 symmetric INT8 quantization with deferred rsqrt and
 *      scale-invariant cancellation of inv_rms / sqrt(128).
 *   2. Two-Level Global-Mantissa + Per-Block E8M0 dynamic activation scaling
 *      (1 sfrecipa per row instead of 16/32; behind runtime toggle for Rule-1
 *      0.000% Sacred Quran A/B verification).
 *   3. Verified v79/v81 HVX ISA pack (ZERO -mhvx-ieee-fp, ZERO NG-ISA-13
 *      Q6_Vbf_equals_Wqf32): Q6_Vqf32_vmpy_VsfRsf, Q6_Vqf16_vmpy_VhfRhf,
 *      Q6_Vw_vilog2_Vsf, Q6_Vw_vilog2_Vhf, Q6_Vh_equals_Vhf_rnd,
 *      Q6_Vb_vasr_VhVhR_rnd_sat, and 4-insn vlut4+vmpa FP16 reciprocal.
 */
#ifndef Q4_HVX_MATH_V81_H
#define Q4_HVX_MATH_V81_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* FlashNorm flags */
#define Q4_FLASHNORM_FLAG_PLUS_ONE   (1u << 0) /* RMSNorm weight is (1.0f + w[i]) */
#define Q4_FLASHNORM_FLAG_E8M0_2LVL  (1u << 1) /* Two-level global-mantissa + E8M0 blk scales */

/* Packed ABI descriptor for zero-spill Hexagon ASM entry (32-bit cDSP pointers). */
typedef struct q4_flashnorm_blk128_args {
    const float   *x;         /* +0  : [n_blocks * 128] FP32 input (128 B aligned) */
    const float   *w;         /* +4  : [n_blocks * 128] RMSNorm gamma (128 B aligned, or NULL) */
    const uint8_t *in_signs;  /* +8  : [n_blocks * 16]  pre-sign bitmask (4 B aligned, or NULL) */
    int8_t        *q_out;     /* +12 : [n_blocks * 128] quantized INT8 output (128 B aligned) */
    float         *scale_out; /* +16 : [n_blocks]       per-block FP32 scales */
    int32_t       *sum_a_out; /* +20 : [n_blocks]       per-block exact INT32 sums */
    uint32_t       n_blocks;  /* +24 : K / 128 (>= 1) */
    float          inv_d;     /* +28 : 1.0f / (float)(n_blocks * 128) */
    float          eps;       /* +32 : RMSNorm epsilon */
    uint32_t       flags;     /* +36 : Q4_FLASHNORM_FLAG_* */
} q4_flashnorm_blk128_args_t;

#ifdef __hexagon__
_Static_assert(sizeof(void *) == 4u, "Hexagon cDSP ABI expects 32-bit pointers");
_Static_assert(offsetof(q4_flashnorm_blk128_args_t, x)         == 0u,  "args.x offset");
_Static_assert(offsetof(q4_flashnorm_blk128_args_t, w)         == 4u,  "args.w offset");
_Static_assert(offsetof(q4_flashnorm_blk128_args_t, in_signs)  == 8u,  "args.in_signs offset");
_Static_assert(offsetof(q4_flashnorm_blk128_args_t, q_out)     == 12u, "args.q_out offset");
_Static_assert(offsetof(q4_flashnorm_blk128_args_t, scale_out) == 16u, "args.scale_out offset");
_Static_assert(offsetof(q4_flashnorm_blk128_args_t, sum_a_out) == 20u, "args.sum_a_out offset");
_Static_assert(offsetof(q4_flashnorm_blk128_args_t, n_blocks)  == 24u, "args.n_blocks offset");
_Static_assert(offsetof(q4_flashnorm_blk128_args_t, inv_d)     == 28u, "args.inv_d offset");
_Static_assert(offsetof(q4_flashnorm_blk128_args_t, eps)       == 32u, "args.eps offset");
_Static_assert(offsetof(q4_flashnorm_blk128_args_t, flags)     == 36u, "args.flags offset");
#endif

/* =========================================================================
 * 1. FlashNorm Single-Pass Fused RMSNorm + PreSign + FWHT-128 + blk128-Quant
 * ========================================================================= */
void q4_fitq2_flashnorm_fwht128_quant_blk128(
    const float   *x,
    const float   *w,
    const uint8_t *in_signs,
    uint32_t       n_blocks,
    float          eps,
    uint32_t       flags,
    int8_t        *q_out,
    float         *scale_out,
    int32_t       *sum_a_out);

/* =========================================================================
 * 2. Two-Level Global-Mantissa + Per-Block E8M0 Activation Scaling
 *    Default mode = 0 (exact FP32 per-block); set to 1 for Rule-1 A/B testing.
 * ========================================================================= */
void q4_fitq2_set_e8m0_act_mode(int enable);
int  q4_fitq2_get_e8m0_act_mode(void);

void q4_fitq2_quant_blk128_e8m0_i8_sum(
    const float *x,
    uint32_t     n_blocks,
    int8_t      *q_out,
    float       *scale_out,
    int32_t     *sum_a_out);

/* =========================================================================
 * 3. Bare-Metal Hexagon v79/v81/v85 ASM Entry Points (dsp/asm/hvx_math_v81.S)
 * ========================================================================= */
#ifdef __hexagon__
void q4_hvx_flashnorm_fwht128_quant_blk128_v81(const q4_flashnorm_blk128_args_t *args);

void q4_hvx_fitq2_quant_blk128_e8m0_i8_sum_v81(
    const float *x,
    uint32_t     n_blocks,
    int8_t      *q_out,
    float       *scale_out,
    int32_t     *sum_a_out);

/* Scale FP32 vector by scalar via v79+ vmpy(v.sf, r.sf) (0 vsplat, 0 spills).
 * Preconditions: dst and src must be 128 B aligned; n_elems must be a multiple of 32. */
void q4_hvx_scale_f32_rsf_v81(float *dst, const float *src, float scale, uint32_t n_elems);

/* Quantize 128-element-multiple FP16 vector to signed INT8 via v79+ vmpy(v.hf, r.hf),
 * v81+ v.h = v.hf:rnd (with exact v79 fallback), and v79+ vasr(hi, lo, 0):rnd:sat + vdeal.
 * Preconditions: dst_s8 and src_f16 must be 128 B aligned; n_elems must be a multiple of 128. */
void q4_hvx_f16_to_s8_rnd_v81(int8_t *dst_s8, const uint16_t *src_f16,
                              uint16_t inv_scale_hf, uint32_t n_elems);

/* Hardware floor(log2(|x|)) via v81+ vilog2 (exact IEEE fallback on v79).
 * Note: vilog2(sf) emits 32x int32_t (0.0 -> INT32_MIN);
 *       vilog2(hf) emits 64x int16_t (0.0 -> INT16_MIN).
 * Preconditions: pointers must be 128 B aligned; n_elems must be a multiple of 32 (f32) or 64 (f16). */
void q4_hvx_vilog2_f32_v81(int32_t *dst_i32, const float *src_f32, uint32_t n_elems);
void q4_hvx_vilog2_f16_v81(int16_t *dst_i16, const uint16_t *src_f16, uint32_t n_elems);

/* 4-instruction vlut4 + vmpa/vmps piecewise cubic FP16 reciprocal for positive
 * normal FP16 inputs in [1.0, 16384.0] (peak error 1.13e-4, < 0.5 ULP FP16).
 * Preconditions: dst_f16 and src_f16 must be 128 B aligned; n_elems must be a multiple of 64. */
void q4_hvx_recip_pos_f16_v81(uint16_t *dst_f16, const uint16_t *src_f16, uint32_t n_elems);

/* =========================================================================
 * 4. Verified Inline v79/v81 HVX ISA Wrappers (ZERO -mhvx-ieee-fp, ZERO NG-ISA-13)
 * ========================================================================= */
#ifdef __HVX__
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <string.h>

static inline uint32_t q4_f32_to_u32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline HVX_Vector q4_hvx_vmpy_vsf_rsf_v79(HVX_Vector v_sf, float scalar_f32) {
    const int32_t r = (int32_t)q4_f32_to_u32_bits(scalar_f32);
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 79)
    return Q6_Vqf32_vmpy_VsfRsf(v_sf, r);
#else
    return Q6_Vqf32_vmpy_VsfVsf(v_sf, Q6_V_vsplat_R(r));
#endif
}

static inline HVX_Vector q4_hvx_vmpy_vhf_rhf_v79(HVX_Vector v_hf, uint16_t scalar_hf) {
    const int32_t r = (int32_t)((uint32_t)scalar_hf | ((uint32_t)scalar_hf << 16));
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 79)
    return Q6_Vqf16_vmpy_VhfRhf(v_hf, r);
#else
    return Q6_Vqf16_vmpy_VhfVhf(v_hf, Q6_Vh_vsplat_R((int32_t)scalar_hf));
#endif
}

/* Returns 32 x int32_t floor(log2(|x|)); returns INT32_MIN for 0.0f. */
static inline HVX_Vector q4_hvx_vilog2_vsf_v81(HVX_Vector v_sf) {
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 81)
    return Q6_Vw_vilog2_Vsf(v_sf);
#else
    const HVX_Vector abs_v   = Q6_V_vand_VV(v_sf, Q6_V_vsplat_R(0x7FFFFFFF));
    const HVX_Vector exp_u   = Q6_Vuw_vlsr_VuwR(abs_v, 23);
    const HVX_Vector res     = Q6_Vw_vsub_VwVw(exp_u, Q6_V_vsplat_R(127));
    const HVX_VectorPred z   = Q6_Q_vcmp_eq_VwVw(exp_u, Q6_V_vzero());
    return Q6_V_vmux_QVV(z, Q6_V_vsplat_R((int32_t)0x80000000u), res);
#endif
}

/* Returns 64 x int16_t floor(log2(|x|)); returns INT16_MIN for 0.0h.
 * Note: Q6_Vw_vilog2_Vhf packs 64 int16_t lanes (verified on hexagon-sim --mv81). */
static inline HVX_Vector q4_hvx_vilog2_vhf_v81(HVX_Vector v_hf) {
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 81)
    return Q6_Vw_vilog2_Vhf(v_hf);
#else
    const HVX_Vector abs_v   = Q6_V_vand_VV(v_hf, Q6_Vh_vsplat_R(0x7FFF));
    const HVX_Vector exp_u   = Q6_Vuh_vlsr_VuhR(abs_v, 10);
    const HVX_Vector res     = Q6_Vh_vsub_VhVh(exp_u, Q6_Vh_vsplat_R(15));
    const HVX_VectorPred z   = Q6_Q_vcmp_eq_VhVh(exp_u, Q6_V_vzero());
    return Q6_V_vmux_QVV(z, Q6_Vh_vsplat_R((int32_t)0x8000u), res);
#endif
}

/* Convert 64 x IEEE FP16 -> 64 x int16_t (round-to-nearest-even). */
static inline HVX_Vector q4_hvx_f16_to_i16_rnd_v81(HVX_Vector v_hf) {
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 81)
    return Q6_Vh_equals_Vhf_rnd(v_hf);
#else
    /* Exact v79 RNE via qf32 widening + 1.5*2^23 magic, then packe to int16. */
    const HVX_Vector one_hf  = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector magic   = Q6_V_vsplat_R(0x4B400000);
    const HVX_VectorPair wq  = Q6_Wqf32_vmpy_VhfVhf(v_hf, one_hf);
    HVX_Vector lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(wq), magic));
    HVX_Vector hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(wq), magic));
    lo = Q6_Vw_vsub_VwVw(lo, magic);
    hi = Q6_Vw_vsub_VwVw(hi, magic);
    return Q6_Vh_vshuff_Vh(Q6_Vh_vpack_VwVw_sat(hi, lo));
#endif
}

/* Arithmetic right-shift + round + saturate 2x64 int16_t -> 128 int8_t (v79+).
 * Note: HVX vasr interleaves lo_h (even bytes) and hi_h (odd bytes); wrap with
 * Q6_Vb_vdeal_Vb(...) when contiguous [lo_h[0..63], hi_h[0..63]] order is needed. */
static inline HVX_Vector q4_hvx_vasr_i16_to_i8_rnd_sat_v79(
    HVX_Vector hi_h, HVX_Vector lo_h, int32_t shift) {
    return Q6_Vb_vdeal_Vb(Q6_Vb_vasr_VhVhR_rnd_sat(hi_h, lo_h, shift));
}

/* 4-instruction piecewise cubic 1/(x+1) on unsigned u16 in [0..65535] -> Q14 signed.
 * Clean-room implementation matching MIT llama.cpp hvx-inverse.h (peak err 1.13e-4). */
static inline HVX_Vector q4_hvx_recip_pos_f16_vlut4_v79(HVX_Vector avals_hf) {
    const HVX_Vector mant_u16 = Q6_Vh_vasl_VhR(avals_hf, 6);
    const HVX_Vector exp_u16  = Q6_Vuh_vlsr_VuhR(avals_hf, 10);
    HVX_Vector p = Q6_Vh_vlut4_VuhPh(mant_u16, 0xFAE6F6D4EE73D6A3ULL);
    p = Q6_Vh_vmpa_VhVhVuhPuh_sat(p, mant_u16, 0x2E49406159097A14ULL);
    p = Q6_Vh_vmps_VhVhVuhPuh_sat(p, mant_u16, 0x5DF66B7177AB7FC2ULL);
    p = Q6_Vh_vmpa_VhVhVuhPuh_sat(p, mant_u16, 0x79E57D427F4E8001ULL);
    const HVX_Vector vcl0 = Q6_Vuh_vcl0_Vuh(p);
    const HVX_Vector mant = Q6_V_vand_VV(
        Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhVh(p, vcl0), 5),
        Q6_Vh_vsplat_R(0x03FF));
    HVX_Vector exp_r = Q6_Vh_vsub_VhVh(Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(31), exp_u16), vcl0);
    exp_r = Q6_Vh_vasl_VhR(exp_r, 10);
    return Q6_V_vor_VV(exp_r, mant);
}
#endif /* __HVX__ */
#endif /* __hexagon__ */

#ifdef __cplusplus
}
#endif

#endif /* Q4_HVX_MATH_V81_H */
