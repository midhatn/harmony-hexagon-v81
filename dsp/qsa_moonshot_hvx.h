/* SPDX-License-Identifier: Apache-2.0 */
/* qsa_moonshot_hvx.h - Zero-Loss Bare-Metal Hexagon HVX Kernels for QSA Moonshot:
 *   - K3 (MobiInfer#522): Direct Interleaved S->P + Paired vlut16 exp2_f16_le0_x2
 *                         for Wave-11B HMX QSA FlashAttention (K_acc=256 & G=64).
 *   - K1 (llama.cpp#34650/#34660): 2-Cell Paired Native vrmpy Q8_0 QK +
 *                         32-Lane HVX Online Softmax + 2-Cell Fused 4-Q-Head
 *                         Dealt HVX_VectorPair PV (zero v_tmp bounce,
 *                         exact factored v_center for K8V4_G64, exact INT8_SYM Q8_0).
 *   - K2 (MobiInfer#540): 5->1 Register-Resident RMS_NORM + MUL + ROPE +
 *                         POST_SCALE + HADAMARD + KV_STORE Fusion (HVX rsqrt +
 *                         4-group vectorized NR reciprocal, exact BUG-6 NaN/Inf
 *                         detection & #33166 rounding, 0 libm calls, 0 spills!).
 *
 * Hexagon v79 / v81 / v85 Silicon Invariants Strictly Enforced:
 *   - ZERO banned -mhvx-ieee-fp opcodes (NG-ISA-01)
 *   - ZERO live .qf32/.qf16 across branches or loop backedges (--strict-qf32-phi / NG-ISA-02)
 *   - ZERO vror -> vadd(qf32, qf32) zero-sentinel poison (NG-ISA-11)
 *   - ZERO XQF32 untyped ops reading live .qf32/.qf16
 *   - ZERO HVX inner-loop stack spills (allocframe << 3968 B)
 *   - ZERO raw 0x5082 qf16 constant traps
 */
#ifndef QSA_MOONSHOT_HVX_H
#define QSA_MOONSHOT_HVX_H

#include "q4_dsp_internal.h"
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <float.h>

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
typedef HVX_Vector __attribute__((aligned(1))) qsa_m_hvx_u_t;
#endif

#ifdef __hexagon__
/* Exact 16-entry piecewise-linear vlut16 table for nonpositive FP16 2^x (MobiInfer#522).
 * Exhaustively verified on v79 & v81: 0/32768 non-finite, max_rel_[-14,0]=0.087671%. */
static const int16_t qsa_m_exp2_f16_le0_lut16[64] __attribute__((aligned(128))) = {
    (int16_t)0x2680, 0, (int16_t)0x2113, 0, (int16_t)0x1ba4, 0, (int16_t)0x19b2, 0,
    (int16_t)0x123f, 0, (int16_t)0x0e49, 0, (int16_t)0x0bd0, 0, (int16_t)0x0456, 0,
    (int16_t)0xff58, 0, (int16_t)0xfb58, 0, (int16_t)0xf5d5, 0, (int16_t)0xef4f, 0,
    (int16_t)0xe946, 0, (int16_t)0xe1ba, 0, (int16_t)0xd92b, 0, (int16_t)0xd118, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

static const uint32_t qsa_m_bitpos32[32] __attribute__((aligned(128))) = {
    0x00000001u, 0x00000002u, 0x00000004u, 0x00000008u,
    0x00000010u, 0x00000020u, 0x00000040u, 0x00000080u,
    0x00000100u, 0x00000200u, 0x00000400u, 0x00000800u,
    0x00001000u, 0x00002000u, 0x00004000u, 0x00008000u,
    0x00010000u, 0x00020000u, 0x00040000u, 0x00080000u,
    0x00100000u, 0x00200000u, 0x00400000u, 0x00800000u,
    0x01000000u, 0x02000000u, 0x04000000u, 0x08000000u,
    0x10000000u, 0x20000000u, 0x40000000u, 0x80000000u
};

static const float qsa_m_zero_256[256] __attribute__((aligned(128))) = { 0.0f };

static inline HVX_Vector qsa_m_vadd_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline HVX_Vector qsa_m_vsub_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline HVX_Vector qsa_m_vmpy_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

static inline HVX_Vector qsa_m_vfma_sf(HVX_Vector acc, HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(a, b), acc));
}

static inline uint32_t qsa_m_f32_fin_bit(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    return ((u & 0x7F800000u) != 0x7F800000u) ? 1u : 0u;
}

static inline HVX_Vector qsa_m_vsplat_f32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    return Q6_V_vsplat_R((int32_t)u);
}

static inline float qsa_m_vextract_f32(HVX_Vector v, int byte_off) {
    uint32_t u = (uint32_t)Q6_R_vextract_VR(v, byte_off);
    float f = 0.0f;
    memcpy(&f, &u, 4u);
    return f;
}

/* NG-ISA-11 safe horizontal sum (v.sf = v.qf32 BEFORE every vror + vadd!). */
static inline HVX_Vector qsa_m_hsum_sf(HVX_Vector v) {
    v = qsa_m_vadd_sf(v, Q6_V_vror_VR(v, 64));
    v = qsa_m_vadd_sf(v, Q6_V_vror_VR(v, 32));
    v = qsa_m_vadd_sf(v, Q6_V_vror_VR(v, 16));
    v = qsa_m_vadd_sf(v, Q6_V_vror_VR(v,  8));
    v = qsa_m_vadd_sf(v, Q6_V_vror_VR(v,  4));
    return v;
}

/* 4-way interleaved NG-ISA-11 safe horizontal sum (hides 2-cycle vadd/vror latency!). */
static inline void qsa_m_hsum_4x_sf(HVX_Vector *v0, HVX_Vector *v1,
                                    HVX_Vector *v2, HVX_Vector *v3) {
    static const int rots[5] = { 64, 32, 16, 8, 4 };
    HVX_Vector a0 = *v0, a1 = *v1, a2 = *v2, a3 = *v3;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int r = rots[i];
        HVX_Vector r0 = Q6_V_vror_VR(a0, r);
        HVX_Vector r1 = Q6_V_vror_VR(a1, r);
        HVX_Vector r2 = Q6_V_vror_VR(a2, r);
        HVX_Vector r3 = Q6_V_vror_VR(a3, r);
        HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(a0, r0);
        HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(a1, r1);
        HVX_Vector q2 = Q6_Vqf32_vadd_VsfVsf(a2, r2);
        HVX_Vector q3 = Q6_Vqf32_vadd_VsfVsf(a3, r3);
        a0 = Q6_Vsf_equals_Vqf32(q0);
        a1 = Q6_Vsf_equals_Vqf32(q1);
        a2 = Q6_Vsf_equals_Vqf32(q2);
        a3 = Q6_Vsf_equals_Vqf32(q3);
    }
    *v0 = a0; *v1 = a1; *v2 = a2; *v3 = a3;
}

/* 4-way interleaved horizontal max across 4 vectors (hides vror/vcmp/vmux latency!). */
static inline void qsa_m_hmax_4x_sf(HVX_Vector *v0, HVX_Vector *v1,
                                    HVX_Vector *v2, HVX_Vector *v3) {
    static const int rots[5] = { 64, 32, 16, 8, 4 };
    HVX_Vector a0 = *v0, a1 = *v1, a2 = *v2, a3 = *v3;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int r = rots[i];
        HVX_Vector r0 = Q6_V_vror_VR(a0, r);
        HVX_Vector r1 = Q6_V_vror_VR(a1, r);
        HVX_Vector r2 = Q6_V_vror_VR(a2, r);
        HVX_Vector r3 = Q6_V_vror_VR(a3, r);
        HVX_VectorPred p0 = Q6_Q_vcmp_gt_VsfVsf(a0, r0);
        HVX_VectorPred p1 = Q6_Q_vcmp_gt_VsfVsf(a1, r1);
        HVX_VectorPred p2 = Q6_Q_vcmp_gt_VsfVsf(a2, r2);
        HVX_VectorPred p3 = Q6_Q_vcmp_gt_VsfVsf(a3, r3);
        a0 = Q6_V_vmux_QVV(p0, a0, r0);
        a1 = Q6_V_vmux_QVV(p1, a1, r1);
        a2 = Q6_V_vmux_QVV(p2, a2, r2);
        a3 = Q6_V_vmux_QVV(p3, a3, r3);
    }
    *v0 = a0; *v1 = a1; *v2 = a2; *v3 = a3;
}

/* 4-way interleaved horizontal unsigned max (exact for non-negative FP32 |x|!). */
static inline void qsa_m_hmax_4x_u32(HVX_Vector *v0, HVX_Vector *v1,
                                     HVX_Vector *v2, HVX_Vector *v3) {
    static const int rots[5] = { 64, 32, 16, 8, 4 };
    HVX_Vector a0 = *v0, a1 = *v1, a2 = *v2, a3 = *v3;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int r = rots[i];
        a0 = Q6_Vw_vmax_VwVw(a0, Q6_V_vror_VR(a0, r));
        a1 = Q6_Vw_vmax_VwVw(a1, Q6_V_vror_VR(a1, r));
        a2 = Q6_Vw_vmax_VwVw(a2, Q6_V_vror_VR(a2, r));
        a3 = Q6_Vw_vmax_VwVw(a3, Q6_V_vror_VR(a3, r));
    }
    *v0 = a0; *v1 = a1; *v2 = a2; *v3 = a3;
}

/* Branchless HVX 24-bit IEEE reciprocal (1/x for finite normal x > 0, 0 otherwise; 3 NR steps). */
static inline HVX_Vector qsa_m_vrcp_pos_sf(HVX_Vector x_sf) {
    const HVX_Vector v_min_norm = Q6_V_vsplat_R(0x00800000); /* 2^-126 */
    const HVX_Vector v_inf32    = Q6_V_vsplat_R(0x7F800000); /* +Inf   */
    const HVX_Vector v_one      = Q6_V_vsplat_R(0x3F800000);
    const HVX_Vector v_two      = Q6_V_vsplat_R(0x40000000);
    const HVX_Vector v_magic    = Q6_V_vsplat_R(0x7EF311C3);
    const HVX_Vector v_zero     = Q6_V_vzero();

    HVX_VectorPred q_ok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(x_sf, v_min_norm),
                                      Q6_Q_vcmp_gt_VwVw(v_inf32, x_sf));
    HVX_Vector xs = Q6_V_vmux_QVV(q_ok, x_sf, v_one);
    HVX_Vector y  = Q6_Vw_vsub_VwVw(v_magic, xs);
    #pragma unroll
    for (int it = 0; it < 3; it++) {
        HVX_Vector xy = qsa_m_vmpy_sf(xs, y);
        y = qsa_m_vmpy_sf(y, qsa_m_vsub_sf(v_two, xy));
    }
    return Q6_V_vmux_QVV(q_ok, y, v_zero);
}

/* Branchless HVX 24-bit IEEE rsqrt (1/sqrt(x) for finite normal x > 0, 0 otherwise; 3 NR steps). */
static inline HVX_Vector qsa_m_vrsqrt_pos_sf(HVX_Vector x_sf) {
    const HVX_Vector v_min_norm = Q6_V_vsplat_R(0x00800000); /* 2^-126 */
    const HVX_Vector v_inf32    = Q6_V_vsplat_R(0x7F800000); /* +Inf   */
    const HVX_Vector v_one      = Q6_V_vsplat_R(0x3F800000);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_half     = Q6_V_vsplat_R(0x3F000000); /* 0.5f */
    const HVX_Vector v_1p5      = Q6_V_vsplat_R(0x3FC00000); /* 1.5f */
    const HVX_Vector v_magic    = Q6_V_vsplat_R(0x5F3759DF);

    HVX_VectorPred q_ok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(x_sf, v_min_norm),
                                      Q6_Q_vcmp_gt_VwVw(v_inf32, x_sf));
    HVX_Vector xs = Q6_V_vmux_QVV(q_ok, x_sf, v_one);
    HVX_Vector xh = qsa_m_vmpy_sf(xs, v_half);
    HVX_Vector y  = Q6_Vw_vsub_VwVw(v_magic, Q6_Vw_vasr_VwR(xs, 1));
    #pragma unroll
    for (int it = 0; it < 3; it++) {
        HVX_Vector y2 = qsa_m_vmpy_sf(y, y);
        HVX_Vector t  = qsa_m_vsub_sf(v_1p5, qsa_m_vmpy_sf(xh, y2));
        y = qsa_m_vmpy_sf(y, t);
    }
    return Q6_V_vmux_QVV(q_ok, y, v_zero);
}

static inline void qsa_m_exp2_f16_le0_x2(HVX_Vector x0, HVX_Vector x1,
                                         HVX_Vector v_lut,
                                         HVX_Vector *p0_out, HVX_Vector *p1_out) {
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_absm    = Q6_V_vsplat_R((int32_t)0x7FFF7FFFu);
    const HVX_Vector v_hinf    = Q6_V_vsplat_R((int32_t)0x7C007C00u);
    const HVX_Vector v_sign    = Q6_V_vsplat_R((int32_t)0x80008000u);
    const HVX_Vector v_clamp   = Q6_V_vsplat_R((int32_t)0xcb80cb80u); /* -15.0h -> exact 0.0h */
    const HVX_Vector v_e10     = Q6_V_vsplat_R((int32_t)0x28002800u); /* *1024 exact exp add */
    const HVX_Vector v_one     = Q6_V_vsplat_R((int32_t)0x3c003c00u); /* 1.0h */
    const HVX_Vector v_m7f     = Q6_V_vsplat_R((int32_t)0x007f007fu);
    const HVX_Vector v_m3f     = Q6_V_vsplat_R((int32_t)0x003f003fu);
    const HVX_Vector v_minnorm = Q6_V_vsplat_R((int32_t)0x03ff03ffu); /* FTZ: <= 0x03FF -> 0.0h */

    /* Pure bit-wise NaN & sign handling (100% immune to Hexagon v79 vmin.hf +NaN quirk!) */
    HVX_VectorPred q_nan0 = Q6_Q_vcmp_gt_VuhVuh(Q6_V_vand_VV(x0, v_absm), v_hinf);
    HVX_VectorPred q_nan1 = Q6_Q_vcmp_gt_VuhVuh(Q6_V_vand_VV(x1, v_absm), v_hinf);
    HVX_Vector u0 = Q6_Vuh_vmin_VuhVuh(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(v_zero, x0), x0, v_sign), v_clamp);
    HVX_Vector u1 = Q6_Vuh_vmin_VuhVuh(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(v_zero, x1), x1, v_sign), v_clamp);

    HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(u0, v_e10));
    HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(u1, v_e10));

    HVX_Vector idx01 = Q6_Vb_vshuffe_VbVb(Q6_Vh_vasr_VhR(q1, 6), Q6_Vh_vasr_VhR(q0, 6));
    HVX_VectorPair wl = Q6_Wh_vlut16_VbVhR_nomatch(idx01, v_lut, 0);
    HVX_Vector l0 = Q6_V_lo_W(wl);
    HVX_Vector l1 = Q6_V_hi_W(wl);

    HVX_Vector r0 = Q6_V_vand_VV(q0, v_m3f);
    HVX_Vector r1 = Q6_V_vand_VV(q1, v_m3f);
    HVX_Vector c0 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(l0, v_m7f), Q6_Vh_vmpy_VhVh_s1_rnd_sat(l0, r0));
    HVX_Vector c1 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(l1, v_m7f), Q6_Vh_vmpy_VhVh_s1_rnd_sat(l1, r1));

    HVX_Vector p0 = Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(q0, v_one), c0);
    HVX_Vector p1 = Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(q1, v_one), c1);

    /* Flush FP16 subnormals (<= 0x03FF) & zero ALL +/-NaN lanes on v79/v81/v85! */
    HVX_VectorPred q_ok0 = Q6_Q_and_QQn(Q6_Q_vcmp_gt_VhVh(p0, v_minnorm), q_nan0);
    HVX_VectorPred q_ok1 = Q6_Q_and_QQn(Q6_Q_vcmp_gt_VhVh(p1, v_minnorm), q_nan1);
    *p0_out = Q6_V_vmux_QVV(q_ok0, p0, v_zero);
    *p1_out = Q6_V_vmux_QVV(q_ok1, p1, v_zero);
}

/* Branchless inline 32-lane FP32 exp(x) for x <= 0 (Cody-Waite deg-5; 0 calls, 0 branches). */
static inline HVX_Vector qsa_m_vexp_neg_sf_inline(HVX_Vector x_in) {
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_absm  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf32 = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_lo    = Q6_V_vsplat_R((int32_t)0xC2AEAC4Au); /* -87.3365f */
    const HVX_Vector v_l2e   = Q6_V_vsplat_R((int32_t)0x3FB8AA3Bu); /* log2(e) */
    const HVX_Vector v_mag   = Q6_V_vsplat_R((int32_t)0x4B400000u); /* 1.5*2^23 */
    const HVX_Vector v_ln2h  = Q6_V_vsplat_R((int32_t)0xBF317200u); /* -ln2_hi */
    const HVX_Vector v_ln2l  = Q6_V_vsplat_R((int32_t)0xB5BFBE8Eu); /* -ln2_lo */
    const HVX_Vector v_c5    = Q6_V_vsplat_R((int32_t)0x3C088889u); /* 1/120 */
    const HVX_Vector v_c4    = Q6_V_vsplat_R((int32_t)0x3D2AAAABu); /* 1/24 */
    const HVX_Vector v_c3    = Q6_V_vsplat_R((int32_t)0x3E2AAAABu); /* 1/6 */
    const HVX_Vector v_c2    = Q6_V_vsplat_R((int32_t)0x3F000000u); /* 1/2 */
    const HVX_Vector v_one   = Q6_V_vsplat_R((int32_t)0x3F800000u); /* 1.0f */
    const HVX_Vector v_127   = Q6_V_vsplat_R(127);

    HVX_VectorPred q_ok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(x_in, v_lo),
                                      Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(x_in, v_absm)));
    HVX_Vector x  = Q6_V_vmux_QVV(q_ok, x_in, v_zero);
    HVX_Vector z  = qsa_m_vmpy_sf(x, v_l2e);
    HVX_Vector zm = qsa_m_vadd_sf(z, v_mag);
    HVX_Vector ni = Q6_Vw_vsub_VwVw(zm, v_mag);
    HVX_Vector nf = qsa_m_vsub_sf(zm, v_mag);
    HVX_Vector p2 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni, v_127), 23);
    HVX_Vector r  = qsa_m_vadd_sf(qsa_m_vfma_sf(x, nf, v_ln2h), qsa_m_vmpy_sf(nf, v_ln2l));
    HVX_Vector p  = qsa_m_vfma_sf(v_c4, v_c5, r);
    p = qsa_m_vfma_sf(v_c3, p, r);
    p = qsa_m_vfma_sf(v_c2, p, r);
    p = qsa_m_vfma_sf(v_one, p, r);
    p = qsa_m_vfma_sf(v_one, p, r);
    p = qsa_m_vmpy_sf(p, p2);
    return Q6_V_vmux_QVV(q_ok, p, v_zero);
}

/* =========================================================================
 * K3: 4-Row Interleaved Direct S->P + Paired vlut16 exp2_f16_le0_x2!
 *   - 100% branchless inner quad (ZERO calls, ZERO spills, ZERO #34016 risks!)
 *   - Direct Q6_Vhf_vcvt_VsfVsf(even, odd) -> HMX croton layout (ZERO vdeal/vshuff!)
 *   - Interleaved 4-row max, 4-row sub*log2e, 2x paired vlut16, 4-row hsum!
 * ========================================================================= */

static inline void qsa_m_sm4_finish_4rows_vlut16(
    HVX_Vector s0_L, HVX_Vector s0_R, HVX_Vector s1_L, HVX_Vector s1_R,
    HVX_Vector s2_L, HVX_Vector s2_R, HVX_Vector s3_L, HVX_Vector s3_R,
    HVX_Vector v_lut, uint8_t *p_dst_lo, uint8_t *p_dst_hi,
    float *m_out4, float *l_out4) {
    const HVX_Vector v_l2e    = Q6_V_vsplat_R((int32_t)0x3FB8AA3Bu); /* log2(e) */
    const HVX_Vector v_one_hf = Q6_V_vsplat_R((int32_t)0x3C003C00u); /* 1.0h */
    const HVX_Vector v_neg29  = Q6_V_vsplat_R((int32_t)0xEFA18F08u); /* -1.0e29f */
    const HVX_Vector v_absm   = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf32  = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_zero   = Q6_V_vzero();

    /* 4-way interleaved row max */
    HVX_Vector m0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s0_L, s0_R), s0_L, s0_R);
    HVX_Vector m1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s1_L, s1_R), s1_L, s1_R);
    HVX_Vector m2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s2_L, s2_R), s2_L, s2_R);
    HVX_Vector m3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s3_L, s3_R), s3_L, s3_R);
    qsa_m_hmax_4x_sf(&m0, &m1, &m2, &m3);
    m_out4[0] = qsa_m_vextract_f32(m0, 0);
    m_out4[1] = qsa_m_vextract_f32(m1, 0);
    m_out4[2] = qsa_m_vextract_f32(m2, 0);
    m_out4[3] = qsa_m_vextract_f32(m3, 0);

    /* Guard empty (-1e30f) & non-finite (NaN/Inf) rows identically across v79/v81/v85:
     * never feed qNaN into .qf32 (which lacks IEEE NaN semantics); use 0.0f so -1e30f -> 0.0h! */
    HVX_Vector m0_e = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m0, v_neg29), Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m0, v_absm))), m0, v_zero);
    HVX_Vector m1_e = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m1, v_neg29), Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m1, v_absm))), m1, v_zero);
    HVX_Vector m2_e = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m2, v_neg29), Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m2, v_absm))), m2, v_zero);
    HVX_Vector m3_e = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m3, v_neg29), Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m3, v_absm))), m3, v_zero);

    /* Pair (0, 1): (s - m)*log2(e) -> direct HMX-interleaved FP16 -> paired vlut16 -> VTCM store! */
    HVX_Vector d0_L = qsa_m_vmpy_sf(qsa_m_vsub_sf(s0_L, m0_e), v_l2e);
    HVX_Vector d1_L = qsa_m_vmpy_sf(qsa_m_vsub_sf(s1_L, m1_e), v_l2e);
    HVX_Vector d0_R = qsa_m_vmpy_sf(qsa_m_vsub_sf(s0_R, m0_e), v_l2e);
    HVX_Vector d1_R = qsa_m_vmpy_sf(qsa_m_vsub_sf(s1_R, m1_e), v_l2e);
    HVX_Vector x01_L = Q6_Vhf_vcvt_VsfVsf(d0_L, d1_L);
    HVX_Vector x01_R = Q6_Vhf_vcvt_VsfVsf(d0_R, d1_R);
    HVX_Vector p01_L, p01_R;
    qsa_m_exp2_f16_le0_x2(x01_L, x01_R, v_lut, &p01_L, &p01_R);
    *((HVX_Vector *)(p_dst_lo + 0u)) = p01_L;
    *((HVX_Vector *)(p_dst_hi + 0u)) = p01_R;

    /* Pair (2, 3): (s - m)*log2(e) -> direct HMX-interleaved FP16 -> paired vlut16 -> VTCM store! */
    HVX_Vector d2_L = qsa_m_vmpy_sf(qsa_m_vsub_sf(s2_L, m2_e), v_l2e);
    HVX_Vector d3_L = qsa_m_vmpy_sf(qsa_m_vsub_sf(s3_L, m3_e), v_l2e);
    HVX_Vector d2_R = qsa_m_vmpy_sf(qsa_m_vsub_sf(s2_R, m2_e), v_l2e);
    HVX_Vector d3_R = qsa_m_vmpy_sf(qsa_m_vsub_sf(s3_R, m3_e), v_l2e);
    HVX_Vector x23_L = Q6_Vhf_vcvt_VsfVsf(d2_L, d3_L);
    HVX_Vector x23_R = Q6_Vhf_vcvt_VsfVsf(d2_R, d3_R);
    HVX_Vector p23_L, p23_R;
    qsa_m_exp2_f16_le0_x2(x23_L, x23_R, v_lut, &p23_L, &p23_R);
    *((HVX_Vector *)(p_dst_lo + 128u)) = p23_L;
    *((HVX_Vector *)(p_dst_hi + 128u)) = p23_R;

    /* Single widening dual-row sum for BOTH pairs -> 4-way interleaved hsum (NG-ISA-11 safe!) */
    HVX_VectorPair w01 = Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(p01_L, p01_R), v_one_hf);
    HVX_VectorPair w23 = Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(p23_L, p23_R), v_one_hf);
    HVX_Vector l0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w01));
    HVX_Vector l1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w01));
    HVX_Vector l2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w23));
    HVX_Vector l3 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w23));
    qsa_m_hsum_4x_sf(&l0, &l1, &l2, &l3);
    l_out4[0] = qsa_m_vextract_f32(l0, 0);
    l_out4[1] = qsa_m_vextract_f32(l1, 0);
    l_out4[2] = qsa_m_vextract_f32(l2, 0);
    l_out4[3] = qsa_m_vextract_f32(l3, 0);
}

/* 100% branchless, 0-call, 0-spill 32-row FP32 online softmax update leaf! */
static __attribute__((noinline)) void qsa_m_sm4_online_update_32_leaf(
    float *m_state, float *l_state, float *alpha_mtile, float *beta_ltile) {
    const HVX_Vector v_neg29 = Q6_V_vsplat_R((int32_t)0xEFA18F08u); /* -1.0e29f */
    const HVX_Vector v_absm  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf32 = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_one   = Q6_V_vsplat_R((int32_t)0x3F800000u); /*  1.0f    */
    const HVX_Vector v_zero  = Q6_V_vzero();

    HVX_Vector m_tile = *((const qsa_m_hvx_u_t *)alpha_mtile);
    HVX_Vector l_tile = *((const qsa_m_hvx_u_t *)beta_ltile);
    HVX_Vector m_old  = *((const qsa_m_hvx_u_t *)m_state);
    HVX_Vector l_old  = *((const qsa_m_hvx_u_t *)l_state);

    /* Explicit bit-wise finiteness mask on m_tile & m_old (immune to Hexagon v79 vcmp.gt NaN quirk!) */
    HVX_VectorPred q_mfin = Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m_tile, v_absm));
    HVX_VectorPred q_ofin = Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(m_old,  v_absm));
    HVX_VectorPred q_tok  = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m_tile, v_neg29), q_mfin);
    HVX_VectorPred q_ook  = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m_old,  v_neg29), q_ofin);
    HVX_VectorPred q_gt   = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(m_tile, m_old), q_mfin);

    HVX_Vector m_new = Q6_V_vmux_QVV(q_gt, m_tile, m_old);
    HVX_Vector m_oth = Q6_V_vmux_QVV(q_gt, m_old,  m_tile);
    HVX_Vector e_df  = qsa_m_vexp_neg_sf_inline(qsa_m_vsub_sf(m_oth, m_new));

    HVX_Vector a_gt  = Q6_V_vmux_QVV(q_ook, e_df, v_zero);
    HVX_Vector a_v   = Q6_V_vmux_QVV(q_gt,  a_gt, v_one);
    HVX_Vector b_v   = Q6_V_vmux_QVV(q_gt,  v_one, e_df);

    m_new = Q6_V_vmux_QVV(q_tok, m_new, m_old);
    a_v   = Q6_V_vmux_QVV(q_tok, a_v,   v_one);
    b_v   = Q6_V_vmux_QVV(q_tok, b_v,   v_zero);

    HVX_Vector l_new = qsa_m_vadd_sf(qsa_m_vmpy_sf(l_old, a_v), qsa_m_vmpy_sf(l_tile, b_v));
    l_new = Q6_V_vmux_QVV(q_tok, l_new, l_old);

    *((qsa_m_hvx_u_t *)m_state)     = m_new;
    *((qsa_m_hvx_u_t *)l_state)     = l_new;
    *((qsa_m_hvx_u_t *)alpha_mtile) = a_v;
    *((qsa_m_hvx_u_t *)beta_ltile)  = b_v;
}

/* 100% branchless, 0-call, 0-spill K_acc=256 quad leaf (direct interleaved vlut16)! */
static __attribute__((noinline)) void qsa_m_sm4_vlut16_k256_quad(
    const uint8_t *s_out_q, const float *sc_w, const float *sx_q_r0,
    uint32_t mask_lo, uint32_t mask_hi,
    uint8_t *p_dst_lo, uint8_t *p_dst_hi,
    float *m_out4, float *l_out4) {
    const HVX_Vector v_lut   = *((const HVX_Vector *)qsa_m_exp2_f16_le0_lut16);
    const HVX_Vector v_32768 = Q6_V_vsplat_R(32768);
    const HVX_Vector v_bitp  = *((const HVX_Vector *)qsa_m_bitpos32);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_ninf  = Q6_V_vsplat_R((int32_t)0xF149F2CAu);

    HVX_Vector vx0 = qsa_m_vsplat_f32(sx_q_r0[0]);
    HVX_Vector vx1 = qsa_m_vsplat_f32(sx_q_r0[1]);
    HVX_Vector vx2 = qsa_m_vsplat_f32(sx_q_r0[2]);
    HVX_Vector vx3 = qsa_m_vsplat_f32(sx_q_r0[3]);

    /* Hoist L & R vshuff+vdeal before any .qf32 ops (0 XQF32 hazards on v79/v81/v85!) */
    HVX_VectorPair shL  = Q6_W_vshuff_VVR(*((const HVX_Vector *)(s_out_q +    0u)),
                                          *((const HVX_Vector *)(s_out_q + 2048u)), -1);
    HVX_VectorPair dlL  = Q6_W_vdeal_VVR(Q6_V_hi_W(shL), Q6_V_lo_W(shL), -2);
    HVX_VectorPair shR  = Q6_W_vshuff_VVR(*((const HVX_Vector *)(s_out_q + 4096u)),
                                          *((const HVX_Vector *)(s_out_q + 6144u)), -1);
    HVX_VectorPair dlR  = Q6_W_vdeal_VVR(Q6_V_hi_W(shR), Q6_V_lo_W(shR), -2);

    /* L half (cols 0..31) — branchless mask! */
    HVX_VectorPair p02 = Q6_Wuw_vzxt_Vuh(Q6_V_lo_W(dlL));
    HVX_VectorPair p13 = Q6_Wuw_vzxt_Vuh(Q6_V_hi_W(dlL));
    HVX_Vector v_scL   = *((const HVX_Vector *)(sc_w + 0u));
    HVX_VectorPred qmL = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vsplat_R((int32_t)mask_lo), v_bitp), v_zero);

    HVX_Vector s0_L = Q6_V_vmux_QVV(qmL, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p02), v_32768)), qsa_m_vmpy_sf(v_scL, vx0)));
    HVX_Vector s2_L = Q6_V_vmux_QVV(qmL, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p02), v_32768)), qsa_m_vmpy_sf(v_scL, vx2)));
    HVX_Vector s1_L = Q6_V_vmux_QVV(qmL, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p13), v_32768)), qsa_m_vmpy_sf(v_scL, vx1)));
    HVX_Vector s3_L = Q6_V_vmux_QVV(qmL, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p13), v_32768)), qsa_m_vmpy_sf(v_scL, vx3)));

    /* R half (cols 32..63) — branchless mask! */
    p02  = Q6_Wuw_vzxt_Vuh(Q6_V_lo_W(dlR));
    p13  = Q6_Wuw_vzxt_Vuh(Q6_V_hi_W(dlR));
    HVX_Vector v_scR   = *((const HVX_Vector *)(sc_w + 32u));
    HVX_VectorPred qmR = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vsplat_R((int32_t)mask_hi), v_bitp), v_zero);

    HVX_Vector s0_R = Q6_V_vmux_QVV(qmR, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p02), v_32768)), qsa_m_vmpy_sf(v_scR, vx0)));
    HVX_Vector s2_R = Q6_V_vmux_QVV(qmR, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p02), v_32768)), qsa_m_vmpy_sf(v_scR, vx2)));
    HVX_Vector s1_R = Q6_V_vmux_QVV(qmR, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p13), v_32768)), qsa_m_vmpy_sf(v_scR, vx1)));
    HVX_Vector s3_R = Q6_V_vmux_QVV(qmR, v_ninf, qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p13), v_32768)), qsa_m_vmpy_sf(v_scR, vx3)));

    qsa_m_sm4_finish_4rows_vlut16(s0_L, s0_R, s1_L, s1_R, s2_L, s2_R, s3_L, s3_R,
                                  v_lut, p_dst_lo, p_dst_hi, m_out4, l_out4);
}

/* MobiInfer#400/#381: Branchless 0-mask K_acc=256 quad leaf (m64 == ~0ULL && kv_cnt == 64)!
 * Saves 16 HVX mask ops/quad (256 HVX ops/tile) with 0-ULP identical output. */
static __attribute__((noinline)) void qsa_m_sm4_vlut16_k256_quad_nomask(
    const uint8_t *s_out_q, const float *sc_w, const float *sx_q_r0,
    uint8_t *p_dst_lo, uint8_t *p_dst_hi,
    float *m_out4, float *l_out4) {
    const HVX_Vector v_lut   = *((const HVX_Vector *)qsa_m_exp2_f16_le0_lut16);
    const HVX_Vector v_32768 = Q6_V_vsplat_R(32768);

    HVX_Vector vx0 = qsa_m_vsplat_f32(sx_q_r0[0]);
    HVX_Vector vx1 = qsa_m_vsplat_f32(sx_q_r0[1]);
    HVX_Vector vx2 = qsa_m_vsplat_f32(sx_q_r0[2]);
    HVX_Vector vx3 = qsa_m_vsplat_f32(sx_q_r0[3]);

    HVX_VectorPair shL  = Q6_W_vshuff_VVR(*((const HVX_Vector *)(s_out_q +    0u)),
                                          *((const HVX_Vector *)(s_out_q + 2048u)), -1);
    HVX_VectorPair dlL  = Q6_W_vdeal_VVR(Q6_V_hi_W(shL), Q6_V_lo_W(shL), -2);
    HVX_VectorPair shR  = Q6_W_vshuff_VVR(*((const HVX_Vector *)(s_out_q + 4096u)),
                                          *((const HVX_Vector *)(s_out_q + 6144u)), -1);
    HVX_VectorPair dlR  = Q6_W_vdeal_VVR(Q6_V_hi_W(shR), Q6_V_lo_W(shR), -2);

    HVX_VectorPair p02 = Q6_Wuw_vzxt_Vuh(Q6_V_lo_W(dlL));
    HVX_VectorPair p13 = Q6_Wuw_vzxt_Vuh(Q6_V_hi_W(dlL));
    HVX_Vector v_scL   = *((const HVX_Vector *)(sc_w + 0u));
    HVX_Vector s0_L = qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p02), v_32768)), qsa_m_vmpy_sf(v_scL, vx0));
    HVX_Vector s2_L = qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p02), v_32768)), qsa_m_vmpy_sf(v_scL, vx2));
    HVX_Vector s1_L = qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p13), v_32768)), qsa_m_vmpy_sf(v_scL, vx1));
    HVX_Vector s3_L = qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p13), v_32768)), qsa_m_vmpy_sf(v_scL, vx3));

    p02  = Q6_Wuw_vzxt_Vuh(Q6_V_lo_W(dlR));
    p13  = Q6_Wuw_vzxt_Vuh(Q6_V_hi_W(dlR));
    HVX_Vector v_scR   = *((const HVX_Vector *)(sc_w + 32u));
    HVX_Vector s0_R = qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p02), v_32768)), qsa_m_vmpy_sf(v_scR, vx0));
    HVX_Vector s2_R = qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p02), v_32768)), qsa_m_vmpy_sf(v_scR, vx2));
    HVX_Vector s1_R = qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p13), v_32768)), qsa_m_vmpy_sf(v_scR, vx1));
    HVX_Vector s3_R = qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p13), v_32768)), qsa_m_vmpy_sf(v_scR, vx3));

    qsa_m_sm4_finish_4rows_vlut16(s0_L, s0_R, s1_L, s1_R, s2_L, s2_R, s3_L, s3_R,
                                  v_lut, p_dst_lo, p_dst_hi, m_out4, l_out4);
}

/* 100% branchless, 0-spill G=64 half-accum leaf (all vshuff+vdeal hoisted BEFORE .qf32 -> 0 XQF32 on v79/v81/v85!) */
static __attribute__((noinline)) void qsa_m_sm4_g64_accum_half_leaf(
    const uint8_t *s_half, const float *sc_half, const float *sx_q_r0_4,
    uint32_t mask32, float *out_4x32) {
    const HVX_Vector v_32768 = Q6_V_vsplat_R(32768);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_ninf  = Q6_V_vsplat_R((int32_t)0xF149F2CAu);
    const HVX_Vector v_bitp  = *((const HVX_Vector *)qsa_m_bitpos32);
    HVX_Vector dl_lo[4], dl_hi[4];
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; g++) {
        const uint8_t *sg = s_half + (size_t)g * 8192u;
        HVX_VectorPair sh = Q6_W_vshuff_VVR(*((const HVX_Vector *)(sg + 0u)),
                                            *((const HVX_Vector *)(sg + 2048u)), -1);
        HVX_VectorPair dl = Q6_W_vdeal_VVR(Q6_V_hi_W(sh), Q6_V_lo_W(sh), -2);
        dl_lo[g] = Q6_V_lo_W(dl);
        dl_hi[g] = Q6_V_hi_W(dl);
    }
    HVX_Vector s0 = v_zero, s1 = v_zero, s2 = v_zero, s3 = v_zero;
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; g++) {
        HVX_VectorPair p02 = Q6_Wuw_vzxt_Vuh(dl_lo[g]);
        HVX_VectorPair p13 = Q6_Wuw_vzxt_Vuh(dl_hi[g]);
        HVX_Vector v_sc    = *((const HVX_Vector *)(sc_half + (size_t)g * 64u));
        s0 = qsa_m_vfma_sf(s0, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p02), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[0u  + g])));
        s2 = qsa_m_vfma_sf(s2, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p02), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[8u  + g])));
        s1 = qsa_m_vfma_sf(s1, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p13), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[4u  + g])));
        s3 = qsa_m_vfma_sf(s3, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p13), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[12u + g])));
    }
    HVX_VectorPred qm = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vsplat_R((int32_t)mask32), v_bitp), v_zero);
    HVX_Vector *dst = (HVX_Vector *)out_4x32;
    dst[0] = Q6_V_vmux_QVV(qm, v_ninf, s0);
    dst[1] = Q6_V_vmux_QVV(qm, v_ninf, s1);
    dst[2] = Q6_V_vmux_QVV(qm, v_ninf, s2);
    dst[3] = Q6_V_vmux_QVV(qm, v_ninf, s3);
}

/* 100% branchless, 0-spill G=64 finish leaf (reads L[4] & R[4] from L1D -> vlut16 -> VTCM!) */
static __attribute__((noinline)) void qsa_m_sm4_finish_4rows_from_buf_leaf(
    const float *s_lr_8x32, uint8_t *p_dst_lo, uint8_t *p_dst_hi,
    float *m_out4, float *l_out4) {
    const HVX_Vector *sv  = (const HVX_Vector *)s_lr_8x32;
    const HVX_Vector v_lut = *((const HVX_Vector *)qsa_m_exp2_f16_le0_lut16);
    qsa_m_sm4_finish_4rows_vlut16(sv[0], sv[4], sv[1], sv[5], sv[2], sv[6], sv[3], sv[7],
                                  v_lut, p_dst_lo, p_dst_hi, m_out4, l_out4);
}

/* 0-spill G=64 quad wrapper (0 v79/v81/v85 hazards!) */
static __attribute__((noinline)) void qsa_m_sm4_vlut16_g64_quad(
    const uint8_t *s_out_q, const float *sc_w0, const float *sx_q_r0_4,
    uint32_t mask_lo, uint32_t mask_hi,
    uint8_t *p_dst_lo, uint8_t *p_dst_hi,
    float *m_out4, float *l_out4) {
    float s_lr[256] __attribute__((aligned(128)));
    qsa_m_sm4_g64_accum_half_leaf(s_out_q +    0u, sc_w0 +  0u, sx_q_r0_4, mask_lo, s_lr +   0u);
    qsa_m_sm4_g64_accum_half_leaf(s_out_q + 4096u, sc_w0 + 32u, sx_q_r0_4, mask_hi, s_lr + 128u);
    qsa_m_sm4_finish_4rows_from_buf_leaf(s_lr, p_dst_lo, p_dst_hi, m_out4, l_out4);
}

/* MobiInfer#400/#381: Branchless 0-mask G=64 half-accum & quad leaves (m64 == ~0ULL)! */
static __attribute__((noinline)) void qsa_m_sm4_g64_accum_half_nomask_leaf(
    const uint8_t *s_half, const float *sc_half, const float *sx_q_r0_4,
    float *out_4x32) {
    const HVX_Vector v_32768 = Q6_V_vsplat_R(32768);
    const HVX_Vector v_zero  = Q6_V_vzero();
    HVX_Vector dl_lo[4], dl_hi[4];
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; g++) {
        const uint8_t *sg = s_half + (size_t)g * 8192u;
        HVX_VectorPair sh = Q6_W_vshuff_VVR(*((const HVX_Vector *)(sg + 0u)),
                                            *((const HVX_Vector *)(sg + 2048u)), -1);
        HVX_VectorPair dl = Q6_W_vdeal_VVR(Q6_V_hi_W(sh), Q6_V_lo_W(sh), -2);
        dl_lo[g] = Q6_V_lo_W(dl);
        dl_hi[g] = Q6_V_hi_W(dl);
    }
    HVX_Vector s0 = v_zero, s1 = v_zero, s2 = v_zero, s3 = v_zero;
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; g++) {
        HVX_VectorPair p02 = Q6_Wuw_vzxt_Vuh(dl_lo[g]);
        HVX_VectorPair p13 = Q6_Wuw_vzxt_Vuh(dl_hi[g]);
        HVX_Vector v_sc    = *((const HVX_Vector *)(sc_half + (size_t)g * 64u));
        s0 = qsa_m_vfma_sf(s0, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p02), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[0u  + g])));
        s2 = qsa_m_vfma_sf(s2, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p02), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[8u  + g])));
        s1 = qsa_m_vfma_sf(s1, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p13), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[4u  + g])));
        s3 = qsa_m_vfma_sf(s3, Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p13), v_32768)), qsa_m_vmpy_sf(v_sc, qsa_m_vsplat_f32(sx_q_r0_4[12u + g])));
    }
    HVX_Vector *dst = (HVX_Vector *)out_4x32;
    dst[0] = s0; dst[1] = s1; dst[2] = s2; dst[3] = s3;
}

static __attribute__((noinline)) void qsa_m_sm4_vlut16_g64_quad_nomask(
    const uint8_t *s_out_q, const float *sc_w0, const float *sx_q_r0_4,
    uint8_t *p_dst_lo, uint8_t *p_dst_hi,
    float *m_out4, float *l_out4) {
    float s_lr[256] __attribute__((aligned(128)));
    qsa_m_sm4_g64_accum_half_nomask_leaf(s_out_q +    0u, sc_w0 +  0u, sx_q_r0_4, s_lr +   0u);
    qsa_m_sm4_g64_accum_half_nomask_leaf(s_out_q + 4096u, sc_w0 + 32u, sx_q_r0_4, s_lr + 128u);
    qsa_m_sm4_finish_4rows_from_buf_leaf(s_lr, p_dst_lo, p_dst_hi, m_out4, l_out4);
}

/* Outer-wrapper NaN/Inf column pre-check (runs ONCE per tile, 0 hot-path cycles inside quad leaves!) */
static __attribute__((noinline)) int qsa_m_hvx_has_nonfinite_64(const float *x_64) {
    const HVX_Vector v_exp_m = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_zero  = Q6_V_vzero();
    HVX_Vector v0 = *((const qsa_m_hvx_u_t *)(x_64 +  0u));
    HVX_Vector v1 = *((const qsa_m_hvx_u_t *)(x_64 + 32u));
    HVX_Vector b0 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v0, v_exp_m), v_exp_m), v_exp_m, v_zero);
    HVX_Vector b1 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v1, v_exp_m), v_exp_m), v_exp_m, v_zero);
    HVX_Vector vb = Q6_V_vor_VV(b0, b1);
    vb = Q6_V_vor_VV(vb, Q6_V_vror_VR(vb, 64));
    vb = Q6_V_vor_VV(vb, Q6_V_vror_VR(vb, 32));
    vb = Q6_V_vor_VV(vb, Q6_V_vror_VR(vb, 16));
    vb = Q6_V_vor_VV(vb, Q6_V_vror_VR(vb,  8));
    vb = Q6_V_vor_VV(vb, Q6_V_vror_VR(vb,  4));
    return (Q6_R_vextract_VR(vb, 0) != 0) ? 1 : 0;
}

/* Aligned 128B HVX VTCM row-lane zeroing for rare non-finite sx_q rows (0 scalar VTCM writes!) */
static inline void qsa_m_sm4_zero_bad_rows_vtcm(uint8_t *p_dst_lo, uint8_t *p_dst_hi,
                                                uint32_t sx_ok_bits, float *alpha_4, float *beta_4) {
    const HVX_Vector v_keep_hi = Q6_V_vsplat_R((int32_t)0xFFFF0000u); /* zeroes even row (r&1==0) */
    const HVX_Vector v_keep_lo = Q6_V_vsplat_R((int32_t)0x0000FFFFu); /* zeroes odd  row (r&1==1) */
    for (uint32_t r = 0u; r < 4u; r++) {
        if ((sx_ok_bits & (1u << r)) == 0u) {
            const size_t voff = (size_t)(r >> 1) * 128u;
            const HVX_Vector vmask = (r & 1u) ? v_keep_lo : v_keep_hi;
            *((HVX_Vector *)(p_dst_lo + voff)) = Q6_V_vand_VV(*((const HVX_Vector *)(p_dst_lo + voff)), vmask);
            *((HVX_Vector *)(p_dst_hi + voff)) = Q6_V_vand_VV(*((const HVX_Vector *)(p_dst_hi + voff)), vmask);
            alpha_4[r] = -1.0e30f;
            beta_4[r]  = 0.0f;
        }
    }
}

static __attribute__((noinline, unused)) void qsa_hvx_sm4_packp_vlut16_k256(const q4_qsa_sm4_arg_t *arg) {
    if (!arg || arg->n_quads == 0u) return;
    const HVX_Vector v_zero = Q6_V_vzero();
    const uint8_t  *s_base  = (const uint8_t *)arg->s_out;
    uint8_t        *p_base  = (uint8_t *)arg->p_crot;

    float sc_safe[64] __attribute__((aligned(128)));
    const float *sc_use = arg->sc_w0;
    uint64_t sc_valid64 = ~0ULL;
    if (__builtin_expect(qsa_m_hvx_has_nonfinite_64(arg->sc_w0), 0)) {
        for (uint32_t c = 0u; c < 64u; c++) {
            if (qsa_m_f32_fin_bit(arg->sc_w0[c])) {
                sc_safe[c] = arg->sc_w0[c];
            } else {
                sc_safe[c] = 0.0f;
                sc_valid64 &= ~(1ULL << c);
            }
        }
        sc_use = sc_safe;
    }

    const int sx_any_nf = (arg->qv >= 64u) ? qsa_m_hvx_has_nonfinite_64(arg->sx_q) : 1;

    for (uint32_t q = 0u; q < arg->n_quads; q++) {
        const uint32_t r0 = q * 4u;
        uint8_t *p_dst_lo = p_base + (size_t)(q >> 3) * 4096u + (size_t)(q & 7u) * 256u;
        uint8_t *p_dst_hi = p_dst_lo + 2048u;
        const uint64_t m64 = arg->q_mask64[q >> 1] & sc_valid64;
        if (r0 >= arg->qv || m64 == 0ULL) {
            *((HVX_Vector *)(p_dst_lo + 0u))   = v_zero;
            *((HVX_Vector *)(p_dst_hi + 0u))   = v_zero;
            *((HVX_Vector *)(p_dst_lo + 128u)) = v_zero;
            *((HVX_Vector *)(p_dst_hi + 128u)) = v_zero;
            arg->alpha[r0 + 0u] = -1.0e30f; arg->alpha[r0 + 1u] = -1.0e30f;
            arg->alpha[r0 + 2u] = -1.0e30f; arg->alpha[r0 + 3u] = -1.0e30f;
            arg->beta[r0 + 0u]  = 0.0f;     arg->beta[r0 + 1u]  = 0.0f;
            arg->beta[r0 + 2u]  = 0.0f;     arg->beta[r0 + 3u]  = 0.0f;
            continue;
        }
        const float *sx4 = arg->sx_q + r0;
        uint32_t sx_ok = 0xFu;
        if (__builtin_expect(sx_any_nf != 0, 0)) {
            sx_ok = 0u;
            for (uint32_t r = 0u; r < 4u; r++) {
                if (r0 + r < arg->qv && qsa_m_f32_fin_bit(sx4[r])) sx_ok |= (1u << r);
            }
        }
        if (__builtin_expect(sx_ok == 0xFu, 1)) {
            if (m64 == ~0ULL) {
                qsa_m_sm4_vlut16_k256_quad_nomask(
                    s_base + (size_t)q * 128u, sc_use, sx4,
                    p_dst_lo, p_dst_hi, arg->alpha + r0, arg->beta + r0);
            } else {
                qsa_m_sm4_vlut16_k256_quad(
                    s_base + (size_t)q * 128u, sc_use, sx4,
                    (uint32_t)(m64 & 0xFFFFFFFFULL), (uint32_t)(m64 >> 32),
                    p_dst_lo, p_dst_hi, arg->alpha + r0, arg->beta + r0);
            }
        } else {
            float sx_safe[4] = {
                (sx_ok & 1u) ? sx4[0] : 0.0f, (sx_ok & 2u) ? sx4[1] : 0.0f,
                (sx_ok & 4u) ? sx4[2] : 0.0f, (sx_ok & 8u) ? sx4[3] : 0.0f
            };
            qsa_m_sm4_vlut16_k256_quad(
                s_base + (size_t)q * 128u, sc_use, sx_safe,
                (uint32_t)(m64 & 0xFFFFFFFFULL), (uint32_t)(m64 >> 32),
                p_dst_lo, p_dst_hi, arg->alpha + r0, arg->beta + r0);
            qsa_m_sm4_zero_bad_rows_vtcm(p_dst_lo, p_dst_hi, sx_ok, arg->alpha + r0, arg->beta + r0);
        }
    }
    const uint32_t n_vecs = (arg->n_quads + 7u) >> 3;
    for (uint32_t vi = 0u; vi < n_vecs; vi++) {
        const size_t off = (size_t)vi * 32u;
        qsa_m_sm4_online_update_32_leaf(arg->m_state + off, arg->l_state + off,
                                        arg->alpha + off, arg->beta + off);
    }
}

static __attribute__((noinline, unused)) void qsa_hvx_sm4_packp_vlut16_g64(const q4_qsa_sm4_arg_t *arg) {
    if (!arg || arg->n_quads == 0u) return;
    const HVX_Vector v_zero = Q6_V_vzero();
    const uint8_t  *s_base  = (const uint8_t *)arg->s_out;
    uint8_t        *p_base  = (uint8_t *)arg->p_crot;

    float sc_safe[256] __attribute__((aligned(128)));
    const float *sc_use = arg->sc_w0;
    uint64_t sc_valid64 = ~0ULL;
    if (__builtin_expect(qsa_m_hvx_has_nonfinite_64(arg->sc_w0 +   0u) ||
                         qsa_m_hvx_has_nonfinite_64(arg->sc_w0 +  64u) ||
                         qsa_m_hvx_has_nonfinite_64(arg->sc_w0 + 128u) ||
                         qsa_m_hvx_has_nonfinite_64(arg->sc_w0 + 192u), 0)) {
        for (uint32_t g = 0u; g < 4u; g++) {
            for (uint32_t c = 0u; c < 64u; c++) {
                float v = arg->sc_w0[g * 64u + c];
                if (qsa_m_f32_fin_bit(v)) {
                    sc_safe[g * 64u + c] = v;
                } else {
                    sc_safe[g * 64u + c] = 0.0f;
                    sc_valid64 &= ~(1ULL << c);
                }
            }
        }
        sc_use = sc_safe;
    }

    const int sx_any_nf = (arg->qv >= 64u)
                        ? (qsa_m_hvx_has_nonfinite_64(arg->sx_q +   0u) ||
                           qsa_m_hvx_has_nonfinite_64(arg->sx_q +  64u) ||
                           qsa_m_hvx_has_nonfinite_64(arg->sx_q + 128u) ||
                           qsa_m_hvx_has_nonfinite_64(arg->sx_q + 192u))
                        : 1;

    for (uint32_t q = 0u; q < arg->n_quads; q++) {
        const uint32_t r0 = q * 4u;
        uint8_t *p_dst_lo = p_base + (size_t)(q >> 3) * 4096u + (size_t)(q & 7u) * 256u;
        uint8_t *p_dst_hi = p_dst_lo + 2048u;
        const uint64_t m64 = arg->q_mask64[q >> 1] & sc_valid64;
        if (r0 >= arg->qv || m64 == 0ULL) {
            *((HVX_Vector *)(p_dst_lo + 0u))   = v_zero;
            *((HVX_Vector *)(p_dst_hi + 0u))   = v_zero;
            *((HVX_Vector *)(p_dst_lo + 128u)) = v_zero;
            *((HVX_Vector *)(p_dst_hi + 128u)) = v_zero;
            arg->alpha[r0 + 0u] = -1.0e30f; arg->alpha[r0 + 1u] = -1.0e30f;
            arg->alpha[r0 + 2u] = -1.0e30f; arg->alpha[r0 + 3u] = -1.0e30f;
            arg->beta[r0 + 0u]  = 0.0f;     arg->beta[r0 + 1u]  = 0.0f;
            arg->beta[r0 + 2u]  = 0.0f;     arg->beta[r0 + 3u]  = 0.0f;
            continue;
        }
        const float *sx16 = arg->sx_q + (size_t)r0 * 4u;
        uint32_t sx_ok = 0xFu;
        if (__builtin_expect(sx_any_nf != 0, 0)) {
            sx_ok = 0u;
            for (uint32_t r = 0u; r < 4u; r++) {
                if (r0 + r < arg->qv) {
                    uint32_t rok = qsa_m_f32_fin_bit(sx16[r * 4u + 0u]) & qsa_m_f32_fin_bit(sx16[r * 4u + 1u])
                                 & qsa_m_f32_fin_bit(sx16[r * 4u + 2u]) & qsa_m_f32_fin_bit(sx16[r * 4u + 3u]);
                    sx_ok |= (rok << r);
                }
            }
        }
        if (__builtin_expect(sx_ok == 0xFu, 1)) {
            if (m64 == ~0ULL) {
                qsa_m_sm4_vlut16_g64_quad_nomask(
                    s_base + (size_t)q * 128u, sc_use, sx16,
                    p_dst_lo, p_dst_hi, arg->alpha + r0, arg->beta + r0);
            } else {
                qsa_m_sm4_vlut16_g64_quad(
                    s_base + (size_t)q * 128u, sc_use, sx16,
                    (uint32_t)(m64 & 0xFFFFFFFFULL), (uint32_t)(m64 >> 32),
                    p_dst_lo, p_dst_hi, arg->alpha + r0, arg->beta + r0);
            }
        } else {
            float sx_safe[16];
            for (uint32_t r = 0u; r < 4u; r++) {
                uint32_t ok_r = (sx_ok >> r) & 1u;
                for (uint32_t g = 0u; g < 4u; g++) sx_safe[r * 4u + g] = ok_r ? sx16[r * 4u + g] : 0.0f;
            }
            qsa_m_sm4_vlut16_g64_quad(
                s_base + (size_t)q * 128u, sc_use, sx_safe,
                (uint32_t)(m64 & 0xFFFFFFFFULL), (uint32_t)(m64 >> 32),
                p_dst_lo, p_dst_hi, arg->alpha + r0, arg->beta + r0);
            qsa_m_sm4_zero_bad_rows_vtcm(p_dst_lo, p_dst_hi, sx_ok, arg->alpha + r0, arg->beta + r0);
        }
    }
    const uint32_t n_vecs = (arg->n_quads + 7u) >> 3;
    for (uint32_t vi = 0u; vi < n_vecs; vi++) {
        const size_t off = (size_t)vi * 32u;
        qsa_m_sm4_online_update_32_leaf(arg->m_state + off, arg->l_state + off,
                                        arg->alpha + off, arg->beta + off);
    }
}

/* =========================================================================
 * K1: 2-Cell Paired Native vrmpy Q8_0 QK + Single-Vector 24-Lane HVX Online
 *     Softmax + 2-Cell Fused 4-Q-Head Dealt HVX_VectorPair PV!
 *   - 0 libm expf() calls (single 32-lane HVX vexp computes [alpha, b0, b1] for BOTH cells!)
 *   - 2x fewer acc loads & stores (fused 2-cell PV updates acc ONCE per 2 KV cells!)
 *   - 2x fewer Q L1D reloads (qq[h] loaded ONCE across 2 KV cells!)
 *   - 0 v_tmp stack dequant bounce, 0 inner-loop v_center loads, 0 spills, 0 #34016!
 * ========================================================================= */

static __attribute__((noinline)) void qsa_m_k8_vrmpy_score_8h_1cell_leaf(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *k_i8, const float *k_sc_4, float *s_out32) {
    HVX_Vector k_lo = *((const qsa_m_hvx_u_t *)(k_i8 + 0u));
    HVX_Vector k_hi = *((const qsa_m_hvx_u_t *)(k_i8 + 128u));
    HVX_Vector vh[8];
    #pragma unroll
    for (uint32_t h = 0u; h < 8u; h++) {
        const int8_t *qh = qq_8x256 + (size_t)h * 256u;
        HVX_VectorPair dl = Q6_W_vdeal_VVR(
            Q6_Vw_vrmpy_VbVb(*((const HVX_Vector *)(qh + 128u)), k_hi),
            Q6_Vw_vrmpy_VbVb(*((const HVX_Vector *)(qh +   0u)), k_lo), -4);
        HVX_Vector r = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dl), Q6_V_hi_W(dl));
        r = Q6_Vw_vadd_VwVw(r, Q6_V_vror_VR(r, 16));
        r = Q6_Vw_vadd_VwVw(r, Q6_V_vror_VR(r,  8));
        r = Q6_Vw_vadd_VwVw(r, Q6_V_vror_VR(r,  4));
        vh[h] = r;
    }
    HVX_VectorPair p01 = Q6_W_vshuff_VVR(vh[1], vh[0], -4);
    HVX_VectorPair p23 = Q6_W_vshuff_VVR(vh[3], vh[2], -4);
    HVX_VectorPair p45 = Q6_W_vshuff_VVR(vh[5], vh[4], -4);
    HVX_VectorPair p67 = Q6_W_vshuff_VVR(vh[7], vh[6], -4);
    HVX_VectorPair q03 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -8);
    HVX_VectorPair q47 = Q6_W_vshuff_VVR(Q6_V_lo_W(p67), Q6_V_lo_W(p45), -8);
    HVX_VectorPair r03 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -8);
    HVX_VectorPair r47 = Q6_W_vshuff_VVR(Q6_V_hi_W(p67), Q6_V_hi_W(p45), -8);
    HVX_Vector g0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(q47), Q6_V_lo_W(q03), -16));
    HVX_Vector g1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(q47), Q6_V_hi_W(q03), -16));
    HVX_Vector g2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(r47), Q6_V_lo_W(r03), -16));
    HVX_Vector g3 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(r47), Q6_V_hi_W(r03), -16));
    HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, -32));
    HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, -32));
    HVX_VectorPred q8  = Q6_Q_vsetq_R(32);
    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_VectorPred q24 = Q6_Q_vsetq_R(96);
    HVX_Vector all_i32 = Q6_V_vmux_QVV(q16, g01, Q6_V_vror_VR(g23, 64));
    HVX_Vector sk01 = Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(k_sc_4[0]), qsa_m_vsplat_f32(k_sc_4[1]));
    HVX_Vector sk23 = Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(k_sc_4[2]), qsa_m_vsplat_f32(k_sc_4[3]));
    HVX_Vector v_ksc = Q6_V_vmux_QVV(q16, sk01, sk23);
    HVX_Vector sc = qsa_m_vmpy_sf(qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(all_i32), *((const HVX_Vector *)qd_sc_32)), v_ksc);
    sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 64));
    sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 32));
    *((HVX_Vector *)s_out32) = sc;
}

/* Branchless 2-cell paired QK + 32-lane HVX online softmax (split 4H+4H -> peak <= 14 HVX regs -> 0 spills!) */
static __attribute__((noinline)) void qsa_m_gqa8_qk_sm_2cell_leaf(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *k0_i8, const float *k0_sc_4,
    const int8_t *k1_i8, const float *k1_sc_4,
    float *ml_buf, float *l_k8v4_32, float *ab_out32) {
    HVX_Vector k0_lo = *((const qsa_m_hvx_u_t *)(k0_i8 + 0u));
    HVX_Vector k0_hi = *((const qsa_m_hvx_u_t *)(k0_i8 + 128u));
    HVX_Vector k1_lo = *((const qsa_m_hvx_u_t *)(k1_i8 + 0u));
    HVX_Vector k1_hi = *((const qsa_m_hvx_u_t *)(k1_i8 + 128u));

    /* First 4 Q heads (h = 0..3) -> pack immediately into 4 live vectors (q03_0, r03_0, q03_1, r03_1)! */
    HVX_Vector a0[4], a1[4];
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; h++) {
        const int8_t *qh = qq_8x256 + (size_t)h * 256u;
        HVX_Vector qa = *((const HVX_Vector *)(qh + 0u));
        HVX_Vector qb = *((const HVX_Vector *)(qh + 128u));
        HVX_VectorPair d0 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k0_hi), Q6_Vw_vrmpy_VbVb(qa, k0_lo), -4);
        HVX_Vector r0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d0), Q6_V_hi_W(d0));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 16));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0,  8));
        a0[h] = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 4));
        HVX_VectorPair d1 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k1_hi), Q6_Vw_vrmpy_VbVb(qa, k1_lo), -4);
        HVX_Vector r1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d1), Q6_V_hi_W(d1));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 16));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1,  8));
        a1[h] = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 4));
    }
    HVX_VectorPair p01_0 = Q6_W_vshuff_VVR(a0[1], a0[0], -4);
    HVX_VectorPair p23_0 = Q6_W_vshuff_VVR(a0[3], a0[2], -4);
    HVX_VectorPair q03_0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23_0), Q6_V_lo_W(p01_0), -8);
    HVX_VectorPair r03_0 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23_0), Q6_V_hi_W(p01_0), -8);
    HVX_VectorPair p01_1 = Q6_W_vshuff_VVR(a1[1], a1[0], -4);
    HVX_VectorPair p23_1 = Q6_W_vshuff_VVR(a1[3], a1[2], -4);
    HVX_VectorPair q03_1 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23_1), Q6_V_lo_W(p01_1), -8);
    HVX_VectorPair r03_1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23_1), Q6_V_hi_W(p01_1), -8);

    /* Second 4 Q heads (h = 4..7) -> pack & finish both cells' 8-head scores! */
    HVX_Vector b0[4], b1[4];
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; h++) {
        const int8_t *qh = qq_8x256 + (size_t)(h + 4u) * 256u;
        HVX_Vector qa = *((const HVX_Vector *)(qh + 0u));
        HVX_Vector qb = *((const HVX_Vector *)(qh + 128u));
        HVX_VectorPair d0 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k0_hi), Q6_Vw_vrmpy_VbVb(qa, k0_lo), -4);
        HVX_Vector r0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d0), Q6_V_hi_W(d0));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 16));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0,  8));
        b0[h] = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 4));
        HVX_VectorPair d1 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k1_hi), Q6_Vw_vrmpy_VbVb(qa, k1_lo), -4);
        HVX_Vector r1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d1), Q6_V_hi_W(d1));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 16));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1,  8));
        b1[h] = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 4));
    }

    HVX_Vector v_qd = *((const HVX_Vector *)qd_sc_32);
    HVX_VectorPred q8  = Q6_Q_vsetq_R(32);
    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_VectorPred q24 = Q6_Q_vsetq_R(96);

    HVX_Vector sc_pair[2];
    {
        HVX_VectorPair p45 = Q6_W_vshuff_VVR(b0[1], b0[0], -4);
        HVX_VectorPair p67 = Q6_W_vshuff_VVR(b0[3], b0[2], -4);
        HVX_VectorPair q47 = Q6_W_vshuff_VVR(Q6_V_lo_W(p67), Q6_V_lo_W(p45), -8);
        HVX_VectorPair r47 = Q6_W_vshuff_VVR(Q6_V_hi_W(p67), Q6_V_hi_W(p45), -8);
        HVX_Vector g0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(q47), Q6_V_lo_W(q03_0), -16));
        HVX_Vector g1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(q47), Q6_V_hi_W(q03_0), -16));
        HVX_Vector g2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(r47), Q6_V_lo_W(r03_0), -16));
        HVX_Vector g3 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(r47), Q6_V_hi_W(r03_0), -16));
        HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, -32));
        HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, -32));
        HVX_Vector all_i32 = Q6_V_vmux_QVV(q16, g01, Q6_V_vror_VR(g23, 64));
        HVX_Vector sk01 = Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(k0_sc_4[0]), qsa_m_vsplat_f32(k0_sc_4[1]));
        HVX_Vector sk23 = Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(k0_sc_4[2]), qsa_m_vsplat_f32(k0_sc_4[3]));
        HVX_Vector sc = qsa_m_vmpy_sf(qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(all_i32), v_qd), Q6_V_vmux_QVV(q16, sk01, sk23));
        sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 64));
        sc_pair[0] = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 32));
    }
    {
        HVX_VectorPair p45 = Q6_W_vshuff_VVR(b1[1], b1[0], -4);
        HVX_VectorPair p67 = Q6_W_vshuff_VVR(b1[3], b1[2], -4);
        HVX_VectorPair q47 = Q6_W_vshuff_VVR(Q6_V_lo_W(p67), Q6_V_lo_W(p45), -8);
        HVX_VectorPair r47 = Q6_W_vshuff_VVR(Q6_V_hi_W(p67), Q6_V_hi_W(p45), -8);
        HVX_Vector g0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(q47), Q6_V_lo_W(q03_1), -16));
        HVX_Vector g1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(q47), Q6_V_hi_W(q03_1), -16));
        HVX_Vector g2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(r47), Q6_V_lo_W(r03_1), -16));
        HVX_Vector g3 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(r47), Q6_V_hi_W(r03_1), -16));
        HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, -32));
        HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, -32));
        HVX_Vector all_i32 = Q6_V_vmux_QVV(q16, g01, Q6_V_vror_VR(g23, 64));
        HVX_Vector sk01 = Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(k1_sc_4[0]), qsa_m_vsplat_f32(k1_sc_4[1]));
        HVX_Vector sk23 = Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(k1_sc_4[2]), qsa_m_vsplat_f32(k1_sc_4[3]));
        HVX_Vector sc = qsa_m_vmpy_sf(qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(all_i32), v_qd), Q6_V_vmux_QVV(q16, sk01, sk23));
        sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 64));
        sc_pair[1] = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 32));
    }

    /* Single-vector 24-lane online softmax for BOTH cells: [alpha[0..7], b0[0..7], b1[0..7]]! */
    const HVX_Vector v_abs  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf  = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_nmax = Q6_V_vsplat_R((int32_t)0xFF7FFFFFu); /* -FLT_MAX */
    const HVX_Vector v_m100 = Q6_V_vsplat_R((int32_t)0xC2C80000u); /* -100.0f */
    const HVX_Vector v_zero = Q6_V_vzero();

    HVX_Vector v_ml   = *((const HVX_Vector *)ml_buf); /* m_old[0..7], l_old[8..15] */
    HVX_Vector s0     = sc_pair[0];
    HVX_Vector s1     = sc_pair[1];
    HVX_VectorPred n0 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s0, v_abs), v_inf); /* isnan(s0) */
    HVX_VectorPred n1 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s1, v_abs), v_inf); /* isnan(s1) */
    s0 = Q6_V_vmux_QVV(n0, v_nmax, s0);
    s1 = Q6_V_vmux_QVV(n1, v_nmax, s1);

    HVX_Vector m_old  = v_ml;
    HVX_VectorPred q_mo_empty = Q6_Q_vcmp_eq_VwVw(m_old, v_nmax);
    HVX_Vector m01    = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s0, s1), s0, s1);
    HVX_Vector m_new  = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m01, m_old), m01, m_old);
    HVX_VectorPred q_mn_empty = Q6_Q_vcmp_eq_VwVw(m_new, v_nmax);

    HVX_Vector d_a  = Q6_V_vmux_QVV(q_mo_empty, v_m100, qsa_m_vsub_sf(m_old, m_new));
    HVX_Vector d_b0 = Q6_V_vmux_QVV(Q6_Q_or_QQ(n0, q_mn_empty), v_m100, qsa_m_vsub_sf(s0, m_new));
    HVX_Vector d_b1 = Q6_V_vmux_QVV(Q6_Q_or_QQ(n1, q_mn_empty), v_m100, qsa_m_vsub_sf(s1, m_new));

    /* Pack [d_a[0..7], d_b0[0..7], d_b1[0..7], 0] into ONE HVX vector -> ONE 32-lane vexp! */
    HVX_Vector d_ab0 = Q6_V_vmux_QVV(q8,  d_a,   Q6_V_vror_VR(d_b0, 96));
    HVX_Vector d_all = Q6_V_vmux_QVV(q16, d_ab0, Q6_V_vror_VR(d_b1, 64));
    HVX_Vector e_all = qsa_m_vexp_neg_sf_inline(d_all); /* [alpha[0..7], b0[0..7], b1[0..7]] */

    /* Update l_new = l_old * alpha + b0 + b1 (lanes 0..7 -> rotate into lanes 8..15 of ml_buf!) */
    HVX_Vector l_old = Q6_V_vror_VR(v_ml, 32);
    HVX_Vector b0_v  = Q6_V_vror_VR(e_all, 32);
    HVX_Vector b1_v  = Q6_V_vror_VR(e_all, 64);
    HVX_Vector bsum  = qsa_m_vadd_sf(b0_v, b1_v);
    HVX_Vector l_new = qsa_m_vadd_sf(qsa_m_vmpy_sf(l_old, e_all), bsum);
    *((HVX_Vector *)ml_buf)   = Q6_V_vmux_QVV(q8, m_new, Q6_V_vror_VR(l_new, 96));
    *((HVX_Vector *)ab_out32) = e_all;

    /* Always update l_k8v4_32 (caller passes dummy scratch when !is_v4 -> ZERO branches!) */
    HVX_Vector lk_old = *((const HVX_Vector *)l_k8v4_32);
    *((HVX_Vector *)l_k8v4_32) = qsa_m_vadd_sf(qsa_m_vmpy_sf(lk_old, e_all), bsum);
    (void)v_zero;
}

/* Branchless 1-cell HVX online softmax leaf (0 libm expf, 0 spills, 0 #34016)! */
static __attribute__((noinline)) void qsa_m_gqa8_sm_1cell_leaf(
    const float *s_in32, float *ml_buf, float *l_k8v4_32, float *ab_out32) {
    const HVX_Vector v_abs  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf  = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_nmax = Q6_V_vsplat_R((int32_t)0xFF7FFFFFu);
    const HVX_Vector v_m100 = Q6_V_vsplat_R((int32_t)0xC2C80000u);
    HVX_VectorPred q8 = Q6_Q_vsetq_R(32);

    HVX_Vector v_ml  = *((const HVX_Vector *)ml_buf);
    HVX_Vector s0    = *((const HVX_Vector *)s_in32);
    HVX_VectorPred n0 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s0, v_abs), v_inf);
    s0 = Q6_V_vmux_QVV(n0, v_nmax, s0);

    HVX_Vector m_old = v_ml;
    HVX_VectorPred q_mo_e = Q6_Q_vcmp_eq_VwVw(m_old, v_nmax);
    HVX_Vector m_new = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s0, m_old), s0, m_old);
    HVX_VectorPred q_mn_e = Q6_Q_vcmp_eq_VwVw(m_new, v_nmax);

    HVX_Vector d_a  = Q6_V_vmux_QVV(q_mo_e, v_m100, qsa_m_vsub_sf(m_old, m_new));
    HVX_Vector d_b0 = Q6_V_vmux_QVV(Q6_Q_or_QQ(n0, q_mn_e), v_m100, qsa_m_vsub_sf(s0, m_new));
    HVX_Vector e_ab = qsa_m_vexp_neg_sf_inline(Q6_V_vmux_QVV(q8, d_a, Q6_V_vror_VR(d_b0, 96)));

    HVX_Vector l_old = Q6_V_vror_VR(v_ml, 32);
    HVX_Vector b0_v  = Q6_V_vror_VR(e_ab, 32);
    HVX_Vector l_new = qsa_m_vadd_sf(qsa_m_vmpy_sf(l_old, e_ab), b0_v);
    *((HVX_Vector *)ml_buf)   = Q6_V_vmux_QVV(q8, m_new, Q6_V_vror_VR(l_new, 96));
    *((HVX_Vector *)ab_out32) = e_ab;
    HVX_Vector lk_old = *((const HVX_Vector *)l_k8v4_32);
    *((HVX_Vector *)l_k8v4_32) = qsa_m_vadd_sf(qsa_m_vmpy_sf(lk_old, e_ab), b0_v);
}

/* 2-Cell Fused 8-Q-Head Dealt INT8_SYM PV (unpacks v0/v1 ONCE across ALL 8 heads, 0 spills!) */
static __attribute__((noinline)) void qsa_m_pv_8h_dealt_i8_2c_a1(
    const int8_t *v0_128, float sv0a, float sv0b,
    const int8_t *v1_128, float sv1a, float sv1b,
    const float *b0_8, const float *b1_8,
    float *acc_base, size_t half_off) {
    HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(*((const qsa_m_hvx_u_t *)v0_128));
    HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
    HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
    HVX_Vector vf0[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
    };
    HVX_VectorPair vh1  = Q6_Wh_vsxt_Vb(*((const qsa_m_hvx_u_t *)v1_128));
    HVX_VectorPair vw10 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh1));
    HVX_VectorPair vw11 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh1));
    HVX_Vector vf1[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw10)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw10)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw11)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw11))
    };

    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    #pragma unroll
    for (uint32_t q = 0u; q < 2u; q++) {
        const float *b0_4 = b0_8 + q * 4u;
        const float *b1_4 = b1_8 + q * 4u;
        HVX_Vector p0_0 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[0] * sv0a), qsa_m_vsplat_f32(b0_4[0] * sv0b));
        HVX_Vector p0_1 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[1] * sv0a), qsa_m_vsplat_f32(b0_4[1] * sv0b));
        HVX_Vector p0_2 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[2] * sv0a), qsa_m_vsplat_f32(b0_4[2] * sv0b));
        HVX_Vector p0_3 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[3] * sv0a), qsa_m_vsplat_f32(b0_4[3] * sv0b));
        HVX_Vector p1_0 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[0] * sv1a), qsa_m_vsplat_f32(b1_4[0] * sv1b));
        HVX_Vector p1_1 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[1] * sv1a), qsa_m_vsplat_f32(b1_4[1] * sv1b));
        HVX_Vector p1_2 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[2] * sv1a), qsa_m_vsplat_f32(b1_4[2] * sv1b));
        HVX_Vector p1_3 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[3] * sv1a), qsa_m_vsplat_f32(b1_4[3] * sv1b));
        HVX_Vector *a0 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 0u) * 256u + half_off);
        HVX_Vector *a1 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 1u) * 256u + half_off);
        HVX_Vector *a2 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 2u) * 256u + half_off);
        HVX_Vector *a3 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 3u) * 256u + half_off);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            HVX_Vector u0 = vf0[k], u1 = vf1[k];
            a0[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a0[k], u0, p0_0), u1, p1_0);
            a1[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a1[k], u0, p0_1), u1, p1_1);
            a2[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a2[k], u0, p0_2), u1, p1_2);
            a3[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a3[k], u0, p0_3), u1, p1_3);
        }
    }
}

/* 2-Cell Fused 4-Q-Head Dealt INT8_SYM PV (general alpha != 1.0f, 0 spills, 0 v79 hazards!) */
static __attribute__((noinline)) void qsa_m_pv_4h_dealt_i8_2c_gen(
    const int8_t *v0_128, float sv0a, float sv0b,
    const int8_t *v1_128, float sv1a, float sv1b,
    const float *a_4, const float *b0_4, const float *b1_4,
    float *acc_h0, float *acc_h1, float *acc_h2, float *acc_h3) {
    HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(*((const qsa_m_hvx_u_t *)v0_128));
    HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
    HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
    HVX_Vector vf0[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
    };
    HVX_VectorPair vh1  = Q6_Wh_vsxt_Vb(*((const qsa_m_hvx_u_t *)v1_128));
    HVX_VectorPair vw10 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh1));
    HVX_VectorPair vw11 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh1));
    HVX_Vector vf1[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw10)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw10)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw11)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw11))
    };

    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_Vector va0 = qsa_m_vsplat_f32(a_4[0]), va1 = qsa_m_vsplat_f32(a_4[1]);
    HVX_Vector va2 = qsa_m_vsplat_f32(a_4[2]), va3 = qsa_m_vsplat_f32(a_4[3]);
    HVX_Vector p0_0 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[0] * sv0a), qsa_m_vsplat_f32(b0_4[0] * sv0b));
    HVX_Vector p0_1 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[1] * sv0a), qsa_m_vsplat_f32(b0_4[1] * sv0b));
    HVX_Vector p0_2 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[2] * sv0a), qsa_m_vsplat_f32(b0_4[2] * sv0b));
    HVX_Vector p0_3 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[3] * sv0a), qsa_m_vsplat_f32(b0_4[3] * sv0b));
    HVX_Vector p1_0 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[0] * sv1a), qsa_m_vsplat_f32(b1_4[0] * sv1b));
    HVX_Vector p1_1 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[1] * sv1a), qsa_m_vsplat_f32(b1_4[1] * sv1b));
    HVX_Vector p1_2 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[2] * sv1a), qsa_m_vsplat_f32(b1_4[2] * sv1b));
    HVX_Vector p1_3 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b1_4[3] * sv1a), qsa_m_vsplat_f32(b1_4[3] * sv1b));

    HVX_Vector *a0 = (HVX_Vector *)acc_h0, *a1 = (HVX_Vector *)acc_h1;
    HVX_Vector *a2 = (HVX_Vector *)acc_h2, *a3 = (HVX_Vector *)acc_h3;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        HVX_Vector u0 = vf0[k], u1 = vf1[k];
        a0[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a0[k], va0), u0, p0_0), u1, p1_0);
        a1[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a1[k], va1), u0, p0_1), u1, p1_1);
        a2[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a2[k], va2), u0, p0_2), u1, p1_2);
        a3[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a3[k], va3), u0, p0_3), u1, p1_3);
    }
}

/* 2-Cell Fused 8-Q-Head Dealt K8V4_G64 half-leaf (128 elems across ALL 8 heads, 0 spills!) */
static __attribute__((noinline)) void qsa_m_pv_8h_dealt_v4_2c_half_a1(
    HVX_Vector b0, HVX_Vector b1, HVX_Vector v_sv0, HVX_Vector v_sv1,
    const float *b0_8, const float *b1_8, float *acc_base, size_t half_off) {
    HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(b0);
    HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
    HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
    HVX_Vector vf0[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
    };
    HVX_VectorPair vh1  = Q6_Wh_vsxt_Vb(b1);
    HVX_VectorPair vw10 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh1));
    HVX_VectorPair vw11 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh1));
    HVX_Vector vf1[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw10)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw10)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw11)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw11))
    };
    #pragma unroll
    for (uint32_t q = 0u; q < 2u; q++) {
        const float *b0_4 = b0_8 + q * 4u;
        const float *b1_4 = b1_8 + q * 4u;
        HVX_Vector p0_0 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[0]));
        HVX_Vector p0_1 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[1]));
        HVX_Vector p0_2 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[2]));
        HVX_Vector p0_3 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[3]));
        HVX_Vector p1_0 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[0]));
        HVX_Vector p1_1 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[1]));
        HVX_Vector p1_2 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[2]));
        HVX_Vector p1_3 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[3]));
        HVX_Vector *a0 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 0u) * 256u + half_off);
        HVX_Vector *a1 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 1u) * 256u + half_off);
        HVX_Vector *a2 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 2u) * 256u + half_off);
        HVX_Vector *a3 = (HVX_Vector *)(acc_base + (size_t)(q * 4u + 3u) * 256u + half_off);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            HVX_Vector u0 = vf0[k], u1 = vf1[k];
            a0[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a0[k], u0, p0_0), u1, p1_0);
            a1[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a1[k], u0, p0_1), u1, p1_1);
            a2[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a2[k], u0, p0_2), u1, p1_2);
            a3[k] = qsa_m_vfma_sf(qsa_m_vfma_sf(a3[k], u0, p0_3), u1, p1_3);
        }
    }
}

/* 2-Cell Fused 8-Q-Head Dealt K8V4_G64 PV (unpacks v0/v1 nibbles ONCE across ALL 8 heads!) */
static __attribute__((noinline)) void qsa_m_pv_8h_dealt_v4_2c_a1(
    const uint8_t *v0_128, const float *svh0,
    const uint8_t *v1_128, const float *svh1,
    const float *b0_8, const float *b1_8,
    float *acc_base) {
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0Fu);
    HVX_Vector vp0 = *((const qsa_m_hvx_u_t *)v0_128);
    HVX_Vector vp1 = *((const qsa_m_hvx_u_t *)v1_128);
    HVX_Vector q0e = Q6_V_vand_VV(vp0, v_0f);
    HVX_Vector q0o = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_0f);
    HVX_Vector q1e = Q6_V_vand_VV(vp1, v_0f);
    HVX_Vector q1o = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 4), v_0f);
    HVX_Vector b0e = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0e, q0e), v_0f);
    HVX_Vector b0o = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0o, q0o), v_0f);
    HVX_Vector b1e = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q1e, q1e), v_0f);
    HVX_Vector b1o = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q1o, q1o), v_0f);

    HVX_VectorPred q8  = Q6_Q_vsetq_R(32);
    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_VectorPred q24 = Q6_Q_vsetq_R(96);
    HVX_Vector v_sv0 = Q6_V_vmux_QVV(q16,
        Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(svh0[0]), qsa_m_vsplat_f32(svh0[1])),
        Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(svh0[2]), qsa_m_vsplat_f32(svh0[3])));
    HVX_Vector v_sv1 = Q6_V_vmux_QVV(q16,
        Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(svh1[0]), qsa_m_vsplat_f32(svh1[1])),
        Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(svh1[2]), qsa_m_vsplat_f32(svh1[3])));

    qsa_m_pv_8h_dealt_v4_2c_half_a1(b0e, b1e, v_sv0, v_sv1, b0_8, b1_8, acc_base,   0u);
    qsa_m_pv_8h_dealt_v4_2c_half_a1(b0o, b1o, v_sv0, v_sv1, b0_8, b1_8, acc_base, 128u);
}

/* 2-Cell Fused 4-Q-Head Dealt K8V4_G64 PV (general alpha != 1.0f, 0 spills, 0 v79 hazards!) */
static __attribute__((noinline)) void qsa_m_pv_4h_dealt_v4_2c_gen(
    const uint8_t *v0_128, const float *svh0,
    const uint8_t *v1_128, const float *svh1,
    const float *a_4, const float *b0_4, const float *b1_4,
    float *acc_h0, float *acc_h1, float *acc_h2, float *acc_h3) {
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0Fu);
    HVX_Vector vp0 = *((const qsa_m_hvx_u_t *)v0_128);
    HVX_Vector vp1 = *((const qsa_m_hvx_u_t *)v1_128);
    HVX_Vector q0e = Q6_V_vand_VV(vp0, v_0f);
    HVX_Vector q0o = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_0f);
    HVX_Vector q1e = Q6_V_vand_VV(vp1, v_0f);
    HVX_Vector q1o = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 4), v_0f);
    HVX_Vector b0_hlf[2] = { Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0e, q0e), v_0f),
                             Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0o, q0o), v_0f) };
    HVX_Vector b1_hlf[2] = { Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q1e, q1e), v_0f),
                             Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q1o, q1o), v_0f) };

    HVX_VectorPred q8  = Q6_Q_vsetq_R(32);
    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_VectorPred q24 = Q6_Q_vsetq_R(96);
    HVX_Vector v_sv0 = Q6_V_vmux_QVV(q16,
        Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(svh0[0]), qsa_m_vsplat_f32(svh0[1])),
        Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(svh0[2]), qsa_m_vsplat_f32(svh0[3])));
    HVX_Vector v_sv1 = Q6_V_vmux_QVV(q16,
        Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(svh1[0]), qsa_m_vsplat_f32(svh1[1])),
        Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(svh1[2]), qsa_m_vsplat_f32(svh1[3])));

    HVX_Vector va0 = qsa_m_vsplat_f32(a_4[0]), va1 = qsa_m_vsplat_f32(a_4[1]);
    HVX_Vector va2 = qsa_m_vsplat_f32(a_4[2]), va3 = qsa_m_vsplat_f32(a_4[3]);
    HVX_Vector p0_0 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[0]));
    HVX_Vector p0_1 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[1]));
    HVX_Vector p0_2 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[2]));
    HVX_Vector p0_3 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[3]));
    HVX_Vector p1_0 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[0]));
    HVX_Vector p1_1 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[1]));
    HVX_Vector p1_2 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[2]));
    HVX_Vector p1_3 = qsa_m_vmpy_sf(v_sv1, qsa_m_vsplat_f32(b1_4[3]));

    HVX_Vector *a0 = (HVX_Vector *)acc_h0, *a1 = (HVX_Vector *)acc_h1;
    HVX_Vector *a2 = (HVX_Vector *)acc_h2, *a3 = (HVX_Vector *)acc_h3;
    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
        HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(b0_hlf[hi]);
        HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
        HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
        HVX_Vector vf0[4] = {
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
        };
        HVX_VectorPair vh1  = Q6_Wh_vsxt_Vb(b1_hlf[hi]);
        HVX_VectorPair vw10 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh1));
        HVX_VectorPair vw11 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh1));
        HVX_Vector vf1[4] = {
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw10)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw10)),
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw11)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw11))
        };
        const int base = hi * 4;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            HVX_Vector u0 = vf0[k], u1 = vf1[k];
            a0[base + k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a0[base + k], va0), u0, p0_0), u1, p1_0);
            a1[base + k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a1[base + k], va1), u0, p0_1), u1, p1_1);
            a2[base + k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a2[base + k], va2), u0, p0_2), u1, p1_2);
            a3[base + k] = qsa_m_vfma_sf(qsa_m_vfma_sf(qsa_m_vmpy_sf(a3[base + k], va3), u0, p0_3), u1, p1_3);
        }
    }
}

/* 1-Cell 4-Q-Head Dealt PV (branchless a1/gen pairs for tail cell, 0 spills, 0 #34016!) */
static __attribute__((noinline)) void qsa_m_pv_4h_dealt_i8_1c_gen(
    const int8_t *v0_128, float sv0a, float sv0b,
    const float *a_4, const float *b0_4,
    float *acc_h0, float *acc_h1, float *acc_h2, float *acc_h3) {
    HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(*((const qsa_m_hvx_u_t *)v0_128));
    HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
    HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
    HVX_Vector vf0[4] = {
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
        Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
    };
    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_Vector va0 = qsa_m_vsplat_f32(a_4[0]), va1 = qsa_m_vsplat_f32(a_4[1]);
    HVX_Vector va2 = qsa_m_vsplat_f32(a_4[2]), va3 = qsa_m_vsplat_f32(a_4[3]);
    HVX_Vector p0_0 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[0] * sv0a), qsa_m_vsplat_f32(b0_4[0] * sv0b));
    HVX_Vector p0_1 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[1] * sv0a), qsa_m_vsplat_f32(b0_4[1] * sv0b));
    HVX_Vector p0_2 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[2] * sv0a), qsa_m_vsplat_f32(b0_4[2] * sv0b));
    HVX_Vector p0_3 = Q6_V_vmux_QVV(q16, qsa_m_vsplat_f32(b0_4[3] * sv0a), qsa_m_vsplat_f32(b0_4[3] * sv0b));
    HVX_Vector *a0 = (HVX_Vector *)acc_h0, *a1 = (HVX_Vector *)acc_h1;
    HVX_Vector *a2 = (HVX_Vector *)acc_h2, *a3 = (HVX_Vector *)acc_h3;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        HVX_Vector u0 = vf0[k];
        a0[k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a0[k], va0), u0, p0_0);
        a1[k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a1[k], va1), u0, p0_1);
        a2[k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a2[k], va2), u0, p0_2);
        a3[k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a3[k], va3), u0, p0_3);
    }
}

static __attribute__((noinline)) void qsa_m_pv_4h_dealt_v4_1c_gen(
    const uint8_t *v0_128, const float *svh0,
    const float *a_4, const float *b0_4,
    float *acc_h0, float *acc_h1, float *acc_h2, float *acc_h3) {
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0Fu);
    HVX_Vector vp0 = *((const qsa_m_hvx_u_t *)v0_128);
    HVX_Vector q0e = Q6_V_vand_VV(vp0, v_0f);
    HVX_Vector q0o = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_0f);
    HVX_Vector b0_hlf[2] = { Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0e, q0e), v_0f),
                             Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q0o, q0o), v_0f) };
    HVX_VectorPred q8 = Q6_Q_vsetq_R(32), q16 = Q6_Q_vsetq_R(64), q24 = Q6_Q_vsetq_R(96);
    HVX_Vector v_sv0 = Q6_V_vmux_QVV(q16,
        Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(svh0[0]), qsa_m_vsplat_f32(svh0[1])),
        Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(svh0[2]), qsa_m_vsplat_f32(svh0[3])));
    HVX_Vector va0 = qsa_m_vsplat_f32(a_4[0]), va1 = qsa_m_vsplat_f32(a_4[1]);
    HVX_Vector va2 = qsa_m_vsplat_f32(a_4[2]), va3 = qsa_m_vsplat_f32(a_4[3]);
    HVX_Vector p0_0 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[0]));
    HVX_Vector p0_1 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[1]));
    HVX_Vector p0_2 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[2]));
    HVX_Vector p0_3 = qsa_m_vmpy_sf(v_sv0, qsa_m_vsplat_f32(b0_4[3]));
    HVX_Vector *a0 = (HVX_Vector *)acc_h0, *a1 = (HVX_Vector *)acc_h1;
    HVX_Vector *a2 = (HVX_Vector *)acc_h2, *a3 = (HVX_Vector *)acc_h3;
    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
        HVX_VectorPair vh0  = Q6_Wh_vsxt_Vb(b0_hlf[hi]);
        HVX_VectorPair vw00 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(vh0));
        HVX_VectorPair vw01 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(vh0));
        HVX_Vector vf0[4] = {
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw00)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw00)),
            Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01))
        };
        const int base = hi * 4;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            HVX_Vector u0 = vf0[k];
            a0[base + k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a0[base + k], va0), u0, p0_0);
            a1[base + k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a1[base + k], va1), u0, p0_1);
            a2[base + k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a2[base + k], va2), u0, p0_2);
            a3[base + k] = qsa_m_vfma_sf(qsa_m_vmpy_sf(a3[base + k], va3), u0, p0_3);
        }
    }
}

/* Exact inverse un-deal of 8 dealt FP32 vectors -> sequential [0..255] ONCE at slice end! */
static __attribute__((noinline, unused)) void qsa_m_undeal_i8_256_inplace(float *acc_256) {
    HVX_Vector *a = (HVX_Vector *)acc_256;
    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
        const int b = hi * 4;
        HVX_VectorPair p0 = Q6_W_vshuff_VVR(a[b + 2], a[b + 0], -4);
        HVX_VectorPair p1 = Q6_W_vshuff_VVR(a[b + 3], a[b + 1], -4);
        HVX_VectorPair o0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -8);
        HVX_VectorPair o1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -8);
        a[b + 0] = Q6_V_lo_W(o0);
        a[b + 1] = Q6_V_hi_W(o0);
        a[b + 2] = Q6_V_lo_W(o1);
        a[b + 3] = Q6_V_hi_W(o1);
    }
}

/* Exact inverse un-deal of K8V4 dealt FP32 accumulators + branchless factored l_k8v4 * v_center! */
static __attribute__((noinline)) void qsa_m_undeal_v4_add_vc_leaf(
    float *acc_256, const float *v_center_256, float l_k8v4) {
    HVX_Vector *a = (HVX_Vector *)acc_256;
    HVX_VectorPair pe0 = Q6_W_vshuff_VVR(a[2], a[0], -4);
    HVX_VectorPair pe1 = Q6_W_vshuff_VVR(a[3], a[1], -4);
    HVX_VectorPair oe0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pe1), Q6_V_lo_W(pe0), -8);
    HVX_VectorPair oe1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pe1), Q6_V_hi_W(pe0), -8);

    HVX_VectorPair po0 = Q6_W_vshuff_VVR(a[6], a[4], -4);
    HVX_VectorPair po1 = Q6_W_vshuff_VVR(a[7], a[5], -4);
    HVX_VectorPair oo0 = Q6_W_vshuff_VVR(Q6_V_lo_W(po1), Q6_V_lo_W(po0), -8);
    HVX_VectorPair oo1 = Q6_W_vshuff_VVR(Q6_V_hi_W(po1), Q6_V_hi_W(po0), -8);

    HVX_VectorPair f0 = Q6_W_vshuff_VVR(Q6_V_lo_W(oo0), Q6_V_lo_W(oe0), -4);
    HVX_VectorPair f1 = Q6_W_vshuff_VVR(Q6_V_hi_W(oo0), Q6_V_hi_W(oe0), -4);
    HVX_VectorPair f2 = Q6_W_vshuff_VVR(Q6_V_lo_W(oo1), Q6_V_lo_W(oe1), -4);
    HVX_VectorPair f3 = Q6_W_vshuff_VVR(Q6_V_hi_W(oo1), Q6_V_hi_W(oe1), -4);
    HVX_Vector vl = qsa_m_vsplat_f32(l_k8v4);
    HVX_Vector out[8] = {
        Q6_V_lo_W(f0), Q6_V_hi_W(f0), Q6_V_lo_W(f1), Q6_V_hi_W(f1),
        Q6_V_lo_W(f2), Q6_V_hi_W(f2), Q6_V_lo_W(f3), Q6_V_hi_W(f3)
    };
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        a[k] = qsa_m_vfma_sf(out[k], *((const qsa_m_hvx_u_t *)(v_center_256 + (size_t)k * 32u)), vl);
    }
}

static __attribute__((noinline, unused)) void qsa_m_undeal_v4_256_inplace(
    float *acc_256, const float *v_center_256, float l_k8v4) {
    qsa_m_undeal_v4_add_vc_leaf(acc_256, v_center_256 ? v_center_256 : qsa_m_zero_256,
                                v_center_256 ? l_k8v4 : 0.0f);
}

/* Public 1-cell zero-dequant Q8_0 QK + 4-Q-Head Dealt HVX_VectorPair PV step!
 * ml_buf must be >= 512 B (128B aligned):
 *   [0..31]  = m_old[0..7], l_old[8..15]
 *   [32..63] = scratch s_in32 (128 B)
 *   [64..95] = scratch ab_out32 (128 B)
 *   [96..127]= l_k8v4_32 (128 B; caller zeroes at slice init) */
static __attribute__((noinline, unused)) void qsa_hvx_gqa8_dealt_step_1cell(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *k_i8, const float *k_sc_4,
    const void *v_raw, const float *v_sc_4, int is_v4,
    float *ml_buf_512b, float *acc_dealt_8x256) {
    float *s_scr  = ml_buf_512b + 32u;
    float *ab_scr = ml_buf_512b + 64u;
    float *lk_scr = ml_buf_512b + 96u;
    qsa_m_k8_vrmpy_score_8h_1cell_leaf(qq_8x256, qd_sc_32, k_i8, k_sc_4, s_scr);
    qsa_m_gqa8_sm_1cell_leaf(s_scr, ml_buf_512b, lk_scr, ab_scr);
    const float *a8 = ab_scr;
    const float *b8 = ab_scr + 8u;
    for (uint32_t q = 0u; q < 2u; q++) {
        const float *aq = a8 + q * 4u;
        const float *bq = b8 + q * 4u;
        float *ah0 = acc_dealt_8x256 + (size_t)(q * 4u + 0u) * 256u;
        float *ah1 = acc_dealt_8x256 + (size_t)(q * 4u + 1u) * 256u;
        float *ah2 = acc_dealt_8x256 + (size_t)(q * 4u + 2u) * 256u;
        float *ah3 = acc_dealt_8x256 + (size_t)(q * 4u + 3u) * 256u;
        if (is_v4) {
            qsa_m_pv_4h_dealt_v4_1c_gen((const uint8_t *)v_raw, v_sc_4, aq, bq, ah0, ah1, ah2, ah3);
        } else {
            const int8_t *vi8 = (const int8_t *)v_raw;
            qsa_m_pv_4h_dealt_i8_1c_gen(vi8 +   0u, v_sc_4[0], v_sc_4[1], aq, bq, ah0,        ah1,        ah2,        ah3);
            qsa_m_pv_4h_dealt_i8_1c_gen(vi8 + 128u, v_sc_4[2], v_sc_4[3], aq, bq, ah0 + 128u, ah1 + 128u, ah2 + 128u, ah3 + 128u);
        }
    }
}

/* Public 2-cell paired zero-dequant Q8_0 QK + 32-lane HVX softmax + 2-cell fused 8H Dealt PV! */
static __attribute__((noinline, unused)) void qsa_hvx_gqa8_dealt_step_2cell(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *k0_i8, const float *k0_sc_4, const void *v0_raw, const float *v0_sc_4,
    const int8_t *k1_i8, const float *k1_sc_4, const void *v1_raw, const float *v1_sc_4,
    int is_v4, float *ml_buf_512b, float *acc_dealt_8x256) {
    float *ab_scr = ml_buf_512b + 64u;
    float *lk_scr = ml_buf_512b + 96u;
    qsa_m_gqa8_qk_sm_2cell_leaf(qq_8x256, qd_sc_32, k0_i8, k0_sc_4, k1_i8, k1_sc_4,
                                ml_buf_512b, lk_scr, ab_scr);
    const float *a8  = ab_scr;
    const float *b08 = ab_scr + 8u;
    const float *b18 = ab_scr + 16u;
    const int all_a1 = (a8[0] == 1.0f && a8[1] == 1.0f && a8[2] == 1.0f && a8[3] == 1.0f &&
                        a8[4] == 1.0f && a8[5] == 1.0f && a8[6] == 1.0f && a8[7] == 1.0f) ? 1 : 0;
    if (all_a1) {
        int any_b = 0;
        for (uint32_t h = 0u; h < 8u; h++) {
            if (b08[h] != 0.0f || b18[h] != 0.0f) { any_b = 1; break; }
        }
        if (!any_b) return;
    }
    if (is_v4) {
        if (all_a1) {
            qsa_m_pv_8h_dealt_v4_2c_a1((const uint8_t *)v0_raw, v0_sc_4,
                                       (const uint8_t *)v1_raw, v1_sc_4,
                                       b08, b18, acc_dealt_8x256);
        } else {
            for (uint32_t q = 0u; q < 2u; q++) {
                qsa_m_pv_4h_dealt_v4_2c_gen((const uint8_t *)v0_raw, v0_sc_4,
                                            (const uint8_t *)v1_raw, v1_sc_4,
                                            a8 + q * 4u, b08 + q * 4u, b18 + q * 4u,
                                            acc_dealt_8x256 + (size_t)(q * 4u + 0u) * 256u,
                                            acc_dealt_8x256 + (size_t)(q * 4u + 1u) * 256u,
                                            acc_dealt_8x256 + (size_t)(q * 4u + 2u) * 256u,
                                            acc_dealt_8x256 + (size_t)(q * 4u + 3u) * 256u);
            }
        }
    } else {
        const int8_t *v0i = (const int8_t *)v0_raw;
        const int8_t *v1i = (const int8_t *)v1_raw;
        if (all_a1) {
            qsa_m_pv_8h_dealt_i8_2c_a1(v0i +   0u, v0_sc_4[0], v0_sc_4[1],
                                       v1i +   0u, v1_sc_4[0], v1_sc_4[1],
                                       b08, b18, acc_dealt_8x256, 0u);
            qsa_m_pv_8h_dealt_i8_2c_a1(v0i + 128u, v0_sc_4[2], v0_sc_4[3],
                                       v1i + 128u, v1_sc_4[2], v1_sc_4[3],
                                       b08, b18, acc_dealt_8x256, 128u);
        } else {
            for (uint32_t q = 0u; q < 2u; q++) {
                float *ah0 = acc_dealt_8x256 + (size_t)(q * 4u + 0u) * 256u;
                float *ah1 = acc_dealt_8x256 + (size_t)(q * 4u + 1u) * 256u;
                float *ah2 = acc_dealt_8x256 + (size_t)(q * 4u + 2u) * 256u;
                float *ah3 = acc_dealt_8x256 + (size_t)(q * 4u + 3u) * 256u;
                qsa_m_pv_4h_dealt_i8_2c_gen(v0i +   0u, v0_sc_4[0], v0_sc_4[1],
                                            v1i +   0u, v1_sc_4[0], v1_sc_4[1],
                                            a8 + q * 4u, b08 + q * 4u, b18 + q * 4u,
                                            ah0, ah1, ah2, ah3);
                qsa_m_pv_4h_dealt_i8_2c_gen(v0i + 128u, v0_sc_4[2], v0_sc_4[3],
                                            v1i + 128u, v1_sc_4[2], v1_sc_4[3],
                                            a8 + q * 4u, b08 + q * 4u, b18 + q * 4u,
                                            ah0 + 128u, ah1 + 128u, ah2 + 128u, ah3 + 128u);
            }
        }
    }
}

/* =========================================================================
 * K2: 5->1 Fused RMS_NORM + MUL + ROPE + POST_SCALE + HADAMARD + KV_STORE
 *   - 0 libm sqrtf(), 0 scalar divides, 0 HVX stack spills, 0 #34016 risks!
 *   - Pure HVX rsqrt + 4-group vectorized NR reciprocal + exact #33166 +/-0.5f round!
 *   - Exact BUG-6 IEEE-754 non-finite (NaN/Inf) detector!
 * ========================================================================= */

static inline void qsa_m_fwht64_reg_pair(HVX_Vector *v0_io, HVX_Vector *v1_io) {
    HVX_Vector a = *v0_io;
    HVX_Vector b = *v1_io;
    #pragma unroll
    for (int st = 0; st < 6; st++) {
        HVX_VectorPair d = Q6_W_vdeal_VVR(b, a, -4);
        HVX_Vector lo = Q6_V_lo_W(d);
        HVX_Vector hi = Q6_V_hi_W(d);
        a = qsa_m_vadd_sf(lo, hi);
        b = qsa_m_vsub_sf(lo, hi);
    }
    const HVX_Vector v_inv8 = Q6_V_vsplat_R(0x3E000000); /* 0.125f */
    *v0_io = qsa_m_vmpy_sf(a, v_inv8);
    *v1_io = qsa_m_vmpy_sf(b, v_inv8);
}

static inline HVX_Vector qsa_m_quant_i8_g64_half_v(HVX_Vector x0, HVX_Vector x1, HVX_Vector v_inv) {
    const HVX_Vector v_sign = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_half = Q6_V_vsplat_R(0x3F000000); /* 0.5f */
    const HVX_Vector v_p127 = Q6_V_vsplat_R(127);
    const HVX_Vector v_m127 = Q6_V_vsplat_R(-127);
    HVX_Vector y0 = qsa_m_vmpy_sf(x0, v_inv);
    HVX_Vector y1 = qsa_m_vmpy_sf(x1, v_inv);
    HVX_Vector r0 = qsa_m_vadd_sf(y0, Q6_V_vor_VV(Q6_V_vand_VV(y0, v_sign), v_half));
    HVX_Vector r1 = qsa_m_vadd_sf(y1, Q6_V_vor_VV(Q6_V_vand_VV(y1, v_sign), v_half));
    HVX_Vector q0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(r0), v_m127), v_p127);
    HVX_Vector q1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(r1), v_m127), v_p127);
    return Q6_Vh_vpack_VwVw_sat(q1, q0);
}

/* Pure-HVX 4-group FP16 scale encode + 4-lane NR reciprocal (always_inline, ~20 pkts, 0 calls, 0 spills!) */
static inline __attribute__((always_inline)) void qsa_m_4g_scales_and_invs(
    HVX_Vector am0, HVX_Vector am1, HVX_Vector am2, HVX_Vector am3,
    float div_factor, uint16_t *sd_f16_4,
    HVX_Vector *inv0, HVX_Vector *inv1, HVX_Vector *inv2, HVX_Vector *inv3) {
    const HVX_Vector v_one_hf = Q6_V_vsplat_R((int32_t)0x3C003C00u);
    HVX_VectorPred q8 = Q6_Q_vsetq_R(32), q16 = Q6_Q_vsetq_R(64), q24 = Q6_Q_vsetq_R(96);
    HVX_Vector v_am = Q6_V_vmux_QVV(q16, Q6_V_vmux_QVV(q8, am0, am1), Q6_V_vmux_QVV(q24, am2, am3));
    HVX_Vector v_sc = qsa_m_vmpy_sf(v_am, qsa_m_vsplat_f32(div_factor));
    /* Single HVX IEEE-RNE FP32->FP16 convert: lane k sits at halfword 2*k (byte offset 4*k)! */
    HVX_Vector v_hf = Q6_Vhf_vcvt_VsfVsf(v_sc, v_sc);
    sd_f16_4[0] = (uint16_t)(uint32_t)Q6_R_vextract_VR(v_hf,  0);
    sd_f16_4[1] = (uint16_t)(uint32_t)Q6_R_vextract_VR(v_hf, 32);
    sd_f16_4[2] = (uint16_t)(uint32_t)Q6_R_vextract_VR(v_hf, 64);
    sd_f16_4[3] = (uint16_t)(uint32_t)Q6_R_vextract_VR(v_hf, 96);
    /* Widen FP16-rounded scales back to FP32 in 2 HVX ops -> single 3-NR reciprocal! */
    HVX_Vector v_sc_q = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(v_hf, v_one_hf)));
    HVX_Vector v_inv  = qsa_m_vrcp_pos_sf(v_sc_q);
    *inv0 = Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv,  0));
    *inv1 = Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv, 32));
    *inv2 = Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv, 64));
    *inv3 = Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv, 96));
}

/* Branchless HVX non-finite check on 256 floats (0 live qf32, 0 spills, 100% BUG-6 exact!). */
static __attribute__((noinline)) int qsa_m_hvx_has_nonfinite_256(const float *x_256) {
    const HVX_Vector v_exp_m = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_zero  = Q6_V_vzero();
    HVX_Vector v_bad = v_zero;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        HVX_Vector v = *((const qsa_m_hvx_u_t *)(x_256 + (size_t)i * 32u));
        HVX_VectorPred q_nf = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v, v_exp_m), v_exp_m);
        v_bad = Q6_V_vor_VV(v_bad, Q6_V_vmux_QVV(q_nf, v_exp_m, v_zero));
    }
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 64));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 32));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 16));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad,  8));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad,  4));
    return (Q6_R_vextract_VR(v_bad, 0) != 0) ? 1 : 0;
}

/* Branchless HVX non-finite check on 32 floats (for rc_32 / rs_32; 0 qf32, 0 spills). */
static __attribute__((noinline)) int qsa_m_hvx_has_nonfinite_32(const float *x_32) {
    const HVX_Vector v_exp_m = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_zero  = Q6_V_vzero();
    HVX_Vector v = *((const qsa_m_hvx_u_t *)x_32);
    HVX_VectorPred q_nf = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v, v_exp_m), v_exp_m);
    HVX_Vector v_bad = Q6_V_vmux_QVV(q_nf, v_exp_m, v_zero);
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 64));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 32));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 16));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad,  8));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad,  4));
    return (Q6_R_vextract_VR(v_bad, 0) != 0) ? 1 : 0;
}

static inline int qsa_m_sd4_has_nonfinite(const uint16_t *sd4) {
    return (((sd4[0] & 0x7C00u) == 0x7C00u) || ((sd4[1] & 0x7C00u) == 0x7C00u) ||
            ((sd4[2] & 0x7C00u) == 0x7C00u) || ((sd4[3] & 0x7C00u) == 0x7C00u)) ? 1 : 0;
}

/* Branchless hot-path leaf: RMSNorm(+p1) + NeoX RoPE-64 + Direct K8 Quant & Store (+ optional F16 tail)!
 * Returns 1 iff v_mean is finite positive normal; ZERO branches inside .qf32 region, ZERO spills! */
static __attribute__((noinline)) int qsa_m_fused_k_norm_rope_k8_leaf(
    const float *k_src_256, const float *knw_256,
    const float *rc_32, const float *rs_32,
    float eps, float p1_add, float post_scale,
    int8_t *kd_i8_256, uint16_t *sd_f16_4, uint16_t *f16_tail_dst) {
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_p1    = qsa_m_vsplat_f32(p1_add);
    const HVX_Vector v_invd  = Q6_V_vsplat_R(0x3B800000); /* 1/256 */
    const HVX_Vector v_eps   = qsa_m_vsplat_f32(eps);
    const HVX_Vector v_ps    = qsa_m_vsplat_f32(post_scale);

    HVX_Vector x[8];
    HVX_Vector ss0 = Q6_V_vzero(), ss1 = Q6_V_vzero();
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        x[i]     = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)i * 32u));
        x[i + 1] = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)(i + 1) * 32u));
        ss0 = qsa_m_vfma_sf(ss0, x[i],     x[i]);
        ss1 = qsa_m_vfma_sf(ss1, x[i + 1], x[i + 1]);
    }
    HVX_Vector v_mean = qsa_m_vfma_sf(v_eps, qsa_m_hsum_sf(qsa_m_vadd_sf(ss0, ss1)), v_invd);
    const uint32_t mean_bits = (uint32_t)Q6_R_vextract_VR(v_mean, 0);
    HVX_Vector v_irms = qsa_m_vmpy_sf(qsa_m_vrsqrt_pos_sf(v_mean), v_ps);
    __asm__ volatile("" ::: "memory"); /* Prevent hoisting knw/mul valign loads into ss0/ss1 .qf32 phase */

    /* Apply RMSNorm * (w + p1_add) */
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        HVX_Vector w = qsa_m_vadd_sf(*((const qsa_m_hvx_u_t *)(knw_256 + (size_t)i * 32u)), v_p1);
        x[i] = qsa_m_vmpy_sf(qsa_m_vmpy_sf(x[i], v_irms), w);
    }

    /* NeoX RoPE-64 IN REGISTERS on (x[0], x[1]) */
    HVX_Vector vc = *((const qsa_m_hvx_u_t *)rc_32);
    HVX_Vector vs = *((const qsa_m_hvx_u_t *)rs_32);
    HVX_Vector y0 = qsa_m_vsub_sf(qsa_m_vmpy_sf(x[0], vc), qsa_m_vmpy_sf(x[1], vs));
    HVX_Vector y1 = qsa_m_vadd_sf(qsa_m_vmpy_sf(x[1], vc), qsa_m_vmpy_sf(x[0], vs));
    x[0] = y0; x[1] = y1;

    /* Write FP16 tail straight from registers (caller passes scratch if tail disabled -> 0 branches!) */
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        *((qsa_m_hvx_u_t *)(f16_tail_dst + (size_t)g * 64u)) =
            Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(x[2 * g], x[2 * g + 1]));
    }

    /* 4-way interleaved group-64 amax -> 1 HVX NR reciprocal -> direct K8 store! */
    HVX_Vector am0 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[0], v_abs_m), Q6_V_vand_VV(x[1], v_abs_m));
    HVX_Vector am1 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[2], v_abs_m), Q6_V_vand_VV(x[3], v_abs_m));
    HVX_Vector am2 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[4], v_abs_m), Q6_V_vand_VV(x[5], v_abs_m));
    HVX_Vector am3 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[6], v_abs_m), Q6_V_vand_VV(x[7], v_abs_m));
    qsa_m_hmax_4x_u32(&am0, &am1, &am2, &am3);

    HVX_Vector i0, i1, i2, i3;
    qsa_m_4g_scales_and_invs(am0, am1, am2, am3, 1.0f / 127.0f, sd_f16_4, &i0, &i1, &i2, &i3);
    HVX_Vector h0 = qsa_m_quant_i8_g64_half_v(x[0], x[1], i0);
    HVX_Vector h1 = qsa_m_quant_i8_g64_half_v(x[2], x[3], i1);
    HVX_Vector h2 = qsa_m_quant_i8_g64_half_v(x[4], x[5], i2);
    HVX_Vector h3 = qsa_m_quant_i8_g64_half_v(x[6], x[7], i3);
    *((qsa_m_hvx_u_t *)(kd_i8_256 +   0u)) = Q6_Vb_vpack_VhVh_sat(h1, h0);
    *((qsa_m_hvx_u_t *)(kd_i8_256 + 128u)) = Q6_Vb_vpack_VhVh_sat(h3, h2);
    return (mean_bits > 0x00800000u && mean_bits < 0x7F800000u) ? 1 : 0;
}

/* Branchless 5->1 leaf WITHOUT FWHT-64, storing full FP32 registers to k_f32_dst (0 FP16 truncation!). */
static __attribute__((noinline)) int qsa_m_fused_k_5to1_nohad_f32_leaf(
    const float *k_src_256, const float *knw_256, const float *mul_256,
    const float *rc_32, const float *rs_32,
    float eps, float p1_add, float post_scale,
    int8_t *kd_i8_256, uint16_t *sd_f16_4, uint16_t *f16_tail_dst, float *k_f32_dst) {
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_p1    = qsa_m_vsplat_f32(p1_add);
    const HVX_Vector v_invd  = Q6_V_vsplat_R(0x3B800000);
    const HVX_Vector v_eps   = qsa_m_vsplat_f32(eps);
    const HVX_Vector v_ps    = qsa_m_vsplat_f32(post_scale);

    HVX_Vector x[8];
    HVX_Vector ss0 = Q6_V_vzero(), ss1 = Q6_V_vzero();
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        x[i]     = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)i * 32u));
        x[i + 1] = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)(i + 1) * 32u));
        ss0 = qsa_m_vfma_sf(ss0, x[i],     x[i]);
        ss1 = qsa_m_vfma_sf(ss1, x[i + 1], x[i + 1]);
    }
    HVX_Vector v_mean = qsa_m_vfma_sf(v_eps, qsa_m_hsum_sf(qsa_m_vadd_sf(ss0, ss1)), v_invd);
    const uint32_t mean_bits = (uint32_t)Q6_R_vextract_VR(v_mean, 0);
    HVX_Vector v_irms = qsa_m_vmpy_sf(qsa_m_vrsqrt_pos_sf(v_mean), v_ps);
    __asm__ volatile("" ::: "memory"); /* Prevent hoisting knw/mul valign loads into ss0/ss1 .qf32 phase */

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        HVX_Vector w  = qsa_m_vadd_sf(*((const qsa_m_hvx_u_t *)(knw_256 + (size_t)i * 32u)), v_p1);
        HVX_Vector mv = *((const qsa_m_hvx_u_t *)(mul_256 + (size_t)i * 32u));
        x[i] = qsa_m_vmpy_sf(qsa_m_vmpy_sf(qsa_m_vmpy_sf(x[i], v_irms), w), mv);
    }

    HVX_Vector vc = *((const qsa_m_hvx_u_t *)rc_32);
    HVX_Vector vs = *((const qsa_m_hvx_u_t *)rs_32);
    HVX_Vector y0 = qsa_m_vsub_sf(qsa_m_vmpy_sf(x[0], vc), qsa_m_vmpy_sf(x[1], vs));
    HVX_Vector y1 = qsa_m_vadd_sf(qsa_m_vmpy_sf(x[1], vc), qsa_m_vmpy_sf(x[0], vs));
    x[0] = y0; x[1] = y1;

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        *((qsa_m_hvx_u_t *)(k_f32_dst + (size_t)i * 32u)) = x[i];
    }
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        *((qsa_m_hvx_u_t *)(f16_tail_dst + (size_t)g * 64u)) =
            Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(x[2 * g], x[2 * g + 1]));
    }
    HVX_Vector am0 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[0], v_abs_m), Q6_V_vand_VV(x[1], v_abs_m));
    HVX_Vector am1 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[2], v_abs_m), Q6_V_vand_VV(x[3], v_abs_m));
    HVX_Vector am2 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[4], v_abs_m), Q6_V_vand_VV(x[5], v_abs_m));
    HVX_Vector am3 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[6], v_abs_m), Q6_V_vand_VV(x[7], v_abs_m));
    qsa_m_hmax_4x_u32(&am0, &am1, &am2, &am3);

    HVX_Vector i0, i1, i2, i3;
    qsa_m_4g_scales_and_invs(am0, am1, am2, am3, 1.0f / 127.0f, sd_f16_4, &i0, &i1, &i2, &i3);
    HVX_Vector h0 = qsa_m_quant_i8_g64_half_v(x[0], x[1], i0);
    HVX_Vector h1 = qsa_m_quant_i8_g64_half_v(x[2], x[3], i1);
    HVX_Vector h2 = qsa_m_quant_i8_g64_half_v(x[4], x[5], i2);
    HVX_Vector h3 = qsa_m_quant_i8_g64_half_v(x[6], x[7], i3);
    *((qsa_m_hvx_u_t *)(kd_i8_256 +   0u)) = Q6_Vb_vpack_VhVh_sat(h1, h0);
    *((qsa_m_hvx_u_t *)(kd_i8_256 + 128u)) = Q6_Vb_vpack_VhVh_sat(h3, h2);
    return (mean_bits > 0x00800000u && mean_bits < 0x7F800000u) ? 1 : 0;
}

/* Branchless full 5->1 leaf: RMSNorm(+p1) + MUL + RoPE + POST_SCALE + FWHT-64 + F32/F16/K8 store! */
static __attribute__((noinline)) int qsa_m_fused_k_5to1_hadamard_leaf(
    const float *k_src_256, const float *knw_256, const float *mul_256,
    const float *rc_32, const float *rs_32,
    float eps, float p1_add, float post_scale,
    int8_t *kd_i8_256, uint16_t *sd_f16_4, uint16_t *f16_tail_dst, float *k_f32_dst) {
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_p1    = qsa_m_vsplat_f32(p1_add);
    const HVX_Vector v_invd  = Q6_V_vsplat_R(0x3B800000);
    const HVX_Vector v_eps   = qsa_m_vsplat_f32(eps);
    const HVX_Vector v_ps    = qsa_m_vsplat_f32(post_scale);

    HVX_Vector x[8];
    HVX_Vector ss0 = Q6_V_vzero(), ss1 = Q6_V_vzero();
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        x[i]     = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)i * 32u));
        x[i + 1] = *((const qsa_m_hvx_u_t *)(k_src_256 + (size_t)(i + 1) * 32u));
        ss0 = qsa_m_vfma_sf(ss0, x[i],     x[i]);
        ss1 = qsa_m_vfma_sf(ss1, x[i + 1], x[i + 1]);
    }
    HVX_Vector v_mean = qsa_m_vfma_sf(v_eps, qsa_m_hsum_sf(qsa_m_vadd_sf(ss0, ss1)), v_invd);
    const uint32_t mean_bits = (uint32_t)Q6_R_vextract_VR(v_mean, 0);
    HVX_Vector v_irms = qsa_m_vmpy_sf(qsa_m_vrsqrt_pos_sf(v_mean), v_ps);
    __asm__ volatile("" ::: "memory"); /* Prevent hoisting knw/mul valign loads into ss0/ss1 .qf32 phase */

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        HVX_Vector w  = qsa_m_vadd_sf(*((const qsa_m_hvx_u_t *)(knw_256 + (size_t)i * 32u)), v_p1);
        HVX_Vector mv = *((const qsa_m_hvx_u_t *)(mul_256 + (size_t)i * 32u));
        x[i] = qsa_m_vmpy_sf(qsa_m_vmpy_sf(qsa_m_vmpy_sf(x[i], v_irms), w), mv);
    }

    HVX_Vector vc = *((const qsa_m_hvx_u_t *)rc_32);
    HVX_Vector vs = *((const qsa_m_hvx_u_t *)rs_32);
    HVX_Vector y0 = qsa_m_vsub_sf(qsa_m_vmpy_sf(x[0], vc), qsa_m_vmpy_sf(x[1], vs));
    HVX_Vector y1 = qsa_m_vadd_sf(qsa_m_vmpy_sf(x[1], vc), qsa_m_vmpy_sf(x[0], vs));
    x[0] = y0; x[1] = y1;

    #pragma unroll
    for (int g = 0; g < 4; g++) {
        qsa_m_fwht64_reg_pair(&x[2 * g], &x[2 * g + 1]);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        *((qsa_m_hvx_u_t *)(k_f32_dst + (size_t)i * 32u)) = x[i];
    }
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        *((qsa_m_hvx_u_t *)(f16_tail_dst + (size_t)g * 64u)) =
            Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(x[2 * g], x[2 * g + 1]));
    }
    HVX_Vector am0 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[0], v_abs_m), Q6_V_vand_VV(x[1], v_abs_m));
    HVX_Vector am1 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[2], v_abs_m), Q6_V_vand_VV(x[3], v_abs_m));
    HVX_Vector am2 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[4], v_abs_m), Q6_V_vand_VV(x[5], v_abs_m));
    HVX_Vector am3 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[6], v_abs_m), Q6_V_vand_VV(x[7], v_abs_m));
    qsa_m_hmax_4x_u32(&am0, &am1, &am2, &am3);

    HVX_Vector i0, i1, i2, i3;
    qsa_m_4g_scales_and_invs(am0, am1, am2, am3, 1.0f / 127.0f, sd_f16_4, &i0, &i1, &i2, &i3);
    HVX_Vector h0 = qsa_m_quant_i8_g64_half_v(x[0], x[1], i0);
    HVX_Vector h1 = qsa_m_quant_i8_g64_half_v(x[2], x[3], i1);
    HVX_Vector h2 = qsa_m_quant_i8_g64_half_v(x[4], x[5], i2);
    HVX_Vector h3 = qsa_m_quant_i8_g64_half_v(x[6], x[7], i3);
    *((qsa_m_hvx_u_t *)(kd_i8_256 +   0u)) = Q6_Vb_vpack_VhVh_sat(h1, h0);
    *((qsa_m_hvx_u_t *)(kd_i8_256 + 128u)) = Q6_Vb_vpack_VhVh_sat(h3, h2);
    return (mean_bits > 0x00800000u && mean_bits < 0x7F800000u) ? 1 : 0;
}

static __attribute__((noinline, unused)) int qsa_hvx_fused_k_5to1_256(
    const float *k_src_256, const float *knw_256,
    const float *mul_or_null, const float *rc_32, const float *rs_32,
    float eps, int plus_one, float post_scale, int do_hadamard,
    int8_t *kd_i8_256, uint16_t *sd_f16_4,
    uint16_t *f16_tail_or_null, float *k_f32_or_null) {
    if (!isfinite(eps) || eps < 0.0f || !isfinite(post_scale)) return 0;
    if (qsa_m_hvx_has_nonfinite_256(k_src_256)) return 0;
    if (qsa_m_hvx_has_nonfinite_256(knw_256)) return 0;
    if (mul_or_null != NULL && qsa_m_hvx_has_nonfinite_256(mul_or_null)) return 0;
    if (rc_32 != NULL && qsa_m_hvx_has_nonfinite_32(rc_32)) return 0;
    if (rs_32 != NULL && qsa_m_hvx_has_nonfinite_32(rs_32)) return 0;

    uint16_t dummy_f16[256] __attribute__((aligned(128)));
    uint16_t *tf_dst = f16_tail_or_null ? f16_tail_or_null : dummy_f16;
    const float p1_add = plus_one ? 1.0f : 0.0f;

    if (mul_or_null == NULL && !do_hadamard && k_f32_or_null == NULL &&
        rc_32 != NULL && rs_32 != NULL && kd_i8_256 != NULL && sd_f16_4 != NULL) {
        int ok = qsa_m_fused_k_norm_rope_k8_leaf(k_src_256, knw_256, rc_32, rs_32,
                                                 eps, p1_add, post_scale, kd_i8_256, sd_f16_4, tf_dst);
        if (!ok || qsa_m_sd4_has_nonfinite(sd_f16_4)) return 0;
        return 1;
    }

    float ones_mul[256] __attribute__((aligned(128)));
    float ones_rc[32]   __attribute__((aligned(128)));
    float tmp_f32[256]  __attribute__((aligned(128)));
    int8_t tmp_kd[256]  __attribute__((aligned(128)));
    uint16_t tmp_sd[4];
    uint16_t *sd_use = sd_f16_4 ? sd_f16_4 : tmp_sd;
    const float *mul_use = mul_or_null;
    if (!mul_use) {
        for (int i = 0; i < 256; i++) ones_mul[i] = 1.0f;
        mul_use = ones_mul;
    }
    const float *rc_use = rc_32, *rs_use = rs_32;
    if (!rc_use || !rs_use) {
        for (int i = 0; i < 32; i++) ones_rc[i] = 1.0f;
        rc_use = ones_rc; rs_use = qsa_m_zero_256;
    }
    int ok = 0;
    if (do_hadamard) {
        ok = qsa_m_fused_k_5to1_hadamard_leaf(k_src_256, knw_256, mul_use, rc_use, rs_use,
                                              eps, p1_add, post_scale,
                                              kd_i8_256 ? kd_i8_256 : tmp_kd,
                                              sd_use, tf_dst,
                                              k_f32_or_null ? k_f32_or_null : tmp_f32);
    } else {
        ok = qsa_m_fused_k_5to1_nohad_f32_leaf(k_src_256, knw_256, mul_use, rc_use, rs_use,
                                               eps, p1_add, post_scale,
                                               kd_i8_256 ? kd_i8_256 : tmp_kd,
                                               sd_use, tf_dst,
                                               k_f32_or_null ? k_f32_or_null : tmp_f32);
    }
    if (!ok || qsa_m_sd4_has_nonfinite(sd_use)) return 0;
    return 1;
}

/* Branchless V4 quant + store leaf (0 libm calls, 0 scalar divides, 0 spills, 0 #34016!) */
static __attribute__((noinline)) void qsa_m_fused_v4_store_256_leaf(
    const float *v_src_256, const float *vc_256,
    uint8_t *vd_128, uint16_t *sd_f16_4, uint16_t *f16_tail_dst) {
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_7p5   = Q6_V_vsplat_R(0x40F00000); /* 7.5f */
    const HVX_Vector v_0p5   = Q6_V_vsplat_R(0x3F000000); /* 0.5f */
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_15f   = Q6_V_vsplat_R(0x41700000); /* 15.0f */
    const HVX_Vector v_15i   = Q6_V_vsplat_R(15);
    const HVX_Vector v_0fb   = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_f0b   = Q6_V_vsplat_R((int32_t)0xF0F0F0F0u);

    HVX_Vector x[8], c[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        x[i] = *((const qsa_m_hvx_u_t *)(v_src_256 + (size_t)i * 32u));
        c[i] = qsa_m_vsub_sf(x[i], *((const qsa_m_hvx_u_t *)(vc_256 + (size_t)i * 32u)));
    }
    /* Store uncentered FP16 tail BEFORE quantization */
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        *((qsa_m_hvx_u_t *)(f16_tail_dst + (size_t)g * 64u)) =
            Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(x[2 * g], x[2 * g + 1]));
    }
    HVX_Vector am0 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(c[0], v_abs_m), Q6_V_vand_VV(c[1], v_abs_m));
    HVX_Vector am1 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(c[2], v_abs_m), Q6_V_vand_VV(c[3], v_abs_m));
    HVX_Vector am2 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(c[4], v_abs_m), Q6_V_vand_VV(c[5], v_abs_m));
    HVX_Vector am3 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(c[6], v_abs_m), Q6_V_vand_VV(c[7], v_abs_m));
    qsa_m_hmax_4x_u32(&am0, &am1, &am2, &am3);

    HVX_Vector iv[4];
    qsa_m_4g_scales_and_invs(am0, am1, am2, am3, 1.0f / 7.5f, sd_f16_4, &iv[0], &iv[1], &iv[2], &iv[3]);
    HVX_Vector hp[4];
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        HVX_Vector y0 = qsa_m_vfma_sf(v_7p5, c[2 * g],     iv[g]);
        HVX_Vector y1 = qsa_m_vfma_sf(v_7p5, c[2 * g + 1], iv[g]);
        y0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(y0, v_zero), y0, v_zero);
        y0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v_15f, y0),  y0, v_15f);
        y1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(y1, v_zero), y1, v_zero);
        y1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v_15f, y1),  y1, v_15f);
        HVX_Vector q0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(qsa_m_vadd_sf(y0, v_0p5)), v_zero), v_15i);
        HVX_Vector q1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_equals_Vsf(qsa_m_vadd_sf(y1, v_0p5)), v_zero), v_15i);
        hp[g] = Q6_Vh_vpack_VwVw_sat(q1, q0);
    }
    HVX_VectorPair dl = Q6_W_vdeal_VVR(Q6_Vb_vpack_VhVh_sat(hp[3], hp[2]),
                                       Q6_Vb_vpack_VhVh_sat(hp[1], hp[0]), -1);
    HVX_Vector lo_n = Q6_V_vand_VV(Q6_V_lo_W(dl), v_0fb);
    HVX_Vector hi_s = Q6_V_vand_VV(Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_V_hi_W(dl), v_0fb), 4), v_f0b);
    *((qsa_m_hvx_u_t *)vd_128) = Q6_V_vor_VV(lo_n, hi_s);
}

/* Branchless V8 (INT8_SYM) quant + store leaf (0 libm calls, 0 scalar divides, 0 spills!) */
static __attribute__((noinline)) void qsa_m_fused_v8_store_256_leaf(
    const float *v_src_256, int8_t *vd_256, uint16_t *sd_f16_4) {
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector x[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) x[i] = *((const qsa_m_hvx_u_t *)(v_src_256 + (size_t)i * 32u));
    HVX_Vector am0 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[0], v_abs_m), Q6_V_vand_VV(x[1], v_abs_m));
    HVX_Vector am1 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[2], v_abs_m), Q6_V_vand_VV(x[3], v_abs_m));
    HVX_Vector am2 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[4], v_abs_m), Q6_V_vand_VV(x[5], v_abs_m));
    HVX_Vector am3 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(x[6], v_abs_m), Q6_V_vand_VV(x[7], v_abs_m));
    qsa_m_hmax_4x_u32(&am0, &am1, &am2, &am3);

    HVX_Vector i0, i1, i2, i3;
    qsa_m_4g_scales_and_invs(am0, am1, am2, am3, 1.0f / 127.0f, sd_f16_4, &i0, &i1, &i2, &i3);
    HVX_Vector h0 = qsa_m_quant_i8_g64_half_v(x[0], x[1], i0);
    HVX_Vector h1 = qsa_m_quant_i8_g64_half_v(x[2], x[3], i1);
    HVX_Vector h2 = qsa_m_quant_i8_g64_half_v(x[4], x[5], i2);
    HVX_Vector h3 = qsa_m_quant_i8_g64_half_v(x[6], x[7], i3);
    *((qsa_m_hvx_u_t *)(vd_256 +   0u)) = Q6_Vb_vpack_VhVh_sat(h1, h0);
    *((qsa_m_hvx_u_t *)(vd_256 + 128u)) = Q6_Vb_vpack_VhVh_sat(h3, h2);
}

static __attribute__((noinline, unused)) int qsa_hvx_fused_v_store_256(
    const float *v_src_256, const float *vc_or_null, int is_v4,
    void *vd_out, uint16_t *sd_f16_4, uint16_t *f16_tail_or_null) {
    if (qsa_m_hvx_has_nonfinite_256(v_src_256)) return 0;
    if (is_v4 && vc_or_null != NULL && qsa_m_hvx_has_nonfinite_256(vc_or_null)) return 0;
    if (is_v4) {
        uint16_t dummy_f16[256] __attribute__((aligned(128)));
        qsa_m_fused_v4_store_256_leaf(v_src_256, vc_or_null ? vc_or_null : qsa_m_zero_256,
                                      (uint8_t *)vd_out, sd_f16_4,
                                      f16_tail_or_null ? f16_tail_or_null : dummy_f16);
    } else {
        qsa_m_fused_v8_store_256_leaf(v_src_256, (int8_t *)vd_out, sd_f16_4);
    }
    if (qsa_m_sd4_has_nonfinite(sd_f16_4)) return 0;
    return 1;
}

/* =========================================================================
 * K4 (MobiInfer#604): 4-Head Register-Pinned Shared-K QK + Paired 2-Head
 *     Interleaved Softmax (ms == 1.0f Fast Path + #630 Ironclad Tail Mask)
 *     + 16-Reg-Pinned Tile-Bc<=32 4-Head Dealt PV (V4 & V8) + FP16-Tail!
 *   - Pins 4 Q heads (8 HVX regs) across ALL n_valid <= 32 KV cells (32x fewer Q loads!)
 *   - Pins 4 heads x 4 dealt acc vecs (16 HVX regs) across ALL 32 cells (16x-32x less acc R/W!)
 *   - Paired 2-head interleaved Cody-Waite deg-5 vexp_x2 -> cos >= 0.999999, max_abs <= 1e-5!
 *   - 0 spills, 0 calls, 0 live .qf32 across branches/backedges, 0 XQF32 hazards on v79/v81/v85!
 * ========================================================================= */

/* Paired 2-head interleaved 32-lane FP32 exp(x) for x <= 0 (hides 2-cycle vadd/vmpy latency!). */
static inline void qsa_m_vexp_neg_sf_x2(HVX_Vector x0_in, HVX_Vector x1_in,
                                        HVX_Vector *e0_out, HVX_Vector *e1_out) {
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_absm  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf32 = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_lo    = Q6_V_vsplat_R((int32_t)0xC2AEAC4Au); /* -87.3365f */
    const HVX_Vector v_l2e   = Q6_V_vsplat_R((int32_t)0x3FB8AA3Bu); /* log2(e)   */
    const HVX_Vector v_mag   = Q6_V_vsplat_R((int32_t)0x4B400000u); /* 1.5*2^23  */
    const HVX_Vector v_ln2h  = Q6_V_vsplat_R((int32_t)0xBF317200u); /* -ln2_hi   */
    const HVX_Vector v_ln2l  = Q6_V_vsplat_R((int32_t)0xB5BFBE8Eu); /* -ln2_lo   */
    const HVX_Vector v_c5    = Q6_V_vsplat_R((int32_t)0x3C088889u);
    const HVX_Vector v_c4    = Q6_V_vsplat_R((int32_t)0x3D2AAAABu);
    const HVX_Vector v_c3    = Q6_V_vsplat_R((int32_t)0x3E2AAAABu);
    const HVX_Vector v_c2    = Q6_V_vsplat_R((int32_t)0x3F000000u);
    const HVX_Vector v_one   = Q6_V_vsplat_R((int32_t)0x3F800000u);
    const HVX_Vector v_127   = Q6_V_vsplat_R(127);

    HVX_VectorPred q_ok0 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(x0_in, v_lo),
                                       Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(x0_in, v_absm)));
    HVX_VectorPred q_ok1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(x1_in, v_lo),
                                       Q6_Q_vcmp_gt_VwVw(v_inf32, Q6_V_vand_VV(x1_in, v_absm)));
    HVX_Vector x0  = Q6_V_vmux_QVV(q_ok0, x0_in, v_zero);
    HVX_Vector x1  = Q6_V_vmux_QVV(q_ok1, x1_in, v_zero);
    HVX_Vector z0  = qsa_m_vmpy_sf(x0, v_l2e);
    HVX_Vector z1  = qsa_m_vmpy_sf(x1, v_l2e);
    HVX_Vector zm0 = qsa_m_vadd_sf(z0, v_mag);
    HVX_Vector zm1 = qsa_m_vadd_sf(z1, v_mag);
    HVX_Vector ni0 = Q6_Vw_vsub_VwVw(zm0, v_mag);
    HVX_Vector ni1 = Q6_Vw_vsub_VwVw(zm1, v_mag);
    HVX_Vector nf0 = qsa_m_vsub_sf(zm0, v_mag);
    HVX_Vector nf1 = qsa_m_vsub_sf(zm1, v_mag);
    HVX_Vector p20 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni0, v_127), 23);
    HVX_Vector p21 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni1, v_127), 23);
    HVX_Vector r0  = qsa_m_vadd_sf(qsa_m_vfma_sf(x0, nf0, v_ln2h), qsa_m_vmpy_sf(nf0, v_ln2l));
    HVX_Vector r1  = qsa_m_vadd_sf(qsa_m_vfma_sf(x1, nf1, v_ln2h), qsa_m_vmpy_sf(nf1, v_ln2l));
    HVX_Vector p0  = qsa_m_vfma_sf(v_c4, v_c5, r0);
    HVX_Vector p1  = qsa_m_vfma_sf(v_c4, v_c5, r1);
    p0 = qsa_m_vfma_sf(v_c3, p0, r0);
    p1 = qsa_m_vfma_sf(v_c3, p1, r1);
    p0 = qsa_m_vfma_sf(v_c2, p0, r0);
    p1 = qsa_m_vfma_sf(v_c2, p1, r1);
    p0 = qsa_m_vfma_sf(v_one, p0, r0);
    p1 = qsa_m_vfma_sf(v_one, p1, r1);
    p0 = qsa_m_vfma_sf(v_one, p0, r0);
    p1 = qsa_m_vfma_sf(v_one, p1, r1);
    p0 = qsa_m_vmpy_sf(p0, p20);
    p1 = qsa_m_vmpy_sf(p1, p21);
    *e0_out = Q6_V_vmux_QVV(q_ok0, p0, v_zero);
    *e1_out = Q6_V_vmux_QVV(q_ok1, p1, v_zero);
}

/* Pack 4 heads' pre-scaled Q scales [g=0..3][h=0..3] into 16 contiguous floats for 4-head QK! */
static inline void qsa_m_gqa4_pack_qd_sc(const float *qd_sc_32, uint32_t hgrp, float *dst_32) {
    const uint32_t hb = hgrp * 4u;
    for (uint32_t g = 0u; g < 4u; g++) {
        dst_32[g * 4u + 0u] = qd_sc_32[g * 8u + hb + 0u];
        dst_32[g * 4u + 1u] = qd_sc_32[g * 8u + hb + 1u];
        dst_32[g * 4u + 2u] = qd_sc_32[g * 8u + hb + 2u];
        dst_32[g * 4u + 3u] = qd_sc_32[g * 8u + hb + 3u];
    }
    for (uint32_t i = 16u; i < 32u; i++) dst_32[i] = 0.0f;
}

/* Core inline 4-head shared-K vrmpy dot for 1 K8 cell using register-pinned q0..q3! */
static inline __attribute__((always_inline)) HVX_Vector qsa_m_gqa4_score_1k_pinned(
    HVX_Vector q0_lo, HVX_Vector q0_hi, HVX_Vector q1_lo, HVX_Vector q1_hi,
    HVX_Vector q2_lo, HVX_Vector q2_hi, HVX_Vector q3_lo, HVX_Vector q3_hi,
    HVX_Vector v_qd_sc, const int8_t *k_i8, const float *k_sc_4) {
    HVX_Vector k_lo = *((const qsa_m_hvx_u_t *)(k_i8 +   0u));
    HVX_Vector k_hi = *((const qsa_m_hvx_u_t *)(k_i8 + 128u));
    HVX_Vector r0, r1, r2, r3;
    {
        HVX_VectorPair d = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(q0_hi, k_hi),
                                          Q6_Vw_vrmpy_VbVb(q0_lo, k_lo), -4);
        r0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 16));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0,  8));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0,  4));
    }
    {
        HVX_VectorPair d = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(q1_hi, k_hi),
                                          Q6_Vw_vrmpy_VbVb(q1_lo, k_lo), -4);
        r1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 16));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1,  8));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1,  4));
    }
    {
        HVX_VectorPair d = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(q2_hi, k_hi),
                                          Q6_Vw_vrmpy_VbVb(q2_lo, k_lo), -4);
        r2 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        r2 = Q6_Vw_vadd_VwVw(r2, Q6_V_vror_VR(r2, 16));
        r2 = Q6_Vw_vadd_VwVw(r2, Q6_V_vror_VR(r2,  8));
        r2 = Q6_Vw_vadd_VwVw(r2, Q6_V_vror_VR(r2,  4));
    }
    {
        HVX_VectorPair d = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(q3_hi, k_hi),
                                          Q6_Vw_vrmpy_VbVb(q3_lo, k_lo), -4);
        r3 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        r3 = Q6_Vw_vadd_VwVw(r3, Q6_V_vror_VR(r3, 16));
        r3 = Q6_Vw_vadd_VwVw(r3, Q6_V_vror_VR(r3,  8));
        r3 = Q6_Vw_vadd_VwVw(r3, Q6_V_vror_VR(r3,  4));
    }
    /* Pack [h0..3 g0, h0..3 g1, h0..3 g2, h0..3 g3] into lanes 0..15 of ONE HVX vector! */
    HVX_VectorPair p01 = Q6_W_vshuff_VVR(r1, r0, -4);
    HVX_VectorPair p23 = Q6_W_vshuff_VVR(r3, r2, -4);
    HVX_VectorPair q03 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -8);
    HVX_VectorPair s03 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -8);
    HVX_VectorPred q4  = Q6_Q_vsetq_R(16);
    HVX_VectorPred q8  = Q6_Q_vsetq_R(32);
    HVX_Vector v_g01   = Q6_V_vmux_QVV(q4, Q6_V_lo_W(q03), Q6_V_vror_VR(Q6_V_hi_W(q03), 112));
    HVX_Vector v_g23   = Q6_V_vmux_QVV(q4, Q6_V_lo_W(s03), Q6_V_vror_VR(Q6_V_hi_W(s03), 112));
    HVX_Vector v_all   = Q6_V_vmux_QVV(q8, v_g01,          Q6_V_vror_VR(v_g23, 96));

    HVX_Vector sk01    = Q6_V_vmux_QVV(q4, qsa_m_vsplat_f32(k_sc_4[0]), qsa_m_vsplat_f32(k_sc_4[1]));
    HVX_Vector sk23    = Q6_V_vmux_QVV(q4, qsa_m_vsplat_f32(k_sc_4[2]), qsa_m_vsplat_f32(k_sc_4[3]));
    HVX_Vector v_ksc   = Q6_V_vmux_QVV(q8, sk01, Q6_V_vror_VR(sk23, 96));
    HVX_Vector sc      = qsa_m_vmpy_sf(qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(v_all), v_qd_sc), v_ksc);
    sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 32));
    sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 16));
    return sc; /* lanes 0..3 = [s_h0, s_h1, s_h2, s_h3]! */
}

/* 4-Head Register-Pinned Shared-K QK over n_valid <= 32 pointer-gathered K8 cells (0 spills!). */
static __attribute__((noinline, unused)) void qsa_m_gqa4_qk_tile32_ptrs_leaf(
    const int8_t *qq_4x256, const float *qd_sc_16,
    const int8_t *const *k_ptrs, const float (*k_sc)[4],
    uint32_t n_valid, float *s_4x32) {
    HVX_Vector q0_lo = *((const HVX_Vector *)(qq_4x256 +   0u));
    HVX_Vector q0_hi = *((const HVX_Vector *)(qq_4x256 + 128u));
    HVX_Vector q1_lo = *((const HVX_Vector *)(qq_4x256 + 256u));
    HVX_Vector q1_hi = *((const HVX_Vector *)(qq_4x256 + 384u));
    HVX_Vector q2_lo = *((const HVX_Vector *)(qq_4x256 + 512u));
    HVX_Vector q2_hi = *((const HVX_Vector *)(qq_4x256 + 640u));
    HVX_Vector q3_lo = *((const HVX_Vector *)(qq_4x256 + 768u));
    HVX_Vector q3_hi = *((const HVX_Vector *)(qq_4x256 + 896u));
    HVX_Vector v_qd  = *((const HVX_Vector *)qd_sc_16);
    uint32_t *s0 = (uint32_t *)(s_4x32 +  0u);
    uint32_t *s1 = (uint32_t *)(s_4x32 + 32u);
    uint32_t *s2 = (uint32_t *)(s_4x32 + 64u);
    uint32_t *s3 = (uint32_t *)(s_4x32 + 96u);
    for (uint32_t j = 0u; j < n_valid; j++) {
        HVX_Vector sc = qsa_m_gqa4_score_1k_pinned(q0_lo, q0_hi, q1_lo, q1_hi,
                                                   q2_lo, q2_hi, q3_lo, q3_hi,
                                                   v_qd, k_ptrs[j], k_sc[j]);
        s0[j] = (uint32_t)Q6_R_vextract_VR(sc,  0);
        s1[j] = (uint32_t)Q6_R_vextract_VR(sc,  4);
        s2[j] = (uint32_t)Q6_R_vextract_VR(sc,  8);
        s3[j] = (uint32_t)Q6_R_vextract_VR(sc, 12);
    }
}

/* 4-Head Register-Pinned Shared-K QK over n_valid <= 32 contiguous/strided K8 cells (VTCM uDMA!). */
static __attribute__((noinline)) void qsa_m_gqa4_qk_tile32_contig_leaf(
    const int8_t *qq_4x256, const float *qd_sc_16,
    const int8_t *k_base, size_t k_stride, const float (*k_sc)[4],
    uint32_t n_valid, float *s_4x32) {
    HVX_Vector q0_lo = *((const HVX_Vector *)(qq_4x256 +   0u));
    HVX_Vector q0_hi = *((const HVX_Vector *)(qq_4x256 + 128u));
    HVX_Vector q1_lo = *((const HVX_Vector *)(qq_4x256 + 256u));
    HVX_Vector q1_hi = *((const HVX_Vector *)(qq_4x256 + 384u));
    HVX_Vector q2_lo = *((const HVX_Vector *)(qq_4x256 + 512u));
    HVX_Vector q2_hi = *((const HVX_Vector *)(qq_4x256 + 640u));
    HVX_Vector q3_lo = *((const HVX_Vector *)(qq_4x256 + 768u));
    HVX_Vector q3_hi = *((const HVX_Vector *)(qq_4x256 + 896u));
    HVX_Vector v_qd  = *((const HVX_Vector *)qd_sc_16);
    uint32_t *s0 = (uint32_t *)(s_4x32 +  0u);
    uint32_t *s1 = (uint32_t *)(s_4x32 + 32u);
    uint32_t *s2 = (uint32_t *)(s_4x32 + 64u);
    uint32_t *s3 = (uint32_t *)(s_4x32 + 96u);
    for (uint32_t j = 0u; j < n_valid; j++) {
        HVX_Vector sc = qsa_m_gqa4_score_1k_pinned(q0_lo, q0_hi, q1_lo, q1_hi,
                                                   q2_lo, q2_hi, q3_lo, q3_hi,
                                                   v_qd, k_base + (size_t)j * k_stride, k_sc[j]);
        s0[j] = (uint32_t)Q6_R_vextract_VR(sc,  0);
        s1[j] = (uint32_t)Q6_R_vextract_VR(sc,  4);
        s2[j] = (uint32_t)Q6_R_vextract_VR(sc,  8);
        s3[j] = (uint32_t)Q6_R_vextract_VR(sc, 12);
    }
}

/* Pure branchless HVX exp + hsum leaf for 4-head tile-32 softmax (0 branches -> 0 #34016!). */
static __attribute__((noinline)) void qsa_m_gqa4_sm_exp_hsum_leaf(
    const float *s_4x32, const float *m_new_4, const float *da_4,
    uint32_t n_valid, float *p_4x32, float *ea_4_out, float *lb_4_out) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_abs  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf  = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_m100 = Q6_V_vsplat_R((int32_t)0xC2C80000u); /* -100.0f */

    /* Branchless predicate for valid lanes [0..n_valid-1]: handle n_valid == 32 without branch! */
    HVX_VectorPred q_lt32 = Q6_Q_vsetq_R((int32_t)((n_valid & 31u) << 2));
    HVX_VectorPred q_is32 = Q6_Q_vcmp_eq_VwVw(Q6_V_vsplat_R((int32_t)n_valid), Q6_V_vsplat_R(32));
    HVX_VectorPred q_val  = Q6_Q_or_QQ(q_lt32, q_is32);

    HVX_Vector s0 = *((const HVX_Vector *)(s_4x32 +  0u));
    HVX_Vector s1 = *((const HVX_Vector *)(s_4x32 + 32u));
    HVX_Vector s2 = *((const HVX_Vector *)(s_4x32 + 64u));
    HVX_Vector s3 = *((const HVX_Vector *)(s_4x32 + 96u));

    HVX_VectorPred ok0 = Q6_Q_and_QQn(q_val, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s0, v_abs), v_inf));
    HVX_VectorPred ok1 = Q6_Q_and_QQn(q_val, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s1, v_abs), v_inf));
    HVX_VectorPred ok2 = Q6_Q_and_QQn(q_val, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s2, v_abs), v_inf));
    HVX_VectorPred ok3 = Q6_Q_and_QQn(q_val, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s3, v_abs), v_inf));

    /* Compute alpha[0..3] = exp(da_4[0..3]) in 1 branchless HVX vexp (0 libm calls, 0 branches!) */
    float da_v[32] __attribute__((aligned(128)));
    *((HVX_Vector *)da_v) = v_zero;
    da_v[0] = da_4[0]; da_v[1] = da_4[1]; da_v[2] = da_4[2]; da_v[3] = da_4[3];
    HVX_Vector ea = qsa_m_vexp_neg_sf_inline(*((const HVX_Vector *)da_v));
    ea_4_out[0] = qsa_m_vextract_f32(ea,  0);
    ea_4_out[1] = qsa_m_vextract_f32(ea,  4);
    ea_4_out[2] = qsa_m_vextract_f32(ea,  8);
    ea_4_out[3] = qsa_m_vextract_f32(ea, 12);

    HVX_Vector mn0 = qsa_m_vsplat_f32(m_new_4[0]);
    HVX_Vector mn1 = qsa_m_vsplat_f32(m_new_4[1]);
    HVX_Vector mn2 = qsa_m_vsplat_f32(m_new_4[2]);
    HVX_Vector mn3 = qsa_m_vsplat_f32(m_new_4[3]);
    HVX_Vector d0 = Q6_V_vmux_QVV(ok0, qsa_m_vsub_sf(s0, mn0), v_m100);
    HVX_Vector d1 = Q6_V_vmux_QVV(ok1, qsa_m_vsub_sf(s1, mn1), v_m100);
    HVX_Vector d2 = Q6_V_vmux_QVV(ok2, qsa_m_vsub_sf(s2, mn2), v_m100);
    HVX_Vector d3 = Q6_V_vmux_QVV(ok3, qsa_m_vsub_sf(s3, mn3), v_m100);

    HVX_Vector p0, p1, p2, p3;
    qsa_m_vexp_neg_sf_x2(d0, d1, &p0, &p1);
    qsa_m_vexp_neg_sf_x2(d2, d3, &p2, &p3);
    p0 = Q6_V_vmux_QVV(ok0, p0, v_zero);
    p1 = Q6_V_vmux_QVV(ok1, p1, v_zero);
    p2 = Q6_V_vmux_QVV(ok2, p2, v_zero);
    p3 = Q6_V_vmux_QVV(ok3, p3, v_zero);
    *((HVX_Vector *)(p_4x32 +  0u)) = p0;
    *((HVX_Vector *)(p_4x32 + 32u)) = p1;
    *((HVX_Vector *)(p_4x32 + 64u)) = p2;
    *((HVX_Vector *)(p_4x32 + 96u)) = p3;

    HVX_Vector l0 = p0, l1 = p1, l2 = p2, l3 = p3;
    qsa_m_hsum_4x_sf(&l0, &l1, &l2, &l3);
    lb_4_out[0] = qsa_m_vextract_f32(l0, 0);
    lb_4_out[1] = qsa_m_vextract_f32(l1, 0);
    lb_4_out[2] = qsa_m_vextract_f32(l2, 0);
    lb_4_out[3] = qsa_m_vextract_f32(l3, 0);
}

/* Paired 2-Head Interleaved Softmax over n_valid in [1..32] cells with:
 *   - Ironclad MobiInfer#630 tail masking (n_valid < 32 -> vsetq(n_valid<<2), NEVER vsetq(128)!)
 *   - Branchless NaN sanitization (zero NaN/Inf tail leakage!)
 *   - Zero .qf32 instructions in caller -> mathematically 0 #34016 hazards! */
static __attribute__((noinline)) uint32_t qsa_m_gqa4_sm_tile32_leaf(
    const float *s_4x32, uint32_t n_valid,
    float *m_4, float *l_4, float *lk_4,
    float *p_4x32, float *alpha_4) {
    if (n_valid == 0u) return 0u;
    if (n_valid > 32u) n_valid = 32u;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_abs  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf  = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_nmax = Q6_V_vsplat_R((int32_t)0xFF7FFFFFu); /* -FLT_MAX */

    HVX_VectorPred q_val = (n_valid < 32u) ? Q6_Q_vsetq_R((int32_t)(n_valid << 2))
                                           : Q6_Q_vcmp_eq_VbVb(v_zero, v_zero);

    HVX_Vector s0 = *((const HVX_Vector *)(s_4x32 +  0u));
    HVX_Vector s1 = *((const HVX_Vector *)(s_4x32 + 32u));
    HVX_Vector s2 = *((const HVX_Vector *)(s_4x32 + 64u));
    HVX_Vector s3 = *((const HVX_Vector *)(s_4x32 + 96u));

    /* Sanitize tail lanes [n_valid..31] AND any NaN lane strictly BEFORE hmax! */
    HVX_VectorPred ok0 = Q6_Q_and_QQn(q_val, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s0, v_abs), v_inf));
    HVX_VectorPred ok1 = Q6_Q_and_QQn(q_val, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s1, v_abs), v_inf));
    HVX_VectorPred ok2 = Q6_Q_and_QQn(q_val, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s2, v_abs), v_inf));
    HVX_VectorPred ok3 = Q6_Q_and_QQn(q_val, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s3, v_abs), v_inf));
    s0 = Q6_V_vmux_QVV(ok0, s0, v_nmax);
    s1 = Q6_V_vmux_QVV(ok1, s1, v_nmax);
    s2 = Q6_V_vmux_QVV(ok2, s2, v_nmax);
    s3 = Q6_V_vmux_QVV(ok3, s3, v_nmax);

    HVX_Vector mb0 = s0, mb1 = s1, mb2 = s2, mb3 = s3;
    qsa_m_hmax_4x_sf(&mb0, &mb1, &mb2, &mb3);
    float mb[4] = {
        qsa_m_vextract_f32(mb0, 0), qsa_m_vextract_f32(mb1, 0),
        qsa_m_vextract_f32(mb2, 0), qsa_m_vextract_f32(mb3, 0)
    };

    float m_new[4], m_sub[4], da[4], ea[4], lb[4];
    uint32_t a_mask = 0u;
    uint32_t any_valid = 0u;
    for (uint32_t h = 0u; h < 4u; h++) {
        float mo = m_4[h];
        if (mb[h] == -FLT_MAX) {
            m_new[h] = mo;
            m_sub[h] = 0.0f;
            da[h]    = 0.0f;
        } else if (mb[h] > mo) {
            any_valid = 1u;
            m_new[h]  = mb[h];
            m_sub[h]  = mb[h];
            a_mask   |= (1u << h);
            da[h]     = (mo == -FLT_MAX) ? -100.0f : (mo - mb[h]);
        } else {
            any_valid = 1u;
            m_new[h]  = mo;
            m_sub[h]  = mo;
            da[h]     = 0.0f;
        }
    }
    if (!any_valid) {
        *((HVX_Vector *)(p_4x32 +  0u)) = v_zero;
        *((HVX_Vector *)(p_4x32 + 32u)) = v_zero;
        *((HVX_Vector *)(p_4x32 + 64u)) = v_zero;
        *((HVX_Vector *)(p_4x32 + 96u)) = v_zero;
        alpha_4[0] = alpha_4[1] = alpha_4[2] = alpha_4[3] = 1.0f;
        return 0u;
    }

    /* Call branchless HVX exp+hsum leaf (0 conditional branches inside -> 0 #34016!) */
    qsa_m_gqa4_sm_exp_hsum_leaf(s_4x32, m_sub, da, n_valid, p_4x32, ea, lb);

    uint32_t any_p = 0u;
    for (uint32_t h = 0u; h < 4u; h++) {
        float a = (a_mask & (1u << h)) ? ((m_4[h] == -FLT_MAX) ? 0.0f : ea[h]) : 1.0f;
        alpha_4[h] = a;
        m_4[h] = m_new[h];
        l_4[h] = l_4[h] * a + lb[h];
        if (lk_4) lk_4[h] = lk_4[h] * a + lb[h];
        if (lb[h] > 0.0f) any_p = 1u;
    }
    return a_mask | (any_p << 4);
}

/* Exact 4-vshuff [4][32] -> [32][4] transpose leaf for 4-head contiguous VTCM PV (0 spills!). */
static __attribute__((noinline)) void qsa_m_transpose_4x32_to_32x4_leaf(
    const float *p_4x32, float *b_32x4) {
    const HVX_Vector *p = (const HVX_Vector *)p_4x32;
    HVX_VectorPair a0 = Q6_W_vshuff_VVR(p[1], p[0], -4);
    HVX_VectorPair a1 = Q6_W_vshuff_VVR(p[3], p[2], -4);
    HVX_VectorPair b0 = Q6_W_vshuff_VVR(Q6_V_lo_W(a1), Q6_V_lo_W(a0), -8);
    HVX_VectorPair b1 = Q6_W_vshuff_VVR(Q6_V_hi_W(a1), Q6_V_hi_W(a0), -8);
    HVX_Vector *dst = (HVX_Vector *)b_32x4;
    dst[0] = Q6_V_lo_W(b0); dst[1] = Q6_V_hi_W(b0);
    dst[2] = Q6_V_lo_W(b1); dst[3] = Q6_V_hi_W(b1);
}

/* 8-Head 2-Cell-Paired Shared-K QK Leaf (noinline -> peak <= 14 HVX regs -> 0 spills, 0 #34016!)
 * Returns 1 HVX vector with lanes 0..7 = cell 0 [h0..7], lanes 8..15 = cell 1 [h0..7]. */
static __attribute__((noinline)) HVX_Vector qsa_m_gqa8_score_2k_leaf(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *k0_i8, const float *k0_sc_4,
    const int8_t *k1_i8, const float *k1_sc_4) {
    HVX_Vector v_qd  = *((const HVX_Vector *)qd_sc_32);
    HVX_Vector k0_lo = *((const qsa_m_hvx_u_t *)(k0_i8 +   0u));
    HVX_Vector k0_hi = *((const qsa_m_hvx_u_t *)(k0_i8 + 128u));
    HVX_Vector k1_lo = *((const qsa_m_hvx_u_t *)(k1_i8 +   0u));
    HVX_Vector k1_hi = *((const qsa_m_hvx_u_t *)(k1_i8 + 128u));
    HVX_Vector a0[4], a1[4];
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; h++) {
        const int8_t *qh = qq_8x256 + (size_t)h * 256u;
        HVX_Vector qa = *((const HVX_Vector *)(qh +   0u));
        HVX_Vector qb = *((const HVX_Vector *)(qh + 128u));
        HVX_VectorPair d0 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k0_hi), Q6_Vw_vrmpy_VbVb(qa, k0_lo), -4);
        HVX_Vector r0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d0), Q6_V_hi_W(d0));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 16));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0,  8));
        a0[h] = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 4));
        HVX_VectorPair d1 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k1_hi), Q6_Vw_vrmpy_VbVb(qa, k1_lo), -4);
        HVX_Vector r1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d1), Q6_V_hi_W(d1));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 16));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1,  8));
        a1[h] = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 4));
    }
    HVX_VectorPair p01_0 = Q6_W_vshuff_VVR(a0[1], a0[0], -4);
    HVX_VectorPair p23_0 = Q6_W_vshuff_VVR(a0[3], a0[2], -4);
    HVX_VectorPair q03_0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23_0), Q6_V_lo_W(p01_0), -8);
    HVX_VectorPair r03_0 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23_0), Q6_V_hi_W(p01_0), -8);
    HVX_VectorPair p01_1 = Q6_W_vshuff_VVR(a1[1], a1[0], -4);
    HVX_VectorPair p23_1 = Q6_W_vshuff_VVR(a1[3], a1[2], -4);
    HVX_VectorPair q03_1 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23_1), Q6_V_lo_W(p01_1), -8);
    HVX_VectorPair r03_1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23_1), Q6_V_hi_W(p01_1), -8);

    HVX_Vector b0[4], b1[4];
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; h++) {
        const int8_t *qh = qq_8x256 + (size_t)(h + 4u) * 256u;
        HVX_Vector qa = *((const HVX_Vector *)(qh +   0u));
        HVX_Vector qb = *((const HVX_Vector *)(qh + 128u));
        HVX_VectorPair d0 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k0_hi), Q6_Vw_vrmpy_VbVb(qa, k0_lo), -4);
        HVX_Vector r0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d0), Q6_V_hi_W(d0));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 16));
        r0 = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0,  8));
        b0[h] = Q6_Vw_vadd_VwVw(r0, Q6_V_vror_VR(r0, 4));
        HVX_VectorPair d1 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(qb, k1_hi), Q6_Vw_vrmpy_VbVb(qa, k1_lo), -4);
        HVX_Vector r1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d1), Q6_V_hi_W(d1));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 16));
        r1 = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1,  8));
        b1[h] = Q6_Vw_vadd_VwVw(r1, Q6_V_vror_VR(r1, 4));
    }
    HVX_VectorPred q8  = Q6_Q_vsetq_R(32);
    HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    HVX_VectorPred q24 = Q6_Q_vsetq_R(96);
    HVX_Vector sc0, sc1;
    {
        HVX_VectorPair p45 = Q6_W_vshuff_VVR(b0[1], b0[0], -4);
        HVX_VectorPair p67 = Q6_W_vshuff_VVR(b0[3], b0[2], -4);
        HVX_VectorPair q47 = Q6_W_vshuff_VVR(Q6_V_lo_W(p67), Q6_V_lo_W(p45), -8);
        HVX_VectorPair r47 = Q6_W_vshuff_VVR(Q6_V_hi_W(p67), Q6_V_hi_W(p45), -8);
        HVX_Vector g0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(q47), Q6_V_lo_W(q03_0), -16));
        HVX_Vector g1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(q47), Q6_V_hi_W(q03_0), -16));
        HVX_Vector g2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(r47), Q6_V_lo_W(r03_0), -16));
        HVX_Vector g3 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(r47), Q6_V_hi_W(r03_0), -16));
        HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, -32));
        HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, -32));
        HVX_Vector all_i32 = Q6_V_vmux_QVV(q16, g01, Q6_V_vror_VR(g23, 64));
        HVX_Vector sk01 = Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(k0_sc_4[0]), qsa_m_vsplat_f32(k0_sc_4[1]));
        HVX_Vector sk23 = Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(k0_sc_4[2]), qsa_m_vsplat_f32(k0_sc_4[3]));
        HVX_Vector sc = qsa_m_vmpy_sf(qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(all_i32), v_qd), Q6_V_vmux_QVV(q16, sk01, sk23));
        sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 64));
        sc0 = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 32));
    }
    {
        HVX_VectorPair p45 = Q6_W_vshuff_VVR(b1[1], b1[0], -4);
        HVX_VectorPair p67 = Q6_W_vshuff_VVR(b1[3], b1[2], -4);
        HVX_VectorPair q47 = Q6_W_vshuff_VVR(Q6_V_lo_W(p67), Q6_V_lo_W(p45), -8);
        HVX_VectorPair r47 = Q6_W_vshuff_VVR(Q6_V_hi_W(p67), Q6_V_hi_W(p45), -8);
        HVX_Vector g0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(q47), Q6_V_lo_W(q03_1), -16));
        HVX_Vector g1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(q47), Q6_V_hi_W(q03_1), -16));
        HVX_Vector g2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(r47), Q6_V_lo_W(r03_1), -16));
        HVX_Vector g3 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(r47), Q6_V_hi_W(r03_1), -16));
        HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, -32));
        HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, -32));
        HVX_Vector all_i32 = Q6_V_vmux_QVV(q16, g01, Q6_V_vror_VR(g23, 64));
        HVX_Vector sk01 = Q6_V_vmux_QVV(q8,  qsa_m_vsplat_f32(k1_sc_4[0]), qsa_m_vsplat_f32(k1_sc_4[1]));
        HVX_Vector sk23 = Q6_V_vmux_QVV(q24, qsa_m_vsplat_f32(k1_sc_4[2]), qsa_m_vsplat_f32(k1_sc_4[3]));
        HVX_Vector sc = qsa_m_vmpy_sf(qsa_m_vmpy_sf(Q6_Vsf_equals_Vw(all_i32), v_qd), Q6_V_vmux_QVV(q16, sk01, sk23));
        sc = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 64));
        sc1 = qsa_m_vadd_sf(sc, Q6_V_vror_VR(sc, 32));
    }
    return Q6_V_vmux_QVV(q8, sc0, Q6_V_vror_VR(sc1, 96));
}

/* Exact 12-vdeal(-4) [32][8] -> [8][32] transpose leaf (0 spills, frame = 0 B!). */
static __attribute__((noinline)) void qsa_m_transpose_32x8_to_8x32_leaf(
    const float *u_32x8, float *s_8x32) {
    const HVX_Vector *u = (const HVX_Vector *)u_32x8;
    HVX_VectorPair d0 = Q6_W_vdeal_VVR(u[1], u[0], -4);
    HVX_VectorPair d1 = Q6_W_vdeal_VVR(u[3], u[2], -4);
    HVX_VectorPair d2 = Q6_W_vdeal_VVR(u[5], u[4], -4);
    HVX_VectorPair d3 = Q6_W_vdeal_VVR(u[7], u[6], -4);

    HVX_VectorPair e0 = Q6_W_vdeal_VVR(Q6_V_lo_W(d1), Q6_V_lo_W(d0), -4);
    HVX_VectorPair e1 = Q6_W_vdeal_VVR(Q6_V_lo_W(d3), Q6_V_lo_W(d2), -4);
    HVX_VectorPair o0 = Q6_W_vdeal_VVR(Q6_V_hi_W(d1), Q6_V_hi_W(d0), -4);
    HVX_VectorPair o1 = Q6_W_vdeal_VVR(Q6_V_hi_W(d3), Q6_V_hi_W(d2), -4);

    HVX_VectorPair h04 = Q6_W_vdeal_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -4);
    HVX_VectorPair h26 = Q6_W_vdeal_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -4);
    HVX_VectorPair h15 = Q6_W_vdeal_VVR(Q6_V_lo_W(o1), Q6_V_lo_W(o0), -4);
    HVX_VectorPair h37 = Q6_W_vdeal_VVR(Q6_V_hi_W(o1), Q6_V_hi_W(o0), -4);

    HVX_Vector *dst = (HVX_Vector *)s_8x32;
    dst[0] = Q6_V_lo_W(h04); dst[4] = Q6_V_hi_W(h04);
    dst[1] = Q6_V_lo_W(h15); dst[5] = Q6_V_hi_W(h15);
    dst[2] = Q6_V_lo_W(h26); dst[6] = Q6_V_hi_W(h26);
    dst[3] = Q6_V_lo_W(h37); dst[7] = Q6_V_hi_W(h37);
}

/* 8-Head 1x-K-Load Tile-32 QK + 12-vdeal [32][8]->[8][32] Transpose (0 spills, frame <= 1.2 KiB!) */
static __attribute__((noinline)) void qsa_m_gqa8_qk_tile32_ptrs_leaf(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *const *k_ptrs, const float (*k_sc)[4],
    uint32_t n_valid, float *s_8x32) {
    if (n_valid == 0u) return;
    if (n_valid > 32u) n_valid = 32u;
    float u_buf[256] __attribute__((aligned(128)));
    HVX_Vector *u = (HVX_Vector *)u_buf;
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_VectorPred q16 = Q6_Q_vsetq_R(64);
    for (uint32_t i = 0u; i < 8u; i++) u[i] = v_zero;

    const uint32_t last = n_valid - 1u;
    for (uint32_t j = 0u; j < n_valid; j += 4u) {
        const uint32_t j0 = j;
        const uint32_t j1 = (j + 1u < n_valid) ? (j + 1u) : last;
        const uint32_t j2 = (j + 2u < n_valid) ? (j + 2u) : last;
        const uint32_t j3 = (j + 3u < n_valid) ? (j + 3u) : last;
        HVX_Vector u01 = qsa_m_gqa8_score_2k_leaf(qq_8x256, qd_sc_32, k_ptrs[j0], k_sc[j0], k_ptrs[j1], k_sc[j1]);
        HVX_Vector u23 = qsa_m_gqa8_score_2k_leaf(qq_8x256, qd_sc_32, k_ptrs[j2], k_sc[j2], k_ptrs[j3], k_sc[j3]);
        u[j >> 2]      = Q6_V_vmux_QVV(q16, u01, Q6_V_vror_VR(u23, 64));
    }
    qsa_m_transpose_32x8_to_8x32_leaf(u_buf, s_8x32);
}

/* Exact 12-vshuff [8][32] -> [32][8] transpose for 1x-V-unpack 8-head dealt PV (0 spills!). */
static __attribute__((noinline)) void qsa_m_transpose_8x32_to_32x8_leaf(
    const float *p_8x32, float *b_32x8) {
    const HVX_Vector *p = (const HVX_Vector *)p_8x32;
    HVX_VectorPair a0 = Q6_W_vshuff_VVR(p[1], p[0], -4);
    HVX_VectorPair a1 = Q6_W_vshuff_VVR(p[3], p[2], -4);
    HVX_VectorPair a2 = Q6_W_vshuff_VVR(p[5], p[4], -4);
    HVX_VectorPair a3 = Q6_W_vshuff_VVR(p[7], p[6], -4);

    HVX_VectorPair b0 = Q6_W_vshuff_VVR(Q6_V_lo_W(a1), Q6_V_lo_W(a0), -8);
    HVX_VectorPair b1 = Q6_W_vshuff_VVR(Q6_V_hi_W(a1), Q6_V_hi_W(a0), -8);
    HVX_VectorPair b2 = Q6_W_vshuff_VVR(Q6_V_lo_W(a3), Q6_V_lo_W(a2), -8);
    HVX_VectorPair b3 = Q6_W_vshuff_VVR(Q6_V_hi_W(a3), Q6_V_hi_W(a2), -8);

    HVX_VectorPair c0 = Q6_W_vshuff_VVR(Q6_V_lo_W(b2), Q6_V_lo_W(b0), -16);
    HVX_VectorPair c1 = Q6_W_vshuff_VVR(Q6_V_hi_W(b2), Q6_V_hi_W(b0), -16);
    HVX_VectorPair c2 = Q6_W_vshuff_VVR(Q6_V_lo_W(b3), Q6_V_lo_W(b1), -16);
    HVX_VectorPair c3 = Q6_W_vshuff_VVR(Q6_V_hi_W(b3), Q6_V_hi_W(b1), -16);

    HVX_Vector *dst = (HVX_Vector *)b_32x8;
    dst[0] = Q6_V_lo_W(c0); dst[1] = Q6_V_hi_W(c0);
    dst[2] = Q6_V_lo_W(c1); dst[3] = Q6_V_hi_W(c1);
    dst[4] = Q6_V_lo_W(c2); dst[5] = Q6_V_hi_W(c2);
    dst[6] = Q6_V_lo_W(c3); dst[7] = Q6_V_hi_W(c3);
}

/* Branchless 1-head 256-float accumulator rescale (called ONCE per 32 cells ONLY when a_mask bit set!). */
static __attribute__((noinline)) void qsa_m_rescale_1h_256_leaf(float *acc_256, float alpha) {
    HVX_Vector *a = (HVX_Vector *)acc_256;
    HVX_Vector va = qsa_m_vsplat_f32(alpha);
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = qsa_m_vmpy_sf(a[k], va);
}

/* Public 1x-K-Load + Batch-32 Paired Softmax + 1x-V-Unpack 8-Head Dealt Tile-32 Step!
 * Eliminates 2x K reads, 4x V unpacks, vextract stalls, and 15/16 per-2cell softmaxes! */
static __attribute__((noinline, unused)) void qsa_hvx_gqa8_4head_tile32_ptrs(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *const *k_ptrs, const float (*k_sc)[4],
    const void *const *v_ptrs, const float (*v_sc)[4],
    int is_v4, uint32_t n_valid,
    float *ml_buf_512b, float *acc_dealt_8x256) {
    if (n_valid == 0u) return;
    if (n_valid > 32u) n_valid = 32u;
    float s8[256]    __attribute__((aligned(128)));
    float p8[256]    __attribute__((aligned(128)));
    float alpha8[8]  __attribute__((aligned(16)));

    /* 1. 1x-K-load 8-head QK over all n_valid <= 32 cells + 12-vdeal transpose */
    qsa_m_gqa8_qk_tile32_ptrs_leaf(qq_8x256, qd_sc_32, k_ptrs, k_sc, n_valid, s8);

    /* 2. Paired 2-head interleaved batch-32 softmax (2 calls cover all 8 heads!) */
    uint32_t fl0 = qsa_m_gqa4_sm_tile32_leaf(s8 +   0u, n_valid,
                                             ml_buf_512b + 0u, ml_buf_512b + 8u,
                                             ml_buf_512b + 96u, p8 + 0u, alpha8 + 0u);
    uint32_t fl1 = qsa_m_gqa4_sm_tile32_leaf(s8 + 128u, n_valid,
                                             ml_buf_512b + 4u, ml_buf_512b + 12u,
                                             ml_buf_512b + 100u, p8 + 128u, alpha8 + 4u);
    uint32_t a_mask8 = (fl0 & 0xFu) | ((fl1 & 0xFu) << 4);
    if (a_mask8 != 0u) {
        for (uint32_t h = 0u; h < 8u; h++) {
            if (a_mask8 & (1u << h)) {
                qsa_m_rescale_1h_256_leaf(acc_dealt_8x256 + (size_t)h * 256u, alpha8[h]);
            }
        }
    }
    if (((fl0 | fl1) & 0x10u) == 0u) return;

    /* 3. 12-vshuff [8][32] -> [32][8] transpose (reusing s8 -> frame <= 2.1 KiB!) + 1x-V-unpack PV! */
    float *b32x8 = s8;
    qsa_m_transpose_8x32_to_32x8_leaf(p8, b32x8);
    uint32_t j = 0u;
    for (; j + 1u < n_valid; j += 2u) {
        const float *b0 = b32x8 + (size_t)j * 8u;
        const float *b1 = b0 + 8u;
        if (is_v4) {
            qsa_m_pv_8h_dealt_v4_2c_a1((const uint8_t *)v_ptrs[j], v_sc[j],
                                       (const uint8_t *)v_ptrs[j + 1u], v_sc[j + 1u],
                                       b0, b1, acc_dealt_8x256);
        } else {
            const int8_t *v0 = (const int8_t *)v_ptrs[j];
            const int8_t *v1 = (const int8_t *)v_ptrs[j + 1u];
            qsa_m_pv_8h_dealt_i8_2c_a1(v0 +   0u, v_sc[j][0], v_sc[j][1],
                                       v1 +   0u, v_sc[j + 1u][0], v_sc[j + 1u][1],
                                       b0, b1, acc_dealt_8x256, 0u);
            qsa_m_pv_8h_dealt_i8_2c_a1(v0 + 128u, v_sc[j][2], v_sc[j][3],
                                       v1 + 128u, v_sc[j + 1u][2], v_sc[j + 1u][3],
                                       b0, b1, acc_dealt_8x256, 128u);
        }
    }
    if (j < n_valid) {
        static const float ones4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        const float *b0 = b32x8 + (size_t)j * 8u;
        for (uint32_t q = 0u; q < 2u; q++) {
            float *ah0 = acc_dealt_8x256 + (size_t)(q * 4u + 0u) * 256u;
            float *ah1 = acc_dealt_8x256 + (size_t)(q * 4u + 1u) * 256u;
            float *ah2 = acc_dealt_8x256 + (size_t)(q * 4u + 2u) * 256u;
            float *ah3 = acc_dealt_8x256 + (size_t)(q * 4u + 3u) * 256u;
            if (is_v4) {
                qsa_m_pv_4h_dealt_v4_1c_gen((const uint8_t *)v_ptrs[j], v_sc[j],
                                            ones4, b0 + q * 4u, ah0, ah1, ah2, ah3);
            } else {
                const int8_t *v0 = (const int8_t *)v_ptrs[j];
                qsa_m_pv_4h_dealt_i8_1c_gen(v0 +   0u, v_sc[j][0], v_sc[j][1],
                                            ones4, b0 + q * 4u, ah0, ah1, ah2, ah3);
                qsa_m_pv_4h_dealt_i8_1c_gen(v0 + 128u, v_sc[j][2], v_sc[j][3],
                                            ones4, b0 + q * 4u, ah0 + 128u, ah1 + 128u, ah2 + 128u, ah3 + 128u);
            }
        }
    }
}

/* Public 4-head shared-K tile-32 step for contiguous/VTCM-staged K & V (staggered FIFO DMA!).
 * Supports executing ONE 4-head group (hgrp=0 or 1) so QK+SM(t) overlaps V(t) uDMA and PV(t)
 * overlaps K(t+2) uDMA cleanly across all 8 HVX workers! */
static __attribute__((noinline, unused)) uint32_t qsa_hvx_gqa4_qk_sm_tile32_contig(
    const int8_t *qq_4x256, const float *qd_sc_32, uint32_t hgrp,
    const int8_t *k_base, size_t k_stride, const float (*k_sc)[4],
    uint32_t n_valid, float *ml_buf_512b, float *p_4x32_out, float *alpha_4_out) {
    if (n_valid == 0u) return 0u;
    float qd16[32] __attribute__((aligned(128)));
    float s4[128]  __attribute__((aligned(128)));
    const uint32_t hb = hgrp * 4u;
    qsa_m_gqa4_pack_qd_sc(qd_sc_32, hgrp, qd16);
    qsa_m_gqa4_qk_tile32_contig_leaf(qq_4x256, qd16, k_base, k_stride, k_sc, n_valid, s4);
    return qsa_m_gqa4_sm_tile32_leaf(s4, n_valid,
                                     ml_buf_512b + hb,
                                     ml_buf_512b + 8u + hb,
                                     ml_buf_512b + 96u + hb,
                                     p_4x32_out, alpha_4_out);
}

static __attribute__((noinline, unused)) void qsa_hvx_gqa4_pv_tile32_contig(
    const void *v_base, size_t v_stride, const float (*v_sc)[4], int is_v4,
    const float *p_4x32, const float *alpha_4, uint32_t sm_flags, uint32_t n_valid,
    float *acc_4x256) {
    if (n_valid == 0u || (sm_flags & 0x1Fu) == 0u) return;
    if (n_valid > 32u) n_valid = 32u;
    const uint32_t a_mask = sm_flags & 0xFu;
    float *ah0 = acc_4x256 +   0u;
    float *ah1 = acc_4x256 + 256u;
    float *ah2 = acc_4x256 + 512u;
    float *ah3 = acc_4x256 + 768u;
    if (a_mask != 0u) {
        if (a_mask & 1u) qsa_m_rescale_1h_256_leaf(ah0, alpha_4[0]);
        if (a_mask & 2u) qsa_m_rescale_1h_256_leaf(ah1, alpha_4[1]);
        if (a_mask & 4u) qsa_m_rescale_1h_256_leaf(ah2, alpha_4[2]);
        if (a_mask & 8u) qsa_m_rescale_1h_256_leaf(ah3, alpha_4[3]);
    }
    if ((sm_flags & 0x10u) == 0u) return;

    float b32x4[128] __attribute__((aligned(128)));
    qsa_m_transpose_4x32_to_32x4_leaf(p_4x32, b32x4);
    static const float ones4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    const uint8_t *vb = (const uint8_t *)v_base;
    uint32_t j = 0u;
    for (; j + 1u < n_valid; j += 2u) {
        const float *b0 = b32x4 + (size_t)j * 4u;
        const float *b1 = b0 + 4u;
        if (is_v4) {
            qsa_m_pv_4h_dealt_v4_2c_gen(vb + (size_t)j * v_stride, v_sc[j],
                                        vb + (size_t)(j + 1u) * v_stride, v_sc[j + 1u],
                                        ones4, b0, b1, ah0, ah1, ah2, ah3);
        } else {
            const int8_t *v0 = (const int8_t *)(vb + (size_t)j * v_stride);
            const int8_t *v1 = (const int8_t *)(vb + (size_t)(j + 1u) * v_stride);
            qsa_m_pv_4h_dealt_i8_2c_gen(v0 +   0u, v_sc[j][0], v_sc[j][1],
                                        v1 +   0u, v_sc[j + 1u][0], v_sc[j + 1u][1],
                                        ones4, b0, b1, ah0, ah1, ah2, ah3);
            qsa_m_pv_4h_dealt_i8_2c_gen(v0 + 128u, v_sc[j][2], v_sc[j][3],
                                        v1 + 128u, v_sc[j + 1u][2], v_sc[j + 1u][3],
                                        ones4, b0, b1, ah0 + 128u, ah1 + 128u, ah2 + 128u, ah3 + 128u);
        }
    }
    if (j < n_valid) {
        const float *b0 = b32x4 + (size_t)j * 4u;
        if (is_v4) {
            qsa_m_pv_4h_dealt_v4_1c_gen(vb + (size_t)j * v_stride, v_sc[j],
                                        ones4, b0, ah0, ah1, ah2, ah3);
        } else {
            const int8_t *v0 = (const int8_t *)(vb + (size_t)j * v_stride);
            qsa_m_pv_4h_dealt_i8_1c_gen(v0 +   0u, v_sc[j][0], v_sc[j][1],
                                        ones4, b0, ah0, ah1, ah2, ah3);
            qsa_m_pv_4h_dealt_i8_1c_gen(v0 + 128u, v_sc[j][2], v_sc[j][3],
                                        ones4, b0, ah0 + 128u, ah1 + 128u, ah2 + 128u, ah3 + 128u);
        }
    }
}

/* Pure branchless 1-cell 4-Head Shared-K FP16-Tail QK over all 256 dims (1x K load, 1x hsum_4x_sf,
 * 0 branches -> 0 spills and 0 #34016 guaranteed across v79/v81/v85!). */
static __attribute__((noinline)) void qsa_m_gqa4_fp16_qk_1cell_leaf(
    const float *q_4x256, const uint16_t *k_f16, float scale, float *s_col) {
    const HVX_Vector v_one_hf = Q6_V_vsplat_R((int32_t)0x3C003C00u);
    HVX_Vector d0 = Q6_V_vzero();
    HVX_Vector d1 = Q6_V_vzero();
    HVX_Vector d2 = Q6_V_vzero();
    HVX_Vector d3 = Q6_V_vzero();
    #pragma clang loop unroll(disable)
    for (uint32_t c = 0u; c < 4u; c++) {
        const size_t qoff = (size_t)c * 64u;
        HVX_Vector khf = *((const qsa_m_hvx_u_t *)(k_f16 + qoff));
        HVX_VectorPair kw = Q6_Wqf32_vmpy_VhfVhf(khf, v_one_hf);
        HVX_VectorPair ks = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(kw)),
                                            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(kw)), -4);
        HVX_Vector ka = Q6_V_lo_W(ks);
        HVX_Vector kb = Q6_V_hi_W(ks);
        d0 = qsa_m_vfma_sf(qsa_m_vfma_sf(d0, *((const HVX_Vector *)(q_4x256 +   0u + qoff)), ka),
                           *((const HVX_Vector *)(q_4x256 +  32u + qoff)), kb);
        d1 = qsa_m_vfma_sf(qsa_m_vfma_sf(d1, *((const HVX_Vector *)(q_4x256 + 256u + qoff)), ka),
                           *((const HVX_Vector *)(q_4x256 + 288u + qoff)), kb);
        d2 = qsa_m_vfma_sf(qsa_m_vfma_sf(d2, *((const HVX_Vector *)(q_4x256 + 512u + qoff)), ka),
                           *((const HVX_Vector *)(q_4x256 + 544u + qoff)), kb);
        d3 = qsa_m_vfma_sf(qsa_m_vfma_sf(d3, *((const HVX_Vector *)(q_4x256 + 768u + qoff)), ka),
                           *((const HVX_Vector *)(q_4x256 + 800u + qoff)), kb);
    }
    qsa_m_hsum_4x_sf(&d0, &d1, &d2, &d3);
    s_col[ 0u] = qsa_m_vextract_f32(d0, 0) * scale;
    s_col[32u] = qsa_m_vextract_f32(d1, 0) * scale;
    s_col[64u] = qsa_m_vextract_f32(d2, 0) * scale;
    s_col[96u] = qsa_m_vextract_f32(d3, 0) * scale;
}

/* 4-Head Shared-K FP16-Tail QK over n_valid <= 32 FP16 K rows (0 stack dequant, 0 spills, 0 #34016!). */
static __attribute__((noinline)) void qsa_m_gqa4_fp16_qk_tile32_leaf(
    const float *q_4x256, const uint16_t *const *k_f16_ptrs,
    uint32_t n_valid, float scale, float *s_4x32) {
    if (n_valid == 0u) return;
    const HVX_Vector v_zero = Q6_V_vzero();
    *((HVX_Vector *)(s_4x32 +  0u)) = v_zero;
    *((HVX_Vector *)(s_4x32 + 32u)) = v_zero;
    *((HVX_Vector *)(s_4x32 + 64u)) = v_zero;
    *((HVX_Vector *)(s_4x32 + 96u)) = v_zero;
    for (uint32_t j = 0u; j < n_valid; j++) {
        qsa_m_gqa4_fp16_qk_1cell_leaf(q_4x256, k_f16_ptrs[j], scale, s_4x32 + j);
    }
}

/* 16-Reg-Pinned 4-Head Sequential FP16-Tail PV (1 half = 128 elems, 0 spills, 0 #34016!).
 * Unconditional alpha_4 rescale + straight-line HW loop0 + 1-head-at-a-time vp splat
 * keeps live HVX regs <= 22/32 -> GUARANTEED 0 vector spills! */
static __attribute__((noinline)) void qsa_m_gqa4_fp16_pv_half_tile32_leaf(
    const uint16_t *const *v_f16_ptrs, const float *p_4x32, const float *alpha_4,
    uint32_t a_mask, uint32_t n_valid, int hi_half,
    float *acc_h0, float *acc_h1, float *acc_h2, float *acc_h3) {
    (void)a_mask;
    if (n_valid == 0u) return;
    HVX_Vector *da0 = (HVX_Vector *)acc_h0;
    HVX_Vector *da1 = (HVX_Vector *)acc_h1;
    HVX_Vector *da2 = (HVX_Vector *)acc_h2;
    HVX_Vector *da3 = (HVX_Vector *)acc_h3;
    HVX_Vector va0 = qsa_m_vsplat_f32(alpha_4[0]);
    HVX_Vector va1 = qsa_m_vsplat_f32(alpha_4[1]);
    HVX_Vector va2 = qsa_m_vsplat_f32(alpha_4[2]);
    HVX_Vector va3 = qsa_m_vsplat_f32(alpha_4[3]);
    HVX_Vector a00 = qsa_m_vmpy_sf(da0[0], va0), a01 = qsa_m_vmpy_sf(da0[1], va0), a02 = qsa_m_vmpy_sf(da0[2], va0), a03 = qsa_m_vmpy_sf(da0[3], va0);
    HVX_Vector a10 = qsa_m_vmpy_sf(da1[0], va1), a11 = qsa_m_vmpy_sf(da1[1], va1), a12 = qsa_m_vmpy_sf(da1[2], va1), a13 = qsa_m_vmpy_sf(da1[3], va1);
    HVX_Vector a20 = qsa_m_vmpy_sf(da2[0], va2), a21 = qsa_m_vmpy_sf(da2[1], va2), a22 = qsa_m_vmpy_sf(da2[2], va2), a23 = qsa_m_vmpy_sf(da2[3], va2);
    HVX_Vector a30 = qsa_m_vmpy_sf(da3[0], va3), a31 = qsa_m_vmpy_sf(da3[1], va3), a32 = qsa_m_vmpy_sf(da3[2], va3), a33 = qsa_m_vmpy_sf(da3[3], va3);

    const HVX_Vector v_one_hf = Q6_V_vsplat_R((int32_t)0x3C003C00u);
    const size_t eoff = hi_half ? 128u : 0u;
    const float *p0_row = p_4x32 +  0u;
    const float *p1_row = p_4x32 + 32u;
    const float *p2_row = p_4x32 + 64u;
    const float *p3_row = p_4x32 + 96u;
    for (uint32_t j = 0u; j < n_valid; j++) {
        const uint16_t *vj = v_f16_ptrs[j] + eoff;
        {
            HVX_VectorPair vw = Q6_Wqf32_vmpy_VhfVhf(*((const qsa_m_hvx_u_t *)(vj + 0u)), v_one_hf);
            HVX_VectorPair vs = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vw)),
                                                Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vw)), -4);
            HVX_Vector u0 = Q6_V_lo_W(vs), u1 = Q6_V_hi_W(vs);
            { HVX_Vector vp = qsa_m_vsplat_f32(p0_row[j]); a00 = qsa_m_vfma_sf(a00, u0, vp); a01 = qsa_m_vfma_sf(a01, u1, vp); }
            { HVX_Vector vp = qsa_m_vsplat_f32(p1_row[j]); a10 = qsa_m_vfma_sf(a10, u0, vp); a11 = qsa_m_vfma_sf(a11, u1, vp); }
            { HVX_Vector vp = qsa_m_vsplat_f32(p2_row[j]); a20 = qsa_m_vfma_sf(a20, u0, vp); a21 = qsa_m_vfma_sf(a21, u1, vp); }
            { HVX_Vector vp = qsa_m_vsplat_f32(p3_row[j]); a30 = qsa_m_vfma_sf(a30, u0, vp); a31 = qsa_m_vfma_sf(a31, u1, vp); }
        }
        {
            HVX_VectorPair vw = Q6_Wqf32_vmpy_VhfVhf(*((const qsa_m_hvx_u_t *)(vj + 64u)), v_one_hf);
            HVX_VectorPair vs = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vw)),
                                                Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vw)), -4);
            HVX_Vector u2 = Q6_V_lo_W(vs), u3 = Q6_V_hi_W(vs);
            { HVX_Vector vp = qsa_m_vsplat_f32(p0_row[j]); a02 = qsa_m_vfma_sf(a02, u2, vp); a03 = qsa_m_vfma_sf(a03, u3, vp); }
            { HVX_Vector vp = qsa_m_vsplat_f32(p1_row[j]); a12 = qsa_m_vfma_sf(a12, u2, vp); a13 = qsa_m_vfma_sf(a13, u3, vp); }
            { HVX_Vector vp = qsa_m_vsplat_f32(p2_row[j]); a22 = qsa_m_vfma_sf(a22, u2, vp); a23 = qsa_m_vfma_sf(a23, u3, vp); }
            { HVX_Vector vp = qsa_m_vsplat_f32(p3_row[j]); a32 = qsa_m_vfma_sf(a32, u2, vp); a33 = qsa_m_vfma_sf(a33, u3, vp); }
        }
    }
    da0[0] = a00; da0[1] = a01; da0[2] = a02; da0[3] = a03;
    da1[0] = a10; da1[1] = a11; da1[2] = a12; da1[3] = a13;
    da2[0] = a20; da2[1] = a21; da2[2] = a22; da2[3] = a23;
    da3[0] = a30; da3[1] = a31; da3[2] = a32; da3[3] = a33;
}

static __attribute__((noinline, unused)) void qsa_hvx_gqa8_4head_fp16_tile32_ptrs(
    const float *q_8x256, const uint16_t *const *k_f16_ptrs,
    const uint16_t *const *v_f16_ptrs, uint32_t n_valid,
    float scale, float *ml_buf_512b, float *acc_seq_8x256) {
    if (n_valid == 0u) return;
    float s4[128]   __attribute__((aligned(128)));
    float p4[128]   __attribute__((aligned(128)));
    float alpha4[4] __attribute__((aligned(16)));
    for (uint32_t hg = 0u; hg < 2u; hg++) {
        const uint32_t hb = hg * 4u;
        qsa_m_gqa4_fp16_qk_tile32_leaf(q_8x256 + (size_t)hb * 256u, k_f16_ptrs,
                                       n_valid, scale, s4);
        uint32_t fl = qsa_m_gqa4_sm_tile32_leaf(s4, n_valid,
                                                ml_buf_512b + hb,
                                                ml_buf_512b + 8u + hb,
                                                NULL, p4, alpha4);
        uint32_t a_mask = fl & 0xFu;
        if ((fl & 0x1Fu) == 0u) continue;
        float *ah0 = acc_seq_8x256 + (size_t)(hb + 0u) * 256u;
        float *ah1 = acc_seq_8x256 + (size_t)(hb + 1u) * 256u;
        float *ah2 = acc_seq_8x256 + (size_t)(hb + 2u) * 256u;
        float *ah3 = acc_seq_8x256 + (size_t)(hb + 3u) * 256u;
        qsa_m_gqa4_fp16_pv_half_tile32_leaf(v_f16_ptrs, p4, alpha4, a_mask, n_valid, 0,
                                            ah0, ah1, ah2, ah3);
        qsa_m_gqa4_fp16_pv_half_tile32_leaf(v_f16_ptrs, p4, alpha4, a_mask, n_valid, 1,
                                            ah0 + 128u, ah1 + 128u, ah2 + 128u, ah3 + 128u);
    }
}

/* =========================================================================
 * K5 (MobiInfer#400): 4-Vec Nibble-Packed Branchless Sparse Mask Classifier
 *   - Classifies 64 uint64_t KV tiles (4,096 tokens) in 4 HVX vectors at once:
 *     0 = EMPTY (skip QK/SM/PV/O), 1 = PARTIAL (masked), 2 = ALL_ONE (nomask!)
 *   - Also classifies 64-cell TileWeave tile masks in 4 HVX loads -> 32-bit
 *     nibble-packed 8-qt class word (4 bits/qt, #630 tail-capped <= 1!).
 * ========================================================================= */

static inline uint32_t qsa_m_hvx_qpred_to_u32(HVX_VectorPred q) {
    const HVX_Vector v_bitp = *((const HVX_Vector *)qsa_m_bitpos32);
    HVX_Vector v = Q6_V_vmux_QVV(q, v_bitp, Q6_V_vzero());
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v,  8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v,  4));
    return (uint32_t)Q6_R_vextract_VR(v, 0);
}

/* Classify 64 contiguous uint64_t KV tiles across q_cnt in [1..8] rows via 4-vec HVX!
 * Writes cls64[0..63] in {0=EMPTY, 1=PARTIAL, 2=ALL_ONE}, optional nib32[0..31] (nibble-packed),
 * and returns 64-bit bitmask of non-empty tiles (for fast __builtin_ctzll act_kts compaction!). */
static __attribute__((noinline, unused)) uint64_t qsa_m_hvx_classify_slab_64kt_4vec_leaf(
    const uint64_t *slab_row0, size_t row_stride_u64, uint32_t q_cnt,
    uint8_t *cls64_out, uint8_t *nib32_or_null) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one  = Q6_V_vsplat_R(1);
    const HVX_Vector v_two  = Q6_V_vsplat_R(2);
    const HVX_Vector v_ff   = Q6_V_vsplat_R(-1);
    HVX_Vector v_any0 = v_zero, v_any1 = v_zero, v_any2 = v_zero, v_any3 = v_zero;
    HVX_Vector v_all0 = v_ff,   v_all1 = v_ff,   v_all2 = v_ff,   v_all3 = v_ff;
    for (uint32_t qi = 0u; qi < q_cnt; qi++) {
        const uint8_t *rp = (const uint8_t *)(slab_row0 + (size_t)qi * row_stride_u64);
        HVX_Vector x0 = *((const qsa_m_hvx_u_t *)(rp +   0u));
        HVX_Vector x1 = *((const qsa_m_hvx_u_t *)(rp + 128u));
        HVX_Vector x2 = *((const qsa_m_hvx_u_t *)(rp + 256u));
        HVX_Vector x3 = *((const qsa_m_hvx_u_t *)(rp + 384u));
        v_any0 = Q6_V_vor_VV(v_any0, x0); v_all0 = Q6_V_vand_VV(v_all0, x0);
        v_any1 = Q6_V_vor_VV(v_any1, x1); v_all1 = Q6_V_vand_VV(v_all1, x1);
        v_any2 = Q6_V_vor_VV(v_any2, x2); v_all2 = Q6_V_vand_VV(v_all2, x2);
        v_any3 = Q6_V_vor_VV(v_any3, x3); v_all3 = Q6_V_vand_VV(v_all3, x3);
    }
    /* Deal (0,1) -> 32 tiles' lo32/hi32 words; deal (2,3) -> next 32 tiles! */
    HVX_VectorPair d_any01 = Q6_W_vdeal_VVR(v_any1, v_any0, -4);
    HVX_VectorPair d_all01 = Q6_W_vdeal_VVR(v_all1, v_all0, -4);
    HVX_VectorPair d_any23 = Q6_W_vdeal_VVR(v_any3, v_any2, -4);
    HVX_VectorPair d_all23 = Q6_W_vdeal_VVR(v_all3, v_all2, -4);

    HVX_Vector or01  = Q6_V_vor_VV(Q6_V_lo_W(d_any01), Q6_V_hi_W(d_any01));
    HVX_Vector and01 = Q6_V_vand_VV(Q6_V_lo_W(d_all01), Q6_V_hi_W(d_all01));
    HVX_Vector or23  = Q6_V_vor_VV(Q6_V_lo_W(d_any23), Q6_V_hi_W(d_any23));
    HVX_Vector and23 = Q6_V_vand_VV(Q6_V_lo_W(d_all23), Q6_V_hi_W(d_all23));

    HVX_VectorPred q_nz01 = Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(or01, v_zero));
    HVX_VectorPred q_ao01 = Q6_Q_vcmp_eq_VwVw(and01, v_ff);
    HVX_VectorPred q_nz23 = Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(or23, v_zero));
    HVX_VectorPred q_ao23 = Q6_Q_vcmp_eq_VwVw(and23, v_ff);

    HVX_Vector c01 = Q6_V_vmux_QVV(q_ao01, v_two, Q6_V_vmux_QVV(q_nz01, v_one, v_zero));
    HVX_Vector c23 = Q6_V_vmux_QVV(q_ao23, v_two, Q6_V_vmux_QVV(q_nz23, v_one, v_zero));
    HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(c23, c01);
    HVX_Vector b64 = Q6_Vb_vpack_VhVh_sat(v_zero, h01);

    uint8_t tmp128[128] __attribute__((aligned(128)));
    *((HVX_Vector *)tmp128) = b64;
    if (cls64_out) memcpy(cls64_out, tmp128, 64u);
    if (nib32_or_null) {
        const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0Fu);
        const HVX_Vector v_f0 = Q6_V_vsplat_R((int32_t)0xF0F0F0F0u);
        HVX_VectorPair dl = Q6_W_vdeal_VVR(v_zero, b64, -1);
        HVX_Vector nib = Q6_V_vor_VV(
            Q6_V_vand_VV(Q6_V_lo_W(dl), v_0f),
            Q6_V_vand_VV(Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_V_hi_W(dl), v_0f), 4), v_f0));
        *((HVX_Vector *)tmp128) = nib;
        memcpy(nib32_or_null, tmp128, 32u);
    }
    uint32_t lo_m = qsa_m_hvx_qpred_to_u32(q_nz01);
    uint32_t hi_m = qsa_m_hvx_qpred_to_u32(q_nz23);
    return ((uint64_t)hi_m << 32) | (uint64_t)lo_m;
}

/* Classify a 64-cell TileWeave KV tile in EXACTLY 4 HVX loads -> 32-bit nibble-packed 8-qt class!
 * Each qt nibble (bits [4*qt .. 4*qt+3]): 0=EMPTY, 1=PARTIAL, 2=ALL_ONE (only when kv_cnt==64!). */
static __attribute__((noinline, unused)) uint32_t qsa_m_hvx_classify_tw64_tile_4vec_leaf(
    const uint64_t *cq64_tile, uint32_t kv_cnt, uint32_t n_qt, uint8_t *qta_8_out) {
    uint64_t kt_any = 0ULL;
    uint64_t kt_all = ~0ULL;
    if (kv_cnt == 64u) {
        const uint8_t *bp = (const uint8_t *)cq64_tile;
        HVX_Vector v0 = *((const qsa_m_hvx_u_t *)(bp +   0u));
        HVX_Vector v1 = *((const qsa_m_hvx_u_t *)(bp + 128u));
        HVX_Vector v2 = *((const qsa_m_hvx_u_t *)(bp + 256u));
        HVX_Vector v3 = *((const qsa_m_hvx_u_t *)(bp + 384u));
        HVX_Vector vor_v  = Q6_V_vor_VV(Q6_V_vor_VV(v0, v1), Q6_V_vor_VV(v2, v3));
        HVX_Vector vand_v = Q6_V_vand_VV(Q6_V_vand_VV(v0, v1), Q6_V_vand_VV(v2, v3));
        /* Reduce 16 uint64_t lanes (8-byte stride) -> lane 0 (bytes 0..7)! */
        vor_v  = Q6_V_vor_VV(vor_v,   Q6_V_vror_VR(vor_v,  64));
        vand_v = Q6_V_vand_VV(vand_v, Q6_V_vror_VR(vand_v, 64));
        vor_v  = Q6_V_vor_VV(vor_v,   Q6_V_vror_VR(vor_v,  32));
        vand_v = Q6_V_vand_VV(vand_v, Q6_V_vror_VR(vand_v, 32));
        vor_v  = Q6_V_vor_VV(vor_v,   Q6_V_vror_VR(vor_v,  16));
        vand_v = Q6_V_vand_VV(vand_v, Q6_V_vror_VR(vand_v, 16));
        vor_v  = Q6_V_vor_VV(vor_v,   Q6_V_vror_VR(vor_v,   8));
        vand_v = Q6_V_vand_VV(vand_v, Q6_V_vror_VR(vand_v,  8));
        kt_any = ((uint64_t)(uint32_t)Q6_R_vextract_VR(vor_v,  4) << 32)
               | (uint64_t)(uint32_t)Q6_R_vextract_VR(vor_v,  0);
        kt_all = ((uint64_t)(uint32_t)Q6_R_vextract_VR(vand_v, 4) << 32)
               | (uint64_t)(uint32_t)Q6_R_vextract_VR(vand_v, 0);
    } else {
        /* Partial tail tile (kv_cnt < 64): NEVER allow ALL_ONE (MobiInfer#630 ironclad guard!). */
        kt_all = 0ULL;
        for (uint32_t j = 0u; j < kv_cnt; j++) kt_any |= cq64_tile[j];
    }
    uint32_t nib_packed = 0u;
    for (uint32_t qt = 0u; qt < 8u; qt++) {
        uint8_t cls = 0u;
        if (qt < n_qt) {
            const uint8_t any8 = (uint8_t)((kt_any >> (qt * 8u)) & 0xFFULL);
            const uint8_t all8 = (uint8_t)((kt_all >> (qt * 8u)) & 0xFFULL);
            if (any8 != 0u) cls = (all8 == 0xFFu && kv_cnt == 64u) ? 2u : 1u;
        }
        if (qta_8_out) qta_8_out[qt] = cls;
        nib_packed |= ((uint32_t)cls << (qt * 4u));
    }
    return nib_packed;
}

/* =========================================================================
 * K6 (MobiInfer#391/#601): L1D-Staged HVX TOP_K Threshold Emitter +
 *     2-Vec Threshold Pre-Filter + 4x vshuff Pack + VTCM-Staged EMIT_TOPK DMA!
 *   - 100% BIT-EXACT to qsa_heap_push_or_replace (score DESC, blk ASC, -0.0==+0.0, NaN last).
 *   - Replaces scalar 8-worker heap merges (up to ~20-29x faster on 4K-32K M=6/8!).
 *   - Bounded tie-band heap guarantees ZERO overflow even if all N scores are exact 0.0f!
 * ========================================================================= */

#define QSA_TOPK_CHUNK_VECS 64u /* 64 HVX vecs = 2,048 items = 8 KiB L1D-hot chunk! */

static inline HVX_Vector qsa_m_hvx_f32_to_ukey32_v(HVX_Vector v_u) {
    const HVX_Vector v_sign = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_absm = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf  = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_zero = Q6_V_vzero();
    HVX_VectorPred q_nan = Q6_Q_vcmp_gt_VuwVuw(Q6_V_vand_VV(v_u, v_absm), v_inf);
    HVX_VectorPred q_nz  = Q6_Q_vcmp_eq_VwVw(v_u, v_sign); /* -0.0f -> +0.0f */
    HVX_Vector u = Q6_V_vmux_QVV(q_nz, v_zero, v_u);
    HVX_VectorPred q_neg = Q6_Q_vcmp_gt_VwVw(v_zero, u);
    HVX_Vector k = Q6_V_vmux_QVV(q_neg, Q6_V_vnot_V(u), Q6_V_vxor_VV(u, v_sign));
    return Q6_V_vmux_QVV(q_nan, v_zero, k);
}

/* Convert N floats -> order-preserving uint32_t ukeys in 32-lane HVX (0 spills!). */
static __attribute__((noinline, unused)) void qsa_m_hvx_f32_to_ukey32_leaf(
    const float *scores, uint32_t n, uint32_t *ukeys_out) {
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        HVX_Vector vu = *((const qsa_m_hvx_u_t *)(scores + i));
        *((qsa_m_hvx_u_t *)(ukeys_out + i)) = qsa_m_hvx_f32_to_ukey32_v(vu);
    }
    for (; i < n; i++) {
        uint32_t u = 0u;
        memcpy(&u, &scores[i], 4u);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            ukeys_out[i] = 0u;
        } else {
            if (u == 0x80000000u) u = 0u;
            ukeys_out[i] = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        }
    }
}

/* 2-vec HVX threshold pre-filter on <= 64 scores: returns 64-bit mask where score >= thresh! */
static __attribute__((noinline, unused)) uint64_t qsa_m_hvx_filter64_ge_mask_leaf(
    const float *scores_64, uint32_t nb, float thresh) {
    uint32_t tu = 0u;
    memcpy(&tu, &thresh, 4u);
    uint32_t tk = 0u;
    if ((tu & 0x7FFFFFFFu) <= 0x7F800000u) {
        if (tu == 0x80000000u) tu = 0u;
        tk = (tu & 0x80000000u) ? ~tu : (tu ^ 0x80000000u);
    }
    const HVX_Vector v_tk   = Q6_V_vsplat_R((int32_t)tk);
    const HVX_Vector v_bitp = *((const HVX_Vector *)qsa_m_bitpos32);
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t lo_m = 0u, hi_m = 0u;
    if (nb >= 64u) {
        HVX_Vector k0 = qsa_m_hvx_f32_to_ukey32_v(*((const qsa_m_hvx_u_t *)(scores_64 +  0u)));
        HVX_Vector k1 = qsa_m_hvx_f32_to_ukey32_v(*((const qsa_m_hvx_u_t *)(scores_64 + 32u)));
        /* ukey >= tk iff !(tk > ukey) — 100% underflow-proof at tk == 0! */
        HVX_VectorPred q0 = Q6_Q_not_Q(Q6_Q_vcmp_gt_VuwVuw(v_tk, k0));
        HVX_VectorPred q1 = Q6_Q_not_Q(Q6_Q_vcmp_gt_VuwVuw(v_tk, k1));
        HVX_Vector b0 = Q6_V_vmux_QVV(q0, v_bitp, v_zero);
        HVX_Vector b1 = Q6_V_vmux_QVV(q1, v_bitp, v_zero);
        b0 = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0, 64)); b1 = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1, 64));
        b0 = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0, 32)); b1 = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1, 32));
        b0 = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0, 16)); b1 = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1, 16));
        b0 = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0,  8)); b1 = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1,  8));
        b0 = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0,  4)); b1 = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1,  4));
        lo_m = (uint32_t)Q6_R_vextract_VR(b0, 0);
        hi_m = (uint32_t)Q6_R_vextract_VR(b1, 0);
        return ((uint64_t)hi_m << 32) | (uint64_t)lo_m;
    }
    uint64_t m = 0ULL;
    for (uint32_t i = 0u; i < nb; i++) {
        uint32_t u = 0u;
        memcpy(&u, &scores_64[i], 4u);
        uint32_t k = 0u;
        if ((u & 0x7FFFFFFFu) <= 0x7F800000u) {
            if (u == 0x80000000u) u = 0u;
            k = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        }
        if (k >= tk) m |= (1ULL << i);
    }
    return m;
}

/* 2-vec HVX threshold pre-filter on <= 64 scores: returns 64-bit mask where score <= thresh (drop mode)! */
static __attribute__((noinline, unused)) uint64_t qsa_m_hvx_filter64_le_mask_leaf(
    const float *scores_64, uint32_t nb, float thresh) {
    uint32_t tu = 0u;
    memcpy(&tu, &thresh, 4u);
    uint32_t tk = 0u;
    if ((tu & 0x7FFFFFFFu) <= 0x7F800000u) {
        if (tu == 0x80000000u) tu = 0u;
        tk = (tu & 0x80000000u) ? ~tu : (tu ^ 0x80000000u);
    }
    const HVX_Vector v_tk   = Q6_V_vsplat_R((int32_t)tk);
    const HVX_Vector v_bitp = *((const HVX_Vector *)qsa_m_bitpos32);
    const HVX_Vector v_zero = Q6_V_vzero();
    if (nb >= 64u) {
        HVX_Vector k0 = qsa_m_hvx_f32_to_ukey32_v(*((const qsa_m_hvx_u_t *)(scores_64 +  0u)));
        HVX_Vector k1 = qsa_m_hvx_f32_to_ukey32_v(*((const qsa_m_hvx_u_t *)(scores_64 + 32u)));
        HVX_VectorPred q0 = Q6_Q_not_Q(Q6_Q_vcmp_gt_VuwVuw(k0, v_tk));
        HVX_VectorPred q1 = Q6_Q_not_Q(Q6_Q_vcmp_gt_VuwVuw(k1, v_tk));
        HVX_Vector b0 = Q6_V_vmux_QVV(q0, v_bitp, v_zero);
        HVX_Vector b1 = Q6_V_vmux_QVV(q1, v_bitp, v_zero);
        b0 = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0, 64)); b1 = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1, 64));
        b0 = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0, 32)); b1 = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1, 32));
        b0 = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0, 16)); b1 = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1, 16));
        b0 = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0,  8)); b1 = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1,  8));
        b0 = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0,  4)); b1 = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1,  4));
        uint32_t lo_m = (uint32_t)Q6_R_vextract_VR(b0, 0);
        uint32_t hi_m = (uint32_t)Q6_R_vextract_VR(b1, 0);
        return ((uint64_t)hi_m << 32) | (uint64_t)lo_m;
    }
    uint64_t m = 0ULL;
    for (uint32_t i = 0u; i < nb; i++) {
        uint32_t u = 0u;
        memcpy(&u, &scores_64[i], 4u);
        uint32_t k = 0u;
        if ((u & 0x7FFFFFFFu) <= 0x7F800000u) {
            if (u == 0x80000000u) u = 0u;
            k = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        }
        if (k <= tk) m |= (1ULL << i);
    }
    return m;
}

/* 4x vshuff interleaved SOA (scores[n], blks[n]) -> AOS (score, blk) pairs (MobiInfer#601)! */
static __attribute__((noinline, unused)) void qsa_m_hvx_pack4_vshuff_aos_leaf(
    const float *scores, const uint32_t *blks, uint32_t n, void *aos_dst) {
    uint32_t *dst = (uint32_t *)aos_dst;
    uint32_t i = 0u;
    for (; i + 128u <= n; i += 128u) {
        HVX_Vector s0 = *((const qsa_m_hvx_u_t *)(scores + i +  0u));
        HVX_Vector b0 = *((const qsa_m_hvx_u_t *)(blks   + i +  0u));
        HVX_Vector s1 = *((const qsa_m_hvx_u_t *)(scores + i + 32u));
        HVX_Vector b1 = *((const qsa_m_hvx_u_t *)(blks   + i + 32u));
        HVX_Vector s2 = *((const qsa_m_hvx_u_t *)(scores + i + 64u));
        HVX_Vector b2 = *((const qsa_m_hvx_u_t *)(blks   + i + 64u));
        HVX_Vector s3 = *((const qsa_m_hvx_u_t *)(scores + i + 96u));
        HVX_Vector b3 = *((const qsa_m_hvx_u_t *)(blks   + i + 96u));
        HVX_VectorPair p0 = Q6_W_vshuff_VVR(b0, s0, -4);
        HVX_VectorPair p1 = Q6_W_vshuff_VVR(b1, s1, -4);
        HVX_VectorPair p2 = Q6_W_vshuff_VVR(b2, s2, -4);
        HVX_VectorPair p3 = Q6_W_vshuff_VVR(b3, s3, -4);
        *((qsa_m_hvx_u_t *)(dst + 2u * i +   0u)) = Q6_V_lo_W(p0);
        *((qsa_m_hvx_u_t *)(dst + 2u * i +  32u)) = Q6_V_hi_W(p0);
        *((qsa_m_hvx_u_t *)(dst + 2u * i +  64u)) = Q6_V_lo_W(p1);
        *((qsa_m_hvx_u_t *)(dst + 2u * i +  96u)) = Q6_V_hi_W(p1);
        *((qsa_m_hvx_u_t *)(dst + 2u * i + 128u)) = Q6_V_lo_W(p2);
        *((qsa_m_hvx_u_t *)(dst + 2u * i + 160u)) = Q6_V_hi_W(p2);
        *((qsa_m_hvx_u_t *)(dst + 2u * i + 192u)) = Q6_V_lo_W(p3);
        *((qsa_m_hvx_u_t *)(dst + 2u * i + 224u)) = Q6_V_hi_W(p3);
    }
    for (; i + 32u <= n; i += 32u) {
        HVX_Vector s0 = *((const qsa_m_hvx_u_t *)(scores + i));
        HVX_Vector b0 = *((const qsa_m_hvx_u_t *)(blks   + i));
        HVX_VectorPair p0 = Q6_W_vshuff_VVR(b0, s0, -4);
        *((qsa_m_hvx_u_t *)(dst + 2u * i +  0u)) = Q6_V_lo_W(p0);
        *((qsa_m_hvx_u_t *)(dst + 2u * i + 32u)) = Q6_V_hi_W(p0);
    }
    for (; i < n; i++) {
        uint32_t su = 0u;
        memcpy(&su, &scores[i], 4u);
        dst[2u * i + 0u] = su;
        dst[2u * i + 1u] = blks[i];
    }
}

/* =========================================================================
 * MobiInfer#806 Clean-Room 2-Bit HVX Top-K Search (k16/k32, BR_MAX=32) +
 * Pairwise vdeal(-2/-4) Dual-Threshold Mask Packer (0 HVX spills, 3-arch!)
 * ========================================================================= */
#if defined(__HVX__) && (__HVX_LENGTH__ == 128)
static const uint16_t qsa_m_bit16_lut[64] __attribute__((aligned(128))) = {
    1u<<0, 1u<<1, 1u<<2,  1u<<3,  1u<<4,  1u<<5,  1u<<6,  1u<<7,
    1u<<8, 1u<<9, 1u<<10, 1u<<11, 1u<<12, 1u<<13, 1u<<14, 1u<<15,
    1u<<0, 1u<<1, 1u<<2,  1u<<3,  1u<<4,  1u<<5,  1u<<6,  1u<<7,
    1u<<8, 1u<<9, 1u<<10, 1u<<11, 1u<<12, 1u<<13, 1u<<14, 1u<<15,
    1u<<0, 1u<<1, 1u<<2,  1u<<3,  1u<<4,  1u<<5,  1u<<6,  1u<<7,
    1u<<8, 1u<<9, 1u<<10, 1u<<11, 1u<<12, 1u<<13, 1u<<14, 1u<<15,
    1u<<0, 1u<<1, 1u<<2,  1u<<3,  1u<<4,  1u<<5,  1u<<6,  1u<<7,
    1u<<8, 1u<<9, 1u<<10, 1u<<11, 1u<<12, 1u<<13, 1u<<14, 1u<<15,
};

static inline uint32_t qsa_m_hvx_hsum_u32(HVX_Vector v) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v,  4));
    return (uint32_t)Q6_R_vextract_VR(v, 0);
}

static inline uint32_t qsa_m_hvx_hsum_u16(HVX_Vector v) {
    HVX_VectorPair vp = Q6_Wuw_vunpack_Vuh(v);
    return qsa_m_hvx_hsum_u32(Q6_Vw_vadd_VwVw(Q6_V_lo_W(vp), Q6_V_hi_W(vp)));
}

static inline uint32_t qsa_m_hvx_hmin_s32_as_u32(HVX_Vector s) {
    s = Q6_Vw_vmin_VwVw(s, Q6_V_vror_VR(s, 64));
    s = Q6_Vw_vmin_VwVw(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vw_vmin_VwVw(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vw_vmin_VwVw(s, Q6_V_vror_VR(s,  8));
    s = Q6_Vw_vmin_VwVw(s, Q6_V_vror_VR(s,  4));
    return ((uint32_t)Q6_R_vextract_VR(s, 0)) ^ 0x80000000u;
}

static inline uint32_t qsa_m_hvx_hmax_s32_as_u32(HVX_Vector s) {
    s = Q6_Vw_vmax_VwVw(s, Q6_V_vror_VR(s, 64));
    s = Q6_Vw_vmax_VwVw(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vw_vmax_VwVw(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vw_vmax_VwVw(s, Q6_V_vror_VR(s,  8));
    s = Q6_Vw_vmax_VwVw(s, Q6_V_vror_VR(s,  4));
    return ((uint32_t)Q6_R_vextract_VR(s, 0)) ^ 0x80000000u;
}

/* Single-pass HVX f32 -> order-preserving ukey32 + optional upper-16 k16 + min/max.
 * Zero-pads trailing lanes up to align64(n) so 64-lane k16 and 32-lane k32 scans never
 * read out of bounds or inflate counts for any threshold >= 1. (0 HVX spills!) */
static __attribute__((noinline, unused)) void qsa_m_hvx_f32_to_ukey_minmax_leaf(
    const float *restrict scores, uint32_t n,
    uint32_t *restrict ukeys_out, uint16_t *restrict k16_opt,
    uint32_t *out_min, uint32_t *out_max) {
    const HVX_Vector vsign = Q6_V_vsplat_R((int32_t)0x80000000u);
    HVX_Vector vmin_s = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector vmax_s = Q6_V_vsplat_R((int32_t)0x80000000u);
    uint32_t i = 0u;
    if (k16_opt != NULL) {
        for (; i + 64u <= n; i += 64u) {
            HVX_Vector k0 = qsa_m_hvx_f32_to_ukey32_v(*((const qsa_m_hvx_u_t *)(scores + i)));
            HVX_Vector k1 = qsa_m_hvx_f32_to_ukey32_v(*((const qsa_m_hvx_u_t *)(scores + i + 32u)));
            *((qsa_m_hvx_u_t *)(ukeys_out + i))       = k0;
            *((qsa_m_hvx_u_t *)(ukeys_out + i + 32u)) = k1;
            *((qsa_m_hvx_u_t *)(k16_opt + i))         = Q6_Vh_vpacko_VwVw(k1, k0);
            HVX_Vector s0 = Q6_V_vxor_VV(k0, vsign);
            HVX_Vector s1 = Q6_V_vxor_VV(k1, vsign);
            vmin_s = Q6_Vw_vmin_VwVw(vmin_s, Q6_Vw_vmin_VwVw(s0, s1));
            vmax_s = Q6_Vw_vmax_VwVw(vmax_s, Q6_Vw_vmax_VwVw(s0, s1));
        }
    } else {
        for (; i + 32u <= n; i += 32u) {
            HVX_Vector k0 = qsa_m_hvx_f32_to_ukey32_v(*((const qsa_m_hvx_u_t *)(scores + i)));
            *((qsa_m_hvx_u_t *)(ukeys_out + i)) = k0;
            HVX_Vector s0 = Q6_V_vxor_VV(k0, vsign);
            vmin_s = Q6_Vw_vmin_VwVw(vmin_s, s0);
            vmax_s = Q6_Vw_vmax_VwVw(vmax_s, s0);
        }
    }
    uint32_t mn = (i > 0u) ? qsa_m_hvx_hmin_s32_as_u32(vmin_s) : 0xFFFFFFFFu;
    uint32_t mx = (i > 0u) ? qsa_m_hvx_hmax_s32_as_u32(vmax_s) : 0u;
    for (; i < n; ++i) {
        uint32_t u = 0u;
        memcpy(&u, &scores[i], 4u);
        uint32_t uk;
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            uk = 0u;
        } else {
            if (u == 0x80000000u) u = 0u;
            uk = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        }
        ukeys_out[i] = uk;
        if (k16_opt != NULL) k16_opt[i] = (uint16_t)(uk >> 16);
        if (uk < mn) mn = uk;
        if (uk > mx) mx = uk;
    }
    const uint32_t n_pad64 = (n + 63u) & ~63u;
    for (; i < n_pad64; ++i) {
        ukeys_out[i] = 0u;
        if (k16_opt != NULL) k16_opt[i] = 0u;
    }
    *out_min = mn;
    *out_max = mx;
}

static inline HVX_Vector qsa_m_hvx_fold_or_h(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(b, a, -2);
    return Q6_V_vor_VV(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static inline HVX_Vector qsa_m_hvx_fold_or_w(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(b, a, -4);
    return Q6_V_vor_VV(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static inline void qsa_m_hvx_masks16_pair_4(
    const uint16_t *restrict k16p, HVX_Vector v_lo_m1, HVX_Vector v_hi, HVX_Vector v_b16,
    HVX_Vector *out_ge, HVX_Vector *out_ab) {
    HVX_Vector kv0 = *((const qsa_m_hvx_u_t *)(k16p +   0u));
    HVX_Vector kv1 = *((const qsa_m_hvx_u_t *)(k16p +  64u));
    HVX_Vector g0  = qsa_m_hvx_fold_or_h(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv0, v_lo_m1), v_b16),
                                         Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv1, v_lo_m1), v_b16));
    HVX_Vector a0  = qsa_m_hvx_fold_or_h(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv0, v_hi), v_b16),
                                         Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv1, v_hi), v_b16));
    HVX_Vector kv2 = *((const qsa_m_hvx_u_t *)(k16p + 128u));
    HVX_Vector kv3 = *((const qsa_m_hvx_u_t *)(k16p + 192u));
    HVX_Vector g1  = qsa_m_hvx_fold_or_h(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv2, v_lo_m1), v_b16),
                                         Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv3, v_lo_m1), v_b16));
    HVX_Vector a1  = qsa_m_hvx_fold_or_h(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv2, v_hi), v_b16),
                                         Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(kv3, v_hi), v_b16));
    *out_ge = qsa_m_hvx_fold_or_h(g0, g1);
    *out_ab = qsa_m_hvx_fold_or_h(a0, a1);
}

/* 64-lane uint16 pairwise-folded dual-threshold mask packer: 16 k16 vecs (1,024 elems)
 * -> 32 uint32 masks (out_ge: k16 > lo16_m1, out_ab: k16 > hi16). 0 HVX spills! */
static __attribute__((noinline, unused)) void qsa_m_hvx_masks16_pair_1024_leaf(
    const uint16_t *restrict k16_base, uint32_t lo16_m1, uint32_t hi16,
    uint32_t *restrict out_ge32, uint32_t *restrict out_ab32) {
    const HVX_Vector v_lo_m1 = Q6_Vh_vsplat_R((int16_t)lo16_m1);
    const HVX_Vector v_hi    = Q6_Vh_vsplat_R((int16_t)hi16);
    const HVX_Vector v_b16   = *(const HVX_Vector *)qsa_m_bit16_lut;
    HVX_Vector g0, a0, g1, a1, g2, a2, g3, a3;
    qsa_m_hvx_masks16_pair_4(k16_base +   0u, v_lo_m1, v_hi, v_b16, &g0, &a0);
    qsa_m_hvx_masks16_pair_4(k16_base + 256u, v_lo_m1, v_hi, v_b16, &g1, &a1);
    HVX_Vector gl = qsa_m_hvx_fold_or_h(g0, g1);
    HVX_Vector al = qsa_m_hvx_fold_or_h(a0, a1);
    qsa_m_hvx_masks16_pair_4(k16_base + 512u, v_lo_m1, v_hi, v_b16, &g2, &a2);
    qsa_m_hvx_masks16_pair_4(k16_base + 768u, v_lo_m1, v_hi, v_b16, &g3, &a3);
    HVX_Vector gh = qsa_m_hvx_fold_or_h(g2, g3);
    HVX_Vector ah = qsa_m_hvx_fold_or_h(a2, a3);
    *((qsa_m_hvx_u_t *)out_ge32) = qsa_m_hvx_fold_or_h(gl, gh);
    *((qsa_m_hvx_u_t *)out_ab32) = qsa_m_hvx_fold_or_h(al, ah);
}

static inline void qsa_m_hvx_masks32_pair_8(
    const uint32_t *restrict k32p, HVX_Vector v_lo_m1, HVX_Vector v_hi, HVX_Vector v_b32,
    HVX_Vector *out_ge, HVX_Vector *out_ab) {
    HVX_Vector gl, al, gh, ah;
    {
        HVX_Vector kv0 = *((const qsa_m_hvx_u_t *)(k32p +   0u));
        HVX_Vector kv1 = *((const qsa_m_hvx_u_t *)(k32p +  32u));
        HVX_Vector g0  = qsa_m_hvx_fold_or_w(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv0, v_lo_m1), v_b32),
                                             Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv1, v_lo_m1), v_b32));
        HVX_Vector a0  = qsa_m_hvx_fold_or_w(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv0, v_hi), v_b32),
                                             Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv1, v_hi), v_b32));
        HVX_Vector kv2 = *((const qsa_m_hvx_u_t *)(k32p +  64u));
        HVX_Vector kv3 = *((const qsa_m_hvx_u_t *)(k32p +  96u));
        HVX_Vector g1  = qsa_m_hvx_fold_or_w(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv2, v_lo_m1), v_b32),
                                             Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv3, v_lo_m1), v_b32));
        HVX_Vector a1  = qsa_m_hvx_fold_or_w(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv2, v_hi), v_b32),
                                             Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv3, v_hi), v_b32));
        gl = qsa_m_hvx_fold_or_w(g0, g1);
        al = qsa_m_hvx_fold_or_w(a0, a1);
    }
    {
        HVX_Vector kv4 = *((const qsa_m_hvx_u_t *)(k32p + 128u));
        HVX_Vector kv5 = *((const qsa_m_hvx_u_t *)(k32p + 160u));
        HVX_Vector g2  = qsa_m_hvx_fold_or_w(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv4, v_lo_m1), v_b32),
                                             Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv5, v_lo_m1), v_b32));
        HVX_Vector a2  = qsa_m_hvx_fold_or_w(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv4, v_hi), v_b32),
                                             Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv5, v_hi), v_b32));
        HVX_Vector kv6 = *((const qsa_m_hvx_u_t *)(k32p + 192u));
        HVX_Vector kv7 = *((const qsa_m_hvx_u_t *)(k32p + 224u));
        HVX_Vector g3  = qsa_m_hvx_fold_or_w(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv6, v_lo_m1), v_b32),
                                             Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv7, v_lo_m1), v_b32));
        HVX_Vector a3  = qsa_m_hvx_fold_or_w(Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv6, v_hi), v_b32),
                                             Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(kv7, v_hi), v_b32));
        gh = qsa_m_hvx_fold_or_w(g2, g3);
        ah = qsa_m_hvx_fold_or_w(a2, a3);
    }
    *out_ge = qsa_m_hvx_fold_or_w(gl, gh);
    *out_ab = qsa_m_hvx_fold_or_w(al, ah);
}

/* 32-lane uint32 pairwise-folded dual-threshold mask packer: 32 k32 vecs (1,024 elems)
 * -> 32 uint32 masks (out_ge: ukey > lo_m1, out_ab: ukey > hi). 0 HVX spills! */
static __attribute__((noinline, unused)) void qsa_m_hvx_masks32_pair_1024_leaf(
    const uint32_t *restrict k32_base, uint32_t lo_m1, uint32_t hi,
    uint32_t *restrict out_ge32, uint32_t *restrict out_ab32) {
    const HVX_Vector v_lo_m1 = Q6_V_vsplat_R((int32_t)lo_m1);
    const HVX_Vector v_hi    = Q6_V_vsplat_R((int32_t)hi);
    const HVX_Vector v_b32   = *(const HVX_Vector *)qsa_m_bitpos32;
    HVX_Vector gl, al, gh, ah;
    {
        HVX_Vector g0, a0, g1, a1;
        qsa_m_hvx_masks32_pair_8(k32_base +   0u, v_lo_m1, v_hi, v_b32, &g0, &a0);
        qsa_m_hvx_masks32_pair_8(k32_base + 256u, v_lo_m1, v_hi, v_b32, &g1, &a1);
        gl = qsa_m_hvx_fold_or_w(g0, g1);
        al = qsa_m_hvx_fold_or_w(a0, a1);
    }
    {
        HVX_Vector g2, a2, g3, a3;
        qsa_m_hvx_masks32_pair_8(k32_base + 512u, v_lo_m1, v_hi, v_b32, &g2, &a2);
        qsa_m_hvx_masks32_pair_8(k32_base + 768u, v_lo_m1, v_hi, v_b32, &g3, &a3);
        gh = qsa_m_hvx_fold_or_w(g2, g3);
        ah = qsa_m_hvx_fold_or_w(a2, a3);
    }
    *((qsa_m_hvx_u_t *)out_ge32) = qsa_m_hvx_fold_or_w(gl, gh);
    *((qsa_m_hvx_u_t *)out_ab32) = qsa_m_hvx_fold_or_w(al, ah);
}

typedef struct {
    uint32_t thr;
    uint32_t hi;
    uint32_t cnt_gt_hi;
    int      stop_bit;
    int      exact_match;
} qsa_m_topk_bracket_t;

/* 2-bit (4-way, 3-threshold) pure-HVX threshold search on k16 (bits 31..16) & ukey32 (bits 15..0).
 * Early-exits on exact match (cnt == k_cap) or tight bracket (cnt_ge_lo - cnt_gt_hi <= 32).
 * Isolated as noinline leaf so zero HVX vectors stay live across caller loops! */
static __attribute__((noinline, unused)) void qsa_m_hvx_topk_search_2bit_leaf(
    const uint32_t *restrict uk, const uint16_t *restrict k16_opt,
    uint32_t n, uint32_t k_cap, uint32_t min_k, uint32_t max_k,
    qsa_m_topk_bracket_t *out_br) {
    enum { QSA_TOPK_BR_MAX = 32 };
    const uint32_t n_pad64  = (n + 63u) & ~63u;
    const uint32_t n_vecs16 = n_pad64 >> 6;
    const uint32_t n_vecs32 = n_pad64 >> 5;
    const int      have_k16 = (k16_opt != NULL && n_vecs16 <= 65535u) ? 1 : 0;
    const uint32_t diff     = min_k ^ max_k;
    const int      top_bit  = 31 - __builtin_clz(diff);
    uint32_t thr       = (top_bit == 31) ? 0u : (min_k & ~((1u << (top_bit + 1)) - 1u));
    uint32_t hi        = (top_bit == 31) ? 0xFFFFFFFFu : (thr | ((1u << (top_bit + 1)) - 1u));
    uint32_t cnt_ge_lo = n;
    uint32_t cnt_gt_hi = 0u;
    int      stop_bit  = -1;
    int      exact_m   = 0;

    const HVX_Vector v_one   = Q6_V_vsplat_R(1);
    const HVX_Vector v_one16 = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_zero  = Q6_V_vzero();

    for (int bit = top_bit; bit >= 0; ) {
        const int width  = (bit >= 17 || (bit >= 1 && bit < 16)) ? 2 : 1;
        const int lo_bit = bit - (width - 1);
        const uint32_t base = thr;

        if (width == 1) {
            const uint32_t cand = base | (1u << lo_bit);
            if (cand > max_k) {
                hi = cand - 1u;
                cnt_gt_hi = 0u;
                bit -= 1;
                continue;
            }
            if (cand <= min_k) {
                thr = cand;
                cnt_ge_lo = n;
                if (lo_bit > 0 && thr > 0u && cnt_gt_hi > 0u &&
                    (cnt_ge_lo - cnt_gt_hi) <= QSA_TOPK_BR_MAX) {
                    stop_bit = lo_bit;
                    break;
                }
                bit -= 1;
                continue;
            }
            uint32_t cnt;
            if (lo_bit >= 16 && have_k16) {
                const HVX_Vector vc = Q6_Vh_vsplat_R((int16_t)((cand >> 16) - 1u));
                HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
                uint32_t j = 0u;
                for (; j + 3u < n_vecs16; j += 4u) {
                    HVX_Vector x0 = *((const qsa_m_hvx_u_t *)(k16_opt + (size_t)(j + 0u) * 64u));
                    HVX_Vector x1 = *((const qsa_m_hvx_u_t *)(k16_opt + (size_t)(j + 1u) * 64u));
                    HVX_Vector x2 = *((const qsa_m_hvx_u_t *)(k16_opt + (size_t)(j + 2u) * 64u));
                    HVX_Vector x3 = *((const qsa_m_hvx_u_t *)(k16_opt + (size_t)(j + 3u) * 64u));
                    a0 = Q6_Vh_vadd_VhVh(a0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(x0, vc), v_one16));
                    a1 = Q6_Vh_vadd_VhVh(a1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(x1, vc), v_one16));
                    a2 = Q6_Vh_vadd_VhVh(a2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(x2, vc), v_one16));
                    a3 = Q6_Vh_vadd_VhVh(a3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(x3, vc), v_one16));
                }
                for (; j < n_vecs16; ++j) {
                    HVX_Vector x0 = *((const qsa_m_hvx_u_t *)(k16_opt + (size_t)j * 64u));
                    a0 = Q6_Vh_vadd_VhVh(a0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(x0, vc), v_one16));
                }
                cnt = qsa_m_hvx_hsum_u16(Q6_Vh_vadd_VhVh(
                    Q6_Vh_vadd_VhVh(a0, a1), Q6_Vh_vadd_VhVh(a2, a3)));
            } else {
                const HVX_Vector vc = Q6_V_vsplat_R((int32_t)(cand - 1u));
                HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
                uint32_t j = 0u;
                for (; j + 3u < n_vecs32; j += 4u) {
                    HVX_Vector x0 = *((const qsa_m_hvx_u_t *)(uk + (size_t)(j + 0u) * 32u));
                    HVX_Vector x1 = *((const qsa_m_hvx_u_t *)(uk + (size_t)(j + 1u) * 32u));
                    HVX_Vector x2 = *((const qsa_m_hvx_u_t *)(uk + (size_t)(j + 2u) * 32u));
                    HVX_Vector x3 = *((const qsa_m_hvx_u_t *)(uk + (size_t)(j + 3u) * 32u));
                    a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(x0, vc), v_one));
                    a1 = Q6_Vw_vadd_VwVw(a1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(x1, vc), v_one));
                    a2 = Q6_Vw_vadd_VwVw(a2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(x2, vc), v_one));
                    a3 = Q6_Vw_vadd_VwVw(a3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(x3, vc), v_one));
                }
                for (; j < n_vecs32; ++j) {
                    HVX_Vector x0 = *((const qsa_m_hvx_u_t *)(uk + (size_t)j * 32u));
                    a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(x0, vc), v_one));
                }
                cnt = qsa_m_hvx_hsum_u32(Q6_Vw_vadd_VwVw(
                    Q6_Vw_vadd_VwVw(a0, a1), Q6_Vw_vadd_VwVw(a2, a3)));
            }
            if (cnt >= k_cap) {
                thr = cand;
                cnt_ge_lo = cnt;
                if (cnt == k_cap) { exact_m = 1; break; }
            } else {
                hi = cand - 1u;
                cnt_gt_hi = cnt;
            }
        } else {
            const uint32_t t1 = base | (1u << lo_bit);
            const uint32_t t2 = base | (2u << lo_bit);
            const uint32_t t3 = base | (3u << lo_bit);
            uint32_t c1, c2, c3;
            const int any = (t1 > min_k && t1 <= max_k) ||
                            (t2 > min_k && t2 <= max_k) ||
                            (t3 > min_k && t3 <= max_k);
            if (!any) {
                c1 = (t1 <= min_k) ? n : 0u;
                c2 = (t2 <= min_k) ? n : 0u;
                c3 = (t3 <= min_k) ? n : 0u;
            } else if (lo_bit >= 16 && have_k16) {
                const HVX_Vector vt1 = Q6_Vh_vsplat_R((int16_t)((t1 >> 16) - 1u));
                const HVX_Vector vt2 = Q6_Vh_vsplat_R((int16_t)((t2 >> 16) - 1u));
                const HVX_Vector vt3 = Q6_Vh_vsplat_R((int16_t)((t3 >> 16) - 1u));
                HVX_Vector a1 = v_zero, a2 = v_zero, a3 = v_zero;
                for (uint32_t j = 0u; j < n_vecs16; ++j) {
                    const HVX_Vector x = *((const qsa_m_hvx_u_t *)(k16_opt + (size_t)j * 64u));
                    a1 = Q6_Vh_vadd_VhVh(a1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(x, vt1), v_one16));
                    a2 = Q6_Vh_vadd_VhVh(a2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(x, vt2), v_one16));
                    a3 = Q6_Vh_vadd_VhVh(a3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuhVuh(x, vt3), v_one16));
                }
                c1 = (t1 <= min_k) ? n : ((t1 > max_k) ? 0u : qsa_m_hvx_hsum_u16(a1));
                c2 = (t2 <= min_k) ? n : ((t2 > max_k) ? 0u : qsa_m_hvx_hsum_u16(a2));
                c3 = (t3 <= min_k) ? n : ((t3 > max_k) ? 0u : qsa_m_hvx_hsum_u16(a3));
            } else {
                const HVX_Vector vt1 = Q6_V_vsplat_R((int32_t)(t1 - 1u));
                const HVX_Vector vt2 = Q6_V_vsplat_R((int32_t)(t2 - 1u));
                const HVX_Vector vt3 = Q6_V_vsplat_R((int32_t)(t3 - 1u));
                HVX_Vector a1 = v_zero, a2 = v_zero, a3 = v_zero;
                for (uint32_t j = 0u; j < n_vecs32; ++j) {
                    const HVX_Vector x = *((const qsa_m_hvx_u_t *)(uk + (size_t)j * 32u));
                    a1 = Q6_Vw_vadd_VwVw(a1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(x, vt1), v_one));
                    a2 = Q6_Vw_vadd_VwVw(a2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(x, vt2), v_one));
                    a3 = Q6_Vw_vadd_VwVw(a3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(x, vt3), v_one));
                }
                c1 = (t1 <= min_k) ? n : ((t1 > max_k) ? 0u : qsa_m_hvx_hsum_u32(a1));
                c2 = (t2 <= min_k) ? n : ((t2 > max_k) ? 0u : qsa_m_hvx_hsum_u32(a2));
                c3 = (t3 <= min_k) ? n : ((t3 > max_k) ? 0u : qsa_m_hvx_hsum_u32(a3));
            }

            if (c3 >= k_cap) {
                thr = t3; cnt_ge_lo = c3;
                if (c3 == k_cap) { exact_m = 1; break; }
            } else if (c2 >= k_cap) {
                thr = t2; cnt_ge_lo = c2; hi = t3 - 1u; cnt_gt_hi = c3;
                if (c2 == k_cap) { exact_m = 1; break; }
            } else if (c1 >= k_cap) {
                thr = t1; cnt_ge_lo = c1; hi = t2 - 1u; cnt_gt_hi = c2;
                if (c1 == k_cap) { exact_m = 1; break; }
            } else {
                hi = t1 - 1u; cnt_gt_hi = c1;
            }
        }
        if (lo_bit > 0 && thr > 0u && cnt_gt_hi > 0u &&
            (cnt_ge_lo - cnt_gt_hi) <= QSA_TOPK_BR_MAX) {
            stop_bit = lo_bit;
            break;
        }
        bit -= width;
    }

    out_br->thr         = thr;
    out_br->hi          = hi;
    out_br->cnt_gt_hi   = cnt_gt_hi;
    out_br->stop_bit    = stop_bit;
    out_br->exact_match = exact_m;
}
#endif /* __HVX__ && __HVX_LENGTH__ == 128 */
#endif /* __hexagon__ */

/* =========================================================================
 * Portable C11 + Dual-Target Implementations for K4 (#604), K5 (#400),
 * and K6 (#391/#601/#806) — Exact Bit-Parity on Host-Ref AND Hexagon DSP!
 * ========================================================================= */

static inline uint32_t qsa_m_f32_to_ukey32_scalar(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static inline int qsa_m_ukey_cand_worse(uint32_t ka, uint32_t ba, uint32_t kb, uint32_t bb) {
    return (ka < kb) || (ka == kb && ba > bb);
}

/* Bounded min-heap on (ukey DESC, blk ASC) for exact bracket resolution (zero overflow!). */
static inline void qsa_m_tie_heap_push(uint32_t *h_uk, uint32_t *h_blk, float *h_sc,
                                       uint32_t *hsz, uint32_t cap,
                                       uint32_t uk, uint32_t blk, float sc) {
    if (cap == 0u) return;
    uint32_t n = *hsz;
    if (n < cap) {
        uint32_t i = n++;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1;
            if (!qsa_m_ukey_cand_worse(uk, blk, h_uk[p], h_blk[p])) break;
            h_uk[i] = h_uk[p]; h_blk[i] = h_blk[p]; h_sc[i] = h_sc[p];
            i = p;
        }
        h_uk[i] = uk; h_blk[i] = blk; h_sc[i] = sc;
        *hsz = n;
        return;
    }
    if (!qsa_m_ukey_cand_worse(h_uk[0], h_blk[0], uk, blk)) return;
    uint32_t i = 0u;
    for (;;) {
        uint32_t l = (i << 1) + 1u;
        if (l >= n) break;
        uint32_t r = l + 1u;
        uint32_t w = (r < n && qsa_m_ukey_cand_worse(h_uk[r], h_blk[r], h_uk[l], h_blk[l])) ? r : l;
        if (!qsa_m_ukey_cand_worse(h_uk[w], h_blk[w], uk, blk)) break;
        h_uk[i] = h_uk[w]; h_blk[i] = h_blk[w]; h_sc[i] = h_sc[w];
        i = w;
    }
    h_uk[i] = uk; h_blk[i] = blk; h_sc[i] = sc;
}

/* Bounded max-heap on blk (retains cap smallest blks) for exact equal-key ties (uk == thr). */
static inline void qsa_m_tie_blk_heap_push(uint32_t *h_blk, float *h_sc,
                                           uint32_t *hsz, uint32_t cap,
                                           uint32_t blk, float sc) {
    if (cap == 0u) return;
    uint32_t n = *hsz;
    if (n < cap) {
        uint32_t i = n++;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1;
            if (blk <= h_blk[p]) break;
            h_blk[i] = h_blk[p]; h_sc[i] = h_sc[p];
            i = p;
        }
        h_blk[i] = blk; h_sc[i] = sc;
        *hsz = n;
        return;
    }
    if (blk >= h_blk[0]) return;
    uint32_t i = 0u;
    for (;;) {
        uint32_t l = (i << 1) + 1u;
        if (l >= n) break;
        uint32_t r = l + 1u;
        uint32_t w = (r < n && h_blk[r] > h_blk[l]) ? r : l;
        if (blk >= h_blk[w]) break;
        h_blk[i] = h_blk[w]; h_sc[i] = h_sc[w];
        i = w;
    }
    h_blk[i] = blk; h_sc[i] = sc;
}

#if defined(__hexagon__) && defined(__HVX__) && (__HVX_LENGTH__ == 128)
/* Stage-3 scalar bitmask-drain + bounded-heap emitters kept in isolated noinline helpers
 * so qsa_hvx_topk_emit_exact_ex stays a zero-loop, zero-spill HVX dispatcher (frame <= 96 B). */
static __attribute__((noinline, unused)) uint32_t qsa_m_topk_emit_uniform(
    const float *in_scores, const uint32_t *in_blks, uint32_t n, uint32_t k_cap,
    uint32_t *tie_blk, float *tie_sc, float *out_scores, uint32_t *out_blks) {
    uint32_t tie_hsz = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        qsa_m_tie_blk_heap_push(tie_blk, tie_sc, &tie_hsz, k_cap, in_blks[i], in_scores[i]);
    }
    memcpy(out_scores, tie_sc,  (size_t)tie_hsz * sizeof(float));
    memcpy(out_blks,   tie_blk, (size_t)tie_hsz * sizeof(uint32_t));
    return tie_hsz;
}

static __attribute__((noinline, unused)) uint32_t qsa_m_topk_emit_exact_match(
    const float *in_scores, const uint32_t *in_blks,
    const uint32_t *ukey_scr, const uint16_t *k16_opt,
    uint32_t n, uint32_t k_cap, uint32_t thr,
    float *out_scores, uint32_t *out_blks) {
    uint32_t n_out = 0u;
    uint32_t m_ge[32] __attribute__((aligned(128)));
    uint32_t m_ab[32] __attribute__((aligned(128)));
    const int use_k16_m = (k16_opt != NULL && thr > 0u && (thr & 0xFFFFu) == 0u) ? 1 : 0;
    const uint32_t lo16_m1 = (thr >> 16) - 1u;
    const uint32_t lo32_m1 = thr - 1u;
    uint32_t base = 0u;
    if (thr > 0u) {
        for (; base + 1024u <= n; base += 1024u) {
            if (use_k16_m) {
                qsa_m_hvx_masks16_pair_1024_leaf(k16_opt + base, lo16_m1, lo16_m1, m_ge, m_ab);
            } else {
                qsa_m_hvx_masks32_pair_1024_leaf(ukey_scr + base, lo32_m1, lo32_m1, m_ge, m_ab);
            }
            for (uint32_t v = 0u; v < 32u; ++v) {
                uint32_t ab = m_ab[v];
                if (ab == 0u) continue;
                const uint32_t vbase = base + (v << 5);
                while (ab != 0u) {
                    const uint32_t idx = vbase + (uint32_t)__builtin_ctz(ab);
                    ab &= ab - 1u;
                    if (n_out < k_cap) {
                        out_scores[n_out] = in_scores[idx];
                        out_blks[n_out]   = in_blks[idx];
                        n_out++;
                    }
                }
            }
        }
    }
    for (uint32_t idx = base; idx < n; ++idx) {
        if (ukey_scr[idx] >= thr && n_out < k_cap) {
            out_scores[n_out] = in_scores[idx];
            out_blks[n_out]   = in_blks[idx];
            n_out++;
        }
    }
    return n_out;
}

static __attribute__((noinline, unused)) uint32_t qsa_m_topk_emit_bracket32(
    const float *in_scores, const uint32_t *in_blks,
    const uint32_t *ukey_scr, const uint16_t *k16_opt,
    uint32_t n, uint32_t k_cap, const qsa_m_topk_bracket_t *br,
    float *out_scores, uint32_t *out_blks) {
    const uint32_t thr      = br->thr;
    const uint32_t hi       = br->hi;
    const uint32_t rem_need = (br->cnt_gt_hi < k_cap) ? (k_cap - br->cnt_gt_hi) : 0u;
    const uint32_t br_cap   = (rem_need <= 32u) ? rem_need : 32u;
    uint32_t n_out = 0u;
    uint32_t m_ge[32] __attribute__((aligned(128)));
    uint32_t m_ab[32] __attribute__((aligned(128)));
    uint32_t br_uk[32];
    uint32_t br_blk[32];
    float    br_sc[32];
    uint32_t br_hsz = 0u;
    const int use_k16_m = (k16_opt != NULL && br->stop_bit >= 16 &&
                           (thr & 0xFFFFu) == 0u && (hi & 0xFFFFu) == 0xFFFFu) ? 1 : 0;
    const uint32_t lo16_m1 = (thr >> 16) - 1u;
    const uint32_t hi16    = (hi >> 16);
    const uint32_t lo32_m1 = thr - 1u;
    uint32_t base = 0u;
    for (; base + 1024u <= n; base += 1024u) {
        if (use_k16_m) {
            qsa_m_hvx_masks16_pair_1024_leaf(k16_opt + base, lo16_m1, hi16, m_ge, m_ab);
        } else {
            qsa_m_hvx_masks32_pair_1024_leaf(ukey_scr + base, lo32_m1, hi, m_ge, m_ab);
        }
        for (uint32_t v = 0u; v < 32u; ++v) {
            uint32_t ge = m_ge[v];
            if (ge == 0u) continue;
            uint32_t ab = m_ab[v];
            uint32_t ti = ge & ~ab;
            const uint32_t vbase = base + (v << 5);
            while (ab != 0u) {
                const uint32_t idx = vbase + (uint32_t)__builtin_ctz(ab);
                ab &= ab - 1u;
                if (n_out < k_cap) {
                    out_scores[n_out] = in_scores[idx];
                    out_blks[n_out]   = in_blks[idx];
                    n_out++;
                }
            }
            while (ti != 0u) {
                const uint32_t idx = vbase + (uint32_t)__builtin_ctz(ti);
                ti &= ti - 1u;
                qsa_m_tie_heap_push(br_uk, br_blk, br_sc, &br_hsz, br_cap,
                                    ukey_scr[idx], in_blks[idx], in_scores[idx]);
            }
        }
    }
    for (uint32_t idx = base; idx < n; ++idx) {
        const uint32_t uk = ukey_scr[idx];
        if (uk < thr) continue;
        if (uk > hi) {
            if (n_out < k_cap) {
                out_scores[n_out] = in_scores[idx];
                out_blks[n_out]   = in_blks[idx];
                n_out++;
            }
        } else {
            qsa_m_tie_heap_push(br_uk, br_blk, br_sc, &br_hsz, br_cap,
                                uk, in_blks[idx], in_scores[idx]);
        }
    }
    for (uint32_t i = 0u; i < br_hsz && n_out < k_cap; ++i) {
        out_scores[n_out] = br_sc[i];
        out_blks[n_out]   = br_blk[i];
        n_out++;
    }
    return n_out;
}

static __attribute__((noinline, unused)) uint32_t qsa_m_topk_emit_equal_tie(
    const float *in_scores, const uint32_t *in_blks,
    const uint32_t *ukey_scr, uint32_t *tie_blk, float *tie_sc,
    uint32_t n, uint32_t k_cap, const qsa_m_topk_bracket_t *br,
    float *out_scores, uint32_t *out_blks) {
    const uint32_t thr      = br->thr;
    const uint32_t hi       = br->hi;
    const uint32_t rem_need = (br->cnt_gt_hi < k_cap) ? (k_cap - br->cnt_gt_hi) : 0u;
    uint32_t n_out   = 0u;
    uint32_t tie_hsz = 0u;
    uint32_t base    = 0u;
    uint32_t m_ge[32] __attribute__((aligned(128)));
    uint32_t m_ab[32] __attribute__((aligned(128)));
    if (thr > 0u && hi < 0xFFFFFFFFu) {
        const uint32_t lo32_m1 = thr - 1u;
        for (; base + 1024u <= n; base += 1024u) {
            qsa_m_hvx_masks32_pair_1024_leaf(ukey_scr + base, lo32_m1, hi, m_ge, m_ab);
            for (uint32_t v = 0u; v < 32u; ++v) {
                uint32_t ge = m_ge[v];
                if (ge == 0u) continue;
                uint32_t ab = m_ab[v];
                uint32_t ti = ge & ~ab;
                const uint32_t vbase = base + (v << 5);
                while (ab != 0u) {
                    const uint32_t idx = vbase + (uint32_t)__builtin_ctz(ab);
                    ab &= ab - 1u;
                    if (n_out < k_cap) {
                        out_scores[n_out] = in_scores[idx];
                        out_blks[n_out]   = in_blks[idx];
                        n_out++;
                    }
                }
                while (ti != 0u) {
                    const uint32_t idx = vbase + (uint32_t)__builtin_ctz(ti);
                    ti &= ti - 1u;
                    qsa_m_tie_blk_heap_push(tie_blk, tie_sc, &tie_hsz, rem_need,
                                            in_blks[idx], in_scores[idx]);
                }
            }
        }
    }
    for (uint32_t idx = base; idx < n; ++idx) {
        const uint32_t uk = ukey_scr[idx];
        if (uk < thr) continue;
        if (uk > hi) {
            if (n_out < k_cap) {
                out_scores[n_out] = in_scores[idx];
                out_blks[n_out]   = in_blks[idx];
                n_out++;
            }
        } else {
            qsa_m_tie_blk_heap_push(tie_blk, tie_sc, &tie_hsz, rem_need,
                                    in_blks[idx], in_scores[idx]);
        }
    }
    for (uint32_t i = 0u; i < tie_hsz && n_out < k_cap; ++i) {
        out_scores[n_out] = tie_sc[i];
        out_blks[n_out]   = tie_blk[i];
        n_out++;
    }
    return n_out;
}
#endif /* __hexagon__ && __HVX__ && __HVX_LENGTH__ == 128 */

/* qsa-hisparse #6: Hard fast_topk upper bound (4096) + zero-scratch exact min-heap
 * fallback so inputs with n > 4096 or tight scratch_cap_u32 NEVER overflow scratch_u32! */
#define Q4_QSA_FAST_TOPK_MAX_N 4096u

static inline int qsa_m_topk_cand_worse(uint32_t uk_a, uint32_t blk_a,
                                        uint32_t uk_b, uint32_t blk_b) {
    return (uk_a < uk_b) || (uk_a == uk_b && blk_a > blk_b);
}

static __attribute__((noinline, cold, unused)) uint32_t qsa_m_topk_emit_exact_bounded_heap(
    const float *in_scores, const uint32_t *in_blks, uint32_t n, uint32_t k_cap,
    float *out_scores, uint32_t *out_blks) {
    uint32_t h_uk[516];
    uint32_t hsz = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        const float    sc  = in_scores[i];
        const uint32_t blk = in_blks[i];
        const uint32_t uk  = qsa_m_f32_to_ukey32_scalar(sc);
        if (hsz < k_cap) {
            uint32_t pos = hsz++;
            while (pos > 0u) {
                const uint32_t p = (pos - 1u) >> 1;
                if (!qsa_m_topk_cand_worse(uk, blk, h_uk[p], out_blks[p])) break;
                h_uk[pos]       = h_uk[p];
                out_blks[pos]   = out_blks[p];
                out_scores[pos] = out_scores[p];
                pos = p;
            }
            h_uk[pos]       = uk;
            out_blks[pos]   = blk;
            out_scores[pos] = sc;
        } else if (qsa_m_topk_cand_worse(h_uk[0], out_blks[0], uk, blk)) {
            uint32_t pos = 0u;
            for (;;) {
                const uint32_t l = (pos << 1) + 1u;
                if (l >= hsz) break;
                const uint32_t r = l + 1u;
                const uint32_t w = (r < hsz && qsa_m_topk_cand_worse(h_uk[r], out_blks[r], h_uk[l], out_blks[l]))
                                 ? r : l;
                if (!qsa_m_topk_cand_worse(h_uk[w], out_blks[w], uk, blk)) break;
                h_uk[pos]       = h_uk[w];
                out_blks[pos]   = out_blks[w];
                out_scores[pos] = out_scores[w];
                pos = w;
            }
            h_uk[pos]       = uk;
            out_blks[pos]   = blk;
            out_scores[pos] = sc;
        }
    }
    return hsz;
}

static __attribute__((noinline, unused)) uint32_t qsa_m_topk_emit_exact_hvx_core(
    const float *in_scores, const uint32_t *in_blks, uint32_t n, uint32_t k_cap,
    uint32_t *scratch_u32, size_t scratch_cap_u32,
    float *out_scores, uint32_t *out_blks) {
#if defined(__hexagon__) && defined(__HVX__) && (__HVX_LENGTH__ == 128)
    const size_t n_pad64    = ((size_t)n + 63u) & ~(size_t)63u;
    const size_t k16_u32    = n_pad64 >> 1;
    uint32_t    *ukey_scr   = scratch_u32;
    /* k16 is only live when stop_bit >= 16 (bracket <= 32 lives on stack); if stop_bit < 0
     * (exact tie at bit==0), k16 is dead before Stage 3 reuses scratch_u32 + n_pad64 for tie_blk/sc. */
    uint16_t    *k16_opt    = (scratch_cap_u32 >= n_pad64 + k16_u32)
                            ? (uint16_t *)(scratch_u32 + n_pad64) : NULL;

    uint32_t min_k = 0u, max_k = 0u;
    qsa_m_hvx_f32_to_ukey_minmax_leaf(in_scores, n, ukey_scr, k16_opt, &min_k, &max_k);

    if (min_k == max_k) {
        uint32_t *tie_blk = scratch_u32 + n_pad64;
        float    *tie_sc  = (float *)(scratch_u32 + n_pad64 + 516u);
        return qsa_m_topk_emit_uniform(in_scores, in_blks, n, k_cap,
                                       tie_blk, tie_sc, out_scores, out_blks);
    }

    qsa_m_topk_bracket_t br;
    qsa_m_hvx_topk_search_2bit_leaf(ukey_scr, k16_opt, n, k_cap, min_k, max_k, &br);

    if (br.exact_match) {
        return qsa_m_topk_emit_exact_match(in_scores, in_blks, ukey_scr, k16_opt,
                                           n, k_cap, br.thr, out_scores, out_blks);
    }
    if (br.stop_bit >= 0) {
        return qsa_m_topk_emit_bracket32(in_scores, in_blks, ukey_scr, k16_opt,
                                         n, k_cap, &br, out_scores, out_blks);
    }
    uint32_t *tie_blk = scratch_u32 + n_pad64;
    float    *tie_sc  = (float *)(scratch_u32 + n_pad64 + 516u);
    return qsa_m_topk_emit_equal_tie(in_scores, in_blks, ukey_scr, tie_blk, tie_sc,
                                     n, k_cap, &br, out_scores, out_blks);
#else
    (void)scratch_cap_u32;
    uint32_t *ukey_scratch = scratch_u32;
    uint32_t *tie_uk       = scratch_u32 + (size_t)n;
    uint32_t *tie_blk      = scratch_u32 + (size_t)n + 516u;
    float    *tie_sc       = (float *)(scratch_u32 + (size_t)n + 1032u);

    for (uint32_t i = 0u; i < n; i++) ukey_scratch[i] = qsa_m_f32_to_ukey32_scalar(in_scores[i]);

    uint32_t hist[256];
    memset(hist, 0, sizeof(hist));
    for (uint32_t i = 0u; i < n; i++) hist[ukey_scratch[i] >> 24]++;

    uint32_t cum0 = 0u;
    uint32_t b0 = 255u;
    for (int b = 255; b >= 0; b--) {
        if (cum0 + hist[b] >= k_cap) { b0 = (uint32_t)b; break; }
        cum0 += hist[b];
    }

    memset(hist, 0, sizeof(hist));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t uk = ukey_scratch[i];
        if ((uk >> 24) == b0) hist[(uk >> 16) & 0xFFu]++;
    }
    uint32_t cum1 = cum0;
    uint32_t b1 = 255u;
    for (int b = 255; b >= 0; b--) {
        if (cum1 + hist[b] >= k_cap) { b1 = (uint32_t)b; break; }
        cum1 += hist[b];
    }

    const uint32_t t_lo = (b0 << 24) | (b1 << 16);
    const int has_hi = !(b0 == 255u && b1 == 255u);
    const uint32_t t_hi = has_hi ? (t_lo + 0x00010000u) : 0xFFFFFFFFu;
    const uint32_t rem_need = k_cap - cum1;

    uint32_t tie_hsz = 0u;
    uint32_t n_out   = 0u;
    for (uint32_t idx = 0u; idx < n; idx++) {
        const uint32_t uk = ukey_scratch[idx];
        if (uk < t_lo) continue;
        if (has_hi && uk >= t_hi) {
            if (n_out < k_cap) {
                out_scores[n_out] = in_scores[idx];
                out_blks[n_out]   = in_blks[idx];
                n_out++;
            }
        } else {
            qsa_m_tie_heap_push(tie_uk, tie_blk, tie_sc, &tie_hsz, rem_need,
                                uk, in_blks[idx], in_scores[idx]);
        }
    }
    for (uint32_t i = 0u; i < tie_hsz && n_out < k_cap; i++) {
        out_scores[n_out] = tie_sc[i];
        out_blks[n_out]   = tie_blk[i];
        n_out++;
    }
    return n_out;
#endif
}

/* K6 (MobiInfer#391/#601/#806): Exact 2-Bit HVX Top-K (k16/k32, BR_MAX=32) + Pairwise vdeal
 * Dual-Threshold Mask Emitter! Selects EXACT top k_cap (<= 516) items from (in_scores, in_blks)
 * with 100% BIT-EXACT tie-breaking (score DESC, blk ASC, -0.0f==+0.0f, NaN rejected).
 * qsa-hisparse #6: Enforces n <= Q4_QSA_FAST_TOPK_MAX_N (4096) and scratch_cap_u32 bounds,
 * falling back seamlessly to qsa_m_topk_emit_exact_bounded_heap with 0 buffer overflow!
 * Dispatches through out-of-line helpers so Hexagon LLVM keeps a single forward epilogue
 * with zero backward jump edges across v79/v81/v85. */
static __attribute__((noinline, unused)) uint32_t qsa_hvx_topk_emit_exact_ex(
    const float *in_scores, const uint32_t *in_blks, uint32_t n, uint32_t k_cap,
    uint32_t *scratch_u32, size_t scratch_cap_u32,
    float *out_scores, uint32_t *out_blks) {
    if (__builtin_expect(!in_scores || !in_blks || !out_scores || !out_blks || n == 0u || k_cap == 0u, 0)) {
        return 0u;
    }
    if (k_cap > 516u) k_cap = 516u;
    if (__builtin_expect(n <= k_cap, 0)) {
        memcpy(out_scores, in_scores, (size_t)n * sizeof(float));
        memcpy(out_blks,   in_blks,   (size_t)n * sizeof(uint32_t));
        return n;
    }

    const size_t n_pad64  = ((size_t)n + 63u) & ~(size_t)63u;
    const size_t min_need = n_pad64 + 1548u;
    if (__builtin_expect(!scratch_u32 || n > Q4_QSA_FAST_TOPK_MAX_N || scratch_cap_u32 < min_need, 0)) {
        return qsa_m_topk_emit_exact_bounded_heap(in_scores, in_blks, n, k_cap,
                                                  out_scores, out_blks);
    }
    return qsa_m_topk_emit_exact_hvx_core(in_scores, in_blks, n, k_cap,
                                          scratch_u32, scratch_cap_u32,
                                          out_scores, out_blks);
}

static __attribute__((noinline, unused)) uint32_t qsa_hvx_topk_emit_exact(
    const float *in_scores, const uint32_t *in_blks, uint32_t n, uint32_t k_cap,
    uint32_t *scratch_u32, float *out_scores, uint32_t *out_blks) {
    const size_t n_pad64 = ((size_t)n + 63u) & ~(size_t)63u;
    return qsa_hvx_topk_emit_exact_ex(
        in_scores, in_blks, n, k_cap, scratch_u32, n_pad64 + 1548u, out_scores, out_blks);
}

/* Portable C11 reference for K5 4-vec nibble-packed slab & TileWeave classifiers! */
static inline uint64_t qsa_ref_classify_slab_64kt(
    const uint64_t *slab_row0, size_t row_stride_u64, uint32_t q_cnt,
    uint8_t *cls64_out, uint8_t *nib32_or_null) {
    uint64_t any_mask = 0ULL;
    if (nib32_or_null) memset(nib32_or_null, 0, 32u);
    for (uint32_t k = 0u; k < 64u; k++) {
        uint64_t u = 0ULL, a = ~0ULL;
        for (uint32_t qi = 0u; qi < q_cnt; qi++) {
            uint64_t v = slab_row0[(size_t)qi * row_stride_u64 + k];
            u |= v;
            a &= v;
        }
        uint8_t cls = (u == 0ULL) ? 0u : ((a == ~0ULL) ? 2u : 1u);
        if (cls64_out) cls64_out[k] = cls;
        if (nib32_or_null) nib32_or_null[k >> 1] |= (uint8_t)(cls << ((k & 1u) << 2));
        if (cls != 0u) any_mask |= (1ULL << k);
    }
    return any_mask;
}

static inline uint32_t qsa_ref_classify_tw64_tile(
    const uint64_t *cq64_tile, uint32_t kv_cnt, uint32_t n_qt, uint8_t *qta_8_out) {
    uint64_t kt_any = 0ULL;
    uint64_t kt_all = (kv_cnt == 64u) ? ~0ULL : 0ULL;
    for (uint32_t j = 0u; j < kv_cnt; j++) {
        kt_any |= cq64_tile[j];
        if (kv_cnt == 64u) kt_all &= cq64_tile[j];
    }
    uint32_t nib_packed = 0u;
    for (uint32_t qt = 0u; qt < 8u; qt++) {
        uint8_t cls = 0u;
        if (qt < n_qt) {
            const uint8_t any8 = (uint8_t)((kt_any >> (qt * 8u)) & 0xFFULL);
            const uint8_t all8 = (uint8_t)((kt_all >> (qt * 8u)) & 0xFFULL);
            if (any8 != 0u) cls = (all8 == 0xFFu && kv_cnt == 64u) ? 2u : 1u;
        }
        if (qta_8_out) qta_8_out[qt] = cls;
        nib_packed |= ((uint32_t)cls << (qt * 4u));
    }
    return nib_packed;
}

/* =========================================================================
 * v4.2 (`MobiInfer#751` + `#736`): 4-Way Bulk4 HVX `Q6_vgather_ARMVw` VTCM
 * Gather + 4-Way Software-Pipelined Sparse K64/Scale Gather (0 spills, 0 calls!)
 * ========================================================================= */
#ifdef __hexagon__
/* Genuine 4-way pipelined VTCM `Q6_vgather_ARMVw` bulk4 word gather:
 *   - `src_vtcm` MUST reside in VTCM, `region_len_bytes` = byte size of `src_vtcm` (>= 4).
 *   - `vtcm_dst4` MUST be a 128B-aligned 512-byte (4-vector) staging buffer in VTCM.
 *   - `idx_in[0..n_elems-1]` holds 32-bit element indices (< region_len_bytes / 4).
 *   - `dst_out[0..n_elems-1]` receives exact `src_vtcm[idx_in[i]]` (may be DDR or VTCM).
 * Issues 4 independent `Q6_vgather_ARMVw` instructions to `vtcm_dst4[0..3]` before
 * draining `vtcm_dst4[0..3]` -> hides VTCM gather pipeline latency across 4 vectors! */
static __attribute__((noinline, unused)) void qsa_m_hvx_vgather_bulk4_u32_vtcm_leaf(
    uint32_t *dst_out, HVX_Vector *vtcm_dst4,
    const uint32_t *src_vtcm, uint32_t region_len_bytes,
    const uint32_t *idx_in, uint32_t n_elems) {
    if (!dst_out || !src_vtcm || !idx_in || n_elems == 0u || region_len_bytes < 4u) {
        return;
    }
    const int32_t rt_base = (int32_t)(uintptr_t)src_vtcm;
    const int32_t mu_mask = (int32_t)(region_len_bytes - 1u);
    const uint32_t max_idx = (region_len_bytes >> 2) - 1u;
    const HVX_Vector v_max = Q6_V_vsplat_R((int32_t)max_idx);
    uint32_t i = 0u;

    if (vtcm_dst4 == NULL) {
        /* Direct-to-VTCM 4-way pipelined gather (dst_out is 128B-aligned VTCM, zero copy-back!). */
        for (; i + 128u <= n_elems; i += 128u) {
            HVX_Vector i0 = *(const qsa_m_hvx_u_t *)(idx_in + i +  0u);
            HVX_Vector i1 = *(const qsa_m_hvx_u_t *)(idx_in + i + 32u);
            HVX_Vector i2 = *(const qsa_m_hvx_u_t *)(idx_in + i + 64u);
            HVX_Vector i3 = *(const qsa_m_hvx_u_t *)(idx_in + i + 96u);
            HVX_VectorPred q0 = Q6_Q_vcmp_gt_VuwVuw(i0, v_max);
            HVX_VectorPred q1 = Q6_Q_vcmp_gt_VuwVuw(i1, v_max);
            HVX_VectorPred q2 = Q6_Q_vcmp_gt_VuwVuw(i2, v_max);
            HVX_VectorPred q3 = Q6_Q_vcmp_gt_VuwVuw(i3, v_max);
            i0 = Q6_V_vmux_QVV(q0, v_max, i0);
            i1 = Q6_V_vmux_QVV(q1, v_max, i1);
            i2 = Q6_V_vmux_QVV(q2, v_max, i2);
            i3 = Q6_V_vmux_QVV(q3, v_max, i3);
            HVX_Vector o0 = Q6_Vw_vasl_VwR(i0, 2);
            HVX_Vector o1 = Q6_Vw_vasl_VwR(i1, 2);
            HVX_Vector o2 = Q6_Vw_vasl_VwR(i2, 2);
            HVX_Vector o3 = Q6_Vw_vasl_VwR(i3, 2);
            Q6_vgather_ARMVw((HVX_Vector *)(dst_out + i +  0u), rt_base, mu_mask, o0);
            Q6_vgather_ARMVw((HVX_Vector *)(dst_out + i + 32u), rt_base, mu_mask, o1);
            Q6_vgather_ARMVw((HVX_Vector *)(dst_out + i + 64u), rt_base, mu_mask, o2);
            Q6_vgather_ARMVw((HVX_Vector *)(dst_out + i + 96u), rt_base, mu_mask, o3);
        }
        for (; i + 32u <= n_elems; i += 32u) {
            HVX_Vector i0 = *(const qsa_m_hvx_u_t *)(idx_in + i);
            HVX_VectorPred q0 = Q6_Q_vcmp_gt_VuwVuw(i0, v_max);
            i0 = Q6_V_vmux_QVV(q0, v_max, i0);
            HVX_Vector o0 = Q6_Vw_vasl_VwR(i0, 2);
            Q6_vgather_ARMVw((HVX_Vector *)(dst_out + i), rt_base, mu_mask, o0);
        }
    } else {
        /* DDR/L2 destination via 4-vector VTCM staging (volatile reload preserves 4-way issue!). */
        const volatile HVX_Vector *vtmp_r = (const volatile HVX_Vector *)vtcm_dst4;
        for (; i + 128u <= n_elems; i += 128u) {
            HVX_Vector i0 = *(const qsa_m_hvx_u_t *)(idx_in + i +  0u);
            HVX_Vector i1 = *(const qsa_m_hvx_u_t *)(idx_in + i + 32u);
            HVX_Vector i2 = *(const qsa_m_hvx_u_t *)(idx_in + i + 64u);
            HVX_Vector i3 = *(const qsa_m_hvx_u_t *)(idx_in + i + 96u);
            HVX_VectorPred q0 = Q6_Q_vcmp_gt_VuwVuw(i0, v_max);
            HVX_VectorPred q1 = Q6_Q_vcmp_gt_VuwVuw(i1, v_max);
            HVX_VectorPred q2 = Q6_Q_vcmp_gt_VuwVuw(i2, v_max);
            HVX_VectorPred q3 = Q6_Q_vcmp_gt_VuwVuw(i3, v_max);
            i0 = Q6_V_vmux_QVV(q0, v_max, i0);
            i1 = Q6_V_vmux_QVV(q1, v_max, i1);
            i2 = Q6_V_vmux_QVV(q2, v_max, i2);
            i3 = Q6_V_vmux_QVV(q3, v_max, i3);
            HVX_Vector o0 = Q6_Vw_vasl_VwR(i0, 2);
            HVX_Vector o1 = Q6_Vw_vasl_VwR(i1, 2);
            HVX_Vector o2 = Q6_Vw_vasl_VwR(i2, 2);
            HVX_Vector o3 = Q6_Vw_vasl_VwR(i3, 2);
            Q6_vgather_ARMVw(&vtcm_dst4[0], rt_base, mu_mask, o0);
            Q6_vgather_ARMVw(&vtcm_dst4[1], rt_base, mu_mask, o1);
            Q6_vgather_ARMVw(&vtcm_dst4[2], rt_base, mu_mask, o2);
            Q6_vgather_ARMVw(&vtcm_dst4[3], rt_base, mu_mask, o3);
            HVX_Vector r0 = vtmp_r[0];
            HVX_Vector r1 = vtmp_r[1];
            HVX_Vector r2 = vtmp_r[2];
            HVX_Vector r3 = vtmp_r[3];
            *(qsa_m_hvx_u_t *)(dst_out + i +  0u) = r0;
            *(qsa_m_hvx_u_t *)(dst_out + i + 32u) = r1;
            *(qsa_m_hvx_u_t *)(dst_out + i + 64u) = r2;
            *(qsa_m_hvx_u_t *)(dst_out + i + 96u) = r3;
        }
        for (; i + 32u <= n_elems; i += 32u) {
            HVX_Vector i0 = *(const qsa_m_hvx_u_t *)(idx_in + i);
            HVX_VectorPred q0 = Q6_Q_vcmp_gt_VuwVuw(i0, v_max);
            i0 = Q6_V_vmux_QVV(q0, v_max, i0);
            HVX_Vector o0 = Q6_Vw_vasl_VwR(i0, 2);
            Q6_vgather_ARMVw(&vtcm_dst4[0], rt_base, mu_mask, o0);
            *(qsa_m_hvx_u_t *)(dst_out + i) = vtmp_r[0];
        }
    }
    for (; i < n_elems; i++) {
        uint32_t ix = idx_in[i];
        if (ix > max_idx) ix = max_idx;
        dst_out[i] = src_vtcm[ix];
    }
}

/* 2-way pipelined sparse 64B K-row + FP16 scale gather with L1D/L2 dcfetch lookahead
 * (used in `qsa_hmx_kv_prep_slice` for TileWeave Br=64 32K-64K sparse KV tile packing!).
 * Prefetches upcoming sparse K rows via `Q6_dcfetch_A`, copies 64B rows via aligned 64-bit
 * memd pairs (0 reg spills, 0 calls), and zero-pads tail rows with 128B HVX stores! */
typedef uint64_t __attribute__((may_alias)) qsa_m_u64_a_t;

static __attribute__((noinline, unused)) void qsa_m_hvx_gather_k64_bulk4_leaf(
    int8_t *k_sub_2048b, uint32_t *h32_32,
    const int8_t *const *k_ptrs_32, const uint16_t *const *s_ptrs_32,
    uint32_t valid_cnt) {
    if (valid_cnt > 32u) valid_cnt = 32u;
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t c = 0u;
    if (valid_cnt > 0u) {
        Q6_dcfetch_A((void *)(uintptr_t)k_ptrs_32[0]);
        if (valid_cnt > 1u) Q6_dcfetch_A((void *)(uintptr_t)k_ptrs_32[1]);
    }
    for (; c < valid_cnt; c++) {
        if (c + 2u < valid_cnt) {
            Q6_dcfetch_A((void *)(uintptr_t)k_ptrs_32[c + 2u]);
        }
        const qsa_m_u64_a_t *p0 = (const qsa_m_u64_a_t *)k_ptrs_32[c];
        qsa_m_u64_a_t       *d0 = (qsa_m_u64_a_t *)(k_sub_2048b + (size_t)c * 64u);
        h32_32[c] = (uint32_t)(*s_ptrs_32[c]);
        uint64_t a0 = p0[0], a1 = p0[1], a2 = p0[2], a3 = p0[3];
        d0[0] = a0; d0[1] = a1; d0[2] = a2; d0[3] = a3;
        uint64_t a4 = p0[4], a5 = p0[5], a6 = p0[6], a7 = p0[7];
        d0[4] = a4; d0[5] = a5; d0[6] = a6; d0[7] = a7;
    }
    if (c < 32u) {
        if ((c & 1u) != 0u) {
            memset(k_sub_2048b + (size_t)c * 64u, 0, 64u);
            h32_32[c] = 0u;
            c++;
        }
        for (; c < 32u; c += 2u) {
            *(HVX_Vector *)(k_sub_2048b + (size_t)c * 64u) = v_zero;
            h32_32[c]      = 0u;
            h32_32[c + 1u] = 0u;
        }
    }
}
#endif

static inline void qsa_ref_vgather_bulk4_u32(
    uint32_t *dst_out, const uint32_t *src_tbl, uint32_t region_len_bytes,
    const uint32_t *idx_in, uint32_t n_elems) {
    if (!dst_out || !src_tbl || !idx_in || n_elems == 0u || region_len_bytes < 4u) return;
    const uint32_t max_idx = (region_len_bytes >> 2) - 1u;
    for (uint32_t i = 0u; i < n_elems; i++) {
        uint32_t ix = idx_in[i];
        if (ix > max_idx) ix = max_idx;
        dst_out[i] = src_tbl[ix];
    }
}

static inline void qsa_ref_gather_k64_bulk4(
    int8_t *k_sub_2048b, uint32_t *h32_32,
    const int8_t *const *k_ptrs_32, const uint16_t *const *s_ptrs_32,
    uint32_t valid_cnt) {
    if (valid_cnt > 32u) valid_cnt = 32u;
    for (uint32_t c = 0u; c < 32u; c++) {
        if (c < valid_cnt) {
            memcpy(k_sub_2048b + (size_t)c * 64u, k_ptrs_32[c], 64u);
            h32_32[c] = (uint32_t)(*s_ptrs_32[c]);
        } else {
            memset(k_sub_2048b + (size_t)c * 64u, 0, 64u);
            h32_32[c] = 0u;
        }
    }
}

/* =========================================================================
 * Portable C11 Reference Implementations (Host-Ref + Sim Unit-Test Oracles!)
 * ========================================================================= */
static inline void qsa_m_fwht64_ref(float *x) {
    for (uint32_t len = 1u; len < 64u; len <<= 1) {
        for (uint32_t i = 0u; i < 64u; i += (len << 1)) {
            for (uint32_t j = 0u; j < len; j++) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (uint32_t i = 0u; i < 64u; i++) x[i] *= 0.125f;
}

static inline int qsa_ref_fused_k_5to1_256(
    const float *k_src_256, const float *knw_256,
    const float *mul_or_null, const float *rc_32, const float *rs_32,
    float eps, int plus_one, float post_scale, int do_hadamard,
    int8_t *kd_i8_256, uint16_t *sd_f16_4,
    uint16_t *f16_tail_or_null, float *k_f32_or_null) {
    if (!isfinite(eps) || eps < 0.0f || !isfinite(post_scale)) return 0;
    if (rc_32) { for (uint32_t i = 0u; i < 32u; i++) if (!isfinite(rc_32[i])) return 0; }
    if (rs_32) { for (uint32_t i = 0u; i < 32u; i++) if (!isfinite(rs_32[i])) return 0; }
    float buf[256];
    float ss = 0.0f;
    for (uint32_t i = 0u; i < 256u; i++) {
        if (!isfinite(k_src_256[i]) || !isfinite(knw_256[i])) return 0;
        if (mul_or_null && !isfinite(mul_or_null[i])) return 0;
        ss += k_src_256[i] * k_src_256[i];
    }
    const float mean = ss * (1.0f / 256.0f) + eps;
    if (!isfinite(ss) || !isfinite(mean) || !(mean > 0.0f)) return 0;
    float inv_rms = 1.0f / sqrtf(mean);
    if (!isfinite(inv_rms)) return 0;
    for (uint32_t i = 0u; i < 256u; i++) {
        float w = plus_one ? (1.0f + knw_256[i]) : knw_256[i];
        float y = k_src_256[i] * (inv_rms * post_scale) * w;
        if (mul_or_null) y *= mul_or_null[i];
        if (!isfinite(y)) return 0;
        buf[i] = y;
    }
    if (rc_32 && rs_32) {
        for (uint32_t i = 0u; i < 32u; i++) {
            float a = buf[i], b = buf[32u + i];
            buf[i]       = a * rc_32[i] - b * rs_32[i];
            buf[32u + i] = b * rc_32[i] + a * rs_32[i];
        }
    }
    if (do_hadamard) {
        for (uint32_t g = 0u; g < 4u; g++) qsa_m_fwht64_ref(buf + (size_t)g * 64u);
    }
    for (uint32_t i = 0u; i < 256u; i++) {
        if (!isfinite(buf[i])) return 0;
    }
    if (k_f32_or_null) memcpy(k_f32_or_null, buf, sizeof(buf));
    if (f16_tail_or_null) {
        for (uint32_t i = 0u; i < 256u; i++) f16_tail_or_null[i] = q4_f32_to_f16_bits(buf[i]);
    }
    for (uint32_t g = 0u; g < 4u; g++) {
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 64u; i++) {
            float a = fabsf(buf[g * 64u + i]);
            if (a > amax) amax = a;
        }
        const float sc_f = amax * (1.0f / 127.0f);
        if (!isfinite(sc_f) || sc_f >= 65520.0f) return 0;
        uint16_t sk16 = q4_f32_to_f16_bits(sc_f);
        if ((sk16 & 0x7C00u) == 0x7C00u) return 0;
        if (kd_i8_256 && sd_f16_4) {
            sd_f16_4[g] = sk16;
            float sk  = q4_f16_to_f32_bits(sk16);
            float inv = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                int32_t q = (int32_t)lrintf(buf[g * 64u + i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                kd_i8_256[g * 64u + i] = (int8_t)q;
            }
        }
    }
    return 1;
}

#ifndef __hexagon__
/* Host-ref verification hook for TileWeave Br=64 (O(1) gen-tagged hash union + 2-pass radix sort
 * + >=96-pool dense/sparse split + Wave-11B HMX & HVX fallback parity) — defined in qsa_attn.c. */
typedef struct {
    uint32_t n_unique_blks;
    uint32_t n_dense_pool;
    uint32_t n_sparse_pool;
    uint32_t n_cells;
    uint32_t n_kv_tiles;
    uint32_t active_qt_kt_pairs;
    uint32_t total_qt_kt_pairs;
    uint16_t gen_after;
} qsa_tw64_verify_stats_t;

int q4_qsa_tileweave64_host_verify(
    q4_engine_ctx_t *ctx, uint32_t layer_id,
    const float *pre_q, const float *pre_aux_1664,
    uint32_t pos_start, uint32_t batch_k, const int32_t *pos_3d,
    int use_hmx_sim, float *gated_all_out,
    qsa_tw64_verify_stats_t *out_stats);
#endif

#endif /* QSA_MOONSHOT_HVX_H */
