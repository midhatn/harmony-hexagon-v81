/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * dsp/q4_treewy_gdn.c - Harmony V8 TreeWY (arXiv:2608.20961) Exact K <= 16
 *                       Gated DeltaNet Tree Verifier & Rank-L Commit Kernel
 *
 * Pure standalone ISO C11 + Hexagon v79/v81/v85 HVX implementation:
 *   - Zero heap allocations, zero large stack frames (allocframe << 0xF80).
 *   - Hexagon HVX paths strictly obey the 4-hazard silicon contract:
 *       * ZERO inner-loop HVX stack spills
 *       * ZERO live .qf32/.qf16 across branches, vror, or stores (all loops
 *         keep IEEE .sf accumulators via v68+ Q6_Vsf_equals_Vqf32!)
 *       * ZERO <v81 .cur->.qf32 hazards
 *       * ZERO raw 0x5082 qf16 traps
 *   - Host ARM64 / x86-64 builds compile cleanly under -std=c11 -Wall -Wextra
 *     -Werror with PER_TU_ARM64_BASE_C_ISA_LEAKS=0.
 */
#include "q4_treewy_gdn.h"

#include <math.h>
#include <string.h>

#if defined(__hexagon__) && defined(__HVX__) && (__HVX_LENGTH__ == 128)
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#define Q4_TREEWY_USE_HVX 1
#else
#define Q4_TREEWY_USE_HVX 0
#endif

/* =========================================================================
 * 1. Scalar & Hexagon v79/v81/v85 HVX 128-Float Vector Primitives
 * ========================================================================= */

static inline float treewy_sanitize_decay(float g) {
    if (!isfinite(g) || g <= 0.0f) return 0.0f;
    if (g > 1.0f) return 1.0f;
    return g;
}

static inline float treewy_sanitize_f32(float x) {
    return isfinite(x) ? x : 0.0f;
}

static inline float treewy_log_to_decay(float g_log) {
    if (isnan(g_log)) return 0.0f;
    if (g_log >= 0.0f) return 1.0f;
    if (g_log < -88.0f) return 0.0f;
    float e = expf(g_log);
    return treewy_sanitize_decay(e);
}

#if Q4_TREEWY_USE_HVX

static inline HVX_Vector tw_vsplat_f32(float f) {
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    return Q6_V_vsplat_R((int32_t)bits);
}

static inline HVX_Vector tw_vload_aligned(const float *p) {
    return *(const HVX_Vector *)p;
}

static inline void tw_vstore_aligned(float *p, HVX_Vector v) {
    *(HVX_Vector *)p = v;
}

static inline HVX_Vector tw_vload_unaligned(const float *p) {
    HVX_Vector v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void tw_vstore_unaligned(float *p, HVX_Vector v) {
    memcpy(p, &v, sizeof(v));
}

static inline HVX_Vector tw_vmul_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

static inline HVX_Vector tw_vadd_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

/* Single-instruction-chain IEEE .sf FMA: zero .qf32 live across branches/vror/spills! */
static inline HVX_Vector tw_vfma_sf(HVX_Vector acc_sf, HVX_Vector a_sf, HVX_Vector b_sf) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(a_sf, b_sf), acc_sf));
}

/* Exact 128-float dot product on two 128B-aligned vectors (0 qf32->vror, 0 branches!). */
static __attribute__((noinline)) float tw_dot128_aligned(const float *a, const float *b) {
    HVX_Vector acc = Q6_V_vzero();
    acc = tw_vfma_sf(acc, tw_vload_aligned(a + 0u),  tw_vload_aligned(b + 0u));
    acc = tw_vfma_sf(acc, tw_vload_aligned(a + 32u), tw_vload_aligned(b + 32u));
    acc = tw_vfma_sf(acc, tw_vload_aligned(a + 64u), tw_vload_aligned(b + 64u));
    acc = tw_vfma_sf(acc, tw_vload_aligned(a + 96u), tw_vload_aligned(b + 96u));
    /* Safe IEEE .sf tree reduction: acc is strictly .sf BEFORE every vror! */
    acc = tw_vadd_sf(acc, Q6_V_vror_VR(acc, 64));
    acc = tw_vadd_sf(acc, Q6_V_vror_VR(acc, 32));
    acc = tw_vadd_sf(acc, Q6_V_vror_VR(acc, 16));
    acc = tw_vadd_sf(acc, Q6_V_vror_VR(acc, 8));
    acc = tw_vadd_sf(acc, Q6_V_vror_VR(acc, 4));
    uint32_t lane0 = (uint32_t)Q6_R_vextract_VR(acc, 0);
    float out = 0.0f;
    memcpy(&out, &lane0, sizeof(out));
    return out;
}

/* dst[0..127] = scale * src[0..127] (branchless vmemu -> 0 qf32 branch-PHI risks!). */
static __attribute__((noinline)) void tw_scale_copy128(float *dst, const float *src, float scale) {
    const HVX_Vector vs = tw_vsplat_f32(scale);
    tw_vstore_aligned(dst + 0u,  tw_vmul_sf(tw_vload_unaligned(src + 0u),  vs));
    tw_vstore_aligned(dst + 32u, tw_vmul_sf(tw_vload_unaligned(src + 32u), vs));
    tw_vstore_aligned(dst + 64u, tw_vmul_sf(tw_vload_unaligned(src + 64u), vs));
    tw_vstore_aligned(dst + 96u, tw_vmul_sf(tw_vload_unaligned(src + 96u), vs));
}

/* dst[0..127] += alpha * src[0..127] (both 128B-aligned, branchless!). */
static __attribute__((noinline)) void tw_axpy128_aligned(float *dst, const float *src, float alpha) {
    const HVX_Vector va = tw_vsplat_f32(alpha);
    tw_vstore_aligned(dst + 0u,  tw_vfma_sf(tw_vload_aligned(dst + 0u),  tw_vload_aligned(src + 0u),  va));
    tw_vstore_aligned(dst + 32u, tw_vfma_sf(tw_vload_aligned(dst + 32u), tw_vload_aligned(src + 32u), va));
    tw_vstore_aligned(dst + 64u, tw_vfma_sf(tw_vload_aligned(dst + 64u), tw_vload_aligned(src + 64u), va));
    tw_vstore_aligned(dst + 96u, tw_vfma_sf(tw_vload_aligned(dst + 96u), tw_vload_aligned(src + 96u), va));
}

/* Harmony v4.1 Track 5B-GDN: Register-resident 2-token S0 sweep updating BOTH
 * V_tilde[i0, i1] and O[i0, i1] across all 128 rows in ONE flat hardware loop0.
 * Eliminates 128 function calls + 8x redundant L1D v_tilde/o_buf load/store traffic
 * (16 acc + 4 S0 + 2 tmp = 22 HVX regs < 32 -> 0 spills, 0 live .qf32 across branches!). */
static __attribute__((noinline)) void tw_s0_sweep_vo_pair_hvx(
        const float * restrict S0,
        const float * restrict w0,
        const float * restrict w1,
        const float * restrict q0,
        const float * restrict q1,
        float * restrict vt0,
        float * restrict vt1,
        float * restrict ob0,
        float * restrict ob1) {
    HVX_Vector a0 = tw_vload_aligned(vt0 + 0u);
    HVX_Vector a1 = tw_vload_aligned(vt0 + 32u);
    HVX_Vector a2 = tw_vload_aligned(vt0 + 64u);
    HVX_Vector a3 = tw_vload_aligned(vt0 + 96u);
    HVX_Vector b0 = Q6_V_vzero();
    HVX_Vector b1 = Q6_V_vzero();
    HVX_Vector b2 = Q6_V_vzero();
    HVX_Vector b3 = Q6_V_vzero();
    HVX_Vector c0 = tw_vload_aligned(vt1 + 0u);
    HVX_Vector c1 = tw_vload_aligned(vt1 + 32u);
    HVX_Vector c2 = tw_vload_aligned(vt1 + 64u);
    HVX_Vector c3 = tw_vload_aligned(vt1 + 96u);
    HVX_Vector d0 = Q6_V_vzero();
    HVX_Vector d1 = Q6_V_vzero();
    HVX_Vector d2 = Q6_V_vzero();
    HVX_Vector d3 = Q6_V_vzero();

    #pragma nounroll
    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
        const float *sr = S0 + (size_t)r * Q4_TREEWY_HEAD_DIM;
        const HVX_Vector s0 = tw_vload_unaligned(sr + 0u);
        const HVX_Vector s1 = tw_vload_unaligned(sr + 32u);
        const HVX_Vector s2 = tw_vload_unaligned(sr + 64u);
        const HVX_Vector s3 = tw_vload_unaligned(sr + 96u);

        const HVX_Vector nw0 = tw_vsplat_f32(-w0[r]);
        a0 = tw_vfma_sf(a0, s0, nw0);
        a1 = tw_vfma_sf(a1, s1, nw0);
        a2 = tw_vfma_sf(a2, s2, nw0);
        a3 = tw_vfma_sf(a3, s3, nw0);

        const HVX_Vector qv0 = tw_vsplat_f32(q0[r]);
        b0 = tw_vfma_sf(b0, s0, qv0);
        b1 = tw_vfma_sf(b1, s1, qv0);
        b2 = tw_vfma_sf(b2, s2, qv0);
        b3 = tw_vfma_sf(b3, s3, qv0);

        const HVX_Vector nw1 = tw_vsplat_f32(-w1[r]);
        c0 = tw_vfma_sf(c0, s0, nw1);
        c1 = tw_vfma_sf(c1, s1, nw1);
        c2 = tw_vfma_sf(c2, s2, nw1);
        c3 = tw_vfma_sf(c3, s3, nw1);

        const HVX_Vector qv1 = tw_vsplat_f32(q1[r]);
        d0 = tw_vfma_sf(d0, s0, qv1);
        d1 = tw_vfma_sf(d1, s1, qv1);
        d2 = tw_vfma_sf(d2, s2, qv1);
        d3 = tw_vfma_sf(d3, s3, qv1);
    }

    tw_vstore_aligned(vt0 + 0u,  a0);
    tw_vstore_aligned(vt0 + 32u, a1);
    tw_vstore_aligned(vt0 + 64u, a2);
    tw_vstore_aligned(vt0 + 96u, a3);
    tw_vstore_aligned(ob0 + 0u,  b0);
    tw_vstore_aligned(ob0 + 32u, b1);
    tw_vstore_aligned(ob0 + 64u, b2);
    tw_vstore_aligned(ob0 + 96u, b3);
    tw_vstore_aligned(vt1 + 0u,  c0);
    tw_vstore_aligned(vt1 + 32u, c1);
    tw_vstore_aligned(vt1 + 64u, c2);
    tw_vstore_aligned(vt1 + 96u, c3);
    tw_vstore_aligned(ob1 + 0u,  d0);
    tw_vstore_aligned(ob1 + 32u, d1);
    tw_vstore_aligned(ob1 + 64u, d2);
    tw_vstore_aligned(ob1 + 96u, d3);
}

/* Single-token odd-tail S0 sweep for V_tilde + O (12 HVX regs live, 0 spills!). */
static __attribute__((noinline)) void tw_s0_sweep_vo_single_hvx(
        const float * restrict S0,
        const float * restrict w0,
        const float * restrict q0,
        float * restrict vt0,
        float * restrict ob0) {
    HVX_Vector a0 = tw_vload_aligned(vt0 + 0u);
    HVX_Vector a1 = tw_vload_aligned(vt0 + 32u);
    HVX_Vector a2 = tw_vload_aligned(vt0 + 64u);
    HVX_Vector a3 = tw_vload_aligned(vt0 + 96u);
    HVX_Vector b0 = Q6_V_vzero();
    HVX_Vector b1 = Q6_V_vzero();
    HVX_Vector b2 = Q6_V_vzero();
    HVX_Vector b3 = Q6_V_vzero();

    #pragma nounroll
    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
        const float *sr = S0 + (size_t)r * Q4_TREEWY_HEAD_DIM;
        const HVX_Vector s0 = tw_vload_unaligned(sr + 0u);
        const HVX_Vector s1 = tw_vload_unaligned(sr + 32u);
        const HVX_Vector s2 = tw_vload_unaligned(sr + 64u);
        const HVX_Vector s3 = tw_vload_unaligned(sr + 96u);

        const HVX_Vector nw0 = tw_vsplat_f32(-w0[r]);
        a0 = tw_vfma_sf(a0, s0, nw0);
        a1 = tw_vfma_sf(a1, s1, nw0);
        a2 = tw_vfma_sf(a2, s2, nw0);
        a3 = tw_vfma_sf(a3, s3, nw0);

        const HVX_Vector qv0 = tw_vsplat_f32(q0[r]);
        b0 = tw_vfma_sf(b0, s0, qv0);
        b1 = tw_vfma_sf(b1, s1, qv0);
        b2 = tw_vfma_sf(b2, s2, qv0);
        b3 = tw_vfma_sf(b3, s3, qv0);
    }

    tw_vstore_aligned(vt0 + 0u,  a0);
    tw_vstore_aligned(vt0 + 32u, a1);
    tw_vstore_aligned(vt0 + 64u, a2);
    tw_vstore_aligned(vt0 + 96u, a3);
    tw_vstore_aligned(ob0 + 0u,  b0);
    tw_vstore_aligned(ob0 + 32u, b1);
    tw_vstore_aligned(ob0 + 64u, b2);
    tw_vstore_aligned(ob0 + 96u, b3);
}

/* Register-resident 3-token S0 sweep updating V_tilde only (o_out == NULL).
 * 12 acc + 4 S0 + 1 splat = 17 HVX regs < 32 -> 0 spills on v79/v81/v85! */
static __attribute__((noinline)) void tw_s0_sweep_vonly_triple_hvx(
        const float * restrict S0,
        const float * restrict w0,
        const float * restrict w1,
        const float * restrict w2,
        float * restrict vt0,
        float * restrict vt1,
        float * restrict vt2) {
    HVX_Vector a0 = tw_vload_aligned(vt0 + 0u);
    HVX_Vector a1 = tw_vload_aligned(vt0 + 32u);
    HVX_Vector a2 = tw_vload_aligned(vt0 + 64u);
    HVX_Vector a3 = tw_vload_aligned(vt0 + 96u);
    HVX_Vector b0 = tw_vload_aligned(vt1 + 0u);
    HVX_Vector b1 = tw_vload_aligned(vt1 + 32u);
    HVX_Vector b2 = tw_vload_aligned(vt1 + 64u);
    HVX_Vector b3 = tw_vload_aligned(vt1 + 96u);
    HVX_Vector c0 = tw_vload_aligned(vt2 + 0u);
    HVX_Vector c1 = tw_vload_aligned(vt2 + 32u);
    HVX_Vector c2 = tw_vload_aligned(vt2 + 64u);
    HVX_Vector c3 = tw_vload_aligned(vt2 + 96u);

    #pragma nounroll
    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
        const float *sr = S0 + (size_t)r * Q4_TREEWY_HEAD_DIM;
        const HVX_Vector s0 = tw_vload_unaligned(sr + 0u);
        const HVX_Vector s1 = tw_vload_unaligned(sr + 32u);
        const HVX_Vector s2 = tw_vload_unaligned(sr + 64u);
        const HVX_Vector s3 = tw_vload_unaligned(sr + 96u);

        const HVX_Vector nw0 = tw_vsplat_f32(-w0[r]);
        a0 = tw_vfma_sf(a0, s0, nw0);
        a1 = tw_vfma_sf(a1, s1, nw0);
        a2 = tw_vfma_sf(a2, s2, nw0);
        a3 = tw_vfma_sf(a3, s3, nw0);

        const HVX_Vector nw1 = tw_vsplat_f32(-w1[r]);
        b0 = tw_vfma_sf(b0, s0, nw1);
        b1 = tw_vfma_sf(b1, s1, nw1);
        b2 = tw_vfma_sf(b2, s2, nw1);
        b3 = tw_vfma_sf(b3, s3, nw1);

        const HVX_Vector nw2 = tw_vsplat_f32(-w2[r]);
        c0 = tw_vfma_sf(c0, s0, nw2);
        c1 = tw_vfma_sf(c1, s1, nw2);
        c2 = tw_vfma_sf(c2, s2, nw2);
        c3 = tw_vfma_sf(c3, s3, nw2);
    }

    tw_vstore_aligned(vt0 + 0u,  a0);
    tw_vstore_aligned(vt0 + 32u, a1);
    tw_vstore_aligned(vt0 + 64u, a2);
    tw_vstore_aligned(vt0 + 96u, a3);
    tw_vstore_aligned(vt1 + 0u,  b0);
    tw_vstore_aligned(vt1 + 32u, b1);
    tw_vstore_aligned(vt1 + 64u, b2);
    tw_vstore_aligned(vt1 + 96u, b3);
    tw_vstore_aligned(vt2 + 0u,  c0);
    tw_vstore_aligned(vt2 + 32u, c1);
    tw_vstore_aligned(vt2 + 64u, c2);
    tw_vstore_aligned(vt2 + 96u, c3);
}

static __attribute__((noinline)) void tw_s0_sweep_vonly_single_hvx(
        const float * restrict S0,
        const float * restrict w0,
        float * restrict vt0) {
    HVX_Vector a0 = tw_vload_aligned(vt0 + 0u);
    HVX_Vector a1 = tw_vload_aligned(vt0 + 32u);
    HVX_Vector a2 = tw_vload_aligned(vt0 + 64u);
    HVX_Vector a3 = tw_vload_aligned(vt0 + 96u);

    #pragma nounroll
    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
        const float *sr = S0 + (size_t)r * Q4_TREEWY_HEAD_DIM;
        const HVX_Vector nw0 = tw_vsplat_f32(-w0[r]);
        a0 = tw_vfma_sf(a0, tw_vload_unaligned(sr + 0u),  nw0);
        a1 = tw_vfma_sf(a1, tw_vload_unaligned(sr + 32u), nw0);
        a2 = tw_vfma_sf(a2, tw_vload_unaligned(sr + 64u), nw0);
        a3 = tw_vfma_sf(a3, tw_vload_unaligned(sr + 96u), nw0);
    }

    tw_vstore_aligned(vt0 + 0u,  a0);
    tw_vstore_aligned(vt0 + 32u, a1);
    tw_vstore_aligned(vt0 + 64u, a2);
    tw_vstore_aligned(vt0 + 96u, a3);
}

/* Single-call flat hardware loop0 rank-1..4 commit helpers with V_tilde resident in HVX
 * registers across all 128 rows (0 v_tilde loads inside r=0..127, 0 nested loops, 0 spills!).
 * Rank-4 processes two 64-column halves (8 V_tilde regs live per loop vs 16) so peak HVX
 * pressure stays <= 19/32 regs with 0 vector stack spills across Hexagon v79, v81, and v85. */
static __attribute__((noinline)) void tw_commit_rank4_half_hvx(
        float * restrict S_half,
        float scale_s,
        int do_scale,
        const float * restrict k0, float d0, const float * restrict vt0_half,
        const float * restrict k1, float d1, const float * restrict vt1_half,
        const float * restrict k2, float d2, const float * restrict vt2_half,
        const float * restrict k3, float d3, const float * restrict vt3_half) {
    const HVX_Vector vdec = tw_vsplat_f32(scale_s);
    const HVX_Vector u0_0 = tw_vload_unaligned(vt0_half + 0u);
    const HVX_Vector u0_1 = tw_vload_unaligned(vt0_half + 32u);
    const HVX_Vector u1_0 = tw_vload_unaligned(vt1_half + 0u);
    const HVX_Vector u1_1 = tw_vload_unaligned(vt1_half + 32u);
    const HVX_Vector u2_0 = tw_vload_unaligned(vt2_half + 0u);
    const HVX_Vector u2_1 = tw_vload_unaligned(vt2_half + 32u);
    const HVX_Vector u3_0 = tw_vload_unaligned(vt3_half + 0u);
    const HVX_Vector u3_1 = tw_vload_unaligned(vt3_half + 32u);

    if (do_scale) {
        #pragma nounroll
        for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
            float *sr = S_half + (size_t)r * Q4_TREEWY_HEAD_DIM;
            HVX_Vector s0 = tw_vmul_sf(tw_vload_unaligned(sr + 0u),  vdec);
            HVX_Vector s1 = tw_vmul_sf(tw_vload_unaligned(sr + 32u), vdec);
            const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);
            s0 = tw_vfma_sf(s0, u0_0, kv0); s1 = tw_vfma_sf(s1, u0_1, kv0);
            const HVX_Vector kv1 = tw_vsplat_f32(d1 * k1[r]);
            s0 = tw_vfma_sf(s0, u1_0, kv1); s1 = tw_vfma_sf(s1, u1_1, kv1);
            const HVX_Vector kv2 = tw_vsplat_f32(d2 * k2[r]);
            s0 = tw_vfma_sf(s0, u2_0, kv2); s1 = tw_vfma_sf(s1, u2_1, kv2);
            const HVX_Vector kv3 = tw_vsplat_f32(d3 * k3[r]);
            s0 = tw_vfma_sf(s0, u3_0, kv3); s1 = tw_vfma_sf(s1, u3_1, kv3);
            tw_vstore_unaligned(sr + 0u,  s0);
            tw_vstore_unaligned(sr + 32u, s1);
        }
    } else {
        #pragma nounroll
        for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
            float *sr = S_half + (size_t)r * Q4_TREEWY_HEAD_DIM;
            HVX_Vector s0 = tw_vload_unaligned(sr + 0u);
            HVX_Vector s1 = tw_vload_unaligned(sr + 32u);
            const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);
            s0 = tw_vfma_sf(s0, u0_0, kv0); s1 = tw_vfma_sf(s1, u0_1, kv0);
            const HVX_Vector kv1 = tw_vsplat_f32(d1 * k1[r]);
            s0 = tw_vfma_sf(s0, u1_0, kv1); s1 = tw_vfma_sf(s1, u1_1, kv1);
            const HVX_Vector kv2 = tw_vsplat_f32(d2 * k2[r]);
            s0 = tw_vfma_sf(s0, u2_0, kv2); s1 = tw_vfma_sf(s1, u2_1, kv2);
            const HVX_Vector kv3 = tw_vsplat_f32(d3 * k3[r]);
            s0 = tw_vfma_sf(s0, u3_0, kv3); s1 = tw_vfma_sf(s1, u3_1, kv3);
            tw_vstore_unaligned(sr + 0u,  s0);
            tw_vstore_unaligned(sr + 32u, s1);
        }
    }
}

static inline void tw_commit_rank4_hvx(
        float * restrict S,
        float scale_s,
        int do_scale,
        const float * restrict k0, float d0, const float * restrict vt0,
        const float * restrict k1, float d1, const float * restrict vt1,
        const float * restrict k2, float d2, const float * restrict vt2,
        const float * restrict k3, float d3, const float * restrict vt3) {
    tw_commit_rank4_half_hvx(S + 0u, scale_s, do_scale,
                             k0, d0, vt0 + 0u,
                             k1, d1, vt1 + 0u,
                             k2, d2, vt2 + 0u,
                             k3, d3, vt3 + 0u);
    tw_commit_rank4_half_hvx(S + 64u, scale_s, do_scale,
                             k0, d0, vt0 + 64u,
                             k1, d1, vt1 + 64u,
                             k2, d2, vt2 + 64u,
                             k3, d3, vt3 + 64u);
}

static __attribute__((noinline)) void tw_commit_rank3_hvx(
        float * restrict S,
        float scale_s,
        int do_scale,
        const float * restrict k0, float d0, const float * restrict vt0,
        const float * restrict k1, float d1, const float * restrict vt1,
        const float * restrict k2, float d2, const float * restrict vt2) {
    const HVX_Vector vdec = tw_vsplat_f32(scale_s);
    const HVX_Vector u0_0 = tw_vload_unaligned(vt0 + 0u);
    const HVX_Vector u0_1 = tw_vload_unaligned(vt0 + 32u);
    const HVX_Vector u0_2 = tw_vload_unaligned(vt0 + 64u);
    const HVX_Vector u0_3 = tw_vload_unaligned(vt0 + 96u);
    const HVX_Vector u1_0 = tw_vload_unaligned(vt1 + 0u);
    const HVX_Vector u1_1 = tw_vload_unaligned(vt1 + 32u);
    const HVX_Vector u1_2 = tw_vload_unaligned(vt1 + 64u);
    const HVX_Vector u1_3 = tw_vload_unaligned(vt1 + 96u);
    const HVX_Vector u2_0 = tw_vload_unaligned(vt2 + 0u);
    const HVX_Vector u2_1 = tw_vload_unaligned(vt2 + 32u);
    const HVX_Vector u2_2 = tw_vload_unaligned(vt2 + 64u);
    const HVX_Vector u2_3 = tw_vload_unaligned(vt2 + 96u);

    if (do_scale) {
        #pragma nounroll
        for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
            float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;
            HVX_Vector s0 = tw_vmul_sf(tw_vload_unaligned(sr + 0u),  vdec);
            HVX_Vector s1 = tw_vmul_sf(tw_vload_unaligned(sr + 32u), vdec);
            HVX_Vector s2 = tw_vmul_sf(tw_vload_unaligned(sr + 64u), vdec);
            HVX_Vector s3 = tw_vmul_sf(tw_vload_unaligned(sr + 96u), vdec);
            const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);
            s0 = tw_vfma_sf(s0, u0_0, kv0); s1 = tw_vfma_sf(s1, u0_1, kv0);
            s2 = tw_vfma_sf(s2, u0_2, kv0); s3 = tw_vfma_sf(s3, u0_3, kv0);
            const HVX_Vector kv1 = tw_vsplat_f32(d1 * k1[r]);
            s0 = tw_vfma_sf(s0, u1_0, kv1); s1 = tw_vfma_sf(s1, u1_1, kv1);
            s2 = tw_vfma_sf(s2, u1_2, kv1); s3 = tw_vfma_sf(s3, u1_3, kv1);
            const HVX_Vector kv2 = tw_vsplat_f32(d2 * k2[r]);
            s0 = tw_vfma_sf(s0, u2_0, kv2); s1 = tw_vfma_sf(s1, u2_1, kv2);
            s2 = tw_vfma_sf(s2, u2_2, kv2); s3 = tw_vfma_sf(s3, u2_3, kv2);
            tw_vstore_unaligned(sr + 0u,  s0);
            tw_vstore_unaligned(sr + 32u, s1);
            tw_vstore_unaligned(sr + 64u, s2);
            tw_vstore_unaligned(sr + 96u, s3);
        }
    } else {
        #pragma nounroll
        for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
            float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;
            HVX_Vector s0 = tw_vload_unaligned(sr + 0u);
            HVX_Vector s1 = tw_vload_unaligned(sr + 32u);
            HVX_Vector s2 = tw_vload_unaligned(sr + 64u);
            HVX_Vector s3 = tw_vload_unaligned(sr + 96u);
            const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);
            s0 = tw_vfma_sf(s0, u0_0, kv0); s1 = tw_vfma_sf(s1, u0_1, kv0);
            s2 = tw_vfma_sf(s2, u0_2, kv0); s3 = tw_vfma_sf(s3, u0_3, kv0);
            const HVX_Vector kv1 = tw_vsplat_f32(d1 * k1[r]);
            s0 = tw_vfma_sf(s0, u1_0, kv1); s1 = tw_vfma_sf(s1, u1_1, kv1);
            s2 = tw_vfma_sf(s2, u1_2, kv1); s3 = tw_vfma_sf(s3, u1_3, kv1);
            const HVX_Vector kv2 = tw_vsplat_f32(d2 * k2[r]);
            s0 = tw_vfma_sf(s0, u2_0, kv2); s1 = tw_vfma_sf(s1, u2_1, kv2);
            s2 = tw_vfma_sf(s2, u2_2, kv2); s3 = tw_vfma_sf(s3, u2_3, kv2);
            tw_vstore_unaligned(sr + 0u,  s0);
            tw_vstore_unaligned(sr + 32u, s1);
            tw_vstore_unaligned(sr + 64u, s2);
            tw_vstore_unaligned(sr + 96u, s3);
        }
    }
}

static __attribute__((noinline)) void tw_commit_rank2_hvx(
        float * restrict S,
        float scale_s,
        int do_scale,
        const float * restrict k0, float d0, const float * restrict vt0,
        const float * restrict k1, float d1, const float * restrict vt1) {
    const HVX_Vector vdec = tw_vsplat_f32(scale_s);
    const HVX_Vector u0_0 = tw_vload_unaligned(vt0 + 0u);
    const HVX_Vector u0_1 = tw_vload_unaligned(vt0 + 32u);
    const HVX_Vector u0_2 = tw_vload_unaligned(vt0 + 64u);
    const HVX_Vector u0_3 = tw_vload_unaligned(vt0 + 96u);
    const HVX_Vector u1_0 = tw_vload_unaligned(vt1 + 0u);
    const HVX_Vector u1_1 = tw_vload_unaligned(vt1 + 32u);
    const HVX_Vector u1_2 = tw_vload_unaligned(vt1 + 64u);
    const HVX_Vector u1_3 = tw_vload_unaligned(vt1 + 96u);

    if (do_scale) {
        #pragma nounroll
        for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
            float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;
            HVX_Vector s0 = tw_vmul_sf(tw_vload_unaligned(sr + 0u),  vdec);
            HVX_Vector s1 = tw_vmul_sf(tw_vload_unaligned(sr + 32u), vdec);
            HVX_Vector s2 = tw_vmul_sf(tw_vload_unaligned(sr + 64u), vdec);
            HVX_Vector s3 = tw_vmul_sf(tw_vload_unaligned(sr + 96u), vdec);
            const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);
            s0 = tw_vfma_sf(s0, u0_0, kv0); s1 = tw_vfma_sf(s1, u0_1, kv0);
            s2 = tw_vfma_sf(s2, u0_2, kv0); s3 = tw_vfma_sf(s3, u0_3, kv0);
            const HVX_Vector kv1 = tw_vsplat_f32(d1 * k1[r]);
            s0 = tw_vfma_sf(s0, u1_0, kv1); s1 = tw_vfma_sf(s1, u1_1, kv1);
            s2 = tw_vfma_sf(s2, u1_2, kv1); s3 = tw_vfma_sf(s3, u1_3, kv1);
            tw_vstore_unaligned(sr + 0u,  s0);
            tw_vstore_unaligned(sr + 32u, s1);
            tw_vstore_unaligned(sr + 64u, s2);
            tw_vstore_unaligned(sr + 96u, s3);
        }
    } else {
        #pragma nounroll
        for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
            float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;
            HVX_Vector s0 = tw_vload_unaligned(sr + 0u);
            HVX_Vector s1 = tw_vload_unaligned(sr + 32u);
            HVX_Vector s2 = tw_vload_unaligned(sr + 64u);
            HVX_Vector s3 = tw_vload_unaligned(sr + 96u);
            const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);
            s0 = tw_vfma_sf(s0, u0_0, kv0); s1 = tw_vfma_sf(s1, u0_1, kv0);
            s2 = tw_vfma_sf(s2, u0_2, kv0); s3 = tw_vfma_sf(s3, u0_3, kv0);
            const HVX_Vector kv1 = tw_vsplat_f32(d1 * k1[r]);
            s0 = tw_vfma_sf(s0, u1_0, kv1); s1 = tw_vfma_sf(s1, u1_1, kv1);
            s2 = tw_vfma_sf(s2, u1_2, kv1); s3 = tw_vfma_sf(s3, u1_3, kv1);
            tw_vstore_unaligned(sr + 0u,  s0);
            tw_vstore_unaligned(sr + 32u, s1);
            tw_vstore_unaligned(sr + 64u, s2);
            tw_vstore_unaligned(sr + 96u, s3);
        }
    }
}

static __attribute__((noinline)) void tw_commit_rank1_hvx(
        float * restrict S,
        float scale_s,
        int do_scale,
        const float * restrict k0, float d0, const float * restrict vt0) {
    const HVX_Vector vdec = tw_vsplat_f32(scale_s);
    const HVX_Vector u0_0 = tw_vload_unaligned(vt0 + 0u);
    const HVX_Vector u0_1 = tw_vload_unaligned(vt0 + 32u);
    const HVX_Vector u0_2 = tw_vload_unaligned(vt0 + 64u);
    const HVX_Vector u0_3 = tw_vload_unaligned(vt0 + 96u);

    if (do_scale) {
        #pragma nounroll
        for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
            float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;
            const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);
            tw_vstore_unaligned(sr + 0u,  tw_vfma_sf(tw_vmul_sf(tw_vload_unaligned(sr + 0u),  vdec), u0_0, kv0));
            tw_vstore_unaligned(sr + 32u, tw_vfma_sf(tw_vmul_sf(tw_vload_unaligned(sr + 32u), vdec), u0_1, kv0));
            tw_vstore_unaligned(sr + 64u, tw_vfma_sf(tw_vmul_sf(tw_vload_unaligned(sr + 64u), vdec), u0_2, kv0));
            tw_vstore_unaligned(sr + 96u, tw_vfma_sf(tw_vmul_sf(tw_vload_unaligned(sr + 96u), vdec), u0_3, kv0));
        }
    } else {
        #pragma nounroll
        for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
            float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;
            const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);
            tw_vstore_unaligned(sr + 0u,  tw_vfma_sf(tw_vload_unaligned(sr + 0u),  u0_0, kv0));
            tw_vstore_unaligned(sr + 32u, tw_vfma_sf(tw_vload_unaligned(sr + 32u), u0_1, kv0));
            tw_vstore_unaligned(sr + 64u, tw_vfma_sf(tw_vload_unaligned(sr + 64u), u0_2, kv0));
            tw_vstore_unaligned(sr + 96u, tw_vfma_sf(tw_vload_unaligned(sr + 96u), u0_3, kv0));
        }
    }
}

#else /* Portable ISO C11 (ARM64 base-v8 / x86-64 / non-HVX) */

static float tw_dot128_aligned(const float *a, const float *b) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; d += 4u) {
        s0 += a[d + 0u] * b[d + 0u];
        s1 += a[d + 1u] * b[d + 1u];
        s2 += a[d + 2u] * b[d + 2u];
        s3 += a[d + 3u] * b[d + 3u];
    }
    return (s0 + s1) + (s2 + s3);
}

static void tw_scale_copy128(float *dst, const float *src, float scale) {
    for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; ++d) {
        dst[d] = scale * src[d];
    }
}

static void tw_axpy128_aligned(float *dst, const float *src, float alpha) {
    for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; ++d) {
        dst[d] += alpha * src[d];
    }
}

#endif /* Q4_TREEWY_USE_HVX */

/* =========================================================================
 * 2. Tree Topology Validation & Construction
 * ========================================================================= */

int q4_treewy_build_topo(const uint8_t *parent, uint32_t k, q4_treewy_topo_t *out_topo) {
    if (!parent || !out_topo || k == 0u || k > Q4_TREEWY_MAX_K) {
        return Q4_TREEWY_ERR_BAD_TREE;
    }
    if (parent[0] != Q4_TREEWY_NO_PARENT) {
        return Q4_TREEWY_ERR_BAD_TREE;
    }

    q4_treewy_topo_t t;
    memset(&t, 0, sizeof(t));
    for (uint32_t i = 0u; i < Q4_TREEWY_MAX_K; ++i) {
        t.parent[i] = Q4_TREEWY_NO_PARENT;
    }

    t.k = (uint8_t)k;
    t.parent[0] = Q4_TREEWY_NO_PARENT;
    t.depth[0] = 0u;
    t.anc_mask[0] = 1u;

    uint32_t max_d = 0u;
    uint32_t strict_edges = 0u;

    for (uint32_t i = 1u; i < k; ++i) {
        const uint8_t p = parent[i];
        if (p >= i) {
            return Q4_TREEWY_ERR_BAD_TREE;
        }
        t.parent[i] = p;
        t.out_deg[p]++;
        t.depth[i] = (uint8_t)(t.depth[p] + 1u);
        if (t.depth[i] > max_d) max_d = t.depth[i];
        t.anc_mask[i] = (uint16_t)(t.anc_mask[p] | (uint16_t)(1u << i));
        strict_edges += (uint32_t)t.depth[i];
    }

    uint32_t n_forks = 0u;
    uint32_t n_leaves = 0u;
    for (uint32_t i = 0u; i < k; ++i) {
        if (t.out_deg[i] >= 2u) n_forks++;
        if (t.out_deg[i] == 0u) n_leaves++;
    }

    t.max_depth = (uint8_t)max_d;
    t.n_forks = (uint8_t)n_forks;
    t.n_leaves = (uint8_t)n_leaves;
    t.strict_anc_edges = (uint16_t)strict_edges;
    *out_topo = t;
    return Q4_TREEWY_OK;
}

int q4_treewy_build_mfd_topo(uint32_t n_branches, uint32_t branch_depth, q4_treewy_topo_t *out_topo) {
    if (!out_topo || n_branches == 0u || n_branches > 15u) {
        return Q4_TREEWY_ERR_INVALID_ARG;
    }
    if (branch_depth == 0u) {
        uint8_t p0[1] = { Q4_TREEWY_NO_PARENT };
        return q4_treewy_build_topo(p0, 1u, out_topo);
    }
    if (branch_depth > (Q4_TREEWY_MAX_K - 1u) / n_branches) {
        return Q4_TREEWY_ERR_BAD_TREE;
    }
    const uint32_t k = 1u + n_branches * branch_depth;
    uint8_t parent[Q4_TREEWY_MAX_K];
    parent[0] = Q4_TREEWY_NO_PARENT;
    uint32_t idx = 1u;
    for (uint32_t m = 0u; m < n_branches; ++m) {
        for (uint32_t d = 0u; d < branch_depth; ++d) {
            parent[idx] = (d == 0u) ? 0u : (uint8_t)(idx - 1u);
            idx++;
        }
    }
    return q4_treewy_build_topo(parent, k, out_topo);
}

int q4_treewy_build_linear_topo(uint32_t k, q4_treewy_topo_t *out_topo) {
    if (!out_topo || k == 0u || k > Q4_TREEWY_MAX_K) {
        return Q4_TREEWY_ERR_BAD_TREE;
    }
    uint8_t parent[Q4_TREEWY_MAX_K];
    parent[0] = Q4_TREEWY_NO_PARENT;
    for (uint32_t i = 1u; i < k; ++i) {
        parent[i] = (uint8_t)(i - 1u);
    }
    return q4_treewy_build_topo(parent, k, out_topo);
}

int q4_treewy_extract_path(const q4_treewy_topo_t *topo,
                           uint8_t node_idx,
                           uint8_t out_path[Q4_TREEWY_MAX_K],
                           uint32_t *out_len) {
    if (!topo || !out_path || !out_len || topo->k == 0u || topo->k > Q4_TREEWY_MAX_K) {
        return Q4_TREEWY_ERR_INVALID_ARG;
    }
    if (node_idx >= topo->k) {
        return Q4_TREEWY_ERR_BAD_PATH;
    }
    uint8_t rev[Q4_TREEWY_MAX_K];
    uint32_t len = 0u;
    uint8_t cur = node_idx;
    while (cur != Q4_TREEWY_NO_PARENT) {
        if (len >= Q4_TREEWY_MAX_K || cur >= topo->k) {
            return Q4_TREEWY_ERR_BAD_TREE;
        }
        rev[len++] = cur;
        if (cur == 0u) break;
        const uint8_t p = topo->parent[cur];
        if (p >= cur) return Q4_TREEWY_ERR_BAD_TREE;
        cur = p;
    }
    if (len == 0u || rev[len - 1u] != 0u) {
        return Q4_TREEWY_ERR_BAD_TREE;
    }
    for (uint32_t i = 0u; i < len; ++i) {
        out_path[i] = rev[len - 1u - i];
    }
    *out_len = len;
    return Q4_TREEWY_OK;
}

/* =========================================================================
 * 3. TreeWY Exact K <= 16 GDN Tree Verifier (1 Read, 0 Writes of S0!)
 * ========================================================================= */

static int treewy_validate_topo_internal(const q4_treewy_topo_t *topo) {
    if (!topo || topo->k == 0u || topo->k > Q4_TREEWY_MAX_K) {
        return Q4_TREEWY_ERR_BAD_TREE;
    }
    if (topo->parent[0] != Q4_TREEWY_NO_PARENT || topo->anc_mask[0] != 1u) {
        return Q4_TREEWY_ERR_BAD_TREE;
    }
    for (uint32_t i = 1u; i < (uint32_t)topo->k; ++i) {
        const uint8_t p = topo->parent[i];
        if (p >= i) return Q4_TREEWY_ERR_BAD_TREE;
        const uint16_t expect_mask = (uint16_t)(topo->anc_mask[p] | (uint16_t)(1u << i));
        if (topo->anc_mask[i] != expect_mask) return Q4_TREEWY_ERR_BAD_TREE;
    }
    return Q4_TREEWY_OK;
}

int q4_treewy_verify_head_f32(const float *S0,
                              const q4_treewy_topo_t *topo,
                              const float *q, uint32_t q_stride,
                              const float *k, uint32_t k_stride,
                              const float *v, uint32_t v_stride,
                              const float *g_exp, uint32_t g_stride,
                              const float *beta, uint32_t b_stride,
                              float out_scale,
                              float *o_out, uint32_t o_stride,
                              float *v_tilde_out,
                              q4_treewy_scratch_t *scratch,
                              q4_treewy_stats_t *out_stats) {
    if (!S0 || !topo || !k || !v || !g_exp || !beta || !scratch) {
        return Q4_TREEWY_ERR_INVALID_ARG;
    }
    /* Fail closed on unaligned scratch so Hexagon HVX aligned vmem can never
     * silently mask (addr & ~127) and overwrite bytes preceding scratch! */
    if (((uintptr_t)scratch & 127u) != 0u) {
        return Q4_TREEWY_ERR_INVALID_ARG;
    }
    if (o_out && (!q || (o_stride > 0u && o_stride < Q4_TREEWY_HEAD_DIM))) {
        return Q4_TREEWY_ERR_INVALID_ARG;
    }
    int t_rc = treewy_validate_topo_internal(topo);
    if (t_rc != Q4_TREEWY_OK) {
        return t_rc;
    }

    const uint32_t K = (uint32_t)topo->k;
    const uint32_t qs = (q_stride > 0u) ? q_stride : Q4_TREEWY_HEAD_DIM;
    const uint32_t ks = (k_stride > 0u) ? k_stride : Q4_TREEWY_HEAD_DIM;
    const uint32_t vs = (v_stride > 0u) ? v_stride : Q4_TREEWY_HEAD_DIM;
    const uint32_t gs = (g_stride > 0u) ? g_stride : 1u;
    const uint32_t bs = (b_stride > 0u) ? b_stride : 1u;
    const uint32_t os = (o_stride > 0u) ? o_stride : Q4_TREEWY_HEAD_DIM;
    const float scale = (isfinite(out_scale) && out_scale > 0.0f)
                            ? out_scale
                            : Q4_TREEWY_SCALE_DEFAULT;

    /* 1. Compute exact path-wise multiplicative decays in FP64 (zero Inf-Inf NaN
     *    even when gamma_u == 0.0f or gamma_u == 1.0f!) and gather aligned K/Q. */
    double dec_root64[Q4_TREEWY_MAX_K];
    double dec_ij64[Q4_TREEWY_MAX_K][Q4_TREEWY_MAX_K];
    float b_val[Q4_TREEWY_MAX_K];
    memset(dec_ij64, 0, sizeof(dec_ij64));

    for (uint32_t i = 0u; i < K; ++i) {
        const float gi = treewy_sanitize_decay(g_exp[(size_t)i * gs]);
        const float bi = treewy_sanitize_f32(beta[(size_t)i * bs]);
        b_val[i] = bi;
        if (i == 0u) {
            dec_root64[0] = (double)gi;
            dec_ij64[0][0] = 1.0;
        } else {
            const uint32_t p = (uint32_t)topo->parent[i];
            dec_root64[i] = dec_root64[p] * (double)gi;
            const uint16_t pm = topo->anc_mask[p];
            for (uint32_t j = 0u; j < i; ++j) {
                if ((pm & (uint16_t)(1u << j)) != 0u) {
                    dec_ij64[i][j] = dec_ij64[p][j] * (double)gi;
                }
            }
            dec_ij64[i][i] = 1.0;
        }

        scratch->dec_root[i] = (float)dec_root64[i];
        for (uint32_t j = 0u; j <= i; ++j) {
            scratch->dec_ij[i][j] = (float)dec_ij64[i][j];
        }
        for (uint32_t j = i + 1u; j < K; ++j) {
            scratch->dec_ij[i][j] = 0.0f;
        }

        memcpy(scratch->k_buf[i], k + (size_t)i * ks, Q4_TREEWY_HEAD_DIM * sizeof(float));
        if (o_out && q) {
            tw_scale_copy128(scratch->q_scaled[i], q + (size_t)i * qs, scratch->dec_root[i] * scale);
        }
    }

    /* 2. Build tree-masked strictly lower-triangular A_T[i][j] and solve BOTH
     *    (I + A_T) W = diag(beta * dec_root) K  and  (I + A_T) U = diag(beta) V
     *    in <= 120 strict-ancestor vector FMAs/head! (U is stored directly in v_tilde.) */
    uint32_t tri_fmas = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        const float bi = b_val[i];
        tw_scale_copy128(scratch->w_mat[i], scratch->k_buf[i], bi * scratch->dec_root[i]);
        tw_scale_copy128(scratch->v_tilde[i], v + (size_t)i * vs, bi);

        const uint16_t strict_anc = (uint16_t)(topo->anc_mask[i] & (uint16_t)(~(1u << i)));
        for (uint32_t j = 0u; j < i; ++j) {
            if ((strict_anc & (uint16_t)(1u << j)) == 0u) {
                scratch->a_mat[i][j] = 0.0f;
                continue;
            }
            const float kk = tw_dot128_aligned(scratch->k_buf[i], scratch->k_buf[j]);
            const float aij = bi * scratch->dec_ij[i][j] * kk;
            scratch->a_mat[i][j] = aij;
            if (aij != 0.0f) {
                tw_axpy128_aligned(scratch->w_mat[i], scratch->w_mat[j], -aij);
                tw_axpy128_aligned(scratch->v_tilde[i], scratch->v_tilde[j], -aij);
            }
            tri_fmas++;
        }
        for (uint32_t j = i; j < K; ++j) {
            scratch->a_mat[i][j] = 0.0f;
        }
    }

    /* 3. Single-read, zero-write sweep over S_0 (64 KiB read ONCE, 0 writes!):
     *      V_tilde[i] <- U[i] - W[i] @ S_0
     *      o_buf[i]   <- (dec_root[i] * scale * q[i]) @ S_0 */
    const int compute_o = (o_out != NULL) ? 1 : 0;

#if Q4_TREEWY_USE_HVX
    if (compute_o) {
        uint32_t i = 0u;
        for (; i + 1u < K; i += 2u) {
            tw_s0_sweep_vo_pair_hvx(S0,
                                    scratch->w_mat[i],      scratch->w_mat[i + 1u],
                                    scratch->q_scaled[i],   scratch->q_scaled[i + 1u],
                                    scratch->v_tilde[i],    scratch->v_tilde[i + 1u],
                                    scratch->o_buf[i],      scratch->o_buf[i + 1u]);
        }
        if (i < K) {
            tw_s0_sweep_vo_single_hvx(S0, scratch->w_mat[i], scratch->q_scaled[i],
                                      scratch->v_tilde[i], scratch->o_buf[i]);
        }
    } else {
        uint32_t i = 0u;
        for (; i + 2u < K; i += 3u) {
            tw_s0_sweep_vonly_triple_hvx(S0,
                                         scratch->w_mat[i],      scratch->w_mat[i + 1u],
                                         scratch->w_mat[i + 2u],
                                         scratch->v_tilde[i],    scratch->v_tilde[i + 1u],
                                         scratch->v_tilde[i + 2u]);
        }
        for (; i < K; ++i) {
            tw_s0_sweep_vonly_single_hvx(S0, scratch->w_mat[i], scratch->v_tilde[i]);
        }
    }
#else
    if (compute_o) {
        memset(scratch->o_buf, 0, (size_t)K * Q4_TREEWY_HEAD_DIM * sizeof(float));
    }
    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
        const float *sr = S0 + (size_t)r * Q4_TREEWY_HEAD_DIM;
        for (uint32_t i = 0u; i < K; ++i) {
            const float nw = -scratch->w_mat[i][r];
            float *vt = scratch->v_tilde[i];
            for (uint32_t c = 0u; c < Q4_TREEWY_HEAD_DIM; ++c) {
                vt[c] += nw * sr[c];
            }
            if (compute_o) {
                const float qv = scratch->q_scaled[i][r];
                float *ob = scratch->o_buf[i];
                for (uint32_t c = 0u; c < Q4_TREEWY_HEAD_DIM; ++c) {
                    ob[c] += qv * sr[c];
                }
            }
        }
    }
#endif

    /* 4. Exact tree-masked intra-tree attention output (0 reads of S_0!):
     *      o_out[i] = o_buf[i] + sum_{j <=_T i} (dec[i][j] * <q_i, k_j> * scale) * V_tilde[j] */
    if (compute_o) {
        /* Re-use q_scaled to hold contiguous 128B-aligned raw q[i] for HVX dot products */
        for (uint32_t i = 0u; i < K; ++i) {
            memcpy(scratch->q_scaled[i], q + (size_t)i * qs, Q4_TREEWY_HEAD_DIM * sizeof(float));
            const uint16_t mask_i = topo->anc_mask[i];
            for (uint32_t j = 0u; j <= i; ++j) {
                if ((mask_i & (uint16_t)(1u << j)) == 0u) {
                    scratch->qk_w[i][j] = 0.0f;
                    continue;
                }
                const float qk = tw_dot128_aligned(scratch->q_scaled[i], scratch->k_buf[j]);
                const float w = scratch->dec_ij[i][j] * qk * scale;
                scratch->qk_w[i][j] = w;
                if (w != 0.0f) {
                    tw_axpy128_aligned(scratch->o_buf[i], scratch->v_tilde[j], w);
                }
            }
            memcpy(o_out + (size_t)i * os, scratch->o_buf[i], Q4_TREEWY_HEAD_DIM * sizeof(float));
        }
    }

    if (v_tilde_out && v_tilde_out != &scratch->v_tilde[0][0]) {
        memcpy(v_tilde_out, scratch->v_tilde, (size_t)K * Q4_TREEWY_HEAD_DIM * sizeof(float));
    }

    if (out_stats) {
        out_stats->k = K;
        out_stats->tri_solve_fmas = tri_fmas;
        out_stats->s0_reads = 1u;
        out_stats->s0_writes = 0u;
        out_stats->vtcm_pseudo_bytes = K * Q4_TREEWY_HEAD_DIM * (uint32_t)sizeof(float);
        out_stats->accept_len = 0u;
    }
    return Q4_TREEWY_OK;
}

int q4_treewy_verify_head_log_f32(const float *S0,
                                  const q4_treewy_topo_t *topo,
                                  const float *q, uint32_t q_stride,
                                  const float *k, uint32_t k_stride,
                                  const float *v, uint32_t v_stride,
                                  const float *gate_log, uint32_t g_stride,
                                  const float *beta, uint32_t b_stride,
                                  float out_scale,
                                  float *o_out, uint32_t o_stride,
                                  float *v_tilde_out,
                                  q4_treewy_scratch_t *scratch,
                                  q4_treewy_stats_t *out_stats) {
    if (!topo || !gate_log || topo->k == 0u || topo->k > Q4_TREEWY_MAX_K) {
        return Q4_TREEWY_ERR_INVALID_ARG;
    }
    const uint32_t gs = (g_stride > 0u) ? g_stride : 1u;
    float g_exp_local[Q4_TREEWY_MAX_K];
    for (uint32_t i = 0u; i < (uint32_t)topo->k; ++i) {
        g_exp_local[i] = treewy_log_to_decay(gate_log[(size_t)i * gs]);
    }
    return q4_treewy_verify_head_f32(S0, topo, q, q_stride, k, k_stride, v, v_stride,
                                     g_exp_local, 1u, beta, b_stride, out_scale,
                                     o_out, o_stride, v_tilde_out, scratch, out_stats);
}

/* =========================================================================
 * 4. TreeWY Exact Single-Pass Rank-L_acc Commit (1 Read, 1 Write of S!)
 * ========================================================================= */

int q4_treewy_commit_path_f32(float *S,
                              const q4_treewy_topo_t *topo,
                              const uint8_t *accept_path,
                              uint32_t accept_len,
                              const float *k, uint32_t k_stride,
                              const float *g_exp, uint32_t g_stride,
                              const float *v_tilde,
                              q4_treewy_stats_t *out_stats) {
    if (!S || !topo) {
        return Q4_TREEWY_ERR_INVALID_ARG;
    }
    int t_rc = treewy_validate_topo_internal(topo);
    if (t_rc != Q4_TREEWY_OK) {
        return t_rc;
    }
    if (accept_len == 0u) {
        if (out_stats) {
            out_stats->k = topo->k;
            out_stats->tri_solve_fmas = 0u;
            out_stats->s0_reads = 0u;
            out_stats->s0_writes = 0u;
            out_stats->vtcm_pseudo_bytes = 0u;
            out_stats->accept_len = 0u;
        }
        return Q4_TREEWY_OK;
    }
    if (!accept_path || !k || !g_exp || !v_tilde || accept_len > (uint32_t)topo->k) {
        return Q4_TREEWY_ERR_BAD_PATH;
    }
    if (accept_path[0] != 0u) {
        return Q4_TREEWY_ERR_BAD_PATH;
    }
    for (uint32_t s = 1u; s < accept_len; ++s) {
        const uint8_t cur = accept_path[s];
        if (cur >= topo->k || topo->parent[cur] != accept_path[s - 1u]) {
            return Q4_TREEWY_ERR_BAD_PATH;
        }
    }

    const uint32_t ks = (k_stride > 0u) ? k_stride : Q4_TREEWY_HEAD_DIM;
    const uint32_t gs = (g_stride > 0u) ? g_stride : 1u;

    /* Compute suffix path decays dec(a, p_s) backwards from leaf a = p_{L-1} in FP64 */
    double dec_to_end64[Q4_TREEWY_MAX_K];
    dec_to_end64[accept_len - 1u] = 1.0;
    for (uint32_t s = accept_len - 1u; s > 0u; --s) {
        const uint32_t node_next = (uint32_t)accept_path[s];
        const float gn = treewy_sanitize_decay(g_exp[(size_t)node_next * gs]);
        dec_to_end64[s - 1u] = dec_to_end64[s] * (double)gn;
    }
    const float g0 = treewy_sanitize_decay(g_exp[(size_t)accept_path[0] * gs]);
    const float dec_root_a = (float)(dec_to_end64[0] * (double)g0);

#if Q4_TREEWY_USE_HVX
    float dec_s_f32[Q4_TREEWY_MAX_K];
    for (uint32_t s = 0u; s < accept_len; ++s) {
        dec_s_f32[s] = (float)dec_to_end64[s];
    }
    uint32_t s = 0u;
    while (s < accept_len) {
        const uint32_t rem = accept_len - s;
        const int do_sc = (s == 0u) ? 1 : 0;
        const float sc  = do_sc ? dec_root_a : 1.0f;
        if (rem >= 4u) {
            const uint32_t p0 = (uint32_t)accept_path[s + 0u];
            const uint32_t p1 = (uint32_t)accept_path[s + 1u];
            const uint32_t p2 = (uint32_t)accept_path[s + 2u];
            const uint32_t p3 = (uint32_t)accept_path[s + 3u];
            tw_commit_rank4_hvx(S, sc, do_sc,
                                k + (size_t)p0 * ks, dec_s_f32[s + 0u], v_tilde + (size_t)p0 * Q4_TREEWY_HEAD_DIM,
                                k + (size_t)p1 * ks, dec_s_f32[s + 1u], v_tilde + (size_t)p1 * Q4_TREEWY_HEAD_DIM,
                                k + (size_t)p2 * ks, dec_s_f32[s + 2u], v_tilde + (size_t)p2 * Q4_TREEWY_HEAD_DIM,
                                k + (size_t)p3 * ks, dec_s_f32[s + 3u], v_tilde + (size_t)p3 * Q4_TREEWY_HEAD_DIM);
            s += 4u;
        } else if (rem == 3u) {
            const uint32_t p0 = (uint32_t)accept_path[s + 0u];
            const uint32_t p1 = (uint32_t)accept_path[s + 1u];
            const uint32_t p2 = (uint32_t)accept_path[s + 2u];
            tw_commit_rank3_hvx(S, sc, do_sc,
                                k + (size_t)p0 * ks, dec_s_f32[s + 0u], v_tilde + (size_t)p0 * Q4_TREEWY_HEAD_DIM,
                                k + (size_t)p1 * ks, dec_s_f32[s + 1u], v_tilde + (size_t)p1 * Q4_TREEWY_HEAD_DIM,
                                k + (size_t)p2 * ks, dec_s_f32[s + 2u], v_tilde + (size_t)p2 * Q4_TREEWY_HEAD_DIM);
            s += 3u;
        } else if (rem == 2u) {
            const uint32_t p0 = (uint32_t)accept_path[s + 0u];
            const uint32_t p1 = (uint32_t)accept_path[s + 1u];
            tw_commit_rank2_hvx(S, sc, do_sc,
                                k + (size_t)p0 * ks, dec_s_f32[s + 0u], v_tilde + (size_t)p0 * Q4_TREEWY_HEAD_DIM,
                                k + (size_t)p1 * ks, dec_s_f32[s + 1u], v_tilde + (size_t)p1 * Q4_TREEWY_HEAD_DIM);
            s += 2u;
        } else {
            const uint32_t p0 = (uint32_t)accept_path[s + 0u];
            tw_commit_rank1_hvx(S, sc, do_sc,
                                k + (size_t)p0 * ks, dec_s_f32[s + 0u], v_tilde + (size_t)p0 * Q4_TREEWY_HEAD_DIM);
            s += 1u;
        }
    }
#else
    float dec_s_f32[Q4_TREEWY_MAX_K];
    for (uint32_t s = 0u; s < accept_len; ++s) {
        dec_s_f32[s] = (float)dec_to_end64[s];
    }
    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
        float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;
        for (uint32_t c = 0u; c < Q4_TREEWY_HEAD_DIM; ++c) {
            sr[c] *= dec_root_a;
        }
        for (uint32_t s = 0u; s < accept_len; ++s) {
            const uint32_t ps = (uint32_t)accept_path[s];
            const float kr = dec_s_f32[s] * k[(size_t)ps * ks + r];
            const float *vp = v_tilde + (size_t)ps * Q4_TREEWY_HEAD_DIM;
            for (uint32_t c = 0u; c < Q4_TREEWY_HEAD_DIM; ++c) {
                sr[c] += kr * vp[c];
            }
        }
    }
#endif

    if (out_stats) {
        out_stats->k = topo->k;
        out_stats->tri_solve_fmas = 0u;
        out_stats->s0_reads = 1u;
        out_stats->s0_writes = 1u;
        out_stats->vtcm_pseudo_bytes = accept_len * Q4_TREEWY_HEAD_DIM * (uint32_t)sizeof(float);
        out_stats->accept_len = accept_len;
    }
    return Q4_TREEWY_OK;
}

/* =========================================================================
 * 5. Exact Step-by-Step Sequential GDN Reference (Matches deltanet_hmx.c)
 * ========================================================================= */

static void treewy_ref_single_step(float *S,
                                   const float *q,
                                   const float *k,
                                   const float *v,
                                   float g,
                                   float beta,
                                   float scale,
                                   float *o_out) {
    float kv[Q4_TREEWY_HEAD_DIM];
    float delta[Q4_TREEWY_HEAD_DIM];
    float o_acc[Q4_TREEWY_HEAD_DIM];
    memset(kv, 0, sizeof(kv));
    memset(o_acc, 0, sizeof(o_acc));

    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
        const float kr = k[r];
        const float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;
        for (uint32_t c = 0u; c < Q4_TREEWY_HEAD_DIM; ++c) {
            kv[c] += sr[c] * kr;
        }
    }
    for (uint32_t c = 0u; c < Q4_TREEWY_HEAD_DIM; ++c) {
        delta[c] = (v[c] - g * kv[c]) * beta;
    }
    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {
        const float kr = k[r];
        const float qr = q ? q[r] : 0.0f;
        float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;
        for (uint32_t c = 0u; c < Q4_TREEWY_HEAD_DIM; ++c) {
            const float sv = g * sr[c] + kr * delta[c];
            sr[c] = sv;
            o_acc[c] += sv * qr;
        }
    }
    if (o_out) {
        for (uint32_t c = 0u; c < Q4_TREEWY_HEAD_DIM; ++c) {
            o_out[c] = o_acc[c] * scale;
        }
    }
}

int q4_treewy_ref_seq_verify_and_commit_f32(float *S_inout,
                                            const q4_treewy_topo_t *topo,
                                            const float *q, uint32_t q_stride,
                                            const float *k, uint32_t k_stride,
                                            const float *v, uint32_t v_stride,
                                            const float *g_exp, uint32_t g_stride,
                                            const float *beta, uint32_t b_stride,
                                            float out_scale,
                                            const uint8_t *accept_path,
                                            uint32_t accept_len,
                                            float *o_out, uint32_t o_stride,
                                            float *state_work) {
    if (!S_inout || !topo || !k || !v || !g_exp || !beta || !state_work) {
        return Q4_TREEWY_ERR_INVALID_ARG;
    }
    if (o_out && (!q || (o_stride > 0u && o_stride < Q4_TREEWY_HEAD_DIM))) {
        return Q4_TREEWY_ERR_INVALID_ARG;
    }
    int t_rc = treewy_validate_topo_internal(topo);
    if (t_rc != Q4_TREEWY_OK) {
        return t_rc;
    }
    if (accept_len > 0u) {
        if (!accept_path || accept_len > (uint32_t)topo->k || accept_path[0] != 0u) {
            return Q4_TREEWY_ERR_BAD_PATH;
        }
        for (uint32_t s = 1u; s < accept_len; ++s) {
            if (accept_path[s] >= topo->k || topo->parent[accept_path[s]] != accept_path[s - 1u]) {
                return Q4_TREEWY_ERR_BAD_PATH;
            }
        }
    }

    const uint32_t K = (uint32_t)topo->k;
    const uint32_t qs = (q_stride > 0u) ? q_stride : Q4_TREEWY_HEAD_DIM;
    const uint32_t ks = (k_stride > 0u) ? k_stride : Q4_TREEWY_HEAD_DIM;
    const uint32_t vs = (v_stride > 0u) ? v_stride : Q4_TREEWY_HEAD_DIM;
    const uint32_t gs = (g_stride > 0u) ? g_stride : 1u;
    const uint32_t bs = (b_stride > 0u) ? b_stride : 1u;
    const uint32_t os = (o_stride > 0u) ? o_stride : Q4_TREEWY_HEAD_DIM;
    const float scale = (isfinite(out_scale) && out_scale > 0.0f)
                            ? out_scale
                            : Q4_TREEWY_SCALE_DEFAULT;

    for (uint32_t i = 0u; i < K; ++i) {
        float *Si = state_work + (size_t)i * Q4_TREEWY_STATE_FLOATS;
        const float *S_parent = (i == 0u)
                                    ? S_inout
                                    : (state_work + (size_t)topo->parent[i] * Q4_TREEWY_STATE_FLOATS);
        memcpy(Si, S_parent, Q4_TREEWY_STATE_BYTES);
        const float gi = treewy_sanitize_decay(g_exp[(size_t)i * gs]);
        const float bi = treewy_sanitize_f32(beta[(size_t)i * bs]);
        treewy_ref_single_step(Si,
                               o_out ? (q + (size_t)i * qs) : NULL,
                               k + (size_t)i * ks,
                               v + (size_t)i * vs,
                               gi, bi, scale,
                               o_out ? (o_out + (size_t)i * os) : NULL);
    }

    if (accept_len > 0u) {
        const uint32_t end_node = (uint32_t)accept_path[accept_len - 1u];
        memcpy(S_inout,
               state_work + (size_t)end_node * Q4_TREEWY_STATE_FLOATS,
               Q4_TREEWY_STATE_BYTES);
    }
    return Q4_TREEWY_OK;
}
