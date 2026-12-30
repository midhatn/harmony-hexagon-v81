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
 *       * ZERO live .qf32/.qf16 across conditional branches, vror, or stores
 *         (compile-time-constant 128-row hardware loops keep accumulators in
 *         live .qf32 with peeled r=0 init [NG-ISA-11 safe] and normalize ONCE
 *         via Q6_Vsf_equals_Vqf32 at loop exit; all variable-trip / branching
 *         code keeps IEEE .sf values -> 0 --strict-qf32-phi violations!)
 *       * ZERO <v81 .cur->.qf32 hazards
 *       * ZERO raw 0x5082 qf16 traps
 *   - Division-free audit: zero floating-point divisions and zero rcp/rsqrt
 *     calls anywhere in q4_treewy_gdn.c (exact path-wise multiplicative decays
 *     in dec_ij64; Q4_TREEWY_SCALE_DEFAULT = 1/sqrt(128) precomputed).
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

static inline int treewy_is_finite_f32(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits & 0x7F800000u) != 0x7F800000u);
}

static inline float treewy_sanitize_decay(float g) {
    if (!treewy_is_finite_f32(g) || g <= 0.0f) return 0.0f;
    if (g > 1.0f) return 1.0f;
    return g;
}

static inline float treewy_sanitize_f32(float x) {
    return treewy_is_finite_f32(x) ? x : 0.0f;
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

/* Fast 128-float copy (512 B = 4 HVX vecs) — avoids libc scalar memcpy in hot TreeWY loops! */
static inline void tw_copy128_hvx(float * restrict dst, const float * restrict src) {
    if ((((uintptr_t)dst | (uintptr_t)src) & 127u) == 0u) {
        tw_vstore_aligned(dst + 0u,  tw_vload_aligned(src + 0u));
        tw_vstore_aligned(dst + 32u, tw_vload_aligned(src + 32u));
        tw_vstore_aligned(dst + 64u, tw_vload_aligned(src + 64u));
        tw_vstore_aligned(dst + 96u, tw_vload_aligned(src + 96u));
    } else if (((uintptr_t)dst & 127u) == 0u) {
        tw_vstore_aligned(dst + 0u,  tw_vload_unaligned(src + 0u));
        tw_vstore_aligned(dst + 32u, tw_vload_unaligned(src + 32u));
        tw_vstore_aligned(dst + 64u, tw_vload_unaligned(src + 64u));
        tw_vstore_aligned(dst + 96u, tw_vload_unaligned(src + 96u));
    } else if (((uintptr_t)src & 127u) == 0u) {
        tw_vstore_unaligned(dst + 0u,  tw_vload_aligned(src + 0u));
        tw_vstore_unaligned(dst + 32u, tw_vload_aligned(src + 32u));
        tw_vstore_unaligned(dst + 64u, tw_vload_aligned(src + 64u));
        tw_vstore_unaligned(dst + 96u, tw_vload_aligned(src + 96u));
    } else {
        tw_vstore_unaligned(dst + 0u,  tw_vload_unaligned(src + 0u));
        tw_vstore_unaligned(dst + 32u, tw_vload_unaligned(src + 32u));
        tw_vstore_unaligned(dst + 64u, tw_vload_unaligned(src + 64u));
        tw_vstore_unaligned(dst + 96u, tw_vload_unaligned(src + 96u));
    }
}

/* Exact 0-BIT DIFF HVX 128-float dot-product reduction helper:
 * a0..a3 stay register-resident across batched dots (0 qf32 across branches/vror!). */
static inline float tw_dot128_vecs_hvx(HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3,
                                       const float *b) {
    const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(a0, tw_vload_aligned(b + 0u));
    const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(a1, tw_vload_aligned(b + 32u));
    const HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(a2, tw_vload_aligned(b + 64u));
    const HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(a3, tw_vload_aligned(b + 96u));
    HVX_Vector acc = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p0, p1),
                                 Q6_Vqf32_vadd_Vqf32Vqf32(p2, p3)));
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

/* Batched 1-to-N 128-float dot products: loads a[0..127] ONCE into 4 HVX regs and computes
 * dots[m] = <a, b_mat[idxs[m]]> with literal 0-BIT DIFF vs tw_dot128_aligned! */
static __attribute__((noinline)) void tw_dot128_batch_aligned(
        const float * restrict a,
        const float (* restrict b_mat)[Q4_TREEWY_HEAD_DIM],
        const uint8_t * restrict idxs,
        float * restrict out_dots,
        uint32_t cnt) {
    const HVX_Vector a0 = tw_vload_aligned(a + 0u);
    const HVX_Vector a1 = tw_vload_aligned(a + 32u);
    const HVX_Vector a2 = tw_vload_aligned(a + 64u);
    const HVX_Vector a3 = tw_vload_aligned(a + 96u);
    for (uint32_t m = 0u; m < cnt; ++m) {
        out_dots[m] = tw_dot128_vecs_hvx(a0, a1, a2, a3, b_mat[idxs[m]]);
        __asm__ volatile("" ::: "memory");
    }
}

/* dst[0..127] = scale * src[0..127] (inline fast path for 128B-aligned src; 0 qf32 branch PHIs!). */
static inline void tw_scale_copy128(float * restrict dst, const float * restrict src, float scale) {
    const HVX_Vector vs = tw_vsplat_f32(scale);
    if (((uintptr_t)src & 127u) == 0u) {
        tw_vstore_aligned(dst + 0u,  tw_vmul_sf(tw_vload_aligned(src + 0u),  vs));
        tw_vstore_aligned(dst + 32u, tw_vmul_sf(tw_vload_aligned(src + 32u), vs));
        tw_vstore_aligned(dst + 64u, tw_vmul_sf(tw_vload_aligned(src + 64u), vs));
        tw_vstore_aligned(dst + 96u, tw_vmul_sf(tw_vload_aligned(src + 96u), vs));
    } else {
        tw_vstore_aligned(dst + 0u,  tw_vmul_sf(tw_vload_unaligned(src + 0u),  vs));
        tw_vstore_aligned(dst + 32u, tw_vmul_sf(tw_vload_unaligned(src + 32u), vs));
        tw_vstore_aligned(dst + 64u, tw_vmul_sf(tw_vload_unaligned(src + 64u), vs));
        tw_vstore_aligned(dst + 96u, tw_vmul_sf(tw_vload_unaligned(src + 96u), vs));
    }
}

/* Register-resident multi-AXPY: dst[0..127] += sum_{m=0}^{cnt-1} ws[m] * src[idxs[m]][0..127].
 * Keeps dst (4 HVX regs) resident in IEEE .sf across variable-trip loop (0 qf32 branch PHIs!). */
static __attribute__((noinline)) void tw_axpy_multi128_aligned(
        float * restrict dst,
        const float (* restrict src)[Q4_TREEWY_HEAD_DIM],
        const uint8_t * restrict idxs,
        const float * restrict ws,
        uint32_t cnt) {
    HVX_Vector d0 = tw_vload_aligned(dst + 0u);
    HVX_Vector d1 = tw_vload_aligned(dst + 32u);
    HVX_Vector d2 = tw_vload_aligned(dst + 64u);
    HVX_Vector d3 = tw_vload_aligned(dst + 96u);
    for (uint32_t m = 0u; m < cnt; ++m) {
        const float *s = src[idxs[m]];
        const HVX_Vector vw = tw_vsplat_f32(ws[m]);
        d0 = tw_vfma_sf(d0, tw_vload_aligned(s + 0u),  vw);
        d1 = tw_vfma_sf(d1, tw_vload_aligned(s + 32u), vw);
        d2 = tw_vfma_sf(d2, tw_vload_aligned(s + 64u), vw);
        d3 = tw_vfma_sf(d3, tw_vload_aligned(s + 96u), vw);
    }
    tw_vstore_aligned(dst + 0u,  d0);
    tw_vstore_aligned(dst + 32u, d1);
    tw_vstore_aligned(dst + 64u, d2);
    tw_vstore_aligned(dst + 96u, d3);
}

/* Fused paired multi-AXPY for Phase 2 W/U triangular solve: shares vsplat(ws[m]) & loop
 * overhead across BOTH dst_a (w_mat[i]) and dst_b (v_tilde[i]) -> 0-BIT DIFF, 8 HVX acc regs! */
static __attribute__((noinline)) void tw_axpy_multi128_pair_aligned(
        float * restrict dst_a,
        const float (* restrict src_a)[Q4_TREEWY_HEAD_DIM],
        float * restrict dst_b,
        const float (* restrict src_b)[Q4_TREEWY_HEAD_DIM],
        const uint8_t * restrict idxs,
        const float * restrict ws,
        uint32_t cnt) {
    HVX_Vector a0 = tw_vload_aligned(dst_a + 0u);
    HVX_Vector a1 = tw_vload_aligned(dst_a + 32u);
    HVX_Vector a2 = tw_vload_aligned(dst_a + 64u);
    HVX_Vector a3 = tw_vload_aligned(dst_a + 96u);
    HVX_Vector b0 = tw_vload_aligned(dst_b + 0u);
    HVX_Vector b1 = tw_vload_aligned(dst_b + 32u);
    HVX_Vector b2 = tw_vload_aligned(dst_b + 64u);
    HVX_Vector b3 = tw_vload_aligned(dst_b + 96u);
    for (uint32_t m = 0u; m < cnt; ++m) {
        const uint32_t j = (uint32_t)idxs[m];
        const float *sa = src_a[j];
        const float *sb = src_b[j];
        const HVX_Vector vw = tw_vsplat_f32(ws[m]);
        a0 = tw_vfma_sf(a0, tw_vload_aligned(sa + 0u),  vw);
        a1 = tw_vfma_sf(a1, tw_vload_aligned(sa + 32u), vw);
        a2 = tw_vfma_sf(a2, tw_vload_aligned(sa + 64u), vw);
        a3 = tw_vfma_sf(a3, tw_vload_aligned(sa + 96u), vw);
        b0 = tw_vfma_sf(b0, tw_vload_aligned(sb + 0u),  vw);
        b1 = tw_vfma_sf(b1, tw_vload_aligned(sb + 32u), vw);
        b2 = tw_vfma_sf(b2, tw_vload_aligned(sb + 64u), vw);
        b3 = tw_vfma_sf(b3, tw_vload_aligned(sb + 96u), vw);
        __asm__ volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3),
                              "+v"(b0), "+v"(b1), "+v"(b2), "+v"(b3));
    }
    tw_vstore_aligned(dst_a + 0u,  a0);
    tw_vstore_aligned(dst_a + 32u, a1);
    tw_vstore_aligned(dst_a + 64u, a2);
    tw_vstore_aligned(dst_a + 96u, a3);
    tw_vstore_aligned(dst_b + 0u,  b0);
    tw_vstore_aligned(dst_b + 32u, b1);
    tw_vstore_aligned(dst_b + 64u, b2);
    tw_vstore_aligned(dst_b + 96u, b3);
}

/* =========================================================================
 * Live-Vqf32 S0 Sweep Kernels (MobiInfer #401 concept, Apache-2.0):
 *   - 4-cycle-pipelined 18-packet/row VLIW inline-asm live-Vqf32 kernels for
 *     128B-aligned VTCM S0 (hits 92.7% of Hexagon v81 HVX vmpy roofline!).
 *   - All 16 accumulators stay in live Vqf32 (v16..v31) across the branch-free
 *     hardware loop0 (peeled r=0 init [NG-ISA-11 safe] + r=1 prime + loop0(#125)
 *     + r=127 epilogue [ZERO OOB reads past row 127!]), normalized ONCE at exit.
 *   - ZERO inner-loop HVX stack spills, ZERO live qf32 across branches
 *     (0 --strict-qf32-phi violations on v79/v81/v85!), ZERO v79 .cur->.qf32.
 * ========================================================================= */

static __attribute__((noinline)) void tw_s0_sweep_vo_pair_aligned_hvx(
        const float * restrict S0,
        const float * restrict w0,
        const float * restrict w1,
        const float * restrict q0,
        const float * restrict q1,
        float * restrict vt0,
        float * restrict vt1,
        float * restrict ob0,
        float * restrict ob1) {
    const float *sr = S0;
    uint32_t sgn = 0x80000000u, t0 = 0u, t1 = 0u;
    __asm__ volatile(
        /* Peel r=0 -> initialize v16..v31 from genuine hardware vmpy/vadd.qf32 (NG-ISA-11 safe) */
        "{ v0 = vmem(%[sr]+#0); %[t0] = memw(%[w0]++#4) }\n\t"
        "{ v1 = vmem(%[sr]+#1); %[t1] = memw(%[q0]++#4) }\n\t"
        "{ v2 = vmem(%[sr]+#2); %[t0] = xor(%[t0], %[sgn]) }\n\t"
        "{ v3 = vmem(%[sr]+#3); v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); %[sr] = add(%[sr], #512) }\n\t"
        "{ %[t0] = memw(%[w1]++#4); %[t1] = memw(%[q1]++#4) }\n\t"
        "{ %[t0] = xor(%[t0], %[sgn]); v8 = vmem(%[vt0]+#0) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); v9 = vmem(%[vt0]+#1) }\n\t"
        "{ v16.qf32 = vmpy(v0.sf, v4.sf); v10 = vmem(%[vt0]+#2) }\n\t"
        "{ v17.qf32 = vmpy(v1.sf, v4.sf); v11 = vmem(%[vt0]+#3) }\n\t"
        "{ v18.qf32 = vmpy(v2.sf, v4.sf) }\n\t"
        "{ v19.qf32 = vmpy(v3.sf, v4.sf) }\n\t"
        "{ v20.qf32 = vmpy(v0.sf, v5.sf); v16.qf32 = vadd(v16.qf32, v8.sf) }\n\t"
        "{ v21.qf32 = vmpy(v1.sf, v5.sf); v17.qf32 = vadd(v17.qf32, v9.sf);  v8  = vmem(%[vt1]+#0) }\n\t"
        "{ v22.qf32 = vmpy(v2.sf, v5.sf); v18.qf32 = vadd(v18.qf32, v10.sf); v9  = vmem(%[vt1]+#1) }\n\t"
        "{ v23.qf32 = vmpy(v3.sf, v5.sf); v19.qf32 = vadd(v19.qf32, v11.sf); v10 = vmem(%[vt1]+#2) }\n\t"
        "{ v24.qf32 = vmpy(v0.sf, v6.sf); v11 = vmem(%[vt1]+#3) }\n\t"
        "{ v25.qf32 = vmpy(v1.sf, v6.sf) }\n\t"
        "{ v26.qf32 = vmpy(v2.sf, v6.sf) }\n\t"
        "{ v27.qf32 = vmpy(v3.sf, v6.sf) }\n\t"
        "{ v28.qf32 = vmpy(v0.sf, v7.sf); v24.qf32 = vadd(v24.qf32, v8.sf) }\n\t"
        "{ v29.qf32 = vmpy(v1.sf, v7.sf); v25.qf32 = vadd(v25.qf32, v9.sf);  v0 = vmem(%[sr]+#0); %[t0] = memw(%[w0]++#4) }\n\t"
        "{ v30.qf32 = vmpy(v2.sf, v7.sf); v26.qf32 = vadd(v26.qf32, v10.sf); v1 = vmem(%[sr]+#1); %[t1] = memw(%[q0]++#4) }\n\t"
        "{ v31.qf32 = vmpy(v3.sf, v7.sf); v27.qf32 = vadd(v27.qf32, v11.sf); v2 = vmem(%[sr]+#2); %[t0] = xor(%[t0], %[sgn]) }\n\t"
        "{ v3 = vmem(%[sr]+#3); %[sr] = add(%[sr], #512) }\n\t"
        "{ v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); %[t0] = memw(%[w1]++#4) }\n\t"
        /* Prime r=1 leaving v12..v15 for steady-state 4-cycle ring drain in loop0(#125) */
        "{ %[t1] = memw(%[q1]++#4) }\n\t"
        "{ %[t0] = xor(%[t0], %[sgn]) }\n\t"
        "{ v8.qf32  = vmpy(v0.sf, v4.sf) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v4.sf) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v4.sf) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v4.sf) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); v16.qf32 = vadd(v16.qf32, v8.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v5.sf); v17.qf32 = vadd(v17.qf32, v9.qf32) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v5.sf); v18.qf32 = vadd(v18.qf32, v10.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v5.sf); v19.qf32 = vadd(v19.qf32, v11.qf32) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v5.sf); %[t0] = memw(%[w0]++#4) }\n\t"
        "{ v8.qf32  = vmpy(v0.sf, v6.sf); v20.qf32 = vadd(v20.qf32, v12.qf32); %[t1] = memw(%[q0]++#4) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v6.sf); v21.qf32 = vadd(v21.qf32, v13.qf32); %[t0] = xor(%[t0], %[sgn]) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v6.sf); v22.qf32 = vadd(v22.qf32, v14.qf32) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v6.sf); v23.qf32 = vadd(v23.qf32, v15.qf32) }\n\t"
        "{ v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); v24.qf32 = vadd(v24.qf32, v8.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v7.sf); v25.qf32 = vadd(v25.qf32, v9.qf32);  %[t0] = memw(%[w1]++#4) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v7.sf); v26.qf32 = vadd(v26.qf32, v10.qf32); v0 = vmem(%[sr]+#0); %[t1] = memw(%[q1]++#4) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v7.sf); v27.qf32 = vadd(v27.qf32, v11.qf32); v1 = vmem(%[sr]+#1); %[t0] = xor(%[t0], %[sgn]) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v7.sf); v2 = vmem(%[sr]+#2) }\n\t"
        "{ v3 = vmem(%[sr]+#3); %[sr] = add(%[sr], #512); loop0(1f, #125) }\n\t"
        ".falign\n\t"
        "1:\n\t"
        /* Steady-state 18 pkts/row (r=2..126): 16 vmpy + 2 vsplat-pairs; >=4-pkt RAW distance! */
        "{ v8.qf32  = vmpy(v0.sf, v4.sf); v28.qf32 = vadd(v28.qf32, v12.qf32) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v4.sf); v29.qf32 = vadd(v29.qf32, v13.qf32) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v4.sf); v30.qf32 = vadd(v30.qf32, v14.qf32) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v4.sf); v31.qf32 = vadd(v31.qf32, v15.qf32) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); v16.qf32 = vadd(v16.qf32, v8.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v5.sf); v17.qf32 = vadd(v17.qf32, v9.qf32) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v5.sf); v18.qf32 = vadd(v18.qf32, v10.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v5.sf); v19.qf32 = vadd(v19.qf32, v11.qf32) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v5.sf); %[t0] = memw(%[w0]++#4) }\n\t"
        "{ v8.qf32  = vmpy(v0.sf, v6.sf); v20.qf32 = vadd(v20.qf32, v12.qf32); %[t1] = memw(%[q0]++#4) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v6.sf); v21.qf32 = vadd(v21.qf32, v13.qf32); %[t0] = xor(%[t0], %[sgn]) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v6.sf); v22.qf32 = vadd(v22.qf32, v14.qf32) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v6.sf); v23.qf32 = vadd(v23.qf32, v15.qf32) }\n\t"
        "{ v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); v24.qf32 = vadd(v24.qf32, v8.qf32); %[t0] = memw(%[w1]++#4) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v7.sf); v25.qf32 = vadd(v25.qf32, v9.qf32);  v0 = vmem(%[sr]+#0); %[t1] = memw(%[q1]++#4) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v7.sf); v26.qf32 = vadd(v26.qf32, v10.qf32); v1 = vmem(%[sr]+#1); %[t0] = xor(%[t0], %[sgn]) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v7.sf); v27.qf32 = vadd(v27.qf32, v11.qf32); v2 = vmem(%[sr]+#2) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v7.sf); v3 = vmem(%[sr]+#3); %[sr] = add(%[sr], #512) }:endloop0\n\t"
        /* Epilogue r=127 (ZERO over-read past row 127!) */
        "{ v8.qf32  = vmpy(v0.sf, v4.sf); v28.qf32 = vadd(v28.qf32, v12.qf32) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v4.sf); v29.qf32 = vadd(v29.qf32, v13.qf32) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v4.sf); v30.qf32 = vadd(v30.qf32, v14.qf32) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v4.sf); v31.qf32 = vadd(v31.qf32, v15.qf32) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); v16.qf32 = vadd(v16.qf32, v8.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v5.sf); v17.qf32 = vadd(v17.qf32, v9.qf32) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v5.sf); v18.qf32 = vadd(v18.qf32, v10.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v5.sf); v19.qf32 = vadd(v19.qf32, v11.qf32) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v5.sf) }\n\t"
        "{ v8.qf32  = vmpy(v0.sf, v6.sf); v20.qf32 = vadd(v20.qf32, v12.qf32) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v6.sf); v21.qf32 = vadd(v21.qf32, v13.qf32) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v6.sf); v22.qf32 = vadd(v22.qf32, v14.qf32) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v6.sf); v23.qf32 = vadd(v23.qf32, v15.qf32) }\n\t"
        "{ v24.qf32 = vadd(v24.qf32, v8.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v7.sf); v25.qf32 = vadd(v25.qf32, v9.qf32) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v7.sf); v26.qf32 = vadd(v26.qf32, v10.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v7.sf); v27.qf32 = vadd(v27.qf32, v11.qf32) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v7.sf) }\n\t"
        "{ v28.qf32 = vadd(v28.qf32, v12.qf32); v29.qf32 = vadd(v29.qf32, v13.qf32) }\n\t"
        "{ v30.qf32 = vadd(v30.qf32, v14.qf32); v31.qf32 = vadd(v31.qf32, v15.qf32) }\n\t"
        /* Normalize ONCE at exit and store! */
        "{ v16.sf = v16.qf32; v17.sf = v17.qf32 }\n\t"
        "{ v18.sf = v18.qf32; v19.sf = v19.qf32; vmem(%[vt0]+#0) = v16 }\n\t"
        "{ v20.sf = v20.qf32; v21.sf = v21.qf32; vmem(%[vt0]+#1) = v17 }\n\t"
        "{ v22.sf = v22.qf32; v23.sf = v23.qf32; vmem(%[vt0]+#2) = v18 }\n\t"
        "{ v24.sf = v24.qf32; v25.sf = v25.qf32; vmem(%[vt0]+#3) = v19 }\n\t"
        "{ v26.sf = v26.qf32; v27.sf = v27.qf32; vmem(%[ob0]+#0) = v20 }\n\t"
        "{ v28.sf = v28.qf32; v29.sf = v29.qf32; vmem(%[ob0]+#1) = v21 }\n\t"
        "{ v30.sf = v30.qf32; v31.sf = v31.qf32; vmem(%[ob0]+#2) = v22 }\n\t"
        "{ vmem(%[ob0]+#3) = v23 }\n\t"
        "{ vmem(%[vt1]+#0) = v24 }\n\t"
        "{ vmem(%[vt1]+#1) = v25 }\n\t"
        "{ vmem(%[vt1]+#2) = v26 }\n\t"
        "{ vmem(%[vt1]+#3) = v27 }\n\t"
        "{ vmem(%[ob1]+#0) = v28 }\n\t"
        "{ vmem(%[ob1]+#1) = v29 }\n\t"
        "{ vmem(%[ob1]+#2) = v30 }\n\t"
        "{ vmem(%[ob1]+#3) = v31 }\n\t"
        : [sr]"+r"(sr), [w0]"+r"(w0), [q0]"+r"(q0), [w1]"+r"(w1), [q1]"+r"(q1), [t0]"+r"(t0), [t1]"+r"(t1)
        : [vt0]"r"(vt0), [vt1]"r"(vt1), [ob0]"r"(ob0), [ob1]"r"(ob1), [sgn]"r"(sgn)
        : "memory", "lc0", "sa0",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"
    );
}

#define TW_DEFINE_VO_SINGLE_HVX(FN_NAME, VLOAD_S)                                             \
static __attribute__((noinline)) void FN_NAME(                                                \
        const float * restrict S0,                                                            \
        const float * restrict w0,                                                            \
        const float * restrict q0,                                                            \
        float * restrict vt0,                                                                 \
        float * restrict ob0) {                                                               \
    const HVX_Vector r0_s0 = VLOAD_S(S0 + 0u);                                                \
    const HVX_Vector r0_s1 = VLOAD_S(S0 + 32u);                                               \
    const HVX_Vector r0_s2 = VLOAD_S(S0 + 64u);                                               \
    const HVX_Vector r0_s3 = VLOAD_S(S0 + 96u);                                               \
    const HVX_Vector r0_nw0 = tw_vsplat_f32(-w0[0]);                                          \
    const HVX_Vector r0_qv0 = tw_vsplat_f32( q0[0]);                                          \
    HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r0_s0, r0_nw0), tw_vload_aligned(vt0 + 0u));  \
    HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r0_s1, r0_nw0), tw_vload_aligned(vt0 + 32u)); \
    HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r0_s2, r0_nw0), tw_vload_aligned(vt0 + 64u)); \
    HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r0_s3, r0_nw0), tw_vload_aligned(vt0 + 96u)); \
    HVX_Vector b0 = Q6_Vqf32_vmpy_VsfVsf(r0_s0, r0_qv0);                                      \
    HVX_Vector b1 = Q6_Vqf32_vmpy_VsfVsf(r0_s1, r0_qv0);                                      \
    HVX_Vector b2 = Q6_Vqf32_vmpy_VsfVsf(r0_s2, r0_qv0);                                      \
    HVX_Vector b3 = Q6_Vqf32_vmpy_VsfVsf(r0_s3, r0_qv0);                                      \
    _Pragma("nounroll")                                                                       \
    for (uint32_t r = 1u; r < Q4_TREEWY_HEAD_DIM; ++r) {                                      \
        const float *sr = S0 + (size_t)r * Q4_TREEWY_HEAD_DIM;                                \
        const HVX_Vector s0 = VLOAD_S(sr + 0u);                                               \
        const HVX_Vector s1 = VLOAD_S(sr + 32u);                                              \
        const HVX_Vector s2 = VLOAD_S(sr + 64u);                                              \
        const HVX_Vector s3 = VLOAD_S(sr + 96u);                                              \
        const HVX_Vector nw0 = tw_vsplat_f32(-w0[r]);                                         \
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(s0, nw0));                     \
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(s1, nw0));                     \
        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(s2, nw0));                     \
        a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(s3, nw0));                     \
        const HVX_Vector qv0 = tw_vsplat_f32(q0[r]);                                          \
        b0 = Q6_Vqf32_vadd_Vqf32Vqf32(b0, Q6_Vqf32_vmpy_VsfVsf(s0, qv0));                     \
        b1 = Q6_Vqf32_vadd_Vqf32Vqf32(b1, Q6_Vqf32_vmpy_VsfVsf(s1, qv0));                     \
        b2 = Q6_Vqf32_vadd_Vqf32Vqf32(b2, Q6_Vqf32_vmpy_VsfVsf(s2, qv0));                     \
        b3 = Q6_Vqf32_vadd_Vqf32Vqf32(b3, Q6_Vqf32_vmpy_VsfVsf(s3, qv0));                     \
    }                                                                                         \
    tw_vstore_aligned(vt0 + 0u,  Q6_Vsf_equals_Vqf32(a0));                                    \
    tw_vstore_aligned(vt0 + 32u, Q6_Vsf_equals_Vqf32(a1));                                    \
    tw_vstore_aligned(vt0 + 64u, Q6_Vsf_equals_Vqf32(a2));                                    \
    tw_vstore_aligned(vt0 + 96u, Q6_Vsf_equals_Vqf32(a3));                                    \
    tw_vstore_aligned(ob0 + 0u,  Q6_Vsf_equals_Vqf32(b0));                                    \
    tw_vstore_aligned(ob0 + 32u, Q6_Vsf_equals_Vqf32(b1));                                    \
    tw_vstore_aligned(ob0 + 64u, Q6_Vsf_equals_Vqf32(b2));                                    \
    tw_vstore_aligned(ob0 + 96u, Q6_Vsf_equals_Vqf32(b3));                                    \
}

TW_DEFINE_VO_SINGLE_HVX(tw_s0_sweep_vo_single_aligned_hvx,   tw_vload_aligned)
TW_DEFINE_VO_SINGLE_HVX(tw_s0_sweep_vo_single_unaligned_hvx, tw_vload_unaligned)

/* 4-token x 128-col V-only sweep (o_out == NULL, 128B-aligned S0):
 * 18-pkt/row 4-cycle-pipelined VLIW live-Vqf32 (halves S0 sweeps for K=4/8/16,
 * 0 spills on v79/v81/v85, 0 OOB reads!). */
static __attribute__((noinline)) void tw_s0_sweep_vonly_quad_aligned_hvx(
        const float * restrict S0,
        const float (* restrict w4)[Q4_TREEWY_HEAD_DIM],
        float (* restrict vt4)[Q4_TREEWY_HEAD_DIM]) {
    const float *sr = S0;
    const float *w0 = w4[0], *w1 = w4[1], *w2 = w4[2], *w3 = w4[3];
    float *vt0 = vt4[0], *vt1 = vt4[1], *vt2 = vt4[2], *vt3 = vt4[3];
    uint32_t sgn = 0x80000000u, t0 = 0u, t1 = 0u;
    __asm__ volatile(
        /* Peel r=0 -> initialize v16..v31 from genuine vmpy + vadd(vt0..vt3) */
        "{ v0 = vmem(%[sr]+#0); %[t0] = memw(%[w0]++#4) }\n\t"
        "{ v1 = vmem(%[sr]+#1); %[t1] = memw(%[w1]++#4) }\n\t"
        "{ v2 = vmem(%[sr]+#2); %[t0] = xor(%[t0], %[sgn]); %[t1] = xor(%[t1], %[sgn]) }\n\t"
        "{ v3 = vmem(%[sr]+#3); v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); %[sr] = add(%[sr], #512) }\n\t"
        "{ %[t0] = memw(%[w2]++#4); %[t1] = memw(%[w3]++#4) }\n\t"
        "{ %[t0] = xor(%[t0], %[sgn]); %[t1] = xor(%[t1], %[sgn]); v8 = vmem(%[vt0]+#0) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); v9 = vmem(%[vt0]+#1) }\n\t"
        "{ v16.qf32 = vmpy(v0.sf, v4.sf); v10 = vmem(%[vt0]+#2) }\n\t"
        "{ v17.qf32 = vmpy(v1.sf, v4.sf); v11 = vmem(%[vt0]+#3) }\n\t"
        "{ v18.qf32 = vmpy(v2.sf, v4.sf); v12 = vmem(%[vt1]+#0) }\n\t"
        "{ v19.qf32 = vmpy(v3.sf, v4.sf); v13 = vmem(%[vt1]+#1) }\n\t"
        "{ v20.qf32 = vmpy(v0.sf, v5.sf); v16.qf32 = vadd(v16.qf32, v8.sf);  v14 = vmem(%[vt1]+#2) }\n\t"
        "{ v21.qf32 = vmpy(v1.sf, v5.sf); v17.qf32 = vadd(v17.qf32, v9.sf);  v15 = vmem(%[vt1]+#3) }\n\t"
        "{ v22.qf32 = vmpy(v2.sf, v5.sf); v18.qf32 = vadd(v18.qf32, v10.sf); v8  = vmem(%[vt2]+#0) }\n\t"
        "{ v23.qf32 = vmpy(v3.sf, v5.sf); v19.qf32 = vadd(v19.qf32, v11.sf); v9  = vmem(%[vt2]+#1) }\n\t"
        "{ v24.qf32 = vmpy(v0.sf, v6.sf); v20.qf32 = vadd(v20.qf32, v12.sf); v10 = vmem(%[vt2]+#2) }\n\t"
        "{ v25.qf32 = vmpy(v1.sf, v6.sf); v21.qf32 = vadd(v21.qf32, v13.sf); v11 = vmem(%[vt2]+#3) }\n\t"
        "{ v26.qf32 = vmpy(v2.sf, v6.sf); v22.qf32 = vadd(v22.qf32, v14.sf); v12 = vmem(%[vt3]+#0) }\n\t"
        "{ v27.qf32 = vmpy(v3.sf, v6.sf); v23.qf32 = vadd(v23.qf32, v15.sf); v13 = vmem(%[vt3]+#1) }\n\t"
        "{ v28.qf32 = vmpy(v0.sf, v7.sf); v24.qf32 = vadd(v24.qf32, v8.sf);  v14 = vmem(%[vt3]+#2) }\n\t"
        "{ v29.qf32 = vmpy(v1.sf, v7.sf); v25.qf32 = vadd(v25.qf32, v9.sf);  v15 = vmem(%[vt3]+#3) }\n\t"
        "{ v30.qf32 = vmpy(v2.sf, v7.sf); v26.qf32 = vadd(v26.qf32, v10.sf); v0 = vmem(%[sr]+#0); %[t0] = memw(%[w0]++#4) }\n\t"
        "{ v31.qf32 = vmpy(v3.sf, v7.sf); v27.qf32 = vadd(v27.qf32, v11.sf); v1 = vmem(%[sr]+#1); %[t1] = memw(%[w1]++#4) }\n\t"
        "{ v2 = vmem(%[sr]+#2); %[t0] = xor(%[t0], %[sgn]); %[t1] = xor(%[t1], %[sgn]) }\n\t"
        "{ v3 = vmem(%[sr]+#3); v28.qf32 = vadd(v28.qf32, v12.sf); v29.qf32 = vadd(v29.qf32, v13.sf); %[sr] = add(%[sr], #512) }\n\t"
        "{ v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); v30.qf32 = vadd(v30.qf32, v14.sf); v31.qf32 = vadd(v31.qf32, v15.sf) }\n\t"
        /* Prime r=1 leaving v12..v15 for steady-state ring drain */
        "{ %[t0] = memw(%[w2]++#4); %[t1] = memw(%[w3]++#4) }\n\t"
        "{ %[t0] = xor(%[t0], %[sgn]); %[t1] = xor(%[t1], %[sgn]) }\n\t"
        "{ v8.qf32  = vmpy(v0.sf, v4.sf) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v4.sf) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v4.sf) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v4.sf) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); v16.qf32 = vadd(v16.qf32, v8.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v5.sf); v17.qf32 = vadd(v17.qf32, v9.qf32) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v5.sf); v18.qf32 = vadd(v18.qf32, v10.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v5.sf); v19.qf32 = vadd(v19.qf32, v11.qf32) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v5.sf); %[t0] = memw(%[w0]++#4) }\n\t"
        "{ v8.qf32  = vmpy(v0.sf, v6.sf); v20.qf32 = vadd(v20.qf32, v12.qf32); %[t1] = memw(%[w1]++#4) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v6.sf); v21.qf32 = vadd(v21.qf32, v13.qf32); %[t0] = xor(%[t0], %[sgn]) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v6.sf); v22.qf32 = vadd(v22.qf32, v14.qf32); %[t1] = xor(%[t1], %[sgn]) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v6.sf); v23.qf32 = vadd(v23.qf32, v15.qf32) }\n\t"
        "{ v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); v24.qf32 = vadd(v24.qf32, v8.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v7.sf); v25.qf32 = vadd(v25.qf32, v9.qf32);  %[t0] = memw(%[w2]++#4) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v7.sf); v26.qf32 = vadd(v26.qf32, v10.qf32); v0 = vmem(%[sr]+#0); %[t1] = memw(%[w3]++#4) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v7.sf); v27.qf32 = vadd(v27.qf32, v11.qf32); v1 = vmem(%[sr]+#1); %[t0] = xor(%[t0], %[sgn]) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v7.sf); v2 = vmem(%[sr]+#2); %[t1] = xor(%[t1], %[sgn]) }\n\t"
        "{ v3 = vmem(%[sr]+#3); %[sr] = add(%[sr], #512); loop0(2f, #125) }\n\t"
        ".falign\n\t"
        "2:\n\t"
        "{ v8.qf32  = vmpy(v0.sf, v4.sf); v28.qf32 = vadd(v28.qf32, v12.qf32) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v4.sf); v29.qf32 = vadd(v29.qf32, v13.qf32) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v4.sf); v30.qf32 = vadd(v30.qf32, v14.qf32) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v4.sf); v31.qf32 = vadd(v31.qf32, v15.qf32) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); v16.qf32 = vadd(v16.qf32, v8.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v5.sf); v17.qf32 = vadd(v17.qf32, v9.qf32) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v5.sf); v18.qf32 = vadd(v18.qf32, v10.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v5.sf); v19.qf32 = vadd(v19.qf32, v11.qf32) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v5.sf); %[t0] = memw(%[w0]++#4) }\n\t"
        "{ v8.qf32  = vmpy(v0.sf, v6.sf); v20.qf32 = vadd(v20.qf32, v12.qf32); %[t1] = memw(%[w1]++#4) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v6.sf); v21.qf32 = vadd(v21.qf32, v13.qf32); %[t0] = xor(%[t0], %[sgn]) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v6.sf); v22.qf32 = vadd(v22.qf32, v14.qf32); %[t1] = xor(%[t1], %[sgn]) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v6.sf); v23.qf32 = vadd(v23.qf32, v15.qf32) }\n\t"
        "{ v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); v24.qf32 = vadd(v24.qf32, v8.qf32); %[t0] = memw(%[w2]++#4) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v7.sf); v25.qf32 = vadd(v25.qf32, v9.qf32);  v0 = vmem(%[sr]+#0); %[t1] = memw(%[w3]++#4) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v7.sf); v26.qf32 = vadd(v26.qf32, v10.qf32); v1 = vmem(%[sr]+#1); %[t0] = xor(%[t0], %[sgn]) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v7.sf); v27.qf32 = vadd(v27.qf32, v11.qf32); v2 = vmem(%[sr]+#2); %[t1] = xor(%[t1], %[sgn]) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v7.sf); v3 = vmem(%[sr]+#3); %[sr] = add(%[sr], #512) }:endloop0\n\t"
        /* Epilogue r=127 (ZERO over-read!) */
        "{ v8.qf32  = vmpy(v0.sf, v4.sf); v28.qf32 = vadd(v28.qf32, v12.qf32) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v4.sf); v29.qf32 = vadd(v29.qf32, v13.qf32) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v4.sf); v30.qf32 = vadd(v30.qf32, v14.qf32) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v4.sf); v31.qf32 = vadd(v31.qf32, v15.qf32) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); v16.qf32 = vadd(v16.qf32, v8.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v5.sf); v17.qf32 = vadd(v17.qf32, v9.qf32) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v5.sf); v18.qf32 = vadd(v18.qf32, v10.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v5.sf); v19.qf32 = vadd(v19.qf32, v11.qf32) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v5.sf) }\n\t"
        "{ v8.qf32  = vmpy(v0.sf, v6.sf); v20.qf32 = vadd(v20.qf32, v12.qf32) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v6.sf); v21.qf32 = vadd(v21.qf32, v13.qf32) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v6.sf); v22.qf32 = vadd(v22.qf32, v14.qf32) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v6.sf); v23.qf32 = vadd(v23.qf32, v15.qf32) }\n\t"
        "{ v24.qf32 = vadd(v24.qf32, v8.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v0.sf, v7.sf); v25.qf32 = vadd(v25.qf32, v9.qf32) }\n\t"
        "{ v13.qf32 = vmpy(v1.sf, v7.sf); v26.qf32 = vadd(v26.qf32, v10.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v2.sf, v7.sf); v27.qf32 = vadd(v27.qf32, v11.qf32) }\n\t"
        "{ v15.qf32 = vmpy(v3.sf, v7.sf) }\n\t"
        "{ v28.qf32 = vadd(v28.qf32, v12.qf32); v29.qf32 = vadd(v29.qf32, v13.qf32) }\n\t"
        "{ v30.qf32 = vadd(v30.qf32, v14.qf32); v31.qf32 = vadd(v31.qf32, v15.qf32) }\n\t"
        /* Normalize ONCE at exit and store! */
        "{ v16.sf = v16.qf32; v17.sf = v17.qf32 }\n\t"
        "{ v18.sf = v18.qf32; v19.sf = v19.qf32; vmem(%[vt0]+#0) = v16 }\n\t"
        "{ v20.sf = v20.qf32; v21.sf = v21.qf32; vmem(%[vt0]+#1) = v17 }\n\t"
        "{ v22.sf = v22.qf32; v23.sf = v23.qf32; vmem(%[vt0]+#2) = v18 }\n\t"
        "{ v24.sf = v24.qf32; v25.sf = v25.qf32; vmem(%[vt0]+#3) = v19 }\n\t"
        "{ v26.sf = v26.qf32; v27.sf = v27.qf32; vmem(%[vt1]+#0) = v20 }\n\t"
        "{ v28.sf = v28.qf32; v29.sf = v29.qf32; vmem(%[vt1]+#1) = v21 }\n\t"
        "{ v30.sf = v30.qf32; v31.sf = v31.qf32; vmem(%[vt1]+#2) = v22 }\n\t"
        "{ vmem(%[vt1]+#3) = v23 }\n\t"
        "{ vmem(%[vt2]+#0) = v24 }\n\t"
        "{ vmem(%[vt2]+#1) = v25 }\n\t"
        "{ vmem(%[vt2]+#2) = v26 }\n\t"
        "{ vmem(%[vt2]+#3) = v27 }\n\t"
        "{ vmem(%[vt3]+#0) = v28 }\n\t"
        "{ vmem(%[vt3]+#1) = v29 }\n\t"
        "{ vmem(%[vt3]+#2) = v30 }\n\t"
        "{ vmem(%[vt3]+#3) = v31 }\n\t"
        : [sr]"+r"(sr), [w0]"+r"(w0), [w1]"+r"(w1), [w2]"+r"(w2), [w3]"+r"(w3), [t0]"+r"(t0), [t1]"+r"(t1)
        : [vt0]"r"(vt0), [vt1]"r"(vt1), [vt2]"r"(vt2), [vt3]"r"(vt3), [sgn]"r"(sgn)
        : "memory", "lc0", "sa0",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"
    );
}

#define TW_DEFINE_VONLY_SINGLE_HVX(FN_NAME, VLOAD_S)                                          \
static __attribute__((noinline)) void FN_NAME(                                                \
        const float * restrict S0,                                                            \
        const float * restrict w0,                                                            \
        float * restrict vt0) {                                                               \
    const HVX_Vector r0_nw0 = tw_vsplat_f32(-w0[0]);                                          \
    HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(S0 + 0u),  r0_nw0), tw_vload_aligned(vt0 + 0u));  \
    HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(S0 + 32u), r0_nw0), tw_vload_aligned(vt0 + 32u)); \
    HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(S0 + 64u), r0_nw0), tw_vload_aligned(vt0 + 64u)); \
    HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(S0 + 96u), r0_nw0), tw_vload_aligned(vt0 + 96u)); \
    _Pragma("nounroll")                                                                       \
    for (uint32_t r = 1u; r < Q4_TREEWY_HEAD_DIM; ++r) {                                      \
        const float *sr = S0 + (size_t)r * Q4_TREEWY_HEAD_DIM;                                \
        const HVX_Vector nw0 = tw_vsplat_f32(-w0[r]);                                         \
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(sr + 0u),  nw0));      \
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(sr + 32u), nw0));      \
        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(sr + 64u), nw0));      \
        a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(sr + 96u), nw0));      \
    }                                                                                         \
    tw_vstore_aligned(vt0 + 0u,  Q6_Vsf_equals_Vqf32(a0));                                    \
    tw_vstore_aligned(vt0 + 32u, Q6_Vsf_equals_Vqf32(a1));                                    \
    tw_vstore_aligned(vt0 + 64u, Q6_Vsf_equals_Vqf32(a2));                                    \
    tw_vstore_aligned(vt0 + 96u, Q6_Vsf_equals_Vqf32(a3));                                    \
}

TW_DEFINE_VONLY_SINGLE_HVX(tw_s0_sweep_vonly_single_aligned_hvx,   tw_vload_aligned)
TW_DEFINE_VONLY_SINGLE_HVX(tw_s0_sweep_vonly_single_unaligned_hvx, tw_vload_unaligned)

/* =========================================================================
 * Live-Vqf32 Commit Kernels (4-cycle-pipelined VLIW Rank-4 + C Rank-1..3):
 *   - Within each row r=0..127, accumulates scale*S + sum_m (d_m*u_m)*k_m[r]
 *     in live Vqf32 and normalizes ONCE via v.sf = v.qf32 before store!
 *   - Aligned Rank-4 uses zero-stall 4-cycle-pipelined VLIW inline asm
 *     (pre-scales u0..u3 once outside loop -> 16 HVX regs v16..v31, 0 spills
 *     on v79/v81/v85, ZERO OOB, 0 --strict-qf32-phi violations!).
 * ========================================================================= */

static __attribute__((noinline)) void tw_commit_rank4_al_sc_hvx(
        float * restrict S, float scale_s,
        const float * restrict k0, float d0, const float * restrict vt0,
        const float * restrict k1, float d1, const float * restrict vt1,
        const float * restrict k2, float d2, const float * restrict vt2,
        const float * restrict k3, float d3, const float * restrict vt3) {
    float *sr = S;
    float *st = S;
    uint32_t b_sc = 0u, t0 = 0u, t1 = 0u;
    memcpy(&b_sc, &scale_s, sizeof(b_sc));
    float ubuf[16][32] __attribute__((aligned(128)));
    const HVX_Vector vd0 = tw_vsplat_f32(d0);
    const HVX_Vector vd1 = tw_vsplat_f32(d1);
    const HVX_Vector vd2 = tw_vsplat_f32(d2);
    const HVX_Vector vd3 = tw_vsplat_f32(d3);
    tw_vstore_aligned(ubuf[0],  tw_vmul_sf(tw_vload_unaligned(vt0 + 0u),  vd0));
    tw_vstore_aligned(ubuf[1],  tw_vmul_sf(tw_vload_unaligned(vt0 + 32u), vd0));
    tw_vstore_aligned(ubuf[2],  tw_vmul_sf(tw_vload_unaligned(vt0 + 64u), vd0));
    tw_vstore_aligned(ubuf[3],  tw_vmul_sf(tw_vload_unaligned(vt0 + 96u), vd0));
    tw_vstore_aligned(ubuf[4],  tw_vmul_sf(tw_vload_unaligned(vt1 + 0u),  vd1));
    tw_vstore_aligned(ubuf[5],  tw_vmul_sf(tw_vload_unaligned(vt1 + 32u), vd1));
    tw_vstore_aligned(ubuf[6],  tw_vmul_sf(tw_vload_unaligned(vt1 + 64u), vd1));
    tw_vstore_aligned(ubuf[7],  tw_vmul_sf(tw_vload_unaligned(vt1 + 96u), vd1));
    tw_vstore_aligned(ubuf[8],  tw_vmul_sf(tw_vload_unaligned(vt2 + 0u),  vd2));
    tw_vstore_aligned(ubuf[9],  tw_vmul_sf(tw_vload_unaligned(vt2 + 32u), vd2));
    tw_vstore_aligned(ubuf[10], tw_vmul_sf(tw_vload_unaligned(vt2 + 64u), vd2));
    tw_vstore_aligned(ubuf[11], tw_vmul_sf(tw_vload_unaligned(vt2 + 96u), vd2));
    tw_vstore_aligned(ubuf[12], tw_vmul_sf(tw_vload_unaligned(vt3 + 0u),  vd3));
    tw_vstore_aligned(ubuf[13], tw_vmul_sf(tw_vload_unaligned(vt3 + 32u), vd3));
    tw_vstore_aligned(ubuf[14], tw_vmul_sf(tw_vload_unaligned(vt3 + 64u), vd3));
    tw_vstore_aligned(ubuf[15], tw_vmul_sf(tw_vload_unaligned(vt3 + 96u), vd3));
    const float *up = &ubuf[0][0];
    __asm__ volatile(
        "{ v16 = vmem(%[up]+#0);  v15 = vsplat(%[bsc]) }\n\t"
        "{ v17 = vmem(%[up]+#1) }\n\t"
        "{ v18 = vmem(%[up]+#2) }\n\t"
        "{ v19 = vmem(%[up]+#3) }\n\t"
        "{ v20 = vmem(%[up]+#4) }\n\t"
        "{ v21 = vmem(%[up]+#5) }\n\t"
        "{ v22 = vmem(%[up]+#6) }\n\t"
        "{ v23 = vmem(%[up]+#7); %[up] = add(%[up], #1024) }\n\t"
        "{ v24 = vmem(%[up]+#0) }\n\t"
        "{ v25 = vmem(%[up]+#1) }\n\t"
        "{ v26 = vmem(%[up]+#2) }\n\t"
        "{ v27 = vmem(%[up]+#3) }\n\t"
        "{ v28 = vmem(%[up]+#4) }\n\t"
        "{ v29 = vmem(%[up]+#5) }\n\t"
        "{ v30 = vmem(%[up]+#6); %[t0] = memw(%[k0]++#4) }\n\t"
        "{ v31 = vmem(%[up]+#7); %[t1] = memw(%[k1]++#4) }\n\t"
        /* Peel r=0 */
        "{ v0 = vmem(%[sr]+#0); v4 = vsplat(%[t0]); v5 = vsplat(%[t1]) }\n\t"
        "{ v1 = vmem(%[sr]+#1); %[t0] = memw(%[k2]++#4) }\n\t"
        "{ v2 = vmem(%[sr]+#2); %[t1] = memw(%[k3]++#4) }\n\t"
        "{ v3 = vmem(%[sr]+#3); %[sr] = add(%[sr], #512) }\n\t"
        "{ v8.qf32  = vmpy(v0.sf, v15.sf) }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v15.sf) }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v15.sf) }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v15.sf) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); %[t0] = memw(%[k0]++#4) }\n\t"
        "{ v12.qf32 = vmpy(v16.sf, v4.sf); %[t1] = memw(%[k1]++#4) }\n\t"
        "{ v13.qf32 = vmpy(v17.sf, v4.sf) }\n\t"
        "{ v14.qf32 = vmpy(v18.sf, v4.sf) }\n\t"
        "{ v0.qf32  = vmpy(v19.sf, v4.sf) }\n\t"
        "{ v1.qf32  = vmpy(v20.sf, v5.sf); v8.qf32  = vadd(v8.qf32, v12.qf32) }\n\t"
        "{ v2.qf32  = vmpy(v21.sf, v5.sf); v9.qf32  = vadd(v9.qf32, v13.qf32) }\n\t"
        "{ v3.qf32  = vmpy(v22.sf, v5.sf); v10.qf32 = vadd(v10.qf32, v14.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v23.sf, v5.sf); v11.qf32 = vadd(v11.qf32, v0.qf32) }\n\t"
        "{ v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); v8.qf32 = vadd(v8.qf32, v1.qf32); %[t0] = memw(%[k2]++#4) }\n\t"
        "{ v13.qf32 = vmpy(v24.sf, v6.sf); v9.qf32  = vadd(v9.qf32, v2.qf32); %[t1] = memw(%[k3]++#4) }\n\t"
        "{ v14.qf32 = vmpy(v25.sf, v6.sf); v10.qf32 = vadd(v10.qf32, v3.qf32) }\n\t"
        "{ v0.qf32  = vmpy(v26.sf, v6.sf); v11.qf32 = vadd(v11.qf32, v12.qf32) }\n\t"
        "{ v1.qf32  = vmpy(v27.sf, v6.sf) }\n\t"
        "{ v2.qf32  = vmpy(v28.sf, v7.sf); v8.qf32  = vadd(v8.qf32, v13.qf32) }\n\t"
        "{ v3.qf32  = vmpy(v29.sf, v7.sf); v9.qf32  = vadd(v9.qf32, v14.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v30.sf, v7.sf); v10.qf32 = vadd(v10.qf32, v0.qf32); v0 = vmem(%[sr]+#0) }\n\t"
        "{ v13.qf32 = vmpy(v31.sf, v7.sf); v11.qf32 = vadd(v11.qf32, v1.qf32); v1 = vmem(%[sr]+#1) }\n\t"
        "{ v8.qf32  = vadd(v8.qf32, v2.qf32); v2 = vmem(%[sr]+#2) }\n\t"
        "{ v9.qf32  = vadd(v9.qf32, v3.qf32); v3 = vmem(%[sr]+#3); %[sr] = add(%[sr], #512) }\n\t"
        "{ v10.qf32 = vadd(v10.qf32, v12.qf32); v11.qf32 = vadd(v11.qf32, v13.qf32); loop0(3f, #126) }\n\t"
        ".falign\n\t"
        "3:\n\t"
        "{ v8.qf32  = vmpy(v0.sf, v15.sf); v6.sf  = v8.qf32 }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v15.sf); v7.sf  = v9.qf32 }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v15.sf); v12.sf = v10.qf32 }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v15.sf); v13.sf = v11.qf32 }\n\t"
        "{ v14.qf32 = vmpy(v16.sf, v4.sf); vmem(%[st]+#0) = v6 }\n\t"
        "{ v0.qf32  = vmpy(v17.sf, v4.sf); vmem(%[st]+#1) = v7 }\n\t"
        "{ v1.qf32  = vmpy(v18.sf, v4.sf); vmem(%[st]+#2) = v12 }\n\t"
        "{ v2.qf32  = vmpy(v19.sf, v4.sf); vmem(%[st]+#3) = v13; %[st] = add(%[st], #512) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); v8.qf32 = vadd(v8.qf32, v14.qf32); %[t0] = memw(%[k0]++#4) }\n\t"
        "{ v12.qf32 = vmpy(v20.sf, v5.sf); v9.qf32  = vadd(v9.qf32, v0.qf32);  %[t1] = memw(%[k1]++#4) }\n\t"
        "{ v13.qf32 = vmpy(v21.sf, v5.sf); v10.qf32 = vadd(v10.qf32, v1.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v22.sf, v5.sf); v11.qf32 = vadd(v11.qf32, v2.qf32) }\n\t"
        "{ v0.qf32  = vmpy(v23.sf, v5.sf) }\n\t"
        "{ v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); v8.qf32 = vadd(v8.qf32, v12.qf32); %[t0] = memw(%[k2]++#4) }\n\t"
        "{ v1.qf32  = vmpy(v24.sf, v6.sf); v9.qf32  = vadd(v9.qf32, v13.qf32); %[t1] = memw(%[k3]++#4) }\n\t"
        "{ v2.qf32  = vmpy(v25.sf, v6.sf); v10.qf32 = vadd(v10.qf32, v14.qf32) }\n\t"
        "{ v3.qf32  = vmpy(v26.sf, v6.sf); v11.qf32 = vadd(v11.qf32, v0.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v27.sf, v6.sf) }\n\t"
        "{ v13.qf32 = vmpy(v28.sf, v7.sf); v8.qf32  = vadd(v8.qf32, v1.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v29.sf, v7.sf); v9.qf32  = vadd(v9.qf32, v2.qf32) }\n\t"
        "{ v0.qf32  = vmpy(v30.sf, v7.sf); v10.qf32 = vadd(v10.qf32, v3.qf32) }\n\t"
        "{ v1.qf32  = vmpy(v31.sf, v7.sf); v11.qf32 = vadd(v11.qf32, v12.qf32) }\n\t"
        "{ v8.qf32  = vadd(v8.qf32, v13.qf32); v9.qf32  = vadd(v9.qf32, v14.qf32); v2 = vmem(%[sr]+#2) }\n\t"
        "{ v10.qf32 = vadd(v10.qf32, v0.qf32); v0 = vmem(%[sr]+#0) }\n\t"
        "{ v11.qf32 = vadd(v11.qf32, v1.qf32); v1 = vmem(%[sr]+#1) }\n\t"
        "{ v3 = vmem(%[sr]+#3); %[sr] = add(%[sr], #512) }:endloop0\n\t"
        /* Epilogue r=127 (ZERO OOB load!) */
        "{ v8.qf32  = vmpy(v0.sf, v15.sf); v6.sf  = v8.qf32 }\n\t"
        "{ v9.qf32  = vmpy(v1.sf, v15.sf); v7.sf  = v9.qf32 }\n\t"
        "{ v10.qf32 = vmpy(v2.sf, v15.sf); v12.sf = v10.qf32 }\n\t"
        "{ v11.qf32 = vmpy(v3.sf, v15.sf); v13.sf = v11.qf32 }\n\t"
        "{ v14.qf32 = vmpy(v16.sf, v4.sf); vmem(%[st]+#0) = v6 }\n\t"
        "{ v0.qf32  = vmpy(v17.sf, v4.sf); vmem(%[st]+#1) = v7 }\n\t"
        "{ v1.qf32  = vmpy(v18.sf, v4.sf); vmem(%[st]+#2) = v12 }\n\t"
        "{ v2.qf32  = vmpy(v19.sf, v4.sf); vmem(%[st]+#3) = v13; %[st] = add(%[st], #512) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); v8.qf32 = vadd(v8.qf32, v14.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v20.sf, v5.sf); v9.qf32  = vadd(v9.qf32, v0.qf32) }\n\t"
        "{ v13.qf32 = vmpy(v21.sf, v5.sf); v10.qf32 = vadd(v10.qf32, v1.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v22.sf, v5.sf); v11.qf32 = vadd(v11.qf32, v2.qf32) }\n\t"
        "{ v0.qf32  = vmpy(v23.sf, v5.sf) }\n\t"
        "{ v8.qf32  = vadd(v8.qf32, v12.qf32) }\n\t"
        "{ v1.qf32  = vmpy(v24.sf, v6.sf); v9.qf32  = vadd(v9.qf32, v13.qf32) }\n\t"
        "{ v2.qf32  = vmpy(v25.sf, v6.sf); v10.qf32 = vadd(v10.qf32, v14.qf32) }\n\t"
        "{ v3.qf32  = vmpy(v26.sf, v6.sf); v11.qf32 = vadd(v11.qf32, v0.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v27.sf, v6.sf) }\n\t"
        "{ v13.qf32 = vmpy(v28.sf, v7.sf); v8.qf32  = vadd(v8.qf32, v1.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v29.sf, v7.sf); v9.qf32  = vadd(v9.qf32, v2.qf32) }\n\t"
        "{ v0.qf32  = vmpy(v30.sf, v7.sf); v10.qf32 = vadd(v10.qf32, v3.qf32) }\n\t"
        "{ v1.qf32  = vmpy(v31.sf, v7.sf); v11.qf32 = vadd(v11.qf32, v12.qf32) }\n\t"
        "{ v8.qf32  = vadd(v8.qf32, v13.qf32); v9.qf32  = vadd(v9.qf32, v14.qf32) }\n\t"
        "{ v10.qf32 = vadd(v10.qf32, v0.qf32); v11.qf32 = vadd(v11.qf32, v1.qf32) }\n\t"
        "{ v8.sf = v8.qf32; v9.sf = v9.qf32 }\n\t"
        "{ v10.sf = v10.qf32; v11.sf = v11.qf32; vmem(%[st]+#0) = v8 }\n\t"
        "{ vmem(%[st]+#1) = v9 }\n\t"
        "{ vmem(%[st]+#2) = v10 }\n\t"
        "{ vmem(%[st]+#3) = v11 }\n\t"
        : [sr]"+r"(sr), [st]"+r"(st), [up]"+r"(up), [k0]"+r"(k0), [k1]"+r"(k1), [k2]"+r"(k2), [k3]"+r"(k3), [t0]"+r"(t0), [t1]"+r"(t1)
        : [bsc]"r"(b_sc)
        : "memory", "lc0", "sa0",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"
    );
}

static __attribute__((noinline)) void tw_commit_rank4_al_nsc_hvx(
        float * restrict S,
        const float * restrict k0, float d0, const float * restrict vt0,
        const float * restrict k1, float d1, const float * restrict vt1,
        const float * restrict k2, float d2, const float * restrict vt2,
        const float * restrict k3, float d3, const float * restrict vt3) {
    float *sr = S;
    float *st = S;
    uint32_t t0 = 0u, t1 = 0u;
    float ubuf[16][32] __attribute__((aligned(128)));
    const HVX_Vector vd0 = tw_vsplat_f32(d0);
    const HVX_Vector vd1 = tw_vsplat_f32(d1);
    const HVX_Vector vd2 = tw_vsplat_f32(d2);
    const HVX_Vector vd3 = tw_vsplat_f32(d3);
    tw_vstore_aligned(ubuf[0],  tw_vmul_sf(tw_vload_unaligned(vt0 + 0u),  vd0));
    tw_vstore_aligned(ubuf[1],  tw_vmul_sf(tw_vload_unaligned(vt0 + 32u), vd0));
    tw_vstore_aligned(ubuf[2],  tw_vmul_sf(tw_vload_unaligned(vt0 + 64u), vd0));
    tw_vstore_aligned(ubuf[3],  tw_vmul_sf(tw_vload_unaligned(vt0 + 96u), vd0));
    tw_vstore_aligned(ubuf[4],  tw_vmul_sf(tw_vload_unaligned(vt1 + 0u),  vd1));
    tw_vstore_aligned(ubuf[5],  tw_vmul_sf(tw_vload_unaligned(vt1 + 32u), vd1));
    tw_vstore_aligned(ubuf[6],  tw_vmul_sf(tw_vload_unaligned(vt1 + 64u), vd1));
    tw_vstore_aligned(ubuf[7],  tw_vmul_sf(tw_vload_unaligned(vt1 + 96u), vd1));
    tw_vstore_aligned(ubuf[8],  tw_vmul_sf(tw_vload_unaligned(vt2 + 0u),  vd2));
    tw_vstore_aligned(ubuf[9],  tw_vmul_sf(tw_vload_unaligned(vt2 + 32u), vd2));
    tw_vstore_aligned(ubuf[10], tw_vmul_sf(tw_vload_unaligned(vt2 + 64u), vd2));
    tw_vstore_aligned(ubuf[11], tw_vmul_sf(tw_vload_unaligned(vt2 + 96u), vd2));
    tw_vstore_aligned(ubuf[12], tw_vmul_sf(tw_vload_unaligned(vt3 + 0u),  vd3));
    tw_vstore_aligned(ubuf[13], tw_vmul_sf(tw_vload_unaligned(vt3 + 32u), vd3));
    tw_vstore_aligned(ubuf[14], tw_vmul_sf(tw_vload_unaligned(vt3 + 64u), vd3));
    tw_vstore_aligned(ubuf[15], tw_vmul_sf(tw_vload_unaligned(vt3 + 96u), vd3));
    const float *up = &ubuf[0][0];
    __asm__ volatile(
        "{ v16 = vmem(%[up]+#0) }\n\t"
        "{ v17 = vmem(%[up]+#1) }\n\t"
        "{ v18 = vmem(%[up]+#2) }\n\t"
        "{ v19 = vmem(%[up]+#3) }\n\t"
        "{ v20 = vmem(%[up]+#4) }\n\t"
        "{ v21 = vmem(%[up]+#5) }\n\t"
        "{ v22 = vmem(%[up]+#6) }\n\t"
        "{ v23 = vmem(%[up]+#7); %[up] = add(%[up], #1024) }\n\t"
        "{ v24 = vmem(%[up]+#0) }\n\t"
        "{ v25 = vmem(%[up]+#1) }\n\t"
        "{ v26 = vmem(%[up]+#2) }\n\t"
        "{ v27 = vmem(%[up]+#3) }\n\t"
        "{ v28 = vmem(%[up]+#4) }\n\t"
        "{ v29 = vmem(%[up]+#5) }\n\t"
        "{ v30 = vmem(%[up]+#6); %[t0] = memw(%[k0]++#4) }\n\t"
        "{ v31 = vmem(%[up]+#7); %[t1] = memw(%[k1]++#4) }\n\t"
        /* Peel r=0 */
        "{ v0 = vmem(%[sr]+#0); v4 = vsplat(%[t0]); v5 = vsplat(%[t1]) }\n\t"
        "{ v1 = vmem(%[sr]+#1); %[t0] = memw(%[k2]++#4) }\n\t"
        "{ v2 = vmem(%[sr]+#2); %[t1] = memw(%[k3]++#4) }\n\t"
        "{ v3 = vmem(%[sr]+#3); %[sr] = add(%[sr], #512) }\n\t"
        "{ v8.qf32  = vmpy(v16.sf, v4.sf) }\n\t"
        "{ v9.qf32  = vmpy(v17.sf, v4.sf) }\n\t"
        "{ v10.qf32 = vmpy(v18.sf, v4.sf) }\n\t"
        "{ v11.qf32 = vmpy(v19.sf, v4.sf) }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); v8.qf32 = vadd(v8.qf32, v0.sf); %[t0] = memw(%[k0]++#4) }\n\t"
        "{ v12.qf32 = vmpy(v20.sf, v5.sf); v9.qf32  = vadd(v9.qf32, v1.sf);  %[t1] = memw(%[k1]++#4) }\n\t"
        "{ v13.qf32 = vmpy(v21.sf, v5.sf); v10.qf32 = vadd(v10.qf32, v2.sf) }\n\t"
        "{ v14.qf32 = vmpy(v22.sf, v5.sf); v11.qf32 = vadd(v11.qf32, v3.sf) }\n\t"
        "{ v15.qf32 = vmpy(v23.sf, v5.sf) }\n\t"
        "{ v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); v8.qf32 = vadd(v8.qf32, v12.qf32); %[t0] = memw(%[k2]++#4) }\n\t"
        "{ v0.qf32  = vmpy(v24.sf, v6.sf); v9.qf32  = vadd(v9.qf32, v13.qf32); %[t1] = memw(%[k3]++#4) }\n\t"
        "{ v1.qf32  = vmpy(v25.sf, v6.sf); v10.qf32 = vadd(v10.qf32, v14.qf32) }\n\t"
        "{ v2.qf32  = vmpy(v26.sf, v6.sf); v11.qf32 = vadd(v11.qf32, v15.qf32) }\n\t"
        "{ v3.qf32  = vmpy(v27.sf, v6.sf) }\n\t"
        "{ v12.qf32 = vmpy(v28.sf, v7.sf); v8.qf32  = vadd(v8.qf32, v0.qf32); v0 = vmem(%[sr]+#0) }\n\t"
        "{ v13.qf32 = vmpy(v29.sf, v7.sf); v9.qf32  = vadd(v9.qf32, v1.qf32); v1 = vmem(%[sr]+#1) }\n\t"
        "{ v14.qf32 = vmpy(v30.sf, v7.sf); v10.qf32 = vadd(v10.qf32, v2.qf32); v2 = vmem(%[sr]+#2) }\n\t"
        "{ v15.qf32 = vmpy(v31.sf, v7.sf); v11.qf32 = vadd(v11.qf32, v3.qf32); v3 = vmem(%[sr]+#3); %[sr] = add(%[sr], #512) }\n\t"
        "{ v8.qf32  = vadd(v8.qf32, v12.qf32); v9.qf32  = vadd(v9.qf32, v13.qf32) }\n\t"
        "{ v10.qf32 = vadd(v10.qf32, v14.qf32); v11.qf32 = vadd(v11.qf32, v15.qf32); loop0(4f, #126) }\n\t"
        ".falign\n\t"
        "4:\n\t"
        "{ v8.qf32  = vmpy(v16.sf, v4.sf); v6.sf  = v8.qf32 }\n\t"
        "{ v9.qf32  = vmpy(v17.sf, v4.sf); v7.sf  = v9.qf32 }\n\t"
        "{ v10.qf32 = vmpy(v18.sf, v4.sf); v12.sf = v10.qf32 }\n\t"
        "{ v11.qf32 = vmpy(v19.sf, v4.sf); v13.sf = v11.qf32 }\n\t"
        "{ v14.qf32 = vmpy(v20.sf, v5.sf); v8.qf32  = vadd(v8.qf32, v0.sf); vmem(%[st]+#0) = v6 }\n\t"
        "{ v15.qf32 = vmpy(v21.sf, v5.sf); v9.qf32  = vadd(v9.qf32, v1.sf); vmem(%[st]+#1) = v7 }\n\t"
        "{ v0.qf32  = vmpy(v22.sf, v5.sf); v10.qf32 = vadd(v10.qf32, v2.sf); vmem(%[st]+#2) = v12 }\n\t"
        "{ v1.qf32  = vmpy(v23.sf, v5.sf); v11.qf32 = vadd(v11.qf32, v3.sf); vmem(%[st]+#3) = v13 }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); %[st] = add(%[st], #512); %[t0] = memw(%[k0]++#4) }\n\t"
        "{ v8.qf32  = vadd(v8.qf32, v14.qf32); v9.qf32  = vadd(v9.qf32, v15.qf32); %[t1] = memw(%[k1]++#4) }\n\t"
        "{ v2.qf32  = vmpy(v24.sf, v6.sf); v10.qf32 = vadd(v10.qf32, v0.qf32) }\n\t"
        "{ v3.qf32  = vmpy(v25.sf, v6.sf); v11.qf32 = vadd(v11.qf32, v1.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v26.sf, v6.sf) }\n\t"
        "{ v13.qf32 = vmpy(v27.sf, v6.sf) }\n\t"
        "{ v4 = vsplat(%[t0]); v5 = vsplat(%[t1]); v8.qf32 = vadd(v8.qf32, v2.qf32); %[t0] = memw(%[k2]++#4) }\n\t"
        "{ v14.qf32 = vmpy(v28.sf, v7.sf); v9.qf32  = vadd(v9.qf32, v3.qf32); %[t1] = memw(%[k3]++#4) }\n\t"
        "{ v15.qf32 = vmpy(v29.sf, v7.sf); v10.qf32 = vadd(v10.qf32, v12.qf32); v0 = vmem(%[sr]+#0) }\n\t"
        "{ v12.qf32 = vmpy(v30.sf, v7.sf); v11.qf32 = vadd(v11.qf32, v13.qf32); v1 = vmem(%[sr]+#1) }\n\t"
        "{ v13.qf32 = vmpy(v31.sf, v7.sf); v2 = vmem(%[sr]+#2) }\n\t"
        "{ v8.qf32  = vadd(v8.qf32, v14.qf32); v9.qf32 = vadd(v9.qf32, v15.qf32); v3 = vmem(%[sr]+#3); %[sr] = add(%[sr], #512) }\n\t"
        "{ v10.qf32 = vadd(v10.qf32, v12.qf32); v11.qf32 = vadd(v11.qf32, v13.qf32) }:endloop0\n\t"
        /* Epilogue r=127 (ZERO OOB load!) */
        "{ v8.qf32  = vmpy(v16.sf, v4.sf); v6.sf  = v8.qf32 }\n\t"
        "{ v9.qf32  = vmpy(v17.sf, v4.sf); v7.sf  = v9.qf32 }\n\t"
        "{ v10.qf32 = vmpy(v18.sf, v4.sf); v12.sf = v10.qf32 }\n\t"
        "{ v11.qf32 = vmpy(v19.sf, v4.sf); v13.sf = v11.qf32 }\n\t"
        "{ v14.qf32 = vmpy(v20.sf, v5.sf); v8.qf32  = vadd(v8.qf32, v0.sf); vmem(%[st]+#0) = v6 }\n\t"
        "{ v15.qf32 = vmpy(v21.sf, v5.sf); v9.qf32  = vadd(v9.qf32, v1.sf); vmem(%[st]+#1) = v7 }\n\t"
        "{ v0.qf32  = vmpy(v22.sf, v5.sf); v10.qf32 = vadd(v10.qf32, v2.sf); vmem(%[st]+#2) = v12 }\n\t"
        "{ v1.qf32  = vmpy(v23.sf, v5.sf); v11.qf32 = vadd(v11.qf32, v3.sf); vmem(%[st]+#3) = v13 }\n\t"
        "{ v6 = vsplat(%[t0]); v7 = vsplat(%[t1]); %[st] = add(%[st], #512) }\n\t"
        "{ v8.qf32  = vadd(v8.qf32, v14.qf32); v9.qf32  = vadd(v9.qf32, v15.qf32) }\n\t"
        "{ v2.qf32  = vmpy(v24.sf, v6.sf); v10.qf32 = vadd(v10.qf32, v0.qf32) }\n\t"
        "{ v3.qf32  = vmpy(v25.sf, v6.sf); v11.qf32 = vadd(v11.qf32, v1.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v26.sf, v6.sf) }\n\t"
        "{ v13.qf32 = vmpy(v27.sf, v6.sf) }\n\t"
        "{ v8.qf32  = vadd(v8.qf32, v2.qf32) }\n\t"
        "{ v14.qf32 = vmpy(v28.sf, v7.sf); v9.qf32  = vadd(v9.qf32, v3.qf32) }\n\t"
        "{ v15.qf32 = vmpy(v29.sf, v7.sf); v10.qf32 = vadd(v10.qf32, v12.qf32) }\n\t"
        "{ v12.qf32 = vmpy(v30.sf, v7.sf); v11.qf32 = vadd(v11.qf32, v13.qf32) }\n\t"
        "{ v13.qf32 = vmpy(v31.sf, v7.sf) }\n\t"
        "{ v8.qf32  = vadd(v8.qf32, v14.qf32); v9.qf32 = vadd(v9.qf32, v15.qf32) }\n\t"
        "{ v10.qf32 = vadd(v10.qf32, v12.qf32); v11.qf32 = vadd(v11.qf32, v13.qf32) }\n\t"
        "{ v8.sf = v8.qf32; v9.sf = v9.qf32 }\n\t"
        "{ v10.sf = v10.qf32; v11.sf = v11.qf32; vmem(%[st]+#0) = v8 }\n\t"
        "{ vmem(%[st]+#1) = v9 }\n\t"
        "{ vmem(%[st]+#2) = v10 }\n\t"
        "{ vmem(%[st]+#3) = v11 }\n\t"
        : [sr]"+r"(sr), [st]"+r"(st), [up]"+r"(up), [k0]"+r"(k0), [k1]"+r"(k1), [k2]"+r"(k2), [k3]"+r"(k3), [t0]"+r"(t0), [t1]"+r"(t1)
        :
        : "memory", "lc0", "sa0",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"
    );
}

#define TW_DEFINE_COMMIT_RANK4_HALF_HVX(FN_NAME, VLOAD_S, VSTORE_S, DO_SCALE)                 \
static __attribute__((noinline)) void FN_NAME(                                                \
        float * restrict S_half,                                                              \
        float scale_s,                                                                        \
        const float * restrict k0, float d0, const float * restrict vt0_half,                 \
        const float * restrict k1, float d1, const float * restrict vt1_half,                 \
        const float * restrict k2, float d2, const float * restrict vt2_half,                 \
        const float * restrict k3, float d3, const float * restrict vt3_half) {               \
    const HVX_Vector vdec = tw_vsplat_f32(scale_s);                                           \
    const HVX_Vector u0_0 = tw_vload_unaligned(vt0_half + 0u);                                \
    const HVX_Vector u0_1 = tw_vload_unaligned(vt0_half + 32u);                               \
    const HVX_Vector u1_0 = tw_vload_unaligned(vt1_half + 0u);                                \
    const HVX_Vector u1_1 = tw_vload_unaligned(vt1_half + 32u);                               \
    const HVX_Vector u2_0 = tw_vload_unaligned(vt2_half + 0u);                                \
    const HVX_Vector u2_1 = tw_vload_unaligned(vt2_half + 32u);                               \
    const HVX_Vector u3_0 = tw_vload_unaligned(vt3_half + 0u);                                \
    const HVX_Vector u3_1 = tw_vload_unaligned(vt3_half + 32u);                               \
    (void)vdec;                                                                               \
    _Pragma("nounroll")                                                                       \
    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {                                      \
        float *sr = S_half + (size_t)r * Q4_TREEWY_HEAD_DIM;                                  \
        const HVX_Vector sv0 = VLOAD_S(sr + 0u);                                              \
        const HVX_Vector sv1 = VLOAD_S(sr + 32u);                                             \
        const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);                                     \
        HVX_Vector s0, s1;                                                                    \
        if (DO_SCALE) {                                                                       \
            s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv0, vdec), Q6_Vqf32_vmpy_VsfVsf(u0_0, kv0)); \
            s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv1, vdec), Q6_Vqf32_vmpy_VsfVsf(u0_1, kv0)); \
        } else {                                                                              \
            s0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_0, kv0), sv0);                \
            s1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_1, kv0), sv1);                \
        }                                                                                     \
        const HVX_Vector kv1 = tw_vsplat_f32(d1 * k1[r]);                                     \
        s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(u1_0, kv1));                   \
        s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(u1_1, kv1));                   \
        const HVX_Vector kv2 = tw_vsplat_f32(d2 * k2[r]);                                     \
        s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(u2_0, kv2));                   \
        s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(u2_1, kv2));                   \
        const HVX_Vector kv3 = tw_vsplat_f32(d3 * k3[r]);                                     \
        s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(u3_0, kv3));                   \
        s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(u3_1, kv3));                   \
        VSTORE_S(sr + 0u,  Q6_Vsf_equals_Vqf32(s0));                                          \
        VSTORE_S(sr + 32u, Q6_Vsf_equals_Vqf32(s1));                                          \
    }                                                                                         \
}

TW_DEFINE_COMMIT_RANK4_HALF_HVX(tw_commit_rank4_half_ual_sc_hvx,  tw_vload_unaligned, tw_vstore_unaligned, 1)
TW_DEFINE_COMMIT_RANK4_HALF_HVX(tw_commit_rank4_half_ual_nsc_hvx, tw_vload_unaligned, tw_vstore_unaligned, 0)

static inline void tw_commit_rank4_hvx(
        float * restrict S,
        float scale_s,
        int do_scale,
        int aligned_s,
        const float * restrict k0, float d0, const float * restrict vt0,
        const float * restrict k1, float d1, const float * restrict vt1,
        const float * restrict k2, float d2, const float * restrict vt2,
        const float * restrict k3, float d3, const float * restrict vt3) {
    if (aligned_s) {
        if (do_scale) {
            tw_commit_rank4_al_sc_hvx(S, scale_s, k0, d0, vt0, k1, d1, vt1, k2, d2, vt2, k3, d3, vt3);
        } else {
            tw_commit_rank4_al_nsc_hvx(S, k0, d0, vt0, k1, d1, vt1, k2, d2, vt2, k3, d3, vt3);
        }
    } else {
        if (do_scale) {
            tw_commit_rank4_half_ual_sc_hvx(S + 0u,  scale_s, k0, d0, vt0 + 0u,  k1, d1, vt1 + 0u,  k2, d2, vt2 + 0u,  k3, d3, vt3 + 0u);
            tw_commit_rank4_half_ual_sc_hvx(S + 64u, scale_s, k0, d0, vt0 + 64u, k1, d1, vt1 + 64u, k2, d2, vt2 + 64u, k3, d3, vt3 + 64u);
        } else {
            tw_commit_rank4_half_ual_nsc_hvx(S + 0u,  scale_s, k0, d0, vt0 + 0u,  k1, d1, vt1 + 0u,  k2, d2, vt2 + 0u,  k3, d3, vt3 + 0u);
            tw_commit_rank4_half_ual_nsc_hvx(S + 64u, scale_s, k0, d0, vt0 + 64u, k1, d1, vt1 + 64u, k2, d2, vt2 + 64u, k3, d3, vt3 + 64u);
        }
    }
}

#define TW_DEFINE_COMMIT_RANK3_HVX(FN_NAME, VLOAD_S, VSTORE_S, DO_SCALE)                      \
static __attribute__((noinline)) void FN_NAME(                                                \
        float * restrict S,                                                                   \
        float scale_s,                                                                        \
        const float * restrict k0, float d0, const float * restrict vt0,                      \
        const float * restrict k1, float d1, const float * restrict vt1,                      \
        const float * restrict k2, float d2, const float * restrict vt2) {                    \
    const HVX_Vector vdec = tw_vsplat_f32(scale_s);                                           \
    const HVX_Vector u0_0 = tw_vload_unaligned(vt0 + 0u);                                     \
    const HVX_Vector u0_1 = tw_vload_unaligned(vt0 + 32u);                                    \
    const HVX_Vector u0_2 = tw_vload_unaligned(vt0 + 64u);                                    \
    const HVX_Vector u0_3 = tw_vload_unaligned(vt0 + 96u);                                    \
    const HVX_Vector u1_0 = tw_vload_unaligned(vt1 + 0u);                                     \
    const HVX_Vector u1_1 = tw_vload_unaligned(vt1 + 32u);                                    \
    const HVX_Vector u1_2 = tw_vload_unaligned(vt1 + 64u);                                    \
    const HVX_Vector u1_3 = tw_vload_unaligned(vt1 + 96u);                                    \
    const HVX_Vector u2_0 = tw_vload_unaligned(vt2 + 0u);                                     \
    const HVX_Vector u2_1 = tw_vload_unaligned(vt2 + 32u);                                    \
    const HVX_Vector u2_2 = tw_vload_unaligned(vt2 + 64u);                                    \
    const HVX_Vector u2_3 = tw_vload_unaligned(vt2 + 96u);                                    \
    (void)vdec;                                                                               \
    _Pragma("nounroll")                                                                       \
    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {                                      \
        float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;                                       \
        const HVX_Vector sv0 = VLOAD_S(sr + 0u);                                              \
        const HVX_Vector sv1 = VLOAD_S(sr + 32u);                                             \
        const HVX_Vector sv2 = VLOAD_S(sr + 64u);                                             \
        const HVX_Vector sv3 = VLOAD_S(sr + 96u);                                             \
        const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);                                     \
        HVX_Vector s0, s1, s2, s3;                                                            \
        if (DO_SCALE) {                                                                       \
            s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv0, vdec), Q6_Vqf32_vmpy_VsfVsf(u0_0, kv0)); \
            s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv1, vdec), Q6_Vqf32_vmpy_VsfVsf(u0_1, kv0)); \
            s2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv2, vdec), Q6_Vqf32_vmpy_VsfVsf(u0_2, kv0)); \
            s3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv3, vdec), Q6_Vqf32_vmpy_VsfVsf(u0_3, kv0)); \
        } else {                                                                              \
            s0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_0, kv0), sv0);                \
            s1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_1, kv0), sv1);                \
            s2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_2, kv0), sv2);                \
            s3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_3, kv0), sv3);                \
        }                                                                                     \
        const HVX_Vector kv1 = tw_vsplat_f32(d1 * k1[r]);                                     \
        s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(u1_0, kv1));                   \
        s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(u1_1, kv1));                   \
        s2 = Q6_Vqf32_vadd_Vqf32Vqf32(s2, Q6_Vqf32_vmpy_VsfVsf(u1_2, kv1));                   \
        s3 = Q6_Vqf32_vadd_Vqf32Vqf32(s3, Q6_Vqf32_vmpy_VsfVsf(u1_3, kv1));                   \
        const HVX_Vector kv2 = tw_vsplat_f32(d2 * k2[r]);                                     \
        s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(u2_0, kv2));                   \
        s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(u2_1, kv2));                   \
        s2 = Q6_Vqf32_vadd_Vqf32Vqf32(s2, Q6_Vqf32_vmpy_VsfVsf(u2_2, kv2));                   \
        s3 = Q6_Vqf32_vadd_Vqf32Vqf32(s3, Q6_Vqf32_vmpy_VsfVsf(u2_3, kv2));                   \
        VSTORE_S(sr + 0u,  Q6_Vsf_equals_Vqf32(s0));                                          \
        VSTORE_S(sr + 32u, Q6_Vsf_equals_Vqf32(s1));                                          \
        VSTORE_S(sr + 64u, Q6_Vsf_equals_Vqf32(s2));                                          \
        VSTORE_S(sr + 96u, Q6_Vsf_equals_Vqf32(s3));                                          \
    }                                                                                         \
}

TW_DEFINE_COMMIT_RANK3_HVX(tw_commit_rank3_al_sc_hvx,   tw_vload_aligned,   tw_vstore_aligned,   1)
TW_DEFINE_COMMIT_RANK3_HVX(tw_commit_rank3_al_nsc_hvx,  tw_vload_aligned,   tw_vstore_aligned,   0)
TW_DEFINE_COMMIT_RANK3_HVX(tw_commit_rank3_ual_sc_hvx,  tw_vload_unaligned, tw_vstore_unaligned, 1)
TW_DEFINE_COMMIT_RANK3_HVX(tw_commit_rank3_ual_nsc_hvx, tw_vload_unaligned, tw_vstore_unaligned, 0)

#define TW_DEFINE_COMMIT_RANK2_HVX(FN_NAME, VLOAD_S, VSTORE_S, DO_SCALE)                      \
static __attribute__((noinline)) void FN_NAME(                                                \
        float * restrict S,                                                                   \
        float scale_s,                                                                        \
        const float * restrict k0, float d0, const float * restrict vt0,                      \
        const float * restrict k1, float d1, const float * restrict vt1) {                    \
    const HVX_Vector vdec = tw_vsplat_f32(scale_s);                                           \
    const HVX_Vector u0_0 = tw_vload_unaligned(vt0 + 0u);                                     \
    const HVX_Vector u0_1 = tw_vload_unaligned(vt0 + 32u);                                    \
    const HVX_Vector u0_2 = tw_vload_unaligned(vt0 + 64u);                                    \
    const HVX_Vector u0_3 = tw_vload_unaligned(vt0 + 96u);                                    \
    const HVX_Vector u1_0 = tw_vload_unaligned(vt1 + 0u);                                     \
    const HVX_Vector u1_1 = tw_vload_unaligned(vt1 + 32u);                                    \
    const HVX_Vector u1_2 = tw_vload_unaligned(vt1 + 64u);                                    \
    const HVX_Vector u1_3 = tw_vload_unaligned(vt1 + 96u);                                    \
    (void)vdec;                                                                               \
    _Pragma("nounroll")                                                                       \
    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {                                      \
        float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;                                       \
        const HVX_Vector sv0 = VLOAD_S(sr + 0u);                                              \
        const HVX_Vector sv1 = VLOAD_S(sr + 32u);                                             \
        const HVX_Vector sv2 = VLOAD_S(sr + 64u);                                             \
        const HVX_Vector sv3 = VLOAD_S(sr + 96u);                                             \
        const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);                                     \
        HVX_Vector s0, s1, s2, s3;                                                            \
        if (DO_SCALE) {                                                                       \
            s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv0, vdec), Q6_Vqf32_vmpy_VsfVsf(u0_0, kv0)); \
            s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv1, vdec), Q6_Vqf32_vmpy_VsfVsf(u0_1, kv0)); \
            s2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv2, vdec), Q6_Vqf32_vmpy_VsfVsf(u0_2, kv0)); \
            s3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sv3, vdec), Q6_Vqf32_vmpy_VsfVsf(u0_3, kv0)); \
        } else {                                                                              \
            s0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_0, kv0), sv0);                \
            s1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_1, kv0), sv1);                \
            s2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_2, kv0), sv2);                \
            s3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_3, kv0), sv3);                \
        }                                                                                     \
        const HVX_Vector kv1 = tw_vsplat_f32(d1 * k1[r]);                                     \
        s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(u1_0, kv1));                   \
        s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(u1_1, kv1));                   \
        s2 = Q6_Vqf32_vadd_Vqf32Vqf32(s2, Q6_Vqf32_vmpy_VsfVsf(u1_2, kv1));                   \
        s3 = Q6_Vqf32_vadd_Vqf32Vqf32(s3, Q6_Vqf32_vmpy_VsfVsf(u1_3, kv1));                   \
        VSTORE_S(sr + 0u,  Q6_Vsf_equals_Vqf32(s0));                                          \
        VSTORE_S(sr + 32u, Q6_Vsf_equals_Vqf32(s1));                                          \
        VSTORE_S(sr + 64u, Q6_Vsf_equals_Vqf32(s2));                                          \
        VSTORE_S(sr + 96u, Q6_Vsf_equals_Vqf32(s3));                                          \
    }                                                                                         \
}

TW_DEFINE_COMMIT_RANK2_HVX(tw_commit_rank2_al_sc_hvx,   tw_vload_aligned,   tw_vstore_aligned,   1)
TW_DEFINE_COMMIT_RANK2_HVX(tw_commit_rank2_al_nsc_hvx,  tw_vload_aligned,   tw_vstore_aligned,   0)
TW_DEFINE_COMMIT_RANK2_HVX(tw_commit_rank2_ual_sc_hvx,  tw_vload_unaligned, tw_vstore_unaligned, 1)
TW_DEFINE_COMMIT_RANK2_HVX(tw_commit_rank2_ual_nsc_hvx, tw_vload_unaligned, tw_vstore_unaligned, 0)

#define TW_DEFINE_COMMIT_RANK1_HVX(FN_NAME, VLOAD_S, VSTORE_S, DO_SCALE)                      \
static __attribute__((noinline)) void FN_NAME(                                                \
        float * restrict S,                                                                   \
        float scale_s,                                                                        \
        const float * restrict k0, float d0, const float * restrict vt0) {                    \
    const HVX_Vector vdec = tw_vsplat_f32(scale_s);                                           \
    const HVX_Vector u0_0 = tw_vload_unaligned(vt0 + 0u);                                     \
    const HVX_Vector u0_1 = tw_vload_unaligned(vt0 + 32u);                                    \
    const HVX_Vector u0_2 = tw_vload_unaligned(vt0 + 64u);                                    \
    const HVX_Vector u0_3 = tw_vload_unaligned(vt0 + 96u);                                    \
    (void)vdec;                                                                               \
    _Pragma("nounroll")                                                                       \
    for (uint32_t r = 0u; r < Q4_TREEWY_HEAD_DIM; ++r) {                                      \
        float *sr = S + (size_t)r * Q4_TREEWY_HEAD_DIM;                                       \
        const HVX_Vector kv0 = tw_vsplat_f32(d0 * k0[r]);                                     \
        if (DO_SCALE) {                                                                       \
            VSTORE_S(sr + 0u,  Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(sr + 0u),  vdec), Q6_Vqf32_vmpy_VsfVsf(u0_0, kv0)))); \
            VSTORE_S(sr + 32u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(sr + 32u), vdec), Q6_Vqf32_vmpy_VsfVsf(u0_1, kv0)))); \
            VSTORE_S(sr + 64u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(sr + 64u), vdec), Q6_Vqf32_vmpy_VsfVsf(u0_2, kv0)))); \
            VSTORE_S(sr + 96u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(VLOAD_S(sr + 96u), vdec), Q6_Vqf32_vmpy_VsfVsf(u0_3, kv0)))); \
        } else {                                                                              \
            VSTORE_S(sr + 0u,  Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_0, kv0), VLOAD_S(sr + 0u))));  \
            VSTORE_S(sr + 32u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_1, kv0), VLOAD_S(sr + 32u)))); \
            VSTORE_S(sr + 64u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_2, kv0), VLOAD_S(sr + 64u)))); \
            VSTORE_S(sr + 96u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0_3, kv0), VLOAD_S(sr + 96u)))); \
        }                                                                                     \
    }                                                                                         \
}

TW_DEFINE_COMMIT_RANK1_HVX(tw_commit_rank1_al_sc_hvx,   tw_vload_aligned,   tw_vstore_aligned,   1)
TW_DEFINE_COMMIT_RANK1_HVX(tw_commit_rank1_al_nsc_hvx,  tw_vload_aligned,   tw_vstore_aligned,   0)
TW_DEFINE_COMMIT_RANK1_HVX(tw_commit_rank1_ual_sc_hvx,  tw_vload_unaligned, tw_vstore_unaligned, 1)
TW_DEFINE_COMMIT_RANK1_HVX(tw_commit_rank1_ual_nsc_hvx, tw_vload_unaligned, tw_vstore_unaligned, 0)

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
     *    even when gamma_u == 0.0f or gamma_u == 1.0f!) and gather aligned K/Q.
     *    Skip 2 KiB memset(dec_ij64): only active ancestor entries are ever read! */
    double dec_root64[Q4_TREEWY_MAX_K];
    double dec_ij64[Q4_TREEWY_MAX_K][Q4_TREEWY_MAX_K];
    float b_val[Q4_TREEWY_MAX_K];

    for (uint32_t i = 0u; i < K; ++i) {
        const float gi = treewy_sanitize_decay(g_exp[(size_t)i * gs]);
        const float bi = treewy_sanitize_f32(beta[(size_t)i * bs]);
        b_val[i] = bi;
        if (i == 0u) {
            dec_root64[0] = (double)gi;
            dec_ij64[0][0] = 1.0;
            scratch->dec_ij[0][0] = 1.0f;
        } else {
            const uint32_t p = (uint32_t)topo->parent[i];
            const double gd = (double)gi;
            dec_root64[i] = dec_root64[p] * gd;
            const uint16_t pm = topo->anc_mask[p];
            for (uint32_t j = 0u; j < i; ++j) {
                if ((pm & (uint16_t)(1u << j)) != 0u) {
                    const double dij = dec_ij64[p][j] * gd;
                    dec_ij64[i][j] = dij;
                    scratch->dec_ij[i][j] = (float)dij;
                } else {
                    scratch->dec_ij[i][j] = 0.0f;
                }
            }
            dec_ij64[i][i] = 1.0;
            scratch->dec_ij[i][i] = 1.0f;
        }
        scratch->dec_root[i] = (float)dec_root64[i];

#if Q4_TREEWY_USE_HVX
        tw_copy128_hvx(scratch->k_buf[i], k + (size_t)i * ks);
#else
        memcpy(scratch->k_buf[i], k + (size_t)i * ks, Q4_TREEWY_HEAD_DIM * sizeof(float));
#endif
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
#if Q4_TREEWY_USE_HVX
        uint8_t anc_idx[Q4_TREEWY_MAX_K];
        uint32_t anc_cnt = 0u;
        for (uint32_t j = 0u; j < i; ++j) {
            if ((strict_anc & (uint16_t)(1u << j)) != 0u) {
                anc_idx[anc_cnt++] = (uint8_t)j;
            }
        }
        if (anc_cnt > 0u) {
            float kk_dots[Q4_TREEWY_MAX_K];
            uint8_t nz_idx[Q4_TREEWY_MAX_K];
            float   nz_w[Q4_TREEWY_MAX_K];
            uint32_t nz_cnt = 0u;
            tw_dot128_batch_aligned(scratch->k_buf[i], scratch->k_buf, anc_idx, kk_dots, anc_cnt);
            for (uint32_t m = 0u; m < anc_cnt; ++m) {
                const uint32_t j = (uint32_t)anc_idx[m];
                const float aij = bi * scratch->dec_ij[i][j] * kk_dots[m];
                if (aij != 0.0f) {
                    nz_idx[nz_cnt] = (uint8_t)j;
                    nz_w[nz_cnt] = -aij;
                    nz_cnt++;
                }
            }
            tri_fmas += anc_cnt;
            if (nz_cnt > 0u) {
                tw_axpy_multi128_pair_aligned(scratch->w_mat[i], scratch->w_mat,
                                              scratch->v_tilde[i], scratch->v_tilde,
                                              nz_idx, nz_w, nz_cnt);
            }
        }
#else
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
#endif
    }

    /* 3. Single-read, zero-write sweep over S_0 (64 KiB read ONCE, 0 writes!):
     *      V_tilde[i] <- U[i] - W[i] @ S_0
     *      o_buf[i]   <- (dec_root[i] * scale * q[i]) @ S_0 */
    const int compute_o = (o_out != NULL) ? 1 : 0;

#if Q4_TREEWY_USE_HVX
    const int s0_aligned = (((uintptr_t)S0 & 127u) == 0u) ? 1 : 0;
    if (compute_o) {
        if (s0_aligned) {
            uint32_t i = 0u;
            for (; i + 1u < K; i += 2u) {
                tw_s0_sweep_vo_pair_aligned_hvx(
                    S0, scratch->w_mat[i], scratch->w_mat[i + 1u],
                    scratch->q_scaled[i], scratch->q_scaled[i + 1u],
                    scratch->v_tilde[i], scratch->v_tilde[i + 1u],
                    scratch->o_buf[i], scratch->o_buf[i + 1u]);
            }
            if (i < K) {
                tw_s0_sweep_vo_single_aligned_hvx(
                    S0, scratch->w_mat[i], scratch->q_scaled[i],
                    scratch->v_tilde[i], scratch->o_buf[i]);
            }
        } else {
            for (uint32_t i = 0u; i < K; ++i) {
                tw_s0_sweep_vo_single_unaligned_hvx(
                    S0, scratch->w_mat[i], scratch->q_scaled[i],
                    scratch->v_tilde[i], scratch->o_buf[i]);
            }
        }
    } else {
        if (s0_aligned) {
            uint32_t i = 0u;
            for (; i + 3u < K; i += 4u) {
                tw_s0_sweep_vonly_quad_aligned_hvx(S0, &scratch->w_mat[i], &scratch->v_tilde[i]);
            }
            for (; i < K; ++i) {
                tw_s0_sweep_vonly_single_aligned_hvx(S0, scratch->w_mat[i], scratch->v_tilde[i]);
            }
        } else {
            for (uint32_t i = 0u; i < K; ++i) {
                tw_s0_sweep_vonly_single_unaligned_hvx(S0, scratch->w_mat[i], scratch->v_tilde[i]);
            }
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
        for (uint32_t i = 0u; i < K; ++i) {
            const float *qi_src = q + (size_t)i * qs;
            const uint16_t mask_i = topo->anc_mask[i];
#if Q4_TREEWY_USE_HVX
            const float *qi_al = qi_src;
            if (((uintptr_t)qi_src & 127u) != 0u) {
                tw_copy128_hvx(scratch->q_scaled[i], qi_src);
                qi_al = scratch->q_scaled[i];
            }
            uint8_t anc_idx[Q4_TREEWY_MAX_K];
            uint32_t anc_cnt = 0u;
            for (uint32_t j = 0u; j <= i; ++j) {
                if ((mask_i & (uint16_t)(1u << j)) != 0u) {
                    anc_idx[anc_cnt++] = (uint8_t)j;
                }
            }
            if (anc_cnt > 0u) {
                float qk_dots[Q4_TREEWY_MAX_K];
                uint8_t nz_idx[Q4_TREEWY_MAX_K];
                float   nz_w[Q4_TREEWY_MAX_K];
                uint32_t nz_cnt = 0u;
                tw_dot128_batch_aligned(qi_al, scratch->k_buf, anc_idx, qk_dots, anc_cnt);
                for (uint32_t m = 0u; m < anc_cnt; ++m) {
                    const uint32_t j = (uint32_t)anc_idx[m];
                    const float w = scratch->dec_ij[i][j] * qk_dots[m] * scale;
                    if (w != 0.0f) {
                        nz_idx[nz_cnt] = (uint8_t)j;
                        nz_w[nz_cnt] = w;
                        nz_cnt++;
                    }
                }
                if (nz_cnt > 0u) {
                    tw_axpy_multi128_aligned(scratch->o_buf[i], scratch->v_tilde, nz_idx, nz_w, nz_cnt);
                }
            }
            tw_copy128_hvx(o_out + (size_t)i * os, scratch->o_buf[i]);
#else
            memcpy(scratch->q_scaled[i], qi_src, Q4_TREEWY_HEAD_DIM * sizeof(float));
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
#endif
        }
    }

    if (v_tilde_out && v_tilde_out != &scratch->v_tilde[0][0]) {
#if Q4_TREEWY_USE_HVX
        for (uint32_t i = 0u; i < K; ++i) {
            tw_copy128_hvx(v_tilde_out + (size_t)i * Q4_TREEWY_HEAD_DIM, scratch->v_tilde[i]);
        }
#else
        memcpy(v_tilde_out, scratch->v_tilde, (size_t)K * Q4_TREEWY_HEAD_DIM * sizeof(float));
#endif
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
    const int aligned_s = (((uintptr_t)S & 127u) == 0u) ? 1 : 0;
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
            tw_commit_rank4_hvx(S, sc, do_sc, aligned_s,
                                k + (size_t)p0 * ks, dec_s_f32[s + 0u], v_tilde + (size_t)p0 * Q4_TREEWY_HEAD_DIM,
                                k + (size_t)p1 * ks, dec_s_f32[s + 1u], v_tilde + (size_t)p1 * Q4_TREEWY_HEAD_DIM,
                                k + (size_t)p2 * ks, dec_s_f32[s + 2u], v_tilde + (size_t)p2 * Q4_TREEWY_HEAD_DIM,
                                k + (size_t)p3 * ks, dec_s_f32[s + 3u], v_tilde + (size_t)p3 * Q4_TREEWY_HEAD_DIM);
            s += 4u;
        } else if (rem == 3u) {
            const uint32_t p0 = (uint32_t)accept_path[s + 0u];
            const uint32_t p1 = (uint32_t)accept_path[s + 1u];
            const uint32_t p2 = (uint32_t)accept_path[s + 2u];
            const float *k0 = k + (size_t)p0 * ks, *v0 = v_tilde + (size_t)p0 * Q4_TREEWY_HEAD_DIM;
            const float *k1 = k + (size_t)p1 * ks, *v1 = v_tilde + (size_t)p1 * Q4_TREEWY_HEAD_DIM;
            const float *k2 = k + (size_t)p2 * ks, *v2 = v_tilde + (size_t)p2 * Q4_TREEWY_HEAD_DIM;
            if (aligned_s) {
                if (do_sc) tw_commit_rank3_al_sc_hvx(S, sc, k0, dec_s_f32[s], v0, k1, dec_s_f32[s + 1u], v1, k2, dec_s_f32[s + 2u], v2);
                else       tw_commit_rank3_al_nsc_hvx(S, sc, k0, dec_s_f32[s], v0, k1, dec_s_f32[s + 1u], v1, k2, dec_s_f32[s + 2u], v2);
            } else {
                if (do_sc) tw_commit_rank3_ual_sc_hvx(S, sc, k0, dec_s_f32[s], v0, k1, dec_s_f32[s + 1u], v1, k2, dec_s_f32[s + 2u], v2);
                else       tw_commit_rank3_ual_nsc_hvx(S, sc, k0, dec_s_f32[s], v0, k1, dec_s_f32[s + 1u], v1, k2, dec_s_f32[s + 2u], v2);
            }
            s += 3u;
        } else if (rem == 2u) {
            const uint32_t p0 = (uint32_t)accept_path[s + 0u];
            const uint32_t p1 = (uint32_t)accept_path[s + 1u];
            const float *k0 = k + (size_t)p0 * ks, *v0 = v_tilde + (size_t)p0 * Q4_TREEWY_HEAD_DIM;
            const float *k1 = k + (size_t)p1 * ks, *v1 = v_tilde + (size_t)p1 * Q4_TREEWY_HEAD_DIM;
            if (aligned_s) {
                if (do_sc) tw_commit_rank2_al_sc_hvx(S, sc, k0, dec_s_f32[s], v0, k1, dec_s_f32[s + 1u], v1);
                else       tw_commit_rank2_al_nsc_hvx(S, sc, k0, dec_s_f32[s], v0, k1, dec_s_f32[s + 1u], v1);
            } else {
                if (do_sc) tw_commit_rank2_ual_sc_hvx(S, sc, k0, dec_s_f32[s], v0, k1, dec_s_f32[s + 1u], v1);
                else       tw_commit_rank2_ual_nsc_hvx(S, sc, k0, dec_s_f32[s], v0, k1, dec_s_f32[s + 1u], v1);
            }
            s += 2u;
        } else {
            const uint32_t p0 = (uint32_t)accept_path[s + 0u];
            const float *k0 = k + (size_t)p0 * ks, *v0 = v_tilde + (size_t)p0 * Q4_TREEWY_HEAD_DIM;
            if (aligned_s) {
                if (do_sc) tw_commit_rank1_al_sc_hvx(S, sc, k0, dec_s_f32[s], v0);
                else       tw_commit_rank1_al_nsc_hvx(S, sc, k0, dec_s_f32[s], v0);
            } else {
                if (do_sc) tw_commit_rank1_ual_sc_hvx(S, sc, k0, dec_s_f32[s], v0);
                else       tw_commit_rank1_ual_nsc_hvx(S, sc, k0, dec_s_f32[s], v0);
            }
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
