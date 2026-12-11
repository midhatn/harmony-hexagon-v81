/* hvx_elem_v81.S - Hand-scheduled Hexagon v81 HVX 128B elementwise & transform kernels.
 * Uses standard released Hexagon v81 qf32 ISA + .cur/.new forwarding (NO -mhvx-ieee-fp!).
 * Zero stack spills, zero calls, zero frame bytes inside all hot loops.
 */

    .text

/* ---------------------------------------------------------------------------
 * float q4_hvx_sum_sq_f32_v81(const float *x, uint32_t n_elems);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_sum_sq_f32_v81
    .type  q4_hvx_sum_sq_f32_v81, @function
q4_hvx_sum_sq_f32_v81:
{
    r2 = lsr(r1, #5)
    p0 = cmp.gtu(r1, #31)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    v4 = vmem(r0++#1)
    r2 = add(r2, #-1)
}
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jump:nt .Lssq_tail
}
{
    v5.qf32 = vmpy(v4.sf, v4.sf)
    v4 = vmem(r0++#1)
    r2 = add(r2, #-1)
}
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jump:nt .Lssq_tail2
}
{
    loop0(.Lssq_loop, r2)
}
    .falign
.Lssq_loop:
{
    v0.qf32 = vadd(v0.qf32, v5.qf32)
    v5.qf32 = vmpy(v4.sf, v4.sf)
    v4 = vmem(r0++#1)
}:endloop0
.Lssq_tail2:
{
    v0.qf32 = vadd(v0.qf32, v5.qf32)
}
.Lssq_tail:
{
    v5.qf32 = vmpy(v4.sf, v4.sf)
}
{
    v0.qf32 = vadd(v0.qf32, v5.qf32)
    r6 = #64
}
    /* NG-ISA-11: convert qf32 -> sf BEFORE horizontal vror tree (avoids 0x400000e9 -> 0x76800001!). */
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_sum_sq_f32_v81, .-q4_hvx_sum_sq_f32_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_rmsnorm_scale_f32_v81(float *out, const float *x, const float *w,
 *                                   float inv_rms, uint32_t n_elems);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_rmsnorm_scale_f32_v81
    .type  q4_hvx_rmsnorm_scale_f32_v81, @function
q4_hvx_rmsnorm_scale_f32_v81:
{
    r5 = lsr(r4, #5)
    p0 = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
{
    loop0(.Lrms_loop, r5)
    v7 = vsplat(r3)
}
    .falign
.Lrms_loop:
{
    v0.cur = vmem(r1++#1)
    v2.qf32 = vmpy(v0.sf, v7.sf)
}
{
    v1 = vmem(r2++#1)
    v2.sf = v2.qf32
}
{
    v3.qf32 = vmpy(v2.sf, v1.sf)
}
{
    v4.sf = v3.qf32
    vmem(r0++#1) = v4.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_rmsnorm_scale_f32_v81, .-q4_hvx_rmsnorm_scale_f32_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_vec_add_f32_v81(float *out, const float *a, const float *b, uint32_t n_elems);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vec_add_f32_v81
    .type  q4_hvx_vec_add_f32_v81, @function
q4_hvx_vec_add_f32_v81:
{
    r4 = lsr(r3, #5)
    p0 = cmp.gtu(r3, #31)
    if (!p0.new) jumpr:nt r31
}
{
    loop0(.Lvadd_loop, r4)
}
    .falign
.Lvadd_loop:
{
    v0 = vmem(r1++#1)
}
{
    v1.cur = vmem(r2++#1)
    v2.qf32 = vadd(v0.sf, v1.sf)
}
{
    v3.sf = v2.qf32
    vmem(r0++#1) = v3.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vec_add_f32_v81, .-q4_hvx_vec_add_f32_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_vec_axpy_f32_v81(float *y, const float *x, float alpha, uint32_t n_elems);
 *   r0 = y (128B aligned), r1 = x (128B aligned), r2 = alpha (IEEE bits), r3 = n_elems (mult 32)
 *   Computes y[i] += alpha * x[i] via standard qf32 + .cur/.new forwarding.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vec_axpy_f32_v81
    .type  q4_hvx_vec_axpy_f32_v81, @function
q4_hvx_vec_axpy_f32_v81:
{
    r4 = lsr(r3, #5)
    p0 = cmp.gtu(r3, #31)
    if (!p0.new) jumpr:nt r31
}
{
    v7 = vsplat(r2)
    loop0(.Laxpy_loop, r4)
}
    .falign
.Laxpy_loop:
{
    v0.cur = vmem(r1++#1)
    v2.qf32 = vmpy(v0.sf, v7.sf)
}
{
    v1.cur = vmem(r0+#0)
    v3.qf32 = vadd(v2.qf32, v1.sf)
}
{
    v4.sf = v3.qf32
    vmem(r0++#1) = v4.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vec_axpy_f32_v81, .-q4_hvx_vec_axpy_f32_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_fwht64_f32_v81(float *x, uint32_t n_blocks);
 *   r0 = x (128B aligned, 64 floats = 256B per block), r1 = n_blocks
 *   Exact 6-stage Sylvester Fast Walsh-Hadamard Transform (H_64 / 8.0f) in-place!
 *   Zero LUT loads, zero stack spills, pure HVX register butterflies in qf32!
 *   Butterfly identity for each stride h in {16, 8, 4, 2, 1}:
 *     even lane (i & h == 0): +v[i] + v[i + h]
 *     odd  lane (i & h != 0): -v[i] + v[i - h]
 *   And stride h = 32 is simply (v0 + v1, v0 - v1)!
 * --------------------------------------------------------------------------- */
    .section .rodata
    .p2align 7
.Lfwht_lane_ids:
    .word 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    .word 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31

    .text
    .p2align 5
    .globl q4_hvx_fwht64_f32_v81
    .type  q4_hvx_fwht64_f32_v81, @function
q4_hvx_fwht64_f32_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
    r2 = add(pc, ##.Lfwht_lane_ids@PCREL)
}
{
    v20 = vmem(r2+#0)          /* lane indices [0..31] */
    r3 = ##0x80000000          /* FP32 sign bit */
    r4 = #1
}
{
    v21 = vsplat(r3)           /* all 0x80000000 */
    v22 = vsplat(r4)           /* 1 */
    r5 = #2
    r6 = #4
}
{
    v23 = vsplat(r5)           /* 2 */
    v24 = vsplat(r6)           /* 4 */
    r7 = #8
    r8 = #16
}
{
    v25 = vsplat(r7)           /* 8 */
    v26 = vsplat(r8)           /* 16 */
    v27 = #0
}
    /* Build 5 predicate/sign-flip masks in registers (ZERO loads inside loop!) */
{
    v28 = vand(v20, v22)       /* (i & 1) */
    v29 = vand(v20, v23)       /* (i & 2) */
    v30 = vand(v20, v24)       /* (i & 4) */
    v31 = vand(v20, v25)       /* (i & 8) */
}
{
    q0 = vcmp.eq(v28.w, v22.w) /* i & 1 != 0 */
    q1 = vcmp.eq(v29.w, v23.w) /* i & 2 != 0 */
    q2 = vcmp.eq(v30.w, v24.w) /* i & 4 != 0 */
    q3 = vcmp.eq(v31.w, v25.w) /* i & 8 != 0 */
}
{
    v19 = vand(v20, v26)       /* (i & 16) */
    v22 = vmux(q0, v21, v27)   /* sign mask h=1 */
    v23 = vmux(q1, v21, v27)   /* sign mask h=2 */
    v24 = vmux(q2, v21, v27)   /* sign mask h=4 */
}
{
    v25 = vmux(q3, v21, v27)   /* sign mask h=8 */
    r2 = #27                   /* shift bit 4 (16) -> bit 31 (0x80000000) */
    r3 = ##0x3E000000          /* 0.125f = 1/sqrt(64) exact */
}
{
    v26.w = vasl(v19.w, r2)    /* sign mask h=16 (0x80000000 for lanes 16..31) */
    v27 = vsplat(r3)           /* 0.125f */
    r4 = #4                    /* +h=1 */
    r5 = #124                  /* -h=1 */
}
{
    r6 = #8                    /* +h=2 */
    r7 = #120                  /* -h=2 */
    r8 = #16                   /* +h=4 */
    r9 = #112                  /* -h=4 */
}
{
    r10 = #32                  /* +h=8 */
    r11 = #96                  /* -h=8 */
    r12 = #64                  /* +/-h=16 */
    loop0(.Lfwht64_loop, r1)
}
    .falign
.Lfwht64_loop:
{
    v0 = vmem(r0+#0)
}
{
    v1 = vmem(r0+#1)
}
    /* Stage h = 32 (between v0 and v1) */
{
    v2.qf32 = vadd(v0.sf, v1.sf)
    v3.qf32 = vsub(v0.sf, v1.sf)
}
{
    v0.sf = v2.qf32
    v1.sf = v3.qf32
}
    /* Stage h = 16 (swap halves by 64B; 1 vror/pkt overlapped with vxor!) */
{
    v4 = vror(v0, r12)
    v6 = vxor(v0, v26)
}
{
    v5 = vror(v1, r12)
    v7 = vxor(v1, v26)
    v2.qf32 = vadd(v6.sf, v4.sf)
}
{
    v3.qf32 = vadd(v7.sf, v5.sf)
    v0.sf = v2.qf32
}
{
    v1.sf = v3.qf32
}
    /* Stage h = 8 (32B / 96B) */
{
    v4 = vror(v0, r10)
    v10 = vxor(v0, v25)
}
{
    v5 = vror(v0, r11)
    v11 = vxor(v1, v25)
}
{
    v6 = vror(v1, r10)
    v8 = vmux(q3, v5, v4)
}
{
    v7 = vror(v1, r11)
    v2.qf32 = vadd(v10.sf, v8.sf)
}
{
    v9 = vmux(q3, v7, v6)
    v0.sf = v2.qf32
}
{
    v3.qf32 = vadd(v11.sf, v9.sf)
}
{
    v1.sf = v3.qf32
}
    /* Stage h = 4 (16B / 112B) */
{
    v4 = vror(v0, r8)
    v10 = vxor(v0, v24)
}
{
    v5 = vror(v0, r9)
    v11 = vxor(v1, v24)
}
{
    v6 = vror(v1, r8)
    v8 = vmux(q2, v5, v4)
}
{
    v7 = vror(v1, r9)
    v2.qf32 = vadd(v10.sf, v8.sf)
}
{
    v9 = vmux(q2, v7, v6)
    v0.sf = v2.qf32
}
{
    v3.qf32 = vadd(v11.sf, v9.sf)
}
{
    v1.sf = v3.qf32
}
    /* Stage h = 2 (8B / 120B) */
{
    v4 = vror(v0, r6)
    v10 = vxor(v0, v23)
}
{
    v5 = vror(v0, r7)
    v11 = vxor(v1, v23)
}
{
    v6 = vror(v1, r6)
    v8 = vmux(q1, v5, v4)
}
{
    v7 = vror(v1, r7)
    v2.qf32 = vadd(v10.sf, v8.sf)
}
{
    v9 = vmux(q1, v7, v6)
    v0.sf = v2.qf32
}
{
    v3.qf32 = vadd(v11.sf, v9.sf)
}
{
    v1.sf = v3.qf32
}
    /* Stage h = 1 (4B / 124B) */
{
    v4 = vror(v0, r4)
    v10 = vxor(v0, v22)
}
{
    v5 = vror(v0, r5)
    v11 = vxor(v1, v22)
}
{
    v6 = vror(v1, r4)
    v8 = vmux(q0, v5, v4)
}
{
    v7 = vror(v1, r5)
    v2.qf32 = vadd(v10.sf, v8.sf)
}
{
    v9 = vmux(q0, v7, v6)
    v0.sf = v2.qf32
}
{
    v3.qf32 = vadd(v11.sf, v9.sf)
}
{
    v1.sf = v3.qf32
}
    /* Scale by 0.125f = 1/sqrt(64) */
{
    v2.qf32 = vmpy(v0.sf, v27.sf)
}
{
    v3.qf32 = vmpy(v1.sf, v27.sf)
    v0.sf = v2.qf32
}
{
    v1.sf = v3.qf32
    vmem(r0++#1) = v0
}
{
    vmem(r0++#1) = v1
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_fwht64_f32_v81, .-q4_hvx_fwht64_f32_v81

/* =========================================================================
 * void q4_hvx_rmsnorm_scale_p1_f32_v81(float *out, const float *x,
 *                                      const float *w, float inv_rms,
 *                                      uint32_t n_elems)
 *   out[i] = x[i] * inv_rms * (1.0f + w[i])  (128B aligned, n_elems % 32 == 0)
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_rmsnorm_scale_p1_f32_v81
    .type  q4_hvx_rmsnorm_scale_p1_f32_v81, @function
q4_hvx_rmsnorm_scale_p1_f32_v81:
{
    r5 = lsr(r4, #5)
    p0 = cmp.eq(r4, #0)
    r6 = ##0x3F800000          /* 1.0f */
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r5, #0)
}
{
    if (p1) jumpr r31
    v2 = vsplat(r3)            /* inv_rms */
}
{
    v3 = vsplat(r6)            /* 1.0f */
    loop0(.Lrnsp1_loop, r5)
}
    .falign
.Lrnsp1_loop:
{
    v0 = vmem(r1++#1)
}
{
    v1 = vmem(r2++#1)
    v4.qf32 = vmpy(v0.sf, v2.sf)
}
{
    v4.sf = v4.qf32
    v5.qf32 = vadd(v3.sf, v1.sf)
}
{
    v5.sf = v5.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v5.sf)
}
{
    v4.sf = v4.qf32
}
{
    vmem(r0++#1) = v4
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_rmsnorm_scale_p1_f32_v81, .-q4_hvx_rmsnorm_scale_p1_f32_v81

/* =========================================================================
 * C4: Scaled exact Pade(3,3) + vaslacc(#24) + P*y0-folded parallel 6th-order
 * factored Newton-Raphson HVX v81 sigmoid / sigmoid_mul / SiLU / SiLU_mul.
 *
 * Algorithm (clean-room Hexagon v81):
 *   1. Exact saturation clamp via vcmp.gt(.sf,.sf) + vmux (zero banned .sf
 *      vmax/vmin, NG-ISA-01 safe): LO = -85.0f (0xC2AA0000), HI = +18.0f (0x41900000).
 *   2. Range reduction: t = xc * (0.5 * log2(e)), n = rint(t) via 1.5*2^23 magic
 *      rounding, r = t - n in [-0.5, +0.5], so exp(xc) = 2^(2n) * exp(2*ln(2)*r).
 *   3. Scaled exact Pade(3,3) of exp(a*r) (a = 2*ln(2)), scaled by log2(e) = 2/a:
 *        ev = log2(e) + (a/5)*r^2
 *        od = r * (1.0 + (a^2/60)*r^2)
 *        P0 = ev + od,  Q0 = ev - od,  P = P0 * 2^(2n) via vP.w += vasl(vN.w, #24)
 *        D  = P + Q0  (all exponents strictly normal in [1, 254] on [-85, +18])
 *   4. P*y0-folded parallel 6th-order factored NR (seed 0x7EF311C3):
 *        en = D*y0 - 1.0 = -e0,   py0 = P*y0
 *        s1 = (en^2 + 1.0) - en,  s2  = 1.0 - en^3
 *        sig = (py0 * s1) * s2
 *      max_abs <= 2.6e-7 over [-16, 16] and [-85, 18]; exact 0.0f / 1.0f outside
 *      (incl. +-inf, NaN-free). Zero vror / zero dual-qf32 vadd (NG-ISA-11 safe),
 *      zero live qf32 across branches/loops (NG-ISA-02 safe).
 *
 * Constant register convention (v22..v31 + r11 = #24):
 *   v22 = +18.0f (0x41900000)   v27 = 2*ln(2)/5      (0x3E8DF4E0)
 *   v23 = -85.0f (0xC2AA0000)   v28 = (2*ln(2))^2/60 (0x3D03321A)
 *   v24 = 0.5*log2(e)(3F38AA3B) v29 = 1.0f           (0x3F800000)
 *   v25 = 12582912.0f(4B400000) v30 = 0x7EF311C3 (rcp magic seed)
 *   v26 = log2(e)    (3FB8AA3B) v31 = 0.0f (#0)
 * ========================================================================= */
.macro Q4_HVX_LOAD_SIGMOID_CONSTS
{
    r13 = ##0x41900000         /* +18.0f (HI_CLAMP) */
    r14 = ##0xC2AA0000         /* -85.0f (LO_CLAMP) */
}
{
    v22 = vsplat(r13)
    r13 = ##0x3F38AA3B         /* 0.5 * log2(e) */
}
{
    v23 = vsplat(r14)
    r14 = ##0x4B400000         /* 1.5 * 2^23 magic round */
}
{
    v24 = vsplat(r13)
    r13 = ##0x3FB8AA3B         /* log2(e) */
}
{
    v25 = vsplat(r14)
    r14 = ##0x3E8DF4E0         /* c2 = 2*ln(2)/5 */
}
{
    v26 = vsplat(r13)
    r13 = ##0x3D03321A         /* c1 = (2*ln(2))^2/60 */
}
{
    v27 = vsplat(r14)
    r14 = ##0x3F800000         /* 1.0f */
}
{
    v28 = vsplat(r13)
    r13 = ##0x7EF311C3         /* optimal 6th-order NR rcp seed */
}
{
    v29 = vsplat(r14)
    v31 = #0                   /* 0.0f */
}
{
    v30 = vsplat(r13)
    r11 = #24                  /* vaslacc exponent shift for 2^(2n) */
}
.endm

/* Single-vector sigmoid core (tail / n_vec == 1, 27 packets via vmpy.qf32):
 *   Input:  \in_v (preserved if \in_v is not in v1..v6, e.g. v0)
 *   Output: v2.sf = unsat sigmoid(clamp(in_v)), q0 = (in_v > +18), q1 = (-85 > in_v)
 *   Clobbers: v1..v6, q0..q1. */
.macro Q4_HVX_SIGMOID_1V in_v
{
    q0 = vcmp.gt(\in_v\().sf, v22.sf)
    q1 = vcmp.gt(v23.sf, \in_v\().sf)
}
{
    v1 = vmux(q0, v22, \in_v)
}
{
    v1 = vmux(q1, v23, v1)
}
{
    v2.qf32 = vmpy(v1.sf, v24.sf)
}
{
    v3.qf32 = vadd(v2.qf32, v25.sf)
}
{
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v3.w, v25.w)
    v3.qf32 = vsub(v3.sf, v25.sf)
}
{
    v3.sf = v3.qf32
}
{
    v2.qf32 = vsub(v2.qf32, v3.sf)
}
{
    v3.qf32 = vmpy(v2.qf32, v2.qf32)
}
{
    v3.sf = v3.qf32
}
{
    v5.qf32 = vmpy(v3.sf, v27.sf)
}
{
    v6.qf32 = vmpy(v3.sf, v28.sf)
    v5.qf32 = vadd(v5.qf32, v26.sf)
}
{
    v6.qf32 = vadd(v6.qf32, v29.sf)
    v5.sf = v5.qf32
}
{
    v6.qf32 = vmpy(v2.qf32, v6.qf32)
}
{
    v6.sf = v6.qf32
}
{
    v2.qf32 = vadd(v5.sf, v6.sf)
    v3.qf32 = vsub(v5.sf, v6.sf)
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
{
    v2.w += vasl(v4.w, r11)
}
{
    v3.qf32 = vadd(v2.sf, v3.sf)
}
{
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v30.w, v3.w)
}
{
    v3.qf32 = vmpy(v3.sf, v4.sf)
}
{
    v2.qf32 = vmpy(v2.sf, v4.sf)
    v3.qf32 = vsub(v3.qf32, v29.sf)
}
{
    v4.qf32 = vmpy(v3.qf32, v3.qf32)
    v6.sf = v3.qf32
}
{
    v4.qf32 = vmpy(v4.qf32, v3.qf32)
    v5.qf32 = vadd(v4.qf32, v29.sf)
}
{
    v5.qf32 = vsub(v5.qf32, v6.sf)
    v4.sf = v4.qf32
}
{
    v2.qf32 = vmpy(v2.qf32, v5.qf32)
    v4.qf32 = vsub(v29.sf, v4.sf)
}
{
    v2.qf32 = vmpy(v2.qf32, v4.qf32)
}
{
    v2.sf = v2.qf32
}
.endm

/* 2-vector VLIW-interleaved sigmoid core (64 floats in lockstep, 37 packets):
 *   Uses native vmpy(qf32, qf32) to eliminate 14 .qf32->.sf conversions while
 *   keeping zero dual-qf32 vadd/vror (NG-ISA-11 safe) and zero live qf32 on exit.
 *   Inputs:  \inA (preserved if outside v1..v12, e.g. v0),
 *            \inB (preserved if outside v1..v12, e.g. v13)
 *   Outputs: v2.sf = unsat sig(A), q0 = (inA > +18), q1 = (-85 > inA)
 *            v8.sf = unsat sig(B), q2 = (inB > +18), q3 = (-85 > inB)
 *   Clobbers: v1..v12, q0..q3. Preserves v0, v13..v31. */
.macro Q4_HVX_SIGMOID_2V inA, inB
{
    q0 = vcmp.gt(\inA\().sf, v22.sf)
    q1 = vcmp.gt(v23.sf, \inA\().sf)
}
{
    q2 = vcmp.gt(\inB\().sf, v22.sf)
    q3 = vcmp.gt(v23.sf, \inB\().sf)
}
{
    v1 = vmux(q0, v22, \inA)
    v7 = vmux(q2, v22, \inB)
}
{
    v1 = vmux(q1, v23, v1)
    v7 = vmux(q3, v23, v7)
}
{
    v2.qf32 = vmpy(v1.sf, v24.sf)
}
{
    v8.qf32 = vmpy(v7.sf, v24.sf)
    v3.qf32 = vadd(v2.qf32, v25.sf)
}
{
    v9.qf32 = vadd(v8.qf32, v25.sf)
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v3.w, v25.w)
    v3.qf32 = vsub(v3.sf, v25.sf)
    v9.sf = v9.qf32
}
{
    v10.w = vsub(v9.w, v25.w)
    v9.qf32 = vsub(v9.sf, v25.sf)
    v3.sf = v3.qf32
}
{
    v2.qf32 = vsub(v2.qf32, v3.sf)
    v9.sf = v9.qf32
}
{
    v3.qf32 = vmpy(v2.qf32, v2.qf32)
    v8.qf32 = vsub(v8.qf32, v9.sf)
}
{
    v9.qf32 = vmpy(v8.qf32, v8.qf32)
    v3.sf = v3.qf32
}
{
    v5.qf32 = vmpy(v3.sf, v27.sf)
    v9.sf = v9.qf32
}
{
    v6.qf32 = vmpy(v3.sf, v28.sf)
    v5.qf32 = vadd(v5.qf32, v26.sf)
}
{
    v11.qf32 = vmpy(v9.sf, v27.sf)
    v6.qf32 = vadd(v6.qf32, v29.sf)
    v5.sf = v5.qf32
}
{
    v6.qf32 = vmpy(v2.qf32, v6.qf32)
    v11.qf32 = vadd(v11.qf32, v26.sf)
}
{
    v12.qf32 = vmpy(v9.sf, v28.sf)
    v6.sf = v6.qf32
    v11.sf = v11.qf32
}
{
    v2.qf32 = vadd(v5.sf, v6.sf)
    v12.qf32 = vadd(v12.qf32, v29.sf)
}
{
    v12.qf32 = vmpy(v8.qf32, v12.qf32)
    v3.qf32 = vsub(v5.sf, v6.sf)
    v2.sf = v2.qf32
}
{
    v2.w += vasl(v4.w, r11)
    v3.sf = v3.qf32
}
{
    v3.qf32 = vadd(v2.sf, v3.sf)
    v12.sf = v12.qf32
}
{
    v8.qf32 = vadd(v11.sf, v12.sf)
    v3.sf = v3.qf32
}
{
    v4.w = vsub(v30.w, v3.w)
    v9.qf32 = vsub(v11.sf, v12.sf)
    v8.sf = v8.qf32
}
{
    v3.qf32 = vmpy(v3.sf, v4.sf)
    v8.w += vasl(v10.w, r11)
    v9.sf = v9.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v4.sf)
    v3.qf32 = vsub(v3.qf32, v29.sf)
    v9.qf32 = vadd(v8.sf, v9.sf)
}
{
    v4.qf32 = vmpy(v3.qf32, v3.qf32)
    v6.sf = v3.qf32
    v9.sf = v9.qf32
}
{
    v4.qf32 = vmpy(v4.qf32, v3.qf32)
    v5.qf32 = vadd(v4.qf32, v29.sf)
    v10.w = vsub(v30.w, v9.w)
}
{
    v9.qf32 = vmpy(v9.sf, v10.sf)
    v5.qf32 = vsub(v5.qf32, v6.sf)
    v4.sf = v4.qf32
}
{
    v2.qf32 = vmpy(v2.qf32, v5.qf32)
    v4.qf32 = vsub(v29.sf, v4.sf)
    v9.qf32 = vsub(v9.qf32, v29.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v10.sf)
    v12.sf = v9.qf32
}
{
    v10.qf32 = vmpy(v9.qf32, v9.qf32)
}
{
    v2.qf32 = vmpy(v2.qf32, v4.qf32)
    v11.qf32 = vadd(v10.qf32, v29.sf)
}
{
    v10.qf32 = vmpy(v10.qf32, v9.qf32)
    v11.qf32 = vsub(v11.qf32, v12.sf)
    v2.sf = v2.qf32
}
{
    v8.qf32 = vmpy(v8.qf32, v11.qf32)
    v10.sf = v10.qf32
}
{
    v10.qf32 = vsub(v29.sf, v10.sf)
}
{
    v8.qf32 = vmpy(v8.qf32, v10.qf32)
}
{
    v8.sf = v8.qf32
}
.endm

/* =========================================================================
 * void q4_hvx_hc_mix4_f32_v81(float *out, const float *hn, const float *u,
 *                             uint32_t stride_bytes, uint32_t n_elems)
 *   out[d] = 0.25f * ((s0 + s1) + (s2 + s3))
 *   where s_c = sigmoid(u[c*stride + d]) * hn[c*stride + d]
 *   Exact pairwise sum order preserved (#150 #66). 128B aligned, n_elems % 32 == 0.
 *   2-stream VLIW-interleaved Pade(3,3) + folded 6th-order factored NR (C4).
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_hc_mix4_f32_v81
    .type  q4_hvx_hc_mix4_f32_v81, @function
q4_hvx_hc_mix4_f32_v81:
{
    r12 = lsr(r4, #5)
    p0 = cmp.eq(r4, #0)
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r12, #0)
}
{
    if (p1) jumpr r31
    r5 = add(r1, r3)           /* hn1 */
    r8 = add(r2, r3)           /* u1 */
}
{
    r6 = add(r5, r3)           /* hn2 */
    r9 = add(r8, r3)           /* u2 */
    r13 = ##0x3E800000         /* 0.25f */
}
{
    r7 = add(r6, r3)           /* hn3 */
    r10 = add(r9, r3)          /* u3 */
    v21 = vsplat(r13)
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    loop0(.Lhcmix4_loop, r12)
}
    .falign
.Lhcmix4_loop:
    /* Pair 1: channels 0 and 1 in lockstep */
{
    v0 = vmem(r2++#1)          /* u0 */
}
{
    v13 = vmem(r8++#1)         /* u1 */
}
{
    v15 = vmem(r1++#1)         /* hn0 (preloaded before NR finishes) */
}
{
    v16 = vmem(r5++#1)         /* hn1 */
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)   /* sig0 * hn0 */
    v0 = vmem(r9++#1)               /* u2 (prefetch for pair 2) */
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)   /* sig1 * hn1 */
    v2.sf = v2.qf32
    v13 = vmem(r10++#1)             /* u3 (prefetch for pair 2) */
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)          /* u0 < -85 -> 0.0f */
}
{
    v2 = vmux(q0, v15, v2)          /* u0 > +18 -> hn0 */
    v8 = vmux(q3, v31, v8)          /* u1 < -85 -> 0.0f */
    v15 = vmem(r6++#1)              /* hn2 */
}
{
    v8 = vmux(q2, v16, v8)          /* u1 > +18 -> hn1 */
    v16 = vmem(r7++#1)              /* hn3 */
}
{
    v14.qf32 = vadd(v2.sf, v8.sf)   /* s0 + s1 */
}
{
    v14.sf = v14.qf32
}
    /* Pair 2: channels 2 and 3 in lockstep */
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)   /* sig2 * hn2 */
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)   /* sig3 * hn3 */
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)          /* u2 < -85 -> 0.0f */
}
{
    v2 = vmux(q0, v15, v2)          /* u2 > +18 -> hn2 */
    v8 = vmux(q3, v31, v8)          /* u3 < -85 -> 0.0f */
}
{
    v8 = vmux(q2, v16, v8)          /* u3 > +18 -> hn3 */
}
    /* Exact pairwise sum order: 0.25f * ((s0 + s1) + (s2 + s3)) */
{
    v0.qf32 = vadd(v2.sf, v8.sf)    /* s2 + s3 */
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v14.sf, v0.sf)   /* (s0 + s1) + (s2 + s3) */
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v21.sf)   /* * 0.25f */
}
{
    v0.sf = v0.qf32
}
{
    vmem(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_hc_mix4_f32_v81, .-q4_hvx_hc_mix4_f32_v81

/* =========================================================================
 * void q4_hvx_sigmoid_f32_v81(float *out, const float *x, uint32_t n_elems)
 *   out[i] = 1.0f / (1.0f + exp(-x[i])), in-place safe (out == x).
 *   128B aligned, n_elems % 32 == 0. 2-vector VLIW loop + 1-vector tail.
 *   All conditional branches precede any .qf32 instruction (NG-ISA-02 strict).
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_sigmoid_f32_v81
    .type  q4_hvx_sigmoid_f32_v81, @function
q4_hvx_sigmoid_f32_v81:
{
    r3 = lsr(r2, #5)           /* n_vec */
    r4 = lsr(r2, #6)           /* n_pairs */
    p0 = cmp.eq(r2, #0)
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r3, #0)
}
{
    if (p1) jumpr r31
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    p0 = cmp.eq(r4, #0)
    if (p0.new) jump:nt .Lsig_tail_only
    p1 = tstbit(r3, #0)
}
{
    if (!p1) jump:t .Lsig_even_loop
}
    /* Odd n_vec >= 3: process first vector, advance ptrs, fall into loop0 */
{
    v0 = vmem(r1++#1)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v29, v2)
}
{
    vmem(r0++#1) = v2
}
.Lsig_even_loop:
{
    loop0(.Lsig_loop2, r4)
}
    .falign
.Lsig_loop2:
{
    v0 = vmem(r1++#1)
}
{
    v13 = vmem(r1++#1)
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2 = vmux(q1, v31, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v2 = vmux(q0, v29, v2)
    v8 = vmux(q2, v29, v8)
}
{
    vmem(r0++#1) = v2
}
{
    vmem(r0++#1) = v8
}:endloop0
{
    jumpr r31
}
.Lsig_tail_only:
{
    v0 = vmem(r1+#0)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v29, v2)
}
{
    vmem(r0+#0) = v2
    jumpr r31
}
    .size q4_hvx_sigmoid_f32_v81, .-q4_hvx_sigmoid_f32_v81

/* =========================================================================
 * void q4_hvx_sigmoid_mul_f32_v81(float *out, const float *x,
 *                                 const float *gate, uint32_t n_elems)
 *   out[i] = x[i] * sigmoid(gate[i]), in-place safe (out == x or out == gate).
 *   128B aligned, n_elems % 32 == 0. Exact saturation: gate < -85 -> 0, > +18 -> x.
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_sigmoid_mul_f32_v81
    .type  q4_hvx_sigmoid_mul_f32_v81, @function
q4_hvx_sigmoid_mul_f32_v81:
{
    r4 = lsr(r3, #5)           /* n_vec */
    r5 = lsr(r3, #6)           /* n_pairs */
    p0 = cmp.eq(r3, #0)
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r4, #0)
}
{
    if (p1) jumpr r31
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    p0 = cmp.eq(r5, #0)
    if (p0.new) jump:nt .Lsigmul_tail_only
    p1 = tstbit(r4, #0)
}
{
    if (!p1) jump:t .Lsigmul_even_loop
}
{
    v0 = vmem(r2++#1)
}
{
    v15 = vmem(r1++#1)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
}
{
    vmem(r0++#1) = v2
}
.Lsigmul_even_loop:
{
    loop0(.Lsigmul_loop2, r5)
}
    .falign
.Lsigmul_loop2:
{
    v0 = vmem(r2++#1)          /* gateA */
}
{
    v13 = vmem(r2++#1)         /* gateB */
}
{
    v15 = vmem(r1++#1)         /* xA */
}
{
    v16 = vmem(r1++#1)         /* xB */
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v16, v8)
    vmem(r0++#1) = v2
}
{
    vmem(r0++#1) = v8
}:endloop0
{
    jumpr r31
}
.Lsigmul_tail_only:
{
    v0 = vmem(r2+#0)
}
{
    v15 = vmem(r1+#0)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v15, v2)
}
{
    vmem(r0+#0) = v2
    jumpr r31
}
    .size q4_hvx_sigmoid_mul_f32_v81, .-q4_hvx_sigmoid_mul_f32_v81

/* =========================================================================
 * void q4_hvx_silu_f32_v81(float *out, const float *x, uint32_t n_elems)
 *   out[i] = x[i] * sigmoid(x[i]), in-place safe (out == x).
 *   128B aligned, n_elems % 32 == 0. Exact saturation: x < -85 -> 0, > +18 -> x.
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_silu_f32_v81
    .type  q4_hvx_silu_f32_v81, @function
q4_hvx_silu_f32_v81:
{
    r3 = lsr(r2, #5)           /* n_vec */
    r4 = lsr(r2, #6)           /* n_pairs */
    p0 = cmp.eq(r2, #0)
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r3, #0)
}
{
    if (p1) jumpr r31
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    p0 = cmp.eq(r4, #0)
    if (p0.new) jump:nt .Lsilu_tail_only
    p1 = tstbit(r3, #0)
}
{
    if (!p1) jump:t .Lsilu_even_loop
}
{
    v0 = vmem(r1++#1)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v0.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)
}
{
    vmem(r0++#1) = v2
}
.Lsilu_even_loop:
{
    loop0(.Lsilu_loop2, r4)
}
    .falign
.Lsilu_loop2:
{
    v0 = vmem(r1++#1)          /* xA (preserved by Q4_HVX_SIGMOID_2V) */
}
{
    v13 = vmem(r1++#1)         /* xB (preserved by Q4_HVX_SIGMOID_2V) */
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v0.sf)
}
{
    v8.qf32 = vmpy(v8.sf, v13.sf)
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)
    v8 = vmux(q3, v31, v8)
}
{
    v8 = vmux(q2, v13, v8)
    vmem(r0++#1) = v2
}
{
    vmem(r0++#1) = v8
}:endloop0
{
    jumpr r31
}
.Lsilu_tail_only:
{
    v0 = vmem(r1+#0)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v0.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)
}
{
    vmem(r0+#0) = v2
    jumpr r31
}
    .size q4_hvx_silu_f32_v81, .-q4_hvx_silu_f32_v81

/* =========================================================================
 * void q4_hvx_silu_mul_f32_v81(float *gate_inout, const float *up, uint32_t n_elems)
 *   gate[i] = silu(gate[i]) * up[i], in-place on gate_inout.
 *   128B aligned, n_elems % 32 == 0. Exact saturation: gate < -85 -> 0, > +18 -> gate*up.
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_silu_mul_f32_v81
    .type  q4_hvx_silu_mul_f32_v81, @function
q4_hvx_silu_mul_f32_v81:
{
    r3 = lsr(r2, #5)           /* n_vec */
    r4 = lsr(r2, #6)           /* n_pairs */
    p0 = cmp.eq(r2, #0)
}
{
    if (p0) jumpr r31
    p1 = cmp.eq(r3, #0)
    r5 = r0                    /* write ptr */
}
{
    if (p1) jumpr r31
}
    Q4_HVX_LOAD_SIGMOID_CONSTS
{
    p0 = cmp.eq(r4, #0)
    if (p0.new) jump:nt .Lsilumul_tail_only
    p1 = tstbit(r3, #0)
}
{
    if (!p1) jump:t .Lsilumul_even_loop
}
{
    v0 = vmem(r0++#1)
}
{
    v15 = vmem(r1++#1)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v0.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)
}
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v2.sf = v2.qf32
}
{
    vmem(r5++#1) = v2
}
.Lsilumul_even_loop:
{
    loop0(.Lsilumul_loop2, r4)
}
    .falign
.Lsilumul_loop2:
{
    v0 = vmem(r0++#1)          /* gateA */
}
{
    v13 = vmem(r0++#1)         /* gateB */
}
{
    v15 = vmem(r1++#1)         /* upA */
}
{
    v16 = vmem(r1++#1)         /* upB */
}
    Q4_HVX_SIGMOID_2V v0, v13
{
    v2.qf32 = vmpy(v2.sf, v0.sf)    /* sigA * gateA */
}
{
    v8.qf32 = vmpy(v8.sf, v13.sf)   /* sigB * gateB */
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)           /* silu(gateA) */
    v8 = vmux(q3, v31, v8)
}
{
    v2.qf32 = vmpy(v2.sf, v15.sf)   /* silu(gateA) * upA */
    v8 = vmux(q2, v13, v8)          /* silu(gateB) */
}
{
    v8.qf32 = vmpy(v8.sf, v16.sf)   /* silu(gateB) * upB */
    v2.sf = v2.qf32
}
{
    v8.sf = v8.qf32
    vmem(r5++#1) = v2
}
{
    vmem(r5++#1) = v8
}:endloop0
{
    jumpr r31
}
.Lsilumul_tail_only:
{
    v0 = vmem(r0+#0)
}
{
    v15 = vmem(r1+#0)
}
    Q4_HVX_SIGMOID_1V v0
{
    v2.qf32 = vmpy(v2.sf, v0.sf)
}
{
    v2.sf = v2.qf32
}
{
    v2 = vmux(q1, v31, v2)
}
{
    v2 = vmux(q0, v0, v2)
}
{
    v2.qf32 = vmpy(v2.sf, v15.sf)
}
{
    v2.sf = v2.qf32
}
{
    vmem(r5+#0) = v2
    jumpr r31
}
    .size q4_hvx_silu_mul_f32_v81, .-q4_hvx_silu_mul_f32_v81

/* =========================================================================
 * void q4_hvx_gdn_kv_f32_v81(const float *S_128x128, const float *k_128,
 *                            float *kv_128)
 *   Pass 1 of Gated DeltaNet recurrence: kv[0..127] = sum_{r=0..127} S[r, c] * k[r].
 *   Pure .sf accumulation across 4 resident HVX vectors (0-ULP C-exact, 0 vror,
 *   0 NG-ISA-11 hazard, 0 stack frame, 0 spills). S and kv MUST be 128B aligned.
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_gdn_kv_f32_v81
    .type  q4_hvx_gdn_kv_f32_v81, @function
q4_hvx_gdn_kv_f32_v81:
{
    v0 = #0
    v1 = #0
}
{
    v2 = #0
    v3 = #0
    loop0(.Lgdn_kv_loop, #128)
}
    .falign
.Lgdn_kv_loop:
{
    r3 = memw(r1++#4)
    v4 = vmem(r0++#1)
}
{
    v8 = vsplat(r3)
    v5 = vmem(r0++#1)
}
{
    v9.qf32 = vmpy(v4.sf, v8.sf)
    v6 = vmem(r0++#1)
}
{
    v10.qf32 = vmpy(v5.sf, v8.sf)
    v9.sf = v9.qf32
    v7 = vmem(r0++#1)
}
{
    v11.qf32 = vmpy(v6.sf, v8.sf)
    v10.sf = v10.qf32
    v0.qf32 = vadd(v0.sf, v9.sf)
}
{
    v12.qf32 = vmpy(v7.sf, v8.sf)
    v11.sf = v11.qf32
    v0.sf = v0.qf32
}
{
    v12.sf = v12.qf32
    v1.qf32 = vadd(v1.sf, v10.sf)
}
{
    v1.sf = v1.qf32
    v2.qf32 = vadd(v2.sf, v11.sf)
}
{
    v2.sf = v2.qf32
    v3.qf32 = vadd(v3.sf, v12.sf)
}
{
    v3.sf = v3.qf32
}:endloop0
{
    vmem(r2++#1) = v0
}
{
    vmem(r2++#1) = v1
}
{
    vmem(r2++#1) = v2
}
{
    vmem(r2++#1) = v3
    jumpr r31
}
    .size q4_hvx_gdn_kv_f32_v81, .-q4_hvx_gdn_kv_f32_v81

/* =========================================================================
 * void q4_hvx_gdn_state_step_f32_v81(float *S_128x128, const float *q_128,
 *                                    const float *k_128, const float *delta_128,
 *                                    float g, float *o_out_128)
 *   Pass 2 of Gated DeltaNet recurrence (EXACT FP32 state #113, 0-ULP C-exact!):
 *     sv = g * S[r, c] + k[r] * delta[c]
 *     S[r, c] = sv
 *     o_acc[c] += sv * (q ? q[r] : 0.0f)
 *   If o_out_128 != NULL, stores o_acc[c] * (1/sqrt(128)) (0x3DB504F3).
 *   S, delta, and (if non-NULL) o_out MUST be 128B aligned.
 *   0 vror, 0 live qf32 at branches, 0 stack frame, 0 spills.
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_gdn_state_step_f32_v81
    .type  q4_hvx_gdn_state_step_f32_v81, @function
q4_hvx_gdn_state_step_f32_v81:
{
    r8 = r0                    /* S write cursor */
    p2 = cmp.eq(r1, #0)        /* q == NULL (replay commit) */
    p3 = cmp.eq(r5, #0)        /* o_out == NULL */
    v12 = vmem(r3+#0)          /* delta[0..31] */
}
{
    v13 = vmem(r3+#1)          /* delta[32..63] */
    v16 = vsplat(r4)           /* g */
}
{
    v14 = vmem(r3+#2)          /* delta[64..95] */
    v0 = #0
    v1 = #0
}
{
    v15 = vmem(r3+#3)          /* delta[96..127] */
    v2 = #0
    v3 = #0
    loop0(.Lgdn_step_loop, #128)
}
    .falign
.Lgdn_step_loop:
{
    r6 = memw(r2++#4)          /* k[r] */
    if (!p2) r7 = memw(r1++#4) /* q[r] */
}
{
    v4 = vmem(r0++#1)          /* S[r, 0..31] */
    if (p2) r7 = #0
    v17 = vsplat(r6)           /* kr */
}
{
    v5 = vmem(r0++#1)          /* S[r, 32..63] */
    v18 = vsplat(r7)           /* qr */
}
{
    v6 = vmem(r0++#1)          /* S[r, 64..95] */
    v8.qf32 = vmpy(v4.sf, v16.sf)
}
{
    v7 = vmem(r0++#1)          /* S[r, 96..127] */
    v9.qf32 = vmpy(v5.sf, v16.sf)
    v8.sf = v8.qf32
}
{
    v10.qf32 = vmpy(v6.sf, v16.sf)
    v9.sf = v9.qf32
}
{
    v11.qf32 = vmpy(v7.sf, v16.sf)
    v10.sf = v10.qf32
}
{
    v20.qf32 = vmpy(v12.sf, v17.sf)
    v11.sf = v11.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.sf = v20.qf32
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.sf = v21.qf32
    v20.qf32 = vadd(v8.sf, v20.sf)
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.sf = v22.qf32
    v21.qf32 = vadd(v9.sf, v21.sf)
}
{
    v23.sf = v23.qf32
    v20.sf = v20.qf32
}
{
    v22.qf32 = vadd(v10.sf, v22.sf)
    v21.sf = v21.qf32
    v24.qf32 = vmpy(v20.sf, v18.sf)
}
{
    v23.qf32 = vadd(v11.sf, v23.sf)
    v24.sf = v24.qf32
    v25.qf32 = vmpy(v21.sf, v18.sf)
}
{
    v22.sf = v22.qf32
    v25.sf = v25.qf32
    vmem(r8++#1) = v20
}
{
    v23.sf = v23.qf32
    v0.qf32 = vadd(v0.sf, v24.sf)
    v26.qf32 = vmpy(v22.sf, v18.sf)
}
{
    v0.sf = v0.qf32
    v1.qf32 = vadd(v1.sf, v25.sf)
    v27.qf32 = vmpy(v23.sf, v18.sf)
}
{
    v1.sf = v1.qf32
    v26.sf = v26.qf32
    vmem(r8++#1) = v21
}
{
    v2.qf32 = vadd(v2.sf, v26.sf)
    v27.sf = v27.qf32
    vmem(r8++#1) = v22
}
{
    v2.sf = v2.qf32
    v3.qf32 = vadd(v3.sf, v27.sf)
    vmem(r8++#1) = v23
}
{
    v3.sf = v3.qf32
}:endloop0
{
    if (p3) jumpr r31
    r9 = ##0x3DB504F3          /* 1 / sqrt(128) = 0.08838834764831845f exact */
}
{
    v19 = vsplat(r9)
}
{
    v0.qf32 = vmpy(v0.sf, v19.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v19.sf)
    v0.sf = v0.qf32
}
{
    v2.qf32 = vmpy(v2.sf, v19.sf)
    v1.sf = v1.qf32
    vmem(r5++#1) = v0
}
{
    v3.qf32 = vmpy(v3.sf, v19.sf)
    v2.sf = v2.qf32
    vmem(r5++#1) = v1
}
{
    v3.sf = v3.qf32
    vmem(r5++#1) = v2
}
{
    vmem(r5++#1) = v3
    jumpr r31
}
    .size q4_hvx_gdn_state_step_f32_v81, .-q4_hvx_gdn_state_step_f32_v81


/* ===========================================================================
 * Arm 6: HVX FP32 vector scale: y[i] *= alpha  (n_elems mult of 32, 128B aligned)
 *   void q4_hvx_vec_scale_f32_v81(float *y, float alpha, uint32_t n_elems);
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_vec_scale_f32_v81
    .type  q4_hvx_vec_scale_f32_v81, @function
q4_hvx_vec_scale_f32_v81:
{
    r2 = lsr(r2, #5)
}
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    v4 = vsplat(r1)
}
{
    loop0(.Lvec_scale_loop, r2)
}
    .falign
.Lvec_scale_loop:
{
    v0 = vmem(r0+#0)
}
{
    v0.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v0.sf = v0.qf32
}
{
    vmem(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vec_scale_f32_v81, .-q4_hvx_vec_scale_f32_v81


/* ===========================================================================
 * Arm 6: HVX FP32 fused scale+axpy: acc[i] = acc[i] * alpha + v[i] * beta
 *   void q4_hvx_vec_scale_axpy_f32_v81(float *acc, const float *v,
 *                                      float alpha, float beta, uint32_t n_elems);
 *   Used in QSA GQA-8 online-softmax rescale + update (NG-ISA-11 safe!).
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_vec_scale_axpy_f32_v81
    .type  q4_hvx_vec_scale_axpy_f32_v81, @function
q4_hvx_vec_scale_axpy_f32_v81:
{
    r4 = lsr(r4, #5)
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    v4 = vsplat(r2)
}
{
    v5 = vsplat(r3)
    loop0(.Lvec_saxpy_loop, r4)
}
    .falign
.Lvec_saxpy_loop:
{
    v0 = vmem(r0+#0)
}
{
    v1 = vmem(r1++#1)
    v2.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v3.qf32 = vmpy(v1.sf, v5.sf)
    v2.sf = v2.qf32
}
{
    v3.sf = v3.qf32
}
{
    v2.qf32 = vadd(v2.sf, v3.sf)
}
{
    v2.sf = v2.qf32
}
{
    vmem(r0++#1) = v2
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vec_scale_axpy_f32_v81, .-q4_hvx_vec_scale_axpy_f32_v81


/* ===========================================================================
 * Arm 6: HVX 0-ULP QSA KV INT8 group-64 dequant (256 elems = 4 groups of 64)
 *   void q4_hvx_dequant_i8_g64_256_v81(const int8_t *ks_256,
 *                                      const float *sk_4,
 *                                      float *out_256_128b);
 *   Uses vmemu on ks_256 (safe for any alignment); out_256_128b MUST be 128B aligned.
 * =========================================================================== */
    .p2align 5
    .globl q4_hvx_dequant_i8_g64_256_v81
    .type  q4_hvx_dequant_i8_g64_256_v81, @function
q4_hvx_dequant_i8_g64_256_v81:
{
    r8 = ##0x4B400000              /* 1.5 * 2^23 exact int32->sf bias */
    r6 = #-2                       /* vshuff halfword ctrl */
    r7 = #-4                       /* vshuff word ctrl */
}
{
    v20 = vsplat(r8)
    loop0(.Ldq_i8_256_loop, #2)
}
    .falign
.Ldq_i8_256_loop:
{
    v0 = vmemu(r0++#1)             /* 128 signed int8 (2 groups of 64) */
}
{
    v3:2.h = vsxt(v0.b)
    r8 = memw(r1+#0)               /* sk[2i] */
    r9 = memw(r1+#4)               /* sk[2i+1] */
    r1 = add(r1, #8)
}
{
    v3:2 = vshuff(v3, v2, r6)      /* v2=g0[0..63] i16, v3=g1[0..63] i16 */
    v18 = vsplat(r8)
    v19 = vsplat(r9)
}
{
    v5:4.w = vsxt(v2.h)
}
{
    v5:4 = vshuff(v5, v4, r7)      /* v4=g0[0..31], v5=g0[32..63] i32 */
}
{
    v7:6.w = vsxt(v3.h)
    v4.w = vadd(v4.w, v20.w)
    v5.w = vadd(v5.w, v20.w)
}
{
    v7:6 = vshuff(v7, v6, r7)      /* v6=g1[0..31], v7=g1[32..63] i32 */
}
{
    v4.qf32 = vsub(v4.sf, v20.sf)
    v5.qf32 = vsub(v5.sf, v20.sf)
    v6.w = vadd(v6.w, v20.w)
    v7.w = vadd(v7.w, v20.w)
}
{
    v4.sf = v4.qf32
    v6.qf32 = vsub(v6.sf, v20.sf)
}
{
    v5.sf = v5.qf32
    v7.qf32 = vsub(v7.sf, v20.sf)
    v4.qf32 = vmpy(v4.sf, v18.sf)
}
{
    v6.sf = v6.qf32
    v4.sf = v4.qf32
    v5.qf32 = vmpy(v5.sf, v18.sf)
}
{
    v7.sf = v7.qf32
    v5.sf = v5.qf32
    v6.qf32 = vmpy(v6.sf, v19.sf)
}
{
    v6.sf = v6.qf32
    v7.qf32 = vmpy(v7.sf, v19.sf)
    vmem(r2++#1) = v4
}
{
    v7.sf = v7.qf32
    vmem(r2++#1) = v5
}
{
    vmem(r2++#1) = v6
}
{
    vmem(r2++#1) = v7
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dequant_i8_g64_256_v81, .-q4_hvx_dequant_i8_g64_256_v81


/* ===========================================================================
 * Arm 6: HVX 0-ULP QSA KV K8V4 4-bit mid-riser dequant (256 elems = 128 B)
 *   void q4_hvx_dequant_v4_g64_256_v81(const uint8_t *vs_128,
 *                                      const float *sv_half_4,
 *                                      const float *vc_256_or_null,
 *                                      float *v_out_256_128b);
 *   v_out[2i]   = (2*(vs[i]&15) - 15) * sv_half[i>>5] (+ vc[2i])
 *   v_out[2i+1] = (2*(vs[i]>>4) - 15) * sv_half[i>>5] (+ vc[2i+1])
 * =========================================================================== */
.macro Q4_DQ_S8_128_OPT_ADD vsrc
{
    v3:2.h = vsxt(\vsrc\().b)
    r8 = memw(r1+#0)
    r9 = memw(r1+#4)
    r1 = add(r1, #8)
}
{
    v3:2 = vshuff(v3, v2, r6)
    v18 = vsplat(r8)
    v19 = vsplat(r9)
}
{
    v5:4.w = vsxt(v2.h)
}
{
    v5:4 = vshuff(v5, v4, r7)
}
{
    v7:6.w = vsxt(v3.h)
    v4.w = vadd(v4.w, v20.w)
    v5.w = vadd(v5.w, v20.w)
}
{
    v7:6 = vshuff(v7, v6, r7)
}
{
    v4.qf32 = vsub(v4.sf, v20.sf)
    v5.qf32 = vsub(v5.sf, v20.sf)
    v6.w = vadd(v6.w, v20.w)
    v7.w = vadd(v7.w, v20.w)
}
{
    v4.sf = v4.qf32
    v6.qf32 = vsub(v6.sf, v20.sf)
}
{
    v5.sf = v5.qf32
    v7.qf32 = vsub(v7.sf, v20.sf)
    v4.qf32 = vmpy(v4.sf, v18.sf)
}
{
    v6.sf = v6.qf32
    v4.sf = v4.qf32
    v5.qf32 = vmpy(v5.sf, v18.sf)
}
{
    v7.sf = v7.qf32
    v5.sf = v5.qf32
    v6.qf32 = vmpy(v6.sf, v19.sf)
}
{
    v6.sf = v6.qf32
    v7.qf32 = vmpy(v7.sf, v19.sf)
}
{
    v7.sf = v7.qf32
    if (!p2) jump 1f
}
{
    v8 = vmemu(r2++#1)
}
{
    v9 = vmemu(r2++#1)
    v4.qf32 = vadd(v4.sf, v8.sf)
}
{
    v10 = vmemu(r2++#1)
    v4.sf = v4.qf32
}
{
    v11 = vmemu(r2++#1)
    v5.qf32 = vadd(v5.sf, v9.sf)
}
{
    v6.qf32 = vadd(v6.sf, v10.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.sf, v11.sf)
    v6.sf = v6.qf32
}
{
    v7.sf = v7.qf32
}
1:
{
    vmem(r3++#1) = v4
}
{
    vmem(r3++#1) = v5
}
{
    vmem(r3++#1) = v6
}
{
    vmem(r3++#1) = v7
}
.endm

    .p2align 5
    .globl q4_hvx_dequant_v4_g64_256_v81
    .type  q4_hvx_dequant_v4_g64_256_v81, @function
q4_hvx_dequant_v4_g64_256_v81:
{
    v0 = vmemu(r0+#0)              /* 128 packed nibble pairs (256 elems) */
    r8 = ##0x0F0F0F0F
    p2 = cmp.gtu(r2, #0)           /* vc != NULL? */
}
{
    v16 = vsplat(r8)
    r9 = ##0x4B400000
    r4 = #-1                       /* vshuff byte interleave */
    r5 = #4                        /* nibble shift */
}
{
    v20 = vsplat(r9)
    v1 = vand(v0, v16)             /* even q0 in [0..15] */
    v2.uh = vlsr(v0.uh, r5)
    r6 = #-2
}
{
    v2 = vand(v2, v16)             /* odd q1 in [0..15] */
    v1.b = vadd(v1.b, v1.b)        /* 2*q0 */
    r7 = #-4
}
{
    v2.b = vadd(v2.b, v2.b)        /* 2*q1 */
    v1.b = vsub(v1.b, v16.b)       /* 2*q0 - 15 (signed i8) */
}
{
    v2.b = vsub(v2.b, v16.b)       /* 2*q1 - 15 (signed i8) */
}
{
    v23:22 = vshuff(v2, v1, r4)    /* v22=elems[0..127], v23=elems[128..255] */
}
    Q4_DQ_S8_128_OPT_ADD v22
    Q4_DQ_S8_128_OPT_ADD v23
{
    jumpr r31
}
    .size q4_hvx_dequant_v4_g64_256_v81, .-q4_hvx_dequant_v4_g64_256_v81

/* =========================================================================
 * Arm 12: void q4_hvx_copy_64k_v81(void *dst_128b, const void *src_128b)
 *   Strictly 128B HVX vmem 64 KiB copy (DDR <-> VTCM) so S[128,128] staging
 *   never issues a single scalar VTCM read/write (NG-HW-VTCM-SCALAR safe).
 *   0 stack frame, 0 spills, 513 packets for 65,536 B.
 * ========================================================================= */
    .p2align 4
    .globl q4_hvx_copy_64k_v81
    .type  q4_hvx_copy_64k_v81, @function
q4_hvx_copy_64k_v81:
{
    v0 = vmem(r1++#1)
    loop0(.Lcp64k_loop, #255)
}
    .falign
.Lcp64k_loop:
{
    v1 = vmem(r1++#1)
    vmem(r0++#1) = v0
}
{
    v0 = vmem(r1++#1)
    vmem(r0++#1) = v1
}:endloop0
{
    v1 = vmem(r1++#1)
    vmem(r0++#1) = v0
}
{
    vmem(r0+#0) = v1
    jumpr r31
}
    .size q4_hvx_copy_64k_v81, .-q4_hvx_copy_64k_v81

/* =========================================================================
 * Arm 12 (GDN_PAIR dual-vector state walk):
 * void q4_hvx_gdn_gemm_8x64_f32_v81(const float *S_col_128b,
 *                                   const float *X_8x128_128b,
 *                                   float *Y_8x64_128b,
 *                                   uint32_t y_stride_bytes)
 *   Computes Y[t, 0..63] = sum_{r=0..127} X[t, r] * S_col[r, 0..63] for t=0..7,
 *   where S_col and X_8x128 both have row stride 512 B (128 FP32) and Y has
 *   row stride y_stride_bytes (multiple of 128 B). Cuts S passes 8x (32 -> 4)
 *   for BT=32 WY prefill. Pure .sf rounding (0-ULP C-exact, 0 live qf32 across
 *   endloop0, 0 scalar VTCM reads, 0 stack frame, 0 spills).
 * ========================================================================= */
.macro GDN_G8_MID pva, pvb, m0, m1, pm0, pm1, rx_next, has_ld
{
    \m0\().qf32 = vmpy(v16.sf, v18.sf)
    \pm1\().sf = \pm1\().qf32
    \pva\().qf32 = vadd(\pva\().sf, \pm0\().sf)
}
{
    \m1\().qf32 = vmpy(v17.sf, v18.sf)
    \pva\().sf = \pva\().qf32
    \pvb\().qf32 = vadd(\pvb\().sf, \pm1\().sf)
}
{
    v18 = vsplat(r11)
    \m0\().sf = \m0\().qf32
    \pvb\().sf = \pvb\().qf32
.if \has_ld
    r11 = memw(\rx_next++#4)
.endif
}
.endm

    .p2align 4
    .globl q4_hvx_gdn_gemm_8x64_f32_v81
    .type  q4_hvx_gdn_gemm_8x64_f32_v81, @function
q4_hvx_gdn_gemm_8x64_f32_v81:
{
    r4 = add(r1, #512)
    v0 = #0
    v1 = #0
}
{
    r5 = add(r4, #512)
    v2 = #0
    v3 = #0
}
{
    r6 = add(r5, #512)
    v4 = #0
    v5 = #0
}
{
    r7 = add(r6, #512)
    v6 = #0
    v7 = #0
}
{
    r8 = add(r7, #512)
    v8 = #0
    v9 = #0
}
{
    r9 = add(r8, #512)
    v10 = #0
    v11 = #0
}
{
    r10 = add(r9, #512)
    v12 = #0
    v13 = #0
}
{
    v14 = #0
    v15 = #0
    loop0(.Lgdn_g8_loop, #128)
}
    .falign
.Lgdn_g8_loop:
{
    v16 = vmem(r0+#0)
}
{
    v17 = vmem(r0+#1)
    r0 = add(r0, #512)
    r11 = memw(r1++#4)
}
{
    v18 = vsplat(r11)
    r11 = memw(r4++#4)
}
{
    v20.qf32 = vmpy(v16.sf, v18.sf)
}
{
    v21.qf32 = vmpy(v17.sf, v18.sf)
}
{
    v18 = vsplat(r11)
    v20.sf = v20.qf32
    r11 = memw(r5++#4)
}
    GDN_G8_MID v0,  v1,  v22, v23, v20, v21, r6,  1
    GDN_G8_MID v2,  v3,  v20, v21, v22, v23, r7,  1
    GDN_G8_MID v4,  v5,  v22, v23, v20, v21, r8,  1
    GDN_G8_MID v6,  v7,  v20, v21, v22, v23, r9,  1
    GDN_G8_MID v8,  v9,  v22, v23, v20, v21, r10, 1
    GDN_G8_MID v10, v11, v20, v21, v22, v23, r10, 0
{
    v22.qf32 = vmpy(v16.sf, v18.sf)
    v21.sf = v21.qf32
    v12.qf32 = vadd(v12.sf, v20.sf)
}
{
    v23.qf32 = vmpy(v17.sf, v18.sf)
    v12.sf = v12.qf32
    v13.qf32 = vadd(v13.sf, v21.sf)
}
{
    v22.sf = v22.qf32
    v13.sf = v13.qf32
}
{
    v23.sf = v23.qf32
    v14.qf32 = vadd(v14.sf, v22.sf)
}
{
    v14.sf = v14.qf32
    v15.qf32 = vadd(v15.sf, v23.sf)
}
{
    v15.sf = v15.qf32
}:endloop0
{ vmem(r2+#0) = v0 }
{ vmem(r2+#1) = v1; r2 = add(r2, r3) }
{ vmem(r2+#0) = v2 }
{ vmem(r2+#1) = v3; r2 = add(r2, r3) }
{ vmem(r2+#0) = v4 }
{ vmem(r2+#1) = v5; r2 = add(r2, r3) }
{ vmem(r2+#0) = v6 }
{ vmem(r2+#1) = v7; r2 = add(r2, r3) }
{ vmem(r2+#0) = v8 }
{ vmem(r2+#1) = v9; r2 = add(r2, r3) }
{ vmem(r2+#0) = v10 }
{ vmem(r2+#1) = v11; r2 = add(r2, r3) }
{ vmem(r2+#0) = v12 }
{ vmem(r2+#1) = v13; r2 = add(r2, r3) }
{ vmem(r2+#0) = v14 }
{ vmem(r2+#1) = v15; jumpr r31 }
    .size q4_hvx_gdn_gemm_8x64_f32_v81, .-q4_hvx_gdn_gemm_8x64_f32_v81

/* =========================================================================
 * Arm 12 (GDN_PAIR dual-vector rank-8 state update):
 * void q4_hvx_gdn_rank8_update_f32_v81(float *S_col_128b,
 *                                      const float *K_8x128_128b,
 *                                      const float *V_8x64_128b,
 *                                      float decay)
 *   Computes S_col[r, 0..63] = decay * S_col[r, 0..63]
 *                            + sum_{j=0..7} K[j, r] * V[j, 0..63]
 *   for r=0..127 (all row strides 512 B = 128 FP32). Cuts S R+W passes 8x
 *   (32 -> 4) for BT=32 WY prefill. Pure .sf rounding (0-ULP C-exact, 0 live
 *   qf32 across endloop0, 0 scalar VTCM reads, 0 stack frame, 0 spills).
 * ========================================================================= */
.macro GDN_R8_MID va, vb, m0, m1, pm0, pm1, rx_next, has_ld
{
    \m0\().qf32 = vmpy(\va\().sf, v18.sf)
    \pm1\().sf = \pm1\().qf32
    v16.qf32 = vadd(v16.sf, \pm0\().sf)
}
{
    \m1\().qf32 = vmpy(\vb\().sf, v18.sf)
    v16.sf = v16.qf32
    v17.qf32 = vadd(v17.sf, \pm1\().sf)
}
{
    v18 = vsplat(r11)
    \m0\().sf = \m0\().qf32
    v17.sf = v17.qf32
.if \has_ld
    r11 = memw(\rx_next++#4)
.endif
}
.endm

    .p2align 4
    .globl q4_hvx_gdn_rank8_update_f32_v81
    .type  q4_hvx_gdn_rank8_update_f32_v81, @function
q4_hvx_gdn_rank8_update_f32_v81:
{ v0 = vmem(r2+#0); r4 = add(r1, #512) }
{ v1 = vmem(r2+#1); r2 = add(r2, #512) }
{ v2 = vmem(r2+#0); r5 = add(r4, #512) }
{ v3 = vmem(r2+#1); r2 = add(r2, #512) }
{ v4 = vmem(r2+#0); r6 = add(r5, #512) }
{ v5 = vmem(r2+#1); r2 = add(r2, #512) }
{ v6 = vmem(r2+#0); r7 = add(r6, #512) }
{ v7 = vmem(r2+#1); r2 = add(r2, #512) }
{ v8 = vmem(r2+#0); r8 = add(r7, #512) }
{ v9 = vmem(r2+#1); r2 = add(r2, #512) }
{ v10 = vmem(r2+#0); r9 = add(r8, #512) }
{ v11 = vmem(r2+#1); r2 = add(r2, #512) }
{ v12 = vmem(r2+#0); r10 = add(r9, #512) }
{ v13 = vmem(r2+#1); r2 = add(r2, #512) }
{ v14 = vmem(r2+#0); v25 = vsplat(r3) }
{
    v15 = vmem(r2+#1)
    r2 = r0
    loop0(.Lgdn_r8_loop, #128)
}
    .falign
.Lgdn_r8_loop:
{
    v16 = vmem(r0+#0)
}
{
    v17 = vmem(r0+#1)
    r0 = add(r0, #512)
    v16.qf32 = vmpy(v16.sf, v25.sf)
    r11 = memw(r1++#4)
}
{
    v17.qf32 = vmpy(v17.sf, v25.sf)
    v16.sf = v16.qf32
}
{
    v18 = vsplat(r11)
    v17.sf = v17.qf32
    r11 = memw(r4++#4)
}
{
    v20.qf32 = vmpy(v0.sf, v18.sf)
}
{
    v21.qf32 = vmpy(v1.sf, v18.sf)
}
{
    v18 = vsplat(r11)
    v20.sf = v20.qf32
    r11 = memw(r5++#4)
}
    GDN_R8_MID v2,  v3,  v22, v23, v20, v21, r6,  1
    GDN_R8_MID v4,  v5,  v20, v21, v22, v23, r7,  1
    GDN_R8_MID v6,  v7,  v22, v23, v20, v21, r8,  1
    GDN_R8_MID v8,  v9,  v20, v21, v22, v23, r9,  1
    GDN_R8_MID v10, v11, v22, v23, v20, v21, r10, 1
    GDN_R8_MID v12, v13, v20, v21, v22, v23, r10, 0
{
    v22.qf32 = vmpy(v14.sf, v18.sf)
    v21.sf = v21.qf32
    v16.qf32 = vadd(v16.sf, v20.sf)
}
{
    v23.qf32 = vmpy(v15.sf, v18.sf)
    v16.sf = v16.qf32
    v17.qf32 = vadd(v17.sf, v21.sf)
}
{
    v22.sf = v22.qf32
    v17.sf = v17.qf32
}
{
    v23.sf = v23.qf32
    v16.qf32 = vadd(v16.sf, v22.sf)
}
{
    v16.sf = v16.qf32
    v17.qf32 = vadd(v17.sf, v23.sf)
}
{
    v17.sf = v17.qf32
    vmem(r2+#0) = v16
}
{
    vmem(r2+#1) = v17
    r2 = add(r2, #512)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_gdn_rank8_update_f32_v81, .-q4_hvx_gdn_rank8_update_f32_v81
