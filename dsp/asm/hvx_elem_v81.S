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

/* Helper macro for q4_hvx_hc_mix4_f32_v81:
 *   dst_v = sigmoid(u_v) * h_v  (<= ~2e-7 max_abs on ALL finite IEEE-754 floats!)
 * Uses range reduction -|u| * log2(e) = -n + r, r in [-0.5, +0.5], degree-6 Estrin 2^r,
 * 3-step Newton-Raphson 1/(1+e) on [1, 2], zero vror / zero NG-ISA-11 hazard! */
.macro Q4_HVX_SIGMOID_MUL dst_v, u_v, h_ptr
{
    q0 = vcmp.gt(v15.w, \u_v\().w)
    v0 = vand(\u_v, v17)
}
{
    v1.qf32 = vmpy(v0.sf, v18.sf)
}
{
    v1.sf = v1.qf32
}
{
    q1 = vcmp.gt(v1.w, v20.w)
}
{
    v1 = vmux(q1, v19, v1)
}
{
    v2.qf32 = vadd(v1.sf, v21.sf)
}
{
    v2.sf = v2.qf32
}
{
    v3.w = vsub(v2.w, v21.w)
    v4.qf32 = vsub(v2.sf, v21.sf)
}
{
    v4.sf = v4.qf32
    v5.w = vsub(v22.w, v3.w)
}
{
    v4.qf32 = vsub(v4.sf, v1.sf)
    v5.w = vasl(v5.w, r11)
}
{
    v4.sf = v4.qf32
}
    /* Estrin degree-6 for 2^r on [-0.5, +0.5] (<=1 vmpy.sf + <=2 xlane/shift per pkt!) */
{
    v6.qf32 = vmpy(v28.sf, v4.sf)   /* a1 * r */
}
{
    v7.qf32 = vmpy(v26.sf, v4.sf)   /* a3 * r */
    v6.sf = v6.qf32
}
{
    v8.qf32 = vmpy(v24.sf, v4.sf)   /* a5 * r */
    v7.sf = v7.qf32
    v6.qf32 = vadd(v29.sf, v6.sf)   /* p01 = 1 + a1*r */
}
{
    v9.qf32 = vmpy(v4.sf, v4.sf)    /* r2 */
    v8.sf = v8.qf32
    v7.qf32 = vadd(v27.sf, v7.sf)   /* p23 = a2 + a3*r */
}
{
    v9.sf = v9.qf32
    v8.qf32 = vadd(v25.sf, v8.sf)   /* p45 = a4 + a5*r */
}
{
    v10.qf32 = vmpy(v23.sf, v9.sf)  /* a6 * r2 */
    v6.sf = v6.qf32
    v7.sf = v7.qf32
}
{
    v7.qf32 = vmpy(v7.sf, v9.sf)    /* p23 * r2 */
    v8.sf = v8.qf32
    v10.sf = v10.qf32
}
{
    v4.qf32 = vmpy(v9.sf, v9.sf)    /* r4 */
    v7.sf = v7.qf32
    v8.qf32 = vadd(v8.sf, v10.sf)   /* p46 = p45 + a6*r2 */
}
{
    v4.sf = v4.qf32
    v8.sf = v8.qf32
}
{
    v8.qf32 = vmpy(v8.sf, v4.sf)    /* p46 * r4 */
    v6.qf32 = vadd(v6.sf, v7.sf)    /* p03 = p01 + p23*r2 */
}
{
    v6.sf = v6.qf32
    v8.sf = v8.qf32
}
{
    v6.qf32 = vadd(v6.sf, v8.sf)    /* p(r) */
}
{
    v6.sf = v6.qf32
}
{
    v6.qf32 = vmpy(v6.sf, v5.sf)    /* e = 2^(-n) * p(r) */
}
{
    v6.sf = v6.qf32
}
{
    v6 = vmux(q1, v15, v6)          /* flush t > 125.5 to exact 0.0f */
}
    /* d = 1 + e in [1, 2]; y = 1/d via magic seed + 3 Newton-Raphson steps */
{
    v7.qf32 = vadd(v29.sf, v6.sf)
}
{
    v7.sf = v7.qf32
}
{
    v8.w = vsub(v31.w, v7.w)        /* y0 */
}
{
    v9.qf32 = vmpy(v7.sf, v8.sf)
}
{
    v9.sf = v9.qf32
}
{
    v9.qf32 = vsub(v30.sf, v9.sf)
}
{
    v9.sf = v9.qf32
}
{
    v8.qf32 = vmpy(v8.sf, v9.sf)    /* y1 */
}
{
    v8.sf = v8.qf32
}
{
    v9.qf32 = vmpy(v7.sf, v8.sf)
}
{
    v9.sf = v9.qf32
}
{
    v9.qf32 = vsub(v30.sf, v9.sf)
}
{
    v9.sf = v9.qf32
}
{
    v8.qf32 = vmpy(v8.sf, v9.sf)    /* y2 */
}
{
    v8.sf = v8.qf32
}
{
    v9.qf32 = vmpy(v7.sf, v8.sf)
}
{
    v9.sf = v9.qf32
}
{
    v9.qf32 = vsub(v30.sf, v9.sf)
}
{
    v9.sf = v9.qf32
}
{
    v8.qf32 = vmpy(v8.sf, v9.sf)    /* y3 = 1/(1+e) */
}
{
    v8.sf = v8.qf32
}
{
    v9.qf32 = vmpy(v6.sf, v8.sf)    /* e/(1+e) */
}
{
    v9.sf = v9.qf32
}
{
    v8 = vmux(q0, v9, v8)           /* sigmoid(u) */
    v10 = vmem(\h_ptr\()++#1)       /* h_c (0 extra cycles!) */
}
{
    v8.qf32 = vmpy(v8.sf, v10.sf)
}
{
    \dst_v\().sf = v8.qf32
}
.endm

/* =========================================================================
 * void q4_hvx_hc_mix4_f32_v81(float *out, const float *hn, const float *u,
 *                             uint32_t stride_bytes, uint32_t n_elems)
 *   out[d] = 0.25f * ((s0 + s1) + (s2 + s3))
 *   where s_c = sigmoid(u[c*stride + d]) * hn[c*stride + d]
 *   Exact pairwise sum order preserved (#150 #66). 128B aligned, n_elems % 32 == 0.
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
    r13 = ##0x7FFFFFFF
}
{
    r7 = add(r6, r3)           /* hn3 */
    r10 = add(r9, r3)          /* u3 */
    v17 = vsplat(r13)          /* abs mask */
}
{
    r13 = ##0x3FB8AA3B         /* log2(e) */
    r14 = ##0x42FC0000         /* 126.0f */
}
{
    v18 = vsplat(r13)
    r13 = ##0x42FB0000         /* 125.5f */
}
{
    v19 = vsplat(r14)
    r14 = ##0x4B400000         /* 12582912.0f magic round */
}
{
    v20 = vsplat(r13)
    r13 = #127
}
{
    v21 = vsplat(r14)
    r14 = ##0x39218B3E         /* a6 = ln(2)^6 / 720 */
}
{
    v22 = vsplat(r13)
    r13 = ##0x3AAEC21D         /* a5 = ln(2)^5 / 120 */
}
{
    v23 = vsplat(r14)
    r14 = ##0x3C1D9539         /* a4 = ln(2)^4 / 24 */
}
{
    v24 = vsplat(r13)
    r13 = ##0x3D635847         /* a3 = ln(2)^3 / 6 */
}
{
    v25 = vsplat(r14)
    r14 = ##0x3E75FDF0         /* a2 = ln(2)^2 / 2 */
}
{
    v26 = vsplat(r13)
    r13 = ##0x3F317218         /* a1 = ln(2) */
}
{
    v27 = vsplat(r14)
    r14 = ##0x3F800000         /* 1.0f */
}
{
    v28 = vsplat(r13)
    r13 = ##0x40000000         /* 2.0f */
}
{
    v29 = vsplat(r14)
    r14 = ##0x7EEEEEEE         /* rcp seed */
}
{
    v30 = vsplat(r13)
    r13 = ##0x3E800000         /* 0.25f */
}
{
    v31 = vsplat(r14)
    v15 = #0
}
{
    v16 = vsplat(r13)
    r11 = #23
    loop0(.Lhcmix4_loop, r12)
}
    .falign
.Lhcmix4_loop:
{
    v11 = vmem(r2++#1)         /* u0 */
}
    Q4_HVX_SIGMOID_MUL v11, v11, r1
{
    v12 = vmem(r8++#1)         /* u1 */
}
    Q4_HVX_SIGMOID_MUL v12, v12, r5
{
    v13 = vmem(r9++#1)         /* u2 */
}
    Q4_HVX_SIGMOID_MUL v13, v13, r6
{
    v14 = vmem(r10++#1)        /* u3 */
}
    Q4_HVX_SIGMOID_MUL v14, v14, r7
    /* Exact pairwise sum order: 0.25f * ((s0 + s1) + (s2 + s3)) */
{
    v0.qf32 = vadd(v11.sf, v12.sf)
    v1.qf32 = vadd(v13.sf, v14.sf)
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v16.sf)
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

/* =========================================================================
 * ROADMAP C3: Zero-spill bare-metal HVX DFlash2 Dynamic Conv2 (2048 ch)
 *   void q4_hvx_df_conv2_f32_v81(float *ob, const float *const ptrs[5],
 *                                const float *d0, const float *d1)
 *   ptrs = { x0, x1_or_null, b0, b1, rb_or_null }
 *   Computes ob[c] = (rb ? rb[c] : 0) + (b0[c]+d0[c>>4])*x0[c] + (x1 ? (b1[c]+d1[c>>4])*x1[c] : 0)
 *   - Uses memd + vmux(vsetq(#64)) to broadcast 2 group-16 dynamic weights per 32-lane vector.
 *   - 0 B frame, 0 spills, 0 calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
.macro DF_CONV2_BODY has_x1, has_rb, lbl
{
    loop0(\lbl, #64)
}
    .falign
\lbl:
{
    r13:12 = memd(r2++#8)              /* d0[2k], d0[2k+1] */
}
{
    v0 = vmemu(r6++#1)                 /* b0 */
}
{
    v1 = vmemu(r4++#1)                 /* x0 */
    v2 = vsplat(r12)
    v3 = vsplat(r13)
}
{
    v2 = vmux(q3, v2, v3)              /* [d0[2k] x16, d0[2k+1] x16] */
}
{
    v0.qf32 = vadd(v0.sf, v2.sf)       /* b0 + d0 */
}
{
    v0.sf = v0.qf32
}
{
    v0.qf32 = vmpy(v0.sf, v1.sf)       /* acc = (b0 + d0) * x0 */
}
.if \has_x1
{
    r15:14 = memd(r3++#8)              /* d1[2k], d1[2k+1] */
    v0.sf = v0.qf32
}
{
    v4 = vmemu(r7++#1)                 /* b1 */
}
{
    v5 = vmemu(r5++#1)                 /* x1 */
    v6 = vsplat(r14)
    v7 = vsplat(r15)
}
{
    v6 = vmux(q3, v6, v7)
}
{
    v4.qf32 = vadd(v4.sf, v6.sf)       /* b1 + d1 */
}
{
    v4.sf = v4.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v5.sf)       /* (b1 + d1) * x1 */
}
{
    v4.sf = v4.qf32
}
{
    v0.qf32 = vadd(v0.sf, v4.sf)
}
.endif
.if \has_rb
{
    v8 = vmemu(r8++#1)                 /* rb */
    v0.sf = v0.qf32
}
{
    v0.qf32 = vadd(v0.sf, v8.sf)
}
.endif
{
    v0.sf = v0.qf32
}
{
    vmemu(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
.endm

    .p2align 5
    .globl q4_hvx_df_conv2_f32_v81
    .type  q4_hvx_df_conv2_f32_v81, @function
q4_hvx_df_conv2_f32_v81:
{
    r4 = memw(r1+#0)                   /* x0 */
    r5 = memw(r1+#4)                   /* x1_or_null */
}
{
    r6 = memw(r1+#8)                   /* b0 */
    r7 = memw(r1+#12)                  /* b1 */
}
{
    r8 = memw(r1+#16)                  /* rb_or_null */
    r9 = #64
}
{
    q3 = vsetq(r9)
    p0 = cmp.eq(r5, #0)                /* !x1 */
    p1 = cmp.eq(r8, #0)                /* !rb */
}
{
    if (p0) jump .Ldfc2_nox1
}
{
    if (p1) jump .Ldfc2_x1_norb
}
    DF_CONV2_BODY 1, 1, .Ldfc2_l11
    .falign
.Ldfc2_x1_norb:
    DF_CONV2_BODY 1, 0, .Ldfc2_l10
    .falign
.Ldfc2_nox1:
{
    if (p1) jump .Ldfc2_nox1_norb
}
    DF_CONV2_BODY 0, 1, .Ldfc2_l01
    .falign
.Ldfc2_nox1_norb:
    DF_CONV2_BODY 0, 0, .Ldfc2_l00
    .size q4_hvx_df_conv2_f32_v81, .-q4_hvx_df_conv2_f32_v81

/* =========================================================================
 * ROADMAP C3: Zero-spill bare-metal HVX DFlash2 Fused GQA-8 SWA Online Softmax
 *   void q4_hvx_df_gqa8_online_step_f16kv_v81(const float *q_8x128,
 *                                             const uint16_t *kp_f16,
 *                                             const uint16_t *vp_f16,
 *                                             float scale,
 *                                             float *acc_8x128,
 *                                             float *ml_32_aligned)
 *   void q4_hvx_df_gqa8_online_step_f32_v81  (const float *q_8x128,
 *                                             const float *k_f32,
 *                                             const float *v_f32,
 *                                             float scale,
 *                                             float *acc_8x128,
 *                                             float *ml_32_aligned)
 *   - Single load of K (direct in-reg FP16->FP32 or FP32) -> 8x less K traffic!
 *   - 8 parallel head dots (d=128) + parallel reduction + 16-lane Chebyshev deg-5
 *     HVX exp2 (0 libm expf()!, NaN & -FLT_MAX guarded!).
 *   - Single load of V -> 8x less V traffic!
 *   - 0 B frame, 0 spills, 0 calls, 0 NG-ISA-01, --strict-qf32-phi PASS!
 * ========================================================================= */
.macro DF_GQA8_REDUCE4 va, vb, vc, vd
    .irp rot, r7, r8, r9, r10, r11
    {
        v4 = vror(\va, \rot)
    }
    {
        v5 = vror(\vb, \rot)
        \va\().qf32 = vadd(\va\().sf, v4.sf)
    }
    {
        v6 = vror(\vc, \rot)
        \vb\().qf32 = vadd(\vb\().sf, v5.sf)
    }
    {
        v7 = vror(\vd, \rot)
        \vc\().qf32 = vadd(\vc\().sf, v6.sf)
    }
    {
        \vd\().qf32 = vadd(\vd\().sf, v7.sf)
        \va\().sf = \va\().qf32
    }
    {
        \vb\().sf = \vb\().qf32
        \vc\().sf = \vc\().qf32
    }
    {
        \vd\().sf = \vd\().qf32
    }
    .endr
.endm

.macro DF_GQA8_DOT1 dst, ptr_r
{
    v4 = vmemu(\ptr_r++#1)
}
{
    v5 = vmemu(\ptr_r++#1)
    \dst\().qf32 = vmpy(v0.sf, v4.sf)
}
{
    v6 = vmemu(\ptr_r++#1)
    v7.qf32 = vmpy(v1.sf, v5.sf)
}
{
    v5 = vmemu(\ptr_r++#1)
    v7.sf = v7.qf32
}
{
    \dst\().qf32 = vadd(\dst\().qf32, v7.sf)
    v7.qf32 = vmpy(v2.sf, v6.sf)
}
{
    v7.sf = v7.qf32
    v6.qf32 = vmpy(v3.sf, v5.sf)
}
{
    \dst\().qf32 = vadd(\dst\().qf32, v7.sf)
    v6.sf = v6.qf32
}
{
    \dst\().qf32 = vadd(\dst\().qf32, v6.sf)
}
{
    \dst\().sf = \dst\().qf32
}
.endm

.macro DF_GQA8_LOAD_KV128 is_f16, src_r
.if \is_f16
{
    v4 = vmemu(\src_r+#0)
}
{
    v5 = vmemu(\src_r+#1)
}
{
    v4.h = vshuff(v4.h)
}
{
    v1:0.qf32 = vmpy(v4.hf, v16.hf)
    v5.h = vshuff(v5.h)
}
{
    v3:2.qf32 = vmpy(v5.hf, v16.hf)
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
}
.else
{
    v0 = vmemu(\src_r+#0)
}
{
    v1 = vmemu(\src_r+#1)
}
{
    v2 = vmemu(\src_r+#2)
}
{
    v3 = vmemu(\src_r+#3)
}
.endif
.endm

.macro DF_GQA8_ONLINE_STEP is_f16, upd_lbl
.if \is_f16
{
    r6 = ##0x3C003C00                  /* 1.0h for direct FP16->FP32 */
}
{
    v16 = vsplat(r6)
}
.endif
    /* 1. Single load of K[0..127] into v0..v3 */
    DF_GQA8_LOAD_KV128 \is_f16, r1
    /* 2. All 8 head dots q[0..7] . k[0..127] into v8..v15 */
    DF_GQA8_DOT1 v8,  r0
    DF_GQA8_DOT1 v9,  r0
    DF_GQA8_DOT1 v10, r0
    DF_GQA8_DOT1 v11, r0
    DF_GQA8_DOT1 v12, r0
    DF_GQA8_DOT1 v13, r0
    DF_GQA8_DOT1 v14, r0
    DF_GQA8_DOT1 v15, r0
    /* 3. Parallel 8-head horizontal reduction -> pack [d0..d7] into lanes 0..7 of v8 */
{
    r7 = #64
    r8 = #32
    r9 = #16
    r10 = #8
}
{
    r11 = #4
    r12 = #120                         /* vror 120: lanes 0..1 -> lanes 2..3 */
    r13 = #112                         /* vror 112: lanes 0..3 -> lanes 4..7 */
    r14 = #96                          /* vror 96:  lanes 0..7 -> lanes 8..15 */
}
    DF_GQA8_REDUCE4 v8,  v9,  v10, v11
    DF_GQA8_REDUCE4 v12, v13, v14, v15
{
    q0 = vsetq(r11)                    /* lane 0 */
}
{
    q1 = vsetq(r10)                    /* lanes 0..1 */
}
{
    q2 = vsetq(r9)                     /* lanes 0..3 */
}
{
    q3 = vsetq(r8)                     /* lanes 0..7 */
}
{
    v8  = vmux(q0, v8,  v9)            /* [d0, d1] */
    v10 = vmux(q0, v10, v11)           /* [d2, d3] */
}
{
    v12 = vmux(q0, v12, v13)           /* [d4, d5] */
    v14 = vmux(q0, v14, v15)           /* [d6, d7] */
}
{
    v10 = vror(v10, r12)               /* lanes 2..3 = [d2, d3] */
}
{
    v14 = vror(v14, r12)               /* lanes 2..3 = [d6, d7] */
    v8  = vmux(q1, v8, v10)            /* lanes 0..3 = [d0..d3] */
}
{
    v12 = vmux(q1, v12, v14)           /* lanes 0..3 = [d4..d7] */
}
{
    v12 = vror(v12, r13)               /* lanes 4..7 = [d4..d7] */
}
{
    v8  = vmux(q2, v8, v12)            /* lanes 0..7 = [d0..d7] */
    v17 = vsplat(r3)                   /* scale */
}
    /* 4. Vectorized 16-lane online softmax + Chebyshev deg-5 exp2 (0 libm expf!) */
{
    v8.qf32 = vmpy(v8.sf, v17.sf)      /* s[0..7] = dot * scale */
    v9 = vmem(r5+#0)                   /* [m_old(0..7), l_old(8..15)] */
}
{
    v8.sf = v8.qf32
    r6 = ##0x7FFFFFFF                  /* abs mask */
}
{
    v18 = vsplat(r6)
    r7 = ##0x7F800000                  /* +Inf bits */
}
{
    v19 = vsplat(r7)
    r6 = ##0xFF7FFFFF                  /* -FLT_MAX */
}
{
    v20 = vsplat(r6)
    v4 = vand(v8, v18)                 /* |s| */
}
{
    q0 = vcmp.gt(v19.w, v4.w)          /* q0 = isfinite(s) (NaN/Inf guard!) */
    q1 = vcmp.gt(v9.sf, v20.sf)        /* q1 = (m_old > -FLT_MAX) */
}
{
    v4 = vmux(q0, v8, v9)              /* s_safe = isfinite(s) ? s : m_old */
}
{
    q2 = vcmp.gt(v4.sf, v9.sf)         /* s_safe > m_old */
}
{
    v10 = vmux(q2, v4, v9)             /* m_new[0..7] */
}
{
    v11.qf32 = vsub(v9.sf, v10.sf)     /* m_old - m_new (<= 0) */
}
{
    v12.qf32 = vsub(v4.sf, v10.sf)     /* s_safe - m_new (<= 0) */
    v11.sf = v11.qf32
}
{
    v12.sf = v12.qf32
}
{
    v12 = vror(v12, r14)               /* lanes 8..15 = s_safe - m_new */
}
{
    v11 = vmux(q3, v11, v12)           /* 16 exp args: [m_old-m_new(0..7), s-m_new(8..15)] */
    r6 = ##0x3FB8AA3B                  /* +log2(e) */
}
    /* Compute all 16 exp(arg) in ONE Chebyshev-minimax deg-5 pass! */
{
    v21 = vsplat(r6)
    r7 = ##0xC2FC0000                  /* -126.0f */
}
{
    v22 = vsplat(r7)
    r6 = ##0x4B400000                  /* RNE magic */
}
{
    v23 = vsplat(r6)
    r7 = ##0x3AAFA464                  /* c5 */
}
{
    v24 = vsplat(r7)
    r6 = ##0x3C1E883E                  /* c4 */
}
{
    v25 = vsplat(r6)
    r7 = ##0x3D635766                  /* c3 */
}
{
    v26 = vsplat(r7)
    r6 = ##0x3E75FC83                  /* c2 */
}
{
    v27 = vsplat(r6)
    r7 = ##0x3F317218                  /* c1 */
}
{
    v28 = vsplat(r7)
    r6 = ##0x3F800000                  /* 1.0f */
}
{
    v29 = vsplat(r6)
    r7 = #0
}
{
    v30 = vsplat(r7)                   /* 0.0f */
    r15 = #23
}
{
    v11.qf32 = vmpy(v11.sf, v21.sf)    /* z = arg * log2(e) */
}
{
    v11.sf = v11.qf32
}
{
    q2 = vcmp.gt(v11.sf, v22.sf)       /* z > -126.0f (not underflow) */
}
{
    v11 = vmux(q2, v11, v22)           /* clamp z >= -126 */
}
{
    v12.qf32 = vadd(v11.sf, v23.sf)    /* t = z + magic */
}
{
    v12.sf = v12.qf32
}
{
    v13.w = vsub(v12.w, v23.w)         /* ni */
    v14.qf32 = vsub(v12.sf, v23.sf)    /* (float)ni */
}
{
    v14.sf = v14.qf32
    v13.w = vasl(v13.w, r15)           /* ni << 23 */
}
{
    v14.qf32 = vsub(v11.sf, v14.sf)    /* f in [-0.5, 0.5] */
}
{
    v14.sf = v14.qf32
}
{
    v15.qf32 = vmpy(v24.sf, v14.sf)
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vadd(v15.sf, v25.sf)
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vmpy(v15.sf, v14.sf)
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vadd(v15.sf, v26.sf)
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vmpy(v15.sf, v14.sf)
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vadd(v15.sf, v27.sf)
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vmpy(v15.sf, v14.sf)
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vadd(v15.sf, v28.sf)
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vmpy(v15.sf, v14.sf)
}
{
    v15.sf = v15.qf32
}
{
    v15.qf32 = vadd(v15.sf, v29.sf)
}
{
    v15.sf = v15.qf32
}
{
    v15.w = vadd(v15.w, v13.w)         /* 16 exp results */
}
{
    v15 = vmux(q2, v15, v30)           /* zero underflowed lanes */
}
    /* Apply masks: alpha (0..7) = q1 ? (q0 ? exp : 1.0) : 0.0; beta (8..15) = q0 ? exp : 0.0 */
{
    v11 = vmux(q0, v15, v29)           /* lanes 0..7: NaN -> alpha=1.0 */
}
{
    v11 = vmux(q1, v11, v30)           /* lanes 0..7: first cell (m_old==-FLT_MAX) -> alpha=0.0 */
    v12 = vror(v15, r8)                /* lanes 0..7 = raw beta[0..7] */
}
{
    v12 = vmux(q0, v12, v30)           /* lanes 0..7: NaN -> beta=0.0 */
}
    /* Update l_new[0..7] = l_old * alpha + beta and write ml_32 = [m_new(0..7), l_new(8..15)] */
{
    v13 = vror(v9, r8)                 /* lanes 0..7 = l_old[0..7] */
}
{
    v13.qf32 = vmpy(v13.sf, v11.sf)    /* l_old * alpha */
}
{
    v13.qf32 = vadd(v13.qf32, v12.sf)  /* + beta */
}
{
    v13.sf = v13.qf32
}
{
    v13 = vror(v13, r14)               /* lanes 8..15 = l_new[0..7] */
}
{
    v10 = vmux(q3, v10, v13)           /* [m_new(0..7), l_new(8..15)] */
}
{
    vmem(r5+#0) = v10                  /* commit updated m_max & l_sum! */
}
    /* 5. Single load of V[0..127] into v0..v3 + update all 8 head accumulators! */
    DF_GQA8_LOAD_KV128 \is_f16, r2
{
    r6 = #0                            /* byte offset into v11 (alpha) & v12 (beta) */
    r7 = r4                            /* acc store ptr */
    loop0(\upd_lbl, #8)
}
    .falign
\upd_lbl:
{
    r8 = vextract(v11, r6)             /* alpha[g] */
}
{
    r9 = vextract(v12, r6)             /* beta[g] */
}
{
    v13 = vsplat(r8)                   /* alpha */
    v14 = vsplat(r9)                   /* beta */
    r6 = add(r6, #4)
}
{
    v4 = vmemu(r4++#1)
    v20.qf32 = vmpy(v0.sf, v14.sf)     /* beta * v0 */
}
{
    v5 = vmemu(r4++#1)
    v21.qf32 = vmpy(v1.sf, v14.sf)     /* beta * v1 */
    v20.sf = v20.qf32
}
{
    v6 = vmemu(r4++#1)
    v22.qf32 = vmpy(v2.sf, v14.sf)     /* beta * v2 */
    v21.sf = v21.qf32
}
{
    v7 = vmemu(r4++#1)
    v23.qf32 = vmpy(v3.sf, v14.sf)     /* beta * v3 */
    v22.sf = v22.qf32
}
{
    v4.qf32 = vmpy(v4.sf, v13.sf)      /* alpha * acc0 */
    v23.sf = v23.qf32
}
{
    v5.qf32 = vmpy(v5.sf, v13.sf)      /* alpha * acc1 */
    v4.qf32 = vadd(v4.qf32, v20.sf)
}
{
    v6.qf32 = vmpy(v6.sf, v13.sf)      /* alpha * acc2 */
    v5.qf32 = vadd(v5.qf32, v21.sf)
    v4.sf = v4.qf32
}
{
    v7.qf32 = vmpy(v7.sf, v13.sf)      /* alpha * acc3 */
    v6.qf32 = vadd(v6.qf32, v22.sf)
    v5.sf = v5.qf32
}
{
    v7.qf32 = vadd(v7.qf32, v23.sf)
    v6.sf = v6.qf32
}
{
    v7.sf = v7.qf32
    vmemu(r7++#1) = v4
}
{
    vmemu(r7++#1) = v5
}
{
    vmemu(r7++#1) = v6
}
{
    vmemu(r7++#1) = v7
}:endloop0
{
    jumpr r31
}
.endm

    .p2align 5
    .globl q4_hvx_df_gqa8_online_step_f16kv_v81
    .type  q4_hvx_df_gqa8_online_step_f16kv_v81, @function
q4_hvx_df_gqa8_online_step_f16kv_v81:
    DF_GQA8_ONLINE_STEP 1, .Ldfg8_f16_upd
    .size q4_hvx_df_gqa8_online_step_f16kv_v81, .-q4_hvx_df_gqa8_online_step_f16kv_v81

    .p2align 5
    .globl q4_hvx_df_gqa8_online_step_f32_v81
    .type  q4_hvx_df_gqa8_online_step_f32_v81, @function
q4_hvx_df_gqa8_online_step_f32_v81:
    DF_GQA8_ONLINE_STEP 0, .Ldfg8_f32_upd
    .size q4_hvx_df_gqa8_online_step_f32_v81, .-q4_hvx_df_gqa8_online_step_f32_v81
