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
 *   B5/C1 software-pipelined 6-packet/row loop (down from 10 pkts/row):
 *   NG-ISA-11-safe resident .qf32 accumulators normalized once after :endloop0.
 *   0 stack frame, 0 spills, 0 banned IEEE ops. S and kv MUST be 128B aligned.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gdn_kv_f32_v81
    .type  q4_hvx_gdn_kv_f32_v81, @function
q4_hvx_gdn_kv_f32_v81:
{
    v0 = #0
    v1 = #0
    v4 = vmem(r0++#1)          /* row 0 S[0, 0..31] */
    r3 = memw(r1++#4)          /* k[0] */
}
{
    v2 = #0
    v3 = #0
    v5 = vmem(r0++#1)          /* row 0 S[0, 32..63] */
}
{
    v11 = #0                   /* carry-in 0.0f for iter 0 P1/P2 v15/v16 */
    v12 = #0
    v6 = vmem(r0++#1)          /* row 0 S[0, 64..95] */
    v8 = vsplat(r3)            /* k[0] */
}
{
    v7 = vmem(r0++#1)          /* row 0 S[0, 96..127] */
    loop0(.Lgdn_kv_loop, #127)
}
    .falign
.Lgdn_kv_loop:
{
    v9.qf32  = vmpy(v4.sf, v8.sf)
    v15.sf   = v11.qf32
    v4 = vmem(r0++#1)          /* next S[r+1, 0..31] */
    r3 = memw(r1++#4)          /* next k[r+1] */
}
{
    v10.qf32 = vmpy(v5.sf, v8.sf)
    v16.sf   = v12.qf32
    v5 = vmem(r0++#1)          /* next S[r+1, 32..63] */
}
{
    v11.qf32 = vmpy(v6.sf, v8.sf)
    v13.sf   = v9.qf32
    v6 = vmem(r0++#1)          /* next S[r+1, 64..95] */
}
{
    v12.qf32 = vmpy(v7.sf, v8.sf)
    v14.sf   = v10.qf32
    v7 = vmem(r0++#1)          /* next S[r+1, 96..127] */
}
{
    v0.qf32  = vadd(v0.qf32, v13.sf)
    v1.qf32  = vadd(v1.qf32, v14.sf)
    v8 = vsplat(r3)            /* next k[r+1] */
}
{
    v2.qf32  = vadd(v2.qf32, v15.sf)
    v3.qf32  = vadd(v3.qf32, v16.sf)
}:endloop0
    /* Epilogue: finish row 126 v11/v12 and compute row 127 */
{
    v9.qf32  = vmpy(v4.sf, v8.sf)
    v15.sf   = v11.qf32
}
{
    v10.qf32 = vmpy(v5.sf, v8.sf)
    v16.sf   = v12.qf32
}
{
    v11.qf32 = vmpy(v6.sf, v8.sf)
    v13.sf   = v9.qf32
}
{
    v12.qf32 = vmpy(v7.sf, v8.sf)
    v14.sf   = v10.qf32
}
{
    v0.qf32  = vadd(v0.qf32, v13.sf)
    v1.qf32  = vadd(v1.qf32, v14.sf)
}
{
    v2.qf32  = vadd(v2.qf32, v15.sf)
    v3.qf32  = vadd(v3.qf32, v16.sf)
}
{
    v15.sf   = v11.qf32
    v16.sf   = v12.qf32
}
{
    v2.qf32  = vadd(v2.qf32, v15.sf)
    v3.qf32  = vadd(v3.qf32, v16.sf)
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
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
 *   Pass 2 of Gated DeltaNet recurrence (EXACT FP32 state #113):
 *     sv = g * S[r, c] + k[r] * delta[c]; S[r, c] = sv; o_acc[c] += sv * q[r]
 *   B5/C1 optimized:
 *     - q != NULL: 15-packet/row loop (down from 21 pkts/row) using mixed
 *       vadd(qf32, sf) + resident .qf32 o_acc (normalized once after :endloop0).
 *     - q == NULL (replay commit): dedicated 10-packet/row loop (2.1x faster!).
 *   All conditional branches are placed outside .qf32 liveness (--strict-qf32-phi safe).
 *   0 stack frame, 0 spills, 0 banned IEEE ops.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gdn_state_step_f32_v81
    .type  q4_hvx_gdn_state_step_f32_v81, @function
q4_hvx_gdn_state_step_f32_v81:
{
    r8 = r0                    /* S write cursor */
    p2 = cmp.eq(r1, #0)        /* q == NULL */
    p3 = cmp.eq(r5, #0)        /* o_out == NULL */
    v12 = vmem(r3+#0)          /* delta[0..31] */
}
{
    v13 = vmem(r3+#1)          /* delta[32..63] */
    v16 = vsplat(r4)           /* g */
    p2 = or(p2, p3)            /* skip o_acc if q==NULL or o_out==NULL! */
}
{
    if (p2) jump:nt .Lgdn_step_noq
    v14 = vmem(r3+#2)          /* delta[64..95] */
    v0 = #0
    v1 = #0
}
{
    v15 = vmem(r3+#3)          /* delta[96..127] */
    v2 = #0
    v3 = #0
    r6 = memw(r2++#4)          /* row 0 k[0] */
}
{
    v4 = vmem(r0++#1)          /* row 0 S[0, 0..31] */
    v17 = vsplat(r6)           /* k[0] */
    v27 = #0                   /* carry-in 0.0f for iter 0 P01 v3+=v27 */
    r7 = memw(r1++#4)          /* row 0 q[0] */
}
{
    v5 = vmem(r0++#1)          /* row 0 S[0, 32..63] */
    v18 = vsplat(r7)           /* q[0] */
}
{
    v6 = vmem(r0++#1)          /* row 0 S[0, 64..95] */
}
{
    v7 = vmem(r0++#1)          /* row 0 S[0, 96..127] */
    loop0(.Lgdn_step_loop, #127)
}
    .falign
.Lgdn_step_loop:
{
    v8.qf32  = vmpy(v4.sf, v16.sf)
    v3.qf32  = vadd(v3.qf32, v27.sf)  /* finish prev row o3 */
    r6 = memw(r2++#4)                 /* next k[r+1] */
}
{
    v20.qf32 = vmpy(v12.sf, v17.sf)
    r7 = memw(r1++#4)                 /* next q[r+1] */
}
{
    v9.qf32  = vmpy(v5.sf, v16.sf)
    v20.sf   = v20.qf32
    v4 = vmem(r0++#1)                 /* next S[r+1, 0..31] */
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)  /* sv0.qf */
    v5 = vmem(r0++#1)                 /* next S[r+1, 32..63] */
}
{
    v10.qf32 = vmpy(v6.sf, v16.sf)
    v20.sf   = v20.qf32               /* sv0.sf */
    v21.sf   = v21.qf32
}
{
    v24.qf32 = vmpy(v20.sf, v18.sf)   /* sv0 * qr */
    v21.qf32 = vadd(v9.qf32, v21.sf)  /* sv1.qf */
    vmem(r8++#1) = v20
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.sf   = v21.qf32               /* sv1.sf */
    v24.sf   = v24.qf32
}
{
    v25.qf32 = vmpy(v21.sf, v18.sf)   /* sv1 * qr */
    v0.qf32  = vadd(v0.qf32, v24.sf)  /* o0 += */
    vmem(r8++#1) = v21
}
{
    v11.qf32 = vmpy(v7.sf, v16.sf)
    v22.sf   = v22.qf32
    v25.sf   = v25.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf) /* sv2.qf */
    v1.qf32  = vadd(v1.qf32, v25.sf)  /* o1 += */
}
{
    v22.sf   = v22.qf32               /* sv2.sf */
    v23.sf   = v23.qf32
    v17 = vsplat(r6)                  /* next kr */
}
{
    v26.qf32 = vmpy(v22.sf, v18.sf)   /* sv2 * qr */
    v23.qf32 = vadd(v11.qf32, v23.sf) /* sv3.qf */
    vmem(r8++#1) = v22
}
{
    v23.sf   = v23.qf32               /* sv3.sf */
    v26.sf   = v26.qf32
    v6 = vmem(r0++#1)                 /* next S[r+1, 64..95] */
}
{
    v27.qf32 = vmpy(v23.sf, v18.sf)   /* sv3 * qr */
    v7 = vmem(r0++#1)                 /* next S[r+1, 96..127] */
    vmem(r8++#1) = v23
}
{
    v27.sf   = v27.qf32
    v2.qf32  = vadd(v2.qf32, v26.sf)  /* o2 += */
    v18 = vsplat(r7)                  /* next qr */
}:endloop0
    /* Epilogue: row 127 (no more loads!) */
{
    v8.qf32  = vmpy(v4.sf, v16.sf)
    v3.qf32  = vadd(v3.qf32, v27.sf)
}
{
    v20.qf32 = vmpy(v12.sf, v17.sf)
}
{
    v9.qf32  = vmpy(v5.sf, v16.sf)
    v20.sf   = v20.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)
}
{
    v10.qf32 = vmpy(v6.sf, v16.sf)
    v20.sf   = v20.qf32
    v21.sf   = v21.qf32
}
{
    v24.qf32 = vmpy(v20.sf, v18.sf)
    v21.qf32 = vadd(v9.qf32, v21.sf)
    vmem(r8++#1) = v20
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.sf   = v21.qf32
    v24.sf   = v24.qf32
}
{
    v25.qf32 = vmpy(v21.sf, v18.sf)
    v0.qf32  = vadd(v0.qf32, v24.sf)
    vmem(r8++#1) = v21
}
{
    v11.qf32 = vmpy(v7.sf, v16.sf)
    v22.sf   = v22.qf32
    v25.sf   = v25.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf)
    v1.qf32  = vadd(v1.qf32, v25.sf)
}
{
    v22.sf   = v22.qf32
    v23.sf   = v23.qf32
}
{
    v26.qf32 = vmpy(v22.sf, v18.sf)
    v23.qf32 = vadd(v11.qf32, v23.sf)
    vmem(r8++#1) = v22
}
{
    v23.sf   = v23.qf32
    v26.sf   = v26.qf32
}
{
    v27.qf32 = vmpy(v23.sf, v18.sf)
    v2.qf32  = vadd(v2.qf32, v26.sf)
    vmem(r8++#1) = v23
}
    /* Finish final row o3 and normalize all 4 accumulators BEFORE any branch */
{
    v27.sf = v27.qf32
    v0.sf  = v0.qf32
}
{
    v3.qf32 = vadd(v3.qf32, v27.sf)
    v1.sf   = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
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

    /* Fast path for q == NULL (q4_deltanet_commit replay): 11 pkts/row, zero o_acc! */
.Lgdn_step_noq:
{
    v14 = vmem(r3+#2)
}
{
    v15 = vmem(r3+#3)
    loop0(.Lgdn_step_noq_loop, #128)
}
    .falign
.Lgdn_step_noq_loop:
{
    v4 = vmem(r0++#1)
    r6 = memw(r2++#4)
}
{
    v5 = vmem(r0++#1)
    v17 = vsplat(r6)
}
{
    v6 = vmem(r0++#1)
    v8.qf32 = vmpy(v4.sf, v16.sf)
}
{
    v7 = vmem(r0++#1)
    v20.qf32 = vmpy(v12.sf, v17.sf)
}
{
    v9.qf32 = vmpy(v5.sf, v16.sf)
    v20.sf = v20.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)
}
{
    v10.qf32 = vmpy(v6.sf, v16.sf)
    v20.sf = v20.qf32
    v21.sf = v21.qf32
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.qf32 = vadd(v9.qf32, v21.sf)
    vmem(r8++#1) = v20
}
{
    v11.qf32 = vmpy(v7.sf, v16.sf)
    v21.sf = v21.qf32
    v22.sf = v22.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf)
    vmem(r8++#1) = v21
}
{
    v22.sf = v22.qf32
    v23.sf = v23.qf32
}
{
    v23.qf32 = vadd(v11.qf32, v23.sf)
    vmem(r8++#1) = v22
}
{
    v23.sf = v23.qf32
    vmem(r8++#1) = v23.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_gdn_state_step_f32_v81, .-q4_hvx_gdn_state_step_f32_v81

/* =========================================================================
 * void q4_hvx_gdn_state_step_dual_f32_v81(float *S_128x128, const float *q_128,
 *                                         const float *k_128, const float *delta_128,
 *                                         float g, float *o_out_128,
 *                                         const float *k_next_128,
 *                                         float *kv_next_128)
 *   B5/C1 fused multi-token GDN step (extrapolated clean-room from llama.cpp #33831):
 *   In ONE pass over S[128, 128]:
 *     sv = g * S[r, c] + k[r] * delta[c];  S[r, c] = sv;
 *     if (q && o_out) o_acc[c] += sv * q[r]   (stored * 1/sqrt(128))
 *     kv_next[c]     += sv * k_next[r]        (eliminates next token's kv pass!)
 *   Exact 32/32 HVX regs (v0..v31), 0 B stack frame, 0 spills, 0 banned IEEE ops.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_gdn_state_step_dual_f32_v81
    .type  q4_hvx_gdn_state_step_dual_f32_v81, @function
q4_hvx_gdn_state_step_dual_f32_v81:
{
    r9  = memw(r29+#0)         /* k_next_128 */
    r10 = memw(r29+#4)         /* kv_next_128 */
    r8  = r0                   /* S write cursor */
    p2  = cmp.eq(r1, #0)       /* q == NULL */
}
{
    v12 = vmem(r3+#0)          /* delta[0..31] */
    v16 = vsplat(r4)           /* g */
    p3  = cmp.eq(r5, #0)       /* o_out == NULL */
}
{
    v13 = vmem(r3+#1)          /* delta[32..63] */
    p2  = or(p2, p3)           /* skip o_acc if q==NULL or o_out==NULL! */
}
{
    if (p2) jump:nt .Lgdn_dual_noq
    v14 = vmem(r3+#2)          /* delta[64..95] */
    v0 = #0                    /* o_acc[0..3] (.qf32) */
    v1 = #0
}
{
    v15 = vmem(r3+#3)          /* delta[96..127] */
    v2 = #0
    v3 = #0
    r6 = memw(r2++#4)          /* row 0 k[0] */
}
{
    v4 = #0                    /* kv_next[0..3] (.qf32) */
    v5 = #0
    v17 = vsplat(r6)           /* k[0] */
    r7 = memw(r1++#4)          /* row 0 q[0] */
}
{
    v6 = #0
    v7 = #0
    v18 = vsplat(r7)           /* q[0] */
    r11 = memw(r9++#4)         /* row 0 k_next[0] */
}
{
    v19 = vsplat(r11)          /* k_next[0] */
    v31 = #0                   /* carry-in 0.0f for iter 0 P01 v7+=v31 */
    v8 = vmem(r0++#1)          /* row 0 S[0, 0..31] */
}
{
    v9 = vmem(r0++#1)          /* row 0 S[0, 32..63] */
}
{
    v10 = vmem(r0++#1)         /* row 0 S[0, 64..95] */
}
{
    v11 = vmem(r0++#1)         /* row 0 S[0, 96..127] */
    loop0(.Lgdn_dual_loop, #127)
}
    .falign
.Lgdn_dual_loop:
{
    v8.qf32  = vmpy(v8.sf, v16.sf)
    v7.qf32  = vadd(v7.qf32, v31.sf)  /* finish prev row kv3 */
    r6 = memw(r2++#4)                 /* next k[r+1] */
}
{
    v20.qf32 = vmpy(v12.sf, v17.sf)
    r7 = memw(r1++#4)                 /* next q[r+1] */
    r11 = memw(r9++#4)                /* next k_next[r+1] */
}
{
    v9.qf32  = vmpy(v9.sf, v16.sf)
    v20.sf   = v20.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)  /* sv0.qf */
    v8 = vmem(r0++#1)                 /* next S[r+1, 0..31] (old v8 read in this pkt!) */
}
{
    v10.qf32 = vmpy(v10.sf, v16.sf)
    v20.sf   = v20.qf32               /* sv0.sf */
    v21.sf   = v21.qf32
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.qf32 = vadd(v9.qf32, v21.sf)  /* sv1.qf */
    vmem(r8++#1) = v20
}
{
    v24.qf32 = vmpy(v20.sf, v18.sf)   /* sv0 * qr */
    v21.sf   = v21.qf32               /* sv1.sf */
    v22.sf   = v22.qf32
}
{
    v28.qf32 = vmpy(v20.sf, v19.sf)   /* sv0 * knr */
    v24.sf   = v24.qf32
    v9 = vmem(r0++#1)                 /* next S[r+1, 32..63] */
}
{
    v25.qf32 = vmpy(v21.sf, v18.sf)   /* sv1 * qr */
    v28.sf   = v28.qf32
    v0.qf32  = vadd(v0.qf32, v24.sf)  /* o0 += */
}
{
    v29.qf32 = vmpy(v21.sf, v19.sf)   /* sv1 * knr */
    v4.qf32  = vadd(v4.qf32, v28.sf)  /* kv0 += */
    vmem(r8++#1) = v21
}
{
    v11.qf32 = vmpy(v11.sf, v16.sf)
    v25.sf   = v25.qf32
    v29.sf   = v29.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf) /* sv2.qf */
    v1.qf32  = vadd(v1.qf32, v25.sf)  /* o1 += */
}
{
    v22.sf   = v22.qf32               /* sv2.sf */
    v23.sf   = v23.qf32
    v17 = vsplat(r6)                  /* next kr */
}
{
    v26.qf32 = vmpy(v22.sf, v18.sf)   /* sv2 * qr */
    v23.qf32 = vadd(v11.qf32, v23.sf) /* sv3.qf */
    vmem(r8++#1) = v22
}
{
    v30.qf32 = vmpy(v22.sf, v19.sf)   /* sv2 * knr */
    v23.sf   = v23.qf32               /* sv3.sf */
    v5.qf32  = vadd(v5.qf32, v29.sf)  /* kv1 += */
}
{
    v27.qf32 = vmpy(v23.sf, v18.sf)   /* sv3 * qr */
    v10 = vmem(r0++#1)                /* next S[r+1, 64..95] */
    vmem(r8++#1) = v23
}
{
    v31.qf32 = vmpy(v23.sf, v19.sf)   /* sv3 * knr */
    v26.sf   = v26.qf32
    v30.sf   = v30.qf32
}
{
    v27.sf   = v27.qf32
    v2.qf32  = vadd(v2.qf32, v26.sf)  /* o2 += */
    v18 = vsplat(r7)                  /* next qr */
}
{
    v3.qf32  = vadd(v3.qf32, v27.sf)  /* o3 += */
    v6.qf32  = vadd(v6.qf32, v30.sf)  /* kv2 += */
    v11 = vmem(r0++#1)                /* next S[r+1, 96..127] */
}
{
    v31.sf   = v31.qf32
    v19 = vsplat(r11)                 /* next knr */
}:endloop0
    /* Epilogue: row 127 (no more loads!) */
{
    v8.qf32  = vmpy(v8.sf, v16.sf)
    v7.qf32  = vadd(v7.qf32, v31.sf)
}
{
    v20.qf32 = vmpy(v12.sf, v17.sf)
}
{
    v9.qf32  = vmpy(v9.sf, v16.sf)
    v20.sf   = v20.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)
}
{
    v10.qf32 = vmpy(v10.sf, v16.sf)
    v20.sf   = v20.qf32
    v21.sf   = v21.qf32
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.qf32 = vadd(v9.qf32, v21.sf)
    vmem(r8++#1) = v20
}
{
    v24.qf32 = vmpy(v20.sf, v18.sf)
    v21.sf   = v21.qf32
    v22.sf   = v22.qf32
}
{
    v28.qf32 = vmpy(v20.sf, v19.sf)
    v24.sf   = v24.qf32
}
{
    v25.qf32 = vmpy(v21.sf, v18.sf)
    v28.sf   = v28.qf32
    v0.qf32  = vadd(v0.qf32, v24.sf)
}
{
    v29.qf32 = vmpy(v21.sf, v19.sf)
    v4.qf32  = vadd(v4.qf32, v28.sf)
    vmem(r8++#1) = v21
}
{
    v11.qf32 = vmpy(v11.sf, v16.sf)
    v25.sf   = v25.qf32
    v29.sf   = v29.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf)
    v1.qf32  = vadd(v1.qf32, v25.sf)
}
{
    v22.sf   = v22.qf32
    v23.sf   = v23.qf32
}
{
    v26.qf32 = vmpy(v22.sf, v18.sf)
    v23.qf32 = vadd(v11.qf32, v23.sf)
    vmem(r8++#1) = v22
}
{
    v30.qf32 = vmpy(v22.sf, v19.sf)
    v23.sf   = v23.qf32
    v5.qf32  = vadd(v5.qf32, v29.sf)
}
{
    v27.qf32 = vmpy(v23.sf, v18.sf)
    v26.sf   = v26.qf32
    vmem(r8++#1) = v23
}
{
    v31.qf32 = vmpy(v23.sf, v19.sf)
    v27.sf   = v27.qf32
    v30.sf   = v30.qf32
}
{
    v2.qf32  = vadd(v2.qf32, v26.sf)
    v6.qf32  = vadd(v6.qf32, v30.sf)
}
{
    v3.qf32  = vadd(v3.qf32, v27.sf)
}
    /* Finish final row kv3, normalize kv_next & o_acc, store kv_next unconditionally */
{
    v31.sf = v31.qf32
    v4.sf  = v4.qf32
}
{
    v7.qf32 = vadd(v7.qf32, v31.sf)
    v5.sf   = v5.qf32
}
{
    v6.sf = v6.qf32
    v7.sf = v7.qf32
    vmem(r10++#1) = v4
}
{
    v0.sf = v0.qf32
    v1.sf = v1.qf32
    vmem(r10++#1) = v5
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    vmem(r10++#1) = v6
}
{
    vmem(r10++#1) = v7
    r11 = ##0x3DB504F3         /* 1 / sqrt(128) */
}
{
    v19 = vsplat(r11)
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

    /* Fast q == NULL dual-dot commit path (computes S_new + kv_next only, 15 pkts/row!) */
.Lgdn_dual_noq:
{
    v14 = vmem(r3+#2)
    v0 = #0
    v1 = #0
}
{
    v15 = vmem(r3+#3)
    v2 = #0
    v3 = #0
    v27 = #0
}
{
    loop0(.Lgdn_dual_noq_loop, #128)
}
    .falign
.Lgdn_dual_noq_loop:
{
    v4 = vmem(r0++#1)
    r6 = memw(r2++#4)          /* k[r] */
    v27.sf = v27.qf32
}
{
    v5 = vmem(r0++#1)
    r7 = memw(r9++#4)          /* k_next[r] */
    v17 = vsplat(r6)
    v3.qf32 = vadd(v3.qf32, v27.sf)
}
{
    v6 = vmem(r0++#1)
    v18 = vsplat(r7)           /* knr */
}
{
    v7 = vmem(r0++#1)
    v8.qf32 = vmpy(v4.sf, v16.sf)
}
{
    v20.qf32 = vmpy(v12.sf, v17.sf)
}
{
    v9.qf32 = vmpy(v5.sf, v16.sf)
    v20.sf = v20.qf32
}
{
    v21.qf32 = vmpy(v13.sf, v17.sf)
    v20.qf32 = vadd(v8.qf32, v20.sf)
}
{
    v10.qf32 = vmpy(v6.sf, v16.sf)
    v20.sf = v20.qf32
    v21.sf = v21.qf32
}
{
    v24.qf32 = vmpy(v20.sf, v18.sf)
    v21.qf32 = vadd(v9.qf32, v21.sf)
    vmem(r8++#1) = v20
}
{
    v22.qf32 = vmpy(v14.sf, v17.sf)
    v21.sf = v21.qf32
    v24.sf = v24.qf32
}
{
    v25.qf32 = vmpy(v21.sf, v18.sf)
    v0.qf32  = vadd(v0.qf32, v24.sf)
    vmem(r8++#1) = v21
}
{
    v11.qf32 = vmpy(v7.sf, v16.sf)
    v22.sf = v22.qf32
    v25.sf = v25.qf32
}
{
    v23.qf32 = vmpy(v15.sf, v17.sf)
    v22.qf32 = vadd(v10.qf32, v22.sf)
    v1.qf32  = vadd(v1.qf32, v25.sf)
}
{
    v22.sf = v22.qf32
    v23.sf = v23.qf32
}
{
    v26.qf32 = vmpy(v22.sf, v18.sf)
    v23.qf32 = vadd(v11.qf32, v23.sf)
    vmem(r8++#1) = v22
}
{
    v23.sf = v23.qf32
    v26.sf = v26.qf32
}
{
    v27.qf32 = vmpy(v23.sf, v18.sf)
    v2.qf32  = vadd(v2.qf32, v26.sf)
    vmem(r8++#1) = v23
}:endloop0
{
    v27.sf = v27.qf32
    v0.sf  = v0.qf32
}
{
    v3.qf32 = vadd(v3.qf32, v27.sf)
    v1.sf   = v1.qf32
}
{
    v2.sf = v2.qf32
    v3.sf = v3.qf32
    vmem(r10++#1) = v0
}
{
    vmem(r10++#1) = v1
}
{
    vmem(r10++#1) = v2
}
{
    vmem(r10++#1) = v3
    jumpr r31
}
    .size q4_hvx_gdn_state_step_dual_f32_v81, .-q4_hvx_gdn_state_step_dual_f32_v81

/* =========================================================================
 * float q4_hvx_quant_f32_to_f16_scaled_v81(const float *src_f32,
 *                                          uint16_t *dst_f16,
 *                                          uint32_t n_elems)
 *   B5: Zero-spill HVX v81 scaled FP32 -> FP16 quantizer for HMX GDN prefill
 *   (n_elems > 0 && (n_elems & 63) == 0). Computes mx = max|src|, sc = mx/16.0,
 *   and dst[i] = f16(src[i] * (16.0 / mx)) via native Wqf32->Vhf + vdeal.
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_quant_f32_to_f16_scaled_v81
    .type  q4_hvx_quant_f32_to_f16_scaled_v81, @function
q4_hvx_quant_f32_to_f16_scaled_v81:
{
    r3 = lsr(r2, #6)           /* n_64 = n_elems / 64 */
    r4 = r0                    /* scan cursor */
}
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r5 = ##0x7FFFFFFF
}
{
    v24 = vsplat(r5)           /* abs mask */
    v2 = #0                    /* running abs-max (NG-ISA-01 safe int32 vmax) */
    loop0(.Lqf16_amax_loop, r3)
}
    .falign
.Lqf16_amax_loop:
{
    v0 = vmemu(r4++#1)
}
{
    v1 = vmemu(r4++#1)
    v0 = vand(v0, v24)
}
{
    v1 = vand(v1, v24)
    v2.w = vmax(v2.w, v0.w)
}
{
    v2.w = vmax(v2.w, v1.w)
}:endloop0
    /* 5-step vror horizontal reduction -> vextract lane 0 */
{
    r4 = #64
    r5 = #32
    r6 = #16
    r7 = #8
}
{
    v3 = vror(v2, r4)
    r8 = #4
    r13 = #0
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r5)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r6)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r7)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r8)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    r4 = vextract(v2, r13)     /* mx (isSolo) */
}
{
    p1 = cmp.eq(r4, #0)
    v0 = #0
    if (!p1.new) jump:t .Lqf16_nonzero
}
{
    r0 = #0                    /* return 0.0f */
    loop0(.Lqf16_zero_loop, r3)
}
    .falign
.Lqf16_zero_loop:
{
    vmemu(r1++#1) = v0
}:endloop0
{
    jumpr r31
}
.Lqf16_nonzero:
    /* Exact IEEE-754 inv = 16.0f / mx (0x41800000), sc = mx * 0.0625f (0x3D800000) */
{
    r14 = ##0x41800000         /* 16.0f */
}
{
    r15 = ##0x3D800000         /* 1.0f / 16.0f */
}
{
    r12 = sfmpy(r4, r15)       /* sc = mx / 16.0f (return value!) */
    r5 = ##0x3F800000          /* 1.0f */
}
{
    r7 = r5
    r8 = r5
    r9 = sffixupn(r14, r4)
    r10, p0 = sfrecipa(r14, r4)
}
{
    r11 = sffixupd(r14, r4)
    r6 = and(r9, ##0x80000000)
    r4 = r9
}
{
    r7 -= sfmpy(r11, r10):lib
}
{
    r10 += sfmpy(r7, r10):lib
}
{
    r6 += sfmpy(r9, r10):lib
    r8 -= sfmpy(r11, r10):lib
}
{
    r4 -= sfmpy(r11, r6):lib
    r10 += sfmpy(r8, r10):lib
}
{
    r6 += sfmpy(r4, r10):lib
}
{
    r9 -= sfmpy(r6, r11):lib
}
{
    r6 += sfmpy(r9, r10, p0):scale /* exact 16.0f / mx */
}
{
    v4 = vsplat(r6)
    r2 = r0                    /* src cursor */
    r0 = r12                   /* return sc in r0 */
    loop0(.Lqf16_cvt_loop, r3)
}
    .falign
.Lqf16_cvt_loop:
{
    v0 = vmemu(r2++#1)
}
{
    v1 = vmemu(r2++#1)
    v0.qf32 = vmpy(v0.sf, v4.sf)
}
{
    v1.qf32 = vmpy(v1.sf, v4.sf)
}
{
    v2.hf = v1:0.qf32
}
{
    v2.h = vdeal(v2.h)         /* restore contiguous [0..31, 32..63] f16 order */
}
{
    vmemu(r1++#1) = v2
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_quant_f32_to_f16_scaled_v81, .-q4_hvx_quant_f32_to_f16_scaled_v81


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
