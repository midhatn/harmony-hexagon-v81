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
 * ROADMAP C3 / NG-ISA-01: Zero-spill bare-metal Hexagon v81 HVX activation
 * & 1M-context K8V4/INT8 KV quantizers (0 B frame, 0 spills, 0 calls,
 * 0 NG-ISA-01, 0 stack round-trips, 0 scalar FP32 divides, --strict-qf32-phi PASS!):
 *   1. q4_hvx_quant_q8_g64_v81(x, k_mult128, q_out, d_out, sum_out)
 *   2. q4_hvx_quant_q8_g512_pack_v81(x, k_mult512, x_pack_out, d_out)
 *   3. q4_hvx_kv_quant_i8_g64_512_v81(src_512, q_512, sd_8)
 *   4. q4_hvx_kv_quant_v4_g64_512_v81(v_512, v_center_or_null, vd_256, sd_8)
 * ========================================================================= */
    .section .rodata
    .p2align 7
.Lkv_zero_128b:
    .fill 32, 4, 0
    .text

/* Helper: quantize 1 FP32 vec \vx with scale \vinv -> int32 clamped to [\vlo_i, \vhi_i].
 * Uses RNE magic v22 (12582912.0f) + integer vmin/vmax (ZERO NG-ISA-01!). */
.macro C3_QUANT1_I32 vx, vinv, vmag, vlo_i, vhi_i, vdst
{
    \vdst\().qf32 = vmpy(\vx\().sf, \vinv\().sf)
}
{
    \vdst\().sf = \vdst\().qf32
}
{
    \vdst\().qf32 = vadd(\vdst\().sf, \vmag\().sf)
}
{
    \vdst\().sf = \vdst\().qf32
}
{
    \vdst\().w = vsub(\vdst\().w, \vmag\().w)
}
{
    \vdst\().w = vmin(\vdst\().w, \vhi_i\().w)
}
{
    \vdst\().w = vmax(\vdst\().w, \vlo_i\().w)
}
.endm

/* Helper: horizontal integer max of positive FP32 vector \va across all 32 lanes (0 NG-ISA-01!).
 * Clobbers \vt. Uses r8=#64, r9=#32, r10=#16, r11=#8, r12=#4. */
.macro C3_HMAX32_POS va, vt
    .irp rot, r8, r9, r10, r11, r12
    {
        \vt = vror(\va, \rot)
    }
    {
        \va\().w = vmax(\va\().w, \vt\().w)
    }
    .endr
.endm

/* Helper: 3-step NR reciprocal of positive FP32 vector \va -> \vr = (\va > 0) ? 1/\va : 0.
 * Uses v25 = 0x7EF311C3 (seed), v26 = 2.0f, v27 = 0.0f. Clobbers \vt, q0. */
.macro C3_RCP3_POS va, vr, vt
{
    q0 = vcmp.gt(\va\().sf, v27.sf)
    \vr\().w = vsub(v25.w, \va\().w)
}
    .rept 3
    {
        \vt\().qf32 = vmpy(\va\().sf, \vr\().sf)
    }
    {
        \vt\().sf = \vt\().qf32
    }
    {
        \vt\().qf32 = vsub(v26.sf, \vt\().sf)
    }
    {
        \vt\().sf = \vt\().qf32
    }
    {
        \vr\().qf32 = vmpy(\vr\().sf, \vt\().sf)
    }
    {
        \vr\().sf = \vr\().qf32
    }
    .endr
{
    \vr = vmux(q0, \vr, v27)
}
.endm

    /* 1. q4_hvx_quant_q8_g64_v81(const float *x, uint32_t k_mult128,
     *                            int8_t *q_out, float *d_out, int32_t *sum_out) */
    .p2align 5
    .globl q4_hvx_quant_q8_g64_v81
    .type  q4_hvx_quant_q8_g64_v81, @function
q4_hvx_quant_q8_g64_v81:
{
    r5 = lsr(r1, #7)                   /* n_pairs = k / 128 (2 groups/iter) */
    p0 = cmp.gtu(r1, #127)
}
{
    if (!p0) jumpr r31
    r6 = ##0x7FFFFFFF                  /* abs mask */
}
{
    v20 = vsplat(r6)
    r7 = ##0x3C010204                  /* 1.0f / 127.0f */
}
{
    v21 = vsplat(r7)
    r6 = ##0x4B400000                  /* RNE magic 12582912.0f */
}
{
    v22 = vsplat(r6)
    r7 = #127
}
{
    v23 = vsplat(r7)                   /* +127 int32 */
    r6 = #-127
}
{
    v24 = vsplat(r6)                   /* -127 int32 */
    r7 = ##0x7EF311C3                  /* NR rcp seed */
}
{
    v25 = vsplat(r7)
    r6 = ##0x40000000                  /* 2.0f */
}
{
    v26 = vsplat(r6)
    v27 = vxor(v27, v27)               /* 0.0f */
    r7 = ##0x01010101                  /* vrmpy ones */
}
{
    v28 = vsplat(r7)
    r6 = ##0x42FE0000                  /* 127.0f */
}
{
    v29 = vsplat(r6)
    r8 = #64
    r9 = #32
    r10 = #16
}
{
    r11 = #8
    r12 = #4
    r13 = #0
    q3 = vsetq(r8)                     /* lanes 0..15 */
}
{
    loop0(.Lqq8_g64_loop, r5)
}
    .falign
.Lqq8_g64_loop:
{
    v0 = vmemu(r0++#1)                 /* g0[0..31] */
}
{
    v1 = vmemu(r0++#1)                 /* g0[32..63] */
    v4 = vand(v0, v20)
}
{
    v2 = vmemu(r0++#1)                 /* g1[0..31] */
    v5 = vand(v1, v20)
}
{
    v3 = vmemu(r0++#1)                 /* g1[32..63] */
    v4.w = vmax(v4.w, v5.w)            /* amax0 partial */
    v6 = vand(v2, v20)
}
{
    v7 = vand(v3, v20)
}
{
    v6.w = vmax(v6.w, v7.w)            /* amax1 partial */
}
    /* Reduce amax0 & amax1 in parallel across 32 lanes */
    .irp rot, r8, r9, r10, r11, r12
    {
        v5 = vror(v4, \rot)
    }
    {
        v7 = vror(v6, \rot)
        v4.w = vmax(v4.w, v5.w)
    }
    {
        v6.w = vmax(v6.w, v7.w)
    }
    .endr
    /* Merge [amax0 (lanes 0..15), amax1 (lanes 16..31)] -> ONE parallel NR rcp! */
{
    v8 = vmux(q3, v4, v6)
}
{
    v9.qf32 = vmpy(v8.sf, v21.sf)      /* [d0, d1] = amax / 127 */
}
{
    v9.sf = v9.qf32
}
    C3_RCP3_POS v8, v10, v11           /* v10 = [1/amax0, 1/amax1] */
{
    v10.qf32 = vmpy(v10.sf, v29.sf)    /* v10 = [127/amax0, 127/amax1] = [inv0, inv1] */
}
{
    v10.sf = v10.qf32
}
{
    r6 = vextract(v9, r13)             /* d0 */
}
{
    r7 = vextract(v9, r8)              /* d1 */
}
{
    r14 = vextract(v10, r13)           /* inv0 */
}
{
    r15 = vextract(v10, r8)            /* inv1 */
}
{
    memw(r3++#4) = r6                  /* d_out[g] */
    v10 = vsplat(r14)                  /* inv0 */
    v11 = vsplat(r15)                  /* inv1 */
}
{
    memw(r3++#4) = r7                  /* d_out[g+1] */
}
    C3_QUANT1_I32 v0, v10, v22, v24, v23, v4
    C3_QUANT1_I32 v1, v10, v22, v24, v23, v5
    C3_QUANT1_I32 v2, v11, v22, v24, v23, v6
    C3_QUANT1_I32 v3, v11, v22, v24, v23, v7
{
    v4.h = vpack(v5.w, v4.w):sat
}
{
    v6.h = vpack(v7.w, v6.w):sat
}
{
    v4.b = vpack(v6.h, v4.h):sat       /* 128 signed int8 (2 groups) */
}
{
    vmemu(r2++#1) = v4
    v5.w = vrmpy(v4.b, v28.b)          /* 32 partial int32 row-sums (16 per group) */
}
    /* Reduce 16-lane group sums (lanes 0..15 -> lane 0, lanes 16..31 -> lane 16) */
    .irp rot, r9, r10, r11, r12
    {
        v6 = vror(v5, \rot)
    }
    {
        v5.w = vadd(v5.w, v6.w)
    }
    .endr
{
    r6 = vextract(v5, r13)             /* sum_out[g] */
}
{
    r7 = vextract(v5, r8)              /* sum_out[g+1] */
}
{
    memw(r4++#4) = r6
}
{
    memw(r4++#4) = r7
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_quant_q8_g64_v81, .-q4_hvx_quant_q8_g64_v81

    /* 2. q4_hvx_quant_q8_g512_pack_v81(const float *x, uint32_t k_mult512,
     *                                  uint32_t *x_pack_out, float *d_out) */
    .p2align 5
    .globl q4_hvx_quant_q8_g512_pack_v81
    .type  q4_hvx_quant_q8_g512_pack_v81, @function
q4_hvx_quant_q8_g512_pack_v81:
{
    r4 = lsr(r1, #9)                   /* ng = k / 512 */
    p0 = cmp.gtu(r1, #511)
}
{
    if (!p0) jumpr r31
    r6 = ##0x7FFFFFFF
}
{
    v20 = vsplat(r6)
    r7 = ##0x3C010204                  /* 1/127 */
}
{
    v21 = vsplat(r7)
    r6 = ##0x4B400000                  /* RNE magic */
}
{
    v22 = vsplat(r6)
    r7 = #127
}
{
    v23 = vsplat(r7)
    r6 = #-127
}
{
    v24 = vsplat(r6)
    r7 = ##0x7EF311C3                  /* NR seed */
}
{
    v25 = vsplat(r7)
    r6 = ##0x40000000                  /* 2.0f */
}
{
    v26 = vsplat(r6)
    v27 = vxor(v27, v27)
    r7 = ##0x42FE0000                  /* 127.0f */
}
{
    v29 = vsplat(r7)
    r8 = #64
    r9 = #32
    r10 = #16
}
{
    r11 = #8
    r12 = #4
    r13 = #0
    r7 = #-2                           /* vshuff(-2) TRELLIS32 pack (must be r0..r7!) */
}
{
    loop0(.Lqq8_g512_loop, r4)
}
    .falign
.Lqq8_g512_loop:
    /* Pass 1: find amax over 16 vectors (512 floats) via integer vmax.w */
{
    r5 = r0
    v4 = vxor(v4, v4)
    v5 = vxor(v5, v5)
    loop1(.Lqq8_g512_max, #8)
}
    .falign
.Lqq8_g512_max:
{
    v0 = vmemu(r5++#1)
}
{
    v1 = vmemu(r5++#1)
    v2 = vand(v0, v20)
}
{
    v3 = vand(v1, v20)
    v4.w = vmax(v4.w, v2.w)
}
{
    v5.w = vmax(v5.w, v3.w)
}:endloop1
{
    v4.w = vmax(v4.w, v5.w)
}
    C3_HMAX32_POS v4, v5               /* v4 = amax broadcast */
{
    v6.qf32 = vmpy(v4.sf, v21.sf)      /* d = amax / 127 */
}
{
    v6.sf = v6.qf32
}
    C3_RCP3_POS v4, v10, v11
{
    v10.qf32 = vmpy(v10.sf, v29.sf)    /* inv = 127 / amax */
}
{
    v10.sf = v10.qf32
}
{
    r6 = vextract(v6, r13)             /* d_out[g] */
}
{
    memw(r3++#4) = r6
}
    /* Pass 2: quantize 4 chunks of 128 floats -> q0,q1 (shuff -2) & q2,q3 (shuff -2) */
    .irp pair, 0, 1
    {
        v0 = vmemu(r0++#1)
    }
    {
        v1 = vmemu(r0++#1)
    }
    {
        v2 = vmemu(r0++#1)
    }
    {
        v3 = vmemu(r0++#1)
    }
    C3_QUANT1_I32 v0, v10, v22, v24, v23, v4
    C3_QUANT1_I32 v1, v10, v22, v24, v23, v5
    C3_QUANT1_I32 v2, v10, v22, v24, v23, v6
    C3_QUANT1_I32 v3, v10, v22, v24, v23, v7
    {
        v4.h = vpack(v5.w, v4.w):sat
    }
    {
        v6.h = vpack(v7.w, v6.w):sat
    }
    {
        v12.b = vpack(v6.h, v4.h):sat  /* q_even */
    }
    {
        v0 = vmemu(r0++#1)
    }
    {
        v1 = vmemu(r0++#1)
    }
    {
        v2 = vmemu(r0++#1)
    }
    {
        v3 = vmemu(r0++#1)
    }
    C3_QUANT1_I32 v0, v10, v22, v24, v23, v4
    C3_QUANT1_I32 v1, v10, v22, v24, v23, v5
    C3_QUANT1_I32 v2, v10, v22, v24, v23, v6
    C3_QUANT1_I32 v3, v10, v22, v24, v23, v7
    {
        v4.h = vpack(v5.w, v4.w):sat
    }
    {
        v6.h = vpack(v7.w, v6.w):sat
    }
    {
        v13.b = vpack(v6.h, v4.h):sat  /* q_odd */
    }
    {
        v15:14 = vshuff(v13, v12, r7)  /* single-insn vshuff(-2) TRELLIS32 pack! */
    }
    {
        vmemu(r2++#1) = v14
    }
    {
        vmemu(r2++#1) = v15
    }
    .endr
{
    nop
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_quant_q8_g512_pack_v81, .-q4_hvx_quant_q8_g512_pack_v81

    /* 3. q4_hvx_kv_quant_i8_g64_512_v81(const float *src_512, int8_t *q_512, uint16_t *sd_8) */
    .p2align 5
    .globl q4_hvx_kv_quant_i8_g64_512_v81
    .type  q4_hvx_kv_quant_i8_g64_512_v81, @function
q4_hvx_kv_quant_i8_g64_512_v81:
{
    r6 = ##0x7FFFFFFF
    r7 = ##0x3C010204                  /* 1/127 */
}
{
    v20 = vsplat(r6)
    v21 = vsplat(r7)
    r6 = ##0x4B400000                  /* RNE magic */
}
{
    v22 = vsplat(r6)
    r7 = #127
    r6 = #-127
}
{
    v23 = vsplat(r7)
    v24 = vsplat(r6)
    r7 = ##0x7EF311C3                  /* NR seed */
}
{
    v25 = vsplat(r7)
    r6 = ##0x40000000                  /* 2.0f */
}
{
    v26 = vsplat(r6)
    v27 = vxor(v27, v27)
    r7 = ##0x477FE000                  /* +65504.0f FP16 max */
}
{
    v28 = vsplat(r7)
    r6 = ##0x3C003C00                  /* 1.0h */
}
{
    v29 = vsplat(r6)
    r8 = #64
    r9 = #32
    r10 = #16
}
{
    r11 = #8
    r12 = #4
    r13 = #0
    q3 = vsetq(r8)                     /* lanes 0..15 */
}
{
    loop0(.Lkv_qi8_loop, #4)           /* 4 pairs = 8 groups = 512 floats */
}
    .falign
.Lkv_qi8_loop:
{
    v0 = vmemu(r0++#1)
}
{
    v1 = vmemu(r0++#1)
    v4 = vand(v0, v20)
}
{
    v2 = vmemu(r0++#1)
    v5 = vand(v1, v20)
}
{
    v3 = vmemu(r0++#1)
    v4.w = vmax(v4.w, v5.w)
    v6 = vand(v2, v20)
}
{
    v7 = vand(v3, v20)
}
{
    v6.w = vmax(v6.w, v7.w)
}
    .irp rot, r8, r9, r10, r11, r12
    {
        v5 = vror(v4, \rot)
    }
    {
        v7 = vror(v6, \rot)
        v4.w = vmax(v4.w, v5.w)
    }
    {
        v6.w = vmax(v6.w, v7.w)
    }
    .endr
    /* Compute d0, d1 -> clamp <=65504 -> exact FP16 round-trip -> sk0, sk1 -> NR inv */
{
    v8 = vmux(q3, v4, v6)
}
{
    v8.qf32 = vmpy(v8.sf, v21.sf)      /* d = amax / 127 */
}
{
    v8.sf = v8.qf32
}
{
    q0 = vcmp.gt(v8.sf, v28.sf)
}
{
    v8 = vmux(q0, v28, v8)
}
{
    v8.qf32 = vadd(v8.sf, v27.sf)
    v9.qf32 = vadd(v8.sf, v27.sf)
}
{
    v10.hf = v9:8.qf32                 /* exact FP16 scales */
}
{
    v11.h = vdeal(v10.h)               /* halfword 0 = sd0, halfword 16 = sd1 */
}
{
    v9:8.qf32 = vmpy(v10.hf, v29.hf)   /* round-tripped FP32 scales: v8 = [sk0(0..15), sk1(16..31)] */
}
{
    v8.sf = v8.qf32
}
{
    r6 = vextract(v11, r13)            /* low 16 bits = sd0 */
}
{
    r7 = vextract(v11, r9)             /* byte 32 = halfword 16 -> low 16 bits = sd1 */
}
{
    memh(r2++#2) = r6
}
{
    memh(r2++#2) = r7
}
    C3_RCP3_POS v8, v10, v11           /* v10 = [1/sk0 (0..15), 1/sk1 (16..31)] */
{
    r14 = vextract(v10, r13)
}
{
    r15 = vextract(v10, r8)
}
{
    v10 = vsplat(r14)
    v11 = vsplat(r15)
}
    C3_QUANT1_I32 v0, v10, v22, v24, v23, v4
    C3_QUANT1_I32 v1, v10, v22, v24, v23, v5
    C3_QUANT1_I32 v2, v11, v22, v24, v23, v6
    C3_QUANT1_I32 v3, v11, v22, v24, v23, v7
{
    v4.h = vpack(v5.w, v4.w):sat
}
{
    v6.h = vpack(v7.w, v6.w):sat
}
{
    v4.b = vpack(v6.h, v4.h):sat
}
{
    vmemu(r1++#1) = v4
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_kv_quant_i8_g64_512_v81, .-q4_hvx_kv_quant_i8_g64_512_v81

.macro C3_QUANT1_V4 vx, vinv
{
    \vx\().qf32 = vmpy(\vx\().sf, \vinv\().sf)
}
{
    \vx\().qf32 = vadd(\vx\().qf32, v30.sf)
}
{
    \vx\().sf = \vx\().qf32
}
{
    \vx\().qf32 = vadd(\vx\().sf, v22.sf)
}
{
    \vx\().sf = \vx\().qf32
}
{
    \vx\().w = vsub(\vx\().w, v22.w)
}
{
    \vx\().w = vmin(\vx\().w, v23.w)
}
{
    \vx\().w = vmax(\vx\().w, v24.w)
}
.endm

    /* 4. q4_hvx_kv_quant_v4_g64_512_v81(const float *v_512, const float *v_center_or_null,
     *                                   uint8_t *vd_256, uint16_t *sd_8) */
    .p2align 5
    .globl q4_hvx_kv_quant_v4_g64_512_v81
    .type  q4_hvx_kv_quant_v4_g64_512_v81, @function
q4_hvx_kv_quant_v4_g64_512_v81:
{
    r4 = #128                          /* v_center stride */
    p0 = cmp.eq(r1, #0)
}
{
    r5 = add(pc, ##.Lkv_zero_128b@PCREL)
}
{
    if (p0) r1 = r5
    if (p0) r4 = #0
    r6 = ##0x7FFFFFFF
}
{
    v20 = vsplat(r6)
    r7 = ##0x3E088889                  /* 1.0f / 7.5f = 2/15 */
}
{
    v21 = vsplat(r7)
    r6 = ##0x4B400000                  /* RNE magic */
}
{
    v22 = vsplat(r6)
    r7 = #15
    r6 = #0
}
{
    v23 = vsplat(r7)                   /* +15 int32 */
    v24 = vsplat(r6)                   /* 0 int32 */
    r7 = ##0x7EF311C3                  /* NR seed */
}
{
    v25 = vsplat(r7)
    r6 = ##0x40000000                  /* 2.0f */
}
{
    v26 = vsplat(r6)
    v27 = vxor(v27, v27)               /* 0.0f */
    r7 = ##0x477FE000                  /* +65504.0f */
}
{
    v28 = vsplat(r7)
    r6 = ##0x3C003C00                  /* 1.0h */
}
{
    v29 = vsplat(r6)
    r7 = ##0x40F00000                  /* +7.5f mid-riser offset */
}
{
    v30 = vsplat(r7)
    r8 = #64
    r9 = #32
    r10 = #16
}
{
    r11 = #8
    r12 = #4
    r13 = #0
    q3 = vsetq(r8)                     /* lanes 0..15 / bytes 0..63 */
}
{
    loop0(.Lkv_qv4_loop, #2)           /* 2 quads = 8 groups = 512 floats -> 256 packed bytes */
}
    .falign
.Lkv_qv4_loop:
    .irp half, 0, 1
    {
        v0 = vmemu(r0++#1)
    }
    {
        v1 = vmemu(r1+#0)
        r1 = add(r1, r4)
    }
    {
        v0.qf32 = vsub(v0.sf, v1.sf)   /* vc0 */
        v1 = vmemu(r0++#1)
    }
    {
        v2 = vmemu(r1+#0)
        r1 = add(r1, r4)
        v0.sf = v0.qf32
    }
    {
        v1.qf32 = vsub(v1.sf, v2.sf)   /* vc1 */
        v2 = vmemu(r0++#1)
    }
    {
        v3 = vmemu(r1+#0)
        r1 = add(r1, r4)
        v1.sf = v1.qf32
    }
    {
        v2.qf32 = vsub(v2.sf, v3.sf)   /* vc2 */
        v3 = vmemu(r0++#1)
    }
    {
        v4 = vmemu(r1+#0)
        r1 = add(r1, r4)
        v2.sf = v2.qf32
    }
    {
        v3.qf32 = vsub(v3.sf, v4.sf)   /* vc3 */
        v4 = vand(v0, v20)
        v5 = vand(v1, v20)
    }
    {
        v3.sf = v3.qf32
        v4.w = vmax(v4.w, v5.w)
        v6 = vand(v2, v20)
    }
    {
        v7 = vand(v3, v20)
    }
    {
        v6.w = vmax(v6.w, v7.w)
    }
    .irp rot, r8, r9, r10, r11, r12
    {
        v5 = vror(v4, \rot)
    }
    {
        v7 = vror(v6, \rot)
        v4.w = vmax(v4.w, v5.w)
    }
    {
        v6.w = vmax(v6.w, v7.w)
    }
    .endr
    {
        v8 = vmux(q3, v4, v6)
    }
    {
        v8.qf32 = vmpy(v8.sf, v21.sf)  /* sv = av / 7.5f */
    }
    {
        v8.sf = v8.qf32
    }
    {
        q0 = vcmp.gt(v8.sf, v28.sf)
    }
    {
        v8 = vmux(q0, v28, v8)
    }
    {
        v8.qf32 = vadd(v8.sf, v27.sf)
        v9.qf32 = vadd(v8.sf, v27.sf)
    }
    {
        v10.hf = v9:8.qf32
    }
    {
        v11.h = vdeal(v10.h)
    }
    {
        v9:8.qf32 = vmpy(v10.hf, v29.hf)
    }
    {
        v8.sf = v8.qf32
    }
    {
        r6 = vextract(v11, r13)
    }
    {
        r7 = vextract(v11, r9)
    }
    {
        memh(r3++#2) = r6
    }
    {
        memh(r3++#2) = r7
    }
    C3_RCP3_POS v8, v10, v11
    {
        r14 = vextract(v10, r13)
    }
    {
        r15 = vextract(v10, r8)
    }
    {
        v10 = vsplat(r14)
        v11 = vsplat(r15)
    }
    /* q = clamp(RNE(vc * iv + 7.5f), 0, 15) for 4 vectors */
    C3_QUANT1_V4 v0, v10
    C3_QUANT1_V4 v1, v10
    C3_QUANT1_V4 v2, v11
    C3_QUANT1_V4 v3, v11
    {
        v4.h = vpack(v1.w, v0.w):sat
    }
    {
        v6.h = vpack(v3.w, v2.w):sat
    }
    {
        v4.b = vpack(v6.h, v4.h):sat   /* 128 nibbles in bytes [0..15] */
    }
    {
        v5.b = vdeal(v4.b)             /* bytes 0..63 = even, bytes 64..127 = odd */
    }
    {
        v6 = vror(v5, r8)              /* bytes 0..63 = odd */
    }
    {
        v6.h = vasl(v6.h, r12)         /* odd << 4 (no carry since high nibble is 0!) */
    }
    .if \half == 0
    {
        v18 = vor(v5, v6)              /* bytes 0..63 = packed groups 0..1 */
    }
    .else
    {
        v19 = vor(v5, v6)              /* bytes 0..63 = packed groups 2..3 */
    }
    .endif
    .endr
{
    v19 = vror(v19, r8)                /* bytes 64..127 = packed groups 2..3 */
}
{
    v18 = vmux(q3, v18, v19)           /* 128 packed bytes = 256 int4 values! */
}
{
    vmemu(r2++#1) = v18
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_kv_quant_v4_g64_512_v81, .-q4_hvx_kv_quant_v4_g64_512_v81
