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
 * Bare-metal vdeal(v1, v0, #-4) FWHT-64/128/512 + quant_i8_sum + C2 fused
 * SwiGLU+FWHT-512+quant_i8_sum kernels (0 B stack frame, 0 spills, 0 calls,
 * 0 banned IEEE ops, --strict-qf32-phi clean).
 *
 * Exact 6-bit cyclic rotation identity for 64-float Sylvester FWHT on (va, vb):
 *   6 iterations of:
 *     (va, vb) = (va + vb, va - vb)
 *     vdeal(vb, va, #-4)   [rotates 6-bit index (b5..b0) -> (b0,b5..b1)]
 *   butterflies all 6 bits (b5, b0, b1, b2, b3, b4) and lands back in EXACT
 *   identity order [0..63] with ZERO unscramble, ZERO vror, ZERO vmux!
 * --------------------------------------------------------------------------- */
    .section .rodata
    .p2align 7
.Lfwht_shl_32:
    .word 31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,16
    .word 15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0

.macro FWHT64_PAIR va, vb, t0, t1, rm4
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    vdeal(\vb, \va, \rm4)
}
.endm

/* Butterfly 2 vectors in-place: (va, vb) = (va + vb, va - vb) */
.macro BFLY_PAIR va, vb, t0, t1
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
.endm

/* Butterfly 2 vectors AND update running integer abs-max vmax (NG-ISA-01 safe) */
.macro BFLY_PAIR_AMAX va, vb, t0, t1, vabs, vmax
{
    \t0\().qf32 = vadd(\va\().sf, \vb\().sf)
    \t1\().qf32 = vsub(\va\().sf, \vb\().sf)
}
{
    \va\().sf = \t0\().qf32
    \vb\().sf = \t1\().qf32
}
{
    \t0 = vand(\va, \vabs)
    \t1 = vand(\vb, \vabs)
}
{
    \vmax\().w = vmax(\vmax\().w, \t0\().w)
}
{
    \vmax\().w = vmax(\vmax\().w, \t1\().w)
}
.endm

/* Unpack 32 sign bits from *r_sign++ and XOR into dst (4 ops, predicate-free) */
.macro APPLY_SIGN_1 dst, r_sign, r_tmp, t0, vshl, vsign
{
    \r_tmp = memw(\r_sign++#4)
}
{
    \t0 = vsplat(\r_tmp)
}
{
    \t0\().w = vasl(\t0\().w, \vshl\().w)
}
{
    \t0 = vand(\t0, \vsign)
}
{
    \dst = vxor(\dst, \t0)
}
.endm

/* Exact IEEE-754 127.0f / amax via sfrecipa (input r_amax, output r_inv; clobbers r4..r11, p0) */
.macro SFRECIPA_127 r_amax, r_inv
{
    r14 = ##0x42FE0000         /* 127.0f */
}
{
    r5 = ##0x3F800000          /* 1.0f */
}
{
    r9 = sffixupn(r14, \r_amax)
    r10, p0 = sfrecipa(r14, \r_amax)
}
{
    r7 = r5
    r8 = r5
    r11 = sffixupd(r14, \r_amax)
}
{
    \r_inv = and(r9, ##0x80000000)
    r4 = r9
    r7 -= sfmpy(r11, r10):lib
}
{
    r10 += sfmpy(r7, r10):lib
}
{
    \r_inv += sfmpy(r9, r10):lib
    r8 -= sfmpy(r11, r10):lib
}
{
    r4 -= sfmpy(r11, \r_inv):lib
    r10 += sfmpy(r8, r10):lib
}
{
    \r_inv += sfmpy(r4, r10):lib
}
{
    r9 -= sfmpy(\r_inv, r11):lib
}
{
    \r_inv += sfmpy(r9, r10, p0):scale
}
.endm

/* Quantize 4 float vectors (va,vb,vc,vd) -> 1 int8 vector, store to *r_q++, accumulate vsum */
.macro QUANT4_I8_SUM va, vb, vc, vd, r_q, vinv, vmagic, vhi, vlo, vones, vsum, t0, t1, t2, t3, is_endloop=0
{
    \t0\().qf32 = vmpy(\va\().sf, \vinv\().sf)
}
{
    \t1\().qf32 = vmpy(\vb\().sf, \vinv\().sf)
    \t0\().qf32 = vadd(\t0\().qf32, \vmagic\().sf)
}
{
    \t2\().qf32 = vmpy(\vc\().sf, \vinv\().sf)
    \t1\().qf32 = vadd(\t1\().qf32, \vmagic\().sf)
    \t0\().sf   = \t0\().qf32
}
{
    \t3\().qf32 = vmpy(\vd\().sf, \vinv\().sf)
    \t2\().qf32 = vadd(\t2\().qf32, \vmagic\().sf)
    \t1\().sf   = \t1\().qf32
}
{
    \t3\().qf32 = vadd(\t3\().qf32, \vmagic\().sf)
    \t2\().sf   = \t2\().qf32
    \t0\().w    = vsub(\t0\().w, \vmagic\().w)
}
{
    \t3\().sf   = \t3\().qf32
    \t1\().w    = vsub(\t1\().w, \vmagic\().w)
    \t0\().w    = vmin(\t0\().w, \vhi\().w)
}
{
    \t2\().w    = vsub(\t2\().w, \vmagic\().w)
    \t1\().w    = vmin(\t1\().w, \vhi\().w)
    \t0\().w    = vmax(\t0\().w, \vlo\().w)
}
{
    \t3\().w    = vsub(\t3\().w, \vmagic\().w)
    \t2\().w    = vmin(\t2\().w, \vhi\().w)
    \t1\().w    = vmax(\t1\().w, \vlo\().w)
}
{
    \t3\().w    = vmin(\t3\().w, \vhi\().w)
    \t2\().w    = vmax(\t2\().w, \vlo\().w)
}
{
    \t3\().w    = vmax(\t3\().w, \vlo\().w)
    \t0\().h    = vpacke(\t1\().w, \t0\().w)
}
{
    \t2\().h    = vpacke(\t3\().w, \t2\().w)
}
{
    \t0\().b    = vpacke(\t2\().h, \t0\().h)
}
.if \is_endloop
{
    \vsum\().w += vrmpy(\t0\().b, \vones\().b)
    vmem(\r_q++#1) = \t0
}:endloop0
.else
{
    \vsum\().w += vrmpy(\t0\().b, \vones\().b)
    vmem(\r_q++#1) = \t0
}
.endif
.endm

/* Single-vector SiLU(gate) * up (+ optional pre-sign) -> dst
 * Constants: v20=shl_32, v21=40.0f, v22=0x80000000, v23=1/ln2, v24=1.5*2^23,
 *            v25=-ln2_hi, v26=-ln2_lo, v27=0.5f, v28=1/6, v29=1/24, v30=1/120, v31=1.0f
 * Scalar:    r12=0x7EF311C3, r13=#23, r14=0x7FFFFFFF (v19=s_abs_mask computed inline via vnot(v22))
 * Scratch:   v16, v17, v18, v19
 */
.macro SILU_MUL_1 dst, r_g, r_u, r_sgn, has_sgn
{
    \dst = vmem(\r_g++#1)       /* x = gate */
    v19 = vnot(v22)             /* 0x7FFFFFFF abs mask */
}
{
    v16 = vand(\dst, v19)       /* |x| */
    v17 = vand(\dst, v22)       /* sign(x) */
}
{
    v16.w = vmin(v16.w, v21.w)  /* min(|x|, 40.0f) */
    v17 = vxor(v17, v22)        /* sign(-x) */
}
{
    v16 = vor(v16, v17)         /* t = clamp(-x, -40, 40) */
}
{
    v17.qf32 = vmpy(v16.sf, v23.sf)   /* t * 1/ln2 */
}
{
    v17.qf32 = vadd(v17.qf32, v24.sf) /* + 1.5*2^23 */
}
{
    v17.sf = v17.qf32                 /* k_magic */
}
{
    v18.qf32 = vsub(v17.sf, v24.sf)   /* n_f */
    v17.w = vsub(v17.w, v24.w)        /* n_int */
}
{
    v18.sf = v18.qf32
    v17.w = vasl(v17.w, r13)          /* n_int << 23 */
}
{
    v19.qf32 = vmpy(v18.sf, v25.sf)   /* -n * ln2_hi */
    v17.w = vadd(v17.w, v31.w)        /* 2^n = (n+127)<<23 */
}
{
    v18.qf32 = vmpy(v18.sf, v26.sf)   /* -n * ln2_lo */
    v16.qf32 = vadd(v19.qf32, v16.sf) /* t - n*ln2_hi */
}
{
    v18.sf = v18.qf32
}
{
    v16.qf32 = vadd(v16.qf32, v18.sf) /* f = t - n*ln2 */
}
{
    v16.sf = v16.qf32
}
    /* Horner exp(f) = 1 + f*(1 + f*(1/2 + f*(1/6 + f*(1/24 + f/120)))) */
{
    v18.qf32 = vmpy(v16.sf, v30.sf)   /* f/120 */
}
{
    v18.qf32 = vadd(v18.qf32, v29.sf) /* + 1/24 */
}
{
    v18.sf = v18.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v16.sf)
}
{
    v18.qf32 = vadd(v18.qf32, v28.sf) /* + 1/6 */
}
{
    v18.sf = v18.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v16.sf)
}
{
    v18.qf32 = vadd(v18.qf32, v27.sf) /* + 1/2 */
}
{
    v18.sf = v18.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v16.sf)
}
{
    v18.qf32 = vadd(v18.qf32, v31.sf) /* + 1 */
}
{
    v18.sf = v18.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v16.sf)
}
{
    v18.qf32 = vadd(v18.qf32, v31.sf) /* poly(f) */
}
{
    v18.sf = v18.qf32
}
{
    v16.qf32 = vmpy(v18.sf, v17.sf)   /* exp(-x) = poly(f) * 2^n */
}
{
    v16.qf32 = vadd(v16.qf32, v31.sf) /* d = 1 + exp(-x) */
    v19 = vsplat(r12)                 /* 0x7EF311C3 */
}
{
    v16.sf = v16.qf32
}
{
    v17.w = vsub(v19.w, v16.w)        /* y0 = 0x7EF311C3 - d_bits (~4.5% rel err) */
}
    /* Factored NR (C4): e0 = 1 - d*y0, y1 = y0*(1+e0), e1 = e0*e0, y2 = y1*(1+e1),
     * e2 = e1*e1, sigmoid = y2*(1+e2) -> residual e0^8 <= 1.7e-11 (24-bit exact)! */
{
    v18.qf32 = vmpy(v16.sf, v17.sf)   /* d * y0 */
}
{
    v18.sf = v18.qf32
}
{
    v16.qf32 = vsub(v31.sf, v18.sf)   /* e0 = 1 - d*y0 */
}
{
    v16.sf = v16.qf32
}
{
    v18.qf32 = vmpy(v17.sf, v16.sf)   /* y0 * e0 */
}
{
    v19.qf32 = vmpy(v16.sf, v16.sf)   /* e1 = e0^2 */
    v17.qf32 = vadd(v18.qf32, v17.sf) /* y1 = y0 + y0*e0 */
}
{
    v17.sf = v17.qf32
    v19.sf = v19.qf32
}
{
    v18.qf32 = vmpy(v17.sf, v19.sf)   /* y1 * e1 */
}
{
    v16.qf32 = vmpy(v19.sf, v19.sf)   /* e2 = e1^2 */
    v17.qf32 = vadd(v18.qf32, v17.sf) /* y2 = y1 + y1*e1 */
}
{
    v17.sf = v17.qf32
    v16.sf = v16.qf32
}
{
    v18.qf32 = vmpy(v17.sf, v16.sf)   /* y2 * e2 */
    v16 = vmem(\r_u++#1)              /* load up vector overlapped! */
}
{
    v17.qf32 = vadd(v18.qf32, v17.sf) /* sigmoid(x) */
}
{
    v17.sf = v17.qf32
}
{
    v18.qf32 = vmpy(\dst\().sf, v17.sf) /* SiLU(x) = x * sigmoid(x) */
}
{
    v18.sf = v18.qf32
}
{
    v18.qf32 = vmpy(v18.sf, v16.sf)   /* SiLU(x) * up */
}
{
    \dst\().sf = v18.qf32
}
.endm

    .text
    .p2align 5
    .globl q4_hvx_fwht64_f32_v81
    .type  q4_hvx_fwht64_f32_v81, @function
q4_hvx_fwht64_f32_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
    r2 = #-4
    r3 = ##0x3E000000          /* 0.125f = 1/sqrt(64) exact */
}
{
    v27 = vsplat(r3)
    r4 = add(r0, #0)           /* write cursor */
    p1 = cmp.gtu(r1, #1)
    r5 = add(r1, #-1)
}
{
    v0 = vmem(r0++#1)          /* preload block 0 */
    if (!p1) jump:nt .Lfwht64_single
}
{
    v1 = vmem(r0++#1)
    loop0(.Lfwht64_pipe, r5)
}
    /* Block 0 runs un-pipelined? No: run block 0..N-2 loading block k+1 on vdeal! */
    .falign
.Lfwht64_pipe:
    /* Stage 0..3: butterfly (v0,v1); Stages 4..5 overlap loads of next (v2,v3) */
{
    v4.qf32 = vadd(v0.sf, v1.sf)
    v5.qf32 = vsub(v0.sf, v1.sf)
}
{
    v0.sf = v4.qf32
    v1.sf = v5.qf32
}
{
    vdeal(v1, v0, r2)
}
{
    v4.qf32 = vadd(v0.sf, v1.sf)
    v5.qf32 = vsub(v0.sf, v1.sf)
}
{
    v0.sf = v4.qf32
    v1.sf = v5.qf32
}
{
    vdeal(v1, v0, r2)
}
{
    v4.qf32 = vadd(v0.sf, v1.sf)
    v5.qf32 = vsub(v0.sf, v1.sf)
}
{
    v0.sf = v4.qf32
    v1.sf = v5.qf32
}
{
    vdeal(v1, v0, r2)
}
{
    v4.qf32 = vadd(v0.sf, v1.sf)
    v5.qf32 = vsub(v0.sf, v1.sf)
}
{
    v0.sf = v4.qf32
    v1.sf = v5.qf32
}
{
    vdeal(v1, v0, r2)
}
{
    v4.qf32 = vadd(v0.sf, v1.sf)
    v5.qf32 = vsub(v0.sf, v1.sf)
    v2 = vmem(r0++#1)          /* next block v0 */
}
{
    v0.sf = v4.qf32
    v1.sf = v5.qf32
}
{
    vdeal(v1, v0, r2)
    v3 = vmem(r0++#1)          /* next block v1 */
}
{
    v4.qf32 = vadd(v0.sf, v1.sf)
    v5.qf32 = vsub(v0.sf, v1.sf)
}
{
    v0.sf = v4.qf32
    v1.sf = v5.qf32
}
{
    vdeal(v1, v0, r2)
}
{
    v4.qf32 = vmpy(v0.sf, v27.sf)
}
{
    v5.qf32 = vmpy(v1.sf, v27.sf)
    v0.sf = v4.qf32
}
{
    v1.sf = v5.qf32
    vmem(r4++#1) = v0
}
{
    vmem(r4++#1) = v1
    v0 = v2
    v1 = v3
}:endloop0
    /* Final block (already in v0, v1) */
{
    jump .Lfwht64_tail
}
.Lfwht64_single:
{
    v1 = vmem(r0++#1)
}
.Lfwht64_tail:
    FWHT64_PAIR v0, v1, v4, v5, r2
{
    v4.qf32 = vmpy(v0.sf, v27.sf)
}
{
    v5.qf32 = vmpy(v1.sf, v27.sf)
    v0.sf = v4.qf32
}
{
    v1.sf = v5.qf32
    vmem(r4++#1) = v0
}
{
    vmem(r4++#1) = v1
    jumpr r31
}
    .size q4_hvx_fwht64_f32_v81, .-q4_hvx_fwht64_f32_v81

/* =========================================================================
 * void q4_hvx_fwht128_presign_asm_v81(float *x, const uint8_t *in_signs,
 *                                     uint32_t n_blocks)
 *   Single-pass register-resident (v0..v3) pre-sign + FWHT-128 (H_128/sqrt(128)).
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fwht128_presign_asm_v81
    .type  q4_hvx_fwht128_presign_asm_v81, @function
q4_hvx_fwht128_presign_asm_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.eq(r1, #0)
    r3 = #-4
}
{
    r4 = ##0x3DB504F3          /* 1 / sqrt(128) = 0.08838834764831845f */
    r5 = add(pc, ##.Lfwht_shl_32@PCREL)
}
{
    v27 = vsplat(r4)
    v28 = vmem(r5+#0)          /* [31..0] */
    r6 = ##0x80000000
}
{
    v29 = vsplat(r6)
    r7 = r0                    /* write cursor */
    if (p1) jump:nt .Lf128p_nosgn
}
{
    loop0(.Lf128p_sgn_loop, r2)
}
    .falign
.Lf128p_sgn_loop:
{
    v0 = vmem(r0++#1)
    r8 = memw(r1++#4)
}
{
    v1 = vmem(r0++#1)
    v16 = vsplat(r8)
    r9 = memw(r1++#4)
}
{
    v2 = vmem(r0++#1)
    v17 = vsplat(r9)
    v16.w = vasl(v16.w, v28.w)
    r8 = memw(r1++#4)
}
{
    v3 = vmem(r0++#1)
    v18 = vsplat(r8)
    v17.w = vasl(v17.w, v28.w)
    r9 = memw(r1++#4)
}
{
    v19 = vsplat(r9)
    v18.w = vasl(v18.w, v28.w)
    v16 = vand(v16, v29)
}
{
    v19.w = vasl(v19.w, v28.w)
    v17 = vand(v17, v29)
    v0 = vxor(v0, v16)
}
{
    v18 = vand(v18, v29)
    v1 = vxor(v1, v17)
}
{
    v19 = vand(v19, v29)
    v2 = vxor(v2, v18)
}
{
    v3 = vxor(v3, v19)
}
    FWHT64_PAIR v0, v1, v16, v17, r3
    FWHT64_PAIR v2, v3, v16, v17, r3
    BFLY_PAIR   v0, v2, v16, v17
    BFLY_PAIR   v1, v3, v16, v17
{
    v16.qf32 = vmpy(v0.sf, v27.sf)
}
{
    v17.qf32 = vmpy(v1.sf, v27.sf)
    v0.sf = v16.qf32
}
{
    v18.qf32 = vmpy(v2.sf, v27.sf)
    v1.sf = v17.qf32
    vmem(r7++#1) = v0
}
{
    v19.qf32 = vmpy(v3.sf, v27.sf)
    v2.sf = v18.qf32
    vmem(r7++#1) = v1
}
{
    v3.sf = v19.qf32
    vmem(r7++#1) = v2
}
{
    vmem(r7++#1) = v3
}:endloop0
{
    jumpr r31
}
.Lf128p_nosgn:
{
    loop0(.Lf128p_ns_loop, r2)
}
    .falign
.Lf128p_ns_loop:
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r0++#1)
}
{
    v2 = vmem(r0++#1)
}
{
    v3 = vmem(r0++#1)
}
    FWHT64_PAIR v0, v1, v16, v17, r3
    FWHT64_PAIR v2, v3, v16, v17, r3
    BFLY_PAIR   v0, v2, v16, v17
    BFLY_PAIR   v1, v3, v16, v17
{
    v16.qf32 = vmpy(v0.sf, v27.sf)
}
{
    v17.qf32 = vmpy(v1.sf, v27.sf)
    v0.sf = v16.qf32
}
{
    v18.qf32 = vmpy(v2.sf, v27.sf)
    v1.sf = v17.qf32
    vmem(r7++#1) = v0
}
{
    v19.qf32 = vmpy(v3.sf, v27.sf)
    v2.sf = v18.qf32
    vmem(r7++#1) = v1
}
{
    v3.sf = v19.qf32
    vmem(r7++#1) = v2
}
{
    vmem(r7++#1) = v3
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_fwht128_presign_asm_v81, .-q4_hvx_fwht128_presign_asm_v81

/* =========================================================================
 * void q4_hvx_fwht128_postsign_asm_v81(float *x, const uint8_t *out_signs,
 *                                      uint32_t n_blocks)
 *   Single-pass register-resident (v0..v3) FWHT-128 (H_128/sqrt(128)) + post-sign.
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fwht128_postsign_asm_v81
    .type  q4_hvx_fwht128_postsign_asm_v81, @function
q4_hvx_fwht128_postsign_asm_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.eq(r1, #0)
    r3 = #-4
}
{
    r4 = ##0x3DB504F3          /* 1 / sqrt(128) */
    r5 = add(pc, ##.Lfwht_shl_32@PCREL)
}
{
    v27 = vsplat(r4)
    v28 = vmem(r5+#0)
    r6 = ##0x80000000
}
{
    v29 = vsplat(r6)
    r7 = r0
    if (p1) jump:nt .Lf128p_nosgn  /* identical when out_signs == NULL! */
}
{
    loop0(.Lf128q_sgn_loop, r2)
}
    .falign
.Lf128q_sgn_loop:
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r0++#1)
}
{
    v2 = vmem(r0++#1)
}
{
    v3 = vmem(r0++#1)
}
    FWHT64_PAIR v0, v1, v16, v17, r3
    FWHT64_PAIR v2, v3, v16, v17, r3
    BFLY_PAIR   v0, v2, v16, v17
    BFLY_PAIR   v1, v3, v16, v17
{
    v16.qf32 = vmpy(v0.sf, v27.sf)
    r8 = memw(r1++#4)
}
{
    v17.qf32 = vmpy(v1.sf, v27.sf)
    v0.sf = v16.qf32
    r9 = memw(r1++#4)
}
{
    v18.qf32 = vmpy(v2.sf, v27.sf)
    v1.sf = v17.qf32
    r10 = memw(r1++#4)
}
{
    v19.qf32 = vmpy(v3.sf, v27.sf)
    v2.sf = v18.qf32
    r11 = memw(r1++#4)
}
{
    v3.sf = v19.qf32
    v16 = vsplat(r8)
}
{
    v17 = vsplat(r9)
    v16.w = vasl(v16.w, v28.w)
}
{
    v18 = vsplat(r10)
    v17.w = vasl(v17.w, v28.w)
    v16 = vand(v16, v29)
}
{
    v19 = vsplat(r11)
    v18.w = vasl(v18.w, v28.w)
    v17 = vand(v17, v29)
}
{
    v19.w = vasl(v19.w, v28.w)
    v18 = vand(v18, v29)
    v0 = vxor(v0, v16)
}
{
    v19 = vand(v19, v29)
    v1 = vxor(v1, v17)
    vmem(r7++#1) = v0
}
{
    v2 = vxor(v2, v18)
    vmem(r7++#1) = v1
}
{
    v3 = vxor(v3, v19)
    vmem(r7++#1) = v2
}
{
    vmem(r7++#1) = v3
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_fwht128_postsign_asm_v81, .-q4_hvx_fwht128_postsign_asm_v81

/* =========================================================================
 * void q4_hvx_fwht512_presign_asm_v81(float *x, const uint8_t *in_signs,
 *                                     uint32_t n_blocks)
 *   Single-pass 100% register-resident (v0..v15) pre-sign + 9-stage FWHT-512
 *   (H_512 / sqrt(512)) — 3x less L1D/DDR traffic vs C (16 ld + 16 st vs 48+48).
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fwht512_presign_asm_v81
    .type  q4_hvx_fwht512_presign_asm_v81, @function
q4_hvx_fwht512_presign_asm_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    p1 = cmp.eq(r1, #0)
    r3 = #-4
}
{
    r4 = ##0x3D3504F3          /* 1 / sqrt(512) = 0.04419417382415922f */
    r5 = add(pc, ##.Lfwht_shl_32@PCREL)
}
{
    v27 = vsplat(r4)
    v28 = vmem(r5+#0)
    r6 = ##0x80000000
}
{
    v29 = vsplat(r6)
    r7 = r0
    if (p1) jump:nt .Lf512_nosgn
}
{
    loop0(.Lf512_sgn_loop, r2)
}
    .falign
.Lf512_sgn_loop:
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v\idx = vmem(r0++#1)
        r8 = memw(r1++#4)
    }
    {
        v16 = vsplat(r8)
    }
    {
        v16.w = vasl(v16.w, v28.w)
    }
    {
        v16 = vand(v16, v29)
    }
    {
        v\idx = vxor(v\idx, v16)
    }
    .endr
    FWHT64_PAIR v0,  v1,  v16, v17, r3
    FWHT64_PAIR v2,  v3,  v16, v17, r3
    FWHT64_PAIR v4,  v5,  v16, v17, r3
    FWHT64_PAIR v6,  v7,  v16, v17, r3
    FWHT64_PAIR v8,  v9,  v16, v17, r3
    FWHT64_PAIR v10, v11, v16, v17, r3
    FWHT64_PAIR v12, v13, v16, v17, r3
    FWHT64_PAIR v14, v15, v16, v17, r3
    /* Stage 6 (s=2) */
    BFLY_PAIR v0,  v2,  v16, v17
    BFLY_PAIR v1,  v3,  v16, v17
    BFLY_PAIR v4,  v6,  v16, v17
    BFLY_PAIR v5,  v7,  v16, v17
    BFLY_PAIR v8,  v10, v16, v17
    BFLY_PAIR v9,  v11, v16, v17
    BFLY_PAIR v12, v14, v16, v17
    BFLY_PAIR v13, v15, v16, v17
    /* Stage 7 (s=4) */
    BFLY_PAIR v0,  v4,  v16, v17
    BFLY_PAIR v1,  v5,  v16, v17
    BFLY_PAIR v2,  v6,  v16, v17
    BFLY_PAIR v3,  v7,  v16, v17
    BFLY_PAIR v8,  v12, v16, v17
    BFLY_PAIR v9,  v13, v16, v17
    BFLY_PAIR v10, v14, v16, v17
    BFLY_PAIR v11, v15, v16, v17
    /* Stage 8 (s=8) */
    BFLY_PAIR v0,  v8,  v16, v17
    BFLY_PAIR v1,  v9,  v16, v17
    BFLY_PAIR v2,  v10, v16, v17
    BFLY_PAIR v3,  v11, v16, v17
    BFLY_PAIR v4,  v12, v16, v17
    BFLY_PAIR v5,  v13, v16, v17
    BFLY_PAIR v6,  v14, v16, v17
    BFLY_PAIR v7,  v15, v16, v17
    /* Scale once by 1/sqrt(512) overlapped with stores */
{
    v16.qf32 = vmpy(v0.sf, v27.sf)
}
    .irp idx, 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v17.qf32 = vmpy(v\idx\().sf, v27.sf)
        v16.sf = v16.qf32
    }
    {
        vmem(r7++#1) = v16
        v16 = v17
    }
    .endr
{
    v16.sf = v16.qf32
}
{
    vmem(r7++#1) = v16
}:endloop0
{
    jumpr r31
}
.Lf512_nosgn:
{
    loop0(.Lf512_ns_loop, r2)
}
    .falign
.Lf512_ns_loop:
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v\idx = vmem(r0++#1)
    }
    .endr
    FWHT64_PAIR v0,  v1,  v16, v17, r3
    FWHT64_PAIR v2,  v3,  v16, v17, r3
    FWHT64_PAIR v4,  v5,  v16, v17, r3
    FWHT64_PAIR v6,  v7,  v16, v17, r3
    FWHT64_PAIR v8,  v9,  v16, v17, r3
    FWHT64_PAIR v10, v11, v16, v17, r3
    FWHT64_PAIR v12, v13, v16, v17, r3
    FWHT64_PAIR v14, v15, v16, v17, r3
    BFLY_PAIR v0,  v2,  v16, v17
    BFLY_PAIR v1,  v3,  v16, v17
    BFLY_PAIR v4,  v6,  v16, v17
    BFLY_PAIR v5,  v7,  v16, v17
    BFLY_PAIR v8,  v10, v16, v17
    BFLY_PAIR v9,  v11, v16, v17
    BFLY_PAIR v12, v14, v16, v17
    BFLY_PAIR v13, v15, v16, v17
    BFLY_PAIR v0,  v4,  v16, v17
    BFLY_PAIR v1,  v5,  v16, v17
    BFLY_PAIR v2,  v6,  v16, v17
    BFLY_PAIR v3,  v7,  v16, v17
    BFLY_PAIR v8,  v12, v16, v17
    BFLY_PAIR v9,  v13, v16, v17
    BFLY_PAIR v10, v14, v16, v17
    BFLY_PAIR v11, v15, v16, v17
    BFLY_PAIR v0,  v8,  v16, v17
    BFLY_PAIR v1,  v9,  v16, v17
    BFLY_PAIR v2,  v10, v16, v17
    BFLY_PAIR v3,  v11, v16, v17
    BFLY_PAIR v4,  v12, v16, v17
    BFLY_PAIR v5,  v13, v16, v17
    BFLY_PAIR v6,  v14, v16, v17
    BFLY_PAIR v7,  v15, v16, v17
{
    v16.qf32 = vmpy(v0.sf, v27.sf)
}
    .irp idx, 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v17.qf32 = vmpy(v\idx\().sf, v27.sf)
        v16.sf = v16.qf32
    }
    {
        vmem(r7++#1) = v16
        v16 = v17
    }
    .endr
{
    v16.sf = v16.qf32
}
{
    vmem(r7++#1) = v16
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_fwht512_presign_asm_v81, .-q4_hvx_fwht512_presign_asm_v81

/* =========================================================================
 * void q4_hvx_quant_vec_i8_sum_asm_v81(const float *x, uint32_t K,
 *                                      int8_t *q_out, float *scale_out,
 *                                      int32_t *sum_a_out)
 *   Bare-metal symmetric int8 quantizer + exact int32 sum_a (K > 0, K%128 == 0,
 *   x and q_out 128B aligned). NG-ISA-01 safe integer [-127, 127] clamp.
 *   0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_quant_vec_i8_sum_asm_v81
    .type  q4_hvx_quant_vec_i8_sum_asm_v81, @function
q4_hvx_quant_vec_i8_sum_asm_v81:
{
    r6 = lsr(r1, #6)           /* n_64 = K / 64 */
    r7 = r0                    /* scan cursor */
    r8 = ##0x7FFFFFFF
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jumpr:nt r31
    v24 = vsplat(r8)           /* abs mask */
    v2 = #0
}
{
    loop0(.Lqi8s_amax, r6)
}
    .falign
.Lqi8s_amax:
{
    v0 = vmem(r7++#1)
}
{
    v1 = vmem(r7++#1)
    v0 = vand(v0, v24)
}
{
    v1 = vand(v1, v24)
    v2.w = vmax(v2.w, v0.w)
}
{
    v2.w = vmax(v2.w, v1.w)
}:endloop0
    /* 5-step vror reduction */
{
    r7 = #64
    r8 = #32
    r9 = #16
    r10 = #8
}
{
    v3 = vror(v2, r7)
    r11 = #4
    r13 = #0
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
    v3 = vror(v2, r9)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r10)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    v3 = vror(v2, r11)
}
{
    v2.w = vmax(v2.w, v3.w)
}
{
    r12 = vextract(v2, r13)    /* amax */
}
{
    p1 = cmp.eq(r12, #0)
    v0 = #0
    r6 = lsr(r1, #7)           /* ng = K / 128 */
    if (!p1.new) jump:t .Lqi8s_nz
}
{
    r7 = #0
    memw(r3+#0) = r7.new
}
{
    memw(r4+#0) = r7
    loop0(.Lqi8s_z, r6)
}
    .falign
.Lqi8s_z:
{
    vmem(r2++#1) = v0
}:endloop0
{
    jumpr r31
}
.Lqi8s_nz:
{
    r15 = ##0x3C010204         /* 1.0f / 127.0f exact */
}
{
    r15 = sfmpy(r12, r15)      /* sc = amax / 127.0f */
    memw(r3+#0) = r15.new
}
{
    r3 = r4                    /* r3 = sum_a_out */
    r15 = r6                   /* r15 = ng */
}
    SFRECIPA_127 r12, r13      /* r13 = 127.0f / amax */
{
    v24 = vsplat(r13)          /* vinv */
    r7 = ##0x4B400000          /* 1.5 * 2^23 RNE magic */
    r8 = #127
}
{
    v25 = vsplat(r7)           /* vmagic */
    v26 = vsplat(r8)           /* +127 */
    r9 = #-127
}
{
    r10 = ##0x01010101
    v27 = vsplat(r9)           /* -127 */
    v29 = #0                   /* vsum */
}
{
    v28 = vsplat(r10)          /* 0x01010101 */
    loop0(.Lqi8s_quant, r15)
}
    .falign
.Lqi8s_quant:
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r0++#1)
}
{
    v2 = vmem(r0++#1)
}
{
    v3 = vmem(r0++#1)
}
    QUANT4_I8_SUM v0, v1, v2, v3, r2, v24, v25, v26, v27, v28, v29, v4, v5, v6, v7, 1
    /* Reduce v29 -> *r3 (sum_a_out) */
{
    r7 = #64
    r8 = #32
    r9 = #16
    r10 = #8
}
{
    v3 = vror(v29, r7)
    r11 = #4
    r13 = #0
}
{
    v29.w = vadd(v29.w, v3.w)
}
{
    v3 = vror(v29, r8)
}
{
    v29.w = vadd(v29.w, v3.w)
}
{
    v3 = vror(v29, r9)
}
{
    v29.w = vadd(v29.w, v3.w)
}
{
    v3 = vror(v29, r10)
}
{
    v29.w = vadd(v29.w, v3.w)
}
{
    v3 = vror(v29, r11)
}
{
    v29.w = vadd(v29.w, v3.w)
}
{
    r7 = vextract(v29, r13)
}
{
    memw(r3+#0) = r7
    jumpr r31
}
    .size q4_hvx_quant_vec_i8_sum_asm_v81, .-q4_hvx_quant_vec_i8_sum_asm_v81

/* =========================================================================
 * void q4_hvx_swiglu_fwht512_quant_i8_sum_v81(const float *gate_512,
 *                                             const float *up_512,
 *                                             const uint8_t *in_sign_bits_64,
 *                                             int8_t *q_out_512,
 *                                             float *scale_out,
 *                                             int32_t *sum_a_out)
 *   ROADMAP C2 CROWN JEWEL: 100% register-resident (v0..v15) fused
 *     SiLU(gate) * up * pre_sign -> 9-stage vdeal FWHT-512 -> int8 quant + sum_a!
 *   Algebraic cancellation eliminates all 16 vmpy(1/sqrt(512)) ops by folding
 *   1/sqrt(512) into scale_out = amax_raw * (1 / (127 * sqrt(512))) (0x39B671D7).
 *   ZERO intermediate memory traffic, 0 B stack frame, 0 spills, 0 calls,
 *   0 banned IEEE ops, --strict-qf32-phi clean!
 *   Args: r0=gate, r1=up, r2=in_signs (nullable), r3=q_out, r4=scale_out, r5=sum_a_out
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_swiglu_fwht512_quant_i8_sum_v81
    .type  q4_hvx_swiglu_fwht512_quant_i8_sum_v81, @function
q4_hvx_swiglu_fwht512_quant_i8_sum_v81:
    /* Load all 12 SiLU/sign constants into v20..v31 (max 1 ## extender per packet!) */
{
    r6  = add(pc, ##.Lfwht_shl_32@PCREL)
    p1  = cmp.eq(r2, #0)       /* in_signs == NULL? */
}
{
    v20 = vmem(r6+#0)          /* [31..0] sign shift table */
    r7  = ##0x42200000         /* 40.0f clamp */
}
{
    v21 = vsplat(r7)           /* 40.0f */
    r8  = ##0x80000000
}
{
    v22 = vsplat(r8)           /* 0x80000000 */
    r9  = ##0x3FB8AA3B         /* 1 / ln(2) */
}
{
    v23 = vsplat(r9)           /* 1 / ln(2) */
    r10 = ##0x4B400000         /* 1.5 * 2^23 */
}
{
    v24 = vsplat(r10)          /* 1.5 * 2^23 */
    r11 = ##0xBF317200         /* -ln2_hi */
}
{
    v25 = vsplat(r11)          /* -ln2_hi */
    r6  = ##0xB5BFBE8E         /* -ln2_lo */
}
{
    v26 = vsplat(r6)           /* -ln2_lo */
    r7  = ##0x3F000000         /* 0.5f */
}
{
    v27 = vsplat(r7)           /* 0.5f */
    r8  = ##0x3E2AAAAB         /* 1/6 */
}
{
    v28 = vsplat(r8)           /* 1/6 */
    r9  = ##0x3D2AAAAB         /* 1/24 */
}
{
    v29 = vsplat(r9)           /* 1/24 */
    r10 = ##0x3C088889         /* 1/120 */
}
{
    v30 = vsplat(r10)          /* 1/120 */
    r11 = ##0x3F800000         /* 1.0f */
}
{
    v31 = vsplat(r11)          /* 1.0f */
    r12 = ##0x7EF311C3         /* IEEE-754 recip seed */
    r13 = #23
}
    /* Phase 1: 16 vectors SiLU(gate)*up -> v0..v15 (single 16x block for L1I compactness!) */
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    SILU_MUL_1 v\idx, r0, r1, r2, 0
    .endr
    /* Clear scratch qf32 defs (v16..v19) BEFORE conditional branch (--strict-qf32-phi clean!) */
{
    v16 = #0
    v17 = #0
}
{
    v18 = #0
    v19 = #0
    if (p1) jump:nt .Lc2_fwht
}
    /* Optional pre-sign XOR on v0..v15 when in_sign_bits != NULL */
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    APPLY_SIGN_1 v\idx, r2, r6, v16, v20, v22
    .endr
.Lc2_fwht:
    /* Phase 2: 100% in-register 9-stage vdeal FWHT-512 on v0..v15!
     * Keep r3=q_out, r4=scale_out, r5=sum_a_out safe (move r4->r0, r5->r1, r3->r2). */
{
    r0 = r4                    /* scale_out */
    r1 = r5                    /* sum_a_out */
    r2 = r3                    /* q_out */
    r3 = #-4
}
    FWHT64_PAIR v0,  v1,  v16, v17, r3
    FWHT64_PAIR v2,  v3,  v16, v17, r3
    FWHT64_PAIR v4,  v5,  v16, v17, r3
    FWHT64_PAIR v6,  v7,  v16, v17, r3
    FWHT64_PAIR v8,  v9,  v16, v17, r3
    FWHT64_PAIR v10, v11, v16, v17, r3
    FWHT64_PAIR v12, v13, v16, v17, r3
    FWHT64_PAIR v14, v15, v16, v17, r3
    /* Stage 6 (s=2) */
    BFLY_PAIR v0,  v2,  v16, v17
    BFLY_PAIR v1,  v3,  v16, v17
    BFLY_PAIR v4,  v6,  v16, v17
    BFLY_PAIR v5,  v7,  v16, v17
    BFLY_PAIR v8,  v10, v16, v17
    BFLY_PAIR v9,  v11, v16, v17
    BFLY_PAIR v12, v14, v16, v17
    BFLY_PAIR v13, v15, v16, v17
    /* Stage 7 (s=4) */
    BFLY_PAIR v0,  v4,  v16, v17
    BFLY_PAIR v1,  v5,  v16, v17
    BFLY_PAIR v2,  v6,  v16, v17
    BFLY_PAIR v3,  v7,  v16, v17
    BFLY_PAIR v8,  v12, v16, v17
    BFLY_PAIR v9,  v13, v16, v17
    BFLY_PAIR v10, v14, v16, v17
    BFLY_PAIR v11, v15, v16, v17
    /* Stage 8 (s=8) + fused abs-max into v28 (ZERO extra amax pass!) */
{
    r6 = ##0x7FFFFFFF
    v28 = #0
}
{
    v27 = vsplat(r6)           /* abs mask */
}
    BFLY_PAIR_AMAX v0,  v8,  v16, v17, v27, v28
    BFLY_PAIR_AMAX v1,  v9,  v16, v17, v27, v28
    BFLY_PAIR_AMAX v2,  v10, v16, v17, v27, v28
    BFLY_PAIR_AMAX v3,  v11, v16, v17, v27, v28
    BFLY_PAIR_AMAX v4,  v12, v16, v17, v27, v28
    BFLY_PAIR_AMAX v5,  v13, v16, v17, v27, v28
    BFLY_PAIR_AMAX v6,  v14, v16, v17, v27, v28
    BFLY_PAIR_AMAX v7,  v15, v16, v17, v27, v28
    /* Reduce v28 -> r12 = amax_raw (unscaled H_512 abs-max) */
{
    r6 = #64
    r7 = #32
    r8 = #16
    r9 = #8
}
{
    v16 = vror(v28, r6)
    r10 = #4
    r13 = #0
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r7)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r8)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r9)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r10)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    r12 = vextract(v28, r13)   /* amax_raw */
}
    /* Clear v16..v19 before branch so --strict-qf32-phi is 100% clean! */
{
    v16 = #0
    v17 = #0
}
{
    v18 = #0
    v19 = #0
    p1 = cmp.eq(r12, #0)
    if (!p1.new) jump:t .Lc2_nz
}
{
    r6 = #0
    vmem(r2++#1) = v16
}
{
    memw(r0+#0) = r6
    vmem(r2++#1) = v16
}
{
    memw(r1+#0) = r6
    vmem(r2++#1) = v16
}
{
    vmem(r2++#1) = v16
    jumpr r31
}
.Lc2_nz:
    /* Algebraic 1/sqrt(512) cancellation:
     *   scale_out = amax_raw * (1 / (127 * sqrt(512))) = amax_raw * 0x39B671D7
     *   inv       = 127.0f / amax_raw (quantizes unscaled H_512 directly!) */
{
    r15 = ##0x39B671D7         /* 1.0f / (127.0f * sqrt(512.0f)) exact */
}
{
    r15 = sfmpy(r12, r15)
    memw(r0+#0) = r15.new      /* *scale_out */
}
    /* r1=sum_a_out, r2=q_out are untouched by SFRECIPA_127 (clobbers r4..r11, r14, p0) */
    SFRECIPA_127 r12, r13      /* r13 = 127.0f / amax_raw */
{
    v24 = vsplat(r13)          /* vinv */
    r6  = ##0x4B400000         /* 1.5 * 2^23 RNE magic */
    r7  = #127
}
{
    v25 = vsplat(r6)           /* vmagic */
    v26 = vsplat(r7)           /* +127 */
    r8  = #-127
}
{
    r9  = ##0x01010101
    v27 = vsplat(r8)           /* -127 */
    v29 = #0                   /* vsum */
}
{
    v28 = vsplat(r9)           /* 0x01010101 */
}
    /* Phase 3: quantize all 16 resident vectors v0..v15 -> 4 HVX int8 stores + vsum! */
    QUANT4_I8_SUM v0,  v1,  v2,  v3,  r2, v24, v25, v26, v27, v28, v29, v16, v17, v18, v19
    QUANT4_I8_SUM v4,  v5,  v6,  v7,  r2, v24, v25, v26, v27, v28, v29, v16, v17, v18, v19
    QUANT4_I8_SUM v8,  v9,  v10, v11, r2, v24, v25, v26, v27, v28, v29, v16, v17, v18, v19
    QUANT4_I8_SUM v12, v13, v14, v15, r2, v24, v25, v26, v27, v28, v29, v16, v17, v18, v19
    /* Reduce v29 -> *r1 (sum_a_out) */
{
    r6 = #64
    r7 = #32
    r8 = #16
    r9 = #8
}
{
    v16 = vror(v29, r6)
    r10 = #4
    r13 = #0
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r7)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r8)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r9)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r10)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    r6 = vextract(v29, r13)
}
{
    memw(r1+#0) = r6
    jumpr r31
}
    .size q4_hvx_swiglu_fwht512_quant_i8_sum_v81, .-q4_hvx_swiglu_fwht512_quant_i8_sum_v81

/* =========================================================================
 * void q4_hvx_fwht512_quant_i8_sum_v81(const float *x_in,
 *                                      const uint8_t *in_sign_bits,
 *                                      uint32_t n_blocks,
 *                                      float *xrot_tmp,
 *                                      int8_t *q_out,
 *                                      float *scale_out,
 *                                      int32_t *sum_a_out)
 *   Fused pre-sign + unscaled vdeal FWHT-512 + global abs-max + int8 quant + sum_a!
 *   - Eliminates memcpy(xrot, x_in), all 16*n_blocks vmpy(1/sqrt(512)), AND the
 *     entire abs-max scan pass!
 *   - For n_blocks == 1 (512 floats): 100% IN-REGISTER (xrot_tmp untouched!).
 *   - 0 B stack frame, 0 spills, 0 calls, 0 banned IEEE ops, --strict-qf32-phi clean.
 *   Args: r0=x_in, r1=in_signs, r2=n_blocks, r3=xrot_tmp, r4=q_out, r5=scale_out,
 *         memw(r29+#0)=sum_a_out
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fwht512_quant_i8_sum_v81
    .type  q4_hvx_fwht512_quant_i8_sum_v81, @function
q4_hvx_fwht512_quant_i8_sum_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r15 = memw(r29+#0)         /* sum_a_out */
    p1 = cmp.eq(r1, #0)        /* in_signs == NULL? */
}
{
    r6  = add(pc, ##.Lfwht_shl_32@PCREL)
    p2  = cmp.eq(r2, #1)       /* fast 1-block 100% in-register path! */
}
{
    v26 = vmem(r6+#0)          /* [31..0] */
    r7  = ##0x80000000
}
{
    v29 = vsplat(r7)           /* 0x80000000 */
    r8  = ##0x7FFFFFFF
}
{
    v27 = vsplat(r8)           /* 0x7FFFFFFF */
    v28 = #0                   /* running amax_raw */
}
{
    r12 = #-4
    r13 = r3                   /* xrot_tmp write cursor */
    if (!p2) jump:t .Lf5q_multi
}
    /* === Fast n_blocks == 1 path (512 floats 100% resident in v0..v15!) === */
{
    if (p1) jump:nt .Lf5q_1_ns
}
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v\idx = vmem(r0++#1)
        r6 = memw(r1++#4)
    }
    {
        v16 = vsplat(r6)
    }
    {
        v16.w = vasl(v16.w, v26.w)
    }
    {
        v16 = vand(v16, v29)
    }
    {
        v\idx = vxor(v\idx, v16)
    }
    .endr
{
    jump .Lf5q_1_fwht
}
.Lf5q_1_ns:
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v\idx = vmem(r0++#1)
    }
    .endr
.Lf5q_1_fwht:
    FWHT64_PAIR v0,  v1,  v16, v17, r12
    FWHT64_PAIR v2,  v3,  v16, v17, r12
    FWHT64_PAIR v4,  v5,  v16, v17, r12
    FWHT64_PAIR v6,  v7,  v16, v17, r12
    FWHT64_PAIR v8,  v9,  v16, v17, r12
    FWHT64_PAIR v10, v11, v16, v17, r12
    FWHT64_PAIR v12, v13, v16, v17, r12
    FWHT64_PAIR v14, v15, v16, v17, r12
    BFLY_PAIR v0,  v2,  v16, v17
    BFLY_PAIR v1,  v3,  v16, v17
    BFLY_PAIR v4,  v6,  v16, v17
    BFLY_PAIR v5,  v7,  v16, v17
    BFLY_PAIR v8,  v10, v16, v17
    BFLY_PAIR v9,  v11, v16, v17
    BFLY_PAIR v12, v14, v16, v17
    BFLY_PAIR v13, v15, v16, v17
    BFLY_PAIR v0,  v4,  v16, v17
    BFLY_PAIR v1,  v5,  v16, v17
    BFLY_PAIR v2,  v6,  v16, v17
    BFLY_PAIR v3,  v7,  v16, v17
    BFLY_PAIR v8,  v12, v16, v17
    BFLY_PAIR v9,  v13, v16, v17
    BFLY_PAIR v10, v14, v16, v17
    BFLY_PAIR v11, v15, v16, v17
    BFLY_PAIR_AMAX v0,  v8,  v16, v17, v27, v28
    BFLY_PAIR_AMAX v1,  v9,  v16, v17, v27, v28
    BFLY_PAIR_AMAX v2,  v10, v16, v17, v27, v28
    BFLY_PAIR_AMAX v3,  v11, v16, v17, v27, v28
    BFLY_PAIR_AMAX v4,  v12, v16, v17, v27, v28
    BFLY_PAIR_AMAX v5,  v13, v16, v17, v27, v28
    BFLY_PAIR_AMAX v6,  v14, v16, v17, v27, v28
    BFLY_PAIR_AMAX v7,  v15, v16, v17, v27, v28
    /* Move r5->r0 (scale_out), r15->r1 (sum_a_out), r4->r2 (q_out) -> share .Lc2_nz tail! */
{
    r0 = r5
    r1 = r15
    r2 = r4
    r6 = #64
}
{
    r7 = #32
    r8 = #16
    r9 = #8
    v16 = vror(v28, r6)
}
{
    v28.w = vmax(v28.w, v16.w)
    r10 = #4
    r13 = #0
}
{
    v16 = vror(v28, r7)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r8)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r9)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r10)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    r12 = vextract(v28, r13)
}
{
    v16 = #0
    v17 = #0
    p1 = cmp.eq(r12, #0)
    if (!p1.new) jump:t .Lc2_nz
}
{
    r6 = #0
    vmem(r2++#1) = v16
}
{
    memw(r0+#0) = r6
    vmem(r2++#1) = v16
}
{
    memw(r1+#0) = r6
    vmem(r2++#1) = v16
}
{
    vmem(r2++#1) = v16
    jumpr r31
}

    /* === Multi-block path (e.g. K=2048 = 4x512 blocks): fused FWHT-512+amax -> quant+sum === */
.Lf5q_multi:
{
    if (p1) jump:nt .Lf5q_m_ns
}
{
    loop0(.Lf5q_m_sgn_loop, r2)
}
    .falign
.Lf5q_m_sgn_loop:
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v\idx = vmem(r0++#1)
        r6 = memw(r1++#4)
    }
    {
        v16 = vsplat(r6)
    }
    {
        v16.w = vasl(v16.w, v26.w)
    }
    {
        v16 = vand(v16, v29)
    }
    {
        v\idx = vxor(v\idx, v16)
    }
    .endr
    FWHT64_PAIR v0,  v1,  v16, v17, r12
    FWHT64_PAIR v2,  v3,  v16, v17, r12
    FWHT64_PAIR v4,  v5,  v16, v17, r12
    FWHT64_PAIR v6,  v7,  v16, v17, r12
    FWHT64_PAIR v8,  v9,  v16, v17, r12
    FWHT64_PAIR v10, v11, v16, v17, r12
    FWHT64_PAIR v12, v13, v16, v17, r12
    FWHT64_PAIR v14, v15, v16, v17, r12
    BFLY_PAIR v0,  v2,  v16, v17
    BFLY_PAIR v1,  v3,  v16, v17
    BFLY_PAIR v4,  v6,  v16, v17
    BFLY_PAIR v5,  v7,  v16, v17
    BFLY_PAIR v8,  v10, v16, v17
    BFLY_PAIR v9,  v11, v16, v17
    BFLY_PAIR v12, v14, v16, v17
    BFLY_PAIR v13, v15, v16, v17
    BFLY_PAIR v0,  v4,  v16, v17
    BFLY_PAIR v1,  v5,  v16, v17
    BFLY_PAIR v2,  v6,  v16, v17
    BFLY_PAIR v3,  v7,  v16, v17
    BFLY_PAIR v8,  v12, v16, v17
    BFLY_PAIR v9,  v13, v16, v17
    BFLY_PAIR v10, v14, v16, v17
    BFLY_PAIR v11, v15, v16, v17
    BFLY_PAIR_AMAX v0,  v8,  v16, v17, v27, v28
    BFLY_PAIR_AMAX v1,  v9,  v16, v17, v27, v28
    BFLY_PAIR_AMAX v2,  v10, v16, v17, v27, v28
    BFLY_PAIR_AMAX v3,  v11, v16, v17, v27, v28
    BFLY_PAIR_AMAX v4,  v12, v16, v17, v27, v28
    BFLY_PAIR_AMAX v5,  v13, v16, v17, v27, v28
    BFLY_PAIR_AMAX v6,  v14, v16, v17, v27, v28
    BFLY_PAIR_AMAX v7,  v15, v16, v17, v27, v28
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
    {
        vmem(r13++#1) = v\idx
    }
    .endr
{
    vmem(r13++#1) = v15
}:endloop0
{
    jump .Lf5q_m_quant
}
.Lf5q_m_ns:
{
    loop0(.Lf5q_m_ns_loop, r2)
}
    .falign
.Lf5q_m_ns_loop:
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    {
        v\idx = vmem(r0++#1)
    }
    .endr
    FWHT64_PAIR v0,  v1,  v16, v17, r12
    FWHT64_PAIR v2,  v3,  v16, v17, r12
    FWHT64_PAIR v4,  v5,  v16, v17, r12
    FWHT64_PAIR v6,  v7,  v16, v17, r12
    FWHT64_PAIR v8,  v9,  v16, v17, r12
    FWHT64_PAIR v10, v11, v16, v17, r12
    FWHT64_PAIR v12, v13, v16, v17, r12
    FWHT64_PAIR v14, v15, v16, v17, r12
    BFLY_PAIR v0,  v2,  v16, v17
    BFLY_PAIR v1,  v3,  v16, v17
    BFLY_PAIR v4,  v6,  v16, v17
    BFLY_PAIR v5,  v7,  v16, v17
    BFLY_PAIR v8,  v10, v16, v17
    BFLY_PAIR v9,  v11, v16, v17
    BFLY_PAIR v12, v14, v16, v17
    BFLY_PAIR v13, v15, v16, v17
    BFLY_PAIR v0,  v4,  v16, v17
    BFLY_PAIR v1,  v5,  v16, v17
    BFLY_PAIR v2,  v6,  v16, v17
    BFLY_PAIR v3,  v7,  v16, v17
    BFLY_PAIR v8,  v12, v16, v17
    BFLY_PAIR v9,  v13, v16, v17
    BFLY_PAIR v10, v14, v16, v17
    BFLY_PAIR v11, v15, v16, v17
    BFLY_PAIR_AMAX v0,  v8,  v16, v17, v27, v28
    BFLY_PAIR_AMAX v1,  v9,  v16, v17, v27, v28
    BFLY_PAIR_AMAX v2,  v10, v16, v17, v27, v28
    BFLY_PAIR_AMAX v3,  v11, v16, v17, v27, v28
    BFLY_PAIR_AMAX v4,  v12, v16, v17, v27, v28
    BFLY_PAIR_AMAX v5,  v13, v16, v17, v27, v28
    BFLY_PAIR_AMAX v6,  v14, v16, v17, v27, v28
    BFLY_PAIR_AMAX v7,  v15, v16, v17, v27, v28
    .irp idx, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
    {
        vmem(r13++#1) = v\idx
    }
    .endr
{
    vmem(r13++#1) = v15
}:endloop0
.Lf5q_m_quant:
    /* Reduce v28 -> r12 = amax_raw; r0=xrot_tmp, r1=sum_a_out, r2=q_out, r3=ng(4*n_blocks), r13=scale_out */
{
    r0 = r3                    /* xrot_tmp */
    r3 = asl(r2, #2)           /* ng = n_blocks * 4 (each block = 4 x 128 ints) */
    r2 = r4                    /* q_out */
    r1 = r15                   /* sum_a_out */
}
{
    r15 = r5                   /* scale_out */
    r6 = #64
    r7 = #32
    r8 = #16
}
{
    v16 = vror(v28, r6)
    r9 = #8
    r10 = #4
    r13 = #0
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r7)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r8)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r9)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    v16 = vror(v28, r10)
}
{
    v28.w = vmax(v28.w, v16.w)
}
{
    r12 = vextract(v28, r13)   /* amax_raw */
}
{
    v16 = #0
    v17 = #0
    p1 = cmp.eq(r12, #0)
    if (!p1.new) jump:t .Lf5q_m_nz
}
{
    r6 = #0
    memw(r15+#0) = r6.new
}
{
    memw(r1+#0) = r6
    loop0(.Lf5q_m_z, r3)
}
    .falign
.Lf5q_m_z:
{
    vmem(r2++#1) = v16
}:endloop0
{
    jumpr r31
}
.Lf5q_m_nz:
{
    r6 = ##0x39B671D7          /* 1 / (127 * sqrt(512)) */
}
{
    r6 = sfmpy(r12, r6)
    memw(r15+#0) = r6.new      /* *scale_out */
}
    /* r0=xrot_tmp, r1=sum_a_out, r2=q_out, r3=ng are all preserved across SFRECIPA_127! */
    SFRECIPA_127 r12, r13      /* r13 = 127.0f / amax_raw */
{
    v24 = vsplat(r13)          /* vinv */
    r6  = ##0x4B400000
    r7  = #127
}
{
    v25 = vsplat(r6)           /* vmagic */
    v26 = vsplat(r7)           /* +127 */
    r8  = #-127
}
{
    r9  = ##0x01010101
    v27 = vsplat(r8)           /* -127 */
    v29 = #0                   /* vsum */
}
{
    v28 = vsplat(r9)           /* 0x01010101 */
    loop0(.Lf5q_m_qloop, r3)
}
    .falign
.Lf5q_m_qloop:
{
    v0 = vmem(r0++#1)
}
{
    v1 = vmem(r0++#1)
}
{
    v2 = vmem(r0++#1)
}
{
    v3 = vmem(r0++#1)
}
    QUANT4_I8_SUM v0, v1, v2, v3, r2, v24, v25, v26, v27, v28, v29, v4, v5, v6, v7, 1
{
    r6 = #64
    r7 = #32
    r8 = #16
    r9 = #8
}
{
    v16 = vror(v29, r6)
    r10 = #4
    r13 = #0
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r7)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r8)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r9)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    v16 = vror(v29, r10)
}
{
    v29.w = vadd(v29.w, v16.w)
}
{
    r6 = vextract(v29, r13)
}
{
    memw(r1+#0) = r6
    jumpr r31
}
    .size q4_hvx_fwht512_quant_i8_sum_v81, .-q4_hvx_fwht512_quant_i8_sum_v81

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
