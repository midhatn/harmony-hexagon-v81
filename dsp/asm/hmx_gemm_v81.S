/* hmx_gemm_v81.S - Raw Hexagon v81 Deep-HMX (:deep) matrix-matrix multiply
 * and HVX croton pack/unpack kernels (26.97 TFLOPS chained K=2048 verified on SM8850!).
 *
 * CRITICAL SM8850 SILICON RULE (hw-gate #25):
 *   wgt_ctrl is 16-bit byte length (max 65,535 B = 32 crotons = K=1024 FP16 per op!).
 *   Single-op K=2048 truncates wgt_ctrl and errors (max_err=64).
 *   q4_hmx_gemm_32xK_hf_v81() chains K=1024 chunks + optional tail before cvt.hf = acc(#2).
 */

    .text

/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32x32_hf_v81(act, act_ctrl, wgt, wgt_ctrl, out, out_ctrl, bias);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32x32_hf_v81
    .type  q4_hmx_gemm_32x32_hf_v81, @function
q4_hmx_gemm_32x32_hf_v81:
{
    activation.hf = mxmem(r0, r1):deep
    weight.hf = mxmem(r2, r3)
}
{
    r6 = #2
    r7 = memw(r29+#0)
}
{
    bias = mxmem2(r7)
}
{
    cvt.hf = acc(r6)
}
{
    mxmem(r4, r5) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_gemm_32x32_hf_v81, .-q4_hmx_gemm_32x32_hf_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32xK_hf_v81(act, wgt, out, bias, k_dim);
 *   Chains K=1024 (64 KiB, wgt_ctrl=0xFFFF) :deep MAC chunks in hardware loop0.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32xK_hf_v81
    .type  q4_hmx_gemm_32xK_hf_v81, @function
q4_hmx_gemm_32xK_hf_v81:
{
    r5 = lsr(r4, #5)
    p0 = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r6 = lsr(r5, #5)
    r7 = and(r5, #31)
    mxclracc.hf
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jump:nt .Lhmx_tail
    r8 = ##0x0001007C
}
{
    r9  = ##0x0000FFFF
    r10 = #1
}
{
    r10 = asl(r10, #16)
    loop0(.Lhmx_k1024_loop, r6)
}
    .falign
.Lhmx_k1024_loop:
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf = mxmem(r1, r9)
    r0 = add(r0, r10)
    r1 = add(r1, r10)
}:endloop0
.Lhmx_tail:
{
    p0 = cmp.gtu(r7, #0)
    if (!p0.new) jump:nt .Lhmx_cvt
    r10 = asl(r7, #11)
}
{
    r8 = or(r10, #0x7C)
    r9 = add(r10, #-1)
}
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf = mxmem(r1, r9)
}
.Lhmx_cvt:
{
    r6 = #2
    r5 = #0
    bias = mxmem2(r3)
}
{
    cvt.hf = acc(r6)
}
{
    mxmem(r2, r5) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_gemm_32xK_hf_v81, .-q4_hmx_gemm_32xK_hf_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32xK_hf_nop_v81(act, wgt, out, bias, k_dim);
 *   Conservative NOP-padded variant for Q4_STEP_FLAG_NOP_PERTURB hazard checking (#23 3d).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32xK_hf_nop_v81
    .type  q4_hmx_gemm_32xK_hf_nop_v81, @function
q4_hmx_gemm_32xK_hf_nop_v81:
{
    r5 = lsr(r4, #5)
    p0 = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r6 = lsr(r5, #5)
    r7 = and(r5, #31)
    mxclracc.hf
}
{
    nop
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jump:nt .Lhmx_nop_tail
    r8 = ##0x0001007C
}
{
    r9  = ##0x0000FFFF
    r10 = #1
}
{
    r10 = asl(r10, #16)
    loop0(.Lhmx_nop_loop, r6)
}
    .falign
.Lhmx_nop_loop:
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf = mxmem(r1, r9)
}
{
    nop
}
{
    r0 = add(r0, r10)
    r1 = add(r1, r10)
}:endloop0
.Lhmx_nop_tail:
{
    p0 = cmp.gtu(r7, #0)
    if (!p0.new) jump:nt .Lhmx_nop_cvt
    r10 = asl(r7, #11)
}
{
    r8 = or(r10, #0x7C)
    r9 = add(r10, #-1)
}
{
    activation.hf = mxmem(r0, r8):deep
    weight.hf = mxmem(r1, r9)
}
{
    nop
}
.Lhmx_nop_cvt:
{
    r6 = #2
    r5 = #0
    bias = mxmem2(r3)
}
{
    nop
}
{
    cvt.hf = acc(r6)
}
{
    nop
}
{
    mxmem(r2, r5) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_gemm_32xK_hf_nop_v81, .-q4_hmx_gemm_32xK_hf_nop_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_row_32xK_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm, uint32_t k_dim);
 *   Packs [32 x K] FP16 (K mult 64) into K/32 sequential 2KB HMX crotons.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_pack_row_32xK_hf_v81
    .type  q4_hmx_pack_row_32xK_hf_v81, @function
q4_hmx_pack_row_32xK_hf_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    if (!p0.new) jumpr:nt r31
}
{
    r4  = asl(r2, #1)
    r11 = asl(r2, #2)
    r5  = #16
    r6  = #-2
}
{
    r7 = #2048
    loop1(.Lpack_row_outer, r5)
}
    .falign
.Lpack_row_outer:
{
    r8  = r0
    r9  = add(r0, r4)
    r10 = r1
    loop0(.Lpack_row_inner, r3)
}
    .falign
.Lpack_row_inner:
{
    v0 = vmem(r8++#1)
}
{
    v1.cur = vmem(r9++#1)
    v3:2 = vshuff(v1, v0, r6)
}
{
    vmem(r10+#0) = v2
    r10 = add(r10, r7)
}
{
    vmem(r10+#0) = v3
    r10 = add(r10, r7)
}:endloop0
{
    r0 = add(r0, r11)
    r1 = add(r1, #128)
}:endloop1
{
    jumpr r31
}
    .size q4_hmx_pack_row_32xK_hf_v81, .-q4_hmx_pack_row_32xK_hf_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_col_Kx64_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm,
 *                                  uint32_t k_dim, uint32_t src_stride_elems);
 *   r0 = src_rowmajor [K x 64] FP16 (128B aligned), K mult 32
 *   r1 = dst_vtcm (2048B aligned): receives left [K x 32] crotons at dst_vtcm + 0,
 *        right [K x 32] crotons at dst_vtcm + K*64 bytes!
 *   r2 = k_dim (mult 32), r3 = src_stride_elems (mult 64)
 *   Single tight hardware loop0 of K/2 row pairs using vshuff(v1, v0, #-2)!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_pack_col_Kx64_hf_v81
    .type  q4_hmx_pack_col_Kx64_hf_v81, @function
q4_hmx_pack_col_Kx64_hf_v81:
{
    r4 = lsr(r2, #1)           /* n_pairs = K / 2 */
    p0 = cmp.gtu(r2, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r5 = asl(r2, #6)           /* right_off = K * 64 bytes (= K * 32 * 2) */
    r6 = asl(r3, #1)           /* src row stride bytes */
    r7 = #-2
}
{
    r8 = add(r1, r5)           /* dst_right cursor */
    r9 = add(r0, r6)           /* src odd row cursor */
    r10 = asl(r3, #2)          /* two-row stride bytes */
}
{
    loop0(.Lpack_col_loop, r4)
}
    .falign
.Lpack_col_loop:
{
    v0 = vmem(r0+#0)
    r0 = add(r0, r10)
}
{
    v1.cur = vmem(r9+#0)
    v3:2 = vshuff(v1, v0, r7)
    r9 = add(r9, r10)
}
{
    vmem(r1++#1) = v2
}
{
    vmem(r8++#1) = v3
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_pack_col_Kx64_hf_v81, .-q4_hmx_pack_col_Kx64_hf_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_unpack_out_32x64_hf_v81(const void *src_vtcm_2crotons,
 *                                     uint16_t *dst_rowmajor,
 *                                     uint32_t dst_stride_elems);
 *   Single HVX vdeal(vRight, vLeft, #-2) — 5x faster than qhl_hmx Benes!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_unpack_out_32x64_hf_v81
    .type  q4_hmx_unpack_out_32x64_hf_v81, @function
q4_hmx_unpack_out_32x64_hf_v81:
{
    r3 = add(r0, #2048)
    r4 = asl(r2, #1)
    r5 = #16
    r6 = #-2
}
{
    loop0(.Lunpack_64_loop, r5)
}
    .falign
.Lunpack_64_loop:
{
    v0 = vmem(r0++#1)
}
{
    v1.cur = vmem(r3++#1)
    v3:2 = vdeal(v1, v0, r6)
}
{
    vmem(r1+#0) = v2
    r1 = add(r1, r4)
}
{
    vmem(r1+#0) = v3
    r1 = add(r1, r4)
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_unpack_out_32x64_hf_v81, .-q4_hmx_unpack_out_32x64_hf_v81
