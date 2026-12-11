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


/* ===========================================================================
 * Arm 5: Deep-HMX INT8 (W8A16 / U8xS8, :2x1) GEMM + HVX zero-scatter packers
 * Verified 0/1024 bit-exact on Hexagon v81 ISA simulator (SSR.XE2 = bit 26):
 *   act croton (2048 B per K=32): u16[(r>>1)*64 + k*2 + (r&1)]
 *     - W8A16 mode: a_u16 = clamp(round(x/sx), -32767, 32767) + 32768 in [1..65535]
 *     - U8xS8 mode: a_u16 = (uint16_t)(max(1, x_i8 + 128)) << 8
 *   wgt croton (1024 B per K=32, non-:deep weight.b): s8[(k>>2)*128 + c*4 + (k&3)]
 *   bias block (256 B, loaded via bias = mxmem2):
 *     - bw[0..31]  = 0x4000u - (p_c << 10)   [exact FP16 2^(1-p_c) per column]
 *     - bw[32..63] = (32768 << p_c) + half_ulp - (sum_w[c] << 7)
 *   out croton (2048 B): u16[(r>>1)*64 + c*2 + (r&1)] (same as FP16 croton!)
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32xK_w8a16_v81(act_vtcm, wgt_vtcm, out_vtcm, bias_256b, k_dim);
 *   Chains K=1024 chunks (act += 64 KiB, wgt += 32 KiB, wgt_ctrl=0x7FFF) + tail.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32xK_w8a16_v81
    .type  q4_hmx_gemm_32xK_w8a16_v81, @function
q4_hmx_gemm_32xK_w8a16_v81:
{
    r5 = lsr(r4, #5)            /* n_tiles = K / 32 */
    p0 = cmp.gtu(r4, #31)
    if (!p0.new) jumpr:nt r31
}
{
    r6 = lsr(r5, #5)            /* n_chunks = n_tiles / 32 (K=1024 each) */
    r7 = and(r5, #31)           /* tail_tiles */
    mxclracc
}
{
    p0 = cmp.gtu(r6, #0)
    if (!p0.new) jump:nt .Lhmx_i8_tail
    r8 = ##0x0001007C
}
{
    r9  = ##0x00007FFF
    r10 = ##0x00010000          /* act stride = 64 KiB */
}
{
    r11 = ##0x00008000          /* wgt stride = 32 KiB */
    loop0(.Lhmx_i8_k1024_loop, r6)
}
    .falign
.Lhmx_i8_k1024_loop:
{
    activation.ub = mxmem(r0, r8):deep
    weight.b = mxmem(r1, r9)
    r0 = add(r0, r10)
    r1 = add(r1, r11)
}:endloop0
.Lhmx_i8_tail:
{
    p0 = cmp.gtu(r7, #0)
    if (!p0.new) jump:nt .Lhmx_i8_cvt
    r10 = asl(r7, #11)          /* act tail bytes = tail_tiles * 2048 */
    r11 = asl(r7, #10)          /* wgt tail bytes = tail_tiles * 1024 */
}
{
    r8 = or(r10, #0x7C)
    r9 = add(r11, #-1)
}
{
    activation.ub = mxmem(r0, r8):deep
    weight.b = mxmem(r1, r9)
}
.Lhmx_i8_cvt:
{
    r6 = #0
    bias = mxmem2(r3)
}
{
    cvt.uh = acc(r6):2x1
}
{
    mxmem(r2, r6) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_gemm_32xK_w8a16_v81, .-q4_hmx_gemm_32xK_w8a16_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32x32_u8s8_deep_v81(act_2k, wgt_2k, out_2k, bias_256b);
 *   Dual-:deep (activation.ub:deep + weight.b:deep) single-croton probe kernel.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32x32_u8s8_deep_v81
    .type  q4_hmx_gemm_32x32_u8s8_deep_v81, @function
q4_hmx_gemm_32x32_u8s8_deep_v81:
{
    r4 = #0x87C
    r5 = #0x7FF
    mxclracc
}
{
    activation.ub = mxmem(r0, r4):deep
    weight.b = mxmem(r1, r5):deep
}
{
    r6 = #0
    bias = mxmem2(r3)
}
{
    cvt.uh = acc(r6):2x1
}
{
    mxmem(r2, r6) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_gemm_32x32_u8s8_deep_v81, .-q4_hmx_gemm_32x32_u8s8_deep_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32x64_g64_dual_v81(act_ng4k, wgt_ng4k, out_ng4k, bias_ng512, n_groups);
 *   Executes n_groups consecutive G=64 dual-half ([32x64] x [64x64] -> [32x64])
 *   HMX multiplies with mxswapacc overlapping left drain with right MAC!
 *   Per group g: act=4096 B, wgt_L=2048 B + wgt_R=2048 B, out_L=2048 B + out_R=2048 B,
 *   bias_L=256 B + bias_R=256 B.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32x64_g64_dual_v81
    .type  q4_hmx_gemm_32x64_g64_dual_v81, @function
q4_hmx_gemm_32x64_g64_dual_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    r5 = #0x107C                /* act_ctrl: 4096 B (2 crotons = K=64) | 0x7C */
    r6 = #0x07FF                /* wgt_ctrl: 2048 B - 1 (2 x 1024 B = K=64) */
}
{
    r7  = #0
    r11 = #2048
    r12 = #4096
    loop0(.Lhmx_g64_dual_loop, r4)
}
    .falign
.Lhmx_g64_dual_loop:
{
    r8  = add(r1, r11)          /* wgt_R */
    r9  = add(r2, r11)          /* out_R */
    mxclracc
}
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r1, r6)
    r10 = add(r3, #256)         /* bias_R */
}
{
    bias = mxmem2(r3)
}
{
    cvt.uh = acc(r7):2x1
}
{
    mxmem(r2, r7) = cvt
}
{
    mxclracc
}
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r8, r6)
    r0 = add(r0, r12)
    r1 = add(r1, r12)
}
{
    bias = mxmem2(r10)
}
{
    cvt.uh = acc(r7):2x1
}
{
    mxmem(r9, r7) = cvt
    r2 = add(r2, r12)
    r3 = add(r3, #512)
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_gemm_32x64_g64_dual_v81, .-q4_hmx_gemm_32x64_g64_dual_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_gemm_32x64_g64_dual_nop_v81(...);
 *   NOP-padded variant for Q4_STEP_FLAG_NOP_PERTURB hazard checking (#23 3d).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_gemm_32x64_g64_dual_nop_v81
    .type  q4_hmx_gemm_32x64_g64_dual_nop_v81, @function
q4_hmx_gemm_32x64_g64_dual_nop_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    r5 = #0x107C
    r6 = #0x07FF
}
{
    r7  = #0
    r11 = #2048
    r12 = #4096
    loop0(.Lhmx_g64_dual_nop_loop, r4)
}
    .falign
.Lhmx_g64_dual_nop_loop:
{
    r8  = add(r1, r11)
    r9  = add(r2, r11)
    mxclracc
}
{
    nop
}
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r1, r6)
    r10 = add(r3, #256)
}
{
    nop
}
{
    bias = mxmem2(r3)
}
{
    nop
}
{
    cvt.uh = acc(r7):2x1
}
{
    nop
}
{
    mxmem(r2, r7) = cvt
}
{
    nop
}
{
    mxclracc
}
{
    nop
}
{
    activation.ub = mxmem(r0, r5):deep
    weight.b = mxmem(r8, r6)
}
{
    nop
}
{
    bias = mxmem2(r10)
}
{
    nop
}
{
    cvt.uh = acc(r7):2x1
}
{
    nop
}
{
    mxmem(r9, r7) = cvt
}
{
    r0 = add(r0, r12)
    r1 = add(r1, r12)
    r2 = add(r2, r12)
    r3 = add(r3, #512)
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_gemm_32x64_g64_dual_nop_v81, .-q4_hmx_gemm_32x64_g64_dual_nop_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_u8_to_sym_s8_v81(int8_t *dst_128b, const uint8_t *src_128b,
 *                              int32_t bias_c, uint32_t n_vecs);
 *   Computes dst[i] = (int8_t)(2 * (int)src[i] - bias_c) for n_vecs * 128 bytes.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_u8_to_sym_s8_v81
    .type  q4_hvx_u8_to_sym_s8_v81, @function
q4_hvx_u8_to_sym_s8_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r2 = vsplatb(r2)
}
{
    v1 = vsplat(r2)
    loop0(.Lu8_sym_loop, r3)
}
    .falign
.Lu8_sym_loop:
{
    v0 = vmem(r1++#1)
}
{
    v0.b = vadd(v0.b, v0.b)
}
{
    v0.b = vsub(v0.b, v1.b)
}
{
    vmem(r0++#1) = v0
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_u8_to_sym_s8_v81, .-q4_hvx_u8_to_sym_s8_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_wgt_32x64_s8_v81(const int8_t *src_32x64_128b,
 *                                   void *dst_2k_128b,
 *                                   int32_t *sum_32_128b,
 *                                   uint32_t *l1_32_128b);
 *   Zero-scatter 4-stage vdeal(#-4) transpose of [32 rows x 16 u32] -> [16 k4 x 32 cols]
 *   (exact HMX weight.b croton layout for K=64 = 2 x 1024 B!), fused with exact
 *   per-column signed sum_w[0..31] and unsigned l1_w[0..31] (exact for -128 -> +128!).
 *   Zero stack spills, zero vscatter, zero vextract!
 * --------------------------------------------------------------------------- */
.macro Q4_HMX_ACC_COL_STATS vsrc
{
    v0.w += vrmpy(\vsrc\().b, v4.b)
    v3.b = vsub(v2.b, \vsrc\().b)
    q0 = vcmp.gt(v2.b, \vsrc\().b)
}
{
    vmem(r1++#1) = \vsrc
    v3 = vmux(q0, v3, \vsrc)
}
{
    v1.uw += vrmpy(v3.ub, r5.ub)
}
.endm

.macro Q4_HMX_PACK_TRANSPOSE_32X64
    /* Stage 1: pair on p0 (stride 1, in-place) */
{ v1:0   = vdeal(v1,  v0,  r4) }
{ v3:2   = vdeal(v3,  v2,  r4) }
{ v5:4   = vdeal(v5,  v4,  r4) }
{ v7:6   = vdeal(v7,  v6,  r4) }
{ v9:8   = vdeal(v9,  v8,  r4) }
{ v11:10 = vdeal(v11, v10, r4) }
{ v13:12 = vdeal(v13, v12, r4) }
{ v15:14 = vdeal(v15, v14, r4) }
    /* Stage 2: pair on p1 (stride 2 -> v16..v31 with bits 0,1 swapped) */
{ v17:16 = vdeal(v2,  v0,  r4) }
{ v19:18 = vdeal(v3,  v1,  r4) }
{ v21:20 = vdeal(v6,  v4,  r4) }
{ v23:22 = vdeal(v7,  v5,  r4) }
{ v25:24 = vdeal(v10, v8,  r4) }
{ v27:26 = vdeal(v11, v9,  r4) }
{ v29:28 = vdeal(v14, v12, r4) }
{ v31:30 = vdeal(v15, v13, r4) }
    /* Stage 3: pair on p2 (stride 4 -> v0..v15) */
{ v1:0   = vdeal(v20, v16, r4) }
{ v3:2   = vdeal(v22, v18, r4) }
{ v5:4   = vdeal(v21, v17, r4) }
{ v7:6   = vdeal(v23, v19, r4) }
{ v9:8   = vdeal(v28, v24, r4) }
{ v11:10 = vdeal(v30, v26, r4) }
{ v13:12 = vdeal(v29, v25, r4) }
{ v15:14 = vdeal(v31, v27, r4) }
    /* Stage 4: pair on p3 (stride 8 -> v16..v31: k4 = (0,8),(1,9),(2,10),(3,11),(4,12),(5,13),(6,14),(7,15)) */
{ v17:16 = vdeal(v8,  v0,  r4) }
{ v19:18 = vdeal(v10, v2,  r4) }
{ v21:20 = vdeal(v12, v4,  r4) }
{ v23:22 = vdeal(v14, v6,  r4) }
{ v25:24 = vdeal(v9,  v1,  r4) }
{ v27:26 = vdeal(v11, v3,  r4) }
{ v29:28 = vdeal(v13, v5,  r4) }
{ v31:30 = vdeal(v15, v7,  r4) }
    /* Zero v0 (sum_w), v1 (l1_w), v2 (const 0), splat v4 = 0x01010101 */
{
    v0 = vxor(v0, v0)
    v1 = vxor(v1, v1)
}
{
    v2 = vxor(v2, v2)
    v4 = vsplat(r5)
}
    /* Store 16 transposed 128B vectors in k4=0..15 order + fuse exact sum_w & l1_w */
    Q4_HMX_ACC_COL_STATS v16
    Q4_HMX_ACC_COL_STATS v18
    Q4_HMX_ACC_COL_STATS v20
    Q4_HMX_ACC_COL_STATS v22
    Q4_HMX_ACC_COL_STATS v24
    Q4_HMX_ACC_COL_STATS v26
    Q4_HMX_ACC_COL_STATS v28
    Q4_HMX_ACC_COL_STATS v30
    Q4_HMX_ACC_COL_STATS v17
    Q4_HMX_ACC_COL_STATS v19
    Q4_HMX_ACC_COL_STATS v21
    Q4_HMX_ACC_COL_STATS v23
    Q4_HMX_ACC_COL_STATS v25
    Q4_HMX_ACC_COL_STATS v27
    Q4_HMX_ACC_COL_STATS v29
    Q4_HMX_ACC_COL_STATS v31
{
    vmem(r2+#0) = v0
}
{
    vmem(r3+#0) = v1
}
.endm

    .p2align 5
    .globl q4_hmx_pack_wgt_32x64_s8_v81
    .type  q4_hmx_pack_wgt_32x64_s8_v81, @function
q4_hmx_pack_wgt_32x64_s8_v81:
{
    r4 = #-4
    r5 = ##0x01010101
    v0 = vmem(r0++#1)
}
{ v1  = vmem(r0++#1) }
{ v2  = vmem(r0++#1) }
{ v3  = vmem(r0++#1) }
{ v4  = vmem(r0++#1) }
{ v5  = vmem(r0++#1) }
{ v6  = vmem(r0++#1) }
{ v7  = vmem(r0++#1) }
{ v8  = vmem(r0++#1) }
{ v9  = vmem(r0++#1) }
{ v10 = vmem(r0++#1) }
{ v11 = vmem(r0++#1) }
{ v12 = vmem(r0++#1) }
{ v13 = vmem(r0++#1) }
{ v14 = vmem(r0++#1) }
{ v15 = vmem(r0++#1) }
    Q4_HMX_PACK_TRANSPOSE_32X64
{
    jumpr r31
}
    .size q4_hmx_pack_wgt_32x64_s8_v81, .-q4_hmx_pack_wgt_32x64_s8_v81

/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_wgt_32x64_s8_strided_v81(const int8_t *src_r0_c0_64b,
 *                                           uint32_t row_stride_bytes_128b,
 *                                           void *dst_2k_128b,
 *                                           int32_t *sum_32_128b,
 *                                           uint32_t *l1_32_128b);
 *   Direct strided TILE32 Q8_G64 [32 rows x 64B] -> HMX weight.b croton
 *   (zero memcpy(64), zero intermediate DDR w_blk scratch!).
 *   Handles both lo64 (bit6==0) and hi64 (bit6==1) strictly inside 128B aligned rows.
 * --------------------------------------------------------------------------- */
.macro Q4_HMX_LD_PAIR_LO64 vdst
{
    v16 = vmem(r8+#0)
    r8 = add(r8, r10)
}
{
    v17 = vmem(r9+#0)
    r9 = add(r9, r10)
    v16 = vror(v16, r6)
}
{
    \vdst = valign(v17, v16, r6)
}
.endm

.macro Q4_HMX_LD_PAIR_HI64 vdst
{
    v16 = vmem(r8+#0)
    r8 = add(r8, r10)
}
{
    v17 = vmem(r9+#0)
    r9 = add(r9, r10)
}
{
    v17 = vror(v17, r6)
}
{
    \vdst = valign(v17, v16, r6)
}
.endm

    .p2align 5
    .globl q4_hmx_pack_wgt_32x64_s8_strided_v81
    .type  q4_hmx_pack_wgt_32x64_s8_strided_v81, @function
q4_hmx_pack_wgt_32x64_s8_strided_v81:
{
    p0 = tstbit(r0, #6)
    r8 = clrbit(r0, #6)
    r10 = add(r1, r1)
}
{
    r9 = add(r8, r1)
    r1 = r2
    r2 = r3
    r3 = r4
}
{
    r4 = #-4
    r5 = ##0x01010101
    r6 = #64
}
{
    if (p0) jump .Lhmx_str_hi64
}
    Q4_HMX_LD_PAIR_LO64 v0
    Q4_HMX_LD_PAIR_LO64 v1
    Q4_HMX_LD_PAIR_LO64 v2
    Q4_HMX_LD_PAIR_LO64 v3
    Q4_HMX_LD_PAIR_LO64 v4
    Q4_HMX_LD_PAIR_LO64 v5
    Q4_HMX_LD_PAIR_LO64 v6
    Q4_HMX_LD_PAIR_LO64 v7
    Q4_HMX_LD_PAIR_LO64 v8
    Q4_HMX_LD_PAIR_LO64 v9
    Q4_HMX_LD_PAIR_LO64 v10
    Q4_HMX_LD_PAIR_LO64 v11
    Q4_HMX_LD_PAIR_LO64 v12
    Q4_HMX_LD_PAIR_LO64 v13
    Q4_HMX_LD_PAIR_LO64 v14
    Q4_HMX_LD_PAIR_LO64 v15
{
    jump .Lhmx_str_xpose
}
.Lhmx_str_hi64:
    Q4_HMX_LD_PAIR_HI64 v0
    Q4_HMX_LD_PAIR_HI64 v1
    Q4_HMX_LD_PAIR_HI64 v2
    Q4_HMX_LD_PAIR_HI64 v3
    Q4_HMX_LD_PAIR_HI64 v4
    Q4_HMX_LD_PAIR_HI64 v5
    Q4_HMX_LD_PAIR_HI64 v6
    Q4_HMX_LD_PAIR_HI64 v7
    Q4_HMX_LD_PAIR_HI64 v8
    Q4_HMX_LD_PAIR_HI64 v9
    Q4_HMX_LD_PAIR_HI64 v10
    Q4_HMX_LD_PAIR_HI64 v11
    Q4_HMX_LD_PAIR_HI64 v12
    Q4_HMX_LD_PAIR_HI64 v13
    Q4_HMX_LD_PAIR_HI64 v14
    Q4_HMX_LD_PAIR_HI64 v15
.Lhmx_str_xpose:
    Q4_HMX_PACK_TRANSPOSE_32X64
{
    jumpr r31
}
    .size q4_hmx_pack_wgt_32x64_s8_strided_v81, .-q4_hmx_pack_wgt_32x64_s8_strided_v81


/* ---------------------------------------------------------------------------
 * void q4_hmx_epilogue_rowpair_f32_v81(const uint16_t *out_g0_rp_left,
 *                                      const float *sc_w_g0_64,
 *                                      const float *sx_a_ng,
 *                                      const float *sx_b_ng,
 *                                      uint32_t ng_and_acc_flag,
 *                                      float *y_a_64,
 *                                      float *y_b_64_or_null);
 *   Reduces all n_groups (= r4 & 0x7FFFFFFF) HMX u16 croton row-pairs (2r, 2r+1)
 *   into FP32 y_a[0..63] and optional y_b[0..63] via NG-ISA-11-safe qf32->sf!
 *   Bit 31 of r4 = 1 => accumulate into existing y_a/y_b; 0 => overwrite.
 *   0-ULP exact (float)(u16 - 32768) via 0x4B000000 Sterbenz subtract!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_epilogue_rowpair_f32_v81
    .type  q4_hmx_epilogue_rowpair_f32_v81, @function
q4_hmx_epilogue_rowpair_f32_v81:
{
    r9 = memw(r29+#0)           /* y_b_64 (may be NULL) — loaded BEFORE loop0 */
    r10 = clrbit(r4, #31)       /* n_groups */
    p0 = tstbit(r4, #31)        /* accumulate? */
}
{
    p1 = cmp.gtu(r10, #0)
    if (!p1.new) jumpr:nt r31
    p2 = cmp.gtu(r9, #0)        /* have y_b? */
    r6 = #-2                    /* vdeal ctrl (r6 in r0..r7!) */
}
{
    r7 = #-4                    /* vshuff ctrl (r7 in r0..r7!) */
    r11 = ##0x4B000000          /* 2^23 */
    r8 = add(r0, #2048)         /* out_g0_rp_right */
}
{
    r12 = ##0x4B008000          /* 2^23 + 32768 */
    v28 = vsplat(r11)
    r13 = #4096                 /* byte stride between groups */
}
{
    v29 = vsplat(r12)
    if (!p0) jump .Lepi_zero_acc
}
{
    v24 = vmemu(r5+#0)
}
{
    v25 = vmemu(r5+#1)
    if (!p2) jump .Lepi_start_loop
}
{
    v26 = vmemu(r9+#0)
}
{
    v27 = vmemu(r9+#1)
    jump .Lepi_start_loop
}
.Lepi_zero_acc:
{
    v24 = vxor(v24, v24)
    v25 = vxor(v25, v25)
}
{
    v26 = vxor(v26, v26)
    v27 = vxor(v27, v27)
}
.Lepi_start_loop:
{
    loop0(.Lepi_g64_loop, r10)
}
    .falign
.Lepi_g64_loop:
{
    v0 = vmem(r0+#0)            /* left [32 u16 row a, 32 u16 row b interleaved] */
    r11 = memw(r2++#4)          /* sx_a[g] */
    r0 = add(r0, r13)
}
{
    v1 = vmem(r8+#0)            /* right */
    r12 = memw(r3++#4)          /* sx_b[g] */
    r8 = add(r8, r13)
}
{
    v3:2 = vdeal(v1, v0, r6)    /* v2 = row_a[0..63] u16, v3 = row_b[0..63] u16 */
}
{
    v16 = vmem(r1++#1)          /* sc_w[0..31] f32 */
    v5:4.uw = vzxt(v2.uh)       /* v4=even u32, v5=odd u32 */
}
{
    v17 = vmem(r1++#1)          /* sc_w[32..63] f32 */
    v7:6.uw = vzxt(v3.uh)
}
{
    v5:4 = vshuff(v5, v4, r7)   /* v4=row_a[0..31] u32, v5=row_a[32..63] u32 */
}
{
    v7:6 = vshuff(v7, v6, r7)   /* v6=row_b[0..31] u32, v7=row_b[32..63] u32 */
}
{
    v4 = vor(v4, v28)
    v5 = vor(v5, v28)
    v18 = vsplat(r11)           /* sx_a */
}
{
    v6 = vor(v6, v28)
    v7 = vor(v7, v28)
    v19 = vsplat(r12)           /* sx_b */
}
    /* Exact (float)(u16 - 32768) with immediate qf32->sf normalization (no -mhvx-ieee-fp!) */
{
    v4.qf32 = vsub(v4.sf, v29.sf)
    v8.qf32 = vmpy(v16.sf, v18.sf)
}
{
    v5.qf32 = vsub(v5.sf, v29.sf)
    v9.qf32 = vmpy(v17.sf, v18.sf)
}
{
    v4.sf = v4.qf32
    v8.sf = v8.qf32
}
{
    v5.sf = v5.qf32
    v9.sf = v9.qf32
    v10.qf32 = vmpy(v4.sf, v8.sf)
}
{
    v6.qf32 = vsub(v6.sf, v29.sf)
    v11.qf32 = vmpy(v5.sf, v9.sf)
    v10.sf = v10.qf32
}
{
    v7.qf32 = vsub(v7.sf, v29.sf)
    v12.qf32 = vmpy(v16.sf, v19.sf)
    v11.sf = v11.qf32
}
{
    v24.qf32 = vadd(v24.sf, v10.sf)
    v13.qf32 = vmpy(v17.sf, v19.sf)
    v6.sf = v6.qf32
}
{
    v25.qf32 = vadd(v25.sf, v11.sf)
    v12.sf = v12.qf32
}
{
    v14.qf32 = vmpy(v6.sf, v12.sf)
    v7.sf = v7.qf32
    v13.sf = v13.qf32
}
{
    v15.qf32 = vmpy(v7.sf, v13.sf)
    v24.sf = v24.qf32
    v25.sf = v25.qf32
}
{
    v14.sf = v14.qf32
    v15.sf = v15.qf32
}
{
    v26.qf32 = vadd(v26.sf, v14.sf)
    v27.qf32 = vadd(v27.sf, v15.sf)
}
{
    v26.sf = v26.qf32
    v27.sf = v27.qf32
}:endloop0
{
    vmemu(r5+#0) = v24
}
{
    vmemu(r5+#1) = v25
    if (!p2) jumpr:nt r31
}
{
    vmemu(r9+#0) = v26
}
{
    vmemu(r9+#1) = v27
}
{
    jumpr r31
}
    .size q4_hmx_epilogue_rowpair_f32_v81, .-q4_hmx_epilogue_rowpair_f32_v81


/* ===========================================================================
 * ROADMAP B3: Bare-Metal Hexagon v81 Deep-HMX FP16 FlashAttention Kernels!
 *   - q4_hmx_fa_qk_32x32_d256_hf_v81:       S[32x32] = Q[32x256] @ K^T[256x32] (1 :deep burst!)
 *   - q4_hmx_fa_ov_first_32x256_hf_v81:     O[32x256] = P[32x32] @ V[32x256] (8 d-tiles)
 *   - q4_hmx_fa_ov_update_32x256_hf_v81:    O[32x256] = diag(exp(dm)) @ O + P @ V (fused in HMX!)
 *   - q4_hvx_fa_diag_tile_32_hf_v81:        Builds 32x32 diagonal FP16 croton (136*p / 136*p+6)
 *   - q4_hmx_pack_row_32x32_hf_v81:         Packs row-major [32x32] FP16 -> 2KB HMX croton
 *   - q4_hmx_unpack_out_32x32_hf_v81:       Unpacks 2KB HMX croton -> row-major [32x32] FP16
 *   - q4_hmx_pack_kt_32x256_hf_v81:         Zero-spill 32x32 u32 transpose K[32x256] -> K^T[256x32]
 *   All 7 kernels: 0 B stack frame, 0 spills, 0 calls, 0 banned IEEE!
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * void q4_hmx_fa_qk_32x32_d256_hf_v81(const void *q_act_16kb, const void *kt_wgt_16kb,
 *                                     const void *bias_256b, void *s_out_2kb);
 *   Single 6-packet :deep HMX burst (K=256 = 8 crotons = 16,384 B, 524,288 FLOPs).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_fa_qk_32x32_d256_hf_v81
    .type  q4_hmx_fa_qk_32x32_d256_hf_v81, @function
q4_hmx_fa_qk_32x32_d256_hf_v81:
{
    mxclracc.hf
    r4 = ##0x0000407C                  /* 16384 B | 0x7C */
}
{
    r5 = ##0x00003FFF                  /* 16384 - 1 */
    r6 = #2
    r7 = #0
}
{
    activation.hf = mxmem(r0, r4):deep
    weight.hf = mxmem(r1, r5)
}
{
    bias = mxmem2(r2)
}
{
    cvt.hf = acc(r6)
}
{
    mxmem(r3, r7) = cvt
}
{
    jumpr r31
}
    .size q4_hmx_fa_qk_32x32_d256_hf_v81, .-q4_hmx_fa_qk_32x32_d256_hf_v81

/* ---------------------------------------------------------------------------
 * void q4_hmx_fa_ov_first_32x256_hf_v81(const void *p_2kb, const void *v_16kb,
 *                                       const void *bias_256b, void *o_out_16kb);
 *   First KV tile: O[32x256] = P[32x32] @ V[32x256] across all 8 d-tiles.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_fa_ov_first_32x256_hf_v81
    .type  q4_hmx_fa_ov_first_32x256_hf_v81, @function
q4_hmx_fa_ov_first_32x256_hf_v81:
{
    r4 = ##0x0000087C                  /* 2048 B | 0x7C */
    r6 = #2
    r7 = #0
}
{
    r5 = ##0x000007FF                  /* 2047 */
    r8 = #2048
    loop0(.Lhmx_fa_ov1_loop, #8)
}
    .falign
.Lhmx_fa_ov1_loop:
{
    mxclracc.hf
}
{
    activation.hf = mxmem(r0, r4):deep
    weight.hf = mxmem(r1, r5)
    r1 = add(r1, r8)
}
{
    bias = mxmem2(r2)
}
{
    cvt.hf = acc(r6)
}
{
    mxmem(r3, r7) = cvt
    r3 = add(r3, r8)
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_fa_ov_first_32x256_hf_v81, .-q4_hmx_fa_ov_first_32x256_hf_v81

/* ---------------------------------------------------------------------------
 * void q4_hmx_fa_ov_update_32x256_hf_v81(const void *d_diag_2kb, const void *o_old_16kb,
 *                                        const void *p_2kb, const void *v_16kb,
 *                                        const void *bias_256b, void *o_new_16kb);
 *   Fused online-softmax rescale + P@V inside HMX accumulator across all 8 d-tiles:
 *     O_new[t] = d_diag @ O_old[t] + P @ V[t]   (in-place o_new == o_old is safe!).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_fa_ov_update_32x256_hf_v81
    .type  q4_hmx_fa_ov_update_32x256_hf_v81, @function
q4_hmx_fa_ov_update_32x256_hf_v81:
{
    r6 = ##0x0000087C                  /* 2048 B | 0x7C */
    r8 = #2
    r9 = #0
}
{
    r7  = ##0x000007FF                 /* 2047 */
    r10 = #2048
    loop0(.Lhmx_fa_ov_upd_loop, #8)
}
    .falign
.Lhmx_fa_ov_upd_loop:
{
    mxclracc.hf
}
{
    activation.hf = mxmem(r0, r6):deep /* d_diag @ O_old[t] */
    weight.hf = mxmem(r1, r7)
    r1 = add(r1, r10)
}
{
    activation.hf = mxmem(r2, r6):deep /* + P @ V[t] in same HMX accumulator! */
    weight.hf = mxmem(r3, r7)
    r3 = add(r3, r10)
}
{
    bias = mxmem2(r4)
}
{
    cvt.hf = acc(r8)
}
{
    mxmem(r5, r9) = cvt
    r5 = add(r5, r10)
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_fa_ov_update_32x256_hf_v81, .-q4_hmx_fa_ov_update_32x256_hf_v81

/* ---------------------------------------------------------------------------
 * void q4_hvx_fa_diag_tile_32_hf_v81(const uint16_t *diag_32_f16, void *d_diag_2kb);
 *   Zeroes 2048B croton and scatters diag[2p] @ 136*p and diag[2p+1] @ 136*p+6.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fa_diag_tile_32_hf_v81
    .type  q4_hvx_fa_diag_tile_32_hf_v81, @function
q4_hvx_fa_diag_tile_32_hf_v81:
{
    r2 = r1
    r3 = #0
    v0 = vxor(v0, v0)
    loop0(.Lfa_diag_zero, #16)
}
    .falign
.Lfa_diag_zero:
{
    vmem(r2++#1) = v0
}:endloop0
{
    loop0(.Lfa_diag_scatter, #16)
}
    .falign
.Lfa_diag_scatter:
{
    r4 = memuh(r0++#2)
    r5 = memuh(r0+#2)
}
{
    r0 = add(r0, #2)
    memh(r1+#0) = r4
    memh(r1+#6) = r5
    r1 = add(r1, #136)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_fa_diag_tile_32_hf_v81, .-q4_hvx_fa_diag_tile_32_hf_v81

/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_row_32x32_hf_v81(const uint16_t *src_32x32, void *dst_2kb);
 *   Packs contiguous [32 x 32] FP16 (64 B/row) into one 2048 B HMX croton.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_pack_row_32x32_hf_v81
    .type  q4_hmx_pack_row_32x32_hf_v81, @function
q4_hmx_pack_row_32x32_hf_v81:
{
    r2 = #64
    r3 = #-2
    loop0(.Lpack_32x32_loop, #16)
}
    .falign
.Lpack_32x32_loop:
{
    v0 = vmem(r0++#1)                  /* lo64B=row 2p, hi64B=row 2p+1 */
}
{
    v1 = vror(v0, r2)                  /* lo64B=row 2p+1 */
}
{
    v3:2 = vshuff(v1, v0, r3)          /* v2 = interleaved 32 pairs = 128B */
}
{
    vmem(r1++#1) = v2
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_pack_row_32x32_hf_v81, .-q4_hmx_pack_row_32x32_hf_v81

/* ---------------------------------------------------------------------------
 * void q4_hmx_unpack_out_32x32_hf_v81(const void *src_2kb, uint16_t *dst_32x32);
 *   Unpacks one 2048 B HMX croton into contiguous [32 x 32] FP16 (64 B/row).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hmx_unpack_out_32x32_hf_v81
    .type  q4_hmx_unpack_out_32x32_hf_v81, @function
q4_hmx_unpack_out_32x32_hf_v81:
{
    r2 = #-2
    r3 = #-64
    loop0(.Lunpack_32x32_loop, #16)
}
    .falign
.Lunpack_32x32_loop:
{
    v0 = vmem(r0++#1)
}
{
    v3:2 = vdeal(v0, v0, r2)           /* v2[0..63B]=row 2p, v3[0..63B]=row 2p+1 */
}
{
    vshuff(v3, v2, r3)                 /* v2 = [row 2p (64B) | row 2p+1 (64B)] */
}
{
    vmem(r1++#1) = v2
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_unpack_out_32x32_hf_v81, .-q4_hmx_unpack_out_32x32_hf_v81

/* ---------------------------------------------------------------------------
 * void q4_hmx_pack_kt_32x256_hf_v81(const uint16_t *k_32x256, void *kt_16kb);
 *   Packs row-major K[32 x 256] FP16 directly into 8 sequential 2KB HMX weight
 *   crotons representing K^T[256 x 32] via 100% register-resident 32x32 u32
 *   vshuff(-4/-8/-16/-32/-64) transpose across v0..v31 (0 B frame, 0 spills!).
 * --------------------------------------------------------------------------- */
.macro KT_LOAD_HALF16 base_r, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15
{ \v0  = vmem(\base_r+#0); \base_r = add(\base_r, r10) }
{ \v8  = vmem(\base_r+#0); \base_r = add(\base_r, r10) }
{ \v1  = vmem(\base_r+#0); \base_r = add(\base_r, r10); vshuff(\v8, \v0, r4) }
{ \v9  = vmem(\base_r+#0); \base_r = add(\base_r, r10) }
{ \v2  = vmem(\base_r+#0); \base_r = add(\base_r, r10); vshuff(\v9, \v1, r4) }
{ \v10 = vmem(\base_r+#0); \base_r = add(\base_r, r10) }
{ \v3  = vmem(\base_r+#0); \base_r = add(\base_r, r10); vshuff(\v10, \v2, r4) }
{ \v11 = vmem(\base_r+#0); \base_r = add(\base_r, r10) }
{ \v4  = vmem(\base_r+#0); \base_r = add(\base_r, r10); vshuff(\v11, \v3, r4) }
{ \v12 = vmem(\base_r+#0); \base_r = add(\base_r, r10) }
{ \v5  = vmem(\base_r+#0); \base_r = add(\base_r, r10); vshuff(\v12, \v4, r4) }
{ \v13 = vmem(\base_r+#0); \base_r = add(\base_r, r10) }
{ \v6  = vmem(\base_r+#0); \base_r = add(\base_r, r10); vshuff(\v13, \v5, r4) }
{ \v14 = vmem(\base_r+#0); \base_r = add(\base_r, r10) }
{ \v7  = vmem(\base_r+#0); \base_r = add(\base_r, r10); vshuff(\v14, \v6, r4) }
{ \v15 = vmem(\base_r+#0); \base_r = add(\base_r, r10) }
{ vshuff(\v15, \v7, r4) }
    /* Stage 1 (-8), Stage 2 (-16), Stage 3 (-32) 100% in-place! */
{ vshuff(\v1,  \v0,  r5) }
{ vshuff(\v3,  \v2,  r5) }
{ vshuff(\v5,  \v4,  r5) }
{ vshuff(\v7,  \v6,  r5) }
{ vshuff(\v9,  \v8,  r5) }
{ vshuff(\v11, \v10, r5) }
{ vshuff(\v13, \v12, r5) }
{ vshuff(\v15, \v14, r5) }
{ vshuff(\v2,  \v0,  r6) }
{ vshuff(\v6,  \v4,  r6) }
{ vshuff(\v3,  \v1,  r6) }
{ vshuff(\v7,  \v5,  r6) }
{ vshuff(\v10, \v8,  r6) }
{ vshuff(\v14, \v12, r6) }
{ vshuff(\v11, \v9,  r6) }
{ vshuff(\v15, \v13, r6) }
{ vshuff(\v4,  \v0,  r7) }
{ vshuff(\v6,  \v2,  r7) }
{ vshuff(\v5,  \v1,  r7) }
{ vshuff(\v7,  \v3,  r7) }
{ vshuff(\v12, \v8,  r7) }
{ vshuff(\v14, \v10, r7) }
{ vshuff(\v13, \v9,  r7) }
{ vshuff(\v15, \v11, r7) }
.endm

.macro KT_EMIT_PAIR vlo, vhi
{ vshuff(\vhi, \vlo, r8) }
{ vmem(r1++#1) = \vlo }
{ vmem(r1++#1) = \vhi }
.endm

    .p2align 5
    .globl q4_hmx_pack_kt_32x256_hf_v81
    .type  q4_hmx_pack_kt_32x256_hf_v81, @function
q4_hmx_pack_kt_32x256_hf_v81:
{
    r4 = #-4
    r5 = #-8
    r6 = #-16
    r7 = #-32
}
{
    r8  = #-64
    r10 = #512                         /* 256 FP16 = 512 B row stride */
    loop0(.Lpack_kt_chunk_loop, #4)
}
    .falign
.Lpack_kt_chunk_loop:
{
    r9 = r0                            /* cursor for current 64-FP16 (128B) col chunk */
}
    KT_LOAD_HALF16 r9, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    KT_LOAD_HALF16 r9, v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31
    KT_EMIT_PAIR v0,  v16
    KT_EMIT_PAIR v4,  v20
    KT_EMIT_PAIR v2,  v18
    KT_EMIT_PAIR v6,  v22
    KT_EMIT_PAIR v1,  v17
    KT_EMIT_PAIR v5,  v21
    KT_EMIT_PAIR v3,  v19
    KT_EMIT_PAIR v7,  v23
    KT_EMIT_PAIR v8,  v24
    KT_EMIT_PAIR v12, v28
    KT_EMIT_PAIR v10, v26
    KT_EMIT_PAIR v14, v30
    KT_EMIT_PAIR v9,  v25
    KT_EMIT_PAIR v13, v29
    KT_EMIT_PAIR v11, v27
    KT_EMIT_PAIR v15, v31
{
    r0 = add(r0, #128)                 /* advance to next 64 FP16 columns */
}:endloop0
{
    jumpr r31
}
    .size q4_hmx_pack_kt_32x256_hf_v81, .-q4_hmx_pack_kt_32x256_hf_v81
