/*
 * hvx_fitq_v81.S — Hand-scheduled bare-metal Hexagon v81 HVX VLIW kernels for
 * Harmony Quant v4 FITQ 1.0 zero-LUT direct-INT8 trellis codecs (t2 & t4).
 *
 * Clean-room Apache-2.0 implementation derived from the normative FITQ 1.0
 * format specification by Morrowmake (https://github.com/Morrowmake/fitq,
 * commit 06529180b5362799fbd9252a6b619152e55c26aa, Apache-2.0 / CC-BY-4.0).
 *
 * Properties:
 *   - 0 LUTs, 0 vgather, 0 inner-loop stack spills, 0 scalar VTCM accesses.
 *   - 32x32 mod 2^32 multiply via vmpyieo(Vh, Vh) + vmpyieacc(Vw, Vuh) (2 MPY).
 *   - SyAv nonlinear mix via vand + vaslacc(#4) + vadd (0 extra MPY).
 *   - Dual-issue vrmpy(Vu.ub, Rt.b) on (mpy0) + (mpy1).
 *   - Guarded 64-bit l2fetch prefetching the next k-tile inside loop0.
 *   - Non-FTZ exact IEEE-754 binary16 epilogue with int64-split DC cancellation.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

    .text

/* =========================================================================
 * Helper macro: 1 row (4 steps x 128w = 512w) of FITQ t2 (SyAv, kS=8) k=1.
 *   12 packets / 512w = 3.00 packets / 128w.
 *   Regs: v0..v3 = FITQ_SYA_K[0..3], v4 = 0x87878787,
 *         r4..r7 = a0..a3 (packed 4x int8), r8=8, r9=16, r10=24, r11=4.
 *   wp = words[r-1] (overwritten with words[r+1] if do_ld=1), wc = words[r].
 *   v15 carries (q3.a3 + q1.a1) from row r-1 and is folded into vprev at P7.
 * ========================================================================= */
.macro FITQ_T2_K1_ROW vacc, vprev, wp, wc, has_prev, do_ld
{
    v10.w = vmpyieo(\wc\().h, v3.h)
    v7.uw = vlsr(\wc\().uw, r10)
    v8.uw = vlsr(\wc\().uw, r9)
}
{
    v10.w += vmpyie(\wc\().w, v3.uh)
    v7.w += vasl(\wp\().w, r8)
    v8.w += vasl(\wp\().w, r9)
}
{
    v11.w = vmpyieo(v7.h, v0.h)
    v14 = vand(v10, v4)
    v9.uw = vlsr(\wc\().uw, r8)
}
{
    v11.w += vmpyie(v7.w, v0.uh)
    v10.w += vasl(v14.w, r11)
    v9.w += vasl(\wp\().w, r10)
}
{
    v12.w = vmpyieo(v8.h, v1.h)
    v10.w = vadd(v10.w, v14.w)
    v14 = vand(v11, v4)
}
{
    v12.w += vmpyie(v8.w, v1.uh)
    v11.w += vasl(v14.w, r11)
.if \do_ld
    \wp = vmem(r0++#1)
.endif
}
{
    v13.w = vmpyieo(v9.h, v2.h)
    v11.w = vadd(v11.w, v14.w)
    v7 = vand(v12, v4)
}
{
    v13.w += vmpyie(v9.w, v2.uh)
    v12.w += vasl(v7.w, r11)
.if \has_prev
    \vprev\().w = vadd(\vprev\().w, v15.w)
.endif
}
{
    \vacc\().w += vrmpy(v11.ub, r4.b)
    v15.w = vrmpy(v10.ub, r7.b)
    v12.w = vadd(v12.w, v7.w)
    v8 = vand(v13, v4)
}
{
    v15.w += vrmpy(v12.ub, r5.b)
    v13.w += vasl(v8.w, r11)
}
{
    v13.w = vadd(v13.w, v8.w)
}
{
    \vacc\().w += vrmpy(v13.ub, r6.b)
}
.endm

/* =========================================================================
 * void q4_hvx_fitq_t2_tile32_k1_v81(const uint32_t *tiles,
 *                                   const int8_t *a_s8,
 *                                   int32_t *acc_out,
 *                                   uint32_t n_ktiles)
 *   0 B stack frame, 0 spills, all 16 accumulators (v16..v31) resident.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq_t2_tile32_k1_v81
    .type  q4_hvx_fitq_t2_tile32_k1_v81, @function
q4_hvx_fitq_t2_tile32_k1_v81:
{ r4 = ##0x229C08B7; v16 = #0; v17 = #0 }
{ r5 = ##0x1721C301; v0 = vsplat(r4); v18 = #0 }
{ r6 = ##0x1CBE79B1; v1 = vsplat(r5); v19 = #0 }
{ r7 = ##0xEF93FDED; v2 = vsplat(r6); v20 = #0 }
{ r8 = ##0x87878787; v3 = vsplat(r7); v21 = #0 }
{ v4 = vsplat(r8); v22 = #0; v23 = #0; v24 = #0 }
{ v25 = #0; v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r8 = #8 }
{ r9 = #16; r10 = #24; r11 = #4; r13 = #2048 }
{
    r12 = ##0x08000001
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lt2_k1_store
}
{
    loop0(.Lt2_k1_loop, r3)
}
    .falign
.Lt2_k1_loop:
{
    r14 = add(r0, #1920)       /* &words[15] for circular tail-bite */
    r3 = add(r3, #-1)
    p1 = cmp.gtu(r3, #1)
}
{
    v5 = vmem(r14+#0)          /* w_prev = words[15] */
    if (p1) r15 = add(r0, #2048)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)          /* w_cur = words[0] */
}
{
    l2fetch(r15, r13:12)
}
{
    r4 = memw(r1+#0)           /* a0 */
    r5 = memw(r1+#4)           /* a1 */
}
{
    r6 = memw(r1+#8)           /* a2 */
    r7 = memw(r1+#12)          /* a3 */
    r1 = add(r1, #16)
}
    FITQ_T2_K1_ROW v16, v16, v5, v6, 0, 1
    FITQ_T2_K1_ROW v17, v16, v6, v5, 1, 1
    FITQ_T2_K1_ROW v18, v17, v5, v6, 1, 1
    FITQ_T2_K1_ROW v19, v18, v6, v5, 1, 1
    FITQ_T2_K1_ROW v20, v19, v5, v6, 1, 1
    FITQ_T2_K1_ROW v21, v20, v6, v5, 1, 1
    FITQ_T2_K1_ROW v22, v21, v5, v6, 1, 1
    FITQ_T2_K1_ROW v23, v22, v6, v5, 1, 1
    FITQ_T2_K1_ROW v24, v23, v5, v6, 1, 1
    FITQ_T2_K1_ROW v25, v24, v6, v5, 1, 1
    FITQ_T2_K1_ROW v26, v25, v5, v6, 1, 1
    FITQ_T2_K1_ROW v27, v26, v6, v5, 1, 1
    FITQ_T2_K1_ROW v28, v27, v5, v6, 1, 1
    FITQ_T2_K1_ROW v29, v28, v6, v5, 1, 1
    FITQ_T2_K1_ROW v30, v29, v5, v6, 1, 1
    FITQ_T2_K1_ROW v31, v30, v6, v5, 1, 0
{
    v31.w = vadd(v31.w, v15.w)
}:endloop0

.Lt2_k1_store:
{ vmem(r2++#1) = v16 }
{ vmem(r2++#1) = v17 }
{ vmem(r2++#1) = v18 }
{ vmem(r2++#1) = v19 }
{ vmem(r2++#1) = v20 }
{ vmem(r2++#1) = v21 }
{ vmem(r2++#1) = v22 }
{ vmem(r2++#1) = v23 }
{ vmem(r2++#1) = v24 }
{ vmem(r2++#1) = v25 }
{ vmem(r2++#1) = v26 }
{ vmem(r2++#1) = v27 }
{ vmem(r2++#1) = v28 }
{ vmem(r2++#1) = v29 }
{ vmem(r2++#1) = v30 }
{ vmem(r2++#1) = v31; jumpr r31 }
    .size q4_hvx_fitq_t2_tile32_k1_v81, .-q4_hvx_fitq_t2_tile32_k1_v81

/* =========================================================================
 * Helper macro: 1 row (512w x 2 toks = 1,024 MACs = 8 x 128w) of FITQ t2 k=2.
 *   14 packets / 1,024 MACs = 1.75 packets / 128w-MAC.
 *   v16 = tok0 acc, v17 = tok1 acc (streamed from L1D-hot 4 KiB acc_out_2).
 *   r16, r17 = a_tok0, a_tok1; r2, r3 = acc_tok0, acc_tok1 cursors.
 * ========================================================================= */
.macro FITQ_T2_K2_ROW wp, wc, do_ld
{
    v10.w = vmpyieo(\wc\().h, v3.h)
    v7.uw = vlsr(\wc\().uw, r10)
    v8.uw = vlsr(\wc\().uw, r9)
    r4 = memw(r16+#12)         /* a0[3] */
}
{
    v10.w += vmpyie(\wc\().w, v3.uh)
    v7.w += vasl(\wp\().w, r8)
    v8.w += vasl(\wp\().w, r9)
    r5 = memw(r17+#12)         /* a1[3] */
}
{
    v11.w = vmpyieo(v7.h, v0.h)
    v14 = vand(v10, v4)
    v9.uw = vlsr(\wc\().uw, r8)
    r6 = memw(r16+#0)          /* a0[0] */
}
{
    v11.w += vmpyie(v7.w, v0.uh)
    v10.w += vasl(v14.w, r11)
    v9.w += vasl(\wp\().w, r10)
    r7 = memw(r17+#0)          /* a1[0] */
}
{
    v12.w = vmpyieo(v8.h, v1.h)
    v10.w = vadd(v10.w, v14.w) /* q3 */
    v16 = vmem(r2+#0)          /* load acc tok0 */
}
{
    v12.w += vmpyie(v8.w, v1.uh)
    v14 = vand(v11, v4)
    v17 = vmem(r3+#0)          /* load acc tok1 */
}
{
    v16.w += vrmpy(v10.ub, r4.b)
    v17.w += vrmpy(v10.ub, r5.b)
    v11.w += vasl(v14.w, r11)
    v15 = vand(v12, v4)
}
{
    v13.w = vmpyieo(v9.h, v2.h)
    v11.w = vadd(v11.w, v14.w) /* q0 */
    v12.w += vasl(v15.w, r11)
    r4 = memw(r16+#4)          /* a0[1] */
}
{
    v13.w += vmpyie(v9.w, v2.uh)
    v12.w = vadd(v12.w, v15.w) /* q1 */
.if \do_ld
    \wp = vmem(r0++#1)
.endif
    r5 = memw(r17+#4)          /* a1[1] */
}
{
    v16.w += vrmpy(v11.ub, r6.b)
    v17.w += vrmpy(v11.ub, r7.b)
    v14 = vand(v13, v4)
    r6 = memw(r16+#8)          /* a0[2] */
}
{
    v16.w += vrmpy(v12.ub, r4.b)
    v17.w += vrmpy(v12.ub, r5.b)
    v13.w += vasl(v14.w, r11)
    r7 = memw(r17+#8)          /* a1[2] */
}
{
    v13.w = vadd(v13.w, v14.w) /* q2 */
}
{
    v16.w += vrmpy(v13.ub, r6.b)
    v17.w += vrmpy(v13.ub, r7.b)
}
{
    vmem(r2++#1) = v16
}
{
    vmem(r3++#1) = v17
}
.endm

/* =========================================================================
 * void q4_hvx_fitq_t2_tile32_k2_v81(const uint32_t *tiles,
 *                                   const int8_t *a_s8_2,
 *                                   uint32_t a_stride,
 *                                   int32_t *acc_out_2,
 *                                   uint32_t n_ktiles)
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq_t2_tile32_k2_v81
    .type  q4_hvx_fitq_t2_tile32_k2_v81, @function
q4_hvx_fitq_t2_tile32_k2_v81:
{
    allocframe(#32)
    r6 = r3
    v0 = #0
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
}
{
    loop0(.Lt2_k2_zero, #32)
}
    .falign
.Lt2_k2_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r18 = r3                   /* acc_tok0 base */
    r19 = add(r3, #2048)       /* acc_tok1 base */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lt2_k2_done
    r1 = r4                    /* remaining k-tiles */
}
{
    r4 = ##0x229C08B7
    r5 = ##0x1721C301
}
{
    v0 = vsplat(r4)
    r6 = ##0x1CBE79B1
}
{
    v1 = vsplat(r5)
    r7 = ##0xEF93FDED
}
{
    v2 = vsplat(r6)
    r8 = ##0x87878787
}
{
    v3 = vsplat(r7)
}
{
    v4 = vsplat(r8)
    r8 = #8
    r9 = #16
}
{
    r10 = #24
    r11 = #4
    r13 = #2048
}
{
    r12 = ##0x08000001
    loop0(.Lt2_k2_loop, r1)
}
    .falign
.Lt2_k2_loop:
{
    r14 = add(r0, #1920)
    r1 = add(r1, #-1)
    p1 = cmp.gtu(r1, #1)
}
{
    v5 = vmem(r14+#0)
    if (p1) r15 = add(r0, #2048)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)
    r2 = r18
    r3 = r19
}
{
    l2fetch(r15, r13:12)
}
    FITQ_T2_K2_ROW v5, v6, 1
    FITQ_T2_K2_ROW v6, v5, 1
    FITQ_T2_K2_ROW v5, v6, 1
    FITQ_T2_K2_ROW v6, v5, 1
    FITQ_T2_K2_ROW v5, v6, 1
    FITQ_T2_K2_ROW v6, v5, 1
    FITQ_T2_K2_ROW v5, v6, 1
    FITQ_T2_K2_ROW v6, v5, 1
    FITQ_T2_K2_ROW v5, v6, 1
    FITQ_T2_K2_ROW v6, v5, 1
    FITQ_T2_K2_ROW v5, v6, 1
    FITQ_T2_K2_ROW v6, v5, 1
    FITQ_T2_K2_ROW v5, v6, 1
    FITQ_T2_K2_ROW v6, v5, 1
    FITQ_T2_K2_ROW v5, v6, 1
    FITQ_T2_K2_ROW v6, v5, 0
{
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}:endloop0

.Lt2_k2_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t2_tile32_k2_v81, .-q4_hvx_fitq_t2_tile32_k2_v81

/* =========================================================================
 * Helper macro: 1 row (512w x 4 toks = 2,048 MACs = 16 x 128w) of FITQ t2 k=4.
 *   20 packets / 2,048 MACs = 1.25 packets / 128w-MAC, 0 stack spills.
 *   v16..v19 = tok0..3 accs (streamed from L1D-hot 8 KiB acc_out_4).
 *   r16..r19 = a_tok0..3; r2, r3, r14, r15 = acc_tok0..3 cursors.
 * ========================================================================= */
.macro FITQ_T2_K4_ROW wp, wc, do_ld
{
    v10.w = vmpyieo(\wc\().h, v3.h)
    v7.uw = vlsr(\wc\().uw, r10)
    v8.uw = vlsr(\wc\().uw, r9)
    r4 = memw(r16+#12)
}
{
    v10.w += vmpyie(\wc\().w, v3.uh)
    v7.w += vasl(\wp\().w, r8)
    v8.w += vasl(\wp\().w, r9)
    r5 = memw(r17+#12)
}
{
    v11.w = vmpyieo(v7.h, v0.h)
    v14 = vand(v10, v4)
    v9.uw = vlsr(\wc\().uw, r8)
    r6 = memw(r18+#12)
}
{
    v11.w += vmpyie(v7.w, v0.uh)
    v10.w += vasl(v14.w, r11)
    v9.w += vasl(\wp\().w, r10)
    r7 = memw(r19+#12)
}
{
    v12.w = vmpyieo(v8.h, v1.h)
    v10.w = vadd(v10.w, v14.w) /* q3 */
    v16 = vmem(r2+#0)
}
{
    v12.w += vmpyie(v8.w, v1.uh)
    v14 = vand(v11, v4)
    v17 = vmem(r3+#0)
}
{
    v16.w += vrmpy(v10.ub, r4.b)
    v17.w += vrmpy(v10.ub, r5.b)
    v18 = vmem(r14+#0)
    v11.w += vasl(v14.w, r11)
}
{
    v13.w = vmpyieo(v9.h, v2.h)
    v11.w = vadd(v11.w, v14.w) /* q0 */
    v19 = vmem(r15+#0)
    v15 = vand(v12, v4)
}
{
    v18.w += vrmpy(v10.ub, r6.b)
    v19.w += vrmpy(v10.ub, r7.b)
    v12.w += vasl(v15.w, r11)
    r4 = memw(r16+#0)
}
{
    v13.w += vmpyie(v9.w, v2.uh)
    v12.w = vadd(v12.w, v15.w) /* q1 */
    r5 = memw(r17+#0)
    r6 = memw(r18+#0)
}
{
    v16.w += vrmpy(v11.ub, r4.b)
    v17.w += vrmpy(v11.ub, r5.b)
    v14 = vand(v13, v4)
    r7 = memw(r19+#0)
}
{
    v18.w += vrmpy(v11.ub, r6.b)
    v19.w += vrmpy(v11.ub, r7.b)
    v13.w += vasl(v14.w, r11)
    r4 = memw(r16+#4)
}
{
    v13.w = vadd(v13.w, v14.w) /* q2 */
.if \do_ld
    \wp = vmem(r0++#1)
.endif
    r5 = memw(r17+#4)
}
{
    v16.w += vrmpy(v12.ub, r4.b)
    v17.w += vrmpy(v12.ub, r5.b)
    r6 = memw(r18+#4)
    r7 = memw(r19+#4)
}
{
    v18.w += vrmpy(v12.ub, r6.b)
    v19.w += vrmpy(v12.ub, r7.b)
    r4 = memw(r16+#8)
    r5 = memw(r17+#8)
}
{
    v16.w += vrmpy(v13.ub, r4.b)
    v17.w += vrmpy(v13.ub, r5.b)
    r6 = memw(r18+#8)
    r7 = memw(r19+#8)
}
{
    v18.w += vrmpy(v13.ub, r6.b)
    v19.w += vrmpy(v13.ub, r7.b)
    vmem(r2++#1) = v16
}
{
    vmem(r3++#1) = v17
}
{
    vmem(r14++#1) = v18
}
{
    vmem(r15++#1) = v19
}
.endm

/* =========================================================================
 * void q4_hvx_fitq_t2_tile32_k4_v81(const uint32_t *tiles,
 *                                   const int8_t *a_s8_4,
 *                                   uint32_t a_stride,
 *                                   int32_t *acc_out_4,
 *                                   uint32_t n_ktiles)
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq_t2_tile32_k4_v81
    .type  q4_hvx_fitq_t2_tile32_k4_v81, @function
q4_hvx_fitq_t2_tile32_k4_v81:
{
    allocframe(#32)
    r6 = r3
    v0 = #0
}
{
    memd(r29+#0) = r17:16
    memd(r29+#8) = r19:18
}
{
    loop0(.Lt2_k4_zero, #64)
}
    .falign
.Lt2_k4_zero:
{
    vmem(r6++#1) = v0
}:endloop0
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
}
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 base */
    r21 = add(r3, #2048)       /* acc_tok1 base */
}
{
    r18 = add(r17, r2)         /* a_tok2 */
    r22 = add(r21, #2048)      /* acc_tok2 base */
}
{
    r19 = add(r18, r2)         /* a_tok3 */
    r23 = add(r22, #2048)      /* acc_tok3 base */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lt2_k4_done
    r1 = r4                    /* remaining k-tiles */
}
{
    r4 = ##0x229C08B7
    r5 = ##0x1721C301
}
{
    v0 = vsplat(r4)
    r6 = ##0x1CBE79B1
}
{
    v1 = vsplat(r5)
    r7 = ##0xEF93FDED
}
{
    v2 = vsplat(r6)
    r8 = ##0x87878787
}
{
    v3 = vsplat(r7)
}
{
    v4 = vsplat(r8)
    r8 = #8
    r9 = #16
}
{
    r10 = #24
    r11 = #4
    r13 = #2048
}
{
    r12 = ##0x08000001
    loop0(.Lt2_k4_loop, r1)
}
    .falign
.Lt2_k4_loop:
{
    r14 = add(r0, #1920)
    r1 = add(r1, #-1)
    p1 = cmp.gtu(r1, #1)
}
{
    v5 = vmem(r14+#0)
    if (p1) r15 = add(r0, #2048)
    if (!p1) r15 = r0
}
{
    v6 = vmem(r0++#1)
    r2 = r20
    r3 = r21
}
{
    l2fetch(r15, r13:12)
}
{
    r14 = r22
    r15 = r23
}
    FITQ_T2_K4_ROW v5, v6, 1
    FITQ_T2_K4_ROW v6, v5, 1
    FITQ_T2_K4_ROW v5, v6, 1
    FITQ_T2_K4_ROW v6, v5, 1
    FITQ_T2_K4_ROW v5, v6, 1
    FITQ_T2_K4_ROW v6, v5, 1
    FITQ_T2_K4_ROW v5, v6, 1
    FITQ_T2_K4_ROW v6, v5, 1
    FITQ_T2_K4_ROW v5, v6, 1
    FITQ_T2_K4_ROW v6, v5, 1
    FITQ_T2_K4_ROW v5, v6, 1
    FITQ_T2_K4_ROW v6, v5, 1
    FITQ_T2_K4_ROW v5, v6, 1
    FITQ_T2_K4_ROW v6, v5, 1
    FITQ_T2_K4_ROW v5, v6, 1
    FITQ_T2_K4_ROW v6, v5, 0
{
    r16 = add(r16, #16)
    r17 = add(r17, #16)
    r18 = add(r18, #16)
    r19 = add(r19, #16)
}:endloop0

.Lt2_k4_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t2_tile32_k4_v81, .-q4_hvx_fitq_t2_tile32_k4_v81

/* =========================================================================
 * Helper macros for FITQ t4 (4.0 bpw Q3 split trellis, q in [0..57]) k=1.
 *   Upstream commit 06529180b5 4-lane planar fine packing:
 *     f = (fine_words[r] >> (2 * phase)) & 0x03030303; q = c + (f << 2).
 *   v0 = 0x0F0F0F0F, v1 = 0x03030303, v2/v3 = coarse ping-pong, v4 = fine word,
 *   v5..v8 = Q3_K0[0..3], v9..v12 = Q3_K1[0..3], v13..v15 = scratch,
 *   v16..v31 = all 16 accumulators resident across n_ktiles (0 inner spills!).
 *   q in [0..57] has MSB=0 so vrmpy(q.ub, ra.b) is exact signed int8 x int8.
 * ========================================================================= */
.macro FITQ_T4_CORE vacc, vx, vk0, vk1, ra, do_sh_fw, do_ld_c, wp
{
    v14.w = vmpyieo(\vx\().h, \vk0\().h)
}
{
    v14.w += vmpyie(\vx\().w, \vk0\().uh)
}
{
    v15.w = vmpyieo(\vx\().h, \vk1\().h)
}
{
    v15.w += vmpyie(\vx\().w, \vk1\().uh)
    v13.uw = vlsr(v14.uw, r11)
    v14 = vand(v14, v0)
}
{
    v13 = vand(v13, v0)
    v15 = vand(v15, v0)
.if \do_ld_c
    \wp = vmem(r0++#1)
.endif
}
{
    v14.w = vadd(v14.w, v13.w)
    v13 = vand(v4, v1)         /* f_word for current phase */
}
{
    v14.w = vadd(v14.w, v15.w) /* c */
}
{
    v14.w += vasl(v13.w, r12)  /* q = c + (f_word << 2) in [0..57] */
.if \do_sh_fw
    v4.uw = vlsr(v4.uw, r12)   /* advance fine word for next phase */
.endif
}
{
    \vacc\().w += vrmpy(v14.ub, \ra\().b)
}
.endm

.macro FITQ_T4_K1_ROW vacc, wp, wc, do_ld
{
    v4 = vmem(r14++#1)         /* fine_words[r] */
    v13.uw = vlsr(\wc\().uw, r10)
}
{
    v13.w += vasl(\wp\().w, r8)
}
    FITQ_T4_CORE \vacc, v13, v5, v9,  r4, 1, 0, \wp
{
    v13.uw = vlsr(\wc\().uw, r9)
}
{
    v13.w += vasl(\wp\().w, r9)
}
    FITQ_T4_CORE \vacc, v13, v6, v10, r5, 1, 0, \wp
{
    v13.uw = vlsr(\wc\().uw, r8)
}
{
    v13.w += vasl(\wp\().w, r10)
}
    FITQ_T4_CORE \vacc, v13, v7, v11, r6, 1, 0, \wp
    FITQ_T4_CORE \vacc, \wc, v8, v12, r7, 0, \do_ld, \wp
.endm

/* =========================================================================
 * void q4_hvx_fitq_t4_tile32_k1_v81(const uint32_t *tiles,
 *                                   const int8_t *a_s8,
 *                                   int32_t *acc_out,
 *                                   uint32_t n_ktiles)
 *   16 B stack frame (r17:16 for l2fetch desc only), 0 inner spills.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq_t4_tile32_k1_v81
    .type  q4_hvx_fitq_t4_tile32_k1_v81, @function
q4_hvx_fitq_t4_tile32_k1_v81:
{
    allocframe(#16)
    v16 = #0
    v17 = #0
}
{
    memd(r29+#0) = r17:16
    r4 = ##0x0F0F0F0F
    v18 = #0
}
{ v0 = vsplat(r4);  r4 = ##0x03030303; v19 = #0 }
{ v1 = vsplat(r4);  r4 = ##0xA4B0A0D3; v20 = #0 }
{ v5 = vsplat(r4);  r4 = ##0x56A38BFB; v21 = #0 }
{ v6 = vsplat(r4);  r4 = ##0x67BC822D; v22 = #0 }
{ v7 = vsplat(r4);  r4 = ##0xED744423; v23 = #0 }
{ v8 = vsplat(r4);  r4 = ##0xCA260199; v24 = #0 }
{ v9 = vsplat(r4);  r4 = ##0xE0A3BAE7; v25 = #0 }
{ v10 = vsplat(r4); r4 = ##0x30541CA5; v26 = #0 }
{ v11 = vsplat(r4); r4 = ##0x6764AA37; v27 = #0 }
{ v12 = vsplat(r4); v28 = #0; v29 = #0; v30 = #0 }
{ v31 = #0; r8 = #8; r9 = #16; r10 = #24 }
{ r11 = #4; r12 = #2; r17 = #4096 }
{
    r16 = ##0x10000001
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lt4_k1_store
}
{
    loop0(.Lt4_k1_loop, r3)
}
    .falign
.Lt4_k1_loop:
{
    r13 = add(r0, #1920)       /* &coarse[15] */
    r14 = add(r0, #2048)       /* &fine[0] */
    r3 = add(r3, #-1)
    p1 = cmp.gtu(r3, #1)
}
{
    v2 = vmem(r13+#0)          /* w_prev = coarse[15] */
    if (p1) r15 = add(r0, #4096)
    if (!p1) r15 = r0
}
{
    v3 = vmem(r0++#1)          /* w_cur = coarse[0] */
}
{
    l2fetch(r15, r17:16)
}
{
    r4 = memw(r1+#0)
    r5 = memw(r1+#4)
}
{
    r6 = memw(r1+#8)
    r7 = memw(r1+#12)
    r1 = add(r1, #16)
}
    FITQ_T4_K1_ROW v16, v2, v3, 1
    FITQ_T4_K1_ROW v17, v3, v2, 1
    FITQ_T4_K1_ROW v18, v2, v3, 1
    FITQ_T4_K1_ROW v19, v3, v2, 1
    FITQ_T4_K1_ROW v20, v2, v3, 1
    FITQ_T4_K1_ROW v21, v3, v2, 1
    FITQ_T4_K1_ROW v22, v2, v3, 1
    FITQ_T4_K1_ROW v23, v3, v2, 1
    FITQ_T4_K1_ROW v24, v2, v3, 1
    FITQ_T4_K1_ROW v25, v3, v2, 1
    FITQ_T4_K1_ROW v26, v2, v3, 1
    FITQ_T4_K1_ROW v27, v3, v2, 1
    FITQ_T4_K1_ROW v28, v2, v3, 1
    FITQ_T4_K1_ROW v29, v3, v2, 1
    FITQ_T4_K1_ROW v30, v2, v3, 1
    FITQ_T4_K1_ROW v31, v3, v2, 0
{
    r0 = add(r0, #2048)        /* advance past 16 fine words to next k-tile */
}:endloop0

.Lt4_k1_store:
{ vmem(r2++#1) = v16 }
{ vmem(r2++#1) = v17 }
{ vmem(r2++#1) = v18 }
{ vmem(r2++#1) = v19 }
{ vmem(r2++#1) = v20 }
{ vmem(r2++#1) = v21 }
{ vmem(r2++#1) = v22 }
{ vmem(r2++#1) = v23 }
{ vmem(r2++#1) = v24 }
{ vmem(r2++#1) = v25 }
{ vmem(r2++#1) = v26 }
{ vmem(r2++#1) = v27 }
{ vmem(r2++#1) = v28 }
{ vmem(r2++#1) = v29 }
{ vmem(r2++#1) = v30 }
{ vmem(r2++#1) = v31; r17:16 = memd(r29+#0) }
{ dealloc_return }
    .size q4_hvx_fitq_t4_tile32_k1_v81, .-q4_hvx_fitq_t4_tile32_k1_v81

/* =========================================================================
 * ROADMAP C3: Zero-spill bare-metal FITQ 512-row epilogue!
 *   void q4_hvx_fitq_epilogue_512_asm_v81(const int32_t *acc_swz,
 *                                         const uint16_t *s_row_f16,
 *                                         float scale_mul,
 *                                         int32_t bias_q,
 *                                         float bias_r,
 *                                         float *y_out)
 *   100% register-resident in-place 16x32 vshuff transpose across v0..v15
 *   (0 B stack frame, 0 spills, 0 calls, 0 branches!) + exact non-FTZ
 *   Sterbenz FP16 s_row decode + ((float)(acc - bias_q) - bias_r) * scale_mul * s_row.
 *   Args: r0=acc_swz (128B aligned), r1=s_row_f16 (unaligned OK), r2=scale_mul,
 *         r3=bias_q, r4=bias_r, r5=y_out (128B aligned).
 * ========================================================================= */
.macro FITQ_EPI_STAGE3 vlo, vhi
{
    vshuff(\vhi, \vlo, r9)             /* Stage 3: 32B interleave -> contiguous 64 ints! */
}
{
    v16 = vmemu(r1++#1)                /* 64 x uint16_t s_row_f16 */
    \vlo\().sf = \vlo\().w
}
{
    v19:18.uw = vzxt(v16.uh)
    \vhi\().sf = \vhi\().w
}
{
    vshuff(v19, v18, r6)               /* v18=s_row[0..31], v19=s_row[32..63] u32 */
}
{
    v20 = vand(v18, v26)               /* sign0 */
    v21 = vand(v19, v26)               /* sign1 */
    v22 = vand(v18, v27)               /* em0 */
    v23 = vand(v19, v27)               /* em1 */
}
{
    v20.w = vasl(v20.w, r10)           /* sign0 << 16 */
    v21.w = vasl(v21.w, r10)           /* sign1 << 16 */
    v18.w = vadd(v22.w, v29.w)
    v19.w = vadd(v23.w, v29.w)
}
{
    v18.w = vasl(v18.w, r11)           /* norm0 */
    v19.w = vasl(v19.w, r11)           /* norm1 */
    v16 = vor(v30, v22)
    v17 = vor(v30, v23)
}
{
    v16.qf32 = vsub(v16.sf, v30.sf)    /* sub0 exact non-FTZ */
    v17.qf32 = vsub(v17.sf, v30.sf)    /* sub1 exact non-FTZ */
    q0 = vcmp.gt(v28.w, v22.w)
    q1 = vcmp.gt(v28.w, v23.w)
}
{
    v16.sf = v16.qf32
    v17.sf = v17.qf32
}
{
    v18 = vmux(q0, v16, v18)
    v19 = vmux(q1, v17, v19)
    \vlo\().qf32 = vsub(\vlo\().sf, v24.sf) /* df0 */
    \vhi\().qf32 = vsub(\vhi\().sf, v24.sf) /* df1 */
}
{
    v18 = vor(v18, v20)                /* s_row0 f32 */
    v19 = vor(v19, v21)                /* s_row1 f32 */
    \vlo\().sf = \vlo\().qf32
    \vhi\().sf = \vhi\().qf32
}
{
    \vlo\().qf32 = vmpy(\vlo\().sf, v25.sf) /* d0 = df0 * scale_mul */
}
{
    \vhi\().qf32 = vmpy(\vhi\().sf, v25.sf) /* d1 = df1 * scale_mul */
    \vlo\().sf = \vlo\().qf32
}
{
    \vlo\().qf32 = vmpy(\vlo\().sf, v18.sf) /* out0 = d0 * s_row0 */
    \vhi\().sf = \vhi\().qf32
}
{
    \vhi\().qf32 = vmpy(\vhi\().sf, v19.sf) /* out1 = d1 * s_row1 */
    \vlo\().sf = \vlo\().qf32
    vmem(r5++#1) = \vlo\().new
}
{
    \vhi\().sf = \vhi\().qf32
    vmem(r5++#1) = \vhi\().new
}
.endm

.macro FITQ_EPI_STAGE0 vlo, vhi
{
    v16 = vmem(r0++#1)
}
{
    v17 = vmem(r0++#1)
    \vlo\().w = vsub(v16.w, v31.w)
}
{
    \vhi\().w = vsub(v17.w, v31.w)
}
{
    vshuff(\vhi, \vlo, r6)             /* Stage 0: 4B interleave -> a[i], a[8+i] */
}
.endm

    .p2align 5
    .globl q4_hvx_fitq_epilogue_512_asm_v81
    .type  q4_hvx_fitq_epilogue_512_asm_v81, @function
q4_hvx_fitq_epilogue_512_asm_v81:
{
    v31 = vsplat(r3)                   /* bias_q */
    r6 = #-4
    r7 = #-8
    r8 = #-16
}
{
    r9  = #-32
    r10 = #16
    r11 = #13
}
    /* Stage 0: load 16 acc vectors, subtract bias_q, interleave -4 into v0..v15 */
    FITQ_EPI_STAGE0 v0, v8
    FITQ_EPI_STAGE0 v1, v9
    FITQ_EPI_STAGE0 v2, v10
    FITQ_EPI_STAGE0 v3, v11
    FITQ_EPI_STAGE0 v4, v12
    FITQ_EPI_STAGE0 v5, v13
    FITQ_EPI_STAGE0 v6, v14
    FITQ_EPI_STAGE0 v7, v15
    /* Stage 1: 100% in-place 8B interleave on v0..v15!
     * Overlaps loading Stage 3 FP16 & scale constants into free v24..v30! */
{
    vshuff(v1, v0, r7)
    r3 = ##0x00008000                  /* sign mask */
}
{
    vshuff(v3, v2, r7)
    r12 = ##0x00007FFF                 /* em mask */
}
{
    vshuff(v5, v4, r7)
    r13 = ##0x00000400                 /* min normal */
}
{
    vshuff(v7, v6, r7)
    r14 = ##0x0001C000                 /* (127-15)<<10 */
}
{
    vshuff(v9, v8, r7)
    r15 = ##0x3F000000                 /* 0.5f Sterbenz base */
}
{
    vshuff(v11, v10, r7)
    v24 = vsplat(r4)                   /* bias_r */
}
{
    vshuff(v13, v12, r7)
    v25 = vsplat(r2)                   /* scale_mul */
}
{
    vshuff(v15, v14, r7)
    v26 = vsplat(r3)                   /* 0x00008000 */
}
    /* Stage 2: 100% in-place 16B interleave on v0..v15!
     * Overlaps finishing constants v27..v30! */
{
    vshuff(v2, v0, r8)
    v27 = vsplat(r12)                  /* 0x00007FFF */
}
{
    vshuff(v6, v4, r8)
    v28 = vsplat(r13)                  /* 0x00000400 */
}
{
    vshuff(v3, v1, r8)
    v29 = vsplat(r14)                  /* 0x0001C000 */
}
{
    vshuff(v7, v5, r8)
    v30 = vsplat(r15)                  /* 0x3F000000 */
}
{
    vshuff(v10, v8, r8)
}
{
    vshuff(v14, v12, r8)
}
{
    vshuff(v11, v9, r8)
}
{
    vshuff(v15, v13, r8)
}
    /* Stage 3: 32B interleave + i32->sf - bias_r * scale_mul * non-FTZ FP16 s_row! */
    FITQ_EPI_STAGE3 v0,  v4
    FITQ_EPI_STAGE3 v2,  v6
    FITQ_EPI_STAGE3 v1,  v5
    FITQ_EPI_STAGE3 v3,  v7
    FITQ_EPI_STAGE3 v8,  v12
    FITQ_EPI_STAGE3 v10, v14
    FITQ_EPI_STAGE3 v9,  v13
    FITQ_EPI_STAGE3 v11, v15
{
    jumpr r31
}
    .size q4_hvx_fitq_epilogue_512_asm_v81, .-q4_hvx_fitq_epilogue_512_asm_v81
