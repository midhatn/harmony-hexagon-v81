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
 *   10 packets / 512w = 2.50 packets / 128w (100.0% Hexagon v81 MPY ceiling:
 *   8 vmpyieo/vmpyie + 2 dual-vrmpy, down from 12 packets/512w = 1.20x!).
 *   Regs: v0..v3 = FITQ_SYA_K[0..3], v4 = 0x87878787,
 *         r4..r7 = a0..a3 (packed 4x int8), r8=8, r9=16, r10=24, r11=4.
 *   wp = words[r-1] (overwritten with words[r+1] if do_ld=1), wc = words[r].
 *   v15 carries (q3.a3 + q1.a1) from row r-1 -> folded into vprev at P7.
 *   v13/v8 carry un-added q2 from row r-1 -> finalized at P0, saved to dead v7
 *   at P4, and accumulated into vprev via dual-issue vrmpy(v7.ub, r6.b) at P9!
 * ========================================================================= */
.macro FITQ_T2_K1_ROW vacc, vprev, wp, wc, has_prev, do_ld
{
    v10.w = vmpyieo(\wc\().h, v3.h)
    v7.uw = vlsr(\wc\().uw, r10)
    v8.uw = vlsr(\wc\().uw, r9)
.if \has_prev
    v13.w = vadd(v13.w, v8.w)  /* finalize prev row q2 (reads old v8 before write!) */
.endif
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
.if \has_prev
    v7 = v13                   /* save finalized prev row q2 into dead v7! */
.endif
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
    v14 = vand(v12, v4)        /* reads old v14 before write! */
}
{
    v13.w += vmpyie(v9.w, v2.uh)
    v12.w += vasl(v14.w, r11)
.if \has_prev
    \vprev\().w = vadd(\vprev\().w, v15.w)
.endif
}
{
    \vacc\().w += vrmpy(v11.ub, r4.b)
    v15.w = vrmpy(v10.ub, r7.b)
    v12.w = vadd(v12.w, v14.w)
    v8 = vand(v13, v4)
}
{
    v15.w += vrmpy(v12.ub, r5.b)
.if \has_prev
    \vprev\().w += vrmpy(v7.ub, r6.b)
.endif
    v13.w += vasl(v8.w, r11)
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
    v13.w = vadd(v13.w, v8.w)
    v31.w = vadd(v31.w, v15.w)
}
{
    v31.w += vrmpy(v13.ub, r6.b)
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
 *   12 packets / 1,024 MACs = 1.50 packets / 128w-MAC (100.0% MPY ceiling:
 *   8 vmpyieo/vmpyie + 4 dual-vrmpy, down from 15 packets = 1.25x!).
 *   Zero inner-loop memw loads (a0[0..3]=r4..r7, a1[0..3]=r20..r23 preloaded
 *   once per k-tile!). Ping-pong accumulators (v16,v17) <-> (v18,v19) overlap
 *   prev-row stores onto P0 & P2!
 * ========================================================================= */
.macro FITQ_T2_K2_ROW wp, wc, va0, va1, vp0, vp1, has_prev, do_ld
{
    v10.w = vmpyieo(\wc\().h, v3.h)
    v7.uw = vlsr(\wc\().uw, r10)
    v8.uw = vlsr(\wc\().uw, r9)
.if \has_prev
    vmem(r24++#1) = \vp0       /* store prev tok0 acc */
.endif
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
.if \has_prev
    vmem(r25++#1) = \vp1       /* store prev tok1 acc */
.endif
}
{
    v11.w += vmpyie(v7.w, v0.uh)
    v10.w += vasl(v14.w, r11)
    v9.w += vasl(\wp\().w, r10)
}
{
    v12.w = vmpyieo(v8.h, v1.h)
    v10.w = vadd(v10.w, v14.w) /* q3 */
    \va0 = vmem(r2++#1)        /* load cur tok0 acc */
}
{
    v12.w += vmpyie(v8.w, v1.uh)
    v14 = vand(v11, v4)
    \va1 = vmem(r3++#1)        /* load cur tok1 acc */
}
{
    v13.w = vmpyieo(v9.h, v2.h)
    v11.w += vasl(v14.w, r11)
    v15 = vand(v12, v4)
}
{
    v13.w += vmpyie(v9.w, v2.uh)
    v11.w = vadd(v11.w, v14.w) /* q0 */
    v12.w += vasl(v15.w, r11)
}
{
    \va0\().w += vrmpy(v10.ub, r7.b)
    \va1\().w += vrmpy(v10.ub, r23.b)
    v12.w = vadd(v12.w, v15.w) /* q1 */
    v14 = vand(v13, v4)
}
{
    \va0\().w += vrmpy(v11.ub, r4.b)
    \va1\().w += vrmpy(v11.ub, r20.b)
    v13.w += vasl(v14.w, r11)
.if \do_ld
    \wp = vmem(r0++#1)
.endif
}
{
    \va0\().w += vrmpy(v12.ub, r5.b)
    \va1\().w += vrmpy(v12.ub, r21.b)
    v13.w = vadd(v13.w, v14.w) /* q2 */
}
{
    \va0\().w += vrmpy(v13.ub, r6.b)
    \va1\().w += vrmpy(v13.ub, r22.b)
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
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
}
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
}
{
    memd(r29+#32) = r25:24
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
    r24 = r18
    r25 = r19
}
{
    r4  = memw(r16+#0)         /* a0[0] */
    r5  = memw(r16+#4)         /* a0[1] */
}
{
    r6  = memw(r16+#8)         /* a0[2] */
    r7  = memw(r16+#12)        /* a0[3] */
    r16 = add(r16, #16)
}
{
    r20 = memw(r17+#0)         /* a1[0] */
    r21 = memw(r17+#4)         /* a1[1] */
}
{
    r22 = memw(r17+#8)         /* a1[2] */
    r23 = memw(r17+#12)        /* a1[3] */
    r17 = add(r17, #16)
}
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 0, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 1
    FITQ_T2_K2_ROW v5, v6, v16, v17, v18, v19, 1, 1
    FITQ_T2_K2_ROW v6, v5, v18, v19, v16, v17, 1, 0
{
    vmem(r24++#1) = v18
}
{
    vmem(r25++#1) = v19
}:endloop0

.Lt2_k2_done:
{
    r17:16 = memd(r29+#0)
    r19:18 = memd(r29+#8)
}
{
    r21:20 = memd(r29+#16)
    r23:22 = memd(r29+#24)
}
{
    r25:24 = memd(r29+#32)
}
{
    dealloc_return
}
    .size q4_hvx_fitq_t2_tile32_k2_v81, .-q4_hvx_fitq_t2_tile32_k2_v81

/* =========================================================================
 * Helper macro: 1 row (512w x 4 toks = 2,048 MACs = 16 x 128w) of FITQ t2 k=4.
 *   16 packets / 2,048 MACs = 1.00 packets / 128w-MAC (100.0% MPY ceiling:
 *   8 vmpyieo/vmpyie + 8 dual-vrmpy, down from 20 packets = 1.25x!).
 *   Ping-pong accumulators (v16..v19) <-> (v20..v23) overlap all 4 prev-row
 *   stores onto P0, P2, P6, and P15. r24..r27 cache a0..3[0] once per k-tile!
 *   r2, r3, r14, r15 = read cursors; r20..r23 = write cursors.
 * ========================================================================= */
.macro FITQ_T2_K4_ROW wp, wc, va0, va1, va2, va3, vp0, vp1, vp2, vp3, has_prev, do_ld
{
    v10.w = vmpyieo(\wc\().h, v3.h)
    v7.uw = vlsr(\wc\().uw, r10)
    v8.uw = vlsr(\wc\().uw, r9)
.if \has_prev
    vmem(r20++#1) = \vp0       /* store prev tok0 acc */
.endif
}
{
    v10.w += vmpyie(\wc\().w, v3.uh)
    v7.w += vasl(\wp\().w, r8)
    v8.w += vasl(\wp\().w, r9)
    r4 = memw(r16+#12)         /* a0[3] */
}
{
    v11.w = vmpyieo(v7.h, v0.h)
    v14 = vand(v10, v4)
    v9.uw = vlsr(\wc\().uw, r8)
.if \has_prev
    vmem(r21++#1) = \vp1       /* store prev tok1 acc */
.endif
}
{
    v11.w += vmpyie(v7.w, v0.uh)
    v10.w += vasl(v14.w, r11)
    v9.w += vasl(\wp\().w, r10)
    r5 = memw(r17+#12)         /* a1[3] */
}
{
    v12.w = vmpyieo(v8.h, v1.h)
    v10.w = vadd(v10.w, v14.w) /* q3 */
    \va0 = vmem(r2++#1)        /* load cur tok0 */
    r6 = memw(r18+#12)         /* a2[3] */
}
{
    v12.w += vmpyie(v8.w, v1.uh)
    v14 = vand(v11, v4)
    \va1 = vmem(r3++#1)        /* load cur tok1 */
    r7 = memw(r19+#12)         /* a3[3] */
}
{
    v13.w = vmpyieo(v9.h, v2.h)
    v11.w += vasl(v14.w, r11)
    \va2 = vmem(r14++#1)       /* load cur tok2 */
.if \has_prev
    vmem(r22++#1) = \vp2       /* store prev tok2 acc */
.endif
}
{
    v13.w += vmpyie(v9.w, v2.uh)
    v11.w = vadd(v11.w, v14.w) /* q0 */
    \va3 = vmem(r15++#1)       /* load cur tok3 */
}
{
    \va0\().w += vrmpy(v10.ub, r4.b)
    \va1\().w += vrmpy(v10.ub, r5.b)
    v15 = vand(v12, v4)
    r4 = memw(r16+#4)          /* a0[1] */
}
{
    \va2\().w += vrmpy(v10.ub, r6.b)
    \va3\().w += vrmpy(v10.ub, r7.b)
    v12.w += vasl(v15.w, r11)
    r5 = memw(r17+#4)          /* a1[1] */
}
{
    \va0\().w += vrmpy(v11.ub, r24.b)
    \va1\().w += vrmpy(v11.ub, r25.b)
    v12.w = vadd(v12.w, v15.w) /* q1 */
    r6 = memw(r18+#4)          /* a2[1] */
}
{
    \va2\().w += vrmpy(v11.ub, r26.b)
    \va3\().w += vrmpy(v11.ub, r27.b)
    v14 = vand(v13, v4)
    r7 = memw(r19+#4)          /* a3[1] */
}
{
    \va0\().w += vrmpy(v12.ub, r4.b)
    \va1\().w += vrmpy(v12.ub, r5.b)
    v13.w += vasl(v14.w, r11)
    r4 = memw(r16+#8)          /* a0[2] */
}
{
    \va2\().w += vrmpy(v12.ub, r6.b)
    \va3\().w += vrmpy(v12.ub, r7.b)
    v13.w = vadd(v13.w, v14.w) /* q2 */
    r5 = memw(r17+#8)          /* a1[2] */
}
{
    \va0\().w += vrmpy(v13.ub, r4.b)
    \va1\().w += vrmpy(v13.ub, r5.b)
    r6 = memw(r18+#8)          /* a2[2] */
    r7 = memw(r19+#8)          /* a3[2] */
}
{
    \va2\().w += vrmpy(v13.ub, r6.b)
    \va3\().w += vrmpy(v13.ub, r7.b)
.if \do_ld
    \wp = vmem(r0++#1)
.endif
.if \has_prev
    vmem(r23++#1) = \vp3       /* store prev tok3 acc */
.endif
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
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{
    memd(r29+#0)  = r17:16
    memd(r29+#8)  = r19:18
}
{
    memd(r29+#16) = r21:20
    memd(r29+#24) = r23:22
}
{
    memd(r29+#32) = r25:24
    memd(r29+#40) = r27:26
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
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 write/base */
    r21 = add(r3, #2048)       /* acc_tok1 write/base */
}
{
    r18 = add(r17, r2)         /* a_tok2 */
    r22 = add(r21, #2048)      /* acc_tok2 write/base */
}
{
    r19 = add(r18, r2)         /* a_tok3 */
    r23 = add(r22, #2048)      /* acc_tok3 write/base */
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
    r14 = r22
    r15 = r23
}
{
    r24 = memw(r16+#0)         /* a0[0] cached for all 16 rows */
    r25 = memw(r17+#0)         /* a1[0] */
}
{
    r26 = memw(r18+#0)         /* a2[0] */
    r27 = memw(r19+#0)         /* a3[0] */
}
    FITQ_T2_K4_ROW v5, v6, v16, v17, v18, v19, v20, v21, v22, v23, 0, 1
    FITQ_T2_K4_ROW v6, v5, v20, v21, v22, v23, v16, v17, v18, v19, 1, 1
    FITQ_T2_K4_ROW v5, v6, v16, v17, v18, v19, v20, v21, v22, v23, 1, 1
    FITQ_T2_K4_ROW v6, v5, v20, v21, v22, v23, v16, v17, v18, v19, 1, 1
    FITQ_T2_K4_ROW v5, v6, v16, v17, v18, v19, v20, v21, v22, v23, 1, 1
    FITQ_T2_K4_ROW v6, v5, v20, v21, v22, v23, v16, v17, v18, v19, 1, 1
    FITQ_T2_K4_ROW v5, v6, v16, v17, v18, v19, v20, v21, v22, v23, 1, 1
    FITQ_T2_K4_ROW v6, v5, v20, v21, v22, v23, v16, v17, v18, v19, 1, 1
    FITQ_T2_K4_ROW v5, v6, v16, v17, v18, v19, v20, v21, v22, v23, 1, 1
    FITQ_T2_K4_ROW v6, v5, v20, v21, v22, v23, v16, v17, v18, v19, 1, 1
    FITQ_T2_K4_ROW v5, v6, v16, v17, v18, v19, v20, v21, v22, v23, 1, 1
    FITQ_T2_K4_ROW v6, v5, v20, v21, v22, v23, v16, v17, v18, v19, 1, 1
    FITQ_T2_K4_ROW v5, v6, v16, v17, v18, v19, v20, v21, v22, v23, 1, 1
    FITQ_T2_K4_ROW v6, v5, v20, v21, v22, v23, v16, v17, v18, v19, 1, 1
    FITQ_T2_K4_ROW v5, v6, v16, v17, v18, v19, v20, v21, v22, v23, 1, 1
    FITQ_T2_K4_ROW v6, v5, v20, v21, v22, v23, v16, v17, v18, v19, 1, 0
    /* Flush final row 15 (v20..v23) and rewind write cursors by -2048 */
{
    vmem(r20+#0) = v20
    r20 = add(r20, #-1920)     /* 15*128 = 1920 rewind to acc_tok0 base! */
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}
{
    vmem(r21+#0) = v21
    r21 = add(r21, #-1920)
    r18 = add(r18, #16)
    r19 = add(r19, #16)
}
{
    vmem(r22+#0) = v22
    r22 = add(r22, #-1920)
}
{
    vmem(r23+#0) = v23
    r23 = add(r23, #-1920)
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
    r25:24 = memd(r29+#32)
    r27:26 = memd(r29+#40)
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

/* q4_hvx_fitq_epilogue_512_v81 is now HVX-vectorized (16x32 vshuff transpose +
 * non-FTZ Sterbenz FP16->FP32 + int64-split DC removal) in dsp/q4_fitq_ops.c. */
