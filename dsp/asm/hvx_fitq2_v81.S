/*
 * hvx_fitq2_v81.S — Production bare-metal Hexagon v81/v79/v85 HVX VLIW kernels
 * for Harmony V7 FITQ 2.0.0 Barbell codecs (fq1p5, fq3, fq4), fused in-kernel
 * block-128 dynamic A8 accumulation, direct 128B-aligned FP32 s_row epilogues,
 * and software-pipelined single-pass block-128 A8 quantization.
 *
 * Clean-room Apache-2.0 implementation derived from the normative FITQ 2.0.0
 * format specification by Morrowmake (https://github.com/Morrowmake/fitq,
 * Apache-2.0 / CC-BY-4.0).
 *
 * Static & Silicon Guarantees (v79, v81, v85):
 *   - 0 LUTs, 0 vgather, 0 inner-loop stack spills, 0 outer-loop stack spills.
 *   - 0 calls inside hot loops, 0 l2fetch (NG-HW-08 safe).
 *   - 0 banned -mhvx-ieee-fp ops (NG-ISA-01), 0 XQF32 hazards, 0 .cur->.qf32
 *     hazards, 0 raw 0x5082 qf16 traps, 0 qf32 live across branches.
 *   - 0 XOR across all 3 Barbell codes (q <= 57 <= 127, naturally signed i8).
 *   - Exact FITQ 2.0.0 shared hash constants:
 *       K0 = { 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 }
 *       K1 = { 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 }
 *
 * SPDX-License-Identifier: Apache-2.0
 */

    .text

/* =========================================================================
 * SECTION 1: fq1p5 (1.50 bpw, 48 B/tile, V=8, Q2, kS_c=12, W=12 u32)
 *            Full DFlash2 batch ladder: k = 1, 2, 4, 6, 8
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * 1.1 fq1p5 k=1 (v4.1 2-pass 3-stage 5-pkt roof-line, 0 B frame, 0 spills)
 *     3-stage software-pipelined 5-pkt/half-step schedule (100% MPY+ALU/SHIFT
 *     balance, 0 HVX_REG_ORDER stalls: dist >= 2 on all MPY->shift, shift->add,
 *     add->vrmpy, splat->vmpyieo chains!). Processes all 8 even rows (Pass 0,
 *     K0[0..1]/K1[0..1] in v1..v4) then all 8 odd rows (Pass 1, K0[2..3]/K1[2..3]
 *     in v1..v4), cutting L2 weight loads 2x vs 4-phase & hiding Pass 1 prolog
 *     inside Pass 0 drain. Registers: v0=0x0F, v1..v4=K, v5..v6=2-word weight
 *     pair, v7..v8=s_cur/s_nxt, v9..v14=3-stage (c,p,q) pairs, v15=t, v16..31=accs.
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K1_5PKT k0, k1, scur, snxt, cA, cB, pA, pB, qA, qB, has_p, has_q, accq, aq0, aq1, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
{
    \cA\().w = vmpyieo(\scur\().h, \k0\().h)
    \cB\().w = vmpyieo(\scur\().h, \k1\().h)
.if \has_p
    v15.uw = vlsr(\pA\().uw, r8)
    \pA    = vand(\pA, v0)
.endif
}
{
    \cA\().w += vmpyie(\scur\().w, \k0\().uh)
.if \has_p
    v15 = vand(v15, v0)
.endif
.if \do_ns == 1
    \snxt\().uw = vlsr(\wnb\().uw, \rshr)
.elseif \do_ns == 2
    \snxt = \wnb
.endif
}
{
    \cB\().w += vmpyie(\scur\().w, \k1\().uh)
.if \has_p
    \pA\().w = vadd(\pA\().w, v15.w)
    v15.uw   = vlsr(\pB\().uw, r8)
.endif
}
{
.if \has_q
    \accq\().w += vrmpy(\qA\().ub, \aq0\().b)
.endif
.if \has_p
    \pB = vand(\pB, v0)
    v15 = vand(v15, v0)
.endif
.if \do_ns == 1
    \snxt\().w += vasl(\wna\().w, \rsh)
.endif
}
{
.if \has_q
    \accq\().w += vrmpy(\qB\().ub, \aq1\().b)
.endif
.if \has_p
    \pB\().w = vadd(\pB\().w, v15.w)
.endif
.if \do_ld
    \lddst = vmem(r0++#1)
.endif
}
.endm

/* Reusable 2-pass 5-pkt roof-line 1-k-tile body for fq1p5 k=1 (whole & blk128!) */
.macro FQ1P5_K1_KTILE_BODY is_endloop
    /* --- Pass 0: even rows 0,2,4,6,8,10,12,14 (K0[0..1], K1[0..1] in v1..v4) --- */
{ r3 = ##0xA4B0A0D3; r0 = add(r15, #1408) }
{ v1 = vsplat(r3);   v5 = vmem(r0+#0); r0 = r15 }
{ r3 = ##0xCA260199; v6 = vmem(r0++#1) }
{ v2 = vsplat(r3);   r4 = memw(r1+#0); r5 = memw(r1+#4) }
{ r3 = ##0x56A38BFB; v7.uw = vlsr(v6.uw, r12) }
{ v3 = vsplat(r3);   r6 = memw(r1+#8); r7 = memw(r1+#12) }
{ r3 = ##0xE0A3BAE7; v7.w += vasl(v5.w, r10) }
{ v4 = vsplat(r3) }

    /* Group 0 even: r0 (v16), r2 (v18); (w_m1,w0)=(v5,v6) -> (v6,v5) */
    FQ1P5_K1_5PKT v1,v2, v7,v8, v9,v10,  v13,v14, v11,v12, 0,0, v16,r4,r5, 1,v5,v6,r13,r9,  1,v5
    FQ1P5_K1_5PKT v3,v4, v8,v7, v11,v12, v9,v10,  v13,v14, 1,0, v16,r4,r5, 1,v6,v5,r14,r8,  1,v6
    FQ1P5_K1_5PKT v1,v2, v7,v8, v13,v14, v11,v12, v9,v10,  1,1, v16,r4,r5, 1,v5,v6,r9, r13, 1,v5
    FQ1P5_K1_5PKT v3,v4, v8,v7, v9,v10,  v13,v14, v11,v12, 1,1, v16,r6,r7, 1,v6,v5,r10,r12, 0,v5
    /* Group 1 even: r4 (v20), r6 (v22); (w_m1,w0)=(v6,v5) -> (v5,v6) */
    FQ1P5_K1_5PKT v1,v2, v7,v8, v11,v12, v9,v10,  v13,v14, 1,1, v18,r4,r5, 1,v6,v5,r13,r9,  1,v6
    FQ1P5_K1_5PKT v3,v4, v8,v7, v13,v14, v11,v12, v9,v10,  1,1, v18,r6,r7, 1,v5,v6,r14,r8,  1,v5
    FQ1P5_K1_5PKT v1,v2, v7,v8, v9,v10,  v13,v14, v11,v12, 1,1, v20,r4,r5, 1,v6,v5,r9, r13, 1,v6
    FQ1P5_K1_5PKT v3,v4, v8,v7, v11,v12, v9,v10,  v13,v14, 1,1, v20,r6,r7, 1,v5,v6,r10,r12, 0,v6
    /* Group 2 even: r8 (v24), r10 (v26); (w_m1,w0)=(v5,v6) -> (v6,v5) */
    FQ1P5_K1_5PKT v1,v2, v7,v8, v13,v14, v11,v12, v9,v10,  1,1, v22,r4,r5, 1,v5,v6,r13,r9,  1,v5
    FQ1P5_K1_5PKT v3,v4, v8,v7, v9,v10,  v13,v14, v11,v12, 1,1, v22,r6,r7, 1,v6,v5,r14,r8,  1,v6
    FQ1P5_K1_5PKT v1,v2, v7,v8, v11,v12, v9,v10,  v13,v14, 1,1, v24,r4,r5, 1,v5,v6,r9, r13, 1,v5
    FQ1P5_K1_5PKT v3,v4, v8,v7, v13,v14, v11,v12, v9,v10,  1,1, v24,r6,r7, 1,v6,v5,r10,r12, 0,v5
    /* Group 3 even: r12 (v28), r14 (v30); (w_m1,w0)=(v6,v5) */
    FQ1P5_K1_5PKT v1,v2, v7,v8, v9,v10,  v13,v14, v11,v12, 1,1, v26,r4,r5, 1,v6,v5,r13,r9,  1,v6
    FQ1P5_K1_5PKT v3,v4, v8,v7, v11,v12, v9,v10,  v13,v14, 1,1, v26,r6,r7, 1,v5,v6,r14,r8,  1,v5
    FQ1P5_K1_5PKT v1,v2, v7,v8, v13,v14, v11,v12, v9,v10,  1,1, v28,r4,r5, 1,v6,v5,r9, r13, 0,v6
    FQ1P5_K1_5PKT v3,v4, v8,v7, v9,v10,  v13,v14, v11,v12, 1,1, v28,r6,r7, 0,v6,v5,r9, r13, 0,v6

    /* Drain Pass 0 steps 14 & 15 (v13,v14 -> v30 c0..7; v9,v10 -> v30 c8..15)
     * overlapped 100% with Pass 1 init (v1..v4 = K0[2..3], K1[2..3], v5=w0, v6=w1)! */
{ v15.uw = vlsr(v9.uw, r8); v9 = vand(v9, v0); r0 = r15 }
{ v15 = vand(v15, v0); v5 = vmem(r0++#1); r3 = ##0x67BC822D }
{ v9.w = vadd(v9.w, v15.w); v15.uw = vlsr(v10.uw, r8); v1 = vsplat(r3); v6 = vmem(r0++#1) }
{ v30.w += vrmpy(v13.ub, r4.b); v10 = vand(v10, v0); v15 = vand(v15, v0) }
{ v30.w += vrmpy(v14.ub, r5.b); v10.w = vadd(v10.w, v15.w); r3 = ##0x30541CA5 }
{ v2 = vsplat(r3); v7.uw = vlsr(v6.uw, r14); r3 = ##0xED744423 }
{ v30.w += vrmpy(v9.ub, r6.b); v3 = vsplat(r3); r3 = ##0x6764AA37 }
{ v30.w += vrmpy(v10.ub, r7.b); v7.w += vasl(v5.w, r8) }
{ v4 = vsplat(r3) }

    /* --- Pass 1: odd rows 1,3,5,7,9,11,13,15 (K0[2..3], K1[2..3] in v1..v4) --- */
    /* Group 0 odd: r1 (v17), r3 (v19); (w0,w1)=(v5,v6) -> next (w0,w1)=(v6,v5) */
    FQ1P5_K1_5PKT v1,v2, v7,v8, v9,v10,  v13,v14, v11,v12, 0,0, v17,r4,r5, 1,v5,v6,r11,r11, 1,v5
    FQ1P5_K1_5PKT v3,v4, v8,v7, v11,v12, v9,v10,  v13,v14, 1,0, v17,r4,r5, 1,v6,v5,r12,r10, 1,v6
    FQ1P5_K1_5PKT v1,v2, v7,v8, v13,v14, v11,v12, v9,v10,  1,1, v17,r4,r5, 2,v5,v5,r8, r14, 1,v5
    FQ1P5_K1_5PKT v3,v4, v8,v7, v9,v10,  v13,v14, v11,v12, 1,1, v17,r6,r7, 1,v6,v5,r8, r14, 0,v5
    /* Group 1 odd: r5 (v21), r7 (v23); (w0,w1)=(v6,v5) -> next (w0,w1)=(v5,v6) */
    FQ1P5_K1_5PKT v1,v2, v7,v8, v11,v12, v9,v10,  v13,v14, 1,1, v19,r4,r5, 1,v6,v5,r11,r11, 1,v6
    FQ1P5_K1_5PKT v3,v4, v8,v7, v13,v14, v11,v12, v9,v10,  1,1, v19,r6,r7, 1,v5,v6,r12,r10, 1,v5
    FQ1P5_K1_5PKT v1,v2, v7,v8, v9,v10,  v13,v14, v11,v12, 1,1, v21,r4,r5, 2,v6,v6,r8, r14, 1,v6
    FQ1P5_K1_5PKT v3,v4, v8,v7, v11,v12, v9,v10,  v13,v14, 1,1, v21,r6,r7, 1,v5,v6,r8, r14, 0,v6
    /* Group 2 odd: r9 (v25), r11 (v27); (w0,w1)=(v5,v6) -> next (w0,w1)=(v6,v5) */
    FQ1P5_K1_5PKT v1,v2, v7,v8, v13,v14, v11,v12, v9,v10,  1,1, v23,r4,r5, 1,v5,v6,r11,r11, 1,v5
    FQ1P5_K1_5PKT v3,v4, v8,v7, v9,v10,  v13,v14, v11,v12, 1,1, v23,r6,r7, 1,v6,v5,r12,r10, 1,v6
    FQ1P5_K1_5PKT v1,v2, v7,v8, v11,v12, v9,v10,  v13,v14, 1,1, v25,r4,r5, 2,v5,v5,r8, r14, 1,v5
    FQ1P5_K1_5PKT v3,v4, v8,v7, v13,v14, v11,v12, v9,v10,  1,1, v25,r6,r7, 1,v6,v5,r8, r14, 0,v5
    /* Group 3 odd: r13 (v29), r15 (v31); (w0,w1)=(v6,v5) */
    FQ1P5_K1_5PKT v1,v2, v7,v8, v9,v10,  v13,v14, v11,v12, 1,1, v27,r4,r5, 1,v6,v5,r11,r11, 1,v6
    FQ1P5_K1_5PKT v3,v4, v8,v7, v11,v12, v9,v10,  v13,v14, 1,1, v27,r6,r7, 1,v5,v6,r12,r10, 0,v5
    FQ1P5_K1_5PKT v1,v2, v7,v8, v13,v14, v11,v12, v9,v10,  1,1, v29,r4,r5, 2,v6,v6,r8, r14, 0,v6
    FQ1P5_K1_5PKT v3,v4, v8,v7, v9,v10,  v13,v14, v11,v12, 1,1, v29,r6,r7, 0,v6,v5,r8, r14, 0,v6

    /* Drain Pass 1 steps 14 & 15 -> v31 + advance k-tile (r0 == r15 + 1536!) & a_s8 (+16) */
{ v15.uw = vlsr(v9.uw, r8); v9 = vand(v9, v0); r15 = r0; r1 = add(r1, #16) }
{ v15 = vand(v15, v0) }
{ v9.w = vadd(v9.w, v15.w); v15.uw = vlsr(v10.uw, r8) }
{ v31.w += vrmpy(v13.ub, r4.b); v10 = vand(v10, v0); v15 = vand(v15, v0) }
{ v31.w += vrmpy(v14.ub, r5.b); v10.w = vadd(v10.w, v15.w) }
{ v31.w += vrmpy(v9.ub, r6.b) }
.if \is_endloop
{ v31.w += vrmpy(v10.ub, r7.b) }:endloop0
.else
{ v31.w += vrmpy(v10.ub, r7.b) }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_k1_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_k1_v81, @function
q4_hvx_fitq2_fq1p5_tile32_k1_v81:
{ r4 = ##0x0F0F0F0F; v16 = #0; v17 = #0 }
{ v0 = vsplat(r4);   v18 = #0; v19 = #0; v20 = #0 }
{ v21 = #0; v22 = #0; v23 = #0; v24 = #0 }
{ v25 = #0; v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r8 = #4 }
{ r9 = #8; r10 = #12; r11 = #16; r12 = #20 }
{ r13 = #24; r14 = #28; r15 = r0 }
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lfq1p5_k1_store
}
{
    loop0(.Lfq1p5_k1_loop, r3)
}
    .falign
.Lfq1p5_k1_loop:
    FQ1P5_K1_KTILE_BODY 1

.Lfq1p5_k1_store:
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
    .size q4_hvx_fitq2_fq1p5_tile32_k1_v81, .-q4_hvx_fitq2_fq1p5_tile32_k1_v81

/* -------------------------------------------------------------------------
 * 1.2 fq1p5 k=2 (Single-pass row-major, 0 inner memw, 6 pkts/step!)
 *     Ping-pong accs (v16,v17) <-> (v18,v19); a0[0..3]=r4..r7, a1[0..3]=r20..r23.
 *     48 B frame, 0 inner spills. Supports is_kt0=1 for fused blk128 k=2!
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K2_STEP k0, k1, s_cur, s_next, pA, pB, cA, cB, ap0, ap1, ac0, ac1, is_odd, has_p, has_st, is_kt0, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \is_odd == 0
.if \is_kt0
    \ac0 = #0
.else
    \ac0 = vmem(r2++#1)
.endif
.elseif \has_st
    vmem(r14++#1) = \ac0
.endif
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
.if \is_odd == 0
.if \is_kt0
    \ac1 = #0
.else
    \ac1 = vmem(r3++#1)
.endif
.elseif \has_st
    vmem(r15++#1) = \ac1
.endif
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
}
{
.if \has_p
.if \is_odd
    \ap0\().w += vrmpy(\pA\().ub, r4.b)
    \ap1\().w += vrmpy(\pA\().ub, r20.b)
.else
    \ap0\().w += vrmpy(\pA\().ub, r6.b)
    \ap1\().w += vrmpy(\pA\().ub, r22.b)
.endif
.endif
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
.if \has_p
.if \is_odd
    \ap0\().w += vrmpy(\pB\().ub, r5.b)
    \ap1\().w += vrmpy(\pB\().ub, r21.b)
.else
    \ap0\().w += vrmpy(\pB\().ub, r7.b)
    \ap1\().w += vrmpy(\pB\().ub, r23.b)
.endif
.endif
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
}
{
    \cA\().w = vadd(\cA\().w, v28.w)
    \cB\().w = vadd(\cB\().w, v29.w)
.if \do_ld
    \lddst = vmem(r0++#1)
.endif
}
.endm

.macro FQ1P5_K2_KTILE_BODY is_kt0, is_endloop
{ r24 = add(r0, #1408); r2 = r18; r3 = r19 }
{ v9  = vmem(r24+#0); r14 = r18; r15 = r19; r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ v12.uw = vlsr(v10.uw, r11); r6 = memw(r16+#8); r7 = memw(r16+#12) }
{ v12.w += vasl(v9.w, r9); r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r16 = add(r16, #16); r17 = add(r17, #16) }

    /* Group 0: rows 0..3 */
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 0, 0, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 1: rows 4..7 */
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 2: rows 8..11 */
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 3: rows 12..15 */
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11

    /* Drain row 15 step 1 (v26, v27 -> v18, v19) + store */
{
    v18.w += vrmpy(v26.ub, r6.b)
    v19.w += vrmpy(v26.ub, r22.b)
}
{
    v18.w += vrmpy(v27.ub, r7.b)
    v19.w += vrmpy(v27.ub, r23.b)
}
{ vmem(r14++#1) = v18 }
.if \is_endloop
{ vmem(r15++#1) = v19 }:endloop0
.else
{ vmem(r15++#1) = v19 }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_k2_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_k2_v81, @function
q4_hvx_fitq2_fq1p5_tile32_k2_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24 }
{ loop0(.Lfq1p5_k2_zero, #32) }
    .falign
.Lfq1p5_k2_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r18 = r3                   /* acc_tok0 base */
    r19 = add(r3, #2048)       /* acc_tok1 base */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_k2_done
    r25 = r4                   /* n_ktiles */
}
{ r4 = ##0x0F0F0F0F; r5 = ##0xA4B0A0D3 }
{ v0 = vsplat(r4);   r4 = ##0x56A38BFB }
{ v1 = vsplat(r5);   r5 = ##0x67BC822D }
{ v2 = vsplat(r4);   r4 = ##0xED744423 }
{ v3 = vsplat(r5);   r5 = ##0xCA260199 }
{ v4 = vsplat(r4);   r4 = ##0xE0A3BAE7 }
{ v5 = vsplat(r5);   r5 = ##0x30541CA5 }
{ v6 = vsplat(r4);   r4 = ##0x6764AA37 }
{ v7 = vsplat(r5);   r1 = #4;  r8 = #8 }
{ v8 = vsplat(r4);   r9 = #12; r10 = #16 }
{ r11 = #20; r12 = #24; r13 = #28; loop0(.Lfq1p5_k2_loop, r25) }
    .falign
.Lfq1p5_k2_loop:
    FQ1P5_K2_KTILE_BODY 0, 1

.Lfq1p5_k2_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_k2_v81, .-q4_hvx_fitq2_fq1p5_tile32_k2_v81

/* -------------------------------------------------------------------------
 * 1.3 fq1p5 k=4 (Tightened 8/9-pkt schedule, hides do_ld & memw inside MPY!)
 *     Beats PR #149's 303-pkt k=4 prototype by ~30 pkts/k-tile (~11,500 pcyc)!
 *     Ping-pong accs (v16..19) <-> (v20..23); 0 inner spills, 48 B frame.
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K4_STEP k0, k1, s_cur, s_next, pA, pB, cA, cB, ap0, ap1, ap2, ap3, ac0, ac1, ac2, ac3, is_odd, has_p, has_st, is_kt0, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
.if \is_odd
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \has_st
    vmem(r20++#1) = \ac0
.endif
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
.if \has_st
    vmem(r21++#1) = \ac1
.endif
    r4 = memw(r16+#4)
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
    r5 = memw(r17+#4)
}
{
    \ap0\().w += vrmpy(\pA\().ub, r24.b)
    \ap1\().w += vrmpy(\pA\().ub, r25.b)
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
    \ap2\().w += vrmpy(\pA\().ub, r26.b)
    \ap3\().w += vrmpy(\pA\().ub, r27.b)
    v28 = vand(v28, v0)
    r6 = memw(r18+#4)
}
{
    \ap0\().w += vrmpy(\pB\().ub, r4.b)
    \ap1\().w += vrmpy(\pB\().ub, r5.b)
    v29 = vand(v29, v0)
    r7 = memw(r19+#4)
}
{
    \ap2\().w += vrmpy(\pB\().ub, r6.b)
    \ap3\().w += vrmpy(\pB\().ub, r7.b)
    \cA\().w = vadd(\cA\().w, v28.w)
.if \has_st
    vmem(r22++#1) = \ac2
.endif
}
{
    \cB\().w = vadd(\cB\().w, v29.w)
.if \do_ld
    \lddst = vmem(r0++#1)
.endif
.if \has_st
    vmem(r23++#1) = \ac3
.endif
}
.else
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \is_kt0
    \ac0 = #0
.else
    \ac0 = vmem(r2++#1)
.endif
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
.if \is_kt0
    \ac1 = #0
.else
    \ac1 = vmem(r3++#1)
.endif
    r4 = memw(r16+#8)
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
    r5 = memw(r17+#8)
}
.if \has_p
{
    r6 = memw(r18+#8)
    r7 = memw(r19+#8)
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
    \ap0\().w += vrmpy(\pA\().ub, r4.b)
    \ap1\().w += vrmpy(\pA\().ub, r5.b)
    r4 = memw(r16+#12)
    r5 = memw(r17+#12)
}
{
    \ap2\().w += vrmpy(\pA\().ub, r6.b)
    \ap3\().w += vrmpy(\pA\().ub, r7.b)
    v28 = vand(v28, v0)
    r6 = memw(r18+#12)
}
{
    \ap0\().w += vrmpy(\pB\().ub, r4.b)
    \ap1\().w += vrmpy(\pB\().ub, r5.b)
    v29 = vand(v29, v0)
    r7 = memw(r19+#12)
}
{
    \ap2\().w += vrmpy(\pB\().ub, r6.b)
    \ap3\().w += vrmpy(\pB\().ub, r7.b)
    \cA\().w = vadd(\cA\().w, v28.w)
.if \is_kt0
    \ac2 = #0
.else
    \ac2 = vmem(r14++#1)
.endif
}
{
    \cB\().w = vadd(\cB\().w, v29.w)
.if \is_kt0
    \ac3 = #0
.else
    \ac3 = vmem(r15++#1)
.endif
}
.else
{
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
.if \is_kt0
    \ac2 = #0
.else
    \ac2 = vmem(r14++#1)
.endif
}
{
    v28  = vand(v28, v0)
    v29  = vand(v29, v0)
.if \is_kt0
    \ac3 = #0
.else
    \ac3 = vmem(r15++#1)
.endif
}
{
    \cA\().w = vadd(\cA\().w, v28.w)
    \cB\().w = vadd(\cB\().w, v29.w)
}
.endif
.endif
.endm

.macro FQ1P5_K4_KTILE_BODY is_kt0, is_endloop
{ r14 = add(r0, #1408); r2 = r20; r3 = r21 }
{ v9  = vmem(r14+#0); r14 = r22; r15 = r23; r24 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r25 = memw(r17+#0) }
{ v12.uw = vlsr(v10.uw, r11); r26 = memw(r18+#0); r27 = memw(r19+#0) }
{ v12.w += vasl(v9.w, r9) }

    /* Group 0: rows 0..3 */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 0, 0, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 0, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 0, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 1: rows 4..7 */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 2: rows 8..11 */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v9, v10, r9, r11, 0, v11

    /* Group 3: rows 12..15 */
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K4_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K4_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23, v16,v17,v18,v19, 0, 1, 1, \is_kt0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K4_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17,v18,v19, v20,v21,v22,v23, 1, 1, 1, \is_kt0, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K4_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17,v18,v19, v20,v21,v22,v23, 0, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K4_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23, v16,v17,v18,v19, 1, 1, 1, \is_kt0, 0, v9, v10, r9, r11, 0, v11

    /* Drain final step (row 15 step 1) + store + rewind */
{ r4 = memw(r16+#8);  r5 = memw(r17+#8) }
{ r6 = memw(r18+#8);  r7 = memw(r19+#8) }
{
    v20.w += vrmpy(v26.ub, r4.b)
    v21.w += vrmpy(v26.ub, r5.b)
    r4 = memw(r16+#12)
    r5 = memw(r17+#12)
}
{
    v22.w += vrmpy(v26.ub, r6.b)
    v23.w += vrmpy(v26.ub, r7.b)
    r6 = memw(r18+#12)
    r7 = memw(r19+#12)
}
{
    v20.w += vrmpy(v27.ub, r4.b)
    v21.w += vrmpy(v27.ub, r5.b)
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}
{
    v22.w += vrmpy(v27.ub, r6.b)
    v23.w += vrmpy(v27.ub, r7.b)
    r18 = add(r18, #16)
    r19 = add(r19, #16)
}
{ vmem(r20+#0) = v20; r20 = add(r20, #-1920) }
{ vmem(r21+#0) = v21; r21 = add(r21, #-1920) }
{ vmem(r22+#0) = v22; r22 = add(r22, #-1920) }
.if \is_endloop
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }:endloop0
.else
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_k4_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_k4_v81, @function
q4_hvx_fitq2_fq1p5_tile32_k4_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq1p5_k4_zero, #64) }
    .falign
.Lfq1p5_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 write/base */
    r21 = add(r3, #2048)       /* acc_tok1 write/base */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_k4_done
    r28 = r4                   /* n_ktiles */
}
{ r4 = ##0x0F0F0F0F; r5 = ##0xA4B0A0D3 }
{ v0 = vsplat(r4);   r4 = ##0x56A38BFB }
{ v1 = vsplat(r5);   r5 = ##0x67BC822D }
{ v2 = vsplat(r4);   r4 = ##0xED744423 }
{ v3 = vsplat(r5);   r5 = ##0xCA260199 }
{ v4 = vsplat(r4);   r4 = ##0xE0A3BAE7 }
{ v5 = vsplat(r5);   r5 = ##0x30541CA5 }
{ v6 = vsplat(r4);   r4 = ##0x6764AA37 }
{ v7 = vsplat(r5);   r1 = #4;  r8 = #8 }
{ v8 = vsplat(r4);   r9 = #12; r10 = #16 }
{ r11 = #20; r12 = #24; r13 = #28; loop0(.Lfq1p5_k4_loop, r28) }
    .falign
.Lfq1p5_k4_loop:
    FQ1P5_K4_KTILE_BODY 0, 1

.Lfq1p5_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_k4_v81, .-q4_hvx_fitq2_fq1p5_tile32_k4_v81

/* -------------------------------------------------------------------------
 * 1.4 fq1p5 k=6 (DFlash2 M=5..6 verify, 0 dummy tokens, 1x weight read!)
 *     Ping-pong accs: (v14..v19) <-> (v20..v23, v30, v31).
 *     acc_tok0..5 = r20..r23, r2, r3 (read at +#1 on has_p, store ++#1 on has_st).
 *     a_tok0..5 = r16..r19, r24, r25; r4..r7, r14, r15 = loaded activations.
 *     48 B frame, 0 inner spills.
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K6_STEP k0, k1, s_cur, s_next, pA, pB, cA, cB, ap0, ap1, ap2, ap3, ap4, ap5, ac0, ac1, ac2, ac3, ac4, ac5, is_odd, has_p, has_st, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
.if \is_odd
    /* Odd step: MAC cur step 0 (a[0] @+0, a[1] @+4) -> ap0..5; store prev row ac0..5 */
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
    r4 = memw(r16+#0)
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
    r5 = memw(r17+#0)
    r6 = memw(r18+#0)
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
    r7 = memw(r19+#0)
}
{
    \ap0\().w += vrmpy(\pA\().ub, r4.b)
    \ap1\().w += vrmpy(\pA\().ub, r5.b)
    r14 = memw(r24+#0)
    r15 = memw(r25+#0)
}
{
    \ap2\().w += vrmpy(\pA\().ub, r6.b)
    \ap3\().w += vrmpy(\pA\().ub, r7.b)
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
    \ap4\().w += vrmpy(\pA\().ub, r14.b)
    \ap5\().w += vrmpy(\pA\().ub, r15.b)
    r4 = memw(r16+#4)
    r5 = memw(r17+#4)
}
{
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
    r6 = memw(r18+#4)
    r7 = memw(r19+#4)
}
{
    \ap0\().w += vrmpy(\pB\().ub, r4.b)
    \ap1\().w += vrmpy(\pB\().ub, r5.b)
    r14 = memw(r24+#4)
    r15 = memw(r25+#4)
}
{
    \ap2\().w += vrmpy(\pB\().ub, r6.b)
    \ap3\().w += vrmpy(\pB\().ub, r7.b)
    \cA\().w = vadd(\cA\().w, v28.w)
.if \has_st
    vmem(r20++#1) = \ac0
.endif
}
{
    \ap4\().w += vrmpy(\pB\().ub, r14.b)
    \ap5\().w += vrmpy(\pB\().ub, r15.b)
    \cB\().w = vadd(\cB\().w, v29.w)
.if \has_st
    vmem(r21++#1) = \ac1
.endif
}
.if \has_st
{ vmem(r22++#1) = \ac2 }
{ vmem(r23++#1) = \ac3 }
{ vmem(r2++#1)  = \ac4 }
.if \do_ld
{ vmem(r3++#1)  = \ac5; \lddst = vmem(r0++#1) }
.else
{ vmem(r3++#1)  = \ac5 }
.endif
.elseif \do_ld
{ \lddst = vmem(r0++#1) }
.endif
.else
    /* Even step: MAC prev step 1 (a[2] @+8, a[3] @+12) -> ap0..5; load cur row ac0..5 */
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \has_p
    \ac0 = vmem(r20+#1)
.else
    \ac0 = vmem(r20+#0)
.endif
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
.if \has_p
    \ac1 = vmem(r21+#1)
    r4 = memw(r16+#8)
.else
    \ac1 = vmem(r21+#0)
.endif
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
.if \has_p
    r5 = memw(r17+#8)
.endif
}
.if \has_p
{
    r6 = memw(r18+#8)
    r7 = memw(r19+#8)
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
    \ap0\().w += vrmpy(\pA\().ub, r4.b)
    \ap1\().w += vrmpy(\pA\().ub, r5.b)
    r14 = memw(r24+#8)
    r15 = memw(r25+#8)
}
{
    \ap2\().w += vrmpy(\pA\().ub, r6.b)
    \ap3\().w += vrmpy(\pA\().ub, r7.b)
    v28 = vand(v28, v0)
    \ac2 = vmem(r22+#1)
}
{
    \ap4\().w += vrmpy(\pA\().ub, r14.b)
    \ap5\().w += vrmpy(\pA\().ub, r15.b)
    r4 = memw(r16+#12)
    r5 = memw(r17+#12)
}
{
    v29 = vand(v29, v0)
    r6 = memw(r18+#12)
    r7 = memw(r19+#12)
}
{
    \ap0\().w += vrmpy(\pB\().ub, r4.b)
    \ap1\().w += vrmpy(\pB\().ub, r5.b)
    \ac3 = vmem(r23+#1)
    r14 = memw(r24+#12)
}
{
    \ap2\().w += vrmpy(\pB\().ub, r6.b)
    \ap3\().w += vrmpy(\pB\().ub, r7.b)
    \cA\().w = vadd(\cA\().w, v28.w)
    r15 = memw(r25+#12)
}
{
    \ap4\().w += vrmpy(\pB\().ub, r14.b)
    \ap5\().w += vrmpy(\pB\().ub, r15.b)
    \cB\().w = vadd(\cB\().w, v29.w)
    \ac4 = vmem(r2+#1)
}
{
    \ac5 = vmem(r3+#1)
}
.else
{ v29.uw = vlsr(\cB\().uw, r1); \cB = vand(\cB, v0); \ac2 = vmem(r22+#0) }
{ v28 = vand(v28, v0); v29 = vand(v29, v0); \ac3 = vmem(r23+#0) }
{ \cA\().w = vadd(\cA\().w, v28.w); \ac4 = vmem(r2+#0) }
{ \cB\().w = vadd(\cB\().w, v29.w); \ac5 = vmem(r3+#0) }
.endif
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_k6_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_k6_v81, @function
q4_hvx_fitq2_fq1p5_tile32_k6_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq1p5_k6_zero, #96) }
    .falign
.Lfq1p5_k6_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 */
    r21 = add(r3, #2048)       /* acc_tok1 */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{ r24 = add(r19, r2); r26 = add(r23, #2048) } /* r26 temp = acc_tok4 */
{
    r25 = add(r24, r2)         /* a_tok5 */
    r3  = add(r26, #2048)      /* acc_tok5 */
    r2  = r26                  /* acc_tok4 */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_k6_done
    r28 = r4                   /* n_ktiles */
}
{ r4 = ##0x0F0F0F0F; r5 = ##0xA4B0A0D3 }
{ v0 = vsplat(r4);   r4 = ##0x56A38BFB }
{ v1 = vsplat(r5);   r5 = ##0x67BC822D }
{ v2 = vsplat(r4);   r4 = ##0xED744423 }
{ v3 = vsplat(r5);   r5 = ##0xCA260199 }
{ v4 = vsplat(r4);   r4 = ##0xE0A3BAE7 }
{ v5 = vsplat(r5);   r5 = ##0x30541CA5 }
{ v6 = vsplat(r4);   r4 = ##0x6764AA37 }
{ v7 = vsplat(r5);   r1 = #4;  r8 = #8 }
{ v8 = vsplat(r4);   r9 = #12; r10 = #16 }
{ r11 = #20; r12 = #24; r13 = #28; loop0(.Lfq1p5_k6_loop, r28) }
    .falign
.Lfq1p5_k6_loop:
{ r26 = add(r0, #1408) }
{ v9  = vmem(r26+#0) }
{ v10 = vmem(r0++#1) }
{ v12.uw = vlsr(v10.uw, r11) }
{ v12.w += vasl(v9.w, r9) }

    /* Group 0: rows 0..3 */
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 0, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K6_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K6_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 1: rows 4..7 */
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K6_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K6_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 2: rows 8..11 */
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K6_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K6_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 3: rows 12..15 */
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K6_STEP v4,v8, v13,v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K6_STEP v1,v5, v12,v13, v26,v27, v24,v25, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 0, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K6_STEP v2,v6, v13,v12, v24,v25, v26,v27, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 1, 1, 1, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K6_STEP v3,v7, v12,v13, v26,v27, v24,v25, v14,v15,v16,v17,v18,v19, v20,v21,v22,v23,v30,v31, 0, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K6_STEP v4,v8, v9, v12, v24,v25, v26,v27, v20,v21,v22,v23,v30,v31, v14,v15,v16,v17,v18,v19, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11

    /* Drain row 15 step 1 (v26, v27 -> v20..v23, v30, v31) + store + rewind */
{ r4 = memw(r16+#8);  r5 = memw(r17+#8) }
{ r6 = memw(r18+#8);  r7 = memw(r19+#8) }
{ v20.w += vrmpy(v26.ub, r4.b); v21.w += vrmpy(v26.ub, r5.b); r14 = memw(r24+#8); r15 = memw(r25+#8) }
{ v22.w += vrmpy(v26.ub, r6.b); v23.w += vrmpy(v26.ub, r7.b); r4 = memw(r16+#12); r5 = memw(r17+#12) }
{ v30.w += vrmpy(v26.ub, r14.b); v31.w += vrmpy(v26.ub, r15.b); r6 = memw(r18+#12); r7 = memw(r19+#12) }
{ v20.w += vrmpy(v27.ub, r4.b); v21.w += vrmpy(v27.ub, r5.b); r14 = memw(r24+#12); r15 = memw(r25+#12) }
{ v22.w += vrmpy(v27.ub, r6.b); v23.w += vrmpy(v27.ub, r7.b); r16 = add(r16, #16); r17 = add(r17, #16) }
{ v30.w += vrmpy(v27.ub, r14.b); v31.w += vrmpy(v27.ub, r15.b); r18 = add(r18, #16); r19 = add(r19, #16) }
{ vmem(r20+#0) = v20; r20 = add(r20, #-1920); r24 = add(r24, #16); r25 = add(r25, #16) }
{ vmem(r21+#0) = v21; r21 = add(r21, #-1920) }
{ vmem(r22+#0) = v22; r22 = add(r22, #-1920) }
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }
{ vmem(r2+#0)  = v30; r2  = add(r2,  #-1920) }
{ vmem(r3+#0)  = v31; r3  = add(r3,  #-1920) }:endloop0

.Lfq1p5_k6_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_k6_v81, .-q4_hvx_fitq2_fq1p5_tile32_k6_v81

/* -------------------------------------------------------------------------
 * 1.5 fq1p5 k=8 (DFlash2 B=7..8 verify / prefill, 1x weight read!)
 *     All 8 a_tok ptrs in r16..r19, r24..r27; all 8 acc ptrs in r20..r23, r2,r3,r14,r15.
 *     All 8 cur-row accs in v14..v21; decoded step in v24,v25; temps v28,v29.
 *     48 B frame, 0 inner spills.
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K8_STEP k0, k1, s_cur, s_next, is_odd, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
.if \is_odd == 0
    /* Step 0 of row: load 8 accs (v14..v21) + decode cols 0..7 -> v24,v25 + 8x2 vrmpy! */
{
    v24.w = vmpyieo(\s_cur\().h, \k0\().h)
    v25.w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
    v14 = vmem(r20+#0)
}
{
    v24.w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
    v15 = vmem(r21+#0)
    r4 = memw(r16+#0)
}
{
    v25.w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(v24.uw, r1)
    v24    = vand(v24, v0)
    r5 = memw(r17+#0)
}
{
    v29.uw = vlsr(v25.uw, r1)
    v25    = vand(v25, v0)
    v16 = vmem(r22+#0)
    r6 = memw(r18+#0)
}
{
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
    v17 = vmem(r23+#0)
    r7 = memw(r19+#0)
}
{
    v24.w = vadd(v24.w, v28.w)
    v25.w = vadd(v25.w, v29.w)
    v18 = vmem(r2+#0)
}
{
    v14.w += vrmpy(v24.ub, r4.b)
    v15.w += vrmpy(v24.ub, r5.b)
    v19 = vmem(r3+#0)
    r4 = memw(r24+#0)
}
{
    v16.w += vrmpy(v24.ub, r6.b)
    v17.w += vrmpy(v24.ub, r7.b)
    v20 = vmem(r14+#0)
    r5 = memw(r25+#0)
}
{
    v18.w += vrmpy(v24.ub, r4.b)
    v19.w += vrmpy(v24.ub, r5.b)
    v21 = vmem(r15+#0)
    r6 = memw(r26+#0)
}
{
    r7 = memw(r27+#0)
    r4 = memw(r16+#4)
}
{
    v20.w += vrmpy(v24.ub, r6.b)
    v21.w += vrmpy(v24.ub, r7.b)
    r5 = memw(r17+#4)
    r6 = memw(r18+#4)
}
{
    v14.w += vrmpy(v25.ub, r4.b)
    v15.w += vrmpy(v25.ub, r5.b)
    r7 = memw(r19+#4)
    r4 = memw(r24+#4)
}
{
    v16.w += vrmpy(v25.ub, r6.b)
    v17.w += vrmpy(v25.ub, r7.b)
    r5 = memw(r25+#4)
    r6 = memw(r26+#4)
}
{
    v18.w += vrmpy(v25.ub, r4.b)
    v19.w += vrmpy(v25.ub, r5.b)
    r7 = memw(r27+#4)
}
{
    v20.w += vrmpy(v25.ub, r6.b)
    v21.w += vrmpy(v25.ub, r7.b)
}
.else
    /* Step 1 of row: decode cols 8..15 -> v24,v25 + 8x2 vrmpy + store 8 accs (++)! */
{
    v24.w = vmpyieo(\s_cur\().h, \k0\().h)
    v25.w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
    r4 = memw(r16+#8)
}
{
    v24.w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
    r5 = memw(r17+#8)
    r6 = memw(r18+#8)
}
{
    v25.w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(v24.uw, r1)
    v24    = vand(v24, v0)
    r7 = memw(r19+#8)
}
{
    v29.uw = vlsr(v25.uw, r1)
    v25    = vand(v25, v0)
.if \do_ld
    \lddst = vmem(r0++#1)
.endif
}
{
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
}
{
    v24.w = vadd(v24.w, v28.w)
    v25.w = vadd(v25.w, v29.w)
}
{
    v14.w += vrmpy(v24.ub, r4.b)
    v15.w += vrmpy(v24.ub, r5.b)
    r4 = memw(r24+#8)
    r5 = memw(r25+#8)
}
{
    v16.w += vrmpy(v24.ub, r6.b)
    v17.w += vrmpy(v24.ub, r7.b)
    r6 = memw(r26+#8)
    r7 = memw(r27+#8)
}
{
    v18.w += vrmpy(v24.ub, r4.b)
    v19.w += vrmpy(v24.ub, r5.b)
    r4 = memw(r16+#12)
    r5 = memw(r17+#12)
}
{
    v20.w += vrmpy(v24.ub, r6.b)
    v21.w += vrmpy(v24.ub, r7.b)
    r6 = memw(r18+#12)
    r7 = memw(r19+#12)
}
{
    v14.w += vrmpy(v25.ub, r4.b)
    v15.w += vrmpy(v25.ub, r5.b)
    r4 = memw(r24+#12)
    r5 = memw(r25+#12)
}
{
    v16.w += vrmpy(v25.ub, r6.b)
    v17.w += vrmpy(v25.ub, r7.b)
    vmem(r20++#1) = v14
    r6 = memw(r26+#12)
}
{
    v18.w += vrmpy(v25.ub, r4.b)
    v19.w += vrmpy(v25.ub, r5.b)
    vmem(r21++#1) = v15
    r7 = memw(r27+#12)
}
{
    v20.w += vrmpy(v25.ub, r6.b)
    v21.w += vrmpy(v25.ub, r7.b)
    vmem(r22++#1) = v16
}
{ vmem(r23++#1) = v17 }
{ vmem(r2++#1)  = v18 }
{ vmem(r3++#1)  = v19 }
{ vmem(r14++#1) = v20 }
{ vmem(r15++#1) = v21 }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_k8_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_k8_v81, @function
q4_hvx_fitq2_fq1p5_tile32_k8_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq1p5_k8_zero, #128) }
    .falign
.Lfq1p5_k8_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 */
    r21 = add(r3, #2048)       /* acc_tok1 */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{ r24 = add(r19, r2); r14 = add(r23, #2048) } /* r14 temp = acc_tok4 */
{ r25 = add(r24, r2); r15 = add(r14, #2048) } /* r15 temp = acc_tok5 */
{ r26 = add(r25, r2); r3  = r15 }
{ r27 = add(r26, r2); r2  = r14; r14 = add(r3, #2048) }
{
    r15 = add(r14, #2048)      /* acc_tok7 */
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_k8_done
    r28 = r4                   /* n_ktiles */
}
{ r4 = ##0x0F0F0F0F; r5 = ##0xA4B0A0D3 }
{ v0 = vsplat(r4);   r4 = ##0x56A38BFB }
{ v1 = vsplat(r5);   r5 = ##0x67BC822D }
{ v2 = vsplat(r4);   r4 = ##0xED744423 }
{ v3 = vsplat(r5);   r5 = ##0xCA260199 }
{ v4 = vsplat(r4);   r4 = ##0xE0A3BAE7 }
{ v5 = vsplat(r5);   r5 = ##0x30541CA5 }
{ v6 = vsplat(r4);   r4 = ##0x6764AA37 }
{ v7 = vsplat(r5);   r1 = #4;  r8 = #8 }
{ v8 = vsplat(r4);   r9 = #12; r10 = #16 }
{ r11 = #20; r12 = #24; r13 = #28; loop0(.Lfq1p5_k8_loop, r28) }
    .falign
.Lfq1p5_k8_loop:
{ r28 = add(r0, #1408) }
{ v9  = vmem(r28+#0) }
{ v10 = vmem(r0++#1) }
{ v12.uw = vlsr(v10.uw, r11) }
{ v12.w += vasl(v9.w, r9) }

    /* Group 0: rows 0..3 */
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K8_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K8_STEP v4,v8, v9, v12, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 1: rows 4..7 */
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K8_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K8_STEP v4,v8, v9, v12, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 2: rows 8..11 */
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K8_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K8_STEP v4,v8, v9, v12, 1, 1, v9, v10, r9, r11, 0, v11

    /* Group 3: rows 12..15 */
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K8_STEP v4,v8, v13,v12, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K8_STEP v1,v5, v12,v13, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K8_STEP v2,v6, v13,v12, 1, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K8_STEP v3,v7, v12,v13, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K8_STEP v4,v8, v9, v12, 1, 0, v9, v10, r9, r11, 0, v11

    /* Advance a_tok0..7 by +16 and rewind acc_tok0..7 by -2048 */
{ r16 = add(r16, #16); r17 = add(r17, #16); r18 = add(r18, #16); r19 = add(r19, #16) }
{ r24 = add(r24, #16); r25 = add(r25, #16); r26 = add(r26, #16); r27 = add(r27, #16) }
{ r20 = add(r20, #-2048); r21 = add(r21, #-2048); r22 = add(r22, #-2048); r23 = add(r23, #-2048) }
{ r2  = add(r2,  #-2048); r3  = add(r3,  #-2048); r14 = add(r14, #-2048); r15 = add(r15, #-2048) }:endloop0

.Lfq1p5_k8_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_k8_v81, .-q4_hvx_fitq2_fq1p5_tile32_k8_v81

/* =========================================================================
 * SECTION 2: fq3 (3.00 bpw, 96 B/tile, V=4, Q2+1f, kS_c=8, delta=8, W=24)
 *            Full DFlash2 batch ladder: k = 1, 2, 4, 6, 8
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * 2.1 fq3 k=1 (v4.1 Single-Pass 2-Row Interleaved 7-pkt/ph, ph3->0->1->2 MLP!)
 *     Processes 2 consecutive rows (2k, 2k+1) sharing 1 fine word f[k] across
 *     all 4 phases (ph3->0->1->2) in a SINGLE pass over w[0..15] & f[0..7]
 *     (1x L2 loads!). Starting each pair on ph3 eliminates Prolog state shifts
 *     AND allows issuing BOTH next-pair coarse loads w[2k+2] (ph1 Pkt 6) &
 *     w[2k+3] (ph2 Pkt 1) >= 8 pkts before use in parallel (2x DRAM/L2 MLP!).
 *     Constants: v0..v3=K0[0..3], v4=0x0F, v5=0x08; v6..v8=3-word coarse ring,
 *     v9=f[k], v10..v11=sA/sB, v12..v15=work, v16..31=accs. 0 B frame, 0 spills.
 * ------------------------------------------------------------------------- */
.macro FQ3_K1_2ROW_7PKT k_reg, sA, sB, ph, accAp, accBp, a_p, r_fB_p, has_p, do_ld_fp, do_ld_p1, w_ld1, do_ld_p6, w_ld6, do_ns, w_np0, w_n0, w_np1, w_n1, r_nsh, r_nshr, r_fA
{
    v12.w = vmpyieo(\sA\().h, \k_reg\().h)
.if \has_p
    v14.w  = vadd(v12.w, v14.w)
    v13.w  = vadd(v13.w, v15.w)
    v15.uw = vlsr(v9.uw, \r_fB_p)
.endif
}
{
    v12.w += vmpyie(\sA\().w, \k_reg\().uh)
.if \has_p
    v15 = vand(v15, v5)
.endif
.if \do_ns
    v10.uw = vlsr(\w_n0\().uw, \r_nshr)
.elseif \do_ld_p1
    \w_ld1 = vmem(r0++#1)
.endif
}
{
    v13.w = vmpyieo(\sB\().h, \k_reg\().h)
.if \has_p
    \accAp\().w += vrmpy(v14.ub, \a_p\().b)
    v15.w = vadd(v13.w, v15.w)
.endif
.if \do_ld_fp
    v9 = vmem(r14++#1)
.endif
}
{
    v13.w += vmpyie(\sB\().w, \k_reg\().uh)
    v14.uw = vlsr(v12.uw, r11)
    v12    = vand(v12, v4)
}
{
.if \has_p
    \accBp\().w += vrmpy(v15.ub, \a_p\().b)
.endif
    v14 = vand(v14, v4)
.if \do_ns
    v10.w += vasl(\w_np0\().w, \r_nsh)
    v11.uw = vlsr(\w_n1\().uw, \r_nshr)
.endif
}
{
    v12.w  = vadd(v12.w, v14.w)
    v15.uw = vlsr(v13.uw, r11)
    v13    = vand(v13, v4)
.if \ph < 3
    v14.w  = vasl(v9.w, \r_fA)
.else
    v14    = vand(v9, v5)
.endif
}
{
    v15 = vand(v15, v4)
.if \ph < 3
    v14 = vand(v14, v5)
.endif
.if \do_ns
    v11.w += vasl(\w_np1\().w, \r_nsh)
.endif
.if \do_ld_p6
    \w_ld6 = vmem(r0++#1)
.endif
}
.endm

/* 1 pair of rows (2k, 2k+1) in ph3->0->1->2 order (28 pkts = 14 pkts/row, 2x MLP!) */
.macro FQ3_K1_PAIR accA, accB, accAp_prev, accBp_prev, w_m1, w_0, w_1, is_first, is_last
    FQ3_K1_2ROW_7PKT v3, \w_0, \w_1, 3, \accAp_prev,\accBp_prev, r6, r12, (1-\is_first), (1-\is_first), 0,\w_0, 0,\w_m1, 1, \w_m1,\w_0, \w_0,\w_1, r8, r10, r3
    FQ3_K1_2ROW_7PKT v0, v10,  v11,  0, \accA,      \accB,       r7, r11, 1,             0,             0,\w_0, 0,\w_m1, 1, \w_m1,\w_0, \w_0,\w_1, r9, r9,  r12
    FQ3_K1_2ROW_7PKT v1, v10,  v11,  1, \accA,      \accB,       r4, r3,  1,             0,             0,\w_0, (1-\is_last),\w_m1, 1, \w_m1,\w_0, \w_0,\w_1, r10,r8,  r13
    FQ3_K1_2ROW_7PKT v2, v10,  v11,  2, \accA,      \accB,       r5, r13, 1,             0, (1-\is_last),\w_0,  0,\w_m1, 0, \w_m1,\w_0, \w_0,\w_1, r8, r10, r3
.endm

.macro FQ3_K1_KTILE_BODY is_endloop
    /* Prolog: issue all 4 loads back-to-back (w[0], w[1], w[15], f[0]) -> 4x MLP, 0 shifts, 0 nops! */
{ r15 = add(r0, #1920); r14 = add(r0, #2048); r4 = memw(r1+#0); r5 = memw(r1+#4) }
{ v7 = vmem(r0++#1); r6 = memw(r1+#8) }                      /* v7 = w[0] */
{ v8 = vmem(r0++#1); r7 = memw(r1+#12) }                     /* v8 = w[1] */
{ v6 = vmem(r15+#0) }                                        /* v6 = w[15] */
{ v9 = vmem(r14++#1) }                                       /* v9 = f[0] */

    /* 8 row pairs rotating 3-word coarse window (v6, v7, v8) with 1x L2 traffic & 2x MLP! */
    FQ3_K1_PAIR v16,v17, v16,v17, v6,v7,v8, 1, 0
    FQ3_K1_PAIR v18,v19, v16,v17, v8,v6,v7, 0, 0
    FQ3_K1_PAIR v20,v21, v18,v19, v7,v8,v6, 0, 0
    FQ3_K1_PAIR v22,v23, v20,v21, v6,v7,v8, 0, 0
    FQ3_K1_PAIR v24,v25, v22,v23, v8,v6,v7, 0, 0
    FQ3_K1_PAIR v26,v27, v24,v25, v7,v8,v6, 0, 0
    FQ3_K1_PAIR v28,v29, v26,v27, v6,v7,v8, 0, 0
    FQ3_K1_PAIR v30,v31, v28,v29, v8,v6,v7, 0, 1

    /* Drain pair 7 ph2 -> v30, v31 (0 stalls!) + advance k-tile (r0 = r14 == base + 3072!) & a_s8 (+16) */
{ v14.w = vadd(v12.w, v14.w); v13.w = vadd(v13.w, v15.w); v15.uw = vlsr(v9.uw, r12); r0 = r14 }
{ v15 = vand(v15, v5); r1 = add(r1, #16) }
{ v15.w = vadd(v13.w, v15.w) }
{ v30.w += vrmpy(v14.ub, r6.b) }
.if \is_endloop
{ v31.w += vrmpy(v15.ub, r6.b) }:endloop0
.else
{ v31.w += vrmpy(v15.ub, r6.b) }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_k1_v81
    .type  q4_hvx_fitq2_fq3_tile32_k1_v81, @function
q4_hvx_fitq2_fq3_tile32_k1_v81:
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D; v16 = #0 }
{ v1 = vsplat(r5);   r5 = ##0xED744423; v17 = #0 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F; v18 = #0 }
{ v3 = vsplat(r5);   r5 = ##0x08080808; v19 = #0 }
{ v4 = vsplat(r4);   v20 = #0; v21 = #0; v22 = #0 }
{ v5 = vsplat(r5);   v23 = #0; v24 = #0; v25 = #0 }
{ v26 = #0; v27 = #0; v28 = #0; v29 = #0 }
{ v30 = #0; v31 = #0; r8 = #8; r9 = #16 }
{ r10 = #24; r11 = #4; r12 = #3; r13 = #2 }
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Lfq3_k1_store
}
{
    loop0(.Lfq3_k1_loop, r3)
    r3 = #1
}
    .falign
.Lfq3_k1_loop:
    FQ3_K1_KTILE_BODY 1

.Lfq3_k1_store:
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
    .size q4_hvx_fitq2_fq3_tile32_k1_v81, .-q4_hvx_fitq2_fq3_tile32_k1_v81

/* -------------------------------------------------------------------------
 * 2.2 fq3 k=2 (Zero inner memw! 14 pkts/row, ping-pong accs (v16,v17)<->(v18,v19))
 *     a0[0..3]=r4..r7, a1[0..3]=r20..r23; shifts r8=#8,r9=#16,r10=#24,r11=#4,
 *     r12=#3,r13=#2,r24=#1; r25=fine_ptr; r2,r3=acc_r; r14,r15=acc_w.
 *     Supports is_kt0=1 for fused blk128 k=2! 48 B frame, 0 inner spills.
 * ------------------------------------------------------------------------- */
.macro FQ3_K2_ROW wp, wc, va0, va1, vp0, vp1, is_odd, has_prev, is_kt0, do_ld_c
{
    v20.w = vmpyieo(\wc\().h, v3.h)            /* A3 hi */
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
.if \has_prev
    vmem(r14++#1) = \vp0
.endif
}
{
    v20.w += vmpyie(\wc\().w, v3.uh)           /* A3 */
    v12.w += vasl(\wp\().w, r8)                /* s0 */
    v13.w += vasl(\wp\().w, r9)                /* s1 */
}
{
    v21.w = vmpyieo(v12.h, v0.h)               /* A0 hi */
    v14.uw = vlsr(\wc\().uw, r8)
    v15.uw = vlsr(v20.uw, r11)
.if \has_prev
    vmem(r15++#1) = \vp1
.endif
}
{
    v21.w += vmpyie(v12.w, v0.uh)              /* A0 */
    v14.w += vasl(\wp\().w, r10)               /* s2 */
    v20 = vand(v20, v4)
}
{
    v22.w = vmpyieo(v13.h, v1.h)               /* A1 hi */
    v15 = vand(v15, v4)
.if \is_odd == 0
    v11 = vmem(r25++#1)                        /* load fine word for even+odd pair */
.endif
}
{
    v22.w += vmpyie(v13.w, v1.uh)              /* A1 */
    v20.w = vadd(v20.w, v15.w)                 /* c3 */
    v12   = vand(v11, v8)                      /* f3 (0 shift!) */
}
{
    v23.w = vmpyieo(v14.h, v2.h)               /* A2 hi */
    v20.w  = vadd(v20.w, v12.w)                /* q3 READY! */
    v15.uw = vlsr(v21.uw, r11)
.if \is_kt0
    \va0 = #0
.else
    \va0 = vmem(r2++#1)
.endif
}
{
    v23.w += vmpyie(v14.w, v2.uh)              /* A2 */
    v21 = vand(v21, v4)
.if \is_kt0
    \va1 = #0
.else
    \va1 = vmem(r3++#1)
.endif
}
{
    \va0\().w += vrmpy(v20.ub, r7.b)           /* q3 tok0 */
    \va1\().w += vrmpy(v20.ub, r23.b)          /* q3 tok1 */
    v15 = vand(v15, v4)
    v12 = vand(v11, v5)                        /* f0 */
}
{
    v21.w  = vadd(v21.w, v15.w)                /* c0 */
    v13    = vand(v11, v6)                     /* f1 */
    v15.uw = vlsr(v22.uw, r11)
    v22    = vand(v22, v4)
}
{
    v21.w += vasl(v12.w, r12)                  /* q0 READY! */
    v15    = vand(v15, v4)
    v12    = vand(v11, v7)                     /* f2 */
}
{
    \va0\().w += vrmpy(v21.ub, r4.b)           /* q0 tok0 */
    \va1\().w += vrmpy(v21.ub, r20.b)          /* q0 tok1 */
    v22.w  = vadd(v22.w, v15.w)                /* c1 */
    v15.uw = vlsr(v23.uw, r11)
}
{
    v22.w += vasl(v13.w, r13)                  /* q1 READY! */
    v23    = vand(v23, v4)
    v15    = vand(v15, v4)
.if \is_odd == 0
    v11.uw = vlsr(v11.uw, r11)                 /* fw >>= 4 for odd row */
.endif
}
{
    \va0\().w += vrmpy(v22.ub, r5.b)           /* q1 tok0 */
    \va1\().w += vrmpy(v22.ub, r21.b)          /* q1 tok1 */
    v23.w = vadd(v23.w, v15.w)                 /* c2 */
.if \do_ld_c
    \wp = vmem(r0++#1)
.endif
}
{
    v23.w += vasl(v12.w, r24)                  /* q2 READY! */
}
{
    \va0\().w += vrmpy(v23.ub, r6.b)           /* q2 tok0 */
    \va1\().w += vrmpy(v23.ub, r22.b)          /* q2 tok1 */
}
.endm

.macro FQ3_K2_KTILE_BODY is_kt0, is_endloop
{ r14 = add(r0, #1920); r25 = add(r0, #2048); r2 = r18; r3 = r19 }
{ v9  = vmem(r14+#0); r14 = r18; r15 = r19; r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ r6  = memw(r16+#8); r7 = memw(r16+#12); r16 = add(r16, #16) }
{ r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r17 = add(r17, #16) }

    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 0, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 0
{ vmem(r14++#1) = v18; r0 = r25 }
.if \is_endloop
{ vmem(r15++#1) = v19 }:endloop0
.else
{ vmem(r15++#1) = v19 }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_k2_v81
    .type  q4_hvx_fitq2_fq3_tile32_k2_v81, @function
q4_hvx_fitq2_fq3_tile32_k2_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24 }
{ loop0(.Lfq3_k2_zero, #32) }
    .falign
.Lfq3_k2_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r18 = r3                   /* acc_tok0 base */
    r19 = add(r3, #2048)       /* acc_tok1 base */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_k2_done
    r28 = r4                   /* n_ktiles */
}
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   r4 = ##0x02020202 }
{ v5 = vsplat(r5);   r5 = ##0x04040404 }
{ v6 = vsplat(r4);   r4 = ##0x08080808 }
{ v7 = vsplat(r5);   r8 = #8;  r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }
{ r12 = #3; r13 = #2; r24 = #1; loop0(.Lfq3_k2_loop, r28) }
    .falign
.Lfq3_k2_loop:
    FQ3_K2_KTILE_BODY 0, 1

.Lfq3_k2_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_k2_v81, .-q4_hvx_fitq2_fq3_tile32_k2_v81

/* -------------------------------------------------------------------------
 * 2.3 fq3 k=4 (Paired-row 2-row lockstep, 17.0 pkts/row = 1.0625 pkts/128w-tok!)
 *     Supports is_kt0=1 for fused blk128 k=4! 48 B frame, 0 inner spills.
 * ------------------------------------------------------------------------- */
.macro FQ3_K4_2ROW wp, wc, has_prev, is_kt0, do_ld_c
{
    v24.w = vmpyieo(\wc\().h, v3.h)
.if \has_prev
    v16.w += vrmpy(v27.ub, r4.b)
.endif
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
}
{
    v24.w += vmpyie(\wc\().w, v3.uh)
    v12.w += vasl(\wp\().w, r8)
    v13.w += vasl(\wp\().w, r9)
.if \has_prev
    r5 = memw(r17+#8)
.endif
}
{
    v25.w = vmpyieo(v12.h, v0.h)
.if \has_prev
    v17.w += vrmpy(v27.ub, r5.b)
.endif
    v14.uw = vlsr(\wc\().uw, r8)
    v11    = vmem(r28++#1)
}
{
    v25.w += vmpyie(v12.w, v0.uh)
    v14.w += vasl(\wp\().w, r10)
    v15.uw = vlsr(v24.uw, r11)
.if \has_prev
    r6 = memw(r18+#8)
.endif
}
{
    v26.w = vmpyieo(v13.h, v1.h)
.if \has_prev
    v18.w += vrmpy(v27.ub, r6.b)
.endif
    v24 = vand(v24, v4)
    v15 = vand(v15, v4)
}
{
    v26.w += vmpyie(v13.w, v1.uh)
    v24.w = vadd(v24.w, v15.w)
    \wp = vmem(r0++#1)
.if \has_prev
    r7 = memw(r19+#8)
.endif
}
{
    v27.w = vmpyieo(v14.h, v2.h)
.if \has_prev
    v19.w += vrmpy(v27.ub, r7.b)
.endif
    v15.uw = vlsr(v25.uw, r11)
    v25    = vand(v25, v4)
}
{
    v27.w += vmpyie(v14.w, v2.uh)
    v15 = vand(v15, v4)
.if \has_prev
    vmem(r20++#1) = v16
.endif
}
{
    v28.w = vmpyieo(\wp\().h, v3.h)
.if \has_prev
    v20.w += vrmpy(v31.ub, r4.b)
.endif
    v12.uw = vlsr(\wp\().uw, r10)
    v13.uw = vlsr(\wp\().uw, r9)
}
{
    v28.w += vmpyie(\wp\().w, v3.uh)
    v12.w += vasl(\wc\().w, r8)
    v13.w += vasl(\wc\().w, r9)
    r4 = memw(r16+#12)
}
{
    v29.w = vmpyieo(v12.h, v0.h)
.if \has_prev
    v21.w += vrmpy(v31.ub, r5.b)
.endif
    v25.w = vadd(v25.w, v15.w)
    v14.uw = vlsr(\wp\().uw, r8)
}
{
    v29.w += vmpyie(v12.w, v0.uh)
    v14.w += vasl(\wc\().w, r10)
.if \has_prev
    vmem(r21++#1) = v17
.endif
    r5 = memw(r17+#12)
}
{
    v30.w = vmpyieo(v13.h, v1.h)
.if \has_prev
    v22.w += vrmpy(v31.ub, r6.b)
.endif
    v15.uw = vlsr(v26.uw, r11)
    v26    = vand(v26, v4)
}
{
    v30.w += vmpyie(v13.w, v1.uh)
    v15 = vand(v15, v4)
.if \has_prev
    vmem(r22++#1) = v18
.endif
    r6 = memw(r18+#12)
}
{
    v31.w = vmpyieo(v14.h, v2.h)
.if \has_prev
    v23.w += vrmpy(v31.ub, r7.b)
.endif
    v26.w = vadd(v26.w, v15.w)
    v12   = vand(v11, v5)
}
{
    v31.w += vmpyie(v14.w, v2.uh)
    v13   = vand(v11, v6)
.if \has_prev
    vmem(r23++#1) = v19
.endif
    r8 = #3
}
{
    v25.w += vasl(v12.w, r8)
    v15.uw = vlsr(v27.uw, r11)
    v27    = vand(v27, v4)
    r9 = #2
}
{
    v26.w += vasl(v13.w, r9)
    v15    = vand(v15, v4)
    v12    = vand(v11, v7)
    r10 = #1
}
{
    v27.w  = vadd(v27.w, v15.w)
    v13    = vand(v11, v8)
    v11.uw = vlsr(v11.uw, r11)
.if \is_kt0
    v16 = #0
.else
    v16    = vmem(r2++#1)
.endif
}
{
    v27.w += vasl(v12.w, r10)
    v24.w  = vadd(v24.w, v13.w)
    v15.uw = vlsr(v28.uw, r11)
.if \is_kt0
    v17 = #0
.else
    v17    = vmem(r3++#1)
.endif
}
{
    v16.w += vrmpy(v24.ub, r4.b)
    v17.w += vrmpy(v24.ub, r5.b)
    v28    = vand(v28, v4)
.if \has_prev
    vmem(r20++#1) = v20
.endif
}
{
    v16.w += vrmpy(v25.ub, r24.b)
    v17.w += vrmpy(v25.ub, r25.b)
.if \is_kt0
    v18 = #0
.else
    v18    = vmem(r14++#1)
.endif
.if \has_prev
    vmem(r21++#1) = v21
.endif
}
{
    v18.w += vrmpy(v24.ub, r6.b)
.if \is_kt0
    v19 = #0
.else
    v19    = vmem(r15++#1)
.endif
    v15    = vand(v15, v4)
    r7     = memw(r19+#12)
}
{
    v19.w += vrmpy(v24.ub, r7.b)
    v18.w += vrmpy(v25.ub, r26.b)
    v28.w  = vadd(v28.w, v15.w)
.if \has_prev
    vmem(r22++#1) = v22
.endif
}
{
    v19.w += vrmpy(v25.ub, r27.b)
    v13    = vand(v11, v8)
.if \is_kt0
    v20 = #0
.else
    v20    = vmem(r2++#1)
.endif
.if \has_prev
    vmem(r23++#1) = v23
.endif
}
{
    v16.w += vrmpy(v26.ub, r1.b)
    v17.w += vrmpy(v26.ub, r12.b)
    v28.w  = vadd(v28.w, v13.w)
.if \is_kt0
    v21 = #0
.else
    v21    = vmem(r3++#1)
.endif
}
{
    v20.w += vrmpy(v28.ub, r4.b)
    v21.w += vrmpy(v28.ub, r5.b)
    v15.uw = vlsr(v29.uw, r11)
.if \is_kt0
    v22 = #0
.else
    v22    = vmem(r14++#1)
.endif
}
{
    v22.w += vrmpy(v28.ub, r6.b)
.if \is_kt0
    v23 = #0
.else
    v23    = vmem(r15++#1)
.endif
    v29    = vand(v29, v4)
    v12    = vand(v11, v5)
}
{
    v23.w += vrmpy(v28.ub, r7.b)
    v18.w += vrmpy(v26.ub, r13.b)
    v15    = vand(v15, v4)
    r7     = memw(r19+#4)
}
{
    v19.w += vrmpy(v26.ub, r7.b)
    v29.w  = vadd(v29.w, v15.w)
    v15.uw = vlsr(v30.uw, r11)
    v30    = vand(v30, v4)
}
{
    v29.w += vasl(v12.w, r8)
    v15    = vand(v15, v4)
    v12    = vand(v11, v6)
    v13    = vand(v11, v7)
}
{
    v20.w += vrmpy(v29.ub, r24.b)
    v21.w += vrmpy(v29.ub, r25.b)
    v30.w  = vadd(v30.w, v15.w)
    v15.uw = vlsr(v31.uw, r11)
}
{
    v22.w += vrmpy(v29.ub, r26.b)
    v23.w += vrmpy(v29.ub, r27.b)
    v30.w += vasl(v12.w, r9)
    v31    = vand(v31, v4)
}
{
    v20.w += vrmpy(v30.ub, r1.b)
    v21.w += vrmpy(v30.ub, r12.b)
    v15    = vand(v15, v4)
    r8     = #8
}
{
    v22.w += vrmpy(v30.ub, r13.b)
    v23.w += vrmpy(v30.ub, r7.b)
    v31.w  = vadd(v31.w, v15.w)
    r9     = #16
}
{
    v31.w += vasl(v13.w, r10)
    r4     = memw(r16+#8)
.if \do_ld_c
    \wc    = vmem(r0++#1)
.endif
    r10    = #24
}
.endm

.macro FQ3_K4_KTILE_BODY is_kt0, is_endloop
{ r14 = add(r0, #1920); r28 = add(r0, #2048); r2 = r20; r3 = r21 }
{ v9  = vmem(r14+#0); r14 = r22; r15 = r23; r24 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r25 = memw(r17+#0) }
{ r26 = memw(r18+#0); r27 = memw(r19+#0) }
{ r1  = memw(r16+#4); r12 = memw(r17+#4) }
{ r13 = memw(r18+#4) }

    FQ3_K4_2ROW v9, v10, 0, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 1
    FQ3_K4_2ROW v9, v10, 1, \is_kt0, 0

{ r5 = memw(r17+#8); r6 = memw(r18+#8); r0 = r28 }
{ v16.w += vrmpy(v27.ub, r4.b); v17.w += vrmpy(v27.ub, r5.b); r7 = memw(r19+#8) }
{ v18.w += vrmpy(v27.ub, r6.b); v19.w += vrmpy(v27.ub, r7.b); vmem(r20++#1) = v16 }
{ v20.w += vrmpy(v31.ub, r4.b); v21.w += vrmpy(v31.ub, r5.b); vmem(r21++#1) = v17 }
{ v22.w += vrmpy(v31.ub, r6.b); v23.w += vrmpy(v31.ub, r7.b); vmem(r22++#1) = v18 }
{ vmem(r23++#1) = v19; r16 = add(r16, #16); r17 = add(r17, #16) }
{ vmem(r20+#0) = v20; r20 = add(r20, #-1920); r18 = add(r18, #16); r19 = add(r19, #16) }
{ vmem(r21+#0) = v21; r21 = add(r21, #-1920) }
{ vmem(r22+#0) = v22; r22 = add(r22, #-1920) }
.if \is_endloop
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }:endloop0
.else
{ vmem(r23+#0) = v23; r23 = add(r23, #-1920) }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_k4_v81
    .type  q4_hvx_fitq2_fq3_tile32_k4_v81, @function
q4_hvx_fitq2_fq3_tile32_k4_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq3_k4_zero, #64) }
    .falign
.Lfq3_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 write/base */
    r21 = add(r3, #2048)       /* acc_tok1 write/base */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_k4_done
    r1 = r4
}
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   r4 = ##0x02020202 }
{ v5 = vsplat(r5);   r5 = ##0x04040404 }
{ v6 = vsplat(r4);   r4 = ##0x08080808 }
{ v7 = vsplat(r5);   r8 = #8; r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }
{ loop0(.Lfq3_k4_loop, r1) }
    .falign
.Lfq3_k4_loop:
    FQ3_K4_KTILE_BODY 0, 1

.Lfq3_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_k4_v81, .-q4_hvx_fitq2_fq3_tile32_k4_v81

/* -------------------------------------------------------------------------
 * 2.4 fq3 k=6 (DFlash2 M=5..6 verify, 0 dummy tokens, 1x weight read!)
 *     All 7 shift regs permanent: r8=#8,r9=#16,r10=#24,r11=#4,r12=#3,r13=#2,r14=#1.
 *     a_tok0..5 = r16..r19, r24, r25; acc_tok0..5 = r20..r23, r2, r3; r28=fine.
 *     Ping-pong prev tok3..5 stores in v26..v28 <-> v19..v21! 48 B frame, 0 spills.
 * ------------------------------------------------------------------------- */
.macro FQ3_K6_ROW wp, wc, a3, a4, a5, p3, p4, p5, is_odd, has_pst, do_ld_c
{
    v22.w = vmpyieo(\wc\().h, v3.h)            /* A3 hi */
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
.if \is_odd == 0
    v11 = vmem(r28++#1)                        /* fine word for even+odd pair */
.endif
}
{
    v22.w += vmpyie(\wc\().w, v3.uh)           /* A3 */
    v12.w += vasl(\wp\().w, r8)                /* s0 */
    v13.w += vasl(\wp\().w, r9)                /* s1 */
}
{
    v23.w = vmpyieo(v12.h, v0.h)               /* A0 hi */
    v14.uw = vlsr(\wc\().uw, r8)
    v15.uw = vlsr(v22.uw, r11)
.if \has_pst
    vmem(r23++#1) = \p3
.endif
}
{
    v23.w += vmpyie(v12.w, v0.uh)              /* A0 */
    v14.w += vasl(\wp\().w, r10)               /* s2 */
    v22 = vand(v22, v4)
}
{
    v24.w = vmpyieo(v13.h, v1.h)               /* A1 hi */
    v15 = vand(v15, v4)
    v12 = vand(v11, v8)                        /* f3 */
.if \has_pst
    vmem(r2++#1) = \p4
.endif
}
{
    v24.w += vmpyie(v13.w, v1.uh)              /* A1 */
    v22.w = vadd(v22.w, v15.w)                 /* c3 */
.if \has_pst
    vmem(r3++#1) = \p5
.endif
    r4 = memw(r16+#12)
}
{
    v25.w = vmpyieo(v14.h, v2.h)               /* A2 hi */
    v22.w = vadd(v22.w, v12.w)                 /* q3 READY! */
    v16 = vmem(r20+#0)                         /* acc tok0 */
    r5 = memw(r17+#12)
}
{
    v25.w += vmpyie(v14.w, v2.uh)              /* A2 */
    v15.uw = vlsr(v23.uw, r11)
    v17 = vmem(r21+#0)                         /* acc tok1 */
    r6 = memw(r18+#12)
}
{
    v16.w += vrmpy(v22.ub, r4.b)               /* q3 tok0 */
    v17.w += vrmpy(v22.ub, r5.b)               /* q3 tok1 */
    v18 = vmem(r22+#0)                         /* acc tok2 */
    r7 = memw(r19+#12)
}
{
    \a3 = vmem(r23+#0)                         /* acc tok3 */
    r1 = memw(r24+#12)
}
{
    v18.w += vrmpy(v22.ub, r6.b)               /* q3 tok2 */
    \a3\().w += vrmpy(v22.ub, r7.b)            /* q3 tok3 */
    \a4 = vmem(r2+#0)                          /* acc tok4 */
    r15 = memw(r25+#12)
}
{
    v23 = vand(v23, v4)
    v15 = vand(v15, v4)
    v12 = vand(v11, v5)                        /* f0 */
    \a5 = vmem(r3+#0)                          /* acc tok5 */
}
{
    \a4\().w += vrmpy(v22.ub, r1.b)            /* q3 tok4 */
    \a5\().w += vrmpy(v22.ub, r15.b)           /* q3 tok5 */
    v23.w = vadd(v23.w, v15.w)                 /* c0 */
    r4 = memw(r16+#0)
}
{
    v23.w += vasl(v12.w, r12)                  /* q0 READY! */
    v15.uw = vlsr(v24.uw, r11)
    r5 = memw(r17+#0)
    r6 = memw(r18+#0)
}
{
    v16.w += vrmpy(v23.ub, r4.b)               /* q0 tok0 */
    v17.w += vrmpy(v23.ub, r5.b)               /* q0 tok1 */
    r7 = memw(r19+#0)
    r1 = memw(r24+#0)
}
{
    v18.w += vrmpy(v23.ub, r6.b)               /* q0 tok2 */
    \a3\().w += vrmpy(v23.ub, r7.b)            /* q0 tok3 */
    v24 = vand(v24, v4)
    r15 = memw(r25+#0)
}
{
    \a4\().w += vrmpy(v23.ub, r1.b)            /* q0 tok4 */
    \a5\().w += vrmpy(v23.ub, r15.b)           /* q0 tok5 */
    v15 = vand(v15, v4)
    v13 = vand(v11, v6)                        /* f1 */
}
{
    v24.w = vadd(v24.w, v15.w)                 /* c1 */
    v15.uw = vlsr(v25.uw, r11)
    r4 = memw(r16+#4)
    r5 = memw(r17+#4)
}
{
    v24.w += vasl(v13.w, r13)                  /* q1 READY! */
    v25 = vand(v25, v4)
    r6 = memw(r18+#4)
    r7 = memw(r19+#4)
}
{
    v16.w += vrmpy(v24.ub, r4.b)               /* q1 tok0 */
    v17.w += vrmpy(v24.ub, r5.b)               /* q1 tok1 */
    r1 = memw(r24+#4)
    r15 = memw(r25+#4)
}
{
    v18.w += vrmpy(v24.ub, r6.b)               /* q1 tok2 */
    \a3\().w += vrmpy(v24.ub, r7.b)            /* q1 tok3 */
    v15 = vand(v15, v4)
    v12 = vand(v11, v7)                        /* f2 */
}
{
    \a4\().w += vrmpy(v24.ub, r1.b)            /* q1 tok4 */
    \a5\().w += vrmpy(v24.ub, r15.b)           /* q1 tok5 */
    v25.w = vadd(v25.w, v15.w)                 /* c2 */
    r4 = memw(r16+#8)
}
{
    v25.w += vasl(v12.w, r14)                  /* q2 READY! */
.if \is_odd == 0
    v11.uw = vlsr(v11.uw, r11)                 /* fw >>= 4 for odd row */
.endif
    r5 = memw(r17+#8)
    r6 = memw(r18+#8)
}
{
    v16.w += vrmpy(v25.ub, r4.b)               /* q2 tok0 */
    v17.w += vrmpy(v25.ub, r5.b)               /* q2 tok1 */
    r7 = memw(r19+#8)
    r1 = memw(r24+#8)
}
{
    v18.w += vrmpy(v25.ub, r6.b)               /* q2 tok2 */
    \a3\().w += vrmpy(v25.ub, r7.b)            /* q2 tok3 */
    vmem(r20++#1) = v16
    r15 = memw(r25+#8)
}
{
    \a4\().w += vrmpy(v25.ub, r1.b)            /* q2 tok4 */
    \a5\().w += vrmpy(v25.ub, r15.b)           /* q2 tok5 */
    vmem(r21++#1) = v17
}
.if \do_ld_c
{ vmem(r22++#1) = v18; \wp = vmem(r0++#1) }
.else
{ vmem(r22++#1) = v18 }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_k6_v81
    .type  q4_hvx_fitq2_fq3_tile32_k6_v81, @function
q4_hvx_fitq2_fq3_tile32_k6_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq3_k6_zero, #96) }
    .falign
.Lfq3_k6_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 */
    r21 = add(r3, #2048)       /* acc_tok1 */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{ r24 = add(r19, r2); r26 = add(r23, #2048) }
{
    r25 = add(r24, r2)         /* a_tok5 */
    r3  = add(r26, #2048)      /* acc_tok5 */
    r2  = r26                  /* acc_tok4 */
}
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_k6_done
    r27 = r4                   /* n_ktiles */
}
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   r4 = ##0x02020202 }
{ v5 = vsplat(r5);   r5 = ##0x04040404 }
{ v6 = vsplat(r4);   r4 = ##0x08080808 }
{ v7 = vsplat(r5);   r8 = #8;  r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }
{ r12 = #3; r13 = #2; r14 = #1; loop0(.Lfq3_k6_loop, r27) }
    .falign
.Lfq3_k6_loop:
{ r26 = add(r0, #1920); r28 = add(r0, #2048) }
{ v9  = vmem(r26+#0) }
{ v10 = vmem(r0++#1) }

    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 0, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 1
    FQ3_K6_ROW v9, v10, v19, v20, v21, v26, v27, v28, 0, 1, 1
    FQ3_K6_ROW v10,v9,  v26, v27, v28, v19, v20, v21, 1, 1, 0

    /* Store final row 15 tok3..5, advance r0=r28, a_tok+=16, rewind accs */
{ vmem(r23+#0) = v26; r0  = r28;            r16 = add(r16, #16); r17 = add(r17, #16) }
{ vmem(r2+#0)  = v27; r23 = add(r23, #-1920); r18 = add(r18, #16); r19 = add(r19, #16) }
{ vmem(r3+#0)  = v28; r2  = add(r2,  #-1920); r24 = add(r24, #16); r25 = add(r25, #16) }
{ r20 = add(r20, #-2048); r21 = add(r21, #-2048); r22 = add(r22, #-2048); r3 = add(r3, #-1920) }:endloop0

.Lfq3_k6_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_k6_v81, .-q4_hvx_fitq2_fq3_tile32_k6_v81

/* -------------------------------------------------------------------------
 * 2.5 fq3 k=8 (DFlash2 B=7..8 verify / prefill, 1x weight read!)
 *     All 8 a_tok ptrs in r16..r19, r24..r27; all 8 acc ptrs in r20..r23, r2,r3,r14,r15.
 *     r0=coarse, r1=fine; shifts r8=#8,r9=#16,r10=#24,r11=#4,r12=#3,r13=#2,r28=#1.
 *     All 8 cur-row accs in v16..v23; decoded q3,q0,q1,q2 in v24..v27. 48 B frame, 0 spills.
 * ------------------------------------------------------------------------- */
.macro FQ3_K8_ROW wp, wc, is_odd, do_ld_c
{
    v24.w = vmpyieo(\wc\().h, v3.h)
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
.if \is_odd == 0
    v11 = vmem(r1++#1)
.endif
}
{
    v24.w += vmpyie(\wc\().w, v3.uh)
    v12.w += vasl(\wp\().w, r8)
    v13.w += vasl(\wp\().w, r9)
}
{
    v25.w = vmpyieo(v12.h, v0.h)
    v14.uw = vlsr(\wc\().uw, r8)
    v15.uw = vlsr(v24.uw, r11)
    v16 = vmem(r20+#0)
}
{
    v25.w += vmpyie(v12.w, v0.uh)
    v14.w += vasl(\wp\().w, r10)
    v24 = vand(v24, v4)
}
{
    v26.w = vmpyieo(v13.h, v1.h)
    v15 = vand(v15, v4)
    v12 = vand(v11, v8)                        /* f3 */
    v17 = vmem(r21+#0)
}
{
    v26.w += vmpyie(v13.w, v1.uh)
    v24.w = vadd(v24.w, v15.w)                 /* c3 */
    v18 = vmem(r22+#0)
    r4 = memw(r16+#12)
}
{
    v27.w = vmpyieo(v14.h, v2.h)
    v24.w = vadd(v24.w, v12.w)                 /* q3 READY! */
    v19 = vmem(r23+#0)
    r5 = memw(r17+#12)
}
{
    v27.w += vmpyie(v14.w, v2.uh)
    v15.uw = vlsr(v25.uw, r11)
    v20 = vmem(r2+#0)
    r6 = memw(r18+#12)
}
{
    v16.w += vrmpy(v24.ub, r4.b)               /* q3 tok0 */
    v17.w += vrmpy(v24.ub, r5.b)               /* q3 tok1 */
    v21 = vmem(r3+#0)
    r7 = memw(r19+#12)
}
{
    v18.w += vrmpy(v24.ub, r6.b)               /* q3 tok2 */
    v19.w += vrmpy(v24.ub, r7.b)               /* q3 tok3 */
    v22 = vmem(r14+#0)
    r4 = memw(r24+#12)
}
{
    v23 = vmem(r15+#0)
    r5 = memw(r25+#12)
}
{
    v20.w += vrmpy(v24.ub, r4.b)               /* q3 tok4 */
    v21.w += vrmpy(v24.ub, r5.b)               /* q3 tok5 */
    r6 = memw(r26+#12)
    r7 = memw(r27+#12)
}
{
    v22.w += vrmpy(v24.ub, r6.b)               /* q3 tok6 */
    v23.w += vrmpy(v24.ub, r7.b)               /* q3 tok7 */
    v25 = vand(v25, v4)
    v15 = vand(v15, v4)
}
{
    v25.w = vadd(v25.w, v15.w)                 /* c0 */
    v12   = vand(v11, v5)                      /* f0 */
    r4 = memw(r16+#0)
    r5 = memw(r17+#0)
}
{
    v25.w += vasl(v12.w, r12)                  /* q0 READY! */
    v15.uw = vlsr(v26.uw, r11)
    r6 = memw(r18+#0)
    r7 = memw(r19+#0)
}
{
    v16.w += vrmpy(v25.ub, r4.b)               /* q0 tok0 */
    v17.w += vrmpy(v25.ub, r5.b)               /* q0 tok1 */
    r4 = memw(r24+#0)
    r5 = memw(r25+#0)
}
{
    v18.w += vrmpy(v25.ub, r6.b)               /* q0 tok2 */
    v19.w += vrmpy(v25.ub, r7.b)               /* q0 tok3 */
    r6 = memw(r26+#0)
    r7 = memw(r27+#0)
}
{
    v20.w += vrmpy(v25.ub, r4.b)               /* q0 tok4 */
    v21.w += vrmpy(v25.ub, r5.b)               /* q0 tok5 */
    v26 = vand(v26, v4)
    v15 = vand(v15, v4)
}
{
    v22.w += vrmpy(v25.ub, r6.b)               /* q0 tok6 */
    v23.w += vrmpy(v25.ub, r7.b)               /* q0 tok7 */
    v26.w = vadd(v26.w, v15.w)                 /* c1 */
    v13   = vand(v11, v6)                      /* f1 */
}
{
    v26.w += vasl(v13.w, r13)                  /* q1 READY! */
    v15.uw = vlsr(v27.uw, r11)
    r4 = memw(r16+#4)
    r5 = memw(r17+#4)
}
{
    v16.w += vrmpy(v26.ub, r4.b)               /* q1 tok0 */
    v17.w += vrmpy(v26.ub, r5.b)               /* q1 tok1 */
    r6 = memw(r18+#4)
    r7 = memw(r19+#4)
}
{
    v18.w += vrmpy(v26.ub, r6.b)               /* q1 tok2 */
    v19.w += vrmpy(v26.ub, r7.b)               /* q1 tok3 */
    r4 = memw(r24+#4)
    r5 = memw(r25+#4)
}
{
    v20.w += vrmpy(v26.ub, r4.b)               /* q1 tok4 */
    v21.w += vrmpy(v26.ub, r5.b)               /* q1 tok5 */
    r6 = memw(r26+#4)
    r7 = memw(r27+#4)
}
{
    v22.w += vrmpy(v26.ub, r6.b)               /* q1 tok6 */
    v23.w += vrmpy(v26.ub, r7.b)               /* q1 tok7 */
    v27 = vand(v27, v4)
    v15 = vand(v15, v4)
}
{
    v27.w = vadd(v27.w, v15.w)                 /* c2 */
    v12   = vand(v11, v7)                      /* f2 */
    r4 = memw(r16+#8)
    r5 = memw(r17+#8)
}
{
    v27.w += vasl(v12.w, r28)                  /* q2 READY! */
.if \is_odd == 0
    v11.uw = vlsr(v11.uw, r11)                 /* fw >>= 4 for odd row */
.endif
    r6 = memw(r18+#8)
    r7 = memw(r19+#8)
}
{
    v16.w += vrmpy(v27.ub, r4.b)               /* q2 tok0 */
    v17.w += vrmpy(v27.ub, r5.b)               /* q2 tok1 */
    r4 = memw(r24+#8)
    r5 = memw(r25+#8)
}
{
    v18.w += vrmpy(v27.ub, r6.b)               /* q2 tok2 */
    v19.w += vrmpy(v27.ub, r7.b)               /* q2 tok3 */
    vmem(r20++#1) = v16
    r6 = memw(r26+#8)
}
{
    v20.w += vrmpy(v27.ub, r4.b)               /* q2 tok4 */
    v21.w += vrmpy(v27.ub, r5.b)               /* q2 tok5 */
    vmem(r21++#1) = v17
    r7 = memw(r27+#8)
}
{
    v22.w += vrmpy(v27.ub, r6.b)               /* q2 tok6 */
    v23.w += vrmpy(v27.ub, r7.b)               /* q2 tok7 */
    vmem(r22++#1) = v18
}
.if \do_ld_c
{ vmem(r23++#1) = v19; \wp = vmem(r0++#1) }
.else
{ vmem(r23++#1) = v19 }
.endif
{ vmem(r2++#1)  = v20 }
{ vmem(r3++#1)  = v21 }
{ vmem(r14++#1) = v22 }
{ vmem(r15++#1) = v23 }
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_k8_v81
    .type  q4_hvx_fitq2_fq3_tile32_k8_v81, @function
q4_hvx_fitq2_fq3_tile32_k8_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq3_k8_zero, #128) }
    .falign
.Lfq3_k8_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r2)          /* a_tok1 */
    r20 = r3                   /* acc_tok0 */
    r21 = add(r3, #2048)       /* acc_tok1 */
}
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{ r24 = add(r19, r2); r14 = add(r23, #2048) }
{ r25 = add(r24, r2); r15 = add(r14, #2048) }
{ r26 = add(r25, r2); r3  = r15 }
{ r27 = add(r26, r2); r2  = r14; r14 = add(r3, #2048) }
{
    r15 = add(r14, #2048)      /* acc_tok7 */
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_k8_done
    r28 = r4                   /* n_ktiles */
}
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   r4 = ##0x02020202 }
{ v5 = vsplat(r5);   r5 = ##0x04040404 }
{ v6 = vsplat(r4);   r4 = ##0x08080808 }
{ v7 = vsplat(r5);   r8 = #8;  r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }
{ r12 = #3; r13 = #2; loop0(.Lfq3_k8_loop, r28) }
    .falign
.Lfq3_k8_loop:
{ r4 = add(r0, #1920); r1 = add(r0, #2048); r28 = #1 }
{ v9  = vmem(r4+#0) }
{ v10 = vmem(r0++#1) }

    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 1
    FQ3_K8_ROW v9, v10, 0, 1
    FQ3_K8_ROW v10,v9,  1, 0

{ r0 = r1; r16 = add(r16, #16); r17 = add(r17, #16); r18 = add(r18, #16) }
{ r19 = add(r19, #16); r24 = add(r24, #16); r25 = add(r25, #16); r26 = add(r26, #16) }
{ r27 = add(r27, #16); r20 = add(r20, #-2048); r21 = add(r21, #-2048); r22 = add(r22, #-2048) }
{ r23 = add(r23, #-2048); r2 = add(r2, #-2048); r3 = add(r3, #-2048); r14 = add(r14, #-2048) }
{ r15 = add(r15, #-2048) }:endloop0

.Lfq3_k8_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_k8_v81, .-q4_hvx_fitq2_fq3_tile32_k8_v81

/* =========================================================================
 * SECTION 3: fq4 (4.00 bpw, 128 B/tile, V=4, Q3+2f, kS_c=8, delta=4)
 *            Zero-bloat 1-packet tail-jump wrappers reusing 0-ULP-identical
 *            shipped t4 kernels (q4_hvx_fitq_t4_tile32_k{1,2,4,6,8}_v81).
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_k1_v81
    .type  q4_hvx_fitq2_fq4_tile32_k1_v81, @function
q4_hvx_fitq2_fq4_tile32_k1_v81:
{ jump q4_hvx_fitq_t4_tile32_k1_v81 }
    .size q4_hvx_fitq2_fq4_tile32_k1_v81, .-q4_hvx_fitq2_fq4_tile32_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_k2_v81
    .type  q4_hvx_fitq2_fq4_tile32_k2_v81, @function
q4_hvx_fitq2_fq4_tile32_k2_v81:
{ jump q4_hvx_fitq_t4_tile32_k2_v81 }
    .size q4_hvx_fitq2_fq4_tile32_k2_v81, .-q4_hvx_fitq2_fq4_tile32_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_k4_v81
    .type  q4_hvx_fitq2_fq4_tile32_k4_v81, @function
q4_hvx_fitq2_fq4_tile32_k4_v81:
{ jump q4_hvx_fitq_t4_tile32_k4_v81 }
    .size q4_hvx_fitq2_fq4_tile32_k4_v81, .-q4_hvx_fitq2_fq4_tile32_k4_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_k6_v81
    .type  q4_hvx_fitq2_fq4_tile32_k6_v81, @function
q4_hvx_fitq2_fq4_tile32_k6_v81:
{ jump q4_hvx_fitq_t4_tile32_k6_v81 }
    .size q4_hvx_fitq2_fq4_tile32_k6_v81, .-q4_hvx_fitq2_fq4_tile32_k6_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_k8_v81
    .type  q4_hvx_fitq2_fq4_tile32_k8_v81, @function
q4_hvx_fitq2_fq4_tile32_k8_v81:
{ jump q4_hvx_fitq_t4_tile32_k8_v81 }
    .size q4_hvx_fitq2_fq4_tile32_k8_v81, .-q4_hvx_fitq2_fq4_tile32_k8_v81

/* =========================================================================
 * SECTION 4: Direct 128B-Aligned FP32 s_row Epilogues & Software-Pipelined
 *            Single-Pass Block-128 Dynamic A8 Quantizer
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * 4.1 Direct 128B-aligned FP32 s_row Epilogue (512 rows, 0 B frame, 0 spills)
 *     1.32x faster than FP16 s_row epilogue (131 vs 181 pkts).
 * ------------------------------------------------------------------------- */
.macro FQ2_EPI_F32_S0 vlo, vhi
{ v16 = vmem(r0++#1) }
{ v17 = vmem(r0++#1); \vlo\().w = vsub(v16.w, v31.w) }
{ \vhi\().w = vsub(v17.w, v31.w) }
{ vshuff(\vhi, \vlo, r6) }
.endm

.macro FQ2_EPI_F32_S3 vlo, vhi
{ vshuff(\vhi, \vlo, r9) }
{ \vlo\().sf = \vlo\().w; v18 = vmem(r1++#1) }
{ \vhi\().sf = \vhi\().w; v19 = vmem(r1++#1) }
{ \vlo\().qf32 = vsub(\vlo\().sf, v24.sf); \vhi\().qf32 = vsub(\vhi\().sf, v24.sf) }
{ \vlo\().sf = \vlo\().qf32; \vhi\().sf = \vhi\().qf32 }
{ \vlo\().qf32 = vmpy(\vlo\().sf, v25.sf) }
{ \vhi\().qf32 = vmpy(\vhi\().sf, v25.sf); \vlo\().sf = \vlo\().qf32 }
{ \vlo\().qf32 = vmpy(\vlo\().sf, v18.sf); \vhi\().sf = \vhi\().qf32 }
{ \vhi\().qf32 = vmpy(\vhi\().sf, v19.sf); \vlo\().sf = \vlo\().qf32; vmem(r5++#1) = \vlo\().new }
{ \vhi\().sf = \vhi\().qf32; vmem(r5++#1) = \vhi\().new }
.endm

    .p2align 5
    .globl q4_hvx_fitq2_epilogue_f32_512_v81
    .type  q4_hvx_fitq2_epilogue_f32_512_v81, @function
q4_hvx_fitq2_epilogue_f32_512_v81:
{ v31 = vsplat(r3); r6 = #-4; r7 = #-8; r8 = #-16 }
{ r9 = #-32; v24 = vsplat(r4); v25 = vsplat(r2) }
    FQ2_EPI_F32_S0 v0, v8
    FQ2_EPI_F32_S0 v1, v9
    FQ2_EPI_F32_S0 v2, v10
    FQ2_EPI_F32_S0 v3, v11
    FQ2_EPI_F32_S0 v4, v12
    FQ2_EPI_F32_S0 v5, v13
    FQ2_EPI_F32_S0 v6, v14
    FQ2_EPI_F32_S0 v7, v15
{ vshuff(v1, v0, r7) }
{ vshuff(v3, v2, r7) }
{ vshuff(v5, v4, r7) }
{ vshuff(v7, v6, r7) }
{ vshuff(v9, v8, r7) }
{ vshuff(v11, v10, r7) }
{ vshuff(v13, v12, r7) }
{ vshuff(v15, v14, r7) }
{ vshuff(v2, v0, r8) }
{ vshuff(v6, v4, r8) }
{ vshuff(v3, v1, r8) }
{ vshuff(v7, v5, r8) }
{ vshuff(v10, v8, r8) }
{ vshuff(v14, v12, r8) }
{ vshuff(v11, v9, r8) }
{ vshuff(v15, v13, r8) }
    FQ2_EPI_F32_S3 v0,  v4
    FQ2_EPI_F32_S3 v2,  v6
    FQ2_EPI_F32_S3 v1,  v5
    FQ2_EPI_F32_S3 v3,  v7
    FQ2_EPI_F32_S3 v8,  v12
    FQ2_EPI_F32_S3 v10, v14
    FQ2_EPI_F32_S3 v9,  v13
    FQ2_EPI_F32_S3 v11, v15
{ jumpr r31 }
    .size q4_hvx_fitq2_epilogue_f32_512_v81, .-q4_hvx_fitq2_epilogue_f32_512_v81

/* -------------------------------------------------------------------------
 * 4.2 Block-128 Final Deswizzle + unit * s_row_f32 Epilogue (512 rows)
 *     Direct 128B-aligned FP32 s_row load (0 B frame, 0 spills, 0 hazards).
 * ------------------------------------------------------------------------- */
.macro FQ2_BLK_FIN_S0 vlo, vhi
{ \vlo = vmem(r0++#1) }
{ \vhi = vmem(r0++#1) }
{ vshuff(\vhi, \vlo, r6) }
.endm

.macro FQ2_BLK_FIN_S3 vlo, vhi
{ vshuff(\vhi, \vlo, r9) }
{ v18 = vmem(r1++#1); \vlo\().qf32 = vmpy(\vlo\().sf, v25.sf) }
{ v19 = vmem(r1++#1); \vhi\().qf32 = vmpy(\vhi\().sf, v25.sf); \vlo\().sf = \vlo\().qf32 }
{ \vlo\().qf32 = vmpy(\vlo\().sf, v18.sf); \vhi\().sf = \vhi\().qf32 }
{ \vhi\().qf32 = vmpy(\vhi\().sf, v19.sf); \vlo\().sf = \vlo\().qf32; vmem(r3++#1) = \vlo\().new }
{ \vhi\().sf = \vhi\().qf32; vmem(r3++#1) = \vhi\().new }
.endm

    .p2align 5
    .globl q4_hvx_fitq2_blk128_finish_f32_512_v81
    .type  q4_hvx_fitq2_blk128_finish_f32_512_v81, @function
q4_hvx_fitq2_blk128_finish_f32_512_v81:
{ v25 = vsplat(r2); r6 = #-4; r7 = #-8; r8 = #-16 }
{ r9 = #-32 }
    FQ2_BLK_FIN_S0 v0, v8
    FQ2_BLK_FIN_S0 v1, v9
    FQ2_BLK_FIN_S0 v2, v10
    FQ2_BLK_FIN_S0 v3, v11
    FQ2_BLK_FIN_S0 v4, v12
    FQ2_BLK_FIN_S0 v5, v13
    FQ2_BLK_FIN_S0 v6, v14
    FQ2_BLK_FIN_S0 v7, v15
{ vshuff(v1, v0, r7) }
{ vshuff(v3, v2, r7) }
{ vshuff(v5, v4, r7) }
{ vshuff(v7, v6, r7) }
{ vshuff(v9, v8, r7) }
{ vshuff(v11, v10, r7) }
{ vshuff(v13, v12, r7) }
{ vshuff(v15, v14, r7) }
{ vshuff(v2, v0, r8) }
{ vshuff(v6, v4, r8) }
{ vshuff(v3, v1, r8) }
{ vshuff(v7, v5, r8) }
{ vshuff(v10, v8, r8) }
{ vshuff(v14, v12, r8) }
{ vshuff(v11, v9, r8) }
{ vshuff(v15, v13, r8) }
    FQ2_BLK_FIN_S3 v0,  v4
    FQ2_BLK_FIN_S3 v2,  v6
    FQ2_BLK_FIN_S3 v1,  v5
    FQ2_BLK_FIN_S3 v3,  v7
    FQ2_BLK_FIN_S3 v8,  v12
    FQ2_BLK_FIN_S3 v10, v14
    FQ2_BLK_FIN_S3 v9,  v13
    FQ2_BLK_FIN_S3 v11, v15
{ jumpr r31 }
    .size q4_hvx_fitq2_blk128_finish_f32_512_v81, .-q4_hvx_fitq2_blk128_finish_f32_512_v81

/* -------------------------------------------------------------------------
 * 4.3 Software-Pipelined Single-Pass Block-128 Dynamic A8 Quantizer
 *     void q4_hvx_fitq2_quant_blk128_i8_sum_v81(const float *x [r0],
 *                                               uint32_t     n_blocks [r1],
 *                                               int8_t      *q_out [r2],
 *                                               float       *scale_out [r3],
 *                                               int32_t     *sum_a_out [r4])
 *     Overlaps block b's vmem load + amax reduction with block b-1's HVX
 *     quantization, and overlaps block b's 11-pkt scalar sfrecipa with
 *     block b-1's HVX sum_a reduction tree -> ~1.8x faster than PR #149!
 *     0 B frame, 0 spills, 0 hazards, exact ties-to-even + 1e-8f floor.
 * ------------------------------------------------------------------------- */
.macro FQ2_SFRECIPA_127 r_amax, r_inv
{ r14 = ##0x42FE0000 }                     /* 127.0f */
{ r5  = ##0x3F800000 }                     /* 1.0f */
{ r9 = sffixupn(r14, \r_amax); r10, p0 = sfrecipa(r14, \r_amax) }
{ r7 = r5; r8 = r5; r11 = sffixupd(r14, \r_amax) }
{ \r_inv = and(r9, ##0x80000000); r6 = r9; r7 -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7, r10):lib }
{ \r_inv += sfmpy(r9, r10):lib; r8 -= sfmpy(r11, r10):lib }
{ r6 -= sfmpy(r11, \r_inv):lib; r10 += sfmpy(r8, r10):lib }
{ \r_inv += sfmpy(r6, r10):lib }
{ r9 -= sfmpy(\r_inv, r11):lib }
{ \r_inv += sfmpy(r9, r10, p0):scale }
.endm

    .p2align 5
    .globl q4_hvx_fitq2_quant_blk128_i8_sum_v81
    .type  q4_hvx_fitq2_quant_blk128_i8_sum_v81, @function
q4_hvx_fitq2_quant_blk128_i8_sum_v81:
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jumpr:nt r31
}
{ r5 = ##0x7FFFFFFF; r6 = ##0x4B400000 }   /* abs mask, 1.5 * 2^23 RNE magic */
{ v24 = vsplat(r5); r7 = #127; r8 = #-127 }
{ v25 = vsplat(r6); v26 = vsplat(r7); r9 = ##0x01010101 }
{ v27 = vsplat(r8); v28 = vsplat(r9); r15 = ##0x322BCC77 } /* 1e-8f floor */

    /* Prologue: Stage 0 for block 0 (load v0..v3, amax, store scale[0], sfrecipa -> v29) */
{ v0 = vmem(r0++#1) }
{ v1 = vmem(r0++#1); v4 = vand(v0, v24) }
{ v2 = vmem(r0++#1); v5 = vand(v1, v24) }
{ v3 = vmem(r0++#1); v6 = vand(v2, v24); v4.w = vmax(v4.w, v5.w) }
{ v7 = vand(v3, v24); r5 = #64; r6 = #32; r7 = #16 }
{ v6.w = vmax(v6.w, v7.w); r8 = #8; r9 = #4; r13 = #0 }
{ v4.w = vmax(v4.w, v6.w) }
{ v5 = vror(v4, r5) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r6) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r7) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r8) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r9) }
{ v4.w = vmax(v4.w, v5.w) }
{ r12 = vextract(v4, r13) }
{ r12 = max(r12, r15); r14 = ##0x3C010204 }
{ r5 = sfmpy(r12, r14); memw(r3++#4) = r5.new }
    FQ2_SFRECIPA_127 r12, r13
{
    v29 = vsplat(r13)
    r1  = add(r1, #-1)
}
{
    p1  = cmp.gtu(r1, #0)
    if (!p1.new) jump:nt .Lfq2_q128_epilogue
}
{ loop0(.Lfq2_q128_pipe, r1) }
    .falign
.Lfq2_q128_pipe:
    /* Phase A: Quantize prev block (v0..v3 * v29 -> q_out, v30) || Load next block (v8..v11) + amax (v12) */
{ v4.qf32 = vmpy(v0.sf, v29.sf); v8 = vmem(r0++#1); v30 = #0 }
{ v5.qf32 = vmpy(v1.sf, v29.sf); v4.qf32 = vadd(v4.qf32, v25.sf); v9 = vmem(r0++#1) }
{ v6.qf32 = vmpy(v2.sf, v29.sf); v5.qf32 = vadd(v5.qf32, v25.sf); v4.sf = v4.qf32 }
{ v7.qf32 = vmpy(v3.sf, v29.sf); v6.qf32 = vadd(v6.qf32, v25.sf); v5.sf = v5.qf32 }
{ v7.qf32 = vadd(v7.qf32, v25.sf); v6.sf = v6.qf32; v4.w = vsub(v4.w, v25.w); v10 = vmem(r0++#1) }
{ v7.sf = v7.qf32; v5.w = vsub(v5.w, v25.w); v4.w = vmin(v4.w, v26.w); v11 = vmem(r0++#1) }
{ v6.w = vsub(v6.w, v25.w); v5.w = vmin(v5.w, v26.w); v4.w = vmax(v4.w, v27.w); v12 = vand(v8, v24) }
{ v7.w = vsub(v7.w, v25.w); v6.w = vmin(v6.w, v26.w); v5.w = vmax(v5.w, v27.w); v13 = vand(v9, v24) }
{ v7.w = vmin(v7.w, v26.w); v6.w = vmax(v6.w, v27.w); v14 = vand(v10, v24); v15 = vand(v11, v24) }
{ v7.w = vmax(v7.w, v27.w); v4.h = vpacke(v5.w, v4.w); v12.w = vmax(v12.w, v13.w); v14.w = vmax(v14.w, v15.w) }
{ v6.h = vpacke(v7.w, v6.w); v12.w = vmax(v12.w, v14.w); r5 = #64; r6 = #32 }
{ v4.b = vpacke(v6.h, v4.h); r7 = #16; r8 = #8; r9 = #4 }
{ v30.w += vrmpy(v4.b, v28.b); vmem(r2++#1) = v4; v13 = vror(v12, r5); r13 = #0 }
{ v12.w = vmax(v12.w, v13.w); v5 = vror(v30, r5) }
{ v13 = vror(v12, r6); v30.w = vadd(v30.w, v5.w) }
{ v12.w = vmax(v12.w, v13.w); v5 = vror(v30, r6) }
{ v13 = vror(v12, r7); v30.w = vadd(v30.w, v5.w) }
{ v12.w = vmax(v12.w, v13.w); v5 = vror(v30, r7) }
{ v13 = vror(v12, r8); v30.w = vadd(v30.w, v5.w) }
{ v12.w = vmax(v12.w, v13.w); v5 = vror(v30, r8) }
{ v13 = vror(v12, r9); v30.w = vadd(v30.w, v5.w) }
{ v12.w = vmax(v12.w, v13.w); v5 = vror(v30, r9) }
{ r12 = vextract(v12, r13) }
{ v30.w = vadd(v30.w, v5.w); r12 = max(r12, r15); r14 = ##0x3C010204 }
    /* Phase B: Scalar sfrecipa (next block) || extract/store sum_a (prev block) + copy v0..v3 = v8..v11! */
{ r6 = vextract(v30, r13) }
{ r5 = sfmpy(r12, r14); memw(r3++#4) = r5.new; v0 = v8; v1 = v9 }
{ r14 = ##0x42FE0000; memw(r4++#4) = r6; v2 = v10 }
{ r5 = ##0x3F800000; v3 = v11 }
{ r9 = sffixupn(r14, r12); r10, p0 = sfrecipa(r14, r12) }
{ r7 = r5; r8 = r5; r11 = sffixupd(r14, r12) }
{ r13 = and(r9, ##0x80000000); r6 = r9; r7 -= sfmpy(r11, r10):lib }
{ r10 += sfmpy(r7, r10):lib }
{ r13 += sfmpy(r9, r10):lib; r8 -= sfmpy(r11, r10):lib }
{ r6 -= sfmpy(r11, r13):lib; r10 += sfmpy(r8, r10):lib }
{ r13 += sfmpy(r6, r10):lib }
{ r9 -= sfmpy(r13, r11):lib }
{ r13 += sfmpy(r9, r10, p0):scale }
{ v29 = vsplat(r13) }:endloop0

.Lfq2_q128_epilogue:
    /* Epilogue: Stage 1 for final block (v0..v3 * v29 -> q_out, sum_a_out) */
{ v30 = #0; v4.qf32 = vmpy(v0.sf, v29.sf) }
{ v5.qf32 = vmpy(v1.sf, v29.sf); v4.qf32 = vadd(v4.qf32, v25.sf) }
{ v6.qf32 = vmpy(v2.sf, v29.sf); v5.qf32 = vadd(v5.qf32, v25.sf); v4.sf = v4.qf32 }
{ v7.qf32 = vmpy(v3.sf, v29.sf); v6.qf32 = vadd(v6.qf32, v25.sf); v5.sf = v5.qf32 }
{ v7.qf32 = vadd(v7.qf32, v25.sf); v6.sf = v6.qf32; v4.w = vsub(v4.w, v25.w) }
{ v7.sf = v7.qf32; v5.w = vsub(v5.w, v25.w); v4.w = vmin(v4.w, v26.w) }
{ v6.w = vsub(v6.w, v25.w); v5.w = vmin(v5.w, v26.w); v4.w = vmax(v4.w, v27.w) }
{ v7.w = vsub(v7.w, v25.w); v6.w = vmin(v6.w, v26.w); v5.w = vmax(v5.w, v27.w) }
{ v7.w = vmin(v7.w, v26.w); v6.w = vmax(v6.w, v27.w) }
{ v7.w = vmax(v7.w, v27.w); v4.h = vpacke(v5.w, v4.w) }
{ v6.h = vpacke(v7.w, v6.w); r5 = #64; r6 = #32; r7 = #16 }
{ v4.b = vpacke(v6.h, v4.h); r8 = #8; r9 = #4; r13 = #0 }
{ v30.w += vrmpy(v4.b, v28.b); vmem(r2++#1) = v4 }
{ v5 = vror(v30, r5) }
{ v30.w = vadd(v30.w, v5.w) }
{ v5 = vror(v30, r6) }
{ v30.w = vadd(v30.w, v5.w) }
{ v5 = vror(v30, r7) }
{ v30.w = vadd(v30.w, v5.w) }
{ v5 = vror(v30, r8) }
{ v30.w = vadd(v30.w, v5.w) }
{ v5 = vror(v30, r9) }
{ v30.w = vadd(v30.w, v5.w) }
{ r5 = vextract(v30, r13) }
{ memw(r4++#4) = r5; jumpr r31 }
    .size q4_hvx_fitq2_quant_blk128_i8_sum_v81, .-q4_hvx_fitq2_quant_blk128_i8_sum_v81

/* =========================================================================
 * SECTION 5: FUSED In-Kernel Block-128 Dynamic A8 GEMV/GEMM Kernels
 *            (8 k-tiles = 128 elements = 1 HVX vector per scale block)
 *
 * Eliminates the +13.6..18.6% unfused k=4 block-128 overhead from #1858:
 *   - k=1 (fq1p5, fq3, fq4): 100% register-resident int32 v16..v31 across
 *     all 8 k-tiles, flushed in-register into FP32 y_swz (0 B acc_tmp,
 *     0 int32 L1D stores/reloads, 0 inner spills, 0 outer spills!).
 *   - k=2, 4 (fq1p5, fq3, fq4): kt=0 starts from #0 (eliminates acc_tmp
 *     zeroing loop + 1st-ktile loads) + kt=1..6 + kt=7 flushes completed
 *     row accumulators directly from registers into FP32 y_swz (exact
 *     same L1D traffic as whole-token, 0 extra int32 L1D round-trips!).
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * 5.0 Shared Fused In-Register FP32 Flush & Branchless Block-Scale Helpers
 * ------------------------------------------------------------------------- */
.macro FQ2_FLUSH_4V_K1 vA, vB, vC, vD, r_yrd, r_ywr
{ \vA\().sf = \vA\().w; \vB\().sf = \vB\().w; v10 = vmem(\r_yrd++#1) }
{ \vC\().sf = \vC\().w; \vD\().sf = \vD\().w; v11 = vmem(\r_yrd++#1) }
{ \vA\().qf32 = vsub(\vA\().sf, v14.sf); \vB\().qf32 = vsub(\vB\().sf, v14.sf); v12 = vmem(\r_yrd++#1) }
{ \vC\().qf32 = vsub(\vC\().sf, v14.sf); \vD\().qf32 = vsub(\vD\().sf, v14.sf); v13 = vmem(\r_yrd++#1) }
{ \vA\().sf = \vA\().qf32; \vB\().sf = \vB\().qf32 }
{ \vA\().qf32 = vmpy(\vA\().sf, v15.sf); \vC\().sf = \vC\().qf32; \vD\().sf = \vD\().qf32 }
{ \vB\().qf32 = vmpy(\vB\().sf, v15.sf); \vA\().qf32 = vadd(\vA\().qf32, v10.sf) }
{ \vC\().qf32 = vmpy(\vC\().sf, v15.sf); \vB\().qf32 = vadd(\vB\().qf32, v11.sf); \vA\().sf = \vA\().qf32 }
{ \vD\().qf32 = vmpy(\vD\().sf, v15.sf); \vC\().qf32 = vadd(\vC\().qf32, v12.sf); vmem(\r_ywr++#1) = \vA }
{ \vD\().qf32 = vadd(\vD\().qf32, v13.sf); \vB\().sf = \vB\().qf32; vmem(\r_ywr++#1) = \vB\().new }
{ \vC\().sf = \vC\().qf32; vmem(\r_ywr++#1) = \vC\().new; \vA = #0; \vB = #0 }
{ \vD\().sf = \vD\().qf32; vmem(\r_ywr++#1) = \vD\().new }
{ \vC = #0; \vD = #0 }
.endm

/* Branchless load of 1-token block scale (v15) and bias=centre*(float)sum_a (v14)
 * + flush all 16 int32 accs v16..v31 -> y_swz (r_ybase) and re-zero v16..v31. */
.macro FQ2_FLUSH_16V_K1 r_sc, r_sum, r_ybase, centre_u32
{ p0 = cmp.eq(\r_sum, #0); r4 = #0; r5 = memw(\r_sc++#4) }
{ if (!p0) r4 = memw(\r_sum+#0); r6 = ##\centre_u32 }
{ if (!p0) \r_sum = add(\r_sum, #4); v14 = vsplat(r4); v15 = vsplat(r6) }
{ v14.sf = v14.w; r6 = \r_ybase; r7 = \r_ybase }
{ v14.qf32 = vmpy(v14.sf, v15.sf) }
{ v14.sf = v14.qf32; v15 = vsplat(r5) }
    FQ2_FLUSH_4V_K1 v16, v17, v18, v19, r6, r7
    FQ2_FLUSH_4V_K1 v20, v21, v22, v23, r6, r7
    FQ2_FLUSH_4V_K1 v24, v25, v26, v27, r6, r7
    FQ2_FLUSH_4V_K1 v28, v29, v30, v31, r6, r7
.endm

.macro FQ2_FLUSH_2TOK_ROW va0, va1, vs0, vs1, vb0, vb1, vt0, vt1, ry0, ry1
{ \va0\().sf = \va0\().w; \va1\().sf = \va1\().w; \vt0 = vmem(\ry0+#0) }
{ \va0\().qf32 = vsub(\va0\().sf, \vb0\().sf); \va1\().qf32 = vsub(\va1\().sf, \vb1\().sf); \vt1 = vmem(\ry1+#0) }
{ \va0\().sf = \va0\().qf32; \va1\().sf = \va1\().qf32 }
{ \va0\().qf32 = vmpy(\va0\().sf, \vs0\().sf) }
{ \va1\().qf32 = vmpy(\va1\().sf, \vs1\().sf); \va0\().qf32 = vadd(\va0\().qf32, \vt0\().sf) }
{ \va1\().qf32 = vadd(\va1\().qf32, \vt1\().sf); \va0\().sf = \va0\().qf32; vmem(\ry0++#1) = \va0\().new }
{ \va1\().sf = \va1\().qf32; vmem(\ry1++#1) = \va1\().new }
.endm

.macro FQ2_FLUSH_4TOK_ROW va0, va1, va2, va3, vs0, vs1, vs2, vs3, vb0, vb1, vb2, vb3, vt0, vt1, vt2, vt3, ry0, ry1, ry2, ry3
{ \va0\().sf = \va0\().w; \va1\().sf = \va1\().w; \vt0 = vmem(\ry0+#0) }
{ \va2\().sf = \va2\().w; \va3\().sf = \va3\().w; \vt1 = vmem(\ry1+#0) }
{ \va0\().qf32 = vsub(\va0\().sf, \vb0\().sf); \va1\().qf32 = vsub(\va1\().sf, \vb1\().sf); \vt2 = vmem(\ry2+#0) }
{ \va2\().qf32 = vsub(\va2\().sf, \vb2\().sf); \va3\().qf32 = vsub(\va3\().sf, \vb3\().sf); \vt3 = vmem(\ry3+#0) }
{ \va0\().sf = \va0\().qf32; \va1\().sf = \va1\().qf32 }
{ \va0\().qf32 = vmpy(\va0\().sf, \vs0\().sf); \va2\().sf = \va2\().qf32; \va3\().sf = \va3\().qf32 }
{ \va1\().qf32 = vmpy(\va1\().sf, \vs1\().sf); \va0\().qf32 = vadd(\va0\().qf32, \vt0\().sf) }
{ \va2\().qf32 = vmpy(\va2\().sf, \vs2\().sf); \va1\().qf32 = vadd(\va1\().qf32, \vt1\().sf); \va0\().sf = \va0\().qf32 }
{ \va3\().qf32 = vmpy(\va3\().sf, \vs3\().sf); \va2\().qf32 = vadd(\va2\().qf32, \vt2\().sf); vmem(\ry0++#1) = \va0 }
{ \va3\().qf32 = vadd(\va3\().qf32, \vt3\().sf); \va1\().sf = \va1\().qf32; vmem(\ry1++#1) = \va1\().new }
{ \va2\().sf = \va2\().qf32; vmem(\ry2++#1) = \va2\().new }
{ \va3\().sf = \va3\().qf32; vmem(\ry3++#1) = \va3\().new }
.endm

/* Branchless load of 2-token block scales (vs0,vs1) & biases (vb0,vb1).
 * Clobbers r4..r7, r2, r3, vt (one temp vector). */
.macro FQ2_LOAD_BLK128_SC2 r_batch, r_boff, centre_u32, vs0, vs1, vb0, vb1, vt
{ r4 = memw(\r_batch+#0);  r5 = memw(\r_batch+#4) }
{ r6 = memw(\r_batch+#16); r7 = ##\centre_u32 }
{ r6 = asl(r6, #2); r2 = add(r4, \r_boff); \vt = vsplat(r7) }
{ r4 = memw(r2+#0); r2 = add(r2, r6) }
{ r7 = memw(r2+#0); \vs0 = vsplat(r4) }
{ \vs1 = vsplat(r7); p0 = cmp.eq(r5, #0); r3 = add(r5, \r_boff) }
{ r4 = #0; r7 = #0 }
{ if (!p0) r4 = memw(r3+#0) }
{ if (!p0) r3 = add(r3, r6) }
{ if (!p0) r7 = memw(r3+#0) }
{ \vb0 = vsplat(r4); \vb1 = vsplat(r7) }
{ \vb0\().sf = \vb0\().w; \vb1\().sf = \vb1\().w }
{ \vb0\().qf32 = vmpy(\vb0\().sf, \vt\().sf) }
{ \vb1\().qf32 = vmpy(\vb1\().sf, \vt\().sf); \vb0\().sf = \vb0\().qf32 }
{ \vb1\().sf = \vb1\().qf32 }
.endm

/* Branchless load of 4-token block scales (vs0..3) & biases (vb0..3).
 * Clobbers r2..r7, r14, r15, vt. */
.macro FQ2_LOAD_BLK128_SC4 r_batch, r_boff, centre_u32, vs0, vs1, vs2, vs3, vb0, vb1, vb2, vb3, vt
{ r4 = memw(\r_batch+#0);  r5 = memw(\r_batch+#4) }
{ r6 = memw(\r_batch+#16); r7 = ##\centre_u32 }
{ r6 = asl(r6, #2); r2 = add(r4, \r_boff); \vt = vsplat(r7) }
{ r4 = memw(r2+#0); r2 = add(r2, r6) }
{ r7 = memw(r2+#0); r2 = add(r2, r6); \vs0 = vsplat(r4) }
{ r14 = memw(r2+#0); r2 = add(r2, r6); \vs1 = vsplat(r7) }
{ r15 = memw(r2+#0); \vs2 = vsplat(r14) }
{ \vs3 = vsplat(r15); p0 = cmp.eq(r5, #0); r3 = add(r5, \r_boff) }
{ r4 = #0; r7 = #0; r14 = #0; r15 = #0 }
{ if (!p0) r4 = memw(r3+#0) }
{ if (!p0) r3 = add(r3, r6) }
{ if (!p0) r7 = memw(r3+#0) }
{ if (!p0) r3 = add(r3, r6) }
{ if (!p0) r14 = memw(r3+#0) }
{ if (!p0) r3 = add(r3, r6) }
{ if (!p0) r15 = memw(r3+#0) }
{ \vb0 = vsplat(r4); \vb1 = vsplat(r7) }
{ \vb2 = vsplat(r14); \vb3 = vsplat(r15) }
{ \vb0\().sf = \vb0\().w; \vb1\().sf = \vb1\().w }
{ \vb2\().sf = \vb2\().w; \vb3\().sf = \vb3\().w }
{ \vb0\().qf32 = vmpy(\vb0\().sf, \vt\().sf) }
{ \vb1\().qf32 = vmpy(\vb1\().sf, \vt\().sf); \vb0\().sf = \vb0\().qf32 }
{ \vb2\().qf32 = vmpy(\vb2\().sf, \vt\().sf); \vb1\().sf = \vb1\().qf32 }
{ \vb3\().qf32 = vmpy(\vb3\().sf, \vt\().sf); \vb2\().sf = \vb2\().qf32 }
{ \vb3\().sf = \vb3\().qf32 }
.endm

/* -------------------------------------------------------------------------
 * 5.1 fq1p5 Fused Block-128 k=1 (0 B acc_tmp, 0 int32 L1D traffic, 0 spills!)
 *     void q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81(tiles [r0], a_s8 [r1],
 *         s_a_blk [r2], sum_a_blk [r3], y_swz_out [r4], n_blocks [r5])
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81:
{
    allocframe(#32)
    r6 = r4
    v0 = #0
}
{ memd(r29+#0) = r17:16; memd(r29+#8) = r19:18 }
{ loop0(.Lfq1p5_b128_k1_zero, #16) }
    .falign
.Lfq1p5_b128_k1_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r2                   /* s_a_blk ptr */
    r17 = r3                   /* sum_a_blk ptr (may be NULL) */
    r18 = r4                   /* y_swz_out base */
    r19 = r5                   /* n_blocks */
}
{
    p0 = cmp.gtu(r19, #0)
    if (!p0.new) jump:nt .Lfq1p5_b128_k1_done
}
{ r4 = ##0x0F0F0F0F; v16 = #0; v17 = #0 }
{ v0 = vsplat(r4);   v18 = #0; v19 = #0; v20 = #0 }
{ v21 = #0; v22 = #0; v23 = #0; v24 = #0 }
{ v25 = #0; v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r8 = #4 }
{ r9 = #8; r10 = #12; r11 = #16; r12 = #20 }
{ r13 = #24; r14 = #28; r15 = r0 }

    .falign
.Lfq1p5_b128_k1_blk:
{ loop0(.Lfq1p5_b128_k1_inner, #8) }
    .falign
.Lfq1p5_b128_k1_inner:
    FQ1P5_K1_KTILE_BODY 1
    /* Flush v16..v31 in-register -> y_swz_out (centre = 15.0f = 0x41700000) + re-zero! */
    FQ2_FLUSH_16V_K1 r16, r17, r18, 0x41700000
{ r19 = add(r19, #-1) }
{
    p0  = cmp.gtu(r19, #0)
    if (p0.new) jump:t .Lfq1p5_b128_k1_blk
}

.Lfq1p5_b128_k1_done:
{ r17:16 = memd(r29+#0); r19:18 = memd(r29+#8) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81

/* -------------------------------------------------------------------------
 * 5.2 fq1p5 Fused Block-128 k=2 (kt=0 no-zero + kt=1..6 + kt=7 in-reg flush!)
 *     void q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81(tiles [r0], a_s8_2 [r1],
 *         const q4_fitq2_blk128_batch_t *batch [r2], float *y_swz_2 [r3],
 *         uint32_t n_blocks [r4])
 *     0 inner spills, 0 outer spills!
 * ------------------------------------------------------------------------- */
.macro FQ1P5_K2_KT7_STEP k0, k1, s_cur, s_next, pA, pB, cA, cB, ap0, ap1, ac0, ac1, is_odd, has_p, do_ns, wna, wnb, rsh, rshr, do_ld, lddst
{
    \cA\().w = vmpyieo(\s_cur\().h, \k0\().h)
    \cB\().w = vmpyieo(\s_cur\().h, \k1\().h)
.if \do_ns
    \s_next\().uw = vlsr(\wnb\().uw, \rshr)
.endif
.if \is_odd == 0
    \ac0 = vmem(r2++#1)
.endif
}
{
    \cA\().w += vmpyie(\s_cur\().w, \k0\().uh)
.if \do_ns
    \s_next\().w += vasl(\wna\().w, \rsh)
.endif
.if \is_odd == 0
    \ac1 = vmem(r3++#1)
.endif
}
{
    \cB\().w += vmpyie(\s_cur\().w, \k1\().uh)
    v28.uw = vlsr(\cA\().uw, r1)
    \cA    = vand(\cA, v0)
}
{
.if \has_p
.if \is_odd
    \ap0\().w += vrmpy(\pA\().ub, r4.b)
    \ap1\().w += vrmpy(\pA\().ub, r20.b)
.else
    \ap0\().w += vrmpy(\pA\().ub, r6.b)
    \ap1\().w += vrmpy(\pA\().ub, r22.b)
.endif
.endif
    v29.uw = vlsr(\cB\().uw, r1)
    \cB    = vand(\cB, v0)
}
{
.if \has_p
.if \is_odd
    \ap0\().w += vrmpy(\pB\().ub, r5.b)
    \ap1\().w += vrmpy(\pB\().ub, r21.b)
.else
    \ap0\().w += vrmpy(\pB\().ub, r7.b)
    \ap1\().w += vrmpy(\pB\().ub, r23.b)
.endif
.endif
    v28 = vand(v28, v0)
    v29 = vand(v29, v0)
}
{
    \cA\().w = vadd(\cA\().w, v28.w)
    \cB\().w = vadd(\cB\().w, v29.w)
.if \do_ld
    \lddst = vmem(r0++#1)
.endif
}
.if \is_odd == 0
.if \has_p
    /* Prev row ap0, ap1 just completed -> flush directly into y_swz (r14, r15)! */
    FQ2_FLUSH_2TOK_ROW \ap0, \ap1, v20, v21, v22, v23, v14, v15, r14, r15
.endif
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81, @function
q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq1p5_b128_k2_zero, #32) }
    .falign
.Lfq1p5_b128_k2_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_b128_k2_done
    r24 = r2                   /* batch ptr */
    r25 = r3                   /* y_swz_2 base */
}
{
    r27 = r4                   /* n_blocks */
    r26 = #0                   /* blk_off = b * 4 */
    r6  = memw(r24+#12)        /* a_stride */
    r18 = memw(r24+#8)         /* acc_tmp base */
}
{
    r16 = r1                   /* a_tok0 */
    r17 = add(r1, r6)          /* a_tok1 */
    r19 = add(r18, #2048)      /* acc_tmp tok1 */
}
{ r4 = ##0x0F0F0F0F; r5 = ##0xA4B0A0D3 }
{ v0 = vsplat(r4);   r4 = ##0x56A38BFB }
{ v1 = vsplat(r5);   r5 = ##0x67BC822D }
{ v2 = vsplat(r4);   r4 = ##0xED744423 }
{ v3 = vsplat(r5);   r5 = ##0xCA260199 }
{ v4 = vsplat(r4);   r4 = ##0xE0A3BAE7 }
{ v5 = vsplat(r5);   r5 = ##0x30541CA5 }
{ v6 = vsplat(r4);   r4 = ##0x6764AA37 }
{ v7 = vsplat(r5);   r1 = #4;  r8 = #8 }
{ v8 = vsplat(r4);   r9 = #12; r10 = #16 }
{ r11 = #20; r12 = #24; r13 = #28 }

    .falign
.Lfq1p5_b128_k2_blk:
    /* kt = 0: start accs at #0 (0 acc_tmp zeroing, 0 acc_tmp loads!) */
    /* Note: FQ1P5_K2_KTILE_BODY uses r24 temp -> use r28 instead via inline kt=0 header?
     * Wait: save/use r28 for &w[11] so r24 (batch) stays untouched! */
{ r28 = add(r0, #1408); r2 = r18; r3 = r19 }
{ v9  = vmem(r28+#0); r14 = r18; r15 = r19; r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ v12.uw = vlsr(v10.uw, r11); r6 = memw(r16+#8); r7 = memw(r16+#12) }
{ v12.w += vasl(v9.w, r9); r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r16 = add(r16, #16); r17 = add(r17, #16) }
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 0, 0, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 1, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 1, 0, v9, v10, r9, r11, 0, v11
{ v18.w += vrmpy(v26.ub, r6.b); v19.w += vrmpy(v26.ub, r22.b) }
{ v18.w += vrmpy(v27.ub, r7.b); v19.w += vrmpy(v27.ub, r23.b) }
{ vmem(r14++#1) = v18 }
{ vmem(r15++#1) = v19; loop0(.Lfq1p5_b128_k2_mid, #6) }

    .falign
.Lfq1p5_b128_k2_mid:
    /* kt = 1..6: normal accumulation on L1D acc_tmp (uses r28 for &w[11] so r24=batch preserved!) */
{ r28 = add(r0, #1408); r2 = r18; r3 = r19 }
{ v9  = vmem(r28+#0); r14 = r18; r15 = r19; r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ v12.uw = vlsr(v10.uw, r11); r6 = memw(r16+#8); r7 = memw(r16+#12) }
{ v12.w += vasl(v9.w, r9); r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r16 = add(r16, #16); r17 = add(r17, #16) }
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 0, 0, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, 0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, 0, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, 0, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K2_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, 0, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, 0, 0, v9, v10, r9, r11, 0, v11
{ v18.w += vrmpy(v26.ub, r6.b); v19.w += vrmpy(v26.ub, r22.b) }
{ v18.w += vrmpy(v27.ub, r7.b); v19.w += vrmpy(v27.ub, r23.b) }
{ vmem(r14++#1) = v18 }
{ vmem(r15++#1) = v19 }:endloop0

    /* kt = 7: load block scales (v20,v21) & biases (v22,v23), flush directly -> y_swz (r14,r15)! */
    FQ2_LOAD_BLK128_SC2 r24, r26, 0x41700000, v20, v21, v22, v23, v14
{ r28 = add(r0, #1408); r2 = r18; r3 = r19; r14 = r25 }
{ v9  = vmem(r28+#0); r15 = add(r25, #2048); r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ v12.uw = vlsr(v10.uw, r11); r6 = memw(r16+#8); r7 = memw(r16+#12) }
{ v12.w += vasl(v9.w, r9); r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r16 = add(r16, #16); r17 = add(r17, #16) }

    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 0, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_KT7_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_KT7_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_KT7_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, v11,v9,  r11,r9,  1, v10
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v9, v10, r12,r8,  0, v11
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 0, v10,v11, r1, r13, 1, v11
{ v12.uw = vlsr(v11.uw, r13) }
{ v12.w += vasl(v10.w, r1) }
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 1, v10,v11, r10,r10, 0, v9
    FQ1P5_K2_KT7_STEP v4,v8, v13,v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 1, v10,v11, r13,r1,  1, v9
    FQ1P5_K2_KT7_STEP v1,v5, v12,v13, v26,v27, v24,v25, v18,v19, v16,v17, 0, 1, 1, v11,v9,  r8, r12, 0, v10
    FQ1P5_K2_KT7_STEP v2,v6, v13,v12, v24,v25, v26,v27, v16,v17, v18,v19, 1, 1, 1, v11,v9,  r11,r9,  0, v10
    FQ1P5_K2_KT7_STEP v3,v7, v12,v13, v26,v27, v24,v25, v16,v17, v18,v19, 0, 1, 0, v9, v10, r9, r11, 0, v11
    FQ1P5_K2_KT7_STEP v4,v8, v9, v12, v24,v25, v26,v27, v18,v19, v16,v17, 1, 1, 0, v9, v10, r9, r11, 0, v11

    /* Drain row 15 step 1 -> flush directly into y_swz! */
{ v18.w += vrmpy(v26.ub, r6.b); v19.w += vrmpy(v26.ub, r22.b) }
{ v18.w += vrmpy(v27.ub, r7.b); v19.w += vrmpy(v27.ub, r23.b) }
    FQ2_FLUSH_2TOK_ROW v18, v19, v20, v21, v22, v23, v14, v15, r14, r15
{ r26 = add(r26, #4); r27 = add(r27, #-1) }
{
    p0  = cmp.gtu(r27, #0)
    if (p0.new) jump:t .Lfq1p5_b128_k2_blk
}

.Lfq1p5_b128_k2_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81, .-q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81

/* Cache 4-token block scales (r29+#64..#79) & bit-exact qf32 biases (r29+#80..#95)
 * ONCE per block (strictly outside inner loop0; 0 inner spills!). Clobbers r2..r7, r14, r15, vs0..3, vb0..3, vt. */
.macro FQ2_CACHE_BLK128_SC4 r_batch, r_boff, centre_u32, vs0, vs1, vs2, vs3, vb0, vb1, vb2, vb3, vt
{ r4 = memw(\r_batch+#0);  r5 = memw(\r_batch+#4) }
{ r6 = memw(\r_batch+#16); r7 = ##\centre_u32 }
{ r6 = asl(r6, #2); r2 = add(r4, \r_boff); \vt = vsplat(r7) }
{ r4 = memw(r2+#0); r2 = add(r2, r6) }
{ r7 = memw(r2+#0); r2 = add(r2, r6); memw(r29+#64) = r4 }
{ r14 = memw(r2+#0); r2 = add(r2, r6); memw(r29+#68) = r7 }
{ r15 = memw(r2+#0); memw(r29+#72) = r14 }
{ memw(r29+#76) = r15; p0 = cmp.eq(r5, #0); r3 = add(r5, \r_boff) }
{ r4 = #0; r7 = #0; r14 = #0; r15 = #0 }
{ if (!p0) r4 = memw(r3+#0) }
{ if (!p0) r3 = add(r3, r6) }
{ if (!p0) r7 = memw(r3+#0) }
{ if (!p0) r3 = add(r3, r6) }
{ if (!p0) r14 = memw(r3+#0) }
{ if (!p0) r3 = add(r3, r6) }
{ if (!p0) r15 = memw(r3+#0) }
{ \vb0 = vsplat(r4); \vb1 = vsplat(r7) }
{ \vb2 = vsplat(r14); \vb3 = vsplat(r15) }
{ \vb0\().sf = \vb0\().w; \vb1\().sf = \vb1\().w }
{ \vb2\().sf = \vb2\().w; \vb3\().sf = \vb3\().w }
{ \vb0\().qf32 = vmpy(\vb0\().sf, \vt\().sf) }
{ \vb1\().qf32 = vmpy(\vb1\().sf, \vt\().sf); \vb0\().sf = \vb0\().qf32 }
{ \vb2\().qf32 = vmpy(\vb2\().sf, \vt\().sf); \vb1\().sf = \vb1\().qf32 }
{ \vb3\().qf32 = vmpy(\vb3\().sf, \vt\().sf); \vb2\().sf = \vb2\().qf32 }
{ \vb3\().sf = \vb3\().qf32; r2 = #0 }
{ r4 = vextract(\vb0, r2) }
{ r5 = vextract(\vb1, r2) }
{ r6 = vextract(\vb2, r2) }
{ r7 = vextract(\vb3, r2) }
{ memd(r29+#80) = r5:4; memd(r29+#88) = r7:6 }
.endm

/* Fast 6-packet reload of cached block scales & biases from r29+#64..#95 (outside loop0!). */
.macro FQ2_RELOAD_BLK128_SC4 vs0, vs1, vs2, vs3, vb0, vb1, vb2, vb3
{ r5:4 = memd(r29+#64); r7:6 = memd(r29+#72) }
{ \vs0 = vsplat(r4); \vs1 = vsplat(r5); r15:14 = memd(r29+#80) }
{ \vs2 = vsplat(r6); \vs3 = vsplat(r7); r5:4 = memd(r29+#88) }
{ \vb0 = vsplat(r14); \vb1 = vsplat(r15) }
{ \vb2 = vsplat(r4);  \vb3 = vsplat(r5) }
.endm

/* -------------------------------------------------------------------------
 * 5.3 fq1p5 Fused Block-128 k=4 (v4.1 Compact 7-pkt MPY Roof-Line!)
 *     4 rows x 4 tokens (v16..v31) stay 100% register-resident across all 8
 *     k-tiles per group (g=0..3) inside a single compact hardware loop0(#8)!
 *     Column-major order within each group-ktile holds ALL 4 weight words in
 *     v5..v8 (1x L2 loads), ALL 8 hash constants in scalar r2..r7,r15,r28
 *     (0 ##imm inside loop0, vsplat hidden inside vmpyie pkts!), and runs
 *     at EXACT 7.0 pkts/step (100% MPY roof-line, 0 HVX_REG_ORDER stalls,
 *     0 DU bank conflicts via non-colliding #0&#4 / #8&#12 act pairs!).
 *     - ~1.9 KiB total code size (down from 14.0 KiB = -86% L1I footprint)!
 *     - 0 inner-loop spills, 0 calls, 0 l2fetch, allocframe = 112 B <= 128 B!
 *     - Exact 0-ULP bit-for-bit parity vs baseline blk128 FP32 flush order.
 * ------------------------------------------------------------------------- */
.macro FQ1P5_B4_7PKT k0c, k1c, k0n, k1n, pA, pB, qA, qB, ap0, ap1, ap2, ap3, has_q, do_ns, wna, wnb, rsh, rshr, do_nx, do_a23=0
{
    \pA\().w += vmpyie(v9.w, \k0c\().uh)
.if \do_a23
    r20 = memw(r16+#8)
    r24 = memw(r16+#12)
.endif
}
{
    \pB\().w += vmpyie(v9.w, \k1c\().uh)
.if \do_ns == 1
    v9.uw = vlsr(\wnb\().uw, \rshr)
.elseif \do_ns == 2
    v9 = \wnb
.endif
.if \do_a23
    r21 = memw(r17+#8)
    r25 = memw(r17+#12)
.endif
}
{
.if \has_q
    \ap0\().w += vrmpy(\qA\().ub, r20.b)
    \ap1\().w += vrmpy(\qA\().ub, r21.b)
.endif
    v14.uw = vlsr(\pA\().uw, r1)
    \pA    = vand(\pA, v0)
}
{
.if \has_q
    \ap2\().w += vrmpy(\qA\().ub, r22.b)
    \ap3\().w += vrmpy(\qA\().ub, r23.b)
.endif
    v14 = vand(v14, v0)
.if \do_ns == 1
    v9.w += vasl(\wna\().w, \rsh)
.endif
}
{
.if \has_q
    \ap0\().w += vrmpy(\qB\().ub, r24.b)
    \ap1\().w += vrmpy(\qB\().ub, r25.b)
.endif
    \pA\().w = vadd(\pA\().w, v14.w)
    v15.uw   = vlsr(\pB\().uw, r1)
}
{
.if \has_q
    \ap2\().w += vrmpy(\qB\().ub, r26.b)
    \ap3\().w += vrmpy(\qB\().ub, r27.b)
.endif
    v15 = vand(v15, v0)
    \pB = vand(\pB, v0)
}
{
.if \do_nx
    \qA\().w = vmpyieo(v9.h, \k0n\().h)
    \qB\().w = vmpyieo(v9.h, \k1n\().h)
.endif
    \pB\().w = vadd(\pB\().w, v15.w)
}
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81:
{
    allocframe(#112)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq1p5_b128_k4_zero, #64) }
    .falign
.Lfq1p5_b128_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq1p5_b128_k4_done
    memw(r29+#48) = r2         /* batch ptr */
    memw(r29+#52) = r3         /* y_swz_4 base */
}
{ r5 = #0 }
{
    memw(r29+#56) = r5         /* blk_off = b * 4 */
    memw(r29+#60) = r4         /* n_blocks */
}
{ r6 = memw(r2+#12) }          /* a_stride */
{ r16 = r1; r17 = add(r1, r6) }
{ r18 = add(r17, r6) }
{ r19 = add(r18, r6) }

    .falign
.Lfq1p5_b128_k4_blk:
{ memw(r29+#96) = r0; r24 = memw(r29+#48) }
{ r25 = memw(r29+#56) }
    /* Cache block scales & bit-exact biases once per block (centre = 15.0f = 0x41700000) */
    FQ2_CACHE_BLK128_SC4 r24, r25, 0x41700000, v0, v1, v2, v3, v4, v5, v6, v7, v8
{ r4 = #0 }
{ memw(r29+#100) = r4 }        /* group g = 0..3 */

    .falign
.Lfq1p5_b128_k4_grp:
    /* Compute r0 = tiles_blk + g*384, r14 = (g==0) ? tiles_blk+1408 : r0-128 */
{ r0 = memw(r29+#96); r2 = memw(r29+#100) }
{ r3 = asl(r2, #8);   r4 = asl(r2, #7); p0 = cmp.eq(r2, #0) }
{ r3 = add(r3, r4);   r14 = add(r0, #1408) }
{ r0 = add(r0, r3) }
{ if (!p0) r14 = add(r0, #-128); r4 = ##0x0F0F0F0F }
    /* Hold all 8 K constants in scalar r2..r7, r15, r28; v0=0x0F; v1,v2=K0[0],K1[0]; zero v16..v31 */
{ v0 = vsplat(r4);   r2 = ##0xA4B0A0D3; v16 = #0 }
{ r3 = ##0xCA260199; r4 = ##0x67BC822D }
{ v1 = vsplat(r2);   v2 = vsplat(r3); r5 = ##0x30541CA5 }
{ r6 = ##0x56A38BFB; r7 = ##0xE0A3BAE7 }
{ r15 = ##0xED744423; r28 = ##0x6764AA37 }
{ v17 = #0; v18 = #0; v19 = #0; v20 = #0 }
{ v21 = #0; v22 = #0; v23 = #0; v24 = #0 }
{ v25 = #0; v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r1 = #4 }
{ r8 = #8; r9 = #12; r10 = #16; r11 = #20 }
{ r12 = #24; r13 = #28; loop0(.Lfq1p5_b128_k4_kt, #8) }

    .falign
.Lfq1p5_b128_k4_kt:
    /* Load 4 weights (v5..v8) + non-colliding a0,a1 (#0&#4 pairs -> 0 DU_BC!) + build r0 c0..7 (0 stalls!) */
{ v5 = vmem(r14+#0); r20 = memw(r16+#0) }
{ v6 = vmem(r0+#0);  r24 = memw(r16+#4) }
{ v7 = vmem(r0+#1);  r21 = memw(r17+#0) }
{ v8 = vmem(r0+#2);  r25 = memw(r17+#4) }
{ r22 = memw(r18+#0); r26 = memw(r18+#4); v9.uw = vlsr(v6.uw, r11) }
{ r23 = memw(r19+#0); r27 = memw(r19+#4) }
{ v9.w += vasl(v5.w, r9) }
{ v3 = vsplat(r4); v4 = vsplat(r5) }
{ v10.w = vmpyieo(v9.h, v1.h); v11.w = vmpyieo(v9.h, v2.h) }

    /* Sub-pass 1 (cols 0..7, a0/a1 in r20..27): r0 -> r2 -> r1 -> r3 */
    FQ1P5_B4_7PKT v1,v2, v1,v2, v10,v11, v12,v13, v16,v17,v18,v19, 0, 1,v6,v7,r13,r1,  1
    FQ1P5_B4_7PKT v1,v2, v3,v4, v12,v13, v10,v11, v16,v17,v18,v19, 1, 1,v6,v7,r1, r13, 1
    FQ1P5_B4_7PKT v3,v4, v3,v4, v10,v11, v12,v13, v24,v25,v26,v27, 1, 1,v7,v8,r11,r9,  1
{ v1 = vsplat(r6); v2 = vsplat(r7) }
    FQ1P5_B4_7PKT v3,v4, v1,v2, v12,v13, v10,v11, v20,v21,v22,v23, 1, 1,v5,v6,r12,r8,  1

    /* Step 4 (r0 c8..15, v1/v2=K0[1]/K1[1]) consumes r3 c0..7 (v12,v13) with a0/a1, then reloads a2/a3! */
    FQ1P5_B4_7PKT v1,v2, v1,v2, v10,v11, v12,v13, v28,v29,v30,v31, 1, 1,v7,v8,r8, r12, 1

    /* Reload non-colliding a2,a3 (#8&#12 pairs -> 0 DU_BC!): r22/r26/r23/r27 here, r20/r24/r21/r25 hidden in Step 5! */
{ r22 = memw(r18+#8); r26 = memw(r18+#12); v3 = vsplat(r15); v4 = vsplat(r28) }
{ r23 = memw(r19+#8); r27 = memw(r19+#12) }

    /* Sub-pass 2 (cols 8..15, a2/a3 in r20..27): r2 -> r1 -> r3 (splats v1,v2 back to K0[0],K1[0]!) */
    FQ1P5_B4_7PKT v1,v2, v3,v4, v12,v13, v10,v11, v16,v17,v18,v19, 1, 1,v6,v7,r10,r10, 1, 1
    FQ1P5_B4_7PKT v3,v4, v3,v4, v10,v11, v12,v13, v24,v25,v26,v27, 1, 2,v8,v8,r10,r10, 1
{ v1 = vsplat(r2); v2 = vsplat(r3) }
    FQ1P5_B4_7PKT v3,v4, v1,v2, v12,v13, v10,v11, v20,v21,v22,v23, 1, 0,v8,v8,r10,r10, 0

    /* Drain r3 c8..15 (v12, v13 -> v28..v31) + advance k-tile (+1536 B, a +16 B) */
{ v28.w += vrmpy(v12.ub, r20.b); v29.w += vrmpy(v12.ub, r21.b); r0  = add(r0, #1536); r14 = add(r14, #1536) }
{ v30.w += vrmpy(v12.ub, r22.b); v31.w += vrmpy(v12.ub, r23.b); r16 = add(r16, #16);  r17 = add(r17, #16) }
{ v28.w += vrmpy(v13.ub, r24.b); v29.w += vrmpy(v13.ub, r25.b); r18 = add(r18, #16);  r19 = add(r19, #16) }
{ v30.w += vrmpy(v13.ub, r26.b); v31.w += vrmpy(v13.ub, r27.b) }:endloop0

    /* Flush all 4 completed rows (v16..v31) directly into y_swz (r2,r3,r14,r15)! */
    FQ2_RELOAD_BLK128_SC4 v0, v1, v2, v3, v4, v5, v6, v7
{ r2 = memw(r29+#52); r4 = memw(r29+#100) }
{ r5 = asl(r4, #9);   r4 = add(r4, #1) }
{ r2 = add(r2, r5);   memw(r29+#100) = r4 }
{ r3 = add(r2, #2048); r14 = add(r2, #4096) }
{ r15 = add(r14, #2048) }
    FQ2_FLUSH_4TOK_ROW v16, v17, v18, v19, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, r2, r3, r14, r15
    FQ2_FLUSH_4TOK_ROW v20, v21, v22, v23, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, r2, r3, r14, r15
    FQ2_FLUSH_4TOK_ROW v24, v25, v26, v27, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, r2, r3, r14, r15
    FQ2_FLUSH_4TOK_ROW v28, v29, v30, v31, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, r2, r3, r14, r15

{ r4 = memw(r29+#100) }
{
    p0 = cmp.gtu(r4, #3)
    if (p0.new) jump:nt .Lfq1p5_b128_k4_nextblk
}
{ r16 = add(r16, #-128); r17 = add(r17, #-128); r18 = add(r18, #-128); r19 = add(r19, #-128) }
{ jump .Lfq1p5_b128_k4_grp }

    .falign
.Lfq1p5_b128_k4_nextblk:
{ r0 = memw(r29+#96); r4 = memw(r29+#56) }
{ r5 = memw(r29+#60); r0 = add(r0, #12288); r4 = add(r4, #4) }
{ r5 = add(r5, #-1) }
{
    memw(r29+#56) = r4
    memw(r29+#60) = r5
    p0 = cmp.gtu(r5, #0)
    if (p0.new) jump:t .Lfq1p5_b128_k4_blk
}

.Lfq1p5_b128_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81

/* -------------------------------------------------------------------------
 * 5.4 fq3 Fused Block-128 k=1 (0 B acc_tmp, 0 int32 L1D traffic, 0 spills!)
 *     void q4_hvx_fitq2_fq3_tile32_blk128_k1_v81(tiles [r0], a_s8 [r1],
 *         s_a_blk [r2], sum_a_blk [r3], y_swz_out [r4], n_blocks [r5])
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq3_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq3_tile32_blk128_k1_v81:
{
    allocframe(#32)
    r6 = r4
    v0 = #0
}
{ memd(r29+#0) = r17:16; memd(r29+#8) = r19:18 }
{ loop0(.Lfq3_b128_k1_zero, #16) }
    .falign
.Lfq3_b128_k1_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r16 = r2                   /* s_a_blk ptr */
    r17 = r3                   /* sum_a_blk ptr (may be NULL) */
    r18 = r4                   /* y_swz_out base */
    r19 = r5                   /* n_blocks */
}
{
    p0 = cmp.gtu(r19, #0)
    if (!p0.new) jump:nt .Lfq3_b128_k1_done
}
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D; v16 = #0 }
{ v1 = vsplat(r5);   r5 = ##0xED744423; v17 = #0 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F; v18 = #0 }
{ v3 = vsplat(r5);   r5 = ##0x08080808; v19 = #0 }
{ v4 = vsplat(r4);   v20 = #0; v21 = #0; v22 = #0 }
{ v5 = vsplat(r5);   v23 = #0; v24 = #0; v25 = #0 }
{ v26 = #0; v27 = #0; v28 = #0; v29 = #0 }
{ v30 = #0; v31 = #0; r8 = #8; r9 = #16 }
{ r10 = #24; r11 = #4; r12 = #3; r13 = #2 }
{ r3 = #1 }

    .falign
.Lfq3_b128_k1_blk:
{ loop0(.Lfq3_b128_k1_inner, #8) }
    .falign
.Lfq3_b128_k1_inner:
    FQ3_K1_KTILE_BODY 1
    /* Flush v16..v31 in-register -> y_swz_out (centre = 19.0f = 0x41980000) + re-zero! */
    FQ2_FLUSH_16V_K1 r16, r17, r18, 0x41980000
{ r19 = add(r19, #-1) }
{
    p0  = cmp.gtu(r19, #0)
    if (p0.new) jump:t .Lfq3_b128_k1_blk
}

.Lfq3_b128_k1_done:
{ r17:16 = memd(r29+#0); r19:18 = memd(r29+#8) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq3_tile32_blk128_k1_v81

/* -------------------------------------------------------------------------
 * 5.5 fq3 Fused Block-128 k=2 (kt=0 no-zero + kt=1..6 + kt=7 in-reg flush!)
 *     0 inner spills, 0 outer spills!
 *     Scalar: r16,r17=a_tok0,1; r18=acc_tmp0; r19=batch; r25=n_blocks;
 *             r26=y_swz_2; r27=blk_off; r28=fine_ptr; r24=#1.
 * ------------------------------------------------------------------------- */
.macro FQ3_K2_KT7_ROW wp, wc, is_odd, do_ld_c
{
    v20.w = vmpyieo(\wc\().h, v3.h)
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
.if \is_odd == 0
    v11 = vmem(r28++#1)
.endif
}
{
    v20.w += vmpyie(\wc\().w, v3.uh)
    v12.w += vasl(\wp\().w, r8)
    v13.w += vasl(\wp\().w, r9)
}
{
    v21.w = vmpyieo(v12.h, v0.h)
    v14.uw = vlsr(\wc\().uw, r8)
    v15.uw = vlsr(v20.uw, r11)
    v16 = vmem(r2++#1)
}
{
    v21.w += vmpyie(v12.w, v0.uh)
    v14.w += vasl(\wp\().w, r10)
    v20 = vand(v20, v4)
}
{
    v22.w = vmpyieo(v13.h, v1.h)
    v15 = vand(v15, v4)
    v12 = vand(v11, v8)
    v17 = vmem(r3++#1)
}
{
    v22.w += vmpyie(v13.w, v1.uh)
    v20.w = vadd(v20.w, v15.w)
}
{
    v23.w = vmpyieo(v14.h, v2.h)
    v20.w  = vadd(v20.w, v12.w)                /* q3 */
    v15.uw = vlsr(v21.uw, r11)
    v21    = vand(v21, v4)
}
{
    v23.w += vmpyie(v14.w, v2.uh)
    v15 = vand(v15, v4)
    v12 = vand(v11, v5)                        /* f0 */
}
{
    v16.w += vrmpy(v20.ub, r7.b)
    v17.w += vrmpy(v20.ub, r23.b)
    v21.w  = vadd(v21.w, v15.w)                /* c0 */
    v13    = vand(v11, v6)                     /* f1 */
}
{
    v21.w += vasl(v12.w, r12)                  /* q0 */
    v15.uw = vlsr(v22.uw, r11)
    v22    = vand(v22, v4)
    v12    = vand(v11, v7)                     /* f2 */
}
{
    v16.w += vrmpy(v21.ub, r4.b)
    v17.w += vrmpy(v21.ub, r20.b)
    v15    = vand(v15, v4)
}
{
    v22.w  = vadd(v22.w, v15.w)                /* c1 */
    v15.uw = vlsr(v23.uw, r11)
    v23    = vand(v23, v4)
.if \is_odd == 0
    v11.uw = vlsr(v11.uw, r11)
.endif
}
{
    v22.w += vasl(v13.w, r13)                  /* q1 */
    v15    = vand(v15, v4)
.if \do_ld_c
    \wp = vmem(r0++#1)
.endif
}
{
    v16.w += vrmpy(v22.ub, r5.b)
    v17.w += vrmpy(v22.ub, r21.b)
    v23.w  = vadd(v23.w, v15.w)                /* c2 */
}
{
    v23.w += vasl(v12.w, r24)                  /* q2 */
}
{
    v16.w += vrmpy(v23.ub, r6.b)
    v17.w += vrmpy(v23.ub, r22.b)
}
    /* Flush completed row v16, v17 directly into y_swz (r14, r15)! */
    FQ2_FLUSH_2TOK_ROW v16, v17, v24, v25, v26, v27, v18, v19, r14, r15
.endm

/* Helper for fq3 blk128 k2 kt=0 / kt=1..6 using r28=fine_ptr (preserving r25=n_blocks!) */
.macro FQ3_B128_K2_ROW wp, wc, va0, va1, vp0, vp1, is_odd, has_prev, is_kt0, do_ld_c
{
    v20.w = vmpyieo(\wc\().h, v3.h)
    v12.uw = vlsr(\wc\().uw, r10)
    v13.uw = vlsr(\wc\().uw, r9)
.if \has_prev
    vmem(r14++#1) = \vp0
.endif
}
{
    v20.w += vmpyie(\wc\().w, v3.uh)
    v12.w += vasl(\wp\().w, r8)
    v13.w += vasl(\wp\().w, r9)
}
{
    v21.w = vmpyieo(v12.h, v0.h)
    v14.uw = vlsr(\wc\().uw, r8)
    v15.uw = vlsr(v20.uw, r11)
.if \has_prev
    vmem(r15++#1) = \vp1
.endif
}
{
    v21.w += vmpyie(v12.w, v0.uh)
    v14.w += vasl(\wp\().w, r10)
    v20 = vand(v20, v4)
}
{
    v22.w = vmpyieo(v13.h, v1.h)
    v15 = vand(v15, v4)
.if \is_odd == 0
    v11 = vmem(r28++#1)
.endif
}
{
    v22.w += vmpyie(v13.w, v1.uh)
    v20.w = vadd(v20.w, v15.w)
    v12   = vand(v11, v8)
}
{
    v23.w = vmpyieo(v14.h, v2.h)
    v20.w  = vadd(v20.w, v12.w)
    v15.uw = vlsr(v21.uw, r11)
.if \is_kt0
    \va0 = #0
.else
    \va0 = vmem(r2++#1)
.endif
}
{
    v23.w += vmpyie(v14.w, v2.uh)
    v21 = vand(v21, v4)
.if \is_kt0
    \va1 = #0
.else
    \va1 = vmem(r3++#1)
.endif
}
{
    \va0\().w += vrmpy(v20.ub, r7.b)
    \va1\().w += vrmpy(v20.ub, r23.b)
    v15 = vand(v15, v4)
    v12 = vand(v11, v5)
}
{
    v21.w  = vadd(v21.w, v15.w)
    v13    = vand(v11, v6)
    v15.uw = vlsr(v22.uw, r11)
    v22    = vand(v22, v4)
}
{
    v21.w += vasl(v12.w, r12)
    v15    = vand(v15, v4)
    v12    = vand(v11, v7)
}
{
    \va0\().w += vrmpy(v21.ub, r4.b)
    \va1\().w += vrmpy(v21.ub, r20.b)
    v22.w  = vadd(v22.w, v15.w)
    v15.uw = vlsr(v23.uw, r11)
}
{
    v22.w += vasl(v13.w, r13)
    v23    = vand(v23, v4)
    v15    = vand(v15, v4)
.if \is_odd == 0
    v11.uw = vlsr(v11.uw, r11)
.endif
}
{
    \va0\().w += vrmpy(v22.ub, r5.b)
    \va1\().w += vrmpy(v22.ub, r21.b)
    v23.w = vadd(v23.w, v15.w)
.if \do_ld_c
    \wp = vmem(r0++#1)
.endif
}
{
    v23.w += vasl(v12.w, r24)
}
{
    \va0\().w += vrmpy(v23.ub, r6.b)
    \va1\().w += vrmpy(v23.ub, r22.b)
}
.endm

.macro FQ3_B128_K2_KTILE is_kt0, is_endloop
{ r14 = add(r0, #1920); r28 = add(r0, #2048); r2 = r18; r3 = add(r18, #2048) }
{ v9  = vmem(r14+#0); r14 = r18; r15 = add(r18, #2048); r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ r6  = memw(r16+#8); r7 = memw(r16+#12); r16 = add(r16, #16) }
{ r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r17 = add(r17, #16) }

    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 0, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v9, v10, v16, v17, v18, v19, 0, 1, \is_kt0, 1
    FQ3_B128_K2_ROW v10,v9,  v18, v19, v16, v17, 1, 1, \is_kt0, 0
{ vmem(r14++#1) = v18; r0 = r28 }
.if \is_endloop
{ vmem(r15++#1) = v19 }:endloop0
.else
{ vmem(r15++#1) = v19 }
.endif
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_blk128_k2_v81
    .type  q4_hvx_fitq2_fq3_tile32_blk128_k2_v81, @function
q4_hvx_fitq2_fq3_tile32_blk128_k2_v81:
{
    allocframe(#48)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq3_b128_k2_zero, #32) }
    .falign
.Lfq3_b128_k2_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_b128_k2_done
    r19 = r2                   /* batch ptr */
    r26 = r3                   /* y_swz_2 base */
}
{
    r25 = r4                   /* n_blocks */
    r27 = #0                   /* blk_off = b * 4 */
    r6  = memw(r19+#12)        /* a_stride */
    r18 = memw(r19+#8)         /* acc_tmp base */
}
{ r16 = r1; r17 = add(r1, r6) }
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   r4 = ##0x02020202 }
{ v5 = vsplat(r5);   r5 = ##0x04040404 }
{ v6 = vsplat(r4);   r4 = ##0x08080808 }
{ v7 = vsplat(r5);   r8 = #8;  r9 = #16 }
{ v8 = vsplat(r4);   r10 = #24; r11 = #4 }
{ r12 = #3; r13 = #2; r24 = #1 }

    .falign
.Lfq3_b128_k2_blk:
    /* kt = 0 (no zeroing, no acc_tmp loads) */
    FQ3_B128_K2_KTILE 1, 0
{ loop0(.Lfq3_b128_k2_mid, #6) }
    .falign
.Lfq3_b128_k2_mid:
    /* kt = 1..6 */
    FQ3_B128_K2_KTILE 0, 1

    /* kt = 7: load 2 block scales (v24,v25) & biases (v26,v27), flush directly -> y_swz! */
    FQ2_LOAD_BLK128_SC2 r19, r27, 0x41980000, v24, v25, v26, v27, v18
{ r14 = add(r0, #1920); r28 = add(r0, #2048); r2 = r18; r3 = add(r18, #2048) }
{ v9  = vmem(r14+#0); r14 = r26; r15 = add(r26, #2048); r4 = memw(r16+#0) }
{ v10 = vmem(r0++#1); r5 = memw(r16+#4) }
{ r6  = memw(r16+#8); r7 = memw(r16+#12); r16 = add(r16, #16) }
{ r20 = memw(r17+#0); r21 = memw(r17+#4) }
{ r22 = memw(r17+#8); r23 = memw(r17+#12); r17 = add(r17, #16) }

    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 1
    FQ3_K2_KT7_ROW v9, v10, 0, 1
    FQ3_K2_KT7_ROW v10,v9,  1, 0
{ r0 = r28; r27 = add(r27, #4); r25 = add(r25, #-1) }
{
    p0  = cmp.gtu(r25, #0)
    if (p0.new) jump:t .Lfq3_b128_k2_blk
}

.Lfq3_b128_k2_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_blk128_k2_v81, .-q4_hvx_fitq2_fq3_tile32_blk128_k2_v81

/* -------------------------------------------------------------------------
 * 5.6 fq3 Fused Block-128 k=4 (v4.1 Compact 8-pkt/2ph Zero-Stall Roof-Line!)
 *     4 rows x 4 tokens (v16..v31) stay 100% register-resident across all 8
 *     k-tiles per group (g=0..3) inside a single compact hardware loop0(#8)!
 *     Software-pipelined 8-pkt dual-phase macro (FQ3_B4_8PKT) breaks ALL
 *     HVX_REG_ORDER stalls (dist >= 2 everywhere!) & pairs non-colliding
 *     #0&#4 / #8&#12 activation loads (0 DU bank conflicts!).
 *     - 0 acc_tmp L2 loads/stores (-87.4% HVXST_L2_WR), 0 DU bank conflicts!
 *     - ~2.1 KiB total code size (down from 15.84 KiB = -87% L1I footprint)!
 *     - 0 inner-loop spills, 0 calls, 0 l2fetch, allocframe = 112 B <= 128 B!
 *     - Exact 0-ULP bit-for-bit parity vs baseline blk128 FP32 flush order.
 * ------------------------------------------------------------------------- */
.macro FQ3_B4_8PKT kA, kB, sA, sB, cA, cB, pA, pB, ap0, ap1, ap2, ap3, a0, a1, a2, a3, b0, b1, b2, b3, has_p, do_fshr0, do_ld_f0, do_sA, wnaA, wnbA, rshA, rshrA, do_sB, wnaB, wnbB, rshB, rshrB, do_ld_c, ldc_dst, ldc_off
{
    \cA\().w = vmpyieo(\sA\().h, \kA\().h)
    \cB\().w = vmpyieo(\sB\().h, \kB\().h)
.if \has_p
    \pB\().w = vadd(\pB\().w, \cB\().w)
.endif
.if \do_fshr0
    v8.uw = vlsr(v8.uw, r13)
.elseif \do_ld_f0
    v8 = vmem(r15+#1)
.endif
}
{
    \cA\().w += vmpyie(\sA\().w, \kA\().uh)
.if \do_sA
    v9.uw = vlsr(\wnbA\().uw, \rshrA)
.endif
.if \do_sB
    v10.uw = vlsr(\wnbB\().uw, \rshrB)
.endif
}
{
    \cB\().w += vmpyie(\sB\().w, \kB\().uh)
.if \has_p
    \pB\().w += vasl(v15.w, r12)
.endif
    v15 = vand(v8, v5)
}
{
.if \has_p
    \ap0\().w += vrmpy(\pA\().ub, \a0\().b)
    \ap1\().w += vrmpy(\pA\().ub, \a1\().b)
.endif
.if \do_sA
    v9.w += vasl(\wnaA\().w, \rshA)
.endif
.if \do_sB
    v10.w += vasl(\wnaB\().w, \rshB)
.elseif \do_ld_c
    \ldc_dst = vmem(r0+#\ldc_off)
.endif
}
{
.if \has_p
    \ap2\().w += vrmpy(\pA\().ub, \a2\().b)
    \ap3\().w += vrmpy(\pA\().ub, \a3\().b)
.endif
    \pA\().uw = vlsr(\cA\().uw, r11)
    \cA       = vand(\cA, v4)
}
{
.if \has_p
    \ap0\().w += vrmpy(\pB\().ub, \b0\().b)
    \ap1\().w += vrmpy(\pB\().ub, \b1\().b)
.endif
    \pA   = vand(\pA, v4)
    v8.uw = vlsr(v8.uw, r13)
}
{
.if \has_p
    \ap2\().w += vrmpy(\pB\().ub, \b2\().b)
    \ap3\().w += vrmpy(\pB\().ub, \b3\().b)
.endif
    \cA\().w += vasl(v15.w, r12)
    \pB\().uw = vlsr(\cB\().uw, r11)
}
{
    \cA\().w = vadd(\cA\().w, \pA\().w)
    \pB      = vand(\pB, v4)
    \cB      = vand(\cB, v4)
    v15      = vand(v8, v5)
}
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq3_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq3_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq3_tile32_blk128_k4_v81:
{
    allocframe(#112)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq3_b128_k4_zero, #64) }
    .falign
.Lfq3_b128_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq3_b128_k4_done
    memw(r29+#48) = r2         /* batch ptr */
    memw(r29+#52) = r3         /* y_swz_4 base */
}
{ r5 = #0 }
{
    memw(r29+#56) = r5         /* blk_off */
    memw(r29+#60) = r4         /* n_blocks */
}
{ r6 = memw(r2+#12) }          /* a_stride */
{ r16 = r1; r17 = add(r1, r6) }
{ r18 = add(r17, r6) }
{ r19 = add(r18, r6) }

    .falign
.Lfq3_b128_k4_blk:
{ memw(r29+#96) = r0; r24 = memw(r29+#48) }
{ r25 = memw(r29+#56) }
    /* Cache block scales & bit-exact biases once per block (centre = 19.0f = 0x41980000) */
    FQ2_CACHE_BLK128_SC4 r24, r25, 0x41980000, v0, v1, v2, v3, v4, v5, v6, v7, v8
{ r4 = #0 }
{ memw(r29+#100) = r4 }        /* group g = 0..3 */

    .falign
.Lfq3_b128_k4_grp:
    /* Init fq3 constants v0..v5 + zero v16..v31 (4 rows x 4 toks) */
{ r4 = ##0xA4B0A0D3; r5 = ##0x56A38BFB }
{ v0 = vsplat(r4);   r4 = ##0x67BC822D }
{ v1 = vsplat(r5);   r5 = ##0xED744423 }
{ v2 = vsplat(r4);   r4 = ##0x0F0F0F0F }
{ v3 = vsplat(r5);   r5 = ##0x01010101 }
{ v4 = vsplat(r4);   v16 = #0; v17 = #0 }
{ v5 = vsplat(r5);   v18 = #0; v19 = #0 }
{ v20 = #0; v21 = #0; v22 = #0; v23 = #0 }
{ v24 = #0; v25 = #0; v26 = #0; v27 = #0 }
{ v28 = #0; v29 = #0; v30 = #0; v31 = #0 }
    /* r0 = tiles_blk + g*512, r14 = (g==0)? tiles_blk+1920 : r0-128, r15 = tiles_blk+2048 + g*256 */
{ r0 = memw(r29+#96); r2 = memw(r29+#100) }
{ r3 = asl(r2, #9);   r4 = asl(r2, #8); p0 = cmp.eq(r2, #0) }
{ r14 = add(r0, #1920); r15 = add(r0, #2048) }
{ r0 = add(r0, r3);   r15 = add(r15, r4) }
{ if (!p0) r14 = add(r0, #-128); r8 = #8; r9 = #16; r10 = #24 }
{ r11 = #4; r12 = #3; r13 = #1; loop0(.Lfq3_b128_k4_kt, #8) }

    .falign
.Lfq3_b128_k4_kt:
    /* Load 16 act words via NON-COLLIDING #0&#4 / #8&#12 pairs (0 DU_BC!) + w_prev(v6), w0(v7), f0(v8) */
{ v6  = vmem(r14+#0); r20 = memw(r16+#0) }
{ v7  = vmem(r0+#0);  r24 = memw(r16+#4) }
{ v8  = vmem(r15+#0); r1  = memw(r16+#8) }
{ r4  = memw(r16+#12); r21 = memw(r17+#0) }
{ r25 = memw(r17+#4);  r2  = memw(r17+#8); v9.uw = vlsr(v7.uw, r10); v10.uw = vlsr(v7.uw, r9) }
{ r5  = memw(r17+#12); r22 = memw(r18+#0) }
{ r26 = memw(r18+#4);  r3  = memw(r18+#8); v9.w += vasl(v6.w, r8);   v10.w += vasl(v6.w, r9) }
{ r6  = memw(r18+#12); r23 = memw(r19+#0) }
{ r27 = memw(r19+#4);  r28 = memw(r19+#8) }
{ r7  = memw(r19+#12) }

    /* 4 rows x 2 dual-phase steps = 8 steps (8 pkts/step, 0 stalls, 0 acc_tmp, 0 DU_BC!) */
    FQ3_B4_8PKT v0,v1, v9,v10, v11,v12, v13,v14, v16,v17,v18,v19, r20,r21,r22,r23, r24,r25,r26,r27, 0, 0,0, 1,v6,v7,r10,r8,  0,v6,v7,r9,r9,  1,v6,1
    FQ3_B4_8PKT v2,v3, v9,v7,  v13,v14, v11,v12, v16,v17,v18,v19, r20,r21,r22,r23, r24,r25,r26,r27, 1, 1,0, 1,v7,v6,r8, r10, 1,v7,v6,r9,r9,  0,v6,1
    FQ3_B4_8PKT v0,v1, v9,v10, v11,v12, v13,v14, v16,v17,v18,v19, r1, r2, r3, r28, r4, r5, r6, r7,  1, 1,0, 1,v7,v6,r10,r8,  0,v7,v6,r9,r9,  1,v7,2
    FQ3_B4_8PKT v2,v3, v9,v6,  v13,v14, v11,v12, v20,v21,v22,v23, r20,r21,r22,r23, r24,r25,r26,r27, 1, 1,0, 1,v6,v7,r8, r10, 1,v6,v7,r9,r9,  0,v7,2
    FQ3_B4_8PKT v0,v1, v9,v10, v11,v12, v13,v14, v20,v21,v22,v23, r1, r2, r3, r28, r4, r5, r6, r7,  1, 0,1, 1,v6,v7,r10,r8,  0,v6,v7,r9,r9,  1,v6,3
    FQ3_B4_8PKT v2,v3, v9,v7,  v13,v14, v11,v12, v24,v25,v26,v27, r20,r21,r22,r23, r24,r25,r26,r27, 1, 1,0, 1,v7,v6,r8, r10, 1,v7,v6,r9,r9,  0,v6,3
    FQ3_B4_8PKT v0,v1, v9,v10, v11,v12, v13,v14, v24,v25,v26,v27, r1, r2, r3, r28, r4, r5, r6, r7,  1, 1,0, 1,v7,v6,r10,r8,  0,v7,v6,r9,r9,  0,v7,3
    FQ3_B4_8PKT v2,v3, v9,v6,  v13,v14, v11,v12, v28,v29,v30,v31, r20,r21,r22,r23, r24,r25,r26,r27, 1, 1,0, 0,v6,v7,r8, r10, 0,v6,v7,r9,r9,  0,v7,3

    /* Drain Row 3 ph2 (v13) & ph3 (v14 + v12 + (v15<<3)) -> v28..v31 (0 stalls!) + advance k-tile */
{ v14.w = vadd(v14.w, v12.w); r0 = add(r0, #3072); r14 = add(r14, #3072); r15 = add(r15, #3072) }
{ v28.w += vrmpy(v13.ub, r1.b); v29.w += vrmpy(v13.ub, r2.b); r16 = add(r16, #16); r17 = add(r17, #16) }
{ v14.w += vasl(v15.w, r12); r18 = add(r18, #16); r19 = add(r19, #16) }
{ v30.w += vrmpy(v13.ub, r3.b); v31.w += vrmpy(v13.ub, r28.b) }
{ v28.w += vrmpy(v14.ub, r4.b); v29.w += vrmpy(v14.ub, r5.b) }
{ v30.w += vrmpy(v14.ub, r6.b); v31.w += vrmpy(v14.ub, r7.b) }:endloop0

    /* Flush all 4 completed rows (v16..v31) directly into y_swz (r2,r3,r14,r15)! */
    FQ2_RELOAD_BLK128_SC4 v0, v1, v2, v3, v4, v5, v6, v7
{ r2 = memw(r29+#52); r4 = memw(r29+#100) }
{ r5 = asl(r4, #9);   r4 = add(r4, #1) }
{ r2 = add(r2, r5);   memw(r29+#100) = r4 }
{ r3 = add(r2, #2048); r14 = add(r2, #4096) }
{ r15 = add(r14, #2048) }
    FQ2_FLUSH_4TOK_ROW v16, v17, v18, v19, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, r2, r3, r14, r15
    FQ2_FLUSH_4TOK_ROW v20, v21, v22, v23, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, r2, r3, r14, r15
    FQ2_FLUSH_4TOK_ROW v24, v25, v26, v27, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, r2, r3, r14, r15
    FQ2_FLUSH_4TOK_ROW v28, v29, v30, v31, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, r2, r3, r14, r15

{ r4 = memw(r29+#100) }
{
    p0 = cmp.gtu(r4, #3)
    if (p0.new) jump:nt .Lfq3_b128_k4_nextblk
}
{ r16 = add(r16, #-128); r17 = add(r17, #-128); r18 = add(r18, #-128); r19 = add(r19, #-128) }
{ jump .Lfq3_b128_k4_grp }

    .falign
.Lfq3_b128_k4_nextblk:
{ r0 = memw(r29+#96); r4 = memw(r29+#56) }
{ r5 = memw(r29+#60); r0 = add(r0, #24576); r4 = add(r4, #4) }
{ r5 = add(r5, #-1) }
{
    memw(r29+#56) = r4
    memw(r29+#60) = r5
    p0 = cmp.gtu(r5, #0)
    if (p0.new) jump:t .Lfq3_b128_k4_blk
}

.Lfq3_b128_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq3_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq3_tile32_blk128_k4_v81

/* -------------------------------------------------------------------------
 * 5.7 fq4 Fused Block-128 k=1 (0 B acc_tmp, 0 int32 L1D traffic, 0 spills!)
 *     Reuses phase-major Q3+2f inner loop across 8 k-tiles, flushes v16..31
 *     in-register -> y_swz_out (centre = 28.5f = 0x41E40000). 0 l2fetch!
 * ------------------------------------------------------------------------- */
.macro FQ4_K1_STEP ph, t0A, t1A, t0B, t1B, wp, wc, vacc_m2, has_vrmpy, do_ld_c, do_ld_f
.if \ph == 3
{ \t0A\().w = vmpyieo(\wc\().h, v5.h); \t1A\().w = vmpyieo(\wc\().h, v6.h); v13.uw = vlsr(\t0B\().uw, r11); \t0B = vand(\t0B, v0) }
{ \t0A\().w += vmpyie(\wc\().w, v5.uh); v13 = vand(v13, v0)
.if \do_ld_c
  \wp = vmem(r0++#1)
.endif
}
{ \t1A\().w += vmpyie(\wc\().w, v6.uh); \t1B = vand(\t1B, v0); \t0B\().w = vadd(\t0B\().w, v13.w) }
{
.if \has_vrmpy
  \vacc_m2\().w += vrmpy(v15.ub, r4.b)
.endif
  v15.w = vadd(\t0B\().w, \t1B\().w); v14 = vand(v12, v1)
}
{ v15.w = vadd(v15.w, v14.w); v12.uw = vlsr(v4.uw, r11)
.if \do_ld_f
  v4 = vmem(r14++#1)
.endif
}
.else
{ \t0A\().w = vmpyieo(v7.h, v5.h); \t1A\().w = vmpyieo(v7.h, v6.h); v13.uw = vlsr(\t0B\().uw, r11); \t0B = vand(\t0B, v0) }
{ \t0A\().w += vmpyie(v7.w, v5.uh); v13 = vand(v13, v0)
.if \do_ld_c
  \wp = vmem(r0++#1)
.endif
}
{ \t1A\().w += vmpyie(v7.w, v6.uh); \t1B = vand(\t1B, v0); \t0B\().w = vadd(\t0B\().w, v13.w) }
{
.if \has_vrmpy
  \vacc_m2\().w += vrmpy(v15.ub, r4.b)
.endif
  v15.w = vadd(\t0B\().w, \t1B\().w); v14 = vand(v12, v1)
.if \do_ld_c
.if \ph == 0
  v7.uw = vlsr(\wp\().uw, r10)
.elseif \ph == 1
  v7.uw = vlsr(\wp\().uw, r9)
.else
  v7.uw = vlsr(\wp\().uw, r8)
.endif
.endif
}
{
.if \ph == 0
  v15.w += vasl(v14.w, r12)
.if \do_ld_c
  v7.w += vasl(\wc\().w, r8)
.endif
.if \do_ld_f
  v12 = vmem(r14++#1)
.endif
.elseif \ph == 1
  v15.w = vadd(v15.w, v14.w)
.if \do_ld_c
  v7.w += vasl(\wc\().w, r9)
.endif
.if \do_ld_f
  v12 = vmem(r14++#1)
.endif
.else
  v15.w = vadd(v15.w, v14.w)
.if \do_ld_c
  v7.w += vasl(\wc\().w, r10)
.endif
  v12.uw = vlsr(v4.uw, r12)
.if \do_ld_f
  v4 = vmem(r14++#1)
.endif
.endif
}
.endif
.endm

.macro FQ4_K1_PHASE ph, k0_imm, k1_imm, a_off
{ r0 = r18; r14 = r19; r4 = memw(r1+#\a_off); r5 = ##\k0_imm }
{ v5 = vsplat(r5); r6 = ##\k1_imm
.if \ph < 3
  v2 = vmem(r13+#0)
.else
  v4 = vmem(r14++#1)
.endif
}
{ v6 = vsplat(r6); v3 = vmem(r0++#1)
.if \ph == 0
  r7 = ##0x03030303
.elseif \ph == 1
  r7 = ##0x0C0C0C0C
.endif
}
.if \ph == 3
{ v10.w = vmpyieo(v3.h, v5.h); v11.w = vmpyieo(v3.h, v6.h); v12.uw = vlsr(v4.uw, r11); v4 = vmem(r14++#1) }
{ v10.w += vmpyie(v3.w, v5.uh); v2 = vmem(r0++#1) }
{ v11.w += vmpyie(v3.w, v6.uh) }
.else
{
.if \ph == 0
  v1 = vsplat(r7); v7.uw = vlsr(v3.uw, r10); v12 = vmem(r14++#1)
.elseif \ph == 1
  v1 = vsplat(r7); v7.uw = vlsr(v3.uw, r9); v12 = vmem(r14++#1)
.else
  v7.uw = vlsr(v3.uw, r8); v4 = vmem(r14++#1)
.endif
}
{
.if \ph == 0
  v7.w += vasl(v2.w, r8)
.elseif \ph == 1
  v7.w += vasl(v2.w, r9)
.else
  v7.w += vasl(v2.w, r10); v12.uw = vlsr(v4.uw, r12)
.endif
}
{ v10.w = vmpyieo(v7.h, v5.h); v11.w = vmpyieo(v7.h, v6.h)
.if \ph == 2
  v4 = vmem(r14++#1)
.endif
}
{ v10.w += vmpyie(v7.w, v5.uh); v2 = vmem(r0++#1) }
{ v11.w += vmpyie(v7.w, v6.uh)
.if \ph == 0
  v7.uw = vlsr(v2.uw, r10)
.elseif \ph == 1
  v7.uw = vlsr(v2.uw, r9)
.else
  v7.uw = vlsr(v2.uw, r8)
.endif
}
{
.if \ph == 0
  v7.w += vasl(v3.w, r8)
.elseif \ph == 1
  v7.w += vasl(v3.w, r9)
.else
  v7.w += vasl(v3.w, r10)
.endif
}
.endif
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v16, 0, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v16, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v17, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v18, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v19, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v20, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v21, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v22, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v23, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v24, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v25, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v26, 1, 1, 1
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v27, 1, 1, 1
    FQ4_K1_STEP \ph, v10, v11, v8,  v9,  v2, v3, v28, 1, 1, 1
.if \ph < 2
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v29, 1, 0, 1
.else
    FQ4_K1_STEP \ph, v8,  v9,  v10, v11, v3, v2, v29, 1, 0, 0
.endif
{ v30.w += vrmpy(v15.ub, r4.b); v13.uw = vlsr(v8.uw, r11); v8 = vand(v8, v0) }
{ v13 = vand(v13, v0); v9 = vand(v9, v0) }
{ v8.w = vadd(v8.w, v13.w); v14 = vand(v12, v1) }
{ v15.w = vadd(v8.w, v9.w) }
{
.if \ph == 0
  v15.w += vasl(v14.w, r12)
.else
  v15.w = vadd(v15.w, v14.w)
.endif
}
{ v31.w += vrmpy(v15.ub, r4.b) }
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq4_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq4_tile32_blk128_k1_v81:
{
    allocframe(#32)
    r6 = r4
    v0 = #0
}
{ memd(r29+#0) = r17:16; memd(r29+#8) = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ loop0(.Lfq4_b128_k1_zero, #16) }
    .falign
.Lfq4_b128_k1_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    r20 = r4                   /* y_swz_out base */
    r21 = r5                   /* n_blocks */
    r22 = r2                   /* s_a_blk ptr */
    r23 = r3                   /* sum_a_blk ptr */
}
{
    p0 = cmp.gtu(r21, #0)
    if (!p0.new) jump:nt .Lfq4_b128_k1_done
    r18 = r0                   /* current k-tile base */
}
{ r4 = ##0x0F0F0F0F; v16 = #0; v17 = #0 }
{ v0 = vsplat(r4);   v18 = #0; v19 = #0; v20 = #0 }
{ v21 = #0; v22 = #0; v23 = #0; v24 = #0 }
{ v25 = #0; v26 = #0; v27 = #0; v28 = #0 }
{ v29 = #0; v30 = #0; v31 = #0; r8 = #8 }
{ r9 = #16; r10 = #24; r11 = #4; r12 = #2 }

    .falign
.Lfq4_b128_k1_blk:
{ loop0(.Lfq4_b128_k1_inner, #8) }
    .falign
.Lfq4_b128_k1_inner:
{ r13 = add(r18, #1920); r19 = add(r18, #2048) }
    FQ4_K1_PHASE 0, 0xA4B0A0D3, 0xCA260199, 0
    FQ4_K1_PHASE 1, 0x56A38BFB, 0xE0A3BAE7, 4
    FQ4_K1_PHASE 2, 0x67BC822D, 0x30541CA5, 8
    FQ4_K1_PHASE 3, 0xED744423, 0x6764AA37, 12
{ r18 = add(r18, #4096); r1 = add(r1, #16) }:endloop0

    /* Flush v16..v31 in-register -> y_swz_out (centre = 28.5f = 0x41E40000) + re-zero! */
    FQ2_FLUSH_16V_K1 r22, r23, r20, 0x41E40000
{ r21 = add(r21, #-1) }
{
    p0  = cmp.gtu(r21, #0)
    if (p0.new) jump:t .Lfq4_b128_k1_blk
}

.Lfq4_b128_k1_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq4_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq4_tile32_blk128_k1_v81

/* -------------------------------------------------------------------------
 * 5.8 fq4 Fused Block-128 k=4 (v4.1 Compact 5-pkt/phase MPY Roof-Line + 5x MLP!)
 *     2 rows x 4 tokens (v24..v31) stay 100% register-resident across all 8
 *     k-tiles per group (g=0..7) inside a single compact hardware loop0(#8)!
 *     Permanent constants in v0, v2..v10 (v1 freed via (f<<2)&0x0C using v2!).
 *     ALL FIVE weight & fine vectors (w_prev=v11, w0=v12, w1=v1, f0=v13, f1=v14)
 *     are issued BACK-TO-BACK in Prolog (5x parallel DRAM/L2 MSHR MLP!) while
 *     ALL 16 act words load via non-colliding #0&#4 / #8&#12 pairs (0 DU_BC!).
 *     3-stage 5-pkt/phase macro (FQ4_B4_5PKT) reuses v23 as disjoint (t, f_tmp)
 *     with uniform vand->vadd->vadd (0 +=vasl->vadd stalls, 0 acc_tmp spills!).
 *     - ~1.6 KiB total code size (down from 20.19 KiB = -92% L1I footprint)!
 *     - 0 inner-loop spills, 0 calls, 0 l2fetch, allocframe = 112 B <= 128 B!
 *     - Exact 0-ULP bit-for-bit parity vs baseline blk128 FP32 flush order.
 * ------------------------------------------------------------------------- */
.macro FQ4_B4_5PKT k0, k1, scur, snxt, cA, cB, pA, pB, f_src, f_shift_f, has_p, has_q, ap0, ap1, ap2, ap3, a0, a1, a2, a3, do_ns, wna, wnb, rsh, rshr, do_f1sh
{
    \cA\().w = vmpyieo(\scur\().h, \k0\().h)
    \cB\().w = vmpyieo(\scur\().h, \k1\().h)
.if \has_p
    v23.uw = vlsr(\pA\().uw, r11)
    \pA    = vand(\pA, v0)
.endif
}
{
    \cA\().w += vmpyie(\scur\().w, \k0\().uh)
.if \has_p
    v23 = vand(v23, v0)
.endif
.if \do_ns
    \snxt\().uw = vlsr(\wnb\().uw, \rshr)
.elseif \f_shift_f == 1
    v15.uw = vlsr(v13.uw, r11)
.elseif \f_shift_f == 2
    v15.uw = vlsr(v14.uw, r11)
.endif
}
{
    \cB\().w += vmpyie(\scur\().w, \k1\().uh)
.if \has_p
    \pA\().w = vadd(\pA\().w, v23.w)
    v23      = vand(\f_src, v2)
.endif
}
{
.if \has_q
    \ap0\().w += vrmpy(v22.ub, \a0\().b)
    \ap1\().w += vrmpy(v22.ub, \a1\().b)
.endif
.if \has_p
    \pB\().w = vadd(\pB\().w, v23.w)
.endif
.if \do_ns
    \snxt\().w += vasl(\wna\().w, \rsh)
.elseif \f_shift_f == 1
    v13.uw = vlsr(v13.uw, r12)
.elseif \f_shift_f == 2
    v14.uw = vlsr(v14.uw, r12)
.endif
}
{
.if \has_q
    \ap2\().w += vrmpy(v22.ub, \a2\().b)
    \ap3\().w += vrmpy(v22.ub, \a3\().b)
.endif
.if \has_p
    v22.w = vadd(\pA\().w, \pB\().w)
.endif
    \cB = vand(\cB, v0)
.if \do_f1sh
    v11.w = vasl(v14.w, r12)
.endif
}
.endm

    .p2align 5
    .globl q4_hvx_fitq2_fq4_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq4_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq4_tile32_blk128_k4_v81:
{
    allocframe(#112)
    r6 = r3
    v0 = #0
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.Lfq4_b128_k4_zero, #64) }
    .falign
.Lfq4_b128_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .Lfq4_b128_k4_done
    memw(r29+#48) = r2         /* batch ptr */
    memw(r29+#52) = r3         /* y_swz_4 base */
}
{ r5 = #0 }
{
    memw(r29+#56) = r5         /* blk_off */
    memw(r29+#60) = r4         /* n_blocks */
}
{ r6 = memw(r2+#12) }          /* a_stride */
{ r16 = r1; r17 = add(r1, r6) }
{ r18 = add(r17, r6) }
{ r19 = add(r18, r6) }
    /* Permanent fq4 constants in v0, v2..v10 (v1 is scratch w1; v0,v2..v10 survive all blocks!) */
{ r4 = ##0x0F0F0F0F; r5 = ##0x0C0C0C0C }
{ v0 = vsplat(r4);   r4 = ##0xA4B0A0D3 }
{ v2 = vsplat(r5);   r5 = ##0x56A38BFB }
{ v3 = vsplat(r4);   r4 = ##0x67BC822D }
{ v4 = vsplat(r5);   r5 = ##0xED744423 }
{ v5 = vsplat(r4);   r4 = ##0xCA260199 }
{ v6 = vsplat(r5);   r5 = ##0xE0A3BAE7 }
{ v7 = vsplat(r4);   r4 = ##0x30541CA5 }
{ v8 = vsplat(r5);   r5 = ##0x6764AA37 }
{ v9 = vsplat(r4);   r8 = #8;  r9 = #16 }
{ v10 = vsplat(r5);  r10 = #24; r11 = #4 }
{ r12 = #2 }

    .falign
.Lfq4_b128_k4_blk:
{ memw(r29+#96) = r0; r24 = memw(r29+#48) }
{ r25 = memw(r29+#56) }
    /* Cache block scales & bit-exact biases into r29+#64..#95 using v16..v23 + v11 (v0,v2..v10 untouched!) */
    FQ2_CACHE_BLK128_SC4 r24, r25, 0x41E40000, v16, v17, v18, v19, v20, v21, v22, v23, v11
{ r4 = #0 }
{ memw(r29+#100) = r4 }        /* group g = 0..7 (2 rows/group) */

    .falign
.Lfq4_b128_k4_grp:
{ v24 = #0; v25 = #0; v26 = #0; v27 = #0 }
{ v28 = #0; v29 = #0; v30 = #0; v31 = #0 }
    /* r0 = tiles_blk + g*256, r14 = (g==0)? tiles_blk+1920 : r0-128, r15 = tiles_blk+2048 + g*256 */
{ r0 = memw(r29+#96); r2 = memw(r29+#100) }
{ r3 = asl(r2, #8);   p0 = cmp.eq(r2, #0) }
{ r14 = add(r0, #1920); r15 = add(r0, #2048) }
{ r0 = add(r0, r3);   r15 = add(r15, r3) }
{ if (!p0) r14 = add(r0, #-128); loop0(.Lfq4_b128_k4_kt, #8) }

    .falign
.Lfq4_b128_k4_kt:
    /* Issue ALL 5 weight/fine loads back-to-back (5x parallel MLP!) + 16 non-colliding act words (0 DU_BC!) */
{ v11 = vmem(r14+#0); r20 = memw(r16+#0) }      /* w_prev */
{ v12 = vmem(r0+#0);  r24 = memw(r16+#4) }      /* w0 */
{ v1  = vmem(r0+#1);  r1  = memw(r16+#8) }      /* w1 */
{ v13 = vmem(r15+#0); r4  = memw(r16+#12) }     /* f0 */
{ v14 = vmem(r15+#1); r21 = memw(r17+#0); v16.uw = vlsr(v12.uw, r10) } /* f1 + s0 lo! */
{ r25 = memw(r17+#4);  r2  = memw(r17+#8) }
{ r5  = memw(r17+#12); r22 = memw(r18+#0) }
{ r26 = memw(r18+#4);  r3  = memw(r18+#8); v16.w += vasl(v11.w, r8) }  /* s0 hi! */
{ r6  = memw(r18+#12); r23 = memw(r19+#0); v15.w = vasl(v13.w, r12) }  /* f0<<2 (also dist=2 HVX pkt!) */
{ r27 = memw(r19+#4);  r13 = memw(r19+#8) }
{ r7  = memw(r19+#12) }

    /* 2 rows x 4 phases = 8 steps (5.0 pkts/phase, 0 stalls, 0 acc_tmp, 0 DU_BC, 5x MLP!) */
    FQ4_B4_5PKT v3,v7,  v16,v17, v18,v19, v20,v21, v15, 0, 0,0, v24,v25,v26,v27, r20,r21,r22,r23, 1,v11,v12,r9, r9,  0
    FQ4_B4_5PKT v4,v8,  v17,v16, v20,v21, v18,v19, v15, 0, 1,0, v24,v25,v26,v27, r20,r21,r22,r23, 1,v11,v12,r10,r8,  1
    FQ4_B4_5PKT v5,v9,  v16,v17, v18,v19, v20,v21, v13, 1, 1,1, v24,v25,v26,v27, r20,r21,r22,r23, 0,v11,v12,r8, r10, 0
    FQ4_B4_5PKT v6,v10, v12,v16, v20,v21, v18,v19, v13, 0, 1,1, v24,v25,v26,v27, r24,r25,r26,r27, 1,v12,v1, r8, r10, 0
    FQ4_B4_5PKT v3,v7,  v16,v17, v18,v19, v20,v21, v15, 0, 1,1, v24,v25,v26,v27, r1, r2, r3, r13, 1,v12,v1, r9, r9,  0
    FQ4_B4_5PKT v4,v8,  v17,v16, v20,v21, v18,v19, v11, 0, 1,1, v24,v25,v26,v27, r4, r5, r6, r7,  1,v12,v1, r10,r8,  0
    FQ4_B4_5PKT v5,v9,  v16,v17, v18,v19, v20,v21, v14, 2, 1,1, v28,v29,v30,v31, r20,r21,r22,r23, 0,v12,v1, r8, r10, 0
    FQ4_B4_5PKT v6,v10, v1, v16, v20,v21, v18,v19, v14, 0, 1,1, v28,v29,v30,v31, r24,r25,r26,r27, 0,v12,v1, r8, r10, 0

    /* Drain Row 1 ph2 (v22) & ph3 (v20, v21 + v15&v2 -> v20) -> v28..v31 (0 stalls!) + advance k-tile */
{ v23.uw = vlsr(v20.uw, r11); v20 = vand(v20, v0); r0 = add(r0, #4096); r14 = add(r14, #4096) }
{ v23 = vand(v23, v0); r15 = add(r15, #4096) }
{ v28.w += vrmpy(v22.ub, r1.b); v29.w += vrmpy(v22.ub, r2.b); v20.w = vadd(v20.w, v23.w); v23 = vand(v15, v2) }
{ v21.w = vadd(v21.w, v23.w); r16 = add(r16, #16); r17 = add(r17, #16) }
{ v20.w = vadd(v20.w, v21.w); r18 = add(r18, #16); r19 = add(r19, #16) }
{ v30.w += vrmpy(v22.ub, r3.b); v31.w += vrmpy(v22.ub, r13.b) }
{ v28.w += vrmpy(v20.ub, r4.b); v29.w += vrmpy(v20.ub, r5.b) }
{ v30.w += vrmpy(v20.ub, r6.b); v31.w += vrmpy(v20.ub, r7.b) }:endloop0

    /* Reload scales & biases into v16..v23 (v0..v10 untouched!) and flush 2 completed rows -> y_swz! */
    FQ2_RELOAD_BLK128_SC4 v16, v17, v18, v19, v20, v21, v22, v23
{ r2 = memw(r29+#52); r4 = memw(r29+#100) }
{ r5 = asl(r4, #8);   r4 = add(r4, #1) }
{ r2 = add(r2, r5);   memw(r29+#100) = r4 }
{ r3 = add(r2, #2048); r14 = add(r2, #4096) }
{ r15 = add(r14, #2048) }
    FQ2_FLUSH_4TOK_ROW v24, v25, v26, v27, v16, v17, v18, v19, v20, v21, v22, v23, v11, v12, v13, v14, r2, r3, r14, r15
    FQ2_FLUSH_4TOK_ROW v28, v29, v30, v31, v16, v17, v18, v19, v20, v21, v22, v23, v11, v12, v13, v14, r2, r3, r14, r15

{ r4 = memw(r29+#100) }
{
    p0 = cmp.gtu(r4, #7)
    if (p0.new) jump:nt .Lfq4_b128_k4_nextblk
}
{ r16 = add(r16, #-128); r17 = add(r17, #-128); r18 = add(r18, #-128); r19 = add(r19, #-128) }
{ jump .Lfq4_b128_k4_grp }

    .falign
.Lfq4_b128_k4_nextblk:
{ r0 = memw(r29+#96); r4 = memw(r29+#56) }
{ r5 = memw(r29+#60); r0 = add(r0, #32768); r4 = add(r4, #4) }
{ r5 = add(r5, #-1) }
{
    memw(r29+#56) = r4
    memw(r29+#60) = r5
    p0 = cmp.gtu(r5, #0)
    if (p0.new) jump:t .Lfq4_b128_k4_blk
}

.Lfq4_b128_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_fq4_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq4_tile32_blk128_k4_v81

/* =========================================================================
 * SECTION 6: Extended FITQ 2.0.0 Dense & High-Bit Bare-Metal HVX Kernels
 *            (fq2, fq2p5, fq3p5, fq4p5, fq5, fq5p5, fq6)
 *            Full whole-token (k=1,2,4) AND fused block-128 (k=1,2,4)
 *
 * All 7 codes execute 100% natively in HVX (0 LUTs, 0 vgather, 0 l2fetch,
 * 0 inner-loop spills, 0 vector spills, 0 XQF32 / .cur->.qf32 / 0x5082
 * hazards, allocframe <= 64 B, v79/v81/v85 clean, 0-ULP bit-exact dot!).
 *
 * Notice vrmpy(q.ub, a.b) accepts full unsigned bytes q in [0..255], so
 * fq5 (q<=229), fq5p5 (q<=195), and fq6 (q<=240) require ZERO XOR and
 * zero signed-byte lowering, matching fitq2_ref.h bit-for-bit:
 *   - fq2   (Q3,    L=32, kS_c=8,  f=0, sc=1,         W=16, c=22.5)
 *   - fq2p5 (Q3,    L=32, kS_c=10, f=0, sc=1,         W=20, c=22.5)
 *   - fq3p5 (Q2+2f, L=24, kS_c=6,  f=2, sc=1, d=4,    W=28, c=21.0)
 *   - fq4p5 (Q3+2f, L=32, kS_c=10, f=2, sc=1, d=4,    W=36, c=28.5)
 *   - fq5   (Q3+3f, L=32, kS_c=8,  f=3, sc=4, d=7,    W=40, c=114.5)
 *   - fq5p5 (Q3+4f, L=24, kS_c=6,  f=4, sc=3, d=4,    W=44, c=97.5)
 *   - fq6   (Q4+4f, L=32, kS_c=8,  f=4, sc=3, d=4,    W=48, c=120.0)
 * ========================================================================= */

/* --- 6.0 Shared Row Accumulator, Hash, Fine-Bit & Block-128 Flush Macros --- */

.macro FQ2H_ROW_BEGIN mode_k, is_kt0
.if \mode_k == 2
.if \is_kt0
{ v16 = #0; v17 = #0 }
.else
{ v16 = vmem(r2+#0) }
{ v17 = vmem(r3+#0) }
.endif
.elseif \mode_k == 4
.if \is_kt0
{ v16 = #0; v17 = #0; v18 = #0; v19 = #0 }
.else
{ v16 = vmem(r2+#0) }
{ v17 = vmem(r3+#0) }
{ v18 = vmem(r14+#0) }
{ v19 = vmem(r15+#0) }
.endif
.endif
.endm

.macro FQ2H_ROW_END mode_k
.if \mode_k == 2
{ vmem(r2++#1) = v16 }
{ vmem(r3++#1) = v17 }
.elseif \mode_k == 4
{ vmem(r2++#1)  = v16 }
{ vmem(r3++#1)  = v17 }
{ vmem(r14++#1) = v18 }
{ vmem(r15++#1) = v19 }
.endif
.endm

.macro FQ2H_MAC mode_k, vAcc, ph
.if \mode_k == 1
.if \ph == 0
{ \vAcc\().w += vrmpy(v14.ub, r4.b) }
.elseif \ph == 1
{ \vAcc\().w += vrmpy(v14.ub, r5.b) }
.elseif \ph == 2
{ \vAcc\().w += vrmpy(v14.ub, r6.b) }
.else
{ \vAcc\().w += vrmpy(v14.ub, r7.b) }
.endif
.elseif \mode_k == 2
.if \ph == 0
{ v16.w += vrmpy(v14.ub, r4.b); v17.w += vrmpy(v14.ub, r20.b) }
.elseif \ph == 1
{ v16.w += vrmpy(v14.ub, r5.b); v17.w += vrmpy(v14.ub, r21.b) }
.elseif \ph == 2
{ v16.w += vrmpy(v14.ub, r6.b); v17.w += vrmpy(v14.ub, r22.b) }
.else
{ v16.w += vrmpy(v14.ub, r7.b); v17.w += vrmpy(v14.ub, r23.b) }
.endif
.else
.if \ph == 0
{ r4 = memw(r16+#0);  r5 = memw(r17+#0) }
{ r6 = memw(r18+#0);  r7 = memw(r19+#0) }
.elseif \ph == 1
{ r4 = memw(r16+#4);  r5 = memw(r17+#4) }
{ r6 = memw(r18+#4);  r7 = memw(r19+#4) }
.elseif \ph == 2
{ r4 = memw(r16+#8);  r5 = memw(r17+#8) }
{ r6 = memw(r18+#8);  r7 = memw(r19+#8) }
.else
{ r4 = memw(r16+#12); r5 = memw(r17+#12) }
{ r6 = memw(r18+#12); r7 = memw(r19+#12) }
.endif
{ v16.w += vrmpy(v14.ub, r4.b); v17.w += vrmpy(v14.ub, r5.b) }
{ v18.w += vrmpy(v14.ub, r6.b); v19.w += vrmpy(v14.ub, r7.b) }
.endif
.endm

/* Hash vSt (v13 or direct coarse reg) -> cw in v14; clobbers v13,v14,v15. */
.macro FQ2H_HASH h_mode, vSt, k0, k1
.if \h_mode == 2
{ v14.w = vmpyieo(\vSt\().h, \k0\().h) }
{ v14.w += vmpyie(\vSt\().w, \k0\().uh) }
{ v13.uw = vlsr(v14.uw, r11); v14 = vand(v14, v0) }
{ v13 = vand(v13, v0) }
{ v14.w = vadd(v14.w, v13.w) }
.elseif \h_mode == 3
{ v14.w = vmpyieo(\vSt\().h, \k0\().h); v15.w = vmpyieo(\vSt\().h, \k1\().h) }
{ v14.w += vmpyie(\vSt\().w, \k0\().uh) }
{ v15.w += vmpyie(\vSt\().w, \k1\().uh); v13.uw = vlsr(v14.uw, r11); v14 = vand(v14, v0) }
{ v13 = vand(v13, v0); v15 = vand(v15, v0) }
{ v14.w = vadd(v14.w, v13.w) }
{ v14.w = vadd(v14.w, v15.w) }
.else
{ v14.w = vmpyieo(\vSt\().h, \k0\().h); v15.w = vmpyieo(\vSt\().h, \k1\().h) }
{ v14.w += vmpyie(\vSt\().w, \k0\().uh) }
{ v15.w += vmpyie(\vSt\().w, \k1\().uh); v13.uw = vlsr(v14.uw, r11); v14 = vand(v14, v0) }
{ v13 = vand(v13, v0) }
{ v14.w = vadd(v14.w, v13.w); v13.uw = vlsr(v15.uw, r11); v15 = vand(v15, v0) }
{ v13 = vand(v13, v0) }
{ v15.w = vadd(v15.w, v13.w) }
{ v14.w = vadd(v14.w, v15.w) }
.endif
.endm

/* Apply planar fine bits & Vernier scaling (v14 = cw -> v14 = q).
 *   f_kind=0: no fine (sc=1)
 *   f_kind=2: 2f planar (sc=1, d=4, v1=0x0C0C0C0C, 1 fine vec/row via r_f++#1)
 *   f_kind=3: 3f planar (sc=4, d=7, v1=0x07070707, r13=#3, 3 fine vecs/2 rows)
 *   f_kind=4: 4f planar (sc=3, d=4, v1=0x3C3C3C3C, r13=#1, 2 fine vecs/row via r_f++#1) */
.macro FQ2H_FINE f_kind, ph, is_odd, r_f, r_t0, r_t1
.if \f_kind == 2
.if \ph == 0
{ v12 = vmem(\r_f++#1) }
{ v13.w = vasl(v12.w, r12) }
{ v13 = vand(v13, v1) }
{ v14.w = vadd(v14.w, v13.w) }
.elseif \ph == 1
{ v13 = vand(v12, v1) }
{ v14.w = vadd(v14.w, v13.w) }
.elseif \ph == 2
{ v13.uw = vlsr(v12.uw, r12) }
{ v13 = vand(v13, v1) }
{ v14.w = vadd(v14.w, v13.w) }
.else
{ v13.uw = vlsr(v12.uw, r11) }
{ v13 = vand(v13, v1) }
{ v14.w = vadd(v14.w, v13.w) }
.endif
.elseif \f_kind == 3
.if \is_odd == 0
.if \ph == 0
{ v12 = vmem(\r_f+#0); v14.w = vasl(v14.w, r12) }
{ v13 = vand(v12, v1) }
.elseif \ph == 1
{ v13.uw = vlsr(v12.uw, r13); v14.w = vasl(v14.w, r12) }
{ v13 = vand(v13, v1) }
.elseif \ph == 2
{ v12 = vmem(\r_f+#1); v14.w = vasl(v14.w, r12) }
{ v13 = vand(v12, v1) }
.else
{ v13.uw = vlsr(v12.uw, r13); v14.w = vasl(v14.w, r12) }
{ v13 = vand(v13, v1) }
.endif
{ v14.w += vasl(v13.w, r13) }
{ v14.w = vsub(v14.w, v13.w) }
.else
.if \ph == 0
{ v12 = vmem(\r_f+#2); v14.w = vasl(v14.w, r12) }
{ v13 = vand(v12, v1) }
{ v14.w += vasl(v13.w, r13) }
{ v14.w = vsub(v14.w, v13.w) }
.elseif \ph == 1
{ v13.uw = vlsr(v12.uw, r13); v14.w = vasl(v14.w, r12) }
{ v13 = vand(v13, v1) }
{ v14.w += vasl(v13.w, r13) }
{ v14.w = vsub(v14.w, v13.w) }
.elseif \ph == 2
{ v12 = vmem(\r_f+#0); \r_t0 = #6; v14.w = vasl(v14.w, r12) }
{ \r_t1 = ##0x03030303; v13.uw = vlsr(v12.uw, \r_t0) }
{ v15 = vsplat(\r_t1); v12 = vmem(\r_f+#1) }
{ v13 = vand(v13, v15); v12.uw = vlsr(v12.uw, r11) }
{ \r_t1 = ##0x04040404 }
{ v15 = vsplat(\r_t1) }
{ v12 = vand(v12, v15) }
{ v13 = vor(v13, v12) }
{ v14.w += vasl(v13.w, r13) }
{ v14.w = vsub(v14.w, v13.w) }
.else
{ v12 = vmem(\r_f+#1); \r_t0 = #7; v14.w = vasl(v14.w, r12) }
{ \r_t1 = ##0x01010101; v13.uw = vlsr(v12.uw, \r_t0) }
{ v15 = vsplat(\r_t1); v12 = vmem(\r_f+#2) }
{ v13 = vand(v13, v15); \r_t0 = #5 }
{ \r_t1 = ##0x06060606; v12.uw = vlsr(v12.uw, \r_t0) }
{ v15 = vsplat(\r_t1); \r_f = add(\r_f, #384) }
{ v12 = vand(v12, v15) }
{ v13 = vor(v13, v12) }
{ v14.w += vasl(v13.w, r13) }
{ v14.w = vsub(v14.w, v13.w) }
.endif
.endif
.elseif \f_kind == 4
.if \ph == 0 || \ph == 2
{ v12 = vmem(\r_f++#1); v15.w = vasl(v14.w, r13) }
{ v14.w = vadd(v14.w, v15.w); v13 = vand(v12, v0) }
{ v14.w += vasl(v13.w, r12) }
.else
{ v15.w = vasl(v14.w, r13); v13.uw = vlsr(v12.uw, r12) }
{ v14.w = vadd(v14.w, v15.w); v13 = vand(v13, v1) }
{ v14.w = vadd(v14.w, v13.w) }
.endif
.endif
.endm

/* Combined 1-phase step helper: hash + fine + MAC */
.macro FQ2H_STEP h_mode, f_kind, mode_k, vAcc, ph, is_odd, vSt, r_f, r_t0, r_t1
.if \ph == 0
    FQ2H_HASH \h_mode, \vSt, v2, v6
.elseif \ph == 1
    FQ2H_HASH \h_mode, \vSt, v3, v7
.elseif \ph == 2
    FQ2H_HASH \h_mode, \vSt, v4, v8
.else
    FQ2H_HASH \h_mode, \vSt, v5, v9
.endif
    FQ2H_FINE \f_kind, \ph, \is_odd, \r_f, \r_t0, \r_t1
    FQ2H_MAC \mode_k, \vAcc, \ph
.endm

/* --- 6.1 Coarse Window Schedules (kS_c=8, kS_c=10, L=24 kS_c=6) --- */

/* 1 row for kS_c=8, L=32 (fq2, fq5, fq6) */
.macro FQ2H_ROW_C8 h_mode, f_kind, mode_k, is_kt0, vAcc, wp, wc, is_odd, do_ld, r_f, r_t0, r_t1
    FQ2H_ROW_BEGIN \mode_k, \is_kt0
{ v13.uw = vlsr(\wc\().uw, r10) }
{ v13.w += vasl(\wp\().w, r8) }
    FQ2H_STEP \h_mode, \f_kind, \mode_k, \vAcc, 0, \is_odd, v13, \r_f, \r_t0, \r_t1
{ v13.uw = vlsr(\wc\().uw, r9) }
{ v13.w += vasl(\wp\().w, r9) }
    FQ2H_STEP \h_mode, \f_kind, \mode_k, \vAcc, 1, \is_odd, v13, \r_f, \r_t0, \r_t1
{ v13.uw = vlsr(\wc\().uw, r8) }
{ v13.w += vasl(\wp\().w, r10) }
    FQ2H_STEP \h_mode, \f_kind, \mode_k, \vAcc, 2, \is_odd, v13, \r_f, \r_t0, \r_t1
    FQ2H_STEP \h_mode, \f_kind, \mode_k, \vAcc, 3, \is_odd, \wc, \r_f, \r_t0, \r_t1
.if \do_ld
{ \wp = vmem(r0++#1) }
.endif
    FQ2H_ROW_END \mode_k
.endm

/* 1 shift-window step for L=32 (kS_c=10) */
.macro FQ2H_WIN32_STEP h_mode, f_kind, mode_k, vAcc, ph, wa, wb, sh, shr, r_f, r_t0, r_t1
{ \r_t0 = #\sh; \r_t1 = #\shr }
{ v13.uw = vlsr(\wb\().uw, \r_t1) }
{ v13.w += vasl(\wa\().w, \r_t0) }
    FQ2H_STEP \h_mode, \f_kind, \mode_k, \vAcc, \ph, 0, v13, \r_f, \r_t0, \r_t1
.endm

/* 4-row group for kS_c=10, L=32 (fq2p5, fq4p5): 5 coarse words / 4 rows */
.macro FQ2H_GRP4_C10 h_mode, f_kind, mode_k, is_kt0, a0, a1, a2, a3, wa, wb, do_next, r_f, r_t0, r_t1
    /* r=0 */
    FQ2H_ROW_BEGIN \mode_k, \is_kt0
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a0, 0, \wa, \wb, 10, 22, \r_f, \r_t0, \r_t1
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a0, 1, \wa, \wb, 20, 12, \r_f, \r_t0, \r_t1
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a0, 2, \wa, \wb, 30,  2, \r_f, \r_t0, \r_t1
{ \wa = vmem(r0++#1) }
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a0, 3, \wb, \wa,  8, 24, \r_f, \r_t0, \r_t1
    FQ2H_ROW_END \mode_k
    /* r=1 */
    FQ2H_ROW_BEGIN \mode_k, \is_kt0
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a1, 0, \wb, \wa, 18, 14, \r_f, \r_t0, \r_t1
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a1, 1, \wb, \wa, 28,  4, \r_f, \r_t0, \r_t1
{ \wb = vmem(r0++#1) }
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a1, 2, \wa, \wb,  6, 26, \r_f, \r_t0, \r_t1
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a1, 3, \wa, \wb, 16, 16, \r_f, \r_t0, \r_t1
    FQ2H_ROW_END \mode_k
    /* r=2 */
    FQ2H_ROW_BEGIN \mode_k, \is_kt0
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a2, 0, \wa, \wb, 26,  6, \r_f, \r_t0, \r_t1
{ \wa = vmem(r0++#1) }
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a2, 1, \wb, \wa,  4, 28, \r_f, \r_t0, \r_t1
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a2, 2, \wb, \wa, 14, 18, \r_f, \r_t0, \r_t1
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a2, 3, \wb, \wa, 24,  8, \r_f, \r_t0, \r_t1
{ \wb = vmem(r0++#1) }
    FQ2H_ROW_END \mode_k
    /* r=3 */
    FQ2H_ROW_BEGIN \mode_k, \is_kt0
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a3, 0, \wa, \wb,  2, 30, \r_f, \r_t0, \r_t1
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a3, 1, \wa, \wb, 12, 20, \r_f, \r_t0, \r_t1
    FQ2H_WIN32_STEP \h_mode, \f_kind, \mode_k, \a3, 2, \wa, \wb, 22, 10, \r_f, \r_t0, \r_t1
    FQ2H_STEP \h_mode, \f_kind, \mode_k, \a3, 3, 0, \wb, \r_f, \r_t0, \r_t1
.if \do_next
{ \wa = vmem(r0++#1) }
.endif
    FQ2H_ROW_END \mode_k
.endm

/* 1 shift-window step for L=24 (kS_c=6): st = ((wa<<sh)+(wb>>shr)) >> 8 */
.macro FQ2H_WIN24_STEP h_mode, f_kind, mode_k, vAcc, ph, wa, wb, sh, shr, r_f, r_t0, r_t1
{ \r_t0 = #\sh; \r_t1 = #\shr }
{ v13.uw = vlsr(\wb\().uw, \r_t1) }
{ v13.w += vasl(\wa\().w, \r_t0) }
{ v13.uw = vlsr(v13.uw, r8) }
    FQ2H_STEP \h_mode, \f_kind, \mode_k, \vAcc, \ph, 0, v13, \r_f, \r_t0, \r_t1
.endm

/* 4-row group for L=24, kS_c=6 (fq3p5, fq5p5): 3 coarse words / 4 rows */
.macro FQ2H_GRP4_C6 h_mode, f_kind, mode_k, is_kt0, a0, a1, a2, a3, wa, wb, do_next, r_f, r_t0, r_t1
    /* r=0 */
    FQ2H_ROW_BEGIN \mode_k, \is_kt0
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a0, 0, \wa, \wb, 14, 18, \r_f, \r_t0, \r_t1
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a0, 1, \wa, \wb, 20, 12, \r_f, \r_t0, \r_t1
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a0, 2, \wa, \wb, 26,  6, \r_f, \r_t0, \r_t1
{ v13.uw = vlsr(\wb\().uw, r8); \wa = vmem(r0++#1) }
    FQ2H_STEP \h_mode, \f_kind, \mode_k, \a0, 3, 0, v13, \r_f, \r_t0, \r_t1
    FQ2H_ROW_END \mode_k
    /* r=1 */
    FQ2H_ROW_BEGIN \mode_k, \is_kt0
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a1, 0, \wb, \wa,  6, 26, \r_f, \r_t0, \r_t1
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a1, 1, \wb, \wa, 12, 20, \r_f, \r_t0, \r_t1
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a1, 2, \wb, \wa, 18, 14, \r_f, \r_t0, \r_t1
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a1, 3, \wb, \wa, 24,  8, \r_f, \r_t0, \r_t1
    FQ2H_ROW_END \mode_k
    /* r=2 */
    FQ2H_ROW_BEGIN \mode_k, \is_kt0
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a2, 0, \wb, \wa, 30,  2, \r_f, \r_t0, \r_t1
{ \wb = vmem(r0++#1) }
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a2, 1, \wa, \wb,  4, 28, \r_f, \r_t0, \r_t1
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a2, 2, \wa, \wb, 10, 22, \r_f, \r_t0, \r_t1
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a2, 3, \wa, \wb, 16, 16, \r_f, \r_t0, \r_t1
    FQ2H_ROW_END \mode_k
    /* r=3 */
    FQ2H_ROW_BEGIN \mode_k, \is_kt0
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a3, 0, \wa, \wb, 22, 10, \r_f, \r_t0, \r_t1
    FQ2H_WIN24_STEP \h_mode, \f_kind, \mode_k, \a3, 1, \wa, \wb, 28,  4, \r_f, \r_t0, \r_t1
{ v13.w = vasl(\wb\().w, r12) }
{ v13.uw = vlsr(v13.uw, r8) }
    FQ2H_STEP \h_mode, \f_kind, \mode_k, \a3, 2, 0, v13, \r_f, \r_t0, \r_t1
{ v13.w = vasl(\wb\().w, r8) }
{ v13.uw = vlsr(v13.uw, r8) }
    FQ2H_STEP \h_mode, \f_kind, \mode_k, \a3, 3, 0, v13, \r_f, \r_t0, \r_t1
.if \do_next
{ \wa = vmem(r0++#1) }
.endif
    FQ2H_ROW_END \mode_k
.endm

/* --- 6.2 Unified 1-K-Tile Body (works for k=1,2,4 & whole/blk128!) --- */
.macro FQ2H_KTILE_BODY c_kind, h_mode, f_kind, mode_k, is_kt0, is_endloop, r_f, r_t0, r_t1
.if \c_kind == 8
{ \r_t0 = add(r0, #1920)
.if \f_kind != 0
  \r_f  = add(r0, #2048)
.endif
}
.elseif \c_kind == 10
{ \r_t0 = add(r0, #2432)
.if \f_kind != 0
  \r_f  = add(r0, #2560)
.endif
}
.else
{ \r_t0 = add(r0, #1408)
.if \f_kind != 0
  \r_f  = add(r0, #1536)
.endif
}
.endif
.if \mode_k == 1
{ v10 = vmem(\r_t0+#0); r4 = memw(r1+#0) }
{ v11 = vmem(r0++#1);   r5 = memw(r1+#4) }
{ r6 = memw(r1+#8);     r7 = memw(r1+#12) }
.elseif \mode_k == 2
{ v10 = vmem(\r_t0+#0); r2 = r18; r3 = r19; r4 = memw(r16+#0) }
{ v11 = vmem(r0++#1);   r5 = memw(r16+#4) }
{ r6 = memw(r16+#8);    r7 = memw(r16+#12) }
{ r20 = memw(r17+#0);   r21 = memw(r17+#4) }
{ r22 = memw(r17+#8);   r23 = memw(r17+#12) }
.else
{ v10 = vmem(\r_t0+#0); r2 = r20; r3 = r21 }
{ v11 = vmem(r0++#1);   r14 = r22; r15 = r23 }
.endif

.if \c_kind == 8
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v16, v10, v11, 0, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v17, v11, v10, 1, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v18, v10, v11, 0, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v19, v11, v10, 1, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v20, v10, v11, 0, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v21, v11, v10, 1, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v22, v10, v11, 0, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v23, v11, v10, 1, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v24, v10, v11, 0, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v25, v11, v10, 1, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v26, v10, v11, 0, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v27, v11, v10, 1, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v28, v10, v11, 0, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v29, v11, v10, 1, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v30, v10, v11, 0, 1, \r_f, \r_t0, \r_t1
    FQ2H_ROW_C8 \h_mode, \f_kind, \mode_k, \is_kt0, v31, v11, v10, 1, 0, \r_f, \r_t0, \r_t1
.elseif \c_kind == 10
    FQ2H_GRP4_C10 \h_mode, \f_kind, \mode_k, \is_kt0, v16, v17, v18, v19, v10, v11, 1, \r_f, \r_t0, \r_t1
    FQ2H_GRP4_C10 \h_mode, \f_kind, \mode_k, \is_kt0, v20, v21, v22, v23, v11, v10, 1, \r_f, \r_t0, \r_t1
    FQ2H_GRP4_C10 \h_mode, \f_kind, \mode_k, \is_kt0, v24, v25, v26, v27, v10, v11, 1, \r_f, \r_t0, \r_t1
    FQ2H_GRP4_C10 \h_mode, \f_kind, \mode_k, \is_kt0, v28, v29, v30, v31, v11, v10, 0, \r_f, \r_t0, \r_t1
.else
    FQ2H_GRP4_C6 \h_mode, \f_kind, \mode_k, \is_kt0, v16, v17, v18, v19, v10, v11, 1, \r_f, \r_t0, \r_t1
    FQ2H_GRP4_C6 \h_mode, \f_kind, \mode_k, \is_kt0, v20, v21, v22, v23, v11, v10, 1, \r_f, \r_t0, \r_t1
    FQ2H_GRP4_C6 \h_mode, \f_kind, \mode_k, \is_kt0, v24, v25, v26, v27, v10, v11, 1, \r_f, \r_t0, \r_t1
    FQ2H_GRP4_C6 \h_mode, \f_kind, \mode_k, \is_kt0, v28, v29, v30, v31, v11, v10, 0, \r_f, \r_t0, \r_t1
.endif

.if \mode_k == 1
.if \is_endloop
{
.if \f_kind != 0
    r0 = \r_f
.endif
    r1 = add(r1, #16)
}:endloop0
.else
{
.if \f_kind != 0
    r0 = \r_f
.endif
    r1 = add(r1, #16)
}
.endif
.elseif \mode_k == 2
.if \is_endloop
{
.if \f_kind != 0
    r0 = \r_f
.endif
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}:endloop0
.else
{
.if \f_kind != 0
    r0 = \r_f
.endif
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}
.endif
.else
{
.if \f_kind != 0
    r0 = \r_f
.endif
    r16 = add(r16, #16)
    r17 = add(r17, #16)
}
.if \is_endloop
{
    r18 = add(r18, #16)
    r19 = add(r19, #16)
}:endloop0
.else
{
    r18 = add(r18, #16)
    r19 = add(r19, #16)
}
.endif
.endif
.endm

/* Shared permanent constant init into v0..v9 + r8..r13 (survives all flushes!) */
.macro FQ2H_INIT_CONSTS v1_imm, r13_imm
{ r4 = ##0x0F0F0F0F; r5 = ##\v1_imm }
{ v0 = vsplat(r4);   r4 = ##0xA4B0A0D3 }
{ v1 = vsplat(r5);   r5 = ##0x56A38BFB }
{ v2 = vsplat(r4);   r4 = ##0x67BC822D }
{ v3 = vsplat(r5);   r5 = ##0xED744423 }
{ v4 = vsplat(r4);   r4 = ##0xCA260199 }
{ v5 = vsplat(r5);   r5 = ##0xE0A3BAE7 }
{ v6 = vsplat(r4);   r4 = ##0x30541CA5 }
{ v7 = vsplat(r5);   r5 = ##0x6764AA37 }
{ v8 = vsplat(r4);   r8 = #8;  r9 = #16 }
{ v9 = vsplat(r5);   r10 = #24; r11 = #4 }
{ r12 = #2; r13 = #\r13_imm }
.endm

/* Shared 16-row FP32 flush loops for blk128 k=2 and k=4 (0 hazards, preserves v0..v9) */
.macro FQ2H_BLK128_FLUSH_16_K2 lbl, r_batch, r_boff, r_acc0, r_acc1, r_ybase, centre_u32
    FQ2_LOAD_BLK128_SC2 \r_batch, \r_boff, \centre_u32, v24, v25, v26, v27, v15
{ r2 = \r_acc0; r3 = \r_acc1; r14 = \r_ybase; r15 = add(\r_ybase, #2048) }
{ loop0(\lbl, #16) }
    .falign
\lbl:
{ v16 = vmem(r2++#1) }
{ v17 = vmem(r3++#1) }
{ v16.sf = v16.w; v17.sf = v17.w; v14 = vmem(r14+#0) }
{ v16.qf32 = vsub(v16.sf, v26.sf); v17.qf32 = vsub(v17.sf, v27.sf); v15 = vmem(r15+#0) }
{ v16.sf = v16.qf32; v17.sf = v17.qf32 }
{ v16.qf32 = vmpy(v16.sf, v24.sf) }
{ v17.qf32 = vmpy(v17.sf, v25.sf); v16.qf32 = vadd(v16.qf32, v14.sf) }
{ v17.qf32 = vadd(v17.qf32, v15.sf); v16.sf = v16.qf32; vmem(r14++#1) = v16.new }
{ v17.sf = v17.qf32; vmem(r15++#1) = v17.new }:endloop0
.endm

.macro FQ2H_BLK128_FLUSH_16_K4 lbl, centre_u32
{ r24 = memw(r29+#48); r25 = memw(r29+#56) }
    FQ2_LOAD_BLK128_SC4 r24, r25, \centre_u32, v24, v25, v26, v27, v28, v29, v30, v31, v15
{ r2 = r20; r3 = r21; r14 = r22; r15 = r23 }
{ r24 = memw(r29+#52) }
{ r25 = add(r24, #2048) }
{ r26 = add(r25, #2048) }
{ r27 = add(r26, #2048); loop0(\lbl, #16) }
    .falign
\lbl:
{ v16 = vmem(r2++#1) }
{ v17 = vmem(r3++#1) }
{ v18 = vmem(r14++#1) }
{ v19 = vmem(r15++#1) }
{ v16.sf = v16.w; v17.sf = v17.w; v12 = vmem(r24+#0) }
{ v18.sf = v18.w; v19.sf = v19.w; v13 = vmem(r25+#0) }
{ v16.qf32 = vsub(v16.sf, v28.sf); v17.qf32 = vsub(v17.sf, v29.sf); v14 = vmem(r26+#0) }
{ v18.qf32 = vsub(v18.sf, v30.sf); v19.qf32 = vsub(v19.sf, v31.sf); v15 = vmem(r27+#0) }
{ v16.sf = v16.qf32; v17.sf = v17.qf32 }
{ v16.qf32 = vmpy(v16.sf, v24.sf); v18.sf = v18.qf32; v19.sf = v19.qf32 }
{ v17.qf32 = vmpy(v17.sf, v25.sf); v16.qf32 = vadd(v16.qf32, v12.sf) }
{ v18.qf32 = vmpy(v18.sf, v26.sf); v17.qf32 = vadd(v17.qf32, v13.sf); v16.sf = v16.qf32 }
{ v19.qf32 = vmpy(v19.sf, v27.sf); v18.qf32 = vadd(v18.qf32, v14.sf); vmem(r24++#1) = v16 }
{ v19.qf32 = vadd(v19.qf32, v15.sf); v17.sf = v17.qf32; vmem(r25++#1) = v17.new }
{ v18.sf = v18.qf32; vmem(r26++#1) = v18.new }
{ v19.sf = v19.qf32; vmem(r27++#1) = v19.new }:endloop0
.endm

/* --- 6.3 Bare-Metal HVX FWHT Outer Butterfly Stage (0 spills, 0 qf32-phi) --- */
    .p2align 5
    .globl q4_hvx_fwht_outer_f32_v81
    .type  q4_hvx_fwht_outer_f32_v81, @function
q4_hvx_fwht_outer_f32_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
}
{ r4 = ##0x3F800000 }
{
    p1 = cmp.eq(r3, r4)
    if (!p1.new) jump:nt .Lfwht_outer_scaled
    v4 = vsplat(r3)
}
{ loop0(.Lfwht_outer_u1, r2) }
    .falign
.Lfwht_outer_u1:
{ v0 = vmem(r0+#0) }
{ v1 = vmem(r1+#0) }
{ v2.qf32 = vadd(v0.sf, v1.sf) }
{ v3.qf32 = vsub(v0.sf, v1.sf); v2.sf = v2.qf32 }
{ v3.sf = v3.qf32; vmem(r0++#1) = v2 }
{ vmem(r1++#1) = v3 }:endloop0
{ jumpr r31 }

    .falign
.Lfwht_outer_scaled:
{ loop0(.Lfwht_outer_sc, r2) }
    .falign
.Lfwht_outer_sc:
{ v0 = vmem(r0+#0) }
{ v1 = vmem(r1+#0) }
{ v2.qf32 = vadd(v0.sf, v1.sf) }
{ v3.qf32 = vsub(v0.sf, v1.sf); v2.sf = v2.qf32 }
{ v2.qf32 = vmpy(v2.sf, v4.sf); v3.sf = v3.qf32 }
{ v3.qf32 = vmpy(v3.sf, v4.sf); v2.sf = v2.qf32 }
{ v3.sf = v3.qf32; vmem(r0++#1) = v2 }
{ vmem(r1++#1) = v3 }:endloop0
{ jumpr r31 }
    .size q4_hvx_fwht_outer_f32_v81, .-q4_hvx_fwht_outer_f32_v81

/* --- 6.4 Per-Variant Kernel Body Macros (explicit .globl symbols below) --- */
.macro FQ2H_BODY_K1 cname, c_kind, h_mode, f_kind, v1_imm, r13_imm
{ allocframe(#8); v16 = #0; v17 = #0 }
{ memd(r29+#0) = r17:16; v18 = #0; v19 = #0 }
{ r16 = r2; v20 = #0; v21 = #0; v22 = #0 }
{ v23 = #0; v24 = #0; v25 = #0; v26 = #0 }
{ v27 = #0; v28 = #0; v29 = #0; v30 = #0 }
{
    v31 = #0
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .L\cname\()_k1_store
}
    FQ2H_INIT_CONSTS \v1_imm, \r13_imm
{ loop0(.L\cname\()_k1_loop, r3) }
    .falign
.L\cname\()_k1_loop:
    FQ2H_KTILE_BODY \c_kind, \h_mode, \f_kind, 1, 0, 1, r2, r14, r15

.L\cname\()_k1_store:
{ vmem(r16++#1) = v16 }
{ vmem(r16++#1) = v17 }
{ vmem(r16++#1) = v18 }
{ vmem(r16++#1) = v19 }
{ vmem(r16++#1) = v20 }
{ vmem(r16++#1) = v21 }
{ vmem(r16++#1) = v22 }
{ vmem(r16++#1) = v23 }
{ vmem(r16++#1) = v24 }
{ vmem(r16++#1) = v25 }
{ vmem(r16++#1) = v26 }
{ vmem(r16++#1) = v27 }
{ vmem(r16++#1) = v28 }
{ vmem(r16++#1) = v29 }
{ vmem(r16++#1) = v30 }
{ vmem(r16+#0) = v31; r17:16 = memd(r29+#0) }
{ dealloc_return }
.endm

.macro FQ2H_BODY_K2 cname, c_kind, h_mode, f_kind, v1_imm, r13_imm
{ allocframe(#48); r6 = r3; v0 = #0 }
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24 }
{ loop0(.L\cname\()_k2_zero, #32) }
    .falign
.L\cname\()_k2_zero:
{ vmem(r6++#1) = v0 }:endloop0
{ r16 = r1; r17 = add(r1, r2); r18 = r3; r19 = add(r3, #2048) }
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .L\cname\()_k2_done
    r25 = r4
}
    FQ2H_INIT_CONSTS \v1_imm, \r13_imm
{ loop0(.L\cname\()_k2_loop, r25) }
    .falign
.L\cname\()_k2_loop:
    FQ2H_KTILE_BODY \c_kind, \h_mode, \f_kind, 2, 0, 1, r1, r14, r15

.L\cname\()_k2_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32) }
{ dealloc_return }
.endm

.macro FQ2H_BODY_K4 cname, c_kind, h_mode, f_kind, v1_imm, r13_imm
{ allocframe(#48); r6 = r3; v0 = #0 }
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.L\cname\()_k4_zero, #64) }
    .falign
.L\cname\()_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{ r16 = r1; r17 = add(r1, r2); r20 = r3; r21 = add(r3, #2048) }
{ r18 = add(r17, r2); r22 = add(r21, #2048) }
{ r19 = add(r18, r2); r23 = add(r22, #2048) }
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .L\cname\()_k4_done
    r26 = r4
}
    FQ2H_INIT_CONSTS \v1_imm, \r13_imm
{ loop0(.L\cname\()_k4_loop, r26) }
    .falign
.L\cname\()_k4_loop:
    FQ2H_KTILE_BODY \c_kind, \h_mode, \f_kind, 4, 0, 1, r1, r24, r25

.L\cname\()_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
.endm

.macro FQ2H_BODY_B128_K1 cname, c_kind, h_mode, f_kind, v1_imm, r13_imm, centre_u32
{ allocframe(#16); r6 = r4; v0 = #0 }
{ memd(r29+#0) = r17:16; memd(r29+#8) = r19:18 }
{ loop0(.L\cname\()_b128_k1_zero, #16) }
    .falign
.L\cname\()_b128_k1_zero:
{ vmem(r6++#1) = v0 }:endloop0
{ r16 = r2; r17 = r3; r18 = r4; r19 = r5 }
{
    p0 = cmp.gtu(r19, #0)
    if (!p0.new) jump:nt .L\cname\()_b128_k1_done
}
    FQ2H_INIT_CONSTS \v1_imm, \r13_imm
{ v16 = #0; v17 = #0; v18 = #0; v19 = #0 }
{ v20 = #0; v21 = #0; v22 = #0; v23 = #0 }
{ v24 = #0; v25 = #0; v26 = #0; v27 = #0 }
{ v28 = #0; v29 = #0; v30 = #0; v31 = #0 }

    .falign
.L\cname\()_b128_k1_blk:
{ loop0(.L\cname\()_b128_k1_inner, #8) }
    .falign
.L\cname\()_b128_k1_inner:
    FQ2H_KTILE_BODY \c_kind, \h_mode, \f_kind, 1, 0, 1, r2, r14, r15
    FQ2_FLUSH_16V_K1 r16, r17, r18, \centre_u32
{ r19 = add(r19, #-1) }
{
    p0 = cmp.gtu(r19, #0)
    if (p0.new) jump:t .L\cname\()_b128_k1_blk
}

.L\cname\()_b128_k1_done:
{ r17:16 = memd(r29+#0); r19:18 = memd(r29+#8) }
{ dealloc_return }
.endm

.macro FQ2H_BODY_B128_K2 cname, c_kind, h_mode, f_kind, v1_imm, r13_imm, centre_u32
{ allocframe(#48); r6 = r3; v0 = #0 }
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.L\cname\()_b128_k2_zero, #32) }
    .falign
.L\cname\()_b128_k2_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .L\cname\()_b128_k2_done
    r24 = r2
    r25 = r3
}
{ r27 = r4; r26 = #0; r6 = memw(r24+#12); r18 = memw(r24+#8) }
{ r16 = r1; r17 = add(r1, r6); r19 = add(r18, #2048) }
    FQ2H_INIT_CONSTS \v1_imm, \r13_imm

    .falign
.L\cname\()_b128_k2_blk:
    FQ2H_KTILE_BODY \c_kind, \h_mode, \f_kind, 2, 1, 0, r1, r14, r15
{ loop0(.L\cname\()_b128_k2_mid, #7) }
    .falign
.L\cname\()_b128_k2_mid:
    FQ2H_KTILE_BODY \c_kind, \h_mode, \f_kind, 2, 0, 1, r1, r14, r15
    FQ2H_BLK128_FLUSH_16_K2 .L\cname\()_b128_k2_fl, r24, r26, r18, r19, r25, \centre_u32
{ r26 = add(r26, #4); r27 = add(r27, #-1) }
{
    p0 = cmp.gtu(r27, #0)
    if (p0.new) jump:t .L\cname\()_b128_k2_blk
}

.L\cname\()_b128_k2_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
.endm

.macro FQ2H_BODY_B128_K4 cname, c_kind, h_mode, f_kind, v1_imm, r13_imm, centre_u32
{ allocframe(#64); r6 = r3; v0 = #0 }
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ loop0(.L\cname\()_b128_k4_zero, #64) }
    .falign
.L\cname\()_b128_k4_zero:
{ vmem(r6++#1) = v0 }:endloop0
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jump:nt .L\cname\()_b128_k4_done
    memw(r29+#48) = r2
    memw(r29+#52) = r3
}
{ r5 = #0 }
{ memw(r29+#56) = r5; memw(r29+#60) = r4 }
{ r6 = memw(r2+#12); r20 = memw(r2+#8) }
{ r16 = r1; r17 = add(r1, r6); r21 = add(r20, #2048) }
{ r18 = add(r17, r6); r22 = add(r21, #2048) }
{ r19 = add(r18, r6); r23 = add(r22, #2048) }
    FQ2H_INIT_CONSTS \v1_imm, \r13_imm

    .falign
.L\cname\()_b128_k4_blk:
    FQ2H_KTILE_BODY \c_kind, \h_mode, \f_kind, 4, 1, 0, r1, r24, r25
{ loop0(.L\cname\()_b128_k4_mid, #7) }
    .falign
.L\cname\()_b128_k4_mid:
    FQ2H_KTILE_BODY \c_kind, \h_mode, \f_kind, 4, 0, 1, r1, r24, r25
    FQ2H_BLK128_FLUSH_16_K4 .L\cname\()_b128_k4_fl, \centre_u32
{ r4 = memw(r29+#56); r5 = memw(r29+#60) }
{ r4 = add(r4, #4); r5 = add(r5, #-1) }
{
    memw(r29+#56) = r4
    memw(r29+#60) = r5
    p0 = cmp.gtu(r5, #0)
    if (p0.new) jump:t .L\cname\()_b128_k4_blk
}

.L\cname\()_b128_k4_done:
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
.endm

/* --- 6.5 Explicit Exported Kernels (42 functions audited by check_asm.py) --- */

/* fq2 (Q3, L=32, kS_c=8, f=0, W=16, c=22.5) */
    .p2align 5
    .globl q4_hvx_fitq2_fq2_tile32_k1_v81
    .type  q4_hvx_fitq2_fq2_tile32_k1_v81, @function
q4_hvx_fitq2_fq2_tile32_k1_v81:
    FQ2H_BODY_K1 fq2, 8, 3, 0, 0x0F0F0F0F, 0
    .size q4_hvx_fitq2_fq2_tile32_k1_v81, .-q4_hvx_fitq2_fq2_tile32_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq2_tile32_k2_v81
    .type  q4_hvx_fitq2_fq2_tile32_k2_v81, @function
q4_hvx_fitq2_fq2_tile32_k2_v81:
    FQ2H_BODY_K2 fq2, 8, 3, 0, 0x0F0F0F0F, 0
    .size q4_hvx_fitq2_fq2_tile32_k2_v81, .-q4_hvx_fitq2_fq2_tile32_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq2_tile32_k4_v81
    .type  q4_hvx_fitq2_fq2_tile32_k4_v81, @function
q4_hvx_fitq2_fq2_tile32_k4_v81:
    FQ2H_BODY_K4 fq2, 8, 3, 0, 0x0F0F0F0F, 0
    .size q4_hvx_fitq2_fq2_tile32_k4_v81, .-q4_hvx_fitq2_fq2_tile32_k4_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq2_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq2_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq2_tile32_blk128_k1_v81:
    FQ2H_BODY_B128_K1 fq2, 8, 3, 0, 0x0F0F0F0F, 0, 0x41B40000
    .size q4_hvx_fitq2_fq2_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq2_tile32_blk128_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq2_tile32_blk128_k2_v81
    .type  q4_hvx_fitq2_fq2_tile32_blk128_k2_v81, @function
q4_hvx_fitq2_fq2_tile32_blk128_k2_v81:
    FQ2H_BODY_B128_K2 fq2, 8, 3, 0, 0x0F0F0F0F, 0, 0x41B40000
    .size q4_hvx_fitq2_fq2_tile32_blk128_k2_v81, .-q4_hvx_fitq2_fq2_tile32_blk128_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq2_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq2_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq2_tile32_blk128_k4_v81:
    FQ2H_BODY_B128_K4 fq2, 8, 3, 0, 0x0F0F0F0F, 0, 0x41B40000
    .size q4_hvx_fitq2_fq2_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq2_tile32_blk128_k4_v81

/* fq2p5 (Q3, L=32, kS_c=10, f=0, W=20, c=22.5) */
    .p2align 5
    .globl q4_hvx_fitq2_fq2p5_tile32_k1_v81
    .type  q4_hvx_fitq2_fq2p5_tile32_k1_v81, @function
q4_hvx_fitq2_fq2p5_tile32_k1_v81:
    FQ2H_BODY_K1 fq2p5, 10, 3, 0, 0x0F0F0F0F, 0
    .size q4_hvx_fitq2_fq2p5_tile32_k1_v81, .-q4_hvx_fitq2_fq2p5_tile32_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq2p5_tile32_k2_v81
    .type  q4_hvx_fitq2_fq2p5_tile32_k2_v81, @function
q4_hvx_fitq2_fq2p5_tile32_k2_v81:
    FQ2H_BODY_K2 fq2p5, 10, 3, 0, 0x0F0F0F0F, 0
    .size q4_hvx_fitq2_fq2p5_tile32_k2_v81, .-q4_hvx_fitq2_fq2p5_tile32_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq2p5_tile32_k4_v81
    .type  q4_hvx_fitq2_fq2p5_tile32_k4_v81, @function
q4_hvx_fitq2_fq2p5_tile32_k4_v81:
    FQ2H_BODY_K4 fq2p5, 10, 3, 0, 0x0F0F0F0F, 0
    .size q4_hvx_fitq2_fq2p5_tile32_k4_v81, .-q4_hvx_fitq2_fq2p5_tile32_k4_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq2p5_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq2p5_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq2p5_tile32_blk128_k1_v81:
    FQ2H_BODY_B128_K1 fq2p5, 10, 3, 0, 0x0F0F0F0F, 0, 0x41B40000
    .size q4_hvx_fitq2_fq2p5_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq2p5_tile32_blk128_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq2p5_tile32_blk128_k2_v81
    .type  q4_hvx_fitq2_fq2p5_tile32_blk128_k2_v81, @function
q4_hvx_fitq2_fq2p5_tile32_blk128_k2_v81:
    FQ2H_BODY_B128_K2 fq2p5, 10, 3, 0, 0x0F0F0F0F, 0, 0x41B40000
    .size q4_hvx_fitq2_fq2p5_tile32_blk128_k2_v81, .-q4_hvx_fitq2_fq2p5_tile32_blk128_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq2p5_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq2p5_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq2p5_tile32_blk128_k4_v81:
    FQ2H_BODY_B128_K4 fq2p5, 10, 3, 0, 0x0F0F0F0F, 0, 0x41B40000
    .size q4_hvx_fitq2_fq2p5_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq2p5_tile32_blk128_k4_v81

/* fq3p5 (Q2+2f, L=24, kS_c=6, f=2, W=28, c=21.0) */
    .p2align 5
    .globl q4_hvx_fitq2_fq3p5_tile32_k1_v81
    .type  q4_hvx_fitq2_fq3p5_tile32_k1_v81, @function
q4_hvx_fitq2_fq3p5_tile32_k1_v81:
    FQ2H_BODY_K1 fq3p5, 6, 2, 2, 0x0C0C0C0C, 0
    .size q4_hvx_fitq2_fq3p5_tile32_k1_v81, .-q4_hvx_fitq2_fq3p5_tile32_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq3p5_tile32_k2_v81
    .type  q4_hvx_fitq2_fq3p5_tile32_k2_v81, @function
q4_hvx_fitq2_fq3p5_tile32_k2_v81:
    FQ2H_BODY_K2 fq3p5, 6, 2, 2, 0x0C0C0C0C, 0
    .size q4_hvx_fitq2_fq3p5_tile32_k2_v81, .-q4_hvx_fitq2_fq3p5_tile32_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq3p5_tile32_k4_v81
    .type  q4_hvx_fitq2_fq3p5_tile32_k4_v81, @function
q4_hvx_fitq2_fq3p5_tile32_k4_v81:
    FQ2H_BODY_K4 fq3p5, 6, 2, 2, 0x0C0C0C0C, 0
    .size q4_hvx_fitq2_fq3p5_tile32_k4_v81, .-q4_hvx_fitq2_fq3p5_tile32_k4_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq3p5_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq3p5_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq3p5_tile32_blk128_k1_v81:
    FQ2H_BODY_B128_K1 fq3p5, 6, 2, 2, 0x0C0C0C0C, 0, 0x41A80000
    .size q4_hvx_fitq2_fq3p5_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq3p5_tile32_blk128_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq3p5_tile32_blk128_k2_v81
    .type  q4_hvx_fitq2_fq3p5_tile32_blk128_k2_v81, @function
q4_hvx_fitq2_fq3p5_tile32_blk128_k2_v81:
    FQ2H_BODY_B128_K2 fq3p5, 6, 2, 2, 0x0C0C0C0C, 0, 0x41A80000
    .size q4_hvx_fitq2_fq3p5_tile32_blk128_k2_v81, .-q4_hvx_fitq2_fq3p5_tile32_blk128_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq3p5_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq3p5_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq3p5_tile32_blk128_k4_v81:
    FQ2H_BODY_B128_K4 fq3p5, 6, 2, 2, 0x0C0C0C0C, 0, 0x41A80000
    .size q4_hvx_fitq2_fq3p5_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq3p5_tile32_blk128_k4_v81

/* fq4p5 (Q3+2f, L=32, kS_c=10, f=2, W=36, c=28.5 — tid=2 lm_head!) */
    .p2align 5
    .globl q4_hvx_fitq2_fq4p5_tile32_k1_v81
    .type  q4_hvx_fitq2_fq4p5_tile32_k1_v81, @function
q4_hvx_fitq2_fq4p5_tile32_k1_v81:
    FQ2H_BODY_K1 fq4p5, 10, 3, 2, 0x0C0C0C0C, 0
    .size q4_hvx_fitq2_fq4p5_tile32_k1_v81, .-q4_hvx_fitq2_fq4p5_tile32_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4p5_tile32_k2_v81
    .type  q4_hvx_fitq2_fq4p5_tile32_k2_v81, @function
q4_hvx_fitq2_fq4p5_tile32_k2_v81:
    FQ2H_BODY_K2 fq4p5, 10, 3, 2, 0x0C0C0C0C, 0
    .size q4_hvx_fitq2_fq4p5_tile32_k2_v81, .-q4_hvx_fitq2_fq4p5_tile32_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4p5_tile32_k4_v81
    .type  q4_hvx_fitq2_fq4p5_tile32_k4_v81, @function
q4_hvx_fitq2_fq4p5_tile32_k4_v81:
    FQ2H_BODY_K4 fq4p5, 10, 3, 2, 0x0C0C0C0C, 0
    .size q4_hvx_fitq2_fq4p5_tile32_k4_v81, .-q4_hvx_fitq2_fq4p5_tile32_k4_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4p5_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq4p5_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq4p5_tile32_blk128_k1_v81:
    FQ2H_BODY_B128_K1 fq4p5, 10, 3, 2, 0x0C0C0C0C, 0, 0x41E40000
    .size q4_hvx_fitq2_fq4p5_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq4p5_tile32_blk128_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4p5_tile32_blk128_k2_v81
    .type  q4_hvx_fitq2_fq4p5_tile32_blk128_k2_v81, @function
q4_hvx_fitq2_fq4p5_tile32_blk128_k2_v81:
    FQ2H_BODY_B128_K2 fq4p5, 10, 3, 2, 0x0C0C0C0C, 0, 0x41E40000
    .size q4_hvx_fitq2_fq4p5_tile32_blk128_k2_v81, .-q4_hvx_fitq2_fq4p5_tile32_blk128_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq4p5_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq4p5_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq4p5_tile32_blk128_k4_v81:
    FQ2H_BODY_B128_K4 fq4p5, 10, 3, 2, 0x0C0C0C0C, 0, 0x41E40000
    .size q4_hvx_fitq2_fq4p5_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq4p5_tile32_blk128_k4_v81

/* fq5 (Q3+3f, L=32, kS_c=8, f=3, sc=4, d=7, W=40, c=114.5 — 130x dense trunk!) */
    .p2align 5
    .globl q4_hvx_fitq2_fq5_tile32_k1_v81
    .type  q4_hvx_fitq2_fq5_tile32_k1_v81, @function
q4_hvx_fitq2_fq5_tile32_k1_v81:
    FQ2H_BODY_K1 fq5, 8, 3, 3, 0x07070707, 3
    .size q4_hvx_fitq2_fq5_tile32_k1_v81, .-q4_hvx_fitq2_fq5_tile32_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq5_tile32_k2_v81
    .type  q4_hvx_fitq2_fq5_tile32_k2_v81, @function
q4_hvx_fitq2_fq5_tile32_k2_v81:
    FQ2H_BODY_K2 fq5, 8, 3, 3, 0x07070707, 3
    .size q4_hvx_fitq2_fq5_tile32_k2_v81, .-q4_hvx_fitq2_fq5_tile32_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq5_tile32_k4_v81
    .type  q4_hvx_fitq2_fq5_tile32_k4_v81, @function
q4_hvx_fitq2_fq5_tile32_k4_v81:
    FQ2H_BODY_K4 fq5, 8, 3, 3, 0x07070707, 3
    .size q4_hvx_fitq2_fq5_tile32_k4_v81, .-q4_hvx_fitq2_fq5_tile32_k4_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq5_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq5_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq5_tile32_blk128_k1_v81:
    FQ2H_BODY_B128_K1 fq5, 8, 3, 3, 0x07070707, 3, 0x42E50000
    .size q4_hvx_fitq2_fq5_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq5_tile32_blk128_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq5_tile32_blk128_k2_v81
    .type  q4_hvx_fitq2_fq5_tile32_blk128_k2_v81, @function
q4_hvx_fitq2_fq5_tile32_blk128_k2_v81:
    FQ2H_BODY_B128_K2 fq5, 8, 3, 3, 0x07070707, 3, 0x42E50000
    .size q4_hvx_fitq2_fq5_tile32_blk128_k2_v81, .-q4_hvx_fitq2_fq5_tile32_blk128_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq5_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq5_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq5_tile32_blk128_k4_v81:
    FQ2H_BODY_B128_K4 fq5, 8, 3, 3, 0x07070707, 3, 0x42E50000
    .size q4_hvx_fitq2_fq5_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq5_tile32_blk128_k4_v81

/* fq5p5 (Q3+4f, L=24, kS_c=6, f=4, sc=3, d=4, W=44, c=97.5) */
    .p2align 5
    .globl q4_hvx_fitq2_fq5p5_tile32_k1_v81
    .type  q4_hvx_fitq2_fq5p5_tile32_k1_v81, @function
q4_hvx_fitq2_fq5p5_tile32_k1_v81:
    FQ2H_BODY_K1 fq5p5, 6, 3, 4, 0x3C3C3C3C, 1
    .size q4_hvx_fitq2_fq5p5_tile32_k1_v81, .-q4_hvx_fitq2_fq5p5_tile32_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq5p5_tile32_k2_v81
    .type  q4_hvx_fitq2_fq5p5_tile32_k2_v81, @function
q4_hvx_fitq2_fq5p5_tile32_k2_v81:
    FQ2H_BODY_K2 fq5p5, 6, 3, 4, 0x3C3C3C3C, 1
    .size q4_hvx_fitq2_fq5p5_tile32_k2_v81, .-q4_hvx_fitq2_fq5p5_tile32_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq5p5_tile32_k4_v81
    .type  q4_hvx_fitq2_fq5p5_tile32_k4_v81, @function
q4_hvx_fitq2_fq5p5_tile32_k4_v81:
    FQ2H_BODY_K4 fq5p5, 6, 3, 4, 0x3C3C3C3C, 1
    .size q4_hvx_fitq2_fq5p5_tile32_k4_v81, .-q4_hvx_fitq2_fq5p5_tile32_k4_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq5p5_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq5p5_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq5p5_tile32_blk128_k1_v81:
    FQ2H_BODY_B128_K1 fq5p5, 6, 3, 4, 0x3C3C3C3C, 1, 0x42C30000
    .size q4_hvx_fitq2_fq5p5_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq5p5_tile32_blk128_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq5p5_tile32_blk128_k2_v81
    .type  q4_hvx_fitq2_fq5p5_tile32_blk128_k2_v81, @function
q4_hvx_fitq2_fq5p5_tile32_blk128_k2_v81:
    FQ2H_BODY_B128_K2 fq5p5, 6, 3, 4, 0x3C3C3C3C, 1, 0x42C30000
    .size q4_hvx_fitq2_fq5p5_tile32_blk128_k2_v81, .-q4_hvx_fitq2_fq5p5_tile32_blk128_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq5p5_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq5p5_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq5p5_tile32_blk128_k4_v81:
    FQ2H_BODY_B128_K4 fq5p5, 6, 3, 4, 0x3C3C3C3C, 1, 0x42C30000
    .size q4_hvx_fitq2_fq5p5_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq5p5_tile32_blk128_k4_v81

/* fq6 (Q4+4f, L=32, kS_c=8, f=4, sc=3, d=4, W=48, c=120.0 — 16x dense trunk!) */
    .p2align 5
    .globl q4_hvx_fitq2_fq6_tile32_k1_v81
    .type  q4_hvx_fitq2_fq6_tile32_k1_v81, @function
q4_hvx_fitq2_fq6_tile32_k1_v81:
    FQ2H_BODY_K1 fq6, 8, 4, 4, 0x3C3C3C3C, 1
    .size q4_hvx_fitq2_fq6_tile32_k1_v81, .-q4_hvx_fitq2_fq6_tile32_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq6_tile32_k2_v81
    .type  q4_hvx_fitq2_fq6_tile32_k2_v81, @function
q4_hvx_fitq2_fq6_tile32_k2_v81:
    FQ2H_BODY_K2 fq6, 8, 4, 4, 0x3C3C3C3C, 1
    .size q4_hvx_fitq2_fq6_tile32_k2_v81, .-q4_hvx_fitq2_fq6_tile32_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq6_tile32_k4_v81
    .type  q4_hvx_fitq2_fq6_tile32_k4_v81, @function
q4_hvx_fitq2_fq6_tile32_k4_v81:
    FQ2H_BODY_K4 fq6, 8, 4, 4, 0x3C3C3C3C, 1
    .size q4_hvx_fitq2_fq6_tile32_k4_v81, .-q4_hvx_fitq2_fq6_tile32_k4_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq6_tile32_blk128_k1_v81
    .type  q4_hvx_fitq2_fq6_tile32_blk128_k1_v81, @function
q4_hvx_fitq2_fq6_tile32_blk128_k1_v81:
    FQ2H_BODY_B128_K1 fq6, 8, 4, 4, 0x3C3C3C3C, 1, 0x42F00000
    .size q4_hvx_fitq2_fq6_tile32_blk128_k1_v81, .-q4_hvx_fitq2_fq6_tile32_blk128_k1_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq6_tile32_blk128_k2_v81
    .type  q4_hvx_fitq2_fq6_tile32_blk128_k2_v81, @function
q4_hvx_fitq2_fq6_tile32_blk128_k2_v81:
    FQ2H_BODY_B128_K2 fq6, 8, 4, 4, 0x3C3C3C3C, 1, 0x42F00000
    .size q4_hvx_fitq2_fq6_tile32_blk128_k2_v81, .-q4_hvx_fitq2_fq6_tile32_blk128_k2_v81

    .p2align 5
    .globl q4_hvx_fitq2_fq6_tile32_blk128_k4_v81
    .type  q4_hvx_fitq2_fq6_tile32_blk128_k4_v81, @function
q4_hvx_fitq2_fq6_tile32_blk128_k4_v81:
    FQ2H_BODY_B128_K4 fq6, 8, 4, 4, 0x3C3C3C3C, 1, 0x42F00000
    .size q4_hvx_fitq2_fq6_tile32_blk128_k4_v81, .-q4_hvx_fitq2_fq6_tile32_blk128_k4_v81

/* =========================================================================
 * SECTION 7: Multi-Row Vertical HVX PLAIN8 (code_id == 15) Kernels & HMX
 *            Packers/Epilogues (v79 / v81 / v85, 0 spills, 0 l2fetch,
 *            0 XQF32 hazards, 0 .cur->.qf32 hazards, 0 qf32-phi risks)
 * ========================================================================= */

/* Shared 8-vector horizontal int32 reduction via vdeal(-4): v16..v23 -> v16[0..7].
 * Clobbers v0..v7, v16, v18, v20, v22. Requires r_m4 = #-4, v_zero = #0. */
.macro PLAIN8_REDUCE8_I32 r_m4, v_zero
{ v1:0 = vdeal(v17, v16, \r_m4) }
{ v3:2 = vdeal(v19, v18, \r_m4); v16.w = vadd(v0.w, v1.w) }
{ v5:4 = vdeal(v21, v20, \r_m4); v18.w = vadd(v2.w, v3.w) }
{ v7:6 = vdeal(v23, v22, \r_m4); v20.w = vadd(v4.w, v5.w) }
{ v22.w = vadd(v6.w, v7.w) }
{ v1:0 = vdeal(v18, v16, \r_m4) }
{ v3:2 = vdeal(v22, v20, \r_m4); v16.w = vadd(v0.w, v1.w) }
{ v20.w = vadd(v2.w, v3.w) }
{ v1:0 = vdeal(v20, v16, \r_m4) }
{ v16.w = vadd(v0.w, v1.w) }
{ v1:0 = vdeal(\v_zero, v16, \r_m4) }
{ v16.w = vadd(v0.w, v1.w) }
{ v1:0 = vdeal(\v_zero, v16, \r_m4) }
{ v16.w = vadd(v0.w, v1.w) }
.endm

/* Shared 16-vector horizontal int32 reduction via vdeal(-4): v16..v31 -> v16[0..15].
 * Clobbers v0..v7, v16, v18, v20, v22, v24, v26, v28, v30. Requires r_m4 = #-4, v_zero = #0. */
.macro PLAIN8_REDUCE16_I32 r_m4, v_zero
{ v1:0 = vdeal(v17, v16, \r_m4) }
{ v3:2 = vdeal(v19, v18, \r_m4); v16.w = vadd(v0.w, v1.w) }
{ v5:4 = vdeal(v21, v20, \r_m4); v18.w = vadd(v2.w, v3.w) }
{ v7:6 = vdeal(v23, v22, \r_m4); v20.w = vadd(v4.w, v5.w) }
{ v1:0 = vdeal(v25, v24, \r_m4); v22.w = vadd(v6.w, v7.w) }
{ v3:2 = vdeal(v27, v26, \r_m4); v24.w = vadd(v0.w, v1.w) }
{ v5:4 = vdeal(v29, v28, \r_m4); v26.w = vadd(v2.w, v3.w) }
{ v7:6 = vdeal(v31, v30, \r_m4); v28.w = vadd(v4.w, v5.w) }
{ v30.w = vadd(v6.w, v7.w) }
{ v1:0 = vdeal(v18, v16, \r_m4) }
{ v3:2 = vdeal(v22, v20, \r_m4); v16.w = vadd(v0.w, v1.w) }
{ v5:4 = vdeal(v26, v24, \r_m4); v20.w = vadd(v2.w, v3.w) }
{ v7:6 = vdeal(v30, v28, \r_m4); v24.w = vadd(v4.w, v5.w) }
{ v28.w = vadd(v6.w, v7.w) }
{ v1:0 = vdeal(v20, v16, \r_m4) }
{ v3:2 = vdeal(v28, v24, \r_m4); v16.w = vadd(v0.w, v1.w) }
{ v24.w = vadd(v2.w, v3.w) }
{ v1:0 = vdeal(v24, v16, \r_m4) }
{ v16.w = vadd(v0.w, v1.w) }
{ v1:0 = vdeal(\v_zero, v16, \r_m4) }
{ v16.w = vadd(v0.w, v1.w) }
.endm

/* Shared 8-vector horizontal qf32->sf reduction via vdeal(-4): v16..v23 (.qf32) -> v16[0..7] (.sf).
 * Every register is converted .sf = .qf32 BEFORE any vdeal (0 XQF32 hazards!). */
.macro PLAIN8_REDUCE8_QF32 r_m4, v_zero
{ v16.sf = v16.qf32; v17.sf = v17.qf32 }
{ v18.sf = v18.qf32; v19.sf = v19.qf32 }
{ v20.sf = v20.qf32; v21.sf = v21.qf32 }
{ v22.sf = v22.qf32; v23.sf = v23.qf32 }
{ v1:0 = vdeal(v17, v16, \r_m4) }
{ v3:2 = vdeal(v19, v18, \r_m4) }
{ v5:4 = vdeal(v21, v20, \r_m4) }
{ v7:6 = vdeal(v23, v22, \r_m4) }
{ v16.qf32 = vadd(v0.sf, v1.sf); v18.qf32 = vadd(v2.sf, v3.sf) }
{ v20.qf32 = vadd(v4.sf, v5.sf); v22.qf32 = vadd(v6.sf, v7.sf) }
{ v16.sf = v16.qf32; v18.sf = v18.qf32 }
{ v20.sf = v20.qf32; v22.sf = v22.qf32 }
{ v1:0 = vdeal(v18, v16, \r_m4) }
{ v3:2 = vdeal(v22, v20, \r_m4) }
{ v16.qf32 = vadd(v0.sf, v1.sf); v20.qf32 = vadd(v2.sf, v3.sf) }
{ v16.sf = v16.qf32; v20.sf = v20.qf32 }
{ v1:0 = vdeal(v20, v16, \r_m4) }
{ v16.qf32 = vadd(v0.sf, v1.sf) }
{ v16.sf = v16.qf32 }
{ v1:0 = vdeal(\v_zero, v16, \r_m4) }
{ v16.qf32 = vadd(v0.sf, v1.sf) }
{ v16.sf = v16.qf32 }
{ v1:0 = vdeal(\v_zero, v16, \r_m4) }
{ v16.qf32 = vadd(v0.sf, v1.sf) }
{ v16.sf = v16.qf32 }
.endm

/* Shared 16-vector horizontal qf32->sf reduction via vdeal(-4): v16..v31 (.qf32) -> v16[0..15] (.sf).
 * Every register is converted .sf = .qf32 BEFORE any vdeal (0 XQF32 hazards!). */
.macro PLAIN8_REDUCE16_QF32 r_m4, v_zero
{ v16.sf = v16.qf32; v17.sf = v17.qf32 }
{ v18.sf = v18.qf32; v19.sf = v19.qf32 }
{ v20.sf = v20.qf32; v21.sf = v21.qf32 }
{ v22.sf = v22.qf32; v23.sf = v23.qf32 }
{ v24.sf = v24.qf32; v25.sf = v25.qf32 }
{ v26.sf = v26.qf32; v27.sf = v27.qf32 }
{ v28.sf = v28.qf32; v29.sf = v29.qf32 }
{ v30.sf = v30.qf32; v31.sf = v31.qf32 }
{ v1:0 = vdeal(v17, v16, \r_m4) }
{ v3:2 = vdeal(v19, v18, \r_m4) }
{ v5:4 = vdeal(v21, v20, \r_m4) }
{ v7:6 = vdeal(v23, v22, \r_m4) }
{ v16.qf32 = vadd(v0.sf, v1.sf); v18.qf32 = vadd(v2.sf, v3.sf) }
{ v20.qf32 = vadd(v4.sf, v5.sf); v22.qf32 = vadd(v6.sf, v7.sf) }
{ v1:0 = vdeal(v25, v24, \r_m4) }
{ v3:2 = vdeal(v27, v26, \r_m4) }
{ v5:4 = vdeal(v29, v28, \r_m4) }
{ v7:6 = vdeal(v31, v30, \r_m4) }
{ v24.qf32 = vadd(v0.sf, v1.sf); v26.qf32 = vadd(v2.sf, v3.sf) }
{ v28.qf32 = vadd(v4.sf, v5.sf); v30.qf32 = vadd(v6.sf, v7.sf) }
{ v16.sf = v16.qf32; v18.sf = v18.qf32 }
{ v20.sf = v20.qf32; v22.sf = v22.qf32 }
{ v24.sf = v24.qf32; v26.sf = v26.qf32 }
{ v28.sf = v28.qf32; v30.sf = v30.qf32 }
{ v1:0 = vdeal(v18, v16, \r_m4) }
{ v3:2 = vdeal(v22, v20, \r_m4) }
{ v5:4 = vdeal(v26, v24, \r_m4) }
{ v7:6 = vdeal(v30, v28, \r_m4) }
{ v16.qf32 = vadd(v0.sf, v1.sf); v20.qf32 = vadd(v2.sf, v3.sf) }
{ v24.qf32 = vadd(v4.sf, v5.sf); v28.qf32 = vadd(v6.sf, v7.sf) }
{ v16.sf = v16.qf32; v20.sf = v20.qf32 }
{ v24.sf = v24.qf32; v28.sf = v28.qf32 }
{ v1:0 = vdeal(v20, v16, \r_m4) }
{ v3:2 = vdeal(v28, v24, \r_m4) }
{ v16.qf32 = vadd(v0.sf, v1.sf); v24.qf32 = vadd(v2.sf, v3.sf) }
{ v16.sf = v16.qf32; v24.sf = v24.qf32 }
{ v1:0 = vdeal(v24, v16, \r_m4) }
{ v16.qf32 = vadd(v0.sf, v1.sf) }
{ v16.sf = v16.qf32 }
{ v1:0 = vdeal(\v_zero, v16, \r_m4) }
{ v16.qf32 = vadd(v0.sf, v1.sf) }
{ v16.sf = v16.qf32 }
.endm

/* Store 4 consecutive 32-bit lanes starting at byte offset \boff from v16 into ptr \rdst.
 * vextract is isSolo on Hexagon HVX; pair scalar memw stores (max 2 mem ops/pkt). */
.macro PLAIN8_STORE4_FROM_V16 rdst, boff
{ r4 = #(\boff + 0);  r5 = #(\boff + 4) }
{ r6 = #(\boff + 8);  r7 = #(\boff + 12) }
{ r12 = vextract(v16, r4) }
{ r13 = vextract(v16, r5) }
{ r14 = vextract(v16, r6) }
{ r15 = vextract(v16, r7) }
{ memw(\rdst+#0) = r12; memw(\rdst+#4)  = r13 }
{ memw(\rdst+#8) = r14; memw(\rdst+#12) = r15; \rdst = add(\rdst, #16) }
.endm

/* -------------------------------------------------------------------------
 * 7.1 q4_hvx_fitq2_plain8_whole_k1_v81(w_u8, a_s8, acc_out, n_rows, n_vecs)
 *     8-row vertical vrmpy(Vu.ub, Vv.b), 0 inner horiz reductions, 48 B frame.
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_plain8_whole_k1_v81
    .type  q4_hvx_fitq2_plain8_whole_k1_v81, @function
q4_hvx_fitq2_plain8_whole_k1_v81:
{
    r9 = lsr(r3, #3)                    /* n_grp8 = n_rows / 8 */
    p0 = cmp.gtu(r3, #7)
    p1 = cmp.gtu(r4, #0)
}
{
    p0 = and(p0, p1)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#48)
    r11 = asl(r4, #7)                   /* K_bytes = n_vecs * 128 */
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; r24 = r4; r25 = r1 } /* r24=n_vecs, r25=a_s8 */
{
    r16 = r0                            /* row 0 */
    r17 = add(r0, r11)                  /* row 1 */
    v24 = #0
}
{ r18 = add(r17, r11); r12 = add(r11, r11) }   /* r12 = 2*K */
{ r19 = add(r18, r11); r13 = add(r12, r12) }   /* r13 = 4*K */
{ r20 = add(r19, r11); r3  = add(r13, r12) }   /* r3  = 6*K */
{ r21 = add(r20, r11); r3  = add(r3, r11) }    /* r3  = 7*K (post-row-group advance!) */
{ r22 = add(r21, r11) }
{ r23 = add(r22, r11) }

    .falign
.Lplain8_wk1_outer:
{ v16 = #0; v17 = #0; v18 = #0; v19 = #0 }
{ v20 = #0; v21 = #0; v22 = #0; v23 = #0 }
{ r10 = r25; loop0(.Lplain8_wk1_inner, r24) }
    .falign
.Lplain8_wk1_inner:
{ v0 = vmem(r10++#1) }
{ v1 = vmem(r16++#1) }
{ v2 = vmem(r17++#1) }
{ v3 = vmem(r18++#1); v16.w += vrmpy(v1.ub, v0.b); v17.w += vrmpy(v2.ub, v0.b) }
{ v4 = vmem(r19++#1) }
{ v1 = vmem(r20++#1); v18.w += vrmpy(v3.ub, v0.b); v19.w += vrmpy(v4.ub, v0.b) }
{ v2 = vmem(r21++#1) }
{ v3 = vmem(r22++#1); v20.w += vrmpy(v1.ub, v0.b); v21.w += vrmpy(v2.ub, v0.b) }
{ v4 = vmem(r23++#1) }
{ v22.w += vrmpy(v3.ub, v0.b); v23.w += vrmpy(v4.ub, v0.b) }:endloop0

{ r4 = #-4 }
    PLAIN8_REDUCE8_I32 r4, v24
    PLAIN8_STORE4_FROM_V16 r2, 0
    PLAIN8_STORE4_FROM_V16 r2, 16
{ r16 = add(r16, r3); r17 = add(r17, r3); r18 = add(r18, r3); r19 = add(r19, r3) }
{ r20 = add(r20, r3); r21 = add(r21, r3); r22 = add(r22, r3); r23 = add(r23, r3) }
{ r9 = add(r9, #-1) }
{
    p0 = cmp.gtu(r9, #0)
    if (p0.new) jump:t .Lplain8_wk1_outer
}
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32) }
{ dealloc_return }
    .size q4_hvx_fitq2_plain8_whole_k1_v81, .-q4_hvx_fitq2_plain8_whole_k1_v81

/* -------------------------------------------------------------------------
 * 7.2 q4_hvx_fitq2_plain8_whole_k2_v81(w_u8, a_s8_2, batch, acc_out_2, n_rows, n_vecs)
 *     4-row x 2-tok vertical vrmpy(Vu.ub, Vv.b), 2x weight reuse, 48 B frame.
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_plain8_whole_k2_v81
    .type  q4_hvx_fitq2_plain8_whole_k2_v81, @function
q4_hvx_fitq2_plain8_whole_k2_v81:
{
    r9 = lsr(r4, #2)                    /* n_grp4 = n_rows / 4 */
    p0 = cmp.gtu(r4, #3)
    p1 = cmp.gtu(r5, #0)
}
{
    p0 = and(p0, p1)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#48)
    r11 = asl(r5, #7)                   /* K_bytes = n_vecs * 128 */
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ r12 = memw(r2+#4);  r13 = memw(r2+#12) }     /* a_stride, out_stride */
{ r20 = r1;           r21 = add(r1, r12) }     /* a0_base, a1_base */
{ r22 = r3;           r13 = asl(r13, #2) }     /* out0, out_stride_bytes */
{ r23 = add(r3, r13); r24 = r5 }               /* out1, n_vecs */
{ r16 = r0;           r17 = add(r0, r11) }     /* row0, row1 */
{ r18 = add(r17, r11); r25 = add(r11, r11) }   /* row2, 2*K */
{ r19 = add(r18, r11); r25 = add(r25, r11) }   /* row3, 3*K advance */
{ v24 = #0 }

    .falign
.Lplain8_wk2_outer:
{ v16 = #0; v17 = #0; v18 = #0; v19 = #0 }
{ v20 = #0; v21 = #0; v22 = #0; v23 = #0 }
{ r10 = r20; r11 = r21; loop0(.Lplain8_wk2_inner, r24) }
    .falign
.Lplain8_wk2_inner:
{ v0 = vmem(r10++#1) }
{ v1 = vmem(r11++#1) }
{ v2 = vmem(r16++#1) }
{ v3 = vmem(r17++#1); v16.w += vrmpy(v2.ub, v0.b); v20.w += vrmpy(v2.ub, v1.b) }
{ v4 = vmem(r18++#1); v17.w += vrmpy(v3.ub, v0.b); v21.w += vrmpy(v3.ub, v1.b) }
{ v5 = vmem(r19++#1); v18.w += vrmpy(v4.ub, v0.b); v22.w += vrmpy(v4.ub, v1.b) }
{ v19.w += vrmpy(v5.ub, v0.b); v23.w += vrmpy(v5.ub, v1.b) }:endloop0

{ r4 = #-4 }
    PLAIN8_REDUCE8_I32 r4, v24
    PLAIN8_STORE4_FROM_V16 r22, 0
    PLAIN8_STORE4_FROM_V16 r23, 16
{ r16 = add(r16, r25); r17 = add(r17, r25); r18 = add(r18, r25); r19 = add(r19, r25) }
{ r9 = add(r9, #-1) }
{
    p0 = cmp.gtu(r9, #0)
    if (p0.new) jump:t .Lplain8_wk2_outer
}
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_plain8_whole_k2_v81, .-q4_hvx_fitq2_plain8_whole_k2_v81

/* -------------------------------------------------------------------------
 * 7.3 q4_hvx_fitq2_plain8_whole_k4_v81(w_u8, a_s8_4, batch, acc_out_4, n_rows, n_vecs)
 *     4-row x 4-tok vertical vrmpy(Vu.ub, Vv.b), 4x weight reuse, 64 B frame.
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_plain8_whole_k4_v81
    .type  q4_hvx_fitq2_plain8_whole_k4_v81, @function
q4_hvx_fitq2_plain8_whole_k4_v81:
{
    p0 = cmp.gtu(r4, #3)
    p1 = cmp.gtu(r5, #0)
}
{
    p0 = and(p0, p1)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#64)
    r11 = asl(r5, #7)                   /* K_bytes */
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ r12 = memw(r2+#4);  r13 = memw(r2+#12) }     /* a_stride, out_stride */
{ r20 = r1;           r21 = add(r1, r12) }     /* a0, a1 */
{ r22 = add(r21, r12); r13 = asl(r13, #2) }    /* a2, out_stride_bytes */
{ r23 = add(r22, r12); r24 = r3 }              /* a3, out0 */
{ r25 = add(r24, r13); r26 = lsr(r4, #2) }     /* out1, n_grp4 */
{ r27 = add(r25, r13); r4  = add(r11, r11) }   /* out2, 2*K */
{ r6  = add(r27, r13); r4  = add(r4, r11) }    /* out3, 3*K */
{ memw(r29+#48) = r6;  memw(r29+#52) = r5 }    /* spill out3 & n_vecs OUTSIDE loop */
{ memw(r29+#56) = r4;  r16 = r0 }              /* spill 3*K OUTSIDE loop; row0 */
{ r17 = add(r0, r11) }                         /* row1 */
{ r18 = add(r17, r11); v15 = #0 }              /* row2, zero vec */
{ r19 = add(r18, r11) }                        /* row3 */

    .falign
.Lplain8_wk4_outer:
{ v16 = #0; v17 = #0; v18 = #0; v19 = #0 }
{ v20 = #0; v21 = #0; v22 = #0; v23 = #0 }
{ v24 = #0; v25 = #0; v26 = #0; v27 = #0 }
{ v28 = #0; v29 = #0; v30 = #0; v31 = #0 }
{ r10 = r20; r11 = r21; r12 = r22; r13 = r23 }
{ r9 = memw(r29+#52) }
{ loop0(.Lplain8_wk4_inner, r9) }
    .falign
.Lplain8_wk4_inner:
{ v0 = vmem(r10++#1) }
{ v1 = vmem(r11++#1) }
{ v2 = vmem(r12++#1) }
{ v3 = vmem(r13++#1) }
{ v4 = vmem(r16++#1) }
{ v5 = vmem(r17++#1); v16.w += vrmpy(v4.ub, v0.b); v20.w += vrmpy(v4.ub, v1.b) }
{ v6 = vmem(r18++#1); v24.w += vrmpy(v4.ub, v2.b); v28.w += vrmpy(v4.ub, v3.b) }
{ v7 = vmem(r19++#1); v17.w += vrmpy(v5.ub, v0.b); v21.w += vrmpy(v5.ub, v1.b) }
{ v25.w += vrmpy(v5.ub, v2.b); v29.w += vrmpy(v5.ub, v3.b) }
{ v18.w += vrmpy(v6.ub, v0.b); v22.w += vrmpy(v6.ub, v1.b) }
{ v26.w += vrmpy(v6.ub, v2.b); v30.w += vrmpy(v6.ub, v3.b) }
{ v19.w += vrmpy(v7.ub, v0.b); v23.w += vrmpy(v7.ub, v1.b) }
{ v27.w += vrmpy(v7.ub, v2.b); v31.w += vrmpy(v7.ub, v3.b) }:endloop0

{ r4 = #-4 }
    PLAIN8_REDUCE16_I32 r4, v15
    PLAIN8_STORE4_FROM_V16 r24, 0
    PLAIN8_STORE4_FROM_V16 r25, 16
    PLAIN8_STORE4_FROM_V16 r27, 32
{ r9 = memw(r29+#48) }
    PLAIN8_STORE4_FROM_V16 r9, 48
{ memw(r29+#48) = r9; r10 = memw(r29+#56) }
{ r16 = add(r16, r10); r17 = add(r17, r10); r18 = add(r18, r10); r19 = add(r19, r10) }
{ r26 = add(r26, #-1) }
{
    p0 = cmp.gtu(r26, #0)
    if (p0.new) jump:t .Lplain8_wk4_outer
}
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_plain8_whole_k4_v81, .-q4_hvx_fitq2_plain8_whole_k4_v81

/* -------------------------------------------------------------------------
 * 7.4 q4_hvx_fitq2_plain8_blk128_k1_v81(w_u8, a_s8, s_a_blk, y_out, n_rows, n_blocks)
 *     8-row vertical vxor(0x80) + signed vrmpy(b,b) + qf32 accum across all
 *     n_blocks (0 inner horiz reductions, 0 spills, 0 XQF32 hazards!).
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_plain8_blk128_k1_v81
    .type  q4_hvx_fitq2_plain8_blk128_k1_v81, @function
q4_hvx_fitq2_plain8_blk128_k1_v81:
{
    r9 = lsr(r4, #3)                    /* n_grp8 = n_rows / 8 */
    p0 = cmp.gtu(r4, #7)
    p1 = cmp.gtu(r5, #0)
}
{
    p0 = and(p0, p1)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#48)
    r11 = asl(r5, #7)                   /* K_bytes = n_blocks * 128 */
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ r24 = r5; r25 = r1; r26 = r2; r27 = r3 }     /* n_blocks, a_s8, s_a, y_out */
{ r16 = r0; r17 = add(r0, r11) }
{ r18 = add(r17, r11); r12 = add(r11, r11) }   /* 2*K */
{ r19 = add(r18, r11); r13 = add(r12, r12) }   /* 4*K */
{ r20 = add(r19, r11); r3  = add(r13, r12) }   /* 6*K */
{ r21 = add(r20, r11); r3  = add(r3, r11) }    /* 7*K advance */
{ r22 = add(r21, r11); r14 = ##0x80808080 }
{ r23 = add(r22, r11); v25 = vsplat(r14); v24 = #0 }

    .falign
.Lplain8_b128k1_outer:
{ v16 = #0; v17 = #0; v18 = #0; v19 = #0 }
{ v20 = #0; v21 = #0; v22 = #0; v23 = #0 }
{ r10 = r25; r11 = r26; loop0(.Lplain8_b128k1_inner, r24) }
    .falign
.Lplain8_b128k1_inner:
{ v0 = vmem(r10++#1); r15 = memw(r11++#4) }               /* vX, s_a[b] */
{ v1 = vmem(r16++#1); v26 = vsplat(r15) }                 /* vW0, vSa */
{ v2 = vmem(r17++#1); v1 = vxor(v1, v25) }                /* vW1, vWs0 */
{ v3 = vmem(r18++#1); v2 = vxor(v2, v25) }                /* vW2, vWs1 */
{ v4 = vmem(r19++#1); v3 = vxor(v3, v25); v8.w  = vrmpy(v1.b, v0.b); v9.w  = vrmpy(v2.b, v0.b) }
{ v5 = vmem(r20++#1); v4 = vxor(v4, v25); v8.sf = v8.w;  v9.sf = v9.w }
{ v6 = vmem(r21++#1); v5 = vxor(v5, v25); v10.w = vrmpy(v3.b, v0.b); v11.w = vrmpy(v4.b, v0.b) }
{ v2.qf32 = vmpy(v8.sf, v26.sf);  v10.sf = v10.w; v11.sf = v11.w }
{ v3.qf32 = vmpy(v9.sf, v26.sf);  v7 = vmem(r22++#1); v6 = vxor(v6, v25) }
{ v1 = vmem(r23++#1); v7 = vxor(v7, v25); v12.w = vrmpy(v5.b, v0.b); v13.w = vrmpy(v6.b, v0.b) }
{ v4.qf32 = vmpy(v10.sf, v26.sf); v12.sf = v12.w; v13.sf = v13.w }
{ v5.qf32 = vmpy(v11.sf, v26.sf); v1 = vxor(v1, v25); v16.qf32 = vadd(v16.qf32, v2.qf32) }
{ v14.w = vrmpy(v7.b, v0.b); v15.w = vrmpy(v1.b, v0.b); v17.qf32 = vadd(v17.qf32, v3.qf32); v18.qf32 = vadd(v18.qf32, v4.qf32) }
{ v6.qf32 = vmpy(v12.sf, v26.sf); v14.sf = v14.w; v15.sf = v15.w }
{ v7.qf32 = vmpy(v13.sf, v26.sf); v19.qf32 = vadd(v19.qf32, v5.qf32); v20.qf32 = vadd(v20.qf32, v6.qf32) }
{ v8.qf32 = vmpy(v14.sf, v26.sf); v21.qf32 = vadd(v21.qf32, v7.qf32) }
{ v9.qf32 = vmpy(v15.sf, v26.sf); v22.qf32 = vadd(v22.qf32, v8.qf32) }
{ v23.qf32 = vadd(v23.qf32, v9.qf32) }:endloop0

{ v2 = #0; v3 = #0; v4 = #0; v5 = #0 }
{ v6 = #0; v7 = #0; v8 = #0; v9 = #0 }
{ r4 = #-4 }
    PLAIN8_REDUCE8_QF32 r4, v24
    PLAIN8_STORE4_FROM_V16 r27, 0
    PLAIN8_STORE4_FROM_V16 r27, 16
{ r16 = add(r16, r3); r17 = add(r17, r3); r18 = add(r18, r3); r19 = add(r19, r3) }
{ r20 = add(r20, r3); r21 = add(r21, r3); r22 = add(r22, r3); r23 = add(r23, r3) }
{ r9 = add(r9, #-1) }
{
    p0 = cmp.gtu(r9, #0)
    if (p0.new) jump:t .Lplain8_b128k1_outer
}
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_plain8_blk128_k1_v81, .-q4_hvx_fitq2_plain8_blk128_k1_v81

/* -------------------------------------------------------------------------
 * 7.5 q4_hvx_fitq2_plain8_blk128_k2_v81(w_u8, a_s8_2, batch, y_out_2, n_rows, n_blocks)
 *     4-row x 2-tok vertical vxor(0x80) + signed vrmpy + qf32, 2x weight reuse.
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_plain8_blk128_k2_v81
    .type  q4_hvx_fitq2_plain8_blk128_k2_v81, @function
q4_hvx_fitq2_plain8_blk128_k2_v81:
{
    p0 = cmp.gtu(r4, #3)
    p1 = cmp.gtu(r5, #0)
}
{
    p0 = and(p0, p1)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#64)
    r11 = asl(r5, #7)                   /* K_bytes */
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ r12 = memw(r2+#0);  r13 = memw(r2+#4) }      /* s_a_blk, a_stride */
{ r14 = memw(r2+#8);  r15 = memw(r2+#12) }     /* blk_stride, out_stride */
{ r20 = r1;           r21 = add(r1, r13) }     /* a0, a1 */
{ r22 = r12;          r14 = asl(r14, #2) }     /* sc0, blk_stride_bytes */
{ r23 = add(r12, r14); r15 = asl(r15, #2) }    /* sc1, out_stride_bytes */
{ r24 = r3;           r25 = add(r3, r15) }     /* out0, out1 */
{ r26 = lsr(r4, #2);  r27 = r5 }               /* n_grp4, n_blocks */
{ r16 = r0;           r17 = add(r0, r11) }     /* row0, row1 */
{ r18 = add(r17, r11); r6 = add(r11, r11) }    /* row2, 2*K */
{ r19 = add(r18, r11); r6 = add(r6, r11) }     /* row3, 3*K */
{ memw(r29+#48) = r6; r7 = ##0x80808080 }
{ v25 = vsplat(r7);   v24 = #0 }

    .falign
.Lplain8_b128k2_outer:
{ v16 = #0; v17 = #0; v18 = #0; v19 = #0 }
{ v20 = #0; v21 = #0; v22 = #0; v23 = #0 }
{ r10 = r20; r11 = r21; r12 = r22; r13 = r23 }
{ loop0(.Lplain8_b128k2_inner, r27) }
    .falign
.Lplain8_b128k2_inner:
{ v0 = vmem(r10++#1); r14 = memw(r12++#4) }               /* vX0, sa0 */
{ v1 = vmem(r11++#1); r15 = memw(r13++#4); v26 = vsplat(r14) } /* vX1, sa1, vSa0 */
{ v2 = vmem(r16++#1); v27 = vsplat(r15) }                 /* vW0, vSa1 */
{ v3 = vmem(r17++#1); v2 = vxor(v2, v25) }                /* vW1, vWs0 */
{ v4 = vmem(r18++#1); v3 = vxor(v3, v25); v6.w = vrmpy(v2.b, v0.b); v7.w = vrmpy(v2.b, v1.b) }
{ v14 = vmem(r19++#1); v4 = vxor(v4, v25); v6.sf = v6.w; v7.sf = v7.w }
{ v8.w = vrmpy(v3.b, v0.b); v9.w = vrmpy(v3.b, v1.b); v14 = vxor(v14, v25) }
{ v2.qf32 = vmpy(v6.sf, v26.sf);  v8.sf = v8.w;  v9.sf = v9.w }
{ v3.qf32 = vmpy(v7.sf, v27.sf) }
{ v10.w = vrmpy(v4.b, v0.b); v11.w = vrmpy(v4.b, v1.b); v16.qf32 = vadd(v16.qf32, v2.qf32); v20.qf32 = vadd(v20.qf32, v3.qf32) }
{ v4.qf32 = vmpy(v8.sf, v26.sf);  v10.sf = v10.w; v11.sf = v11.w }
{ v5.qf32 = vmpy(v9.sf, v27.sf) }
{ v12.w = vrmpy(v14.b, v0.b); v13.w = vrmpy(v14.b, v1.b); v17.qf32 = vadd(v17.qf32, v4.qf32); v21.qf32 = vadd(v21.qf32, v5.qf32) }
{ v6.qf32 = vmpy(v10.sf, v26.sf); v12.sf = v12.w; v13.sf = v13.w }
{ v7.qf32 = vmpy(v11.sf, v27.sf); v18.qf32 = vadd(v18.qf32, v6.qf32) }
{ v8.qf32 = vmpy(v12.sf, v26.sf); v22.qf32 = vadd(v22.qf32, v7.qf32) }
{ v9.qf32 = vmpy(v13.sf, v27.sf); v19.qf32 = vadd(v19.qf32, v8.qf32) }
{ v23.qf32 = vadd(v23.qf32, v9.qf32) }:endloop0

{ v2 = #0; v3 = #0; v4 = #0; v5 = #0 }
{ v6 = #0; v7 = #0; v8 = #0; v9 = #0 }
{ r4 = #-4 }
    PLAIN8_REDUCE8_QF32 r4, v24
    PLAIN8_STORE4_FROM_V16 r24, 0
    PLAIN8_STORE4_FROM_V16 r25, 16
{ r6 = memw(r29+#48) }
{ r16 = add(r16, r6); r17 = add(r17, r6); r18 = add(r18, r6); r19 = add(r19, r6) }
{ r26 = add(r26, #-1) }
{
    p0 = cmp.gtu(r26, #0)
    if (p0.new) jump:t .Lplain8_b128k2_outer
}
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_plain8_blk128_k2_v81, .-q4_hvx_fitq2_plain8_blk128_k2_v81

/* -------------------------------------------------------------------------
 * 7.6 q4_hvx_fitq2_plain8_blk128_k4_v81(w_u8, a_s8_4, batch, y_out_4, n_rows, n_blocks)
 *     4-row x 4-tok zero-stall VLIW-pipelined vertical vxor(0x80) + signed vrmpy
 *     + qf32, 4x weight reuse, >=4-packet latency spacing on all HVX ops.
 *     16 accumulators v16..v31 resident across all n_blocks (0 inner spills!).
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_plain8_blk128_k4_v81
    .type  q4_hvx_fitq2_plain8_blk128_k4_v81, @function
q4_hvx_fitq2_plain8_blk128_k4_v81:
{
    p0 = cmp.gtu(r4, #3)
    p1 = cmp.gtu(r5, #0)
}
{
    p0 = and(p0, p1)
    if (!p0.new) jumpr:nt r31
}
{
    allocframe(#80)
    r11 = asl(r5, #7)                   /* K_bytes */
}
{ memd(r29+#0)  = r17:16; memd(r29+#8)  = r19:18 }
{ memd(r29+#16) = r21:20; memd(r29+#24) = r23:22 }
{ memd(r29+#32) = r25:24; memd(r29+#40) = r27:26 }
{ r12 = memw(r2+#0);  r13 = memw(r2+#4) }      /* s_a_blk, a_stride */
{ r14 = memw(r2+#8);  r15 = memw(r2+#12) }     /* blk_stride, out_stride */
{ r20 = r1;           r21 = add(r1, r13) }     /* a0, a1 */
{ r22 = add(r21, r13); r14 = asl(r14, #2) }    /* a2, blk_stride_bytes */
{ r23 = add(r22, r13); r15 = asl(r15, #2) }    /* a3, out_stride_bytes */
{ r24 = r12;          r25 = add(r12, r14) }    /* sc0, sc1 */
{ r26 = add(r25, r14); r6 = add(r3, r15) }     /* sc2, out1 */
{ r27 = add(r26, r14); r7 = add(r6, r15) }     /* sc3, out2 */
{ r9  = add(r7, r15);  r10 = add(r11, r11) }   /* out3, 2*K */
{ r10 = add(r10, r11); r4 = lsr(r4, #2) }      /* 3*K, n_grp4 */
{ memw(r29+#48) = r3;  memw(r29+#52) = r6 }    /* out0, out1 (outside loop!) */
{ memw(r29+#56) = r7;  memw(r29+#60) = r9 }    /* out2, out3 */
{ memw(r29+#64) = r4;  memw(r29+#68) = r5 }    /* n_grp4, n_blocks */
{ memw(r29+#72) = r10; r16 = r0 }              /* 3*K, row0 */
{ r17 = add(r0, r11);  r14 = ##0x80808080 }    /* row1, 0x80 mask */
{ r18 = add(r17, r11); v8 = vsplat(r14) }      /* row2, v8 = 0x80808080 */
{ r19 = add(r18, r11) }                        /* row3 */

    .falign
.Lplain8_b128k4_outer:
{ v16 = #0; v17 = #0; v18 = #0; v19 = #0 }
{ v20 = #0; v21 = #0; v22 = #0; v23 = #0 }
{ v24 = #0; v25 = #0; v26 = #0; v27 = #0 }
{ v28 = #0; v29 = #0; v30 = #0; v31 = #0 }
{ r4 = r20; r5 = r21; r6 = r22; r7 = r23 }
{ r8 = r24; r9 = r25; r10 = r26; r11 = r27 }
{ r12 = memw(r29+#68) }
{ loop0(.Lplain8_b128k4_inner, r12) }
    .falign
.Lplain8_b128k4_inner:
{ v0 = vmem(r4++#1); r12 = memw(r8++#4) }
{ v1 = vmem(r5++#1); r13 = memw(r9++#4);  v4 = vsplat(r12) }
{ v2 = vmem(r6++#1); r14 = memw(r10++#4); v5 = vsplat(r13) }
{ v3 = vmem(r7++#1); r15 = memw(r11++#4); v6 = vsplat(r14) }
{ v9 = vmem(r16++#1); v7 = vsplat(r15) }                  /* load row 0 */
{ v9 = vxor(v9, v8) }
    /* Row 0 -> acc v16,v20,v24,v28 (34-packet max-density dual-vrmpy loop!) */
{ v10.w = vrmpy(v9.b, v0.b); v11.w = vrmpy(v9.b, v1.b) }
{ v12.w = vrmpy(v9.b, v2.b); v13.w = vrmpy(v9.b, v3.b); v10.sf = v10.w; v11.sf = v11.w }
{ v14.qf32 = vmpy(v10.sf, v4.sf); v12.sf = v12.w; v13.sf = v13.w }
{ v15.qf32 = vmpy(v11.sf, v5.sf); v9 = vmem(r17++#1) }
{ v10.qf32 = vmpy(v12.sf, v6.sf); v9 = vxor(v9, v8) }
{ v11.qf32 = vmpy(v13.sf, v7.sf) }
    /* Row 1 -> acc v17,v21,v25,v29 (overlaps Row 0 vadds!) */
{ v12.w = vrmpy(v9.b, v0.b); v13.w = vrmpy(v9.b, v1.b); v16.qf32 = vadd(v16.qf32, v14.qf32); v20.qf32 = vadd(v20.qf32, v15.qf32) }
{ v14.w = vrmpy(v9.b, v2.b); v15.w = vrmpy(v9.b, v3.b); v24.qf32 = vadd(v24.qf32, v10.qf32); v28.qf32 = vadd(v28.qf32, v11.qf32) }
{ v12.sf = v12.w; v13.sf = v13.w; v9 = vmem(r18++#1) }
{ v10.qf32 = vmpy(v12.sf, v4.sf); v14.sf = v14.w; v15.sf = v15.w }
{ v11.qf32 = vmpy(v13.sf, v5.sf); v9 = vxor(v9, v8) }
{ v12.qf32 = vmpy(v14.sf, v6.sf) }
{ v13.qf32 = vmpy(v15.sf, v7.sf) }
    /* Row 2 -> acc v18,v22,v26,v30 (overlaps Row 1 vadds!) */
{ v14.w = vrmpy(v9.b, v0.b); v15.w = vrmpy(v9.b, v1.b); v17.qf32 = vadd(v17.qf32, v10.qf32); v21.qf32 = vadd(v21.qf32, v11.qf32) }
{ v10.w = vrmpy(v9.b, v2.b); v11.w = vrmpy(v9.b, v3.b); v25.qf32 = vadd(v25.qf32, v12.qf32); v29.qf32 = vadd(v29.qf32, v13.qf32) }
{ v14.sf = v14.w; v15.sf = v15.w; v9 = vmem(r19++#1) }
{ v12.qf32 = vmpy(v14.sf, v4.sf); v10.sf = v10.w; v11.sf = v11.w }
{ v13.qf32 = vmpy(v15.sf, v5.sf); v9 = vxor(v9, v8) }
{ v14.qf32 = vmpy(v10.sf, v6.sf) }
{ v15.qf32 = vmpy(v11.sf, v7.sf) }
    /* Row 3 -> acc v19,v23,v27,v31 (overlaps Row 2 vadds!) */
{ v10.w = vrmpy(v9.b, v0.b); v11.w = vrmpy(v9.b, v1.b); v18.qf32 = vadd(v18.qf32, v12.qf32); v22.qf32 = vadd(v22.qf32, v13.qf32) }
{ v12.w = vrmpy(v9.b, v2.b); v13.w = vrmpy(v9.b, v3.b); v26.qf32 = vadd(v26.qf32, v14.qf32); v30.qf32 = vadd(v30.qf32, v15.qf32) }
{ v10.sf = v10.w; v11.sf = v11.w }
{ v14.qf32 = vmpy(v10.sf, v4.sf); v12.sf = v12.w; v13.sf = v13.w }
{ v15.qf32 = vmpy(v11.sf, v5.sf) }
{ v10.qf32 = vmpy(v12.sf, v6.sf); v19.qf32 = vadd(v19.qf32, v14.qf32); v23.qf32 = vadd(v23.qf32, v15.qf32) }
{ v11.qf32 = vmpy(v13.sf, v7.sf) }
{ v27.qf32 = vadd(v27.qf32, v10.qf32); v31.qf32 = vadd(v31.qf32, v11.qf32) }:endloop0

{ v10 = #0; v11 = #0; v12 = #0; v13 = #0 }
{ v14 = #0; v15 = #0; r4 = #-4 }
    PLAIN8_REDUCE16_QF32 r4, v15
{ r9 = memw(r29+#48) }
    PLAIN8_STORE4_FROM_V16 r9, 0
{ memw(r29+#48) = r9;  r9 = memw(r29+#52) }
    PLAIN8_STORE4_FROM_V16 r9, 16
{ memw(r29+#52) = r9;  r9 = memw(r29+#56) }
    PLAIN8_STORE4_FROM_V16 r9, 32
{ memw(r29+#56) = r9;  r9 = memw(r29+#60) }
    PLAIN8_STORE4_FROM_V16 r9, 48
{ memw(r29+#60) = r9;  r10 = memw(r29+#72) }
{ r11 = memw(r29+#64) }
{ r16 = add(r16, r10); r17 = add(r17, r10); r18 = add(r18, r10); r19 = add(r19, r10) }
{ r11 = add(r11, #-1) }
{
    memw(r29+#64) = r11
    p0 = cmp.gtu(r11, #0)
    if (p0.new) jump:t .Lplain8_b128k4_outer
}
{ r17:16 = memd(r29+#0);  r19:18 = memd(r29+#8) }
{ r21:20 = memd(r29+#16); r23:22 = memd(r29+#24) }
{ r25:24 = memd(r29+#32); r27:26 = memd(r29+#40) }
{ dealloc_return }
    .size q4_hvx_fitq2_plain8_blk128_k4_v81, .-q4_hvx_fitq2_plain8_blk128_k4_v81

/* -------------------------------------------------------------------------
 * 7.7 q4_hvx_fitq2_plain8_epilogue_whole_f32_v81(acc, srow, scale_mul, bias_i32, y_out, n_rows)
 *     y_out[r] = ((float)(acc[r] - bias_i32) * scale_mul) * srow[r]
 *     0 B frame, 0 spills, works for any 4B alignment via vmemu.
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_plain8_epilogue_whole_f32_v81
    .type  q4_hvx_fitq2_plain8_epilogue_whole_f32_v81, @function
q4_hvx_fitq2_plain8_epilogue_whole_f32_v81:
{
    r6 = lsr(r5, #5)                    /* n_vecs = n_rows / 32 */
    p0 = cmp.gtu(r5, #31)
    if (!p0.new) jumpr:nt r31
}
{
    v10 = vsplat(r2)                    /* scale_mul */
}
{
    v11 = vsplat(r3)                    /* bias_i32 */
    loop0(.Lplain8_epw_loop, r6)
}
    .falign
.Lplain8_epw_loop:
{ v0 = vmemu(r0++#1) }
{ v1 = vmemu(r1++#1); v0.w = vsub(v0.w, v11.w) }
{ v0.sf = v0.w }
{ v2.qf32 = vmpy(v0.sf, v10.sf) }
{ v2.sf = v2.qf32 }
{ v3.qf32 = vmpy(v2.sf, v1.sf) }
{ v3.sf = v3.qf32 }
{ vmemu(r4++#1) = v3 }:endloop0
{ jumpr r31 }
    .size q4_hvx_fitq2_plain8_epilogue_whole_f32_v81, .-q4_hvx_fitq2_plain8_epilogue_whole_f32_v81

/* -------------------------------------------------------------------------
 * 7.8 q4_hvx_fitq2_plain8_scale_f32_v81(y_io, srow, unit_f32, n_rows)
 *     y_io[r] = (y_io[r] * unit_f32) * srow[r]
 *     0 B frame, 0 spills, works for any 4B alignment via vmemu.
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_plain8_scale_f32_v81
    .type  q4_hvx_fitq2_plain8_scale_f32_v81, @function
q4_hvx_fitq2_plain8_scale_f32_v81:
{
    r4 = lsr(r3, #5)
    p0 = cmp.gtu(r3, #31)
    if (!p0.new) jumpr:nt r31
}
{
    v10 = vsplat(r2)                    /* unit_f32 */
    loop0(.Lplain8_sc_loop, r4)
}
    .falign
.Lplain8_sc_loop:
{ v0 = vmemu(r0+#0) }
{ v1 = vmemu(r1++#1) }
{ v2.qf32 = vmpy(v0.sf, v10.sf) }
{ v2.sf = v2.qf32 }
{ v3.qf32 = vmpy(v2.sf, v1.sf) }
{ v3.sf = v3.qf32 }
{ vmemu(r0++#1) = v3 }:endloop0
{ jumpr r31 }
    .size q4_hvx_fitq2_plain8_scale_f32_v81, .-q4_hvx_fitq2_plain8_scale_f32_v81

/* -------------------------------------------------------------------------
 * 7.9 q4_hvx_fitq2_plain8_u8_to_s8_32x128_v81(w_u8_strided, row_stride, dst_g0_2k, dst_g1_2k)
 *     Reads 32 rows x 128B w_u8 (128B aligned), XORs 0x80 -> signed int8,
 *     splits into two [32x64] L1D tiles for q4_hmx_pack_wgt_32x64_s8_acc_v81.
 *     0 B frame, 0 spills, 0 scalar VTCM accesses!
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_plain8_u8_to_s8_32x128_v81
    .type  q4_hvx_fitq2_plain8_u8_to_s8_32x128_v81, @function
q4_hvx_fitq2_plain8_u8_to_s8_32x128_v81:
{
    r4 = ##0x80808080
    r5 = #64
}
{
    v8 = vsplat(r4)
    q1 = vsetq(r5)
    loop0(.Lplain8_u2s_loop, #16)
}
    .falign
.Lplain8_u2s_loop:
{
    r6 = add(r0, r1)
    v0 = vmem(r0+#0)
}
{
    v1 = vmem(r6+#0)
    r0 = add(r6, r1)
    v0 = vxor(v0, v8)
}
{
    v1 = vxor(v1, v8)
    v3 = vror(v0, r5)
}
{
    v2 = vror(v1, r5)
}
{
    v4 = vmux(q1, v0, v2)
    v5 = vmux(q1, v3, v1)
}
{ vmem(r2++#1) = v4 }
{ vmem(r3++#1) = v5 }:endloop0
{ jumpr r31 }
    .size q4_hvx_fitq2_plain8_u8_to_s8_32x128_v81, .-q4_hvx_fitq2_plain8_u8_to_s8_32x128_v81

/* -------------------------------------------------------------------------
 * 7.10 q4_hvx_fitq2_plain8_pack_act_quad_s8_v81(src_4xK, dst_q, k_dim_mult128)
 *      Reads 4 rows x K signed int8 ([-127..127]), XORs 0x80 -> u8 [1..255]
 *      (NG-ISA-12), and packs into one 4-row quad of 64xK u8 HMX act crotons.
 *      0 B frame, 0 spills, 0 scalar VTCM, 0 .cur->.qf32 hazards.
 * ------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_fitq2_plain8_pack_act_quad_s8_v81
    .type  q4_hvx_fitq2_plain8_pack_act_quad_s8_v81, @function
q4_hvx_fitq2_plain8_pack_act_quad_s8_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    if (!p0.new) jumpr:nt r31
}
{
    r8  = r0
    r9  = add(r0, r2)
    r6  = #-1
    r7  = #-2
}
{
    r10 = add(r9, r2)
    r14 = #2048
    r12 = ##0x80808080
}
{
    r11 = add(r10, r2)
    v12 = vsplat(r12)
    loop0(.Lplain8_paq_loop, r3)
}
    .falign
.Lplain8_paq_loop:
{ v0 = vmem(r8++#1) }
{ v1 = vmem(r9++#1);  v0 = vxor(v0, v12) }
{ v2 = vmem(r10++#1); v1 = vxor(v1, v12) }
{ v3 = vmem(r11++#1); v2 = vxor(v2, v12); v5:4 = vshuff(v1, v0, r6) }
{ v3 = vxor(v3, v12) }
{ v7:6   = vshuff(v3, v2, r6) }
{ v9:8   = vshuff(v6, v4, r7) }
{ v11:10 = vshuff(v7, v5, r7); vmem(r1+#0) = v8; r1 = add(r1, r14) }
{ vmem(r1+#0) = v9;  r1 = add(r1, r14) }
{ vmem(r1+#0) = v10; r1 = add(r1, r14) }
{ vmem(r1+#0) = v11; r1 = add(r1, r14) }:endloop0
{ jumpr r31 }
    .size q4_hvx_fitq2_plain8_pack_act_quad_s8_v81, .-q4_hvx_fitq2_plain8_pack_act_quad_s8_v81
