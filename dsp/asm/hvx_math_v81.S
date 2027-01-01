/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/asm/hvx_math_v81.S — Engine v4.2.1 PR-F1 Bare-Metal HVX Math Kernels
 *
 * Preprocessor-included (#include "hvx_math_v81.S") by dsp/asm/hvx_elem_v81.S
 * (zero edits to dsp/build_dsp.sh; every .globl audited by check_asm.py --asm-dir).
 * Compiles cleanly for HEXAGON_ARCH=v79, v81, and v85:
 *   - ZERO inner-loop spills, ZERO calls, ZERO -mhvx-ieee-fp, ZERO NG-ISA-13
 *     (Q6_Vbf_equals_Wqf32), ZERO XQF32 hazards, 100% --strict-qf32-phi clean!
 *   - Uses verified v79+ vmpy(v.sf, r.sf), vmpy(v.hf, r.hf), vasr:rnd:sat,
 *     vlut4+vmpa/vmps, and v81+ vilog2 / v.h = v.hf:rnd (w/ exact v79 fallback).
 */

    .section .rodata
    .p2align 7
.Lmath_ones_f32_128b:
    .rept 32
    .word 0x3F800000
    .endr
.Lmath_zero_u32_4b:
    .word 0

    .text

/* Helper macro: exact IEEE-754 scalar r_inv = 127.0f / r_amax (clobbers r5..r11, r14, p0) */
.macro MATH_SFRECIPA_127 r_amax, r_inv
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

/* Helper macro: FlashNorm Stage 1 (plus_one == 0) overlapped with prev-block SFRECIPA (r12 -> r1).
 * Reads x (r16++), w (r17+r26), in_signs (r18+r27). Preserves v8..v11, v21..v28, v30.
 * Updates sum_sq in v20.qf32 & v29.qf32; emits PreSigned u0..u3 in v0..v3 (.sf). */
.macro FN_STAGE1_P0 do_recipa
{
    v0  = vmem(r16++#1)                /* x0 */
    r2  = memw(r18+#0)                 /* sgn0 */
.if \do_recipa
    r14 = ##0x42FE0000                 /* 127.0f */
.endif
}
{
    v4  = vmem(r17+#0)                 /* w0 */
    r17 = add(r17, r26)
    r18 = add(r18, r27)
}
{
    v1  = vmem(r16++#1)                /* x1 */
    r3  = memw(r18+#0)                 /* sgn1 */
.if \do_recipa
    r5  = ##0x3F800000                 /* 1.0f */
.endif
}
{
    v5  = vmem(r17+#0)                 /* w1 */
    r17 = add(r17, r26)
    v16.qf32 = vmpy(v0.sf, v0.sf)      /* x0^2 */
.if \do_recipa
    r9 = sffixupn(r14, r12)
.endif
}
{
    v2  = vmem(r16++#1)                /* x2 */
    v12 = vsplat(r2)                   /* sgn0 */
    r18 = add(r18, r27)
.if \do_recipa
    r10, p0 = sfrecipa(r14, r12)
.endif
}
{
    v6  = vmem(r17+#0)                 /* w2 */
    r17 = add(r17, r26)
    v0.qf32 = vmpy(v0.sf, v4.sf)       /* u0 */
.if \do_recipa
    r11 = sffixupd(r14, r12)
.endif
}
{
    v3  = vmem(r16++#1)                /* x3 */
    v17.qf32 = vmpy(v1.sf, v1.sf)      /* x1^2 */
.if \do_recipa
    r7 = r5
    r8 = r5
.endif
}
{
    v7  = vmem(r17+#0)                 /* w3 */
    r17 = add(r17, r26)
    v1.qf32 = vmpy(v1.sf, v5.sf)       /* u1 */
    v20.qf32 = vadd(v20.qf32, v16.qf32)/* ssqA += x0^2 */
}
{
    v13 = vsplat(r3)                   /* sgn1 */
    v12.w = vasl(v12.w, v22.w)
.if \do_recipa
    r1 = #0                            /* r12 >= 2^-100 > 0 -> sign bit = 0 */
    r7 -= sfmpy(r11, r10):lib
.endif
}
{
    v18.qf32 = vmpy(v2.sf, v2.sf)      /* x2^2 */
    v0.sf = v0.qf32                    /* u0.sf */
    r2  = memw(r18+#0)                 /* sgn2 */
.if \do_recipa
    r6 = r9
.endif
}
{
    v2.qf32 = vmpy(v2.sf, v6.sf)       /* u2 */
    v29.qf32 = vadd(v29.qf32, v17.qf32)/* ssqB += x1^2 */
    v12 = vand(v12, v23)
    r18 = add(r18, r27)
}
{
    v19.qf32 = vmpy(v3.sf, v3.sf)      /* x3^2 */
    v1.sf = v1.qf32                    /* u1.sf */
    v13.w = vasl(v13.w, v22.w)
.if \do_recipa
    r10 += sfmpy(r7, r10):lib
.endif
}
{
    v3.qf32 = vmpy(v3.sf, v7.sf)       /* u3 */
    r3  = memw(r18+#0)                 /* sgn3 */
    v0  = vxor(v0, v12)                /* u0 ^= sgn0 */
    v13 = vand(v13, v23)
}
{
    v14 = vsplat(r2)                   /* sgn2 */
    v20.qf32 = vadd(v20.qf32, v18.qf32)/* ssqA += x2^2 */
    v2.sf = v2.qf32                    /* u2.sf */
    r18 = add(r18, r27)
}
{
    v15 = vsplat(r3)                   /* sgn3 */
    v1 = vxor(v1, v13)                 /* u1 ^= sgn1 */
.if \do_recipa
    r1 += sfmpy(r9, r10):lib
.endif
}
{
    v29.qf32 = vadd(v29.qf32, v19.qf32)/* ssqB += x3^2 */
    v3.sf = v3.qf32                    /* u3.sf */
.if \do_recipa
    r8 -= sfmpy(r11, r10):lib
.endif
}
{
    v14.w = vasl(v14.w, v22.w)
    v15.w = vasl(v15.w, v22.w)
.if \do_recipa
    r6 -= sfmpy(r11, r1):lib
    r10 += sfmpy(r8, r10):lib
.endif
}
{
    v14 = vand(v14, v23)
    v15 = vand(v15, v23)
}
{
    v2  = vxor(v2, v14)
    v3  = vxor(v3, v15)
.if \do_recipa
    r1 += sfmpy(r6, r10):lib
.endif
}
.if \do_recipa
{ r9 -= sfmpy(r1, r11):lib }
{ r1 += sfmpy(r9, r10, p0):scale }
.endif
.endm

/* Helper macro: FlashNorm Stage 1 (plus_one == 1: u = x * (w + 1.0f)) overlapped w/ SFRECIPA. */
.macro FN_STAGE1_P1 do_recipa
{
    v0  = vmem(r16++#1)                /* x0 */
    r2  = memw(r18+#0)                 /* sgn0 */
.if \do_recipa
    r14 = ##0x42FE0000                 /* 127.0f */
.endif
}
{
    v4  = vmem(r17+#0)                 /* w0 */
    r17 = add(r17, r26)
    r18 = add(r18, r27)
}
{
    v1  = vmem(r16++#1)                /* x1 */
    r3  = memw(r18+#0)                 /* sgn1 */
.if \do_recipa
    r5  = ##0x3F800000                 /* 1.0f */
.endif
}
{
    v5  = vmem(r17+#0)                 /* w1 */
    r17 = add(r17, r26)
    v16.qf32 = vmpy(v0.sf, v0.sf)      /* x0^2 */
    r18 = add(r18, r27)
}
{
    v2  = vmem(r16++#1)                /* x2 */
    v4.qf32 = vadd(v4.sf, v21.sf)      /* w0 + 1 */
.if \do_recipa
    r9 = sffixupn(r14, r12)
    r10, p0 = sfrecipa(r14, r12)
.endif
}
{
    v6  = vmem(r17+#0)                 /* w2 */
    r17 = add(r17, r26)
    v5.qf32 = vadd(v5.sf, v21.sf)      /* w1 + 1 */
.if \do_recipa
    r11 = sffixupd(r14, r12)
.endif
}
{
    v3  = vmem(r16++#1)                /* x3 */
    v17.qf32 = vmpy(v1.sf, v1.sf)      /* x1^2 */
.if \do_recipa
    r7 = r5
    r8 = r5
.endif
}
{
    v7  = vmem(r17+#0)                 /* w3 */
    r17 = add(r17, r26)
    v4.sf = v4.qf32                    /* (w0+1).sf */
    v20.qf32 = vadd(v20.qf32, v16.qf32)/* ssqA += x0^2 */
}
{
    v6.qf32 = vadd(v6.sf, v21.sf)      /* w2 + 1 */
    v5.sf = v5.qf32                    /* (w1+1).sf */
.if \do_recipa
    r1 = #0
    r7 -= sfmpy(r11, r10):lib
.endif
}
{
    v7.qf32 = vadd(v7.sf, v21.sf)      /* w3 + 1 */
    v12 = vsplat(r2)                   /* sgn0 */
    r2  = memw(r18+#0)                 /* sgn2 */
.if \do_recipa
    r6 = r9
.endif
}
{
    v0.qf32 = vmpy(v0.sf, v4.sf)       /* u0 */
    v29.qf32 = vadd(v29.qf32, v17.qf32)/* ssqB += x1^2 */
    r18 = add(r18, r27)
}
{
    v1.qf32 = vmpy(v1.sf, v5.sf)       /* u1 */
    v6.sf = v6.qf32                    /* (w2+1).sf */
    v12.w = vasl(v12.w, v22.w)
.if \do_recipa
    r10 += sfmpy(r7, r10):lib
.endif
}
{
    v18.qf32 = vmpy(v2.sf, v2.sf)      /* x2^2 */
    v7.sf = v7.qf32                    /* (w3+1).sf */
    v12 = vand(v12, v23)
}
{
    v13 = vsplat(r3)                   /* sgn1 */
    r3  = memw(r18+#0)                 /* sgn3 */
    r18 = add(r18, r27)
}
{
    v2.qf32 = vmpy(v2.sf, v6.sf)       /* u2 */
    v0.sf = v0.qf32                    /* u0.sf */
.if \do_recipa
    r1 += sfmpy(r9, r10):lib
.endif
}
{
    v19.qf32 = vmpy(v3.sf, v3.sf)      /* x3^2 */
    v1.sf = v1.qf32                    /* u1.sf */
    v13.w = vasl(v13.w, v22.w)
.if \do_recipa
    r8 -= sfmpy(r11, r10):lib
.endif
}
{
    v3.qf32 = vmpy(v3.sf, v7.sf)       /* u3 */
    v20.qf32 = vadd(v20.qf32, v18.qf32)/* ssqA += x2^2 */
    v13 = vand(v13, v23)
}
{
    v14 = vsplat(r2)                   /* sgn2 */
    v0 = vxor(v0, v12)
.if \do_recipa
    r6 -= sfmpy(r11, r1):lib
.endif
}
{
    v15 = vsplat(r3)                   /* sgn3 */
    v2.sf = v2.qf32                    /* u2.sf */
    v29.qf32 = vadd(v29.qf32, v19.qf32)/* ssqB += x3^2 */
.if \do_recipa
    r10 += sfmpy(r8, r10):lib
.endif
}
{
    v3.sf = v3.qf32                    /* u3.sf */
    v14.w = vasl(v14.w, v22.w)
    v1 = vxor(v1, v13)
}
{
    v15.w = vasl(v15.w, v22.w)
    v14 = vand(v14, v23)
.if \do_recipa
    r1 += sfmpy(r6, r10):lib
.endif
}
{
    v15 = vand(v15, v23)
    v2 = vxor(v2, v14)
.if \do_recipa
    r9 -= sfmpy(r1, r11):lib
.endif
}
{
    v3 = vxor(v3, v15)
.if \do_recipa
    r1 += sfmpy(r9, r10, p0):scale
.endif
}
.endm

/* Helper macro: Register-resident Radix-4 FWHT-128 on v0..v3 (NO 1/sqrt(128) mul!)
 * Preserves v4..v15, v20..v31; uses v16..v19 scratch and r3 = #-4. */
.macro FN_FWHT128_V03
{ r3 = #-4 }
    Q4_R4_BFLY v0, v1, v2, v3, v16, v17, v18, v19
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3) }
{ vdeal(v2, v0, r3) }
{ vdeal(v3, v1, r3) }
    Q4_R4_BFLY v0, v1, v2, v3, v16, v17, v18, v19
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3) }
{ vdeal(v2, v0, r3) }
{ vdeal(v3, v1, r3) }
    Q4_R4_BFLY v0, v1, v2, v3, v16, v17, v18, v19
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3) }
{ v16.qf32 = vadd(v0.sf, v1.sf); v17.qf32 = vsub(v0.sf, v1.sf) }
{ v18.qf32 = vadd(v2.sf, v3.sf); v19.qf32 = vsub(v2.sf, v3.sf) }
{ v0.sf = v16.qf32; v1.sf = v17.qf32 }
{ v2.sf = v18.qf32; v3.sf = v19.qf32 }
{ vdeal(v2, v0, r3) }
{ vdeal(v3, v1, r3) }
{ vdeal(v1, v0, r3) }
{ vdeal(v3, v2, r3) }
.endm

/* Helper macro: Quantize 4 natural-order vectors (va,vb,vc,vd) * r_inv.sf -> q_out (r19++)
 * and accumulate partial INT32 byte sums into v30 (ready for 5-step vror reduction). */
.macro FN_QUANT4_TO_V30 va, vb, vc, vd, r_inv
{ v30 = #0; v4.qf32 = vmpy(\va\().sf, \r_inv\().sf) }
{ v5.qf32 = vmpy(\vb\().sf, \r_inv\().sf); v4.qf32 = vadd(v4.qf32, v25.sf) }
{ v6.qf32 = vmpy(\vc\().sf, \r_inv\().sf); v5.qf32 = vadd(v5.qf32, v25.sf); v4.sf = v4.qf32 }
{ v7.qf32 = vmpy(\vd\().sf, \r_inv\().sf); v6.qf32 = vadd(v6.qf32, v25.sf); v5.sf = v5.qf32 }
{ v7.qf32 = vadd(v7.qf32, v25.sf); v6.sf = v6.qf32; v4.w = vsub(v4.w, v25.w) }
{ v7.sf = v7.qf32; v5.w = vsub(v5.w, v25.w); v4.w = vmin(v4.w, v26.w) }
{ v6.w = vsub(v6.w, v25.w); v5.w = vmin(v5.w, v26.w); v4.w = vmax(v4.w, v27.w) }
{ v7.w = vsub(v7.w, v25.w); v6.w = vmin(v6.w, v26.w); v5.w = vmax(v5.w, v27.w) }
{ v7.w = vmin(v7.w, v26.w); v6.w = vmax(v6.w, v27.w) }
{ v7.w = vmax(v7.w, v27.w); v4.h = vpacke(v5.w, v4.w) }
{ v6.h = vpacke(v7.w, v6.w) }
{ v4.b = vpacke(v6.h, v4.h) }
{ v30.w += vrmpy(v4.b, v28.b); vmem(r19++#1) = v4 }
.endm

/* Helper macro: Standalone amax(v0,v2,v1,v3) -> store raw amax to r20++, clamp >= 2^-100 in r12,
 * copy (v0,v2,v1,v3) -> (v8..v11). */
.macro FN_AMAX_PROLOG
{ v4 = vand(v0, v24); v5 = vand(v2, v24); v6 = vand(v1, v24); v7 = vand(v3, v24) }
{ v4.w = vmax(v4.w, v5.w); v6.w = vmax(v6.w, v7.w); r5 = #64; r6 = #32 }
{ v4.w = vmax(v4.w, v6.w); r7 = #16; r8 = #8; r9 = #4 }
{ v5 = vror(v4, r5); r13 = #0; v8 = v0; v9 = v2 }
{ v4.w = vmax(v4.w, v5.w); v10 = v1; v11 = v3 }
{ v5 = vror(v4, r6) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r7) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r8) }
{ v4.w = vmax(v4.w, v5.w) }
{ v5 = vror(v4, r9) }
{ v4.w = vmax(v4.w, v5.w) }
{ r12 = vextract(v4, r13) }
{ memw(r20++#4) = r12; r15 = ##0x0D800000 }
{ r12 = max(r12, r15) }
.endm

/* Helper macro: Staggered dual reduction: amax(v0..v3) -> r12 & r20++ || sum_a(v30) -> r21++
 * + copy (v0,v2,v1,v3) -> (v8..v11). Ends hardware loop0! */
.macro FN_AMAX_SUMA_ENDLOOP
{ v4 = vand(v0, v24); v5 = vand(v2, v24); v6 = vand(v1, v24); v7 = vand(v3, v24) }
{ v4.w = vmax(v4.w, v5.w); v6.w = vmax(v6.w, v7.w); r5 = #64; r6 = #32 }
{ v4.w = vmax(v4.w, v6.w); r7 = #16; r8 = #8; r9 = #4 }
{ v5 = vror(v4, r5); r13 = #0 }
{ v4.w = vmax(v4.w, v5.w); v6 = vror(v30, r5) }
{ v5 = vror(v4, r6); v30.w = vadd(v30.w, v6.w) }
{ v4.w = vmax(v4.w, v5.w); v6 = vror(v30, r6) }
{ v5 = vror(v4, r7); v30.w = vadd(v30.w, v6.w) }
{ v4.w = vmax(v4.w, v5.w); v6 = vror(v30, r7) }
{ v5 = vror(v4, r8); v30.w = vadd(v30.w, v6.w) }
{ v4.w = vmax(v4.w, v5.w); v6 = vror(v30, r8) }
{ v5 = vror(v4, r9); v30.w = vadd(v30.w, v6.w) }
{ v4.w = vmax(v4.w, v5.w); v6 = vror(v30, r9) }
{ r12 = vextract(v4, r13) }
{ v30.w = vadd(v30.w, v6.w); memw(r20++#4) = r12; r15 = ##0x0D800000 }
{ r2  = vextract(v30, r13) }
{ r12 = max(r12, r15); v8 = v0; v9 = v2 }
{ memw(r21++#4) = r2; v10 = v1; v11 = v3 }:endloop0
.endm

/* Helper macro: Epilogue for final block (v8..v11, amax_clamped in r12) + normalize sum_sq -> v0.sf!
 * NG-ISA-11: normalize BOTH dual .qf32 accumulators (v20, v29) to .sf BEFORE adding so
 * zero-lane sentinels (0x400000e9) never combine into 0x400000ea (~1.62e+32).
 * Leaves ZERO .qf32 registers live so jumping to .Lfn_stage5 is 100% --strict-qf32-phi clean! */
.macro FN_EPILOGUE_FINAL_TO_V0SF
    MATH_SFRECIPA_127 r12, r1
    FN_QUANT4_TO_V30 v8, v9, v10, v11, r1
{ v20.sf = v20.qf32; v29.sf = v29.qf32; r5 = #64; r6 = #32 }
{ v5 = vror(v30, r5); v0.qf32 = vadd(v20.sf, v29.sf); r7 = #16; r8 = #8 }
{ v30.w = vadd(v30.w, v5.w); v0.sf = v0.qf32; r9 = #4; r13 = #0 }
{ v5 = vror(v30, r6) }
{ v30.w = vadd(v30.w, v5.w) }
{ v5 = vror(v30, r7) }
{ v30.w = vadd(v30.w, v5.w) }
{ v5 = vror(v30, r8) }
{ v30.w = vadd(v30.w, v5.w) }
{ v5 = vror(v30, r9) }
{ v30.w = vadd(v30.w, v5.w) }
{ r5 = vextract(v30, r13) }
{ memw(r21++#4) = r5 }
.endm

/* =========================================================================
 * 1. FlashNorm Single-Pass Fused RMSNorm + PreSign + FWHT-128 + blk128-Quant
 *    void q4_hvx_flashnorm_fwht128_quant_blk128_v81(const q4_flashnorm_blk128_args_t *a [r0])
 *    1-block software-pipelined schedule:
 *      - Overlaps prev-block SFRECIPA (11 scalar pkts) inside next-block Stage 1!
 *      - Overlaps prev-block sum_a vror tree inside next-block amax vror tree!
 *      - Dual sum_sq accumulators (v20, v29) eliminate vadd.qf32 stalls!
 *      - 0 inner spills, 0 calls, 100% --strict-qf32-phi & XQF32 clean!
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_flashnorm_fwht128_quant_blk128_v81
    .type  q4_hvx_flashnorm_fwht128_quant_blk128_v81, @function
q4_hvx_flashnorm_fwht128_quant_blk128_v81:
{
    allocframe(#48)
    r1 = memw(r0+#24)                  /* n_blocks */
}
{
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jump:nt .Lfn_ret_early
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
    /* Load descriptor fields (ALL conditional branches execute BEFORE any .qf32!) */
{
    r16 = memw(r0+#0)                  /* x ptr */
    r17 = memw(r0+#4)                  /* w ptr (or NULL) */
}
{
    r18 = memw(r0+#8)                  /* in_signs ptr (or NULL) */
    r19 = memw(r0+#12)                 /* q_out ptr */
}
{
    r20 = memw(r0+#16)                 /* scale_out cursor */
    r21 = memw(r0+#20)                 /* sum_a_out cursor */
}
{
    r22 = memw(r0+#24)                 /* n_blocks */
    r23 = memw(r0+#28)                 /* inv_d (f32 bits) */
}
{
    r24 = r20                          /* scale_out_base */
    r25 = memw(r0+#32)                 /* eps (f32 bits) */
}
{
    r2  = memw(r0+#36)                 /* flags: bit0=plus_one */
    r26 = #128                         /* w vector byte step (128 if w!=NULL else 0) */
    r27 = #4                           /* in_signs word step (4 if in_signs!=NULL else 0) */
}
{
    p0 = cmp.eq(r17, #0)               /* w == NULL? */
    p1 = cmp.eq(r18, #0)               /* in_signs == NULL? */
    r3 = #0                            /* eff_plus_one = 0 */
}
{
    p2 = tstbit(r2, #0)                /* flags & PLUS_ONE? */
    r4 = ##0x3F800000                  /* 1.0f */
}
{
    if (p2) r3 = r4                    /* plus_one -> 1.0f */
    r5 = add(pc, ##.Lmath_ones_f32_128b@PCREL)
}
{
    if (p0) r17 = r5                   /* w==NULL -> static 1.0f vector */
    if (p0) r26 = #0                   /* w==NULL -> stride 0 */
    if (p0) r3  = #0                   /* w==NULL -> eff_plus_one = 0 (1.0f already!) */
}
{
    r6 = add(pc, ##.Lmath_zero_u32_4b@PCREL)
    if (p1) r27 = #0                   /* in_signs==NULL -> stride 0 */
}
{
    if (p1) r18 = r6                   /* in_signs==NULL -> static 0 word */
    r7 = add(pc, ##.Lfwht_shl_32@PCREL)
}
    /* Load loop-invariant HVX constants into v21..v28 */
{
    v21 = vsplat(r3)                   /* 0.0f or 1.0f */
    v22 = vmem(r7+#0)                  /* [31..0] sign shift table */
    r5  = ##0x80000000
}
{
    v23 = vsplat(r5)                   /* sign-bit mask */
    r6  = ##0x7FFFFFFF
}
{
    v24 = vsplat(r6)                   /* abs mask */
    r7  = ##0x4B400000
}
{
    v25 = vsplat(r7)                   /* 1.5 * 2^23 RNE magic */
    r8  = #127
    r9  = #-127
}
{
    v26 = vsplat(r8)                   /* +127 */
    v27 = vsplat(r9)                   /* -127 */
    r10 = ##0x01010101
}
{
    v28 = vsplat(r10)                  /* 0x01010101 for vrmpy sum_a */
    v20 = #0                           /* sum_sq acc A */
    v29 = #0                           /* sum_sq acc B */
    p2  = cmp.eq(r3, #0)               /* eff_plus_one == 0? */
}
{
    r4  = add(r22, #-1)                /* n_blocks - 1 */
    p3  = cmp.gtu(r22, #1)             /* n_blocks >= 2? */
    if (!p3.new) jump:nt .Lfn_single_blk
}
{
    if (!p2) jump:nt .Lfn_pipe_p1_entry
}
    /* --- Fast Path A: plus_one == 0, n_blocks >= 2 (1-block pipelined) --- */
    FN_STAGE1_P0 0
    FN_FWHT128_V03
    FN_AMAX_PROLOG
{
    loop0(.Lfn_pipe_p0_loop, r4)
}
    .falign
.Lfn_pipe_p0_loop:
    FN_STAGE1_P0 1
    FN_QUANT4_TO_V30 v8, v9, v10, v11, r1
    FN_FWHT128_V03
    FN_AMAX_SUMA_ENDLOOP

    FN_EPILOGUE_FINAL_TO_V0SF
{
    jump .Lfn_stage5
}

    /* --- Fast Path B: plus_one == 1, n_blocks >= 2 (1-block pipelined) --- */
    .p2align 5
.Lfn_pipe_p1_entry:
    FN_STAGE1_P1 0
    FN_FWHT128_V03
    FN_AMAX_PROLOG
{
    loop0(.Lfn_pipe_p1_loop, r4)
}
    .falign
.Lfn_pipe_p1_loop:
    FN_STAGE1_P1 1
    FN_QUANT4_TO_V30 v8, v9, v10, v11, r1
    FN_FWHT128_V03
    FN_AMAX_SUMA_ENDLOOP

    FN_EPILOGUE_FINAL_TO_V0SF
{
    jump .Lfn_stage5
}

    /* --- Edge Path C: n_blocks == 1 (handles both plus_one == 0 and 1 cleanly) --- */
    .p2align 5
.Lfn_single_blk:
    FN_STAGE1_P1 0
    FN_FWHT128_V03
    FN_AMAX_PROLOG
    FN_EPILOGUE_FINAL_TO_V0SF

    /* --- Stage 5 (Post-Loop, 1x/token): v0.sf = partial sum_sq (ALREADY .sf, 0 .qf32 live!) --- */
    .p2align 5
.Lfn_stage5:
{
    r8  = #64
    r9  = #32
    r10 = #16
    r11 = #8
}
{
    v1  = vror(v0, r8)
    r12 = #4
}
{ v0.qf32 = vadd(v0.sf, v1.sf) }
{ v0.sf = v0.qf32 }
{ v1 = vror(v0, r9) }
{ v0.qf32 = vadd(v0.sf, v1.sf) }
{ v0.sf = v0.qf32 }
{ v1 = vror(v0, r10) }
{ v0.qf32 = vadd(v0.sf, v1.sf) }
{ v0.sf = v0.qf32 }
{ v1 = vror(v0, r11) }
{ v0.qf32 = vadd(v0.sf, v1.sf) }
{ v0.sf = v0.qf32 }
{ v1 = vror(v0, r12) }
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    v2 = vsplat(r23)                   /* inv_d */
    v6 = vsplat(r25)                   /* eps */
}
{
    v0.sf = v0.qf32
    r8 = ##0x5F3759DF                  /* rsqrt seed */
}
{
    v0.qf32 = vmpy(v0.sf, v2.sf)       /* ss * inv_d */
    r9 = ##0x3FC00000                  /* 1.5f */
}
{
    v0.qf32 = vadd(v0.qf32, v6.sf)     /* y = ss * inv_d + eps */
    v7 = vsplat(r8)
    r10 = ##0x3F000000                 /* 0.5f */
}
{
    v0.sf = v0.qf32
    v8 = vsplat(r9)
    v9 = vsplat(r10)
    r11 = #1
}
    /* 3x NR in native .qf32 -> 24-bit IEEE exact inv_rms in v10.sf */
{
    v11.qf32 = vmpy(v0.sf, v9.sf)      /* half_y = 0.5 * y */
    v10.uw = vlsr(v0.uw, r11)
}
{ v10.w = vsub(v7.w, v10.w) }
{ v1.qf32 = vmpy(v10.sf, v10.sf) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v8.sf, v1.sf) }
{ v1.sf = v1.qf32 }
{ v10.qf32 = vmpy(v10.sf, v1.sf) }
    .rept 2
{ v1.qf32 = vmpy(v10.qf32, v10.qf32) }
{ v1.qf32 = vmpy(v11.qf32, v1.qf32) }
{ v1.sf = v1.qf32 }
{ v1.qf32 = vsub(v8.sf, v1.sf) }
{ v10.qf32 = vmpy(v10.qf32, v1.qf32) }
    .endr
{
    v10.sf = v10.qf32
    r13 = #0
    r11 = ##0x3DB504F3                 /* 1 / sqrt(128) */
}
{
    r0 = vextract(v0, r13)             /* y = ss * inv_d + eps (isSolo!) */
}
{
    r10 = vextract(v10, r13)           /* inv_rms (isSolo!) */
}
{
    v11.sf = v11.qf32                  /* clear dead half_y .qf32 for --strict-qf32-phi */
    r1 = #0
    r2 = asl(r22, #7)                  /* n_blocks * 128 */
    r3 = asl(r22, #2)                  /* n_blocks * 4 */
}
{
    p0  = sfcmp.gt(r0, r1)             /* y > 0.0f? (guards eps<=0 && ss==0 / NaN!) */
    r19 = sub(r19, r2)                 /* rewind q_out ptr to base */
    r21 = sub(r21, r3)                 /* rewind sum_a_out ptr to base */
    r6  = r22                          /* block countdown = n_blocks */
}
{
    if (!p0) r10 = #0                  /* inv_rms = 0.0f if !(y > 0.0f) */
    r14 = ##0x3C010204                 /* 1 / 127.0f */
    v1.sf = v1.qf32                    /* clear dead NR v1 .qf32 for --strict-qf32-phi */
}
{
    r15 = ##0x322BCC77                 /* 1e-8f floor */
    r10 = sfmpy(r10, r11)              /* factor = inv_rms / sqrt(128) */
}
    .falign
.Lfn_scale_fold:
{ r5 = memw(r24+#0) }                  /* amax_raw */
{ r5 = sfmpy(r5, r10) }                /* amax_eff = amax_raw * inv_rms / sqrt(128) */
{ p0 = sfcmp.ge(r5, r15) }             /* amax_eff >= 1e-8f? (false on tiny OR NaN!) */
{ if (!p0) jump:nt .Lfn_cold_tiny_blk }
{ r5 = sfmpy(r5, r14) }                /* scale_out[b] = amax_eff / 127.0f */
{
    memw(r24++#4) = r5
    r19 = add(r19, #128)
    r21 = add(r21, #4)
    r6  = add(r6, #-1)
}
{
    p1 = cmp.gtu(r6, #0)
    if (p1.new) jump:t .Lfn_scale_fold
}
{ jump .Lfn_epilog_restore }

    /* Cold fixup for amax_eff < 1e-8f (or NaN): prevents noise amplification on
     * near-zero blocks under normal eps. Zeroes block if < 3.937e-11f, else
     * exact ties-to-even in-place rescale + sum_a update (0 .qf32 live!). */
    .p2align 5
.Lfn_cold_tiny_blk:
{
    r7 = ##0x2E2D24A8                  /* 3.9370078e-11f (0.5 / 1.27e10) */
    r8 = sfmpy(r15, r14)               /* sc_floor = 1e-8f / 127.0f */
}
{
    p0 = sfcmp.ge(r5, r7)              /* amax_eff >= 3.937e-11f? (false on tiny/NaN) */
    memw(r24++#4) = r8                 /* store sc_floor */
}
{
    if (p0) jump:nt .Lfn_cold_rescale
    v0 = #0
    r7 = #0
}
{
    vmem(r19++#1) = v0                 /* zero all 128 bytes of q_out[b] */
    memw(r21++#4) = r7                 /* sum_a_out[b] = 0 */
    r6 = add(r6, #-1)
}
{
    p1 = cmp.gtu(r6, #0)
    if (p1.new) jump:t .Lfn_scale_fold
}
{ jump .Lfn_epilog_restore }

    .p2align 5
.Lfn_cold_rescale:
{
    r7  = ##0x4CBEBC20                 /* 1e8f */
    r12 = #0                           /* exact sum_a accumulator */
}
{
    r9  = sfmpy(r5, r7)                /* r = amax_eff * 1e8f in [0.003937, 1.0) */
    r11 = ##0x4B400000                 /* 1.5 * 2^23 exact IEEE RNE magic */
}
{
    r2 = #127
    r3 = #-127
    loop0(.Lfn_cold_rs_loop, #128)
}
    .falign
.Lfn_cold_rs_loop:
{ r8 = memb(r19+#0) }                  /* sign-extended int8_t in [-127, 127] */
{ r8 = convert_w2sf(r8) }
{ r8 = sfmpy(r8, r9) }                 /* q_old * r */
{ r8 = sfadd(r8, r11) }                /* + 1.5 * 2^23 (exact ties-to-even!) */
{ r8 = sub(r8, r11) }                  /* int32_t */
{ r8 = min(r8, r2) }
{ r8 = max(r8, r3) }
{
    memb(r19++#1) = r8                 /* store rescaled int8_t */
    r12 = add(r12, r8)                 /* update exact sum_a */
}:endloop0
{
    memw(r21++#4) = r12
    r6 = add(r6, #-1)
}
{
    p1 = cmp.gtu(r6, #0)
    if (p1.new) jump:t .Lfn_scale_fold
}
.Lfn_epilog_restore:

{
    r27:26 = memd(r29+#40)
    r25:24 = memd(r29+#32)
}
{
    r23:22 = memd(r29+#24)
    r21:20 = memd(r29+#16)
}
{
    r19:18 = memd(r29+#8)
    r17:16 = memd(r29+#0)
}
.Lfn_ret_early:
{
    dealloc_return
}
    .size q4_hvx_flashnorm_fwht128_quant_blk128_v81, .-q4_hvx_flashnorm_fwht128_quant_blk128_v81


/* =========================================================================
 * 2. Two-Level Global-Mantissa + Per-Block E8M0 Dynamic A8 Quantizer
 *    void q4_hvx_fitq2_quant_blk128_e8m0_i8_sum_v81(const float *x [r0],
 *                                                   uint32_t     n_blocks [r1],
 *                                                   int8_t      *q_out [r2],
 *                                                   float       *scale_out [r3],
 *                                                   int32_t     *sum_a_out [r4])
 *    Fully software-pipelined Pass 1 (12 pkts/blk) + Pass 2 (26 pkts/blk,
 *    0 per-block divisions — pure 1x global SFRECIPA + E8M0 exponent shifts!).
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_fitq2_quant_blk128_e8m0_i8_sum_v81
    .type  q4_hvx_fitq2_quant_blk128_e8m0_i8_sum_v81, @function
q4_hvx_fitq2_quant_blk128_e8m0_i8_sum_v81:
{
    allocframe(#32)
    p0 = cmp.gtu(r1, #0)
    if (!p0.new) jump:nt .Le8m0_ret_early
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
    r16 = r0                           /* x_base */
    r17 = r3                           /* scale_out_base */
    r18 = #0                           /* amax_row init = 0 */
    r5  = ##0x7FFFFFFF                 /* abs mask */
}
{
    v24 = vsplat(r5)
    r6  = ##0x4B400000                 /* 1.5 * 2^23 RNE magic */
    r7  = #127
}
{
    v25 = vsplat(r6)
    v26 = vsplat(r7)
    r8  = #-127
}
{
    v27 = vsplat(r8)
    r9  = ##0x01010101
}
{
    v28 = vsplat(r9)
    r10 = ##0x7F800000                 /* +Inf bits (isfinite threshold: abs < 0x7F800000) */
}
{
    v29 = vsplat(r10)                  /* 0x7F800000 for isfinite: vcmp.gt(v29.w, abs.w) */
    v31 = #0                           /* 0.0f replacement for Inf/NaN lanes */
    r19 = r0                           /* Pass-1 x cursor */
    r20 = r3                           /* Pass-1 scale_out cursor */
}
    /* --- Pass 1 Prologue (block 0): load v0..v3 -> v12 = finite amax_vec (Inf/NaN -> 0) --- */
{ v0 = vmem(r19++#1) }
{ v1 = vmem(r19++#1); v12 = vand(v0, v24) }
{ v2 = vmem(r19++#1); v5  = vand(v1, v24); q0 = vcmp.gt(v29.w, v12.w) }
{ v3 = vmem(r19++#1); v6  = vand(v2, v24); q1 = vcmp.gt(v29.w, v5.w) }
{ v7 = vand(v3, v24); v12 = vmux(q0, v12, v31); r5 = #64; r6 = #32 }
{ v5 = vmux(q1, v5, v31); q2 = vcmp.gt(v29.w, v6.w); r7 = #16; r8 = #8 }
{ v12.w = vmax(v12.w, v5.w); q3 = vcmp.gt(v29.w, v7.w); r9 = #4; r13 = #0 }
{ v6 = vmux(q2, v6, v31); v7 = vmux(q3, v7, v31) }
{ v6.w = vmax(v6.w, v7.w) }
{
    v12.w = vmax(v12.w, v6.w)
    r10 = add(r1, #-1)
    p1  = cmp.gtu(r1, #1)
    if (!p1.new) jump:nt .Le8m0_p1_epilog
}
{
    loop0(.Le8m0_amax_pipe, r10)
}
    /* --- Pass 1 Pipelined (13 pkts/blk): reduce prev v12 || load+finite-amax next -> v12 --- */
    .falign
.Le8m0_amax_pipe:
{ v0 = vmem(r19++#1); v13 = vror(v12, r5) }
{ v1 = vmem(r19++#1); v12.w = vmax(v12.w, v13.w); v4 = vand(v0, v24) }
{ v2 = vmem(r19++#1); v13 = vror(v12, r6); v5 = vand(v1, v24); q0 = vcmp.gt(v29.w, v4.w) }
{ v3 = vmem(r19++#1); v12.w = vmax(v12.w, v13.w); v6 = vand(v2, v24) }
{ v13 = vror(v12, r7); v7 = vand(v3, v24); q1 = vcmp.gt(v29.w, v5.w) }
{ v12.w = vmax(v12.w, v13.w); q2 = vcmp.gt(v29.w, v6.w) }
{ v13 = vror(v12, r8); v4 = vmux(q0, v4, v31); q3 = vcmp.gt(v29.w, v7.w) }
{ v12.w = vmax(v12.w, v13.w); v5 = vmux(q1, v5, v31) }
{ v13 = vror(v12, r9); v6 = vmux(q2, v6, v31); v7 = vmux(q3, v7, v31) }
{ v12.w = vmax(v12.w, v13.w); v4.w = vmax(v4.w, v5.w) }
{ r12 = vextract(v12, r13) }
{ v6.w = vmax(v6.w, v7.w); memw(r20++#4) = r12; r18 = max(r18, r12) }
{ v12.w = vmax(v4.w, v6.w) }:endloop0

.Le8m0_p1_epilog:
{ v13 = vror(v12, r5) }
{ v12.w = vmax(v12.w, v13.w) }
{ v13 = vror(v12, r6) }
{ v12.w = vmax(v12.w, v13.w) }
{ v13 = vror(v12, r7) }
{ v12.w = vmax(v12.w, v13.w) }
{ v13 = vror(v12, r8) }
{ v12.w = vmax(v12.w, v13.w) }
{ v13 = vror(v12, r9) }
{ v12.w = vmax(v12.w, v13.w) }
{ r12 = vextract(v12, r13) }
{
    memw(r20++#4) = r12
    r18 = max(r18, r12)
}

    /* Single scalar reciprocal for the ENTIRE row (1x SFRECIPA_127 instead of 16/32!) */
{ r15 = ##0x322BCC77 }                 /* 1e-8f floor */
{ r14 = ##0x3C010204; r18 = max(r18, r15) }
{
    r21 = sfmpy(r18, r14)              /* sc_row = amax_row / 127.0f */
    r22 = lsr(r18, #23)                /* exp_row */
    r23 = and(r18, ##0x007FFFFF)       /* mant_row */
}
    MATH_SFRECIPA_127 r18, r19         /* r19 = inv_row = 127.0f / amax_row */
{ r14 = ##0x3C010204 }
{ r15 = ##0x322BCC77 }
{
    r18 = sfmpy(r15, r14)              /* sc_floor = 1e-8f / 127.0f */
    r20 = r17                          /* reset scale_out cursor */
    r0  = r16                          /* reset x cursor */
}
    /* --- Pass 2 Prologue (block 0): load & sanitize v0..v3 + compute inv_0 (r13) & store sc_0 --- */
{ r12 = memw(r20+#0); v0 = vmem(r0++#1) }
{ p0 = cmp.gtu(r15, r12); r5 = lsr(r12, #23); r6 = and(r12, ##0x007FFFFF) }
{ v1 = vmem(r0++#1); v14 = vand(v0, v24); r7 = sub(r22, r5); p1 = cmp.gtu(r6, r23) }
{ v2 = vmem(r0++#1); v15 = vand(v1, v24); q0 = vcmp.gt(v29.w, v14.w); if (p1) r7 = add(r7, #-1) }
{ v3 = vmem(r0++#1); v16 = vand(v2, v24); q1 = vcmp.gt(v29.w, v15.w); r8 = #0 }
{ v17 = vand(v3, v24); q2 = vcmp.gt(v29.w, v16.w); r7 = max(r7, r8); r9 = #24 }
{ v0 = vmux(q0, v0, v31); q3 = vcmp.gt(v29.w, v17.w); r7 = min(r7, r9) }
{ v1 = vmux(q1, v1, v31); v2 = vmux(q2, v2, v31); r7 = asl(r7, #23) }
{ v3 = vmux(q3, v3, v31); r13 = add(r19, r7); r10 = sub(r21, r7) }
{ if (p0) r13 = #0; if (p0) r10 = r18 }
{
    memw(r20++#4) = r10                /* store sc_0 */
    r11 = add(r1, #-1)
    p2  = cmp.gtu(r1, #1)
    if (!p2.new) jump:nt .Le8m0_p2_epilog
}
{
    loop0(.Le8m0_quant_pipe, r11)
}
    /* --- Pass 2 Pipelined (26 pkts/blk): Quant(b-1) || Load+Sanitize(b) + E8M0 shift(b) --- */
    .falign
.Le8m0_quant_pipe:
{ v30 = #0; v4.qf32 = vmpy(v0.sf, r13.sf); v8 = vmem(r0++#1); r12 = memw(r20+#0) }
{ v5.qf32 = vmpy(v1.sf, r13.sf); v4.qf32 = vadd(v4.qf32, v25.sf); v9 = vmem(r0++#1) }
{ v6.qf32 = vmpy(v2.sf, r13.sf); v5.qf32 = vadd(v5.qf32, v25.sf); v4.sf = v4.qf32; p0 = cmp.gtu(r15, r12) }
{ v7.qf32 = vmpy(v3.sf, r13.sf); v6.qf32 = vadd(v6.qf32, v25.sf); v5.sf = v5.qf32; r5 = lsr(r12, #23) }
{ v7.qf32 = vadd(v7.qf32, v25.sf); v6.sf = v6.qf32; v4.w = vsub(v4.w, v25.w); v10 = vmem(r0++#1) }
{ v7.sf = v7.qf32; v5.w = vsub(v5.w, v25.w); r6 = and(r12, ##0x007FFFFF) }
{ v6.w = vsub(v6.w, v25.w); v4.w = vmin(v4.w, v26.w); v11 = vmem(r0++#1); r7 = sub(r22, r5) }
{ v7.w = vsub(v7.w, v25.w); v5.w = vmin(v5.w, v26.w); v4.w = vmax(v4.w, v27.w); p1 = cmp.gtu(r6, r23) }
{ v6.w = vmin(v6.w, v26.w); v5.w = vmax(v5.w, v27.w); if (p1) r7 = add(r7, #-1); r8 = #0 }
{ v7.w = vmin(v7.w, v26.w); v6.w = vmax(v6.w, v27.w); r7 = max(r7, r8); r9 = #24 }
{ v7.w = vmax(v7.w, v27.w); v4.h = vpacke(v5.w, v4.w); r7 = min(r7, r9) }
{ v6.h = vpacke(v7.w, v6.w); r7 = asl(r7, #23); r5 = #64; r6 = #32 }
{ v4.b = vpacke(v6.h, v4.h); r13 = add(r19, r7); r10 = sub(r21, r7); r7 = #16 }
{ v30.w += vrmpy(v4.b, v28.b); vmem(r2++#1) = v4; if (p0) r13 = #0; if (p0) r10 = r18 }
{ v5 = vror(v30, r5); v14 = vand(v8, v24); memw(r20++#4) = r10; r8 = #8 }
{ v30.w = vadd(v30.w, v5.w); v15 = vand(v9, v24); r9 = #4; r12 = #0 }
{ v5 = vror(v30, r6); v16 = vand(v10, v24); q0 = vcmp.gt(v29.w, v14.w) }
{ v30.w = vadd(v30.w, v5.w); q1 = vcmp.gt(v29.w, v15.w) }
{ v5 = vror(v30, r7); v17 = vand(v11, v24); q2 = vcmp.gt(v29.w, v16.w) }
{ v30.w = vadd(v30.w, v5.w); v0 = vmux(q0, v8, v31) }
{ v5 = vror(v30, r8); q3 = vcmp.gt(v29.w, v17.w); v1 = vmux(q1, v9, v31) }
{ v30.w = vadd(v30.w, v5.w); v2 = vmux(q2, v10, v31) }
{ v5 = vror(v30, r9); v3 = vmux(q3, v11, v31) }
{ v30.w = vadd(v30.w, v5.w) }
{ r5 = vextract(v30, r12) }
{ memw(r4++#4) = r5 }:endloop0

.Le8m0_p2_epilog:
{ v30 = #0; v4.qf32 = vmpy(v0.sf, r13.sf) }
{ v5.qf32 = vmpy(v1.sf, r13.sf); v4.qf32 = vadd(v4.qf32, v25.sf) }
{ v6.qf32 = vmpy(v2.sf, r13.sf); v5.qf32 = vadd(v5.qf32, v25.sf); v4.sf = v4.qf32 }
{ v7.qf32 = vmpy(v3.sf, r13.sf); v6.qf32 = vadd(v6.qf32, v25.sf); v5.sf = v5.qf32 }
{ v7.qf32 = vadd(v7.qf32, v25.sf); v6.sf = v6.qf32; v4.w = vsub(v4.w, v25.w) }
{ v7.sf = v7.qf32; v5.w = vsub(v5.w, v25.w); v4.w = vmin(v4.w, v26.w) }
{ v6.w = vsub(v6.w, v25.w); v5.w = vmin(v5.w, v26.w); v4.w = vmax(v4.w, v27.w) }
{ v7.w = vsub(v7.w, v25.w); v6.w = vmin(v6.w, v26.w); v5.w = vmax(v5.w, v27.w) }
{ v7.w = vmin(v7.w, v26.w); v6.w = vmax(v6.w, v27.w) }
{ v7.w = vmax(v7.w, v27.w); v4.h = vpacke(v5.w, v4.w) }
{ v6.h = vpacke(v7.w, v6.w); r5 = #64; r6 = #32; r7 = #16 }
{ v4.b = vpacke(v6.h, v4.h); r8 = #8; r9 = #4; r12 = #0 }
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
{ r5 = vextract(v30, r12) }
{ memw(r4++#4) = r5 }

{
    r23:22 = memd(r29+#24)
    r21:20 = memd(r29+#16)
}
{
    r19:18 = memd(r29+#8)
    r17:16 = memd(r29+#0)
}
.Le8m0_ret_early:
{
    dealloc_return
}
    .size q4_hvx_fitq2_quant_blk128_e8m0_i8_sum_v81, .-q4_hvx_fitq2_quant_blk128_e8m0_i8_sum_v81


/* =========================================================================
 * 3. v79+ Scalar-Register Vector Scale: dst[i] = src[i] * scale
 *    void q4_hvx_scale_f32_rsf_v81(float *dst [r0], const float *src [r1],
 *                                  float scale [r2], uint32_t n_elems [r3])
 *    Uses Q6_Vqf32_vmpy_VsfRsf (0 vsplat, 0 extra HVX reg, 2 pkts/vec on v81!).
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_scale_f32_rsf_v81
    .type  q4_hvx_scale_f32_rsf_v81, @function
q4_hvx_scale_f32_rsf_v81:
{
    r4 = lsr(r3, #5)
    p0 = cmp.gtu(r3, #31)
    if (!p0.new) jumpr:nt r31
}
{
    loop0(.Lrsf_scale_loop, r4)
}
    .falign
.Lrsf_scale_loop:
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 81)
{
    v0.cur = vmem(r1++#1)
    v1.qf32 = vmpy(v0.sf, r2.sf)
}
#else
{
    v0 = vmem(r1++#1)
}
{
    v1.qf32 = vmpy(v0.sf, r2.sf)
}
#endif
{
    v2.sf = v1.qf32
    vmem(r0++#1) = v2.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_scale_f32_rsf_v81, .-q4_hvx_scale_f32_rsf_v81


/* =========================================================================
 * 4. Verified v79/v81 FP16 -> INT8 Rounded Quantize-Pack Kernel
 *    void q4_hvx_f16_to_s8_rnd_v81(int8_t *dst_s8 [r0], const uint16_t *src_f16 [r1],
 *                                  uint16_t inv_scale_hf [r2], uint32_t n_elems [r3])
 *    Note: vasr(v3.h, v2.h, r5):rnd:sat emits interleaved even/odd bytes
 *    [v2[0], v3[0], v2[1], v3[1], ...]; vdeal(v4.b) restores contiguous [lo, hi].
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_f16_to_s8_rnd_v81
    .type  q4_hvx_f16_to_s8_rnd_v81, @function
q4_hvx_f16_to_s8_rnd_v81:
{
    r4 = lsr(r3, #7)                   /* n_128 = n_elems / 128 */
    p0 = cmp.gtu(r3, #127)
    if (!p0.new) jumpr:nt r31
}
{
    r2 = combine(r2.l, r2.l)           /* pack inv_scale_hf into both halfwords */
    r5 = #0                            /* vasr shift = 0 */
}
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 81)
{
    loop0(.Lf16s8_loop, r4)
}
    .falign
.Lf16s8_loop:
{
    v0.cur = vmem(r1++#1)              /* 64 FP16 lo */
    v2.qf16 = vmpy(v0.hf, r2.hf)
}
{
    v1.cur = vmem(r1++#1)              /* 64 FP16 hi */
    v3.qf16 = vmpy(v1.hf, r2.hf)
    v2.hf = v2.qf16
}
{
    v3.hf = v3.qf16
    v2.h  = v2.hf:rnd                  /* v81 native 1-insn FP16 -> INT16 RNE! */
}
{
    v3.h  = v3.hf:rnd
}
{
    v4.b = vasr(v3.h, v2.h, r5):rnd:sat /* v79+ 1-insn INT16 -> INT8 sat pack */
}
{
    v4.b = vdeal(v4.b)                 /* deinterleave even/odd -> contiguous [lo, hi] */
    vmem(r0++#1) = v4.new
}:endloop0
{
    jumpr r31
}
#else
    /* Exact v79 fallback using qf32 widening + 1.5*2^23 RNE + vpack:sat + vasr + vdeal */
{
    r6 = ##0x3C003C00                  /* 1.0h */
}
{
    v16 = vsplat(r6)
    r7  = ##0x4B400000                 /* 1.5 * 2^23 */
}
{
    v17 = vsplat(r7)
    loop0(.Lf16s8_v79_loop, r4)
}
    .falign
.Lf16s8_v79_loop:
{ v0 = vmem(r1++#1) }
{ v2.qf16 = vmpy(v0.hf, r2.hf); v1 = vmem(r1++#1) }
{ v3.qf16 = vmpy(v1.hf, r2.hf); v2.hf = v2.qf16 }
{ v5:4.qf32 = vmpy(v2.hf, v16.hf); v3.hf = v3.qf16 }
{ v7:6.qf32 = vmpy(v3.hf, v16.hf); v4.qf32 = vadd(v4.qf32, v17.sf) }
{ v5.qf32 = vadd(v5.qf32, v17.sf); v4.sf = v4.qf32 }
{ v6.qf32 = vadd(v6.qf32, v17.sf); v5.sf = v5.qf32 }
{ v7.qf32 = vadd(v7.qf32, v17.sf); v6.sf = v6.qf32 }
{ v7.sf = v7.qf32; v4.w = vsub(v4.w, v17.w); v5.w = vsub(v5.w, v17.w) }
{ v6.w = vsub(v6.w, v17.w); v7.w = vsub(v7.w, v17.w); v2.h = vpack(v5.w, v4.w):sat }
{ v3.h = vpack(v7.w, v6.w):sat }
{ v2.h = vshuff(v2.h) }
{ v3.h = vshuff(v3.h) }
{ v4.b = vasr(v3.h, v2.h, r5):rnd:sat }
{ v4.b = vdeal(v4.b); vmem(r0++#1) = v4.new }:endloop0
{
    jumpr r31
}
#endif
    .size q4_hvx_f16_to_s8_rnd_v81, .-q4_hvx_f16_to_s8_rnd_v81


/* =========================================================================
 * 5. Hardware floor(log2(|x|)) for FP32 (32 x int32_t) & FP16 (64 x int16_t)
 *    Uses v81+ vilog2(v.sf) / vilog2(v.hf) with exact IEEE fallback on v79.
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_vilog2_f32_v81
    .type  q4_hvx_vilog2_f32_v81, @function
q4_hvx_vilog2_f32_v81:
{
    r3 = lsr(r2, #5)
    p0 = cmp.gtu(r2, #31)
    if (!p0.new) jumpr:nt r31
}
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 81)
{
    loop0(.Lilog2_sf_loop, r3)
}
    .falign
.Lilog2_sf_loop:
{
    v0.cur = vmem(r1++#1)
    v1.w = vilog2(v0.sf)
}
{
    vmem(r0++#1) = v1
}:endloop0
{
    jumpr r31
}
#else
{
    r4 = ##0x7FFFFFFF
    r5 = #127
    r7 = #23
}
{
    v4 = vsplat(r4)
    v5 = vsplat(r5)
    r6 = ##0x80000000
}
{
    v6 = vsplat(r6)
    v7 = #0
    loop0(.Lilog2_sf_v79_loop, r3)
}
    .falign
.Lilog2_sf_v79_loop:
{ v0 = vmem(r1++#1) }
{ v1 = vand(v0, v4) }
{ v1.uw = vlsr(v1.uw, r7) }
{ q0 = vcmp.eq(v1.w, v7.w); v2.w = vsub(v1.w, v5.w) }
{ v2 = vmux(q0, v6, v2); vmem(r0++#1) = v2.new }:endloop0
{
    jumpr r31
}
#endif
    .size q4_hvx_vilog2_f32_v81, .-q4_hvx_vilog2_f32_v81


    .p2align 5
    .globl q4_hvx_vilog2_f16_v81
    .type  q4_hvx_vilog2_f16_v81, @function
q4_hvx_vilog2_f16_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    if (!p0.new) jumpr:nt r31
}
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 81)
{
    loop0(.Lilog2_hf_loop, r3)
}
    .falign
.Lilog2_hf_loop:
{
    v0.cur = vmem(r1++#1)
    v1.w = vilog2(v0.hf)
}
{
    vmem(r0++#1) = v1
}:endloop0
{
    jumpr r31
}
#else
{
    r4 = ##0x7FFF7FFF
    r7 = #10
}
{
    v4 = vsplat(r4)
    r5 = ##0x000F000F
}
{
    v5 = vsplat(r5)
    r6 = ##0x80008000
}
{
    v6 = vsplat(r6)
    v7 = #0
    loop0(.Lilog2_hf_v79_loop, r3)
}
    .falign
.Lilog2_hf_v79_loop:
{ v0 = vmem(r1++#1) }
{ v1 = vand(v0, v4) }
{ v1.uh = vlsr(v1.uh, r7) }
{ q0 = vcmp.eq(v1.h, v7.h); v2.h = vsub(v1.h, v5.h) }
{ v2 = vmux(q0, v6, v2); vmem(r0++#1) = v2.new }:endloop0
{
    jumpr r31
}
#endif
    .size q4_hvx_vilog2_f16_v81, .-q4_hvx_vilog2_f16_v81


/* =========================================================================
 * 6. 4-Instruction vlut4 + vmpa/vmps Piecewise Cubic FP16 Reciprocal (1/x)
 *    void q4_hvx_recip_pos_f16_v81(uint16_t *dst_f16 [r0], const uint16_t *src_f16 [r1],
 *                                  uint32_t n_elems [r2])
 * ========================================================================= */
    .p2align 5
    .globl q4_hvx_recip_pos_f16_v81
    .type  q4_hvx_recip_pos_f16_v81, @function
q4_hvx_recip_pos_f16_v81:
{
    r3 = lsr(r2, #6)                   /* n_vec = n_elems / 64 */
    p0 = cmp.gtu(r2, #63)
    if (!p0.new) jumpr:nt r31
}
{ r5 = ##0xFAE6F6D4 }                  /* lut0 hi */
{ r4 = ##0xEE73D6A3 }                  /* lut0 lo */
{ r7 = ##0x2E494061 }                  /* lut1 hi */
{ r6 = ##0x59097A14 }                  /* lut1 lo */
{ r9 = ##0x5DF66B71 }                  /* lut2 hi */
{ r8 = ##0x77AB7FC2 }                  /* lut2 lo */
{ r11 = ##0x79E57D42 }                 /* lut3 hi */
{ r10 = ##0x7F4E8001 }                 /* lut3 lo */
{ r12 = ##0x03FF03FF }                 /* mantissa mask */
{
    v10 = vsplat(r12)
    r13 = ##0x001F001F                 /* 31 = 2*15 + 1 */
}
{
    v11 = vsplat(r13)
    r12 = #6
    r13 = #10
    r14 = #5
}
{
    loop0(.Lrcp_f16_loop, r3)
}
    .falign
.Lrcp_f16_loop:
{
    v0 = vmem(r1++#1)
}
{
    v1.h  = vasl(v0.h, r12)            /* mant_u16 = avals << 6 */
    v2.uh = vlsr(v0.uh, r13)           /* exp_u16  = avals >> 10 */
}
{
    v3.h = vlut4(v1.uh, r5:4.h)
}
{
    v3.h = vmpa(v3.h, v1.uh, r7:6.uh):sat
}
{
    v3.h = vmps(v3.h, v1.uh, r9:8.uh):sat
}
{
    v3.h = vmpa(v3.h, v1.uh, r11:10.uh):sat
}
{
    v4.uh = vcl0(v3.uh)                /* leading zeros */
    v5.h  = vsub(v11.h, v2.h)          /* 31 - exp_u16 */
}
{
    v3.h  = vasl(v3.h, v4.h)
    v5.h  = vsub(v5.h, v4.h)           /* 31 - exp_u16 - vcl0 */
}
{
    v3.h  = vasr(v3.h, r14)            /* >> 5 */
    v5.h  = vasl(v5.h, r13)            /* << 10 */
}
{
    v3    = vand(v3, v10)              /* & 0x03FF */
}
{
    v3    = vor(v5, v3)
    vmem(r0++#1) = v3.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_recip_pos_f16_v81, .-q4_hvx_recip_pos_f16_v81
