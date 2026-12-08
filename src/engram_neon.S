/*
 * engram_neon.S - AArch64 NEON helpers for 0-RAM BF16 Engram/Embedding
 *                 conversion and fast 248K-vocab FP32 argmax.
 *
 * Targets ARMv8.4-A+ (Android NDK r29 aarch64-linux-android35-clang).
 * Zero stack spills, leaf functions only.
 */
#if defined(__aarch64__)

    .text
    .align 4

/*
 * void q4_bf16_to_fp32(const uint16_t *src [x0], float *dst [x1], size_t n [x2])
 * Unrolled 16 BF16 elements (32B load -> 64B store) via exact shll/shll2 #16.
 */
    .global q4_bf16_to_fp32
    .type   q4_bf16_to_fp32, %function
q4_bf16_to_fp32:
    cbz     x2, .Lbf32_done
    cmp     x2, #16
    b.lo    .Lbf32_tail4
.Lbf32_loop16:
    ldp     q0, q1, [x0], #32
    shll    v2.4s,  v0.4h, #16
    shll2   v3.4s,  v0.8h, #16
    shll    v4.4s,  v1.4h, #16
    shll2   v5.4s,  v1.8h, #16
    stp     q2, q3, [x1], #32
    stp     q4, q5, [x1], #32
    sub     x2, x2, #16
    cmp     x2, #16
    b.hs    .Lbf32_loop16

.Lbf32_tail4:
    cmp     x2, #4
    b.lo    .Lbf32_tail1
.Lbf32_loop4:
    ldr     d0, [x0], #8
    shll    v2.4s, v0.4h, #16
    str     q2, [x1], #16
    sub     x2, x2, #4
    cmp     x2, #4
    b.hs    .Lbf32_loop4

.Lbf32_tail1:
    cbz     x2, .Lbf32_done
.Lbf32_loop1:
    ldrh    w3, [x0], #2
    lsl     w3, w3, #16
    str     w3, [x1], #4
    subs    x2, x2, #1
    b.ne    .Lbf32_loop1
.Lbf32_done:
    ret
    .size   q4_bf16_to_fp32, .-q4_bf16_to_fp32

/*
 * void q4_bf16_to_fp16(const uint16_t *src [x0], uint16_t *dst [x1], size_t n [x2])
 * Uses exact IEEE-754 hardware fcvtn/fcvtn2 (BF16 -> FP32 -> FP16).
 */
    .global q4_bf16_to_fp16
    .type   q4_bf16_to_fp16, %function
q4_bf16_to_fp16:
    cbz     x2, .Lbf16_done
    cmp     x2, #8
    b.lo    .Lbf16_tail1
.Lbf16_loop8:
    ldr     q0, [x0], #16
    shll    v2.4s,  v0.4h, #16
    shll2   v3.4s,  v0.8h, #16
    fcvtn   v4.4h,  v2.4s
    fcvtn2  v4.8h,  v3.4s
    str     q4, [x1], #16
    sub     x2, x2, #8
    cmp     x2, #8
    b.hs    .Lbf16_loop8

.Lbf16_tail1:
    cbz     x2, .Lbf16_done
.Lbf16_loop1:
    ldrh    w3, [x0], #2
    lsl     w3, w3, #16
    fmov    s0, w3
    fcvt    h0, s0
    str     h0, [x1], #2
    subs    x2, x2, #1
    b.ne    .Lbf16_loop1
.Lbf16_done:
    ret
    .size   q4_bf16_to_fp16, .-q4_bf16_to_fp16

/*
 * int32_t q4_fp32_argmax_simd(const float *src [x0], size_t n [x1])
 * Exact lowest-index tie-breaking argmax over vocab logits.
 */
    .global q4_fp32_argmax_simd
    .type   q4_fp32_argmax_simd, %function
q4_fp32_argmax_simd:
    cbz     x1, .Larg_zero
    mov     x3, #0                  /* current index */
    mov     w5, #0xFF800000         /* -INFINITY (NaN-safe init) */
    fmov    s0, w5                  /* best_val = -inf */
    mov     w4, #0                  /* best_idx = 0 */

    cmp     x1, #16
    b.lo    .Larg_scalar

    sub     x5, x1, #15             /* limit for 16-wide step */
.Larg_loop16:
    ldp     q1, q2, [x0]
    ldp     q3, q4, [x0, #32]
    fmaxnm  v5.4s, v1.4s, v2.4s
    fmaxnm  v6.4s, v3.4s, v4.4s
    fmaxnm  v5.4s, v5.4s, v6.4s
    fmaxnmv s7, v5.4s
    fcmp    s7, s0
    b.le    .Larg_next16

    /* Rare path: new maximum inside this 16-element chunk; scan exact lowest id */
    mov     x6, #0
.Larg_scan16:
    ldr     s8, [x0, x6, lsl #2]
    fcmp    s8, s0
    b.le    .Larg_scan16_n
    fmov    s0, s8
    add     x7, x3, x6
    mov     w4, w7
.Larg_scan16_n:
    add     x6, x6, #1
    cmp     x6, #16
    b.lo    .Larg_scan16

.Larg_next16:
    add     x0, x0, #64
    add     x3, x3, #16
    cmp     x3, x5
    b.lo    .Larg_loop16

.Larg_scalar:
    cmp     x3, x1
    b.hs    .Larg_ret
.Larg_sloop:
    ldr     s8, [x0], #4
    fcmp    s8, s0
    b.le    .Larg_snext
    fmov    s0, s8
    mov     w4, w3
.Larg_snext:
    add     x3, x3, #1
    cmp     x3, x1
    b.lo    .Larg_sloop

.Larg_ret:
    mov     w0, w4
    ret
.Larg_zero:
    mov     w0, #0
    ret
    .size   q4_fp32_argmax_simd, .-q4_fp32_argmax_simd

    .section .note.GNU-stack,"",%progbits
#endif
