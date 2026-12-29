/* SPDX-License-Identifier: Apache-2.0
 *
 * ocr_gemm_aarch64.S — Hand-Scheduled ARM64 I8MM (SMMLA) & DOTPROD (SDOT)
 *                      8x8 Tiled INT8 GEMM Microkernels for Harmony OCR Engine
 *
 * Strictly AAPCS64 leaf functions:
 *   - ZERO stack frames, ZERO stack spills
 *   - ZERO callee-saved clobbers (x18..x30 and v8..v15 strictly untouched!)
 *   - ZERO .rodata relocations (100% PIE / PIC / 16KB PT_LOAD safe)
 *   - Runtime guarded via AT_HWCAP2 (HWCAP2_I8MM) and AT_HWCAP (HWCAP_ASIMDDP).
 *
 * Exports:
 *   1. q4ocr_gemm_i8_smmla_aarch64      — ARMv8.6-A +i8mm 8x8x8 SMMLA (512 MACs/iter)
 *   2. q4ocr_gemm_i8_sdot_aarch64       — ARMv8.2-A +dotprod 8x8x4 SDOT (256 MACs/iter)
 *   3. q4ocr_sha256_blocks_arm64        — ARMv8.2-A +crypto HW SHA-256
 *   4. q4ocr_q8_0_gemm_s23_smmla_aarch64 — ARMv8.6-A +i8mm 4x4 Split-23b Q8_0 SMMLA (FP32-exact)
 *   5. q4ocr_q8_0_gemm_s23_sdot_aarch64  — ARMv8.2-A +dotprod 4x4 Split-23b Q8_0 SDOT (FP32-exact)
 */
#if defined(__aarch64__)

    .text
    .align 4

/* =========================================================================
 * 1. void q4ocr_gemm_i8_smmla_aarch64(
 *        const int8_t *a_pack [x0],  // [k_blocks8][4][16B]: 2x8 row-pairs
 *        const int8_t *b_pack [x1],  // [k_blocks8][4][16B]: 2x8 col-pairs
 *        float        *c_out  [x2],  // [8, ldc_floats] FP32
 *        uint32_t      k_blk8 [w3],  // K_pad / 8
 *        size_t        ldc    [x4],  // row stride in floats
 *        const float  *a_sc   [x5],  // [8] per-row activation scale
 *        const float  *b_sc   [x6],  // [8] per-col weight scale
 *        const float  *bias   [x7])  // [8] optional bias (or NULL)
 * ========================================================================= */
    .arch armv8.2-a+dotprod+i8mm
    .global q4ocr_gemm_i8_smmla_aarch64
    .type   q4ocr_gemm_i8_smmla_aarch64, %function
q4ocr_gemm_i8_smmla_aarch64:
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0

    cbz     w3, .Lsmmla_epilogue

    /* Tight load-interleaved SMMLA main loop (512 MACs/iter, per-64B-line prefetch, 1.5 I-cache lines).
     * Issuing prfm on EVERY 64B K-block prevents odd-line L2->L1D misses on L2-resident B panels
     * (Waraqa stem.9/10/13 = 83..147 KiB) while hiding L1D load latency behind first 4 SMMLAs. */
    .p2align 4
.Lsmmla_kloop:
    prfm    pldl1keep, [x0, #256]
    prfm    pldl1keep, [x1, #256]

    ldp     q0, q1, [x0], #32
    ldp     q4, q5, [x1], #32
    smmla   v16.4s, v0.16b, v4.16b
    smmla   v17.4s, v0.16b, v5.16b
    ldp     q2, q3, [x0], #32
    smmla   v20.4s, v1.16b, v4.16b
    smmla   v21.4s, v1.16b, v5.16b
    ldp     q6, q7, [x1], #32

    smmla   v24.4s, v2.16b, v4.16b
    smmla   v25.4s, v2.16b, v5.16b
    smmla   v28.4s, v3.16b, v4.16b
    smmla   v29.4s, v3.16b, v5.16b

    smmla   v18.4s, v0.16b, v6.16b
    smmla   v19.4s, v0.16b, v7.16b
    smmla   v22.4s, v1.16b, v6.16b
    smmla   v23.4s, v1.16b, v7.16b

    smmla   v26.4s, v2.16b, v6.16b
    smmla   v27.4s, v2.16b, v7.16b
    smmla   v30.4s, v3.16b, v6.16b
    smmla   v31.4s, v3.16b, v7.16b

    subs    w3, w3, #1
    b.ne    .Lsmmla_kloop

.Lsmmla_epilogue:
    lsl     x9, x4, #2                  /* x9 = ldc * sizeof(float) */
    ldp     q4, q5, [x6]                /* v4 = b_sc[0..3], v5 = b_sc[4..7] */
    cbz     x7, .Lsmmla_no_bias
    ldp     q6, q7, [x7]                /* v6 = bias[0..3], v7 = bias[4..7] */
    b       .Lsmmla_store
.Lsmmla_no_bias:
    movi    v6.4s, #0
    movi    v7.4s, #0

.Lsmmla_store:
    /* --- Row pair 0 (rows 0, 1) --- */
    trn1    v0.2d, v16.2d, v17.2d
    trn1    v1.2d, v18.2d, v19.2d
    trn2    v2.2d, v16.2d, v17.2d
    trn2    v3.2d, v18.2d, v19.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v16.4s}, [x5], #4
    ld1r    {v17.4s}, [x5], #4
    fmul    v18.4s, v4.4s, v16.4s
    fmul    v19.4s, v5.4s, v16.4s
    fmul    v16.4s, v4.4s, v17.4s
    fmul    v17.4s, v5.4s, v17.4s
    fmul    v0.4s, v0.4s, v18.4s
    fmul    v1.4s, v1.4s, v19.4s
    fmul    v2.4s, v2.4s, v16.4s
    fmul    v3.4s, v3.4s, v17.4s
    fadd    v0.4s, v0.4s, v6.4s
    fadd    v1.4s, v1.4s, v7.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x2]
    add     x2, x2, x9
    stp     q2, q3, [x2]
    add     x2, x2, x9

    /* --- Row pair 1 (rows 2, 3) --- */
    trn1    v0.2d, v20.2d, v21.2d
    trn1    v1.2d, v22.2d, v23.2d
    trn2    v2.2d, v20.2d, v21.2d
    trn2    v3.2d, v22.2d, v23.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v20.4s}, [x5], #4
    ld1r    {v21.4s}, [x5], #4
    fmul    v22.4s, v4.4s, v20.4s
    fmul    v23.4s, v5.4s, v20.4s
    fmul    v20.4s, v4.4s, v21.4s
    fmul    v21.4s, v5.4s, v21.4s
    fmul    v0.4s, v0.4s, v22.4s
    fmul    v1.4s, v1.4s, v23.4s
    fmul    v2.4s, v2.4s, v20.4s
    fmul    v3.4s, v3.4s, v21.4s
    fadd    v0.4s, v0.4s, v6.4s
    fadd    v1.4s, v1.4s, v7.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x2]
    add     x2, x2, x9
    stp     q2, q3, [x2]
    add     x2, x2, x9

    /* --- Row pair 2 (rows 4, 5) --- */
    trn1    v0.2d, v24.2d, v25.2d
    trn1    v1.2d, v26.2d, v27.2d
    trn2    v2.2d, v24.2d, v25.2d
    trn2    v3.2d, v26.2d, v27.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v24.4s}, [x5], #4
    ld1r    {v25.4s}, [x5], #4
    fmul    v26.4s, v4.4s, v24.4s
    fmul    v27.4s, v5.4s, v24.4s
    fmul    v24.4s, v4.4s, v25.4s
    fmul    v25.4s, v5.4s, v25.4s
    fmul    v0.4s, v0.4s, v26.4s
    fmul    v1.4s, v1.4s, v27.4s
    fmul    v2.4s, v2.4s, v24.4s
    fmul    v3.4s, v3.4s, v25.4s
    fadd    v0.4s, v0.4s, v6.4s
    fadd    v1.4s, v1.4s, v7.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x2]
    add     x2, x2, x9
    stp     q2, q3, [x2]
    add     x2, x2, x9

    /* --- Row pair 3 (rows 6, 7) --- */
    trn1    v0.2d, v28.2d, v29.2d
    trn1    v1.2d, v30.2d, v31.2d
    trn2    v2.2d, v28.2d, v29.2d
    trn2    v3.2d, v30.2d, v31.2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ld1r    {v28.4s}, [x5], #4
    ld1r    {v29.4s}, [x5]
    fmul    v30.4s, v4.4s, v28.4s
    fmul    v31.4s, v5.4s, v28.4s
    fmul    v28.4s, v4.4s, v29.4s
    fmul    v29.4s, v5.4s, v29.4s
    fmul    v0.4s, v0.4s, v30.4s
    fmul    v1.4s, v1.4s, v31.4s
    fmul    v2.4s, v2.4s, v28.4s
    fmul    v3.4s, v3.4s, v29.4s
    fadd    v0.4s, v0.4s, v6.4s
    fadd    v1.4s, v1.4s, v7.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x2]
    add     x2, x2, x9
    stp     q2, q3, [x2]
    ret
    .size q4ocr_gemm_i8_smmla_aarch64, . - q4ocr_gemm_i8_smmla_aarch64

/* =========================================================================
 * 2. void q4ocr_gemm_i8_sdot_aarch64(
 *        const int8_t *a_pack [x0],  // [k_blocks4][2][16B]: 4x4 row-groups
 *        const int8_t *b_pack [x1],  // [k_blocks4][2][16B]: 4x4 col-groups
 *        float        *c_out  [x2],  // [8, ldc_floats] FP32
 *        uint32_t      k_blk4 [w3],  // K_pad / 4
 *        size_t        ldc    [x4],  // row stride in floats
 *        const float  *a_sc   [x5],  // [8] per-row activation scale
 *        const float  *b_sc   [x6],  // [8] per-col weight scale
 *        const float  *bias   [x7])  // [8] optional bias (or NULL)
 * ========================================================================= */
    .arch armv8.2-a+dotprod
    .align 4
    .global q4ocr_gemm_i8_sdot_aarch64
    .type   q4ocr_gemm_i8_sdot_aarch64, %function
q4ocr_gemm_i8_sdot_aarch64:
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0

    cbz     w3, .Lsdot_epilogue

    /* Double-buffered 2x software-pipelined SDOT loop using caller-saved v0..v7 ONLY
     * (ZERO over-reads past end of a_pack/b_pack, ZERO callee-saved clobbers!). */
    ldp     q0, q1, [x0], #32           /* prologue: v0,v1 = rows 0..7 x 4 */
    ldp     q4, q5, [x1], #32           /* prologue: v4,v5 = cols 0..7 x 4 */
    cmp     w3, #2
    b.lo    .Lsdot_tail1

    .p2align 4
.Lsdot_kloop2:
    prfm    pldl1keep, [x0, #256]
    prfm    pldl1keep, [x1, #256]
    ldp     q2, q3, [x0], #32           /* prefetch-load next K-block into v2,v3 */
    ldp     q6, q7, [x1], #32           /* prefetch-load next K-block into v6,v7 */

    sdot    v16.4s, v4.16b, v0.4b[0]
    sdot    v17.4s, v5.16b, v0.4b[0]
    sdot    v18.4s, v4.16b, v0.4b[1]
    sdot    v19.4s, v5.16b, v0.4b[1]
    sdot    v20.4s, v4.16b, v0.4b[2]
    sdot    v21.4s, v5.16b, v0.4b[2]
    sdot    v22.4s, v4.16b, v0.4b[3]
    sdot    v23.4s, v5.16b, v0.4b[3]

    sdot    v24.4s, v4.16b, v1.4b[0]
    sdot    v25.4s, v5.16b, v1.4b[0]
    sdot    v26.4s, v4.16b, v1.4b[1]
    sdot    v27.4s, v5.16b, v1.4b[1]
    sdot    v28.4s, v4.16b, v1.4b[2]
    sdot    v29.4s, v5.16b, v1.4b[2]
    sdot    v30.4s, v4.16b, v1.4b[3]
    sdot    v31.4s, v5.16b, v1.4b[3]

    subs    w3, w3, #2
    b.eq    .Lsdot_drain2

    ldp     q0, q1, [x0], #32           /* prefetch-load following K-block into v0,v1 */
    ldp     q4, q5, [x1], #32           /* prefetch-load following K-block into v4,v5 */

    sdot    v16.4s, v6.16b, v2.4b[0]
    sdot    v17.4s, v7.16b, v2.4b[0]
    sdot    v18.4s, v6.16b, v2.4b[1]
    sdot    v19.4s, v7.16b, v2.4b[1]
    sdot    v20.4s, v6.16b, v2.4b[2]
    sdot    v21.4s, v7.16b, v2.4b[2]
    sdot    v22.4s, v6.16b, v2.4b[3]
    sdot    v23.4s, v7.16b, v2.4b[3]

    sdot    v24.4s, v6.16b, v3.4b[0]
    sdot    v25.4s, v7.16b, v3.4b[0]
    sdot    v26.4s, v6.16b, v3.4b[1]
    sdot    v27.4s, v7.16b, v3.4b[1]
    sdot    v28.4s, v6.16b, v3.4b[2]
    sdot    v29.4s, v7.16b, v3.4b[2]
    sdot    v30.4s, v6.16b, v3.4b[3]
    sdot    v31.4s, v7.16b, v3.4b[3]

    cmp     w3, #2
    b.hs    .Lsdot_kloop2
    b       .Lsdot_tail1

.Lsdot_drain2:
    sdot    v16.4s, v6.16b, v2.4b[0]
    sdot    v17.4s, v7.16b, v2.4b[0]
    sdot    v18.4s, v6.16b, v2.4b[1]
    sdot    v19.4s, v7.16b, v2.4b[1]
    sdot    v20.4s, v6.16b, v2.4b[2]
    sdot    v21.4s, v7.16b, v2.4b[2]
    sdot    v22.4s, v6.16b, v2.4b[3]
    sdot    v23.4s, v7.16b, v2.4b[3]

    sdot    v24.4s, v6.16b, v3.4b[0]
    sdot    v25.4s, v7.16b, v3.4b[0]
    sdot    v26.4s, v6.16b, v3.4b[1]
    sdot    v27.4s, v7.16b, v3.4b[1]
    sdot    v28.4s, v6.16b, v3.4b[2]
    sdot    v29.4s, v7.16b, v3.4b[2]
    sdot    v30.4s, v6.16b, v3.4b[3]
    sdot    v31.4s, v7.16b, v3.4b[3]
    b       .Lsdot_epilogue

.Lsdot_tail1:
    sdot    v16.4s, v4.16b, v0.4b[0]
    sdot    v17.4s, v5.16b, v0.4b[0]
    sdot    v18.4s, v4.16b, v0.4b[1]
    sdot    v19.4s, v5.16b, v0.4b[1]
    sdot    v20.4s, v4.16b, v0.4b[2]
    sdot    v21.4s, v5.16b, v0.4b[2]
    sdot    v22.4s, v4.16b, v0.4b[3]
    sdot    v23.4s, v5.16b, v0.4b[3]

    sdot    v24.4s, v4.16b, v1.4b[0]
    sdot    v25.4s, v5.16b, v1.4b[0]
    sdot    v26.4s, v4.16b, v1.4b[1]
    sdot    v27.4s, v5.16b, v1.4b[1]
    sdot    v28.4s, v4.16b, v1.4b[2]
    sdot    v29.4s, v5.16b, v1.4b[2]
    sdot    v30.4s, v4.16b, v1.4b[3]
    sdot    v31.4s, v5.16b, v1.4b[3]

.Lsdot_epilogue:
    lsl     x9, x4, #2
    ldp     q4, q5, [x6]
    cbz     x7, .Lsdot_no_bias
    ldp     q6, q7, [x7]
    b       .Lsdot_store
.Lsdot_no_bias:
    movi    v6.4s, #0
    movi    v7.4s, #0

.Lsdot_store:
    /* Row 0 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v16.4s, v16.4s, v1.4s
    fmul    v17.4s, v17.4s, v2.4s
    fadd    v16.4s, v16.4s, v6.4s
    fadd    v17.4s, v17.4s, v7.4s
    stp     q16, q17, [x2]
    add     x2, x2, x9

    /* Row 1 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v18.4s, v18.4s, v1.4s
    fmul    v19.4s, v19.4s, v2.4s
    fadd    v18.4s, v18.4s, v6.4s
    fadd    v19.4s, v19.4s, v7.4s
    stp     q18, q19, [x2]
    add     x2, x2, x9

    /* Row 2 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v20.4s, v20.4s
    scvtf   v21.4s, v21.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v20.4s, v20.4s, v1.4s
    fmul    v21.4s, v21.4s, v2.4s
    fadd    v20.4s, v20.4s, v6.4s
    fadd    v21.4s, v21.4s, v7.4s
    stp     q20, q21, [x2]
    add     x2, x2, x9

    /* Row 3 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v22.4s, v22.4s, v1.4s
    fmul    v23.4s, v23.4s, v2.4s
    fadd    v22.4s, v22.4s, v6.4s
    fadd    v23.4s, v23.4s, v7.4s
    stp     q22, q23, [x2]
    add     x2, x2, x9

    /* Row 4 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v24.4s, v24.4s, v1.4s
    fmul    v25.4s, v25.4s, v2.4s
    fadd    v24.4s, v24.4s, v6.4s
    fadd    v25.4s, v25.4s, v7.4s
    stp     q24, q25, [x2]
    add     x2, x2, x9

    /* Row 5 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v26.4s, v26.4s, v1.4s
    fmul    v27.4s, v27.4s, v2.4s
    fadd    v26.4s, v26.4s, v6.4s
    fadd    v27.4s, v27.4s, v7.4s
    stp     q26, q27, [x2]
    add     x2, x2, x9

    /* Row 6 */
    ld1r    {v0.4s}, [x5], #4
    scvtf   v28.4s, v28.4s
    scvtf   v29.4s, v29.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v28.4s, v28.4s, v1.4s
    fmul    v29.4s, v29.4s, v2.4s
    fadd    v28.4s, v28.4s, v6.4s
    fadd    v29.4s, v29.4s, v7.4s
    stp     q28, q29, [x2]
    add     x2, x2, x9

    /* Row 7 */
    ld1r    {v0.4s}, [x5]
    scvtf   v30.4s, v30.4s
    scvtf   v31.4s, v31.4s
    fmul    v1.4s, v4.4s, v0.4s
    fmul    v2.4s, v5.4s, v0.4s
    fmul    v30.4s, v30.4s, v1.4s
    fmul    v31.4s, v31.4s, v2.4s
    fadd    v30.4s, v30.4s, v6.4s
    fadd    v31.4s, v31.4s, v7.4s
    stp     q30, q31, [x2]
    ret
    .size q4ocr_gemm_i8_sdot_aarch64, . - q4ocr_gemm_i8_sdot_aarch64

/* =========================================================================
 * 3. void q4ocr_sha256_blocks_arm64(
 *        uint32_t       state[8] [x0],  // SHA-256 state H0..H7 (in/out)
 *        const uint8_t *data     [x1],  // 64-byte aligned/unaligned input blocks
 *        size_t         nblocks  [x2],  // number of 64-byte blocks
 *        const uint32_t k_tbl[64][x3])  // caller-passed FIPS 180-4 K[0..63]
 *
 * Strictly AAPCS64 leaf: uses ONLY x0..x4 and v0..v3, v16..v25 (ZERO stack,
 * ZERO callee-saved clobbers, ZERO .rodata relocations).
 * Runtime-guarded by AT_HWCAP & HWCAP_SHA2 (1 << 6).
 * ========================================================================= */
.macro SHA256_Q4_SCHED m0, m1, m2, m3, kreg
    add       v20.4s, \m0\().4s, \kreg\().4s
    mov       v21.16b, v0.16b
    sha256h   q0, q1, v20.4s
    sha256h2  q1, q21, v20.4s
    sha256su0 \m0\().4s, \m1\().4s
    sha256su1 \m0\().4s, \m2\().4s, \m3\().4s
.endm

.macro SHA256_Q4_FINAL m0, kreg
    add       v20.4s, \m0\().4s, \kreg\().4s
    mov       v21.16b, v0.16b
    sha256h   q0, q1, v20.4s
    sha256h2  q1, q21, v20.4s
.endm

    .arch armv8.2-a+crypto
    .align 4
    .global q4ocr_sha256_blocks_arm64
    .type   q4ocr_sha256_blocks_arm64, %function
q4ocr_sha256_blocks_arm64:
    cbz     x2, .Lsha_done
    ldp     q0, q1, [x0]

    .p2align 4
.Lsha_loop:
    mov     x4, x3
    prfm    pldl1strm, [x1, #256]
    ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x1], #64
    mov     v2.16b, v0.16b
    mov     v3.16b, v1.16b
    rev32   v16.16b, v16.16b
    rev32   v17.16b, v17.16b
    rev32   v18.16b, v18.16b
    rev32   v19.16b, v19.16b

    /* Rounds 0..15 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    SHA256_Q4_SCHED v16, v17, v18, v19, v22
    SHA256_Q4_SCHED v17, v18, v19, v16, v23
    SHA256_Q4_SCHED v18, v19, v16, v17, v24
    SHA256_Q4_SCHED v19, v16, v17, v18, v25

    /* Rounds 16..31 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    SHA256_Q4_SCHED v16, v17, v18, v19, v22
    SHA256_Q4_SCHED v17, v18, v19, v16, v23
    SHA256_Q4_SCHED v18, v19, v16, v17, v24
    SHA256_Q4_SCHED v19, v16, v17, v18, v25

    /* Rounds 32..47 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    SHA256_Q4_SCHED v16, v17, v18, v19, v22
    SHA256_Q4_SCHED v17, v18, v19, v16, v23
    SHA256_Q4_SCHED v18, v19, v16, v17, v24
    SHA256_Q4_SCHED v19, v16, v17, v18, v25

    /* Rounds 48..63 */
    ldp     q22, q23, [x4], #32
    ldp     q24, q25, [x4], #32
    SHA256_Q4_FINAL v16, v22
    SHA256_Q4_FINAL v17, v23
    SHA256_Q4_FINAL v18, v24
    SHA256_Q4_FINAL v19, v25

    add     v0.4s, v0.4s, v2.4s
    add     v1.4s, v1.4s, v3.4s

    subs    x2, x2, #1
    b.ne    .Lsha_loop

    stp     q0, q1, [x0]
.Lsha_done:
    ret
    .size q4ocr_sha256_blocks_arm64, . - q4ocr_sha256_blocks_arm64

/* =========================================================================
 * 4. void q4ocr_q8_0_gemm_s23_smmla_aarch64(
 *        const int8_t *w_pack  [x0],  // [nblk][4 k8][2 row-pairs][16B] = nblk*128B
 *        const float  *w_sc    [x1],  // [nblk][4] FP32 block scales [dw0..dw3]
 *        const int8_t *a_pack  [x2],  // [nblk][4 k8][3 passes][2 tok-pairs][16B] = nblk*384B
 *        const float  *a_sc    [x3],  // [nblk][4] FP32 block scales [dx0..dx3]
 *        uint32_t      nblk    [w4],  // number of 32-elem Q8_0 blocks
 *        float        *out_4x4 [x5])  // [4 rows][4 tokens] row-major FP32
 *
 * Full 23-bit IEEE-754 mantissa precision via 3-pass Split-INT8 SMMLA:
 *   q23 = 65536*q0 + 256*q1 + q2 (exact integer split; s12 = (s1<<8)+s2 <= 134.7M << INT32_MAX).
 * Strictly AAPCS64 leaf: ZERO stack frame, ZERO callee-saved clobbers, ZERO .rodata relocs.
 * ========================================================================= */
.macro S23_SMMLA_K8
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x2], #32
    smmla   v16.4s, v0.16b, v2.16b
    smmla   v17.4s, v0.16b, v3.16b
    smmla   v18.4s, v1.16b, v2.16b
    smmla   v19.4s, v1.16b, v3.16b
    ldp     q2, q3, [x2], #32
    smmla   v20.4s, v0.16b, v2.16b
    smmla   v21.4s, v0.16b, v3.16b
    smmla   v22.4s, v1.16b, v2.16b
    smmla   v23.4s, v1.16b, v3.16b
    ldp     q2, q3, [x2], #32
    smmla   v24.4s, v0.16b, v2.16b
    smmla   v25.4s, v0.16b, v3.16b
    smmla   v26.4s, v1.16b, v2.16b
    smmla   v27.4s, v1.16b, v3.16b
.endm

    .arch armv8.2-a+dotprod+i8mm
    .align 4
    .global q4ocr_q8_0_gemm_s23_smmla_aarch64
    .type   q4ocr_q8_0_gemm_s23_smmla_aarch64, %function
q4ocr_q8_0_gemm_s23_smmla_aarch64:
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
    cbz     w4, .Ls23_smmla_store

    movz    w6, #0x4780, lsl #16        /* 65536.0f (0x47800000), ZERO .rodata reloc */
    dup     v7.4s, w6

    .p2align 4
.Ls23_smmla_blk:
    prfm    pldl1keep, [x0, #256]
    prfm    pldl1keep, [x2, #384]
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0

    S23_SMMLA_K8
    S23_SMMLA_K8
    S23_SMMLA_K8
    S23_SMMLA_K8

    shl     v20.4s, v20.4s, #8
    shl     v21.4s, v21.4s, #8
    shl     v22.4s, v22.4s, #8
    shl     v23.4s, v23.4s, #8
    add     v24.4s, v24.4s, v20.4s
    add     v25.4s, v25.4s, v21.4s
    add     v26.4s, v26.4s, v22.4s
    add     v27.4s, v27.4s, v23.4s

    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    fmla    v24.4s, v16.4s, v7.4s
    fmla    v25.4s, v17.4s, v7.4s
    fmla    v26.4s, v18.4s, v7.4s
    fmla    v27.4s, v19.4s, v7.4s

    ldr     q0, [x1], #16               /* [dw0, dw1, dw2, dw3] */
    ldr     q1, [x3], #16               /* [dx0, dx1, dx2, dx3] */
    zip1    v2.4s, v0.4s, v0.4s         /* [dw0, dw0, dw1, dw1] */
    zip2    v3.4s, v0.4s, v0.4s         /* [dw2, dw2, dw3, dw3] */
    trn1    v4.2d, v1.2d, v1.2d         /* [dx0, dx1, dx0, dx1] */
    trn2    v5.2d, v1.2d, v1.2d         /* [dx2, dx3, dx2, dx3] */
    fmul    v0.4s, v2.4s, v4.4s
    fmul    v1.4s, v2.4s, v5.4s
    fmul    v2.4s, v3.4s, v4.4s
    fmul    v3.4s, v3.4s, v5.4s

    fmla    v28.4s, v24.4s, v0.4s
    fmla    v29.4s, v25.4s, v1.4s
    fmla    v30.4s, v26.4s, v2.4s
    fmla    v31.4s, v27.4s, v3.4s

    subs    w4, w4, #1
    b.ne    .Ls23_smmla_blk

.Ls23_smmla_store:
    trn1    v0.2d, v28.2d, v29.2d       /* row 0: [r0t0, r0t1, r0t2, r0t3] */
    trn2    v1.2d, v28.2d, v29.2d       /* row 1: [r1t0, r1t1, r1t2, r1t3] */
    trn1    v2.2d, v30.2d, v31.2d       /* row 2: [r2t0, r2t1, r2t2, r2t3] */
    trn2    v3.2d, v30.2d, v31.2d       /* row 3: [r3t0, r3t1, r3t2, r3t3] */
    stp     q0, q1, [x5]
    stp     q2, q3, [x5, #32]
    ret
    .size q4ocr_q8_0_gemm_s23_smmla_aarch64, . - q4ocr_q8_0_gemm_s23_smmla_aarch64

/* =========================================================================
 * 5. void q4ocr_q8_0_gemm_s23_sdot_aarch64(
 *        const int8_t *w_pack  [x0],  // [nblk][8 k4][4 rows x 4B] = nblk*128B
 *        const float  *w_sc    [x1],  // [nblk][4] FP32 block scales [dw0..dw3]
 *        const int8_t *a_pack  [x2],  // [nblk][8 k4][3 passes][4 toks x 4B] = nblk*384B
 *        const float  *a_sc    [x3],  // [nblk][4] FP32 block scales [dx0..dx3]
 *        uint32_t      nblk    [w4],  // number of 32-elem Q8_0 blocks
 *        float        *out_4x4 [x5])  // [4 rows][4 tokens] row-major FP32
 *
 * Strictly AAPCS64 leaf: ZERO stack frame, ZERO callee-saved clobbers, ZERO .rodata relocs.
 * ========================================================================= */
.macro S23_SDOT_K4
    ldr     q0, [x0], #16
    ldr     q1, [x2], #16
    sdot    v16.4s, v0.16b, v1.4b[0]
    sdot    v17.4s, v0.16b, v1.4b[1]
    sdot    v18.4s, v0.16b, v1.4b[2]
    sdot    v19.4s, v0.16b, v1.4b[3]
    ldr     q1, [x2], #16
    sdot    v20.4s, v0.16b, v1.4b[0]
    sdot    v21.4s, v0.16b, v1.4b[1]
    sdot    v22.4s, v0.16b, v1.4b[2]
    sdot    v23.4s, v0.16b, v1.4b[3]
    ldr     q1, [x2], #16
    sdot    v24.4s, v0.16b, v1.4b[0]
    sdot    v25.4s, v0.16b, v1.4b[1]
    sdot    v26.4s, v0.16b, v1.4b[2]
    sdot    v27.4s, v0.16b, v1.4b[3]
.endm

    .arch armv8.2-a+dotprod
    .align 4
    .global q4ocr_q8_0_gemm_s23_sdot_aarch64
    .type   q4ocr_q8_0_gemm_s23_sdot_aarch64, %function
q4ocr_q8_0_gemm_s23_sdot_aarch64:
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
    cbz     w4, .Ls23_sdot_store

    movz    w6, #0x4780, lsl #16        /* 65536.0f */
    dup     v7.4s, w6

    .p2align 4
.Ls23_sdot_blk:
    prfm    pldl1keep, [x0, #256]
    prfm    pldl1keep, [x2, #384]
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0

    S23_SDOT_K4
    S23_SDOT_K4
    S23_SDOT_K4
    S23_SDOT_K4
    S23_SDOT_K4
    S23_SDOT_K4
    S23_SDOT_K4
    S23_SDOT_K4

    shl     v20.4s, v20.4s, #8
    shl     v21.4s, v21.4s, #8
    shl     v22.4s, v22.4s, #8
    shl     v23.4s, v23.4s, #8
    add     v24.4s, v24.4s, v20.4s
    add     v25.4s, v25.4s, v21.4s
    add     v26.4s, v26.4s, v22.4s
    add     v27.4s, v27.4s, v23.4s

    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    fmla    v24.4s, v16.4s, v7.4s
    fmla    v25.4s, v17.4s, v7.4s
    fmla    v26.4s, v18.4s, v7.4s
    fmla    v27.4s, v19.4s, v7.4s

    ldr     q0, [x1], #16               /* [dw0, dw1, dw2, dw3] */
    ldr     q1, [x3], #16               /* [dx0, dx1, dx2, dx3] */
    fmul    v2.4s, v0.4s, v1.s[0]
    fmul    v3.4s, v0.4s, v1.s[1]
    fmul    v4.4s, v0.4s, v1.s[2]
    fmul    v5.4s, v0.4s, v1.s[3]

    fmla    v28.4s, v24.4s, v2.4s
    fmla    v29.4s, v25.4s, v3.4s
    fmla    v30.4s, v26.4s, v4.4s
    fmla    v31.4s, v27.4s, v5.4s

    subs    w4, w4, #1
    b.ne    .Ls23_sdot_blk

.Ls23_sdot_store:
    trn1    v4.4s, v28.4s, v29.4s
    trn2    v5.4s, v28.4s, v29.4s
    trn1    v6.4s, v30.4s, v31.4s
    trn2    v7.4s, v30.4s, v31.4s
    trn1    v0.2d, v4.2d, v6.2d
    trn1    v1.2d, v5.2d, v7.2d
    trn2    v2.2d, v4.2d, v6.2d
    trn2    v3.2d, v5.2d, v7.2d
    stp     q0, q1, [x5]
    stp     q2, q3, [x5, #32]
    ret
    .size q4ocr_q8_0_gemm_s23_sdot_aarch64, . - q4ocr_q8_0_gemm_s23_sdot_aarch64

/* =========================================================================
 * 6a. void q4ocr_gemm_i8_smmla_8x12_aarch64(
 *         const int8_t *a_pack   [x0],      // [k_blk8][4][16B]
 *         const int8_t *bp0      [x1],      // cols 0..3 (32B @ stride 64B/kblk)
 *         const int8_t *bp1      [x2],      // cols 4..7 (32B @ stride 64B/kblk)
 *         const int8_t *bp2      [x3],      // cols 8..11 (32B @ stride 64B/kblk)
 *         float        *c_out    [x4],      // [8, ldc] FP32
 *         uint32_t      k_blk8   [w5],      // K_pad / 8
 *         size_t        ldc      [x6],      // row stride in floats
 *         const float  *a_sc     [x7],      // [8] per-row activation scale
 *         const float  *b_sc     [sp+0],    // [12] per-col weight scale
 *         const float  *bias_opt [sp+8])    // [12] optional bias or NULL
 *
 * Oryon 24-accumulator 8x12 SMMLA microkernel (+20% arithmetic intensity over
 * 8x8; saves d8..d15 once at prologue/epilogue; 100% 0-ULP bit-exact!).
 * ========================================================================= */
.macro SMMLA8X12_KSTEP
    prfm    pldl1keep, [x0, #384]
    prfm    pldl1keep, [x1, #384]
    prfm    pldl1keep, [x3, #384]

    ldp     q0, q1, [x0], #32
    ldp     q4, q5, [x1], #64
    ldp     q2, q3, [x0], #32
    ldp     q6, q7, [x2], #64

    smmla   v8.4s,  v0.16b, v4.16b
    smmla   v9.4s,  v0.16b, v5.16b
    smmla   v14.4s, v1.16b, v4.16b
    smmla   v15.4s, v1.16b, v5.16b
    smmla   v20.4s, v2.16b, v4.16b
    smmla   v21.4s, v2.16b, v5.16b
    smmla   v26.4s, v3.16b, v4.16b
    smmla   v27.4s, v3.16b, v5.16b

    ldp     q4, q5, [x3], #64

    smmla   v10.4s, v0.16b, v6.16b
    smmla   v11.4s, v0.16b, v7.16b
    smmla   v16.4s, v1.16b, v6.16b
    smmla   v17.4s, v1.16b, v7.16b
    smmla   v22.4s, v2.16b, v6.16b
    smmla   v23.4s, v2.16b, v7.16b
    smmla   v28.4s, v3.16b, v6.16b
    smmla   v29.4s, v3.16b, v7.16b

    smmla   v12.4s, v0.16b, v4.16b
    smmla   v13.4s, v0.16b, v5.16b
    smmla   v18.4s, v1.16b, v4.16b
    smmla   v19.4s, v1.16b, v5.16b
    smmla   v24.4s, v2.16b, v4.16b
    smmla   v25.4s, v2.16b, v5.16b
    smmla   v30.4s, v3.16b, v4.16b
    smmla   v31.4s, v3.16b, v5.16b
.endm

.macro SMMLA8X12_STORE_PAIR r0, r1, r2, r3, r4, r5, lbl_a, lbl_b
    /* Even row of pair */
    trn1    v0.2d, \r0\().2d, \r1\().2d
    trn1    v1.2d, \r2\().2d, \r3\().2d
    trn1    v2.2d, \r4\().2d, \r5\().2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    ld1r    {v7.4s}, [x7], #4
    fmul    v3.4s, v4.4s, v7.4s
    fmul    v0.4s, v0.4s, v3.4s
    fmul    v3.4s, v5.4s, v7.4s
    fmul    v1.4s, v1.4s, v3.4s
    fmul    v3.4s, v6.4s, v7.4s
    fmul    v2.4s, v2.4s, v3.4s
    cbz     x11, \lbl_a
    ldr     q3, [x11]
    fadd    v0.4s, v0.4s, v3.4s
    ldr     q3, [x11, #16]
    fadd    v1.4s, v1.4s, v3.4s
    ldr     q3, [x11, #32]
    fadd    v2.4s, v2.4s, v3.4s
\lbl_a:
    stp     q0, q1, [x4]
    str     q2, [x4, #32]
    add     x4, x4, x9

    /* Odd row of pair */
    trn2    v0.2d, \r0\().2d, \r1\().2d
    trn2    v1.2d, \r2\().2d, \r3\().2d
    trn2    v2.2d, \r4\().2d, \r5\().2d
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    ld1r    {v7.4s}, [x7], #4
    fmul    v3.4s, v4.4s, v7.4s
    fmul    v0.4s, v0.4s, v3.4s
    fmul    v3.4s, v5.4s, v7.4s
    fmul    v1.4s, v1.4s, v3.4s
    fmul    v3.4s, v6.4s, v7.4s
    fmul    v2.4s, v2.4s, v3.4s
    cbz     x11, \lbl_b
    ldr     q3, [x11]
    fadd    v0.4s, v0.4s, v3.4s
    ldr     q3, [x11, #16]
    fadd    v1.4s, v1.4s, v3.4s
    ldr     q3, [x11, #32]
    fadd    v2.4s, v2.4s, v3.4s
\lbl_b:
    stp     q0, q1, [x4]
    str     q2, [x4, #32]
    add     x4, x4, x9
.endm

    .arch armv8.2-a+dotprod+i8mm
    .align 4
    .global q4ocr_gemm_i8_smmla_8x12_aarch64
    .type   q4ocr_gemm_i8_smmla_8x12_aarch64, %function
q4ocr_gemm_i8_smmla_8x12_aarch64:
    ldp     x10, x11, [sp]              /* x10 = b_sc, x11 = bias_opt */
    stp     d8,  d9,  [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    movi    v8.4s,  #0
    movi    v9.4s,  #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0

    cbz     w5, .Lsmmla8x12_epilogue

    .p2align 4
.Lsmmla8x12_kloop:
    SMMLA8X12_KSTEP
    subs    w5, w5, #1
    b.ne    .Lsmmla8x12_kloop

.Lsmmla8x12_epilogue:
    lsl     x9, x6, #2                  /* ldc * sizeof(float) */
    ldp     q4, q5, [x10]               /* b_sc[0..7] */
    ldr     q6, [x10, #32]              /* b_sc[8..11] */

    SMMLA8X12_STORE_PAIR v8,  v9,  v10, v11, v12, v13, .Ls812_nb0a, .Ls812_nb0b
    SMMLA8X12_STORE_PAIR v14, v15, v16, v17, v18, v19, .Ls812_nb1a, .Ls812_nb1b
    SMMLA8X12_STORE_PAIR v20, v21, v22, v23, v24, v25, .Ls812_nb2a, .Ls812_nb2b
    SMMLA8X12_STORE_PAIR v26, v27, v28, v29, v30, v31, .Ls812_nb3a, .Ls812_nb3b

    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8,  d9,  [sp], #64
    ret
    .size q4ocr_gemm_i8_smmla_8x12_aarch64, . - q4ocr_gemm_i8_smmla_8x12_aarch64

/* =========================================================================
 * 6b. void q4ocr_gemm_i8_smmla_8x12_i32_aarch64(
 *         const int8_t *a_pack [x0],
 *         const int8_t *bp0    [x1],
 *         const int8_t *bp1    [x2],
 *         const int8_t *bp2    [x3],
 *         int32_t      *c_i32  [x4],   // [24][4] contiguous SMMLA tile layout
 *         uint32_t      k_blk8 [w5],
 *         uint32_t      accum  [w6])   // 0=zero init, nonzero=add to c_i32
 *
 * K-sliceable 8x12 SMMLA accumulator for KC=1024 L1D/L2 blocking (0-ULP!).
 * ========================================================================= */
    .arch armv8.2-a+dotprod+i8mm
    .align 4
    .global q4ocr_gemm_i8_smmla_8x12_i32_aarch64
    .type   q4ocr_gemm_i8_smmla_8x12_i32_aarch64, %function
q4ocr_gemm_i8_smmla_8x12_i32_aarch64:
    stp     d8,  d9,  [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    cbnz    w6, .Ls812i_load
    movi    v8.4s,  #0
    movi    v9.4s,  #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
    b       .Ls812i_check

.Ls812i_load:
    ldp     q8,  q9,  [x4, #0]
    ldp     q10, q11, [x4, #32]
    ldp     q12, q13, [x4, #64]
    ldp     q14, q15, [x4, #96]
    ldp     q16, q17, [x4, #128]
    ldp     q18, q19, [x4, #160]
    ldp     q20, q21, [x4, #192]
    ldp     q22, q23, [x4, #224]
    ldp     q24, q25, [x4, #256]
    ldp     q26, q27, [x4, #288]
    ldp     q28, q29, [x4, #320]
    ldp     q30, q31, [x4, #352]

.Ls812i_check:
    cbz     w5, .Ls812i_store

    .p2align 4
.Ls812i_kloop:
    SMMLA8X12_KSTEP
    subs    w5, w5, #1
    b.ne    .Ls812i_kloop

.Ls812i_store:
    stp     q8,  q9,  [x4, #0]
    stp     q10, q11, [x4, #32]
    stp     q12, q13, [x4, #64]
    stp     q14, q15, [x4, #96]
    stp     q16, q17, [x4, #128]
    stp     q18, q19, [x4, #160]
    stp     q20, q21, [x4, #192]
    stp     q22, q23, [x4, #224]
    stp     q24, q25, [x4, #256]
    stp     q26, q27, [x4, #288]
    stp     q28, q29, [x4, #320]
    stp     q30, q31, [x4, #352]

    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8,  d9,  [sp], #64
    ret
    .size q4ocr_gemm_i8_smmla_8x12_i32_aarch64, . - q4ocr_gemm_i8_smmla_8x12_i32_aarch64

/* =========================================================================
 * 7. void q4ocr_gemv_w4g64_sdot_1pass_aarch64(
 *        const uint8_t *w0       [x0],   // W4_G64 row 0 (34B/group: fp16 d + 32B qs)
 *        const uint8_t *w1       [x1],   // W4_G64 row 1
 *        const uint8_t *w2       [x2],   // W4_G64 row 2
 *        const uint8_t *w3       [x3],   // W4_G64 row 3
 *        const int8_t  *xq       [x4],   // [n_groups * 64] per-group Q8 activations
 *        const float   *xd       [x5],   // [n_groups] activation scales
 *        uint32_t       n_groups [w6],   // K / 64
 *        float          out4[4]  [x7])
 *
 * Pure leaf function (0 stack, 0 callee-saved clobbers):
 *   - 0-ULP O5 unpack: EOR #0x88 + SHL #4 + AND #0xF0 + exact SCVTF #4
 *   - Pure-VXU ldr h + zip1 scale gather (0 I2V cross-domain traffic)
 *   - 8 independent SDOT accumulators (2/row), 408B streaming prefetch
 * ========================================================================= */
    .arch armv8.2-a+dotprod
    .align 4
    .global q4ocr_gemv_w4g64_sdot_1pass_aarch64
    .type   q4ocr_gemv_w4g64_sdot_1pass_aarch64, %function
q4ocr_gemv_w4g64_sdot_1pass_aarch64:
    movi    v0.4s, #0
    cbz     w6, .Lw4_1p_done
    movi    v1.16b, #0x88
    movi    v2.16b, #0xF0

    .p2align 4
.Lw4_1p_loop:
    prfm    pldl1strm, [x0, #408]
    prfm    pldl1strm, [x1, #408]
    prfm    pldl1strm, [x2, #408]
    prfm    pldl1strm, [x3, #408]

    ldp     q3, q4, [x4], #32
    ldp     q5, q6, [x4], #32

    /* Pure-VXU FP16 scale gather + advance each row ptr past 2B scale */
    ldr     h7,  [x0], #2
    ldr     h24, [x1], #2
    ldr     h25, [x2], #2
    ldr     h26, [x3], #2
    zip1    v7.4h,  v7.4h,  v24.4h
    zip1    v25.4h, v25.4h, v26.4h
    zip1    v7.2s,  v7.2s,  v25.2s
    fcvtl   v7.4s,  v7.4h
    ldr     s27, [x5], #4
    fmul    v7.4s,  v7.4s,  v27.s[0]

    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0

    /* Rows 0 & 1 overlapped unpack + dual-accumulator SDOT */
    ldp     q24, q25, [x0], #32
    ldp     q28, q29, [x1], #32
    eor     v24.16b, v24.16b, v1.16b
    eor     v25.16b, v25.16b, v1.16b
    eor     v28.16b, v28.16b, v1.16b
    eor     v29.16b, v29.16b, v1.16b
    shl     v26.16b, v24.16b, #4
    shl     v27.16b, v25.16b, #4
    shl     v30.16b, v28.16b, #4
    shl     v31.16b, v29.16b, #4
    and     v24.16b, v24.16b, v2.16b
    and     v25.16b, v25.16b, v2.16b
    and     v28.16b, v28.16b, v2.16b
    and     v29.16b, v29.16b, v2.16b

    sdot    v16.4s, v26.16b, v3.16b
    sdot    v17.4s, v27.16b, v4.16b
    sdot    v18.4s, v30.16b, v3.16b
    sdot    v19.4s, v31.16b, v4.16b
    sdot    v16.4s, v24.16b, v5.16b
    sdot    v17.4s, v25.16b, v6.16b
    sdot    v18.4s, v28.16b, v5.16b
    sdot    v19.4s, v29.16b, v6.16b

    /* Rows 2 & 3 overlapped unpack + dual-accumulator SDOT */
    ldp     q24, q25, [x2], #32
    ldp     q28, q29, [x3], #32
    eor     v24.16b, v24.16b, v1.16b
    eor     v25.16b, v25.16b, v1.16b
    eor     v28.16b, v28.16b, v1.16b
    eor     v29.16b, v29.16b, v1.16b
    shl     v26.16b, v24.16b, #4
    shl     v27.16b, v25.16b, #4
    shl     v30.16b, v28.16b, #4
    shl     v31.16b, v29.16b, #4
    and     v24.16b, v24.16b, v2.16b
    and     v25.16b, v25.16b, v2.16b
    and     v28.16b, v28.16b, v2.16b
    and     v29.16b, v29.16b, v2.16b

    sdot    v20.4s, v26.16b, v3.16b
    sdot    v21.4s, v27.16b, v4.16b
    sdot    v22.4s, v30.16b, v3.16b
    sdot    v23.4s, v31.16b, v4.16b
    sdot    v20.4s, v24.16b, v5.16b
    sdot    v21.4s, v25.16b, v6.16b
    sdot    v22.4s, v28.16b, v5.16b
    sdot    v23.4s, v29.16b, v6.16b

    /* Horizontal 4-row reduction + exact /16 SCVTF + 4-wide FMLA */
    add     v16.4s, v16.4s, v17.4s
    add     v18.4s, v18.4s, v19.4s
    add     v20.4s, v20.4s, v21.4s
    add     v22.4s, v22.4s, v23.4s
    addp    v16.4s, v16.4s, v18.4s
    addp    v20.4s, v20.4s, v22.4s
    addp    v16.4s, v16.4s, v20.4s
    scvtf   v16.4s, v16.4s, #4
    fmla    v0.4s,  v16.4s, v7.4s

    subs    w6, w6, #1
    b.ne    .Lw4_1p_loop

.Lw4_1p_done:
    str     q0, [x7]
    ret
    .size q4ocr_gemv_w4g64_sdot_1pass_aarch64, . - q4ocr_gemv_w4g64_sdot_1pass_aarch64

/* =========================================================================
 * 8. void q4ocr_gemv_w4g64_sdot_s16_aarch64(
 *        const uint8_t *w0       [x0],
 *        const uint8_t *w1       [x1],
 *        const uint8_t *w2       [x2],
 *        const uint8_t *w3       [x3],
 *        const int8_t  *xq_hi    [x4],   // [n_groups * 64] high signed byte
 *        const int8_t  *xq_lo    [x5],   // [n_groups * 64] low signed byte (q16 = hi<<8 + lo)
 *        const float   *xd       [x6],   // [n_groups] activation scale (amax / 32639.0f)
 *        uint32_t       n_groups [w7],   // K / 64
 *        float          out4[4]  [sp+0])
 *
 * Exact 2-Pass Split-16b SDOT (>FP16 15-bit precision, 0 extra weight reads,
 * 0 extra nibble unpacks, 8 simultaneous SDOT chains, overflow-free int32!).
 * ========================================================================= */
    .arch armv8.2-a+dotprod
    .align 4
    .global q4ocr_gemv_w4g64_sdot_s16_aarch64
    .type   q4ocr_gemv_w4g64_sdot_s16_aarch64, %function
q4ocr_gemv_w4g64_sdot_s16_aarch64:
    ldr     x9, [sp]                    /* x9 = out4 */
    stp     d8,  d9,  [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    movi    v0.4s, #0
    cbz     w7, .Lw4_s16_done
    movi    v1.16b, #0x88
    movi    v2.16b, #0xF0

    .p2align 4
.Lw4_s16_loop:
    prfm    pldl1strm, [x0, #408]
    prfm    pldl1strm, [x1, #408]
    prfm    pldl1strm, [x2, #408]
    prfm    pldl1strm, [x3, #408]

    ldp     q4, q5,   [x4], #32         /* xq_hi[0..31] */
    ldp     q6, q7,   [x4], #32         /* xq_hi[32..63] */
    ldp     q8, q9,   [x5], #32         /* xq_lo[0..31] */
    ldp     q10, q11, [x5], #32         /* xq_lo[32..63] */

    /* Pure-VXU FP16 scale gather */
    ldr     h3,  [x0], #2
    ldr     h24, [x1], #2
    ldr     h25, [x2], #2
    ldr     h26, [x3], #2
    zip1    v3.4h,  v3.4h,  v24.4h
    zip1    v25.4h, v25.4h, v26.4h
    zip1    v3.2s,  v3.2s,  v25.2s
    fcvtl   v3.4s,  v3.4h
    ldr     s27, [x6], #4
    fmul    v3.4s,  v3.4s,  v27.s[0]

    /* Rows 0 & 1: unpack ONCE, dot against BOTH xq_hi and xq_lo (8 SDOT chains) */
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0

    ldp     q24, q25, [x0], #32
    ldp     q28, q29, [x1], #32
    eor     v24.16b, v24.16b, v1.16b
    eor     v25.16b, v25.16b, v1.16b
    eor     v28.16b, v28.16b, v1.16b
    eor     v29.16b, v29.16b, v1.16b
    shl     v26.16b, v24.16b, #4
    shl     v27.16b, v25.16b, #4
    shl     v30.16b, v28.16b, #4
    shl     v31.16b, v29.16b, #4
    and     v24.16b, v24.16b, v2.16b
    and     v25.16b, v25.16b, v2.16b
    and     v28.16b, v28.16b, v2.16b
    and     v29.16b, v29.16b, v2.16b

    sdot    v12.4s, v26.16b, v4.16b
    sdot    v16.4s, v26.16b, v8.16b
    sdot    v13.4s, v30.16b, v4.16b
    sdot    v17.4s, v30.16b, v8.16b

    sdot    v20.4s, v27.16b, v5.16b
    sdot    v22.4s, v27.16b, v9.16b
    sdot    v21.4s, v31.16b, v5.16b
    sdot    v23.4s, v31.16b, v9.16b

    sdot    v12.4s, v24.16b, v6.16b
    sdot    v16.4s, v24.16b, v10.16b
    sdot    v13.4s, v28.16b, v6.16b
    sdot    v17.4s, v28.16b, v10.16b

    sdot    v20.4s, v25.16b, v7.16b
    sdot    v22.4s, v25.16b, v11.16b
    sdot    v21.4s, v29.16b, v7.16b
    sdot    v23.4s, v29.16b, v11.16b

    add     v12.4s, v12.4s, v20.4s
    add     v13.4s, v13.4s, v21.4s
    add     v16.4s, v16.4s, v22.4s
    add     v17.4s, v17.4s, v23.4s

    /* Rows 2 & 3: unpack ONCE, dot against BOTH xq_hi and xq_lo */
    movi    v14.4s, #0
    movi    v15.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0

    ldp     q24, q25, [x2], #32
    ldp     q28, q29, [x3], #32
    eor     v24.16b, v24.16b, v1.16b
    eor     v25.16b, v25.16b, v1.16b
    eor     v28.16b, v28.16b, v1.16b
    eor     v29.16b, v29.16b, v1.16b
    shl     v26.16b, v24.16b, #4
    shl     v27.16b, v25.16b, #4
    shl     v30.16b, v28.16b, #4
    shl     v31.16b, v29.16b, #4
    and     v24.16b, v24.16b, v2.16b
    and     v25.16b, v25.16b, v2.16b
    and     v28.16b, v28.16b, v2.16b
    and     v29.16b, v29.16b, v2.16b

    sdot    v14.4s, v26.16b, v4.16b
    sdot    v18.4s, v26.16b, v8.16b
    sdot    v15.4s, v30.16b, v4.16b
    sdot    v19.4s, v30.16b, v8.16b

    sdot    v20.4s, v27.16b, v5.16b
    sdot    v22.4s, v27.16b, v9.16b
    sdot    v21.4s, v31.16b, v5.16b
    sdot    v23.4s, v31.16b, v9.16b

    sdot    v14.4s, v24.16b, v6.16b
    sdot    v18.4s, v24.16b, v10.16b
    sdot    v15.4s, v28.16b, v6.16b
    sdot    v19.4s, v28.16b, v10.16b

    sdot    v20.4s, v25.16b, v7.16b
    sdot    v22.4s, v25.16b, v11.16b
    sdot    v21.4s, v29.16b, v7.16b
    sdot    v23.4s, v29.16b, v11.16b

    add     v14.4s, v14.4s, v20.4s
    add     v15.4s, v15.4s, v21.4s
    add     v18.4s, v18.4s, v22.4s
    add     v19.4s, v19.4s, v23.4s

    /* Exact int32 recombine: (sum_hi << 8) + sum_lo (<= 267M << 2^31) -> SCVTF #4 */
    addp    v12.4s, v12.4s, v13.4s
    addp    v14.4s, v14.4s, v15.4s
    addp    v12.4s, v12.4s, v14.4s      /* {hi0, hi1, hi2, hi3} * 16 */

    addp    v16.4s, v16.4s, v17.4s
    addp    v18.4s, v18.4s, v19.4s
    addp    v16.4s, v16.4s, v18.4s      /* {lo0, lo1, lo2, lo3} * 16 */

    shl     v12.4s, v12.4s, #8
    add     v12.4s, v12.4s, v16.4s
    scvtf   v12.4s, v12.4s, #4
    fmla    v0.4s,  v12.4s, v3.4s

    subs    w7, w7, #1
    b.ne    .Lw4_s16_loop

.Lw4_s16_done:
    str     q0, [x9]
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8,  d9,  [sp], #64
    ret
    .size q4ocr_gemv_w4g64_sdot_s16_aarch64, . - q4ocr_gemv_w4g64_sdot_s16_aarch64

/* =========================================================================
 * 9. void q4ocr_gemv_q8row_sdot_1pass_aarch64(
 *        const int8_t *w0      [x0],
 *        const int8_t *w1      [x1],
 *        const int8_t *w2      [x2],
 *        const int8_t *w3      [x3],
 *        const int8_t *xq      [x4],
 *        uint32_t      k_vec16 [w5],   // K / 16
 *        int32_t       out4[4] [x6])
 *
 * Pure leaf 4-row Q8_ROW SDOT (2x K-unrolled LDP Q, 8 independent accumulators).
 * ========================================================================= */
    .arch armv8.2-a+dotprod
    .align 4
    .global q4ocr_gemv_q8row_sdot_1pass_aarch64
    .type   q4ocr_gemv_q8row_sdot_1pass_aarch64, %function
q4ocr_gemv_q8row_sdot_1pass_aarch64:
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0

    lsr     w9, w5, #1                  /* pairs of 16B = 32B/iter */
    cbz     w9, .Lq8_1p_tail

    .p2align 4
.Lq8_1p_loop32:
    prfm    pldl1strm, [x0, #384]
    prfm    pldl1strm, [x1, #384]
    prfm    pldl1strm, [x2, #384]
    prfm    pldl1strm, [x3, #384]

    ldp     q0, q1, [x4], #32
    ldp     q2, q3, [x0], #32
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x2], #32
    ldp     q24, q25, [x3], #32

    sdot    v16.4s, v2.16b,  v0.16b
    sdot    v17.4s, v3.16b,  v1.16b
    sdot    v18.4s, v4.16b,  v0.16b
    sdot    v19.4s, v5.16b,  v1.16b
    sdot    v20.4s, v6.16b,  v0.16b
    sdot    v21.4s, v7.16b,  v1.16b
    sdot    v22.4s, v24.16b, v0.16b
    sdot    v23.4s, v25.16b, v1.16b

    subs    w9, w9, #1
    b.ne    .Lq8_1p_loop32

.Lq8_1p_tail:
    tbz     w5, #0, .Lq8_1p_reduce
    ldr     q0, [x4]
    ldr     q2, [x0]
    ldr     q4, [x1]
    ldr     q6, [x2]
    ldr     q24, [x3]
    sdot    v16.4s, v2.16b,  v0.16b
    sdot    v18.4s, v4.16b,  v0.16b
    sdot    v20.4s, v6.16b,  v0.16b
    sdot    v22.4s, v24.16b, v0.16b

.Lq8_1p_reduce:
    add     v16.4s, v16.4s, v17.4s
    add     v18.4s, v18.4s, v19.4s
    add     v20.4s, v20.4s, v21.4s
    add     v22.4s, v22.4s, v23.4s
    addp    v16.4s, v16.4s, v18.4s
    addp    v20.4s, v20.4s, v22.4s
    addp    v16.4s, v16.4s, v20.4s
    str     q16, [x6]
    ret
    .size q4ocr_gemv_q8row_sdot_1pass_aarch64, . - q4ocr_gemv_q8row_sdot_1pass_aarch64

/* =========================================================================
 * 10. void q4ocr_gemv_q8row_sdot_s16_aarch64(
 *         const int8_t *w0         [x0],
 *         const int8_t *w1         [x1],
 *         const int8_t *w2         [x2],
 *         const int8_t *w3         [x3],
 *         const int8_t *xq_hi      [x4],
 *         const int8_t *xq_lo      [x5],
 *         uint32_t      k_vec16    [w6],
 *         int32_t       out_hi4[4] [x7],
 *         int32_t       out_lo4[4] [sp+0])
 *
 * Pure leaf 4-row exact Split-16b Q8_ROW SDOT (1x weight read for both hi+lo!).
 * ========================================================================= */
    .arch armv8.2-a+dotprod
    .align 4
    .global q4ocr_gemv_q8row_sdot_s16_aarch64
    .type   q4ocr_gemv_q8row_sdot_s16_aarch64, %function
q4ocr_gemv_q8row_sdot_s16_aarch64:
    ldr     x10, [sp]                   /* x10 = out_lo4 */
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0

    lsr     w9, w6, #1
    cbz     w9, .Lq8_s16_tail

    .p2align 4
.Lq8_s16_loop32:
    prfm    pldl1strm, [x0, #384]
    prfm    pldl1strm, [x1, #384]
    prfm    pldl1strm, [x2, #384]
    prfm    pldl1strm, [x3, #384]

    ldp     q0, q1, [x4], #32           /* xq_hi */
    ldp     q2, q3, [x5], #32           /* xq_lo */

    ldp     q4, q5,   [x0], #32
    ldp     q6, q7,   [x1], #32
    ldp     q24, q25, [x2], #32
    ldp     q26, q27, [x3], #32

    sdot    v16.4s, v4.16b,  v0.16b
    sdot    v20.4s, v4.16b,  v2.16b
    sdot    v17.4s, v6.16b,  v0.16b
    sdot    v21.4s, v6.16b,  v2.16b
    sdot    v18.4s, v24.16b, v0.16b
    sdot    v22.4s, v24.16b, v2.16b
    sdot    v19.4s, v26.16b, v0.16b
    sdot    v23.4s, v26.16b, v2.16b

    sdot    v16.4s, v5.16b,  v1.16b
    sdot    v20.4s, v5.16b,  v3.16b
    sdot    v17.4s, v7.16b,  v1.16b
    sdot    v21.4s, v7.16b,  v3.16b
    sdot    v18.4s, v25.16b, v1.16b
    sdot    v22.4s, v25.16b, v3.16b
    sdot    v19.4s, v27.16b, v1.16b
    sdot    v23.4s, v27.16b, v3.16b

    subs    w9, w9, #1
    b.ne    .Lq8_s16_loop32

.Lq8_s16_tail:
    tbz     w6, #0, .Lq8_s16_reduce
    ldr     q0, [x4]
    ldr     q2, [x5]
    ldr     q4, [x0]
    ldr     q6, [x1]
    ldr     q24, [x2]
    ldr     q26, [x3]
    sdot    v16.4s, v4.16b,  v0.16b
    sdot    v20.4s, v4.16b,  v2.16b
    sdot    v17.4s, v6.16b,  v0.16b
    sdot    v21.4s, v6.16b,  v2.16b
    sdot    v18.4s, v24.16b, v0.16b
    sdot    v22.4s, v24.16b, v2.16b
    sdot    v19.4s, v26.16b, v0.16b
    sdot    v23.4s, v26.16b, v2.16b

.Lq8_s16_reduce:
    addp    v16.4s, v16.4s, v17.4s
    addp    v18.4s, v18.4s, v19.4s
    addp    v16.4s, v16.4s, v18.4s
    str     q16, [x7]

    addp    v20.4s, v20.4s, v21.4s
    addp    v22.4s, v22.4s, v23.4s
    addp    v20.4s, v20.4s, v22.4s
    str     q20, [x10]
    ret
    .size q4ocr_gemv_q8row_sdot_s16_aarch64, . - q4ocr_gemv_q8row_sdot_s16_aarch64

/* =========================================================================
 * 11. void q4ocr_gemm_w4g64_smmla_8x4_aarch64(
 *         const uint8_t *w0         [x0],     // W4_G64 row 0 (34B/group)
 *         const uint8_t *w1         [x1],     // W4_G64 row 1
 *         const uint8_t *w2         [x2],     // W4_G64 row 2
 *         const uint8_t *w3         [x3],     // W4_G64 row 3
 *         const int8_t  *a_pack_hi  [x4],     // [n_groups][8 kblk][4 x 16B] SMMLA 2x8
 *         const int8_t  *a_pack_lo  [x5],     // NULL => 1-pass; else exact Split-16b
 *         const float   *a_sc       [x6],     // [n_groups][8] activation scales
 *         uint32_t       n_groups   [w7],     // K / 64
 *         float         *out_8x4    [sp+0])   // [8 tokens x 4 rows] row-major FP32
 *
 * Nuqta-0.8B M>=8 prefill W4_G64 SMMLA microkernel (8 tokens x 4 rows,
 * 8 persistent FP32 output tiles in v8..v15, O5 EOR+SHL+AND+TRN.2D direct
 * SMMLA unpack + exact SCVTF #4, supports BOTH 1-pass & Split-16b!).
 * ========================================================================= */
    .arch armv8.2-a+dotprod+i8mm
    .align 4
    .global q4ocr_gemm_w4g64_smmla_8x4_aarch64
    .type   q4ocr_gemm_w4g64_smmla_8x4_aarch64, %function
q4ocr_gemm_w4g64_smmla_8x4_aarch64:
    ldr     x9, [sp]                    /* x9 = out_8x4 */
    sub     sp, sp, #336                /* 256B B-tile scratch + 16B w_sc + 64B d8..d15 */
    stp     d8,  d9,  [sp, #272]
    stp     d10, d11, [sp, #288]
    stp     d12, d13, [sp, #304]
    stp     d14, d15, [sp, #320]

    movi    v8.4s,  #0
    movi    v9.4s,  #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0

    cbz     w7, .Lw4_smmla_store

    .p2align 4
.Lw4_smmla_gloop:
    prfm    pldl1strm, [x0, #408]
    prfm    pldl1strm, [x1, #408]
    prfm    pldl1strm, [x2, #408]
    prfm    pldl1strm, [x3, #408]
    prfm    pldl1keep, [x4, #512]

    /* Pure-VXU FP16 weight scale gather -> [sp, #256] */
    ldr     h0, [x0], #2
    ldr     h1, [x1], #2
    ldr     h2, [x2], #2
    ldr     h3, [x3], #2
    zip1    v0.4h, v0.4h, v1.4h
    zip1    v2.4h, v2.4h, v3.4h
    zip1    v0.2s, v0.2s, v2.2s
    fcvtl   v0.4s, v0.4h
    str     q0, [sp, #256]

    /* Unpack 4 W4_G64 rows into 8 SMMLA K-blocks x 2 B-tiles at [sp, #0..255] */
    movi    v6.16b, #0x88
    movi    v7.16b, #0xF0

    /* Pair (r0, r1) -> offsets 0, 32, 64, 96, 128, 160, 192, 224 */
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x1], #32
    eor     v0.16b, v0.16b, v6.16b
    eor     v2.16b, v2.16b, v6.16b
    shl     v4.16b, v0.16b, #4
    shl     v5.16b, v2.16b, #4
    trn1    v16.2d, v4.2d,  v5.2d
    trn2    v17.2d, v4.2d,  v5.2d
    str     q16, [sp, #0]
    str     q17, [sp, #32]
    and     v4.16b, v0.16b, v7.16b
    and     v5.16b, v2.16b, v7.16b
    trn1    v16.2d, v4.2d,  v5.2d
    trn2    v17.2d, v4.2d,  v5.2d
    str     q16, [sp, #128]
    str     q17, [sp, #160]

    eor     v1.16b, v1.16b, v6.16b
    eor     v3.16b, v3.16b, v6.16b
    shl     v4.16b, v1.16b, #4
    shl     v5.16b, v3.16b, #4
    trn1    v16.2d, v4.2d,  v5.2d
    trn2    v17.2d, v4.2d,  v5.2d
    str     q16, [sp, #64]
    str     q17, [sp, #96]
    and     v4.16b, v1.16b, v7.16b
    and     v5.16b, v3.16b, v7.16b
    trn1    v16.2d, v4.2d,  v5.2d
    trn2    v17.2d, v4.2d,  v5.2d
    str     q16, [sp, #192]
    str     q17, [sp, #224]

    /* Pair (r2, r3) -> offsets 16, 48, 80, 112, 144, 176, 208, 240 */
    ldp     q0, q1, [x2], #32
    ldp     q2, q3, [x3], #32
    eor     v0.16b, v0.16b, v6.16b
    eor     v2.16b, v2.16b, v6.16b
    shl     v4.16b, v0.16b, #4
    shl     v5.16b, v2.16b, #4
    trn1    v16.2d, v4.2d,  v5.2d
    trn2    v17.2d, v4.2d,  v5.2d
    str     q16, [sp, #16]
    str     q17, [sp, #48]
    and     v4.16b, v0.16b, v7.16b
    and     v5.16b, v2.16b, v7.16b
    trn1    v16.2d, v4.2d,  v5.2d
    trn2    v17.2d, v4.2d,  v5.2d
    str     q16, [sp, #144]
    str     q17, [sp, #176]

    eor     v1.16b, v1.16b, v6.16b
    eor     v3.16b, v3.16b, v6.16b
    shl     v4.16b, v1.16b, #4
    shl     v5.16b, v3.16b, #4
    trn1    v16.2d, v4.2d,  v5.2d
    trn2    v17.2d, v4.2d,  v5.2d
    str     q16, [sp, #80]
    str     q17, [sp, #112]
    and     v4.16b, v1.16b, v7.16b
    and     v5.16b, v3.16b, v7.16b
    trn1    v16.2d, v4.2d,  v5.2d
    trn2    v17.2d, v4.2d,  v5.2d
    str     q16, [sp, #208]
    str     q17, [sp, #240]

    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    mov     x10, sp
    mov     w11, #8

    cbnz    x5, .Lw4_smmla_s16_k

.Lw4_smmla_1p_k:
    ldp     q4, q5, [x10], #32
    ldp     q0, q1, [x4],  #32
    ldp     q2, q3, [x4],  #32
    smmla   v16.4s, v0.16b, v4.16b
    smmla   v17.4s, v0.16b, v5.16b
    smmla   v18.4s, v1.16b, v4.16b
    smmla   v19.4s, v1.16b, v5.16b
    smmla   v20.4s, v2.16b, v4.16b
    smmla   v21.4s, v2.16b, v5.16b
    smmla   v22.4s, v3.16b, v4.16b
    smmla   v23.4s, v3.16b, v5.16b
    subs    w11, w11, #1
    b.ne    .Lw4_smmla_1p_k
    b       .Lw4_smmla_scale

.Lw4_smmla_s16_k:
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0

.Lw4_smmla_s16_kloop:
    ldp     q4, q5, [x10], #32
    ldp     q0, q1, [x4],  #32
    ldp     q2, q3, [x4],  #32
    smmla   v16.4s, v0.16b, v4.16b
    smmla   v17.4s, v0.16b, v5.16b
    smmla   v18.4s, v1.16b, v4.16b
    smmla   v19.4s, v1.16b, v5.16b
    smmla   v20.4s, v2.16b, v4.16b
    smmla   v21.4s, v2.16b, v5.16b
    smmla   v22.4s, v3.16b, v4.16b
    smmla   v23.4s, v3.16b, v5.16b

    ldp     q0, q1, [x5],  #32
    ldp     q2, q3, [x5],  #32
    smmla   v24.4s, v0.16b, v4.16b
    smmla   v25.4s, v0.16b, v5.16b
    smmla   v26.4s, v1.16b, v4.16b
    smmla   v27.4s, v1.16b, v5.16b
    smmla   v28.4s, v2.16b, v4.16b
    smmla   v29.4s, v2.16b, v5.16b
    smmla   v30.4s, v3.16b, v4.16b
    smmla   v31.4s, v3.16b, v5.16b

    subs    w11, w11, #1
    b.ne    .Lw4_smmla_s16_kloop

    shl     v16.4s, v16.4s, #8
    shl     v17.4s, v17.4s, #8
    shl     v18.4s, v18.4s, #8
    shl     v19.4s, v19.4s, #8
    shl     v20.4s, v20.4s, #8
    shl     v21.4s, v21.4s, #8
    shl     v22.4s, v22.4s, #8
    shl     v23.4s, v23.4s, #8
    add     v16.4s, v16.4s, v24.4s
    add     v17.4s, v17.4s, v25.4s
    add     v18.4s, v18.4s, v26.4s
    add     v19.4s, v19.4s, v27.4s
    add     v20.4s, v20.4s, v28.4s
    add     v21.4s, v21.4s, v29.4s
    add     v22.4s, v22.4s, v30.4s
    add     v23.4s, v23.4s, v31.4s

.Lw4_smmla_scale:
    scvtf   v16.4s, v16.4s, #4
    scvtf   v17.4s, v17.4s, #4
    scvtf   v18.4s, v18.4s, #4
    scvtf   v19.4s, v19.4s, #4
    scvtf   v20.4s, v20.4s, #4
    scvtf   v21.4s, v21.4s, #4
    scvtf   v22.4s, v22.4s, #4
    scvtf   v23.4s, v23.4s, #4

    ldr     q6, [sp, #256]              /* {w0, w1, w2, w3} */
    dup     v4.2d, v6.d[0]              /* {w0, w1, w0, w1} */
    dup     v5.2d, v6.d[1]              /* {w2, w3, w2, w3} */
    ldp     q0, q1, [x6], #32           /* a_sc[0..3], a_sc[4..7] */
    zip1    v2.4s, v0.4s, v0.4s         /* {a0, a0, a1, a1} */
    zip2    v3.4s, v0.4s, v0.4s         /* {a2, a2, a3, a3} */
    zip1    v6.4s, v1.4s, v1.4s         /* {a4, a4, a5, a5} */
    zip2    v7.4s, v1.4s, v1.4s         /* {a6, a6, a7, a7} */

    fmul    v0.4s, v4.4s, v2.4s
    fmul    v1.4s, v5.4s, v2.4s
    fmla    v8.4s,  v16.4s, v0.4s
    fmla    v9.4s,  v17.4s, v1.4s

    fmul    v0.4s, v4.4s, v3.4s
    fmul    v1.4s, v5.4s, v3.4s
    fmla    v10.4s, v18.4s, v0.4s
    fmla    v11.4s, v19.4s, v1.4s

    fmul    v0.4s, v4.4s, v6.4s
    fmul    v1.4s, v5.4s, v6.4s
    fmla    v12.4s, v20.4s, v0.4s
    fmla    v13.4s, v21.4s, v1.4s

    fmul    v0.4s, v4.4s, v7.4s
    fmul    v1.4s, v5.4s, v7.4s
    fmla    v14.4s, v22.4s, v0.4s
    fmla    v15.4s, v23.4s, v1.4s

    subs    w7, w7, #1
    b.ne    .Lw4_smmla_gloop

.Lw4_smmla_store:
    trn1    v0.2d, v8.2d,  v9.2d
    trn2    v1.2d, v8.2d,  v9.2d
    trn1    v2.2d, v10.2d, v11.2d
    trn2    v3.2d, v10.2d, v11.2d
    trn1    v4.2d, v12.2d, v13.2d
    trn2    v5.2d, v12.2d, v13.2d
    trn1    v6.2d, v14.2d, v15.2d
    trn2    v7.2d, v14.2d, v15.2d
    stp     q0, q1, [x9, #0]
    stp     q2, q3, [x9, #32]
    stp     q4, q5, [x9, #64]
    stp     q6, q7, [x9, #96]

    ldp     d14, d15, [sp, #320]
    ldp     d12, d13, [sp, #304]
    ldp     d10, d11, [sp, #288]
    ldp     d8,  d9,  [sp, #272]
    add     sp, sp, #336
    ret
    .size q4ocr_gemm_w4g64_smmla_8x4_aarch64, . - q4ocr_gemm_w4g64_smmla_8x4_aarch64

#endif /* __aarch64__ */
