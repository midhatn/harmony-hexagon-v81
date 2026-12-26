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

#endif /* __aarch64__ */
