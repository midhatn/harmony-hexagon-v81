/*
 * hvx_fitq2_v81.h — Production bare-metal Hexagon v81/v79/v85 HVX VLIW kernels
 * for Harmony V7 FITQ 2.0.0 Barbell codecs (fq1p5, fq3, fq4), fused in-kernel
 * block-128 dynamic A8 accumulation, direct 128B-aligned FP32 s_row epilogues,
 * and software-pipelined single-pass block-128 A8 quantization.
 *
 * Clean-room Apache-2.0 implementation derived from the normative FITQ 2.0.0
 * format specification by Morrowmake (https://github.com/Morrowmake/fitq,
 * Apache-2.0 / CC-BY-4.0).
 *
 * Harmony FTQ2 TILE32 layout (32 vertically stacked 16x16 tiles = 512 output
 * rows x 16 input cols per k-tile), stored transposed as uint32_t words[W][32]
 * with 128-byte alignment per word:
 *   - fq1p5 (1.50 bpw, V=8, Q2,    kS_c=12, f=0): W = 12 -> 1,536 B / k-tile
 *   - fq3   (3.00 bpw, V=4, Q2+1f, kS_c=8,  f=1): W = 24 -> 3,072 B / k-tile
 *   - fq4   (4.00 bpw, V=4, Q3+2f, kS_c=8,  f=2): W = 32 -> 4,096 B / k-tile
 *
 * Whole-token output layout per token: acc_out[r * 32 + lane] (512 int32_t,
 * 128B aligned), corresponding to canonical output row (lane * 16 + r).
 * Fused block-128 output layout per token: y_swz[r * 32 + lane] (512 floats,
 * 128B aligned), finalized by q4_hvx_fitq2_blk128_finish_f32_512_v81().
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef Q4_HVX_FITQ2_V81_H
#define Q4_HVX_FITQ2_V81_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Normative FITQ 2.0.0 Barbell Geometry & Mathematical Constants
 * ========================================================================= */
#define Q4_FITQ2_FQ1P5_TILE_BYTES   48u    /* 12 u32 words / 16x16 tile */
#define Q4_FITQ2_FQ2_TILE_BYTES     64u    /* 16 u32 words / 16x16 tile */
#define Q4_FITQ2_FQ2P5_TILE_BYTES   80u    /* 20 u32 words / 16x16 tile */
#define Q4_FITQ2_FQ3_TILE_BYTES     96u    /* 24 u32 words / 16x16 tile */
#define Q4_FITQ2_FQ3P5_TILE_BYTES   112u   /* 28 u32 words / 16x16 tile */
#define Q4_FITQ2_FQ4_TILE_BYTES     128u   /* 32 u32 words / 16x16 tile */
#define Q4_FITQ2_FQ4P5_TILE_BYTES   144u   /* 36 u32 words / 16x16 tile */
#define Q4_FITQ2_FQ5_TILE_BYTES     160u   /* 40 u32 words / 16x16 tile */
#define Q4_FITQ2_FQ5P5_TILE_BYTES   176u   /* 44 u32 words / 16x16 tile */
#define Q4_FITQ2_FQ6_TILE_BYTES     192u   /* 48 u32 words / 16x16 tile */

#define Q4_FITQ2_FQ1P5_KTILE_BYTES  1536u  /* 12 u32[32] HVX vectors */
#define Q4_FITQ2_FQ2_KTILE_BYTES    2048u  /* 16 coarse u32[32] */
#define Q4_FITQ2_FQ2P5_KTILE_BYTES  2560u  /* 20 coarse u32[32] */
#define Q4_FITQ2_FQ3_KTILE_BYTES    3072u  /* 16 coarse + 8 fine u32[32] */
#define Q4_FITQ2_FQ3P5_KTILE_BYTES  3584u  /* 12 coarse + 16 fine u32[32] */
#define Q4_FITQ2_FQ4_KTILE_BYTES    4096u  /* 16 coarse + 16 fine u32[32] */
#define Q4_FITQ2_FQ4P5_KTILE_BYTES  4608u  /* 20 coarse + 16 fine u32[32] */
#define Q4_FITQ2_FQ5_KTILE_BYTES    5120u  /* 16 coarse + 24 fine u32[32] */
#define Q4_FITQ2_FQ5P5_KTILE_BYTES  5632u  /* 12 coarse + 32 fine u32[32] */
#define Q4_FITQ2_FQ6_KTILE_BYTES    6144u  /* 16 coarse + 32 fine u32[32] */

#define Q4_FITQ2_TILE32_ROWS        512u   /* 32 vertical 16x16 tiles */
#define Q4_FITQ2_TILE32_KSTEP       16u    /* 16 input cols / k-tile */
#define Q4_FITQ2_BLK128_KTILES      8u     /* 8 k-tiles = 128 cols = 1 HVX vec */
#define Q4_FITQ2_BLK128_ELEMS       128u

#define Q4_FITQ2_FQ1P5_CENTRE_F32   15.0f  /* exact binary32 (c256 = 3840) */
#define Q4_FITQ2_FQ2_CENTRE_F32     22.5f  /* exact binary32 (c256 = 5760) */
#define Q4_FITQ2_FQ2P5_CENTRE_F32   22.5f  /* exact binary32 (c256 = 5760) */
#define Q4_FITQ2_FQ3_CENTRE_F32     19.0f  /* exact binary32 (c256 = 4864) */
#define Q4_FITQ2_FQ3P5_CENTRE_F32   21.0f  /* exact binary32 (c256 = 5376) */
#define Q4_FITQ2_FQ4_CENTRE_F32     28.5f  /* exact binary32 (c256 = 7296) */
#define Q4_FITQ2_FQ4P5_CENTRE_F32   28.5f  /* exact binary32 (c256 = 7296) */
#define Q4_FITQ2_FQ5_CENTRE_F32     114.5f /* exact binary32 (c256 = 29312) */
#define Q4_FITQ2_FQ5P5_CENTRE_F32   97.5f  /* exact binary32 (c256 = 24960) */
#define Q4_FITQ2_FQ6_CENTRE_F32     120.0f /* exact binary32 (c256 = 30720) */

#define Q4_FITQ2_FQ1P5_C256         3840
#define Q4_FITQ2_FQ2_C256           5760
#define Q4_FITQ2_FQ2P5_C256         5760
#define Q4_FITQ2_FQ3_C256           4864
#define Q4_FITQ2_FQ3P5_C256         5376
#define Q4_FITQ2_FQ4_C256           7296
#define Q4_FITQ2_FQ4P5_C256         7296
#define Q4_FITQ2_FQ5_C256           29312
#define Q4_FITQ2_FQ5P5_C256         24960
#define Q4_FITQ2_FQ6_C256           30720

#define Q4_FITQ2_UNIT_FQ1P5_U32     0x3E19EED5u
#define Q4_FITQ2_UNIT_FQ2_U32       0x3E004030u
#define Q4_FITQ2_UNIT_FQ2P5_U32     0x3E05617Au
#define Q4_FITQ2_UNIT_FQ3_U32       0x3E18A01Cu
#define Q4_FITQ2_UNIT_FQ3P5_U32     0x3E14F4B8u
#define Q4_FITQ2_UNIT_FQ4_U32       0x3DF62ACFu
#define Q4_FITQ2_UNIT_FQ4P5_U32     0x3DFCE181u
#define Q4_FITQ2_UNIT_FQ5_U32       0x3D073D59u
#define Q4_FITQ2_UNIT_FQ5P5_U32     0x3D1DDC2Bu
#define Q4_FITQ2_UNIT_FQ6_U32       0x3D116618u

/* =========================================================================
 * Batch Descriptor for Fused Block-128 Multi-Token Kernels (k=2, 4)
 * Passing a pointer keeps all Hexagon ABI arguments in r0..r4 (zero stack args)
 * and zero inner/outer stack spills.
 * ========================================================================= */
typedef struct q4_fitq2_blk128_batch_s {
    const float   *s_a_blk;    /* @0:  [k][blk_stride] block-128 scales (float) */
    const int32_t *sum_a_blk;  /* @4:  [k][blk_stride] block-128 sums (NULL => skip centre) */
    int32_t       *acc_tmp;    /* @8:  128B-aligned L1D workspace: k * 512 int32_t */
    uint32_t       a_stride;   /* @12: byte stride between tokens in a_s8 */
    uint32_t       blk_stride; /* @16: element stride between tokens in s_a_blk/sum_a_blk */
} q4_fitq2_blk128_batch_t;

#ifdef __hexagon__
_Static_assert(offsetof(q4_fitq2_blk128_batch_t, s_a_blk) == 0u,
               "q4_fitq2_blk128_batch_t.s_a_blk offset must be 0 on Hexagon ILP32");
_Static_assert(offsetof(q4_fitq2_blk128_batch_t, sum_a_blk) == 4u,
               "q4_fitq2_blk128_batch_t.sum_a_blk offset must be 4 on Hexagon ILP32");
_Static_assert(offsetof(q4_fitq2_blk128_batch_t, acc_tmp) == 8u,
               "q4_fitq2_blk128_batch_t.acc_tmp offset must be 8 on Hexagon ILP32");
_Static_assert(offsetof(q4_fitq2_blk128_batch_t, a_stride) == 12u,
               "q4_fitq2_blk128_batch_t.a_stride offset must be 12 on Hexagon ILP32");
_Static_assert(offsetof(q4_fitq2_blk128_batch_t, blk_stride) == 16u,
               "q4_fitq2_blk128_batch_t.blk_stride offset must be 16 on Hexagon ILP32");
#endif

/* =========================================================================
 * 1. fq1p5 (1.50 bpw, 48 B/tile, V=8, Q2, kS_c=12) — Full DFlash2 Ladder k=1,2,4,6,8
 *    tiles & acc_out MUST be 128B aligned; a_s8 MUST be 4B aligned.
 * ========================================================================= */
void q4_hvx_fitq2_fq1p5_tile32_k1_v81(const uint32_t *tiles,
                                      const int8_t *a_s8,
                                      int32_t *acc_out,
                                      uint32_t n_ktiles);

void q4_hvx_fitq2_fq1p5_tile32_k2_v81(const uint32_t *tiles,
                                      const int8_t *a_s8_2,
                                      uint32_t a_stride,
                                      int32_t *acc_out_2,
                                      uint32_t n_ktiles);

void q4_hvx_fitq2_fq1p5_tile32_k4_v81(const uint32_t *tiles,
                                      const int8_t *a_s8_4,
                                      uint32_t a_stride,
                                      int32_t *acc_out_4,
                                      uint32_t n_ktiles);

void q4_hvx_fitq2_fq1p5_tile32_k6_v81(const uint32_t *tiles,
                                      const int8_t *a_s8_6,
                                      uint32_t a_stride,
                                      int32_t *acc_out_6,
                                      uint32_t n_ktiles);

void q4_hvx_fitq2_fq1p5_tile32_k8_v81(const uint32_t *tiles,
                                      const int8_t *a_s8_8,
                                      uint32_t a_stride,
                                      int32_t *acc_out_8,
                                      uint32_t n_ktiles);

/* =========================================================================
 * 2. fq3 (3.00 bpw, 96 B/tile, V=4, Q2+1f, kS_c=8, delta=8) — Full Ladder k=1,2,4,6,8
 *    tiles & acc_out MUST be 128B aligned; a_s8 MUST be 4B aligned.
 * ========================================================================= */
void q4_hvx_fitq2_fq3_tile32_k1_v81(const uint32_t *tiles,
                                    const int8_t *a_s8,
                                    int32_t *acc_out,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq3_tile32_k2_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_2,
                                    uint32_t a_stride,
                                    int32_t *acc_out_2,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq3_tile32_k4_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_4,
                                    uint32_t a_stride,
                                    int32_t *acc_out_4,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq3_tile32_k6_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_6,
                                    uint32_t a_stride,
                                    int32_t *acc_out_6,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq3_tile32_k8_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_8,
                                    uint32_t a_stride,
                                    int32_t *acc_out_8,
                                    uint32_t n_ktiles);

/* =========================================================================
 * 3. fq4 (4.00 bpw, 128 B/tile, V=4, Q3+2f, kS_c=8, delta=4) — Zero-Bloat Wrappers
 *    1-packet tail-jump wrappers reusing 0-ULP-identical shipped t4 kernels
 *    (q4_hvx_fitq_t4_tile32_k{1,2,4,6,8}_v81) for use with FP32 s_row epilogue.
 * ========================================================================= */
void q4_hvx_fitq2_fq4_tile32_k1_v81(const uint32_t *tiles,
                                    const int8_t *a_s8,
                                    int32_t *acc_out,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq4_tile32_k2_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_2,
                                    uint32_t a_stride,
                                    int32_t *acc_out_2,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq4_tile32_k4_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_4,
                                    uint32_t a_stride,
                                    int32_t *acc_out_4,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq4_tile32_k6_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_6,
                                    uint32_t a_stride,
                                    int32_t *acc_out_6,
                                    uint32_t n_ktiles);

void q4_hvx_fitq2_fq4_tile32_k8_v81(const uint32_t *tiles,
                                    const int8_t *a_s8_8,
                                    uint32_t a_stride,
                                    int32_t *acc_out_8,
                                    uint32_t n_ktiles);

/* =========================================================================
 * 4. FUSED In-Kernel Block-128 Dynamic A8 GEMV/GEMM (8 k-tiles / block)
 *    Computes swizzled FP32 partial output per token:
 *      y_swz[t, r] = sum_{b=0}^{n_blocks-1} ((float)acc_b[t, r] - centre * sum_a[t, b]) * s_a[t, b]
 *    - k=1: 100% register-resident v16..v31 across 8 k-tiles (0 B acc_tmp,
 *           0 int32 L1D stores/reloads!).
 *    - k=2, 4: kt=0 starts from #0 (0 acc_tmp zeroing/loads) + kt=1..6 +
 *              kt=7 flushes directly from registers into y_swz (0 int32 L1D
 *              round-trips vs whole-token!).
 *    Finalize each token with q4_hvx_fitq2_blk128_finish_f32_512_v81().
 * ========================================================================= */
void q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81(const uint32_t *tiles,
                                             const int8_t *a_s8,
                                             const float *s_a_blk,
                                             const int32_t *sum_a_blk,
                                             float *y_swz_out,
                                             uint32_t n_blocks);

void q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81(const uint32_t *tiles,
                                             const int8_t *a_s8_2,
                                             const q4_fitq2_blk128_batch_t *batch,
                                             float *y_swz_2,
                                             uint32_t n_blocks);

void q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81(const uint32_t *tiles,
                                             const int8_t *a_s8_4,
                                             const q4_fitq2_blk128_batch_t *batch,
                                             float *y_swz_4,
                                             uint32_t n_blocks);

void q4_hvx_fitq2_fq3_tile32_blk128_k1_v81(const uint32_t *tiles,
                                           const int8_t *a_s8,
                                           const float *s_a_blk,
                                           const int32_t *sum_a_blk,
                                           float *y_swz_out,
                                           uint32_t n_blocks);

void q4_hvx_fitq2_fq3_tile32_blk128_k2_v81(const uint32_t *tiles,
                                           const int8_t *a_s8_2,
                                           const q4_fitq2_blk128_batch_t *batch,
                                           float *y_swz_2,
                                           uint32_t n_blocks);

void q4_hvx_fitq2_fq3_tile32_blk128_k4_v81(const uint32_t *tiles,
                                           const int8_t *a_s8_4,
                                           const q4_fitq2_blk128_batch_t *batch,
                                           float *y_swz_4,
                                           uint32_t n_blocks);

void q4_hvx_fitq2_fq4_tile32_blk128_k1_v81(const uint32_t *tiles,
                                           const int8_t *a_s8,
                                           const float *s_a_blk,
                                           const int32_t *sum_a_blk,
                                           float *y_swz_out,
                                           uint32_t n_blocks);

void q4_hvx_fitq2_fq4_tile32_blk128_k4_v81(const uint32_t *tiles,
                                           const int8_t *a_s8_4,
                                           const q4_fitq2_blk128_batch_t *batch,
                                           float *y_swz_4,
                                           uint32_t n_blocks);

/* =========================================================================
 * 5. Direct 128B-Aligned FP32 s_row Epilogues & Block-128 A8 Quantizer
 * ========================================================================= */

/* Whole-token FP32 s_row epilogue (512 rows, 1.32x faster than FP16 s_row):
 *   y_out[row] = ((float)(acc_swz[r*32+lane] - bias_q) - bias_r) * scale_mul * s_row_f32[row]
 * acc_swz, s_row_f32, and y_out MUST be 128B aligned. */
void q4_hvx_fitq2_epilogue_f32_512_v81(const int32_t *acc_swz,
                                       const float *s_row_f32,
                                       float scale_mul,
                                       int32_t bias_q,
                                       float bias_r,
                                       float *y_out);

/* Fused block-128 final deswizzle + unit * s_row_f32 scaling (512 rows):
 *   y_out[row] = y_swz[r*32+lane] * unit_f32 * s_row_f32[row]
 * y_swz, s_row_f32, and y_out MUST be 128B aligned. */
void q4_hvx_fitq2_blk128_finish_f32_512_v81(const float *y_swz,
                                            const float *s_row_f32,
                                            float unit_f32,
                                            float *y_out);

/* Software-pipelined single-pass HVX block-128 dynamic A8 quantizer:
 *   - 4 HVX vecs (128 floats) stay register-resident per block (0 second load pass)
 *   - Exact FITQ 2.0.0 floor max(amax, 1e-8f), IEEE round-to-nearest-ties-to-even,
 *     clamp [-127, 127], and exact int32 sum_a[b]
 * x and q_out MUST be 128B aligned; scale_out and sum_a_out MUST be 4B aligned. */
void q4_hvx_fitq2_quant_blk128_i8_sum_v81(const float *x,
                                          uint32_t n_blocks,
                                          int8_t *q_out,
                                          float *scale_out,
                                          int32_t *sum_a_out);

/* =========================================================================
 * 6. Extended FITQ 2.0.0 Dense & High-Bit HVX Kernels (0 scalar fallbacks!)
 *    Covers fq2 (Q3), fq2p5 (Q3, kS_c=10), fq3p5 (Q2+2f, L=24),
 *    fq4p5 (Q3+2f, kS_c=10, lm_head!), fq5 (Q3+3f, sc=4, delta=7),
 *    fq5p5 (Q3+4f, L=24), and fq6 (Q4+4f, sc=3, delta=4) across BOTH
 *    whole-token (k=1,2,4) AND fused block-128 dynamic A8 (k=1,2,4).
 * ========================================================================= */
#define Q4_HVX_FITQ2_DECL_EXT_CODE(cname)                                                   \
    void q4_hvx_fitq2_##cname##_tile32_k1_v81(const uint32_t *tiles,                        \
                                              const int8_t *a_s8,                           \
                                              int32_t *acc_out,                             \
                                              uint32_t n_ktiles);                           \
    void q4_hvx_fitq2_##cname##_tile32_k2_v81(const uint32_t *tiles,                        \
                                              const int8_t *a_s8_2,                         \
                                              uint32_t a_stride,                            \
                                              int32_t *acc_out_2,                           \
                                              uint32_t n_ktiles);                           \
    void q4_hvx_fitq2_##cname##_tile32_k4_v81(const uint32_t *tiles,                        \
                                              const int8_t *a_s8_4,                         \
                                              uint32_t a_stride,                            \
                                              int32_t *acc_out_4,                           \
                                              uint32_t n_ktiles);                           \
    void q4_hvx_fitq2_##cname##_tile32_blk128_k1_v81(const uint32_t *tiles,                 \
                                                     const int8_t *a_s8,                    \
                                                     const float *s_a_blk,                  \
                                                     const int32_t *sum_a_blk,              \
                                                     float *y_swz_out,                      \
                                                     uint32_t n_blocks);                    \
    void q4_hvx_fitq2_##cname##_tile32_blk128_k2_v81(const uint32_t *tiles,                 \
                                                     const int8_t *a_s8_2,                  \
                                                     const q4_fitq2_blk128_batch_t *batch,  \
                                                     float *y_swz_2,                        \
                                                     uint32_t n_blocks);                    \
    void q4_hvx_fitq2_##cname##_tile32_blk128_k4_v81(const uint32_t *tiles,                 \
                                                     const int8_t *a_s8_4,                  \
                                                     const q4_fitq2_blk128_batch_t *batch,  \
                                                     float *y_swz_4,                        \
                                                     uint32_t n_blocks)

Q4_HVX_FITQ2_DECL_EXT_CODE(fq2);
Q4_HVX_FITQ2_DECL_EXT_CODE(fq2p5);
Q4_HVX_FITQ2_DECL_EXT_CODE(fq3p5);
Q4_HVX_FITQ2_DECL_EXT_CODE(fq4p5);
Q4_HVX_FITQ2_DECL_EXT_CODE(fq5);
Q4_HVX_FITQ2_DECL_EXT_CODE(fq5p5);
Q4_HVX_FITQ2_DECL_EXT_CODE(fq6);

#undef Q4_HVX_FITQ2_DECL_EXT_CODE

/* Bare-metal HVX FWHT outer butterfly stage: (a[i], b[i]) = ((a+b)*inv, (a-b)*inv)
 * across n_vecs 128B FP32 HVX vectors (0 spills, 0 qf32-phi hazards on v79/v81/v85). */
void q4_hvx_fwht_outer_f32_v81(float *a, float *b, uint32_t n_vecs, uint32_t inv_u32);

/* =========================================================================
 * 7. Multi-Row Vertical HVX PLAIN8 (code_id == 15) Kernels & HMX Helpers
 *    Eliminates per-128B horizontal HVX reductions (v79/v81/v85, 0 spills,
 *    0 l2fetch, 0 XQF32 hazards):
 *      - whole k=1 (8-row), k=2 (4-row x 2-tok), k=4 (4-row x 4-tok):
 *        bit-exact raw int32 dot_u8 = sum_k w_u8[r,k] * a_s8[t,k] (0 int err)
 *      - blk128 k=1 (8-row), k=2 (4-row x 2-tok), k=4 (4-row x 4-tok):
 *        vertical vxor(0x80) + signed vrmpy + qf32 accumulation across all
 *        n_blocks (0 inner horizontal reductions; vdeal(-4) tree at end!).
 * ========================================================================= */
typedef struct q4_fitq2_plain8_batch_s {
    const float *s_a_blk;    /* @0:  [k][blk_stride] block-128 scales (NULL for whole) */
    uint32_t     a_stride;   /* @4:  byte stride between tokens in a_s8 (>= n_vecs*128) */
    uint32_t     blk_stride; /* @8:  element stride between tokens in s_a_blk */
    uint32_t     out_stride; /* @12: element stride between tokens in acc_out / y_out */
} q4_fitq2_plain8_batch_t;

#ifdef __hexagon__
_Static_assert(offsetof(q4_fitq2_plain8_batch_t, s_a_blk) == 0u,
               "q4_fitq2_plain8_batch_t.s_a_blk offset must be 0 on Hexagon ILP32");
_Static_assert(offsetof(q4_fitq2_plain8_batch_t, a_stride) == 4u,
               "q4_fitq2_plain8_batch_t.a_stride offset must be 4 on Hexagon ILP32");
_Static_assert(offsetof(q4_fitq2_plain8_batch_t, blk_stride) == 8u,
               "q4_fitq2_plain8_batch_t.blk_stride offset must be 8 on Hexagon ILP32");
_Static_assert(offsetof(q4_fitq2_plain8_batch_t, out_stride) == 12u,
               "q4_fitq2_plain8_batch_t.out_stride offset must be 12 on Hexagon ILP32");
#endif

/* Whole-token PLAIN8 vertical HVX vrmpy kernels:
 *   w_u8 & a_s8 MUST be 128B aligned; K = n_vecs * 128 (n_vecs >= 1);
 *   k1 requires n_rows % 8 == 0; k2/k4 require n_rows % 4 == 0;
 *   acc_out MUST be 4B aligned; outputs exact raw int32 sum(w_u8 * a_s8). */
void q4_hvx_fitq2_plain8_whole_k1_v81(const uint8_t *w_u8,
                                      const int8_t  *a_s8,
                                      int32_t       *acc_out,
                                      uint32_t       n_rows,
                                      uint32_t       n_vecs);

void q4_hvx_fitq2_plain8_whole_k2_v81(const uint8_t *w_u8,
                                      const int8_t  *a_s8_2,
                                      const q4_fitq2_plain8_batch_t *batch,
                                      int32_t       *acc_out_2,
                                      uint32_t       n_rows,
                                      uint32_t       n_vecs);

void q4_hvx_fitq2_plain8_whole_k4_v81(const uint8_t *w_u8,
                                      const int8_t  *a_s8_4,
                                      const q4_fitq2_plain8_batch_t *batch,
                                      int32_t       *acc_out_4,
                                      uint32_t       n_rows,
                                      uint32_t       n_vecs);

/* Block-128 dynamic A8 PLAIN8 vertical HVX vrmpy+qf32 kernels:
 *   Computes y_out[t, r] = sum_{b=0}^{n_blocks-1} s_a_blk[t, b] *
 *       sum_{j=0}^{127} ((int32_t)w_u8[r, 128b+j] - 128) * (int32_t)a_s8[t, 128b+j].
 *   w_u8 & a_s8 MUST be 128B aligned; n_blocks >= 1 (K = n_blocks * 128);
 *   k1 requires n_rows % 8 == 0; k2/k4 require n_rows % 4 == 0; y_out 4B aligned. */
void q4_hvx_fitq2_plain8_blk128_k1_v81(const uint8_t *w_u8,
                                       const int8_t  *a_s8,
                                       const float   *s_a_blk,
                                       float         *y_out,
                                       uint32_t       n_rows,
                                       uint32_t       n_blocks);

void q4_hvx_fitq2_plain8_blk128_k2_v81(const uint8_t *w_u8,
                                       const int8_t  *a_s8_2,
                                       const q4_fitq2_plain8_batch_t *batch,
                                       float         *y_out_2,
                                       uint32_t       n_rows,
                                       uint32_t       n_blocks);

void q4_hvx_fitq2_plain8_blk128_k4_v81(const uint8_t *w_u8,
                                       const int8_t  *a_s8_4,
                                       const q4_fitq2_plain8_batch_t *batch,
                                       float         *y_out_4,
                                       uint32_t       n_rows,
                                       uint32_t       n_blocks);

/* Vectorized FP32 epilogues for PLAIN8 (n_rows_mult32 multiple of 32, 0 spills):
 *   whole:  y_out[r] = ((float)(acc[r] - bias_i32) * scale_mul) * srow_f32[r]
 *   blk128: y_io[r]  = (y_io[r] * unit_f32) * srow_f32[r] */
void q4_hvx_fitq2_plain8_epilogue_whole_f32_v81(const int32_t *acc,
                                                const float   *srow_f32,
                                                float          scale_mul,
                                                int32_t        bias_i32,
                                                float         *y_out,
                                                uint32_t       n_rows_mult32);

void q4_hvx_fitq2_plain8_scale_f32_v81(float       *y_io,
                                       const float *srow_f32,
                                       float        unit_f32,
                                       uint32_t     n_rows_mult32);

/* HMX W8A8 prefill helpers for PLAIN8 (0 spills, 0 scalar VTCM):
 *   - u8_to_s8_32x128: reads 32 rows x 128B w_u8 (stride row_stride), XORs 0x80
 *     into exact signed int8, and splits into two [32x64] L1D tiles for
 *     q4_hmx_pack_wgt_32x64_s8_acc_v81.
 *   - pack_act_quad_s8: reads 4 rows x K signed int8 ([-127..127]), XORs 0x80
 *     into u8 [1..255] (NG-ISA-12), and packs directly into HMX 64xK u8 crotons. */
void q4_hvx_fitq2_plain8_u8_to_s8_32x128_v81(const uint8_t *w_u8_strided,
                                             uint32_t       row_stride,
                                             int8_t        *dst_g0_2k,
                                             int8_t        *dst_g1_2k);

void q4_hvx_fitq2_plain8_pack_act_quad_s8_v81(const int8_t *src_4xK,
                                              void         *dst_q,
                                              uint32_t      k_dim_mult128);

/* =========================================================================
 * 8. v4.1 Fused FITQ2 PLAIN8 Hyper-Connections (HC) Bare-Metal HVX Kernels
 *    (v79/v81/v85: 0 inner spills, 0 calls, 0 l2fetch, 0 XQF32 / qf32-phi):
 *      - q4_hvx_fwht8192_f16shuff_inj4_v81: Single-pass VTCM f16shuff ->
 *        optional 4-row w_inj dot + presign + FWHT-512 + 1-pass Radix-16
 *        outer H_16 (unscaled H_8192; caller folds 1/sqrt(8192) into
 *        dn_srow_unit) + 4x per-2048 maxabs!
 *      - q4_hmx_quant_act_u8_amx_blk2k_{st,pack4}_v81: Zero-DDR-spill direct
 *        L1D -> VTCM v_act_dn quantizer + in-place quad croton packer!
 *      - q4_hmx_hc_epi_fwht128_mix4_quad2048_f16shuff_v81: Single-call 128-ch
 *        HMX epilogue + 4-tok simultaneous 7-stage vdeal(#-2) FP16 H_128 +
 *        post_sign + 64-lane FP16-sigmoid + native vmpy.hf(sig, hn_shuff)!
 *      - q4_hvx_fwht8192_presign_quant_i8_v81: 1-pass FP32 -> presign +
 *        Radix-16 FWHT-8192 (1/sqrt(8192) folded into sc_out) + A8 i8 + sum.
 *      - q4_hvx_fwht256_presign_quant_v81: 100% register-resident 256-pt
 *        presign + FWHT-256 + A8 quant (u8 when sum_out==NULL, s8+sum else).
 *      - q4_hvx_fitq2_plain8_k256_{k8,k4,k2,k1}_v81: Pin-in-register K=256
 *        w_up GEMVs (0 act reloads, 0 vextract, 1x VTCM w_up read for K=8!).
 *      - q4_hvx_fitq2_plain8_whole_k4_fast_v81: 2x-unrolled software-pipelined
 *        8-pkt/vec 4x4 whole-A8 GEMV (100% vrmpy roofline for w_down!).
 *      - q4_hvx_hc_plain8_up_epi_fwht128_mix4_k4_v81: Fused decode Phase-3
 *        epilogue + 4-tok FP16 H_128 + post_sign + FP16 sigmoid + FP32 mix4!
 * ========================================================================= */
typedef struct q4_hc_fwht8k_f16_arg_s {
    const uint16_t *v_hn_f16shuff; /* @0:  [8192] VTCM f16shuff (16 KiB) */
    const uint16_t *w_inj_c;       /* @4:  [4][4][2048] f16shuff (64 KiB) or NULL */
    const uint8_t  *in_signs;      /* @8:  [1024] packed bits or NULL */
    float          *l1_pad;        /* @12: [16][544] = 34,816 B anti-aliased L1D (unscaled H_8192) */
    float          *inj4_out;      /* @16: [4] float w_inj dot4 output */
    float          *amax4_out;     /* @20: [4] float maxabs for bk=0..3 (unscaled H_8192) */
} q4_hc_fwht8k_f16_arg_t;

typedef struct q4_hc_epi2048_fwht128_arg_s {
    const uint8_t  *out_up0;       /* @0:  v_out_up[0] + q*128 */
    const uint8_t  *out_up1;       /* @4:  v_out_up[1] + q*128 */
    const float    *sc_wup;        /* @8:  sc_wup (128 pairs x 64 f32) */
    const float    *sx_q4;         /* @12: sx_up + r0 (4 floats) */
    const uint16_t *hn_tok[4];     /* @16..@28: 4 valid 128B VTCM f16shuff hn ptrs */
    float          *dst_tok[4];    /* @32..@44: 4 valid 8 KiB output ptrs */
    const uint8_t  *out_signs;     /* @48: [1024] packed bits or NULL */
    float          *scratch_3k;    /* @52: 3 KiB 128B-aligned L1D scratch */
} q4_hc_epi2048_fwht128_arg_t;

typedef struct q4_hc_p8_dec_epi_arg_s {
    const int32_t  *acc_c[4];      /* @0..@12:  [c][cur<=4][128] int32 accumulators */
    const float    *srow_c[4];     /* @16..@28: [c][128] raw FP32 srow ptrs (128B aligned) */
    const uint8_t  *osign_c[4];    /* @32..@44: [c][16B] out_signs ptrs or NULL */
    const float    *hn_tok[4];     /* @48..@60: [t][4x2048]+d0 FP32 hn ptrs (128B aligned) */
    float          *dst_tok[4];    /* @64..@76: [t][2048]+d0 FP32 dst ptrs (128B aligned) */
    float           xd_eff[4];     /* @80..@92: xd[t] * unit_f32 * (log2(e) / sqrt(128)) */
    int32_t         bias_i32[4];   /* @96..@108: xs[t] * 128 */
    uint32_t        acc_stride_b;  /* @112: byte stride between tokens in acc_c[c] (e.g. 512) */
    float          *scratch_2k;    /* @116: 2 KiB 128B-aligned L1D scratch */
} q4_hc_p8_dec_epi_arg_t;

#ifdef __hexagon__
_Static_assert(offsetof(q4_hc_fwht8k_f16_arg_t, amax4_out) == 20u,
               "q4_hc_fwht8k_f16_arg_t layout mismatch on Hexagon ILP32");
_Static_assert(offsetof(q4_hc_epi2048_fwht128_arg_t, out_signs) == 48u,
               "q4_hc_epi2048_fwht128_arg_t.out_signs offset must be 48");
_Static_assert(offsetof(q4_hc_epi2048_fwht128_arg_t, scratch_3k) == 52u,
               "q4_hc_epi2048_fwht128_arg_t.scratch_3k offset must be 52");
_Static_assert(offsetof(q4_hc_p8_dec_epi_arg_t, xd_eff) == 80u,
               "q4_hc_p8_dec_epi_arg_t.xd_eff offset must be 80");
_Static_assert(offsetof(q4_hc_p8_dec_epi_arg_t, bias_i32) == 96u,
               "q4_hc_p8_dec_epi_arg_t.bias_i32 offset must be 96");
_Static_assert(offsetof(q4_hc_p8_dec_epi_arg_t, acc_stride_b) == 112u,
               "q4_hc_p8_dec_epi_arg_t.acc_stride_b offset must be 112");
_Static_assert(offsetof(q4_hc_p8_dec_epi_arg_t, scratch_2k) == 116u,
               "q4_hc_p8_dec_epi_arg_t.scratch_2k offset must be 116");
#endif

void q4_hvx_fwht8192_f16shuff_inj4_v81(const q4_hc_fwht8k_f16_arg_t *arg);
void q4_hmx_quant_act_u8_amx_blk2k_st_v81(const float *l1_pad_bk,
                                          uint8_t *vtcm_slot_k,
                                          float *sx_out,
                                          float amax);
void q4_hmx_quant_act_u8_amx_blk2k_pack4_v81(const float *l1_pad_bk,
                                             uint8_t *vtcm_dst_q,
                                             float *sx_out,
                                             float amax);
void q4_hmx_hc_epi_fwht128_mix4_quad2048_f16shuff_v81(const q4_hc_epi2048_fwht128_arg_t *arg);
void q4_hvx_fwht8192_presign_quant_i8_v81(const float *x_f32,
                                          const uint8_t *in_signs,
                                          float *l1_pad_35k,
                                          int8_t *q_out,
                                          float *sc_out,
                                          int32_t *sum_out);
void q4_hvx_fwht256_presign_quant_v81(const float *x_256,
                                      const uint8_t *in_signs,
                                      uint8_t *q_out,
                                      float *sc_out,
                                      int32_t *sum_out_or_null);
void q4_hvx_fitq2_plain8_k256_k8_v81(const uint8_t *w_u8,
                                     const int8_t  *a_s8_8,
                                     uint32_t       a_stride,
                                     int32_t       *acc_out_8,
                                     uint32_t       out_stride,
                                     uint32_t       n_rows_mult32);
void q4_hvx_fitq2_plain8_k256_k4_v81(const uint8_t *w_u8,
                                     const int8_t  *a_s8_4,
                                     uint32_t       a_stride,
                                     int32_t       *acc_out_4,
                                     uint32_t       out_stride,
                                     uint32_t       n_rows_mult32);
void q4_hvx_fitq2_plain8_k256_k2_v81(const uint8_t *w_u8,
                                     const int8_t  *a_s8_2,
                                     uint32_t       a_stride,
                                     int32_t       *acc_out_2,
                                     uint32_t       out_stride,
                                     uint32_t       n_rows_mult32);
void q4_hvx_fitq2_plain8_k256_k1_v81(const uint8_t *w_u8,
                                     const int8_t  *a_s8,
                                     int32_t       *acc_out,
                                     uint32_t       n_rows_mult32);
void q4_hvx_fitq2_plain8_whole_k4_fast_v81(const uint8_t *w_u8,
                                           const int8_t  *a_s8_4,
                                           const q4_fitq2_plain8_batch_t *batch,
                                           int32_t       *acc_out_4,
                                           uint32_t       n_rows,
                                           uint32_t       n_vecs_even_ge2);
void q4_hvx_hc_plain8_up_epi_fwht128_mix4_k4_v81(const q4_hc_p8_dec_epi_arg_t *arg);

#ifdef __cplusplus
}
#endif

#endif /* Q4_HVX_FITQ2_V81_H */
