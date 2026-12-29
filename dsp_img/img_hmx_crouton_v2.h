/* SPDX-License-Identifier: Apache-2.0
 *
 * img_hmx_crouton_v2.h — Hexagon v81/v79 Direct uDMA -> VTCM wgt_crot HMX GEMM
 *                        Interface for Q4_HMX_CROTON_V2 (Q4C2) Weights.
 *
 * Zero-vbuf VTCM planner (doubles M-tile 64 -> 128+ vs legacy vbuf staging!),
 * zero HVX weight-pack cycles for S8_CHAINED / S8_G64, and zero-transpose
 * pre-croutonized W4_G64_CROT + fused SVD-r32/64/128 low-rank branch.
 */

#ifndef IMG_HMX_CROTON_V2_H
#define IMG_HMX_CROTON_V2_H

#include <stddef.h>
#include <stdint.h>
#include "q4_hmx_crouton_v2.h"
#include "q4_img_internal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Direct-uDMA Zero-vbuf #894 4 MiB TLB Page-Safe VTCM Layout for Q4_HMX_CROTON_V2.
 * Notice: NO off_vbuf[2] needed for S8_CHAINED / S8_G64 because uDMA writes
 * directly into off_wgt[0..1] and off_bias[0..1], freeing up to 2 MiB VTCM
 * and doubling the resident M-tile (64 -> 128+)! */
typedef struct q4_img_cv2_vtcm_layout_s {
    size_t   off_act[Q4_IMG_GEMM_MAX_ACT_SLOTS]; /* [ki * n_m64 + mi], 4 KiB align, 8 KiB guard */
    size_t   off_wgt[2];                         /* ping-pong HMX wgt_crot (direct uDMA target!) */
    size_t   off_out[2];                         /* ping-pong HMX out_crot (n_m64 * ng * 8 KiB) */
    size_t   off_bias[2];                        /* ping-pong HMX bias_buf (direct uDMA target!) */
    size_t   off_w4_raw[2];                      /* optional W4_G64_CROT 2 KiB/group nibble buffer */
    size_t   off_sc_raw[2];                      /* ping-pong va40 sidecar staging (<= 4 KiB/slot) */
    size_t   act_slot_bytes;
    size_t   wgt_slot_bytes;
    size_t   out_slot_bytes;
    size_t   bias_slot_bytes;
    size_t   w4_raw_slot_bytes;
    size_t   sc_raw_slot_bytes;
    uint32_t n_m64_slots;                        /* 1..48 (each slot = 64 rows; M_tile = n_m64 * 64) */
    uint32_t n_k_tiles;                          /* 1..16 */
    uint32_t k_tile;                             /* 128..6144 (S8_CHAINED) or 256..1024 (G64/W4) */
    uint32_t out_tiles_per_slot;                 /* 1 (standard) or 4 (ET_N/2=32 direct blk128!) */
    int      zero_vbuf;                          /* 1 when direct uDMA -> wgt_crot (0 vbuf!) */
    size_t   hmx_end;
    size_t   total_bytes;
    int      valid;
} q4_img_cv2_vtcm_layout_t;

/* Output mode for Harmony v4.1 Track 5B-FLUX2 ET_N/2=32 Fused SwiGLU engine */
typedef enum q4_img_cv2_swiglu_out_mode_e {
    Q4_IMG_CV2_SWIGLU_OUT_F32       = 0, /* FP32 [M, y_stride] (y_stride >= N/2) */
    Q4_IMG_CV2_SWIGLU_OUT_A8_BLK128 = 1, /* int8 [M, y_stride] + f32 sc[M, sc_str] + i32 sum[M, sum_str] */
    Q4_IMG_CV2_SWIGLU_OUT_U8_BLK128 = 2, /* uint8 [M, y_stride] + f32 sc[M, sc_str] (blk128, ^0x80) */
    Q4_IMG_CV2_SWIGLU_OUT_U8_G64    = 3  /* uint8 [M, y_stride] + f32 sc[M, sc_str] (G64, ^0x80) */
} q4_img_cv2_swiglu_out_mode_t;

/* Execution parameters for q4_img_crouton_v2_gemm_run() */
typedef struct q4_img_cv2_gemm_params_s {
    uint64_t blob_va64;       /* 128B-aligned VA of Q4C2 blob (32-bit T1 or 40-bit dma40) */
    uint64_t blob_bytes;      /* total valid byte capacity at blob_va64 */
    uint64_t bias_ddr_va64;   /* optional FP32 additive bias[N] (0 if none, 32-bit T1 VA) */
    uint64_t x_va;            /* input  FP32 [M, K] (128B aligned, 32-bit T1 VA) */
    uint64_t y_va;            /* output FP32 [M, y_stride] (128B aligned, 32-bit T1 VA) */
    uint32_t m_tokens;        /* M >= 1 */
    uint32_t y_stride;        /* >= N (or >= N/2 when ETN2_SWIGLU_F32; 0 => default) */
    uint32_t is_va40;         /* 1 = blob_va64 uses 40-bit dma40 uDMA, 0 = 32-bit VA */
    uint32_t op_flags;        /* Q4_IMG_OP_FLAG_REF_C | ACCUM_Y | ETN2_SWIGLU_F32 */
    float    epilogue_mul;    /* 0.0f or 1.0f => identity; else scale factor */
} q4_img_cv2_gemm_params_t;

/* Execution parameters for Harmony v4.1 ET_N/2=32 Fused SwiGLU (+ blk128 A8/U8/G64-U8/F32) */
typedef struct q4_img_cv2_swiglu_params_s {
    uint64_t blob_va64;       /* 128B-aligned Q4C2 blob with Q4_HMX_CV2_FLAG_ETN2_SWIGLU */
    uint64_t blob_bytes;      /* total valid byte capacity at blob_va64 */
    uint64_t x_va;            /* input FP32 [M, K] (128B aligned, 32-bit T1 VA) */
    uint64_t y_va;            /* output [M, y_stride] (f32 / i8 / u8 per out_mode) */
    uint64_t sc_out_va;       /* output FP32 scales [M, sc_stride] (0 for OUT_F32) */
    uint64_t sum_out_va;      /* output int32 sum_a [M, sum_stride] (OUT_A8_BLK128 only) */
    uint32_t m_tokens;        /* M >= 1 */
    uint32_t y_stride;        /* elements per row (>= N_out = hdr.n_rows/2; 0 => N_out) */
    uint32_t sc_stride;       /* floats per row (0 => N_out/128 for blk128, N_out/64 for G64) */
    uint32_t sum_stride;      /* int32s per row (0 => N_out/128) */
    uint32_t is_va40;         /* 1 = blob_va64 uses 40-bit dma40 uDMA, 0 = 32-bit VA */
    uint32_t out_mode;        /* q4_img_cv2_swiglu_out_mode_t */
    uint32_t op_flags;        /* Q4_IMG_OP_FLAG_REF_C */
    float    epilogue_mul;    /* 0.0f or 1.0f => identity; else scale factor */
} q4_img_cv2_swiglu_params_t;

/* Runtime diagnostics returned optionally by q4_img_crouton_v2_gemm_run() / _swiglu_run() */
typedef struct q4_img_cv2_stats_s {
    uint32_t m_tile_rows;     /* Resident M-tile rows (= n_m64_slots * 64) */
    uint32_t k_tile_cols;     /* Active K-tile width */
    uint32_t vbuf_bytes;      /* 0 for direct uDMA -> wgt_crot! */
    uint32_t vtcm_used_bytes; /* Total VTCM footprint */
    uint32_t dma_transfers;   /* Count of direct uDMA weight transfers */
    uint32_t used_direct_dma; /* 1 when uDMA wrote straight to wgt_crot */
} q4_img_cv2_stats_t;

int q4_img_cv2_plan_vtcm(q4_img_cv2_vtcm_layout_t *L,
                         uintptr_t base_va, size_t budget_bytes,
                         uint32_t fmt, uint32_t k_tile,
                         uint32_t n_m64_slots, uint32_t n_k_tiles);

int q4_img_cv2_plan_vtcm_etn2(q4_img_cv2_vtcm_layout_t *L,
                              uintptr_t base_va, size_t budget_bytes,
                              uint32_t fmt, uint32_t k_tile,
                              uint32_t n_m64_slots, uint32_t n_k_tiles,
                              uint32_t out_tiles_per_slot);

int q4_img_cv2_select_plan(q4_img_cv2_vtcm_layout_t *L,
                           uintptr_t base_va, size_t budget_bytes,
                           uint32_t fmt, uint32_t M, uint32_t K, uint32_t hdr_k_tile);

int q4_img_cv2_select_plan_etn2(q4_img_cv2_vtcm_layout_t *L,
                                uintptr_t base_va, size_t budget_bytes,
                                uint32_t fmt, uint32_t M, uint32_t K, uint32_t hdr_k_tile,
                                uint32_t out_tiles_per_slot);

int q4_img_crouton_v2_gemm_run(q4_img_session_t *sess,
                               const q4_img_cv2_gemm_params_t *p,
                               q4_img_cv2_stats_t *out_stats);

int q4_img_crouton_v2_swiglu_run(q4_img_session_t *sess,
                                 const q4_img_cv2_swiglu_params_t *p,
                                 q4_img_cv2_stats_t *out_stats);

/* Direct SVD low-rank branch entrypoint (multi-threaded HVX tiled streaming,
 * zero large CDSP heap malloc): Y += epi_mul * ((X @ B^T) @ A^T). */
int q4_img_crouton_v2_svd_branch_run(q4_img_session_t *sess,
                                     const q4_hmx_cv2_hdr_t *hdr,
                                     uint64_t blob_va64,
                                     int is_va40,
                                     const float *X,
                                     float *Y,
                                     uint32_t M,
                                     uint32_t y_stride,
                                     float epi_mul);

/* v4.2.1 PR-D1A [F1+F4]: Native Q4C2 Full-K L2-Hot Multi-Destination Row-Split +
 * Fused SwiGLU + Overlapped SVD-r32 Engine:
 *   - mlp_dim == 0 (split3 QKV: FLUX.2 double_block w_txt_qkv / w_img_qkv):
 *       N = 3 * qkv_dim -> direct write to y_q, y_k, y_v (ZERO qkv_tmp, ZERO slice copy!)
 *   - mlp_dim > 0  (linear1: FLUX.2 single_block w_linear1):
 *       N = 3 * qkv_dim + 2 * mlp_dim -> direct write to y_q, y_k, y_v AND
 *       y_mlp = SiLU(Gate) * Up (ZERO lin1_tmp, ZERO slice copy, ZERO Gate/Up DDR!) */
typedef struct q4_img_cv2_split_params_s {
    uint64_t blob_va64;       /* 128B-aligned VA of Q4C2 blob (32-bit T1 or 40-bit dma40) */
    uint64_t blob_bytes;      /* total valid byte capacity at blob_va64 */
    uint64_t bias_ddr_va64;   /* optional FP32 additive bias[N] (0 if none) */
    uint64_t x_va;            /* input FP32 [M, K] (128B aligned, 32-bit T1 VA) */
    uint64_t y_q_va;          /* Q output FP32 [M, y_qkv_stride] (width qkv_dim) */
    uint64_t y_k_va;          /* K output FP32 [M, y_qkv_stride] (width qkv_dim) */
    uint64_t y_v_va;          /* V output FP32 [M, y_qkv_stride] (width qkv_dim) */
    uint64_t y_mlp_va;        /* 0 for split3 QKV; else SwiGLU dst [M, y_mlp_stride] */
    uint32_t m_tokens;        /* M >= 1 */
    uint32_t qkv_dim;         /* H (positive multiple of 64) */
    uint32_t y_qkv_stride;    /* >= qkv_dim (0 => qkv_dim) */
    uint32_t mlp_dim;         /* 0 for split3 QKV; else M_mlp (positive multiple of 64) */
    uint32_t y_mlp_stride;    /* >= mlp_dim when mlp_dim > 0 (0 => mlp_dim) */
    uint32_t is_va40;         /* 1 = 40-bit dma40 uDMA, 0 = 32-bit VA */
    uint32_t op_flags;        /* Q4_IMG_OP_FLAG_REF_C */
    float    epilogue_mul;    /* 0.0f or 1.0f => identity; else scale factor */
    uint32_t expected_k_cols; /* 0 = unchecked; non-zero = fail-closed require hdr->k_cols == expected_k_cols */
} q4_img_cv2_split_params_t;

int q4_img_crouton_v2_gemm_run_split(q4_img_session_t *sess,
                                     const q4_img_cv2_split_params_t *p,
                                     q4_img_cv2_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* IMG_HMX_CROTON_V2_H */
