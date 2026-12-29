/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * src_audio/q4_st3_npu_abi.h — Zero-Dependency Weak-Link ABI Connecting
 *                              Supertonic-3 (src_audio/) to Persistent-Bank
 *                              8-HVX+HMX Fused CDSP Subgraphs (src/).
 *
 * Keeps src_audio/ strictly standalone (-Isrc_audio only) while allowing
 * full-stack builds linking src/q4_cdsp_hypervisor_host.c to execute
 * Supertonic-3 Vector Estimator (5 calls) + Vocoder (1 call) = 6 FastRPC calls
 * total with zero per-call weight copies and 0 B DMA-BUF leak on teardown.
 */
#ifndef Q4_ST3_NPU_ABI_H
#define Q4_ST3_NPU_ABI_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_ST3_NPU_OK           0
#define Q4_ST3_NPU_UNAVAIL     -1
#define Q4_ST3_NPU_UNSUPPORTED -3
#define Q4_ST3_NPU_PREEMPT    -14
#define Q4_ST3_NPU_ABORTED    -15

#define Q4_ST3_NPU_MAX_BLOCKS 16u
#define Q4_ST3_NPU_MAX_LAYERS 32u

typedef struct q4_st3_npu_mat_view_s {
    const uint8_t *data;
    uint32_t       qtype;
    uint32_t       rows;
    uint32_t       cols;
} q4_st3_npu_mat_view_t;

typedef struct q4_st3_npu_conv_view_s {
    const float          *dw_kc;
    const float          *dw_b;
    const float          *norm_w;
    const float          *norm_b;
    q4_st3_npu_mat_view_t pw1_w;
    const float          *pw1_b;
    q4_st3_npu_mat_view_t pw2_w;
    const float          *pw2_b;
    const float          *gamma;
    uint32_t              dim;
    uint32_t              inter;
    uint32_t              kernel_k;
    uint32_t              dilation;
} q4_st3_npu_conv_view_t;

typedef struct q4_st3_npu_xattn_view_s {
    q4_st3_npu_mat_view_t q_w;
    const float          *q_b;
    q4_st3_npu_mat_view_t o_w;
    const float          *o_b;
    const float          *norm_w;
    const float          *norm_b;
} q4_st3_npu_xattn_view_t;

typedef struct q4_st3_npu_ve_block_view_s {
    q4_st3_npu_conv_view_t  c0[Q4_ST3_NPU_MAX_LAYERS];
    uint32_t                n_c0;
    q4_st3_npu_conv_view_t  c1;
    q4_st3_npu_xattn_view_t tattn;
    q4_st3_npu_conv_view_t  c2;
    q4_st3_npu_xattn_view_t sattn;
} q4_st3_npu_ve_block_view_t;

typedef struct q4_st3_npu_model_view_s {
    /* Vector Estimator geometry & weights */
    uint32_t                   c_lat;
    uint32_t                   ve_dim;
    uint32_t                   ve_inter;
    uint32_t                   ve_n_blocks;
    uint32_t                   ve_tattn_heads;
    uint32_t                   ve_tattn_units;
    uint32_t                   ve_sattn_heads;
    uint32_t                   ve_sattn_units;
    uint32_t                   ve_last_layers;
    q4_st3_npu_mat_view_t      ve_proj_in;
    q4_st3_npu_mat_view_t      ve_proj_out;
    q4_st3_npu_ve_block_view_t ve_blocks[Q4_ST3_NPU_MAX_BLOCKS];
    q4_st3_npu_conv_view_t     ve_last[Q4_ST3_NPU_MAX_LAYERS];

    /* Vocoder geometry & weights */
    uint32_t                   voc_dim;
    uint32_t                   voc_inter;
    uint32_t                   voc_conv_layers;
    uint32_t                   voc_head1_k;
    uint32_t                   voc_head_hdim;
    uint32_t                   base_chunk_size;
    q4_st3_npu_conv_view_t     voc_conv[Q4_ST3_NPU_MAX_LAYERS];
    const float               *voc_bn_w;
    const float               *voc_bn_b;
    const float               *voc_bn_mean;
    const float               *voc_bn_var;
    q4_st3_npu_mat_view_t      voc_head1_w;
    const float               *voc_head1_b;
    float                      voc_head_prelu;
    q4_st3_npu_mat_view_t      voc_head2_w;
} q4_st3_npu_model_view_t;

typedef struct q4_st3_npu_ve_kv_ptrs_s {
    const float *tk_cond[Q4_ST3_NPU_MAX_BLOCKS];
    const float *tv_cond[Q4_ST3_NPU_MAX_BLOCKS];
    const float *tk_uncond[Q4_ST3_NPU_MAX_BLOCKS];
    const float *tv_uncond[Q4_ST3_NPU_MAX_BLOCKS];
    const float *sk_cond[Q4_ST3_NPU_MAX_BLOCKS];
    const float *sv_cond[Q4_ST3_NPU_MAX_BLOCKS];
    const float *sk_uncond[Q4_ST3_NPU_MAX_BLOCKS];
    const float *sv_uncond[Q4_ST3_NPU_MAX_BLOCKS];
} q4_st3_npu_ve_kv_ptrs_t;

#if !defined(Q4_ST3_NPU_IMPL) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
#define Q4_ST3_NPU_WEAK_REF __attribute__((weak))
#else
#define Q4_ST3_NPU_WEAK_REF
#endif

/* Implemented in src/q4_cdsp_hypervisor_host.c; weak-resolved cleanly in standalone builds. */
int  q4_st3_npu_session_ensure(void **io_session,
                               const q4_st3_npu_model_view_t *view) Q4_ST3_NPU_WEAK_REF;
void q4_st3_npu_session_destroy(void **io_session) Q4_ST3_NPU_WEAK_REF;
int  q4_st3_npu_run_ve_all_steps(void *session,
                                 float *xt_inout,
                                 uint32_t T_lat,
                                 uint32_t L_text,
                                 uint32_t Tk_style,
                                 uint32_t total_steps,
                                 const q4_st3_npu_ve_kv_ptrs_t *kv,
                                 const float *rope_theta,
                                 const float *t_add_steps_blocks_dim,
                                 float dt,
                                 float w_cond,
                                 float w_uncond,
                                 const _Atomic bool *abort_opt) Q4_ST3_NPU_WEAK_REF;
int  q4_st3_npu_run_vocoder(void *session,
                            const float *vh_post_embed,
                            uint32_t T_voc,
                            float *pcm_out,
                            const _Atomic bool *abort_opt) Q4_ST3_NPU_WEAK_REF;

static inline int q4_st3_npu_call_ensure(void **io_session,
                                         const q4_st3_npu_model_view_t *view) {
#if !defined(Q4_ST3_NPU_IMPL) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
    if (!q4_st3_npu_session_ensure) return Q4_ST3_NPU_UNAVAIL;
#endif
    return q4_st3_npu_session_ensure(io_session, view);
}

static inline void q4_st3_npu_call_destroy(void **io_session) {
#if !defined(Q4_ST3_NPU_IMPL) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
    if (!q4_st3_npu_session_destroy) return;
#endif
    q4_st3_npu_session_destroy(io_session);
}

static inline int q4_st3_npu_call_ve(void *session,
                                     float *xt_inout,
                                     uint32_t T_lat,
                                     uint32_t L_text,
                                     uint32_t Tk_style,
                                     uint32_t total_steps,
                                     const q4_st3_npu_ve_kv_ptrs_t *kv,
                                     const float *rope_theta,
                                     const float *t_add_steps_blocks_dim,
                                     float dt,
                                     float w_cond,
                                     float w_uncond,
                                     const _Atomic bool *abort_opt) {
#if !defined(Q4_ST3_NPU_IMPL) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
    if (!q4_st3_npu_run_ve_all_steps) return Q4_ST3_NPU_UNAVAIL;
#endif
    return q4_st3_npu_run_ve_all_steps(session, xt_inout, T_lat, L_text, Tk_style, total_steps,
                                       kv, rope_theta, t_add_steps_blocks_dim,
                                       dt, w_cond, w_uncond, abort_opt);
}

static inline int q4_st3_npu_call_vocoder(void *session,
                                          const float *vh_post_embed,
                                          uint32_t T_voc,
                                          float *pcm_out,
                                          const _Atomic bool *abort_opt) {
#if !defined(Q4_ST3_NPU_IMPL) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
    if (!q4_st3_npu_run_vocoder) return Q4_ST3_NPU_UNAVAIL;
#endif
    return q4_st3_npu_run_vocoder(session, vh_post_embed, T_voc, pcm_out, abort_opt);
}

#undef Q4_ST3_NPU_WEAK_REF

#ifdef __cplusplus
}
#endif

#endif /* Q4_ST3_NPU_ABI_H */
