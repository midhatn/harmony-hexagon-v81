/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_av_campp.h — Pure-C11 3D-Speaker CAM++ Speaker Embedder (Q4AU v1, Apache-2.0)
 *
 * Implements exact Kaldi 80-Mel fbank (16 kHz, 25 ms Povey window, 10 ms hop,
 * preemphasis 0.97, per-utterance CMN) + 2D ResNet FCM + TDNN + 3 Dense-TDNN
 * CAM++ blocks + Statistics Pooling + BN-folded Dense + L2 normalization.
 * All dimensions, block depths, dilations, and embedding size are loaded from
 * the SHA-256-verified Q4AU v1 container.
 */

#ifndef Q4_AV_CAMPP_H
#define Q4_AV_CAMPP_H

#include "q4_audio_format.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_av_campp_ctx_s q4_av_campp_ctx_t;

int  q4_av_campp_open(const char *q4aud_path,
                      bool verify_sha256,
                      int n_threads,
                      q4_av_campp_ctx_t **out_ctx,
                      char *err_buf,
                      size_t err_cap);
void q4_av_campp_close(q4_av_campp_ctx_t *ctx);

uint32_t q4_av_campp_embed_dim(const q4_av_campp_ctx_t *ctx);

/* Compute L2-normalized speaker embedding from 16 kHz mono FP32 PCM.
 * out_emb must have capacity >= q4_av_campp_embed_dim(ctx).
 * If l2_normalize is false, returns the raw pre-L2 embedding vector (useful for parity tests). */
int  q4_av_campp_embed(const q4_av_campp_ctx_t *ctx,
                       const float *pcm_16k,
                       size_t n_samples,
                       bool l2_normalize,
                       float *out_emb,
                       uint32_t embed_cap);

#ifdef __cplusplus
}
#endif

#endif /* Q4_AV_CAMPP_H */
