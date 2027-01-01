/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_av_visual_asd.h — Pure-C11 metrika-labs/FaceDetector-small (Apache-2.0),
 *                      L1>28 Shot-Cut Guard & Cluster-Anchored Micro-Burst LR-ASD
 *
 * 100% pure C11 + Base ARMv8.0-A NEON (runtime I8MM/SDOT via q4_aud_gemm).
 * Zero ONNX Runtime, zero OpenCV, zero WIDER FACE, zero hardcodes.
 */

#ifndef Q4_AV_VISUAL_ASD_H
#define Q4_AV_VISUAL_ASD_H

#include "q4_audio_format.h"
#include "q4_av_diarize.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_av_yunet_ctx_s q4_av_yunet_ctx_t;
typedef q4_av_yunet_ctx_t        q4_av_facedet_ctx_t;
typedef struct q4_av_lrasd_ctx_s q4_av_lrasd_ctx_t;

typedef struct q4_av_face_det_s {
    float x;
    float y;
    float w;
    float h;
    float lm[10]; /* 5 landmarks: right eye, left eye, nose, right mouth, left mouth */
    float score;
} q4_av_face_det_t;

#define Q4_AV_MAX_BURST_FACES 8u

typedef struct q4_av_burst_face_s {
    q4_av_face_det_t det;
    float            asd_score;
    int32_t          x_pct;        /* horizontal center in [0..100] */
    char             position[16]; /* "left", "right", "center" */
} q4_av_burst_face_t;

typedef struct q4_av_burst_result_s {
    uint32_t           speaker_id;
    uint32_t           shot_start_frame;
    uint32_t           shot_end_frame;   /* exclusive */
    uint32_t           n_shot_cuts;
    q4_av_burst_face_t faces[Q4_AV_MAX_BURST_FACES];
    uint32_t           n_faces;
    int32_t            active_face_idx;  /* -1 if abstained / silent */
    float              active_score;
    float              margin;           /* top1 - top2 (or top1 if 1 face) */
    bool               abstained;        /* true when margin < 0.35 or active_score < 0.0 */
    char               position[16];     /* "", "left", "right", "center" */
    int32_t            x_pct;            /* -1 if abstained */
} q4_av_burst_result_t;

/* ---- metrika-labs/FaceDetector-small (Apache-2.0, Open Images, Q4AU v1 kind=10) ---- */
int  q4_av_yunet_open(const char *q4aud_path,
                      bool verify_sha256,
                      int n_threads,
                      q4_av_yunet_ctx_t **out_ctx,
                      char *err_buf,
                      size_t err_cap);
void q4_av_yunet_close(q4_av_yunet_ctx_t *ctx);

/* Detect faces on an interleaved 8-bit BGR or RGB image [height, width, 3].
 * Automatically resizes to the model's default resolution (320x180) and scales
 * returned bounding boxes back to [width, height] coordinates. */
int  q4_av_yunet_detect(const q4_av_yunet_ctx_t *ctx,
                        const uint8_t *img_hwc3,
                        uint32_t width,
                        uint32_t height,
                        bool is_bgr,
                        float score_thr_opt,
                        float nms_thr_opt,
                        q4_av_face_det_t *out_dets,
                        uint32_t max_dets,
                        uint32_t *out_n_dets);

/* Canonical v5.0 aliases for metrika-labs/FaceDetector-small (model_kind=10) */
#define q4_av_facedet_open   q4_av_yunet_open
#define q4_av_facedet_close  q4_av_yunet_close
#define q4_av_facedet_detect q4_av_yunet_detect

/* ---- LR-ASD Active Speaker Scorer (MIT, Q4AU v1 kind=9) ---- */
int  q4_av_lrasd_open(const char *q4aud_path,
                      bool verify_sha256,
                      int n_threads,
                      q4_av_lrasd_ctx_t **out_ctx,
                      char *err_buf,
                      size_t err_cap);
void q4_av_lrasd_close(q4_av_lrasd_ctx_t *ctx);

/* Compute exact python_speech_features 13-MFCC from 16 kHz FP32 PCM (internally scaled to int16).
 * out_mfcc: [out_n_frames, 13] caller frees via free(). */
int  q4_av_lrasd_extract_mfcc(const q4_av_lrasd_ctx_t *ctx,
                              const float *pcm_16k,
                              size_t n_samples,
                              float **out_mfcc,
                              uint32_t *out_n_frames);

/* Run LR-ASD on synchronized 25 fps 112x112 grayscale lip crops [n_frames, 112, 112]
 * and 16 kHz mono FP32 PCM [n_samples] (aligned to n_frames * 640 samples).
 * out_frame_scores_opt (length >= n_frames) receives per-frame logits if non-NULL. */
int  q4_av_lrasd_score_track(const q4_av_lrasd_ctx_t *ctx,
                             const uint8_t *luma_112x112_seq,
                             uint32_t n_frames,
                             const float *pcm_16k,
                             size_t n_samples,
                             float *out_frame_scores_opt,
                             float *out_mean_score);

/* ---- Shot-Cut Guard & Cluster-Anchored Micro-Burst Attribution ---- */

/* Segment a sequence of RGB/BGR or Luma frames using mean-abs L1 diff > l1_thr (default 28.0f),
 * returning the longest continuous shot span [out_start, out_end) and cut count. */
int  q4_av_find_longest_shot(const uint8_t *frames_seq,
                             uint32_t n_frames,
                             uint32_t width,
                             uint32_t height,
                             uint32_t channels, /* 1 (luma) or 3 (RGB/BGR) */
                             bool is_bgr,
                             float l1_thr,
                             uint32_t *out_start,
                             uint32_t *out_end,
                             uint32_t *out_n_cuts);

/* Run full micro-burst attribution on a 25 fps burst (e.g. 25 frames @ 640x360) + 16 kHz PCM:
 *   1. L1 > 28 shot-cut segmentation (locks onto longest contiguous shot)
 *   2. YuNet face detection at 320x180 on shot midpoint frame (scaled to full frame)
 *   3. High-res 112x112 lip crop extraction + LR-ASD scoring per detected face
 *   4. Fail-closed abstention if active_score < 0.0 or (n_faces >= 2 && margin < 0.35). */
int  q4_av_attribute_burst(const q4_av_yunet_ctx_t *yunet,
                           const q4_av_lrasd_ctx_t *lrasd,
                           const uint8_t *frames_hwc,
                           uint32_t n_frames,
                           uint32_t width,
                           uint32_t height,
                           uint32_t channels, /* 1 (luma) or 3 (BGR/RGB) */
                           bool is_bgr,
                           const float *pcm_16k,
                           size_t n_samples,
                           uint32_t speaker_id,
                           q4_av_burst_result_t *out_res);

/* Apply attributed speaker burst results onto diarized turns (by speaker_id). */
void q4_av_bind_turns_with_bursts(q4_av_turn_t *turns,
                                  uint32_t n_turns,
                                  const q4_av_burst_result_t *bursts,
                                  uint32_t n_bursts);

#ifdef __cplusplus
}
#endif

#endif /* Q4_AV_VISUAL_ASD_H */
