/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_av_ced_tiny.h — Pure-C11 Clean-Room CED-Tiny Audio Event Tagger &
 *                    Speech-VAD Gate (Q4AU v1, Apache-2.0 weights)
 *
 * Zero external runtime dependencies, zero hardcoded shapes/labels.
 * All dimensions, filterbanks, folded init_bn parameters, class names,
 * and curated event allowlist/alert IDs are loaded from the Q4AU v1 pack.
 */

#ifndef Q4_AV_CED_TINY_H
#define Q4_AV_CED_TINY_H

#include "q4_audio_format.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_av_ced_ctx_s q4_av_ced_ctx_t;

typedef struct q4_av_event_span_s {
    uint32_t start_ms;
    uint32_t end_ms;
    uint32_t class_id;
    float    score;
    bool     is_alert;
    char     label[64];
} q4_av_event_span_t;

typedef struct q4_av_ced_window_s {
    uint32_t start_ms;
    uint32_t end_ms;
    float    speech_prob;
    uint32_t top_event_id;
    float    top_event_score;
} q4_av_ced_window_t;

typedef struct q4_av_ced_scan_result_s {
    q4_av_ced_window_t *windows;
    uint32_t            n_windows;
    q4_av_event_span_t *events;
    uint32_t            n_events;
} q4_av_ced_scan_result_t;

int  q4_av_ced_open(const char *q4aud_path,
                    bool verify_sha256,
                    int n_threads,
                    q4_av_ced_ctx_t **out_ctx,
                    char *err_buf,
                    size_t err_cap);
void q4_av_ced_close(q4_av_ced_ctx_t *ctx);

uint32_t    q4_av_ced_num_classes(const q4_av_ced_ctx_t *ctx);
uint32_t    q4_av_ced_speech_class_id(const q4_av_ced_ctx_t *ctx);
float       q4_av_ced_speech_vad_threshold(const q4_av_ced_ctx_t *ctx);
const char *q4_av_ced_label(const q4_av_ced_ctx_t *ctx, uint32_t class_id);
bool        q4_av_ced_is_allowlisted(const q4_av_ced_ctx_t *ctx, uint32_t class_id);
bool        q4_av_ced_is_alert(const q4_av_ced_ctx_t *ctx, uint32_t class_id);

/* Run single-window CED-Tiny inference on 16 kHz mono FP32 PCM.
 * out_logits_opt (length >= n_classes) receives raw pre-sigmoid logits if non-NULL.
 * out_probs_opt  (length >= n_classes) receives sigmoid probabilities if non-NULL. */
int  q4_av_ced_infer_window(const q4_av_ced_ctx_t *ctx,
                            const float *pcm_16k,
                            size_t n_samples,
                            float *out_logits_opt,
                            float *out_probs_opt);

/* Sliding-window acoustic event scan & Speech-VAD mask extraction over a full clip.
 * window_ms=0 defaults to 3000 ms; hop_ms=0 defaults to 1500 ms. */
int  q4_av_ced_scan_audio(const q4_av_ced_ctx_t *ctx,
                          const float *pcm_16k,
                          size_t n_samples,
                          uint32_t window_ms,
                          uint32_t hop_ms,
                          q4_av_ced_scan_result_t *out_res);
void q4_av_ced_scan_result_free(q4_av_ced_scan_result_t *res);

/* Evaluate interpolated Speech-VAD probability at [start_ms, end_ms] from scan result. */
float q4_av_ced_speech_prob_in_span(const q4_av_ced_scan_result_t *scan,
                                    uint32_t start_ms,
                                    uint32_t end_ms);

#ifdef __cplusplus
}
#endif

#endif /* Q4_AV_CED_TINY_H */
