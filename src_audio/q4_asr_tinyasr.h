/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_asr_tinyasr.h — Clean-Room Pure ISO C11 TelegramMessenger/TinyASR
 *                    (Zipformer2-TDT, 12 Arabic Dialects, Apache-2.0)
 *                    Q4AU v1 (model_kind = 11) Runtime API
 *
 * Zero external runtime dependencies (no Rust, no ONNX Runtime, no C++).
 * Reuses q4_audio_loader.c / q4_audio_dsp.c primitives and emits standard
 * q4_asr_result_t (freed via q4_asr_result_free).
 */

#ifndef Q4_ASR_TINYASR_H
#define Q4_ASR_TINYASR_H

#include "q4_audio_format.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_asr_tinyasr_ctx_s q4_asr_tinyasr_ctx_t;

int  q4_asr_tinyasr_open(const char *q4aud_path,
                         bool verify_sha256,
                         int n_threads,
                         q4_asr_tinyasr_ctx_t **out_ctx,
                         char *err_buf,
                         size_t err_cap);

/* Open TinyASR from an already-opened (and SHA-256 verified) Q4AU file handle,
 * eliminating TOCTOU re-open windows. On Q4_AUD_OK, *out_ctx takes ownership of f
 * (closed by q4_asr_tinyasr_close); on error, caller retains ownership of f. */
int  q4_asr_tinyasr_open_from_file(q4_audio_file_t *f,
                                   int n_threads,
                                   q4_asr_tinyasr_ctx_t **out_ctx,
                                   char *err_buf,
                                   size_t err_cap);

void q4_asr_tinyasr_close(q4_asr_tinyasr_ctx_t *ctx);

/* Configure persistent Aho-Corasick context-phrase / hotword biasing (#208).
 * Pass hotwords_csv_opt = NULL or "" to clear biasing.
 * boost_score <= 0.0f selects default (1.3f); clamped to (0.0f, 10.0f]. */
int  q4_asr_tinyasr_set_hotwords(q4_asr_tinyasr_ctx_t *ctx,
                                 const char *hotwords_csv_opt,
                                 float boost_score);

/* Transcribe mono FP32 PCM (in [-1.0, +1.0]) at arbitrary sample_rate.
 * lang_hint_opt accepts dialect tags ("ar", "ar-EG", "ar-Gulf", ..., "auto")
 * and optional inline hotwords ";hotwords=w1|w2;hw_score=1.5".
 * Caller frees out_res via q4_asr_result_free(out_res). */
int  q4_asr_tinyasr_transcribe_f32(q4_asr_tinyasr_ctx_t *ctx,
                                   const float *pcm,
                                   size_t n_samples,
                                   uint32_t sample_rate,
                                   const char *lang_hint_opt,
                                   q4_asr_result_t *out_res);

int  q4_asr_tinyasr_transcribe_pcm16(q4_asr_tinyasr_ctx_t *ctx,
                                     const int16_t *pcm16,
                                     size_t n_samples,
                                     uint32_t sample_rate,
                                     const char *lang_hint_opt,
                                     q4_asr_result_t *out_res);

int  q4_asr_tinyasr_transcribe_wav(q4_asr_tinyasr_ctx_t *ctx,
                                   const char *wav_path,
                                   const char *lang_hint_opt,
                                   q4_asr_result_t *out_res);

#ifdef __cplusplus
}
#endif

#endif /* Q4_ASR_TINYASR_H */
