/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_engine.c — Unified Pure-C11 Offline Bilingual Audio Engine Wrapper
 *                     (Cohere Transcribe 2.0 / 2.0 Nano ASR + Full-Duplex VAD).
 *
 * Native C TTS engines (OpenRAIL-M Supertonic-3, Audar, SILMA) and legacy Qwen3-ASR
 * were removed in Harmony v5.0; TTS uses Android native offline TextToSpeech.
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"
#include "q4_audio_pipeline.h"
#include "q4_asr_tinyasr.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * 1. ASR Context Wrapper (Cohere Transcribe 2.0 / 2.0 Nano & TinyASR Arabic)
 * ========================================================================= */

struct q4_asr_ctx_s {
    uint32_t              model_kind;
    q4_audio_file_t      *file;
    q4_asr_cohere2_ctx_t *cohere2;
    q4_asr_tinyasr_ctx_t *tinyasr;
    uint32_t              sample_rate;
    int                   n_threads;
};

int q4_asr_open(const char *q4aud_path, bool verify_sha256, int n_threads,
                q4_asr_ctx_t **out_ctx, char *err_buf, size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!q4aud_path || !out_ctx) return Q4_AUD_ERR_ARG;

    q4_audio_file_t *f = NULL;
    int rc = q4_aud_file_open(q4aud_path, verify_sha256, &f, err_buf, err_cap);
    if (rc != Q4_AUD_OK) return rc;
    if (f->hdr.model_kind != (uint32_t)Q4_AUD_MODEL_COHERE_ASR2 &&
        f->hdr.model_kind != (uint32_t)Q4_AUD_MODEL_TINYASR) {
        q4_aud_file_close(f);
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "q4_asr_open: expected Cohere Transcribe 2.0 (model_kind=3) or TinyASR (model_kind=11)");
        }
        return Q4_AUD_ERR_FORMAT;
    }

    q4_asr_ctx_t *ctx = (q4_asr_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        q4_aud_file_close(f);
        return Q4_AUD_ERR_OOM;
    }
    ctx->model_kind  = f->hdr.model_kind;
    ctx->sample_rate = f->hdr.sample_rate ? f->hdr.sample_rate : 16000u;
    ctx->n_threads   = (n_threads > 0) ? n_threads : 4;

    if (ctx->model_kind == (uint32_t)Q4_AUD_MODEL_TINYASR) {
        /* Transfer ownership of already-verified file handle directly (zero TOCTOU re-open). */
        ctx->file = f;
        rc = q4_asr_tinyasr_open_from_file(f, ctx->n_threads, &ctx->tinyasr, err_buf, err_cap);
        if (rc != Q4_AUD_OK) {
            ctx->file = NULL;
            q4_aud_file_close(f);
            free(ctx);
            return rc;
        }
        *out_ctx = ctx;
        return Q4_AUD_OK;
    }

    ctx->file = f;
    rc = q4_asr_cohere2_open_from_file(f, ctx->n_threads, &ctx->cohere2, err_buf, err_cap);
    if (rc != Q4_AUD_OK) {
        ctx->file = NULL;
        q4_aud_file_close(f);
        free(ctx);
        return rc;
    }
    *out_ctx = ctx;
    return Q4_AUD_OK;
}

void q4_asr_close(q4_asr_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->cohere2) {
        q4_asr_cohere2_close(ctx->cohere2);
        ctx->cohere2 = NULL;
        ctx->file    = NULL; /* closed by cohere2_close */
    } else if (ctx->tinyasr) {
        q4_asr_tinyasr_close(ctx->tinyasr);
        ctx->tinyasr = NULL;
        ctx->file    = NULL;
    } else if (ctx->file) {
        q4_aud_file_close(ctx->file);
        ctx->file = NULL;
    }
    free(ctx);
}

const char *q4_asr_model_name(const q4_asr_ctx_t *ctx) {
    if (!ctx) return "Cohere-Transcribe-2.0-Nano";
    if (ctx->tinyasr) return "TelegramMessenger-TinyASR-Arabic";
    if (ctx->cohere2) return q4_asr_cohere2_model_name(ctx->cohere2);
    return "Cohere-Transcribe-2.0-Nano";
}

bool q4_asr_get_cohere2_geom(const q4_asr_ctx_t *ctx, q4_asr_cohere2_geom_t *out_geom) {
    if (!ctx || !ctx->cohere2 || !out_geom) return false;
    return q4_asr_cohere2_get_geom(ctx->cohere2, out_geom);
}

int q4_asr_set_hotwords(q4_asr_ctx_t *ctx,
                        const char *hotwords_csv_opt,
                        float boost_score) {
    if (!ctx) return Q4_AUD_ERR_ARG;
    if (ctx->tinyasr) return q4_asr_tinyasr_set_hotwords(ctx->tinyasr, hotwords_csv_opt, boost_score);
    if (ctx->cohere2) return q4_asr_cohere2_set_hotwords(ctx->cohere2, hotwords_csv_opt, boost_score);
    return Q4_AUD_ERR_ARG;
}

void q4_asr_result_free(q4_asr_result_t *res) {
    if (!res) return;
    free(res->text);
    if (res->segments) {
        for (uint32_t i = 0u; i < res->n_segments; i++) {
            free(res->segments[i].text);
        }
        free(res->segments);
    }
    memset(res, 0, sizeof(*res));
}

/* =========================================================================
 * 2. Monotonic VAD-Weighted Word Timestamp Alignment
 * ========================================================================= */

static uint32_t asr_cdf_mass_to_ms(const double *cdf,
                                   size_t n_frames,
                                   uint32_t dur_ms,
                                   double target_mass,
                                   bool is_end) {
    if (n_frames == 0u || dur_ms == 0u) return 0u;
    const double total = cdf[n_frames];
    if (total <= 1e-12) return is_end ? dur_ms : 0u;

    if (!is_end && target_mass <= 1e-12) {
        for (size_t f = 0u; f < n_frames; f++) {
            if (cdf[f + 1u] > cdf[f] + 1e-12) {
                uint32_t ms = (uint32_t)llround(((double)f / (double)n_frames) * (double)dur_ms);
                return (ms <= dur_ms) ? ms : dur_ms;
            }
        }
        return 0u;
    }
    if (is_end && target_mass >= total - 1e-12) {
        for (size_t f = n_frames; f > 0u; f--) {
            if (cdf[f] > cdf[f - 1u] + 1e-12) {
                uint32_t ms = (uint32_t)llround(((double)f / (double)n_frames) * (double)dur_ms);
                return (ms <= dur_ms) ? ms : dur_ms;
            }
        }
        return dur_ms;
    }

    for (size_t f = 0u; f < n_frames; f++) {
        const double dm = cdf[f + 1u] - cdf[f];
        if (dm <= 1e-12) continue;
        if (target_mass <= cdf[f + 1u] + 1e-12) {
            double sub = (target_mass - cdf[f]) / dm;
            if (sub < 0.0) sub = 0.0;
            if (sub > 1.0) sub = 1.0;
            uint32_t ms = (uint32_t)llround((((double)f + sub) / (double)n_frames) * (double)dur_ms);
            return (ms <= dur_ms) ? ms : dur_ms;
        }
    }
    return dur_ms;
}

static uint32_t asr_count_utf8_codepoints(const char *s, size_t len) {
    uint32_t cp = 0u;
    for (size_t i = 0u; i < len; i++) {
        if (((uint8_t)s[i] & 0xC0u) != 0x80u) cp++;
    }
    return (cp > 0u) ? cp : 1u;
}

int q4_asr_build_vad_segments(const float *pcm,
                              size_t n_samples,
                              uint32_t sample_rate,
                              uint32_t offset_ms,
                              const char *text,
                              q4_asr_segment_t **out_segments,
                              uint32_t *out_n_segments) {
    if (!out_segments || !out_n_segments) return Q4_AUD_ERR_ARG;
    *out_segments   = NULL;
    *out_n_segments = 0u;
    if (!text || !text[0] || !pcm || n_samples == 0u || sample_rate < 4000u) {
        return Q4_AUD_OK;
    }

    uint32_t n_words = 0u;
    for (const char *p = text; *p; ) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        n_words++;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
    }
    if (n_words == 0u) return Q4_AUD_OK;

    q4_asr_segment_t *segs = (q4_asr_segment_t *)calloc(n_words, sizeof(*segs));
    double *word_w = (double *)malloc((size_t)n_words * sizeof(double));
    if (!segs || !word_w) {
        free(segs); free(word_w);
        return Q4_AUD_ERR_OOM;
    }

    double total_w = 0.0;
    uint32_t wi = 0u;
    for (const char *p = text; *p && wi < n_words; ) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        const char *ws = p;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
        const size_t wlen = (size_t)(p - ws);
        segs[wi].text = (char *)malloc(wlen + 1u);
        if (!segs[wi].text) {
            for (uint32_t k = 0u; k < wi; k++) free(segs[k].text);
            free(segs); free(word_w);
            return Q4_AUD_ERR_OOM;
        }
        memcpy(segs[wi].text, ws, wlen);
        segs[wi].text[wlen] = '\0';
        word_w[wi] = (double)asr_count_utf8_codepoints(ws, wlen);
        total_w += word_w[wi];
        wi++;
    }

    const uint32_t dur_ms = (uint32_t)llround(((double)n_samples * 1000.0) / (double)sample_rate);
    size_t hop = (size_t)(sample_rate / 50u);
    if (hop == 0u) hop = 1u;
    if (hop > 4096u) hop = 4096u;
    const size_t n_frames = (n_samples + hop - 1u) / hop;

    float  *rms_buf = (float  *)malloc(n_frames * sizeof(float));
    float  *vad_buf = (float  *)malloc(n_frames * sizeof(float));
    float  *act_buf = (float  *)malloc(n_frames * sizeof(float));
    double *cdf     = (double *)malloc((n_frames + 1u) * sizeof(double));
    if (!rms_buf || !vad_buf || !act_buf || !cdf) {
        free(rms_buf); free(vad_buf); free(act_buf); free(cdf);
        for (uint32_t k = 0u; k < n_words; k++) free(segs[k].text);
        free(segs); free(word_w);
        return Q4_AUD_ERR_OOM;
    }

    q4_aud_vad_state_t vad;
    q4_vad_init(&vad);
    int16_t f16[4096];
    float max_rms = 0.0f;

    for (size_t f = 0u; f < n_frames; f++) {
        const size_t s0   = f * hop;
        const size_t flen = (s0 + hop <= n_samples) ? hop : (n_samples - s0);
        double sum_sq = 0.0;
        for (size_t i = 0u; i < flen; i++) {
            float v = pcm[s0 + i];
            if (!isfinite(v)) v = 0.0f;
            sum_sq += (double)v * (double)v;
            if (v < -1.0f) v = -1.0f;
            if (v >  1.0f) v =  1.0f;
            f16[i] = (int16_t)lrintf(v * 32767.0f);
        }
        const float rms = (flen > 0u) ? (float)sqrt(sum_sq / (double)flen) : 0.0f;
        rms_buf[f] = rms;
        if (rms > max_rms) max_rms = rms;
        vad_buf[f] = q4_vad_step(&vad, f16, flen, sample_rate);
    }

    cdf[0] = 0.0;
    for (size_t f = 0u; f < n_frames; f++) {
        const float e_norm = (max_rms > 1e-5f) ? fminf(1.0f, rms_buf[f] / max_rms) : 0.0f;
        const float a = (vad_buf[f] > e_norm) ? vad_buf[f] : e_norm;
        act_buf[f] = a;
        const bool is_active = (e_norm >= 0.18f) || (e_norm >= 0.08f && vad_buf[f] >= 0.35f);
        const double w = is_active ? (0.25 + 0.75 * (double)a) : 0.0;
        cdf[f + 1u] = cdf[f] + w;
    }

    bool has_speech_mass = (cdf[n_frames] > 1e-6);
    if (!has_speech_mass) {
        for (size_t f = 0u; f < n_frames; f++) cdf[f + 1u] = (double)(f + 1u);
    }
    const double total_mass = cdf[n_frames];

    double cum_w = 0.0;
    uint32_t prev_end = 0u;
    for (uint32_t k = 0u; k < n_words; k++) {
        const double m0 = (total_w > 0.0) ? ((cum_w / total_w) * total_mass) : 0.0;
        cum_w += word_w[k];
        const double m1 = (total_w > 0.0) ? ((cum_w / total_w) * total_mass) : total_mass;

        uint32_t s_ms = asr_cdf_mass_to_ms(cdf, n_frames, dur_ms, m0, false);
        uint32_t e_ms = asr_cdf_mass_to_ms(cdf, n_frames, dur_ms, m1, true);
        if (s_ms < prev_end) s_ms = prev_end;
        if (s_ms > dur_ms)   s_ms = dur_ms;
        if (e_ms < s_ms)     e_ms = s_ms;
        if (e_ms > dur_ms)   e_ms = dur_ms;
        prev_end = e_ms;

        size_t f0 = (dur_ms > 0u) ? (size_t)(((uint64_t)s_ms * (uint64_t)n_frames) / (uint64_t)dur_ms) : 0u;
        size_t f1 = (dur_ms > 0u) ? (size_t)(((uint64_t)e_ms * (uint64_t)n_frames + (uint64_t)dur_ms - 1u) / (uint64_t)dur_ms) : n_frames;
        if (f0 >= n_frames) f0 = n_frames - 1u;
        if (f1 <= f0)       f1 = f0 + 1u;
        if (f1 > n_frames)  f1 = n_frames;
        double a_sum = 0.0;
        for (size_t f = f0; f < f1; f++) a_sum += (double)act_buf[f];
        float mean_a = (float)(a_sum / (double)(f1 - f0));
        if (mean_a < 0.0f) mean_a = 0.0f;
        if (mean_a > 1.0f) mean_a = 1.0f;
        float conf = has_speech_mass ? (0.55f + 0.40f * mean_a) : 0.50f;
        if (conf > 1.0f) conf = 1.0f;

        segs[k].start_ms = offset_ms + s_ms;
        segs[k].end_ms   = offset_ms + e_ms;
        segs[k].conf     = conf;
    }

    free(rms_buf); free(vad_buf); free(act_buf); free(cdf); free(word_w);
    *out_segments   = segs;
    *out_n_segments = n_words;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 3. ASR Transcription & Incremental Streaming
 * ========================================================================= */

static int asr_transcribe_f32_core(q4_asr_ctx_t *ctx,
                                   float *pcm_in_owned,
                                   size_t n_in,
                                   uint32_t sr_in,
                                   const char *lang_hint_opt,
                                   uint64_t t0,
                                   q4_asr_result_t *out_res) {
    if (!ctx || (!ctx->cohere2 && !ctx->tinyasr)) {
        free(pcm_in_owned);
        return Q4_AUD_ERR_ARG;
    }
    for (size_t i = 0u; i < n_in; i++) {
        if (!isfinite(pcm_in_owned[i])) pcm_in_owned[i] = 0.0f;
    }
    float *pcm16k = pcm_in_owned;
    size_t n16k   = n_in;

    if (sr_in != ctx->sample_rate) {
        float *rs = NULL;
        size_t rn = 0u;
        int rc = q4_aud_resample_linear(pcm_in_owned, n_in, sr_in, ctx->sample_rate, &rs, &rn);
        free(pcm_in_owned);
        if (rc != Q4_AUD_OK) return rc;
        pcm16k = rs;
        n16k   = rn;
    }
    int rc = ctx->tinyasr
           ? q4_asr_tinyasr_transcribe_f32(ctx->tinyasr, pcm16k, n16k, ctx->sample_rate,
                                           lang_hint_opt, out_res)
           : q4_asr_cohere2_transcribe_f32(ctx->cohere2, pcm16k, n16k, lang_hint_opt, t0, out_res);
    free(pcm16k);
    return rc;
}

int q4_asr_transcribe_wav(q4_asr_ctx_t *ctx,
                          const char *wav_path,
                          const char *lang_hint_opt,
                          q4_asr_result_t *out_res) {
    if (!ctx || !wav_path || !wav_path[0] || !out_res) return Q4_AUD_ERR_ARG;
    memset(out_res, 0, sizeof(*out_res));
    const uint64_t t0 = q4_aud_now_ns();

    q4_aud_wav_t wav;
    int rc = q4_aud_wav_read_mono(wav_path, &wav);
    if (rc != Q4_AUD_OK) return rc;

    return asr_transcribe_f32_core(ctx, wav.samples, wav.n_samples, wav.sample_rate,
                                   lang_hint_opt, t0, out_res);
}

int q4_asr_transcribe_pcm16(q4_asr_ctx_t *ctx,
                            const int16_t *pcm16,
                            size_t n_samples,
                            uint32_t sample_rate,
                            const char *lang_hint_opt,
                            q4_asr_result_t *out_res) {
    if (!ctx || !pcm16 || n_samples == 0u || sample_rate < 4000u || sample_rate > 192000u || !out_res) {
        return Q4_AUD_ERR_ARG;
    }
    memset(out_res, 0, sizeof(*out_res));
    const uint64_t t0 = q4_aud_now_ns();

    if (n_samples > (SIZE_MAX / 2u) / sizeof(float)) return Q4_AUD_ERR_OOM;
    float *f32 = (float *)malloc(n_samples * sizeof(float));
    if (!f32) return Q4_AUD_ERR_OOM;
    const float scale = 1.0f / 32768.0f;
    for (size_t i = 0u; i < n_samples; i++) f32[i] = (float)pcm16[i] * scale;

    return asr_transcribe_f32_core(ctx, f32, n_samples, sample_rate,
                                   lang_hint_opt, t0, out_res);
}

struct q4_asr_stream_s {
    q4_asr_ctx_t            *ctx;
    q4_asr_cohere2_stream_t *coh2_stream;
    q4_asr_stream_cfg_t      cfg;
    char                     lang_hint_buf[2048];
    bool                     has_lang_hint;
    int16_t                 *pcm16_buf;
    size_t                   pcm16_len;
    size_t                   pcm16_cap;
    size_t                   samples_fed;
    size_t                   last_partial_samples;
    bool                     finished;
};

void q4_asr_stream_cfg_default(q4_asr_stream_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->sample_rate   = 16000u;
    cfg->mode          = Q4_ASR_STREAM_MODE_CHUNKED;
    cfg->chunk_ms      = 1600u;
    cfg->left_ctx_ms   = 320u;
    cfg->right_ctx_ms  = 160u;
    cfg->lang_hint_opt = NULL;
}

int q4_asr_stream_begin(q4_asr_ctx_t *ctx,
                        const q4_asr_stream_cfg_t *cfg_opt,
                        q4_asr_stream_t **out_stream) {
    if (out_stream) *out_stream = NULL;
    if (!ctx || !out_stream) return Q4_AUD_ERR_ARG;

    q4_asr_stream_cfg_t cfg;
    q4_asr_stream_cfg_default(&cfg);
    if (cfg_opt) {
        if (cfg_opt->sample_rate != 0u) {
            if (cfg_opt->sample_rate < 4000u || cfg_opt->sample_rate > 192000u) return Q4_AUD_ERR_ARG;
            cfg.sample_rate = cfg_opt->sample_rate;
        }
        if (cfg_opt->mode != Q4_ASR_STREAM_MODE_EXACT && cfg_opt->mode != Q4_ASR_STREAM_MODE_CHUNKED) {
            return Q4_AUD_ERR_ARG;
        }
        cfg.mode = cfg_opt->mode;
        if (cfg_opt->chunk_ms > 0u)     cfg.chunk_ms     = cfg_opt->chunk_ms;
        if (cfg_opt->left_ctx_ms > 0u)  cfg.left_ctx_ms  = cfg_opt->left_ctx_ms;
        if (cfg_opt->right_ctx_ms > 0u) cfg.right_ctx_ms = cfg_opt->right_ctx_ms;
        cfg.lang_hint_opt       = cfg_opt->lang_hint_opt;
        cfg.partial_interval_ms = cfg_opt->partial_interval_ms;
        cfg.partial_cb          = cfg_opt->partial_cb;
        cfg.partial_user        = cfg_opt->partial_user;
    }

    q4_asr_stream_t *st = (q4_asr_stream_t *)calloc(1u, sizeof(*st));
    if (!st) return Q4_AUD_ERR_OOM;
    st->ctx = ctx;
    st->cfg = cfg;
    if (cfg.lang_hint_opt && cfg.lang_hint_opt[0]) {
        snprintf(st->lang_hint_buf, sizeof(st->lang_hint_buf), "%s", cfg.lang_hint_opt);
        st->has_lang_hint     = true;
        st->cfg.lang_hint_opt = st->lang_hint_buf;
    }

    if (ctx->cohere2 && !(cfg.mode == Q4_ASR_STREAM_MODE_EXACT && cfg.sample_rate != 16000u)) {
        int rc = q4_asr_cohere2_stream_begin(ctx->cohere2, &st->cfg, &st->coh2_stream);
        if (rc != Q4_AUD_OK) {
            free(st);
            return rc;
        }
    }

    *out_stream = st;
    return Q4_AUD_OK;
}

int q4_asr_stream_feed_pcm16(q4_asr_stream_t *st,
                             const int16_t *pcm16,
                             size_t n_samples) {
    if (!st || st->finished) return Q4_AUD_ERR_ARG;
    if (n_samples == 0u) return Q4_AUD_OK;
    if (!pcm16) return Q4_AUD_ERR_ARG;

    if (st->coh2_stream) {
        if (n_samples > (SIZE_MAX / 2u) / sizeof(float)) return Q4_AUD_ERR_OOM;
        float *f32 = (float *)malloc(n_samples * sizeof(float));
        if (!f32) return Q4_AUD_ERR_OOM;
        const float scale = 1.0f / 32768.0f;
        for (size_t i = 0u; i < n_samples; i++) f32[i] = (float)pcm16[i] * scale;

        int rc = Q4_AUD_OK;
        if (st->cfg.sample_rate != 16000u) {
            float *rs = NULL;
            size_t rn = 0u;
            rc = q4_aud_resample_linear(f32, n_samples, st->cfg.sample_rate, 16000u, &rs, &rn);
            free(f32);
            if (rc != Q4_AUD_OK) return rc;
            rc = q4_asr_cohere2_stream_feed_f32(st->coh2_stream, rs, rn);
            free(rs);
            if (rc == Q4_AUD_OK) st->samples_fed += (uint64_t)n_samples;
            return rc;
        }
        rc = q4_asr_cohere2_stream_feed_f32(st->coh2_stream, f32, n_samples);
        free(f32);
        if (rc == Q4_AUD_OK) st->samples_fed += (uint64_t)n_samples;
        return rc;
    }

    const size_t max_elems = (SIZE_MAX / 2u) / sizeof(int16_t);
    if (n_samples > max_elems || st->pcm16_len > max_elems - n_samples) {
        return Q4_AUD_ERR_OOM;
    }
    const size_t need = st->pcm16_len + n_samples;
    if (need > st->pcm16_cap) {
        size_t ncap = (st->pcm16_cap > 0u) ? st->pcm16_cap : 16384u;
        if (ncap > max_elems) ncap = max_elems;
        while (ncap < need) {
            ncap = (ncap <= max_elems / 2u) ? (ncap * 2u) : need;
        }
        int16_t *nb = (int16_t *)realloc(st->pcm16_buf, ncap * sizeof(int16_t));
        if (!nb) return Q4_AUD_ERR_OOM;
        st->pcm16_buf = nb;
        st->pcm16_cap = ncap;
    }
    memcpy(st->pcm16_buf + st->pcm16_len, pcm16, n_samples * sizeof(int16_t));
    st->pcm16_len += n_samples;
    st->samples_fed += (uint64_t)n_samples;

    if (st->ctx && st->ctx->tinyasr && st->cfg.partial_cb && st->cfg.partial_interval_ms > 0u) {
        const size_t step_samp = (size_t)(((uint64_t)st->cfg.partial_interval_ms *
                                           (uint64_t)st->cfg.sample_rate) / 1000ULL);
        if (step_samp > 0u && st->pcm16_len >= st->last_partial_samples + step_samp) {
            st->last_partial_samples = st->pcm16_len;
            q4_asr_result_t pres;
            memset(&pres, 0, sizeof(pres));
            if (q4_asr_tinyasr_transcribe_pcm16(st->ctx->tinyasr, st->pcm16_buf, st->pcm16_len,
                                                st->cfg.sample_rate,
                                                st->has_lang_hint ? st->lang_hint_buf : NULL,
                                                &pres) == Q4_AUD_OK) {
                const uint32_t audio_ms = (uint32_t)(((uint64_t)st->pcm16_len * 1000ULL) /
                                                     (uint64_t)st->cfg.sample_rate);
                st->cfg.partial_cb(pres.text ? pres.text : "", audio_ms, st->cfg.partial_user);
                q4_asr_result_free(&pres);
            }
        }
    }
    return Q4_AUD_OK;
}

int q4_asr_stream_peek_partial(q4_asr_stream_t *st,
                               char *out_buf,
                               size_t out_cap) {
    if (out_buf && out_cap > 0u) out_buf[0] = '\0';
    if (!st || !out_buf || out_cap == 0u || st->finished) return Q4_AUD_ERR_ARG;
    if (st->coh2_stream) {
        return q4_asr_cohere2_stream_peek_partial(st->coh2_stream, out_buf, out_cap);
    }
    if (st->ctx && st->ctx->tinyasr && st->pcm16_len > 0u) {
        q4_asr_result_t pres;
        memset(&pres, 0, sizeof(pres));
        int rc = q4_asr_tinyasr_transcribe_pcm16(st->ctx->tinyasr, st->pcm16_buf, st->pcm16_len,
                                                 st->cfg.sample_rate,
                                                 st->has_lang_hint ? st->lang_hint_buf : NULL,
                                                 &pres);
        if (rc == Q4_AUD_OK) {
            snprintf(out_buf, out_cap, "%s", pres.text ? pres.text : "");
            q4_asr_result_free(&pres);
        }
        return rc;
    }
    return Q4_AUD_OK;
}

int q4_asr_stream_finish(q4_asr_stream_t *st,
                         q4_asr_result_t *out_res,
                         q4_asr_stream_stats_t *out_stats_opt) {
    if (!st || !out_res || st->finished) return Q4_AUD_ERR_ARG;
    st->finished = true;
    memset(out_res, 0, sizeof(*out_res));
    if (out_stats_opt) memset(out_stats_opt, 0, sizeof(*out_stats_opt));

    if (st->coh2_stream) {
        return q4_asr_cohere2_stream_finish(st->coh2_stream, out_res, out_stats_opt);
    }

    const uint64_t t0 = q4_aud_now_ns();
    if (st->pcm16_len == 0u) {
        out_res->text = (char *)calloc(1u, 1u);
        if (!out_res->text) return Q4_AUD_ERR_OOM;
        snprintf(out_res->language, sizeof(out_res->language), "%.15s",
                 st->has_lang_hint ? st->lang_hint_buf : "auto");
        if (out_stats_opt) {
            out_stats_opt->samples_fed       = 0u;
            out_stats_opt->finish_latency_ms = (double)(q4_aud_now_ns() - t0) * 1e-6;
        }
        return Q4_AUD_OK;
    }

    int rc = q4_asr_transcribe_pcm16(st->ctx, st->pcm16_buf, st->pcm16_len,
                                     st->cfg.sample_rate,
                                     st->has_lang_hint ? st->lang_hint_buf : NULL,
                                     out_res);
    if (out_stats_opt) {
        out_stats_opt->samples_fed       = st->samples_fed;
        out_stats_opt->finish_latency_ms = (double)(q4_aud_now_ns() - t0) * 1e-6;
    }
    return rc;
}

void q4_asr_stream_destroy(q4_asr_stream_t *st) {
    if (!st) return;
    if (st->coh2_stream) q4_asr_cohere2_stream_destroy(st->coh2_stream);
    free(st->pcm16_buf);
    free(st);
}

/* =========================================================================
 * 4. Unified q4_audio_engine_t Lifecycle, Session VAD & Capabilities JSON
 * ========================================================================= */

int q4_audio_engine_open(const char *asr_path_opt,
                         const char *tts_path_opt,
                         bool verify_sha256,
                         int n_threads,
                         q4_audio_engine_t **out_eng,
                         char *err_buf,
                         size_t err_cap) {
    if (out_eng) *out_eng = NULL;
    if (!out_eng) return Q4_AUD_ERR_ARG;

    if (tts_path_opt && tts_path_opt[0]) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "q4_audio_engine_open: native C TTS models were removed in Harmony v5.0; "
                     "use Android native offline TextToSpeech");
        }
        return Q4_AUD_ERR_UNSUP;
    }

    q4_audio_engine_t *eng = (q4_audio_engine_t *)calloc(1u, sizeof(*eng));
    if (!eng) return Q4_AUD_ERR_OOM;
    eng->n_threads = (n_threads > 0) ? n_threads : 4;
    q4_vad_init(&eng->vad);

    pthread_mutex_t *mu = (pthread_mutex_t *)malloc(sizeof(pthread_mutex_t));
    if (!mu) { free(eng); return Q4_AUD_ERR_OOM; }
    pthread_mutex_init(mu, NULL);
    eng->vad_mutex = mu;

    if (asr_path_opt && asr_path_opt[0]) {
        int rc = q4_asr_open(asr_path_opt, verify_sha256, eng->n_threads, &eng->asr, err_buf, err_cap);
        if (rc != Q4_AUD_OK) { q4_audio_engine_close(eng); return rc; }
    }
    *out_eng = eng;
    return Q4_AUD_OK;
}

void q4_audio_engine_close(q4_audio_engine_t *eng) {
    if (!eng) return;
    q4_asr_close(eng->asr);
    q4_aud_scratch_release();
    if (eng->vad_mutex) {
        pthread_mutex_t *mu = (pthread_mutex_t *)eng->vad_mutex;
        pthread_mutex_destroy(mu);
        free(mu);
    }
    free(eng);
}

float q4_audio_engine_vad_step(q4_audio_engine_t *eng,
                               const int16_t *pcm16,
                               size_t n_samples,
                               uint32_t sample_rate) {
    if (!eng || !pcm16 || n_samples == 0u) return 0.0f;
    pthread_mutex_t *mu = (pthread_mutex_t *)eng->vad_mutex;
    if (mu) pthread_mutex_lock(mu);
    float prob = q4_vad_step(&eng->vad, pcm16, n_samples, sample_rate);
    if (mu) pthread_mutex_unlock(mu);
    return prob;
}

void q4_audio_engine_vad_reset(q4_audio_engine_t *eng) {
    if (!eng) return;
    pthread_mutex_t *mu = (pthread_mutex_t *)eng->vad_mutex;
    if (mu) pthread_mutex_lock(mu);
    q4_vad_reset(&eng->vad);
    if (mu) pthread_mutex_unlock(mu);
}

void q4_audio_engine_tts_abort(q4_audio_engine_t *eng) {
    (void)eng;
}

int q4_audio_engine_get_capabilities_json(const q4_audio_engine_t *eng,
                                          char *out_json,
                                          size_t cap) {
    if (!out_json || cap == 0u) return Q4_AUD_ERR_ARG;
    const bool has_asr = (eng && eng->asr != NULL);
    const int  n_th    = eng ? eng->n_threads : 4;
#if defined(__aarch64__)
    const unsigned long hc1 = getauxval(AT_HWCAP);
    const unsigned long hc2 = getauxval(AT_HWCAP2);
    const bool has_sdot    = ((hc1 & HWCAP_ASIMDDP) != 0UL);
    const bool has_i8mm    = ((hc2 & HWCAP2_I8MM)   != 0UL) && has_sdot;
    const bool has_svei8mm = ((hc1 & (1UL << 22))   != 0UL) &&
                             ((hc2 & (1UL << 9))    != 0UL) && has_i8mm;
    const char *abi        = "arm64-v8a";
    const char *backend    = has_svei8mm ? "arm64_svei8mm_smmla"
                           : (has_i8mm ? "arm64_i8mm_smmla"
                           : (has_sdot ? "arm64_neon_sdot" : "arm64_neon"));
    const char *neon       = "true";
    const char *sdot       = has_sdot ? "true" : "false";
    const char *i8mm       = has_i8mm ? "true" : "false";
    const char *svei8mm    = has_svei8mm ? "true" : "false";
#else
    const char *abi        = "host-cpu";
    const char *backend    = "host_cpu";
    const char *neon       = "false";
    const char *sdot       = "false";
    const char *i8mm       = "false";
    const char *svei8mm    = "false";
#endif
    const char *asr_model = q4_asr_model_name(eng ? eng->asr : NULL);
    int n = snprintf(out_json, cap,
                     "{\"engine\":\"harmony-audio\",\"format\":\"Q4AU\",\"version\":%u,"
                     "\"native_loaded\":true,\"backend\":\"%s\",\"abi\":\"%s\","
                     "\"neon\":%s,\"sdot\":%s,\"i8mm\":%s,\"svei8mm\":%s,\"q5_0_4x4\":true,\"fitq4_fwht64\":true,\"threads\":%d,"
                     "\"asr_ready\":%s,\"tts_ready\":false,"
                     "\"full_duplex_vad\":true,\"jni_exports\":15,"
                     "\"supertonic3\":false,\"smart_turn_v3\":true,\"eager_duplex\":true,"
                     "\"streaming_asr\":true,\"timestamped_segments\":true,"
                     "\"sample_rate_asr\":16000,\"aec_matched_rate\":16000,"
                     "\"asr_model\":\"%s\",\"tts_model\":\"android-offline-tts\","
                     "\"languages\":[\"ar\",\"en\"],\"tashkeel\":true}",
                     Q4_AUD_FORMAT_VERSION, backend, abi, neon, sdot, i8mm, svei8mm, n_th,
                     has_asr ? "true" : "false", asr_model);
    if (n > 0 && (size_t)n < cap) return Q4_AUD_OK;
    n = snprintf(out_json, cap,
                 "{\"engine\":\"harmony-audio\",\"format\":\"Q4AU\",\"version\":%u,"
                 "\"native_loaded\":true,\"backend\":\"%s\",\"abi\":\"%s\","
                 "\"neon\":%s,\"sdot\":%s,\"i8mm\":%s,\"threads\":%d,"
                 "\"asr_ready\":%s,\"tts_ready\":false,"
                 "\"full_duplex_vad\":true,"
                 "\"sample_rate_asr\":16000,\"asr_model\":\"%s\","
                 "\"languages\":[\"ar\",\"en\"]}",
                 Q4_AUD_FORMAT_VERSION, backend, abi, neon, sdot, i8mm, n_th,
                 has_asr ? "true" : "false", asr_model);
    return (n > 0 && (size_t)n < cap) ? Q4_AUD_OK : Q4_AUD_ERR_ARG;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
