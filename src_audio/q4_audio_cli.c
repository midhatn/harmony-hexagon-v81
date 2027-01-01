/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_cli.c — Standalone CLI for Harmony V8 Bare-Metal Offline Audio Superstack
 *                  (Qwen3-ASR / Cohere-ASR2 + Supertonic-3 44.1 kHz / Audar / SILMA TTS
 *                   + Smart Turn v3 INT8 + Eager Full-Duplex Turn-Taking)
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"
#include "q4_audio_pipeline.h"
#include "q4_eager_duplex.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s --asr <cohere.q4aud> --wav <in.wav> [--lang auto|ar|en] [--threads N]\n"
        "  %s --smart-turn <model.q4st> --wav <in.wav> [--eot-thresh 0.50] [--threads N]\n"
        "  %s --duplex-sim [--smart-turn <model.q4st>] [--wav <in.wav>] [--lang auto|ar|en] [--threads N]\n"
        "  %s --caps [--asr <model>] [--smart-turn <model>]\n",
        prog, prog, prog, prog);
}

typedef struct cli_duplex_obs_s {
    q4_duplex_engine_t *eng;
    uint64_t            events;
    uint64_t            spec_triggers;
    uint64_t            commits;
    uint64_t            cancels;
    uint64_t            barge_ins;
    size_t              playback_samples;
    bool                auto_feed_spec;
} cli_duplex_obs_t;

static void cli_duplex_event_cb(const q4_duplex_event_t *evt, void *user) {
    cli_duplex_obs_t *obs = (cli_duplex_obs_t *)user;
    if (!obs || !evt) return;
    obs->events++;
    if (evt->kind == Q4_DUPLEX_EVT_SPEC_ASR_TRIGGER)       obs->spec_triggers++;
    if (evt->kind == Q4_DUPLEX_EVT_COMMIT_PLAYBACK)        obs->commits++;
    if (evt->kind == Q4_DUPLEX_EVT_CANCEL_SPECULATION)     obs->cancels++;
    if (evt->kind == Q4_DUPLEX_EVT_INSTANT_BARGE_IN_ABORT) obs->barge_ins++;
    printf("[duplex-evt] kind=%s state=%s->%s gen=%llu eot=%.3f vad=%.3f turn_samp=%zu held=%zu barge_ms=%.2f\n",
           q4_duplex_event_name(evt->kind),
           q4_duplex_state_name(evt->prev_state),
           q4_duplex_state_name(evt->new_state),
           (unsigned long long)evt->generation_id,
           evt->eot_prob,
           evt->vad_prob,
           evt->turn_audio_samples,
           evt->held_pcm16_samples,
           evt->barge_in_latency_ms);
}

static void cli_duplex_playback_cb(const int16_t *pcm16,
                                   size_t n_samples,
                                   uint32_t sample_rate,
                                   uint64_t generation_id,
                                   bool is_final,
                                   void *user) {
    (void)pcm16;
    (void)sample_rate;
    (void)generation_id;
    (void)is_final;
    cli_duplex_obs_t *obs = (cli_duplex_obs_t *)user;
    if (obs) obs->playback_samples += n_samples;
}

static void cli_gen_speech_10ms(int16_t *dst, size_t n, uint64_t offset) {
    for (size_t i = 0u; i < n; i++) {
        const double t = (double)(offset + i) / 16000.0;
        const double v = 0.35 * (0.50 * sin(2.0 * M_PI * 300.0 * t)
                               + 0.30 * sin(2.0 * M_PI * 760.0 * t)
                               + 0.20 * sin(2.0 * M_PI * 1480.0 * t));
        long q = lrint(v * 32767.0);
        if (q >  32767L) q =  32767L;
        if (q < -32768L) q = -32768L;
        dst[i] = (int16_t)q;
    }
}

static int cli_run_duplex_sim(q4_smart_turn_ctx_t *st_ctx,
                              const char *wav_in,
                              const char *lang_hint) {
    q4_duplex_lang_profile_t lp = Q4_DUPLEX_LANG_DEFAULT;
    if (lang_hint && strncmp(lang_hint, "ar", 2) == 0)      lp = Q4_DUPLEX_LANG_ARABIC;
    else if (lang_hint && strncmp(lang_hint, "en", 2) == 0) lp = Q4_DUPLEX_LANG_ENGLISH;

    cli_duplex_obs_t obs;
    memset(&obs, 0, sizeof(obs));

    q4_duplex_cfg_t dcfg;
    q4_duplex_cfg_default(&dcfg, lp);
    dcfg.smart_turn_ctx     = st_ctx;
    dcfg.auto_cascade_spec  = true;
    dcfg.event_cb           = cli_duplex_event_cb;
    dcfg.playback_cb        = cli_duplex_playback_cb;
    dcfg.user               = &obs;

    q4_duplex_engine_t *deng = NULL;
    int rc = q4_duplex_create(&dcfg, &deng);
    if (rc != Q4_DUPLEX_OK || !deng) {
        fprintf(stderr, "[q4-audio] q4_duplex_create failed (rc=%d)\n", rc);
        return 1;
    }
    obs.eng = deng;

    if (wav_in && wav_in[0]) {
        q4_aud_wav_t wav;
        int wrc = q4_aud_wav_read_mono(wav_in, &wav);
        if (wrc != Q4_AUD_OK || !wav.samples) {
            fprintf(stderr, "[q4-audio] failed reading --wav %s (rc=%d)\n", wav_in, wrc);
            q4_duplex_destroy(deng);
            return 1;
        }
        float *pcm16k = wav.samples;
        size_t n16k   = wav.n_samples;
        if (wav.sample_rate != 16000u) {
            float *rs = NULL;
            size_t rn = 0u;
            int rrc = q4_aud_resample_linear(wav.samples, wav.n_samples, wav.sample_rate, 16000u, &rs, &rn);
            free(wav.samples);
            if (rrc != Q4_AUD_OK || !rs) {
                fprintf(stderr, "[q4-audio] resample to 16 kHz failed (rc=%d)\n", rrc);
                q4_duplex_destroy(deng);
                return 1;
            }
            pcm16k = rs;
            n16k   = rn;
        }
        const size_t hop = 160u; /* 10 ms @ 16 kHz */
        for (size_t off = 0u; off < n16k; off += hop) {
            const size_t take = (n16k - off < hop) ? (n16k - off) : hop;
            (void)q4_duplex_push_audio_f32(deng, pcm16k + off, take, 16000u);
        }
        free(pcm16k);
    } else {
        /* Deterministic 2-scenario eager full-duplex simulation:
         *   A: speech (400 ms) -> pause (240 ms) -> eager speculate -> resume speech (160 ms) -> cancel
         *   B: silence (950 ms) -> commit -> simulated held playback -> user barge-in (180 ms) */
        int16_t sp[160];
        int16_t sil[160];
        memset(sil, 0, sizeof(sil));
        uint64_t samp_off = 0u;

        /* Scenario A: speech -> pause speculate -> hold Clause-1 -> resume speech cancel */
        for (int f = 0; f < 40; f++) {
            cli_gen_speech_10ms(sp, 160u, samp_off);
            samp_off += 160u;
            (void)q4_duplex_push_audio_pcm16(deng, sp, 160u, 16000u);
        }
        for (int f = 0; f < 60 && q4_duplex_get_state(deng) != Q4_DUPLEX_STATE_PAUSE_SPECULATE; f++) {
            (void)q4_duplex_push_audio_pcm16(deng, sil, 160u, 16000u);
        }
        if (q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_PAUSE_SPECULATE) {
            const uint64_t g = q4_duplex_get_generation(deng);
            int16_t clause1[480];
            for (size_t i = 0u; i < 480u; i++) clause1[i] = (int16_t)(1000 * ((i & 1u) ? 1 : -1));
            (void)q4_duplex_push_held_tts_pcm16(deng, g, clause1, 480u, false);
        }
        /* Resume user speech => triggers CANCEL_SPECULATION with zero audio leakage */
        for (int f = 0; f < 20; f++) {
            cli_gen_speech_10ms(sp, 160u, samp_off);
            samp_off += 160u;
            (void)q4_duplex_push_audio_pcm16(deng, sp, 160u, 16000u);
        }
        /* Scenario B: sustained pause -> COMMIT_SPEAK -> playback -> barge-in abort */
        for (int f = 0; f < 95; f++) {
            (void)q4_duplex_push_audio_pcm16(deng, sil, 160u, 16000u);
            if (q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_COMMIT_SPEAK) break;
        }
        if (q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_COMMIT_SPEAK) {
            const uint64_t g = q4_duplex_get_generation(deng);
            int16_t chunk[480];
            for (size_t i = 0u; i < 480u; i++) chunk[i] = (int16_t)(1200 * ((i & 1u) ? 1 : -1));
            (void)q4_duplex_push_held_tts_pcm16(deng, g, chunk, 480u, false);
        }
        for (int f = 0; f < 20; f++) {
            cli_gen_speech_10ms(sp, 160u, samp_off);
            samp_off += 160u;
            (void)q4_duplex_push_audio_pcm16(deng, sp, 160u, 16000u);
        }
    }

    q4_duplex_stats_t dst;
    q4_duplex_get_stats(deng, &dst);
    printf("duplex_sim ok state=%s gen=%llu frames=%llu spec=%llu commits=%llu cancels=%llu "
           "barge_ins=%llu discarded=%zu playback=%zu last_eot=%.3f smart_turn=%s\n",
           q4_duplex_state_name(dst.state),
           (unsigned long long)dst.generation_id,
           (unsigned long long)dst.frames_processed,
           (unsigned long long)dst.spec_triggers,
           (unsigned long long)dst.commits,
           (unsigned long long)dst.cancellations,
           (unsigned long long)dst.barge_ins,
           dst.held_samples_discarded,
           dst.playback_samples_emitted,
           dst.last_eot_prob,
           st_ctx ? "live_q4st" : "vad_fallback");

    q4_duplex_destroy(deng);
    return 0;
}

#if defined(__ANDROID__)
/* Standalone CLI single-threaded startup only (before any worker threads exist):
 * populate default read-only system/vendor FastRPC library search paths if unset. */
static void cli_configure_cdsp_env_single_threaded(void) {
    static const char *const k_sys = "/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp";
    const char *dir = getenv("HARMONY_AUDIO_DSP_LIB_DIR");
    if (!dir || !dir[0]) dir = getenv("HARMONY_DSP_LIB_DIR");
    const char *cur_c = getenv("CDSP_LIBRARY_PATH");
    const char *cur_a = getenv("ADSP_LIBRARY_PATH");
    char buf[1024];
    if (dir && dir[0]) {
        if (!cur_c || !cur_c[0]) {
            if (snprintf(buf, sizeof(buf), "%s;%s", dir, k_sys) < (int)sizeof(buf)) {
                (void)setenv("CDSP_LIBRARY_PATH", buf, 0);
            }
        }
        if (!cur_a || !cur_a[0]) {
            if (snprintf(buf, sizeof(buf), "%s;%s", dir, k_sys) < (int)sizeof(buf)) {
                (void)setenv("ADSP_LIBRARY_PATH", buf, 0);
            }
        }
    } else {
        if (!cur_c || !cur_c[0]) (void)setenv("CDSP_LIBRARY_PATH", k_sys, 0);
        if (!cur_a || !cur_a[0]) (void)setenv("ADSP_LIBRARY_PATH", k_sys, 0);
    }
}
#endif

int main(int argc, char **argv) {
#if defined(__ANDROID__)
    cli_configure_cdsp_env_single_threaded();
#endif
    const char *asr_path        = NULL;
    const char *smart_turn_path = NULL;
    const char *wav_in          = NULL;
    const char *lang_hint       = "auto";
    float       eot_thresh      = 0.50f;
    int         threads         = 4;
    bool        verify          = true;
    bool        duplex_sim      = false;
    bool        show_caps       = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--asr") == 0 && i + 1 < argc) {
            asr_path = argv[++i];
        } else if (strcmp(argv[i], "--smart-turn") == 0 && i + 1 < argc) {
            smart_turn_path = argv[++i];
        } else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) {
            wav_in = argv[++i];
        } else if (strcmp(argv[i], "--lang") == 0 && i + 1 < argc) {
            lang_hint = argv[++i];
        } else if (strcmp(argv[i], "--eot-thresh") == 0 && i + 1 < argc) {
            const char *arg = argv[++i];
            char *ep = NULL;
            eot_thresh = strtof(arg, &ep);
            if (!ep || ep == arg || *ep != '\0' || !(eot_thresh >= 0.0f && eot_thresh <= 1.0f) || !isfinite(eot_thresh)) {
                fprintf(stderr, "Invalid --eot-thresh value '%s' (must be finite in [0, 1])\n", arg);
                return 2;
            }
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--duplex-sim") == 0) {
            duplex_sim = true;
        } else if (strcmp(argv[i], "--no-verify") == 0) {
            verify = false;
        } else if (strcmp(argv[i], "--caps") == 0) {
            show_caps = true;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!show_caps && !asr_path && !smart_turn_path && !duplex_sim) {
        print_usage(argv[0]);
        return 2;
    }

    (void)q4_audio_npu_auto_acquire();

    q4_smart_turn_ctx_t *st_ctx = NULL;
    char err[256] = {0};
    if (smart_turn_path && smart_turn_path[0]) {
        int strc = q4_smart_turn_open(smart_turn_path, verify, threads, &st_ctx, err, sizeof(err));
        if (strc != Q4_DUPLEX_OK || !st_ctx) {
            fprintf(stderr, "[q4-audio] smart-turn open failed (rc=%d): %s\n", strc, err);
            q4_audio_npu_auto_release();
            return 1;
        }
    }

    q4_audio_engine_t *eng = NULL;
    if (show_caps || asr_path) {
        int rc = q4_audio_engine_open(asr_path, NULL, verify, threads, &eng, err, sizeof(err));
        if (rc != Q4_AUD_OK) {
            fprintf(stderr, "[q4-audio] open failed (rc=%d): %s\n", rc, err);
            q4_smart_turn_close(st_ctx);
            q4_audio_npu_auto_release();
            return 1;
        }
    }

    if (show_caps && eng) {
        char caps[1536];
        if (q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps)) == Q4_AUD_OK) {
            const size_t blen = strlen(caps);
            if (blen >= 2u && caps[blen - 1u] == '}' && strstr(caps, "\"npu_audio_hmx\"") == NULL) {
                const char *tag = q4_aud_npu_dispatch_available()
                                ? ",\"npu_audio_hmx\":true}"
                                : ",\"npu_audio_hmx\":false}";
                const size_t tlen = strlen(tag);
                if (blen - 1u + tlen < sizeof(caps)) {
                    memcpy(caps + blen - 1u, tag, tlen + 1u);
                }
            }
            printf("%s\n", caps);
        }
        if (st_ctx) {
            q4_smart_turn_geom_t sg;
            if (q4_smart_turn_get_geom(st_ctx, &sg)) {
                printf("{\"smart_turn_loaded\":true,\"sample_rate\":%u,\"n_mel_bins\":%u,"
                       "\"n_layers\":%u,\"d_model\":%u,\"max_audio_sec\":%u}\n",
                       sg.sample_rate, sg.n_mel_bins, sg.n_layers, sg.d_model, sg.max_audio_sec);
            }
        }
    }

    int exit_rc = 0;

    if (asr_path && wav_in && eng) {
        q4_asr_result_t res;
        int rc = q4_asr_transcribe_wav(eng->asr, wav_in, lang_hint, &res);
        if (rc != Q4_AUD_OK) {
            fprintf(stderr, "[q4-audio] transcribe failed (rc=%d)\n", rc);
            exit_rc = 1;
            goto cli_cleanup;
        }
        printf("language=%s audio_sec=%.3f elapsed_ms=%.2f rtf=%.4f tokens=%u segments=%u\n%s\n",
               res.language, res.audio_sec, res.elapsed_ms, res.rtf, res.n_tokens,
               res.n_segments, res.text ? res.text : "");
        q4_asr_result_free(&res);
    }

    if (st_ctx && wav_in && !duplex_sim) {
        q4_aud_wav_t wav;
        int wrc = q4_aud_wav_read_mono(wav_in, &wav);
        if (wrc != Q4_AUD_OK || !wav.samples) {
            fprintf(stderr, "[q4-audio] smart-turn read wav failed (rc=%d)\n", wrc);
            exit_rc = 1;
            goto cli_cleanup;
        }
        float *pcm16k = wav.samples;
        size_t n16k   = wav.n_samples;
        if (wav.sample_rate != 16000u) {
            float *rs = NULL;
            size_t rn = 0u;
            int rrc = q4_aud_resample_linear(wav.samples, wav.n_samples, wav.sample_rate, 16000u, &rs, &rn);
            free(wav.samples);
            if (rrc != Q4_AUD_OK || !rs) {
                fprintf(stderr, "[q4-audio] smart-turn resample failed (rc=%d)\n", rrc);
                exit_rc = 1;
                goto cli_cleanup;
            }
            pcm16k = rs;
            n16k   = rn;
        }
        q4_smart_turn_result_t sres;
        int src = q4_smart_turn_score_f32(st_ctx, pcm16k, n16k, eot_thresh, &sres);
        free(pcm16k);
        if (src != Q4_DUPLEX_OK) {
            fprintf(stderr, "[q4-audio] smart-turn predict failed (rc=%d)\n", src);
            exit_rc = 1;
            goto cli_cleanup;
        }
        printf("smart_turn eot_prob=%.6f is_complete=%d thresh=%.2f frames=%u mel_ms=%.2f infer_ms=%.2f total_ms=%.2f\n",
               sres.eot_prob, sres.is_complete ? 1 : 0, eot_thresh,
               sres.frames_used, sres.mel_ms, sres.infer_ms, sres.total_ms);
    }

    if (duplex_sim) {
        exit_rc = cli_run_duplex_sim(st_ctx, wav_in, lang_hint);
    }

cli_cleanup:
    q4_audio_engine_close(eng);
    q4_smart_turn_close(st_ctx);
    q4_audio_npu_auto_release();
    return exit_rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
