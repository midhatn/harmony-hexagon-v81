/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_av_video_jni.c — Dedicated Android 16 (16 KB PT_LOAD) JNI Bridge for
 *                     Harmony v4.1 Pure-C11 Audio-Visual Video Pack
 *                     (libharmony_av_video_engine.so)
 *
 * Exports (com.harmony.qwen4.service.HarmonyAvVideoNative):
 *   1. nativeOpen(cedPath, camppPath, yunetPath, lrasdPath, nThreads): Long
 *   2. nativeClose(handle): Unit
 *   3. nativeAnalyzeWavJson(handle, wavPath, maxSpeakers): String
 *   4. nativeAttributeBurstJson(handle, framesBytes, nFrames, width, height,
 *                               channels, isBgr, pcm16, sampleRate, speakerId): String
 *   5. nativeGetCapabilities(handle): String
 *
 * Thread-safe refcounted handle registry with graceful drain on close and
 * 0 MB idle RAM via mmap/munmap + q4_aud_scratch_release().
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"
#include "q4_av_campp.h"
#include "q4_av_ced_tiny.h"
#include "q4_av_diarize.h"
#include "q4_av_visual_asd.h"

#ifdef Q4_AV_JNI_MOCK_HEADER
#include Q4_AV_JNI_MOCK_HEADER
#else
#include <jni.h>
#endif
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define AV_JNI_MAX_DIM    8192
#define AV_JNI_MAX_FRAMES 60000

static inline float av_jni_json_f32(float v) {
    return isfinite(v) ? v : 0.0f;
}

static bool av_jni_mul_size_ok(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

typedef struct av_jni_engine_s {
    q4_av_ced_ctx_t   *ced;
    q4_av_campp_ctx_t *campp;
    q4_av_yunet_ctx_t *yunet;
    q4_av_lrasd_ctx_t *lrasd;
    int                n_threads;
} av_jni_engine_t;

#define AV_JNI_MAX_HANDLES 16u

typedef struct av_jni_slot_s {
    jlong            id;
    av_jni_engine_t *eng;
    uint32_t         active_calls;
    bool             closing;
    bool             in_use;
} av_jni_slot_t;

static pthread_mutex_t g_av_jni_mu      = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_av_jni_cv      = PTHREAD_COND_INITIALIZER;
static av_jni_slot_t   g_av_jni_slots[AV_JNI_MAX_HANDLES];
static jlong           g_av_jni_next_id = 1;

static av_jni_slot_t *av_jni_find_locked(jlong handle) {
    if (handle <= 0) return NULL;
    for (uint32_t i = 0u; i < AV_JNI_MAX_HANDLES; i++) {
        if (g_av_jni_slots[i].in_use && g_av_jni_slots[i].id == handle) {
            return &g_av_jni_slots[i];
        }
    }
    return NULL;
}

static jlong av_jni_register(av_jni_engine_t *eng) {
    if (!eng) return (jlong)0;
    pthread_mutex_lock(&g_av_jni_mu);
    av_jni_slot_t *slot = NULL;
    for (uint32_t i = 0u; i < AV_JNI_MAX_HANDLES; i++) {
        if (!g_av_jni_slots[i].in_use) { slot = &g_av_jni_slots[i]; break; }
    }
    if (!slot) {
        pthread_mutex_unlock(&g_av_jni_mu);
        return (jlong)0;
    }
    jlong id = 0;
    do {
        id = g_av_jni_next_id++;
        if (g_av_jni_next_id <= 0) g_av_jni_next_id = 1;
    } while (av_jni_find_locked(id) != NULL);
    slot->id           = id;
    slot->eng          = eng;
    slot->active_calls = 0u;
    slot->closing      = false;
    slot->in_use       = true;
    pthread_mutex_unlock(&g_av_jni_mu);
    return id;
}

static av_jni_engine_t *av_jni_acquire(jlong handle) {
    pthread_mutex_lock(&g_av_jni_mu);
    av_jni_slot_t *s = av_jni_find_locked(handle);
    if (!s || s->closing || !s->eng) {
        pthread_mutex_unlock(&g_av_jni_mu);
        return NULL;
    }
    s->active_calls++;
    av_jni_engine_t *eng = s->eng;
    pthread_mutex_unlock(&g_av_jni_mu);
    return eng;
}

static void av_jni_release(jlong handle) {
    pthread_mutex_lock(&g_av_jni_mu);
    av_jni_slot_t *s = av_jni_find_locked(handle);
    if (s && s->active_calls > 0u) {
        s->active_calls--;
        if (s->active_calls == 0u && s->closing) pthread_cond_broadcast(&g_av_jni_cv);
    }
    pthread_mutex_unlock(&g_av_jni_mu);
}

static void av_jni_destroy_engine(av_jni_engine_t *eng) {
    if (!eng) return;
    q4_av_ced_close(eng->ced);
    q4_av_campp_close(eng->campp);
    q4_av_yunet_close(eng->yunet);
    q4_av_lrasd_close(eng->lrasd);
    free(eng);
    q4_aud_scratch_release();
}

static jstring av_jni_new_utf8(JNIEnv *env, const char *utf8) {
    if (!env) return NULL;
    if (!utf8 || utf8[0] == '\0') {
        jchar empty = 0;
        jstring jempty = (*env)->NewString(env, &empty, 0);
        if (!jempty && (*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        return jempty;
    }
    const uint8_t *s = (const uint8_t *)utf8;
    const size_t slen = strlen(utf8);
    if (slen > (size_t)INT32_MAX / 2u || slen > SIZE_MAX / sizeof(jchar)) return NULL;
    jchar stack_u16[512];
    jchar *u16 = (slen <= 512u) ? stack_u16 : (jchar *)malloc(slen * sizeof(jchar));
    if (!u16) return NULL;

    size_t u16_len = 0u;
    size_t i = 0u;
    while (i < slen) {
        uint32_t cp = 0xFFFDu;
        const uint8_t c0 = s[i];
        if (c0 < 0x80u) {
            cp = c0;
            i += 1u;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1u < slen && (s[i + 1u] & 0xC0u) == 0x80u) {
            uint32_t v = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(s[i + 1u] & 0x3Fu);
            if (v >= 0x80u) { cp = v; i += 2u; } else { i += 1u; }
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2u < slen &&
                   (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u) {
            uint32_t v = ((uint32_t)(c0 & 0x0Fu) << 12) |
                         ((uint32_t)(s[i + 1u] & 0x3Fu) << 6) |
                         (uint32_t)(s[i + 2u] & 0x3Fu);
            if (v >= 0x800u && !(v >= 0xD800u && v <= 0xDFFFu)) { cp = v; i += 3u; } else { i += 1u; }
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3u < slen &&
                   (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u &&
                   (s[i + 3u] & 0xC0u) == 0x80u) {
            uint32_t v = ((uint32_t)(c0 & 0x07u) << 18) |
                         ((uint32_t)(s[i + 1u] & 0x3Fu) << 12) |
                         ((uint32_t)(s[i + 2u] & 0x3Fu) << 6) |
                         (uint32_t)(s[i + 3u] & 0x3Fu);
            if (v >= 0x10000u && v <= 0x10FFFFu) { cp = v; i += 4u; } else { i += 1u; }
        } else {
            i += 1u;
        }
        if (cp <= 0xFFFFu) {
            u16[u16_len++] = (jchar)cp;
        } else {
            const uint32_t u = cp - 0x10000u;
            u16[u16_len++] = (jchar)(0xD800u | (u >> 10));
            u16[u16_len++] = (jchar)(0xDC00u | (u & 0x3FFu));
        }
    }

    jstring jout = (*env)->NewString(env, u16, (jsize)u16_len);
    if (!jout && (*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
    if (u16 != stack_u16) free(u16);
    return jout;
}

/* Convert Java UTF-16 jstring -> standard RFC 3629 UTF-8 (handles supplementary
 * Unicode codepoints without Modified-UTF-8 / CESU-8 corruption and clears any
 * pending ART JNI exception on OOM). Returns 0 on success (*out_str == NULL iff
 * jstr is NULL or empty), or -1 on JNI/OOM error. */
static int dup_jstr_opt(JNIEnv *env, jstring jstr, char **out_str) {
    if (!out_str) return -1;
    *out_str = NULL;
    if (!env || !jstr) return 0;
    const jsize u16_len = (*env)->GetStringLength(env, jstr);
    if (u16_len <= 0) return 0;
    if ((size_t)u16_len > (SIZE_MAX - 1u) / 3u) return -1;
    const jchar *u16 = (*env)->GetStringChars(env, jstr, NULL);
    if (!u16) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        return -1;
    }

    const size_t cap = (size_t)u16_len * 3u + 1u;
    char *copy = (char *)malloc(cap);
    if (!copy) {
        (*env)->ReleaseStringChars(env, jstr, u16);
        return -1;
    }

    size_t n = 0u;
    for (jsize i = 0; i < u16_len; i++) {
        uint32_t cp = (uint32_t)u16[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i + 1 < u16_len && u16[i + 1] >= 0xDC00u && u16[i + 1] <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | ((uint32_t)u16[i + 1] - 0xDC00u));
                i++;
            } else {
                cp = 0xFFFDu;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
        }

        if (cp < 0x80u) {
            copy[n++] = (char)cp;
        } else if (cp < 0x800u) {
            copy[n++] = (char)(0xC0u | (cp >> 6));
            copy[n++] = (char)(0x80u | (cp & 0x3Fu));
        } else if (cp < 0x10000u) {
            copy[n++] = (char)(0xE0u | (cp >> 12));
            copy[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            copy[n++] = (char)(0x80u | (cp & 0x3Fu));
        } else {
            copy[n++] = (char)(0xF0u | (cp >> 18));
            copy[n++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
            copy[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            copy[n++] = (char)(0x80u | (cp & 0x3Fu));
        }
    }
    copy[n] = '\0';
    (*env)->ReleaseStringChars(env, jstr, u16);
    if (n == 0u) {
        free(copy);
        return 0;
    }
    *out_str = copy;
    return 0;
}

typedef struct sbuf_s {
    char  *data;
    size_t len;
    size_t cap;
    bool   oom;
} sbuf_t;

static void sbuf_append_raw(sbuf_t *sb, const char *s, size_t n) {
    if (!sb || sb->oom || n == 0u) return;
    if (sb->len >= SIZE_MAX || n > SIZE_MAX - sb->len - 1u) {
        sb->oom = true;
        return;
    }
    const size_t need = sb->len + n + 1u;
    if (need > (size_t)INT32_MAX / 2u) {
        sb->oom = true;
        return;
    }
    if (need > sb->cap) {
        size_t nc = (sb->cap == 0u) ? 512u : sb->cap;
        while (nc < need) {
            if (nc > SIZE_MAX / 2u) {
                nc = need;
                break;
            }
            nc *= 2u;
        }
        char *p = (char *)realloc(sb->data, nc);
        if (!p) { sb->oom = true; return; }
        sb->data = p;
        sb->cap  = nc;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sbuf_append(sbuf_t *sb, const char *s) {
    if (s) sbuf_append_raw(sb, s, strlen(s));
}

static void sbuf_append_json_str(sbuf_t *sb, const char *s) {
    sbuf_append_raw(sb, "\"", 1u);
    if (s) {
        for (; *s; s++) {
            const unsigned char c = (unsigned char)*s;
            if (c == '"' || c == '\\') {
                char esc[2] = { '\\', (char)c };
                sbuf_append_raw(sb, esc, 2u);
            } else if (c >= 0x20u) {
                char ch = (char)c;
                sbuf_append_raw(sb, &ch, 1u);
            }
        }
    }
    sbuf_append_raw(sb, "\"", 1u);
}

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeOpen(
    JNIEnv *env, jclass cls,
    jstring cedPath, jstring camppPath, jstring yunetPath, jstring lrasdPath,
    jint nThreads) {
    (void)cls;
    char *p_ced = NULL, *p_campp = NULL, *p_yunet = NULL, *p_lrasd = NULL;
    if (dup_jstr_opt(env, cedPath,   &p_ced)   != 0 ||
        dup_jstr_opt(env, camppPath, &p_campp) != 0 ||
        dup_jstr_opt(env, yunetPath, &p_yunet) != 0 ||
        dup_jstr_opt(env, lrasdPath, &p_lrasd) != 0) {
        free(p_ced); free(p_campp); free(p_yunet); free(p_lrasd);
        return (jlong)0;
    }

    av_jni_engine_t *eng = (av_jni_engine_t *)calloc(1u, sizeof(*eng));
    if (!eng) {
        free(p_ced); free(p_campp); free(p_yunet); free(p_lrasd);
        return (jlong)0;
    }
    int def_thr = 4;
    {
        const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu >= 6L) def_thr = 6;
    }
    eng->n_threads = (nThreads > 0 && nThreads <= 16) ? (int)nThreads : def_thr;

    char err[256] = {0};
    bool ok = true;
    if (p_ced && q4_av_ced_open(p_ced, true, eng->n_threads, &eng->ced, err, sizeof(err)) != Q4_AUD_OK) ok = false;
    if (ok && p_campp && q4_av_campp_open(p_campp, true, eng->n_threads, &eng->campp, err, sizeof(err)) != Q4_AUD_OK) ok = false;
    if (ok && p_yunet && q4_av_yunet_open(p_yunet, true, eng->n_threads, &eng->yunet, err, sizeof(err)) != Q4_AUD_OK) ok = false;
    if (ok && p_lrasd && q4_av_lrasd_open(p_lrasd, true, eng->n_threads, &eng->lrasd, err, sizeof(err)) != Q4_AUD_OK) ok = false;

    free(p_ced); free(p_campp); free(p_yunet); free(p_lrasd);
    if (!ok || (!eng->ced && !eng->campp && !eng->yunet && !eng->lrasd)) {
        av_jni_destroy_engine(eng);
        return (jlong)0;
    }

    const jlong h = av_jni_register(eng);
    if (h == 0) av_jni_destroy_engine(eng);
    return h;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeClose(
    JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    pthread_mutex_lock(&g_av_jni_mu);
    av_jni_slot_t *s = av_jni_find_locked(handle);
    if (!s) {
        pthread_mutex_unlock(&g_av_jni_mu);
        return;
    }
    if (s->closing) {
        while (s->in_use && s->id == handle) {
            pthread_cond_wait(&g_av_jni_cv, &g_av_jni_mu);
        }
        pthread_mutex_unlock(&g_av_jni_mu);
        return;
    }
    s->closing = true;
    while (s->active_calls > 0u) pthread_cond_wait(&g_av_jni_cv, &g_av_jni_mu);
    av_jni_engine_t *eng = s->eng;
    s->eng = NULL;
    pthread_mutex_unlock(&g_av_jni_mu);

    av_jni_destroy_engine(eng);

    pthread_mutex_lock(&g_av_jni_mu);
    s->in_use  = false;
    s->closing = false;
    s->id      = 0;
    pthread_cond_broadcast(&g_av_jni_cv);
    pthread_mutex_unlock(&g_av_jni_mu);
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeGetCapabilities(
    JNIEnv *env, jclass cls, jlong handle) {
    (void)cls;
    av_jni_engine_t *eng = av_jni_acquire(handle);
    char buf[256];
    if (!eng) {
        snprintf(buf, sizeof(buf), "{\"ready\":false}");
    } else {
        snprintf(buf, sizeof(buf),
                 "{\"ready\":true,\"ced\":%s,\"campp\":%s,\"facedet\":%s,\"lrasd\":%s,\"embed_dim\":%u,\"n_classes\":%u}",
                 eng->ced ? "true" : "false",
                 eng->campp ? "true" : "false",
                 eng->yunet ? "true" : "false",
                 eng->lrasd ? "true" : "false",
                 eng->campp ? q4_av_campp_embed_dim(eng->campp) : 0u,
                 eng->ced ? q4_av_ced_num_classes(eng->ced) : 0u);
        av_jni_release(handle);
    }
    return av_jni_new_utf8(env, buf);
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeAnalyzeWavJson(
    JNIEnv *env, jclass cls, jlong handle, jstring wavPath, jint maxSpeakers) {
    (void)cls;
    av_jni_engine_t *eng = av_jni_acquire(handle);
    if (!eng || !eng->campp) {
        if (eng) av_jni_release(handle);
        return av_jni_new_utf8(env, "{\"error\":\"engine_not_ready\"}");
    }
    char *wpath = NULL;
    if (dup_jstr_opt(env, wavPath, &wpath) != 0 || !wpath) {
        free(wpath);
        av_jni_release(handle);
        return av_jni_new_utf8(env, "{\"error\":\"invalid_wav_path\"}");
    }

    q4_aud_wav_t wav;
    int rc = q4_aud_wav_read_mono(wpath, &wav);
    free(wpath);
    if (rc != Q4_AUD_OK) {
        av_jni_release(handle);
        return av_jni_new_utf8(env, "{\"error\":\"wav_read_failed\"}");
    }

    float *pcm = wav.samples;
    size_t n_pcm = wav.n_samples;
    if (wav.sample_rate != 16000u) {
        float *res = NULL; size_t rn = 0u;
        rc = q4_aud_resample_linear(wav.samples, wav.n_samples, wav.sample_rate, 16000u, &res, &rn);
        free(wav.samples);
        if (rc != Q4_AUD_OK) {
            av_jni_release(handle);
            return av_jni_new_utf8(env, "{\"error\":\"resample_failed\"}");
        }
        pcm = res;
        n_pcm = rn;
    }

    q4_av_diarize_cfg_t cfg;
    q4_av_diarize_cfg_default(&cfg);
    if (maxSpeakers >= 1 && maxSpeakers <= 8) cfg.max_speakers = (uint32_t)maxSpeakers;
    if (eng->ced) cfg.speech_prob_thr = q4_av_ced_speech_vad_threshold(eng->ced);

    q4_av_diarize_result_t dres;
    rc = q4_av_diarize_audio(eng->ced, eng->campp, pcm, n_pcm, 16000u, &cfg, &dres);
    free(pcm);
    av_jni_release(handle);

    if (rc != Q4_AUD_OK) {
        return av_jni_new_utf8(env, "{\"error\":\"diarize_failed\"}");
    }

    sbuf_t sb;
    memset(&sb, 0, sizeof(sb));
    char tmp[256];
    snprintf(tmp, sizeof(tmp), "{\"n_speakers\":%u,\"noise_floor_db\":%.2f,\"turns\":[",
             dres.n_speakers, av_jni_json_f32(dres.noise_floor_db));
    sbuf_append(&sb, tmp);
    for (uint32_t i = 0u; i < dres.n_turns; i++) {
        const q4_av_turn_t *t = &dres.turns[i];
        snprintf(tmp, sizeof(tmp),
                 "%s{\"start_ms\":%u,\"end_ms\":%u,\"speaker_id\":%u,\"snr_db\":%.2f,\"delivery\":",
                 i ? "," : "", t->start_ms, t->end_ms, t->speaker_id, av_jni_json_f32(t->prosody.snr_db));
        sbuf_append(&sb, tmp);
        sbuf_append_json_str(&sb, t->prosody.delivery);
        sbuf_append(&sb, ",\"events\":");
        sbuf_append_json_str(&sb, t->events);
        sbuf_append(&sb, "}");
    }
    sbuf_append(&sb, "],\"events\":[");
    for (uint32_t i = 0u; i < dres.n_events; i++) {
        snprintf(tmp, sizeof(tmp), "%s{\"start_ms\":%u,\"end_ms\":%u,\"score\":%.4f,\"label\":",
                 i ? "," : "", dres.events[i].start_ms, dres.events[i].end_ms,
                 av_jni_json_f32(dres.events[i].score));
        sbuf_append(&sb, tmp);
        sbuf_append_json_str(&sb, dres.events[i].label);
        sbuf_append(&sb, "}");
    }
    sbuf_append(&sb, "]}");
    q4_av_diarize_result_free(&dres);

    jstring out = av_jni_new_utf8(env, (sb.data && !sb.oom) ? sb.data : "{\"error\":\"oom\"}");
    free(sb.data);
    return out;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeAttributeBurstJson(
    JNIEnv *env, jclass cls, jlong handle,
    jbyteArray framesBytes, jint nFrames, jint width, jint height,
    jint channels, jboolean isBgr, jshortArray pcm16, jint sampleRate, jint speakerId) {
    (void)cls;
    av_jni_engine_t *eng = av_jni_acquire(handle);
    if (!eng || !eng->yunet || !eng->lrasd || !framesBytes || !pcm16 ||
        nFrames <= 0 || nFrames > AV_JNI_MAX_FRAMES ||
        width <= 0 || width > AV_JNI_MAX_DIM ||
        height <= 0 || height > AV_JNI_MAX_DIM ||
        (channels != 1 && channels != 3) || sampleRate <= 0 || sampleRate > 192000) {
        if (eng) av_jni_release(handle);
        return av_jni_new_utf8(env, "{\"error\":\"invalid_args\"}");
    }

    const jsize f_len = (*env)->GetArrayLength(env, framesBytes);
    const jsize a_len = (*env)->GetArrayLength(env, pcm16);
    size_t t1 = 0u, t2 = 0u, need = 0u;
    if (!av_jni_mul_size_ok((size_t)nFrames, (size_t)width, &t1) ||
        !av_jni_mul_size_ok(t1, (size_t)height, &t2) ||
        !av_jni_mul_size_ok(t2, (size_t)channels, &need) ||
        f_len <= 0 || a_len <= 0 || (size_t)f_len < need) {
        av_jni_release(handle);
        return av_jni_new_utf8(env, "{\"error\":\"short_buffer\"}");
    }

    jbyte *f_ptr = (*env)->GetByteArrayElements(env, framesBytes, NULL);
    if (!f_ptr) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        av_jni_release(handle);
        return av_jni_new_utf8(env, "{\"error\":\"jni_array_fail\"}");
    }
    jshort *a_ptr = (*env)->GetShortArrayElements(env, pcm16, NULL);
    if (!a_ptr) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        (*env)->ReleaseByteArrayElements(env, framesBytes, f_ptr, JNI_ABORT);
        av_jni_release(handle);
        return av_jni_new_utf8(env, "{\"error\":\"jni_array_fail\"}");
    }

    size_t pcm_bytes = 0u;
    if (!av_jni_mul_size_ok((size_t)a_len, sizeof(float), &pcm_bytes)) {
        (*env)->ReleaseByteArrayElements(env, framesBytes, f_ptr, JNI_ABORT);
        (*env)->ReleaseShortArrayElements(env, pcm16, a_ptr, JNI_ABORT);
        av_jni_release(handle);
        return av_jni_new_utf8(env, "{\"error\":\"oom\"}");
    }
    float *pcm_f32 = (float *)malloc(pcm_bytes);
    if (!pcm_f32) {
        (*env)->ReleaseByteArrayElements(env, framesBytes, f_ptr, JNI_ABORT);
        (*env)->ReleaseShortArrayElements(env, pcm16, a_ptr, JNI_ABORT);
        av_jni_release(handle);
        return av_jni_new_utf8(env, "{\"error\":\"oom\"}");
    }
    for (jsize i = 0; i < a_len; i++) pcm_f32[i] = (float)a_ptr[i] / 32768.0f;

    float *pcm16k = pcm_f32;
    size_t n16k   = (size_t)a_len;
    if (sampleRate != 16000) {
        float *res = NULL; size_t rn = 0u;
        int rrc = q4_aud_resample_linear(pcm_f32, (size_t)a_len, (uint32_t)sampleRate, 16000u, &res, &rn);
        free(pcm_f32);
        if (rrc != Q4_AUD_OK) {
            (*env)->ReleaseByteArrayElements(env, framesBytes, f_ptr, JNI_ABORT);
            (*env)->ReleaseShortArrayElements(env, pcm16, a_ptr, JNI_ABORT);
            av_jni_release(handle);
            return av_jni_new_utf8(env, "{\"error\":\"resample_failed\"}");
        }
        pcm16k = res;
        n16k   = rn;
    }

    q4_av_burst_result_t bres;
    int rc = q4_av_attribute_burst(eng->yunet, eng->lrasd,
                                   (const uint8_t *)f_ptr, (uint32_t)nFrames,
                                   (uint32_t)width, (uint32_t)height, (uint32_t)channels,
                                   isBgr != JNI_FALSE, pcm16k, n16k,
                                   (speakerId > 0) ? (uint32_t)speakerId : 1u, &bres);

    free(pcm16k);
    (*env)->ReleaseByteArrayElements(env, framesBytes, f_ptr, JNI_ABORT);
    (*env)->ReleaseShortArrayElements(env, pcm16, a_ptr, JNI_ABORT);
    av_jni_release(handle);

    if (rc != Q4_AUD_OK) {
        return av_jni_new_utf8(env, "{\"error\":\"burst_failed\"}");
    }

    char out[512];
    snprintf(out, sizeof(out),
             "{\"speaker_id\":%u,\"n_faces\":%u,\"n_shot_cuts\":%u,\"active_face_idx\":%d,"
             "\"active_score\":%.4f,\"margin\":%.4f,\"abstained\":%s,\"position\":\"%s\",\"x_pct\":%d}",
             bres.speaker_id, bres.n_faces, bres.n_shot_cuts, bres.active_face_idx,
             av_jni_json_f32(bres.active_score), av_jni_json_f32(bres.margin),
             bres.abstained ? "true" : "false",
             bres.position, bres.x_pct);
    return av_jni_new_utf8(env, out);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
