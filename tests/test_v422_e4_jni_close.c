/* SPDX-License-Identifier: Apache-2.0
 *
 * test_v422_e4_jni_close.c — Host C11 Regression Tests for #369 #10
 *
 * Host test covering src_audio/q4_audio_jni.c (aud_jni_close & st_jni_close
 * concurrent teardown wait + jbuf_append SIZE_MAX doubling-overflow guard).
 */

#define _GNU_SOURCE

#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                               \
    if (cond) {                                                             \
        g_pass++;                                                           \
    } else {                                                                \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));   \
        g_fail++;                                                           \
    }                                                                       \
} while (0)


#define Q4_AUD_JNI_MOCK_HEADER "../tests/mock_jni_v422_e4.h"
#include "../src_audio/q4_audio_jni.c"

/* =========================================================================
 * Controllable Backend Stubs for src_audio/q4_audio_jni.c
 * ========================================================================= */

static _Atomic int g_aud_close_entered   = 0;
static _Atomic int g_aud_close_finished  = 0;
static _Atomic int g_aud_close_calls     = 0;
static _Atomic int g_aud_abort_calls     = 0;
static _Atomic int g_st_close_entered    = 0;
static _Atomic int g_st_close_finished   = 0;
static _Atomic int g_st_close_calls      = 0;
static _Atomic int g_npu_rel_finished    = 0;
static _Atomic int g_npu_rel_calls       = 0;
static _Atomic int g_close_delay_ms      = 60;
static _Atomic int g_npu_delay_ms        = 20;

static q4_audio_engine_t g_dummy_audio_eng;
static int               g_dummy_smart_turn;

bool q4_aud_verify_cache_resolve_dir(const char *pack_path, char *out_dir,
                                     size_t out_cap, bool create_if_missing) {
    (void)pack_path; (void)out_dir; (void)out_cap; (void)create_if_missing;
    return false;
}
bool q4_aud_verify_cache_check(const char *cache_dir, const char *pack_path) {
    (void)cache_dir; (void)pack_path;
    return false;
}
bool q4_aud_verify_cache_record(const char *cache_dir, const char *pack_path) {
    (void)cache_dir; (void)pack_path;
    return false;
}
int q4_audio_engine_open(const char *asr_path_opt, const char *tts_path_opt,
                         bool verify_sha256, int n_threads,
                         q4_audio_engine_t **out_eng, char *err_buf, size_t err_cap) {
    (void)asr_path_opt; (void)tts_path_opt; (void)verify_sha256;
    (void)n_threads; (void)err_buf; (void)err_cap;
    if (!out_eng) return Q4_AUD_ERR_ARG;
    *out_eng = &g_dummy_audio_eng;
    return Q4_AUD_OK;
}
void q4_audio_engine_tts_abort(q4_audio_engine_t *eng) {
    (void)eng;
    atomic_fetch_add_explicit(&g_aud_abort_calls, 1, memory_order_acq_rel);
}
void q4_audio_engine_close(q4_audio_engine_t *eng) {
    (void)eng;
    atomic_fetch_add_explicit(&g_aud_close_calls, 1, memory_order_acq_rel);
    atomic_store_explicit(&g_aud_close_entered, 1, memory_order_release);
    int d = atomic_load_explicit(&g_close_delay_ms, memory_order_acquire);
    if (d > 0) usleep((useconds_t)d * 1000u);
    atomic_store_explicit(&g_aud_close_finished, 1, memory_order_release);
}
int q4_audio_engine_get_capabilities_json(const q4_audio_engine_t *eng,
                                          char *out_json, size_t cap) {
    (void)eng;
    if (out_json && cap > 0u) snprintf(out_json, cap, "{\"ok\":true}");
    return Q4_AUD_OK;
}
float q4_audio_engine_vad_step(q4_audio_engine_t *eng, const int16_t *pcm16,
                               size_t n_samples, uint32_t sample_rate) {
    (void)eng; (void)pcm16; (void)n_samples; (void)sample_rate;
    return 0.0f;
}
void q4_audio_engine_vad_reset(q4_audio_engine_t *eng) { (void)eng; }
float q4_vad_step(q4_aud_vad_state_t *st, const int16_t *pcm16,
                  size_t n_samples, uint32_t sample_rate) {
    (void)st; (void)pcm16; (void)n_samples; (void)sample_rate;
    return 0.0f;
}
void q4_vad_reset(q4_aud_vad_state_t *st) { (void)st; }
bool q4_audio_npu_auto_acquire(void) { return false; }
void q4_audio_npu_auto_release(void) {
    atomic_fetch_add_explicit(&g_npu_rel_calls, 1, memory_order_acq_rel);
    int d = atomic_load_explicit(&g_npu_delay_ms, memory_order_acquire);
    if (d > 0) usleep((useconds_t)d * 1000u);
    atomic_store_explicit(&g_npu_rel_finished, 1, memory_order_release);
}
int q4_asr_transcribe_wav(q4_asr_ctx_t *ctx, const char *wav_path,
                          const char *lang_hint_opt, q4_asr_result_t *out_res) {
    (void)ctx; (void)wav_path; (void)lang_hint_opt; (void)out_res;
    return Q4_AUD_ERR_ARG;
}
int q4_asr_transcribe_pcm16(q4_asr_ctx_t *ctx, const int16_t *pcm16,
                            size_t n_samples, uint32_t sample_rate,
                            const char *lang_hint_opt, q4_asr_result_t *out_res) {
    (void)ctx; (void)pcm16; (void)n_samples; (void)sample_rate;
    (void)lang_hint_opt; (void)out_res;
    return Q4_AUD_ERR_ARG;
}
void q4_asr_result_free(q4_asr_result_t *res) {
    if (!res) return;
    free(res->text);
    res->text = NULL;
}
int q4_smart_turn_open(const char *q4st_path, bool verify_sha256, int n_threads,
                       q4_smart_turn_ctx_t **out_ctx, char *err_buf, size_t err_cap) {
    (void)q4st_path; (void)verify_sha256; (void)n_threads;
    (void)err_buf; (void)err_cap;
    if (!out_ctx) return Q4_DUPLEX_ERR_ARG;
    *out_ctx = (q4_smart_turn_ctx_t *)&g_dummy_smart_turn;
    return Q4_DUPLEX_OK;
}
void q4_smart_turn_close(q4_smart_turn_ctx_t *ctx) {
    (void)ctx;
    atomic_fetch_add_explicit(&g_st_close_calls, 1, memory_order_acq_rel);
    atomic_store_explicit(&g_st_close_entered, 1, memory_order_release);
    int d = atomic_load_explicit(&g_close_delay_ms, memory_order_acquire);
    if (d > 0) usleep((useconds_t)d * 1000u);
    atomic_store_explicit(&g_st_close_finished, 1, memory_order_release);
}
int q4_smart_turn_score_f32(q4_smart_turn_ctx_t *ctx, const float *pcm_16k,
                            size_t n_samples, float threshold,
                            q4_smart_turn_result_t *out_res) {
    (void)ctx; (void)pcm_16k; (void)n_samples; (void)threshold; (void)out_res;
    return Q4_DUPLEX_ERR_ARG;
}
int q4_smart_turn_score_pcm16(q4_smart_turn_ctx_t *ctx, const int16_t *pcm16_16k,
                              size_t n_samples, float threshold,
                              q4_smart_turn_result_t *out_res) {
    (void)ctx; (void)pcm16_16k; (void)n_samples; (void)threshold; (void)out_res;
    return Q4_DUPLEX_ERR_ARG;
}
size_t q4_smart_turn_trim_trailing_silence_f32(const float *pcm_16k,
                                               size_t n_samples,
                                               uint32_t keep_tail_ms,
                                               float rms_thr) {
    (void)pcm_16k; (void)keep_tail_ms; (void)rms_thr;
    return n_samples;
}
int q4_aud_resample_linear(const float *in, size_t n_in, uint32_t sr_in,
                           uint32_t sr_out, float **out_pcm, size_t *out_len) {
    (void)in; (void)n_in; (void)sr_in; (void)sr_out; (void)out_pcm; (void)out_len;
    return Q4_AUD_ERR_ARG;
}

/* Mock ASR streaming state for nativeTranscribePcm16Streaming regression tests */
typedef struct mock_asr_stream_s {
    q4_asr_stream_cfg_t cfg;
    size_t              fed_samples;
} mock_asr_stream_t;

static _Atomic int g_stream_begin_calls   = 0;
static _Atomic int g_stream_feed_calls    = 0;
static _Atomic int g_stream_finish_calls  = 0;
static _Atomic int g_stream_destroy_calls = 0;

void q4_asr_stream_cfg_default(q4_asr_stream_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->sample_rate = 16000u;
    cfg->mode        = Q4_ASR_STREAM_MODE_CHUNKED;
}
int q4_asr_stream_begin(q4_asr_ctx_t *ctx, const q4_asr_stream_cfg_t *cfg_opt,
                        q4_asr_stream_t **out_stream) {
    (void)ctx;
    if (!out_stream) return Q4_AUD_ERR_ARG;
    mock_asr_stream_t *ms = (mock_asr_stream_t *)calloc(1u, sizeof(*ms));
    if (!ms) return Q4_AUD_ERR_OOM;
    if (cfg_opt) ms->cfg = *cfg_opt;
    atomic_fetch_add_explicit(&g_stream_begin_calls, 1, memory_order_acq_rel);
    *out_stream = (q4_asr_stream_t *)ms;
    return Q4_AUD_OK;
}
int q4_asr_stream_feed_pcm16(q4_asr_stream_t *st, const int16_t *pcm16, size_t n_samples) {
    (void)pcm16;
    mock_asr_stream_t *ms = (mock_asr_stream_t *)st;
    if (!ms) return Q4_AUD_ERR_ARG;
    ms->fed_samples += n_samples;
    atomic_fetch_add_explicit(&g_stream_feed_calls, 1, memory_order_acq_rel);
    if (ms->cfg.partial_cb) {
        ms->cfg.partial_cb("partial_chunk", (uint32_t)((ms->fed_samples * 1000u) / 16000u),
                           ms->cfg.partial_user);
    }
    return Q4_AUD_OK;
}
int q4_asr_stream_finish(q4_asr_stream_t *st, q4_asr_result_t *out_res,
                         q4_asr_stream_stats_t *out_stats_opt) {
    (void)st; (void)out_stats_opt;
    atomic_fetch_add_explicit(&g_stream_finish_calls, 1, memory_order_acq_rel);
    if (out_res) {
        memset(out_res, 0, sizeof(*out_res));
        out_res->text = strdup("final_ok");
        snprintf(out_res->language, sizeof(out_res->language), "ar");
    }
    return Q4_AUD_OK;
}
void q4_asr_stream_destroy(q4_asr_stream_t *st) {
    if (!st) return;
    atomic_fetch_add_explicit(&g_stream_destroy_calls, 1, memory_order_acq_rel);
    free(st);
}

/* Minimal mock JNIEnv for nativeTranscribePcm16Streaming callback-cancellation tests */
typedef struct mock_jstr_s {
    char  *utf8;
    jchar *utf16;
    jsize  len16;
} mock_jstr_t;

typedef struct mock_short_arr_s {
    jshort *data;
    jsize   len;
} mock_short_arr_t;

static jboolean g_mock_cb_return = JNI_TRUE;
static int      g_mock_cb_calls  = 0;
static int      g_mock_cb_finals = 0;

static jboolean JNICALL mock_ExceptionCheck(JNIEnv *env) { (void)env; return JNI_FALSE; }
static void JNICALL mock_ExceptionClear(JNIEnv *env) { (void)env; }
static jstring JNICALL mock_NewString(JNIEnv *env, const jchar *unicode, jsize len) {
    (void)env;
    mock_jstr_t *s = (mock_jstr_t *)calloc(1u, sizeof(*s));
    if (!s) return NULL;
    s->len16 = len;
    s->utf16 = (jchar *)malloc(((size_t)len + 1u) * sizeof(jchar));
    s->utf8  = (char *)malloc((size_t)len + 1u);
    if (!s->utf16 || !s->utf8) { free(s->utf16); free(s->utf8); free(s); return NULL; }
    for (jsize i = 0; i < len; i++) {
        s->utf16[i] = unicode[i];
        s->utf8[i]  = (unicode[i] < 128u) ? (char)unicode[i] : '?';
    }
    s->utf16[len] = 0u;
    s->utf8[len]  = '\0';
    return (jstring)s;
}
static jsize JNICALL mock_GetStringLength(JNIEnv *env, jstring str) {
    (void)env;
    return str ? ((mock_jstr_t *)str)->len16 : 0;
}
static const jchar *JNICALL mock_GetStringChars(JNIEnv *env, jstring str, jboolean *isCopy) {
    (void)env;
    if (isCopy) *isCopy = JNI_FALSE;
    return str ? ((mock_jstr_t *)str)->utf16 : NULL;
}
static void JNICALL mock_ReleaseStringChars(JNIEnv *env, jstring str, const jchar *chars) {
    (void)env; (void)str; (void)chars;
}
static jsize JNICALL mock_GetArrayLength(JNIEnv *env, jarray arr) {
    (void)env;
    return arr ? ((mock_short_arr_t *)arr)->len : 0;
}
static jshort *JNICALL mock_GetShortArrayElements(JNIEnv *env, jshortArray arr, jboolean *isCopy) {
    (void)env;
    if (isCopy) *isCopy = JNI_FALSE;
    return arr ? ((mock_short_arr_t *)arr)->data : NULL;
}
static void JNICALL mock_ReleaseShortArrayElements(JNIEnv *env, jshortArray arr, jshort *elems, jint mode) {
    (void)env; (void)arr; (void)elems; (void)mode;
}
static jclass JNICALL mock_GetObjectClass(JNIEnv *env, jobject obj) {
    (void)env;
    return (jclass)obj;
}
static jmethodID JNICALL mock_GetMethodID(JNIEnv *env, jclass cls, const char *name, const char *sig) {
    (void)env; (void)cls; (void)name; (void)sig;
    return (jmethodID)(uintptr_t)0x1u;
}
static void JNICALL mock_DeleteLocalRef(JNIEnv *env, jobject ref) {
    (void)env;
    /* Only free heap-allocated mock_jstr_t objects (not stack-allocated dummy cb objects). */
    if (ref && ref != (jobject)(uintptr_t)0xCAFEu) {
        mock_jstr_t *s = (mock_jstr_t *)ref;
        free(s->utf16);
        free(s->utf8);
        free(s);
    }
}
static jboolean JNICALL mock_CallBooleanMethod(JNIEnv *env, jobject obj, jmethodID mid, ...) {
    (void)env; (void)obj; (void)mid;
    va_list ap;
    va_start(ap, mid);
    jstring jtxt = va_arg(ap, jstring);
    int is_final = va_arg(ap, int);
    va_end(ap);
    (void)jtxt;
    g_mock_cb_calls++;
    if (is_final) g_mock_cb_finals++;
    return g_mock_cb_return;
}

static void free_mock_jstr(jstring s) {
    if (!s) return;
    mock_jstr_t *ms = (mock_jstr_t *)s;
    free(ms->utf16);
    free(ms->utf8);
    free(ms);
}

static void test_native_transcribe_pcm16_streaming_cancel(void) {
    printf("--- [Audio JNI Lane R2 #1] nativeTranscribePcm16Streaming callback cancellation ---\n");
    struct JNINativeInterface_ vtbl;
    memset(&vtbl, 0, sizeof(vtbl));
    vtbl.ExceptionCheck           = mock_ExceptionCheck;
    vtbl.ExceptionClear           = mock_ExceptionClear;
    vtbl.NewString                = mock_NewString;
    vtbl.GetStringLength          = mock_GetStringLength;
    vtbl.GetStringChars           = mock_GetStringChars;
    vtbl.ReleaseStringChars       = mock_ReleaseStringChars;
    vtbl.GetArrayLength           = mock_GetArrayLength;
    vtbl.GetShortArrayElements    = mock_GetShortArrayElements;
    vtbl.ReleaseShortArrayElements= mock_ReleaseShortArrayElements;
    vtbl.GetObjectClass           = mock_GetObjectClass;
    vtbl.GetMethodID              = mock_GetMethodID;
    vtbl.DeleteLocalRef           = mock_DeleteLocalRef;
    vtbl.CallBooleanMethod        = mock_CallBooleanMethod;
    JNIEnv env_val = &vtbl;
    JNIEnv *env = &env_val;

    /* Prepare engine with non-NULL asr pointer & 1.0s PCM16 array (4 x 250ms chunks) */
    int dummy_asr = 1;
    g_dummy_audio_eng.asr = (q4_asr_ctx_t *)&dummy_asr;
    jlong h = aud_jni_register(&g_dummy_audio_eng, false);
    CHECK(h > 0, "register handle for streaming cancel test");

    jshort pcm[16000];
    memset(pcm, 0, sizeof(pcm));
    mock_short_arr_t arr = { pcm, 16000 };
    jobject dummy_cb = (jobject)(uintptr_t)0xCAFEu;

    /* Case 1: Callback returns JNI_FALSE -> MUST stop feeding, skip finish(), return cancelled JSON */
    atomic_store(&g_stream_begin_calls, 0);
    atomic_store(&g_stream_feed_calls, 0);
    atomic_store(&g_stream_finish_calls, 0);
    atomic_store(&g_stream_destroy_calls, 0);
    g_mock_cb_return = JNI_FALSE;
    g_mock_cb_calls  = 0;
    g_mock_cb_finals = 0;

    jstring jcancel = Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeTranscribePcm16Streaming(
        env, NULL, h, (jshortArray)&arr, 16000, NULL, 250, dummy_cb);
    mock_jstr_t *rc = (mock_jstr_t *)jcancel;
    CHECK(rc != NULL && rc->utf8 != NULL &&
          strstr(rc->utf8, "\"ok\":false") != NULL &&
          strstr(rc->utf8, "\"error\":\"cancelled\"") != NULL &&
          strstr(rc->utf8, "\"cancelled\":true") != NULL,
          "cancelled streaming ASR returns ok:false + error:cancelled + cancelled:true");
    CHECK(atomic_load(&g_stream_begin_calls) == 1 &&
          atomic_load(&g_stream_feed_calls) == 1 &&
          atomic_load(&g_stream_finish_calls) == 0 &&
          atomic_load(&g_stream_destroy_calls) == 1 &&
          g_mock_cb_finals == 0,
          "cancelled streaming ASR stops after 1st chunk, skips finish(), emits no final cb, and destroys stream");
    free_mock_jstr(jcancel);

    /* Case 2: Callback returns JNI_TRUE -> completes all chunks, runs finish(), returns ok:true */
    atomic_store(&g_stream_begin_calls, 0);
    atomic_store(&g_stream_feed_calls, 0);
    atomic_store(&g_stream_finish_calls, 0);
    atomic_store(&g_stream_destroy_calls, 0);
    g_mock_cb_return = JNI_TRUE;
    g_mock_cb_calls  = 0;
    g_mock_cb_finals = 0;

    jstring jok = Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeTranscribePcm16Streaming(
        env, NULL, h, (jshortArray)&arr, 16000, NULL, 250, dummy_cb);
    mock_jstr_t *ro = (mock_jstr_t *)jok;
    CHECK(ro != NULL && ro->utf8 != NULL &&
          strstr(ro->utf8, "\"ok\":true") != NULL &&
          strstr(ro->utf8, "final_ok") != NULL &&
          atomic_load(&g_stream_feed_calls) == 4 &&
          atomic_load(&g_stream_finish_calls) == 1 &&
          atomic_load(&g_stream_destroy_calls) == 1 &&
          g_mock_cb_finals == 1,
          "non-cancelled streaming ASR feeds all chunks, runs finish(), emits final cb, and returns ok:true");
    free_mock_jstr(jok);

    /* Cleanly close handle (disable delay for fast test teardown) */
    atomic_store(&g_close_delay_ms, 0);
    Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeClose(NULL, NULL, h);
    g_dummy_audio_eng.asr = NULL;
}

typedef struct close_race_arg_s {
    jlong handle;
    bool  is_smart_turn;
    int   saw_engine_done;
    int   saw_npu_done;
} close_race_arg_t;

static void *aud_closer_thread(void *p) {
    close_race_arg_t *a = (close_race_arg_t *)p;
    if (a->is_smart_turn) {
        Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSmartTurnUnload(NULL, NULL, a->handle);
        a->saw_engine_done = atomic_load_explicit(&g_st_close_finished, memory_order_acquire);
    } else {
        Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeClose(NULL, NULL, a->handle);
        a->saw_engine_done = atomic_load_explicit(&g_aud_close_finished, memory_order_acquire);
    }
    a->saw_npu_done = atomic_load_explicit(&g_npu_rel_finished, memory_order_acquire);
    return NULL;
}

static void test_aud_jni_concurrent_close(void) {
    printf("--- [Audio JNI #369 #10] Concurrent aud_jni_close() teardown wait ---\n");
    atomic_store(&g_aud_close_entered, 0);
    atomic_store(&g_aud_close_finished, 0);
    atomic_store(&g_aud_close_calls, 0);
    atomic_store(&g_aud_abort_calls, 0);
    atomic_store(&g_npu_rel_finished, 0);
    atomic_store(&g_npu_rel_calls, 0);

    jlong h = aud_jni_register(&g_dummy_audio_eng, true);
    CHECK(h > 0, "aud_jni_register returns valid handle");

    /* Acquire an active call so Thread 1 must first drain active_calls -> 0 */
    q4_audio_engine_t *acq = aud_jni_acquire(h);
    CHECK(acq == &g_dummy_audio_eng, "aud_jni_acquire succeeds before close");

    close_race_arg_t a1 = { h, false, 0, 0 };
    close_race_arg_t a2 = { h, false, 0, 0 };
    close_race_arg_t a3 = { h, false, 0, 0 };
    pthread_t t1, t2, t3;
    CHECK(pthread_create(&t1, NULL, aud_closer_thread, &a1) == 0, "spawn aud closer t1");

    /* Wait for t1 to mark closing=true and issue TTS abort */
    for (int i = 0; i < 200 && atomic_load(&g_aud_abort_calls) == 0; i++) usleep(1000u);
    CHECK(atomic_load(&g_aud_abort_calls) == 1, "t1 invoked TTS abort before draining");
    CHECK(aud_jni_acquire(h) == NULL, "new acquire rejected while closing");

    /* Release active call so t1 enters unlocked q4_audio_engine_close() */
    aud_jni_release(h);
    for (int i = 0; i < 200 && atomic_load(&g_aud_close_entered) == 0; i++) usleep(1000u);
    CHECK(atomic_load(&g_aud_close_entered) == 1, "t1 entered q4_audio_engine_close");
    CHECK(atomic_load(&g_aud_close_finished) == 0, "teardown still in progress when t2/t3 start");

    /* Concurrent closers MUST block until BOTH q4_audio_engine_close and NPU release finish */
    CHECK(pthread_create(&t2, NULL, aud_closer_thread, &a2) == 0, "spawn concurrent aud closer t2");
    CHECK(pthread_create(&t3, NULL, aud_closer_thread, &a3) == 0, "spawn concurrent aud closer t3");

    pthread_join(t2, NULL);
    pthread_join(t3, NULL);
    pthread_join(t1, NULL);

    CHECK(a1.saw_engine_done == 1 && a1.saw_npu_done == 1, "t1 returned after full teardown");
    CHECK(a2.saw_engine_done == 1 && a2.saw_npu_done == 1,
          "concurrent closer t2 did NOT return prematurely before engine+NPU teardown");
    CHECK(a3.saw_engine_done == 1 && a3.saw_npu_done == 1,
          "concurrent closer t3 did NOT return prematurely before engine+NPU teardown");
    CHECK(atomic_load(&g_aud_close_calls) == 1, "q4_audio_engine_close called exactly once");
    CHECK(atomic_load(&g_npu_rel_calls) == 1, "q4_audio_npu_auto_release called exactly once");
    CHECK(aud_jni_acquire(h) == NULL, "handle invalid after teardown");

    /* Post-close idempotent call must return immediately without blocking */
    Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeClose(NULL, NULL, h);
    CHECK(atomic_load(&g_aud_close_calls) == 1, "repeat close after teardown is no-op");
}

static void test_st_jni_concurrent_close(void) {
    printf("--- [Audio JNI #369 #10] Concurrent st_jni_close() teardown wait ---\n");
    atomic_store(&g_st_close_entered, 0);
    atomic_store(&g_st_close_finished, 0);
    atomic_store(&g_st_close_calls, 0);
    atomic_store(&g_npu_rel_finished, 0);
    atomic_store(&g_npu_rel_calls, 0);

    jlong h = st_jni_register((q4_smart_turn_ctx_t *)&g_dummy_smart_turn, true);
    CHECK(h > 0, "st_jni_register returns valid handle");

    close_race_arg_t a1 = { h, true, 0, 0 };
    close_race_arg_t a2 = { h, true, 0, 0 };
    pthread_t t1, t2;
    CHECK(pthread_create(&t1, NULL, aud_closer_thread, &a1) == 0, "spawn st closer t1");
    for (int i = 0; i < 200 && atomic_load(&g_st_close_entered) == 0; i++) usleep(1000u);
    CHECK(atomic_load(&g_st_close_entered) == 1, "t1 entered q4_smart_turn_close");
    CHECK(atomic_load(&g_st_close_finished) == 0, "st teardown still running when t2 starts");

    CHECK(pthread_create(&t2, NULL, aud_closer_thread, &a2) == 0, "spawn concurrent st closer t2");
    pthread_join(t2, NULL);
    pthread_join(t1, NULL);

    CHECK(a1.saw_engine_done == 1 && a1.saw_npu_done == 1, "st t1 returned after full teardown");
    CHECK(a2.saw_engine_done == 1 && a2.saw_npu_done == 1,
          "concurrent st closer t2 did NOT return prematurely");
    CHECK(atomic_load(&g_st_close_calls) == 1, "q4_smart_turn_close called exactly once");
    CHECK(atomic_load(&g_npu_rel_calls) == 1, "st NPU auto release called exactly once");
    CHECK(st_jni_acquire(h) == NULL, "st handle invalid after teardown");
}

static void test_jbuf_append_overflow(void) {
    printf("--- [Audio JNI #369 #10] jbuf_append() growth & SIZE_MAX overflow guards ---\n");
    char *buf = NULL;
    size_t len = 0u, cap = 0u;

    /* Normal multi-doubling growth past initial 256 B */
    char chunk[100];
    memset(chunk, 'A', sizeof(chunk));
    for (int i = 0; i < 10; i++) {
        CHECK(jbuf_append(&buf, &len, &cap, chunk, sizeof(chunk)), "normal jbuf_append succeeds");
    }
    CHECK(len == 1000u && cap >= 1001u && buf != NULL && buf[1000] == '\0',
          "jbuf_append grew buffer cleanly to 1000 bytes + NUL");

    /* Overflow guards must reject BEFORE arithmetic wrap or realloc */
    CHECK(!jbuf_append(&buf, &len, &cap, "x", SIZE_MAX), "reject n == SIZE_MAX");
    CHECK(!jbuf_append(&buf, &len, &cap, "x", SIZE_MAX - 1u), "reject n == SIZE_MAX - 1");
    CHECK(len == 1000u, "len unchanged after overflow rejection");

    size_t huge_len = SIZE_MAX - 1u;
    size_t huge_cap = 0u;
    char *dummy = NULL;
    CHECK(!jbuf_append(&dummy, &huge_len, &huge_cap, "a", 1u),
          "reject len + n + 1 overflow (SIZE_MAX - 1 + 1 + 1)");
    huge_len = SIZE_MAX - 4u;
    CHECK(!jbuf_append(&dummy, &huge_len, &huge_cap, "abcd", 4u),
          "reject len + n + 1 overflow (SIZE_MAX - 4 + 4 + 1)");

#if !defined(__SANITIZE_ADDRESS__)
    /* Doubling-loop boundary: cap > SIZE_MAX / 2 must clamp ncap = need (not wrap to 0 & hang!) */
    size_t hi_len = (SIZE_MAX / 2u) + 64u;
    size_t hi_cap = (SIZE_MAX / 2u) + 64u;
    char *hi_buf = NULL;
    CHECK(!jbuf_append(&hi_buf, &hi_len, &hi_cap, "0123456789abcdef", 16u),
          "doubling past SIZE_MAX/2 clamps to need & fails realloc cleanly without infinite loop");
    CHECK(hi_buf == NULL && hi_len == (SIZE_MAX / 2u) + 64u,
          "state preserved on failed huge-cap realloc");
#endif

    free(buf);
}

int main(void) {
    test_aud_jni_concurrent_close();
    test_st_jni_concurrent_close();
    test_jbuf_append_overflow();
    test_native_transcribe_pcm16_streaming_cancel();
    printf("\n=== test_v422_e4_jni_close (AUDIO): %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

