/* SPDX-License-Identifier: Apache-2.0
 *
 * test_v42_pillars_jni_298.c — Host C11 Strict CheckJNI & Concurrency Suite
 *                              for Issue #298 (src_audio/q4_av_video_jni.c)
 *
 * Directly tests:
 *   - [P1-1] CheckJNI pending-exception safety on GetStringChars / NewString /
 *            GetByteArrayElements / GetShortArrayElements OOM paths +
 *            RFC 3629 UTF-8 <-> UTF-16 supplementary codepoint (4-byte emoji)
 *            round-trip (no Modified-UTF-8 corruption).
 *   - [P1-2] av_jni_mul_size_ok overflow guard for pcm16 -> float allocation.
 *   - [P2-3] sbuf_append_raw integer-overflow & doubling-loop termination guard.
 *   - [P2-4] Concurrent nativeClose() waits for av_jni_destroy_engine() teardown
 *            completion instead of returning early while destruction is live.
 */

#define _GNU_SOURCE
#define Q4_AV_JNI_MOCK_HEADER "../tests/mock_jni_av_video.h"

#include "../src_audio/q4_av_video_jni.c"

#include <stdatomic.h>
#include <unistd.h>

/* =========================================================================
 * Controllable Stubs for q4_av_* / q4_aud_* Backend Calls
 * ========================================================================= */

static char g_last_ced_path[512];
static _Atomic int  g_close_delay_ms      = 0;
static _Atomic int  g_destroy_entered     = 0;
static _Atomic int  g_destroy_finished    = 0;
static _Atomic int  g_burst_in_progress   = 0;
static _Atomic int  g_burst_allow_finish  = 1;

static int g_dummy_ced, g_dummy_campp, g_dummy_yunet, g_dummy_lrasd;

int q4_av_ced_open(const char *path, bool use_mmap, int n_threads,
                   q4_av_ced_ctx_t **out_ctx, char *err_buf, size_t err_cap) {
    (void)use_mmap; (void)n_threads; (void)err_buf; (void)err_cap;
    if (!path || !out_ctx) return Q4_AUD_ERR_ARG;
    snprintf(g_last_ced_path, sizeof(g_last_ced_path), "%s", path);
    *out_ctx = (q4_av_ced_ctx_t *)&g_dummy_ced;
    return Q4_AUD_OK;
}

void q4_av_ced_close(q4_av_ced_ctx_t *ctx) {
    if (!ctx) return;
    atomic_store_explicit(&g_destroy_entered, 1, memory_order_release);
    int delay_ms = atomic_load_explicit(&g_close_delay_ms, memory_order_acquire);
    if (delay_ms > 0) {
        usleep((useconds_t)delay_ms * 1000u);
    }
    atomic_store_explicit(&g_destroy_finished, 1, memory_order_release);
}

uint32_t q4_av_ced_num_classes(const q4_av_ced_ctx_t *ctx) {
    return ctx ? 527u : 0u;
}

float q4_av_ced_speech_vad_threshold(const q4_av_ced_ctx_t *ctx) {
    (void)ctx;
    return 0.5f;
}

int q4_av_campp_open(const char *path, bool use_mmap, int n_threads,
                     q4_av_campp_ctx_t **out_ctx, char *err_buf, size_t err_cap) {
    (void)path; (void)use_mmap; (void)n_threads; (void)err_buf; (void)err_cap;
    *out_ctx = (q4_av_campp_ctx_t *)&g_dummy_campp;
    return Q4_AUD_OK;
}

void q4_av_campp_close(q4_av_campp_ctx_t *ctx) { (void)ctx; }

uint32_t q4_av_campp_embed_dim(const q4_av_campp_ctx_t *ctx) {
    return ctx ? 192u : 0u;
}

int q4_av_yunet_open(const char *path, bool use_mmap, int n_threads,
                     q4_av_yunet_ctx_t **out_ctx, char *err_buf, size_t err_cap) {
    (void)path; (void)use_mmap; (void)n_threads; (void)err_buf; (void)err_cap;
    *out_ctx = (q4_av_yunet_ctx_t *)&g_dummy_yunet;
    return Q4_AUD_OK;
}

void q4_av_yunet_close(q4_av_yunet_ctx_t *ctx) { (void)ctx; }

int q4_av_lrasd_open(const char *path, bool use_mmap, int n_threads,
                     q4_av_lrasd_ctx_t **out_ctx, char *err_buf, size_t err_cap) {
    (void)path; (void)use_mmap; (void)n_threads; (void)err_buf; (void)err_cap;
    *out_ctx = (q4_av_lrasd_ctx_t *)&g_dummy_lrasd;
    return Q4_AUD_OK;
}

void q4_av_lrasd_close(q4_av_lrasd_ctx_t *ctx) { (void)ctx; }

void q4_aud_scratch_release(void) {}

int q4_aud_wav_read_mono(const char *path, q4_aud_wav_t *out) {
    (void)path; (void)out;
    return Q4_AUD_ERR_IO;
}

int q4_aud_resample_linear(const float *in, size_t n_in,
                           uint32_t sr_in, uint32_t sr_out,
                           float **out_pcm, size_t *out_len) {
    (void)in; (void)n_in; (void)sr_in; (void)sr_out; (void)out_pcm; (void)out_len;
    return Q4_AUD_ERR_ARG;
}

void q4_av_diarize_cfg_default(q4_av_diarize_cfg_t *cfg) {
    if (cfg) memset(cfg, 0, sizeof(*cfg));
}

int q4_av_diarize_audio(const q4_av_ced_ctx_t *ced, const q4_av_campp_ctx_t *campp,
                        const float *pcm, size_t n_pcm, uint32_t sr,
                        const q4_av_diarize_cfg_t *cfg,
                        q4_av_diarize_result_t *out) {
    (void)ced; (void)campp; (void)pcm; (void)n_pcm; (void)sr; (void)cfg; (void)out;
    return Q4_AUD_ERR_ARG;
}

void q4_av_diarize_result_free(q4_av_diarize_result_t *res) { (void)res; }

int q4_av_attribute_burst(const q4_av_yunet_ctx_t *yunet, const q4_av_lrasd_ctx_t *lrasd,
                          const uint8_t *frames, uint32_t n_frames,
                          uint32_t width, uint32_t height, uint32_t channels,
                          bool is_bgr, const float *pcm_16k, size_t n_pcm,
                          uint32_t speaker_id, q4_av_burst_result_t *out) {
    (void)yunet; (void)lrasd; (void)frames; (void)n_frames;
    (void)width; (void)height; (void)channels; (void)is_bgr;
    (void)pcm_16k; (void)n_pcm;
    atomic_store_explicit(&g_burst_in_progress, 1, memory_order_release);
    while (!atomic_load_explicit(&g_burst_allow_finish, memory_order_acquire)) {
        usleep(1000u);
    }
    if (out) {
        memset(out, 0, sizeof(*out));
        out->speaker_id = speaker_id;
        snprintf(out->position, sizeof(out->position), "center");
    }
    return Q4_AUD_OK;
}

/* =========================================================================
 * Strict ART CheckJNI Mock Environment
 * ========================================================================= */

typedef struct mock_jstr_s {
    jchar *u16;
    jsize  len;
} mock_jstr_t;

typedef struct mock_jarr_s {
    void  *data;
    jsize  len;
} mock_jarr_t;

typedef struct mock_jni_state_s {
    jboolean pending_exc;
    int      checkjni_violations;
    int      active_str_pins;
    int      active_byte_pins;
    int      active_short_pins;
    int      fail_get_str_at;   /* 1-based call index to fail with OOM exception, 0=never */
    int      get_str_calls;
    bool     fail_new_str;
    bool     fail_get_bytes;
    bool     fail_get_shorts;
    mock_jstr_t *allocs[128];
    int      n_allocs;
} mock_jni_state_t;

static mock_jni_state_t g_jni;

static void checkjni_guard(const char *op) {
    if (g_jni.pending_exc) {
        fprintf(stderr, "CheckJNI VIOLATION: %s called while exception pending!\n", op);
        g_jni.checkjni_violations++;
    }
}

static jboolean JNICALL m_ExceptionCheck(JNIEnv *env) {
    (void)env;
    return g_jni.pending_exc;
}

static void JNICALL m_ExceptionClear(JNIEnv *env) {
    (void)env;
    g_jni.pending_exc = JNI_FALSE;
}

static jstring JNICALL m_NewString(JNIEnv *env, const jchar *unicode, jsize len) {
    (void)env;
    checkjni_guard("NewString");
    if (g_jni.fail_new_str) {
        g_jni.pending_exc = JNI_TRUE;
        return NULL;
    }
    mock_jstr_t *ms = (mock_jstr_t *)calloc(1u, sizeof(*ms));
    if (!ms) return NULL;
    if (len > 0) {
        ms->u16 = (jchar *)malloc((size_t)len * sizeof(jchar));
        if (!ms->u16) { free(ms); return NULL; }
        memcpy(ms->u16, unicode, (size_t)len * sizeof(jchar));
    }
    ms->len = len;
    if (g_jni.n_allocs < 128) g_jni.allocs[g_jni.n_allocs++] = ms;
    return (jstring)ms;
}

static jsize JNICALL m_GetStringLength(JNIEnv *env, jstring str) {
    (void)env;
    checkjni_guard("GetStringLength");
    const mock_jstr_t *ms = (const mock_jstr_t *)str;
    return ms ? ms->len : 0;
}

static const jchar * JNICALL m_GetStringChars(JNIEnv *env, jstring str, jboolean *isCopy) {
    (void)env;
    checkjni_guard("GetStringChars");
    g_jni.get_str_calls++;
    if (g_jni.fail_get_str_at > 0 && g_jni.get_str_calls == g_jni.fail_get_str_at) {
        g_jni.pending_exc = JNI_TRUE;
        return NULL;
    }
    const mock_jstr_t *ms = (const mock_jstr_t *)str;
    if (!ms) return NULL;
    if (isCopy) *isCopy = JNI_FALSE;
    g_jni.active_str_pins++;
    return ms->u16;
}

static void JNICALL m_ReleaseStringChars(JNIEnv *env, jstring str, const jchar *chars) {
    (void)env; (void)str; (void)chars;
    checkjni_guard("ReleaseStringChars");
    g_jni.active_str_pins--;
}

static jsize JNICALL m_GetArrayLength(JNIEnv *env, jarray array) {
    (void)env;
    checkjni_guard("GetArrayLength");
    const mock_jarr_t *ma = (const mock_jarr_t *)array;
    return ma ? ma->len : 0;
}

static jbyte * JNICALL m_GetByteArrayElements(JNIEnv *env, jbyteArray array, jboolean *isCopy) {
    (void)env;
    checkjni_guard("GetByteArrayElements");
    if (g_jni.fail_get_bytes) {
        g_jni.pending_exc = JNI_TRUE;
        return NULL;
    }
    const mock_jarr_t *ma = (const mock_jarr_t *)array;
    if (!ma) return NULL;
    if (isCopy) *isCopy = JNI_FALSE;
    g_jni.active_byte_pins++;
    return (jbyte *)ma->data;
}

static void JNICALL m_ReleaseByteArrayElements(JNIEnv *env, jbyteArray array, jbyte *elems, jint mode) {
    (void)env; (void)array; (void)elems; (void)mode;
    checkjni_guard("ReleaseByteArrayElements");
    g_jni.active_byte_pins--;
}

static jshort * JNICALL m_GetShortArrayElements(JNIEnv *env, jshortArray array, jboolean *isCopy) {
    (void)env;
    checkjni_guard("GetShortArrayElements");
    if (g_jni.fail_get_shorts) {
        g_jni.pending_exc = JNI_TRUE;
        return NULL;
    }
    const mock_jarr_t *ma = (const mock_jarr_t *)array;
    if (!ma) return NULL;
    if (isCopy) *isCopy = JNI_FALSE;
    g_jni.active_short_pins++;
    return (jshort *)ma->data;
}

static void JNICALL m_ReleaseShortArrayElements(JNIEnv *env, jshortArray array, jshort *elems, jint mode) {
    (void)env; (void)array; (void)elems; (void)mode;
    checkjni_guard("ReleaseShortArrayElements");
    g_jni.active_short_pins--;
}

static const struct JNINativeInterface_ g_mock_vtable = {
    .ExceptionCheck            = m_ExceptionCheck,
    .ExceptionClear            = m_ExceptionClear,
    .NewString                 = m_NewString,
    .GetStringLength           = m_GetStringLength,
    .GetStringChars            = m_GetStringChars,
    .ReleaseStringChars        = m_ReleaseStringChars,
    .GetArrayLength            = m_GetArrayLength,
    .GetByteArrayElements      = m_GetByteArrayElements,
    .ReleaseByteArrayElements  = m_ReleaseByteArrayElements,
    .GetShortArrayElements     = m_GetShortArrayElements,
    .ReleaseShortArrayElements = m_ReleaseShortArrayElements,
};

static void mock_jni_reset(void) {
    for (int i = 0; i < g_jni.n_allocs; i++) {
        free(g_jni.allocs[i]->u16);
        free(g_jni.allocs[i]);
    }
    memset(&g_jni, 0, sizeof(g_jni));
}

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __func__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            return 1;                                                          \
        }                                                                      \
    } while (0)

/* =========================================================================
 * Tests
 * ========================================================================= */

static int test_p1_1_utf8_and_checkjni(void) {
    JNIEnv env_val = &g_mock_vtable;
    JNIEnv *env = &env_val;

    /* 1a. Supplementary Unicode emoji U+1F600 (UTF-16 surrogate pair 0xD83D 0xDE00)
     *     MUST convert to standard RFC 3629 UTF-8 (F0 9F 98 80), NOT Modified-UTF-8! */
    mock_jni_reset();
    jchar emoji_u16[] = { '/', 't', 'm', 'p', '/', 0xD83Du, 0xDE00u, '.', 'q', '4' };
    mock_jstr_t s_emoji = { emoji_u16, (jsize)(sizeof(emoji_u16) / sizeof(emoji_u16[0])) };
    jlong h = Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeOpen(
        env, NULL, (jstring)&s_emoji, NULL, NULL, NULL, 2);
    CHECK(h > 0, "nativeOpen with emoji path failed");
    const char expected_utf8[] = "/tmp/\xF0\x9F\x98\x80.q4";
    CHECK(strcmp(g_last_ced_path, expected_utf8) == 0,
          "UTF-8 path corrupted (Modified-UTF-8?): got '%s'", g_last_ced_path);
    CHECK(g_jni.checkjni_violations == 0 && g_jni.active_str_pins == 0 && !g_jni.pending_exc,
          "CheckJNI state dirty after emoji nativeOpen");
    Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeClose(env, NULL, h);

    /* 1b. av_jni_new_utf8 supplementary Unicode round-trip + NewString OOM clearing */
    jstring js = av_jni_new_utf8(env, "ok-\xF0\x9F\x98\x80");
    CHECK(js != NULL, "av_jni_new_utf8 failed");
    mock_jstr_t *ms = (mock_jstr_t *)js;
    CHECK(ms->len == 5 && ms->u16[3] == 0xD83Du && ms->u16[4] == 0xDE00u,
          "av_jni_new_utf8 surrogate encoding mismatch");
    g_jni.fail_new_str = true;
    CHECK(av_jni_new_utf8(env, "oom") == NULL, "expected NULL on NewString OOM");
    CHECK(!g_jni.pending_exc && g_jni.checkjni_violations == 0,
          "av_jni_new_utf8 leaked pending exception on NewString OOM");
    g_jni.fail_new_str = false;

    /* 1c. nativeOpen GetStringChars OOM on 2nd arg -> must clear exception & avoid CheckJNI abort */
    mock_jni_reset();
    jchar a_u16[] = { 'a', '.', 'q', '4' };
    mock_jstr_t s_a = { a_u16, 4 };
    g_jni.fail_get_str_at = 2;
    h = Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeOpen(
        env, NULL, (jstring)&s_a, (jstring)&s_a, (jstring)&s_a, NULL, 2);
    CHECK(h == 0, "nativeOpen must fail when 2nd GetStringChars OOMs");
    CHECK(!g_jni.pending_exc && g_jni.checkjni_violations == 0 && g_jni.active_str_pins == 0,
          "nativeOpen OOM violated CheckJNI: exc=%u viol=%d pins=%d",
          g_jni.pending_exc, g_jni.checkjni_violations, g_jni.active_str_pins);

    /* 1d. nativeAttributeBurstJson: GetByteArrayElements OOM and GetShortArrayElements OOM */
    mock_jni_reset();
    h = Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeOpen(
        env, NULL, NULL, NULL, (jstring)&s_a, (jstring)&s_a, 2);
    CHECK(h > 0, "nativeOpen yunet+lrasd failed");

    jbyte  fbuf[12] = {0};
    jshort abuf[16] = {0};
    mock_jarr_t f_arr = { fbuf, 12 };
    mock_jarr_t a_arr = { abuf, 16 };

    /* Fail GetByteArrayElements */
    g_jni.fail_get_bytes = true;
    jstring r1 = Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeAttributeBurstJson(
        env, NULL, h, (jbyteArray)&f_arr, 1, 2, 2, 3, JNI_FALSE, (jshortArray)&a_arr, 16000, 1);
    CHECK(r1 != NULL && !g_jni.pending_exc && g_jni.checkjni_violations == 0 &&
          g_jni.active_byte_pins == 0 && g_jni.active_short_pins == 0,
          "GetByteArrayElements OOM CheckJNI failure");
    g_jni.fail_get_bytes = false;

    /* Succeed GetByteArrayElements, fail GetShortArrayElements -> MUST clear exc BEFORE ReleaseByteArrayElements! */
    g_jni.fail_get_shorts = true;
    jstring r2 = Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeAttributeBurstJson(
        env, NULL, h, (jbyteArray)&f_arr, 1, 2, 2, 3, JNI_FALSE, (jshortArray)&a_arr, 16000, 1);
    CHECK(r2 != NULL && !g_jni.pending_exc && g_jni.checkjni_violations == 0 &&
          g_jni.active_byte_pins == 0 && g_jni.active_short_pins == 0,
          "GetShortArrayElements OOM CheckJNI failure: exc=%u viol=%d bpins=%d spins=%d",
          g_jni.pending_exc, g_jni.checkjni_violations, g_jni.active_byte_pins, g_jni.active_short_pins);
    g_jni.fail_get_shorts = false;

    Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeClose(env, NULL, h);
    mock_jni_reset();
    printf("[PASS] test_p1_1_utf8_and_checkjni\n");
    return 0;
}

static int test_p1_2_and_p2_3_overflow_guards(void) {
    /* [P1-2] av_jni_mul_size_ok overflow guard */
    size_t out = 0u;
    CHECK(!av_jni_mul_size_ok((SIZE_MAX / sizeof(float)) + 1u, sizeof(float), &out),
          "P1-2: expected overflow rejection");
    CHECK(av_jni_mul_size_ok(1024u, sizeof(float), &out) && out == 4096u,
          "P1-2: valid multiply failed");

    /* [P2-3] sbuf_append_raw overflow & cap-doubling termination guard */
    sbuf_t sb;
    memset(&sb, 0, sizeof(sb));
    sb.len = SIZE_MAX - 4u;
    sbuf_append_raw(&sb, "overflow", 8u);
    CHECK(sb.oom && sb.data == NULL, "P2-3: sb.len + n + 1 overflow must set oom");

    /* Near SIZE_MAX / 2 cap doubling guard (must not infinite-loop!) */
    memset(&sb, 0, sizeof(sb));
    sb.cap = (SIZE_MAX / 2u) + 16u;
    sb.len = (SIZE_MAX / 2u) + 8u;
    sbuf_append_raw(&sb, "0123456789abcdef", 16u);
    CHECK(sb.oom, "P2-3: huge cap realloc must terminate cleanly with oom=true");

    /* Normal append still works */
    memset(&sb, 0, sizeof(sb));
    sbuf_append(&sb, "{\"ok\":true}");
    CHECK(!sb.oom && sb.data && strcmp(sb.data, "{\"ok\":true}") == 0,
          "P2-3: normal sbuf_append broken");
    free(sb.data);
    printf("[PASS] test_p1_2_and_p2_3_overflow_guards\n");
    return 0;
}

typedef struct close_race_arg_s {
    JNIEnv *env;
    jlong   handle;
    int     observed_finished;
} close_race_arg_t;

static void *closer_thread_fn(void *arg) {
    close_race_arg_t *ca = (close_race_arg_t *)arg;
    Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeClose(ca->env, NULL, ca->handle);
    ca->observed_finished = atomic_load_explicit(&g_destroy_finished, memory_order_acquire);
    return NULL;
}

static int test_p2_4_concurrent_native_close(void) {
    JNIEnv env_val = &g_mock_vtable;
    JNIEnv *env = &env_val;
    mock_jni_reset();

    jchar a_u16[] = { 'c', '.', 'q', '4' };
    mock_jstr_t s_a = { a_u16, 4 };
    jlong h = Java_com_harmony_qwen4_service_HarmonyAvVideoNative_nativeOpen(
        env, NULL, (jstring)&s_a, NULL, NULL, NULL, 2);
    CHECK(h > 0, "nativeOpen failed");

    atomic_store_explicit(&g_close_delay_ms, 50, memory_order_release);
    atomic_store_explicit(&g_destroy_entered, 0, memory_order_release);
    atomic_store_explicit(&g_destroy_finished, 0, memory_order_release);

    close_race_arg_t a1 = { env, h, 0 };
    close_race_arg_t a2 = { env, h, 0 };
    pthread_t t1, t2;
    CHECK(pthread_create(&t1, NULL, closer_thread_fn, &a1) == 0, "pthread_create t1 failed");
    /* Wait until t1 has entered av_jni_destroy_engine() (s->closing == true, s->eng == NULL) */
    while (!atomic_load_explicit(&g_destroy_entered, memory_order_acquire)) {
        usleep(1000u);
    }
    /* Now start t2 concurrently calling nativeClose(h): MUST wait until t1 finishes teardown! */
    CHECK(pthread_create(&t2, NULL, closer_thread_fn, &a2) == 0, "pthread_create t2 failed");
    pthread_join(t2, NULL);
    pthread_join(t1, NULL);
    atomic_store_explicit(&g_close_delay_ms, 0, memory_order_release);

    CHECK(a1.observed_finished == 1 && a2.observed_finished == 1,
          "P2-4: concurrent nativeClose returned before engine teardown finished! (t1=%d t2=%d)",
          a1.observed_finished, a2.observed_finished);

    mock_jni_reset();
    printf("[PASS] test_p2_4_concurrent_native_close\n");
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_p1_1_utf8_and_checkjni();
    rc |= test_p1_2_and_p2_3_overflow_guards();
    rc |= test_p2_4_concurrent_native_close();
    printf("SUMMARY: %s\n", rc == 0 ? "ALL PASSED" : "FAILED");
    return rc;
}
