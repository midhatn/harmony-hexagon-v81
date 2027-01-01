/* SPDX-License-Identifier: Apache-2.0
 *
 * test_v422_e4_jni_close.c — Host C11 Regression Tests for #369 #10
 *
 * Dual-mode host test covering BOTH JNI bridges without requiring an Android NDK:
 *   - Default mode:                tests src_reflex/harmony_reflex_jni.c
 *                                  (rf_jni_close concurrent teardown wait +
 *                                   rf_jni_mul_size_ok overflow guard)
 *   - -DV422_E4_TEST_AUDIO_JNI:    tests src_audio/q4_audio_jni.c
 *                                  (aud_jni_close & st_jni_close concurrent
 *                                   teardown wait + jbuf_append SIZE_MAX
 *                                   doubling-overflow guard)
 */

#define _GNU_SOURCE

#include <pthread.h>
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

#ifdef V422_E4_TEST_AUDIO_JNI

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
void q4_asr_result_free(q4_asr_result_t *res) { (void)res; }
uint32_t q4_tts_get_model_kind(const q4_tts_ctx_t *ctx) { (void)ctx; return 0u; }
int q4_tts_synthesize_to_wav(q4_tts_ctx_t *ctx, const char *utf8_text,
                             const char *lang_hint_opt, const char *out_wav_path,
                             float speed, uint32_t ode_steps, bool use_midpoint,
                             q4_tts_stats_t *out_stats) {
    (void)ctx; (void)utf8_text; (void)lang_hint_opt; (void)out_wav_path;
    (void)speed; (void)ode_steps; (void)use_midpoint; (void)out_stats;
    return Q4_AUD_ERR_ARG;
}
int q4_tts_synthesize_pcm16(q4_tts_ctx_t *ctx, const char *utf8_text,
                            const char *lang_hint_opt, float speed,
                            uint32_t ode_steps, bool use_midpoint,
                            uint32_t target_sample_rate, int16_t **out_pcm16,
                            size_t *out_n_samples, uint32_t *out_sample_rate,
                            q4_tts_stats_t *out_stats) {
    (void)ctx; (void)utf8_text; (void)lang_hint_opt; (void)speed;
    (void)ode_steps; (void)use_midpoint; (void)target_sample_rate;
    (void)out_pcm16; (void)out_n_samples; (void)out_sample_rate; (void)out_stats;
    return Q4_AUD_ERR_ARG;
}
int q4_tts_synthesize_pcm16_stream(q4_tts_ctx_t *ctx, const char *utf8_text,
                                   const char *lang_hint_opt, float speed,
                                   uint32_t ode_steps, bool use_midpoint,
                                   uint32_t target_sample_rate,
                                   q4_pcm_chunk_cb_t cb, void *user,
                                   q4_tts_stats_t *out_stats) {
    (void)ctx; (void)utf8_text; (void)lang_hint_opt; (void)speed;
    (void)ode_steps; (void)use_midpoint; (void)target_sample_rate;
    (void)cb; (void)user; (void)out_stats;
    return Q4_AUD_ERR_ARG;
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
int q4_aud_resample_linear(const float *in, size_t n_in, uint32_t sr_in,
                           uint32_t sr_out, float **out_pcm, size_t *out_len) {
    (void)in; (void)n_in; (void)sr_in; (void)sr_out; (void)out_pcm; (void)out_len;
    return Q4_AUD_ERR_ARG;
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
    printf("\n=== test_v422_e4_jni_close (AUDIO): %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

#else /* Reflex JNI mode */

#define Q4_RF_JNI_MOCK_HEADER "../tests/mock_jni_v422_e4.h"
#include "../src_reflex/harmony_reflex_jni.c"

/* =========================================================================
 * Controllable Backend Stubs for src_reflex/harmony_reflex_jni.c
 * ========================================================================= */

static _Atomic int g_rf_mark_closing_calls = 0;
static _Atomic int g_rf_close_entered      = 0;
static _Atomic int g_rf_close_finished     = 0;
static _Atomic int g_rf_close_calls        = 0;
static _Atomic int g_rf_close_delay_ms     = 60;

static int g_dummy_rf_eng;

void q4_reflex_cfg_default(q4_reflex_cfg_t *cfg) {
    if (cfg) memset(cfg, 0, sizeof(*cfg));
}
void q4_reflex_sample_cfg_default(q4_reflex_sample_cfg_t *scfg) {
    if (scfg) memset(scfg, 0, sizeof(*scfg));
}
int q4_reflex_open(const char *q4rf_path, const q4_reflex_cfg_t *cfg_opt,
                   q4_reflex_engine_t **out_eng, char *err_buf, size_t err_cap) {
    (void)q4rf_path; (void)cfg_opt; (void)err_buf; (void)err_cap;
    if (!out_eng) return Q4_RF_ERR_ARG;
    *out_eng = (q4_reflex_engine_t *)&g_dummy_rf_eng;
    return Q4_RF_OK;
}
void q4_reflex_mark_closing(q4_reflex_engine_t *eng) {
    (void)eng;
    atomic_fetch_add_explicit(&g_rf_mark_closing_calls, 1, memory_order_acq_rel);
}
void q4_reflex_close(q4_reflex_engine_t *eng) {
    (void)eng;
    atomic_fetch_add_explicit(&g_rf_close_calls, 1, memory_order_acq_rel);
    atomic_store_explicit(&g_rf_close_entered, 1, memory_order_release);
    int d = atomic_load_explicit(&g_rf_close_delay_ms, memory_order_acquire);
    if (d > 0) usleep((useconds_t)d * 1000u);
    atomic_store_explicit(&g_rf_close_finished, 1, memory_order_release);
}
void q4_reflex_reset(q4_reflex_engine_t *eng) { (void)eng; }
int q4_reflex_set_bus_pace(q4_reflex_engine_t *eng, float max_tok_s) {
    (void)eng; (void)max_tok_s; return Q4_RF_OK;
}
int q4_reflex_set_core_affinity(q4_reflex_engine_t *eng, uint64_t core_mask,
                                uint64_t *out_applied_mask) {
    (void)eng; (void)core_mask; if (out_applied_mask) *out_applied_mask = 0ULL; return Q4_RF_OK;
}
void q4_reflex_cancel(q4_reflex_engine_t *eng) { (void)eng; }
void q4_reflex_clear_cancel(q4_reflex_engine_t *eng) { (void)eng; }
int q4_reflex_prefill(q4_reflex_engine_t *eng, const int32_t *token_ids,
                      uint32_t n_tokens, float *out_logits_opt, uint32_t logits_cap) {
    (void)eng; (void)token_ids; (void)n_tokens; (void)out_logits_opt; (void)logits_cap;
    return Q4_RF_OK;
}
int q4_reflex_step(q4_reflex_engine_t *eng, int32_t token_id,
                   const q4_reflex_sample_cfg_t *sample_opt, float *out_logits_opt,
                   uint32_t logits_cap, int32_t *out_next_token) {
    (void)eng; (void)token_id; (void)sample_opt; (void)out_logits_opt; (void)logits_cap;
    if (out_next_token) *out_next_token = 0;
    return Q4_RF_OK;
}
int q4_reflex_generate(q4_reflex_engine_t *eng, const int32_t *prompt_ids,
                       uint32_t n_prompt, uint32_t max_new_tokens,
                       const q4_reflex_sample_cfg_t *sample_opt,
                       q4_reflex_token_cb cb_opt, void *cb_user,
                       int32_t *out_tokens, uint32_t *out_n_generated) {
    (void)eng; (void)prompt_ids; (void)n_prompt; (void)max_new_tokens;
    (void)sample_opt; (void)cb_opt; (void)cb_user; (void)out_tokens;
    if (out_n_generated) *out_n_generated = 0u;
    return Q4_RF_OK;
}
char *q4_reflex_format_stats_json(const q4_reflex_engine_t *eng) {
    (void)eng;
    return strdup("{}");
}
int q4_reflex_slot_create(q4_reflex_engine_t *eng, int32_t *out_slot_id) {
    (void)eng; if (out_slot_id) *out_slot_id = 0; return Q4_RF_OK;
}
int q4_reflex_slot_reset(q4_reflex_engine_t *eng, int32_t slot_id) {
    (void)eng; (void)slot_id; return Q4_RF_OK;
}
int q4_reflex_slot_select(q4_reflex_engine_t *eng, int32_t slot_id) {
    (void)eng; (void)slot_id; return Q4_RF_OK;
}
int q4_reflex_slot_destroy(q4_reflex_engine_t *eng, int32_t slot_id) {
    (void)eng; (void)slot_id; return Q4_RF_OK;
}
int q4_reflex_set_tps_cap(q4_reflex_engine_t *eng, float max_tps) {
    (void)eng; (void)max_tps; return Q4_RF_OK;
}
int q4_reflex_route_intent(q4_reflex_engine_t *eng, const int32_t *prompt_ids,
                           uint32_t n_prompt, const int32_t route_token_ids[Q4_RF_ROUTE_COUNT],
                           const int32_t handle_token_ids[Q4_RF_HANDLE_COUNT],
                           bool enforce_none_for_local, q4_rf_route_result_t *out_res) {
    (void)eng; (void)prompt_ids; (void)n_prompt; (void)route_token_ids;
    (void)handle_token_ids; (void)enforce_none_for_local; (void)out_res;
    return Q4_RF_ERR_ARG;
}

typedef struct rf_close_arg_s {
    jlong handle;
    int   saw_done;
} rf_close_arg_t;

static void *rf_closer_thread(void *p) {
    rf_close_arg_t *a = (rf_close_arg_t *)p;
    Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeClose(NULL, NULL, a->handle);
    a->saw_done = atomic_load_explicit(&g_rf_close_finished, memory_order_acquire);
    return NULL;
}

static void test_rf_jni_concurrent_close(void) {
    printf("--- [Reflex JNI #369 #10] Concurrent rf_jni_close() teardown wait ---\n");
    atomic_store(&g_rf_mark_closing_calls, 0);
    atomic_store(&g_rf_close_entered, 0);
    atomic_store(&g_rf_close_finished, 0);
    atomic_store(&g_rf_close_calls, 0);

    jlong h = rf_jni_register((q4_reflex_engine_t *)&g_dummy_rf_eng);
    CHECK(h > 0, "rf_jni_register returns valid handle");

    q4_reflex_engine_t *acq = rf_jni_acquire(h);
    CHECK(acq == (q4_reflex_engine_t *)&g_dummy_rf_eng, "rf_jni_acquire succeeds before close");

    rf_close_arg_t a1 = { h, 0 }, a2 = { h, 0 }, a3 = { h, 0 };
    pthread_t t1, t2, t3;
    CHECK(pthread_create(&t1, NULL, rf_closer_thread, &a1) == 0, "spawn rf closer t1");

    for (int i = 0; i < 200 && atomic_load(&g_rf_mark_closing_calls) == 0; i++) usleep(1000u);
    CHECK(atomic_load(&g_rf_mark_closing_calls) == 1, "t1 called q4_reflex_mark_closing");
    CHECK(rf_jni_acquire(h) == NULL, "new rf_jni_acquire rejected while closing");

    rf_jni_release(h);
    for (int i = 0; i < 200 && atomic_load(&g_rf_close_entered) == 0; i++) usleep(1000u);
    CHECK(atomic_load(&g_rf_close_entered) == 1, "t1 entered q4_reflex_close");
    CHECK(atomic_load(&g_rf_close_finished) == 0, "rf teardown still running when t2/t3 start");

    CHECK(pthread_create(&t2, NULL, rf_closer_thread, &a2) == 0, "spawn concurrent rf closer t2");
    CHECK(pthread_create(&t3, NULL, rf_closer_thread, &a3) == 0, "spawn concurrent rf closer t3");

    pthread_join(t2, NULL);
    pthread_join(t3, NULL);
    pthread_join(t1, NULL);

    CHECK(a1.saw_done == 1, "rf closer t1 returned after teardown");
    CHECK(a2.saw_done == 1, "concurrent rf closer t2 did NOT return prematurely");
    CHECK(a3.saw_done == 1, "concurrent rf closer t3 did NOT return prematurely");
    CHECK(atomic_load(&g_rf_close_calls) == 1, "q4_reflex_close called exactly once");
    CHECK(rf_jni_acquire(h) == NULL, "rf handle invalid after teardown");

    Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeClose(NULL, NULL, h);
    CHECK(atomic_load(&g_rf_close_calls) == 1, "repeat rf nativeClose after teardown is no-op");
}

static void test_rf_jni_overflow_helper(void) {
    printf("--- [Reflex JNI] rf_jni_mul_size_ok() overflow guard ---\n");
    size_t out = 0u;
    CHECK(rf_jni_mul_size_ok(0u, SIZE_MAX, &out) && out == 0u, "0 * SIZE_MAX == 0");
    CHECK(rf_jni_mul_size_ok(1024u, 4u, &out) && out == 4096u, "1024 * 4 == 4096");
    CHECK(!rf_jni_mul_size_ok((SIZE_MAX / 4u) + 1u, 4u, &out), "rejects size_t overflow");
}

int main(void) {
    test_rf_jni_concurrent_close();
    test_rf_jni_overflow_helper();
    printf("\n=== test_v422_e4_jni_close (REFLEX): %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

#endif /* V422_E4_TEST_AUDIO_JNI */
