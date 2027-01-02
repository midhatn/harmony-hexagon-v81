/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * android_jni.c - Thin zero-overhead Android 16 JNI lifecycle bridge for
 *                 "Harmony: Chat with Qwen4" (com.harmony.qwen4.engine.HarmonyNative)
 *
 * Design invariants (#456):
 *   - ZERO per-token JNI callbacks on the hot inference loop: inference & SSE
 *     streaming run 100% inside native C pthreads via http_server.c on
 *     127.0.0.1:<port>/v1 -> 0.0% tok/s degradation vs standalone CLI q4-npu!
 *   - Prepends semicolon-delimited dspLibDir to ADSP_LIBRARY_PATH and
 *     CDSP_LIBRARY_PATH before FastRPC open; NEVER touches LD_LIBRARY_PATH!
 *   - Uses runtime dlopen("libcdsprpc.so") via src/fastrpc_dl.c (ZERO libcdsprpc.so
 *     in DT_NEEDED, ZERO RUNPATH/RPATH, 16 KB ELF LOAD Align 0x4000).
 *   - Lock-free / non-blocking telemetry & running/busy checks prevent Android UI
 *     ANR even while multi-GB weights are loading in nativeStartServer().
 *   - Thermal shedding via nativeSetThermalStatus() sheds Oryon CPU worker threads
 *     ONLY at Android thermal status >= 2 (MODERATE), NEVER on 1 (LIGHT).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "q4_flashadapter_kv.h"
#include "q4_engram_hotpin.h"
#include "adpf_hint.h"
#include "thermal_guard.h"

#include <jni.h>
#include <android/log.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#define HARMONY_LOG_TAG "HarmonyEngine"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  HARMONY_LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN,  HARMONY_LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, HARMONY_LOG_TAG, __VA_ARGS__)

typedef struct harmony_owned_cfg {
    char *model_path;
    char *engram_path;
    char *tokenizer_path;
    char *dflash2_path;
    char *vision_path;
    char *profile_path;
    char *kv_spill_path;
    char *prefix_cache_dir;
    char *state_cache_dir;
    char *dense_overlay_path;
    char *lm_head_w2_path;
    char *frspec_vocab_path;
    char *engram_warmseed_path;
    char *dsp_lib_dir;
    char *bind_host;
    char *api_key;
    char *moe_tier2_mode;
} harmony_owned_cfg_t;

static void harmony_owned_cfg_free(harmony_owned_cfg_t *c) {
    if (!c) return;
    free(c->model_path);
    free(c->engram_path);
    free(c->tokenizer_path);
    free(c->dflash2_path);
    free(c->vision_path);
    free(c->profile_path);
    free(c->kv_spill_path);
    free(c->prefix_cache_dir);
    free(c->state_cache_dir);
    free(c->dense_overlay_path);
    free(c->lm_head_w2_path);
    free(c->frspec_vocab_path);
    free(c->engram_warmseed_path);
    free(c->dsp_lib_dir);
    free(c->bind_host);
    free(c->api_key);
    free(c->moe_tier2_mode);
    memset(c, 0, sizeof(*c));
}

static q4_engine_t *open_engine_drop_bad_frspec(q4_engine_config_t *ecfg,
                                                char **owned_frspec,
                                                const char *phase) {
    bool dropped = false;
    q4_engine_t *eng = q4_engine_open_with_frspec_fallback(ecfg, &dropped);
    if (dropped) {
        LOGW("%s: FR-Spec .q4vp rejected ('%s'); continuing cleanly without FR-Spec vocab",
             phase, (owned_frspec && *owned_frspec) ? *owned_frspec : "");
        if (owned_frspec) {
            free(*owned_frspec);
            *owned_frspec = NULL;
        }
        ecfg->frspec_vocab_path = NULL;
    }
    return eng;
}

static char *dup_jstr_checked(JNIEnv *env, jstring js, bool *out_failed) {
    if (out_failed) *out_failed = false;
    if (!js) return NULL;
    if (!env) {
        if (out_failed) *out_failed = true;
        return NULL;
    }
    if ((*env)->ExceptionCheck(env)) {
        if (out_failed) *out_failed = true;
        return NULL;
    }
    const char *utf = (*env)->GetStringUTFChars(env, js, NULL);
    if (!utf) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        if (out_failed) *out_failed = true;
        return NULL;
    }
    char *copy = NULL;
    if (utf[0] != '\0') {
        copy = strdup(utf);
        if (!copy && out_failed) *out_failed = true;
    }
    (*env)->ReleaseStringUTFChars(env, js, utf);
    return copy;
}

static char *dup_jstr_opt(JNIEnv *env, jstring js) {
    return dup_jstr_checked(env, js, NULL);
}

static char *detect_sibling_profile(const char *model_path) {
    if (!model_path || !model_path[0]) return NULL;
    const char *slash = strrchr(model_path, '/');
    if (!slash) return NULL;
    size_t dlen = (size_t)(slash - model_path);
    size_t need = dlen + 32u;
    char *p = (char *)malloc(need);
    if (!p) return NULL;
    snprintf(p, need, "%.*s/expert_freq_40x256.q4p", (int)dlen, model_path);
    if (access(p, R_OK) == 0) return p;
    free(p);
    return NULL;
}

static char *build_sibling_kv_spill_path(const char *model_path) {
    return q4_build_sibling_kv_spill_path(model_path);
}

/* BS-S1: derive <sibling_dir>/prefix_cache with mkdir(0700) + >= 1.5 GiB free storage guard */
static char *prepare_sibling_prefix_cache_dir(const char *model_path) {
    if (!model_path || !model_path[0]) return NULL;
    const char *slash = strrchr(model_path, '/');
    if (!slash) return NULL;
    size_t dlen = (size_t)(slash - model_path);
    size_t need = dlen + 16u;
    char *dir = (char *)malloc(need);
    if (!dir) return NULL;
    snprintf(dir, need, "%.*s/prefix_cache", (int)dlen, model_path);
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
        LOGW("BS-S1 prefix_cache disabled: mkdir('%s') errno=%d", dir, errno);
        free(dir);
        return NULL;
    }
    struct statvfs sv;
    if (statvfs(dir, &sv) != 0) {
        LOGW("BS-S1 prefix_cache disabled: statvfs('%s') failed", dir);
        free(dir);
        return NULL;
    }
    const uint64_t avail_b = (uint64_t)sv.f_bavail * (uint64_t)(sv.f_frsize ? sv.f_frsize : sv.f_bsize);
    const uint64_t min_free_b = 1536ULL * 1024ULL * 1024ULL; /* 1.5 GiB free guard */
    if (avail_b < min_free_b) {
        LOGW("BS-S1 prefix_cache disabled: low storage (%.1f MiB free < 1536 MiB)",
             (double)avail_b / 1048576.0);
        free(dir);
        return NULL;
    }
    return dir;
}

static pthread_mutex_t g_dsp_env_mu = PTHREAD_MUTEX_INITIALIZER;
static char            g_dsp_env_applied[768] = {0};
static _Atomic bool    g_running      = false;

static void configure_dsp_library_paths(const char *dsp_lib_dir) {
    /* Prepend semicolon-delimited dspLibDir to ADSP_LIBRARY_PATH & CDSP_LIBRARY_PATH.
     * NEVER touch LD_LIBRARY_PATH on Android 16!
     * Serialized via g_dsp_env_mu and idempotent; refuse mutating process-global environ
     * via setenv() while HTTP worker threads are live (prevents POSIX UB with getenv()). */
    const char *sys_paths = "/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp";
    char buf[1024];
    if (dsp_lib_dir && dsp_lib_dir[0]) {
        snprintf(buf, sizeof(buf), "%s;%s", dsp_lib_dir, sys_paths);
    } else {
        snprintf(buf, sizeof(buf), "%s", sys_paths);
    }
    pthread_mutex_lock(&g_dsp_env_mu);
    const char *cur_adsp = getenv("ADSP_LIBRARY_PATH");
    const char *cur_cdsp = getenv("CDSP_LIBRARY_PATH");
    const bool already_same = (g_dsp_env_applied[0] != '\0' && strcmp(g_dsp_env_applied, buf) == 0 &&
                               cur_adsp && strcmp(cur_adsp, buf) == 0 &&
                               cur_cdsp && strcmp(cur_cdsp, buf) == 0);
    if (!already_same && !atomic_load_explicit(&g_running, memory_order_acquire)) {
        /* Never overwrite an explicit non-empty app dsp_lib_dir with a bare system fallback */
        const bool downgrade_to_empty = ((!dsp_lib_dir || !dsp_lib_dir[0]) && g_dsp_env_applied[0] != '\0');
        if (!downgrade_to_empty) {
            (void)setenv("ADSP_LIBRARY_PATH", buf, 1);
            (void)setenv("CDSP_LIBRARY_PATH", buf, 1);
            snprintf(g_dsp_env_applied, sizeof(g_dsp_env_applied), "%s", buf);
        }
    }
    pthread_mutex_unlock(&g_dsp_env_mu);
}

/* ---- Global native runtime state guarded by short-held g_jni_mu ---- */
static pthread_mutex_t     g_jni_mu        = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t      g_trans_cv      = PTHREAD_COND_INITIALIZER;
static q4_engine_t        *g_eng           = NULL;
static q4_http_server_t   *g_srv           = NULL;
static q4_adpf_hint_t     *g_adpf          = NULL;
static pthread_t           g_srv_thread;
static bool                g_has_thread        = false;
static bool                g_srv_thread_exited = false;
static pthread_t           g_ws_thread;
static bool                g_has_ws_thread = false;
static _Atomic bool        g_ws_cancel     = false;
static bool                g_starting      = false;
static bool                g_transitioning = false;
static bool                g_stopping      = false;
static _Atomic bool        g_suspended    = false;
static _Atomic int         g_thermal_lvl  = 0;
static _Atomic int32_t     g_srv_tid      = 0;
static harmony_owned_cfg_t g_owned_cfg;
static q4_engine_config_t  g_saved_ecfg;
static bool                g_has_saved_ecfg = false;
static bool                g_lm_head_w2_auto_discovered = false;
static char                g_error_msg[256];

typedef struct harmony_ws_thread_arg {
    q4_engine_t *eng;
    char        *ws_path; /* Heap-owned copy; freed by warmseed_thread_fn */
    const char  *phase;   /* Static literal */
} harmony_ws_thread_arg_t;

static void *warmseed_thread_fn(void *arg) {
    harmony_ws_thread_arg_t *wa = (harmony_ws_thread_arg_t *)arg;
    if (!wa) return NULL;
    const uint64_t t0 = q4_now_ns();
    q4_engram_lru_stats_t lst;
    memset(&lst, 0, sizeof(lst));
    int64_t ws_rc = q4_engine_apply_engram_warmseed_cancellable(
        wa->eng, wa->ws_path, &g_ws_cancel, &lst);
    const double elapsed_ms = (double)(q4_now_ns() - t0) * 1e-6;
    const bool cancelled = atomic_load_explicit(&g_ws_cancel, memory_order_acquire);
    if (ws_rc >= 0) {
        if (cancelled) {
            LOGI("%s: async Q4WS warm-seed cancelled cleanly after %lld rows in %.1f ms",
                 wa->phase, (long long)ws_rc, elapsed_ms);
        } else {
            LOGI("%s: async Q4WS v1 warm-seed loaded %lld rows from '%s' in %.1f ms (used=%u/%u rows, resident=%.2f MiB)",
                 wa->phase, (long long)ws_rc, wa->ws_path, elapsed_ms,
                 (unsigned)lst.used_rows, (unsigned)lst.capacity_rows,
                 (double)lst.bytes_resident / (1024.0 * 1024.0));
        }
    } else if (ws_rc == Q4_HOTPIN_ERR_STATE) {
        LOGI("%s: skipping async Q4WS warm-seed '%s' (PLE LRU disabled or no Q4E2 Engram)",
             wa->phase, wa->ws_path);
    } else {
        LOGW("%s: rejected invalid/corrupt Q4WS warm-seed '%s' (rc=%lld); continuing with cold PLE LRU",
             wa->phase, wa->ws_path, (long long)ws_rc);
    }
    free(wa->ws_path);
    free(wa);
    return NULL;
}

/* Spawn non-blocking background warm-seed thread AFTER engine + HTTP are ready (0 ms launch overhead).
 * Caller MUST be serialized under g_starting or g_transitioning with no prior warm-seed thread active. */
static bool launch_async_warmseed_thread(q4_engine_t *eng,
                                         const char *ws_path,
                                         const char *phase,
                                         pthread_t *out_th) {
    if (!eng || !ws_path || !ws_path[0] || !out_th) return false;
    q4_engram_ctx_t *eg = q4_engine_engram(eng);
    if (!eg || !q4_engram_header(eg) || !q4_engram_get_ple_lru(eg)) {
        LOGI("%s: skipping async Q4WS warm-seed '%s' (PLE LRU disabled or no Q4E2 Engram)",
             phase, ws_path);
        return false;
    }
    q4_engram_lru_stats_t pre;
    q4_engram_get_lru_stats(eg, &pre);
    if (pre.capacity_rows == 0u) {
        LOGI("%s: skipping async Q4WS warm-seed '%s' (PLE LRU disabled)",
             phase, ws_path);
        return false;
    }
    harmony_ws_thread_arg_t *wa = (harmony_ws_thread_arg_t *)calloc(1u, sizeof(*wa));
    if (!wa) return false;
    wa->ws_path = strdup(ws_path);
    if (!wa->ws_path) {
        free(wa);
        return false;
    }
    wa->eng   = eng;
    wa->phase = phase;
    atomic_store_explicit(&g_ws_cancel, false, memory_order_release);
    if (pthread_create(out_th, NULL, warmseed_thread_fn, wa) != 0) {
        LOGW("%s: failed to spawn async Q4WS warm-seed thread for '%s'; continuing with cold PLE LRU",
             phase, ws_path);
        free(wa->ws_path);
        free(wa);
        return false;
    }
    return true;
}

static void set_error_locked(const char *msg) {
    snprintf(g_error_msg, sizeof(g_error_msg), "%s", msg ? msg : "");
}

static void *http_server_thread_fn(void *arg) {
    q4_http_server_t *srv = (q4_http_server_t *)arg;
    int32_t tid = q4_adpf_current_tid();
    pthread_mutex_lock(&g_jni_mu);
    atomic_store_explicit(&g_srv_tid, tid, memory_order_release);
    if (!atomic_load_explicit(&g_suspended, memory_order_acquire)) {
        /* While g_starting==true, neither suspend nor stop can destroy srv->adpf;
         * after startup completes, read strictly from g_adpf under g_jni_mu to prevent UAF. */
        q4_adpf_hint_t *adpf = g_adpf ? g_adpf : (g_starting ? q4_http_get_adpf(srv) : NULL);
        if (adpf) q4_adpf_hint_attach_base_tid(adpf, tid);
    }
    pthread_mutex_unlock(&g_jni_mu);
    LOGI("HTTP server thread started on port %u", (unsigned)q4_http_port(srv));
    (void)q4_http_serve_blocking(srv);
    /* Synchronize ADPF session close & early-exit flag under g_jni_mu (#373 #1):
     * prevents UAF vs nativeSuspendEngine's q4_adpf_hint_destroy() and prevents
     * nativeStartServer from overwriting g_running=false after an early thread exit. */
    pthread_mutex_lock(&g_jni_mu);
    if (g_adpf) {
        q4_adpf_hint_close_session(g_adpf);
    }
    g_srv_thread_exited = true;
    atomic_store_explicit(&g_srv_tid, 0, memory_order_release);
    atomic_store_explicit(&g_running, false, memory_order_release);
    pthread_mutex_unlock(&g_jni_mu);
    LOGI("HTTP server thread exited cleanly");
    return NULL;
}

static void stop_server_internal_ex(bool caller_holds_starting) {
    q4_http_server_t   *srv  = NULL;
    q4_engine_t        *eng  = NULL;
    q4_adpf_hint_t     *adpf = NULL;
    pthread_t           th;
    bool                has_th = false;
    pthread_t           ws_th;
    bool                has_ws = false;
    harmony_owned_cfg_t old_cfg;
    memset(&old_cfg, 0, sizeof(old_cfg));

    pthread_mutex_lock(&g_jni_mu);
    /* Wait until any in-flight suspend/resume (and any concurrent start/stop) finishes cleanly
     * so teardown never frees g_srv / g_eng / g_adpf / g_owned_cfg out from under a transition. */
    while (g_transitioning || g_stopping || (!caller_holds_starting && g_starting)) {
        pthread_cond_wait(&g_trans_cv, &g_jni_mu);
    }
    g_stopping       = true;
    srv              = g_srv;
    eng              = g_eng;
    adpf             = g_adpf;
    th               = g_srv_thread;
    has_th           = g_has_thread;
    if (g_has_ws_thread) {
        atomic_store_explicit(&g_ws_cancel, true, memory_order_release);
        ws_th           = g_ws_thread;
        has_ws          = true;
        g_has_ws_thread = false;
    }
    old_cfg          = g_owned_cfg;
    g_srv               = NULL;
    g_eng               = NULL;
    g_adpf              = NULL;
    g_has_thread        = false;
    g_srv_thread_exited = false;
    g_has_saved_ecfg    = false;
    g_lm_head_w2_auto_discovered = false;
    memset(&g_owned_cfg, 0, sizeof(g_owned_cfg));
    memset(&g_saved_ecfg, 0, sizeof(g_saved_ecfg));
    atomic_store_explicit(&g_suspended, false, memory_order_release);
    atomic_store_explicit(&g_running, false, memory_order_release);
    pthread_mutex_unlock(&g_jni_mu);

    if (srv) {
        uint64_t shred_ns = 0ULL;
        (void)q4_http_shred_kv_aead(srv, "native_stop", false, &shred_ns);
        if (shred_ns > 0ULL) {
            LOGI("nativeStopServer: 0 ms KV AEAD crypto-shred complete (%llu ns)",
                 (unsigned long long)shred_ns);
        }
        q4_http_stop(srv);
    }
    /* Strictly cancel + join background warm-seed thread BEFORE closing eng! */
    if (has_ws) (void)pthread_join(ws_th, NULL);
    if (has_th) (void)pthread_join(th, NULL);
    if (srv) q4_http_destroy(srv);
    if (adpf) {
        q4_adpf_hint_close_session(adpf);
        q4_adpf_hint_destroy(adpf);
    }
    if (eng) q4_engine_close(eng);
    harmony_owned_cfg_free(&old_cfg);

    pthread_mutex_lock(&g_jni_mu);
    g_stopping = false;
    pthread_cond_broadcast(&g_trans_cv);
    pthread_mutex_unlock(&g_jni_mu);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeStartServer(
    JNIEnv *env,
    jclass  clazz,
    jstring jModelPath,
    jstring jEngramPath,
    jstring jTokenizerPath,
    jstring jDflash2Path,
    jstring jVisionPath,
    jstring jDspLibDir,
    jstring jBindHost,
    jint    port,
    jstring jApiKey,
    jint    maxContext,
    jint    ramBudgetMb,
    jint    enableShortlist,
    jstring jMoeTier2Mode) {
    (void)clazz;

    /* Serialize concurrent start attempts without blocking telemetry reads */
    pthread_mutex_lock(&g_jni_mu);
    if (g_starting || g_transitioning || g_stopping) {
        pthread_mutex_unlock(&g_jni_mu);
        LOGW("nativeStartServer rejected: startup, stop, or suspend/resume already in progress");
        return -1;
    }
    bool need_stop = (g_srv != NULL || g_eng != NULL || g_has_thread || g_has_ws_thread);
    g_starting = true;
    set_error_locked("");
    pthread_mutex_unlock(&g_jni_mu);

    if (need_stop) {
        stop_server_internal_ex(true);
    }

    harmony_owned_cfg_t ocfg;
    memset(&ocfg, 0, sizeof(ocfg));
    bool jstr_err = false, e = false;
    ocfg.model_path     = dup_jstr_checked(env, jModelPath, &e);     jstr_err |= e;
    ocfg.engram_path    = dup_jstr_checked(env, jEngramPath, &e);    jstr_err |= e;
    ocfg.tokenizer_path = dup_jstr_checked(env, jTokenizerPath, &e); jstr_err |= e;
    ocfg.dflash2_path   = dup_jstr_checked(env, jDflash2Path, &e);   jstr_err |= e;
    ocfg.vision_path    = dup_jstr_checked(env, jVisionPath, &e);    jstr_err |= e;
    ocfg.dsp_lib_dir    = dup_jstr_checked(env, jDspLibDir, &e);     jstr_err |= e;
    ocfg.bind_host      = dup_jstr_checked(env, jBindHost, &e);      jstr_err |= e;
    ocfg.api_key        = dup_jstr_checked(env, jApiKey, &e);        jstr_err |= e;
    ocfg.moe_tier2_mode = dup_jstr_checked(env, jMoeTier2Mode, &e);  jstr_err |= e;
    if (jstr_err) {
        LOGE("nativeStartServer: failed to copy JNI string argument (JNI/OOM); refusing partial startup");
        pthread_mutex_lock(&g_jni_mu);
        set_error_locked("Failed to copy startup JNI argument");
        g_starting = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        harmony_owned_cfg_free(&ocfg);
        return -2;
    }
    ocfg.profile_path   = detect_sibling_profile(ocfg.model_path);
    ocfg.state_cache_dir = q4_parse_state_cache_dir_env(getenv("HARMONY_STATE_CACHE_DIR"));
    if (!ocfg.state_cache_dir) {
        ocfg.prefix_cache_dir = prepare_sibling_prefix_cache_dir(ocfg.model_path);
    }
    {
        const char *ov_env = getenv("HARMONY_DENSE_OVERLAY");
        if (ov_env && ov_env[0]) {
            ocfg.dense_overlay_path = strdup(ov_env);
        }
    }
    /* #1701 GAP-A03: Wire W2_LMHEAD (.q4sc) via Q4_LM_HEAD_W2_PATH env or trunk-matched sibling auto-discovery */
    bool lm_head_w2_auto_discovered = false;
    {
        char w2_path_buf[1024];
        const char *w2_env = getenv("Q4_LM_HEAD_W2_PATH");
        const char *w2_en  = getenv("Q4_LM_HEAD_W2");
        if (q4_resolve_sibling_lm_head_w2_path(ocfg.model_path, w2_env, w2_en,
                                               w2_path_buf, sizeof(w2_path_buf))) {
            ocfg.lm_head_w2_path       = strdup(w2_path_buf);
            lm_head_w2_auto_discovered = !(w2_env && w2_env[0]);
            LOGI("W2_LMHEAD sidecar enabled (%s): %s",
                 lm_head_w2_auto_discovered ? "sibling" : "env",
                 ocfg.lm_head_w2_path ? ocfg.lm_head_w2_path : "(oom)");
        } else {
            LOGI("W2_LMHEAD sidecar absent/disabled (Q4_LM_HEAD_W2_PATH=%s, Q4_LM_HEAD_W2=%s)",
                 (w2_env && w2_env[0]) ? w2_env : "unset",
                 (w2_en && w2_en[0]) ? w2_en : "unset");
        }
    }
    /* v4.0.0: Optional FR-Spec .q4vp vocab permutation & Q4WS v1 Engram warm-seed (0 JNI ABI breaks!) */
    {
        const char *fs_env = getenv("HARMONY_FRSPEC_VOCAB");
        bool fs_set = false;
        ocfg.frspec_vocab_path = q4_parse_readable_file_env(fs_env, &fs_set);
        if (ocfg.frspec_vocab_path) {
            LOGI("FR-Spec vocab enabled (env): %s", ocfg.frspec_vocab_path);
        } else if (fs_set) {
            LOGW("FR-Spec: ignoring missing/unreadable HARMONY_FRSPEC_VOCAB='%s'", fs_env);
        }
    }
    {
        const char *ws_env = getenv("HARMONY_ENGRAM_WARMSEED");
        bool ws_set = false;
        ocfg.engram_warmseed_path = q4_parse_readable_file_env(ws_env, &ws_set);
        if (!ocfg.engram_warmseed_path && ws_set) {
            LOGW("Engram warm-seed: ignoring missing/unreadable HARMONY_ENGRAM_WARMSEED='%s'", ws_env);
        }
    }

    if (!ocfg.model_path) {
        LOGE("nativeStartServer: modelPath is null or empty");
        pthread_mutex_lock(&g_jni_mu);
        set_error_locked("modelPath is required");
        g_starting = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        harmony_owned_cfg_free(&ocfg);
        return -2;
    }

    configure_dsp_library_paths(ocfg.dsp_lib_dir);

    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.model_path        = ocfg.model_path;
    ecfg.engram_path       = ocfg.engram_path;
    ecfg.tokenizer_path    = ocfg.tokenizer_path;
    ecfg.dflash2_path      = ocfg.dflash2_path;
    ecfg.vision_path       = ocfg.vision_path;
    ecfg.expert_profile_in = ocfg.profile_path;
    ecfg.max_context       = q4_clamp_max_context((int32_t)maxContext);
    ecfg.kv_resident_toks  = 16384u; /* Fixed ~137.5 MiB K8V4 / ~181.5 MiB INT8 hot RAM cap even at 1M */
    {
        char *spill_path = build_sibling_kv_spill_path(ocfg.model_path);
        if (spill_path) {
            /* Always clear any stale orphan spill file left by a prior SIGKILL/lmkd crash,
             * and ALWAYS bind kv_spill_file (file creation is strictly lazy with unlink_on_open=true)
             * because 8 GB/12 GB RAM tiers lower kv_resident_toks to 4096/8192 below 16384 and
             * elastic KV reclaim needs a writable app-private path (Android has no /tmp!). */
            (void)unlink(spill_path);
            ocfg.kv_spill_path = spill_path;
            ecfg.kv_spill_file = ocfg.kv_spill_path;
        }
    }
    ecfg.ram_budget_mb     = (ramBudgetMb > 0) ? (uint32_t)ramBudgetMb : 0u;
    ecfg.lm_head_shortlist = (enableShortlist != 0);
    /* Harmony v5.0 (llama.cpp #35557): 2s idle HAP_DCVS_V2_POWER_SAVER_MODE (was 15000 ms). */
    ecfg.idle_power_ms     = 2000u;
    /* #85: Optional HARMONY_VERBOSE env enables engine diagnostic logging in JNI builds. */
    {
        const char *verb_env = getenv("HARMONY_VERBOSE");
        if (verb_env && verb_env[0] &&
            strcmp(verb_env, "0") != 0 &&
            strcasecmp(verb_env, "false") != 0 &&
            strcasecmp(verb_env, "off") != 0 &&
            strcasecmp(verb_env, "no") != 0) {
            ecfg.verbose = true;
        }
    }
    /* Wave-11B (#653): Lock live SM8850 record winner (K=128, gpu=55% -> 114.48 tok/s P=2000!)
     * as Play APK default (graceful solo-NPU fallback if GPU unavailable; optional overrides via
     * HARMONY_PREFILL_CHUNK=1..128 & HARMONY_PREFILL_GPU_SHARE=0..80).
     * Note (#85): Two-pass Solo-NPU prefill intentionally stays disabled (no gain in A/B,
     * and causes 0-token outputs when combined with spec=auto/mtp). */
    {
        uint32_t jni_prefill_chunk = Q4_LIVE_MAX_BATCH_K; /* 128 */
        const char *ck_env = getenv("HARMONY_PREFILL_CHUNK");
        if (ck_env && ck_env[0] && ck_env[0] != '-') {
            char *endp = NULL;
            unsigned long v = strtoul(ck_env, &endp, 10);
            if (endp && *endp == '\0' && v >= 1ul) {
                if (v > (unsigned long)Q4_LIVE_MAX_BATCH_K) v = (unsigned long)Q4_LIVE_MAX_BATCH_K;
                jni_prefill_chunk = (uint32_t)v;
            }
        }
        ecfg.prefill_chunk = jni_prefill_chunk;
    }
    /* #722 Android v0.4.0 + #1701 GAP-A04: resolve HARMONY_PREFILL_MODE + HARMONY_K_SUPER/Q4_K_SUPER (incl. 2048!)
     * + HARMONY_PREFILL_GPU_SHARE + Q4_GPU_PASS_B ("1"|"auto" -> Vulkan Pass-B for P>=512, "0" -> opt-out). */
    {
        const char *ks_env = getenv("HARMONY_K_SUPER");
        if (!ks_env || !ks_env[0]) ks_env = getenv("Q4_K_SUPER");
        q4_resolve_jni_prefill_env(getenv("HARMONY_PREFILL_MODE"),
                                   ks_env,
                                   getenv("HARMONY_PREFILL_GPU_SHARE"),
                                   55u,
                                   &ecfg.prefill_mode,
                                   &ecfg.k_super,
                                   &ecfg.prefill_gpu_share);
        const char *gpb_env = getenv("Q4_GPU_PASS_B");
        if (!gpb_env || !gpb_env[0]) gpb_env = getenv("HARMONY_GPU_PASS_B");
        if (gpb_env && gpb_env[0]) {
            ecfg.gpu_pass_b          = q4_parse_gpu_pass_b_env(gpb_env);
            ecfg.gpu_pass_b_explicit = true;
        }
    }
    /* Wave-15B: Opt-in .q4state v2 UFS prefix cache via HARMONY_STATE_CACHE_DIR/MAX_MB (0 B when unset!) */
    if (ocfg.state_cache_dir) {
        ecfg.state_cache_dir    = ocfg.state_cache_dir;
        ecfg.state_cache_max_mb = q4_parse_state_cache_max_mb_env(
            getenv("HARMONY_STATE_CACHE_MAX_MB"), Q4_STATE_CACHE_DEF_MB);
    }
    /* BS-S1: Live Hexagon Q4PC prefix cache (bounded 8 entries, >= 1.5 GiB storage guard). */
    ecfg.prefix_cache_dir         = ocfg.prefix_cache_dir;
    ecfg.prefix_cache_max_entries = 8u;
    /* BS-A5: Optional runtime .q4sc dense attention overlay (+0 B RAM, fail-closed). */
    ecfg.dense_overlay_path       = ocfg.dense_overlay_path;
    /* #1701 GAP-A03: Optional C2A 2-bit FWHT-128 LM-head shortlist sidecar (+0 B RAM when absent). */
    ecfg.lm_head_w2_path          = ocfg.lm_head_w2_path;
    /* v4.0.0: Optional FR-Spec .q4vp stratified draft vocab permutation (fail-safe fallback on corrupt file). */
    ecfg.frspec_vocab_path        = ocfg.frspec_vocab_path;
    /* BS-S4: 16 GB RAM (>= 14.5 GiB) + 100%-RAM-resident guard for optional HARMONY_MOE_TOP_K > 8.
     * #638/#643: Enable 2-slot in-RAM Q4PC LRU in Play APK when MemTotal >= 14.5 GiB & MemAvail >= 640 MiB
     * (override via HARMONY_PREFIX_CACHE_RAM_SLOTS=0..4; auto-evicts on memory pressure). */
    ecfg.allow_ufs_top_k_expand   = false;
    {
        q4_sys_info_t si;
        q4_read_sys_info(&si);
        ecfg.moe_top_k = q4_parse_moe_top_k_env(getenv("HARMONY_MOE_TOP_K"), si.mem_total_mb, true);
        if (ocfg.engram_path && ocfg.engram_path[0]) {
            bool lru_explicit = false;
            ecfg.engram_cache_mb = q4_resolve_jni_engram_lru_mb(
                getenv("HARMONY_ENGRAM_LRU_MB"),
                si.mem_total_mb,
                ecfg.ram_budget_mb,
                &lru_explicit);
            ecfg.engram_cache_mb_explicit = lru_explicit;
        } else {
            ecfg.engram_cache_mb          = 0u;
            ecfg.engram_cache_mb_explicit = false;
        }
        const char *rs_env = getenv("HARMONY_PREFIX_CACHE_RAM_SLOTS");
        bool rs_explicit = false;
        uint32_t rs_req  = 0u;
        if (rs_env && rs_env[0] && rs_env[0] != '-') {
            char *endp = NULL;
            unsigned long v = strtoul(rs_env, &endp, 10);
            if (endp && *endp == '\0' && v <= (unsigned long)Q4_PREFIX_CACHE_MAX_RAM_SLOTS) {
                rs_explicit = true;
                rs_req      = (uint32_t)v;
            }
        }
        ecfg.prefix_cache_ram_slots = q4_prefix_select_default_ram_slots(
            true, rs_explicit, rs_req, si.mem_total_mb, si.mem_avail_mb);
        ecfg.prefix_cache_ram_slots_explicit = rs_explicit;
    }
    if (ocfg.moe_tier2_mode && strcasecmp(ocfg.moe_tier2_mode, "auto") != 0) {
        q4_tier2_mode_t parsed_t2 = Q4_T2_HYBRID_CPU;
        if (q4_tier2_mode_from_str(ocfg.moe_tier2_mode, &parsed_t2)) {
            ecfg.tier2_mode          = parsed_t2;
            ecfg.tier2_mode_explicit = true;
        }
    }

    /* v4.2 [M2] + #326: Read all 6 Android HorizonKV / AEAD / [q4:perf] env vars once at cold start.
     * Forward allow_ri16 + stagger directly to q4_engine_open so R=16 is NOT silently clamped to 8! */
    q4_http_v42_bridge_cfg_t v42_cfg;
    q4_http_v42_bridge_cfg_from_env(&v42_cfg);
    ecfg.flashkv_hkv_refresh_interval    = v42_cfg.hkv_refresh_interval;
    ecfg.flashkv_hkv_refresh_explicit    = true;
    ecfg.flashkv_hkv_drift_cos_tau       = v42_cfg.hkv_drift_tau;
    ecfg.flashkv_hkv_drift_explicit      = true;
    ecfg.flashkv_hkv_allow_ri16          = v42_cfg.hkv_allow_ri16;
    ecfg.flashkv_hkv_allow_ri16_explicit = true;
    ecfg.flashkv_hkv_stagger             = v42_cfg.hkv_stagger;
    ecfg.flashkv_hkv_stagger_explicit    = true;
    {
        const char *pm_env = getenv("Q4_HKV_PREFILL_MODE");
        if (pm_env && pm_env[0]) {
            ecfg.flashkv_hkv_prefill_mode          = q4_parse_hkv_prefill_mode_env(pm_env);
            ecfg.flashkv_hkv_prefill_mode_explicit = true;
        }
        const char *pf_env = getenv("HARMONY_V5_PREFETCH_MODE");
        if (pf_env && pf_env[0]) {
            ecfg.v50_prefetch_mode_explicit = true;
            if (strcasecmp(pf_env, "off") == 0 || strcmp(pf_env, "0") == 0) {
                ecfg.v50_prefetch_mode = 0u;
            } else if (strcasecmp(pf_env, "b_bias") == 0 || strcasecmp(pf_env, "bias") == 0) {
                ecfg.v50_prefetch_mode = 2u;
            } else {
                ecfg.v50_prefetch_mode = 1u;
            }
        }
        const char *rba_env = getenv("HARMONY_V5_RBA_ENABLE");
        if (rba_env && rba_env[0]) {
            ecfg.v50_rba_enable          = q4_fa_parse_rba_enable_env(rba_env);
            ecfg.v50_rba_enable_explicit = true;
        }
        const char *br_env = getenv("HARMONY_V5_BROWSA_ENABLE");
        if (br_env && br_env[0]) {
            ecfg.v50_browsa_enable          = q4_fa_parse_browsa_enable_env(br_env);
            ecfg.v50_browsa_enable_explicit = true;
        }
    }

    LOGI("Opening Harmony engine (ctx=%u, kv_res=%u, kv_spill=%s, prefix_cache=%s, state_cache=%s(%u MiB), dense_overlay=%s, lm_head_w2=%s, frspec=%s, engram_lru=%u MiB, warmseed=%s, moe_top_k=%u, ram_budget=%u MiB, shortlist=%d, tier2=%s, prefetch_d05=%s, prefill_mode=%s(K=%u, gpu_pb=%s), prefill_chunk=%u, prefill_gpu_share=%u%%, hkv_r=%u(stagger=%d,tau=%.2f,ri16=%d), kv_aead=%d, strict_fp=%d)",
         ecfg.max_context, ecfg.kv_resident_toks,
         ecfg.kv_spill_file ? "lazy" : "off",
         ecfg.prefix_cache_dir ? "on(8)" : "off",
         ecfg.state_cache_dir ? "v2" : "off",
         ecfg.state_cache_max_mb,
         ecfg.dense_overlay_path ? "on" : "off",
         ecfg.lm_head_w2_path ? "on" : "off",
         ecfg.frspec_vocab_path ? "on" : "off",
         (unsigned)ecfg.engram_cache_mb,
         ocfg.engram_warmseed_path ? "on" : "off",
         (unsigned)ecfg.moe_top_k,
         ecfg.ram_budget_mb, ecfg.lm_head_shortlist ? 1 : 0,
         ecfg.tier2_mode_explicit ? q4_tier2_mode_to_str(ecfg.tier2_mode) : "auto",
         q4_prefetch_d05_mode_name(ecfg.prefetch_d05),
         q4_prefill_mode_to_str(ecfg.prefill_mode),
         ecfg.k_super,
         ecfg.gpu_pass_b ? "on" : "off",
         ecfg.prefill_chunk, ecfg.prefill_gpu_share,
         (unsigned)v42_cfg.hkv_refresh_interval,
         v42_cfg.hkv_stagger ? 1 : 0,
         (double)v42_cfg.hkv_drift_tau,
         v42_cfg.hkv_allow_ri16 ? 1 : 0,
         v42_cfg.kv_aead_enabled ? 1 : 0,
         v42_cfg.strict_fastpath ? 1 : 0);

    q4_engine_t *eng = open_engine_drop_bad_frspec(&ecfg, &ocfg.frspec_vocab_path, "nativeStartServer");
    if (!eng && ecfg.lm_head_w2_path && lm_head_w2_auto_discovered) {
        const char *w2_err = q4_engine_last_open_error();
        LOGW("W2_LMHEAD: auto-discovered sidecar refused (%s); retrying cleanly without W2_LMHEAD",
             (w2_err && w2_err[0]) ? w2_err : "unknown");
        free(ocfg.lm_head_w2_path);
        ocfg.lm_head_w2_path       = NULL;
        ecfg.lm_head_w2_path       = NULL;
        lm_head_w2_auto_discovered = false;
        eng = open_engine_drop_bad_frspec(&ecfg, &ocfg.frspec_vocab_path, "nativeStartServer");
    }
    if (!eng && ecfg.moe_top_k > (uint8_t)Q4_TOP_K_EXPERTS) {
        /* BS-S4 safe fallback: if UFS-offloaded model refused top_k > 8, retry cleanly with stock top-8 */
        LOGW("BS-S4: moe_top_k=%u refused (likely UFS-offloaded model); retrying cleanly with stock top-8",
             (unsigned)ecfg.moe_top_k);
        ecfg.moe_top_k = 0u;
        eng = open_engine_drop_bad_frspec(&ecfg, &ocfg.frspec_vocab_path, "nativeStartServer");
    }
    if (!eng && ecfg.frspec_vocab_path) {
        const char *fs_err = q4_engine_last_open_error();
        LOGW("FR-Spec: retrying engine open cleanly without .q4vp '%s' (err=%s)",
             ocfg.frspec_vocab_path ? ocfg.frspec_vocab_path : "",
             (fs_err && fs_err[0]) ? fs_err : "unknown");
        free(ocfg.frspec_vocab_path);
        ocfg.frspec_vocab_path = NULL;
        ecfg.frspec_vocab_path = NULL;
        eng = q4_engine_open(&ecfg);
    }
    if (!eng) {
        const char *open_err = q4_engine_last_open_error();
        const char *err_detail = (open_err && open_err[0])
            ? open_err
            : "Failed to initialize Harmony engine (check model files and memory)";
        LOGE("nativeStartServer: q4_engine_open failed for model: %s", err_detail);
        pthread_mutex_lock(&g_jni_mu);
        set_error_locked(err_detail);
        g_starting = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        harmony_owned_cfg_free(&ocfg);
        return -3;
    }

    int cur_therm = atomic_load_explicit(&g_thermal_lvl, memory_order_acquire);
    if (cur_therm >= 2) {
        q4_engine_set_thermal_status(eng, cur_therm);
    }

    const q4_hw_info_t *hw = q4_engine_hw_info(eng);
    q4_sys_info_t jsi;
    q4_read_sys_info(&jsi);
    q4_http_config_t hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    hcfg.host          = ocfg.bind_host ? ocfg.bind_host : "127.0.0.1";
    hcfg.port          = (port >= 0 && port <= 65535) ? (uint16_t)port : 8080u;
    hcfg.default_think = Q4_THINK_HIGH;
    hcfg.default_spec  = (hw && hw->has_dflash2) ? Q4_SPEC_DFLASH2
                       : ((hw && hw->has_mtp) ? Q4_SPEC_MTP : Q4_SPEC_OFF);
    /* v2.0 M6 + #1701 GAP-A04: Auto-enable lossless K=8 Astra/Spine tree on 16 GB RAM-resident devices
     * (12 GB guarded unless HARMONY_DRAFT_TREE=1/true/on/auto; HARMONY_DRAFT_TREE=0/off opts out). */
    {
        bool def_tree = (hw != NULL && hw->has_dflash2 &&
                         q4_engine_supports_tree_verify(eng) &&
                         jsi.mem_total_mb >= Q4_PREFIX_RAM_MIN_TOTAL_MB);
        const char *dt_env = getenv("HARMONY_DRAFT_TREE");
        if (dt_env && dt_env[0]) {
            if (strcmp(dt_env, "0") == 0 || strcasecmp(dt_env, "false") == 0 ||
                strcasecmp(dt_env, "off") == 0 || strcasecmp(dt_env, "no") == 0) {
                def_tree = false;
            } else if (strcmp(dt_env, "1") == 0 || strcasecmp(dt_env, "true") == 0 ||
                       strcasecmp(dt_env, "on") == 0 || strcasecmp(dt_env, "auto") == 0) {
                def_tree = (hw != NULL && hw->has_dflash2 && q4_engine_supports_tree_verify(eng));
            }
        }
        hcfg.default_draft_tree = def_tree;
    }
    hcfg.idle_power_ms = 2000u; /* Harmony v5.0 (llama.cpp #35557): 2s idle NPU power saver */
    hcfg.api_key       = ocfg.api_key;
    v42_cfg.no_dmabuf_sync = ecfg.no_dmabuf_sync;

    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    if (!srv) {
        LOGE("nativeStartServer: q4_http_start failed on %s:%u", hcfg.host, (unsigned)hcfg.port);
        q4_engine_close(eng);
        pthread_mutex_lock(&g_jni_mu);
        set_error_locked("Failed to bind local OpenAI HTTP server port");
        g_starting = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        harmony_owned_cfg_free(&ocfg);
        return -4;
    }
    q4_http_apply_v42_bridge_cfg(srv, &v42_cfg);

    bool has_gpu = false;
    if (q4_engine_ecache(eng)) {
        q4_expert_cache_stats_t ecs;
        q4_ecache_get_stats(q4_engine_ecache(eng), &ecs);
        has_gpu = ecs.t2_gpu_active;
    }

    q4_adpf_hint_t *adpf = q4_adpf_hint_create(has_gpu);
    if (adpf && cur_therm > 0) {
        q4_adpf_hint_set_thermal(adpf, cur_therm);
    }
    q4_http_set_adpf(srv, adpf);

    pthread_mutex_lock(&g_jni_mu);
    g_srv_thread_exited = false;
    pthread_mutex_unlock(&g_jni_mu);

    pthread_t th;
    if (pthread_create(&th, NULL, http_server_thread_fn, srv) != 0) {
        LOGE("nativeStartServer: pthread_create failed");
        q4_http_destroy(srv);
        q4_adpf_hint_destroy(adpf);
        q4_engine_close(eng);
        pthread_mutex_lock(&g_jni_mu);
        set_error_locked("Failed to launch native HTTP server thread");
        g_starting = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        harmony_owned_cfg_free(&ocfg);
        return -5;
    }

    /* Snapshot telemetry fields BEFORE releasing g_jni_mu / g_starting so a racing
     * nativeStopServer() cannot free srv/eng before LOGI reads them. */
    char backend_snap[64];
    snprintf(backend_snap, sizeof(backend_snap), "%s", (hw && hw->backend[0]) ? hw->backend : "cpu-ref");
    const unsigned port_snap = (unsigned)q4_http_port(srv);
    const int has_adpf_snap  = adpf ? 1 : 0;

    /* Launch parallel Q4WS warm-seed asynchronously AFTER HTTP server start (0 ms launch latency!). */
    pthread_t ws_th;
    memset(&ws_th, 0, sizeof(ws_th));
    const bool has_ws = launch_async_warmseed_thread(
        eng, ocfg.engram_warmseed_path, "nativeStartServer", &ws_th);

    pthread_mutex_lock(&g_jni_mu);
    g_eng            = eng;
    g_srv            = srv;
    g_adpf           = adpf;
    g_srv_thread     = th;
    g_has_thread     = true;
    if (has_ws) {
        g_ws_thread  = ws_th;
    }
    g_has_ws_thread  = has_ws;
    g_owned_cfg      = ocfg;
    g_saved_ecfg     = ecfg;
    g_has_saved_ecfg = true;
    g_lm_head_w2_auto_discovered = lm_head_w2_auto_discovered;
    g_starting       = false;
    set_error_locked("");
    atomic_store_explicit(&g_suspended, false, memory_order_release);
    const bool early_exit = g_srv_thread_exited;
    if (early_exit) {
        if (adpf) {
            q4_adpf_hint_close_session(adpf);
        }
        set_error_locked("HTTP server thread exited during startup");
    }
    atomic_store_explicit(&g_running, !early_exit, memory_order_release);
    pthread_cond_broadcast(&g_trans_cv);
    pthread_mutex_unlock(&g_jni_mu);

    if (early_exit) {
        LOGE("nativeStartServer: HTTP server thread exited early during startup; tearing down");
        stop_server_internal_ex(false);
        return -5;
    }

    LOGI("Harmony server ready: backend=%s port=%u i8mm=%d cdsprpc=%d gpu=%d adpf=%d",
         backend_snap,
         port_snap,
         q4_arm64_has_i8mm() ? 1 : 0,
         q4_fastrpc_dl_available() ? 1 : 0,
         has_gpu ? 1 : 0,
         has_adpf_snap);
    return 0;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeStopServer(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    LOGI("nativeStopServer invoked");
    stop_server_internal_ex(false);
}

JNIEXPORT jboolean JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeIsRunning(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    return atomic_load_explicit(&g_running, memory_order_acquire) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeIsBusy(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    bool busy = false;
    pthread_mutex_lock(&g_jni_mu);
    if (g_srv) {
        q4_http_live_stats_t ls;
        q4_http_get_live_stats(g_srv, &ls);
        busy = ls.busy;
    } else if (g_eng) {
        q4_turn_timings_t ht;
        q4_engine_get_live_timings(g_eng, &ht, &busy);
    }
    pthread_mutex_unlock(&g_jni_mu);
    return busy ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeGetTelemetryJson(JNIEnv *env, jclass clazz) {
    (void)clazz;
    char buf[4096];
    buf[0] = '\0';
    pthread_mutex_lock(&g_jni_mu);
    int n = q4_http_format_telemetry_json(g_srv, g_eng, g_error_msg, buf, sizeof(buf));
    pthread_mutex_unlock(&g_jni_mu);
    if (n <= 0) {
        snprintf(buf, sizeof(buf),
                 "{\"status\":\"stopped\",\"running\":false,\"backend\":\"stopped\","
                 "\"model_loaded\":false,\"error_msg\":\"telemetry unavailable\"}");
    }
    return (*env)->NewStringUTF(env, buf);
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeSetThermalStatus(
    JNIEnv *env,
    jclass  clazz,
    jint    androidThermalStatus) {
    (void)env;
    (void)clazz;
    int st = (int)androidThermalStatus;
    atomic_store_explicit(&g_thermal_lvl, st, memory_order_release);
    pthread_mutex_lock(&g_jni_mu);
    if (g_eng) {
        q4_engine_set_thermal_status(g_eng, st);
    }
    if (g_adpf) {
        q4_adpf_hint_set_thermal(g_adpf, st);
    }
    pthread_mutex_unlock(&g_jni_mu);
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeProbeDeviceJson(
    JNIEnv *env,
    jclass  clazz,
    jstring jDspLibDir) {
    (void)clazz;
    char *dsp_dir = dup_jstr_opt(env, jDspLibDir);
    char buf[768];
    int n = q4_probe_device_json(dsp_dir, buf, sizeof(buf));
    free(dsp_dir);
    if (n <= 0) {
        snprintf(buf, sizeof(buf),
                 "{\"has_cdsprpc\":false,\"has_i8mm\":false,"
                 "\"mem_total_mb\":0.0,\"mem_avail_mb\":0.0,\"swap_total_mb\":0.0,"
                 "\"page_size\":4096,\"dsp_device_present\":false,\"dsp_skel_found\":false}");
    }
    return (*env)->NewStringUTF(env, buf);
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeProbeNpuFastRpc(
    JNIEnv *env,
    jclass  clazz,
    jstring jDspLibDir) {
    (void)clazz;
    char *dsp_dir = dup_jstr_opt(env, jDspLibDir);
    char buf[1024];

    /* If an active Hexagon session is already running in :engine, report its live
     * verified capabilities without perturbing the active FastRPC PD handle. */
    pthread_mutex_lock(&g_jni_mu);
    if (g_eng) {
        const q4_hw_info_t *hw = q4_engine_hw_info(g_eng);
        if (hw && strncmp(hw->backend, "hexagon-", 8) == 0) {
            q4_sys_info_t si;
            q4_read_sys_info(&si);
            q4_npu_probe_result_t pr;
            memset(&pr, 0, sizeof(pr));
            pr.ok                 = true;
            pr.rc                 = 0;
            pr.has_cdsprpc        = true;
            pr.dsp_device_present = true;
            pr.dsp_skel_found     = true;
            pr.unsigned_pd_ok     = hw->unsigned_pd;
            pr.ping_ok            = true;
            q4_engine_get_fastrpc_rtt_ms(g_eng, &pr.ping_rtt_ms, NULL);
            pr.vtcm_mb            = (double)hw->vtcm_bytes / (1024.0 * 1024.0);
            pr.dma40_ok           = hw->extended_map;
            pr.mem_total_mb       = si.mem_total_mb;
            pr.mem_avail_mb       = si.mem_avail_mb;
            pr.swap_total_mb      = si.swap_total_mb;
            pr.arch_ver           = hw->arch_ver;
            snprintf(pr.stage, sizeof(pr.stage), "%s", pr.dma40_ok ? "ok" : "ok_no_dma40");
            snprintf(pr.reason, sizeof(pr.reason), "%s",
                     pr.dma40_ok ? "OK" : "OK (40-bit extended VA unavailable; will use hybrid-cpu Tier-2)");
            pthread_mutex_unlock(&g_jni_mu);
            int n = q4_format_npu_probe_json(&pr, buf, sizeof(buf));
            free(dsp_dir);
            if (n > 0) return (*env)->NewStringUTF(env, buf);
            return (*env)->NewStringUTF(
                env,
                "{\"ok\":true,\"stage\":\"ok\",\"rc\":0,\"rc_hex\":\"0x00000000\","
                "\"reason\":\"OK\",\"has_cdsprpc\":true,\"dsp_device_present\":true,"
                "\"dsp_skel_found\":true,\"unsigned_pd_ok\":true,\"ping_ok\":true,"
                "\"vtcm_mb\":8.00,\"dma40_ok\":true,\"mem_total_mb\":0.0,"
                "\"mem_avail_mb\":0.0,\"swap_total_mb\":0.0}");
        }
    }
    pthread_mutex_unlock(&g_jni_mu);

    configure_dsp_library_paths(dsp_dir);
    int n = q4_probe_npu_fastrpc(dsp_dir, buf, sizeof(buf));
    free(dsp_dir);
    if (n <= 0) {
        snprintf(buf, sizeof(buf),
                 "{\"ok\":false,\"stage\":\"format\",\"rc\":-1,\"rc_hex\":\"0xffffffff\","
                 "\"reason\":\"FastRPC probe JSON formatting failed\","
                 "\"has_cdsprpc\":false,\"dsp_device_present\":false,\"dsp_skel_found\":false,"
                 "\"unsigned_pd_ok\":false,\"ping_ok\":false,\"vtcm_mb\":0.00,\"dma40_ok\":false,"
                 "\"mem_total_mb\":0.0,\"mem_avail_mb\":0.0,\"swap_total_mb\":0.0}");
    }
    return (*env)->NewStringUTF(env, buf);
}

/* ============================================================================
 * #1047 Phase A Additive Android v1.0+ JNI Hooks (0 changes to 8 legacy exports!)
 * ============================================================================ */
JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeSuspendEngine(
    JNIEnv *env,
    jclass  clazz,
    jstring jStatePath,
    jint    timeoutMs) {
    (void)clazz;
    bool state_path_err = false;
    char *state_path = dup_jstr_checked(env, jStatePath, &state_path_err);
    if (state_path_err) {
        free(state_path);
        LOGE("nativeSuspendEngine: failed to copy jStatePath (JNI/OOM); refusing silent suspend without state export");
        return -2;
    }

    pthread_mutex_lock(&g_jni_mu);
    if (g_starting || g_transitioning || g_stopping) {
        pthread_mutex_unlock(&g_jni_mu);
        free(state_path);
        return -1; /* busy / transition in progress */
    }
    if (!g_srv || !g_eng ||
        atomic_load_explicit(&g_suspended, memory_order_acquire) ||
        !atomic_load_explicit(&g_running, memory_order_acquire)) {
        pthread_mutex_unlock(&g_jni_mu);
        free(state_path);
        return -3; /* not running or already suspended */
    }
    q4_http_server_t *srv  = g_srv;
    q4_engine_t      *eng  = g_eng;
    q4_adpf_hint_t   *adpf = g_adpf;
    pthread_t         ws_th;
    bool              has_ws = false;
    if (g_has_ws_thread) {
        atomic_store_explicit(&g_ws_cancel, true, memory_order_release);
        ws_th           = g_ws_thread;
        has_ws          = true;
        g_has_ws_thread = false;
    }
    g_transitioning = true;
    pthread_mutex_unlock(&g_jni_mu);

    const uint64_t t0 = q4_now_ns();
    q4_sys_info_t si_before;
    q4_read_sys_info(&si_before);

    /* Step 0: Cancel & join background warm-seed thread BEFORE quiescing/closing eng (<5 ms abort). */
    if (has_ws) {
        (void)pthread_join(ws_th, NULL);
    }

    /* Step 1: Quiesce HTTP without dropping port */
    q4_http_cancel_prewarm(srv);
    const uint32_t tms = (timeoutMs > 0) ? (uint32_t)timeoutMs : 5000u;
    if (q4_http_set_suspended(srv, true, tms) != 0) {
        free(state_path);
        pthread_mutex_lock(&g_jni_mu);
        g_transitioning = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        LOGW("nativeSuspendEngine timed out waiting for active request (%u ms)", tms);
        return -1;
    }

    /* Step 2: Atomic whole-state spill (.q4state v2, 0 B kept pinned in RAM)
     * Harmony v5.0 [M2]: If Q4_KV_AEAD_SHRED_ON_SUSPEND=1 (or no resume state file is exported),
     * execute 0 ms ephemeral KV AEAD crypto-shred on suspend!
     * Red-team P1 fix: NEVER export & seal state_path under K_old right before shredding K_old
     * (which would rotate kv_aead_box to K_new and guarantee AEAD auth failure on resume).
     * When want_shred_susp is set, unlink any stale state_path and crypto-shred directly. */
    const char *shred_susp = getenv("Q4_KV_AEAD_SHRED_ON_SUSPEND");
    const bool  want_shred_susp = (shred_susp && shred_susp[0] &&
                                   strcmp(shred_susp, "0") != 0 &&
                                   strcasecmp(shred_susp, "false") != 0 &&
                                   strcasecmp(shred_susp, "off") != 0);
    q4_suspend_stats_t sstats;
    memset(&sstats, 0, sizeof(sstats));
    if (want_shred_susp) {
        if (state_path && state_path[0]) {
            (void)unlink(state_path);
        }
        uint64_t shred_ns = 0ULL;
        (void)q4_http_shred_kv_aead(srv, "native_suspend", true, &shred_ns);
    } else if (state_path && state_path[0]) {
        if (q4_engine_export_live_state_file(eng, state_path, &sstats) != 0) {
            (void)q4_http_set_suspended(srv, false, 0u);
            free(state_path);
            pthread_mutex_lock(&g_jni_mu);
            g_transitioning = false;
            set_error_locked("Failed to export live state file on suspend");
            pthread_cond_broadcast(&g_trans_cv);
            pthread_mutex_unlock(&g_jni_mu);
            LOGE("nativeSuspendEngine: q4_engine_export_live_state_file failed");
            return -2;
        }
    } else {
        uint64_t shred_ns = 0ULL;
        (void)q4_http_shred_kv_aead(srv, "native_suspend", true, &shred_ns);
    }
    free(state_path);

    /* Steps 3-8: Detach engine & ADPF, deterministic teardown (VTCM/HMX/Vulkan/DMA-BUF), Scudo purge */
    (void)q4_http_rebind_engine(srv, NULL);
    q4_http_set_adpf(srv, NULL);

    pthread_mutex_lock(&g_jni_mu);
    g_eng  = NULL;
    g_adpf = NULL;
    atomic_store_explicit(&g_suspended, true, memory_order_release);
    pthread_mutex_unlock(&g_jni_mu);

    if (adpf) {
        q4_adpf_hint_close_session(adpf);
        q4_adpf_hint_destroy(adpf);
    }
    q4_engine_close_with_proof(eng, &sstats.release_proof);
    q4_http_record_release_proof(srv, &sstats.release_proof);
    q4_purge_allocator_memory();

    q4_sys_info_t si_after;
    q4_read_sys_info(&si_after);
    const uint64_t suspend_ms = (q4_now_ns() - t0) / 1000000ULL;

    pthread_mutex_lock(&g_jni_mu);
    g_transitioning = false;
    set_error_locked("");
    pthread_cond_broadcast(&g_trans_cv);
    pthread_mutex_unlock(&g_jni_mu);

    LOGI("nativeSuspendEngine OK: epoch=%llu proof=v%u/h%u/vk%u/dma%u state=%.2f MiB seq=%u suspend=%llu ms MemAvail=%.0f->%.0f MiB (+%.0f MiB) RSS=%.1f MiB",
         (unsigned long long)sstats.release_proof.owner_epoch,
         (unsigned)sstats.release_proof.vtcm_released,
         (unsigned)sstats.release_proof.hmx_released,
         (unsigned)sstats.release_proof.vulkan_destroyed,
         (unsigned)sstats.release_proof.dmabuf_slabs_freed,
         (double)sstats.state_bytes_written / (1024.0 * 1024.0),
         sstats.saved_seq_len,
         (unsigned long long)suspend_ms,
         si_before.mem_avail_mb,
         si_after.mem_avail_mb,
         si_after.mem_avail_mb - si_before.mem_avail_mb,
         si_after.vm_rss_mb);
    return 0;
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeResumeEngine(
    JNIEnv *env,
    jclass  clazz,
    jstring jStatePath) {
    (void)clazz;
    bool state_path_err = false;
    char *state_path = dup_jstr_checked(env, jStatePath, &state_path_err);
    if (state_path_err) {
        free(state_path);
        LOGE("nativeResumeEngine: failed to copy jStatePath (JNI/OOM); refusing resume without state restore");
        return -1;
    }

    pthread_mutex_lock(&g_jni_mu);
    if (g_starting || g_transitioning || g_stopping) {
        pthread_mutex_unlock(&g_jni_mu);
        free(state_path);
        return -1;
    }
    if (!g_srv || !g_has_saved_ecfg ||
        !atomic_load_explicit(&g_suspended, memory_order_acquire) ||
        !atomic_load_explicit(&g_running, memory_order_acquire)) {
        pthread_mutex_unlock(&g_jni_mu);
        free(state_path);
        return -2;
    }
    q4_http_server_t  *srv            = g_srv;
    q4_engine_config_t ecfg           = g_saved_ecfg;
    bool               w2_auto        = g_lm_head_w2_auto_discovered;
    char              *dsp_dir        = g_owned_cfg.dsp_lib_dir ? strdup(g_owned_cfg.dsp_lib_dir) : NULL;
    char              *saved_frspec   = g_owned_cfg.frspec_vocab_path ? strdup(g_owned_cfg.frspec_vocab_path) : NULL;
    char              *saved_warmseed = g_owned_cfg.engram_warmseed_path ? strdup(g_owned_cfg.engram_warmseed_path) : NULL;
    ecfg.frspec_vocab_path            = NULL;
    if (g_owned_cfg.profile_path && g_owned_cfg.profile_path[0] &&
        access(g_owned_cfg.profile_path, R_OK) == 0) {
        ecfg.expert_profile_in = g_owned_cfg.profile_path;
    }
    g_transitioning = true;
    pthread_mutex_unlock(&g_jni_mu);

    const uint64_t t0 = q4_now_ns();
    configure_dsp_library_paths(dsp_dir);
    free(dsp_dir);

    /* v4.0.0: Re-resolve FR-Spec .q4vp, Engram PLE LRU budget, and Q4WS warm-seed on resume */
    char *resume_frspec = NULL;
    {
        const char *fs_env = getenv("HARMONY_FRSPEC_VOCAB");
        bool fs_set = false;
        resume_frspec = q4_parse_readable_file_env(fs_env, &fs_set);
        if (!resume_frspec && fs_set) {
            LOGW("nativeResumeEngine: ignoring missing/unreadable HARMONY_FRSPEC_VOCAB='%s'", fs_env);
        } else if (!resume_frspec && saved_frspec) {
            resume_frspec = q4_parse_readable_file_env(saved_frspec, NULL);
            if (!resume_frspec) {
                LOGW("nativeResumeEngine: saved FR-Spec .q4vp no longer readable ('%s'); resuming without FR-Spec",
                     saved_frspec);
            }
        }
        free(saved_frspec);
        saved_frspec = NULL;
    }
    char *resume_warmseed = NULL;
    {
        const char *ws_env = getenv("HARMONY_ENGRAM_WARMSEED");
        bool ws_set = false;
        resume_warmseed = q4_parse_readable_file_env(ws_env, &ws_set);
        if (!resume_warmseed && ws_set) {
            LOGW("nativeResumeEngine: ignoring missing/unreadable HARMONY_ENGRAM_WARMSEED='%s'", ws_env);
        } else if (!resume_warmseed && saved_warmseed) {
            resume_warmseed = q4_parse_readable_file_env(saved_warmseed, NULL);
            if (!resume_warmseed) {
                LOGW("nativeResumeEngine: saved Q4WS warm-seed no longer readable ('%s'); resuming with cold PLE LRU",
                     saved_warmseed);
            }
        }
        free(saved_warmseed);
        saved_warmseed = NULL;
    }
    ecfg.frspec_vocab_path = resume_frspec;
    if (ecfg.engram_path && ecfg.engram_path[0]) {
        q4_sys_info_t rsi;
        q4_read_sys_info(&rsi);
        bool lru_explicit = false;
        ecfg.engram_cache_mb = q4_resolve_jni_engram_lru_mb(
            getenv("HARMONY_ENGRAM_LRU_MB"),
            rsi.mem_total_mb,
            ecfg.ram_budget_mb,
            &lru_explicit);
        ecfg.engram_cache_mb_explicit = lru_explicit;
    } else {
        ecfg.engram_cache_mb          = 0u;
        ecfg.engram_cache_mb_explicit = false;
    }

    /* v4.2 [M2] + #326: Re-read the 6 Android HorizonKV / AEAD / [q4:perf] env vars on resume
     * and share srv's live ephemeral AEAD box BEFORE q4_engine_open/import_live_state_file so
     * encrypted Q4AE .q4state files decrypt cleanly (and fail closed if shredded while suspended!). */
    q4_http_v42_bridge_cfg_t resume_v42_cfg;
    q4_http_v42_bridge_cfg_from_env(&resume_v42_cfg);
    ecfg.flashkv_hkv_refresh_interval    = resume_v42_cfg.hkv_refresh_interval;
    ecfg.flashkv_hkv_refresh_explicit    = true;
    ecfg.flashkv_hkv_drift_cos_tau       = resume_v42_cfg.hkv_drift_tau;
    ecfg.flashkv_hkv_drift_explicit      = true;
    ecfg.flashkv_hkv_allow_ri16          = resume_v42_cfg.hkv_allow_ri16;
    ecfg.flashkv_hkv_allow_ri16_explicit = true;
    ecfg.flashkv_hkv_stagger             = resume_v42_cfg.hkv_stagger;
    ecfg.flashkv_hkv_stagger_explicit    = true;
    {
        const char *pm_env = getenv("Q4_HKV_PREFILL_MODE");
        if (pm_env && pm_env[0]) {
            ecfg.flashkv_hkv_prefill_mode          = q4_parse_hkv_prefill_mode_env(pm_env);
            ecfg.flashkv_hkv_prefill_mode_explicit = true;
        }
        const char *pf_env = getenv("HARMONY_V5_PREFETCH_MODE");
        if (pf_env && pf_env[0]) {
            ecfg.v50_prefetch_mode_explicit = true;
            if (strcasecmp(pf_env, "off") == 0 || strcmp(pf_env, "0") == 0) {
                ecfg.v50_prefetch_mode = 0u;
            } else if (strcasecmp(pf_env, "b_bias") == 0 || strcasecmp(pf_env, "bias") == 0) {
                ecfg.v50_prefetch_mode = 2u;
            } else {
                ecfg.v50_prefetch_mode = 1u;
            }
        }
        const char *rba_env = getenv("HARMONY_V5_RBA_ENABLE");
        if (rba_env && rba_env[0]) {
            ecfg.v50_rba_enable          = q4_fa_parse_rba_enable_env(rba_env);
            ecfg.v50_rba_enable_explicit = true;
        }
        const char *br_env = getenv("HARMONY_V5_BROWSA_ENABLE");
        if (br_env && br_env[0]) {
            ecfg.v50_browsa_enable          = q4_fa_parse_browsa_enable_env(br_env);
            ecfg.v50_browsa_enable_explicit = true;
        }
    }
    ecfg.kv_aead_box                     = q4_http_get_kv_aead_box(srv);

    /* Step 2 (§A.3): Fast resume with async T2 warm expert preload.
     * Reset transient FastRPC Scudo open-fail counter on clean resume re-init. */
    q4_fastrpc_dl_reset_open_fails();
    ecfg.fast_resume_async_t2 = true;
    bool w2_dropped = false;
    q4_engine_t *eng = open_engine_drop_bad_frspec(&ecfg, &resume_frspec, "nativeResumeEngine");
    if (!eng && ecfg.lm_head_w2_path && w2_auto) {
        const char *w2_err = q4_engine_last_open_error();
        LOGW("nativeResumeEngine: auto-discovered W2_LMHEAD refused (%s); retrying without W2_LMHEAD",
             (w2_err && w2_err[0]) ? w2_err : "unknown");
        ecfg.lm_head_w2_path = NULL;
        w2_dropped = true;
        eng = open_engine_drop_bad_frspec(&ecfg, &resume_frspec, "nativeResumeEngine");
    }
    if (!eng && ecfg.moe_top_k > (uint8_t)Q4_TOP_K_EXPERTS) {
        ecfg.moe_top_k = 0u;
        eng = open_engine_drop_bad_frspec(&ecfg, &resume_frspec, "nativeResumeEngine");
    }
    if (!eng && ecfg.frspec_vocab_path) {
        const char *fs_err = q4_engine_last_open_error();
        LOGW("nativeResumeEngine: retrying cleanly without FR-Spec .q4vp '%s' (err=%s)",
             resume_frspec ? resume_frspec : "",
             (fs_err && fs_err[0]) ? fs_err : "unknown");
        free(resume_frspec);
        resume_frspec = NULL;
        ecfg.frspec_vocab_path = NULL;
        eng = q4_engine_open(&ecfg);
    }
    if (!eng) {
        const char *open_err = q4_engine_last_open_error();
        const char *err_detail = (open_err && open_err[0])
            ? open_err
            : "Failed to reopen Harmony engine on resume";
        free(state_path);
        free(resume_frspec);
        free(resume_warmseed);
        pthread_mutex_lock(&g_jni_mu);
        set_error_locked(err_detail);
        g_transitioning = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        LOGE("nativeResumeEngine: q4_engine_open failed: %s", err_detail);
        return -3;
    }

    /* Step 3 (§A.3): Verified .q4state restore (fail-safe cold fallback returns 1) */
    int ret_code = 1;
    if (state_path && state_path[0]) {
        if (q4_engine_import_live_state_file(eng, state_path) == 0) {
            ret_code = 0;
        } else {
            LOGW("nativeResumeEngine: state restore failed/missing; falling back to cold KV");
            (void)q4_engine_reset_kv(eng);
            (void)unlink(state_path);
            ret_code = 1;
        }
    }
    free(state_path);

    /* Step 4 (§A.3): Re-apply thermal status, re-create ADPF, rebind HTTP & resume serving */
    int cur_therm = atomic_load_explicit(&g_thermal_lvl, memory_order_acquire);
    if (cur_therm >= 2) {
        q4_engine_set_thermal_status(eng, cur_therm);
    }

    bool has_gpu = false;
    if (q4_engine_ecache(eng)) {
        q4_expert_cache_stats_t ecs;
        q4_ecache_get_stats(q4_engine_ecache(eng), &ecs);
        has_gpu = ecs.t2_gpu_active;
    }
    q4_adpf_hint_t *adpf = q4_adpf_hint_create(has_gpu);
    if (adpf) {
        if (cur_therm > 0) q4_adpf_hint_set_thermal(adpf, cur_therm);
        int32_t stid = atomic_load_explicit(&g_srv_tid, memory_order_acquire);
        if (stid > 0) q4_adpf_hint_attach_base_tid(adpf, stid);
    }

    q4_http_set_adpf(srv, adpf);
    resume_v42_cfg.no_dmabuf_sync = ecfg.no_dmabuf_sync;
    q4_http_apply_v42_bridge_cfg(srv, &resume_v42_cfg);
    (void)q4_http_rebind_engine(srv, eng);
    (void)q4_http_set_suspended(srv, false, 0u);

    /* Launch parallel Q4WS warm-seed asynchronously AFTER HTTP resume (0 ms resume latency!). */
    pthread_t ws_th;
    memset(&ws_th, 0, sizeof(ws_th));
    const bool has_ws = launch_async_warmseed_thread(
        eng, resume_warmseed, "nativeResumeEngine", &ws_th);

    /* Snapshot epoch/kv_pos BEFORE clearing g_transitioning & unlocking g_jni_mu */
    const unsigned long long epoch_snap = (unsigned long long)q4_engine_get_owner_epoch(eng);
    const unsigned seq_snap             = (unsigned)q4_engine_kv_pos(eng);

    pthread_mutex_lock(&g_jni_mu);
    g_eng           = eng;
    g_adpf          = adpf;
    if (has_ws) {
        g_ws_thread = ws_th;
    }
    g_has_ws_thread = has_ws;
    if (w2_dropped) {
        free(g_owned_cfg.lm_head_w2_path);
        g_owned_cfg.lm_head_w2_path   = NULL;
        g_saved_ecfg.lm_head_w2_path  = NULL;
        g_lm_head_w2_auto_discovered  = false;
    }
    free(g_owned_cfg.frspec_vocab_path);
    g_owned_cfg.frspec_vocab_path         = resume_frspec;
    g_saved_ecfg.frspec_vocab_path        = resume_frspec;
    free(g_owned_cfg.engram_warmseed_path);
    g_owned_cfg.engram_warmseed_path      = resume_warmseed;
    g_saved_ecfg.engram_cache_mb          = ecfg.engram_cache_mb;
    g_saved_ecfg.engram_cache_mb_explicit = ecfg.engram_cache_mb_explicit;
    atomic_store_explicit(&g_suspended, false, memory_order_release);
    g_transitioning = false;
    set_error_locked("");
    pthread_cond_broadcast(&g_trans_cv);
    pthread_mutex_unlock(&g_jni_mu);

    const uint64_t resume_ms = (q4_now_ns() - t0) / 1000000ULL;
    LOGI("nativeResumeEngine OK (rc=%d, epoch=%llu, seq=%u, resume=%llu ms)",
         ret_code, epoch_snap, seq_snap, (unsigned long long)resume_ms);
    return ret_code;
}

JNIEXPORT jboolean JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeIsSuspended(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    return atomic_load_explicit(&g_suspended, memory_order_acquire) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) {
    (void)vm;
    (void)reserved;
    q4_runtime_init_env();
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM *vm, void *reserved) {
    (void)vm;
    (void)reserved;
    stop_server_internal_ex(false);
}
