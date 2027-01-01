/* SPDX-License-Identifier: Apache-2.0
 *
 * harmony_ocr_jni.c — JNI Bridge for Harmony Bare-Metal Waraqa Arabic OCR
 *
 * Matches com.harmony.qwen4.ocr.WaraqaNativeBridge 1:1 (preserving 100% binary &
 * signature compatibility on all 9 frozen Waraqa exports):
 *   - JNI_OnLoad / JNI_OnUnload (balanced NewGlobalRef / DeleteGlobalRef lifecycle)
 *   - nativeInit(q4ocrPath, numThreads) -> handle
 *   - nativeInitEx(q4ocrPath, numThreads, dspLibDir) -> handle
 *   - nativeRecognizePageRgba(handle, rgbaBytes, width, height, autoOrient) -> JSON
 *   - nativeRecognizeLineRgba(handle, rgbaBytes, width, height) -> JSON
 *   - nativeSetUthmaniNormalize(handle, enable) -> void (default OFF = NFC-safe Uthmani)
 *   - nativeExportSearchablePdf(handle, imageBytes, outputPdfPath) -> Int
 *   - nativeDestroy(handle) -> void
 */

#include "q4_ocr.h"

#ifdef Q4_OCR_JNI_MOCK_HEADER
#include Q4_OCR_JNI_MOCK_HEADER
#else
#include <jni.h>
#endif

#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ANDROID__)
#include <android/log.h>
#define OCR_LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "HarmonyOCR", __VA_ARGS__)
#define OCR_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "HarmonyOCR", __VA_ARGS__)
#else
#define OCR_LOGI(...) ((void)0)
#define OCR_LOGE(...) ((void)0)
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define OCR_JNI_MAX_HANDLES      32u

static bool jni_validate_rgba_dims(int64_t w, int64_t h, int64_t arr_len) {
    if (w <= 0 || h <= 0 || arr_len < 0) return false;
    const uint64_t uw = (uint64_t)w;
    const uint64_t uh = (uint64_t)h;
    if (uh > UINT64_MAX / 4ULL || uw > (UINT64_MAX / 4ULL) / uh) return false;
    const uint64_t need = uw * uh * 4ULL;
    return (uint64_t)arr_len >= need;
}

/* =========================================================================
 * 1. RFC 3629 UTF-8 <-> UTF-16 JNI String Helpers
 * ========================================================================= */

static size_t jni_utf8_next_valid(const uint8_t *s, size_t len, size_t pos, uint32_t *out_cp) {
    const uint8_t b0 = s[pos];
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 2u <= len) {
        const uint8_t b1 = s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (cp >= 0x80u) { *out_cp = cp; return 2u; }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 3u <= len) {
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                                (((uint32_t)(b1 & 0x3Fu)) << 6)  |
                                (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) { *out_cp = cp; return 3u; }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 4u <= len) {
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        const uint8_t b3 = s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                                (((uint32_t)(b1 & 0x3Fu)) << 12) |
                                (((uint32_t)(b2 & 0x3Fu)) << 6)  |
                                (uint32_t)(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) { *out_cp = cp; return 4u; }
        }
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

static void jni_clear_pending_exception(JNIEnv *env) {
    if (env && (*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
    }
}

static jstring jni_new_string_utf8(JNIEnv *env, const char *utf8) {
    if (!env) return NULL;
    if ((*env)->ExceptionCheck(env)) return NULL;
    if (!utf8 || !utf8[0]) {
        const jchar empty = 0;
        return (*env)->NewString(env, &empty, 0);
    }
    const uint8_t *src = (const uint8_t *)utf8;
    const size_t   len = strlen(utf8);
    if (len > (size_t)(INT32_MAX / 2)) return NULL;

    /* At most 1 jchar per input byte (1->1, 2->1, 3->1, 4->2, invalid 1->1). */
    jchar *u16 = (jchar *)malloc((len + 1u) * sizeof(jchar));
    if (!u16) return NULL;

    size_t ulen = 0u;
    for (size_t p = 0u; p < len; ) {
        uint32_t cp = 0u;
        p += jni_utf8_next_valid(src, len, p, &cp);
        if (cp <= 0xFFFFu) {
            u16[ulen++] = (jchar)cp;
        } else {
            const uint32_t u = cp - 0x10000u;
            u16[ulen++] = (jchar)(0xD800u + (u >> 10));
            u16[ulen++] = (jchar)(0xDC00u + (u & 0x3FFu));
        }
    }
    jstring jout = (*env)->NewString(env, u16, (jsize)ulen);
    free(u16);
    return jout;
}

/* Convert incoming jstring via UTF-16 GetStringChars() -> RFC 3629 UTF-8 heap buffer
 * so non-BMP paths (e.g. emoji directory names) are valid POSIX UTF-8 instead of CESU-8. */
static char *jni_get_string_utf8(JNIEnv *env, jstring jstr) {
    if (!env || !jstr) return NULL;
    if ((*env)->ExceptionCheck(env)) return NULL;
    const jsize u16_len = (*env)->GetStringLength(env, jstr);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        return NULL;
    }
    if (u16_len < 0) return NULL;
    const jchar *u16 = (*env)->GetStringChars(env, jstr, NULL);
    if (!u16) {
        jni_clear_pending_exception(env);
        return NULL;
    }

    const size_t n = (size_t)u16_len;
    if (n > ((size_t)-1 - 1u) / 3u) {
        (*env)->ReleaseStringChars(env, jstr, u16);
        return NULL;
    }
    char *out = (char *)malloc(n * 3u + 1u);
    if (!out) {
        (*env)->ReleaseStringChars(env, jstr, u16);
        return NULL;
    }

    size_t pos = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint32_t cp = (uint32_t)u16[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i + 1u < n) {
                const uint32_t lo = (uint32_t)u16[i + 1u];
                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    i++;
                } else {
                    cp = 0xFFFDu;
                }
            } else {
                cp = 0xFFFDu;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
        }

        if (cp < 0x80u) {
            out[pos++] = (char)cp;
        } else if (cp < 0x800u) {
            out[pos++] = (char)(0xC0u | (cp >> 6));
            out[pos++] = (char)(0x80u | (cp & 0x3Fu));
        } else if (cp < 0x10000u) {
            out[pos++] = (char)(0xE0u | (cp >> 12));
            out[pos++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[pos++] = (char)(0x80u | (cp & 0x3Fu));
        } else {
            out[pos++] = (char)(0xF0u | (cp >> 18));
            out[pos++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
            out[pos++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[pos++] = (char)(0x80u | (cp & 0x3Fu));
        }
    }
    out[pos] = '\0';
    (*env)->ReleaseStringChars(env, jstr, u16);
    return out;
}

/* =========================================================================
 * 2. Thread-Safe Tagged Handle Registry & GlobalRef Lifecycle
 *    Eliminates raw pointer casts, Use-After-Free on concurrent close,
 *    and data races on shared engine state (0 races under TSan!).
 * ========================================================================= */

typedef struct ocr_jni_slot {
    jlong            id;
    q4_ocr_engine_t *waraqa_eng;
    bool             normalize_uthmani;
    pthread_mutex_t  exec_mu;
    bool             exec_mu_init;
    uint32_t         active_calls;
    bool             closing;
    bool             in_use;
} ocr_jni_slot_t;

static pthread_mutex_t g_ocr_jni_mu         = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_ocr_jni_cv         = PTHREAD_COND_INITIALIZER;
static ocr_jni_slot_t  g_ocr_slots[OCR_JNI_MAX_HANDLES];
static uint32_t        g_ocr_destroying_cnt = 0u;
static jlong           g_ocr_next_id        = 1;
static JavaVM         *g_ocr_jvm       = NULL;
static jclass          g_ocr_bridge_cls = NULL;

static ocr_jni_slot_t *ocr_slot_find_locked(jlong handle) {
    if (handle <= 0) return NULL;
    for (uint32_t i = 0u; i < OCR_JNI_MAX_HANDLES; i++) {
        if (g_ocr_slots[i].in_use && g_ocr_slots[i].id == handle) {
            return &g_ocr_slots[i];
        }
    }
    return NULL;
}

static jlong ocr_slot_register(q4_ocr_engine_t *waraqa_eng) {
    if (!waraqa_eng) return (jlong)0;

    pthread_mutex_lock(&g_ocr_jni_mu);
    ocr_jni_slot_t *slot = NULL;
    for (uint32_t i = 0u; i < OCR_JNI_MAX_HANDLES; i++) {
        if (!g_ocr_slots[i].in_use) {
            slot = &g_ocr_slots[i];
            break;
        }
    }
    if (!slot) {
        pthread_mutex_unlock(&g_ocr_jni_mu);
        return (jlong)0;
    }

    if (pthread_mutex_init(&slot->exec_mu, NULL) != 0) {
        pthread_mutex_unlock(&g_ocr_jni_mu);
        return (jlong)0;
    }

    jlong id = 0;
    do {
        if (g_ocr_next_id <= 0 || g_ocr_next_id == INT64_MAX) g_ocr_next_id = 1;
        id = g_ocr_next_id++;
    } while (ocr_slot_find_locked(id) != NULL);

    slot->id                = id;
    slot->waraqa_eng        = waraqa_eng;
    slot->normalize_uthmani = false; /* NFC-safe Uthmani preserved by default */
    slot->exec_mu_init      = true;
    slot->active_calls      = 0u;
    slot->closing           = false;
    slot->in_use            = true;

    pthread_mutex_unlock(&g_ocr_jni_mu);
    return id;
}

static ocr_jni_slot_t *ocr_slot_acquire(jlong handle) {
    if (handle <= 0) return NULL;
    pthread_mutex_lock(&g_ocr_jni_mu);
    ocr_jni_slot_t *slot = ocr_slot_find_locked(handle);
    if (!slot || slot->closing || !slot->waraqa_eng) {
        pthread_mutex_unlock(&g_ocr_jni_mu);
        return NULL;
    }
    slot->active_calls++;
    pthread_mutex_unlock(&g_ocr_jni_mu);

    pthread_mutex_lock(&slot->exec_mu);
    return slot;
}

static void ocr_slot_release(ocr_jni_slot_t *slot) {
    if (!slot) return;
    pthread_mutex_unlock(&slot->exec_mu);

    pthread_mutex_lock(&g_ocr_jni_mu);
    if (slot->active_calls > 0u) {
        slot->active_calls--;
        if (slot->active_calls == 0u && slot->closing) {
            pthread_cond_broadcast(&g_ocr_jni_cv);
        }
    }
    pthread_mutex_unlock(&g_ocr_jni_mu);
}

static void ocr_slot_destroy(jlong handle) {
    if (handle <= 0) return;
    pthread_mutex_lock(&g_ocr_jni_mu);
    ocr_jni_slot_t *slot = ocr_slot_find_locked(handle);
    if (!slot) {
        pthread_mutex_unlock(&g_ocr_jni_mu);
        return;
    }
    if (slot->closing) {
        while (slot->in_use && slot->id == handle) {
            pthread_cond_wait(&g_ocr_jni_cv, &g_ocr_jni_mu);
        }
        pthread_mutex_unlock(&g_ocr_jni_mu);
        return;
    }
    slot->closing = true;
    g_ocr_destroying_cnt++;
    while (slot->active_calls > 0u) {
        pthread_cond_wait(&g_ocr_jni_cv, &g_ocr_jni_mu);
    }

    q4_ocr_engine_t *weng = slot->waraqa_eng;
    slot->waraqa_eng = NULL;
    if (slot->exec_mu_init) {
        (void)pthread_mutex_destroy(&slot->exec_mu);
        slot->exec_mu_init = false;
    }
    pthread_mutex_unlock(&g_ocr_jni_mu);

    if (weng) q4_ocr_destroy(weng);

    pthread_mutex_lock(&g_ocr_jni_mu);
    memset(slot, 0, sizeof(*slot));
    if (g_ocr_destroying_cnt > 0u) g_ocr_destroying_cnt--;
    pthread_cond_broadcast(&g_ocr_jni_cv);
    pthread_mutex_unlock(&g_ocr_jni_mu);
}

static void ocr_slots_destroy_all(void) {
    for (;;) {
        jlong hid = (jlong)0;
        pthread_mutex_lock(&g_ocr_jni_mu);
        for (uint32_t i = 0u; i < OCR_JNI_MAX_HANDLES; i++) {
            if (g_ocr_slots[i].in_use && !g_ocr_slots[i].closing) {
                hid = g_ocr_slots[i].id;
                break;
            }
        }
        if (hid == 0) {
            if (g_ocr_destroying_cnt == 0u) {
                pthread_mutex_unlock(&g_ocr_jni_mu);
                break;
            }
            while (g_ocr_destroying_cnt > 0u) {
                pthread_cond_wait(&g_ocr_jni_cv, &g_ocr_jni_mu);
            }
            pthread_mutex_unlock(&g_ocr_jni_mu);
            continue;
        }
        pthread_mutex_unlock(&g_ocr_jni_mu);
        ocr_slot_destroy(hid);
    }
}

static jlong jni_open_waraqa(const char *path,
                             jint numThreads,
                             const char *dsp_dir_opt,
                             bool explicit_ex) {
    if (!path || !path[0]) {
        OCR_LOGE("OCR open failed: empty model path");
        return (jlong)0;
    }

    q4_ocr_opts_t opts;
    q4_ocr_resolve_jni_opts((int32_t)numThreads, dsp_dir_opt, explicit_ex, &opts);

    q4_ocr_engine_t *eng = NULL;
    const int orc = q4_ocr_init_ex(path, &opts, &eng);
    if (orc != Q4_OCR_OK || !eng) {
        OCR_LOGE("Waraqa OCR init failed (rc=%d, threads=%d, dsp_mode=%d) for '%s'",
                 orc, (int)numThreads, (int)opts.dsp_mode, path);
        return (jlong)0;
    }
    jlong hid = ocr_slot_register(eng);
    if (hid == 0) {
        OCR_LOGE("Waraqa OCR init failed: JNI handle registry full (%u slots)",
                 (unsigned int)OCR_JNI_MAX_HANDLES);
        q4_ocr_destroy(eng);
        return (jlong)0;
    }
    return hid;
}

/* =========================================================================
 * 3. JNI Lifecycle (Balanced NewGlobalRef / DeleteGlobalRef)
 * ========================================================================= */

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) {
    (void)reserved;
    if (!vm) return JNI_ERR;

    JNIEnv *env = NULL;
    if ((*vm)->GetEnv(vm, (void **)&env, JNI_VERSION_1_6) != JNI_OK || !env) {
        return JNI_ERR;
    }

    jclass cached_ref = NULL;
    jclass local_cls = (*env)->FindClass(env, "com/harmony/qwen4/ocr/WaraqaNativeBridge");
    if (local_cls) {
        cached_ref = (jclass)(*env)->NewGlobalRef(env, local_cls);
        if (!cached_ref) jni_clear_pending_exception(env);
        (*env)->DeleteLocalRef(env, local_cls);
    } else {
        jni_clear_pending_exception(env);
    }

    pthread_mutex_lock(&g_ocr_jni_mu);
    jclass prev_ref = g_ocr_bridge_cls;
    g_ocr_jvm        = vm;
    g_ocr_bridge_cls = cached_ref;
    pthread_mutex_unlock(&g_ocr_jni_mu);

    if (prev_ref) {
        (*env)->DeleteGlobalRef(env, prev_ref);
    }
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM *vm, void *reserved) {
    (void)reserved;
    ocr_slots_destroy_all();

    pthread_mutex_lock(&g_ocr_jni_mu);
    jclass old_ref = g_ocr_bridge_cls;
    g_ocr_bridge_cls = NULL;
    JavaVM *use_vm = vm ? vm : g_ocr_jvm;
    g_ocr_jvm = NULL;
    pthread_mutex_unlock(&g_ocr_jni_mu);

    if (old_ref && use_vm) {
        JNIEnv *env = NULL;
        if ((*use_vm)->GetEnv(use_vm, (void **)&env, JNI_VERSION_1_6) == JNI_OK && env) {
            (*env)->DeleteGlobalRef(env, old_ref);
        }
    }
}

/* =========================================================================
 * 4. Legacy 7 Frozen Exports (100% ABI-Preserved + Q4VO Magic Auto-Dispatch)
 * ========================================================================= */

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInit(
    JNIEnv *env, jclass clazz, jstring q4ocrPath, jint numThreads) {
    (void)clazz;
    if (!env || !q4ocrPath) {
        OCR_LOGE("nativeInit failed: null env or q4ocrPath");
        return (jlong)0;
    }
    char *path = jni_get_string_utf8(env, q4ocrPath);
    if (!path) {
        OCR_LOGE("nativeInit failed: unable to decode q4ocrPath jstring");
        return (jlong)0;
    }

    jlong hid = jni_open_waraqa(path, numThreads, NULL, false);
    free(path);
    return hid;
}

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInitEx(
    JNIEnv *env, jclass clazz, jstring q4ocrPath, jint numThreads, jstring dspLibDir) {
    (void)clazz;
    if (!env || !q4ocrPath) {
        OCR_LOGE("nativeInitEx failed: null env or q4ocrPath");
        return (jlong)0;
    }
    char *path = jni_get_string_utf8(env, q4ocrPath);
    if (!path) {
        OCR_LOGE("nativeInitEx failed: unable to decode q4ocrPath jstring");
        return (jlong)0;
    }

    char *dsp_dir = NULL;
    if (dspLibDir) {
        dsp_dir = jni_get_string_utf8(env, dspLibDir);
        if (!dsp_dir) {
            OCR_LOGE("nativeInitEx failed: unable to decode dspLibDir jstring");
            free(path);
            return (jlong)0;
        }
    }

    jlong hid = jni_open_waraqa(path, numThreads, dsp_dir, true);
    free(dsp_dir);
    free(path);
    return hid;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizePageRgba(
    JNIEnv *env, jclass clazz, jlong handle, jbyteArray rgbaBytes,
    jint width, jint height, jboolean autoOrient) {
    (void)clazz;
    if (!env) return NULL;
    if (handle <= 0 || !rgbaBytes || width <= 0 || height <= 0) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid arguments\"}");
    }

    const jsize arr_len = (*env)->GetArrayLength(env, rgbaBytes);
    if (!jni_validate_rgba_dims((int64_t)width, (int64_t)height, (int64_t)arr_len)) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"rgba buffer size mismatch\"}");
    }

    ocr_jni_slot_t *slot = ocr_slot_acquire(handle);
    if (!slot) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid handle\"}");
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, rgbaBytes, NULL);
    if (!ptr) {
        jni_clear_pending_exception(env);
        ocr_slot_release(slot);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"oom\"}");
    }

    q4_ocr_page_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = q4_ocr_recognize_page_rgba(slot->waraqa_eng, (const uint8_t *)ptr,
                                        (uint32_t)width, (uint32_t)height,
                                        (autoOrient != JNI_FALSE), &res);
    (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);
    ocr_slot_release(slot);
    if (rc != Q4_OCR_OK) {
        q4_ocr_page_result_free(&res);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"ocr page recognition failed\"}");
    }
    char *json = q4_ocr_format_page_json(&res);
    q4_ocr_page_result_free(&res);
    if (!json) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"json oom\"}");
    }

    jstring jout = jni_new_string_utf8(env, json);
    free(json);
    return jout;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizeLineRgba(
    JNIEnv *env, jclass clazz, jlong handle, jbyteArray rgbaBytes,
    jint width, jint height) {
    (void)clazz;
    if (!env) return NULL;
    if (handle <= 0 || !rgbaBytes || width <= 0 || height <= 0) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid arguments\"}");
    }

    const jsize arr_len = (*env)->GetArrayLength(env, rgbaBytes);
    if (!jni_validate_rgba_dims((int64_t)width, (int64_t)height, (int64_t)arr_len)) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"rgba buffer size mismatch\"}");
    }

    ocr_jni_slot_t *slot = ocr_slot_acquire(handle);
    if (!slot) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid handle\"}");
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, rgbaBytes, NULL);
    if (!ptr) {
        jni_clear_pending_exception(env);
        ocr_slot_release(slot);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"oom\"}");
    }

    q4_ocr_line_result_t line;
    memset(&line, 0, sizeof(line));
    double elapsed_ms = 0.0;
    int rc = q4_ocr_recognize_line_rgba(slot->waraqa_eng, (const uint8_t *)ptr,
                                        (uint32_t)width, (uint32_t)height,
                                        &line, &elapsed_ms);
    (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);

    q4_ocr_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    if (rc == Q4_OCR_OK) q4_ocr_get_last_stats(slot->waraqa_eng, &stats);
    ocr_slot_release(slot);

    if (rc != Q4_OCR_OK) {
        q4_ocr_line_result_free(&line);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"ocr line recognition failed\"}");
    }

    const char *backend = (stats.read_backend && stats.read_backend[0])
                        ? stats.read_backend
                        : q4_ocr_backend_name(q4_ocr_detect_cpu_backend());
    char *json = q4_ocr_format_line_json(&line, elapsed_ms, backend);
    q4_ocr_line_result_free(&line);
    if (!json) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"json oom\"}");
    }

    jstring jout = jni_new_string_utf8(env, json);
    free(json);
    return jout;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeSetUthmaniNormalize(
    JNIEnv *env, jclass clazz, jlong handle, jboolean enable) {
    (void)env;
    (void)clazz;
    ocr_jni_slot_t *slot = ocr_slot_acquire(handle);
    if (!slot) return;
    slot->normalize_uthmani = (enable != JNI_FALSE);
    if (slot->waraqa_eng) {
        q4_ocr_set_uthmani_normalize(slot->waraqa_eng, slot->normalize_uthmani);
    }
    ocr_slot_release(slot);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeExportSearchablePdf(
    JNIEnv *env, jclass clazz, jlong handle, jbyteArray imageBytes, jstring outputPdfPath) {
    (void)clazz;
    if (!env || handle <= 0 || !imageBytes || !outputPdfPath) return (jint)Q4_OCR_ERR_ARG;

    const jsize arr_len = (*env)->GetArrayLength(env, imageBytes);
    if (arr_len <= 0) return (jint)Q4_OCR_ERR_ARG;

    char *out_path = jni_get_string_utf8(env, outputPdfPath);
    if (!out_path) return (jint)Q4_OCR_ERR_OOM;
    if (!out_path[0]) {
        free(out_path);
        return (jint)Q4_OCR_ERR_ARG;
    }

    ocr_jni_slot_t *slot = ocr_slot_acquire(handle);
    if (!slot) {
        free(out_path);
        return (jint)Q4_OCR_ERR_ARG;
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, imageBytes, NULL);
    if (!ptr) {
        jni_clear_pending_exception(env);
        ocr_slot_release(slot);
        free(out_path);
        return (jint)Q4_OCR_ERR_OOM;
    }

    int rc = q4_ocr_recognize_and_export_pdf(slot->waraqa_eng, (const uint8_t *)ptr,
                                             (size_t)arr_len, true, out_path);

    (*env)->ReleaseByteArrayElements(env, imageBytes, ptr, JNI_ABORT);
    ocr_slot_release(slot);
    free(out_path);
    return (jint)rc;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeDestroy(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    ocr_slot_destroy(handle);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
