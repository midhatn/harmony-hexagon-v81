/* SPDX-License-Identifier: Apache-2.0
 *
 * test_v41_ipc_shrink_ocr_stamp.c — Comprehensive Host + ASan + TSan Test &
 *                                   Benchmark Suite for v4.1 Engine P0 Fixes:
 *   - [P0-5] Cooperative Mid-Stream Elastic Shrink in src/http_server.c
 *            (eliminates 409 Conflict: engine_busy during active streaming)
 *   - [P0-4] Fail-Closed Verified-Pack Stamp Cache in src_ocr/q4_vlocr.c &
 *            src_ocr/harmony_ocr_jni.c (sibling .q4vlocr_verify_cache, 0600,
 *            atomic O_CREAT|O_EXCL|O_NOFOLLOW + fsync + rename, fail-closed on
 *            ANY 1-byte tamper, restored-mtime stealth tamper, size/mtime/ino
 *            change, symlink, bad mode, or read-only dir fallback)
 *
 * Usage:
 *   ./test_v41_ipc_shrink_ocr_stamp                # Full functional + TSan suite
 *   ./test_v41_ipc_shrink_ocr_stamp --bench-mb 502 # Also run 502 MiB Q4VO open A/B
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define Q4_OCR_JNI_MOCK_HEADER "mock_jni_vlocr.h"

#include "q4_runtime.h"
#include "q4_kv_streamer.h"
#include "q4_v8_orchestrator.h"
#include "visual_cache.h"

#include "harmony_ocr_jni.c"
#include "test_vlocr_builder.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static _Atomic int g_pass = 0;
static _Atomic int g_fail = 0;

#define CHECK(cond, msg) do {                                                \
    if (cond) {                                                              \
        atomic_fetch_add_explicit(&g_pass, 1, memory_order_relaxed);         \
    } else {                                                                 \
        atomic_fetch_add_explicit(&g_fail, 1, memory_order_relaxed);         \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
    }                                                                        \
} while (0)

/* =========================================================================
 * 1. Minimal Tracking Mock JNI Runtime (for harmony_ocr_jni.c stamp tests)
 * ========================================================================= */

typedef struct mock_jstr {
    jchar *chars;
    jsize  len;
} mock_jstr_t;

typedef struct mock_jni_rt {
    struct JNIInvokeInterface_        vm_iface;
    const struct JNIInvokeInterface_ *vm_ptr;
    struct JNINativeInterface_        env_iface;
    const struct JNINativeInterface_ *env_ptr;
    _Atomic int                       local_refs;
    _Atomic int                       global_refs;
    _Atomic int                       str_pins;
    int                               cls_obj;
} mock_jni_rt_t;

static mock_jni_rt_t g_jni;

static jint JNICALL mj_get_env(JavaVM *vm, void **penv, jint version) {
    (void)vm;
    if (version != JNI_VERSION_1_6 || !penv) return JNI_ERR;
    *penv = (void *)&g_jni.env_ptr;
    return JNI_OK;
}

static jclass JNICALL mj_find_class(JNIEnv *env, const char *name) {
    (void)env;
    if (!name) return NULL;
    if (strcmp(name, "com/harmony/qwen4/ocr/WaraqaNativeBridge") == 0) {
        atomic_fetch_add_explicit(&g_jni.local_refs, 1, memory_order_relaxed);
        return (jclass)&g_jni.cls_obj;
    }
    return NULL;
}

static jobject JNICALL mj_new_global_ref(JNIEnv *env, jobject obj) {
    (void)env;
    if (!obj) return NULL;
    atomic_fetch_add_explicit(&g_jni.global_refs, 1, memory_order_relaxed);
    return obj;
}

static void JNICALL mj_del_global_ref(JNIEnv *env, jobject obj) {
    (void)env;
    if (!obj) return;
    atomic_fetch_sub_explicit(&g_jni.global_refs, 1, memory_order_relaxed);
}

static void JNICALL mj_del_local_ref(JNIEnv *env, jobject obj) {
    (void)env;
    if (!obj) return;
    atomic_fetch_sub_explicit(&g_jni.local_refs, 1, memory_order_relaxed);
}

static jboolean JNICALL mj_exc_check(JNIEnv *env) { (void)env; return JNI_FALSE; }
static void JNICALL mj_exc_clear(JNIEnv *env) { (void)env; }

static jstring JNICALL mj_new_string(JNIEnv *env, const jchar *u16, jsize len) {
    (void)env;
    if (len < 0) return NULL;
    mock_jstr_t *ms = (mock_jstr_t *)calloc(1u, sizeof(*ms));
    if (!ms) return NULL;
    ms->len = len;
    if (len > 0) {
        ms->chars = (jchar *)malloc((size_t)len * sizeof(jchar));
        if (!ms->chars) { free(ms); return NULL; }
        memcpy(ms->chars, u16, (size_t)len * sizeof(jchar));
    }
    return (jstring)ms;
}

static jsize JNICALL mj_get_str_len(JNIEnv *env, jstring s) {
    (void)env;
    const mock_jstr_t *ms = (const mock_jstr_t *)s;
    return ms ? ms->len : 0;
}

static const jchar *JNICALL mj_get_str_chars(JNIEnv *env, jstring s, jboolean *is_copy) {
    (void)env;
    if (is_copy) *is_copy = JNI_FALSE;
    const mock_jstr_t *ms = (const mock_jstr_t *)s;
    if (!ms) return NULL;
    atomic_fetch_add_explicit(&g_jni.str_pins, 1, memory_order_relaxed);
    static const jchar k_empty = 0u;
    return ms->chars ? ms->chars : &k_empty;
}

static void JNICALL mj_rel_str_chars(JNIEnv *env, jstring s, const jchar *chars) {
    (void)env; (void)s; (void)chars;
    atomic_fetch_sub_explicit(&g_jni.str_pins, 1, memory_order_relaxed);
}

static jsize JNICALL mj_get_arr_len(JNIEnv *env, jarray a) { (void)env; (void)a; return 0; }
static jbyte *JNICALL mj_get_ba(JNIEnv *env, jbyteArray a, jboolean *c) {
    (void)env; (void)a; (void)c; return NULL;
}
static void JNICALL mj_rel_ba(JNIEnv *env, jbyteArray a, jbyte *e, jint m) {
    (void)env; (void)a; (void)e; (void)m;
}

static void mj_init(void) {
    memset(&g_jni, 0, sizeof(g_jni));
    g_jni.vm_iface.GetEnv                    = mj_get_env;
    g_jni.vm_ptr                             = &g_jni.vm_iface;
    g_jni.env_iface.FindClass                = mj_find_class;
    g_jni.env_iface.NewGlobalRef             = mj_new_global_ref;
    g_jni.env_iface.DeleteGlobalRef          = mj_del_global_ref;
    g_jni.env_iface.DeleteLocalRef           = mj_del_local_ref;
    g_jni.env_iface.ExceptionCheck           = mj_exc_check;
    g_jni.env_iface.ExceptionClear           = mj_exc_clear;
    g_jni.env_iface.NewString                = mj_new_string;
    g_jni.env_iface.GetStringLength          = mj_get_str_len;
    g_jni.env_iface.GetStringChars           = mj_get_str_chars;
    g_jni.env_iface.ReleaseStringChars       = mj_rel_str_chars;
    g_jni.env_iface.GetArrayLength           = mj_get_arr_len;
    g_jni.env_iface.GetByteArrayElements     = mj_get_ba;
    g_jni.env_iface.ReleaseByteArrayElements = mj_rel_ba;
    g_jni.env_ptr                            = &g_jni.env_iface;
}

static jstring mj_make_str(const char *s) {
    return jni_new_string_utf8(&g_jni.env_ptr, s);
}

static void mj_free_str(jstring s) {
    if (!s) return;
    mock_jstr_t *ms = (mock_jstr_t *)s;
    free(ms->chars);
    free(ms);
}

static char *mj_str_to_cstr_free(jstring s) {
    if (!s) return NULL;
    char *out = jni_get_string_utf8(&g_jni.env_ptr, s);
    mj_free_str(s);
    return out;
}

/* =========================================================================
 * 2. Socket & Filesystem Helpers
 * ========================================================================= */

static void *http_srv_thread(void *arg) {
    q4_http_serve_blocking((q4_http_server_t *)arg);
    return NULL;
}

static int tcp_connect_loopback(uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_port   = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static bool tcp_send_str(int fd, const char *s) {
    const size_t n = strlen(s);
    size_t sent = 0u;
    while (sent < n) {
        ssize_t w = send(fd, s + sent, n - sent, 0);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        sent += (size_t)w;
    }
    return true;
}

static char *http_roundtrip(uint16_t port, const char *req_raw) {
    int fd = tcp_connect_loopback(port);
    if (fd < 0) return NULL;
    if (!tcp_send_str(fd, req_raw)) {
        close(fd);
        return NULL;
    }
    size_t cap = 65536u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(fd); return NULL; }
    for (;;) {
        if (len + 4096u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); close(fd); return NULL; }
            buf = nb;
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1u, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0';
    close(fd);
    return buf;
}

static char *http_post_json(uint16_t port, const char *path, const char *body) {
    char req[2048];
    const size_t blen = body ? strlen(body) : 0u;
    int n = snprintf(req, sizeof(req),
                     "POST %s HTTP/1.1\r\nHost: localhost\r\n"
                     "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                     path, blen, body ? body : "");
    if (n <= 0 || (size_t)n >= sizeof(req)) return NULL;
    return http_roundtrip(port, req);
}

static void rm_rf_dir(const char *dir) {
    if (!dir || !dir[0]) return;
    (void)chmod(dir, 0700);
    DIR *d = opendir(dir);
    if (!d) {
        (void)unlink(dir);
        return;
    }
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char sub[1024];
        int n = snprintf(sub, sizeof(sub), "%s/%s", dir, de->d_name);
        if (n <= 0 || (size_t)n >= sizeof(sub)) continue;
        struct stat st;
        if (lstat(sub, &st) == 0 && S_ISDIR(st.st_mode)) {
            rm_rf_dir(sub);
        } else {
            (void)unlink(sub);
        }
    }
    closedir(d);
    (void)rmdir(dir);
}

static bool find_single_stamp_file(const char *cache_dir, char *out_path, size_t out_cap,
                                   int *out_tmp_count) {
    if (out_tmp_count) *out_tmp_count = 0;
    DIR *d = opendir(cache_dir);
    if (!d) return false;
    bool found = false;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        if (strstr(de->d_name, ".tmp.") != NULL) {
            if (out_tmp_count) (*out_tmp_count)++;
            continue;
        }
        const size_t nlen = strlen(de->d_name);
        if (nlen > 6u && strcmp(de->d_name + nlen - 6u, ".stamp") == 0) {
            int n = snprintf(out_path, out_cap, "%s/%s", cache_dir, de->d_name);
            if (n > 0 && (size_t)n < out_cap) found = true;
        }
    }
    closedir(d);
    return found;
}

static bool pick_private_test_root(char *out_dir, size_t out_cap) {
    const long pid = (long)getpid();
    const char *home = getenv("HOME");
    if (home && home[0] == '/' &&
        strncmp(home, "/tmp", 4u) != 0 &&
        strncmp(home, "/var/tmp", 8u) != 0 &&
        strncmp(home, "/data/local/tmp", 15u) != 0) {
        int n = snprintf(out_dir, out_cap, "%s/.v41_ocr_stamp_test_%ld", home, pid);
        if (n > 0 && (size_t)n < out_cap && mkdir(out_dir, 0700) == 0) {
            return true;
        }
    }
    char cwd[384];
    if (getcwd(cwd, sizeof(cwd)) != NULL &&
        strncmp(cwd, "/tmp", 4u) != 0 &&
        strncmp(cwd, "/var/tmp", 8u) != 0 &&
        strncmp(cwd, "/data/local/tmp", 15u) != 0) {
        int n = snprintf(out_dir, out_cap, "%s/.v41_ocr_stamp_test_%ld", cwd, pid);
        if (n > 0 && (size_t)n < out_cap && mkdir(out_dir, 0700) == 0) {
            return true;
        }
    }
    return false;
}

static void seed_visual_cache(q4_visual_cache_t *vc, uint32_t tag) {
    if (!vc) return;
    q4_vis_emb_t emb;
    memset(&emb, 0, sizeof(emb));
    emb.n_tokens = 16u;
    emb.out_dim  = 64u;
    emb.grid_t   = 1u;
    emb.grid_y   = 4u;
    emb.grid_x   = 4u;
    emb.data     = (float *)calloc((size_t)emb.n_tokens * emb.out_dim, sizeof(float));
    if (!emb.data) return;
    emb.data[0] = (float)tag;
    uint8_t dummy_rgb[64];
    memset(dummy_rgb, (int)(tag & 0xFFu), sizeof(dummy_rgb));
    q4_visual_cache_key_t k;
    q4_visual_cache_make_key(dummy_rgb, sizeof(dummy_rgb), "dummy.q4v", 4u, 4u, NULL, &k);
    (void)q4_visual_cache_put(vc, &k, &emb);
    q4_vis_emb_free(&emb);
}

/* =========================================================================
 * 3. Suite 1: [P0-5] Cooperative Mid-Stream Elastic Shrink + TSan Stress
 * ========================================================================= */

typedef struct slow_sse_client {
    uint16_t    port;
    int         max_tokens;
    _Atomic int headers_seen;
    _Atomic int release_drain;
    bool        got_http_200;
    bool        got_sse_type;
    bool        got_done;
    size_t      total_bytes;
} slow_sse_client_t;

static void *slow_sse_client_fn(void *arg) {
    slow_sse_client_t *c = (slow_sse_client_t *)arg;
    int fd = tcp_connect_loopback(c->port);
    if (fd < 0) {
        atomic_store_explicit(&c->headers_seen, -1, memory_order_release);
        return NULL;
    }
    int rcv = 2048;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));

    char body[512];
    snprintf(body, sizeof(body),
             "{\"model\":\"v41-shrink-test\",\"stream\":true,\"max_tokens\":%d,"
             "\"messages\":[{\"role\":\"user\",\"content\":\"Count slowly from one to one hundred.\"}]}",
             c->max_tokens);
    char req[1024];
    snprintf(req, sizeof(req),
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
             "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
             strlen(body), body);
    if (!tcp_send_str(fd, req)) {
        close(fd);
        atomic_store_explicit(&c->headers_seen, -1, memory_order_release);
        return NULL;
    }

    size_t cap = 131072u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        close(fd);
        atomic_store_explicit(&c->headers_seen, -1, memory_order_release);
        return NULL;
    }

    bool signaled = false;
    for (;;) {
        if (len + 4096u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) break;
            buf = nb;
        }
        /* Read small slice initially so we signal immediately once SSE headers arrive,
         * holding backpressure until the concurrent shrink request completes. */
        const size_t chunk = signaled ? 4096u : 256u;
        ssize_t r = recv(fd, buf + len, chunk, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        len += (size_t)r;
        buf[len] = '\0';

        if (!signaled && strstr(buf, "text/event-stream") != NULL) {
            signaled = true;
            atomic_store_explicit(&c->headers_seen, 1, memory_order_release);
            /* Pace reads gently while main thread fires POST /v1/harmony/shrink so
             * handle_chat stays inside q4_generate across multiple decode steps! */
            int waited_ms = 0;
            while (atomic_load_explicit(&c->release_drain, memory_order_acquire) == 0 &&
                   waited_ms < 2000) {
                struct timespec ts = { 0, 2000000L }; /* 2 ms */
                nanosleep(&ts, NULL);
                waited_ms += 2;
            }
        }
    }
    if (!signaled) {
        atomic_store_explicit(&c->headers_seen, -1, memory_order_release);
    }
    c->total_bytes  = len;
    c->got_http_200 = (strstr(buf, "HTTP/1.1 200 OK") != NULL);
    c->got_sse_type = (strstr(buf, "text/event-stream") != NULL);
    c->got_done     = (strstr(buf, "data: [DONE]") != NULL);
    free(buf);
    close(fd);
    return NULL;
}

typedef struct tsan_storm_arg {
    uint16_t       port;
    int            role; /* 0=stream chat, 1=shrink storm, 2=stats poll, 3=reclaim storm */
    int            iters;
    _Atomic bool  *stop_flag;
    int            ok_200;
    int            ok_202;
    int            err_409;
    int            other_err;
} tsan_storm_arg_t;

static void *tsan_storm_worker(void *arg) {
    tsan_storm_arg_t *w = (tsan_storm_arg_t *)arg;
    for (int i = 0; i < w->iters; i++) {
        if (w->role == 0) {
            char *r = http_post_json(
                w->port, "/v1/chat/completions",
                "{\"model\":\"v41-shrink-test\",\"stream\":true,\"max_tokens\":48,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"hello world\"}]}");
            if (r && strstr(r, "200 OK") && strstr(r, "data: [DONE]")) {
                w->ok_200++;
            } else {
                w->other_err++;
            }
            free(r);
        } else if (w->role == 1) {
            if (w->stop_flag && atomic_load_explicit(w->stop_flag, memory_order_acquire)) break;
            const char *payload = (i % 3 == 0) ? "{}"
                                : ((i % 3 == 1) ? "{\"target_bytes\":67108864,\"min_base_chunks\":4}"
                                                : "{\"target_bytes\":0,\"min_base_chunks\":0}");
            char *r = http_post_json(w->port, "/v1/harmony/shrink", payload);
            if (!r) {
                w->other_err++;
            } else if (strstr(r, "409 Conflict") != NULL || strstr(r, "engine_busy") != NULL) {
                w->err_409++;
            } else if (strstr(r, "202 Accepted") != NULL && strstr(r, "\"deferred\":true") != NULL) {
                w->ok_202++;
            } else if (strstr(r, "200 OK") != NULL && strstr(r, "\"ok\":true") != NULL) {
                w->ok_200++;
            } else {
                w->other_err++;
            }
            free(r);
            struct timespec ts = { 0, 1000000L }; /* 1 ms */
            nanosleep(&ts, NULL);
        } else if (w->role == 3) {
            if (w->stop_flag && atomic_load_explicit(w->stop_flag, memory_order_acquire)) break;
            char *r = http_post_json(w->port, "/v1/harmony/reclaim", "{}");
            if (!r) {
                w->other_err++;
            } else if (strstr(r, "409 Conflict") != NULL) {
                w->err_409++;
            } else if (strstr(r, "200 OK") != NULL && strstr(r, "\"ok\":true") != NULL) {
                w->ok_200++;
            } else {
                w->other_err++;
            }
            free(r);
            struct timespec ts = { 0, 1000000L };
            nanosleep(&ts, NULL);
        } else {
            if (w->stop_flag && atomic_load_explicit(w->stop_flag, memory_order_acquire)) break;
            char *r = http_roundtrip(w->port, "GET /api/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
            if (r && strstr(r, "200 OK") && strstr(r, "\"deferred_shrink_gen\":")) {
                w->ok_200++;
            } else {
                w->other_err++;
            }
            free(r);
            struct timespec ts = { 0, 1000000L };
            nanosleep(&ts, NULL);
        }
    }
    return NULL;
}

static void test_p05_cooperative_mid_stream_shrink(void) {
    printf("[v41-test] Suite 1: [P0-5] Cooperative mid-stream elastic shrink (src/http_server.c)...\n");

    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "1.0 open CPU-ref q4_engine");
    if (!eng) return;

    char ks_path[256];
    snprintf(ks_path, sizeof(ks_path), "/tmp/v41_p05_ks_%ld.bin", (long)getpid());
    q4_kv_streamer_config_t scfg;
    q4_kv_streamer_config_default(&scfg);
    scfg.backing_path = ks_path;
    scfg.max_ctx      = 4096u;
    q4_kv_streamer_t *ks = q4_kv_streamer_create(&scfg);
    if (ks) {
        q4_engine_attach_kv_streamer(eng, ks);
        const uint32_t tb = q4_kv_bytes_per_tok_layer(Q4_KV_FMT_K8V4_G64);
        uint8_t *blk = (uint8_t *)calloc(8u, tb);
        if (blk) {
            (void)q4_kv_streamer_write_block(ks, 0u, 0u, blk, 8u);
            free(blk);
        }
        uint32_t r4[1] = { 0u };
        (void)q4_kv_streamer_prefetch_async(ks, 0u, r4, 1u);
        const uint8_t *ob = NULL; size_t osz = 0u;
        (void)q4_kv_streamer_await_slot(ks, 0u, &ob, &osz, NULL, NULL);
    }

    q4_http_config_t hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    hcfg.host          = "127.0.0.1";
    hcfg.port          = 0;
    hcfg.default_think = Q4_THINK_OFF;
    hcfg.default_spec  = Q4_SPEC_OFF;
    hcfg.model_name    = "v41-shrink-test";
    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    CHECK(srv != NULL && q4_http_port(srv) > 0, "1.1 start HTTP server on ephemeral port");
    if (!srv) {
        q4_engine_close(eng); /* owns & destroys attached ks */
        (void)unlink(ks_path);
        return;
    }

    const uint16_t port = q4_http_port(srv);
    pthread_t srv_th;
    CHECK(pthread_create(&srv_th, NULL, http_srv_thread, srv) == 0, "1.1b spawn HTTP serve thread");
    usleep(15000);

    /* 1a. Malformed JSON returns 400 Bad Request */
    {
        char *r = http_post_json(port, "/v1/harmony/shrink", "{bad_json");
        CHECK(r != NULL && strstr(r, "400 Bad Request") != NULL,
              "1.2 malformed JSON to /v1/harmony/shrink returns 400");
        free(r);
    }

    /* 1b. Idle synchronous shrink & reclaim return 200 OK with deferred:false */
    {
        seed_visual_cache(q4_http_visual_cache(srv), 1u);
        char *rs = http_post_json(port, "/v1/harmony/shrink",
                                  "{\"target_bytes\":134217728,\"min_base_chunks\":1}");
        CHECK(rs != NULL &&
              strstr(rs, "200 OK") != NULL &&
              strstr(rs, "\"ok\":true") != NULL &&
              strstr(rs, "\"action\":\"shrink\"") != NULL &&
              strstr(rs, "\"deferred\":false") != NULL &&
              strstr(rs, "\"target_bytes\":134217728") != NULL &&
              strstr(rs, "\"shrunk\":true") != NULL &&
              q4_engine_is_elastic_shrunk(eng),
              "1.3 idle POST /v1/harmony/shrink executes synchronously (200 OK, deferred:false)");
        free(rs);

        char *rr = http_post_json(port, "/v1/harmony/reclaim", "{}");
        CHECK(rr != NULL &&
              strstr(rr, "200 OK") != NULL &&
              strstr(rr, "\"ok\":true") != NULL &&
              strstr(rr, "\"action\":\"reclaim\"") != NULL &&
              strstr(rr, "\"deferred\":false") != NULL &&
              strstr(rr, "\"shrunk\":false") != NULL &&
              !q4_engine_is_elastic_shrunk(eng),
              "1.4 idle POST /v1/harmony/reclaim restores engine synchronously (200 OK)");
        free(rr);
    }

    /* 1c. Mid-stream active SSE generation: POST /v1/harmony/shrink MUST NOT return 409!
     *     Must return 202 Accepted (deferred:true), immediately clear vis_cache, execute
     *     engine elastic shrink cooperatively at the token callback safe-point, and let the
     *     SSE stream finish 100% intact with [DONE]! */
    {
        seed_visual_cache(q4_http_visual_cache(srv), 2u);
        q4_visual_cache_stats_t vcs_before;
        q4_visual_cache_get_stats(q4_http_visual_cache(srv), &vcs_before);
        CHECK(vcs_before.bytes_used > 0u, "1.5a visual cache populated before mid-stream shrink");

        slow_sse_client_t cli;
        memset(&cli, 0, sizeof(cli));
        cli.port       = port;
        cli.max_tokens = 256;
        atomic_init(&cli.headers_seen, 0);
        atomic_init(&cli.release_drain, 0);

        pthread_t cth;
        CHECK(pthread_create(&cth, NULL, slow_sse_client_fn, &cli) == 0,
              "1.5b spawn active SSE streaming client");

        int wait_hdr = 0;
        while (atomic_load_explicit(&cli.headers_seen, memory_order_acquire) == 0 && wait_hdr < 5000) {
            struct timespec ts = { 0, 1000000L }; /* 1 ms */
            nanosleep(&ts, NULL);
            wait_hdr++;
        }
        CHECK(atomic_load_explicit(&cli.headers_seen, memory_order_acquire) == 1,
              "1.5c SSE stream active (headers received -> gen_mu held by handle_chat)");

        /* Fire mid-stream shrink while generation holds gen_mu! */
        char *ms_sh = http_post_json(port, "/v1/harmony/shrink", "{\"target_bytes\":67108864}");
        CHECK(ms_sh != NULL &&
              strstr(ms_sh, "409 Conflict") == NULL &&
              strstr(ms_sh, "engine_busy") == NULL &&
              strstr(ms_sh, "202 Accepted") != NULL &&
              strstr(ms_sh, "\"ok\":true") != NULL &&
              strstr(ms_sh, "\"deferred\":true") != NULL &&
              strstr(ms_sh, "\"deferred_gen\":1") != NULL,
              "1.5d mid-stream POST /v1/harmony/shrink returns 202 Accepted deferred:true (0 409!)");
        free(ms_sh);

        /* Visual cache is already reclaimed immediately even before stream finishes! */
        q4_visual_cache_stats_t vcs_mid;
        q4_visual_cache_get_stats(q4_http_visual_cache(srv), &vcs_mid);
        CHECK(vcs_mid.bytes_used == 0u,
              "1.5e thread-safe visual cache reclaimed immediately during mid-stream shrink");

        /* Mid-stream POST /v1/harmony/reclaim while busy still rejects cleanly with 409 */
        char *ms_rec = http_post_json(port, "/v1/harmony/reclaim", "{}");
        CHECK(ms_rec != NULL && strstr(ms_rec, "409 Conflict") != NULL,
              "1.5f mid-stream POST /v1/harmony/reclaim still guards regrow with 409 Conflict");
        free(ms_rec);

        /* Release SSE client to drain remaining tokens to [DONE] */
        atomic_store_explicit(&cli.release_drain, 1, memory_order_release);
        (void)pthread_join(cth, NULL);

        CHECK(cli.got_http_200 && cli.got_sse_type && cli.got_done && cli.total_bytes > 500u,
              "1.5g active SSE stream completed cleanly to [DONE] with zero corruption");

        /* Wait briefly for handle_chat cleanup & verify cooperative shrink executed! */
        CHECK(q4_engine_is_elastic_shrunk(eng),
              "1.5h engine elastic_shrunk == true after cooperative safe-point execution");

        char *st = http_roundtrip(port, "GET /api/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(st != NULL &&
              strstr(st, "\"deferred_shrink_pending\":false") != NULL &&
              strstr(st, "\"deferred_shrink_gen\":1") != NULL &&
              strstr(st, "\"deferred_shrink_done_gen\":1") != NULL &&
              strstr(st, "\"deferred_shrink_executions\":1") != NULL,
              "1.5i GET /api/stats confirms deferred_shrink_pending:false & gen==done_gen==1");
        free(st);

        /* Restore engine for stress test */
        char *rr = http_post_json(port, "/v1/harmony/reclaim", "{}");
        CHECK(rr != NULL && strstr(rr, "200 OK") != NULL && !q4_engine_is_elastic_shrunk(eng),
              "1.5j reclaim restores engine cleanly after cooperative mid-stream shrink");
        free(rr);
    }

    /* 1d. Multi-threaded TSan concurrency storm: 2 streamers + 4 shrinkers + 2 stats pollers */
    {
        _Atomic bool stop_storm = false;
        pthread_t th[8];
        tsan_storm_arg_t wa[8];
        memset(wa, 0, sizeof(wa));
        for (int i = 0; i < 8; i++) {
            wa[i].port      = port;
            wa[i].stop_flag = &stop_storm;
            if (i < 2)      { wa[i].role = 0; wa[i].iters = 4; }
            else if (i < 6) { wa[i].role = 1; wa[i].iters = 20; }
            else            { wa[i].role = 2; wa[i].iters = 25; }
            CHECK(pthread_create(&th[i], NULL, tsan_storm_worker, &wa[i]) == 0,
                  "1.6a spawn TSan concurrent shrink/stream worker");
        }
        /* Join streaming threads first, then signal storm workers to stop cleanly */
        for (int i = 0; i < 2; i++) (void)pthread_join(th[i], NULL);
        atomic_store_explicit(&stop_storm, true, memory_order_release);
        for (int i = 2; i < 8; i++) (void)pthread_join(th[i], NULL);

        int tot_stream_ok = wa[0].ok_200 + wa[1].ok_200;
        int tot_sh_ok = 0, tot_sh_409 = 0, tot_other = 0;
        for (int i = 2; i < 6; i++) {
            tot_sh_ok  += wa[i].ok_200 + wa[i].ok_202;
            tot_sh_409 += wa[i].err_409;
            tot_other  += wa[i].other_err;
        }
        for (int i = 0; i < 2; i++) tot_other += wa[i].other_err;
        for (int i = 6; i < 8; i++) tot_other += wa[i].other_err;

        CHECK(tot_stream_ok == 8 && tot_sh_ok > 0 && tot_sh_409 == 0 && tot_other == 0,
              "1.6b TSan concurrent storm: 8/8 streams OK, >0 shrinks OK, 0 HTTP 409, 0 errors");

        /* Zero lost wakeups: after all clients finish, pending MUST be false & engine shrunk */
        char *st = http_roundtrip(port, "GET /api/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(st != NULL &&
              strstr(st, "\"deferred_shrink_pending\":false") != NULL &&
              q4_engine_is_elastic_shrunk(eng),
              "1.6c zero lost wakeups after TSan storm (deferred_shrink_pending:false, shrunk:true)");
        free(st);
    }

    /* 1e. Round-2 [P1-1] + [P1-2] + [P1-3] + [P2-1] Targeted Concurrency Regressions:
     *     - Concurrent reclaim + shrink storm (202 Accepted shrink during reclaim NEVER erased)
     *     - High-frequency Dekker unlock-boundary race (short turns + tight shrink storm -> 0 stranded)
     *     - 2-producer mid-stream (0,0) vs (64MB,4) coalescing + min_base_chunks=0 turn-end latch */
    {
        /* 1e-1: Concurrent reclaim vs shrink storm across 4 threads (2 reclaim + 2 shrink) */
        {
            pthread_t rth[4];
            tsan_storm_arg_t rwa[4];
            memset(rwa, 0, sizeof(rwa));
            for (int i = 0; i < 4; i++) {
                rwa[i].port  = port;
                rwa[i].role  = (i < 2) ? 3 : 1;
                rwa[i].iters = 20;
                CHECK(pthread_create(&rth[i], NULL, tsan_storm_worker, &rwa[i]) == 0,
                      "1.7a spawn concurrent reclaim-vs-shrink worker");
            }
            for (int i = 0; i < 4; i++) (void)pthread_join(rth[i], NULL);
            CHECK(rwa[2].err_409 + rwa[3].err_409 == 0 &&
                  rwa[0].other_err + rwa[1].other_err + rwa[2].other_err + rwa[3].other_err == 0 &&
                  rwa[2].ok_200 + rwa[2].ok_202 + rwa[3].ok_200 + rwa[3].ok_202 == 40,
                  "1.7b concurrent reclaim-vs-shrink storm: 40/40 shrinks OK (0 409), 0 errors");
            char *st_r = http_roundtrip(port, "GET /api/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
            CHECK(st_r != NULL && strstr(st_r, "\"deferred_shrink_pending\":false") != NULL,
                  "1.7c zero stranded/erased shrinks after concurrent reclaim-vs-shrink storm");
            free(st_r);
        }

        /* 1e-2: High-frequency Dekker unlock-boundary race (2 streamers + 2 shrinkers) */
        char *r_rst = http_post_json(port, "/v1/harmony/reclaim", "{}");
        free(r_rst);

        _Atomic bool stop_dekker = false;
        pthread_t dth[4];
        tsan_storm_arg_t dwa[4];
        memset(dwa, 0, sizeof(dwa));
        for (int i = 0; i < 4; i++) {
            dwa[i].port      = port;
            dwa[i].stop_flag = &stop_dekker;
            if (i < 2) { dwa[i].role = 0; dwa[i].iters = 8; }
            else       { dwa[i].role = 1; dwa[i].iters = 40; }
            CHECK(pthread_create(&dth[i], NULL, tsan_storm_worker, &dwa[i]) == 0,
                  "1.7d spawn Dekker unlock-boundary stress thread");
        }
        for (int i = 0; i < 2; i++) (void)pthread_join(dth[i], NULL);
        atomic_store_explicit(&stop_dekker, true, memory_order_release);
        for (int i = 2; i < 4; i++) (void)pthread_join(dth[i], NULL);

        CHECK(dwa[0].ok_200 + dwa[1].ok_200 == 16 &&
              dwa[2].err_409 + dwa[3].err_409 == 0 &&
              dwa[0].other_err + dwa[1].other_err + dwa[2].other_err + dwa[3].other_err == 0,
              "1.7e Dekker boundary storm: 16/16 turns OK, 0 HTTP 409, 0 errors");

        char *st_d = http_roundtrip(port, "GET /api/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(st_d != NULL &&
              strstr(st_d, "\"deferred_shrink_pending\":false") != NULL &&
              q4_engine_is_elastic_shrunk(eng),
              "1.7f Dekker post-unlock drain guarantees 0 stranded 202 shrinks when idle");
        free(st_d);

        /* 1e-3: Mid-stream 2-producer (0,0) vs (64MB,4) coalescing + min_base_chunks=0 turn-end latch */
        char *r_rst2 = http_post_json(port, "/v1/harmony/reclaim", "{}");
        CHECK(r_rst2 != NULL && strstr(r_rst2, "200 OK") != NULL && !q4_engine_is_elastic_shrunk(eng),
              "1.8a reclaim before mid-stream coalescing + zero-base latch test");
        free(r_rst2);

        slow_sse_client_t cli2;
        memset(&cli2, 0, sizeof(cli2));
        cli2.port       = port;
        cli2.max_tokens = 256;
        atomic_init(&cli2.headers_seen, 0);
        atomic_init(&cli2.release_drain, 0);
        pthread_t cth2;
        CHECK(pthread_create(&cth2, NULL, slow_sse_client_fn, &cli2) == 0,
              "1.8b spawn SSE stream for 2-producer (0,0) vs (64MB,4) coalescing");

        int w2 = 0;
        while (atomic_load_explicit(&cli2.headers_seen, memory_order_acquire) == 0 && w2 < 5000) {
            struct timespec ts = { 0, 1000000L };
            nanosleep(&ts, NULL);
            w2++;
        }
        CHECK(atomic_load_explicit(&cli2.headers_seen, memory_order_acquire) == 1,
              "1.8c SSE stream active for coalescing test");

        /* Enqueue full (0,0) shrink then weaker (64MB,4) shrink while stream holds gen_mu */
        char *sh_full = http_post_json(port, "/v1/harmony/shrink",
                                       "{\"target_bytes\":0,\"min_base_chunks\":0}");
        char *sh_part = http_post_json(port, "/v1/harmony/shrink",
                                       "{\"target_bytes\":67108864,\"min_base_chunks\":4}");
        CHECK(sh_full != NULL && strstr(sh_full, "409 Conflict") == NULL &&
              (strstr(sh_full, "202 Accepted") != NULL || strstr(sh_full, "200 OK") != NULL) &&
              sh_part != NULL && strstr(sh_part, "409 Conflict") == NULL &&
              (strstr(sh_part, "202 Accepted") != NULL || strstr(sh_part, "200 OK") != NULL),
              "1.8d concurrent full (0,0) + partial (64MB,4) mid-stream shrinks accepted (0 409)");
        free(sh_full);
        free(sh_part);

        atomic_store_explicit(&cli2.release_drain, 1, memory_order_release);
        (void)pthread_join(cth2, NULL);

        CHECK(cli2.got_http_200 && cli2.got_done && q4_engine_is_elastic_shrunk(eng),
              "1.8e SSE completed cleanly and zero-base turn-end shrink executed");
        char *st_c = http_roundtrip(port, "GET /api/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(st_c != NULL && strstr(st_c, "\"deferred_shrink_pending\":false") != NULL,
              "1.8f zero pending shrinks after coalesced zero-base turn-end drain");
        free(st_c);
    }

    q4_http_stop(srv);
    (void)pthread_join(srv_th, NULL);
    q4_http_destroy(srv);
    q4_engine_close(eng); /* owns & destroys attached ks */
    (void)unlink(ks_path);

    /* 1f. Pre-SSE context_length_exceeded guard: oversized prompt MUST fail closed
     *     with 400 Bad Request JSON BEFORE transmitting HTTP 200 OK SSE headers! */
    {
        q4_engine_config_t scfg;
        q4_engine_config_default(&scfg);
        scfg.cpu_ref_mode = true;
        scfg.max_context  = 256u;
        q4_engine_t *seng = q4_engine_open(&scfg);
        CHECK(seng != NULL && q4_engine_max_context(seng) == 256u,
              "1.9a open 256-tok max_context CPU-ref engine for context_length_exceeded guard");
        if (seng) {
            q4_http_config_t shcfg;
            memset(&shcfg, 0, sizeof(shcfg));
            shcfg.host          = "127.0.0.1";
            shcfg.port          = 0;
            shcfg.default_think = Q4_THINK_OFF;
            shcfg.default_spec  = Q4_SPEC_OFF;
            shcfg.model_name    = "qwen4-ctx-guard";
            q4_http_server_t *ssrv = q4_http_start(seng, &shcfg);
            uint16_t sport = ssrv ? q4_http_port(ssrv) : 0u;
            pthread_t ssth;
            bool started = (ssrv != NULL && sport != 0u &&
                            pthread_create(&ssth, NULL, http_srv_thread, ssrv) == 0);
            if (started) usleep(15000);
            CHECK(started, "1.9b start HTTP server on 256-tok max_context engine");
            if (started) {
                /* Build a >700-token prompt (>256 max_context under byte tokenizer) */
                char big_msg[2048];
                size_t p = 0u;
                p += (size_t)snprintf(big_msg + p, sizeof(big_msg) - p,
                                      "{\"model\":\"qwen4-ctx-guard\",\"stream\":true,\"max_tokens\":8,"
                                      "\"messages\":[{\"role\":\"user\",\"content\":\"");
                for (int i = 0; i < 120 && p + 12u < sizeof(big_msg); i++) {
                    p += (size_t)snprintf(big_msg + p, sizeof(big_msg) - p, "tok%d ", i);
                }
                (void)snprintf(big_msg + p, sizeof(big_msg) - p, "\"}]}");

                char *r_sse = http_post_json(sport, "/v1/chat/completions", big_msg);
                CHECK(r_sse != NULL &&
                      strstr(r_sse, "400 Bad Request") != NULL &&
                      strstr(r_sse, "200 OK") == NULL &&
                      strstr(r_sse, "text/event-stream") == NULL &&
                      strstr(r_sse, "\"context_length_exceeded\"") != NULL,
                      "1.9c oversized SSE prompt returns 400 context_length_exceeded BEFORE HTTP 200 SSE headers");
                free(r_sse);

                /* Non-streaming oversized prompt also returns 400 context_length_exceeded */
                char big_ns[2048];
                size_t q = 0u;
                q += (size_t)snprintf(big_ns + q, sizeof(big_ns) - q,
                                      "{\"model\":\"qwen4-ctx-guard\",\"stream\":false,\"max_tokens\":8,"
                                      "\"messages\":[{\"role\":\"user\",\"content\":\"");
                for (int i = 0; i < 120 && q + 12u < sizeof(big_ns); i++) {
                    q += (size_t)snprintf(big_ns + q, sizeof(big_ns) - q, "tok%d ", i);
                }
                (void)snprintf(big_ns + q, sizeof(big_ns) - q, "\"}]}");
                char *r_ns = http_post_json(sport, "/v1/chat/completions", big_ns);
                CHECK(r_ns != NULL &&
                      strstr(r_ns, "400 Bad Request") != NULL &&
                      strstr(r_ns, "\"context_length_exceeded\"") != NULL,
                      "1.9d oversized non-stream prompt returns 400 context_length_exceeded");
                free(r_ns);

                /* Valid short prompt with oversized max_tokens clamps cleanly and returns 200 SSE */
                char *r_ok = http_post_json(
                    sport, "/v1/chat/completions",
                    "{\"model\":\"qwen4-ctx-guard\",\"stream\":true,\"max_tokens\":512,"
                    "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
                CHECK(r_ok != NULL &&
                      strstr(r_ok, "200 OK") != NULL &&
                      strstr(r_ok, "text/event-stream") != NULL &&
                      strstr(r_ok, "data: [DONE]") != NULL,
                      "1.9e valid short prompt clamps max_tokens to remaining context and completes 200 SSE");
                free(r_ok);

                q4_http_stop(ssrv);
                (void)pthread_join(ssth, NULL);
            }
            if (ssrv) q4_http_destroy(ssrv);
            q4_engine_close(seng);
        }
    }
}

/* =========================================================================
 * 4. Suite 2: [P0-4] Fail-Closed OCR Verified-Pack Stamp Cache + TSan
 * ========================================================================= */

typedef struct ocr_tsan_arg {
    const char  *pack_path;
    bool         use_jni;
    int          iters;
    int          ok_count;
    int          stamp_hits;
} ocr_tsan_arg_t;

static void *ocr_tsan_open_worker(void *arg) {
    ocr_tsan_arg_t *w = (ocr_tsan_arg_t *)arg;
    for (int i = 0; i < w->iters; i++) {
        if (w->use_jni) {
            JNIEnv *env = &g_jni.env_ptr;
            jstring jp = mj_make_str(w->pack_path);
            jlong h = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrOpen(
                env, NULL, jp, 2, JNI_FALSE);
            mj_free_str(jp);
            if (h > 0) {
                jstring jcap = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrCapabilities(
                    env, NULL, h);
                char *cap = mj_str_to_cstr_free(jcap);
                if (cap && strstr(cap, "\"sha256_verified\":true") != NULL) {
                    w->ok_count++;
                    if (strstr(cap, "\"sha256_stamp_hit\":true") != NULL) w->stamp_hits++;
                }
                free(cap);
                Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrClose(env, NULL, h);
            }
        } else {
            q4_vlocr_opts_t opts;
            q4_vlocr_opts_default(&opts);
            opts.num_threads   = 2u;
            opts.verify_sha256 = true;
            q4_vlocr_engine_t *eng = NULL;
            if (q4_vlocr_open(w->pack_path, &opts, &eng) == Q4_VLOCR_OK && eng) {
                char *cap = q4_vlocr_format_capabilities_json(eng);
                if (cap && strstr(cap, "\"sha256_verified\":true") != NULL) {
                    w->ok_count++;
                    if (strstr(cap, "\"sha256_stamp_hit\":true") != NULL) w->stamp_hits++;
                }
                free(cap);
                q4_vlocr_close(eng);
            }
        }
    }
    return NULL;
}

static bool open_and_check_stamp(const char *path, int *out_rc, bool *out_verified, bool *out_hit) {
    if (out_rc) *out_rc = Q4_VLOCR_ERR_IO;
    if (out_verified) *out_verified = false;
    if (out_hit) *out_hit = false;

    q4_vlocr_opts_t opts;
    q4_vlocr_opts_default(&opts);
    opts.num_threads   = 2u;
    opts.verify_sha256 = true;
    q4_vlocr_engine_t *eng = NULL;
    int rc = q4_vlocr_open(path, &opts, &eng);
    if (out_rc) *out_rc = rc;
    if (rc != Q4_VLOCR_OK || !eng) return false;

    q4_vlocr_stats_t st;
    q4_vlocr_get_stats(eng, &st);
    if (out_verified) *out_verified = st.sha256_verified;

    char *cap = q4_vlocr_format_capabilities_json(eng);
    if (cap && out_hit) {
        *out_hit = (strstr(cap, "\"sha256_stamp_hit\":true") != NULL);
    }
    free(cap);
    q4_vlocr_close(eng);
    return true;
}

static bool flip_file_byte(const char *path, uint64_t off, uint8_t mask, bool restore_mtime) {
    struct stat st0;
    if (stat(path, &st0) != 0) return false;
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return false;
    uint8_t b = 0u;
    if (pread(fd, &b, 1u, (off_t)off) != 1) { close(fd); return false; }
    b ^= mask;
    if (pwrite(fd, &b, 1u, (off_t)off) != 1) { close(fd); return false; }
    if (restore_mtime) {
        struct timespec times[2];
        times[0] = st0.st_atim;
        times[1] = st0.st_mtim;
        (void)futimens(fd, times);
    }
    close(fd);
    return true;
}

static void test_p04_ocr_verify_stamp_cache(void) {
    printf("[v41-test] Suite 2: [P0-4] Fail-closed OCR verified-pack stamp cache (src_ocr/q4_vlocr.c + JNI)...\n");

    const char *saved_env_p = getenv("HARMONY_OCR_VERIFY_CACHE_DIR");
    char saved_env[512];
    saved_env[0] = '\0';
    bool had_env = (saved_env_p != NULL);
    if (had_env) snprintf(saved_env, sizeof(saved_env), "%s", saved_env_p);
    unsetenv("HARMONY_OCR_VERIFY_CACHE_DIR");

    /* 2a. Forbidden /tmp directory must NEVER create or trust stamps */
    {
        char tmp_pack[192];
        snprintf(tmp_pack, sizeof(tmp_pack), "/tmp/v41_ocr_notmp_%ld.q4vo", (long)getpid());
        CHECK(write_synthetic_q4vo_ex(tmp_pack, 24u, Q4_VLOCR_OVISOCR3_GQA_MASK,
                                      Q4_VLOCR_QT_W4_G64, true, false, 4101u) == 0,
              "2.1a write synthetic Q4VO in /tmp");
        int rc1 = 0, rc2 = 0;
        bool v1 = false, h1 = false, v2 = false, h2 = false;
        CHECK(open_and_check_stamp(tmp_pack, &rc1, &v1, &h1) &&
              open_and_check_stamp(tmp_pack, &rc2, &v2, &h2) &&
              v1 && !h1 && v2 && !h2,
              "2.1b /tmp pack always runs full SHA-256 (0 stamp cache in forbidden /tmp)");

        /* Explicitly test forbidden HARMONY_OCR_VERIFY_CACHE_DIR values (incl. repeated slashes) */
        static const char *const k_bad_env[] = {
            "/tmp", "//tmp", "///tmp/sub", "/var/tmp", "/var//tmp",
            "/data/local/tmp", "/data///local//tmp", "/tmp/sub", "../escape"
        };
        bool all_rejected = true;
        for (size_t i = 0u; i < sizeof(k_bad_env) / sizeof(k_bad_env[0]); i++) {
            setenv("HARMONY_OCR_VERIFY_CACHE_DIR", k_bad_env[i], 1);
            bool v = false, h = true;
            if (!open_and_check_stamp(tmp_pack, &rc1, &v, &h) || !v || h) {
                all_rejected = false;
            }
        }
        unsetenv("HARMONY_OCR_VERIFY_CACHE_DIR");
        CHECK(all_rejected, "2.1c forbidden HARMONY_OCR_VERIFY_CACHE_DIR (/tmp,/var/tmp,/data/local/tmp,..) rejected");
        (void)unlink(tmp_pack);
    }

    char priv_root[512];
    const bool have_priv = pick_private_test_root(priv_root, sizeof(priv_root));
    CHECK(have_priv, "2.2a create private 0700 test root outside /tmp");
    if (!have_priv) goto restore_env;

    char pack_path[640], cache_dir[640];
    snprintf(pack_path, sizeof(pack_path), "%s/nuqta_test.q4vo", priv_root);
    snprintf(cache_dir, sizeof(cache_dir), "%s/.q4vlocr_verify_cache", priv_root);

    CHECK(write_synthetic_q4vo_ex(pack_path, 26u, Q4_VLOCR_NUQTA_08B_GQA_MASK,
                                  Q4_VLOCR_QT_Q8_ROW, false, true, 4102u) == 0,
          "2.2b write synthetic 26L Nuqta Q4VO pack in private 0700 dir");

    /* Read header to locate payload byte offset for tamper tests */
    q4_vlocr_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    {
        int fd = open(pack_path, O_RDONLY | O_CLOEXEC);
        CHECK(fd >= 0 && pread(fd, &hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr),
              "2.2c read Q4VO header");
        if (fd >= 0) close(fd);
    }

    /* 2b. Cold open (miss -> full SHA-256 -> atomic 0600 160B stamp) -> Warm open (stamp hit!) */
    {
        int rc = 0; bool ver = false, hit = false;
        CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && !hit,
              "2.3a 1st open is cold full SHA-256 (sha256_verified:true, sha256_stamp_hit:false)");

        char spath[768];
        int n_tmp = -1;
        bool has_stamp = find_single_stamp_file(cache_dir, spath, sizeof(spath), &n_tmp);
        struct stat sst;
        CHECK(has_stamp && n_tmp == 0 && lstat(spath, &sst) == 0 &&
              S_ISREG(sst.st_mode) && (sst.st_mode & 0777) == 0600 &&
              sst.st_size == 160,
              "2.3b sibling .q4vlocr_verify_cache created exact 0600 160B stamp with 0 .tmp leftovers");

        CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && hit,
              "2.3c 2nd open hits verified-pack stamp cache (sha256_verified:true, sha256_stamp_hit:true)");
    }

    /* 2c. Live JNI bridge (nativeInit, nativeInitEx, nativeVlocrOpen) uses stamp cache cleanly */
    {
        mj_init();
        JavaVM *vm  = &g_jni.vm_ptr;
        JNIEnv *env = &g_jni.env_ptr;
        CHECK(JNI_OnLoad(vm, NULL) == JNI_VERSION_1_6, "2.4a JNI_OnLoad succeeds");

        jstring jp = mj_make_str(pack_path);
        jlong h1 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrOpen(env, NULL, jp, 2, JNI_FALSE);
        jlong h2 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInit(env, NULL, jp, 2);
        mj_free_str(jp);
        CHECK(h1 > 0 && h2 > 0 && h1 != h2, "2.4b JNI nativeVlocrOpen & nativeInit succeed on warm pack");

        char *c1 = mj_str_to_cstr_free(
            Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrCapabilities(env, NULL, h1));
        char *c2 = mj_str_to_cstr_free(
            Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrCapabilities(env, NULL, h2));
        CHECK(c1 != NULL && strstr(c1, "\"verify_stamp_cache\":true") != NULL &&
              strstr(c1, "\"sha256_verified\":true") != NULL &&
              strstr(c1, "\"sha256_stamp_hit\":true") != NULL &&
              c2 != NULL && strstr(c2, "\"sha256_stamp_hit\":true") != NULL,
              "2.4c JNI nativeVlocrOpen & nativeInit report sha256_stamp_hit:true");
        free(c1);
        free(c2);

        Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrClose(env, NULL, h1);
        Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeDestroy(env, NULL, h2);
        JNI_OnUnload(vm, NULL);
        CHECK(atomic_load(&g_jni.global_refs) == 0 &&
              atomic_load(&g_jni.local_refs) == 0 &&
              atomic_load(&g_jni.str_pins) == 0,
              "2.4d JNI_OnUnload leaves 0 leaked refs/pins");
    }

    /* 2d. FAIL-CLOSED TAMPER MATRIX (all 9 security & fallback invariants!) */
    {
        int rc = 0; bool ver = false, hit = false;

        /* Attack 1: Normal 1-byte payload tamper -> stamp MUST invalidate -> Q4_VLOCR_ERR_INTEGRITY */
        CHECK(flip_file_byte(pack_path, hdr.llm_data_off + 17ULL, 0x01u, false),
              "2.5a flip 1 payload byte");
        CHECK(!open_and_check_stamp(pack_path, &rc, &ver, &hit) && rc == Q4_VLOCR_ERR_INTEGRITY,
              "2.5b 1-byte payload tamper invalidates stamp & fails closed (Q4_VLOCR_ERR_INTEGRITY)");

        /* Restore byte and re-warm stamp */
        CHECK(flip_file_byte(pack_path, hdr.llm_data_off + 17ULL, 0x01u, false),
              "2.5c restore payload byte");
        CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && !hit &&
              open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && hit,
              "2.5d restored pack re-verifies full SHA-256 then hits warm stamp");

        /* Attack 2: STEALTH 1-byte payload tamper WITH futimens() restoring exact old mtime!
         * Because ctime cannot be forged by unprivileged processes, stamp MUST STILL invalidate! */
        CHECK(flip_file_byte(pack_path, hdr.llm_data_off + 33ULL, 0x80u, true),
              "2.6a stealth 1-byte payload tamper with mtime restored via futimens()");
        CHECK(!open_and_check_stamp(pack_path, &rc, &ver, &hit) && rc == Q4_VLOCR_ERR_INTEGRITY,
              "2.6b stealth restored-mtime tamper caught via ctime -> fails closed (Q4_VLOCR_ERR_INTEGRITY)");
        CHECK(flip_file_byte(pack_path, hdr.llm_data_off + 33ULL, 0x80u, false),
              "2.6c restore stealth-tampered byte");
        CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && !hit &&
              open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && hit,
              "2.6d re-warm stamp after stealth restore");

        /* Attack 3: mtime change alone (utimensat) -> invalidates stamp -> re-hashes & succeeds */
        {
            struct timespec nt[2];
            nt[0].tv_sec = 0; nt[0].tv_nsec = UTIME_OMIT;
            nt[1].tv_sec = 1700000123; nt[1].tv_nsec = 456789u;
            CHECK(utimensat(AT_FDCWD, pack_path, nt, 0) == 0, "2.7a modify pack mtime");
            CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && !hit,
                  "2.7b mtime change invalidates stamp (runs full SHA-256, stamp_hit:false)");
            CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && hit,
                  "2.7c subsequent open hits refreshed stamp");
        }

        /* Attack 4: File size change (append 1 byte) -> fails closed! */
        {
            struct stat st_orig;
            CHECK(stat(pack_path, &st_orig) == 0, "2.8a stat original pack");
            int fd = open(pack_path, O_WRONLY | O_APPEND | O_CLOEXEC);
            uint8_t extra = 0xAAu;
            CHECK(fd >= 0 && write(fd, &extra, 1u) == 1, "2.8b append 1 byte to pack");
            if (fd >= 0) close(fd);
            CHECK(!open_and_check_stamp(pack_path, &rc, &ver, &hit) && rc == Q4_VLOCR_ERR_FORMAT,
                  "2.8c size change invalidates stamp & fails closed");
            CHECK(truncate(pack_path, st_orig.st_size) == 0, "2.8d restore original size");
            CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && !hit &&
                  open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && hit,
                  "2.8e re-warm stamp after size restore");
        }

        /* Attack 5: Inode replacement (rename copy over pack_path) -> invalidates stamp! */
        {
            char copy_path[640];
            snprintf(copy_path, sizeof(copy_path), "%s/nuqta_copy.q4vo", priv_root);
            CHECK(write_synthetic_q4vo_ex(copy_path, 26u, Q4_VLOCR_NUQTA_08B_GQA_MASK,
                                          Q4_VLOCR_QT_Q8_ROW, false, true, 4102u) == 0 &&
                  rename(copy_path, pack_path) == 0,
                  "2.9a atomically replace pack with new inode");
            CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && !hit,
                  "2.9b inode change invalidates stamp (runs full SHA-256)");
            CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && hit,
                  "2.9c re-hit warm stamp for new inode");
        }

        /* Attack 6: Tampered stamp file (1 byte flipped in .stamp) -> rejected & self-healed */
        {
            char spath[768];
            CHECK(find_single_stamp_file(cache_dir, spath, sizeof(spath), NULL) &&
                  flip_file_byte(spath, 80ULL, 0xFFu, false),
                  "2.10a flip 1 byte inside .stamp file");
            CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && !hit,
                  "2.10b tampered stamp rejected by self-SHA256 (falls back to full SHA-256)");
            CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && hit,
                  "2.10c fresh valid stamp heals cache cleanly");
        }

        /* Attack 7: Insecure stamp mode (0644) and symlink stamp (O_NOFOLLOW) -> rejected! */
        {
            char spath[768], target_copy[768];
            CHECK(find_single_stamp_file(cache_dir, spath, sizeof(spath), NULL) &&
                  chmod(spath, 0644) == 0,
                  "2.11a weaken stamp mode to 0644");
            CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && !hit,
                  "2.11b non-0600 stamp rejected (falls back to full SHA-256)");

            snprintf(target_copy, sizeof(target_copy), "%s/sym_target.bin", priv_root);
            CHECK(rename(spath, target_copy) == 0 && symlink(target_copy, spath) == 0,
                  "2.11c replace stamp with symlink");
            CHECK(open_and_check_stamp(pack_path, &rc, &ver, &hit) && ver && !hit,
                  "2.11d symlink stamp rejected via O_NOFOLLOW (falls back to full SHA-256)");
            (void)unlink(target_copy);
        }

        /* Attack 8: Read-only model directory (0500) -> graceful fallback to full SHA-256! */
        {
            char ro_dir[640], ro_pack[704];
            snprintf(ro_dir, sizeof(ro_dir), "%s/ro_dir", priv_root);
            snprintf(ro_pack, sizeof(ro_pack), "%s/ro_model.q4vo", ro_dir);
            CHECK(mkdir(ro_dir, 0700) == 0 &&
                  write_synthetic_q4vo_ex(ro_pack, 24u, Q4_VLOCR_OVISOCR3_GQA_MASK,
                                          Q4_VLOCR_QT_W4_G64, true, false, 4103u) == 0 &&
                  chmod(ro_dir, 0500) == 0,
                  "2.12a create read-only (0500) model directory");
            /* Note: root (uid==0) bypasses DAC 0500 on Linux; only assert !hit when non-root. */
            const bool ro_ok = open_and_check_stamp(ro_pack, &rc, &ver, &hit);
            CHECK(ro_ok && ver && (getuid() == 0 || !hit),
                  "2.12b read-only directory degrades gracefully to full SHA-256 without error");
            (void)chmod(ro_dir, 0700);
            rm_rf_dir(ro_dir);
        }

        /* Attack 9: Group-writable directory (0770) -> rejected! */
        {
            char gw_dir[640], gw_pack[704];
            snprintf(gw_dir, sizeof(gw_dir), "%s/gw_dir", priv_root);
            snprintf(gw_pack, sizeof(gw_pack), "%s/gw_model.q4vo", gw_dir);
            CHECK(mkdir(gw_dir, 0700) == 0 &&
                  write_synthetic_q4vo_ex(gw_pack, 24u, Q4_VLOCR_OVISOCR3_GQA_MASK,
                                          Q4_VLOCR_QT_W4_G64, true, false, 4104u) == 0 &&
                  chmod(gw_dir, 0770) == 0,
                  "2.13a create group-writable (0770) model directory");
            bool v1 = false, h1 = true, v2 = false, h2 = true;
            CHECK(open_and_check_stamp(gw_pack, &rc, &v1, &h1) &&
                  open_and_check_stamp(gw_pack, &rc, &v2, &h2) &&
                  v1 && !h1 && v2 && !h2,
                  "2.13b group-writable (0770) directory never trusts/creates stamp cache");
            (void)chmod(gw_dir, 0700);
            rm_rf_dir(gw_dir);
        }
    }

    /* 2e. Multi-threaded TSan stress: 8 concurrent threads racing cold stamp creation + warm JNI/C opens */
    {
        rm_rf_dir(cache_dir);
        mj_init();
        JavaVM *vm = &g_jni.vm_ptr;
        CHECK(JNI_OnLoad(vm, NULL) == JNI_VERSION_1_6, "2.14a JNI_OnLoad for TSan concurrent OCR open");

        pthread_t th[8];
        ocr_tsan_arg_t oa[8];
        memset(oa, 0, sizeof(oa));
        for (int i = 0; i < 8; i++) {
            oa[i].pack_path = pack_path;
            oa[i].use_jni   = ((i & 1) != 0);
            oa[i].iters     = 4;
            CHECK(pthread_create(&th[i], NULL, ocr_tsan_open_worker, &oa[i]) == 0,
                  "2.14b spawn concurrent OCR open thread");
        }
        int tot_ok = 0, tot_hits = 0;
        for (int i = 0; i < 8; i++) {
            (void)pthread_join(th[i], NULL);
            tot_ok   += oa[i].ok_count;
            tot_hits += oa[i].stamp_hits;
        }
        JNI_OnUnload(vm, NULL);

        char spath[768];
        int n_tmp = -1;
        bool has_stamp = find_single_stamp_file(cache_dir, spath, sizeof(spath), &n_tmp);
        struct stat sst;
        CHECK(tot_ok == 32 && tot_hits > 0 && has_stamp && n_tmp == 0 &&
              lstat(spath, &sst) == 0 && (sst.st_mode & 0777) == 0600 && sst.st_size == 160,
              "2.14c 8-thread concurrent cold+warm OCR open (C+JNI): 32/32 OK, stamp hits >0, 0 .tmp leaks");
    }

    rm_rf_dir(priv_root);

restore_env:
    if (had_env) setenv("HARMONY_OCR_VERIFY_CACHE_DIR", saved_env, 1);
    else unsetenv("HARMONY_OCR_VERIFY_CACHE_DIR");
}

/* =========================================================================
 * 5. Optional Real-Size Q4VO Open Latency Benchmark (--bench-mb 502)
 * ========================================================================= */

static bool grow_q4vo_to_size_mb(const char *path, uint32_t target_mb) {
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)Q4_VLOCR_HEADER_BYTES) {
        close(fd);
        return false;
    }
    q4_vlocr_header_t hdr;
    if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
        close(fd);
        return false;
    }
    const uint64_t target_bytes = ((uint64_t)target_mb * 1024ULL * 1024ULL) & ~4095ULL;
    const uint64_t cur_bytes    = (uint64_t)st.st_size;
    if (target_bytes > cur_bytes) {
        const size_t blk_sz = 1024u * 1024u;
        uint8_t *blk = (uint8_t *)malloc(blk_sz);
        if (!blk) { close(fd); return false; }
        for (size_t i = 0u; i < blk_sz; i++) {
            blk[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
        }
        uint64_t off = cur_bytes;
        while (off < target_bytes) {
            const uint64_t rem = target_bytes - off;
            const size_t take = (rem < (uint64_t)blk_sz) ? (size_t)rem : blk_sz;
            ssize_t w = pwrite(fd, blk, take, (off_t)off);
            if (w <= 0) { free(blk); close(fd); return false; }
            off += (uint64_t)w;
        }
        free(blk);
        hdr.total_file_bytes = target_bytes;
        hdr.llm_data_bytes   = target_bytes - hdr.llm_data_off;
    }

    /* Compute exact streaming FIPS 180-4 SHA-256 over [vit_data_off .. total_file_bytes) */
    const size_t chunk_sz = 1024u * 1024u;
    uint8_t *buf = (uint8_t *)malloc(chunk_sz);
    if (!buf) { close(fd); return false; }
    q4_sha256_ctx_t sctx;
    q4_sha256_init(&sctx);
    uint64_t off = hdr.vit_data_off;
    while (off < hdr.total_file_bytes) {
        const uint64_t rem = hdr.total_file_bytes - off;
        const size_t take = (rem < (uint64_t)chunk_sz) ? (size_t)rem : chunk_sz;
        size_t got = 0u;
        while (got < take && got < chunk_sz) {
            size_t want = take - got;
            if (want > chunk_sz - got) want = chunk_sz - got;
            ssize_t r = pread(fd, buf + got, want, (off_t)(off + (uint64_t)got));
            if (r <= 0 || (size_t)r > want) { free(buf); close(fd); return false; }
            got += (size_t)r;
        }
        q4_sha256_update(&sctx, buf, take);
        off += (uint64_t)take;
    }
    free(buf);
    q4_sha256_final(&sctx, hdr.payload_sha256);
    hdr.header_crc32 = q4_vlocr_crc32(&hdr, offsetof(q4_vlocr_header_t, header_crc32));
    if (pwrite(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
        close(fd);
        return false;
    }
    close(fd);
    return true;
}

static void run_ocr_open_benchmark(uint32_t bench_mb) {
    char priv_root[512];
    if (!pick_private_test_root(priv_root, sizeof(priv_root))) {
        fprintf(stderr, "BENCH ERROR: could not create private dir outside /tmp\n");
        return;
    }
    char pack_path[640], cache_dir[640];
    snprintf(pack_path, sizeof(pack_path), "%s/nuqta_bench_%umb.q4vo", priv_root, bench_mb);
    snprintf(cache_dir, sizeof(cache_dir), "%s/.q4vlocr_verify_cache", priv_root);

    printf("[v41-bench] Building %u MiB valid 26L Nuqta Q4VO pack at %s...\n", bench_mb, pack_path);
    if (write_synthetic_q4vo_ex(pack_path, 26u, Q4_VLOCR_NUQTA_08B_GQA_MASK,
                                Q4_VLOCR_QT_Q8_ROW, false, true, 9001u) != 0 ||
        !grow_q4vo_to_size_mb(pack_path, bench_mb)) {
        fprintf(stderr, "BENCH ERROR: failed to build %u MiB Q4VO pack\n", bench_mb);
        rm_rf_dir(priv_root);
        return;
    }

    unsetenv("HARMONY_OCR_VERIFY_CACHE_DIR");
    q4_vlocr_opts_t opts;
    q4_vlocr_opts_default(&opts);
    opts.num_threads   = 4u;
    opts.verify_sha256 = true;

    /* BEFORE: Cold open (full FIPS 180-4 SHA-256 over all ~502 MiB payload) */
    rm_rf_dir(cache_dir);
    q4_vlocr_engine_t *eng = NULL;
    uint64_t t0 = q4_now_ns();
    int rc_cold = q4_vlocr_open(pack_path, &opts, &eng);
    double cold_wall_ms = (double)(q4_now_ns() - t0) * 1e-6;
    q4_vlocr_stats_t st_cold;
    memset(&st_cold, 0, sizeof(st_cold));
    bool cold_hit = false;
    if (rc_cold == Q4_VLOCR_OK && eng) {
        q4_vlocr_get_stats(eng, &st_cold);
        char *cap = q4_vlocr_format_capabilities_json(eng);
        cold_hit = (cap && strstr(cap, "\"sha256_stamp_hit\":true") != NULL);
        free(cap);
        q4_vlocr_close(eng);
    }
    CHECK(rc_cold == Q4_VLOCR_OK && st_cold.sha256_verified && !cold_hit,
          "BENCH cold full-SHA256 open succeeded with stamp_hit=false");

    /* AFTER: 5 warm opens (verified-pack stamp hit) */
    double warm_sum_ms = 0.0, warm_min_ms = 1e9, warm_max_ms = 0.0;
    int warm_hits = 0;
    for (int i = 0; i < 5; i++) {
        eng = NULL;
        t0 = q4_now_ns();
        int rc_w = q4_vlocr_open(pack_path, &opts, &eng);
        double w_ms = (double)(q4_now_ns() - t0) * 1e-6;
        if (rc_w == Q4_VLOCR_OK && eng) {
            char *cap = q4_vlocr_format_capabilities_json(eng);
            if (cap && strstr(cap, "\"sha256_stamp_hit\":true") != NULL &&
                strstr(cap, "\"sha256_verified\":true") != NULL) {
                warm_hits++;
            }
            free(cap);
            q4_vlocr_close(eng);
        }
        warm_sum_ms += w_ms;
        if (w_ms < warm_min_ms) warm_min_ms = w_ms;
        if (w_ms > warm_max_ms) warm_max_ms = w_ms;
    }
    const double warm_avg_ms = warm_sum_ms / 5.0;
    const double speedup     = (warm_avg_ms > 0.0) ? (cold_wall_ms / warm_avg_ms) : 0.0;
    CHECK(warm_hits == 5 && warm_avg_ms < cold_wall_ms,
          "BENCH all 5 warm opens hit stamp cache and beat cold SHA-256 open");

    printf("[v41-bench] Q4VO %u MiB Open A/B:\n", bench_mb);
    printf("  BEFORE (cold full SHA-256): wall=%.3f ms (stats.load_ms=%.3f ms)\n",
           cold_wall_ms, st_cold.load_ms);
    printf("  AFTER  (warm stamp hit x5): avg=%.3f ms (min=%.3f ms, max=%.3f ms)\n",
           warm_avg_ms, warm_min_ms, warm_max_ms);
    printf("  SPEEDUP: %.1fx faster!\n", speedup);

    rm_rf_dir(priv_root);
}

int main(int argc, char **argv) {
    uint32_t bench_mb = 0u;
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--bench-mb") == 0) {
            bench_mb = (uint32_t)strtoul(argv[++i], NULL, 10);
        }
    }

    printf("=== test_v41_ipc_shrink_ocr_stamp: [P0-5] Mid-Stream Shrink & [P0-4] OCR Stamp Cache ===\n");
    test_p05_cooperative_mid_stream_shrink();
    test_p04_ocr_verify_stamp_cache();
    if (bench_mb > 0u) {
        run_ocr_open_benchmark(bench_mb);
    }

    const int p = atomic_load(&g_pass);
    const int f = atomic_load(&g_fail);
    printf("V41 IPC-SHRINK + OCR-STAMP RESULT: %d passed, %d failed\n", p, f);
    return (f == 0) ? 0 : 1;
}
