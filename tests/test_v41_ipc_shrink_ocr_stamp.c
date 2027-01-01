/* SPDX-License-Identifier: Apache-2.0
 *
 * test_v41_ipc_shrink_ocr_stamp.c — Comprehensive Host + ASan + TSan Test &
 *                                   Benchmark Suite for v4.1 Engine P0 Fixes:
 *   - [P0-5] Cooperative Mid-Stream Elastic Shrink in src/http_server.c
 *            (eliminates 409 Conflict: engine_busy during active streaming)
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "q4_runtime.h"
#include "q4_kv_streamer.h"
#include "q4_v8_orchestrator.h"
#include "visual_cache.h"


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

int main(void) {
    printf("=== test_v41_ipc_shrink_ocr_stamp: [P0-5] Cooperative Mid-Stream Elastic Shrink ===\n");
    test_p05_cooperative_mid_stream_shrink();

    const int p = atomic_load(&g_pass);
    const int f = atomic_load(&g_fail);
    printf("V41 IPC-SHRINK RESULT: %d passed, %d failed\n", p, f);
    return (f == 0) ? 0 : 1;
}
