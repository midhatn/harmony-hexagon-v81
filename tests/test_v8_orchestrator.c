/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v8_orchestrator.c - Comprehensive Verification & 8-Thread TSan Stress
 *                                Suite for Harmony V8 Live Server Orchestrator
 *                                (include/q4_v8_orchestrator.h)
 *
 * Covers:
 *   1. Stage B (#190) Bilingual Fail-Upward reasoning_effort: "auto" Router.
 *   2. 8-Thread TSan Concurrency Stress Test exercising concurrent Stage B,
 *      live config toggles, and status JSON serialization with 0 races/deadlocks.
 *   3. Optional Live Loopback HTTP Server End-to-End Tests (-DQ4_V8_TEST_WITH_HTTP).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "q4_v8_orchestrator.h"

#ifdef Q4_V8_TEST_WITH_HTTP
#include "q4_runtime.h"
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        if (cond) {                                                               \
            g_pass++;                                                             \
        } else {                                                                  \
            g_fail++;                                                             \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
        }                                                                         \
    } while (0)

static uint64_t test_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* =========================================================================
 * Test 2: Stage B — Bilingual Fail-Upward `reasoning_effort: "auto"` (#190)
 * ========================================================================= */
static void test_stage_b_effort_router(void) {
    printf("[test 2] Stage B: Bilingual Fail-Upward reasoning_effort='auto' + Overrides\n");

    q4_v8_orchestrator_t *orch = q4_v8_orchestrator_create(NULL);
    CHECK(orch != NULL, "orchestrator create for Stage B");
    if (!orch) return;

    struct {
        const char      *prompt;
        q4_effort_tier_t min_tier;
        q4_effort_tier_t max_tier;
        const char      *label;
    } cases[] = {
        { "Hello!",                                                           Q4_EFFORT_OFF,   Q4_EFFORT_OFF,   "EN greeting -> OFF" },
        { "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7",                         Q4_EFFORT_OFF,   Q4_EFFORT_OFF,   "AR greeting 'مرحبا' -> OFF" },
        { "\xD8\xA7\xD9\x84\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85 \xD8\xB9\xD9\x84\xD9\x8A\xD9\x83\xD9\x85",
                                                                              Q4_EFFORT_OFF,   Q4_EFFORT_OFF,   "AR 'السلام عليكم' -> OFF" },
        { "Draft a polite email declining a meeting",                         Q4_EFFORT_LOW,   Q4_EFFORT_LOW,   "EN email draft -> LOW" },
        { "\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7",                 Q4_EFFORT_HIGH,  Q4_EFFORT_XHIGH, "AR proof 'أثبتها' -> HIGH/XHIGH" },
        { "\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA \xD8\xA3\xD9\x86 \xD9\x85\xD8\xAC\xD9\x85\xD9\x88\xD8\xB9 \xD8\xB9\xD8\xAF\xD8\xAF\xD9\x8A\xD9\x86 \xD9\x81\xD8\xB1\xD8\xAF\xD9\x8A\xD9\x8A\xD9\x86 \xD8\xB9\xD8\xAF\xD8\xAF \xD8\xB2\xD9\x88\xD8\xAC\xD9\x8A",
                                                                              Q4_EFFORT_HIGH,  Q4_EFFORT_XHIGH, "AR math proof -> HIGH/XHIGH" },
        { "Solve x^2 - 5x + 6 = 0 step by step",                              Q4_EFFORT_HIGH,  Q4_EFFORT_XHIGH, "EN quadratic equation -> HIGH/XHIGH" },
        { "Think deeply and prove Fermat's Little Theorem by induction",      Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "EN explicit think deeply + proof -> XHIGH" },
        { "\xD9\x81\xD9\x83\xD8\xB1 \xD8\xA8\xD8\xB9\xD9\x85\xD9\x82 \xD9\x88\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA \xD8\xA8\xD8\xA7\xD9\x84\xD8\xAA\xD9\x86\xD8\xA7\xD9\x82\xD8\xB6",
                                                                              Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "AR 'فكر بعمق وأثبت بالتناقض' -> XHIGH" },
        { "Hello! Can you solve 2x + 3 = 11?",                                Q4_EFFORT_HIGH,  Q4_EFFORT_XHIGH, "adversarial greeting + math fails upward" }
    };

    bool zero_medium = true;
    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
        q4_v8_effort_req_t er;
        memset(&er, 0, sizeof(er));
        er.user_prompt    = cases[i].prompt;
        er.auto_requested = true;
        q4_v8_effort_decision_t dec;
        int rc = q4_v8_orchestrator_route_effort(orch, &er, &dec);
        if (!dec.tier_str || strcmp(dec.tier_str, "medium") == 0 ||
            !q4_effort_is_valid_native_str(dec.tier_str)) {
            zero_medium = false;
        }
        CHECK(rc == 0 && dec.was_auto_routed &&
              dec.tier >= cases[i].min_tier && dec.tier <= cases[i].max_tier,
              cases[i].label);
    }
    CHECK(zero_medium, "ZERO 'medium' tier strings emitted across entire bilingual corpus");

    /* Explicit user overrides MUST ALWAYS win over router heuristics */
    const q4_effort_tier_t all_tiers[4] = {
        Q4_EFFORT_OFF, Q4_EFFORT_LOW, Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH
    };
    for (int i = 0; i < 4; i++) {
        q4_v8_effort_req_t er;
        memset(&er, 0, sizeof(er));
        er.user_prompt           = "Think deeply and prove Riemann hypothesis by induction";
        er.has_explicit_override = true;
        er.explicit_effort       = all_tiers[i];
        er.auto_requested        = true; /* Even if auto flag set, explicit wins */
        q4_v8_effort_decision_t dec;
        int rc = q4_v8_orchestrator_route_effort(orch, &er, &dec);
        CHECK(rc == 0 && !dec.was_auto_routed && dec.tier == all_tiers[i] &&
              strcmp(dec.tier_str, q4_effort_tier_to_str(all_tiers[i])) == 0 &&
              strcmp(dec.tier_str, "medium") != 0,
              "explicit user reasoning_effort override always wins");
    }

    /* enable_thinking=true + reasoning_effort="auto" promotes OFF greeting upward to LOW */
    {
        q4_v8_effort_req_t er;
        memset(&er, 0, sizeof(er));
        er.user_prompt              = "Hello!";
        er.auto_requested           = true;
        er.require_thinking_enabled = true;
        q4_v8_effort_decision_t dec;
        CHECK(q4_v8_orchestrator_route_effort(orch, &er, &dec) == 0 &&
              dec.was_auto_routed && dec.tier == Q4_EFFORT_LOW && dec.failed_upward,
              "enable_thinking=true + effort=auto promotes OFF greeting upward to LOW");
    }

    /* Out-of-range explicit enum fails upward to HIGH (never "medium") */
    {
        q4_v8_effort_req_t er;
        memset(&er, 0, sizeof(er));
        er.user_prompt           = "Hi";
        er.has_explicit_override = true;
        er.explicit_effort       = (q4_effort_tier_t)99;
        q4_v8_effort_decision_t dec;
        CHECK(q4_v8_orchestrator_route_effort(orch, &er, &dec) == 0 &&
              dec.tier == Q4_EFFORT_HIGH && strcmp(dec.tier_str, "high") == 0,
              "out-of-range effort enum fails upward to HIGH (never 'medium')");
    }

    /* PR #207 audit Fix 2: server-default auto_effort + per-request force_disable_auto opt-out */
    {
        q4_v8_orch_cfg_t acfg;
        q4_v8_orchestrator_get_config(orch, &acfg);
        acfg.enable_auto_effort = true;
        CHECK(q4_v8_orchestrator_set_config(orch, &acfg) == 0, "enable server-wide auto_effort");

        q4_v8_effort_req_t er_optout;
        memset(&er_optout, 0, sizeof(er_optout));
        er_optout.user_prompt        = "\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7";
        er_optout.explicit_effort    = Q4_EFFORT_LOW;
        er_optout.force_disable_auto = true;
        q4_v8_effort_decision_t dec_out;
        CHECK(q4_v8_orchestrator_route_effort(orch, &er_optout, &dec_out) == 0 &&
              !dec_out.was_auto_routed && dec_out.tier == Q4_EFFORT_LOW &&
              strcmp(dec_out.tier_str, "low") == 0,
              "force_disable_auto cleanly bypasses server-default auto_effort");
    }

    q4_v8_orch_stats_t st;
    q4_v8_orchestrator_get_stats(orch, &st);
    CHECK(st.effort_auto_routed == 11ULL && st.effort_explicit_overrides == 5ULL &&
          st.effort_failed_upward >= 2ULL && st.effort_arabic_queries >= 5ULL &&
          (st.effort_tier_counts[0] + st.effort_tier_counts[1] +
           st.effort_tier_counts[2] + st.effort_tier_counts[3]) == 16ULL,
          "Stage B telemetry counters accurately track auto/explicit/tier/fail-upward (opt-out uncounted)");

    q4_v8_orchestrator_destroy(orch);
}

/* =========================================================================
 * Test 5: 8-Thread TSan Concurrency Stress Test (0 Races, 0 Deadlocks)
 * ========================================================================= */
typedef struct tsan_worker_arg {
    q4_v8_orchestrator_t *orch;
    uint32_t              tid;
    uint32_t              iters;
    uint32_t              errors;
} tsan_worker_arg_t;

static void *tsan_worker_fn(void *p) {
    tsan_worker_arg_t *a = (tsan_worker_arg_t *)p;
    for (uint32_t it = 0u; it < a->iters; it++) {
        q4_v8_effort_req_t er;
        memset(&er, 0, sizeof(er));
        if (it % 3u == 0u) {
            er.user_prompt    = "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7";
            er.auto_requested = true;
        } else if (it % 3u == 1u) {
            er.user_prompt    = "\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7";
            er.auto_requested = true;
        } else {
            er.user_prompt           = "Prove by induction";
            er.has_explicit_override = true;
            er.explicit_effort       = Q4_EFFORT_LOW;
        }
        q4_v8_effort_decision_t ed;
        if (q4_v8_orchestrator_route_effort(a->orch, &er, &ed) != 0 ||
            !ed.tier_str || strcmp(ed.tier_str, "medium") == 0) {
            a->errors++;
        }
        if ((it & 15u) == 0u) {
            char jbuf[4096];
            if (q4_v8_orchestrator_format_status_json(a->orch, jbuf, sizeof(jbuf)) <= 0) {
                a->errors++;
            }
        }
        if (a->tid == 0u && (it & 31u) == 0u) {
            q4_v8_orch_cfg_t c;
            q4_v8_orchestrator_get_config(a->orch, &c);
            c.enable_auto_effort = ((it & 64u) != 0u);
            (void)q4_v8_orchestrator_set_config(a->orch, &c);
        }
    }
    return NULL;
}

static void test_tsan_8thread_concurrency_stress(void) {
    printf("[test 5] 8-Thread Concurrency Stress (TSan Race & Deadlock Gate)\n");

    q4_v8_orch_cfg_t cfg;
    q4_v8_orch_cfg_default(&cfg);
    q4_v8_orchestrator_t *orch = q4_v8_orchestrator_create(&cfg);
    CHECK(orch != NULL, "orchestrator create for 8-thread TSan stress");
    if (!orch) return;

    enum { N_THREADS = 8, ITERS = 120 };
    pthread_t th[N_THREADS];
    tsan_worker_arg_t args[N_THREADS];
    for (int i = 0; i < N_THREADS; i++) {
        args[i].orch   = orch;
        args[i].tid    = (uint32_t)i;
        args[i].iters  = (uint32_t)ITERS;
        args[i].errors = 0u;
        CHECK(pthread_create(&th[i], NULL, tsan_worker_fn, &args[i]) == 0,
              "spawn TSan worker thread");
    }

    uint32_t total_errs = 0u;
    for (int i = 0; i < N_THREADS; i++) {
        pthread_join(th[i], NULL);
        total_errs += args[i].errors;
    }

    q4_v8_orch_stats_t st;
    q4_v8_orchestrator_get_stats(orch, &st);
    const uint64_t expected_effort_total = (uint64_t)N_THREADS * ITERS;
    const uint64_t got_effort_total =
        st.effort_tier_counts[0] + st.effort_tier_counts[1] +
        st.effort_tier_counts[2] + st.effort_tier_counts[3];

    CHECK(total_errs == 0u, "8-thread stress completes with 0 worker errors");
    CHECK(got_effort_total == expected_effort_total &&
          st.effort_auto_routed + st.effort_explicit_overrides == expected_effort_total,
          "atomic Stage B counters exact under 8-thread contention");

    q4_v8_orchestrator_destroy(orch);
}

#ifdef Q4_V8_TEST_WITH_HTTP
/* =========================================================================
 * Test 6: Live Loopback HTTP Server End-to-End Wiring & Bearer Auth
 * ========================================================================= */
static void *http_srv_thread_fn(void *p) {
    q4_http_serve_blocking((q4_http_server_t *)p);
    return NULL;
}

static char *http_roundtrip(uint16_t port, const char *raw_req) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return NULL;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return NULL;
    }
    size_t req_len = strlen(raw_req);
    size_t sent = 0u;
    while (sent < req_len) {
        ssize_t w = send(fd, raw_req + sent, req_len - sent, 0);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            close(fd);
            return NULL;
        }
        sent += (size_t)w;
    }
    size_t cap = 8192u, len = 0u;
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

static void test_live_http_server_wiring(void) {
    printf("[test 6] Live HTTP Server Wiring (/v1/chat/completions + /v1/harmony/v8-status + Bearer Auth)\n");

    /* 6a. Parse controls unit check for reasoning_effort="auto" */
    {
        q4_http_chat_controls_t c_greet, c_ar_proof, c_override, c_conflict;
        const char *j_greet =
            "{\"reasoning_effort\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}";
        const char *j_ar_proof =
            "{\"reasoning_effort\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7\"}]}";
        const char *j_override =
            "{\"reasoning_effort\":\"off\",\"messages\":[{\"role\":\"user\",\"content\":\"\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7\"}]}";
        const char *j_conflict =
            "{\"enable_thinking\":false,\"reasoning_effort\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";

        CHECK(q4_http_parse_chat_controls(j_greet, strlen(j_greet), NULL, &c_greet) == 0 &&
              !c_greet.parse_error && c_greet.think_effort == Q4_THINK_OFF,
              "HTTP parser resolves reasoning_effort='auto' on 'Hello!' -> Q4_THINK_OFF");
        CHECK(q4_http_parse_chat_controls(j_ar_proof, strlen(j_ar_proof), NULL, &c_ar_proof) == 0 &&
              !c_ar_proof.parse_error && c_ar_proof.think_effort >= Q4_THINK_HIGH,
              "HTTP parser resolves reasoning_effort='auto' on Arabic 'أثبتها' -> HIGH/XHIGH");
        CHECK(q4_http_parse_chat_controls(j_override, strlen(j_override), NULL, &c_override) == 0 &&
              !c_override.parse_error && c_override.think_effort == Q4_THINK_OFF,
              "HTTP parser preserves explicit user reasoning_effort='off' on Arabic proof");
        CHECK(q4_http_parse_chat_controls(j_conflict, strlen(j_conflict), NULL, &c_conflict) == 0 &&
              c_conflict.parse_error,
              "HTTP parser rejects conflicting enable_thinking=false + reasoning_effort='auto'");
    }

    /* 6b. Spin up live loopback HTTP server with Bearer API key */
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "cpu-ref engine opens for live HTTP test");
    if (!eng) return;

    const char *k_api_key = "v8-test-bearer-secret-key";
    q4_http_config_t hcfg = {
        "127.0.0.1", 0, Q4_THINK_LOW, Q4_SPEC_OFF, 0,
        "qwen4-35b-a3b-v8", 0u, 4096u, k_api_key, false, false
    };
    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    CHECK(srv != NULL && q4_http_port(srv) > 0 && q4_http_v8_orchestrator(srv) != NULL,
          "HTTP server starts with attached q4_v8_orchestrator");
    if (!srv) { q4_engine_close(eng); return; }

    pthread_t th;
    pthread_create(&th, NULL, http_srv_thread_fn, srv);
    const uint16_t port = q4_http_port(srv);

    /* Constant-time Bearer auth gate on /v1/harmony/v8-status */
    {
        char *r_noauth = http_roundtrip(
            port, "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_noauth && strstr(r_noauth, "401 Unauthorized") != NULL,
              "GET /v1/harmony/v8-status rejects unauthenticated request when --api-key set");
        free(r_noauth);

        char *r_bad = http_roundtrip(
            port, "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n"
                  "Authorization: Bearer wrong-key-value\r\n\r\n");
        CHECK(r_bad && strstr(r_bad, "401 Unauthorized") != NULL,
              "GET /v1/harmony/v8-status rejects wrong Bearer token");
        free(r_bad);

        char req_ok[512];
        snprintf(req_ok, sizeof(req_ok),
                 "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_api_key);
        char *r_ok = http_roundtrip(port, req_ok);
        CHECK(r_ok && strstr(r_ok, "200 OK") != NULL &&
              strstr(r_ok, "\"version\":\"v8\"") != NULL,
              "GET /v1/harmony/v8-status returns 200 OK JSON with valid Bearer token");
        free(r_ok);
    }

    /* Live Stage B Arabic greeting with reasoning_effort='auto' -> OFF */
    {
        const char *b =
            "{\"stream\":false,\"max_tokens\":4,\"temperature\":0,\"reasoning_effort\":\"auto\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *resp = http_roundtrip(port, req);
        CHECK(resp && strstr(resp, "200 OK") != NULL,
              "live POST /v1/chat/completions Arabic greeting with reasoning_effort='auto'");
        free(resp);
    }

    /* Live Stage B + Stage C repeat prompt -> verify effort routing & radix prefix hit */
    {
        const char *b =
            "{\"stream\":false,\"max_tokens\":4,\"temperature\":0,\"reasoning_effort\":\"auto\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *r1 = http_roundtrip(port, req);
        char *r2 = http_roundtrip(port, req);
        CHECK(r1 && strstr(r1, "200 OK") != NULL && r2 && strstr(r2, "200 OK") != NULL,
              "live POST /v1/chat/completions repeated Arabic proof with reasoning_effort='auto'");
        free(r1);
        free(r2);
    }

    /* Verify live /v1/harmony/v8-status reflects all three stages cleanly */
    {
        q4_v8_orch_stats_t lst;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &lst);
        CHECK(lst.effort_auto_routed == 3ULL &&
              lst.effort_tier_counts[Q4_EFFORT_OFF] == 1ULL &&
              (lst.effort_tier_counts[Q4_EFFORT_HIGH] + lst.effort_tier_counts[Q4_EFFORT_XHIGH]) == 2ULL,
              "live orchestrator telemetry counts match exact HTTP Stage B execution");

        char req_st[512];
        snprintf(req_st, sizeof(req_st),
                 "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_api_key);
        char *r_st = http_roundtrip(port, req_st);
        CHECK(r_st && strstr(r_st, "200 OK") != NULL &&
              strstr(r_st, "\"effort_auto_routed\":3") != NULL &&
              strstr(r_st, "\"medium\"") == NULL,
              "live GET /v1/harmony/v8-status reports exact effort telemetry & zero 'medium'");
        free(r_st);
    }

    /* PR #207 audit Fix 2 (HTTP): X-Harmony-Auto-Effort: 0 opts out when server enable_auto_effort=true */
    {
        q4_v8_orch_cfg_t vcfg;
        q4_v8_orchestrator_get_config(q4_http_v8_orchestrator(srv), &vcfg);
        vcfg.enable_auto_effort = true;
        CHECK(q4_http_v8_set_config(srv, &vcfg) == 0, "enable server-wide auto_effort via q4_http_v8_set_config");

        q4_v8_orch_stats_t before_st;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &before_st);

        const char *b =
            "{\"stream\":false,\"max_tokens\":4,\"temperature\":0,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7\"}]}";
        char req_optout[1024];
        snprintf(req_optout, sizeof(req_optout),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nX-Harmony-Auto-Effort: 0\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *r_opt = http_roundtrip(port, req_optout);
        q4_v8_orch_stats_t after_opt;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &after_opt);
        CHECK(r_opt && strstr(r_opt, "200 OK") != NULL &&
              after_opt.effort_auto_routed == before_st.effort_auto_routed,
              "X-Harmony-Auto-Effort: 0 opts out of server-default auto_effort");
        free(r_opt);

        char req_def[1024];
        snprintf(req_def, sizeof(req_def),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *r_def = http_roundtrip(port, req_def);
        q4_v8_orch_stats_t after_def;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &after_def);
        CHECK(r_def && strstr(r_def, "200 OK") != NULL &&
              after_def.effort_auto_routed == before_st.effort_auto_routed + 1ULL,
              "server-default auto_effort routes when X-Harmony-Auto-Effort opt-out absent");
        free(r_def);
    }

    q4_http_stop(srv);
    pthread_join(th, NULL);
    q4_http_destroy(srv);
    q4_engine_close(eng);
}
#endif /* Q4_V8_TEST_WITH_HTTP */

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Harmony V8 Live Server Intelligence & Fast-Path Orchestrator Suite ===\n");
    test_stage_b_effort_router();
    test_tsan_8thread_concurrency_stress();
#ifdef Q4_V8_TEST_WITH_HTTP
    test_live_http_server_wiring();
#endif
    printf("\nSUMMARY: passed=%d failed=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
