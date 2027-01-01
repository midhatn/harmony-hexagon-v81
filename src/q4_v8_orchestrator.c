/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_v8_orchestrator.c - Harmony V8 Live Server Effort-Routing Orchestrator
 *
 * Thread-safe bilingual `reasoning_effort` router (#190) & `/v1/harmony/v8-status`
 * telemetry serializer.
 *
 * Locking & concurrency discipline (TSan-clean):
 *   - `cfg_rwlock` is a tiny leaf rwlock guarding config snapshots/updates ONLY.
 *   - All telemetry counters are lock-free `_Atomic uint64_t` (relaxed/acq_rel).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#include "q4_v8_orchestrator.h"

#include <ctype.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

static uint64_t q4_v8_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

struct q4_v8_orchestrator {
    pthread_rwlock_t cfg_rwlock;
    q4_v8_orch_cfg_t cfg;

    /* Lock-free telemetry */
    _Atomic uint64_t effort_auto_routed;
    _Atomic uint64_t effort_explicit_overrides;
    _Atomic uint64_t effort_tier_counts[4];
    _Atomic uint64_t effort_failed_upward;
    _Atomic uint64_t effort_arabic_queries;
    _Atomic uint64_t effort_bilingual_queries;
    _Atomic uint64_t effort_total_ns;
    _Atomic uint64_t effort_max_ns;
    _Atomic uint64_t effort_est_think_routed;
    _Atomic uint64_t effort_est_think_always_high;
};

static void v8_atomic_max_u64(_Atomic uint64_t *dst, uint64_t val) {
    uint64_t cur = atomic_load_explicit(dst, memory_order_relaxed);
    while (val > cur &&
           !atomic_compare_exchange_weak_explicit(dst, &cur, val,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed)) {
    }
}

static bool v8_parse_env_bool(const char *val, bool *out) {
    if (!val || !val[0] || !out) return false;
    if (strcmp(val, "1") == 0 || strcasecmp(val, "true") == 0 ||
        strcasecmp(val, "on") == 0 || strcasecmp(val, "yes") == 0) {
        *out = true;
        return true;
    }
    if (strcmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
        strcasecmp(val, "off") == 0 || strcasecmp(val, "no") == 0) {
        *out = false;
        return true;
    }
    return false;
}

static q4_effort_tier_t v8_sanitize_tier(q4_effort_tier_t t) {
    switch (t) {
        case Q4_EFFORT_OFF:
        case Q4_EFFORT_LOW:
        case Q4_EFFORT_HIGH:
        case Q4_EFFORT_XHIGH:
            return t;
        default:
            /* Fail-upward invariant: invalid enum -> HIGH (NEVER "medium") */
            return Q4_EFFORT_HIGH;
    }
}

/* =========================================================================
 * 1. Lifecycle & Configuration
 * ========================================================================= */

void q4_v8_orch_cfg_default(q4_v8_orch_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enable_auto_effort = false; /* Always honored on "reasoning_effort":"auto" */
    q4_effort_router_cfg_default(&cfg->effort_cfg);
}

void q4_v8_orch_cfg_apply_env(q4_v8_orch_cfg_t *cfg) {
    if (!cfg) return;
    bool v = false;
    const char *env_ae = getenv("HARMONY_V8_AUTO_EFFORT");
    if (v8_parse_env_bool(env_ae, &v)) {
        cfg->enable_auto_effort = v;
    }
}

static void v8_sanitize_cfg(q4_v8_orch_cfg_t *cfg) {
    cfg->effort_cfg.min_tier       = v8_sanitize_tier(cfg->effort_cfg.min_tier);
    cfg->effort_cfg.max_tier       = v8_sanitize_tier(cfg->effort_cfg.max_tier);
    cfg->effort_cfg.ambiguity_tier = v8_sanitize_tier(cfg->effort_cfg.ambiguity_tier);
    if (cfg->effort_cfg.strict_fail_upward && cfg->effort_cfg.ambiguity_tier < Q4_EFFORT_HIGH) {
        cfg->effort_cfg.ambiguity_tier = Q4_EFFORT_HIGH;
    }
    if (cfg->effort_cfg.min_tier > cfg->effort_cfg.max_tier) {
        cfg->effort_cfg.min_tier = cfg->effort_cfg.max_tier;
    }
}

q4_v8_orchestrator_t *q4_v8_orchestrator_create(const q4_v8_orch_cfg_t *cfg) {
    q4_v8_orchestrator_t *orch = (q4_v8_orchestrator_t *)calloc(1u, sizeof(*orch));
    if (!orch) return NULL;

    if (cfg) {
        orch->cfg = *cfg;
    } else {
        q4_v8_orch_cfg_default(&orch->cfg);
    }
    v8_sanitize_cfg(&orch->cfg);

    if (pthread_rwlock_init(&orch->cfg_rwlock, NULL) != 0) {
        free(orch);
        return NULL;
    }

    for (int i = 0; i < 4; i++) {
        atomic_init(&orch->effort_tier_counts[i], 0ULL);
    }
    atomic_init(&orch->effort_auto_routed, 0ULL);
    atomic_init(&orch->effort_explicit_overrides, 0ULL);
    atomic_init(&orch->effort_failed_upward, 0ULL);
    atomic_init(&orch->effort_arabic_queries, 0ULL);
    atomic_init(&orch->effort_bilingual_queries, 0ULL);
    atomic_init(&orch->effort_total_ns, 0ULL);
    atomic_init(&orch->effort_max_ns, 0ULL);
    atomic_init(&orch->effort_est_think_routed, 0ULL);
    atomic_init(&orch->effort_est_think_always_high, 0ULL);

    return orch;
}

void q4_v8_orchestrator_destroy(q4_v8_orchestrator_t *orch) {
    if (!orch) return;
    pthread_rwlock_destroy(&orch->cfg_rwlock);
    free(orch);
}

int q4_v8_orchestrator_set_config(q4_v8_orchestrator_t *orch,
                                  const q4_v8_orch_cfg_t *cfg) {
    if (!orch || !cfg) return -1;
    q4_v8_orch_cfg_t next = *cfg;
    v8_sanitize_cfg(&next);
    pthread_rwlock_wrlock(&orch->cfg_rwlock);
    orch->cfg = next;
    pthread_rwlock_unlock(&orch->cfg_rwlock);
    return 0;
}

void q4_v8_orchestrator_get_config(const q4_v8_orchestrator_t *orch,
                                   q4_v8_orch_cfg_t *out_cfg) {
    if (!out_cfg) return;
    if (!orch) {
        q4_v8_orch_cfg_default(out_cfg);
        return;
    }
    q4_v8_orchestrator_t *m = (q4_v8_orchestrator_t *)orch;
    pthread_rwlock_rdlock(&m->cfg_rwlock);
    *out_cfg = m->cfg;
    pthread_rwlock_unlock(&m->cfg_rwlock);
}

void q4_v8_orchestrator_reset_session(q4_v8_orchestrator_t *orch) {
    (void)orch;
}

/* =========================================================================
 * 2. Automatic `reasoning_effort: "auto"` Bilingual Router (#190)
 * ========================================================================= */

static int v8_route_effort_core(const q4_effort_router_cfg_t *ecfg,
                                bool server_auto_default,
                                const q4_v8_effort_req_t *req,
                                q4_v8_effort_decision_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->tier     = Q4_EFFORT_HIGH;
    out->tier_str = q4_effort_tier_to_str(Q4_EFFORT_HIGH);

    if (!req) {
        out->failed_upward = true;
        return 0;
    }

    /* 1. Explicit user override ALWAYS wins (never downgraded, never "medium"). */
    if (req->has_explicit_override) {
        q4_effort_tier_t t = v8_sanitize_tier(req->explicit_effort);
        out->tier                              = t;
        out->tier_str                          = q4_effort_tier_to_str(t);
        out->was_auto_routed                   = false;
        out->failed_upward                     = false;
        out->router_detail.tier                = t;
        out->router_detail.tier_str            = out->tier_str;
        out->router_detail.reason              = Q4_EFFORT_REASON_EXPLICIT_OVERRIDE;
        out->router_detail.est_think_tokens    = q4_effort_est_think_tokens(t);
        out->router_detail.est_speedup_vs_high = q4_effort_est_speedup_vs_high(t);
        return 0;
    }

    /* 2. If auto-routing is disabled or inactive for this request, preserve default tier. */
    const bool auto_active = !req->force_disable_auto && (req->auto_requested || server_auto_default);
    if (!auto_active) {
        q4_effort_tier_t t = v8_sanitize_tier(req->explicit_effort);
        out->tier                              = t;
        out->tier_str                          = q4_effort_tier_to_str(t);
        out->was_auto_routed                   = false;
        out->failed_upward                     = false;
        out->router_detail.tier                = t;
        out->router_detail.tier_str            = out->tier_str;
        out->router_detail.est_think_tokens    = q4_effort_est_think_tokens(t);
        out->router_detail.est_speedup_vs_high = q4_effort_est_speedup_vs_high(t);
        return 0;
    }

    /* 3. Invoke #190 bilingual fail-upward EN+AR router. */
    q4_effort_query_t q;
    q4_effort_query_init(&q, req->user_prompt, req->user_prompt_len);
    q.n_tools_available       = req->n_tools;
    q.n_images                = req->n_images + req->n_videos;
    q.context_tokens          = req->context_tokens;
    q.turn_index              = req->turn_index;
    q.has_system_code_or_math = req->has_system_code_or_math;
    q.is_agent_loop_step      = req->is_agent_loop_step;
    q.has_explicit_override   = false;

    const uint64_t t0 = q4_v8_now_ns();
    q4_effort_decision_t dec;
    int rc = q4_effort_route(ecfg, &q, &dec);
    const uint64_t elapsed_ns = q4_v8_now_ns() - t0;

    if (rc != 0) {
        out->tier          = Q4_EFFORT_HIGH;
        out->tier_str      = q4_effort_tier_to_str(Q4_EFFORT_HIGH);
        out->failed_upward = true;
        out->elapsed_ns    = elapsed_ns;
        return 0;
    }

    q4_effort_tier_t chosen = v8_sanitize_tier(dec.tier);
    if (req->require_thinking_enabled && chosen == Q4_EFFORT_OFF) {
        chosen                  = Q4_EFFORT_LOW;
        dec.tier                = Q4_EFFORT_LOW;
        dec.tier_str            = q4_effort_tier_to_str(Q4_EFFORT_LOW);
        dec.failed_upward       = true;
        dec.est_think_tokens    = q4_effort_est_think_tokens(Q4_EFFORT_LOW);
        dec.est_speedup_vs_high = q4_effort_est_speedup_vs_high(Q4_EFFORT_LOW);
    }

    out->tier            = chosen;
    out->tier_str        = q4_effort_tier_to_str(chosen); /* Guaranteed off|low|high|xhigh */
    out->was_auto_routed = true;
    out->failed_upward   = dec.failed_upward;
    out->elapsed_ns      = elapsed_ns;
    out->router_detail   = dec;
    return 0;
}

int q4_v8_route_effort_stateless(const q4_effort_router_cfg_t *cfg_opt,
                                 const q4_v8_effort_req_t *req,
                                 q4_v8_effort_decision_t *out) {
    q4_effort_router_cfg_t def_cfg;
    if (!cfg_opt) {
        q4_effort_router_cfg_default(&def_cfg);
        cfg_opt = &def_cfg;
    }
    return v8_route_effort_core(cfg_opt, false, req, out);
}

int q4_v8_orchestrator_route_effort(q4_v8_orchestrator_t *orch,
                                    const q4_v8_effort_req_t *req,
                                    q4_v8_effort_decision_t *out) {
    if (!out) return -1;

    q4_effort_router_cfg_t ecfg;
    bool auto_def = false;
    if (orch) {
        pthread_rwlock_rdlock(&orch->cfg_rwlock);
        ecfg     = orch->cfg.effort_cfg;
        auto_def = orch->cfg.enable_auto_effort;
        pthread_rwlock_unlock(&orch->cfg_rwlock);
    } else {
        q4_effort_router_cfg_default(&ecfg);
    }

    int rc = v8_route_effort_core(&ecfg, auto_def, req, out);
    if (rc != 0 || !orch) return rc;

    const int ti = (int)v8_sanitize_tier(out->tier);
    if (req && req->has_explicit_override) {
        atomic_fetch_add_explicit(&orch->effort_explicit_overrides, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&orch->effort_tier_counts[ti], 1ULL, memory_order_relaxed);
    } else if (out->was_auto_routed) {
        atomic_fetch_add_explicit(&orch->effort_auto_routed, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&orch->effort_tier_counts[ti], 1ULL, memory_order_relaxed);
        if (out->failed_upward) {
            atomic_fetch_add_explicit(&orch->effort_failed_upward, 1ULL, memory_order_relaxed);
        }
        if (out->router_detail.is_arabic) {
            atomic_fetch_add_explicit(&orch->effort_arabic_queries, 1ULL, memory_order_relaxed);
        }
        if (out->router_detail.is_bilingual) {
            atomic_fetch_add_explicit(&orch->effort_bilingual_queries, 1ULL, memory_order_relaxed);
        }
        atomic_fetch_add_explicit(&orch->effort_total_ns, out->elapsed_ns, memory_order_relaxed);
        v8_atomic_max_u64(&orch->effort_max_ns, out->elapsed_ns);
        atomic_fetch_add_explicit(&orch->effort_est_think_routed,
                                  (uint64_t)out->router_detail.est_think_tokens,
                                  memory_order_relaxed);
        atomic_fetch_add_explicit(&orch->effort_est_think_always_high,
                                  (uint64_t)Q4_EFFORT_EST_THINK_HIGH,
                                  memory_order_relaxed);
    }
    return 0;
}

/* =========================================================================
 * 3. Thread-Safe Telemetry & `GET /v1/harmony/v8-status` JSON Serializer
 * ========================================================================= */

void q4_v8_orchestrator_get_stats(const q4_v8_orchestrator_t *orch,
                                  q4_v8_orch_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!orch) {
        out->strict_fail_upward = true;
        return;
    }

    q4_v8_orchestrator_t *m = (q4_v8_orchestrator_t *)orch;
    pthread_rwlock_rdlock(&m->cfg_rwlock);
    out->auto_effort_enabled = m->cfg.enable_auto_effort;
    out->strict_fail_upward  = m->cfg.effort_cfg.strict_fail_upward;
    pthread_rwlock_unlock(&m->cfg_rwlock);

    for (int i = 0; i < 4; i++) {
        out->effort_tier_counts[i] = atomic_load_explicit(&orch->effort_tier_counts[i], memory_order_relaxed);
    }
    out->effort_auto_routed           = atomic_load_explicit(&orch->effort_auto_routed, memory_order_relaxed);
    out->effort_explicit_overrides    = atomic_load_explicit(&orch->effort_explicit_overrides, memory_order_relaxed);
    out->effort_failed_upward         = atomic_load_explicit(&orch->effort_failed_upward, memory_order_relaxed);
    out->effort_arabic_queries        = atomic_load_explicit(&orch->effort_arabic_queries, memory_order_relaxed);
    out->effort_bilingual_queries     = atomic_load_explicit(&orch->effort_bilingual_queries, memory_order_relaxed);
    out->effort_total_ns              = atomic_load_explicit(&orch->effort_total_ns, memory_order_relaxed);
    out->effort_max_ns                = atomic_load_explicit(&orch->effort_max_ns, memory_order_relaxed);
    out->effort_est_think_routed      = atomic_load_explicit(&orch->effort_est_think_routed, memory_order_relaxed);
    out->effort_est_think_always_high = atomic_load_explicit(&orch->effort_est_think_always_high, memory_order_relaxed);
}

int q4_v8_orchestrator_format_status_json(const q4_v8_orchestrator_t *orch,
                                          char *out,
                                          size_t out_cap) {
    if (!out || out_cap < 128u) return -1;
    q4_v8_orch_stats_t st;
    q4_v8_orchestrator_get_stats(orch, &st);

    const double effort_avg_us = (st.effort_auto_routed > 0ULL)
        ? ((double)st.effort_total_ns * 1e-3 / (double)st.effort_auto_routed) : 0.0;
    const double effort_max_us = (double)st.effort_max_ns * 1e-3;

    double think_red_pct = 0.0;
    if (st.effort_est_think_always_high > 0ULL &&
        st.effort_est_think_always_high >= st.effort_est_think_routed) {
        think_red_pct = 100.0 *
            (double)(st.effort_est_think_always_high - st.effort_est_think_routed) /
            (double)st.effort_est_think_always_high;
    }

    int n = snprintf(
        out, out_cap,
        "{\"status\":\"ok\",\"version\":\"v8\","
        "\"config\":{\"auto_effort_enabled\":%s,\"strict_fail_upward\":%s},"
        "\"effort_auto_routed\":%llu,\"effort_explicit_overrides\":%llu,"
        "\"effort_tier_counts\":[%llu,%llu,%llu,%llu],"
        "\"effort_tiers\":{\"off\":%llu,\"low\":%llu,\"high\":%llu,\"xhigh\":%llu},"
        "\"effort_failed_upward\":%llu,\"effort_arabic_queries\":%llu,"
        "\"effort_bilingual_queries\":%llu,\"effort_avg_us\":%.2f,\"effort_max_us\":%.2f,"
        "\"effort_think_reduction_pct\":%.2f}",
        st.auto_effort_enabled ? "true" : "false",
        st.strict_fail_upward ? "true" : "false",
        (unsigned long long)st.effort_auto_routed,
        (unsigned long long)st.effort_explicit_overrides,
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_OFF],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_LOW],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_HIGH],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_XHIGH],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_OFF],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_LOW],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_HIGH],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_XHIGH],
        (unsigned long long)st.effort_failed_upward,
        (unsigned long long)st.effort_arabic_queries,
        (unsigned long long)st.effort_bilingual_queries,
        effort_avg_us, effort_max_us, think_red_pct);

    if (n <= 0 || (size_t)n >= out_cap) return -1;
    return n;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
