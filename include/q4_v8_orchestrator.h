/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_v8_orchestrator.h - Harmony V8 Live Server Effort-Routing Orchestrator
 *
 * Provides the thread-safe, zero-intelligence-loss C11 server orchestrator for:
 *
 *   Automatic `reasoning_effort: "auto"` Bilingual Router (#190):
 *     3.1 us EN + Arabic fail-upward complexity classifier mapping cleanly onto
 *     Qwen4's four native effort tiers ("off", "low", "high", "xhigh" — NEVER
 *     "medium"). Explicit user overrides ALWAYS win. Live counters exported via
 *     `GET /v1/harmony/v8-status`.
 */
#ifndef Q4_V8_ORCHESTRATOR_H
#define Q4_V8_ORCHESTRATOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_effort_router.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Configuration & Opaque Orchestrator Handle
 * ========================================================================= */

typedef struct q4_v8_orch_cfg {
    bool                   enable_auto_effort; /* Default false (always active for "auto" or header) */
    q4_effort_router_cfg_t effort_cfg;         /* Default strict fail-upward EN+AR config */
} q4_v8_orch_cfg_t;

typedef struct q4_v8_orchestrator q4_v8_orchestrator_t;

/* Initialize safe fail-closed / fail-upward defaults. */
void q4_v8_orch_cfg_default(q4_v8_orch_cfg_t *cfg);

/* Apply optional runtime environment toggles:
 *   HARMONY_V8_AUTO_EFFORT=1|true|on|0|false|off */
void q4_v8_orch_cfg_apply_env(q4_v8_orch_cfg_t *cfg);

/* Create / destroy / reconfigure a thread-safe V8 server orchestrator. */
q4_v8_orchestrator_t *q4_v8_orchestrator_create(const q4_v8_orch_cfg_t *cfg);
void                  q4_v8_orchestrator_destroy(q4_v8_orchestrator_t *orch);
int                   q4_v8_orchestrator_set_config(q4_v8_orchestrator_t *orch,
                                                    const q4_v8_orch_cfg_t *cfg);
void                  q4_v8_orchestrator_get_config(const q4_v8_orchestrator_t *orch,
                                                    q4_v8_orch_cfg_t *out_cfg);

/* Reset transient session state (preserves cumulative telemetry). */
void                  q4_v8_orchestrator_reset_session(q4_v8_orchestrator_t *orch);

/* =========================================================================
 * 2. Automatic `reasoning_effort: "auto"` Bilingual Router (#190)
 * ========================================================================= */

typedef struct q4_v8_effort_req {
    const char      *user_prompt;
    size_t           user_prompt_len;
    uint32_t         n_tools;
    uint32_t         n_images;
    uint32_t         n_videos;
    uint32_t         context_tokens;
    uint32_t         turn_index;
    bool             has_system_code_or_math;
    bool             is_agent_loop_step;
    bool             has_explicit_override;    /* Explicit user tier ALWAYS wins */
    q4_effort_tier_t explicit_effort;          /* Used when has_explicit_override or auto inactive */
    bool             require_thinking_enabled; /* True when enable_thinking=true + effort="auto" */
    bool             auto_requested;           /* True on "reasoning_effort":"auto" or opt-in header */
    bool             force_disable_auto;       /* True on per-request opt-out (e.g. X-Harmony-Auto-Effort: 0) */
} q4_v8_effort_req_t;

typedef struct q4_v8_effort_decision {
    q4_effort_tier_t     tier;            /* Guaranteed OFF|LOW|HIGH|XHIGH (NEVER "medium") */
    const char          *tier_str;        /* Guaranteed "off"|"low"|"high"|"xhigh" */
    bool                 was_auto_routed; /* True iff #190 router selected the tier */
    bool                 failed_upward;
    uint64_t             elapsed_ns;
    q4_effort_decision_t router_detail;
} q4_v8_effort_decision_t;

/* Thread-safe effort routing with strict fail-upward invariant & explicit override preservation.
 * Returns 0 on success, -1 only if `out` is NULL. */
int q4_v8_orchestrator_route_effort(q4_v8_orchestrator_t *orch,
                                    const q4_v8_effort_req_t *req,
                                    q4_v8_effort_decision_t *out);

/* Stateless helper (no telemetry mutation) for request control parsing tests. */
int q4_v8_route_effort_stateless(const q4_effort_router_cfg_t *cfg_opt,
                                 const q4_v8_effort_req_t *req,
                                 q4_v8_effort_decision_t *out);

/* =========================================================================
 * 3. Thread-Safe Telemetry & `GET /v1/harmony/v8-status` JSON Serializer
 * ========================================================================= */

typedef struct q4_v8_orch_stats {
    /* Active configuration flags */
    bool     auto_effort_enabled;
    bool     strict_fail_upward;

    /* Bilingual reasoning_effort router telemetry */
    uint64_t effort_auto_routed;
    uint64_t effort_explicit_overrides;
    uint64_t effort_tier_counts[4]; /* [0]=off, [1]=low, [2]=high, [3]=xhigh */
    uint64_t effort_failed_upward;
    uint64_t effort_arabic_queries;
    uint64_t effort_bilingual_queries;
    uint64_t effort_total_ns;
    uint64_t effort_max_ns;
    uint64_t effort_est_think_routed;
    uint64_t effort_est_think_always_high;
} q4_v8_orch_stats_t;

void q4_v8_orchestrator_get_stats(const q4_v8_orchestrator_t *orch,
                                  q4_v8_orch_stats_t *out);

/* Serialize full `/v1/harmony/v8-status` JSON document (handles `orch == NULL` safely).
 * Returns bytes written (excluding NUL), or -1 on error / insufficient buffer. */
int  q4_v8_orchestrator_format_status_json(const q4_v8_orchestrator_t *orch,
                                           char *out,
                                           size_t out_cap);

/* =========================================================================
 * 4. HTTP Server Integration Accessors (implemented in src/http_server.c)
 * ========================================================================= */

struct q4_http_server;
q4_v8_orchestrator_t *q4_http_v8_orchestrator(struct q4_http_server *srv);
int                   q4_http_v8_set_config(struct q4_http_server *srv,
                                            const q4_v8_orch_cfg_t *cfg);

#ifdef __cplusplus
}
#endif

#endif /* Q4_V8_ORCHESTRATOR_H */
