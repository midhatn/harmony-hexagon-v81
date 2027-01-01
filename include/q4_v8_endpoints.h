/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_v8_endpoints.h - Harmony V8 Live Core Engine HTTP Endpoints
 *
 * Wires Harmony's pure-C11 Quran endpoints cleanly into `q4-npu --serve`
 * with zero overhead when unconfigured and strict fail-closed validation:
 *
 *   1. Quran Tajweed & Waqf Annotator (#201, q4_quran_tajweed):
 *        - POST /v1/harmony/quran/tajweed
 *        - Runs deterministic Uthmani Hafs 'an 'Asim analysis + bounded
 *          <quran_tajweed_analysis> context block formatting (0 NFC collapse).
 *
 *   2. Canonical Offline Quran Verifier & Lookup (q4_quran_verify):
 *        - POST     /v1/harmony/quran/verify
 *        - GET/POST /v1/harmony/quran/lookup
 *
 *   3. Extended GET /v1/harmony/v8-status telemetry:
 *        - Adds tajweed_ready, quran_db_ready, tajweed_requests,
 *          quran_verify_requests, and quran_lookup_requests onto V8 status JSON.
 */
#ifndef Q4_V8_ENDPOINTS_H
#define Q4_V8_ENDPOINTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Constants & Configuration
 * ========================================================================= */

#define Q4_V8_EP_DEFAULT_TAJWEED_MAX_BYTES 4096u
#define Q4_V8_EP_MIN_TAJWEED_MAX_BYTES     192u
#define Q4_V8_EP_MAX_TAJWEED_MAX_BYTES     65536u
#define Q4_V8_EP_PATH_MAX                  1024u

typedef struct q4_v8_ep_cfg {
    uint32_t reserved; /* Reserved for future endpoint configuration */
} q4_v8_ep_cfg_t;

typedef struct q4_v8_endpoints q4_v8_endpoints_t;

/* Initialize safe defaults. */
void q4_v8_ep_cfg_default(q4_v8_ep_cfg_t *cfg);

/* Apply optional runtime environment variables (reserved no-op; Quran DB env is
 * applied via q4_v8_endpoints_apply_quran_env()). */
void q4_v8_ep_cfg_apply_env(q4_v8_ep_cfg_t *cfg);

/* Create / destroy / reconfigure a thread-safe V8 endpoint controller. */
q4_v8_endpoints_t *q4_v8_endpoints_create(const q4_v8_ep_cfg_t *cfg);
void               q4_v8_endpoints_destroy(q4_v8_endpoints_t *ep);
int                q4_v8_endpoints_set_config(q4_v8_endpoints_t *ep,
                                              const q4_v8_ep_cfg_t *cfg);
void               q4_v8_endpoints_get_config(const q4_v8_endpoints_t *ep,
                                              q4_v8_ep_cfg_t *out_cfg,
                                              char *path_buf,
                                              size_t path_cap);

/* =========================================================================
 * 2. HTTP JSON Endpoint Handlers (RFC 8259 + RFC 3629 UTF-8 Safe)
 * ========================================================================= */

typedef struct q4_v8_ep_resp {
    int         http_status; /* HTTP status code (200, 400, 404, 413, 500, 503) */
    const char *status_text; /* Static HTTP reason phrase ("OK", "Bad Request", ...) */
    char       *body;        /* Heap-allocated NUL-terminated JSON payload */
    size_t      body_len;    /* Byte length excluding NUL */
} q4_v8_ep_resp_t;

/* Scrubs & frees heap response body cleanly. Safe on zeroed or already-freed structs. */
void q4_v8_ep_resp_free(q4_v8_ep_resp_t *resp);

/* POST /v1/harmony/quran/tajweed
 * Input JSON: {"text": "<uthmani utf8>", "max_bytes": 4096}
 * Output JSON: words, waqf, rules, context_block (<quran_tajweed_analysis>). */
int q4_v8_ep_handle_quran_tajweed(q4_v8_endpoints_t *ep,
                                  const char *req_body,
                                  size_t req_len,
                                  q4_v8_ep_resp_t *out);

/* =========================================================================
 * 3. Telemetry & Extended `/v1/harmony/v8-status` Merger
 * ========================================================================= */

typedef struct q4_v8_ep_stats {
    bool     tajweed_ready;
    uint64_t tajweed_requests;
    uint64_t tajweed_words_analyzed;
    uint64_t tajweed_rules_found;
} q4_v8_ep_stats_t;

void q4_v8_endpoints_get_stats(q4_v8_endpoints_t *ep, q4_v8_ep_stats_t *out);

/* Merges V8 endpoint fields (`tajweed_ready`, `quran_db_ready`, etc.) cleanly
 * into the base JSON returned by q4_v8_orchestrator_format_status_json().
 * Returns bytes written (excluding NUL), or -1 on error / insufficient capacity. */
int q4_v8_endpoints_merge_status_json(q4_v8_endpoints_t *ep,
                                      const char *base_status_json,
                                      char *out,
                                      size_t out_cap);

/* =========================================================================
 * 4. HTTP Server Integration Accessors (implemented in src/http_server.c)
 * ========================================================================= */

struct q4_http_server;
q4_v8_endpoints_t *q4_http_v8_endpoints(struct q4_http_server *srv);
int                q4_http_v8_endpoints_init(struct q4_http_server *srv,
                                             const q4_v8_ep_cfg_t *cfg);

#ifdef __cplusplus
}
#endif

#endif /* Q4_V8_ENDPOINTS_H */
