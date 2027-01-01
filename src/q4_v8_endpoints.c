/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_v8_endpoints.c - Harmony V8 Live Core Engine Endpoints & Chat Hooks
 *
 * Connects Harmony's clean-room C11 Quran engines into the HTTP server:
 *   - #201 q4_quran_tajweed (POST /v1/harmony/quran/tajweed)
 *   - q4_quran_verify       (POST /v1/harmony/quran/verify, GET/POST /v1/harmony/quran/lookup)
 *
 * Locking & concurrency discipline (TSan-clean):
 *   - `quran_rwlock` is a single leaf rwlock guarding canonical Quran DB lifecycle.
 *   - All telemetry counters are lock-free C11 `_Atomic` values.
 *   - Zero external dependencies beyond libc + pthread; zero ARM64 base-C ISA leaks.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#include "q4_v8_endpoints.h"
#include "q4_quran_tajweed.h"
#include "q4_quran_verify.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* =========================================================================
 * 0. Internal Constants, Secure Zero & Growable String Buffer
 * ========================================================================= */

#define EP_MAX_JSON_RESP_BYTES      (8u * 1024u * 1024u)
#define EP_MAX_REQ_JSON_DEPTH       64

static void ep_secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0u) return;
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t i = 0u; i < len; i++) p[i] = 0u;
}

typedef struct ep_sbuf {
    char  *data;
    size_t len;
    size_t cap;
    bool   oom;
} ep_sbuf_t;

static void ep_sbuf_free(ep_sbuf_t *b) {
    if (!b) return;
    if (b->data) {
        ep_secure_zero(b->data, b->len);
        free(b->data);
    }
    b->data = NULL;
    b->len  = 0u;
    b->cap  = 0u;
    b->oom  = false;
}

static bool ep_sbuf_reserve_cap(ep_sbuf_t *b, size_t extra, size_t max_cap, bool *out_too_large) {
    if (!b || b->oom) return false;
    if (extra > max_cap || b->len > max_cap - extra) {
        if (out_too_large) *out_too_large = true;
        b->oom = true;
        return false;
    }
    size_t need = b->len + extra + 1u;
    if (need <= b->cap) return true;
    size_t nc = b->cap ? b->cap : 512u;
    while (nc < need) {
        if (nc > (max_cap + 1u) / 2u) {
            nc = need;
            break;
        }
        nc *= 2u;
    }
    char *nd = (char *)realloc(b->data, nc);
    if (!nd) {
        b->oom = true;
        return false;
    }
    if (b->len == 0u) nd[0] = '\0';
    b->data = nd;
    b->cap  = nc;
    return true;
}

static bool ep_sbuf_reserve(ep_sbuf_t *b, size_t extra) {
    return ep_sbuf_reserve_cap(b, extra, EP_MAX_JSON_RESP_BYTES, NULL);
}

static void ep_sbuf_append_cap(ep_sbuf_t *b, const char *s, size_t n,
                               size_t max_cap, bool *out_too_large) {
    if (!b || b->oom || n == 0u || !s) return;
    if (!ep_sbuf_reserve_cap(b, n, max_cap, out_too_large)) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void ep_sbuf_append(ep_sbuf_t *b, const char *s, size_t n) {
    ep_sbuf_append_cap(b, s, n, EP_MAX_JSON_RESP_BYTES, NULL);
}

static bool ep_key_eq(const char *k, size_t klen, const char *lit) {
    if (!k || !lit) return false;
    const size_t llen = strlen(lit);
    return klen == llen && memcmp(k, lit, llen) == 0;
}

static void ep_sbuf_puts(ep_sbuf_t *b, const char *s) {
    if (s) ep_sbuf_append(b, s, strlen(s));
}

/* Strict RFC 3629 + RFC 8259 UTF-8 JSON string serializer */
static void ep_sbuf_json_utf8(ep_sbuf_t *b, const char *s, size_t n) {
    const uint8_t *u = (const uint8_t *)(s ? s : "");
    ep_sbuf_append(b, "\"", 1u);
    size_t i = 0u;
    while (i < n && !b->oom) {
        const uint8_t c = u[i];
        if (c < 0x80u) {
            switch (c) {
                case '"':  ep_sbuf_append(b, "\\\"", 2u); break;
                case '\\': ep_sbuf_append(b, "\\\\", 2u); break;
                case '\b': ep_sbuf_append(b, "\\b", 2u);  break;
                case '\f': ep_sbuf_append(b, "\\f", 2u);  break;
                case '\n': ep_sbuf_append(b, "\\n", 2u);  break;
                case '\r': ep_sbuf_append(b, "\\r", 2u);  break;
                case '\t': ep_sbuf_append(b, "\\t", 2u);  break;
                default:
                    if (c < 0x20u) {
                        char esc[8];
                        int en = snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                        if (en == 6) ep_sbuf_append(b, esc, 6u);
                    } else {
                        ep_sbuf_append(b, (const char *)&c, 1u);
                    }
                    break;
            }
            i += 1u;
        } else if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1u < n && (u[i + 1u] & 0xC0u) == 0x80u) {
                ep_sbuf_append(b, (const char *)(u + i), 2u);
                i += 2u;
            } else {
                ep_sbuf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 2u < n &&
                (u[i + 1u] & 0xC0u) == 0x80u && (u[i + 2u] & 0xC0u) == 0x80u &&
                !(c == 0xE0u && u[i + 1u] < 0xA0u) &&
                !(c == 0xEDu && u[i + 1u] >= 0xA0u)) {
                ep_sbuf_append(b, (const char *)(u + i), 3u);
                i += 3u;
            } else {
                ep_sbuf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 3u < n &&
                (u[i + 1u] & 0xC0u) == 0x80u && (u[i + 2u] & 0xC0u) == 0x80u &&
                (u[i + 3u] & 0xC0u) == 0x80u &&
                !(c == 0xF0u && u[i + 1u] < 0x90u) &&
                !(c == 0xF4u && u[i + 1u] >= 0x90u)) {
                ep_sbuf_append(b, (const char *)(u + i), 4u);
                i += 4u;
            } else {
                ep_sbuf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else {
            ep_sbuf_append(b, "\\ufffd", 6u);
            i += 1u;
        }
    }
    ep_sbuf_append(b, "\"", 1u);
}

static void ep_sbuf_json_cstr(ep_sbuf_t *b, const char *s) {
    ep_sbuf_json_utf8(b, s ? s : "", s ? strlen(s) : 0u);
}

/* =========================================================================
 * 1. Minimal Strict RFC 8259 JSON Validator & Parser (No NFC Collapse)
 * ========================================================================= */

typedef struct ep_jcur {
    const char *p;
    const char *end;
} ep_jcur_t;

static void ep_jws(ep_jcur_t *c) {
    while (c->p < c->end &&
           (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n')) {
        c->p++;
    }
}

static int ep_hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static bool ep_jparse_u4(ep_jcur_t *c, uint32_t *out) {
    if (c->end - c->p < 4) return false;
    uint32_t v = 0u;
    for (int i = 0; i < 4; i++) {
        int h = ep_hex_val(c->p[i]);
        if (h < 0) return false;
        v = (v << 4u) | (uint32_t)h;
    }
    c->p += 4;
    *out = v;
    return true;
}

static void ep_sbuf_append_utf8_cp_cap(ep_sbuf_t *b, uint32_t cp,
                                       size_t max_cap, bool *out_too_large) {
    if (cp >= 0xD800u && cp <= 0xDFFFu) cp = 0xFFFDu;
    char u[4];
    if (cp < 0x80u) {
        u[0] = (char)cp;
        ep_sbuf_append_cap(b, u, 1u, max_cap, out_too_large);
    } else if (cp < 0x800u) {
        u[0] = (char)(0xC0u | (cp >> 6u));
        u[1] = (char)(0x80u | (cp & 0x3Fu));
        ep_sbuf_append_cap(b, u, 2u, max_cap, out_too_large);
    } else if (cp < 0x10000u) {
        u[0] = (char)(0xE0u | (cp >> 12u));
        u[1] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
        u[2] = (char)(0x80u | (cp & 0x3Fu));
        ep_sbuf_append_cap(b, u, 3u, max_cap, out_too_large);
    } else if (cp <= 0x10FFFFu) {
        u[0] = (char)(0xF0u | (cp >> 18u));
        u[1] = (char)(0x80u | ((cp >> 12u) & 0x3Fu));
        u[2] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
        u[3] = (char)(0x80u | (cp & 0x3Fu));
        ep_sbuf_append_cap(b, u, 4u, max_cap, out_too_large);
    }
}

static bool ep_jvalidate_val(ep_jcur_t *c, int depth) {
    if (depth > EP_MAX_REQ_JSON_DEPTH) return false;
    ep_jws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        c->p++;
        while (c->p < c->end) {
            unsigned char u = (unsigned char)*c->p++;
            if (u == '"') return true;
            if (u < 0x20u) return false;
            if (u == '\\') {
                if (c->p >= c->end) return false;
                char e = *c->p++;
                switch (e) {
                    case '"': case '\\': case '/': case 'b':
                    case 'f': case 'n':  case 'r': case 't':
                        break;
                    case 'u': {
                        uint32_t cp = 0u;
                        if (!ep_jparse_u4(c, &cp) || cp == 0u) return false;
                        break;
                    }
                    default:
                        return false;
                }
            }
        }
        return false;
    }
    if (ch == '{') {
        c->p++;
        ep_jws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return true; }
        for (;;) {
            ep_jws(c);
            if (c->p >= c->end || *c->p != '"') return false;
            if (!ep_jvalidate_val(c, depth + 1)) return false;
            ep_jws(c);
            if (c->p >= c->end || *c->p != ':') return false;
            c->p++;
            if (!ep_jvalidate_val(c, depth + 1)) return false;
            ep_jws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            if (c->p < c->end && *c->p == '}') { c->p++; return true; }
            return false;
        }
    }
    if (ch == '[') {
        c->p++;
        ep_jws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return true; }
        for (;;) {
            if (!ep_jvalidate_val(c, depth + 1)) return false;
            ep_jws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            if (c->p < c->end && *c->p == ']') { c->p++; return true; }
            return false;
        }
    }
    if (ch == 't') {
        if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) { c->p += 4; return true; }
        return false;
    }
    if (ch == 'f') {
        if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; return true; }
        return false;
    }
    if (ch == 'n') {
        if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return true; }
        return false;
    }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        if (ch == '-') {
            c->p++;
            if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
        }
        if (*c->p == '0') {
            c->p++;
        } else {
            if (*c->p < '1' || *c->p > '9') return false;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        }
        if (c->p < c->end && *c->p == '.') {
            c->p++;
            if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        }
        if (c->p < c->end && (*c->p == 'e' || *c->p == 'E')) {
            c->p++;
            if (c->p < c->end && (*c->p == '+' || *c->p == '-')) c->p++;
            if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        }
        return true;
    }
    return false;
}

static bool ep_jvalidate_object(const char *buf, size_t len) {
    if (!buf || len == 0u) return false;
    ep_jcur_t c = { buf, buf + len };
    ep_jws(&c);
    if (c.p >= c.end || *c.p != '{') return false;
    if (!ep_jvalidate_val(&c, 0)) return false;
    ep_jws(&c);
    return (c.p == c.end);
}

static char *ep_jparse_string_cap(ep_jcur_t *c,
                                  size_t *out_len,
                                  size_t max_cap,
                                  bool *out_too_large) {
    if (out_len) *out_len = 0u;
    if (out_too_large) *out_too_large = false;
    ep_jws(c);
    if (c->p >= c->end || *c->p != '"') return NULL;
    c->p++;
    ep_sbuf_t b = {0};
    const size_t init_res = (max_cap < 32u) ? max_cap : 32u;
    if (!ep_sbuf_reserve_cap(&b, init_res, max_cap, out_too_large)) return NULL;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            if (b.oom) { ep_sbuf_free(&b); return NULL; }
            if (out_len) *out_len = b.len;
            return b.data ? b.data : strdup("");
        }
        if (ch == '\\' && c->p < c->end) {
            char e = *c->p++;
            switch (e) {
                case '"':  ep_sbuf_append_cap(&b, "\"", 1u, max_cap, out_too_large); break;
                case '\\': ep_sbuf_append_cap(&b, "\\", 1u, max_cap, out_too_large); break;
                case '/':  ep_sbuf_append_cap(&b, "/",  1u, max_cap, out_too_large); break;
                case 'b':  ep_sbuf_append_cap(&b, "\b", 1u, max_cap, out_too_large); break;
                case 'f':  ep_sbuf_append_cap(&b, "\f", 1u, max_cap, out_too_large); break;
                case 'n':  ep_sbuf_append_cap(&b, "\n", 1u, max_cap, out_too_large); break;
                case 'r':  ep_sbuf_append_cap(&b, "\r", 1u, max_cap, out_too_large); break;
                case 't':  ep_sbuf_append_cap(&b, "\t", 1u, max_cap, out_too_large); break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!ep_jparse_u4(c, &cp) || cp == 0u) { ep_sbuf_free(&b); return NULL; }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (c->end - c->p >= 6 && c->p[0] == '\\' && c->p[1] == 'u') {
                            const char *save_p = c->p;
                            c->p += 2;
                            uint32_t lo = 0u;
                            if (ep_jparse_u4(c, &lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
                            } else {
                                c->p = save_p;
                                cp = 0xFFFDu;
                            }
                        } else {
                            cp = 0xFFFDu;
                        }
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        cp = 0xFFFDu;
                    }
                    ep_sbuf_append_utf8_cp_cap(&b, cp, max_cap, out_too_large);
                    break;
                }
                default:
                    ep_sbuf_free(&b);
                    return NULL;
            }
        } else {
            ep_sbuf_append_cap(&b, &ch, 1u, max_cap, out_too_large);
        }
        if (b.oom) { ep_sbuf_free(&b); return NULL; }
    }
    ep_sbuf_free(&b);
    return NULL;
}

static char *ep_jparse_string(ep_jcur_t *c, size_t *out_len) {
    return ep_jparse_string_cap(c, out_len, EP_MAX_JSON_RESP_BYTES, NULL);
}

static bool ep_jparse_u64(ep_jcur_t *c, uint64_t *out) {
    ep_jws(c);
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
    uint64_t v = 0ULL;
    const char *start = c->p;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return false;
        v = v * 10ULL + d;
        c->p++;
    }
    if (c->p == start) return false;
    /* Reject fractional/scientific numbers where integer is required */
    if (c->p < c->end && (*c->p == '.' || *c->p == 'e' || *c->p == 'E')) return false;
    *out = v;
    return true;
}

static bool ep_jparse_bool(ep_jcur_t *c, bool *out) {
    ep_jws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) {
        c->p += 4;
        *out = true;
        return true;
    }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) {
        c->p += 5;
        *out = false;
        return true;
    }
    return false;
}

static bool ep_jskip_val(ep_jcur_t *c, int depth) {
    return ep_jvalidate_val(c, depth);
}

/* =========================================================================
 * 2. Response Construction Helpers & Query-String Parameter Parser
 * ========================================================================= */

void q4_v8_ep_resp_free(q4_v8_ep_resp_t *resp) {
    if (!resp) return;
    if (resp->body) {
        ep_secure_zero(resp->body, resp->body_len);
        free(resp->body);
    }
    resp->body        = NULL;
    resp->body_len    = 0u;
    resp->http_status = 0;
    resp->status_text = NULL;
}

static int ep_resp_set_sbuf(q4_v8_ep_resp_t *out, int status, const char *stxt, ep_sbuf_t *b) {
    if (!out) { ep_sbuf_free(b); return -1; }
    memset(out, 0, sizeof(*out));
    if (!b || b->oom || !b->data) {
        ep_sbuf_free(b);
        const char *fallback = "{\"error\":{\"message\":\"Internal memory error\",\"type\":\"server_error\"}}";
        out->http_status = 500;
        out->status_text = "Internal Server Error";
        out->body        = strdup(fallback);
        out->body_len    = out->body ? strlen(out->body) : 0u;
        return -1;
    }
    out->http_status = status;
    out->status_text = stxt;
    out->body        = b->data;
    out->body_len    = b->len;
    b->data          = NULL;
    b->len           = 0u;
    b->cap           = 0u;
    return 0;
}

static int ep_resp_err(q4_v8_ep_resp_t *out, int status, const char *stxt,
                       const char *etype, const char *code, const char *msg) {
    ep_sbuf_t b = {0};
    ep_sbuf_puts(&b, "{\"error\":{\"message\":");
    ep_sbuf_json_cstr(&b, msg ? msg : "Request error");
    ep_sbuf_puts(&b, ",\"type\":");
    ep_sbuf_json_cstr(&b, etype ? etype : "invalid_request_error");
    if (code && code[0]) {
        ep_sbuf_puts(&b, ",\"code\":");
        ep_sbuf_json_cstr(&b, code);
    }
    ep_sbuf_puts(&b, "}}");
    return ep_resp_set_sbuf(out, status, stxt, &b);
}

static bool ep_parse_u64_strict(const char *s, size_t len, uint64_t *out) {
    if (!s || len == 0u || !out) return false;
    uint64_t v = 0ULL;
    for (size_t i = 0u; i < len; i++) {
        if (s[i] < '0' || s[i] > '9') return false;
        uint64_t d = (uint64_t)(s[i] - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return false;
        v = v * 10ULL + d;
    }
    *out = v;
    return true;
}

/* Parse unsigned integer query parameter `?key=123&...`.
 * Returns: 1 if found and valid, 0 if absent, -1 if present but malformed. */
static int ep_query_param_u64(const char *qs, const char *key, uint64_t *out) {
    if (!qs || !qs[0] || !key || !key[0] || !out) return 0;
    const size_t klen = strlen(key);
    const char *p = qs;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t plen = amp ? (size_t)(amp - p) : strlen(p);
        if (plen > klen && strncmp(p, key, klen) == 0 && p[klen] == '=') {
            const char *v = p + klen + 1u;
            size_t vlen = plen - klen - 1u;
            if (!ep_parse_u64_strict(v, vlen, out)) return -1;
            return 1;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return 0;
}

/* =========================================================================
 * 3. Controller Struct & Lifecycle
 * ========================================================================= */

struct q4_v8_endpoints {
    /* Canonical offline Hafs Uthmani Quran verifier DB (HQUR v1, lazy-loaded) */
    pthread_rwlock_t quran_rwlock;
    char             quran_db_path[Q4_V8_EP_PATH_MAX];
    bool             quran_open_attempted;
    q4_quran_db_t   *quran_db;

    /* Lock-free telemetry counters */
    _Atomic uint64_t tajweed_requests;
    _Atomic uint64_t tajweed_words_analyzed;
    _Atomic uint64_t tajweed_rules_found;
    _Atomic uint64_t quran_verify_requests;
    _Atomic uint64_t quran_lookup_requests;
};

void q4_v8_ep_cfg_default(q4_v8_ep_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
}

void q4_v8_ep_cfg_apply_env(q4_v8_ep_cfg_t *cfg) {
    (void)cfg;
}

q4_v8_endpoints_t *q4_v8_endpoints_create(const q4_v8_ep_cfg_t *cfg) {
    (void)cfg;
    q4_v8_endpoints_t *ep = (q4_v8_endpoints_t *)calloc(1u, sizeof(*ep));
    if (!ep) return NULL;
    if (pthread_rwlock_init(&ep->quran_rwlock, NULL) != 0) {
        free(ep);
        return NULL;
    }
    atomic_init(&ep->tajweed_requests, 0ULL);
    atomic_init(&ep->tajweed_words_analyzed, 0ULL);
    atomic_init(&ep->tajweed_rules_found, 0ULL);
    atomic_init(&ep->quran_verify_requests, 0ULL);
    atomic_init(&ep->quran_lookup_requests, 0ULL);
    return ep;
}

void q4_v8_endpoints_destroy(q4_v8_endpoints_t *ep) {
    if (!ep) return;
    if (ep->quran_db) {
        q4_quran_db_close(ep->quran_db);
        ep->quran_db = NULL;
    }
    pthread_rwlock_destroy(&ep->quran_rwlock);
    ep_secure_zero(ep, sizeof(*ep));
    free(ep);
}

int q4_v8_endpoints_set_config(q4_v8_endpoints_t *ep, const q4_v8_ep_cfg_t *cfg) {
    if (!ep || !cfg) return -1;
    return 0;
}

void q4_v8_endpoints_get_config(const q4_v8_endpoints_t *ep,
                                q4_v8_ep_cfg_t *out_cfg,
                                char *path_buf,
                                size_t path_cap) {
    (void)ep;
    if (out_cfg) q4_v8_ep_cfg_default(out_cfg);
    if (path_buf && path_cap > 0u) path_buf[0] = '\0';
}
/* =========================================================================
 * 4. Endpoint 1: POST /v1/harmony/quran/tajweed (#201)
 * ========================================================================= */

int q4_v8_ep_handle_quran_tajweed(q4_v8_endpoints_t *ep,
                                  const char *req_body,
                                  size_t req_len,
                                  q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!req_body || req_len == 0u || !ep_jvalidate_object(req_body, req_len)) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_json", "Request body must be a valid JSON object");
    }

    char  *text           = NULL;
    size_t text_len       = 0u;
    bool   has_text       = false;
    bool   text_too_large = false;
    size_t max_bytes      = Q4_V8_EP_DEFAULT_TAJWEED_MAX_BYTES;
    bool   parse_err      = false;

    ep_jcur_t c = { req_body, req_body + req_len };
    ep_jws(&c);
    c.p++; /* skip '{' */
    while (c.p < c.end) {
        ep_jws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        size_t klen = 0u;
        char *k = ep_jparse_string(&c, &klen);
        if (!k) { parse_err = true; break; }
        ep_jws(&c);
        if (c.p >= c.end || *c.p != ':') { free(k); parse_err = true; break; }
        c.p++;
        ep_jws(&c);
        if (ep_key_eq(k, klen, "text")) {
            free(text);
            text = ep_jparse_string_cap(&c, &text_len, Q4_QURAN_MAX_INPUT_BYTES, &text_too_large);
            if (!text) { free(k); parse_err = true; break; }
            has_text = true;
        } else if (ep_key_eq(k, klen, "max_bytes")) {
            uint64_t mb = 0ULL;
            if (!ep_jparse_u64(&c, &mb)) { free(k); parse_err = true; break; }
            if (mb == 0ULL) {
                max_bytes = Q4_V8_EP_DEFAULT_TAJWEED_MAX_BYTES;
            } else if (mb < Q4_V8_EP_MIN_TAJWEED_MAX_BYTES) {
                max_bytes = Q4_V8_EP_MIN_TAJWEED_MAX_BYTES;
            } else if (mb > Q4_V8_EP_MAX_TAJWEED_MAX_BYTES) {
                max_bytes = Q4_V8_EP_MAX_TAJWEED_MAX_BYTES;
            } else {
                max_bytes = (size_t)mb;
            }
        } else {
            if (!ep_jskip_val(&c, 1)) { free(k); parse_err = true; break; }
        }
        free(k);
        ep_jws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }

    if (text_too_large || (has_text && text_len > Q4_QURAN_MAX_INPUT_BYTES)) {
        free(text);
        return ep_resp_err(out, 413, "Payload Too Large", "invalid_request_error",
                           "text_too_large", "Input text exceeds 256 KiB Tajweed analysis limit");
    }

    if (parse_err || !has_text || !text) {
        free(text);
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "missing_text", "JSON body requires string field \"text\" (and optional integer \"max_bytes\")");
    }

    q4_quran_analysis_t an;
    q4_quran_analysis_init(&an);
    if (q4_quran_analyze_uthmani(text, text_len, &an) != 0) {
        q4_quran_analysis_free(&an);
        free(text);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "tajweed_failed", "Failed to analyze Uthmani text");
    }
    free(text);

    char *ctx_buf = (char *)malloc(max_bytes + 1u);
    if (!ctx_buf) {
        q4_quran_analysis_free(&an);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "oom", "Out of memory allocating context block");
    }
    size_t ctx_len = q4_quran_format_context_block(&an, ctx_buf, max_bytes);

    if (ep) {
        atomic_fetch_add_explicit(&ep->tajweed_requests, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&ep->tajweed_words_analyzed, (uint64_t)an.word_count, memory_order_relaxed);
        atomic_fetch_add_explicit(&ep->tajweed_rules_found, (uint64_t)an.rule_count, memory_order_relaxed);
    }

    ep_sbuf_t b = {0};
    char hdr[384];
    int hn = snprintf(hdr, sizeof(hdr),
                      "{\"status\":\"ok\",\"engine\":\"q4_quran_tajweed_hafs_v2\","
                      "\"word_count\":%zu,\"line_count\":%u,\"waqf_count\":%zu,"
                      "\"rule_count\":%zu,\"ayah_marker_count\":%u,\"sajdah_count\":%u,"
                      "\"legacy_kfgqpc_normalized\":%s,\"truncated\":%s,\"words\":[",
                      an.word_count, an.line_count, an.waqf_count,
                      an.rule_count, an.ayah_marker_count, an.sajdah_count,
                      an.legacy_kfgqpc_normalized ? "true" : "false",
                      (an.truncated_flags != Q4_QURAN_TRUNC_NONE) ? "true" : "false");
    if (hn > 0 && (size_t)hn < sizeof(hdr)) ep_sbuf_append(&b, hdr, (size_t)hn);

    for (size_t i = 0u; i < an.word_count && !b.oom; i++) {
        const q4_quran_word_t *w = &an.words[i];
        if (i > 0u) ep_sbuf_append(&b, ",", 1u);
        char wpre[128];
        int wn = snprintf(wpre, sizeof(wpre),
                          "{\"index\":%u,\"line\":%u,\"word_in_line\":%u,\"uthmani\":",
                          w->word_index, w->line_index, w->word_in_line);
        if (wn > 0 && (size_t)wn < sizeof(wpre)) ep_sbuf_append(&b, wpre, (size_t)wn);
        ep_sbuf_json_utf8(&b, w->uthmani, w->uthmani_len);
        ep_sbuf_puts(&b, ",\"base\":");
        ep_sbuf_json_utf8(&b, w->base, w->base_len);
        const char *tw = q4_quran_waqf_code(w->trailing_waqf);
        char wsuf[192];
        int sn = snprintf(wsuf, sizeof(wsuf),
                          ",\"grapheme_count\":%u,\"harakat_count\":%u,\"mark_flags\":%u,"
                          "\"trailing_waqf\":\"%s\",\"followed_by_ayah_end\":%s}",
                          (unsigned)w->grapheme_count, (unsigned)w->harakat_count,
                          w->mark_flags, tw, w->followed_by_ayah_end ? "true" : "false");
        if (sn > 0 && (size_t)sn < sizeof(wsuf)) ep_sbuf_append(&b, wsuf, (size_t)sn);
    }

    ep_sbuf_puts(&b, "],\"waqf\":[");
    for (size_t i = 0u; i < an.waqf_count && !b.oom; i++) {
        const q4_quran_waqf_event_t *we = &an.waqfs[i];
        const char *wcode = q4_quran_waqf_code(we->type);
        const char *war   = q4_quran_waqf_name_ar(we->type);
        const char *wsym  = q4_quran_waqf_symbol(we->type);
        if (i > 0u) ep_sbuf_append(&b, ",", 1u);
        ep_sbuf_puts(&b, "{\"type\":");
        ep_sbuf_json_cstr(&b, wcode);
        ep_sbuf_puts(&b, ",\"code\":");
        ep_sbuf_json_cstr(&b, wcode);
        ep_sbuf_puts(&b, ",\"ar\":");
        ep_sbuf_json_cstr(&b, war);
        ep_sbuf_puts(&b, ",\"symbol\":");
        ep_sbuf_json_cstr(&b, wsym);
        char wtail[160];
        int tn = snprintf(wtail, sizeof(wtail),
                          ",\"codepoint\":%u,\"after_word_index\":%u,"
                          "\"line_index\":%u,\"muanaqah_pair_id\":%u}",
                          we->codepoint, we->after_word_index,
                          we->line_index, we->muanaqah_pair_id);
        if (tn > 0 && (size_t)tn < sizeof(wtail)) ep_sbuf_append(&b, wtail, (size_t)tn);
    }

    ep_sbuf_puts(&b, "],\"rules\":[");
    for (size_t i = 0u; i < an.rule_count && !b.oom; i++) {
        const q4_quran_tajweed_event_t *re = &an.rules[i];
        const char *rcode = q4_quran_tajweed_code(re->rule);
        const char *rar   = q4_quran_tajweed_name_ar(re->rule);
        const char *ren   = q4_quran_tajweed_name_en(re->rule);
        const char *mcol  = q4_quran_tajweed_mushaf_color_key(q4_quran_tajweed_mushaf_color(re->rule));
        if (i > 0u) ep_sbuf_append(&b, ",", 1u);
        ep_sbuf_puts(&b, "{\"code\":");
        ep_sbuf_json_cstr(&b, rcode);
        ep_sbuf_puts(&b, ",\"name_ar\":");
        ep_sbuf_json_cstr(&b, rar);
        ep_sbuf_puts(&b, ",\"name_en\":");
        ep_sbuf_json_cstr(&b, ren);
        ep_sbuf_puts(&b, ",\"mushaf_color\":");
        ep_sbuf_json_cstr(&b, mcol);
        char rtail[320];
        int rn = snprintf(rtail, sizeof(rtail),
                          ",\"word_index\":%u,\"next_word_index\":%u,\"line_index\":%u,"
                          "\"grapheme_index\":%u,\"byte_start\":%zu,\"byte_end\":%zu,"
                          "\"harakat_min\":%u,\"harakat_max\":%u,"
                          "\"is_cross_word\":%s,\"crosses_optional_waqf\":%s}",
                          re->word_index, re->next_word_index, re->line_index,
                          (unsigned)re->grapheme_index, re->byte_start, re->byte_end,
                          (unsigned)re->harakat_min, (unsigned)re->harakat_max,
                          re->is_cross_word ? "true" : "false",
                          re->crosses_optional_waqf ? "true" : "false");
        if (rn > 0 && (size_t)rn < sizeof(rtail)) ep_sbuf_append(&b, rtail, (size_t)rn);
    }

    ep_sbuf_puts(&b, "],\"context_block\":");
    ep_sbuf_json_utf8(&b, ctx_buf, ctx_len);
    char ctail[64];
    int cn = snprintf(ctail, sizeof(ctail), ",\"context_block_bytes\":%zu}", ctx_len);
    if (cn > 0 && (size_t)cn < sizeof(ctail)) ep_sbuf_append(&b, ctail, (size_t)cn);

    free(ctx_buf);
    q4_quran_analysis_free(&an);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

/* =========================================================================
 * 5. Telemetry & Extended `/v1/harmony/v8-status` Merger
 * ========================================================================= */

void q4_v8_endpoints_get_stats(q4_v8_endpoints_t *ep, q4_v8_ep_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->tajweed_ready = true;
    if (!ep) return;

    out->tajweed_requests       = atomic_load_explicit(&ep->tajweed_requests, memory_order_relaxed);
    out->tajweed_words_analyzed = atomic_load_explicit(&ep->tajweed_words_analyzed, memory_order_relaxed);
    out->tajweed_rules_found    = atomic_load_explicit(&ep->tajweed_rules_found, memory_order_relaxed);
}

int q4_v8_endpoints_merge_status_json(q4_v8_endpoints_t *ep,
                                      const char *base_status_json,
                                      char *out,
                                      size_t out_cap) {
    if (!out || out_cap < 128u) return -1;
    q4_v8_ep_stats_t st;
    q4_v8_endpoints_get_stats(ep, &st);

    const char *base = (base_status_json && base_status_json[0] == '{')
                     ? base_status_json : "{\"status\":\"ok\",\"version\":\"v8\"}";
    size_t blen = strlen(base);
    while (blen > 0u && (base[blen - 1u] == ' ' || base[blen - 1u] == '\n' || base[blen - 1u] == '\r')) {
        blen--;
    }
    if (blen < 2u || base[blen - 1u] != '}') return -1;

    bool quran_ready = false;
    uint64_t qv_reqs = 0ULL, ql_reqs = 0ULL;
    if (ep) {
        pthread_rwlock_rdlock(&ep->quran_rwlock);
        quran_ready = (ep->quran_db != NULL) || (ep->quran_db_path[0] != '\0' && !ep->quran_open_attempted);
        pthread_rwlock_unlock(&ep->quran_rwlock);
        qv_reqs = atomic_load_explicit(&ep->quran_verify_requests, memory_order_relaxed);
        ql_reqs = atomic_load_explicit(&ep->quran_lookup_requests, memory_order_relaxed);
    }

    size_t prefix_len = blen - 1u; /* strip trailing '}' */
    while (prefix_len > 1u &&
           (base[prefix_len - 1u] == ' ' || base[prefix_len - 1u] == '\t' ||
            base[prefix_len - 1u] == '\n' || base[prefix_len - 1u] == '\r')) {
        prefix_len--;
    }
    const bool base_empty = (prefix_len == 1u);

    char ext[384];
    int en = snprintf(
        ext, sizeof(ext),
        "%s\"tajweed_ready\":%s,\"quran_db_ready\":%s,"
        "\"tajweed_requests\":%llu,\"quran_verify_requests\":%llu,"
        "\"quran_lookup_requests\":%llu}",
        base_empty ? "" : ",",
        st.tajweed_ready ? "true" : "false",
        quran_ready ? "true" : "false",
        (unsigned long long)st.tajweed_requests,
        (unsigned long long)qv_reqs,
        (unsigned long long)ql_reqs);
    if (en <= 0 || (size_t)en >= sizeof(ext)) return -1;

    size_t total = prefix_len + (size_t)en;
    if (total >= out_cap || total > (size_t)INT_MAX) return -1;

    memcpy(out, base, prefix_len);
    memcpy(out + prefix_len, ext, (size_t)en);
    out[total] = '\0';
    return (int)total;
}
/* =========================================================================
 * 9. Canonical Offline Quran Verifier & Lookup Endpoints (HQUR v1)
 * ========================================================================= */

static bool ep_quran_acquire_rdlock(q4_v8_endpoints_t *ep) {
    if (!ep) return false;
    pthread_rwlock_rdlock(&ep->quran_rwlock);
    if (ep->quran_db != NULL) return true;
    bool may_open = (ep->quran_db_path[0] != '\0' && !ep->quran_open_attempted);
    pthread_rwlock_unlock(&ep->quran_rwlock);
    if (!may_open) return false;

    pthread_rwlock_wrlock(&ep->quran_rwlock);
    if (ep->quran_db == NULL && ep->quran_db_path[0] != '\0' && !ep->quran_open_attempted) {
        ep->quran_open_attempted = true;
        ep->quran_db = q4_quran_db_open(ep->quran_db_path);
    }
    bool ok = (ep->quran_db != NULL);
    pthread_rwlock_unlock(&ep->quran_rwlock);
    if (!ok) return false;

    pthread_rwlock_rdlock(&ep->quran_rwlock);
    if (ep->quran_db != NULL) return true;
    pthread_rwlock_unlock(&ep->quran_rwlock);
    return false;
}

int q4_v8_endpoints_set_quran_db(q4_v8_endpoints_t *ep, const char *quran_db_path) {
    if (!ep) return -1;
    if (quran_db_path && strlen(quran_db_path) >= sizeof(ep->quran_db_path)) return -1;

    pthread_rwlock_wrlock(&ep->quran_rwlock);
    const char *np = (quran_db_path && quran_db_path[0]) ? quran_db_path : "";
    if (ep->quran_db) {
        q4_quran_db_close(ep->quran_db);
        ep->quran_db = NULL;
    }
    ep->quran_open_attempted = false;
    snprintf(ep->quran_db_path, sizeof(ep->quran_db_path), "%s", np);
    pthread_rwlock_unlock(&ep->quran_rwlock);
    return 0;
}

int q4_v8_endpoints_set_quran_db_memory(q4_v8_endpoints_t *ep,
                                        const uint8_t *pack_bytes,
                                        size_t pack_len) {
    if (!ep || !pack_bytes || pack_len == 0u) return -1;
    q4_quran_db_t *ndb = q4_quran_db_open_memory(pack_bytes, pack_len);
    if (!ndb) return -1;

    pthread_rwlock_wrlock(&ep->quran_rwlock);
    if (ep->quran_db) {
        q4_quran_db_close(ep->quran_db);
    }
    ep->quran_db             = ndb;
    ep->quran_db_path[0]     = '\0';
    ep->quran_open_attempted = true;
    pthread_rwlock_unlock(&ep->quran_rwlock);
    return 0;
}

void q4_v8_endpoints_apply_quran_env(q4_v8_endpoints_t *ep) {
    if (!ep) return;
    const char *qdb = getenv("HARMONY_QURAN_DB");
    if (qdb && qdb[0]) {
        (void)q4_v8_endpoints_set_quran_db(ep, qdb);
    }
}

int q4_v8_endpoints_parse_quran_cli_arg(int argc, char **argv, const char **out_quran_db_path) {
    if (out_quran_db_path) *out_quran_db_path = NULL;
    if (argc <= 0 || !argv) return 0;
    for (int i = 1; i < argc; i++) {
        if (!argv[i]) continue;
        if (strcmp(argv[i], "--quran-db") == 0) {
            if (i + 1 >= argc || !argv[i + 1] || !argv[i + 1][0]) return -1;
            if (out_quran_db_path) *out_quran_db_path = argv[i + 1];
            return 1;
        }
        if (strncmp(argv[i], "--quran-db=", 11) == 0) {
            const char *v = argv[i] + 11;
            if (!v[0]) return -1;
            if (out_quran_db_path) *out_quran_db_path = v;
            return 1;
        }
    }
    return 0;
}

static int ep_resp_quran_not_configured(q4_v8_ep_resp_t *out) {
    return ep_resp_err(out, 503, "Service Unavailable", "service_unavailable",
                       "quran_db_not_configured",
                       "Canonical Quran DB not configured (set HARMONY_QURAN_DB or load via q4_v8_endpoints_set_quran_db)");
}

static int ep_query_param_str(const char *qs, const char *key, char *out, size_t out_cap) {
    if (!qs || !qs[0] || !key || !key[0] || !out || out_cap == 0u) return 0;
    out[0] = '\0';
    const size_t klen = strlen(key);
    const char *p = qs;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t plen = amp ? (size_t)(amp - p) : strlen(p);
        if (plen > klen && strncmp(p, key, klen) == 0 && p[klen] == '=') {
            const char *v = p + klen + 1u;
            size_t vlen = plen - klen - 1u;
            size_t w = 0u;
            for (size_t i = 0u; i < vlen && w + 1u < out_cap; i++) {
                if (v[i] == '+') {
                    out[w++] = ' ';
                } else if (v[i] == '%' && i + 2u < vlen) {
                    int hi = ep_hex_val(v[i + 1u]);
                    int lo = ep_hex_val(v[i + 2u]);
                    if (hi >= 0 && lo >= 0) {
                        out[w++] = (char)((hi << 4) | lo);
                        i += 2u;
                    } else {
                        out[w++] = v[i];
                    }
                } else {
                    out[w++] = v[i];
                }
            }
            out[w] = '\0';
            return 1;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return 0;
}

/* Parse "S:A" or "S:A1-A2" reference string strictly */
static bool ep_parse_quran_ref(const char *ref,
                               uint16_t *out_surah,
                               uint16_t *out_ayah_s,
                               uint16_t *out_ayah_e) {
    if (!ref || !ref[0]) return false;
    const char *colon = strchr(ref, ':');
    if (!colon || colon == ref) return false;
    uint64_t s = 0ULL, a1 = 0ULL, a2 = 0ULL;
    if (!ep_parse_u64_strict(ref, (size_t)(colon - ref), &s) || s == 0ULL || s > 114ULL) {
        return false;
    }
    const char *rhs = colon + 1;
    const char *dash = strchr(rhs, '-');
    if (dash) {
        if (dash == rhs || !dash[1]) return false;
        if (!ep_parse_u64_strict(rhs, (size_t)(dash - rhs), &a1) ||
            !ep_parse_u64_strict(dash + 1, strlen(dash + 1), &a2)) {
            return false;
        }
    } else {
        if (!ep_parse_u64_strict(rhs, strlen(rhs), &a1)) return false;
        a2 = a1;
    }
    if (a1 == 0ULL || a1 > 286ULL || a2 < a1 || a2 > 286ULL || (a2 - a1) >= 20ULL) {
        return false;
    }
    *out_surah  = (uint16_t)s;
    *out_ayah_s = (uint16_t)a1;
    *out_ayah_e = (uint16_t)a2;
    return true;
}

int q4_v8_ep_handle_quran_verify(q4_v8_endpoints_t *ep,
                                 const char *req_body,
                                 size_t req_len,
                                 q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!req_body || req_len == 0u || !ep_jvalidate_object(req_body, req_len)) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_json", "Request body must be a valid JSON object");
    }

    char  *text            = NULL;
    size_t text_len        = 0u;
    bool   has_text        = false;
    bool   text_too_large  = false;
    bool   ignore_waqf     = false;
    bool   include_tajweed = false;
    bool   parse_err       = false;

    ep_jcur_t c = { req_body, req_body + req_len };
    ep_jws(&c);
    c.p++;
    while (c.p < c.end) {
        ep_jws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        size_t klen = 0u;
        char *k = ep_jparse_string(&c, &klen);
        if (!k) { parse_err = true; break; }
        ep_jws(&c);
        if (c.p >= c.end || *c.p != ':') { free(k); parse_err = true; break; }
        c.p++;
        ep_jws(&c);
        if (ep_key_eq(k, klen, "text")) {
            free(text);
            text = ep_jparse_string_cap(&c, &text_len, Q4_QURAN_MAX_INPUT_BYTES, &text_too_large);
            if (!text) { free(k); parse_err = true; break; }
            has_text = true;
        } else if (ep_key_eq(k, klen, "ignore_waqf")) {
            if (!ep_jparse_bool(&c, &ignore_waqf)) { free(k); parse_err = true; break; }
        } else if (ep_key_eq(k, klen, "include_tajweed")) {
            if (!ep_jparse_bool(&c, &include_tajweed)) { free(k); parse_err = true; break; }
        } else {
            if (!ep_jskip_val(&c, 1)) { free(k); parse_err = true; break; }
        }
        free(k);
        ep_jws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }

    if (text_too_large || (has_text && text_len > Q4_QURAN_MAX_INPUT_BYTES)) {
        free(text);
        return ep_resp_err(out, 413, "Payload Too Large", "invalid_request_error",
                           "text_too_large", "Input text exceeds 256 KiB verification limit");
    }
    if (parse_err || !has_text || !text) {
        free(text);
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "missing_text", "POST /v1/harmony/quran/verify requires string field \"text\"");
    }

    if (!ep_quran_acquire_rdlock(ep)) {
        free(text);
        return ep_resp_quran_not_configured(out);
    }

    q4_quran_verify_result_t vr;
    q4_quran_verify_result_init(&vr);
    uint32_t vflags = ignore_waqf ? Q4_QURAN_VERIFY_FLAG_IGNORE_WAQF : Q4_QURAN_VERIFY_FLAG_NONE;
    int vrc = q4_quran_verify_text(ep->quran_db, text, text_len, vflags, &vr);

    q4_quran_surah_meta_t sm;
    memset(&sm, 0, sizeof(sm));
    bool has_sm = (vrc == 0 && vr.verified && q4_quran_db_get_surah(ep->quran_db, vr.surah, &sm) == 0);
    char attr_copy[256];
    snprintf(attr_copy, sizeof(attr_copy), "%s", q4_quran_db_attribution(ep->quran_db));
    pthread_rwlock_unlock(&ep->quran_rwlock);
    free(text);

    if (vrc == -2) {
        q4_quran_verify_result_free(&vr);
        return ep_resp_err(out, 413, "Payload Too Large", "invalid_request_error",
                           "too_many_words", "Input exceeds 512-word canonical Quran verification limit");
    }
    if (vrc != 0) {
        q4_quran_verify_result_free(&vr);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "verify_failed", "Canonical Quran verification failed");
    }

    atomic_fetch_add_explicit(&ep->quran_verify_requests, 1ULL, memory_order_relaxed);

    ep_sbuf_t b = {0};
    const double sim = isfinite(vr.base_similarity) ? (double)vr.base_similarity : 0.0;
    char hdr[512];
    int hn = snprintf(hdr, sizeof(hdr),
                      "{\"status\":\"ok\",\"verdict\":\"%s\",\"verified\":%s,"
                      "\"surah\":%u,\"surah_end\":%u,\"ayah_start\":%u,\"ayah_end\":%u,"
                      "\"word_start\":%u,\"word_end\":%u,\"madani_page\":%u,"
                      "\"juz\":%u,\"has_sajdah\":%s,\"base_similarity\":%.4f,"
                      "\"matched_words\":%u,\"observed_word_count\":%u,"
                      "\"canonical_word_count\":%u,\"candidate_count\":%u,\"surah_name_en\":",
                      q4_quran_verify_verdict_str(vr.verdict),
                      vr.verified ? "true" : "false",
                      (unsigned)vr.surah, (unsigned)vr.surah_end,
                      (unsigned)vr.ayah_start, (unsigned)vr.ayah_end,
                      vr.word_start, vr.word_end, (unsigned)vr.madani_page,
                      (unsigned)vr.juz, vr.has_sajdah ? "true" : "false", sim,
                      vr.matched_words, vr.observed_word_count,
                      vr.canonical_word_count, vr.candidate_count);
    if (hn > 0 && (size_t)hn < sizeof(hdr)) ep_sbuf_append(&b, hdr, (size_t)hn);
    ep_sbuf_json_cstr(&b, has_sm ? sm.name_en : "");
    ep_sbuf_puts(&b, ",\"surah_name_ar\":");
    ep_sbuf_json_cstr(&b, has_sm ? sm.name_ar : "");
    ep_sbuf_puts(&b, ",\"attribution\":");
    ep_sbuf_json_cstr(&b, attr_copy);
    ep_sbuf_puts(&b, ",\"canonical_text\":");
    if (vr.verified && vr.canonical_text) {
        ep_sbuf_json_utf8(&b, vr.canonical_text, vr.canonical_text_len);
    } else {
        ep_sbuf_puts(&b, "null");
    }

    char dcnt[64];
    int dn = snprintf(dcnt, sizeof(dcnt), ",\"diff_count\":%zu,\"diffs\":[", vr.diff_count);
    if (dn > 0 && (size_t)dn < sizeof(dcnt)) ep_sbuf_append(&b, dcnt, (size_t)dn);

    for (size_t i = 0u; i < vr.diff_count && !b.oom; i++) {
        const q4_quran_word_diff_t *d = &vr.diffs[i];
        if (i > 0u) ep_sbuf_append(&b, ",", 1u);
        char dp[160];
        int pn = snprintf(dp, sizeof(dp),
                          "{\"word_index\":%u,\"surah\":%u,\"ayah\":%u,"
                          "\"word_in_ayah\":%u,\"kind\":\"%s\",\"observed\":",
                          d->word_index, (unsigned)d->surah, (unsigned)d->ayah,
                          (unsigned)d->word_in_ayah, q4_quran_diff_kind_str(d->kind));
        if (pn > 0 && (size_t)pn < sizeof(dp)) ep_sbuf_append(&b, dp, (size_t)pn);
        ep_sbuf_json_cstr(&b, d->observed);
        ep_sbuf_puts(&b, ",\"canonical\":");
        ep_sbuf_json_cstr(&b, d->canonical);
        ep_sbuf_append(&b, "}", 1u);
    }
    ep_sbuf_append(&b, "]", 1u);

    if (include_tajweed && vr.verified && vr.canonical_text) {
        q4_quran_analysis_t ta;
        q4_quran_analysis_init(&ta);
        if (q4_quran_analyze_uthmani(vr.canonical_text, vr.canonical_text_len, &ta) == 0) {
            char tmeta[160];
            int tn = snprintf(tmeta, sizeof(tmeta),
                              ",\"tajweed_word_count\":%zu,\"tajweed_waqf_count\":%zu,"
                              "\"tajweed_rule_count\":%zu,\"tajweed_sajdah_count\":%u",
                              ta.word_count, ta.waqf_count, ta.rule_count, ta.sajdah_count);
            if (tn > 0 && (size_t)tn < sizeof(tmeta)) ep_sbuf_append(&b, tmeta, (size_t)tn);
        }
        q4_quran_analysis_free(&ta);
    }
    ep_sbuf_append(&b, "}", 1u);

    q4_quran_verify_result_free(&vr);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

int q4_v8_ep_handle_quran_lookup(q4_v8_endpoints_t *ep,
                                 const char *query_str,
                                 const char *req_body,
                                 size_t req_len,
                                 q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    bool     have_ref = false;
    uint16_t surah = 0u, ayah_s = 0u, ayah_e = 0u;
    char    *search_q = NULL;
    size_t   search_q_len = 0u;
    size_t   top_k = 5u;

    /* 1. Optional JSON body (POST /v1/harmony/quran/lookup) */
    if (req_body && req_len > 0u) {
        if (!ep_jvalidate_object(req_body, req_len)) {
            return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                               "invalid_json", "Request body must be a valid JSON object");
        }
        uint64_t js = 0ULL, ja1 = 0ULL, ja2 = 0ULL;
        bool has_js = false, has_ja1 = false, has_ja2 = false;
        bool parse_err = false;
        ep_jcur_t c = { req_body, req_body + req_len };
        ep_jws(&c);
        c.p++;
        while (c.p < c.end) {
            ep_jws(&c);
            if (c.p < c.end && *c.p == '}') { c.p++; break; }
            size_t klen = 0u;
            char *k = ep_jparse_string(&c, &klen);
            if (!k) { parse_err = true; break; }
            ep_jws(&c);
            if (c.p >= c.end || *c.p != ':') { free(k); parse_err = true; break; }
            c.p++;
            ep_jws(&c);
            if (ep_key_eq(k, klen, "ref")) {
                char *rv = ep_jparse_string(&c, NULL);
                if (!rv || !ep_parse_quran_ref(rv, &surah, &ayah_s, &ayah_e)) {
                    free(rv); free(k); parse_err = true; break;
                }
                free(rv);
                have_ref = true;
            } else if (ep_key_eq(k, klen, "surah")) {
                if (!ep_jparse_u64(&c, &js)) { free(k); parse_err = true; break; }
                has_js = true;
            } else if (ep_key_eq(k, klen, "ayah") || ep_key_eq(k, klen, "ayah_start")) {
                if (!ep_jparse_u64(&c, &ja1)) { free(k); parse_err = true; break; }
                has_ja1 = true;
            } else if (ep_key_eq(k, klen, "ayah_end")) {
                if (!ep_jparse_u64(&c, &ja2)) { free(k); parse_err = true; break; }
                has_ja2 = true;
            } else if (ep_key_eq(k, klen, "query") || ep_key_eq(k, klen, "q")) {
                free(search_q);
                search_q = ep_jparse_string(&c, &search_q_len);
                if (!search_q) { free(k); parse_err = true; break; }
            } else if (ep_key_eq(k, klen, "top_k")) {
                uint64_t tk = 0ULL;
                if (!ep_jparse_u64(&c, &tk) || tk == 0ULL || tk > 20ULL) {
                    free(k); parse_err = true; break;
                }
                top_k = (size_t)tk;
            } else {
                if (!ep_jskip_val(&c, 1)) { free(k); parse_err = true; break; }
            }
            free(k);
            ep_jws(&c);
            if (c.p < c.end && *c.p == ',') c.p++;
        }
        if (parse_err) {
            free(search_q);
            return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                               "invalid_lookup", "Malformed lookup parameters");
        }
        if (!have_ref && has_js && has_ja1) {
            if (!has_ja2) ja2 = ja1;
            if (js == 0ULL || js > 114ULL || ja1 == 0ULL || ja1 > 286ULL ||
                ja2 < ja1 || ja2 > 286ULL || (ja2 - ja1) >= 20ULL) {
                free(search_q);
                return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                                   "invalid_ref", "Invalid surah/ayah range");
            }
            surah = (uint16_t)js;
            ayah_s = (uint16_t)ja1;
            ayah_e = (uint16_t)ja2;
            have_ref = true;
        }
    }

    /* 2. Query-string parameters (GET /v1/harmony/quran/lookup?ref=... or ?q=...) */
    if (!have_ref && !search_q && query_str && query_str[0]) {
        char refbuf[64];
        char qbuf[512];
        uint64_t qs_s = 0ULL, qs_a = 0ULL, qs_e = 0ULL, qs_tk = 0ULL;
        int tk_rc = ep_query_param_u64(query_str, "top_k", &qs_tk);
        if (tk_rc < 0 || (tk_rc == 1 && (qs_tk == 0ULL || qs_tk > 20ULL))) {
            return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                               "invalid_top_k", "Query param \"top_k\" must be an integer in 1..20");
        }
        if (tk_rc == 1) top_k = (size_t)qs_tk;

        int s_rc = ep_query_param_u64(query_str, "surah", &qs_s);
        int a_rc = ep_query_param_u64(query_str, "ayah", &qs_a);
        int e_rc = ep_query_param_u64(query_str, "ayah_end", &qs_e);
        if (s_rc < 0 || a_rc < 0 || e_rc < 0) {
            return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                               "invalid_ref", "Query params surah/ayah/ayah_end must be positive integers");
        }
        if ((s_rc == 1 && a_rc == 0) || (a_rc == 1 && s_rc == 0) || (e_rc == 1 && (s_rc == 0 || a_rc == 0))) {
            return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                               "invalid_ref", "Numeric lookup requires both surah and ayah query parameters");
        }

        if (ep_query_param_str(query_str, "ref", refbuf, sizeof(refbuf)) == 1) {
            if (!ep_parse_quran_ref(refbuf, &surah, &ayah_s, &ayah_e)) {
                return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                                   "invalid_ref", "Query param \"ref\" must be S:A or S:A1-A2");
            }
            have_ref = true;
        } else if (s_rc == 1 && a_rc == 1) {
            if (e_rc == 0) qs_e = qs_a;
            if (qs_s == 0ULL || qs_s > 114ULL || qs_a == 0ULL || qs_a > 286ULL ||
                qs_e < qs_a || qs_e > 286ULL || (qs_e - qs_a) >= 20ULL) {
                return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                                   "invalid_ref", "Invalid surah/ayah query parameters");
            }
            surah = (uint16_t)qs_s;
            ayah_s = (uint16_t)qs_a;
            ayah_e = (uint16_t)qs_e;
            have_ref = true;
        } else if (ep_query_param_str(query_str, "q", qbuf, sizeof(qbuf)) == 1 ||
                   ep_query_param_str(query_str, "query", qbuf, sizeof(qbuf)) == 1) {
            search_q = strdup(qbuf);
            search_q_len = search_q ? strlen(search_q) : 0u;
        }
    }

    if (!have_ref && (!search_q || search_q_len == 0u)) {
        free(search_q);
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "missing_lookup",
                           "Lookup requires ref/surah+ayah or non-empty Arabic search query");
    }

    if (!ep_quran_acquire_rdlock(ep)) {
        free(search_q);
        return ep_resp_quran_not_configured(out);
    }

    ep_sbuf_t b = {0};
    char attr_copy[256];
    snprintf(attr_copy, sizeof(attr_copy), "%s", q4_quran_db_attribution(ep->quran_db));

    if (have_ref) {
        q4_quran_surah_meta_t sm;
        memset(&sm, 0, sizeof(sm));
        bool has_sm = (q4_quran_db_get_surah(ep->quran_db, surah, &sm) == 0);
        q4_quran_ayah_view_t first_v, last_v;
        if (q4_quran_db_lookup_ayah(ep->quran_db, surah, ayah_s, &first_v) != 0 ||
            q4_quran_db_lookup_ayah(ep->quran_db, surah, ayah_e, &last_v) != 0) {
            pthread_rwlock_unlock(&ep->quran_rwlock);
            free(search_q);
            return ep_resp_err(out, 404, "Not Found", "not_found_error",
                               "ayah_not_found", "Requested surah:ayah range not found in canonical pack");
        }

        char hdr[320];
        int hn = snprintf(hdr, sizeof(hdr),
                          "{\"status\":\"ok\",\"mode\":\"ayah\",\"surah\":%u,"
                          "\"ayah_start\":%u,\"ayah_end\":%u,\"bismillah_pre\":%s,"
                          "\"revelation_place\":\"%s\",\"surah_name_en\":",
                          (unsigned)surah, (unsigned)ayah_s, (unsigned)ayah_e,
                          (has_sm && sm.bismillah_pre) ? "true" : "false",
                          (has_sm && sm.revelation_place == 1u) ? "medinan" : "meccan");
        if (hn > 0 && (size_t)hn < sizeof(hdr)) ep_sbuf_append(&b, hdr, (size_t)hn);
        ep_sbuf_json_cstr(&b, has_sm ? sm.name_en : "");
        ep_sbuf_puts(&b, ",\"surah_name_ar\":");
        ep_sbuf_json_cstr(&b, has_sm ? sm.name_ar : "");
        ep_sbuf_puts(&b, ",\"attribution\":");
        ep_sbuf_json_cstr(&b, attr_copy);
        ep_sbuf_puts(&b, ",\"ayahs\":[");

        size_t emitted = 0u;
        for (uint16_t a = ayah_s; a <= ayah_e && !b.oom; a++) {
            q4_quran_ayah_view_t av;
            if (q4_quran_db_lookup_ayah(ep->quran_db, surah, a, &av) != 0) break;
            if (emitted > 0u) ep_sbuf_append(&b, ",", 1u);
            char item[160];
            int in = snprintf(item, sizeof(item),
                              "{\"surah\":%u,\"ayah\":%u,\"madani_page\":%u,"
                              "\"juz\":%u,\"has_sajdah\":%s,\"text\":",
                              (unsigned)av.surah, (unsigned)av.ayah, (unsigned)av.madani_page,
                              (unsigned)av.juz, av.has_sajdah ? "true" : "false");
            if (in > 0 && (size_t)in < sizeof(item)) ep_sbuf_append(&b, item, (size_t)in);
            ep_sbuf_json_utf8(&b, av.text, av.text_len);
            ep_sbuf_append(&b, "}", 1u);
            emitted++;
        }
        ep_sbuf_puts(&b, "]}");
        pthread_rwlock_unlock(&ep->quran_rwlock);
    } else {
        q4_quran_search_hit_t hits[20];
        size_t nh = 0u;
        int src = q4_quran_db_search(ep->quran_db, search_q, search_q_len, top_k, hits, &nh);
        if (src != 0) {
            pthread_rwlock_unlock(&ep->quran_rwlock);
            free(search_q);
            return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                               "search_failed", "Canonical Quran search failed");
        }
        ep_sbuf_puts(&b, "{\"status\":\"ok\",\"mode\":\"search\",\"query\":");
        ep_sbuf_json_utf8(&b, search_q, search_q_len);
        ep_sbuf_puts(&b, ",\"attribution\":");
        ep_sbuf_json_cstr(&b, attr_copy);
        char hm[64];
        int mn = snprintf(hm, sizeof(hm), ",\"hit_count\":%zu,\"hits\":[", nh);
        if (mn > 0 && (size_t)mn < sizeof(hm)) ep_sbuf_append(&b, hm, (size_t)mn);
        size_t emitted_hits = 0u;
        for (size_t i = 0u; i < nh && !b.oom; i++) {
            q4_quran_ayah_view_t av;
            if (q4_quran_db_lookup_ayah(ep->quran_db, hits[i].surah, hits[i].ayah, &av) != 0) continue;
            if (emitted_hits > 0u) ep_sbuf_append(&b, ",", 1u);
            double sc = isfinite(hits[i].score) ? (double)hits[i].score : 0.0;
            char item[192];
            int in = snprintf(item, sizeof(item),
                              "{\"surah\":%u,\"ayah\":%u,\"madani_page\":%u,"
                              "\"juz\":%u,\"has_sajdah\":%s,\"score\":%.4f,\"text\":",
                              (unsigned)hits[i].surah, (unsigned)hits[i].ayah,
                              (unsigned)hits[i].madani_page, (unsigned)hits[i].juz,
                              hits[i].has_sajdah ? "true" : "false", sc);
            if (in > 0 && (size_t)in < sizeof(item)) ep_sbuf_append(&b, item, (size_t)in);
            ep_sbuf_json_utf8(&b, av.text, av.text_len);
            ep_sbuf_append(&b, "}", 1u);
            emitted_hits++;
        }
        ep_sbuf_puts(&b, "]}");
        pthread_rwlock_unlock(&ep->quran_rwlock);
    }

    free(search_q);
    atomic_fetch_add_explicit(&ep->quran_lookup_requests, 1ULL, memory_order_relaxed);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
