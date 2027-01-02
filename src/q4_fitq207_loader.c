/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026-2027 Harmony Contributors
 *
 * src/q4_fitq207_loader.c - FITQ 2.0.7 FORMAT.md Loader, Fail-Closed Metadata
 *                           Validator (#98 source_files["config.json"].sha256,
 *                           meta.required_features), and §1.3.1 exact_block_float
 *                           Reference Validator & Dequantizer.
 *
 * Clean-room ISO C11, zero external runtime dependencies.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "q4_fitq207_loader.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_NONBLOCK
#define O_NONBLOCK 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif

/* =========================================================================
 * 0. Local Error Formatting & Self-Contained FIPS 180-4 SHA-256
 * ========================================================================= */

static void fitq207_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static inline uint32_t f207_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

typedef struct f207_sha256_ctx_s {
    uint32_t st[8];
    uint64_t total_len;
    uint8_t  buf[64];
    uint32_t buf_len;
} f207_sha256_ctx_t;

static const uint32_t k_f207_sha256_k[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static void f207_sha256_compress(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)blk[i * 4 + 0] << 24) |
               ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8)  |
               ((uint32_t)blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = f207_rotr32(w[i - 15], 7) ^ f207_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = f207_rotr32(w[i - 2], 17) ^ f207_rotr32(w[i - 2], 19)  ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = f207_rotr32(e, 6) ^ f207_rotr32(e, 11) ^ f207_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + k_f207_sha256_k[i] + w[i];
        uint32_t S0 = f207_rotr32(a, 2) ^ f207_rotr32(a, 13) ^ f207_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void f207_sha256_init(f207_sha256_ctx_t *ctx) {
    ctx->st[0] = 0x6a09e667u; ctx->st[1] = 0xbb67ae85u;
    ctx->st[2] = 0x3c6ef372u; ctx->st[3] = 0xa54ff53au;
    ctx->st[4] = 0x510e527fu; ctx->st[5] = 0x9b05688cu;
    ctx->st[6] = 0x1f83d9abu; ctx->st[7] = 0x5be0cd19u;
    ctx->total_len = 0ULL;
    ctx->buf_len   = 0u;
}

static void f207_sha256_update(f207_sha256_ctx_t *ctx, const uint8_t *p, size_t len) {
    if (!p || len == 0u) return;
    ctx->total_len += (uint64_t)len;
    if (ctx->buf_len > 0u) {
        size_t take = 64u - (size_t)ctx->buf_len;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buf_len, p, take);
        ctx->buf_len += (uint32_t)take;
        p += take;
        len -= take;
        if (ctx->buf_len == 64u) {
            f207_sha256_compress(ctx->st, ctx->buf);
            ctx->buf_len = 0u;
        }
    }
    while (len >= 64u) {
        f207_sha256_compress(ctx->st, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0u) {
        memcpy(ctx->buf, p, len);
        ctx->buf_len = (uint32_t)len;
    }
}

static void f207_sha256_final(f207_sha256_ctx_t *ctx, uint8_t out[32]) {
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    if (ctx->buf_len > 0u) memcpy(tail, ctx->buf, ctx->buf_len);
    tail[ctx->buf_len] = 0x80u;
    size_t tlen = (ctx->buf_len < 56u) ? 64u : 128u;
    uint64_t bits = ctx->total_len * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[tlen - 1u - (size_t)i] = (uint8_t)(bits >> (8 * i));
    }
    f207_sha256_compress(ctx->st, tail);
    if (tlen == 128u) f207_sha256_compress(ctx->st, tail + 64u);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = (uint8_t)(ctx->st[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(ctx->st[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(ctx->st[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(ctx->st[i]);
    }
}

static bool f207_ct_memeq_32(const uint8_t a[32], const uint8_t b[32]) {
    uint8_t diff = 0u;
    for (size_t i = 0u; i < 32u; ++i) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0u;
}

static bool f207_parse_hex64(const char *s, size_t len, uint8_t out[32]) {
    if (!s || len != 64u || !out) return false;
    for (size_t i = 0u; i < 32u; ++i) {
        int hi = -1, lo = -1;
        unsigned char c0 = (unsigned char)s[i * 2u];
        unsigned char c1 = (unsigned char)s[i * 2u + 1u];
        if (c0 >= '0' && c0 <= '9') hi = (int)(c0 - '0');
        else if (c0 >= 'a' && c0 <= 'f') hi = 10 + (int)(c0 - 'a');
        else if (c0 >= 'A' && c0 <= 'F') hi = 10 + (int)(c0 - 'A');
        else return false;

        if (c1 >= '0' && c1 <= '9') lo = (int)(c1 - '0');
        else if (c1 >= 'a' && c1 <= 'f') lo = 10 + (int)(c1 - 'a');
        else if (c1 >= 'A' && c1 <= 'F') lo = 10 + (int)(c1 - 'A');
        else return false;

        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

/* =========================================================================
 * 1. Minimal Strict JSON Cursor (Zero Dynamic Allocation, Depth-Guarded)
 * ========================================================================= */

typedef struct f207_js_s {
    const char *s;
    size_t      len;
    size_t      pos;
    uint32_t    depth;
} f207_js_t;

#define F207_JSON_MAX_DEPTH 32u

static void js_skip_ws(f207_js_t *js) {
    while (js->pos < js->len) {
        char c = js->s[js->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') js->pos++;
        else break;
    }
}

static bool js_peek(f207_js_t *js, char *out_c) {
    js_skip_ws(js);
    if (js->pos >= js->len) return false;
    *out_c = js->s[js->pos];
    return true;
}

static bool js_consume(f207_js_t *js, char expect) {
    js_skip_ws(js);
    if (js->pos < js->len && js->s[js->pos] == expect) {
        js->pos++;
        return true;
    }
    return false;
}

static bool js_parse_string(f207_js_t *js, char *out, size_t cap, size_t *out_len) {
    js_skip_ws(js);
    if (js->pos >= js->len || js->s[js->pos] != '"') return false;
    js->pos++;
    size_t w = 0u;
    while (js->pos < js->len) {
        unsigned char c = (unsigned char)js->s[js->pos++];
        if (c == '"') {
            if (out && cap > 0u) out[(w < cap) ? w : (cap - 1u)] = '\0';
            if (out_len) *out_len = w;
            return true;
        }
        if (c < 0x20u) return false; /* Unescaped control char illegal in JSON */
        char decoded = (char)c;
        if (c == '\\') {
            if (js->pos >= js->len) return false;
            char esc = js->s[js->pos++];
            switch (esc) {
                case '"':  decoded = '"'; break;
                case '\\': decoded = '\\'; break;
                case '/':  decoded = '/'; break;
                case 'b':  decoded = '\b'; break;
                case 'f':  decoded = '\f'; break;
                case 'n':  decoded = '\n'; break;
                case 'r':  decoded = '\r'; break;
                case 't':  decoded = '\t'; break;
                case 'u': {
                    if (js->pos + 4u > js->len) return false;
                    uint32_t cp = 0u;
                    for (int k = 0; k < 4; ++k) {
                        char hc = js->s[js->pos++];
                        uint32_t d;
                        if (hc >= '0' && hc <= '9') d = (uint32_t)(hc - '0');
                        else if (hc >= 'a' && hc <= 'f') d = 10u + (uint32_t)(hc - 'a');
                        else if (hc >= 'A' && hc <= 'F') d = 10u + (uint32_t)(hc - 'A');
                        else return false;
                        cp = (cp << 4) | d;
                    }
                    decoded = (cp < 128u && cp >= 0x20u) ? (char)cp : '?';
                    break;
                }
                default: return false;
            }
        }
        if (out && cap > 0u && w + 1u < cap) {
            out[w] = decoded;
        }
        w++;
    }
    return false;
}

static bool js_parse_u64(f207_js_t *js, uint64_t *out_v) {
    js_skip_ws(js);
    if (js->pos >= js->len) return false;
    if (js->s[js->pos] == '-') return false;
    if (js->s[js->pos] < '0' || js->s[js->pos] > '9') return false;
    uint64_t v = 0ULL;
    size_t start = js->pos;
    if (js->s[js->pos] == '0') {
        js->pos++;
        if (js->pos < js->len && isdigit((unsigned char)js->s[js->pos])) return false; /* leading zero */
    } else {
        while (js->pos < js->len && isdigit((unsigned char)js->s[js->pos])) {
            uint64_t d = (uint64_t)(js->s[js->pos++] - '0');
            if (v > (UINT64_MAX - d) / 10ULL) return false;
            v = v * 10ULL + d;
        }
    }
    if (js->pos == start) return false;
    /* Reject fractional/exponent numbers where an integer is required */
    if (js->pos < js->len &&
        (js->s[js->pos] == '.' || js->s[js->pos] == 'e' || js->s[js->pos] == 'E')) {
        return false;
    }
    *out_v = v;
    return true;
}

static bool js_match_literal(f207_js_t *js, const char *lit) {
    js_skip_ws(js);
    size_t n = strlen(lit);
    if (js->pos + n > js->len) return false;
    if (memcmp(js->s + js->pos, lit, n) != 0) return false;
    if (js->pos + n < js->len) {
        char nxt = js->s[js->pos + n];
        if (isalnum((unsigned char)nxt) || nxt == '_') return false;
    }
    js->pos += n;
    return true;
}

static bool js_skip_value(f207_js_t *js);

static bool js_skip_object(f207_js_t *js) {
    if (!js_consume(js, '{')) return false;
    if (++js->depth > F207_JSON_MAX_DEPTH) return false;
    if (js_consume(js, '}')) { js->depth--; return true; }
    for (;;) {
        if (!js_parse_string(js, NULL, 0u, NULL)) return false;
        if (!js_consume(js, ':')) return false;
        if (!js_skip_value(js)) return false;
        if (js_consume(js, ',')) continue;
        if (js_consume(js, '}')) { js->depth--; return true; }
        return false;
    }
}

static bool js_skip_array(f207_js_t *js) {
    if (!js_consume(js, '[')) return false;
    if (++js->depth > F207_JSON_MAX_DEPTH) return false;
    if (js_consume(js, ']')) { js->depth--; return true; }
    for (;;) {
        if (!js_skip_value(js)) return false;
        if (js_consume(js, ',')) continue;
        if (js_consume(js, ']')) { js->depth--; return true; }
        return false;
    }
}

static bool js_skip_number(f207_js_t *js) {
    js_skip_ws(js);
    if (js->pos >= js->len) return false;
    if (js->s[js->pos] == '-') js->pos++;
    if (js->pos >= js->len || !isdigit((unsigned char)js->s[js->pos])) return false;
    if (js->s[js->pos] == '0') {
        js->pos++;
    } else {
        while (js->pos < js->len && isdigit((unsigned char)js->s[js->pos])) js->pos++;
    }
    if (js->pos < js->len && js->s[js->pos] == '.') {
        js->pos++;
        if (js->pos >= js->len || !isdigit((unsigned char)js->s[js->pos])) return false;
        while (js->pos < js->len && isdigit((unsigned char)js->s[js->pos])) js->pos++;
    }
    if (js->pos < js->len && (js->s[js->pos] == 'e' || js->s[js->pos] == 'E')) {
        js->pos++;
        if (js->pos < js->len && (js->s[js->pos] == '+' || js->s[js->pos] == '-')) js->pos++;
        if (js->pos >= js->len || !isdigit((unsigned char)js->s[js->pos])) return false;
        while (js->pos < js->len && isdigit((unsigned char)js->s[js->pos])) js->pos++;
    }
    return true;
}

static bool js_skip_value(f207_js_t *js) {
    char c = '\0';
    if (!js_peek(js, &c)) return false;
    if (c == '{') return js_skip_object(js);
    if (c == '[') return js_skip_array(js);
    if (c == '"') return js_parse_string(js, NULL, 0u, NULL);
    if (c == 't') return js_match_literal(js, "true");
    if (c == 'f') return js_match_literal(js, "false");
    if (c == 'n') return js_match_literal(js, "null");
    if (c == '-' || isdigit((unsigned char)c)) return js_skip_number(js);
    return false;
}

/* =========================================================================
 * 2. FORMAT.md v2.0.7 Filename, Feature & Meta Validation
 * ========================================================================= */

static bool ends_with_str(const char *s, size_t slen, const char *suf) {
    size_t n = strlen(suf);
    return (slen >= n) && (memcmp(s + slen - n, suf, n) == 0);
}

bool q4_fitq207_is_valid_source_filename(const char *name) {
    if (!name || name[0] == '\0') return false;
    size_t n = strlen(name);
    if (n >= Q4_FITQ207_MAX_FILENAME) return false;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) return false;
    if (strcmp(name, "fitq_manifest.json") == 0) return false;
    if (ends_with_str(name, n, ".safetensors") ||
        ends_with_str(name, n, ".safetensors.index.json") ||
        ends_with_str(name, n, ".fitq") ||
        ends_with_str(name, n, ".fitq.shard")) {
        return false;
    }
    for (size_t i = 0u; i < n; ++i) {
        unsigned char c = (unsigned char)name[i];
        bool ok = (c >= 'A' && c <= 'Z') ||
                  (c >= 'a' && c <= 'z') ||
                  (c >= '0' && c <= '9') ||
                  c == '_' || c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

static bool is_known_v207_feature(const char *feat) {
    if (!feat) return false;
    return strcmp(feat, "exact_block_float") == 0;
}

static int parse_required_features(f207_js_t *js,
                                   q4_fitq207_meta_info_t *info,
                                   char *err_buf,
                                   size_t err_cap) {
    if (!js_consume(js, '[')) {
        fitq207_set_err(err_buf, err_cap, "meta.required_features must be a JSON array");
        return Q4_FITQ207_ERR_BAD_FEATURES_LIST;
    }
    info->has_required_features = true;
    if (js_consume(js, ']')) return Q4_FITQ207_OK;

    char prev[128];
    prev[0] = '\0';
    bool has_prev = false;

    for (;;) {
        char feat[128];
        size_t flen = 0u;
        if (!js_parse_string(js, feat, sizeof(feat), &flen) || flen == 0u || flen >= sizeof(feat)) {
            fitq207_set_err(err_buf, err_cap, "meta.required_features contains non-string or empty feature");
            return Q4_FITQ207_ERR_BAD_FEATURES_LIST;
        }
        if (has_prev) {
            int cmp = strcmp(prev, feat);
            if (cmp >= 0) {
                fitq207_set_err(err_buf, err_cap,
                                "meta.required_features must be strictly sorted and distinct (near '%s')", feat);
                return Q4_FITQ207_ERR_BAD_FEATURES_LIST;
            }
        }
        if (!is_known_v207_feature(feat)) {
            fitq207_set_err(err_buf, err_cap,
                            "unsupported FORMAT.md v2.0.7 meta.required_features entry '%s' (fail-closed)",
                            feat);
            return Q4_FITQ207_ERR_UNKNOWN_FEATURE;
        }
        if (strcmp(feat, "exact_block_float") == 0) {
            info->requires_exact_block_float = true;
        }
        info->n_required_features++;
        snprintf(prev, sizeof(prev), "%s", feat);
        has_prev = true;

        if (js_consume(js, ',')) continue;
        if (js_consume(js, ']')) return Q4_FITQ207_OK;
        fitq207_set_err(err_buf, err_cap, "malformed meta.required_features array");
        return Q4_FITQ207_ERR_MALFORMED_JSON;
    }
}

static int parse_source_files(f207_js_t *js,
                              q4_fitq207_meta_info_t *info,
                              char *err_buf,
                              size_t err_cap) {
    if (!js_consume(js, '{')) {
        fitq207_set_err(err_buf, err_cap, "meta.source_files must be a JSON object");
        return Q4_FITQ207_ERR_BAD_SOURCE_FILE;
    }
    info->has_source_files = true;
    if (js_consume(js, '}')) return Q4_FITQ207_OK;

    for (;;) {
        char fname[Q4_FITQ207_MAX_FILENAME];
        size_t fn_len = 0u;
        if (!js_parse_string(js, fname, sizeof(fname), &fn_len) ||
            fn_len == 0u || fn_len >= sizeof(fname) ||
            !q4_fitq207_is_valid_source_filename(fname)) {
            fitq207_set_err(err_buf, err_cap,
                            "invalid or forbidden meta.source_files filename '%s'",
                            fn_len < sizeof(fname) ? fname : "(too-long)");
            return Q4_FITQ207_ERR_BAD_SOURCE_FILE;
        }
        if (!js_consume(js, ':') || !js_consume(js, '{')) {
            fitq207_set_err(err_buf, err_cap, "meta.source_files['%s'] must be an object", fname);
            return Q4_FITQ207_ERR_BAD_SOURCE_FILE;
        }
        bool got_bytes = false, got_sha = false;
        uint64_t fbytes = 0ULL;
        uint8_t  fsha[32];
        memset(fsha, 0, sizeof(fsha));

        if (!js_consume(js, '}')) {
            for (;;) {
                char k[64];
                size_t klen = 0u;
                if (!js_parse_string(js, k, sizeof(k), &klen) || !js_consume(js, ':')) {
                    fitq207_set_err(err_buf, err_cap, "malformed meta.source_files['%s'] entry", fname);
                    return Q4_FITQ207_ERR_MALFORMED_JSON;
                }
                if (klen == 5u && strcmp(k, "bytes") == 0) {
                    if (!js_parse_u64(js, &fbytes)) {
                        fitq207_set_err(err_buf, err_cap, "meta.source_files['%s'].bytes must be non-negative int", fname);
                        return Q4_FITQ207_ERR_BAD_SOURCE_FILE;
                    }
                    got_bytes = true;
                } else if (klen == 6u && strcmp(k, "sha256") == 0) {
                    char hex[80];
                    size_t hlen = 0u;
                    if (!js_parse_string(js, hex, sizeof(hex), &hlen) ||
                        !f207_parse_hex64(hex, hlen, fsha)) {
                        fitq207_set_err(err_buf, err_cap, "meta.source_files['%s'].sha256 must be 64-hex", fname);
                        return Q4_FITQ207_ERR_BAD_SOURCE_FILE;
                    }
                    got_sha = true;
                } else {
                    if (!js_skip_value(js)) return Q4_FITQ207_ERR_MALFORMED_JSON;
                }
                if (js_consume(js, ',')) continue;
                if (js_consume(js, '}')) break;
                return Q4_FITQ207_ERR_MALFORMED_JSON;
            }
        }
        if (!got_bytes || !got_sha) {
            fitq207_set_err(err_buf, err_cap, "meta.source_files['%s'] missing required bytes/sha256", fname);
            return Q4_FITQ207_ERR_BAD_SOURCE_FILE;
        }
        if (info->n_source_files < Q4_FITQ207_MAX_SOURCE_FILES) {
            q4_fitq207_source_file_t *sf = &info->source_files[info->n_source_files++];
            snprintf(sf->name, sizeof(sf->name), "%s", fname);
            sf->bytes = fbytes;
            memcpy(sf->sha256, fsha, 32u);
        }
        if (strcmp(fname, "config.json") == 0) {
            info->has_config_json_source_file = true;
            info->config_json_bytes           = fbytes;
            memcpy(info->config_json_sha256, fsha, 32u);
        }

        if (js_consume(js, ',')) continue;
        if (js_consume(js, '}')) return Q4_FITQ207_OK;
        return Q4_FITQ207_ERR_MALFORMED_JSON;
    }
}

static int parse_meta_model_obj(f207_js_t *js, q4_fitq207_meta_info_t *info) {
    if (!js_consume(js, '{')) return Q4_FITQ207_ERR_MALFORMED_JSON;
    if (js_consume(js, '}')) return Q4_FITQ207_OK;
    for (;;) {
        char k[64];
        size_t klen = 0u;
        if (!js_parse_string(js, k, sizeof(k), &klen) || !js_consume(js, ':')) {
            return Q4_FITQ207_ERR_MALFORMED_JSON;
        }
        if (klen == 13u && strcmp(k, "config_sha256") == 0) {
            char hex[80];
            size_t hlen = 0u;
            if (!js_parse_string(js, hex, sizeof(hex), &hlen) ||
                !f207_parse_hex64(hex, hlen, info->base_model_config_sha256)) {
                return Q4_FITQ207_ERR_MALFORMED_JSON;
            }
            info->has_base_model_config_sha256 = true;
        } else {
            if (!js_skip_value(js)) return Q4_FITQ207_ERR_MALFORMED_JSON;
        }
        if (js_consume(js, ',')) continue;
        if (js_consume(js, '}')) return Q4_FITQ207_OK;
        return Q4_FITQ207_ERR_MALFORMED_JSON;
    }
}

static int parse_meta_object(f207_js_t *js,
                             const q4_fitq207_meta_opts_t *opts,
                             q4_fitq207_meta_info_t *info,
                             char *err_buf,
                             size_t err_cap) {
    if (!js_consume(js, '{')) {
        fitq207_set_err(err_buf, err_cap, "FITQ 2.0.7 meta must be a JSON object");
        return Q4_FITQ207_ERR_MALFORMED_JSON;
    }
    if (js_consume(js, '}')) return Q4_FITQ207_OK;

    for (;;) {
        char k[96];
        size_t klen = 0u;
        if (!js_parse_string(js, k, sizeof(k), &klen) || !js_consume(js, ':')) {
            fitq207_set_err(err_buf, err_cap, "malformed JSON key in FITQ 2.0.7 meta");
            return Q4_FITQ207_ERR_MALFORMED_JSON;
        }

        if (strcmp(k, "required_features") == 0) {
            int rc = parse_required_features(js, info, err_buf, err_cap);
            if (rc != Q4_FITQ207_OK) return rc;
        } else if (strcmp(k, "source_files") == 0) {
            int rc = parse_source_files(js, info, err_buf, err_cap);
            if (rc != Q4_FITQ207_OK) return rc;
        } else if (strcmp(k, "model") == 0) {
            char c = '\0';
            if (js_peek(js, &c) && c == '{') {
                int rc = parse_meta_model_obj(js, info);
                if (rc != Q4_FITQ207_OK) {
                    fitq207_set_err(err_buf, err_cap, "malformed meta.model object");
                    return rc;
                }
            } else if (!js_skip_value(js)) {
                return Q4_FITQ207_ERR_MALFORMED_JSON;
            }
        } else if (strcmp(k, "a8_block_size") == 0) {
            info->has_a8_block_size = true;
            if (js_match_literal(js, "null")) {
                info->a8_block_size = 0u;
            } else {
                uint64_t bs = 0ULL;
                if (!js_parse_u64(js, &bs) || bs < 16ULL || bs > 65536ULL || (bs & (bs - 1ULL)) != 0ULL) {
                    fitq207_set_err(err_buf, err_cap,
                                    "invalid meta.a8_block_size (must be null or power-of-2 >= 16)");
                    return Q4_FITQ207_ERR_BAD_A8_BLOCK;
                }
                info->a8_block_size = (uint32_t)bs;
            }
        } else if (strcmp(k, "partial") == 0) {
            if (!js_match_literal(js, "null")) {
                if (!js_skip_value(js)) return Q4_FITQ207_ERR_MALFORMED_JSON;
                info->is_partial = true;
                if (!opts->allow_partial) {
                    fitq207_set_err(err_buf, err_cap, "refusing non-null meta.partial checkpoint (fail-closed)");
                    return Q4_FITQ207_ERR_PARTIAL_OR_TRIM;
                }
            }
        } else if (strcmp(k, "trim") == 0) {
            if (!js_match_literal(js, "null")) {
                if (!js_skip_value(js)) return Q4_FITQ207_ERR_MALFORMED_JSON;
                info->is_trimmed = true;
                if (!opts->allow_trim && !opts->allow_partial) {
                    fitq207_set_err(err_buf, err_cap, "refusing non-null meta.trim checkpoint (fail-closed)");
                    return Q4_FITQ207_ERR_PARTIAL_OR_TRIM;
                }
            }
        } else {
            if (!js_skip_value(js)) {
                fitq207_set_err(err_buf, err_cap, "malformed JSON value for meta key '%s'", k);
                return Q4_FITQ207_ERR_MALFORMED_JSON;
            }
        }

        if (js_consume(js, ',')) continue;
        if (js_consume(js, '}')) return Q4_FITQ207_OK;
        fitq207_set_err(err_buf, err_cap, "expected ',' or '}' in meta object");
        return Q4_FITQ207_ERR_MALFORMED_JSON;
    }
}

int q4_fitq207_verify_config_json_bytes(const q4_fitq207_meta_info_t *info,
                                        const uint8_t *cfg_bytes,
                                        size_t cfg_len) {
    if (!info || !info->has_config_json_source_file || (!cfg_bytes && cfg_len > 0u)) {
        return Q4_FITQ207_ERR_INVALID_ARG;
    }
    if ((uint64_t)cfg_len != info->config_json_bytes) {
        return Q4_FITQ207_ERR_CONFIG_SHA_MISMATCH;
    }
    f207_sha256_ctx_t sha;
    f207_sha256_init(&sha);
    f207_sha256_update(&sha, cfg_bytes, cfg_len);
    uint8_t digest[32];
    f207_sha256_final(&sha, digest);
    return f207_ct_memeq_32(digest, info->config_json_sha256)
         ? Q4_FITQ207_OK : Q4_FITQ207_ERR_CONFIG_SHA_MISMATCH;
}

static int verify_config_json_file_ex(const q4_fitq207_meta_info_t *info,
                                      const char *dir_or_file_path,
                                      bool *out_missing) {
    if (out_missing) *out_missing = false;
    if (!info || !info->has_config_json_source_file || !dir_or_file_path || !dir_or_file_path[0]) {
        return Q4_FITQ207_ERR_INVALID_ARG;
    }
    struct stat st;
    char path_buf[4128];
    const char *target = dir_or_file_path;
    if (stat(dir_or_file_path, &st) == 0 && S_ISDIR(st.st_mode)) {
        int wn = snprintf(path_buf, sizeof(path_buf), "%s/config.json", dir_or_file_path);
        if (wn <= 0 || (size_t)wn >= sizeof(path_buf)) return Q4_FITQ207_ERR_INVALID_ARG;
        target = path_buf;
    }

    int fd = open(target, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        if (out_missing && errno == ENOENT) *out_missing = true;
        return Q4_FITQ207_ERR_CONFIG_IO;
    }
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        return Q4_FITQ207_ERR_CONFIG_IO;
    }
    int fl = fcntl(fd, F_GETFL);
    if (fl < 0 || fcntl(fd, F_SETFL, fl & ~O_NONBLOCK) != 0) {
        close(fd);
        return Q4_FITQ207_ERR_CONFIG_IO;
    }
    if ((uint64_t)st.st_size != info->config_json_bytes) {
        close(fd);
        return Q4_FITQ207_ERR_CONFIG_SHA_MISMATCH;
    }
    f207_sha256_ctx_t sha;
    f207_sha256_init(&sha);
    uint8_t chunk[4096];
    uint64_t total = 0ULL;
    for (;;) {
        ssize_t n = read(fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return Q4_FITQ207_ERR_CONFIG_IO;
        }
        if (n == 0) break;
        f207_sha256_update(&sha, chunk, (size_t)n);
        total += (uint64_t)n;
    }
    close(fd);
    if (total != info->config_json_bytes) return Q4_FITQ207_ERR_CONFIG_SHA_MISMATCH;
    uint8_t digest[32];
    f207_sha256_final(&sha, digest);
    return f207_ct_memeq_32(digest, info->config_json_sha256)
         ? Q4_FITQ207_OK : Q4_FITQ207_ERR_CONFIG_SHA_MISMATCH;
}

int q4_fitq207_verify_config_json_file(const q4_fitq207_meta_info_t *info,
                                       const char *dir_or_file_path) {
    return verify_config_json_file_ex(info, dir_or_file_path, NULL);
}

int q4_fitq207_validate_meta_json(const char *json,
                                  size_t json_len,
                                  const char *model_dir_opt,
                                  const q4_fitq207_meta_opts_t *opts_opt,
                                  q4_fitq207_meta_info_t *out_info,
                                  char *err_buf,
                                  size_t err_cap) {
    if (!json || json_len == 0u || !out_info) {
        fitq207_set_err(err_buf, err_cap, "invalid arguments to q4_fitq207_validate_meta_json");
        return Q4_FITQ207_ERR_INVALID_ARG;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->a8_block_size = 128u; /* FORMAT.md v2.0.7 §1.2.5 default */

    q4_fitq207_meta_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    if (opts_opt) opts = *opts_opt;

    /* Scan top-level JSON object: if it contains a nested "meta" or "fitq_meta" object,
     * validate that nested object; also validate top-level FITQ v2.0.7 keys directly so
     * both full fitq_manifest.json and embedded .q4rm meta_json blobs work seamlessly. */
    f207_js_t js = { json, json_len, 0u, 0u };
    if (!js_consume(&js, '{')) {
        fitq207_set_err(err_buf, err_cap, "top-level metadata is not a JSON object");
        return Q4_FITQ207_ERR_MALFORMED_JSON;
    }
    if (!js_consume(&js, '}')) {
        for (;;) {
            char k[96];
            size_t klen = 0u;
            if (!js_parse_string(&js, k, sizeof(k), &klen) || !js_consume(&js, ':')) {
                fitq207_set_err(err_buf, err_cap, "malformed top-level JSON key");
                return Q4_FITQ207_ERR_MALFORMED_JSON;
            }
            if (strcmp(k, "meta") == 0 || strcmp(k, "fitq_meta") == 0) {
                int rc = parse_meta_object(&js, &opts, out_info, err_buf, err_cap);
                if (rc != Q4_FITQ207_OK) return rc;
            } else if (strcmp(k, "required_features") == 0) {
                int rc = parse_required_features(&js, out_info, err_buf, err_cap);
                if (rc != Q4_FITQ207_OK) return rc;
            } else if (strcmp(k, "source_files") == 0) {
                int rc = parse_source_files(&js, out_info, err_buf, err_cap);
                if (rc != Q4_FITQ207_OK) return rc;
            } else if (strcmp(k, "model") == 0) {
                char c = '\0';
                if (js_peek(&js, &c) && c == '{') {
                    int rc = parse_meta_model_obj(&js, out_info);
                    if (rc != Q4_FITQ207_OK) {
                        fitq207_set_err(err_buf, err_cap, "malformed model object");
                        return rc;
                    }
                } else if (!js_skip_value(&js)) {
                    return Q4_FITQ207_ERR_MALFORMED_JSON;
                }
            } else if (strcmp(k, "a8_block_size") == 0) {
                out_info->has_a8_block_size = true;
                if (js_match_literal(&js, "null")) {
                    out_info->a8_block_size = 0u;
                } else {
                    uint64_t bs = 0ULL;
                    if (!js_parse_u64(&js, &bs) || bs < 16ULL || bs > 65536ULL || (bs & (bs - 1ULL)) != 0ULL) {
                        fitq207_set_err(err_buf, err_cap, "invalid a8_block_size");
                        return Q4_FITQ207_ERR_BAD_A8_BLOCK;
                    }
                    out_info->a8_block_size = (uint32_t)bs;
                }
            } else if (strcmp(k, "partial") == 0) {
                if (!js_match_literal(&js, "null")) {
                    if (!js_skip_value(&js)) return Q4_FITQ207_ERR_MALFORMED_JSON;
                    out_info->is_partial = true;
                    if (!opts.allow_partial) {
                        fitq207_set_err(err_buf, err_cap, "refusing non-null partial checkpoint");
                        return Q4_FITQ207_ERR_PARTIAL_OR_TRIM;
                    }
                }
            } else if (strcmp(k, "trim") == 0) {
                if (!js_match_literal(&js, "null")) {
                    if (!js_skip_value(&js)) return Q4_FITQ207_ERR_MALFORMED_JSON;
                    out_info->is_trimmed = true;
                    if (!opts.allow_trim && !opts.allow_partial) {
                        fitq207_set_err(err_buf, err_cap, "refusing non-null trim checkpoint");
                        return Q4_FITQ207_ERR_PARTIAL_OR_TRIM;
                    }
                }
            } else {
                if (!js_skip_value(&js)) {
                    fitq207_set_err(err_buf, err_cap, "malformed JSON value for key '%s'", k);
                    return Q4_FITQ207_ERR_MALFORMED_JSON;
                }
            }

            if (js_consume(&js, ',')) continue;
            if (js_consume(&js, '}')) break;
            fitq207_set_err(err_buf, err_cap, "expected ',' or '}' at top level");
            return Q4_FITQ207_ERR_MALFORMED_JSON;
        }
    }

    if (out_info->has_config_json_source_file && model_dir_opt && model_dir_opt[0]) {
        bool cfg_missing = false;
        int crc = verify_config_json_file_ex(out_info, model_dir_opt, &cfg_missing);
        if (crc == Q4_FITQ207_OK) {
            out_info->config_json_verified = true;
        } else if (crc == Q4_FITQ207_ERR_CONFIG_SHA_MISMATCH) {
            fitq207_set_err(err_buf, err_cap,
                            "config.json integrity mismatch vs meta.source_files['config.json'].sha256");
            return crc;
        } else if (!cfg_missing || opts.require_config_json_verify) {
            fitq207_set_err(err_buf, err_cap, "missing, non-regular, or unreadable config.json in '%s'", model_dir_opt);
            return crc;
        }
    }
    return Q4_FITQ207_OK;
}

int q4_fitq207_validate_feature_consistency(const q4_fitq207_meta_info_t *info,
                                            bool has_exact_block_float_tensors,
                                            char *err_buf,
                                            size_t err_cap) {
    if (!info) return Q4_FITQ207_ERR_INVALID_ARG;
    if (has_exact_block_float_tensors && !info->requires_exact_block_float) {
        fitq207_set_err(err_buf, err_cap,
                        "checkpoint has exact_block_float tensors but omits 'exact_block_float' in meta.required_features");
        return Q4_FITQ207_ERR_FEATURE_MISMATCH;
    }
    if (!has_exact_block_float_tensors && info->requires_exact_block_float) {
        fitq207_set_err(err_buf, err_cap,
                        "meta.required_features declares 'exact_block_float' with 0 exact_block_float tensors");
        return Q4_FITQ207_ERR_FEATURE_MISMATCH;
    }
    return Q4_FITQ207_OK;
}

/* =========================================================================
 * 3. FORMAT.md v2.0.7 §1.3.1 exact_block_float Decoders & Validator
 * ========================================================================= */

static inline float f207_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            uint32_t su = 0x33800000u; /* 2^-24 exact */
            float sf;
            memcpy(&sf, &su, 4);
            float mag = (float)man * sf;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float f207_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

bool q4_ebf_decode_e8m0(uint8_t b, float *out_scale) {
    if (!out_scale) return false;
    /* FORMAT.md §1.3.1: F8_E8M0 / U8 bytes b mean 2^(b - 127); b = 255 is refused! */
    if (b == 255u) return false;
    uint32_t bits = (b == 0u) ? 0x00400000u /* 2^-127 exact subnormal */
                              : ((uint32_t)b << 23);
    float f;
    memcpy(&f, &bits, sizeof(f));
    if (!isfinite(f)) return false;
    *out_scale = f;
    return true;
}

bool q4_ebf_decode_fp8_e4m3(uint8_t b, float *out_val) {
    if (!out_val) return false;
    /* OCP FP8 E4M3FN: exp==15 && mant==7 (0x7F / 0xFF) is NaN -> refuse! */
    const uint32_t sign = (uint32_t)(b >> 7);
    const uint32_t exp4 = (uint32_t)((b >> 3) & 0x0Fu);
    const uint32_t man3 = (uint32_t)(b & 0x07u);
    if (exp4 == 15u && man3 == 7u) return false;

    float mag;
    if (exp4 == 0u) {
        /* Subnormal: (man3 / 8) * 2^-6 = man3 * 2^-9 */
        mag = (float)man3 * (1.0f / 512.0f);
    } else {
        /* Normal: (1 + man3 / 8) * 2^(exp4 - 7) */
        const uint32_t f32_exp = (exp4 + 120u) << 23;
        const uint32_t f32_man = man3 << 20;
        const uint32_t u = f32_exp | f32_man;
        memcpy(&mag, &u, sizeof(mag));
    }
    *out_val = sign ? -mag : mag;
    return isfinite(*out_val) != 0;
}

bool q4_ebf_decode_fp8_e5m2(uint8_t b, float *out_val) {
    if (!out_val) return false;
    /* IEEE/OCP FP8 E5M2: exp==31 is Inf or NaN -> refuse! */
    const uint32_t sign = (uint32_t)(b >> 7);
    const uint32_t exp5 = (uint32_t)((b >> 2) & 0x1Fu);
    const uint32_t man2 = (uint32_t)(b & 0x03u);
    if (exp5 == 31u) return false;

    float mag;
    if (exp5 == 0u) {
        /* Subnormal: (man2 / 4) * 2^-14 = man2 * 2^-16 */
        mag = (float)man2 * (1.0f / 65536.0f);
    } else {
        const uint32_t f32_exp = (exp5 + 112u) << 23;
        const uint32_t f32_man = man2 << 21;
        const uint32_t u = f32_exp | f32_man;
        memcpy(&mag, &u, sizeof(mag));
    }
    *out_val = sign ? -mag : mag;
    return isfinite(*out_val) != 0;
}

float q4_ebf_decode_fp4_e2m1(uint8_t nibble_4b) {
    /* FORMAT.md §1.3.1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 for low 3 bits; bit 3 is sign. */
    static const float k_e2m1_mag[8] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
    };
    const float mag = k_e2m1_mag[nibble_4b & 7u];
    return (nibble_4b & 8u) ? -mag : mag;
}

static size_t ebf_scale_elem_size(uint16_t scale_dtype) {
    switch (scale_dtype) {
        case Q4_EBF_SCALE_E8M0: return 1u;
        case Q4_EBF_SCALE_F16:
        case Q4_EBF_SCALE_BF16: return 2u;
        case Q4_EBF_SCALE_F32:  return 4u;
        default:                return 0u;
    }
}

static bool ebf_read_scale(const uint8_t *scales, uint16_t scale_dtype, size_t idx, float *out_sc) {
    switch (scale_dtype) {
        case Q4_EBF_SCALE_E8M0:
            return q4_ebf_decode_e8m0(scales[idx], out_sc);
        case Q4_EBF_SCALE_F32: {
            float v;
            memcpy(&v, scales + idx * 4u, 4u);
            if (!isfinite(v)) return false;
            *out_sc = v;
            return true;
        }
        case Q4_EBF_SCALE_F16: {
            uint16_t h;
            memcpy(&h, scales + idx * 2u, 2u);
            float v = f207_f16_to_f32(h);
            if (!isfinite(v)) return false;
            *out_sc = v;
            return true;
        }
        case Q4_EBF_SCALE_BF16: {
            uint16_t b;
            memcpy(&b, scales + idx * 2u, 2u);
            float v = f207_bf16_to_f32(b);
            if (!isfinite(v)) return false;
            *out_sc = v;
            return true;
        }
        default:
            return false;
    }
}

int q4_exact_bf_validate_hdr(const q4_exact_bf_mat_hdr_t *hdr,
                             size_t blob_bytes,
                             uint16_t expected_qtype,
                             uint32_t expected_rows,
                             uint32_t expected_cols) {
    if (!hdr || blob_bytes < sizeof(*hdr)) return Q4_FITQ207_ERR_BAD_EBF_HDR;
    if (hdr->magic != Q4_EXACT_BF_MAT_MAGIC || hdr->version != Q4_EXACT_BF_MAT_VERSION) {
        return Q4_FITQ207_ERR_BAD_EBF_HDR;
    }
    uint16_t qt = Q4_QT_NONE;
    if (hdr->elem_fmt == Q4_EBF_FMT_FP8_E4M3)      qt = Q4_QT_EXACT_BF_FP8_E4M3;
    else if (hdr->elem_fmt == Q4_EBF_FMT_FP8_E5M2) qt = Q4_QT_EXACT_BF_FP8_E5M2;
    else if (hdr->elem_fmt == Q4_EBF_FMT_FP4_E2M1) qt = Q4_QT_EXACT_BF_FP4_E2M1;
    else return Q4_FITQ207_ERR_BAD_EBF_HDR;

    if (expected_qtype != 0u && expected_qtype != qt) return Q4_FITQ207_ERR_BAD_EBF_HDR;
    const size_t sc_esz = ebf_scale_elem_size(hdr->scale_dtype);
    if (sc_esz == 0u) return Q4_FITQ207_ERR_BAD_EBF_HDR;
    if (hdr->n_rows == 0u || hdr->n_cols == 0u || hdr->block_r == 0u || hdr->block_c == 0u) {
        return Q4_FITQ207_ERR_BAD_EBF_HDR;
    }
    if (expected_rows > 0u && hdr->n_rows != expected_rows) return Q4_FITQ207_ERR_BAD_EBF_HDR;
    if (expected_cols > 0u && hdr->n_cols != expected_cols) return Q4_FITQ207_ERR_BAD_EBF_HDR;
    if (hdr->elem_fmt == Q4_EBF_FMT_FP4_E2M1 && (hdr->n_cols & 1u) != 0u) {
        return Q4_FITQ207_ERR_BAD_EBF_HDR;
    }

    const uint64_t stored_cols = (hdr->elem_fmt == Q4_EBF_FMT_FP4_E2M1)
                               ? (uint64_t)(hdr->n_cols >> 1)
                               : (uint64_t)hdr->n_cols;
    if (stored_cols > UINT64_MAX / (uint64_t)hdr->n_rows) return Q4_FITQ207_ERR_BAD_EBF_HDR;
    const uint64_t req_elem_bytes = (uint64_t)hdr->n_rows * stored_cols;

    const uint64_t sc_rows = ((uint64_t)hdr->n_rows + (uint64_t)hdr->block_r - 1ULL) / (uint64_t)hdr->block_r;
    const uint64_t sc_cols = ((uint64_t)hdr->n_cols + (uint64_t)hdr->block_c - 1ULL) / (uint64_t)hdr->block_c;
    if (sc_rows > UINT64_MAX / sc_cols) return Q4_FITQ207_ERR_BAD_EBF_HDR;
    const uint64_t sc_elems = sc_rows * sc_cols;
    if (sc_elems > UINT64_MAX / (uint64_t)sc_esz) return Q4_FITQ207_ERR_BAD_EBF_HDR;
    const uint64_t req_scale_bytes = sc_elems * (uint64_t)sc_esz;

    if ((uint64_t)hdr->elem_bytes != req_elem_bytes ||
        (uint64_t)hdr->scale_bytes != req_scale_bytes) {
        return Q4_FITQ207_ERR_BAD_EBF_HDR;
    }

    uint64_t cap = (uint64_t)blob_bytes;
    if (hdr->total_bytes != 0u) {
        if (hdr->total_bytes < 128u || (hdr->total_bytes & 127u) != 0u ||
            (uint64_t)hdr->total_bytes > cap) {
            return Q4_FITQ207_ERR_BAD_EBF_HDR;
        }
        cap = (uint64_t)hdr->total_bytes;
    }
    if (hdr->elem_off < 128u || (hdr->elem_off & 127u) != 0u ||
        (uint64_t)hdr->elem_off > cap || req_elem_bytes > cap - (uint64_t)hdr->elem_off) {
        return Q4_FITQ207_ERR_BAD_EBF_HDR;
    }
    if (hdr->scale_off < 128u || (hdr->scale_off & 127u) != 0u ||
        (uint64_t)hdr->scale_off > cap || req_scale_bytes > cap - (uint64_t)hdr->scale_off) {
        return Q4_FITQ207_ERR_BAD_EBF_HDR;
    }
    /* Reject overlapping [elem_off, elem_end) and [scale_off, scale_end) payload spans. */
    const uint64_t elem_end  = (uint64_t)hdr->elem_off + req_elem_bytes;
    const uint64_t scale_end = (uint64_t)hdr->scale_off + req_scale_bytes;
    if ((uint64_t)hdr->elem_off < scale_end && (uint64_t)hdr->scale_off < elem_end) {
        return Q4_FITQ207_ERR_BAD_EBF_HDR;
    }
    return Q4_FITQ207_OK;
}

static int ebf_eval_common(const uint8_t *blob,
                           size_t blob_bytes,
                           float *out_w,
                           size_t out_elems,
                           const float *x_vec,
                           float *y_vec) {
    if (!blob || blob_bytes < sizeof(q4_exact_bf_mat_hdr_t)) return Q4_FITQ207_ERR_BAD_EBF_HDR;
    q4_exact_bf_mat_hdr_t hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    int rc = q4_exact_bf_validate_hdr(&hdr, blob_bytes, 0u, 0u, 0u);
    if (rc != Q4_FITQ207_OK) return rc;

    const uint64_t total_el = (uint64_t)hdr.n_rows * (uint64_t)hdr.n_cols;
    if (out_w && (uint64_t)out_elems < total_el) return Q4_FITQ207_ERR_INVALID_ARG;

    const uint8_t *elems  = blob + hdr.elem_off;
    const uint8_t *scales = blob + hdr.scale_off;
    const uint64_t sc_cols = ((uint64_t)hdr.n_cols + (uint64_t)hdr.block_c - 1ULL) / (uint64_t)hdr.block_c;
    const uint32_t stored_cols = (hdr.elem_fmt == Q4_EBF_FMT_FP4_E2M1)
                               ? (hdr.n_cols >> 1) : hdr.n_cols;

    for (uint32_t r = 0u; r < hdr.n_rows; ++r) {
        const uint32_t sr = r / hdr.block_r;
        const uint8_t *erow = elems + (size_t)r * (size_t)stored_cols;
        float acc = 0.0f;
        for (uint32_t c = 0u; c < hdr.n_cols; ++c) {
            const uint32_t sc = c / hdr.block_c;
            float scale_v = 0.0f;
            if (!ebf_read_scale(scales, hdr.scale_dtype, (size_t)sr * (size_t)sc_cols + (size_t)sc, &scale_v)) {
                return Q4_FITQ207_ERR_NONFINITE;
            }
            float elem_v = 0.0f;
            if (hdr.elem_fmt == Q4_EBF_FMT_FP8_E4M3) {
                if (!q4_ebf_decode_fp8_e4m3(erow[c], &elem_v)) return Q4_FITQ207_ERR_NONFINITE;
            } else if (hdr.elem_fmt == Q4_EBF_FMT_FP8_E5M2) {
                if (!q4_ebf_decode_fp8_e5m2(erow[c], &elem_v)) return Q4_FITQ207_ERR_NONFINITE;
            } else {
                /* FP4 E2M1: left column (even c) in LOW nibble, right column (odd c) in HIGH nibble */
                const uint8_t byte_v = erow[c >> 1];
                const uint8_t nib = (c & 1u) ? (uint8_t)(byte_v >> 4) : (uint8_t)(byte_v & 0x0Fu);
                elem_v = q4_ebf_decode_fp4_e2m1(nib);
            }
            /* FORMAT.md §1.3.1: single FP32 multiplication; refuse any non-finite product! */
            const float prod = elem_v * scale_v;
            if (!isfinite(prod)) return Q4_FITQ207_ERR_NONFINITE;
            if (out_w) out_w[(size_t)r * (size_t)hdr.n_cols + (size_t)c] = prod;
            if (x_vec && y_vec) acc += prod * x_vec[c];
        }
        if (x_vec && y_vec) {
            if (!isfinite(acc)) return Q4_FITQ207_ERR_NONFINITE;
            y_vec[r] = acc;
        }
    }
    return Q4_FITQ207_OK;
}

int q4_exact_bf_dequant_blob_f32(const uint8_t *blob,
                                 size_t blob_bytes,
                                 float *out_w,
                                 size_t out_elems) {
    if (!out_w) return Q4_FITQ207_ERR_INVALID_ARG;
    return ebf_eval_common(blob, blob_bytes, out_w, out_elems, NULL, NULL);
}

int q4_exact_bf_validate_blob(const uint8_t *blob,
                              size_t blob_bytes,
                              uint16_t expected_qtype,
                              uint32_t expected_rows,
                              uint32_t expected_cols) {
    if (!blob || blob_bytes < sizeof(q4_exact_bf_mat_hdr_t)) return Q4_FITQ207_ERR_BAD_EBF_HDR;
    q4_exact_bf_mat_hdr_t hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    int rc = q4_exact_bf_validate_hdr(&hdr, blob_bytes, expected_qtype, expected_rows, expected_cols);
    if (rc != Q4_FITQ207_OK) return rc;
    return ebf_eval_common(blob, blob_bytes, NULL, 0u, NULL, NULL);
}

int q4_exact_bf_matvec_f32(const uint8_t *blob,
                           size_t blob_bytes,
                           const float *x,
                           float *y_out) {
    if (!x || !y_out) return Q4_FITQ207_ERR_INVALID_ARG;
    return ebf_eval_common(blob, blob_bytes, NULL, 0u, x, y_out);
}

int q4_exact_bf_pack_blob(q4_exact_bf_fmt_t elem_fmt,
                          q4_exact_bf_scale_dtype_t scale_dtype,
                          uint32_t n_rows,
                          uint32_t n_cols,
                          uint32_t block_r,
                          uint32_t block_c,
                          const uint8_t *elem_data,
                          size_t elem_bytes,
                          const uint8_t *scale_data,
                          size_t scale_bytes,
                          uint8_t *out_blob,
                          size_t out_cap,
                          size_t *out_written) {
    if (out_written) *out_written = 0u;
    if (!elem_data || !scale_data || !out_blob) return Q4_FITQ207_ERR_INVALID_ARG;
    if ((uint64_t)elem_bytes > (uint64_t)UINT32_MAX - 256ULL ||
        (uint64_t)scale_bytes > (uint64_t)UINT32_MAX - 256ULL) {
        return Q4_FITQ207_ERR_INVALID_ARG;
    }

    const uint64_t elem_off  = 128ULL;
    const uint64_t scale_off = q4_align_up_u64(elem_off + (uint64_t)elem_bytes, 128ULL);
    const uint64_t tot_bytes = q4_align_up_u64(scale_off + (uint64_t)scale_bytes, 128ULL);
    if (tot_bytes > (uint64_t)UINT32_MAX || tot_bytes > (uint64_t)out_cap) {
        return Q4_FITQ207_ERR_INVALID_ARG;
    }

    q4_exact_bf_mat_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic       = Q4_EXACT_BF_MAT_MAGIC;
    hdr.version     = Q4_EXACT_BF_MAT_VERSION;
    hdr.elem_fmt    = (uint16_t)elem_fmt;
    hdr.scale_dtype = (uint16_t)scale_dtype;
    hdr.n_rows      = n_rows;
    hdr.n_cols      = n_cols;
    hdr.block_r     = block_r;
    hdr.block_c     = block_c;
    hdr.elem_off    = (uint32_t)elem_off;
    hdr.elem_bytes  = (uint32_t)elem_bytes;
    hdr.scale_off   = (uint32_t)scale_off;
    hdr.scale_bytes = (uint32_t)scale_bytes;
    hdr.total_bytes = (uint32_t)tot_bytes;

    int vrc = q4_exact_bf_validate_hdr(&hdr, (size_t)tot_bytes, 0u, n_rows, n_cols);
    if (vrc != Q4_FITQ207_OK) return vrc;

    memset(out_blob, 0, (size_t)tot_bytes);
    memcpy(out_blob, &hdr, sizeof(hdr));
    memcpy(out_blob + elem_off, elem_data, elem_bytes);
    memcpy(out_blob + scale_off, scale_data, scale_bytes);

    int crc = q4_exact_bf_validate_blob(out_blob, (size_t)tot_bytes, 0u, n_rows, n_cols);
    if (crc != Q4_FITQ207_OK) return crc;
    if (out_written) *out_written = (size_t)tot_bytes;
    return Q4_FITQ207_OK;
}
