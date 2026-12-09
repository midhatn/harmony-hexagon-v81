/*
 * http_server.c - Minimal zero-dependency OpenAI-compatible HTTP/1.1 + SSE server
 *
 * Serves:
 *   GET  /                    -> embedded mobile-first dark UI (web/index.html)
 *   GET  /health              -> {"status":"ok"}
 *   GET  /v1/models           -> OpenAI model list
 *   GET  /api/stats           -> live telemetry JSON (concurrent w/ active SSE!)
 *   POST /api/abort           -> abort active generation immediately
 *   POST /v1/chat/completions -> SSE streaming & non-streaming OpenAI chat API
 *                                supporting reasoning_effort, reasoning_content,
 *                                spec_mode, draft_n, stop, timings!
 */
#define _GNU_SOURCE
#include "q4_runtime.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#if defined(__has_include)
#  if __has_include("build/web_index_hex.h")
#    include "build/web_index_hex.h"
#    define Q4_HAVE_EMBEDDED_WEB 1
#  elif __has_include("web_index_hex.h")
#    include "web_index_hex.h"
#    define Q4_HAVE_EMBEDDED_WEB 1
#  endif
#endif

#ifndef Q4_HAVE_EMBEDDED_WEB
static const uint8_t q4_web_index_html[] =
    "<!doctype html><html><body><h1>q4-npu</h1><p>Build with build_host.sh to embed web/index.html.</p></body></html>";
static const size_t q4_web_index_html_len = sizeof(q4_web_index_html) - 1;
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

/* ---- Tiny growable string builder ---- */
typedef struct sbuf {
    char  *data;
    size_t len;
    size_t cap;
} sbuf_t;

static void sbuf_free(sbuf_t *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; }

static bool sbuf_reserve(sbuf_t *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return true;
    size_t nc = b->cap ? b->cap * 2 : 512;
    while (nc < b->len + extra + 1) nc *= 2;
    char *nd = (char *)realloc(b->data, nc);
    if (!nd) return false;
    b->data = nd;
    b->cap = nc;
    return true;
}

static void sbuf_append(sbuf_t *b, const char *s, size_t n) {
    if (n == 0 || !sbuf_reserve(b, n)) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sbuf_puts(sbuf_t *b, const char *s) {
    if (s) sbuf_append(b, s, strlen(s));
}

static void sbuf_json_str(sbuf_t *b, const char *s, size_t n) {
    sbuf_append(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  sbuf_append(b, "\\\"", 2); break;
            case '\\': sbuf_append(b, "\\\\", 2); break;
            case '\b': sbuf_append(b, "\\b", 2);  break;
            case '\f': sbuf_append(b, "\\f", 2);  break;
            case '\n': sbuf_append(b, "\\n", 2);  break;
            case '\r': sbuf_append(b, "\\r", 2);  break;
            case '\t': sbuf_append(b, "\\t", 2);  break;
            default:
                if (c < 0x20) {
                    char esc[8];
                    snprintf(esc, sizeof(esc), "\\u%04x", c);
                    sbuf_append(b, esc, 6);
                } else {
                    sbuf_append(b, (const char *)&c, 1);
                }
                break;
        }
    }
    sbuf_append(b, "\"", 1);
}

/* ---- Minimal, compliant zero-dependency JSON parser ---- */
typedef struct jcur {
    const char *p;
    const char *end;
} jcur_t;

static void j_ws(jcur_t *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n')) c->p++;
}

static int hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static void sbuf_append_utf8(sbuf_t *b, uint32_t cp) {
    char u[4];
    if (cp < 0x80) {
        u[0] = (char)cp; sbuf_append(b, u, 1);
    } else if (cp < 0x800) {
        u[0] = (char)(0xC0 | (cp >> 6));
        u[1] = (char)(0x80 | (cp & 0x3F));
        sbuf_append(b, u, 2);
    } else if (cp < 0x10000) {
        u[0] = (char)(0xE0 | (cp >> 12));
        u[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        u[2] = (char)(0x80 | (cp & 0x3F));
        sbuf_append(b, u, 3);
    } else if (cp <= 0x10FFFF) {
        u[0] = (char)(0xF0 | (cp >> 18));
        u[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        u[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        u[3] = (char)(0x80 | (cp & 0x3F));
        sbuf_append(b, u, 4);
    }
}

static bool j_parse_u4(jcur_t *c, uint32_t *out) {
    if (c->end - c->p < 4) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hex_val(c->p[i]);
        if (h < 0) return false;
        v = (v << 4) | (uint32_t)h;
    }
    c->p += 4;
    *out = v;
    return true;
}

static char *j_parse_string(jcur_t *c) {
    j_ws(c);
    if (c->p >= c->end || *c->p != '"') return NULL;
    c->p++;
    sbuf_t b = {0};
    sbuf_reserve(&b, 32);
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            if (!b.data) return strdup("");
            return b.data;
        }
        if (ch == '\\' && c->p < c->end) {
            char e = *c->p++;
            switch (e) {
                case '"':  sbuf_append(&b, "\"", 1); break;
                case '\\': sbuf_append(&b, "\\", 1); break;
                case '/':  sbuf_append(&b, "/", 1);  break;
                case 'b':  sbuf_append(&b, "\b", 1); break;
                case 'f':  sbuf_append(&b, "\f", 1); break;
                case 'n':  sbuf_append(&b, "\n", 1); break;
                case 'r':  sbuf_append(&b, "\r", 1); break;
                case 't':  sbuf_append(&b, "\t", 1); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!j_parse_u4(c, &cp)) { sbuf_free(&b); return NULL; }
                    if (cp >= 0xD800 && cp <= 0xDBFF && c->end - c->p >= 6 &&
                        c->p[0] == '\\' && c->p[1] == 'u') {
                        c->p += 2;
                        uint32_t lo = 0;
                        if (j_parse_u4(c, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                    }
                    sbuf_append_utf8(&b, cp);
                    break;
                }
                default: sbuf_append(&b, &e, 1); break;
            }
        } else {
            sbuf_append(&b, &ch, 1);
        }
    }
    sbuf_free(&b);
    return NULL;
}

static bool j_skip_value(jcur_t *c, int depth) {
    if (depth > 64) return false;
    j_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        char *s = j_parse_string(c);
        free(s);
        return s != NULL;
    }
    if (ch == '{') {
        c->p++; j_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return true; }
        while (c->p < c->end) {
            char *k = j_parse_string(c);
            free(k);
            if (!k) return false;
            j_ws(c);
            if (c->p >= c->end || *c->p != ':') return false;
            c->p++;
            if (!j_skip_value(c, depth + 1)) return false;
            j_ws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            if (c->p < c->end && *c->p == '}') { c->p++; return true; }
            return false;
        }
        return false;
    }
    if (ch == '[') {
        c->p++; j_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return true; }
        while (c->p < c->end) {
            if (!j_skip_value(c, depth + 1)) return false;
            j_ws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            if (c->p < c->end && *c->p == ']') { c->p++; return true; }
            return false;
        }
        return false;
    }
    while (c->p < c->end && *c->p != ',' && *c->p != '}' && *c->p != ']' &&
           !isspace((unsigned char)*c->p)) {
        c->p++;
    }
    return true;
}

static bool j_parse_number(jcur_t *c, double *out) {
    j_ws(c);
    if (c->p >= c->end) return false;
    char tmp[64];
    size_t n = 0;
    while (c->p < c->end && n + 1 < sizeof(tmp) &&
           (isdigit((unsigned char)*c->p) || *c->p == '-' || *c->p == '+' ||
            *c->p == '.' || *c->p == 'e' || *c->p == 'E')) {
        tmp[n++] = *c->p++;
    }
    if (n == 0) return false;
    tmp[n] = '\0';
    *out = strtod(tmp, NULL);
    return true;
}

static bool j_parse_bool(jcur_t *c, bool *out) {
    j_ws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0)  { c->p += 4; *out = true; return true; }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; *out = false; return true; }
    return false;
}

/* ---- Parsed chat completion request ---- */
typedef struct owned_part {
    bool  is_image;
    char *text_or_uri;
} owned_part_t;

typedef struct owned_msg {
    char         *role;
    char         *content;
    char         *reasoning;
    owned_part_t *parts;
    size_t        n_parts;
} owned_msg_t;

typedef struct chat_req {
    owned_msg_t       *msgs;
    size_t             n_msgs;
    size_t             n_images;
    bool               img_error;
    char               img_err_msg[160];
    bool               stream;
    bool               has_enable_thinking;
    bool               enable_thinking;
    bool               has_effort;
    q4_think_effort_t  effort;
    bool               preserve_thinking;
    q4_gen_params_t    gp;
    char              *stop_owned[8];
} chat_req_t;

static void owned_msg_free_parts(owned_msg_t *m) {
    for (size_t j = 0; j < m->n_parts; j++) free(m->parts[j].text_or_uri);
    free(m->parts);
    m->parts = NULL;
    m->n_parts = 0u;
}

static void chat_req_free(chat_req_t *r) {
    for (size_t i = 0; i < r->n_msgs; i++) {
        free(r->msgs[i].role);
        free(r->msgs[i].content);
        free(r->msgs[i].reasoning);
        owned_msg_free_parts(&r->msgs[i]);
    }
    free(r->msgs);
    for (int i = 0; i < 8; i++) free(r->stop_owned[i]);
}

static bool msg_push_part(owned_msg_t *m, bool is_image, char *val) {
    if (!m || !val) { free(val); return false; }
    owned_part_t *np = (owned_part_t *)realloc(m->parts, (m->n_parts + 1u) * sizeof(owned_part_t));
    if (!np) { free(val); return false; }
    m->parts = np;
    m->parts[m->n_parts].is_image = is_image;
    m->parts[m->n_parts].text_or_uri = val;
    m->n_parts++;
    return true;
}

static char *parse_image_url_obj(jcur_t *c) {
    j_ws(c);
    if (c->p >= c->end) return NULL;
    if (*c->p == '"') return j_parse_string(c);
    if (*c->p != '{') { j_skip_value(c, 3); return NULL; }
    c->p++;
    char *url = NULL;
    while (c->p < c->end) {
        j_ws(c);
        if (*c->p == '}') { c->p++; break; }
        char *k = j_parse_string(c);
        if (!k) break;
        j_ws(c);
        if (c->p < c->end && *c->p == ':') c->p++;
        if (strcmp(k, "url") == 0) {
            free(url);
            url = j_parse_string(c);
        } else {
            j_skip_value(c, 4);
        }
        free(k);
        j_ws(c);
        if (c->p < c->end && *c->p == ',') c->p++;
    }
    return url;
}

static char *parse_msg_content_mm(jcur_t *c, owned_msg_t *m_out, chat_req_t *req_out) {
    j_ws(c);
    if (c->p >= c->end) return NULL;
    if (*c->p == '"') return j_parse_string(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return strdup(""); }
    if (*c->p == '[') {
        /* Parse OpenAI multimodal content array: text + image_url (data:image/...;base64,...) */
        c->p++;
        sbuf_t b = {0};
        j_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return strdup(""); }
        while (c->p < c->end) {
            j_ws(c);
            if (*c->p == '"') {
                char *s = j_parse_string(c);
                if (s) {
                    sbuf_puts(&b, s);
                    if (m_out) (void)msg_push_part(m_out, false, s);
                    else free(s);
                }
            } else if (*c->p == '{') {
                c->p++;
                char *ptype = NULL, *ptext = NULL, *purl = NULL;
                while (c->p < c->end) {
                    j_ws(c);
                    if (*c->p == '}') { c->p++; break; }
                    char *k = j_parse_string(c);
                    if (!k) break;
                    j_ws(c);
                    if (c->p < c->end && *c->p == ':') c->p++;
                    if (strcmp(k, "type") == 0) {
                        free(ptype); ptype = j_parse_string(c);
                    } else if (strcmp(k, "text") == 0) {
                        free(ptext); ptext = j_parse_string(c);
                    } else if (strcmp(k, "image_url") == 0) {
                        free(purl); purl = parse_image_url_obj(c);
                    } else {
                        j_skip_value(c, 2);
                    }
                    free(k);
                    j_ws(c);
                    if (c->p < c->end && *c->p == ',') c->p++;
                }
                if (purl && (!ptype || strcmp(ptype, "image_url") == 0)) {
                    /* Security: strictly allow data:image/<mime>;base64,... only (no local paths/HTTP) */
                    const char *comma = (strncasecmp(purl, "data:image/", 11) == 0) ? strchr(purl + 11, ',') : NULL;
                    bool valid_scheme = (comma != NULL && (size_t)(comma - purl) <= 128u &&
                                         comma - purl >= 7 && strncasecmp(comma - 7, ";base64", 7) == 0);
                    if (!valid_scheme) {
                        if (req_out && !req_out->img_error) {
                            req_out->img_error = true;
                            snprintf(req_out->img_err_msg, sizeof(req_out->img_err_msg),
                                     "Only data:image/<mime>;base64,... URIs are permitted (local paths and remote URLs disabled)");
                        }
                        free(purl);
                    } else if (strlen(comma + 1) > ((size_t)Q4_VIS_MAX_FILE_BYTES * 4u) / 3u + 16u) {
                        if (req_out && !req_out->img_error) {
                            req_out->img_error = true;
                            snprintf(req_out->img_err_msg, sizeof(req_out->img_err_msg),
                                     "Image payload exceeds 32 MiB limit");
                        }
                        free(purl);
                    } else if (req_out && req_out->n_images >= Q4_VIS_MAX_IMAGES_PER_REQ) {
                        if (!req_out->img_error) {
                            req_out->img_error = true;
                            snprintf(req_out->img_err_msg, sizeof(req_out->img_err_msg),
                                     "Too many images in request (max %u)", Q4_VIS_MAX_IMAGES_PER_REQ);
                        }
                        free(purl);
                    } else {
                        if (req_out) req_out->n_images++;
                        if (m_out) (void)msg_push_part(m_out, true, purl);
                        else free(purl);
                    }
                } else {
                    free(purl);
                }
                if (ptext) {
                    sbuf_puts(&b, ptext);
                    if (m_out) (void)msg_push_part(m_out, false, ptext);
                    else free(ptext);
                }
                free(ptype);
            } else {
                j_skip_value(c, 2);
            }
            j_ws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            if (c->p < c->end && *c->p == ']') { c->p++; break; }
            break;
        }
        return b.data ? b.data : strdup("");
    }
    j_skip_value(c, 2);
    return strdup("");
}

static char *parse_msg_content(jcur_t *c) {
    return parse_msg_content_mm(c, NULL, NULL);
}

static bool parse_chat_req(const char *body, size_t len,
                           const q4_http_config_t *hcfg,
                           chat_req_t *r) {
    memset(r, 0, sizeof(*r));
    q4_gen_params_default(&r->gp);
    r->gp.think_effort = hcfg->default_think;
    r->gp.spec_mode    = hcfg->default_spec;
    r->gp.draft_n      = hcfg->default_draft_n;
    if (hcfg->default_mtp_window > 0u) r->gp.mtp_window = hcfg->default_mtp_window;
    r->effort          = hcfg->default_think;
    r->preserve_thinking = true;

    jcur_t c = { body, body + len };
    j_ws(&c);
    if (c.p >= c.end || *c.p != '{') return false;
    c.p++;

    while (c.p < c.end) {
        j_ws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        char *key = j_parse_string(&c);
        if (!key) return false;
        j_ws(&c);
        if (c.p >= c.end || *c.p != ':') { free(key); return false; }
        c.p++;
        j_ws(&c);

        if (strcmp(key, "messages") == 0 && c.p < c.end && *c.p == '[') {
            c.p++;
            size_t cap = 0;
            while (c.p < c.end) {
                j_ws(&c);
                if (*c.p == ']') { c.p++; break; }
                if (*c.p != '{') { j_skip_value(&c, 1); }
                else {
                    c.p++;
                    owned_msg_t m = {0};
                    while (c.p < c.end) {
                        j_ws(&c);
                        if (*c.p == '}') { c.p++; break; }
                        char *mk = j_parse_string(&c);
                        if (!mk) break;
                        j_ws(&c);
                        if (c.p < c.end && *c.p == ':') c.p++;
                        if (strcmp(mk, "role") == 0) {
                            free(m.role); m.role = j_parse_string(&c);
                        } else if (strcmp(mk, "content") == 0) {
                            free(m.content); owned_msg_free_parts(&m);
                            m.content = parse_msg_content_mm(&c, &m, r);
                        } else if (strcmp(mk, "reasoning_content") == 0 || strcmp(mk, "reasoning") == 0) {
                            free(m.reasoning); m.reasoning = parse_msg_content(&c);
                        } else {
                            j_skip_value(&c, 2);
                        }
                        free(mk);
                        j_ws(&c);
                        if (c.p < c.end && *c.p == ',') c.p++;
                    }
                    if (r->n_msgs >= cap) {
                        cap = cap ? cap * 2 : 8;
                        owned_msg_t *nm = (owned_msg_t *)realloc(r->msgs, cap * sizeof(owned_msg_t));
                        if (!nm) { free(m.role); free(m.content); free(m.reasoning); owned_msg_free_parts(&m); free(key); return false; }
                        r->msgs = nm;
                    }
                    r->msgs[r->n_msgs++] = m;
                }
                j_ws(&c);
                if (c.p < c.end && *c.p == ',') c.p++;
            }
        } else if (strcmp(key, "stream") == 0) {
            bool b = false; if (j_parse_bool(&c, &b)) r->stream = b; else j_skip_value(&c, 1);
        } else if (strcmp(key, "enable_thinking") == 0) {
            bool b = false;
            if (j_parse_bool(&c, &b)) { r->has_enable_thinking = true; r->enable_thinking = b; }
            else j_skip_value(&c, 1);
        } else if (strcmp(key, "preserve_thinking") == 0) {
            bool b = true; if (j_parse_bool(&c, &b)) r->preserve_thinking = b; else j_skip_value(&c, 1);
        } else if (strcmp(key, "reasoning_effort") == 0) {
            char *v = j_parse_string(&c);
            if (v) {
                q4_think_effort_t ef;
                if (q4_think_from_str(v, &ef)) { r->effort = ef; r->has_effort = true; }
                free(v);
            } else j_skip_value(&c, 1);
        } else if (strcmp(key, "spec_mode") == 0 || strcmp(key, "spec") == 0) {
            char *v = j_parse_string(&c);
            if (v) { (void)q4_spec_from_str(v, &r->gp.spec_mode); free(v); }
            else j_skip_value(&c, 1);
        } else if (strcmp(key, "temperature") == 0) {
            double d = 1.0; if (j_parse_number(&c, &d)) r->gp.sample.temperature = (float)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "top_p") == 0) {
            double d = 0.95; if (j_parse_number(&c, &d)) r->gp.sample.top_p = (float)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "top_k") == 0) {
            double d = 20.0; if (j_parse_number(&c, &d)) r->gp.sample.top_k = (int32_t)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "min_p") == 0) {
            double d = 0.0; if (j_parse_number(&c, &d)) r->gp.sample.min_p = (float)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "repetition_penalty") == 0) {
            double d = 1.0; if (j_parse_number(&c, &d)) r->gp.sample.repetition_penalty = (float)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "presence_penalty") == 0) {
            double d = 0.0; if (j_parse_number(&c, &d)) r->gp.sample.presence_penalty = (float)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "thinking_budget") == 0) {
            double d = 0.0; if (j_parse_number(&c, &d) && d >= 0) r->gp.thinking_budget = (int32_t)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "max_tokens") == 0 || strcmp(key, "max_completion_tokens") == 0) {
            double d = 1024.0;
            if (j_parse_number(&c, &d) && d > 0) r->gp.max_tokens = (int32_t)d;
            else j_skip_value(&c, 1);
        } else if (strcmp(key, "draft_n") == 0) {
            double d = 0.0; if (j_parse_number(&c, &d)) r->gp.draft_n = (int32_t)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "seed") == 0) {
            double d = 0.0; if (j_parse_number(&c, &d) && d >= 0) r->gp.sample.seed = (uint64_t)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "stop") == 0) {
            if (c.p < c.end && *c.p == '"') {
                char *s = j_parse_string(&c);
                if (s && s[0] && r->gp.num_stop_strs < 8) {
                    r->stop_owned[r->gp.num_stop_strs] = s;
                    r->gp.stop_strs[r->gp.num_stop_strs++] = s;
                } else free(s);
            } else if (c.p < c.end && *c.p == '[') {
                c.p++;
                while (c.p < c.end) {
                    j_ws(&c);
                    if (*c.p == ']') { c.p++; break; }
                    char *s = j_parse_string(&c);
                    if (s && s[0] && r->gp.num_stop_strs < 8) {
                        r->stop_owned[r->gp.num_stop_strs] = s;
                        r->gp.stop_strs[r->gp.num_stop_strs++] = s;
                    } else free(s);
                    j_ws(&c);
                    if (c.p < c.end && *c.p == ',') c.p++;
                }
            } else j_skip_value(&c, 1);
        } else {
            if (!j_skip_value(&c, 1)) { free(key); return false; }
        }
        free(key);
        j_ws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }

    if (r->has_enable_thinking && !r->enable_thinking) {
        r->gp.think_effort = Q4_THINK_OFF;
    } else if (r->has_effort) {
        r->gp.think_effort = r->effort;
    } else if (r->has_enable_thinking && r->enable_thinking && r->gp.think_effort == Q4_THINK_OFF) {
        r->gp.think_effort = Q4_THINK_LOW;
    }
    return r->n_msgs > 0;
}

/* ---- Socket send helpers ---- */
static bool send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t r = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)r;
    }
    return true;
}

static void send_http_resp(int fd, int status, const char *status_txt,
                           const char *ctype, const void *body, size_t blen) {
    char hdr[512];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 %d %s\r\n"
                      "Content-Type: %s\r\n"
                      "Content-Length: %zu\r\n"
                      "Access-Control-Allow-Origin: *\r\n"
                      "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                      "Cache-Control: no-cache\r\n"
                      "Connection: close\r\n\r\n",
                      status, status_txt, ctype, blen);
    if (hn > 0) (void)send_all(fd, hdr, (size_t)hn);
    if (body && blen > 0) (void)send_all(fd, body, blen);
}

static void format_timings_json(sbuf_t *b, const q4_turn_timings_t *t,
                                const char *backend, bool busy, uint32_t power_mode) {
    char tmp[1664];
    snprintf(tmp, sizeof(tmp),
             "{\"read_tok_s\":%.2f,\"prompt_tokens\":%u,\"prompt_s\":%.4f,"
             "\"write_tok_s\":%.2f,\"zero_miss_tok_s\":%.2f,\"miss_stall_s\":%.4f,"
             "\"gen_tokens\":%u,\"gen_s\":%.4f,"
             "\"spec_mode\":\"%s\",\"spec_steps\":%llu,\"spec_proposed\":%llu,"
             "\"spec_accepted\":%llu,\"spec_accept_pct\":%.1f,\"spec_al\":%.3f,"
             "\"cache_hit_pct\":%.2f,\"t1_hit_pct\":%.2f,\"t2_hit_pct\":%.2f,"
             "\"cache_hits\":%llu,\"t1_hits\":%llu,\"t2_hits\":%llu,\"cache_misses\":%llu,"
             "\"cache_slots_used\":%u,\"cache_slots_total\":%u,"
             "\"t2_slots_used\":%u,\"t2_slots_total\":%u,"
             "\"engram_ram_mb\":%.2f,\"engram_o_direct\":%s,\"engram_ufs_mb\":%.2f,"
             "\"expert_ufs_mb\":%.2f,\"vm_rss_mb\":%.1f,\"dma_buf_mb\":%.1f,"
             "\"dma_buf_t1_mb\":%.1f,\"dma_buf_t2_mb\":%.1f,\"mem_avail_mb\":%.1f,"
             "\"rpcmem_mb\":%.1f,\"vtcm_mb\":%.1f,\"thermal_c\":%.1f,"
             "\"quant_profile\":\"%s\",\"kv_fmt\":\"%s\","
             "\"power_mode\":\"%s\",\"busy\":%s,\"backend\":\"%s\"}",
             t->read_tok_s, t->prompt_tokens, t->prompt_s,
             t->write_tok_s, t->zero_miss_tok_s, t->miss_stall_s,
             t->gen_tokens, t->gen_s,
             t->spec_mode[0] ? t->spec_mode : "mtp",
             (unsigned long long)t->spec_steps,
             (unsigned long long)t->spec_proposed,
             (unsigned long long)t->spec_accepted,
             t->spec_accept_pct, t->spec_al,
             t->cache_hit_pct, t->t1_hit_pct, t->t2_hit_pct,
             (unsigned long long)t->cache_hits,
             (unsigned long long)t->t1_hits,
             (unsigned long long)t->t2_hits,
             (unsigned long long)t->cache_misses,
             t->cache_slots_used, t->cache_slots_total,
             t->t2_slots_used, t->t2_slots_total,
             t->engram_ram_mb, t->engram_o_direct ? "true" : "false", t->engram_ufs_mb,
             t->expert_ufs_mb, t->vm_rss_mb, t->dma_buf_mb,
             t->dma_buf_t1_mb, t->dma_buf_t2_mb, t->mem_avail_mb,
             t->rpcmem_mb, t->vtcm_mb, t->thermal_c,
             t->quant_profile[0] ? t->quant_profile : "Harmony-Quant",
             t->kv_fmt[0] ? t->kv_fmt : "int8",
             power_mode ? "turbo" : "idle",
             busy ? "true" : "false",
             backend ? backend : "cpu-ref");
    sbuf_puts(b, tmp);
}

/* ---- Server state ---- */
struct q4_http_server {
    q4_engine_t     *eng;
    q4_http_config_t cfg;
    char             host_copy[128];
    char             model_copy[128];
    int              listen_fd;
    uint16_t         bound_port;
    _Atomic bool     stop;
    pthread_mutex_t  gen_mu; /* serializes generation while /api/stats stays instant */
    _Atomic uint64_t req_seq;
};

typedef struct sse_cb_ctx {
    int         fd;
    const char *model;
    const char *backend;
    char        id[48];
    long        created;
    uint32_t    emitted;
    bool        ok;
    bool        stream;
    sbuf_t      acc_reason;
    sbuf_t      acc_content;
} sse_cb_ctx_t;

static bool chat_token_cb(void *user, int32_t token_id, int kind,
                          const char *delta, size_t len,
                          const q4_turn_timings_t *tm) {
    (void)token_id;
    sse_cb_ctx_t *sc = (sse_cb_ctx_t *)user;
    if (kind == 0 || len == 0) return true;

    if (!sc->stream) {
        if (kind == 1) sbuf_append(&sc->acc_reason, delta, len);
        else           sbuf_append(&sc->acc_content, delta, len);
        return true;
    }

    sbuf_t b = {0};
    char head[256];
    snprintf(head, sizeof(head),
             "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
             "\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{",
             sc->id, sc->created, sc->model);
    sbuf_puts(&b, head);
    if (kind == 1) {
        sbuf_puts(&b, "\"reasoning_content\":");
        sbuf_json_str(&b, delta, len);
    } else {
        sbuf_puts(&b, "\"content\":");
        sbuf_json_str(&b, delta, len);
    }
    sbuf_puts(&b, "},\"finish_reason\":null}]");
    sc->emitted++;
    if (tm && (sc->emitted == 1 || (sc->emitted & 3u) == 0)) {
        sbuf_puts(&b, ",\"timings\":");
        format_timings_json(&b, tm, sc->backend, true, 1u);
    }
    sbuf_puts(&b, "}\n\n");
    sc->ok = send_all(sc->fd, b.data, b.len);
    sbuf_free(&b);
    return sc->ok;
}

static const char *finish_str(q4_finish_reason_t r) {
    switch (r) {
        case Q4_FINISH_STOP:   return "stop";
        case Q4_FINISH_LENGTH: return "length";
        case Q4_FINISH_ABORT:  return "stop";
        default:               return "stop";
    }
}

static void handle_chat(q4_http_server_t *srv, int fd, const char *body, size_t blen) {
    chat_req_t req;
    if (!parse_chat_req(body, blen, &srv->cfg, &req)) {
        const char *err = "{\"error\":{\"message\":\"Invalid JSON or empty messages array\",\"type\":\"invalid_request_error\"}}";
        send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
        chat_req_free(&req);
        return;
    }

    if (req.img_error) {
        char ebuf[256];
        snprintf(ebuf, sizeof(ebuf),
                 "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}",
                 req.img_err_msg);
        send_http_resp(fd, 400, "Bad Request", "application/json", ebuf, strlen(ebuf));
        chat_req_free(&req);
        return;
    }

    q4_vis_emb_t  vis_embs[Q4_VIS_MAX_IMAGES_PER_REQ];
    q4_vis_span_t vis_spans[Q4_VIS_MAX_IMAGES_PER_REQ];
    uint32_t      n_vis = 0u;
    memset(vis_embs, 0, sizeof(vis_embs));
    memset(vis_spans, 0, sizeof(vis_spans));
    if (req.n_images > 0u) {
        const char *vp = q4_engine_vision_path(srv->eng);
        if (!vp) {
            const char *err = "{\"error\":{\"message\":\"Vision model not configured; start server with --vision <model.q4v>\",\"type\":\"invalid_request_error\"}}";
            send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
            chat_req_free(&req);
            return;
        }
        q4_vis_encode_opts_t vopts;
        q4_engine_vision_opts(srv->eng, &vopts);
        for (size_t i = 0; i < req.n_msgs; i++) {
            for (size_t j = 0; j < req.msgs[i].n_parts; j++) {
                if (!req.msgs[i].parts[j].is_image) continue;
                q4_vis_image_t img;
                if (q4_vis_decode_data_uri(req.msgs[i].parts[j].text_or_uri, Q4_VIS_MAX_FILE_BYTES, &img) != 0) {
                    for (uint32_t k = 0; k < n_vis; k++) q4_vis_emb_free(&vis_embs[k]);
                    chat_req_free(&req);
                    const char *err = "{\"error\":{\"message\":\"Failed to decode image data URI (supported: PNG, baseline JPEG, BMP, PPM/PGM)\",\"type\":\"invalid_request_error\"}}";
                    send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
                    return;
                }
                int erc = q4_vis_encode_rgb(vp, img.rgb, img.w, img.h, &vopts, &vis_embs[n_vis]);
                q4_vis_image_free(&img);
                if (erc != 0) {
                    for (uint32_t k = 0; k < n_vis; k++) q4_vis_emb_free(&vis_embs[k]);
                    chat_req_free(&req);
                    const char *err = "{\"error\":{\"message\":\"Vision encoder failed on input image\",\"type\":\"server_error\"}}";
                    send_http_resp(fd, 500, "Internal Server Error", "application/json", err, strlen(err));
                    return;
                }
                vis_spans[n_vis].grid_t = vis_embs[n_vis].grid_t;
                vis_spans[n_vis].grid_y = vis_embs[n_vis].grid_y;
                vis_spans[n_vis].grid_x = vis_embs[n_vis].grid_x;
                vis_spans[n_vis].emb    = vis_embs[n_vis].data;
                n_vis++;
            }
        }
    }

    q4_tokenizer_t *tok = q4_engine_tokenizer(srv->eng);
    int32_t *prompt_ids = NULL;
    int32_t n_prompt = 0;
    if (n_vis == 0u) {
        q4_chat_msg_t *cmsgs = (q4_chat_msg_t *)calloc(req.n_msgs, sizeof(q4_chat_msg_t));
        if (!cmsgs) {
            chat_req_free(&req);
            send_http_resp(fd, 500, "Internal Server Error", "application/json", "{}", 2);
            return;
        }
        for (size_t i = 0; i < req.n_msgs; i++) {
            cmsgs[i].role              = req.msgs[i].role ? req.msgs[i].role : "user";
            cmsgs[i].content           = req.msgs[i].content;
            cmsgs[i].reasoning_content = req.msgs[i].reasoning;
        }
        n_prompt = q4_tok_apply_chat_template(
            tok, cmsgs, req.n_msgs, req.gp.think_effort, req.preserve_thinking, true, &prompt_ids);
        free(cmsgs);
    } else {
        /* Multimodal tokenization: preserve exact interleaved text / <|vision_start|><|image_pad|>xM<|vision_end|> */
        size_t pcap = 256u, plen = 0u;
        prompt_ids = (int32_t *)malloc(pcap * sizeof(int32_t));
        uint32_t vi = 0u;
        bool tok_ok = (prompt_ids != NULL);
        #define PUSH_TID(V) do { \
            if (plen >= pcap) { \
                size_t _nc = pcap * 2u; \
                int32_t *_nb = (int32_t *)realloc(prompt_ids, _nc * sizeof(int32_t)); \
                if (!_nb) { tok_ok = false; break; } \
                prompt_ids = _nb; pcap = _nc; \
            } \
            prompt_ids[plen++] = (int32_t)(V); \
        } while (0)
        for (size_t i = 0; i < req.n_msgs && tok_ok; i++) {
            const char *role = req.msgs[i].role ? req.msgs[i].role : "user";
            bool has_img_part = false;
            for (size_t j = 0; j < req.msgs[i].n_parts; j++) {
                if (req.msgs[i].parts[j].is_image) { has_img_part = true; break; }
            }
            if (!has_img_part) {
                q4_chat_msg_t one = { role, req.msgs[i].content, req.msgs[i].reasoning };
                int32_t *sub = NULL;
                int32_t ns = q4_tok_apply_chat_template(tok, &one, 1u, req.gp.think_effort, req.preserve_thinking, false, &sub);
                if (ns > 0 && sub) {
                    for (int32_t k = 0; k < ns && tok_ok; k++) PUSH_TID(sub[k]);
                }
                free(sub);
            } else {
                q4_chat_msg_t ma = { role, "A", NULL }, mb = { role, "B", NULL };
                int32_t *pa = NULL, *pb = NULL;
                int32_t na = q4_tok_apply_chat_template(tok, &ma, 1u, req.gp.think_effort, false, false, &pa);
                int32_t nb = q4_tok_apply_chat_template(tok, &mb, 1u, req.gp.think_effort, false, false, &pb);
                int32_t pre = 0;
                while (pre < na && pre < nb && pa[pre] == pb[pre]) pre++;
                int32_t suf = 0;
                while (suf < na - pre && suf < nb - pre && pa[na - 1 - suf] == pb[nb - 1 - suf]) suf++;
                for (int32_t k = 0; k < pre && tok_ok; k++) PUSH_TID(pa[k]);
                for (size_t j = 0; j < req.msgs[i].n_parts && tok_ok; j++) {
                    if (req.msgs[i].parts[j].is_image && vi < n_vis) {
                        uint32_t m_cnt = vis_embs[vi++].n_tokens;
                        PUSH_TID(Q4_VIS_TOK_VISION_START);
                        for (uint32_t m = 0u; m < m_cnt && tok_ok; m++) PUSH_TID(Q4_VIS_TOK_IMAGE_PAD);
                        PUSH_TID(Q4_VIS_TOK_VISION_END);
                    } else if (!req.msgs[i].parts[j].is_image && req.msgs[i].parts[j].text_or_uri[0]) {
                        const char *ts = req.msgs[i].parts[j].text_or_uri;
                        size_t tl = strlen(ts);
                        int32_t need = q4_tok_encode(tok, ts, tl, false, NULL, 0);
                        if (need > 0) {
                            int32_t *tb = (int32_t *)malloc((size_t)need * sizeof(int32_t));
                            if (!tb) { tok_ok = false; break; }
                            q4_tok_encode(tok, ts, tl, false, tb, need);
                            for (int32_t k = 0; k < need && tok_ok; k++) PUSH_TID(tb[k]);
                            free(tb);
                        }
                    }
                }
                for (int32_t k = na - suf; k < na && tok_ok; k++) PUSH_TID(pa[k]);
                free(pa); free(pb);
            }
        }
        /* Append assistant generation prompt suffix matching q4_tok_apply_chat_template */
        if (tok_ok) {
            q4_chat_msg_t dummy = { "user", "X", NULL };
            int32_t *p0 = NULL, *p1 = NULL;
            int32_t n0 = q4_tok_apply_chat_template(tok, &dummy, 1u, req.gp.think_effort, req.preserve_thinking, false, &p0);
            int32_t n1 = q4_tok_apply_chat_template(tok, &dummy, 1u, req.gp.think_effort, req.preserve_thinking, true,  &p1);
            if (n0 >= 0 && n1 > n0 && p1) {
                for (int32_t k = n0; k < n1 && tok_ok; k++) PUSH_TID(p1[k]);
            }
            free(p0); free(p1);
        }
        #undef PUSH_TID
        if (!tok_ok || vi != n_vis) { free(prompt_ids); prompt_ids = NULL; n_prompt = -1; }
        else n_prompt = (int32_t)plen;
        req.gp.vis_spans   = vis_spans;
        req.gp.n_vis_spans = n_vis;
    }

    if (n_prompt <= 0 || !prompt_ids) {
        for (uint32_t k = 0; k < n_vis; k++) q4_vis_emb_free(&vis_embs[k]);
        chat_req_free(&req);
        const char *err = "{\"error\":{\"message\":\"Failed to tokenize messages\"}}";
        send_http_resp(fd, 500, "Internal Server Error", "application/json", err, strlen(err));
        return;
    }

    pthread_mutex_lock(&srv->gen_mu);
    /* Tandem wake (#72/#83): restore MAX turbo DCVS corner before active generation */
    q4_engine_touch_activity(srv->eng);
    const q4_hw_info_t *hw = q4_engine_hw_info(srv->eng);

    sse_cb_ctx_t sc;
    memset(&sc, 0, sizeof(sc));
    sc.fd      = fd;
    sc.model   = srv->model_copy;
    sc.backend = hw ? hw->backend : "cpu-ref";
    sc.created = (long)time(NULL);
    sc.ok      = true;
    sc.stream  = req.stream;
    uint64_t seq = atomic_fetch_add_explicit(&srv->req_seq, 1, memory_order_relaxed) + 1;
    snprintf(sc.id, sizeof(sc.id), "chatcmpl-q4-%llu", (unsigned long long)seq);

    if (req.stream) {
        const char *shdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        sc.ok = send_all(fd, shdr, strlen(shdr));
    }

    uint32_t n_gen = 0;
    q4_turn_timings_t tm;
    memset(&tm, 0, sizeof(tm));
    q4_finish_reason_t fr = Q4_FINISH_ABORT;
    if (sc.ok) {
        fr = q4_generate(srv->eng, prompt_ids, (uint32_t)n_prompt, &req.gp,
                         chat_token_cb, &sc, NULL, &n_gen, &tm);
    }
    for (uint32_t k = 0; k < n_vis; k++) q4_vis_emb_free(&vis_embs[k]);

    if (req.stream && sc.ok) {
        sbuf_t endb = {0};
        char tail[512];
        snprintf(tail, sizeof(tail),
                 "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                 "\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                 "\"delta\":{},\"finish_reason\":\"%s\"}],"
                 "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%u,\"total_tokens\":%u},"
                 "\"timings\":",
                 sc.id, sc.created, srv->model_copy, finish_str(fr),
                 n_prompt, n_gen, (uint32_t)n_prompt + n_gen);
        sbuf_puts(&endb, tail);
        format_timings_json(&endb, &tm, sc.backend, false, q4_engine_get_power_mode(srv->eng));
        sbuf_puts(&endb, "}\n\ndata: [DONE]\n\n");
        (void)send_all(fd, endb.data, endb.len);
        sbuf_free(&endb);
    } else if (!req.stream) {
        sbuf_t resp = {0};
        char head[320];
        snprintf(head, sizeof(head),
                 "{\"id\":\"%s\",\"object\":\"chat.completion\","
                 "\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                 "\"message\":{\"role\":\"assistant\",\"content\":",
                 sc.id, sc.created, srv->model_copy);
        sbuf_puts(&resp, head);
        sbuf_json_str(&resp, sc.acc_content.data ? sc.acc_content.data : "", sc.acc_content.len);
        if (sc.acc_reason.len > 0) {
            sbuf_puts(&resp, ",\"reasoning_content\":");
            sbuf_json_str(&resp, sc.acc_reason.data, sc.acc_reason.len);
        }
        char tail[256];
        snprintf(tail, sizeof(tail),
                 "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,"
                 "\"completion_tokens\":%u,\"total_tokens\":%u},\"timings\":",
                 finish_str(fr), n_prompt, n_gen, (uint32_t)n_prompt + n_gen);
        sbuf_puts(&resp, tail);
        format_timings_json(&resp, &tm, sc.backend, false, q4_engine_get_power_mode(srv->eng));
        sbuf_puts(&resp, "}");
        send_http_resp(fd, 200, "OK", "application/json; charset=utf-8", resp.data, resp.len);
        sbuf_free(&resp);
    }

    q4_engine_touch_activity(srv->eng);
    pthread_mutex_unlock(&srv->gen_mu);
    sbuf_free(&sc.acc_reason);
    sbuf_free(&sc.acc_content);
    free(prompt_ids);
    chat_req_free(&req);
}

typedef struct conn_arg {
    q4_http_server_t *srv;
    int fd;
} conn_arg_t;

static void *conn_thread(void *p) {
    conn_arg_t *ca = (conn_arg_t *)p;
    q4_http_server_t *srv = ca->srv;
    int fd = ca->fd;
    free(ca);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv = { 10, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    /* Read HTTP headers + Content-Length body (cap at 64 MiB for 1M-context prompts) */
    const size_t MAX_REQ = 64u * 1024u * 1024u;
    size_t cap = 8192, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(fd); return NULL; }

    char *hdr_end = NULL;
    size_t content_len = 0;
    while (len < MAX_REQ) {
        if (len + 4096 >= cap) {
            size_t nc = cap * 2;
            if (nc > MAX_REQ) nc = MAX_REQ;
            char *nb = (char *)realloc(buf, nc + 1);
            if (!nb) { free(buf); close(fd); return NULL; }
            buf = nb; cap = nc;
        }
        ssize_t r = recv(fd, buf + len, cap - len, 0);
        if (r <= 0) break;
        len += (size_t)r;
        buf[len] = '\0';
        if (!hdr_end) {
            hdr_end = strstr(buf, "\r\n\r\n");
            if (hdr_end) {
                /* Scan case-insensitive Content-Length */
                const char *h = buf;
                while (h < hdr_end) {
                    if (strncasecmp(h, "Content-Length:", 15) == 0) {
                        content_len = (size_t)strtoull(h + 15, NULL, 10);
                        break;
                    }
                    const char *nl = strstr(h, "\r\n");
                    if (!nl) break;
                    h = nl + 2;
                }
                if (content_len > MAX_REQ) {
                    send_http_resp(fd, 413, "Payload Too Large", "application/json", "{}", 2);
                    free(buf); close(fd); return NULL;
                }
            }
        }
        if (hdr_end) {
            size_t hbytes = (size_t)(hdr_end - buf) + 4;
            if (len >= hbytes + content_len) break;
        }
    }

    if (!hdr_end) { free(buf); close(fd); return NULL; }

    char method[16] = {0}, path[256] = {0};
    if (sscanf(buf, "%15s %255s", method, path) != 2) {
        free(buf); close(fd); return NULL;
    }
    char *q = strchr(path, '?');
    if (q) *q = '\0';

    const char *body = hdr_end + 4;
    size_t have_body = len - (size_t)(body - buf);
    if (have_body > content_len) have_body = content_len;

    if (strcmp(method, "OPTIONS") == 0) {
        send_http_resp(fd, 204, "No Content", "text/plain", "", 0);
    } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0)) {
        send_http_resp(fd, 200, "OK", "text/html; charset=utf-8",
                       q4_web_index_html, q4_web_index_html_len);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        q4_turn_timings_t ht; bool busy = false;
        q4_engine_get_live_timings(srv->eng, &ht, &busy);
        q4_sys_info_t si; q4_read_sys_info(&si);
        const q4_hw_info_t *hw = q4_engine_hw_info(srv->eng);
        q4_engram_ctx_t *eg = q4_engine_engram(srv->eng);
        double ple_mb = 0.0;
        if (eg) { q4_engram_stats_t egs; q4_engram_get_stats(eg, &egs); ple_mb = egs.cache_ram_mb; }
        char hjson[512];
        snprintf(hjson, sizeof(hjson),
                 "{\"status\":\"ok\",\"backend\":\"%s\",\"model\":\"%s\","
                 "\"busy\":%s,\"vision\":%s,\"ple_cache_mb\":%.1f,"
                 "\"vm_rss_mb\":%.1f,\"mem_avail_mb\":%.1f}",
                 hw ? hw->backend : "cpu-ref",
                 srv->model_copy[0] ? srv->model_copy : "qwen4-35b-a3b",
                 busy ? "true" : "false",
                 q4_engine_vision_path(srv->eng) ? "true" : "false",
                 ple_mb, si.vm_rss_mb, si.mem_avail_mb);
        send_http_resp(fd, 200, "OK", "application/json", hjson, strlen(hjson));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        char mjson[512];
        snprintf(mjson, sizeof(mjson),
                 "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                 "\"created\":1765065600,\"owned_by\":\"q4-rm11-npu\"}]}",
                 srv->model_copy);
        send_http_resp(fd, 200, "OK", "application/json", mjson, strlen(mjson));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/stats") == 0) {
        q4_turn_timings_t t;
        bool busy = false;
        q4_engine_get_live_timings(srv->eng, &t, &busy);
        q4_sys_info_t si;
        q4_read_sys_info(&si);
        t.vm_rss_mb    = si.vm_rss_mb;
        t.mem_avail_mb = si.mem_avail_mb;
        t.thermal_c    = si.thermal_c;
        const q4_hw_info_t *hw = q4_engine_hw_info(srv->eng);
        if (hw) {
            t.dma_buf_mb    = (double)hw->dma_buf_total_bytes / (1024.0 * 1024.0);
            t.dma_buf_t1_mb = (double)hw->dma_buf_t1_bytes / (1024.0 * 1024.0);
            t.dma_buf_t2_mb = (double)hw->dma_buf_t2_bytes / (1024.0 * 1024.0);
            t.rpcmem_mb     = (double)hw->rpcmem_total_bytes / (1024.0 * 1024.0);
            t.vtcm_mb       = (double)hw->vtcm_bytes / (1024.0 * 1024.0);
            if (!t.quant_profile[0] && hw->quant_profile[0]) {
                snprintf(t.quant_profile, sizeof(t.quant_profile), "%s", hw->quant_profile);
            }
            if (!t.kv_fmt[0]) {
                snprintf(t.kv_fmt, sizeof(t.kv_fmt), "%s", q4_kv_fmt_to_str(hw->kv_format));
            }
        }
        q4_engram_ctx_t *eg = q4_engine_engram(srv->eng);
        if (eg) {
            q4_engram_stats_t egs;
            q4_engram_get_stats(eg, &egs);
            t.engram_ram_mb   = egs.cache_ram_mb;
            t.engram_o_direct = egs.o_direct_active;
            t.engram_ufs_mb   = (double)egs.ufs_bytes_read / (1024.0 * 1024.0);
        } else {
            t.engram_o_direct = true;
        }
        sbuf_t b = {0};
        format_timings_json(&b, &t, hw ? hw->backend : "cpu-ref", busy,
                            q4_engine_get_power_mode(srv->eng));
        send_http_resp(fd, 200, "OK", "application/json", b.data, b.len);
        sbuf_free(&b);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/abort") == 0) {
        q4_engine_request_abort(srv->eng);
        const char *ok = "{\"aborted\":true}";
        send_http_resp(fd, 200, "OK", "application/json", ok, strlen(ok));
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
        handle_chat(srv, fd, body, have_body);
    } else {
        const char *nf = "{\"error\":{\"message\":\"Not found\"}}";
        send_http_resp(fd, 404, "Not Found", "application/json", nf, strlen(nf));
    }

    free(buf);
    close(fd);
    return NULL;
}

int q4_http_extract_image_uris(const char *json_body, size_t json_len,
                               char ***out_uris, size_t *out_count,
                               char **out_concat_text) {
    if (!json_body || !out_uris || !out_count) return -1;
    *out_uris = NULL; *out_count = 0u;
    if (out_concat_text) *out_concat_text = NULL;
    q4_http_config_t hc; memset(&hc, 0, sizeof(hc));
    chat_req_t req;
    if (!parse_chat_req(json_body, json_len, &hc, &req) || req.img_error) {
        chat_req_free(&req);
        return -1;
    }
    sbuf_t tb = {0};
    char **uris = req.n_images ? (char **)calloc(req.n_images, sizeof(char *)) : NULL;
    size_t ui = 0u;
    for (size_t i = 0; i < req.n_msgs; i++) {
        if (req.msgs[i].content) sbuf_puts(&tb, req.msgs[i].content);
        for (size_t j = 0; j < req.msgs[i].n_parts; j++) {
            if (req.msgs[i].parts[j].is_image && uris && ui < req.n_images) {
                uris[ui++] = strdup(req.msgs[i].parts[j].text_or_uri);
            }
        }
    }
    chat_req_free(&req);
    *out_uris = uris;
    *out_count = ui;
    if (out_concat_text) *out_concat_text = tb.data ? tb.data : strdup("");
    else sbuf_free(&tb);
    return 0;
}

q4_http_server_t *q4_http_start(q4_engine_t *eng, const q4_http_config_t *cfg) {
    if (!eng) return NULL;
    q4_http_server_t *srv = (q4_http_server_t *)calloc(1, sizeof(*srv));
    if (!srv) return NULL;
    srv->eng = eng;
    srv->listen_fd = -1;
    pthread_mutex_init(&srv->gen_mu, NULL);
    atomic_init(&srv->stop, false);
    atomic_init(&srv->req_seq, 0);

    if (cfg) srv->cfg = *cfg;
    snprintf(srv->host_copy, sizeof(srv->host_copy), "%s",
             (cfg && cfg->host && cfg->host[0]) ? cfg->host : "127.0.0.1");
    if (cfg && cfg->model_name && cfg->model_name[0]) {
        snprintf(srv->model_copy, sizeof(srv->model_copy), "%s", cfg->model_name);
    } else {
        const q4_hw_info_t *hw = q4_engine_hw_info(eng);
        if (hw && hw->quant_profile[0]) {
            char slug[64];
            size_t j = 0u;
            for (size_t i = 0u; hw->quant_profile[i] && j + 1u < sizeof(slug); i++) {
                char c = hw->quant_profile[i];
                if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                else if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_')) c = '-';
                slug[j++] = c;
            }
            slug[j] = '\0';
            snprintf(srv->model_copy, sizeof(srv->model_copy), "qwen4-35b-a3b-%s", slug);
        } else {
            snprintf(srv->model_copy, sizeof(srv->model_copy), "qwen4-35b-a3b");
        }
    }
    srv->cfg.host = srv->host_copy;
    srv->cfg.model_name = srv->model_copy;

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { q4_http_destroy(srv); return NULL; }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg ? cfg->port : 8080);
    if (inet_pton(AF_INET, srv->host_copy, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 32) != 0) {
        close(fd);
        q4_http_destroy(srv);
        return NULL;
    }

    socklen_t alen = sizeof(addr);
    if (getsockname(fd, (struct sockaddr *)&addr, &alen) == 0) {
        srv->bound_port = ntohs(addr.sin_port);
    }
    srv->listen_fd = fd;
    return srv;
}

uint16_t q4_http_port(const q4_http_server_t *srv) {
    return srv ? srv->bound_port : 0;
}

int q4_http_serve_blocking(q4_http_server_t *srv) {
    if (!srv || srv->listen_fd < 0) return -1;
    while (!atomic_load_explicit(&srv->stop, memory_order_acquire) && !q4_signal_stop_requested()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv->listen_fd, &rfds);
        struct timeval tv = { 0, 200000 }; /* 200ms poll for clean SIGINT shutdown */
        int sr = select(srv->listen_fd + 1, &rfds, NULL, NULL, &tv);
        if (sr <= 0) {
            if (sr < 0 && errno != EINTR) break;
            /* Tandem idle DCVS release (#72/#83): drop power corner when idle past timeout */
            if (srv->cfg.idle_power_ms > 0 && pthread_mutex_trylock(&srv->gen_mu) == 0) {
                (void)q4_engine_check_idle_power(srv->eng, srv->cfg.idle_power_ms);
                pthread_mutex_unlock(&srv->gen_mu);
            }
            continue;
        }
        int cfd = accept(srv->listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            break;
        }
        conn_arg_t *ca = (conn_arg_t *)malloc(sizeof(*ca));
        if (!ca) { close(cfd); continue; }
        ca->srv = srv;
        ca->fd  = cfd;
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, conn_thread, ca) != 0) {
            free(ca);
            close(cfd);
        }
        pthread_attr_destroy(&attr);
    }
    return 0;
}

void q4_http_stop(q4_http_server_t *srv) {
    if (!srv) return;
    atomic_store_explicit(&srv->stop, true, memory_order_release);
    q4_engine_request_abort(srv->eng);
    if (srv->listen_fd >= 0) {
        shutdown(srv->listen_fd, SHUT_RDWR);
    }
}

void q4_http_destroy(q4_http_server_t *srv) {
    if (!srv) return;
    if (srv->listen_fd >= 0) close(srv->listen_fd);
    pthread_mutex_destroy(&srv->gen_mu);
    free(srv);
}
