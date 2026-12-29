/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_perf_state.h - Cross-Engine Typed [q4:perf] Fast-Path Telemetry & Strict Gate
 *
 * Clean-room C11 header-only helper shared across Harmony Engine pillars
 * (LLM, Image, Voice, OCR). Records ON or OFF(<typed_reason>) for critical
 * NPU/HVX/HMX/NEON fast paths and emits one structured summary line per run
 * with ZERO hot-loop overhead (no per-token syscalls, atomics, or getenv()).
 *
 * When HARMONY_STRICT_FASTPATH=1 (cached once at init) or --strict-fastpath
 * is active, any unexpected slow-path degradation causes
 * q4_perf_state_emit_and_check() to return -1 instead of silently degrading.
 */
#ifndef Q4_PERF_STATE_H
#define Q4_PERF_STATE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum q4_perf_pillar {
    Q4_PERF_PILLAR_LLM   = 0,
    Q4_PERF_PILLAR_IMAGE = 1,
    Q4_PERF_PILLAR_VOICE = 2,
    Q4_PERF_PILLAR_OCR   = 3,
    Q4_PERF_PILLAR_COUNT = 4
} q4_perf_pillar_t;

typedef enum q4_perf_path_id {
    Q4_PERF_HMX_MOE           = 0,
    Q4_PERF_HMX_DENSE         = 1,
    Q4_PERF_HVX_PLAIN8        = 2,
    Q4_PERF_IOCOHERENT_NOSYNC = 3,
    Q4_PERF_DF2_FRSPEC        = 4,
    Q4_PERF_PDLRU_GSP         = 5,
    Q4_PERF_IMG_ETN2_HMX      = 6,
    Q4_PERF_IMG_OCL_BIN_CACHE = 7,
    Q4_PERF_VOICE_SMMLA       = 8,
    Q4_PERF_PATH_COUNT        = 9
} q4_perf_path_id_t;

typedef enum q4_perf_reason {
    Q4_PERF_ON                        = 0,
    Q4_PERF_OFF_NOT_APPLICABLE        = 1,
    Q4_PERF_OFF_USER_FLAG             = 2,
    Q4_PERF_OFF_CPU_REF               = 3,
    Q4_PERF_OFF_HW_UNSUPPORTED        = 4,
    Q4_PERF_OFF_SHAPE_UNSUPPORTED     = 5,
    Q4_PERF_OFF_MISSING_SIDECAR       = 6,
    /* Unexpected slow-path degradation reasons (trigger [q4:perf:warn] and --strict-fastpath): */
    Q4_PERF_OFF_ROT_IN_REJECT         = 7,
    Q4_PERF_OFF_DMABUF_SYNC_FALLBACK  = 8,
    Q4_PERF_OFF_SCALAR_FALLBACK       = 9,
    Q4_PERF_OFF_CACHE_MISS_INIT       = 10,
    Q4_PERF_OFF_ERROR                 = 11,
    Q4_PERF_ON_AUTO_CANARY            = 12
} q4_perf_reason_t;

typedef struct q4_perf_state {
    q4_perf_pillar_t pillar;
    q4_perf_reason_t reasons[Q4_PERF_PATH_COUNT];
    uint64_t         scalar_fallbacks;
    uint64_t         tile32_scalar_fallbacks;
    uint64_t         rot_in_rejects;
    uint64_t         dmabuf_sync_fallbacks;
    bool             strict_fastpath;
} q4_perf_state_t;

static inline const char *q4_perf_pillar_name(q4_perf_pillar_t pillar) {
    switch (pillar) {
        case Q4_PERF_PILLAR_LLM:   return "llm";
        case Q4_PERF_PILLAR_IMAGE: return "image";
        case Q4_PERF_PILLAR_VOICE: return "voice";
        case Q4_PERF_PILLAR_OCR:   return "ocr";
        default:                   return "unknown";
    }
}

static inline const char *q4_perf_path_name(q4_perf_path_id_t id) {
    switch (id) {
        case Q4_PERF_HMX_MOE:           return "hmx_moe";
        case Q4_PERF_HMX_DENSE:         return "hmx_dense";
        case Q4_PERF_HVX_PLAIN8:        return "hvx_plain8";
        case Q4_PERF_IOCOHERENT_NOSYNC: return "iocoherent_nosync";
        case Q4_PERF_DF2_FRSPEC:        return "df2_frspec";
        case Q4_PERF_PDLRU_GSP:         return "pdlru_gsp";
        case Q4_PERF_IMG_ETN2_HMX:      return "img_etn2_hmx";
        case Q4_PERF_IMG_OCL_BIN_CACHE: return "img_ocl_bin_cache";
        case Q4_PERF_VOICE_SMMLA:       return "voice_smmla";
        default:                        return "unknown";
    }
}

static inline const char *q4_perf_reason_name(q4_perf_reason_t reason) {
    switch (reason) {
        case Q4_PERF_ON:                       return "ON";
        case Q4_PERF_OFF_NOT_APPLICABLE:       return "na";
        case Q4_PERF_OFF_USER_FLAG:            return "user_flag";
        case Q4_PERF_OFF_CPU_REF:              return "cpu_ref";
        case Q4_PERF_OFF_HW_UNSUPPORTED:       return "hw_unsupported";
        case Q4_PERF_OFF_SHAPE_UNSUPPORTED:    return "shape_unsupported";
        case Q4_PERF_OFF_MISSING_SIDECAR:      return "missing_sidecar";
        case Q4_PERF_OFF_ROT_IN_REJECT:        return "rot_in_reject";
        case Q4_PERF_OFF_DMABUF_SYNC_FALLBACK: return "dmabuf_sync_fallback";
        case Q4_PERF_OFF_SCALAR_FALLBACK:      return "scalar_fallback";
        case Q4_PERF_OFF_CACHE_MISS_INIT:      return "cache_miss_init";
        case Q4_PERF_OFF_ERROR:                return "error";
        case Q4_PERF_ON_AUTO_CANARY:           return "auto_canary";
        default:                               return "unknown";
    }
}

static inline bool q4_perf_reason_is_unexpected(q4_perf_reason_t reason) {
    switch (reason) {
        case Q4_PERF_OFF_ROT_IN_REJECT:
        case Q4_PERF_OFF_DMABUF_SYNC_FALLBACK:
        case Q4_PERF_OFF_SCALAR_FALLBACK:
        case Q4_PERF_OFF_CACHE_MISS_INIT:
        case Q4_PERF_OFF_ERROR:
            return true;
        default:
            return false;
    }
}

static inline bool q4_perf_path_in_pillar(q4_perf_pillar_t pillar, q4_perf_path_id_t id) {
    switch (pillar) {
        case Q4_PERF_PILLAR_LLM:
            return (id == Q4_PERF_HMX_MOE ||
                    id == Q4_PERF_HMX_DENSE ||
                    id == Q4_PERF_HVX_PLAIN8 ||
                    id == Q4_PERF_IOCOHERENT_NOSYNC ||
                    id == Q4_PERF_DF2_FRSPEC ||
                    id == Q4_PERF_PDLRU_GSP);
        case Q4_PERF_PILLAR_IMAGE:
            return (id == Q4_PERF_IMG_ETN2_HMX ||
                    id == Q4_PERF_IMG_OCL_BIN_CACHE ||
                    id == Q4_PERF_IOCOHERENT_NOSYNC);
        case Q4_PERF_PILLAR_VOICE:
            return (id == Q4_PERF_VOICE_SMMLA ||
                    id == Q4_PERF_IOCOHERENT_NOSYNC);
        case Q4_PERF_PILLAR_OCR:
            return (id == Q4_PERF_HMX_DENSE ||
                    id == Q4_PERF_IOCOHERENT_NOSYNC);
        default:
            return false;
    }
}

/* Parse HARMONY_STRICT_FASTPATH once during cold initialization (NEVER call in hot loops!). */
static inline bool q4_perf_parse_strict_env_str(const char *val) {
    if (!val || !val[0]) return false;
    if (strcmp(val, "1") == 0) return true;
    if (strcmp(val, "true") == 0 || strcmp(val, "TRUE") == 0 ||
        strcmp(val, "yes") == 0  || strcmp(val, "YES") == 0 ||
        strcmp(val, "on") == 0   || strcmp(val, "ON") == 0) {
        return true;
    }
    return false;
}

static inline bool q4_perf_strict_from_env(void) {
    const char *v = getenv("HARMONY_STRICT_FASTPATH"); /* perf-lint-ok: cold init helper only */
    return q4_perf_parse_strict_env_str(v);
}

static inline void q4_perf_state_init(q4_perf_state_t *st,
                                      q4_perf_pillar_t pillar,
                                      bool strict_cli) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->pillar = pillar;
    for (int i = 0; i < (int)Q4_PERF_PATH_COUNT; i++) {
        st->reasons[i] = Q4_PERF_OFF_NOT_APPLICABLE;
    }
    st->strict_fastpath = strict_cli || q4_perf_strict_from_env();
}

static inline void q4_perf_state_set(q4_perf_state_t *st,
                                     q4_perf_path_id_t id,
                                     q4_perf_reason_t reason) {
    if (!st || (int)id < 0 || id >= Q4_PERF_PATH_COUNT) return;
    st->reasons[id] = reason;
}

static inline void q4_perf_state_record_anomalies(q4_perf_state_t *st,
                                                  uint64_t scalar_fallbacks,
                                                  uint64_t tile32_scalar_fallbacks,
                                                  uint64_t rot_in_rejects,
                                                  uint64_t dmabuf_sync_fallbacks) {
    if (!st) return;
    st->scalar_fallbacks        += scalar_fallbacks;
    st->tile32_scalar_fallbacks += tile32_scalar_fallbacks;
    st->rot_in_rejects          += rot_in_rejects;
    st->dmabuf_sync_fallbacks   += dmabuf_sync_fallbacks;
}

static inline bool q4_perf_state_has_unexpected_slowpath(const q4_perf_state_t *st) {
    if (!st) return false;
    if (st->scalar_fallbacks > 0ULL ||
        st->tile32_scalar_fallbacks > 0ULL ||
        st->rot_in_rejects > 0ULL ||
        st->dmabuf_sync_fallbacks > 0ULL) {
        return true;
    }
    for (int i = 0; i < (int)Q4_PERF_PATH_COUNT; i++) {
        if (q4_perf_reason_is_unexpected(st->reasons[i])) {
            return true;
        }
    }
    return false;
}

static inline size_t q4_perf_state_format_line(const q4_perf_state_t *st,
                                               char *buf,
                                               size_t cap) {
    if (!buf || cap == 0u) return 0u;
    buf[0] = '\0';
    if (!st) return 0u;
    size_t pos = 0u;
    int n = snprintf(buf, cap, "[q4:perf] pillar=%s", q4_perf_pillar_name(st->pillar));
    if (n <= 0) return 0u;
    pos = ((size_t)n < cap) ? (size_t)n : (cap - 1u);

    for (int i = 0; i < (int)Q4_PERF_PATH_COUNT && pos + 1u < cap; i++) {
        q4_perf_path_id_t pid = (q4_perf_path_id_t)i;
        q4_perf_reason_t r = st->reasons[i];
        if (r == Q4_PERF_OFF_NOT_APPLICABLE && !q4_perf_path_in_pillar(st->pillar, pid)) {
            continue;
        }
        int wn = (r == Q4_PERF_ON)
               ? snprintf(buf + pos, cap - pos, " %s=ON", q4_perf_path_name(pid))
               : (r == Q4_PERF_ON_AUTO_CANARY)
               ? snprintf(buf + pos, cap - pos, " %s=ON(%s)",
                          q4_perf_path_name(pid), q4_perf_reason_name(r))
               : snprintf(buf + pos, cap - pos, " %s=OFF(%s)",
                          q4_perf_path_name(pid), q4_perf_reason_name(r));
        if (wn <= 0) break;
        pos += ((size_t)wn < (cap - pos)) ? (size_t)wn : (cap - pos - 1u);
    }

    if (pos + 1u < cap) {
        int wn = snprintf(buf + pos, cap - pos,
                          " strict=%d", st->strict_fastpath ? 1 : 0);
        if (wn > 0) {
            pos += ((size_t)wn < (cap - pos)) ? (size_t)wn : (cap - pos - 1u);
        }
    }
    return pos;
}

static inline size_t q4_perf_state_format_warn(const q4_perf_state_t *st,
                                               char *buf,
                                               size_t cap) {
    if (!buf || cap == 0u) return 0u;
    buf[0] = '\0';
    if (!st || !q4_perf_state_has_unexpected_slowpath(st)) return 0u;

    size_t pos = 0u;
    int n = snprintf(buf, cap, "[q4:perf:warn] pillar=%s", q4_perf_pillar_name(st->pillar));
    if (n <= 0) return 0u;
    pos = ((size_t)n < cap) ? (size_t)n : (cap - 1u);

    if (st->scalar_fallbacks > 0ULL && pos + 1u < cap) {
        int wn = snprintf(buf + pos, cap - pos, " scalar_fallbacks=%llu",
                          (unsigned long long)st->scalar_fallbacks);
        if (wn > 0) pos += ((size_t)wn < (cap - pos)) ? (size_t)wn : (cap - pos - 1u);
    }
    if (st->tile32_scalar_fallbacks > 0ULL && pos + 1u < cap) {
        int wn = snprintf(buf + pos, cap - pos, " tile32_scalar_fallbacks=%llu",
                          (unsigned long long)st->tile32_scalar_fallbacks);
        if (wn > 0) pos += ((size_t)wn < (cap - pos)) ? (size_t)wn : (cap - pos - 1u);
    }
    if (st->rot_in_rejects > 0ULL && pos + 1u < cap) {
        int wn = snprintf(buf + pos, cap - pos, " rot_in_reject=%llu",
                          (unsigned long long)st->rot_in_rejects);
        if (wn > 0) pos += ((size_t)wn < (cap - pos)) ? (size_t)wn : (cap - pos - 1u);
    }
    if (st->dmabuf_sync_fallbacks > 0ULL && pos + 1u < cap) {
        int wn = snprintf(buf + pos, cap - pos, " dmabuf_sync_fallback=%llu",
                          (unsigned long long)st->dmabuf_sync_fallbacks);
        if (wn > 0) pos += ((size_t)wn < (cap - pos)) ? (size_t)wn : (cap - pos - 1u);
    }
    for (int i = 0; i < (int)Q4_PERF_PATH_COUNT && pos + 1u < cap; i++) {
        if (q4_perf_reason_is_unexpected(st->reasons[i])) {
            int wn = snprintf(buf + pos, cap - pos, " %s=OFF(%s)",
                              q4_perf_path_name((q4_perf_path_id_t)i),
                              q4_perf_reason_name(st->reasons[i]));
            if (wn > 0) pos += ((size_t)wn < (cap - pos)) ? (size_t)wn : (cap - pos - 1u);
        }
    }
    return pos;
}

/* Emit [q4:perf] (and [q4:perf:warn] when unexpected slow paths occurred).
 * Returns -1 when strict_fastpath is enabled and an unexpected slow path was recorded, else 0. */
static inline int q4_perf_state_emit_and_check(const q4_perf_state_t *st, FILE *out) {
    if (!st) return 0;
    char line[512];
    if (q4_perf_state_format_line(st, line, sizeof(line)) > 0u && out) {
        fprintf(out, "%s\n", line);
    }
    const bool degraded = q4_perf_state_has_unexpected_slowpath(st);
    if (degraded) {
        char warn[512];
        if (q4_perf_state_format_warn(st, warn, sizeof(warn)) > 0u && out) {
            fprintf(out, "%s\n", warn);
        }
        if (st->strict_fastpath) {
            if (out) {
                fprintf(out, "[q4:perf:strict] FAIL: unexpected fast-path degradation under HARMONY_STRICT_FASTPATH/--strict-fastpath\n");
            }
            return -1;
        }
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_PERF_STATE_H */
