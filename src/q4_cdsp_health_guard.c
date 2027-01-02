/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_cdsp_health_guard.c — Process-Wide CDSP Quarantined DMA-BUF Ledger,
 *                              Multi-Engine HyperOS DMA-BUF Arbiter & Persistent
 *                              CDSP Startup Crash-Loop Sentinel
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "q4_cdsp_health_guard.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_DIRECTORY
#define O_DIRECTORY 0
#endif

static _Atomic uint64_t g_sentinel_tmp_seq = 0ULL;

/* =========================================================================
 * 1. Process-Global Atomic Quarantined DMA-BUF / rpcmem Ledger
 * ========================================================================= */

static _Atomic uint64_t g_quarantined_dmabuf_bytes   = 0ULL;
static _Atomic uint64_t g_quarantined_peak_bytes     = 0ULL;
static _Atomic uint32_t g_quarantined_live_count     = 0u;
static _Atomic uint32_t g_quarantined_total_faults   = 0u;
static _Atomic uint32_t g_quarantined_total_reclaim  = 0u;
static _Atomic int32_t  g_quarantined_last_err       = 0;

static uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
}

static void update_peak_u64(_Atomic uint64_t *peak, uint64_t val) {
    uint64_t cur = atomic_load_explicit(peak, memory_order_relaxed);
    while (val > cur) {
        if (atomic_compare_exchange_weak_explicit(
                peak, &cur, val, memory_order_acq_rel, memory_order_relaxed)) {
            break;
        }
    }
}

uint64_t q4_cdsp_quarantine_record_bytes(uint64_t bytes, int32_t unmap_err) {
    if (bytes == 0ULL) {
        return atomic_load_explicit(&g_quarantined_dmabuf_bytes, memory_order_acquire);
    }

    uint64_t cur = atomic_load_explicit(&g_quarantined_dmabuf_bytes, memory_order_relaxed);
    uint64_t next = 0ULL;
    do {
        next = sat_add_u64(cur, bytes);
    } while (!atomic_compare_exchange_weak_explicit(
                 &g_quarantined_dmabuf_bytes, &cur, next,
                 memory_order_acq_rel, memory_order_relaxed));

    update_peak_u64(&g_quarantined_peak_bytes, next);
    atomic_fetch_add_explicit(&g_quarantined_live_count, 1u, memory_order_acq_rel);
    atomic_fetch_add_explicit(&g_quarantined_total_faults, 1u, memory_order_acq_rel);
    atomic_store_explicit(&g_quarantined_last_err, unmap_err, memory_order_release);
    return next;
}

uint64_t q4_cdsp_quarantine_reclaim_bytes(uint64_t bytes) {
    if (bytes == 0ULL) {
        return atomic_load_explicit(&g_quarantined_dmabuf_bytes, memory_order_acquire);
    }

    uint64_t cur = atomic_load_explicit(&g_quarantined_dmabuf_bytes, memory_order_relaxed);
    uint64_t next = 0ULL;
    do {
        next = (cur > bytes) ? (cur - bytes) : 0ULL;
    } while (!atomic_compare_exchange_weak_explicit(
                 &g_quarantined_dmabuf_bytes, &cur, next,
                 memory_order_acq_rel, memory_order_relaxed));

    uint32_t ccur = atomic_load_explicit(&g_quarantined_live_count, memory_order_relaxed);
    while (ccur > 0u) {
        if (atomic_compare_exchange_weak_explicit(
                &g_quarantined_live_count, &ccur, ccur - 1u,
                memory_order_acq_rel, memory_order_relaxed)) {
            break;
        }
    }
    atomic_fetch_add_explicit(&g_quarantined_total_reclaim, 1u, memory_order_acq_rel);
    return next;
}

uint64_t q4_cdsp_quarantine_get_bytes(void) {
    return atomic_load_explicit(&g_quarantined_dmabuf_bytes, memory_order_acquire);
}

void q4_cdsp_quarantine_get_stats(q4_cdsp_quarantine_stats_t *out) {
    if (!out) return;
    out->live_bytes      = atomic_load_explicit(&g_quarantined_dmabuf_bytes, memory_order_acquire);
    out->peak_bytes      = atomic_load_explicit(&g_quarantined_peak_bytes, memory_order_acquire);
    out->live_count      = atomic_load_explicit(&g_quarantined_live_count, memory_order_acquire);
    out->total_faults    = atomic_load_explicit(&g_quarantined_total_faults, memory_order_acquire);
    out->total_reclaimed = atomic_load_explicit(&g_quarantined_total_reclaim, memory_order_acquire);
    out->last_error_code = atomic_load_explicit(&g_quarantined_last_err, memory_order_acquire);
}

int q4_cdsp_quarantine_effective_budget(uint64_t  raw_budget_bytes,
                                        uint64_t  min_floor_bytes,
                                        uint64_t *out_effective_bytes) {
    if (!out_effective_bytes) return Q4_CDSP_GUARD_ERR_INVALID;
    const uint64_t q = q4_cdsp_quarantine_get_bytes();
    const uint64_t eff = (raw_budget_bytes > q) ? (raw_budget_bytes - q) : 0ULL;
    *out_effective_bytes = eff;
    if (eff < min_floor_bytes) {
        return Q4_CDSP_GUARD_ERR_BUDGET_LOW;
    }
    return Q4_CDSP_GUARD_OK;
}

void q4_cdsp_quarantine_reset_for_test(void) {
    atomic_store_explicit(&g_quarantined_dmabuf_bytes, 0ULL, memory_order_seq_cst);
    atomic_store_explicit(&g_quarantined_peak_bytes, 0ULL, memory_order_seq_cst);
    atomic_store_explicit(&g_quarantined_live_count, 0u, memory_order_seq_cst);
    atomic_store_explicit(&g_quarantined_total_faults, 0u, memory_order_seq_cst);
    atomic_store_explicit(&g_quarantined_total_reclaim, 0u, memory_order_seq_cst);
    atomic_store_explicit(&g_quarantined_last_err, 0, memory_order_seq_cst);
}

/* =========================================================================
 * 2. Unified Multi-Engine DMA-BUF & HyperOS 1.5 GiB Cap Arbiter
 * ========================================================================= */

struct q4_dmabuf_arbiter_s {
    pthread_mutex_t        mu;
    q4_dmabuf_oem_policy_t policy;
    uint64_t               slot_bytes[Q4_DMABUF_SLOT_COUNT];
};

static bool str_contains_icase(const char *haystack, const char *needle) {
    if (!haystack || !needle || !*needle) return false;
    const size_t nlen = strlen(needle);
    for (const char *p = haystack; *p != '\0'; ++p) {
        size_t i = 0u;
        while (i < nlen && p[i] != '\0' &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) return true;
    }
    return false;
}

void q4_dmabuf_detect_oem_policy_ex(const char             *brand,
                                    const char             *manufacturer,
                                    const char             *hyperos_ver,
                                    const char             *miui_ver,
                                    const char             *magicos_ver,
                                    uint64_t                default_cap_bytes,
                                    uint64_t                override_cap_bytes,
                                    q4_dmabuf_oem_policy_t *out_policy) {
    if (!out_policy) return;
    memset(out_policy, 0, sizeof(*out_policy));

    const bool has_os_prop =
        (hyperos_ver && hyperos_ver[0] != '\0') ||
        (miui_ver && miui_ver[0] != '\0');
    const bool has_xiaomi_brand =
        str_contains_icase(brand, "xiaomi") ||
        str_contains_icase(brand, "redmi") ||
        str_contains_icase(brand, "poco") ||
        str_contains_icase(manufacturer, "xiaomi");
    const bool is_hyperos = has_os_prop || has_xiaomi_brand;

    /* Mobiinfer #377/#379: HONOR MagicOS aggressive LMK / DMA-BUF accounting guard */
    const bool is_magicos =
        (magicos_ver && magicos_ver[0] != '\0') ||
        str_contains_icase(brand, "honor") ||
        str_contains_icase(manufacturer, "honor");

    out_policy->is_hyperos_or_miui     = is_hyperos ? 1u : 0u;
    out_policy->is_honor_magicos       = is_magicos ? 1u : 0u;
    out_policy->disable_elastic_resize = (is_hyperos || is_magicos) ? 1u : 0u;

    uint64_t cap = default_cap_bytes;
    if (is_hyperos) {
        if (cap == 0ULL || cap > Q4_HYPEROS_DMABUF_CAP_BYTES) {
            cap = Q4_HYPEROS_DMABUF_CAP_BYTES;
        }
    } else if (is_magicos) {
        if (cap == 0ULL || cap > Q4_MAGICOS_DMABUF_CAP_BYTES) {
            cap = Q4_MAGICOS_DMABUF_CAP_BYTES;
        }
    }
    if (override_cap_bytes > 0ULL) {
        cap = override_cap_bytes;
    }
    out_policy->cap_bytes = cap;
}

void q4_dmabuf_detect_oem_policy(const char             *brand,
                                 const char             *manufacturer,
                                 const char             *hyperos_ver,
                                 const char             *miui_ver,
                                 uint64_t                default_cap_bytes,
                                 uint64_t                override_cap_bytes,
                                 q4_dmabuf_oem_policy_t *out_policy) {
    q4_dmabuf_detect_oem_policy_ex(brand, manufacturer, hyperos_ver, miui_ver, NULL,
                                   default_cap_bytes, override_cap_bytes, out_policy);
}

bool q4_cdsp_scudo_allow_retry(uint32_t consecutive_failures) {
    /* Mobiinfer #351/#465: Android 17 libcdsprpc.so Scudo aborts on the 3rd retry;
     * strictly cap retries at < Q4_CDSP_SCUDO_MAX_RETRIES (2) and fall back to CPU! */
    return consecutive_failures < Q4_CDSP_SCUDO_MAX_RETRIES;
}

uint64_t q4_lmk_60pct_budget_bytes(double mem_total_mb) {
    if (!(mem_total_mb > 0.0)) return 0ULL;
    const double cap_b = mem_total_mb * (1024.0 * 1024.0) * ((double)Q4_IRIDIS_LMK_MEMTOTAL_PCT / 100.0);
    if (!(cap_b > 0.0)) return 0ULL;
    return (uint64_t)cap_b;
}

bool q4_lmk_exceeds_60pct(uint64_t requested_bytes, double mem_total_mb) {
    const uint64_t cap = q4_lmk_60pct_budget_bytes(mem_total_mb);
    if (cap == 0ULL) return false;
    return requested_bytes > cap;
}

static void fill_snapshot_locked(const q4_dmabuf_arbiter_t    *arb,
                                 q4_dmabuf_arbiter_snapshot_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    uint64_t total = 0ULL;
    for (int i = 0; i < Q4_DMABUF_SLOT_COUNT; ++i) {
        out->slot_bytes[i] = arb->slot_bytes[i];
        total = sat_add_u64(total, arb->slot_bytes[i]);
    }
    const uint64_t q = q4_cdsp_quarantine_get_bytes();
    const uint64_t used = sat_add_u64(total, q);
    out->cap_bytes              = arb->policy.cap_bytes;
    out->quarantined_bytes      = q;
    out->total_reserved_bytes   = total;
    out->available_bytes        = (arb->policy.cap_bytes > used) ? (arb->policy.cap_bytes - used) : 0ULL;
    out->is_hyperos_or_miui     = arb->policy.is_hyperos_or_miui;
    out->disable_elastic_resize = arb->policy.disable_elastic_resize;
}

q4_dmabuf_arbiter_t *q4_dmabuf_arbiter_create(const q4_dmabuf_oem_policy_t *policy) {
    q4_dmabuf_arbiter_t *arb = (q4_dmabuf_arbiter_t *)calloc(1u, sizeof(*arb));
    if (!arb) return NULL;
    if (pthread_mutex_init(&arb->mu, NULL) != 0) {
        free(arb);
        return NULL;
    }
    if (policy) {
        arb->policy = *policy;
    } else {
        arb->policy.cap_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    return arb;
}

void q4_dmabuf_arbiter_destroy(q4_dmabuf_arbiter_t *arb) {
    if (!arb) return;
    pthread_mutex_destroy(&arb->mu);
    free(arb);
}

static pthread_once_t       g_arb_once = PTHREAD_ONCE_INIT;
static q4_dmabuf_arbiter_t *g_arb_inst = NULL;

static void init_global_arbiter(void) {
    q4_dmabuf_oem_policy_t def_pol;
    memset(&def_pol, 0, sizeof(def_pol));
    def_pol.cap_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    g_arb_inst = q4_dmabuf_arbiter_create(&def_pol);
}

q4_dmabuf_arbiter_t *q4_dmabuf_arbiter_global(void) {
    (void)pthread_once(&g_arb_once, init_global_arbiter);
    return g_arb_inst;
}

int q4_dmabuf_arbiter_set_policy(q4_dmabuf_arbiter_t          *arb,
                                 const q4_dmabuf_oem_policy_t *policy) {
    if (!arb || !policy) return Q4_CDSP_GUARD_ERR_INVALID;
    pthread_mutex_lock(&arb->mu);
    arb->policy = *policy;
    pthread_mutex_unlock(&arb->mu);
    return Q4_CDSP_GUARD_OK;
}

int q4_dmabuf_arbiter_try_reserve(q4_dmabuf_arbiter_t          *arb,
                                  q4_dmabuf_engine_slot_t       slot,
                                  uint64_t                      bytes,
                                  q4_dmabuf_arbiter_snapshot_t *out_snap) {
    if (!arb || (int)slot < 0 || slot >= Q4_DMABUF_SLOT_COUNT) {
        return Q4_CDSP_GUARD_ERR_INVALID;
    }
    pthread_mutex_lock(&arb->mu);
    uint64_t total = 0ULL;
    for (int i = 0; i < Q4_DMABUF_SLOT_COUNT; ++i) {
        total = sat_add_u64(total, arb->slot_bytes[i]);
    }
    const uint64_t q    = q4_cdsp_quarantine_get_bytes();
    const uint64_t used = sat_add_u64(total, q);
    const uint64_t cap  = arb->policy.cap_bytes;

    int rc = Q4_CDSP_GUARD_OK;
    if (bytes > 0ULL) {
        if (used > cap || bytes > (cap - used)) {
            rc = Q4_CDSP_GUARD_ERR_CAP_EXCEEDED;
        } else {
            arb->slot_bytes[slot] = sat_add_u64(arb->slot_bytes[slot], bytes);
        }
    }
    fill_snapshot_locked(arb, out_snap);
    pthread_mutex_unlock(&arb->mu);
    return rc;
}

int q4_dmabuf_arbiter_release(q4_dmabuf_arbiter_t          *arb,
                              q4_dmabuf_engine_slot_t       slot,
                              uint64_t                      bytes,
                              q4_dmabuf_arbiter_snapshot_t *out_snap) {
    if (!arb || (int)slot < 0 || slot >= Q4_DMABUF_SLOT_COUNT) {
        return Q4_CDSP_GUARD_ERR_INVALID;
    }
    pthread_mutex_lock(&arb->mu);
    if (arb->slot_bytes[slot] > bytes) {
        arb->slot_bytes[slot] -= bytes;
    } else {
        arb->slot_bytes[slot] = 0ULL;
    }
    fill_snapshot_locked(arb, out_snap);
    pthread_mutex_unlock(&arb->mu);
    return Q4_CDSP_GUARD_OK;
}

int q4_dmabuf_arbiter_snapshot(q4_dmabuf_arbiter_t          *arb,
                               q4_dmabuf_arbiter_snapshot_t *out_snap) {
    if (!arb || !out_snap) return Q4_CDSP_GUARD_ERR_INVALID;
    pthread_mutex_lock(&arb->mu);
    fill_snapshot_locked(arb, out_snap);
    pthread_mutex_unlock(&arb->mu);
    return Q4_CDSP_GUARD_OK;
}

int q4_dmabuf_arbiter_plan_pre_snapshot_reclaim(q4_dmabuf_arbiter_t *arb,
                                                uint64_t             snapshot_bytes,
                                                uint64_t             current_moe_bytes,
                                                uint64_t             idle_moe_growth_bytes,
                                                uint64_t             layer_floor_bytes,
                                                uint64_t            *out_shrink_bytes) {
    if (!arb || !out_shrink_bytes) return Q4_CDSP_GUARD_ERR_INVALID;
    *out_shrink_bytes = 0ULL;

    q4_dmabuf_arbiter_snapshot_t snap;
    if (q4_dmabuf_arbiter_snapshot(arb, &snap) != Q4_CDSP_GUARD_OK) {
        return Q4_CDSP_GUARD_ERR_INVALID;
    }
    if (snapshot_bytes <= snap.available_bytes) {
        return Q4_CDSP_GUARD_OK;
    }

    const uint64_t deficit = snapshot_bytes - snap.available_bytes;
    const uint64_t above_floor =
        (current_moe_bytes > layer_floor_bytes) ? (current_moe_bytes - layer_floor_bytes) : 0ULL;
    const uint64_t max_reclaim =
        (idle_moe_growth_bytes < above_floor) ? idle_moe_growth_bytes : above_floor;

    if (deficit <= max_reclaim) {
        *out_shrink_bytes = deficit;
        return Q4_CDSP_GUARD_OK;
    }
    *out_shrink_bytes = max_reclaim;
    return Q4_CDSP_GUARD_ERR_CAP_EXCEEDED;
}

bool q4_dmabuf_should_teardown_idle(uint64_t                idle_ms,
                                    uint64_t                idle_threshold_ms,
                                    q4_cdsp_thermal_level_t thermal_level,
                                    bool                    app_backgrounded,
                                    bool                    task_swiped_away) {
    if (task_swiped_away) return true;
    if (thermal_level >= Q4_CDSP_THERMAL_CRITICAL) return true;
    const uint64_t thresh = (idle_threshold_ms > 0ULL)
        ? idle_threshold_ms
        : Q4_CDSP_IDLE_TEARDOWN_DEFAULT_MS;
    if (app_backgrounded && idle_ms >= thresh) return true;
    return false;
}

/* =========================================================================
 * 3. Persistent CDSP Startup-Probe Crash-Loop Sentinel
 * ========================================================================= */

#define Q4_SENTINEL_VERSION   1u
#define Q4_SENTINEL_FP_MAX    96u
#define Q4_SENTINEL_BUF_MAX   512u
#define Q4_SENTINEL_PATH_MAX  768u

typedef struct sentinel_state_s {
    uint32_t version;
    uint32_t in_progress;
    uint32_t fail_count;
    uint64_t last_ts_ms;
    int64_t  last_pid;
    char     fingerprint[Q4_SENTINEL_FP_MAX];
} sentinel_state_t;

static void sanitize_fingerprint(const char *src, char dst[Q4_SENTINEL_FP_MAX]) {
    size_t w = 0u;
    if (src) {
        for (size_t i = 0u; src[i] != '\0' && w + 1u < Q4_SENTINEL_FP_MAX; ++i) {
            unsigned char c = (unsigned char)src[i];
            if (c >= 0x20u && c <= 0x7Eu && c != '\n' && c != '\r') {
                dst[w++] = (char)c;
            }
        }
    }
    dst[w] = '\0';
}

static bool parse_u64_strict(const char *s, uint64_t *out) {
    if (!s || *s == '\0' || !isdigit((unsigned char)*s)) return false;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    *out = (uint64_t)v;
    return true;
}

static bool parse_i64_strict(const char *s, int64_t *out) {
    if (!s || *s == '\0') return false;
    if (*s != '-' && !isdigit((unsigned char)*s)) return false;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    *out = (int64_t)v;
    return true;
}

/* Returns: 1 = loaded cleanly, 0 = file absent, -1 = corrupt/invalid format. */
static int load_sentinel_file(const char *path, sentinel_state_t *st) {
    memset(st, 0, sizeof(*st));
#ifndef O_NONBLOCK
#define O_NONBLOCK 0
#endif
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        return (errno == ENOENT) ? 0 : -1;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode)) {
        close(fd);
        return -1;
    }
    int fl = fcntl(fd, F_GETFL);
    if (fl < 0 || fcntl(fd, F_SETFL, fl & ~O_NONBLOCK) != 0) {
        close(fd);
        return -1;
    }

    char buf[Q4_SENTINEL_BUF_MAX];
    size_t total = 0u;
    while (total + 1u < sizeof(buf)) {
        ssize_t n = read(fd, buf + total, sizeof(buf) - 1u - total);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        if (n == 0) break;
        total += (size_t)n;
    }
    close(fd);
    if (total == 0u || total + 1u >= sizeof(buf)) return -1;
    buf[total] = '\0';

    bool saw_ver = false, saw_ip = false, saw_fc = false, saw_ts = false;
    char *p = buf;
    while (*p != '\0') {
        char *nl = strchr(p, '\n');
        if (nl) *nl = '\0';
        size_t len = strlen(p);
        if (len > 0u && p[len - 1u] == '\r') p[len - 1u] = '\0';
        char *eq = strchr(p, '=');
        if (eq) {
            *eq = '\0';
            const char *k = p;
            const char *v = eq + 1;
            uint64_t uv = 0ULL;
            int64_t  iv = 0LL;
            if (strcmp(k, "version") == 0) {
                if (!parse_u64_strict(v, &uv) || uv != Q4_SENTINEL_VERSION) return -1;
                st->version = (uint32_t)uv;
                saw_ver = true;
            } else if (strcmp(k, "in_progress") == 0) {
                if (!parse_u64_strict(v, &uv) || uv > 1ULL) return -1;
                st->in_progress = (uint32_t)uv;
                saw_ip = true;
            } else if (strcmp(k, "fail_count") == 0) {
                if (!parse_u64_strict(v, &uv) || uv > 1000000ULL) return -1;
                st->fail_count = (uint32_t)uv;
                saw_fc = true;
            } else if (strcmp(k, "last_ts_ms") == 0) {
                if (!parse_u64_strict(v, &uv)) return -1;
                st->last_ts_ms = uv;
                saw_ts = true;
            } else if (strcmp(k, "last_pid") == 0) {
                if (!parse_i64_strict(v, &iv)) return -1;
                st->last_pid = iv;
            } else if (strcmp(k, "fingerprint") == 0) {
                sanitize_fingerprint(v, st->fingerprint);
            }
        }
        if (!nl) break;
        p = nl + 1;
    }

    if (!saw_ver || !saw_ip || !saw_fc || !saw_ts) return -1;
    return 1;
}

static int write_all_fd(int fd, const char *buf, size_t len) {
    size_t off = 0u;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) {
            /* #421: Guard zero-length write against infinite spin (matching read loop). */
            errno = EIO;
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

static void fsync_parent_dir_best_effort(const char *file_path) {
    if (!file_path || file_path[0] == '\0') return;
    const char *slash = strrchr(file_path, '/');
    char dir_buf[Q4_SENTINEL_PATH_MAX];
    if (!slash) {
        dir_buf[0] = '.';
        dir_buf[1] = '\0';
    } else if (slash == file_path) {
        dir_buf[0] = '/';
        dir_buf[1] = '\0';
    } else {
        const size_t dlen = (size_t)(slash - file_path);
        if (dlen >= sizeof(dir_buf)) return;
        memcpy(dir_buf, file_path, dlen);
        dir_buf[dlen] = '\0';
    }
    int dfd = open(dir_buf, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return;
    /* Ignore EINVAL/EROFS on filesystems without directory fsync support. */
    (void)fsync(dfd);
    (void)close(dfd);
}

static int save_sentinel_atomic(const char *path, const sentinel_state_t *st) {
    char tmp_path[Q4_SENTINEL_PATH_MAX];
    const long pid = (long)getpid();
    const uint64_t seq = atomic_fetch_add_explicit(&g_sentinel_tmp_seq, 1ULL, memory_order_relaxed) + 1ULL;
    int pn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld.%llu",
                      path, pid, (unsigned long long)seq);
    if (pn <= 0 || (size_t)pn >= sizeof(tmp_path)) {
        return Q4_CDSP_GUARD_ERR_INVALID;
    }

    char payload[Q4_SENTINEL_BUF_MAX];
    int n = snprintf(payload, sizeof(payload),
                     "version=%u\nin_progress=%u\nfail_count=%u\n"
                     "last_ts_ms=%llu\nlast_pid=%lld\nfingerprint=%s\n",
                     Q4_SENTINEL_VERSION,
                     st->in_progress ? 1u : 0u,
                     st->fail_count,
                     (unsigned long long)st->last_ts_ms,
                     (long long)st->last_pid,
                     st->fingerprint);
    if (n <= 0 || (size_t)n >= sizeof(payload)) {
        return Q4_CDSP_GUARD_ERR_INVALID;
    }

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        return Q4_CDSP_GUARD_ERR_IO;
    }
    if (write_all_fd(fd, payload, (size_t)n) != 0 || fsync(fd) != 0) {
        close(fd);
        (void)unlink(tmp_path);
        return Q4_CDSP_GUARD_ERR_IO;
    }
    if (close(fd) != 0) {
        (void)unlink(tmp_path);
        return Q4_CDSP_GUARD_ERR_IO;
    }
    if (rename(tmp_path, path) != 0) {
        (void)unlink(tmp_path);
        return Q4_CDSP_GUARD_ERR_IO;
    }
    fsync_parent_dir_best_effort(path);
    return Q4_CDSP_GUARD_OK;
}

int q4_cdsp_sentinel_begin_probe(const char                  *sentinel_path,
                                 const char                  *build_fingerprint,
                                 uint64_t                     now_ms,
                                 uint32_t                     max_crashes,
                                 uint64_t                     cooldown_ms,
                                 q4_cdsp_sentinel_decision_t *out_decision) {
    if (!sentinel_path || sentinel_path[0] == '\0' || !out_decision) {
        return Q4_CDSP_GUARD_ERR_INVALID;
    }
    memset(out_decision, 0, sizeof(*out_decision));

    const uint32_t eff_max = (max_crashes > 0u) ? max_crashes : Q4_CDSP_SENTINEL_DEFAULT_MAX_CRASHES;
    const uint64_t eff_cd  = (cooldown_ms > 0ULL) ? cooldown_ms : Q4_CDSP_SENTINEL_DEFAULT_COOLDOWN_MS;

    char clean_fp[Q4_SENTINEL_FP_MAX];
    sanitize_fingerprint(build_fingerprint, clean_fp);

    sentinel_state_t st;
    int lrc = load_sentinel_file(sentinel_path, &st);
    if (lrc < 0) {
        /* Corrupt/truncated sentinel: recover safely without blocking CDSP. */
        memset(&st, 0, sizeof(st));
        out_decision->recovered_from_corrupt = 1u;
    } else if (lrc == 1) {
        out_decision->prior_fail_count = st.fail_count;

        /* Auto-clear crash history when OS/app build fingerprint changes (OTA). */
        if (clean_fp[0] != '\0' && st.fingerprint[0] != '\0' &&
            strcmp(clean_fp, st.fingerprint) != 0) {
            st.fail_count  = 0u;
            st.in_progress = 0u;
            out_decision->cleared_by_fingerprint = 1u;
        } else {
            /* If previous process never reached end_probe, it died mid-init. */
            if (st.in_progress != 0u) {
                out_decision->detected_prior_crash = 1u;
                if (st.fail_count < UINT32_MAX) {
                    st.fail_count++;
                }
                st.in_progress = 0u;
            }
            /* Check cooldown expiry when failures are older than cooldown_ms. */
            if (st.fail_count >= eff_max &&
                now_ms >= st.last_ts_ms &&
                (now_ms - st.last_ts_ms) >= eff_cd) {
                st.fail_count = 0u;
                out_decision->cleared_by_cooldown = 1u;
            }
        }
    }

    out_decision->new_fail_count = st.fail_count;
    memcpy(st.fingerprint, clean_fp, sizeof(st.fingerprint));
    st.last_pid = (int64_t)getpid();

    if (st.fail_count >= eff_max) {
        st.in_progress = 0u;
        if (st.last_ts_ms == 0ULL) st.last_ts_ms = now_ms;
        out_decision->action = Q4_CDSP_PROBE_FALLBACK_SAFE_MODE;
        return save_sentinel_atomic(sentinel_path, &st);
    }

    st.in_progress = 1u;
    st.last_ts_ms  = now_ms;
    out_decision->action = Q4_CDSP_PROBE_ALLOW;
    return save_sentinel_atomic(sentinel_path, &st);
}

int q4_cdsp_sentinel_end_probe_ok(const char *sentinel_path,
                                  const char *build_fingerprint,
                                  uint64_t    now_ms) {
    if (!sentinel_path || sentinel_path[0] == '\0') {
        return Q4_CDSP_GUARD_ERR_INVALID;
    }
    sentinel_state_t st;
    memset(&st, 0, sizeof(st));
    st.version     = Q4_SENTINEL_VERSION;
    st.in_progress = 0u;
    st.fail_count  = 0u;
    st.last_ts_ms  = now_ms;
    st.last_pid    = (int64_t)getpid();
    sanitize_fingerprint(build_fingerprint, st.fingerprint);
    return save_sentinel_atomic(sentinel_path, &st);
}

int q4_cdsp_sentinel_end_probe_err(const char *sentinel_path,
                                   const char *build_fingerprint,
                                   uint64_t    now_ms) {
    if (!sentinel_path || sentinel_path[0] == '\0') {
        return Q4_CDSP_GUARD_ERR_INVALID;
    }
    sentinel_state_t st;
    if (load_sentinel_file(sentinel_path, &st) != 1) {
        memset(&st, 0, sizeof(st));
    }
    st.version     = Q4_SENTINEL_VERSION;
    st.in_progress = 0u;
    if (st.fail_count < UINT32_MAX) st.fail_count++;
    st.last_ts_ms  = now_ms;
    st.last_pid    = (int64_t)getpid();
    sanitize_fingerprint(build_fingerprint, st.fingerprint);
    return save_sentinel_atomic(sentinel_path, &st);
}

int q4_cdsp_sentinel_reset(const char *sentinel_path) {
    if (!sentinel_path || sentinel_path[0] == '\0') {
        return Q4_CDSP_GUARD_ERR_INVALID;
    }
    if (unlink(sentinel_path) != 0 && errno != ENOENT) {
        return Q4_CDSP_GUARD_ERR_IO;
    }
    return Q4_CDSP_GUARD_OK;
}

/* =========================================================================
 * 4. One-Shot Startup Safe-Fit Retry Policy (ollama#21038 Policy #2)
 * ========================================================================= */

bool q4_cdsp_open_err_is_safefit_retryable(const char *open_err) {
    if (!open_err || open_err[0] == '\0') return false;

    /* Non-retryable deterministic failures always fail fast without retry. */
    static const char *const k_non_retryable[] = {
        "invalid or unreadable",
        "invalid or rejected",
        "invalid or corrupt",
        "corrupt",
        "requires --loop",
        "unsupported hexagon",
        "crash-loop sentinel",
        "not found",
        "no such file"
    };
    for (size_t i = 0u; i < sizeof(k_non_retryable) / sizeof(k_non_retryable[0]); ++i) {
        if (str_contains_icase(open_err, k_non_retryable[i])) return false;
    }

    static const char *const k_retryable[] = {
        "dma-buf",
        "dmabuf",
        "rpcmem",
        "fastrpc_mmap",
        "out of memory",
        "oom",
        "enomem",
        "cap exceeded",
        "hyperos",
        "budget",
        "va ledger",
        "dsp va",
        "slab",
        "flashadapter-kv",
        "alloc"
    };
    for (size_t i = 0u; i < sizeof(k_retryable) / sizeof(k_retryable[0]); ++i) {
        if (str_contains_icase(open_err, k_retryable[i])) return true;
    }
    return false;
}

bool q4_cdsp_plan_safefit_retry(uint32_t                 cur_ram_budget_mb,
                                uint32_t                 cur_max_context,
                                uint32_t                 cur_kv_resident_toks,
                                uint32_t                 cur_engram_cache_mb,
                                double                   sys_mem_total_mb,
                                double                   sys_mem_avail_mb,
                                uint64_t                 arbiter_cap_bytes,
                                uint64_t                 quarantined_bytes,
                                bool                     is_hyperos_or_miui,
                                bool                     cur_tier2_is_dma40,
                                bool                     cur_flashkv_enable,
                                const char              *open_err_opt,
                                q4_safefit_retry_plan_t *out_plan) {
    if (!out_plan) return false;
    memset(out_plan, 0, sizeof(*out_plan));

    out_plan->orig_ram_budget_mb    = cur_ram_budget_mb;
    out_plan->orig_max_context      = cur_max_context;
    out_plan->orig_kv_resident_toks = cur_kv_resident_toks;
    out_plan->orig_engram_cache_mb  = cur_engram_cache_mb;
    out_plan->arbiter_cap_bytes     = arbiter_cap_bytes;
    out_plan->quarantined_bytes     = quarantined_bytes;

    /* Start from effective baseline values when caller left fields at 0 (auto). */
    uint32_t base_ram = cur_ram_budget_mb;
    if (base_ram == 0u) {
        if (sys_mem_avail_mb > 1024.0) {
            base_ram = (uint32_t)(sys_mem_avail_mb * 0.85);
        } else if (sys_mem_total_mb > 2048.0) {
            base_ram = (uint32_t)(sys_mem_total_mb * 0.65);
        } else {
            base_ram = 4096u;
        }
    }
    const uint32_t base_ctx = (cur_max_context > 0u) ? cur_max_context : 8192u;
    const uint32_t base_kv  = (cur_kv_resident_toks > 0u) ? cur_kv_resident_toks : base_ctx;

    /* Step-down #1: RAM / DMA-BUF budget bounded by arbiter headroom (cap - quarantined). */
    uint32_t next_ram = (base_ram * 7u) / 10u; /* -30% conservative step-down */
    if (next_ram < 1024u) next_ram = 1024u;
    if (arbiter_cap_bytes > 0ULL) {
        const uint64_t avail_b = (arbiter_cap_bytes > quarantined_bytes)
                               ? (arbiter_cap_bytes - quarantined_bytes) : 0ULL;
        const uint64_t safe_cap_mb = ((avail_b * 85ULL) / 100ULL) >> 20;
        if (safe_cap_mb >= 512ULL && safe_cap_mb < (uint64_t)next_ram) {
            next_ram = (uint32_t)safe_cap_mb;
        }
    }
    if (is_hyperos_or_miui && next_ram > 1280u) {
        next_ram = 1280u; /* Safe margin under HyperOS 1.5 GiB DMA-BUF cap */
    }
    if (cur_ram_budget_mb > 0u && next_ram >= cur_ram_budget_mb) {
        next_ram = (cur_ram_budget_mb > 1024u) ? (cur_ram_budget_mb - 512u) : cur_ram_budget_mb;
    }

    /* Step-down #2: Context & resident KV window (halved, floor 2048). */
    uint32_t next_ctx = base_ctx;
    if (base_ctx > 4096u) {
        next_ctx = base_ctx / 2u;
        if (next_ctx < 4096u) next_ctx = 4096u;
    } else if (base_ctx > 2048u) {
        next_ctx = 2048u;
    }
    uint32_t next_kv = base_kv;
    if (next_kv > next_ctx) next_kv = next_ctx;
    if (next_kv > 2048u)    next_kv = 2048u;

    /* Step-down #3: Engram LRU cap (<= 8 MiB on retry) & optional eager DMA-BUF consumers. */
    uint32_t next_engram = (cur_engram_cache_mb > 8u) ? 8u : cur_engram_cache_mb;
    const bool drop_dma40   = cur_tier2_is_dma40;
    const bool drop_flashkv = cur_flashkv_enable;

    out_plan->retry_ram_budget_mb    = next_ram;
    out_plan->retry_max_context      = next_ctx;
    out_plan->retry_kv_resident_toks = next_kv;
    out_plan->retry_engram_cache_mb  = next_engram;
    out_plan->drop_dma40             = drop_dma40 ? 1u : 0u;
    out_plan->drop_flashkv           = drop_flashkv ? 1u : 0u;

    const bool shrank =
        (cur_ram_budget_mb == 0u || next_ram < cur_ram_budget_mb) ||
        (next_ctx < base_ctx) ||
        (next_kv < base_kv) ||
        (next_engram < cur_engram_cache_mb) ||
        drop_dma40 ||
        drop_flashkv;

    if (open_err_opt && open_err_opt[0]) {
        snprintf(out_plan->reason, sizeof(out_plan->reason), "%s", open_err_opt);
    } else {
        snprintf(out_plan->reason, sizeof(out_plan->reason), "oem_dmabuf_or_oom_cap");
    }
    return shrank;
}
