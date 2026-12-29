/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_prefill_evict.c - Clean-room 4-Stage Post-Prefill Workspace/Runner Eviction
 *                      (google-ai-edge/LiteRT#13339 + Morrowmake/fitq#131)
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include "q4_prefill_evict.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

typedef struct evict_fd_entry {
    bool     active;
    int      fd;
    uint64_t off;
    uint64_t len;
    char     label[32];
} evict_fd_entry_t;

typedef struct evict_host_buf_entry {
    bool                     active;
    void                   **ptr_slot;
    size_t                  *bytes_slot;
    q4_evict_host_buf_kind_t kind;
    char                     label[32];
} evict_host_buf_entry_t;

typedef struct evict_runner_entry {
    bool                       active;
    q4_prefill_runner_evict_fn teardown_fn;
    void                      *user_ctx;
    char                       name[32];
} evict_runner_entry_t;

struct q4_prefill_evict_ctx {
    pthread_mutex_t           mu;
    q4_prefill_evict_cfg_t    cfg;
    evict_fd_entry_t          fds[Q4_PREFILL_EVICT_MAX_FDS];
    evict_host_buf_entry_t    bufs[Q4_PREFILL_EVICT_MAX_HOST_BUFS];
    evict_runner_entry_t      runners[Q4_PREFILL_EVICT_MAX_RUNNERS];
    q4_prefill_evict_totals_t totals;
};

static void copy_label(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0u) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1u;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

void q4_prefill_evict_cfg_default(q4_prefill_evict_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->has_policy_override   = false;
    cfg->policy_override       = Q4_EVICT_POLICY_BALANCED;
    cfg->min_prompt_tokens     = 32u;
    cfg->purge_min_bytes       = 4ULL * 1024ULL * 1024ULL; /* 4 MiB */
    cfg->low_mem_avail_mb      = 1800.0;
    cfg->critical_mem_avail_mb = 1100.0;
}

const char *q4_prefill_evict_policy_name(q4_prefill_evict_policy_t policy) {
    switch (policy) {
        case Q4_EVICT_POLICY_OFF:         return "off";
        case Q4_EVICT_POLICY_STICKY_16GB: return "sticky-16gb";
        case Q4_EVICT_POLICY_BALANCED:    return "balanced";
        case Q4_EVICT_POLICY_AGGRESSIVE:  return "aggressive";
        default:                          return "unknown";
    }
}

q4_prefill_evict_policy_t q4_prefill_evict_parse_env(const char *env_val,
                                                     bool *out_explicit) {
    if (out_explicit) *out_explicit = false;
    if (!env_val || !env_val[0]) return Q4_EVICT_POLICY_BALANCED;
    while (*env_val == ' ' || *env_val == '\t') env_val++;
    if (!env_val[0]) return Q4_EVICT_POLICY_BALANCED;
    if (strcmp(env_val, "0") == 0 || strcasecmp(env_val, "off") == 0 ||
        strcasecmp(env_val, "false") == 0 || strcasecmp(env_val, "no") == 0) {
        if (out_explicit) *out_explicit = true;
        return Q4_EVICT_POLICY_OFF;
    }
    if (strcasecmp(env_val, "sticky") == 0 || strcasecmp(env_val, "sticky-16gb") == 0 ||
        strcasecmp(env_val, "fadvise") == 0) {
        if (out_explicit) *out_explicit = true;
        return Q4_EVICT_POLICY_STICKY_16GB;
    }
    if (strcasecmp(env_val, "balanced") == 0) {
        if (out_explicit) *out_explicit = true;
        return Q4_EVICT_POLICY_BALANCED;
    }
    if (strcmp(env_val, "1") == 0 || strcasecmp(env_val, "on") == 0 ||
        strcasecmp(env_val, "aggressive") == 0 || strcasecmp(env_val, "true") == 0) {
        if (out_explicit) *out_explicit = true;
        return Q4_EVICT_POLICY_AGGRESSIVE;
    }
    return Q4_EVICT_POLICY_BALANCED;
}

q4_prefill_evict_policy_t q4_prefill_evict_select_policy(uint32_t ram_budget_mb,
                                                         double mem_total_mb,
                                                         double mem_avail_mb,
                                                         bool is_ufs_spill_mode,
                                                         const q4_prefill_evict_cfg_t *cfg_in) {
    q4_prefill_evict_cfg_t cfg;
    if (cfg_in) cfg = *cfg_in;
    else        q4_prefill_evict_cfg_default(&cfg);

    if (cfg.has_policy_override) return cfg.policy_override;

    /* 8 GB tier or active UFS MoE spill: aggressive 4-stage post-prefill eviction
     * frees transient prefill arenas & host scratch immediately for PD-LRU hot experts. */
    if (is_ufs_spill_mode ||
        (ram_budget_mb > 0u && ram_budget_mb <= Q4_LOW_RAM_8GB_BUDGET_MB) ||
        (mem_total_mb > 0.0 && mem_total_mb <= 9200.0)) {
        return Q4_EVICT_POLICY_AGGRESSIVE;
    }

    /* 16 GB flagship all-resident: respect MNN#5060 sticky DMA-BUF pools unless MemAvailable
     * drops into critical lmkd territory, while still running Stage 1 POSIX_FADV_DONTNEED. */
    if (mem_total_mb >= 13500.0 && (ram_budget_mb == 0u || ram_budget_mb > Q4_LOW_RAM_12GB_BUDGET_MB)) {
        if (mem_avail_mb > 0.0 && mem_avail_mb < cfg.critical_mem_avail_mb) {
            return Q4_EVICT_POLICY_BALANCED;
        }
        return Q4_EVICT_POLICY_STICKY_16GB;
    }

    /* 12 GB mid-tier: balanced Stages 1+2+4, escalating to Stage 3 if MemAvailable < low_mem_avail_mb */
    if (mem_avail_mb > 0.0 && mem_avail_mb < cfg.low_mem_avail_mb) {
        return Q4_EVICT_POLICY_AGGRESSIVE;
    }
    return Q4_EVICT_POLICY_BALANCED;
}

q4_prefill_evict_ctx_t *q4_prefill_evict_create(const q4_prefill_evict_cfg_t *cfg_in) {
    q4_prefill_evict_ctx_t *ctx = (q4_prefill_evict_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) return NULL;
    if (pthread_mutex_init(&ctx->mu, NULL) != 0) {
        free(ctx);
        return NULL;
    }
    if (cfg_in) ctx->cfg = *cfg_in;
    else        q4_prefill_evict_cfg_default(&ctx->cfg);
    for (uint32_t i = 0u; i < Q4_PREFILL_EVICT_MAX_FDS; i++) {
        ctx->fds[i].fd = -1;
    }
    return ctx;
}

void q4_prefill_evict_destroy(q4_prefill_evict_ctx_t *ctx) {
    if (!ctx) return;
    pthread_mutex_destroy(&ctx->mu);
    free(ctx);
}

int q4_prefill_evict_register_fd(q4_prefill_evict_ctx_t *ctx,
                                 int fd,
                                 uint64_t off,
                                 uint64_t len,
                                 const char *label) {
    if (!ctx || fd < 0) return -1;
    pthread_mutex_lock(&ctx->mu);
    int slot = -1;
    for (uint32_t i = 0u; i < Q4_PREFILL_EVICT_MAX_FDS; i++) {
        if (!ctx->fds[i].active) {
            ctx->fds[i].active = true;
            ctx->fds[i].fd     = fd;
            ctx->fds[i].off    = off;
            ctx->fds[i].len    = len;
            copy_label(ctx->fds[i].label, sizeof(ctx->fds[i].label), label);
            slot = (int)i;
            break;
        }
    }
    pthread_mutex_unlock(&ctx->mu);
    return slot;
}

int q4_prefill_evict_unregister_fd(q4_prefill_evict_ctx_t *ctx, int handle) {
    if (!ctx || handle < 0 || (uint32_t)handle >= Q4_PREFILL_EVICT_MAX_FDS) return -1;
    pthread_mutex_lock(&ctx->mu);
    ctx->fds[handle].active = false;
    ctx->fds[handle].fd     = -1;
    ctx->fds[handle].off    = 0ULL;
    ctx->fds[handle].len    = 0ULL;
    ctx->fds[handle].label[0] = '\0';
    pthread_mutex_unlock(&ctx->mu);
    return 0;
}

int q4_prefill_evict_register_host_buf(q4_prefill_evict_ctx_t *ctx,
                                       void **ptr_slot,
                                       size_t *bytes_slot,
                                       q4_evict_host_buf_kind_t kind,
                                       const char *label) {
    if (!ctx || !ptr_slot || !bytes_slot) return -1;
    if (kind != Q4_EVICT_BUF_MADVISE &&
        kind != Q4_EVICT_BUF_MUNMAP &&
        kind != Q4_EVICT_BUF_FREE) {
        return -1;
    }
    pthread_mutex_lock(&ctx->mu);
    int slot = -1;
    for (uint32_t i = 0u; i < Q4_PREFILL_EVICT_MAX_HOST_BUFS; i++) {
        if (!ctx->bufs[i].active) {
            ctx->bufs[i].active     = true;
            ctx->bufs[i].ptr_slot   = ptr_slot;
            ctx->bufs[i].bytes_slot = bytes_slot;
            ctx->bufs[i].kind       = kind;
            copy_label(ctx->bufs[i].label, sizeof(ctx->bufs[i].label), label);
            slot = (int)i;
            break;
        }
    }
    pthread_mutex_unlock(&ctx->mu);
    return slot;
}

int q4_prefill_evict_unregister_host_buf(q4_prefill_evict_ctx_t *ctx, int handle) {
    if (!ctx || handle < 0 || (uint32_t)handle >= Q4_PREFILL_EVICT_MAX_HOST_BUFS) return -1;
    pthread_mutex_lock(&ctx->mu);
    memset(&ctx->bufs[handle], 0, sizeof(ctx->bufs[handle]));
    pthread_mutex_unlock(&ctx->mu);
    return 0;
}

int q4_prefill_evict_register_runner(q4_prefill_evict_ctx_t *ctx,
                                     const char *name,
                                     q4_prefill_runner_evict_fn teardown_fn,
                                     void *user_ctx) {
    if (!ctx || !teardown_fn) return -1;
    pthread_mutex_lock(&ctx->mu);
    int slot = -1;
    for (uint32_t i = 0u; i < Q4_PREFILL_EVICT_MAX_RUNNERS; i++) {
        if (!ctx->runners[i].active) {
            ctx->runners[i].active      = true;
            ctx->runners[i].teardown_fn = teardown_fn;
            ctx->runners[i].user_ctx    = user_ctx;
            copy_label(ctx->runners[i].name, sizeof(ctx->runners[i].name), name);
            slot = (int)i;
            break;
        }
    }
    pthread_mutex_unlock(&ctx->mu);
    return slot;
}

int q4_prefill_evict_unregister_runner(q4_prefill_evict_ctx_t *ctx, int handle) {
    if (!ctx || handle < 0 || (uint32_t)handle >= Q4_PREFILL_EVICT_MAX_RUNNERS) return -1;
    pthread_mutex_lock(&ctx->mu);
    memset(&ctx->runners[handle], 0, sizeof(ctx->runners[handle]));
    pthread_mutex_unlock(&ctx->mu);
    return 0;
}

static uint64_t evict_one_host_buf(evict_host_buf_entry_t *e, size_t page_sz) {
    if (!e || !e->active || !e->ptr_slot || !e->bytes_slot) return 0ULL;
    void  *p = *e->ptr_slot;
    size_t n = *e->bytes_slot;
    if (!p || n == 0u) return 0ULL;

    if (e->kind == Q4_EVICT_BUF_MADVISE) {
#if defined(MADV_DONTNEED)
        uintptr_t addr = (uintptr_t)p;
        uintptr_t p_lo = (addr + (page_sz - 1u)) & ~(uintptr_t)(page_sz - 1u);
        uintptr_t end  = addr + n;
        uintptr_t p_hi = end & ~(uintptr_t)(page_sz - 1u);
        if (p_hi > p_lo) {
            size_t adv_len = (size_t)(p_hi - p_lo);
            if (madvise((void *)p_lo, adv_len, MADV_DONTNEED) == 0) {
                return (uint64_t)adv_len;
            }
        }
#endif
        (void)page_sz;
        return 0ULL;
    }

    if (e->kind == Q4_EVICT_BUF_MUNMAP) {
#if defined(MADV_DONTNEED)
        (void)madvise(p, n, MADV_DONTNEED);
#endif
        (void)munmap(p, n);
        *e->ptr_slot   = NULL;
        *e->bytes_slot = 0u;
        return (uint64_t)n;
    }

    /* Q4_EVICT_BUF_FREE */
    free(p);
    *e->ptr_slot   = NULL;
    *e->bytes_slot = 0u;
    return (uint64_t)n;
}

int q4_prefill_evict_run(q4_prefill_evict_ctx_t *ctx,
                         q4_prefill_evict_policy_t policy,
                         uint32_t prompt_tokens,
                         q4_prefill_evict_run_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!ctx) return -1;

    q4_prefill_evict_run_stats_t st;
    memset(&st, 0, sizeof(st));
    st.policy_applied = policy;
    if (policy == Q4_EVICT_POLICY_OFF) {
        if (out_stats) *out_stats = st;
        return 0;
    }

    const uint64_t t0 = q4_now_ns();
    q4_sys_info_t si0;
    q4_read_sys_info(&si0);
    st.vm_rss_before_mb = si0.vm_rss_mb;

    const size_t page_sz = q4_page_align_bytes();

    pthread_mutex_lock(&ctx->mu);

    /* Stage 1 (ALL active policies — fitq#131): POSIX_FADV_DONTNEED on streamed FDs */
    for (uint32_t i = 0u; i < Q4_PREFILL_EVICT_MAX_FDS; i++) {
        if (!ctx->fds[i].active || ctx->fds[i].fd < 0) continue;
        if (q4_fadvise_dontneed(ctx->fds[i].fd, ctx->fds[i].off, ctx->fds[i].len) == 0) {
            st.stage1_fds_advised++;
            st.stage1_fadvise_bytes += ctx->fds[i].len;
        }
    }

    const bool prompt_big_enough = (prompt_tokens == 0u || prompt_tokens >= ctx->cfg.min_prompt_tokens);

    /* Stage 2 (BALANCED & AGGRESSIVE — LiteRT#13339): Host transient scratch eviction */
    if (prompt_big_enough &&
        (policy == Q4_EVICT_POLICY_BALANCED || policy == Q4_EVICT_POLICY_AGGRESSIVE)) {
        for (uint32_t i = 0u; i < Q4_PREFILL_EVICT_MAX_HOST_BUFS; i++) {
            uint64_t rel = evict_one_host_buf(&ctx->bufs[i], page_sz);
            if (rel > 0ULL) {
                st.stage2_bufs_evicted++;
                st.stage2_bytes_released += rel;
            }
        }
    }

    /* Stage 3 snapshot: capture active callbacks under ctx->mu so user callbacks
     * execute with ctx->mu UNLOCKED (zero self-deadlock if callback calls
     * q4_prefill_evict_get_totals() or q4_prefill_evict_unregister_*()!). */
    struct {
        q4_prefill_runner_evict_fn fn;
        void                      *user_ctx;
    } snap_runners[Q4_PREFILL_EVICT_MAX_RUNNERS];
    uint32_t n_snap_runners = 0u;
    if (prompt_big_enough && policy == Q4_EVICT_POLICY_AGGRESSIVE) {
        for (uint32_t i = 0u; i < Q4_PREFILL_EVICT_MAX_RUNNERS; i++) {
            if (!ctx->runners[i].active || !ctx->runners[i].teardown_fn) continue;
            snap_runners[n_snap_runners].fn       = ctx->runners[i].teardown_fn;
            snap_runners[n_snap_runners].user_ctx = ctx->runners[i].user_ctx;
            n_snap_runners++;
        }
    }
    const uint64_t purge_min_bytes = ctx->cfg.purge_min_bytes;
    pthread_mutex_unlock(&ctx->mu);

    /* Stage 3 (AGGRESSIVE — LiteRT#13339): Ephemeral prefill-only runner/arena teardown (UNLOCKED) */
    for (uint32_t i = 0u; i < n_snap_runners; i++) {
        uint64_t rel = snap_runners[i].fn(snap_runners[i].user_ctx);
        if (rel > 0ULL) {
            st.stage3_runners_evicted++;
            st.stage3_bytes_released += rel;
        }
    }

    st.total_bytes_reclaimed = st.stage2_bytes_released + st.stage3_bytes_released;

    /* Stage 4 (BALANCED & AGGRESSIVE): Allocator purge gated on reclaimed threshold (UNLOCKED) */
    if (prompt_big_enough &&
        (policy == Q4_EVICT_POLICY_BALANCED || policy == Q4_EVICT_POLICY_AGGRESSIVE) &&
        st.total_bytes_reclaimed >= purge_min_bytes) {
        q4_purge_allocator_memory();
#if defined(__GLIBC__)
        (void)malloc_trim(0);
#endif
        st.stage4_allocator_purged = true;
    }

    pthread_mutex_lock(&ctx->mu);
    ctx->totals.runs++;
    ctx->totals.stage1_calls       += (uint64_t)st.stage1_fds_advised;
    ctx->totals.stage2_bytes_total += st.stage2_bytes_released;
    ctx->totals.stage3_bytes_total += st.stage3_bytes_released;
    if (st.stage4_allocator_purged) ctx->totals.stage4_purges++;
    pthread_mutex_unlock(&ctx->mu);

    q4_sys_info_t si1;
    q4_read_sys_info(&si1);
    st.vm_rss_after_mb = si1.vm_rss_mb;
    st.elapsed_ms      = (double)(q4_now_ns() - t0) * 1e-6;

    if (out_stats) *out_stats = st;
    return 0;
}

int q4_prefill_evict_run_for_engine(q4_prefill_evict_ctx_t *ctx,
                                    const q4_engine_t *eng,
                                    uint32_t prompt_tokens,
                                    q4_prefill_evict_run_stats_t *out_stats) {
    if (!ctx || !eng) return -1;
    q4_sys_info_t si;
    q4_read_sys_info(&si);
    const uint32_t ram_budget = q4_engine_ram_budget_mb(eng);
    const bool     ufs_spill  = q4_engine_is_ufs_spill_mode(eng);
    q4_prefill_evict_policy_t pol = q4_prefill_evict_select_policy(
        ram_budget, si.mem_total_mb, si.mem_avail_mb, ufs_spill, &ctx->cfg);
    return q4_prefill_evict_run(ctx, pol, prompt_tokens, out_stats);
}

void q4_prefill_evict_get_totals(const q4_prefill_evict_ctx_t *ctx,
                                 q4_prefill_evict_totals_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ctx) return;
    q4_prefill_evict_ctx_t *mc = (q4_prefill_evict_ctx_t *)ctx;
    pthread_mutex_lock(&mc->mu);
    *out = mc->totals;
    pthread_mutex_unlock(&mc->mu);
}
