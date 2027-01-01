/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_8gb_hopt_sota.c - Clean-room v4.2 8 GB UFS Streaming & H-OPT SOTA Implementation
 *
 * Zero third-party dependencies, strict C11 (-Wall -Wextra -Werror), zero hot-loop
 * malloc/free on I/O pool & _ws workspace paths, zero io_uring, zero O_DIRECT into
 * ION/DMA-BUF VM_PFNMAP pages.
 */
#define _GNU_SOURCE
#include "q4_8gb_hopt_sota.h"
#include "q4_runtime.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#  ifdef MAP_ANON
#    define MAP_ANONYMOUS MAP_ANON
#  endif
#endif

/* =========================================================================
 * 1. Thread-Local Page/4KiB-Aligned mmap O_DIRECT Bounce Pool (HKV#45)
 * ========================================================================= */
typedef struct q4_odirect_tls_slot {
    uint8_t *buf;
    size_t   cap;
    bool     in_use;
} q4_odirect_tls_slot_t;

static pthread_once_t        g_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t         g_tls_key;
static bool                  g_tls_key_ok = false;
static pthread_mutex_t       g_tls_mu = PTHREAD_MUTEX_INITIALIZER;
static q4_odirect_tls_slot_t g_tls_slots[Q4_ODIRECT_TLS_MAX_THREADS];

static _Thread_local q4_odirect_tls_slot_t *g_tls_my_slot = NULL;

static _Atomic uint64_t g_stat_hits       = 0ULL;
static _Atomic uint64_t g_stat_misses     = 0ULL;
static _Atomic uint64_t g_stat_grows      = 0ULL;
static _Atomic uint64_t g_stat_trims      = 0ULL;
static _Atomic uint64_t g_stat_oversized  = 0ULL;
static _Atomic uint64_t g_stat_active_thr = 0ULL;
static _Atomic uint64_t g_stat_mapped_cur = 0ULL;
static _Atomic uint64_t g_stat_mapped_pk  = 0ULL;

static size_t odirect_align_bytes(void) {
    long ps = sysconf(_SC_PAGESIZE);
    size_t align = (ps > 0) ? (size_t)ps : (size_t)Q4_ODIRECT_TLS_MIN_ALIGN;
    if (align < (size_t)Q4_ODIRECT_TLS_MIN_ALIGN) align = (size_t)Q4_ODIRECT_TLS_MIN_ALIGN;
    /* Sanity-check power-of-two alignment */
    if ((align & (align - 1u)) != 0u) align = (size_t)Q4_ODIRECT_TLS_MIN_ALIGN;
    return align;
}

static size_t odirect_round_up(size_t bytes, size_t align) {
    if (bytes == 0u) return align;
    if (bytes > SIZE_MAX - align) return 0u;
    return (bytes + align - 1u) & ~(align - 1u);
}

static void odirect_update_peak(uint64_t cur) {
    uint64_t pk = atomic_load_explicit(&g_stat_mapped_pk, memory_order_relaxed);
    while (cur > pk) {
        if (atomic_compare_exchange_weak_explicit(&g_stat_mapped_pk, &pk, cur,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed)) {
            break;
        }
    }
}

static void odirect_release_slot(q4_odirect_tls_slot_t *slot) {
    if (!slot) return;
    uint8_t *buf = NULL;
    size_t   cap = 0u;
    pthread_mutex_lock(&g_tls_mu);
    if (slot->in_use) {
        buf = slot->buf;
        cap = slot->cap;
        slot->buf    = NULL;
        slot->cap    = 0u;
        slot->in_use = false;
        atomic_fetch_sub_explicit(&g_stat_active_thr, 1ULL, memory_order_relaxed);
    }
    pthread_mutex_unlock(&g_tls_mu);
    if (buf && cap > 0u) {
        (void)munmap(buf, cap);
        atomic_fetch_sub_explicit(&g_stat_mapped_cur, (uint64_t)cap, memory_order_relaxed);
    }
}

static void odirect_tls_destructor(void *ptr) {
    q4_odirect_tls_slot_t *slot = (q4_odirect_tls_slot_t *)ptr;
    g_tls_my_slot = NULL;
    odirect_release_slot(slot);
}

static void odirect_tls_atexit(void) {
    /* Only unmap the calling thread's own slot; never cross-thread munmap live workers. */
    q4_odirect_tls_destroy_current();
}

static void odirect_tls_init_once(void) {
    if (pthread_key_create(&g_tls_key, odirect_tls_destructor) == 0) {
        g_tls_key_ok = true;
    }
    (void)atexit(odirect_tls_atexit);
}

uint8_t *q4_odirect_slab_alloc(size_t min_bytes, size_t *out_mapped_bytes) {
    if (out_mapped_bytes) *out_mapped_bytes = 0u;
    if (min_bytes == 0u || min_bytes > (64u * 1024u * 1024u)) return NULL;
    const size_t align = odirect_align_bytes();
    const size_t need  = odirect_round_up(min_bytes, align);
    if (need == 0u) return NULL;
    void *p = mmap(NULL, need, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || !p) return NULL;
    if (out_mapped_bytes) *out_mapped_bytes = need;
    return (uint8_t *)p;
}

void q4_odirect_slab_free(uint8_t *ptr, size_t mapped_bytes) {
    if (ptr && mapped_bytes > 0u) {
        (void)munmap(ptr, mapped_bytes);
    }
}

uint64_t q4_odirect_slab_dontneed(uint8_t *ptr, size_t mapped_bytes) {
    if (!ptr || mapped_bytes == 0u) return 0ULL;
#if defined(MADV_DONTNEED)
    if (madvise(ptr, mapped_bytes, MADV_DONTNEED) == 0) {
        return (uint64_t)mapped_bytes;
    }
#endif
    return 0ULL;
}

uint8_t *q4_odirect_tls_acquire(size_t min_bytes, size_t *out_cap, bool *out_ephemeral) {
    if (out_cap) *out_cap = 0u;
    if (out_ephemeral) *out_ephemeral = false;
    if (min_bytes == 0u || min_bytes > (64u * 1024u * 1024u)) return NULL;

    (void)pthread_once(&g_tls_once, odirect_tls_init_once);

    const size_t align = odirect_align_bytes();
    const size_t need  = odirect_round_up(min_bytes, align);
    if (need == 0u) return NULL;

    /* Requests exceeding persistent per-thread cap use an ephemeral one-shot mmap */
    if (need > (size_t)Q4_ODIRECT_TLS_MAX_BYTES) {
        size_t mapped = 0u;
        uint8_t *ep = q4_odirect_slab_alloc(need, &mapped);
        if (!ep) return NULL;
        atomic_fetch_add_explicit(&g_stat_oversized, 1ULL, memory_order_relaxed);
        if (out_cap) *out_cap = mapped;
        if (out_ephemeral) *out_ephemeral = true;
        return ep;
    }

    /* Fast lock-free hot path: current thread already owns a sufficient mmap slab */
    q4_odirect_tls_slot_t *slot = g_tls_my_slot;
    if (slot && slot->buf && slot->cap >= need) {
        atomic_fetch_add_explicit(&g_stat_hits, 1ULL, memory_order_relaxed);
        if (out_cap) *out_cap = slot->cap;
        return slot->buf;
    }

    /* Cold path: allocate slot on first call for this thread or grow up to 4 MiB cap */
    if (!slot && g_tls_key_ok) {
        pthread_mutex_lock(&g_tls_mu);
        for (uint32_t i = 0u; i < Q4_ODIRECT_TLS_MAX_THREADS; i++) {
            if (!g_tls_slots[i].in_use) {
                g_tls_slots[i].in_use = true;
                g_tls_slots[i].buf    = NULL;
                g_tls_slots[i].cap    = 0u;
                slot = &g_tls_slots[i];
                atomic_fetch_add_explicit(&g_stat_active_thr, 1ULL, memory_order_relaxed);
                break;
            }
        }
        pthread_mutex_unlock(&g_tls_mu);
        if (slot) {
            if (pthread_setspecific(g_tls_key, slot) != 0) {
                odirect_release_slot(slot);
                slot = NULL;
            } else {
                g_tls_my_slot = slot;
            }
        }
    }

    if (!slot) {
        /* All 256 persistent thread slots busy -> safe ephemeral mmap fallback */
        size_t mapped = 0u;
        uint8_t *ep = q4_odirect_slab_alloc(need, &mapped);
        if (!ep) return NULL;
        atomic_fetch_add_explicit(&g_stat_oversized, 1ULL, memory_order_relaxed);
        if (out_cap) *out_cap = mapped;
        if (out_ephemeral) *out_ephemeral = true;
        return ep;
    }

    size_t target_cap = (size_t)Q4_ODIRECT_TLS_INIT_BYTES;
    if (slot->cap > target_cap) target_cap = slot->cap;
    while (target_cap < need && target_cap < (size_t)Q4_ODIRECT_TLS_MAX_BYTES) {
        size_t doubled = target_cap * 2u;
        target_cap = (doubled > (size_t)Q4_ODIRECT_TLS_MAX_BYTES)
                   ? (size_t)Q4_ODIRECT_TLS_MAX_BYTES : doubled;
    }
    if (target_cap < need) target_cap = need;
    target_cap = odirect_round_up(target_cap, align);
    if (target_cap == 0u) return NULL;

    size_t mapped = 0u;
    uint8_t *nb = q4_odirect_slab_alloc(target_cap, &mapped);
    if (!nb) return NULL;

    const bool was_grow = (slot->buf != NULL);
    if (slot->buf && slot->cap > 0u) {
        (void)munmap(slot->buf, slot->cap);
        atomic_fetch_sub_explicit(&g_stat_mapped_cur, (uint64_t)slot->cap, memory_order_relaxed);
    }
    slot->buf = nb;
    slot->cap = mapped;

    uint64_t cur = atomic_fetch_add_explicit(&g_stat_mapped_cur, (uint64_t)mapped,
                                             memory_order_relaxed) + (uint64_t)mapped;
    odirect_update_peak(cur);
    if (was_grow) {
        atomic_fetch_add_explicit(&g_stat_grows, 1ULL, memory_order_relaxed);
    } else {
        atomic_fetch_add_explicit(&g_stat_misses, 1ULL, memory_order_relaxed);
    }

    if (out_cap) *out_cap = mapped;
    return nb;
}

void q4_odirect_tls_release(uint8_t *buf, size_t cap, bool ephemeral) {
    if (ephemeral && buf && cap > 0u) {
        q4_odirect_slab_free(buf, cap);
    }
}

uint64_t q4_odirect_tls_trim(void) {
    q4_odirect_tls_slot_t *slot = g_tls_my_slot;
    if (!slot || !slot->buf || slot->cap == 0u) return 0ULL;
    uint64_t adv = q4_odirect_slab_dontneed(slot->buf, slot->cap);
    if (adv > 0ULL) {
        atomic_fetch_add_explicit(&g_stat_trims, 1ULL, memory_order_relaxed);
    }
    return adv;
}

void q4_odirect_tls_destroy_current(void) {
    q4_odirect_tls_slot_t *slot = g_tls_my_slot;
    if (!slot) return;
    g_tls_my_slot = NULL;
    if (g_tls_key_ok) {
        (void)pthread_setspecific(g_tls_key, NULL);
    }
    odirect_release_slot(slot);
}

void q4_odirect_tls_get_stats(q4_odirect_tls_stats_t *out) {
    if (!out) return;
    out->pool_hits            = atomic_load_explicit(&g_stat_hits, memory_order_relaxed);
    out->pool_misses_mmap     = atomic_load_explicit(&g_stat_misses, memory_order_relaxed);
    out->pool_grows           = atomic_load_explicit(&g_stat_grows, memory_order_relaxed);
    out->pool_trims           = atomic_load_explicit(&g_stat_trims, memory_order_relaxed);
    out->pool_oversized_calls = atomic_load_explicit(&g_stat_oversized, memory_order_relaxed);
    out->active_threads       = atomic_load_explicit(&g_stat_active_thr, memory_order_relaxed);
    out->mapped_bytes_current = atomic_load_explicit(&g_stat_mapped_cur, memory_order_relaxed);
    out->mapped_bytes_peak    = atomic_load_explicit(&g_stat_mapped_pk, memory_order_relaxed);
}

void q4_odirect_tls_reset_stats(void) {
    atomic_store_explicit(&g_stat_hits, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&g_stat_misses, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&g_stat_grows, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&g_stat_trims, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&g_stat_oversized, 0ULL, memory_order_relaxed);
    uint64_t cur = atomic_load_explicit(&g_stat_mapped_cur, memory_order_relaxed);
    atomic_store_explicit(&g_stat_mapped_pk, cur, memory_order_relaxed);
}

/* =========================================================================
 * 2. Zero-I/O Prefill Ring-to-Cache Top-K Expert Harvest & Tail-Hit
 *    Preservation (llama.cpp#34660 Item #6 + MobiInfer#560)
 * ========================================================================= */
void q4_prefill_harvest_init(q4_prefill_harvest_t *h,
                             uint32_t num_layers,
                             uint32_t experts_per_layer) {
    if (!h) return;
    memset(h, 0, sizeof(*h));
    if (num_layers == 0u || num_layers > Q4_HARVEST_MAX_LAYERS) {
        num_layers = Q4_HARVEST_MAX_LAYERS;
    }
    if (experts_per_layer == 0u || experts_per_layer > Q4_HARVEST_MAX_EXPERTS) {
        experts_per_layer = Q4_HARVEST_MAX_EXPERTS;
    }
    h->num_layers        = num_layers;
    h->experts_per_layer = experts_per_layer;
    /* Default outlier pin: final trunk layer (blk.39 on 40L Qwen4-35B-A3B) */
    h->outlier_layer_mask = 1ULL << (num_layers - 1u);
}

void q4_prefill_harvest_reset(q4_prefill_harvest_t *h) {
    if (!h) return;
    const uint32_t nl = h->num_layers;
    const uint32_t ne = h->experts_per_layer;
    const uint64_t om = h->outlier_layer_mask;
    memset(h, 0, sizeof(*h));
    h->num_layers         = nl;
    h->experts_per_layer  = ne;
    h->outlier_layer_mask = om;
}

void q4_prefill_harvest_record_layer(q4_prefill_harvest_t *h,
                                     uint32_t layer_id,
                                     const uint32_t *counts,
                                     uint32_t n_experts) {
    if (!h || !counts || layer_id >= h->num_layers || layer_id >= Q4_HARVEST_MAX_LAYERS) return;
    uint32_t n_e = (n_experts < h->experts_per_layer) ? n_experts : h->experts_per_layer;
    if (n_e > Q4_HARVEST_MAX_EXPERTS) n_e = Q4_HARVEST_MAX_EXPERTS;
    uint64_t sum = 0ULL;
    for (uint32_t e = 0u; e < n_e; e++) {
        uint32_t c = counts[e];
        if (c > 0u) {
            uint64_t next = (uint64_t)h->counts[layer_id][e] + (uint64_t)c;
            h->counts[layer_id][e] = (next > UINT32_MAX) ? UINT32_MAX : (uint32_t)next;
            sum += (uint64_t)c;
        }
    }
    h->layer_total_routes[layer_id] += sum;
}

void q4_prefill_harvest_record_ids(q4_prefill_harvest_t *h,
                                   uint32_t layer_id,
                                   const uint16_t *expert_ids,
                                   uint32_t n_ids) {
    if (!h || !expert_ids || layer_id >= h->num_layers || layer_id >= Q4_HARVEST_MAX_LAYERS) return;
    uint32_t limit = h->experts_per_layer;
    if (limit > Q4_HARVEST_MAX_EXPERTS) limit = Q4_HARVEST_MAX_EXPERTS;
    for (uint32_t i = 0u; i < n_ids; i++) {
        uint16_t eid = expert_ids[i];
        if ((uint32_t)eid < limit) {
            if (h->counts[layer_id][eid] < UINT32_MAX) {
                h->counts[layer_id][eid]++;
            }
            h->layer_total_routes[layer_id]++;
        }
    }
}

uint8_t q4_prefill_harvest_clock_ref_for_rank(uint32_t rank,
                                              uint32_t capacity,
                                              bool is_outlier_layer) {
    if (capacity == 0u) return Q4_HARVEST_CLOCK_TIER3;
    if (rank >= capacity) return Q4_HARVEST_CLOCK_TIER3;
    /* Rank-tiered 6/3/1/0 clock_ref: top 25% -> 6, 25-50% -> 3, 50-75% -> 1, tail -> 0.
     * Outlier layer (blk.39) elevates top 50% into Tier-0 (clock_ref=6) protection. */
    const uint32_t q1 = (capacity + 3u) / 4u;
    const uint32_t q2 = (capacity + 1u) / 2u;
    const uint32_t q3 = (capacity * 3u + 3u) / 4u;
    if (is_outlier_layer && rank < q2) return Q4_HARVEST_CLOCK_TIER0;
    if (rank < q1) return Q4_HARVEST_CLOCK_TIER0;
    if (rank < q2) return Q4_HARVEST_CLOCK_TIER1;
    if (rank < q3) return Q4_HARVEST_CLOCK_TIER2;
    return Q4_HARVEST_CLOCK_TIER3;
}

int q4_prefill_harvest_plan_layer(const q4_prefill_harvest_t *h,
                                  uint32_t layer_id,
                                  uint32_t cache_cap_for_layer,
                                  const uint8_t *in_cache_mask256,
                                  const uint8_t *in_ring_mask256,
                                  const uint8_t *in_t2_tail_mask256,
                                  q4_harvest_plan_t *out_plan) {
    if (!h || !out_plan || layer_id >= h->num_layers || layer_id >= Q4_HARVEST_MAX_LAYERS) {
        return -1;
    }
    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->layer_id = layer_id;
    out_plan->ufs_bytes_required = 0ULL;

    uint32_t n_e = h->experts_per_layer;
    if (n_e > Q4_HARVEST_MAX_EXPERTS) n_e = Q4_HARVEST_MAX_EXPERTS;

    uint16_t order[Q4_HARVEST_MAX_EXPERTS];
    uint32_t n_nz = 0u;
    for (uint32_t e = 0u; e < n_e; e++) {
        if (h->counts[layer_id][e] > 0u) {
            order[n_nz++] = (uint16_t)e;
        }
    }
    if (n_nz == 0u || cache_cap_for_layer == 0u) return 0;

    /* Deterministic insertion sort: (count DESC, expert_id ASC) */
    for (uint32_t i = 1u; i < n_nz; i++) {
        uint16_t ke = order[i];
        uint32_t kc = h->counts[layer_id][ke];
        uint32_t j  = i;
        while (j > 0u) {
            uint16_t pe = order[j - 1u];
            uint32_t pc = h->counts[layer_id][pe];
            if (pc > kc || (pc == kc && pe <= ke)) break;
            order[j] = pe;
            j--;
        }
        order[j] = ke;
    }

    const bool is_outlier = (layer_id < 64u) && (((h->outlier_layer_mask >> layer_id) & 1ULL) != 0ULL);
    const uint32_t top_k  = (cache_cap_for_layer < n_nz) ? cache_cap_for_layer : n_nz;

    for (uint32_t r = 0u; r < top_k; r++) {
        const uint16_t eid = order[r];
        uint8_t loc = Q4_HARVEST_SRC_NOT_IN_RAM;
        if (in_cache_mask256 && in_cache_mask256[eid]) {
            loc = Q4_HARVEST_SRC_IN_CACHE;
        } else if (in_ring_mask256 && in_ring_mask256[eid]) {
            loc = Q4_HARVEST_SRC_IN_RING;
        } else if (in_t2_tail_mask256 && in_t2_tail_mask256[eid]) {
            loc = Q4_HARVEST_SRC_IN_T2_TAIL;
        }

        if (loc == Q4_HARVEST_SRC_NOT_IN_RAM) {
            /* Strictly zero-I/O: NEVER schedule Flash/UFS reads during harvest! */
            out_plan->n_skipped_not_in_ram++;
            continue;
        }

        const uint8_t cref = q4_prefill_harvest_clock_ref_for_rank(r, top_k, is_outlier);
        const uint8_t pin  = (is_outlier && cref == Q4_HARVEST_CLOCK_TIER0) ? 1u : 0u;

        q4_harvest_entry_t *ent = &out_plan->entries[out_plan->n_entries++];
        ent->expert_id      = eid;
        ent->clock_ref      = cref;
        ent->is_outlier_pin = pin;
        ent->src_location   = loc;
        ent->count          = h->counts[layer_id][eid];

        if (loc == Q4_HARVEST_SRC_IN_CACHE)        out_plan->n_promote_in_place++;
        else if (loc == Q4_HARVEST_SRC_IN_RING)    out_plan->n_copy_from_ring++;
        else if (loc == Q4_HARVEST_SRC_IN_T2_TAIL) out_plan->n_preserve_tail++;
        if (pin) out_plan->n_outlier_pinned++;
    }

    return 0;
}

int q4_prefill_harvest_execute_zero_io(q4_prefill_harvest_t *h,
                                       const q4_harvest_plan_t *plan,
                                       q4_harvest_ram_copy_fn copy_cb,
                                       void *user) {
    if (!h || !plan) return -1;
    if (plan->ufs_bytes_required != 0ULL) return -1;

    for (uint32_t i = 0u; i < plan->n_entries; i++) {
        const q4_harvest_entry_t *e = &plan->entries[i];
        if (e->src_location == Q4_HARVEST_SRC_NOT_IN_RAM) continue;

        uint64_t copied = 0ULL;
        if (copy_cb) {
            int rc = copy_cb(user, plan->layer_id, e->expert_id,
                             e->src_location, e->clock_ref,
                             e->is_outlier_pin != 0u, &copied);
            if (rc != 0) return rc;
        }
        if (e->src_location == Q4_HARVEST_SRC_IN_CACHE) {
            h->stat_zero_io_promotions++;
        } else if (e->src_location == Q4_HARVEST_SRC_IN_RING) {
            h->stat_ram_ring_copies++;
            h->stat_ufs_bytes_avoided += copied;
        } else if (e->src_location == Q4_HARVEST_SRC_IN_T2_TAIL) {
            h->stat_tail_hits_preserved++;
            h->stat_ufs_bytes_avoided += copied;
        }
    }
    return 0;
}

/* =========================================================================
 * 3. Per-Layer Eviction-Floor Protection, KV-over-MoE Pressure Ladder &
 *    Urgent Demand Zero-Cooldown Bypass (MobiInfer#776/#721/#777)
 * ========================================================================= */
uint32_t q4_evict_floor_compute_auto(uint32_t max_resident_chunks,
                                     uint32_t n_layers,
                                     uint32_t base_chunks,
                                     uint32_t chunks_per_layer) {
    if (n_layers == 0u || chunks_per_layer == 0u) return base_chunks;
    uint32_t upper = (chunks_per_layer > 1u) ? (chunks_per_layer - 1u) : 0u;
    if (base_chunks > upper) return base_chunks;
    uint32_t raw = max_resident_chunks / n_layers;
    if (raw < base_chunks) return base_chunks;
    if (raw > upper) return upper;
    return raw;
}

int q4_evict_floor_plan(const uint32_t *layer_res,
                        const uint32_t *layer_min_floor,
                        const uint64_t *layer_chunk_bytes,
                        uint32_t n_layers,
                        uint32_t chunks_per_layer,
                        uint32_t base_chunks,
                        uint32_t max_resident_chunks,
                        uint64_t outlier_protect_mask,
                        uint64_t target_reclaim_bytes,
                        bool allow_pass2_fallback,
                        q4_evict_floor_plan_t *out_plan,
                        uint32_t *out_final_res) {
    if (!layer_res || !layer_chunk_bytes || !out_plan ||
        n_layers == 0u || n_layers > Q4_EVICT_FLOOR_MAX_LAYERS) {
        return -1;
    }
    memset(out_plan, 0, sizeof(*out_plan));

    uint32_t cur_res[Q4_EVICT_FLOOR_MAX_LAYERS];
    uint32_t eff_floor[Q4_EVICT_FLOOR_MAX_LAYERS];
    const uint32_t auto_floor = q4_evict_floor_compute_auto(
        max_resident_chunks, n_layers, base_chunks, chunks_per_layer);
    out_plan->auto_pressure_floor = auto_floor;

    for (uint32_t l = 0u; l < n_layers; l++) {
        cur_res[l] = (chunks_per_layer > 0u && layer_res[l] > chunks_per_layer)
                   ? chunks_per_layer : layer_res[l];
        uint32_t fl = auto_floor;
        if (layer_min_floor && layer_min_floor[l] > fl) fl = layer_min_floor[l];
        if (fl < base_chunks) fl = base_chunks;
        eff_floor[l] = fl;
    }

    if (target_reclaim_bytes == 0ULL) {
        out_plan->target_met = true;
        if (out_final_res) memcpy(out_final_res, cur_res, (size_t)n_layers * sizeof(uint32_t));
        return 0;
    }

    /* Two-pass contiguous suffix eviction:
     *   Pass 1: strictly protect eff_floor[l], evicting deepest-surplus layer tail first
     *           (tie-break: non-outlier before outlier, higher layer_id first).
     *   Pass 2: deadlock fallback down to base_chunks only if Pass 1 < target. */
    for (uint8_t pass = 1u; pass <= 2u; pass++) {
        if (pass == 2u && !allow_pass2_fallback) break;
        while (out_plan->total_reclaimed_bytes < target_reclaim_bytes &&
               out_plan->n_steps < Q4_EVICT_FLOOR_MAX_STEPS) {
            int32_t  best_l       = -1;
            uint32_t best_surplus = 0u;
            bool     best_outlier = true;

            for (uint32_t l = 0u; l < n_layers; l++) {
                if (layer_chunk_bytes[l] == 0ULL) continue;
                uint32_t floor_l = (pass == 1u) ? eff_floor[l] : base_chunks;
                if (cur_res[l] <= floor_l) continue;
                uint32_t surplus = cur_res[l] - floor_l;
                bool is_out = (l < 64u) && (((outlier_protect_mask >> l) & 1ULL) != 0ULL);

                bool pick = false;
                if (best_l < 0) {
                    pick = true;
                } else if (surplus > best_surplus) {
                    pick = true;
                } else if (surplus == best_surplus) {
                    if (!is_out && best_outlier) pick = true;
                    else if (is_out == best_outlier && (int32_t)l > best_l) pick = true;
                }
                if (pick) {
                    best_l       = (int32_t)l;
                    best_surplus = surplus;
                    best_outlier = is_out;
                }
            }
            if (best_l < 0) break;

            const uint32_t l = (uint32_t)best_l;
            cur_res[l]--;
            q4_evict_floor_step_t *st = &out_plan->steps[out_plan->n_steps++];
            st->layer_id    = (uint16_t)l;
            st->chunk_idx   = (uint16_t)cur_res[l];
            st->chunk_bytes = layer_chunk_bytes[l];
            st->pass_id     = pass;

            out_plan->total_reclaimed_bytes += layer_chunk_bytes[l];
            if (pass == 1u) out_plan->pass1_evictions++;
            else            out_plan->pass2_fallback_evictions++;
        }
        if (out_plan->total_reclaimed_bytes >= target_reclaim_bytes) break;
    }

    out_plan->target_met = (out_plan->total_reclaimed_bytes >= target_reclaim_bytes);
    if (out_final_res) {
        memcpy(out_final_res, cur_res, (size_t)n_layers * sizeof(uint32_t));
    }
    return 0;
}

void q4_pressure_ladder_init(q4_pressure_ladder_state_t *st, bool sticky_no_regrow) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->sticky_no_regrow = sticky_no_regrow;
}

void q4_pressure_ladder_plan_shrink(q4_pressure_ladder_state_t *st,
                                    uint64_t target_reclaim_bytes,
                                    uint64_t avail_ephemeral_bytes,
                                    uint64_t avail_moe_reclaim_bytes,
                                    uint64_t avail_kv_spill_bytes,
                                    bool is_emergency,
                                    q4_pressure_ladder_shrink_plan_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));

    uint64_t remaining = target_reclaim_bytes;
    if (avail_ephemeral_bytes > 0ULL && (is_emergency || remaining > 0ULL)) {
        out->actions[out->n_actions++] = Q4_LADDER_TRIM_EPHEMERAL;
        uint64_t take = (is_emergency || avail_ephemeral_bytes <= remaining)
                      ? avail_ephemeral_bytes : remaining;
        out->ephemeral_target_bytes = take;
        remaining = (remaining > take) ? (remaining - take) : 0ULL;
    }

    /* Speculative-priority KV-over-MoE ladder (MobiInfer#721):
     * ALWAYS shrink stateless MoE weight chunks BEFORE spilling active KV pages! */
    if (avail_moe_reclaim_bytes > 0ULL && (is_emergency || remaining > 0ULL)) {
        out->actions[out->n_actions++] = Q4_LADDER_SHRINK_MOE;
        uint64_t take = (is_emergency || avail_moe_reclaim_bytes <= remaining)
                      ? avail_moe_reclaim_bytes : remaining;
        out->moe_target_bytes = take;
        remaining = (remaining > take) ? (remaining - take) : 0ULL;
        if (st) {
            st->moe_shrunk_bytes += take;
            st->stat_moe_first_shrinks++;
        }
    }

    if ((is_emergency || remaining > 0ULL) && avail_kv_spill_bytes > 0ULL) {
        out->actions[out->n_actions++] = Q4_LADDER_SPILL_KV;
        uint64_t take = (is_emergency || avail_kv_spill_bytes <= remaining)
                      ? avail_kv_spill_bytes : remaining;
        out->kv_target_bytes = take;
        out->kv_spared       = false;
        if (st) {
            st->kv_spilled_bytes += take;
            st->kv_unpinned       = true;
        }
    } else {
        out->kv_spared = true;
        if (st && target_reclaim_bytes > 0ULL) {
            st->stat_kv_spills_avoided++;
        }
    }
}

void q4_pressure_ladder_plan_restore(q4_pressure_ladder_state_t *st,
                                     bool force_override_sticky,
                                     q4_pressure_ladder_restore_plan_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!st) return;

    /* Always restore unpinned/spilled KV BEFORE MoE chunk regrowth! */
    if (st->kv_unpinned || st->kv_spilled_bytes > 0ULL) {
        out->actions[out->n_actions++] = Q4_LADDER_RESTORE_KV;
        out->restore_kv_first = true;
        st->kv_unpinned       = false;
        st->kv_spilled_bytes  = 0ULL;
        st->stat_kv_first_restores++;
    }

    const bool can_regrow = (!st->sticky_no_regrow || force_override_sticky);
    if (can_regrow && st->moe_shrunk_bytes > 0ULL) {
        out->actions[out->n_actions++] = Q4_LADDER_REGROW_MOE;
        out->allow_moe_regrow = true;
        st->moe_shrunk_bytes  = 0ULL;
    }
}

bool q4_pressure_ladder_on_session_reset(q4_pressure_ladder_state_t *st) {
    if (!st) return false;
    if (st->kv_unpinned || st->kv_spilled_bytes > 0ULL) {
        /* Immediate resident KV restore on session/context reset without MoE churn */
        st->kv_unpinned      = false;
        st->kv_spilled_bytes = 0ULL;
        st->stat_reset_immediate_kv_restores++;
        return true;
    }
    return false;
}

void q4_urgent_cooldown_init(q4_urgent_cooldown_t *c,
                             uint64_t shrink_low_kb,
                             uint32_t routine_cooldown_ms) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
    c->shrink_low_kb       = shrink_low_kb;
    c->routine_cooldown_ns = (uint64_t)routine_cooldown_ms * 1000000ULL;
}

void q4_urgent_cooldown_eval(q4_urgent_cooldown_t *c,
                             uint64_t now_monotonic_ns,
                             uint64_t mem_avail_kb,
                             uint64_t caller_low_kb,
                             uint32_t need_mb,
                             uint32_t cooldown_ms,
                             q4_urgent_decision_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!c) return;

    const uint64_t eff_low_kb = (caller_low_kb > c->shrink_low_kb)
                              ? caller_low_kb : c->shrink_low_kb;
    const uint64_t need_kb    = (uint64_t)need_mb * 1024ULL;
    uint64_t deficit_kb       = (mem_avail_kb < eff_low_kb) ? (eff_low_kb - mem_avail_kb) : 0ULL;
    if (need_kb > deficit_kb) deficit_kb = need_kb;

    out->eff_low_kb              = eff_low_kb;
    out->deficit_kb              = deficit_kb;
    out->next_routine_allowed_ns = c->next_routine_allowed_ns;

    const bool urgent_req = (cooldown_ms == 0u && need_mb > 0u);
    const bool under_low  = (mem_avail_kb < eff_low_kb);

    if (!urgent_req && !under_low) {
        return;
    }

    if (urgent_req) {
        /* MobiInfer#777: urgent bypass fires immediately & NEVER rewinds routine deadline! */
        out->should_shrink     = true;
        out->bypassed_cooldown = (now_monotonic_ns < c->next_routine_allowed_ns);
        c->stat_urgent_bypasses++;
        out->next_routine_allowed_ns = c->next_routine_allowed_ns;
        return;
    }

    /* Routine pressure check honors monotonic next_routine_allowed_ns */
    if (now_monotonic_ns < c->next_routine_allowed_ns) {
        out->should_shrink = false;
        c->stat_cooldown_blocks++;
        return;
    }

    out->should_shrink = true;
    c->stat_routine_triggers++;
    const uint64_t cd_ns = (cooldown_ms > 0u)
                         ? ((uint64_t)cooldown_ms * 1000000ULL)
                         : c->routine_cooldown_ns;
    const uint64_t next_dl = (now_monotonic_ns <= UINT64_MAX - cd_ns)
                           ? (now_monotonic_ns + cd_ns) : UINT64_MAX;
    if (next_dl > c->next_routine_allowed_ns) {
        c->next_routine_allowed_ns = next_dl;
    }
    out->next_routine_allowed_ns = c->next_routine_allowed_ns;
}

/* =========================================================================
 * 4. H-OPT Finite-Horizon Eviction/Prefetch + Calibrated Lattice Tree
 *    (tau=1.5) & Full B=8 / K_v=2..5 Prefix Split (arXiv:2612.35846 +
 *    llama.cpp#36131 + llama.cpp#35503)
 * ========================================================================= */
float q4_tree_calib_env_tau(void) {
    const char *env = getenv("Q4_TREE_CALIB_TAU");
    if (!env || !env[0]) return Q4_TREE_CALIB_TAU_DEFAULT;
    if (strcmp(env, "off") == 0 || strcmp(env, "OFF") == 0 ||
        strcmp(env, "0") == 0 || strcmp(env, "none") == 0) {
        return 1.0f;
    }
    char *endp = NULL;
    float v = strtof(env, &endp);
    if (!endp || endp == env || !isfinite(v) || v < 0.5f || v > 4.0f) {
        return Q4_TREE_CALIB_TAU_DEFAULT;
    }
    return v;
}

int q4_tree_build_calibrated_lattice_k8(uint32_t anchor_tok,
                                        const uint32_t *cand_ids,
                                        const float *cand_probs,
                                        const float *cand_cold_penalty,
                                        uint32_t n_slots,
                                        uint32_t top_c,
                                        uint32_t max_nodes,
                                        uint32_t max_branch,
                                        float tau,
                                        q4_spec_tree_t *out_tree,
                                        q4_tree_calib_meta_t *out_meta) {
    if (!out_tree || max_nodes == 0u) return -1;
    if (max_nodes > Q4_TREE_MAX_NODES) max_nodes = Q4_TREE_MAX_NODES;
    if (max_nodes > 1u && n_slots > 0u && (!cand_ids || !cand_probs || top_c == 0u)) return -1;

    if (!isfinite(tau) || tau < 0.5f) tau = Q4_TREE_CALIB_TAU_DEFAULT;
    if (tau > 4.0f) tau = 4.0f;
    const double inv_tau = 1.0 / (double)tau;

    q4_spec_tree_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    for (uint32_t i = 0u; i < Q4_TREE_MAX_NODES; i++) {
        tmp.parent_idx[i] = 0xFFu;
        tmp.slot_idx[i]   = 0xFFu;
    }
    tmp.tokens[0]        = (int32_t)anchor_tok;
    tmp.parent_idx[0]    = 0xFFu;
    tmp.depth[0]         = 0u;
    tmp.is_fork_child[0] = 0u;
    tmp.slot_idx[0]      = 0xFFu;
    tmp.k_nodes          = 1u;
    tmp.tree_kind        = Q4_TREE_KIND_ASTRA;

    q4_tree_calib_meta_t meta;
    memset(&meta, 0, sizeof(meta));
    meta.tau_used        = tau;
    meta.q_prob[0]       = 1.0f;
    meta.sibling_norm[0] = 1.0f;
    meta.calib_reach[0]  = 1.0f;

    if (max_nodes == 1u || n_slots == 0u || top_c == 0u) {
        meta.auto_collapsed_linear = true;
        *out_tree = tmp;
        if (out_meta) *out_meta = meta;
        return 0;
    }

    uint32_t b_lim = (max_branch == 0u || max_branch > top_c) ? top_c : max_branch;
    if (b_lim > Q4_TREE_MAX_NODES) b_lim = Q4_TREE_MAX_NODES;

    typedef struct calib_cand {
        double   calib_reach;
        float    raw_q;
        uint32_t depth;
        uint32_t parent_id;
        uint32_t cand_rank;
        uint32_t tok;
        bool     used;
    } calib_cand_t;

    calib_cand_t heap[Q4_TREE_MAX_NODES * Q4_TREE_MAX_NODES];
    uint32_t     n_heap = 0u;
    double       node_calib_reach[Q4_TREE_MAX_NODES];
    double       parent_sib_q_sum[Q4_TREE_MAX_NODES];
    uint8_t      out_deg[Q4_TREE_MAX_NODES];
    memset(node_calib_reach, 0, sizeof(node_calib_reach));
    memset(parent_sib_q_sum, 0, sizeof(parent_sib_q_sum));
    memset(out_deg, 0, sizeof(out_deg));
    node_calib_reach[0] = 1.0;

    uint32_t expanded = 0u;
    while (tmp.k_nodes < max_nodes) {
        while (expanded < tmp.k_nodes) {
            const uint32_t pid  = expanded++;
            const uint32_t slot = tmp.depth[pid];
            if (slot >= n_slots) continue;

            const uint32_t *row_ids = cand_ids   + (size_t)slot * top_c;
            const float    *row_p   = cand_probs + (size_t)slot * top_c;
            const float    *row_pen = cand_cold_penalty ? (cand_cold_penalty + (size_t)slot * top_c) : NULL;

            uint32_t picked_tok[Q4_TREE_MAX_NODES];
            uint32_t n_picked = 0u;
            bool     picked_idx[64];
            const uint32_t scan_c = (top_c <= 64u) ? top_c : 64u;
            memset(picked_idx, 0, sizeof(picked_idx));

            for (uint32_t b = 0u; b < b_lim && n_heap < (uint32_t)(sizeof(heap) / sizeof(heap[0])); b++) {
                uint32_t best_c = scan_c;
                float    best_p = -1.0f;
                for (uint32_t c = 0u; c < scan_c; c++) {
                    if (picked_idx[c]) continue;
                    float p = row_p[c];
                    if (!isfinite(p) || p < 0.0f) p = 0.0f;
                    if (p > 1.0f) p = 1.0f;
                    if (best_c == scan_c || p > best_p) {
                        best_p = p;
                        best_c = c;
                    }
                }
                if (best_c >= scan_c || best_p <= 0.0f) break;
                picked_idx[best_c] = true;

                const uint32_t tok = row_ids[best_c];
                bool dup = false;
                for (uint32_t j = 0u; j < n_picked; j++) {
                    if (picked_tok[j] == tok) { dup = true; break; }
                }
                if (dup) continue;
                picked_tok[n_picked++] = tok;

                /* tau=1.5 calibrated edge probability for lattice shape selection ONLY */
                double edge_calib = (fabs(inv_tau - 1.0) < 1e-6)
                                  ? (double)best_p
                                  : pow((double)best_p, inv_tau);
                if (row_pen) {
                    float pen = row_pen[best_c];
                    if (isfinite(pen) && pen > 0.0f) {
                        if (pen > 0.5f) pen = 0.5f;
                        edge_calib *= (1.0 - (double)pen);
                    }
                }

                calib_cand_t *hc = &heap[n_heap++];
                hc->calib_reach = node_calib_reach[pid] * edge_calib;
                hc->raw_q       = best_p;
                hc->depth       = slot + 1u;
                hc->parent_id   = pid;
                hc->cand_rank   = best_c;
                hc->tok         = tok;
                hc->used        = false;
            }
        }

        uint32_t best_h = n_heap;
        for (uint32_t h = 0u; h < n_heap; h++) {
            if (heap[h].used) continue;
            if (best_h == n_heap) {
                best_h = h;
                continue;
            }
            const calib_cand_t *a = &heap[h];
            const calib_cand_t *b = &heap[best_h];
            bool better = false;
            if (a->calib_reach > b->calib_reach) {
                better = true;
            } else if (a->calib_reach == b->calib_reach) {
                if (a->depth < b->depth) better = true;
                else if (a->depth == b->depth && a->parent_id < b->parent_id) better = true;
                else if (a->depth == b->depth && a->parent_id == b->parent_id &&
                         a->cand_rank < b->cand_rank) better = true;
            }
            if (better) best_h = h;
        }
        if (best_h >= n_heap) break;

        heap[best_h].used = true;
        const uint32_t nid = tmp.k_nodes++;
        const uint8_t  pid = (uint8_t)heap[best_h].parent_id;
        tmp.tokens[nid]        = (int32_t)heap[best_h].tok;
        tmp.parent_idx[nid]    = pid;
        tmp.depth[nid]         = (uint8_t)heap[best_h].depth;
        tmp.is_fork_child[nid] = (out_deg[pid] > 0u) ? 1u : 0u;
        tmp.slot_idx[nid]      = (uint8_t)(heap[best_h].depth - 1u);
        node_calib_reach[nid]  = heap[best_h].calib_reach;
        out_deg[pid]++;

        /* Exact uncalibrated q_prob & O(1) sibling residual normalizer (1 - sum_{prev sib} q) */
        double rem_q = 1.0 - parent_sib_q_sum[pid];
        if (rem_q < 1e-7) rem_q = 1e-7;
        meta.q_prob[nid]       = heap[best_h].raw_q;
        meta.sibling_norm[nid] = (float)rem_q;
        meta.calib_reach[nid]  = (float)heap[best_h].calib_reach;
        parent_sib_q_sum[pid] += (double)heap[best_h].raw_q;
    }

    uint32_t nf = 0u;
    for (uint32_t t = 0u; t < tmp.k_nodes; t++) {
        if (out_deg[t] >= 2u) nf += (uint32_t)(out_deg[t] - 1u);
    }
    tmp.n_forks = nf;
    meta.auto_collapsed_linear = (nf == 0u);
    if (!q4_tree_validate_general(&tmp)) return -1;

    *out_tree = tmp;
    if (out_meta) *out_meta = meta;
    return 0;
}

static inline double hopt_rng_u01(uint64_t *state) {
    /* SplitMix64 -> uniform double in [0, 1) */
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31u);
    return (double)(z >> 11u) * (1.0 / 9007199254740992.0);
}

static int32_t sample_from_unnorm_vec(const double *weights, uint32_t vocab, double total_w,
                                      uint64_t *rng_state) {
    if (!weights || vocab == 0u) return 0;
    if (total_w <= 0.0 || !isfinite(total_w)) return 0;
    const double u = hopt_rng_u01(rng_state) * total_w;
    double acc = 0.0;
    int32_t last_pos = 0;
    for (uint32_t v = 0u; v < vocab; v++) {
        double w = weights[v];
        if (w > 0.0) {
            last_pos = (int32_t)v;
            acc += w;
            if (u < acc) return (int32_t)v;
        }
    }
    return last_pos;
}

int q4_tree_verify_sample_lattice_t_gt_0(const q4_spec_tree_t *tree,
                                         const float *target_probs_flat,
                                         uint32_t vocab,
                                         uint32_t max_accept,
                                         uint64_t *rng_state,
                                         q4_tree_win_path_t *out_win) {
    if (!tree || !target_probs_flat || vocab == 0u || !rng_state || !out_win) return -1;
    if (!q4_tree_validate_general(tree)) return -1;

    memset(out_win, 0, sizeof(*out_win));
    out_win->win_path[0] = 0u;
    out_win->n_keep      = 1u;

    uint32_t cur = 0u;
    while (out_win->n_accepted < max_accept) {
        const float *p_row = target_probs_flat + (size_t)cur * (size_t)vocab;

        /* Collect ordered distinct children of cur */
        uint8_t children[Q4_TREE_MAX_NODES];
        uint32_t n_ch = 0u;
        for (uint32_t t = cur + 1u; t < tree->k_nodes; t++) {
            if (tree->parent_idx[t] == (uint8_t)cur) {
                children[n_ch++] = (uint8_t)t;
            }
        }
        if (n_ch == 0u) {
            /* Leaf reached: sample bonus token directly from target p_row */
            double sum_p = 0.0;
            for (uint32_t v = 0u; v < vocab; v++) {
                double pv = (isfinite(p_row[v]) && p_row[v] > 0.0f) ? (double)p_row[v] : 0.0;
                sum_p += pv;
            }
            const double u = hopt_rng_u01(rng_state) * ((sum_p > 0.0) ? sum_p : 1.0);
            double acc = 0.0;
            int32_t tok = 0;
            for (uint32_t v = 0u; v < vocab; v++) {
                double pv = (isfinite(p_row[v]) && p_row[v] > 0.0f) ? (double)p_row[v] : 0.0;
                if (pv > 0.0) {
                    tok = (int32_t)v;
                    acc += pv;
                    if (u < acc) break;
                }
            }
            out_win->next_tok = tok;
            return 0;
        }

        /* Exact deterministic-lattice multi-child test:
         * P(accept child c_i) == p(tok_i) exactly; else sample from exact residual V \ C(cur). */
        double sum_all = 0.0;
        for (uint32_t v = 0u; v < vocab; v++) {
            if (isfinite(p_row[v]) && p_row[v] > 0.0f) sum_all += (double)p_row[v];
        }
        const double inv_sum = (sum_all > 0.0) ? (1.0 / sum_all) : 1.0;

        const double u = hopt_rng_u01(rng_state);
        double cum = 0.0;
        int32_t matched_child = -1;
        for (uint32_t i = 0u; i < n_ch; i++) {
            const uint8_t cid = children[i];
            const int32_t ctok = tree->tokens[cid];
            if (ctok < 0 || (uint32_t)ctok >= vocab) continue;
            double pc = (isfinite(p_row[ctok]) && p_row[ctok] > 0.0f)
                      ? ((double)p_row[ctok] * inv_sum) : 0.0;
            cum += pc;
            if (u < cum) {
                matched_child = (int32_t)cid;
                break;
            }
        }

        if (matched_child >= 0) {
            const uint8_t cid = (uint8_t)matched_child;
            if (tree->is_fork_child[cid]) out_win->took_fork = true;
            out_win->accepted_toks[out_win->n_accepted++] = tree->tokens[cid];
            out_win->win_path[out_win->n_keep++]          = cid;
            cur = cid;
            continue;
        }

        /* Rejected all children: sample exact residual target over V \ C(cur) */
        double rem_sum = 0.0;
        for (uint32_t v = 0u; v < vocab; v++) {
            bool in_c = false;
            for (uint32_t i = 0u; i < n_ch; i++) {
                if (tree->tokens[children[i]] == (int32_t)v) { in_c = true; break; }
            }
            if (!in_c && isfinite(p_row[v]) && p_row[v] > 0.0f) {
                rem_sum += (double)p_row[v];
            }
        }
        if (rem_sum <= 0.0) {
            /* All probability mass lay on C(cur) (floating-point rounding edge) */
            out_win->next_tok = tree->tokens[children[n_ch - 1u]];
            return 0;
        }
        const double ur = hopt_rng_u01(rng_state) * rem_sum;
        double acc = 0.0;
        int32_t next_tok = 0;
        for (uint32_t v = 0u; v < vocab; v++) {
            bool in_c = false;
            for (uint32_t i = 0u; i < n_ch; i++) {
                if (tree->tokens[children[i]] == (int32_t)v) { in_c = true; break; }
            }
            if (in_c) continue;
            double pv = (isfinite(p_row[v]) && p_row[v] > 0.0f) ? (double)p_row[v] : 0.0;
            if (pv > 0.0) {
                next_tok = (int32_t)v;
                acc += pv;
                if (ur < acc) break;
            }
        }
        out_win->next_tok = next_tok;
        return 0;
    }

    /* Reached max_accept: sample bonus token from cur */
    const float *p_row = target_probs_flat + (size_t)cur * (size_t)vocab;
    double sum_p = 0.0;
    for (uint32_t v = 0u; v < vocab; v++) {
        if (isfinite(p_row[v]) && p_row[v] > 0.0f) sum_p += (double)p_row[v];
    }
    const double u = hopt_rng_u01(rng_state) * ((sum_p > 0.0) ? sum_p : 1.0);
    double acc = 0.0;
    int32_t tok = 0;
    for (uint32_t v = 0u; v < vocab; v++) {
        double pv = (isfinite(p_row[v]) && p_row[v] > 0.0f) ? (double)p_row[v] : 0.0;
        if (pv > 0.0) {
            tok = (int32_t)v;
            acc += pv;
            if (u < acc) break;
        }
    }
    out_win->next_tok = tok;
    return 0;
}

int q4_tree_verify_sample_stoch_t_gt_0_ws(const q4_spec_tree_t *tree,
                                          const q4_tree_calib_meta_t *meta,
                                          const float *target_probs_flat,
                                          const float *draft_probs_flat,
                                          uint32_t vocab,
                                          uint32_t max_accept,
                                          uint64_t *rng_state,
                                          double *scratch_vocab,
                                          q4_tree_win_path_t *out_win) {
    if (!tree || !meta || !target_probs_flat || !draft_probs_flat ||
        vocab == 0u || !rng_state || !scratch_vocab || !out_win) {
        return -1;
    }
    if (!q4_tree_validate_general(tree)) return -1;

    double *p_res = scratch_vocab;
    memset(out_win, 0, sizeof(*out_win));
    out_win->win_path[0] = 0u;
    out_win->n_keep      = 1u;

    uint32_t cur = 0u;
    while (out_win->n_accepted < max_accept) {
        const float *p_row = target_probs_flat + (size_t)cur * (size_t)vocab;
        double sum_p = 0.0;
        for (uint32_t v = 0u; v < vocab; v++) {
            double pv = (isfinite(p_row[v]) && p_row[v] > 0.0f) ? (double)p_row[v] : 0.0;
            p_res[v] = pv;
            sum_p += pv;
        }
        if (sum_p > 0.0) {
            const double inv = 1.0 / sum_p;
            for (uint32_t v = 0u; v < vocab; v++) p_res[v] *= inv;
        }

        uint8_t children[Q4_TREE_MAX_NODES];
        uint32_t n_ch = 0u;
        for (uint32_t t = cur + 1u; t < tree->k_nodes; t++) {
            if (tree->parent_idx[t] == (uint8_t)cur) {
                children[n_ch++] = (uint8_t)t;
            }
        }
        if (n_ch == 0u) {
            out_win->next_tok = sample_from_unnorm_vec(p_res, vocab, (sum_p > 0.0) ? 1.0 : 0.0, rng_state);
            return 0;
        }

        const float *q_row = draft_probs_flat + (size_t)cur * (size_t)vocab;
        /* Normalize q_row so unnormalized draft vectors still satisfy sum(q) == 1 */
        double sum_q = 0.0;
        for (uint32_t v = 0u; v < vocab; v++) {
            if (isfinite(q_row[v]) && q_row[v] > 0.0f) sum_q += (double)q_row[v];
        }
        const double inv_sum_q = (sum_q > 0.0) ? (1.0 / sum_q) : 0.0;

        bool accepted_any = false;
        uint32_t excl_toks[Q4_TREE_MAX_NODES];
        uint32_t n_excl = 0u;

        /* Sequential SpecInfer rejection using exact uncalibrated q_prob & O(1) sibling_norm */
        for (uint32_t i = 0u; i < n_ch; i++) {
            const uint8_t cid = children[i];
            const int32_t tok = tree->tokens[cid];
            if (tok < 0 || (uint32_t)tok >= vocab) continue;

            const double norm_q = (meta->sibling_norm[cid] > 1e-7f)
                                ? (double)meta->sibling_norm[cid] : 1e-7;
            const double q_c    = (meta->q_prob[cid] > 0.0f) ? (double)meta->q_prob[cid] : 0.0;
            double       q_cond = (q_c > 0.0) ? (q_c / norm_q) : 0.0;
            if (q_cond > 1.0) q_cond = 1.0;
            const double p_c    = p_res[tok];

            double alpha = (q_cond > 0.0) ? (p_c / q_cond) : 0.0;
            if (alpha > 1.0) alpha = 1.0;
            if (alpha < 0.0) alpha = 0.0;

            if (hopt_rng_u01(rng_state) < alpha) {
                if (tree->is_fork_child[cid]) out_win->took_fork = true;
                out_win->accepted_toks[out_win->n_accepted++] = tok;
                out_win->win_path[out_win->n_keep++]          = cid;
                cur = cid;
                accepted_any = true;
                break;
            }

            /* Exact residual update: p_res <- norm(max(0, p_res - q_cond_vec)) */
            double new_sum = 0.0;
            for (uint32_t v = 0u; v < vocab; v++) {
                bool was_ex = false;
                for (uint32_t e = 0u; e < n_excl; e++) {
                    if (excl_toks[e] == v) { was_ex = true; break; }
                }
                double qv = 0.0;
                if (!was_ex && inv_sum_q > 0.0 && isfinite(q_row[v]) && q_row[v] > 0.0f) {
                    qv = ((double)q_row[v] * inv_sum_q) / norm_q;
                }
                double diff = p_res[v] - qv;
                if (diff > 0.0) new_sum += diff;
            }
            if (new_sum > 0.0) {
                const double inv = 1.0 / new_sum;
                for (uint32_t v = 0u; v < vocab; v++) {
                    bool was_ex = false;
                    for (uint32_t e = 0u; e < n_excl; e++) {
                        if (excl_toks[e] == v) { was_ex = true; break; }
                    }
                    double qv = 0.0;
                    if (!was_ex && inv_sum_q > 0.0 && isfinite(q_row[v]) && q_row[v] > 0.0f) {
                        qv = ((double)q_row[v] * inv_sum_q) / norm_q;
                    }
                    double diff = p_res[v] - qv;
                    p_res[v] = (diff > 0.0) ? (diff * inv) : 0.0;
                }
            }
            excl_toks[n_excl++] = (uint32_t)tok;
            if (new_sum == 0.0) {
                /* Issue #402: zero all rejected tokens in p_res so fallback sampling
                 * can NEVER resample an already-rejected sibling token. */
                for (uint32_t e = 0u; e < n_excl; e++) {
                    if (excl_toks[e] < vocab) p_res[excl_toks[e]] = 0.0;
                }
                double rem_mass = 0.0;
                for (uint32_t v = 0u; v < vocab; v++) rem_mass += p_res[v];
                if (rem_mass > 0.0) {
                    const double inv_rem = 1.0 / rem_mass;
                    for (uint32_t v = 0u; v < vocab; v++) p_res[v] *= inv_rem;
                }
            }
        }

        if (!accepted_any) {
            /* Issue #402: guarantee rejected tokens are zeroed before final residual draw */
            for (uint32_t e = 0u; e < n_excl; e++) {
                if (excl_toks[e] < vocab) p_res[excl_toks[e]] = 0.0;
            }
            double final_mass = 0.0;
            for (uint32_t v = 0u; v < vocab; v++) final_mass += p_res[v];
            if (final_mass > 0.0) {
                out_win->next_tok = sample_from_unnorm_vec(p_res, vocab, final_mass, rng_state);
            } else {
                /* Non-excluded argmax fallback when every positive-support token was rejected */
                int32_t best_non_ex = -1;
                double  best_p      = -1.0;
                for (uint32_t v = 0u; v < vocab; v++) {
                    bool was_ex = false;
                    for (uint32_t e = 0u; e < n_excl; e++) {
                        if (excl_toks[e] == v) { was_ex = true; break; }
                    }
                    if (was_ex) continue;
                    double pv = (isfinite(p_row[v]) && p_row[v] > 0.0f) ? (double)p_row[v] : 0.0;
                    if (best_non_ex < 0 || pv > best_p) {
                        best_p      = pv;
                        best_non_ex = (int32_t)v;
                    }
                }
                out_win->next_tok = (best_non_ex >= 0) ? best_non_ex : 0;
            }
            return 0;
        }
    }

    /* Reached max_accept: sample bonus token from cur */
    const float *p_row = target_probs_flat + (size_t)cur * (size_t)vocab;
    double sum_p = 0.0;
    for (uint32_t v = 0u; v < vocab; v++) {
        double pv = (isfinite(p_row[v]) && p_row[v] > 0.0f) ? (double)p_row[v] : 0.0;
        p_res[v] = pv;
        sum_p += pv;
    }
    out_win->next_tok = sample_from_unnorm_vec(p_res, vocab, sum_p, rng_state);
    return 0;
}

int q4_tree_verify_sample_stoch_t_gt_0(const q4_spec_tree_t *tree,
                                       const q4_tree_calib_meta_t *meta,
                                       const float *target_probs_flat,
                                       const float *draft_probs_flat,
                                       uint32_t vocab,
                                       uint32_t max_accept,
                                       uint64_t *rng_state,
                                       q4_tree_win_path_t *out_win) {
    if (vocab == 0u) return -1;
    if (vocab <= 1024u) {
        double stack_ws[1024];
        return q4_tree_verify_sample_stoch_t_gt_0_ws(tree, meta, target_probs_flat,
                                                     draft_probs_flat, vocab, max_accept,
                                                     rng_state, stack_ws, out_win);
    }
    double *heap_ws = (double *)malloc((size_t)vocab * sizeof(double));
    if (!heap_ws) return -1;
    int rc = q4_tree_verify_sample_stoch_t_gt_0_ws(tree, meta, target_probs_flat,
                                                   draft_probs_flat, vocab, max_accept,
                                                   rng_state, heap_ws, out_win);
    free(heap_ws);
    return rc;
}

void q4_hopt_init(q4_hopt_ctrl_t *h,
                  uint32_t num_layers,
                  uint32_t experts_per_layer,
                  bool ufs_spill_active) {
    if (!h) return;
    memset(h, 0, sizeof(*h));
    if (num_layers == 0u || num_layers > Q4_HARVEST_MAX_LAYERS) {
        num_layers = Q4_HARVEST_MAX_LAYERS;
    }
    if (experts_per_layer == 0u || experts_per_layer > Q4_HARVEST_MAX_EXPERTS) {
        experts_per_layer = Q4_HARVEST_MAX_EXPERTS;
    }
    h->num_layers        = num_layers;
    h->experts_per_layer = experts_per_layer;
    h->draft_b           = Q4_HOPT_FULL_DRAFT_B;
    h->ufs_spill_active  = ufs_spill_active;
    h->verify_kv         = ufs_spill_active ? 4u : Q4_HOPT_FULL_DRAFT_B;
    h->pf_budget_min     = 1u;
    h->pf_budget_max     = 8u;
    h->pf_budget         = ufs_spill_active ? 4u : 8u;
    for (uint32_t l = 0u; l < Q4_HARVEST_MAX_LAYERS; l++) {
        for (uint32_t e = 0u; e < Q4_HARVEST_MAX_EXPERTS; e++) {
            h->tau_rel[l][e] = Q4_HOPT_TAU_INF;
        }
    }
}

void q4_hopt_reset(q4_hopt_ctrl_t *h) {
    if (!h) return;
    q4_hopt_init(h, h->num_layers, h->experts_per_layer, h->ufs_spill_active);
}

bool q4_hopt_should_keep_full_b8(uint32_t anchor_pos, bool ufs_spill_active) {
    /* llama.cpp#35503 + H-OPT: avoid SHRINK_B trap on 8 GB UFS spill & deep context (>=4K)
     * so DFlash-2 preserves its trained B=8 block geometry and supplies K_v..7 lookahead! */
    return ufs_spill_active || (anchor_pos >= Q4_HOPT_DEEP_CTX_B8_POS);
}

uint32_t q4_hopt_choose_verify_kv(const q4_hopt_ctrl_t *h,
                                  double cache_hit_pct,
                                  double accept_len_ewma,
                                  bool ufs_spill_active) {
    (void)h;
    if (!ufs_spill_active) return Q4_HOPT_FULL_DRAFT_B;

    /* Decouple full B=8 draft from 8 GB UFS verify prefix K_v in [2..5]:
     * higher cache hit & acceptance -> K_v=5; heavy UFS spill / low AL -> K_v=2..3. */
    if (!isfinite(accept_len_ewma) || accept_len_ewma < 0.0) accept_len_ewma = 2.0;
    if (!isfinite(cache_hit_pct)) cache_hit_pct = 50.0;

    uint32_t kv = 4u;
    if (cache_hit_pct >= 0.0 && cache_hit_pct < 45.0) {
        kv = (accept_len_ewma >= 3.2) ? 3u : 2u;
    } else if (cache_hit_pct >= 0.0 && cache_hit_pct < 75.0) {
        kv = (accept_len_ewma >= 3.5) ? 4u : ((accept_len_ewma >= 2.2) ? 3u : 2u);
    } else {
        kv = (accept_len_ewma >= 3.8) ? 5u : ((accept_len_ewma >= 2.5) ? 4u : 3u);
    }

    if (kv < Q4_HOPT_UFS_MIN_KV) kv = Q4_HOPT_UFS_MIN_KV;
    if (kv > Q4_HOPT_UFS_MAX_KV) kv = Q4_HOPT_UFS_MAX_KV;
    return kv;
}

uint64_t q4_hopt_calc_tau(uint64_t decode_step,
                          uint32_t num_layers,
                          uint32_t verify_kv,
                          uint32_t draft_offset_d,
                          uint32_t layer_id) {
    if (num_layers == 0u) num_layers = Q4_HARVEST_MAX_LAYERS;
    const uint64_t stride = (uint64_t)verify_kv + 1ULL;
    const uint64_t future_step = decode_step + ((uint64_t)draft_offset_d / stride);
    return future_step * (uint64_t)num_layers + (uint64_t)layer_id;
}

void q4_hopt_begin_step(q4_hopt_ctrl_t *h, uint64_t decode_step, uint32_t verify_kv) {
    if (!h) return;
    h->decode_step = decode_step;
    h->verify_kv   = (verify_kv >= 1u && verify_kv <= Q4_HOPT_FULL_DRAFT_B)
                   ? verify_kv : Q4_HOPT_UFS_MIN_KV;
    for (uint32_t l = 0u; l < h->num_layers && l < Q4_HARVEST_MAX_LAYERS; l++) {
        for (uint32_t e = 0u; e < h->experts_per_layer && e < Q4_HARVEST_MAX_EXPERTS; e++) {
            h->tau_rel[l][e] = Q4_HOPT_TAU_INF;
        }
    }
    h->stat_horizon_updates++;
}

void q4_hopt_record_predicted_experts(q4_hopt_ctrl_t *h,
                                      uint32_t layer_id,
                                      uint32_t draft_offset_d,
                                      const uint16_t *expert_ids,
                                      uint32_t n_experts) {
    if (!h || !expert_ids || layer_id >= h->num_layers || layer_id >= Q4_HARVEST_MAX_LAYERS) {
        return;
    }
    const uint64_t base_tau = h->decode_step * (uint64_t)h->num_layers;
    const uint64_t abs_tau  = q4_hopt_calc_tau(h->decode_step, h->num_layers,
                                               h->verify_kv, draft_offset_d, layer_id);
    const uint64_t diff     = (abs_tau >= base_tau) ? (abs_tau - base_tau) : 0ULL;
    const uint32_t rel      = (diff >= (uint64_t)Q4_HOPT_TAU_INF)
                            ? (Q4_HOPT_TAU_INF - 1u) : (uint32_t)diff;

    for (uint32_t i = 0u; i < n_experts; i++) {
        const uint16_t eid = expert_ids[i];
        if ((uint32_t)eid < h->experts_per_layer && (uint32_t)eid < Q4_HARVEST_MAX_EXPERTS) {
            if (rel < h->tau_rel[layer_id][eid]) {
                h->tau_rel[layer_id][eid] = rel;
            }
        }
    }
}

uint8_t q4_hopt_classify_tier(const q4_hopt_ctrl_t *h,
                              uint32_t layer_id,
                              uint16_t expert_id,
                              uint32_t *out_tau_rel) {
    if (out_tau_rel) *out_tau_rel = Q4_HOPT_TAU_INF;
    if (!h || layer_id >= h->num_layers || layer_id >= Q4_HARVEST_MAX_LAYERS ||
        (uint32_t)expert_id >= h->experts_per_layer ||
        (uint32_t)expert_id >= Q4_HARVEST_MAX_EXPERTS) {
        return 3u;
    }

    const uint32_t my_tau = h->tau_rel[layer_id][expert_id];
    if (out_tau_rel) *out_tau_rel = my_tau;
    if (my_tau == Q4_HOPT_TAU_INF) return 3u;

    /* Count how many predicted experts in this layer have strictly earlier (or tied lower-id) tau */
    uint32_t earlier = 0u;
    for (uint32_t e = 0u; e < h->experts_per_layer && e < Q4_HARVEST_MAX_EXPERTS; e++) {
        const uint32_t t = h->tau_rel[layer_id][e];
        if (t == Q4_HOPT_TAU_INF) continue;
        if (t < my_tau || (t == my_tau && e < (uint32_t)expert_id)) {
            earlier++;
        }
    }
    if (earlier < Q4_HOPT_TIER1_CORE_K)    return 1u;
    if (earlier < Q4_HOPT_TIER2_HORIZON_K) return 2u;
    return 3u;
}

int32_t q4_hopt_pick_evict_victim(q4_hopt_ctrl_t *h,
                                  uint32_t layer_id,
                                  const uint16_t *cand_experts,
                                  const uint32_t *cand_lru_age,
                                  uint32_t n_cands) {
    if (!h || !cand_experts || n_cands == 0u) return -1;

    int32_t  best_idx  = -1;
    uint8_t  best_tier = 0u;
    uint32_t best_tau  = 0u;
    uint32_t best_age  = 0u;
    bool     saw_tier1 = false;

    for (uint32_t i = 0u; i < n_cands; i++) {
        uint32_t tau_rel = Q4_HOPT_TAU_INF;
        uint8_t  tier    = q4_hopt_classify_tier(h, layer_id, cand_experts[i], &tau_rel);
        uint32_t age     = cand_lru_age ? cand_lru_age[i] : i;
        if (tier == 1u) saw_tier1 = true;

        bool pick = false;
        if (best_idx < 0) {
            pick = true;
        } else if (tier > best_tier) {
            /* Prefer Tier 3 (unpredicted) > Tier 2 (far horizon) > Tier 1 (protected core) */
            pick = true;
        } else if (tier == best_tier) {
            if (tier == 3u) {
                /* Within Tier 3: evict oldest LRU age */
                if (age > best_age) pick = true;
            } else {
                /* Within Tier 1/2: Belady-OPT furthest finite-horizon tau first */
                if (tau_rel > best_tau || (tau_rel == best_tau && age > best_age)) pick = true;
            }
        }
        if (pick) {
            best_idx  = (int32_t)i;
            best_tier = tier;
            best_tau  = tau_rel;
            best_age  = age;
        }
    }

    if (best_idx >= 0) {
        if (best_tier == 3u) h->stat_tier3_evicted++;
        if (saw_tier1 && best_tier > 1u) h->stat_tier1_spared++;
    }
    return best_idx;
}

uint32_t q4_hopt_observe_prefetch_overrun(q4_hopt_ctrl_t *h,
                                          uint32_t issued,
                                          uint32_t late_overruns) {
    if (!h) return 0u;
    if (issued == 0u) return h->pf_budget;
    if (late_overruns > issued) late_overruns = issued;

    const float rate = (float)late_overruns / (float)issued;
    h->overrun_ema = 0.70f * h->overrun_ema + 0.30f * rate;

    if (h->overrun_ema > 0.25f) {
        if (h->pf_budget > h->pf_budget_min) {
            h->pf_budget--;
            h->stat_overrun_throttles++;
        }
    } else if (h->overrun_ema < 0.08f) {
        if (h->pf_budget < h->pf_budget_max) {
            h->pf_budget++;
            h->stat_overrun_recoveries++;
        }
    }
    return h->pf_budget;
}
