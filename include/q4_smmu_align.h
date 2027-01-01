/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * q4_smmu_align.h — Tier-1 CDSP SMMU 2 MiB Superpage Alignment & LPDDR5X
 *                   Power-of-2 Bank-Group Anti-Aliasing Helpers
 *
 * Clean-room ISO C11 header-only planner (0 dynamic allocation, 0 src/ deps):
 *   1. `q4_smmu_align_slab_size()`: rounds DMA-BUF slabs >= 2 MiB up to exact
 *      2 MiB (order-9 / 2x order-8) boundaries whenever Tier-1 VA budget
 *      allows, preventing CDSP SMMU/Hexagon MMU downgrade from 2 MiB/1 MiB
 *      superpage PTEs to 64 KiB/4 KiB PTEs (falls back cleanly to 4 KiB
 *      alignment on tight budget boundaries so allocations never spuriously fail).
 *   2. `q4_smmu_plan_t1_order()`: deterministic largest-alignment-first Tier-1
 *      slab ordering placing >= 2 MiB weight/KV/state/ecache slabs BEFORE
 *      sub-2 MiB control slabs (METADATA, IO_CTRL, EXP_SLOT_TABLE) so linear
 *      CDSP IOVA/VA allocation stays naturally 2 MiB aligned.
 *   3. `q4_gdn_state_staggered_head_stride()`: computes HVX 128B-aligned GDN
 *      per-head state stride with optional odd-cacheline / bank-group stagger
 *      (e.g., 65,536 B -> 65,792 B) to eliminate 8-worker power-of-2 (2^16)
 *      L2-set and LPDDR5X bank-group lockstep collisions.
 */
#ifndef Q4_SMMU_ALIGN_H
#define Q4_SMMU_ALIGN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_SMMU_PAGE_4K          (4096ULL)
#define Q4_SMMU_SUPERPAGE_1M     (1ULL << 20)
#define Q4_SMMU_SUPERPAGE_2M     (2ULL << 20)
#define Q4_SMMU_SUPERPAGE_16M    (16ULL << 20)
#define Q4_HVX_VEC_BYTES         (128u)

static inline uint64_t q4_smmu_align_up_u64(uint64_t val, uint64_t align) {
    if (align == 0ULL || (align & (align - 1ULL)) != 0ULL) return val;
    if (val > UINT64_MAX - (align - 1ULL)) return val;
    return (val + (align - 1ULL)) & ~(align - 1ULL);
}

static inline bool q4_smmu_va_is_2m_aligned(uint64_t dsp_va) {
    return (dsp_va != 0ULL) && ((dsp_va & (Q4_SMMU_SUPERPAGE_2M - 1ULL)) == 0ULL);
}

static inline bool q4_smmu_va_is_1m_aligned(uint64_t dsp_va) {
    return (dsp_va != 0ULL) && ((dsp_va & (Q4_SMMU_SUPERPAGE_1M - 1ULL)) == 0ULL);
}

/* Compute SMMU-optimal DMA-BUF slab allocation size:
 *   - For raw_bytes >= 2 MiB and allow_2m_superpage == true: rounds up to
 *     2 MiB iff the padded size fits within max_budget_rem (0 = unbounded)
 *     and does not overflow uint64_t.
 *   - Otherwise rounds up to 4 KiB (fail-safe: never causes OOM/VA denial on
 *     tight budgets). Returns 0 on raw_bytes == 0 or uint64_t 4 KiB overflow. */
static inline uint64_t q4_smmu_align_slab_size(uint64_t raw_bytes,
                                               uint64_t max_budget_rem,
                                               bool allow_2m_superpage) {
    if (raw_bytes == 0ULL) return 0ULL;
    if (raw_bytes > UINT64_MAX - (Q4_SMMU_PAGE_4K - 1ULL)) return 0ULL;
    const uint64_t aligned_4k = q4_smmu_align_up_u64(raw_bytes, Q4_SMMU_PAGE_4K);
    if (!allow_2m_superpage || raw_bytes < Q4_SMMU_SUPERPAGE_2M) {
        return aligned_4k;
    }
    if (raw_bytes > UINT64_MAX - (Q4_SMMU_SUPERPAGE_2M - 1ULL)) {
        return aligned_4k; /* 2 MiB rounding would overflow uint64_t; stay 4 KiB aligned */
    }
    const uint64_t aligned_2m = q4_smmu_align_up_u64(raw_bytes, Q4_SMMU_SUPERPAGE_2M);
    if (max_budget_rem == 0ULL || aligned_2m <= max_budget_rem) {
        return aligned_2m;
    }
    return aligned_4k;
}

/* Alignment class priority for deterministic largest-alignment-first Tier-1 mapping:
 *   3 = >= 16 MiB multiple (16 MiB SMMU section candidate)
 *   2 = >= 2 MiB  multiple (2 MiB order-9 superpage candidate)
 *   1 = >= 64 KiB multiple (64 KiB order-4 contiguous PTE candidate)
 *   0 = < 64 KiB           (4 KiB control slabs — map LAST!) */
static inline uint32_t q4_smmu_align_rank(uint64_t aligned_bytes) {
    if (aligned_bytes >= Q4_SMMU_SUPERPAGE_16M &&
        (aligned_bytes & (Q4_SMMU_SUPERPAGE_16M - 1ULL)) == 0ULL) {
        return 3u;
    }
    if (aligned_bytes >= Q4_SMMU_SUPERPAGE_2M &&
        (aligned_bytes & (Q4_SMMU_SUPERPAGE_2M - 1ULL)) == 0ULL) {
        return 2u;
    }
    if (aligned_bytes >= 65536ULL && (aligned_bytes & 65535ULL) == 0ULL) {
        return 1u;
    }
    return 0u;
}

typedef struct q4_smmu_slab_plan_item_s {
    uint32_t slab_tag;      /* Caller-defined slab identifier (e.g. Q4_RGN_*) */
    uint32_t orig_index;    /* Stable tie-breaker index */
    uint64_t raw_bytes;     /* Requested payload bytes */
    uint64_t alloc_bytes;   /* Aligned DMA-BUF allocation bytes */
    uint32_t align_rank;    /* 3 (16M) > 2 (2M) > 1 (64K) > 0 (4K) */
    uint32_t pad;
} q4_smmu_slab_plan_item_t;

/* Deterministically plan Tier-1 allocation order (largest alignment rank first,
 * then largest alloc_bytes descending, then stable orig_index ascending).
 * Respects t1_cap_bytes so 2 MiB padding never pushes total > t1_cap_bytes.
 * Returns total aligned bytes planned. */
static inline uint64_t q4_smmu_plan_t1_order(q4_smmu_slab_plan_item_t *items,
                                             size_t count,
                                             uint64_t t1_cap_bytes,
                                             bool allow_2m_superpage) {
    if (!items || count == 0u) return 0ULL;

    /* Pass 1: compute baseline 4 KiB minimum sum (saturating to prevent uint64_t wrap) */
    uint64_t base_sum = 0ULL;
    for (size_t i = 0u; i < count; i++) {
        items[i].orig_index  = (uint32_t)i;
        items[i].alloc_bytes = q4_smmu_align_up_u64(items[i].raw_bytes, Q4_SMMU_PAGE_4K);
        if (items[i].alloc_bytes > UINT64_MAX - base_sum) {
            base_sum = UINT64_MAX;
        } else {
            base_sum += items[i].alloc_bytes;
        }
    }

    uint64_t extra_budget = (t1_cap_bytes == 0ULL)
                          ? (UINT64_MAX - base_sum)
                          : ((t1_cap_bytes > base_sum) ? (t1_cap_bytes - base_sum) : 0ULL);

    /* Pass 2: greedily promote >= 2 MiB slabs to exact 2 MiB alignment within extra_budget */
    uint64_t total_alloc = base_sum;
    for (size_t i = 0u; i < count; i++) {
        if (allow_2m_superpage &&
            items[i].raw_bytes >= Q4_SMMU_SUPERPAGE_2M &&
            items[i].raw_bytes <= UINT64_MAX - (Q4_SMMU_SUPERPAGE_2M - 1ULL)) {
            const uint64_t a2m = q4_smmu_align_up_u64(items[i].raw_bytes, Q4_SMMU_SUPERPAGE_2M);
            if (a2m > items[i].alloc_bytes) {
                const uint64_t delta = a2m - items[i].alloc_bytes;
                if (delta <= extra_budget) {
                    items[i].alloc_bytes = a2m;
                    total_alloc += delta;
                    extra_budget -= delta;
                }
            }
        }
        items[i].align_rank = q4_smmu_align_rank(items[i].alloc_bytes);
    }

    /* Pass 3: deterministic O(N^2) insertion sort (N <= Q4_MAX_MEM_REGIONS ~ 32, 0 allocs) */
    for (size_t i = 1u; i < count; i++) {
        q4_smmu_slab_plan_item_t key = items[i];
        size_t j = i;
        while (j > 0u) {
            const q4_smmu_slab_plan_item_t *prev = &items[j - 1u];
            const bool key_before =
                (key.align_rank > prev->align_rank) ||
                (key.align_rank == prev->align_rank && key.alloc_bytes > prev->alloc_bytes) ||
                (key.align_rank == prev->align_rank && key.alloc_bytes == prev->alloc_bytes &&
                 key.orig_index < prev->orig_index);
            if (!key_before) break;
            items[j] = items[j - 1u];
            j--;
        }
        items[j] = key;
    }
    return total_alloc;
}

/* LPDDR5X / L2-set anti-aliasing stride helper for GDN S [30, 32, 128, 128]:
 * Raw head size = 128 * 128 * 4 B = 65,536 B (exact 2^16). Adding `extra_hvx_vecs`
 * (e.g. 2 -> +256 B = 65,792 B) keeps strict 128B HVX alignment while ensuring
 * stride is NOT a power of two (breaking 8-worker lockstep bank/set aliasing). */
static inline size_t q4_gdn_state_staggered_head_stride(uint32_t head_dim,
                                                        uint32_t elem_bytes,
                                                        uint32_t extra_hvx_vecs) {
    if (head_dim == 0u || elem_bytes == 0u) return 0u;
    const uint64_t dim_sq = (uint64_t)head_dim * (uint64_t)head_dim;
    if (dim_sq > (uint64_t)SIZE_MAX / (uint64_t)elem_bytes) return 0u;
    const uint64_t raw = dim_sq * (uint64_t)elem_bytes;
    if (raw > (uint64_t)SIZE_MAX - (uint64_t)(Q4_HVX_VEC_BYTES - 1u)) return 0u;
    const uint64_t aligned = q4_smmu_align_up_u64(raw, (uint64_t)Q4_HVX_VEC_BYTES);
    const uint64_t stagger = (uint64_t)extra_hvx_vecs * (uint64_t)Q4_HVX_VEC_BYTES;
    if (stagger > (uint64_t)SIZE_MAX - aligned) return 0u;
    return (size_t)(aligned + stagger);
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_SMMU_ALIGN_H */
