/* dma_engine.c - Hexagon v81 hardware user-DMA (75.36 GB/s DDR->VTCM on SM8850!)
 *
 * MANDATORY SM8850 SILICON RULES (verified by hw-gate #25):
 *   1. Calling thread MUST hold qurt_hvx_lock(QURT_HVX_MODE_128B) before Q6_dmstart_A
 *      (else PD crashes with 0x8000040d).
 *   2. Descriptor ring MUST reside in DDR (memalign(64)), NEVER VTCM
 *      (VTCM-resident descriptor crashes PD with 0x8000040d).
 *   3. Before reusing a descriptor (dstate=0), MUST call qurt_mem_cache_clean with
 *      QURT_MEM_CACHE_FLUSH_INVALIDATE on QURT_MEM_DCACHE (L1-only dccleaninva leaves
 *      stale dstate=1 in L2/DDR causing silent skip!).
 *   4. srcbypass=1 avoids CDSP L2 read bottleneck (75.36 GB/s vs 45.36 GB/s cached!).
 */
#include "q4_dsp_internal.h"

#include <stdlib.h>
#include <string.h>
#include <hexagon_protos.h>
#include <qurt_memory.h>
#include <qurt_user_dma.h>

void q4_dma_init(q4_dma_ctx_t *d, uint32_t max_descs, int enable_udma) {
    memset(d, 0, sizeof(*d));
    if (max_descs == 0u) max_descs = 64u;
    /* Give each logical descriptor its own 64B cacheline (2 x 32B stride) so flushing
     * slot B never collides with HW writing done=1 on in-flight slot A! */
    size_t bytes = (size_t)max_descs * 64u;
    /* Rule #2: DDR-resident 64B-aligned descriptor ring (NEVER VTCM!). */
    q4_udma_desc0_t *ring = (q4_udma_desc0_t *)memalign(64u, bytes);
    if (ring) {
        memset(ring, 0, bytes);
        (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)ring, (qurt_size_t)bytes,
                                   QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    }
    d->desc_ring    = ring;
    d->max_descs    = ring ? max_descs : 0u;
    d->udma_enabled = (enable_udma && ring != NULL) ? 1 : 0;
    d->backend      = d->udma_enabled ? Q4_DMA_BACKEND_UDMA : Q4_DMA_BACKEND_L2FETCH;
}

void q4_dma_destroy(q4_dma_ctx_t *d) {
    if (!d) return;
    if (d->desc_ring) {
        free(d->desc_ring);
        d->desc_ring = NULL;
    }
    d->max_descs    = 0u;
    d->udma_enabled = 0;
    d->backend      = Q4_DMA_BACKEND_L2FETCH;
}

void q4_dma_l2fetch_1d(const void *ptr, uint32_t bytes) {
    if (!ptr || bytes == 0u) return;
    uint32_t w = (bytes > 65535u) ? 65535u : bytes;
    /* HEXAGON_V64_CREATE_H(dir=0, stride=w, width=w, height=1):
     * lo32 (r4) = (width << 16) | height, hi32 (r5) = (dir << 16) | stride. */
    uint64_t cfg = ((uint64_t)w << 32) | ((uint64_t)w << 16) | 1ULL;
    Q6_l2fetch_AP((void *)(uintptr_t)ptr, cfg);
}

void q4_dma_l2fetch_2d(const void *ptr, uint32_t width, uint32_t height, uint32_t stride) {
    if (!ptr || width == 0u || height == 0u) return;
    uint64_t cfg = (((uint64_t)stride & 0xFFFFULL) << 32) |
                   (((uint64_t)width  & 0xFFFFULL) << 16) |
                   ((uint64_t)height  & 0xFFFFULL);
    Q6_l2fetch_AP((void *)(uintptr_t)ptr, cfg);
}

static inline void q4_dma_release_line(const void *addr) {
    /* Ordering barrier required before handing descriptor to Hexagon v81 HW uDMA (#131/#134). */
    __asm__ volatile(" release(%0):at" : : "r"(addr) : "memory");
}

static inline void *q4_dma_slot_ptr(const q4_dma_ctx_t *d, uint32_t slot) {
    return (void *)((uint8_t *)d->desc_ring + (size_t)slot * 64u);
}

static inline void q4_fill_desc0_flush(q4_udma_desc0_t *desc, void *dst, const void *src,
                                       uint32_t bytes, int bypass_l2) {
    desc->next      = 0u;
    desc->length    = bytes & 0x00FFFFFFu;
    desc->desctype  = 0u; /* TYPE0 1D linear */
    desc->dstcomp   = 0u;
    desc->srccomp   = 0u;
    desc->dstbypass = bypass_l2 ? 1u : 0u;
    desc->srcbypass = bypass_l2 ? 1u : 0u; /* 1 => 75.36 GB/s DDR->VTCM! */
    desc->order     = 1u;
    desc->dstate    = 0u;
    desc->src       = (uint32_t)(uintptr_t)src;
    desc->dst       = (uint32_t)(uintptr_t)dst;
    /* Rule #3: Full 64B L1+L2 flush+invalidate so HW never sees stale dstate=1. */
    (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)desc, (qurt_size_t)64u,
                               QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}

static inline void q4_fill_desc2d_va40_flush(q4_udma_desc2d_v81_t *desc, void *dst_vtcm,
                                             uint64_t src_va64, uint32_t bytes, int bypass_l2) {
    memset(desc, 0, sizeof(*desc));
    desc->next       = 0u;
    desc->dst_stride = bytes;
    desc->desc_size  = 1u; /* 2D 32-byte descriptor */
    desc->dst_comp   = 0u;
    desc->src_comp   = 0u;
    desc->dst_bypass = 0u; /* dst is VTCM */
    desc->src_bypass = bypass_l2 ? 1u : 0u;
    desc->order      = 0u;
    desc->done       = 0u;
    desc->src        = (uint32_t)(src_va64 & 0xFFFFFFFFULL);
    desc->dst        = (uint32_t)(uintptr_t)dst_vtcm;
    desc->desc_type  = Q4_UDMA_DESC_TYPE_2D_VA40; /* 10 = 40-bit extended VA (v81+) */
    desc->src_upper  = (uint32_t)((src_va64 >> 32) & 0xFFULL);
    desc->dst_upper  = 0u;
    desc->allocation = 0u;
    desc->reserved0  = 0u;
    desc->transform  = 0u;
    desc->row_size   = bytes;
    desc->nrows_lo   = 1u; /* 1D contiguous transfer via 2D nrows=1 */
    desc->nrows_hi   = 0u;
    desc->src_stride = bytes;
    desc->offset     = 0u;
    desc->reserved1  = 0u;
    (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)desc, (qurt_size_t)64u,
                               QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}

int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                         const void *src_ddr, uint32_t bytes, int bypass_l2) {
    if (!d || !dst_vtcm || !src_ddr || bytes == 0u) return Q4_ERR_INVALID_ARG;

    if (d->backend == Q4_DMA_BACKEND_UDMA && slot < d->max_descs && bytes <= 0x00FFFFFFu) {
        q4_udma_desc0_t *desc = (q4_udma_desc0_t *)q4_dma_slot_ptr(d, slot);
        q4_fill_desc0_flush(desc, dst_vtcm, src_ddr, bytes, bypass_l2);
        /* Rule #1: caller thread MUST hold qurt_hvx_lock(QURT_HVX_MODE_128B). */
        q4_dma_release_line(desc);
        Q6_dmstart_A(desc);
        return Q4_OK;
    }

    memcpy(dst_vtcm, src_ddr, bytes);
    return Q4_OK;
}

int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t prev_slot, uint32_t next_slot,
                   void *dst_vtcm, const void *src_ddr, uint32_t bytes, int bypass_l2) {
    if (!d || !dst_vtcm || !src_ddr || bytes == 0u) return Q4_ERR_INVALID_ARG;

    if (d->backend == Q4_DMA_BACKEND_UDMA &&
        prev_slot < d->max_descs && next_slot < d->max_descs &&
        bytes <= 0x00FFFFFFu) {
        void *prev = q4_dma_slot_ptr(d, prev_slot);
        q4_udma_desc0_t *next = (q4_udma_desc0_t *)q4_dma_slot_ptr(d, next_slot);
        q4_fill_desc0_flush(next, dst_vtcm, src_ddr, bytes, bypass_l2);
        q4_dma_release_line(next);
        Q6_dmlink_AA(prev, next);
        return Q4_OK;
    }

    memcpy(dst_vtcm, src_ddr, bytes);
    return Q4_OK;
}

int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                              uint64_t src_va64, uint32_t bytes, int bypass_l2) {
    if (!d || !dst_vtcm || src_va64 == 0ULL || bytes == 0u) return Q4_ERR_INVALID_ARG;
    if (!q4_va_is_ext40(src_va64)) {
        return q4_dma_copy_async_1d(d, slot, dst_vtcm,
                                    (const void *)(uintptr_t)src_va64, bytes, bypass_l2);
    }
    /* Extended 40-bit VA (sid=13): NEVER cast to 32-bit pointer or memcpy! */
    if (d->backend != Q4_DMA_BACKEND_UDMA || slot >= d->max_descs ||
        bytes > Q4_UDMA_VA40_MAX_BYTES || (src_va64 >> 40) != 0ULL) {
        return Q4_ERR_DMA_FAULT;
    }
    q4_udma_desc2d_v81_t *desc = (q4_udma_desc2d_v81_t *)q4_dma_slot_ptr(d, slot);
    q4_fill_desc2d_va40_flush(desc, dst_vtcm, src_va64, bytes, bypass_l2);
    q4_dma_release_line(desc);
    Q6_dmstart_A(desc);
    return Q4_OK;
}

int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t prev_slot, uint32_t next_slot,
                        void *dst_vtcm, uint64_t src_va64, uint32_t bytes, int bypass_l2) {
    if (!d || !dst_vtcm || src_va64 == 0ULL || bytes == 0u) return Q4_ERR_INVALID_ARG;
    if (!q4_va_is_ext40(src_va64)) {
        return q4_dma_link_1d(d, prev_slot, next_slot, dst_vtcm,
                              (const void *)(uintptr_t)src_va64, bytes, bypass_l2);
    }
    if (d->backend != Q4_DMA_BACKEND_UDMA || prev_slot >= d->max_descs ||
        next_slot >= d->max_descs || bytes > Q4_UDMA_VA40_MAX_BYTES ||
        (src_va64 >> 40) != 0ULL) {
        return Q4_ERR_DMA_FAULT;
    }
    void *prev = q4_dma_slot_ptr(d, prev_slot);
    q4_udma_desc2d_v81_t *next = (q4_udma_desc2d_v81_t *)q4_dma_slot_ptr(d, next_slot);
    q4_fill_desc2d_va40_flush(next, dst_vtcm, src_va64, bytes, bypass_l2);
    q4_dma_release_line(next);
    Q6_dmlink_AA(prev, next);
    return Q4_OK;
}

uint32_t q4_dma_poll(const q4_dma_ctx_t *d) {
    if (d && d->backend == Q4_DMA_BACKEND_UDMA) {
        return (uint32_t)Q6_R_dmpoll();
    }
    return 0u;
}

uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) {
    if (d && d->backend == Q4_DMA_BACKEND_UDMA) {
        uint32_t st = (uint32_t)Q6_R_dmwait();
        (void)qurt_user_dma_dmsyncht();
        return st;
    }
    return 0u;
}

/* ROADMAP C5: LLVM-21-safe per-descriptor dmpoll() guard!
 * Prevents LLVM 21 loop vectorizer/interleaver from stretching volatile poll latency.
 * Invalidates the 64B descriptor cacheline between polls so non-snooped L1D/L2
 * never caches stale dstate=0 while HW uDMA writes dstate=1 to DDR. */
void q4_dma_poll_desc_done(const volatile q4_udma_desc0_t *desc) {
    if (!desc) return;
    #pragma clang loop vectorize(disable) interleave(disable)
    for (;;) {
        (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)desc, (qurt_size_t)64u,
                                   QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        if (desc->dstate) break;
        (void)Q6_R_dmpoll();
    }
}

/* =========================================================================
 * ROADMAP C5: Dummy-Push Pointer-Recycling uDMA Pipeline Ring
 *   - Pre-seeds ring with zero-length dummy descriptors (dstate=1) carrying
 *     ping-pong VTCM pointers in .dst / ptrs[] for branch-free consumer pop.
 *   - Chains live transfers via release():at + Q6_dmlink_AA without full
 *     dmwait() drain between consecutive tiles.
 *   - Strictly honors SM8850 silicon rules #1..#4 (DDR-resident 64B-isolated
 *     descriptors, L1+L2 flush-inv before handoff, srcbypass=1).
 * ========================================================================= */
static inline void *q4_dma_ring_desc(const q4_dma_ring_t *r, uint32_t idx) {
    return (void *)(r->descs_raw + (size_t)idx * 64u);
}

int q4_dma_ring_init(q4_dma_ring_t *r, q4_dma_ctx_t *dma, uint32_t cap_pow2) {
    if (!r) return Q4_ERR_INVALID_ARG;
    memset(r, 0, sizeof(*r));
    if (cap_pow2 < 2u) cap_pow2 = 4u;
    if (cap_pow2 > Q4_DMA_RING_MAX_CAP) cap_pow2 = Q4_DMA_RING_MAX_CAP;
    if ((cap_pow2 & (cap_pow2 - 1u)) != 0u) return Q4_ERR_INVALID_ARG;
    size_t bytes = (size_t)cap_pow2 * 64u;
    uint8_t *raw = (uint8_t *)memalign(64u, bytes);
    if (!raw) return Q4_ERR_INTERNAL;
    memset(raw, 0, bytes);
    (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)raw, (qurt_size_t)bytes,
                               QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    r->dma       = dma;
    r->descs_raw = raw;
    r->cap       = cap_pow2;
    r->mask      = cap_pow2 - 1u;
    return Q4_OK;
}

void q4_dma_ring_destroy(q4_dma_ring_t *r) {
    if (!r) return;
    if (r->hw_active && r->dma && r->dma->backend == Q4_DMA_BACKEND_UDMA) {
        (void)q4_dma_wait_all(r->dma);
    }
    if (r->descs_raw) {
        free(r->descs_raw);
        r->descs_raw = NULL;
    }
    memset(r, 0, sizeof(*r));
}

int q4_dma_ring_seed_dummy(q4_dma_ring_t *r, void *vtcm_buf) {
    if (!r || !r->descs_raw || r->in_flight >= r->cap) return Q4_ERR_INVALID_ARG;
    uint32_t slot = r->tail;
    q4_udma_desc0_t *desc = (q4_udma_desc0_t *)q4_dma_ring_desc(r, slot);
    memset(desc, 0, sizeof(*desc));
    desc->dst    = (uint32_t)(uintptr_t)vtcm_buf;
    desc->dstate = 1u; /* pre-completed dummy pointer carrier */
    r->ptrs[slot] = vtcm_buf;
    r->tail = (slot + 1u) & r->mask;
    r->in_flight++;
    return Q4_OK;
}

int q4_dma_ring_push_1d(q4_dma_ring_t *r, void *dst_vtcm, const void *src_ddr,
                        uint32_t bytes, int bypass_l2) {
    if (!r || !r->descs_raw || !dst_vtcm || !src_ddr || bytes == 0u ||
        r->in_flight >= r->cap) {
        return Q4_ERR_INVALID_ARG;
    }
    uint32_t slot = r->tail;
    q4_udma_desc0_t *desc = (q4_udma_desc0_t *)q4_dma_ring_desc(r, slot);
    r->ptrs[slot] = dst_vtcm;
    if (r->dma && r->dma->backend == Q4_DMA_BACKEND_UDMA && bytes <= 0x00FFFFFFu) {
        q4_fill_desc0_flush(desc, dst_vtcm, src_ddr, bytes, bypass_l2);
        q4_dma_release_line(desc);
        if (!r->hw_active) {
            Q6_dmstart_A(desc);
            r->hw_active = 1;
        } else {
            Q6_dmlink_AA(q4_dma_ring_desc(r, r->last_live), desc);
        }
        r->last_live = slot;
    } else {
        memcpy(dst_vtcm, src_ddr, bytes);
        desc->dst    = (uint32_t)(uintptr_t)dst_vtcm;
        desc->dstate = 1u;
    }
    r->tail = (slot + 1u) & r->mask;
    r->in_flight++;
    return Q4_OK;
}

int q4_dma_ring_push_va64(q4_dma_ring_t *r, void *dst_vtcm, uint64_t src_va64,
                          uint32_t bytes, int bypass_l2) {
    if (!r || !r->descs_raw || !dst_vtcm || src_va64 == 0ULL || bytes == 0u ||
        r->in_flight >= r->cap) {
        return Q4_ERR_INVALID_ARG;
    }
    if (!q4_va_is_ext40(src_va64)) {
        return q4_dma_ring_push_1d(r, dst_vtcm, (const void *)(uintptr_t)src_va64, bytes, bypass_l2);
    }
    if (!r->dma || r->dma->backend != Q4_DMA_BACKEND_UDMA ||
        bytes > Q4_UDMA_VA40_MAX_BYTES || (src_va64 >> 40) != 0ULL) {
        return Q4_ERR_DMA_FAULT;
    }
    uint32_t slot = r->tail;
    q4_udma_desc2d_v81_t *desc = (q4_udma_desc2d_v81_t *)q4_dma_ring_desc(r, slot);
    r->ptrs[slot] = dst_vtcm;
    q4_fill_desc2d_va40_flush(desc, dst_vtcm, src_va64, bytes, bypass_l2);
    q4_dma_release_line(desc);
    if (!r->hw_active) {
        Q6_dmstart_A(desc);
        r->hw_active = 1;
    } else {
        Q6_dmlink_AA(q4_dma_ring_desc(r, r->last_live), desc);
    }
    r->last_live = slot;
    r->tail = (slot + 1u) & r->mask;
    r->in_flight++;
    return Q4_OK;
}

void *q4_dma_ring_pop(q4_dma_ring_t *r) {
    if (!r || !r->descs_raw || r->in_flight == 0u) return NULL;
    uint32_t slot = r->head;
    volatile q4_udma_desc0_t *desc = (volatile q4_udma_desc0_t *)q4_dma_ring_desc(r, slot);
    if (!desc->dstate && r->dma && r->dma->backend == Q4_DMA_BACKEND_UDMA) {
        /* Invalidate descriptor cacheline before reading HW-updated dstate bit! */
        q4_dma_poll_desc_done(desc);
        (void)qurt_user_dma_dmsyncht();
    }
    void *ptr = r->ptrs[slot];
    r->head = (slot + 1u) & r->mask;
    r->in_flight--;
    if (r->in_flight == 0u) r->hw_active = 0;
    return ptr;
}

static inline void q4_dcache_op_aligned(const void *ptr, size_t bytes, qurt_mem_cache_op_t op) {
    if (!ptr || bytes == 0u) return;
    /* Round out to full 64B L1D/L2 cachelines; qurt_mem_cache_clean executes syncht on v60+.
     * Note (NG-ISA-10 / #71): FASTRPC_MAP_FD + HAP_mmap_get maps DMA-BUFs WB-cached in
     * Hexagon's non-snooped L1D/L2 even when allocated RPCMEM_FLAG_UNCACHED on ARM64! */
    uintptr_t raw   = (uintptr_t)ptr;
    uintptr_t start = raw & ~(uintptr_t)63u;
    uintptr_t end_r = raw + bytes;
    if (end_r < raw) end_r = ~(uintptr_t)63u;
    uintptr_t end   = (end_r + 63u) & ~(uintptr_t)63u;
    if (end <= start) end = start + 64u;
    (void)qurt_mem_cache_clean((qurt_addr_t)start, (qurt_size_t)(end - start),
                               op, QURT_MEM_DCACHE);
}

void q4_dcache_invalidate(const void *ptr, size_t bytes) {
    q4_dcache_op_aligned(ptr, bytes, QURT_MEM_CACHE_INVALIDATE);
}

void q4_dcache_clean(const void *ptr, size_t bytes) {
    q4_dcache_op_aligned(ptr, bytes, QURT_MEM_CACHE_FLUSH_INVALIDATE);
}

void q4_dcache_flush_inv(const void *ptr, size_t bytes) {
    q4_dcache_op_aligned(ptr, bytes, QURT_MEM_CACHE_FLUSH_INVALIDATE);
}
