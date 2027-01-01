/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * test_v422_e2_fastrpc.c — Dedicated Verification Suite for Engine Batch E-2:
 *   1. #406: Checked q4_dsp_register_slab() & pre-init Q4_OP_INIT quarantine-bypass guard
 *   2. #411: --dma40-wb Q4_OP_REGISTER_MEM strict loop_rc + seq + opcode correlation
 *   3. #412: --dma40-wb DSP unmap rollback (unregister_slab + ring clear + unmap_fd_va + munmap)
 *   4. #364-1: thermal_guard CDSP callback serialization, retry-on-failure & detach UAF safety
 *   5. #364-2: dsp/q4_dcvs.h set_hmx_corner-only release & honest legacy corner telemetry
 *   6. #364-3: include/q4_smmu_align.h overflow guards (align_slab_size, plan_t1_order, GDN stride)
 *   7. #364-4: include/q4_mem_advise.h madvise errno classification & bounded meminfo parser
 *   8. #403: Immutable build-mode marker embedded in engine binary
 */
#define _GNU_SOURCE
#include "q4_dcvs.h"
#include "q4_ipc.h"
#include "q4_mem_advise.h"
#include "q4_smmu_align.h"
#include "thermal_guard.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#include <unistd.h>
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __func__, __LINE__, (msg));  \
            g_fail++;                                                          \
        }                                                                      \
    } while (0)

/* Must mirror q4_slab_rollback_ops_t in src/fastrpc_bridge.c (Q4_ENABLE_TEST_MOCKS) */
typedef struct q4_slab_rollback_ops {
    void *user;
    int  (*register_slab)(void *user, uint32_t slot, uint64_t dva, uint64_t size_b, uint32_t flags);
    int  (*unregister_slab)(void *user, uint32_t slot);
    int  (*unmap_fd_va)(void *user, int32_t fd, int32_t *out_urc);
    int  (*fastrpc_munmap_fn)(void *user, int32_t fd, void *host_ptr, size_t size_b);
    void (*rpcmem_free_fn)(void *user, void *host_ptr);
    void (*arbiter_release_fn)(void *user, uint64_t size_b);
    void (*quarantine_fn)(void *user, int32_t fd, void *host_ptr, uint64_t dva,
                          uint64_t size_b, bool va_still_mapped,
                          bool smmu_still_mapped, int32_t err_rc);
} q4_slab_rollback_ops_t;

extern bool q4_test_ring_consume_correlated_cpl(q4_ipc_ring_t *rr,
                                                int loop_rc,
                                                uint64_t expected_seq,
                                                uint32_t expected_opcode,
                                                q4_cpl_t *out_cpl);

extern int q4_test_slab_unwind_dsp_and_free(const q4_slab_rollback_ops_t *ops,
                                            q4_ipc_ring_t *ring,
                                            uint32_t slot,
                                            bool dsp_rgn_written,
                                            bool ring_published,
                                            bool rewind_n_regions,
                                            uint32_t prev_n_regions,
                                            int32_t fd,
                                            void *host_ptr,
                                            uint64_t dva,
                                            uint64_t size_b,
                                            bool *io_va_mapped,
                                            bool *io_smmu_mapped,
                                            int32_t init_err_rc,
                                            bool free_dmabuf);

extern int q4_test_slab_register_checked(const q4_slab_rollback_ops_t *ops,
                                         q4_ipc_ring_t *ring,
                                         uint32_t slot,
                                         uint32_t kind,
                                         uint64_t file_base_off,
                                         int32_t fd,
                                         void *host_ptr,
                                         uint64_t dva,
                                         uint64_t size_b,
                                         uint32_t flags,
                                         bool rewind_n_regions,
                                         uint32_t prev_n_regions,
                                         uint32_t new_n_regions,
                                         bool dsp_rgn_written,
                                         bool *io_va_mapped,
                                         bool *io_smmu_mapped,
                                         int *out_reg_rc);

extern const char *q4_test_engine_build_mode_marker(void);

/* =========================================================================
 * Mock FastRPC / DSP Rollback Harness (#406 & #412)
 * ========================================================================= */

typedef enum mock_op_kind {
    MOP_REGISTER    = 1,
    MOP_UNREGISTER  = 2,
    MOP_UNMAP_VA    = 3,
    MOP_MUNMAP      = 4,
    MOP_RPCMEM_FREE = 5,
    MOP_ARBITER_REL = 6,
    MOP_QUARANTINE  = 7
} mock_op_kind_t;

typedef struct mock_rb_state {
    int      reg_rc;
    int      unmap_rpc_rc;
    int32_t  unmap_urc;
    int      munmap_rc;

    uint32_t reg_calls;
    uint32_t unreg_calls;
    uint32_t unmap_va_calls;
    uint32_t munmap_calls;
    uint32_t free_calls;
    uint32_t arbiter_calls;
    uint32_t quarantine_calls;

    uint32_t last_unreg_slot;
    int32_t  last_unmap_fd;
    uint64_t last_arbiter_bytes;
    bool     last_q_va_still;
    bool     last_q_smmu_still;
    int32_t  last_q_err;

    mock_op_kind_t log[16];
    uint32_t       log_n;
} mock_rb_state_t;

static void mock_log_push(mock_rb_state_t *m, mock_op_kind_t k) {
    if (m->log_n < 16u) m->log[m->log_n++] = k;
}

static int mk_rb_register(void *u, uint32_t slot, uint64_t dva, uint64_t sz, uint32_t fl) {
    (void)slot; (void)dva; (void)sz; (void)fl;
    mock_rb_state_t *m = (mock_rb_state_t *)u;
    m->reg_calls++;
    mock_log_push(m, MOP_REGISTER);
    return m->reg_rc;
}

static int mk_rb_unregister(void *u, uint32_t slot) {
    mock_rb_state_t *m = (mock_rb_state_t *)u;
    m->unreg_calls++;
    m->last_unreg_slot = slot;
    mock_log_push(m, MOP_UNREGISTER);
    return 0;
}

static int mk_rb_unmap_va(void *u, int32_t fd, int32_t *out_urc) {
    mock_rb_state_t *m = (mock_rb_state_t *)u;
    m->unmap_va_calls++;
    m->last_unmap_fd = fd;
    mock_log_push(m, MOP_UNMAP_VA);
    if (out_urc) *out_urc = m->unmap_urc;
    return m->unmap_rpc_rc;
}

static int mk_rb_munmap(void *u, int32_t fd, void *ptr, size_t sz) {
    (void)fd; (void)ptr; (void)sz;
    mock_rb_state_t *m = (mock_rb_state_t *)u;
    m->munmap_calls++;
    mock_log_push(m, MOP_MUNMAP);
    return m->munmap_rc;
}

static void mk_rb_free(void *u, void *ptr) {
    (void)ptr;
    mock_rb_state_t *m = (mock_rb_state_t *)u;
    m->free_calls++;
    mock_log_push(m, MOP_RPCMEM_FREE);
}

static void mk_rb_arbiter(void *u, uint64_t sz) {
    mock_rb_state_t *m = (mock_rb_state_t *)u;
    m->arbiter_calls++;
    m->last_arbiter_bytes = sz;
    mock_log_push(m, MOP_ARBITER_REL);
}

static void mk_rb_quarantine(void *u, int32_t fd, void *ptr, uint64_t dva, uint64_t sz,
                             bool va_still, bool smmu_still, int32_t err) {
    (void)fd; (void)ptr; (void)dva; (void)sz;
    mock_rb_state_t *m = (mock_rb_state_t *)u;
    m->quarantine_calls++;
    m->last_q_va_still   = va_still;
    m->last_q_smmu_still = smmu_still;
    m->last_q_err        = err;
    mock_log_push(m, MOP_QUARANTINE);
}

static void make_mock_ops(q4_slab_rollback_ops_t *ops, mock_rb_state_t *st) {
    memset(st, 0, sizeof(*st));
    st->last_unreg_slot = UINT32_MAX;
    st->last_unmap_fd   = -1;
    memset(ops, 0, sizeof(*ops));
    ops->user               = st;
    ops->register_slab      = mk_rb_register;
    ops->unregister_slab    = mk_rb_unregister;
    ops->unmap_fd_va        = mk_rb_unmap_va;
    ops->fastrpc_munmap_fn  = mk_rb_munmap;
    ops->rpcmem_free_fn     = mk_rb_free;
    ops->arbiter_release_fn = mk_rb_arbiter;
    ops->quarantine_fn      = mk_rb_quarantine;
}

/* =========================================================================
 * 1. Issue #406: Checked q4_dsp_register_slab & Pre-Init Quarantine Guard
 * ========================================================================= */
static void test_issue406_register_slab_and_preinit_quarantine(void) {
    q4_ipc_ring_t *ring = (q4_ipc_ring_t *)calloc(1u, sizeof(q4_ipc_ring_t));
    CHECK(ring != NULL, "alloc test ring");
    if (!ring) return;

    uint8_t dummy_buf[64];
    const uint64_t sz512m = 512ULL << 20;
    const uint64_t ext_va = 0x1000000000ULL;

    /* 1a. Success path publishes ring->regions[slot] and advances n_regions */
    q4_slab_rollback_ops_t ops;
    mock_rb_state_t st;
    make_mock_ops(&ops, &st);
    ring->n_regions = 3u;
    bool va_m = true, smmu_m = true;
    int reg_rc = -1;
    int rc = q4_test_slab_register_checked(
        &ops, ring, 3u, Q4_RGN_DENSE_TRUNK, 4096ULL, 42, dummy_buf,
        0x20000000ULL, sz512m, Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_READONLY,
        true, 3u, 4u, false, &va_m, &smmu_m, &reg_rc);
    CHECK(rc == Q4_OK && reg_rc == 0 &&
          ring->n_regions == 4u &&
          ring->regions[3].dsp_vaddr == 0x20000000ULL &&
          ring->regions[3].size_bytes == sz512m &&
          ring->regions[3].dmabuf_fd == 42 &&
          (ring->regions[3].flags & Q4_RGN_FLAG_VALID) != 0u &&
          st.unmap_va_calls == 0u && st.munmap_calls == 0u && st.free_calls == 0u,
          "#406: register_slab success publishes ring slot and performs 0 rollback");

    /* 1b. Pre-init quarantine rejection (AEE_EBADPARM = 0x80000406): even when wb path
     * previously populated ring->regions[4], rejection clears ring slot, rewinds n_regions,
     * unregisters DSP slot, unmaps VA -> munmaps -> frees -> releases arbiter! */
    make_mock_ops(&ops, &st);
    st.reg_rc = (int)0x80000406u; /* AEE_EBADPARM */
    ring->regions[4].dsp_vaddr = ext_va;
    ring->regions[4].flags     = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40;
    ring->regions[4].dmabuf_fd = 77;
    ring->n_regions            = 5u;
    va_m = true; smmu_m = true; reg_rc = 0;
    rc = q4_test_slab_register_checked(
        &ops, ring, 4u, Q4_RGN_EXPERT_CACHE, 0ULL, 77, dummy_buf,
        ext_va, sz512m, Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40,
        true, 4u, 5u, true, &va_m, &smmu_m, &reg_rc);
    CHECK(rc == Q4_ERR_DMA_FAULT && (unsigned)reg_rc == 0x80000406u &&
          ring->n_regions == 4u &&
          ring->regions[4].dsp_vaddr == 0ULL &&
          ring->regions[4].flags == 0u &&
          ring->regions[4].dmabuf_fd == -1 &&
          !va_m && !smmu_m &&
          st.log_n == 6u &&
          st.log[0] == MOP_REGISTER &&
          st.log[1] == MOP_UNREGISTER &&
          st.log[2] == MOP_UNMAP_VA &&
          st.log[3] == MOP_MUNMAP &&
          st.log[4] == MOP_RPCMEM_FREE &&
          st.log[5] == MOP_ARBITER_REL &&
          st.last_arbiter_bytes == sz512m &&
          st.quarantine_calls == 0u,
          "#406: pre-init register_slab failure clears ring, rewinds n_regions, and unwinds in exact order");

    /* Simulate Q4_OP_INIT memcpy(s->regions, ring->regions, sizeof(s->regions)):
     * quarantined slot 4 MUST remain zeroed (no pre-init quarantine bypass)! */
    q4_mem_region_t dsp_regions[Q4_MAX_MEM_REGIONS];
    memcpy(dsp_regions, ring->regions, sizeof(dsp_regions));
    CHECK((dsp_regions[4].flags & Q4_RGN_FLAG_VALID) == 0u &&
          dsp_regions[4].dsp_vaddr == 0ULL &&
          (dsp_regions[3].flags & Q4_RGN_FLAG_VALID) != 0u,
          "#406: Q4_OP_INIT memcpy cannot resurrect rejected/quarantined slot");

    /* 1c. Dynamic T2 regrow (Site 3, rewind_n_regions == false): keeps n_regions intact
     * while clearing ring->regions[region_id] and unwinding slab cleanly */
    make_mock_ops(&ops, &st);
    st.reg_rc = (int)0x80000406u;
    ring->n_regions = 6u;
    ring->regions[2].flags = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40;
    va_m = true; smmu_m = true; reg_rc = 0;
    rc = q4_test_slab_register_checked(
        &ops, ring, 2u, Q4_RGN_EXPERT_CACHE, 0ULL, 88, dummy_buf,
        ext_va, sz512m, Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40,
        false, 6u, 6u, false, &va_m, &smmu_m, &reg_rc);
    CHECK(rc == Q4_ERR_DMA_FAULT &&
          ring->n_regions == 6u &&
          ring->regions[2].flags == 0u &&
          ring->regions[2].dmabuf_fd == -1 &&
          st.unreg_calls == 0u &&
          st.unmap_va_calls == 1u &&
          st.munmap_calls == 1u &&
          st.free_calls == 1u &&
          st.arbiter_calls == 1u,
          "#406: dynamic T2 regrow rejection clears slot without shrinking n_regions and frees dmabuf");

    /* 1d. SMMU SSR guard: register_slab fails AND unmap_fd_va fails -> MUST skip munmap/free & quarantine */
    make_mock_ops(&ops, &st);
    st.reg_rc    = (int)0x80000406u;
    st.unmap_urc = -5;
    va_m = true; smmu_m = true; reg_rc = 0;
    rc = q4_test_slab_register_checked(
        &ops, ring, 5u, Q4_RGN_DENSE_TRUNK, 0ULL, 99, dummy_buf,
        0x30000000ULL, sz512m, Q4_RGN_FLAG_VALID,
        true, 5u, 6u, false, &va_m, &smmu_m, &reg_rc);
    CHECK(rc == Q4_ERR_DMA_FAULT &&
          va_m && smmu_m &&
          st.unmap_va_calls == 1u &&
          st.munmap_calls == 0u &&
          st.free_calls == 0u &&
          st.arbiter_calls == 0u &&
          st.quarantine_calls == 1u &&
          st.last_q_va_still && st.last_q_smmu_still && st.last_q_err == -5,
          "#406: failed unmap_fd_va during register_slab rollback skips munmap+rpcmem_free and quarantines");

    /* 1e. SMMU SSR guard: register_slab fails, unmap_fd_va succeeds, munmap fails -> skip free & quarantine */
    make_mock_ops(&ops, &st);
    st.reg_rc    = (int)0x80000406u;
    st.munmap_rc = -16;
    va_m = true; smmu_m = true; reg_rc = 0;
    rc = q4_test_slab_register_checked(
        &ops, ring, 5u, Q4_RGN_DENSE_TRUNK, 0ULL, 100, dummy_buf,
        0x30000000ULL, sz512m, Q4_RGN_FLAG_VALID,
        true, 5u, 6u, false, &va_m, &smmu_m, &reg_rc);
    CHECK(rc == Q4_ERR_DMA_FAULT &&
          !va_m && smmu_m &&
          st.unmap_va_calls == 1u &&
          st.munmap_calls == 1u &&
          st.free_calls == 0u &&
          st.arbiter_calls == 0u &&
          st.quarantine_calls == 1u &&
          !st.last_q_va_still && st.last_q_smmu_still && st.last_q_err == -16,
          "#406: failed fastrpc_munmap during register_slab rollback skips rpcmem_free and quarantines");

    free(ring);
}

/* =========================================================================
 * 2. Issue #411: --dma40-wb Ring Completion Correlation (loop_rc + seq + op)
 * ========================================================================= */
static void test_issue411_dma40_wb_completion_correlation(void) {
    q4_ipc_ring_t *rr = (q4_ipc_ring_t *)calloc(1u, sizeof(q4_ipc_ring_t));
    CHECK(rr != NULL, "alloc ipc ring");
    if (!rr) return;

    q4_cpl_t out;
    memset(&out, 0, sizeof(out));

    /* Empty ring returns false and preserves cpl_tail */
    rr->cpl_head = 0ULL;
    rr->cpl_tail = 0ULL;
    CHECK(!q4_test_ring_consume_correlated_cpl(rr, 0, 1ULL, Q4_OP_REGISTER_MEM, &out) &&
          rr->cpl_tail == 0ULL,
          "#411: empty ring returns false without moving cpl_tail");

    /* Push Slab A's stale completion (seq=1, valid ext40 VA) at slot 0 */
    rr->cpls[0].seq        = 1ULL;
    rr->cpls[0].opcode     = Q4_OP_REGISTER_MEM;
    rr->cpls[0].status     = Q4_OK;
    rr->cpls[0].out_val[0] = 0x1000000000ULL;
    rr->cpl_head           = 1ULL;
    rr->cpl_tail           = 0ULL;

    /* Non-zero loop_rc MUST bail without popping cpl_tail even if a matching entry exists! */
    CHECK(!q4_test_ring_consume_correlated_cpl(rr, -1, 1ULL, Q4_OP_REGISTER_MEM, &out) &&
          rr->cpl_tail == 0ULL,
          "#411: non-zero run_ring_loop rc refuses to pop cpl_tail");

    /* Slab B expecting seq=2 MUST NOT pop Slab A's stale seq=1 completion! */
    CHECK(!q4_test_ring_consume_correlated_cpl(rr, 0, 2ULL, Q4_OP_REGISTER_MEM, &out) &&
          rr->cpl_tail == 0ULL,
          "#411: seq mismatch leaves stale Slab A completion unpopped (no VA misattribution)");

    /* Wrong opcode (PING instead of REGISTER_MEM) with matching seq MUST NOT pop! */
    rr->cpls[0].opcode = Q4_OP_PING;
    CHECK(!q4_test_ring_consume_correlated_cpl(rr, 0, 1ULL, Q4_OP_REGISTER_MEM, &out) &&
          rr->cpl_tail == 0ULL,
          "#411: opcode mismatch leaves completion unpopped");

    /* Exact seq + opcode match pops cleanly */
    rr->cpls[0].opcode = Q4_OP_REGISTER_MEM;
    CHECK(q4_test_ring_consume_correlated_cpl(rr, 0, 1ULL, Q4_OP_REGISTER_MEM, &out) &&
          rr->cpl_tail == 1ULL &&
          out.seq == 1ULL &&
          out.opcode == Q4_OP_REGISTER_MEM &&
          out.out_val[0] == 0x1000000000ULL,
          "#411: exact seq + opcode match pops completion and advances cpl_tail");

    /* Wraparound across Q4_IPC_RING_CAP (63 -> 64 -> 65) */
    rr->cpl_tail = (uint64_t)Q4_IPC_RING_CAP - 1ULL;
    rr->cpl_head = (uint64_t)Q4_IPC_RING_CAP + 1ULL;
    rr->cpls[Q4_IPC_RING_CAP - 1u].seq        = 64ULL;
    rr->cpls[Q4_IPC_RING_CAP - 1u].opcode     = Q4_OP_REGISTER_MEM;
    rr->cpls[Q4_IPC_RING_CAP - 1u].status     = Q4_OK;
    rr->cpls[Q4_IPC_RING_CAP - 1u].out_val[0] = 0x1100000000ULL;
    rr->cpls[0].seq        = 65ULL;
    rr->cpls[0].opcode     = Q4_OP_REGISTER_MEM;
    rr->cpls[0].status     = Q4_OK;
    rr->cpls[0].out_val[0] = 0x1200000000ULL;

    CHECK(q4_test_ring_consume_correlated_cpl(rr, 0, 64ULL, Q4_OP_REGISTER_MEM, &out) &&
          rr->cpl_tail == (uint64_t)Q4_IPC_RING_CAP &&
          out.out_val[0] == 0x1100000000ULL,
          "#411: wraparound slot 63 correlates and advances cleanly");
    CHECK(q4_test_ring_consume_correlated_cpl(rr, 0, 65ULL, Q4_OP_REGISTER_MEM, &out) &&
          rr->cpl_tail == (uint64_t)Q4_IPC_RING_CAP + 1ULL &&
          out.out_val[0] == 0x1200000000ULL,
          "#411: wraparound slot 64 (idx 0) correlates and advances cleanly");

    free(rr);
}

/* =========================================================================
 * 3. Issue #412: --dma40-wb DSP Unmap Rollback & Ring Region Cleanup
 * ========================================================================= */
static void test_issue412_dma40_wb_dsp_unmap_rollback(void) {
    q4_ipc_ring_t *ring = (q4_ipc_ring_t *)calloc(1u, sizeof(q4_ipc_ring_t));
    CHECK(ring != NULL, "alloc ring for #412");
    if (!ring) return;

    uint8_t dummy_buf[64];
    const uint64_t sz512m = 512ULL << 20;
    const uint64_t low_va = 0x80000000ULL; /* Non-ext40 (< 2^40) VA returned by HAP_MEM_MAP */

    /* 3a. Non-ext40 VA from REGISTER_MEM -> full rollback before rpcmem_free */
    q4_slab_rollback_ops_t ops;
    mock_rb_state_t st;
    make_mock_ops(&ops, &st);
    ring->n_regions            = 8u;
    ring->regions[7].flags     = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40;
    ring->regions[7].dsp_vaddr = low_va;
    ring->regions[7].dmabuf_fd = 55;
    bool va_m = true, smmu_m = true;
    int rc = q4_test_slab_unwind_dsp_and_free(
        &ops, ring, 7u, true, true, true, 7u,
        55, dummy_buf, low_va, sz512m, &va_m, &smmu_m, Q4_ERR_DMA_FAULT, true);
    CHECK(rc == 0 && !va_m && !smmu_m &&
          ring->n_regions == 7u &&
          ring->regions[7].flags == 0u &&
          ring->regions[7].dsp_vaddr == 0ULL &&
          ring->regions[7].dmabuf_fd == -1 &&
          st.last_unreg_slot == 7u &&
          st.last_unmap_fd == 55 &&
          st.log_n == 5u &&
          st.log[0] == MOP_UNREGISTER &&
          st.log[1] == MOP_UNMAP_VA &&
          st.log[2] == MOP_MUNMAP &&
          st.log[3] == MOP_RPCMEM_FREE &&
          st.log[4] == MOP_ARBITER_REL &&
          st.quarantine_calls == 0u,
          "#412: full wb rollback runs unregister -> ring clear -> unmap_fd_va -> munmap -> free -> arbiter");

    /* 3b. Slab-0 EXTENDED=17 retry unwind (free_dmabuf == false): keeps dmabuf alive for re-mmap */
    make_mock_ops(&ops, &st);
    ring->n_regions            = 6u;
    ring->regions[5].flags     = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40;
    ring->regions[5].dsp_vaddr = low_va;
    ring->regions[5].dmabuf_fd = 66;
    va_m = true; smmu_m = true;
    rc = q4_test_slab_unwind_dsp_and_free(
        &ops, ring, 5u, true, true, true, 5u,
        66, dummy_buf, low_va, sz512m, &va_m, &smmu_m, Q4_ERR_DMA_FAULT, false);
    CHECK(rc == 0 && !va_m && !smmu_m &&
          ring->n_regions == 5u &&
          ring->regions[5].flags == 0u &&
          ring->regions[5].dmabuf_fd == -1 &&
          st.log_n == 3u &&
          st.log[0] == MOP_UNREGISTER &&
          st.log[1] == MOP_UNMAP_VA &&
          st.log[2] == MOP_MUNMAP &&
          st.free_calls == 0u &&
          st.arbiter_calls == 0u &&
          st.quarantine_calls == 0u,
          "#412: slab-0 EXTENDED=17 retry unwind unregisters & unmaps DSP VA before munmap without freeing dmabuf");

    /* 3c. REGISTER_MEM returned Q4_ERR_DMA_FAULT (va_m == false, dsp_rgn_written == true):
     * MUST still unregister s->regions[slot] and clear ring->regions[slot] + rewind n_regions */
    make_mock_ops(&ops, &st);
    ring->n_regions            = 5u;
    ring->regions[4].flags     = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40;
    ring->regions[4].dmabuf_fd = 67;
    va_m = false; smmu_m = true;
    rc = q4_test_slab_unwind_dsp_and_free(
        &ops, ring, 4u, true, true, true, 4u,
        67, dummy_buf, 0ULL, sz512m, &va_m, &smmu_m, Q4_ERR_DMA_FAULT, true);
    CHECK(rc == 0 && !va_m && !smmu_m &&
          ring->n_regions == 4u &&
          ring->regions[4].flags == 0u &&
          st.unreg_calls == 1u &&
          st.unmap_va_calls == 0u &&
          st.munmap_calls == 1u &&
          st.free_calls == 1u &&
          st.arbiter_calls == 1u,
          "#412: failed REGISTER_MEM still unregisters DSP slot, clears ring, munmaps and frees");

    /* 3d. DSP unmap_fd_va fails during rollback -> MUST NOT call munmap/free; quarantines */
    make_mock_ops(&ops, &st);
    st.unmap_rpc_rc = -1;
    ring->n_regions = 5u;
    ring->regions[4].flags = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40;
    va_m = true; smmu_m = true;
    rc = q4_test_slab_unwind_dsp_and_free(
        &ops, ring, 4u, true, true, true, 4u,
        68, dummy_buf, low_va, sz512m, &va_m, &smmu_m, Q4_ERR_DMA_FAULT, true);
    CHECK(rc == -1 && va_m && smmu_m &&
          ring->n_regions == 4u &&
          ring->regions[4].flags == 0u &&
          st.unreg_calls == 1u &&
          st.unmap_va_calls == 1u &&
          st.munmap_calls == 0u &&
          st.free_calls == 0u &&
          st.arbiter_calls == 0u &&
          st.quarantine_calls == 1u &&
          st.last_q_va_still && st.last_q_smmu_still,
          "#412: failed unmap_fd_va blocks munmap+rpcmem_free and quarantines dmabuf");

    free(ring);
}

/* =========================================================================
 * 4. Issue #364-1: thermal_guard CDSP Callback Serialization, Retry & UAF
 * ========================================================================= */
typedef struct retry_cb_ctx {
    uint32_t calls;
    uint32_t fail_first_n;
    uint32_t last_mode;
} retry_cb_ctx_t;

static int32_t retry_cdsp_cb(uint32_t mode, void *user) {
    retry_cb_ctx_t *ctx = (retry_cb_ctx_t *)user;
    ctx->calls++;
    ctx->last_mode = mode;
    if (ctx->calls <= ctx->fail_first_n) {
        return -1; /* transient RPC failure */
    }
    return 0;
}

typedef struct detach_sentinel {
    uint32_t         magic;
    _Atomic uint32_t active_in_cb;
    _Atomic uint32_t max_concurrent;
    _Atomic uint32_t bad_magic;
    _Atomic uint32_t total_calls;
} detach_sentinel_t;

static int32_t slow_sentinel_cb(uint32_t mode, void *user) {
    (void)mode;
    detach_sentinel_t *s = (detach_sentinel_t *)user;
    uint32_t cur = atomic_fetch_add_explicit(&s->active_in_cb, 1u, memory_order_acq_rel) + 1u;
    uint32_t prev_max = atomic_load_explicit(&s->max_concurrent, memory_order_relaxed);
    while (cur > prev_max &&
           !atomic_compare_exchange_weak_explicit(&s->max_concurrent, &prev_max, cur,
                                                  memory_order_relaxed, memory_order_relaxed)) {
    }
    if (s->magic != 0x5A1E5A1Eu) {
        atomic_fetch_add_explicit(&s->bad_magic, 1u, memory_order_relaxed);
    }
    /* Small busy spin to widen any race window if serialization were broken */
    struct timespec ts = { 0, 50000L }; /* 50 us */
    nanosleep(&ts, NULL);
    if (s->magic != 0x5A1E5A1Eu) {
        atomic_fetch_add_explicit(&s->bad_magic, 1u, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&s->total_calls, 1u, memory_order_relaxed);
    atomic_fetch_sub_explicit(&s->active_in_cb, 1u, memory_order_acq_rel);
    return 0;
}

typedef struct detach_worker_arg {
    q4_thermal_guard_t *g;
    _Atomic bool       *stop;
    uint32_t            tid;
} detach_worker_arg_t;

static void *detach_worker_fn(void *arg) {
    detach_worker_arg_t *w = (detach_worker_arg_t *)arg;
    uint32_t iter = 0u;
    while (!atomic_load_explicit(w->stop, memory_order_acquire)) {
        const float hr = ((iter + w->tid) & 1u) ? 0.98f : 0.30f;
        q4_thermal_guard_set_mock_headroom(w->g, hr);
        q4_thermal_cdsp_plan_t plan;
        q4_thermal_guard_plan_cdsp(w->g, (iter & 2u) != 0u, &plan);
        iter++;
    }
    return NULL;
}

static void test_issue364_1_thermal_cdsp_cb_serialization_and_retry(void) {
    q4_thermal_guard_t *g = q4_thermal_guard_create();
    CHECK(g != NULL, "thermal_guard_create for #364-1");
    if (!g) return;

    /* 4a. Transient RPC failure leaves state uncommitted so next plan_cdsp retries automatically */
    retry_cb_ctx_t rctx = { 0u, 2u, 0u };
    q4_thermal_guard_set_cdsp_cb(g, retry_cdsp_cb, &rctx);
    q4_thermal_guard_set_mock_status(g, Q4_THERMAL_NONE);
    q4_thermal_guard_set_mock_headroom(g, 0.98f);

    q4_thermal_cdsp_plan_t plan;
    q4_thermal_guard_stats_t stats;

    /* Attempt 1: cb fails (-1) -> tier_changed=false, stats still T0/TURBO/0 transitions,
     * but plan still reports T3 safety actions (fallback_sleep_ms, off-Prime, release_gpu_peel). */
    q4_thermal_guard_plan_cdsp(g, true, &plan);
    q4_thermal_guard_get_stats(g, &stats);
    CHECK(rctx.calls == 1u && rctx.last_mode == Q4_THERMAL_CDSP_MODE_T3 &&
          !plan.tier_changed &&
          plan.tier == Q4_THERMAL_CDSP_TIER_3_CLIFF &&
          plan.fallback_sleep_ms >= Q4_THERMAL_PROACTIVE_CLIFF_MS &&
          plan.prefer_non_prime && plan.release_gpu_peel &&
          stats.last_cdsp_tier == Q4_THERMAL_CDSP_TIER_0_BURST &&
          stats.last_cdsp_power_mode == Q4_THERMAL_CDSP_MODE_TURBO &&
          stats.cdsp_tier_transitions == 0ULL,
          "#364-1: attempt 1 cb failure does not commit tier/mode/transitions");

    /* Attempt 2: automatically retries cb(T3), fails again */
    q4_thermal_guard_plan_cdsp(g, true, &plan);
    q4_thermal_guard_get_stats(g, &stats);
    CHECK(rctx.calls == 2u && !plan.tier_changed && stats.cdsp_tier_transitions == 0ULL,
          "#364-1: attempt 2 automatically retries cb(T3)");

    /* Attempt 3: succeeds -> commits T3 + mode + transition count */
    q4_thermal_guard_plan_cdsp(g, true, &plan);
    q4_thermal_guard_get_stats(g, &stats);
    CHECK(rctx.calls == 3u && plan.tier_changed &&
          stats.last_cdsp_tier == Q4_THERMAL_CDSP_TIER_3_CLIFF &&
          stats.last_cdsp_power_mode == Q4_THERMAL_CDSP_MODE_T3 &&
          stats.cdsp_tier_transitions == 1ULL,
          "#364-1: attempt 3 succeeds and commits T3 cleanly");

    /* Attempt 4: steady state emits 0 redundant retries */
    q4_thermal_guard_plan_cdsp(g, true, &plan);
    CHECK(rctx.calls == 3u && !plan.tier_changed,
          "#364-1: steady state after commit emits 0 extra callbacks");

    /* 4b. Multi-threaded detach UAF & serialization stress test (ASan catches any UAF!) */
    _Atomic bool stop;
    atomic_init(&stop, false);
    pthread_t th[4];
    detach_worker_arg_t warg[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        warg[i].g    = g;
        warg[i].stop = &stop;
        warg[i].tid  = i;
        CHECK(pthread_create(&th[i], NULL, detach_worker_fn, &warg[i]) == 0,
              "#364-1: spawn concurrent plan_cdsp worker");
    }

    uint32_t max_conc_seen = 0u;
    uint32_t bad_magic_seen = 0u;
    uint32_t total_cb_calls = 0u;
    for (uint32_t r = 0u; r < 30u; r++) {
        detach_sentinel_t *s = (detach_sentinel_t *)calloc(1u, sizeof(*s));
        CHECK(s != NULL, "alloc detach sentinel");
        if (!s) break;
        s->magic = 0x5A1E5A1Eu;
        atomic_init(&s->active_in_cb, 0u);
        atomic_init(&s->max_concurrent, 0u);
        atomic_init(&s->bad_magic, 0u);
        atomic_init(&s->total_calls, 0u);

        q4_thermal_guard_set_cdsp_cb(g, slow_sentinel_cb, s);
        struct timespec ts = { 0, 1000000L }; /* 1 ms */
        nanosleep(&ts, NULL);
        /* Detach MUST wait until any active callback completes before returning! */
        q4_thermal_guard_set_cdsp_cb(g, NULL, NULL);
        s->magic = 0xDEADBEEFu;
        const uint32_t act_after = atomic_load_explicit(&s->active_in_cb, memory_order_acquire);
        const uint32_t mc        = atomic_load_explicit(&s->max_concurrent, memory_order_acquire);
        const uint32_t bm        = atomic_load_explicit(&s->bad_magic, memory_order_acquire);
        const uint32_t tc        = atomic_load_explicit(&s->total_calls, memory_order_acquire);
        if (mc > max_conc_seen) max_conc_seen = mc;
        bad_magic_seen += bm + act_after;
        total_cb_calls += tc;
        free(s);
    }

    atomic_store_explicit(&stop, true, memory_order_release);
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
    }
    CHECK(max_conc_seen <= 1u && bad_magic_seen == 0u && total_cb_calls > 0u,
          "#364-1: concurrent plan_cdsp/detach strictly serialized (max_conc<=1, 0 post-detach UAF)");

    q4_thermal_guard_destroy(g);
}

/* =========================================================================
 * 5. Issue #364-2: dsp/q4_dcvs.h set_hmx_corner-Only Release & Honest Telemetry
 * ========================================================================= */
typedef struct dcvs_mock2 {
    uint32_t dcvs_active_calls;
    uint32_t hmx_clk_calls;
    int      last_hmx_clk_turbo;
    uint32_t hmx_corner_calls;
    q4_dcvs_profile_t last_hmx_prof;
} dcvs_mock2_t;

static int32_t d2_dcvs_active(void *c, uint32_t sf, int wl) {
    (void)sf; (void)wl;
    ((dcvs_mock2_t *)c)->dcvs_active_calls++;
    return 0;
}
static int32_t d2_dcvs_release(void *c) { (void)c; return 0; }
static int32_t d2_hmx_clock(void *c, int turbo) {
    dcvs_mock2_t *m = (dcvs_mock2_t *)c;
    m->hmx_clk_calls++;
    m->last_hmx_clk_turbo = turbo;
    return 0;
}
static int32_t d2_hmx_corner(void *c, const q4_dcvs_profile_t *p) {
    dcvs_mock2_t *m = (dcvs_mock2_t *)c;
    m->hmx_corner_calls++;
    if (p) m->last_hmx_prof = *p;
    return 0;
}

static void test_issue364_2_dcvs_hmx_corner_release_and_telemetry(void) {
    /* 5a. set_hmx_corner-only ops (set_hmx_clock == NULL): deep sleep MUST release HMX clock */
    dcvs_mock2_t mk;
    memset(&mk, 0, sizeof(mk));
    q4_dcvs_ops_t ops;
    memset(&ops, 0, sizeof(ops));
    ops.set_dcvs_active  = d2_dcvs_active;
    ops.set_dcvs_release = d2_dcvs_release;
    ops.set_hmx_corner   = d2_hmx_corner; /* set_hmx_clock intentionally NULL */

    q4_dcvs_mgr_t mgr;
    CHECK(q4_dcvs_init(&mgr, &ops, &mk, 0u, 2000u, 1000ULL) == 0,
          "#364-2: init with set_hmx_corner-only ops");
    CHECK(q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_DECODE_BW_OPT, 2000ULL) == 0 &&
          mk.hmx_corner_calls == 1u &&
          mgr.hmx_corner == Q4_DCVS_CORNER_NOM &&
          mgr.bus_corner == Q4_DCVS_CORNER_MAX &&
          mgr.core_corner == Q4_DCVS_CORNER_MAX &&
          mgr.dcvs_corner == Q4_DCVS_CORNER_MAX,
          "#364-2: set_dcvs_active fallback keeps bus/core/dcvs corners honestly at MAX while set_hmx_corner sets NOM");

    CHECK(q4_dcvs_enter_deep_sleep(&mgr, 3000ULL, 1) == 0 &&
          mk.hmx_corner_calls == 2u &&
          mk.last_hmx_prof.power_mode == Q4_POWER_MODE_DEEP_SLEEP &&
          mk.last_hmx_prof.hmx_corner == Q4_DCVS_CORNER_DISABLE &&
          mk.last_hmx_prof.hmx_pick_default == 1u &&
          mgr.hmx_clock_voted == 0u &&
          q4_dcvs_vote_balance(&mgr) == 0u,
          "#364-2: deep sleep calls set_hmx_corner(DISABLE/pick_default=1) when set_hmx_clock is NULL");
    q4_dcvs_shutdown(&mgr);

    /* 5b. Legacy k_q4_dcvs_hap_ops pattern (set_dcvs_profile=NULL, set_hmx_corner=NULL):
     * T1/T2 keep honest MAX telemetry on bus/core/hmx; T3 drops hmx_corner to DISABLE (set_hmx_clock(0)) */
    memset(&mk, 0, sizeof(mk));
    memset(&ops, 0, sizeof(ops));
    ops.set_dcvs_active  = d2_dcvs_active;
    ops.set_dcvs_release = d2_dcvs_release;
    ops.set_hmx_clock    = d2_hmx_clock;

    CHECK(q4_dcvs_init(&mgr, &ops, &mk, 0u, 2000u, 1000ULL) == 0,
          "#364-2: init with legacy HAP ops");
    CHECK(q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_THERMAL_T2, 2000ULL) == 0 &&
          mgr.bus_corner == Q4_DCVS_CORNER_MAX &&
          mgr.core_corner == Q4_DCVS_CORNER_MAX &&
          mgr.dcvs_corner == Q4_DCVS_CORNER_MAX &&
          mgr.hmx_corner == Q4_DCVS_CORNER_MAX &&
          mk.last_hmx_clk_turbo == 1,
          "#364-2: legacy HAP ops T2 reports honest MAX corners (never fake NOM_PLUS/NOM)");
    CHECK(q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_THERMAL_T3, 3000ULL) == 0 &&
          mgr.bus_corner == Q4_DCVS_CORNER_MAX &&
          mgr.core_corner == Q4_DCVS_CORNER_MAX &&
          mgr.dcvs_corner == Q4_DCVS_CORNER_MAX &&
          mgr.hmx_corner == Q4_DCVS_CORNER_DISABLE &&
          mk.last_hmx_clk_turbo == 0,
          "#364-2: legacy HAP ops T3 reports honest MAX bus/core and DISABLE HMX (pick_default)");
    q4_dcvs_shutdown(&mgr);
}

/* =========================================================================
 * 6. Issue #364-3: include/q4_smmu_align.h Overflow Hardening
 * ========================================================================= */
static void test_issue364_3_smmu_align_overflows(void) {
    /* 6a. 2 MiB rounding overflow falls back to exact 4 KiB alignment (never unaligned raw_bytes) */
    const uint64_t near_max_4k_ok = UINT64_MAX - 8192ULL; /* 0xFFFFFFFFFFFFDFFF */
    const uint64_t res_4k = q4_smmu_align_slab_size(near_max_4k_ok, 0ULL, true);
    CHECK(res_4k == 0xFFFFFFFFFFFFE000ULL && (res_4k & (Q4_SMMU_PAGE_4K - 1ULL)) == 0ULL,
          "#364-3: 2 MiB overflow falls back cleanly to exact 4 KiB alignment");

    /* 6b. 4 KiB rounding overflow fails closed to 0 */
    CHECK(q4_smmu_align_slab_size(UINT64_MAX - 100ULL, 0ULL, true) == 0ULL &&
          q4_smmu_align_slab_size(UINT64_MAX, 0ULL, false) == 0ULL,
          "#364-3: 4 KiB uint64 overflow returns 0 fail-closed");

    /* 6c. q4_smmu_plan_t1_order saturates base_sum (no uint64 wrap granting fake extra_budget) */
    q4_smmu_slab_plan_item_t items[2];
    memset(items, 0, sizeof(items));
    items[0].slab_tag  = 1u;
    items[0].raw_bytes = UINT64_MAX - (2ULL << 20);  /* 2 MiB below UINT64_MAX */
    items[1].slab_tag  = 2u;
    items[1].raw_bytes = (4ULL << 20) + 4096ULL;     /* sum exceeds UINT64_MAX by 2 MiB + 4 KiB */
    /* Without saturation, base_sum would wrap to ~2 MiB < t1_cap (4 GiB) and falsely promote! */
    const uint64_t tot_capped = q4_smmu_plan_t1_order(items, 2u, 1ULL << 32, true);
    CHECK(tot_capped == UINT64_MAX, "#364-3: saturating base_sum returns UINT64_MAX without wrap");
    bool item2_unpromoted = false;
    for (size_t i = 0u; i < 2u; i++) {
        if (items[i].slab_tag == 2u && items[i].alloc_bytes == ((4ULL << 20) + 4096ULL)) {
            item2_unpromoted = true;
        }
    }
    CHECK(item2_unpromoted, "#364-3: saturated base_sum grants 0 extra_budget (no bogus 2 MiB promotion)");

    /* Unbounded t1_cap_bytes == 0 with saturating sum also never wraps total_alloc */
    memset(items, 0, sizeof(items));
    items[0].slab_tag  = 1u;
    items[0].raw_bytes = (UINT64_MAX / 2ULL) + (8ULL << 20);
    items[1].slab_tag  = 2u;
    items[1].raw_bytes = (UINT64_MAX / 2ULL) + (8ULL << 20);
    CHECK(q4_smmu_plan_t1_order(items, 2u, 0ULL, true) == UINT64_MAX,
          "#364-3: unbounded plan_t1_order saturates cleanly without uint64 wrap");

    /* 6d. q4_gdn_state_staggered_head_stride checked bounds (both LP64 and ILP32) */
    CHECK(q4_gdn_state_staggered_head_stride(128u, 4u, 2u) == 65792u,
          "#364-3: normal GDN S head stride preserved");
    CHECK(q4_gdn_state_staggered_head_stride(UINT32_MAX, 4u, 0u) == 0u,
          "#364-3: dim_sq * elem_bytes overflow returns 0");
    CHECK(q4_gdn_state_staggered_head_stride(1u << 24, 1u << 20, 0u) == 0u,
          "#364-3: large head_dim * elem_bytes overflow returns 0");
}

/* =========================================================================
 * 7. Issue #364-4: include/q4_mem_advise.h Error Classification & Parser
 * ========================================================================= */
static void test_issue364_4_mem_advise_parser_and_errors(void) {
    uint64_t av = 0ULL, tot = 0ULL;

    /* Reject cross-line sscanf overrun! */
    CHECK(!q4_mem_parse_meminfo_text("MemAvailable:\n12345 kB\n", &av, &tot) && av == 0ULL,
          "#364-4: rejects MemAvailable cross-line overrun");
    CHECK(!q4_mem_parse_meminfo_text("MemAvailable:   \t \n99999 kB\n", &av, &tot) && av == 0ULL,
          "#364-4: rejects whitespace-only MemAvailable crossing newline");
    /* Reject negative & trailing glued garbage */
    CHECK(!q4_mem_parse_meminfo_text("MemAvailable: -100 kB\n", &av, &tot),
          "#364-4: rejects negative MemAvailable");
    CHECK(!q4_mem_parse_meminfo_text("MemAvailable: 1024abc\n", &av, &tot),
          "#364-4: rejects non-numeric suffix glued to MemAvailable");
    /* Reject kb * 1024ULL uint64 overflow (2^54 = 18014398509481984) */
    CHECK(!q4_mem_parse_meminfo_text("MemAvailable: 18014398509481984 kB\n", &av, &tot) && av == 0ULL,
          "#364-4: rejects kb * 1024 uint64 overflow");
    /* Accept exact max_kb = UINT64_MAX / 1024 = 18014398509481983 */
    CHECK(q4_mem_parse_meminfo_text("MemAvailable: 18014398509481983 kB\nMemTotal: 1024 kB\r\n", &av, &tot) &&
          av == 0xFFFFFFFFFFFFFC00ULL && tot == 1048576ULL,
          "#364-4: accepts exact max_kb and CRLF MemTotal");

#if defined(__linux__) || defined(__ANDROID__)
    CHECK(q4_madv_classify_errno(EINVAL) == Q4_MADV_UNSUPPORTED &&
          q4_madv_classify_errno(ENOSYS) == Q4_MADV_UNSUPPORTED &&
          q4_madv_classify_errno(ENOMEM) == Q4_MADV_SKIPPED_MEM &&
          q4_madv_classify_errno(EFAULT) == Q4_MADV_ERR_SYSCALL &&
          q4_madv_classify_errno(EPERM)  == Q4_MADV_ERR_SYSCALL,
          "#364-4: errno classification maps EINVAL/ENOSYS, ENOMEM, and unexpected errors distinctly");

    /* Live kernel madvise(unmapped_page, 4096, MADV_COLD) returns ENOMEM -> Q4_MADV_SKIPPED_MEM (NOT OK!) */
    long ps = sysconf(_SC_PAGESIZE);
    size_t pg = (ps > 0L) ? (size_t)ps : 4096u;
    void *tmp = mmap(NULL, pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(tmp != MAP_FAILED, "#364-4: mmap scratch page");
    if (tmp != MAP_FAILED) {
        CHECK(munmap(tmp, pg) == 0, "#364-4: munmap scratch page");
        q4_madv_rc_t urc = q4_madvise_demote_idle(tmp, pg, false, false);
        CHECK(urc == Q4_MADV_SKIPPED_MEM || urc == Q4_MADV_UNSUPPORTED || urc == Q4_MADV_ERR_SYSCALL,
              "#364-4: madvise on unmapped range never masks error as Q4_MADV_OK");
        CHECK(urc != Q4_MADV_OK, "#364-4: unmapped madvise strictly != Q4_MADV_OK");
    }

    /* Live kernel madvise(PROT_NONE, pg, MADV_POPULATE_READ) returns EFAULT -> Q4_MADV_ERR_SYSCALL (not OK!) */
    void *pnone = mmap(NULL, pg, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(pnone != MAP_FAILED, "#364-4: mmap PROT_NONE page");
    if (pnone != MAP_FAILED) {
        q4_madv_rc_t prc = q4_madvise_populate_read_guarded(pnone, pg, 1ULL, false);
        /* On Linux 5.14+, MADV_POPULATE_READ on PROT_NONE returns EFAULT -> Q4_MADV_ERR_SYSCALL;
         * on older kernels lacking MADV_POPULATE_READ, fallback MADV_WILLNEED may succeed or EFAULT. */
        CHECK(prc == Q4_MADV_ERR_SYSCALL || prc == Q4_MADV_SKIPPED_MEM ||
              prc == Q4_MADV_UNSUPPORTED || prc == Q4_MADV_OK,
              "#364-4: PROT_NONE populate_read returns valid enum");
        (void)munmap(pnone, pg);
    }
#endif
}

/* =========================================================================
 * 8. Issue #403: Immutable Build-Mode Marker Check
 * ========================================================================= */
static void test_issue403_build_mode_marker(void) {
    const char *m = q4_test_engine_build_mode_marker();
    CHECK(m != NULL && strcmp(m, "HARMONY_ENGINE_BUILD_MODE=cpu_ref") == 0,
          "#403: CPU-ref build embeds exact HARMONY_ENGINE_BUILD_MODE=cpu_ref marker");
}

int main(void) {
    test_issue406_register_slab_and_preinit_quarantine();
    test_issue411_dma40_wb_completion_correlation();
    test_issue412_dma40_wb_dsp_unmap_rollback();
    test_issue364_1_thermal_cdsp_cb_serialization_and_retry();
    test_issue364_2_dcvs_hmx_corner_release_and_telemetry();
    test_issue364_3_smmu_align_overflows();
    test_issue364_4_mem_advise_parser_and_errors();
    test_issue403_build_mode_marker();
    printf("test_v422_e2_fastrpc summary: passed=%d failed=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
