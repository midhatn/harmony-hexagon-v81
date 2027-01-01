/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_v42_8gb_ufs_hopt.c - Host C11 unit, concurrency & E2E verification suite
 *                           for v4.2 8 GB UFS Streaming & H-OPT SOTA breakthroughs:
 *   1. HKV#45: Thread-local page/4KiB-aligned mmap O_DIRECT bounce pool + live
 *      q4_8gb_exec_preadv_runs() & q4_kv_streamer integration (16T concurrency)
 *   2. llama.cpp#34660 Item #6 + MobiInfer#560: 40 KiB zero-I/O prefill harvest,
 *      rank-tiered 6/3/1/0 clock_ref, blk.39 outlier pin & RAM tail preservation
 *   3. MobiInfer#776/#721/#777: Two-pass per-layer eviction floor, KV-over-MoE
 *      pressure ladder & monotonic urgent demand zero-cooldown bypass
 *   4. H-OPT (arXiv:2612.35846) + llama.cpp#36131 + llama.cpp#35503:
 *      Full B=8 draft / K_v=2..5 verify split, finite-horizon tau tiered eviction,
 *      overrun-guarded prefetch, tau=1.5 calibrated lattice tree & lossless T>0
 *      tree rejection sampling (100k Monte Carlo TV-distance proof + E2E parity)
 */
#define _GNU_SOURCE
#include "q4_8gb_hopt_sota.h"
#include "q4_8gb_stream.h"
#include "q4_adaptive_spec.h"
#include "q4_kv_streamer.h"
#include "q4_moe_lookahead.h"
#include "q4_perf_state.h"
#include "q4_runtime.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                                \
    if (cond) {                                                              \
        g_pass++;                                                            \
    } else {                                                                 \
        g_fail++;                                                            \
        fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
    }                                                                        \
} while (0)

/* =========================================================================
 * Pillar 1: HKV#45 Thread-Local Page/4KiB-Aligned mmap O_DIRECT Bounce Pool
 * ========================================================================= */
typedef struct tls_worker_arg {
    uint32_t tid;
    bool     ok;
    uint8_t *seen_ptr;
} tls_worker_arg_t;

static void *tls_pool_worker(void *arg) {
    tls_worker_arg_t *w = (tls_worker_arg_t *)arg;
    w->ok = true;
    size_t cap0 = 0u;
    bool   eph0 = false;
    uint8_t *p0 = q4_odirect_tls_acquire(64u * 1024u, &cap0, &eph0);
    if (!p0 || eph0 || cap0 < Q4_ODIRECT_TLS_INIT_BYTES ||
        (((uintptr_t)p0) & (Q4_ODIRECT_TLS_MIN_ALIGN - 1u)) != 0u) {
        w->ok = false;
        return NULL;
    }
    w->seen_ptr = p0;

    for (uint32_t iter = 0u; iter < 128u; iter++) {
        size_t req = ((iter % 4u) == 0u) ? (512u * 1024u) : (128u * 1024u);
        size_t cap = 0u;
        bool   eph = false;
        uint8_t *p = q4_odirect_tls_acquire(req, &cap, &eph);
        if (!p || eph || cap < req || (((uintptr_t)p) & (Q4_ODIRECT_TLS_MIN_ALIGN - 1u)) != 0u) {
            w->ok = false;
            break;
        }
        uint8_t pat = (uint8_t)((w->tid * 37u + iter) & 0xFFu);
        p[0] = pat;
        p[req - 1u] = (uint8_t)(pat ^ 0x5Au);
        if (p[0] != pat || p[req - 1u] != (uint8_t)(pat ^ 0x5Au)) {
            w->ok = false;
            break;
        }
        q4_odirect_tls_release(p, cap, eph);
        if (iter == 64u) {
            (void)q4_odirect_tls_trim();
        }
    }
    /* Deliberately exit WITHOUT calling destroy_current: pthread_key destructor must unmap! */
    return NULL;
}

static void test_pillar1_hkv45_tls_mmap_pool(void) {
    printf("[test] Pillar 1 (HKV#45): TLS page-aligned mmap O_DIRECT pool, 16T concurrency & live I/O...\n");

    q4_odirect_tls_destroy_current();
    q4_odirect_tls_reset_stats();

    /* 1. Initial acquire, alignment, grow to cap, hits, trim, oversized ephemeral */
    size_t cap = 0u;
    bool   eph = false;
    uint8_t *b0 = q4_odirect_tls_acquire(8192u, &cap, &eph);
    CHECK(b0 != NULL && !eph && cap >= Q4_ODIRECT_TLS_INIT_BYTES &&
          (((uintptr_t)b0) & (Q4_ODIRECT_TLS_MIN_ALIGN - 1u)) == 0u,
          "HKV#45 initial TLS acquire returns >=256 KiB page/4KiB-aligned persistent mmap");

    bool same_ptr = true;
    for (int i = 0; i < 500; i++) {
        size_t c2 = 0u;
        bool   e2 = false;
        uint8_t *b2 = q4_odirect_tls_acquire(64u * 1024u, &c2, &e2);
        if (b2 != b0 || e2 || c2 != cap) same_ptr = false;
        q4_odirect_tls_release(b2, c2, e2);
    }
    q4_odirect_tls_stats_t st;
    q4_odirect_tls_get_stats(&st);
    CHECK(same_ptr && st.pool_hits == 500ULL && st.pool_misses_mmap == 1ULL && st.pool_grows == 0ULL,
          "HKV#45 500 repeated acquires hit TLS pool with 0 extra mmaps");

    /* Grow from 256 KiB -> 2 MiB -> 4 MiB cap */
    uint8_t *bg = q4_odirect_tls_acquire(2u * 1024u * 1024u, &cap, &eph);
    CHECK(bg != NULL && !eph && cap >= 2u * 1024u * 1024u && cap <= Q4_ODIRECT_TLS_MAX_BYTES,
          "HKV#45 pool grows cleanly to 2 MiB within 4 MiB cap");
    uint8_t *bg4 = q4_odirect_tls_acquire(Q4_ODIRECT_TLS_MAX_BYTES, &cap, &eph);
    CHECK(bg4 != NULL && !eph && cap == Q4_ODIRECT_TLS_MAX_BYTES,
          "HKV#45 pool grows cleanly to exact 4 MiB cap");

    /* MADV_DONTNEED trim preserves VA mapping and write/read integrity */
    uint64_t trimmed = q4_odirect_tls_trim();
    CHECK(trimmed == Q4_ODIRECT_TLS_MAX_BYTES, "HKV#45 trim advises MADV_DONTNEED on full 4 MiB slab");
    bg4[0] = 0xABu;
    bg4[4096] = 0xCDu;
    CHECK(bg4[0] == 0xABu && bg4[4096] == 0xCDu, "HKV#45 post-trim pages fault back cleanly");

    /* Oversized request (> 4 MiB) uses ephemeral mmap and releases cleanly */
    size_t ocap = 0u;
    bool   oeph = false;
    uint8_t *bo = q4_odirect_tls_acquire(6u * 1024u * 1024u, &ocap, &oeph);
    CHECK(bo != NULL && oeph && ocap >= 6u * 1024u * 1024u &&
          (((uintptr_t)bo) & (Q4_ODIRECT_TLS_MIN_ALIGN - 1u)) == 0u,
          "HKV#45 oversized (>4 MiB) request uses ephemeral aligned mmap");
    q4_odirect_tls_release(bo, ocap, oeph);

    q4_odirect_tls_destroy_current();
    /* [P1-2] Idempotent double-destroy safety */
    q4_odirect_tls_destroy_current();
    q4_odirect_tls_get_stats(&st);
    CHECK(st.active_threads == 0ULL && st.mapped_bytes_current == 0ULL &&
          st.pool_oversized_calls == 1ULL && st.pool_trims == 1ULL,
          "HKV#45 destroy_current is idempotent and unmaps cleanly (active=0, mapped=0)");

    /* 2. 16-thread concurrent pool stress + automatic pthread_key_t destructor cleanup */
    pthread_t th[16];
    tls_worker_arg_t wa[16];
    memset(wa, 0, sizeof(wa));
    for (uint32_t t = 0u; t < 16u; t++) {
        wa[t].tid = t;
        CHECK(pthread_create(&th[t], NULL, tls_pool_worker, &wa[t]) == 0,
              "HKV#45 spawn 16 concurrent worker threads");
    }
    bool all_ok = true;
    for (uint32_t t = 0u; t < 16u; t++) {
        (void)pthread_join(th[t], NULL);
        if (!wa[t].ok) all_ok = false;
    }
    q4_odirect_tls_get_stats(&st);
    CHECK(all_ok && st.active_threads == 0ULL && st.mapped_bytes_current == 0ULL &&
          st.pool_hits >= 16ULL * 120ULL,
          "HKV#45 16T concurrent stress passes with 0 leaks after pthread_key_t teardown");

    /* 3. Live q4_8gb_exec_preadv_runs() DMA-BUF bounce path exercises TLS pool cleanly */
    const char *tmpd = getenv("TMPDIR");
    if (!tmpd || !tmpd[0]) tmpd = "/tmp";
    char tmpl[256];
    snprintf(tmpl, sizeof(tmpl), "%s/q4_test_hkv45_XXXXXX", tmpd);
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "HKV#45 create temp file for live preadv bounce test");
    if (fd >= 0) {
        (void)unlink(tmpl);
        const size_t fsz = 32u * 4096u;
        uint8_t *ref = (uint8_t *)malloc(fsz);
        uint8_t *dst0 = (uint8_t *)calloc(1u, 8192u);
        uint8_t *dst1 = (uint8_t *)calloc(1u, 8192u);
        CHECK(ref && dst0 && dst1, "HKV#45 alloc test buffers");
        if (ref && dst0 && dst1) {
            for (size_t i = 0u; i < fsz; i++) ref[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
            ssize_t wr = pwrite(fd, ref, fsz, 0);
            CHECK(wr == (ssize_t)fsz, "HKV#45 write 128 KiB reference file");

            q4_8gb_io_req_t reqs[2];
            memset(reqs, 0, sizeof(reqs));
            reqs[0].file_offset = 4096u;
            reqs[0].byte_len    = 8192u;
            reqs[0].dst_ptr     = dst0;
            reqs[0].is_dmabuf   = true; /* Forces NG-ODIR-DMABUF bounce path! */
            reqs[1].file_offset = 12288u;
            reqs[1].byte_len    = 8192u;
            reqs[1].dst_ptr     = dst1;
            reqs[1].is_dmabuf   = true;

            uint32_t order[2] = { 0u, 1u };
            q4_8gb_preadv_run_t runs[2];
            int n_runs = q4_8gb_plan_preadv_runs(reqs, 2u, 0u, true, order, runs, 2u);
            CHECK(n_runs == 1 && runs[0].any_dmabuf && runs[0].total_bytes == 16384u,
                  "HKV#45 contiguous DMA-BUF requests merge into 1 bounce run");

            q4_odirect_tls_reset_stats();
            bool io_ok = true;
            for (int r = 0; r < 16; r++) {
                memset(dst0, 0, 8192u);
                memset(dst1, 0, 8192u);
                q4_8gb_preadv_stats_t pst;
                if (q4_8gb_exec_preadv_runs(fd, true, reqs, 2u, order, runs, (uint32_t)n_runs, &pst) != 0 ||
                    pst.efault_bounces != 1u ||
                    memcmp(dst0, ref + 4096u, 8192u) != 0 ||
                    memcmp(dst1, ref + 12288u, 8192u) != 0) {
                    io_ok = false;
                    break;
                }
            }
            q4_odirect_tls_get_stats(&st);
            CHECK(io_ok && st.pool_hits >= 15ULL && st.pool_misses_mmap <= 1ULL,
                  "HKV#45 live q4_8gb_exec_preadv_runs reuses TLS mmap pool (15+ hits, <=1 mmap)");

            /* [P1-1] Regression: oversized (>4 MiB) ephemeral bounce followed by failing run
             * MUST clear *io_bounce immediately after release (zero double-munmap / UAF)! */
            {
                const size_t big_sz = 5u * 1024u * 1024u;
                uint8_t *big_dst = (uint8_t *)calloc(1u, big_sz);
                if (big_dst) {
                    q4_8gb_io_req_t bad_reqs[2];
                    memset(bad_reqs, 0, sizeof(bad_reqs));
                    bad_reqs[0].file_offset = 0u;
                    bad_reqs[0].byte_len    = (uint32_t)big_sz; /* > 4 MiB ephemeral cap, fails EOF */
                    bad_reqs[0].dst_ptr     = big_dst;
                    bad_reqs[0].is_dmabuf   = true;
                    bad_reqs[1].file_offset = (uint64_t)big_sz + 4096u;
                    bad_reqs[1].byte_len    = 8u * 1024u * 1024u; /* larger grow -> releases prior */
                    bad_reqs[1].dst_ptr     = big_dst;
                    bad_reqs[1].is_dmabuf   = true;
                    uint32_t bord[2] = { 0u, 1u };
                    q4_8gb_preadv_run_t bruns[2];
                    memset(bruns, 0, sizeof(bruns));
                    bruns[0].first_sorted = 0u; bruns[0].count = 1u;
                    bruns[0].file_offset  = 0u; bruns[0].total_bytes = (uint32_t)big_sz;
                    bruns[0].any_dmabuf   = true;
                    bruns[1].first_sorted = 1u; bruns[1].count = 1u;
                    bruns[1].file_offset  = (uint64_t)big_sz + 4096u;
                    bruns[1].total_bytes  = 8u * 1024u * 1024u;
                    bruns[1].any_dmabuf   = true;
                    int brc = q4_8gb_exec_preadv_runs(fd, true, bad_reqs, 2u, bord, bruns, 2u, NULL);
                    CHECK(brc < 0, "[P1-1] oversized ephemeral bounce error path cleans up with 0 double-munmap");
                    free(big_dst);
                }
            }
            q4_odirect_tls_destroy_current();
        }
        free(ref);
        free(dst0);
        free(dst1);
        close(fd);
    }

    /* 4. Live q4_kv_streamer mmap bounce round-trip + trim */
    q4_kv_streamer_config_t kcfg;
    q4_kv_streamer_config_default(&kcfg);
    kcfg.max_ctx        = 64u;
    kcfg.n_qsa_layers   = 2u;
    kcfg.n_workers      = 2u;
    kcfg.use_o_direct   = false; /* portable on tmpfs */
    q4_kv_streamer_t *ks = q4_kv_streamer_create(&kcfg);
    CHECK(ks != NULL, "HKV#45 q4_kv_streamer creates cleanly with mmap bounce slabs");
    if (ks) {
        const uint32_t tok_b = q4_kv_bytes_per_tok_layer(kcfg.kv_format);
        const size_t blk_b   = 8u * (size_t)tok_b;
        uint8_t *blk = (uint8_t *)malloc(blk_b);
        if (blk) {
            for (size_t i = 0u; i < blk_b; i++) blk[i] = (uint8_t)((i * 29u + 3u) & 0xFFu);
            CHECK(q4_kv_streamer_write_block(ks, 0u, 0u, blk, 8u) == 0,
                  "HKV#45 q4_kv_streamer_write_block via mmap write_bounce succeeds");
            uint32_t r4_ids[2] = { 0u, 1u };
            CHECK(q4_kv_streamer_prefetch_async(ks, 0u, r4_ids, 2u) == 0,
                  "HKV#45 q4_kv_streamer_prefetch_async via mmap worker_bounce succeeds");
            const uint8_t *out_b = NULL;
            size_t out_len = 0u;
            uint32_t ng = 0u, nu = 0u;
            CHECK(q4_kv_streamer_await_slot(ks, 0u, &out_b, &out_len, &ng, &nu) == 0 &&
                  out_b != NULL && out_len == blk_b && memcmp(out_b, blk, blk_b) == 0,
                  "HKV#45 q4_kv_streamer await returns bit-exact gathered KV data");
            (void)q4_kv_streamer_trim(ks, true);
            free(blk);
        }
        q4_kv_streamer_destroy(ks);
    }
}

/* =========================================================================
 * Pillar 2: llama.cpp#34660 Item #6 + MobiInfer#560 Zero-I/O Prefill Harvest
 * ========================================================================= */
typedef struct harvest_cb_ctx {
    uint32_t calls;
    uint32_t ring_copies;
    uint32_t tail_preserves;
    uint32_t outlier_pins;
    uint64_t bytes_copied;
} harvest_cb_ctx_t;

static int test_harvest_ram_copy_cb(void *user,
                                    uint32_t layer_id,
                                    uint16_t expert_id,
                                    uint8_t src_location,
                                    uint8_t clock_ref,
                                    bool pin_outlier,
                                    uint64_t *out_bytes_copied) {
    (void)layer_id;
    (void)expert_id;
    (void)clock_ref;
    harvest_cb_ctx_t *c = (harvest_cb_ctx_t *)user;
    c->calls++;
    if (pin_outlier) c->outlier_pins++;
    if (src_location == Q4_HARVEST_SRC_IN_RING) {
        c->ring_copies++;
        *out_bytes_copied = 65536ULL;
        c->bytes_copied  += 65536ULL;
    } else if (src_location == Q4_HARVEST_SRC_IN_T2_TAIL) {
        c->tail_preserves++;
        *out_bytes_copied = 65536ULL;
        c->bytes_copied  += 65536ULL;
    } else {
        *out_bytes_copied = 0ULL;
    }
    return 0;
}

static void test_pillar2_zero_io_prefill_harvest(void) {
    printf("[test] Pillar 2 (#34660 Item #6 + MobiInfer#560): 40 KiB zero-I/O harvest & blk.39 pin...\n");

    q4_prefill_harvest_t h;
    CHECK(sizeof(h.counts) == 40960u && Q4_HARVEST_HIST_BYTES == 40960u,
          "#34660 histogram footprint is exact 40 KiB (40 x 256 x uint32_t)");

    q4_prefill_harvest_init(&h, 40u, 256u);
    CHECK(h.outlier_layer_mask == (1ULL << 39),
          "#34660 defaults outlier_layer_mask to blk.39 (layer 39)");

    /* Verify exact rank-tiered 6/3/1/0 clock_ref progression */
    CHECK(q4_prefill_harvest_clock_ref_for_rank(0u, 16u, false)  == 6u &&
          q4_prefill_harvest_clock_ref_for_rank(3u, 16u, false)  == 6u &&
          q4_prefill_harvest_clock_ref_for_rank(4u, 16u, false)  == 3u &&
          q4_prefill_harvest_clock_ref_for_rank(7u, 16u, false)  == 3u &&
          q4_prefill_harvest_clock_ref_for_rank(8u, 16u, false)  == 1u &&
          q4_prefill_harvest_clock_ref_for_rank(11u, 16u, false) == 1u &&
          q4_prefill_harvest_clock_ref_for_rank(12u, 16u, false) == 0u &&
          q4_prefill_harvest_clock_ref_for_rank(15u, 16u, false) == 0u,
          "#34660 rank-tiered clock_ref strictly assigns 6/3/1/0 quartiles");
    CHECK(q4_prefill_harvest_clock_ref_for_rank(6u, 16u, true) == 6u,
          "#34660 blk.39 outlier elevates top 50% to clock_ref=6");

    /* Populate Zipf prefill routing counts on layer 10 (normal) and layer 39 (blk.39 outlier) */
    uint32_t zipf[256];
    memset(zipf, 0, sizeof(zipf));
    for (uint32_t e = 0u; e < 32u; e++) {
        zipf[e] = 1000u / (e + 1u);
    }
    q4_prefill_harvest_record_layer(&h, 10u, zipf, 256u);
    q4_prefill_harvest_record_layer(&h, 39u, zipf, 256u);

    uint8_t in_cache[256], in_ring[256], in_t2_tail[256];
    memset(in_cache, 0, sizeof(in_cache));
    memset(in_ring, 0, sizeof(in_ring));
    memset(in_t2_tail, 0, sizeof(in_t2_tail));
    /* Top 0..3 already in cache, 4..7 in prefill ring, 8..11 in T2 tail, 12..15 NOT in RAM */
    for (uint32_t e = 0u;  e < 4u;  e++) in_cache[e]   = 1u;
    for (uint32_t e = 4u;  e < 8u;  e++) in_ring[e]    = 1u;
    for (uint32_t e = 8u;  e < 12u; e++) in_t2_tail[e] = 1u;

    q4_harvest_plan_t p10, p39;
    CHECK(q4_prefill_harvest_plan_layer(&h, 10u, 16u, in_cache, in_ring, in_t2_tail, &p10) == 0 &&
          p10.ufs_bytes_required == 0ULL &&
          p10.n_promote_in_place == 4u &&
          p10.n_copy_from_ring == 4u &&
          p10.n_preserve_tail == 4u &&
          p10.n_skipped_not_in_ram == 4u &&
          p10.n_outlier_pinned == 0u,
          "#34660 + #560 layer 10 harvest splits cache/ring/T2-tail/skip with exact 0 B UFS");

    CHECK(q4_prefill_harvest_plan_layer(&h, 39u, 16u, in_cache, in_ring, in_t2_tail, &p39) == 0 &&
          p39.ufs_bytes_required == 0ULL &&
          p39.n_outlier_pinned == 8u &&
          p39.entries[0].clock_ref == 6u && p39.entries[0].is_outlier_pin == 1u,
          "#34660 blk.39 outlier harvest pins top-50% DRAM-resident experts with 0 B UFS");

    harvest_cb_ctx_t cb;
    memset(&cb, 0, sizeof(cb));
    CHECK(q4_prefill_harvest_execute_zero_io(&h, &p10, test_harvest_ram_copy_cb, &cb) == 0 &&
          q4_prefill_harvest_execute_zero_io(&h, &p39, test_harvest_ram_copy_cb, &cb) == 0 &&
          h.stat_ufs_bytes_read == 0ULL &&
          h.stat_zero_io_promotions == 8ULL &&
          h.stat_ram_ring_copies == 8ULL &&
          h.stat_tail_hits_preserved == 8ULL &&
          h.stat_ufs_bytes_avoided == 16ULL * 65536ULL &&
          cb.outlier_pins == 8u,
          "#34660 + #560 zero-I/O execution promotes/copies 100% RAM-to-RAM with 0 B Flash read");

    /* Live q4_expert_cache_t integration: verify q4_ecache_harvest_prefill_ring_zero_io */
    const uint32_t nl = 2u, ne = 16u, n_tot = nl * ne;
    const uint32_t exp_sz = 4096u;
    const char *tmpd = getenv("TMPDIR");
    if (!tmpd || !tmpd[0]) tmpd = "/tmp";
    char tmpl[256];
    snprintf(tmpl, sizeof(tmpl), "%s/q4_test_harvest_XXXXXX", tmpd);
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "#34660 create mock expert file for live ecache harvest test");
    if (fd >= 0) {
        uint8_t *buf = (uint8_t *)calloc(n_tot, exp_sz);
        q4_expert_loc_t *locs = (q4_expert_loc_t *)calloc(n_tot, sizeof(*locs));
        uint8_t *t1_mem = (uint8_t *)calloc(8u, exp_sz);
        if (buf && locs && t1_mem) {
            for (uint32_t k = 0u; k < n_tot; k++) {
                memset(buf + (size_t)k * exp_sz, (int)((k + 1u) & 0xFFu), exp_sz);
                locs[k].file_offset  = (uint64_t)k * exp_sz;
                locs[k].byte_size    = exp_sz;
                locs[k].aligned_size = exp_sz;
            }
            ssize_t hwr = pwrite(fd, buf, (size_t)n_tot * exp_sz, 0);
            CHECK(hwr == (ssize_t)((size_t)n_tot * exp_sz), "#34660 write mock expert file");

            q4_rpc_chunk_desc_t t1_ck;
            memset(&t1_ck, 0, sizeof(t1_ck));
            t1_ck.dmabuf_fd  = -1;
            t1_ck.host_ptr   = t1_mem;
            t1_ck.size_bytes = 8u * exp_sz;

            q4_expert_cache_t *ec = q4_ecache_create(tmpl, nl, ne, locs, exp_sz, &t1_ck, 1u, 1, NULL);
            CHECK(ec != NULL, "#34660 live ecache created");
            if (ec) {
                /* Populate 4 experts on layer 1 (last layer = outlier!) */
                uint16_t eids[4] = { 0u, 1u, 2u, 3u };
                q4_expert_dispatch_entry_t de[4];
                if (q4_ecache_prepare_layer(ec, 1u, eids, 4u, de) == 0) {
                    (void)q4_ecache_wait_layer(ec, de, 4u);
                    q4_ecache_release_layer(ec, de, 4u);
                }
                q4_prefill_harvest_t lh;
                q4_prefill_harvest_init(&lh, nl, ne);
                uint32_t lcnt[16] = { 50, 40, 30, 20, 0 };
                q4_prefill_harvest_record_layer(&lh, 1u, lcnt, 16u);
                uint64_t ufs_r = 12345ULL;
                uint32_t prom = q4_ecache_harvest_prefill_ring_zero_io(ec, &lh, 4u, &ufs_r);
                CHECK(ufs_r == 0ULL && prom >= 1u,
                      "#34660 live q4_ecache_harvest_prefill_ring_zero_io promotes resident slots with 0 B UFS");
                q4_ecache_destroy(ec);
            }
        }
        free(t1_mem);
        free(locs);
        free(buf);
        close(fd);
        (void)unlink(tmpl);
    }
}

/* =========================================================================
 * Pillar 3: MobiInfer#776/#721/#777 Eviction Floor, KV-over-MoE & Cooldown
 * ========================================================================= */
static int test_p21_noop_unmap(void *u, uint32_t idx,
                               const q4_rpc_chunk_desc_t *d,
                               bool is_ext40, int32_t *out_rc) {
    (void)u; (void)idx; (void)d; (void)is_ext40;
    if (out_rc) *out_rc = 0;
    return 0;
}

static void test_pillar3_floor_ladder_urgent(void) {
    printf("[test] Pillar 3 (MobiInfer#776/#721/#777): Per-layer floor, KV-over-MoE & urgent bypass...\n");

    /* 1. #776 auto_pressure_floor clamping */
    CHECK(q4_evict_floor_compute_auto(200u, 40u, 2u, 8u) == 5u &&
          q4_evict_floor_compute_auto(40u,  40u, 2u, 8u) == 2u &&
          q4_evict_floor_compute_auto(400u, 40u, 2u, 8u) == 7u,
          "#776 auto_pressure_floor = clamp(max_resident/n_layers, base_chunks, chunks_per_layer-1)");

    /* 2. #776 Pass-1 protects per-layer floor + contiguous suffix + blk.39 tie protection */
    const uint32_t nl = 4u;
    uint32_t res[4]   = { 6u, 5u, 4u, 6u };
    uint32_t mfl[4]   = { 2u, 2u, 2u, 3u };
    uint64_t csz[4]   = { 16ULL << 20, 16ULL << 20, 16ULL << 20, 16ULL << 20 };
    uint32_t fin[4]   = { 0 };
    q4_evict_floor_plan_t fp;
    /* auto_floor = clamp(12 / 4, 1, 7) = 3; outlier layer 3 protected on ties! */
    CHECK(q4_evict_floor_plan(res, mfl, csz, nl, 8u, 1u, 12u, (1ULL << 3),
                              64ULL << 20, true, &fp, fin) == 0 &&
          fp.auto_pressure_floor == 3u &&
          fp.target_met &&
          fp.pass1_evictions == 4u &&
          fp.pass2_fallback_evictions == 0u &&
          fin[0] >= 3u && fin[1] >= 3u && fin[2] >= 3u && fin[3] >= 3u &&
          fp.steps[0].layer_id == 0u && fp.steps[0].chunk_idx == 5u,
          "#776 Pass-1 reclaims 64 MiB strictly above auto_floor=3, protecting outlier layer 3 on tie");

    /* Verify strict contiguous suffix eviction (chunk indices strictly descending per layer) */
    uint32_t sim_res[4] = { 6u, 5u, 4u, 6u };
    bool contig_ok = true;
    for (uint32_t s = 0u; s < fp.n_steps; s++) {
        uint32_t l = fp.steps[s].layer_id;
        if (sim_res[l] == 0u || fp.steps[s].chunk_idx != sim_res[l] - 1u) {
            contig_ok = false;
            break;
        }
        sim_res[l]--;
    }
    CHECK(contig_ok, "#776 every eviction removes exact highest chunk index [0..r-1] contiguously");

    /* 3. #776 Pass-2 deadlock fallback when target exceeds Pass-1 above-floor pool */
    q4_evict_floor_plan_t fp2;
    uint32_t fin2[4] = { 0 };
    CHECK(q4_evict_floor_plan(res, mfl, csz, nl, 8u, 1u, 12u, (1ULL << 3),
                              208ULL << 20, true, &fp2, fin2) == 0 &&
          fp2.target_met &&
          fp2.pass1_evictions == 9u &&
          fp2.pass2_fallback_evictions == 4u &&
          fin2[0] >= 1u && fin2[1] >= 1u && fin2[2] >= 1u && fin2[3] >= 1u,
          "#776 Pass-2 deadlock fallback relaxes down to base_chunks=1 cleanly when Pass-1 insufficient");

    /* 4. #721 Speculative-priority KV-over-MoE pressure ladder */
    q4_pressure_ladder_state_t ls;
    q4_pressure_ladder_init(&ls, true /* sticky_no_regrow */);

    /* Moderate target (200 MiB) satisfied by ephemeral (64 MiB) + MoE (256 MiB) -> KV SPARED! */
    q4_pressure_ladder_shrink_plan_t sp1;
    q4_pressure_ladder_plan_shrink(&ls, 200ULL << 20, 64ULL << 20, 256ULL << 20, 128ULL << 20, false, &sp1);
    CHECK(sp1.kv_spared && sp1.kv_target_bytes == 0ULL &&
          sp1.n_actions == 2u &&
          sp1.actions[0] == Q4_LADDER_TRIM_EPHEMERAL &&
          sp1.actions[1] == Q4_LADDER_SHRINK_MOE &&
          ls.stat_kv_spills_avoided == 1ULL,
          "#721 moderate pressure shrinks MoE first and completely spares active KV");

    /* Heavy target (400 MiB) spills KV ONLY after ephemeral + MoE exhausted */
    q4_pressure_ladder_shrink_plan_t sp2;
    q4_pressure_ladder_plan_shrink(&ls, 400ULL << 20, 64ULL << 20, 256ULL << 20, 128ULL << 20, false, &sp2);
    CHECK(!sp2.kv_spared && sp2.n_actions == 3u &&
          sp2.actions[1] == Q4_LADDER_SHRINK_MOE &&
          sp2.actions[2] == Q4_LADDER_SPILL_KV &&
          sp2.kv_target_bytes == (80ULL << 20),
          "#721 heavy pressure spills only residual 80 MiB KV after MoE shrink");

    /* Restore with sticky_no_regrow=true -> restores unpinned KV first while still blocking MoE churn! */
    q4_pressure_ladder_restore_plan_t rp1;
    q4_pressure_ladder_plan_restore(&ls, false, &rp1);
    CHECK(rp1.restore_kv_first && !rp1.allow_moe_regrow &&
          rp1.n_actions == 1u && rp1.actions[0] == Q4_LADDER_RESTORE_KV,
          "#721 restore unpins/restores KV first even when HyperOS sticky floor blocks MoE regrow");

    /* Restore with override -> KV BEFORE MoE regrowth order */
    q4_pressure_ladder_plan_shrink(&ls, 400ULL << 20, 64ULL << 20, 256ULL << 20, 128ULL << 20, false, &sp2);
    q4_pressure_ladder_restore_plan_t rp2;
    q4_pressure_ladder_plan_restore(&ls, true, &rp2);
    CHECK(rp2.n_actions == 2u &&
          rp2.actions[0] == Q4_LADDER_RESTORE_KV &&
          rp2.actions[1] == Q4_LADDER_REGROW_MOE,
          "#721 full restore strictly orders RESTORE_KV before REGROW_MOE");

    /* Session reset immediately restores resident KV without waiting for MoE cooldown */
    q4_pressure_ladder_plan_shrink(&ls, 400ULL << 20, 64ULL << 20, 256ULL << 20, 128ULL << 20, false, &sp2);
    CHECK(q4_pressure_ladder_on_session_reset(&ls) && !ls.kv_unpinned &&
          ls.stat_reset_immediate_kv_restores == 1ULL,
          "#721 session reset immediately restores resident KV");

    /* 5. #777 Urgent demand eff_low_kb = max(shrink_low_kb, caller_low_kb) & zero-cooldown bypass */
    q4_urgent_cooldown_t uc;
    q4_urgent_cooldown_init(&uc, 1200ULL * 1024ULL, 30000u); /* 1200 MiB floor, 30s routine cooldown */
    const uint64_t t0 = 100000000000ULL;
    q4_urgent_decision_t d1, d2, d3, d4;

    /* Routine trigger with higher caller_low_kb = 1600 MiB -> eff_low_kb = 1600 MiB */
    q4_urgent_cooldown_eval(&uc, t0, 1400ULL * 1024ULL, 1600ULL * 1024ULL, 0u, 30000u, &d1);
    CHECK(d1.should_shrink && !d1.bypassed_cooldown &&
          d1.eff_low_kb == 1600ULL * 1024ULL &&
          d1.deficit_kb == 200ULL * 1024ULL &&
          uc.next_routine_allowed_ns == t0 + 30000000000ULL,
          "#777 routine check enforces eff_low_kb = max(shrink_low_kb, caller_low_kb)");

    /* Routine check 5s later is blocked by 30s cooldown */
    const uint64_t saved_dl = uc.next_routine_allowed_ns;
    q4_urgent_cooldown_eval(&uc, t0 + 5000000000ULL, 1000ULL * 1024ULL, 1200ULL * 1024ULL, 0u, 30000u, &d2);
    CHECK(!d2.should_shrink && uc.stat_cooldown_blocks == 1ULL &&
          uc.next_routine_allowed_ns == saved_dl,
          "#777 routine check inside 30s cooldown is blocked without moving deadline");

    /* Urgent demand (cooldown_ms=0, need_mb=256) at t0+10s bypasses cooldown WITHOUT rewinding deadline! */
    q4_urgent_cooldown_eval(&uc, t0 + 10000000000ULL, 1500ULL * 1024ULL, 1200ULL * 1024ULL, 256u, 0u, &d3);
    CHECK(d3.should_shrink && d3.bypassed_cooldown &&
          d3.deficit_kb == 256ULL * 1024ULL &&
          uc.next_routine_allowed_ns == saved_dl &&
          uc.stat_urgent_bypasses == 1ULL,
          "#777 urgent (cooldown_ms=0 && need_mb>0) bypasses cooldown & preserves routine deadline");

    /* Routine check at t0+15s STILL sees original 30s deadline (never rewound!) */
    q4_urgent_cooldown_eval(&uc, t0 + 15000000000ULL, 1000ULL * 1024ULL, 1200ULL * 1024ULL, 0u, 30000u, &d4);
    CHECK(!d4.should_shrink && uc.next_routine_allowed_ns == saved_dl,
          "#777 routine deadline remains strictly intact after urgent bypass");

    /* 6. Live engine urgent reclaim & KV-over-MoE shrink/reclaim integration ([P1-3], [P1-4]) */
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode                     = true;
    ecfg.max_context                      = 512u;
    ecfg.elastic_no_regrow_churn          = true;
    ecfg.elastic_no_regrow_churn_explicit = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "#721/#777 open cpu-ref engine for live elastic tests");
    if (eng) {
        /* [#327 P2-6.1] Urgent shrink BEFORE any routine cooldown MUST NOT falsely arm
         * a routine cooldown that blocks the very next routine shrink! */
        q4_elastic_result_t r_urg0, r_rout1, r_rout2, r_urg, r_rout3;
        CHECK(q4_engine_request_urgent_reclaim(eng, 0ULL, 64u, 0u, &r_urg0) == 0 &&
              r_urg0.shrunk && r_urg0.elapsed_ms > 0.0,
              "[#327 P2-6.1] initial urgent (cooldown_ms=0, need_mb=64) fires with no prior cooldown");
        /* [P1-3] Routine shrink right after initial urgent MUST NOT be blocked, then arms 30s deadline;
         * 2nd routine is blocked; urgent bypasses WITHOUT pushing out or rewinding routine deadline! */
        CHECK(q4_engine_request_urgent_reclaim(eng, UINT64_MAX / 4ULL, 0u, 30000u, &r_rout1) == 0 &&
              r_rout1.shrunk && r_rout1.elapsed_ms > 0.0,
              "[#327 P2-6.1 / P1-3] routine urgent_reclaim triggers immediately after prior urgent shrink and arms 30s deadline");
        CHECK(q4_engine_request_urgent_reclaim(eng, UINT64_MAX / 4ULL, 0u, 30000u, &r_rout2) == 0 &&
              r_rout2.elapsed_ms == 0.0,
              "[P1-3] second routine call inside 30s cooldown is blocked");
        CHECK(q4_engine_request_urgent_reclaim(eng, 0ULL, 64u, 0u, &r_urg) == 0 &&
              r_urg.shrunk && r_urg.elapsed_ms > 0.0,
              "[P1-3] urgent (cooldown_ms=0, need_mb=64) bypasses active routine cooldown immediately");
        CHECK(q4_engine_request_urgent_reclaim(eng, UINT64_MAX / 4ULL, 0u, 30000u, &r_rout3) == 0 &&
              r_rout3.elapsed_ms == 0.0,
              "[P1-3] urgent bypass preserves original 30s routine deadline (subsequent routine still blocked)");

        /* [P1-4] Under HyperOS sticky floor, elastic_reclaim restores KV before early-return
         * while still keeping regrow_blocked_churn_guard=true; force_override clears floor. */
        q4_elastic_result_t r_sticky, r_ov;
        CHECK(q4_engine_elastic_reclaim(eng, &r_sticky) == 0 &&
              r_sticky.regrow_blocked_churn_guard && r_sticky.shrunk,
              "[P1-4] HyperOS sticky floor preserves MoE churn guard after KV-first restore");
        CHECK(q4_engine_elastic_reclaim_ex(eng, true, &r_ov) == 0 && !r_ov.shrunk,
              "#721 live q4_engine_elastic_reclaim_ex override restores cleanly");
        q4_engine_close(eng);
    }

    /* 7. [P2-1] Regression: two-pass targeted DMA-BUF shrink MUST NOT double-count busy upper chunks */
    {
        const uint32_t nl_b = 2u, ne_b = 16u, n_tot_b = nl_b * ne_b, exp_sz_b = 4096u;
        const char *tmpd = getenv("TMPDIR");
        if (!tmpd || !tmpd[0]) tmpd = "/tmp";
        char tmpl[256];
        snprintf(tmpl, sizeof(tmpl), "%s/q4_test_p21_busy_XXXXXX", tmpd);
        int bfd = mkstemp(tmpl);
        if (bfd >= 0) {
            uint8_t *fbuf = (uint8_t *)calloc(n_tot_b, exp_sz_b);
            q4_expert_loc_t *locs = (q4_expert_loc_t *)calloc(n_tot_b, sizeof(*locs));
            uint8_t *t1_m = NULL;
            uint8_t *t2_m[4] = { NULL, NULL, NULL, NULL };
            if (posix_memalign((void **)&t1_m, 4096u, 4u * exp_sz_b) == 0 && t1_m) {
                memset(t1_m, 0, 4u * exp_sz_b);
            }
            for (int i = 0; i < 4; i++) {
                if (posix_memalign((void **)&t2_m[i], 4096u, 4u * exp_sz_b) == 0 && t2_m[i]) {
                    memset(t2_m[i], 0, 4u * exp_sz_b);
                }
            }
            if (fbuf && locs && t1_m && t2_m[0] && t2_m[1] && t2_m[2] && t2_m[3]) {
                for (uint32_t k = 0u; k < n_tot_b; k++) {
                    locs[k].file_offset  = (uint64_t)k * exp_sz_b;
                    locs[k].byte_size    = exp_sz_b;
                    locs[k].aligned_size = exp_sz_b;
                }
                ssize_t bwr = pwrite(bfd, fbuf, (size_t)n_tot_b * exp_sz_b, 0);
                CHECK(bwr == (ssize_t)((size_t)n_tot_b * exp_sz_b), "[P2-1] write mock expert file");

                q4_rpc_chunk_desc_t t1c;
                memset(&t1c, 0, sizeof(t1c));
                t1c.dmabuf_fd = -1; t1c.host_ptr = t1_m; t1c.size_bytes = 4u * exp_sz_b;
                q4_expert_cache_t *ec = q4_ecache_create(tmpl, nl_b, ne_b, locs, exp_sz_b, &t1c, 1u, 1, NULL);
                if (ec) {
                    q4_rpc_chunk_desc_t t2c[4];
                    for (int i = 0; i < 4; i++) {
                        memset(&t2c[i], 0, sizeof(t2c[i]));
                        t2c[i].dmabuf_fd  = 100 + i;
                        t2c[i].host_ptr   = t2_m[i];
                        t2c[i].dsp_addr   = 0x100000000ULL + (uint64_t)i * 0x100000ULL;
                        t2c[i].size_bytes = 4u * exp_sz_b;
                    }
                    q4_ecache_set_tier2_mode(ec, Q4_T2_DMA40);
                    (void)q4_ecache_attach_tier2(ec, t2c, 4u);
                    q4_exp_cache_hdr_t sh_hdr;
                    memset(&sh_hdr, 0, sizeof(sh_hdr));
                    uint32_t sh_lkp[32];
                    for (int i = 0; i < 32; i++) sh_lkp[i] = Q4_SLOT_INVALID;
                    q4_exp_slot_t sh_sl[20];
                    memset(sh_sl, 0, sizeof(sh_sl));
                    q4_ecache_bind_shared_table(ec, &sh_hdr, sh_lkp, sh_sl);
                    CHECK(sh_hdr.max_slots == 20u,
                          "[P2-1] 4KiB-aligned T1(4)+T2(16) DMA40 exposes exact 20 shared slots");

                    /* Mark top chunk 3 (T2 slots 12..15 -> sh_slots 16..19) busy with ref_count=1 */
                    sh_sl[4u + 12u].ref_count = 1u;

                    q4_ecache_chunk_ops_t cops;
                    memset(&cops, 0, sizeof(cops));
                    cops.unmap_and_free_chunk = test_p21_noop_unmap;
                    q4_ecache_set_chunk_ops(ec, &cops);

                    /* Target 3 chunks across Pass 0 ([3,2]) + Pass 1 ([1]): chunk 3 is busy! */
                    q4_ecache_elastic_dmabuf_result_t dres;
                    (void)q4_ecache_elastic_shrink_dmabuf(ec, 3ULL * 4ULL * exp_sz_b, 1u, &dres);
                    CHECK(dres.chunks_skipped_busy == 1u && dres.chunks_shrunk == 2u &&
                          dres.chunks_active == 2u,
                          "[P2-1] two-pass targeted shrink scans upper busy chunk strictly once (skipped_busy==1, shrunk==2)");
                    sh_sl[4u + 12u].ref_count = 0u;
                    q4_ecache_destroy(ec);
                }
            }
            for (int i = 0; i < 4; i++) free(t2_m[i]);
            free(t1_m);
            free(locs);
            free(fbuf);
            close(bfd);
            (void)unlink(tmpl);
        }
    }
}

/* =========================================================================
 * Pillar 4: H-OPT (arXiv:2612.35846) + llama.cpp#36131 + llama.cpp#35503
 * ========================================================================= */
typedef struct test_fused_cmd_cap {
    q4_cmd_t last_cmd;
    uint32_t calls;
} test_fused_cmd_cap_t;

static int test_fused_load_anchor_noop(void *ctx, int32_t anchor_tok, uint16_t *dst_2048) {
    (void)ctx;
    (void)anchor_tok;
    memset(dst_2048, 0, 2048u * sizeof(uint16_t));
    return 0;
}

static int test_fused_submit_capture(void *ctx, const q4_cmd_t *cmd, q4_cpl_t *out_cpl) {
    test_fused_cmd_cap_t *cap = (test_fused_cmd_cap_t *)ctx;
    cap->last_cmd = *cmd;
    cap->calls++;
    memset(out_cpl, 0, sizeof(*out_cpl));
    out_cpl->status = Q4_OK;
    out_cpl->n_out  = 0u; /* clean 0-token abort -> exits transport cleanly */
    return Q4_OK;
}

static void test_pillar4_hopt_and_calibrated_lattice(void) {
    printf("[test] Pillar 4 (H-OPT + #36131 + #35503): B=8/K_v split, tau eviction & lossless T>0 tree...\n");

    /* 1. Wave C1 + #35503: Re-enable SHRINK_B on 8 GB UFS spill when anchor_pos < 4096
     *    while keeping full trained B=8 guard on deep context (>=4096) and explicit overrides */
    (void)unsetenv("Q4_DF2_SHRINK_B");
    CHECK(q4_df2_shrink_b_arg7_for_ctx(3u, 128u, false) == Q4_DF2_ARG7_SHRINK_B &&
          q4_df2_shrink_b_arg7_for_ctx(3u, 128u, true)  == Q4_DF2_ARG7_SHRINK_B &&
          q4_df2_shrink_b_arg7_for_ctx(3u, 4096u, false) == 0ULL &&
          q4_df2_shrink_b_arg7_for_ctx(3u, 8192u, true)  == 0ULL &&
          q4_hopt_should_keep_full_b8(128u, true) &&
          q4_hopt_should_keep_full_b8(4096u, false) &&
          !q4_hopt_should_keep_full_b8(128u, false),
          "Wave C1 re-enables SHRINK_B on 8 GB short ctx while keeping full B=8 at deep ctx (>=4096)");
    /* Explicit Q4_DF2_SHRINK_B=1/0 overrides remain respected */
    (void)setenv("Q4_DF2_SHRINK_B", "1", 1);
    CHECK(q4_df2_shrink_b_arg7_for_ctx(3u, 8192u, true) == Q4_DF2_ARG7_SHRINK_B,
          "#35503 honors explicit Q4_DF2_SHRINK_B=1 override");
    (void)setenv("Q4_DF2_SHRINK_B", "0", 1);
    CHECK(q4_df2_shrink_b_arg7_for_ctx(3u, 64u, false) == 0ULL,
          "#35503 honors explicit Q4_DF2_SHRINK_B=0 override");
    (void)unsetenv("Q4_DF2_SHRINK_B");

    /* 1b. [#327 P1-1] Fused DSP Q4_OP_SPEC_COMMIT_AND_DRAFT full-B=8 guard (8 GB UFS & ctx >= 4096) */
    {
        q4_cmd_t fcmd_short, fcmd_deep;
        CHECK(q4_spec_build_cmd_commit_and_draft_tree(0x200000ULL, 3u, 128u, 3u, 42,
                                                      true, true, false, NULL, false, 0u,
                                                      &fcmd_short) == 0 &&
              (fcmd_short.arg[7] & Q4_DF2_ARG7_SHRINK_B) != 0ULL,
              "[#327 P1-1] fused commit+draft sets SHRINK_B on short non-UFS ctx (pos=131)");
        CHECK(q4_spec_build_cmd_commit_and_draft_tree(0x200000ULL, 3u, 4093u, 3u, 42,
                                                      true, true, false, NULL, false, 0u,
                                                      &fcmd_deep) == 0 &&
              (fcmd_deep.arg[7] & Q4_DF2_ARG7_SHRINK_B) == 0ULL,
              "[#327 P1-1] fused commit+draft clears SHRINK_B (keeps full B=8) at deep ctx (4093+3=4096)");

        q4_io_ctrl_slab_t *fslab = (q4_io_ctrl_slab_t *)calloc(1u, sizeof(*fslab));
        CHECK(fslab != NULL, "[#327 P1-1] alloc mock io_ctrl slab");
        if (fslab) {
            test_fused_cmd_cap_t cap;
            memset(&cap, 0, sizeof(cap));
            q4_spec_fused_transport_t ftr;
            memset(&ftr, 0, sizeof(ftr));
            ftr.ctx              = &cap;
            ftr.io_ctrl_host     = fslab;
            ftr.io_ctrl_dsp_va   = 0x200000ULL;
            ftr.io_ctrl_fd       = -1;
            ftr.vocab_size       = 1024u;
            ftr.dsp_caps         = Q4_DSP_CAP_SPEC_COMMIT_DRAFT;
            ftr.mask_embd_valid  = true;
            ftr.taps_dsp_local   = true;
            ftr.no_dmabuf_sync   = true;
            ftr.load_anchor_bf16 = test_fused_load_anchor_noop;
            ftr.submit_cmd       = test_fused_submit_capture;

            int32_t out_toks[8] = {0};
            float   out_pr[8]   = {0};
            uint32_t nd_out = 0u;
            bool used_f = false;

            /* Short ctx + 16 GB RAM (ufs_spill_active=false) -> SHRINK_B set */
            ftr.ufs_spill_active = false;
            CHECK(q4_spec_commit_and_draft_via_transport(&ftr, 3u, 4u, 128u, 42, 3u,
                                                         out_toks, out_pr, &nd_out, &used_f, NULL) == 0 &&
                  used_f && (cap.last_cmd.arg[7] & Q4_DF2_ARG7_SHRINK_B) != 0ULL,
                  "[#327 P1-1] fused transport sets SHRINK_B on short non-UFS step");

            /* Short ctx + 8 GB UFS spill (ufs_spill_active=true) -> Wave C1 sets SHRINK_B! */
            ftr.ufs_spill_active = true;
            CHECK(q4_spec_commit_and_draft_via_transport(&ftr, 3u, 4u, 128u, 42, 3u,
                                                         out_toks, out_pr, &nd_out, &used_f, NULL) == 0 &&
                  used_f && (cap.last_cmd.arg[7] & Q4_DF2_ARG7_SHRINK_B) != 0ULL,
                  "[Wave C1] fused transport sets SHRINK_B under 8 GB UFS spill on short ctx (K_v=3)");

            /* Deep ctx (pos_start=4095 + n_keep=2 = 4097 >= 4096) even non-UFS -> SHRINK_B CLEARED */
            ftr.ufs_spill_active = false;
            CHECK(q4_spec_commit_and_draft_via_transport(&ftr, 2u, 4u, 4095u, 42, 4u,
                                                         out_toks, out_pr, &nd_out, &used_f, NULL) == 0 &&
                  used_f && (cap.last_cmd.arg[7] & Q4_DF2_ARG7_SHRINK_B) == 0ULL,
                  "[#327 P1-1] fused transport clears SHRINK_B (full B=8) on deep ctx >= 4096");
            free(fslab);
        }
    }

    /* 2. H-OPT decoupled K_d=8 vs K_v in [2..5] + finite-horizon tau + 3-tier eviction + overrun */
    q4_hopt_ctrl_t ho;
    q4_hopt_init(&ho, 40u, 256u, true /* ufs_spill_active */);
    CHECK(q4_hopt_choose_verify_kv(&ho, 35.0, 1.8, true)  == 2u &&
          q4_hopt_choose_verify_kv(&ho, 60.0, 3.6, true)  == 4u &&
          q4_hopt_choose_verify_kv(&ho, 82.0, 4.2, true)  == 5u &&
          q4_hopt_choose_verify_kv(&ho, 98.0, 5.0, false) == 8u,
          "H-OPT decouples 8 GB UFS verify prefix K_v in [2..5] from full B=8 draft (16 GB -> 8)");

    /* Exact formula tau(d, l) = L * (step + floor(d / (K_v + 1))) + l */
    CHECK(q4_hopt_calc_tau(10ULL, 40u, 3u, 0u, 5u) == 405ULL &&
          q4_hopt_calc_tau(10ULL, 40u, 3u, 3u, 5u) == 405ULL &&
          q4_hopt_calc_tau(10ULL, 40u, 3u, 4u, 5u) == 445ULL &&
          q4_hopt_calc_tau(10ULL, 40u, 3u, 7u, 5u) == 445ULL,
          "H-OPT finite-horizon tau(d,l) = L*(step + floor(d/(K_v+1))) + l exact");

    q4_hopt_begin_step(&ho, 10ULL, 3u);
    /* Predict top-8 experts at d=0 (tau_rel=5 -> Tier 1) and 10 experts at d=5 (tau_rel=45 -> Tier 2) */
    const uint16_t t1_eids[8]  = { 10, 11, 12, 13, 14, 15, 16, 17 };
    const uint16_t t2_eids[10] = { 20, 21, 22, 23, 24, 25, 26, 27, 28, 29 };
    q4_hopt_record_predicted_experts(&ho, 5u, 0u, t1_eids, 8u);
    q4_hopt_record_predicted_experts(&ho, 5u, 5u, t2_eids, 10u);

    uint32_t tr = 0u;
    CHECK(q4_hopt_classify_tier(&ho, 5u, 10u, &tr) == 1u && tr == 5u &&
          q4_hopt_classify_tier(&ho, 5u, 20u, &tr) == 2u && tr == 45u &&
          q4_hopt_classify_tier(&ho, 5u, 99u, &tr) == 3u && tr == Q4_HOPT_TAU_INF,
          "H-OPT 3-tier classifier places top-8 earliest in Tier 1, d=5 in Tier 2, unpredicted in Tier 3");

    /* Victim selection prefers Tier 3 (oldest LRU) over Tier 2, and spares Tier 1 */
    const uint16_t cands1[4] = { 10u, 20u, 99u, 105u };
    const uint32_t ages1[4]  = { 100u, 90u, 10u, 50u };
    CHECK(q4_hopt_pick_evict_victim(&ho, 5u, cands1, ages1, 4u) == 3 &&
          ho.stat_tier3_evicted == 1ULL && ho.stat_tier1_spared == 1ULL,
          "H-OPT evicts oldest Tier-3 unpredicted expert (105) while sparing Tier-1 (10) & Tier-2 (20)");

    /* When only Tier 1 and Tier 2 remain, evicts Tier 2 (furthest tau) and spares Tier 1 */
    const uint16_t cands2[3] = { 10u, 11u, 22u };
    const uint32_t ages2[3]  = { 200u, 150u, 5u };
    CHECK(q4_hopt_pick_evict_victim(&ho, 5u, cands2, ages2, 3u) == 2,
          "H-OPT evicts Tier-2 (22) over Tier-1 (10,11) regardless of LRU age");

    /* Overrun-feedback prefetch throttling & recovery */
    uint32_t init_b = ho.pf_budget;
    for (int i = 0; i < 6; i++) (void)q4_hopt_observe_prefetch_overrun(&ho, 8u, 6u); /* 75% late */
    CHECK(ho.pf_budget < init_b && ho.stat_overrun_throttles > 0ULL,
          "H-OPT high prefetch overrun (>25%) throttles pf_budget down cleanly");
    uint32_t low_b = ho.pf_budget;
    for (int i = 0; i < 12; i++) (void)q4_hopt_observe_prefetch_overrun(&ho, 8u, 0u); /* 0% late */
    CHECK(ho.pf_budget > low_b && ho.stat_overrun_recoveries > 0ULL,
          "H-OPT low prefetch overrun (<8%) recovers pf_budget back up smoothly");

    /* 3. llama.cpp#36131 tau=1.5 Calibrated Lattice Tree: sharp auto-collapse vs uncertain branching */
    uint32_t sharp_ids[7 * 4];
    float    sharp_p[7 * 4];
    for (uint32_t s = 0u; s < 7u; s++) {
        sharp_ids[s * 4u + 0u] = 100u + s; sharp_p[s * 4u + 0u] = 0.94f;
        sharp_ids[s * 4u + 1u] = 200u + s; sharp_p[s * 4u + 1u] = 0.03f;
        sharp_ids[s * 4u + 2u] = 300u + s; sharp_p[s * 4u + 2u] = 0.02f;
        sharp_ids[s * 4u + 3u] = 400u + s; sharp_p[s * 4u + 3u] = 0.01f;
    }
    q4_spec_tree_t t_sharp;
    q4_tree_calib_meta_t m_sharp;
    CHECK(q4_tree_build_calibrated_lattice_k8(1u, sharp_ids, sharp_p, NULL, 7u, 4u, 8u, 4u,
                                              1.5f, &t_sharp, &m_sharp) == 0 &&
          t_sharp.k_nodes == 8u && t_sharp.n_forks == 0u && m_sharp.auto_collapsed_linear &&
          fabsf(m_sharp.q_prob[1] - 0.94f) < 1e-6f && fabsf(m_sharp.sibling_norm[1] - 1.0f) < 1e-6f,
          "#36131 tau=1.5 auto-collapses to linear chain on sharp high-confidence drafts");

    /* Uncertain probs: tau=1.5 branches richer than raw tau=1.0 and preserves exact uncalib q & sibling_norm */
    uint32_t unc_ids[7 * 4];
    float    unc_p[7 * 4];
    for (uint32_t s = 0u; s < 7u; s++) {
        unc_ids[s * 4u + 0u] = 10u + s * 4u + 0u; unc_p[s * 4u + 0u] = (s == 0u) ? 0.56f : 0.62f;
        unc_ids[s * 4u + 1u] = 10u + s * 4u + 1u; unc_p[s * 4u + 1u] = (s == 0u) ? 0.25f : 0.22f;
        unc_ids[s * 4u + 2u] = 10u + s * 4u + 2u; unc_p[s * 4u + 2u] = (s == 0u) ? 0.12f : 0.10f;
        unc_ids[s * 4u + 3u] = 10u + s * 4u + 3u; unc_p[s * 4u + 3u] = 0.05f;
    }
    q4_spec_tree_t t_raw, t_cal;
    q4_tree_calib_meta_t m_raw, m_cal;
    CHECK(q4_tree_build_calibrated_lattice_k8(1u, unc_ids, unc_p, NULL, 7u, 4u, 8u, 4u, 1.0f, &t_raw, &m_raw) == 0 &&
          q4_tree_build_calibrated_lattice_k8(1u, unc_ids, unc_p, NULL, 7u, 4u, 8u, 4u, 1.5f, &t_cal, &m_cal) == 0 &&
          t_cal.k_nodes == 8u && t_cal.n_forks >= t_raw.n_forks && t_cal.n_forks >= 2u &&
          !m_cal.auto_collapsed_linear,
          "#36131 tau=1.5 increases branching on uncertain drafts while staying valid K=8 tree");

    /* Verify O(1) sibling_norm[nid] == 1.0 - sum_{earlier siblings of same parent} q_prob */
    bool norm_exact = true;
    for (uint32_t n = 1u; n < t_cal.k_nodes; n++) {
        double prev_sum = 0.0;
        for (uint32_t s = 1u; s < n; s++) {
            if (t_cal.parent_idx[s] == t_cal.parent_idx[n]) {
                prev_sum += (double)m_cal.q_prob[s];
            }
        }
        double exp_norm = 1.0 - prev_sum;
        if (exp_norm < 1e-7) exp_norm = 1e-7;
        if (fabs((double)m_cal.sibling_norm[n] - exp_norm) > 1e-5) norm_exact = false;
    }
    CHECK(norm_exact, "#36131 O(1) sibling_norm matches exact 1 - sum_{prev siblings} uncalibrated q_prob");

    /* Optional EcoSpec cold-expert penalty breaks tie in favor of hot resident candidate */
    uint32_t tie_ids[4] = { 50u, 51u, 52u, 53u };
    float    tie_p[4]   = { 0.45f, 0.45f, 0.06f, 0.04f };
    float    tie_pen[4] = { 0.25f, 0.00f, 0.00f, 0.00f }; /* token 50 has cold UFS miss penalty */
    q4_spec_tree_t t_eco;
    CHECK(q4_tree_build_calibrated_lattice_k8(1u, tie_ids, tie_p, tie_pen, 1u, 4u, 2u, 4u,
                                              1.5f, &t_eco, NULL) == 0 &&
          t_eco.tokens[1] == 51,
          "#36131 EcoSpec cold-expert tie penalty prefers hot-cache token 51 over cold token 50");

    /* 4. Mathematical TV=0 Lossless Proof for T>0 Tree Sampling (100,000 Monte Carlo draws!) */
    const uint32_t V = 8u;
    /* Build 1-level 3-branch calibrated tree at root 0 with children {1, 2, 3} */
    uint32_t mc_ids[4] = { 1u, 2u, 3u, 4u };
    float    mc_q[4]   = { 0.42f, 0.28f, 0.16f, 0.06f };
    q4_spec_tree_t mc_tree;
    q4_tree_calib_meta_t mc_meta;
    CHECK(q4_tree_build_calibrated_lattice_k8(0u, mc_ids, mc_q, NULL, 1u, 4u, 4u, 3u,
                                              1.5f, &mc_tree, &mc_meta) == 0 &&
          mc_tree.k_nodes == 4u && mc_tree.n_forks == 2u,
          "MC lossless test builds 3-branch tau=1.5 tree (root + 3 siblings)");

    /* Deliberately skewed target distribution P != Q */
    float p_flat[4 * 8];
    float q_flat[4 * 8];
    memset(p_flat, 0, sizeof(p_flat));
    memset(q_flat, 0, sizeof(q_flat));
    const float p_root[8] = { 0.05f, 0.30f, 0.20f, 0.15f, 0.12f, 0.08f, 0.06f, 0.04f };
    const float q_root[8] = { 0.02f, 0.42f, 0.28f, 0.16f, 0.06f, 0.03f, 0.02f, 0.01f };
    for (uint32_t n = 0u; n < 4u; n++) {
        memcpy(p_flat + n * V, p_root, sizeof(p_root));
        memcpy(q_flat + n * V, q_root, sizeof(q_root));
    }

    /* 4a. Deterministic calibrated lattice verify (100k draws) -> TV < 0.008 & acceptance ~ sum p(1..3) = 0.65 */
    const uint32_t N_MC = 100000u;
    uint64_t rng = 0xCAFEBABE12345678ULL;
    uint64_t hist_lat[8] = { 0 };
    uint64_t acc_lat = 0ULL;
    for (uint32_t it = 0u; it < N_MC; it++) {
        q4_tree_win_path_t w;
        if (q4_tree_verify_sample_lattice_t_gt_0(&mc_tree, p_flat, V, 1u, &rng, &w) == 0) {
            int32_t emitted = (w.n_accepted > 0u) ? w.accepted_toks[0] : w.next_tok;
            if (w.n_accepted > 0u) acc_lat++;
            if (emitted >= 0 && (uint32_t)emitted < V) hist_lat[emitted]++;
        }
    }
    double tv_lat = 0.0;
    for (uint32_t v = 0u; v < V; v++) {
        tv_lat += fabs((double)hist_lat[v] / (double)N_MC - (double)p_root[v]);
    }
    tv_lat *= 0.5;
    double emp_acc_lat = (double)acc_lat / (double)N_MC;
    CHECK(tv_lat < 0.008 && fabs(emp_acc_lat - 0.65) < 0.01,
          "#36131 lattice T>0 verify preserves exact target distribution (TV<0.008) with maximal 65% acceptance");

    /* 4b. Stochastic sequential sibling verify using exact uncalib q_prob & O(1) sibling_norm (100k draws) */
    uint64_t hist_st[8] = { 0 };
    for (uint32_t it = 0u; it < N_MC; it++) {
        /* Sequentially sample 3 distinct children without replacement from q_root */
        bool used[8] = { false };
        double rem_q = 1.0;
        for (uint32_t c = 0u; c < 3u; c++) {
            double z = 0.0;
            for (uint32_t v = 0u; v < V; v++) if (!used[v]) z += (double)q_root[v];
            uint64_t x = (rng += 0x9E3779B97F4A7C15ULL);
            x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
            x = x ^ (x >> 31u);
            double u = (double)(x >> 11u) * (1.0 / 9007199254740992.0) * z;
            double a = 0.0;
            uint32_t pick = 0u;
            for (uint32_t v = 0u; v < V; v++) {
                if (used[v]) continue;
                pick = v;
                a += (double)q_root[v];
                if (u < a) break;
            }
            used[pick] = true;
            mc_tree.tokens[1u + c] = (int32_t)pick;
            mc_meta.q_prob[1u + c] = q_root[pick];
            mc_meta.sibling_norm[1u + c] = (float)rem_q;
            rem_q -= (double)q_root[pick];
            if (rem_q < 1e-7) rem_q = 1e-7;
        }
        q4_tree_win_path_t w;
        if (q4_tree_verify_sample_stoch_t_gt_0(&mc_tree, &mc_meta, p_flat, q_flat, V, 1u, &rng, &w) == 0) {
            int32_t emitted = (w.n_accepted > 0u) ? w.accepted_toks[0] : w.next_tok;
            if (emitted >= 0 && (uint32_t)emitted < V) hist_st[emitted]++;
        }
    }
    double tv_st = 0.0;
    for (uint32_t v = 0u; v < V; v++) {
        tv_st += fabs((double)hist_st[v] / (double)N_MC - (double)p_root[v]);
    }
    tv_st *= 0.5;
    CHECK(tv_st < 0.008,
          "#36131 stochastic T>0 sibling verify w/ O(1) sibling_norm preserves exact target P(x) (TV<0.008)");

    /* [P2-2] Regression: zero-alloc _ws workspace, unnormalized q_row, and new_sum == 0.0 guard */
    {
        double ws_buf[8];
        float q_unnorm[4 * 8];
        for (uint32_t i = 0u; i < 4u * 8u; i++) q_unnorm[i] = q_flat[i] * 10.0f;
        /* Exact p == q dominated case where token 0 has 0 target probability */
        float p_zero0[4 * 8];
        float q_zero0[4 * 8];
        memset(p_zero0, 0, sizeof(p_zero0));
        memset(q_zero0, 0, sizeof(q_zero0));
        const float pz[8] = { 0.0f, 0.0f, 0.0f, 0.50f, 0.50f, 0.0f, 0.0f, 0.0f };
        for (uint32_t n = 0u; n < 4u; n++) {
            memcpy(p_zero0 + n * V, pz, sizeof(pz));
            memcpy(q_zero0 + n * V, pz, sizeof(pz));
        }
        /* Force rejection of child token 1 (p[1]==0, q_c=0.5 -> alpha=0, p_res - q_cond == 0? No:
         * set q_zero0[3]=0.5, q_zero0[4]=0.5 and child tok=3 with inflated q_prob=0.99 so alpha<1
         * can reject, leaving p_res - q_cond_vec <= 0 everywhere!) */
        q4_spec_tree_t ztree;
        q4_tree_calib_meta_t zmeta;
        memset(&ztree, 0, sizeof(ztree));
        memset(&zmeta, 0, sizeof(zmeta));
        for (uint32_t i = 0u; i < Q4_TREE_MAX_NODES; i++) {
            ztree.parent_idx[i] = 0xFFu;
            ztree.slot_idx[i]   = 0xFFu;
        }
        ztree.k_nodes = 2u; ztree.tokens[0] = 0; ztree.tokens[1] = 3;
        ztree.parent_idx[1] = 0u; ztree.depth[1] = 1u; ztree.slot_idx[1] = 0u;
        zmeta.q_prob[0] = 1.0f; zmeta.sibling_norm[0] = 1.0f;
        zmeta.q_prob[1] = 0.99f; zmeta.sibling_norm[1] = 0.50f; /* q_cond > p -> triggers new_sum == 0 */
        bool zero0_safe = true;
        bool never_resampled_rejected = true;
        int  rejected_trials = 0;
        uint64_t rng2 = 0x123456789ABCDEF0ULL;
        for (int it = 0; it < 200; it++) {
            q4_tree_win_path_t zw;
            if (q4_tree_verify_sample_stoch_t_gt_0_ws(&ztree, &zmeta, p_zero0, q_zero0,
                                                      V, 1u, &rng2, ws_buf, &zw) != 0) {
                zero0_safe = false;
                break;
            }
            int32_t em = (zw.n_accepted > 0u) ? zw.accepted_toks[0] : zw.next_tok;
            if (em != 3 && em != 4) { zero0_safe = false; break; }
            if (zw.n_accepted == 0u) {
                rejected_trials++;
                if (zw.next_tok == 3) never_resampled_rejected = false;
            }
        }
        /* Also verify unnormalized q_unnorm (sum=10) runs cleanly via _ws */
        q4_tree_win_path_t uw;
        int urc = q4_tree_verify_sample_stoch_t_gt_0_ws(&mc_tree, &mc_meta, p_flat, q_unnorm,
                                                        V, 1u, &rng2, ws_buf, &uw);
        CHECK(zero0_safe && urc == 0,
              "[P2-2] zero-alloc _ws normalizes q_row and never falls back to token 0 when new_sum==0");
        CHECK(rejected_trials > 0 && never_resampled_rejected,
              "[#402] new_sum==0 fallback zeroes rejected excl_toks and NEVER resamples rejected token 3");
    }

    /* 5. Live E2E q4_generate() parity under Q4_TREE_CALIB_TAU=1.5 vs --spec off */
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    ecfg.max_context  = 1024u;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "E2E calibrated lattice engine opens cleanly");
    if (eng) {
        q4_engine_set_mock_fused_spec(eng, true);
        q4_engine_set_mock_tree_verify(eng, true, true);
        q4_engine_set_mock_astra_tree(eng, true);

        const int32_t prompt[6] = { 12, 34, 56, 78, 90, 102 };
        int32_t out_ref[24] = {0}, out_cal[24] = {0};
        uint32_t n_ref = 0u, n_cal = 0u;
        q4_gen_params_t gp;
        q4_gen_params_default(&gp);
        gp.max_tokens         = 24;
        gp.think_effort       = Q4_THINK_OFF;
        gp.ignore_eos         = true;
        gp.sample.temperature = 0.0f;
        gp.sample.top_k       = 1;
        gp.sample.seed        = 42001ULL;

        gp.spec_mode = Q4_SPEC_OFF;
        CHECK(q4_generate(eng, prompt, 6u, &gp, NULL, NULL, out_ref, &n_ref, NULL) == Q4_FINISH_LENGTH &&
              n_ref == 24u,
              "E2E baseline --spec off generates 24 reference tokens");

        (void)setenv("Q4_TREE_CALIB_TAU", "1.5", 1);
        gp.spec_mode             = Q4_SPEC_DFLASH2;
        gp.draft_n               = 7;
        gp.draft_tree            = true;
        gp.draft_tree_mode       = Q4_DRAFT_TREE_ASTRA;
        gp.no_astra_tree         = false;
        gp.sam_skip_df2          = false;
        gp.sam_skip_df2_explicit = true;
        q4_turn_timings_t tm;
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, prompt, 6u, &gp, NULL, NULL, out_cal, &n_cal, &tm) == Q4_FINISH_LENGTH &&
              n_cal == 24u && memcmp(out_ref, out_cal, 24u * sizeof(int32_t)) == 0 &&
              tm.tree_cycles > 0ULL,
              "E2E Q4_TREE_CALIB_TAU=1.5 calibrated lattice tree achieves 0-tok-diff lossless parity vs K=1");
        (void)unsetenv("Q4_TREE_CALIB_TAU");
        q4_engine_close(eng);
    }
}

/* =========================================================================
 * Pillar 5: Engine v4.2.1 Host Wave C1 Verification
 *   1. Parallel EC_TASK_UFS_PREADV_RUN + singleton concurrency (QD8) & small-wave
 *      4 KiB-aligned EC_TASK_UFS_STRIPE sub-chunking (bit-exact payload!)
 *   2. q4_ecache_is_canary_iocoherent() + Q4_FORCE_DMABUF_SYNC=1 / CANARY=0 overrides
 *   3. Live q4_ecache_dispatch_all_hit_lookahead() post-wave wiring (0 double-observe)
 *   4. Split async OP=19 ring submit/wait overlap + begin/end parity
 * ========================================================================= */
typedef struct c1_ring_dsp_arg {
    q4_ipc_ring_t *ring;
    uint32_t       delay_ms;
    _Atomic bool   seen_cmd;
} c1_ring_dsp_arg_t;

static void *c1_mock_dsp_op19_worker(void *arg) {
    c1_ring_dsp_arg_t *a = (c1_ring_dsp_arg_t *)arg;
    q4_ipc_ring_t *r = a->ring;
    uint64_t t0 = q4_now_ns();
    while (__atomic_load_n(&r->cmd_head, __ATOMIC_ACQUIRE) ==
           __atomic_load_n(&r->cmd_tail, __ATOMIC_RELAXED)) {
        if (q4_now_ns() - t0 > 2000000000ULL) return NULL;
        struct timespec ts = { 0, 100000 };
        nanosleep(&ts, NULL);
    }
    uint64_t tail = __atomic_load_n(&r->cmd_tail, __ATOMIC_RELAXED);
    q4_cmd_t cmd = r->cmds[tail & Q4_IPC_RING_MASK];
    __atomic_store_n(&r->cmd_tail, tail + 1ULL, __ATOMIC_RELEASE);
    atomic_store_explicit(&a->seen_cmd, true, memory_order_release);

    /* Simulate CDSP executing OP=19 commit + 5L DFlash-2 draft while host runs SSE */
    struct timespec dts = { (time_t)(a->delay_ms / 1000u),
                            (long)((a->delay_ms % 1000u) * 1000000u) };
    nanosleep(&dts, NULL);

    uint64_t chead = __atomic_load_n(&r->cpl_head, __ATOMIC_RELAXED);
    q4_cpl_t cpl;
    memset(&cpl, 0, sizeof(cpl));
    cpl.seq             = cmd.seq;
    cpl.status          = Q4_OK;
    cpl.n_out           = cmd.draft_steps;
    cpl.flags           = Q4_CPL_FLAG_GREEDY_INLINE;
    cpl.out_seq_len     = cmd.pos_start + (uint32_t)(cmd.arg[0] & 0xFFu);
    cpl.out_df_ctx_len  = cpl.out_seq_len;
    for (uint32_t i = 0u; i < cmd.draft_steps && i < 8u; i++) {
        cpl.greedy_toks[i]     = 100u + i;
        cpl.greedy_top1_f16[i] = 0x3C00u; /* 1.0f */
    }
    r->cpls[chead & Q4_IPC_RING_MASK] = cpl;
    __atomic_store_n(&r->cpl_head, chead + 1ULL, __ATOMIC_RELEASE);
    return NULL;
}

static void test_pillar5_wave_c1_host_unblockers(void) {
    printf("[test] Pillar 5 (Wave C1): Parallel preadv + 4KiB stripes, canary, lookahead, async OP=19...\n");

    /* 1 & 2 & 3. Build a 2-layer x 16-expert temp weight file with 512 KiB experts
     * (large enough for >= 256 KiB small-wave striping AND mixed contiguous + scattered preadv!) */
    char fpath[128];
    snprintf(fpath, sizeof(fpath), "/tmp/q4_wave_c1_%d.bin", (int)getpid());
    const uint32_t n_layers = 2u;
    const uint32_t n_exp    = 16u;
    const uint32_t exp_sz   = 512u * 1024u; /* 512 KiB (128 x 4 KiB pages) */
    const uint32_t gap_sz   = 4096u;        /* 4 KiB gap to break contiguity between singletons */

    int fd = open(fpath, O_RDWR | O_CREAT | O_TRUNC, 0600);
    CHECK(fd >= 0, "[C1] create temp 512 KiB expert weight file");
    if (fd >= 0) {
        q4_expert_loc_t locs[32];
        memset(locs, 0, sizeof(locs));
        uint8_t *wbuf = (uint8_t *)malloc(exp_sz + gap_sz);
        CHECK(wbuf != NULL, "[C1] alloc expert writer buffer");
        if (wbuf) {
            uint64_t off = 0ULL;
            bool w_ok = true;
            for (uint32_t l = 0u; l < n_layers && w_ok; l++) {
                for (uint32_t e = 0u; e < n_exp && w_ok; e++) {
                    const uint32_t k = l * n_exp + e;
                    /* Experts 0,1,2 in each layer are strictly contiguous; 3..15 separated by 4 KiB gaps */
                    if (e >= 3u) off += gap_sz;
                    locs[k].file_offset  = off;
                    locs[k].byte_size    = exp_sz;
                    locs[k].aligned_size = exp_sz;
                    for (uint32_t b = 0u; b < exp_sz; b += 4096u) {
                        uint8_t tag = (uint8_t)((k * 37u + (b >> 12) * 13u + 5u) & 0xFFu);
                        memset(wbuf, tag, 4096u);
                        if (pwrite(fd, wbuf, 4096u, (off_t)(off + b)) != 4096) {
                            w_ok = false;
                            break;
                        }
                    }
                    off += exp_sz;
                }
            }
            CHECK(w_ok, "[C1] wrote 32 x 512 KiB test experts cleanly");
            free(wbuf);
            close(fd);
            fd = -1;

            /* 16 T1 slots = 8 MiB backing (holds 50% of 32 experts -> partial fit!) */
            const size_t t1_bytes = (size_t)16u * exp_sz;
            uint8_t *t1_mem = NULL;
            CHECK(posix_memalign((void **)&t1_mem, 4096u, t1_bytes) == 0 && t1_mem != NULL,
                  "[C1] alloc 16-slot 4KiB-aligned T1 chunk");
            if (t1_mem) {
                memset(t1_mem, 0, t1_bytes);
                q4_rpc_chunk_desc_t ch;
                memset(&ch, 0, sizeof(ch));
                ch.host_ptr   = t1_mem;
                ch.dsp_addr   = 0x10000000ULL;
                ch.size_bytes = t1_bytes;
                ch.dmabuf_fd  = -1;
                ch.region_id  = 1u;

                (void)unsetenv("Q4_NO_DMABUF_SYNC");
                (void)unsetenv("Q4_FORCE_DMABUF_SYNC");
                (void)unsetenv("Q4_IOCOHERENT_CANARY");
                q4_expert_cache_t *ec = q4_ecache_create(fpath, n_layers, n_exp, locs, 0u, &ch, 1u, 8, NULL);
                CHECK(ec != NULL, "[C1] create 8-thread expert cache");
                if (ec) {
                    /* C1-2: Default on Linux host is fail-closed (canary_iocoherent == false) */
                    CHECK(!q4_ecache_is_canary_iocoherent(ec),
                          "[C1-2] Linux host defaults fail-closed (canary_iocoherent=false)");

                    /* C1-1a: Small-wave 2-miss non-contiguous wave -> triggers 4 KiB EC_TASK_UFS_STRIPE! */
                    q4_miss_mailbox_t mb;
                    memset(&mb, 0, sizeof(mb));
                    mb.layer_id = 0u;
                    mb.batch_k  = 1u;
                    mb.n_misses = 2u;
                    mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 4u;
                    mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 7u;
                    __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
                    CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
                          __atomic_load_n(&mb.host_ack_seq, __ATOMIC_ACQUIRE) == 1ULL &&
                          (mb.host_ready_bitmap[0] & 0x3ULL) == 0x3ULL,
                          "[C1-1b] small-wave 2x512KiB cold misses striped across 8T complete cleanly");

                    bool stripe_exact = true;
                    for (uint32_t m = 0u; m < 2u && stripe_exact; m++) {
                        uint64_t dva = mb.entries[m].slot_dsp_vaddr;
                        if (dva < ch.dsp_addr || dva >= ch.dsp_addr + t1_bytes) {
                            stripe_exact = false; break;
                        }
                        const uint8_t *slot_p = t1_mem + (size_t)(dva - ch.dsp_addr);
                        const uint32_t k = mb.entries[m].expert_id;
                        for (uint32_t b = 0u; b < exp_sz; b += 4096u) {
                            uint8_t want = (uint8_t)((k * 37u + (b >> 12) * 13u + 5u) & 0xFFu);
                            if (slot_p[b] != want || slot_p[b + 4095u] != want) {
                                stripe_exact = false;
                                break;
                            }
                        }
                    }
                    CHECK(stripe_exact,
                          "[C1-1b] 4 KiB-striped cold expert payloads are 100% bit-exact across all 128 pages");

                    /* C1-1b: Mixed wave (3 contiguous experts {0,1,2} + 5 scattered {5,6,8,9,10}) ->
                     * runs 1 parallel EC_TASK_UFS_PREADV_RUN + 5 parallel singletons across 8T! */
                    memset(&mb, 0, sizeof(mb));
                    mb.layer_id = 0u;
                    mb.batch_k  = 1u;
                    mb.n_misses = 8u;
                    const uint16_t mix_eids[8] = { 2u, 9u, 0u, 5u, 1u, 10u, 6u, 8u };
                    for (uint32_t i = 0u; i < 8u; i++) {
                        mb.entries[i].layer_id  = 0u;
                        mb.entries[i].expert_id = mix_eids[i];
                    }
                    __atomic_store_n(&mb.dsp_req_seq, 2ULL, __ATOMIC_RELEASE);
                    CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
                          __atomic_load_n(&mb.host_ack_seq, __ATOMIC_ACQUIRE) == 2ULL &&
                          (mb.host_ready_bitmap[0] & 0xFFULL) == 0xFFULL,
                          "[C1-1a] mixed contiguous+scattered 8-miss wave completes in parallel");

                    bool mix_exact = true;
                    for (uint32_t i = 0u; i < 8u && mix_exact; i++) {
                        uint64_t dva = mb.entries[i].slot_dsp_vaddr;
                        if (dva < ch.dsp_addr || dva >= ch.dsp_addr + t1_bytes) {
                            mix_exact = false; break;
                        }
                        const uint8_t *slot_p = t1_mem + (size_t)(dva - ch.dsp_addr);
                        const uint32_t k = mix_eids[i];
                        for (uint32_t b = 0u; b < exp_sz; b += 4096u) {
                            uint8_t want = (uint8_t)((k * 37u + (b >> 12) * 13u + 5u) & 0xFFu);
                            if (slot_p[b] != want || slot_p[b + 4095u] != want) {
                                mix_exact = false; break;
                            }
                        }
                    }
                    q4_ecache_v41_policy_stats_t vst;
                    q4_ecache_get_v41_policy_stats(ec, &vst);
                    CHECK(mix_exact && vst.preadv_runs >= 1ULL && vst.preadv_syscalls_saved >= 2ULL,
                          "[C1-1a] parallel EC_TASK_UFS_PREADV_RUN coalesced {0,1,2} (2 syscalls saved) bit-exact");

                    /* C1-3a: Bind lookahead and verify [SILICON-P1] 8 GB T2=0 gate-OFF vs T2>0 live dispatch */
                    q4_moe_lookahead_t *la = q4_moe_lookahead_create(NULL);
                    CHECK(la != NULL, "[C1-3a] create q4_moe_lookahead_t");
                    if (la) {
                        q4_ecache_bind_lookahead(ec, la);
                        /* Without Tier-2 (t2_total == 0u, 8 GB T2=0 mode): mailbox MUST keep
                         * all_hit_lookahead gated OFF so 6-slot d05_stg is never thrashed! */
                        memset(&mb, 0, sizeof(mb));
                        mb.layer_id = 0u;
                        mb.batch_k  = 1u;
                        mb.n_misses = 2u;
                        mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 11u;
                        mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 12u;
                        __atomic_store_n(&mb.dsp_req_seq, 9ULL, __ATOMIC_RELEASE);
                        (void)q4_ecache_serve_mailbox(ec, &mb);
                        q4_ecache_drain_prefetch(ec);
                        q4_ml_pred_stats_t lst0;
                        q4_moe_lookahead_get_stats(la, &lst0);
                        CHECK(lst0.observations == 1ULL && lst0.predictions_issued == 0ULL,
                              "[C1-3a] 8 GB T2=0 keeps online observe active while gating prefetch dispatch OFF (0 d05_stg thrash)");

                        /* With Tier-2 attached (t2_total > 0u): mailbox dispatches lookahead once/wave! */
                        const size_t t2_bytes = (size_t)8u * exp_sz;
                        uint8_t *t2_mem = NULL;
                        CHECK(posix_memalign((void **)&t2_mem, 4096u, t2_bytes) == 0 && t2_mem != NULL,
                              "[C1-3a] alloc 8-slot T2 chunk for lookahead dispatch test");
                        if (t2_mem) {
                            memset(t2_mem, 0, t2_bytes);
                            q4_rpc_chunk_desc_t t2_ch;
                            memset(&t2_ch, 0, sizeof(t2_ch));
                            t2_ch.host_ptr   = t2_mem;
                            t2_ch.dsp_addr   = 0x18000000ULL;
                            t2_ch.size_bytes = t2_bytes;
                            t2_ch.dmabuf_fd  = -1;
                            t2_ch.region_id  = 2u;
                            uint32_t t2_slots_n = q4_ecache_attach_tier2(ec, &t2_ch, 1u);
                            CHECK(t2_slots_n >= 8u, "[C1-3a] attached Tier-2 slots for lookahead");
                            for (uint32_t pass = 0u; pass < 3u; pass++) {
                                memset(&mb, 0, sizeof(mb));
                                mb.layer_id = 0u;
                                mb.batch_k  = 1u;
                                mb.n_misses = 2u;
                                mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 11u;
                                mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 12u;
                                __atomic_store_n(&mb.dsp_req_seq, 10ULL + pass * 2ULL, __ATOMIC_RELEASE);
                                (void)q4_ecache_serve_mailbox(ec, &mb);

                                memset(&mb, 0, sizeof(mb));
                                mb.layer_id = 1u;
                                mb.batch_k  = 1u;
                                mb.n_misses = 2u;
                                mb.entries[0].layer_id = 1u; mb.entries[0].expert_id = 13u;
                                mb.entries[1].layer_id = 1u; mb.entries[1].expert_id = 14u;
                                __atomic_store_n(&mb.dsp_req_seq, 11ULL + pass * 2ULL, __ATOMIC_RELEASE);
                                (void)q4_ecache_serve_mailbox(ec, &mb);
                            }
                            q4_ecache_drain_prefetch(ec);
                            q4_ml_pred_stats_t lst;
                            q4_moe_lookahead_get_stats(la, &lst);
                            CHECK(lst.observations == 7ULL && lst.predictions_issued >= 1ULL,
                                  "[C1-3a] T2>0 live mailbox dispatches lookahead once/wave (7 obs, >=1 pred, 0 double-obs)");

                            /* C1-3b: When 6-slot d05_stg is attached and has < 4 free slots (3 occupied),
                             * serve_mailbox MUST throttle lookahead prefetch OFF to preserve active D0.5 slots! */
                            const uint64_t pred_before = lst.predictions_issued;
                            const size_t stg_bytes = (size_t)Q4_D05_STAGING_SLOTS * exp_sz;
                            uint8_t *stg_mem = NULL;
                            if (posix_memalign((void **)&stg_mem, 4096u, stg_bytes) == 0 && stg_mem != NULL) {
                                memset(stg_mem, 0, stg_bytes);
                                q4_rpc_chunk_desc_t stg_ch;
                                memset(&stg_ch, 0, sizeof(stg_ch));
                                stg_ch.host_ptr   = stg_mem;
                                stg_ch.dsp_addr   = 0x1C000000ULL;
                                stg_ch.size_bytes = stg_bytes;
                                stg_ch.dmabuf_fd  = -1;
                                stg_ch.region_id  = 3u;
                                uint32_t n_stg = q4_ecache_attach_d05_staging(ec, &stg_ch);
                                const uint16_t d05_eids[3] = { 1u, 2u, 3u };
                                uint32_t enq_d05 = q4_ecache_d05_enqueue(ec, 1u, d05_eids, 3u);
                                q4_ecache_drain_prefetch(ec);
                                memset(&mb, 0, sizeof(mb));
                                mb.layer_id = 0u;
                                mb.batch_k  = 1u;
                                mb.n_misses = 2u;
                                mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 11u;
                                mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 12u;
                                __atomic_store_n(&mb.dsp_req_seq, 20ULL, __ATOMIC_RELEASE);
                                (void)q4_ecache_serve_mailbox(ec, &mb);
                                q4_ecache_drain_prefetch(ec);
                                q4_ml_pred_stats_t lst_th;
                                q4_moe_lookahead_get_stats(la, &lst_th);
                                CHECK(n_stg == Q4_D05_STAGING_SLOTS && enq_d05 == 3u &&
                                      lst_th.observations == 8ULL && lst_th.predictions_issued == pred_before,
                                      "[C1-3b] 6-slot d05_stg with <4 free slots throttles mailbox lookahead prefetch OFF");
                                q4_ecache_bind_lookahead(ec, NULL);
                                q4_moe_lookahead_destroy(la);
                                la = NULL;
                                q4_ecache_destroy(ec);
                                ec = NULL;
                                free(stg_mem);
                            }
                        }
                        if (ec) {
                            q4_ecache_bind_lookahead(ec, NULL);
                            q4_ecache_destroy(ec);
                            ec = NULL;
                        }
                        if (la) q4_moe_lookahead_destroy(la);
                        free(t2_mem);
                    }
                    if (ec) q4_ecache_destroy(ec);
                }

                /* C1-2b [P2]: Verify [q4:perf] formats iocoherent_nosync=ON(auto_canary) cleanly */
                {
                    q4_perf_state_t ps;
                    q4_perf_state_init(&ps, Q4_PERF_PILLAR_LLM, true);
                    q4_perf_state_set(&ps, Q4_PERF_HMX_MOE, Q4_PERF_ON);
                    q4_perf_state_set(&ps, Q4_PERF_HMX_DENSE, Q4_PERF_ON);
                    q4_perf_state_set(&ps, Q4_PERF_HVX_PLAIN8, Q4_PERF_ON);
                    q4_perf_state_set(&ps, Q4_PERF_IOCOHERENT_NOSYNC, Q4_PERF_ON_AUTO_CANARY);
                    char pline[512];
                    CHECK(q4_perf_state_format_line(&ps, pline, sizeof(pline)) > 0u &&
                          strstr(pline, "iocoherent_nosync=ON(auto_canary)") != NULL &&
                          !q4_perf_state_has_unexpected_slowpath(&ps) &&
                          q4_perf_state_emit_and_check(&ps, NULL) == 0,
                          "[C1-2b] [q4:perf] formats iocoherent_nosync=ON(auto_canary) & passes strict");
                }

                /* C1-2: Verify Q4_NO_DMABUF_SYNC=1 sets canary_iocoherent & Q4_FORCE_DMABUF_SYNC=1 fails closed */
                (void)setenv("Q4_NO_DMABUF_SYNC", "1", 1);
                (void)unsetenv("Q4_FORCE_DMABUF_SYNC");
                (void)unsetenv("Q4_IOCOHERENT_CANARY");
                q4_expert_cache_t *ec_nc = q4_ecache_create(fpath, n_layers, n_exp, locs, 0u, &ch, 1u, 2, NULL);
                CHECK(ec_nc != NULL && q4_ecache_is_canary_iocoherent(ec_nc) &&
                      !q4_ecache_is_dmabuf_sync_enabled(ec_nc),
                      "[C1-2] Q4_NO_DMABUF_SYNC=1 marks canary_iocoherent=true & disables dmabuf sync");
                if (ec_nc) q4_ecache_destroy(ec_nc);

                (void)setenv("Q4_FORCE_DMABUF_SYNC", "1", 1);
                q4_expert_cache_t *ec_fc = q4_ecache_create(fpath, n_layers, n_exp, locs, 0u, &ch, 1u, 2, NULL);
                CHECK(ec_fc != NULL && !q4_ecache_is_canary_iocoherent(ec_fc) &&
                      q4_ecache_is_dmabuf_sync_enabled(ec_fc),
                      "[C1-2] Q4_FORCE_DMABUF_SYNC=1 fails closed over Q4_NO_DMABUF_SYNC=1");
                if (ec_fc) q4_ecache_destroy(ec_fc);
                (void)unsetenv("Q4_FORCE_DMABUF_SYNC");
                (void)unsetenv("Q4_NO_DMABUF_SYNC");

                free(t1_mem);
            }
        }
        if (fd >= 0) close(fd);
        (void)unlink(fpath);
    }

    /* C1-1c [P2-2]: EC_TASK_UFS_STRIPE short-read / EOF error path must complete cleanly (no hang!) */
    {
        char epath[128];
        snprintf(epath, sizeof(epath), "/tmp/q4_wave_c1_err_%d.bin", (int)getpid());
        int efd = open(epath, O_RDWR | O_CREAT | O_TRUNC, 0600);
        CHECK(efd >= 0, "[C1-1c] create truncated file for stripe error test");
        if (efd >= 0) {
            uint8_t pg[4096];
            memset(pg, 0xAB, sizeof(pg));
            CHECK(pwrite(efd, pg, sizeof(pg), 0) == 4096, "[C1-1c] write 4 KiB truncated file");
            close(efd);

            q4_expert_loc_t eloc;
            memset(&eloc, 0, sizeof(eloc));
            eloc.file_offset  = 0ULL;
            eloc.byte_size    = 512u * 1024u; /* 512 KiB > 4 KiB file -> guaranteed stripe short-read! */
            eloc.aligned_size = 512u * 1024u;

            uint8_t *emem = NULL;
            CHECK(posix_memalign((void **)&emem, 4096u, 512u * 1024u) == 0 && emem != NULL,
                  "[C1-1c] alloc 512 KiB slot for stripe error test");
            if (emem) {
                q4_rpc_chunk_desc_t ech;
                memset(&ech, 0, sizeof(ech));
                ech.host_ptr   = emem;
                ech.dsp_addr   = 0x20000000ULL;
                ech.size_bytes = 512u * 1024u;
                ech.dmabuf_fd  = -1;
                ech.region_id  = 1u;
                q4_expert_cache_t *eec = q4_ecache_create(epath, 1u, 1u, &eloc, 0u, &ech, 1u, 8, NULL);
                CHECK(eec != NULL, "[C1-1c] create 8T cache for stripe error test");
                if (eec) {
                    q4_miss_mailbox_t emb;
                    memset(&emb, 0, sizeof(emb));
                    emb.layer_id = 0u;
                    emb.batch_k  = 1u;
                    emb.n_misses = 1u;
                    emb.entries[0].layer_id  = 0u;
                    emb.entries[0].expert_id = 0u;
                    __atomic_store_n(&emb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
                    int mrc = q4_ecache_serve_mailbox(eec, &emb);
                    CHECK(mrc != 0 &&
                          __atomic_load_n(&emb.host_ack_seq, __ATOMIC_ACQUIRE) == 1ULL &&
                          __atomic_load_n(&emb.host_err_count, __ATOMIC_ACQUIRE) == 1u &&
                          emb.host_ready_bitmap[0] == 0ULL,
                          "[C1-1c] EC_TASK_UFS_STRIPE short-read reports host_err_count=1 & advances ack cleanly (0 hang)");
                    q4_ecache_destroy(eec);
                }
                free(emem);
            }
            (void)unlink(epath);
        }
    }

    /* C1-3b: Verify q4_cecar_env_explicitly_disabled & q4_cecar_cfg_from_env OFF default */
    (void)unsetenv("Q4_CECAR_MODE");
    q4_cecar_cfg_t ccfg;
    CHECK(!q4_cecar_env_explicitly_disabled() && !q4_cecar_cfg_from_env(&ccfg) &&
          ccfg.mode == Q4_CECAR_OFF,
          "[C1-3b] unset Q4_CECAR_MODE keeps q4_cecar_cfg_from_env OFF and allows 8GB host PD-LRU");
    (void)setenv("Q4_CECAR_MODE", "0", 1);
    CHECK(q4_cecar_env_explicitly_disabled() && !q4_cecar_cfg_from_env(&ccfg),
          "[C1-3b] Q4_CECAR_MODE=0 explicitly disables auto host PD-LRU");
    (void)unsetenv("Q4_CECAR_MODE");

    /* C1-4a: Split async IPC ring submit/wait overlaps host work while simulated DSP runs OP=19 */
    q4_ipc_ring_t *ring = NULL;
    if (posix_memalign((void **)&ring, 128u, sizeof(q4_ipc_ring_t)) != 0) ring = NULL;
    if (ring) memset(ring, 0, sizeof(*ring));
    CHECK(ring != NULL, "[C1-4a] alloc loopback q4_ipc_ring_t");
    if (ring) {
        c1_ring_dsp_arg_t darg;
        darg.ring     = ring;
        darg.delay_ms = 20u;
        atomic_init(&darg.seen_cmd, false);
        pthread_t th;
        CHECK(pthread_create(&th, NULL, c1_mock_dsp_op19_worker, &darg) == 0,
              "[C1-4a] spawn mock DSP OP=19 thread");

        q4_cmd_t cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.opcode      = Q4_OP_SPEC_COMMIT_AND_DRAFT;
        cmd.pos_start   = 64u;
        cmd.draft_steps = 4u;
        cmd.arg[0]      = 3ULL;

        uint64_t seq = 0ULL;
        const uint64_t t_sub0 = q4_now_ns();
        int src = q4_ipc_ring_submit_async(ring, &cmd, NULL, NULL, NULL, 2000u, &seq);
        const uint64_t sub_ns = q4_now_ns() - t_sub0;

        /* Do concurrent host work while DSP thread sleeps 20 ms */
        volatile uint64_t host_acc = 0ULL;
        for (uint32_t i = 0u; i < 4096u; i++) host_acc += (uint64_t)i * 3ULL;
        (void)host_acc;

        q4_cpl_t cpl;
        memset(&cpl, 0, sizeof(cpl));
        int wrc = q4_ipc_ring_wait_completion_full(ring, NULL, NULL, NULL, seq, cmd.opcode,
                                                   &cpl, NULL, NULL, NULL, 2000u);
        pthread_join(th, NULL);
        CHECK(src == Q4_OK && seq == 1ULL && sub_ns < 10000000ULL &&
              wrc == Q4_OK && cpl.seq == seq && cpl.n_out == 4u &&
              cpl.greedy_toks[0] == 100u && cpl.greedy_toks[3] == 103u &&
              atomic_load_explicit(&darg.seen_cmd, memory_order_acquire),
              "[C1-4a] q4_ipc_ring_submit_async returns non-blocking (<10ms) and wait harvests exact OP=19 cpl");

        /* C1-4c [P1-1a/P2-2]: Abort firing while OP=19 is in-flight must still drain completion
         * cleanly via abort_flag=NULL (0 orphaned cpl on SPSC ring, abort_miss_wait stays 0!) */
        darg.delay_ms = 20u;
        atomic_store_explicit(&darg.seen_cmd, false, memory_order_relaxed);
        CHECK(pthread_create(&th, NULL, c1_mock_dsp_op19_worker, &darg) == 0,
              "[C1-4c] spawn mock DSP OP=19 thread for abort-drain test");
        uint64_t seq2 = 0ULL;
        int src2 = q4_ipc_ring_submit_async(ring, &cmd, NULL, NULL, NULL, 2000u, &seq2);
        _Atomic bool sim_abort;
        atomic_init(&sim_abort, true);
        /* Drain passes NULL abort_flag (exact behavior of q4_engine_dflash2_commit_and_draft_astra_end) */
        q4_cpl_t cpl2;
        memset(&cpl2, 0, sizeof(cpl2));
        int wrc2 = q4_ipc_ring_wait_completion_full(ring, NULL, NULL, NULL, seq2, cmd.opcode,
                                                    &cpl2, NULL, NULL, NULL, 2000u);
        pthread_join(th, NULL);
        CHECK(src2 == Q4_OK && seq2 == 2ULL && atomic_load_explicit(&sim_abort, memory_order_relaxed) &&
              wrc2 == Q4_OK && cpl2.seq == seq2 &&
              __atomic_load_n(&ring->abort_miss_wait, __ATOMIC_ACQUIRE) == 0u &&
              __atomic_load_n(&ring->cpl_tail, __ATOMIC_ACQUIRE) ==
              __atomic_load_n(&ring->cpl_head, __ATOMIC_ACQUIRE),
              "[C1-4c] in-flight OP=19 drain ignores abort_flag, retires cpl cleanly & leaves abort_miss_wait=0");
        free(ring);
    }

    /* C1-4b + C1-4d [P1-1b/c]: Async OP=19 begin/end fallback + quiescent/shrink flag + #432 early cb abort */
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    ecfg.max_context  = 256u;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL && !q4_engine_dflash2_commit_and_draft_astra_can_async(eng) &&
          q4_engine_is_dsp_quiescent(eng) && !q4_engine_has_deferred_shrink_pending(eng),
          "[C1-4b] CPU-ref engine reports can_async=false, dsp_quiescent=true, shrink_pending=false");
    if (eng) {
        q4_engine_set_deferred_shrink_pending(eng, true);
        CHECK(q4_engine_has_deferred_shrink_pending(eng),
              "[C1-4d] deferred_shrink_pending flag toggles cleanly for mid-stream shrink deferral");
        q4_engine_set_deferred_shrink_pending(eng, false);

        q4_spec_async_op19_t aop;
        int32_t t1[8] = {0};
        float   p1[8] = {0};
        uint32_t nd = 0u;
        bool ht2 = false, ha = false, uf = false;
        int brc = q4_engine_dflash2_commit_and_draft_astra_begin(
            eng, 1u, 1u, 0u, 10, 3u, false, false, NULL, false, false,
            t1, NULL, p1, NULL, NULL, &aop);
        int erc = (brc == 0)
                ? q4_engine_dflash2_commit_and_draft_astra_end(
                      eng, &aop, t1, NULL, p1, NULL, NULL, &nd, &ht2, &ha, &uf)
                : -1;
        CHECK(brc == 0 && erc == 0 && nd == 3u && !aop.in_flight,
              "[C1-4b] begin/end fallback executes synchronously with exact 3 drafted tokens");
        q4_engine_close(eng);
    }
}

int main(void) {
    printf("=== test_v42_8gb_ufs_hopt (v4.2 8 GB UFS Streaming & H-OPT SOTA Suite) ===\n");
    test_pillar1_hkv45_tls_mmap_pool();
    test_pillar2_zero_io_prefill_harvest();
    test_pillar3_floor_ladder_urgent();
    test_pillar4_hopt_and_calibrated_lattice();
    test_pillar5_wave_c1_host_unblockers();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
