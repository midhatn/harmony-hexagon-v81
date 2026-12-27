/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v41_gap6_live_cecar_ace.c - Live GAP-6 CECAR + PD-LRU + ACE Eq. 4
 *   End-to-End Host Cache, Bridge, DSP/Host-Ref, HTTP Diagnostics & TSan Suite
 *
 * Proves:
 *   1. Live expert_cache (T1 SLRU + SM8850 DMA40 unified mailbox) with Q4AC GSP
 *      priors: cecar_hits > 0, cecar_evictions_saved > 0, pdlru_promotions > 0,
 *      and strictly positive hit-rate & UFS reduction over baseline plain LRU on
 *      skewed Zipf + layer-correlated Arabic/Code traces with burst cold scans!
 *   2. Q4_CECAR_MODE=0 / Q4_ACE_SKIP=0 / 16 GB full-resident invariant:
 *      0 overhead, 0 skips, 0 reroutes, and 0-ULP bit-identical baseline output.
 *   3. Live q4_engine_t bridge + Q4_OP_SET_MOE_POLICY + dsp/moe_fused.c
 *      (real q4_moe_layer_forward under Q4_USE_DSP_HOST_REF):
 *      - OFF & 16 GB pinned -> memcmp == 0 (0-ULP exact!)
 *      - CECAR fixed & PD-LRU -> live DSP cecar_hits > 0, COLD top-1 preserved,
 *        online pi_t adaptation, exact chdr->reserved[16..55] mirror parity
 *      - ACE Eq. 4 -> live ace_experts_skipped > 0, ace_ufs_bytes_saved > 0,
 *        cold expert loads strictly reduced, top-4 & RAM hits NEVER skipped,
 *        entropy / top-4 mass / Arabic hard-disable / NO_SKIP guards enforced
 *      - Fail-closed negative validation on corrupt CRC32 / magic / NaN / bounds
 *   4. Live HTTP loopback GET /v1/harmony/diagnostics & GET /api/stats exposing
 *      live cecar_hits, cecar_evictions_saved, pdlru_promotions,
 *      ace_experts_skipped, ace_ufs_bytes_saved, moe_policy, cache, flashadapter_kv.
 *   5. Multi-threaded TSan stress on concurrent cache + telemetry + diagnostics.
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include "q4_runtime.h"
#include "q4_8gb_stream.h"
#include "q4_8gb_ace_skip.h"
#include "q4_moe_lookahead.h"
#include "q4_ipc.h"

#if defined(Q4_USE_DSP_HOST_REF)
#include "q4_dsp_internal.h"
#endif

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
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

static uint64_t g6_rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

/* Build a temporary aligned dummy model file on /tmp */
static int g6_create_dummy_file(char *out_path, size_t cap,
                                uint32_t n_layers, uint32_t n_exp,
                                uint32_t exp_bytes, q4_expert_loc_t **out_locs) {
    snprintf(out_path, cap, "/tmp/q4_gap6_exp_%d_%llu.bin",
             (int)getpid(), (unsigned long long)(uintptr_t)out_locs);
    const uint64_t total_exp = (uint64_t)n_layers * (uint64_t)n_exp;
    const size_t file_bytes  = (size_t)(total_exp * (uint64_t)exp_bytes);
    int fd = open(out_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) return -1;
    uint8_t *blk = (uint8_t *)calloc(1u, exp_bytes);
    if (!blk) { close(fd); (void)unlink(out_path); return -1; }
    for (uint64_t k = 0ULL; k < total_exp; ++k) {
        blk[0] = (uint8_t)(k & 0xFFu);
        blk[1] = (uint8_t)((k >> 8) & 0xFFu);
        blk[2] = 0xA5u;
        blk[3] = 0x5Au;
        ssize_t w = pwrite(fd, blk, exp_bytes, (off_t)(k * (uint64_t)exp_bytes));
        if (w != (ssize_t)exp_bytes) {
            free(blk);
            close(fd);
            (void)unlink(out_path);
            return -1;
        }
    }
    free(blk);
    close(fd);
    (void)file_bytes;

    q4_expert_loc_t *locs = (q4_expert_loc_t *)calloc((size_t)total_exp, sizeof(q4_expert_loc_t));
    if (!locs) { (void)unlink(out_path); return -1; }
    for (uint64_t k = 0ULL; k < total_exp; ++k) {
        locs[k].file_offset  = k * (uint64_t)exp_bytes;
        locs[k].byte_size    = exp_bytes;
        locs[k].aligned_size = exp_bytes;
    }
    *out_locs = locs;
    return 0;
}

/* Load real calibrated Q4AC file if provided via argv/env, else build deterministic
 * calibrated Q4AC matching production dynamic range (hot experts e < 12 high GSP,
 * cold noise tail e >= 32 low GSP) and write it to out_q4ac_path. */
static int g6_prepare_ace_ctx(const char *opt_real_q4ac_path,
                              q4_ace_ctx_t *out_ctx,
                              char *out_tmp_q4ac_path,
                              size_t path_cap,
                              bool *out_used_real) {
    if (out_used_real) *out_used_real = false;
    if (out_tmp_q4ac_path && path_cap > 0u) out_tmp_q4ac_path[0] = '\0';

    q4_ace_cfg_t preset;
    q4_ace_cfg_real_qwen4_preset(&preset, true);

    if (opt_real_q4ac_path && opt_real_q4ac_path[0]) {
        if (q4_ace_ctx_load_file_verified(out_ctx, opt_real_q4ac_path, NULL, &preset) == Q4_ACE_OK) {
            if (out_used_real) *out_used_real = true;
            if (out_tmp_q4ac_path && path_cap > 0u) {
                snprintf(out_tmp_q4ac_path, path_cap, "%s", opt_real_q4ac_path);
            }
            return 0;
        }
    }

    if (q4_ace_ctx_init_uniform(out_ctx, &preset) != Q4_ACE_OK) return -1;
    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; ++l) {
        (void)q4_ace_set_layer_thresh(out_ctx, l, 0.702448f);
        for (uint32_t e = 0u; e < Q4_ACE_NUM_EXPERTS; ++e) {
            float g = 0.55f;
            if (e < 8u)       g = 5.50f + 0.50f * (float)(7u - e); /* Core Zipf hot anchors */
            else if (e < 16u) g = 2.40f - 0.12f * (float)(e - 8u); /* Warm domain experts */
            else if (e < 40u) g = 1.00f;
            else              g = 0.40f;                           /* Cold low-saliency tail */
            (void)q4_ace_set_gsp_f32(out_ctx, l, e, g);
        }
    }

    if (out_tmp_q4ac_path && path_cap > 0u) {
        uint8_t blob[Q4_ACE_FILE_BYTES];
        if (q4_ace_ctx_serialize_buf(out_ctx, blob, sizeof(blob)) != Q4_ACE_OK) return -1;
        snprintf(out_tmp_q4ac_path, path_cap, "/tmp/q4_gap6_synth_%d.q4ac", (int)getpid());
        int fd = open(out_tmp_q4ac_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
        if (fd < 0) return -1;
        ssize_t w = write(fd, blob, sizeof(blob));
        close(fd);
        if (w != (ssize_t)sizeof(blob)) {
            (void)unlink(out_tmp_q4ac_path);
            return -1;
        }
    }
    return 0;
}

/* =========================================================================
 * Suite 1: Live expert_cache (T1 SLRU + SM8850 DMA40 Unified) A/B Replay
 * ========================================================================= */
typedef struct g6_trace_step {
    uint16_t layer;
    uint16_t eids[8];
} g6_trace_step_t;

static void g6_build_zipf_arabic_code_trace(g6_trace_step_t *steps,
                                            uint32_t n_steps,
                                            uint32_t n_layers,
                                            const q4_ace_ctx_t *ace_ctx) {
    /* For each layer, identify the top-12 highest-GSP hot core experts (reflects real
     * Arabic + Code routing correlation where high-GSP experts are also frequently active) */
    uint16_t hot_pool[8][12];
    uint16_t cold_pool[8][128];
    uint32_t cold_cnt[8];
    for (uint32_t l = 0u; l < n_layers; ++l) {
        bool taken[256];
        memset(taken, 0, sizeof(taken));
        for (uint32_t k = 0u; k < 12u; ++k) {
            float best = -1.0f;
            uint16_t best_e = (uint16_t)k;
            for (uint32_t e = 0u; e < 256u; ++e) {
                if (taken[e]) continue;
                float g = ace_ctx ? q4_ace_get_gsp(ace_ctx, l, e) : (float)(256u - e);
                if (g > best) { best = g; best_e = (uint16_t)e; }
            }
            hot_pool[l][k] = best_e;
            taken[best_e]  = true;
        }
        cold_cnt[l] = 0u;
        for (uint32_t e = 0u; e < 256u && cold_cnt[l] < 128u; ++e) {
            if (!taken[e]) cold_pool[l][cold_cnt[l]++] = (uint16_t)e;
        }
    }

    uint64_t rng = 0x517cc1b727220a95ULL;
    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t l = s % n_layers;
        steps[s].layer = (uint16_t)l;
        const uint32_t cycle = (s / n_layers) % 10u;
        bool used[256];
        memset(used, 0, sizeof(used));
        uint32_t out_n = 0u;

        if (cycle == 5u || cycle == 6u) {
            /* Cold-tail burst scan (simulates prefill/rare-domain burst that thrashes plain LRU!) */
            uint32_t base = (uint32_t)(g6_rng_next(&rng) % (cold_cnt[l] - 8u));
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint16_t e = cold_pool[l][(base + i) % cold_cnt[l]];
                steps[s].eids[out_n++] = e;
                used[e] = true;
            }
        } else {
            /* Zipf hot core (6 correlated core experts + 2 cold tail draws) */
            const uint32_t shift = (cycle & 1u) ? 4u : 0u;
            for (uint32_t i = 0u; i < 6u; ++i) {
                uint16_t e = hot_pool[l][(shift + i) % 10u];
                if (!used[e]) {
                    steps[s].eids[out_n++] = e;
                    used[e] = true;
                }
            }
            while (out_n < 8u) {
                uint16_t e = cold_pool[l][(uint32_t)(g6_rng_next(&rng) % cold_cnt[l])];
                if (!used[e]) {
                    steps[s].eids[out_n++] = e;
                    used[e] = true;
                }
            }
        }
    }
}

static void run_ecache_trace(const char *fpath,
                             const q4_expert_loc_t *locs,
                             uint32_t n_layers,
                             uint32_t exp_bytes,
                             uint32_t t1_slots,
                             uint32_t t2_slots,
                             bool use_dma40,
                             bool enable_cecar,
                             const q4_ace_ctx_t *ace_ctx,
                             const g6_trace_step_t *steps,
                             uint32_t n_steps,
                             q4_expert_cache_stats_t *out_ecs,
                             q4_ecache_v41_policy_stats_t *out_vps) {
    void *t1_mem = NULL;
    void *t2_mem = NULL;
    const size_t t1_bytes = (size_t)t1_slots * (size_t)exp_bytes;
    const size_t t2_bytes = (size_t)t2_slots * (size_t)exp_bytes;
    CHECK(posix_memalign(&t1_mem, 4096u, t1_bytes) == 0 && t1_mem != NULL, "alloc T1 slab");
    memset(t1_mem, 0, t1_bytes);

    q4_rpc_chunk_desc_t t1_ch;
    memset(&t1_ch, 0, sizeof(t1_ch));
    t1_ch.host_ptr   = (uint8_t *)t1_mem;
    t1_ch.dsp_addr   = (uint64_t)(uintptr_t)t1_mem;
    t1_ch.size_bytes = t1_bytes;
    t1_ch.dmabuf_fd  = -1;

    q4_expert_cache_t *ec = q4_ecache_create(fpath, n_layers, 256u, locs, exp_bytes,
                                             &t1_ch, 1u, 1, NULL);
    CHECK(ec != NULL, "q4_ecache_create succeeded");

    q4_exp_cache_hdr_t *sh_hdr = NULL;
    uint32_t *sh_lu = NULL;
    q4_exp_slot_t *sh_slots = NULL;

    if (use_dma40 && t2_slots > 0u) {
        CHECK(posix_memalign(&t2_mem, 4096u, t2_bytes) == 0 && t2_mem != NULL, "alloc T2 dma40 slab");
        memset(t2_mem, 0, t2_bytes);
        q4_ecache_set_tier2_mode(ec, Q4_T2_DMA40);
        q4_rpc_chunk_desc_t t2_ch;
        memset(&t2_ch, 0, sizeof(t2_ch));
        t2_ch.host_ptr   = (uint8_t *)t2_mem;
        t2_ch.dsp_addr   = (1ULL << 34) + (uint64_t)(uintptr_t)t2_mem; /* 40-bit VA */
        t2_ch.size_bytes = t2_bytes;
        t2_ch.dmabuf_fd  = -1;
        uint32_t attached = q4_ecache_attach_tier2(ec, &t2_ch, 1u);
        CHECK(attached == t2_slots, "DMA40 T2 slots attached");

        const uint32_t tot_sh = q4_ecache_shared_slot_count(ec);
        CHECK(posix_memalign((void **)&sh_hdr, 128u, sizeof(q4_exp_cache_hdr_t)) == 0, "alloc sh_hdr");
        memset(sh_hdr, 0, sizeof(q4_exp_cache_hdr_t));
        sh_hdr->magic               = 0x43584534u;
        sh_hdr->max_slots           = tot_sh;
        sh_hdr->n_layers_indexed    = n_layers;
        sh_hdr->n_experts_per_layer = 256u;
        sh_lu    = (uint32_t *)calloc((size_t)n_layers * 256u, sizeof(uint32_t));
        sh_slots = (q4_exp_slot_t *)calloc(tot_sh, sizeof(q4_exp_slot_t));
        q4_ecache_bind_shared_table(ec, sh_hdr, sh_lu, sh_slots);
    }

    q4_moe_lookahead_t *la = NULL;
    if (enable_cecar) {
        la = q4_moe_lookahead_create(NULL);
        if (la) q4_ecache_bind_lookahead(ec, la);
        if (ace_ctx) CHECK(q4_ecache_bind_ace_gsp(ec, ace_ctx) == 0, "q4_ecache_bind_ace_gsp ok");
        q4_cecar_cfg_t ccfg;
        q4_cecar_cfg_pdlru(&ccfg, Q4_CECAR_PDLRU_KAPPA25);
        q4_ecache_set_cecar_cfg(ec, &ccfg);
    } else {
        /* Explicit Q4_CECAR_MODE=0 / plain LRU baseline */
        q4_cecar_cfg_t coff;
        q4_cecar_cfg_default(&coff);
        q4_ecache_set_cecar_cfg(ec, &coff);
        q4_ecache_set_flashmoe_enabled(ec, false);
        q4_ecache_set_adapmoe_enabled(ec, false);
    }

    if (use_dma40 && sh_lu != NULL) {
        q4_miss_mailbox_t mb;
        memset(&mb, 0, sizeof(mb));
        uint64_t req_seq = 0ULL;
        const uint32_t tot_sh = q4_ecache_shared_slot_count(ec);
        for (uint32_t s = 0u; s < n_steps; ++s) {
            const uint32_t l = steps[s].layer;
            uint32_t nm = 0u;
            uint32_t nh = 0u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint16_t eid = steps[s].eids[i];
                const uint32_t sid = sh_lu[l * 256u + eid];
                if (sid < tot_sh &&
                    sh_slots[sid].state >= Q4_SLOT_READY &&
                    sh_slots[sid].packed_key == q4_pack_expert_key((uint16_t)l, eid)) {
                    nh++;
                } else {
                    mb.entries[nm].layer_id    = (uint16_t)l;
                    mb.entries[nm].expert_id   = eid;
                    mb.entries[nm].file_offset = locs[l * 256u + eid].file_offset;
                    mb.entries[nm].total_bytes = exp_bytes;
                    mb.entries[nm].token_mask_lo = 1u;
                    nm++;
                }
            }
            if (sh_hdr) {
                sh_hdr->total_hits   += nh;
                sh_hdr->total_misses += nm;
            }
            if (nm > 0u) {
                req_seq++;
                mb.layer_id  = l;
                mb.n_misses  = nm;
                mb.n_hits    = nh;
                mb.batch_k   = 1u;
                mb.req_flags = 0u;
                for (uint32_t w = 0u; w < 4u; ++w) {
                    mb.host_ready_bitmap[w]   = 0ULL;
                    mb.host_offload_bitmap[w] = 0ULL;
                }
                mb.dsp_req_seq = req_seq;
                CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "serve_mailbox DMA40 succeeded");
                q4_ecache_release_dma40_pins(ec);
            }
            /* Also exercise prefetch scoring on next layer */
            if (enable_cecar && (s % 4u) == 0u) {
                uint16_t hints[6];
                for (uint32_t h = 0u; h < 6u; ++h) hints[h] = steps[(s + 1u) % n_steps].eids[h];
                (void)q4_ecache_prefetch_layer(ec, (l + 1u) % n_layers, hints, 6u);
            }
        }
    } else {
        q4_expert_dispatch_entry_t entries[8];
        for (uint32_t s = 0u; s < n_steps; ++s) {
            const uint32_t l = steps[s].layer;
            CHECK(q4_ecache_prepare_layer(ec, l, steps[s].eids, 8u, entries) >= 0,
                  "prepare_layer T1 succeeded");
            CHECK(q4_ecache_wait_layer(ec, entries, 8u) == 0, "wait_layer T1 succeeded");
            q4_ecache_release_layer(ec, entries, 8u);
        }
    }

    q4_ecache_get_stats(ec, out_ecs);
    q4_ecache_get_v41_policy_stats(ec, out_vps);

    q4_ecache_destroy(ec);
    if (la) q4_moe_lookahead_destroy(la);
    free(sh_hdr);
    free(sh_lu);
    free(sh_slots);
    free(t2_mem);
    free(t1_mem);
}

static void test_suite1_live_ecache_ab_replay(const q4_ace_ctx_t *ace_ctx, bool used_real) {
    printf("\n=== Suite 1: Live expert_cache (T1 SLRU + DMA40 Unified) CECAR+PD-LRU+GSP A/B (%s Q4AC) ===\n",
           used_real ? "REAL" : "synthetic");
    const uint32_t n_layers  = 4u;
    const uint32_t exp_bytes = 4096u;
    const uint32_t n_steps   = 400u;

    char fpath[256];
    q4_expert_loc_t *locs = NULL;
    CHECK(g6_create_dummy_file(fpath, sizeof(fpath), n_layers, 256u, exp_bytes, &locs) == 0,
          "create aligned dummy expert file");

    g6_trace_step_t *steps = (g6_trace_step_t *)calloc(n_steps, sizeof(g6_trace_step_t));
    CHECK(steps != NULL, "alloc trace steps");
    g6_build_zipf_arabic_code_trace(steps, n_steps, n_layers, ace_ctx);

    /* (A) T1 SLRU A/B: 48 total slots across 4 layers (12 slots/layer -> hot set=10 fits
     *     ONLY if cold-burst scans do not evict hot protected/high-GSP experts!) */
    q4_expert_cache_stats_t t1_base_s, t1_cecar_s;
    q4_ecache_v41_policy_stats_t t1_base_v, t1_cecar_v;
    run_ecache_trace(fpath, locs, n_layers, exp_bytes, 48u, 0u, false, false, NULL,
                     steps, n_steps, &t1_base_s, &t1_base_v);
    run_ecache_trace(fpath, locs, n_layers, exp_bytes, 48u, 0u, false, true, ace_ctx,
                     steps, n_steps, &t1_cecar_s, &t1_cecar_v);

    printf("  [T1 SLRU] LRU baseline: hit=%.2f%% misses=%llu ufs=%.2fMiB | "
           "CECAR+PD-LRU+GSP: hit=%.2f%% misses=%llu ufs=%.2fMiB "
           "(cecar_hits=%llu evict_saved=%llu pdlru_prom=%llu)\n",
           t1_base_s.hit_rate_pct, (unsigned long long)t1_base_s.total_misses,
           (double)t1_base_s.ufs_bytes_read / 1048576.0,
           t1_cecar_s.hit_rate_pct, (unsigned long long)t1_cecar_s.total_misses,
           (double)t1_cecar_s.ufs_bytes_read / 1048576.0,
           (unsigned long long)t1_cecar_v.cecar_hits,
           (unsigned long long)t1_cecar_v.cecar_evictions_saved,
           (unsigned long long)t1_cecar_v.pdlru_promotions);

    CHECK(!t1_base_v.cecar_evict_active && t1_base_v.cecar_hits == 0ULL &&
          t1_base_v.cecar_evictions_saved == 0ULL,
          "T1 baseline Q4_CECAR_MODE=0 has 0 CECAR overhead / 0 counters");
    CHECK(t1_cecar_v.cecar_evict_active && t1_cecar_v.ace_gsp_bound,
          "T1 live CECAR+GSP active");
    CHECK(t1_cecar_v.cecar_hits > 0ULL && t1_cecar_v.cecar_evictions_saved > 0ULL &&
          t1_cecar_v.pdlru_promotions > 0ULL,
          "T1 live CECAR telemetry non-zero (cecar_hits, evictions_saved, pdlru_promotions)");
    CHECK(t1_cecar_s.hit_rate_pct > t1_base_s.hit_rate_pct &&
          t1_cecar_s.total_misses < t1_base_s.total_misses,
          "T1 CECAR+PD-LRU+GSP strictly beats plain LRU hit rate & cold misses");

    /* (B) Live SM8850 DMA40 Unified Mailbox A/B: 16 T1 + 32 T2 = 48 unified slots across 4 layers */
    q4_expert_cache_stats_t d40_base_s, d40_cecar_s;
    q4_ecache_v41_policy_stats_t d40_base_v, d40_cecar_v;
    run_ecache_trace(fpath, locs, n_layers, exp_bytes, 16u, 32u, true, false, NULL,
                     steps, n_steps, &d40_base_s, &d40_base_v);
    run_ecache_trace(fpath, locs, n_layers, exp_bytes, 16u, 32u, true, true, ace_ctx,
                     steps, n_steps, &d40_cecar_s, &d40_cecar_v);

    printf("  [DMA40]   LRU baseline: hit=%.2f%% misses=%llu | "
           "CECAR+PD-LRU+GSP: hit=%.2f%% misses=%llu "
           "(cecar_hits=%llu evict_saved=%llu pdlru_prom=%llu)\n",
           d40_base_s.hit_rate_pct, (unsigned long long)d40_base_s.total_misses,
           d40_cecar_s.hit_rate_pct, (unsigned long long)d40_cecar_s.total_misses,
           (unsigned long long)d40_cecar_v.cecar_hits,
           (unsigned long long)d40_cecar_v.cecar_evictions_saved,
           (unsigned long long)d40_cecar_v.pdlru_promotions);

    CHECK(!d40_base_v.cecar_evict_active && d40_base_v.cecar_hits == 0ULL &&
          d40_base_v.cecar_evictions_saved == 0ULL,
          "DMA40 baseline Q4_CECAR_MODE=0 clean zero counters");
    CHECK(d40_cecar_v.cecar_evict_active && d40_cecar_v.ace_gsp_bound,
          "DMA40 live CECAR+GSP active");
    CHECK(d40_cecar_v.cecar_hits > 0ULL && d40_cecar_v.cecar_evictions_saved > 0ULL &&
          d40_cecar_v.pdlru_promotions > 0ULL,
          "DMA40 live CECAR telemetry non-zero (cecar_hits, evictions_saved, pdlru_promotions)");
    CHECK(d40_cecar_s.hit_rate_pct > d40_base_s.hit_rate_pct &&
          d40_cecar_s.total_misses < d40_base_s.total_misses,
          "DMA40 CECAR+PD-LRU+GSP strictly beats plain LRU hit rate & cold misses");

    /* (C) 16 GB Full-Resident Bypass Invariant: cache capacity >= full model (all_pinned) */
    {
        const uint32_t full_slots = n_layers * 256u;
        void *full_mem = NULL;
        CHECK(posix_memalign(&full_mem, 4096u, (size_t)full_slots * exp_bytes) == 0,
              "alloc 16 GB full-resident slab");
        memset(full_mem, 0, (size_t)full_slots * exp_bytes);
        q4_rpc_chunk_desc_t fch;
        memset(&fch, 0, sizeof(fch));
        fch.host_ptr   = (uint8_t *)full_mem;
        fch.dsp_addr   = (uint64_t)(uintptr_t)full_mem;
        fch.size_bytes = (size_t)full_slots * exp_bytes;
        fch.dmabuf_fd  = -1;
        q4_expert_cache_t *ec_full = q4_ecache_create(fpath, n_layers, 256u, locs, exp_bytes,
                                                      &fch, 1u, 1, NULL);
        CHECK(ec_full != NULL && q4_ecache_can_fit_all(ec_full), "16 GB full-fit cache created");
        q4_cecar_cfg_t cpd;
        q4_cecar_cfg_pdlru(&cpd, Q4_CECAR_PDLRU_KAPPA25);
        q4_ecache_set_cecar_cfg(ec_full, &cpd);
        /* Pin all experts (simulates 16 GB auto-preload) */
        CHECK(q4_ecache_preload_all_if_fits(ec_full) == (int)full_slots &&
              q4_ecache_is_all_pinned(ec_full), "16 GB all experts pinned");
        q4_ecache_v41_policy_stats_t fv;
        q4_ecache_get_v41_policy_stats(ec_full, &fv);
        CHECK(!fv.cecar_evict_active && fv.cecar_hits == 0ULL &&
              fv.cecar_evictions_saved == 0ULL && fv.pdlru_promotions == 0ULL,
              "16 GB all-pinned bypasses CECAR eviction with 0 overhead");
        q4_ecache_destroy(ec_full);
        free(full_mem);
    }

    free(steps);
    free(locs);
    (void)unlink(fpath);
}

/* =========================================================================
 * Suite 2: Env Parsing (Q4_CECAR_MODE=0/1/pdlru/fixed & Q4_ACE_SKIP=0/1)
 * ========================================================================= */
static void test_suite2_env_parsing(void) {
    printf("\n=== Suite 2: Env Parsing (Q4_CECAR_MODE & Q4_ACE_SKIP) ===\n");
    q4_cecar_cfg_t cfg;

    (void)unsetenv("Q4_CECAR_MODE");
    (void)unsetenv("Q4_ACE_SKIP");
    CHECK(!q4_cecar_cfg_from_env(&cfg) && cfg.mode == Q4_CECAR_OFF &&
          !q4_cecar_env_explicitly_disabled(), "unset Q4_CECAR_MODE -> OFF, not explicitly disabled");
    CHECK(q4_ace_skip_env_mode() == -1, "unset Q4_ACE_SKIP -> -1 (auto)");

    (void)setenv("Q4_CECAR_MODE", "0", 1);
    CHECK(!q4_cecar_cfg_from_env(&cfg) && cfg.mode == Q4_CECAR_OFF &&
          q4_cecar_env_explicitly_disabled(), "Q4_CECAR_MODE=0 -> OFF & explicitly disabled");

    (void)setenv("Q4_CECAR_MODE", "1", 1);
    CHECK(q4_cecar_cfg_from_env(&cfg) && cfg.mode == Q4_CECAR_PD_LRU &&
          !q4_cecar_env_explicitly_disabled(), "Q4_CECAR_MODE=1 -> PD-LRU live enabled");

    (void)setenv("Q4_CECAR_MODE", "fixed", 1);
    CHECK(q4_cecar_cfg_from_env(&cfg) && cfg.mode == Q4_CECAR_FIXED,
          "Q4_CECAR_MODE=fixed -> CECAR_FIXED");

    (void)setenv("Q4_ACE_SKIP", "0", 1);
    CHECK(q4_ace_skip_env_mode() == 0, "Q4_ACE_SKIP=0 -> force OFF");

    (void)setenv("Q4_ACE_SKIP", "1", 1);
    CHECK(q4_ace_skip_env_mode() == 1, "Q4_ACE_SKIP=1 -> force ON");

    (void)unsetenv("Q4_CECAR_MODE");
    (void)unsetenv("Q4_ACE_SKIP");
}

/* =========================================================================
 * Suite 3: Live q4_engine_t Bridge + Q4_OP_SET_MOE_POLICY + dsp/moe_fused.c
 * ========================================================================= */
#if defined(Q4_USE_DSP_HOST_REF)
typedef struct g6_dsp_exp_cb_ctx {
    const uint8_t *exp_payload;
    uint32_t       exp_bytes;
    uint64_t       cold_loads;
} g6_dsp_exp_cb_ctx_t;

static const uint8_t *g6_sync_exp_cb(void *user, uint32_t layer_id, uint32_t expert_id,
                                     const q4_expert_desc_t *ed, uint8_t *scratch,
                                     size_t scratch_cap) {
    (void)layer_id; (void)expert_id; (void)ed; (void)scratch; (void)scratch_cap;
    g6_dsp_exp_cb_ctx_t *c = (g6_dsp_exp_cb_ctx_t *)user;
    if (!c || !c->exp_payload) return NULL;
    c->cold_loads++;
    return c->exp_payload;
}

static void g6_fill_distinct_exp_payload(uint8_t *buf, uint32_t inter, float scale) {
    float *f = (float *)buf;
    const size_t n_f = ((size_t)inter * 2048u * 2u + (size_t)2048u * inter);
    for (size_t i = 0u; i < n_f; ++i) {
        f[i] = sinf((float)(i * 17u + 5u) * 0.013f) * scale;
    }
}
#endif /* Q4_USE_DSP_HOST_REF */

static void test_suite3_bridge_and_live_dsp_moe(const char *q4ac_path,
                                                const q4_ace_ctx_t *ace_ctx) {
    printf("\n=== Suite 3: Bridge Command Builder, Attach Q4AC & Live dsp/moe_fused.c ===\n");

    /* Command builder validation */
    q4_cmd_t cmd;
    CHECK(q4_moe_policy_build_dsp_cmd(Q4_MOE_POLICY_ACT_DISABLE, 0ULL, &cmd) == 0 &&
          cmd.opcode == Q4_OP_SET_MOE_POLICY && cmd.arg[0] == Q4_MOE_POLICY_ACT_DISABLE,
          "q4_moe_policy_build_dsp_cmd DISABLE");
    CHECK(q4_moe_policy_build_dsp_cmd(Q4_MOE_POLICY_ACT_CONFIGURE, 0ULL, &cmd) != 0,
          "q4_moe_policy_build_dsp_cmd rejects NULL aux_va on CONFIGURE");
    CHECK(q4_moe_policy_build_dsp_cmd(Q4_MOE_POLICY_ACT_CONFIGURE, 0x10000ULL, &cmd) == 0 &&
          cmd.aux_vaddr == 0x10000ULL,
          "q4_moe_policy_build_dsp_cmd CONFIGURE valid");
    CHECK(q4_moe_policy_build_dsp_cmd(99u, 0ULL, &cmd) != 0,
          "q4_moe_policy_build_dsp_cmd rejects invalid action");

    /* Open a clean CPU-ref / bridge q4_engine_t */
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    ecfg.verbose      = false;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "q4_engine_open(cpu_ref) ok");

    /* Default state: OFF, 0 counters */
    q4_engine_moe_policy_telemetry_t mt;
    q4_engine_get_moe_policy_telemetry(eng, &mt);
    CHECK(!mt.cecar_active && !mt.ace_skip_enabled && !mt.ace_gsp_loaded &&
          mt.cecar_hits == 0ULL && mt.ace_experts_skipped == 0ULL,
          "default engine starts strictly OFF with 0 counters");

    /* Attach Q4AC file -> auto-enables PD-LRU + ACE Eq. 4 with arabic_hard_disable=true by default! */
    if (q4ac_path && q4ac_path[0]) {
        (void)unsetenv("Q4_ACE_ARABIC_HARD_DISABLE");
        CHECK(q4_engine_attach_ace_gsp(eng, q4ac_path, NULL, NULL) == 0,
              "q4_engine_attach_ace_gsp loads verified Q4AC");
        q4_engine_get_moe_policy_telemetry(eng, &mt);
        q4_ace_ctx_t *actx = q4_engine_ace_ctx(eng);
        CHECK(mt.ace_gsp_loaded && mt.cecar_active && mt.ace_skip_enabled &&
              mt.cecar_mode == Q4_MOE_POLICY_CECAR_PD_LRU &&
              actx != NULL && actx->cfg.arabic_hard_disable,
              "attach Q4AC auto-enables PD-LRU + ACE Eq. 4 with arabic_hard_disable=true default");

        /* Explicit ablation override: Q4_ACE_ARABIC_HARD_DISABLE=0 opts into soft mode */
        (void)setenv("Q4_ACE_ARABIC_HARD_DISABLE", "0", 1);
        CHECK(q4_engine_attach_ace_gsp(eng, q4ac_path, NULL, NULL) == 0,
              "re-attach Q4AC under Q4_ACE_ARABIC_HARD_DISABLE=0");
        actx = q4_engine_ace_ctx(eng);
        CHECK(actx != NULL && !actx->cfg.arabic_hard_disable,
              "Q4_ACE_ARABIC_HARD_DISABLE=0 cleanly overrides arabic_hard_disable=false for ablation");

        /* Restore safe default (unset -> arabic_hard_disable=true) */
        (void)unsetenv("Q4_ACE_ARABIC_HARD_DISABLE");
        CHECK(q4_engine_attach_ace_gsp(eng, q4ac_path, NULL, NULL) == 0,
              "re-attach Q4AC with default arabic_hard_disable=true");
        actx = q4_engine_ace_ctx(eng);
        CHECK(actx != NULL && actx->cfg.arabic_hard_disable,
              "unset Q4_ACE_ARABIC_HARD_DISABLE restores arabic_hard_disable=true");
    }

    char jbuf[1536], lbuf[384];
    CHECK(q4_engine_format_v41_moe_diagnostics_json(eng, jbuf, sizeof(jbuf)) > 0 &&
          strstr(jbuf, "\"cecar_hits\":") != NULL &&
          strstr(jbuf, "\"cecar_evictions_saved\":") != NULL &&
          strstr(jbuf, "\"pdlru_promotions\":") != NULL &&
          strstr(jbuf, "\"ace_experts_skipped\":") != NULL,
          "diagnostics JSON includes all required GAP-6 counters");
    CHECK(q4_engine_format_v41_moe_diagnostics_line(eng, lbuf, sizeof(lbuf)) > 0 &&
          strstr(lbuf, "cecar=") != NULL && strstr(lbuf, "ace_skip=") != NULL,
          "diagnostics line formats cleanly");

#if defined(Q4_USE_DSP_HOST_REF)
    printf("  [host-ref] Running real dsp/moe_fused.c:q4_moe_layer_forward() E2E...\n");
    const uint32_t inter = 8u;
    q4_rm_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = Q4_MAGIC_RM;
    hdr.n_layers          = 1u;
    hdr.hidden_size       = 2048u;
    hdr.vocab_size        = 264u;
    hdr.n_experts         = 256u;
    hdr.n_experts_used    = 8u;
    hdr.expert_inter_size = inter;
    hdr.shared_inter_size = inter;
    hdr.router_scale      = 1.0f;

    const size_t g_b     = (size_t)inter * 2048u * sizeof(float);
    const size_t d_b     = (size_t)2048u * inter * sizeof(float);
    const size_t exp_b   = g_b * 2u + d_b;
    uint8_t *exp_hot_buf = (uint8_t *)calloc(1u, exp_b);
    uint8_t *exp_cold_buf = (uint8_t *)calloc(1u, exp_b);
    uint8_t *exp_top1_buf = (uint8_t *)calloc(1u, exp_b);
    CHECK(exp_hot_buf && exp_cold_buf && exp_top1_buf, "alloc synthetic F32 experts");
    g6_fill_distinct_exp_payload(exp_hot_buf,  inter, 0.05f);
    g6_fill_distinct_exp_payload(exp_cold_buf, inter, 0.03f);
    g6_fill_distinct_exp_payload(exp_top1_buf, inter, 0.09f);

    q4_expert_desc_t edir[256];
    memset(edir, 0, sizeof(edir));
    for (uint32_t e = 0u; e < 256u; ++e) {
        edir[e].total_bytes = (uint32_t)exp_b;
        edir[e].gate_off    = 0u;
        edir[e].gate_bytes  = (uint32_t)g_b;
        edir[e].up_off      = (uint32_t)g_b;
        edir[e].up_bytes    = (uint32_t)g_b;
        edir[e].down_off    = (uint32_t)(2u * g_b);
        edir[e].down_bytes  = (uint32_t)d_b;
        edir[e].gate_qtype  = Q4_QT_F32;
        edir[e].up_qtype    = Q4_QT_F32;
        edir[e].down_qtype  = Q4_QT_F32;
        edir[e].layout_mode = Q4_LAYOUT_ROW_MAJOR;
    }

    /* Router weights crafted so x[0] = 1.0 yields exact known logits:
     *   e=0  (COLD top-1): logit 5.20 (unbiased rank 0 - MUST NEVER be rerouted or skipped!)
     *   e=1  (RESIDENT):   logit 4.40 (rank 1)
     *   e=2  (RESIDENT):   logit 4.10 (rank 2)
     *   e=3  (RESIDENT):   logit 3.90 (rank 3)
     *   e=4  (COLD):       logit 3.10 (rank 4 - close to resident e=8..11 for CECAR swap!)
     *   e=5  (COLD):       logit 3.05 (rank 5)
     *   e=6  (COLD):       logit 3.02 (rank 6)
     *   e=7  (COLD):       logit 3.00 (rank 7)
     *   e=8..11 (RESIDENT): logits 2.97, 2.96, 2.95, 2.94 (within CECAR beta=0.10 of e=4..7!)
     */
    float *w_router = (float *)calloc(256u * 2048u, sizeof(float));
    CHECK(w_router != NULL, "alloc synthetic router");
    for (uint32_t e = 0u; e < 256u; ++e) w_router[(size_t)e * 2048u + 0u] = -4.0f;
    w_router[0u  * 2048u] = 5.20f;
    w_router[1u  * 2048u] = 4.40f;
    w_router[2u  * 2048u] = 4.10f;
    w_router[3u  * 2048u] = 3.90f;
    w_router[4u  * 2048u] = 3.10f;
    w_router[5u  * 2048u] = 3.05f;
    w_router[6u  * 2048u] = 3.02f;
    w_router[7u  * 2048u] = 3.00f;
    w_router[8u  * 2048u] = 2.97f;
    w_router[9u  * 2048u] = 2.96f;
    w_router[10u * 2048u] = 2.95f;
    w_router[11u * 2048u] = 2.94f;

    /* Second input dim x[1] for sharp low-entropy ACE test (top-4 mass > 0.88, tail cold e=40..43) */
    for (uint32_t e = 0u; e < 256u; ++e) w_router[(size_t)e * 2048u + 1u] = -8.0f;
    w_router[1u  * 2048u + 1u] = 6.20f; /* resident rank 0 */
    w_router[2u  * 2048u + 1u] = 5.40f; /* resident rank 1 */
    w_router[3u  * 2048u + 1u] = 4.80f; /* resident rank 2 */
    w_router[8u  * 2048u + 1u] = 4.50f; /* resident rank 3 */
    w_router[40u * 2048u + 1u] = 2.40f; /* cold tail rank 4 */
    w_router[41u * 2048u + 1u] = 2.20f; /* cold tail rank 5 */
    w_router[42u * 2048u + 1u] = 2.00f; /* cold tail rank 6 */
    w_router[43u * 2048u + 1u] = 1.80f; /* cold tail rank 7 */

    /* Third input dim x[2] for HIGH-ENTROPY guard test (flat top-8 logits -> H > 2.05 -> 0 skips!) */
    for (uint32_t e = 0u; e < 256u; ++e) w_router[(size_t)e * 2048u + 2u] = -8.0f;
    w_router[1u  * 2048u + 2u] = 3.04f;
    w_router[2u  * 2048u + 2u] = 3.03f;
    w_router[3u  * 2048u + 2u] = 3.02f;
    w_router[8u  * 2048u + 2u] = 3.01f;
    w_router[40u * 2048u + 2u] = 3.00f;
    w_router[41u * 2048u + 2u] = 2.99f;
    w_router[42u * 2048u + 2u] = 2.98f;
    w_router[43u * 2048u + 2u] = 2.97f;

    q4_tensor_desc_t rdesc;
    memset(&rdesc, 0, sizeof(rdesc));
    rdesc.dims[0] = 2048u; rdesc.dims[1] = 256u; rdesc.n_dims = 2u;
    rdesc.qtype = Q4_QT_F32; rdesc.layout_mode = Q4_LAYOUT_ROW_MAJOR;
    rdesc.tensor_id = Q4_TID_FFN_GATE_INP; rdesc.layer_id = 0u;

    /* Shared cache table: experts {1,2,3,8,9,10,11} resident (7 slots); all others cold */
    const uint32_t res_eids[7] = { 1u, 2u, 3u, 8u, 9u, 10u, 11u };
    const size_t tbl_sz = sizeof(q4_exp_cache_hdr_t) + 256u * sizeof(uint32_t) + 7u * sizeof(q4_exp_slot_t);
    uint8_t *tbl = NULL;
    CHECK(posix_memalign((void **)&tbl, 128u, tbl_sz) == 0 && tbl != NULL, "alloc chdr table");
    memset(tbl, 0, tbl_sz);
    q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)tbl;
    ch->magic               = 0x43584534u;
    ch->max_slots           = 7u;
    ch->n_pinned_slots      = 7u; /* < 256 -> partial 8 GB mode! */
    ch->n_layers_indexed    = 1u;
    ch->n_experts_per_layer = 256u;
    ch->lookup_table_off    = sizeof(q4_exp_cache_hdr_t);
    ch->slots_off           = ch->lookup_table_off + 256u * sizeof(uint32_t);
    uint32_t *lu = (uint32_t *)(tbl + ch->lookup_table_off);
    for (uint32_t e = 0u; e < 256u; ++e) lu[e] = Q4_SLOT_INVALID;
    q4_exp_slot_t *sl = (q4_exp_slot_t *)(tbl + ch->slots_off);
    for (uint32_t i = 0u; i < 7u; ++i) {
        lu[res_eids[i]]  = i;
        sl[i].packed_key = q4_pack_expert_key(0u, (uint16_t)res_eids[i]);
        sl[i].state      = Q4_SLOT_PINNED;
        sl[i].dsp_vaddr  = (uint64_t)(uintptr_t)exp_hot_buf;
    }

    q4_state_desc_t st;
    memset(&st, 0, sizeof(st));
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)ch;

    q4_engine_ctx_t hctx;
    memset(&hctx, 0, sizeof(hctx));
    CHECK(q4_engine_init(&hctx, NULL, NULL, &st, NULL, 8u) == Q4_OK, "q4_engine_init host-ref ok");
    hctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
        .data = (const uint8_t *)w_router, .desc = &rdesc,
        .k_cols = 2048u, .n_rows = 256u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
    };
    g6_dsp_exp_cb_ctx_t cb_ctx = { exp_cold_buf, (uint32_t)exp_b, 0ULL };
    hctx.host_exp_fn   = g6_sync_exp_cb;
    hctx.host_exp_user = &cb_ctx;

    CHECK(q4_engine_href_attach_external_ctx(eng, &hctx, &hdr) == 0 &&
          q4_engine_supports_moe_policy(eng),
          "href attach external ctx advertises Q4_DSP_CAP_MOE_CECAR_ACE");

    float *x_cecar = (float *)calloc(2048u, sizeof(float));
    float *x_ace   = (float *)calloc(2048u, sizeof(float));
    float *x_hent  = (float *)calloc(2048u, sizeof(float));
    float *y_base  = (float *)calloc(2048u, sizeof(float));
    float *y_off   = (float *)calloc(2048u, sizeof(float));
    float *y_pin   = (float *)calloc(2048u, sizeof(float));
    float *y_cecar = (float *)calloc(2048u, sizeof(float));
    float *y_ace   = (float *)calloc(2048u, sizeof(float));
    float *y_ace_b = (float *)calloc(2048u, sizeof(float));
    float *y_hent  = (float *)calloc(2048u, sizeof(float));
    float *y_hent_b = (float *)calloc(2048u, sizeof(float));
    x_cecar[0] = 1.0f;
    x_ace[1]   = 1.0f;
    x_hent[2]  = 1.0f;

    /* (3a) Baseline OFF -> 0-ULP bit-identical! */
    q4_cecar_cfg_t coff; q4_cecar_cfg_default(&coff);
    CHECK(q4_engine_set_cecar_cfg(eng, &coff) == 0 && q4_engine_set_ace_skip(eng, false) == 0,
          "disable CECAR & ACE cleanly via bridge");
    cb_ctx.cold_loads = 0ULL;
    CHECK(q4_moe_layer_forward(&hctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_base, NULL) == Q4_OK,
          "baseline q4_moe_layer_forward ok");
    const uint64_t base_cold_loads = cb_ctx.cold_loads;
    CHECK(base_cold_loads == 5ULL, "baseline incurs 5 cold misses (e=0,4,5,6,7)");

    cb_ctx.cold_loads = 0ULL;
    CHECK(q4_moe_layer_forward(&hctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_off, NULL) == Q4_OK,
          "disabled second run ok");
    CHECK(memcmp(y_base, y_off, 2048u * sizeof(float)) == 0,
          "disabled CECAR/ACE is exact 0-ULP bit-identical to baseline");

    /* (3b) 16 GB full-resident (all_slots_pinned) -> 0-ULP bit-identical even if policy enabled! */
    q4_cecar_cfg_t cfix; q4_cecar_cfg_fixed(&cfix, 0.20f);
    CHECK(q4_engine_set_cecar_cfg(eng, &cfix) == 0, "enable CECAR_FIXED beta=0.20 via bridge");
    ch->n_pinned_slots = 256u; /* all 256 experts pinned -> 16 GB resident invariant! */
    cb_ctx.cold_loads = 0ULL;
    CHECK(q4_moe_layer_forward(&hctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_pin, NULL) == Q4_OK,
          "16 GB all_pinned forward ok");
    CHECK(memcmp(y_base, y_pin, 2048u * sizeof(float)) == 0 &&
          hctx.moe_policy.cecar_evals == 0ULL && hctx.moe_policy.cecar_hits == 0ULL,
          "16 GB all_slots_pinned bypasses CECAR/ACE with exact 0-ULP & 0 evals");
    ch->n_pinned_slots = 7u; /* Restore 8 GB partial-fit mode */

    /* (3c) Live DSP CECAR_FIXED -> converts cold e=4..7 to resident e=8..11 while keeping COLD top-1 (e=0)! */
    cb_ctx.cold_loads = 0ULL;
    CHECK(q4_moe_layer_forward(&hctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cecar, NULL) == Q4_OK,
          "live DSP CECAR_FIXED forward ok");
    const uint64_t cecar_cold_loads = cb_ctx.cold_loads;
    q4_moe_policy_stats_t mpst;
    q4_engine_get_moe_policy_stats(&hctx, &mpst);
    const q4_exp_cache_policy_shm_t *pshm =
        (const q4_exp_cache_policy_shm_t *)(const void *)(ch->reserved + Q4_EXP_CACHE_POLICY_SHM_OFF);
    printf("  [host-ref CECAR] baseline_cold=%llu -> cecar_cold=%llu (dsp_cecar_hits=%llu rerouted=%llu)\n",
           (unsigned long long)base_cold_loads, (unsigned long long)cecar_cold_loads,
           (unsigned long long)mpst.cecar_hits, (unsigned long long)mpst.cecar_rerouted_slots);
    CHECK(cecar_cold_loads == 1ULL, "CECAR cuts cold misses 5 -> 1 while STRICTLY keeping COLD top-1 (e=0)!");
    CHECK(mpst.cecar_hits == 4ULL && mpst.cecar_rerouted_slots == 4ULL &&
          mpst.cecar_misses_unbiased == 5ULL && mpst.cecar_misses_selected == 1ULL,
          "DSP CECAR stats exact (4 hits gained, 5 -> 1 misses)");
    CHECK(pshm->magic == Q4_MOE_POLICY_MAGIC && pshm->dsp_cecar_hits == mpst.cecar_hits &&
          pshm->dsp_cecar_rerouted == mpst.cecar_rerouted_slots,
          "chdr->reserved[16..55] lock-free mirror matches DSP stats bit-for-bit");

    /* (3d) Live DSP PD-LRU dual price adaptation:
     *   - Start with cold gap ~0.12 > beta0=0.05 (so step 1 has 5 > kappa=2.5 cold misses -> pi[0] rises!)
     *   - Over 30 steps, lambda_t = beta0 + pi_t * ell0 grows until resident experts swap in (cecar_hits > 0)! */
    w_router[4u * 2048u] = 3.12f;
    w_router[5u * 2048u] = 3.10f;
    w_router[6u * 2048u] = 3.08f;
    w_router[7u * 2048u] = 3.06f;
    q4_cecar_cfg_t cpd; q4_cecar_cfg_pdlru(&cpd, 2.5f);
    CHECK(q4_engine_set_cecar_cfg(eng, &cpd) == 0, "enable CECAR_PD_LRU kappa=2.5 via bridge");
    const float pi0 = hctx.moe_policy.pdlru_pi[0];
    CHECK(q4_moe_layer_forward(&hctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cecar, NULL) == Q4_OK,
          "PD-LRU step 1 ok");
    const float pi1 = hctx.moe_policy.pdlru_pi[0];
    CHECK(pi1 > pi0, "PD-LRU dual price pi[0] increases when cold misses > kappa=2.5");
    for (int step = 0; step < 30; ++step) {
        (void)q4_moe_layer_forward(&hctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cecar, NULL);
    }
    q4_engine_get_moe_policy_stats(&hctx, &mpst);
    CHECK(mpst.cecar_hits > 0ULL && mpst.pdlru_pi_max > 0.0f && mpst.pdlru_pi_max <= cpd.pi_max + 1e-5f,
          "PD-LRU adapts pi[0] within [0, pi_max] and achieves positive live cecar_hits");

    /* (3e) Live DSP ACE Eq. 4 + Q4AC GSP:
     *   - Baseline x_ace (ACE OFF): 4 cold tail misses (e=40..43)
     *   - ACE ON + Q4AC: cold tail experts pruned (<= 3 skipped, k_eff >= 5, top-4 & RAM hits NEVER skipped!)
     *   - High-entropy x_hent: entropy guard blocks ALL skips -> 0-ULP identical!
     *   - Q4_ACE_TOK_FLAG_NO_SKIP: 0 skips -> 0-ULP identical! */
    CHECK(q4_engine_set_cecar_cfg(eng, &coff) == 0 && q4_engine_set_ace_skip(eng, false) == 0,
          "reset to OFF for clean ACE A/B");
    cb_ctx.cold_loads = 0ULL;
    CHECK(q4_moe_layer_forward(&hctx, 0u, x_ace, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_ace_b, NULL) == Q4_OK,
          "ACE baseline x_ace forward ok");
    const uint64_t ace_base_cold = cb_ctx.cold_loads;
    CHECK(ace_base_cold == 4ULL, "ACE baseline incurs 4 cold tail loads (e=40..43)");

    CHECK(q4_moe_layer_forward(&hctx, 0u, x_hent, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_hent_b, NULL) == Q4_OK,
          "High-entropy baseline forward ok");

    CHECK(q4_engine_set_ace_skip(eng, true) == 0, "enable ACE Eq. 4 via bridge");
    q4_engine_reset_moe_policy(&hctx);
    cb_ctx.cold_loads = 0ULL;
    CHECK(q4_moe_layer_forward(&hctx, 0u, x_ace, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_ace, NULL) == Q4_OK,
          "live DSP ACE Eq. 4 forward ok");
    const uint64_t ace_live_cold = cb_ctx.cold_loads;
    q4_engine_get_moe_policy_stats(&hctx, &mpst);
    printf("  [host-ref ACE]   baseline_cold=%llu -> ace_cold=%llu (skipped=%llu saved_B=%llu)\n",
           (unsigned long long)ace_base_cold, (unsigned long long)ace_live_cold,
           (unsigned long long)mpst.ace_experts_skipped,
           (unsigned long long)mpst.ace_ufs_bytes_saved);
    CHECK(mpst.ace_experts_skipped > 0ULL && mpst.ace_experts_skipped <= Q4_ACE_DEFAULT_MAX_SKIPS,
          "ACE Eq. 4 skips 1..3 cold tail experts (never exceeds max_skips=3 / protects top-4)");
    CHECK(ace_live_cold + mpst.ace_experts_skipped == ace_base_cold,
          "Exact conservation: cold loads + skipped == baseline cold loads (0 wasted DMA/UFS!)");
    CHECK(mpst.ace_ufs_bytes_saved == mpst.ace_experts_skipped * (uint64_t)exp_b,
          "ace_ufs_bytes_saved matches exact expert byte size");
    CHECK(pshm->dsp_ace_skipped == mpst.ace_experts_skipped &&
          pshm->dsp_ace_bytes_saved == mpst.ace_ufs_bytes_saved,
          "chdr ACE mirror matches DSP stats bit-for-bit");

    /* High-entropy guard: MUST NOT skip any expert -> 0-ULP exact! */
    const uint64_t skips_before_hent = mpst.ace_experts_skipped;
    CHECK(q4_moe_layer_forward(&hctx, 0u, x_hent, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_hent, NULL) == Q4_OK,
          "high-entropy ACE guarded forward ok");
    q4_engine_get_moe_policy_stats(&hctx, &mpst);
    CHECK(mpst.ace_experts_skipped == skips_before_hent &&
          mpst.ace_guard_overrides > 0ULL &&
          memcmp(y_hent, y_hent_b, 2048u * sizeof(float)) == 0,
          "entropy/top-4 mass guard blocks skipping with 0-ULP exact preservation");

    /* NO_SKIP token flag: MUST NOT skip on x_ace -> 0-ULP exact! */
    q4_engine_set_ace_token_flags(eng, Q4_ACE_TOK_FLAG_NO_SKIP);
    const uint64_t skips_before_ns = mpst.ace_experts_skipped;
    float *y_ns = (float *)calloc(2048u, sizeof(float));
    CHECK(q4_moe_layer_forward(&hctx, 0u, x_ace, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_ns, NULL) == Q4_OK,
          "NO_SKIP ACE forward ok");
    q4_engine_get_moe_policy_stats(&hctx, &mpst);
    CHECK(mpst.ace_experts_skipped == skips_before_ns &&
          memcmp(y_ns, y_ace_b, 2048u * sizeof(float)) == 0,
          "Q4_ACE_TOK_FLAG_NO_SKIP strictly preserves 0-ULP baseline");
    free(y_ns);

    /* Sacred Arabic/Quran hard-disable default: Q4_MOE_POLICY_FLAG_ACE_AR_HARD is ON by default,
     * so Q4_ACE_TOK_FLAG_ARABIC_PROTECT MUST block ALL skips with 0-ULP exact preservation! */
    CHECK((mpst.flags & Q4_MOE_POLICY_FLAG_ACE_AR_HARD) != 0u,
          "default DSP policy sets Q4_MOE_POLICY_FLAG_ACE_AR_HARD");
    q4_engine_set_ace_token_flags(eng, Q4_ACE_TOK_FLAG_ARABIC_PROTECT);
    const uint64_t skips_before_ar = mpst.ace_experts_skipped;
    const uint64_t ov_before_ar    = mpst.ace_guard_overrides;
    float *y_ar = (float *)calloc(2048u, sizeof(float));
    CHECK(q4_moe_layer_forward(&hctx, 0u, x_ace, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_ar, NULL) == Q4_OK,
          "ARABIC_PROTECT ACE forward ok");
    q4_engine_get_moe_policy_stats(&hctx, &mpst);
    CHECK(mpst.ace_experts_skipped == skips_before_ar &&
          mpst.ace_guard_overrides > ov_before_ar &&
          memcmp(y_ar, y_ace_b, 2048u * sizeof(float)) == 0,
          "default arabic_hard_disable=true + ARABIC_PROTECT skips 0 experts (0-ULP exact Sacred Arabic!)");
    free(y_ar);

    /* Explicit ablation override: Q4_ACE_ARABIC_HARD_DISABLE=0 clears Q4_MOE_POLICY_FLAG_ACE_AR_HARD */
    if (q4ac_path && q4ac_path[0]) {
        (void)setenv("Q4_ACE_ARABIC_HARD_DISABLE", "0", 1);
        CHECK(q4_engine_attach_ace_gsp(eng, q4ac_path, NULL, NULL) == 0,
              "attach Q4AC with Q4_ACE_ARABIC_HARD_DISABLE=0 syncs to DSP");
        q4_engine_get_moe_policy_stats(&hctx, &mpst);
        CHECK((mpst.flags & Q4_MOE_POLICY_FLAG_ACE_AR_HARD) == 0u,
              "Q4_ACE_ARABIC_HARD_DISABLE=0 clears Q4_MOE_POLICY_FLAG_ACE_AR_HARD for ablation");
        (void)unsetenv("Q4_ACE_ARABIC_HARD_DISABLE");
        CHECK(q4_engine_attach_ace_gsp(eng, q4ac_path, NULL, NULL) == 0,
              "restore default Q4_MOE_POLICY_FLAG_ACE_AR_HARD on DSP");
        q4_engine_get_moe_policy_stats(&hctx, &mpst);
        CHECK((mpst.flags & Q4_MOE_POLICY_FLAG_ACE_AR_HARD) != 0u,
              "default Q4_MOE_POLICY_FLAG_ACE_AR_HARD restored cleanly");
    }
    q4_engine_set_ace_token_flags(eng, 0u);

    /* Bridge telemetry folds live host-ref DSP counters cleanly */
    q4_engine_get_moe_policy_telemetry(eng, &mt);
    CHECK(mt.dsp_synced && mt.ace_experts_skipped == mpst.ace_experts_skipped &&
          mt.ace_ufs_bytes_saved == mpst.ace_ufs_bytes_saved,
          "q4_engine_get_moe_policy_telemetry reports live DSP ACE counters");

    /* (3f) Fail-closed negative validation on q4_engine_set_moe_policy */
    {
        q4_moe_policy_desc_t bad;
        memset(&bad, 0, sizeof(bad));
        bad.magic               = Q4_MOE_POLICY_MAGIC;
        bad.version             = Q4_MOE_POLICY_VERSION;
        bad.cecar_mode          = Q4_MOE_POLICY_CECAR_FIXED;
        bad.cecar_beta          = 0.10f;
        bad.ace_protected_top_r = 4u;
        bad.ace_max_skips       = 3u;
        bad.ace_default_thresh  = 0.70f;
        bad.ace_entropy_guard   = 1.98f;
        bad.ace_entropy_tight   = 1.50f;
        bad.ace_top4_mass_min   = 0.65f;
        bad.ace_min_kept_mass   = 0.85f;
        bad.ace_arabic_ent_scale = 0.85f;

        bad.magic = 0xDEADBEEFu;
        CHECK(q4_engine_set_moe_policy(&hctx, &bad, NULL, 0u) == Q4_ERR_BAD_MAGIC,
              "reject bad policy magic");
        bad.magic = Q4_MOE_POLICY_MAGIC;

        bad.ace_protected_top_r = 3u; /* violates hard top-4 floor! */
        CHECK(q4_engine_set_moe_policy(&hctx, &bad, NULL, 0u) == Q4_ERR_INVALID_ARG,
              "reject ace_protected_top_r < 4");
        bad.ace_protected_top_r = 4u;

        bad.ace_max_skips = 5u; /* violates k_eff >= 4! */
        CHECK(q4_engine_set_moe_policy(&hctx, &bad, NULL, 0u) == Q4_ERR_INVALID_ARG,
              "reject ace_max_skips > 4");
        bad.ace_max_skips = 3u;

        bad.reserved[0] = 1u;
        CHECK(q4_engine_set_moe_policy(&hctx, &bad, NULL, 0u) == Q4_ERR_INVALID_ARG,
              "reject non-zero reserved field");
        bad.reserved[0] = 0u;

        /* Corrupt Q4AC CRC32 rejected without mutating live state */
        uint8_t bad_q4ac[Q4_ACE_FILE_BYTES];
        CHECK(q4_ace_ctx_serialize_buf(ace_ctx, bad_q4ac, sizeof(bad_q4ac)) == Q4_ACE_OK,
              "serialize clean Q4AC");
        bad_q4ac[Q4_ACE_HEADER_BYTES + 17u] ^= 0xFFu;
        bad.flags          = Q4_MOE_POLICY_FLAG_ACE_ENABLE | Q4_MOE_POLICY_FLAG_ACE_HAS_Q4AC;
        bad.ace_q4ac_bytes = Q4_ACE_FILE_BYTES;
        CHECK(q4_engine_set_moe_policy(&hctx, &bad, bad_q4ac, sizeof(bad_q4ac)) == Q4_ERR_BAD_MAGIC,
              "reject corrupt Q4AC CRC32 fail-closed");
    }

    q4_engine_href_detach_external_ctx(eng);

    /* (3g) End-to-end live Arabic/Quran UTF-8 auto-detection in fastrpc_bridge + reset_kv clear */
    {
        char tok_path[256];
        snprintf(tok_path, sizeof(tok_path), "/tmp/q4_gap6_artok_%d.q4t", (int)getpid());
        const uint32_t V = 264u;
        uint32_t voff[265];
        uint8_t  vstr[1024];
        uint8_t  vtyp[264];
        uint32_t spos = 0u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            voff[i] = spos; vstr[spos++] = (uint8_t)i; vtyp[i] = Q4_TOK_TYPE_NORMAL;
        }
        /* Token 256="he", 257="ll", 258="بِسْمِ" (Sacred Quranic Arabic w/ Tashkeel!) */
        const char *extra[3] = { "he", "ll", "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90" };
        for (uint32_t i = 0u; i < 3u; ++i) {
            size_t l = strlen(extra[i]);
            voff[256u + i] = spos; memcpy(vstr + spos, extra[i], l); spos += (uint32_t)l;
            vtyp[256u + i] = Q4_TOK_TYPE_NORMAL;
        }
        const char *sps[5] = { "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>" };
        for (uint32_t i = 0u; i < 5u; ++i) {
            size_t l = strlen(sps[i]);
            voff[259u + i] = spos; memcpy(vstr + spos, sps[i], l); spos += (uint32_t)l;
            vtyp[259u + i] = Q4_TOK_TYPE_CONTROL;
        }
        voff[V] = spos;
        uint32_t merges[2][3] = { { 'h', 'e', 256u }, { 'l', 'l', 257u } };
        q4_tok_header_t th;
        memset(&th, 0, sizeof(th));
        th.magic               = Q4_MAGIC_TOK;
        th.version             = Q4_FORMAT_VERSION;
        th.header_bytes        = sizeof(q4_tok_header_t);
        th.flags               = 1u;
        th.pre_tokenizer_id    = 1u;
        th.vocab_size          = V;
        th.n_merges            = 2u;
        th.vocab_offsets_off   = 4096u;
        th.vocab_strings_off   = th.vocab_offsets_off + sizeof(voff);
        th.vocab_strings_bytes = spos;
        th.token_types_off     = th.vocab_strings_off + spos;
        th.merges_off          = th.token_types_off + sizeof(vtyp);
        th.total_file_bytes    = th.merges_off + sizeof(merges);
        th.tok_bos             = 0xFFFFFFFFu;
        th.tok_eot             = 259u;
        th.tok_pad             = 259u;
        th.tok_im_start        = 260u;
        th.tok_im_end          = 261u;
        th.tok_eos             = 261u;
        th.tok_think_start     = 262u;
        th.tok_think_end       = 263u;
        FILE *tf = fopen(tok_path, "wb");
        CHECK(tf != NULL, "create Arabic test tokenizer.q4t");
        if (tf) {
            (void)fwrite(&th, sizeof(th), 1u, tf);
            (void)fwrite(voff, sizeof(voff), 1u, tf);
            (void)fwrite(vstr, 1u, spos, tf);
            (void)fwrite(vtyp, sizeof(vtyp), 1u, tf);
            (void)fwrite(merges, sizeof(merges), 1u, tf);
            fclose(tf);

            q4_engine_config_t acfg;
            q4_engine_config_default(&acfg);
            acfg.cpu_ref_mode   = true;
            acfg.verbose        = false;
            acfg.tokenizer_path = tok_path;
            q4_engine_t *eng_ar = q4_engine_open(&acfg);
            CHECK(eng_ar != NULL, "open cpu-ref engine with Arabic test tokenizer");
            if (eng_ar) {
                if (q4ac_path && q4ac_path[0]) {
                    CHECK(q4_engine_attach_ace_gsp(eng_ar, q4ac_path, NULL, NULL) == 0,
                          "attach Q4AC to Arabic auto-detect engine");
                } else {
                    CHECK(q4_engine_set_ace_skip(eng_ar, true) == 0, "enable ACE on Arabic auto-detect engine");
                }
                float *dummy_logits = (float *)calloc(V, sizeof(float));
                const int32_t en_toks[2] = { 256, 257 };        /* "he" + "ll" */
                const int32_t ar_tok[1]  = { 258 };             /* "بِسْمِ" */
                const int32_t ar_fb[2]   = { 0xD8, 0xA8 };      /* split UTF-8 'ب' */

                /* 1) English prompt -> does NOT latch ARABIC_PROTECT */
                (void)q4_engine_forward(eng_ar, en_toks, 2u, 0u, en_toks, 2u, false, false, dummy_logits);
                CHECK(q4_engine_href_attach_external_ctx(eng_ar, &hctx, &hdr) == 0 &&
                      q4_engine_sync_moe_policy_dsp(eng_ar) == 0,
                      "sync English policy to hctx");
                CHECK((hctx.moe_policy.ace_token_flags & Q4_ACE_TOK_FLAG_ARABIC_PROTECT) == 0u &&
                      hctx.moe_policy.ace_ar_hard == 1u,
                      "English prompt leaves ARABIC_PROTECT clear while ace_ar_hard=1");
                q4_engine_href_detach_external_ctx(eng_ar);

                /* 2) Sacred Arabic/Quran prompt -> auto-latches ARABIC_PROTECT -> 0 skips! */
                (void)q4_engine_forward(eng_ar, ar_tok, 1u, 2u, ar_tok, 1u, false, false, dummy_logits);
                CHECK(q4_engine_href_attach_external_ctx(eng_ar, &hctx, &hdr) == 0 &&
                      q4_engine_sync_moe_policy_dsp(eng_ar) == 0,
                      "sync Arabic policy to hctx");
                CHECK((hctx.moe_policy.ace_token_flags & Q4_ACE_TOK_FLAG_ARABIC_PROTECT) != 0u,
                      "Sacred Arabic/Quran token auto-latches Q4_ACE_TOK_FLAG_ARABIC_PROTECT");
                q4_engine_get_moe_policy_stats(&hctx, &mpst);
                const uint64_t sk_ar_auto = mpst.ace_experts_skipped;
                float *y_ar_auto = (float *)calloc(2048u, sizeof(float));
                CHECK(q4_moe_layer_forward(&hctx, 0u, x_ace, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_ar_auto, NULL) == Q4_OK,
                      "auto-detected Arabic forward ok");
                q4_engine_get_moe_policy_stats(&hctx, &mpst);
                CHECK(mpst.ace_experts_skipped == sk_ar_auto &&
                      memcmp(y_ar_auto, y_ace_b, 2048u * sizeof(float)) == 0,
                      "auto-detected Sacred Arabic/Quran skips 0 experts (0-ULP exact!)");
                free(y_ar_auto);
                q4_engine_href_detach_external_ctx(eng_ar);

                /* 3) reset_kv clears auto-latched ARABIC_PROTECT for next Code/English turn */
                CHECK(q4_engine_reset_kv(eng_ar) == 0, "reset_kv clears auto-latched Arabic flag");
                CHECK(q4_engine_href_attach_external_ctx(eng_ar, &hctx, &hdr) == 0 &&
                      q4_engine_sync_moe_policy_dsp(eng_ar) == 0,
                      "sync post-reset policy to hctx");
                CHECK((hctx.moe_policy.ace_token_flags & Q4_ACE_TOK_FLAG_ARABIC_PROTECT) == 0u,
                      "q4_engine_reset_kv clears auto-latched Q4_ACE_TOK_FLAG_ARABIC_PROTECT");
                q4_engine_href_detach_external_ctx(eng_ar);

                /* 4) Split 2-byte UTF-8 Arabic byte-fallback [0xD8, 0xA8] across TWO separate
                 *    n_tok==1 calls also auto-latches (closes P2 single-token boundary) */
                const int32_t ar_b0[1] = { 0xD8 };
                const int32_t ar_b1[1] = { 0xA8 };
                (void)q4_engine_forward(eng_ar, ar_b0, 1u, 0u, ar_b0, 1u, false, false, dummy_logits);
                (void)q4_engine_forward(eng_ar, ar_b1, 1u, 1u, ar_b1, 1u, false, false, dummy_logits);
                CHECK(q4_engine_href_attach_external_ctx(eng_ar, &hctx, &hdr) == 0 &&
                      q4_engine_sync_moe_policy_dsp(eng_ar) == 0,
                      "sync split-call byte-fallback Arabic policy to hctx");
                CHECK((hctx.moe_policy.ace_token_flags & Q4_ACE_TOK_FLAG_ARABIC_PROTECT) != 0u,
                      "split single-token UTF-8 Arabic [0xD8]+[0xA8] auto-latches ARABIC_PROTECT");
                q4_engine_href_detach_external_ctx(eng_ar);

                /* 5) Sacred Arabic CECAR Zero-Logit-Shift Guard (CECAR=pdlru, ACE=off AND ACE=on):
                 *    Even with ACE disabled and ONLY CECAR PD-LRU active (with warmed pi > 0),
                 *    an Arabic prompt MUST auto-latch ARABIC_PROTECT, force cecar_rerouted==0 &
                 *    ace_skips==0 with 0-ULP exact output, while PD-LRU cache mode remains active! */
                w_router[4u * 2048u] = 3.10f;
                w_router[5u * 2048u] = 3.05f;
                w_router[6u * 2048u] = 3.02f;
                w_router[7u * 2048u] = 3.00f;
                CHECK(q4_engine_reset_kv(eng_ar) == 0, "reset_kv before CECAR-only Arabic test");
                CHECK(q4_engine_set_ace_skip(eng_ar, false) == 0, "disable ACE for CECAR-only Arabic test");
                q4_cecar_cfg_t cpd_ar;
                q4_cecar_cfg_pdlru(&cpd_ar, Q4_CECAR_PDLRU_KAPPA25);
                cpd_ar.beta  = 0.25f;
                cpd_ar.kappa = 0.50f; /* sel_misses==1 > 0.50 so pi[0] actively warms > 0 */
                CHECK(q4_engine_set_cecar_cfg(eng_ar, &cpd_ar) == 0, "enable CECAR PD-LRU without ACE");
                /* Warm pi[0] > 0 on non-Arabic turn first */
                CHECK(q4_engine_href_attach_external_ctx(eng_ar, &hctx, &hdr) == 0 &&
                      q4_engine_sync_moe_policy_dsp(eng_ar) == 0,
                      "sync CECAR-only non-Arabic policy to hctx");
                q4_engine_reset_moe_policy(&hctx);
                float *y_cecar_ar = (float *)calloc(2048u, sizeof(float));
                for (int it = 0; it < 10; ++it) {
                    (void)q4_moe_layer_forward(&hctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cecar_ar, NULL);
                }
                q4_engine_get_moe_policy_stats(&hctx, &mpst);
                CHECK(mpst.cecar_rerouted_slots > 0ULL && mpst.pdlru_pi_max > 0.0f,
                      "non-Arabic CECAR PD-LRU reroutes & warms pi > 0 normally");
                const uint64_t rr_before_ar = mpst.cecar_rerouted_slots;
                const uint64_t ch_before_ar = mpst.cecar_hits;
                const uint64_t sk_before_ar = mpst.ace_experts_skipped;

                /* Feed Sacred Arabic token while CECAR=pdlru (ACE=off) -> auto-latches & syncs! */
                q4_engine_href_detach_external_ctx(eng_ar);
                (void)q4_engine_forward(eng_ar, ar_tok, 1u, 0u, ar_tok, 1u, false, false, dummy_logits);
                CHECK(q4_engine_href_attach_external_ctx(eng_ar, &hctx, &hdr) == 0 &&
                      q4_engine_sync_moe_policy_dsp(eng_ar) == 0,
                      "sync CECAR-only Arabic policy to hctx");
                CHECK((hctx.moe_policy.ace_token_flags & Q4_ACE_TOK_FLAG_ARABIC_PROTECT) != 0u &&
                      hctx.moe_policy.ace_ar_hard == 1u &&
                      hctx.moe_policy.cecar_mode == Q4_MOE_POLICY_CECAR_PD_LRU,
                      "CECAR-only mode auto-latches ARABIC_PROTECT while keeping PD-LRU mode active");
                cb_ctx.cold_loads = 0ULL;
                CHECK(q4_moe_layer_forward(&hctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cecar_ar, NULL) == Q4_OK &&
                      memcmp(y_cecar_ar, y_base, 2048u * sizeof(float)) == 0 &&
                      cb_ctx.cold_loads == base_cold_loads,
                      "Sacred Arabic + PD-LRU forces 0-ULP bit-exact routing (0 logit shift!)");
                q4_engine_get_moe_policy_stats(&hctx, &mpst);
                q4_engine_moe_policy_telemetry_t mt_ar;
                q4_engine_get_moe_policy_telemetry(eng_ar, &mt_ar);
                CHECK(mpst.cecar_rerouted_slots == rr_before_ar &&
                      mpst.cecar_hits == ch_before_ar &&
                      mpst.ace_experts_skipped == sk_before_ar &&
                      mt_ar.cecar_mode == (uint32_t)Q4_CECAR_PD_LRU &&
                      mt_ar.cecar_active,
                      "Sacred Arabic yields cecar_reroutes==0 & ace_skips==0 while PD-LRU cache stays active");
                free(y_cecar_ar);
                q4_engine_href_detach_external_ctx(eng_ar);
                (void)ar_fb;

                free(dummy_logits);
                q4_engine_close(eng_ar);
            }
            (void)unlink(tok_path);
        }
    }

    q4_engine_destroy(&hctx);
    free(x_cecar); free(x_ace); free(x_hent);
    free(y_base); free(y_off); free(y_pin); free(y_cecar);
    free(y_ace); free(y_ace_b); free(y_hent); free(y_hent_b);
    free(tbl); free(w_router);
    free(exp_hot_buf); free(exp_cold_buf); free(exp_top1_buf);
#else
    (void)ace_ctx;
#endif /* Q4_USE_DSP_HOST_REF */

    q4_engine_close(eng);
}

/* =========================================================================
 * Suite 4: Live HTTP Loopback GET /v1/harmony/diagnostics & GET /api/stats
 * ========================================================================= */
static int g6_http_get_local(uint16_t port, const char *path, char *out_buf, size_t out_cap) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    char req[256];
    int rn = snprintf(req, sizeof(req),
                      "GET %s HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                      path);
    if (rn <= 0 || send(fd, req, (size_t)rn, 0) != rn) {
        close(fd);
        return -1;
    }
    size_t got = 0u;
    while (got + 1u < out_cap) {
        ssize_t n = recv(fd, out_buf + got, out_cap - 1u - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    out_buf[got] = '\0';
    close(fd);
    return (int)got;
}

static void *g6_http_srv_thread(void *arg) {
    q4_http_serve_blocking((q4_http_server_t *)arg);
    return NULL;
}

static void test_suite4_http_diagnostics(const char *q4ac_path) {
    printf("\n=== Suite 4: Live HTTP GET /v1/harmony/diagnostics & /api/stats ===\n");
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "open engine for HTTP diagnostics test");

    if (q4ac_path && q4ac_path[0]) {
        CHECK(q4_engine_attach_ace_gsp(eng, q4ac_path, NULL, NULL) == 0,
              "attach Q4AC to HTTP test engine");
        /* Run one live host ACE decision so ace_experts_skipped > 0 is visible over HTTP! */
        q4_ace_ctx_t *actx = q4_engine_ace_ctx(eng);
        if (actx) {
            const uint16_t eids[8]   = { 1u, 2u, 3u, 8u, 40u, 41u, 42u, 43u };
            const float probs[8]     = { 0.40f, 0.25f, 0.16f, 0.11f, 0.03f, 0.02f, 0.015f, 0.015f };
            const bool is_cached[8]  = { true, true, true, true, false, false, false, false };
            const uint32_t ebytes[8] = { 4096u, 4096u, 4096u, 4096u, 4096u, 4096u, 4096u, 4096u };
            q4_ace_decision_t dec;
            (void)q4_ace_select_cold_misses(actx, 0u, eids, probs, is_cached, ebytes, 8u, 1.0f, 0u, &dec);
            CHECK(dec.n_skipped > 0u, "ACE skipped >= 1 cold tail expert for HTTP verification");
        }
    }

    q4_http_config_t hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    hcfg.host       = "127.0.0.1";
    hcfg.port       = 0u; /* ephemeral */
    hcfg.model_name = "harmony-gap6-test";

    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    CHECK(srv != NULL, "q4_http_start loopback ok");
    const uint16_t port = q4_http_port(srv);
    CHECK(port > 0u, "ephemeral HTTP port bound");
    pthread_t srv_th;
    CHECK(pthread_create(&srv_th, NULL, g6_http_srv_thread, srv) == 0, "spawn HTTP serve thread");
    usleep(15000);

    char resp[8192];
    int n1 = g6_http_get_local(port, "/v1/harmony/diagnostics", resp, sizeof(resp));
    CHECK(n1 > 0 && strstr(resp, "200 OK") != NULL, "GET /v1/harmony/diagnostics -> 200 OK");
    CHECK(strstr(resp, "\"cecar_hits\":") != NULL &&
          strstr(resp, "\"cecar_evictions_saved\":") != NULL &&
          strstr(resp, "\"pdlru_promotions\":") != NULL &&
          strstr(resp, "\"ace_experts_skipped\":") != NULL &&
          strstr(resp, "\"moe_policy\":{") != NULL &&
          strstr(resp, "\"cache\":{") != NULL &&
          strstr(resp, "\"flashadapter_kv\":{") != NULL &&
          strstr(resp, "\"cecar_mode\":\"pdlru\"") != NULL &&
          strstr(resp, "\"ace_experts_skipped\":0") == NULL,
          "/v1/harmony/diagnostics returns live non-zero ACE/CECAR/PD-LRU telemetry");

    int n2 = g6_http_get_local(port, "/api/stats", resp, sizeof(resp));
    CHECK(n2 > 0 && strstr(resp, "200 OK") != NULL &&
          strstr(resp, "\"cecar_hits\":") != NULL &&
          strstr(resp, "\"cecar_evictions_saved\":") != NULL &&
          strstr(resp, "\"pdlru_promotions\":") != NULL &&
          strstr(resp, "\"ace_experts_skipped\":") != NULL,
          "GET /api/stats exposes all GAP-6 counters");

    q4_http_stop(srv);
    pthread_join(srv_th, NULL);
    q4_http_destroy(srv);
    q4_engine_close(eng);
}

/* =========================================================================
 * Suite 5: Multi-Threaded TSan Concurrency Stress
 * ========================================================================= */
typedef struct g6_tsan_ctx {
    q4_expert_cache_t *ec;
    q4_engine_t       *eng;
    uint32_t           tid;
    int                err;
} g6_tsan_ctx_t;

static void *g6_tsan_worker(void *arg) {
    g6_tsan_ctx_t *w = (g6_tsan_ctx_t *)arg;
    uint64_t rng = 0x123456789ABCDEFULL ^ ((uint64_t)w->tid * 0x9E3779B97F4A7C15ULL);
    for (int it = 0; it < 60; ++it) {
        if ((w->tid & 1u) == 0u) {
            uint16_t eids[4];
            for (int i = 0; i < 4; ++i) eids[i] = (uint16_t)(g6_rng_next(&rng) % 40u);
            q4_expert_dispatch_entry_t ent[4];
            if (q4_ecache_prepare_layer(w->ec, (uint32_t)(it & 3), eids, 4u, ent) == 0) {
                (void)q4_ecache_wait_layer(w->ec, ent, 4u);
                q4_ecache_release_layer(w->ec, ent, 4u);
            }
            (void)q4_ecache_prefetch_layer(w->ec, (uint32_t)((it + 1) & 3), eids, 4u);
        } else {
            q4_ecache_v41_policy_stats_t vps;
            q4_ecache_get_v41_policy_stats(w->ec, &vps);
            (void)q4_ecache_l1d_probe_fast(w->ec, (uint32_t)(it & 3), (uint32_t)(it & 63));
            q4_engine_moe_policy_telemetry_t mt;
            q4_engine_get_moe_policy_telemetry(w->eng, &mt);
            char jb[1536];
            if (q4_engine_format_v41_moe_diagnostics_json(w->eng, jb, sizeof(jb)) <= 0) {
                w->err++;
            }
        }
    }
    return NULL;
}

static void test_suite5_tsan_concurrency(const q4_ace_ctx_t *ace_ctx) {
    printf("\n=== Suite 5: 4-Thread TSan Concurrency Stress ===\n");
    const uint32_t n_layers  = 4u;
    const uint32_t exp_bytes = 4096u;
    char fpath[256];
    q4_expert_loc_t *locs = NULL;
    CHECK(g6_create_dummy_file(fpath, sizeof(fpath), n_layers, 256u, exp_bytes, &locs) == 0,
          "create TSan dummy file");

    void *t1_mem = NULL;
    CHECK(posix_memalign(&t1_mem, 4096u, 32u * exp_bytes) == 0, "alloc TSan T1 slab");
    memset(t1_mem, 0, 32u * exp_bytes);
    q4_rpc_chunk_desc_t t1_ch;
    memset(&t1_ch, 0, sizeof(t1_ch));
    t1_ch.host_ptr   = (uint8_t *)t1_mem;
    t1_ch.dsp_addr   = (uint64_t)(uintptr_t)t1_mem;
    t1_ch.size_bytes = 32u * exp_bytes;
    t1_ch.dmabuf_fd  = -1;

    q4_expert_cache_t *ec = q4_ecache_create(fpath, n_layers, 256u, locs, exp_bytes,
                                             &t1_ch, 1u, 2, NULL);
    CHECK(ec != NULL, "TSan ecache create");
    CHECK(q4_ecache_bind_ace_gsp(ec, ace_ctx) == 0, "TSan bind GSP");
    q4_cecar_cfg_t cpd;
    q4_cecar_cfg_pdlru(&cpd, Q4_CECAR_PDLRU_KAPPA25);
    q4_ecache_set_cecar_cfg(ec, &cpd);

    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "TSan engine open");

    pthread_t th[4];
    g6_tsan_ctx_t wc[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        wc[i].ec  = ec;
        wc[i].eng = eng;
        wc[i].tid = i;
        wc[i].err = 0;
        CHECK(pthread_create(&th[i], NULL, g6_tsan_worker, &wc[i]) == 0, "spawn TSan worker");
    }
    int tot_err = 0;
    for (uint32_t i = 0u; i < 4u; ++i) {
        pthread_join(th[i], NULL);
        tot_err += wc[i].err;
    }
    CHECK(tot_err == 0, "4-thread concurrent cache + telemetry + diagnostics zero errors/races");

    q4_engine_close(eng);
    q4_ecache_destroy(ec);
    free(t1_mem);
    free(locs);
    (void)unlink(fpath);
}

int main(int argc, char **argv) {
    const char *real_q4ac = (argc > 1 && argv[1] && argv[1][0])
                          ? argv[1] : getenv("Q4_TEST_Q4AC_PATH");
    q4_ace_ctx_t ace_ctx;
    memset(&ace_ctx, 0, sizeof(ace_ctx));
    char q4ac_path[512];
    bool used_real = false;
    if (g6_prepare_ace_ctx(real_q4ac, &ace_ctx, q4ac_path, sizeof(q4ac_path), &used_real) != 0) {
        fprintf(stderr, "FATAL: failed to initialize Q4AC test table\n");
        return 1;
    }

    test_suite1_live_ecache_ab_replay(&ace_ctx, used_real);
    test_suite2_env_parsing();
    test_suite3_bridge_and_live_dsp_moe(q4ac_path, &ace_ctx);
    test_suite4_http_diagnostics(q4ac_path);
    test_suite5_tsan_concurrency(&ace_ctx);

    if (!used_real && q4ac_path[0]) {
        (void)unlink(q4ac_path);
    }

    printf("\nGAP6 LIVE CECAR+PDLRU+ACE SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
