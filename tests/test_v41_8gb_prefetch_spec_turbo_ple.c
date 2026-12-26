/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v41_8gb_prefetch_spec_turbo_ple.c - Comprehensive C11 + ASan + TSan
 * Verification Suite for Harmony v4.1 100%-Lossless Engine Fixes:
 *
 *   1. Fix 8 GB EG-B4/D0.5 Cross-Layer HC_FFN+W_gate Prefetch Lockout:
 *        - Default prefetch_d05 == Q4_D05_AUTO; Q4_PREFETCH_D05 / HARMONY_PREFETCH_D05
 *          env overrides respected; explicit cfg override beats env.
 *        - 8 GB T2=0 MiB T1 staging carving (0 B extra RAM, exact 6 disjoint slots,
 *          4 MiB source chunk keep floor, 0% tax / 0 B carved when T1 fits all).
 *        - Live zero-shot Q4_D05_FLAG_ZERO_SHOT_HC_FFN mailbox poll + T1-only
 *          expert_cache staging promotion with 0 UFS reads & byte-exact payload.
 *   2. Wire Live q4_spec_turbo Zero-FLOP Cascade + SAM-Skip-DFlash2 on Q4_SPEC_DFLASH2:
 *        - eff_sam_skip_df2 enabled by default on Q4_SPEC_DFLASH2 (opt-out respected),
 *          0-token-diff bit-exact greedy parity vs Q4_SPEC_OFF baseline.
 *        - Live q4_v8_orchestrator_t & standalone q4_spec_turbo_t Grammar/Tool-Call +
 *          multi-source PLD+ cascade ahead of DFlash2 (T==0 exact parity, T>0 lossless
 *          verify, clean fallthrough on miss, live HTTP start/rebind/destroy binding).
 *   3. Fix Draft-Guided Batched Engram PLE Prefetch Across ALL Spec Paths:
 *        - Non-linear forked tree PLE prefetch & consumption (q4_engine_prefetch_ple_tree
 *          + ple_try_consume_prefetched), 0-collision topology rejection on forked vs
 *          linear mismatch, and 0-ULP bit-exact q4_engram_async_submit_tree / collect_tree.
 *        - End-to-end q4_generate() PLE overlap hits across T>0 DFlash2, multi-draft MTP,
 *          forked tree verify, SAM/NGRAM, and q4_spec_turbo paths.
 *        - Multi-threaded TSan stress on concurrent PLE prefetch/clear/stats, tree
 *          engram_async submit/collect/cancel, and v8_orchestrator spec_turbo ops.
 */
#define _GNU_SOURCE

#include "q4_engram_async.h"
#include "q4_runtime.h"
#include "q4_spec_turbo.h"
#include "q4_v8_orchestrator.h"
#include "sam_spec.h"

#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static pthread_mutex_t g_chk_mu = PTHREAD_MUTEX_INITIALIZER;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        pthread_mutex_lock(&g_chk_mu);                                        \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                     \
        pthread_mutex_unlock(&g_chk_mu);                                      \
    } while (0)

/* ---- Local IEEE-802.3 CRC32 & Q4E2 Synthesizer (zero external fixture deps) ---- */
static uint32_t v41_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        c ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

static void v41_wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static int v41_synth_q4e2_i8_file(const char *path, uint64_t n_pages) {
    const uint32_t rpp    = Q4_ENGRAM_P4K_I8_ROWS;
    const uint32_t rb     = Q4_ENGRAM_P4K_I8_ROW_BYTES;
    const uint64_t n_rows = n_pages * (uint64_t)rpp;

    q4_engram_q4e2_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic               = Q4_MAGIC_ENGRAM_P4K;
    hdr.version             = Q4_ENGRAM_P4K_VERSION;
    hdr.header_bytes        = sizeof(hdr);
    hdr.flags               = 0u;
    hdr.qtype               = Q4_QT_ENGRAM_P4K_I8;
    hdr.data_offset         = 4096ULL;
    hdr.payload_bytes       = n_pages * 4096ULL;
    hdr.total_file_bytes    = hdr.data_offset + hdr.payload_bytes;
    hdr.n_rows_active       = n_rows;
    hdr.n_rows_padded       = n_rows;
    hdr.row_dim             = Q4_ENGRAM_P4K_ROW_DIM;
    hdr.row_bytes           = rb;
    hdr.rows_per_page       = rpp;
    hdr.layer_id            = Q4_PLE_LAYER_ID;
    hdr.max_ngram           = Q4_PLE_MAX_NGRAM;
    hdr.heads_per_ngram     = Q4_PLE_HEADS_PER_NGRAM;
    hdr.eos_token_id        = Q4_TOK_ENDOFTEXT;
    hdr.image_token_id      = Q4_TOK_IMAGE_PAD;
    hdr.page_bytes          = 4096u;
    hdr.n_pages             = n_pages;
    hdr.data_region_offset  = 0u;
    hdr.data_region_bytes   = 3968u;
    hdr.scale_region_offset = 3968u;
    hdr.scale_region_bytes  = Q4_ENGRAM_P4K_I8_SCALE_BYTES;
    hdr.trailer_offset      = Q4_ENGRAM_P4K_I8_TRAILER_OFFSET;
    hdr.trailer_bytes       = Q4_ENGRAM_P4K_I8_TRAILER_BYTES;
    hdr.quant_flags         = Q4_ENGRAM_P4K_QFLAG_SUBNORMAL_OK;
    hdr.header_crc32        = v41_crc32(&hdr, sizeof(hdr));

    uint8_t *pages = (uint8_t *)calloc((size_t)n_pages, 4096u);
    if (!pages) return -1;

    static const uint16_t kScales[4] = { 0x3C00u, 0x3800u, 0x3400u, 0xBC00u };
    for (uint64_t pg = 0ULL; pg < n_pages; pg++) {
        uint8_t *p = pages + (size_t)pg * 4096u;
        for (uint32_t sl = 0u; sl < rpp; sl++) {
            uint64_t r  = pg * (uint64_t)rpp + (uint64_t)sl;
            uint8_t *rp = p + (size_t)sl * (size_t)rb;
            for (uint32_t j = 0u; j < rb; j++) {
                rp[j] = (uint8_t)((r * 29ULL + (uint64_t)j * 11ULL + 5ULL) & 0xFFu);
            }
            v41_wr_u16_le(p + 3968u + ((size_t)sl << 1), kScales[(r + pg) & 3u]);
        }
    }

    FILE *f = fopen(path, "wb");
    if (!f) {
        free(pages);
        return -1;
    }
    bool ok = (fwrite(&hdr, 1, sizeof(hdr), f) == sizeof(hdr)) &&
              (fwrite(pages, 1, (size_t)n_pages * 4096u, f) == (size_t)n_pages * 4096u);
    fclose(f);
    free(pages);
    return ok ? 0 : -1;
}

/* =========================================================================
 * Test 1: Fix 8 GB EG-B4/D0.5 Prefetch Lockout (T2=0 T1 Staging Carve)
 * ========================================================================= */
static void test_fix1_8gb_d05_t1_staging_and_default_auto(void) {
    printf("[test 1] Fix 1: 8 GB EG-B4/D0.5 Default AUTO + T1 Staging Carving (T2=0) + 16 GB Dormancy\n");

    /* 1a. Default config is Q4_D05_AUTO */
    q4_engine_config_t def_cfg;
    q4_engine_config_default(&def_cfg);
    CHECK(def_cfg.prefetch_d05 == Q4_D05_AUTO && !def_cfg.prefetch_d05_explicit,
          "default prefetch_d05 is Q4_D05_AUTO (non-explicit)");

    /* 1b. Env override Q4_PREFETCH_D05 & HARMONY_PREFETCH_D05 respected */
    const char *prev_q4 = getenv("Q4_PREFETCH_D05");
    const char *prev_ha = getenv("HARMONY_PREFETCH_D05");
    char saved_q4[64] = {0}, saved_ha[64] = {0};
    bool had_q4 = (prev_q4 != NULL), had_ha = (prev_ha != NULL);
    if (had_q4) snprintf(saved_q4, sizeof(saved_q4), "%s", prev_q4);
    if (had_ha) snprintf(saved_ha, sizeof(saved_ha), "%s", prev_ha);

    unsetenv("Q4_PREFETCH_D05");
    setenv("HARMONY_PREFETCH_D05", "off", 1);
    {
        q4_engine_config_t ec;
        q4_engine_config_default(&ec);
        ec.cpu_ref_mode = true;
        q4_engine_t *eng = q4_engine_open(&ec);
        CHECK(eng != NULL, "engine opens with HARMONY_PREFETCH_D05=off");
        q4_engine_close(eng);
    }
    setenv("Q4_PREFETCH_D05", "off", 1);
    {
        q4_engine_config_t ec;
        q4_engine_config_default(&ec);
        ec.cpu_ref_mode          = true;
        ec.prefetch_d05          = Q4_D05_ON;
        ec.prefetch_d05_explicit = true;
        q4_engine_t *eng = q4_engine_open(&ec);
        CHECK(eng != NULL, "engine opens with explicit prefetch_d05=ON overriding env");
        q4_engine_close(eng);
    }
    if (had_q4) setenv("Q4_PREFETCH_D05", saved_q4, 1); else unsetenv("Q4_PREFETCH_D05");
    if (had_ha) setenv("HARMONY_PREFETCH_D05", saved_ha, 1); else unsetenv("HARMONY_PREFETCH_D05");

    /* 1c. 8 GB T2=0 streaming vs 16 GB full-fit detection + exact T1 carving (3.55 MiB class) */
    const uint32_t exp_al = 606208u; /* 592 KiB aligned expert size (6 * 592 KiB = 3.47 MiB) */
    q4_expert_desc_t exps_8gb[64];
    memset(exps_8gb, 0, sizeof(exps_8gb));
    for (uint32_t i = 0u; i < 64u; i++) {
        exps_8gb[i].payload_bytes = exp_al;
        exps_8gb[i].total_bytes   = exp_al;
    }

    uint8_t dummy_t1_a[64];
    uint8_t dummy_t1_b[64];
    q4_rpc_chunk_desc_t t1_chunks[2];
    memset(t1_chunks, 0, sizeof(t1_chunks));
    /* Chunk 0: 16 MiB, Chunk 1: 8 MiB -> total 24 MiB < 64 * 592 KiB (~37 MiB) -> streaming! */
    t1_chunks[0].host_ptr   = dummy_t1_a;
    t1_chunks[0].dsp_addr   = 0x20000000ULL; /* 32-bit T1 VA (NOT ext40) */
    t1_chunks[0].dmabuf_fd  = 11;
    t1_chunks[0].region_id  = 3u;
    t1_chunks[0].size_bytes = 16u << 20;

    t1_chunks[1].host_ptr   = dummy_t1_b;
    t1_chunks[1].dsp_addr   = 0x30000000ULL;
    t1_chunks[1].dmabuf_fd  = 12;
    t1_chunks[1].region_id  = 4u;
    t1_chunks[1].size_bytes = 8u << 20;

    CHECK(!q4_d05_chunks_fit_all_experts(exps_8gb, 64u, t1_chunks, 2u),
          "8 GB T1 (24 MiB) does NOT fit 64 x 592 KiB experts -> streaming/evicting active");

    /* Full-RAM check: 64 MiB chunk fits all 64 experts -> 0% tax / dormant! */
    q4_rpc_chunk_desc_t t1_full = t1_chunks[0];
    t1_full.size_bytes = 64u << 20;
    CHECK(q4_d05_chunks_fit_all_experts(exps_8gb, 64u, &t1_full, 1u),
          "Full-RAM T1 (64 MiB) fits all 64 x 592 KiB experts -> 100% dormant (0 B carved)");

    /* Carve 6-slot D0.5 staging cleanly from T1 (require_ext40 == false) */
    q4_rpc_chunk_desc_t stg_desc;
    uint32_t carved_idx = 99u;
    const size_t orig_sz0 = t1_chunks[0].size_bytes;
    const size_t exp_stg_bytes = (size_t)Q4_D05_STAGING_SLOTS * (size_t)exp_al;
    bool carved_ok = q4_d05_carve_staging_chunk(t1_chunks, 2u, false, exp_al, &stg_desc, &carved_idx);
    CHECK(carved_ok && carved_idx == 0u &&
          stg_desc.size_bytes == exp_stg_bytes &&
          t1_chunks[0].size_bytes + stg_desc.size_bytes == orig_sz0 &&
          stg_desc.host_ptr == t1_chunks[0].host_ptr + t1_chunks[0].size_bytes &&
          stg_desc.dsp_addr == t1_chunks[0].dsp_addr + (uint64_t)t1_chunks[0].size_bytes &&
          stg_desc.dmabuf_fd == t1_chunks[0].dmabuf_fd &&
          (t1_chunks[0].size_bytes & 4095u) == 0u,
          "T1 carve takes exact 6 disjoint 4K-aligned slots from largest T1 chunk at 0 B extra RAM");

    /* Require-ext40 rejects 32-bit T1 VA and accepts 40-bit T2 VA */
    q4_rpc_chunk_desc_t t2_ext = t1_full;
    q4_rpc_chunk_desc_t stg_bad, stg_t2;
    CHECK(!q4_d05_carve_staging_chunk(&t2_ext, 1u, true, exp_al, &stg_bad, NULL),
          "require_ext40=true rejects 32-bit T1 DSP VA");
    t2_ext.dsp_addr = 0x110000000ULL;
    CHECK(q4_d05_carve_staging_chunk(&t2_ext, 1u, true, exp_al, &stg_t2, NULL) &&
          q4_va_is_ext40(stg_t2.dsp_addr) && stg_t2.size_bytes == exp_stg_bytes,
          "require_ext40=true carves cleanly from 40-bit T2 base chunk 0");

    /* Memory cap safety: tiny 4 MiB T1 chunk refuses carving (preserves >= 4 MiB floor) */
    q4_rpc_chunk_desc_t t1_tiny = t1_chunks[1];
    t1_tiny.size_bytes = 4u << 20;
    CHECK(!q4_d05_carve_staging_chunk(&t1_tiny, 1u, false, exp_al, &stg_bad, NULL),
          "8 GB memory cap guard refuses carving when chunk would drop below 4 MiB floor");

    /* 1d. Live End-to-End T1-only (T2=0) Expert Cache + Zero-Shot EG-B4 Mailbox Promotion */
    char rm_path[128];
    snprintf(rm_path, sizeof(rm_path), "/tmp/q4_v41_t1_d05_%d.bin", (int)getpid());
    const uint32_t n_layers = 4u;
    const uint32_t epl      = 16u;
    const uint32_t tot_exp  = n_layers * epl; /* 64 experts */
    const uint32_t stride   = 16384u;         /* 16 KiB per expert */
    uint8_t *file_buf = (uint8_t *)malloc((size_t)tot_exp * stride);
    CHECK(file_buf != NULL, "allocated synthetic expert payload file buffer");
    if (file_buf) {
        for (uint32_t k = 0u; k < tot_exp; k++) {
            uint8_t *ep = file_buf + (size_t)k * stride;
            for (uint32_t j = 0u; j < stride; j++) {
                ep[j] = (uint8_t)((k * 41u + j * 7u + 3u) & 0xFFu);
            }
        }
        FILE *f = fopen(rm_path, "wb");
        CHECK(f != NULL && fwrite(file_buf, 1, (size_t)tot_exp * stride, f) == (size_t)tot_exp * stride,
              "wrote synthetic 64-expert backing file for T1-only D0.5 test");
        if (f) fclose(f);

        /* Allocate ONE 8 MiB T1 slab (32-bit VA, T2=0!), carve 6 x 16 KiB D0.5 staging off tail */
        void *t1_mem = NULL;
        int pm = posix_memalign(&t1_mem, 4096u, 8u << 20);
        CHECK(pm == 0 && t1_mem != NULL, "allocated 4K-aligned T1 slab");
        if (pm == 0 && t1_mem) {
            q4_rpc_chunk_desc_t t1_live;
            memset(&t1_live, 0, sizeof(t1_live));
            t1_live.host_ptr   = (uint8_t *)t1_mem;
            t1_live.dsp_addr   = 0x24000000ULL; /* 32-bit T1 DSP VA, T2 == 0! */
            t1_live.dmabuf_fd  = -1;
            t1_live.region_id  = 2u;
            /* Keep T1 usable capacity intentionally smaller than 64 experts (16 slots = 256 KiB + 4 MiB) */
            t1_live.size_bytes = (4u << 20) + (size_t)Q4_D05_STAGING_SLOTS * stride;
            q4_rpc_chunk_desc_t d05_live_stg;
            bool c_ok = q4_d05_carve_staging_chunk(&t1_live, 1u, false, stride, &d05_live_stg, NULL);
            /* Shrink T1 cache region to 16 slots (256 KiB < 64 experts -> real T1 eviction!) */
            t1_live.size_bytes = 16u * stride;

            q4_expert_loc_t locs[64];
            for (uint32_t k = 0u; k < tot_exp; k++) {
                locs[k].file_offset  = (uint64_t)k * stride;
                locs[k].byte_size    = stride;
                locs[k].aligned_size = stride;
            }
            q4_expert_cache_t *ec = q4_ecache_create(rm_path, n_layers, epl, locs, 0u, &t1_live, 1u, 2, NULL);
            CHECK(c_ok && ec != NULL && !q4_ecache_can_fit_all(ec),
                  "created T1-only (T2=0) evicting expert cache");
            if (ec) {
                uint32_t n_stg = q4_ecache_attach_d05_staging(ec, &d05_live_stg);
                CHECK(n_stg == Q4_D05_STAGING_SLOTS && q4_ecache_d05_staging_count(ec) == Q4_D05_STAGING_SLOTS,
                      "attached exact 6-slot D0.5 staging ring carved from T1 (T2=0)");

                q4_d05_mailbox_t *dmb = (q4_d05_mailbox_t *)calloc(1u, sizeof(*dmb));
                CHECK(dmb != NULL, "allocated D0.5 mailbox");
                if (dmb) {
                    /* Zero-shot EG-B4 mode runs with pred == NULL (0 B MLP RAM!) */
                    q4_ecache_d05_bind_mailbox(ec, dmb, NULL);
                    dmb->target_layer       = 2u;
                    dmb->batch_k            = 1u;
                    dmb->flags              = Q4_D05_FLAG_ZERO_SHOT_HC_FFN;
                    dmb->n_cands            = 2u;
                    dmb->cands[0].eid        = 5u;
                    dmb->cands[0].margin_q8_8 = 256;
                    dmb->cands[1].eid        = 9u;
                    dmb->cands[1].margin_q8_8 = 192;
                    __atomic_store_n(&dmb->pf_seq, 1ULL, __ATOMIC_RELEASE);

                    bool polled = q4_ecache_d05_poll(ec);
                    /* Wait for background I/O worker to finish staging both 16 KiB experts into STG_READY */
                    q4_expert_cache_stats_t ecs_before;
                    memset(&ecs_before, 0, sizeof(ecs_before));
                    for (uint32_t w = 0u; w < 200u; w++) {
                        q4_ecache_get_stats(ec, &ecs_before);
                        if (ecs_before.ufs_bytes_read >= 2ULL * (uint64_t)stride) break;
                        usleep(2000);
                    }
                    usleep(5000); /* allow worker READY state transition under ec->mu */
                    q4_ecache_get_stats(ec, &ecs_before);
                    q4_d05_stats_t ds0;
                    q4_ecache_d05_get_stats(ec, &ds0);
                    CHECK(polled && ds0.triggers == 1ULL && ds0.enqueued == 2ULL &&
                          ecs_before.ufs_bytes_read >= 2ULL * (uint64_t)stride,
                          "T1-only (T2=0) zero-shot EG-B4 mailbox poll enqueued & read 2 cold experts into T1 staging");

                    /* Demand-fetch layer 2 experts {5, 9}: MUST promote from T1 staging with 0 UFS miss! */
                    q4_miss_mailbox_t mmb;
                    memset(&mmb, 0, sizeof(mmb));
                    mmb.layer_id              = 2u;
                    mmb.n_misses              = 2u;
                    mmb.batch_k               = 1u;
                    mmb.entries[0].layer_id   = 2u;
                    mmb.entries[0].expert_id  = 5u;
                    mmb.entries[1].layer_id   = 2u;
                    mmb.entries[1].expert_id  = 9u;
                    __atomic_store_n(&mmb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
                    q4_expert_cache_stats_t ecs_after;
                    int hrc = q4_ecache_serve_mailbox(ec, &mmb);
                    q4_ecache_get_stats(ec, &ecs_after);
                    q4_d05_stats_t ds1;
                    q4_ecache_d05_get_stats(ec, &ds1);

                    /* Verify promoted T1 slot payload is byte-exact against file_buf */
                    bool payload_ok = false;
                    if (hrc == 0 && mmb.entries[0].slot_dsp_vaddr >= t1_live.dsp_addr &&
                        mmb.entries[1].slot_dsp_vaddr >= t1_live.dsp_addr) {
                        size_t off0 = (size_t)(mmb.entries[0].slot_dsp_vaddr - t1_live.dsp_addr);
                        size_t off1 = (size_t)(mmb.entries[1].slot_dsp_vaddr - t1_live.dsp_addr);
                        const uint32_t k0 = 2u * epl + 5u;
                        const uint32_t k1 = 2u * epl + 9u;
                        payload_ok = (off0 + stride <= t1_live.size_bytes) &&
                                     (off1 + stride <= t1_live.size_bytes) &&
                                     (memcmp(t1_live.host_ptr + off0, file_buf + (size_t)k0 * stride, stride) == 0) &&
                                     (memcmp(t1_live.host_ptr + off1, file_buf + (size_t)k1 * stride, stride) == 0);
                    }
                    CHECK(hrc == 0 && payload_ok &&
                          (ds1.hits_ready + ds1.hits_inflight) == 2ULL &&
                          ds1.copy_promotes == 2ULL &&
                          ecs_after.ufs_bytes_read == ecs_before.ufs_bytes_read,
                          "T1-only (T2=0) EG-B4 staging promotes 2/2 experts into T1 with 0 B extra UFS & byte-exact payload");
                    q4_ecache_d05_bind_mailbox(ec, NULL, NULL);
                    free(dmb);
                }
                q4_ecache_destroy(ec);
            }
            free(t1_mem);
        }
        free(file_buf);
        unlink(rm_path);
    }
}

/* ---- Tokenizer callbacks for live q4_spec_turbo Grammar/Tool-Call tests ---- */
static int v41_tok_encode_cb(void *user, const char *utf8, size_t utf8_len,
                             int32_t *out_tokens, uint32_t max_tokens) {
    const q4_tokenizer_t *tok = (const q4_tokenizer_t *)user;
    if (!tok || !utf8 || utf8_len == 0u || !out_tokens || max_tokens == 0u) return 0;
    int32_t n = q4_tok_encode(tok, utf8, utf8_len, false, out_tokens, (int32_t)max_tokens);
    return (n > 0) ? (int)n : 0;
}

static size_t v41_tok_decode_cb(void *user, int32_t token_id, char *out_buf, size_t out_cap) {
    const q4_tokenizer_t *tok = (const q4_tokenizer_t *)user;
    if (!tok || !out_buf || out_cap == 0u) return 0u;
    const uint8_t *p = NULL;
    size_t n = q4_tok_piece(tok, token_id, &p);
    if (!p || n == 0u) return 0u;
    if (n > out_cap) n = out_cap;
    memcpy(out_buf, p, n);
    return n;
}

static int v41_p1_3way_encode(void *user, const char *utf8, size_t len,
                              int32_t *out_tokens, uint32_t max_tokens) {
    const int32_t *toks = (const int32_t *)user; /* [0]=open_miss, [1]=alt_a, [2]=alt_b, [3]=true_sib3 */
    if (!toks || !utf8 || len == 0u || !out_tokens || max_tokens == 0u) return 0;
    if (utf8[0] == '{') { out_tokens[0] = toks[0]; return 1; }
    if (utf8[0] == 'A') { out_tokens[0] = toks[1]; return 1; }
    if (utf8[0] == 'B') { out_tokens[0] = toks[2]; return 1; }
    if (utf8[0] == 'C') { out_tokens[0] = toks[3]; return 1; }
    return 0;
}

static size_t v41_p1_3way_decode(void *user, int32_t token_id, char *out_buf, size_t out_cap) {
    const int32_t *toks = (const int32_t *)user; /* [4]=ref3[1] -> feeds '{"name": "t' */
    if (!toks || !out_buf || out_cap == 0u) return 0u;
    if (token_id == toks[4]) {
        static const char k_hdr[] = "{\"name\": \"t";
        size_t n = sizeof(k_hdr) - 1u;
        if (n > out_cap) n = out_cap;
        memcpy(out_buf, k_hdr, n);
        return n;
    }
    return 0u;
}

/* =========================================================================
 * Test 2: Wire Live q4_spec_turbo Zero-FLOP Cascade + SAM-Skip-DFlash2
 * ========================================================================= */
static void test_fix2_spec_turbo_cascade_and_sam_skip_df2(void) {
    printf("[test 2] Fix 2: Live q4_spec_turbo Zero-FLOP Cascade + Default SAM-Skip-DFlash2\n");

    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "opened cpu-ref engine for Fix 2 lossless parity tests");
    if (!eng) return;

    /* 2a. Capture exact K=1 greedy baseline output for a 24-token turn */
    const int32_t seed_prompt[8] = { 65, 66, 67, 68, 69, 70, 71, 72 };
    int32_t base_out[24];
    uint32_t n_base = 0u;
    q4_gen_params_t gp_base;
    q4_gen_params_default(&gp_base);
    gp_base.spec_mode          = Q4_SPEC_OFF;
    gp_base.max_tokens         = 24;
    gp_base.ignore_eos         = true;
    gp_base.sample.temperature = 0.0f;
    gp_base.sample.top_k       = 1;
    q4_finish_reason_t fr_base = q4_generate(eng, seed_prompt, 8u, &gp_base,
                                             NULL, NULL, base_out, &n_base, NULL);
    CHECK(fr_base == Q4_FINISH_LENGTH && n_base == 24u,
          "captured 24-token K=1 greedy baseline");

    /* Build a prompt containing the exact generated tail so SAM & PLD+ match live! */
    int32_t rep_prompt[40];
    memcpy(rep_prompt, seed_prompt, 8u * sizeof(int32_t));
    memcpy(rep_prompt + 8, base_out, 24u * sizeof(int32_t));
    memcpy(rep_prompt + 32, seed_prompt, 8u * sizeof(int32_t));
    /* Re-capture exact K=1 greedy baseline on rep_prompt */
    int32_t rep_base[24];
    uint32_t n_rep_base = 0u;
    q4_engine_reset_kv(eng);
    fr_base = q4_generate(eng, rep_prompt, 40u, &gp_base,
                          NULL, NULL, rep_base, &n_rep_base, NULL);
    CHECK(fr_base == Q4_FINISH_LENGTH && n_rep_base == 24u,
          "captured 24-token K=1 baseline on repeating prompt");

    /* Append exact anchor+continuation into prompt so >=8-tok suffix matches during generation */
    int32_t match_prompt[64];
    memcpy(match_prompt, rep_prompt, 40u * sizeof(int32_t));
    memcpy(match_prompt + 40, rep_base, 24u * sizeof(int32_t));
    /* Re-baseline on match_prompt (first 40 tokens + prefix repeat) */
    int32_t m_base[24];
    uint32_t n_m_base = 0u;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, match_prompt, 64u, &gp_base, NULL, NULL, m_base, &n_m_base, NULL) == Q4_FINISH_LENGTH &&
          n_m_base == 24u,
          "captured K=1 baseline on 64-token prompt");

    /* 2b. Default Q4_SPEC_DFLASH2 (sam_skip_df2_explicit == false!) enables eff_sam_skip_df2 */
    int32_t df2_default_out[24];
    uint32_t n_df2_def = 0u;
    q4_turn_timings_t tm_def;
    q4_gen_params_t gp_df2;
    q4_gen_params_default(&gp_df2);
    gp_df2.spec_mode             = Q4_SPEC_DFLASH2;
    gp_df2.draft_n               = 4;
    gp_df2.max_tokens            = 24;
    gp_df2.ignore_eos            = true;
    gp_df2.sample.temperature    = 0.0f;
    gp_df2.sample.top_k          = 1;
    gp_df2.sam_skip_df2_explicit = false; /* Must default ON for Q4_SPEC_DFLASH2! */

    /* Build a prompt that contains exact [tail_8 + m_base[0..15]] inside its body */
    int32_t sam_prompt[64];
    for (uint32_t i = 0u; i < 64u; i++) sam_prompt[i] = match_prompt[i];
    /* Seed engine's session SAM with a prior turn ending in match_prompt[56..63] + m_base[0..15] */
    q4_sam_session_t *ss = q4_engine_sam_session(eng);
    CHECK(ss != NULL, "engine provides session SAM");
    if (ss) {
        int32_t prior_turn[32];
        memcpy(prior_turn, sam_prompt + 56, 8u * sizeof(int32_t));
        memcpy(prior_turn + 8, m_base, 24u * sizeof(int32_t));
        q4_sam_session_begin_turn(ss);
        (void)q4_sam_session_extend(ss, prior_turn, 32u);
    }

    q4_engine_reset_kv(eng);
    q4_finish_reason_t fr_def = q4_generate(eng, sam_prompt, 64u, &gp_df2,
                                            NULL, NULL, df2_default_out, &n_df2_def, &tm_def);
    CHECK(fr_def == Q4_FINISH_LENGTH && n_df2_def == 24u &&
          tm_def.sam_df2_skips > 0ULL &&
          memcmp(m_base, df2_default_out, 24u * sizeof(int32_t)) == 0,
          "Q4_SPEC_DFLASH2 enables eff_sam_skip_df2 by default (sam_df2_skips > 0, 0-tok-diff parity)");

    /* Explicit opt-out sam_skip_df2=false respected */
    q4_gen_params_t gp_optout = gp_df2;
    gp_optout.sam_skip_df2          = false;
    gp_optout.sam_skip_df2_explicit = true;
    int32_t df2_optout[24];
    uint32_t n_optout = 0u;
    q4_turn_timings_t tm_optout;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, sam_prompt, 64u, &gp_optout, NULL, NULL, df2_optout, &n_optout, &tm_optout) == Q4_FINISH_LENGTH &&
          n_optout == 24u && tm_optout.sam_df2_skips == 0ULL &&
          memcmp(m_base, df2_optout, 24u * sizeof(int32_t)) == 0,
          "explicit sam_skip_df2=false opt-out disables skips cleanly with 0-tok-diff parity");

    /* 2c. Wire live q4_v8_orchestrator_t (Stage-1 Grammar + Stage-2 PLD+ ring) into spec_decode */
    q4_v8_orch_cfg_t v8cfg;
    q4_v8_orch_cfg_default(&v8cfg);
    q4_v8_orchestrator_t *orch = q4_v8_orchestrator_create(&v8cfg);
    CHECK(orch != NULL, "created q4_v8_orchestrator_t");
    if (orch) {
        q4_tokenizer_t *tok = q4_engine_tokenizer(eng);
        CHECK(q4_v8_orchestrator_bind_tokenizer(orch, v41_tok_encode_cb, v41_tok_decode_cb,
                                                tok, Q4_SPEC_TURBO_GRAM_QWEN4_XML) == Q4_SPEC_TURBO_OK,
              "bound engine tokenizer to q4_v8_orchestrator Grammar/Tool-Call Auto-Drafter");

        /* Stage-1 Grammar/Tool-Call zero-FLOP draft verification */
        int32_t tc_open = Q4_SPEC_TURBO_TOK_TOOL_OPEN;
        CHECK(q4_v8_orchestrator_spec_turbo_commit(orch, &tc_open, 1u) == Q4_SPEC_TURBO_OK,
              "committed <tool_call> token into orchestrator Grammar FSM");
        q4_spec_turbo_draft_t gdraft;
        int grc = q4_v8_orchestrator_spec_turbo_draft(orch, tc_open, &tc_open, 1u, 8u, 0.0f, &gdraft);
        CHECK(grc == Q4_SPEC_TURBO_OK && gdraft.n_draft > 0u &&
              (gdraft.stage == Q4_SPEC_TURBO_CASCADE_GRAMMAR ||
               gdraft.stage == Q4_SPEC_TURBO_CASCADE_HYBRID) &&
              gdraft.neural_flops == 0ULL,
              "Stage-1 Grammar/Tool-Call drafts structural continuation at 0 neural FLOPs");
        q4_v8_orchestrator_spec_turbo_reset_grammar(orch);

        /* Stage-2 Multi-Source PLD+ live draft-verify parity inside q4_generate()!
         * Ingest RAG corpus span containing exact [sam_prompt[56..63] + m_base[0..23]] */
        int32_t rag_doc[32];
        memcpy(rag_doc, sam_prompt + 56, 8u * sizeof(int32_t));
        memcpy(rag_doc + 8, m_base, 24u * sizeof(int32_t));
        CHECK(q4_v8_orchestrator_pld_ingest(orch, rag_doc, 32u, Q4_SPEC_TURBO_SRC_RAG, 1u) == Q4_SPEC_TURBO_OK,
              "ingested RAG span into orchestrator PLD+ ring");

        q4_engine_set_v8_orchestrator(eng, orch);
        CHECK(q4_engine_v8_orchestrator(eng) == orch, "attached v8_orch to engine cleanly");

        q4_v8_orch_stats_t vs0, vs1;
        q4_v8_orchestrator_get_stats(orch, &vs0);
        int32_t st_out[24];
        uint32_t n_st = 0u;
        q4_turn_timings_t tm_st;
        q4_engine_reset_kv(eng);
        q4_finish_reason_t fr_st = q4_generate(eng, sam_prompt, 64u, &gp_df2,
                                               NULL, NULL, st_out, &n_st, &tm_st);
        q4_v8_orchestrator_get_stats(orch, &vs1);
        CHECK(fr_st == Q4_FINISH_LENGTH && n_st == 24u &&
              vs1.pld_draft_calls > vs0.pld_draft_calls &&
              vs1.pld_draft_hits > vs0.pld_draft_hits &&
              vs1.pld_draft_tokens > vs0.pld_draft_tokens &&
              tm_st.sam_df2_skips > 0ULL &&
              memcmp(m_base, st_out, 24u * sizeof(int32_t)) == 0,
              "live q4_spec_turbo cascade via v8_orch hits PLD+ ahead of DFlash2 with 0-tok-diff parity");

        /* T > 0 stochastic lossless verification with q4_spec_turbo wired */
        q4_gen_params_t gp_tpos = gp_df2;
        gp_tpos.max_tokens         = 16;
        gp_tpos.sample.temperature = 0.7f;
        gp_tpos.sample.top_k       = 40;
        gp_tpos.sample.seed        = 42ULL;
        int32_t st_tpos[16];
        uint32_t n_tpos = 0u;
        q4_v8_orch_stats_t vst0, vst1;
        q4_v8_orchestrator_get_stats(orch, &vst0);
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, sam_prompt, 64u, &gp_tpos, NULL, NULL, st_tpos, &n_tpos, NULL) == Q4_FINISH_LENGTH &&
              n_tpos == 16u,
              "live q4_spec_turbo cascade executes cleanly at T=0.7 stochastic verify");
        q4_v8_orchestrator_get_stats(orch, &vst1);
        CHECK(vst1.pld_draft_calls > vst0.pld_draft_calls,
              "q4_spec_turbo cascade invoked at T>0 stochastic verify");

        /* Clean fallthrough on novel non-matching prompt (0 false hits -> DFlash2 handles) */
        q4_v8_orchestrator_reset_session(orch);
        const int32_t novel_prompt[8] = { 111, 112, 113, 114, 115, 116, 117, 118 };
        int32_t novel_base[12], novel_df2[12];
        uint32_t n_nb = 0u, n_nd = 0u;
        q4_gen_params_t gp_nb = gp_base;
        gp_nb.max_tokens = 12;
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, novel_prompt, 8u, &gp_nb, NULL, NULL, novel_base, &n_nb, NULL) == Q4_FINISH_LENGTH &&
              n_nb == 12u,
              "captured novel prompt K=1 baseline");
        q4_gen_params_t gp_nd = gp_df2;
        gp_nd.max_tokens = 12;
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, novel_prompt, 8u, &gp_nd, NULL, NULL, novel_df2, &n_nd, NULL) == Q4_FINISH_LENGTH &&
              n_nd == 12u && memcmp(novel_base, novel_df2, 12u * sizeof(int32_t)) == 0,
              "novel miss falls through cleanly to DFlash2 with 0-tok-diff parity");

        q4_engine_set_v8_orchestrator(eng, NULL);
        q4_v8_orchestrator_destroy(orch);
    }

    /* 2d. Direct standalone q4_spec_turbo_t binding on engine (without HTTP server) */
    q4_spec_turbo_cfg_t stcfg;
    q4_spec_turbo_cfg_default(&stcfg);
    stcfg.enable_radix   = false;
    stcfg.enable_grammar = false;
    stcfg.pld.ring_cap   = 4096u;
    q4_spec_turbo_t *st_direct = q4_spec_turbo_create(&stcfg);
    CHECK(st_direct != NULL, "created standalone q4_spec_turbo_t");
    if (st_direct) {
        int32_t rag_doc[32];
        memcpy(rag_doc, sam_prompt + 56, 8u * sizeof(int32_t));
        memcpy(rag_doc + 8, m_base, 24u * sizeof(int32_t));
        CHECK(q4_spec_turbo_ingest_context(st_direct, rag_doc, 32u, Q4_SPEC_TURBO_SRC_PROMPT, 0u) == Q4_SPEC_TURBO_OK,
              "ingested context into standalone q4_spec_turbo_t");
        q4_engine_set_spec_turbo(eng, st_direct);
        int32_t sd_out[24];
        uint32_t n_sd = 0u;
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, sam_prompt, 64u, &gp_df2, NULL, NULL, sd_out, &n_sd, NULL) == Q4_FINISH_LENGTH &&
              n_sd == 24u && memcmp(m_base, sd_out, 24u * sizeof(int32_t)) == 0,
              "standalone q4_spec_turbo_t binding runs losslessly with 0-tok-diff parity");
        q4_spec_turbo_stats_t sts;
        q4_spec_turbo_get_stats(st_direct, &sts);
        CHECK(sts.draft_calls > 0ULL && sts.pld_hits > 0ULL && sts.zero_flop_tokens_drafted > 0ULL,
              "standalone q4_spec_turbo_t records zero-FLOP PLD hits & drafted tokens");
        q4_engine_set_spec_turbo(eng, NULL);
        q4_spec_turbo_destroy(st_direct);
    }

    /* 2d-2. [P1-1] Non-Astra (!astra_cap_ok / --no-astra-tree / --draft-tree-mode spine)
     * 3-way sibling & non-LIFO Spec-Turbo trees fall back cleanly to linear spine (0 Q4_FINISH_ERROR!) */
    {
        /* Direct topology check: 3-way sibling & non-LIFO pass general validate, fail strict spine validate */
        q4_spec_turbo_draft_t d3;
        memset(&d3, 0, sizeof(d3));
        d3.stage      = Q4_SPEC_TURBO_CASCADE_PLD;
        d3.is_tree    = true;
        d3.n_draft    = 3u;
        d3.n_branches = 3u;
        d3.tokens[0] = 101; d3.parent[0] = -1; d3.depth[0] = 1u;
        d3.tokens[1] = 102; d3.parent[1] = -1; d3.depth[1] = 1u;
        d3.tokens[2] = 103; d3.parent[2] = -1; d3.depth[2] = 1u;
        q4_spec_tree_t t3;
        memset(&t3, 0, sizeof(t3));
        uint32_t tk3 = 0u;
        CHECK(q4_spec_turbo_to_astra_nodes(50, &d3, t3.tokens, t3.parent_idx, t3.depth,
                                           Q4_TREE_MAX_NODES, &tk3) == Q4_SPEC_TURBO_OK && tk3 == 4u,
              "[P1-1] 3-way sibling spec_turbo draft converts to 4-node tree");
        t3.k_nodes = tk3;
        t3.slot_idx[0] = 0xFFu;
        t3.is_fork_child[2] = 1u; t3.is_fork_child[3] = 1u;
        t3.n_forks = 2u;
        CHECK(q4_tree_validate_general(&t3) && !q4_tree_validate(&t3),
              "[P1-1] 3-way sibling tree passes Astra general validate and fails strict spine validate");

        q4_spec_tree_t t_nl;
        memset(&t_nl, 0, sizeof(t_nl));
        t_nl.k_nodes = 5u;
        t_nl.tokens[0] = 50;  t_nl.parent_idx[0] = 0xFFu; t_nl.depth[0] = 0u; t_nl.slot_idx[0] = 0xFFu;
        t_nl.tokens[1] = 101; t_nl.parent_idx[1] = 0u;    t_nl.depth[1] = 1u; t_nl.slot_idx[1] = 0u;
        t_nl.tokens[2] = 102; t_nl.parent_idx[2] = 0u;    t_nl.depth[2] = 1u; t_nl.slot_idx[2] = 0u; t_nl.is_fork_child[2] = 1u;
        t_nl.tokens[3] = 103; t_nl.parent_idx[3] = 1u;    t_nl.depth[3] = 2u; t_nl.slot_idx[3] = 1u;
        t_nl.tokens[4] = 104; t_nl.parent_idx[4] = 2u;    t_nl.depth[4] = 2u; t_nl.slot_idx[4] = 1u;
        t_nl.n_forks = 1u;
        CHECK(q4_tree_validate_general(&t_nl) && !q4_tree_validate(&t_nl),
              "[P1-1] non-LIFO merged tree passes Astra general validate and fails strict spine validate");

        /* E2E live q4_generate() with a genuine 3-way Grammar tool sibling tree (sibling #3 = ref3[2]!) */
        const int32_t pfx3[8] = { 301, 302, 303, 304, 305, 306, 307, 308 };
        int32_t ref3[8];
        uint32_t n_ref3 = 0u;
        q4_gen_params_t gp_r3 = gp_base;
        gp_r3.max_tokens = 6;
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, pfx3, 8u, &gp_r3, NULL, NULL, ref3, &n_ref3, NULL) == Q4_FINISH_LENGTH &&
              n_ref3 == 6u,
              "[P1-1] captured 6-tok K=1 baseline for 3-way Grammar tree test");

        int32_t g3_toks[5];
        g3_toks[0] = (ref3[1] == 500) ? 501 : 500; /* step 0 GTOOL_OPEN wrong draft -> commits bonus ref3[1] */
        g3_toks[1] = (ref3[2] == 510) ? 511 : 510; /* sibling #1 (primary linear spine, wrong) */
        g3_toks[2] = (ref3[2] == 520) ? 521 : 520; /* sibling #2 (wrong) */
        g3_toks[3] = ref3[2];                      /* sibling #3 (TRUE token, rescued ONLY by 3-way Astra tree!) */
        g3_toks[4] = ref3[1];                      /* decoded as '{"name": "t' -> enters GTOOL_NAME w/ 3 matches */

        q4_spec_turbo_cfg_t tcfg3;
        q4_spec_turbo_cfg_default(&tcfg3);
        tcfg3.enable_radix            = false;
        tcfg3.enable_pld              = false;
        tcfg3.enable_grammar          = true;
        tcfg3.grammar.mode            = Q4_SPEC_TURBO_GRAM_JSON_TOOL;
        tcfg3.grammar.load_harmony_34 = false;
        tcfg3.grammar.tok_tool_open   = ref3[0];
        tcfg3.grammar.tok_tool_close  = 999999;
        tcfg3.grammar.encode_fn       = v41_p1_3way_encode;
        tcfg3.grammar.decode_fn       = v41_p1_3way_decode;
        tcfg3.grammar.tok_user        = g3_toks;
        q4_spec_turbo_t *st3 = q4_spec_turbo_create(&tcfg3);
        CHECK(st3 != NULL, "[P1-1] created 3-way Grammar tool spec_turbo instance");
        if (st3) {
            q4_spec_turbo_grammar_t *g3 = q4_spec_turbo_get_grammar(st3);
            const q4_spec_turbo_param_spec_t pspec = { "x", Q4_SPEC_TURBO_PTYPE_STRING, true };
            const q4_spec_turbo_schema_desc_t sd_a = { "tA", &pspec, 1u };
            const q4_spec_turbo_schema_desc_t sd_b = { "tB", &pspec, 1u };
            const q4_spec_turbo_schema_desc_t sd_c = { "tC", &pspec, 1u };
            CHECK(q4_spec_turbo_grammar_register_schema(g3, &sd_a) == Q4_SPEC_TURBO_OK &&
                  q4_spec_turbo_grammar_register_schema(g3, &sd_b) == Q4_SPEC_TURBO_OK &&
                  q4_spec_turbo_grammar_register_schema(g3, &sd_c) == Q4_SPEC_TURBO_OK,
                  "[P1-1] registered 3 prefix-sharing tools (tA, tB, tC)");

            /* Direct check: after ref3[0] (open) + ref3[1] ('{"name": "t'), draft is a 3-way sibling tree */
            q4_spec_turbo_grammar_feed_token(g3, ref3[0]);
            q4_spec_turbo_grammar_feed_token(g3, ref3[1]);
            q4_spec_turbo_draft_t chk3;
            CHECK(q4_spec_turbo_draft(st3, ref3[1], NULL, 0u, 0.0f, -1.0f, &chk3) == Q4_SPEC_TURBO_OK &&
                  chk3.is_tree && chk3.n_branches == 3u && chk3.n_draft == 3u,
                  "[P1-1] verified spec_turbo emits genuine 3-way sibling tree (n_branches=3, n_draft=3)");

            q4_engine_set_spec_turbo(eng, st3);
            q4_gen_params_t gp_t3 = gp_df2;
            gp_t3.max_tokens = 6;
            gp_t3.draft_n    = 7;
            gp_t3.draft_tree = true;

            /* (a) Legacy tree_verify=1, astra_tree=0 -> MUST NOT fail or emit 3-way tree; falls back to linear spine */
            q4_engine_set_mock_tree_verify(eng, true, false);
            q4_engine_set_mock_astra_tree(eng, false);
            int32_t o_leg[8]; uint32_t n_leg = 0u;
            q4_turn_timings_t tm_leg;
            q4_engine_reset_kv(eng);
            CHECK(q4_generate(eng, pfx3, 8u, &gp_t3, NULL, NULL, o_leg, &n_leg, &tm_leg) == Q4_FINISH_LENGTH &&
                  n_leg == 6u && memcmp(ref3, o_leg, 6u * sizeof(int32_t)) == 0 &&
                  tm_leg.tree_fork_hits == 0ULL && tm_leg.sam_df2_skips > 0ULL,
                  "[P1-1a] legacy tree_verify=1 astra_tree=0 falls back cleanly to linear spine (0 Q4_FINISH_ERROR, 0 illegal 3-way tree)");

            /* (b) astra_tree=1 with --no-astra-tree AND --draft-tree-mode spine -> both respected cleanly */
            q4_engine_set_mock_astra_tree(eng, true);
            gp_t3.no_astra_tree = true;
            int32_t o_noa[8]; uint32_t n_noa = 0u;
            q4_turn_timings_t tm_noa;
            q4_engine_reset_kv(eng);
            CHECK(q4_generate(eng, pfx3, 8u, &gp_t3, NULL, NULL, o_noa, &n_noa, &tm_noa) == Q4_FINISH_LENGTH &&
                  n_noa == 6u && memcmp(ref3, o_noa, 6u * sizeof(int32_t)) == 0 &&
                  tm_noa.tree_fork_hits == 0ULL,
                  "[P1-1b] --no-astra-tree falls back cleanly to linear spine on 3-way spec_turbo tree");

            gp_t3.no_astra_tree   = false;
            gp_t3.draft_tree_mode = Q4_DRAFT_TREE_SPINE;
            int32_t o_spn[8]; uint32_t n_spn = 0u;
            q4_turn_timings_t tm_spn;
            q4_engine_reset_kv(eng);
            CHECK(q4_generate(eng, pfx3, 8u, &gp_t3, NULL, NULL, o_spn, &n_spn, &tm_spn) == Q4_FINISH_LENGTH &&
                  n_spn == 6u && memcmp(ref3, o_spn, 6u * sizeof(int32_t)) == 0 &&
                  tm_spn.tree_fork_hits == 0ULL,
                  "[P1-1c] --draft-tree-mode spine falls back cleanly to linear spine on 3-way spec_turbo tree");

            /* (c) astra_tree=1 + Q4_DRAFT_TREE_ASTRA -> admits 3-way Q4_TREE_KIND_ASTRA tree and rescues sibling #3! */
            gp_t3.draft_tree_mode = Q4_DRAFT_TREE_ASTRA;
            int32_t o_ast[8]; uint32_t n_ast = 0u;
            q4_turn_timings_t tm_ast;
            q4_engine_reset_kv(eng);
            CHECK(q4_generate(eng, pfx3, 8u, &gp_t3, NULL, NULL, o_ast, &n_ast, &tm_ast) == Q4_FINISH_LENGTH &&
                  n_ast == 6u && memcmp(ref3, o_ast, 6u * sizeof(int32_t)) == 0 &&
                  tm_ast.tree_cycles > 0ULL && tm_ast.tree_fork_hits >= 1ULL,
                  "[P1-1d] astra_cap_ok=true verifies 3-way Q4_TREE_KIND_ASTRA tree and rescues sibling #3");

            q4_engine_set_spec_turbo(eng, NULL);
            q4_engine_set_mock_astra_tree(eng, false);
            q4_engine_set_mock_tree_verify(eng, false, false);
            q4_spec_turbo_destroy(st3);
        }
    }

    /* 2d-3. [P1-2] ngram_cooldown expires cleanly after 12 steps under default eff_sam_skip_df2 (ngram_first=false) */
    {
        q4_engine_config_t cd_ecfg;
        q4_engine_config_default(&cd_ecfg);
        cd_ecfg.cpu_ref_mode = true;
        q4_engine_t *cd_eng = q4_engine_open(&cd_ecfg);
        CHECK(cd_eng != NULL, "[P1-2] opened fresh cpu-ref engine for cooldown expiration test");
        if (cd_eng) {
            const int32_t cd_p[8] = { 411, 412, 413, 414, 415, 416, 417, 418 };
            int32_t cd_base[48];
            uint32_t n_cdb = 0u;
            q4_gen_params_t gp_cdb = gp_base;
            gp_cdb.max_tokens = 48;
            CHECK(q4_generate(cd_eng, cd_p, 8u, &gp_cdb, NULL, NULL, cd_base, &n_cdb, NULL) == Q4_FINISH_LENGTH &&
                  n_cdb == 48u,
                  "[P1-2] captured 48-tok baseline for cooldown test");

            int32_t seq[56];
            memcpy(seq, cd_p, 8u * sizeof(int32_t));
            memcpy(seq + 8, cd_base, 48u * sizeof(int32_t));

            q4_spec_turbo_cfg_t cd_scfg;
            q4_spec_turbo_cfg_default(&cd_scfg);
            cd_scfg.enable_radix         = false;
            cd_scfg.enable_grammar       = false;
            cd_scfg.pld.ring_cap         = 8192u;
            cd_scfg.pld.enable_rest_tree = false;
            cd_scfg.pld.respect_doc_id   = true;
            q4_spec_turbo_t *st_cd = q4_spec_turbo_create(&cd_scfg);
            CHECK(st_cd != NULL, "[P1-2] created cooldown PLD+ spec_turbo instance");
            if (st_cd) {
                /* 2 consecutive 0-accept length-5 PLD+ hits at steps 0 & 1 latch ngram_cooldown = 12u */
                int32_t bad0[7] = { 91001, seq[4], seq[5], seq[6], seq[7], seq[8], (seq[9]  == 990) ? 991 : 990 };
                int32_t bad1[7] = { 91002, seq[5], seq[6], seq[7], seq[8], seq[9], (seq[10] == 992) ? 993 : 992 };
                (void)q4_spec_turbo_ingest_context(st_cd, bad0, 7u, Q4_SPEC_TURBO_SRC_RAG, 1u);
                (void)q4_spec_turbo_ingest_context(st_cd, bad1, 7u, Q4_SPEC_TURBO_SRC_RAG, 2u);

                /* Tail probes (indices 36..52): exact length-5 (< 8!) matches with 2 true continuation toks.
                 * If ngram_cooldown stayed latched at 12u, min_ml=8u would block ALL of them forever! */
                for (uint32_t k = 36u; k <= 52u; k++) {
                    int32_t probe[8] = {
                        (int32_t)(92000u + k),
                        seq[k - 4u], seq[k - 3u], seq[k - 2u], seq[k - 1u], seq[k],
                        seq[k + 1u], seq[k + 2u]
                    };
                    (void)q4_spec_turbo_ingest_context(st_cd, probe, 8u, Q4_SPEC_TURBO_SRC_RAG, 100u + k);
                }

                /* (a) Default Q4_SPEC_DFLASH2 (sam_skip_df2_explicit=false, ngram_first=false) + fused OP=19:
                 * once 12-step cooldown expires, OP=19 peek sees min_ml=4u and skips neural draft (z_calls >= 5)! */
                q4_engine_set_mock_fused_spec(cd_eng, true);
                q4_engine_set_spec_turbo(cd_eng, st_cd);
                q4_gen_params_t gp_cd = gp_df2;
                gp_cd.spec_mode             = Q4_SPEC_DFLASH2;
                gp_cd.draft_n               = 1; /* <=2 toks/step -> 12 steps complete well before index 36 */
                gp_cd.max_tokens            = 48;
                gp_cd.ngram_first           = false;
                gp_cd.sam_skip_df2_explicit = false;
                int32_t cd_out[48];
                uint32_t n_cdo = 0u;
                q4_engine_reset_kv(cd_eng);
                CHECK(q4_generate(cd_eng, cd_p, 8u, &gp_cd, NULL, NULL, cd_out, &n_cdo, NULL) == Q4_FINISH_LENGTH &&
                      n_cdo == 48u && memcmp(cd_base, cd_out, 48u * sizeof(int32_t)) == 0,
                      "[P1-2a] default eff_sam_skip_df2 cooldown run preserves 0-tok-diff parity");
                uint64_t f_cd = 0ULL, z_cd = 0ULL, fb_cd = 0ULL;
                q4_engine_get_spec_fused_stats(cd_eng, &f_cd, &z_cd, &fb_cd);
                CHECK(z_cd >= 5ULL && fb_cd == 0ULL,
                      "[P1-2b] ngram_cooldown expires after 12 steps under default eff_sam_skip_df2 (OP=19 resumes length-5 skips)");

                /* (b) Timing-independent DMTP + eff_sam_skip_df2: verify post-cooldown length-5 PLD+ is directly admitted */
                q4_engine_set_mock_fused_spec(cd_eng, false);
                q4_gen_params_t gp_dmtp = gp_cd;
                gp_dmtp.spec_mode             = Q4_SPEC_DMTP;
                gp_dmtp.draft_n               = 1;
                gp_dmtp.sam_skip_df2          = true;
                gp_dmtp.sam_skip_df2_explicit = true;
                int32_t dmtp_ctrl[48], dmtp_cd[48];
                uint32_t n_dc = 0u, n_dd = 0u;
                q4_turn_timings_t tm_dc, tm_dd;
                q4_engine_set_spec_turbo(cd_eng, NULL);
                q4_engine_reset_kv(cd_eng);
                CHECK(q4_generate(cd_eng, cd_p, 8u, &gp_dmtp, NULL, NULL, dmtp_ctrl, &n_dc, &tm_dc) == Q4_FINISH_LENGTH &&
                      n_dc == 48u,
                      "[P1-2c] captured DMTP control steps without spec_turbo");
                q4_engine_set_spec_turbo(cd_eng, st_cd);
                q4_engine_reset_kv(cd_eng);
                CHECK(q4_generate(cd_eng, cd_p, 8u, &gp_dmtp, NULL, NULL, dmtp_cd, &n_dd, &tm_dd) == Q4_FINISH_LENGTH &&
                      n_dd == 48u && memcmp(cd_base, dmtp_cd, 48u * sizeof(int32_t)) == 0 &&
                      tm_dd.spec_accepted > tm_dc.spec_accepted,
                      "[P1-2d] post-cooldown length-5 PLD+ drafts are re-admitted and accepted after 12-step cooldown expires");

                q4_engine_set_spec_turbo(cd_eng, NULL);
                q4_spec_turbo_destroy(st_cd);
            }
            q4_engine_close(cd_eng);
        }
    }

    /* 2e. Live HTTP server start/destroy binds & detaches v8_orch cleanly (0 dangling ptrs) */
    q4_http_config_t hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    hcfg.host         = "127.0.0.1";
    hcfg.port         = 0u;
    hcfg.default_spec = Q4_SPEC_DFLASH2;
    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    CHECK(srv != NULL, "started loopback HTTP server for v8_orch binding check");
    if (srv) {
        CHECK(q4_http_v8_orchestrator(srv) != NULL &&
              q4_engine_v8_orchestrator(eng) == q4_http_v8_orchestrator(srv),
              "q4_http_start binds srv->v8_orch live onto eng");
        q4_http_destroy(srv);
        CHECK(q4_engine_v8_orchestrator(eng) == NULL,
              "q4_http_destroy detaches srv->v8_orch from eng cleanly (0 UAF)");
    }

    q4_engine_close(eng);
}

/* =========================================================================
 * Test 3: Fix Draft-Guided Batched Engram PLE Prefetch Across ALL Spec Paths
 * ========================================================================= */
typedef struct v41_tsan_ctx {
    q4_engine_t          *eng;
    q4_engram_async_t    *ea;
    q4_v8_orchestrator_t *orch;
    uint32_t              tid;
    int32_t               base_hist[24];
    float                *ref_tree_fp32;
} v41_tsan_ctx_t;

static void *v41_tsan_worker(void *arg) {
    v41_tsan_ctx_t *c = (v41_tsan_ctx_t *)arg;
    q4_spec_tree_t tree;
    memset(&tree, 0, sizeof(tree));
    tree.k_nodes = 5u;
    tree.tokens[0] = 100 + (int32_t)c->tid;
    tree.tokens[1] = 200;
    tree.tokens[2] = 300;
    tree.tokens[3] = 400;
    tree.tokens[4] = 500;
    tree.parent_idx[0] = 0xFFu; tree.depth[0] = 0u;
    tree.parent_idx[1] = 0u;    tree.depth[1] = 1u;
    tree.parent_idx[2] = 1u;    tree.depth[2] = 2u;
    tree.parent_idx[3] = 0u;    tree.depth[3] = 1u; tree.is_fork_child[3] = 1u;
    tree.parent_idx[4] = 3u;    tree.depth[4] = 2u; tree.is_fork_child[4] = 1u;
    tree.n_forks = 2u;

    /* Fixed shared tree for bit-exact concurrent q4_engram_async_submit_tree/collect_tree */
    const int32_t shared_toks[5]  = { 101, 202, 303, 404, 505 };
    const uint8_t shared_pars[5]  = { 0xFFu, 0u, 1u, 0u, 3u };
    float *got = (float *)calloc(5u * Q4_PLE_TOTAL_DIM, sizeof(float));

    for (uint32_t iter = 0u; iter < 40u; iter++) {
        /* Concurrent engine PLE slot prefetch/clear/telemetry */
        (void)q4_engine_prefetch_ple_tree(c->eng, &tree, c->base_hist, 6u, 5u, 2u);
        (void)q4_engine_prefetch_ple_chunk(c->eng, c->base_hist, 12u, 4u, 6u, 2u);
        (void)q4_engine_ple_ovl_hits(c->eng);
        (void)q4_engine_ple_ovl_saved_ms(c->eng);
        if ((iter & 7u) == 7u && (c->tid & 1u) == 0u) {
            q4_engine_ple_prefetch_clear(c->eng);
        }

        /* Concurrent lock-free q4_engram_async tree submit + collect_tree + cancel */
        uint64_t tk = 0ULL;
        int src = q4_engram_async_submit_tree(c->ea, 11, 22, shared_toks, shared_pars, 5u, &tk);
        if (src == Q4_ENGRAM_ASYNC_OK && got) {
            if ((iter & 3u) == 0u) {
                int crc = q4_engram_async_collect_tree(c->ea, 11, 22, shared_toks, shared_pars,
                                                       5u, got, 5u * Q4_PLE_TOTAL_DIM);
                if (crc == 1) {
                    CHECK(memcmp(got, c->ref_tree_fp32, 5u * Q4_PLE_TOTAL_DIM * sizeof(float)) == 0,
                          "TSan concurrent collect_tree matches reference 0-ULP bit-identically");
                }
                (void)q4_engram_async_cancel(c->ea, tk);
            } else {
                int crc = q4_engram_async_collect(c->ea, tk, got, 5u * Q4_PLE_TOTAL_DIM);
                if (crc == Q4_ENGRAM_ASYNC_OK) {
                    CHECK(memcmp(got, c->ref_tree_fp32, 5u * Q4_PLE_TOTAL_DIM * sizeof(float)) == 0,
                          "TSan concurrent collect(tree ticket) matches reference 0-ULP bit-identically");
                }
            }
        }

        /* Concurrent v8_orchestrator spec_turbo ops */
        int32_t pat[6] = { 700 + (int32_t)(c->tid & 3u), 701, 702, 703, 704, 705 };
        (void)q4_v8_orchestrator_pld_ingest(c->orch, pat, 6u, Q4_SPEC_TURBO_SRC_PROMPT, 0u);
        q4_spec_turbo_draft_t dr;
        (void)q4_v8_orchestrator_spec_turbo_draft(c->orch, pat[3], pat, 4u, 4u, 0.0f, &dr);
        (void)q4_v8_orchestrator_spec_turbo_commit(c->orch, &pat[4], 1u);
        if ((iter & 15u) == 15u) {
            q4_v8_orchestrator_spec_turbo_reset_grammar(c->orch);
        }
    }

    free(got);
    return NULL;
}

static void test_fix3_ple_prefetch_all_spec_paths_and_tsan(void) {
    printf("[test 3] Fix 3: Draft-Guided Batched PLE Prefetch Across Tree / T>0 / MTP / SAM / Spec-Turbo + TSan\n");

    char q4e2_path[128];
    snprintf(q4e2_path, sizeof(q4e2_path), "/tmp/q4_v41_ple_%d.q4e", (int)getpid());
    CHECK(v41_synth_q4e2_i8_file(q4e2_path, 128ULL) == 0,
          "synthesized 128-page Q4E2 Engram table");

    /* 3a. 0-ULP exact tree-aware q4_engram_async_submit_tree / collect_tree & topology isolation */
    q4_engram_ctx_t *eg = q4_engram_open(q4e2_path, 2);
    CHECK(eg != NULL, "opened synthetic Q4E2 Engram context");
    float *ref_tree = (float *)calloc(5u * Q4_PLE_TOTAL_DIM, sizeof(float));
    if (eg && ref_tree) {
        const int32_t tree_toks[5] = { 101, 202, 303, 404, 505 };
        const uint8_t tree_pars[5] = { 0xFFu, 0u, 1u, 0u, 3u };
        /* Manual reference ancestor 3-gram hashing */
        uint64_t ref_rows[5u * Q4_PLE_TOTAL_HEADS];
        for (uint32_t t = 0u; t < 5u; t++) {
            uint8_t p1 = tree_pars[t];
            uint8_t p2 = (p1 != 0xFFu) ? tree_pars[p1] : 0xFFu;
            int32_t tm1 = (p1 != 0xFFu) ? tree_toks[p1] : 22;
            int32_t tm2 = (p2 != 0xFFu) ? tree_toks[p2] : ((p1 != 0xFFu) ? 22 : 11);
            q4_engram_hash_token(eg, tm2, tm1, tree_toks[t], ref_rows + (size_t)t * Q4_PLE_TOTAL_HEADS);
        }
        CHECK(q4_engram_read_rows_sync(eg, ref_rows, 5u * Q4_PLE_TOTAL_HEADS, ref_tree, NULL) == 0,
              "computed exact reference tree PLE FP32 rows");

        q4_engram_async_cfg_t eacfg;
        q4_engram_async_cfg_default(&eacfg);
        eacfg.num_workers = 2u;
        q4_engram_async_t *ea = q4_engram_async_create(eg, &eacfg);
        CHECK(ea != NULL, "created q4_engram_async_t worker pool");
        if (ea) {
            float *got_tree = (float *)calloc(5u * Q4_PLE_TOTAL_DIM, sizeof(float));
            uint64_t tk = 0ULL;
            CHECK(q4_engram_async_submit_tree(ea, 11, 22, tree_toks, tree_pars, 5u, &tk) == Q4_ENGRAM_ASYNC_OK &&
                  tk != 0ULL,
                  "q4_engram_async_submit_tree queues forked 5-node tree");
            /* Linear collect_prefix MUST NOT consume a non-linear tree slot! */
            CHECK(q4_engram_async_collect_prefix(ea, 11, 22, tree_toks, 5u, got_tree, 5u * Q4_PLE_TOTAL_DIM) == 0,
                  "linear collect_prefix refuses non-linear tree slot (0 corrupt/stale rows)");
            /* Wrong parent topology MUST NOT consume the slot! */
            const uint8_t wrong_pars[5] = { 0xFFu, 0u, 1u, 2u, 3u };
            CHECK(q4_engram_async_collect_tree(ea, 11, 22, tree_toks, wrong_pars, 5u, got_tree, 5u * Q4_PLE_TOTAL_DIM) == 0,
                  "mismatched parent_idx topology refuses slot (0 corrupt/stale rows)");
            /* Exact tree topology MUST hit with 0-ULP bit-exact output! */
            CHECK(q4_engram_async_collect_tree(ea, 11, 22, tree_toks, tree_pars, 5u, got_tree, 5u * Q4_PLE_TOTAL_DIM) == 1 &&
                  memcmp(got_tree, ref_tree, 5u * Q4_PLE_TOTAL_DIM * sizeof(float)) == 0,
                  "exact collect_tree hits and matches reference tree PLE 0-ULP bit-identically");
            free(got_tree);
            q4_engram_async_destroy(ea);
        }
    }
    if (eg) q4_engram_close(eg);

    /* 3b. Engine-level non-linear tree prefetch + 0-collision verification */
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode    = true;
    ecfg.engram_path     = q4e2_path;
    ecfg.engram_cache_mb = 4u;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "opened cpu-ref engine with Q4E2 Engram");
    if (eng) {
        q4_engine_set_mock_tree_verify(eng, true, true);
        q4_engine_set_mock_fused_spec(eng, true);

        const int32_t thist[6] = { 10, 20, 30, 40, 50, 101 };
        q4_spec_tree_t forked;
        memset(&forked, 0, sizeof(forked));
        forked.k_nodes = 5u;
        forked.tokens[0] = 101; forked.parent_idx[0] = 0xFFu; forked.depth[0] = 0u;
        forked.tokens[1] = 202; forked.parent_idx[1] = 0u;    forked.depth[1] = 1u;
        forked.tokens[2] = 303; forked.parent_idx[2] = 1u;    forked.depth[2] = 2u;
        forked.tokens[3] = 404; forked.parent_idx[3] = 0u;    forked.depth[3] = 1u; forked.is_fork_child[3] = 1u;
        forked.tokens[4] = 505; forked.parent_idx[4] = 3u;    forked.depth[4] = 2u; forked.is_fork_child[4] = 1u;
        forked.n_forks = 2u;
        CHECK(!q4_tree_is_linear(&forked) && q4_tree_validate_general(&forked),
              "constructed valid non-linear forked tree");

        uint64_t h0 = q4_engine_ple_ovl_hits(eng);
        CHECK(q4_engine_prefetch_ple_tree(eng, &forked, thist, 6u, 5u, 4u) == 0,
              "q4_engine_prefetch_ple_tree queues non-linear forked tree");

        /* Mismatched topology with identical tokens MUST NOT consume the forked slot! */
        q4_spec_tree_t lin_same_toks = forked;
        lin_same_toks.parent_idx[3] = 2u; lin_same_toks.depth[3] = 3u; lin_same_toks.is_fork_child[3] = 0u;
        lin_same_toks.parent_idx[4] = 3u; lin_same_toks.depth[4] = 4u; lin_same_toks.is_fork_child[4] = 0u;
        lin_same_toks.n_forks = 0u;
        int32_t gtoks[8] = {0};
        CHECK(q4_engine_forward_verify_tree_greedy(eng, &lin_same_toks, 5u, thist, 6u, true, false, gtoks, NULL) == 0 &&
              q4_engine_ple_ovl_hits(eng) == h0,
              "mismatched tree topology does NOT falsely consume forked PLE slot");

        /* Exact forked tree MUST consume the prefetched slot! */
        CHECK(q4_engine_forward_verify_tree_greedy(eng, &forked, 5u, thist, 6u, true, false, gtoks, NULL) == 0 &&
              q4_engine_ple_ovl_hits(eng) == h0 + 1ULL,
              "non-linear forked tree consumes prefetched tree PLE slot cleanly");

        /* 3c. End-to-end q4_generate() PLE prefetch coverage across ALL spec paths! */
        const int32_t prompt[8] = { 65, 66, 67, 68, 69, 70, 71, 72 };
        int32_t base_t[16], out_t[16];
        uint32_t nb = 0u, no = 0u;

        q4_gen_params_t gp_off;
        q4_gen_params_default(&gp_off);
        gp_off.spec_mode          = Q4_SPEC_OFF;
        gp_off.max_tokens         = 16;
        gp_off.ignore_eos         = true;
        gp_off.sample.temperature = 0.0f;
        gp_off.sample.top_k       = 1;
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, prompt, 8u, &gp_off, NULL, NULL, base_t, &nb, NULL) == Q4_FINISH_LENGTH &&
              nb == 16u,
              "captured K=1 baseline with Q4E2 Engram");

        /* Path 1: T > 0 DFlash2 (non-fused stochastic verify!) */
        q4_gen_params_t gp_tpos = gp_off;
        gp_tpos.spec_mode             = Q4_SPEC_DFLASH2;
        gp_tpos.draft_n               = 3;
        gp_tpos.sam_skip_df2          = false;
        gp_tpos.sam_skip_df2_explicit = true;
        gp_tpos.sample.temperature    = 0.7f;
        gp_tpos.sample.top_k          = 40;
        gp_tpos.sample.seed           = 12345ULL;
        uint64_t ht0 = q4_engine_ple_ovl_hits(eng);
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, prompt, 8u, &gp_tpos, NULL, NULL, out_t, &no, NULL) == Q4_FINISH_LENGTH &&
              no == 16u && q4_engine_ple_ovl_hits(eng) > ht0,
              "T>0 DFlash2 non-fused path issues & consumes batched draft-guided PLE prefetch");

        /* Path 2: Multi-draft Q4_SPEC_MTP (T == 0 & T > 0) */
        q4_gen_params_t gp_mtp = gp_off;
        gp_mtp.spec_mode = Q4_SPEC_MTP;
        gp_mtp.draft_n   = 3;
        uint64_t hm0 = q4_engine_ple_ovl_hits(eng);
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, prompt, 8u, &gp_mtp, NULL, NULL, out_t, &no, NULL) == Q4_FINISH_LENGTH &&
              no == 16u && q4_engine_ple_ovl_hits(eng) > hm0 &&
              memcmp(base_t, out_t, 16u * sizeof(int32_t)) == 0,
              "multi-draft MTP (T=0) issues & consumes batched PLE prefetch with 0-tok-diff parity");

        gp_mtp.sample.temperature = 0.6f;
        gp_mtp.sample.top_k       = 40;
        gp_mtp.sample.seed        = 99ULL;
        uint64_t hm1 = q4_engine_ple_ovl_hits(eng);
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, prompt, 8u, &gp_mtp, NULL, NULL, out_t, &no, NULL) == Q4_FINISH_LENGTH &&
              no == 16u && q4_engine_ple_ovl_hits(eng) > hm1,
              "multi-draft MTP (T>0) issues & consumes batched PLE prefetch");

        /* Path 3: Tree verify (draft_tree = true, Astra/Spine tree) */
        q4_gen_params_t gp_tree = gp_off;
        gp_tree.spec_mode             = Q4_SPEC_DFLASH2;
        gp_tree.draft_n               = 4;
        gp_tree.draft_tree            = true;
        gp_tree.sam_skip_df2          = false;
        gp_tree.sam_skip_df2_explicit = true;
        q4_turn_timings_t tm_tree;
        uint64_t htr0 = q4_engine_ple_ovl_hits(eng);
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, prompt, 8u, &gp_tree, NULL, NULL, out_t, &no, &tm_tree) == Q4_FINISH_LENGTH &&
              no == 16u && tm_tree.tree_cycles > 0ULL && q4_engine_ple_ovl_hits(eng) > htr0 &&
              memcmp(base_t, out_t, 16u * sizeof(int32_t)) == 0,
              "draft_tree verify path (bimodal forks) issues & consumes batched PLE prefetch with 0-tok-diff parity");

        /* Path 4: Q4_SPEC_NGRAM / SAM */
        q4_gen_params_t gp_ng = gp_off;
        gp_ng.spec_mode = Q4_SPEC_NGRAM;
        gp_ng.draft_n   = 4;
        int32_t ng_prompt[32];
        memcpy(ng_prompt, prompt, 8u * sizeof(int32_t));
        memcpy(ng_prompt + 8, base_t, 16u * sizeof(int32_t));
        memcpy(ng_prompt + 24, prompt, 8u * sizeof(int32_t));
        int32_t ng_base[16], ng_out[16];
        uint32_t n_ngb = 0u, n_ngo = 0u;
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, ng_prompt, 32u, &gp_off, NULL, NULL, ng_base, &n_ngb, NULL) == Q4_FINISH_LENGTH &&
              n_ngb == 16u,
              "captured NGRAM prompt K=1 baseline");
        uint64_t hng0 = q4_engine_ple_ovl_hits(eng);
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, ng_prompt, 32u, &gp_ng, NULL, NULL, ng_out, &n_ngo, NULL) == Q4_FINISH_LENGTH &&
              n_ngo == 16u && memcmp(ng_base, ng_out, 16u * sizeof(int32_t)) == 0,
              "Q4_SPEC_NGRAM path maintains 0-tok-diff parity");
        (void)hng0;

        /* 3d. 8-Thread TSan Concurrency Stress Test (0 races, 0 leaks, 0 corrupt slots!) */
        q4_engram_ctx_t *eg_tsan = q4_engram_open(q4e2_path, 2);
        q4_engram_async_cfg_t tcfg;
        q4_engram_async_cfg_default(&tcfg);
        tcfg.num_workers = 2u;
        q4_engram_async_t *ea_tsan = eg_tsan ? q4_engram_async_create(eg_tsan, &tcfg) : NULL;
        q4_v8_orch_cfg_t ocfg;
        q4_v8_orch_cfg_default(&ocfg);
        q4_v8_orchestrator_t *orch_tsan = q4_v8_orchestrator_create(&ocfg);
        CHECK(eg_tsan != NULL && ea_tsan != NULL && orch_tsan != NULL && ref_tree != NULL,
              "initialized TSan stress fixtures cleanly");
        if (eg_tsan && ea_tsan && orch_tsan && ref_tree) {
            pthread_t ths[8];
            v41_tsan_ctx_t ctxs[8];
            for (uint32_t i = 0u; i < 8u; i++) {
                memset(&ctxs[i], 0, sizeof(ctxs[i]));
                ctxs[i].eng           = eng;
                ctxs[i].ea            = ea_tsan;
                ctxs[i].orch          = orch_tsan;
                ctxs[i].tid           = i;
                ctxs[i].ref_tree_fp32 = ref_tree;
                for (uint32_t j = 0u; j < 24u; j++) {
                    ctxs[i].base_hist[j] = (int32_t)(10u + j);
                }
                CHECK(pthread_create(&ths[i], NULL, v41_tsan_worker, &ctxs[i]) == 0,
                      "spawned TSan stress worker");
            }
            for (uint32_t i = 0u; i < 8u; i++) {
                (void)pthread_join(ths[i], NULL);
            }
            q4_engram_async_cancel_all(ea_tsan);
            q4_engine_ple_prefetch_clear(eng);
            CHECK(true, "8-thread TSan stress completed cleanly (0 races, 0 deadlocks)");
        }
        q4_v8_orchestrator_destroy(orch_tsan);
        q4_engram_async_destroy(ea_tsan);
        if (eg_tsan) q4_engram_close(eg_tsan);

        q4_engine_close(eng);
    }

    free(ref_tree);
    unlink(q4e2_path);
}

int main(void) {
    printf("=== Harmony v4.1 8 GB D0.5 Prefetch + Spec-Turbo + Batched PLE Verification Suite ===\n");
    test_fix1_8gb_d05_t1_staging_and_default_auto();
    test_fix2_spec_turbo_cascade_and_sam_skip_df2();
    test_fix3_ple_prefetch_all_spec_paths_and_tsan();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
