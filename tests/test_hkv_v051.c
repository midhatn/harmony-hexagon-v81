/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_hkv_v051.c - Comprehensive Standalone + ASan/UBSan/LSan Test Suite
 *                         for Track 4.2-5 HorizonKV v0.2.1-v0.5.1 Enhancements
 *
 * Verifies all 7 clean-room C11 modules:
 *   1. layer % R Staggered QSA Block Refresh + cos < 0.55-Guarded ri=16 Policy
 *   2. Layerwise Prefill L4 KV Spill Planner & Single-Layer Streaming Executor
 *   3. Width-Debiased SBOX Upper-Bound Stage-1a Pruning (0 extra disk bytes, 100% recall)
 *   4. Active <think> Draft-Page GC (Delta-Softmax + 0 B UFS wear + Survival-Time RoPE)
 *   5. Adaptive 3-Tier Host-RAM / UFS Auto-Tiering Policy (16 GB vs 12 GB vs 8 GB + HyperOS)
 *   6. Ephemeral ARMv8 AES-256-GCM AEAD + 0 ms Crypto-Shredding (NIST SP 800-38D KATs)
 *   7. Generation-Isolated Append-Only .q4state Delta Log (multi-branch, rollback, crash recovery)
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "q4_hkv_v051.h"
#include "q4_kv_aead.h"
#include "q4_flashadapter_kv.h"
#include "q4_kv_snapshot.h"
#include "q4_runtime.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static pthread_mutex_t g_chk_mu = PTHREAD_MUTEX_INITIALIZER;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        pthread_mutex_lock(&g_chk_mu);                                            \
        if (cond) {                                                               \
            g_pass++;                                                             \
        } else {                                                                  \
            g_fail++;                                                             \
            fprintf(stderr, "[HKV051 FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);\
        }                                                                         \
        pthread_mutex_unlock(&g_chk_mu);                                          \
    } while (0)

/* ---- Deterministic PRNG & Hex / Temp Dir Helpers ---- */

static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static float rng_uniform(uint64_t *st) {
    uint32_t u = (uint32_t)(rng_next(st) >> 40);
    return ((float)u / (float)(1u << 24)) * 2.0f - 1.0f;
}

static void fill_rand_f32(float *dst, uint32_t n, uint64_t *st, float scale) {
    for (uint32_t i = 0u; i < n; ++i) {
        dst[i] = rng_uniform(st) * scale;
    }
}

static void hex_to_bytes(const char *hex, uint8_t *out, size_t n_bytes) {
    for (size_t i = 0u; i < n_bytes; ++i) {
        unsigned int v = 0u;
        (void)sscanf(hex + i * 2u, "%2x", &v);
        out[i] = (uint8_t)v;
    }
}

static void rm_tree(const char *dir) {
    if (!dir || !dir[0]) return;
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *de;
    char p[768];
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        int n = snprintf(p, sizeof(p), "%s/%s", dir, de->d_name);
        if (n <= 0 || (size_t)n >= sizeof(p)) continue;
        struct stat st;
        if (lstat(p, &st) == 0 && S_ISDIR(st.st_mode)) {
            rm_tree(p);
        } else {
            (void)unlink(p);
        }
    }
    closedir(d);
    (void)rmdir(dir);
}

static int make_tmp_dir(char out[256], const char *tag) {
    const char *base = getenv("TMPDIR");
    if (!base || !base[0]) base = "/tmp";
    size_t blen = strlen(base);
    while (blen > 1u && base[blen - 1u] == '/') blen--;
    int n = snprintf(out, 256u, "%.*s/q4_hkv051_%s_%d_XXXXXX",
                     (int)blen, base, tag, (int)getpid());
    if (n <= 0 || (size_t)n >= 256u) return -1;
    return (mkdtemp(out) != NULL) ? 0 : -1;
}

static void apply_fresh_rope_k(float k_512[512],
                               uint32_t pos,
                               uint32_t rotary_dim,
                               double rope_theta,
                               bool half_split) {
    const uint32_t half = rotary_dim >> 1u;
    for (uint32_t m = 0u; m < half; ++m) {
        double inv_freq = pow(rope_theta, -2.0 * (double)m / (double)rotary_dim);
        double ang = (double)pos * inv_freq;
        double cs = cos(ang);
        double sn = sin(ang);
        uint32_t i0 = half_split ? m : (m * 2u);
        uint32_t i1 = half_split ? (m + half) : (m * 2u + 1u);
        for (uint32_t kh = 0u; kh < Q4_FA_KV_HEADS; ++kh) {
            float *head = k_512 + (size_t)kh * (size_t)Q4_FA_HEAD_DIM;
            double x0 = (double)head[i0];
            double x1 = (double)head[i1];
            head[i0] = (float)(x0 * cs - x1 * sn);
            head[i1] = (float)(x0 * sn + x1 * cs);
        }
    }
}

/* =========================================================================
 * Test 1: Enhancement 1 - layer % R Staggered Refresh + Guarded ri=16
 * ========================================================================= */
static void test_01_staggered_refresh_and_ri16(void) {
    q4_hkv_refresh_policy_t pol;
    q4_hkv_refresh_policy_default(&pol);
    CHECK(pol.n_qsa_layers == 10u && pol.refresh_interval == 8u &&
          !pol.allow_extended_ri16 && pol.stagger_by_layer && pol.has_drift_guard &&
          fabsf(pol.drift_cos_tau - 0.55f) < 1e-6f,
          "E1 default policy stays conservative (R=8, allow_extended_ri16=false, stagger=true, tau=0.55)");
    CHECK(q4_hkv_refresh_policy_validate(&pol) == Q4_HKV_OK, "E1 default policy validates");

    /* Fail-closed checks */
    q4_hkv_refresh_policy_t bad = pol;
    bad.refresh_interval = 16u; /* allow_extended_ri16 is still false -> MUST reject! */
    CHECK(q4_hkv_refresh_policy_validate(&bad) == Q4_HKV_ERR_INVALID_ARG,
          "E1 reject R=16 when allow_extended_ri16=false");

    bad = pol;
    bad.allow_extended_ri16 = true;
    bad.refresh_interval    = 17u;
    CHECK(q4_hkv_refresh_policy_validate(&bad) == Q4_HKV_ERR_INVALID_ARG,
          "E1 reject R=17 > 16");

    bad = pol;
    bad.allow_extended_ri16 = true;
    bad.refresh_interval    = 16u;
    bad.has_drift_guard     = false;
    CHECK(q4_hkv_refresh_policy_validate(&bad) == Q4_HKV_ERR_INVALID_ARG,
          "E1 reject unguarded R=16");

    bad = pol;
    bad.allow_extended_ri16 = true;
    bad.refresh_interval    = 16u;
    bad.drift_cos_tau       = 0.54f;
    CHECK(q4_hkv_refresh_policy_validate(&bad) == Q4_HKV_ERR_INVALID_ARG,
          "E1 reject tau=0.54 < 0.55");

    bad = pol;
    bad.allow_extended_ri16 = true;
    bad.refresh_interval    = 16u;
    bad.drift_cos_tau       = NAN;
    CHECK(q4_hkv_refresh_policy_validate(&bad) == Q4_HKV_ERR_INVALID_ARG,
          "E1 reject NaN tau");

    /* Valid guarded R=16 opt-in */
    q4_hkv_refresh_policy_t pol16 = pol;
    pol16.allow_extended_ri16 = true;
    pol16.refresh_interval    = 16u;
    pol16.drift_cos_tau       = 0.55f;
    CHECK(q4_hkv_refresh_policy_validate(&pol16) == Q4_HKV_OK,
          "E1 accept guarded opt-in R=16 with tau=0.55");

    /* Spike comparison: unstaggered R=8 vs staggered R=8 vs staggered R=16 across 64 decode steps */
    float q_steady[Q4_FA_IDX_Q_FLOATS];
    float q_drifted[Q4_FA_IDX_Q_FLOATS];
    uint64_t rng = 0x1122334455667788ULL;
    for (uint32_t i = 0u; i < Q4_FA_IDX_Q_FLOATS; ++i) {
        q_steady[i]  = rng_uniform(&rng);
        q_drifted[i] = -q_steady[i]; /* cos = -1.0 < 0.55 */
    }

    q4_hkv_refresh_policy_t pol8_unstag = pol;
    pol8_unstag.stagger_by_layer = false;

    q4_hkv_stagger_scheduler_t s_unstag8, s_stag8, s_stag16;
    CHECK(q4_hkv_stagger_init(&s_unstag8, &pol8_unstag) == Q4_HKV_OK, "E1 init unstaggered R=8");
    CHECK(q4_hkv_stagger_init(&s_stag8, &pol) == Q4_HKV_OK, "E1 init staggered R=8");
    CHECK(q4_hkv_stagger_init(&s_stag16, &pol16) == Q4_HKV_OK, "E1 init staggered R=16");

    for (uint64_t step = 0ULL; step < 64ULL; ++step) {
        uint32_t seq_len = 8192u + (uint32_t)step;
        for (uint32_t l = 0u; l < 10u; ++l) {
            q4_hkv_refresh_decision_t d;
            CHECK(q4_hkv_stagger_eval(&s_unstag8, l, step, seq_len, q_steady, &d) == Q4_HKV_OK, "eval u8");
            if (d.should_refresh) q4_hkv_stagger_commit_refresh(&s_unstag8, l, step, seq_len, q_steady, d.reason);
            else q4_hkv_stagger_commit_reuse(&s_unstag8, l);

            CHECK(q4_hkv_stagger_eval(&s_stag8, l, step, seq_len, q_steady, &d) == Q4_HKV_OK, "eval s8");
            if (d.should_refresh) q4_hkv_stagger_commit_refresh(&s_stag8, l, step, seq_len, q_steady, d.reason);
            else q4_hkv_stagger_commit_reuse(&s_stag8, l);

            CHECK(q4_hkv_stagger_eval(&s_stag16, l, step, seq_len, q_steady, &d) == Q4_HKV_OK, "eval s16");
            if (d.should_refresh) q4_hkv_stagger_commit_refresh(&s_stag16, l, step, seq_len, q_steady, d.reason);
            else q4_hkv_stagger_commit_reuse(&s_stag16, l);
        }
    }

    q4_hkv_stagger_stats_t st_u8, st_s8, st_s16;
    q4_hkv_stagger_get_stats(&s_unstag8, &st_u8);
    q4_hkv_stagger_get_stats(&s_stag8, &st_s8);
    q4_hkv_stagger_get_stats(&s_stag16, &st_s16);

    CHECK(st_u8.max_concurrent_steady_layers == 10u, "E1 unstaggered R=8 spikes all 10 layers at once");
    CHECK(st_s8.max_concurrent_steady_layers == 2u && st_s8.theoretical_stagger_peak == 2u,
          "E1 staggered R=8 caps peak concurrent layers to ceil(10/8)=2 (-80% spike)");
    CHECK(st_s16.max_concurrent_steady_layers == 1u && st_s16.theoretical_stagger_peak == 1u,
          "E1 staggered R=16 caps peak concurrent layers to ceil(10/16)=1 (-90% spike)");
    CHECK(st_s16.scheduled_refreshes < st_s8.scheduled_refreshes,
          "E1 guarded R=16 cuts scheduled refreshes ~2x vs R=8");

    /* Drift invalidation & seq-jump safety on R=16 */
    q4_hkv_refresh_decision_t dec_drift;
    CHECK(q4_hkv_stagger_eval(&s_stag16, 3u, 65ULL, 8257u, q_drifted, &dec_drift) == Q4_HKV_OK &&
          dec_drift.should_refresh && dec_drift.reason == Q4_HKV_REFRESH_DRIFT &&
          dec_drift.query_cosine < 0.55f,
          "E1 cos < 0.55 triggers immediate drift refresh on R=16");

    q4_hkv_refresh_decision_t dec_jump;
    CHECK(q4_hkv_stagger_eval(&s_stag16, 3u, 65ULL, 8257u + 512u, q_steady, &dec_jump) == Q4_HKV_OK &&
          dec_jump.should_refresh && dec_jump.reason == Q4_HKV_REFRESH_SEQ_JUMP,
          "E1 seq jump > recent_seq_window triggers immediate refresh");

    printf("[TEST 1] Staggered Refresh OK | u8_peak=%u, s8_peak=%u (ref=%llu), s16_peak=%u (ref=%llu)\n",
           st_u8.max_concurrent_steady_layers, st_s8.max_concurrent_steady_layers,
           (unsigned long long)st_s8.scheduled_refreshes,
           st_s16.max_concurrent_steady_layers, (unsigned long long)st_s16.scheduled_refreshes);
}

/* =========================================================================
 * Test 2: Enhancement 2 - Layerwise Prefill L4 KV Spill Planner & Executor
 * ========================================================================= */
typedef struct lw_sink_capture_s {
    uint32_t              n_pages;
    uint32_t              layer_counts[Q4_FA_MAX_QSA_LAYERS];
    q4_kv_aead_session_t *aead;
    uint64_t              gen_id;
    bool                  all_valid;
} lw_sink_capture_t;

static int lw_test_sink(void *user,
                        uint32_t qsa_slot,
                        uint32_t page_id,
                        const q4_fa_ufs_page_t *plain_page,
                        const uint8_t *ct_4096_opt,
                        const uint8_t *nonce_12_opt,
                        const uint8_t *tag_16_opt) {
    lw_sink_capture_t *cap = (lw_sink_capture_t *)user;
    if (q4_fa_validate_page4k(plain_page, (uint16_t)qsa_slot, page_id) != Q4_FA_OK) {
        cap->all_valid = false;
        return -1;
    }
    if (cap->aead) {
        if (!ct_4096_opt || !nonce_12_opt || !tag_16_opt) {
            cap->all_valid = false;
            return -1;
        }
        uint8_t dec[4096];
        int orc = q4_kv_aead_open_page4k(cap->aead, (uint16_t)qsa_slot, page_id,
                                         plain_page->hdr.write_seq, cap->gen_id,
                                         nonce_12_opt, ct_4096_opt, tag_16_opt, dec);
        if (orc != Q4_AEAD_OK || memcmp(dec, plain_page, 4096u) != 0) {
            cap->all_valid = false;
            return -1;
        }
    }
    cap->n_pages++;
    if (qsa_slot < Q4_FA_MAX_QSA_LAYERS) cap->layer_counts[qsa_slot]++;
    return 0;
}

static void test_02_layerwise_prefill_l4_spill(void) {
    /* Verify -3+ GiB peak RAM savings on 160K-256K BF16 prefill (8 GB phone 16 MiB cap) */
    q4_hkv_layerwise_plan_t plan160;
    CHECK(q4_hkv_layerwise_plan_compute(10u, 163840u, Q4_TQ_BASELINE_BF16_TOK_BYTES,
                                        16ULL * 1024ULL * 1024ULL, &plan160) == Q4_HKV_OK,
          "E2 160K layerwise plan succeeds");
    CHECK(plan160.within_ram_budget &&
          plan160.multilayer_buffered_gib >= 3.12 &&
          plan160.ram_saved_gib >= 3.05 &&
          plan160.layerwise_peak_ram_mib <= 16.0,
          "E2 160K prefill saves > 3.05 GiB peak RAM within 16 MiB cap");

    q4_hkv_layerwise_plan_t plan1m;
    CHECK(q4_hkv_layerwise_plan_compute(10u, 1048576u, Q4_FA_TQ_K4V3_TOK_BYTES,
                                        16ULL * 1024ULL * 1024ULL, &plan1m) == Q4_HKV_OK,
          "E2 1M TQ-K4V3 layerwise plan succeeds without overflow");
    CHECK(plan1m.within_ram_budget && plan1m.ram_saved_gib >= 4.30,
          "E2 1M TQ-K4V3 saves > 4.3 GiB vs multi-layer buffering");

    /* Live streaming execution wired to FlashAdapter-KV + AEAD page encryption */
    q4_fa_config_t fac;
    q4_fa_config_default(&fac);
    fac.n_qsa_layers       = 3u;
    fac.max_ctx_toks       = 1024u;
    fac.min_spill_ctx_toks = 16u;
    fac.topk_tokens        = 32u;
    fac.overfetch_pct      = 25u;
    fac.active_ring_layers = 2u;
    fac.n_io_workers       = 1u;
    fac.io_backend         = Q4_FA_IO_PREAD_SYNC;
    q4_flashadapter_kv_t *fa = q4_fa_create(&fac);
    q4_kv_aead_session_t *aead = q4_kv_aead_session_create();
    CHECK(fa != NULL && aead != NULL, "E2 create FlashAdapter + AEAD session");

    lw_sink_capture_t cap;
    memset(&cap, 0, sizeof(cap));
    cap.aead      = aead;
    cap.gen_id    = 42ULL;
    cap.all_valid = true;

    q4_hkv_layerwise_prefill_t *lw = q4_hkv_layerwise_prefill_create(3u, 42ULL, fa, aead,
                                                                     lw_test_sink, &cap);
    CHECK(lw != NULL, "E2 create layerwise prefill executor");

    const uint32_t N_TOKS = 37u; /* 4 full 8-tok pages + 1 partial 5-tok tail page = 5 pages/layer */
    float *k_buf = (float *)malloc((size_t)N_TOKS * 512u * sizeof(float));
    float *v_buf = (float *)malloc((size_t)N_TOKS * 512u * sizeof(float));
    float *i_buf = (float *)malloc((size_t)N_TOKS * 128u * sizeof(float));
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (uint32_t i = 0u; i < N_TOKS * 512u; ++i) {
        k_buf[i] = rng_uniform(&rng) * 0.5f;
        v_buf[i] = rng_uniform(&rng) * 0.5f;
    }
    for (uint32_t i = 0u; i < N_TOKS * 128u; ++i) {
        i_buf[i] = rng_uniform(&rng) * 0.5f;
    }

    for (uint32_t l = 0u; l < 3u; ++l) {
        CHECK(q4_hkv_layerwise_begin_layer(lw, l) == Q4_HKV_OK, "E2 begin layer");
        /* Strict single-layer residency invariant: second active layer MUST fail closed! */
        CHECK(q4_hkv_layerwise_begin_layer(lw, (l + 1u) % 3u) == Q4_HKV_ERR_STATE,
              "E2 reject overlapping multi-layer prefill fail-closed");
        CHECK(q4_hkv_layerwise_ingest(lw, 0u, k_buf, v_buf, i_buf, 20u) == Q4_HKV_OK,
              "E2 ingest chunk 0");
        CHECK(q4_hkv_layerwise_ingest(lw, 20u, k_buf + 20u * 512u, v_buf + 20u * 512u,
                                      i_buf + 20u * 128u, N_TOKS - 20u) == Q4_HKV_OK,
              "E2 ingest chunk 1");
        CHECK(q4_hkv_layerwise_finish_layer(lw) == Q4_HKV_OK, "E2 finish layer");

        q4_hkv_layerwise_stats_t lst;
        q4_hkv_layerwise_get_stats(lw, &lst);
        CHECK(lst.current_staging_bytes == 0ULL && lst.active_layer_slot == UINT32_MAX,
              "E2 staging buffer reclaimed to 0 B immediately after layer finishes");
    }

    q4_hkv_layerwise_stats_t st;
    q4_hkv_layerwise_get_stats(lw, &st);
    CHECK(st.layers_completed == 3u && st.tokens_ingested == 3u * N_TOKS &&
          st.pages_spilled == 15u && st.aead_pages_sealed == 15u &&
          st.ufs_bytes_written == 15ULL * 4096ULL &&
          st.peak_staging_bytes < 65536ULL &&
          cap.n_pages == 15u && cap.all_valid,
          "E2 spilled 15 verified AEAD 4 KiB pages across 3 layers at <64 KiB peak staging RAM");

    /* P2 regression: non-contiguous forward start_pos zero-fills skipped slots (no stale float leak)
     * and backward start_pos fails closed with Q4_HKV_ERR_INVALID_ARG. */
    {
        lw_sink_capture_t cap_gap;
        memset(&cap_gap, 0, sizeof(cap_gap));
        cap_gap.all_valid = true;
        q4_hkv_layerwise_prefill_t *lw_gap = q4_hkv_layerwise_prefill_create(1u, 1ULL, NULL, NULL,
                                                                             lw_test_sink, &cap_gap);
        CHECK(lw_gap != NULL && q4_hkv_layerwise_begin_layer(lw_gap, 0u) == Q4_HKV_OK,
              "E2 gap test begin layer");
        CHECK(q4_hkv_layerwise_ingest(lw_gap, 0u, k_buf, v_buf, NULL, 8u) == Q4_HKV_OK,
              "E2 gap test ingest page 0");
        CHECK(q4_hkv_layerwise_ingest(lw_gap, 4u, k_buf, v_buf, NULL, 1u) == Q4_HKV_ERR_INVALID_ARG,
              "E2 gap test rejects backward start_pos fail-closed");
        CHECK(q4_hkv_layerwise_ingest(lw_gap, 11u, k_buf, v_buf, NULL, 2u) == Q4_HKV_OK &&
              q4_hkv_layerwise_finish_layer(lw_gap) == Q4_HKV_OK &&
              cap_gap.n_pages == 2u && cap_gap.all_valid,
              "E2 gap test zero-fills skipped slots on page rollover cleanly");
        q4_hkv_layerwise_prefill_destroy(lw_gap);
    }

    free(k_buf);
    free(v_buf);
    free(i_buf);
    q4_hkv_layerwise_prefill_destroy(lw);
    q4_kv_aead_session_destroy(aead);
    q4_fa_destroy(fa);
    printf("[TEST 2] Layerwise L4 Spill OK | 160K saved=%.2f GiB, peak_stage=%llu B, pages=%llu\n",
           plan160.ram_saved_gib, (unsigned long long)st.peak_staging_bytes,
           (unsigned long long)st.pages_spilled);
}

/* =========================================================================
 * Test 3: Enhancement 3 - Width-Debiased SBOX Stage-1a Pruning (0 Disk B)
 * ========================================================================= */
typedef struct sbox_bank_ctx_s {
    const float *bk_f32;
} sbox_bank_ctx_t;

static float exact_4h_score_f32(const float q_512[512], const float k_128[128]) {
    double tot = 0.0;
    for (uint32_t h = 0u; h < 4u; ++h) {
        const float *qh = q_512 + (size_t)h * 128u;
        double dot = 0.0;
        for (uint32_t d = 0u; d < 128u; ++d) dot += (double)qh[d] * (double)k_128[d];
        if (dot > 0.0) tot += dot;
    }
    return (float)tot;
}

static int sbox_bank_score_cb(void *user,
                              uint32_t sbox_id,
                              uint32_t base_r4_blk,
                              uint32_t n_blocks,
                              const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                              float *out_scores) {
    (void)sbox_id;
    const sbox_bank_ctx_t *bc = (const sbox_bank_ctx_t *)user;
    for (uint32_t j = 0u; j < n_blocks; ++j) {
        const float *kb = bc->bk_f32 + (size_t)(base_r4_blk + j) * 128u;
        out_scores[j] = exact_4h_score_f32(q_ix_512, kb);
    }
    return 0;
}

static void test_03_width_debiased_sbox_pruning(void) {
    const uint32_t N_BOXES = 64u;
    const uint32_t W = 64u;
    const uint32_t N_BLKS = N_BOXES * W; /* 4,096 R=4 blocks */
    float    *bk_f32 = (float *)malloc((size_t)N_BLKS * 128u * sizeof(float));
    uint16_t *bk_f16 = (uint16_t *)malloc((size_t)N_BLKS * 128u * sizeof(uint16_t));
    CHECK(bk_f32 != NULL && bk_f16 != NULL, "E3 alloc SBOX test bank");

    uint64_t rng = 0x9988776655443322ULL;
    float q_ix[512];
    float needle_dir[128];
    double nd_n2 = 0.0;
    for (uint32_t d = 0u; d < 128u; ++d) {
        needle_dir[d] = rng_uniform(&rng);
        nd_n2 += (double)needle_dir[d] * (double)needle_dir[d];
    }
    float nd_inv = (float)(1.0 / sqrt(nd_n2));
    for (uint32_t d = 0u; d < 128u; ++d) needle_dir[d] *= nd_inv;
    for (uint32_t h = 0u; h < 4u; ++h) {
        for (uint32_t d = 0u; d < 128u; ++d) {
            q_ix[h * 128u + d] = needle_dir[d] * 3.0f + rng_uniform(&rng) * 0.1f;
        }
    }

    /* Populate boxes:
     *   - Boxes 0..49: cold background boxes negatively/weakly aligned with query
     *   - Boxes 50..59: wide high-variance distractor boxes (large box width, weak center)
     *   - Boxes 60..63: tight high-signal needle boxes (true top-32 live here!) */
    for (uint32_t bi = 0u; bi < N_BOXES; ++bi) {
        float base_c[128];
        for (uint32_t d = 0u; d < 128u; ++d) {
            if (bi >= 60u) {
                base_c[d] = needle_dir[d] * (1.8f + 0.15f * (float)(bi - 60u));
            } else if (bi >= 50u) {
                base_c[d] = -needle_dir[d] * 0.2f; /* Wide distractor center */
            } else {
                base_c[d] = -needle_dir[d] * 0.8f + rng_uniform(&rng) * 0.05f;
            }
        }
        float spread = (bi >= 50u && bi < 60u) ? 0.45f : 0.04f;
        for (uint32_t j = 0u; j < W; ++j) {
            float *kb = bk_f32 + (size_t)(bi * W + j) * 128u;
            uint16_t *kh = bk_f16 + (size_t)(bi * W + j) * 128u;
            for (uint32_t d = 0u; d < 128u; ++d) {
                float v = base_c[d] + rng_uniform(&rng) * spread;
                kb[d] = v;
                kh[d] = q4_tq_f32_to_f16(v);
            }
        }
    }

    q4_hkv_sbox_index_t idx_f32, idx_f16;
    CHECK(q4_hkv_sbox_index_build_f32(&idx_f32, bk_f32, N_BLKS, W) == Q4_HKV_OK,
          "E3 build FP32 SBOX index");
    CHECK(q4_hkv_sbox_index_build_f16(&idx_f16, bk_f16, N_BLKS, W) == Q4_HKV_OK,
          "E3 build FP16 SBOX index");
    CHECK(idx_f32.extra_disk_bytes == 0ULL && idx_f16.extra_disk_bytes == 0ULL,
          "E3 SBOX uses strictly 0 extra disk bytes");

    /* Verify exact admissibility: upper_bound >= exact_score for ALL 4,096 blocks! */
    uint32_t violations = 0u;
    for (uint32_t bi = 0u; bi < N_BOXES; ++bi) {
        float ub = 0.0f, mid = 0.0f, deb = 0.0f;
        CHECK(q4_hkv_sbox_eval_4h(&idx_f32.boxes[bi], q_ix, 1.0f, &ub, &mid, &deb) == Q4_HKV_OK,
              "E3 eval SBOX");
        for (uint32_t j = 0u; j < W; ++j) {
            float ex = exact_4h_score_f32(q_ix, bk_f32 + (size_t)(bi * W + j) * 128u);
            if (ex > ub + 1e-5f) violations++;
        }
    }
    CHECK(violations == 0u, "E3 0 upper-bound admissibility violations across all 4,096 blocks");

    /* Verify BOTH Rule-1 SBOX channels:
     *   - Qwen4 ReLU QSA: Dual(UB+Mid) ranks tight needle SBOX strictly above wide distractor
     *   - Linear GQA/MLA: WDB ranks tight needle SBOX strictly above wide distractor & preserves exact UB */
    float ub_wide = 0.0f, mid_wide = 0.0f, deb_wide = 0.0f;
    float ub_needle = 0.0f, mid_needle = 0.0f, deb_needle = 0.0f;
    (void)q4_hkv_sbox_eval_4h(&idx_f32.boxes[55], q_ix, 1.0f, &ub_wide, &mid_wide, &deb_wide);
    (void)q4_hkv_sbox_eval_4h(&idx_f32.boxes[63], q_ix, 1.0f, &ub_needle, &mid_needle, &deb_needle);
    CHECK(deb_needle > deb_wide && mid_needle > mid_wide,
          "E3 Dual(UB+Mid) & WDB rank needle SBOX strictly above wide distractor");

    float lin_ub_w = 0.0f, lin_wdb_w = 0.0f, lin_ub_n = 0.0f, lin_wdb_n = 0.0f;
    CHECK(q4_hkv_sbox_eval_linear_1h(&idx_f32.boxes[55], q_ix, 1.0f, &lin_ub_w, &lin_wdb_w) == Q4_HKV_OK &&
          q4_hkv_sbox_eval_linear_1h(&idx_f32.boxes[63], q_ix, 1.0f, &lin_ub_n, &lin_wdb_n) == Q4_HKV_OK &&
          lin_wdb_n > lin_wdb_w,
          "E3 linear GQA/MLA width-debiased SBOX ranks needle SBOX strictly above wide distractor");

    /* Run exact Stage-1a Top-32 selection in ALL 3 modes (DUAL_UB_MID, DUAL_UB_WDB, UB_ONLY) */
    sbox_bank_ctx_t bctx = { bk_f32 };
    uint32_t ids_mid[32], ids_deb[32], ids_aabb[32], ids_ref[32];
    float sc_mid[32], sc_deb[32], sc_aabb[32], sc_ref[32];
    uint32_t n_mid = 0u, n_deb = 0u, n_aabb = 0u, n_ref = 0u;
    q4_hkv_sbox_prune_stats_t ps_mid, ps_deb, ps_aabb;

    CHECK(q4_hkv_sbox_stage1a_topk(&idx_f32, q_ix, 32u, 1.0f, Q4_HKV_SBOX_RANK_DUAL_UB_MID, 0u,
                                   sbox_bank_score_cb, &bctx,
                                   ids_mid, sc_mid, &n_mid, &ps_mid) == Q4_HKV_OK,
          "E3 Stage-1a Qwen4 ReLU Dual(UB+Mid) branch-and-bound OK");
    CHECK(q4_hkv_sbox_stage1a_topk(&idx_f32, q_ix, 32u, 1.0f, Q4_HKV_SBOX_RANK_DUAL_UB_WDB, 0u,
                                   sbox_bank_score_cb, &bctx,
                                   ids_deb, sc_deb, &n_deb, &ps_deb) == Q4_HKV_OK,
          "E3 Stage-1a Dual(UB+WDB) branch-and-bound OK");
    CHECK(q4_hkv_sbox_stage1a_topk(&idx_f32, q_ix, 32u, 1.0f, Q4_HKV_SBOX_RANK_UB_ONLY, 0u,
                                   sbox_bank_score_cb, &bctx,
                                   ids_aabb, sc_aabb, &n_aabb, &ps_aabb) == Q4_HKV_OK,
          "E3 Stage-1a UB_ONLY branch-and-bound OK");

    /* Brute-force exact top-32 reference */
    float *all_sc = (float *)malloc((size_t)N_BLKS * sizeof(float));
    uint8_t *used = (uint8_t *)calloc(N_BLKS, 1u);
    for (uint32_t b = 0u; b < N_BLKS; ++b) {
        all_sc[b] = exact_4h_score_f32(q_ix, bk_f32 + (size_t)b * 128u);
    }
    for (uint32_t k = 0u; k < 32u; ++k) {
        uint32_t best = 0u;
        float best_s = -1.0f;
        for (uint32_t b = 0u; b < N_BLKS; ++b) {
            if (!used[b] && all_sc[b] > best_s) {
                best_s = all_sc[b];
                best = b;
            }
        }
        used[best] = 1u;
        ids_ref[n_ref] = best;
        sc_ref[n_ref]  = best_s;
        n_ref++;
    }
    free(all_sc);
    free(used);

    bool scores_match = true;
    for (uint32_t k = 0u; k < 32u; ++k) {
        if (fabsf(sc_mid[k] - sc_ref[k]) > 1e-5f ||
            fabsf(sc_deb[k] - sc_ref[k]) > 1e-5f ||
            fabsf(sc_aabb[k] - sc_ref[k]) > 1e-5f) {
            scores_match = false;
        }
    }
    CHECK(n_mid == 32u && n_deb == 32u && n_aabb == 32u && scores_match &&
          memcmp(ids_mid, ids_ref, 32u * sizeof(uint32_t)) == 0 &&
          memcmp(ids_deb, ids_ref, 32u * sizeof(uint32_t)) == 0 &&
          memcmp(ids_aabb, ids_ref, 32u * sizeof(uint32_t)) == 0,
          "E3 Stage-1a achieves 32/32 (100%) exact needle recall & scores across all 3 modes");
    CHECK(ps_mid.sboxes_pruned >= 45u && ps_deb.sboxes_pruned >= 45u &&
          ps_mid.extra_disk_bytes == 0ULL && ps_deb.extra_disk_bytes == 0ULL,
          "E3 Stage-1a Dual(UB+Mid) & Dual(UB+WDB) prune >= 70% cold SBOXes with 0 extra disk bytes");

    q4_hkv_sbox_index_destroy(&idx_f32);
    q4_hkv_sbox_index_destroy(&idx_f16);
    free(bk_f32);
    free(bk_f16);
    printf("[TEST 3] SBOX Stage-1a OK | pruned=%u/%u (%.1f%%), opened_deb=%u vs aabb=%u, recall=32/32\n",
           ps_deb.sboxes_pruned, ps_deb.total_sboxes, ps_deb.sbox_prune_ratio * 100.0,
           ps_deb.sboxes_opened, ps_aabb.sboxes_opened);
}

/* =========================================================================
 * Test 4: Enhancement 4 - Active <think> Draft-Page GC (Delta-Softmax + RoPE)
 * ========================================================================= */
static void test_04_active_think_draft_gc(void) {
    /* 4a. Algebraic Survival-Time RoPE phase-shift parity (half-split & interleaved) */
    uint64_t rng = 0x55AA33CC11EE7799ULL;
    for (int mode = 0; mode < 2; ++mode) {
        const bool half_split = (mode == 0);
        float k_pre[512], k_shifted[512], k_fresh[512];
        for (uint32_t i = 0u; i < 512u; ++i) k_pre[i] = rng_uniform(&rng);
        memcpy(k_shifted, k_pre, sizeof(k_pre));
        memcpy(k_fresh, k_pre, sizeof(k_pre));

        apply_fresh_rope_k(k_shifted, 517u, 64u, Q4_FA_ROPE_THETA_DEFAULT, half_split);
        CHECK(q4_hkv_rope_phase_shift_k(k_shifted, (int32_t)128 - (int32_t)517,
                                        64u, Q4_FA_ROPE_THETA_DEFAULT, half_split) == Q4_HKV_OK,
              "E4 RoPE phase shift OK");
        apply_fresh_rope_k(k_fresh, 128u, 64u, Q4_FA_ROPE_THETA_DEFAULT, half_split);

        float max_rot_err = 0.0f;
        float max_nope_err = 0.0f;
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            for (uint32_t d = 0u; d < 64u; ++d) {
                float e = fabsf(k_shifted[kh * 256u + d] - k_fresh[kh * 256u + d]);
                if (e > max_rot_err) max_rot_err = e;
            }
            for (uint32_t d = 64u; d < 256u; ++d) {
                float e = fabsf(k_shifted[kh * 256u + d] - k_fresh[kh * 256u + d]);
                if (e > max_nope_err) max_nope_err = e;
            }
        }
        CHECK(max_rot_err < 1e-5f && max_nope_err == 0.0f,
              "E4 Survival-Time RoPE matches fresh RoPE(p_surv) to <1e-5 and 0 NoPE drift");
    }

    /* 4b. Discard-all </think> mode: 0 B UFS wear & 0 RoPE holes */
    q4_hkv_think_gc_t *gc = q4_hkv_think_gc_create(32u, 64u, Q4_FA_ROPE_THETA_DEFAULT, true);
    CHECK(gc != NULL, "E4 create think_gc");
    CHECK(q4_hkv_think_gc_begin_draft(gc, 100u) == Q4_HKV_OK, "E4 begin draft @ pos=100");

    float k_tmp[512], v_tmp[512];
    for (uint32_t t = 0u; t < 80u; ++t) {
        for (uint32_t i = 0u; i < 512u; ++i) {
            k_tmp[i] = rng_uniform(&rng) * 0.2f;
            v_tmp[i] = rng_uniform(&rng) * 0.2f;
        }
        CHECK(q4_hkv_think_gc_append_token(gc, 100u + t, k_tmp, v_tmp) == Q4_HKV_OK,
              "E4 append discard-all token");
    }
    q4_hkv_think_gc_result_t r_disc;
    CHECK(q4_hkv_think_gc_close_draft(gc, Q4_HKV_THINK_GC_DISCARD_ALL, 1.0f, &r_disc) == Q4_HKV_OK,
          "E4 close draft discard-all");
    CHECK(r_disc.draft_pages_total == 10u && r_disc.draft_pages_reclaimed == 10u &&
          r_disc.draft_pages_promoted == 0u && r_disc.new_committed_len == 100u &&
          r_disc.ufs_bytes_written_draft == 0ULL && r_disc.ufs_bytes_avoided == 10ULL * 4096ULL,
          "E4 discard-all reclaims 100% RAM pages, 0 B UFS wear, hole-free pos=100");

    /* 4c. Delta-Softmax selective GC: keep high-salience pages 2 & 6, compact hole-free! */
    CHECK(q4_hkv_think_gc_begin_draft(gc, 100u) == Q4_HKV_OK, "E4 begin selective draft");
    float q_att[16u * 256u];
    float hot_k_pre[512];
    for (uint32_t i = 0u; i < 512u; ++i) hot_k_pre[i] = rng_uniform(&rng) * 0.5f;
    for (uint32_t g = 0u; g < 16u; ++g) {
        uint32_t kh = g / 8u;
        for (uint32_t d = 0u; d < 256u; ++d) {
            q_att[g * 256u + d] = hot_k_pre[kh * 256u + d] * 6.0f;
        }
    }

    float saved_p2_t0_pre[512];
    float saved_p6_t3_pre[512];
    for (uint32_t p = 0u; p < 8u; ++p) {
        for (uint32_t t = 0u; t < 8u; ++t) {
            uint32_t orig_pos = 100u + p * 8u + t;
            float kt[512], vt[512];
            if (p == 2u || p == 6u) {
                memcpy(kt, hot_k_pre, sizeof(kt));
                for (uint32_t i = 0u; i < 512u; ++i) vt[i] = (float)(p * 10u + t);
                if (p == 2u && t == 0u) memcpy(saved_p2_t0_pre, kt, sizeof(kt));
                if (p == 6u && t == 3u) memcpy(saved_p6_t3_pre, kt, sizeof(kt));
                /* Align rotary part with query at orig_pos by storing RoPE(orig_pos) */
                apply_fresh_rope_k(kt, orig_pos, 64u, Q4_FA_ROPE_THETA_DEFAULT, true);
            } else {
                for (uint32_t i = 0u; i < 512u; ++i) {
                    kt[i] = -hot_k_pre[i] * 0.8f;
                    vt[i] = -1.0f;
                }
            }
            CHECK(q4_hkv_think_gc_append_token(gc, orig_pos, kt, vt) == Q4_HKV_OK,
                  "E4 append selective draft token");
        }
    }

    float ctx_m[16], ctx_l[16], deltas[8];
    for (uint32_t g = 0u; g < 16u; ++g) { ctx_m[g] = 0.0f; ctx_l[g] = 1.0f; }
    uint32_t n_eval = 0u;
    CHECK(q4_hkv_think_gc_eval_delta_softmax(gc, q_att, 0.0625f, ctx_m, ctx_l,
                                             deltas, 8u, &n_eval) == Q4_HKV_OK && n_eval == 8u,
          "E4 Delta-Softmax evaluation OK");
    CHECK(deltas[2] > 0.15f && deltas[6] > 0.15f && deltas[0] < 0.01f && deltas[5] < 0.01f,
          "E4 Delta-Softmax isolates high-salience draft pages 2 & 6 cleanly");

    q4_hkv_think_gc_result_t r_sel;
    CHECK(q4_hkv_think_gc_close_draft(gc, Q4_HKV_THINK_GC_DELTA_SOFTMAX, 0.05f, &r_sel) == Q4_HKV_OK,
          "E4 close selective draft");
    CHECK(r_sel.draft_pages_promoted == 2u && r_sel.draft_pages_reclaimed == 6u &&
          r_sel.draft_tokens_promoted == 16u && r_sel.new_committed_len == 116u &&
          r_sel.ufs_bytes_written_draft == 0ULL && r_sel.ufs_bytes_avoided == 6ULL * 4096ULL,
          "E4 selective GC keeps 2 pages (16 toks), reclaims 6 pages in RAM (0 B UFS wear)");

    /* Verify hole-free survival positions [100..115] AND exact Survival-Time RoPE */
    uint32_t spos = 0u;
    float got_k[512], got_v[512];
    CHECK(q4_hkv_think_gc_get_promoted_token(gc, 0u, &spos, got_k, got_v) == Q4_HKV_OK && spos == 100u,
          "E4 promoted tok 0 compacted to hole-free survival pos 100");
    float exp_p2_t0[512];
    memcpy(exp_p2_t0, saved_p2_t0_pre, sizeof(exp_p2_t0));
    apply_fresh_rope_k(exp_p2_t0, 100u, 64u, Q4_FA_ROPE_THETA_DEFAULT, true);
    float err0 = 0.0f;
    for (uint32_t i = 0u; i < 512u; ++i) {
        float e = fabsf(got_k[i] - exp_p2_t0[i]);
        if (e > err0) err0 = e;
    }
    CHECK(err0 < 1e-5f, "E4 promoted page 2 tok 0 RoPE compacted cleanly from pos 116 -> 100");

    CHECK(q4_hkv_think_gc_get_promoted_token(gc, 11u, &spos, got_k, got_v) == Q4_HKV_OK && spos == 111u,
          "E4 promoted page 6 tok 3 compacted to hole-free survival pos 111");
    float exp_p6_t3[512];
    memcpy(exp_p6_t3, saved_p6_t3_pre, sizeof(exp_p6_t3));
    apply_fresh_rope_k(exp_p6_t3, 111u, 64u, Q4_FA_ROPE_THETA_DEFAULT, true);
    float err11 = 0.0f;
    for (uint32_t i = 0u; i < 512u; ++i) {
        float e = fabsf(got_k[i] - exp_p6_t3[i]);
        if (e > err11) err11 = e;
    }
    CHECK(err11 < 1e-5f, "E4 promoted page 6 tok 3 RoPE compacted cleanly from pos 151 -> 111");

    q4_hkv_think_gc_destroy(gc);
    printf("[TEST 4] Active <think> Draft GC OK | d2=%.3f d6=%.3f, reclaimed=6p (0 B UFS), rope_err=%.2e\n",
           deltas[2], deltas[6], (double)(err0 > err11 ? err0 : err11));
}

/* =========================================================================
 * Test 5: Enhancement 5 - Adaptive 3-Tier Host-RAM / UFS Auto-Tiering
 * ========================================================================= */
static void test_05_adaptive_3tier_policy(void) {
    q4_hkv_tier_controller_t ctrl16, ctrl12, ctrl8, ctrl_hyper;
    q4_hkv_tier_controller_init(&ctrl16);
    q4_hkv_tier_controller_init(&ctrl12);
    q4_hkv_tier_controller_init(&ctrl8);
    q4_hkv_tier_controller_init(&ctrl_hyper);

    q4_hkv_tier_input_t in;
    memset(&in, 0, sizeof(in));
    in.requested_mode      = Q4_HKV_TIER_AUTO;
    in.n_qsa_layers        = 10u;
    in.context_len_toks    = 131072u;
    in.sbox_width_blks     = 64u;
    in.moe_budget_bytes    = 4096ULL * 1024ULL * 1024ULL;
    in.engram_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    in.pressure_level      = Q4_MEM_PRESSURE_NONE;

    /* 16 GB flagship -> Host-RAM tier */
    in.total_device_ram_mb = 16384.0;
    in.mem_avail_mb        = 6200.0;
    q4_hkv_tier_decision_t d16;
    CHECK(q4_hkv_tier_evaluate(&ctrl16, &in, 1000000000ULL, &d16) == Q4_HKV_OK &&
          d16.selected_tier == Q4_HKV_TIER_HOST_RAM &&
          d16.sbox_in_host_ram && d16.cold_idx_in_host_ram && d16.within_unified_cap,
          "E5 16 GB phone auto-selects HOST_RAM tier (0 B UFS index reads)");

    /* 12 GB phone -> HYBRID tier */
    in.total_device_ram_mb = 12288.0;
    in.mem_avail_mb        = 2600.0;
    in.moe_budget_bytes    = 2800ULL * 1024ULL * 1024ULL;
    q4_hkv_tier_decision_t d12;
    CHECK(q4_hkv_tier_evaluate(&ctrl12, &in, 1000000000ULL, &d12) == Q4_HKV_OK &&
          d12.selected_tier == Q4_HKV_TIER_HYBRID &&
          d12.sbox_in_host_ram && !d12.cold_idx_in_host_ram && d12.kv_o_direct_spill,
          "E5 12 GB phone auto-selects HYBRID tier");

    /* 8 GB phone @ 1M context -> UFS_DIRECT tier (0 MiB extra SBOX/cold index RAM!) */
    in.total_device_ram_mb = 8192.0;
    in.mem_avail_mb        = 1500.0;
    in.context_len_toks    = 1048576u;
    in.moe_budget_bytes    = 2000ULL * 1024ULL * 1024ULL;
    in.engram_budget_bytes = 128ULL * 1024ULL * 1024ULL;
    q4_hkv_tier_decision_t d8;
    CHECK(q4_hkv_tier_evaluate(&ctrl8, &in, 1000000000ULL, &d8) == Q4_HKV_OK &&
          d8.selected_tier == Q4_HKV_TIER_UFS_DIRECT &&
          !d8.sbox_in_host_ram && !d8.cold_idx_in_host_ram &&
          d8.sbox_ram_bytes == 0ULL && d8.kv_o_direct_spill &&
          d8.kv_total_ram_bytes <= Q4_FA_128K_DRAM_BUDGET_CAP_B && d8.within_unified_cap,
          "E5 8 GB phone @ 1M ctx stays strictly on O_DIRECT UFS <= 28 MiB KV RAM");

    /* Apply decision directly to q4_fa_config_t and validate */
    q4_fa_config_t fac;
    q4_fa_config_default(&fac);
    CHECK(q4_hkv_tier_apply_to_fa_config(&d8, &fac) == Q4_HKV_OK &&
          q4_fa_validate_config(&fac) == Q4_FA_OK &&
          fac.enable_idx_spill && fac.use_o_direct && fac.idx_mode == Q4_FA_IDX_MODE_XNOR1B,
          "E5 tier decision applies cleanly onto q4_fa_config_t");

    /* Pressure demotion + cooldown hysteresis + HyperOS sticky floor */
    in.total_device_ram_mb = 16384.0;
    in.mem_avail_mb        = 6000.0;
    in.context_len_toks    = 131072u;
    in.moe_budget_bytes    = 4096ULL * 1024ULL * 1024ULL;
    in.no_regrow_churn     = true;
    q4_hkv_tier_decision_t dh;
    CHECK(q4_hkv_tier_evaluate(&ctrl_hyper, &in, 1000000000ULL, &dh) == Q4_HKV_OK &&
          dh.selected_tier == Q4_HKV_TIER_HOST_RAM,
          "E5 HyperOS starts at HOST_RAM when healthy");

    in.pressure_level = Q4_MEM_PRESSURE_LOW;
    in.mem_avail_mb   = 1100.0;
    CHECK(q4_hkv_tier_evaluate(&ctrl_hyper, &in, 2000000000ULL, &dh) == Q4_HKV_OK &&
          dh.selected_tier == Q4_HKV_TIER_UFS_DIRECT && dh.sticky_demoted,
          "E5 pressure demotes immediately & latches HyperOS sticky floor");

    in.pressure_level = Q4_MEM_PRESSURE_NONE;
    in.mem_avail_mb   = 6500.0;
    CHECK(q4_hkv_tier_evaluate(&ctrl_hyper, &in, 90000000000ULL, &dh) == Q4_HKV_OK &&
          dh.selected_tier == Q4_HKV_TIER_UFS_DIRECT && ctrl_hyper.regrow_blocked >= 1ULL,
          "E5 HyperOS sticky floor prevents regrow churn even after cooldown");

    /* Non-HyperOS device regrows cleanly AFTER cooldown + MemAvailable rebound */
    in.no_regrow_churn = false;
    in.pressure_level  = Q4_MEM_PRESSURE_LOW;
    in.mem_avail_mb    = 1000.0;
    CHECK(q4_hkv_tier_evaluate(&ctrl16, &in, 5000000000ULL, &d16) == Q4_HKV_OK &&
          d16.selected_tier == Q4_HKV_TIER_UFS_DIRECT,
          "E5 non-HyperOS demotes on pressure");
    in.pressure_level = Q4_MEM_PRESSURE_NONE;
    in.mem_avail_mb   = 6200.0;
    CHECK(q4_hkv_tier_evaluate(&ctrl16, &in, 10000000000ULL, &d16) == Q4_HKV_OK &&
          d16.selected_tier == Q4_HKV_TIER_UFS_DIRECT,
          "E5 cooldown blocks immediate thrashing regrow");
    CHECK(q4_hkv_tier_evaluate(&ctrl16, &in, 45000000000ULL, &d16) == Q4_HKV_OK &&
          d16.selected_tier == Q4_HKV_TIER_HOST_RAM && ctrl16.promotions == 1ULL,
          "E5 regrows cleanly after cooldown + rebound");

    printf("[TEST 5] 3-Tier Auto-Tiering OK | 16GB=HOST_RAM, 12GB=HYBRID, 8GB_1M=UFS (%.2f MiB KV)\n",
           (double)d8.kv_total_ram_bytes / (1024.0 * 1024.0));
}

/* =========================================================================
 * Test 6: Enhancement 6 - NIST SP 800-38D AES-256-GCM AEAD + 0 ms Shred
 * ========================================================================= */
typedef struct aead_thr_arg_s {
    q4_kv_aead_session_t *sess;
    uint32_t              tid;
    bool                  ok;
} aead_thr_arg_t;

static void *aead_stress_worker(void *arg) {
    aead_thr_arg_t *ta = (aead_thr_arg_t *)arg;
    ta->ok = true;
    uint8_t pt[192], ct[192], dec[192], nonce[12], tag[16], aad[16];
    for (uint32_t it = 0u; it < 64u; ++it) {
        for (size_t i = 0u; i < sizeof(pt); ++i) pt[i] = (uint8_t)((ta->tid * 31u + it * 7u + i) & 0xFFu);
        for (size_t i = 0u; i < sizeof(aad); ++i) aad[i] = (uint8_t)((ta->tid + it + i) & 0xFFu);
        if (q4_kv_aead_seal_buf(ta->sess, aad, sizeof(aad), pt, sizeof(pt),
                                nonce, ct, tag) != Q4_AEAD_OK) {
            ta->ok = false;
            return NULL;
        }
        if (q4_kv_aead_open_buf(ta->sess, nonce, aad, sizeof(aad), ct, sizeof(ct),
                                tag, dec) != Q4_AEAD_OK ||
            memcmp(dec, pt, sizeof(pt)) != 0) {
            ta->ok = false;
            return NULL;
        }
    }
    return NULL;
}

static void test_06_aes256_gcm_aead_and_shred(void) {
    /* 6a. Official NIST SP 800-38D / CAVP AES-256-GCM Test Vectors (TC 13, 14, 15, 16) */
    {
        /* TC 13: zero key, zero 96-bit IV, empty PT, empty AAD */
        uint8_t k[32], iv[12], tag_sw[16], tag_hw[16], exp_tag[16];
        memset(k, 0, sizeof(k));
        memset(iv, 0, sizeof(iv));
        hex_to_bytes("530f8afbc74536b9a963b4f1c4cb738b", exp_tag, 16u);
        CHECK(q4_aes256_gcm_seal_raw(k, iv, NULL, 0u, NULL, 0u, NULL, tag_sw, true) == Q4_AEAD_OK &&
              memcmp(tag_sw, exp_tag, 16u) == 0,
              "E6 NIST TC13 (empty PT/AAD) C11 tag exact");
        CHECK(q4_aes256_gcm_seal_raw(k, iv, NULL, 0u, NULL, 0u, NULL, tag_hw, false) == Q4_AEAD_OK &&
              memcmp(tag_hw, exp_tag, 16u) == 0,
              "E6 NIST TC13 auto/ARMv8 backend tag exact");
    }
    {
        /* TC 14: zero key, zero IV, 16 zero-byte PT, empty AAD */
        uint8_t k[32], iv[12], pt[16], ct[16], dec[16], tag[16], exp_ct[16], exp_tag[16];
        memset(k, 0, sizeof(k));
        memset(iv, 0, sizeof(iv));
        memset(pt, 0, sizeof(pt));
        hex_to_bytes("cea7403d4d606b6e074ec5d3baf39d18", exp_ct, 16u);
        hex_to_bytes("d0d1c8a799996bf0265b98b5d48ab919", exp_tag, 16u);
        CHECK(q4_aes256_gcm_seal_raw(k, iv, NULL, 0u, pt, 16u, ct, tag, false) == Q4_AEAD_OK &&
              memcmp(ct, exp_ct, 16u) == 0 && memcmp(tag, exp_tag, 16u) == 0,
              "E6 NIST TC14 (16B zero PT) CT & tag exact");
        CHECK(q4_aes256_gcm_open_raw(k, iv, NULL, 0u, ct, 16u, tag, dec, true) == Q4_AEAD_OK &&
              memcmp(dec, pt, 16u) == 0,
              "E6 NIST TC14 open exact");
    }
    {
        /* TC 15: 64-byte PT, empty AAD */
        uint8_t k[32], iv[12], pt[64], ct[64], ct_sw[64], dec[64], tag[16], tag_sw[16];
        uint8_t exp_ct[64], exp_tag[16];
        hex_to_bytes("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308", k, 32u);
        hex_to_bytes("cafebabefacedbaddecaf888", iv, 12u);
        hex_to_bytes("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"
                     "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255", pt, 64u);
        hex_to_bytes("522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa"
                     "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662898015ad", exp_ct, 64u);
        hex_to_bytes("b094dac5d93471bdec1a502270e3cc6c", exp_tag, 16u);
        CHECK(q4_aes256_gcm_seal_raw(k, iv, NULL, 0u, pt, 64u, ct_sw, tag_sw, true) == Q4_AEAD_OK &&
              memcmp(ct_sw, exp_ct, 64u) == 0 && memcmp(tag_sw, exp_tag, 16u) == 0,
              "E6 NIST TC15 (64B PT) C11 exact");
        CHECK(q4_aes256_gcm_seal_raw(k, iv, NULL, 0u, pt, 64u, ct, tag, false) == Q4_AEAD_OK &&
              memcmp(ct, exp_ct, 64u) == 0 && memcmp(tag, exp_tag, 16u) == 0,
              "E6 NIST TC15 auto/ARMv8 exact");
        /* In-place decrypt test */
        memcpy(dec, ct, 64u);
        CHECK(q4_aes256_gcm_open_raw(k, iv, NULL, 0u, dec, 64u, tag, dec, false) == Q4_AEAD_OK &&
              memcmp(dec, pt, 64u) == 0,
              "E6 NIST TC15 in-place open exact");
    }
    {
        /* TC 16: 60-byte PT + 20-byte AAD */
        uint8_t k[32], iv[12], pt[60], aad[20], ct[60], dec[60], tag[16], exp_ct[60], exp_tag[16];
        hex_to_bytes("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308", k, 32u);
        hex_to_bytes("cafebabefacedbaddecaf888", iv, 12u);
        hex_to_bytes("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"
                     "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39", pt, 60u);
        hex_to_bytes("feedfacedeadbeeffeedfacedeadbeefabaddad2", aad, 20u);
        hex_to_bytes("522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa"
                     "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662", exp_ct, 60u);
        hex_to_bytes("76fc6ece0f4e1768cddf8853bb2d551b", exp_tag, 16u);
        CHECK(q4_aes256_gcm_seal_raw(k, iv, aad, 20u, pt, 60u, ct, tag, false) == Q4_AEAD_OK &&
              memcmp(ct, exp_ct, 60u) == 0 && memcmp(tag, exp_tag, 16u) == 0,
              "E6 NIST TC16 (60B PT + 20B AAD) CT & tag exact");

        /* 1-bit tamper on CT, AAD, IV, Tag MUST fail closed AND zero out_pt! */
        memset(dec, 0xAA, sizeof(dec));
        ct[17] ^= 0x01u;
        CHECK(q4_aes256_gcm_open_raw(k, iv, aad, 20u, ct, 60u, tag, dec, false) == Q4_AEAD_ERR_AUTH_FAILED,
              "E6 1-bit CT flip rejected");
        uint8_t zero60[60]; memset(zero60, 0, sizeof(zero60));
        CHECK(memcmp(dec, zero60, 60u) == 0, "E6 failed open zeroes plaintext buffer");
        ct[17] ^= 0x01u;

        aad[3] ^= 0x80u;
        CHECK(q4_aes256_gcm_open_raw(k, iv, aad, 20u, ct, 60u, tag, dec, false) == Q4_AEAD_ERR_AUTH_FAILED,
              "E6 1-bit AAD flip rejected");
        aad[3] ^= 0x80u;

        tag[15] ^= 0x04u;
        CHECK(q4_aes256_gcm_open_raw(k, iv, aad, 20u, ct, 60u, tag, dec, false) == Q4_AEAD_ERR_AUTH_FAILED,
              "E6 1-bit tag flip rejected");
    }

    /* 6b. Ephemeral session, atomic .q4state/.q4ks/.q4pc files & 0 ms Crypto-Shredding */
    char dir[256];
    CHECK(make_tmp_dir(dir, "aead") == 0, "E6 create tmp dir");
    char p_state[512], p_ks[512], p_pc[512];
    snprintf(p_state, sizeof(p_state), "%s/sess.q4state.aead", dir);
    snprintf(p_ks,    sizeof(p_ks),    "%s/snap.q4ks.aead",    dir);
    snprintf(p_pc,    sizeof(p_pc),    "%s/pref.q4pc.aead",    dir);

    q4_kv_aead_session_t *sess = q4_kv_aead_session_create();
    CHECK(sess != NULL && !q4_kv_aead_session_is_shredded(sess), "E6 create ephemeral OS-CSPRNG session");

    const char *msg_s = "Secret Incognito .q4state GDN+KV snapshot payload";
    const char *aad_s = "model=qwen4-2.02bpw|incognito=1";
    uint64_t fbytes = 0ULL;
    CHECK(q4_kv_aead_seal_file_atomic(sess, p_state, Q4_AEAD_KIND_Q4STATE, 7ULL,
                                      (const uint8_t *)aad_s, strlen(aad_s),
                                      (const uint8_t *)msg_s, strlen(msg_s),
                                      &fbytes) == Q4_AEAD_OK,
          "E6 atomic seal .q4state file");
    CHECK(q4_kv_aead_seal_file_atomic(sess, p_ks, Q4_AEAD_KIND_Q4KS, 8ULL,
                                      (const uint8_t *)aad_s, strlen(aad_s),
                                      (const uint8_t *)msg_s, strlen(msg_s), NULL) == Q4_AEAD_OK,
          "E6 atomic seal .q4ks file");
    CHECK(q4_kv_aead_seal_file_atomic(sess, p_pc, Q4_AEAD_KIND_Q4PC, 9ULL,
                                      (const uint8_t *)aad_s, strlen(aad_s),
                                      (const uint8_t *)msg_s, strlen(msg_s), NULL) == Q4_AEAD_OK,
          "E6 atomic seal .q4pc file");

    struct stat fst;
    CHECK(stat(p_state, &fst) == 0 && (fst.st_mode & 0777) == 0600, "E6 sealed file has 0600 perms");

    uint8_t *got_pt = NULL;
    size_t   got_len = 0u;
    CHECK(q4_kv_aead_open_file_verified(sess, p_state, Q4_AEAD_KIND_Q4STATE, 7ULL,
                                        (const uint8_t *)aad_s, strlen(aad_s),
                                        &got_pt, &got_len) == Q4_AEAD_OK &&
          got_len == strlen(msg_s) && memcmp(got_pt, msg_s, got_len) == 0,
          "E6 verified open .q4state exact");
    free(got_pt);

    /* Cross-artifact kind & wrong generation_id rejected fail-closed */
    CHECK(q4_kv_aead_open_file_verified(sess, p_state, Q4_AEAD_KIND_Q4KS, 7ULL,
                                        (const uint8_t *)aad_s, strlen(aad_s),
                                        &got_pt, &got_len) == Q4_AEAD_ERR_FORMAT && got_pt == NULL,
          "E6 reject artifact_kind swap (.q4state opened as .q4ks)");
    CHECK(q4_kv_aead_open_file_verified(sess, p_state, Q4_AEAD_KIND_Q4STATE, 999ULL,
                                        (const uint8_t *)aad_s, strlen(aad_s),
                                        &got_pt, &got_len) == Q4_AEAD_ERR_FORMAT && got_pt == NULL,
          "E6 reject generation_id mismatch");

    /* Multi-threaded stress before shred */
    pthread_t thrs[4];
    aead_thr_arg_t targs[4];
    for (uint32_t t = 0u; t < 4u; ++t) {
        targs[t].sess = sess;
        targs[t].tid  = t;
        targs[t].ok   = false;
        CHECK(pthread_create(&thrs[t], NULL, aead_stress_worker, &targs[t]) == 0, "E6 spawn thread");
    }
    for (uint32_t t = 0u; t < 4u; ++t) {
        pthread_join(thrs[t], NULL);
        CHECK(targs[t].ok, "E6 thread concurrent seal/open OK");
    }

    /* Fast-reject session_epoch mismatch before allocating/reading payload */
    {
        int efd = open(p_pc, O_RDWR);
        CHECK(efd >= 0, "E6 open .q4pc for session_epoch tamper test");
        if (efd >= 0) {
            uint8_t b = 0u;
            CHECK(pread(efd, &b, 1u, 44) == 1, "E6 read session_epoch byte");
            b ^= 0xFFu;
            CHECK(pwrite(efd, &b, 1u, 44) == 1, "E6 tamper session_epoch byte");
            close(efd);
        }
        CHECK(q4_kv_aead_open_file_verified(sess, p_pc, Q4_AEAD_KIND_Q4PC, 9ULL,
                                            (const uint8_t *)aad_s, strlen(aad_s),
                                            &got_pt, &got_len) == Q4_AEAD_ERR_AUTH_FAILED && got_pt == NULL,
              "E6 fast-rejects mismatched session_epoch");
    }

    /* 0 ms Crypto-Shredding! */
    CHECK(q4_kv_aead_session_shred(sess) == Q4_AEAD_OK && q4_kv_aead_session_is_shredded(sess),
          "E6 0 ms crypto-shredding succeeds");
    q4_kv_aead_stats_t ast;
    q4_kv_aead_session_get_stats(sess, &ast);
    CHECK(ast.shredded && ast.shred_elapsed_ns < 50000000ULL,
          "E6 crypto-shredding completes instantaneously (< 50 ms; typically < 0.05 ms)");

    /* All existing on-disk files are now cryptographically unrecoverable! */
    CHECK(q4_kv_aead_open_file_verified(sess, p_state, Q4_AEAD_KIND_Q4STATE, 7ULL,
                                        (const uint8_t *)aad_s, strlen(aad_s),
                                        &got_pt, &got_len) == Q4_AEAD_ERR_SHREDDED,
          "E6 shredded session refuses to decrypt .q4state");
    CHECK(q4_kv_aead_open_file_verified(sess, p_ks, Q4_AEAD_KIND_Q4KS, 8ULL,
                                        (const uint8_t *)aad_s, strlen(aad_s),
                                        &got_pt, &got_len) == Q4_AEAD_ERR_SHREDDED,
          "E6 shredded session refuses to decrypt .q4ks");
    CHECK(q4_kv_aead_seal_file_atomic(sess, p_pc, Q4_AEAD_KIND_Q4PC, 10ULL,
                                      NULL, 0u, (const uint8_t *)"x", 1u, NULL) == Q4_AEAD_ERR_SHREDDED,
          "E6 shredded session refuses new seals");

    /* A brand-new session with a new random ephemeral key CANNOT decrypt shredded files */
    q4_kv_aead_session_t *sess2 = q4_kv_aead_session_create();
    CHECK(sess2 != NULL &&
          q4_kv_aead_open_file_verified(sess2, p_state, Q4_AEAD_KIND_Q4STATE, 7ULL,
                                        (const uint8_t *)aad_s, strlen(aad_s),
                                        &got_pt, &got_len) == Q4_AEAD_ERR_AUTH_FAILED,
          "E6 new ephemeral session cannot decrypt previous session's .q4state");

    q4_kv_aead_session_destroy(sess);
    q4_kv_aead_session_destroy(sess2);
    rm_tree(dir);
    printf("[TEST 6] AES-256-GCM AEAD + Crypto-Shred OK | backend=%u, shred_ns=%llu, seals=%llu\n",
           (unsigned)ast.active_backend, (unsigned long long)ast.shred_elapsed_ns,
           (unsigned long long)ast.seals);
}

/* =========================================================================
 * Test 7: Enhancement 7 - Generation-Isolated Append-Only .q4state Delta Log
 * ========================================================================= */
static void test_07_generation_isolated_delta_log(void) {
    char dir[256];
    CHECK(make_tmp_dir(dir, "dlog") == 0, "E7 create tmp dir");
    char path[512];
    snprintf(path, sizeof(path), "%s/conv.q4state.dlog", dir);

    uint8_t base_sha[32], wrong_sha[32];
    q4_sha256("base-61.5MiB-gdn-state-v42", 26u, base_sha);
    q4_sha256("different-base-state", 20u, wrong_sha);

    q4_cache_identity_t id_ok, id_wrong;
    memset(&id_ok, 0, sizeof(id_ok));
    q4_sha256("Qwen4-35B-A3B", 13u, id_ok.model_sha256);
    q4_sha256("qwen4-tok", 9u, id_ok.tokenizer_sha256);
    q4_cache_identity_hash_quant_profile("v4.2-2.02bpw", 12u, id_ok.quant_profile_hash);
    id_ok.rope_theta = 10000000.0;
    id_ok.n_layers   = 40u;
    id_ok.n_kv_heads = 2u;
    id_ok.head_dim   = 256u;
    id_wrong = id_ok;
    q4_cache_identity_hash_quant_profile("v4.0-2.58bpw", 12u, id_wrong.quant_profile_hash);

    q4_kv_aead_session_t *aead = q4_kv_aead_session_create();
    q4_hkv_dlog_t *log = NULL;
    CHECK(q4_hkv_dlog_open(path, base_sha, Q4_DLOG_BASE_GDN_STATE_BYTES,
                           &id_ok, aead, true, &log) == Q4_HKV_OK && log != NULL,
          "E7 create AEAD-protected generation-isolated .q4state.dlog");

    /* Branch 1: base(0) -> g1 -> g2 -> g3 */
    const int32_t t1[4] = { 101, 102, 103, 104 };
    const uint32_t k1[2] = { 10u, 11u };
    const uint8_t p1[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };

    const int32_t t2[3] = { 201, 202, 203 };
    const uint32_t k2[1] = { 12u };
    const uint8_t p2[8] = { 21, 22, 23, 24, 25, 26, 27, 28 };

    const int32_t t3[2] = { 301, 302 };
    const uint32_t k3[1] = { 13u };
    const uint8_t p3[8] = { 31, 32, 33, 34, 35, 36, 37, 38 };

    uint64_t g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0;
    CHECK(q4_hkv_dlog_append_turn(log, 1u, 0ULL, 100u, t1, 4u, k1, 2u, p1, 8u,
                                  (const uint8_t *)"turn1", 5u, &g1) == Q4_HKV_OK && g1 == 1ULL,
          "E7 append branch 1 gen 1");
    CHECK(q4_hkv_dlog_append_turn(log, 1u, g1, 104u, t2, 3u, k2, 1u, p2, 8u,
                                  (const uint8_t *)"turn2", 5u, &g2) == Q4_HKV_OK && g2 == 2ULL,
          "E7 append branch 1 gen 2");
    CHECK(q4_hkv_dlog_append_turn(log, 1u, g2, 107u, t3, 2u, k3, 1u, p3, 8u,
                                  (const uint8_t *)"turn3", 5u, &g3) == Q4_HKV_OK && g3 == 3ULL,
          "E7 append branch 1 gen 3");

    /* User edits turn 2! Fork Branch 2 from g1 -> g4 -> g5 (isolating away abandoned g2, g3!) */
    uint32_t b2 = 0u;
    CHECK(q4_hkv_dlog_fork_branch(log, g1, &b2) == Q4_HKV_OK && b2 == 2u,
          "E7 fork branch 2 from gen 1");
    const int32_t t4[3] = { 401, 402, 403 };
    const uint32_t k4[2] = { 20u, 21u };
    const uint8_t p4[8] = { 41, 42, 43, 44, 45, 46, 47, 48 };
    const int32_t t5[2] = { 501, 502 };
    const uint32_t k5[1] = { 22u };
    const uint8_t p5[8] = { 51, 52, 53, 54, 55, 56, 57, 58 };

    CHECK(q4_hkv_dlog_append_turn(log, b2, g1, 104u, t4, 3u, k4, 2u, p4, 8u,
                                  (const uint8_t *)"edit2", 5u, &g4) == Q4_HKV_OK && g4 == 4ULL,
          "E7 append branch 2 gen 4 (parent=g1)");
    CHECK(q4_hkv_dlog_append_turn(log, b2, g4, 107u, t5, 2u, k5, 1u, p5, 8u,
                                  (const uint8_t *)"edit3", 5u, &g5) == Q4_HKV_OK && g5 == 5ULL,
          "E7 append branch 2 gen 5 (parent=g4)");

    /* Branch 3 directly off base(0) -> g6 */
    uint32_t b3 = 0u;
    CHECK(q4_hkv_dlog_fork_branch(log, 0ULL, &b3) == Q4_HKV_OK && b3 == 3u,
          "E7 fork branch 3 from base gen 0");
    const int32_t t6[2] = { 601, 602 };
    const uint32_t k6[1] = { 30u };
    const uint8_t p6[4] = { 61, 62, 63, 64 };
    CHECK(q4_hkv_dlog_append_turn(log, b3, 0ULL, 100u, t6, 2u, k6, 1u, p6, 4u,
                                  NULL, 0u, &g6) == Q4_HKV_OK && g6 == 6ULL,
          "E7 append branch 3 gen 6 (parent=0)");

    /* Verify strict generation isolation across all 3 branches */
    uint64_t chain[8];
    uint32_t depth = 0u;
    CHECK(q4_hkv_dlog_resolve_chain(log, g5, chain, 8u, &depth) == Q4_HKV_OK &&
          depth == 3u && chain[0] == 1ULL && chain[1] == 4ULL && chain[2] == 5ULL,
          "E7 branch 2 lineage is strictly [1, 4, 5] (zero bleed from g2/g3/g6)");

    q4_hkv_dlog_lineage_t lin5;
    CHECK(q4_hkv_dlog_materialize_lineage(log, g5, &lin5) == Q4_HKV_OK,
          "E7 materialize branch 2 lineage");
    const int32_t exp_tok5[9] = { 101, 102, 103, 104, 401, 402, 403, 501, 502 };
    const uint32_t exp_kv5[5] = { 10u, 11u, 20u, 21u, 22u };
    CHECK(lin5.depth == 3u && lin5.branch_id == 2u &&
          lin5.n_tokens == 9u && memcmp(lin5.tokens, exp_tok5, sizeof(exp_tok5)) == 0 &&
          lin5.n_kv_pages == 5u && memcmp(lin5.kv_page_ids, exp_kv5, sizeof(exp_kv5)) == 0 &&
          lin5.latest_gdn_patch_bytes == 8u && memcmp(lin5.latest_gdn_patch, p5, 8u) == 0 &&
          lin5.latest_aux_bytes == 5u && memcmp(lin5.latest_aux, "edit3", 5u) == 0,
          "E7 branch 2 materialized tokens/KV/GDN-patch match exact isolated history");
    q4_hkv_dlog_lineage_free(&lin5);

    /* Instant rollback to g3 (branch 1) and verify branch 1 is untouched */
    CHECK(q4_hkv_dlog_rollback(log, g3) == Q4_HKV_OK, "E7 instant rollback to gen 3");
    q4_hkv_dlog_lineage_t lin3;
    CHECK(q4_hkv_dlog_materialize_lineage(log, g3, &lin3) == Q4_HKV_OK,
          "E7 materialize rolled-back branch 1");
    const int32_t exp_tok3[9] = { 101, 102, 103, 104, 201, 202, 203, 301, 302 };
    CHECK(lin3.depth == 3u && lin3.branch_id == 1u &&
          lin3.n_tokens == 9u && memcmp(lin3.tokens, exp_tok3, sizeof(exp_tok3)) == 0 &&
          lin3.latest_gdn_patch_bytes == 8u && memcmp(lin3.latest_gdn_patch, p3, 8u) == 0,
          "E7 branch 1 rollback preserves original turns with 0 base rewrites");
    q4_hkv_dlog_lineage_free(&lin3);

    q4_hkv_dlog_stats_t dst;
    q4_hkv_dlog_get_stats(log, &dst);
    CHECK(dst.committed_records == 6u && dst.active_branches == 3u &&
          dst.base_state_rewrites == 0ULL && dst.aead_protected &&
          dst.bytes_saved_vs_rewrites > 350ULL * 1024ULL * 1024ULL,
          "E7 stats confirm 0 base-state rewrites (>350 MiB saved vs 6x 61.5 MiB rewrites)");
    q4_hkv_dlog_close(log);

    /* Simulate crash / SIGKILL torn tail (append 43 corrupt trailing bytes) */
    int fd = open(path, O_WRONLY | O_APPEND);
    CHECK(fd >= 0, "E7 open log to inject simulated crash torn tail");
    if (fd >= 0) {
        uint8_t torn[43];
        memset(torn, 0xCC, sizeof(torn));
        CHECK(write(fd, torn, sizeof(torn)) == (ssize_t)sizeof(torn), "E7 write 43B torn tail");
        close(fd);
    }

    /* Wrong identity / wrong base SHA-256 rejected fail-closed */
    q4_hkv_dlog_t *bad_log = NULL;
    CHECK(q4_hkv_dlog_open(path, wrong_sha, 0ULL, &id_ok, aead, false, &bad_log) == Q4_HKV_ERR_CORRUPT,
          "E7 reject mismatched base_state_sha256");
    CHECK(q4_hkv_dlog_open(path, base_sha, 0ULL, &id_wrong, aead, false, &bad_log) == Q4_HKV_ERR_CORRUPT,
          "E7 reject mismatched LivingCache identity");
    CHECK(q4_hkv_dlog_open(path, base_sha, 0ULL, &id_ok, NULL, false, &bad_log) == Q4_HKV_ERR_CRYPTO,
          "E7 reject opening AEAD delta log without AEAD session");

    /* Crash-safe reopen truncates exact 43B torn tail & preserves all 6 committed turns */
    log = NULL;
    CHECK(q4_hkv_dlog_open(path, base_sha, 0ULL, &id_ok, aead, false, &log) == Q4_HKV_OK && log != NULL,
          "E7 crash-safe reopen recovers cleanly from torn tail");
    q4_hkv_dlog_get_stats(log, &dst);
    CHECK(dst.committed_records == 6u && dst.recovered_torn_tail_bytes == 43ULL,
          "E7 repaired exact 43B torn tail with 6/6 committed records intact");

    /* Appending turn 7 after crash recovery succeeds */
    uint64_t g7 = 0ULL;
    const int32_t t7[2] = { 701, 702 };
    CHECK(q4_hkv_dlog_append_turn(log, b2, g5, 109u, t7, 2u, NULL, 0u, NULL, 0u,
                                  NULL, 0u, &g7) == Q4_HKV_OK && g7 == 7ULL,
          "E7 append turn 7 after crash recovery succeeds");

    /* P1 regression: AEAD downgrade / forged plaintext record (flags=0, valid CRC32 chain)
     * MUST be rejected and truncated fail-closed on AEAD-protected .q4state.dlog! */
    q4_hkv_dlog_close(log);
    log = NULL;
    {
        struct stat st_before;
        CHECK(stat(path, &st_before) == 0 && st_before.st_size >= (off_t)(Q4_DLOG_HDR_BYTES + Q4_DLOG_TRAILER_BYTES),
              "E7 stat AEAD log before downgrade attack");
        int afd = open(path, O_RDWR);
        CHECK(afd >= 0, "E7 open AEAD log to append forged plaintext record");
        if (afd >= 0) {
            /* Read previous record's chain_crc32 from final 4 bytes of log */
            uint8_t prev_c_raw[4] = { 0, 0, 0, 0 };
            CHECK(pread(afd, prev_c_raw, 4u, st_before.st_size - 4) == 4, "E7 read prev chain_crc32");
            uint32_t prev_chain = (uint32_t)prev_c_raw[0] | ((uint32_t)prev_c_raw[1] << 8u) |
                                  ((uint32_t)prev_c_raw[2] << 16u) | ((uint32_t)prev_c_raw[3] << 24u);

            uint8_t forged_rec[Q4_DLOG_REC_HDR_BYTES + 8u + Q4_DLOG_TRAILER_BYTES];
            memset(forged_rec, 0, sizeof(forged_rec));
            /* Header: magic=Q4DR, ver=1, flags=0 (PLAINTEXT DOWNGRADE!), seq=8, gen=8, parent=0, branch=1, n_tok=2 */
            uint32_t magic_r = Q4_DLOG_REC_MAGIC;
            uint16_t ver1 = 1u, flags0 = 0u;
            uint64_t seq8 = 8ULL, gen8 = 8ULL, par0 = 0ULL;
            uint32_t br1 = 1u, pos0 = 0u, ntok2 = 2u, pay8 = 8u;
            memcpy(forged_rec + 0,  &magic_r, 4u);
            memcpy(forged_rec + 4,  &ver1,    2u);
            memcpy(forged_rec + 6,  &flags0,  2u);
            memcpy(forged_rec + 8,  &seq8,    8u);
            memcpy(forged_rec + 16, &gen8,    8u);
            memcpy(forged_rec + 24, &par0,    8u);
            memcpy(forged_rec + 32, &br1,     4u);
            memcpy(forged_rec + 36, &pos0,    4u);
            memcpy(forged_rec + 40, &ntok2,   4u);
            memcpy(forged_rec + 56, &pay8,    4u);
            uint32_t hcrc = q4_fa_crc32(forged_rec, 60u);
            memcpy(forged_rec + 60, &hcrc,    4u);

            /* Attacker plaintext tokens {1337, 7331} */
            int32_t atk_toks[2] = { 1337, 7331 };
            memcpy(forged_rec + 64, atk_toks, 8u);
            uint32_t pcrc = q4_fa_crc32(forged_rec + 64, 8u);

            uint8_t ch_in[12];
            memcpy(ch_in + 0, &prev_chain, 4u);
            memcpy(ch_in + 4, &hcrc,       4u);
            memcpy(ch_in + 8, &pcrc,       4u);
            uint32_t ccrc = q4_fa_crc32(ch_in, 12u);

            uint32_t magic_t = Q4_DLOG_TRAILER_MAGIC;
            uint64_t tot_sz = (uint64_t)sizeof(forged_rec);
            uint8_t *tr = forged_rec + 72;
            memcpy(tr + 0,  &magic_t, 4u);
            memcpy(tr + 4,  &br1,     4u);
            memcpy(tr + 8,  &gen8,    8u);
            memcpy(tr + 16, &tot_sz,  8u);
            memcpy(tr + 24, &pcrc,    4u);
            memcpy(tr + 28, &ccrc,    4u);

            CHECK(pwrite(afd, forged_rec, sizeof(forged_rec), st_before.st_size) == (ssize_t)sizeof(forged_rec),
                  "E7 write forged valid-CRC32 plaintext record into AEAD log");
            close(afd);
        }

        /* Reopen with live AEAD session: MUST reject & truncate forged plaintext record! */
        CHECK(q4_hkv_dlog_open(path, base_sha, 0ULL, &id_ok, aead, false, &log) == Q4_HKV_OK && log != NULL,
              "E7 reopen AEAD log safely strips forged plaintext downgrade record");
        q4_hkv_dlog_get_stats(log, &dst);
        CHECK(dst.committed_records == 7u &&
              dst.recovered_torn_tail_bytes == (uint64_t)(Q4_DLOG_REC_HDR_BYTES + 8u + Q4_DLOG_TRAILER_BYTES),
              "E7 forged plaintext downgrade record truncated cleanly (committed_records stays 7)");
        q4_hkv_dlog_lineage_t lin_atk;
        CHECK(q4_hkv_dlog_materialize_lineage(log, 8ULL, &lin_atk) == Q4_HKV_ERR_NOT_FOUND,
              "E7 forged gen 8 never accepted or materialized");
    }

    /* Crypto-shredding the session immediately locks out AEAD delta materialization AND reopen! */
    CHECK(q4_kv_aead_session_shred(aead) == Q4_AEAD_OK, "E7 shred AEAD session");
    q4_hkv_dlog_lineage_t lin_shred;
    CHECK(q4_hkv_dlog_materialize_lineage(log, g7, &lin_shred) == Q4_HKV_ERR_CRYPTO,
          "E7 shredded AEAD session cryptographically blocks delta log replay");
    q4_hkv_dlog_close(log);
    log = NULL;
    CHECK(q4_hkv_dlog_open(path, base_sha, 0ULL, &id_ok, aead, false, &log) == Q4_HKV_ERR_CRYPTO && log == NULL,
          "E7 reopening AEAD delta log with shredded session fails closed with Q4_HKV_ERR_CRYPTO");

    q4_kv_aead_session_destroy(aead);
    rm_tree(dir);
    printf("[TEST 7] Append-Only .q4state Delta Log OK | 3 branches, 0 base rewrites, saved=%.1f MiB, torn_repaired=%llu B\n",
           (double)dst.bytes_saved_vs_rewrites / (1024.0 * 1024.0),
           (unsigned long long)dst.recovered_torn_tail_bytes);
}

/* =========================================================================
 * Test 8: HKV v0.8.3 PR #35 — Session refresh_phase / flush_phase Persistence
 *         + Execution-Rank Rescaling + Legacy v1 Fallback + AEAD Shred Guard
 * ========================================================================= */

static void test_08_pr35_session_phase_persistence(void) {
    char dir[256];
    CHECK(make_tmp_dir(dir, "hkv_v083_pr35") == 0, "E8 mkdtemp");

    /* Non-sequential looped-depth QSA model (n_qsa=3, ri=12):
     * flush_phase = [0, 2, 1], refresh_phase = [0, 8, 4] (exact HKV PR #35 vector!) */
    q4_hkv_refresh_policy_t pol;
    q4_hkv_refresh_policy_default(&pol);
    pol.n_qsa_layers        = 3u;
    pol.refresh_interval    = 12u;
    pol.allow_extended_ri16 = true;
    pol.has_drift_guard     = true;
    pol.drift_cos_tau       = 0.55f;

    q4_hkv_stagger_scheduler_t sched;
    CHECK(q4_hkv_stagger_init(&sched, &pol) == Q4_HKV_OK, "E8 init 3-layer ri=12 scheduler");

    const uint32_t custom_flush[3]   = { 0u, 2u, 1u };
    const uint32_t custom_refresh[3] = { 0u, 8u, 4u };
    CHECK(q4_hkv_stagger_set_phases(&sched, custom_flush, custom_refresh, 3u) == Q4_HKV_OK,
          "E8 set custom non-sequential flush_phase=[0,2,1] refresh_phase=[0,8,4]");

    /* Bad inputs fail closed */
    const uint32_t bad_flush[3]   = { 0u, 3u, 1u };
    const uint32_t bad_refresh[3] = { 0u, 12u, 4u };
    CHECK(q4_hkv_stagger_set_phases(&sched, bad_flush, custom_refresh, 3u) == Q4_HKV_ERR_INVALID_ARG,
          "E8 reject flush_phase >= n_layers");
    CHECK(q4_hkv_stagger_set_phases(&sched, custom_flush, bad_refresh, 3u) == Q4_HKV_ERR_INVALID_ARG,
          "E8 reject refresh_phase >= refresh_interval");

    /* Verify q4_hkv_stagger_eval honors custom execution-order phases (slot 1 @ step 8, slot 2 @ step 4) */
    uint64_t rng = 0x35080835ULL;
    float q_anchor[Q4_FA_IDX_Q_FLOATS];
    fill_rand_f32(q_anchor, Q4_FA_IDX_Q_FLOATS, &rng, 1.0f);
    for (uint32_t l = 0u; l < 3u; ++l) {
        q4_hkv_refresh_decision_t d0;
        CHECK(q4_hkv_stagger_eval(&sched, l, 0ULL, 1024u, q_anchor, &d0) == Q4_HKV_OK &&
              d0.stagger_phase == custom_refresh[l] && d0.should_refresh,
              "E8 step 0 cold init reports custom stagger_phase");
        CHECK(q4_hkv_stagger_commit_refresh(&sched, l, 0ULL, 1024u, q_anchor, d0.reason) == Q4_HKV_OK,
              "E8 commit cold init");
    }
    q4_hkv_refresh_decision_t d4_1, d4_2, d8_1;
    CHECK(q4_hkv_stagger_eval(&sched, 1u, 4ULL, 1028u, q_anchor, &d4_1) == Q4_HKV_OK && !d4_1.should_refresh,
          "E8 slot 1 (phase 8) NOT due at step 4");
    CHECK(q4_hkv_stagger_eval(&sched, 2u, 4ULL, 1028u, q_anchor, &d4_2) == Q4_HKV_OK &&
          d4_2.should_refresh && d4_2.reason == Q4_HKV_REFRESH_SCHEDULED,
          "E8 slot 2 (phase 4) DUE at step 4");
    CHECK(q4_hkv_stagger_eval(&sched, 1u, 8ULL, 1032u, q_anchor, &d8_1) == Q4_HKV_OK &&
          d8_1.should_refresh && d8_1.reason == Q4_HKV_REFRESH_SCHEDULED,
          "E8 slot 1 (phase 8) DUE at step 8");

    /* Plaintext file save/reload (exact preservation + ri=15 rescaling -> [0, 10, 5]!) */
    char plain_path[384];
    snprintf(plain_path, sizeof(plain_path), "%s/phases_plain.q4ph", dir);
    CHECK(q4_hkv_stagger_save_phase_file(&sched, plain_path, NULL) == Q4_HKV_OK,
          "E8 save plaintext phase manifest");

    q4_hkv_stagger_scheduler_t reloaded;
    CHECK(q4_hkv_stagger_init(&reloaded, &pol) == Q4_HKV_OK, "E8 init target reload scheduler");
    CHECK(q4_hkv_stagger_load_phase_file(&reloaded, plain_path, NULL, 0u) == Q4_HKV_OK,
          "E8 reload plaintext phase manifest (override=0)");
    uint32_t out_fl[3] = { 99u, 99u, 99u }, out_rf[3] = { 99u, 99u, 99u };
    CHECK(q4_hkv_stagger_get_phases(&reloaded, out_fl, out_rf, 3u) == Q4_HKV_OK &&
          out_fl[0] == 0u && out_fl[1] == 2u && out_fl[2] == 1u &&
          out_rf[0] == 0u && out_rf[1] == 8u && out_rf[2] == 4u,
          "E8 exact custom flush_phase=[0,2,1] and refresh_phase=[0,8,4] preserved on reload");

    /* Override refresh_interval=15: preserves flush_phase=[0,2,1] and rescales to [0,10,5]! */
    CHECK(q4_hkv_stagger_load_phase_file(&reloaded, plain_path, NULL, 15u) == Q4_HKV_OK,
          "E8 reload plaintext phase manifest with override_ri=15");
    CHECK(q4_hkv_stagger_get_phases(&reloaded, out_fl, out_rf, 3u) == Q4_HKV_OK &&
          reloaded.policy.refresh_interval == 15u &&
          out_fl[0] == 0u && out_fl[1] == 2u && out_fl[2] == 1u &&
          out_rf[0] == 0u && out_rf[1] == 10u && out_rf[2] == 5u,
          "E8 override_ri=15 rescales refresh_phase to [0,10,5] via preserved flush_phase=[0,2,1]");

    /* Policy safety guard: reloading ri=12 into allow_extended_ri16=false scheduler fails closed */
    q4_hkv_refresh_policy_t pol_strict = pol;
    pol_strict.refresh_interval    = 8u;
    pol_strict.allow_extended_ri16 = false;
    q4_hkv_stagger_scheduler_t strict_sched;
    CHECK(q4_hkv_stagger_init(&strict_sched, &pol_strict) == Q4_HKV_OK, "E8 init strict ri<=8 scheduler");
    CHECK(q4_hkv_stagger_load_phase_file(&strict_sched, plain_path, NULL, 0u) == Q4_HKV_ERR_INVALID_ARG,
          "E8 manifest with ri=12 rejected when allow_extended_ri16=false");
    CHECK(q4_hkv_stagger_load_phase_file(&strict_sched, plain_path, NULL, 6u) == Q4_HKV_OK,
          "E8 override_ri=6 accepted on strict scheduler");
    CHECK(q4_hkv_stagger_get_phases(&strict_sched, out_fl, out_rf, 3u) == Q4_HKV_OK &&
          out_fl[0] == 0u && out_fl[1] == 2u && out_fl[2] == 1u &&
          out_rf[0] == 0u && out_rf[1] == 4u && out_rf[2] == 2u,
          "E8 override_ri=6 rescales [0,2,1] -> [0,4,2]");

    /* Legacy v1 manifest (no flush_phase & no refresh_phase): clean fallback to slot order [0,1,2] */
    uint8_t legacy_buf[Q4_HKV_PHASE_MANIFEST_BYTES];
    CHECK(q4_hkv_stagger_encode_phase_manifest(&sched, legacy_buf) == Q4_HKV_OK, "E8 encode base");
    legacy_buf[4] = (uint8_t)Q4_HKV_PHASE_VER_LEGACY;
    legacy_buf[5] = 0u;
    legacy_buf[6] = 0u; /* flags=0: neither flush_phase nor refresh_phase present */
    legacy_buf[7] = 0u;
    uint32_t lcrc = q4_fa_crc32(legacy_buf, 108u);
    memcpy(legacy_buf + 108u, &lcrc, 4u);

    CHECK(q4_hkv_stagger_decode_phase_manifest(&reloaded, legacy_buf, 0u) == Q4_HKV_OK,
          "E8 decode legacy v1 manifest succeeds");
    CHECK(q4_hkv_stagger_get_phases(&reloaded, out_fl, out_rf, 3u) == Q4_HKV_OK &&
          out_fl[0] == 0u && out_fl[1] == 1u && out_fl[2] == 2u &&
          out_rf[0] == 0u && out_rf[1] == 4u && out_rf[2] == 8u,
          "E8 legacy v1 falls back cleanly to slot order flush=[0,1,2] refresh=[0,4,8]");

    /* Tampered CRC32 rejected fail-closed */
    legacy_buf[20] ^= 0x01u;
    CHECK(q4_hkv_stagger_decode_phase_manifest(&reloaded, legacy_buf, 0u) == Q4_HKV_ERR_CORRUPT,
          "E8 corrupted manifest CRC32 rejected");

    /* AEAD-encrypted phase persistence + override + crypto-shredding lockout */
    q4_kv_aead_session_t *aead = q4_kv_aead_session_create();
    CHECK(aead != NULL, "E8 create AEAD session");
    char aead_path[384];
    snprintf(aead_path, sizeof(aead_path), "%s/phases_aead.q4ph", dir);
    CHECK(q4_hkv_stagger_save_phase_file(&sched, aead_path, aead) == Q4_HKV_OK,
          "E8 save AEAD-encrypted phase manifest");
    /* Plaintext open of AEAD file MUST fail closed */
    CHECK(q4_hkv_stagger_load_phase_file(&reloaded, aead_path, NULL, 0u) == Q4_HKV_ERR_CORRUPT,
          "E8 plaintext open of AEAD phase file fails closed");
    /* AEAD open restores exact custom phases and supports ri=15 rescaling */
    CHECK(q4_hkv_stagger_load_phase_file(&reloaded, aead_path, aead, 0u) == Q4_HKV_OK,
          "E8 AEAD load exact custom phases");
    CHECK(q4_hkv_stagger_get_phases(&reloaded, out_fl, out_rf, 3u) == Q4_HKV_OK &&
          out_fl[0] == 0u && out_fl[1] == 2u && out_fl[2] == 1u &&
          out_rf[0] == 0u && out_rf[1] == 8u && out_rf[2] == 4u,
          "E8 AEAD restored flush=[0,2,1] refresh=[0,8,4]");
    CHECK(q4_hkv_stagger_load_phase_file(&reloaded, aead_path, aead, 15u) == Q4_HKV_OK,
          "E8 AEAD load + rescale ri=15");
    CHECK(q4_hkv_stagger_get_phases(&reloaded, out_fl, out_rf, 3u) == Q4_HKV_OK &&
          out_rf[0] == 0u && out_rf[1] == 10u && out_rf[2] == 5u,
          "E8 AEAD rescaled refresh=[0,10,5]");
    /* Crypto-shred immediately locks out AEAD phase reload */
    CHECK(q4_kv_aead_session_shred(aead) == Q4_AEAD_OK, "E8 shred AEAD session");
    CHECK(q4_hkv_stagger_load_phase_file(&reloaded, aead_path, aead, 0u) == Q4_HKV_ERR_CRYPTO,
          "E8 shredded AEAD session blocks phase manifest reload");

    q4_kv_aead_session_destroy(aead);
    rm_tree(dir);
    printf("[TEST 8] PR #35 Session Phase Persistence OK | custom=[0,2,1]->[0,8,4], ri15->[0,10,5], legacy+AEAD+shred PASS\n");
}

/* =========================================================================
 * Test 9: HKV v0.8.1-v0.8.3 — Bounded Thread-Safe _L4FDPool (EMFILE Guard)
 * ========================================================================= */

typedef struct fdpool_thr_arg_s {
    q4_hkv_fdpool_t *pool;
    const char      *dir;
    uint32_t         tid;
    uint32_t         n_files;
    uint32_t         iters;
} fdpool_thr_arg_t;

static void *fdpool_worker_fn(void *arg) {
    fdpool_thr_arg_t *a = (fdpool_thr_arg_t *)arg;
    uint64_t rng = 0xFD009000ULL ^ ((uint64_t)a->tid * 0x9E3779B97F4A7C15ULL);
    uint8_t rbuf[64];
    for (uint32_t it = 0u; it < a->iters; ++it) {
        uint32_t fid = (uint32_t)(rng_next(&rng) % a->n_files);
        char fpath[384];
        snprintf(fpath, sizeof(fpath), "%s/layer_%02u.q4ks", a->dir, (unsigned)fid);
        int rc = q4_hkv_fdpool_pread_all(a->pool, fpath, rbuf, sizeof(rbuf), 0ULL);
        CHECK(rc == Q4_HKV_OK, "E9 concurrent fdpool pread_all OK");
        uint32_t got_fid = 0u;
        memcpy(&got_fid, rbuf, 4u);
        CHECK(got_fid == (0xA5000000u | fid), "E9 concurrent readback matches exact file tag");
    }
    return NULL;
}

static void test_09_bounded_l4_fdpool_emfile_guard(void) {
    char dir[256];
    CHECK(make_tmp_dir(dir, "hkv_v083_fdpool") == 0, "E9 mkdtemp");

    q4_hkv_fdpool_config_t cfg;
    q4_hkv_fdpool_config_default(&cfg);
    cfg.max_open_fds        = 4u;
    cfg.root_dir_opt        = dir;
    cfg.allow_create        = true;
    cfg.enable_rlimit_clamp = true;

    q4_hkv_fdpool_t *pool = q4_hkv_fdpool_create(&cfg);
    CHECK(pool != NULL, "E9 create bounded _L4FDPool (max_open_fds=4)");

    /* 1. Create & write 20 distinct L4 files -> verify strict bound peak_open_fds <= 4 */
    const uint32_t n_files = 20u;
    for (uint32_t i = 0u; i < n_files; ++i) {
        char fpath[384];
        snprintf(fpath, sizeof(fpath), "%s/layer_%02u.q4ks", dir, (unsigned)i);
        uint8_t wbuf[64];
        memset(wbuf, (int)(i & 0xFFu), sizeof(wbuf));
        uint32_t tag = 0xA5000000u | i;
        memcpy(wbuf, &tag, 4u);
        CHECK(q4_hkv_fdpool_pwrite_all(pool, fpath, wbuf, sizeof(wbuf), 0ULL, false) == Q4_HKV_OK,
              "E9 write L4 file via bounded fdpool");
    }
    q4_hkv_fdpool_stats_t st;
    q4_hkv_fdpool_get_stats(pool, &st);
    CHECK(st.peak_open_fds <= 4u && st.current_open_fds <= 4u && st.evictions >= 16u &&
          st.pinned_fds == 0u && st.bytes_written == (uint64_t)n_files * 64ULL,
          "E9 peak_open_fds strictly <= 4 with LRU evictions >= 16");

    /* 2. Security confinement: reject traversal outside root_dir and symlinks */
    char esc_path[384];
    snprintf(esc_path, sizeof(esc_path), "%s/../escape_test.q4ks", dir);
    uint8_t tmpb[16];
    CHECK(q4_hkv_fdpool_pread_all(pool, esc_path, tmpb, sizeof(tmpb), 0ULL) == Q4_HKV_ERR_INVALID_ARG,
          "E9 reject path traversal outside root_dir");

    char target0[384], sym_path[384];
    snprintf(target0, sizeof(target0), "%s/layer_00.q4ks", dir);
    snprintf(sym_path, sizeof(sym_path), "%s/symlink_00.q4ks", dir);
    if (symlink(target0, sym_path) == 0) {
        CHECK(q4_hkv_fdpool_pread_all(pool, sym_path, tmpb, sizeof(tmpb), 0ULL) == Q4_HKV_ERR_IO,
              "E9 reject symlink via O_NOFOLLOW");
        unlink(sym_path);
    }

    /* 3. Pin protection + deferred close on retire while pinned */
    q4_hkv_fdpool_handle_t hs[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        char fpath[384];
        snprintf(fpath, sizeof(fpath), "%s/layer_%02u.q4ks", dir, (unsigned)i);
        CHECK(q4_hkv_fdpool_acquire(pool, fpath, false, &hs[i]) == Q4_HKV_OK && hs[i].fd >= 0,
              "E9 pin 4 distinct L4 FDs");
    }
    /* All 4 slots pinned -> 5th acquire MUST fail closed with Q4_HKV_ERR_BUDGET (never close pinned FD!) */
    char f4[384];
    snprintf(f4, sizeof(f4), "%s/layer_04.q4ks", dir);
    q4_hkv_fdpool_handle_t h5;
    CHECK(q4_hkv_fdpool_acquire(pool, f4, false, &h5) == Q4_HKV_ERR_BUDGET,
          "E9 fail closed with Q4_HKV_ERR_BUDGET when all max_open_fds slots are pinned");

    /* Retire slot 0 while STILL pinned -> pread on pinned fd MUST still succeed, then release closes it! */
    CHECK(q4_hkv_fdpool_retire(pool, target0) == Q4_HKV_OK, "E9 retire pinned path");
    uint8_t pbuf[64];
    CHECK(pread(hs[0].fd, pbuf, sizeof(pbuf), 0) == (ssize_t)sizeof(pbuf),
          "E9 retired-while-pinned FD remains valid until release");
    CHECK(q4_hkv_fdpool_release(pool, &hs[0]) == Q4_HKV_OK, "E9 release retired slot 0");
    /* Now 1 slot is free -> 5th file acquires cleanly */
    CHECK(q4_hkv_fdpool_acquire(pool, f4, false, &h5) == Q4_HKV_OK && h5.fd >= 0,
          "E9 acquire succeeds immediately after retired pin released");
    CHECK(q4_hkv_fdpool_release(pool, &h5) == Q4_HKV_OK, "E9 release h5");
    for (uint32_t i = 1u; i < 4u; ++i) {
        CHECK(q4_hkv_fdpool_release(pool, &hs[i]) == Q4_HKV_OK, "E9 release pinned handles 1..3");
    }

    /* 4. 4-thread concurrent stress over 20 files with max_open_fds=4 */
    pthread_t thrs[4];
    fdpool_thr_arg_t targs[4];
    for (uint32_t t = 0u; t < 4u; ++t) {
        targs[t].pool    = pool;
        targs[t].dir     = dir;
        targs[t].tid     = t;
        targs[t].n_files = n_files;
        targs[t].iters   = 40u;
        CHECK(pthread_create(&thrs[t], NULL, fdpool_worker_fn, &targs[t]) == 0,
              "E9 spawn fdpool worker thread");
    }
    for (uint32_t t = 0u; t < 4u; ++t) {
        pthread_join(thrs[t], NULL);
    }
    q4_hkv_fdpool_get_stats(pool, &st);
    CHECK(st.peak_open_fds <= 4u && st.pinned_fds == 0u && st.hits > 0u,
          "E9 4-thread concurrent stress bounded peak<=4 with cache hits and 0 leaked pins");

    uint32_t evicted_idle = q4_hkv_fdpool_evict_idle(pool, 0u);
    q4_hkv_fdpool_get_stats(pool, &st);
    CHECK(evicted_idle > 0u && st.current_open_fds == 0u,
          "E9 evict_idle drains all unpinned FDs cleanly");
    q4_hkv_fdpool_destroy(pool);

    /* 5. Real OS kernel EMFILE recovery test (temporarily lowers soft RLIMIT_NOFILE, always restores!) */
    uint64_t emfile_rec = 0ULL;
    struct rlimit orig_rl;
    if (getrlimit(RLIMIT_NOFILE, &orig_rl) == 0 && orig_rl.rlim_cur >= 32u) {
        /* Probe highest currently open fd via dup(0) */
        int probe_fd = dup(0);
        if (probe_fd >= 0) {
            close(probe_fd);
            /* Create a pool with cap=8 (rlimit_clamp disabled so pool holds 5 idle FDs near soft cap) */
            q4_hkv_fdpool_config_t ecfg;
            q4_hkv_fdpool_config_default(&ecfg);
            ecfg.max_open_fds        = 8u;
            ecfg.root_dir_opt        = dir;
            ecfg.allow_create        = false;
            ecfg.enable_rlimit_clamp = false;
            q4_hkv_fdpool_t *epool = q4_hkv_fdpool_create(&ecfg);
            CHECK(epool != NULL, "E9 create EMFILE-test pool");

            /* Populate 4 cached unpinned FDs in epool */
            for (uint32_t i = 0u; i < 4u; ++i) {
                char fpath[384];
                snprintf(fpath, sizeof(fpath), "%s/layer_%02u.q4ks", dir, (unsigned)i);
                uint8_t rb[16];
                CHECK(q4_hkv_fdpool_pread_all(epool, fpath, rb, sizeof(rb), 0ULL) == Q4_HKV_OK,
                      "E9 prime epool cached FD");
            }
            /* Probe next free fd number, then clamp soft limit so NO free FDs remain */
            int hi_fd = dup(0);
            if (hi_fd >= 0) {
                close(hi_fd);
                struct rlimit tight_rl = orig_rl;
                tight_rl.rlim_cur = (rlim_t)hi_fd;
                if (setrlimit(RLIMIT_NOFILE, &tight_rl) == 0) {
                    /* Opening layer_10 MUST hit real kernel EMFILE -> sweep 4 idle FDs -> succeed! */
                    char f10[384];
                    snprintf(f10, sizeof(f10), "%s/layer_10.q4ks", dir);
                    uint8_t rb10[64];
                    int erc = q4_hkv_fdpool_pread_all(epool, f10, rb10, sizeof(rb10), 0ULL);
                    (void)setrlimit(RLIMIT_NOFILE, &orig_rl); /* Restore immediately! */
                    uint32_t got10 = 0u;
                    memcpy(&got10, rb10, 4u);
                    q4_hkv_fdpool_stats_t est;
                    q4_hkv_fdpool_get_stats(epool, &est);
                    emfile_rec = est.emfile_recoveries;
                    CHECK(erc == Q4_HKV_OK && got10 == (0xA5000000u | 10u) &&
                          est.emfile_recoveries >= 1u,
                          "E9 real OS EMFILE caught -> emergency LRU sweep -> retry succeeded!");
                } else {
                    (void)setrlimit(RLIMIT_NOFILE, &orig_rl);
                }
            }
            q4_hkv_fdpool_destroy(epool);
        }
    }

    rm_tree(dir);
    printf("[TEST 9] Bounded _L4FDPool EMFILE Guard OK | peak<=4/20 files, 4-thr stress PASS, emfile_recoveries=%llu\n",
           (unsigned long long)emfile_rec);
}

/* =========================================================================
 * Test 10: HKV v0.8.2-v0.8.3 PR #47 — Zero-Read-Amp Layerwise L4 Prefill
 *          (O(T^2) -> 0 B L4 Reads + Exact GQA Parity + _L4FDPool + AEAD)
 * ========================================================================= */

static void ref_causal_gqa_all(const float *q_all,
                               const float *k_all,
                               const float *v_all,
                               uint32_t T,
                               float attn_scale,
                               float *out_all) {
    const uint32_t q_heads  = 16u;
    const uint32_t q_per_kv = 8u;
    const size_t   q_stride = (size_t)q_heads * (size_t)Q4_FA_HEAD_DIM;
    for (uint32_t pos = 0u; pos < T; ++pos) {
        const float *q_tok = q_all + (size_t)pos * q_stride;
        float       *o_tok = out_all + (size_t)pos * q_stride;
        for (uint32_t qh = 0u; qh < q_heads; ++qh) {
            const uint32_t kvh = qh / q_per_kv;
            const float *qv = q_tok + (size_t)qh * (size_t)Q4_FA_HEAD_DIM;
            float       *ov = o_tok + (size_t)qh * (size_t)Q4_FA_HEAD_DIM;
            double max_s = -DBL_MAX;
            for (uint32_t t = 0u; t <= pos; ++t) {
                const float *kt = k_all + (size_t)t * (size_t)Q4_HKV_THINK_KV_FLOATS +
                                  (size_t)kvh * (size_t)Q4_FA_HEAD_DIM;
                double dot = 0.0;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) dot += (double)qv[d] * (double)kt[d];
                double s = dot * (double)attn_scale;
                if (s > max_s) max_s = s;
            }
            double sum_w = 0.0;
            double acc[Q4_FA_HEAD_DIM];
            memset(acc, 0, sizeof(acc));
            for (uint32_t t = 0u; t <= pos; ++t) {
                const float *kt = k_all + (size_t)t * (size_t)Q4_HKV_THINK_KV_FLOATS +
                                  (size_t)kvh * (size_t)Q4_FA_HEAD_DIM;
                const float *vt = v_all + (size_t)t * (size_t)Q4_HKV_THINK_KV_FLOATS +
                                  (size_t)kvh * (size_t)Q4_FA_HEAD_DIM;
                double dot = 0.0;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) dot += (double)qv[d] * (double)kt[d];
                double w = exp(dot * (double)attn_scale - max_s);
                sum_w += w;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) acc[d] += w * (double)vt[d];
            }
            for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                ov[d] = (float)(acc[d] / sum_w);
            }
        }
    }
}

static void test_10_pr47_zero_read_amp_layerwise_l4_prefill(void) {
    /* 1. Analytical O(T^2) read-amplification verification across 32K / 64K / 128K + AUTO 1M/8GB fallback */
    const uint32_t ctx_lens[3] = { 32768u, 65536u, 131072u };
    double amp_128k = 0.0;
    double saved_gib_128k = 0.0;
    for (uint32_t i = 0u; i < 3u; ++i) {
        q4_hkv_zra_config_t pcfg;
        q4_hkv_zra_config_default(&pcfg);
        pcfg.mode                   = Q4_HKV_PREFILL_MODE_LAYERWISE;
        pcfg.n_qsa_layers           = 10u;
        pcfg.prefill_tokens         = ctx_lens[i];
        pcfg.q_chunk                = 1024u;
        pcfg.archive_chunk_tokens   = 1024u;
        pcfg.hot_window             = 128u;
        pcfg.kv_bytes_per_tok_layer = 2048u; /* FP16 [2, 256] K+V */

        q4_hkv_zra_plan_t plan;
        CHECK(q4_hkv_zra_plan_compute(&pcfg, &plan) == Q4_HKV_OK, "E10 ZRA plan compute");
        CHECK(plan.effective_mode == Q4_HKV_PREFILL_MODE_LAYERWISE &&
              plan.effective_l4_read_bytes == 0ULL &&
              plan.streaming_baseline_l4_read_bytes > plan.archived_l4_bytes * 10ULL &&
              plan.single_layer_transient_bytes * 10ULL == plan.multilayer_kv_bytes,
              "E10 layerwise eliminates O(T^2) L4 reads to 0 B at 1/10th transient RAM");
        if (ctx_lens[i] == 131072u) {
            amp_128k       = plan.streaming_read_amp_factor;
            saved_gib_128k = plan.ram_saved_vs_multilayer_gib;
        }
    }
    CHECK(amp_128k >= 60.0 && saved_gib_128k >= 2.2,
          "E10 128K read-amp >= 60x eliminated and >= 2.2 GiB transient RAM saved vs multi-layer");

    /* PR #47 validation guards: non-empty cache, bad q_chunk/archive_chunk, AUTO 1M/8GB streaming fallback */
    q4_hkv_zra_config_t guard_cfg;
    q4_hkv_zra_config_default(&guard_cfg);
    guard_cfg.mode                   = Q4_HKV_PREFILL_MODE_LAYERWISE;
    guard_cfg.existing_cached_tokens = 64u;
    q4_hkv_zra_plan_t gplan;
    CHECK(q4_hkv_zra_plan_compute(&guard_cfg, &gplan) == Q4_HKV_ERR_STATE,
          "E10 forced LAYERWISE fails closed on non-empty cache (existing_cached_tokens > 0)");
    guard_cfg.mode = Q4_HKV_PREFILL_MODE_AUTO;
    CHECK(q4_hkv_zra_plan_compute(&guard_cfg, &gplan) == Q4_HKV_OK &&
          gplan.effective_mode == Q4_HKV_PREFILL_MODE_STREAMING,
          "E10 AUTO falls back to STREAMING when cache is non-empty");

    q4_hkv_zra_config_t m1_cfg;
    q4_hkv_zra_config_default(&m1_cfg);
    m1_cfg.mode             = Q4_HKV_PREFILL_MODE_AUTO;
    m1_cfg.prefill_tokens   = 1048576u; /* 1M context: 1 layer FP16 = 2.0 GiB > 512 MiB 8 GB budget */
    m1_cfg.ram_budget_bytes = 512ULL * 1024ULL * 1024ULL;
    CHECK(q4_hkv_zra_plan_compute(&m1_cfg, &gplan) == Q4_HKV_OK &&
          gplan.effective_mode == Q4_HKV_PREFILL_MODE_STREAMING,
          "E10 AUTO falls back to bounded STREAMING at 1M on 8 GB RAM budget");

    q4_hkv_zra_config_t bad_cfg;
    q4_hkv_zra_config_default(&bad_cfg);
    bad_cfg.archive_chunk_tokens = 10u; /* Not multiple of 8 */
    CHECK(q4_hkv_zra_plan_compute(&bad_cfg, &gplan) == Q4_HKV_ERR_INVALID_ARG,
          "E10 reject non-page-aligned archive_chunk_tokens");
    bad_cfg.archive_chunk_tokens = 1024u;
    bad_cfg.q_chunk = 0u;
    CHECK(q4_hkv_zra_plan_compute(&bad_cfg, &gplan) == Q4_HKV_ERR_INVALID_ARG,
          "E10 reject q_chunk == 0");

    /* 2. End-to-End Live Execution: 4 QSA layers x T=96 tokens, q_chunk=24, hot_window=32,
     *    cold=64 tokens (8 pages/layer), bounded _L4FDPool (max_open_fds=2) + AES-256-GCM AEAD + SBOX! */
    char dir[256];
    CHECK(make_tmp_dir(dir, "hkv_v083_zra") == 0, "E10 mkdtemp");

    q4_hkv_fdpool_config_t fcfg;
    q4_hkv_fdpool_config_default(&fcfg);
    fcfg.max_open_fds = 2u; /* Strictly smaller than 4 QSA layers -> exercises LRU eviction too! */
    fcfg.root_dir_opt = dir;
    q4_hkv_fdpool_t *fdpool = q4_hkv_fdpool_create(&fcfg);
    CHECK(fdpool != NULL, "E10 create bounded _L4FDPool (max_open_fds=2)");

    q4_kv_aead_session_t *aead = q4_kv_aead_session_create();
    CHECK(aead != NULL, "E10 create AEAD session");

    const uint32_t n_layers = 4u;
    const uint32_t T        = 96u;
    const uint32_t q_chunk  = 24u;
    const uint32_t hot_win  = 32u;
    const float attn_scale  = 1.0f / sqrtf((float)Q4_FA_HEAD_DIM);

    q4_hkv_zra_config_t zcfg;
    q4_hkv_zra_config_default(&zcfg);
    zcfg.mode                   = Q4_HKV_PREFILL_MODE_LAYERWISE;
    zcfg.n_qsa_layers           = n_layers;
    zcfg.prefill_tokens         = T;
    zcfg.q_chunk                = q_chunk;
    zcfg.archive_chunk_tokens   = 32u;
    zcfg.hot_window             = hot_win;
    zcfg.kv_bytes_per_tok_layer = (uint32_t)(Q4_HKV_THINK_KV_FLOATS * 2u * sizeof(float));
    zcfg.generation_id          = 47ULL;
    zcfg.track_idx_k            = true;

    q4_hkv_zra_prefill_t *zra = q4_hkv_zra_prefill_create(&zcfg, aead, fdpool, dir, NULL, NULL);
    CHECK(zra != NULL, "E10 create Zero-Read-Amp layerwise L4 prefill executor");

    float *q_all   = (float *)malloc((size_t)T * 16u * Q4_FA_HEAD_DIM * sizeof(float));
    float *k_all   = (float *)malloc((size_t)T * Q4_HKV_THINK_KV_FLOATS * sizeof(float));
    float *v_all   = (float *)malloc((size_t)T * Q4_HKV_THINK_KV_FLOATS * sizeof(float));
    float *ik_all  = (float *)malloc((size_t)T * Q4_FA_IDX_DIM * sizeof(float));
    float *out_zra = (float *)malloc((size_t)T * 16u * Q4_FA_HEAD_DIM * sizeof(float));
    float *out_ref = (float *)malloc((size_t)T * 16u * Q4_FA_HEAD_DIM * sizeof(float));
    float *hot_k   = (float *)malloc((size_t)hot_win * Q4_HKV_THINK_KV_FLOATS * sizeof(float));
    float *hot_v   = (float *)malloc((size_t)hot_win * Q4_HKV_THINK_KV_FLOATS * sizeof(float));
    CHECK(q_all && k_all && v_all && ik_all && out_zra && out_ref && hot_k && hot_v,
          "E10 allocate test buffers");

    uint64_t rng = 0x47004747ULL;
    float worst_attn_diff = 0.0f;

    for (uint32_t l = 0u; l < n_layers; ++l) {
        fill_rand_f32(q_all,  T * 16u * Q4_FA_HEAD_DIM, &rng, 0.5f);
        fill_rand_f32(k_all,  T * Q4_HKV_THINK_KV_FLOATS, &rng, 0.5f);
        fill_rand_f32(v_all,  T * Q4_HKV_THINK_KV_FLOATS, &rng, 0.5f);
        fill_rand_f32(ik_all, T * Q4_FA_IDX_DIM, &rng, 0.5f);

        CHECK(q4_hkv_zra_begin_layer(zra, l) == Q4_HKV_OK, "E10 begin layer");
        /* Overlapping second layer MUST fail closed */
        if (l + 1u < n_layers) {
            CHECK(q4_hkv_zra_begin_layer(zra, l + 1u) == Q4_HKV_ERR_STATE,
                  "E10 concurrent second layer blocked fail-closed");
        }

        /* Stream q_chunk tiles: append -> exact causal GQA attention with 0 B L4 reads! */
        for (uint32_t pos = 0u; pos < T; pos += q_chunk) {
            uint32_t n = (pos + q_chunk <= T) ? q_chunk : (T - pos);
            CHECK(q4_hkv_zra_append_qchunk(
                      zra, pos,
                      k_all + (size_t)pos * Q4_HKV_THINK_KV_FLOATS,
                      v_all + (size_t)pos * Q4_HKV_THINK_KV_FLOATS,
                      ik_all + (size_t)pos * Q4_FA_IDX_DIM,
                      n) == Q4_HKV_OK,
                  "E10 append q_chunk");
            CHECK(q4_hkv_zra_attend_qchunk_gqa(
                      zra, pos,
                      q_all + (size_t)pos * 16u * Q4_FA_HEAD_DIM,
                      n, attn_scale,
                      out_zra + (size_t)pos * 16u * Q4_FA_HEAD_DIM) == Q4_HKV_OK,
                  "E10 attend q_chunk GQA (0 L4 reads)");
        }

        /* Verify exact causal GQA parity on layer 0 & layer 3 vs full reference */
        if (l == 0u || l == n_layers - 1u) {
            ref_causal_gqa_all(q_all, k_all, v_all, T, attn_scale, out_ref);
            for (size_t k = 0u; k < (size_t)T * 16u * Q4_FA_HEAD_DIM; ++k) {
                float d = fabsf(out_zra[k] - out_ref[k]);
                if (d > worst_attn_diff) worst_attn_diff = d;
            }
        }

        /* Archive cold tokens -> L4 AEAD pages via _L4FDPool, retain hot window, build SBOX, free transient RAM! */
        uint32_t got_hot = 0u;
        q4_hkv_sbox_index_t sbox;
        CHECK(q4_hkv_zra_archive_and_release_layer(zra, hot_k, hot_v, hot_win, &got_hot, &sbox) == Q4_HKV_OK,
              "E10 archive cold pages + release transient layer RAM");
        CHECK(got_hot == hot_win, "E10 exact hot_window tokens retained");
        CHECK(sbox.total_r4_blocks == (T - hot_win) / 4u && sbox.extra_disk_bytes == 0ULL,
              "E10 cold SBOX built with 0 extra disk bytes");
        q4_hkv_sbox_index_destroy(&sbox);

        /* Verify hot window matches exact tail [T - hot_win .. T - 1] bit-for-bit */
        const size_t hot_bytes = (size_t)hot_win * Q4_HKV_THINK_KV_FLOATS * sizeof(float);
        CHECK(memcmp(hot_k, k_all + (size_t)(T - hot_win) * Q4_HKV_THINK_KV_FLOATS, hot_bytes) == 0 &&
              memcmp(hot_v, v_all + (size_t)(T - hot_win) * Q4_HKV_THINK_KV_FLOATS, hot_bytes) == 0,
              "E10 hot window K/V bit-exact match");

        /* Immediately after release, transient RAM MUST be 0 B! */
        q4_hkv_zra_stats_t zst;
        q4_hkv_zra_get_stats(zra, &zst);
        CHECK(zst.current_transient_kv_bytes == 0ULL && zst.prefill_l4_read_bytes == 0ULL,
              "E10 transient RAM reclaimed to 0 B and prefill_l4_read_bytes strictly 0 B");
    }

    CHECK(worst_attn_diff <= 1e-6f, "E10 causal GQA parity <= 1e-6f vs full FP64 reference");

    /* Verify post-prefill decode readback across all 4 layers x 8 cold pages via bounded _L4FDPool + AEAD */
    for (uint32_t l = 0u; l < n_layers; ++l) {
        for (uint32_t pid = 0u; pid < (T - hot_win) / Q4_FA_TOKENS_PER_PAGE; ++pid) {
            q4_fa_ufs_page_t page;
            CHECK(q4_hkv_zra_readback_archived_page(zra, l, pid, &page) == Q4_HKV_OK &&
                  page.hdr.layer_slot == (uint16_t)l &&
                  page.hdr.page_id == pid &&
                  page.hdr.valid_tokens == Q4_FA_TOKENS_PER_PAGE,
                  "E10 readback AEAD-verified cold TQ-K4V3 page via _L4FDPool");
        }
    }

    q4_hkv_zra_stats_t zst;
    q4_hkv_zra_get_stats(zra, &zst);
    q4_hkv_fdpool_stats_t fst;
    q4_hkv_fdpool_get_stats(fdpool, &fst);
    CHECK(zst.layers_completed == n_layers &&
          zst.cold_pages_archived == (uint64_t)n_layers * 8ULL &&
          zst.aead_pages_sealed == (uint64_t)n_layers * 8ULL &&
          zst.prefill_l4_read_bytes == 0ULL &&
          zst.current_transient_kv_bytes == 0ULL &&
          fst.peak_open_fds <= 2u && fst.evictions >= 2u,
          "E10 full 4-layer stats: 0 B prefill L4 reads, 32 AEAD pages sealed, _L4FDPool peak<=2");

    /* Crypto-shredding immediately locks out archived cold page readback! */
    CHECK(q4_kv_aead_session_shred(aead) == Q4_AEAD_OK, "E10 shred AEAD session");
    q4_fa_ufs_page_t blocked_page;
    CHECK(q4_hkv_zra_readback_archived_page(zra, 0u, 0u, &blocked_page) == Q4_HKV_ERR_CRYPTO,
          "E10 shredded AEAD session cryptographically locks out archived cold L4 pages");

    free(q_all);
    free(k_all);
    free(v_all);
    free(ik_all);
    free(out_zra);
    free(out_ref);
    free(hot_k);
    free(hot_v);
    q4_hkv_zra_prefill_destroy(zra);
    q4_hkv_fdpool_destroy(fdpool);
    q4_kv_aead_session_destroy(aead);
    rm_tree(dir);
    printf("[TEST 10] PR #47 Zero-Read-Amp Layerwise L4 Prefill OK | 128K amp=%.1fx->0 B, saved=%.2f GiB, gqa_err=%.2e, fdpool_peak<=2\n",
           amp_128k, saved_gib_128k, (double)worst_attn_diff);
}

static void test_11_issue_327_zra_budget_and_sbox_trailing(void) {
    /* #327 Item #2 [P1]: ZRA planner MUST budget actual FP32 transient footprint (4096 B/tok
     * + 512 B/tok idx_k_buf when track_idx_k=true) so AUTO/LAYERWISE match begin_layer() 1:1. */
    const uint32_t T = 64u;
    q4_hkv_zra_config_t cfg;
    q4_hkv_zra_config_default(&cfg);
    CHECK(cfg.kv_bytes_per_tok_layer == (uint32_t)(Q4_HKV_THINK_KV_FLOATS * 2u * sizeof(float)),
          "E11 default kv_bytes_per_tok_layer equals exact FP32 K+V 4096 B/tok");

    /* Even if caller passes legacy FP16 2048 B/tok, planner enforces true FP32 4096 B/tok! */
    cfg.prefill_tokens         = T;
    cfg.q_chunk                = 32u;
    cfg.archive_chunk_tokens   = 32u;
    cfg.hot_window             = 16u;
    cfg.kv_bytes_per_tok_layer = 2048u;
    cfg.track_idx_k            = false;
    cfg.mode                   = Q4_HKV_PREFILL_MODE_AUTO;
    cfg.ram_budget_bytes       = (uint64_t)T * 3072ULL; /* Between 2048*T and 4096*T */

    q4_hkv_zra_plan_t plan;
    CHECK(q4_hkv_zra_plan_compute(&cfg, &plan) == Q4_HKV_OK &&
          plan.effective_mode == Q4_HKV_PREFILL_MODE_STREAMING &&
          plan.single_layer_transient_bytes == (uint64_t)T * 4096ULL,
          "E11 AUTO falls back to STREAMING for budget in [2048*T, 4096*T)");

    cfg.mode = Q4_HKV_PREFILL_MODE_LAYERWISE;
    CHECK(q4_hkv_zra_plan_compute(&cfg, &plan) == Q4_HKV_ERR_BUDGET,
          "E11 forced LAYERWISE rejects budget < 4096*T upfront with Q4_HKV_ERR_BUDGET");

    /* With track_idx_k=true, true transient is 4608 B/tok: 4096*T must fall back, 4608*T succeeds! */
    cfg.track_idx_k      = true;
    cfg.mode             = Q4_HKV_PREFILL_MODE_AUTO;
    cfg.ram_budget_bytes = (uint64_t)T * 4096ULL;
    CHECK(q4_hkv_zra_plan_compute(&cfg, &plan) == Q4_HKV_OK &&
          plan.effective_mode == Q4_HKV_PREFILL_MODE_STREAMING &&
          plan.single_layer_transient_bytes == (uint64_t)T * 4608ULL,
          "E11 track_idx_k=true AUTO falls back to STREAMING when budget=4096*T < 4608*T");

    cfg.ram_budget_bytes = (uint64_t)T * 4608ULL;
    CHECK(q4_hkv_zra_plan_compute(&cfg, &plan) == Q4_HKV_OK &&
          plan.effective_mode == Q4_HKV_PREFILL_MODE_LAYERWISE,
          "E11 track_idx_k=true AUTO selects LAYERWISE at exact 4608*T budget");
    q4_hkv_zra_prefill_t *z_fit = q4_hkv_zra_prefill_create(&cfg, NULL, NULL, NULL, NULL, NULL);
    CHECK(z_fit != NULL && q4_hkv_zra_begin_layer(z_fit, 0u) == Q4_HKV_OK,
          "E11 begin_layer() succeeds at exact 4608*T planned budget (0 mismatch!)");
    q4_hkv_zra_prefill_destroy(z_fit);

    /* #327 Item #6.2 [P2]: Cold SBOX covers trailing cold_toks % 4 tokens (incl. 1..3 and 10) */
    const uint32_t cold_cases[2] = { 3u, 10u };
    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const uint32_t cold_n  = cold_cases[ci];
        const uint32_t hot_n   = 16u;
        const uint32_t tot_n   = cold_n + hot_n;
        const uint32_t exp_r4  = (cold_n + 3u) / 4u;

        q4_hkv_zra_config_t scfg;
        q4_hkv_zra_config_default(&scfg);
        scfg.mode                 = Q4_HKV_PREFILL_MODE_LAYERWISE;
        scfg.n_qsa_layers         = 1u;
        scfg.prefill_tokens       = tot_n;
        scfg.q_chunk              = tot_n;
        scfg.archive_chunk_tokens = 16u;
        scfg.hot_window           = hot_n;
        scfg.track_idx_k          = true;

        q4_hkv_zra_prefill_t *z = q4_hkv_zra_prefill_create(&scfg, NULL, NULL, NULL, NULL, NULL);
        CHECK(z != NULL && q4_hkv_zra_begin_layer(z, 0u) == Q4_HKV_OK, "E11 begin SBOX tail test");
        float *kb  = (float *)calloc((size_t)tot_n * Q4_HKV_THINK_KV_FLOATS, sizeof(float));
        float *vb  = (float *)calloc((size_t)tot_n * Q4_HKV_THINK_KV_FLOATS, sizeof(float));
        float *ikb = (float *)calloc((size_t)tot_n * Q4_FA_IDX_DIM, sizeof(float));
        CHECK(kb && vb && ikb, "E11 alloc SBOX tail buffers");
        if (kb && vb && ikb && z) {
            /* Set distinct values on trailing tokens so SBOX max reflects them */
            for (uint32_t t = 0u; t < cold_n; ++t) {
                ikb[(size_t)t * Q4_FA_IDX_DIM] = (t + 1u == cold_n) ? 10.0f : 1.0f;
            }
            CHECK(q4_hkv_zra_append_qchunk(z, 0u, kb, vb, ikb, tot_n) == Q4_HKV_OK,
                  "E11 append SBOX tail tokens");
            q4_hkv_sbox_index_t sbox;
            memset(&sbox, 0, sizeof(sbox));
            CHECK(q4_hkv_zra_archive_and_release_layer(z, NULL, NULL, 0u, NULL, &sbox) == Q4_HKV_OK,
                  "E11 archive layer with non-multiple-of-4 cold_toks");
            const float hi0 = (sbox.n_sboxes >= 1u)
                            ? (sbox.boxes[0].min_val + sbox.boxes[0].scale * (float)sbox.boxes[0].hi_q[0])
                            : 0.0f;
            CHECK(sbox.total_r4_blocks == exp_r4 && sbox.n_sboxes >= 1u && hi0 >= 3.99f,
                  "E11 cold SBOX covers trailing cold_toks % 4 tokens accurately");
            q4_hkv_sbox_index_destroy(&sbox);
        }
        free(kb);
        free(vb);
        free(ikb);
        q4_hkv_zra_prefill_destroy(z);
    }
    printf("[TEST 11] Issue #327 ZRA FP32 Budget Parity & Cold SBOX %% 4 Coverage OK\n");
}

/* =========================================================================
 * Test 12: #325-7.1 O_NONBLOCK FIFO-DoS Hardening across AEAD & HKV v0.8.3
 * ========================================================================= */
static void test_12_325_fifo_nonblock_hardening(void) {
    char dir[256];
    CHECK(make_tmp_dir(dir, "hkv_325_fifo") == 0, "E12 mkdtemp");

    char fifo_path[384];
    snprintf(fifo_path, sizeof(fifo_path), "%s/trap.fifo", dir);
    CHECK(mkfifo(fifo_path, 0600) == 0, "E12 create POSIX FIFO");

    q4_kv_aead_session_t *aead = q4_kv_aead_session_create();
    CHECK(aead != NULL, "E12 create AEAD session");

    /* 1. q4_kv_aead_open_file_verified MUST reject FIFO without blocking */
    uint8_t *pt = NULL;
    size_t pt_len = 0u;
    int arc = q4_kv_aead_open_file_verified(aead, fifo_path, Q4_AEAD_KIND_Q4STATE,
                                            1ULL, NULL, 0u, &pt, &pt_len);
    CHECK(arc != Q4_AEAD_OK && pt == NULL && pt_len == 0u,
          "E12 q4_kv_aead_open_file_verified rejects FIFO without hanging");

    /* 2. q4_hkv_stagger_load_phase_file MUST reject FIFO without blocking */
    q4_hkv_refresh_policy_t pol;
    q4_hkv_refresh_policy_default(&pol);
    q4_hkv_stagger_scheduler_t sched;
    CHECK(q4_hkv_stagger_init(&sched, &pol) == Q4_HKV_OK, "E12 init stagger scheduler");
    CHECK(q4_hkv_stagger_load_phase_file(&sched, fifo_path, NULL, 0u) != Q4_HKV_OK,
          "E12 q4_hkv_stagger_load_phase_file rejects FIFO without hanging");

    /* 3. q4_hkv_dlog_open MUST reject FIFO without blocking */
    uint8_t fake_sha[32];
    memset(fake_sha, 0x33, sizeof(fake_sha));
    q4_hkv_dlog_t *dlog = NULL;
    CHECK(q4_hkv_dlog_open(fifo_path, fake_sha, 1024ULL, NULL, NULL, false, &dlog) != Q4_HKV_OK &&
          dlog == NULL,
          "E12 q4_hkv_dlog_open rejects FIFO without hanging");

    /* 4. q4_hkv_fdpool_pread_all MUST reject FIFO without blocking */
    q4_hkv_fdpool_config_t fcfg;
    q4_hkv_fdpool_config_default(&fcfg);
    fcfg.max_open_fds = 4u;
    fcfg.root_dir_opt = dir;
    q4_hkv_fdpool_t *fdpool = q4_hkv_fdpool_create(&fcfg);
    CHECK(fdpool != NULL, "E12 create fdpool");
    if (fdpool) {
        uint8_t rb[16];
        CHECK(q4_hkv_fdpool_pread_all(fdpool, fifo_path, rb, sizeof(rb), 0ULL) != Q4_HKV_OK,
              "E12 q4_hkv_fdpool_pread_all rejects FIFO without hanging");

        /* Regular file still works cleanly after clearing O_NONBLOCK */
        char reg_path[384];
        snprintf(reg_path, sizeof(reg_path), "%s/ok.bin", dir);
        const uint8_t payload[16] = "HARMONY_325_OK!";
        CHECK(q4_hkv_fdpool_pwrite_all(fdpool, reg_path, payload, sizeof(payload), 0ULL, false) == Q4_HKV_OK &&
              q4_hkv_fdpool_pread_all(fdpool, reg_path, rb, sizeof(rb), 0ULL) == Q4_HKV_OK &&
              memcmp(rb, payload, sizeof(payload)) == 0,
              "E12 fdpool regular file I/O succeeds cleanly after O_NONBLOCK clear");
        q4_hkv_fdpool_destroy(fdpool);
    }

    q4_kv_aead_session_destroy(aead);
    rm_tree(dir);
    printf("[TEST 12] #325-7.1 O_NONBLOCK FIFO-DoS Hardening OK (all 4 open sites non-blocking)\n");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Harmony v4.2 Track 4.2-5 HorizonKV v0.5.1 + v0.8.3 + AEAD Test Suite ===\n");
    test_01_staggered_refresh_and_ri16();
    test_02_layerwise_prefill_l4_spill();
    test_03_width_debiased_sbox_pruning();
    test_04_active_think_draft_gc();
    test_05_adaptive_3tier_policy();
    test_06_aes256_gcm_aead_and_shred();
    test_07_generation_isolated_delta_log();
    test_08_pr35_session_phase_persistence();
    test_09_bounded_l4_fdpool_emfile_guard();
    test_10_pr47_zero_read_amp_layerwise_l4_prefill();
    test_11_issue_327_zra_budget_and_sbox_trailing();
    test_12_325_fifo_nonblock_hardening();
    printf("HKV_V051 RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
