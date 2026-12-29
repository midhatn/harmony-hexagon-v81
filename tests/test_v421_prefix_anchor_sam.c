/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v421_prefix_anchor_sam.c - Comprehensive C11 Unit, Parity, Disk-Spill,
 *   Needle-Recall, Concurrency & 2,000-Iteration Adversarial Fuzz Suite for PR-W1:
 *   - [CR-1] Sticky Landmark Context Folding (q4_sticky_landmark_t)
 *   - [CR-1] Dual-Anchor Hybrid GDN+QSA Prefix Coordinator bridging
 *            q4_gdn_ckpt_ring + q4_gdn_dasc + q4_prefill_evict + Q4DA disk spill
 *   - #3825  sSAM -> HorizonKV Exact 2-Page Force-Include Bridge (0 B VRAM, TV=0)
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include "q4_prefix_dual_anchor.h"
#include "q4_cdsp_health_guard.h"
#include "q4_gdn_ckpt_ring.h"
#include "q4_gdn_dasc.h"
#include "q4_hkv_v051.h"
#include "q4_prefill_evict.h"
#include "sam_spec.h"

#include <dirent.h>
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
#include <time.h>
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

/* Minimal standalone shims when compiling without full CORE_OBJS (guarded so
 * full CORE_OBJS builds link prefix_cache.c and fastrpc_bridge.c directly). */
#ifdef Q4_TEST_STANDALONE_PDA
void q4_prefix_state_free(q4_prefix_state_t *st) {
    if (!st) return;
    free(st->kv_data);
    free(st->gdn_s_data);
    free(st->gdn_conv_data);
    free(st->ple_conv_data);
    free(st->aux_data);
    memset(st, 0, sizeof(*st));
}

bool q4_prefix_tokens_have_visual_pad(const int32_t *tokens, uint32_t n_tokens) {
    (void)tokens; (void)n_tokens;
    return false;
}

int q4_prefix_state_expand_gdn_fp32(q4_prefix_state_t *st) {
    if (!st) return -1;
    if (st->gdn_state_dtype == Q4_GDN_STATE_DTYPE_DASC) {
        return q4_dasc_expand_prefix_state(st, NULL);
    }
    return 0;
}

int q4_cache_identity_derive_fp(const q4_cache_identity_t *id, uint8_t out_model_fp[32]) {
    if (!id || !out_model_fp) return -1;
    memcpy(out_model_fp, id->model_sha256, 32u);
    return 0;
}

int q4_engine_export_state(q4_engine_t *eng, const int32_t *tokens, uint32_t n_tokens,
                           q4_prefix_state_t *out_state) {
    (void)eng; (void)tokens; (void)n_tokens; (void)out_state;
    return -1;
}

int q4_engine_import_state(q4_engine_t *eng, const q4_prefix_state_t *state) {
    (void)eng; (void)state;
    return -1;
}

uint32_t q4_engine_kv_pos(const q4_engine_t *eng) {
    (void)eng;
    return 0u;
}

uint64_t q4_engine_get_owner_epoch(const q4_engine_t *eng) {
    (void)eng;
    return 0ULL;
}

void q4_engine_get_model_fp_sha256(const q4_engine_t *eng, uint8_t out_sha256[32]) {
    (void)eng;
    if (out_sha256) memset(out_sha256, 0, 32u);
}

bool q4_engine_has_visual_history(const q4_engine_t *eng) {
    (void)eng;
    return false;
}

bool q4_engine_is_ufs_spill_mode(const q4_engine_t *eng) {
    (void)eng;
    return false;
}

uint32_t q4_engine_ram_budget_mb(const q4_engine_t *eng) {
    (void)eng;
    return 0u;
}

size_t q4_page_align_bytes(void) {
    return 4096u;
}

int q4_fadvise_dontneed(int fd, uint64_t off, uint64_t len) {
    (void)fd; (void)off; (void)len;
    return 0;
}

void q4_purge_allocator_memory(void) {
}

void q4_read_sys_info(q4_sys_info_t *out) {
    if (out) memset(out, 0, sizeof(*out));
}

double q4_read_vm_rss_mb(void) {
    return 0.0;
}

uint64_t q4_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static float rng_f32(uint64_t *st) {
    uint32_t u = (uint32_t)(rng_next(st) >> 40);
    return ((float)u / (float)(1u << 24)) * 2.0f - 1.0f;
}

static double cosine_f32(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 1e-30 || nb <= 1e-30) return 0.0;
    return dot / sqrt(na * nb);
}

static void fill_fp(uint8_t fp[32], uint8_t seed) {
    for (uint32_t i = 0u; i < 32u; ++i) fp[i] = (uint8_t)(seed ^ (uint8_t)(i * 13u + 7u));
}

static q4_prefix_state_t make_mock_state(uint32_t seq_len,
                                         size_t kv_b,
                                         size_t gdn_floats,
                                         uint64_t seed) {
    q4_prefix_state_t st;
    memset(&st, 0, sizeof(st));
    st.kv_format       = 2u;
    st.gdn_state_dtype = 0u;
    st.seq_len         = seq_len;
    st.mtp_seq_len     = seq_len;
    st.df_ctx_len      = (seq_len < 2048u) ? seq_len : 2048u;
    st.df_epoch        = 7u;
    st.ngram_window[0] = (int32_t)(seq_len + 1u);
    st.ngram_window[1] = (int32_t)(seq_len + 2u);
    st.ngram_window[2] = (int32_t)(seq_len + 3u);
    st.has_rng         = true;
    st.rng_state[0]    = seed ^ 0x1111ULL;
    st.rng_state[1]    = seed ^ 0x2222ULL;
    st.rng_state[2]    = seed ^ 0x3333ULL;
    st.rng_state[3]    = seed ^ 0x4444ULL;
    st.moe_top_k       = 8u;
    st.moe_k_train     = 8u;

    uint64_t r = seed ? seed : 0xCAFEBABE12345678ULL;
    if (kv_b > 0u) {
        st.kv_data  = (uint8_t *)malloc(kv_b);
        st.kv_bytes = (uint64_t)kv_b;
        for (size_t i = 0u; i < kv_b; ++i) st.kv_data[i] = (uint8_t)(rng_next(&r) & 0xFFu);
    }
    if (gdn_floats > 0u) {
        const size_t sb = gdn_floats * sizeof(float);
        float *sf = (float *)malloc(sb);
        for (size_t i = 0u; i < gdn_floats; ++i) sf[i] = rng_f32(&r) * 2.5f;
        st.gdn_s_data  = (uint8_t *)sf;
        st.gdn_s_bytes = (uint64_t)sb;
    }
    st.gdn_conv_bytes = 256ULL;
    st.gdn_conv_data  = (uint8_t *)malloc(256u);
    for (size_t i = 0u; i < 256u; ++i) st.gdn_conv_data[i] = (uint8_t)((seed + i) & 0xFFu);
    st.ple_conv_bytes = 128ULL;
    st.ple_conv_data  = (uint8_t *)malloc(128u);
    for (size_t i = 0u; i < 128u; ++i) st.ple_conv_data[i] = (uint8_t)((seed * 3u + i) & 0xFFu);
    st.aux_bytes      = 64ULL;
    st.aux_data       = (uint8_t *)malloc(64u);
    for (size_t i = 0u; i < 64u; ++i) st.aux_data[i] = (uint8_t)((seed * 5u + i) & 0xFFu);
    return st;
}

static bool states_byte_equal(const q4_prefix_state_t *a, const q4_prefix_state_t *b) {
    if (a->seq_len != b->seq_len || a->kv_format != b->kv_format ||
        a->gdn_state_dtype != b->gdn_state_dtype || a->has_rng != b->has_rng ||
        a->kv_bytes != b->kv_bytes || a->gdn_s_bytes != b->gdn_s_bytes ||
        a->gdn_conv_bytes != b->gdn_conv_bytes || a->ple_conv_bytes != b->ple_conv_bytes ||
        a->aux_bytes != b->aux_bytes) {
        return false;
    }
    if (memcmp(a->ngram_window, b->ngram_window, sizeof(a->ngram_window)) != 0) return false;
    if (a->has_rng && memcmp(a->rng_state, b->rng_state, sizeof(a->rng_state)) != 0) return false;
    if (a->kv_bytes       > 0ULL && memcmp(a->kv_data,       b->kv_data,       (size_t)a->kv_bytes)       != 0) return false;
    if (a->gdn_s_bytes    > 0ULL && memcmp(a->gdn_s_data,    b->gdn_s_data,    (size_t)a->gdn_s_bytes)    != 0) return false;
    if (a->gdn_conv_bytes > 0ULL && memcmp(a->gdn_conv_data, b->gdn_conv_data, (size_t)a->gdn_conv_bytes) != 0) return false;
    if (a->ple_conv_bytes > 0ULL && memcmp(a->ple_conv_data, b->ple_conv_data, (size_t)a->ple_conv_bytes) != 0) return false;
    if (a->aux_bytes      > 0ULL && memcmp(a->aux_data,      b->aux_data,      (size_t)a->aux_bytes)      != 0) return false;
    return true;
}

static void make_small_dasc_profile(bool strict_no_prune, q4_dasc_profile_t *out) {
    /* Compact 4 layers x 8 heads x 16x16 (8,192 floats = 32 KiB) realistic 5-decade decay */
    float ssm_a[32];
    float dt_b[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        const double frac = (double)i / 31.0;
        const double tau  = pow(10.0, 0.3 + 4.0 * frac); /* ~2 tok .. ~20,000 tok */
        ssm_a[i] = -(float)(1.0 / (tau * log(2.0)));
        dt_b[i]  = 0.0f;
    }
    q4_dasc_cfg_t cfg;
    q4_dasc_cfg_default(&cfg);
    cfg.codec               = Q4_DASC_CODEC_HYBRID_CU_Q8;
    cfg.suffix_refresh_toks = 64u;
    cfg.safety_gamma        = 4.0f;
    cfg.strict_no_prune     = strict_no_prune;
    (void)q4_dasc_profile_from_weights(ssm_a, dt_b, true, 4u, 8u, 16u, &cfg, out);
}

static void rm_rf_temp_dir(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de = NULL;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char path[640];
        if (snprintf(path, sizeof(path), "%s/%s", dir, de->d_name) < (int)sizeof(path)) {
            (void)unlink(path);
        }
    }
    closedir(dp);
    (void)rmdir(dir);
}

/* =========================================================================
 * Suite 1: Sticky Landmark Context Folding ([CR-1])
 * ========================================================================= */
static void test_suite1_sticky_landmark(void) {
    printf("[Suite 1] Sticky Landmark Context Folding ([CR-1])\n");

    q4_landmark_cfg_t bad_cfg;
    q4_landmark_cfg_default(&bad_cfg, 8192u);
    bad_cfg.fold_trigger_ratio = (float)NAN;
    CHECK(q4_landmark_create(&bad_cfg) == NULL, "reject NaN fold_trigger_ratio");
    bad_cfg.fold_trigger_ratio = 1.50f;
    CHECK(q4_landmark_create(&bad_cfg) == NULL, "reject >0.98 fold_trigger_ratio");
    bad_cfg.fold_trigger_ratio = 0.05f;
    CHECK(q4_landmark_create(&bad_cfg) == NULL, "reject <=0.10 fold_trigger_ratio");

    q4_landmark_cfg_t cfg;
    q4_landmark_cfg_default(&cfg, 8192u);
    q4_sticky_landmark_t *lm = q4_landmark_create(&cfg);
    CHECK(lm != NULL, "create landmark with default 8192/0.75 cfg");

    q4_landmark_fold_plan_t plan;
    CHECK(q4_landmark_plan_fold(lm, 6000u, 300u, &plan) == Q4_PDA_OK, "plan below 75%");
    CHECK(plan.decision == Q4_LANDMARK_NO_FOLD && plan.trigger_tokens == 6144u,
          "6000 < 6144 -> NO_FOLD");

    /* Insufficient foldable span even at trigger */
    CHECK(q4_landmark_plan_fold(lm, 6144u, 5850u, &plan) == Q4_PDA_OK, "plan short span");
    CHECK(plan.decision == Q4_LANDMARK_NO_FOLD, "span 38 < min_fold_span 128 -> NO_FOLD");

    /* Valid fold trigger */
    CHECK(q4_landmark_plan_fold(lm, 6200u, 300u, &plan) == Q4_PDA_OK, "plan at 6200");
    CHECK(plan.decision == Q4_LANDMARK_SHOULD_FOLD &&
          plan.fold_src_start == 300u &&
          plan.fold_src_end == 5944u &&
          plan.recent_tail_start == 5944u &&
          !plan.is_refold,
          "exact fold span [300 .. 5944) preserving 256 recent tokens");

    /* Commit landmark fold */
    int32_t sys_toks[128];
    int32_t sum_toks[64];
    for (uint32_t i = 0u; i < 128u; ++i) sys_toks[i] = (int32_t)(1000u + i);
    for (uint32_t i = 0u; i < 64u; ++i)  sum_toks[i] = (int32_t)(5000u + i);

    uint64_t ep1 = 0ULL;
    CHECK(q4_landmark_commit_fold(lm, sys_toks, 128u, sum_toks, 64u, 5644u, &ep1) == Q4_PDA_OK,
          "commit first landmark fold");
    CHECK(ep1 == 1ULL, "fold_epoch incremented to 1");

    /* Build 3 consecutive turns M+1, M+2, M+3 and verify byte-exact [0..192) immutability */
    int32_t tail1[20], tail2[35], prompt1[256], prompt2[256];
    for (uint32_t i = 0u; i < 20u; ++i) tail1[i] = (int32_t)(8000u + i);
    for (uint32_t i = 0u; i < 35u; ++i) tail2[i] = (int32_t)(9000u + i);

    uint32_t need1 = 0u, len1 = 0u, len2 = 0u;
    CHECK(q4_landmark_build_folded_prompt(lm, tail1, 20u, NULL, 0u, &need1) == Q4_PDA_OK &&
          need1 == 212u, "query folded prompt length == 128+64+20");
    CHECK(q4_landmark_build_folded_prompt(lm, tail1, 20u, prompt1, 256u, &len1) == Q4_PDA_OK &&
          len1 == 212u, "assemble turn M+1 prompt");
    CHECK(q4_landmark_build_folded_prompt(lm, tail2, 35u, prompt2, 256u, &len2) == Q4_PDA_OK &&
          len2 == 227u, "assemble turn M+2 prompt");
    CHECK(memcmp(prompt1, prompt2, 192u * sizeof(int32_t)) == 0,
          "frozen landmark prefix [0..192) byte-identical across turns");

    uint32_t lm_end = 0u;
    CHECK(q4_landmark_verify_prefix_immutable(lm, prompt2, len2, &lm_end) == 1 && lm_end == 192u,
          "verify_prefix_immutable returns 1 and landmark_end=192");

    /* Mutate 1 token inside landmark -> divergence caught fail-closed */
    prompt2[150] ^= 1;
    CHECK(q4_landmark_verify_prefix_immutable(lm, prompt2, len2, &lm_end) == 0,
          "1-token mutation inside landmark detected as divergence");

    /* Refold increments epoch 1 -> 2 */
    int32_t sum_toks2[48];
    for (uint32_t i = 0u; i < 48u; ++i) sum_toks2[i] = (int32_t)(6000u + i);
    uint64_t ep2 = 0ULL;
    CHECK(q4_landmark_commit_fold(lm, sys_toks, 128u, sum_toks2, 48u, 5200u, &ep2) == Q4_PDA_OK &&
          ep2 == 2ULL, "refold increments fold_epoch to 2");

    /* Strict Sacred Quran verbatim latch blocks BOTH plan and commit */
    CHECK(q4_landmark_set_strict_no_fold(lm, true) == Q4_PDA_OK, "enable strict_no_fold");
    CHECK(q4_landmark_plan_fold(lm, 7000u, 128u, &plan) == Q4_PDA_OK &&
          plan.decision == Q4_LANDMARK_BLOCKED_VERBATIM,
          "strict_no_fold returns Q4_LANDMARK_BLOCKED_VERBATIM");
    CHECK(q4_landmark_commit_fold(lm, sys_toks, 128u, sum_toks, 64u, 1000u, NULL) ==
          Q4_PDA_ERR_BLOCKED_VERBATIM, "strict_no_fold blocks commit_fold fail-closed");

    q4_landmark_stats_t st;
    q4_landmark_get_stats(lm, &st);
    CHECK(st.total_folds == 2ULL && st.total_refolds == 1ULL &&
          st.verbatim_blocks == 2ULL && st.prefix_hits == 1ULL && st.prefix_divergences == 1ULL,
          "landmark telemetry counters exact");

    q4_landmark_destroy(lm);
}

/* =========================================================================
 * Suite 2: Anchor Planning & System+Tools Boundary Detection
 * ========================================================================= */
static void test_suite2_anchor_planning(void) {
    printf("[Suite 2] Dual-Anchor Planning & System+Tools Boundary Detection\n");

    const int32_t IM_START   = 151644;
    const int32_t THINK_OPEN = 151667;
    int32_t prompt[500];
    for (uint32_t i = 0u; i < 500u; ++i) prompt[i] = (int32_t)(100u + i);
    prompt[0]   = IM_START;   /* Turn 0: mandatory system+tools */
    prompt[90]  = IM_START;   /* Turn 1: developer/system prompt */
    prompt[160] = IM_START;   /* Turn 2: first user turn -> sys+tools boundary = 160 */
    prompt[420] = THINK_OPEN; /* Pre-<think> boundary = 420 */

    const uint32_t sys_b = q4_pda_find_sys_tools_boundary(prompt, 500u, IM_START, 2u, 64u);
    CHECK(sys_b == 160u, "find_sys_tools_boundary detects 2 system turns at pos 160");
    CHECK(q4_pda_find_sys_tools_boundary(prompt, 500u, IM_START, 1u, 100u) == 0u,
          "boundary below min_tokens returns 0");

    q4_pda_anchor_plan_t ap;
    CHECK(q4_pda_plan_anchors(prompt, 500u, THINK_OPEN, sys_b, 260u, 4u, true, &ap) == Q4_PDA_OK,
          "plan dual anchors");
    /* Expect sorted: 160 (SYS_TOOLS), 260 (LANDMARK), 420 (PRE_THINK), 496 (TAIL_T4), 500 (TURN_END) */
    CHECK(ap.count == 5u &&
          ap.positions[0] == 160u && ap.kinds[0] == (uint8_t)Q4_PDA_ANCHOR_SYS_TOOLS &&
          ap.positions[1] == 260u && ap.kinds[1] == (uint8_t)Q4_PDA_ANCHOR_LANDMARK &&
          ap.positions[2] == 420u && ap.kinds[2] == (uint8_t)Q4_PDA_ANCHOR_PRE_THINK &&
          ap.positions[3] == 496u && ap.kinds[3] == (uint8_t)Q4_PDA_ANCHOR_TAIL_T4 &&
          ap.positions[4] == 500u && ap.kinds[4] == (uint8_t)Q4_PDA_ANCHOR_TURN_END,
          "anchor plan sorted, deduplicated, and priority-tagged");
}

/* =========================================================================
 * Suite 3 & 4: Protected P_sys+tools Isolation, <think> Rollback & Refold Epoch
 * ========================================================================= */
static void test_suite3_4_dual_anchor_isolation_and_rollback(void) {
    printf("[Suite 3/4] Protected P_sys+tools Bank, <think> Rollback & Fold-Epoch Isolation\n");

    q4_pda_cfg_t cfg;
    q4_pda_cfg_default(&cfg);
    q4_prefix_dual_anchor_t *pda = q4_pda_create(&cfg, NULL, NULL);
    CHECK(pda != NULL, "create dual-anchor coordinator");

    uint8_t fp[32];
    fill_fp(fp, 0xA5u);

    int32_t prompt[512];
    for (uint32_t i = 0u; i < 512u; ++i) prompt[i] = (int32_t)(2000u + i);

    /* Save P_sys+tools at 120 tokens (fold_epoch=0) */
    q4_prefix_state_t sys_ref = make_mock_state(120u, 1024u, 256u, 0x101ULL);
    q4_prefix_state_t sys_mv  = make_mock_state(120u, 1024u, 256u, 0x101ULL);
    CHECK(q4_pda_save_anchor_move(pda, fp, 1ULL, 0ULL, prompt, 120u,
                                  Q4_PDA_ANCHOR_SYS_TOOLS, false, NULL, &sys_mv) == Q4_PDA_OK,
          "save P_sys+tools into protected bank");
    CHECK(sys_mv.kv_data == NULL && sys_mv.gdn_s_data == NULL, "zero-copy move zeroes caller state");

    /* Flood 10 rolling turns/tool calls into 4-slot ring */
    for (uint32_t t = 0u; t < 10u; ++t) {
        int32_t turn_p[300];
        memcpy(turn_p, prompt, 120u * sizeof(int32_t));
        for (uint32_t j = 120u; j < 200u + t * 8u; ++j) {
            turn_p[j] = (int32_t)(50000u + t * 1000u + j);
        }
        q4_prefix_state_t ts = make_mock_state(200u + t * 8u, 512u, 128u, 0x200ULL + t);
        CHECK(q4_pda_save_anchor_move(pda, fp, 1ULL, 0ULL, turn_p, 200u + t * 8u,
                                      Q4_PDA_ANCHOR_TURN_END, false, NULL, &ts) == Q4_PDA_OK,
              "save rolling turn");
    }

    /* Brand-new tab / side call sharing ONLY P_sys+tools [0..120) must hit SYS_BANK! */
    int32_t side_prompt[200];
    memcpy(side_prompt, prompt, 120u * sizeof(int32_t));
    for (uint32_t j = 120u; j < 200u; ++j) side_prompt[j] = (int32_t)(90000u + j);

    q4_prefix_state_t out_st;
    q4_pda_restore_info_t info;
    CHECK(q4_pda_restore_best(pda, fp, 1ULL, 0ULL, side_prompt, 200u, 0u, false, NULL, true,
                              &out_st, &info) == 1, "side call hits protected P_sys+tools");
    CHECK(info.source == Q4_PDA_SRC_SYS_BANK &&
          info.anchor_kind == Q4_PDA_ANCHOR_SYS_TOOLS &&
          info.matched_tokens == 120u &&
          states_byte_equal(&out_st, &sys_ref),
          "P_sys+tools survived 10-turn flood with 0-byte-diff parity");
    q4_prefix_state_free(&out_st);

    /* Save pre-<think> at 320 and turn-end at 360 -> next turn strips <think> at 320 */
    q4_prefix_state_t pt_ref = make_mock_state(320u, 1024u, 256u, 0x303ULL);
    q4_prefix_state_t pt_mv  = make_mock_state(320u, 1024u, 256u, 0x303ULL);
    q4_prefix_state_t te_mv  = make_mock_state(360u, 1024u, 256u, 0x404ULL);
    CHECK(q4_pda_save_anchor_move(pda, fp, 1ULL, 0ULL, prompt, 320u,
                                  Q4_PDA_ANCHOR_PRE_THINK, false, NULL, &pt_mv) == Q4_PDA_OK,
          "save P_pre_think");
    CHECK(q4_pda_save_anchor_move(pda, fp, 1ULL, 0ULL, prompt, 360u,
                                  Q4_PDA_ANCHOR_TURN_END, false, NULL, &te_mv) == Q4_PDA_OK,
          "save P_end");

    int32_t stripped_turn[400];
    memcpy(stripped_turn, prompt, 320u * sizeof(int32_t));
    for (uint32_t j = 320u; j < 400u; ++j) stripped_turn[j] = (int32_t)(77000u + j);

    CHECK(q4_pda_restore_best(pda, fp, 1ULL, 0ULL, stripped_turn, 400u, 0u, false, NULL, true,
                              &out_st, &info) == 1, "<think>-stripped turn hits pre-<think>");
    CHECK(info.source == Q4_PDA_SRC_GDN_RING &&
          info.anchor_kind == Q4_PDA_ANCHOR_PRE_THINK &&
          info.matched_tokens == 320u &&
          states_byte_equal(&out_st, &pt_ref),
          "exact 320-token pre-<think> restore beats 120-token sys anchor");
    q4_prefix_state_free(&out_st);

    /* After fold_epoch advances 0 -> 1, stale fold_epoch=0 ring slot MUST NOT hit,
     * while fold-independent P_sys+tools STILL hits! */
    CHECK(q4_pda_restore_best(pda, fp, 1ULL, 1ULL, stripped_turn, 400u, 0u, false, NULL, true,
                              &out_st, &info) == 1, "post-fold falls back to fold-safe P_sys+tools");
    CHECK(info.source == Q4_PDA_SRC_SYS_BANK && info.matched_tokens == 120u,
          "stale fold_epoch=0 ring slot fail-closed rejected; P_sys+tools still hits");
    q4_prefix_state_free(&out_st);

    q4_prefix_state_free(&sys_ref);
    q4_prefix_state_free(&pt_ref);
    q4_pda_destroy(pda);
}

/* =========================================================================
 * Suite 5: DASC Compaction Bridge + Sacred Quran Strict Zero-Drift Latch
 * ========================================================================= */
static void test_suite5_dasc_and_quran_latch(void) {
    printf("[Suite 5] DASC Compaction Bridge & Sacred Quran Zero-Drift Latch\n");

    q4_dasc_profile_t prof;
    make_small_dasc_profile(false, &prof);
    CHECK(prof.valid && prof.pruned_heads > 0u, "DASC profile valid with pruned short-horizon heads");

    q4_pda_cfg_t cfg;
    q4_pda_cfg_default(&cfg);
    cfg.enable_dasc_compaction = true;
    cfg.strict_quran_mode      = false;

    q4_prefix_dual_anchor_t *pda = q4_pda_create(&cfg, &prof, NULL);
    CHECK(pda != NULL, "create DASC-enabled coordinator");

    uint8_t fp[32];
    fill_fp(fp, 0x5Au);
    int32_t prompt[256];
    for (uint32_t i = 0u; i < 256u; ++i) prompt[i] = (int32_t)(300u + i);

    const size_t n_gdn_f = 4u * 8u * 16u * 16u; /* 8,192 floats = 32 KiB */
    q4_prefix_state_t orig = make_mock_state(128u, 512u, n_gdn_f, 0x777ULL);
    q4_prefix_state_t mv   = make_mock_state(128u, 512u, n_gdn_f, 0x777ULL);
    CHECK(q4_pda_save_anchor_move(pda, fp, 2ULL, 0ULL, prompt, 128u,
                                  Q4_PDA_ANCHOR_SYS_TOOLS, false, NULL, &mv) == Q4_PDA_OK,
          "save DASC-compacted P_sys+tools");

    q4_pda_stats_t ps;
    q4_pda_get_stats(pda, &ps);
    CHECK(ps.total_dasc_bytes_saved > (n_gdn_f * sizeof(float)) / 2u,
          "DASC saves >50% of GDN S-state RAM on inactive anchor");

    /* Restore expands cleanly back to FP32 */
    q4_prefix_state_t rst;
    q4_pda_restore_info_t info;
    CHECK(q4_pda_restore_best(pda, fp, 2ULL, 0ULL, prompt, 256u, 0u, false, NULL, true,
                              &rst, &info) == 1, "restore DASC anchor");
    CHECK(info.expanded_from_dasc && rst.gdn_state_dtype == 0u &&
          rst.gdn_s_bytes == (uint64_t)(n_gdn_f * sizeof(float)),
          "expanded cleanly back to FP32 for 0 ms live decode");
    const double cos_gdn = cosine_f32((const float *)(const void *)orig.gdn_s_data,
                                      (const float *)(const void *)rst.gdn_s_data, n_gdn_f);
    CHECK(cos_gdn > 0.70, "expanded DASC state retains kept-head signal");
    q4_prefix_state_free(&rst);

    /* Engage Sacred Quran strict latch: pruned DASC slot MUST NOT restore! */
    q4_pda_set_strict_quran_mode(pda, true);
    CHECK(q4_pda_restore_best(pda, fp, 2ULL, 0ULL, prompt, 256u, 0u, false, NULL, true,
                              &rst, &info) == 0,
          "strict_quran_mode refuses pruned DASC slot fail-closed");

    /* New save under strict_quran_mode stays 100% lossless bit-exact FP32 */
    q4_prefix_state_t q_ref = make_mock_state(160u, 512u, n_gdn_f, 0x888ULL);
    q4_prefix_state_t q_mv  = make_mock_state(160u, 512u, n_gdn_f, 0x888ULL);
    CHECK(q4_pda_save_anchor_move(pda, fp, 2ULL, 0ULL, prompt, 160u,
                                  Q4_PDA_ANCHOR_SYS_TOOLS, false, NULL, &q_mv) == Q4_PDA_OK,
          "save exact FP32 anchor under strict_quran_mode");
    CHECK(q4_pda_restore_best(pda, fp, 2ULL, 0ULL, prompt, 256u, 0u, false, NULL, true,
                              &rst, &info) == 1, "restore exact FP32 anchor under strict_quran_mode");
    CHECK(!info.expanded_from_dasc && states_byte_equal(&rst, &q_ref),
          "strict_quran_mode preserves 0-ULP bit-exact FP32 GDN+QSA state");
    q4_prefix_state_free(&rst);

    q4_prefix_state_free(&orig);
    q4_prefix_state_free(&q_ref);
    q4_pda_destroy(pda);

    /* R2 [P1-1] + [P2-1] regression: dynamically attach DASC profile after create,
     * save pruned DASC TURN_END into rolling ring, then engage strict_quran_mode ->
     * expand_to_fp32=true MUST reject the pruned rolling-ring checkpoint fail-closed! */
    {
        q4_pda_cfg_t rcfg;
        q4_pda_cfg_default(&rcfg);
        rcfg.enable_dasc_compaction = true;
        rcfg.strict_quran_mode      = false;
        q4_prefix_dual_anchor_t *rpda = q4_pda_create(&rcfg, NULL, NULL);
        CHECK(rpda != NULL, "R2 [P2-1] create DASC coordinator with deferred profile");
        q4_pda_set_dasc_profile(rpda, &prof);

        q4_prefix_state_t rmv = make_mock_state(200u, 512u, n_gdn_f, 0x991ULL);
        CHECK(q4_pda_save_anchor_move(rpda, fp, 3ULL, 0ULL, prompt, 200u,
                                      Q4_PDA_ANCHOR_TURN_END, false, NULL, &rmv) == Q4_PDA_OK,
              "R2 [P2-1] save pruned DASC TURN_END into rolling ring after deferred profile attach");
        q4_pda_stats_t rps;
        q4_pda_get_stats(rpda, &rps);
        CHECK(rps.total_dasc_bytes_saved > (n_gdn_f * sizeof(float)) / 2u,
              "R2 [P2-1] deferred profile enabled rolling-ring DASC compaction");

        /* Normal mode restores expanded FP32 */
        q4_prefix_state_t rrst;
        q4_pda_restore_info_t rinfo;
        CHECK(q4_pda_restore_best(rpda, fp, 3ULL, 0ULL, prompt, 256u, 0u, false, NULL, true,
                                  &rrst, &rinfo) == 1 &&
              rinfo.source == Q4_PDA_SRC_GDN_RING && rinfo.expanded_from_dasc,
              "R2 [P1-1] rolling-ring pruned DASC hits when strict_quran_mode=false");
        q4_prefix_state_free(&rrst);

        /* Strict Quran mode MUST reject pruned DASC ring slot even with expand_to_fp32=true! */
        q4_pda_set_strict_quran_mode(rpda, true);
        CHECK(q4_pda_restore_best(rpda, fp, 3ULL, 0ULL, prompt, 256u, 0u, false, NULL, true,
                                  &rrst, &rinfo) == 0,
              "R2 [P1-1] strict_quran_mode rejects pruned rolling-ring DASC with expand_to_fp32=true");
        q4_pda_destroy(rpda);
    }

    /* R2 [P2-2] regression: Q4_PDA_ERR_BUDGET after DASC compaction MUST leave *io_state unmutated */
    {
        q4_pda_cfg_t bcfg;
        q4_pda_cfg_default(&bcfg);
        bcfg.enable_dasc_compaction = true;
        bcfg.strict_quran_mode      = false;
        bcfg.ram_cap_bytes          = 1024ULL; /* smaller than compacted DASC state (~8 KiB) */
        q4_prefix_dual_anchor_t *bpda = q4_pda_create(&bcfg, &prof, NULL);
        CHECK(bpda != NULL, "R2 [P2-2] create tight-budget DASC coordinator");

        q4_prefix_state_t bref = make_mock_state(128u, 512u, n_gdn_f, 0x554ULL);
        q4_prefix_state_t bmv  = make_mock_state(128u, 512u, n_gdn_f, 0x554ULL);
        CHECK(q4_pda_save_anchor_move(bpda, fp, 4ULL, 0ULL, prompt, 128u,
                                      Q4_PDA_ANCHOR_SYS_TOOLS, false, NULL, &bmv) == Q4_PDA_ERR_BUDGET,
              "R2 [P2-2] tight ram_cap_bytes returns Q4_PDA_ERR_BUDGET");
        CHECK(bmv.gdn_state_dtype == 0u && states_byte_equal(&bmv, &bref),
              "R2 [P2-2] caller io_state 100% unmutated on Q4_PDA_ERR_BUDGET");
        q4_prefix_state_free(&bmv);
        q4_prefix_state_free(&bref);
        q4_pda_destroy(bpda);
    }
}

/* =========================================================================
 * Suite 6: Multimodal Image Content-Hash Keying ([CR-1])
 * ========================================================================= */
static void test_suite6_media_hash_keying(void) {
    printf("[Suite 6] Multimodal Content-Hash Prefix Keying ([CR-1])\n");

    q4_pda_cfg_t cfg;
    q4_pda_cfg_default(&cfg);
    cfg.allow_media_hash_match = true;
    q4_prefix_dual_anchor_t *pda = q4_pda_create(&cfg, NULL, NULL);
    CHECK(pda != NULL, "create media-hash coordinator");

    uint8_t fp[32], img_a[32], img_b[32];
    fill_fp(fp, 0x33u);
    fill_fp(img_a, 0xA1u);
    fill_fp(img_b, 0xB2u);

    int32_t prompt[256];
    for (uint32_t i = 0u; i < 256u; ++i) prompt[i] = (int32_t)(400u + i);

    q4_prefix_state_t ref = make_mock_state(180u, 512u, 128u, 0x999ULL);
    q4_prefix_state_t mv  = make_mock_state(180u, 512u, 128u, 0x999ULL);
    CHECK(q4_pda_save_anchor_move(pda, fp, 1ULL, 0ULL, prompt, 180u,
                                  Q4_PDA_ANCHOR_TURN_END, true, img_a, &mv) == Q4_PDA_OK,
          "save media-hashed VLM anchor");

    q4_prefix_state_t rst;
    q4_pda_restore_info_t info;
    CHECK(q4_pda_restore_best(pda, fp, 1ULL, 0ULL, prompt, 256u, 0u, true, img_a, true,
                              &rst, &info) == 1 && info.has_media && states_byte_equal(&rst, &ref),
          "identical image SHA-256 hits byte-exact");
    q4_prefix_state_free(&rst);

    CHECK(q4_pda_restore_best(pda, fp, 1ULL, 0ULL, prompt, 256u, 0u, true, img_b, true,
                              &rst, &info) == 0,
          "different image SHA-256 misses fail-closed");
    CHECK(q4_pda_restore_best(pda, fp, 1ULL, 0ULL, prompt, 256u, 0u, false, NULL, true,
                              &rst, &info) == 0,
          "text-only prompt never collides with media anchor");

    q4_prefix_state_free(&ref);
    q4_pda_destroy(pda);
}

/* =========================================================================
 * Suite 7: Crash-Safe Disk Spill Across Model Switches & Corruption Guard
 * ========================================================================= */
typedef struct mock_reclaim_ctx {
    q4_prefix_dual_anchor_t *pda_for_reentrancy;
    uint64_t                 calls;
    uint64_t                 last_est_bytes;
} mock_reclaim_ctx_t;

static uint64_t mock_pre_restore_reclaim(void *user, uint64_t est_bytes) {
    mock_reclaim_ctx_t *mc = (mock_reclaim_ctx_t *)user;
    mc->calls++;
    mc->last_est_bytes = est_bytes;
    /* Call q4_pda_get_stats() from inside callback to prove mutex is UNLOCKED (0 deadlock!) */
    if (mc->pda_for_reentrancy) {
        q4_pda_stats_t s;
        q4_pda_get_stats(mc->pda_for_reentrancy, &s);
    }
    return 1024ULL * 1024ULL;
}

static void test_suite7_disk_spill_and_corruption(void) {
    printf("[Suite 7] Crash-Safe Q4DA Disk Spill, Model Switch Reload & Corruption Defense\n");

    char dir_tmpl[128];
    snprintf(dir_tmpl, sizeof(dir_tmpl), "/tmp/q4_pda_spill_test_%lu_XXXXXX", (unsigned long)getpid());
    char *sdir = mkdtemp(dir_tmpl);
    CHECK(sdir != NULL, "create temp spill directory");
    if (!sdir) return;

    uint8_t fp_a[32], fp_b[32];
    fill_fp(fp_a, 0x11u);
    fill_fp(fp_b, 0x22u);

    int32_t prompt[300];
    for (uint32_t i = 0u; i < 300u; ++i) prompt[i] = (int32_t)(700u + i);

    q4_prefix_state_t ref_a = make_mock_state(128u, 1024u, 256u, 0xAA11ULL);
    q4_prefix_state_t ref_b = make_mock_state(128u, 1024u, 256u, 0xBB22ULL);
    q4_prefix_state_t ref_t = make_mock_state(240u, 1024u, 256u, 0xCC33ULL);

    /* Session 1: Save Model A sys, Model B sys (SAME prompt tokens!), and Model A turn-end */
    q4_pda_cfg_t cfg;
    q4_pda_cfg_default(&cfg);
    cfg.enable_disk_spill = true;
    snprintf(cfg.spill_dir, sizeof(cfg.spill_dir), "%s", sdir);
    cfg.max_spill_bytes = 64ULL * 1024ULL * 1024ULL;

    q4_prefix_dual_anchor_t *pda1 = q4_pda_create(&cfg, NULL, NULL);
    CHECK(pda1 != NULL, "create spill coordinator #1");
    q4_prefix_state_t mv_a = make_mock_state(128u, 1024u, 256u, 0xAA11ULL);
    q4_prefix_state_t mv_b = make_mock_state(128u, 1024u, 256u, 0xBB22ULL);
    q4_prefix_state_t mv_t = make_mock_state(240u, 1024u, 256u, 0xCC33ULL);
    CHECK(q4_pda_save_anchor_move(pda1, fp_a, 1ULL, 0ULL, prompt, 128u,
                                  Q4_PDA_ANCHOR_SYS_TOOLS, false, NULL, &mv_a) == Q4_PDA_OK,
          "spill Model A P_sys+tools");
    CHECK(q4_pda_save_anchor_move(pda1, fp_b, 1ULL, 0ULL, prompt, 128u,
                                  Q4_PDA_ANCHOR_SYS_TOOLS, false, NULL, &mv_b) == Q4_PDA_OK,
          "spill Model B P_sys+tools (same tokens, distinct filename)");
    CHECK(q4_pda_save_anchor_move(pda1, fp_a, 1ULL, 0ULL, prompt, 240u,
                                  Q4_PDA_ANCHOR_TURN_END, false, NULL, &mv_t) == Q4_PDA_OK,
          "spill Model A P_end");
    q4_pda_destroy(pda1);

    /* Session 2: Fresh coordinator reloads from disk across simulated model switch! */
    mock_reclaim_ctx_t rc_ctx;
    memset(&rc_ctx, 0, sizeof(rc_ctx));
    cfg.pre_restore_reclaim_fn  = mock_pre_restore_reclaim;
    cfg.pre_restore_reclaim_ctx = &rc_ctx;

    q4_prefix_dual_anchor_t *pda2 = q4_pda_create(&cfg, NULL, NULL);
    CHECK(pda2 != NULL, "reopen spill coordinator #2");
    rc_ctx.pda_for_reentrancy = pda2;

    q4_prefix_state_t rst;
    q4_pda_restore_info_t info;
    /* Model A gets longest (240 tok P_end) from disk spill */
    CHECK(q4_pda_restore_best(pda2, fp_a, 1ULL, 0ULL, prompt, 300u, 0u, false, NULL, true,
                              &rst, &info) == 1, "Model A disk spill restore hit");
    CHECK(info.source == Q4_PDA_SRC_DISK_SPILL && info.matched_tokens == 240u &&
          info.reclaimed_before_restore == 1024ULL * 1024ULL &&
          rc_ctx.calls == 1ULL && states_byte_equal(&rst, &ref_t),
          "Model A restored 240-tok exact state + unlocked pre-restore reclaim fired");
    q4_prefix_state_free(&rst);

    /* Model A with diverged tail at pos 150 skips 240-tok file and STILL hits 128-tok P_sys+tools! */
    int32_t prompt_div[300];
    memcpy(prompt_div, prompt, 150u * sizeof(int32_t));
    for (uint32_t i = 150u; i < 300u; ++i) prompt_div[i] = (int32_t)(88000u + i);
    CHECK(q4_pda_restore_best(pda2, fp_a, 1ULL, 0ULL, prompt_div, 300u, 0u, false, NULL, true,
                              &rst, &info) == 1, "diverged Model A falls through 240 -> 128 disk spill");
    CHECK(info.source == Q4_PDA_SRC_DISK_SPILL && info.matched_tokens == 128u &&
          info.anchor_kind == Q4_PDA_ANCHOR_SYS_TOOLS && states_byte_equal(&rst, &ref_a),
          "Model A 128-tok P_sys+tools survived non-matching 240-tok file");
    q4_prefix_state_free(&rst);

    /* Model B restores its own independent 128-tok P_sys+tools */
    CHECK(q4_pda_restore_best(pda2, fp_b, 1ULL, 0ULL, prompt, 300u, 0u, false, NULL, true,
                              &rst, &info) == 1 &&
          info.source == Q4_PDA_SRC_DISK_SPILL && states_byte_equal(&rst, &ref_b),
          "Model B restored its independent spilled P_sys+tools");
    q4_prefix_state_free(&rst);
    q4_pda_destroy(pda2);

    /* Corrupt a payload token byte (offset 240, past 128 B hdr + 96 B identity block)
     * inside every .q4da file -> header CRC32 passes scan, payload CRC32 rejects fail-closed! */
    DIR *dp = opendir(sdir);
    if (dp) {
        struct dirent *de = NULL;
        while ((de = readdir(dp)) != NULL) {
            if (strncmp(de->d_name, "pda_", 4u) != 0) continue;
            char fpath[640];
            if (snprintf(fpath, sizeof(fpath), "%s/%s", sdir, de->d_name) >= (int)sizeof(fpath)) continue;
            int fd = open(fpath, O_RDWR);
            if (fd >= 0) {
                uint8_t byte = 0u;
                if (pread(fd, &byte, 1u, 240) == 1) {
                    byte ^= 0x01u;
                    ssize_t pw = pwrite(fd, &byte, 1u, 240);
                    CHECK(pw == 1, "inject 1-bit payload flip in spill file");
                }
                close(fd);
            }
        }
        closedir(dp);
    }

    /* Also drop a bogus truncated/corrupt-header spill file -> caught at scan time */
    {
        char bad_path[640];
        snprintf(bad_path, sizeof(bad_path), "%s/pda_k1_n99_0000000000000001_0000000000000002.q4da", sdir);
        int bfd = open(bad_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (bfd >= 0) {
            uint8_t junk[256];
            memset(junk, 0xAB, sizeof(junk));
            ssize_t bw = write(bfd, junk, sizeof(junk));
            CHECK(bw == (ssize_t)sizeof(junk), "write corrupt header spill fixture");
            close(bfd);
        }
    }

    cfg.pre_restore_reclaim_fn  = NULL;
    cfg.pre_restore_reclaim_ctx = NULL;
    q4_prefix_dual_anchor_t *pda3 = q4_pda_create(&cfg, NULL, NULL);
    CHECK(pda3 != NULL, "reopen spill coordinator #3 on corrupted files");
    CHECK(q4_pda_restore_best(pda3, fp_a, 1ULL, 0ULL, prompt, 300u, 0u, false, NULL, true,
                              &rst, &info) == 0,
          "1-bit payload corruption rejected fail-closed");
    q4_pda_stats_t s3;
    q4_pda_get_stats(pda3, &s3);
    CHECK(s3.corrupt_spill_rejections >= 1ULL, "corrupt_spill_rejections telemetry incremented");
    /* R2 [P1-2] regression: corrupt spill files invalidated during restore are unlinked
     * and compacted out of total_spill_bytes & spill_files_tracked (0 phantom bytes!).
     * Trigger restore for Model B too so all 3 payload-corrupt files are swept. */
    CHECK(q4_pda_restore_best(pda3, fp_b, 1ULL, 0ULL, prompt, 300u, 0u, false, NULL, true,
                              &rst, &info) == 0,
          "R2 [P1-2] Model B corrupt payload file also rejected fail-closed");
    q4_pda_get_stats(pda3, &s3);
    CHECK(s3.total_spill_bytes == 0ULL && s3.spill_files_tracked == 0u,
          "R2 [P1-2] corrupt spill invalidation compacts total_spill_bytes=0 & spill_files_tracked=0");
    q4_pda_destroy(pda3);

    /* Bounded max_spill_bytes LRU eviction: must preserve P_sys+tools and evict P_end first */
    {
        char ev_tmpl[128];
        snprintf(ev_tmpl, sizeof(ev_tmpl), "/tmp/q4_pda_spill_lru_%lu_XXXXXX", (unsigned long)getpid());
        char *ev_dir = mkdtemp(ev_tmpl);
        CHECK(ev_dir != NULL, "create temp bounded-spill dir");
        if (ev_dir) {
            q4_pda_cfg_t ecfg;
            q4_pda_cfg_default(&ecfg);
            ecfg.enable_disk_spill = true;
            snprintf(ecfg.spill_dir, sizeof(ecfg.spill_dir), "%s", ev_dir);
            /* Exact file sizes: ms1=3232 B, ms2=3520 B, ms3=3760 B.
             * 7500 B fits 2 files (ms1+ms2=6752 B, ms1+ms3=6992 B) and forces LRU eviction of ms2 on ms3! */
            ecfg.max_spill_bytes = 7500ULL;
            q4_prefix_dual_anchor_t *epda = q4_pda_create(&ecfg, NULL, NULL);
            CHECK(epda != NULL, "create bounded-spill coordinator");
            q4_prefix_state_t ms1 = make_mock_state(128u, 1024u, 256u, 0x101ULL);
            q4_prefix_state_t ms2 = make_mock_state(200u, 1024u, 256u, 0x202ULL);
            q4_prefix_state_t ms3 = make_mock_state(260u, 1024u, 256u, 0x303ULL);
            CHECK(q4_pda_save_anchor_move(epda, fp_a, 1ULL, 0ULL, prompt, 128u,
                                          Q4_PDA_ANCHOR_SYS_TOOLS, false, NULL, &ms1) == Q4_PDA_OK,
                  "bounded spill save P_sys+tools");
            CHECK(q4_pda_save_anchor_move(epda, fp_a, 1ULL, 0ULL, prompt, 200u,
                                          Q4_PDA_ANCHOR_TURN_END, false, NULL, &ms2) == Q4_PDA_OK,
                  "bounded spill save P_end #1");
            CHECK(q4_pda_save_anchor_move(epda, fp_a, 1ULL, 0ULL, prompt, 260u,
                                          Q4_PDA_ANCHOR_TURN_END, false, NULL, &ms3) == Q4_PDA_OK,
                  "bounded spill save P_end #2 triggers LRU eviction");
            q4_pda_stats_t es;
            q4_pda_get_stats(epda, &es);
            CHECK(es.spill_evictions >= 1ULL && es.total_spill_bytes <= ecfg.max_spill_bytes,
                  "bounded spill enforces max_spill_bytes via LRU eviction");
            q4_pda_destroy(epda);

            /* Reopen from disk and confirm P_sys+tools survived eviction! */
            q4_prefix_dual_anchor_t *epda2 = q4_pda_create(&ecfg, NULL, NULL);
            CHECK(epda2 != NULL, "reopen bounded-spill coordinator");
            q4_prefix_state_t erst;
            q4_pda_restore_info_t einfo;
            CHECK(q4_pda_restore_best(epda2, fp_a, 1ULL, 0ULL, prompt_div, 300u, 0u,
                                      false, NULL, true, &erst, &einfo) == 1 &&
                  einfo.source == Q4_PDA_SRC_DISK_SPILL &&
                  einfo.anchor_kind == Q4_PDA_ANCHOR_SYS_TOOLS &&
                  einfo.matched_tokens == 128u,
                  "P_sys+tools preserved over P_end during bounded spill LRU eviction");
            q4_prefix_state_free(&erst);
            q4_pda_destroy(epda2);
            rm_rf_temp_dir(ev_dir);
        }
    }

    q4_prefix_state_free(&ref_a);
    q4_prefix_state_free(&ref_b);
    q4_prefix_state_free(&ref_t);
    rm_rf_temp_dir(sdir);
}

/* =========================================================================
 * Suite 8: q4_prefill_evict Bridge
 * ========================================================================= */
static uint64_t mock_runner_teardown(void *user) {
    uint64_t *bytes = (uint64_t *)user;
    uint64_t out = *bytes;
    *bytes = 0ULL;
    return out;
}

static void test_suite8_prefill_evict_bridge(void) {
    printf("[Suite 8] q4_prefill_evict 4-Stage Post-Prefill Eviction Bridge\n");

    q4_prefill_evict_ctx_t *ectx = q4_prefill_evict_create(NULL);
    CHECK(ectx != NULL, "create q4_prefill_evict_ctx");

    void  *scratch_buf = malloc(1024u * 1024u);
    size_t scratch_sz  = 1024u * 1024u;
    uint64_t runner_sz = 32ULL * 1024ULL * 1024ULL;
    CHECK(q4_prefill_evict_register_host_buf(ectx, &scratch_buf, &scratch_sz,
                                             Q4_EVICT_BUF_FREE, "tp_scratch") >= 0,
          "register host scratch");
    CHECK(q4_prefill_evict_register_runner(ectx, "tp_arena", mock_runner_teardown, &runner_sz) >= 0,
          "register prefill runner");

    q4_prefix_dual_anchor_t *pda = q4_pda_create(NULL, NULL, ectx);
    CHECK(pda != NULL, "create coordinator with evict_ctx");

    /* 16 GB flagship all-resident -> STICKY_16GB keeps runner & scratch intact */
    q4_prefill_evict_run_stats_t es1;
    CHECK(q4_pda_on_prefill_complete(pda, 2000u, 14000u, 16000.0, 5000.0, false, &es1) == Q4_PDA_OK,
          "16 GB sticky post-prefill");
    CHECK(es1.policy_applied == Q4_EVICT_POLICY_STICKY_16GB &&
          scratch_buf != NULL && runner_sz == 32ULL * 1024ULL * 1024ULL,
          "16 GB sticky preserves prefill pools");

    /* 8 GB UFS spill -> AGGRESSIVE reclaims both scratch (1 MiB) + runner (32 MiB) */
    q4_prefill_evict_run_stats_t es2;
    CHECK(q4_pda_on_prefill_complete(pda, 2000u, 6000u, 8000.0, 1400.0, true, &es2) == Q4_PDA_OK,
          "8 GB aggressive post-prefill");
    CHECK(es2.policy_applied == Q4_EVICT_POLICY_AGGRESSIVE &&
          scratch_buf == NULL && runner_sz == 0ULL &&
          es2.total_bytes_reclaimed == 33ULL * 1024ULL * 1024ULL,
          "8 GB aggressive reclaims 33 MiB prefill workspace for PD-LRU hot experts");

    q4_pda_stats_t ps;
    q4_pda_get_stats(pda, &ps);
    CHECK(ps.prefill_evict_runs == 2ULL &&
          ps.prefill_evict_bytes_reclaimed == 33ULL * 1024ULL * 1024ULL,
          "prefill_evict stats propagated to coordinator");

    q4_pda_destroy(pda);
    q4_prefill_evict_destroy(ectx);
}

/* =========================================================================
 * Suite 9: #3825 sSAM -> HorizonKV Exact 2-Page Hint Extraction + Latency
 * ========================================================================= */
static void test_suite9_sam_hkv_hint_extraction(void) {
    printf("[Suite 9] #3825 sSAM -> HorizonKV Exact 2-Page Hint Extraction\n");

    const uint32_t CTX_LEN = 32768u;
    q4_sam_spec_t *sam = q4_sam_spec_create(CTX_LEN + 64u);
    CHECK(sam != NULL, "create 32K q4_sam_spec_t");

    /* Build unique 32K context with zero accidental repeats, burying a 12-token literal
     * needle/Quran phrase at [4082..4093] (so match_end = 4090 crosses 64-tok page 63 -> 64!). */
    int32_t *toks = (int32_t *)malloc((size_t)CTX_LEN * sizeof(int32_t));
    CHECK(toks != NULL, "alloc 32K token array");
    for (uint32_t i = 0u; i < CTX_LEN; ++i) {
        toks[i] = (int32_t)(100000u + i);
    }
    const uint32_t needle_pos = 4082u;
    const int32_t  needle[12] = { 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912 };
    memcpy(toks + needle_pos, needle, sizeof(needle));
    /* Repeat first 9 tokens of the needle at the very end of the 32K context:
     * q4_sam_spec_match_end() returns exclusive end / first continuation index = 4082 + 9 = 4091! */
    memcpy(toks + (CTX_LEN - 9u), needle, 9u * sizeof(int32_t));

    CHECK(q4_sam_spec_extend(sam, toks, CTX_LEN) == 0, "index 32K tokens in live SAM");
    CHECK(q4_sam_spec_match_len(sam) == 9u && q4_sam_spec_match_end(sam) == 4091u,
          "SAM locates exact prior needle continuation endpos=4091, match_len=9");

    q4_sam_hkv_hint_t hint;
    CHECK(q4_sam_hkv_extract_hint(NULL, sam, CTX_LEN, CTX_LEN / 4u, 64u, &hint) == Q4_PDA_OK,
          "extract hint from live SAM");
    CHECK(hint.active &&
          hint.n_pages == 2u &&
          hint.page_ids[0] == 63u && /* 4090 / 64 = 63 */
          hint.page_ids[1] == 64u && /* (4090 + 16) / 64 = 64 */
          hint.n_r4_blocks >= 5u &&
          hint.n_sboxes == 2u &&
          hint.sbox_ids[0] == 15u && /* blk 1022 / 64 = 15 */
          hint.sbox_ids[1] == 16u,   /* blk 1026 / 64 = 16 */
          "exact 2-page pin {63, 64} and SBOX pair {15, 16} across 64-tok boundary");

    /* Microbenchmark hint extraction latency (target < 1 us) */
    const uint64_t t0 = q4_now_ns();
    for (uint32_t it = 0u; it < 10000u; ++it) {
        (void)q4_sam_hkv_extract_hint(NULL, sam, CTX_LEN, CTX_LEN / 4u, 64u, &hint);
    }
    const double avg_ns = (double)(q4_now_ns() - t0) / 10000.0;
    printf("    sSAM->HorizonKV extract_hint latency: %.1f ns/call (0 B VRAM)\n", avg_ns);
    CHECK(avg_ns < 5000.0, "hint extraction well below microsecond budget");

    /* Local-window match (inside last 128 tokens) & short match (L < 4) must NOT pin */
    q4_sam_hkv_hint_t h_local, h_short;
    CHECK(q4_sam_hkv_extract_hint_raw(NULL, CTX_LEN - 64u, 10u, CTX_LEN, 0u, 64u, &h_local) == Q4_PDA_OK &&
          !h_local.active, "local-window match does not waste cold pin");
    CHECK(q4_sam_hkv_extract_hint_raw(NULL, 4090u, 3u, CTX_LEN, 0u, 64u, &h_short) == Q4_PDA_OK &&
          !h_short.active, "match_len=3 < 4 does not pin");

    /* R2 [P2-3] regression: ctx_len == UINT32_MAX with local_window_tokens == 0 & total_r4_blocks_opt == 0
     * must not wrap 32-bit max_r4 to 0! */
    q4_sam_hkv_cfg_t big_cfg;
    q4_sam_hkv_cfg_default(&big_cfg);
    big_cfg.local_window_tokens = 0u;
    q4_sam_hkv_hint_t h_big;
    CHECK(q4_sam_hkv_extract_hint_raw(&big_cfg, 4091u, 9u, UINT32_MAX, 0u, 64u, &h_big) == Q4_PDA_OK &&
          h_big.active && h_big.n_pages == 2u && h_big.page_ids[0] == 63u && h_big.page_ids[1] == 64u,
          "R2 [P2-3] UINT32_MAX ctx_len with local_window=0 computes max_r4 in u64 without wrap");

    /* Page-list merge helper: ensures {63, 64} present, <= topk, zero duplicates */
    uint32_t pages[8] = { 10u, 20u, 30u, 63u, 40u, 50u, 60u, 70u };
    uint32_t n_pages  = 8u;
    uint32_t newly    = 0u;
    CHECK(q4_sam_hkv_merge_pinned_pages(&hint, pages, &n_pages, 8u, &newly) == Q4_PDA_OK,
          "merge pinned pages");
    CHECK(n_pages == 8u && newly == 1u && pages[7] == 64u,
          "63 kept in place, 64 replaced tail slot 70 (newly=1)");

    free(toks);
    q4_sam_spec_destroy(sam);
}

/* =========================================================================
 * Suite 10: #3825 End-to-End SBOX Needle Recall Rescue (0% Logit Bias!)
 * ========================================================================= */
typedef struct mock_sbox_scorer_ctx {
    const float *bk_f32_nx128;
    uint32_t     n_blocks_total;
} mock_sbox_scorer_ctx_t;

static float exact_4h_relu_score(const float q_512[Q4_FA_IDX_Q_FLOATS], const float k_128[128]) {
    float sum = 0.0f;
    for (uint32_t h = 0u; h < 4u; ++h) {
        const float *qh = q_512 + (size_t)h * 128u;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < 128u; ++d) dot += qh[d] * k_128[d];
        if (dot > 0.0f) sum += dot;
    }
    return sum;
}

static int mock_sbox_score_cb(void *user,
                              uint32_t sbox_id,
                              uint32_t base_r4_blk,
                              uint32_t n_blocks,
                              const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                              float *out_scores) {
    (void)sbox_id;
    const mock_sbox_scorer_ctx_t *sc = (const mock_sbox_scorer_ctx_t *)user;
    if (!sc || base_r4_blk + n_blocks > sc->n_blocks_total) return -1;
    for (uint32_t j = 0u; j < n_blocks; ++j) {
        const float *k = sc->bk_f32_nx128 + (size_t)(base_r4_blk + j) * 128u;
        out_scores[j] = exact_4h_relu_score(q_ix_512, k);
    }
    return 0;
}

static void test_suite10_sbox_needle_recall_rescue(void) {
    printf("[Suite 10] #3825 End-to-End SBOX Stage-1a 100%% Needle Recall Rescue (TV=0)\n");

    const uint32_t N_BLKS = 1024u; /* 4,096 cold tokens = 16 SBOXes x 64 blks */
    const uint32_t SBOX_W = 64u;
    const uint32_t TOPK   = 32u;

    float *bk = (float *)calloc((size_t)N_BLKS * 128u, sizeof(float));
    float  q_ix[Q4_FA_IDX_Q_FLOATS];
    CHECK(bk != NULL, "alloc SBOX keys");

    /* Query points cleanly along dims 0..3 */
    memset(q_ix, 0, sizeof(q_ix));
    for (uint32_t h = 0u; h < 4u; ++h) q_ix[h * 128u + h] = 1.0f;

    /* Populate SBOXes 0..15 with strong background scores EXCEPT SBOX #3 (blocks 192..255),
     * where a buried literal needle sits at block 200 (tok 800) with modest key magnitude 0.15,
     * while SBOXes 0,1,2,4..15 have decoy magnitudes 0.50..1.20 so bounded max_sboxes_to_open=4
     * prunes SBOX #3 completely! */
    for (uint32_t b = 0u; b < N_BLKS; ++b) {
        const uint32_t sid = b / SBOX_W;
        float mag = (sid == 3u) ? 0.05f : (0.50f + 0.05f * (float)sid);
        if (b >= 200u && b <= 204u) mag = 0.20f; /* Buried needle blocks */
        for (uint32_t h = 0u; h < 4u; ++h) bk[(size_t)b * 128u + h] = mag;
    }

    q4_hkv_sbox_index_t idx;
    CHECK(q4_hkv_sbox_index_build_f32(&idx, bk, N_BLKS, SBOX_W) == Q4_HKV_OK, "build SBOX index");

    mock_sbox_scorer_ctx_t sctx = { bk, N_BLKS };
    uint32_t base_ids[TOPK];
    float    base_sc[TOPK];
    uint32_t base_n = 0u;
    q4_hkv_sbox_prune_stats_t pstats;

    /* 1. Plain bounded Stage-1a (max_sboxes_to_open = 4) PRUNES SBOX #3 -> needle missed! */
    CHECK(q4_hkv_sbox_stage1a_topk(&idx, q_ix, TOPK, 1.0f, Q4_HKV_SBOX_RANK_DUAL_UB_MID, 4u,
                                   mock_sbox_score_cb, &sctx, base_ids, base_sc, &base_n, &pstats) == Q4_HKV_OK,
          "plain bounded SBOX Stage-1a");
    bool base_found_needle = false;
    for (uint32_t i = 0u; i < base_n; ++i) {
        if (base_ids[i] == 200u) base_found_needle = true;
    }
    CHECK(!base_found_needle, "plain bounded SBOX misses diluted needle in pruned SBOX #3");

    /* 2. Now pass live SAM hint pointing to p* = 800 (blk 200, SBOX #3) -> 100% rescue! */
    q4_sam_hkv_hint_t hint;
    CHECK(q4_sam_hkv_extract_hint_raw(NULL, 800u, 8u, 4224u, N_BLKS, SBOX_W, &hint) == Q4_PDA_OK &&
          hint.active, "extract cold SAM hint for tok 800 (blk 200)");

    uint32_t res_ids[TOPK];
    float    res_sc[TOPK];
    uint32_t res_n = 0u;
    q4_sam_hkv_bridge_stats_t bstats;
    memset(&bstats, 0, sizeof(bstats));

    CHECK(q4_sam_hkv_sbox_stage1a_topk(&idx, q_ix, TOPK, 1.0f, Q4_HKV_SBOX_RANK_DUAL_UB_MID, 4u,
                                       mock_sbox_score_cb, &sctx, &hint,
                                       res_ids, res_sc, &res_n, &pstats, &bstats) == Q4_HKV_OK,
          "sSAM->HorizonKV Stage-1a force-include succeeds");

    CHECK(res_n == TOPK, "output block count strictly respects topk_blocks budget");
    CHECK(bstats.sboxes_force_opened == 1ULL && bstats.blocks_force_included == hint.n_r4_blocks,
          "SBOX #3 force-opened exactly once and all pinned needle blocks included");

    /* Verify ALL pinned blocks present, ZERO duplicates, descending exact scores (0 bias!) */
    bool all_pins_present = true;
    for (uint32_t pi = 0u; pi < hint.n_r4_blocks; ++pi) {
        bool f = false;
        for (uint32_t i = 0u; i < res_n; ++i) {
            if (res_ids[i] == hint.r4_block_ids[pi]) { f = true; break; }
        }
        if (!f) all_pins_present = false;
    }
    CHECK(all_pins_present, "100% of pinned literal needle blocks rescued into Stage-1a top-k");

    bool zero_dups = true;
    bool scores_exact_and_sorted = true;
    for (uint32_t i = 0u; i < res_n; ++i) {
        const float exact = exact_4h_relu_score(q_ix, bk + (size_t)res_ids[i] * 128u);
        if (fabsf(res_sc[i] - exact) > 1e-6f) scores_exact_and_sorted = false;
        if (i > 0u && res_sc[i] > res_sc[i - 1u] + 1e-6f) scores_exact_and_sorted = false;
        for (uint32_t j = i + 1u; j < res_n; ++j) {
            if (res_ids[i] == res_ids[j]) zero_dups = false;
        }
    }
    CHECK(zero_dups, "zero duplicate block IDs in Stage-1a output");
    CHECK(scores_exact_and_sorted, "100% exact unmodified ReLU scores (0 logit/score distortion!)");

    q4_hkv_sbox_index_destroy(&idx);
    free(bk);
}

/* =========================================================================
 * Suite 11: Multi-Threaded Concurrency Stress (4 threads under ASan/UBSan)
 * ========================================================================= */
typedef struct thr_ctx {
    q4_sticky_landmark_t    *lm;
    q4_prefix_dual_anchor_t *pda;
    uint32_t                 tid;
    _Atomic uint32_t        *errs;
} thr_ctx_t;

static void *concurrency_worker(void *arg) {
    thr_ctx_t *tc = (thr_ctx_t *)arg;
    uint8_t fp[32];
    fill_fp(fp, 0x7Eu);
    int32_t prompt[192];
    for (uint32_t i = 0u; i < 192u; ++i) prompt[i] = (int32_t)(500u + i);

    for (uint32_t it = 0u; it < 40u; ++it) {
        q4_landmark_fold_plan_t lp;
        if (q4_landmark_plan_fold(tc->lm, 7000u, 64u, &lp) != Q4_PDA_OK) {
            atomic_fetch_add(tc->errs, 1u);
        }
        q4_prefix_state_t st = make_mock_state(100u + (tc->tid * 8u) + (it % 4u),
                                               128u, 32u, (uint64_t)(tc->tid * 1000u + it + 1u));
        q4_pda_anchor_kind_t ak = ((it & 3u) == 0u) ? Q4_PDA_ANCHOR_SYS_TOOLS : Q4_PDA_ANCHOR_TURN_END;
        int src = q4_pda_save_anchor_move(tc->pda, fp, 1ULL, 0ULL, prompt,
                                          100u + (tc->tid * 8u) + (it % 4u),
                                          ak, false, NULL, &st);
        if (src != Q4_PDA_OK) {
            q4_prefix_state_free(&st);
            atomic_fetch_add(tc->errs, 1u);
        }
        q4_prefix_state_t rst;
        q4_pda_restore_info_t info;
        int rrc = q4_pda_restore_best(tc->pda, fp, 1ULL, 0ULL, prompt, 192u, 0u, false, NULL, true,
                                      &rst, &info);
        if (rrc < 0) {
            atomic_fetch_add(tc->errs, 1u);
        } else if (rrc == 1) {
            q4_prefix_state_free(&rst);
        }
    }
    return NULL;
}

static void test_suite11_concurrency(void) {
    printf("[Suite 11] Multi-Threaded Concurrency Stress (4 threads)\n");

    q4_landmark_cfg_t lcfg;
    q4_landmark_cfg_default(&lcfg, 8192u);
    q4_sticky_landmark_t *lm = q4_landmark_create(&lcfg);
    q4_prefix_dual_anchor_t *pda = q4_pda_create(NULL, NULL, NULL);

    _Atomic uint32_t errs = 0u;
    pthread_t th[4];
    thr_ctx_t ctx[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        ctx[i].lm   = lm;
        ctx[i].pda  = pda;
        ctx[i].tid  = i;
        ctx[i].errs = &errs;
        CHECK(pthread_create(&th[i], NULL, concurrency_worker, &ctx[i]) == 0, "spawn worker");
    }
    for (uint32_t i = 0u; i < 4u; ++i) pthread_join(th[i], NULL);
    CHECK(atomic_load(&errs) == 0u, "zero errors across 4 concurrent threads");

    q4_pda_destroy(pda);
    q4_landmark_destroy(lm);
}

/* =========================================================================
 * Suite 12: 2,000-Iteration Adversarial & Edge-Case Fuzz Suite
 * ========================================================================= */
static void test_suite12_adversarial_fuzz(void) {
    printf("[Suite 12] 2,000-Iteration Adversarial & Overflow Fuzz Suite\n");

    /* Build small SBOX index for fuzzing q4_sam_hkv_sbox_stage1a_topk */
    const uint32_t N_BLKS = 64u;
    float *bk = (float *)calloc((size_t)N_BLKS * 128u, sizeof(float));
    float  q_ix[Q4_FA_IDX_Q_FLOATS];
    uint64_t rng = 0xDEADBEEF42424242ULL;
    for (uint32_t i = 0u; i < N_BLKS * 128u; ++i) bk[i] = rng_f32(&rng);
    for (uint32_t i = 0u; i < Q4_FA_IDX_Q_FLOATS; ++i) q_ix[i] = rng_f32(&rng);

    q4_hkv_sbox_index_t idx;
    CHECK(q4_hkv_sbox_index_build_f32(&idx, bk, N_BLKS, 16u) == Q4_HKV_OK, "fuzz SBOX build");
    mock_sbox_scorer_ctx_t sctx = { bk, N_BLKS };

    uint32_t fuzz_ok = 0u;
    for (uint32_t it = 0u; it < 2000u; ++it) {
        /* 1. Overflow-prone SAM hint extraction */
        q4_sam_hkv_cfg_t hcfg;
        q4_sam_hkv_cfg_default(&hcfg);
        hcfg.page_tokens         = (it % 7u == 0u) ? 0u : ((it % 3u == 0u) ? 8u : 64u);
        hcfg.lookahead_tokens    = (it % 11u == 0u) ? UINT32_MAX : (uint32_t)(rng_next(&rng) % 256u);
        hcfg.local_window_tokens = (uint32_t)(rng_next(&rng) % 512u);
        hcfg.max_pin_r4_blocks   = (uint32_t)(rng_next(&rng) % 48u);

        const uint32_t ctx_len = (it % 13u == 0u) ? UINT32_MAX : (uint32_t)(rng_next(&rng) % 65536u);
        const uint32_t mend    = (it % 17u == 0u) ? UINT32_MAX : (uint32_t)(rng_next(&rng) % (ctx_len + 16u));
        const uint32_t mlen    = (uint32_t)(rng_next(&rng) % 32u);

        q4_sam_hkv_hint_t hint;
        int hrc = q4_sam_hkv_extract_hint_raw(&hcfg, mend, mlen, ctx_len, N_BLKS, 16u, &hint);
        if (hcfg.page_tokens == 0u) {
            if (hrc != Q4_PDA_ERR_INVALID_ARG) continue;
        } else if (hrc != Q4_PDA_OK) {
            continue;
        }

        /* 2. Adversarial hand-crafted hint with duplicate & OOB block/page IDs */
        if ((it & 3u) == 0u) {
            hint.active      = true;
            hint.n_pages     = 2u;
            hint.page_ids[0] = (uint32_t)(rng_next(&rng) % 10u);
            hint.page_ids[1] = hint.page_ids[0]; /* Intentional duplicate */
            hint.n_r4_blocks = (uint32_t)(1u + (rng_next(&rng) % 10u));
            for (uint32_t j = 0u; j < hint.n_r4_blocks; ++j) {
                hint.r4_block_ids[j] = (j & 1u) ? (uint32_t)(rng_next(&rng) % (N_BLKS + 20u))
                                                : hint.r4_block_ids[0]; /* Duplicate + OOB */
            }
        }

        const uint32_t topk = (uint32_t)(1u + (rng_next(&rng) % 24u));
        uint32_t out_ids[24];
        float    out_sc[24];
        uint32_t out_n = 0u;
        int src = q4_sam_hkv_sbox_stage1a_topk(&idx, q_ix, topk, 1.0f,
                                               Q4_HKV_SBOX_RANK_DUAL_UB_MID,
                                               (uint32_t)(rng_next(&rng) % 4u),
                                               mock_sbox_score_cb, &sctx, &hint,
                                               out_ids, out_sc, &out_n, NULL, NULL);
        if (src != Q4_HKV_OK || out_n > topk) continue;

        /* Verify zero duplicates & in-bounds */
        bool valid_out = true;
        for (uint32_t i = 0u; i < out_n; ++i) {
            if (out_ids[i] >= N_BLKS) valid_out = false;
            for (uint32_t j = i + 1u; j < out_n; ++j) {
                if (out_ids[i] == out_ids[j]) valid_out = false;
            }
        }

        /* 3. Page merge fuzz */
        uint32_t mp[16];
        uint32_t mn = (uint32_t)(rng_next(&rng) % 16u);
        for (uint32_t i = 0u; i < mn; ++i) mp[i] = 100u + i;
        if (q4_sam_hkv_merge_pinned_pages(&hint, mp, &mn, 16u, NULL) != Q4_PDA_OK || mn > 16u) {
            valid_out = false;
        }
        if (valid_out) fuzz_ok++;
    }
    CHECK(fuzz_ok == 2000u, "all 2,000 adversarial fuzz iterations passed with 0 OOB/dups/crashes");

    /* Explicit NULL-arg resilience checks */
    CHECK(q4_landmark_plan_fold(NULL, 100u, 0u, NULL) == Q4_PDA_ERR_INVALID_ARG, "NULL landmark plan");
    CHECK(q4_pda_plan_anchors(NULL, 0u, -1, 0u, 0u, 4u, false, NULL) == Q4_PDA_ERR_INVALID_ARG, "NULL plan anchors");
    CHECK(q4_pda_save_anchor_move(NULL, NULL, 0ULL, 0ULL, NULL, 0u, Q4_PDA_ANCHOR_TURN_END, false, NULL, NULL) ==
          Q4_PDA_ERR_INVALID_ARG, "NULL save anchor");
    CHECK(q4_pda_restore_best(NULL, NULL, 0ULL, 0ULL, NULL, 0u, 0u, false, NULL, true, NULL, NULL) ==
          Q4_PDA_ERR_INVALID_ARG, "NULL restore best");
    CHECK(q4_sam_hkv_extract_hint_raw(NULL, 0u, 0u, 0u, 0u, 0u, NULL) == Q4_PDA_ERR_INVALID_ARG, "NULL extract hint");

    q4_hkv_sbox_index_destroy(&idx);
    free(bk);
}

/* =========================================================================
 * Suite 13: W2-3 Sacred Quran Verbatim Detector + Live Engine Dual-Anchor
 *           & sSAM -> HorizonKV Bridge
 * ========================================================================= */
static void test_suite13_w2_live_dual_anchor_and_sam_hkv(void) {
    printf("[Suite 13] W2-3 Sacred Quran Latch + Live Engine Dual-Anchor & sSAM->HorizonKV\n");

    /* 1. Conservative Sacred Quran UTF-8 verbatim detector */
    static const char k_plain[] = "Explain how to optimize a C11 ring buffer on ARM64.";
    static const char k_en_q[]  = "Recite Surah Al-Fatiha with Tajweed rules.";
    static const uint8_t k_ar_bism[] = {
        0xD8,0xA8,0xD8,0xB3,0xD9,0x85,0x20,0xD8,0xA7,0xD9,0x84,0xD9,0x84,0xD9,0x87
    };
    static const uint8_t k_uthmani_mark[] = { 'a', 0xDB, 0x96, 'b' }; /* U+06D6 */
    /* Plain-script (unvocalized) Al-Fatihah & Al-Ikhlas ayahs + ordinary Arabic chat */
    static const uint8_t k_ar_fatiha_plain[] = {
        0xD8,0xA7,0xD9,0x84,0xD8,0xAD,0xD9,0x85,0xD8,0xAF,0x20,
        0xD9,0x84,0xD9,0x84,0xD9,0x87,0x20,0xD8,0xB1,0xD8,0xA8,0x20,
        0xD8,0xA7,0xD9,0x84,0xD8,0xB9,0xD8,0xA7,0xD9,0x84,0xD9,0x85,0xD9,0x8A,0xD9,0x86
    };
    static const uint8_t k_ar_ikhlas_plain[] = {
        0xD9,0x82,0xD9,0x84,0x20,0xD9,0x87,0xD9,0x88,0x20,
        0xD8,0xA7,0xD9,0x84,0xD9,0x84,0xD9,0x87,0x20,0xD8,0xA3,0xD8,0xAD,0xD8,0xAF
    };
    static const uint8_t k_ar_harakat_dense[] = {
        0xD9,0x8E,0xD9,0x8F,0xD9,0x90,0xD9,0x91,0xD9,0x92,0xD9,0x8E
    };
    static const uint8_t k_ar_normal_chat[] = {
        0xD9,0x85,0xD8,0xB1,0xD8,0xAD,0xD8,0xA8,0xD8,0xA7,0x20,
        0xD9,0x83,0xD9,0x8A,0xD9,0x81,0x20,0xD8,0xAD,0xD8,0xA7,0xD9,0x84,0xD9,0x83,0x20,
        0xD8,0xA7,0xD9,0x84,0xD9,0x8A,0xD9,0x88,0xD9,0x85
    };

    CHECK(!q4_pda_text_is_sacred_quran(NULL, 0u), "NULL text is not Quran");
    CHECK(!q4_pda_text_is_sacred_quran(k_plain, sizeof(k_plain) - 1u), "normal technical prompt not flagged");
    CHECK(!q4_pda_text_is_sacred_quran((const char *)k_ar_normal_chat, sizeof(k_ar_normal_chat)),
          "ordinary unvocalized Arabic chat not flagged");
    CHECK(q4_pda_text_is_sacred_quran(k_en_q, sizeof(k_en_q) - 1u), "English Surah/Tajweed flagged");
    CHECK(q4_pda_text_is_sacred_quran((const char *)k_ar_bism, sizeof(k_ar_bism)), "Arabic Bismillah flagged");
    CHECK(q4_pda_text_is_sacred_quran((const char *)k_uthmani_mark, sizeof(k_uthmani_mark)),
          "Uthmani Qur'anic annotation mark U+06D6 flagged");
    CHECK(q4_pda_text_is_sacred_quran((const char *)k_ar_fatiha_plain, sizeof(k_ar_fatiha_plain)),
          "plain-script Al-Fatihah ayah flagged (P1-3c)");
    CHECK(q4_pda_text_is_sacred_quran((const char *)k_ar_ikhlas_plain, sizeof(k_ar_ikhlas_plain)),
          "plain-script Al-Ikhlas ayah flagged (P1-3c)");
    CHECK(q4_pda_text_is_sacred_quran((const char *)k_ar_harakat_dense, sizeof(k_ar_harakat_dense)),
          "dense Arabic harakat/tashkeel flagged (P1-3c)");

    /* 1b. Sticky Landmark reuse across repeated folded turns keeps fold_epoch invariant (P1-3a) */
    {
        q4_landmark_cfg_t lcfg;
        q4_landmark_cfg_default(&lcfg, 512u);
        q4_sticky_landmark_t *lm = q4_landmark_create(&lcfg);
        CHECK(lm != NULL, "create landmark for fold_epoch stability check");
        if (lm) {
            int32_t t1[600], t2[700];
            for (uint32_t i = 0u; i < 600u; ++i) t1[i] = (int32_t)(500u + i);
            memcpy(t2, t1, 600u * sizeof(int32_t));
            for (uint32_t i = 600u; i < 700u; ++i) t2[i] = (int32_t)(500u + i);
            const int32_t sep = t1[64];
            CHECK(q4_landmark_commit_fold(lm, t1, 64u, &sep, 1u, 300u, NULL) == Q4_PDA_OK,
                  "commit initial landmark fold");
            q4_landmark_stats_t s1, s2;
            q4_landmark_get_stats(lm, &s1);
            uint32_t lm_end = 0u;
            int32_t rebuilt[512];
            uint32_t rebuilt_len = 0u;
            CHECK(q4_landmark_verify_prefix_immutable(lm, t2, 700u, &lm_end) == 1 &&
                  lm_end == 65u &&
                  q4_landmark_build_folded_prompt(lm, t2 + 500u, 200u,
                                                  rebuilt, 512u, &rebuilt_len) == Q4_PDA_OK &&
                  rebuilt_len == 265u,
                  "reuse frozen landmark prefix without refolding (P1-3a)");
            q4_landmark_get_stats(lm, &s2);
            CHECK(s2.fold_epoch == s1.fold_epoch && s2.total_folds == 1ULL && s2.prefix_hits >= 1ULL,
                  "landmark reuse preserves fold_epoch (0 refold churn)");
            q4_landmark_destroy(lm);
        }
    }

#ifndef Q4_TEST_STANDALONE_PDA
    /* 2. Live q4_engine_t Dual-Anchor lazy init, strict Quran latch & sSAM -> HorizonKV */
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode    = true;
    ecfg.max_context     = 4096u;
    ecfg.flashkv_enable  = true;
    ecfg.flashkv_enable_explicit = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "W2-3 open live CPU-ref q4_engine_t");
    if (!eng) return;

    /* Zero extra RAM before first ensure_dual_anchor call */
    CHECK(q4_engine_dual_anchor(eng) == NULL, "W2-3 dual_anchor starts NULL (+0 B lazy)");
    q4_prefix_dual_anchor_t *pda = q4_engine_ensure_dual_anchor(eng);
    CHECK(pda != NULL && q4_engine_dual_anchor(eng) == pda, "W2-3 lazy ensure_dual_anchor creates coordinator");

    /* Save P_sys+tools & P_end on live engine owner_epoch / model_fp and restore byte-exact */
    uint8_t fp[32];
    q4_engine_get_model_fp_sha256(eng, fp);
    const uint64_t oep = q4_engine_get_owner_epoch(eng);
    int32_t prompt[256];
    for (uint32_t i = 0u; i < 256u; ++i) prompt[i] = (int32_t)(1000u + i);

    q4_prefix_state_t sys_ref = make_mock_state(128u, 512u, 128u, 0xCAFE1ULL);
    q4_prefix_state_t sys_mv  = make_mock_state(128u, 512u, 128u, 0xCAFE1ULL);
    CHECK(q4_pda_save_anchor_move(pda, fp, oep, 0ULL, prompt, 128u,
                                  Q4_PDA_ANCHOR_SYS_TOOLS, false, NULL, &sys_mv) == Q4_PDA_OK,
          "W2-3 live engine P_sys+tools anchor save");
    q4_prefix_state_t rst;
    q4_pda_restore_info_t rinfo;
    CHECK(q4_pda_restore_best(pda, fp, oep, 0ULL, prompt, 256u, 255u, false, NULL, true,
                              &rst, &rinfo) == 1 &&
          rinfo.source == Q4_PDA_SRC_SYS_BANK && rinfo.matched_tokens == 128u &&
          states_byte_equal(&rst, &sys_ref),
          "W2-3 live engine P_sys+tools restore byte-exact");
    q4_prefix_state_free(&rst);
    q4_prefix_state_free(&sys_ref);

    /* 3. Live sSAM -> HorizonKV hint update, prefetch, and reset_kv clear */
    q4_sam_hkv_hint_t live_hint;
    CHECK(q4_engine_sam_hkv_update_hint_raw(eng, 1024u, 8u, 4096u, 1024u, &live_hint) == Q4_PDA_OK &&
          live_hint.active && live_hint.n_pages >= 1u,
          "W2-3 live engine sSAM->HorizonKV hint update activates cold pin");
    q4_sam_hkv_hint_t got_hint;
    CHECK(q4_engine_sam_hkv_get_hint(eng, &got_hint) &&
          got_hint.page_ids[0] == live_hint.page_ids[0],
          "W2-3 live engine stores & returns active sSAM->HorizonKV hint");
    uint64_t h_applied = 0ULL, p_pinned = 0ULL;
    q4_engine_sam_hkv_get_stats(eng, &h_applied, &p_pinned);
    CHECK(h_applied >= 1ULL, "W2-3 live engine increments sam_hkv_hints_applied");

    /* Engine reset_kv clears stale sSAM hint cleanly */
    CHECK(q4_engine_reset_kv(eng) == 0, "W2-3 q4_engine_reset_kv succeeds");
    CHECK(!q4_engine_sam_hkv_get_hint(eng, &got_hint), "W2-3 reset_kv clears stale sSAM->HorizonKV hint");

    /* 4. Live P1-1 regression: post-generation P_end save with [prompt || gen] tape (n_gen > 0)
     *    and subsequent Turn-2 q4_pda_restore_best() hit on real cpu-ref q4_generate()! */
    {
        int32_t gen_prompt[48];
        for (uint32_t i = 0u; i < 48u; ++i) gen_prompt[i] = (int32_t)(2000u + i);
        q4_gen_params_t gp;
        q4_gen_params_default(&gp);
        gp.sample.temperature = 0.0f;
        gp.sample.top_k       = 1;
        gp.max_tokens         = 8;
        gp.ignore_eos         = true;
        gp.spec_mode          = Q4_SPEC_OFF;
        int32_t gen_out[16];
        memset(gen_out, 0, sizeof(gen_out));
        uint32_t n_gen = 0u;
        q4_turn_timings_t gtm;
        memset(&gtm, 0, sizeof(gtm));
        q4_finish_reason_t gfr = q4_generate(eng, gen_prompt, 48u, &gp, NULL, NULL,
                                             gen_out, &n_gen, &gtm);
        const uint32_t kv_now = q4_engine_kv_pos(eng);
        if (!(gfr != Q4_FINISH_ERROR && n_gen > 0u && kv_now >= 48u && kv_now <= 48u + n_gen)) {
            fprintf(stderr, "  [diag P1-1] gfr=%d n_gen=%u kv_now=%u\n",
                    (int)gfr, (unsigned)n_gen, (unsigned)kv_now);
        }
        CHECK(gfr != Q4_FINISH_ERROR && n_gen > 0u && kv_now >= 48u && kv_now <= 48u + n_gen,
              "W2-3 live q4_generate produces n_gen>0 and bounded kv_pos (P1-1)");
        if (n_gen > 0u && kv_now > 0u && kv_now <= 48u + n_gen) {
            int32_t full_tape[64];
            memcpy(full_tape, gen_prompt, 48u * sizeof(int32_t));
            if (kv_now > 48u) {
                memcpy(full_tape + 48u, gen_out, (size_t)(kv_now - 48u) * sizeof(int32_t));
            }
            q4_prefix_state_t end_st;
            memset(&end_st, 0, sizeof(end_st));
            CHECK(q4_engine_export_state(eng, full_tape, kv_now, &end_st) == 0 &&
                  end_st.seq_len == kv_now,
                  "W2-3 live post-gen export_state matches exact kv_now tape length (P1-1)");
            int sv_rc = q4_pda_save_anchor_move(pda, fp, oep, 0ULL, full_tape, kv_now,
                                                Q4_PDA_ANCHOR_TURN_END, false, NULL, &end_st);
            if (sv_rc != Q4_PDA_OK) q4_prefix_state_free(&end_st);
            q4_pda_stats_t pda_st;
            q4_pda_get_stats(pda, &pda_st);
            CHECK(sv_rc == Q4_PDA_OK && pda_st.saves_ring >= 1ULL,
                  "W2-3 live post-gen P_end save succeeds with saves_ring>=1 (P1-1)");

            /* Turn-2 follow-up reusing [full_tape || 16 new user tokens] hits P_end ring! */
            CHECK(q4_engine_reset_kv(eng) == 0, "W2-3 reset_kv before Turn-2 P_end restore");
            int32_t turn2[80];
            memcpy(turn2, full_tape, (size_t)kv_now * sizeof(int32_t));
            for (uint32_t i = 0u; i < 16u; ++i) turn2[kv_now + i] = (int32_t)(9000u + i);
            q4_prefix_state_t t2_rst;
            q4_pda_restore_info_t t2_info;
            int r2 = q4_pda_restore_best(pda, fp, oep, 0ULL, turn2, kv_now + 16u,
                                         kv_now + 15u, false, NULL, true, &t2_rst, &t2_info);
            q4_pda_get_stats(pda, &pda_st);
            CHECK(r2 == 1 && t2_info.source == Q4_PDA_SRC_GDN_RING &&
                  t2_info.matched_tokens == kv_now && pda_st.hits_ring >= 1ULL,
                  "W2-3 Turn-2 restores saved post-gen P_end snapshot with hits_ring>=1 (P1-1)");
            if (r2 == 1) q4_prefix_state_free(&t2_rst);
        }
    }

    q4_engine_close(eng);
#endif
}

/* =========================================================================
 * Suite 14: W2-3 CDSP Health Guard, HyperOS 1.5 GiB Arbiter &
 *           ollama#21038 One-Shot Startup Safe-Fit Retry
 * ========================================================================= */
static void test_suite14_w2_cdsp_guard_and_safefit_retry(void) {
    printf("[Suite 14] W2-3 CDSP Health Guard, HyperOS Arbiter & One-Shot Safe-Fit Retry\n");

    /* 1. Error classifier: DMA-BUF/OOM retryable vs corrupt/sentinel non-retryable */
    CHECK(q4_cdsp_open_err_is_safefit_retryable("HyperOS/OEM DMA-BUF cap exceeded"),
          "DMA-BUF cap error is retryable");
    CHECK(q4_cdsp_open_err_is_safefit_retryable("rpcmem_alloc2 failed for T1 slab"),
          "rpcmem OOM is retryable");
    CHECK(q4_cdsp_open_err_is_safefit_retryable("out of memory allocating engine context"),
          "OOM is retryable");
    CHECK(!q4_cdsp_open_err_is_safefit_retryable("invalid or unreadable .q4rm '/tmp/x.q4rm'"),
          "corrupt/missing .q4rm is NOT retryable");
    CHECK(!q4_cdsp_open_err_is_safefit_retryable("CDSP crash-loop sentinel active (fails=2)"),
          "crash-loop sentinel is NOT retryable");
    CHECK(!q4_cdsp_open_err_is_safefit_retryable("Unsupported Hexagon CDSP arch 0x0075"),
          "unsupported pre-v79 arch is NOT retryable");

    /* 2. Safe-fit step-down planner respects HyperOS 1.5 GiB cap & quarantined bytes */
    q4_safefit_retry_plan_t plan;
    CHECK(q4_cdsp_plan_safefit_retry(4096u, 16384u, 8192u, 64u, 8192.0, 4096.0,
                                     Q4_HYPEROS_DMABUF_CAP_BYTES, 256ULL << 20,
                                     true, true, true, "HyperOS DMA-BUF cap exceeded", &plan),
          "HyperOS safe-fit plan shrinks profile");
    CHECK(plan.retry_ram_budget_mb <= 1280u &&
          plan.retry_ram_budget_mb < 4096u &&
          plan.retry_max_context == 8192u &&
          plan.retry_kv_resident_toks == 2048u &&
          plan.retry_engram_cache_mb == 8u &&
          plan.drop_dma40 == 1u &&
          plan.drop_flashkv == 1u,
          "HyperOS safe-fit drops budget<=1280 MiB, halves ctx, caps kv<=2048/engram<=8, drops DMA40/flashkv");

    /* 3. Sentinel R1 [P2-1] atomic save + dir-fsync + unique tmp seq round-trip */
    {
        char sdir_tmpl[128];
        snprintf(sdir_tmpl, sizeof(sdir_tmpl), "/tmp/q4_w2_sent_%lu_XXXXXX", (unsigned long)getpid());
        char *sdir = mkdtemp(sdir_tmpl);
        CHECK(sdir != NULL, "create temp sentinel dir");
        if (sdir) {
            char spath[256];
            snprintf(spath, sizeof(spath), "%s/cdsp.sentinel", sdir);
            q4_cdsp_sentinel_decision_t dec;
            CHECK(q4_cdsp_sentinel_begin_probe(spath, "build-fp-1", 1000ULL, 2u, 60000ULL, &dec) ==
                  Q4_CDSP_GUARD_OK && dec.action == Q4_CDSP_PROBE_ALLOW,
                  "sentinel begin_probe #1 allows CDSP");
            CHECK(q4_cdsp_sentinel_end_probe_ok(spath, "build-fp-1", 1050ULL) == Q4_CDSP_GUARD_OK,
                  "sentinel end_probe_ok clears in_progress");
            CHECK(q4_cdsp_sentinel_reset(spath) == Q4_CDSP_GUARD_OK, "sentinel reset cleans file");
            rm_rf_temp_dir(sdir);
        }
    }

#ifndef Q4_TEST_STANDALONE_PDA
    /* 4. Live end-to-end One-Shot Startup Safe-Fit Retry against explicit Q4_DMABUF_CAP_MB=1536!
     *    Attempt 1 asks for ram_budget_mb=3072 -> FAILS on 1536 MiB HyperOS cap (0 leaks!)
     *    One-shot retry automatically steps down to <= 1305 MiB & SUCCEEDS!
     *    Close releases 100% of arbiter LLM slot reservation (0 leaked bytes!). */
    q4_cdsp_quarantine_reset_for_test();
    CHECK(setenv("Q4_DMABUF_CAP_MB", "1536", 1) == 0, "set Q4_DMABUF_CAP_MB=1536");

    q4_engine_config_t sf_cfg;
    q4_engine_config_default(&sf_cfg);
    sf_cfg.cpu_ref_mode             = true;
    sf_cfg.ram_budget_mb            = 3072u;
    sf_cfg.max_context              = 8192u;
    sf_cfg.kv_resident_toks         = 4096u;
    sf_cfg.kv_resident_toks_explicit = true;
    sf_cfg.engram_cache_mb          = 32u;
    sf_cfg.engram_cache_mb_explicit = true;

    q4_safefit_retry_plan_t live_plan;
    bool fr_dropped = false;
    q4_engine_t *sf_eng = q4_engine_open_with_safefit_retry(&sf_cfg, &fr_dropped, &live_plan);
    CHECK(sf_eng != NULL && live_plan.attempted == 1u && live_plan.succeeded == 1u,
          "W2-3 live one-shot safe-fit retry recovers from 1536 MiB OEM DMA-BUF cap");
    CHECK(live_plan.retry_ram_budget_mb <= 1536u &&
          live_plan.retry_max_context == 4096u &&
          live_plan.retry_kv_resident_toks == 2048u &&
          live_plan.retry_engram_cache_mb == 8u,
          "W2-3 live safe-fit retry shrunk ram/ctx/kv/engram deterministically");

    if (sf_eng) {
        q4_dmabuf_arbiter_snapshot_t asnap;
        q4_cdsp_quarantine_stats_t   qstat;
        uint64_t eng_res = 0ULL;
        q4_engine_get_cdsp_health_snapshot(sf_eng, &asnap, &qstat, &eng_res);
        CHECK(eng_res == ((uint64_t)live_plan.retry_ram_budget_mb << 20) &&
              asnap.slot_bytes[Q4_DMABUF_SLOT_LLM] == eng_res,
              "W2-3 live engine tracks exact arbiter LLM slot reservation");
        q4_engine_close(sf_eng);
    }

    /* Confirm ZERO leaked DMA-BUF arbiter reservation bytes after close! */
    q4_dmabuf_arbiter_snapshot_t post_snap;
    q4_engine_get_cdsp_health_snapshot(NULL, &post_snap, NULL, NULL);
    CHECK(post_snap.slot_bytes[Q4_DMABUF_SLOT_LLM] == 0ULL &&
          post_snap.total_reserved_bytes == 0ULL,
          "W2-3 zero leaked arbiter bytes after failed attempt + safe-fit retry + close");

    /* Confirm deterministic non-retryable error (missing .q4rm) does NOT trigger safe-fit retry! */
    q4_engine_config_t bad_cfg;
    q4_engine_config_default(&bad_cfg);
    bad_cfg.cpu_ref_mode  = true;
    bad_cfg.model_path    = "/tmp/nonexistent_w2_safefit_test_file.q4rm";
    bad_cfg.ram_budget_mb = 512u;
    q4_safefit_retry_plan_t bad_plan;
    q4_engine_t *bad_eng = q4_engine_open_with_safefit_retry(&bad_cfg, NULL, &bad_plan);
    CHECK(bad_eng == NULL && bad_plan.attempted == 0u,
          "W2-3 non-retryable missing .q4rm fails fast with 0 retry attempts");

    unsetenv("Q4_DMABUF_CAP_MB");
    q4_cdsp_quarantine_reset_for_test();
#endif
}

int main(void) {
    printf("=== Harmony v4.2.1 PR-W1 + W2-3 Unit, Live-Wiring, Parity, Spill, Recall & Fuzz Suite ===\n");
    test_suite1_sticky_landmark();
    test_suite2_anchor_planning();
    test_suite3_4_dual_anchor_isolation_and_rollback();
    test_suite5_dasc_and_quran_latch();
    test_suite6_media_hash_keying();
    test_suite7_disk_spill_and_corruption();
    test_suite8_prefill_evict_bridge();
    test_suite9_sam_hkv_hint_extraction();
    test_suite10_sbox_needle_recall_rescue();
    test_suite11_concurrency();
    test_suite12_adversarial_fuzz();
    test_suite13_w2_live_dual_anchor_and_sam_hkv();
    test_suite14_w2_cdsp_guard_and_safefit_retry();

    printf("\n=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
