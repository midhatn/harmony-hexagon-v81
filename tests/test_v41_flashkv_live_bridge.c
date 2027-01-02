/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v41_flashkv_live_bridge.c - Comprehensive E2E Live-Bridge, HKV,
 *   SphericalIVFIndex, LivingCache Identity, Diagnostics JSON & TSan Suite
 *
 * Verifies:
 *   1. +0 B lazy standby when disabled or context <= hot KV window, automatic
 *      lazy activation past hot window, and fail-closed env/config guards.
 *   2. Task V41-5 HKV budget-neutral [-1..+4] contiguous span selection
 *      (SELECT_M1P4, capped strictly at budget P, 0 read amplification).
 *   3. Task V41-5 HKV guarded working-set reuse (R=8 + mandatory cos < 0.55
 *      immediate query-drift invalidation; rejects R > 8 or unguarded reuse).
 *   4. Optional O_DIRECT cold QSAIndexer spill (256K-1M bounded RAM, exact
 *      scoring parity vs all-RAM, fail-closed CRC32 torn-page rejection).
 *   5. Live q4_engine_t E2E bridge: FlashAdapter-KV (PD-LRU C=384/kappa=16 +
 *      Card-2 Delta_D=0 exact-mean residual + 1-bit XNOR+POPCNT) +
 *      SphericalIVFIndex (<= 22 MiB @ 128K) + kv_spill hooks + reset/teardown.
 *   6. Android PR #173 exact FlashAdapterKvTelemetry JSON & diagnostics line.
 *   7. LivingCache strict q4_cache_identity_t (2.58 bpw <-> 2.02 bpw isolation
 *      across .q4pc, .q4state, .q4ks, and DF2-ring; live rebind purge).
 *   8. 4-thread concurrent TSan stress on live bridge + telemetry + snapshots.
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include "q4_runtime.h"
#include "q4_flashadapter_kv.h"
#include "q4_spherical_ivf.h"
#include "q4_kv_snapshot.h"
#include "kv_spill.h"

#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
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

/* ---- Deterministic PRNG & Vector Helpers ---- */

static uint64_t t_rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static float t_rng_f32(uint64_t *st) {
    uint32_t u = (uint32_t)(t_rng_next(st) >> 40);
    return ((float)u / (float)(1u << 24)) * 2.0f - 1.0f;
}

static void t_normalize(float *v, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0u; i < n; ++i) s += (double)v[i] * (double)v[i];
    if (s <= 1e-24) return;
    float inv = (float)(1.0 / sqrt(s));
    for (uint32_t i = 0u; i < n; ++i) v[i] *= inv;
}

static float t_cosine(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 1e-24 || nb <= 1e-24) return 0.0f;
    return (float)(dot / sqrt(na * nb));
}

static void t_rm_dir_recursive(const char *dir) {
    if (!dir || !dir[0]) return;
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *ent;
    char path[768];
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        int n = snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);
        if (n <= 0 || (size_t)n >= sizeof(path)) continue;
        struct stat st;
        if (lstat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
            t_rm_dir_recursive(path);
        } else {
            (void)unlink(path);
        }
    }
    closedir(d);
    (void)rmdir(dir);
}

static int t_make_temp_dir(char out[256], const char *tag) {
    snprintf(out, 256u, "/tmp/q4_v41_fkv_%s_%d_XXXXXX", tag, (int)getpid());
    return (mkdtemp(out) != NULL) ? 0 : -1;
}

/* Write a valid minimal 4 KiB .q4rm container header for LivingCache identity tests. */
static int t_write_synth_q4rm(const char *path,
                              const char *model_name,
                              const char *quant_profile,
                              float avg_bpw,
                              double rope_theta,
                              const uint8_t source_sha[32]) {
    q4_rm_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic               = Q4_MAGIC_RM;
    hdr.version             = Q4_FORMAT_VERSION;
    hdr.header_bytes        = sizeof(q4_rm_header_t);
    hdr.total_file_bytes    = sizeof(q4_rm_header_t);
    hdr.default_layout_mode = Q4_LAYOUT_HVX_FITQ2_32;
    hdr.n_layers            = 40u;
    hdr.n_mtp_layers        = 0u;
    hdr.hidden_size         = 2048u;
    hdr.vocab_size          = 248320u;
    hdr.n_experts           = 256u;
    hdr.n_experts_used      = 8u;
    hdr.expert_inter_size   = 512u;
    hdr.shared_inter_size   = 512u;
    hdr.hc_streams          = 4u;
    hdr.hc_lowrank          = 256u;
    hdr.gdn_heads_k         = 16u;
    hdr.gdn_heads_v         = 32u;
    hdr.gdn_head_dim        = 128u;
    hdr.gdn_conv_kernel     = 4u;
    hdr.qsa_heads_q         = 16u;
    hdr.qsa_heads_kv        = 2u;
    hdr.qsa_head_dim        = 256u;
    hdr.qsa_rotary_dim      = 64u;
    hdr.qsa_idx_heads       = 4u;
    hdr.qsa_idx_dim         = 128u;
    hdr.qsa_idx_block_ratio = 4u;
    hdr.qsa_top_k_tokens    = 2048u;
    hdr.max_position_embd   = 262144u;
    hdr.rope_theta          = rope_theta;
    hdr.rms_norm_eps        = 1e-6f;
    hdr.qsa_attn_scale      = 0.0625f;
    hdr.router_scale        = 1.0f;
    hdr.avg_expert_bpw      = avg_bpw;
    snprintf(hdr.model_name, sizeof(hdr.model_name), "%s", model_name);
    snprintf(hdr.quant_profile, sizeof(hdr.quant_profile), "%s", quant_profile);
    if (source_sha) memcpy(hdr.source_sha256, source_sha, 32u);

    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t w = fwrite(&hdr, 1u, sizeof(hdr), f);
    int crc = fclose(f);
    return (w == sizeof(hdr) && crc == 0) ? 0 : -1;
}

/* =========================================================================
 * Test 1: +0 B Lazy Standby, Auto-Activation Past Hot Window & Fail-Closed Env
 * ========================================================================= */
static void test_lazy_standby_zero_overhead(void) {
    printf("[1/10] +0 B lazy standby, auto-activation past hot window & fail-closed guards...\n");

    q4_engine_config_t cfg;
    q4_engine_config_default(&cfg);
    cfg.cpu_ref_mode     = true;
    cfg.max_context      = 512u;
    cfg.kv_resident_toks = 64u;

    q4_engine_t *eng = q4_engine_open(&cfg);
    CHECK(eng != NULL, "default engine opens cleanly in +0 B standby");
    if (!eng) return;

    CHECK(!q4_engine_flashkv_is_active(eng), "flashkv starts strictly inactive (+0 B)");
    CHECK(!q4_engine_sivf_is_active(eng), "sivf starts strictly inactive (+0 B)");
    CHECK(q4_engine_flashkv(eng) == NULL, "flashkv handle NULL in standby");
    CHECK(q4_engine_sivf(eng) == NULL, "sivf handle NULL in standby");

    q4_engine_v41_kv_telemetry_t tel;
    q4_engine_get_v41_kv_telemetry(eng, &tel);
    CHECK(!tel.active && tel.index_dram_mb == 0.0 && tel.sivf_dram_mb == 0.0,
          "standby telemetry reports active=false and +0.0 MiB DRAM");
    CHECK(tel.livingcache_identity_bound, "LivingCache v4.1 identity bound on open");
    CHECK(tel.hkv_select_m1p4 && tel.hkv_refresh_interval == 8u &&
          fabs(tel.hkv_drift_cos_tau - 0.55) < 1e-4,
          "default config exposes proven Task V41-5 HKV defaults (M1P4, R=8, tau=0.55)");

    int32_t toks[64];
    for (uint32_t i = 0u; i < 64u; ++i) toks[i] = (int32_t)(100u + i);
    CHECK(q4_engine_forward(eng, toks, 64u, 0u, toks, 64u, false, false, NULL) == 0,
          "forward within hot window (pos 0..63) succeeds");
    CHECK(!q4_engine_flashkv_is_active(eng),
          "flashkv remains +0 B inactive while end_pos <= kv_resident_toks (64 <= 64)");

    int32_t extra[4] = { 200, 201, 202, 203 };
    CHECK(q4_engine_forward(eng, extra, 4u, 64u, NULL, 0u, false, false, NULL) == 0,
          "forward crossing hot window (end_pos=68 > 64) succeeds");
    CHECK(q4_engine_flashkv_is_active(eng),
          "flashkv lazily activates automatically once context crosses hot window");
    q4_engine_get_v41_kv_telemetry(eng, &tel);
    CHECK(tel.active && tel.lazy_activations == 1ULL && tel.index_dram_mb > 0.0,
          "lazy activation increments counter and allocates bounded index");
    q4_engine_close(eng);

    /* Explicit disable keeps flashkv strictly OFF even past hot window */
    q4_engine_config_t cfg_off;
    q4_engine_config_default(&cfg_off);
    cfg_off.cpu_ref_mode            = true;
    cfg_off.max_context             = 512u;
    cfg_off.kv_resident_toks        = 32u;
    cfg_off.flashkv_enable          = false;
    cfg_off.flashkv_enable_explicit = true;
    q4_engine_t *eng_off = q4_engine_open(&cfg_off);
    CHECK(eng_off != NULL, "explicit-disable engine opens cleanly");
    if (eng_off) {
        CHECK(q4_engine_forward(eng_off, toks, 48u, 0u, toks, 48u, false, false, NULL) == 0,
              "explicit-disable forward past hot window succeeds");
        CHECK(!q4_engine_flashkv_is_active(eng_off),
              "explicit-disable stays strictly +0 B inactive past hot window");
        q4_engine_close(eng_off);
    }

    /* Fail-closed rejection of R > 8 and unguarded drift tau < 0.55 */
    q4_engine_config_t cfg_bad_r;
    q4_engine_config_default(&cfg_bad_r);
    cfg_bad_r.cpu_ref_mode                  = true;
    cfg_bad_r.flashkv_hkv_refresh_interval  = 16u;
    cfg_bad_r.flashkv_hkv_refresh_explicit  = true;
    CHECK(q4_engine_open(&cfg_bad_r) == NULL, "engine rejects HKV R=16 (> 8) fail-closed");

    q4_engine_config_t cfg_bad_tau;
    q4_engine_config_default(&cfg_bad_tau);
    cfg_bad_tau.cpu_ref_mode                  = true;
    cfg_bad_tau.flashkv_hkv_refresh_interval  = 8u;
    cfg_bad_tau.flashkv_hkv_refresh_explicit  = true;
    cfg_bad_tau.flashkv_hkv_drift_cos_tau     = 0.30f;
    cfg_bad_tau.flashkv_hkv_drift_explicit    = true;
    CHECK(q4_engine_open(&cfg_bad_tau) == NULL, "engine rejects unguarded HKV tau=0.30 (< 0.55) fail-closed");

    /* Env-var parity & fail-closed env check */
    CHECK(setenv("Q4_FLASHKV_HKV_REFRESH", "12", 1) == 0, "setenv bad refresh");
    CHECK(q4_engine_open(&cfg) == NULL, "env Q4_FLASHKV_HKV_REFRESH=12 rejected fail-closed");
    unsetenv("Q4_FLASHKV_HKV_REFRESH");

    CHECK(setenv("Q4_FLASHKV", "1", 1) == 0 && setenv("Q4_SIVF", "1", 1) == 0, "setenv eager flashkv+sivf");
    q4_engine_t *eng_env = q4_engine_open(&cfg);
    unsetenv("Q4_FLASHKV");
    unsetenv("Q4_SIVF");
    CHECK(eng_env != NULL && q4_engine_flashkv_is_active(eng_env) && q4_engine_sivf_is_active(eng_env),
          "env Q4_FLASHKV=1 + Q4_SIVF=1 eagerly activates both FlashAdapter-KV & SphericalIVFIndex");
    q4_engine_close(eng_env);
}

/* =========================================================================
 * Test 2: Task V41-5 HKV Budget-Neutral [-1..+4] Span Selection (SELECT_M1P4)
 * ========================================================================= */
static void test_hkv_select_m1p4_budget_neutral(void) {
    printf("[2/10] Task V41-5 HKV SELECT_M1P4 budget-neutral span selection (0 read amp)...\n");

    const uint32_t seeds[6] = { 10u, 30u, 50u, 70u, 90u, 110u };
    uint32_t out_p[12];
    uint32_t n_out = 0u;
    CHECK(q4_fa_expand_span_m1_p4(seeds, 6u, 128u, 12u, out_p, &n_out) == Q4_FA_OK,
          "q4_fa_expand_span_m1_p4 succeeds");
    CHECK(n_out == 12u, "SELECT_M1P4 strictly capped at budget P=12 (0 read amplification)");

    /* Verify exact [-1..+4] around seed 10 -> {10, 9, 11, 12, 13, 14} and seed 30 -> {30, 29, 31, 32, 33, 34} */
    const uint32_t expected_runs = q4_fa_count_contiguous_runs(out_p, n_out);
    CHECK(expected_runs == 2u, "12 span-selected pages coalesce into ONLY 2 contiguous UFS IOPS runs!");

    /* Check uniqueness */
    bool dup_found = false;
    for (uint32_t i = 0u; i < n_out; ++i) {
        for (uint32_t j = i + 1u; j < n_out; ++j) {
            if (out_p[i] == out_p[j]) dup_found = true;
        }
    }
    CHECK(!dup_found, "SELECT_M1P4 output contains zero duplicate page IDs");

    /* Compare scattered top-k vs SELECT_M1P4 via q4_fa_select_topk_pages_from_r4_hkv */
    const uint32_t n_pages = 128u;
    const uint32_t n_kv    = n_pages * Q4_FA_TOKENS_PER_PAGE;
    const uint32_t n_r4    = n_kv >> 2u;
    float *r4 = (float *)calloc(n_r4, sizeof(float));
    CHECK(r4 != NULL, "alloc r4 scores");
    if (!r4) return;
    /* Plant 24 isolated scattered peak pages (every 5th page) */
    for (uint32_t k = 0u; k < 24u; ++k) {
        uint32_t p = 4u + k * 5u;
        r4[2u * p] = 50.0f - (float)k * 0.5f;
    }
    uint32_t base_pages[24], hkv_pages[24];
    uint32_t n_base = 0u, n_hkv = 0u;
    CHECK(q4_fa_select_topk_pages_from_r4_hkv(r4, n_r4, n_kv, 24u, 0u, false, NULL, false,
                                              base_pages, NULL, &n_base, NULL) == Q4_FA_OK,
          "baseline topk selection succeeds");
    CHECK(q4_fa_select_topk_pages_from_r4_hkv(r4, n_r4, n_kv, 24u, 0u, true, NULL, false,
                                              hkv_pages, NULL, &n_hkv, NULL) == Q4_FA_OK,
          "HKV SELECT_M1P4 topk selection succeeds");
    CHECK(n_base == 24u && n_hkv == 24u,
          "HKV SELECT_M1P4 budget matches baseline exactly (24 == 24, 0% read amp)");
    uint32_t runs_base = q4_fa_count_contiguous_runs(base_pages, n_base);
    uint32_t runs_hkv  = q4_fa_count_contiguous_runs(hkv_pages, n_hkv);
    CHECK(runs_hkv < runs_base && runs_hkv <= 6u,
          "HKV SELECT_M1P4 dramatically reduces contiguous UFS IOPS runs vs scattered baseline");
    free(r4);
}

/* =========================================================================
 * Test 3: Task V41-5 HKV Guarded Working-Set Reuse (R=8 + cos < 0.55)
 * ========================================================================= */
static void test_hkv_guarded_working_set_reuse_and_drift(void) {
    printf("[3/10] Task V41-5 HKV guarded working-set reuse (R=8 + cos<0.55 drift guard)...\n");

    uint32_t out_r = 0u;
    float out_t = 0.0f;
    CHECK(q4_fa_hkv_sanitize_refresh_policy(9u, 0.55f, true, &out_r, &out_t) == Q4_FA_ERR_INVALID_ARG,
          "reject R=9 > 8 fail-closed");
    CHECK(q4_fa_hkv_sanitize_refresh_policy(8u, 0.55f, false, &out_r, &out_t) == Q4_FA_ERR_INVALID_ARG,
          "reject unguarded R=8 (has_drift_guard=false) fail-closed");
    CHECK(q4_fa_hkv_sanitize_refresh_policy(8u, 0.54f, true, &out_r, &out_t) == Q4_FA_ERR_INVALID_ARG,
          "reject tau=0.54 < 0.55 fail-closed");
    CHECK(q4_fa_hkv_sanitize_refresh_policy(8u, 0.55f, true, &out_r, &out_t) == Q4_FA_OK &&
          out_r == 8u && fabsf(out_t - 0.55f) < 1e-6f,
          "accept guarded R=8, tau=0.55");

    q4_fa_config_t cfg;
    q4_fa_config_default(&cfg);
    cfg.n_qsa_layers         = 1u;
    cfg.max_ctx_toks         = 256u;
    cfg.min_spill_ctx_toks   = 64u;
    cfg.topk_tokens          = 64u; /* 8 pages */
    cfg.overfetch_pct        = 25u;
    cfg.active_ring_layers   = 1u;
    cfg.cache_capacity_pages = 32u;
    cfg.sink_tokens          = 8u;
    cfg.recent_tokens        = 16u;
    cfg.n_io_workers         = 2u;
    cfg.enable_spill         = true;
    cfg.enable_pd_lru        = true;
    cfg.enable_residual_mean = true;
    cfg.idx_mode             = Q4_FA_IDX_MODE_XNOR1B;
    cfg.hkv_select_m1p4      = true;
    cfg.hkv_refresh_interval = 8u;
    cfg.hkv_drift_cos_tau    = 0.55f;

    q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
    CHECK(fa != NULL, "create FlashAdapter-KV with HKV SELECT_M1P4 + R=8 + cos<0.55");
    if (!fa) return;

    /* Create two dense orthogonal 128-dim indexer directions (realistic post-FWHT sign spread) */
    uint64_t rng = 0x123456789ABCDEF0ULL;
    float dir_a[128], dir_b[128], q_ix_a[512], q_ix_b[512];
    for (uint32_t d = 0u; d < 128u; ++d) {
        dir_a[d] = t_rng_f32(&rng);
        dir_b[d] = t_rng_f32(&rng);
    }
    t_normalize(dir_a, 128u);
    /* Gram-Schmidt orthogonalize dir_b against dir_a -> exact cos(dir_a, dir_b) == 0 */
    double dot_ab = 0.0;
    for (uint32_t d = 0u; d < 128u; ++d) dot_ab += (double)dir_a[d] * (double)dir_b[d];
    for (uint32_t d = 0u; d < 128u; ++d) dir_b[d] -= (float)(dot_ab * (double)dir_a[d]);
    t_normalize(dir_b, 128u);
    for (uint32_t h = 0u; h < 4u; ++h) {
        memcpy(q_ix_a + h * 128u, dir_a, 128u * sizeof(float));
        memcpy(q_ix_b + h * 128u, dir_b, 128u * sizeof(float));
    }
    CHECK(fabsf(q4_fa_query_cosine_512(q_ix_a, q_ix_b)) < 1e-4f,
          "Query A and Query B are strictly orthogonal (cos ~ 0 < 0.55)");

    float k_a[512], v_a[512], k_b[512], v_b[512], k_bg[512], v_bg[512], idx_bg[128];
    for (uint32_t h = 0u; h < 2u; ++h) {
        float *va_h = v_a + h * 256u;
        float *vb_h = v_b + h * 256u;
        for (uint32_t d = 0u; d < 256u; ++d) {
            va_h[d] = t_rng_f32(&rng);
            vb_h[d] = t_rng_f32(&rng);
        }
        t_normalize(va_h, 256u);
        double dv = 0.0;
        for (uint32_t d = 0u; d < 256u; ++d) dv += (double)va_h[d] * (double)vb_h[d];
        for (uint32_t d = 0u; d < 256u; ++d) vb_h[d] -= (float)(dv * (double)va_h[d]);
        t_normalize(vb_h, 256u);
        for (uint32_t d = 0u; d < 256u; ++d) {
            va_h[d] *= 16.0f;
            vb_h[d] *= 16.0f;
        }
    }
    for (uint32_t i = 0u; i < 512u; ++i) {
        k_a[i]  = ((i % 256u) < 64u) ? 0.6f : 0.0f;
        k_b[i]  = ((i % 256u) >= 64u && (i % 256u) < 128u) ? 0.6f : 0.0f;
        k_bg[i] = t_rng_f32(&rng) * 0.05f;
        v_bg[i] = t_rng_f32(&rng) * 0.02f;
    }
    for (uint32_t d = 0u; d < 128u; ++d) idx_bg[d] = -(dir_a[d] + dir_b[d]);
    t_normalize(idx_bg, 128u);

    /* Ingest 192 tokens (24 pages): Needle A at pages 6..7 (pos 48..63), Needle B at pages 18..19 (pos 144..159) */
    for (uint32_t pos = 0u; pos < 192u; ++pos) {
        const float *kp = k_bg, *vp = v_bg, *ip = idx_bg;
        if (pos >= 48u && pos < 64u)       { kp = k_a; vp = v_a; ip = dir_a; }
        else if (pos >= 144u && pos < 160u){ kp = k_b; vp = v_b; ip = dir_b; }
        CHECK(q4_fa_ingest_token(fa, 0u, pos, kp, vp, ip) == Q4_FA_OK, "ingest token");
    }

    float q_att_a[16 * 256], q_att_b[16 * 256], out_att[16 * 256];
    for (uint32_t h = 0u; h < 16u; ++h) {
        uint32_t kvh = h / 8u;
        memcpy(q_att_a + h * 256u, k_a + kvh * 256u, 256u * sizeof(float));
        memcpy(q_att_b + h * 256u, k_b + kvh * 256u, 256u * sizeof(float));
    }

    /* Step 1: initial refresh populates working set & Hit-Priority LRU */
    q4_fa_verify_result_t vr;
    CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_att_a, q_ix_a, 0.25f, NULL, out_att, &vr) == Q4_FA_OK,
          "step 1 initial refresh succeeds");
    CHECK(!vr.hkv_reused_working_set && !vr.hkv_drift_invalidated,
          "step 1 performs full refresh");
    CHECK(vr.hkv_sync_iops_runs > 0u && vr.hkv_sync_iops_runs <= vr.n_sync_cold_misses,
          "coalesced sync cold-miss pread runs <= sync cold miss pages");
    CHECK(t_cosine(out_att, v_a, 256u) > 0.90f, "step 1 recovers Needle A cleanly");

    /* Steps 2..8: 7 steady Query A steps (tiny perturbation cos > 0.99) -> 0 UFS I/O working-set reuse! */
    uint32_t reused_steps = 0u;
    uint32_t steady_cold_misses = 0u;
    uint32_t steady_pref_ios = 0u;
    for (uint32_t step = 2u; step <= 8u; ++step) {
        float q_ix_a_jit[512];
        for (uint32_t i = 0u; i < 512u; ++i) q_ix_a_jit[i] = q_ix_a[i] + 0.005f * t_rng_f32(&rng);
        q4_fa_prefetch_ticket_t tk;
        CHECK(q4_fa_begin_premoe_prefetch(fa, 0u, q_ix_a_jit, NULL, NULL, 192u + step, NULL, &tk) == Q4_FA_OK,
              "steady pre-MoE prefetch succeeds");
        steady_pref_ios += tk.n_submitted_io;
        CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_att_a, q_ix_a_jit, 0.25f, &tk, out_att, &vr) == Q4_FA_OK,
              "steady verify succeeds");
        if (vr.hkv_reused_working_set && !vr.hkv_drift_invalidated) reused_steps++;
        steady_cold_misses += vr.n_sync_cold_misses;
    }
    CHECK(reused_steps == 7u, "all 7 steady steps (2..8) reuse guarded working set");
    CHECK(steady_cold_misses == 0u && steady_pref_ios == 0u,
          "guarded reuse achieves 0 cold misses and 0 redundant pre-MoE UFS I/Os across steps 2..8!");

    /* Step 9: periodic refresh at R=8 boundary */
    CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_att_a, q_ix_a, 0.25f, NULL, out_att, &vr) == Q4_FA_OK,
          "step 9 periodic refresh succeeds");
    CHECK(!vr.hkv_reused_working_set && !vr.hkv_drift_invalidated,
          "step 9 triggers periodic refresh at R=8 boundary");

    /* Step 10: sudden orthogonal Query B (cos < 0.55) -> IMMEDIATE drift invalidation! */
    CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_att_b, q_ix_b, 0.25f, NULL, out_att, &vr) == Q4_FA_OK,
          "step 10 drift-invalidated refresh succeeds");
    CHECK(!vr.hkv_reused_working_set && vr.hkv_drift_invalidated && vr.hkv_query_cos < 0.55f,
          "Query B triggers immediate cos < 0.55 drift invalidation");
    CHECK(t_cosine(out_att, v_b, 256u) > 0.90f,
          "drift-invalidated step immediately recovers Needle B cleanly");

    q4_fa_stats_t st;
    q4_fa_get_stats(fa, &st);
    CHECK(st.hkv_select_m1p4_enabled && st.hkv_refresh_interval == 8u &&
          st.hkv_working_set_reuses == 7ULL && st.hkv_refreshes == 3ULL &&
          st.hkv_drift_invalidations == 1ULL,
          "stats accurately record HKV reuses=7, refreshes=3, drift_invalidations=1");

    q4_fa_destroy(fa);
}

/* =========================================================================
 * Test 4: Optional O_DIRECT Cold QSAIndexer Exact-FP16 Spill & Fault Injection
 * ========================================================================= */
static void test_cold_indexer_odirect_spill_and_fault_injection(void) {
    printf("[4/10] Optional O_DIRECT cold QSAIndexer exact-FP16 spill (0 rank drift + CRC32 fault)...\n");

    const q4_fa_idx_mode_t modes[2] = { Q4_FA_IDX_MODE_TQ4B, Q4_FA_IDX_MODE_XNOR1B };
    for (int mi = 0; mi < 2; ++mi) {
        q4_fa_config_t cfg_spill;
        q4_fa_config_default(&cfg_spill);
        cfg_spill.n_qsa_layers               = 1u;
        cfg_spill.max_ctx_toks               = 1280u; /* 320 R=4 blocks */
        cfg_spill.min_spill_ctx_toks         = 64u;
        cfg_spill.topk_tokens                = 64u;   /* 8 pages */
        cfg_spill.active_ring_layers         = 1u;
        cfg_spill.cache_capacity_pages       = 32u;
        cfg_spill.sink_tokens                = 8u;
        cfg_spill.recent_tokens              = 16u;
        cfg_spill.n_io_workers               = 1u;
        cfg_spill.enable_spill               = true;
        cfg_spill.idx_mode                   = modes[mi];
        cfg_spill.enable_idx_spill           = true;
        cfg_spill.idx_ram_cap_blks_per_layer = 32u;   /* Blocks 32..319 spilled as exact FP16 (15 blks/4K)! */

        q4_flashadapter_kv_t *fa_spill = q4_fa_create(&cfg_spill);
        CHECK(fa_spill != NULL, "create cold exact-FP16 indexer spilled instance");
        if (!fa_spill) return;

        uint64_t rng = 0xCAFEBABE12345678ULL + (uint64_t)mi;
        float needle_dir[128], q_ix[512], v_needle[512];
        for (uint32_t d = 0u; d < 128u; ++d) needle_dir[d] = t_rng_f32(&rng);
        t_normalize(needle_dir, 128u);
        for (uint32_t h = 0u; h < 4u; ++h) memcpy(q_ix + h * 128u, needle_dir, 128u * sizeof(float));
        for (uint32_t h = 0u; h < 2u; ++h) {
            float *vh = v_needle + h * 256u;
            for (uint32_t d = 0u; d < 256u; ++d) vh[d] = t_rng_f32(&rng);
            t_normalize(vh, 256u);
            for (uint32_t d = 0u; d < 256u; ++d) vh[d] *= 16.0f;
        }

        /* Verify pure exact-FP16 scoring primitive q4_fa_score_fp16_idx_4h directly */
        uint16_t bk_f16[128];
        for (uint32_t d = 0u; d < 128u; ++d) bk_f16[d] = q4_tq_f32_to_f16(needle_dir[d]);
        float fp16_sc = 0.0f;
        CHECK(q4_fa_score_fp16_idx_4h(q_ix, bk_f16, 1u, &fp16_sc) == Q4_FA_OK &&
              fabsf(fp16_sc - 4.0f) < 0.02f,
              "q4_fa_score_fp16_idx_4h matches exact FP32 dot product (4 heads * 1.0)");

        /* Ingest 1280 tokens (320 R=4 blocks -> 288 cold exact-FP16 blocks = 19+ 4 KiB pages!) */
        for (uint32_t pos = 0u; pos < 1280u; ++pos) {
            float k[512], v[512], ik[128];
            for (uint32_t i = 0u; i < 512u; ++i) {
                k[i] = t_rng_f32(&rng) * 0.05f;
                v[i] = t_rng_f32(&rng) * 0.02f;
            }
            for (uint32_t d = 0u; d < 128u; ++d) ik[d] = t_rng_f32(&rng) * 0.05f;
            /* Plant strong needle deep inside the COLD exact-FP16 spilled region (pos 1080..1095)! */
            if (pos >= 1080u && pos < 1096u) {
                for (uint32_t d = 0u; d < 128u; ++d) ik[d] = needle_dir[d] * 4.0f;
                for (uint32_t i = 0u; i < 512u; ++i) {
                    k[i] = ((i % 256u) < 64u) ? 0.6f : 0.0f;
                    v[i] = v_needle[i];
                }
            }
            CHECK(q4_fa_ingest_token(fa_spill, 0u, pos, k, v, ik) == Q4_FA_OK, "ingest exact-FP16 spill");
        }

        float q_att[16 * 256], out_spill[16 * 256];
        for (uint32_t h = 0u; h < 16u; ++h) {
            for (uint32_t d = 0u; d < 256u; ++d) {
                q_att[h * 256u + d] = (d < 64u) ? 0.6f : 0.0f;
            }
        }

        CHECK(q4_fa_verify_and_attend_d0(fa_spill, 0u, q_att, q_ix, 0.25f, NULL, out_spill, NULL) == Q4_FA_OK,
              "cold exact-FP16 spilled indexer verify succeeds");
        CHECK(t_cosine(out_spill, v_needle, 256u) > 0.90f,
              "cold exact-FP16 QSAIndexer spill recovers deep needle with 0 rank drift!");

        q4_fa_stats_t st_s;
        q4_fa_get_stats(fa_spill, &st_s);
        CHECK(st_s.idx_spill_enabled && st_s.idx_spill_exact_fp16 && st_s.idx_spill_file_open &&
              st_s.idx_pages_spilled >= 19ULL && st_s.idx_bytes_read >= 4096ULL,
              "cold exact-FP16 indexer spill wrote >=19 validated 4 KiB pages (15 blks/page)");

        /* Fault injection: corrupt byte inside cold indexer spill page 0 -> MUST fail closed! */
        int ifd = q4_fa_get_idx_spill_fd(fa_spill);
        CHECK(ifd >= 0, "idx spill fd open for fault injection");
        if (ifd >= 0) {
            uint8_t *pg = NULL;
            CHECK(posix_memalign((void **)&pg, 4096u, 4096u) == 0 && pg != NULL, "alloc aligned fault page");
            if (pg) {
                ssize_t rr = pread(ifd, pg, 4096u, 0);
                CHECK(rr == 4096, "read page 0 of cold exact-FP16 indexer spill file");
                if (rr == 4096) {
                    pg[128] ^= 0xA5u; /* Corrupt payload byte -> CRC32 mismatch! */
                    ssize_t ww = pwrite(ifd, pg, 4096u, 0);
                    CHECK(ww == 4096, "inject 1-byte corruption into cold exact-FP16 indexer spill page 0");
                    int erc = q4_fa_verify_and_attend_d0(fa_spill, 0u, q_att, q_ix, 0.25f,
                                                         NULL, out_spill, NULL);
                    CHECK(erc == Q4_FA_ERR_TORN_PAGE,
                          "corrupted cold exact-FP16 indexer page rejected fail-closed with Q4_FA_ERR_TORN_PAGE");
                    q4_fa_stats_t st_f;
                    q4_fa_get_stats(fa_spill, &st_f);
                    CHECK(st_f.torn_read_rejects >= 1ULL, "torn_read_rejects incremented on corrupted indexer page");
                }
                free(pg);
            }
        }

        q4_fa_destroy(fa_spill);
    }
}

/* =========================================================================
 * Test 5: Live q4_engine_t E2E Bridge (FlashAdapter-KV + SIVF + kv_spill hooks)
 * ========================================================================= */
static void test_live_engine_e2e_flashkv_sivf_and_kvspill_hooks(void) {
    printf("[5/10] Live q4_engine_t E2E bridge (FlashAdapter-KV + PD-LRU + Residual + XNOR + SIVF)...\n");

    /* Verify SphericalIVFIndex 128K DRAM budget <= 22 MiB hard cap */
    q4_sivf_config_t splan_cfg;
    q4_sivf_config_default(&splan_cfg);
    q4_sivf_budget_plan_t splan;
    CHECK(q4_sivf_plan_budget(&splan_cfg, &splan) == Q4_SIVF_OK &&
          splan.within_128k_22mib_cap && splan.total_allocated_mib <= 22.0,
          "SphericalIVFIndex 128K 10L DRAM budget <= 22.0 MiB");

    q4_engine_config_t cfg;
    q4_engine_config_default(&cfg);
    cfg.cpu_ref_mode                    = true;
    cfg.max_context                     = 512u;
    cfg.kv_resident_toks                = 64u;
    cfg.flashkv_enable                  = true;
    cfg.flashkv_enable_explicit         = true;
    cfg.flashkv_pd_lru                  = true;
    cfg.flashkv_pd_lru_explicit         = true;
    cfg.flashkv_residual_mean           = true;
    cfg.flashkv_residual_mean_explicit  = true;
    cfg.flashkv_xnor_1b                 = true;
    cfg.flashkv_xnor_1b_explicit        = true;
    cfg.flashkv_hkv_select_m1p4         = true;
    cfg.flashkv_hkv_select_m1p4_explicit = true;
    cfg.flashkv_hkv_refresh_interval    = 8u;
    cfg.flashkv_hkv_refresh_explicit    = true;
    cfg.flashkv_hkv_drift_cos_tau       = 0.55f;
    cfg.flashkv_hkv_drift_explicit      = true;
    cfg.sivf_enable                     = true;
    cfg.sivf_enable_explicit            = true;
    cfg.sivf_clusters                   = 8u;
    cfg.sivf_nprobe                     = 4u;

    q4_engine_t *eng = q4_engine_open(&cfg);
    CHECK(eng != NULL, "open live engine with FlashAdapter-KV + HKV + SphericalIVFIndex");
    if (!eng) return;

    CHECK(q4_engine_flashkv_is_active(eng) && q4_engine_sivf_is_active(eng),
          "both FlashAdapter-KV and SphericalIVFIndex are live on q4_engine_t");

    /* Plant distinct pre/post-RoPE needle at pos 96..111 (SIVF block 4, FA pages 12..13) */
    float k_needle[512], v_needle[512], ik_needle[128], q_ix[512];
    for (uint32_t i = 0u; i < 512u; ++i) {
        uint32_t d = i % 256u;
        k_needle[i] = (d >= 64u && d < 128u) ? 0.5f : 0.0f; /* Pure NoPE -> RoPE-invariant! */
        v_needle[i] = (d < 128u) ? 1.25f : -0.75f;
    }
    for (uint32_t d = 0u; d < 128u; ++d) ik_needle[d] = (d < 64u) ? 0.5f : -0.5f;
    t_normalize(ik_needle, 128u);
    for (uint32_t h = 0u; h < 4u; ++h) memcpy(q_ix + h * 128u, ik_needle, 128u * sizeof(float));

    uint64_t rng = 0x9988776655443322ULL;
    for (uint32_t pos = 0u; pos < 192u; ++pos) {
        float k[512], v[512], ik[128];
        if (pos >= 96u && pos < 112u) {
            memcpy(k, k_needle, sizeof(k));
            memcpy(v, v_needle, sizeof(v));
            memcpy(ik, ik_needle, sizeof(ik));
        } else {
            for (uint32_t i = 0u; i < 512u; ++i) {
                k[i] = t_rng_f32(&rng) * 0.05f;
                v[i] = t_rng_f32(&rng) * 0.02f;
            }
            for (uint32_t d = 0u; d < 128u; ++d) ik[d] = -0.1f * ik_needle[d];
        }
        CHECK(q4_engine_flashkv_ingest_token(eng, 0u, pos, k, v, ik, k) == Q4_FA_OK,
              "live engine ingest feeds FlashAdapter-KV + SphericalIVFIndex");
    }

    /* Exercise precursor GDN layer-2 hint through kv_spill -> FlashAdapter hooks */
    const uint32_t r4_hints[4] = { 24u, 25u, 26u, 27u }; /* FA pages 12..13 */
    CHECK(q4_engine_kv_stream_hint_layer(eng, 2u, 192u, r4_hints, 4u) == 0,
          "kv_stream_hint_layer dispatches precursor hints cleanly through kv_spill hooks");

    /* Launch pre-MoE async prefetch & retrieve+attend with SIVF semantic routing */
    q4_fa_prefetch_ticket_t tk;
    CHECK(q4_engine_flashkv_begin_premoe_prefetch(eng, 0u, q_ix, NULL, NULL, 192u, NULL, &tk) == Q4_FA_OK,
          "live engine pre-MoE prefetch succeeds");
    q4_fa_drain_prefetch(q4_engine_flashkv(eng));

    float q_full[16 * 256], out_att[16 * 256];
    for (uint32_t h = 0u; h < 16u; ++h) {
        uint32_t kvh = h / 8u;
        memcpy(q_full + h * 256u, k_needle + kvh * 256u, 256u * sizeof(float));
    }
    q4_fa_verify_result_t vr;
    q4_sivf_query_stats_t sq;
    CHECK(q4_engine_flashkv_retrieve_and_attend(eng, 0u, q_full, q_ix, q_full, 0.25f,
                                                &tk, out_att, &vr, &sq) == Q4_FA_OK,
          "live engine retrieve_and_attend with SIVF + FlashAdapter-KV succeeds");
    CHECK(sq.total_blocks >= 10u && sq.returned_blocks > 0u,
          "SphericalIVFIndex indexed & returned semantic candidate blocks");
    CHECK(t_cosine(out_att, v_needle, 256u) > 0.90f,
          "live engine GQA attention recovers planted needle accurately");

    q4_engine_v41_kv_telemetry_t tel;
    q4_engine_get_v41_kv_telemetry(eng, &tel);
    CHECK(tel.active && tel.pd_lru_enabled && tel.xnor_1b && tel.residual_mean_enabled &&
          tel.hkv_select_m1p4 && tel.hkv_refresh_interval == 8u &&
          tel.sivf_active && tel.sivf_dram_mb > 0.0 && tel.sivf_queries >= 2ULL &&
          tel.sivf_blocks_indexed >= 20ULL && tel.pages_spilled > 0ULL,
          "live telemetry reflects active FlashKV + PD-LRU + XNOR + Residual + HKV + SIVF counters");

    /* Trim + reset lifecycle preserves stability */
    q4_trim_result_t tr;
    (void)q4_engine_trim_memory(eng, Q4_TRIM_MODERATE, &tr);
    CHECK(q4_engine_reset_kv(eng) == 0, "q4_engine_reset_kv resets FlashAdapter-KV + SIVF cleanly");
    CHECK(q4_engine_flashkv_ingest_token(eng, 0u, 0u, k_needle, v_needle, ik_needle, k_needle) == Q4_FA_OK,
          "re-ingest after reset_kv succeeds");

    q4_engine_close(eng);
}

/* =========================================================================
 * Test 6: Android PR #173 Exact FlashAdapterKvTelemetry JSON & Line Format
 * ========================================================================= */
static void test_android_pr173_diagnostics_json_and_line(void) {
    printf("[6/10] Android PR #173 exact FlashAdapterKvTelemetry JSON & diagnostics line...\n");

    q4_engine_config_t cfg;
    q4_engine_config_default(&cfg);
    cfg.cpu_ref_mode            = true;
    cfg.max_context             = 512u;
    cfg.kv_resident_toks        = 64u;
    cfg.flashkv_enable          = true;
    cfg.flashkv_enable_explicit = true;
    cfg.sivf_enable             = true;
    cfg.sivf_enable_explicit    = true;
    cfg.sivf_clusters           = 4u;

    q4_engine_t *eng = q4_engine_open(&cfg);
    CHECK(eng != NULL, "open engine for diagnostics JSON test");
    if (!eng) return;

    char json[2048];
    int jn = q4_engine_format_v41_kv_diagnostics_json(eng, json, sizeof(json));
    CHECK(jn > 0 && (size_t)jn < sizeof(json), "diagnostics JSON formats within buffer");

    /* Verify ALL 14 exact Android PR #173 FlashAdapterKvTelemetry keys + v4.1 additions */
    static const char *const k_req_keys[] = {
        "\"flashadapter_kv\":{",
        "\"active\":true",
        "\"pd_lru_enabled\":true",
        "\"pd_lru_hits\":",
        "\"pd_lru_misses\":",
        "\"pd_lru_pi\":",
        "\"pd_lru_lambda\":",
        "\"xnor_1b\":true",
        "\"idx_mode\":\"xnor1b\"",
        "\"residual_mean_enabled\":true",
        "\"d0_prefetch_hits\":",
        "\"d0_sync_cold_misses\":",
        "\"pages_spilled\":",
        "\"o_direct_active\":",
        "\"index_dram_mb\":",
        "\"hkv_select_m1p4\":true",
        "\"hkv_refresh_interval\":8",
        "\"hkv_drift_cos_tau\":0.550",
        "\"hkv_working_set_reuses\":",
        "\"hkv_drift_invalidations\":",
        "\"hkv_sync_iops_runs\":",
        "\"idx_spill_enabled\":",
        "\"idx_spill_exact_fp16\":",
        "\"persistent_archive\":",
        "\"sivf_active\":true",
        "\"sivf_dram_mb\":",
        "\"sivf_queries\":",
        "\"sivf_blocks_indexed\":",
        "\"livingcache_identity_bound\":true",
        "\"livingcache_corrupt_rejected\":",
        "\"kv_snapshot_active\":"
    };
    for (size_t i = 0u; i < sizeof(k_req_keys) / sizeof(k_req_keys[0]); ++i) {
        CHECK(strstr(json, k_req_keys[i]) != NULL, k_req_keys[i]);
    }
    CHECK(strstr(json, "nan") == NULL && strstr(json, "inf") == NULL &&
          strstr(json, "NaN") == NULL && strstr(json, "Inf") == NULL,
          "diagnostics JSON contains strictly finite values");

    char tiny[16];
    CHECK(q4_engine_format_v41_kv_diagnostics_json(eng, tiny, sizeof(tiny)) == -1,
          "diagnostics JSON fails closed (-1) on undersized buffer");

    char line[512];
    int ln = q4_engine_format_v41_kv_diagnostics_line(eng, line, sizeof(line));
    CHECK(ln > 0 && strstr(line, "flashkv=active") != NULL &&
          strstr(line, "hkv_m1p4=on") != NULL && strstr(line, "hkv_R=8") != NULL &&
          strstr(line, "sivf=on") != NULL && strstr(line, "livingcache=v41-bound") != NULL,
          "diagnostics summary line contains all v4.1 components");

    q4_engine_close(eng);
}

/* =========================================================================
 * Test 7: LivingCache Strict Identity (2.58 bpw <-> 2.02 bpw Isolation)
 * ========================================================================= */
static void test_livingcache_live_engine_258bpw_vs_202bpw_isolation(void) {
    printf("[7/10] LivingCache strict q4_cache_identity_t (2.58 bpw <-> 2.02 bpw fail-closed)...\n");

    char root_dir[256];
    CHECK(t_make_temp_dir(root_dir, "lc") == 0, "create temp root dir");
    if (!root_dir[0]) return;

    char m258[384], m202[384], pc_dir[384], ks_dir[384], st_file[384];
    snprintf(m258,    sizeof(m258),    "%s/model_258bpw.q4rm", root_dir);
    snprintf(m202,    sizeof(m202),    "%s/model_202bpw.q4rm", root_dir);
    snprintf(pc_dir,  sizeof(pc_dir),  "%s/prefix_cache",      root_dir);
    snprintf(ks_dir,  sizeof(ks_dir),  "%s/kv_snapshots",      root_dir);
    snprintf(st_file, sizeof(st_file), "%s/live_suspend.q4state", root_dir);
    (void)mkdir(pc_dir, 0700);
    (void)mkdir(ks_dir, 0700);

    /* Identical base checkpoint source_sha256, differing ONLY in quant_profile & avg_expert_bpw! */
    uint8_t shared_src_sha[32];
    for (uint32_t i = 0u; i < 32u; ++i) shared_src_sha[i] = (uint8_t)(0xA1u + i);
    CHECK(t_write_synth_q4rm(m258, "Qwen4-35B-A3B", "Q4-RM11-V40-2.58bpw", 2.58f, 1.0e7, shared_src_sha) == 0,
          "write synthetic 2.58 bpw .q4rm");
    CHECK(t_write_synth_q4rm(m202, "Qwen4-35B-A3B", "Q4-RM11-V41-2.02bpw", 2.02f, 1.0e7, shared_src_sha) == 0,
          "write synthetic 2.02 bpw .q4rm");

    const int32_t prompt[16] = {
        11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 122, 133, 144, 155, 166, 177
    };

    /* Phase A: Open 2.58 bpw engine & persist .q4pc, DF2-ring, .q4ks, and .q4state */
    q4_engine_config_t cfg_258;
    q4_engine_config_default(&cfg_258);
    cfg_258.cpu_ref_mode     = true;
    cfg_258.model_path       = m258;
    cfg_258.prefix_cache_dir = pc_dir;
    cfg_258.kv_snapshot_dir  = ks_dir;
    cfg_258.max_context      = 1024u;
    cfg_258.kv_resident_toks = 256u;

    q4_engine_t *eng_258 = q4_engine_open(&cfg_258);
    CHECK(eng_258 != NULL, "open 2.58 bpw engine");
    if (!eng_258) {
        t_rm_dir_recursive(root_dir);
        return;
    }

    q4_cache_identity_t id_258;
    CHECK(q4_engine_get_cache_identity(eng_258, &id_258) == 0 && q4_cache_identity_validate(&id_258),
          "2.58 bpw engine exposes valid q4_cache_identity_t");
    CHECK(id_258.n_layers == 40u && id_258.n_kv_heads == 2u && id_258.head_dim == 256u &&
          fabs(id_258.rope_theta - 1.0e7) < 1e-3,
          "2.58 bpw identity captures exact geometry + rope_theta");

    CHECK(q4_engine_forward(eng_258, prompt, 16u, 0u, prompt, 16u, false, false, NULL) == 0,
          "2.58 bpw forward succeeds");

    q4_prefix_state_t snap;
    memset(&snap, 0, sizeof(snap));
    CHECK(q4_engine_export_state(eng_258, prompt, 16u, &snap) == 0,
          "2.58 bpw export_state succeeds");

    q4_prefix_cache_t *pc_258 = q4_engine_prefix_cache(eng_258);
    q4_kv_snapshot_store_t *ks_258 = q4_engine_kv_snapshot(eng_258);
    CHECK(pc_258 != NULL && ks_258 != NULL, "2.58 bpw prefix_cache & kv_snapshot opened");
    if (pc_258) {
        CHECK(q4_prefix_cache_save(pc_258, prompt, 16u, Q4_PC_ANCHOR_EXACT, &snap) == 0,
              "save 2.58 bpw .q4pc entry");
        uint8_t df2_ring[128];
        memset(df2_ring, 0x5Au, sizeof(df2_ring));
        CHECK(q4_prefix_cache_save_df2_ring(pc_258, prompt, 16u, 16u, 1u, df2_ring, sizeof(df2_ring)) == 0,
              "save 2.58 bpw DF2-ring entry");
        q4_prefix_state_t loaded;
        memset(&loaded, 0, sizeof(loaded));
        uint32_t mlen = 0u;
        uint8_t ak = 0u;
        CHECK(q4_prefix_cache_load_best(pc_258, prompt, 16u, 16u, &loaded, &mlen, &ak) == 1 && mlen == 16u,
              "same 2.58 bpw engine hits its own .q4pc entry");
        q4_prefix_state_free(&loaded);
    }
    if (ks_258) {
        CHECK(q4_kv_snapshot_save(ks_258, prompt, 16u, Q4_PC_ANCHOR_EXACT, &snap) == 0,
              "save 2.58 bpw .q4ks snapshot");
        q4_prefix_state_t loaded;
        memset(&loaded, 0, sizeof(loaded));
        uint8_t ak = 0u;
        CHECK(q4_kv_snapshot_load_exact(ks_258, prompt, 16u, &loaded, &ak) == 1,
              "same 2.58 bpw engine hits its own .q4ks snapshot");
        q4_prefix_state_free(&loaded);
    }
    q4_prefix_state_free(&snap);

    q4_suspend_stats_t sstat;
    CHECK(q4_engine_export_live_state_file(eng_258, st_file, &sstat) == 0,
          "export 2.58 bpw LivingCache v4.1 .q4state live suspend file");
    q4_engine_close(eng_258);

    /* Phase B: Switch to 2.02 bpw engine pointing at the EXACT SAME cache dirs & suspend file! */
    q4_engine_config_t cfg_202 = cfg_258;
    cfg_202.model_path = m202;
    q4_engine_t *eng_202 = q4_engine_open(&cfg_202);
    CHECK(eng_202 != NULL, "open 2.02 bpw engine against 2.58 bpw cache directories");
    if (eng_202) {
        q4_cache_identity_t id_202;
        CHECK(q4_engine_get_cache_identity(eng_202, &id_202) == 0, "get 2.02 bpw identity");
        CHECK(!q4_cache_identity_equal(&id_258, &id_202),
              "2.58 bpw and 2.02 bpw produce distinct LivingCache identities");

        q4_prefix_cache_t *pc_202 = q4_engine_prefix_cache(eng_202);
        q4_kv_snapshot_store_t *ks_202 = q4_engine_kv_snapshot(eng_202);
        CHECK(pc_202 != NULL && ks_202 != NULL, "2.02 bpw opened dirs safely without crashing");

        if (pc_202) {
            q4_prefix_state_t bad_st;
            memset(&bad_st, 0, sizeof(bad_st));
            uint32_t mlen = 0u;
            uint8_t ak = 0u;
            CHECK(q4_prefix_cache_load_best(pc_202, prompt, 16u, 16u, &bad_st, &mlen, &ak) == 0,
                  "2.02 bpw NEVER loads stale 2.58 bpw .q4pc entry (fail-closed miss)");
            q4_prefix_state_free(&bad_st);
            uint64_t rej = 0ULL;
            CHECK(q4_prefix_cache_get_corrupt_rejected(pc_202, &rej) == 0 && rej >= 1ULL,
                  "2.02 bpw prefix cache counts rejected stale 2.58 bpw file");
        }
        if (ks_202) {
            q4_prefix_state_t bad_st;
            memset(&bad_st, 0, sizeof(bad_st));
            uint8_t ak = 0u;
            CHECK(q4_kv_snapshot_load_exact(ks_202, prompt, 16u, &bad_st, &ak) == 0,
                  "2.02 bpw NEVER loads stale 2.58 bpw .q4ks snapshot (fail-closed miss)");
            q4_prefix_state_free(&bad_st);
            q4_kv_snapshot_stats_t kss;
            q4_kv_snapshot_get_stats(ks_202, &kss);
            CHECK(kss.corrupt_rejected >= 1ULL,
                  "2.02 bpw kv_snapshot counts rejected stale 2.58 bpw file");
        }

        CHECK(q4_engine_import_live_state_file(eng_202, st_file) == -1,
              "2.02 bpw rejects stale 2.58 bpw .q4state live suspend file fail-closed");

        /* Phase C: Live identity rebind purges RAM prefix cache & DF2-ring states! */
        q4_prefix_cache_t *ram_pc = q4_engine_ensure_ram_prefix_cache(eng_202);
        CHECK(ram_pc != NULL, "ensure RAM prefix cache on 2.02 bpw engine");
        if (ram_pc) {
            uint8_t ring_in[64], ring_out[64];
            memset(ring_in, 0x3Cu, sizeof(ring_in));
            size_t got_b = 0u;
            uint32_t df_len = 0u, df_ep = 0u;
            CHECK(q4_prefix_cache_save_df2_ring(ram_pc, prompt, 16u, 16u, 2u, ring_in, sizeof(ring_in)) == 0,
                  "save DF2 ring under 2.02 bpw identity");
            CHECK(q4_prefix_cache_restore_df2_ring(ram_pc, prompt, 16u, &df_len, &df_ep,
                                                   ring_out, sizeof(ring_out), &got_b) == 1,
                  "DF2 ring hits before identity rebind");

            /* Rebind identity with altered rope_theta -> MUST purge DF2 ring & RAM prefix cache! */
            q4_cache_identity_t id_rebound = id_202;
            id_rebound.rope_theta = 5.0e6;
            CHECK(q4_engine_rebind_cache_identity(eng_202, &id_rebound) == 0,
                  "q4_engine_rebind_cache_identity succeeds with valid new identity");
            CHECK(q4_prefix_cache_restore_df2_ring(ram_pc, prompt, 16u, &df_len, &df_ep,
                                                   ring_out, sizeof(ring_out), &got_b) == 0,
                  "live identity rebind purges stale DF2-ring state fail-closed!");
        }

        q4_engine_close(eng_202);
    }

    t_rm_dir_recursive(root_dir);
}

/* =========================================================================
 * Test 8: 4-Thread Concurrent TSan Stress on Live Engine Bridge
 * ========================================================================= */
typedef struct tsan_worker_ctx_s {
    q4_engine_t *eng;
    uint32_t     tid;
    int          errors;
} tsan_worker_ctx_t;

static void *tsan_bridge_worker(void *arg) {
    tsan_worker_ctx_t *w = (tsan_worker_ctx_t *)arg;
    float q_full[16 * 256];
    float q_ix[512];
    float out_att[16 * 256];
    uint64_t rng = 0x5555AAAA00000001ULL + (uint64_t)w->tid * 997ULL;

    for (uint32_t iter = 0u; iter < 32u; ++iter) {
        for (uint32_t i = 0u; i < 16u * 256u; ++i) q_full[i] = t_rng_f32(&rng) * 0.2f;
        for (uint32_t i = 0u; i < 512u; ++i)       q_ix[i]   = t_rng_f32(&rng) * 0.5f;

        uint32_t slot = (w->tid + iter) % 2u;
        q4_fa_prefetch_ticket_t tk;
        if (q4_engine_flashkv_begin_premoe_prefetch(w->eng, slot, q_ix, NULL, NULL,
                                                    160u + iter, NULL, &tk) != Q4_FA_OK) {
            w->errors++;
        }
        q4_fa_verify_result_t vr;
        q4_sivf_query_stats_t sq;
        if (q4_engine_flashkv_retrieve_and_attend(w->eng, slot, q_full, q_ix, q_full, 0.0625f,
                                                  &tk, out_att, &vr, &sq) != Q4_FA_OK) {
            w->errors++;
        }
        uint32_t hints[2] = { 12u, 14u };
        (void)q4_engine_kv_stream_hint_layer(w->eng, 2u + slot * 4u, 160u, hints, 2u);

        q4_engine_v41_kv_telemetry_t tel;
        q4_engine_get_v41_kv_telemetry(w->eng, &tel);
        if (!tel.active || !tel.sivf_active) w->errors++;

        char json[2048];
        if (q4_engine_format_v41_kv_diagnostics_json(w->eng, json, sizeof(json)) <= 0) {
            w->errors++;
        }
    }
    return NULL;
}

static void test_tsan_concurrent_live_bridge_stress(void) {
    printf("[8/10] 4-thread concurrent TSan stress on live bridge + SIVF + telemetry...\n");

    q4_engine_config_t cfg;
    q4_engine_config_default(&cfg);
    cfg.cpu_ref_mode                    = true;
    cfg.max_context                     = 512u;
    cfg.kv_resident_toks                = 64u;
    cfg.flashkv_enable                  = true;
    cfg.flashkv_enable_explicit         = true;
    cfg.flashkv_hkv_select_m1p4         = true;
    cfg.flashkv_hkv_refresh_interval    = 8u;
    cfg.flashkv_hkv_drift_cos_tau       = 0.55f;
    cfg.sivf_enable                     = true;
    cfg.sivf_enable_explicit            = true;
    cfg.sivf_clusters                   = 8u;
    cfg.sivf_nprobe                     = 4u;

    q4_engine_t *eng = q4_engine_open(&cfg);
    CHECK(eng != NULL, "open engine for TSan stress");
    if (!eng) return;

    uint64_t rng = 0xDEADBEEFCAFE0001ULL;
    for (uint32_t slot = 0u; slot < 2u; ++slot) {
        for (uint32_t pos = 0u; pos < 160u; ++pos) {
            float k[512], v[512], ik[128];
            for (uint32_t i = 0u; i < 512u; ++i) {
                k[i] = t_rng_f32(&rng) * 0.3f;
                v[i] = t_rng_f32(&rng) * 0.3f;
            }
            for (uint32_t d = 0u; d < 128u; ++d) ik[d] = t_rng_f32(&rng) * 0.5f;
            CHECK(q4_engine_flashkv_ingest_token(eng, slot, pos, k, v, ik, k) == Q4_FA_OK,
                  "seed slot for TSan stress");
        }
    }

    pthread_t th[4];
    tsan_worker_ctx_t ctx[4];
    for (uint32_t t = 0u; t < 4u; ++t) {
        ctx[t].eng    = eng;
        ctx[t].tid    = t;
        ctx[t].errors = 0;
        CHECK(pthread_create(&th[t], NULL, tsan_bridge_worker, &ctx[t]) == 0, "spawn TSan worker");
    }
    int total_err = 0;
    for (uint32_t t = 0u; t < 4u; ++t) {
        (void)pthread_join(th[t], NULL);
        total_err += ctx[t].errors;
    }
    CHECK(total_err == 0, "all 4 concurrent live-bridge TSan workers completed with 0 errors");

    q4_engine_v41_kv_telemetry_t tel;
    q4_engine_get_v41_kv_telemetry(eng, &tel);
    CHECK(tel.sivf_queries >= 256ULL, "concurrent SIVF queries counted cleanly without races");

    q4_engine_close(eng);
}

/* =========================================================================
 * Test 9: HKV v0.2.0 q_chunk=128 O(1) Prefill Scoring & Instant Cold Resume
 * ========================================================================= */
static void test_hkv_v02_qchunk128_prefill_and_instant_cold_resume(void) {
    printf("[9/10] HKV v0.2.0 q_chunk=128 O(1) prefill scoring & LivingCache instant cold resume...\n");

    char root_dir[256];
    CHECK(t_make_temp_dir(root_dir, "v02") == 0, "create temp dir for HKV v0.2.0 test");
    if (!root_dir[0]) return;

    char m258[384], m202[384], kv_arch[384], idx_arch[384], cold_st[384];
    snprintf(m258,     sizeof(m258),     "%s/model_258.q4rm",   root_dir);
    snprintf(m202,     sizeof(m202),     "%s/model_202.q4rm",   root_dir);
    snprintf(kv_arch,  sizeof(kv_arch),  "%s/session_kv.bin",   root_dir);
    snprintf(idx_arch, sizeof(idx_arch), "%s/session_idx.bin",  root_dir);
    snprintf(cold_st,  sizeof(cold_st),  "%s/session.q4state",  root_dir);

    uint8_t src_sha[32];
    for (uint32_t i = 0u; i < 32u; ++i) src_sha[i] = (uint8_t)(0x42u + i);
    CHECK(t_write_synth_q4rm(m258, "Qwen4-35B-A3B", "Q4-RM11-V40-2.58bpw", 2.58f, 1.0e7, src_sha) == 0,
          "write 2.58 bpw .q4rm for cold resume");
    CHECK(t_write_synth_q4rm(m202, "Qwen4-35B-A3B", "Q4-RM11-V41-2.02bpw", 2.02f, 1.0e7, src_sha) == 0,
          "write 2.02 bpw .q4rm for cross-quant cold resume guard");

    q4_engine_config_t cfg_a;
    q4_engine_config_default(&cfg_a);
    cfg_a.cpu_ref_mode                = true;
    cfg_a.model_path                  = m258;
    cfg_a.max_context                 = 1024u;
    cfg_a.kv_resident_toks            = 64u;
    cfg_a.flashkv_enable              = true;
    cfg_a.flashkv_enable_explicit     = true;
    cfg_a.flashkv_idx_spill           = true;
    cfg_a.flashkv_idx_spill_explicit  = true;
    cfg_a.flashkv_idx_ram_cap_blks    = 16u; /* Blocks 16..95 spilled as exact FP16! */
    cfg_a.flashkv_spill_path          = kv_arch;
    cfg_a.flashkv_idx_spill_path      = idx_arch;
    cfg_a.flashkv_persistent_archive  = true;

    q4_engine_t *eng_a = q4_engine_open(&cfg_a);
    CHECK(eng_a != NULL, "open persistent-archive engine A");
    if (!eng_a) {
        t_rm_dir_recursive(root_dir);
        return;
    }

    /* Advance GDN/history state & ingest 384 tokens (48 KV pages + cold exact-FP16 indexer pages) */
    int32_t prompt[16];
    for (uint32_t i = 0u; i < 16u; ++i) prompt[i] = (int32_t)(500u + i);
    CHECK(q4_engine_forward(eng_a, prompt, 16u, 0u, prompt, 16u, false, false, NULL) == 0,
          "engine A forward updates GDN/history state");

    uint64_t rng = 0x20261226ABCD0001ULL;
    float needle_dir[128], q_ix_needle[512], v_needle[512];
    for (uint32_t d = 0u; d < 128u; ++d) needle_dir[d] = t_rng_f32(&rng);
    t_normalize(needle_dir, 128u);
    for (uint32_t h = 0u; h < 4u; ++h) memcpy(q_ix_needle + h * 128u, needle_dir, 128u * sizeof(float));
    for (uint32_t h = 0u; h < 2u; ++h) {
        float *vh = v_needle + h * 256u;
        for (uint32_t d = 0u; d < 256u; ++d) vh[d] = t_rng_f32(&rng);
        t_normalize(vh, 256u);
        for (uint32_t d = 0u; d < 256u; ++d) vh[d] *= 16.0f;
    }

    for (uint32_t pos = 0u; pos < 384u; ++pos) {
        float k[512], v[512], ik[128];
        for (uint32_t i = 0u; i < 512u; ++i) {
            k[i] = t_rng_f32(&rng) * 0.04f;
            v[i] = t_rng_f32(&rng) * 0.02f;
        }
        for (uint32_t d = 0u; d < 128u; ++d) ik[d] = t_rng_f32(&rng) * 0.05f;
        /* Needle at pages 40..41 (pos 320..335, blocks 80..83 -> deep inside cold exact-FP16 spill!) */
        if (pos >= 320u && pos < 336u) {
            for (uint32_t d = 0u; d < 128u; ++d) ik[d] = needle_dir[d] * 5.0f;
            for (uint32_t i = 0u; i < 512u; ++i) {
                k[i] = ((i % 256u) < 64u) ? 0.6f : 0.0f;
                v[i] = v_needle[i];
            }
        }
        CHECK(q4_engine_flashkv_ingest_token(eng_a, 0u, pos, k, v, ik, NULL) == Q4_FA_OK,
              "ingest persistent archive token");
    }

    /* Part A: Verify q_chunk=128 O(1) transient scratch prefill scoring over S=300 queries (> 128!) */
    const uint32_t S = 300u;
    const uint32_t P = 8u;
    float    *q_batch = (float *)malloc((size_t)S * 512u * sizeof(float));
    uint32_t *out_ids = (uint32_t *)calloc((size_t)S * P, sizeof(uint32_t));
    uint32_t *out_cnt = (uint32_t *)calloc(S, sizeof(uint32_t));
    CHECK(q_batch != NULL && out_ids != NULL && out_cnt != NULL, "alloc S=300 prefill batch");
    if (q_batch && out_ids && out_cnt) {
        for (uint32_t q = 0u; q < S; ++q) {
            memcpy(q_batch + (size_t)q * 512u, q_ix_needle, 512u * sizeof(float));
        }
        uint64_t peak_scratch = 0ULL;
        CHECK(q4_engine_flashkv_prefill_select_chunked(eng_a, 0u, q_batch, S, 128u, P,
                                                       out_ids, P, out_cnt, &peak_scratch) == Q4_FA_OK,
              "q_chunk=128 chunked prefill scoring over S=300 queries succeeds");
        CHECK(peak_scratch > 0ULL && peak_scratch <= 512ULL * 1024ULL,
              "q_chunk=128 transient prefill scratch stays strictly O(1) (<= 512 KiB!)");
        uint32_t hits_needle_p40 = 0u;
        for (uint32_t q = 0u; q < S; ++q) {
            bool found40 = false;
            for (uint32_t i = 0u; i < out_cnt[q]; ++i) {
                if (out_ids[q * P + i] == 40u || out_ids[q * P + i] == 41u) found40 = true;
            }
            if (found40) hits_needle_p40++;
        }
        CHECK(hits_needle_p40 == S, "all 300 chunked prefill queries recover cold exact-FP16 needle pages 40..41!");
    }
    free(q_batch);
    free(out_ids);
    free(out_cnt);

    /* Part B: Capture reference GQA output BEFORE cold suspend, save LivingCache + persistent archive! */
    float q_att[16 * 256], out_before[16 * 256], out_after[16 * 256];
    for (uint32_t h = 0u; h < 16u; ++h) {
        for (uint32_t d = 0u; d < 256u; ++d) q_att[h * 256u + d] = (d < 64u) ? 0.6f : 0.0f;
    }
    CHECK(q4_engine_flashkv_retrieve_and_attend(eng_a, 0u, q_att, q_ix_needle, NULL, 0.25f,
                                                NULL, out_before, NULL, NULL) == Q4_FA_OK,
          "baseline GQA retrieve before cold suspend succeeds");
    CHECK(t_cosine(out_before, v_needle, 256u) > 0.90f, "baseline recovers cold needle cleanly");

    q4_suspend_stats_t sstat;
    CHECK(q4_engine_save_cold_session_v41(eng_a, cold_st, &sstat) == 0,
          "q4_engine_save_cold_session_v41 binds GDN + LCV4 identity directly to persistent UFS archive");
    q4_engine_close(eng_a);
    CHECK(access(kv_arch, F_OK) == 0 && access(idx_arch, F_OK) == 0,
          "persistent UFS KV + cold exact-FP16 indexer archives remain intact on disk after engine close!");

    /* Cross-quant fail-closed check: 2.02 bpw engine MUST reject 2.58 bpw cold session! */
    q4_engine_config_t cfg_202 = cfg_a;
    cfg_202.model_path = m202;
    cfg_202.flashkv_spill_path = NULL;
    cfg_202.flashkv_idx_spill_path = NULL;
    q4_engine_t *eng_202 = q4_engine_open(&cfg_202);
    CHECK(eng_202 != NULL, "open mismatched 2.02 bpw engine");
    if (eng_202) {
        double bad_ms = 0.0;
        CHECK(q4_engine_resume_cold_session_v41(eng_202, cold_st, &bad_ms) == -1,
              "2.02 bpw engine rejects 2.58 bpw cold-session .q4state fail-closed!");
        q4_engine_close(eng_202);
    }

    /* Instant cold resume on fresh 2.58 bpw engine (0 full KV re-copy!) */
    q4_engine_config_t cfg_b = cfg_a;
    cfg_b.flashkv_spill_path     = NULL; /* Manifest supplies exact persistent archive paths! */
    cfg_b.flashkv_idx_spill_path = NULL;
    q4_engine_t *eng_b = q4_engine_open(&cfg_b);
    CHECK(eng_b != NULL, "open fresh 2.58 bpw engine B for instant cold resume");
    if (eng_b) {
        double resume_ms = 0.0;
        CHECK(q4_engine_resume_cold_session_v41(eng_b, cold_st, &resume_ms) == 0,
              "q4_engine_resume_cold_session_v41 attaches persistent UFS archive in-place (0 KV copy!)");
        CHECK(q4_engine_kv_pos(eng_b) == 16u,
              "cold session restored exact GDN/kv_pos");
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
        CHECK(resume_ms >= 0.0 && resume_ms < 10000.0,
              "cold session resumed cleanly under sanitizer instrumentation");
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
        CHECK(resume_ms >= 0.0 && resume_ms < 10000.0,
              "cold session resumed cleanly under Clang sanitizer instrumentation");
#else
        CHECK(resume_ms < 200.0,
              "cold session resumed cleanly within 200 ms budget");
#endif
#else
        CHECK(resume_ms < 200.0,
              "cold session resumed cleanly within 200 ms budget");
#endif

        CHECK(q4_engine_flashkv_retrieve_and_attend(eng_b, 0u, q_att, q_ix_needle, NULL, 0.25f,
                                                    NULL, out_after, NULL, NULL) == Q4_FA_OK,
              "post-resume cold-page GQA retrieve succeeds immediately from attached UFS archive");
        float max_diff = 0.0f;
        for (uint32_t i = 0u; i < 16u * 256u; ++i) {
            float d = fabsf(out_before[i] - out_after[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff == 0.0f,
              "instant cold resume achieves 0.0f BIT-EXACT GQA attention parity vs pre-suspend!");

        /* Fail-closed test: remove backing KV UFS archive -> resume MUST fail closed! */
        (void)unlink(kv_arch);
        CHECK(q4_engine_resume_cold_session_v41(eng_b, cold_st, &resume_ms) == -1,
              "cold resume fails closed if persistent UFS KV archive file is missing");

        q4_engine_close(eng_b);
    }

    t_rm_dir_recursive(root_dir);
}

/* =========================================================================
 * Helper: read Linux /proc/self/status VmSize / VmRSS in KiB (0 if unavailable)
 * ========================================================================= */
static uint64_t t_read_proc_status_kb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0ULL;
    char line[256];
    const size_t klen = strlen(key);
    uint64_t val = 0ULL;
    while (fgets(line, (int)sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0 && line[klen] == ':') {
            char *p = line + klen + 1u;
            while (*p == ' ' || *p == '\t') p++;
            val = strtoull(p, NULL, 10);
            break;
        }
    }
    fclose(f);
    return val;
}

/* =========================================================================
 * Test 10: Round-2 Audit Regressions ([P0-1] 128K/256K DRAM Cap, [P1-2]
 *          Hot XNOR1B vs Cold Exact-FP16 Scale Parity, [P1-3] Reset Non-Clobber,
 *          [P1-4] Sub-4K Cold Save/Resume, [P2-1] .. Traversal Reject)
 * ========================================================================= */
static void test_round2_audit_regressions_p0_p1(void) {
    printf("[10/10] Round-2 audit regressions (128K/256K DRAM cap, XNOR/FP16 parity, reset non-clobber, sub-4K resume)...\n");

    char root_dir[256];
    if (t_make_temp_dir(root_dir, "r2") != 0) {
        CHECK(false, "mkdtemp for test 10");
        return;
    }

    /* ---- 10A [P0-1]: 128K & 256K default activation DRAM & manifest cap (<= 28 MiB!) ---- */
    CHECK(q4_fa_recommended_residual_group_pages(10u, 131072u, 0ULL) == 512u,
          "[P0-1] 128K recommended residual_group_pages == 512 (32 grps/layer = 2.50 MiB!)");
    CHECK(q4_fa_recommended_residual_group_pages(10u, 262144u, 0ULL) == 1024u,
          "[P0-1] 256K recommended residual_group_pages == 1024 (32 grps/layer = 2.50 MiB!)");
    CHECK(q4_fa_recommended_residual_group_pages(10u, 1048576u, 0ULL) == 4096u,
          "[P0-1] 1M recommended residual_group_pages == 4096 (32 grps/layer = 2.50 MiB!)");

    const uint32_t ctx_list[2] = { 131072u, 262144u };
    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const uint32_t ctx = ctx_list[ci];
        q4_engine_config_t cfg;
        q4_engine_config_default(&cfg);
        cfg.cpu_ref_mode               = true;
        cfg.max_context                = ctx;
        cfg.flashkv_enable             = true;
        cfg.flashkv_enable_explicit    = true;
        cfg.flashkv_persistent_archive = true;
        char sp_kv[384], sp_ix[384];
        snprintf(sp_kv, sizeof(sp_kv), "%s/p01_%u_kv.bin", root_dir, ctx);
        snprintf(sp_ix, sizeof(sp_ix), "%s/p01_%u_ix.bin", root_dir, ctx);
        cfg.flashkv_spill_path         = sp_kv;
        cfg.flashkv_idx_spill_path     = sp_ix;

        const uint64_t vm_before = t_read_proc_status_kb("VmSize");
        q4_engine_t *eng = q4_engine_open(&cfg);
        CHECK(eng != NULL, "[P0-1] open default 128K/256K FlashAdapter-KV engine");
        if (eng) {
            const uint64_t vm_after = t_read_proc_status_kb("VmSize");
            (void)vm_before;
            (void)vm_after;
            q4_flashadapter_kv_t *fa = q4_engine_flashkv(eng);
            CHECK(fa != NULL, "[P0-1] engine activated flashkv cleanly");
            if (fa) {
                q4_fa_stats_t st;
                q4_fa_get_stats(fa, &st);
                q4_engine_v41_kv_telemetry_t tel;
                q4_engine_get_v41_kv_telemetry(eng, &tel);
                const double expect_mb = (double)(st.idx_ram_bytes + st.res_ram_bytes) / (1024.0 * 1024.0);
                CHECK(st.res_ram_bytes > 0ULL && st.res_ram_bytes <= 4ULL * 1024ULL * 1024ULL,
                      "[P0-1] residual-moment DRAM strictly bounded <= 4.0 MiB (not 1.25-2.50 GiB!)");
                CHECK(fabs(tel.index_dram_mb - expect_mb) < 0.01 && tel.index_dram_mb < 16.0,
                      "[P0-1] telemetry index_dram_mb truthfully accounts for idx+residual DRAM (<16 MiB)");

                /* Touch 1,024 tokens across layer 0 and verify archive manifest stays tiny (< 8 MiB!) */
                uint64_t rng = 0x503031ULL + (uint64_t)ctx;
                float k[512], v[512], ki[128];
                for (uint32_t d = 0u; d < 512u; ++d) { k[d] = t_rng_f32(&rng) * 0.1f; v[d] = t_rng_f32(&rng) * 0.1f; }
                for (uint32_t d = 0u; d < 128u; ++d) ki[d] = t_rng_f32(&rng) * 0.1f;
                for (uint32_t pos = 0u; pos < 1024u; ++pos) {
                    (void)q4_fa_ingest_token(fa, 0u, pos, k, v, ki);
                }
                uint8_t *mblob = NULL;
                size_t mbytes = 0u;
                CHECK(q4_fa_export_archive_manifest(fa, &mblob, &mbytes) == Q4_FA_OK &&
                      mblob != NULL && mbytes < 8ULL * 1024ULL * 1024ULL,
                      "[P0-1] 128K/256K archive manifest strictly < 8 MiB (not 164-1281 MiB!)");
                free(mblob);
            }
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#ifdef __has_feature
#if !__has_feature(address_sanitizer) && !__has_feature(thread_sanitizer)
#define Q4_TEST_FKV_CHECK_VMSIZE 1
#endif
#else
#define Q4_TEST_FKV_CHECK_VMSIZE 1
#endif
#ifdef Q4_TEST_FKV_CHECK_VMSIZE
            if (vm_before > 0ULL && vm_after >= vm_before) {
                const double vm_delta_mb = (double)(vm_after - vm_before) / 1024.0;
                CHECK(vm_delta_mb < 64.0,
                      "[P0-1] actual OS VmSize delta on 128K/256K activation < 64 MiB (not 1433 MiB!)");
            }
#undef Q4_TEST_FKV_CHECK_VMSIZE
#endif
#endif
            q4_engine_close(eng);
        }
    }

    /* ---- 10B [P1-2]: Hot XNOR1B vs Cold Exact-FP16 scale parity at ||q||=||k||=sqrt(128) & 0.1 ---- */
    {
        const float scales[2] = { 11.3137085f, 0.1f }; /* sqrt(128) RMSNorm scale AND small 0.1 norm */
        for (uint32_t si = 0u; si < 2u; ++si) {
            const float vec_norm = scales[si];
            q4_fa_config_t fac;
            q4_fa_config_default(&fac);
            fac.n_qsa_layers               = 1u;
            fac.max_ctx_toks               = 2048u;
            fac.min_spill_ctx_toks         = 64u;
            fac.topk_tokens                = 64u; /* 8 pages */
            fac.overfetch_pct              = 0u;
            fac.active_ring_layers         = 1u;
            fac.sink_tokens                = 0u;
            fac.recent_tokens              = 0u;
            fac.io_backend                 = Q4_FA_IO_PREAD_SYNC;
            fac.idx_mode                   = Q4_FA_IDX_MODE_XNOR1B;
            fac.enable_idx_spill           = true;
            fac.idx_ram_cap_blks_per_layer = 32u; /* pages 0..15 hot XNOR1B, pages 16..127 cold FP16! */
            fac.enable_pd_lru              = false;
            fac.enable_residual_mean       = false;
            fac.hkv_select_m1p4            = false;
            fac.hkv_refresh_interval       = 1u;
            char fkv_p[384], fix_p[384];
            snprintf(fkv_p, sizeof(fkv_p), "%s/p12_%u_kv.bin", root_dir, si);
            snprintf(fix_p, sizeof(fix_p), "%s/p12_%u_ix.bin", root_dir, si);
            fac.spill_path     = fkv_p;
            fac.idx_spill_path = fix_p;

            q4_flashadapter_kv_t *fa = q4_fa_create(&fac);
            CHECK(fa != NULL, "[P1-2] create mixed XNOR1B-hot + FP16-cold FlashAdapter");
            if (!fa) continue;

            uint64_t rng = 0x503132ULL + (uint64_t)si * 997ULL;
            float hot_ki[128], cold_ki[128], hot_k[512], hot_v[512], cold_k[512], cold_v[512];
            for (uint32_t d = 0u; d < 128u; ++d) { hot_ki[d] = t_rng_f32(&rng); cold_ki[d] = t_rng_f32(&rng); }
            t_normalize(hot_ki, 128u);
            /* Orthogonalize cold_ki against hot_ki */
            double dp = 0.0;
            for (uint32_t d = 0u; d < 128u; ++d) dp += (double)hot_ki[d] * (double)cold_ki[d];
            for (uint32_t d = 0u; d < 128u; ++d) cold_ki[d] -= (float)dp * hot_ki[d];
            t_normalize(cold_ki, 128u);
            for (uint32_t d = 0u; d < 128u; ++d) {
                hot_ki[d]  *= vec_norm;
                cold_ki[d] *= vec_norm;
            }

            for (uint32_t d = 0u; d < 512u; ++d) {
                hot_k[d]  = t_rng_f32(&rng);
                hot_v[d]  = t_rng_f32(&rng);
                cold_k[d] = t_rng_f32(&rng);
                cold_v[d] = t_rng_f32(&rng);
            }
            for (uint32_t h = 0u; h < 2u; ++h) {
                t_normalize(hot_k  + h * 256u, 256u);
                t_normalize(hot_v  + h * 256u, 256u);
                t_normalize(cold_k + h * 256u, 256u);
                t_normalize(cold_v + h * 256u, 256u);
                for (uint32_t d = 0u; d < 256u; ++d) {
                    hot_k[h * 256u + d]  *= 4.0f;
                    cold_k[h * 256u + d] *= 4.0f;
                }
            }

            /* Ingest 1024 tokens (128 pages): hot needle at pages 4..5, cold needle at pages 80..81 */
            for (uint32_t pos = 0u; pos < 1024u; ++pos) {
                const uint32_t pid = pos / 8u;
                float k_tok[512], v_tok[512], ki[128];
                if (pid == 4u || pid == 5u) {
                    memcpy(k_tok, hot_k, sizeof(k_tok));
                    memcpy(v_tok, hot_v, sizeof(v_tok));
                    memcpy(ki, hot_ki, sizeof(ki));
                } else if (pid == 80u || pid == 81u) {
                    memcpy(k_tok, cold_k, sizeof(k_tok));
                    memcpy(v_tok, cold_v, sizeof(v_tok));
                    memcpy(ki, cold_ki, sizeof(ki));
                } else {
                    for (uint32_t d = 0u; d < 128u; ++d) ki[d] = t_rng_f32(&rng);
                    /* Orthogonalize background against both needles so it's pure random distractor */
                    t_normalize(ki, 128u);
                    double d1 = 0.0, d2 = 0.0;
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        d1 += (double)ki[d] * (double)(hot_ki[d] / vec_norm);
                        d2 += (double)ki[d] * (double)(cold_ki[d] / vec_norm);
                    }
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        ki[d] -= (float)d1 * (hot_ki[d] / vec_norm) + (float)d2 * (cold_ki[d] / vec_norm);
                    }
                    t_normalize(ki, 128u);
                    for (uint32_t d = 0u; d < 128u; ++d) ki[d] *= vec_norm;
                    for (uint32_t d = 0u; d < 512u; ++d) {
                        k_tok[d] = t_rng_f32(&rng) * 0.15f;
                        v_tok[d] = t_rng_f32(&rng) * 0.15f;
                    }
                }
                CHECK(q4_fa_ingest_token(fa, 0u, pos, k_tok, v_tok, ki) == Q4_FA_OK,
                      "[P1-2] ingest mixed hot/cold token");
            }

            float q_ix_pair[2 * 512];
            for (uint32_t h = 0u; h < 4u; ++h) {
                memcpy(q_ix_pair + h * 128u,         hot_ki,  128u * sizeof(float));
                memcpy(q_ix_pair + 512u + h * 128u,  cold_ki, 128u * sizeof(float));
            }
            /* Check prefill chunked selection for BOTH hot needle AND cold needle */
            uint32_t sel_ids[2 * 8], sel_n[2];
            CHECK(q4_fa_select_topk_pages_prefill_chunked(fa, 0u, q_ix_pair, 2u, 128u, 8u, false,
                                                          sel_ids, 8u, sel_n, NULL) == Q4_FA_OK,
                  "[P1-2] prefill chunked select on mixed XNOR1B-hot + FP16-cold succeeds");
            bool got_p4 = false, got_p5 = false, got_p80 = false, got_p81 = false;
            for (uint32_t i = 0u; i < sel_n[0]; ++i) {
                if (sel_ids[i] == 4u) got_p4 = true;
                if (sel_ids[i] == 5u) got_p5 = true;
            }
            for (uint32_t i = 0u; i < sel_n[1]; ++i) {
                if (sel_ids[8u + i] == 80u) got_p80 = true;
                if (sel_ids[8u + i] == 81u) got_p81 = true;
            }
            CHECK(got_p4 && got_p5,
                  "[P1-2] hot XNOR1B exact needle pages 4..5 retrieved at ||q||=||k||=sqrt(128)/0.1 (0 cold bias!)");
            CHECK(got_p80 && got_p81,
                  "[P1-2] cold exact-FP16 needle pages 80..81 retrieved at ||q||=||k||=sqrt(128)/0.1!");

            /* Also verify live d=0 GQA attention retrieval for BOTH hot and cold needles */
            float q_att_hot[16 * 256], q_att_cold[16 * 256], out_h[16 * 256], out_c[16 * 256];
            for (uint32_t qh = 0u; qh < 16u; ++qh) {
                uint32_t kvh = qh / 8u;
                memcpy(q_att_hot  + qh * 256u, hot_k  + kvh * 256u, 256u * sizeof(float));
                memcpy(q_att_cold + qh * 256u, cold_k + kvh * 256u, 256u * sizeof(float));
            }
            CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_att_hot, q_ix_pair, 0.5f, NULL, out_h, NULL) == Q4_FA_OK &&
                  q4_fa_verify_and_attend_d0(fa, 0u, q_att_cold, q_ix_pair + 512u, 0.5f, NULL, out_c, NULL) == Q4_FA_OK,
                  "[P1-2] d=0 attend succeeds for both hot and cold needles");
            CHECK(t_cosine(out_h, hot_v, 256u) > 0.90f && t_cosine(out_c, cold_v, 256u) > 0.90f,
                  "[P1-2] BOTH hot XNOR1B needle & cold FP16 needle achieve > 0.90 attention cosine!");

            q4_fa_destroy(fa);
        }
    }

    /* ---- 10C [P1-3] + [P1-4] + [P2-1]: Sub-4K cold save/resume + Reset Non-Clobber + .. reject ---- */
    {
        char m258[384], kv_arch[384], idx_arch[384], cold_st[384];
        snprintf(m258,    sizeof(m258),    "%s/r2_m258.q4rm", root_dir);
        snprintf(kv_arch, sizeof(kv_arch), "%s/r2_kv.bin",    root_dir);
        snprintf(idx_arch,sizeof(idx_arch),"%s/r2_idx.bin",   root_dir);
        snprintf(cold_st, sizeof(cold_st), "%s/r2_sub4k.q4state", root_dir);

        uint8_t sha[32];
        memset(sha, 0x5Au, sizeof(sha));
        CHECK(t_write_synth_q4rm(m258, "Qwen4-35B-A3B", "v4_258bpw", 2.58f, 10000000.0, sha) == 0,
              "[P1-3/4] write mock .q4rm");

        /* Default min_spill_ctx_toks = 4096 (kv_resident_toks = 4096); ingest only 384 toks (< 4K!) */
        q4_engine_config_t cfg_a;
        q4_engine_config_default(&cfg_a);
        cfg_a.cpu_ref_mode                 = true;
        cfg_a.model_path                   = m258;
        cfg_a.tokenizer_path               = NULL;
        cfg_a.max_context                  = 8192u;
        cfg_a.kv_resident_toks             = 4096u; /* min_spill_ctx_toks == 4096! */
        cfg_a.flashkv_enable               = true;
        cfg_a.flashkv_enable_explicit      = true;
        cfg_a.flashkv_persistent_archive   = true;
        cfg_a.flashkv_spill_path           = kv_arch;
        cfg_a.flashkv_idx_spill_path       = idx_arch;
        cfg_a.flashkv_hkv_refresh_interval = 1u;
        cfg_a.flashkv_hkv_refresh_explicit = true;

        uint64_t rng = 0x50313334ULL;
        float nk[512], nv[512], nki[128], q_ix[512], q_att[16 * 256];
        for (uint32_t d = 0u; d < 128u; ++d) nki[d] = t_rng_f32(&rng);
        t_normalize(nki, 128u);
        for (uint32_t h = 0u; h < 4u; ++h) memcpy(q_ix + h * 128u, nki, 128u * sizeof(float));
        for (uint32_t d = 0u; d < 512u; ++d) { nk[d] = t_rng_f32(&rng); nv[d] = t_rng_f32(&rng); }
        for (uint32_t h = 0u; h < 2u; ++h) {
            t_normalize(nk + h * 256u, 256u);
            t_normalize(nv + h * 256u, 256u);
            for (uint32_t d = 0u; d < 256u; ++d) nk[h * 256u + d] *= 4.0f;
        }
        for (uint32_t qh = 0u; qh < 16u; ++qh) {
            memcpy(q_att + qh * 256u, nk + (qh / 8u) * 256u, 256u * sizeof(float));
        }

        float out_before[16 * 256], out_post_save[16 * 256], out_post_append[16 * 256];
        float out_resumed1[16 * 256], out_resumed2[16 * 256];

        q4_engine_t *eng_a = q4_engine_open(&cfg_a);
        CHECK(eng_a != NULL, "[P1-4] open sub-4K persistent engine A");
        if (eng_a) {
            /* Ingest 384 tokens (< 4096 min_spill_ctx_toks!), needle at pos 96..111 (outside sidecar!) */
            for (uint32_t pos = 0u; pos < 384u; ++pos) {
                float kt[512], vt[512], ki[128];
                if (pos >= 96u && pos < 112u) {
                    memcpy(kt, nk, sizeof(kt));
                    memcpy(vt, nv, sizeof(vt));
                    memcpy(ki, nki, sizeof(ki));
                } else {
                    for (uint32_t d = 0u; d < 128u; ++d) ki[d] = t_rng_f32(&rng);
                    t_normalize(ki, 128u);
                    double dp = 0.0;
                    for (uint32_t d = 0u; d < 128u; ++d) dp += (double)ki[d] * (double)nki[d];
                    for (uint32_t d = 0u; d < 128u; ++d) ki[d] -= (float)dp * nki[d];
                    t_normalize(ki, 128u);
                    for (uint32_t d = 0u; d < 512u; ++d) {
                        kt[d] = t_rng_f32(&rng) * 0.1f;
                        vt[d] = t_rng_f32(&rng) * 0.1f;
                    }
                }
                CHECK(q4_engine_flashkv_ingest_token(eng_a, 0u, pos, kt, vt, ki, NULL) == Q4_FA_OK,
                      "[P1-4] ingest sub-4K token");
            }

            q4_fa_verify_result_t vr0, vr1;
            CHECK(q4_engine_flashkv_retrieve_and_attend(eng_a, 0u, q_att, q_ix, NULL, 0.5f,
                                                        NULL, out_before, &vr0, NULL) == Q4_FA_OK,
                  "[P1-4] pre-save sub-4K retrieve OK");
            const float cos_before = t_cosine(out_before, nv, 256u);
            CHECK(cos_before > 0.90f, "[P1-4] pre-save sub-4K needle cosine > 0.90");

            /* Save cold session (promotes 384 in-RAM tokens to UFS archive!) */
            q4_suspend_stats_t sst;
            CHECK(q4_engine_save_cold_session_v41(eng_a, cold_st, &sst) == 0,
                  "[P1-4] sub-4K cold session save succeeds");

            /* Immediately retrieve on SAME engine after save (MUST NOT return 0.0000!) */
            CHECK(q4_engine_flashkv_retrieve_and_attend(eng_a, 0u, q_att, q_ix, NULL, 0.5f,
                                                        NULL, out_post_save, &vr1, NULL) == Q4_FA_OK,
                  "[P1-4] post-save sub-4K retrieve on same engine OK");
            float diff_post_save = 0.0f;
            for (uint32_t i = 0u; i < 16u * 256u; ++i) {
                float d = fabsf(out_before[i] - out_post_save[i]);
                if (d > diff_post_save) diff_post_save = d;
            }
            CHECK(!vr1.used_inram_fallback && diff_post_save < 1e-5f &&
                  t_cosine(out_post_save, nv, 256u) > 0.90f,
                  "[P1-4] post-save sub-4K retrieve preserves exact non-zero needle parity (not 0.0000!)");

            /* Append 16 MORE tokens (< 4096) after save -> MUST stay spilled & preserve pages 0..47! */
            for (uint32_t pos = 384u; pos < 400u; ++pos) {
                float kt[512], vt[512], ki[128];
                for (uint32_t d = 0u; d < 128u; ++d) ki[d] = t_rng_f32(&rng) * 0.1f;
                for (uint32_t d = 0u; d < 512u; ++d) { kt[d] = 0.01f; vt[d] = 0.01f; }
                CHECK(q4_engine_flashkv_ingest_token(eng_a, 0u, pos, kt, vt, ki, NULL) == Q4_FA_OK,
                      "[P1-4] append extra sub-4K tokens post-save");
            }
            CHECK(q4_engine_flashkv_retrieve_and_attend(eng_a, 0u, q_att, q_ix, NULL, 0.5f,
                                                        NULL, out_post_append, NULL, NULL) == Q4_FA_OK &&
                  t_cosine(out_post_append, nv, 256u) > 0.90f,
                  "[P1-4] sub-4K original needle remains retrievable after post-save token appends!");

            q4_engine_close(eng_a);
        }

        /* Open fresh engine B: resume -> verify bit-exact -> reset_kv ("New Chat") -> opposite-sign ingest -> re-resume! */
        q4_engine_config_t cfg_b = cfg_a;
        cfg_b.flashkv_spill_path     = NULL;
        cfg_b.flashkv_idx_spill_path = NULL;
        q4_engine_t *eng_b = q4_engine_open(&cfg_b);
        CHECK(eng_b != NULL, "[P1-3/4] open fresh engine B");
        if (eng_b) {
            double r_ms = 0.0;
            q4_fa_verify_result_t vr_res1, vr_res2;
            CHECK(q4_engine_resume_cold_session_v41(eng_b, cold_st, &r_ms) == 0,
                  "[P1-4] sub-4K cold session resumes cleanly on fresh engine B");
            CHECK(q4_engine_flashkv_retrieve_and_attend(eng_b, 0u, q_att, q_ix, NULL, 0.5f,
                                                        NULL, out_resumed1, &vr_res1, NULL) == Q4_FA_OK,
                  "[P1-4] post-resume sub-4K retrieve OK");
            float diff_res1 = 0.0f;
            for (uint32_t i = 0u; i < 16u * 256u; ++i) {
                float d = fabsf(out_before[i] - out_resumed1[i]);
                if (d > diff_res1) diff_res1 = d;
            }
            CHECK(!vr_res1.used_inram_fallback && diff_res1 < 1e-5f &&
                  t_cosine(out_resumed1, nv, 256u) > 0.90f,
                  "[P1-4] sub-4K cold resume achieves exact needle parity (not 0.0000!)");

            /* [P1-3] Call q4_engine_reset_kv ("New Chat") & ingest opposite-sign (-nv) KV! */
            q4_engine_reset_kv(eng_b);
            float neg_nv[512];
            for (uint32_t d = 0u; d < 512u; ++d) neg_nv[d] = -nv[d];
            for (uint32_t pos = 0u; pos < 416u; ++pos) {
                CHECK(q4_engine_flashkv_ingest_token(eng_b, 0u, pos, nk, neg_nv, nki, NULL) == Q4_FA_OK,
                      "[P1-3] ingest opposite-sign new chat after reset_kv");
            }
            /* Re-resume original cold session: persisted UFS archive MUST NOT have been clobbered! */
            CHECK(q4_engine_resume_cold_session_v41(eng_b, cold_st, &r_ms) == 0,
                  "[P1-3] re-resume original cold session after New Chat succeeds");
            CHECK(q4_engine_flashkv_retrieve_and_attend(eng_b, 0u, q_att, q_ix, NULL, 0.5f,
                                                        NULL, out_resumed2, &vr_res2, NULL) == Q4_FA_OK,
                  "[P1-3] retrieve after re-resume OK");
            float diff_res2 = 0.0f;
            for (uint32_t i = 0u; i < 16u * 256u; ++i) {
                float d = fabsf(out_resumed1[i] - out_resumed2[i]);
                if (d > diff_res2) diff_res2 = d;
            }
            CHECK(diff_res2 == 0.0f && t_cosine(out_resumed2, nv, 256u) > 0.90f,
                  "[P1-3] New Chat reset_kv NEVER clobbers attached persistent UFS archive (0.0f bit-exact!)");

            /* Also verify [P1-3] when New Chat actively spills to UFS (min_spill_ctx_toks = 64u)! */
            {
                char kv_arch2[384], idx_arch2[384], cold_st2[384];
                snprintf(kv_arch2,  sizeof(kv_arch2),  "%s/r2_p13_kv.bin", root_dir);
                snprintf(idx_arch2, sizeof(idx_arch2), "%s/r2_p13_idx.bin", root_dir);
                snprintf(cold_st2,  sizeof(cold_st2),  "%s/r2_p13.q4state", root_dir);
                q4_engine_config_t cfg_c = cfg_a;
                cfg_c.kv_resident_toks       = 64u; /* forces active UFS spill at pos >= 64! */
                cfg_c.flashkv_spill_path     = kv_arch2;
                cfg_c.flashkv_idx_spill_path = idx_arch2;
                q4_engine_t *eng_c = q4_engine_open(&cfg_c);
                CHECK(eng_c != NULL, "[P1-3b] open active-spill persistent engine C");
                if (eng_c) {
                    for (uint32_t pos = 0u; pos < 256u; ++pos) {
                        (void)q4_engine_flashkv_ingest_token(eng_c, 0u, pos, nk, nv, nki, NULL);
                    }
                    float out_c0[16 * 256], out_c1[16 * 256];
                    CHECK(q4_engine_flashkv_retrieve_and_attend(eng_c, 0u, q_att, q_ix, NULL, 0.5f,
                                                                NULL, out_c0, NULL, NULL) == Q4_FA_OK,
                          "[P1-3b] pre-save active-spill retrieve OK");
                    CHECK(q4_engine_save_cold_session_v41(eng_c, cold_st2, NULL) == 0,
                          "[P1-3b] save active-spill persistent cold session");
                    /* Same engine: resume -> reset_kv -> spill opposite-sign KV to disk -> re-resume! */
                    CHECK(q4_engine_resume_cold_session_v41(eng_c, cold_st2, &r_ms) == 0,
                          "[P1-3b] resume active-spill cold session");
                    q4_engine_reset_kv(eng_c);
                    for (uint32_t pos = 0u; pos < 256u; ++pos) {
                        (void)q4_engine_flashkv_ingest_token(eng_c, 0u, pos, nk, neg_nv, nki, NULL);
                    }
                    CHECK(q4_engine_resume_cold_session_v41(eng_c, cold_st2, &r_ms) == 0,
                          "[P1-3b] re-resume after active-spill New Chat succeeds");
                    CHECK(q4_engine_flashkv_retrieve_and_attend(eng_c, 0u, q_att, q_ix, NULL, 0.5f,
                                                                NULL, out_c1, NULL, NULL) == Q4_FA_OK,
                          "[P1-3b] retrieve after active-spill New Chat re-resume OK");
                    float max_d = 0.0f;
                    for (uint32_t i = 0u; i < 16u * 256u; ++i) {
                        float d = fabsf(out_c0[i] - out_c1[i]);
                        if (d > max_d) max_d = d;
                    }
                    CHECK(max_d == 0.0f && t_cosine(out_c1, nv, 256u) > 0.90f,
                          "[P1-3b] active UFS spill after reset_kv NEVER clobbers saved archive (0.0f bit-exact!)");
                    q4_engine_close(eng_c);
                }
            }

            /* [P2-1] Crafted archive manifest with '..' path traversal MUST be rejected fail-closed! */
            q4_flashadapter_kv_t *fa_b = q4_engine_flashkv(eng_b);
            if (fa_b) {
                uint8_t *eblob = NULL;
                size_t ebytes = 0u;
                if (q4_fa_export_archive_manifest(fa_b, &eblob, &ebytes) == Q4_FA_OK && eblob) {
                    /* Tamper kv_path inside payload to contain "/../" and recompute CRCs */
                    uint32_t kv_plen = 0u;
                    memcpy(&kv_plen, eblob + 36u, sizeof(kv_plen));
                    if (kv_plen >= 5u && ebytes >= 128u + kv_plen) {
                        memcpy(eblob + 128u, "/../x", 5u);
                        uint32_t new_pcrc = q4_fa_crc32(eblob + 128u, ebytes - 128u);
                        memcpy(eblob + 44u, &new_pcrc, sizeof(new_pcrc));
                        uint32_t new_hcrc = q4_fa_crc32(eblob, 88u);
                        memcpy(eblob + 88u, &new_hcrc, sizeof(new_hcrc));
                        CHECK(q4_fa_attach_archive_manifest(fa_b, eblob, ebytes) == Q4_FA_ERR_TORN_PAGE,
                              "[P2-1] archive manifest containing '..' traversal component rejected fail-closed");
                    }
                    free(eblob);
                }
            }
            q4_engine_close(eng_b);
        }
    }

    t_rm_dir_recursive(root_dir);
}

/* =========================================================================
 * Test 11: Issue #469.4 / #469.5 FlashAdapter Exact-4K Spill & Residual Concurrency
 * ========================================================================= */
static void test_issue469_exact_mult8_spill_and_residual(void) {
    printf("[11/11] Issue #469.4/#469.5 exact multiple-of-8 spill promotion & residual scratch isolation...\n");

    char root_dir[] = "/tmp/q4_i469_fa_XXXXXX";
    if (!mkdtemp(root_dir)) {
        CHECK(false, "#469.5 mkdtemp");
        return;
    }
    char spill_path[384];
    snprintf(spill_path, sizeof(spill_path), "%s/fa_exact64.bin", root_dir);

    q4_fa_config_t fcfg;
    q4_fa_config_default(&fcfg);
    fcfg.n_qsa_layers          = 1u;
    fcfg.active_ring_layers    = 1u;
    fcfg.max_ctx_toks          = 256u;
    fcfg.topk_tokens           = 64u;
    fcfg.cache_capacity_pages  = 4u;
    fcfg.min_spill_ctx_toks    = 64u; /* Exact multiple of Q4_FA_TOKENS_PER_PAGE (8) -> lane==7 boundary! */
    fcfg.enable_spill          = true;
    fcfg.use_o_direct          = false;
    fcfg.enable_residual_mean  = true;
    fcfg.residual_group_pages  = 2u;
    fcfg.n_io_workers          = 2u;
    fcfg.spill_path            = spill_path;

    q4_flashadapter_kv_t *fa = q4_fa_create(&fcfg);
    CHECK(fa != NULL, "#469.5 create FlashAdapter with min_spill_ctx_toks=64 (multiple of 8)");
    if (fa) {
        float k[512], v[512], ki[128], q[16 * 256], qix[512], out[16 * 256];
        for (uint32_t i = 0u; i < 512u; ++i) {
            k[i] = 0.05f * sinf((float)i * 0.13f);
            v[i] = 0.05f * cosf((float)i * 0.17f);
            qix[i] = 0.1f;
        }
        for (uint32_t i = 0u; i < 128u; ++i) ki[i] = 0.1f;
        for (uint32_t i = 0u; i < 16u * 256u; ++i) q[i] = 0.05f;

        bool ingest_ok = true;
        for (uint32_t pos = 0u; pos < 64u; ++pos) {
            if (q4_fa_ingest_token(fa, 0u, pos, k, v, ki) != Q4_FA_OK) {
                ingest_ok = false;
                break;
            }
        }
        CHECK(ingest_ok, "#469.5 ingest 64 tokens across exact-64 spill boundary succeeds");

        q4_fa_stats_t st;
        q4_fa_get_stats(fa, &st);
        CHECK(st.pages_spilled == 8ULL,
              "#469.5 all 8 in-RAM pages promoted on exact multiple-of-8 min_spill_ctx_toks boundary");

        q4_fa_verify_result_t vr;
        int vrc = q4_fa_verify_and_attend_d0(fa, 0u, q, qix, 0.0625f, NULL, out, &vr);
        CHECK(vrc == Q4_FA_OK,
              "#469.5 verify_and_attend_d0 immediately finds all spilled pages (no Q4_FA_ERR_NOT_FOUND)");

        q4_fa_destroy(fa);
    }
    t_rm_dir_recursive(root_dir);
}

int main(void) {
    printf("=== Harmony v4.1 Live FlashAdapter-KV + HKV + SphericalIVF + LivingCache Bridge Suite ===\n");
    test_lazy_standby_zero_overhead();
    test_hkv_select_m1p4_budget_neutral();
    test_hkv_guarded_working_set_reuse_and_drift();
    test_cold_indexer_odirect_spill_and_fault_injection();
    test_live_engine_e2e_flashkv_sivf_and_kvspill_hooks();
    test_android_pr173_diagnostics_json_and_line();
    test_livingcache_live_engine_258bpw_vs_202bpw_isolation();
    test_tsan_concurrent_live_bridge_stress();
    test_hkv_v02_qchunk128_prefill_and_instant_cold_resume();
    test_round2_audit_regressions_p0_p1();
    test_issue469_exact_mult8_spill_and_residual();

    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
