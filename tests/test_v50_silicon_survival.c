/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026-2027 Harmony Contributors
 *
 * tests/test_v50_silicon_survival.c - Comprehensive Unit Tests for Harmony v5.0
 *   KV Correctness, HKV #24/#47/#49/#54/#62/#65, qsa-hisparse #6/#11/#13,
 *   IRIDIS Guards, Mobiinfer #351/#377/#379/#465/#820/#830,
 *   llama.cpp #35557/#36343/#36494, and Edge0 #237/#334/#341 Survival Guards.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q4_cdsp_health_guard.h"
#include "q4_fastrpc_va_ledger.h"
#include "q4_flashadapter_kv.h"
#include "q4_hkv_v051.h"
#include "q4_kv_snapshot.h"
#include "q4_runtime.h"
#include "thermal_guard.h"
#include "think_loop_breaker.h"

/* Pull in qsa-hisparse #6 fast_topk >4096 guard directly for host verification */
#include "../dsp/qsa_moonshot_hvx.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
    } \
} while (0)

/* 1. Mobiinfer #820/#830: 13s THERMAL_STATUS_CRITICAL hysteresis */
static void test_01_thermal_critical_hysteresis_13s(void) {
    q4_thermal_guard_t *g = q4_thermal_guard_create();
    CHECK(g != NULL, "thermal guard create");
    if (!g) return;

    const uint64_t t0 = 1000ULL; /* 1000 ms */
    uint64_t sustained_ms = 0ULL;
    /* Transient CRITICAL spike (< 13s) must NOT hard-unload */
    CHECK(!q4_thermal_guard_should_hard_unload(g, Q4_THERMAL_CRITICAL, t0, &sustained_ms),
          "CRITICAL at t=0s does not instant-unload");
    CHECK(!q4_thermal_guard_should_hard_unload(g, Q4_THERMAL_CRITICAL, t0 + 12999ULL, &sustained_ms) &&
          sustained_ms == 12999ULL,
          "CRITICAL at t=12.999s still held by 13s hysteresis");
    /* Drop back to SEVERE clears hysteresis timer */
    CHECK(!q4_thermal_guard_should_hard_unload(g, Q4_THERMAL_SEVERE, t0 + 13000ULL, &sustained_ms) &&
          sustained_ms == 0ULL,
          "SEVERE resets CRITICAL hysteresis");
    /* New sustained CRITICAL >= 13s triggers hard-unload */
    const uint64_t t1 = 50000ULL;
    CHECK(!q4_thermal_guard_should_hard_unload(g, Q4_THERMAL_CRITICAL, t1, &sustained_ms),
          "second CRITICAL starts fresh at t1");
    CHECK(q4_thermal_guard_should_hard_unload(g, Q4_THERMAL_CRITICAL,
                                              t1 + Q4_THERMAL_CRITICAL_UNLOAD_HYSTERESIS_MS, &sustained_ms) &&
          sustained_ms >= Q4_THERMAL_CRITICAL_UNLOAD_HYSTERESIS_MS,
          "sustained CRITICAL >= 13s triggers hard-unload");
    /* EMERGENCY / SHUTDOWN always hard-unloads immediately */
    q4_thermal_guard_reset_critical_hysteresis(g);
    CHECK(q4_thermal_guard_should_hard_unload(g, Q4_THERMAL_EMERGENCY, t1, &sustained_ms),
          "EMERGENCY hard-unloads immediately");
    q4_thermal_guard_destroy(g);
}

/* 2. Edge0 #237/#341: 300-word "wrap" loop recovery + 100% Sacred Quran bypass */
static void test_02_wrap_loop_300w_and_quran_bypass(void) {
    q4_think_loop_breaker_t tlb;
    q4_tlb_init(&tlb, 151668, false, true);

    /* Feed 299 distinct non-looping tokens/words -> must NOT trigger wrap loop yet */
    for (int i = 0; i < 299; ++i) {
        (void)q4_tlb_push_piece(&tlb, 1000 + i, "word ", 5u, 2, false);
    }
    CHECK(!q4_tlb_wrap_recovery_triggered(&tlb), "299 distinct words does not trigger wrap loop");

    /* Now repeat an earlier 24-token span past >= 300 words -> triggers Q4_TLB_WRAP_LOOP_300W! */
    bool hit = false;
    for (int i = 0; i < (int)Q4_TLB_WRAP_SPAN_LEN; ++i) {
        if (q4_tlb_push_piece(&tlb, 1000 + 200 + i, "wrap ", 5u, 2, false)) hit = true;
    }
    CHECK(hit && q4_tlb_wrap_recovery_triggered(&tlb) && tlb.reason == Q4_TLB_WRAP_LOOP_300W,
          "300+ words with repeated 24-token wrap span triggers Q4_TLB_WRAP_LOOP_300W");

    /* Sacred Quran mode MUST 100% bypass 300-word wrap recovery! */
    q4_think_loop_breaker_t qtlb;
    q4_tlb_init(&qtlb, 151668, false, true);
    for (int i = 0; i < 360; ++i) {
        CHECK(!q4_tlb_push_piece(&qtlb, 2000 + (i % 24), "ayah ", 5u, 2, true),
              "Sacred Quran mode bypasses 300-word wrap loop recovery");
    }
    CHECK(!q4_tlb_wrap_recovery_triggered(&qtlb), "Sacred Quran wrap recovery remains false");
}

/* 3. llama.cpp #36343/#36494: Bit-56 VA hash preservation + 64-mapping UB cap + overlap guard */
static void test_03_fastrpc_va_bit56_and_64_cap(void) {
    const uint64_t va_lo = 0x0000000100000000ULL;
    const uint64_t va_56 = va_lo | (1ULL << 56u);
    CHECK(q4_va_hash_key_u64(va_lo, 4096ULL) != q4_va_hash_key_u64(va_56, 4096ULL),
          "llama.cpp#36343: bit-56 VA flip changes 64-bit hash (no 32-bit truncation)");

    /* Active mappings cap <= 64 (llama.cpp#36494) + VA range collision guard */
    q4_fastrpc_va_ledger_t ledger;
    CHECK(q4_va_ledger_init(&ledger, 0x8081u, 8u, true, 0ULL),
          "init v81 ext40 FastRPC VA ledger");
    q4_va_deny_reason_t reason = Q4_VA_ALLOW;

    for (uint32_t i = 0u; i < 63u; ++i) {
        const uint64_t base = 0x100000000ULL + (uint64_t)i * 0x1000000ULL;
        const uint64_t sz   = 0x00800000ULL;
        CHECK(q4_va_ledger_record_map(&ledger, 1u, sz, true, (int32_t)(100 + i),
                                      base, &reason) && reason == Q4_VA_ALLOW,
              "register non-overlapping VA mapping");
    }
    /* Overlapping VA range rejected with Q4_VA_DENY_VA_COLLISION */
    CHECK(!q4_va_ledger_check_64_mapping_cap(&ledger, 0x100000000ULL + 3ULL * 0x1000000ULL + 4096ULL,
                                             4096ULL, &reason) &&
          reason == Q4_VA_DENY_VA_COLLISION,
          "overlapping VA mapping rejected with Q4_VA_DENY_VA_COLLISION");
    /* 64th non-overlapping mapping allowed when count == 63 */
    CHECK(q4_va_ledger_check_64_mapping_cap(&ledger, 0x100000000ULL + 63ULL * 0x1000000ULL,
                                            0x00800000ULL, &reason) &&
          reason == Q4_VA_ALLOW,
          "64th non-overlapping mapping allowed");
    CHECK(q4_va_ledger_record_map(&ledger, 1u, 0x00800000ULL, true, 163,
                                  0x100000000ULL + 63ULL * 0x1000000ULL,
                                  &reason) && reason == Q4_VA_ALLOW,
          "register 64th mapping");
    /* 65th mapping rejected fail-closed by 64-mapping cap */
    CHECK(!q4_va_ledger_check_64_mapping_cap(&ledger, 0x900000000ULL, 4096ULL, &reason) &&
          reason == Q4_VA_DENY_SLOTS_EXHAUSTED,
          "65th mapping rejected by 64-mapping cap");
}

/* 4. Mobiinfer #351/#465/#377/#379 + IRIDIS 60% LMK */
static void test_04_oem_scudo_and_60pct_lmk(void) {
    /* Mobiinfer #351/#465: Scudo retry guard stops before 3rd retry (0,1 allowed; 2 blocked) */
    CHECK(q4_cdsp_scudo_allow_retry(0u), "Scudo retry 0 allowed");
    CHECK(q4_cdsp_scudo_allow_retry(1u), "Scudo retry 1 allowed");
    CHECK(!q4_cdsp_scudo_allow_retry(2u), "Scudo retry 2 (3rd attempt) blocked!");

    /* Mobiinfer #377/#379: Xiaomi HyperOS 1.5 GiB DMA-BUF & HONOR MagicOS 2 GiB cap */
    q4_dmabuf_oem_policy_t pol;
    q4_dmabuf_detect_oem_policy_ex("Xiaomi", "Xiaomi", "OS2.0.10", NULL, NULL,
                                   8ULL << 30, 0ULL, &pol);
    CHECK(pol.is_hyperos_or_miui && !pol.is_honor_magicos &&
          pol.cap_bytes == Q4_HYPEROS_DMABUF_CAP_BYTES,
          "HyperOS enforces 1.5 GiB DMA-BUF cap");

    q4_dmabuf_detect_oem_policy_ex("HONOR", "HONOR", NULL, NULL, "MagicOS 9.0",
                                   8ULL << 30, 0ULL, &pol);
    CHECK(pol.is_honor_magicos && !pol.is_hyperos_or_miui &&
          pol.cap_bytes == Q4_MAGICOS_DMABUF_CAP_BYTES,
          "HONOR MagicOS enforces 2 GiB DMA-BUF cap");

    /* IRIDIS 60% MemTotal LMK cutoff */
    const double   mem_8gb_mb = 8192.0;
    const uint64_t b60        = q4_lmk_60pct_budget_bytes(mem_8gb_mb);
    CHECK(b60 == ((uint64_t)(mem_8gb_mb * 1024.0 * 1024.0) * 60ULL) / 100ULL,
          "IRIDIS 60% LMK budget exact");
    CHECK(!q4_lmk_exceeds_60pct(b60, mem_8gb_mb), "RSS == 60% within LMK budget");
    CHECK(q4_lmk_exceeds_60pct(b60 + 1ULL, mem_8gb_mb), "RSS > 60% triggers LMK cutoff");
}

/* 5. IRIDIS KvPrefixCache invalidation key + Adreno F16 KV guard */
static void test_05_iridis_prefix_key_and_adreno_f16(void) {
    q4_cache_identity_t id;
    memset(&id, 0, sizeof(id));
    memset(id.model_sha256, 0x11, 32u);
    memset(id.tokenizer_sha256, 0x22, 32u);
    memset(id.quant_profile_hash, 0x33, 32u);
    id.rope_theta = 1.0e7;
    id.n_layers   = 40u;
    id.n_kv_heads = 2u;
    id.head_dim   = 256u;

    q4_iridis_cache_env_t e1, e2;
    memset(&e1, 0, sizeof(e1));
    e1.ctx_len = 16384u;
    e1.batch_k = 128u;
    memset(e1.mmproj_sha256, 0xAA, 32u);
    snprintf(e1.gpu_driver_fp, sizeof(e1.gpu_driver_fp), "Adreno-840-v800.1");
    snprintf(e1.os_build_fp,   sizeof(e1.os_build_fp),   "Android16-BP2A");

    uint8_t k1[32], k2[32];
    CHECK(q4_iridis_prefix_invalidation_key(&id, &e1, k1) == 0, "IRIDIS key base OK");

    /* Changing any of ctx_len, batch_k, mmproj, gpu_driver, os_build invalidates key */
    e2 = e1; e2.ctx_len = 32768u;
    CHECK(q4_iridis_prefix_invalidation_key(&id, &e2, k2) == 0 && memcmp(k1, k2, 32u) != 0,
          "IRIDIS ctx_len change invalidates key");
    e2 = e1; e2.batch_k = 64u;
    CHECK(q4_iridis_prefix_invalidation_key(&id, &e2, k2) == 0 && memcmp(k1, k2, 32u) != 0,
          "IRIDIS batch_k change invalidates key");
    e2 = e1; e2.mmproj_sha256[0] ^= 0x01u;
    CHECK(q4_iridis_prefix_invalidation_key(&id, &e2, k2) == 0 && memcmp(k1, k2, 32u) != 0,
          "IRIDIS mmproj_sha256 change invalidates key");
    e2 = e1; snprintf(e2.gpu_driver_fp, sizeof(e2.gpu_driver_fp), "Adreno-840-v801.0");
    CHECK(q4_iridis_prefix_invalidation_key(&id, &e2, k2) == 0 && memcmp(k1, k2, 32u) != 0,
          "IRIDIS GPU driver change invalidates key");
    e2 = e1; snprintf(e2.os_build_fp, sizeof(e2.os_build_fp), "Android17-CP1A");
    CHECK(q4_iridis_prefix_invalidation_key(&id, &e2, k2) == 0 && memcmp(k1, k2, 32u) != 0,
          "IRIDIS OS build change invalidates key");

    /* Adreno F16 KV guard prevents "HHHH..." loop */
    bool dg = false;
    uint32_t fmt = q4_adreno_guard_kv_format(Q4_KV_FMT_FP16, true, true, &dg);
    CHECK(dg && fmt == Q4_KV_FMT_K8V4_G64, "Adreno F16 KV promoted to K8V4_G64 when v_center present");
    fmt = q4_adreno_guard_kv_format(Q4_KV_FMT_FP16, true, false, &dg);
    CHECK(dg && fmt == Q4_KV_FMT_INT8_SYM, "Adreno F16 KV promoted to INT8_SYM without v_center");
    fmt = q4_adreno_guard_kv_format(Q4_KV_FMT_FP16, false, true, &dg);
    CHECK(!dg && fmt == Q4_KV_FMT_FP16, "Non-Adreno host preserves FP16 KV");
}

/* 6. HKV #24/#49/#65 + 256-FD cap + qsa-hisparse #6 fast_topk >4096 guard */
static void test_06_hkv_guards_and_hisparse_fast_topk(void) {
    /* 256-FD hard cap in _L4FDPool */
    q4_hkv_fdpool_config_t fpc;
    q4_hkv_fdpool_config_default(&fpc);
    fpc.max_open_fds        = 999u;
    fpc.enable_rlimit_clamp = false;
    q4_hkv_fdpool_t *pool = q4_hkv_fdpool_create(&fpc);
    CHECK(pool != NULL, "fdpool create with oversized request");
    if (pool) {
        q4_hkv_fdpool_stats_t st;
        q4_hkv_fdpool_get_stats(pool, &st);
        CHECK(st.max_open_fds == 256u, "HKV EMFILE guard hard-caps max_open_fds at 256");
        q4_hkv_fdpool_destroy(pool);
    }

    /* HKV #24/#26/#49: 4 KiB disk pages + certified .xq <= 2 MiB scratch + SBOX<=32 */
    CHECK(q4_hkv_validate_xq_policy(4096u, 2ULL * 1024ULL * 1024ULL, 32u, true) == Q4_HKV_OK,
          "HKV #24/#49 accepts 4 KiB page + 2 MiB scratch + SBOX-32");
    CHECK(q4_hkv_validate_xq_policy(16384u, 1024ULL * 1024ULL, 32u, true) == Q4_HKV_ERR_INVALID_ARG,
          "HKV #24 rejects non-4 KiB logical disk page");
    CHECK(q4_hkv_validate_xq_policy(4096u, (2ULL * 1024ULL * 1024ULL) + 1ULL, 32u, true) == Q4_HKV_ERR_BUDGET,
          "HKV #49 rejects > 2 MiB certified .xq scratch");
    CHECK(q4_hkv_validate_xq_policy(4096u, 1024ULL * 1024ULL, 64u, true) == Q4_HKV_ERR_INVALID_ARG,
          "HKV #24/#26 rejects SBOX-64 when exact certified .xq recall required");

    /* HKV #65: High-GQA 16:1 attention (32 Q heads, 2 KV heads) via ZRA prefill */
    q4_hkv_zra_config_t zc;
    q4_hkv_zra_config_default(&zc);
    zc.mode                 = Q4_HKV_PREFILL_MODE_LAYERWISE;
    zc.n_qsa_layers         = 1u;
    zc.prefill_tokens       = 16u;
    zc.q_chunk              = 16u;
    zc.archive_chunk_tokens = 8u;
    zc.hot_window           = 8u;
    q4_hkv_zra_prefill_t *zra = q4_hkv_zra_prefill_create(&zc, NULL, NULL, NULL, NULL, NULL);
    CHECK(zra != NULL, "HKV #47 ZRA prefill create OK");
    if (zra) {
        CHECK(q4_hkv_zra_begin_layer(zra, 0u) == Q4_HKV_OK, "ZRA begin layer 0");
        float *k16 = (float *)calloc(16u * 512u, sizeof(float));
        float *v16 = (float *)calloc(16u * 512u, sizeof(float));
        float *q32 = (float *)calloc(16u * 32u * 256u, sizeof(float));
        float *o32 = (float *)calloc(16u * 32u * 256u, sizeof(float));
        for (uint32_t i = 0u; i < 16u * 512u; ++i) { k16[i] = 0.05f; v16[i] = 1.0f; }
        for (uint32_t i = 0u; i < 16u * 32u * 256u; ++i) { q32[i] = 0.05f; }
        CHECK(q4_hkv_zra_append_qchunk(zra, 0u, k16, v16, NULL, 16u) == Q4_HKV_OK,
              "ZRA append 16 tokens");
        CHECK(q4_hkv_zra_attend_qchunk_gqa_ex(zra, 0u, q32, 16u, 32u, 2u, 0.0625f, o32) == Q4_HKV_OK,
              "HKV #65 high-GQA 16:1 (32Q:2KV) attention OK");
        CHECK(fabsf(o32[31u * 256u + 0u] - 1.0f) < 1e-4f,
              "HKV #65 high-GQA 16:1 head 31 exact output == 1.0f");
        /* Invalid ratio > 16:1 rejected */
        CHECK(q4_hkv_zra_attend_qchunk_gqa_ex(zra, 0u, q32, 16u, 64u, 2u, 0.0625f, o32) == Q4_HKV_ERR_INVALID_ARG,
              "HKV #65 rejects invalid 32:1 GQA ratio");
        free(k16); free(v16); free(q32); free(o32);
        q4_hkv_zra_prefill_destroy(zra);
    }

    /* qsa-hisparse #6: fast_topk > 4096 overflow check (n = 8192 with tiny scratch!) */
    const uint32_t n_big = 8192u;
    const uint32_t k_cap = 16u;
    float    *in_sc  = (float *)malloc((size_t)n_big * sizeof(float));
    uint32_t *in_bk  = (uint32_t *)malloc((size_t)n_big * sizeof(uint32_t));
    uint32_t  tiny_scr[64];
    float     out_sc[16];
    uint32_t  out_bk[16];
    for (uint32_t i = 0u; i < n_big; ++i) {
        in_sc[i] = (float)(i % 100u) * 0.1f;
        in_bk[i] = i;
    }
    in_sc[7777] = 999.0f;
    in_sc[5123] = 888.0f;
    uint32_t n_out = qsa_hvx_topk_emit_exact_ex(in_sc, in_bk, n_big, k_cap,
                                                tiny_scr, 64u, out_sc, out_bk);
    CHECK(n_out == k_cap, "qsa-hisparse #6 fast_topk n=8192 returns exact k_cap without overflow");
    bool found_7777 = false, found_5123 = false;
    for (uint32_t i = 0u; i < n_out; ++i) {
        if (out_bk[i] == 7777u) found_7777 = true;
        if (out_bk[i] == 5123u) found_5123 = true;
    }
    CHECK(found_7777 && found_5123, "qsa-hisparse #6 fast_topk n=8192 preserves exact top-2 winners");
    free(in_sc);
    free(in_bk);
}

/* 7. Harmony v5.0 (Track 5.0-0C): Millie-2 Eq. 4 RBA (>=64K / +0.5 sigma floor, <=16K 0-ULP native)
 *    & HKV #58 BrowSA + mnemo-kv page_frac=3/32 adaptive page budget (4 KiB pages, Sacred Quran b=0). */
static bool test_rba_res_bm(void *ctx, uint32_t page_id) {
    const uint8_t *bm = (const uint8_t *)ctx;
    return bm && bm[page_id] != 0u;
}

static void test_07_millie2_eq4_rba_and_browsa_adaptive_budget(void) {
    /* Runtime kill-switch env parsers */
    CHECK(q4_fa_parse_rba_enable_env(NULL) && q4_fa_parse_rba_enable_env("") &&
          q4_fa_parse_rba_enable_env("1") && q4_fa_parse_rba_enable_env("auto"),
          "HARMONY_V5_RBA_ENABLE default/1/auto enables RBA (strictly >= 64K)");
    CHECK(!q4_fa_parse_rba_enable_env("0") && !q4_fa_parse_rba_enable_env("off") &&
          !q4_fa_parse_rba_enable_env("false"),
          "HARMONY_V5_RBA_ENABLE=0/off/false kills RBA");
    CHECK(q4_fa_parse_browsa_enable_env(NULL) && q4_fa_parse_browsa_enable_env("1"),
          "HARMONY_V5_BROWSA_ENABLE default/1 enables BrowSA (strictly > 16K)");
    CHECK(!q4_fa_parse_browsa_enable_env("0") && !q4_fa_parse_browsa_enable_env("off"),
          "HARMONY_V5_BROWSA_ENABLE=0/off kills BrowSA");

    /* Part A: <= 16K context MUST stay 100% 0-ULP native for BOTH RBA and BrowSA! */
    {
        const uint32_t n_tok16k  = 16384u;
        const uint32_t n_r4_16k  = n_tok16k / 4u;
        const uint32_t n_pg_16k  = n_tok16k / 8u;
        float   *r4 = (float *)malloc((size_t)n_r4_16k * sizeof(float));
        uint8_t *bm = (uint8_t *)calloc(n_pg_16k, 1u);
        for (uint32_t i = 0u; i < n_r4_16k; ++i) {
            r4[i] = 1.0f + 0.01f * (float)(i % 97u);
        }
        /* Mark every odd page resident to maximize potential perturbation if guard failed */
        for (uint32_t p = 0u; p < n_pg_16k; ++p) bm[p] = (uint8_t)(p & 1u);

        uint32_t ref_ids[Q4_FA_MAX_PREFETCH_PAGES], rba_ids[Q4_FA_MAX_PREFETCH_PAGES];
        float    ref_sc[Q4_FA_MAX_PREFETCH_PAGES],  rba_sc[Q4_FA_MAX_PREFETCH_PAGES];
        uint32_t n_ref = 0u, n_rba = 0u;
        bool     applied = true;
        float    bonus   = 1.0f;
        CHECK(q4_fa_select_topk_pages_from_r4_hkv(r4, n_r4_16k, n_tok16k, 256u, 0u, false,
                                                  NULL, false, ref_ids, ref_sc, &n_ref, NULL) == Q4_FA_OK,
              "16K native top-k baseline OK");
        /* Pass hostile min_ctx=1024 and sigma=2.0 -> MUST still stay 0-ULP native (< 64K floor!) */
        CHECK(q4_fa_select_topk_pages_from_r4_rba(r4, n_r4_16k, n_tok16k, 256u, 0u, false,
                                                  NULL, false, test_rba_res_bm, bm,
                                                  true, false, 2.0f, 1024u,
                                                  rba_ids, rba_sc, &n_rba, NULL,
                                                  &applied, &bonus) == Q4_FA_OK,
              "16K RBA selection call OK");
        CHECK(!applied && bonus == 0.0f && n_rba == n_ref &&
              memcmp(ref_ids, rba_ids, (size_t)n_ref * sizeof(uint32_t)) == 0 &&
              memcmp(ref_sc,  rba_sc,  (size_t)n_ref * sizeof(float)) == 0,
              "Millie-2 Eq. 4 RBA at <= 16K is 100% 0-ULP bit-exact native (avoids 16K coding dip)");
        CHECK(q4_fa_browsa_adaptive_page_budget(r4, n_r4_16k, n_tok16k, 256u, true, false, NULL) == 256u,
              "HKV #58 BrowSA at <= 16K is 100% 0-ULP native (returns exact 256 pages)");
        free(r4);
        free(bm);
    }

    /* Part B: >= 64K context enforces bounded +0.5 sigma bonus, promotes +0.30s resident,
     * does NOT over-promote +0.75s resident, and respects Sacred Quran b=0 + kill-switch! */
    {
        const uint32_t n_tok64k = 65536u;
        const uint32_t n_r4_64k = n_tok64k / 4u; /* 16384 */
        const uint32_t n_pg_64k = n_tok64k / 8u; /* 8192 */
        float   *r4 = (float *)malloc((size_t)n_r4_64k * sizeof(float));
        uint8_t *bm = (uint8_t *)calloc(n_pg_64k, 1u);
        /* Construct deterministic distribution with exact known std ~ 1.0 */
        for (uint32_t p = 0u; p < n_pg_64k; ++p) {
            float v = (p & 1u) ? 2.0f : 0.0f;
            r4[2u * p] = v;
            r4[2u * p + 1u] = v;
        }
        /* Top-3 strong cold anchors + 1 near-tie resident (-0.30s) + 1 far resident (-0.75s) */
        const uint32_t k_sel = 4u;
        r4[2u * 10u] = 10.0f; r4[2u * 10u + 1u] = 10.0f; /* cold #1 */
        r4[2u * 11u] = 10.0f; r4[2u * 11u + 1u] = 10.0f; /* cold #2 */
        r4[2u * 12u] = 10.0f; r4[2u * 12u + 1u] = 10.0f; /* cold #3 */
        r4[2u * 13u] =  9.0f; r4[2u * 13u + 1u] =  9.0f; /* cold #4 (cutoff = 9.0) */
        r4[2u * 20u] =  8.7f; r4[2u * 20u + 1u] =  8.7f; /* resident, trails by 0.30s -> MUST promote! */
        r4[2u * 21u] =  8.2f; r4[2u * 21u + 1u] =  8.2f; /* resident, trails by 0.80s > 0.50s -> MUST NOT promote! */
        bm[20u] = 1u;
        bm[21u] = 1u;

        float std_est = 0.0f;
        /* Hostile sigma=5.0 MUST be hard-capped to +0.5 sigma! */
        float bon_cap = q4_fa_rba_compute_sigma_bonus(r4, n_r4_64k, n_tok64k,
                                                      true, false, 5.0f, 65536u, &std_est);
        CHECK(std_est > 0.95f && std_est < 1.15f && fabsf(bon_cap - 0.5f * std_est) < 1e-4f,
              "Millie-2 Eq. 4 RBA at 64K hard-caps hostile sigma=5.0 to exact +0.5 sigma");

        uint32_t out_ids[16];
        float    out_sc[16];
        uint32_t n_out = 0u;
        bool applied = false;
        float bon_used = 0.0f;
        CHECK(q4_fa_select_topk_pages_from_r4_rba(r4, n_r4_64k, n_tok64k, k_sel, 0u, false,
                                                  NULL, false, test_rba_res_bm, bm,
                                                  true, false, 5.0f, 65536u,
                                                  out_ids, out_sc, &n_out, NULL,
                                                  &applied, &bon_used) == Q4_FA_OK,
              "64K RBA selection OK");
        bool has20 = false, has21 = false;
        for (uint32_t i = 0u; i < n_out; ++i) {
            if (out_ids[i] == 20u) has20 = true;
            if (out_ids[i] == 21u) has21 = true;
        }
        CHECK(applied && bon_used > 0.45f && bon_used < 0.60f && has20 && !has21,
              "64K RBA (+0.5s cap) promotes +0.30s resident page 20 and rejects +0.80s page 21");

        /* Sacred Quran hard b=0 bypass at 64K -> exact 0-ULP native (page 13 wins, page 20 excluded!) */
        uint32_t q_ids[16], ref_ids[16];
        float    q_sc[16],  ref_sc[16];
        uint32_t n_q = 0u, n_ref = 0u;
        CHECK(q4_fa_select_topk_pages_from_r4_hkv(r4, n_r4_64k, n_tok64k, k_sel, 0u, false,
                                                  NULL, false, ref_ids, ref_sc, &n_ref, NULL) == Q4_FA_OK,
              "64K native reference OK");
        applied = true; bon_used = 1.0f;
        CHECK(q4_fa_select_topk_pages_from_r4_rba(r4, n_r4_64k, n_tok64k, k_sel, 0u, false,
                                                  NULL, false, test_rba_res_bm, bm,
                                                  true, true /* sacred_quran_mode */, 0.5f, 65536u,
                                                  q_ids, q_sc, &n_q, NULL,
                                                  &applied, &bon_used) == Q4_FA_OK,
              "64K Sacred Quran RBA call OK");
        CHECK(!applied && bon_used == 0.0f && n_q == n_ref &&
              memcmp(q_ids, ref_ids, (size_t)n_ref * sizeof(uint32_t)) == 0 &&
              memcmp(q_sc,  ref_sc,  (size_t)n_ref * sizeof(float)) == 0,
              "Sacred Quran mode enforces 100% hard b=0 0-ULP RBA bypass even at 64K");

        /* Kill-switch rba_enabled=false at 64K -> exact 0-ULP native */
        applied = true;
        CHECK(q4_fa_select_topk_pages_from_r4_rba(r4, n_r4_64k, n_tok64k, k_sel, 0u, false,
                                                  NULL, false, test_rba_res_bm, bm,
                                                  false, false, 0.5f, 65536u,
                                                  q_ids, q_sc, &n_q, NULL,
                                                  &applied, &bon_used) == Q4_FA_OK &&
              !applied && memcmp(q_ids, ref_ids, (size_t)n_ref * sizeof(uint32_t)) == 0,
              "HARMONY_V5_RBA_ENABLE=0 kill-switch enforces 0-ULP native at 64K");

        /* HKV #58 BrowSA + mnemo-kv page_frac=3/32 at 20K & 64K:
         * (1) Diffuse flat scores -> keeps full 256 pages (0 recall loss)
         * (2) Concentrated needle scores -> trims smoothly within [64, 256] preserving 4 KiB pages
         * (3) Sacred Quran mode -> keeps full 256 pages unconditionally! */
        float conc_diff = 0.0f;
        uint32_t b_diff = q4_fa_browsa_adaptive_page_budget(r4, n_r4_64k, n_tok64k, 256u,
                                                            true, false, &conc_diff);
        CHECK(b_diff == 256u, "BrowSA preserves full 256 pages on diffuse 64K scores");

        /* Make sharply concentrated needle scores (top 16 pages >> rest) */
        for (uint32_t i = 0u; i < n_r4_64k; ++i) r4[i] = 0.1f;
        for (uint32_t p = 0u; p < 16u; ++p) { r4[2u * p] = 20.0f; r4[2u * p + 1u] = 20.0f; }
        float conc_sharp = 0.0f;
        uint32_t b_sharp = q4_fa_browsa_adaptive_page_budget(r4, n_r4_64k, n_tok64k, 256u,
                                                             true, false, &conc_sharp);
        CHECK(conc_sharp >= 2.0f && b_sharp >= Q4_FA_BROWSA_MIN_PAGES && b_sharp < 256u,
              "BrowSA trims concentrated 64K budget cleanly within [64, 256)");
        /* At 20K (2500 pages): page_frac=3/32 => ceil(2500*3/32)=235 < 256 */
        uint32_t b_20k = q4_fa_browsa_adaptive_page_budget(r4, 5000u, 20000u, 256u,
                                                           true, false, NULL);
        CHECK(b_20k >= Q4_FA_BROWSA_MIN_PAGES && b_20k <= 235u,
              "mnemo-kv page_frac=3/32 + BrowSA adapts 20K budget cleanly (4 KiB pages preserved)");
        CHECK(q4_fa_browsa_adaptive_page_budget(r4, n_r4_64k, n_tok64k, 256u,
                                                true, true /* sacred_quran */, NULL) == 256u,
              "Sacred Quran bypasses BrowSA (preserves full 256 pages)");
        CHECK(q4_fa_browsa_adaptive_page_budget(r4, n_r4_64k, n_tok64k, 256u,
                                                false /* kill-switch */, false, NULL) == 256u,
              "HARMONY_V5_BROWSA_ENABLE=0 kill-switch preserves full 256 pages");
        free(r4);
        free(bm);
    }
}

int main(void) {
    test_01_thermal_critical_hysteresis_13s();
    test_02_wrap_loop_300w_and_quran_bypass();
    test_03_fastrpc_va_bit56_and_64_cap();
    test_04_oem_scudo_and_60pct_lmk();
    test_05_iridis_prefix_key_and_adreno_f16();
    test_06_hkv_guards_and_hisparse_fast_topk();
    test_07_millie2_eq4_rba_and_browsa_adaptive_budget();
    printf("test_v50_silicon_survival: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
