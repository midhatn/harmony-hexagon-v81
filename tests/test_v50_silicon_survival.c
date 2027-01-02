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
#include <unistd.h>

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

    /* #469.9: wrapping dsp_va + aligned range MUST fail closed with Q4_VA_DENY_VA_COLLISION */
    CHECK(q4_va_ledger_init(&ledger, 0x8081u, 8u, true, 0ULL),
          "re-init FastRPC VA ledger for #469.9");
    CHECK(!q4_va_ledger_check_64_mapping_cap(&ledger, UINT64_MAX - 4095ULL, 8192ULL, &reason) &&
          reason == Q4_VA_DENY_VA_COLLISION,
          "#469.9: wrapping dsp_va + aligned rejected with Q4_VA_DENY_VA_COLLISION");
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

static void test_08_redteam_p1_p2_p3_regressions(void) {
    /* 1. [P2 #6] HKV #65 16:1 GQA (q_heads=16, kv_heads=1) tightly packed [n_sidecar, 1, 256] sidecar! */
    {
        const uint32_t qh = 16u, kvh = 1u, n_sc = 4u;
        float *q = (float *)calloc((size_t)qh * Q4_FA_HEAD_DIM, sizeof(float));
        float *out = (float *)calloc((size_t)qh * Q4_FA_HEAD_DIM, sizeof(float));
        /* Strictly allocate ONLY [n_sc * kvh * 256] FP16 elements so ASan catches any Q4_FA_KV_HEADS=2 OOB! */
        uint16_t *sk = (uint16_t *)calloc((size_t)n_sc * kvh * Q4_FA_HEAD_DIM, sizeof(uint16_t));
        uint16_t *sv = (uint16_t *)calloc((size_t)n_sc * kvh * Q4_FA_HEAD_DIM, sizeof(uint16_t));
        uint32_t spos[4] = { 0u, 1u, 2u, 3u };
        CHECK(q && out && sk && sv, "alloc 16:1 GQA sidecar test bufs");
        if (q && out && sk && sv) {
            for (uint32_t h = 0u; h < qh; ++h) q[h * Q4_FA_HEAD_DIM] = 1.0f;
            /* Token s=3 has largest K[0]=4.0 and V[0]=7.0; others have K[0]=0.0, V[0]=1.0 */
            for (uint32_t s = 0u; s < n_sc; ++s) {
                sk[s * Q4_FA_HEAD_DIM] = (s == 3u) ? 0x4400u /* 4.0f */ : 0x0000u /* 0.0f */;
                sv[s * Q4_FA_HEAD_DIM] = (s == 3u) ? 0x4700u /* 7.0f */ : 0x3C00u /* 1.0f */;
            }
            int rc = q4_fa_attend_pages_gqa_ex(q, qh, kvh, NULL, 0u,
                                               sk, sv, spos, n_sc, n_sc,
                                               1.0f, out);
            CHECK(rc == Q4_FA_OK && isfinite(out[0]) && out[0] > 6.0f && out[0] < 7.0f &&
                  fabsf(out[0] - out[15u * Q4_FA_HEAD_DIM]) < 1e-5f,
                  "P2 #6 regression: 16:1 GQA (kv_heads=1) indexes tightly-packed sidecar with 0 OOB");
        }
        free(q); free(out); free(sk); free(sv);
    }

    /* 2. [P2 #10] q4_va_ledger_record_map rejects overlapping sub-range intervals! */
    {
        q4_fastrpc_va_ledger_t ledger;
        CHECK(q4_va_ledger_init(&ledger, 0x8081u, 8u, true, 0ULL), "P2 #10: init VA ledger");
        q4_va_deny_reason_t why = Q4_VA_ALLOW;
        const uint64_t base_va = 0x0100000000ULL;
        CHECK(q4_va_ledger_record_map(&ledger, 1u, 16384u, true, 10, base_va, &why),
              "P2 #10: record initial 16 KiB mapping");
        CHECK(!q4_va_ledger_record_map(&ledger, 1u, 4096u, true, 11, base_va + 4096ULL, &why) &&
              why == Q4_VA_DENY_VA_COLLISION,
              "P2 #10 regression: record_map rejects overlapping sub-range VA interval");
        CHECK(q4_va_ledger_record_map(&ledger, 1u, 4096u, true, 12, base_va + 16384ULL, &why),
              "P2 #10: record_map allows adjacent non-overlapping VA interval");
    }

    /* 3. [P3 #15] Zero-length UTF-8 pieces must NOT inflate wrap_words_seen! */
    {
        q4_think_loop_breaker_t lb;
        q4_tlb_init(&lb, 151668, false, true);
        for (int i = 0; i < 400; ++i) {
            (void)q4_tlb_push_piece(&lb, 500 + (i % 16), "", 0u, 2, false);
        }
        CHECK(lb.wrap_words_seen == 0u && !q4_tlb_wrap_recovery_triggered(&lb),
              "P3 #15 regression: zero-length UTF-8 pieces do not inflate wrap_words_seen");
    }

    /* 4. [P3 #14] qsa_hvx_topk_emit_exact handles non-64-aligned n cleanly */
    {
        const uint32_t n = 130u;
        float    scores[130], out_s[8];
        uint32_t blks[130],   out_b[8];
        uint32_t scr[2048];
        for (uint32_t i = 0u; i < n; ++i) { scores[i] = (float)i * 0.25f; blks[i] = i; }
        uint32_t got = qsa_hvx_topk_emit_exact(scores, blks, n, 8u, scr, out_s, out_b);
        CHECK(got == 8u, "P3 #14 regression: qsa_hvx_topk_emit_exact succeeds for non-64-aligned n=130");
    }

    /* 5. [P2 #7, #9, #11, #12] Live CPU-ref engine: lazy HKV layerwise, IRIDIS ctx_len identity
     *    invalidation, thermal 13s hysteresis wiring, and FastRPC open-fail reset API! */
    {
        q4_fastrpc_dl_reset_open_fails();
        CHECK(q4_fastrpc_dl_get_open_fails() == 0u, "P2 #12: FastRPC Scudo fail counter resets to 0");

        q4_engine_config_t c1, c2;
        q4_engine_config_default(&c1);
        c1.cpu_ref_mode = true;
        c1.max_context  = 4096u;
        c1.flashkv_enable = true;
        c1.flashkv_enable_explicit = true;
        c2 = c1;
        c2.max_context = 8192u;

        q4_engine_t *e1 = q4_engine_open(&c1);
        q4_engine_t *e2 = q4_engine_open(&c2);
        CHECK(e1 != NULL && e2 != NULL, "open dual CPU-ref engines for IRIDIS/HKV/thermal checks");
        if (e1 && e2) {
            /* P2 #7: Lazy HKV layerwise must be inactive (0 dead allocs) before prefill_layer()! */
            CHECK(!q4_engine_hkv_layerwise_prefill_active(e1),
                  "P2 #7 regression: hkv_layerwise stays lazy (inactive) until first layerwise prefill");

            /* P2 #9: Changing max_context MUST produce distinct cache identities via IRIDIS binding! */
            q4_cache_identity_t id1, id2;
            CHECK(q4_engine_get_cache_identity(e1, &id1) == 0 &&
                  q4_engine_get_cache_identity(e2, &id2) == 0 &&
                  !q4_cache_identity_equal(&id1, &id2),
                  "P2 #9 regression: IRIDIS env binding invalidates cache identity when max_context changes");

            /* P2 #11: Thermal hard-unload hysteresis wired on live engine (CRITICAL at t=0 -> false) */
            q4_engine_set_thermal_status(e1, Q4_THERMAL_CRITICAL);
            uint64_t sust = 999ULL;
            CHECK(!q4_engine_thermal_should_hard_unload(e1, &sust) && sust < Q4_THERMAL_CRITICAL_UNLOAD_HYSTERESIS_MS,
                  "P2 #11 regression: CRITICAL thermal status wired with 13s hysteresis guard");
            CHECK(q4_engine_num_experts(e1) == Q4_NUM_EXPERTS,
                  "P1 #4 helper: q4_engine_num_experts returns model expert count");
        }
        q4_engine_close(e1);
        q4_engine_close(e2);
    }

    /* 6. Issue #469 regressions: HKV SBOX unclamped width / NULL boxes, tier overflow,
     *    thermal probe symlink/header fail-closed, CDSP sentinel symlink guard. */
    {
        /* #469.3: sbox_width_blks clamped <= n_r4_blocks & NULL boxes refused */
        float bk[8u * Q4_FA_IDX_DIM];
        memset(bk, 0, sizeof(bk));
        q4_hkv_sbox_index_t sidx;
        CHECK(q4_hkv_sbox_index_build_f32(&sidx, bk, 8u, 0x40000001u) == Q4_HKV_OK &&
              sidx.sbox_width_blks == 8u && sidx.n_sboxes == 1u,
              "#469.3: sbox_index_build_f32 clamps oversized sbox_width_blks to n_r4_blocks");
        q4_hkv_sbox_index_destroy(&sidx);

        q4_hkv_sbox_index_t bad_idx;
        memset(&bad_idx, 0, sizeof(bad_idx));
        bad_idx.n_sboxes = 1u;
        bad_idx.total_r4_blocks = 8u;
        bad_idx.sbox_width_blks = 8u;
        bad_idx.boxes = NULL;
        float qix[Q4_FA_IDX_Q_FLOATS];
        memset(qix, 0, sizeof(qix));
        uint32_t out_b[4] = { 0 }, out_n = 0u;
        CHECK(q4_hkv_sbox_stage1a_topk(&bad_idx, qix, 4u, 0.0f, Q4_HKV_SBOX_RANK_UB_ONLY,
                                       0u, NULL, NULL, out_b, NULL, &out_n, NULL) == Q4_HKV_ERR_INVALID_ARG,
              "#469.3: sbox_stage1a_topk refuses NULL idx->boxes");

        /* #469.11: HKV tier_evaluate rejects uint64_t overflow & handles UINT32_MAX sbox_w safely */
        q4_hkv_tier_controller_t tctrl;
        q4_hkv_tier_controller_init(&tctrl);
        q4_hkv_tier_input_t tin;
        memset(&tin, 0, sizeof(tin));
        tin.requested_mode      = Q4_HKV_TIER_AUTO;
        tin.total_device_ram_mb = 16384.0;
        tin.mem_avail_mb        = 8192.0;
        tin.n_qsa_layers        = 10u;
        tin.context_len_toks    = 32768u;
        tin.sbox_width_blks     = UINT32_MAX;
        tin.moe_budget_bytes    = UINT64_MAX - 1024ULL;
        tin.engram_budget_bytes = 2048ULL;
        q4_hkv_tier_decision_t tdec;
        CHECK(q4_hkv_tier_evaluate(&tctrl, &tin, 1000ULL, &tdec) == Q4_HKV_ERR_OVERFLOW,
              "#469.11: q4_hkv_tier_evaluate fails closed on uint64_t RAM budget overflow");

        /* #469.13 & #469.15: symlink refusal in q4_rm_probe_exact_dense_bytes & sentinel loader */
        char tmpl[] = "/tmp/q4_i469_XXXXXX";
        char *td = mkdtemp(tmpl);
        CHECK(td != NULL, "#469 tmpdir created");
        if (td) {
            char real_f[256], link_f[256];
            snprintf(real_f, sizeof(real_f), "%s/real.bin", td);
            snprintf(link_f, sizeof(link_f), "%s/link.bin", td);
            FILE *fp = fopen(real_f, "wb");
            if (fp) {
                uint8_t zeros[256];
                memset(zeros, 0, sizeof(zeros));
                fwrite(zeros, 1u, sizeof(zeros), fp);
                fclose(fp);
            }
            if (symlink(real_f, link_f) == 0) {
                q4_rm_dense_probe_t probe;
                CHECK(q4_rm_probe_exact_dense_bytes(link_f, &probe) != 0,
                      "#469.13: q4_rm_probe_exact_dense_bytes rejects symlink via O_NOFOLLOW");
                /* Write a valid crash sentinel into real_f so following symlink would set prior_fail_count=5 */
                FILE *sfp = fopen(real_f, "wb");
                if (sfp) {
                    const char *sbody = "version=1\nin_progress=1\nfail_count=5\nlast_ts_ms=900\nlast_pid=42\nfingerprint=fp-test\n";
                    fwrite(sbody, 1u, strlen(sbody), sfp);
                    fclose(sfp);
                }
                q4_cdsp_sentinel_decision_t sdec;
                CHECK(q4_cdsp_sentinel_begin_probe(link_f, "fp-test", 1000ULL, 2u, 10000ULL, &sdec) == 0 &&
                      sdec.recovered_from_corrupt == 1u && sdec.prior_fail_count == 0u,
                      "#469.15: load_sentinel_file refuses symlink via O_NOFOLLOW (recovered_from_corrupt=1, target ignored)");
                unlink(link_f);
            }
            unlink(real_f);
            rmdir(td);
        }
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
    test_08_redteam_p1_p2_p3_regressions();
    printf("test_v50_silicon_survival: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
