/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026-2027 Harmony Contributors
 *
 * tests/test_v50_fitq207_loader.c - Unit & Negative Tests for FORMAT.md v2.0.7
 *   1. meta.required_features fail-closed (unknown, unsorted, duplicate, known)
 *   2. #98 meta.source_files["config.json"].sha256 vs meta.model.config_sha256
 *   3. meta.source_files filename allowlist & path-traversal rejection
 *   4. §1.3.1 exact_block_float (FP8 E4M3, FP8 E5M2, FP4 E2M1 low=left, E8M0/F32/F16/BF16,
 *      partial edge blocks, E8M0 b==255 refusal, NaN/Inf/overflow refusal, matvec)
 *   5. hexagon-sdk#1 SM8750/v79 HVX FP8 hard-ban check
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "q4_fitq207_loader.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (cond) {                                                                   \
            g_pass++;                                                                 \
        } else {                                                                      \
            g_fail++;                                                                 \
            fprintf(stderr, "[FITQ207 FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);   \
        }                                                                             \
    } while (0)

static void test_required_features_fail_closed(void) {
    q4_fitq207_meta_info_t info;
    char err[256];

    const char *ok_empty = "{\"format\":\"FITQ\",\"version\":2,\"meta\":{\"a8_block_size\":128,\"partial\":null}}";
    CHECK(q4_fitq207_validate_meta_json(ok_empty, strlen(ok_empty), NULL, NULL, &info, err, sizeof(err)) == Q4_FITQ207_OK,
          "empty required_features passes");
    CHECK(!info.requires_exact_block_float && info.a8_block_size == 128u, "default flags & a8_block_size=128");

    const char *ok_ebf = "{\"meta\":{\"required_features\":[\"exact_block_float\"],\"partial\":null}}";
    CHECK(q4_fitq207_validate_meta_json(ok_ebf, strlen(ok_ebf), NULL, NULL, &info, err, sizeof(err)) == Q4_FITQ207_OK,
          "known exact_block_float passes");
    CHECK(info.requires_exact_block_float && info.n_required_features == 1u, "exact_block_float flag recorded");
    CHECK(q4_fitq207_validate_feature_consistency(&info, true, err, sizeof(err)) == Q4_FITQ207_OK,
          "feature consistency ok when EBF tensors present");
    CHECK(q4_fitq207_validate_feature_consistency(&info, false, err, sizeof(err)) == Q4_FITQ207_ERR_FEATURE_MISMATCH,
          "feature consistency rejects declared EBF without EBF tensors");

    const char *bad_unk = "{\"meta\":{\"required_features\":[\"ragged_expert_intermediate\"]}}";
    CHECK(q4_fitq207_validate_meta_json(bad_unk, strlen(bad_unk), NULL, NULL, &info, err, sizeof(err)) == Q4_FITQ207_ERR_UNKNOWN_FEATURE,
          "unknown required_features fails closed");

    const char *bad_dup = "{\"meta\":{\"required_features\":[\"exact_block_float\",\"exact_block_float\"]}}";
    CHECK(q4_fitq207_validate_meta_json(bad_dup, strlen(bad_dup), NULL, NULL, &info, err, sizeof(err)) == Q4_FITQ207_ERR_BAD_FEATURES_LIST,
          "duplicate required_features fails closed");

    const char *bad_partial = "{\"meta\":{\"partial\":{\"layers\":[0,1]}}}";
    CHECK(q4_fitq207_validate_meta_json(bad_partial, strlen(bad_partial), NULL, NULL, &info, err, sizeof(err)) == Q4_FITQ207_ERR_PARTIAL_OR_TRIM,
          "non-null meta.partial fails closed by default");

    const char *bad_trim = "{\"meta\":{\"trim\":{\"layers\":4,\"of\":40}}}";
    CHECK(q4_fitq207_validate_meta_json(bad_trim, strlen(bad_trim), NULL, NULL, &info, err, sizeof(err)) == Q4_FITQ207_ERR_PARTIAL_OR_TRIM,
          "non-null meta.trim fails closed by default");

    const char *bad_a8 = "{\"meta\":{\"a8_block_size\":96}}";
    CHECK(q4_fitq207_validate_meta_json(bad_a8, strlen(bad_a8), NULL, NULL, &info, err, sizeof(err)) == Q4_FITQ207_ERR_BAD_A8_BLOCK,
          "non-power-of-two a8_block_size fails closed");
}

static void test_source_files_and_config_sha98(void) {
    /* Exact SHA-256 of "{\"a\":1}" (7 bytes): 015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862 */
    const char *cfg_txt = "{\"a\":1}";
    const char *cfg_sha = "015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862";
    const char *base_sha = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";

    char meta[1024];
    snprintf(meta, sizeof(meta),
             "{\"format\":\"FITQ\",\"version\":2,\"meta\":{"
             "\"model\":{\"config_sha256\":\"%s\"},"
             "\"source_files\":{\"config.json\":{\"bytes\":7,\"sha256\":\"%s\"}}}}",
             base_sha, cfg_sha);

    q4_fitq207_meta_info_t info;
    char err[256];
    CHECK(q4_fitq207_validate_meta_json(meta, strlen(meta), NULL, NULL, &info, err, sizeof(err)) == Q4_FITQ207_OK,
          "#98 meta with distinct model.config_sha256 & source_files[config.json].sha256 parses");
    CHECK(info.has_config_json_source_file && info.has_base_model_config_sha256,
          "both hashes captured distinctly");
    CHECK(q4_fitq207_verify_config_json_bytes(&info, (const uint8_t *)cfg_txt, 7u) == Q4_FITQ207_OK,
          "#98 config.json verified against source_files[config.json].sha256");
    CHECK(q4_fitq207_verify_config_json_bytes(&info, (const uint8_t *)"{\"a\":2}", 7u) == Q4_FITQ207_ERR_CONFIG_SHA_MISMATCH,
          "#98 modified config.json rejected");

    /* On-disk file verification */
    char tmpl[] = "/tmp/q4_fitq207_XXXXXX";
    char *dir = mkdtemp(tmpl);
    CHECK(dir != NULL, "mkdtemp created");
    if (dir) {
        char cpath[256];
        snprintf(cpath, sizeof(cpath), "%s/config.json", dir);
        FILE *fp = fopen(cpath, "wb");
        CHECK(fp != NULL, "write config.json");
        if (fp) {
            fwrite(cfg_txt, 1u, 7u, fp);
            fclose(fp);
        }
        q4_fitq207_meta_opts_t opts = { false, false, true };
        CHECK(q4_fitq207_validate_meta_json(meta, strlen(meta), dir, &opts, &info, err, sizeof(err)) == Q4_FITQ207_OK &&
              info.config_json_verified,
              "#98 on-disk config.json matches source_files[config.json].sha256");
        unlink(cpath);
        CHECK(q4_fitq207_validate_meta_json(meta, strlen(meta), dir, &opts, &info, err, sizeof(err)) == Q4_FITQ207_ERR_CONFIG_IO,
              "#98 missing on-disk config.json fails when required");
        /* #469.7: optional mode allows genuine ENOENT, but MUST fail closed on symlink! */
        q4_fitq207_meta_opts_t opts_opt = { false, false, false };
        CHECK(q4_fitq207_validate_meta_json(meta, strlen(meta), dir, &opts_opt, &info, err, sizeof(err)) == Q4_FITQ207_OK &&
              !info.config_json_verified,
              "#469.7: optional mode tolerates genuine ENOENT config.json");
        char real_cfg[280];
        snprintf(real_cfg, sizeof(real_cfg), "%s/real_cfg.json", dir);
        FILE *rfp = fopen(real_cfg, "wb");
        if (rfp) { fwrite(cfg_txt, 1u, 7u, rfp); fclose(rfp); }
        if (symlink(real_cfg, cpath) == 0) {
            CHECK(q4_fitq207_validate_meta_json(meta, strlen(meta), dir, &opts_opt, &info, err, sizeof(err)) == Q4_FITQ207_ERR_CONFIG_IO,
                  "#469.7: symlink config.json fails closed even when require_config_json_verify==false");
            unlink(cpath);
        }
        unlink(real_cfg);
        rmdir(dir);
    }

    /* Filename security rejections */
    CHECK(!q4_fitq207_is_valid_source_filename(".."), "reject '..'");
    CHECK(!q4_fitq207_is_valid_source_filename("../config.json"), "reject path traversal");
    CHECK(!q4_fitq207_is_valid_source_filename("fitq_manifest.json"), "reject manifest self-ref");
    CHECK(!q4_fitq207_is_valid_source_filename("model.safetensors"), "reject safetensors");
    CHECK(!q4_fitq207_is_valid_source_filename("model.safetensors.index.json"), "reject safetensors index");
    CHECK(!q4_fitq207_is_valid_source_filename("legacy.fitq.shard"), "reject legacy .fitq.shard");
    CHECK(q4_fitq207_is_valid_source_filename("config.json"), "accept config.json");
    CHECK(q4_fitq207_is_valid_source_filename("fitq_stats.json"), "accept fitq_stats.json");
}

static void test_exact_block_float_131(void) {
    /* 1. FP4 E2M1 [N=3, K=6] with partial block [br=2, bc=4] -> scale grid [2, 2] E8M0 */
    const uint8_t fp4_elems[3 * 3] = {
        /* row 0: (lo=0x2:+1.0, hi=0xB:-1.5), (lo=0x4:+2.0, hi=0xE:-4.0), (lo=0x7:+6.0, hi=0x1:+0.5) */
        0xB2u, 0xE4u, 0x17u,
        /* row 1: all zeros except col 5 = 0x5 (+3.0) */
        0x00u, 0x00u, 0x50u,
        /* row 2 (partial row block sr=1): col 0..5 = +0.5,-0.5,+1,-1,+2,-2 */
        0x91u, 0xA2u, 0xC4u
    };
    /* E8M0 scales [2, 2]: (0,0)=128 (2^1=2.0), (0,1)=126 (2^-1=0.5), (1,0)=127 (1.0), (1,1)=129 (4.0) */
    const uint8_t e8m0_scales[4] = { 128u, 126u, 127u, 129u };

    uint8_t blob[1024];
    size_t written = 0u;
    CHECK(q4_exact_bf_pack_blob(Q4_EBF_FMT_FP4_E2M1, Q4_EBF_SCALE_E8M0,
                                3u, 6u, 2u, 4u,
                                fp4_elems, sizeof(fp4_elems),
                                e8m0_scales, sizeof(e8m0_scales),
                                blob, sizeof(blob), &written) == Q4_FITQ207_OK,
          "pack FP4 E2M1 + E8M0 partial-block blob");

    float w[18];
    CHECK(q4_exact_bf_dequant_blob_f32(blob, written, w, 18u) == Q4_FITQ207_OK,
          "dequant FP4 E2M1 blob");
    CHECK(fabsf(w[0] - 2.0f) < 1e-6f && fabsf(w[1] - (-3.0f)) < 1e-6f &&
          fabsf(w[2] - 4.0f) < 1e-6f && fabsf(w[3] - (-8.0f)) < 1e-6f &&
          fabsf(w[4] - 3.0f) < 1e-6f && fabsf(w[5] - 0.25f) < 1e-6f,
          "FP4 row 0 exact values (low=left nibble + block scales)");
    CHECK(fabsf(w[6 + 5] - 1.5f) < 1e-6f, "FP4 row 1 partial-col block exact");
    CHECK(fabsf(w[12 + 0] - 0.5f) < 1e-6f && fabsf(w[12 + 4] - 8.0f) < 1e-6f &&
          fabsf(w[12 + 5] - (-8.0f)) < 1e-6f,
          "FP4 row 2 partial-row/col block exact");

    float x[6] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
    float y[3] = { 0.0f, 0.0f, 0.0f };
    CHECK(q4_exact_bf_matvec_f32(blob, written, x, y) == Q4_FITQ207_OK, "FP4 matvec succeeds");
    CHECK(fabsf(y[0] - (2.0f - 3.0f + 4.0f - 8.0f + 3.0f + 0.25f)) < 1e-5f &&
          fabsf(y[1] - 1.5f) < 1e-5f &&
          fabsf(y[2] - 0.0f) < 1e-5f,
          "FP4 matvec exact sum");

    /* 2. Refuse E8M0 b == 255 */
    const uint8_t bad_e8m0[4] = { 127u, 255u, 127u, 127u };
    CHECK(q4_exact_bf_pack_blob(Q4_EBF_FMT_FP4_E2M1, Q4_EBF_SCALE_E8M0,
                                3u, 6u, 2u, 4u,
                                fp4_elems, sizeof(fp4_elems),
                                bad_e8m0, sizeof(bad_e8m0),
                                blob, sizeof(blob), &written) == Q4_FITQ207_ERR_NONFINITE,
          "refuse E8M0 b==255");

    /* 3. FP8 E4M3 + F32 scale + NaN (0x7F) refusal */
    /* E4M3: 0x38 = +1.0 (exp=7, man=0), 0xB8 = -1.0, 0x3C = +1.5 (exp=7, man=4), 0x01 = 2^-9 */
    const uint8_t fp8_ok[4] = { 0x38u, 0xB8u, 0x3Cu, 0x01u };
    const float   sc_f32[2] = { 2.0f, 512.0f };
    CHECK(q4_exact_bf_pack_blob(Q4_EBF_FMT_FP8_E4M3, Q4_EBF_SCALE_F32,
                                2u, 2u, 1u, 2u,
                                fp8_ok, sizeof(fp8_ok),
                                (const uint8_t *)sc_f32, sizeof(sc_f32),
                                blob, sizeof(blob), &written) == Q4_FITQ207_OK,
          "pack FP8 E4M3 + F32 scales");
    float w8[4];
    CHECK(q4_exact_bf_dequant_blob_f32(blob, written, w8, 4u) == Q4_FITQ207_OK, "dequant FP8 E4M3");
    CHECK(fabsf(w8[0] - 2.0f) < 1e-6f && fabsf(w8[1] - (-2.0f)) < 1e-6f &&
          fabsf(w8[2] - 768.0f) < 1e-5f && fabsf(w8[3] - 1.0f) < 1e-6f,
          "FP8 E4M3 exact normal & subnormal values");

    const uint8_t fp8_nan[4] = { 0x38u, 0x7Fu, 0x3Cu, 0x01u };
    CHECK(q4_exact_bf_pack_blob(Q4_EBF_FMT_FP8_E4M3, Q4_EBF_SCALE_F32,
                                2u, 2u, 1u, 2u,
                                fp8_nan, sizeof(fp8_nan),
                                (const uint8_t *)sc_f32, sizeof(sc_f32),
                                blob, sizeof(blob), &written) == Q4_FITQ207_ERR_NONFINITE,
          "FP8 E4M3 0x7F NaN refused");

    /* 4. FP8 E5M2 Inf refusal (0x7C) */
    const uint8_t fp8_e5m2_inf[2] = { 0x3Cu, 0x7Cu };
    const float sc1[1] = { 1.0f };
    CHECK(q4_exact_bf_pack_blob(Q4_EBF_FMT_FP8_E5M2, Q4_EBF_SCALE_F32,
                                1u, 2u, 1u, 2u,
                                fp8_e5m2_inf, sizeof(fp8_e5m2_inf),
                                (const uint8_t *)sc1, sizeof(sc1),
                                blob, sizeof(blob), &written) == Q4_FITQ207_ERR_NONFINITE,
          "FP8 E5M2 Inf refused");

    /* 5. SM8750/v79 HVX FP8 hard ban (hexagon-sdk#1) */
    CHECK(q4_arch_allows_hvx_fp8(79u) == 0u && q4_arch_allows_hvx_fp8(0x8079u) == 0u,
          "SM8750/v79 HVX FP8 strictly banned");
    CHECK(q4_arch_allows_hvx_fp8(81u) == 1u && q4_arch_allows_hvx_fp8(0x8081u) == 1u,
          "SM8850/v81 HVX FP8 allowed");

    /* 6. Red-team P1 regression: 32-bit sc_cols overflow (n_cols=2, block_c=0xFFFFFFFFu)
     *    and overlapping [elem_off, scale_off] spans MUST be handled/rejected fail-closed! */
    {
        uint8_t crafted[512];
        memset(crafted, 0, sizeof(crafted));
        q4_exact_bf_mat_hdr_t ch;
        memset(&ch, 0, sizeof(ch));
        ch.magic       = Q4_EXACT_BF_MAT_MAGIC;
        ch.version     = Q4_EXACT_BF_MAT_VERSION;
        ch.elem_fmt    = Q4_EBF_FMT_FP8_E4M3;
        ch.scale_dtype = Q4_EBF_SCALE_F32;
        ch.n_rows      = 4u;
        ch.n_cols      = 2u;
        ch.block_r     = 1u;
        ch.block_c     = 0xFFFFFFFFu; /* 2u + 0xFFFFFFFFu - 1u overflows uint32_t -> 0u if not widened! */
        ch.elem_off    = 128u;
        ch.elem_bytes  = 8u;
        ch.scale_off   = 256u;
        ch.scale_bytes = 16u; /* 4 rows * 1 col * 4 bytes */
        ch.total_bytes = 384u;
        memcpy(crafted, &ch, sizeof(ch));
        /* All 8 FP8 elements = +1.0 (0x38), row scales = {1, 2, 3, 4} */
        memset(crafted + 128u, 0x38, 8u);
        const float row_sc[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        memcpy(crafted + 256u, row_sc, sizeof(row_sc));

        float dw[8] = { 0 };
        CHECK(q4_exact_bf_dequant_blob_f32(crafted, 384u, dw, 8u) == Q4_FITQ207_OK &&
              fabsf(dw[0] - 1.0f) < 1e-6f && fabsf(dw[2] - 2.0f) < 1e-6f &&
              fabsf(dw[4] - 3.0f) < 1e-6f && fabsf(dw[6] - 4.0f) < 1e-6f,
              "P1 regression: 64-bit sc_cols prevents 32-bit wrap when block_c=0xFFFFFFFFu");

        /* Overlapping scale_off == elem_off MUST be refused! */
        ch.scale_off = 128u;
        CHECK(q4_exact_bf_validate_hdr(&ch, 384u, Q4_QT_EXACT_BF_FP8_E4M3, 4u, 2u) == Q4_FITQ207_ERR_BAD_EBF_HDR,
              "P1 regression: overlapping elem_off & scale_off refused fail-closed");

        /* #469.2: near-UINT32_MAX / UINT64_MAX elem_bytes/scale_bytes rejected before align arithmetic */
        const uint8_t one_b[4] = { 0x38u, 0x38u, 0x38u, 0x38u };
        CHECK(q4_exact_bf_pack_blob(Q4_EBF_FMT_FP8_E4M3, Q4_EBF_SCALE_F32,
                                    1u, 2u, 1u, 2u,
                                    one_b, (size_t)UINT32_MAX,
                                    one_b, 4u,
                                    blob, sizeof(blob), &written) == Q4_FITQ207_ERR_INVALID_ARG,
              "#469.2: q4_exact_bf_pack_blob rejects oversized elem_bytes > UINT32_MAX-256");
    }
}

int main(void) {
    test_required_features_fail_closed();
    test_source_files_and_config_sha98();
    test_exact_block_float_131();
    printf("[test_v50_fitq207_loader] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
