/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026-2027 Harmony Contributors
 *
 * tests/test_v50_prefetch_dflash.c - Unit & Negative Tests for Tracks 5.0-1C & 5.0-1D
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "q4_v50_prefetch_dflash.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (cond) {                                                                   \
            g_pass++;                                                                 \
        } else {                                                                      \
            g_fail++;                                                                 \
            fprintf(stderr, "[V50_PD FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);    \
        }                                                                             \
    } while (0)

static void test_killswitch_and_quran_b0_lock(void) {
    CHECK(q4_v50_parse_prefetch_mode(NULL) == Q4_V50_PREFETCH_B0, "default mode is b0");
    CHECK(q4_v50_parse_prefetch_mode("off") == Q4_V50_PREFETCH_OFF, "parse off");
    CHECK(q4_v50_parse_prefetch_mode("b0") == Q4_V50_PREFETCH_B0, "parse b0");
    CHECK(q4_v50_parse_prefetch_mode("b_bias") == Q4_V50_PREFETCH_B_BIAS, "parse b_bias");

    /* Hard Sacred Quran b=0 isolation */
    CHECK(q4_v50_effective_prefetch_mode(Q4_V50_PREFETCH_B_BIAS, true) == Q4_V50_PREFETCH_B0,
          "strict_quran_mode forces b_bias -> b0");
    CHECK(q4_v50_effective_prefetch_mode(Q4_V50_PREFETCH_OFF, true) == Q4_V50_PREFETCH_OFF,
          "strict_quran_mode preserves off");
    CHECK(q4_v50_effective_router_bias(0.5f, Q4_V50_PREFETCH_B_BIAS, true) == 0.0f,
          "strict_quran_mode forces router bias to exact 0.0f");
    CHECK(fabsf(q4_v50_effective_router_bias(0.5f, Q4_V50_PREFETCH_B_BIAS, false) - 0.5f) < 1e-6f,
          "non-Quran b_bias allows bias");
    CHECK(q4_v50_effective_router_bias(0.5f, Q4_V50_PREFETCH_B0, false) == 0.0f,
          "b0 mode forces router bias to 0.0f");
}

static void test_b_gt_1_survival_ranking_and_cap(void) {
    /* 4 verify tokens, 256 experts. Expert 10 is top-1 on token 0 (P=1.0),
     * Expert 20 is top-1 on tokens 1,2,3 (sum P = 0.65 + 0.4225 + 0.274625 = 1.347125 > 1.0!),
     * Experts 30..45 are top-8 across tokens, Expert 10 is cold, Expert 11 is resident. */
    float logits[4 * 256];
    for (uint32_t i = 0u; i < 4u * 256u; ++i) logits[i] = -5.0f;

    /* Token 0 top-8: 10, 11(res), 30..35 */
    logits[0 * 256 + 10] = 5.0f;
    logits[0 * 256 + 11] = 4.9f;
    for (uint32_t e = 30u; e < 36u; ++e) logits[0 * 256 + e] = 4.0f - (float)(e - 30u) * 0.1f;

    /* Tokens 1,2,3: Expert 20 is hot across all 3 later tokens, while filler experts are disjoint */
    for (uint32_t t = 1u; t < 4u; ++t) {
        logits[t * 256 + 20] = 5.0f;
        const uint32_t base = 40u + (t - 1u) * 16u;
        for (uint32_t e = base; e < base + 7u; ++e) {
            logits[t * 256 + e] = 3.0f - (float)(e - base) * 0.1f;
        }
    }

    uint8_t res[256];
    memset(res, 0, sizeof(res));
    res[11] = 1u; /* Resident -> must be skipped! */

    uint16_t eids[8];
    float scs[8];
    uint32_t n = q4_v50_rank_b_gt_1_lookahead(logits, 4u, 256u, 8u, NULL, res, 4u, eids, scs);
    CHECK(n == 4u, "hard-capped at k=4 cold candidates");
    CHECK(eids[0] == 20u && eids[1] == 10u,
          "survival-weighted multi-token expert 20 outranks single-token expert 10");
    bool saw_res = false;
    for (uint32_t i = 0u; i < n; ++i) if (eids[i] == 11u) saw_res = true;
    CHECK(!saw_res, "resident expert 11 excluded");

    /* Even if caller requests 12, hard cap enforces <= 6 */
    uint32_t n_max = q4_v50_rank_b_gt_1_lookahead(logits, 4u, 256u, 8u, NULL, res, 12u, eids, scs);
    CHECK(n_max == Q4_V50_PREFETCH_CAP_MAX, "hard cap clamps k <= 6 experts/L");
}

static void test_split_overlap_and_decayed_crf(void) {
    q4_v50_split_overlap_plan_t plan;
    q4_v50_plan_decode_split_overlap(20u, 0u, 0.65f, &plan);
    CHECK(plan.mode == Q4_V50_SPLIT_ALL_HIT, "W=0 => ALL_HIT");

    q4_v50_plan_decode_split_overlap(20u, 13u, 0.65f, &plan);
    CHECK(plan.mode == Q4_V50_SPLIT_HIT_FIRST_OVERLAP, "W/E = 13/20 = 65% => HIT_FIRST_OVERLAP");

    q4_v50_plan_decode_split_overlap(20u, 14u, 0.65f, &plan);
    CHECK(plan.mode == Q4_V50_SPLIT_MISS_KICK_FIRST, "W/E = 14/20 = 70% > 65% => MISS_KICK_FIRST");

    /* Decayed-CRF + Edge0 #238 held-slot guard */
    q4_v50_t2_slot_meta_t slots[4];
    memset(slots, 0, sizeof(slots));
    /* Slot 0: old high freq (decayed low at step 1000), held_pins=1 -> MUST NOT EVICT! */
    slots[0].occupied = 1u; slots[0].crf_score = 4.0; slots[0].last_step = 10u; slots[0].held_pins = 1u;
    /* Slot 1: very cold, protected -> forbidden on prefetch, allowed on demand */
    slots[1].occupied = 1u; slots[1].crf_score = 1.0; slots[1].last_step = 300u; slots[1].is_protected = 1u;
    /* Slot 2: moderate old (decayed at 1000) */
    slots[2].occupied = 1u; slots[2].crf_score = 5.0; slots[2].last_step = 700u;
    /* Slot 3: fresh hot */
    slots[3].occupied = 1u; slots[3].crf_score = q4_v50_crf_touch(2.0, 990u, 1000u, 64.0); slots[3].last_step = 1000u;

    CHECK(q4_v50_crf_select_victim(slots, 4u, 1000u, 64.0, true) == 2u,
          "prefetch skips held slot 0 & protected slot 1, picks coldest unprot slot 2");
    CHECK(q4_v50_crf_select_victim(slots, 4u, 1000u, 64.0, false) == 1u,
          "demand skips held slot 0, picks coldest decayed-CRF slot 1");
    slots[0].held_pins = 0u;
    CHECK(q4_v50_crf_select_victim(slots, 4u, 1000u, 64.0, false) == 0u,
          "once unheld, decayed old slot 0 becomes victim");
}

static void test_dflash2_hardening_guards(void) {
    q4_dflash2_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic          = Q4_MAGIC_DFLASH2;
    hdr.header_bytes   = sizeof(hdr);
    hdr.tap_style      = Q4_DF_TAP_BLOCK_INPUT;
    hdr.n_target_layers = 5u;
    hdr.target_layer_ids[0] = 19u; hdr.target_layer_ids[1] = 23u;
    hdr.target_layer_ids[2] = 27u; hdr.target_layer_ids[3] = 31u;
    hdr.target_layer_ids[4] = 35u;
    hdr.sliding_window = 2048u;
    hdr.ring_capacity  = 2064u;

    const uint32_t cap_taps[5] = { 19u, 23u, 27u, 31u, 35u };
    char err[256];
    CHECK(q4_v50_validate_dflash2_contract(&hdr, 40u, cap_taps, 5u, false, err, sizeof(err)) == 0,
          "valid hc_mix DFlash-2 contract passes");

    /* Wrong tap_style (BLOCK_OUTPUT) refused */
    hdr.tap_style = Q4_DF_TAP_BLOCK_OUTPUT;
    CHECK(q4_v50_validate_dflash2_contract(&hdr, 40u, cap_taps, 5u, false, err, sizeof(err)) == -2,
          "hc_mix guard rejects BLOCK_OUTPUT tap_style");
    hdr.tap_style = Q4_DF_TAP_BLOCK_INPUT;

    /* Mismatched captured tap IDs refused */
    const uint32_t bad_taps[5] = { 19u, 23u, 27u, 31u, 36u };
    CHECK(q4_v50_validate_dflash2_contract(&hdr, 40u, bad_taps, 5u, false, err, sizeof(err)) == -4,
          "explicit target_layer_ids mismatch refused");

    /* dflash#160 W4A16 act flag refused */
    hdr.flags |= Q4_DF_FLAG_UNSAFE_W4A16_ACT;
    CHECK(q4_v50_validate_dflash2_contract(&hdr, 40u, cap_taps, 5u, false, err, sizeof(err)) == -5,
          "dflash#160 W4A16 activation flag refused");
    hdr.flags &= ~Q4_DF_FLAG_UNSAFE_W4A16_ACT;

    /* colibri#3706 < 2K ring refused */
    hdr.sliding_window = 1024u;
    CHECK(q4_v50_validate_dflash2_contract(&hdr, 40u, cap_taps, 5u, false, err, sizeof(err)) == -6,
          "colibri#3706 < 2K sliding window refused");

    /* dflash#184/#186 decoupled verify width n_max = 3..5 */
    CHECK(q4_v50_df2_decoupled_verify_width(8u, 0u, 256u) == 4u, "default 256E MoE n_max=4");
    CHECK(q4_v50_df2_decoupled_verify_width(8u, 7u, 256u) == 5u, "256E MoE clamps 7 -> 5");
    CHECK(q4_v50_df2_decoupled_verify_width(8u, 1u, 256u) == 3u, "256E MoE clamps 1 -> 3");
    /* Red-team P1 regression: dn=4 (draft_b=5) with n_max=4 returns exact draft count 4 (no double -1u!) */
    CHECK(q4_v50_df2_decoupled_verify_width(5u, 4u, 256u) == 4u &&
          q4_v50_df2_decoupled_verify_width(8u, 3u, 256u) == 3u &&
          q4_v50_df2_decoupled_verify_width(8u, 7u, 16u)  == 7u,
          "P1 regression: decoupled verify width returns exact draft count & respects n_experts");

    /* llama.cpp#33537 inp_out_ids compact shrink */
    q4_v50_inp_out_plan_t ioplan;
    CHECK(q4_v50_inp_out_ids_build(16u, 12u, 4u, 248320u * 4u, &ioplan) == 0, "inp_out_ids builds");
    CHECK(ioplan.bytes_saved_pct >= 74.9f && ioplan.out_row_ids[0] == 12u && ioplan.out_row_ids[3] == 15u,
          "inp_out_ids achieves 75% buffer shrink");

    /* DSpine PR #21 zero-dep copy-draft bypass */
    const int32_t hist[24] = {
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
        11, 12, 13, 14, 15, 16, 17, 18, 19,
        10, 20, 30, 40, 50
    };
    int32_t copied[15];
    uint32_t mpos = 0u, mlen = 0u;
    uint32_t nc = q4_v50_copy_draft_propose(hist, 24u, 4u, 15u, copied, &mpos, &mlen);
    CHECK(nc == 15u && mpos == 0u && mlen == 5u && copied[0] == 60 && copied[4] == 100,
          "DSpine#21 copy-draft proposes 15 exact continuation tokens");

    /* colibri#3442 2K ring snapshot encode/decode + tamper detection */
    q4_v50_df2_ring_snap_hdr_t rm;
    memset(&rm, 0, sizeof(rm));
    rm.n_layers = 1u; rm.sliding_window = 2048u; rm.ring_capacity = 2048u;
    rm.n_heads_kv = 1u; rm.head_dim = 4u; rm.write_pos = 123u; rm.valid_len = 123u; rm.n_sinks = 4u;
    const size_t n_el = 1u * 2u * 2048u * 1u * 4u;
    uint16_t *ring_src = (uint16_t *)malloc(n_el * sizeof(uint16_t));
    uint16_t *ring_dst = (uint16_t *)calloc(n_el, sizeof(uint16_t));
    uint8_t  *snap_buf = (uint8_t *)malloc(sizeof(rm) + n_el * sizeof(uint16_t));
    CHECK(ring_src && ring_dst && snap_buf, "alloc ring snap test bufs");
    if (ring_src && ring_dst && snap_buf) {
        for (size_t i = 0u; i < n_el; ++i) ring_src[i] = (uint16_t)(i * 131u + 7u);
        size_t written = 0u;
        CHECK(q4_v50_df2_ring_snap_encode(&rm, ring_src, snap_buf, sizeof(rm) + n_el * 2u, &written) == 0,
              "colibri#3442 encode 2K ring snapshot");
        q4_v50_df2_ring_snap_hdr_t rm_out;
        CHECK(q4_v50_df2_ring_snap_decode(snap_buf, written, &rm_out, ring_dst, n_el) == 0 &&
              rm_out.write_pos == 123u && memcmp(ring_src, ring_dst, n_el * 2u) == 0,
              "colibri#3442 decode 2K ring snapshot bit-exact");
        snap_buf[sizeof(rm) + 17u] ^= 0x5Au;
        CHECK(q4_v50_df2_ring_snap_decode(snap_buf, written, &rm_out, ring_dst, n_el) == -5,
              "colibri#3442 detects payload tamper");
    }
    free(ring_src);
    free(ring_dst);
    free(snap_buf);

    /* dflash#172/#183 lossless GDN verify snapshot+replay check */
    CHECK(q4_v50_gdn_verify_lossless_check(0x1234ULL, 0x1234ULL, false, false) == 0,
          "lossless GDN verify parity ok");
    CHECK(q4_v50_gdn_verify_lossless_check(0x1234ULL, 0x1235ULL, false, false) == -2,
          "GDN rollback hash drift refused");
    CHECK(q4_v50_gdn_verify_lossless_check(0x1234ULL, 0x1234ULL, true, false) == -1,
          "lossy Q8 GDN verify compaction refused");

    /* Issue #469 regressions: ring-snap overflow, inp_out_ids SIZE_MAX guard, strict nmax parse */
    {
        q4_v50_df2_ring_snap_hdr_t ov_hdr;
        memset(&ov_hdr, 0, sizeof(ov_hdr));
        ov_hdr.magic          = Q4_V50_DF2_RING_SNAP_MAGIC;
        ov_hdr.version        = Q4_V50_DF2_RING_SNAP_VERSION;
        ov_hdr.n_layers       = 0x10000u;
        ov_hdr.sliding_window = 2048u;
        ov_hdr.ring_capacity  = 0x10000u;
        ov_hdr.n_heads_kv     = 0x10000u;
        ov_hdr.head_dim       = 0x10000u; /* 2 * 2^64 wraps naive u64 product to 0! */
        uint16_t dummy_ring[4] = { 0 };
        uint8_t  out_small[128] = { 0 };
        size_t   out_w = 0u;
        CHECK(q4_v50_df2_ring_snap_encode(&ov_hdr, dummy_ring, out_small, sizeof(out_small), &out_w) == -1,
              "#469.1: ring_snap_encode refuses 64-bit overflowing geometry");
        /* Compute valid header CRC32 so decode passes magic/CRC/bounds checks and hits -4 overflow check */
        ov_hdr.header_crc32 = 0u;
        {
            const uint8_t *bp = (const uint8_t *)&ov_hdr;
            uint32_t crc = 0xFFFFFFFFu;
            for (size_t i = 0u; i < sizeof(ov_hdr); ++i) {
                crc ^= (uint32_t)bp[i];
                for (int b = 0; b < 8; ++b) {
                    crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
                }
            }
            ov_hdr.header_crc32 = ~crc;
        }
        memcpy(out_small, &ov_hdr, sizeof(ov_hdr));
        q4_v50_df2_ring_snap_hdr_t dec_hdr;
        CHECK(q4_v50_df2_ring_snap_decode(out_small, sizeof(ov_hdr), &dec_hdr, dummy_ring, 4u) == -4,
              "#469.1: ring_snap_decode refuses 64-bit overflowing geometry");

        q4_v50_inp_out_plan_t ov_plan;
        CHECK(q4_v50_inp_out_ids_build(16u, 0u, 4u, SIZE_MAX / 2u, &ov_plan) == -1,
              "#469.14: inp_out_ids_build refuses SIZE_MAX row-byte overflow");

        CHECK(q4_v50_parse_df2_verify_nmax("-1") == Q4_V50_DF2_NMAX_DEFAULT &&
              q4_v50_parse_df2_verify_nmax(" 4") == Q4_V50_DF2_NMAX_DEFAULT &&
              q4_v50_parse_df2_verify_nmax("99999999999999999999999999999") == Q4_V50_DF2_NMAX_DEFAULT &&
              q4_v50_parse_df2_verify_nmax("3") == 3u &&
              q4_v50_parse_df2_verify_nmax("5") == 5u,
              "#469.16: parse_df2_verify_nmax rejects negative/leading-ws/ERANGE inputs");
    }
}

int main(void) {
    test_killswitch_and_quran_b0_lock();
    test_b_gt_1_survival_ranking_and_cap();
    test_split_overlap_and_decayed_crf();
    test_dflash2_hardening_guards();
    printf("[test_v50_prefetch_dflash] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
