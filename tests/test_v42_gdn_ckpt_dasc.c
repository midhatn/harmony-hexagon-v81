/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v42_gdn_ckpt_dasc.c - Comprehensive C11 Unit, Parity, Adversarial,
 *                                  Engine-Bridge & Concurrency Suite for:
 *   Suite A: Clean-Room DASC (arXiv:2608.30386v3) + FP32-Scale S=c*U
 *            (arXiv:2612.29580v1) + q8_0 Cold .q4state Compaction (src/q4_gdn_dasc.{h,c})
 *   Suite B: 4-Slot Rolling T-4 / Pre-<think> GDN Checkpoint Ring
 *            (qualcomm/GenieX#1695 + LiteRT-LM#3165 + LiteRT-LM#4933)
 *            (src/q4_gdn_ckpt_ring.{h,c})
 *   Suite C: Tier-Aware 4-Stage Post-Prefill Workspace/Runner Eviction
 *            (google-ai-edge/LiteRT#13339 + Morrowmake/fitq#131 + MNN#5060)
 *            (src/q4_prefill_evict.{h,c})
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include "q4_gdn_dasc.h"
#include "q4_gdn_ckpt_ring.h"
#include "q4_prefill_evict.h"
#include "q4_format.h"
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
#include <sys/mman.h>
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
    for (size_t i = 0u; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 1e-30 || nb <= 1e-30) return 0.0;
    return dot / sqrt(na * nb);
}

static const char *get_tmp_base(void) {
    const char *t = getenv("TMPDIR");
    return (t && t[0]) ? t : "/tmp";
}

/* Local FP16 round-to-nearest reference solely to demonstrate naive FP16 stall vs S=c*U */
static uint16_t ref_f32_to_f16(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp > 15) return (uint16_t)(sign | 0x7BFFu);
    if (exp >= -14) {
        uint32_t he = (uint32_t)(exp + 15);
        uint32_t rb = mant & 0x00001FFFu;
        uint32_t hm = mant >> 13;
        if (rb > 0x00001000u || (rb == 0x00001000u && (hm & 1u))) {
            hm++;
            if (hm == 0x0400u) { hm = 0u; he++; }
        }
        return (uint16_t)(sign | (he << 10) | hm);
    }
    return (uint16_t)sign;
}

static float ref_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t out  = (exp == 0u) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

/* Build a realistic 5-decade Qwen4-35B-A3B decay weight array (30x32=960 heads):
 * ~40% heads tau < 16, ~51% heads tau < 32, p50 ~ 30, p99 ~ 23,000 tokens. */
static void make_realistic_qwen4_decay_weights(float *ssm_a_preneg,
                                               float *dt_bias,
                                               uint32_t n_layers,
                                               uint32_t n_heads) {
    const uint32_t total = n_layers * n_heads;
    /* Piecewise quantile anchor matching observed Qwen4-35B-A3B tau_h distribution */
    static const double q_p[]   = { 0.00, 0.05, 0.10, 0.25, 0.39, 0.51, 0.60, 0.75, 0.90, 0.99, 1.00 };
    static const double q_tau[] = { 0.02, 0.45, 1.30, 7.40, 16.0, 32.0, 63.0, 340.0, 2570.0, 23450.0, 30000.0 };
    const size_t n_q = sizeof(q_p) / sizeof(q_p[0]);

    for (uint32_t l = 0u; l < n_layers; l++) {
        for (uint32_t h = 0u; h < n_heads; h++) {
            /* Spread quantiles evenly across layers so every layer has short & long heads */
            uint32_t rank = h * n_layers + l;
            double u = (total > 1u) ? ((double)rank / (double)(total - 1u)) : 0.5;
            double tau = q_tau[n_q - 1u];
            for (size_t k = 0u; k + 1u < n_q; k++) {
                if (u >= q_p[k] && u <= q_p[k + 1u]) {
                    double t = (u - q_p[k]) / (q_p[k + 1u] - q_p[k]);
                    tau = exp(log(q_tau[k]) * (1.0 - t) + log(q_tau[k + 1u]) * t);
                    break;
                }
            }
            /* dt_bias = 0 -> softplus(0) = ln(2); tau = 1 / (|A| * ln(2)) => |A| = 1 / (tau * ln(2)) */
            const uint32_t idx = l * n_heads + h;
            dt_bias[idx]      = 0.0f;
            ssm_a_preneg[idx] = (float)(-1.0 / (tau * 0.6931471805599453));
        }
    }
}

static int make_synthetic_prefix_state(q4_prefix_state_t *st,
                                       uint32_t seq_len,
                                       uint32_t n_layers,
                                       uint32_t n_heads,
                                       uint32_t head_dim,
                                       uint64_t seed) {
    memset(st, 0, sizeof(*st));
    const size_t n_floats = (size_t)n_layers * (size_t)n_heads * (size_t)head_dim * (size_t)head_dim;
    const size_t s_bytes  = n_floats * sizeof(float);
    const size_t kv_bytes = 256u;
    const size_t cv_bytes = 128u;

    st->kv_format       = 0u;
    st->gdn_state_dtype = Q4_GDN_STATE_DTYPE_FP32;
    st->seq_len         = seq_len;
    st->kv_bytes        = kv_bytes;
    st->gdn_s_bytes     = s_bytes;
    st->gdn_conv_bytes  = cv_bytes;
    st->kv_data         = (uint8_t *)malloc(kv_bytes);
    st->gdn_s_data      = (uint8_t *)malloc(s_bytes);
    st->gdn_conv_data   = (uint8_t *)malloc(cv_bytes);
    if (!st->kv_data || !st->gdn_s_data || !st->gdn_conv_data) {
        q4_prefix_state_free(st);
        return -1;
    }

    uint64_t rng = seed ? seed : 0xCAFEBABE12345678ULL;
    for (size_t i = 0u; i < kv_bytes; i++) st->kv_data[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
    for (size_t i = 0u; i < cv_bytes; i++) st->gdn_conv_data[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
    float *sf = (float *)st->gdn_s_data;
    for (size_t i = 0u; i < n_floats; i++) {
        /* Vary per-head dynamic range across 4 orders of magnitude to stress S=c*U scaling */
        size_t h_idx = i / ((size_t)head_dim * (size_t)head_dim);
        float amp = (h_idx % 3u == 0u) ? 0.01f : ((h_idx % 3u == 1u) ? 4.0f : 120.0f);
        sf[i] = rng_f32(&rng) * amp;
    }
    return 0;
}

/* =========================================================================
 * Suite A: DASC (arXiv:2608.30386v3) + FP32-Scale S=c*U (arXiv:2612.29580v1)
 * ========================================================================= */
static void test_suite_a_dasc_qwen4_full_60mib(void) {
    printf("[A1] DASC + S=c*U + q8_0 full Qwen4-35B-A3B 60 MiB state compaction & parity...\n");
    const uint32_t L = 30u, H = 32u, D = 128u;
    const size_t n_floats = (size_t)L * (size_t)H * (size_t)D * (size_t)D; /* 15,728,640 = 60.0 MiB */
    const size_t raw_bytes = n_floats * sizeof(float);

    float ssm_a[30u * 32u];
    float dt_b[30u * 32u];
    make_realistic_qwen4_decay_weights(ssm_a, dt_b, L, H);

    /* 1. Default Q8_0 (W=64, gamma=4.0 => tau_prune = 16.0) */
    q4_dasc_cfg_t cfg;
    q4_dasc_cfg_default(&cfg);
    q4_dasc_profile_t prof;
    CHECK(q4_dasc_profile_from_weights(ssm_a, dt_b, true, L, H, D, &cfg, &prof) == 0,
          "A1: profile_from_weights succeeds for 30x32x128");
    CHECK(prof.valid && prof.total_heads == 960u, "A1: profile valid with 960 heads");
    CHECK(prof.pruned_heads >= 340u && prof.pruned_heads <= 420u,
          "A1: W=64/gamma=4 prunes ~38-40% short-horizon heads");
    CHECK(prof.tau_p50 > 20.0f && prof.tau_p50 < 45.0f, "A1: median tau_p50 matches ~30 tokens");
    CHECK(prof.tau_max > 20000.0f, "A1: tau_max preserves long-horizon >20K token heads");

    const size_t packed_sz = q4_dasc_packed_bytes(&prof);
    CHECK(packed_sz > 0u && packed_sz < 11u * 1024u * 1024u,
          "A1: Q8_0 W=64 compacts 60 MiB -> <11 MiB (~9.8 MiB)");

    float   *src_s = (float *)malloc(raw_bytes);
    float   *dst_s = (float *)malloc(raw_bytes);
    uint8_t *blob  = (uint8_t *)malloc(packed_sz);
    CHECK(src_s && dst_s && blob, "A1: allocate 60 MiB test buffers");
    if (!src_s || !dst_s || !blob) {
        free(src_s); free(dst_s); free(blob);
        return;
    }

    uint64_t rng = 0x1122334455667788ULL;
    const size_t head_elems = (size_t)D * (size_t)D;
    for (uint32_t hi = 0u; hi < prof.total_heads; hi++) {
        float scale = (hi % 4u == 0u) ? 500.0f : ((hi % 4u == 1u) ? 0.002f : 3.5f);
        float *hp = src_s + (size_t)hi * head_elems;
        for (size_t j = 0u; j < head_elems; j++) hp[j] = rng_f32(&rng) * scale;
    }

    size_t out_bytes = 0u;
    q4_dasc_stats_t pstats, ustats;
    CHECK(q4_dasc_pack_fp32(src_s, n_floats, &prof, blob, packed_sz, &out_bytes, &pstats) == 0,
          "A1: pack_fp32 (60 MiB Q8_0) succeeds");
    CHECK(out_bytes == packed_sz, "A1: exact out_bytes == q4_dasc_packed_bytes");
    CHECK(pstats.compression_ratio >= 5.5, "A1: Q8_0 W=64 achieves >= 5.5x compaction");
    CHECK(q4_dasc_is_blob(blob, out_bytes), "A1: q4_dasc_is_blob detects Q4DS magic");

    q4_dasc_peek_info_t peek;
    CHECK(q4_dasc_peek_header(blob, out_bytes, &peek) == 0, "A1: peek_header succeeds");
    CHECK(peek.n_layers == L && peek.n_heads == H && peek.head_dim == D &&
          peek.kept_heads == prof.kept_heads && peek.raw_fp32_floats == (uint64_t)n_floats,
          "A1: peek_header dimensions & kept_heads match");

    CHECK(q4_dasc_unpack_fp32(blob, out_bytes, dst_s, n_floats, &ustats) == 0,
          "A1: unpack_fp32 succeeds with dual CRC32 pass");

    double min_kept_cos = 1.0;
    uint32_t pruned_nonzero = 0u;
    for (uint32_t hi = 0u; hi < prof.total_heads; hi++) {
        const float *a = src_s + (size_t)hi * head_elems;
        const float *b = dst_s + (size_t)hi * head_elems;
        if (prof.head_tier[hi] == Q4_DASC_TIER_PRUNED) {
            for (size_t j = 0u; j < head_elems; j++) {
                if (b[j] != 0.0f) pruned_nonzero++;
            }
        } else {
            double c = cosine_f32(a, b, head_elems);
            if (c < min_kept_cos) min_kept_cos = c;
        }
    }
    CHECK(pruned_nonzero == 0u, "A1: all pruned heads deterministically zeroed");
    CHECK(min_kept_cos > 0.9999, "A1: every kept Q8_0 head cosine > 0.9999 across 500x..0.002x range");

    /* 2. W=128 (tau_prune=32) => ~7.8 MiB (>= 7.0x compaction) */
    cfg.suffix_refresh_toks = 128u;
    q4_dasc_profile_t prof128;
    CHECK(q4_dasc_profile_from_weights(ssm_a, dt_b, true, L, H, D, &cfg, &prof128) == 0,
          "A1: W=128 profile succeeds");
    size_t sz128 = q4_dasc_packed_bytes(&prof128);
    CHECK(sz128 > 0u && sz128 <= (size_t)(8.6 * 1024.0 * 1024.0),
          "A1: Q8_0 W=128 compacts 60 MiB -> <= 8.6 MiB (~7.8 MiB)");

    /* 3. HYBRID_CU_Q8 (long tau >= 512 -> FP16_CU, mid -> Q8_0_CU, short -> PRUNED) */
    q4_dasc_cfg_default(&cfg);
    cfg.codec = Q4_DASC_CODEC_HYBRID_CU_Q8;
    cfg.long_tau_thresh = 512.0f;
    q4_dasc_profile_t prof_hyb;
    CHECK(q4_dasc_profile_from_weights(ssm_a, dt_b, true, L, H, D, &cfg, &prof_hyb) == 0,
          "A1: HYBRID_CU_Q8 profile succeeds");
    CHECK(prof_hyb.fp16_heads > 100u && prof_hyb.q8_heads > 200u && prof_hyb.pruned_heads > 300u,
          "A1: HYBRID_CU_Q8 partitions heads across FP16_CU, Q8_0_CU, and PRUNED");

    size_t hyb_sz = q4_dasc_packed_bytes(&prof_hyb);
    uint8_t *hyb_blob = (uint8_t *)malloc(hyb_sz);
    CHECK(hyb_blob != NULL, "A1: allocate hybrid blob");
    if (hyb_blob) {
        size_t hyb_out = 0u;
        q4_dasc_stats_t hstats;
        CHECK(q4_dasc_pack_fp32(src_s, n_floats, &prof_hyb, hyb_blob, hyb_sz, &hyb_out, &hstats) == 0,
              "A1: HYBRID_CU_Q8 pack succeeds");
        CHECK(hstats.compression_ratio >= 4.0, "A1: HYBRID_CU_Q8 achieves >= 4.0x compaction");
        CHECK(q4_dasc_unpack_fp32(hyb_blob, hyb_out, dst_s, n_floats, NULL) == 0,
              "A1: HYBRID_CU_Q8 unpack succeeds");
        double min_fp16_cos = 1.0;
        for (uint32_t hi = 0u; hi < prof_hyb.total_heads; hi++) {
            if (prof_hyb.head_tier[hi] == Q4_DASC_TIER_FP16_CU) {
                double c = cosine_f32(src_s + (size_t)hi * head_elems,
                                      dst_s + (size_t)hi * head_elems, head_elems);
                if (c < min_fp16_cos) min_fp16_cos = c;
            }
        }
        CHECK(min_fp16_cos > 0.999999, "A1: FP16_CU long-horizon heads achieve cosine > 0.999999");
        printf("     measured Qwen4 60.0 MiB -> HYBRID_CU_Q8: %.2f MiB (%.2fx, min_fp16_cos=%.6f)\n",
               (double)hyb_out / (1024.0 * 1024.0), hstats.compression_ratio, min_fp16_cos);
        free(hyb_blob);
    }

    printf("     measured Qwen4 60.0 MiB -> Q8_0(W=64): %.2f MiB (%.2fx, min_cos=%.6f) | Q8_0(W=128): %.2f MiB (%.2fx)\n",
           (double)out_bytes / (1024.0 * 1024.0), pstats.compression_ratio, min_kept_cos,
           (double)sz128 / (1024.0 * 1024.0), (double)raw_bytes / (double)sz128);

    free(src_s);
    free(dst_s);
    free(blob);
}

static void test_suite_a_sacred_latch_and_floors(void) {
    printf("[A2] Sacred Quran strict_no_prune latch & per-layer floor invariants...\n");
    const uint32_t L = 4u, H = 8u, D = 16u;
    float ssm_a[32];
    for (uint32_t i = 0u; i < 32u; i++) ssm_a[i] = -50.0f; /* all heads ultra-short tau ~ 0.03 */

    /* Sacred Quran / zero-drift latch: 100% of heads MUST survive */
    q4_dasc_cfg_t cfg;
    q4_dasc_cfg_default(&cfg);
    cfg.strict_no_prune = true;
    q4_dasc_profile_t prof;
    CHECK(q4_dasc_profile_from_weights(ssm_a, NULL, true, L, H, D, &cfg, &prof) == 0,
          "A2: strict_no_prune profile succeeds");
    CHECK(prof.kept_heads == 32u && prof.pruned_heads == 0u,
          "A2: strict_no_prune retains 100% heads (0 pruned)");

    /* Per-layer floor & global floor when pruning enabled */
    q4_dasc_cfg_default(&cfg);
    cfg.strict_no_prune     = false;
    cfg.min_heads_per_layer = 2u;
    cfg.min_keep_frac       = 0.25f;
    CHECK(q4_dasc_profile_from_weights(ssm_a, NULL, true, L, H, D, &cfg, &prof) == 0,
          "A2: all-short-tau floor profile succeeds");
    for (uint32_t l = 0u; l < L; l++) {
        uint32_t kept_l = 0u;
        for (uint32_t h = 0u; h < H; h++) {
            if (prof.head_tier[l * H + h] != Q4_DASC_TIER_PRUNED) kept_l++;
        }
        CHECK(kept_l >= 2u, "A2: per-layer floor keeps >= min_heads_per_layer");
    }
    CHECK(prof.kept_heads >= 8u, "A2: global min_keep_frac floor respected");
}

static void test_suite_a_cu_slow_decay_stall_proof(void) {
    printf("[A3] arXiv:2612.29580 S=c*U slow-decay FP16 stall prevention proof...\n");
    const size_t N = 64u;
    const float  g = 0.99996f; /* tau ~ 25,000 tokens (p99 Qwen4 GDN head!) */
    const int    steps = 10000;
    const double exact = pow((double)g, (double)steps); /* ~0.670315 */

    /* Naive FP16 round-to-nearest decays 1.0 * 0.99996 -> rounds right back to 1.0! */
    uint16_t naive_h = ref_f32_to_f16(1.0f);
    for (int s = 0; s < steps; s++) {
        naive_h = ref_f32_to_f16(ref_f16_to_f32(naive_h) * g);
    }
    double naive_val = (double)ref_f16_to_f32(naive_h);
    CHECK(fabs(naive_val - exact) > 0.25, "A3: naive FP16 demonstrably stalls (>0.25 err)");

    /* S = c * U with q4_dasc_cu_apply_decay_step absorbs decay into FP32 scale c! */
    float c = 1.0f;
    uint16_t u_fp16[64];
    for (size_t i = 0u; i < N; i++) u_fp16[i] = ref_f32_to_f16(1.0f);
    for (int s = 0; s < steps; s++) {
        q4_dasc_cu_apply_decay_step(&c, u_fp16, N, g);
    }
    double cu_val = (double)c * (double)ref_f16_to_f32(u_fp16[0]);
    CHECK(fabs(cu_val - exact) / exact < 1e-3,
          "A3: S=c*U matches exact g^10000 decay within <0.1% (zero stall!)");

    /* Extreme underflow stress: g = 1e-4 over 12 steps -> rescales cleanly, finite, no NaN */
    c = 1.0f;
    for (size_t i = 0u; i < N; i++) u_fp16[i] = ref_f32_to_f16(1.0f);
    for (int s = 0; s < 12; s++) {
        q4_dasc_cu_apply_decay_step(&c, u_fp16, N, 1e-4f);
    }
    CHECK(isfinite(c) && c >= 0.0f, "A3: extreme decay underflow stays finite & non-negative");

    /* #327 Item #3 [P1]: Small-magnitude head (c < 1e-12f, U = 16384.0) MUST NOT flush U to 0! */
    c = 1.0e-8f / 16384.0f; /* ~6.1e-13 < 1e-12f */
    for (size_t i = 0u; i < N; i++) u_fp16[i] = ref_f32_to_f16(16384.0f);
    for (int s = 0; s < 100; s++) {
        q4_dasc_cu_apply_decay_step(&c, u_fp16, N, g);
    }
    const double small_exact = 1.0e-8 * pow((double)g, 100.0);
    const double small_got   = (double)c * (double)ref_f16_to_f32(u_fp16[0]);
    CHECK(u_fp16[0] != 0u && fabs(small_got - small_exact) / small_exact < 1e-3,
          "A3: [#327] small-magnitude head (c < 1e-12f) preserves exact decay without flushing U to 0");

    /* #327 Item #3: Upward FP16-preserving renorm when max(|U|) < 1/256 while c has headroom */
    c = 1.0f;
    for (size_t i = 0u; i < N; i++) u_fp16[i] = ref_f32_to_f16(1.0f / 1024.0f);
    q4_dasc_cu_apply_decay_step(&c, u_fp16, N, g);
    const double up_exact = (1.0 / 1024.0) * (double)g;
    const double up_got   = (double)c * (double)ref_f16_to_f32(u_fp16[0]);
    CHECK(ref_f16_to_f32(u_fp16[0]) >= 0.20f && fabs(up_got - up_exact) / up_exact < 1e-3,
          "A3: [#327] tiny-U upward renorm lifts U into normal FP16 while preserving c*U");
}

static void test_suite_a_q4rm_reader_and_security(void) {
    printf("[A4] Untouched .q4rm Q4_TID_SSM_A/DT_BIAS reader + O_NOFOLLOW/FIFO security...\n");
    const uint32_t gdn_layers = 3u;
    const uint32_t n_heads    = 8u;
    const uint32_t head_dim   = 32u;
    const int32_t  trunk_ids[3] = { 0, 1, 2 }; /* Layer 3 = QSA (skipped) */

    float ssm_a[3u * 8u];
    float dt_b[3u * 8u];
    make_realistic_qwen4_decay_weights(ssm_a, dt_b, gdn_layers, n_heads);

    char dir_tmpl[256];
    snprintf(dir_tmpl, sizeof(dir_tmpl), "%s/q4_v42_dasc_%d_XXXXXX", get_tmp_base(), (int)getpid());
    char *tmp_dir = mkdtemp(dir_tmpl);
    CHECK(tmp_dir != NULL, "A4: mkdtemp");
    if (!tmp_dir) return;

    char q4rm_path[384], sym_path[384], fifo_path[384];
    snprintf(q4rm_path, sizeof(q4rm_path), "%s/model.q4rm", tmp_dir);
    snprintf(sym_path,  sizeof(sym_path),  "%s/link.q4rm",  tmp_dir);
    snprintf(fifo_path, sizeof(fifo_path), "%s/pipe.q4rm",  tmp_dir);

    /* Write synthetic .q4rm with intentionally REVERSED layer_id order in tdir to verify canonical sort! */
    q4_rm_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic          = Q4_MAGIC_RM;
    hdr.version        = Q4_FORMAT_VERSION;
    hdr.header_bytes   = sizeof(q4_rm_header_t);
    hdr.n_layers       = 4u;
    hdr.gdn_heads_v    = n_heads;
    hdr.gdn_head_dim   = head_dim;
    hdr.tensor_dir_off = sizeof(q4_rm_header_t);
    hdr.tensor_count   = gdn_layers * 2u;

    q4_tensor_desc_t tdir[6];
    memset(tdir, 0, sizeof(tdir));
    uint64_t data_off = (uint64_t)sizeof(q4_rm_header_t) + (uint64_t)sizeof(tdir);
    const uint64_t vec_b = (uint64_t)n_heads * sizeof(float);

    /* Insert layer 2, layer 1, layer 0 in reverse order */
    for (uint32_t k = 0u; k < gdn_layers; k++) {
        uint32_t gi = gdn_layers - 1u - k;
        tdir[2u * k].layer_id    = (uint16_t)trunk_ids[gi];
        tdir[2u * k].tensor_id   = (uint16_t)Q4_TID_SSM_A;
        tdir[2u * k].qtype       = (uint16_t)Q4_QT_F32;
        tdir[2u * k].dims[0]     = n_heads;
        tdir[2u * k].file_offset = data_off;
        tdir[2u * k].byte_size   = vec_b;
        data_off += vec_b;

        tdir[2u * k + 1u].layer_id    = (uint16_t)trunk_ids[gi];
        tdir[2u * k + 1u].tensor_id   = (uint16_t)Q4_TID_SSM_DT_BIAS;
        tdir[2u * k + 1u].qtype       = (uint16_t)Q4_QT_F32;
        tdir[2u * k + 1u].dims[0]     = n_heads;
        tdir[2u * k + 1u].file_offset = data_off;
        tdir[2u * k + 1u].byte_size   = vec_b;
        data_off += vec_b;
    }
    hdr.total_file_bytes = data_off;

    FILE *fp = fopen(q4rm_path, "wb");
    CHECK(fp != NULL, "A4: open synthetic .q4rm for write");
    if (fp) {
        bool wr_ok = (fwrite(&hdr, 1u, sizeof(hdr), fp) == sizeof(hdr));
        wr_ok = wr_ok && (fwrite(tdir, 1u, sizeof(tdir), fp) == sizeof(tdir));
        for (uint32_t k = 0u; k < gdn_layers; k++) {
            uint32_t gi = gdn_layers - 1u - k;
            wr_ok = wr_ok && (fwrite(ssm_a + gi * n_heads, 1u, (size_t)vec_b, fp) == (size_t)vec_b);
            wr_ok = wr_ok && (fwrite(dt_b  + gi * n_heads, 1u, (size_t)vec_b, fp) == (size_t)vec_b);
        }
        CHECK(wr_ok && fclose(fp) == 0, "A4: synthetic .q4rm written cleanly");
    }

    q4_dasc_cfg_t cfg;
    q4_dasc_cfg_default(&cfg);
    q4_dasc_profile_t p_file, p_ref;
    CHECK(q4_dasc_profile_from_q4rm_file(q4rm_path, &cfg, &p_file) == 0,
          "A4: profile_from_q4rm_file reads untouched .q4rm cleanly");
    CHECK(q4_dasc_profile_from_weights(ssm_a, dt_b, true, gdn_layers, n_heads, head_dim, &cfg, &p_ref) == 0,
          "A4: reference profile_from_weights succeeds");
    CHECK(p_file.n_layers == p_ref.n_layers && p_file.n_heads == p_ref.n_heads &&
          p_file.head_dim == p_ref.head_dim && p_file.kept_heads == p_ref.kept_heads,
          "A4: .q4rm profile dimensions & kept_heads match reference");
    bool exact_match = true;
    for (uint32_t i = 0u; i < p_ref.total_heads; i++) {
        if (fabsf(p_file.tau_toks[i] - p_ref.tau_toks[i]) > 1e-4f ||
            p_file.head_tier[i] != p_ref.head_tier[i]) {
            exact_match = false;
        }
    }
    CHECK(exact_match, "A4: .q4rm canonical layer_id sort yields exact tau_toks & head_tier parity");

    /* Symlink MUST be rejected fail-closed (O_NOFOLLOW) */
    if (symlink(q4rm_path, sym_path) == 0) {
        q4_dasc_profile_t p_bad;
        CHECK(q4_dasc_profile_from_q4rm_file(sym_path, &cfg, &p_bad) != 0,
              "A4: O_NOFOLLOW rejects symlink .q4rm fail-closed");
        unlink(sym_path);
    }

    /* FIFO MUST be rejected immediately without blocking (O_NONBLOCK + S_ISREG) */
    if (mkfifo(fifo_path, 0600) == 0) {
        q4_dasc_profile_t p_bad;
        CHECK(q4_dasc_profile_from_q4rm_file(fifo_path, &cfg, &p_bad) != 0,
              "A4: O_NONBLOCK + S_ISREG rejects FIFO without hanging");
        unlink(fifo_path);
    }

    /* #327 Item #6.3 [P2]: Truncated .q4rm missing last layer's SSM_A/DT_BIAS MUST fail closed! */
    char trunc_path[384];
    snprintf(trunc_path, sizeof(trunc_path), "%s/trunc.q4rm", tmp_dir);
    FILE *tfp = fopen(trunc_path, "wb");
    if (tfp) {
        /* Write full header + tdir, but truncate data short of last layer's SSM_A! */
        size_t partial_len = (size_t)vec_b * 2u; /* Only 1 of 3 layers present */
        bool ok = (fwrite(&hdr, 1u, sizeof(hdr), tfp) == sizeof(hdr)) &&
                  (fwrite(tdir, 1u, sizeof(tdir), tfp) == sizeof(tdir)) &&
                  (fwrite(ssm_a, 1u, (size_t)vec_b, tfp) == (size_t)vec_b) &&
                  (fwrite(dt_b,  1u, (size_t)vec_b, tfp) == (size_t)vec_b);
        (void)partial_len;
        CHECK(ok && fclose(tfp) == 0, "A4: write truncated .q4rm");
        q4_dasc_profile_t p_trunc;
        CHECK(q4_dasc_profile_from_q4rm_file(trunc_path, &cfg, &p_trunc) != 0 && !p_trunc.valid,
              "A4: [#327] truncated .q4rm SSM_A descriptor rejected fail-closed (never valid=true)");
        unlink(trunc_path);
    }

    /* Truncated DT_BIAS byte_size (< vec_b) on valid SSM_A MUST also fail closed! */
    char bad_dt_path[384];
    snprintf(bad_dt_path, sizeof(bad_dt_path), "%s/bad_dt.q4rm", tmp_dir);
    q4_tensor_desc_t tdir_baddt[6];
    memcpy(tdir_baddt, tdir, sizeof(tdir));
    tdir_baddt[1].byte_size = vec_b - 4u; /* Truncated Q4_TID_SSM_DT_BIAS descriptor */
    FILE *dfp = fopen(bad_dt_path, "wb");
    if (dfp) {
        bool ok = (fwrite(&hdr, 1u, sizeof(hdr), dfp) == sizeof(hdr)) &&
                  (fwrite(tdir_baddt, 1u, sizeof(tdir_baddt), dfp) == sizeof(tdir_baddt));
        for (uint32_t k = 0u; k < gdn_layers; k++) {
            uint32_t gi = gdn_layers - 1u - k;
            ok = ok && (fwrite(ssm_a + gi * n_heads, 1u, (size_t)vec_b, dfp) == (size_t)vec_b);
            ok = ok && (fwrite(dt_b  + gi * n_heads, 1u, (size_t)vec_b, dfp) == (size_t)vec_b);
        }
        CHECK(ok && fclose(dfp) == 0, "A4: write truncated-dt_bias .q4rm");
        q4_dasc_profile_t p_baddt;
        CHECK(q4_dasc_profile_from_q4rm_file(bad_dt_path, &cfg, &p_baddt) != 0 && !p_baddt.valid,
              "A4: [#327] truncated .q4rm DT_BIAS descriptor rejected fail-closed");
        unlink(bad_dt_path);
    }

    unlink(q4rm_path);
    rmdir(tmp_dir);
}

static void test_suite_a_adversarial_and_prefix_state(void) {
    printf("[A5] Adversarial CRC/truncation/NaN/Inf + q4_prefix_state_t in-place roundtrip...\n");
    const uint32_t L = 2u, H = 4u, D = 16u;
    const size_t n_floats = (size_t)L * H * D * D;
    float ssm_a[8], dt_b[8];
    make_realistic_qwen4_decay_weights(ssm_a, dt_b, L, H);

    q4_dasc_cfg_t cfg;
    q4_dasc_cfg_default(&cfg);
    cfg.min_heads_per_layer = 2u;
    q4_dasc_profile_t prof;
    CHECK(q4_dasc_profile_from_weights(ssm_a, dt_b, true, L, H, D, &cfg, &prof) == 0,
          "A5: small profile succeeds");

    float *src = (float *)calloc(n_floats, sizeof(float));
    float *dst = (float *)calloc(n_floats, sizeof(float));
    size_t cap = q4_dasc_packed_bytes(&prof);
    uint8_t *blob = (uint8_t *)malloc(cap);
    CHECK(src && dst && blob, "A5: alloc buffers");
    if (!src || !dst || !blob) { free(src); free(dst); free(blob); return; }

    /* Inject adversarial floats: NaN, +Inf, -Inf, subnormal, huge */
    for (size_t i = 0u; i < n_floats; i++) src[i] = ((float)(i % 17u) - 8.0f) * 0.25f;
    src[0] = NAN;
    src[1] = INFINITY;
    src[2] = -INFINITY;
    src[3] = 1e-35f;
    src[4] = -1e-35f;
    src[5] = 1e25f;

    size_t out_b = 0u;
    CHECK(q4_dasc_pack_fp32(src, n_floats, &prof, blob, cap, &out_b, NULL) == 0,
          "A5: pack_fp32 handles NaN/Inf/subnormal/huge without UB");
    CHECK(q4_dasc_unpack_fp32(blob, out_b, dst, n_floats, NULL) == 0,
          "A5: unpack_fp32 succeeds on sanitized adversarial floats");
    bool all_finite = true;
    for (size_t i = 0u; i < n_floats; i++) {
        if (!isfinite(dst[i])) all_finite = false;
    }
    CHECK(all_finite, "A5: unpacked outputs are 100% finite (zero NaN/Inf leaked)");

    /* Canary guard: corruptions MUST fail closed and NOT mutate dst! */
    for (size_t i = 0u; i < n_floats; i++) dst[i] = 42.5f;

    /* 1) Header CRC corruption */
    blob[10] ^= 0x01u;
    CHECK(q4_dasc_unpack_fp32(blob, out_b, dst, n_floats, NULL) != 0,
          "A5: rejects 1-bit header flip via header_crc32");
    CHECK(dst[0] == 42.5f && dst[n_floats - 1u] == 42.5f,
          "A5: dst untouched after header CRC rejection");
    blob[10] ^= 0x01u;

    /* 2) Payload CRC corruption */
    blob[out_b - 1u] ^= 0x80u;
    CHECK(q4_dasc_unpack_fp32(blob, out_b, dst, n_floats, NULL) != 0,
          "A5: rejects 1-bit payload flip via payload_crc32");
    CHECK(dst[0] == 42.5f, "A5: dst untouched after payload CRC rejection");
    blob[out_b - 1u] ^= 0x80u;

    /* 3) Truncation, wrong n_floats & non-zero flags fail-closed */
    CHECK(q4_dasc_unpack_fp32(blob, out_b - 1u, dst, n_floats, NULL) != 0,
          "A5: rejects truncated blob");
    CHECK(q4_dasc_unpack_fp32(blob, out_b, dst, n_floats - 1u, NULL) != 0,
          "A5: rejects mismatched n_floats");
    CHECK(dst[0] == 42.5f, "A5: dst untouched after truncation/size rejection");

    /* Recompute valid header_crc32 with non-zero flags -> must still fail closed! */
    uint32_t saved_hcrc = 0u;
    memcpy(&saved_hcrc, blob + 52u, sizeof(saved_hcrc));
    blob[7] = 0x01u; /* hdr.flags = 1 */
    uint32_t f_crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < 52u; i++) {
        f_crc ^= (uint32_t)blob[i];
        for (int b = 0; b < 8; b++) f_crc = (f_crc & 1u) ? ((f_crc >> 1) ^ 0xEDB88320u) : (f_crc >> 1);
    }
    f_crc = ~f_crc;
    memcpy(blob + 52u, &f_crc, sizeof(f_crc));
    q4_dasc_peek_info_t bad_peek;
    CHECK(q4_dasc_peek_header(blob, out_b, &bad_peek) != 0,
          "A5: peek_header rejects non-zero reserved/flags even with valid CRC32");
    blob[7] = 0u;
    memcpy(blob + 52u, &saved_hcrc, sizeof(saved_hcrc));

    /* In-place q4_prefix_state_t compact & expand */
    q4_prefix_state_t st;
    CHECK(make_synthetic_prefix_state(&st, 128u, L, H, D, 0x99887766ULL) == 0,
          "A5: create synthetic prefix state");
    const uint64_t orig_s_bytes = st.gdn_s_bytes;
    float *orig_copy = (float *)malloc((size_t)orig_s_bytes);
    if (orig_copy) memcpy(orig_copy, st.gdn_s_data, (size_t)orig_s_bytes);

    q4_dasc_stats_t cstats;
    CHECK(q4_dasc_compact_prefix_state(&st, &prof, &cstats) == 0,
          "A5: q4_dasc_compact_prefix_state succeeds");
    CHECK(st.gdn_state_dtype == Q4_GDN_STATE_DTYPE_DASC &&
          st.gdn_state_dtype != Q4_GDN_STATE_DTYPE_Q8_0 &&
          q4_dasc_is_blob(st.gdn_s_data, (size_t)st.gdn_s_bytes) &&
          st.gdn_s_bytes < orig_s_bytes,
          "A5: compacted prefix state carries Q4_GDN_STATE_DTYPE_DASC (3u) & Q4DS blob");
    /* Legacy Q4G8 expander MUST fail closed on Q4_GDN_STATE_DTYPE_DASC (zero misinterpretation!) */
    CHECK(q4_prefix_state_expand_gdn_fp32(&st) != 0 &&
          st.gdn_state_dtype == Q4_GDN_STATE_DTYPE_DASC,
          "A5: legacy q4_prefix_state_expand_gdn_fp32 fails closed on Q4_GDN_STATE_DTYPE_DASC");

    CHECK(q4_dasc_expand_prefix_state(&st, NULL) == 0,
          "A5: q4_dasc_expand_prefix_state succeeds");
    CHECK(st.gdn_state_dtype == Q4_GDN_STATE_DTYPE_FP32 &&
          st.gdn_s_bytes == orig_s_bytes,
          "A5: expanded prefix state restores FP32 dtype & exact byte size");

    if (orig_copy) {
        const size_t he = (size_t)D * D;
        double min_c = 1.0;
        for (uint32_t hi = 0u; hi < prof.total_heads; hi++) {
            if (prof.head_tier[hi] != Q4_DASC_TIER_PRUNED) {
                double c = cosine_f32(orig_copy + (size_t)hi * he,
                                      ((const float *)st.gdn_s_data) + (size_t)hi * he, he);
                if (c < min_c) min_c = c;
            }
        }
        CHECK(min_c > 0.9999, "A5: prefix_state compact->expand preserves cosine > 0.9999");
        free(orig_copy);
    }

    q4_prefix_state_free(&st);
    free(src);
    free(dst);
    free(blob);
}

/* =========================================================================
 * Suite B: 4-Slot Rolling T-4 / Pre-<think> GDN Checkpoint Ring
 *          (qualcomm/GenieX#1695 + LiteRT-LM#3165 + LiteRT-LM#4933)
 * ========================================================================= */
static void test_suite_b_cutpoints_and_multiturn_think_strip(void) {
    printf("[B1] Cutpoint planner & 50,000-tok <think>-strip TTFT reuse (GenieX#1695)...\n");
    const int32_t TOK_THINK = Q4_TOK_THINK_OPEN;
    int32_t p256[256];
    for (uint32_t i = 0u; i < 256u; i++) p256[i] = (int32_t)(1000u + i);
    p256[240] = TOK_THINK;

    uint32_t pos[8];
    uint8_t  kinds[8];
    uint32_t n = q4_gdn_ckpt_plan_cutpoints(p256, 256u, TOK_THINK, 128u, 4u, true, pos, kinds, 8u);
    CHECK(n == 4u && pos[0] == 128u && kinds[0] == Q4_CKPT_KIND_SYSTEM &&
          pos[1] == 240u && kinds[1] == Q4_CKPT_KIND_PRE_THINK &&
          pos[2] == 252u && kinds[2] == Q4_CKPT_KIND_TAIL_T4 &&
          pos[3] == 256u && kinds[3] == Q4_CKPT_KIND_TURN_END,
          "B1: plans sorted SYSTEM + PRE_THINK + TAIL_T4 + TURN_END cutpoints");

    /* When <think> is already at 251 (within T-4 margin), avoid duplicate adjacent T-4 */
    p256[240] = 1240;
    p256[251] = TOK_THINK;
    n = q4_gdn_ckpt_plan_cutpoints(p256, 256u, TOK_THINK, 128u, 4u, false, pos, kinds, 8u);
    CHECK(n == 2u && pos[0] == 128u && pos[1] == 251u && kinds[1] == Q4_CKPT_KIND_PRE_THINK,
          "B1: deduplicates redundant T-4 when PRE_THINK already sits within T-4 margin");

    /* 50,000-token multi-turn chat where Turn 2 strips prior <think>...</think> at 49,996 */
    const uint32_t N1 = 50000u, N2 = 50012u;
    int32_t *turn1 = (int32_t *)malloc(N1 * sizeof(int32_t));
    int32_t *turn2 = (int32_t *)malloc(N2 * sizeof(int32_t));
    CHECK(turn1 && turn2, "B1: alloc 50K token buffers");
    if (!turn1 || !turn2) { free(turn1); free(turn2); return; }

    for (uint32_t i = 0u; i < N1; i++) turn1[i] = (int32_t)(500u + (i % 65536u));
    turn1[49996] = TOK_THINK;
    memcpy(turn2, turn1, 49996u * sizeof(int32_t));
    for (uint32_t i = 49996u; i < N2; i++) turn2[i] = (int32_t)(90000u + i);

    uint8_t fp[32];
    memset(fp, 0xA5, sizeof(fp));

    q4_gdn_ckpt_ring_cfg_t rcfg;
    q4_gdn_ckpt_ring_cfg_default(&rcfg);
    q4_gdn_ckpt_ring_t *ring = q4_gdn_ckpt_ring_create(&rcfg, NULL);
    CHECK(ring != NULL, "B1: create 4-slot rolling ring");

    q4_prefix_state_t s_sys, s_pre, s_end;
    CHECK(make_synthetic_prefix_state(&s_sys, 512u,   2u, 4u, 8u, 1u) == 0, "B1: synth sys");
    CHECK(make_synthetic_prefix_state(&s_pre, 49996u, 2u, 4u, 8u, 2u) == 0, "B1: synth pre_think");
    CHECK(make_synthetic_prefix_state(&s_end, 50000u, 2u, 4u, 8u, 3u) == 0, "B1: synth turn_end");

    CHECK(q4_gdn_ckpt_ring_save_move(ring, fp, 7ULL, turn1, 512u,   Q4_CKPT_KIND_SYSTEM,    false, &s_sys) == 0, "B1: save SYSTEM");
    CHECK(q4_gdn_ckpt_ring_save_move(ring, fp, 7ULL, turn1, 49996u, Q4_CKPT_KIND_PRE_THINK, false, &s_pre) == 0, "B1: save PRE_THINK");
    CHECK(q4_gdn_ckpt_ring_save_move(ring, fp, 7ULL, turn1, 50000u, Q4_CKPT_KIND_TURN_END,  false, &s_end) == 0, "B1: save TURN_END");
    CHECK(s_pre.gdn_s_data == NULL && s_pre.kv_data == NULL,
          "B1: LiteRT-LM#4933 save_move zeroes caller state ownership");

    q4_prefix_state_t restored;
    q4_gdn_ckpt_slot_meta_t meta;
    int hit = q4_gdn_ckpt_ring_restore_best(ring, fp, 7ULL, turn2, N2, 0u, false, true, &restored, &meta);
    CHECK(hit == 1 && meta.n_tokens == 49996u && meta.kind == Q4_CKPT_KIND_PRE_THINK &&
          restored.seq_len == 49996u,
          "B1: Turn 2 hits PRE_THINK @ 49,996/50,012 (99.97% prefix reuse!)");
    q4_prefix_state_free(&restored);

    q4_gdn_ckpt_ring_stats_t rstats;
    q4_gdn_ckpt_ring_get_stats(ring, &rstats);
    CHECK(rstats.pre_think_hits == 1ULL && rstats.total_tokens_reused == 49996ULL,
          "B1: stats record pre_think_hits=1 and 49,996 reused tokens");

    /* Now verify TAIL_T4 rescue when no explicit PRE_THINK existed */
    q4_gdn_ckpt_ring_clear(ring);
    q4_prefix_state_t s_t4;
    CHECK(make_synthetic_prefix_state(&s_t4, 49996u, 2u, 4u, 8u, 4u) == 0, "B1: synth T-4");
    CHECK(q4_gdn_ckpt_ring_save_move(ring, fp, 7ULL, turn1, 49996u, Q4_CKPT_KIND_TAIL_T4, false, &s_t4) == 0, "B1: save T-4");
    hit = q4_gdn_ckpt_ring_restore_best(ring, fp, 7ULL, turn2, N2, 0u, false, true, &restored, &meta);
    CHECK(hit == 1 && meta.kind == Q4_CKPT_KIND_TAIL_T4 && meta.n_tokens == 49996u,
          "B1: TAIL_T4 rescues stripped turn when PRE_THINK absent");
    q4_prefix_state_free(&restored);
    q4_gdn_ckpt_ring_get_stats(ring, &rstats);
    CHECK(rstats.tail_t4_hits == 1ULL, "B1: stats record tail_t4_hits=1");

    q4_gdn_ckpt_ring_destroy(ring);
    free(turn1);
    free(turn2);
}

static void test_suite_b_gap_eviction_and_identity_guards(void) {
    printf("[B2] GenieX#1695 gap-minimization eviction + LiteRT-LM#3165 corruption guards...\n");
    uint8_t fp_a[32], fp_b[32];
    memset(fp_a, 0x11, sizeof(fp_a));
    memset(fp_b, 0x11, sizeof(fp_b));
    fp_b[31] ^= 0x01u; /* 1-bit fingerprint flip */

    int32_t toks[4200];
    for (uint32_t i = 0u; i < 4200u; i++) toks[i] = (int32_t)(10u + i);

    q4_gdn_ckpt_ring_cfg_t rcfg;
    q4_gdn_ckpt_ring_cfg_default(&rcfg);
    rcfg.max_slots = 4u;
    rcfg.pin_system_slot = true;
    q4_gdn_ckpt_ring_t *ring = q4_gdn_ckpt_ring_create(&rcfg, NULL);
    CHECK(ring != NULL, "B2: create ring");

    /* Fill 4 slots: 256 (pinned SYSTEM), 2048 (large gap 1792), 4096 (gap 2048), 4120 (tiny gap 24) */
    const uint32_t lens[5] = { 256u, 2048u, 4096u, 4120u, 4144u };
    const q4_gdn_ckpt_kind_t kinds[5] = {
        Q4_CKPT_KIND_SYSTEM, Q4_CKPT_KIND_TURN_END, Q4_CKPT_KIND_PRE_THINK,
        Q4_CKPT_KIND_TAIL_T4, Q4_CKPT_KIND_TURN_END
    };
    for (int i = 0; i < 5; i++) {
        q4_prefix_state_t st;
        CHECK(make_synthetic_prefix_state(&st, lens[i], 2u, 4u, 8u, (uint64_t)(100 + i)) == 0,
              "B2: make synth state");
        CHECK(q4_gdn_ckpt_ring_save_move(ring, fp_a, 42ULL, toks, lens[i], kinds[i], false, &st) == 0,
              "B2: save checkpoint");
    }

    /* Check which 4 positions survived: MUST be 256 (pinned), 2048, 4096, 4144 — 4120 (gap 24) evicted! */
    bool has256 = false, has2048 = false, has4096 = false, has4120 = false, has4144 = false;
    for (uint32_t s = 0u; s < 4u; s++) {
        q4_gdn_ckpt_slot_meta_t m;
        CHECK(q4_gdn_ckpt_ring_get_slot_meta(ring, s, &m) == 0, "B2: get_slot_meta");
        if (!m.valid) continue;
        if (m.n_tokens == 256u)  has256  = true;
        if (m.n_tokens == 2048u) has2048 = true;
        if (m.n_tokens == 4096u) has4096 = true;
        if (m.n_tokens == 4120u) has4120 = true;
        if (m.n_tokens == 4144u) has4144 = true;
    }
    CHECK(has256 && has2048 && has4096 && has4144 && !has4120,
          "B2: gap-minimization evicts interior small-gap 4120 while preserving pinned 256 & turn 2048");

    q4_gdn_ckpt_ring_stats_t st_ring;
    q4_gdn_ckpt_ring_get_stats(ring, &st_ring);
    CHECK(st_ring.gap_evictions == 1ULL && st_ring.active_slots == 4u,
          "B2: gap_evictions==1 and active_slots==4");

    /* LiteRT-LM#3165 corruption guards */
    q4_prefix_state_t out;
    q4_gdn_ckpt_slot_meta_t meta;

    /* 1) 1-bit flipped model_fp_sha256 -> REJECTED */
    CHECK(q4_gdn_ckpt_ring_restore_best(ring, fp_b, 42ULL, toks, 4200u, 0u, false, true, &out, &meta) == 0,
          "B2: LiteRT-LM#3165 rejects wrong model_fp_sha256");

    /* 2) Different owner_epoch -> REJECTED */
    CHECK(q4_gdn_ckpt_ring_restore_best(ring, fp_a, 43ULL, toks, 4200u, 0u, false, true, &out, &meta) == 0,
          "B2: LiteRT-LM#3165 rejects wrong owner_epoch");

    /* 3) 1-token prefix divergence at index 10 -> REJECTED across all slots */
    toks[10] ^= 0x7FFF;
    CHECK(q4_gdn_ckpt_ring_restore_best(ring, fp_a, 42ULL, toks, 4200u, 0u, false, true, &out, &meta) == 0,
          "B2: LiteRT-LM#3165 rejects 1-token interior prefix mismatch");
    toks[10] ^= 0x7FFF;

    /* 4) Visual prompt rejection on both save and restore */
    q4_prefix_state_t vis_st;
    CHECK(make_synthetic_prefix_state(&vis_st, 300u, 2u, 4u, 8u, 777u) == 0, "B2: make vis_st");
    CHECK(q4_gdn_ckpt_ring_save_move(ring, fp_a, 42ULL, toks, 300u, Q4_CKPT_KIND_TURN_END, true, &vis_st) != 0,
          "B2: save_move rejects has_visual=true fail-closed");
    CHECK(vis_st.gdn_s_data != NULL, "B2: caller retains ownership on rejected save_move");
    q4_prefix_state_free(&vis_st);

    CHECK(q4_gdn_ckpt_ring_restore_best(ring, fp_a, 42ULL, toks, 4200u, 0u, true, true, &out, &meta) == 0,
          "B2: restore_best rejects has_visual=true");

    q4_gdn_ckpt_ring_get_stats(ring, &st_ring);
    CHECK(st_ring.identity_rejections >= 2ULL && st_ring.visual_rejections >= 2ULL,
          "B2: identity_rejections & visual_rejections counters incremented");

    q4_gdn_ckpt_ring_destroy(ring);
}

static void test_suite_b_dasc_ring_ram_cap_and_engine_bridge(void) {
    printf("[B3] DASC-compacted ring + RAM cap + live q4_engine_t capture/restore bridge...\n");
    const uint32_t L = 4u, H = 8u, D = 32u;
    float ssm_a[32], dt_b[32];
    make_realistic_qwen4_decay_weights(ssm_a, dt_b, L, H);

    q4_dasc_cfg_t dcfg;
    q4_dasc_cfg_default(&dcfg);
    q4_dasc_profile_t prof;
    CHECK(q4_dasc_profile_from_weights(ssm_a, dt_b, true, L, H, D, &dcfg, &prof) == 0,
          "B3: DASC profile for ring");

    q4_gdn_ckpt_ring_cfg_t rcfg;
    q4_gdn_ckpt_ring_cfg_default(&rcfg);
    rcfg.compact_dasc  = true;
    rcfg.ram_cap_bytes = 256ULL * 1024ULL; /* Fits ~4 DASC slots (~26 KiB each), tight enough to exercise cap */
    q4_gdn_ckpt_ring_t *ring = q4_gdn_ckpt_ring_create(&rcfg, &prof);
    CHECK(ring != NULL, "B3: create DASC-compacted ring");

    uint8_t fp[32];
    memset(fp, 0x5A, sizeof(fp));
    int32_t toks[512];
    for (uint32_t i = 0u; i < 512u; i++) toks[i] = (int32_t)(200u + i);

    q4_prefix_state_t st;
    CHECK(make_synthetic_prefix_state(&st, 256u, L, H, D, 555u) == 0, "B3: synth FP32 state");
    const uint64_t raw_gdn_bytes = st.gdn_s_bytes;
    CHECK(q4_gdn_ckpt_ring_save_move(ring, fp, 9ULL, toks, 256u, Q4_CKPT_KIND_PRE_THINK, false, &st) == 0,
          "B3: save_move with transparent DASC compaction");

    q4_gdn_ckpt_ring_stats_t rstats;
    q4_gdn_ckpt_ring_get_stats(ring, &rstats);
    CHECK(rstats.total_dasc_bytes_saved > raw_gdn_bytes / 2ULL,
          "B3: DASC saves >50% GDN RAM inside rolling ring");

    q4_prefix_state_t restored;
    q4_gdn_ckpt_slot_meta_t meta;
    int hit = q4_gdn_ckpt_ring_restore_best(ring, fp, 9ULL, toks, 300u, 0u, false, true, &restored, &meta);
    CHECK(hit == 1 && meta.dasc_compacted &&
          restored.gdn_state_dtype == Q4_GDN_STATE_DTYPE_FP32 &&
          restored.gdn_s_bytes == raw_gdn_bytes,
          "B3: restore_best transparently unpacks DASC back to exact FP32 (0 ms decode tax)");
    q4_prefix_state_free(&restored);

    /* Restore without expansion returns Q4_GDN_STATE_DTYPE_DASC which expands cleanly via q4_dasc_expand_prefix_state */
    hit = q4_gdn_ckpt_ring_restore_best(ring, fp, 9ULL, toks, 300u, 0u, false, false, &restored, &meta);
    CHECK(hit == 1 && restored.gdn_state_dtype == Q4_GDN_STATE_DTYPE_DASC &&
          q4_dasc_expand_prefix_state(&restored, NULL) == 0 &&
          restored.gdn_state_dtype == Q4_GDN_STATE_DTYPE_FP32 &&
          restored.gdn_s_bytes == raw_gdn_bytes,
          "B3: restore_best(expand=false) returns Q4_GDN_STATE_DTYPE_DASC & expands cleanly");
    q4_prefix_state_free(&restored);

    /* Explicit ram_cap_evictions > 0 & zero-mutation-on-error proof ([P1-2]) */
    q4_gdn_ckpt_ring_cfg_t tight_cfg;
    q4_gdn_ckpt_ring_cfg_default(&tight_cfg);
    tight_cfg.compact_dasc  = true;
    tight_cfg.ram_cap_bytes = 32ULL * 1024ULL; /* Fits ~1 DASC slot (~24 KiB), forces ram_cap_eviction on 2nd! */
    q4_gdn_ckpt_ring_t *tight_ring = q4_gdn_ckpt_ring_create(&tight_cfg, &prof);
    CHECK(tight_ring != NULL, "B3: create tight ram_cap DASC ring");
    if (tight_ring) {
        q4_prefix_state_t s1, s2;
        CHECK(make_synthetic_prefix_state(&s1, 64u,  L, H, D, 111u) == 0, "B3: synth s1");
        CHECK(make_synthetic_prefix_state(&s2, 128u, L, H, D, 222u) == 0, "B3: synth s2");
        CHECK(q4_gdn_ckpt_ring_save_move(tight_ring, fp, 9ULL, toks, 64u,  Q4_CKPT_KIND_PRE_THINK, false, &s1) == 0,
              "B3: save s1 inside tight cap");
        CHECK(q4_gdn_ckpt_ring_save_move(tight_ring, fp, 9ULL, toks, 128u, Q4_CKPT_KIND_TURN_END,  false, &s2) == 0,
              "B3: save s2 triggers ram_cap_evictions");
        q4_gdn_ckpt_ring_stats_t ts;
        q4_gdn_ckpt_ring_get_stats(tight_ring, &ts);
        CHECK(ts.ram_cap_evictions >= 1ULL && ts.total_ram_bytes <= tight_cfg.ram_cap_bytes,
              "B3: ram_cap_evictions >= 1 and total_ram_bytes <= ram_cap_bytes");
        q4_gdn_ckpt_ring_destroy(tight_ring);
    }

    /* Tiny cap that rejects even a single DASC-compacted slot -> caller FP32 *io_state MUST be 100% untouched! */
    tight_cfg.ram_cap_bytes = 1024ULL;
    q4_gdn_ckpt_ring_t *tiny_ring = q4_gdn_ckpt_ring_create(&tight_cfg, &prof);
    CHECK(tiny_ring != NULL, "B3: create tiny ram_cap ring");
    if (tiny_ring) {
        q4_prefix_state_t s_err;
        CHECK(make_synthetic_prefix_state(&s_err, 64u, L, H, D, 333u) == 0, "B3: synth s_err");
        uint8_t *orig_ptr   = s_err.gdn_s_data;
        uint64_t orig_bytes = s_err.gdn_s_bytes;
        uint8_t  snap_head[64];
        memcpy(snap_head, orig_ptr, sizeof(snap_head));
        CHECK(q4_gdn_ckpt_ring_save_move(tiny_ring, fp, 9ULL, toks, 64u, Q4_CKPT_KIND_TURN_END, false, &s_err) != 0,
              "B3: save_move rejects oversized state against ram_cap_bytes");
        CHECK(s_err.gdn_state_dtype == Q4_GDN_STATE_DTYPE_FP32 &&
              s_err.gdn_s_data == orig_ptr &&
              s_err.gdn_s_bytes == orig_bytes &&
              memcmp(s_err.gdn_s_data, snap_head, sizeof(snap_head)) == 0,
              "B3: [P1-2] caller FP32 io_state 100% untouched on save_move error");
        q4_prefix_state_free(&s_err);
        q4_gdn_ckpt_ring_destroy(tiny_ring);
    }

    q4_gdn_ckpt_ring_destroy(ring);

    /* Live q4_engine_t (cpu-ref) capture & restore E2E bridge */
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode     = true;
    ecfg.max_context      = 256u;
    ecfg.kv_resident_toks = 64u;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "B3: open live cpu-ref q4_engine_t");
    if (!eng) return;

    q4_gdn_ckpt_ring_cfg_default(&rcfg);
    q4_gdn_ckpt_ring_t *ering = q4_gdn_ckpt_ring_create(&rcfg, NULL);
    CHECK(ering != NULL, "B3: create engine bridge ring");

    int32_t prompt1[16];
    for (uint32_t i = 0u; i < 16u; i++) prompt1[i] = (int32_t)(100u + i);

    CHECK(q4_engine_forward(eng, prompt1, 12u, 0u, prompt1, 12u, false, false, NULL) == 0,
          "B3: live engine forward 12 tokens");
    /* #327 Item #4 [P1]: mismatched n_tokens != kv_pos / seq_len MUST fail closed! */
    CHECK(q4_gdn_ckpt_ring_capture_engine(ering, eng, prompt1, 8u, Q4_CKPT_KIND_TAIL_T4) != 0,
          "B3: [#327] capture_engine rejects n_tokens(8) != kv_pos(12) fail-closed");
    {
        q4_prefix_state_t bad_seq;
        CHECK(make_synthetic_prefix_state(&bad_seq, 12u, 2u, 4u, 8u, 777u) == 0, "B3: synth bad_seq");
        uint8_t *orig_s = bad_seq.gdn_s_data;
        CHECK(q4_gdn_ckpt_ring_save_move(ering, fp, 9ULL, prompt1, 8u, Q4_CKPT_KIND_TAIL_T4, false, &bad_seq) != 0 &&
              bad_seq.gdn_s_data == orig_s,
              "B3: [#327] save_move rejects io_state->seq_len(12) != n_tokens(8) with untouched caller state");
        q4_prefix_state_free(&bad_seq);
    }
    CHECK(q4_gdn_ckpt_ring_capture_engine(ering, eng, prompt1, 12u, Q4_CKPT_KIND_PRE_THINK) == 0,
          "B3: capture_engine saves live q4_engine_t state into ring");

    CHECK(q4_engine_reset_kv(eng) == 0 && q4_engine_kv_pos(eng) == 0u,
          "B3: reset live engine KV to pos 0");

    uint32_t matched = 0u;
    q4_gdn_ckpt_slot_meta_t emeta;
    int rrc = q4_gdn_ckpt_ring_restore_engine(ering, eng, prompt1, 16u, 0u, &matched, &emeta);
    CHECK(rrc == 1 && matched == 12u && q4_engine_kv_pos(eng) == 12u &&
          emeta.kind == Q4_CKPT_KIND_PRE_THINK,
          "B3: restore_engine imports checkpoint & restores exact kv_pos=12");

    q4_gdn_ckpt_ring_destroy(ering);
    q4_engine_close(eng);
}

typedef struct ring_tsan_arg {
    q4_gdn_ckpt_ring_t *ring;
    uint32_t            tid;
    _Atomic uint32_t   *errors;
} ring_tsan_arg_t;

static void *ring_tsan_worker(void *arg) {
    ring_tsan_arg_t *a = (ring_tsan_arg_t *)arg;
    uint8_t fp[32];
    memset(fp, 0x33, sizeof(fp));
    int32_t toks[64];
    for (uint32_t i = 0u; i < 64u; i++) toks[i] = (int32_t)(1000u + i);

    for (uint32_t iter = 0u; iter < 80u; iter++) {
        uint32_t len = 16u + ((a->tid * 7u + iter) % 40u);
        q4_prefix_state_t st;
        if (make_synthetic_prefix_state(&st, len, 1u, 2u, 8u, (uint64_t)(a->tid * 1000u + iter + 1u)) != 0) {
            atomic_fetch_add(a->errors, 1u);
            break;
        }
        if (q4_gdn_ckpt_ring_save_move(a->ring, fp, 1ULL, toks, len,
                                       (iter % 4u == 0u) ? Q4_CKPT_KIND_SYSTEM : Q4_CKPT_KIND_PRE_THINK,
                                       false, &st) != 0) {
            q4_prefix_state_free(&st);
            atomic_fetch_add(a->errors, 1u);
        }
        q4_prefix_state_t out;
        q4_gdn_ckpt_slot_meta_t m;
        int hit = q4_gdn_ckpt_ring_restore_best(a->ring, fp, 1ULL, toks, 64u, 0u, false, true, &out, &m);
        if (hit < 0) {
            atomic_fetch_add(a->errors, 1u);
        } else if (hit == 1) {
            q4_prefix_state_free(&out);
        }
        q4_gdn_ckpt_ring_stats_t rs;
        q4_gdn_ckpt_ring_get_stats(a->ring, &rs);
        (void)q4_gdn_ckpt_ring_get_slot_meta(a->ring, iter % 4u, &m);
    }
    return NULL;
}

static void test_suite_b_tsan_concurrency(void) {
    printf("[B4] 4-thread concurrent TSan stress on rolling GDN checkpoint ring...\n");
    q4_gdn_ckpt_ring_cfg_t rcfg;
    q4_gdn_ckpt_ring_cfg_default(&rcfg);
    q4_gdn_ckpt_ring_t *ring = q4_gdn_ckpt_ring_create(&rcfg, NULL);
    CHECK(ring != NULL, "B4: create ring");
    if (!ring) return;

    _Atomic uint32_t errs = 0u;
    pthread_t th[4];
    ring_tsan_arg_t args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].ring   = ring;
        args[i].tid    = i;
        args[i].errors = &errs;
        CHECK(pthread_create(&th[i], NULL, ring_tsan_worker, &args[i]) == 0, "B4: spawn worker");
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);

    q4_gdn_ckpt_ring_stats_t rs;
    q4_gdn_ckpt_ring_get_stats(ring, &rs);
    CHECK(atomic_load(&errs) == 0u && rs.saves == 320ULL && rs.lookups == 320ULL,
          "B4: 320 concurrent saves + 320 restores complete with 0 errors/races");
    q4_gdn_ckpt_ring_destroy(ring);
}

/* =========================================================================
 * Suite C: Tier-Aware 4-Stage Post-Prefill Workspace/Runner Eviction
 *          (google-ai-edge/LiteRT#13339 + Morrowmake/fitq#131 + MNN#5060)
 * ========================================================================= */
typedef struct mock_runner_ctx {
    uint64_t                arena_bytes;
    uint32_t                teardown_calls;
    q4_prefill_evict_ctx_t *evict_ctx;
    int                     self_handle;
    bool                    reentrant_ok;
    bool                    unregister_self;
} mock_runner_ctx_t;

static uint64_t mock_runner_teardown(void *user_ctx) {
    mock_runner_ctx_t *m = (mock_runner_ctx_t *)user_ctx;
    if (!m) return 0ULL;
    m->teardown_calls++;
    /* [P1-3] Re-enter evict APIs from inside Stage 3 callback — must NEVER self-deadlock! */
    if (m->evict_ctx) {
        q4_prefill_evict_totals_t t;
        q4_prefill_evict_get_totals(m->evict_ctx, &t);
        m->reentrant_ok = true;
        if (m->unregister_self && m->self_handle >= 0) {
            if (q4_prefill_evict_unregister_runner(m->evict_ctx, m->self_handle) == 0) {
                m->self_handle = -1;
            }
        }
    }
    uint64_t freed = m->arena_bytes;
    m->arena_bytes = 0ULL;
    return freed;
}

static void test_suite_c_policy_matrix_and_env(void) {
    printf("[C1] Tier-aware eviction policy matrix (8GB/12GB/16GB/UFS) & env parser...\n");
    q4_prefill_evict_cfg_t cfg;
    q4_prefill_evict_cfg_default(&cfg);

    /* 8 GB device -> AGGRESSIVE */
    CHECK(q4_prefill_evict_select_policy(4096u, 7600.0, 2600.0, false, &cfg) == Q4_EVICT_POLICY_AGGRESSIVE,
          "C1: 8 GB tier selects AGGRESSIVE");
    /* UFS spill -> AGGRESSIVE even on 16 GB */
    CHECK(q4_prefill_evict_select_policy(11000u, 15500.0, 6000.0, true, &cfg) == Q4_EVICT_POLICY_AGGRESSIVE,
          "C1: UFS spill mode selects AGGRESSIVE");
    /* 12 GB device -> BALANCED, escalates to AGGRESSIVE under low MemAvail */
    CHECK(q4_prefill_evict_select_policy(6000u, 11500.0, 4200.0, false, &cfg) == Q4_EVICT_POLICY_BALANCED,
          "C1: 12 GB healthy MemAvail selects BALANCED");
    CHECK(q4_prefill_evict_select_policy(6000u, 11500.0, 1400.0, false, &cfg) == Q4_EVICT_POLICY_AGGRESSIVE,
          "C1: 12 GB low MemAvail escalates BALANCED -> AGGRESSIVE");
    /* 16 GB flagship -> STICKY_16GB (MNN#5060), escalates only under critical MemAvail */
    CHECK(q4_prefill_evict_select_policy(11000u, 15500.0, 6200.0, false, &cfg) == Q4_EVICT_POLICY_STICKY_16GB,
          "C1: 16 GB flagship selects STICKY_16GB (MNN#5060 sticky pool discipline)");
    CHECK(q4_prefill_evict_select_policy(11000u, 15500.0, 900.0, false, &cfg) == Q4_EVICT_POLICY_BALANCED,
          "C1: 16 GB critical MemAvail escalates STICKY_16GB -> BALANCED");

    /* Env override parser */
    bool exp = false;
    CHECK(q4_prefill_evict_parse_env("0", &exp) == Q4_EVICT_POLICY_OFF && exp, "C1: env=0 -> OFF");
    CHECK(q4_prefill_evict_parse_env("off", &exp) == Q4_EVICT_POLICY_OFF && exp, "C1: env=off -> OFF");
    CHECK(q4_prefill_evict_parse_env("sticky", &exp) == Q4_EVICT_POLICY_STICKY_16GB && exp, "C1: env=sticky");
    CHECK(q4_prefill_evict_parse_env("balanced", &exp) == Q4_EVICT_POLICY_BALANCED && exp, "C1: env=balanced");
    CHECK(q4_prefill_evict_parse_env("aggressive", &exp) == Q4_EVICT_POLICY_AGGRESSIVE && exp, "C1: env=aggressive");
    (void)q4_prefill_evict_parse_env("auto", &exp);
    CHECK(!exp, "C1: env=auto leaves explicit=false");
    CHECK(strcmp(q4_prefill_evict_policy_name(Q4_EVICT_POLICY_AGGRESSIVE), "aggressive") == 0,
          "C1: policy_name returns canonical string");
}

static void test_suite_c_four_stage_execution_and_engine(void) {
    printf("[C2] Live 4-stage post-prefill eviction + idempotency + q4_engine_t entry...\n");
    q4_prefill_evict_cfg_t cfg;
    q4_prefill_evict_cfg_default(&cfg);
    q4_prefill_evict_ctx_t *ctx = q4_prefill_evict_create(&cfg);
    CHECK(ctx != NULL, "C2: create evict ctx");
    if (!ctx) return;

    /* Stage 1: real temp file FD */
    char fpath[256];
    snprintf(fpath, sizeof(fpath), "%s/q4_v42_evict_%d.bin", get_tmp_base(), (int)getpid());
    int fd = open(fpath, O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0600);
    CHECK(fd >= 0, "C2: open temp streamed weight FD");
    uint8_t zeros[4096];
    memset(zeros, 0x55, sizeof(zeros));
    bool fd_wr_ok = (fd >= 0);
    for (int i = 0; i < 16 && fd_wr_ok; i++) {
        if (write(fd, zeros, sizeof(zeros)) != (ssize_t)sizeof(zeros)) fd_wr_ok = false;
    }
    CHECK(fd_wr_ok, "C2: wrote 64 KiB to temp streamed weight FD");
    int h_fd = q4_prefill_evict_register_fd(ctx, fd, 0ULL, 65536ULL, "q4rm_stream");
    CHECK(h_fd >= 0, "C2: register Stage 1 FD");

    /* Stage 2: MADVISE reusable page-aligned + MUNMAP ephemeral + FREE ephemeral */
    const size_t pg = q4_page_align_bytes();
    const size_t sz_madv = (pg > 65536u) ? (pg * 2u) : 65536u;
    void *buf_madv = NULL;
    CHECK(posix_memalign(&buf_madv, pg, sz_madv) == 0 && buf_madv != NULL, "C2: alloc aligned MADVISE buf");
    if (buf_madv) memset(buf_madv, 0x11, sz_madv);
    size_t sz_madv_var = sz_madv;

    size_t sz_mmap_var = (pg > 131072u) ? (pg * 2u) : 131072u;
    void *buf_mmap = mmap(NULL, sz_mmap_var, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(buf_mmap != MAP_FAILED, "C2: alloc ephemeral mmap buf");
    if (buf_mmap == MAP_FAILED) buf_mmap = NULL;
    else memset(buf_mmap, 0x22, sz_mmap_var);

    size_t sz_free_var = 65536u;
    void *buf_free = malloc(sz_free_var);
    CHECK(buf_free != NULL, "C2: alloc ephemeral malloc buf");
    if (buf_free) memset(buf_free, 0x33, sz_free_var);

    int h_b1 = q4_prefill_evict_register_host_buf(ctx, &buf_madv, &sz_madv_var, Q4_EVICT_BUF_MADVISE, "scratch_reusable");
    int h_b2 = q4_prefill_evict_register_host_buf(ctx, &buf_mmap, &sz_mmap_var, Q4_EVICT_BUF_MUNMAP,  "repack_mmap");
    int h_b3 = q4_prefill_evict_register_host_buf(ctx, &buf_free, &sz_free_var, Q4_EVICT_BUF_FREE,    "repack_heap");
    CHECK(h_b1 >= 0 && h_b2 >= 0 && h_b3 >= 0, "C2: register 3 Stage 2 host buffers");

    /* Stage 3: ephemeral prefill-only two-pass runner (64 MiB) + reentrant self-deadlock proof */
    mock_runner_ctx_t runner = { 64ULL * 1024ULL * 1024ULL, 0u, ctx, -1, false, false };
    int h_run = q4_prefill_evict_register_runner(ctx, "two_pass_k512", mock_runner_teardown, &runner);
    runner.self_handle = h_run;
    CHECK(h_run >= 0, "C2: register Stage 3 runner");

    mock_runner_ctx_t reent_runner = { 1024ULL, 0u, ctx, -1, false, true };
    int h_reent = q4_prefill_evict_register_runner(ctx, "reentrant_self_unreg", mock_runner_teardown, &reent_runner);
    reent_runner.self_handle = h_reent;
    CHECK(h_reent >= 0, "C2: register reentrant Stage 3 runner");

    /* Run 1: STICKY_16GB -> Stage 1 ONLY; Stages 2, 3, 4 untouched! */
    q4_prefill_evict_run_stats_t rs;
    CHECK(q4_prefill_evict_run(ctx, Q4_EVICT_POLICY_STICKY_16GB, 256u, &rs) == 0, "C2: run STICKY_16GB");
    CHECK(rs.stage1_fds_advised == 1u && rs.stage2_bufs_evicted == 0u &&
          rs.stage3_runners_evicted == 0u && !rs.stage4_allocator_purged &&
          buf_mmap != NULL && buf_free != NULL && runner.teardown_calls == 0u,
          "C2: STICKY_16GB runs Stage 1 fadvise only, preserving all buffers & runner");

    /* Run 2: BALANCED with tiny prompt (16 < min_prompt_tokens 32) -> Stage 1 only */
    CHECK(q4_prefill_evict_run(ctx, Q4_EVICT_POLICY_BALANCED, 16u, &rs) == 0, "C2: run BALANCED tiny prompt");
    CHECK(rs.stage1_fds_advised == 1u && rs.stage2_bufs_evicted == 0u && !rs.stage4_allocator_purged,
          "C2: tiny prompt skips Stages 2-4");

    /* Run 3: AGGRESSIVE with 256-tok prompt -> ALL 4 STAGES fire + reentrant callback succeeds! */
    CHECK(q4_prefill_evict_run(ctx, Q4_EVICT_POLICY_AGGRESSIVE, 256u, &rs) == 0, "C2: run AGGRESSIVE");
    CHECK(rs.stage1_fds_advised == 1u && rs.stage2_bufs_evicted == 3u &&
          buf_madv != NULL && buf_mmap == NULL && buf_free == NULL &&
          rs.stage3_runners_evicted == 2u &&
          rs.stage3_bytes_released == (64ULL * 1024ULL * 1024ULL + 1024ULL) &&
          runner.reentrant_ok && reent_runner.reentrant_ok && reent_runner.self_handle == -1 &&
          rs.stage4_allocator_purged && rs.total_bytes_reclaimed > 64ULL * 1024ULL * 1024ULL,
          "C2: AGGRESSIVE executes all 4 stages, nulls munmap/free slots, no callback self-deadlock");

    /* Run 4: Immediate repeat AGGRESSIVE -> idempotent, zero double-free, Stage 4 skipped (<4 MiB) */
    CHECK(q4_prefill_evict_run(ctx, Q4_EVICT_POLICY_AGGRESSIVE, 256u, &rs) == 0, "C2: repeat AGGRESSIVE idempotent");
    CHECK(rs.stage2_bufs_evicted == 1u && /* only reusable MADVISE remains */
          rs.stage3_runners_evicted == 0u && !rs.stage4_allocator_purged,
          "C2: repeat run is idempotent & skips Stage 4 below purge_min_bytes");

    /* Live q4_engine_t convenience wrapper */
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode  = true;
    ecfg.ram_budget_mb = 4096u; /* 8 GB tier -> AGGRESSIVE */
    ecfg.max_context   = 256u;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "C2: open 8 GB budget cpu-ref engine");
    if (eng) {
        CHECK(q4_prefill_evict_run_for_engine(ctx, eng, 256u, &rs) == 0 &&
              rs.policy_applied == Q4_EVICT_POLICY_AGGRESSIVE,
              "C2: run_for_engine auto-selects AGGRESSIVE for 4096 MiB budget");
        q4_engine_close(eng);
    }

    q4_prefill_evict_totals_t tot;
    q4_prefill_evict_get_totals(ctx, &tot);
    CHECK(tot.runs == 5ULL && tot.stage4_purges == 1ULL &&
          tot.stage3_bytes_total == (64ULL * 1024ULL * 1024ULL + 1024ULL),
          "C2: cumulative totals match exact 5 runs & 1 purge");

    CHECK(q4_prefill_evict_unregister_fd(ctx, h_fd) == 0, "C2: unregister FD");
    CHECK(q4_prefill_evict_unregister_host_buf(ctx, h_b1) == 0, "C2: unregister buf1");
    CHECK(q4_prefill_evict_unregister_host_buf(ctx, h_b2) == 0, "C2: unregister buf2");
    CHECK(q4_prefill_evict_unregister_host_buf(ctx, h_b3) == 0, "C2: unregister buf3");
    CHECK(q4_prefill_evict_unregister_runner(ctx, h_run) == 0, "C2: unregister runner");

    free(buf_madv);
    if (fd >= 0) close(fd);
    unlink(fpath);
    q4_prefill_evict_destroy(ctx);
}

typedef struct evict_tsan_arg {
    q4_prefill_evict_ctx_t *ctx;
    _Atomic uint32_t       *errors;
} evict_tsan_arg_t;

static void *evict_tsan_worker(void *arg) {
    evict_tsan_arg_t *a = (evict_tsan_arg_t *)arg;
    for (int i = 0; i < 60; i++) {
        q4_prefill_evict_run_stats_t rs;
        if (q4_prefill_evict_run(a->ctx, Q4_EVICT_POLICY_BALANCED, 128u, &rs) != 0) {
            atomic_fetch_add(a->errors, 1u);
        }
        q4_prefill_evict_totals_t tot;
        q4_prefill_evict_get_totals(a->ctx, &tot);
    }
    return NULL;
}

static void test_suite_c_tsan_concurrency(void) {
    printf("[C3] 4-thread concurrent TSan stress on 4-stage post-prefill eviction...\n");
    q4_prefill_evict_cfg_t cfg;
    q4_prefill_evict_cfg_default(&cfg);
    q4_prefill_evict_ctx_t *ctx = q4_prefill_evict_create(&cfg);
    CHECK(ctx != NULL, "C3: create evict ctx");
    if (!ctx) return;

    _Atomic uint32_t errs = 0u;
    pthread_t th[4];
    evict_tsan_arg_t args[4];
    for (int i = 0; i < 4; i++) {
        args[i].ctx    = ctx;
        args[i].errors = &errs;
        CHECK(pthread_create(&th[i], NULL, evict_tsan_worker, &args[i]) == 0, "C3: spawn worker");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);

    q4_prefill_evict_totals_t tot;
    q4_prefill_evict_get_totals(ctx, &tot);
    CHECK(atomic_load(&errs) == 0u && tot.runs == 240ULL,
          "C3: 240 concurrent eviction runs complete with 0 errors/races");
    q4_prefill_evict_destroy(ctx);
}

int main(void) {
    printf("=== Harmony v4.2 GDN Checkpoint Ring + DASC + Post-Prefill Eviction Suite ===\n");
    test_suite_a_dasc_qwen4_full_60mib();
    test_suite_a_sacred_latch_and_floors();
    test_suite_a_cu_slow_decay_stall_proof();
    test_suite_a_q4rm_reader_and_security();
    test_suite_a_adversarial_and_prefix_state();
    test_suite_b_cutpoints_and_multiturn_think_strip();
    test_suite_b_gap_eviction_and_identity_guards();
    test_suite_b_dasc_ring_ram_cap_and_engine_bridge();
    test_suite_b_tsan_concurrency();
    test_suite_c_policy_matrix_and_env();
    test_suite_c_four_stage_execution_and_engine();
    test_suite_c_tsan_concurrency();

    printf("=== Summary: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
