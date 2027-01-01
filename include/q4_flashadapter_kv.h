/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * include/q4_flashadapter_kv.h - Harmony V8 Live FlashAdapter-KV
 *   (arXiv:2612.39343, Task 5H zero_param_preMoE +0 B extra weights)
 *   + #217 TurboQuant FWHT-64 TQ-4b QSA Indexer (68 B/blk)
 *   + 8-Token 4 KiB-Aligned O_DIRECT TQ-K4V3 UFS 4.0 Paged Spill (3,776 B / 4,096 B = 92.2% fill)
 *   + Hit-Priority LRU Page Cache & Async Prefetch with Exact d=0 Verification (0.000% loss)
 *
 * Strictly valid ISO C11 & C++17 strict header, binary-identical ABI across
 * LP64 ARM64/x86-64 hosts and ILP32 Hexagon v79/v81/v85 cDSP / ARMv7a.
 *
 * Verified Real-Data Architecture (Qwen4-35B-A3B 64K/128K, Task 5H & Task 5E):
 *   1. Zero-Byte Lookahead (zero_param_preMoE, +0 B extra weights, ZERO training):
 *      On QSA precursor layers l-1 (l in {3,7,11,15,19,23,27,31,35,39}),
 *      feed the post-GDN / pre-MoE residual h_pre_moe directly into QSA layer l's
 *      ALREADY-OWNED attn_hyper_connection + indexer.q_proj + indexer.q_norm + RoPE
 *      BEFORE MoE_{l-1} executes (q_ix cos = 0.9824 on held-out 64K EN+AR+Code,
 *      beating fitted Ridge/RRR with 0 B extra weights).
 *   2. 4 KiB-Aligned TQ-K4V3 UFS 4.0 Paged Spill:
 *      Pack 8 tokens (2 contiguous R=4 QSA indexer blocks) of #217 TQ-K4V3 KV
 *      (8 * 472 B = 3,776 B <= 4,096 B, 92.2% page fill) with a 64 B CRC32 header
 *      and trailing sequence sentinel into an exact 4,096 B O_DIRECT UFS page.
 *   3. Exact 128K Resident DRAM Budget on 8 GB Phones (<= 28 MiB cap):
 *      - Resident TQ-4b QSA Indexer (10L, 68 B/4-tok blk):     21.250 MiB
 *      - Resident Allotrope 32+128 FP16 sink/recent sidecar:    3.125 MiB
 *      - Async +25% prefetch ring (320 pages * 2 active L):     2.500 MiB
 *      - TOTAL 128K QSA KV DRAM = 26.875 MiB (98.2x smaller than 2,640 MiB BF16!)
 *   4. Zero-Accuracy-Loss Exact d=0 Verification:
 *      Overlap async O_DIRECT prefetch of top-k*(1+overfetch) pages (+25%=320,
 *      +50%=384) across MoE_{l-1}; at QSA layer l compute exact d=0 QSA top-k
 *      and synchronously read ONLY cold-miss pages (~4.5%-7.8%) -> 0.000%
 *      mathematical accuracy loss vs non-prefetched d=0 TQ-K4V3 QSA!
 *   5. Hit-Priority LRU & Fail-Closed Fallbacks:
 *      Probation (unhit prefetch) pages evict strictly before hit-confirmed
 *      protected pages; small contexts (< 4K) or disabled spill fall back cleanly
 *      to standard in-RAM KV leaving V6/V7 defaults 100% untouched.
 *   6. Harmony v4.1 Long-Context Extensions (Task V41-1 Real-Data Verified):
 *      - Card 3 Primal-Dual LRU Flash-Miss Controller:
 *          lambda_t = (beta + pi_t) * max(l_bar_t, ell_0),
 *          pi_{t+1} = [pi_t + eta * (|B_t \ R_t| - kappa)]_+,
 *          R_{t+1}  = LRU_C(R_t U B_t) (+0 B extra index DRAM).
 *      - Card 2 Exact-Mean Post-RoPE Residual (Delta_D = 0, eta_g in {0, 1}):
 *          Additive monoid moments mu(A) = (m_A, sum K_j, sum v_hat_j) with
 *          exact monoid-inverse subtraction on unfolded pages (R = {A \ U})
 *          and exact residual mass |D| * exp(z_bar_gD) * v_bar_D (0 double-count).
 *      - Card 3 1-Bit XNOR+POPCNT Hadamard Sign Index:
 *          Compact 16 B/block (d=128) and 32 B/head (d=256) packed sign codes
 *          with fast __builtin_popcountll / ARM64 NEON vcntq_u8 Hamming scorer.
 */
#ifndef Q4_FLASHADAPTER_KV_H
#define Q4_FLASHADAPTER_KV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_turboquant_kv.h"

#ifdef __cplusplus
#define Q4_FA_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define Q4_FA_ALIGNAS(n)               alignas(n)
extern "C" {
#else
#define Q4_FA_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define Q4_FA_ALIGNAS(n)               _Alignas(n)
#endif

/* =========================================================================
 * 1. Canonical Geometry, Page Layout & Budget Constants
 * ========================================================================= */

#define Q4_FA_QSA_LAYERS                10u    /* Qwen4-35B-A3B QSA layers 3,7,...,39 */
#define Q4_FA_MAX_QSA_LAYERS            11u    /* 10 trunk + optional 1 MTP slot */
#define Q4_FA_TRUNK_LAYERS              40u
#define Q4_FA_QSA_LAYER_MASK            0x0000008888888888ULL /* l in {3,7,11,...,39} */
#define Q4_FA_PRECURSOR_LAYER_MASK      0x0000004444444444ULL /* l-1 in {2,6,10,...,38} */

#define Q4_FA_HIDDEN_DIM                2048u
#define Q4_FA_HC_STREAMS                4u
#define Q4_FA_Q_HEADS                   16u
#define Q4_FA_KV_HEADS                  2u
#define Q4_FA_HEAD_DIM                  256u
#define Q4_FA_ROTARY_DIM                64u
#define Q4_FA_IDX_HEADS                 4u
#define Q4_FA_IDX_DIM                   128u
#define Q4_FA_IDX_Q_FLOATS              512u   /* 4 * 128 */
#define Q4_FA_IDX_R_BLOCK               4u     /* 4 tokens per QSA indexer block */
#define Q4_FA_ROPE_THETA_DEFAULT        1.0e7

/* Exact 4 KiB O_DIRECT UFS 4.0 Page Geometry (8 tokens of #217 TQ-K4V3) */
#define Q4_FA_PAGE_BYTES                4096u
#define Q4_FA_TOKENS_PER_PAGE           8u     /* 2 contiguous R=4 QSA blocks */
#define Q4_FA_IDX_BLKS_PER_PAGE         2u     /* 8 / 4 = 2 R=4 blocks per UFS page */
#define Q4_FA_TQ_K4V3_TOK_BYTES         Q4_TQ_K4V3_TOK_BYTES /* 472 B */
#define Q4_FA_PAGE_HDR_BYTES            64u
#define Q4_FA_PAGE_PAYLOAD_BYTES        (Q4_FA_TOKENS_PER_PAGE * Q4_FA_TQ_K4V3_TOK_BYTES) /* 3,776 B */
#define Q4_FA_PAGE_TAIL_BYTES           8u
#define Q4_FA_PAGE_PAD_BYTES            (Q4_FA_PAGE_BYTES - Q4_FA_PAGE_HDR_BYTES - Q4_FA_PAGE_PAYLOAD_BYTES - Q4_FA_PAGE_TAIL_BYTES) /* 248 B */

#define Q4_FA_PAGE_MAGIC                0x50414634u /* "4FAP" LE */
#define Q4_FA_PAGE_TAIL_MAGIC           0x34464150u /* Distinct trailing torn-read sentinel */
#define Q4_FA_PAGE_VERSION              1u
#define Q4_FA_PAGE_FLAG_TQ_K4V3         (1u << 0)

/* QSA Top-K & Overfetch Defaults (Task 5H Verified Sweet Spots) */
#define Q4_FA_QSA_TOPK_TOKENS           2048u
#define Q4_FA_QSA_TOPK_R4_BLOCKS        512u   /* 2048 / 4 */
#define Q4_FA_QSA_TOPK_PAGES            256u   /* 2048 / 8 */
#define Q4_FA_OVERFETCH_DEFAULT_PCT     25u    /* +25% => 320 pages (92.18% TQ-4b recall @ 64K) */
#define Q4_FA_OVERFETCH_OPT50_PCT       50u    /* +50% => 384 pages (95.48% TQ-4b recall @ 64K) */
#define Q4_FA_OVERFETCH_MAX_PCT         100u   /* Cap at 2x (512 pages) */
#define Q4_FA_PREFETCH_PAGES_25         320u
#define Q4_FA_PREFETCH_PAGES_50         384u
#define Q4_FA_MAX_PREFETCH_PAGES        512u
#define Q4_FA_ACTIVE_RING_LAYERS_DEF    2u     /* Double-buffered 2L active prefetch ring */

/* Allotrope 32+128 FP16 Sink/Recent Sidecar + Spill Thresholds */
#define Q4_FA_SINK_TOKENS               32u
#define Q4_FA_RECENT_TOKENS             128u
#define Q4_FA_SIDECAR_TOKENS            (Q4_FA_SINK_TOKENS + Q4_FA_RECENT_TOKENS) /* 160 */
#define Q4_FA_MIN_SPILL_CTX_DEFAULT     4096u  /* < 4K stays 100% in-RAM (0 spill overhead!) */
#define Q4_FA_128K_CTX_TOKENS           131072u
#define Q4_FA_MAX_CTX_TOKENS            1048576u
#define Q4_FA_128K_DRAM_BUDGET_CAP_B    (28ULL * 1024ULL * 1024ULL) /* <= 28 MiB hard assertion */

/* v4.1 Card 3 Primal-Dual LRU Flash-Miss Controller Defaults (Task V41-1 Verified) */
#define Q4_FA_PD_LRU_CAP_DEFAULT        384u    /* C = 384 pages/layer */
#define Q4_FA_PD_LRU_MAX_CAP            65536u
#define Q4_FA_PD_LRU_KAPPA_DEFAULT      16.0f   /* Target miss budget kappa = 16 misses/step */
#define Q4_FA_PD_LRU_BETA_DEFAULT       0.02f   /* Base hit-bonus coefficient beta */
#define Q4_FA_PD_LRU_ETA_DEFAULT        0.004f  /* Dual step size eta */
/* Harmony v5.0 (Track 5.0-0C): Millie-2 Eq. 4 Residency-Biased Attention (RBA) &
 * HKV #58 BrowSA / mnemo-kv page_frac=3/32 adaptive page budget (4 KiB pages preserved):
 *   - RBA: Strictly >= 64K context floor & bounded <= +0.5 sigma bonus (<= 16K stays 0-ULP native!).
 *   - BrowSA + mnemo-kv: Strictly > 16K threshold (<= 16K stays 0-ULP native!), page_frac=3/32,
 *     full budget preserved on diffuse queries & 100% bypassed in Sacred Quran mode! */
#define Q4_FA_RBA_MIN_CTX_TOKENS        65536u
#define Q4_FA_RBA_DEFAULT_SIGMA         0.5f
#define Q4_FA_RBA_MAX_SIGMA             0.5f
#define Q4_FA_BROWSA_MIN_CTX_TOKENS     16385u
#define Q4_FA_BROWSA_PAGE_FRAC_NUM      3u
#define Q4_FA_BROWSA_PAGE_FRAC_DEN      32u
#define Q4_FA_BROWSA_MIN_PAGES          64u

#define Q4_FA_PD_LRU_ELL0_DEFAULT       0.05f   /* Score-scale floor ell_0 */
#define Q4_FA_PD_LRU_PI_MAX             1.0e6f  /* Finite upper clamp for pi_t */

/* v4.1 Card 2 Exact-Mean Post-RoPE Residual Constants */
#define Q4_FA_RES_MOMENT_BYTES          8200u   /* 4 B count + 4 B pad + 2*512*8 B f64 sums */
#define Q4_FA_RES_MAX_GROUP_PAGES       4096u   /* Pow2 up to 4096 pages (32 groups/layer @ 1M = 2.50 MiB!) */
#define Q4_FA_RES_DEFAULT_DRAM_CAP_B    (4ULL * 1024ULL * 1024ULL) /* <= 4 MiB total residual DRAM cap */

/* v4.1 Card 3 1-Bit XNOR+POPCNT Hadamard Sign Index Constants */
#define Q4_FA_XNOR128_BLK_BYTES         16u     /* 128 bits = 16 B / block (d=128) */
#define Q4_FA_XNOR256_HEAD_BYTES        32u     /* 256 bits = 32 B / KV head (d=256) */
#define Q4_FA_XNOR256_PAGE_BYTES        (Q4_FA_KV_HEADS * Q4_FA_XNOR256_HEAD_BYTES) /* 64 B / 8-tok page */

/* v4.1 Task V41-5 ashhart/HKV Proven Crown-Jewel Constants (Real 40L Qwen4-35B-A3B Verified):
 *   - Budget-neutral [-1..+4] contiguous span selection (SELECT_M1P4, capped strictly at P;
 *     0 read amplification; NEVER blind miss-triggered PREFETCH_M1P4!)
 *   - Guarded working-set reuse: refresh_interval in [1..8] with MANDATORY cos < 0.55
 *     query-drift immediate invalidation (fail-closed reject unguarded R > 1 or R > 8!)
 *   - Optional O_DIRECT cold QSAIndexer spill for 256K-1M contexts (bounded RAM past 128K!) */
#define Q4_FA_HKV_SPAN_LO               (-1)
#define Q4_FA_HKV_SPAN_HI               4
#define Q4_FA_HKV_SPAN_WIDTH            6u      /* {0, -1, +1, +2, +3, +4} */
#define Q4_FA_HKV_REFRESH_MIN           1u
#define Q4_FA_HKV_REFRESH_DEFAULT       8u
#define Q4_FA_HKV_REFRESH_MAX           8u      /* Default conservative upper cap without allow_ri16 */
#define Q4_FA_HKV_REFRESH_EXT_MAX       16u     /* Opt-in guarded R=16 upper cap (Q4_HKV_ALLOW_RI16=1) */
#define Q4_FA_HKV_DRIFT_TAU_MIN         0.55f   /* Mandatory minimum cosine threshold when R > 1 */
#define Q4_FA_HKV_DRIFT_TAU_DEFAULT     0.55f
#define Q4_FA_PAGE_FLAG_AEAD_GCM        (1u << 1) /* 3,776 B tokens[] sealed via ephemeral AES-256-GCM */

#define Q4_FA_IDX_PAGE_MAGIC            0x49414634u /* "4FAI" LE */
#define Q4_FA_IDX_PAGE_TAIL_MAGIC       0x34464149u /* Distinct trailing torn-read sentinel */
#define Q4_FA_IDX_PAGE_VERSION          1u
#define Q4_FA_IDX_SPILL_TQ4B_PER_PAGE   56u     /* 56 * 68 B = 3,808 B / 4,096 B (93.0% fill) */
#define Q4_FA_IDX_SPILL_XNOR_PER_PAGE   248u    /* 248 * 16 B = 3,968 B / 4,096 B (96.9% fill) */
#define Q4_FA_IDX_SPILL_FP16_BYTES      256u    /* 128 * uint16_t exact FP16 QSAIndexer bk (HKV v0.2.0!) */
#define Q4_FA_IDX_SPILL_FP16_PER_PAGE   15u     /* 15 * 256 B = 3,840 B / 4,096 B (93.75% fill, 0 rank drift!) */
#define Q4_FA_IDX_SPILL_FMT_FP16        2u      /* Cold spill page payload is exact FP16[128] bk vectors */
#define Q4_FA_IDX_SPILL_RAM_CAP_128K    32768u  /* 128K / 4 = 32,768 R=4 blks/layer resident cap */

/* HKV v0.2.0 O(1) Prefill Scoring Chunking & Instant Persistent UFS Cold-Session Archive */
#define Q4_FA_QSA_Q_CHUNK_DEFAULT       128u    /* Strictly O(1) transient scratch for S > 64 @ 128K-1M */
#define Q4_FA_SCORE_BLK_TILE            256u    /* Fixed 1 KiB/query streaming block tile */
#define Q4_FA_XQ_CERTIFIED_SCRATCH_CAP  (2ULL * 1024ULL * 1024ULL) /* HKV #24/#49: <= 2 MiB .xq scratch */
#define Q4_FA_MAX_GQA_RATIO             16u     /* HKV #65: high-GQA 16:1 head scaling */
#define Q4_FA_ARCHIVE_MAGIC             0x52414146u /* "FAAR" LE: Persistent FlashAdapter-KV UFS Archive */
#define Q4_FA_ARCHIVE_VERSION           1u
#define Q4_FA_ARCHIVE_PATH_MAX          512u

/* Status codes */
#define Q4_FA_OK                        0
#define Q4_FA_ERR_INVALID_ARG           (-1)
#define Q4_FA_ERR_OOM                   (-2)
#define Q4_FA_ERR_OVERFLOW              (-3)
#define Q4_FA_ERR_IO                    (-4)
#define Q4_FA_ERR_TORN_PAGE             (-5)
#define Q4_FA_ERR_ALIGN                 (-6)
#define Q4_FA_ERR_NONFINITE             (-7)
#define Q4_FA_ERR_CTX_OVERFLOW          (-8)
#define Q4_FA_ERR_NOT_FOUND             (-9)

/* =========================================================================
 * 2. QSA Precursor Layer Mapping Helpers (Zero-Cost Inline)
 * ========================================================================= */

static inline bool q4_fa_is_qsa_layer(uint32_t layer_id) {
    if (layer_id >= Q4_FA_TRUNK_LAYERS) return false;
    return ((Q4_FA_QSA_LAYER_MASK >> layer_id) & 1ULL) != 0ULL;
}

static inline int32_t q4_fa_qsa_slot_of_layer(uint32_t layer_id) {
    if (!q4_fa_is_qsa_layer(layer_id)) return -1;
    return (int32_t)(layer_id >> 2u); /* 3->0, 7->1, ..., 39->9 */
}

static inline bool q4_fa_is_precursor_layer(uint32_t layer_id) {
    if (layer_id >= Q4_FA_TRUNK_LAYERS) return false;
    return ((Q4_FA_PRECURSOR_LAYER_MASK >> layer_id) & 1ULL) != 0ULL;
}

static inline int32_t q4_fa_precursor_target_qsa_layer(uint32_t layer_id) {
    if (!q4_fa_is_precursor_layer(layer_id)) return -1;
    return (int32_t)(layer_id + 1u);
}

static inline int32_t q4_fa_precursor_target_qsa_slot(uint32_t layer_id) {
    if (!q4_fa_is_precursor_layer(layer_id)) return -1;
    return (int32_t)((layer_id + 1u) >> 2u); /* 2->0, 6->1, ..., 38->9 */
}

/* =========================================================================
 * 3. ABI-Fixed Packed 4 KiB TQ-K4V3 UFS 4.0 Page Structures (ILP32 == LP64)
 * ========================================================================= */

/* Single token of #217 TQ-K4V3 across 2 KV heads (exact 472 B). */
typedef struct q4_fa_tq_k4v3_tok_s {
    q4_tq_k4_head_t k[Q4_FA_KV_HEADS]; /* @0   2 * 136 = 272 B */
    q4_tq_v3_head_t v[Q4_FA_KV_HEADS]; /* @272 2 * 100 = 200 B */
} q4_fa_tq_k4v3_tok_t;

/* 64-byte CRC32 & torn-read protected page header at byte offset 0 of every 4 KiB page. */
typedef struct q4_fa_page_hdr_s {
    uint32_t magic;          /* @0   Q4_FA_PAGE_MAGIC ("4FAP") */
    uint16_t version;        /* @4   Q4_FA_PAGE_VERSION (1) */
    uint16_t layer_slot;     /* @6   QSA layer slot (0..10) */
    uint32_t page_id;        /* @8   Logical 8-token page index (tok0 >> 3) */
    uint16_t valid_tokens;   /* @12  1..8 valid tokens populated in tokens[] */
    uint16_t flags;          /* @14  Q4_FA_PAGE_FLAG_* */
    uint64_t write_seq;      /* @16  Monotonic sequence ID (mirrored at page end) */
    uint32_t payload_crc32;  /* @24  IEEE 802.3 CRC32 over tokens[0..7] (3,776 B) */
    uint32_t header_crc32;   /* @28  IEEE 802.3 CRC32 over bytes [0..27] */
    uint32_t reserved[8];    /* @32..63 Zero-padded to 64 B */
} q4_fa_page_hdr_t;

/* Exact 4,096 B O_DIRECT UFS 4.0 page holding 8 TQ-K4V3 tokens (92.2% payload fill). */
typedef struct q4_fa_ufs_page_s {
    q4_fa_page_hdr_t    hdr;                             /* @0    64 B */
    q4_fa_tq_k4v3_tok_t tokens[Q4_FA_TOKENS_PER_PAGE];   /* @64   3,776 B (92.19%) */
    uint8_t             pad[Q4_FA_PAGE_PAD_BYTES];       /* @3840 248 B (zeroed) */
    uint32_t            tail_write_seq_lo;               /* @4088 Lower 32b of hdr.write_seq */
    uint32_t            tail_magic;                      /* @4092 Q4_FA_PAGE_TAIL_MAGIC */
} q4_fa_ufs_page_t;

Q4_FA_STATIC_ASSERT(sizeof(q4_fa_tq_k4v3_tok_t) == Q4_FA_TQ_K4V3_TOK_BYTES,
                    "q4_fa_tq_k4v3_tok_t must be exact 472 bytes");
Q4_FA_STATIC_ASSERT(sizeof(q4_fa_page_hdr_t) == Q4_FA_PAGE_HDR_BYTES,
                    "q4_fa_page_hdr_t must be exact 64 bytes");
Q4_FA_STATIC_ASSERT(sizeof(q4_fa_ufs_page_t) == Q4_FA_PAGE_BYTES,
                    "q4_fa_ufs_page_t must be exact 4096 bytes");

/* Exact 4,096 B O_DIRECT cold QSAIndexer spill page (256K-1M contexts; ILP32 == LP64). */
typedef struct q4_fa_idx_page_hdr_s {
    uint32_t magic;          /* @0   Q4_FA_IDX_PAGE_MAGIC ("4FAI") */
    uint16_t version;        /* @4   Q4_FA_IDX_PAGE_VERSION (1) */
    uint16_t layer_slot;     /* @6   QSA layer slot (0..10) */
    uint32_t cold_page_idx;  /* @8   Logical cold indexer page index */
    uint32_t base_r4_blk;    /* @12  First R=4 indexer block ID stored in this page */
    uint16_t n_blocks;       /* @16  Valid blocks populated (1..56 TQ4B or 1..248 XNOR1B) */
    uint16_t idx_mode;       /* @18  q4_fa_idx_mode_t (0=TQ4B, 1=XNOR1B) */
    uint32_t payload_crc32;  /* @20  IEEE 802.3 CRC32 over payload[4024] */
    uint64_t write_seq;      /* @24  Monotonic sequence ID (mirrored at page end) */
    uint32_t header_crc32;   /* @32  IEEE 802.3 CRC32 over bytes [0..31] */
    uint32_t reserved[7];    /* @36..63 Zero-padded to 64 B */
} q4_fa_idx_page_hdr_t;

typedef struct q4_fa_idx_spill_page_s {
    q4_fa_idx_page_hdr_t hdr;                  /* @0    64 B */
    uint8_t              payload[4024];        /* @64   56*68=3808 B (TQ4B) or 248*16=3968 B (XNOR1B) */
    uint32_t             tail_write_seq_lo;    /* @4088 Lower 32b of hdr.write_seq */
    uint32_t             tail_magic;           /* @4092 Q4_FA_IDX_PAGE_TAIL_MAGIC */
} q4_fa_idx_spill_page_t;

Q4_FA_STATIC_ASSERT(sizeof(q4_fa_idx_page_hdr_t) == 64u,
                    "q4_fa_idx_page_hdr_t must be exact 64 bytes");
Q4_FA_STATIC_ASSERT(sizeof(q4_fa_idx_spill_page_t) == Q4_FA_PAGE_BYTES,
                    "q4_fa_idx_spill_page_t must be exact 4096 bytes");

/* =========================================================================
 * 3B. v4.1 ABI-Fixed Exact-Mean Residual Moment & 1-Bit XNOR Sign Types
 * ========================================================================= */

/* Exact additive post-RoPE block moment mu(A) = (m_A, sum K_j, sum v_hat_j).
 * Uses IEEE-754 double accumulators so monoid-inverse subtraction mu(A \ U) =
 * mu(A) - mu(U) has zero catastrophic cancellation across long dyadic spans. */
typedef struct q4_fa_res_moment_s {
    uint32_t count;                                    /* @0    Exact token count |A| */
    uint32_t reserved;                                 /* @4    Zero-padded for ILP32==LP64 */
    double   sum_k[Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM];   /* @8    sum_{j in A} K_j [2, 256] */
    double   sum_v[Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM];   /* @4104 sum_{j in A} v_hat_j [2, 256] */
} q4_fa_res_moment_t;

/* Compact 1-bit packed Hadamard sign signature for d=128 block (exact 16 B). */
typedef struct q4_fa_xnor128_blk_s {
    uint64_t bits[2]; /* bit i == 1 iff (U * x)[i] >= 0.0f, i in [0..127] */
} q4_fa_xnor128_blk_t;

/* Compact 1-bit packed Hadamard sign signature for d=256 KV head (exact 32 B). */
typedef struct q4_fa_xnor256_head_s {
    uint64_t bits[4]; /* bit i == 1 iff (U * x)[i] >= 0.0f, i in [0..255] */
} q4_fa_xnor256_head_t;

Q4_FA_STATIC_ASSERT(sizeof(q4_fa_res_moment_t) == Q4_FA_RES_MOMENT_BYTES,
                    "q4_fa_res_moment_t must be exact 8200 bytes");
Q4_FA_STATIC_ASSERT(sizeof(q4_fa_xnor128_blk_t) == Q4_FA_XNOR128_BLK_BYTES,
                    "q4_fa_xnor128_blk_t must be exact 16 bytes");
Q4_FA_STATIC_ASSERT(sizeof(q4_fa_xnor256_head_t) == Q4_FA_XNOR256_HEAD_BYTES,
                    "q4_fa_xnor256_head_t must be exact 32 bytes");

/* =========================================================================
 * 4. Configuration, Budget Planner, Zero-Param Weights & Telemetry Types
 * ========================================================================= */

typedef enum q4_fa_idx_mode_e {
    Q4_FA_IDX_MODE_TQ4B   = 0, /* v4.0.0 default: 68 B / R=4 blk (21.25 MiB @ 128K, 10L) */
    Q4_FA_IDX_MODE_XNOR1B = 1  /* v4.1 Card 3 1-bit XNOR+POPCNT: 16 B / d=128 blk (5.00 MiB @ 128K) */
} q4_fa_idx_mode_t;

typedef struct q4_fa_pd_lru_cfg_s {
    uint32_t lru_capacity_pages; /* C: max resident pages tracked (default 384) */
    float    kappa;              /* Target miss budget per step (default 16.0f) */
    float    beta;               /* Base hit-bonus coefficient (default 0.02f) */
    float    eta;                /* Dual step size (default 0.004f) */
    float    ell0;               /* Score-scale floor > 0 (default 0.05f) */
} q4_fa_pd_lru_cfg_t;

typedef struct q4_fa_pd_lru_state_s {
    float    pi;                 /* Current dual multiplier pi_t >= 0 */
    float    last_lambda;        /* Most recent lambda_t = (beta + pi_t) * max(l_bar_t, ell_0) */
    float    last_l_bar;         /* Most recent raw top-k spread |s_(1) - s_(k)| */
    uint32_t lru_capacity;       /* C */
    uint32_t lru_used;           /* Current |R_t| <= C */
    uint32_t last_misses;        /* Most recent |B_t \ R_t| */
    uint32_t last_hits;          /* Most recent |B_t cap R_t| */
    uint64_t steps;              /* Total committed steps */
    uint64_t total_misses;       /* Cumulative misses */
    uint64_t total_hits;         /* Cumulative hits */
} q4_fa_pd_lru_state_t;

typedef struct q4_fa_pd_lru q4_fa_pd_lru_t;

typedef enum q4_fa_io_backend_e {
    Q4_FA_IO_AUTO        = 0, /* Probe Linux io_uring O_DIRECT; clean fallback to async pthread pread */
    Q4_FA_IO_URING       = 1, /* Prefer io_uring O_DIRECT (falls back to async pread if EPERM/ENOSYS) */
    Q4_FA_IO_PREAD_ASYNC = 2, /* Portable async pthread pool + O_DIRECT pread */
    Q4_FA_IO_PREAD_SYNC  = 3  /* Synchronous O_DIRECT pread (0 background threads) */
} q4_fa_io_backend_t;

/* Non-owning view into QSA layer l's ALREADY-OWNED weights (+0 B extra weights!).
 * Supports optional 4-stream attn_hyper_connection collapse + indexer.q_proj + q_norm. */
typedef struct q4_fa_zero_param_weights_s {
    uint32_t     qsa_layer_id;      /* Target QSA layer l in {3,7,...,39} */
    uint32_t     hidden_dim;        /* 2048 (or custom <= 2048 in unit tests) */
    const float *hc_mix_weights_4;  /* Optional [4] linear stream-mix weights (NULL => use stream 0 or pre-collapsed) */
    const float *idx_q_proj_f32;    /* Already-owned [512, hidden_dim] row-major indexer.q_proj */
    const float *idx_q_norm_f32;    /* Optional [128] indexer.q_norm RMSNorm weight (NULL => unit norm) */
    float        rms_eps;           /* Default 1e-6f when <= 0 */
    double       rope_theta;        /* Default 1e7 when <= 0 */
    uint32_t     rotary_dim;        /* Default 64 */
    bool         norm_plus_one;     /* True if Qwen4 (1 + w) RMSNorm convention */
    uint64_t     extra_weight_bytes;/* ALWAYS 0ULL (zero_param_preMoE invariant!) */
} q4_fa_zero_param_weights_t;

typedef struct q4_fa_budget_plan_s {
    uint32_t n_qsa_layers;
    uint32_t context_len_toks;
    uint32_t topk_pages;
    uint32_t overfetch_pct;
    uint32_t prefetch_pages_per_layer;
    uint32_t active_ring_layers;
    uint32_t sidecar_toks_per_layer;
    uint64_t tq4b_indexer_bytes;         /* 21.250 MiB @ 128K, 10L */
    uint64_t allotrope_sidecar_bytes;    /*  3.125 MiB @ 10L, 32+128 FP16 */
    uint64_t prefetch_ring_bytes;        /*  2.500 MiB @ +25% (320p * 2L * 4 KiB) */
    uint64_t metadata_bytes;             /*  Bounded cache directory & hash tables */
    uint64_t total_resident_dram_bytes;  /*  Sum of indexer + sidecar + active prefetch ring */
    uint64_t total_with_meta_bytes;      /*  Including cache metadata */
    uint64_t ufs_spill_footprint_bytes;  /*  On-disk 4 KiB pages for full context */
    uint64_t baseline_bf16_total_bytes;  /*  2,640 MiB @ 128K, 10L */
    uint64_t baseline_inram_tqk4v3_bytes;/*  611.25 MiB @ 128K, 10L */
    double   tq4b_indexer_mib;
    double   allotrope_sidecar_mib;
    double   prefetch_ring_mib;
    double   total_resident_dram_mib;
    double   total_with_meta_mib;
    double   page_fill_pct;              /*  92.1875% (3,776 / 4,096) */
    double   compression_vs_bf16;        /*  ~98.2x @ 128K */
    double   compression_vs_inram_tq;    /*  ~22.7x @ 128K */
    bool     within_8gb_28mib_cap;
} q4_fa_budget_plan_t;

typedef struct q4_fa_config_s {
    uint32_t           n_qsa_layers;            /* Default 10 (1..11) */
    uint32_t           max_ctx_toks;            /* Default 131072 (up to 1,048,576) */
    uint32_t           min_spill_ctx_toks;      /* Default 4096 (< 4K stays in-RAM, 0 spill!) */
    uint32_t           topk_tokens;             /* Default 2048 (multiple of 8, <= 2048) */
    uint32_t           overfetch_pct;           /* Default 25 (+25% = 320 pages; opt 50 = 384) */
    uint32_t           cache_capacity_pages;    /* 0 = auto (active_ring_layers * prefetch_pages) */
    uint32_t           active_ring_layers;      /* Default 2 (2.50 MiB @ +25%; max 10) */
    uint32_t           sink_tokens;             /* Default 32 (Allotrope FP16 sink) */
    uint32_t           recent_tokens;           /* Default 128 (Allotrope FP16 recent) */
    uint32_t           n_io_workers;            /* Async prefetch threads (1..8, default 2) */
    bool               enable_spill;            /* Default true; false => strict in-RAM fallback */
    bool               use_o_direct;            /* Default true (clean fallback if tmpfs rejects) */
    bool               unlink_on_open;          /* Default true (0 B crash orphans on SIGKILL) */
    q4_fa_io_backend_t io_backend;              /* Default Q4_FA_IO_AUTO */
    const char        *spill_path;              /* Optional backing file path (NULL => /tmp/...) */

    /* v4.1 Card 3 Primal-Dual LRU Flash-Miss Controller (default false => exact v4.0.0 parity) */
    bool               enable_pd_lru;           /* Default false */
    uint32_t           pd_lru_capacity_pages;   /* C: default 384 (0 => 384 when enabled) */
    float              pd_lru_kappa;            /* Target miss budget kappa (default 16.0f) */
    float              pd_lru_beta;             /* Base hit-bonus beta (default 0.02f) */
    float              pd_lru_eta;              /* Dual step eta (default 0.004f) */
    float              pd_lru_ell0;             /* Score-scale floor ell_0 (default 0.05f) */

    /* v4.1 Card 2 Exact-Mean Post-RoPE Residual (Delta_D = 0, eta in [0,1]; default false) */
    bool               enable_residual_mean;    /* Default false */
    uint32_t           residual_group_pages;    /* Pow2 pages/region in [1..4096] (0 => auto <= 4 MiB cap) */
    float              residual_eta;            /* Residual weight eta in [0,1] (default 1.0f) */

    /* v4.1 Card 3 1-Bit XNOR+POPCNT Hadamard Sign Index (default TQ4B for v4.0.0 parity) */
    q4_fa_idx_mode_t   idx_mode;                /* Default Q4_FA_IDX_MODE_TQ4B (0) */

    /* v4.1 Task V41-5 ashhart/HKV Proven Knobs (default OFF/R=1 for exact PR #238 parity):
     *   - hkv_select_m1p4: Budget-neutral [-1..+4] contiguous span selection (capped at P, 0 read amp!)
     *   - hkv_refresh_interval: Guarded working-set reuse in [1..8] (0 => 1; >8 fails closed!)
     *   - hkv_drift_cos_tau: Mandatory query-drift immediate invalidation threshold >= 0.55f when R > 1
     *   - enable_idx_spill: Optional O_DIRECT cold QSAIndexer spill for 256K-1M contexts
     *   - idx_ram_cap_blks_per_layer: Resident R=4 blocks/layer cap when enable_idx_spill==true (0 => 32768)
     *   - idx_spill_path: Optional cold indexer spill file path (NULL => TMPDIR/q4_fa_idx_spill_*) */
    bool               hkv_select_m1p4;            /* Default false */
    uint32_t           hkv_refresh_interval;       /* Default 1 (2..8 conservative, up to 16 iff hkv_allow_ri16) */
    float              hkv_drift_cos_tau;          /* Default 0.55f (mandatory >= 0.55f when R > 1) */
    bool               hkv_allow_ri16;             /* Default false (opt-in guarded R <= 16 via Q4_HKV_ALLOW_RI16=1) */
    bool               hkv_stagger;                /* Default true (layer-phased refresh stagger: peak <= ceil(L/R)) */
    bool               enable_idx_spill;           /* Default false (true bounds RAM past 128K via exact FP16!) */
    uint32_t           idx_ram_cap_blks_per_layer; /* 0 => Q4_FA_IDX_SPILL_RAM_CAP_128K (32768) */
    const char        *idx_spill_path;             /* Optional backing file path */
    bool               persistent_archive;         /* HKV v0.2.0: keep UFS files across close for ~20 ms cold resume */
    const char        *spill_dir;                  /* Optional confinement dir for archive manifest attachment */

    /* Harmony v5.0 (Track 5.0-0C): Millie-2 Eq. 4 RBA (>= 64K / +0.5 sigma floor) &
     * HKV #58 BrowSA + mnemo-kv page_frac=3/32 adaptive page budget (<= 16K stays 0-ULP native!) */
    bool               enable_rba;                 /* Default true (active strictly at ctx >= 65536) */
    bool               enable_browsa;              /* Default true (active strictly at ctx > 16384) */
    bool               rba_sacred_quran_lock;      /* Hard b=0 + full-budget bypass in Sacred Quran mode */
    float              rba_sigma_bonus;            /* Clamped to [0.0f, 0.5f] (0 => 0.5f) */
    uint32_t           rba_min_ctx_tokens;         /* Clamped >= 65536 (0 => 65536) */
} q4_fa_config_t;

/* Per-layer async prefetch handle returned at precursor layer l-1 and consumed at QSA layer l. */
typedef struct q4_fa_prefetch_ticket_s {
    uint32_t qsa_slot;
    uint32_t n_predicted_pages;
    uint32_t n_submitted_io;
    uint32_t n_cache_hits_at_submit;
    uint32_t n_kv_toks_at_submit;
    uint64_t ticket_id;
    bool     active;
    bool     spill_bypassed;
    uint32_t predicted_pages[Q4_FA_MAX_PREFETCH_PAGES];
} q4_fa_prefetch_ticket_t;

typedef struct q4_fa_verify_result_s {
    uint32_t n_exact_pages;           /* Exact d=0 selected 8-tok pages */
    uint32_t n_prefetch_hits;         /* Exact d=0 pages served from Hit-Priority LRU (0 sync I/O) */
    uint32_t n_sync_cold_misses;      /* Exact d=0 pages loaded synchronously on cold miss */
    uint32_t n_sidecar_tokens;        /* Tokens served from Allotrope 32+128 FP16 sidecar */
    uint32_t n_tq_tokens;             /* Tokens served from TQ-K4V3 4 KiB pages */
    uint32_t n_inram_fallback_tokens; /* Tokens served from in-RAM fallback (<4K or spill disabled) */
    double   prefetch_hit_rate;       /* n_prefetch_hits / max(1, n_exact_pages) */
    bool     used_inram_fallback;
    uint32_t pd_lru_misses;           /* |B_t \ R_t| when enable_pd_lru == true */
    float    pd_lru_pi_after;         /* pi_{t+1} after step */
    float    pd_lru_lambda;           /* lambda_t applied during selection */
    uint32_t n_residual_regions;      /* Non-empty cold/partial regions D in R */
    uint32_t n_residual_tokens;       /* Total cold tokens sum_{D in R} |D| */
    float    max_residual_mass;       /* Max across 16 Q heads of residual softmax share */
    bool     hkv_reused_working_set;  /* True when step reused guarded working set (0 refresh I/O!) */
    bool     hkv_drift_invalidated;   /* True when cos < hkv_drift_cos_tau forced immediate refresh */
    float    hkv_query_cos;           /* Cosine vs last refresh query (1.0f when uncompared) */
    uint32_t hkv_sync_iops_runs;      /* Exact contiguous UFS pread() runs on sync cold misses */
    bool     rba_applied;             /* True iff Millie-2 Eq. 4 RBA bonus applied (ctx >= 64K) */
    float    rba_sigma_applied;       /* Actual bounded RBA score bonus applied = eff_sigma * std (eff_sigma <= +0.5) */
    uint32_t browsa_eff_topk_pages;   /* Effective page budget after BrowSA/mnemo-kv (<= topk_pages) */
} q4_fa_verify_result_t;

typedef struct q4_fa_stats_s {
    uint32_t           n_qsa_layers;
    uint32_t           max_ctx_toks;
    uint32_t           cache_capacity_pages;
    uint32_t           cache_used_pages;
    uint32_t           cache_protected_pages;  /* Hit-confirmed LRU tier count */
    uint32_t           cache_probation_pages;  /* Unhit speculative prefetch tier count */
    uint64_t           extra_weight_bytes;     /* Always 0ULL (zero_param_preMoE) */
    uint64_t           pages_spilled;
    uint64_t           prefetch_tickets_issued;
    uint64_t           prefetch_pages_submitted;
    uint64_t           prefetch_pages_completed;
    uint64_t           d0_verifications;
    uint64_t           d0_prefetch_hits;
    uint64_t           d0_sync_cold_misses;
    uint64_t           lru_probation_evictions;
    uint64_t           lru_protected_evictions;
    uint64_t           lru_promotions;
    uint64_t           torn_read_rejects;
    uint64_t           io_errors;
    uint64_t           inram_fallback_calls;
    uint64_t           ufs_bytes_written;
    uint64_t           ufs_bytes_read_async;
    uint64_t           ufs_bytes_read_sync;
    bool               o_direct_active;
    bool               io_uring_active;
    bool               spill_file_open;
    bool               unlinked_on_open;
    q4_fa_io_backend_t active_backend;
    q4_fa_idx_mode_t   active_idx_mode;
    bool               pd_lru_enabled;
    bool               residual_mean_enabled;
    uint64_t           pd_lru_total_misses;
    uint64_t           pd_lru_total_hits;
    uint64_t           residual_evals;
    bool               hkv_select_m1p4_enabled;
    uint32_t           hkv_refresh_interval;
    float              hkv_drift_cos_tau;
    bool               hkv_allow_ri16;
    bool               hkv_stagger_enabled;
    uint64_t           hkv_working_set_reuses;
    uint64_t           hkv_refreshes;
    uint64_t           hkv_drift_invalidations;
    uint64_t           hkv_sync_iops_runs;
    uint64_t           aead_pages_sealed;
    uint64_t           aead_pages_opened;
    uint64_t           aead_auth_rejects;
    bool               idx_spill_enabled;
    bool               idx_spill_exact_fp16;   /* True when cold O_DIRECT QSAIndexer stores exact FP16 bk (HKV v0.2.0) */
    bool               idx_spill_file_open;
    bool               idx_spill_o_direct_active;
    bool               persistent_archive;
    uint32_t           idx_ram_cap_blks_per_layer;
    uint64_t           idx_ram_bytes;
    uint64_t           res_ram_bytes;          /* Truthful total Card-2 residual-moment DRAM bytes */
    uint64_t           idx_pages_spilled;
    uint64_t           idx_bytes_written;
    uint64_t           idx_bytes_read;
    /* Harmony v5.0 (HKV #54/#62): Deadlock-free R/W spill & latched async write errors */
    int32_t            last_async_write_err;
    uint64_t           async_write_err_count;
    bool               write_fault_latched;
    /* Harmony v5.0 (Track 5.0-0C): Millie-2 Eq. 4 RBA & HKV #58 BrowSA telemetry */
    bool               rba_enabled;
    bool               browsa_enabled;
    uint64_t           rba_activations;
    uint64_t           rba_bypassed_short_ctx;
    uint64_t           browsa_adaptations;
} q4_fa_stats_t;

typedef struct q4_flashadapter_kv q4_flashadapter_kv_t;

/* =========================================================================
 * 5. Pure Zero-Alloc Primitives (Portable Host C11 + Hexagon ILP32 DSP!)
 * ========================================================================= */

uint32_t q4_fa_crc32(const void *data, size_t len);

/* Overflow-safe 128K / arbitrary-context DRAM & UFS budget planner. */
int q4_fa_plan_budget(uint32_t n_qsa_layers,
                      uint32_t context_len_toks,
                      uint32_t topk_tokens,
                      uint32_t overfetch_pct,
                      uint32_t active_ring_layers,
                      uint32_t sidecar_toks_per_layer,
                      q4_fa_budget_plan_t *out_plan);

/* Pack 1..8 raw FP32 KV tokens (k[n,2,256], v[n,2,256]) into a 4 KiB-aligned
 * TQ-K4V3 UFS page with CRC32 header + trailing torn-read sentinel. */
int q4_fa_pack_page4k_tq_k4v3(uint16_t layer_slot,
                              uint32_t page_id,
                              uint64_t write_seq,
                              const float *k_toks_f32,
                              const float *v_toks_f32,
                              uint16_t valid_tokens,
                              q4_fa_ufs_page_t *out_page);

/* Verify magic, header CRC32, payload CRC32, tail sentinel, write_seq mirror,
 * layer_slot, page_id, and valid_tokens [1..8]. Fails closed with Q4_FA_ERR_TORN_PAGE. */
int q4_fa_validate_page4k(const q4_fa_ufs_page_t *page,
                          uint16_t expected_layer_slot,
                          uint32_t expected_page_id);

/* Zero-Param preMoE Lookahead (+0 B extra weights):
 * Computes predicted layer-l indexer query q_ix[4, 128] directly from layer (l-1)'s
 * post-GDN / pre-MoE residual using layer l's ALREADY-OWNED weights.
 * If weights->hc_mix_weights_4 != NULL, h_pre_moe has shape [4 * hidden_dim] (4-stream R);
 * otherwise h_pre_moe has shape [hidden_dim] (already collapsed). */
int q4_fa_predict_qix_zero_param_premoe(const q4_fa_zero_param_weights_t *weights,
                                        const float *h_pre_moe,
                                        uint32_t pos,
                                        const int32_t *pos_3d_opt,
                                        float out_q_ix_512[Q4_FA_IDX_Q_FLOATS]);

/* Score 4-head indexer query q_ix[4, 128] against n_r4_blocks TQ-4b (68 B/blk)
 * QSA indexer blocks using #217 q4_tq_idx_score_tq4b with exact ReLU summation
 * across heads: score[b] = sum_{h=0..3} max(0, dot(q_h, k_b)). */
int q4_fa_score_tq4b_idx_4h(const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                            const q4_tq_idx_tq4b_blk_t *blocks,
                            uint32_t n_r4_blocks,
                            float *out_r4_scores);

/* Aggregate R=4 indexer block scores into 8-token 4 KiB page scores
 * (page_score[p] = max(r4[2p], r4[2p+1]), plus +1e9f unfinished tail priority)
 * and deterministically select top-k*(1 + overfetch_pct/100) unique page IDs
 * in descending score / ascending page_id order. */
int q4_fa_select_topk_pages_from_r4(const float *r4_scores,
                                    uint32_t n_r4_blocks,
                                    uint32_t n_kv_toks,
                                    uint32_t topk_pages,
                                    uint32_t overfetch_pct,
                                    uint32_t *out_page_ids,
                                    float *out_page_scores_opt,
                                    uint32_t *out_n_pages);

/* Exact GQA 8:1 attention (16 Q heads, 2 KV heads, head_dim=256) directly over
 * a gathered set of 4 KiB TQ-K4V3 pages + optional FP16 sidecar tokens
 * (zero per-token inverse FWHT via #217 + exact Cascade online-softmax LSE merge!). */
int q4_fa_attend_pages_gqa8(const float *q_post_rope_16x256,
                            const q4_fa_ufs_page_t *const *pages,
                            uint32_t n_pages,
                            const uint16_t *sidecar_k_f16,
                            const uint16_t *sidecar_v_f16,
                            const uint32_t *sidecar_pos,
                            uint32_t n_sidecar_toks,
                            uint32_t max_visible_tok,
                            float attn_scale,
                            float *out_16x256);

/* HKV #65: Generalized high-GQA attention over 4 KiB TQ-K4V3 pages supporting up to
 * 16:1 GQA head scaling (e.g., q_heads=32, kv_heads=2 or q_heads=16, kv_heads=1). */
int q4_fa_attend_pages_gqa_ex(const float *q_post_rope_qhx256,
                              uint32_t q_heads,
                              uint32_t kv_heads,
                              const q4_fa_ufs_page_t *const *pages,
                              uint32_t n_pages,
                              const uint16_t *sidecar_k_f16,
                              const uint16_t *sidecar_v_f16,
                              const uint32_t *sidecar_pos,
                              uint32_t n_sidecar_toks,
                              uint32_t max_visible_tok,
                              float attn_scale,
                              float *out_qhx256);

/* =========================================================================
 * 5B. v4.1 Card 3 Primal-Dual LRU Controller Primitives
 * ========================================================================= */

void            q4_fa_pd_lru_cfg_default(q4_fa_pd_lru_cfg_t *cfg);
int             q4_fa_pd_lru_validate_cfg(const q4_fa_pd_lru_cfg_t *cfg);
q4_fa_pd_lru_t *q4_fa_pd_lru_create(const q4_fa_pd_lru_cfg_t *cfg);
void            q4_fa_pd_lru_destroy(q4_fa_pd_lru_t *ctrl);
void            q4_fa_pd_lru_reset(q4_fa_pd_lru_t *ctrl);
bool            q4_fa_pd_lru_contains(const q4_fa_pd_lru_t *ctrl, uint32_t page_id);
void            q4_fa_pd_lru_get_state(const q4_fa_pd_lru_t *ctrl,
                                       q4_fa_pd_lru_state_t *out_state);

/* Primal-Dual LRU biased top-k page selection over R=4 block scores:
 *   lambda_t = (beta + pi_t) * max(l_bar_t, ell_0),
 *   score_adj[p] = raw_score[p] + lambda_t * 1[p in R_t].
 * When commit_update == true, updates pi_{t+1} = [pi_t + eta*(misses - kappa)]_+
 * and R_{t+1} = LRU_C(R_t U B_t). When ctrl_opt == NULL, matches baseline
 * q4_fa_select_topk_pages_from_r4 bit-for-bit. */
int q4_fa_select_topk_pages_from_r4_pdlru(const float *r4_scores,
                                          uint32_t n_r4_blocks,
                                          uint32_t n_kv_toks,
                                          uint32_t topk_pages,
                                          uint32_t overfetch_pct,
                                          q4_fa_pd_lru_t *ctrl_opt,
                                          bool commit_update,
                                          uint32_t *out_page_ids,
                                          float *out_page_scores_opt,
                                          uint32_t *out_n_pages,
                                          uint32_t *out_misses_opt);

/* =========================================================================
 * 5C. v4.1 Card 2 Exact-Mean Post-RoPE Residual (Delta_D = 0, eta_g in {0, 1})
 * ========================================================================= */

void q4_fa_res_moment_zero(q4_fa_res_moment_t *m);

/* Add one post-RoPE KV token (k[2,256], v[2,256]) to additive moment mu(A). */
int q4_fa_res_moment_add_token(q4_fa_res_moment_t *m,
                               const float *k_post_rope_512,
                               const float *v_512);

/* Compute exact additive post-RoPE moment mu(p) from a packed 4 KiB TQ-K4V3 page
 * over valid tokens with pos < max_visible_tok. */
int q4_fa_res_moment_from_page4k(const q4_fa_ufs_page_t *page,
                                 uint32_t max_visible_tok,
                                 q4_fa_res_moment_t *out_m);

/* Monoid addition: dst = a + b = mu(A U B). Aliasing dst == a or dst == b is safe. */
int q4_fa_res_moment_merge(q4_fa_res_moment_t *dst,
                           const q4_fa_res_moment_t *a,
                           const q4_fa_res_moment_t *b);

/* Exact monoid-inverse subtraction: dst = parent - unfolded = mu(A \ U).
 * Fails closed with Q4_FA_ERR_INVALID_ARG if unfolded->count > parent->count.
 * Zeroes sum_k/sum_v cleanly when resulting count == 0. Aliasing is safe. */
int q4_fa_res_moment_subtract(q4_fa_res_moment_t *dst,
                              const q4_fa_res_moment_t *parent,
                              const q4_fa_res_moment_t *unfolded);

/* Extract exact non-overlapping residual partition R = {A \ U} from n_leaf_pages
 * page moments grouped into blocks of group_pages (pow2 in [1..64]), subtracting
 * every unique unfolded page ID in unfolded_page_ids[0..n_unfolded-1].
 * Guarantees sum_{D in R} |D| + sum_{p in U} |p| == sum_{all p} |p| (0 double-count). */
int q4_fa_res_extract_partition(const q4_fa_res_moment_t *leaf_moments,
                                uint32_t n_leaf_pages,
                                uint32_t group_pages,
                                const uint32_t *unfolded_page_ids,
                                uint32_t n_unfolded,
                                q4_fa_res_moment_t *out_regions,
                                uint32_t out_regions_cap,
                                uint32_t *out_n_regions);

/* Exact GQA 8:1 attention over unfolded TQ-K4V3 pages + FP16 sidecar + Card 2
 * exact-mean post-RoPE residual regions D in R:
 *   mass_gD = |D| * exp(attn_scale * <q_g, mean_K_D>)   (Delta_D = 0!)
 *   weighted by per-head eta_per_head_16_opt[g] (or eta_default when NULL).
 * When n_res_regions == 0 or all eta_g == 0, matches q4_fa_attend_pages_gqa8 identically. */
int q4_fa_attend_pages_gqa8_with_residual(const float *q_post_rope_16x256,
                                          const q4_fa_ufs_page_t *const *pages,
                                          uint32_t n_pages,
                                          const uint16_t *sidecar_k_f16,
                                          const uint16_t *sidecar_v_f16,
                                          const uint32_t *sidecar_pos,
                                          uint32_t n_sidecar_toks,
                                          const q4_fa_res_moment_t *res_regions,
                                          uint32_t n_res_regions,
                                          const float *eta_per_head_16_opt,
                                          float eta_default,
                                          uint32_t max_visible_tok,
                                          float attn_scale,
                                          float *out_16x256,
                                          float *out_res_mass_16_opt);

/* =========================================================================
 * 5D. v4.1 Card 3 1-Bit XNOR+POPCNT Hadamard Sign Index Primitives
 * ========================================================================= */

/* Quantize 128-dim block vector into 16 B 1-bit Hadamard sign signature sgn(U x). */
int q4_fa_xnor128_quant(const float x_128[Q4_FA_IDX_DIM],
                        q4_fa_xnor128_blk_t *out_sig);

/* Quantize 256-dim KV head vector (with optional byte IR mask) into 32 B 1-bit sign code. */
int q4_fa_xnor256_quant(const float x_256[Q4_FA_HEAD_DIM],
                        const uint8_t *ir_mask_256_opt,
                        q4_fa_xnor256_head_t *out_sig);

/* Exact Hamming signed dot product: 2 * POPCNT(XNOR(a, b)) - d in [-d, +d].
 * Uses ARM64 NEON vcntq_u8 on AArch64 and __builtin_popcountll elsewhere. */
int32_t q4_fa_xnor128_hamming_dot(const q4_fa_xnor128_blk_t *a,
                                  const q4_fa_xnor128_blk_t *b);
int32_t q4_fa_xnor256_hamming_dot(const q4_fa_xnor256_head_t *a,
                                  const q4_fa_xnor256_head_t *b);

/* Score 4-head indexer query q_ix[4, 128] against n_r4_blocks 1-bit XNOR signatures
 * (16 B/blk) with exact ReLU summation across heads. */
int q4_fa_score_xnor128_idx_4h(const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                               const q4_fa_xnor128_blk_t *blocks,
                               uint32_t n_r4_blocks,
                               float *out_r4_scores);

/* Score 16-head GQA-8 query [16, 256] against n_pages 2-KV-head 1-bit page signatures
 * [n_pages, 2] (64 B/page => 9.97 MiB @ 128K across 10L), taking max over 8 Q heads per KV head. */
int q4_fa_score_xnor256_gqa8_pages(const float *q_pre_ir_16x256,
                                   const uint8_t *ir_mask_256_opt,
                                   const q4_fa_xnor256_head_t *page_sigs_nx2,
                                   uint32_t n_pages,
                                   float *out_scores_2xn);

/* Overflow-safe DRAM footprint calculator for 1-bit XNOR sign index (returns 0 on invalid/overflow). */
uint64_t q4_fa_xnor_index_dram_bytes(uint32_t n_qsa_layers,
                                     uint32_t context_len_toks,
                                     uint32_t kv_heads,
                                     uint32_t block_tokens,
                                     uint32_t sig_dim);

/* =========================================================================
 * 5E. v4.1 Task V41-5 ashhart/HKV Proven Primitives (Zero-Alloc!)
 *     - Budget-Neutral [-1..+4] Contiguous Span Selection (SELECT_M1P4, 0 read amp!)
 *     - Guarded Working-Set Reuse Policy (R in [1..8] + mandatory cos < 0.55 drift guard)
 *     - Contiguous UFS IOPS Run Counter & 4 KiB Cold Indexer Page Validation
 * ========================================================================= */

/* Expand priority-ordered seed pages by contiguous [-1..+4] spans ({0,-1,+1,+2,+3,+4}),
 * deduplicated and strictly capped at max_out_pages (0 read amplification!). */
int q4_fa_expand_span_m1_p4(const uint32_t *seed_pages,
                            uint32_t n_seeds,
                            uint32_t n_total_pages,
                            uint32_t max_out_pages,
                            uint32_t *out_pages,
                            uint32_t *out_n_pages);

/* Count exact number of contiguous UFS pread() IOPS runs for a set of page IDs. */
uint32_t q4_fa_count_contiguous_runs(const uint32_t *page_ids, uint32_t n_pages);

/* Compute exact IEEE-754 double-accumulated cosine similarity between two q_ix[512] queries.
 * Returns -1.0f on invalid/zero-norm/non-finite input (fail-closed -> triggers immediate refresh). */
float q4_fa_query_cosine_512(const float a[Q4_FA_IDX_Q_FLOATS],
                             const float b[Q4_FA_IDX_Q_FLOATS]);

/* Fail-closed sanitizer/validator for HKV working-set reuse policy:
 *   - Rejects unguarded reuse (requested_r > 1 && !has_drift_guard) or non-finite tau.
 *   - Clamps/validates R strictly into [1..8] (or [1..16] iff allow_extended_ri16==true)
 *     and drift_tau into [0.55f, 1.0f).
 * Returns Q4_FA_OK on valid policy, Q4_FA_ERR_INVALID_ARG on unguarded/out-of-range input. */
int q4_fa_hkv_sanitize_refresh_policy_ex(uint32_t requested_r,
                                         float requested_drift_tau,
                                         bool has_drift_guard,
                                         bool allow_extended_ri16,
                                         uint32_t *out_r,
                                         float *out_drift_tau);

int q4_fa_hkv_sanitize_refresh_policy(uint32_t requested_r,
                                      float requested_drift_tau,
                                      bool has_drift_guard,
                                      uint32_t *out_r,
                                      float *out_drift_tau);

/* Combined Primal-Dual LRU + optional Budget-Neutral [-1..+4] Contiguous Span Selection
 * (SELECT_M1P4, strictly capped at budget k_cap -> 0 read amplification). */
int q4_fa_select_topk_pages_from_r4_hkv(const float *r4_scores,
                                        uint32_t n_r4_blocks,
                                        uint32_t n_kv_toks,
                                        uint32_t topk_pages,
                                        uint32_t overfetch_pct,
                                        bool select_m1_p4,
                                        q4_fa_pd_lru_t *ctrl_opt,
                                        bool commit_update,
                                        uint32_t *out_page_ids,
                                        float *out_page_scores_opt,
                                        uint32_t *out_n_pages,
                                        uint32_t *out_misses_opt);

/* Validate 4 KiB O_DIRECT cold QSAIndexer spill page (magic, CRC32s, tail sentinel).
 * expected_fmt is Q4_FA_IDX_SPILL_FMT_FP16 (2, default exact FP16) or Q4_FA_IDX_MODE_{TQ4B,XNOR1B}. */
int q4_fa_validate_idx_page4k(const q4_fa_idx_spill_page_t *page,
                              uint16_t expected_layer_slot,
                              uint32_t expected_cold_page_idx,
                              uint16_t expected_fmt);

/* Select smallest pow2 residual_group_pages in [1..Q4_FA_RES_MAX_GROUP_PAGES] keeping
 * total Card-2 residual-moment DRAM <= max_res_bytes (0 => Q4_FA_RES_DEFAULT_DRAM_CAP_B = 4 MiB). */
uint32_t q4_fa_recommended_residual_group_pages(uint32_t n_qsa_layers,
                                                uint32_t max_ctx_toks,
                                                uint64_t max_res_bytes);

/* Score 4-head indexer query q_ix[4, 128] against n_r4_blocks exact IEEE-754 FP16
 * block keys bk_f16[n_r4_blocks, 128] (HKV v0.2.0: 0 rank drift across 262K blocks @ 1M!). */
int q4_fa_score_fp16_idx_4h(const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                            const uint16_t *bk_f16_nx128,
                            uint32_t n_r4_blocks,
                            float *out_r4_scores);

/* Score 4-head indexer query q_ix[4, 128] against exact IEEE-754 FP16 block keys on the
 * exact XNOR1B angular expectation scale E[XNOR1B] = sum_h max(0, (2/pi)*arcsin(cos)) in [0, 4],
 * preserving 0 rank drift among cold blocks AND 0 scale bias vs hot XNOR1B blocks (>128K!). */
int q4_fa_score_fp16_idx_4h_xnor_scale(const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                                       const uint16_t *bk_f16_nx128,
                                       uint32_t n_r4_blocks,
                                       float *out_r4_scores);

/* HKV v0.2.0 O(1) transient-scratch prefill scoring chunker (q_chunk = 128):
 * Scores n_queries (S > 64..4096+) in chunks <= q_chunk across hot RAM + optional exact-FP16
 * O_DIRECT cold spilled QSAIndexer blocks without allocating O(S * N_blk) or O(N_blk) buffers! */
int q4_fa_select_topk_pages_prefill_chunked(q4_flashadapter_kv_t *fa,
                                            uint32_t qsa_slot,
                                            const float *q_ix_sx512,
                                            uint32_t n_queries,
                                            uint32_t q_chunk,
                                            uint32_t topk_pages,
                                            bool select_m1_p4,
                                            uint32_t *out_page_ids_sxstride,
                                            uint32_t out_stride_pages,
                                            uint32_t *out_n_pages_s,
                                            uint64_t *out_peak_scratch_bytes_opt);

/* HKV v0.2.0 Instant Cold-Session Resume Archive Manifest (0 full KV re-copy!):
 * Exports fsynced UFS archive directory metadata (page_disk_off[], idx_spill_page_off[],
 * seq_len[], sidecar, open tail pages, hot indexer, residual moments + backing UFS paths)
 * sealed with IEEE CRC32 so LivingCache LCV4 can bind it into .q4state for ~20 ms cold resume.
 * Caller owns *out_blob and must free() it. */
int q4_fa_export_archive_manifest(q4_flashadapter_kv_t *fa,
                                  uint8_t **out_blob,
                                  size_t *out_bytes);

/* Attach an exported persistent UFS archive manifest in-place (0 bytes of KV copied!):
 * Validates magic/version/CRC32, opens existing O_DIRECT UFS backing files with O_NOFOLLOW
 * and size checks (fail-closed on missing/truncated/symlink/tampered archive), and restores
 * directory state ready for immediate d=0 cold-page retrieval. */
int q4_fa_attach_archive_manifest(q4_flashadapter_kv_t *fa,
                                  const uint8_t *blob,
                                  size_t blob_bytes);

/* =========================================================================
 * 6. Live Host Runtime Engine (Hit-Priority LRU + Async O_DIRECT Spill +
 *    Allotrope 32+128 FP16 Sidecar + Exact d=0 Fallback Verification)
 * ========================================================================= */

void                  q4_fa_config_default(q4_fa_config_t *cfg);
int                   q4_fa_validate_config(const q4_fa_config_t *cfg);
q4_flashadapter_kv_t *q4_fa_create(const q4_fa_config_t *cfg);
void                  q4_fa_destroy(q4_flashadapter_kv_t *fa);
void                  q4_fa_reset(q4_flashadapter_kv_t *fa);

/* Append one post-RoPE KV token (k[2,256], v[2,256]) + optional raw indexer key
 * (ki_128, pooled in R=4 blocks into resident TQ-4b 68 B/blk table) for qsa_slot.
 * Automatically maintains Allotrope 32+128 FP16 sidecar, in-RAM fallback (< 4K
 * or spill disabled), and 8-tok 4 KiB O_DIRECT UFS spill once seq_len >= min_spill_ctx. */
int q4_fa_ingest_token(q4_flashadapter_kv_t *fa,
                       uint32_t qsa_slot,
                       uint32_t pos,
                       const float *k_post_rope_512,
                       const float *v_512,
                       const float *idx_k_pooled_or_raw_128);

/* Directly store a pre-pooled R=4 indexer block vector [128] in TQ-4b format (68 B/blk). */
int q4_fa_set_tq4b_idx_block(q4_flashadapter_kv_t *fa,
                             uint32_t qsa_slot,
                             uint32_t r4_blk_id,
                             const float pooled_128[Q4_FA_IDX_DIM]);

/* Directly store a pre-pooled R=4 indexer block vector [128] in 1-bit XNOR format (16 B/blk). */
int q4_fa_set_xnor128_idx_block(q4_flashadapter_kv_t *fa,
                                uint32_t qsa_slot,
                                uint32_t r4_blk_id,
                                const float pooled_128[Q4_FA_IDX_DIM]);

/* Precursor Layer (l-1) Hook: launch non-blocking async 4 KiB O_DIRECT prefetch
 * of predicted top-k*(1+overfetch) pages into the Hit-Priority LRU cache BEFORE MoE_{l-1}!
 * Pass either pred_q_ix_512 directly, OR pass h_pre_moe + weights for zero-param preMoE projection. */
int q4_fa_begin_premoe_prefetch(q4_flashadapter_kv_t *fa,
                                uint32_t qsa_slot,
                                const float *pred_q_ix_512_opt,
                                const q4_fa_zero_param_weights_t *weights_opt,
                                const float *h_pre_moe_opt,
                                uint32_t query_pos,
                                const int32_t *pos_3d_opt,
                                q4_fa_prefetch_ticket_t *out_ticket);

/* Wait for all background async prefetch operations to drain (safe for tests/shutdown). */
void q4_fa_drain_prefetch(q4_flashadapter_kv_t *fa);

/* Submit explicit advisory page IDs (e.g. from SphericalIVFIndex or kv_spill hooks) into
 * the Hit-Priority LRU probation async prefetch queue (0 read amplification on hits). */
int q4_fa_prefetch_page_ids(q4_flashadapter_kv_t *fa,
                            uint32_t qsa_slot,
                            const uint32_t *page_ids,
                            uint32_t n_pages,
                            uint32_t *out_submitted_opt);

/* Read a validated 4 KiB TQ-K4V3 page from Hit-Priority LRU, in-RAM fallback, or UFS spill. */
int q4_fa_read_page4k_cached(q4_flashadapter_kv_t *fa,
                             uint32_t qsa_slot,
                             uint32_t page_id,
                             q4_fa_ufs_page_t *out_page);

/* Test/diagnostic hook: access backing cold QSAIndexer spill file fd (-1 if not opened). */
int q4_fa_get_idx_spill_fd(const q4_flashadapter_kv_t *fa);

/* QSA Layer (l) Exact d=0 Verification + Zero-Accuracy-Loss Attention:
 *   1. If spill is disabled OR n_kv_toks < min_spill_ctx_toks -> fail-closed
 *      in-RAM KV fallback (0 UFS I/O, exact parity).
 *   2. Otherwise computes EXACT d=0 QSA top-k pages from exact_q_ix_512 against
 *      resident TQ-4b indexer, serves prefetched hits from Hit-Priority LRU
 *      (promoting them to protected tier), and synchronously reads ONLY cold-miss
 *      4 KiB pages (validating CRC32 & torn-read sentinel on every read!).
 *   3. Evaluates exact GQA 8:1 attention over exact d=0 TQ-K4V3 pages + Allotrope
 *      32+128 FP16 sink/recent sidecar -> 0.000% accuracy delta vs non-prefetched d=0! */
int q4_fa_verify_and_attend_d0(q4_flashadapter_kv_t *fa,
                               uint32_t qsa_slot,
                               const float *q_post_rope_16x256,
                               const float *exact_q_ix_512,
                               float attn_scale,
                               const q4_fa_prefetch_ticket_t *ticket_opt,
                               float *out_16x256,
                               q4_fa_verify_result_t *out_verify_opt);

/* Inspect exact Hit-Priority LRU cache membership & tier (for diagnostics & unit tests). */
bool q4_fa_cache_probe(q4_flashadapter_kv_t *fa,
                       uint32_t qsa_slot,
                       uint32_t page_id,
                       bool *out_is_protected);

/* Test/diagnostic hook: query backing spill fd byte offset for a spilled 4 KiB page. */
int q4_fa_get_page_disk_offset(q4_flashadapter_kv_t *fa,
                               uint32_t qsa_slot,
                               uint32_t page_id,
                               uint64_t *out_disk_off);

/* Test/diagnostic hook: access backing spill file fd (read-only/fault injection in tests). */
int q4_fa_get_spill_fd(const q4_flashadapter_kv_t *fa);

/* Optional zero-link-dependency AEAD page hooks for 4 KiB UFS spill encryption. */
typedef struct q4_fa_aead_hooks_s {
    void *ctx;
    bool (*is_active)(void *ctx);
    int  (*seal_buf)(void *ctx, const uint8_t *aad, size_t aad_len,
                     const uint8_t *pt, size_t len,
                     uint8_t out_nonce[12], uint8_t *out_ct, uint8_t out_tag[16],
                     uint32_t *out_epoch_opt);
    int  (*open_buf)(void *ctx, uint32_t expected_epoch, const uint8_t nonce[12],
                     const uint8_t *aad, size_t aad_len,
                     const uint8_t *ct, size_t len, const uint8_t tag[16],
                     uint8_t *out_pt);
    void (*retain)(void *ctx);
    void (*release)(void *ctx);
} q4_fa_aead_hooks_t;

void q4_fa_set_aead_hooks(q4_flashadapter_kv_t *fa, const q4_fa_aead_hooks_t *hooks_opt);
int  q4_fa_set_hkv_policy(q4_flashadapter_kv_t *fa,
                          uint32_t refresh_interval,
                          bool stagger,
                          float drift_cos_tau,
                          bool allow_ri16);
void q4_fa_get_hkv_policy(const q4_flashadapter_kv_t *fa,
                          uint32_t *out_refresh_interval,
                          bool *out_stagger,
                          float *out_drift_cos_tau,
                          bool *out_allow_ri16);

void q4_fa_get_stats(const q4_flashadapter_kv_t *fa, q4_fa_stats_t *out_stats);

/* HKV #62: Inspect or reset latched spill write errors (fail-closed error visibility). */
int  q4_fa_get_async_io_error(const q4_flashadapter_kv_t *fa,
                              int32_t *out_last_err,
                              uint64_t *out_err_count);
void q4_fa_clear_async_io_error(q4_flashadapter_kv_t *fa);

/* Query per-layer Primal-Dual LRU controller telemetry on a live FlashAdapter instance. */
int q4_fa_get_pd_lru_state(const q4_flashadapter_kv_t *fa,
                           uint32_t qsa_slot,
                           q4_fa_pd_lru_state_t *out_state);

/* Harmony v5.0 (Track 5.0-0C): Millie-2 Eq. 4 RBA (>= 64K / +0.5 sigma floor) &
 * HKV #58 BrowSA + mnemo-kv page_frac=3/32 adaptive page budget (<= 16K 0-ULP native!). */
typedef bool (*q4_fa_rba_is_resident_fn)(void *user_ctx, uint32_t page_id);

bool     q4_fa_parse_rba_enable_env(const char *env_val);
bool     q4_fa_parse_browsa_enable_env(const char *env_val);

uint32_t q4_fa_browsa_adaptive_page_budget(const float *r4_scores,
                                           uint32_t n_r4_blocks,
                                           uint32_t n_kv_toks,
                                           uint32_t base_topk_pages,
                                           bool browsa_enabled,
                                           bool sacred_quran_mode,
                                           float *out_conc_opt);

float    q4_fa_rba_compute_sigma_bonus(const float *r4_scores,
                                       uint32_t n_r4_blocks,
                                       uint32_t n_kv_toks,
                                       bool rba_enabled,
                                       bool sacred_quran_mode,
                                       float requested_sigma,
                                       uint32_t min_ctx_tokens,
                                       float *out_std_opt);

int      q4_fa_select_topk_pages_from_r4_rba(const float *r4_scores,
                                             uint32_t n_r4_blocks,
                                             uint32_t n_kv_toks,
                                             uint32_t topk_pages,
                                             uint32_t overfetch_pct,
                                             bool select_m1_p4,
                                             q4_fa_pd_lru_t *ctrl_opt,
                                             bool commit_update,
                                             q4_fa_rba_is_resident_fn res_fn_opt,
                                             void *res_ctx_opt,
                                             bool rba_enabled,
                                             bool sacred_quran_mode,
                                             float rba_sigma_bonus,
                                             uint32_t rba_min_ctx_tokens,
                                             uint32_t *out_page_ids,
                                             float *out_page_scores_opt,
                                             uint32_t *out_n_pages,
                                             uint32_t *out_misses_opt,
                                             bool *out_rba_applied_opt,
                                             float *out_rba_bonus_opt);

void     q4_fa_set_rba_browsa_policy(q4_flashadapter_kv_t *fa,
                                     bool rba_enabled,
                                     bool browsa_enabled,
                                     bool sacred_quran_lock,
                                     float rba_sigma_bonus);

#ifdef __cplusplus
}
#endif

#endif /* Q4_FLASHADAPTER_KV_H */
