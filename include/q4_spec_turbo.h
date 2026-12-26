/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_spec_turbo.h - Harmony Zero-Loss Multi-Source Hybrid Speculative Decoding
 *                   & In-Memory Radix Prefix Tree Engine
 *
 * Clean-room, zero-middleware, zero-decode-allocation ISO C11 subsystem:
 *   1. O(1) Prompt & Multi-Turn Session Suffix Automaton (`PLD+` / `REST`
 *      bilingual token n-gram drafter, n = 2..16):
 *        - Pre-allocated bounded ring buffer + 2-way rolling-hash multi-length
 *          index (n = 2..16) + reverse 2-gram collision chain strictly capped
 *          under 2 MiB (~1.31 MiB default, 0 dynamic reallocs during decode).
 *        - Indexes active prompt, RAG chunks, Office (.docx/.xlsx/.pptx)
 *          document contents, multi-turn session history, and live tokens.
 *        - Script-agnostic int32_t BPE token IDs: works identically across
 *          Arabic UTF-8 subwords, English, Code, and JSON (< 50 us draft).
 *   2. Deterministic Zero-Entropy Grammar / JSON / Tool-Call Auto-Drafter:
 *        - Tracks active <tool_call> (248058) / </tool_call> (248059), JSON
 *          tool-call structure ({"name": "...", "arguments": {...}}), generic
 *          JSON object/array nesting, and Qwen4 native XML tool-call format.
 *        - Supports Harmony's 34 canonical registered tool schemas plus custom
 *          schemas, emitting forced/near-deterministic structural continuations
 *          or multi-branch prefix trees at 0 neural drafter FLOPs.
 *   3. Adaptive-Depth Confidence-Gated Hybrid Cascade + Exact Verification:
 *        - Unified cascade: Grammar -> Suffix Automaton (PLD+/REST) ->
 *          Dynamic-Depth Astra-Tree DFlash2 (K_dyn in [1..16]).
 *        - Dynamic K_dyn adapts smoothly to live acceptance EWMA, draft
 *          Shannon entropy, and 8 GB UFS expert spill pressure.
 *        - Mathematically provable 0.000% loss verification:
 *            * Exact greedy verification (linear + general ancestor-closed tree)
 *            * Exact Leviathan/Chen stochastic rejection sampling p(x)/q(x)
 *              with FP64-accumulated residual norm(max(0, p - q)), supporting
 *              both full draft distributions q(x) and deterministic point-mass
 *              proposals (Grammar/PLD/REST linear & multi-branch trees).
 *   4. In-Memory Radix Prefix Tree (SGLang-style Exact Multi-Branch Matcher):
 *        - Compressed Patricia trie over int32_t token IDs mapping arbitrary
 *          system prompt + tool schema + multi-turn conversation prefixes to
 *          exact physical KV slot chains and GDN state checkpoint anchors in
 *          O(prefix_len) with 0 false hits, zero-tombstone edge hashing,
 *          reference pinning, and leaf-first LRU eviction.
 */
#ifndef Q4_SPEC_TURBO_H
#define Q4_SPEC_TURBO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Global Constants & Hard Memory / Geometry Bounds
 * ========================================================================= */

#define Q4_SPEC_TURBO_MIN_NGRAM            2u
#define Q4_SPEC_TURBO_MAX_NGRAM            16u
#define Q4_SPEC_TURBO_MAX_DRAFT            32u    /* Max drafted continuation tokens (PLD/Grammar) */
#define Q4_SPEC_TURBO_K_DYN_MIN            1u     /* Dynamic neural depth lower bound */
#define Q4_SPEC_TURBO_K_DYN_MAX            16u    /* Dynamic neural depth upper bound */
#define Q4_SPEC_TURBO_PLD_MAX_BYTES        (2u * 1024u * 1024u) /* Hard < 2 MiB ceiling */
#define Q4_SPEC_TURBO_PLD_DEFAULT_RING_CAP 65536u /* 64K-token ring -> ~1.31 MiB total */
#define Q4_SPEC_TURBO_PLD_DEFAULT_MIN_N    3u
#define Q4_SPEC_TURBO_PLD_DEFAULT_MAX_K    16u

/* Canonical Qwen4 special tool tokens (aligned with include/q4_format.h) */
#define Q4_SPEC_TURBO_TOK_TOOL_OPEN        248058
#define Q4_SPEC_TURBO_TOK_TOOL_CLOSE       248059

/* Grammar / Tool-Call Auto-Drafter limits */
#define Q4_SPEC_TURBO_MAX_SCHEMAS          64u
#define Q4_SPEC_TURBO_HARMONY_NUM_SCHEMAS  34u
#define Q4_SPEC_TURBO_MAX_PARAMS           12u
#define Q4_SPEC_TURBO_MAX_NAME_LEN         64u
#define Q4_SPEC_TURBO_MAX_PHRASE_TOKS      24u
#define Q4_SPEC_TURBO_MAX_JSON_DEPTH       32u

/* Radix Prefix Tree defaults */
#define Q4_SPEC_TURBO_RADIX_BLOCK_TOKS     64u
#define Q4_SPEC_TURBO_RADIX_DEF_MAX_NODES  4096u
#define Q4_SPEC_TURBO_RADIX_DEF_MAX_TOKS   131072u
#define Q4_SPEC_TURBO_RADIX_MAX_TOKS       (4u * 1024u * 1024u) /* 4M token hard upper bound */

/* Status codes */
#define Q4_SPEC_TURBO_OK                   0
#define Q4_SPEC_TURBO_ERR_INVALID_ARG      (-1)
#define Q4_SPEC_TURBO_ERR_NOMEM            (-2)
#define Q4_SPEC_TURBO_ERR_FULL             (-3)
#define Q4_SPEC_TURBO_ERR_NOT_FOUND        (-4)
#define Q4_SPEC_TURBO_ERR_PINNED           (-5)

/* =========================================================================
 * 2. Enumerations & Shared PRNG / Tokenizer Callback Types
 * ========================================================================= */

typedef enum q4_spec_turbo_src_tag {
    Q4_SPEC_TURBO_SRC_GEN     = 0, /* Live generated assistant tokens */
    Q4_SPEC_TURBO_SRC_PROMPT  = 1, /* Active prompt / user query tokens */
    Q4_SPEC_TURBO_SRC_RAG     = 2, /* Retrieved RAG / document chunks */
    Q4_SPEC_TURBO_SRC_OFFICE  = 3, /* Office (.docx/.xlsx/.pptx) contents */
    Q4_SPEC_TURBO_SRC_SESSION = 4  /* Multi-turn prior session history */
} q4_spec_turbo_src_tag_t;

typedef enum q4_spec_turbo_cascade_stage {
    Q4_SPEC_TURBO_CASCADE_NONE          = 0,
    Q4_SPEC_TURBO_CASCADE_GRAMMAR       = 1, /* 0 neural FLOPs: JSON/Tool grammar auto-draft */
    Q4_SPEC_TURBO_CASCADE_PLD           = 2, /* 0 neural FLOPs: O(1) suffix / n-gram automaton */
    Q4_SPEC_TURBO_CASCADE_DFLASH2_ASTRA = 3, /* Neural dynamic-depth Astra-Tree DFlash2 */
    Q4_SPEC_TURBO_CASCADE_HYBRID        = 4  /* Fused Grammar + PLD continuation chain */
} q4_spec_turbo_cascade_stage_t;

typedef enum q4_spec_turbo_gram_mode {
    Q4_SPEC_TURBO_GRAM_OFF       = 0,
    Q4_SPEC_TURBO_GRAM_JSON_TOOL = 1, /* <tool_call>{"name": "...", "arguments": {...}}</tool_call> */
    Q4_SPEC_TURBO_GRAM_QWEN4_XML = 2, /* <tool_call>\n<function=NAME>\n<parameter=KEY>\n... */
    Q4_SPEC_TURBO_GRAM_JSON_OBJ  = 3  /* Generic RFC 8259 JSON object/array structural drafter */
} q4_spec_turbo_gram_mode_t;

typedef enum q4_spec_turbo_param_type {
    Q4_SPEC_TURBO_PTYPE_STRING = 0,
    Q4_SPEC_TURBO_PTYPE_NUMBER = 1,
    Q4_SPEC_TURBO_PTYPE_BOOL   = 2,
    Q4_SPEC_TURBO_PTYPE_OBJECT = 3,
    Q4_SPEC_TURBO_PTYPE_ARRAY  = 4
} q4_spec_turbo_param_type_t;

typedef enum q4_spec_turbo_verify_mode {
    Q4_SPEC_TURBO_VERIFY_GREEDY     = 0, /* Exact argmax verification (T == 0) */
    Q4_SPEC_TURBO_VERIFY_STOCHASTIC = 1  /* Exact Leviathan/Chen rejection sampling (T > 0) */
} q4_spec_turbo_verify_mode_t;

/* Self-contained deterministic xoshiro256** PRNG for exact stochastic verification */
typedef struct q4_spec_turbo_rng {
    uint64_t s[4];
} q4_spec_turbo_rng_t;

void     q4_spec_turbo_rng_seed(q4_spec_turbo_rng_t *rng, uint64_t seed);
uint64_t q4_spec_turbo_rng_next_u64(q4_spec_turbo_rng_t *rng);
double   q4_spec_turbo_rng_next_f64(q4_spec_turbo_rng_t *rng); /* 53-bit uniform in [0, 1) */

/* Optional tokenizer encode/decode hooks for Grammar / Tool-Call Auto-Drafter.
 * Return number of tokens written (or <= 0 on failure / unknown). */
typedef int (*q4_spec_turbo_encode_fn)(void *user,
                                       const char *utf8,
                                       size_t utf8_len,
                                       int32_t *out_tokens,
                                       uint32_t max_tokens);

typedef size_t (*q4_spec_turbo_decode_fn)(void *user,
                                          int32_t token_id,
                                          char *out_buf,
                                          size_t out_cap);

/* Optional neural drafter callback (Stage 3 fallback: DFlash2 / Astra-Tree).
 * Fills top-`top_c` candidate IDs and probabilities for `n_slots` parallel draft
 * slots, plus optional draft entropy in nats (`*out_entropy_nats`).
 * Returns 0 on success, non-zero if unavailable. */
typedef int (*q4_spec_turbo_neural_draft_fn)(void *user,
                                             int32_t anchor_tok,
                                             uint32_t k_budget,
                                             int32_t *out_cand_ids,
                                             float *out_cand_probs,
                                             uint32_t max_slots,
                                             uint32_t top_c,
                                             uint32_t *out_n_slots,
                                             float *out_entropy_nats);

/* =========================================================================
 * 3. Subsystem 1: Bounded < 2 MiB O(1) Suffix / N-Gram Automaton (PLD+ / REST)
 * ========================================================================= */

typedef struct q4_spec_turbo_pld_cfg {
    uint32_t ring_cap;         /* Power of 2 in [1024..65536]; default 65536 (~1.31 MiB) */
    uint32_t min_match_len;    /* Minimum n-gram suffix match [2..16]; default 3 */
    uint32_t max_match_len;    /* Maximum rolling-hash n-gram [2..16]; default 16 */
    uint32_t max_draft_k;      /* Max drafted continuation tokens [1..32]; default 16 */
    bool     prefer_corpus;    /* Tie-break equal match length toward PROMPT/RAG/OFFICE */
    bool     enable_rest_tree; /* Enable multi-branch REST tree on diverging tied matches */
    bool     respect_doc_id;   /* Stop continuation at unrelated RAG/Office doc boundary */
} q4_spec_turbo_pld_cfg_t;

typedef struct q4_spec_turbo_pld_match {
    uint32_t               n_draft;                          /* Drafted tokens [0..32] */
    uint32_t               match_len;                        /* Exact suffix match length */
    uint32_t               n_branches;                       /* 1 for linear, >1 for REST tree */
    q4_spec_turbo_src_tag_t matched_src;                     /* Origin source of winning match */
    bool                   diverged;                         /* True if tied matches diverged */
    uint32_t               agree_len;                        /* Common prefix before divergence */
    int32_t                tokens[Q4_SPEC_TURBO_MAX_DRAFT];
    int8_t                 parent[Q4_SPEC_TURBO_MAX_DRAFT];  /* -1 = anchor, else 0..i-1 */
    uint8_t                depth[Q4_SPEC_TURBO_MAX_DRAFT];   /* 1-based depth from anchor */
    float                  confidence[Q4_SPEC_TURBO_MAX_DRAFT];
} q4_spec_turbo_pld_match_t;

typedef struct q4_spec_turbo_pld q4_spec_turbo_pld_t;

void                  q4_spec_turbo_pld_cfg_default(q4_spec_turbo_pld_cfg_t *cfg);
q4_spec_turbo_pld_t  *q4_spec_turbo_pld_create(const q4_spec_turbo_pld_cfg_t *cfg);
void                  q4_spec_turbo_pld_destroy(q4_spec_turbo_pld_t *pld);
void                  q4_spec_turbo_pld_reset(q4_spec_turbo_pld_t *pld);

/* Exact heap bytes owned by the PLD/SAM automaton (guaranteed <= 2 MiB!). */
size_t                q4_spec_turbo_pld_mem_bytes(const q4_spec_turbo_pld_t *pld);
uint64_t              q4_spec_turbo_pld_total_pushed(const q4_spec_turbo_pld_t *pld);
uint32_t              q4_spec_turbo_pld_ring_cap(const q4_spec_turbo_pld_t *pld);

/* Zero-alloc O(1) per-token ingestion for prompt, RAG, Office, session, or live gen.
 * doc_id == 0 is the active conversation stream; distinct RAG/Office chunks use doc_id >= 1. */
int                   q4_spec_turbo_pld_ingest(q4_spec_turbo_pld_t *pld,
                                               const int32_t *tokens,
                                               size_t n_tokens,
                                               q4_spec_turbo_src_tag_t src_tag,
                                               uint16_t doc_id);

int                   q4_spec_turbo_pld_push_one(q4_spec_turbo_pld_t *pld,
                                                 int32_t token,
                                                 q4_spec_turbo_src_tag_t src_tag,
                                                 uint16_t doc_id);

/* Query O(1) multi-length rolling-hash index (n = max_match_len..min_match_len)
 * against `query_tail[0..query_len-1]` (usually the trailing 16 tokens of active context).
 * If `query_tail == NULL`, queries the trailing suffix of the live ring stream itself.
 * Strictly 0 heap allocations; < 50 us. Returns drafted token count (0 on miss). */
uint32_t              q4_spec_turbo_pld_draft(const q4_spec_turbo_pld_t *pld,
                                              const int32_t *query_tail,
                                              size_t query_len,
                                              uint32_t max_k,
                                              q4_spec_turbo_pld_match_t *out);

/* =========================================================================
 * 3b. Tier-0 Lossless L1d 16 KiB CodePLD-N6 Suffix Drafter (n = {5,4,3,2})
 *
 * Inspired by Apache-2.0 CodePLD-N6:
 *   - Strictly <= 16 KiB L1d-resident embedded struct (0 extra heap/VRAM!).
 *   - 4 dedicated per-order 2-way associative tables for n = {5, 4, 3, 2}
 *     (256 buckets x 2 ways x 4 B each = 8 KiB) + 1024-token ring (4 KiB) +
 *     1024-entry doc_id boundary ring (2 KiB) + Q12 EWMA & cooldown state.
 *   - Exact prefix match verification against ring[] (0 hash false hits).
 *   - Order-gated 2-gram suppression (n=2 gated on Q12 acceptance EWMA &
 *     consecutive 2-gram reject streak while n={5,4,3} stay responsive).
 *   - Fixed-point Q12 EWMA (0..4096) K=0 high-entropy cooldown (0 FLOP skip).
 *   - 100% strictly lossless: target verifies every drafted token!
 * ========================================================================= */

#define Q4_CODEPLD_N6_MAX_BYTES         16384u  /* Hard <= 16 KiB L1d footprint */
#define Q4_CODEPLD_N6_RING_CAP          1024u   /* Power of 2 ring window */
#define Q4_CODEPLD_N6_RING_MASK         (Q4_CODEPLD_N6_RING_CAP - 1u)
#define Q4_CODEPLD_N6_BUCKETS           256u    /* Per-order power-of-2 buckets */
#define Q4_CODEPLD_N6_BUCKET_MASK       (Q4_CODEPLD_N6_BUCKETS - 1u)
#define Q4_CODEPLD_N6_NUM_ORDERS        4u      /* n in {2, 3, 4, 5} */
#define Q4_CODEPLD_N6_MIN_N             2u
#define Q4_CODEPLD_N6_MAX_N             5u
#define Q4_CODEPLD_N6_DEFAULT_K         6u      /* Canonical N6 draft horizon */

/* Fixed-point Q12 EWMA constants (4096 == 1.000) */
#define Q4_CODEPLD_Q12_ONE              4096u
#define Q4_CODEPLD_Q12_INIT             2560u   /* 0.625 initial prior */
#define Q4_CODEPLD_2GRAM_GATE_Q12       2048u   /* 0.500 min Q12 EWMA to admit n=2 */
#define Q4_CODEPLD_COOLDOWN_THRESH_Q12  1024u   /* 0.250 Q12 EWMA triggers K=0 cooldown */
#define Q4_CODEPLD_COOLDOWN_STEPS       8u      /* K=0 steps per high-entropy cooldown */
#define Q4_CODEPLD_2GRAM_MAX_REJ        2u      /* Consecutive 2-gram rejects -> suppress n=2 */

typedef struct q4_codepld_slot {
    uint16_t sig16;   /* 0 = empty; non-zero 16-bit signature */
    uint16_t pos16;   /* 1-based logical ring position (modulo 65536, rebased safely) */
} q4_codepld_slot_t;

typedef struct q4_codepld_bucket {
    q4_codepld_slot_t way[2];
} q4_codepld_bucket_t;

typedef struct q4_codepld_n6 {
    /* 1,024-token exact ring + doc_id boundary ring (6,144 B) */
    int32_t             ring[Q4_CODEPLD_N6_RING_CAP];
    uint16_t            doc_ring[Q4_CODEPLD_N6_RING_CAP];
    /* 4 per-order 2-way tables: idx 0->n=2, 1->n=3, 2->n=4, 3->n=5 (8,192 B) */
    q4_codepld_bucket_t tables[Q4_CODEPLD_N6_NUM_ORDERS][Q4_CODEPLD_N6_BUCKETS];

    /* Compact control, Q12 EWMA & telemetry (<= 96 B; total struct <= 16 KiB!) */
    uint32_t            epoch_pos;        /* 1-based monotonic position in [0..60000] */
    uint16_t            ewma_q12;         /* Q12 [0..4096] acceptance rate EWMA */
    uint16_t            cooldown_rem;     /* Remaining K=0 high-entropy cooldown steps */
    uint8_t             consec_zero_acc;  /* Consecutive 0-accept verify streak */
    uint8_t             consec_2g_rej;    /* Consecutive rejected n=2 drafts */
    uint8_t             respect_doc_id;   /* 1 = stop continuation across doc_id boundary */
    uint8_t             pad0;
    uint32_t            stat_hits;
    uint32_t            stat_tokens;
    uint32_t            stat_2gram_suppressed;
    uint32_t            stat_cooldown_skips;
    uint32_t            stat_collision_rejects;
    uint32_t            stat_verifies;
} q4_codepld_n6_t;

#ifdef __cplusplus
static_assert(sizeof(q4_codepld_n6_t) <= Q4_CODEPLD_N6_MAX_BYTES,
              "q4_codepld_n6_t must fit strictly within 16 KiB L1d");
#else
_Static_assert(sizeof(q4_codepld_n6_t) <= Q4_CODEPLD_N6_MAX_BYTES,
               "q4_codepld_n6_t must fit strictly within 16 KiB L1d");
#endif

typedef struct q4_codepld_n6_stats {
    size_t   struct_bytes;
    uint16_t ewma_q12;
    uint16_t cooldown_rem;
    uint8_t  consec_2g_rej;
    uint8_t  consec_zero_acc;
    uint32_t hits;
    uint32_t tokens_drafted;
    uint32_t twogram_suppressed;
    uint32_t cooldown_skips;
    uint32_t collision_rejects;
    uint32_t verifies;
} q4_codepld_n6_stats_t;

void     q4_codepld_n6_init(q4_codepld_n6_t *c, bool respect_doc_id);
void     q4_codepld_n6_reset(q4_codepld_n6_t *c);
void     q4_codepld_n6_push_one(q4_codepld_n6_t *c, int32_t token, uint16_t doc_id);
void     q4_codepld_n6_ingest(q4_codepld_n6_t *c, const int32_t *tokens,
                              size_t n_tokens, uint16_t doc_id);

/* L1d Tier-0 suffix probe over n in {5, 4, 3, 2} with exact prefix verification,
 * order-gated 2-gram suppression, and Q12 EWMA K=0 high-entropy cooldown.
 * If `min_order` > 2 (e.g. 3), suppresses orders < min_order cleanly.
 * Returns drafted token count (0 on miss / suppressed / cooldown). */
uint32_t q4_codepld_n6_draft(q4_codepld_n6_t *c,
                             const int32_t *query_tail,
                             size_t query_len,
                             uint32_t max_k,
                             uint32_t min_order,
                             int32_t *out_tokens,
                             uint32_t *out_match_order);

/* Feed exact target verification outcome to update Q12 EWMA, 2-gram gate, and K=0 cooldown. */
void     q4_codepld_n6_observe_verify(q4_codepld_n6_t *c,
                                      uint32_t match_order,
                                      uint32_t n_drafted,
                                      uint32_t n_accepted);

void     q4_codepld_n6_get_stats(const q4_codepld_n6_t *c, q4_codepld_n6_stats_t *out);

/* =========================================================================
 * 4. Subsystem 2: Deterministic Zero-Entropy Grammar / JSON / Tool Auto-Drafter
 * ========================================================================= */

typedef struct q4_spec_turbo_param_spec {
    const char                *name;
    q4_spec_turbo_param_type_t type;
    bool                       required;
} q4_spec_turbo_param_spec_t;

typedef struct q4_spec_turbo_schema_desc {
    const char                       *name;
    const q4_spec_turbo_param_spec_t *params;
    uint32_t                          n_params;
} q4_spec_turbo_schema_desc_t;

typedef struct q4_spec_turbo_gram_cfg {
    q4_spec_turbo_gram_mode_t mode;
    int32_t                   tok_tool_open;  /* Default 248058 (<tool_call>) */
    int32_t                   tok_tool_close; /* Default 248059 (</tool_call>) */
    q4_spec_turbo_encode_fn   encode_fn;      /* Optional UTF-8 -> token IDs hook */
    q4_spec_turbo_decode_fn   decode_fn;      /* Optional token ID -> UTF-8 hook */
    void                     *tok_user;
    bool                      load_harmony_34;/* Auto-register Harmony's 34 tool schemas */
} q4_spec_turbo_gram_cfg_t;

typedef struct q4_spec_turbo_grammar q4_spec_turbo_grammar_t;

void                     q4_spec_turbo_gram_cfg_default(q4_spec_turbo_gram_cfg_t *cfg);
q4_spec_turbo_grammar_t *q4_spec_turbo_grammar_create(const q4_spec_turbo_gram_cfg_t *cfg);
void                     q4_spec_turbo_grammar_destroy(q4_spec_turbo_grammar_t *g);
void                     q4_spec_turbo_grammar_reset(q4_spec_turbo_grammar_t *g);

/* Register a tool schema (pre-tokenizes structural sequences once outside decode loop). */
int                      q4_spec_turbo_grammar_register_schema(
                             q4_spec_turbo_grammar_t *g,
                             const q4_spec_turbo_schema_desc_t *desc);

/* Register Harmony's 34 canonical built-in agent/device/office/MCP tool schemas. */
int                      q4_spec_turbo_grammar_register_harmony_34(q4_spec_turbo_grammar_t *g);
uint32_t                 q4_spec_turbo_grammar_schema_count(const q4_spec_turbo_grammar_t *g);
const char              *q4_spec_turbo_grammar_harmony_name(uint32_t idx);

/* Feed committed token into the zero-alloc grammar/tool state machine. */
void                     q4_spec_turbo_grammar_feed_token(q4_spec_turbo_grammar_t *g,
                                                          int32_t token_id);
void                     q4_spec_turbo_grammar_feed_bytes(q4_spec_turbo_grammar_t *g,
                                                          const char *utf8,
                                                          size_t len);
bool                     q4_spec_turbo_grammar_in_tool_call(const q4_spec_turbo_grammar_t *g);
int                      q4_spec_turbo_grammar_active_schema(const q4_spec_turbo_grammar_t *g);

/* Draft deterministic structural continuation tokens (or multi-branch prefix tree
 * when multiple registered schemas match a partial name prefix). 0 neural FLOPs! */
uint32_t                 q4_spec_turbo_grammar_draft(const q4_spec_turbo_grammar_t *g,
                                                     uint32_t max_k,
                                                     int32_t *out_tokens,
                                                     int8_t *out_parent,
                                                     uint8_t *out_depth,
                                                     uint32_t *out_n_branches);

/* =========================================================================
 * 5. Subsystem 3: Hybrid Cascade, Dynamic K_dyn & Exact Zero-Loss Verification
 * ========================================================================= */

typedef struct q4_spec_turbo_draft {
    q4_spec_turbo_cascade_stage_t stage;
    uint32_t                      n_draft;                           /* Drafted nodes [0..32] */
    uint32_t                      k_dyn_budget;                      /* Dynamic K_dyn [1..16] */
    uint32_t                      n_branches;                        /* Leaf branches in tree */
    uint32_t                      pld_match_len;                     /* >0 when PLD contributed */
    bool                          is_tree;                           /* True if non-linear tree */
    bool                          codepld_n6_hit;                    /* v4.1: Draft served by 16 KiB L1d CodePLD-N6 */
    uint8_t                       codepld_order;                     /* v4.1: Matched order in {2,3,4,5} */
    int32_t                       tokens[Q4_SPEC_TURBO_MAX_DRAFT];   /* Node token IDs */
    int8_t                        parent[Q4_SPEC_TURBO_MAX_DRAFT];   /* -1=anchor, else 0..i-1 */
    uint8_t                       depth[Q4_SPEC_TURBO_MAX_DRAFT];    /* 1-based depth */
    float                         draft_probs[Q4_SPEC_TURBO_MAX_DRAFT]; /* q(x_i) in (0,1] */
    uint64_t                      neural_flops;                      /* 0 for Grammar/PLD */
    double                        draft_us;                          /* Wall-clock latency (us) */
} q4_spec_turbo_draft_t;

typedef struct q4_spec_turbo_verify_result {
    uint32_t n_accepted;                                   /* Accepted draft tokens [0..n_draft] */
    uint32_t n_emitted;                                    /* Always n_accepted + 1 */
    int32_t  emitted_tokens[Q4_SPEC_TURBO_MAX_DRAFT + 1u]; /* Exact accepted + bonus/correction */
    uint8_t  win_path[Q4_SPEC_TURBO_MAX_DRAFT + 1u];       /* 0-based tree path (0=anchor, i+1=node i) */
    uint32_t win_path_len;                                 /* 1 + n_accepted */
    int32_t  bonus_or_corr_token;                          /* Final bonus/resampled token */
    bool     took_fork;                                    /* True if accepted non-primary branch */
    bool     all_accepted;                                 /* True if reached a leaf node */
} q4_spec_turbo_verify_result_t;

/* Adaptive dynamic depth controller state (EWMA + entropy + 8 GB UFS pressure). */
typedef struct q4_spec_turbo_adapt_cfg {
    uint32_t k_min;                  /* Hard lower bound [1..16]; default 1 */
    uint32_t k_max;                  /* Hard upper bound [1..16]; default 16 */
    uint32_t k_init;                 /* Initial K_dyn; default 8 */
    float    ewma_alpha;             /* Acceptance rate EWMA smoothing (0,1]; default 0.25f */
    float    low_entropy_nats;       /* Below this -> boost K_dyn; default 0.35f */
    float    high_entropy_nats;      /* Above this -> contract K_dyn; default 1.50f */
    uint32_t zero_accept_backoff;    /* Consecutive 0-accept steps before fast shrink; default 2 */
} q4_spec_turbo_adapt_cfg_t;

/* Compute exact dynamic draft depth K_dyn in [k_min..k_max] from live acceptance EWMA,
 * draft entropy (nats), and 8 GB UFS spill pressure in [0.0 (RAM) .. 1.0 (heavy spill)]. */
uint32_t q4_spec_turbo_compute_k_dyn(const q4_spec_turbo_adapt_cfg_t *cfg,
                                     float accept_ewma,
                                     float draft_entropy_nats,
                                     float ufs_spill_pressure,
                                     uint32_t consec_zero_accept);

/* Build an ancestor-closed DFS pre-order Astra-Tree (up to max_nodes <= 16) from
 * neural drafter parallel slot candidates cand_ids[n_slots * top_c] / cand_probs. */
int      q4_spec_turbo_build_astra_tree(const int32_t *cand_ids,
                                        const float *cand_probs,
                                        uint32_t n_slots,
                                        uint32_t top_c,
                                        uint32_t max_nodes,
                                        uint32_t max_branch,
                                        q4_spec_turbo_draft_t *out);

/* Validate ancestor-closed DFS pre-order tree invariants:
 *   - n_draft <= Q4_SPEC_TURBO_MAX_DRAFT
 *   - parent[i] == -1 or (0 <= parent[i] < i)
 *   - depth[i] == (parent[i] < 0 ? 1 : depth[parent[i]] + 1)
 *   - no duplicate sibling token IDs under the same parent */
bool     q4_spec_turbo_validate_draft(const q4_spec_turbo_draft_t *draft);

/* Export 0-based anchor+draft topology (K = 1 + n_draft, node 0 = anchor, parent[0] = 0xFF)
 * directly compatible with Harmony's q4_spec_tree_t / Hexagon HMX tree verify. */
int      q4_spec_turbo_to_astra_nodes(int32_t anchor_tok,
                                      const q4_spec_turbo_draft_t *draft,
                                      int32_t *out_tokens,
                                      uint8_t *out_parent_idx,
                                      uint8_t *out_depth,
                                      uint32_t max_k,
                                      uint32_t *out_k_nodes);

/* =========================================================================
 * 6. Subsystem 4: In-Memory Radix Prefix Tree (SGLang-Style Prefix Matcher)
 * ========================================================================= */

typedef void (*q4_spec_turbo_radix_evict_fn)(void *user,
                                             const uint32_t *evicted_kv_slots,
                                             uint32_t n_slots,
                                             uint64_t evicted_state_ckpt_id);

typedef struct q4_spec_turbo_radix_cfg {
    uint32_t                     max_nodes;         /* Default 4096 (pre-allocated pool) */
    uint32_t                     max_cached_tokens; /* Default 131072 (pre-allocated 64-tok blocks) */
    q4_spec_turbo_radix_evict_fn on_evict;          /* Optional KV slot reclamation callback */
    void                        *on_evict_user;
} q4_spec_turbo_radix_cfg_t;

typedef struct q4_spec_turbo_radix_match {
    uint32_t matched_tokens;       /* Exact token-for-token matched prefix length (0 false hits) */
    uint32_t matched_node_id;      /* Deepest fully-or-partially matched node handle */
    uint64_t last_state_ckpt_id;   /* Deepest exact GDN/whole-state checkpoint along match */
    uint32_t last_state_ckpt_len;  /* Prefix length of last_state_ckpt_id (<= matched_tokens) */
    bool     exact_node_boundary;  /* True iff match ended cleanly on a node boundary */
    double   match_us;             /* Wall-clock lookup time (us) */
} q4_spec_turbo_radix_match_t;

typedef struct q4_spec_turbo_radix_stats {
    uint32_t max_nodes;
    uint32_t active_nodes;         /* Including root (1 when empty) */
    uint32_t max_cached_tokens;
    uint32_t active_tokens;
    uint32_t free_blocks;
    uint32_t total_blocks;
    uint32_t ht_used;
    uint32_t ht_cap;
    size_t   alloc_bytes;
    uint64_t total_lookups;
    uint64_t total_prefix_hits;    /* Lookups with matched_tokens > 0 */
    uint64_t total_tokens_matched; /* Cumulative prefill tokens skipped via exact prefix hits */
    uint64_t total_inserts;
    uint64_t total_splits;
    uint64_t total_evictions;
    uint64_t total_tokens_evicted;
} q4_spec_turbo_radix_stats_t;

typedef struct q4_spec_turbo_radix q4_spec_turbo_radix_t;

void                   q4_spec_turbo_radix_cfg_default(q4_spec_turbo_radix_cfg_t *cfg);
q4_spec_turbo_radix_t *q4_spec_turbo_radix_create(const q4_spec_turbo_radix_cfg_t *cfg);
void                   q4_spec_turbo_radix_destroy(q4_spec_turbo_radix_t *rt);
void                   q4_spec_turbo_radix_reset(q4_spec_turbo_radix_t *rt);

/* Exact O(prefix_len) longest-prefix lookup (0 false hits, token-for-token equality).
 * Copies matched physical KV slot IDs into `out_kv_slots[0..matched_tokens-1]` if non-NULL
 * and `out_kv_cap >= matched_tokens` (otherwise fills up to `out_kv_cap`).
 * Updates LRU timestamps along the matched ancestor chain. */
int                    q4_spec_turbo_radix_match(q4_spec_turbo_radix_t *rt,
                                                 const int32_t *tokens,
                                                 uint32_t n_tokens,
                                                 uint32_t *out_kv_slots,
                                                 uint32_t out_kv_cap,
                                                 q4_spec_turbo_radix_match_t *out_match);

/* Insert token prefix + exact physical KV slot chain (`kv_slots[0..n_tokens-1]`) and
 * optional terminal GDN/whole-state checkpoint ID (`state_ckpt_id`, 0 = none).
 * Automatically splits existing edges and runs leaf-first LRU eviction if needed.
 * Returns terminal node handle in `*out_node_id` if non-NULL. */
int                    q4_spec_turbo_radix_insert(q4_spec_turbo_radix_t *rt,
                                                  const int32_t *tokens,
                                                  const uint32_t *kv_slots,
                                                  uint32_t n_tokens,
                                                  uint64_t state_ckpt_id,
                                                  uint32_t *out_node_id);

/* Pin / unpin a node and its entire ancestor path so active requests cannot be evicted. */
int                    q4_spec_turbo_radix_pin(q4_spec_turbo_radix_t *rt, uint32_t node_id);
int                    q4_spec_turbo_radix_unpin(q4_spec_turbo_radix_t *rt, uint32_t node_id);

/* Evict unpinned leaves in strict LRU order until at least `target_tokens` are reclaimed.
 * Returns exact number of tokens evicted. */
uint32_t               q4_spec_turbo_radix_evict(q4_spec_turbo_radix_t *rt,
                                                 uint32_t target_tokens);

void                   q4_spec_turbo_radix_get_stats(const q4_spec_turbo_radix_t *rt,
                                                     q4_spec_turbo_radix_stats_t *out);

/* =========================================================================
 * 7. Unified Engine Orchestrator (Grammar -> PLD+/REST -> Dynamic Astra-Tree)
 * ========================================================================= */

typedef struct q4_spec_turbo_cfg {
    q4_spec_turbo_pld_cfg_t       pld;
    q4_spec_turbo_gram_cfg_t      grammar;
    q4_spec_turbo_adapt_cfg_t     adapt;
    q4_spec_turbo_radix_cfg_t     radix;
    bool                          enable_grammar;
    bool                          enable_pld;
    bool                          enable_codepld_n6;   /* v4.1: Tier-0 16 KiB L1d CodePLD-N6 fast path (0 extra heap!) */
    bool                          enable_radix;
    bool                          enable_hybrid_chain; /* Chain PLD behind short Grammar drafts */
    uint32_t                      verify_work_vocab;   /* Optional pre-alloc double[V] for full-q trees */
    q4_spec_turbo_neural_draft_fn neural_draft_fn;     /* Optional Stage-3 DFlash2 callback */
    void                         *neural_draft_user;
} q4_spec_turbo_cfg_t;

typedef struct q4_spec_turbo_stats {
    uint64_t draft_calls;
    uint64_t grammar_hits;
    uint64_t pld_hits;
    uint64_t hybrid_hits;
    uint64_t neural_hits;
    uint64_t empty_drafts;
    uint64_t zero_flop_tokens_drafted;
    uint64_t neural_tokens_drafted;
    uint64_t verify_calls;
    uint64_t total_drafted;
    uint64_t total_accepted;
    uint64_t total_emitted;
    uint64_t greedy_verifies;
    uint64_t stochastic_verifies;
    uint64_t fork_accepts;
    float    accept_ewma;
    float    mean_accepted_ewma;
    uint32_t current_k_dyn;
    uint32_t consec_zero_accept;
    size_t   pld_mem_bytes;
    size_t   radix_mem_bytes;
    size_t   total_mem_bytes;
    /* v4.1: Tier-0 16 KiB L1d CodePLD-N6 telemetry (0 extra heap/VRAM!) */
    uint64_t codepld_hits;
    uint64_t codepld_tokens_drafted;
    uint64_t codepld_2gram_suppressed;
    uint64_t codepld_cooldown_skips;
    uint16_t codepld_ewma_q12;
    uint16_t codepld_cooldown_rem;
    size_t   codepld_mem_bytes;
} q4_spec_turbo_stats_t;

typedef struct q4_spec_turbo q4_spec_turbo_t;

void             q4_spec_turbo_cfg_default(q4_spec_turbo_cfg_t *cfg);
q4_spec_turbo_t *q4_spec_turbo_create(const q4_spec_turbo_cfg_t *cfg);
void             q4_spec_turbo_destroy(q4_spec_turbo_t *st);
void             q4_spec_turbo_reset_session(q4_spec_turbo_t *st);

/* Access sub-engines directly when needed. */
q4_spec_turbo_pld_t     *q4_spec_turbo_get_pld(q4_spec_turbo_t *st);
q4_codepld_n6_t         *q4_spec_turbo_get_codepld(q4_spec_turbo_t *st);
q4_spec_turbo_grammar_t *q4_spec_turbo_get_grammar(q4_spec_turbo_t *st);
q4_spec_turbo_radix_t   *q4_spec_turbo_get_radix(q4_spec_turbo_t *st);

/* Attach, replace, or detach the zero-entropy Grammar/Tool-Call Auto-Drafter
 * (pass gcfg == NULL or mode == Q4_SPEC_TURBO_GRAM_OFF to disable & free). */
int              q4_spec_turbo_bind_grammar(q4_spec_turbo_t *st,
                                            const q4_spec_turbo_gram_cfg_t *gcfg);

/* Ingest prompt, RAG, Office, or session context into the PLD/SAM ring (0 reallocs). */
int              q4_spec_turbo_ingest_context(q4_spec_turbo_t *st,
                                              const int32_t *tokens,
                                              size_t n_tokens,
                                              q4_spec_turbo_src_tag_t src_tag,
                                              uint16_t doc_id);

/* Commit verified target tokens into Grammar FSM + PLD ring (never call on rejected drafts!). */
int              q4_spec_turbo_commit_tokens(q4_spec_turbo_t *st,
                                             const int32_t *tokens,
                                             size_t n_tokens);

/* Unified Adaptive-Depth Confidence-Gated Hybrid Cascade Draft:
 *   Stage 1: Deterministic Zero-Entropy Grammar / JSON / Tool Auto-Drafter (0 neural FLOPs)
 *   Stage 2: O(1) Prompt & Multi-Turn Suffix Automaton PLD+/REST (0 neural FLOPs, < 50 us)
 *   Stage 3: Dynamic-Depth Astra-Tree DFlash2 (K_dyn in [1..16])
 *
 * `ufs_spill_pressure` in [0.0f (16 GB RAM-resident) .. 1.0f (8 GB severe UFS spill)].
 * `draft_entropy_hint` >= 0.0f (nats) or < 0.0f if unknown (uses callback entropy or neutral). */
int              q4_spec_turbo_draft(q4_spec_turbo_t *st,
                                     int32_t anchor_tok,
                                     const int32_t *query_tail,
                                     size_t query_len,
                                     float ufs_spill_pressure,
                                     float draft_entropy_hint,
                                     q4_spec_turbo_draft_t *out_draft);

/*
 * Mathematically Provable 0.000% Loss Exact Verification:
 *
 *   - `target_rows`: pointer to `(1 + draft->n_draft)` rows of length `vocab`.
 *       * Row 0 = target logits (or probabilities if `inputs_are_probs == true`) at anchor.
 *       * Row `i + 1` = target logits/probs conditioned on drafted node `i`.
 *   - `draft_q_rows`: OPTIONAL pointer to `(draft->n_draft)` rows of length `vocab`
 *       holding full drafter distributions q(x) for stochastic verification.
 *       Pass NULL for greedy verification OR deterministic point-mass drafters
 *       (Grammar / PLD / REST), where q = delta_{x_d} yields exact acceptance
 *       prob p(x_d) and exact residual p(x)/(1 - p(x_d)) with 0.000% TVD!
 *   - `temperature`: used ONLY when `mode == Q4_SPEC_TURBO_VERIFY_STOCHASTIC` and
 *       `inputs_are_probs == false` (must be > 0.0f).
 *   - `rng`: required for `Q4_SPEC_TURBO_VERIFY_STOCHASTIC`.
 *   - Updates live EWMA acceptance stats and dynamic K_dyn controller if `st != NULL`.
 *
 * Returns Q4_SPEC_TURBO_OK on success, Q4_SPEC_TURBO_ERR_INVALID_ARG on invalid inputs.
 */
int              q4_spec_turbo_verify_exact(q4_spec_turbo_t *st,
                                            const q4_spec_turbo_draft_t *draft,
                                            const float *target_rows,
                                            const float *draft_q_rows,
                                            uint32_t vocab,
                                            bool inputs_are_probs,
                                            q4_spec_turbo_verify_mode_t mode,
                                            float temperature,
                                            float ufs_spill_pressure,
                                            q4_spec_turbo_rng_t *rng,
                                            q4_spec_turbo_verify_result_t *out_res);

/* Direct single-step exact Leviathan/Chen rejection sampler helper (exposed for direct proofs).
 * Computes exact residual norm(max(0, p - q)) in FP64.
 * If `q_probs == NULL`, treats proposal as exact point mass delta_{draft_tok}.
 * Returns true if `draft_tok` was accepted (`*out_tok == draft_tok`), false if rejected
 * (`*out_tok` drawn from exact residual distribution). */
bool             q4_spec_turbo_reject_sample_exact(const float *p_target_probs,
                                                   const float *q_draft_probs,
                                                   uint32_t vocab,
                                                   int32_t draft_tok,
                                                   q4_spec_turbo_rng_t *rng,
                                                   int32_t *out_tok);

void             q4_spec_turbo_get_stats(const q4_spec_turbo_t *st,
                                         q4_spec_turbo_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_SPEC_TURBO_H */
