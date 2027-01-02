/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_kv_snapshot.h - Crash-safe bounded LRU disk KV+GDN snapshot store (Q4KS)
 *                    & Harmony v4.1 LivingCache fail-closed SHA-256 identity ABI
 *
 * Clean-room C11 snapshot & prefix-cache durability for Qwen4-35B-A3B hybrid
 * GDN + QSA states (audited against project-89/coherence-llm LivingCache):
 *   - Fail-closed FIPS 180-4 SHA-256 verification over BOTH the full 4 KiB
 *     header AND full payload stream ("LCV4" extension block at header +256).
 *   - Strict cross-quant / cross-model / cross-tokenizer identity binding
 *     (model_sha256, tokenizer_sha256, quant_profile_hash, rope_theta,
 *     n_layers, n_kv_heads, head_dim) so v4.0.0 2.58 bpw files NEVER silently
 *     load into v4.1 2.00 bpw Compact Core or mismatched models/tokenizers.
 *   - Bounded LRU disk budget (default <= 2.5 GiB = 2,684,354,560 bytes).
 *   - Keyed by FIPS 180-4 SHA-256 over (model_fp_sha256 || prompt_tokens[])
 *     with exact token-by-token verification on load (0 collision risk).
 *   - Dual integrity on Q4KS: IEEE 802.3 CRC32 + FIPS 180-4 SHA-256 over both
 *     the 4 KiB header and full payload bytes.
 *   - Crash-safe atomic persistence: O_CREAT|O_EXCL|O_NOFOLLOW (0600) .tmp ->
 *     fsync(fd) -> close check -> dst symlink guard -> rename() -> fsync(dir).
 *   - Checked 32-bit ILP32 & 64-bit arithmetic; fail-closed rejection on
 *     corrupted, truncated, oversized, trailing-garbage, or symlink inputs.
 */
#ifndef Q4_KV_SNAPSHOT_H
#define Q4_KV_SNAPSHOT_H

#include "q4_runtime.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define Q4_KVS_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define Q4_KVS_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

#define Q4_MAGIC_KV_SNAPSHOT     0x534B3451u /* "Q4KS" LE */
#define Q4_KV_SNAPSHOT_VER       1u
#define Q4_KV_SNAPSHOT_HDR_BYTES 4096u
#define Q4_KVS_DEFAULT_MAX_BYTES (2560ULL * 1024ULL * 1024ULL) /* 2.5 GiB */

/* ============================================================================
 * Harmony v4.1 LivingCache Fail-Closed Integrity & Identity Binding ("LCV4")
 * Embedded at byte offset 256 inside the 4,096-byte header of .q4pc (v1),
 * .q4state (v2), and .q4ks snapshots (binary-identical across ILP32 & LP64).
 * ============================================================================ */
#define Q4_LC_EXT_MAGIC          0x3456434Cu /* "LCV4" LE */
#define Q4_LC_EXT_VERSION        1u
#define Q4_LC_EXT_HDR_OFFSET     256u
#define Q4_LC_EXT_BYTES          256u

#define Q4_LC_FLAG_HEADER_SHA256 (1u << 0)   /* header_payload_sha256 covers full 4 KiB hdr + payload */
#define Q4_LC_FLAG_IDENTITY      (1u << 1)   /* model/tokenizer/quant/rope/geometry bound fail-closed */
#define Q4_LC_FLAG_KNOWN_MASK    (Q4_LC_FLAG_HEADER_SHA256 | Q4_LC_FLAG_IDENTITY)

#define Q4_LC_MAX_LAYERS         4096u
#define Q4_LC_MAX_KV_HEADS       4096u
#define Q4_LC_MAX_HEAD_DIM       65536u

/* Strict cross-quant / cross-model / cross-tokenizer identity descriptor.
 * All three SHA-256 digests must be non-all-zero, rope_theta must be finite
 * and strictly positive (> 0.0), and n_layers/n_kv_heads/head_dim must be > 0. */
typedef struct q4_cache_identity {
    uint8_t  model_sha256[32];
    uint8_t  tokenizer_sha256[32];
    uint8_t  quant_profile_hash[32];
    double   rope_theta;
    uint32_t n_layers;
    uint32_t n_kv_heads;
    uint32_t head_dim;
} q4_cache_identity_t;

/* Fixed 256-byte little-endian integrity & binding extension at header +256. */
typedef struct q4_lc_ext_v1 {
    uint32_t ext_magic;                  /* @0   Q4_LC_EXT_MAGIC ("LCV4") */
    uint32_t ext_version;                /* @4   Q4_LC_EXT_VERSION (1) */
    uint32_t ext_flags;                  /* @8   Q4_LC_FLAG_* */
    uint32_t n_layers;                   /* @12  bound layer count (0 if !IDENTITY) */
    uint32_t n_kv_heads;                 /* @16  bound KV head count (0 if !IDENTITY) */
    uint32_t head_dim;                   /* @20  bound head_dim (0 if !IDENTITY) */
    uint64_t rope_theta_bits;            /* @24  canonical IEEE-754 double bits */
    uint8_t  model_sha256[32];           /* @32  exact model artifact SHA-256 */
    uint8_t  tokenizer_sha256[32];       /* @64  exact tokenizer SHA-256 */
    uint8_t  quant_profile_hash[32];     /* @96  exact quant profile SHA-256 */
    uint8_t  payload_stream_sha256[32];  /* @128 FIPS 180-4 SHA-256 over full payload stream */
    uint8_t  header_payload_sha256[32];  /* @160 FIPS 180-4 SHA-256 over 4 KiB hdr (self=0) */
    uint8_t  reserved[64];               /* @192 zero-filled, covered by header_payload_sha256 */
} q4_lc_ext_v1_t;

Q4_KVS_STATIC_ASSERT(sizeof(q4_lc_ext_v1_t) == Q4_LC_EXT_BYTES, "q4_lc_ext_v1_t must be 256 bytes");
Q4_KVS_STATIC_ASSERT(offsetof(q4_lc_ext_v1_t, rope_theta_bits) == 24u, "rope_theta_bits offset must be 24");
Q4_KVS_STATIC_ASSERT(offsetof(q4_lc_ext_v1_t, model_sha256) == 32u, "model_sha256 offset must be 32");
Q4_KVS_STATIC_ASSERT(offsetof(q4_lc_ext_v1_t, tokenizer_sha256) == 64u, "tokenizer_sha256 offset must be 64");
Q4_KVS_STATIC_ASSERT(offsetof(q4_lc_ext_v1_t, quant_profile_hash) == 96u, "quant_profile_hash offset must be 96");
Q4_KVS_STATIC_ASSERT(offsetof(q4_lc_ext_v1_t, payload_stream_sha256) == 128u, "payload_stream_sha256 offset must be 128");
Q4_KVS_STATIC_ASSERT(offsetof(q4_lc_ext_v1_t, header_payload_sha256) == 160u, "header_payload_sha256 offset must be 160");
Q4_KVS_STATIC_ASSERT(Q4_LC_EXT_HDR_OFFSET + Q4_LC_EXT_BYTES <= Q4_KV_SNAPSHOT_HDR_BYTES,
                     "q4_lc_ext_v1_t must fit inside 4096-byte header");

/* Constant-time byte comparison (returns true iff a[0..len-1] == b[0..len-1]). */
bool q4_lc_ct_memeq(const uint8_t *a, const uint8_t *b, size_t len);

/* Validate all fields of a q4_cache_identity_t fail-closed. */
bool q4_cache_identity_validate(const q4_cache_identity_t *id);

/* Domain-separated FIPS 180-4 SHA-256 of a quantization profile descriptor string
 * (e.g. "v4.0.0-v8-2.58bpw" vs "v4.1-compact-2.00bpw"). */
void q4_cache_identity_hash_quant_profile(const char *profile_str,
                                          size_t profile_len,
                                          uint8_t out_hash[32]);

/* Deterministically derive a 32-byte model_fp_sha256 from all 7 identity fields.
 * Returns 0 on success, -1 on invalid identity (zeroes out_model_fp). */
int  q4_cache_identity_derive_fp(const q4_cache_identity_t *id,
                                 uint8_t out_model_fp[32]);

/* Constant-time exact equality across all 7 validated identity fields. */
bool q4_cache_identity_equal(const q4_cache_identity_t *a,
                             const q4_cache_identity_t *b);

/* Harmony v5.0 (IRIDIS KvPrefixCache invalidation key):
 * Binds ctx_len, batch_k, mmproj_sha256, GPU driver fingerprint, and OS build
 * fingerprint into the prefix cache key so any runtime/driver/OS/context change
 * automatically invalidates stale KV prefix snapshots fail-closed! */
typedef struct q4_iridis_cache_env_s {
    uint32_t ctx_len;
    uint32_t batch_k;
    uint8_t  mmproj_sha256[32];
    char     gpu_driver_fp[64];
    char     os_build_fp[64];
} q4_iridis_cache_env_t;

int  q4_iridis_prefix_invalidation_key(const q4_cache_identity_t *base_id,
                                       const q4_iridis_cache_env_t *env,
                                       uint8_t out_key_sha256[32]);

int  q4_cache_identity_bind_iridis_env(q4_cache_identity_t *io_id,
                                       const q4_iridis_cache_env_t *env);

/* Domain-separated streaming FIPS 180-4 SHA-256 initializer over section lengths + payload. */
void q4_lc_payload_hash_init(q4_sha256_ctx_t *ctx,
                             uint32_t n_tokens,
                             uint64_t kv_bytes,
                             uint64_t gdn_s_bytes,
                             uint64_t gdn_conv_bytes,
                             uint64_t ple_conv_bytes,
                             uint64_t aux_bytes);

/* Compute FIPS 180-4 SHA-256 over a full 4,096-byte cache header with
 * header_payload_sha256[32] (and optional 4-byte crc32_zero_offset) zeroed. */
void q4_lc_compute_hdr_sha256(const void *hdr_4096,
                              size_t crc32_zero_offset,
                              uint8_t out_sha256[32]);

/* Populate and seal the LCV4 extension block at offset +256 of a 4,096-byte header.
 * Returns 0 on success, -1 if identity_or_null is non-NULL and invalid. */
int  q4_lc_seal_hdr_4096(void *hdr_4096,
                         size_t crc32_zero_offset,
                         const q4_cache_identity_t *identity_or_null,
                         const uint8_t payload_stream_sha256[32]);

/* Fail-closed verification of the LCV4 extension block + full 4 KiB header SHA-256
 * + strict identity matching (or strict non-identity isolation if expected_identity == NULL).
 * On success returns true and copies payload_stream_sha256 into out_payload_stream_sha256. */
bool q4_lc_verify_hdr_4096(const void *hdr_4096,
                           size_t crc32_zero_offset,
                           const q4_cache_identity_t *expected_identity_or_null,
                           uint8_t out_payload_stream_sha256[32]);

/* ---- v4.1 Identity-Bound .q4pc (v1) / .q4state (v2) Prefix Cache & Spill APIs ---- */

/* Open a fail-closed v4.1 identity-bound .q4pc (state_v2_mode=false) or .q4state
 * (state_v2_mode=true) prefix cache directory. Rejects legacy unauthenticated files
 * and any file with mismatched model/tokenizer/quant/rope_theta/geometry. */
q4_prefix_cache_t *q4_prefix_cache_open_v41(const char *dir_path,
                                            const q4_cache_identity_t *identity,
                                            uint32_t max_entries,
                                            uint32_t max_disk_mb,
                                            bool state_v2_mode,
                                            uint8_t moe_top_k,
                                            uint8_t moe_k_train,
                                            uint8_t moe_norm_cal);

/* Bind or update strict v4.1 identity on an existing prefix cache (purging any
 * incompatible RAM/index entries). Returns 0 on success, -1 on invalid args. */
int q4_prefix_cache_set_identity(q4_prefix_cache_t *pc,
                                 const q4_cache_identity_t *identity);

/* Query count of corrupted/tampered/mismatched files rejected fail-closed. */
int q4_prefix_cache_get_corrupt_rejected(const q4_prefix_cache_t *pc,
                                         uint64_t *out_count);

/* Standalone .q4state v2 atomic write & fail-closed verified read with strict v4.1 identity. */
int q4_state_file_write_atomic_v41(const char *path,
                                   const q4_cache_identity_t *identity,
                                   const int32_t *tokens,
                                   uint32_t n_tokens,
                                   const q4_prefix_state_t *st,
                                   uint64_t *out_file_bytes);

int q4_state_file_read_verified_v41(const char *path,
                                    const q4_cache_identity_t *expected_identity,
                                    q4_prefix_state_t *out_st,
                                    int32_t **out_tokens,
                                    uint32_t *out_n_tokens);

int q4_state_file_read_verified_v41_cb(const char *path,
                                       const q4_cache_identity_t *expected_identity,
                                       q4_state_visit_fn visit_fn,
                                       void *visit_user);

/* ---- Crash-Safe Bounded LRU Disk KV+GDN Snapshot Store (.q4ks) ---- */

typedef struct q4_kv_snapshot_store q4_kv_snapshot_store_t;

typedef struct q4_kv_snapshot_stats {
    uint32_t entries;
    uint64_t total_disk_bytes;
    uint64_t max_disk_bytes;
    uint64_t saves;
    uint64_t lookups;
    uint64_t hits;
    uint64_t pre_think_hits;
    uint64_t evictions;
    uint64_t corrupt_rejected;
    uint64_t saves_skipped_budget;
    uint64_t restore_zero_heap_hits;
} q4_kv_snapshot_stats_t;

/* Pure IEEE 802.3 CRC32 helper (matches zlib crc32 / Q4E2 CRC32). */
uint32_t q4_kv_snapshot_crc32_update(uint32_t crc, const void *data, size_t len);
uint32_t q4_kv_snapshot_crc32(const void *data, size_t len);

/* Compute prompt+model fingerprint: SHA-256(model_fp_sha256[32] || tokens[0..n_tokens-1]). */
void q4_kv_snapshot_fingerprint(const uint8_t model_fp_sha256[32],
                                const int32_t *tokens,
                                uint32_t n_tokens,
                                uint8_t out_sha256[32]);

/* Open/scan a crash-safe bounded LRU snapshot store directory.
 * If max_disk_bytes == 0, defaults to Q4_KVS_DEFAULT_MAX_BYTES (2.5 GiB).
 * Orphan .tmp files and corrupt/truncated/unauthenticated .q4ks files are rejected safely on scan. */
q4_kv_snapshot_store_t *q4_kv_snapshot_open(const char *dir_path,
                                            const uint8_t model_fp_sha256[32],
                                            uint64_t max_disk_bytes);

/* Open/scan a fail-closed v4.1 identity-bound .q4ks snapshot store directory.
 * Binds model_sha256, tokenizer_sha256, quant_profile_hash, rope_theta, and
 * n_layers/n_kv_heads/head_dim with full FIPS 180-4 SHA-256 header+payload verification. */
q4_kv_snapshot_store_t *q4_kv_snapshot_open_v41(const char *dir_path,
                                                const q4_cache_identity_t *identity,
                                                uint64_t max_disk_bytes);

void q4_kv_snapshot_close(q4_kv_snapshot_store_t *store);

/* Attach/detach optional zero-link-dependency ephemeral AEAD hooks for at-rest .q4ks sealing. */
void q4_kv_snapshot_set_aead_hooks(q4_kv_snapshot_store_t *store,
                                   const q4_aead_file_hooks_t *hooks_opt);

/* Atomic save (tmp -> fsync -> rename -> dir fsync) with LRU byte-cap eviction.
 * Returns 0 on success, -1 on error (never leaves partial files behind). */
int q4_kv_snapshot_save(q4_kv_snapshot_store_t *store,
                        const int32_t *tokens,
                        uint32_t n_tokens,
                        uint8_t anchor_kind,
                        const q4_prefix_state_t *state);

/* Load exact matching prefix snapshot, verifying header CRC32 + LCV4 header SHA-256,
 * model_fp/identity, prompt SHA-256, payload CRC32 + payload SHA-256, and exact tokens.
 * Returns 1 on hit, 0 on miss, -1 on error/corrupt file rejected. */
int q4_kv_snapshot_load_exact(q4_kv_snapshot_store_t *store,
                              const int32_t *tokens,
                              uint32_t n_tokens,
                              q4_prefix_state_t *out_state,
                              uint8_t *out_anchor_kind);

/* Canonical alias for q4_kv_snapshot_load_exact (exact SHA-256 + CRC32-verified restore). */
int q4_kv_snapshot_load(q4_kv_snapshot_store_t *store,
                        const int32_t *tokens,
                        uint32_t n_tokens,
                        q4_prefix_state_t *out_state,
                        uint8_t *out_anchor_kind);

/* Load longest exact matching prefix <= max_match_len (0 -> n_tokens).
 * Ideal for multi-turn <think>-stripped reuse: finds longest saved PRE_THINK /
 * POST_THINK / SYSTEM / EXACT anchor matching the incoming prompt prefix.
 * Returns 1 on hit, 0 on miss, -1 on error. */
int q4_kv_snapshot_load_best(q4_kv_snapshot_store_t *store,
                             const int32_t *tokens,
                             uint32_t n_tokens,
                             uint32_t max_match_len,
                             q4_prefix_state_t *out_state,
                             uint32_t *out_matched_len,
                             uint8_t *out_anchor_kind);

int q4_kv_snapshot_load_exact_cb(q4_kv_snapshot_store_t *store,
                                 const int32_t *tokens,
                                 uint32_t n_tokens,
                                 q4_prefix_visit_fn visit_fn,
                                 void *visit_user,
                                 uint8_t *out_anchor_kind);

int q4_kv_snapshot_load_best_cb(q4_kv_snapshot_store_t *store,
                                const int32_t *tokens,
                                uint32_t n_tokens,
                                uint32_t max_match_len,
                                q4_prefix_visit_fn visit_fn,
                                void *visit_user,
                                uint32_t *out_matched_len,
                                uint8_t *out_anchor_kind);

void q4_kv_snapshot_get_stats(const q4_kv_snapshot_store_t *store,
                              q4_kv_snapshot_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_KV_SNAPSHOT_H */
