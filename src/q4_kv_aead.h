/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_kv_aead.h - Ephemeral ARMv8 AES-256-GCM AEAD + 0 ms Crypto-Shredding
 *                    for At-Rest .q4state / .q4ks / .q4pc / 4 KiB KV Spill Files
 *
 * Clean-room ISO C11 implementation inspired by HorizonKV v0.3.0-v0.5.1:
 *   - Zero external crypto dependencies (no OpenSSL/BoringSSL APK bloat).
 *   - Constant-time table-free C11 AES-256 (algebraic GF(2^8) S-box) +
 *     constant-time GF(2^128) GHASH fallback on all platforms.
 *   - Runtime-dispatched ARMv8 Crypto Extensions (AESE/AESMC + PMULL) fast path
 *     via getauxval(AT_HWCAP) so base ARMv8.2-A binaries never SIGILL on CPUs
 *     lacking crypto extensions while running at full silicon speed on SM8850+.
 *   - Ephemeral per-session 256-bit key generated strictly from OS CSPRNG
 *     (getrandom / /dev/urandom), held in page-aligned mlock()'d RAM with
 *     MADV_DONTDUMP, and wiped instantaneously (0 ms crypto-shredding) via
 *     volatile barrier + explicit zeroing on Incognito exit or delete.
 *   - Strictly unique monotonic 96-bit nonces (32-bit random salt || 64-bit
 *     counter) preventing GCM nonce reuse fail-closed.
 *   - Authenticated Q4AE v1 file container (64-byte fixed header) with atomic
 *     O_CREAT|O_EXCL|O_NOFOLLOW (0600) persistence binding artifact kind,
 *     generation ID, and caller AAD.
 */
#ifndef Q4_KV_AEAD_H
#define Q4_KV_AEAD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define Q4_AEAD_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
extern "C" {
#else
#define Q4_AEAD_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * 1. Constants, Container ABI & Status Codes (LP64 == ILP32)
 * ========================================================================= */

#define Q4_AEAD_KEY_BYTES         32u  /* AES-256 key size */
#define Q4_AEAD_NONCE_BYTES       12u  /* NIST SP 800-38D standard 96-bit IV */
#define Q4_AEAD_TAG_BYTES         16u  /* Full 128-bit GCM authentication tag */
#define Q4_AEAD_BLOCK_BYTES       16u  /* AES block size */

#define Q4_AEAD_FILE_MAGIC        0x45413451u /* "Q4AE" little-endian */
#define Q4_AEAD_FILE_VERSION      1u
#define Q4_AEAD_FILE_HDR_BYTES    64u
#define Q4_AEAD_MAX_MSG_BYTES     (1024ULL * 1024ULL * 1024ULL) /* 1 GiB single-shot cap */
#define Q4_AEAD_MAX_AAD_BYTES     (64u * 1024u)
/* Conservative per-key invocation limit (NIST SP 800-38D recommends <= 2^32) */
#define Q4_AEAD_MAX_NONCE_COUNT   0xFFFFFFFFULL

/* Status codes */
#define Q4_AEAD_OK                 0
#define Q4_AEAD_ERR_INVALID_ARG   (-1)
#define Q4_AEAD_ERR_OOM           (-2)
#define Q4_AEAD_ERR_ENTROPY       (-3)
#define Q4_AEAD_ERR_SHREDDED      (-4)
#define Q4_AEAD_ERR_AUTH_FAILED   (-5)
#define Q4_AEAD_ERR_NONCE_LIMIT   (-6)
#define Q4_AEAD_ERR_IO            (-7)
#define Q4_AEAD_ERR_FORMAT        (-8)
#define Q4_AEAD_ERR_OVERFLOW      (-9)

typedef enum q4_aead_artifact_kind_e {
    Q4_AEAD_KIND_GENERIC  = 0u,
    Q4_AEAD_KIND_Q4STATE  = 1u, /* .q4state v2 whole-state checkpoint */
    Q4_AEAD_KIND_Q4KS     = 2u, /* .q4ks bounded LRU snapshot */
    Q4_AEAD_KIND_Q4PC     = 3u, /* .q4pc prefix cache */
    Q4_AEAD_KIND_KV_PAGE  = 4u, /* 4 KiB O_DIRECT TQ-K4V3 KV spill page */
    Q4_AEAD_KIND_DLOG_REC = 5u  /* .q4state.dlog append-only delta record */
} q4_aead_artifact_kind_t;

typedef enum q4_aead_backend_e {
    Q4_AEAD_BACKEND_C11_CT      = 0u, /* Portable constant-time table-free C11 */
    Q4_AEAD_BACKEND_ARMV8_CRYPT = 1u  /* ARMv8 Crypto Extensions (AESE/AESMC + PMULL) */
} q4_aead_backend_t;

/* Fixed 64-byte little-endian encrypted container header for at-rest files.
 * Bytes [0..47] are bound into GCM AAD before optional caller AAD bytes. */
typedef struct q4_aead_file_hdr_s {
    uint32_t magic;            /* @0   Q4_AEAD_FILE_MAGIC ("Q4AE") */
    uint16_t version;          /* @4   Q4_AEAD_FILE_VERSION (1) */
    uint16_t artifact_kind;    /* @6   q4_aead_artifact_kind_t */
    uint32_t flags;            /* @8   Reserved flags (0) */
    uint32_t aad_len;          /* @12  Caller-supplied AAD length (<= 64 KiB) */
    uint64_t generation_id;    /* @16  Monotonic generation / branch record ID */
    uint64_t plaintext_len;    /* @24  Exact encrypted payload byte length */
    uint8_t  nonce[12];        /* @32  Unique 96-bit GCM nonce */
    uint32_t session_epoch;    /* @44  Non-secret random session tag for fast mismatch reject */
    uint8_t  tag[16];          /* @48  128-bit AES-256-GCM authentication tag */
} q4_aead_file_hdr_t;

Q4_AEAD_STATIC_ASSERT(sizeof(q4_aead_file_hdr_t) == Q4_AEAD_FILE_HDR_BYTES,
                      "q4_aead_file_hdr_t must be exact 64 bytes");
Q4_AEAD_STATIC_ASSERT(offsetof(q4_aead_file_hdr_t, nonce) == 32u,
                      "q4_aead_file_hdr_t nonce offset must be 32");
Q4_AEAD_STATIC_ASSERT(offsetof(q4_aead_file_hdr_t, tag) == 48u,
                      "q4_aead_file_hdr_t tag offset must be 48");

typedef struct q4_kv_aead_stats_s {
    q4_aead_backend_t active_backend;
    bool              hw_aes_avail;
    bool              hw_pmull_avail;
    bool              key_mlocked;
    bool              shredded;
    uint32_t          session_epoch;
    uint64_t          seals;
    uint64_t          opens_ok;
    uint64_t          opens_auth_failed;
    uint64_t          bytes_sealed;
    uint64_t          bytes_opened;
    uint64_t          nonce_counter;
    uint64_t          shred_elapsed_ns;
} q4_kv_aead_stats_t;

typedef struct q4_kv_aead_session q4_kv_aead_session_t;

/* =========================================================================
 * 2. Constant-Time Memory Primitives, HW Probe & Raw NIST AES-256-GCM API
 * ========================================================================= */

/* Compiler-barrier-hardened secure memory zeroing (cannot be optimized out). */
void q4_kv_aead_secure_zero(void *ptr, size_t len);

/* Constant-time byte equality check. */
bool q4_kv_aead_ct_memeq(const uint8_t *a, const uint8_t *b, size_t len);

/* Fill buffer with OS CSPRNG bytes (getrandom -> /dev/urandom, fail-closed). */
int q4_kv_aead_os_random(uint8_t *out, size_t len);

/* Query runtime CPU crypto support (safe on all architectures; never SIGILLs). */
bool              q4_kv_aead_hw_crypto_available(void);
q4_aead_backend_t q4_kv_aead_default_backend(void);

/* One-shot NIST SP 800-38D AES-256-GCM authenticated encryption (96-bit IV).
 * Supports empty plaintext (len == 0), empty AAD (aad_len == 0), and in-place
 * encryption (ct == pt). Uses ARMv8 Crypto when available unless force_c11 is true. */
int q4_aes256_gcm_seal_raw(const uint8_t key[Q4_AEAD_KEY_BYTES],
                           const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                           const uint8_t *aad,
                           size_t aad_len,
                           const uint8_t *pt,
                           size_t len,
                           uint8_t *ct,
                           uint8_t out_tag[Q4_AEAD_TAG_BYTES],
                           bool force_c11);

/* One-shot NIST SP 800-38D AES-256-GCM authenticated decryption & tag verify.
 * Fails closed with Q4_AEAD_ERR_AUTH_FAILED and zeroes out_pt on any mismatch. */
int q4_aes256_gcm_open_raw(const uint8_t key[Q4_AEAD_KEY_BYTES],
                           const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                           const uint8_t *aad,
                           size_t aad_len,
                           const uint8_t *ct,
                           size_t len,
                           const uint8_t tag[Q4_AEAD_TAG_BYTES],
                           uint8_t *out_pt,
                           bool force_c11);

/* =========================================================================
 * 3. Ephemeral Session Lifecycle & 0 ms Crypto-Shredding
 * ========================================================================= */

/* Create a fresh ephemeral session with a CSPRNG 256-bit key in mlock'd RAM. */
q4_kv_aead_session_t *q4_kv_aead_session_create(void);

/* Create a deterministic-key session strictly for self-tests / KAT verification.
 * Caller should securely wipe key_32 after calling if sensitive. */
q4_kv_aead_session_t *q4_kv_aead_session_create_with_key(const uint8_t key_32[Q4_AEAD_KEY_BYTES],
                                                         const uint8_t salt_4[4],
                                                         bool force_c11);

/* Instant 0 ms Crypto-Shredding: wipes ephemeral key, round keys, GHASH H,
 * and nonce salt in locked RAM, marks session permanently shredded (all future
 * seal/open calls fail closed with Q4_AEAD_ERR_SHREDDED; all previously sealed
 * .q4state/.q4ks/.q4pc/spill ciphertexts become instantaneously unrecoverable!). */
int q4_kv_aead_session_shred(q4_kv_aead_session_t *sess);

/* Shred (if not already shredded) and free all session resources. */
void q4_kv_aead_session_destroy(q4_kv_aead_session_t *sess);

bool q4_kv_aead_session_is_shredded(const q4_kv_aead_session_t *sess);
void q4_kv_aead_session_get_stats(const q4_kv_aead_session_t *sess,
                                  q4_kv_aead_stats_t *out_stats);

/* =========================================================================
 * 4. Ephemeral Session Buffer, 4 KiB KV Page & At-Rest File Envelope APIs
 * ========================================================================= */

/* Seal a memory buffer using an auto-incremented unique 96-bit nonce. */
int q4_kv_aead_seal_buf(q4_kv_aead_session_t *sess,
                        const uint8_t *aad,
                        size_t aad_len,
                        const uint8_t *pt,
                        size_t len,
                        uint8_t out_nonce[Q4_AEAD_NONCE_BYTES],
                        uint8_t *out_ct,
                        uint8_t out_tag[Q4_AEAD_TAG_BYTES]);

/* Open & authenticate a memory buffer sealed by sess. Zeroes out_pt on error. */
int q4_kv_aead_open_buf(q4_kv_aead_session_t *sess,
                        const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                        const uint8_t *aad,
                        size_t aad_len,
                        const uint8_t *ct,
                        size_t len,
                        const uint8_t tag[Q4_AEAD_TAG_BYTES],
                        uint8_t *out_pt);

/* Seal/open a 4,096-byte KV spill page payload, binding (layer_slot, page_id,
 * write_seq, generation_id) into AAD so cross-layer/cross-page replay fails closed. */
int q4_kv_aead_seal_page4k(q4_kv_aead_session_t *sess,
                           uint16_t layer_slot,
                           uint32_t page_id,
                           uint64_t write_seq,
                           uint64_t generation_id,
                           const uint8_t pt_4096[4096],
                           uint8_t out_nonce[Q4_AEAD_NONCE_BYTES],
                           uint8_t out_ct_4096[4096],
                           uint8_t out_tag[Q4_AEAD_TAG_BYTES]);

int q4_kv_aead_open_page4k(q4_kv_aead_session_t *sess,
                           uint16_t layer_slot,
                           uint32_t page_id,
                           uint64_t write_seq,
                           uint64_t generation_id,
                           const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                           const uint8_t ct_4096[4096],
                           const uint8_t tag[Q4_AEAD_TAG_BYTES],
                           uint8_t out_pt_4096[4096]);

/* Atomically seal an at-rest artifact (.q4state / .q4ks / .q4pc) into a Q4AE v1
 * encrypted file (O_CREAT|O_EXCL|O_NOFOLLOW 0600 .tmp -> fsync -> rename -> dir fsync).
 * Binds artifact_kind, generation_id, and caller AAD into GCM authentication. */
int q4_kv_aead_seal_file_atomic(q4_kv_aead_session_t *sess,
                                const char *dst_path,
                                q4_aead_artifact_kind_t kind,
                                uint64_t generation_id,
                                const uint8_t *aad,
                                size_t aad_len,
                                const uint8_t *pt,
                                size_t pt_len,
                                uint64_t *out_file_bytes_opt);

/* Fail-closed authenticated open of a Q4AE v1 file (O_NOFOLLOW, regular file,
 * exact size check, kind & generation_id & AAD verification).
 * Allocates *out_pt (caller frees after use; always NULL on failure). */
int q4_kv_aead_open_file_verified(q4_kv_aead_session_t *sess,
                                  const char *src_path,
                                  q4_aead_artifact_kind_t expected_kind,
                                  uint64_t expected_generation_id,
                                  const uint8_t *expected_aad,
                                  size_t expected_aad_len,
                                  uint8_t **out_pt,
                                  size_t *out_pt_len);

/* =========================================================================
 * 5. Refcounted Thread-Safe Shared AEAD Box (Engine <-> HTTP <-> Disk Persistence)
 *    Allows q4_http_server_t, q4_engine_t, prefix_cache, kv_snapshot, and
 *    FlashAdapter-KV to share one live ephemeral key across suspend/resume
 *    and shred every sealed file on disk instantaneously (0 ms) under one lock.
 * ========================================================================= */

typedef struct q4_kv_aead_box q4_kv_aead_box_t;

typedef struct q4_kv_aead_box_snapshot_s {
    bool              enabled;
    bool              shredded;
    bool              hw_crypto;
    q4_aead_backend_t backend;
    uint32_t          session_epoch;
    uint64_t          shred_events;
    uint64_t          last_shred_ns;
    char              last_shred_reason[32];
    uint64_t          sealed_files;
    uint64_t          opened_files;
    uint64_t          shred_rejected_opens;
    uint64_t          sealed_pages;
    uint64_t          opened_pages;
} q4_kv_aead_box_snapshot_t;

q4_kv_aead_box_t     *q4_kv_aead_box_create(bool enabled);
q4_kv_aead_box_t     *q4_kv_aead_box_retain(q4_kv_aead_box_t *box);
void                  q4_kv_aead_box_release(q4_kv_aead_box_t *box);
int                   q4_kv_aead_box_set_enabled(q4_kv_aead_box_t *box, bool enabled);
bool                  q4_kv_aead_box_is_enabled(const q4_kv_aead_box_t *box);
bool                  q4_kv_aead_box_is_active(const q4_kv_aead_box_t *box);
int                   q4_kv_aead_box_shred(q4_kv_aead_box_t *box,
                                           const char *reason,
                                           bool rearm_fresh_session,
                                           uint64_t *out_elapsed_ns_opt,
                                           bool *out_did_shred_opt,
                                           uint64_t *out_total_events_opt);
void                  q4_kv_aead_box_get_snapshot(const q4_kv_aead_box_t *box,
                                                  q4_kv_aead_box_snapshot_t *out);
q4_kv_aead_session_t *q4_kv_aead_box_peek_session(q4_kv_aead_box_t *box);

int q4_kv_aead_box_seal_file_atomic(q4_kv_aead_box_t *box,
                                    const char *dst_path,
                                    uint16_t artifact_kind,
                                    uint64_t generation_id,
                                    const uint8_t *aad,
                                    size_t aad_len,
                                    const uint8_t *pt,
                                    size_t pt_len,
                                    uint64_t *out_file_bytes_opt);

int q4_kv_aead_box_open_file_verified(q4_kv_aead_box_t *box,
                                      const char *src_path,
                                      uint16_t expected_kind,
                                      uint64_t expected_generation_id,
                                      const uint8_t *expected_aad,
                                      size_t expected_aad_len,
                                      uint8_t **out_pt,
                                      size_t *out_pt_len);

int q4_kv_aead_box_seal_buf(q4_kv_aead_box_t *box,
                            const uint8_t *aad,
                            size_t aad_len,
                            const uint8_t *pt,
                            size_t len,
                            uint8_t out_nonce[Q4_AEAD_NONCE_BYTES],
                            uint8_t *out_ct,
                            uint8_t out_tag[Q4_AEAD_TAG_BYTES],
                            uint32_t *out_epoch_opt);

int q4_kv_aead_box_open_buf(q4_kv_aead_box_t *box,
                            uint32_t expected_epoch,
                            const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                            const uint8_t *aad,
                            size_t aad_len,
                            const uint8_t *ct,
                            size_t len,
                            const uint8_t tag[Q4_AEAD_TAG_BYTES],
                            uint8_t *out_pt);

#ifdef Q4_ENABLE_TEST_MOCKS
void q4_kv_aead_set_mock_create_fail(bool fail);
#endif

#ifdef __cplusplus
}
#endif

#endif /* Q4_KV_AEAD_H */
