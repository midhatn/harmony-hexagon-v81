/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * visual_cache.h - Bounded Content-Hashed LRU Visual Embedding Cache (Q4V1)
 *
 * Eliminates redundant 27L ViT passes during multi-turn CUA, Cookbook Studio,
 * and multi-image prompts by caching [n_tokens, 2048] FP32 embeddings keyed
 * by domain-separated SHA-256 + FNV-1a over raw payload bytes, .q4v file
 * identity, grid dimensions, and preprocessing options.
 *
 * v4.1 additions:
 *   - O(1) hash-indexed LRU with refcounted immutable payloads (copy outside lock).
 *   - Fail-closed SHA-256 key validation & strict checked key builder.
 *   - Domain-separated SHA-256 multi-image sequence/prefix key builder.
 *   - Zero-copy borrowed read handles (q4_visual_cache_acquire_ref / release_ref).
 *   - Single-lock multi-image batch lookup with intra-batch dedup & prefix-MRU
 *     protection against sequential-scan eviction thrash.
 */
#ifndef Q4_VISUAL_CACHE_H
#define Q4_VISUAL_CACHE_H

#include "vision_enc.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_VIS_CACHE_DEFAULT_ENTRIES 32u
#define Q4_VIS_CACHE_DEFAULT_BYTES   (64u * 1024u * 1024u) /* 64 MiB cap */

typedef struct q4_visual_cache_key {
    uint8_t  sha256[32];
    uint64_t fnv1a;
    uint64_t payload_bytes;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t min_pixels;
    uint32_t max_pixels;
    /* bit0: override_min_pixels, bit1: merger_gelu_tanh,
     * bit2: dsp_ref_c, bit3: cpu_ref_mode, bit4: payload_nonnull */
    uint32_t flags;
} q4_visual_cache_key_t;

typedef struct q4_visual_cache_stats {
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint32_t entries;
    uint32_t max_entries;
    size_t   bytes_used;
    size_t   max_bytes;
} q4_visual_cache_stats_t;

typedef struct q4_visual_cache_ref {
    const q4_vis_emb_t *emb;     /* Read-only embedding view (encode_ms=0, "vis-cache") */
    void               *_handle; /* Opaque refcounted owner; release via release_ref() */
} q4_visual_cache_ref_t;

typedef struct q4_visual_cache_batch_res {
    uint32_t total_hits;     /* Total hits across [0..n_images) */
    uint32_t prefix_hit_len; /* Longest contiguous hit prefix [0..prefix_hit_len) */
    uint32_t unique_hits;    /* Distinct cache entries hit after intra-batch dedup */
} q4_visual_cache_batch_res_t;

typedef struct q4_visual_cache q4_visual_cache_t;

/* Return true iff `key` is non-NULL and contains a valid non-zero SHA-256 digest. */
bool q4_visual_cache_key_valid(const q4_visual_cache_key_t *key);

/* Compute collision-resistant content key over raw image payload + preprocessing grid opts. */
void q4_visual_cache_make_key(const void *payload,
                              size_t payload_len,
                              const char *q4v_path,
                              uint32_t src_w,
                              uint32_t src_h,
                              const q4_vis_encode_opts_t *opts,
                              q4_visual_cache_key_t *out_key);

/* Strict fail-closed key builder: rejects NULL/empty payload, empty q4v_path, or invalid
 * image dimensions (zeroes `out_key` and returns -1 on error, 0 on success). */
int q4_visual_cache_make_key_checked(const void *payload,
                                     size_t payload_len,
                                     const char *q4v_path,
                                     uint32_t src_w,
                                     uint32_t src_h,
                                     const q4_vis_encode_opts_t *opts,
                                     q4_visual_cache_key_t *out_key);

/* Compute domain-separated SHA-256 multi-image sequence/prefix key over `keys[0..n_images-1]`.
 * Order- and length-sensitive; fails closed (zeroes `out_prefix_key`, returns -1) if
 * n_images == 0, n_images > Q4_VIS_MAX_TOTAL_SPANS, or any keys[i] is invalid. */
int q4_visual_cache_make_prefix_key(const q4_visual_cache_key_t *keys,
                                    uint32_t n_images,
                                    q4_visual_cache_key_t *out_prefix_key);

/* Create/destroy/clear thread-safe bounded LRU visual embedding cache.
 * Passing 0 for max_entries or max_bytes uses Q4_VIS_CACHE_DEFAULT_*. */
q4_visual_cache_t *q4_visual_cache_create(uint32_t max_entries, size_t max_bytes);
void               q4_visual_cache_destroy(q4_visual_cache_t *c);
void               q4_visual_cache_clear(q4_visual_cache_t *c);

/* Lookup by content key. On hit, deep-copies embedding into `out_emb` (outside mutex;
 * caller owns and frees via q4_vis_emb_free()), promotes entry to MRU, increments hits,
 * returns true. Fails closed (returns false) on invalid/zero keys. */
bool q4_visual_cache_get(q4_visual_cache_t *c,
                         const q4_visual_cache_key_t *key,
                         q4_vis_emb_t *out_emb);

/* Zero-copy refcounted lookup: returns true with read-only `out_ref->emb` (0 malloc,
 * 0 memcpy). Remains valid across concurrent evictions/clears/destroy until caller invokes
 * q4_visual_cache_release_ref(out_ref). Fails closed on invalid keys. */
bool q4_visual_cache_acquire_ref(q4_visual_cache_t *c,
                                 const q4_visual_cache_key_t *key,
                                 q4_visual_cache_ref_t *out_ref);
void q4_visual_cache_release_ref(q4_visual_cache_ref_t *ref);

/* Multi-image batch lookup in ONE mutex acquisition with intra-batch key deduplication
 * and prefix-preserving MRU promotion (img[0] promoted to MRU head).
 * `out_embs` receives deep copies (caller frees each hit via q4_vis_emb_free());
 * `out_hit_flags` (optional) records per-image hit booleans; `out_res` (optional)
 * records total_hits, prefix_hit_len, and unique_hits. Returns 0 on success, -1 on error. */
int q4_visual_cache_get_batch(q4_visual_cache_t *c,
                              const q4_visual_cache_key_t *keys,
                              uint32_t n_images,
                              q4_vis_emb_t *out_embs,
                              bool *out_hit_flags,
                              q4_visual_cache_batch_res_t *out_res);

/* Zero-copy multi-image batch lookup: identical semantics to q4_visual_cache_get_batch()
 * but hands out refcounted `out_refs[i]` (0 malloc, 0 memcpy). Caller releases each hit
 * via q4_visual_cache_release_ref(&out_refs[i]). Returns 0 on success, -1 on error. */
int q4_visual_cache_acquire_batch(q4_visual_cache_t *c,
                                  const q4_visual_cache_key_t *keys,
                                  uint32_t n_images,
                                  q4_visual_cache_ref_t *out_refs,
                                  bool *out_hit_flags,
                                  q4_visual_cache_batch_res_t *out_res);

/* Insert/update embedding under `key`, evicting LRU entries to enforce both
 * max_entries and max_bytes caps. Fails closed (-1) on invalid key, corrupt grid/token
 * dims, overflow, item > max_bytes, or OOM. */
int q4_visual_cache_put(q4_visual_cache_t *c,
                        const q4_visual_cache_key_t *key,
                        const q4_vis_emb_t *emb);

void q4_visual_cache_get_stats(const q4_visual_cache_t *c, q4_visual_cache_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_VISUAL_CACHE_H */
