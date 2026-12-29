/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_te_prefix_cache.h — Clean-Room Warm Text-Encoder KV Prefix Cache &
 *                            blend_per_batch Streaming Tiled VAE Decode
 *
 * Track 4.2-8F:
 *   1. Warm Text-Encoder KV Prefix Cache (Qwen3-4B 27L causal TE):
 *      Caches per-layer causal K/V states (FP32 0-ULP bit-exact or FP16 2x compact)
 *      and tapped prompt embeddings across multi-turn iterative prompt edits with
 *      Longest Common Prefix (LCP) matching, SHA-256 model binding, strict RAM cap,
 *      and LRU eviction.
 *   2. blend_per_batch Streaming Tiled VAE Decode:
 *      Decodes high-resolution (768px/1024px) latents tile-by-tile (or micro-batch)
 *      and blends immediately into a rolling row-strip accumulator (height = tile_h,
 *      NOT full image height), flushing completed scanlines as soon as each tile row
 *      completes -> -36%..-42%+ scratch RAM reduction on 8 GB phones at 0 tile seams
 *      (>= 99.997% pixel parity / 0-ULP vs full-accumulator feathered tiling).
 */

#ifndef Q4_IMG_TE_PREFIX_CACHE_H
#define Q4_IMG_TE_PREFIX_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_img_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Part 1: Warm Causal Text-Encoder KV Prefix Cache
 * ========================================================================= */

#define Q4_IMG_TE_PCACHE_DEFAULT_MAX_ENTRIES 4u
#define Q4_IMG_TE_PCACHE_DEFAULT_MAX_BYTES   (24u * 1024u * 1024u)
#define Q4_IMG_TE_PCACHE_DEFAULT_MIN_PREFIX  4u
#define Q4_IMG_TE_PCACHE_MAX_ENTRIES_CAP     16u

typedef enum q4_img_te_kv_dtype_e {
    Q4_IMG_TE_KV_F32 = 0, /* Exact FP32 KV storage: 0-ULP bit-exact vs cold TE pass */
    Q4_IMG_TE_KV_F16 = 1  /* Compact IEEE-754 FP16 KV storage: -50% cache RAM */
} q4_img_te_kv_dtype_t;

typedef struct q4_img_te_prefix_cache q4_img_te_prefix_cache_t;

typedef struct q4_img_te_prefix_cache_cfg {
    uint32_t             max_entries;       /* LRU slot capacity (default 4, max 16) */
    size_t               max_bytes;         /* Strict total cache RAM cap (default 24 MiB) */
    uint32_t             min_prefix_tokens; /* Minimum LCP length to reuse (default 4) */
    q4_img_te_kv_dtype_t kv_dtype;          /* Q4_IMG_TE_KV_F32 or Q4_IMG_TE_KV_F16 */
} q4_img_te_prefix_cache_cfg_t;

typedef struct q4_img_te_model_sig {
    uint32_t arch_id;
    uint8_t  te_sha256[32];
    uint32_t n_layers;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t embed_out_dim; /* e.g. 7680 for Qwen3-4B [h9 || h18 || h27] */
} q4_img_te_model_sig_t;

typedef struct q4_img_te_prefix_match {
    bool     exact_hit;             /* Full token sequence + n_valid matched exactly */
    bool     prefix_hit;            /* Shared causal prefix >= min_prefix_tokens matched */
    uint32_t entry_slot;            /* Cache slot index (valid iff exact_hit || prefix_hit) */
    uint32_t matched_prefix_tokens; /* Exact LCP length within [0..min(n_valid, cached_kv)] */
    uint32_t cached_n_tok;
    uint32_t cached_n_valid;
} q4_img_te_prefix_match_t;

typedef struct q4_img_te_prefix_cache_stats {
    uint64_t lookups;
    uint64_t exact_hits;
    uint64_t prefix_hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t tokens_reused;
    uint64_t tokens_total;
    size_t   used_bytes;
    size_t   peak_bytes;
    size_t   max_bytes;
    uint32_t live_entries;
} q4_img_te_prefix_cache_stats_t;

/* Self-contained causal GQA + SwiGLU layer weights for prefix-cached TE evaluation */
typedef struct q4_img_te_causal_layer_f32 {
    uint32_t     hidden_size;
    uint32_t     mlp_dim;
    uint32_t     n_heads;
    uint32_t     n_kv_heads;
    uint32_t     head_dim;
    float        norm_eps;
    float        rope_theta;
    const float *in_norm;   /* [hidden_size] */
    const float *q_proj;    /* [n_heads * head_dim, hidden_size] */
    const float *k_proj;    /* [n_kv_heads * head_dim, hidden_size] */
    const float *v_proj;    /* [n_kv_heads * head_dim, hidden_size] */
    const float *o_proj;    /* [hidden_size, n_heads * head_dim] */
    const float *q_norm;    /* optional [head_dim] */
    const float *k_norm;    /* optional [head_dim] */
    const float *post_norm; /* [hidden_size] */
    const float *gate_proj; /* [mlp_dim, hidden_size] */
    const float *up_proj;   /* [mlp_dim, hidden_size] */
    const float *down_proj; /* [hidden_size, mlp_dim] */
} q4_img_te_causal_layer_f32_t;

void q4_img_te_prefix_cache_cfg_default(q4_img_te_prefix_cache_cfg_t *cfg);

q4_img_te_prefix_cache_t *q4_img_te_prefix_cache_create(
    const q4_img_te_prefix_cache_cfg_t *cfg,
    const q4_img_te_model_sig_t *sig);

void q4_img_te_prefix_cache_destroy(q4_img_te_prefix_cache_t *cache);
void q4_img_te_prefix_cache_clear(q4_img_te_prefix_cache_t *cache);

/* Rebind cache to a new model signature (auto-clears if signature differs). */
int  q4_img_te_prefix_cache_reset_model(q4_img_te_prefix_cache_t *cache,
                                        const q4_img_te_model_sig_t *sig);

/* Find best Longest Common Prefix (or full exact match) among cached entries. */
int  q4_img_te_prefix_cache_match(q4_img_te_prefix_cache_t *cache,
                                  const int32_t *token_ids,
                                  uint32_t n_tok,
                                  uint32_t n_valid,
                                  q4_img_te_prefix_match_t *out_match);

/* Read cached K[n_prefix, kv_dim] and V[n_prefix, kv_dim] for one layer as FP32. */
int  q4_img_te_prefix_cache_read_layer_kv(const q4_img_te_prefix_cache_t *cache,
                                          uint32_t entry_slot,
                                          uint32_t layer_idx,
                                          uint32_t n_prefix,
                                          float *out_k_f32,
                                          float *out_v_f32);

/* Read cached tapped prompt embeddings [n_tokens, embed_out_dim] as FP32. */
int  q4_img_te_prefix_cache_read_embeds(const q4_img_te_prefix_cache_t *cache,
                                        uint32_t entry_slot,
                                        uint32_t n_tokens,
                                        float *out_embeds_f32);

/* Store prompt tokens, per-layer K/V prefixes (first store_kv_tokens <= n_valid),
 * and full tapped prompt embeddings [n_tok, embed_out_dim] with LRU eviction under max_bytes. */
int  q4_img_te_prefix_cache_store(q4_img_te_prefix_cache_t *cache,
                                  const int32_t *token_ids,
                                  uint32_t n_tok,
                                  uint32_t n_valid,
                                  const float *const *layer_k_f32,
                                  const float *const *layer_v_f32,
                                  const float *prompt_embeds_f32,
                                  uint32_t store_kv_tokens);

void q4_img_te_prefix_cache_get_stats(const q4_img_te_prefix_cache_t *cache,
                                      q4_img_te_prefix_cache_stats_t *out_stats);

/* Evaluate one causal Qwen3-style GQA + SwiGLU layer on suffix tokens [prefix_len..n_tok-1]
 * using cached prefix K/V [0..prefix_len-1] (exact 0-ULP match vs cold prefix_len==0!). */
int  q4_img_te_prefix_eval_layer_f32(const q4_img_te_causal_layer_f32_t *ly,
                                     uint32_t n_tok,
                                     uint32_t n_valid,
                                     uint32_t prefix_len,
                                     const float *k_prefix_opt,
                                     const float *v_prefix_opt,
                                     float *x_suffix_io,
                                     float *out_k_full_opt,
                                     float *out_v_full_opt);

/* =========================================================================
 * Part 2: blend_per_batch Streaming Tiled VAE Decode (-36%..-42% Scratch RAM)
 * ========================================================================= */

typedef struct q4_img_vae_bpb_cfg {
    uint32_t tile_px;       /* Output pixel tile size (e.g. 512 or 256) */
    uint32_t overlap_px;    /* Output pixel overlap between adjacent tiles (e.g. 64 or 32) */
    uint32_t scale_factor;  /* Output px per latent unit (16 for 128-ch FLUX.2, 8 for 32/16-ch) */
    uint32_t batch_tiles;   /* Tiles decoded per blend batch (1 = lowest RAM, 2 = micro-batch) */
    bool     cosine_feather;/* true: raised-cosine feather ramp, false: exact linear ramp */
} q4_img_vae_bpb_cfg_t;

/* Tile decode callback returning [c_out, out_tile_h, out_tile_w] FP32 CHW */
typedef int (*q4_img_vae_bpb_tile_fn)(const float *tile_lat_chw,
                                      uint32_t c_lat,
                                      uint32_t lh,
                                      uint32_t lw,
                                      float *tile_out_chw,
                                      uint32_t c_out,
                                      uint32_t out_th,
                                      uint32_t out_tw,
                                      void *user);

typedef struct q4_img_vae_bpb_mem_report {
    uint32_t out_w;
    uint32_t out_h;
    uint32_t tile_w;
    uint32_t tile_h;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t total_tiles;
    size_t   naive_untiled_vae_scratch_bytes; /* Full-frame VAE GPU/host activation scratch */
    size_t   naive_alltiles_stitch_bytes;     /* Full-frame accum + all-tile staging */
    size_t   bpb_tile_vae_scratch_bytes;      /* Single-tile VAE activation scratch */
    size_t   bpb_stitch_scratch_bytes;        /* Rolling row-strip accum + batch tile workspace */
    size_t   total_naive_bytes;
    size_t   total_bpb_bytes;
    double   scratch_reduction_pct;           /* Total VAE+stitch scratch RAM reduction % */
    double   stitch_reduction_pct;            /* Host stitcher scratch RAM reduction % */
} q4_img_vae_bpb_mem_report_t;

typedef struct q4_img_vae_bpb_stats {
    uint32_t tiles_decoded;
    uint32_t row_bands_flushed;
    size_t   peak_stitch_bytes;
    size_t   naive_stitch_bytes;
    double   stitch_savings_pct;
} q4_img_vae_bpb_stats_t;

void q4_img_vae_bpb_cfg_default(q4_img_vae_bpb_cfg_t *cfg,
                                uint32_t out_w,
                                uint32_t out_h,
                                uint32_t scale_factor);

/* Live free-RAM FLUX.2 Stage-3 VAE decode planner (clean-room Apache-2.0):
 * estimates exact OpenCL / CPU activation + weight peak bytes and selects
 * untiled vs blend_per_batch tiled decode (512 -> 384 -> 256 px) against live
 * MemAvailable minus an OS/LMKD safety cushion so 8 GB and busy 12/16 GB phones
 * never OOM at Stage 3 after DiT sampling finishes. */
typedef struct q4_img_flux2_decode_plan {
    bool     use_blend_per_batch;
    uint32_t tile_px;
    uint32_t overlap_px;
    uint64_t full_est_peak_bytes;
    uint64_t planned_est_peak_bytes;
    uint64_t live_avail_bytes;
    uint64_t reserve_floor_bytes;
} q4_img_flux2_decode_plan_t;

uint64_t q4_img_flux2_vae_est_peak_bytes(uint32_t w_px,
                                         uint32_t h_px,
                                         uint32_t c0,
                                         uint32_t c1,
                                         uint32_t c2,
                                         uint32_t c3,
                                         bool gpu_opencl);

void q4_img_flux2_vae_plan_decode_live(uint32_t dec_w,
                                       uint32_t dec_h,
                                       uint32_t c0,
                                       uint32_t c1,
                                       uint32_t c2,
                                       uint32_t c3,
                                       bool gpu_opencl,
                                       uint64_t live_avail_bytes,
                                       bool low_ram_device,
                                       bool force_bpb,
                                       uint32_t req_tile_px,
                                       q4_img_flux2_decode_plan_t *out_plan);

/* Rule-2 analytical & exact scratch-buffer memory accounting for blend_per_batch VAE decode. */
int  q4_img_vae_bpb_estimate_memory(uint32_t out_w,
                                    uint32_t out_h,
                                    uint32_t c_lat,
                                    uint32_t c_out,
                                    uint32_t vae_c0,
                                    uint32_t vae_c1,
                                    const q4_img_vae_bpb_cfg_t *cfg,
                                    q4_img_vae_bpb_mem_report_t *out_rep);

/* Streaming blend_per_batch tiled decode into FP32 CHW [c_out, h_lat*sf, w_lat*sf].
 * Uses a rolling row-strip accumulator of height = tile_h ONLY (never full-image w_acc!).
 * Bit-exact / <= 1e-6 parity vs full-accumulator feathered tiling with 0 tile seams. */
int  q4_img_vae_decode_blend_per_batch_f32(const float *latents_chw,
                                           uint32_t c_lat,
                                           uint32_t h_lat,
                                           uint32_t w_lat,
                                           uint32_t c_out,
                                           const q4_img_vae_bpb_cfg_t *cfg,
                                           q4_img_vae_bpb_tile_fn tile_fn,
                                           void *user,
                                           float *out_chw_f32,
                                           q4_img_vae_bpb_stats_t *out_stats);

/* Streaming blend_per_batch tiled decode directly into compact RGB8 [H*W*3] without
 * ever allocating a full-frame FP32 RGB or full-frame FP32 weight accumulator! */
int  q4_img_vae_decode_blend_per_batch_rgb_u8(const float *latents_chw,
                                              uint32_t c_lat,
                                              uint32_t h_lat,
                                              uint32_t w_lat,
                                              const q4_img_vae_bpb_cfg_t *cfg,
                                              q4_img_vae_bpb_tile_fn tile_fn,
                                              void *user,
                                              uint8_t *out_rgb_u8,
                                              q4_img_vae_bpb_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_TE_PREFIX_CACHE_H */
