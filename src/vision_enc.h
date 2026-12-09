/*
 * vision_enc.h - Zero-dependency Qwen4-35B-A3B multimodal vision encoder API
 *                (Q4V1 container, PNG/JPEG/BMP/PPM decode, Keys bicubic resize,
 *                 27L ViT on Oryon NEON 6T + optional Adreno OpenCL FP16,
 *                 interleaved 3D M-RoPE position builder).
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Text-only RAM overhead: 0 bytes (lazy mmap + per-block MADV_DONTNEED +
 * munmap/close immediately after producing [M, 2048] FP32 embeddings).
 */

#ifndef Q4_VISION_ENC_H
#define Q4_VISION_ENC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_vision.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Safe anti-bomb limits for image decoding & HTTP multimodal requests */
#define Q4_VIS_MAX_FILE_BYTES     (32u * 1024u * 1024u) /* 32 MiB compressed cap */
#define Q4_VIS_MAX_IMG_DIM        8192u                 /* max width or height */
#define Q4_VIS_MAX_DECODED_PIXELS (32u * 1024u * 1024u) /* 32 MP (~96 MiB RGB) */
#define Q4_VIS_MOBILE_MAX_PIXELS  1048576u              /* 1024 merged toks default mobile cap */
#define Q4_VIS_MAX_IMAGES_PER_REQ 16u

typedef enum q4_vis_backend_e {
    Q4_VIS_BACKEND_AUTO = 0, /* Default Oryon NEON 6T (70.5x faster than untiled v1 OpenCL on SM8850) */
    Q4_VIS_BACKEND_GPU  = 1, /* Explicit Adreno OpenCL dlopen, fallback to NEON 6T if absent */
    Q4_VIS_BACKEND_CPU  = 2  /* Force Oryon NEON 6T / scalar C11 CPU path */
} q4_vis_backend_t;

const char *q4_vis_backend_to_str(q4_vis_backend_t b);
bool        q4_vis_backend_from_str(const char *s, q4_vis_backend_t *out);

typedef struct q4_vis_image_s {
    uint8_t *rgb;   /* tightly packed RGB24 [h * w * 3] */
    uint32_t w;
    uint32_t h;
} q4_vis_image_t;

typedef struct q4_vis_emb_s {
    float   *data;             /* [n_tokens * out_dim] FP32 embeddings */
    uint32_t n_tokens;         /* M = grid_t * grid_y * grid_x */
    uint32_t grid_t;           /* 1 for still image */
    uint32_t grid_y;           /* ny = resized_h / 32 */
    uint32_t grid_x;           /* nx = resized_w / 32 */
    uint32_t out_dim;          /* 2048 for Qwen4-35B-A3B */
    uint32_t src_w;
    uint32_t src_h;
    uint32_t resized_w;
    uint32_t resized_h;
    double   encode_ms;        /* wall-clock ViT encode duration */
    char     backend_used[16]; /* "opencl" or "neon-cpu" / "cpu" */
} q4_vis_emb_t;

typedef struct q4_vis_encode_opts_s {
    q4_vis_backend_t backend;
    uint32_t         min_pixels;          /* used if override_min_pixels else header default */
    uint32_t         max_pixels;          /* 0 -> Q4_VIS_MOBILE_MAX_PIXELS (clamped <= header) */
    uint32_t         n_threads;           /* 0 -> auto (6 big/prime cores on Android, <=6 host) */
    bool             override_min_pixels; /* true allows min_pixels=0 (e.g. 224x224 golden!) */
    bool             verify_crc;          /* verify header+dir CRC (default true via defaults) */
    bool             verify_tensor_crc;   /* additionally verify all 333 tensor CRCs */
    bool             verbose;
} q4_vis_encode_opts_t;

void q4_vis_encode_opts_default(q4_vis_encode_opts_t *opts);
void q4_vis_image_free(q4_vis_image_t *img);
void q4_vis_emb_free(q4_vis_emb_t *emb);

/* IEEE 802.3 CRC32 (poly 0xEDB88320, init ~0u, xorout ~0u) */
uint32_t q4_vis_crc32(const void *data, size_t len);

/* Base64 decoder & strict data:image/<mime>;base64,... URI decoder (rejects local/http URLs) */
int q4_vis_base64_decode(const char *b64, size_t b64_len,
                         uint8_t **out_buf, size_t *out_len, size_t max_out);
int q4_vis_decode_data_uri(const char *uri, size_t max_bytes, q4_vis_image_t *out);

/* Zero-dep image decoders: PNG, baseline JPEG (SOF0), BMP, PPM/PGM (P2/P3/P5/P6) */
int q4_vis_decode_mem(const uint8_t *buf, size_t len, q4_vis_image_t *out);
int q4_vis_decode_file(const char *path, q4_vis_image_t *out);

/* Preprocessing per docs/QWEN4_VISION_SPEC.md Section 2 */
int  q4_vis_smart_resize(uint32_t w, uint32_t h, uint32_t align,
                         uint32_t min_pixels, uint32_t max_pixels,
                         uint32_t *out_w, uint32_t *out_h);
int  q4_vis_resize_bicubic_rgb(const uint8_t *src, uint32_t sw, uint32_t sh,
                               uint8_t *dst, uint32_t dw, uint32_t dh);
void q4_vis_normalize_chw(const uint8_t *rgb, uint32_t w, uint32_t h,
                          const float mean[3], const float std[3], float *out_chw);

/* Low-level row dot product supporting F32/F16/BF16/Q8_0 (incl. K%32!=0 tail zpad)/Q8_ROW */
float q4_vis_dot_row_f32(uint32_t dtype, const void *w_row, const float *x, uint32_t K);

/* Q4V1 archive validator & lazy zero-retained-RAM encoders */
int q4_vis_validate_q4v(const char *q4v_path, bool verify_tensor_crc, q4_vis_header_t *out_hdr);
int q4_vis_encode_rgb(const char *q4v_path, const uint8_t *rgb, uint32_t w, uint32_t h,
                      const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out);
int q4_vis_encode_file(const char *q4v_path, const char *img_path,
                       const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out);

/* Q4VE serialized visual embedding I/O (64-byte header + FP32 payload + CRC32) */
int q4_vis_save_q4ve(const char *path, const q4_vis_emb_t *emb);
int q4_vis_load_q4ve(const char *path, q4_vis_emb_t *out);

/* Text-side 3D M-RoPE position builder (docs/QWEN4_VISION_SPEC.md Section 5.2) */
typedef struct q4_vis_span_s {
    uint32_t     grid_t; /* 1 for still image */
    uint32_t     grid_y; /* ny */
    uint32_t     grid_x; /* nx */
    const float *emb;    /* [grid_t * grid_y * grid_x, 2048] FP32 (optional for pos3d-only) */
} q4_vis_span_t;

/*
 * Populate `out_pos3d[n_tok * 3]` ({t, h, w} per token) and `*out_mrope_delta` (= p_end - n_tok).
 * Validates: exact `ny * nx` run length per image, count of runs == n_spans,
 * and `tokens[n_tok - 1] != Q4_VIS_TOK_IMAGE_PAD`. Returns 0 on success, -1 on error.
 */
int q4_vis_build_pos3d(const int32_t *tokens, uint32_t n_tok,
                       const q4_vis_span_t *spans, uint32_t n_spans,
                       int32_t *out_pos3d, int32_t *out_mrope_delta);

/*
 * Build flat per-prompt override array for prefill: maps each prompt index `i` where
 * `tokens[i] == Q4_VIS_TOK_IMAGE_PAD` to the matching row pointer in `spans[s].emb`,
 * leaving text positions NULL. Returns total image tokens matched, or -1 on mismatch.
 */
int q4_vis_map_prompt_embs(const int32_t *tokens, uint32_t n_tok,
                           const q4_vis_span_t *spans, uint32_t n_spans,
                           const float **out_row_ptrs);

#ifdef __cplusplus
}
#endif

#endif /* Q4_VISION_ENC_H */
