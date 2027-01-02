/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026-2027 Harmony Contributors
 *
 * src/q4_fitq207_loader.h - FITQ 2.0.7 FORMAT.md Loader, Fail-Closed Metadata
 *                           Validator (#98 source_files["config.json"].sha256,
 *                           meta.required_features), and §1.3.1 exact_block_float
 *                           Reference Validator & Dequantizer.
 *
 * Strictly valid ISO C11 (zero external runtime dependencies).
 * Hard rule (hexagon-sdk#1): NEVER enable SM8750/v79 HVX FP8!
 */
#ifndef Q4_FITQ207_LOADER_H
#define Q4_FITQ207_LOADER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_format.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum q4_fitq207_err_e {
    Q4_FITQ207_OK                      =  0,
    Q4_FITQ207_ERR_INVALID_ARG         = -1,
    Q4_FITQ207_ERR_MALFORMED_JSON      = -2,
    Q4_FITQ207_ERR_UNKNOWN_FEATURE     = -3,
    Q4_FITQ207_ERR_BAD_FEATURES_LIST   = -4,
    Q4_FITQ207_ERR_BAD_SOURCE_FILE     = -5,
    Q4_FITQ207_ERR_CONFIG_SHA_MISMATCH = -6,
    Q4_FITQ207_ERR_CONFIG_IO           = -7,
    Q4_FITQ207_ERR_PARTIAL_OR_TRIM     = -8,
    Q4_FITQ207_ERR_BAD_A8_BLOCK        = -9,
    Q4_FITQ207_ERR_FEATURE_MISMATCH    = -10,
    Q4_FITQ207_ERR_NONFINITE           = -11,
    Q4_FITQ207_ERR_BAD_EBF_HDR         = -12
} q4_fitq207_err_t;

#define Q4_FITQ207_MAX_SOURCE_FILES 64u
#define Q4_FITQ207_MAX_FILENAME     128u

typedef struct q4_fitq207_source_file_s {
    char     name[Q4_FITQ207_MAX_FILENAME];
    uint64_t bytes;
    uint8_t  sha256[32];
} q4_fitq207_source_file_t;

typedef struct q4_fitq207_meta_opts_s {
    bool allow_partial;
    bool allow_trim;
    bool require_config_json_verify; /* If true & model_dir given, fail if config.json absent/mismatched */
} q4_fitq207_meta_opts_t;

typedef struct q4_fitq207_meta_info_s {
    bool                     has_required_features;
    bool                     requires_exact_block_float;
    uint32_t                 n_required_features;

    bool                     has_a8_block_size;
    uint32_t                 a8_block_size; /* Default 128 when absent; 0 when null */

    bool                     is_partial;
    bool                     is_trimmed;

    bool                     has_base_model_config_sha256;
    uint8_t                  base_model_config_sha256[32]; /* meta.model.config_sha256 (drafter pairing) */

    bool                     has_source_files;
    uint32_t                 n_source_files;
    q4_fitq207_source_file_t source_files[Q4_FITQ207_MAX_SOURCE_FILES];

    bool                     has_config_json_source_file;
    uint64_t                 config_json_bytes;
    uint8_t                  config_json_sha256[32]; /* #98: meta.source_files["config.json"].sha256 */
    bool                     config_json_verified;
} q4_fitq207_meta_info_t;

/* Validate a single FORMAT.md §1.2.8 source_files filename.
 * Enforces [A-Za-z0-9_.-]+ and rejects ".", "..", "fitq_manifest.json",
 * "*.safetensors", "*.safetensors.index.json", "*.fitq", "*.fitq.shard". */
bool q4_fitq207_is_valid_source_filename(const char *name);

/* Parse & fail-closed validate FITQ 2.0.7 metadata JSON (either a full fitq_manifest.json
 * with top-level "meta" object, a .q4rm meta_json with "fitq_meta"/"meta", or a direct
 * meta object). Refuses any unknown meta.required_features string, unsorted/duplicate
 * required_features, forbidden/traversal source_files names, malformed a8_block_size, or
 * non-null partial/trim (unless opts allow). If model_dir_opt != NULL and
 * meta.source_files["config.json"] is present, verifies on-disk config.json byte-exact! */
int q4_fitq207_validate_meta_json(const char *json,
                                  size_t json_len,
                                  const char *model_dir_opt,
                                  const q4_fitq207_meta_opts_t *opts_opt,
                                  q4_fitq207_meta_info_t *out_info,
                                  char *err_buf,
                                  size_t err_cap);

/* Verify in-memory annotated config.json bytes against meta.source_files["config.json"]. */
int q4_fitq207_verify_config_json_bytes(const q4_fitq207_meta_info_t *info,
                                        const uint8_t *cfg_bytes,
                                        size_t cfg_len);

/* Verify on-disk <dir>/config.json (or direct config_path) against meta.source_files["config.json"]. */
int q4_fitq207_verify_config_json_file(const q4_fitq207_meta_info_t *info,
                                       const char *dir_or_file_path);

/* Enforce FORMAT.md §1.3.1 biconditional: "exact_block_float" in meta.required_features
 * iff at least one tensor uses exact_block_float. */
int q4_fitq207_validate_feature_consistency(const q4_fitq207_meta_info_t *info,
                                            bool has_exact_block_float_tensors,
                                            char *err_buf,
                                            size_t err_cap);

/* =========================================================================
 * FORMAT.md v2.0.7 §1.3.1 exact_block_float Binary Validation & Dequant
 * ========================================================================= */

/* Validate an EBF1 (q4_exact_bf_mat_hdr_t) header + blob bounds. */
int q4_exact_bf_validate_hdr(const q4_exact_bf_mat_hdr_t *hdr,
                             size_t blob_bytes,
                             uint16_t expected_qtype,
                             uint32_t expected_rows,
                             uint32_t expected_cols);

/* Exact scalar decoders (fail-closed on NaN/Inf/b==255). */
bool q4_ebf_decode_e8m0(uint8_t b, float *out_scale);
bool q4_ebf_decode_fp8_e4m3(uint8_t b, float *out_val);
bool q4_ebf_decode_fp8_e5m2(uint8_t b, float *out_val);
float q4_ebf_decode_fp4_e2m1(uint8_t nibble_4b);

/* Validate and dequantize an entire EBF1 blob into row-major FP32 out_w[n_rows * n_cols].
 * Refuses ANY non-finite element, scale (incl. E8M0 b==255), or FP32 product! */
int q4_exact_bf_dequant_blob_f32(const uint8_t *blob,
                                 size_t blob_bytes,
                                 float *out_w,
                                 size_t out_elems);

/* Validate an EBF1 blob without full output allocation (checks header + all elements/scales/products). */
int q4_exact_bf_validate_blob(const uint8_t *blob,
                              size_t blob_bytes,
                              uint16_t expected_qtype,
                              uint32_t expected_rows,
                              uint32_t expected_cols);

/* Compute y[n_rows] = W_ebf @ x[n_cols] directly from validated EBF1 blob (0-UB portable C11). */
int q4_exact_bf_matvec_f32(const uint8_t *blob,
                           size_t blob_bytes,
                           const float *x,
                           float *y_out);

/* Helper to build a valid 128B-aligned EBF1 blob from raw element & scale arrays. */
int q4_exact_bf_pack_blob(q4_exact_bf_fmt_t elem_fmt,
                          q4_exact_bf_scale_dtype_t scale_dtype,
                          uint32_t n_rows,
                          uint32_t n_cols,
                          uint32_t block_r,
                          uint32_t block_c,
                          const uint8_t *elem_data,
                          size_t elem_bytes,
                          const uint8_t *scale_data,
                          size_t scale_bytes,
                          uint8_t *out_blob,
                          size_t out_cap,
                          size_t *out_written);

#ifdef __cplusplus
}
#endif

#endif /* Q4_FITQ207_LOADER_H */
