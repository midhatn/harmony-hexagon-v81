/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_dsp.c — Width-Bucketing Planner, CLI Config & Mock Test Hook
 *                for Bare-Metal Waraqa Arabic OCR Reader (Pure ARM64 CPU).
 */

#define _GNU_SOURCE
#include "q4_ocr_dsp.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define Q4_OCR_DSP_MAX_LAYERS 24u

/* =========================================================================
 * 1. Exact Scratch Formula & Width-Bucketing Planner (Host + Android)
 * ========================================================================= */

static inline bool ocr_dsp_mul_ok(size_t a, size_t b, size_t *out) {
    if (a == 0u || b == 0u) { *out = 0u; return true; }
    if (b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool ocr_dsp_add_ok(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline bool ocr_dsp_align128_ok(size_t v, size_t *out) {
    if (v > SIZE_MAX - 127u) return false;
    *out = (v + 127u) & ~(size_t)127u;
    return true;
}

static void ocr_dsp_resolve_stem_c(const uint32_t stem_c_opt[8], uint32_t out_c[8]) {
    static const uint32_t k_def[8] = { 32u, 64u, 96u, 96u, 96u, 128u, 128u, 128u };
    for (uint32_t i = 0u; i < 8u; i++) {
        out_c[i] = (stem_c_opt && stem_c_opt[i] != 0u) ? stem_c_opt[i] : k_def[i];
    }
}

/* Exact 1:1 parity with dsp_img/img_ocr_reader.c:q4_img_ocr_reader_scratch_bytes() */
size_t q4_ocr_dsp_scratch_bytes(uint32_t batch_lines, uint32_t line_height,
                                uint32_t w_pad, uint32_t d_model, uint32_t ffn_dim,
                                const uint32_t stem_c_opt[8]) {
    if (batch_lines == 0u || line_height < 8u || (line_height & 7u) != 0u ||
        w_pad < 4u || (w_pad & 3u) != 0u || d_model == 0u || ffn_dim == 0u) {
        return 0u;
    }
    uint32_t sc[8];
    ocr_dsp_resolve_stem_c(stem_c_opt, sc);

    const uint32_t T  = w_pad >> 2;
    size_t BT = 0u, fdim = 0u;
    const uint32_t h1 = line_height >> 1, w1 = w_pad >> 1;
    const uint32_t h2 = line_height >> 2, w2 = w_pad >> 2;
    const uint32_t h3 = line_height >> 3, w3 = w_pad >> 2;
    if (!ocr_dsp_mul_ok((size_t)batch_lines, (size_t)T, &BT) ||
        !ocr_dsp_mul_ok((size_t)sc[7], (size_t)h3, &fdim)) {
        return 0u;
    }

    size_t bt_d_f = 0u, bt_d_al = 0u, pos_f = 0u, pos_al = 0u, d_f = 0u, d_al = 0u;
    size_t persist = 0u;
    if (!ocr_dsp_mul_ok(BT, (size_t)d_model, &bt_d_f) ||
        !ocr_dsp_mul_ok(bt_d_f, sizeof(float), &bt_d_f) ||
        !ocr_dsp_align128_ok(bt_d_f, &bt_d_al) ||
        !ocr_dsp_mul_ok((size_t)9u, (size_t)d_model, &pos_f) ||
        !ocr_dsp_mul_ok(pos_f, sizeof(float), &pos_f) ||
        !ocr_dsp_align128_ok(pos_f, &pos_al) ||
        !ocr_dsp_mul_ok((size_t)d_model, sizeof(float), &d_f) ||
        !ocr_dsp_align128_ok(d_f, &d_al) ||
        !ocr_dsp_add_ok(bt_d_al, bt_d_al, &persist) ||
        !ocr_dsp_add_ok(persist, pos_al, &persist) ||
        !ocr_dsp_add_ok(persist, d_al, &persist)) {
        return 0u;
    }

    const uint32_t fm_h[8] = { h1, h1, h2, h2, h2, h3, h3, h3 };
    const uint32_t fm_w[8] = { w1, w1, w2, w2, w2, w3, w3, w3 };
    size_t max_fm = 0u;
    for (uint32_t i = 0u; i < 8u; i++) {
        size_t hw = 0u, fm = 0u;
        if (!ocr_dsp_mul_ok((size_t)fm_h[i], (size_t)fm_w[i], &hw) ||
            !ocr_dsp_mul_ok((size_t)sc[i], hw, &fm)) {
            return 0u;
        }
        if (fm > max_fm) max_fm = fm;
    }
    size_t fm_f = 0u, fm_bytes = 0u, two_fm = 0u;
    if (!ocr_dsp_mul_ok(max_fm, sizeof(float), &fm_f) ||
        !ocr_dsp_align128_ok(fm_f, &fm_bytes) ||
        !ocr_dsp_mul_ok(2u, fm_bytes, &two_fm)) {
        return 0u;
    }

    if (sc[0] > UINT32_MAX - 31u) return 0u;
    size_t w0_raw = 0u, w_nhwc_bytes = 0u;
    if (!ocr_dsp_mul_ok((size_t)9u, (size_t)((sc[0] + 31u) & ~31u), &w0_raw) ||
        !ocr_dsp_mul_ok(w0_raw, sizeof(float), &w0_raw) ||
        !ocr_dsp_align128_ok(w0_raw, &w_nhwc_bytes)) {
        return 0u;
    }
    for (uint32_t i = 1u; i < 8u; i++) {
        const uint32_t c_in  = sc[i - 1u];
        const uint32_t c_out = sc[i];
        if (c_out > UINT32_MAX - 63u || c_in > (UINT32_MAX - 127u) / 9u) return 0u;
        const uint32_t n_pad64  = (c_out + 63u) & ~63u;
        const uint32_t k_pad128 = (c_in * 9u + 127u) & ~127u;
        size_t wb = 0u, wb_al = 0u;
        if (!ocr_dsp_mul_ok((size_t)n_pad64, (size_t)k_pad128, &wb) ||
            !ocr_dsp_align128_ok(wb, &wb_al) ||
            !ocr_dsp_add_ok(w_nhwc_bytes, wb_al, &w_nhwc_bytes)) {
            return 0u;
        }
    }
    size_t bt_fd_f = 0u, bt_fd_al = 0u, phase_a = 0u;
    if (!ocr_dsp_mul_ok(BT, fdim, &bt_fd_f) ||
        !ocr_dsp_mul_ok(bt_fd_f, sizeof(float), &bt_fd_f) ||
        !ocr_dsp_align128_ok(bt_fd_f, &bt_fd_al) ||
        !ocr_dsp_add_ok(bt_fd_al, two_fm, &phase_a) ||
        !ocr_dsp_add_ok(phase_a, w_nhwc_bytes, &phase_a)) {
        return 0u;
    }

    size_t qkv_bytes = 0u, ff_raw = 0u, ff_bytes = 0u;
    if (!ocr_dsp_mul_ok(3u, bt_d_al, &qkv_bytes) ||
        !ocr_dsp_mul_ok(BT, (size_t)ffn_dim, &ff_raw) ||
        !ocr_dsp_mul_ok(ff_raw, sizeof(float), &ff_raw) ||
        !ocr_dsp_align128_ok(ff_raw, &ff_bytes)) {
        return 0u;
    }
    const size_t phase_b = (qkv_bytes > ff_bytes) ? qkv_bytes : ff_bytes;
    const size_t peak_ab = (phase_a > phase_b) ? phase_a : phase_b;
    size_t total = 0u;
    if (!ocr_dsp_add_ok(persist, peak_ab, &total) ||
        !ocr_dsp_add_ok(total, 1024u, &total)) {
        return 0u;
    }
    return total;
}

bool q4_ocr_dsp_plan_io_layout(uint32_t batch_lines,
                               uint32_t line_height,
                               uint32_t w_pad,
                               uint32_t d_model,
                               uint32_t ffn_dim,
                               uint32_t n_classes,
                               const uint32_t stem_c_opt[8],
                               q4_ocr_dsp_io_layout_t *out_layout) {
    if (!out_layout) return false;
    memset(out_layout, 0, sizeof(*out_layout));
    if (n_classes == 0u) return false;

    const size_t scr_bytes = q4_ocr_dsp_scratch_bytes(batch_lines, line_height, w_pad,
                                                      d_model, ffn_dim, stem_c_opt);
    if (scr_bytes == 0u) return false;

    const uint32_t T = w_pad >> 2;
    size_t ink_raw = 0u, ink_b = 0u;
    size_t vl_off = 0u, vl_raw = 0u, vl_b = 0u;
    size_t log_off = 0u, log_raw = 0u, log_b = 0u;
    size_t scr_off = 0u, scr_b = 0u, total_need = 0u;

    if (!ocr_dsp_mul_ok((size_t)batch_lines, (size_t)line_height, &ink_raw) ||
        !ocr_dsp_mul_ok(ink_raw, (size_t)w_pad, &ink_raw) ||
        !ocr_dsp_mul_ok(ink_raw, sizeof(float), &ink_raw) ||
        !ocr_dsp_align128_ok(ink_raw, &ink_b) ||
        !ocr_dsp_add_ok(0u, ink_b, &vl_off) ||
        !ocr_dsp_mul_ok((size_t)batch_lines, sizeof(uint32_t), &vl_raw) ||
        !ocr_dsp_align128_ok(vl_raw, &vl_b) ||
        !ocr_dsp_add_ok(vl_off, vl_b, &log_off) ||
        !ocr_dsp_mul_ok((size_t)batch_lines, (size_t)T, &log_raw) ||
        !ocr_dsp_mul_ok(log_raw, (size_t)n_classes, &log_raw) ||
        !ocr_dsp_mul_ok(log_raw, sizeof(float), &log_raw) ||
        !ocr_dsp_align128_ok(log_raw, &log_b) ||
        !ocr_dsp_add_ok(log_off, log_b, &scr_off) ||
        !ocr_dsp_align128_ok(scr_bytes, &scr_b) ||
        !ocr_dsp_add_ok(scr_off, scr_b, &total_need) ||
        !ocr_dsp_add_ok(total_need, 256u, &total_need)) {
        return false;
    }

    out_layout->ink_off    = 0u;
    out_layout->ink_bytes  = ink_b;
    out_layout->vl_off     = vl_off;
    out_layout->vl_bytes   = vl_b;
    out_layout->log_off    = log_off;
    out_layout->log_bytes  = log_b;
    out_layout->scr_off    = scr_off;
    out_layout->scr_bytes  = scr_bytes;
    out_layout->total_need = total_need;
    return true;
}

uint32_t q4_ocr_plan_width_buckets(const uint32_t *widths, uint32_t n_lines,
                                   uint32_t pad_right, uint32_t line_height,
                                   uint32_t d_model, uint32_t ffn_dim,
                                   const uint32_t stem_c_opt[8],
                                   size_t max_scratch_bytes,
                                   uint32_t *out_order,
                                   q4_ocr_width_bucket_t *out_buckets,
                                   uint32_t max_buckets) {
    if (!widths || n_lines == 0u || !out_order || !out_buckets || max_buckets == 0u) {
        return 0u;
    }
    if (max_scratch_bytes == 0u) max_scratch_bytes = Q4_OCR_DSP_MAX_SCRATCH_BYTES;

    uint32_t *pw = (uint32_t *)malloc((size_t)n_lines * sizeof(uint32_t));
    if (!pw) return 0u;

    for (uint32_t i = 0u; i < n_lines; i++) {
        uint64_t w64 = (uint64_t)widths[i] + (uint64_t)pad_right;
        if (w64 < 4ULL) w64 = 4ULL;
        const uint64_t pw64 = ((w64 + 3ULL) / 4ULL) * 4ULL;
        if (pw64 < (uint64_t)widths[i] || pw64 > 16384ULL) {
            free(pw);
            return 0u;
        }
        pw[i] = (uint32_t)pw64;
        out_order[i] = i;
    }

    /* Stable insertion sort ascending by padded width (tie-break original index) */
    for (uint32_t i = 1u; i < n_lines; i++) {
        const uint32_t key = out_order[i];
        const uint32_t kw  = pw[key];
        uint32_t j = i;
        while (j > 0u && pw[out_order[j - 1u]] > kw) {
            out_order[j] = out_order[j - 1u];
            j--;
        }
        out_order[j] = key;
    }

    uint32_t nb = 0u;
    uint32_t pos = 0u;
    const uint32_t k_max_batch = 32u;

    while (pos < n_lines && nb < max_buckets) {
        const uint32_t min_w = pw[out_order[pos]];
        uint32_t end = pos + 1u;
        uint32_t cur_w = min_w;
        size_t   cur_scr = q4_ocr_dsp_scratch_bytes(1u, line_height, cur_w, d_model, ffn_dim, stem_c_opt);
        if (cur_scr == 0u || cur_scr > max_scratch_bytes) {
            free(pw);
            return 0u;
        }

        /* Never bypass hard caps (k_max_batch and max_scratch_bytes) even on is_last_slot (#128).
         * On is_last_slot, only the soft padding-overhead heuristic is relaxed. */
        const bool is_last_slot = (nb + 1u == max_buckets);
        while (end < n_lines) {
            const uint32_t cand_cnt = end - pos + 1u;
            if (cand_cnt > k_max_batch) break;
            const uint32_t cand_w   = pw[out_order[end]];
            const size_t   cand_scr = q4_ocr_dsp_scratch_bytes(cand_cnt, line_height, cand_w,
                                                               d_model, ffn_dim, stem_c_opt);
            if (cand_scr == 0u || cand_scr > max_scratch_bytes) break;
            if (!is_last_slot) {
                /* Avoid padding short captions (>65% overhead and >=128 px gap) to full lines */
                if ((cand_w - min_w) >= 128u && (uint64_t)cand_w * 100u > (uint64_t)min_w * 165u) {
                    break;
                }
            }
            cur_w   = cand_w;
            cur_scr = cand_scr;
            end++;
        }

        out_buckets[nb].start         = pos;
        out_buckets[nb].count         = end - pos;
        out_buckets[nb].w_pad         = cur_w;
        out_buckets[nb].scratch_bytes = cur_scr;
        nb++;
        pos = end;
    }

    free(pw);
    if (pos < n_lines) {
        /* Remaining lines cannot fit within max_buckets without violating k_max_batch/max_scratch_bytes */
        return 0u;
    }
    return nb;
}

/* =========================================================================
 * 2. Shared CLI Argument Parser (used by q4_ocr_cli.c & test_ocr_unit.c)
 * ========================================================================= */

static bool ocr_parse_cli_float(const char *s, float lo, float hi, float *out_v) {
    if (!s || !s[0] || !out_v) return false;
    errno = 0;
    char *endp = NULL;
    const float v = strtof(s, &endp);
    if (errno != 0 || !endp || endp == s || *endp != '\0' || !isfinite(v) || v < lo || v > hi) {
        return false;
    }
    *out_v = v;
    return true;
}

static bool ocr_parse_cli_u32(const char *s, uint32_t lo, uint32_t hi, uint32_t *out_v) {
    if (!s || !s[0] || !out_v) return false;
    errno = 0;
    char *endp = NULL;
    const long v = strtol(s, &endp, 10);
    if (errno != 0 || !endp || endp == s || *endp != '\0' || v < (long)lo || v > (long)hi) {
        return false;
    }
    *out_v = (uint32_t)v;
    return true;
}

static bool ocr_parse_cli_wxh(const char *s, uint32_t lo, uint32_t hi,
                              uint32_t *out_w, uint32_t *out_h) {
    if (!s || !s[0] || !out_w || !out_h) return false;
    const char *sep = strchr(s, 'x');
    if (!sep) sep = strchr(s, 'X');
    if (!sep || sep == s || sep[1] == '\0') return false;
    const size_t wlen = (size_t)(sep - s);
    if (wlen >= 16u) return false;
    char wbuf[16];
    memcpy(wbuf, s, wlen);
    wbuf[wlen] = '\0';
    uint32_t w = 0u, h = 0u;
    if (!ocr_parse_cli_u32(wbuf, lo, hi, &w) || !ocr_parse_cli_u32(sep + 1, lo, hi, &h)) {
        return false;
    }
    *out_w = w;
    *out_h = h;
    return true;
}

int q4_ocr_parse_cli_args(int argc, char **argv, q4_ocr_cli_cfg_t *out_cfg) {
    if (!out_cfg) return Q4_OCR_ERR_ARG;
    memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->threads           = 4;
    out_cfg->runs              = 1;
    out_cfg->auto_orient       = true;
    out_cfg->dsp_mode          = Q4_OCR_DSP_AUTO;
    out_cfg->dsp_min_lines     = Q4_OCR_DSP_DEFAULT_MIN_LINES;
    out_cfg->dsp_use_fp16_attn = false;
    out_cfg->enable_charlm     = false;
    out_cfg->charlm_path       = NULL;
    out_cfg->charlm_alpha      = Q4_OCR_CHARLM6_DEFAULT_ALPHA;
    out_cfg->charlm_beta       = Q4_OCR_CHARLM6_DEFAULT_BETA;
    out_cfg->charlm_beam_width = Q4_OCR_CHARLM6_DEFAULT_BEAM;
    out_cfg->charlm_top_k      = Q4_OCR_CHARLM6_DEFAULT_TOPK;
    out_cfg->charlm_always     = false;
    out_cfg->tile_mushaf       = false;
    out_cfg->auto_tile         = true;
    out_cfg->max_tokens        = 1024u;
    out_cfg->verify_crc32      = false;
    out_cfg->bench_mode        = false;
    out_cfg->rgba_width        = 0u;
    out_cfg->rgba_height       = 0u;
    out_cfg->max_pixels        = 0u;
    out_cfg->max_ctx           = 0u;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--model") == 0 && i + 1 < argc) {
            out_cfg->model_path = argv[++i];
        } else if (strcmp(a, "--image") == 0 && i + 1 < argc) {
            out_cfg->image_path = argv[++i];
        } else if (strcmp(a, "--threads") == 0 && i + 1 < argc) {
            out_cfg->threads = (int32_t)atoi(argv[++i]);
        } else if (strcmp(a, "--runs") == 0 && i + 1 < argc) {
            out_cfg->runs = (int32_t)atoi(argv[++i]);
            if (out_cfg->runs < 1) out_cfg->runs = 1;
        } else if (strcmp(a, "--line") == 0) {
            out_cfg->line_mode = true;
        } else if (strcmp(a, "--no-orient") == 0) {
            out_cfg->auto_orient = false;
        } else if (strcmp(a, "--json") == 0) {
            out_cfg->json_out = true;
        } else if (strcmp(a, "--dsp") == 0) {
            out_cfg->dsp_mode = Q4_OCR_DSP_ON;
        } else if (strcmp(a, "--no-dsp") == 0) {
            out_cfg->dsp_mode = Q4_OCR_DSP_OFF;
        } else if (strcmp(a, "--dsp-min-lines") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 1) v = 1;
            out_cfg->dsp_min_lines = (uint32_t)v;
        } else if (strcmp(a, "--dsp-fp16") == 0) {
            out_cfg->dsp_use_fp16_attn = true;
        } else if (strcmp(a, "--dsp-lib-dir") == 0 && i + 1 < argc) {
            out_cfg->dsp_lib_dir = argv[++i];
        } else if (strcmp(a, "--uthmani-to-imlai") == 0) {
            out_cfg->normalize_uthmani = true;
        } else if (strcmp(a, "--pdf-out") == 0 && i + 1 < argc) {
            out_cfg->pdf_out_path = argv[++i];
        } else if (strcmp(a, "--charlm") == 0) {
            out_cfg->enable_charlm = true;
        } else if (strcmp(a, "--charlm-always") == 0) {
            out_cfg->enable_charlm = true;
            out_cfg->charlm_always = true;
        } else if (strcmp(a, "--charlm-path") == 0 && i + 1 < argc) {
            out_cfg->charlm_path   = argv[++i];
            out_cfg->enable_charlm = true;
        } else if (strcmp(a, "--charlm-alpha") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_float(argv[++i], 0.0f, 10.0f, &out_cfg->charlm_alpha)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--charlm-beta") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_float(argv[++i], -10.0f, 10.0f, &out_cfg->charlm_beta)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--charlm-beam") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 1u, Q4_OCR_CHARLM6_MAX_BEAM, &out_cfg->charlm_beam_width)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--charlm-topk") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 1u, Q4_OCR_CHARLM6_MAX_TOPK, &out_cfg->charlm_top_k)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--tile-mushaf") == 0) {
            out_cfg->tile_mushaf = true;
        } else if (strcmp(a, "--auto-tile") == 0) {
            out_cfg->auto_tile = true;
        } else if (strcmp(a, "--no-auto-tile") == 0) {
            out_cfg->auto_tile = false;
        } else if (strcmp(a, "--max-tokens") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 1u, 32768u, &out_cfg->max_tokens)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--verify-crc32") == 0) {
            out_cfg->verify_crc32 = true;
        } else if (strcmp(a, "--bench") == 0) {
            out_cfg->bench_mode = true;
        } else if (strcmp(a, "--rgba-size") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_wxh(argv[++i], 1u, 8192u,
                                   &out_cfg->rgba_width, &out_cfg->rgba_height)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--width") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 1u, 8192u, &out_cfg->rgba_width)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--height") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 1u, 8192u, &out_cfg->rgba_height)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--max-pixels") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 64u, 33554432u, &out_cfg->max_pixels)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--max-ctx") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 16u, 32768u, &out_cfg->max_ctx)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            out_cfg->show_help = true;
            return Q4_OCR_OK;
        } else {
            return Q4_OCR_ERR_ARG;
        }
    }
    return Q4_OCR_OK;
}

void q4_ocr_resolve_jni_opts(int32_t num_threads,
                             const char *dsp_lib_dir_opt,
                             bool explicit_ex,
                             q4_ocr_opts_t *out_opts) {
    if (!out_opts) return;
    q4_ocr_opts_default(out_opts);
    out_opts->num_threads = num_threads;

    if (explicit_ex) {
        if (dsp_lib_dir_opt && dsp_lib_dir_opt[0]) {
            out_opts->dsp_mode    = Q4_OCR_DSP_AUTO;
            out_opts->dsp_lib_dir = dsp_lib_dir_opt;
        } else {
            /* Explicit empty/NULL dspLibDir in nativeInitEx opts into CPU-only mode */
            out_opts->dsp_mode    = Q4_OCR_DSP_OFF;
            out_opts->dsp_lib_dir = NULL;
        }
    } else {
        /* Legacy frozen nativeInit(path, numThreads): honor optional env opt-in/override
         * and fail closed to ARM64 I8MM/SDOT CPU if CDSP/VTCM or skel is unavailable. */
        const char *env_dir = getenv("HARMONY_OCR_DSP_LIB_DIR");
        if (env_dir && env_dir[0]) {
            out_opts->dsp_lib_dir = env_dir;
            out_opts->dsp_mode    = Q4_OCR_DSP_AUTO;
        }
    }

    const char *env_mode = getenv("HARMONY_OCR_DSP_MODE");
    if (env_mode && env_mode[0]) {
        if (strcmp(env_mode, "off") == 0 || strcmp(env_mode, "0") == 0) {
            out_opts->dsp_mode = Q4_OCR_DSP_OFF;
        } else if (strcmp(env_mode, "on") == 0 || strcmp(env_mode, "1") == 0) {
            out_opts->dsp_mode = Q4_OCR_DSP_ON;
        } else if (strcmp(env_mode, "auto") == 0) {
            out_opts->dsp_mode = Q4_OCR_DSP_AUTO;
        }
    }

    const char *env_min = getenv("HARMONY_OCR_DSP_MIN_LINES");
    if (env_min && env_min[0]) {
        int v = atoi(env_min);
        if (v >= 1 && v <= 256) out_opts->dsp_min_lines = (uint32_t)v;
    }
}

/* =========================================================================
 * 3. Hexagon Arch Policy, Non-Latching DSP Library Path & FastRPC dlopen Shim
 * ========================================================================= */

static pthread_mutex_t g_ocr_dsp_env_mu      = PTHREAD_MUTEX_INITIALIZER;
static bool            g_ocr_dsp_has_sys_dir = false;
static bool            g_ocr_dsp_has_app_dir = false;
static char            g_ocr_dsp_app_dir[512];

static bool ocr_dsp_path_contains_entry(const char *list, const char *entry) {
    if (!list || !list[0] || !entry || !entry[0]) return false;
    const size_t elen = strlen(entry);
    const char *p = list;
    while (*p) {
        const char *sep = strchr(p, ';');
        const size_t tlen = sep ? (size_t)(sep - p) : strlen(p);
        if (tlen == elen && memcmp(p, entry, elen) == 0) return true;
        if (!sep) break;
        p = sep + 1;
    }
    return false;
}

static void ocr_prepend_dsp_env_var(const char *var, const char *dir, const char *fallback) {
    const char *cur = getenv(var);
    char buf[1024];
    if (dir && dir[0]) {
        if (cur && cur[0]) {
            if (ocr_dsp_path_contains_entry(cur, dir)) return; /* already present; avoid mutating environ */
            snprintf(buf, sizeof(buf), "%s;%s", dir, cur);
        } else {
            snprintf(buf, sizeof(buf), "%s;%s", dir, fallback);
        }
        (void)setenv(var, buf, 1);
    } else if (!cur || !cur[0]) {
        (void)setenv(var, fallback, 0);
    }
}

void q4_ocr_dsp_configure_paths(const char *dsp_lib_dir) {
    const char *sys_paths = "/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp";
    const bool has_new_app = (dsp_lib_dir && dsp_lib_dir[0] != '\0');
    pthread_mutex_lock(&g_ocr_dsp_env_mu);
    const bool need_sys = !g_ocr_dsp_has_sys_dir;
    const bool need_app = has_new_app &&
                          (!g_ocr_dsp_has_app_dir || strcmp(g_ocr_dsp_app_dir, dsp_lib_dir) != 0);
    if (need_sys || need_app) {
        char saved_cdsp[1024];
        char saved_adsp[1024];
        saved_cdsp[0] = '\0';
        saved_adsp[0] = '\0';
        const char *cur_cdsp = getenv("CDSP_LIBRARY_PATH");
        if (cur_cdsp && cur_cdsp[0]) snprintf(saved_cdsp, sizeof(saved_cdsp), "%s", cur_cdsp);
        const char *cur_adsp = getenv("ADSP_LIBRARY_PATH");
        if (cur_adsp && cur_adsp[0]) snprintf(saved_adsp, sizeof(saved_adsp), "%s", cur_adsp);
        const char *fb_cdsp = saved_adsp[0] ? saved_adsp : sys_paths;
        const char *fb_adsp = saved_cdsp[0] ? saved_cdsp : sys_paths;
        const char *dir = has_new_app ? dsp_lib_dir : NULL;
        ocr_prepend_dsp_env_var("CDSP_LIBRARY_PATH", dir, fb_cdsp);
        ocr_prepend_dsp_env_var("ADSP_LIBRARY_PATH", dir, fb_adsp);
        g_ocr_dsp_has_sys_dir = true;
        if (has_new_app) {
            snprintf(g_ocr_dsp_app_dir, sizeof(g_ocr_dsp_app_dir), "%s", dsp_lib_dir);
            g_ocr_dsp_has_app_dir = true;
        }
    }
    pthread_mutex_unlock(&g_ocr_dsp_env_mu);
}

uint32_t q4_ocr_dsp_normalize_arch_hex(uint32_t arch_raw) {
    if (arch_raw == 0u) return 0u;
    if (arch_raw < 96u) {
        /* Plain decimal Hexagon arch revision (e.g. 73, 75, 79, 81, 83, 85) -> BCD hex */
        return ((arch_raw / 10u) << 4u) | (arch_raw % 10u);
    }
    /* FastRPC BCD/hex ARCH_VER (e.g. 0x60, 0x73/0x8073, 0x79/0x8079, 0x81/0x8081, 0x85/0x8085) */
    return arch_raw & 0xFFu;
}

bool q4_ocr_dsp_arch_supported(uint32_t arch_raw) {
    if (arch_raw == 0u) return true; /* unknown pre-probe: defer to skel get_caps */
    const uint32_t hex = q4_ocr_dsp_normalize_arch_hex(arch_raw);
    return (hex >= 0x79u);
}

const char *q4_ocr_dsp_arch_backend_label(uint32_t arch_raw) {
    const uint32_t hex = q4_ocr_dsp_normalize_arch_hex(arch_raw);
    if (hex >= 0x85u) return "hexagon_v85_hmx";
    if (hex >= 0x81u) return "hexagon_v81_hmx";
    return "hexagon_v79_hmx";
}

size_t q4_ocr_dsp_select_uris(uint32_t probed_arch, const char *out_uris[4]) {
    static const char k_uri_v85[] =
        "file:///libq4_img_skel_v85.so?q4_img_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    static const char k_uri_v81[] =
        "file:///libq4_img_skel.so?q4_img_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    static const char k_uri_v79[] =
        "file:///libq4_img_skel_v79.so?q4_img_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    static const char k_uri_def[] =
        "file:///libq4_img_skel.so?q4_img_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    if (!out_uris) return 0u;
    const uint32_t hex = q4_ocr_dsp_normalize_arch_hex(probed_arch);
    if (hex != 0u && hex < 0x79u) return 0u;

    if (hex >= 0x85u) {
        out_uris[0] = k_uri_v85;
        out_uris[1] = k_uri_v81;
        out_uris[2] = k_uri_def;
        return 3u;
    }
    if (hex == 0x79u) {
        out_uris[0] = k_uri_v79;
        out_uris[1] = k_uri_v81;
        out_uris[2] = k_uri_def;
        return 3u;
    }
    if (hex >= 0x81u) {
        out_uris[0] = k_uri_v81;
        out_uris[1] = k_uri_v79;
        out_uris[2] = k_uri_def;
        return 3u;
    }
    out_uris[0] = k_uri_v81;
    out_uris[1] = k_uri_v79;
    out_uris[2] = k_uri_v85;
    out_uris[3] = k_uri_def;
    return 4u;
}

/* =========================================================================
 * 4. Pure-CPU Execution Context & Deterministic Mock Hook
 *    (Hexagon DSP OCR reader offload removed in Harmony v5.0; Waraqa runs
 *     pure ARM64 I8MM/SDOT CPU.)
 * ========================================================================= */

struct q4_ocr_dsp_ctx {
    q4_ocr_opts_t      opts;
    char              *dsp_lib_dir_copy;
    char               backend_name[32];
    bool               init_attempted;
    bool               ready;
    bool               use_fp16_attn;

    /* Host unit-test mock runner (NULL in production) */
    q4_ocr_dsp_mock_fn mock_fn;
    void              *mock_ctx;
    float             *mock_ink;
    size_t             mock_ink_cap;
    float             *mock_logits;
    size_t             mock_logits_cap;
    uint32_t           mock_line_height;
    uint32_t           mock_n_classes;
};

static bool ocr_model_dsp_compatible(const q4_ocr_dsp_model_view_t *m) {
    if (!m) return false;
    if (m->line_height < 8u || (m->line_height & 7u) != 0u) return false;
    if (m->d_model == 0u || (m->d_model & 127u) != 0u) return false;
    if (m->n_heads == 0u || (m->d_model % m->n_heads) != 0u) return false;
    const uint32_t hd = m->d_model / m->n_heads;
    if (hd != 64u && hd != 128u) return false;
    if (m->n_layers == 0u || m->n_layers > Q4_OCR_DSP_MAX_LAYERS) return false;
    if (m->ffn_dim == 0u || (m->ffn_dim & 63u) != 0u) return false;
    if (m->n_classes == 0u) return false;
    if (m->stem_c[4] != m->stem_c[2] || m->stem_c[7] != m->stem_c[5]) return false;
    if (!m->stem0_w || !m->pos_w_9c || !m->layers) return false;
    for (uint32_t i = 1u; i < 8u; i++) {
        if (!m->stem_q_w[i] || !m->stem_q_sc[i]) return false;
    }
    return true;
}

q4_ocr_dsp_ctx_t *q4_ocr_dsp_create(const q4_ocr_opts_t *opts) {
    q4_ocr_dsp_ctx_t *dsp = (q4_ocr_dsp_ctx_t *)calloc(1u, sizeof(*dsp));
    if (!dsp) return NULL;
    if (opts) {
        dsp->opts = *opts;
    } else {
        q4_ocr_opts_default(&dsp->opts);
    }
    dsp->use_fp16_attn = dsp->opts.dsp_use_fp16_attn;
    if (dsp->opts.dsp_lib_dir && dsp->opts.dsp_lib_dir[0]) {
        const size_t n = strlen(dsp->opts.dsp_lib_dir);
        dsp->dsp_lib_dir_copy = (char *)malloc(n + 1u);
        if (!dsp->dsp_lib_dir_copy) {
            free(dsp);
            return NULL;
        }
        memcpy(dsp->dsp_lib_dir_copy, dsp->opts.dsp_lib_dir, n + 1u);
        dsp->opts.dsp_lib_dir = dsp->dsp_lib_dir_copy;
    } else {
        dsp->opts.dsp_lib_dir = NULL;
    }
    snprintf(dsp->backend_name, sizeof(dsp->backend_name), "cpu_scalar");
    return dsp;
}

void q4_ocr_dsp_destroy(q4_ocr_dsp_ctx_t *dsp) {
    if (!dsp) return;
    free(dsp->mock_ink);
    free(dsp->mock_logits);
    free(dsp->dsp_lib_dir_copy);
    free(dsp);
}

void q4_ocr_dsp_set_mock(q4_ocr_dsp_ctx_t *dsp,
                         q4_ocr_dsp_mock_fn fn,
                         void *ctx,
                         const char *mock_backend_name) {
    if (!dsp) return;
    dsp->mock_fn  = fn;
    dsp->mock_ctx = ctx;
    if (fn) {
        snprintf(dsp->backend_name, sizeof(dsp->backend_name), "%s",
                 (mock_backend_name && mock_backend_name[0]) ? mock_backend_name : "hexagon_mock_hmx");
    }
}

const char *q4_ocr_dsp_backend_name(const q4_ocr_dsp_ctx_t *dsp) {
    return (dsp && dsp->backend_name[0]) ? dsp->backend_name : "cpu_scalar";
}

bool q4_ocr_dsp_prepare(q4_ocr_dsp_ctx_t *dsp, const q4_ocr_dsp_model_view_t *model) {
    if (!dsp || !model || dsp->opts.dsp_mode == Q4_OCR_DSP_OFF) return false;
    if (!ocr_model_dsp_compatible(model)) return false;

    if (dsp->mock_fn) {
        dsp->mock_line_height = model->line_height;
        dsp->mock_n_classes   = model->n_classes;
        return true;
    }

    dsp->init_attempted = true;
    return false;
}

int q4_ocr_dsp_run_bucket(q4_ocr_dsp_ctx_t *dsp,
                          float *const *inks,
                          const uint32_t *widths,
                          const uint32_t *bucket_ids,
                          uint32_t batch_lines,
                          uint32_t w_pad,
                          const float **out_logits,
                          uint32_t *out_valid_lens,
                          uint64_t *out_pcycles) {
    if (out_logits)  *out_logits  = NULL;
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!dsp || !inks || !widths || !bucket_ids || !out_logits || !out_valid_lens ||
        batch_lines == 0u || w_pad < 4u || (w_pad & 3u) != 0u) {
        return Q4_OCR_ERR_ARG;
    }

    const uint32_t T = w_pad >> 2;
    for (uint32_t b = 0u; b < batch_lines; b++) {
        uint32_t vl = (widths[bucket_ids[b]] + 3u) / 4u;
        if (vl == 0u) vl = 1u;
        if (vl > T)   vl = T;
        out_valid_lens[b] = vl;
    }

    /* Host unit-test mock execution path */
    if (dsp->mock_fn) {
        const uint32_t H  = dsp->mock_line_height;
        const uint32_t NC = dsp->mock_n_classes;
        const size_t ink_elems = (size_t)batch_lines * H * w_pad;
        const size_t log_elems = (size_t)batch_lines * T * NC;
        if (ink_elems > dsp->mock_ink_cap) {
            float *ni = (float *)realloc(dsp->mock_ink, ink_elems * sizeof(float));
            if (!ni) return Q4_OCR_ERR_OOM;
            dsp->mock_ink     = ni;
            dsp->mock_ink_cap = ink_elems;
        }
        if (log_elems > dsp->mock_logits_cap) {
            float *nl = (float *)realloc(dsp->mock_logits, log_elems * sizeof(float));
            if (!nl) return Q4_OCR_ERR_OOM;
            dsp->mock_logits     = nl;
            dsp->mock_logits_cap = log_elems;
        }
        memset(dsp->mock_ink, 0, ink_elems * sizeof(float));
        for (uint32_t b = 0u; b < batch_lines; b++) {
            const uint32_t id = bucket_ids[b];
            const uint32_t w  = (widths[id] < w_pad) ? widths[id] : w_pad;
            float *dst_b = dsp->mock_ink + (size_t)b * H * w_pad;
            for (uint32_t y = 0u; y < H; y++) {
                memcpy(dst_b + (size_t)y * w_pad, inks[id] + (size_t)y * widths[id],
                       (size_t)w * sizeof(float));
            }
        }
        uint64_t pc = 0ULL;
        int rc = dsp->mock_fn(dsp->mock_ctx, dsp->mock_ink, out_valid_lens,
                              batch_lines, H, w_pad, NC, dsp->mock_logits, &pc);
        if (rc != Q4_OCR_OK) return rc;
        *out_logits = dsp->mock_logits;
        if (out_pcycles) *out_pcycles = pc;
        return Q4_OCR_OK;
    }

    return Q4_OCR_ERR_UNSUP;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
