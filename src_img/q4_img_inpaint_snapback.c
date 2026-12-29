/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_inpaint_snapback.c — Clean-Room Zero-Mask Background Pixel Lock (Snapback),
 *                             Pixel-Masked Inpainting (--canvas/--mask/--denoise/
 *                             --diff-diffusion), and --facefix Localized Face-Crop Refine
 */

#define _GNU_SOURCE
#include "q4_img_inpaint_snapback.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static bool inp_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool inp_dims_valid(uint32_t w, uint32_t h) {
    return (w > 0u && h > 0u && w <= Q4_IMG_INPAINT_MAX_DIM && h <= Q4_IMG_INPAINT_MAX_DIM);
}

static inline float inp_clamp01(float v) {
    if (!isfinite(v) || v <= 0.0f) return 0.0f;
    if (v >= 1.0f) return 1.0f;
    return v;
}

static inline uint8_t inp_round_u8(float v) {
    if (!isfinite(v) || v <= 0.0f) return 0u;
    if (v >= 255.0f) return 255u;
    return (uint8_t)(v + 0.5f);
}

void q4_img_inpaint_cfg_default(q4_img_inpaint_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->denoise_strength  = 1.0f;
    cfg->diff_diffusion    = false;
    cfg->diff_soft_band    = 0.0f;
    cfg->feather_radius_px = 0u;
    cfg->feather_mode      = Q4_IMG_FEATHER_INWARD_LOCK;
    cfg->invert_mask       = false;
    cfg->strict_zero_lock  = true;
}

void q4_img_facefix_cfg_default(q4_img_facefix_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->refine_size      = 512u;
    cfg->pad_ratio        = 0.45f;
    cfg->denoise_strength = 0.40f;
    cfg->feather_frac     = 0.18f;
    cfg->max_faces        = 4u;
    cfg->min_face_px      = 32u;
}

/* =========================================================================
 * 1. Mask Conversion & Exact O(W*H) Euclidean Inward / Symmetric Feathering
 * ========================================================================= */

int q4_img_inpaint_rgba_to_mask_u8(const uint8_t *src_img,
                                   uint32_t channels,
                                   uint32_t width,
                                   uint32_t height,
                                   bool invert_mask,
                                   uint8_t *out_mask_u8) {
    if (!src_img || !out_mask_u8 || !inp_dims_valid(width, height) ||
        (channels != 1u && channels != 3u && channels != 4u)) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t n_px = (size_t)width * (size_t)height;
    for (size_t p = 0u; p < n_px; p++) {
        uint8_t m = 0u;
        if (channels == 1u) {
            m = src_img[p];
        } else {
            const uint8_t r = src_img[p * channels + 0u];
            const uint8_t g = src_img[p * channels + 1u];
            const uint8_t b = src_img[p * channels + 2u];
            const uint32_t luma = (77u * (uint32_t)r + 150u * (uint32_t)g + 29u * (uint32_t)b + 128u) >> 8u;
            if (channels == 4u) {
                const uint32_t a = (uint32_t)src_img[p * 4u + 3u];
                m = (uint8_t)((luma * a + 127u) / 255u);
            } else {
                m = (uint8_t)((luma > 255u) ? 255u : luma);
            }
        }
        out_mask_u8[p] = invert_mask ? (uint8_t)(255u - m) : m;
    }
    return Q4_IMG_OK;
}

/* Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012,
 * lower envelope of parabolas in O(N)). */
static void edt_1d(const float *f, uint32_t n, float *d, int32_t *v, float *z) {
    if (n == 0u) return;
    int32_t k = 0;
    const int32_t n_i = (int32_t)n;
    v[0] = 0;
    z[0] = -1e20f;
    z[1] =  1e20f;
    for (uint32_t q = 1u; q < n; q++) {
        const float fq = f[q];
        const float qf = (float)q;
        float s = 0.0f;
        for (;;) {
            const int32_t vk = v[k];
            const float   vf = (float)vk;
            const float   den = 2.0f * (qf - vf);
            s = ((fq + qf * qf) - (f[vk] + vf * vf)) / den;
            if (s <= z[k] && k > 0) {
                k--;
            } else {
                break;
            }
        }
        if (k + 1 >= n_i) break;
        k++;
        v[k]     = (int32_t)q;
        z[k]     = s;
        z[k + 1] = 1e20f;
    }
    const int32_t k_max = k;
    k = 0;
    for (uint32_t q = 0u; q < n; q++) {
        const float qf = (float)q;
        while (k < k_max && z[k + 1] < qf) k++;
        const int32_t vk = v[k];
        if (vk >= 0 && vk < n_i) {
            const float diff = qf - (float)vk;
            d[q] = diff * diff + f[vk];
        } else {
            d[q] = f[q];
        }
    }
}

static int box_blur_1d_pass(const float *src,
                            float *dst,
                            uint32_t width,
                            uint32_t height,
                            uint32_t radius) {
    if (!inp_dims_valid(width, height)) return Q4_IMG_ERR_ARG;
    const size_t n_px = (size_t)width * (size_t)height;
    double *pref_w = (double *)calloc((size_t)width + 1u, sizeof(double));
    double *pref_h = (double *)calloc((size_t)height + 1u, sizeof(double));
    float  *tmp    = (float  *)calloc(n_px, sizeof(float));
    if (!pref_w || !pref_h || !tmp) {
        free(pref_w);
        free(pref_h);
        free(tmp);
        return Q4_IMG_ERR_OOM;
    }

    /* Horizontal pass */
    for (uint32_t y = 0u; y < height; y++) {
        const size_t row_off = (size_t)y * width;
        if (row_off + width > n_px) break;
        const float *srow = src + row_off;
        float       *drow = tmp + row_off;
        pref_w[0] = 0.0;
        for (uint32_t x = 0u; x < width; x++) pref_w[x + 1u] = pref_w[x] + (double)srow[x];
        for (uint32_t x = 0u; x < width; x++) {
            const uint32_t x0 = (x > radius) ? (x - radius) : 0u;
            const uint32_t x1 = (x + radius + 1u < width) ? (x + radius + 1u) : width;
            drow[x] = (float)((pref_w[x1] - pref_w[x0]) / (double)(x1 - x0));
        }
    }

    /* Vertical pass */
    for (uint32_t x = 0u; x < width; x++) {
        pref_h[0] = 0.0;
        for (uint32_t y = 0u; y < height; y++) {
            const size_t idx = (size_t)y * width + x;
            if (idx >= n_px) break;
            pref_h[y + 1u] = pref_h[y] + (double)tmp[idx];
        }
        for (uint32_t y = 0u; y < height; y++) {
            const size_t idx = (size_t)y * width + x;
            if (idx >= n_px) break;
            const uint32_t y0 = (y > radius) ? (y - radius) : 0u;
            const uint32_t y1 = (y + radius + 1u < height) ? (y + radius + 1u) : height;
            dst[idx] = (float)((pref_h[y1] - pref_h[y0]) / (double)(y1 - y0));
        }
    }

    free(pref_w);
    free(pref_h);
    free(tmp);
    return Q4_IMG_OK;
}

int q4_img_inpaint_build_soft_mask(const uint8_t *raw_mask_u8,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t feather_radius_px,
                                   q4_img_inpaint_feather_mode_t mode,
                                   float *out_alpha_f32) {
    if (!raw_mask_u8 || !out_alpha_f32 || !inp_dims_valid(width, height) ||
        feather_radius_px > Q4_IMG_INPAINT_MAX_FEATHER_PX) {
        return Q4_IMG_ERR_ARG;
    }

    const size_t n_px = (size_t)width * (size_t)height;
    if (feather_radius_px == 0u) {
        for (size_t p = 0u; p < n_px; p++) {
            out_alpha_f32[p] = (float)raw_mask_u8[p] * (1.0f / 255.0f);
        }
        return Q4_IMG_OK;
    }

    if (mode == Q4_IMG_FEATHER_SYMMETRIC) {
        float *buf_a = (float *)malloc(n_px * sizeof(float));
        if (!buf_a) return Q4_IMG_ERR_OOM;
        for (size_t p = 0u; p < n_px; p++) {
            buf_a[p] = (float)raw_mask_u8[p] * (1.0f / 255.0f);
        }
        /* Two iterated separable box passes -> smooth quasi-Gaussian feather */
        const uint32_t r_pass = (feather_radius_px + 1u) / 2u;
        int rc = box_blur_1d_pass(buf_a, out_alpha_f32, width, height, r_pass);
        if (rc == Q4_IMG_OK) {
            rc = box_blur_1d_pass(out_alpha_f32, buf_a, width, height, r_pass);
        }
        if (rc == Q4_IMG_OK) {
            for (size_t p = 0u; p < n_px; p++) {
                float a = inp_clamp01(buf_a[p]);
                out_alpha_f32[p] = (a < 1e-6f) ? 0.0f : a;
            }
        }
        free(buf_a);
        return rc;
    }

    /* Q4_IMG_FEATHER_INWARD_LOCK: Exact 2D Euclidean distance transform to nearest
     * raw_mask == 0 pixel; guarantees alpha == 0.0f on 100% of raw_mask == 0 pixels! */
    const uint32_t max_dim = (width > height) ? width : height;
    float   *grid = (float   *)malloc(n_px * sizeof(float));
    float   *f_in = (float   *)malloc((size_t)max_dim * sizeof(float));
    float   *d_ou = (float   *)malloc((size_t)max_dim * sizeof(float));
    int32_t *v_wk = (int32_t *)malloc((size_t)max_dim * sizeof(int32_t));
    float   *z_wk = (float   *)malloc(((size_t)max_dim + 1u) * sizeof(float));
    if (!grid || !f_in || !d_ou || !v_wk || !z_wk) {
        free(grid); free(f_in); free(d_ou); free(v_wk); free(z_wk);
        return Q4_IMG_ERR_OOM;
    }

    const float inf_dist = 1e12f;
    bool any_zero = false;
    for (size_t p = 0u; p < n_px; p++) {
        if (raw_mask_u8[p] == 0u) {
            grid[p]  = 0.0f;
            any_zero = true;
        } else {
            grid[p]  = inf_dist;
        }
    }

    if (!any_zero) {
        /* Full-image mask (no locked background pixels): preserve raw mask verbatim */
        for (size_t p = 0u; p < n_px; p++) {
            out_alpha_f32[p] = (float)raw_mask_u8[p] * (1.0f / 255.0f);
        }
        free(grid); free(f_in); free(d_ou); free(v_wk); free(z_wk);
        return Q4_IMG_OK;
    }

    /* Column pass */
    for (uint32_t x = 0u; x < width; x++) {
        for (uint32_t y = 0u; y < height && y < max_dim; y++) {
            const size_t gi = (size_t)y * width + x;
            f_in[y] = (gi < n_px) ? grid[gi] : inf_dist;
        }
        edt_1d(f_in, height, d_ou, v_wk, z_wk);
        for (uint32_t y = 0u; y < height && y < max_dim; y++) {
            const size_t gi = (size_t)y * width + x;
            if (gi < n_px) grid[gi] = d_ou[y];
        }
    }
    /* Row pass */
    for (uint32_t y = 0u; y < height; y++) {
        const size_t row_off = (size_t)y * width;
        if (row_off + width > n_px) break;
        float *row = grid + row_off;
        edt_1d(row, width, d_ou, v_wk, z_wk);
        memcpy(row, d_ou, (size_t)width * sizeof(float));
    }

    const float inv_r = 1.0f / (float)feather_radius_px;
    const float pi_f  = 3.14159265358979323846f;
    for (size_t p = 0u; p < n_px; p++) {
        if (raw_mask_u8[p] == 0u) {
            out_alpha_f32[p] = 0.0f;
        } else {
            const float base = (float)raw_mask_u8[p] * (1.0f / 255.0f);
            const float dist = sqrtf(grid[p] > 0.0f ? grid[p] : 0.0f);
            float ramp = 1.0f;
            if (dist < (float)feather_radius_px) {
                const float t = dist * inv_r;
                ramp = 0.5f - 0.5f * cosf(pi_f * t);
            }
            out_alpha_f32[p] = inp_clamp01(base * ramp);
        }
    }

    free(grid); free(f_in); free(d_ou); free(v_wk); free(z_wk);
    return Q4_IMG_OK;
}

int q4_img_inpaint_downsample_mask_to_latent(const float *pixel_alpha_f32,
                                             uint32_t img_w,
                                             uint32_t img_h,
                                             uint32_t patch_px,
                                             bool max_pool,
                                             float *out_latent_mask) {
    if (!pixel_alpha_f32 || !out_latent_mask || !inp_dims_valid(img_w, img_h) ||
        patch_px == 0u || (img_w % patch_px) != 0u || (img_h % patch_px) != 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t w_lat = img_w / patch_px;
    const uint32_t h_lat = img_h / patch_px;
    const float inv_area = 1.0f / (float)((size_t)patch_px * (size_t)patch_px);

    for (uint32_t ly = 0u; ly < h_lat; ly++) {
        for (uint32_t lx = 0u; lx < w_lat; lx++) {
            float acc = 0.0f;
            float mx  = 0.0f;
            for (uint32_t dy = 0u; dy < patch_px; dy++) {
                const float *row = pixel_alpha_f32 + (size_t)(ly * patch_px + dy) * img_w + (size_t)lx * patch_px;
                for (uint32_t dx = 0u; dx < patch_px; dx++) {
                    const float a = inp_clamp01(row[dx]);
                    acc += a;
                    if (a > mx) mx = a;
                }
            }
            out_latent_mask[(size_t)ly * w_lat + lx] = max_pool ? mx : inp_clamp01(acc * inv_area);
        }
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 2. FlowMatch Partial-Denoise Schedule & Differential Diffusion Latent Lock
 * ========================================================================= */

int q4_img_inpaint_plan_denoise_schedule(const q4_img_sched_state_t *full_sched,
                                         float denoise_strength,
                                         q4_img_inpaint_sched_plan_t *out_plan) {
    if (!full_sched || !out_plan || !isfinite(denoise_strength) ||
        denoise_strength <= 0.0f || denoise_strength > 1.0f) {
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t full_n = (full_sched->active_steps > 0u && full_sched->active_steps <= 64u)
                          ? full_sched->active_steps
                          : full_sched->cfg.num_steps;
    if (full_n == 0u || full_n > 64u) return Q4_IMG_ERR_ARG;

    memset(out_plan, 0, sizeof(*out_plan));

    /* Plan active step count in unshifted linear time/step space (matching
     * Diffusers FluxInpaintPipeline / SDEdit): exp(mu)-shifted sigmas for
     * FLUX.2-klein-4B (e.g. [1.0, 0.958, 0.883, 0.716] at 512px or
     * [1.0, 0.968, 0.910, 0.771] at 1024px) are steeply warped near 1.0,
     * so comparing raw denoise_strength against shifted sigmas[s] would
     * collapse default denoise=0.85 to 1 blurry step. */
    uint32_t act = full_n;
    if (denoise_strength < 0.9999f) {
        const float scaled = (float)full_n * denoise_strength;
        int32_t rounded = (int32_t)floorf(scaled + 0.5f);
        if (rounded < 1) rounded = 1;
        if ((uint32_t)rounded > full_n) rounded = (int32_t)full_n;
        act = (uint32_t)rounded;
    }

    const uint32_t start = full_n - act;
    out_plan->start_step   = start;
    out_plan->active_steps = act;
    out_plan->sigma_start  = full_sched->sigmas[start];
    for (uint32_t i = 0u; i < act; i++) {
        out_plan->sigmas_eff[i] = full_sched->sigmas[start + i];
    }
    out_plan->sigmas_eff[act] = 0.0f;
    return Q4_IMG_OK;
}

int q4_img_inpaint_init_noisy_latent(const float *z_clean_chw,
                                     const float *z_noise_chw,
                                     size_t n_elems,
                                     float sigma_start,
                                     float *out_z_init_chw) {
    if (!z_clean_chw || !z_noise_chw || !out_z_init_chw || n_elems == 0u ||
        !isfinite(sigma_start) || sigma_start < 0.0f || sigma_start > 1.0f) {
        return Q4_IMG_ERR_ARG;
    }
    const float keep = 1.0f - sigma_start;
    for (size_t i = 0u; i < n_elems; i++) {
        out_z_init_chw[i] = keep * z_clean_chw[i] + sigma_start * z_noise_chw[i];
    }
    return Q4_IMG_OK;
}

int q4_img_inpaint_latent_step_lock(float *z_step_chw,
                                    const float *z_clean_chw,
                                    const float *z_noise_chw,
                                    const float *latent_mask,
                                    uint32_t c_lat,
                                    uint32_t h_lat,
                                    uint32_t w_lat,
                                    float sigma_cur,
                                    float sigma_next,
                                    bool diff_diffusion,
                                    float diff_soft_band) {
    if (!z_step_chw || !z_clean_chw || !z_noise_chw || !latent_mask ||
        c_lat == 0u || h_lat == 0u || w_lat == 0u ||
        !isfinite(sigma_cur) || !isfinite(sigma_next) ||
        sigma_cur < 0.0f || sigma_cur > 1.0f ||
        sigma_next < 0.0f || sigma_next > 1.0f) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t sp = (size_t)h_lat * (size_t)w_lat;
    const float keep_next = 1.0f - sigma_next;
    const float band = (isfinite(diff_soft_band) && diff_soft_band > 1e-6f) ? diff_soft_band : 0.0f;

    for (size_t p = 0u; p < sp; p++) {
        const float raw_m = inp_clamp01(latent_mask[p]);
        float m_eff = 0.0f;
        if (raw_m <= 0.0f) {
            m_eff = 0.0f;
        } else if (!diff_diffusion) {
            m_eff = raw_m;
        } else {
            /* Differential Diffusion (arXiv:2306.00950):
             * Pixel strength M in (0,1] activates once noise level sigma_cur <= M. */
            if (band <= 0.0f) {
                m_eff = (raw_m + 1e-6f >= sigma_cur) ? 1.0f : 0.0f;
            } else {
                const float t = (raw_m - (sigma_cur - band)) / band;
                m_eff = inp_clamp01(t);
            }
        }

        if (m_eff <= 0.0f) {
            /* Exact background latent pin (zero drift on sigma_next == 0.0f!) */
            for (uint32_t c = 0u; c < c_lat; c++) {
                const size_t idx = (size_t)c * sp + p;
                z_step_chw[idx] = (sigma_next <= 0.0f)
                                ? z_clean_chw[idx]
                                : (keep_next * z_clean_chw[idx] + sigma_next * z_noise_chw[idx]);
            }
        } else if (m_eff < 1.0f) {
            const float inv_m = 1.0f - m_eff;
            for (uint32_t c = 0u; c < c_lat; c++) {
                const size_t idx = (size_t)c * sp + p;
                const float z_bg = (sigma_next <= 0.0f)
                                 ? z_clean_chw[idx]
                                 : (keep_next * z_clean_chw[idx] + sigma_next * z_noise_chw[idx]);
                z_step_chw[idx] = m_eff * z_step_chw[idx] + inv_m * z_bg;
            }
        }
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 3. Zero-Mask Background Pixel Lock (Snapback) & Verification
 * ========================================================================= */

int q4_img_snapback_apply_rgb(const uint8_t *canvas_rgb,
                              const uint8_t *gen_rgb,
                              const uint8_t *raw_mask_u8,
                              const float *soft_alpha_opt,
                              uint32_t width,
                              uint32_t height,
                              bool strict_zero_lock,
                              uint8_t *out_rgb,
                              q4_img_snapback_metrics_t *out_metrics) {
    if (!canvas_rgb || !gen_rgb || !raw_mask_u8 || !out_rgb || !inp_dims_valid(width, height)) {
        return Q4_IMG_ERR_ARG;
    }

    const size_t n_px = (size_t)width * (size_t)height;
    uint64_t bg_pixels    = 0ULL;
    uint64_t bg_exact     = 0ULL;
    uint64_t fg_pixels    = 0ULL;
    uint64_t blend_pixels = 0ULL;
    uint32_t bg_max_diff  = 0u;
    double   bg_sse       = 0.0;
    double   fg_sad       = 0.0;
    uint64_t fg_or_blend  = 0ULL;

    for (size_t p = 0u; p < n_px; p++) {
        const uint8_t rm = raw_mask_u8[p];
        const size_t  o  = p * 3u;
        const uint8_t c0 = canvas_rgb[o + 0u];
        const uint8_t c1 = canvas_rgb[o + 1u];
        const uint8_t c2 = canvas_rgb[o + 2u];
        const uint8_t g0 = gen_rgb[o + 0u];
        const uint8_t g1 = gen_rgb[o + 1u];
        const uint8_t g2 = gen_rgb[o + 2u];

        uint8_t r0, r1, r2;
        if (rm == 0u && strict_zero_lock) {
            r0 = c0; r1 = c1; r2 = c2;
        } else {
            const float a = soft_alpha_opt
                          ? inp_clamp01(soft_alpha_opt[p])
                          : ((float)rm * (1.0f / 255.0f));
            if (a <= 0.0f) {
                r0 = c0; r1 = c1; r2 = c2;
            } else if (a >= 1.0f) {
                r0 = g0; r1 = g1; r2 = g2;
            } else {
                const float inv_a = 1.0f - a;
                r0 = inp_round_u8((float)c0 * inv_a + (float)g0 * a);
                r1 = inp_round_u8((float)c1 * inv_a + (float)g1 * a);
                r2 = inp_round_u8((float)c2 * inv_a + (float)g2 * a);
            }
        }

        out_rgb[o + 0u] = r0;
        out_rgb[o + 1u] = r1;
        out_rgb[o + 2u] = r2;

        const uint32_t d0 = (r0 > c0) ? (uint32_t)(r0 - c0) : (uint32_t)(c0 - r0);
        const uint32_t d1 = (r1 > c1) ? (uint32_t)(r1 - c1) : (uint32_t)(c1 - r1);
        const uint32_t d2 = (r2 > c2) ? (uint32_t)(r2 - c2) : (uint32_t)(c2 - r2);

        if (rm == 0u) {
            bg_pixels++;
            if (d0 == 0u && d1 == 0u && d2 == 0u) bg_exact++;
            if (d0 > bg_max_diff) bg_max_diff = d0;
            if (d1 > bg_max_diff) bg_max_diff = d1;
            if (d2 > bg_max_diff) bg_max_diff = d2;
            bg_sse += (double)(d0 * d0 + d1 * d1 + d2 * d2);
        } else {
            if (rm == 255u) fg_pixels++;
            else            blend_pixels++;
            fg_or_blend++;
            fg_sad += (double)(d0 + d1 + d2);
        }
    }

    if (out_metrics) {
        memset(out_metrics, 0, sizeof(*out_metrics));
        out_metrics->total_pixels    = (uint64_t)n_px;
        out_metrics->bg_pixels       = bg_pixels;
        out_metrics->bg_exact_pixels = bg_exact;
        out_metrics->fg_pixels       = fg_pixels;
        out_metrics->blend_pixels    = blend_pixels;
        out_metrics->bg_max_abs_diff = bg_max_diff;
        out_metrics->bg_mse          = (bg_pixels > 0ULL) ? (bg_sse / (double)(bg_pixels * 3ULL)) : 0.0;
        out_metrics->bg_psnr_db      = (out_metrics->bg_mse <= 0.0)
                                     ? (double)INFINITY
                                     : (10.0 * log10((255.0 * 255.0) / out_metrics->bg_mse));
        out_metrics->fg_mean_abs_diff = (fg_or_blend > 0ULL)
                                      ? (fg_sad / (double)(fg_or_blend * 3ULL))
                                      : 0.0;
    }
    return Q4_IMG_OK;
}

int q4_img_snapback_verify_rgb(const uint8_t *canvas_rgb,
                               const uint8_t *out_rgb,
                               const uint8_t *raw_mask_u8,
                               uint32_t width,
                               uint32_t height,
                               q4_img_snapback_metrics_t *out_metrics) {
    if (!canvas_rgb || !out_rgb || !raw_mask_u8 || !out_metrics || !inp_dims_valid(width, height)) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t n_px = (size_t)width * (size_t)height;
    memset(out_metrics, 0, sizeof(*out_metrics));
    out_metrics->total_pixels = (uint64_t)n_px;

    double   bg_sse      = 0.0;
    double   fg_sad      = 0.0;
    uint64_t fg_or_blend = 0ULL;

    for (size_t p = 0u; p < n_px; p++) {
        const uint8_t rm = raw_mask_u8[p];
        const size_t  o  = p * 3u;
        const uint32_t d0 = (out_rgb[o + 0u] > canvas_rgb[o + 0u])
                          ? (uint32_t)(out_rgb[o + 0u] - canvas_rgb[o + 0u])
                          : (uint32_t)(canvas_rgb[o + 0u] - out_rgb[o + 0u]);
        const uint32_t d1 = (out_rgb[o + 1u] > canvas_rgb[o + 1u])
                          ? (uint32_t)(out_rgb[o + 1u] - canvas_rgb[o + 1u])
                          : (uint32_t)(canvas_rgb[o + 1u] - out_rgb[o + 1u]);
        const uint32_t d2 = (out_rgb[o + 2u] > canvas_rgb[o + 2u])
                          ? (uint32_t)(out_rgb[o + 2u] - canvas_rgb[o + 2u])
                          : (uint32_t)(canvas_rgb[o + 2u] - out_rgb[o + 2u]);
        if (rm == 0u) {
            out_metrics->bg_pixels++;
            if (d0 == 0u && d1 == 0u && d2 == 0u) out_metrics->bg_exact_pixels++;
            if (d0 > out_metrics->bg_max_abs_diff) out_metrics->bg_max_abs_diff = d0;
            if (d1 > out_metrics->bg_max_abs_diff) out_metrics->bg_max_abs_diff = d1;
            if (d2 > out_metrics->bg_max_abs_diff) out_metrics->bg_max_abs_diff = d2;
            bg_sse += (double)(d0 * d0 + d1 * d1 + d2 * d2);
        } else {
            if (rm == 255u) out_metrics->fg_pixels++;
            else            out_metrics->blend_pixels++;
            fg_or_blend++;
            fg_sad += (double)(d0 + d1 + d2);
        }
    }

    out_metrics->bg_mse = (out_metrics->bg_pixels > 0ULL)
                        ? (bg_sse / (double)(out_metrics->bg_pixels * 3ULL))
                        : 0.0;
    out_metrics->bg_psnr_db = (out_metrics->bg_mse <= 0.0)
                            ? (double)INFINITY
                            : (10.0 * log10((255.0 * 255.0) / out_metrics->bg_mse));
    out_metrics->fg_mean_abs_diff = (fg_or_blend > 0ULL)
                                  ? (fg_sad / (double)(fg_or_blend * 3ULL))
                                  : 0.0;
    return Q4_IMG_OK;
}

/* =========================================================================
 * 4. Localized --facefix Face-Crop Detector, Resampler & Elliptical Snapback
 * ========================================================================= */

static bool pixel_is_skin_ycbcr(uint8_t r, uint8_t g, uint8_t b) {
    /* Open Chai & Ngan (1999) YCbCr skin-tone cluster boundaries */
    const float rf = (float)r, gf = (float)g, bf = (float)b;
    const float y  =  0.299f * rf + 0.587f * gf + 0.114f * bf;
    const float cb = 128.0f - 0.168736f * rf - 0.331264f * gf + 0.500000f * bf;
    const float cr = 128.0f + 0.500000f * rf - 0.418688f * gf - 0.081312f * bf;
    return (y >= 55.0f && cb >= 77.0f && cb <= 127.0f && cr >= 133.0f && cr <= 173.0f);
}

int q4_img_facefix_detect_candidates(const uint8_t *rgb,
                                     uint32_t width,
                                     uint32_t height,
                                     uint32_t min_face_px,
                                     q4_img_face_bbox_t *out_boxes,
                                     uint32_t max_boxes,
                                     uint32_t *out_count) {
    if (out_count) *out_count = 0u;
    if (!rgb || !out_boxes || !out_count || max_boxes == 0u || !inp_dims_valid(width, height)) {
        return Q4_IMG_ERR_ARG;
    }
    if (min_face_px < 16u) min_face_px = 16u;

    /* Downsample to <= 128px max side for sub-millisecond pure-C11 skin BFS */
    const uint32_t max_side = (width > height) ? width : height;
    const uint32_t stride   = (max_side > 128u) ? ((max_side + 127u) / 128u) : 1u;
    const uint32_t gw       = (width  + stride - 1u) / stride;
    const uint32_t gh       = (height + stride - 1u) / stride;
    const size_t   gn       = (size_t)gw * (size_t)gh;

    uint8_t  *skin = (uint8_t  *)calloc(gn, sizeof(uint8_t));
    uint8_t  *vis  = (uint8_t  *)calloc(gn, sizeof(uint8_t));
    uint32_t *qbuf = (uint32_t *)malloc(gn * sizeof(uint32_t));
    if (!skin || !vis || !qbuf) {
        free(skin); free(vis); free(qbuf);
        return Q4_IMG_ERR_OOM;
    }

    for (uint32_t gy = 0u; gy < gh; gy++) {
        uint32_t sy = gy * stride + stride / 2u;
        if (sy >= height) sy = height - 1u;
        for (uint32_t gx = 0u; gx < gw; gx++) {
            uint32_t sx = gx * stride + stride / 2u;
            if (sx >= width) sx = width - 1u;
            const size_t off = ((size_t)sy * width + sx) * 3u;
            if (pixel_is_skin_ycbcr(rgb[off], rgb[off + 1u], rgb[off + 2u])) {
                skin[(size_t)gy * gw + gx] = 1u;
            }
        }
    }

    q4_img_face_bbox_t cands[Q4_IMG_FACEFIX_MAX_FACES * 2u];
    uint32_t n_cands = 0u;
    const uint32_t cand_cap = (uint32_t)(sizeof(cands) / sizeof(cands[0]));

    for (uint32_t gy = 0u; gy < gh; gy++) {
        for (uint32_t gx = 0u; gx < gw; gx++) {
            const size_t start_idx = (size_t)gy * gw + gx;
            if (!skin[start_idx] || vis[start_idx]) continue;

            size_t head = 0u, tail = 0u;
            qbuf[tail++]   = (uint32_t)start_idx;
            vis[start_idx] = 1u;

            uint32_t x0 = gx, x1 = gx, y0 = gy, y1 = gy;
            uint32_t area = 0u;
            while (head < tail) {
                const uint32_t cur = qbuf[head++];
                const uint32_t cx  = cur % gw;
                const uint32_t cy  = cur / gw;
                area++;
                if (cx < x0) x0 = cx;
                if (cx > x1) x1 = cx;
                if (cy < y0) y0 = cy;
                if (cy > y1) y1 = cy;

                if (cx > 0u) {
                    const uint32_t ni = cur - 1u;
                    if (skin[ni] && !vis[ni]) { vis[ni] = 1u; qbuf[tail++] = ni; }
                }
                if (cx + 1u < gw) {
                    const uint32_t ni = cur + 1u;
                    if (skin[ni] && !vis[ni]) { vis[ni] = 1u; qbuf[tail++] = ni; }
                }
                if (cy > 0u) {
                    const uint32_t ni = cur - gw;
                    if (skin[ni] && !vis[ni]) { vis[ni] = 1u; qbuf[tail++] = ni; }
                }
                if (cy + 1u < gh) {
                    const uint32_t ni = cur + gw;
                    if (skin[ni] && !vis[ni]) { vis[ni] = 1u; qbuf[tail++] = ni; }
                }
            }

            const uint32_t bw_g = x1 - x0 + 1u;
            const uint32_t bh_g = y1 - y0 + 1u;
            const uint32_t bx   = x0 * stride;
            const uint32_t by   = y0 * stride;
            uint32_t       bw   = bw_g * stride;
            uint32_t       bh   = bh_g * stride;
            if (bx + bw > width)  bw = width  - bx;
            if (by + bh > height) bh = height - by;

            if (bw < min_face_px || bh < min_face_px) continue;
            const float aspect = (float)bw / (float)bh;
            if (aspect < 0.50f || aspect > 1.85f) continue;
            const float fill = (float)area / (float)((size_t)bw_g * (size_t)bh_g);
            if (fill < 0.35f) continue;

            if (n_cands < cand_cap) {
                cands[n_cands].x          = bx;
                cands[n_cands].y          = by;
                cands[n_cands].w          = bw;
                cands[n_cands].h          = bh;
                cands[n_cands].confidence = fill;
                n_cands++;
            }
        }
    }

    /* Sort descending by bbox area (w * h) */
    for (uint32_t i = 0u; i < n_cands; i++) {
        for (uint32_t j = i + 1u; j < n_cands; j++) {
            const uint64_t ai = (uint64_t)cands[i].w * (uint64_t)cands[i].h;
            const uint64_t aj = (uint64_t)cands[j].w * (uint64_t)cands[j].h;
            if (aj > ai) {
                q4_img_face_bbox_t tmp = cands[i];
                cands[i] = cands[j];
                cands[j] = tmp;
            }
        }
    }

    const uint32_t emit = (n_cands < max_boxes) ? n_cands : max_boxes;
    if (emit > 0u) memcpy(out_boxes, cands, (size_t)emit * sizeof(q4_img_face_bbox_t));
    *out_count = emit;

    free(skin);
    free(vis);
    free(qbuf);
    return Q4_IMG_OK;
}

int q4_img_facefix_plan_crop(const q4_img_face_bbox_t *face,
                             uint32_t img_w,
                             uint32_t img_h,
                             const q4_img_facefix_cfg_t *cfg,
                             q4_img_facefix_crop_t *out_crop) {
    if (!face || !out_crop || !inp_dims_valid(img_w, img_h) ||
        face->w == 0u || face->h == 0u ||
        face->x >= img_w || face->y >= img_h) {
        return Q4_IMG_ERR_ARG;
    }

    q4_img_facefix_cfg_t def;
    if (!cfg) {
        q4_img_facefix_cfg_default(&def);
        cfg = &def;
    }

    const float pad = (isfinite(cfg->pad_ratio) && cfg->pad_ratio >= 0.0f && cfg->pad_ratio <= 2.0f)
                    ? cfg->pad_ratio : 0.45f;
    const uint32_t max_fw = img_w - face->x; /* safe: face->x < img_w checked above */
    const uint32_t max_fh = img_h - face->y; /* safe: face->y < img_h checked above */
    const uint32_t fw = (face->w <= max_fw) ? face->w : max_fw;
    const uint32_t fh = (face->h <= max_fh) ? face->h : max_fh;
    const uint32_t base_side = (fw > fh) ? fw : fh;
    const uint32_t min_img = (img_w < img_h) ? img_w : img_h;
    const double raw_side = floor((double)base_side * (1.0 + 2.0 * (double)pad) + 0.5);
    uint32_t side;
    if (!isfinite(raw_side) || raw_side >= (double)min_img) {
        side = min_img;
    } else if (raw_side <= (double)base_side) {
        side = (base_side <= min_img) ? base_side : min_img;
    } else {
        side = (uint32_t)raw_side;
    }
    if (side == 0u) side = 1u;

    const double cx = (double)face->x + 0.5 * (double)fw;
    const double cy = (double)face->y + 0.5 * (double)fh;
    int64_t x0 = (int64_t)floor(cx - 0.5 * (double)side + 0.5);
    int64_t y0 = (int64_t)floor(cy - 0.5 * (double)side + 0.5);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x0 + (int64_t)side > (int64_t)img_w) x0 = (int64_t)img_w - (int64_t)side;
    if (y0 + (int64_t)side > (int64_t)img_h) y0 = (int64_t)img_h - (int64_t)side;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;

    uint32_t rsz = (cfg->refine_size >= 64u && cfg->refine_size <= 2048u) ? cfg->refine_size : 512u;
    rsz = (rsz + 15u) & ~15u;

    out_crop->crop_x   = (uint32_t)x0;
    out_crop->crop_y   = (uint32_t)y0;
    out_crop->crop_w   = side;
    out_crop->crop_h   = side;
    out_crop->refine_w = rsz;
    out_crop->refine_h = rsz;
    return Q4_IMG_OK;
}

static void resample_rgb_bilinear(const uint8_t *src,
                                  size_t src_bytes,
                                  uint32_t src_stride_px,
                                  uint32_t src_w,
                                  uint32_t src_h,
                                  uint8_t *dst,
                                  size_t dst_bytes,
                                  uint32_t dst_w,
                                  uint32_t dst_h) {
    if (!src || !dst || src_w == 0u || src_h == 0u || dst_w == 0u || dst_h == 0u ||
        src_stride_px < src_w || src_bytes < 3u || dst_bytes < 3u) {
        return;
    }
    const float sx_scale = (float)src_w / (float)dst_w;
    const float sy_scale = (float)src_h / (float)dst_h;
    for (uint32_t dy = 0u; dy < dst_h; dy++) {
        float sy = ((float)dy + 0.5f) * sy_scale - 0.5f;
        if (sy < 0.0f) sy = 0.0f;
        if (sy > (float)(src_h - 1u)) sy = (float)(src_h - 1u);
        uint32_t y0 = (uint32_t)sy;
        if (y0 >= src_h) y0 = src_h - 1u;
        const uint32_t y1 = (y0 + 1u < src_h) ? (y0 + 1u) : (src_h - 1u);
        const float    fy = inp_clamp01(sy - (float)y0);
        const float    iy = 1.0f - fy;

        for (uint32_t dx = 0u; dx < dst_w; dx++) {
            float sx = ((float)dx + 0.5f) * sx_scale - 0.5f;
            if (sx < 0.0f) sx = 0.0f;
            if (sx > (float)(src_w - 1u)) sx = (float)(src_w - 1u);
            uint32_t x0 = (uint32_t)sx;
            if (x0 >= src_w) x0 = src_w - 1u;
            const uint32_t x1 = (x0 + 1u < src_w) ? (x0 + 1u) : (src_w - 1u);
            const float    fx = inp_clamp01(sx - (float)x0);
            const float    ix = 1.0f - fx;

            const size_t p00 = ((size_t)y0 * src_stride_px + x0) * 3u;
            const size_t p01 = ((size_t)y0 * src_stride_px + x1) * 3u;
            const size_t p10 = ((size_t)y1 * src_stride_px + x0) * 3u;
            const size_t p11 = ((size_t)y1 * src_stride_px + x1) * 3u;
            const size_t pd  = ((size_t)dy * dst_w + dx) * 3u;
            if (p00 + 2u >= src_bytes || p01 + 2u >= src_bytes ||
                p10 + 2u >= src_bytes || p11 + 2u >= src_bytes ||
                pd  + 2u >= dst_bytes) {
                continue;
            }

            for (uint32_t c = 0u; c < 3u; c++) {
                const float top = (float)src[p00 + c] * ix + (float)src[p01 + c] * fx;
                const float bot = (float)src[p10 + c] * ix + (float)src[p11 + c] * fx;
                dst[pd + c] = inp_round_u8(top * iy + bot * fy);
            }
        }
    }
}

int q4_img_facefix_extract_crop_rgb(const uint8_t *src_rgb,
                                    uint32_t img_w,
                                    uint32_t img_h,
                                    const q4_img_facefix_crop_t *crop,
                                    uint8_t *out_refine_rgb) {
    if (!src_rgb || !crop || !out_refine_rgb || !inp_dims_valid(img_w, img_h) ||
        !inp_dims_valid(crop->refine_w, crop->refine_h) ||
        crop->crop_w == 0u || crop->crop_h == 0u ||
        crop->crop_x > img_w || crop->crop_y > img_h ||
        crop->crop_w > img_w - crop->crop_x || crop->crop_h > img_h - crop->crop_y) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t total_src_b = (size_t)img_w * (size_t)img_h * 3u;
    const size_t origin_off  = ((size_t)crop->crop_y * img_w + crop->crop_x) * 3u;
    if (origin_off >= total_src_b) return Q4_IMG_ERR_ARG;
    const size_t dst_b = (size_t)crop->refine_w * (size_t)crop->refine_h * 3u;
    resample_rgb_bilinear(src_rgb + origin_off, total_src_b - origin_off,
                          img_w, crop->crop_w, crop->crop_h,
                          out_refine_rgb, dst_b, crop->refine_w, crop->refine_h);
    return Q4_IMG_OK;
}

int q4_img_facefix_composite_crop_rgb(const uint8_t *orig_rgb,
                                      uint8_t *io_rgb,
                                      uint32_t img_w,
                                      uint32_t img_h,
                                      const q4_img_facefix_crop_t *crop,
                                      const uint8_t *refined_crop_rgb,
                                      float feather_frac) {
    if (!orig_rgb || !io_rgb || !crop || !refined_crop_rgb || !inp_dims_valid(img_w, img_h) ||
        !inp_dims_valid(crop->refine_w, crop->refine_h) ||
        crop->crop_w == 0u || crop->crop_h == 0u ||
        crop->crop_x > img_w || crop->crop_y > img_h ||
        crop->crop_w > img_w - crop->crop_x || crop->crop_h > img_h - crop->crop_y) {
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t cw = crop->crop_w;
    const uint32_t ch = crop->crop_h;
    const size_t img_bytes  = (size_t)img_w * (size_t)img_h * 3u;
    const size_t ref_bytes  = (size_t)crop->refine_w * (size_t)crop->refine_h * 3u;
    const size_t crop_bytes = (size_t)cw * (size_t)ch * 3u;
    uint8_t *down_rgb = (uint8_t *)malloc(crop_bytes);
    if (!down_rgb) return Q4_IMG_ERR_OOM;

    resample_rgb_bilinear(refined_crop_rgb, ref_bytes, crop->refine_w, crop->refine_w, crop->refine_h,
                          down_rgb, crop_bytes, cw, ch);

    float ff = (isfinite(feather_frac) && feather_frac >= 0.0f && feather_frac <= 0.49f)
             ? feather_frac : 0.18f;
    const float r_in = 1.0f - ff;
    const float rx   = 0.5f * (float)cw;
    const float ry   = 0.5f * (float)ch;
    const float pi_f = 3.14159265358979323846f;

    /* Blend strictly inside inscribed ellipse of crop box; outside ellipse stays bit-exact! */
    for (uint32_t ly = 0u; ly < ch; ly++) {
        const float ny = (((float)ly + 0.5f) - ry) / (ry > 1e-6f ? ry : 1.0f);
        for (uint32_t lx = 0u; lx < cw; lx++) {
            const float nx = (((float)lx + 0.5f) - rx) / (rx > 1e-6f ? rx : 1.0f);
            const float r  = sqrtf(nx * nx + ny * ny);
            if (r >= 1.0f) continue; /* Exact Zero-Mask Snapback outside ellipse! */

            float a = 1.0f;
            if (ff > 1e-6f && r > r_in) {
                const float t = (r - r_in) / ff;
                a = 0.5f * (1.0f + cosf(pi_f * inp_clamp01(t)));
            }
            const size_t g_off = ((size_t)(crop->crop_y + ly) * img_w + (crop->crop_x + lx)) * 3u;
            const size_t l_off = ((size_t)ly * cw + lx) * 3u;
            if (l_off + 2u >= crop_bytes || g_off + 2u >= img_bytes) continue;
            if (a >= 1.0f) {
                io_rgb[g_off + 0u] = down_rgb[l_off + 0u];
                io_rgb[g_off + 1u] = down_rgb[l_off + 1u];
                io_rgb[g_off + 2u] = down_rgb[l_off + 2u];
            } else if (a > 0.0f) {
                const float inv_a = 1.0f - a;
                io_rgb[g_off + 0u] = inp_round_u8((float)orig_rgb[g_off + 0u] * inv_a + (float)down_rgb[l_off + 0u] * a);
                io_rgb[g_off + 1u] = inp_round_u8((float)orig_rgb[g_off + 1u] * inv_a + (float)down_rgb[l_off + 1u] * a);
                io_rgb[g_off + 2u] = inp_round_u8((float)orig_rgb[g_off + 2u] * inv_a + (float)down_rgb[l_off + 2u] * a);
            }
        }
    }

    free(down_rgb);
    return Q4_IMG_OK;
}

int q4_img_facefix_run_rgb(uint8_t *io_rgb,
                           uint32_t img_w,
                           uint32_t img_h,
                           const q4_img_face_bbox_t *explicit_boxes,
                           uint32_t n_explicit,
                           const q4_img_facefix_cfg_t *cfg,
                           q4_img_facefix_refine_fn refine_fn,
                           void *refine_user,
                           q4_img_facefix_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!io_rgb || !refine_fn || !inp_dims_valid(img_w, img_h)) return Q4_IMG_ERR_ARG;

    q4_img_facefix_cfg_t local_cfg;
    if (!cfg) {
        q4_img_facefix_cfg_default(&local_cfg);
        cfg = &local_cfg;
    }
    uint32_t max_faces = (cfg->max_faces > 0u) ? cfg->max_faces : 4u;
    if (max_faces > Q4_IMG_FACEFIX_MAX_FACES) max_faces = Q4_IMG_FACEFIX_MAX_FACES;

    q4_img_face_bbox_t boxes[Q4_IMG_FACEFIX_MAX_FACES];
    uint32_t n_boxes = 0u;
    if (explicit_boxes && n_explicit > 0u) {
        n_boxes = (n_explicit < max_faces) ? n_explicit : max_faces;
        memcpy(boxes, explicit_boxes, (size_t)n_boxes * sizeof(q4_img_face_bbox_t));
    } else {
        int drc = q4_img_facefix_detect_candidates(io_rgb, img_w, img_h, cfg->min_face_px,
                                                   boxes, max_faces, &n_boxes);
        if (drc != Q4_IMG_OK) return drc;
    }

    size_t n_px = 0u, img_bytes = 0u;
    if (!inp_mul_size((size_t)img_w, (size_t)img_h, &n_px) ||
        !inp_mul_size(n_px, 3u, &img_bytes)) {
        return Q4_IMG_ERR_OOM;
    }

    if (n_boxes == 0u) {
        if (out_stats) {
            out_stats->faces_detected   = 0u;
            out_stats->faces_refined    = 0u;
            out_stats->bg_pixels_locked = (uint64_t)n_px;
            out_stats->bg_max_abs_diff  = 0u;
            out_stats->bg_psnr_db       = (double)INFINITY;
        }
        return Q4_IMG_OK;
    }

    uint8_t *orig_snap = (uint8_t *)malloc(img_bytes);
    uint8_t *roi_mask  = (uint8_t *)calloc(n_px, sizeof(uint8_t));
    if (!orig_snap || !roi_mask) {
        free(orig_snap);
        free(roi_mask);
        return Q4_IMG_ERR_OOM;
    }
    memcpy(orig_snap, io_rgb, img_bytes);

    int rc = Q4_IMG_OK;
    uint32_t refined = 0u;
    for (uint32_t i = 0u; i < n_boxes; i++) {
        q4_img_facefix_crop_t crop;
        if (q4_img_facefix_plan_crop(&boxes[i], img_w, img_h, cfg, &crop) != Q4_IMG_OK) {
            continue;
        }
        size_t rpx = 0u, rbytes = 0u;
        if (!inp_mul_size((size_t)crop.refine_w, (size_t)crop.refine_h, &rpx) ||
            !inp_mul_size(rpx, 3u, &rbytes)) {
            rc = Q4_IMG_ERR_OOM;
            break;
        }
        uint8_t *crop_in  = (uint8_t *)malloc(rbytes);
        uint8_t *crop_out = (uint8_t *)malloc(rbytes);
        if (!crop_in || !crop_out) {
            free(crop_in);
            free(crop_out);
            rc = Q4_IMG_ERR_OOM;
            break;
        }

        rc = q4_img_facefix_extract_crop_rgb(orig_snap, img_w, img_h, &crop, crop_in);
        if (rc == Q4_IMG_OK) {
            const float ds = (isfinite(cfg->denoise_strength) && cfg->denoise_strength > 0.0f &&
                              cfg->denoise_strength <= 1.0f)
                           ? cfg->denoise_strength : 0.40f;
            rc = refine_fn(crop_in, crop.refine_w, crop.refine_h, ds, crop_out, refine_user);
        }
        if (rc == Q4_IMG_OK) {
            rc = q4_img_facefix_composite_crop_rgb(orig_snap, io_rgb, img_w, img_h,
                                                   &crop, crop_out, cfg->feather_frac);
        }
        free(crop_in);
        free(crop_out);
        if (rc != Q4_IMG_OK) break;

        /* Mark crop ellipse in union ROI mask for exact background Snapback verification */
        const float rx = 0.5f * (float)crop.crop_w;
        const float ry = 0.5f * (float)crop.crop_h;
        for (uint32_t ly = 0u; ly < crop.crop_h; ly++) {
            const float ny = (((float)ly + 0.5f) - ry) / (ry > 1e-6f ? ry : 1.0f);
            for (uint32_t lx = 0u; lx < crop.crop_w; lx++) {
                const float nx = (((float)lx + 0.5f) - rx) / (rx > 1e-6f ? rx : 1.0f);
                if (nx * nx + ny * ny < 1.0f) {
                    const size_t ridx = (size_t)(crop.crop_y + ly) * img_w + (crop.crop_x + lx);
                    if (ridx < n_px) roi_mask[ridx] = 255u;
                }
            }
        }
        refined++;
    }

    if (rc == Q4_IMG_OK && out_stats) {
        q4_img_snapback_metrics_t sm;
        if (q4_img_snapback_verify_rgb(orig_snap, io_rgb, roi_mask, img_w, img_h, &sm) == Q4_IMG_OK) {
            out_stats->faces_detected   = n_boxes;
            out_stats->faces_refined    = refined;
            out_stats->bg_pixels_locked = sm.bg_exact_pixels;
            out_stats->bg_max_abs_diff  = sm.bg_max_abs_diff;
            out_stats->bg_psnr_db       = sm.bg_psnr_db;
        }
    }

    free(orig_snap);
    free(roi_mask);
    return rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
