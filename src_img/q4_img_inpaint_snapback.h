/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_inpaint_snapback.h — Clean-Room Zero-Mask Background Pixel Lock (Snapback),
 *                             Pixel-Masked Inpainting (--canvas/--mask/--denoise/
 *                             --diff-diffusion), and --facefix Localized Face-Crop Refine
 *
 * Track 4.2-8C:
 *   1. Zero-Mask Background Pixel Lock (Snapback): Guarantees pixel-exact preservation
 *      (max_abs_diff == 0, MSE == 0.0, PSNR = +inf) on 100% of pixels outside the edit
 *      mask while applying smooth inward or symmetric feathered soft-mask blending.
 *   2. Pixel-Masked Inpainting & Differential Diffusion (arXiv:2306.00950):
 *      FlowMatch partial-denoise schedule (--denoise), continuous per-pixel/patch edit
 *      strength gating (--diff-diffusion), and per-step latent background re-noising.
 *   3. --facefix Localized Face-Crop Refine:
 *      Pure-C11 candidate face detector + explicit bbox override, context-padded square
 *      crop extraction/resampling, smooth elliptical cosine feathering, and Snapback
 *      re-compositing (PSNR = +inf outside crop ROI).
 */

#ifndef Q4_IMG_INPAINT_SNAPBACK_H
#define Q4_IMG_INPAINT_SNAPBACK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_img_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_IMG_INPAINT_MAX_DIM          16384u
#define Q4_IMG_INPAINT_MAX_FEATHER_PX   256u
#define Q4_IMG_FACEFIX_MAX_FACES        16u

typedef enum q4_img_inpaint_feather_mode_e {
    /* Smooths strictly inward from mask boundary: raw_mask == 0 stays alpha == 0.0f,
     * guaranteeing PSNR = +inf on 100% of untouched background pixels! */
    Q4_IMG_FEATHER_INWARD_LOCK = 0,
    /* Smooths symmetrically across mask boundary via separable box-Gaussian blur;
     * pixels with resulting alpha == 0.0f remain bit-exact locked. */
    Q4_IMG_FEATHER_SYMMETRIC   = 1
} q4_img_inpaint_feather_mode_t;

typedef struct q4_img_inpaint_cfg {
    float                         denoise_strength;  /* (0, 1], default 1.0f */
    bool                          diff_diffusion;    /* Differential Diffusion continuous gating */
    float                         diff_soft_band;    /* Soft ramp band [0, 0.25], default 0.0f */
    uint32_t                      feather_radius_px; /* Soft-mask feather radius in pixels */
    q4_img_inpaint_feather_mode_t feather_mode;      /* Default Q4_IMG_FEATHER_INWARD_LOCK */
    bool                          invert_mask;       /* false: 255=edit, 0=lock */
    bool                          strict_zero_lock;  /* true: raw_mask==0 -> exact canvas copy */
} q4_img_inpaint_cfg_t;

typedef struct q4_img_snapback_metrics {
    uint64_t total_pixels;
    uint64_t bg_pixels;        /* Pixels with raw_mask == 0 */
    uint64_t bg_exact_pixels;  /* Background pixels matching canvas bit-exact */
    uint64_t fg_pixels;        /* Pixels with raw_mask == 255 */
    uint64_t blend_pixels;     /* Pixels with 0 < raw_mask < 255 */
    uint32_t bg_max_abs_diff;  /* Must be 0 when strict_zero_lock is enforced */
    double   bg_mse;           /* Must be 0.0 when strict_zero_lock is enforced */
    double   bg_psnr_db;       /* +INFINITY when bg_mse == 0.0 */
    double   fg_mean_abs_diff; /* Mean per-channel abs delta inside raw_mask > 0 */
} q4_img_snapback_metrics_t;

typedef struct q4_img_inpaint_sched_plan {
    uint32_t start_step;
    uint32_t active_steps;
    float    sigma_start;
    float    sigmas_eff[65];
} q4_img_inpaint_sched_plan_t;

/* Localized face-crop refinement (--facefix) descriptors */
typedef struct q4_img_face_bbox {
    uint32_t x;
    uint32_t y;
    uint32_t w;
    uint32_t h;
    float    confidence;
} q4_img_face_bbox_t;

typedef struct q4_img_facefix_cfg {
    uint32_t refine_size;      /* Square refine resolution (multiple of 16, default 512) */
    float    pad_ratio;        /* Context padding ratio around face bbox (default 0.45) */
    float    denoise_strength; /* Low-denoise strength for localized pass (default 0.40) */
    float    feather_frac;     /* Elliptical cosine border feather fraction (default 0.18) */
    uint32_t max_faces;        /* Max faces to refine (default 4, cap 16) */
    uint32_t min_face_px;      /* Minimum candidate face dimension (default 32) */
} q4_img_facefix_cfg_t;

typedef struct q4_img_facefix_crop {
    uint32_t crop_x;
    uint32_t crop_y;
    uint32_t crop_w;
    uint32_t crop_h;
    uint32_t refine_w;
    uint32_t refine_h;
} q4_img_facefix_crop_t;

typedef int (*q4_img_facefix_refine_fn)(const uint8_t *crop_rgb_in,
                                        uint32_t refine_w,
                                        uint32_t refine_h,
                                        float denoise_strength,
                                        uint8_t *crop_rgb_out,
                                        void *user);

typedef struct q4_img_facefix_stats {
    uint32_t faces_detected;
    uint32_t faces_refined;
    uint64_t bg_pixels_locked;
    uint32_t bg_max_abs_diff;
    double   bg_psnr_db;
} q4_img_facefix_stats_t;

void q4_img_inpaint_cfg_default(q4_img_inpaint_cfg_t *cfg);
void q4_img_facefix_cfg_default(q4_img_facefix_cfg_t *cfg);

/* Convert a 1/3/4-channel mask image to canonical 8-bit grayscale mask [H*W]:
 *   0 = lock background verbatim, 255 = full inpaint edit. */
int  q4_img_inpaint_rgba_to_mask_u8(const uint8_t *src_img,
                                    uint32_t channels,
                                    uint32_t width,
                                    uint32_t height,
                                    bool invert_mask,
                                    uint8_t *out_mask_u8);

/* Build continuous soft-mask alpha in [0.0, 1.0] from raw 8-bit mask.
 * Under Q4_IMG_FEATHER_INWARD_LOCK, alpha[p] is guaranteed == 0.0f wherever raw_mask[p] == 0. */
int  q4_img_inpaint_build_soft_mask(const uint8_t *raw_mask_u8,
                                    uint32_t width,
                                    uint32_t height,
                                    uint32_t feather_radius_px,
                                    q4_img_inpaint_feather_mode_t mode,
                                    float *out_alpha_f32);

/* Downsample pixel soft-mask [img_h, img_w] -> latent patch mask [img_h/patch_px, img_w/patch_px].
 * Area-average (max_pool=false) preserves continuous Differential Diffusion strengths;
 * max_pool=true ensures conservative edit coverage across partial patches. */
int  q4_img_inpaint_downsample_mask_to_latent(const float *pixel_alpha_f32,
                                              uint32_t img_w,
                                              uint32_t img_h,
                                              uint32_t patch_px,
                                              bool max_pool,
                                              float *out_latent_mask);

/* Plan FlowMatch partial-denoise schedule for denoise_strength in (0.0, 1.0]. */
int  q4_img_inpaint_plan_denoise_schedule(const q4_img_sched_state_t *full_sched,
                                          float denoise_strength,
                                          q4_img_inpaint_sched_plan_t *out_plan);

/* Initialize FlowMatch latent at sigma_start:
 *   z_init = (1 - sigma_start) * z_clean + sigma_start * z_noise. */
int  q4_img_inpaint_init_noisy_latent(const float *z_clean_chw,
                                      const float *z_noise_chw,
                                      size_t n_elems,
                                      float sigma_start,
                                      float *out_z_init_chw);

/* Apply masked latent lock / Differential Diffusion gating after a denoising step:
 *   z_bg_next = (1 - sigma_next) * z_clean + sigma_next * z_noise
 *   diff_diffusion=false: m = latent_mask[p]
 *   diff_diffusion=true:  m = step/smooth_ramp(latent_mask[p] >= sigma_cur), with m=0 if mask==0
 *   z_step[c,p] = m * z_step[c,p] + (1 - m) * z_bg_next[c,p] (exact copy when m == 0). */
int  q4_img_inpaint_latent_step_lock(float *z_step_chw,
                                     const float *z_clean_chw,
                                     const float *z_noise_chw,
                                     const float *latent_mask,
                                     uint32_t c_lat,
                                     uint32_t h_lat,
                                     uint32_t w_lat,
                                     float sigma_cur,
                                     float sigma_next,
                                     bool diff_diffusion,
                                     float diff_soft_band);

/* Zero-Mask Background Pixel Lock (Snapback) + feathered soft-mask RGB8 compositing.
 * Guarantees out_rgb[p] == canvas_rgb[p] bit-exact (PSNR = +inf) wherever raw_mask[p] == 0
 * when strict_zero_lock == true (or wherever effective alpha == 0.0f). */
int  q4_img_snapback_apply_rgb(const uint8_t *canvas_rgb,
                               const uint8_t *gen_rgb,
                               const uint8_t *raw_mask_u8,
                               const float *soft_alpha_opt,
                               uint32_t width,
                               uint32_t height,
                               bool strict_zero_lock,
                               uint8_t *out_rgb,
                               q4_img_snapback_metrics_t *out_metrics);

/* Verify background PSNR / exact pixel match between canvas and output outside mask. */
int  q4_img_snapback_verify_rgb(const uint8_t *canvas_rgb,
                                const uint8_t *out_rgb,
                                const uint8_t *raw_mask_u8,
                                uint32_t width,
                                uint32_t height,
                                q4_img_snapback_metrics_t *out_metrics);

/* Pure-C11 YCbCr skin-cluster candidate face bbox detector (fallback when no explicit
 * ML/UI boxes are provided; returns 0 boxes on non-portrait scenes). */
int  q4_img_facefix_detect_candidates(const uint8_t *rgb,
                                      uint32_t width,
                                      uint32_t height,
                                      uint32_t min_face_px,
                                      q4_img_face_bbox_t *out_boxes,
                                      uint32_t max_boxes,
                                      uint32_t *out_count);

/* Plan context-padded square crop box clamped cleanly inside image bounds. */
int  q4_img_facefix_plan_crop(const q4_img_face_bbox_t *face,
                              uint32_t img_w,
                              uint32_t img_h,
                              const q4_img_facefix_cfg_t *cfg,
                              q4_img_facefix_crop_t *out_crop);

/* Extract and bilinearly resample crop region -> [refine_h, refine_w, 3] RGB8. */
int  q4_img_facefix_extract_crop_rgb(const uint8_t *src_rgb,
                                     uint32_t img_w,
                                     uint32_t img_h,
                                     const q4_img_facefix_crop_t *crop,
                                     uint8_t *out_refine_rgb);

/* Resample refined crop back to crop ROI and blend with elliptical cosine feathering +
 * Snapback lock (100% of pixels outside crop ROI untouched -> PSNR = +inf). */
int  q4_img_facefix_composite_crop_rgb(const uint8_t *orig_rgb,
                                       uint8_t *io_rgb,
                                       uint32_t img_w,
                                       uint32_t img_h,
                                       const q4_img_facefix_crop_t *crop,
                                       const uint8_t *refined_crop_rgb,
                                       float feather_frac);

/* Full localized --facefix driver executing refine_fn on each detected/explicit face crop
 * and preserving untouched background pixels bit-exact (PSNR = +inf outside union of crops). */
int  q4_img_facefix_run_rgb(uint8_t *io_rgb,
                            uint32_t img_w,
                            uint32_t img_h,
                            const q4_img_face_bbox_t *explicit_boxes,
                            uint32_t n_explicit,
                            const q4_img_facefix_cfg_t *cfg,
                            q4_img_facefix_refine_fn refine_fn,
                            void *refine_user,
                            q4_img_facefix_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_INPAINT_SNAPBACK_H */
