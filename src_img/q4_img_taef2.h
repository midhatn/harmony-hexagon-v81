/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_taef2.h — Clean-Room Pure ISO C11 FLUX.2 Tiny Step-Preview Decoder
 *                  (madebyollin/taef2, MIT, Q4_IMG_ARCH_VAE_TAEF2 = 24).
 *
 * Zero external / ONNX Runtime dependencies. Implements the exact madebyollin/taesd
 * Decoder(latent_channels=32, use_midblock_gn=True, image_channels=3) forward pass:
 *   Clamp(tanh(x/3)*3) -> conv3x3 -> ReLU -> 3x Block(GroupNorm4x256 pool) ->
 *   Up2x -> conv3x3 -> 3x Block -> Up2x -> conv3x3 -> 3x Block ->
 *   Up2x -> conv3x3 -> 1x Block -> conv3x3 -> [0, 1] RGB.
 *
 * NOTE (verified empirically on real FLUX.2 AutoencoderKL latents):
 *   madebyollin/taef2 is distilled directly on BN-normalized FLUX.2 DiT latents
 *   (official DiffusersTAEF2Wrapper uses identity BatchNorm2d(128, mean=0, var=1, eps=0)).
 *   Pass flux2_vae_bn_opt == NULL when decoding FLUX.2 DiT latents with apply_bn_unpatchify=true
 *   for exact 2x2 unpatchify without BN denorm; pass a non-NULL flux2_vae_bn_opt file only
 *   when explicit BN denormalization (vae_bn_mean/vae_bn_var, eps=1e-4) is desired.
 */

#ifndef Q4_IMG_TAEF2_H
#define Q4_IMG_TAEF2_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_img_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum output side (px) for synchronous CPU TAEF2 live step previews before
 * falling back to sub-millisecond linear preview_proj (overridable via
 * HARMONY_IMG_TAEF2_MAX_PX; prevents ~6+ s/step CPU stalls at 1024x1024). */
#define Q4_TAEF2_LIVE_PREVIEW_MAX_SIDE_PX 512u

/* Opaque reusable TAEF2 context holding pre-packed FP32 weights + persistent
 * worker threadpool + per-thread im2col scratch so multi-step FLUX.2 live
 * previews incur 0 disk reloads and 0 per-layer pthread spawns. */
typedef struct q4_img_taef2_ctx q4_img_taef2_ctx_t;

/* Fail-closed structural validation of a Q4_IMG_ARCH_VAE_TAEF2 (24) .q4img container. */
bool q4_img_taef2_file_valid(const q4_img_file_t *f);

/* Load & pre-pack TAEF2 weights once and initialize persistent worker pool. */
int  q4_img_taef2_ctx_create(const q4_img_file_t *taef2_file,
                             q4_img_taef2_ctx_t **out_ctx);

/* Destroy reusable TAEF2 context (joins worker pool and frees all buffers). */
void q4_img_taef2_ctx_destroy(q4_img_taef2_ctx_t *ctx);

/* Reusable-context exact FP32 decode [32, h_lat, w_lat] -> [3, h_lat*8, w_lat*8]. */
int  q4_img_taef2_ctx_decode_rgb_f32(q4_img_taef2_ctx_t *ctx,
                                     const float *lat32_chw,
                                     uint32_t h_lat,
                                     uint32_t w_lat,
                                     float *out_rgb_f32);

/* Reusable-context FLUX.2 latent -> HWC RGB u8 decode (caller free(*out_rgb_u8)). */
int  q4_img_taef2_ctx_decode_flux2_latent_rgb_u8(q4_img_taef2_ctx_t *ctx,
                                                 const q4_img_file_t *flux2_vae_bn_opt,
                                                 const float *latents_chw,
                                                 uint32_t h_lat,
                                                 uint32_t w_lat,
                                                 bool apply_bn_unpatchify,
                                                 uint32_t max_side_px,
                                                 uint8_t **out_rgb_u8,
                                                 uint32_t *out_w,
                                                 uint32_t *out_h);

/* Exact FP32 decode of an unpatchified 32-channel latent [32, h_lat, w_lat] ->
 * [3, h_lat * 8, w_lat * 8] CHW FP32 RGB (raw network output before [0, 1] u8 clamp).
 * Caller allocates out_rgb_f32 with at least 3 * (h_lat * 8) * (w_lat * 8) floats. */
int  q4_img_taef2_decode_rgb_f32(const q4_img_file_t *taef2_file,
                                 const float *lat32_chw,
                                 uint32_t h_lat,
                                 uint32_t w_lat,
                                 float *out_rgb_f32);

/* Decode FLUX.2 latents to heap-allocated HWC RGB u8 [*out_h, *out_w, 3] (caller free()).
 * - When apply_bn_unpatchify == true, latents_chw is [128, h_lat, w_lat]: applies optional
 *   flux2_vae_bn_opt (vae_bn_mean/vae_bn_var, eps=1e-4) when non-NULL and 2x2 unpatchifies
 *   -> [32, h_lat * 2, w_lat * 2], yielding full output [h_lat * 16, w_lat * 16].
 * - When apply_bn_unpatchify == false, latents_chw is [32, h_lat, w_lat], yielding
 *   full output [h_lat * 8, w_lat * 8].
 * - If max_side_px > 0 and max(W, H) > max_side_px, applies aspect-preserving area/box
 *   downscaling so max(*out_w, *out_h) == max_side_px. */
int  q4_img_taef2_decode_flux2_latent_rgb_u8(const q4_img_file_t *taef2_file,
                                             const q4_img_file_t *flux2_vae_bn_opt,
                                             const float *latents_chw,
                                             uint32_t h_lat,
                                             uint32_t w_lat,
                                             bool apply_bn_unpatchify,
                                             uint32_t max_side_px,
                                             uint8_t **out_rgb_u8,
                                             uint32_t *out_w,
                                             uint32_t *out_h);

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_TAEF2_H */
