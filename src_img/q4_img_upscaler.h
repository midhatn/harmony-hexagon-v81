/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_upscaler.h — Clean-Room Pure ISO C11 Super-Resolution Upscaler
 *                     with Host Feathered Tiling for Harmony v5.0 Image Studio.
 *
 * Zero external / ONNX Runtime dependencies. Supports commercial BSD-3-Clause Q4IM pack:
 *   - Q4_IMG_ARCH_SR_QUICKSRNET_L (30): Qualcomm AI Hub QuickSRNetLarge 4x (scratch DIV2K)
 *     (12x Conv3x3+Hardtanh(0,1), ConvLast 3x3, trainable 1x1 AnchorOp ITO skip, PixelShuffle)
 */

#ifndef Q4_IMG_UPSCALER_H
#define Q4_IMG_UPSCALER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_img_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_IMG_SR_DEFAULT_TILE_PX     128u
#define Q4_IMG_SR_DEFAULT_OVERLAP_PX   16u
#define Q4_IMG_SR_MAX_IN_DIM         4096u
#define Q4_IMG_SR_MAX_OUT_DIM       16384u

/* Fail-closed structural validation for Q4_IMG_ARCH_SR_QUICKSRNET_L (30) Q4IM containers. */
bool q4_img_upscaler_file_valid(const q4_img_file_t *f);

/* Upscale an HWC RGB u8 image [in_h, in_w, 3] -> [in_h * sf, in_w * sf, 3] using
 * host feathered tiling (linear ramp blending across overlap regions, row-strip
 * streaming FP32 accumulator, strict bounds/overflow checks).
 * - scale_factor == 0 uses the pack's native scale factor (e.g. 4); non-zero must match.
 * - tile_px == 0 selects default 128 px (with default overlap_px = 16 px when overlap_px == 0).
 * - Caller allocates out_rgb with at least (in_w * sf) * (in_h * sf) * 3 bytes. */
int  q4_img_upscale_rgb_u8(const q4_img_file_t *sr_file,
                           const uint8_t *in_rgb,
                           uint32_t in_w,
                           uint32_t in_h,
                           uint32_t scale_factor,
                           uint32_t tile_px,
                           uint32_t overlap_px,
                           uint8_t *out_rgb);

/* End-to-end PNG file upscaling helper using q4_img_file_open (SHA-256 + commercial
 * license guard), q4_img_read_png_rgb, q4_img_upscale_rgb_u8, and q4_img_write_png_rgb. */
int  q4_img_upscale_png_file(const char *sr_q4img_path,
                             const char *in_png_path,
                             const char *out_png_path,
                             uint32_t scale_factor,
                             char *err_buf,
                             size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_UPSCALER_H */
