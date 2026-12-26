/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_flux2k_v8.c — Harmony V8 FLUX.2-klein-4B Universal 8 GB / 16 GB
 *                      Host C11 Planner, n_txt Pad-Trim, 4D mRoPE, and
 *                      Q4_HMX_CROTON_V2 (Q4C2) Verifier / Reference Evaluator.
 *
 * Base ARMv8.0-A ISA strictly enforced on aarch64 (zero dotprod/i8mm/fullfp16 leaks).
 */

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__)
#pragma GCC target("arch=armv8-a")
#endif

#include "q4_img_flux2k_v8.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Internal Scalar Helpers (Pure ISO C11, Zero Unaligned UB)
 * ========================================================================= */

static inline float v8_f16_to_f32(uint16_t h) {
    return q4_img_flux2k_v8_f16_to_f32(h);
}

static inline float v8_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float v8_read_svd_u16(const uint8_t *p, uint16_t svd_qtype) {
    uint16_t bits = 0u;
    memcpy(&bits, p, sizeof(bits));
    return (svd_qtype == (uint16_t)Q4_QT_BF16) ? v8_bf16_to_f32(bits) : v8_f16_to_f32(bits);
}

static inline float v8_exp2_neg_bias(int8_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - (int32_t)bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void v8_fwht64_apply_row(float *dst, const float *src, uint32_t K,
                                uint32_t seed, int inverse) {
    const uint64_t sign_lo = (seed == Q4_FWHT_SEED_CANONICAL) ? Q4_FWHT_SIGN_LO : 0ULL;
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        float buf[64];
        for (uint32_t i = 0u; i < 64u; i++) {
            float v = src[k0 + i];
            if (!inverse && ((sign_lo >> i) & 1ULL)) v = -v;
            buf[i] = v;
        }
        for (uint32_t step = 1u; step < 64u; step <<= 1) {
            for (uint32_t base = 0u; base < 64u; base += (step << 1)) {
                for (uint32_t j = 0u; j < step; j++) {
                    float a = buf[base + j];
                    float b = buf[base + j + step];
                    buf[base + j]        = a + b;
                    buf[base + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0u; i < 64u; i++) {
            float v = buf[i] * 0.125f;
            if (inverse && ((sign_lo >> i) & 1ULL)) v = -v;
            dst[k0 + i] = v;
        }
    }
}

static uint64_t v8_mat_bytes_analytical(uint32_t N, uint32_t K, int is_s8_chained, uint32_t svd_rank) {
    if (is_s8_chained) {
        uint32_t kt = (K <= 4096u) ? K : 3072u;
        if (K % kt != 0u) kt = 1024u;
        uint64_t units = (uint64_t)(N / 64u) * (uint64_t)(K / kt);
        return 128ULL + units * ((uint64_t)64u * kt + 1024ULL + 256ULL);
    }
    uint64_t units = (uint64_t)(N / 64u) * (uint64_t)(K / 64u);
    uint64_t w4_b  = 128ULL + units * (2048ULL + 256ULL);
    uint64_t svd_b = ((uint64_t)N * svd_rank + (uint64_t)svd_rank * K) * 2ULL;
    return w4_b + svd_b;
}

/* =========================================================================
 * 1. Universal 8 GB / 16 GB Memory-Tier Planner
 * ========================================================================= */

uint32_t q4_img_flux2k_v8_compute_trim_ntxt(uint32_t active_tok,
                                            uint32_t min_ntxt,
                                            uint32_t max_ntxt) {
    if (min_ntxt == 0u) min_ntxt = 32u;
    if (max_ntxt < min_ntxt) max_ntxt = min_ntxt;
    if (active_tok == 0u) return min_ntxt;
    /* #205 [PR192-2]: Align in uint64_t so large active_tok never wraps uint32_t! */
    uint64_t aligned64 = ((uint64_t)active_tok + 31ULL) & ~31ULL;
    if (aligned64 < (uint64_t)min_ntxt) aligned64 = (uint64_t)min_ntxt;
    if (aligned64 > (uint64_t)max_ntxt) aligned64 = (uint64_t)max_ntxt;
    return (uint32_t)aligned64;
}

int q4_img_flux2k_v8_plan_memory(uint32_t ram_total_mib,
                                 q4_img_flux2k_v8_profile_t profile,
                                 uint32_t img_h,
                                 uint32_t img_w,
                                 uint32_t active_txt_tok,
                                 uint32_t n_ref_images,
                                 q4_img_flux2k_v8_mem_plan_t *out_plan) {
    if (!out_plan) return Q4_ERR_INVALID_ARG;
    memset(out_plan, 0, sizeof(*out_plan));

    if (ram_total_mib < 4096u || img_h < 64u || img_w < 64u ||
        (img_h & 15u) != 0u || (img_w & 15u) != 0u || img_h > 4096u || img_w > 4096u ||
        n_ref_images > 8u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (profile != Q4_IMG_FLUX2K_V8_PROF_UNIVERSAL_8GB &&
        profile != Q4_IMG_FLUX2K_V8_PROF_PRO_16GB) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t H   = 3072u;
    const uint32_t MLP = 9216u;
    const uint32_t r   = 32u;
    const int is_pro   = (profile == Q4_IMG_FLUX2K_V8_PROF_PRO_16GB) ? 1 : 0;

    /* 9 pinned BF16 globals (matches pack_flux2_klein_v8.py exactly) */
    const uint64_t dit_global_b = (
        (uint64_t)H * 128ULL + (uint64_t)H * 7680ULL + (uint64_t)H * 256ULL +
        (uint64_t)H * H + (uint64_t)(6u * H + 6u * H + 3u * H + 2u * H) * H +
        128ULL * H
    ) * 2ULL;

    uint64_t dit_blk_b = 0ULL;
    for (uint32_t b = 0u; b < 5u; b++) {
        int a_s8 = is_pro ? 1 : 0;
        int f_s8 = (is_pro && b == 0u) ? 1 : 0;
        dit_blk_b += 2ULL * (
            v8_mat_bytes_analytical(3u * H, H, a_s8, r) +
            v8_mat_bytes_analytical(H, H, a_s8, r) +
            v8_mat_bytes_analytical(2u * MLP, H, f_s8, r) +
            v8_mat_bytes_analytical(H, MLP, f_s8, r)
        );
    }
    for (uint32_t b = 0u; b < 20u; b++) {
        int s_s8 = (is_pro && b == 19u) ? 1 : 0;
        dit_blk_b += v8_mat_bytes_analytical(3u * H + 2u * MLP, H, s_s8, r) +
                     v8_mat_bytes_analytical(H, H + MLP, s_s8, r);
    }
    const uint64_t dit_total_b = dit_global_b + dit_blk_b;

    /* 27-layer Qwen3-4B TE: W4_G64_CROT + O_DIRECT embed_tokens (Q8 for 8GB, BF16 for Pro) */
    const uint64_t te_layer_b =
        v8_mat_bytes_analytical(4096u, 2560u, 0, 0u) +
        2ULL * v8_mat_bytes_analytical(1024u, 2560u, 0, 0u) +
        v8_mat_bytes_analytical(2560u, 4096u, 0, 0u) +
        2ULL * v8_mat_bytes_analytical(9728u, 2560u, 0, 0u) +
        v8_mat_bytes_analytical(2560u, 9728u, 0, 0u);
    const uint64_t vocab = 151936ULL;
    const uint64_t te_embed_b = is_pro
                              ? (vocab * 2560ULL * 2ULL)
                              : ((vocab * 2560ULL * 33ULL) / 32ULL);
    const uint64_t te_total_b  = 27ULL * te_layer_b + te_embed_b;
    const uint64_t vae_total_b = 246ULL * 1024ULL * 1024ULL; /* ~0.24 GiB */

    const uint64_t mib = 1024ULL * 1024ULL;
    const uint32_t dit_mib = (uint32_t)((dit_total_b + mib - 1ULL) / mib);
    const uint32_t te_mib  = (uint32_t)((te_total_b  + mib - 1ULL) / mib);
    const uint32_t vae_mib = (uint32_t)((vae_total_b + mib - 1ULL) / mib);

    /* Largest single double-block weight footprint for 2-slab streaming */
    const uint64_t max_dbl_b = 2ULL * (
        v8_mat_bytes_analytical(3u * H, H, is_pro ? 1 : 0, r) +
        v8_mat_bytes_analytical(H, H, is_pro ? 1 : 0, r) +
        v8_mat_bytes_analytical(2u * MLP, H, 0, r) +
        v8_mat_bytes_analytical(H, MLP, 0, r)
    );

    const uint32_t img_hp = img_h >> 4;
    const uint32_t img_wp = img_w >> 4;
    const uint32_t img_tok = img_hp * img_wp;
    const uint32_t ref_tok = n_ref_images * img_tok;
    const uint32_t n_txt_trim = q4_img_flux2k_v8_compute_trim_ntxt(active_txt_tok, 32u, 512u);
    /* DiT keeps full n_txt=512 by default (Flux2Transformer2DModel uses <|endoftext|>
     * pad tokens as learned attention sinks; trimming is lossless for Qwen3-4B TE only). */
    const uint32_t tot_tok = 512u + img_tok + ref_tok;

    /* Activation/scratch scaling with sequence length (~246 MiB @ 1536 tok, scales linearly) */
    const uint32_t act_mib = 180u + (uint32_t)(((uint64_t)tot_tok * 64ULL) / 1024ULL);

    /* Choose resident mode only when >= 12 GiB RAM and dit + act + 2048 reserve fits cleanly */
    const uint32_t lmkd_res = 2048u;
    const uint32_t resident_peak = dit_mib + act_mib + 420u;
    const uint32_t stream_peak   = (uint32_t)(((2ULL * max_dbl_b + mib - 1ULL) / mib)) +
                                   act_mib + 160u + 1075u;

    q4_img_flux2k_v8_mem_mode_t mode = Q4_IMG_FLUX2K_V8_MEM_STREAM_2SLAB;
    uint32_t peak_mib = stream_peak;
    if (ram_total_mib >= 12288u && (resident_peak + lmkd_res) <= ram_total_mib) {
        mode = Q4_IMG_FLUX2K_V8_MEM_RESIDENT_16GB;
        peak_mib = resident_peak;
    }

    out_plan->profile            = profile;
    out_plan->mem_mode           = mode;
    out_plan->ram_total_mib      = ram_total_mib;
    out_plan->lmkd_reserve_mib   = lmkd_res;
    out_plan->dit_disk_mib       = dit_mib;
    out_plan->te_27l_disk_mib    = te_mib;
    out_plan->vae_disk_mib       = vae_mib;
    out_plan->total_download_mib = dit_mib + te_mib + vae_mib;
    out_plan->peak_ram_mib       = peak_mib;
    out_plan->n_txt_full         = 512u;
    out_plan->n_txt_trimmed      = n_txt_trim;
    out_plan->img_tokens         = img_tok;
    out_plan->ref_tokens         = ref_tok;
    out_plan->total_seq_tokens   = tot_tok;
    out_plan->fits_lmkd_budget   = (peak_mib + lmkd_res <= ram_total_mib) ? 1u : 0u;
    out_plan->fits_8gb_ceiling   = (peak_mib < 2560u) ? 1u : 0u;
    return Q4_OK;
}

/* =========================================================================
 * 2. Exact n_txt Pad-Trim & 4D Interleaved mRoPE Builder
 * ========================================================================= */

int q4_img_flux2k_v8_trim_prompt_embeds(float *dst,
                                        uint32_t dst_cap_tokens,
                                        const float *src,
                                        uint32_t full_n_txt,
                                        uint32_t active_tok,
                                        uint32_t embed_dim,
                                        uint32_t *out_trimmed_n_txt) {
    if (!dst || !src || !out_trimmed_n_txt || full_n_txt == 0u || embed_dim == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (active_tok > full_n_txt) return Q4_ERR_INVALID_ARG;
    /* #205 [PR192-2]: Reject 32-bit alignment wrap or trimmed < active_tok before memmove! */
    const uint64_t aligned64 = (active_tok > 0u) ? (((uint64_t)active_tok + 31ULL) & ~31ULL) : 32ULL;
    if (aligned64 > (uint64_t)UINT32_MAX || aligned64 < (uint64_t)active_tok) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t trimmed = q4_img_flux2k_v8_compute_trim_ntxt(active_tok, 32u, full_n_txt);
    if (trimmed < active_tok || trimmed > dst_cap_tokens) return Q4_ERR_INVALID_ARG;

    /* Overflow-safe byte size check */
    const uint64_t row_bytes64 = (uint64_t)embed_dim * (uint64_t)sizeof(float);
    if (row_bytes64 > (uint64_t)SIZE_MAX / (uint64_t)trimmed) return Q4_ERR_INVALID_ARG;

    if (active_tok > 0u) {
        memmove(dst, src, (size_t)((uint64_t)active_tok * row_bytes64));
    }
    if (trimmed > active_tok) {
        memset(dst + (size_t)active_tok * embed_dim, 0,
               (size_t)((uint64_t)(trimmed - active_tok) * row_bytes64));
    }
    *out_trimmed_n_txt = trimmed;
    return Q4_OK;
}

int q4_img_flux2k_v8_build_mrope_4d(uint32_t n_txt,
                                    uint32_t img_hp,
                                    uint32_t img_wp,
                                    const q4_img_flux2k_ref_grid_t *refs,
                                    uint32_t n_refs,
                                    float theta,
                                    float *cos_out,
                                    float *sin_out,
                                    uint32_t max_tokens,
                                    uint32_t *out_n_tokens) {
    if (!cos_out || !sin_out || !out_n_tokens) return Q4_ERR_INVALID_ARG;
    if (img_hp == 0u || img_wp == 0u || (n_refs > 0u && !refs)) return Q4_ERR_INVALID_ARG;
    if (!isfinite(theta)) return Q4_ERR_INVALID_ARG;
    if (theta <= 0.0f) theta = 2000.0f;

    if (n_txt > max_tokens) return Q4_ERR_INVALID_ARG;
    uint64_t total64 = (uint64_t)n_txt;
    const uint64_t img_tok64 = (uint64_t)img_hp * (uint64_t)img_wp;
    if (img_tok64 > (uint64_t)max_tokens - total64) return Q4_ERR_INVALID_ARG;
    total64 += img_tok64;
    for (uint32_t r = 0u; r < n_refs; r++) {
        if (refs[r].h_patches == 0u || refs[r].w_patches == 0u) return Q4_ERR_INVALID_ARG;
        const uint64_t r_tok64 = (uint64_t)refs[r].h_patches * (uint64_t)refs[r].w_patches;
        if (r_tok64 > (uint64_t)max_tokens - total64) return Q4_ERR_INVALID_ARG;
        total64 += r_tok64;
    }
    if (total64 == 0ULL) return Q4_ERR_INVALID_ARG;

    /* 4 axes x 32 dims = 128 head_dim => 16 complex pairs per axis (64 total) */
    double inv_freq[16];
    const double log_theta = log((double)theta);
    for (uint32_t p = 0u; p < 16u; p++) {
        inv_freq[p] = exp(-((double)(2u * p) / 32.0) * log_theta);
    }

    uint32_t tok = 0u;
    /* 1. Text tokens: pos = (0, 0, 0, l) */
    for (uint32_t l = 0u; l < n_txt; l++, tok++) {
        float *co = cos_out + (size_t)tok * 64u;
        float *so = sin_out + (size_t)tok * 64u;
        for (uint32_t p = 0u; p < 48u; p++) {
            co[p] = 1.0f;
            so[p] = 0.0f;
        }
        for (uint32_t p = 0u; p < 16u; p++) {
            double ang = (double)l * inv_freq[p];
            co[48u + p] = (float)cos(ang);
            so[48u + p] = (float)sin(ang);
        }
    }

    /* 2. Target image patches: pos = (0, y, x, 0) */
    for (uint32_t y = 0u; y < img_hp; y++) {
        for (uint32_t x = 0u; x < img_wp; x++, tok++) {
            float *co = cos_out + (size_t)tok * 64u;
            float *so = sin_out + (size_t)tok * 64u;
            for (uint32_t p = 0u; p < 16u; p++) {
                double ay = (double)y * inv_freq[p];
                double ax = (double)x * inv_freq[p];
                co[0u  + p] = 1.0f;            so[0u  + p] = 0.0f;
                co[16u + p] = (float)cos(ay);  so[16u + p] = (float)sin(ay);
                co[32u + p] = (float)cos(ax);  so[32u + p] = (float)sin(ax);
                co[48u + p] = 1.0f;            so[48u + p] = 0.0f;
            }
        }
    }

    /* 3. Multi-ref / Arabic glyph conditioning slots: pos = (10 + 10*r, y, x, 0) */
    for (uint32_t r = 0u; r < n_refs; r++) {
        const uint32_t t_id = (refs[r].axis0_id != 0u) ? refs[r].axis0_id : (10u + 10u * r);
        for (uint32_t y = 0u; y < refs[r].h_patches; y++) {
            for (uint32_t x = 0u; x < refs[r].w_patches; x++, tok++) {
                float *co = cos_out + (size_t)tok * 64u;
                float *so = sin_out + (size_t)tok * 64u;
                for (uint32_t p = 0u; p < 16u; p++) {
                    double at = (double)t_id * inv_freq[p];
                    double ay = (double)y * inv_freq[p];
                    double ax = (double)x * inv_freq[p];
                    co[0u  + p] = (float)cos(at);  so[0u  + p] = (float)sin(at);
                    co[16u + p] = (float)cos(ay);  so[16u + p] = (float)sin(ay);
                    co[32u + p] = (float)cos(ax);  so[32u + p] = (float)sin(ax);
                    co[48u + p] = 1.0f;            so[48u + p] = 0.0f;
                }
            }
        }
    }

    *out_n_tokens = tok;
    return Q4_OK;
}

/* =========================================================================
 * 3. IEEE 802.3 CRC32 & Fail-Closed Q4C2 Verifier / Dequantizer / Ref GEMM
 * ========================================================================= */

uint32_t q4_img_flux2k_v8_crc32(const uint8_t *data, size_t len) {
    static const uint32_t k_tab[256] = {
        0x00000000u,0x77073096u,0xEE0E612Cu,0x990951BAu,0x076DC419u,0x706AF48Fu,0xE963A535u,0x9E6495A3u,
        0x0EDB8832u,0x79DCB8A4u,0xE0D5E91Eu,0x97D2D988u,0x09B64C2Bu,0x7EB17CBDu,0xE7B82D07u,0x90BF1D91u,
        0x1DB71064u,0x6AB020F2u,0xF3B97148u,0x84BE41DEu,0x1ADAD47Du,0x6DDDE4EBu,0xF4D4B551u,0x83D385C7u,
        0x136C9856u,0x646BA8C0u,0xFD62F97Au,0x8A65C9ECu,0x14015C4Fu,0x63066CD9u,0xFA0F3D63u,0x8D080DF5u,
        0x3B6E20C8u,0x4C69105Eu,0xD56041E4u,0xA2677172u,0x3C03E4D1u,0x4B04D447u,0xD20D85FDu,0xA50AB56Bu,
        0x35B5A8FAu,0x42B2986Cu,0xDBBBC9D6u,0xACBCF940u,0x32D86CE3u,0x45DF5C75u,0xDCD60DCFu,0xABD13D59u,
        0x26D930ACu,0x51DE003Au,0xC8D75180u,0xBFD06116u,0x21B4F4B5u,0x56B3C423u,0xCFBA9599u,0xB8BDA50Fu,
        0x2802B89Eu,0x5F058808u,0xC60CD9B2u,0xB10BE924u,0x2F6F7C87u,0x58684C11u,0xC1611DABu,0xB6662D3Du,
        0x76DC4190u,0x01DB7106u,0x98D220BCu,0xEFD5102Au,0x71B18589u,0x06B6B51Fu,0x9FBFE4A5u,0xE8B8D433u,
        0x7807C9A2u,0x0F00F934u,0x9609A88Eu,0xE10E9818u,0x7F6A0DBBu,0x086D3D2Du,0x91646C97u,0xE6635C01u,
        0x6B6B51F4u,0x1C6C6162u,0x856530D8u,0xF262004Eu,0x6C0695EDu,0x1B01A57Bu,0x8208F4C1u,0xF50FC457u,
        0x65B0D9C6u,0x12B7E950u,0x8BBEB8EAu,0xFCB9887Cu,0x62DD1DDFu,0x15DA2D49u,0x8CD37CF3u,0xFBD44C65u,
        0x4DB26158u,0x3AB551CEu,0xA3BC0074u,0xD4BB30E2u,0x4ADFA541u,0x3DD895D7u,0xA4D1C46Du,0xD3D6F4FBu,
        0x4369E96Au,0x346ED9FCu,0xAD678846u,0xDA60B8D0u,0x44042D73u,0x33031DE5u,0xAA0A4C5Fu,0xDD0D7CC9u,
        0x5005713Cu,0x270241AAu,0xBE0B1010u,0xC90C2086u,0x5768B525u,0x206F85B3u,0xB966D409u,0xCE61E49Fu,
        0x5EDEF90Eu,0x29D9C998u,0xB0D09822u,0xC7D7A8B4u,0x59B33D17u,0x2EB40D81u,0xB7BD5C3Bu,0xC0BA6CADu,
        0xEDB88320u,0x9ABFB3B6u,0x03B6E20Cu,0x74B1D29Au,0xEAD54739u,0x9DD277AFu,0x04DB2615u,0x73DC1683u,
        0xE3630B12u,0x94643B84u,0x0D6D6A3Eu,0x7A6A5AA8u,0xE40ECF0Bu,0x9309FF9Du,0x0A00AE27u,0x7D079EB1u,
        0xF00F9344u,0x8708A3D2u,0x1E01F268u,0x6906C2FEu,0xF762575Du,0x806567CBu,0x196C3671u,0x6E6B06E7u,
        0xFED41B76u,0x89D32BE0u,0x10DA7A5Au,0x67DD4ACCu,0xF9B9DF6Fu,0x8EBEEFF9u,0x17B7BE43u,0x60B08ED5u,
        0xD6D6A3E8u,0xA1D1937Eu,0x38D8C2C4u,0x4FDFF252u,0xD1BB67F1u,0xA6BC5767u,0x3FB506DDu,0x48B2364Bu,
        0xD80D2BDAu,0xAF0A1B4Cu,0x36034AF6u,0x41047A60u,0xDF60EFC3u,0xA867DF55u,0x316E8EEFu,0x4669BE79u,
        0xCB61B38Cu,0xBC66831Au,0x256FD2A0u,0x5268E236u,0xCC0C7795u,0xBB0B4703u,0x220216B9u,0x5505262Fu,
        0xC5BA3BBEu,0xB2BD0B28u,0x2BB45A92u,0x5CB36A04u,0xC2D7FFA7u,0xB5D0CF31u,0x2CD99E8Bu,0x5BDEAE1Du,
        0x9B64C2B0u,0xEC63F226u,0x756AA39Cu,0x026D930Au,0x9C0906A9u,0xEB0E363Fu,0x72076785u,0x05005713u,
        0x95BF4A82u,0xE2B87A14u,0x7BB12BAEu,0x0CB61B38u,0x92D28E9Bu,0xE5D5BE0Du,0x7CDCEFB7u,0x0BDBDF21u,
        0x86D3D2D4u,0xF1D4E242u,0x68DDB3F8u,0x1FDA836Eu,0x81BE16CDu,0xF6B9265Bu,0x6FB077E1u,0x18B74777u,
        0x88085AE6u,0xFF0F6A70u,0x66063BCAu,0x11010B5Cu,0x8F659EFFu,0xF862AE69u,0x616BFFD3u,0x166CCF45u,
        0xA00AE278u,0xD70DD2EEu,0x4E048354u,0x3903B3C2u,0xA7672661u,0xD06016F7u,0x4969474Du,0x3E6E77DBu,
        0xAED16A4Au,0xD9D65ADCu,0x40DF0B66u,0x37D83BF0u,0xA9BCAE53u,0xDEBB9EC5u,0x47B2CF7Fu,0x30B5FFE9u,
        0xBDBDF21Cu,0xCABAC28Au,0x53B39330u,0x24B4A3A6u,0xBAD03605u,0xCDD70693u,0x54DE5729u,0x23D967BFu,
        0xB3667A2Eu,0xC4614AB8u,0x5D681B02u,0x2A6F2B94u,0xB40BBE37u,0xC30C8EA1u,0x5A05DF1Bu,0x2D02EF8Du
    };
    if (!data && len > 0u) return 0u;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc = (crc >> 8) ^ k_tab[(crc ^ (uint32_t)data[i]) & 0xFFu];
    }
    return ~crc;
}

int q4_img_flux2k_v8_verify_cv2_blob(const uint8_t *blob,
                                     size_t blob_bytes,
                                     q4_hmx_cv2_hdr_t *out_hdr) {
    if (!blob || blob_bytes < Q4_HMX_CV2_HDR_BYTES) return Q4_ERR_INVALID_ARG;
    q4_hmx_cv2_hdr_t hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    if (q4_hmx_cv2_validate_hdr(&hdr, (uint64_t)blob_bytes) != 0) {
        return Q4_ERR_INVALID_ARG;
    }

    if ((hdr.flags & Q4_HMX_CV2_FLAG_HAS_CRC32) != 0u) {
        uint32_t calc = q4_img_flux2k_v8_crc32(blob + Q4_HMX_CV2_HDR_BYTES,
                                               (size_t)hdr.total_bytes - Q4_HMX_CV2_HDR_BYTES);
        if (calc != hdr.crc32_payload) return Q4_ERR_INVALID_ARG;
    }

    const uint64_t n_units = (uint64_t)hdr.n_blk64 * (uint64_t)hdr.n_k_chunks;

    /* Validate precomputed bias_hilo exponent shift & ib invariants */
    if ((hdr.flags & Q4_HMX_CV2_FLAG_HAS_BIAS_HILO) != 0u) {
        for (uint64_t u = 0ULL; u < n_units; u++) {
            const uint8_t *bp = blob + hdr.bias_off + (size_t)(u * Q4_HMX_CV2_BIAS_HILO_BYTES);
            for (uint32_t half = 0u; half < 2u; half++) {
                const uint8_t *hp = bp + (size_t)half * 512u;
                for (uint32_t c = 0u; c < 32u; c++) {
                    uint32_t exp_hi = 0u, ib_hi = 0u, exp_lo = 0u, ib_lo = 0u;
                    memcpy(&exp_hi, hp + 0u   + (size_t)c * 4u, 4u);
                    memcpy(&ib_hi,  hp + 128u + (size_t)c * 4u, 4u);
                    memcpy(&exp_lo, hp + 256u + (size_t)c * 4u, 4u);
                    memcpy(&ib_lo,  hp + 384u + (size_t)c * 4u, 4u);
                    if ((exp_hi & 0x3FFu) != 0u || (exp_hi >> 10) > 16u) {
                        return Q4_ERR_INVALID_ARG;
                    }
                    uint32_t p_sh = 16u - (exp_hi >> 10);
                    if (exp_lo != ((24u - p_sh) << 10) || ib_hi != ib_lo) {
                        return Q4_ERR_INVALID_ARG;
                    }
                }
            }
        }
    }

    /* Validate finite FP32 sc_eff sidecar */
    if ((hdr.flags & Q4_HMX_CV2_FLAG_HAS_SC_EFF) != 0u) {
        for (uint64_t u = 0ULL; u < n_units; u++) {
            const uint8_t *sp = blob + hdr.sceff_off + (size_t)(u * Q4_HMX_CV2_SCEFF_BYTES);
            for (uint32_t c = 0u; c < 64u; c++) {
                float sc_v = 0.0f;
                memcpy(&sc_v, sp + (size_t)c * 4u, 4u);
                if (!isfinite(sc_v)) return Q4_ERR_INVALID_ARG;
            }
        }
    }

    /* Validate finite FP32 s_row in raw stats sidecar */
    if ((hdr.flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
        for (uint64_t u = 0ULL; u < n_units; u++) {
            const uint8_t *stp = blob + hdr.stats_off + (size_t)(u * Q4_HMX_CV2_STATS_BYTES) + 512u;
            for (uint32_t c = 0u; c < 64u; c++) {
                float sr_v = 0.0f;
                memcpy(&sr_v, stp + (size_t)c * 4u, 4u);
                if (!isfinite(sr_v)) return Q4_ERR_INVALID_ARG;
            }
        }
    }

    /* Validate finite FP16/BF16 weights in companion SVD factors */
    if ((hdr.flags & Q4_HMX_CV2_FLAG_HAS_SVD) != 0u && hdr.svd_rank > 0u) {
        const size_t a_cnt = (size_t)hdr.n_rows * (size_t)hdr.svd_rank;
        const size_t b_cnt = (size_t)hdr.svd_rank * (size_t)hdr.k_cols;
        const uint8_t *ap = blob + hdr.svd_a_off;
        const uint8_t *bp = blob + hdr.svd_b_off;
        for (size_t i = 0u; i < a_cnt; i++) {
            if (!isfinite(v8_read_svd_u16(ap + i * 2u, hdr.svd_qtype))) return Q4_ERR_INVALID_ARG;
        }
        for (size_t i = 0u; i < b_cnt; i++) {
            if (!isfinite(v8_read_svd_u16(bp + i * 2u, hdr.svd_qtype))) return Q4_ERR_INVALID_ARG;
        }
    }

    /* Non-FTZ FP16 scale audit for W4_G64_CROT compact metadata */
    if (hdr.fmt == (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT &&
        (hdr.flags & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) != 0u) {
        for (uint64_t u = 0ULL; u < n_units; u++) {
            const uint8_t *mp = blob + hdr.sceff_off + (size_t)(u * Q4_HMX_CV2_W4_META_BYTES);
            for (uint32_t c = 0u; c < 64u; c++) {
                uint16_t s16 = 0u;
                memcpy(&s16, mp + (size_t)c * 2u, 2u);
                uint32_t exp5 = (s16 >> 10) & 0x1Fu;
                uint32_t man  = s16 & 0x03FFu;
                if (exp5 == 31u || (exp5 == 0u && man != 0u)) {
                    return Q4_ERR_INVALID_ARG; /* NaN / Inf / subnormal rejected! */
                }
            }
        }
    }

    if (out_hdr) *out_hdr = hdr;
    return Q4_OK;
}

int q4_img_flux2k_v8_dequant_cv2_row(const q4_hmx_cv2_hdr_t *h,
                                     const uint8_t *blob,
                                     uint32_t row,
                                     float *w_row_out,
                                     float *tmp_k_opt) {
    if (!h || !blob || !w_row_out || row >= h->n_rows) return Q4_ERR_INVALID_ARG;
    const uint32_t K        = h->k_cols;
    const uint32_t b        = row >> 6;
    const uint32_t lc       = row & 63u;
    const uint32_t half     = lc >> 5;
    const uint32_t c32      = lc & 31u;
    const float    inv_sh   = v8_exp2_neg_bias(h->scale_exp_bias);
    const int      use_fwht = ((h->flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u) ? 1 : 0;
    if (use_fwht && !tmp_k_opt) return Q4_ERR_INVALID_ARG;
    float *dst_row = use_fwht ? tmp_k_opt : w_row_out;

    if (h->fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
        const uint32_t kt     = h->k_tile;
        const uint32_t ng     = kt >> 6;
        const size_t   half_b = (size_t)32u * kt;
        for (uint32_t ki = 0u; ki < h->n_k_chunks; ki++) {
            const uint32_t unit = b * h->n_k_chunks + ki;
            const int8_t  *w_h  = (const int8_t *)(blob + h->wgt_off +
                                  (size_t)unit * h->blk_wgt_stride + (size_t)half * half_b);
            float s_row = 1.0f;
            if ((h->flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
                memcpy(&s_row, blob + h->stats_off + (size_t)unit * Q4_HMX_CV2_STATS_BYTES +
                       512u + (size_t)lc * 4u, 4u);
            } else if ((h->flags & (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_BIAS_HILO)) ==
                       (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_BIAS_HILO)) {
                float sc_eff = 0.0f;
                uint32_t exp_hi = 0u;
                memcpy(&sc_eff, blob + h->sceff_off + (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES +
                       (size_t)lc * 4u, 4u);
                memcpy(&exp_hi, blob + h->bias_off + (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES +
                       (size_t)half * 512u + (size_t)c32 * 4u, 4u);
                uint32_t e_hi = exp_hi >> 10;
                if (e_hi > 16u) return Q4_ERR_INVALID_ARG;
                uint32_t p_sh = 16u - e_hi;
                s_row = sc_eff * ldexpf(1.0f, -(int)p_sh);
            }
            for (uint32_t g = 0u; g < ng; g++) {
                const int8_t *cg = w_h + (size_t)g * 2048u;
                for (uint32_t k = 0u; k < 64u; k++) {
                    dst_row[ki * kt + g * 64u + k] =
                        (float)cg[q4_hmx_cv2_s8_crot_idx(c32, k)] * s_row;
                }
            }
        }
    } else if (h->fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_G64) {
        for (uint32_t g = 0u; g < h->n_k_chunks; g++) {
            const uint32_t unit = b * h->n_k_chunks + g;
            const int8_t  *cg   = (const int8_t *)(blob + h->wgt_off +
                                  (size_t)unit * 4096u + (size_t)half * 2048u);
            float s_g = 1.0f;
            if ((h->flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
                memcpy(&s_g, blob + h->stats_off + (size_t)unit * Q4_HMX_CV2_STATS_BYTES +
                       512u + (size_t)lc * 4u, 4u);
            } else {
                float sc_eff = 0.0f;
                uint32_t exp_hi = 0u;
                memcpy(&sc_eff, blob + h->sceff_off + (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES +
                       (size_t)lc * 4u, 4u);
                memcpy(&exp_hi, blob + h->bias_off + (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES +
                       (size_t)half * 512u + (size_t)c32 * 4u, 4u);
                uint32_t e_hi = exp_hi >> 10;
                if (e_hi > 16u) return Q4_ERR_INVALID_ARG;
                uint32_t p_sh = 16u - e_hi;
                s_g = sc_eff * ldexpf(1.0f, -(int)p_sh);
            }
            for (uint32_t k = 0u; k < 64u; k++) {
                dst_row[g * 64u + k] = (float)cg[q4_hmx_cv2_s8_crot_idx(c32, k)] * s_g;
            }
        }
    } else { /* Q4_HMX_CV2_FMT_W4_G64_CROT */
        for (uint32_t g = 0u; g < h->n_k_chunks; g++) {
            const uint32_t unit = b * h->n_k_chunks + g;
            const uint8_t *wh   = blob + h->wgt_off + (size_t)unit * 2048u + (size_t)half * 1024u;
            uint16_t s16 = 0u;
            memcpy(&s16, blob + h->sceff_off + (size_t)unit * Q4_HMX_CV2_W4_META_BYTES +
                   (size_t)lc * 2u, 2u);
            float s_g = v8_f16_to_f32(s16) * inv_sh;
            for (uint32_t k = 0u; k < 64u; k++) {
                uint32_t idx  = q4_hmx_cv2_s8_crot_idx(c32, k);
                uint32_t k4   = idx >> 7;
                uint32_t lane = idx & 127u;
                uint8_t  pk   = wh[(size_t)(k4 >> 1) * 128u + lane];
                uint32_t q4   = (k4 & 1u) ? ((uint32_t)pk >> 4) : ((uint32_t)pk & 0x0Fu);
                int32_t  s8   = (int32_t)(q4 * 2u) - 15;
                dst_row[g * 64u + k] = (float)s8 * s_g;
            }
        }
    }

    if (use_fwht) {
        v8_fwht64_apply_row(w_row_out, tmp_k_opt, K, h->fwht_seed, 1);
    }
    return Q4_OK;
}

int q4_img_flux2k_v8_dequant_cv2(const uint8_t *blob,
                                 size_t blob_bytes,
                                 float *w_out_f32,
                                 size_t w_out_elems) {
    if (!w_out_f32) return Q4_ERR_INVALID_ARG;
    q4_hmx_cv2_hdr_t h;
    int vrc = q4_img_flux2k_v8_verify_cv2_blob(blob, blob_bytes, &h);
    if (vrc != Q4_OK) return vrc;

    const uint64_t elems64 = (uint64_t)h.n_rows * (uint64_t)h.k_cols;
    if (elems64 > (uint64_t)w_out_elems) return Q4_ERR_INVALID_ARG;

    const uint32_t N = h.n_rows;
    const uint32_t K = h.k_cols;
    const int use_fwht = ((h.flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u) ? 1 : 0;

    float *row_tmp = use_fwht ? (float *)calloc((size_t)K, sizeof(float)) : NULL;
    if (use_fwht && !row_tmp) return Q4_ERR_INTERNAL;
    memset(w_out_f32, 0, (size_t)elems64 * sizeof(float));

    for (uint32_t row = 0u; row < N; row++) {
        int rrc = q4_img_flux2k_v8_dequant_cv2_row(&h, blob, row,
                                                   w_out_f32 + (size_t)row * K,
                                                   row_tmp);
        if (rrc != Q4_OK) {
            free(row_tmp);
            return rrc;
        }
    }

    if ((h.flags & Q4_HMX_CV2_FLAG_HAS_SVD) != 0u && h.svd_rank > 0u) {
        const uint32_t r = h.svd_rank;
        const uint8_t *a_base = blob + h.svd_a_off;
        const uint8_t *b_base = blob + h.svd_b_off;
        for (uint32_t n = 0u; n < N; n++) {
            float *wr = w_out_f32 + (size_t)n * K;
            for (uint32_t j = 0u; j < r; j++) {
                float a_nj = v8_read_svd_u16(a_base + ((size_t)n * r + j) * 2u, h.svd_qtype);
                const uint8_t *bj = b_base + ((size_t)j * K) * 2u;
                for (uint32_t k = 0u; k < K; k++) {
                    wr[k] += a_nj * v8_read_svd_u16(bj + (size_t)k * 2u, h.svd_qtype);
                }
            }
        }
    }

    free(row_tmp);
    return Q4_OK;
}

int q4_img_flux2k_v8_gemm_cv2_ref(const uint8_t *blob,
                                  size_t blob_bytes,
                                  const float *X,
                                  float *Y,
                                  const float *bias,
                                  uint32_t M,
                                  uint32_t y_stride,
                                  int accum,
                                  float epi_mul) {
    if (!X || !Y || M == 0u) return Q4_ERR_INVALID_ARG;
    q4_hmx_cv2_hdr_t h;
    int vrc = q4_img_flux2k_v8_verify_cv2_blob(blob, blob_bytes, &h);
    if (vrc != Q4_OK) return vrc;

    const uint32_t N = h.n_rows;
    const uint32_t K = h.k_cols;
    const uint32_t ys = (y_stride != 0u) ? y_stride : N;
    if (ys < N) return Q4_ERR_INVALID_ARG;
    const float mul = (epi_mul != 0.0f) ? epi_mul : 1.0f;

    const size_t w_elems = (size_t)N * (size_t)K;
    float *W = (float *)calloc(w_elems, sizeof(float));
    if (!W) return Q4_ERR_INTERNAL;
    int drc = q4_img_flux2k_v8_dequant_cv2(blob, blob_bytes, W, w_elems);
    if (drc != Q4_OK) { free(W); return drc; }

    for (uint32_t m = 0u; m < M; m++) {
        const float *xm = X + (size_t)m * K;
        float       *ym = Y + (size_t)m * ys;
        for (uint32_t n = 0u; n < N; n++) {
            const float *wn = W + (size_t)n * K;
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                acc += (double)xm[k] * (double)wn[k];
            }
            float val = (float)acc * mul + (bias ? bias[n] : 0.0f);
            ym[n] = accum ? (ym[n] + val) : val;
        }
    }

    free(W);
    return Q4_OK;
}

/* =========================================================================
 * 3b. v4.1 Track 5B-FLUX2: ET_N/2 = 32 Interleaved Lossless Repacker & Ref
 * ========================================================================= */

int q4_img_flux2k_v8_repack_cv2_to_etn2(const uint8_t *src_blob,
                                        size_t src_bytes,
                                        uint8_t *dst_blob,
                                        size_t dst_cap,
                                        size_t *out_bytes) {
    if (out_bytes) *out_bytes = 0u;
    if (!src_blob || !dst_blob || src_blob == dst_blob) return Q4_ERR_INVALID_ARG;

    q4_hmx_cv2_hdr_t h;
    int vrc = q4_img_flux2k_v8_verify_cv2_blob(src_blob, src_bytes, &h);
    if (vrc != Q4_OK) return vrc;
    if (!q4_hmx_cv2_etn2_dims_valid(h.n_rows)) return Q4_ERR_INVALID_ARG;
    if (dst_cap < (size_t)h.total_bytes) return Q4_ERR_INVALID_ARG;

    /* Copy full container first (+0 B weight bloat!), preserving padding & svd_b */
    memcpy(dst_blob, src_blob, (size_t)h.total_bytes);
    if ((h.flags & Q4_HMX_CV2_FLAG_ETN2_SWIGLU) != 0u) {
        if (out_bytes) *out_bytes = (size_t)h.total_bytes;
        return Q4_OK;
    }

    const uint32_t n_blk64   = h.n_blk64;
    const uint32_t half_blk  = n_blk64 >> 1; /* blocks in gate half (and up half) */
    const uint32_t n_kc      = h.n_k_chunks;
    const size_t   wgt_half  = (size_t)(h.blk_wgt_stride >> 1);
    const int      has_bias  = ((h.flags & Q4_HMX_CV2_FLAG_HAS_BIAS_HILO) != 0u) ? 1 : 0;
    const int      has_sceff = ((h.flags & Q4_HMX_CV2_FLAG_HAS_SC_EFF) != 0u) ? 1 : 0;
    const int      has_w4m   = ((h.flags & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) != 0u) ? 1 : 0;
    const int      has_stats = ((h.flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) ? 1 : 0;

    for (uint32_t b_dst = 0u; b_dst < n_blk64; b_dst++) {
        const uint32_t b_src[2] = { b_dst >> 1, half_blk + (b_dst >> 1) };
        const uint32_t h_src[2] = { b_dst & 1u, b_dst & 1u };

        for (uint32_t ki = 0u; ki < n_kc; ki++) {
            const size_t u_dst = (size_t)b_dst * n_kc + ki;
            for (uint32_t h_dst = 0u; h_dst < 2u; h_dst++) {
                const size_t u_src = (size_t)b_src[h_dst] * n_kc + ki;
                const size_t hs    = (size_t)h_src[h_dst];

                /* 1. Weight crotons (half of blk_wgt_stride per 32-row half) */
                memcpy(dst_blob + h.wgt_off + u_dst * h.blk_wgt_stride + (size_t)h_dst * wgt_half,
                       src_blob + h.wgt_off + u_src * h.blk_wgt_stride + hs * wgt_half,
                       wgt_half);

                /* 2. Bias HI/LO sidecar (512 B per 32-row half) */
                if (has_bias) {
                    memcpy(dst_blob + h.bias_off + u_dst * Q4_HMX_CV2_BIAS_HILO_BYTES + (size_t)h_dst * 512u,
                           src_blob + h.bias_off + u_src * Q4_HMX_CV2_BIAS_HILO_BYTES + hs * 512u,
                           512u);
                }

                /* 3. Scale sidecar: FP32 sc_eff (128 B/half) or W4 compact meta (2 x 64 B/half) */
                if (has_sceff) {
                    memcpy(dst_blob + h.sceff_off + u_dst * Q4_HMX_CV2_SCEFF_BYTES + (size_t)h_dst * 128u,
                           src_blob + h.sceff_off + u_src * Q4_HMX_CV2_SCEFF_BYTES + hs * 128u,
                           128u);
                } else if (has_w4m) {
                    const uint8_t *ms = src_blob + h.sceff_off + u_src * Q4_HMX_CV2_W4_META_BYTES;
                    uint8_t       *md = dst_blob + h.sceff_off + u_dst * Q4_HMX_CV2_W4_META_BYTES;
                    memcpy(md + (size_t)h_dst * 64u,        ms + hs * 64u,        64u);
                    memcpy(md + 128u + (size_t)h_dst * 64u, ms + 128u + hs * 64u, 64u);
                }

                /* 4. Optional raw stats (sum_w + l1_w + s_row: 3 x 128 B/half) */
                if (has_stats) {
                    const uint8_t *ss = src_blob + h.stats_off + u_src * Q4_HMX_CV2_STATS_BYTES;
                    uint8_t       *sd = dst_blob + h.stats_off + u_dst * Q4_HMX_CV2_STATS_BYTES;
                    memcpy(sd +   0u + (size_t)h_dst * 128u, ss +   0u + hs * 128u, 128u);
                    memcpy(sd + 256u + (size_t)h_dst * 128u, ss + 256u + hs * 128u, 128u);
                    memcpy(sd + 512u + (size_t)h_dst * 128u, ss + 512u + hs * 128u, 128u);
                }
            }
        }

        /* 5. Companion SVD factor A[N, r] (interleave matching 32-row chunks; B[r, K] untouched!) */
        if ((h.flags & Q4_HMX_CV2_FLAG_HAS_SVD) != 0u && h.svd_rank > 0u) {
            const size_t blk32_b = (size_t)32u * (size_t)h.svd_rank * 2u;
            for (uint32_t h_dst = 0u; h_dst < 2u; h_dst++) {
                const size_t row_dst = (size_t)b_dst * 64u + (size_t)h_dst * 32u;
                const size_t row_src = (size_t)b_src[h_dst] * 64u + (size_t)h_src[h_dst] * 32u;
                memcpy(dst_blob + h.svd_a_off + row_dst * (size_t)h.svd_rank * 2u,
                       src_blob + h.svd_a_off + row_src * (size_t)h.svd_rank * 2u,
                       blk32_b);
            }
        }
    }

    h.flags |= Q4_HMX_CV2_FLAG_ETN2_SWIGLU;
    if ((h.flags & Q4_HMX_CV2_FLAG_HAS_CRC32) != 0u) {
        h.crc32_payload = q4_img_flux2k_v8_crc32(dst_blob + Q4_HMX_CV2_HDR_BYTES,
                                                 (size_t)h.total_bytes - Q4_HMX_CV2_HDR_BYTES);
    }
    memcpy(dst_blob, &h, sizeof(h));
    if (out_bytes) *out_bytes = (size_t)h.total_bytes;
    return Q4_OK;
}

int q4_img_flux2k_v8_dequant_cv2_logical(const uint8_t *blob,
                                         size_t blob_bytes,
                                         float *w_out_f32,
                                         size_t w_out_elems) {
    if (!w_out_f32) return Q4_ERR_INVALID_ARG;
    q4_hmx_cv2_hdr_t h;
    int vrc = q4_img_flux2k_v8_verify_cv2_blob(blob, blob_bytes, &h);
    if (vrc != Q4_OK) return vrc;
    if ((h.flags & Q4_HMX_CV2_FLAG_ETN2_SWIGLU) == 0u) {
        return q4_img_flux2k_v8_dequant_cv2(blob, blob_bytes, w_out_f32, w_out_elems);
    }

    const uint64_t elems64 = (uint64_t)h.n_rows * (uint64_t)h.k_cols;
    if (elems64 > (uint64_t)w_out_elems || elems64 > (uint64_t)SIZE_MAX / sizeof(float)) {
        return Q4_ERR_INVALID_ARG;
    }

    float *w_raw = (float *)malloc((size_t)elems64 * sizeof(float));
    if (!w_raw) return Q4_ERR_INTERNAL;
    int drc = q4_img_flux2k_v8_dequant_cv2(blob, blob_bytes, w_raw, (size_t)elems64);
    if (drc != Q4_OK) { free(w_raw); return drc; }

    const uint32_t n_out   = h.n_rows >> 1;
    const uint32_t K       = h.k_cols;
    const size_t   blk32_b = (size_t)32u * (size_t)K * sizeof(float);
    for (uint32_t b = 0u; b < h.n_blk64; b++) {
        const float *src_g = w_raw + (size_t)(b * 64u +  0u) * K;
        const float *src_u = w_raw + (size_t)(b * 64u + 32u) * K;
        float       *dst_g = w_out_f32 + (size_t)(b * 32u) * K;
        float       *dst_u = w_out_f32 + (size_t)(n_out + b * 32u) * K;
        memcpy(dst_g, src_g, blk32_b);
        memcpy(dst_u, src_u, blk32_b);
    }

    free(w_raw);
    return Q4_OK;
}

static inline int8_t v8_quant_sym127(float v, float inv_sc) {
    float qf = v * inv_sc;
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    long qi = lrintf(qf);
    if (qi > 127L) qi = 127L;
    if (qi < -127L) qi = -127L;
    return (int8_t)qi;
}

int q4_img_flux2k_v8_swiglu_cv2_ref(const uint8_t *blob,
                                    size_t blob_bytes,
                                    const float *X,
                                    uint32_t M,
                                    q4_img_etn2_quant_mode_t out_mode,
                                    void *y_out,
                                    uint32_t y_stride_elems,
                                    float *scale_out,
                                    uint32_t scale_stride,
                                    int32_t *sum_out,
                                    uint32_t sum_stride,
                                    float epi_mul) {
    if (!X || !y_out || M == 0u) return Q4_ERR_INVALID_ARG;
    if ((uint32_t)out_mode > (uint32_t)Q4_IMG_ETN2_OUT_U8_G64) return Q4_ERR_INVALID_ARG;

    q4_hmx_cv2_hdr_t h;
    int vrc = q4_img_flux2k_v8_verify_cv2_blob(blob, blob_bytes, &h);
    if (vrc != Q4_OK) return vrc;
    if ((h.flags & Q4_HMX_CV2_FLAG_ETN2_SWIGLU) == 0u ||
        !q4_hmx_cv2_etn2_dims_valid(h.n_rows)) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t N        = h.n_rows;
    const uint32_t K        = h.k_cols;
    const uint32_t N_out    = N >> 1;
    const uint32_t n_blk128 = N_out >> 7;
    const uint32_t y_str    = y_stride_elems ? y_stride_elems : N_out;
    const uint32_t sc_min   = (out_mode == Q4_IMG_ETN2_OUT_F32) ? 0u
                            : ((out_mode == Q4_IMG_ETN2_OUT_U8_G64) ? (n_blk128 * 2u) : n_blk128);
    const uint32_t sc_str   = (sc_min > 0u) ? (scale_stride ? scale_stride : sc_min) : 0u;
    const uint32_t sum_str  = (out_mode == Q4_IMG_ETN2_OUT_A8_BLK128)
                            ? (sum_stride ? sum_stride : n_blk128) : 0u;

    if (y_str < N_out ||
        (sc_min > 0u && (!scale_out || sc_str < sc_min)) ||
        (out_mode == Q4_IMG_ETN2_OUT_A8_BLK128 && (!sum_out || sum_str < n_blk128))) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint64_t w_el64 = (uint64_t)N * (uint64_t)K;
    if (w_el64 > (uint64_t)SIZE_MAX / sizeof(float)) return Q4_ERR_INVALID_ARG;
    float *W = (float *)malloc((size_t)w_el64 * sizeof(float));
    if (!W) return Q4_ERR_INTERNAL;
    int drc = q4_img_flux2k_v8_dequant_cv2(blob, blob_bytes, W, (size_t)w_el64);
    if (drc != Q4_OK) { free(W); return drc; }

    const float mul = (epi_mul != 0.0f) ? epi_mul : 1.0f;
    float sw128[128];

    for (uint32_t m = 0u; m < M; m++) {
        const float *xm = X + (size_t)m * K;
        for (uint32_t b128 = 0u; b128 < n_blk128; b128++) {
            for (uint32_t t = 0u; t < 4u; t++) {
                const uint32_t row_base = (b128 * 4u + t) * 64u;
                for (uint32_t c = 0u; c < 32u; c++) {
                    const float *wg = W + (size_t)(row_base + c) * K;
                    const float *wu = W + (size_t)(row_base + 32u + c) * K;
                    double ag = 0.0, au = 0.0;
                    for (uint32_t k = 0u; k < K; k++) {
                        double xk = (double)xm[k];
                        ag += xk * (double)wg[k];
                        au += xk * (double)wu[k];
                    }
                    float g = (float)ag * mul;
                    float u = (float)au * mul;
                    sw128[t * 32u + c] = (g / (1.0f + expf(-g))) * u;
                }
            }

            if (out_mode == Q4_IMG_ETN2_OUT_F32) {
                float *dst = (float *)y_out + (size_t)m * y_str + (size_t)b128 * 128u;
                memcpy(dst, sw128, 128u * sizeof(float));
            } else if (out_mode == Q4_IMG_ETN2_OUT_U8_G64) {
                uint8_t *dst = (uint8_t *)y_out + (size_t)m * y_str + (size_t)b128 * 128u;
                float   *scd = scale_out + (size_t)m * sc_str + (size_t)b128 * 2u;
                for (uint32_t hg = 0u; hg < 2u; hg++) {
                    const float *src = sw128 + hg * 64u;
                    float amax = 0.0f;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        float a = fabsf(src[i]);
                        if (a > amax) amax = a;
                    }
                    const float sc     = amax * (1.0f / 127.0f);
                    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    scd[hg] = sc;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        int8_t q = v8_quant_sym127(src[i], inv_sc);
                        dst[hg * 64u + i] = (uint8_t)((uint8_t)q ^ 0x80u);
                    }
                }
            } else {
                float amax = 0.0f;
                for (uint32_t i = 0u; i < 128u; i++) {
                    float a = fabsf(sw128[i]);
                    if (a > amax) amax = a;
                }
                const float sc     = amax * (1.0f / 127.0f);
                const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                scale_out[(size_t)m * sc_str + b128] = sc;
                if (out_mode == Q4_IMG_ETN2_OUT_A8_BLK128) {
                    int8_t *dst = (int8_t *)y_out + (size_t)m * y_str + (size_t)b128 * 128u;
                    int32_t sum_a = 0;
                    for (uint32_t i = 0u; i < 128u; i++) {
                        int8_t q = v8_quant_sym127(sw128[i], inv_sc);
                        dst[i]  = q;
                        sum_a  += (int32_t)q;
                    }
                    sum_out[(size_t)m * sum_str + b128] = sum_a;
                } else {
                    uint8_t *dst = (uint8_t *)y_out + (size_t)m * y_str + (size_t)b128 * 128u;
                    for (uint32_t i = 0u; i < 128u; i++) {
                        int8_t q = v8_quant_sym127(sw128[i], inv_sc);
                        dst[i] = (uint8_t)((uint8_t)q ^ 0x80u);
                    }
                }
            }
        }
    }

    free(W);
    return Q4_OK;
}

/* =========================================================================
 * 4. Rule-2 Analytical Cost & FLOP Accounting
 * ========================================================================= */

static double v8_dit_4step_tflops(uint32_t img_tokens, uint32_t ref_tokens, uint32_t n_txt) {
    const double H   = 3072.0;
    const double MLP = 9216.0;
    const double dbl_params_per_stream = 3.0 * H * H + H * H + 2.0 * MLP * H + H * MLP;
    const double sgl_params            = (3.0 * H + 2.0 * MLP) * H + H * (H + MLP);
    const double n_vis = (double)(img_tokens + ref_tokens);
    const double n_tot = n_vis + (double)n_txt;
    const double gemm_step = 5.0 * 2.0 * n_tot * dbl_params_per_stream +
                             20.0 * 2.0 * n_tot * sgl_params;
    const double attn_step = 25.0 * 4.0 * n_tot * n_tot * H;
    return 4.0 * (gemm_step + attn_step) / 1.0e12;
}

int q4_img_flux2k_v8_estimate_cost(const q4_img_flux2k_v8_mem_plan_t *plan,
                                   q4_img_flux2k_v8_cost_t *out_cost) {
    if (!plan || !out_cost || plan->total_download_mib == 0u) return Q4_ERR_INVALID_ARG;
    memset(out_cost, 0, sizeof(*out_cost));

    const double tf_full = v8_dit_4step_tflops(plan->img_tokens, plan->ref_tokens, plan->n_txt_full);
    const double tf_trim = v8_dit_4step_tflops(plan->img_tokens, plan->ref_tokens, plan->n_txt_trimmed);
    out_cost->dit_4step_tflops_full      = tf_full;
    out_cost->dit_4step_tflops_trimmed   = tf_trim;
    out_cost->trim_flop_savings_pct      = (tf_full > 0.0) ? (100.0 * (1.0 - tf_trim / tf_full)) : 0.0;
    out_cost->dit_wgt_read_gib_per_step  = (double)plan->dit_disk_mib / 1024.0;
    /* Legacy FP8 DiT weight read: ~3.876B params -> ~3.61 GiB/step */
    out_cost->fp8_wgt_read_gib_per_step  = 3.61;
    out_cost->ming_size_reduction_x      = 16.05 / ((double)plan->total_download_mib / 1024.0);
    return Q4_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
