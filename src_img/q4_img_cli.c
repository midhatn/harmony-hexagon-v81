/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_cli.c — Standalone Bare-Metal CLI for Harmony Image Engine (q4-img)
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static void print_json_escaped(FILE *fp, const char *s) {
    if (!fp || !s) return;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
            case '"':  fputs("\\\"", fp); break;
            case '\\': fputs("\\\\", fp); break;
            case '\b': fputs("\\b",  fp); break;
            case '\f': fputs("\\f",  fp); break;
            case '\n': fputs("\\n",  fp); break;
            case '\r': fputs("\\r",  fp); break;
            case '\t': fputs("\\t",  fp); break;
            default:
                if (*p < 0x20u) fprintf(fp, "\\u%04x", (unsigned)*p);
                else            fputc((int)*p, fp);
                break;
        }
    }
}

static bool cli_progress_cb(uint32_t step,
                            uint32_t total_steps,
                            const uint8_t *preview_rgb,
                            uint32_t preview_w,
                            uint32_t preview_h,
                            void *user) {
    (void)user;
    fprintf(stderr, "[q4-img] step %u/%u preview=%s (%ux%u)\n",
            step, total_steps, preview_rgb ? "yes" : "no", preview_w, preview_h);
    return true;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --dit <model.q4img> --out <out.png> [options]\n"
            "       %s --vae <flux2_vae.q4img> --vae-only-in <lat.bin> --vae-only-out <out.bin> [options]\n"
            "Options:\n"
            "  --te <te.q4img>           Optional Text Encoder .q4img\n"
            "  --vae <vae.q4img>         Optional VAE .q4img\n"
            "  --tokenizer <tok.json>    Optional HuggingFace BPE tokenizer.json\n"
            "  --token-ids <id,id,...>   Optional explicit comma-separated token IDs\n"
            "  --dump-stage-bin <dir>    Dump raw FP32 stage outputs for parity verification\n"
            "  --load-stage-bin <dir>    Load raw FP32 stage inputs for isolated stage parity\n"
            "  --vae-only-in <lat.bin>   Standalone Gate P3 raw FP32 latent input\n"
            "  --vae-only-out <out.bin>  Standalone Gate P3 raw FP32 decoded output\n"
            "  --vae-no-scale            Skip dividing latent by scaling_factor (for pre-scaled z)\n"
            "  --prompt <text>           Generation or edit prompt (required unless --token-ids or --load-stage-bin)\n"
            "  --ref-image <in.png>      Optional reference PNG for photo editing\n"
            "  --canvas <in.png>         Optional base canvas PNG for pixel-masked inpainting / img2img\n"
            "  --mask <mask.png>         Optional edit mask PNG (0=Snapback locked bg, 255=edit)\n"
            "  --denoise <F>             Denoising strength in (0, 1] for --canvas inpainting (default 1.0)\n"
            "  --diff-diffusion          Enable continuous Differential Diffusion strength gating\n"
            "  --mask-feather <N>        Inward zero-lock soft-mask feather radius in px (default 0)\n"
            "  --facefix                 Enable localized face-crop refine pass (PSNR=inf outside crop)\n"
            "  --facefix-denoise <F>     Denoise strength for --facefix crop pass (default 0.40)\n"
            "  --stream-2slot            Force strict 0/N resident 2-slot DiT streaming (<=220 MiB HWM)\n"
            "  --vae-tiled-bpb           Enable blend_per_batch streaming tiled VAE decode (-36..-42%% RAM)\n"
            "  --vae-tile-px <N>         Tile size in output pixels for --vae-tiled-bpb (default auto)\n"
            "  --width <W>               Output width  (default 512, 64..2048)\n"
            "  --height <H>              Output height (default 512, 64..2048)\n"
            "  --steps <N>               Denoising steps (0 = container default)\n"
            "  --seed <S>                64-bit RNG seed (0 = live OS entropy, default 0)\n"
            "  --dit-cache-mb <N>        DiT mmap RAM cache MiB (0=auto lmkd-safe, -1=off, >0=cap)\n"
            "  --fbcache <F>             First-Block Cache rel_L1 thresh (default 0=off)\n"
            "  --no-gpu-vae              Disable Adreno OpenCL VAE offload (use Hexagon/CPU)\n"
            "  --taef2 <taef2.q4img>     Optional TAEF2 live step-preview decoder (or HARMONY_IMG_TAEF2_PATH)\n"
            "  --upscale <sr.q4img>      Optional 4x post-generation upscaler (or HARMONY_IMG_UPSCALE_PATH)\n"
            "  --rgba                    Force 4-channel RGBA PNG output (color_type=6)\n"
            "  --layer-count <N>         Multi-layer RGBA output count (1..8, default 1)\n"
            "  --dsp-lib-dir <dir>       Directory containing libq4_img_skel*.so\n"
            "  --allow-byom              Allow non-commercial BYOM .q4img containers\n"
            "  --no-verify               Skip full payload_sha256 check\n"
            "  --cpu-ref                 Force CPU reference fallback\n",
            prog ? prog : "q4-img", prog ? prog : "q4-img");
}

static int read_raw_file(const char *path, void **out_buf, size_t *out_sz) {
    *out_buf = NULL; *out_sz = 0u;
    FILE *fp = fopen(path, "rb");
    if (!fp) return Q4_IMG_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return Q4_IMG_ERR_IO; }
    long sz = ftell(fp);
    if (sz <= 0L) { fclose(fp); return Q4_IMG_ERR_FORMAT; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return Q4_IMG_ERR_IO; }
    void *buf = malloc((size_t)sz);
    if (!buf) { fclose(fp); return Q4_IMG_ERR_OOM; }
    if (fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return Q4_IMG_ERR_IO; }
    fclose(fp);
    *out_buf = buf;
    *out_sz  = (size_t)sz;
    return Q4_IMG_OK;
}

static int write_raw_file(const char *path, const void *buf, size_t sz) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return Q4_IMG_ERR_IO;
    size_t nw = fwrite(buf, 1u, sz, fp);
    fclose(fp);
    return (nw == sz) ? Q4_IMG_OK : Q4_IMG_ERR_IO;
}

static uint8_t cli_f32_to_u8(float v) {
    float s = (v * 0.5f + 0.5f) * 255.0f;
    if (s <= 0.0f) return 0u;
    if (s >= 255.0f) return 255u;
    return (uint8_t)(s + 0.5f);
}

int main(int argc, char **argv) {
    q4_img_open_cfg_t ocfg;
    q4_img_open_cfg_default(&ocfg);

    q4_img_gen_req_t greq;
    memset(&greq, 0, sizeof(greq));
    greq.prompt      = NULL;
    greq.width       = 512u;
    greq.height      = 512u;
    greq.steps       = 0u;
    greq.seed        = 0LL;
    greq.progress_cb = cli_progress_cb;
    /* Honor HARMONY_IMG_* env overrides (incl. HARMONY_IMG_TAEF2_PATH & HARMONY_IMG_UPSCALE_PATH)
     * in parity with q4_img_jni.c; explicit CLI flags below override env defaults. */
    q4_img_gen_req_apply_env_overrides(&greq);

    const char *vae_only_in  = NULL;
    const char *vae_only_out = NULL;
    bool        vae_no_scale = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--dit") == 0 && i + 1 < argc) {
            ocfg.dit_path = argv[++i];
        } else if (strcmp(argv[i], "--te") == 0 && i + 1 < argc) {
            ocfg.te_path = argv[++i];
        } else if (strcmp(argv[i], "--vae") == 0 && i + 1 < argc) {
            ocfg.vae_path = argv[++i];
        } else if (strcmp(argv[i], "--dsp-lib-dir") == 0 && i + 1 < argc) {
            ocfg.dsp_lib_dir = argv[++i];
        } else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            greq.tokenizer_json_path = argv[++i];
        } else if (strcmp(argv[i], "--token-ids") == 0 && i + 1 < argc) {
            greq.token_ids_csv = argv[++i];
        } else if (strcmp(argv[i], "--dump-stage-bin") == 0 && i + 1 < argc) {
            greq.dump_stage_dir = argv[++i];
        } else if (strcmp(argv[i], "--load-stage-bin") == 0 && i + 1 < argc) {
            greq.load_stage_dir = argv[++i];
        } else if (strcmp(argv[i], "--vae-only-in") == 0 && i + 1 < argc) {
            vae_only_in = argv[++i];
        } else if (strcmp(argv[i], "--vae-only-out") == 0 && i + 1 < argc) {
            vae_only_out = argv[++i];
        } else if (strcmp(argv[i], "--vae-no-scale") == 0) {
            vae_no_scale = true;
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            greq.prompt = argv[++i];
        } else if (strcmp(argv[i], "--ref-image") == 0 && i + 1 < argc) {
            greq.ref_image_path = argv[++i];
        } else if (strcmp(argv[i], "--canvas") == 0 && i + 1 < argc) {
            greq.canvas_image_path = argv[++i];
        } else if (strcmp(argv[i], "--mask") == 0 && i + 1 < argc) {
            greq.mask_image_path = argv[++i];
        } else if (strcmp(argv[i], "--denoise") == 0 && i + 1 < argc) {
            greq.denoise_strength = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--diff-diffusion") == 0) {
            greq.diff_diffusion = true;
        } else if (strcmp(argv[i], "--mask-feather") == 0 && i + 1 < argc) {
            greq.mask_feather_px = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--facefix") == 0) {
            greq.facefix = true;
        } else if (strcmp(argv[i], "--facefix-denoise") == 0 && i + 1 < argc) {
            greq.facefix_denoise = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--stream-2slot") == 0) {
            greq.strict_2slot_stream = true;
        } else if (strcmp(argv[i], "--vae-tiled-bpb") == 0) {
            greq.tiled_vae_blend_per_batch = true;
        } else if (strcmp(argv[i], "--vae-tile-px") == 0 && i + 1 < argc) {
            greq.vae_tile_px = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            greq.out_png_path = argv[++i];
        } else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
            greq.width = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
            greq.height = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            greq.steps = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            greq.seed = (int64_t)strtoll(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--dit-cache-mb") == 0 && i + 1 < argc) {
            greq.dit_cache_mb = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--fbcache") == 0 && i + 1 < argc) {
            float ft = strtof(argv[++i], NULL);
            greq.fbcache_thresh = (ft <= 0.0f) ? -1.0f : ft;
        } else if (strcmp(argv[i], "--no-gpu-vae") == 0) {
            greq.disable_gpu_vae = true;
        } else if (strcmp(argv[i], "--taef2") == 0 && i + 1 < argc) {
            greq.taef2_path = argv[++i];
        } else if (strcmp(argv[i], "--upscale") == 0 && i + 1 < argc) {
            greq.upscale_path = argv[++i];
        } else if (strcmp(argv[i], "--rgba") == 0) {
            greq.output_rgba = true;
        } else if (strcmp(argv[i], "--layer-count") == 0 && i + 1 < argc) {
            unsigned long lc = strtoul(argv[++i], NULL, 10);
            if (lc < 1ul || lc > (unsigned long)Q4_IMG_MAX_LAYERS) {
                fprintf(stderr, "[q4-img] --layer-count must be in 1..%u (got %lu)\n",
                        Q4_IMG_MAX_LAYERS, lc);
                return 2;
            }
            greq.layer_count = (uint32_t)lc;
            if (lc > 1ul) greq.output_rgba = true;
        } else if (strcmp(argv[i], "--allow-byom") == 0) {
            ocfg.allow_byom = true;
        } else if (strcmp(argv[i], "--no-verify") == 0) {
            ocfg.verify_sha256 = false;
        } else if (strcmp(argv[i], "--cpu-ref") == 0) {
            ocfg.force_cpu_ref = true;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    /* Standalone Gate P3 WanVAE mode */
    if (vae_only_in && vae_only_out) {
        if (!ocfg.vae_path) {
            fprintf(stderr, "[q4-img] --vae-only-in requires --vae <qwen_wan_vae_bf16.q4img>\n");
            return 2;
        }
        q4_img_file_t *vf = NULL;
        char err[256] = {0};
        int rc = q4_img_file_open(ocfg.vae_path, ocfg.verify_sha256, ocfg.allow_byom, &vf, err, sizeof(err));
        if (rc != Q4_IMG_OK || !vf) {
            fprintf(stderr, "[q4-img] vae open failed (rc=%d): %s\n", rc, err);
            return 1;
        }
        void *lat_raw = NULL; size_t lat_sz = 0u;
        rc = read_raw_file(vae_only_in, &lat_raw, &lat_sz);
        if (rc != Q4_IMG_OK) {
            fprintf(stderr, "[q4-img] failed to read %s\n", vae_only_in);
            q4_img_file_close(vf);
            return 1;
        }
        const bool is_flux2_vae = q4_img_flux2_vae_file_valid(vf);
        const uint32_t out_ch   = is_flux2_vae ? 3u : 4u;
        const uint32_t in_ch    = is_flux2_vae ? (vae_no_scale ? 32u : 128u) : 16u;
        const uint32_t lat_div  = (is_flux2_vae && !vae_no_scale) ? 16u : 8u;
        if (greq.width == 0u || greq.height == 0u ||
            greq.width > 16384u || greq.height > 16384u ||
            (greq.width % lat_div) != 0u || (greq.height % lat_div) != 0u) {
            fprintf(stderr, "[q4-img] invalid --vae-only-in dimensions %ux%u (must be >0, <=16384, multiple of %u)\n",
                    greq.width, greq.height, lat_div);
            free(lat_raw); q4_img_file_close(vf);
            return 2;
        }
        const uint32_t h_lat    = greq.height / lat_div;
        const uint32_t w_lat    = greq.width  / lat_div;
        const size_t expected   = (size_t)in_ch * h_lat * w_lat * sizeof(float);
        if (lat_sz != expected) {
            fprintf(stderr, "[q4-img] latent size %zu != expected %zu (%ux%ux%u f32)\n",
                    lat_sz, expected, in_ch, h_lat, w_lat);
            free(lat_raw); q4_img_file_close(vf);
            return 2;
        }
        q4_img_dsp_caps_t caps;
        memset(&caps, 0, sizeof(caps));
        snprintf(caps.backend_name, sizeof(caps.backend_name), "cpu-ref");
        q4_img_fastrpc_t *rpc = ocfg.force_cpu_ref ? NULL : q4_img_fastrpc_open(ocfg.dsp_lib_dir, &caps);
        const size_t sp_out = (size_t)greq.height * (size_t)greq.width;
        float *out_img = (float *)malloc((size_t)out_ch * sp_out * sizeof(float));
        if (!out_img) {
            free(lat_raw); q4_img_fastrpc_close(rpc); q4_img_file_close(vf);
            return 1;
        }
        q4_img_vae_timing_t vtm = {0};
        bool vae_gpu = false;
        const uint64_t t0 = q4_img_now_ns();
        rc = Q4_IMG_ERR_DSP;
        if (is_flux2_vae) {
            if (!greq.disable_gpu_vae && !ocfg.force_cpu_ref) {
                rc = q4_img_flux2_vae_decode_ocl_f32(vf, (const float *)lat_raw,
                                                     h_lat, w_lat, !vae_no_scale, true, out_img, &vtm);
                if (rc == Q4_IMG_OK) vae_gpu = true;
            }
            if (rc != Q4_IMG_OK) {
                rc = q4_img_flux2_vae_decode_rgb_f32_ex(vf, rpc, (const float *)lat_raw,
                                                        h_lat, w_lat, !vae_no_scale, true, out_img, &vtm);
            }
        } else {
            if (!greq.disable_gpu_vae && !ocfg.force_cpu_ref) {
                rc = q4_img_wan_vae_decode_ocl_f32(vf, (const float *)lat_raw,
                                                   h_lat, w_lat, !vae_no_scale, true, out_img, &vtm);
                if (rc == Q4_IMG_OK) vae_gpu = true;
            }
            if (rc != Q4_IMG_OK) {
                rc = q4_img_wan_vae_decode_rgba_f32_ex(vf, rpc, (const float *)lat_raw,
                                                       h_lat, w_lat, !vae_no_scale, true, out_img, &vtm);
            }
        }
        const double ms = (double)(q4_img_now_ns() - t0) * 1e-6;
        free(lat_raw);
        if (rc == Q4_IMG_OK) {
            rc = write_raw_file(vae_only_out, out_img, (size_t)out_ch * sp_out * sizeof(float));
        }
        if (rc == Q4_IMG_OK && greq.out_png_path && greq.out_png_path[0]) {
            uint8_t *rgb = (uint8_t *)malloc(sp_out * 3u);
            if (rgb) {
                for (size_t p = 0u; p < sp_out; p++) {
                    rgb[p * 3u + 0u] = cli_f32_to_u8(out_img[0u * sp_out + p]);
                    rgb[p * 3u + 1u] = cli_f32_to_u8(out_img[1u * sp_out + p]);
                    rgb[p * 3u + 2u] = cli_f32_to_u8(out_img[2u * sp_out + p]);
                }
                rc = q4_img_write_png_rgb(greq.out_png_path, rgb, greq.width, greq.height,
                                          is_flux2_vae ? "Flux2VAE-P3" : "WanVAE-P3");
                free(rgb);
            }
        }
        free(out_img);
        q4_img_fastrpc_close(rpc);
        q4_img_file_close(vf);
        if (rc != Q4_IMG_OK) {
            fprintf(stderr, "[q4-img] standalone %s decode failed (rc=%d)\n",
                    is_flux2_vae ? "Flux2VAE" : "WanVAE", rc);
            return 1;
        }
        printf("{\"ok\":true,\"mode\":\"vae-only\",\"backend\":\"%s\",\"vae_gpu\":%s,\"width\":%u,\"height\":%u,"
               "\"ms\":%.2f,\"im2col_ms\":%.2f,\"gemm_ms\":%.2f,\"other_ms\":%.2f,\"out\":\"",
               vae_gpu ? "opencl-gpu" : caps.backend_name,
               vae_gpu ? "true" : "false",
               greq.width, greq.height, ms,
               vtm.im2col_ms, vtm.gemm_ms, vtm.other_ms);
        print_json_escaped(stdout, vae_only_out);
        fputs("\"}\n", stdout);
        return 0;
    }

    if (!ocfg.dit_path || !greq.out_png_path) {
        print_usage(argv[0]);
        return 2;
    }
    if ((!greq.prompt || !greq.prompt[0]) && !greq.token_ids_csv && !greq.load_stage_dir) {
        fprintf(stderr, "[q4-img] ERROR: --prompt <text> is required (unless --token-ids or --load-stage-bin is specified)\n");
        print_usage(argv[0]);
        return 2;
    }

    q4_img_engine_t *eng = NULL;
    char err[256] = {0};
    int rc = q4_img_engine_open(&ocfg, &eng, err, sizeof(err));
    if (rc != Q4_IMG_OK || !eng) {
        fprintf(stderr, "[q4-img] open failed (rc=%d): %s\n", rc, err);
        return 1;
    }

    q4_img_dsp_caps_t caps;
    q4_img_engine_get_caps(eng, &caps);
    fprintf(stderr, "[q4-img] backend=%s dma40=%s\n",
            caps.backend_name, caps.dma40_supported ? "yes" : "no");

    q4_img_gen_stats_t st;
    rc = q4_img_engine_generate(eng, &greq, &st);
    if (rc != Q4_IMG_OK) {
        fprintf(stderr, "[q4-img] generate failed (rc=%d): %s\n", rc, q4_img_engine_last_error(eng));
        q4_img_engine_close(eng);
        return 1;
    }

    printf("{\"ok\":true,\"backend\":\"%s\",\"steps\":%u,\"previews\":%u,\"layers\":%u,\"te_used_vision\":%s,"
           "\"stage1_te_ms\":%.2f,\"te_io_ms\":%.2f,\"te_compute_ms\":%.2f,"
           "\"stage2_dit_ms\":%.2f,\"dit_io_ms\":%.2f,\"dit_dsp_ms\":%.2f,\"dit_glue_ms\":%.2f,"
           "\"dit_cached_blocks\":%u,\"fbcache_hits\":%u,"
           "\"stage3_vae_ms\":%.2f,\"vae_gpu\":%s,\"vae_tiled_bpb\":%s,\"vae_im2col_ms\":%.2f,\"vae_gemm_ms\":%.2f,\"vae_other_ms\":%.2f,"
           "\"inpaint_snapback\":%s,\"facefix_regions\":%u,\"te_prefix_hit\":%s,\"te_prefix_reused\":%u,"
           "\"total_ms\":%.2f,\"stream_bytes\":%llu,\"peak_staging_mb\":%.2f,\"out\":\"",
           caps.backend_name,
           st.steps_completed,
           st.preview_frames_emitted,
           (st.layers_generated > 0u) ? st.layers_generated : 1u,
           st.te_used_vision ? "true" : "false",
           st.stage1_te_ms, st.te_io_ms, st.te_compute_ms,
           st.stage2_dit_ms, st.dit_io_ms, st.dit_dsp_ms, st.dit_glue_ms,
           st.dit_cached_blocks, st.fbcache_hits,
           st.stage3_vae_ms, st.vae_used_gpu ? "true" : "false",
           st.vae_used_blend_per_batch ? "true" : "false",
           st.vae_im2col_ms, st.vae_gemm_ms, st.vae_other_ms,
           st.inpaint_snapback_applied ? "true" : "false",
           st.facefix_regions_refined,
           st.te_prefix_cache_hit ? "true" : "false",
           st.te_prefix_tokens_reused,
           st.total_ms,
           (unsigned long long)st.stream.bytes_read,
           (double)st.stream.peak_staging_bytes / (1024.0 * 1024.0));
    print_json_escaped(stdout, greq.out_png_path);
    fputs("\"}\n", stdout);

    q4_img_engine_close(eng);
    return 0;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
