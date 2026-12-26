/*
 * test_v41_video_decode_hardening.c - Standalone C11 live verification suite for
 *                                     v4.1 native video understanding hardening:
 *   [P0-4] Uniform full-duration 0%..100% sampling on 180s 6-scene MP4 (zero 82.7% blind spot)
 *          + MediaNDK uniform seek timestamp planner
 *   [P0-5] Multi-frame video pixel budget scaling (FAST 8f / BALANCED 12f / DETAILED 16f)
 *          preserving legible frames (448x256 / 672x384 / 320x192) with still-image unchanged
 *   [P1-5] Display-matrix 90/-90/180/270 rotation handling in ffmpeg + exact RGB24 rotation
 *          helper for Android MediaNDK (0 aspect squish, upright quadrant verification)
 *   [P2-1] Exact captured M-RoPE timestamps (0.00s drift vs -7.50s on 180s 12f video)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "q4_vision.h"
#include "vision_enc.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (cond) {                                                         \
            g_pass++;                                                       \
        } else {                                                            \
            g_fail++;                                                       \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        }                                                                   \
    } while (0)

static int run_argv(char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) {
            (void)dup2(dn, STDOUT_FILENO);
            (void)dup2(dn, STDERR_FILENO);
            close(dn);
        }
        execvp(argv[0], argv);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}

static bool write_ppm(const char *path, const uint8_t *rgb, uint32_t w, uint32_t h) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    size_t n = (size_t)w * (size_t)h * 3u;
    bool ok = (fwrite(rgb, 1u, n, f) == n);
    fclose(f);
    return ok;
}

static void sample_region_rgb(const q4_vis_image_t *img,
                              uint32_t x0, uint32_t y0, uint32_t bw, uint32_t bh,
                              uint32_t *out_r, uint32_t *out_g, uint32_t *out_b) {
    uint64_t sr = 0, sg = 0, sb = 0, cnt = 0;
    uint32_t x1 = (x0 + bw <= img->w) ? (x0 + bw) : img->w;
    uint32_t y1 = (y0 + bh <= img->h) ? (y0 + bh) : img->h;
    for (uint32_t y = y0; y < y1; y++) {
        for (uint32_t x = x0; x < x1; x++) {
            size_t o = ((size_t)y * (size_t)img->w + (size_t)x) * 3u;
            sr += img->rgb[o + 0u];
            sg += img->rgb[o + 1u];
            sb += img->rgb[o + 2u];
            cnt++;
        }
    }
    if (cnt == 0u) cnt = 1u;
    *out_r = (uint32_t)(sr / cnt);
    *out_g = (uint32_t)(sg / cnt);
    *out_b = (uint32_t)(sb / cnt);
}

/* Classify 6 distinct vivid scene colors:
 * 0=RED, 1=LIME(GREEN), 2=BLUE, 3=YELLOW, 4=MAGENTA, 5=CYAN, -1=unknown */
static int classify_scene_color(uint32_t r, uint32_t g, uint32_t b) {
    const bool hr = (r >= 170u), lr = (r <= 85u);
    const bool hg = (g >= 170u), lg = (g <= 85u);
    const bool hb = (b >= 170u), lb = (b <= 85u);
    if (hr && lg && lb) return 0; /* RED */
    if (lr && hg && lb) return 1; /* LIME */
    if (lr && lg && hb) return 2; /* BLUE */
    if (hr && hg && lb) return 3; /* YELLOW */
    if (hr && lg && hb) return 4; /* MAGENTA */
    if (lr && hg && hb) return 5; /* CYAN */
    return -1;
}

static int write_minimal_conv3d_q4v(const char *path) {
    const uint32_t D = 4u, P = 16u, G = 4u, H = 1u, FFN = 8u, MH = 16u, DO = 4u;
    const uint64_t align = Q4_VIS_TENSOR_ALIGN_DEF;
    const uint64_t dir_off = Q4_VIS_HEADER_BYTES;
    const uint64_t dir_bytes = sizeof(q4_vis_tensor_desc_t);
    const uint64_t data_off = q4_vis_align_up_u64(dir_off + dir_bytes, Q4_VIS_DATA_ALIGN);
    const uint32_t cols = 3u * 2u * P * P; /* 1536 */
    const uint32_t rs = q4_vis_row_bytes(Q4_VDT_F32, cols);
    const uint64_t bsz = (uint64_t)D * (uint64_t)rs;
    const uint64_t total_bytes = q4_vis_align_up_u64(data_off + bsz, align);

    uint8_t *buf = (uint8_t *)calloc(1u, (size_t)total_bytes);
    if (!buf) return -1;

    q4_vis_tensor_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.tid = Q4_VTID_PATCH_EMBED_W;
    desc.layer_id = Q4_VIS_LAYER_GLOBAL;
    desc.dtype = Q4_VDT_F32;
    desc.ndims = 5u;
    desc.flags = Q4_VTFLAG_HAS_CRC32;
    desc.dims[0] = D; desc.dims[1] = 3u; desc.dims[2] = 2u; desc.dims[3] = P; desc.dims[4] = P;
    desc.file_offset = data_off;
    desc.byte_size = bsz;
    desc.n_elems = (uint64_t)D * (uint64_t)cols;
    desc.row_stride_bytes = rs;
    desc.crc32 = q4_vis_crc32(buf + data_off, (size_t)bsz);

    q4_vis_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_VIS_MAGIC;
    hdr.version = Q4_VIS_VERSION;
    hdr.header_bytes = Q4_VIS_HEADER_BYTES;
    hdr.flags = Q4_VFLAG_HAS_HEADER_CRC32 | Q4_VFLAG_HAS_DIR_CRC32 |
                Q4_VFLAG_HAS_DATA_CRC32 | Q4_VFLAG_HAS_TENSOR_CRC32 |
                Q4_VFLAG_QKV_CONTIGUOUS | Q4_VFLAG_POS_ALIGN_CORNERS;
    hdr.default_dtype = Q4_VDT_F32;
    hdr.norm_dtype = Q4_VDT_F32;
    hdr.tensor_align = (uint32_t)align;
    hdr.arch_id = Q4_VARCH_QWEN4_MOE_VISION;
    hdr.tensor_count = 1u;
    hdr.tensor_dir_off = dir_off;
    hdr.tensor_dir_bytes = dir_bytes;
    hdr.data_off = data_off;
    hdr.file_bytes = total_bytes;
    hdr.depth = 1u; hdr.hidden_size = D; hdr.num_heads = H; hdr.head_dim = D / H;
    hdr.intermediate_size = FFN; hdr.in_channels = 3u; hdr.patch_size = P;
    hdr.temporal_patch_size = 2u; hdr.spatial_merge_size = 2u;
    hdr.pos_grid_size = G; hdr.num_pos_embed = G * G;
    hdr.merger_in_size = 4u * D; hdr.merger_hidden_size = MH; hdr.out_hidden_size = DO;
    hdr.norm_kind = Q4_VNORM_LAYERNORM; hdr.act_kind = Q4_VACT_GELU_TANH;
    hdr.norm_eps = Q4_VIS_NORM_EPS_DEF; hdr.rope_theta = Q4_VIS_ROPE_THETA_DEF;
    for (int c = 0; c < 3; c++) { hdr.image_mean[c] = 0.5f; hdr.image_std[c] = 0.5f; }
    hdr.img_min_pixels = Q4_VIS_IMG_MIN_PIXELS;
    hdr.img_max_pixels = Q4_VIS_IMG_MAX_PIXELS;
    hdr.vid_min_pixels = Q4_VIS_VID_MIN_PIXELS;
    hdr.vid_max_pixels = Q4_VIS_VID_MAX_PIXELS;
    hdr.dir_crc32 = q4_vis_crc32(&desc, sizeof(desc));
    hdr.data_crc32 = q4_vis_crc32(buf + data_off, (size_t)(total_bytes - data_off));
    hdr.header_crc32 = 0u;
    hdr.header_crc32 = q4_vis_crc32(&hdr, Q4_VIS_HEADER_BYTES);

    memcpy(buf, &hdr, sizeof(hdr));
    memcpy(buf + dir_off, &desc, sizeof(desc));

    FILE *f = fopen(path, "wb");
    int rc = -1;
    if (f) {
        if (fwrite(buf, 1u, (size_t)total_bytes, f) == (size_t)total_bytes) rc = 0;
        fclose(f);
    }
    free(buf);
    return rc;
}

/* ============================================================================
 * Group 1: Pure C11 Unit Tests (Zero ffmpeg Dependency — Always Runs)
 * ========================================================================== */

static void test_pure_c11_video_hardening(void) {
    printf("[group 1] Pure C11 video budget scaling, uniform seek planner, RGB24 rotation & M-RoPE timestamps\n");

    /* 1.1 [P0-5] Multi-frame video pixel budget anti-crush across FAST / BALANCED / DETAILED */
    {
        CHECK(q4_vis_scale_video_max_pixels(8u,  131072ULL) == 524288ULL,  "P0-5 scale FAST 8f 131K -> 524K");
        CHECK(q4_vis_scale_video_max_pixels(12u, 262144ULL) == 1572864ULL, "P0-5 scale BALANCED 12f 262K -> 1.57M");
        CHECK(q4_vis_scale_video_max_pixels(16u, 524288ULL) == 4194304ULL, "P0-5 scale DETAILED 16f 524K -> 4.19M cap");
        CHECK(q4_vis_scale_video_max_pixels(64u, 524288ULL) == 4194304ULL, "P0-5 scale 64f clamps <= 4.19M mobile cap");
        CHECK(q4_vis_scale_video_max_pixels(12u, 1048576ULL) == 1048576ULL,"P0-5 explicit 1M video budget preserved");
        CHECK(q4_vis_scale_video_max_pixels(2u,  262144ULL) == 262144ULL,  "P0-5 single-pair 2f unchanged");
        CHECK(q4_vis_video_budget_from_per_frame(12u, 131072u) == 1572864ULL, "P0-5 per-frame budget helper 12x128K");
        CHECK(q4_vis_video_budget_from_per_frame(64u, 262144u) == (uint64_t)Q4_VIS_MOBILE_VID_MAX_PIXELS,
              "P0-5 per-frame budget helper clamps cleanly at mobile cap");

        uint32_t rw = 0u, rh = 0u;
        CHECK(q4_vis_smart_resize_video(8u, 512u, 288u, 32u, 2u, 4096ULL, 131072ULL, &rw, &rh) == 0 &&
              rw == 320u && rh == 192u,
              "P0-5 FAST 8x 512x288 @ 131K -> 320x192 (41.7% area, 240 tok; zero 160x96 crush)");
        CHECK(q4_vis_smart_resize_video(12u, 768u, 432u, 32u, 2u, 4096ULL, 262144ULL, &rw, &rh) == 0 &&
              rw == 480u && rh == 256u,
              "P0-5 BALANCED 12x 768x432 @ 262K -> 480x256 (37.0% area, 720 tok; zero 192x96 crush)");
        CHECK(q4_vis_smart_resize_video(16u, 1024u, 576u, 32u, 2u, 4096ULL, 524288ULL, &rw, &rh) == 0 &&
              rw == 672u && rh == 384u,
              "P0-5 DETAILED 16x 1024x576 @ 524K -> 672x384 (43.8% area, 2016 tok; zero 224x128 crush)");
        CHECK(q4_vis_smart_resize_video(12u, 432u, 768u, 32u, 2u, 4096ULL, 262144ULL, &rw, &rh) == 0 &&
              rw == 256u && rh == 480u,
              "P0-5 Portrait BALANCED 12x 432x768 @ 262K -> upright 256x480 (720 tok)");

        /* Still-image q4_vis_smart_resize MUST remain 100% untouched */
        uint32_t sw = 0u, sh = 0u;
        CHECK(q4_vis_smart_resize(1024u, 576u, 32u, 65536u, 131072u, &sw, &sh) == 0 &&
              (uint64_t)sw * (uint64_t)sh <= 131072ULL && sw == 480u && sh == 256u,
              "P0-5 still-image q4_vis_smart_resize(1024x576, 131K) 100% unchanged");

        /* Overflow guard on absurd n_frames */
        CHECK(q4_vis_smart_resize_video(UINT32_MAX, 768u, 432u, 32u, 2u, 4096ULL, 262144ULL, &rw, &rh) != 0,
              "P0-5 q4_vis_smart_resize_video rejects UINT32_MAX frame wrap");
    }

    /* 1.2 [P0-5] End-to-end q4_vis_prepare_video_patches on 12x 768x432 with BALANCED 262K */
    {
        char q4v_path[128];
        snprintf(q4v_path, sizeof(q4v_path), "/tmp/q4_v41_vid_p05_%ld.q4v", (long)getpid());
        CHECK(write_minimal_conv3d_q4v(q4v_path) == 0, "P0-5 wrote minimal Conv3D .q4v");

        const uint32_t W = 768u, H = 432u;
        uint8_t *buf = (uint8_t *)malloc((size_t)W * (size_t)H * 3u);
        CHECK(buf != NULL, "P0-5 alloc 768x432 test frame");
        if (buf) {
            for (uint32_t y = 0u; y < H; y++) {
                for (uint32_t x = 0u; x < W; x++) {
                    size_t o = ((size_t)y * (size_t)W + (size_t)x) * 3u;
                    buf[o + 0u] = (uint8_t)((x * 255u) / W);
                    buf[o + 1u] = (uint8_t)((y * 255u) / H);
                    buf[o + 2u] = 128u;
                }
            }
            q4_vis_image_t fr[12];
            for (int i = 0; i < 12; i++) { fr[i].rgb = buf; fr[i].w = W; fr[i].h = H; }
            q4_vis_encode_opts_t opts;
            q4_vis_encode_opts_default(&opts);
            opts.vid_max_pixels = 262144ULL; /* BALANCED still-image preset budget! */
            q4_vis_patches_t vp;
            int rc = q4_vis_prepare_video_patches(q4v_path, fr, 12u, &opts, &vp);
            CHECK(rc == 0 && vp.grid_t == 6u && vp.resized_w == 480u && vp.resized_h == 256u &&
                  vp.ny == 8u && vp.nx == 15u && vp.n_tokens == 720u,
                  "P0-5 q4_vis_prepare_video_patches(12x 768x432, vid_max_pixels=262K) -> 480x256 (720 tok!)");
            q4_vis_patches_free(&vp);
            free(buf);
        }
        unlink(q4v_path);
    }

    /* 1.3 [P0-4] Uniform MediaNDK seek timestamp planner across 0%..100% */
    {
        int64_t targets[64];
        uint32_t cnt = 0u;
        CHECK(q4_vis_plan_uniform_timestamps_us(180000000LL, 2.0, 64u, targets, &cnt) == 0 &&
              cnt == 64u &&
              targets[0]  == 1406250LL &&
              targets[31] == 88593750LL &&
              targets[63] == 178593750LL,
              "P0-4 uniform planner (180s, fps=2, max=64) spans 1.41s..178.59s (0%..100%)");
        CHECK(q4_vis_plan_uniform_timestamps_us(180000000LL, 2.0, 12u, targets, &cnt) == 0 &&
              cnt == 12u &&
              targets[0] == 7500000LL && targets[5] == 82500000LL && targets[11] == 172500000LL,
              "P0-4 uniform planner (180s, max=12) exact midpoints 7.5s..172.5s");
        CHECK(q4_vis_plan_uniform_timestamps_us(10000000LL, 2.0, 64u, targets, &cnt) == 0 &&
              cnt == 20u && targets[0] == 250000LL && targets[19] == 9750000LL,
              "P0-4 uniform planner (10s, fps=2, max=64) keeps 20 frames at 0.25s..9.75s");
        CHECK(q4_vis_plan_uniform_timestamps_us(0LL, 2.0, 64u, targets, &cnt) != 0 &&
              q4_vis_plan_uniform_timestamps_us(-5LL, 2.0, 64u, targets, &cnt) != 0,
              "P0-4 uniform planner rejects non-positive duration");
    }

    /* 1.4 [P1-5] Exact RGB24 rotation (0/90/180/270/-90) + resize-then-rotate equivalence */
    {
        /* 160x80 landscape: TL=LIME(0,255,0), BL=BLUE(0,0,255), Right=RED(255,0,0) */
        const uint32_t W = 160u, H = 80u;
        uint8_t *src = (uint8_t *)malloc((size_t)W * H * 3u);
        uint8_t *rot = (uint8_t *)malloc((size_t)W * H * 3u);
        uint8_t *r_a = (uint8_t *)malloc(32u * 64u * 3u);
        uint8_t *r_b = (uint8_t *)malloc(32u * 64u * 3u);
        uint8_t *pre = (uint8_t *)malloc(64u * 32u * 3u);
        CHECK(src && rot && r_a && r_b && pre, "P1-5 alloc rotation test buffers");
        if (src && rot && r_a && r_b && pre) {
            for (uint32_t y = 0u; y < H; y++) {
                for (uint32_t x = 0u; x < W; x++) {
                    size_t o = ((size_t)y * W + x) * 3u;
                    if (x < 40u && y < 40u)      { src[o] = 0;   src[o+1] = 255; src[o+2] = 0;   } /* LIME */
                    else if (x < 80u)            { src[o] = 0;   src[o+1] = 0;   src[o+2] = 255; } /* BLUE */
                    else                         { src[o] = 255; src[o+1] = 0;   src[o+2] = 0;   } /* RED */
                }
            }
            uint32_t ow = 0u, oh = 0u;
            /* 90 deg CW: TL=BLUE, TR=LIME, BL=RED, BR=RED (80x160 upright!) */
            CHECK(q4_vis_rotate_rgb24(src, W, H, 90, rot, &ow, &oh) == 0 && ow == 80u && oh == 160u,
                  "P1-5 90 CW produces 80x160");
            q4_vis_image_t im90 = { rot, ow, oh };
            uint32_t r, g, b;
            sample_region_rgb(&im90, 5u, 5u, 10u, 10u, &r, &g, &b);
            CHECK(classify_scene_color(r, g, b) == 2, "P1-5 90 CW TL == BLUE");
            sample_region_rgb(&im90, 65u, 5u, 10u, 10u, &r, &g, &b);
            CHECK(classify_scene_color(r, g, b) == 1, "P1-5 90 CW TR == LIME");
            sample_region_rgb(&im90, 5u, 145u, 10u, 10u, &r, &g, &b);
            CHECK(classify_scene_color(r, g, b) == 0, "P1-5 90 CW BL == RED");
            sample_region_rgb(&im90, 65u, 145u, 10u, 10u, &r, &g, &b);
            CHECK(classify_scene_color(r, g, b) == 0, "P1-5 90 CW BR == RED");

            /* Compare rotate-then-resize vs resize-then-rotate (used in MediaNDK path!):
             * Check exact upright quadrants on step-edge image + <=1 LSB on smooth gradient
             * (where two-pass uint8 intermediate clamping has zero ringing asymmetry). */
            CHECK(q4_vis_resize_bicubic_rgb(rot, 80u, 160u, r_a, 32u, 64u) == 0 &&
                  q4_vis_resize_bicubic_rgb(src, 160u, 80u, pre, 64u, 32u) == 0 &&
                  q4_vis_rotate_rgb24(pre, 64u, 32u, 90, r_b, &ow, &oh) == 0 &&
                  ow == 32u && oh == 64u,
                  "P1-5 rotate-then-resize & resize-then-rotate both succeed");
            {
                double sum_diff = 0.0;
                for (size_t i = 0u; i < 32u * 64u * 3u; i++) {
                    sum_diff += (double)abs((int)r_a[i] - (int)r_b[i]);
                }
                double mean_diff = sum_diff / (double)(32u * 64u * 3u);
                q4_vis_image_t imb = { r_b, 32u, 64u };
                uint32_t br_r, br_g, br_b;
                sample_region_rgb(&imb, 2u, 2u, 8u, 8u, &br_r, &br_g, &br_b);
                int b_tl = classify_scene_color(br_r, br_g, br_b);
                sample_region_rgb(&imb, 22u, 2u, 8u, 8u, &br_r, &br_g, &br_b);
                int b_tr = classify_scene_color(br_r, br_g, br_b);
                sample_region_rgb(&imb, 2u, 52u, 8u, 8u, &br_r, &br_g, &br_b);
                int b_bl = classify_scene_color(br_r, br_g, br_b);
                CHECK(mean_diff < 0.5 && b_tl == 2 && b_tr == 1 && b_bl == 0,
                      "P1-5 resize-then-rotate matches rotate-then-resize (mean<0.5 LSB & exact quadrants)");
            }
            {
                /* Smooth interior gradient: H-then-V and V-then-H agree within <=1 LSB everywhere */
                uint8_t *gsrc = (uint8_t *)malloc((size_t)W * H * 3u);
                uint8_t *grot = (uint8_t *)malloc((size_t)W * H * 3u);
                if (gsrc && grot) {
                    for (uint32_t y = 0u; y < H; y++) {
                        for (uint32_t x = 0u; x < W; x++) {
                            size_t o = ((size_t)y * W + x) * 3u;
                            gsrc[o + 0u] = (uint8_t)(40u + (x * 160u) / W);
                            gsrc[o + 1u] = (uint8_t)(40u + (y * 160u) / H);
                            gsrc[o + 2u] = (uint8_t)(60u + ((x + y) * 120u) / (W + H));
                        }
                    }
                    int max_gdiff = 0;
                    if (q4_vis_rotate_rgb24(gsrc, W, H, 90, grot, &ow, &oh) == 0 &&
                        q4_vis_resize_bicubic_rgb(grot, 80u, 160u, r_a, 32u, 64u) == 0 &&
                        q4_vis_resize_bicubic_rgb(gsrc, 160u, 80u, pre, 64u, 32u) == 0 &&
                        q4_vis_rotate_rgb24(pre, 64u, 32u, 90, r_b, &ow, &oh) == 0) {
                        for (size_t i = 0u; i < 32u * 64u * 3u; i++) {
                            int d = abs((int)r_a[i] - (int)r_b[i]);
                            if (d > max_gdiff) max_gdiff = d;
                        }
                    } else {
                        max_gdiff = 255;
                    }
                    CHECK(max_gdiff <= 1, "P1-5 smooth gradient resize-then-rotate == rotate-then-resize <=1 LSB");
                }
                free(gsrc); free(grot);
            }

            /* -90 == 270 CW: TL=RED, TR=RED, BL=LIME, BR=BLUE */
            CHECK(q4_vis_rotate_rgb24(src, W, H, -90, rot, &ow, &oh) == 0 && ow == 80u && oh == 160u,
                  "P1-5 -90 normalizes to 270 CW (80x160)");
            q4_vis_image_t im270 = { rot, ow, oh };
            sample_region_rgb(&im270, 5u, 5u, 10u, 10u, &r, &g, &b);
            CHECK(classify_scene_color(r, g, b) == 0, "P1-5 270 CW TL == RED");
            sample_region_rgb(&im270, 5u, 145u, 10u, 10u, &r, &g, &b);
            CHECK(classify_scene_color(r, g, b) == 1, "P1-5 270 CW BL == LIME");
            sample_region_rgb(&im270, 65u, 145u, 10u, 10u, &r, &g, &b);
            CHECK(classify_scene_color(r, g, b) == 2, "P1-5 270 CW BR == BLUE");

            /* 180: TL=RED, TR=BLUE, BR=LIME */
            CHECK(q4_vis_rotate_rgb24(src, W, H, 180, rot, &ow, &oh) == 0 && ow == 160u && oh == 80u,
                  "P1-5 180 keeps 160x80");
            q4_vis_image_t im180 = { rot, ow, oh };
            sample_region_rgb(&im180, 145u, 65u, 10u, 10u, &r, &g, &b);
            CHECK(classify_scene_color(r, g, b) == 1, "P1-5 180 BR == LIME");

            /* Reject unsupported angle & aliasing */
            CHECK(q4_vis_rotate_rgb24(src, W, H, 45, rot, &ow, &oh) != 0 &&
                  q4_vis_rotate_rgb24(src, W, H, 90, src, &ow, &oh) != 0,
                  "P1-5 rejects non-90-deg angle and in-place aliasing");
        }
        free(src); free(rot); free(r_a); free(r_b); free(pre);
    }

    /* 1.5 [P2-1] Odd-frame and even-frame midpoint timestamp accuracy */
    {
        double ts[6];
        uint32_t nt = 0u;
        /* 180s / 12f -> meta_fps = 12/180 -> exact [15, 45, 75, 105, 135, 165] */
        CHECK(q4_vis_compute_timestamps_midpoint(12u, 12.0 / 180.0, ts, &nt) == 0 && nt == 6u &&
              fabs(ts[0] - 15.0) < 1e-9 && fabs(ts[5] - 165.0) < 1e-9,
              "P2-1 midpoint 180s/12f pair 0 == 15.0s, pair 5 == 165.0s (0.00s drift)");
        /* Odd 3 frames @ 1.0 fps -> captured at [0.5, 1.5, 2.5] -> pairs [1.0, 2.5] */
        CHECK(q4_vis_compute_timestamps_midpoint(3u, 1.0, ts, &nt) == 0 && nt == 2u &&
              fabs(ts[0] - 1.0) < 1e-9 && fabs(ts[1] - 2.5) < 1e-9,
              "P2-1 midpoint odd 3f @ 1fps -> [1.0, 2.5]");
    }
}

/* ============================================================================
 * Group 2: Live Real-MP4 End-to-End Tests via ffmpeg (180s 6-Scene + 90-deg Portrait)
 * ========================================================================== */

static void test_live_real_mp4_decode(const char *work_dir, const char *dump_dir) {
    printf("[group 2] Live real-MP4 decode via q4_vis_decode_video_file (180s 6-scene + 90/270/180 portrait)\n");

    char p_180s[256], p_base[256], p_rot90cw[256], p_rot270cw[256], p_rot180[256], p_corrupt[256];
    snprintf(p_180s,     sizeof(p_180s),     "%s/vid_180s_6scenes.mp4", work_dir);
    snprintf(p_base,     sizeof(p_base),     "%s/vid_orient_base.mp4",  work_dir);
    snprintf(p_rot90cw,  sizeof(p_rot90cw),  "%s/vid_rot90cw.mp4",      work_dir);
    snprintf(p_rot270cw, sizeof(p_rot270cw), "%s/vid_rot270cw.mp4",     work_dir);
    snprintf(p_rot180,   sizeof(p_rot180),   "%s/vid_rot180.mp4",       work_dir);
    snprintf(p_corrupt,  sizeof(p_corrupt),  "%s/vid_corrupt.mp4",      work_dir);

    /* 2.1 Synthesize REAL 180s 6-color-scene MP4 (RED, LIME, BLUE, YELLOW, MAGENTA, CYAN x 30s each) */
    {
        char *mk180[] = {
            (char *)"ffmpeg", (char *)"-nostdin", (char *)"-y", (char *)"-v", (char *)"error",
            (char *)"-f", (char *)"lavfi", (char *)"-i", (char *)"color=c=#ff0000:s=640x360:d=30:r=24",
            (char *)"-f", (char *)"lavfi", (char *)"-i", (char *)"color=c=#00ff00:s=640x360:d=30:r=24",
            (char *)"-f", (char *)"lavfi", (char *)"-i", (char *)"color=c=#0000ff:s=640x360:d=30:r=24",
            (char *)"-f", (char *)"lavfi", (char *)"-i", (char *)"color=c=#ffff00:s=640x360:d=30:r=24",
            (char *)"-f", (char *)"lavfi", (char *)"-i", (char *)"color=c=#ff00ff:s=640x360:d=30:r=24",
            (char *)"-f", (char *)"lavfi", (char *)"-i", (char *)"color=c=#00ffff:s=640x360:d=30:r=24",
            (char *)"-filter_complex", (char *)"concat=n=6:v=1:a=0",
            (char *)"-c:v", (char *)"libx264", (char *)"-preset", (char *)"ultrafast",
            (char *)"-g", (char *)"120", (char *)"-pix_fmt", (char *)"yuv420p",
            p_180s, NULL
        };
        CHECK(run_argv(mk180) == 0, "2.1a synthesized real 180s 6-scene MP4 via ffmpeg");
    }

    /* Decode 180s MP4 with default fps=2.0, max_frames=64 -> MUST cover ALL 6/6 scenes (0%..100%)! */
    {
        q4_vis_video_frames_t vf;
        char err[256] = {0};
        int rc = q4_vis_decode_video_file(p_180s, 2.0, 64u, 0ULL, &vf, err, sizeof(err));
        CHECK(rc == 0 && vf.n_frames == 64u && vf.timestamps_sec != NULL,
              "2.1b q4_vis_decode_video_file(180s, fps=2.0, max=64) decoded 64 frames");
        if (rc == 0) {
            uint32_t seen[6] = {0};
            for (uint32_t k = 0u; k < vf.n_frames; k++) {
                uint32_t r, g, b;
                sample_region_rgb(&vf.frames[k], vf.frames[k].w / 4u, vf.frames[k].h / 4u,
                                  vf.frames[k].w / 2u, vf.frames[k].h / 2u, &r, &g, &b);
                int cls = classify_scene_color(r, g, b);
                if (cls >= 0 && cls < 6) seen[cls]++;
            }
            printf("  [180s 64f] dims=%ux%u seen={R:%u G:%u B:%u Y:%u M:%u C:%u} ts=[%.2fs..%.2fs]\n",
                   vf.frames[0].w, vf.frames[0].h,
                   seen[0], seen[1], seen[2], seen[3], seen[4], seen[5],
                   vf.timestamps_sec[0], vf.timestamps_sec[vf.n_frames - 1u]);
            CHECK(seen[0] >= 8u && seen[1] >= 8u && seen[2] >= 8u &&
                  seen[3] >= 8u && seen[4] >= 8u && seen[5] >= 8u,
                  "2.1c [P0-4] ALL 6/6 scenes across 0%..100% of 180s video decoded (zero 82.7% blind spot!)");

            /* Verify M-RoPE pair timestamps span full 180s cleanly */
            double ts[32];
            uint32_t nt = 0u;
            CHECK(q4_vis_compute_timestamps(vf.indices, vf.n_frames, vf.meta_fps, ts, &nt) == 0 &&
                  nt == 32u &&
                  fabs(ts[0] - 2.8125) < 0.05 &&
                  fabs(ts[31] - 177.1875) < 0.05,
                  "2.1d [P2-1] 180s 64f M-RoPE timestamps exact [2.81s..177.19s]");

            if (dump_dir && dump_dir[0]) {
                /* Dump 1 representative frame from each of the 6 scenes (f5, f16, f27, f37, f48, f59) */
                const uint32_t picks[6] = { 5u, 16u, 27u, 37u, 48u, 59u };
                for (int s = 0; s < 6; s++) {
                    char fp[320];
                    snprintf(fp, sizeof(fp), "%s/scene6_180s_s%d_f%u.ppm", dump_dir, s, picks[s]);
                    (void)write_ppm(fp, vf.frames[picks[s]].rgb, vf.frames[picks[s]].w, vf.frames[picks[s]].h);
                }
            }
            q4_vis_video_frames_free(&vf);
        }
    }

    /* Decode 180s MP4 with BALANCED max_frames=12 & still-preset 262K -> exact 2f/scene + 448x256 + 15..165s! */
    {
        q4_vis_video_frames_t vf;
        char err[256] = {0};
        int rc = q4_vis_decode_video_file(p_180s, 2.0, 12u, 262144ULL, &vf, err, sizeof(err));
        CHECK(rc == 0 && vf.n_frames == 12u,
              "2.2a q4_vis_decode_video_file(180s, max=12, BALANCED 262K) decoded 12 frames");
        if (rc == 0) {
            bool scene_pair_ok = true;
            for (uint32_t k = 0u; k < 12u; k++) {
                uint32_t r, g, b;
                sample_region_rgb(&vf.frames[k], vf.frames[k].w / 4u, vf.frames[k].h / 4u,
                                  vf.frames[k].w / 2u, vf.frames[k].h / 2u, &r, &g, &b);
                if (classify_scene_color(r, g, b) != (int)(k / 2u)) scene_pair_ok = false;
            }
            double ts[6];
            uint32_t nt = 0u;
            int trc = q4_vis_compute_timestamps(vf.indices, vf.n_frames, vf.meta_fps, ts, &nt);
            printf("  [180s 12f BALANCED] dims=%ux%u ts=[%.1f, %.1f, %.1f, %.1f, %.1f, %.1f]\n",
                   vf.frames[0].w, vf.frames[0].h, ts[0], ts[1], ts[2], ts[3], ts[4], ts[5]);
            CHECK(scene_pair_ok, "2.2b [P0-4] 180s 12f hits exact 2 frames per scene [RR,GG,BB,YY,MM,CC]");
            CHECK(vf.frames[0].w == 480u && vf.frames[0].h == 256u,
                  "2.2c [P0-5] 180s 12f @ 262K decoded at legible 480x256 (zero 192x96 crush)");
            if (dump_dir && dump_dir[0]) {
                char fp[320];
                snprintf(fp, sizeof(fp), "%s/balanced_12f_480x256_f0.ppm", dump_dir);
                (void)write_ppm(fp, vf.frames[0].rgb, vf.frames[0].w, vf.frames[0].h);
            }
            CHECK(trc == 0 && nt == 6u &&
                  fabs(ts[0] - 15.0) < 0.05 && fabs(ts[1] - 45.0) < 0.05 &&
                  fabs(ts[2] - 75.0) < 0.05 && fabs(ts[3] - 105.0) < 0.05 &&
                  fabs(ts[4] - 135.0) < 0.05 && fabs(ts[5] - 165.0) < 0.05,
                  "2.2d [P2-1] 180s 12f M-RoPE timestamps exact [15,45,75,105,135,165] (0.00s drift!)");
            q4_vis_video_frames_free(&vf);
        }
    }

    /* 2.3 Synthesize REAL 90-deg CW, 270-deg CW, and 180-deg displaymatrix portrait MP4s (coded 1920x1080) */
    {
        /* Coded 1920x1080: Left=BLUE, TL(480x540)=LIME, Right=RED */
        char *mkbase[] = {
            (char *)"ffmpeg", (char *)"-nostdin", (char *)"-y", (char *)"-v", (char *)"error",
            (char *)"-f", (char *)"lavfi", (char *)"-i", (char *)"color=c=#0000ff:s=1920x1080:d=2:r=24",
            (char *)"-vf", (char *)"drawbox=x=960:y=0:w=960:h=1080:color=#ff0000:t=fill,drawbox=x=0:y=0:w=480:h=540:color=#00ff00:t=fill",
            (char *)"-c:v", (char *)"libx264", (char *)"-preset", (char *)"ultrafast",
            (char *)"-pix_fmt", (char *)"yuv420p", p_base, NULL
        };
        /* -display_rotation -90 writes MP4 tkhd 90 deg CW (portrait camera orientation) */
        char *mk90cw[] = {
            (char *)"ffmpeg", (char *)"-nostdin", (char *)"-y", (char *)"-v", (char *)"error",
            (char *)"-display_rotation", (char *)"-90", (char *)"-i", p_base,
            (char *)"-c", (char *)"copy", p_rot90cw, NULL
        };
        char *mk270cw[] = {
            (char *)"ffmpeg", (char *)"-nostdin", (char *)"-y", (char *)"-v", (char *)"error",
            (char *)"-display_rotation", (char *)"90", (char *)"-i", p_base,
            (char *)"-c", (char *)"copy", p_rot270cw, NULL
        };
        char *mk180[] = {
            (char *)"ffmpeg", (char *)"-nostdin", (char *)"-y", (char *)"-v", (char *)"error",
            (char *)"-display_rotation", (char *)"180", (char *)"-i", p_base,
            (char *)"-c", (char *)"copy", p_rot180, NULL
        };
        CHECK(run_argv(mkbase) == 0 && run_argv(mk90cw) == 0 &&
              run_argv(mk270cw) == 0 && run_argv(mk180) == 0,
              "2.3a synthesized real displaymatrix 90CW / 270CW / 180 MP4 fixtures");
    }

    /* Decode 90-deg CW portrait MP4 -> MUST be upright portrait (rw < rh, aspect ~0.56, TL=BLUE TR=LIME BL/BR=RED) */
    {
        q4_vis_video_frames_t vf;
        char err[256] = {0};
        int rc = q4_vis_decode_video_file(p_rot90cw, 2.0, 12u, 0ULL, &vf, err, sizeof(err));
        CHECK(rc == 0 && vf.n_frames >= 2u, "2.3b decoded 90-deg CW portrait MP4");
        if (rc == 0) {
            const q4_vis_image_t *im = &vf.frames[0];
            double ar = (double)im->w / (double)im->h;
            uint32_t r, g, b;
            sample_region_rgb(im, im->w / 8u, im->h / 16u, im->w / 4u, im->h / 8u, &r, &g, &b);
            int tl = classify_scene_color(r, g, b);
            sample_region_rgb(im, (im->w * 5u) / 8u, im->h / 16u, im->w / 4u, im->h / 8u, &r, &g, &b);
            int tr = classify_scene_color(r, g, b);
            sample_region_rgb(im, im->w / 8u, (im->h * 11u) / 16u, im->w / 4u, im->h / 8u, &r, &g, &b);
            int bl = classify_scene_color(r, g, b);
            sample_region_rgb(im, (im->w * 5u) / 8u, (im->h * 11u) / 16u, im->w / 4u, im->h / 8u, &r, &g, &b);
            int br = classify_scene_color(r, g, b);
            printf("  [rot90cw] src=%ux%u out=%ux%u ar=%.3f (target 0.562) quadrants={TL:%d TR:%d BL:%d BR:%d}\n",
                   vf.src_w, vf.src_h, im->w, im->h, ar, tl, tr, bl, br);
            CHECK(vf.src_w == 1080u && vf.src_h == 1920u && im->w < im->h &&
                  fabs(ar - (1080.0 / 1920.0)) < 0.08,
                  "2.3c [P1-5] 90CW portrait MP4 decodes upright portrait (zero 3.38x landscape squish!)");
            CHECK(tl == 2 && tr == 1 && bl == 0 && br == 0,
                  "2.3d [P1-5] 90CW portrait pixels exact upright {TL=BLUE, TR=LIME, BL=RED, BR=RED}");
            if (dump_dir && dump_dir[0]) {
                char fp[320];
                snprintf(fp, sizeof(fp), "%s/portrait_rot90cw_f0.ppm", dump_dir);
                (void)write_ppm(fp, im->rgb, im->w, im->h);
            }
            q4_vis_video_frames_free(&vf);
        }
    }

    /* Decode 270-deg CW portrait MP4 -> upright portrait {TL=RED, TR=RED, BL=LIME, BR=BLUE} */
    {
        q4_vis_video_frames_t vf;
        char err[256] = {0};
        int rc = q4_vis_decode_video_file(p_rot270cw, 2.0, 12u, 0ULL, &vf, err, sizeof(err));
        CHECK(rc == 0 && vf.n_frames >= 2u, "2.4a decoded 270-deg CW portrait MP4");
        if (rc == 0) {
            const q4_vis_image_t *im = &vf.frames[0];
            uint32_t r, g, b;
            sample_region_rgb(im, im->w / 8u, im->h / 16u, im->w / 4u, im->h / 8u, &r, &g, &b);
            int tl = classify_scene_color(r, g, b);
            sample_region_rgb(im, im->w / 8u, (im->h * 13u) / 16u, im->w / 4u, im->h / 8u, &r, &g, &b);
            int bl = classify_scene_color(r, g, b);
            sample_region_rgb(im, (im->w * 5u) / 8u, (im->h * 13u) / 16u, im->w / 4u, im->h / 8u, &r, &g, &b);
            int br = classify_scene_color(r, g, b);
            CHECK(vf.src_w == 1080u && vf.src_h == 1920u && im->w < im->h &&
                  tl == 0 && bl == 1 && br == 2,
                  "2.4b [P1-5] 270CW portrait MP4 upright portrait {TL=RED, BL=LIME, BR=BLUE}");
            if (dump_dir && dump_dir[0]) {
                char fp[320];
                snprintf(fp, sizeof(fp), "%s/portrait_rot270cw_f0.ppm", dump_dir);
                (void)write_ppm(fp, im->rgb, im->w, im->h);
            }
            q4_vis_video_frames_free(&vf);
        }
    }

    /* Decode 180-deg landscape MP4 -> stays landscape (w > h), BR=LIME */
    {
        q4_vis_video_frames_t vf;
        char err[256] = {0};
        int rc = q4_vis_decode_video_file(p_rot180, 2.0, 12u, 0ULL, &vf, err, sizeof(err));
        CHECK(rc == 0 && vf.n_frames >= 2u, "2.5a decoded 180-deg landscape MP4");
        if (rc == 0) {
            const q4_vis_image_t *im = &vf.frames[0];
            uint32_t r, g, b;
            sample_region_rgb(im, (im->w * 13u) / 16u, (im->h * 5u) / 8u, im->w / 8u, im->h / 4u, &r, &g, &b);
            int br = classify_scene_color(r, g, b);
            CHECK(vf.src_w == 1920u && vf.src_h == 1080u && im->w > im->h && br == 1,
                  "2.5b [P1-5] 180-deg MP4 preserves landscape orientation & upright BR=LIME");
            q4_vis_video_frames_free(&vf);
        }
    }

    /* 2.5b Synthesize 12s 768x432 testsrc2 (crisp SMPTE bars + frame counter) & decode @ BALANCED 262K -> 480x256 */
    {
        char p_ts2[256];
        snprintf(p_ts2, sizeof(p_ts2), "%s/vid_768x432_testsrc2.mp4", work_dir);
        char *mkts2[] = {
            (char *)"ffmpeg", (char *)"-nostdin", (char *)"-y", (char *)"-v", (char *)"error",
            (char *)"-f", (char *)"lavfi", (char *)"-i", (char *)"testsrc2=s=768x432:d=12:r=24",
            (char *)"-c:v", (char *)"libx264", (char *)"-preset", (char *)"ultrafast",
            (char *)"-pix_fmt", (char *)"yuv420p", p_ts2, NULL
        };
        if (run_argv(mkts2) == 0) {
            q4_vis_video_frames_t vf;
            char err[256] = {0};
            int rc = q4_vis_decode_video_file(p_ts2, 2.0, 12u, 262144ULL, &vf, err, sizeof(err));
            CHECK(rc == 0 && vf.n_frames == 12u && vf.frames[0].w == 480u && vf.frames[0].h == 256u,
                  "2.5c [P0-5] live 12f 768x432 testsrc2 @ 262K decodes at legible 480x256 (zero 192x96 crush)");
            if (rc == 0) {
                if (dump_dir && dump_dir[0]) {
                    char fp[320];
                    snprintf(fp, sizeof(fp), "%s/balanced_12f_480x256_testsrc2_f6.ppm", dump_dir);
                    (void)write_ppm(fp, vf.frames[6].rgb, vf.frames[6].w, vf.frames[6].h);
                }
                q4_vis_video_frames_free(&vf);
            }
            unlink(p_ts2);
        }
    }

    /* 2.6 Corrupt/truncated MP4 fails cleanly with zero leaks */
    {
        FILE *f = fopen(p_corrupt, "wb");
        if (f) {
            const uint8_t junk[64] = { 0, 0, 0, 24, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm' };
            (void)fwrite(junk, 1u, sizeof(junk), f);
            fclose(f);
        }
        q4_vis_video_frames_t vf;
        char err[256] = {0};
        CHECK(q4_vis_decode_video_file(p_corrupt, 2.0, 12u, 0ULL, &vf, err, sizeof(err)) != 0,
              "2.6 corrupt MP4 fails closed cleanly");
    }

    unlink(p_180s); unlink(p_base); unlink(p_rot90cw);
    unlink(p_rot270cw); unlink(p_rot180); unlink(p_corrupt);
}

int main(int argc, char **argv) {
    const char *dump_dir = NULL;
    bool skip_ffmpeg = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dump-ppm") == 0 && i + 1 < argc) {
            dump_dir = argv[++i];
        } else if (strcmp(argv[i], "--no-ffmpeg") == 0) {
            skip_ffmpeg = true;
        }
    }

    test_pure_c11_video_hardening();

    if (!skip_ffmpeg) {
        char *chk_ff[] = { (char *)"ffmpeg", (char *)"-version", NULL };
        char wdir[128];
        snprintf(wdir, sizeof(wdir), "/tmp/q4_v41_vid_hard_%ld", (long)getpid());
        if (mkdir(wdir, 0700) == 0) {
            if (run_argv(chk_ff) == 0) {
                test_live_real_mp4_decode(wdir, dump_dir);
            } else {
                printf("[info] ffmpeg not on PATH; skipped live MP4 synthesis group\n");
            }
            rmdir(wdir);
        }
    }

    printf("\n=== test_v41_video_decode_hardening summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
