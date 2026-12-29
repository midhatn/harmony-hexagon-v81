/* SPDX-License-Identifier: Apache-2.0
 *
 * test_img_v42_features.c — Comprehensive Unit, Parity, Concurrency & Memory-Cap
 *                           Test Suite for Harmony v4.2 FLUX.2 Mobile Image Studio
 *
 * Covers all 3 clean-room Apache-2.0 tracks under GCC/Clang (-Wall -Wextra -Werror)
 * and ASan + LSan + UBSan:
 *   - Track 4.2-8G: Overlapped double-buffered linear_2slot O_DIRECT DiT streamer
 *                   (0/N resident, <= 220 MiB HWM, 0-ULP bit-exactness, overlap speedup)
 *   - Track 4.2-8C: Zero-Mask Background Pixel Lock (Snapback, PSNR = +inf outside mask),
 *                   pixel-masked inpainting (--denoise, --diff-diffusion), and --facefix
 *   - Track 4.2-8F: Warm causal Text-Encoder KV prefix cache (0-ULP FP32 parity, FP16
 *                   compact parity, LRU + SHA-256 invalidation) & blend_per_batch
 *                   streaming tiled VAE decode (-36%..-42%+ RAM, 0 tile seams)
 */

#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "q4_img_runtime.h"
#include "q4_img_overlap_stream.h"
#include "q4_img_inpaint_snapback.h"
#include "q4_img_te_prefix_cache.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                                \
    if (cond) {                                                              \
        g_pass++;                                                            \
    } else {                                                                 \
        g_fail++;                                                            \
        fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
    }                                                                        \
} while (0)

static uint32_t g_rng = 0x42026129u;
static uint32_t rng_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
static float rng_f32(float lo, float hi) {
    float u = (float)((rng_u32() >> 8) & 0xFFFFFFu) / 16777216.0f;
    return lo + u * (hi - lo);
}

static void sleep_ms(uint32_t ms) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    (void)nanosleep(&ts, NULL);
}

static void v42_get_tmp_dir(char *out, size_t cap) {
    if (!out || cap == 0u) return;
    const char *env_tmp = getenv("TMPDIR");
    if (env_tmp && env_tmp[0]) {
        size_t len = strlen(env_tmp);
        while (len > 1u && env_tmp[len - 1u] == '/') len--;
        if (len + 1u <= cap) {
            memcpy(out, env_tmp, len);
            out[len] = '\0';
            return;
        }
    }
#if defined(__ANDROID__)
    if (access("/data/local/tmp", W_OK) == 0) {
        snprintf(out, cap, "/data/local/tmp");
        return;
    }
#endif
    snprintf(out, cap, "/tmp");
}

/* =========================================================================
 * Helper: Build a real valid .q4img container in TMPDIR for 4.2-8G streaming
 * ========================================================================= */

static int write_synthetic_dit_q4img(const char *path,
                                     uint32_t n_blocks,
                                     size_t blk_bytes,
                                     q4_img_overlap_block_desc_t *out_descs) {
    const uint64_t tbl_off  = 4096ULL;
    const uint64_t tbl_sz   = (uint64_t)n_blocks * (uint64_t)sizeof(q4_img_tensor_desc_t);
    const uint64_t data_off = (tbl_off + tbl_sz + 4095ULL) & ~4095ULL;
    const uint64_t stride   = ((uint64_t)blk_bytes + 4095ULL) & ~4095ULL;
    const uint64_t total_b  = data_off + (uint64_t)n_blocks * stride;

    uint8_t *img = (uint8_t *)calloc(1u, (size_t)total_b);
    if (!img) return -1;

    q4_img_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic            = Q4_MAGIC_IMG;
    hdr.version          = Q4_IMG_FMT_VERSION;
    hdr.header_bytes     = (uint32_t)sizeof(q4_img_header_t);
    hdr.arch_id          = Q4_IMG_ARCH_FLUX2_KLEIN_4B;
    hdr.component_kind   = Q4_IMG_COMP_DIT;
    hdr.flags            = Q4_IMG_FLAG_COMMERCIAL_OK | Q4_IMG_FLAG_IS_DISTILLED |
                           Q4_IMG_FLAG_HDR_AUTH_SHA256;
    hdr.hidden_size      = 3072u;
    hdr.mlp_dim          = 9216u;
    hdr.n_double_layers  = 5u;
    hdr.n_single_layers  = 20u;
    hdr.n_heads          = 24u;
    hdr.n_kv_heads       = 24u;
    hdr.head_dim         = 128u;
    hdr.in_channels      = 128u;
    hdr.txt_dim          = 7680u;
    hdr.n_rope_axes      = 4u;
    hdr.rope_axes_dims[0] = 32u; hdr.rope_axes_dims[1] = 32u;
    hdr.rope_axes_dims[2] = 32u; hdr.rope_axes_dims[3] = 32u;
    hdr.rope_theta       = 2000.0f;
    hdr.norm_eps         = 1e-6f;
    hdr.default_steps    = 4u;
    hdr.default_cfg      = 1.0f;
    hdr.flow_base_shift  = 0.5f;
    hdr.tensor_table_off = tbl_off;
    hdr.tensor_count     = n_blocks;
    hdr.data_off         = data_off;
    hdr.total_file_bytes = total_b;
    snprintf(hdr.license_spdx, sizeof(hdr.license_spdx), "Apache-2.0");
    snprintf(hdr.quant_profile, sizeof(hdr.quant_profile), "v42-ovl-test");

    q4_img_tensor_desc_t *tds = (q4_img_tensor_desc_t *)(img + tbl_off);
    for (uint32_t i = 0u; i < n_blocks; i++) {
        /* Vary block size slightly to test non-4K tail lengths as well */
        const size_t this_sz = (i % 3u == 1u && blk_bytes > 513u) ? (blk_bytes - 317u) : blk_bytes;
        const uint64_t off   = data_off + (uint64_t)i * stride;
        tds[i].role_id     = Q4_IMG_ROLE_SGL_LINEAR1;
        tds[i].block_id    = (int16_t)i;
        tds[i].qtype       = Q4_QT_HVX_Q8_G64;
        tds[i].layout_mode = Q4_LAYOUT_HVX_TILE32;
        tds[i].dims[0]     = 64u;
        tds[i].dims[1]     = 64u;
        tds[i].file_offset = off;
        tds[i].byte_size   = (uint64_t)this_sz;

        uint8_t *dst = img + off;
        for (size_t b = 0u; b < this_sz; b++) {
            dst[b] = (uint8_t)((i * 73u + b * 29u + (b >> 8) * 11u + 17u) & 0xFFu);
        }
        if (out_descs) {
            out_descs[i].block_id    = i;
            out_descs[i].file_offset = off;
            out_descs[i].byte_size   = this_sz;
            out_descs[i].user_tag    = 0xA000u + i;
        }
    }

    q4_img_compute_file_sha256(&hdr, img + tbl_off, (size_t)(total_b - tbl_off), hdr.payload_sha256);
    memcpy(img, &hdr, sizeof(hdr));

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(img); return -1; }
    size_t wr = fwrite(img, 1u, (size_t)total_b, fp);
    fclose(fp);
    free(img);
    return (wr == (size_t)total_b) ? 0 : -1;
}

typedef struct ovl_accum_ctx {
    float    acc[64];
    uint32_t expected_blocks;
    uint32_t seen_blocks;
    uint32_t fail_at_seq;
    uint32_t sleep_per_block_ms;
    bool     tag_mismatch;
} ovl_accum_ctx_t;

static int ovl_accum_compute_cb(uint32_t seq_idx,
                                const q4_img_overlap_slot_view_t *slot,
                                void *user) {
    ovl_accum_ctx_t *ctx = (ovl_accum_ctx_t *)user;
    if (ctx->fail_at_seq != UINT32_MAX && seq_idx == ctx->fail_at_seq) {
        return Q4_IMG_ERR_DSP;
    }
    if (slot->block_id != seq_idx || slot->user_tag != (0xA000u + seq_idx)) {
        ctx->tag_mismatch = true;
    }
    if (ctx->sleep_per_block_ms > 0u) {
        sleep_ms(ctx->sleep_per_block_ms);
    }
    /* Deterministic FP32 linear combination across payload bytes */
    for (size_t i = 0u; i < slot->valid_bytes; i++) {
        const uint32_t lane = (uint32_t)(i & 63u);
        const float val = ((float)slot->payload_ptr[i] - 127.5f) * (1.0f / 256.0f);
        ctx->acc[lane] = ctx->acc[lane] * 0.9999f + val * (1.0f + 0.01f * (float)seq_idx);
    }
    ctx->seen_blocks++;
    return Q4_IMG_OK;
}

typedef struct sim_io_ctx {
    uint32_t read_ms;
    uint32_t fail_at_offset;
    bool     has_fail_offset;
} sim_io_ctx_t;

static int sim_delay_read_cb(uint64_t file_offset,
                             uint8_t *dst_buf,
                             size_t dst_cap,
                             size_t head_pad,
                             size_t payload_bytes,
                             bool *out_used_odirect,
                             void *user) {
    sim_io_ctx_t *ctx = (sim_io_ctx_t *)user;
    if (out_used_odirect) *out_used_odirect = true;
    if (head_pad > dst_cap || payload_bytes > dst_cap - head_pad) return Q4_IMG_ERR_ARG;
    if (ctx->has_fail_offset && (uint32_t)file_offset == ctx->fail_at_offset) {
        return Q4_IMG_ERR_IO;
    }
    if (ctx->read_ms > 0u) sleep_ms(ctx->read_ms);
    uint8_t *p = dst_buf + head_pad;
    const uint32_t blk_id = (uint32_t)(file_offset / 65536ULL);
    for (size_t i = 0u; i < payload_bytes; i++) {
        p[i] = (uint8_t)((blk_id * 41u + i * 19u + 5u) & 0xFFu);
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 1. Track 4.2-8G Tests: Overlapped linear_2slot O_DIRECT DiT Streaming
 * ========================================================================= */

static void test_track_8g_overlap_stream(void) {
    printf("[test] Track 4.2-8G: Overlapped linear_2slot O_DIRECT DiT Streaming (0/N resident)...\n");

    char tmp_dir[256];
    v42_get_tmp_dir(tmp_dir, sizeof(tmp_dir));
    char q4_path[512];
    snprintf(q4_path, sizeof(q4_path), "%s/q4img_v42_ovl_%ld.q4img", tmp_dir, (long)getpid());
    const uint32_t n_blocks = 25u; /* Exact FLUX.2-klein-4B 5 double + 20 single block count */
    const size_t   blk_sz   = 65536u;
    q4_img_overlap_block_desc_t descs[25];

    CHECK(write_synthetic_dit_q4img(q4_path, n_blocks, blk_sz, descs) == 0,
          "8G: write synthetic 25-block FLUX.2 .q4img container");

    char err[256] = {0};
    q4_img_file_t *f = NULL;
    CHECK(q4_img_file_open(q4_path, true, false, &f, err, sizeof(err)) == Q4_IMG_OK && f != NULL,
          "8G: open & SHA-256 verify 25-block container");

    /* Synchronous sequential baseline */
    ovl_accum_ctx_t ref_ctx;
    memset(&ref_ctx, 0, sizeof(ref_ctx));
    ref_ctx.expected_blocks = n_blocks;
    ref_ctx.fail_at_seq     = UINT32_MAX;
    uint8_t *seq_buf = (uint8_t *)malloc(blk_sz);
    CHECK(seq_buf != NULL, "8G: alloc sequential baseline buffer");
    if (f && seq_buf) {
        for (uint32_t i = 0u; i < n_blocks; i++) {
            int rrc = q4_img_file_read_exact(f, descs[i].file_offset, seq_buf, descs[i].byte_size);
            CHECK(rrc == Q4_IMG_OK, "8G: sequential baseline read_exact");
            q4_img_overlap_slot_view_t v;
            memset(&v, 0, sizeof(v));
            v.payload_ptr = seq_buf;
            v.valid_bytes = descs[i].byte_size;
            v.block_id    = descs[i].block_id;
            v.user_tag    = descs[i].user_tag;
            (void)ovl_accum_compute_cb(i, &v, &ref_ctx);
        }
    }
    free(seq_buf);

    /* Overlapped double-buffered linear_2slot run */
    q4_img_overlap_cfg_t cfg;
    q4_img_overlap_cfg_default(&cfg);
    cfg.max_block_bytes = blk_sz;
    cfg.chunk_bytes     = 16384u;
    cfg.hwm_cap_bytes   = Q4_IMG_OVL_DEFAULT_HWM_CAP_BYTES;
    q4_img_overlap_stream_t *st = NULL;
    CHECK(q4_img_overlap_stream_create(&cfg, &st) == Q4_IMG_OK && st != NULL,
          "8G: create linear_2slot overlapped streamer");

    ovl_accum_ctx_t ovl_ctx;
    memset(&ovl_ctx, 0, sizeof(ovl_ctx));
    ovl_ctx.expected_blocks = n_blocks;
    ovl_ctx.fail_at_seq     = UINT32_MAX;
    if (st && f) {
        CHECK(q4_img_overlap_stream_run_schedule(st, f, descs, n_blocks,
                                                 ovl_accum_compute_cb, &ovl_ctx) == Q4_IMG_OK,
              "8G: run_schedule over 25 real file blocks succeeds");
        CHECK(ovl_ctx.seen_blocks == n_blocks && !ovl_ctx.tag_mismatch,
              "8G: all 25 blocks processed in exact order with matching tags");
        CHECK(memcmp(ref_ctx.acc, ovl_ctx.acc, sizeof(ref_ctx.acc)) == 0,
              "8G: 0-ULP bit-exact parity vs synchronous sequential baseline");

        q4_img_overlap_stats_t stats;
        q4_img_overlap_stream_get_stats(st, &stats);
        CHECK(stats.blocks_streamed == n_blocks &&
              stats.peak_staging_bytes == 2ULL * (uint64_t)blk_sz &&
              stats.hwm_within_cap && stats.strict_zero_resident,
              "8G: strict 2-slot HWM == 2 * slot_cap <= 220 MiB cap (0/N resident)");

        /* Unaligned file_offset edge case (123 bytes into block 0) */
        q4_img_overlap_block_desc_t unal = { 0u, descs[0].file_offset + 123ULL, 4096u, 0xA000u };
        uint8_t ref_unal[4096];
        CHECK(q4_img_file_read_exact(f, unal.file_offset, ref_unal, sizeof(ref_unal)) == Q4_IMG_OK,
              "8G: read unaligned reference slice");
        CHECK(q4_img_overlap_stream_prefetch(st, f, &unal, 0u) == Q4_IMG_OK,
              "8G: prefetch unaligned file offset succeeds");
        q4_img_overlap_slot_view_t uv;
        CHECK(q4_img_overlap_stream_acquire(st, 0u, &uv) == Q4_IMG_OK &&
              uv.valid_bytes == sizeof(ref_unal) &&
              memcmp(uv.payload_ptr, ref_unal, sizeof(ref_unal)) == 0,
              "8G: unaligned file offset payload is 0-byte exact");
        /* Prefetching into an IN_USE slot MUST fail closed */
        CHECK(q4_img_overlap_stream_prefetch(st, f, &unal, 0u) == Q4_IMG_ERR_ARG,
              "8G: prefetch into IN_USE slot rejected fail-closed");
        CHECK(q4_img_overlap_stream_release(st, 0u) == Q4_IMG_OK,
              "8G: release IN_USE slot succeeds");
    }
    q4_img_overlap_stream_destroy(st);
    q4_img_file_close(f);
    (void)unlink(q4_path);

    /* Hard 220 MiB HWM cap enforcement test: 2 * 120 MiB = 240 MiB > 220 MiB MUST fail! */
    {
        q4_img_overlap_cfg_t big_cfg;
        q4_img_overlap_cfg_default(&big_cfg);
        big_cfg.max_block_bytes = 120u * 1024u * 1024u;
        q4_img_overlap_stream_t *bad_st = NULL;
        CHECK(q4_img_overlap_stream_create(&big_cfg, &bad_st) == Q4_IMG_ERR_OOM && bad_st == NULL,
              "8G: 2 * 120 MiB > 220 MiB HWM cap fails closed with Q4_IMG_ERR_OOM");
    }

    /* Real concurrency overlap speedup test: 10 blocks x (12ms IO || 12ms compute) */
    {
        sim_io_ctx_t sctx = { 12u, 0u, false };
        q4_img_overlap_cfg_t ocfg;
        q4_img_overlap_cfg_default(&ocfg);
        ocfg.max_block_bytes  = 32768u;
        ocfg.custom_read_fn   = sim_delay_read_cb;
        ocfg.custom_read_user = &sctx;
        q4_img_overlap_stream_t *ost = NULL;
        CHECK(q4_img_overlap_stream_create(&ocfg, &ost) == Q4_IMG_OK && ost != NULL,
              "8G: create simulated-latency overlap streamer");

        q4_img_overlap_block_desc_t sblks[10];
        for (uint32_t i = 0u; i < 10u; i++) {
            sblks[i].block_id    = i;
            sblks[i].file_offset = (uint64_t)i * 65536ULL;
            sblks[i].byte_size   = 32768u;
            sblks[i].user_tag    = 0xA000u + i;
        }
        ovl_accum_ctx_t actx;
        memset(&actx, 0, sizeof(actx));
        actx.expected_blocks    = 10u;
        actx.fail_at_seq        = UINT32_MAX;
        actx.sleep_per_block_ms = 12u;

        if (ost) {
            CHECK(q4_img_overlap_stream_run_schedule(ost, NULL, sblks, 10u,
                                                     ovl_accum_compute_cb, &actx) == Q4_IMG_OK,
                  "8G: simulated overlapped 10-block run succeeds");
            q4_img_overlap_stats_t sstats;
            q4_img_overlap_stream_get_stats(ost, &sstats);
            const double seq_sum_ms = (double)(sstats.io_bg_ns + sstats.compute_ns) * 1e-6;
            const double wall_ms    = (double)sstats.wall_ns * 1e-6;
            printf("    [8G overlap] seq_sum=%.1f ms, overlapped_wall=%.1f ms (speedup=%.2fx, io_hidden=%.1f%%)\n",
                   seq_sum_ms, wall_ms, (wall_ms > 0.0) ? (seq_sum_ms / wall_ms) : 1.0,
                   sstats.overlap_efficiency_pct);
            CHECK(wall_ms < 0.78 * seq_sum_ms && sstats.overlap_efficiency_pct >= 50.0,
                  "8G: real POSIX thread overlap cuts wall time significantly vs sequential");

            /* Early compute error at block 3 while block 4 is prefetching -> clean drain, 0 leaks */
            actx.fail_at_seq        = 3u;
            actx.sleep_per_block_ms = 2u;
            CHECK(q4_img_overlap_stream_run_schedule(ost, NULL, sblks, 10u,
                                                     ovl_accum_compute_cb, &actx) == Q4_IMG_ERR_DSP,
                  "8G: compute error mid-schedule drains in-flight prefetch cleanly");

            /* I/O error injection at block 5 -> propagates Q4_IMG_ERR_IO cleanly */
            actx.fail_at_seq     = UINT32_MAX;
            sctx.has_fail_offset = true;
            sctx.fail_at_offset  = 5u * 65536u;
            CHECK(q4_img_overlap_stream_run_schedule(ost, NULL, sblks, 10u,
                                                     ovl_accum_compute_cb, &actx) == Q4_IMG_ERR_IO,
                  "8G: I/O read error at block 5 propagates Q4_IMG_ERR_IO cleanly");
            sctx.has_fail_offset = false;

            /* Cooperative cancellation & reset */
            q4_img_overlap_stream_cancel(ost);
            CHECK(q4_img_overlap_stream_run_schedule(ost, NULL, sblks, 10u,
                                                     ovl_accum_compute_cb, &actx) == Q4_IMG_ERR_CANCELLED,
                  "8G: cancelled streamer aborts cleanly with Q4_IMG_ERR_CANCELLED");
            q4_img_overlap_stream_reset_cancel(ost);
            sctx.read_ms            = 0u;
            actx.sleep_per_block_ms = 0u;
            CHECK(q4_img_overlap_stream_run_schedule(ost, NULL, sblks, 10u,
                                                     ovl_accum_compute_cb, &actx) == Q4_IMG_OK,
                  "8G: reset_cancel restores streamer cleanly");
        }
        q4_img_overlap_stream_destroy(ost);
    }

    /* Rule-2 analytical FLUX.2-klein-4B 8 GB cost model check (~42s -> ~25-28s, <= 220 MiB HWM) */
    {
        q4_img_overlap_cost_model_t m;
        CHECK(q4_img_overlap_estimate_model(25u, 104u * 1024u * 1024u,
                                            2150ULL * 1024ULL * 1024ULL, 4u,
                                            0.55, 6200.0, Q4_IMG_OVL_DEFAULT_HWM_CAP_BYTES, &m) == Q4_IMG_OK,
              "8G: Rule-2 FLUX.2 analytical overlap model succeeds");
        CHECK(m.fits_8gb_hwm_cap &&
              m.linear_2slot_hwm_bytes == 208ULL * 1024ULL * 1024ULL &&
              m.overlapped_wall_ms < m.sequential_wall_ms &&
              m.wall_speedup_x > 1.40 && m.io_hidden_pct > 85.0,
              "8G: FLUX.2 8 GB model fits <= 220 MiB HWM with >1.4x overlap wall speedup");
        printf("    [8G model] HWM=%.1f MiB, seq=%.1f s -> ovl=%.1f s (%.2fx, hidden=%.1f%%)\n",
               (double)m.linear_2slot_hwm_bytes / (1024.0 * 1024.0),
               m.sequential_wall_ms * 1e-3, m.overlapped_wall_ms * 1e-3,
               m.wall_speedup_x, m.io_hidden_pct);
    }
}

/* =========================================================================
 * 2. Track 4.2-8C Tests: Snapback, Masked Inpainting, Diff-Diffusion, Facefix
 * ========================================================================= */

static int test_facefix_tint_refine_cb(const uint8_t *in_rgb,
                                       uint32_t rw,
                                       uint32_t rh,
                                       float denoise_strength,
                                       uint8_t *out_rgb,
                                       void *user) {
    uint32_t *calls = (uint32_t *)user;
    if (calls) (*calls)++;
    const size_t n = (size_t)rw * (size_t)rh * 3u;
    const int delta = (int)(denoise_strength * 40.0f);
    for (size_t i = 0u; i < n; i++) {
        int v = (int)in_rgb[i] + ((i % 3u == 0u) ? delta : -delta / 2);
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        out_rgb[i] = (uint8_t)v;
    }
    return Q4_IMG_OK;
}

static void test_track_8c_inpaint_snapback_facefix(void) {
    printf("[test] Track 4.2-8C: Zero-Mask Snapback (PSNR=inf), Diff-Diffusion & --facefix...\n");

    const uint32_t W = 128u, H = 128u;
    const size_t   N = (size_t)W * (size_t)H;
    uint8_t *canvas   = (uint8_t *)malloc(N * 3u);
    uint8_t *gen      = (uint8_t *)malloc(N * 3u);
    uint8_t *out_rgb  = (uint8_t *)malloc(N * 3u);
    uint8_t *mask_u8  = (uint8_t *)calloc(N, 1u);
    float   *soft_in  = (float   *)malloc(N * sizeof(float));
    float   *soft_sym = (float   *)malloc(N * sizeof(float));
    CHECK(canvas && gen && out_rgb && mask_u8 && soft_in && soft_sym, "8C: alloc test images");

    /* Fill rich textured canvas + starkly different generated image + central mask */
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            const size_t p = (size_t)y * W + x;
            canvas[p * 3u + 0u] = (uint8_t)((x * 3u + y) & 255u);
            canvas[p * 3u + 1u] = (uint8_t)((y * 5u + 37u) & 255u);
            canvas[p * 3u + 2u] = (uint8_t)(((x ^ y) * 7u) & 255u);
            gen[p * 3u + 0u]    = (uint8_t)(255u - canvas[p * 3u + 0u]);
            gen[p * 3u + 1u]    = (uint8_t)(255u - canvas[p * 3u + 1u]);
            gen[p * 3u + 2u]    = (uint8_t)(255u - canvas[p * 3u + 2u]);
            if (x >= 32u && x < 96u && y >= 32u && y < 96u) {
                mask_u8[p] = 255u;
            }
        }
    }

    /* 1. Hard-mask Snapback: PSNR = +inf outside mask, exact gen inside mask */
    q4_img_snapback_metrics_t m_hard;
    CHECK(q4_img_snapback_apply_rgb(canvas, gen, mask_u8, NULL, W, H, true, out_rgb, &m_hard) == Q4_IMG_OK,
          "8C: hard-mask Snapback apply succeeds");
    CHECK(m_hard.bg_pixels == N - 64u * 64u &&
          m_hard.bg_exact_pixels == m_hard.bg_pixels &&
          m_hard.bg_max_abs_diff == 0u &&
          m_hard.bg_mse == 0.0 &&
          isinf(m_hard.bg_psnr_db) && m_hard.bg_psnr_db > 0.0 &&
          m_hard.fg_mean_abs_diff > 20.0,
          "8C: hard-mask Snapback achieves bit-exact background lock (PSNR = +inf)");

    /* 2. Inward-locked feathered soft mask (radius = 10 px): STILL PSNR = +inf outside raw mask! */
    CHECK(q4_img_inpaint_build_soft_mask(mask_u8, W, H, 10u,
                                         Q4_IMG_FEATHER_INWARD_LOCK, soft_in) == Q4_IMG_OK,
          "8C: build inward-lock feathered soft mask (r=10)");
    bool zero_outside = true;
    for (size_t p = 0u; p < N; p++) {
        if (mask_u8[p] == 0u && soft_in[p] != 0.0f) zero_outside = false;
    }
    const float a_edge   = soft_in[(size_t)33u * W + 64u]; /* 1 px inside mask */
    const float a_mid    = soft_in[(size_t)37u * W + 64u]; /* 5 px inside mask */
    const float a_center = soft_in[(size_t)64u * W + 64u]; /* 32 px inside mask */
    CHECK(zero_outside && a_edge > 0.0f && a_edge < a_mid && a_mid < a_center && fabsf(a_center - 1.0f) < 1e-6f,
          "8C: inward feather is strictly 0 outside mask and monotonically ramps 0->1 inside");

    q4_img_snapback_metrics_t m_inward;
    CHECK(q4_img_snapback_apply_rgb(canvas, gen, mask_u8, soft_in, W, H, true, out_rgb, &m_inward) == Q4_IMG_OK,
          "8C: inward-feathered Snapback apply succeeds");
    CHECK(m_inward.bg_exact_pixels == m_inward.bg_pixels &&
          m_inward.bg_max_abs_diff == 0u &&
          isinf(m_inward.bg_psnr_db) && m_inward.bg_psnr_db > 0.0,
          "8C: inward-feathered Snapback preserves PSNR = +inf on 100% of raw_mask==0 pixels");

    /* 2b. Full RFC 2083 PNG round-trip Snapback verification (canvas/mask/out PNGs) */
    {
        char tmp_dir[256];
        v42_get_tmp_dir(tmp_dir, sizeof(tmp_dir));
        char p_can[512], p_out[512];
        snprintf(p_can, sizeof(p_can), "%s/q4img_v42_can_%ld.png", tmp_dir, (long)getpid());
        snprintf(p_out, sizeof(p_out), "%s/q4img_v42_out_%ld.png", tmp_dir, (long)getpid());
        CHECK(q4_img_write_png_rgb(p_can, canvas, W, H, "v42-canvas") == Q4_IMG_OK &&
              q4_img_write_png_rgb(p_out, out_rgb, W, H, "v42-snapback") == Q4_IMG_OK,
              "8C: write canvas & Snapback output PNGs");
        uint8_t *rt_can = NULL, *rt_out = NULL;
        uint32_t w1 = 0u, h1 = 0u, w2 = 0u, h2 = 0u;
        CHECK(q4_img_read_png_rgb(p_can, &rt_can, &w1, &h1) == Q4_IMG_OK &&
              q4_img_read_png_rgb(p_out, &rt_out, &w2, &h2) == Q4_IMG_OK &&
              w1 == W && h1 == H && w2 == W && h2 == H,
              "8C: read back canvas & Snapback PNGs");
        q4_img_snapback_metrics_t m_rt;
        CHECK(rt_can && rt_out &&
              q4_img_snapback_verify_rgb(rt_can, rt_out, mask_u8, W, H, &m_rt) == Q4_IMG_OK &&
              m_rt.bg_max_abs_diff == 0u && isinf(m_rt.bg_psnr_db) && m_rt.bg_psnr_db > 0.0,
              "8C: full PNG round-trip preserves PSNR = +inf outside mask");
        free(rt_can);
        free(rt_out);
        (void)unlink(p_can);
        (void)unlink(p_out);
    }

    /* 3. Symmetric feathering smooths across edge while keeping far background locked */
    CHECK(q4_img_inpaint_build_soft_mask(mask_u8, W, H, 8u,
                                         Q4_IMG_FEATHER_SYMMETRIC, soft_sym) == Q4_IMG_OK,
          "8C: symmetric feather soft mask builds cleanly");
    CHECK(soft_sym[0] == 0.0f && soft_sym[(size_t)31u * W + 64u] > 0.0f &&
          soft_sym[(size_t)64u * W + 64u] > 0.99f,
          "8C: symmetric feather smoothly bleeds edge while far background stays 0.0");

    /* 4. RGBA transparent brush mask conversion + invert */
    {
        uint8_t brush_rgba[16] = {
            0, 0, 0, 0,         /* transparent bg -> 0 */
            255, 255, 255, 255, /* opaque white -> 255 */
            255, 255, 255, 128, /* half-alpha white -> ~128 */
            200, 200, 200, 255  /* opaque gray -> 200 */
        };
        uint8_t m4[4], m4_inv[4];
        CHECK(q4_img_inpaint_rgba_to_mask_u8(brush_rgba, 4u, 2u, 2u, false, m4) == Q4_IMG_OK &&
              m4[0] == 0u && m4[1] == 255u && (m4[2] >= 127u && m4[2] <= 129u) && m4[3] == 200u,
              "8C: RGBA brush mask conversion preserves opaque & alpha masks");
        CHECK(q4_img_inpaint_rgba_to_mask_u8(brush_rgba, 4u, 2u, 2u, true, m4_inv) == Q4_IMG_OK &&
              m4_inv[0] == 255u && m4_inv[1] == 0u,
              "8C: invert_mask flips 0 <-> 255 cleanly");
    }

    /* 5. FlowMatch partial-denoise schedule (unshifted linear step space) + Differential Diffusion */
    {
        /* 5a. Regression lock for #3495: 4-step FLUX.2-klein-4B exp(mu)-shifted schedules
         * at BOTH 512x512 (seq=1024) and 1024x1024 (seq=4096) MUST NOT collapse denoise=0.85
         * to 1 step! */
        const uint32_t seq_lens[2] = { 1024u, 4096u };
        for (uint32_t si = 0u; si < 2u; si++) {
            q4_img_sched_cfg_t f4_cfg;
            q4_img_sched_cfg_for_arch(Q4_IMG_ARCH_FLUX2_KLEIN_4B, 4u, seq_lens[si], 0.5f, 1.0f, &f4_cfg);
            q4_img_sched_state_t f4_sched;
            CHECK(q4_img_sched_init(&f4_sched, &f4_cfg) == Q4_IMG_OK && f4_sched.active_steps == 4u,
                  "8C: init 4-step FLUX.2 exp(mu)-shifted scheduler");

            q4_img_inpaint_sched_plan_t p100, p85, p75, p50, p25, p10;
            CHECK(q4_img_inpaint_plan_denoise_schedule(&f4_sched, 1.00f, &p100) == Q4_IMG_OK &&
                  p100.start_step == 0u && p100.active_steps == 4u &&
                  fabsf(p100.sigma_start - f4_sched.sigmas[0]) < 1e-6f &&
                  p100.sigmas_eff[4] == 0.0f,
                  "8C: FLUX.2 4-step denoise=1.00 runs 4/4 steps");
            CHECK(q4_img_inpaint_plan_denoise_schedule(&f4_sched, 0.85f, &p85) == Q4_IMG_OK &&
                  p85.start_step == 1u && p85.active_steps == 3u &&
                  fabsf(p85.sigma_start - f4_sched.sigmas[1]) < 1e-6f &&
                  p85.sigmas_eff[3] == 0.0f,
                  "8C: #3495 regression — FLUX.2 4-step denoise=0.85 runs 3 real steps (start=1), not 1!");
            CHECK(q4_img_inpaint_plan_denoise_schedule(&f4_sched, 0.75f, &p75) == Q4_IMG_OK &&
                  p75.start_step == 1u && p75.active_steps == 3u &&
                  fabsf(p75.sigma_start - f4_sched.sigmas[1]) < 1e-6f,
                  "8C: FLUX.2 4-step denoise=0.75 runs 3 steps (start=1)");
            CHECK(q4_img_inpaint_plan_denoise_schedule(&f4_sched, 0.50f, &p50) == Q4_IMG_OK &&
                  p50.start_step == 2u && p50.active_steps == 2u &&
                  fabsf(p50.sigma_start - f4_sched.sigmas[2]) < 1e-6f,
                  "8C: FLUX.2 4-step denoise=0.50 runs 2 steps (start=2)");
            CHECK(q4_img_inpaint_plan_denoise_schedule(&f4_sched, 0.25f, &p25) == Q4_IMG_OK &&
                  p25.start_step == 3u && p25.active_steps == 1u &&
                  fabsf(p25.sigma_start - f4_sched.sigmas[3]) < 1e-6f,
                  "8C: FLUX.2 4-step denoise=0.25 runs 1 step (start=3)");
            CHECK(q4_img_inpaint_plan_denoise_schedule(&f4_sched, 0.10f, &p10) == Q4_IMG_OK &&
                  p10.start_step == 3u && p10.active_steps == 1u &&
                  fabsf(p10.sigma_start - f4_sched.sigmas[3]) < 1e-6f,
                  "8C: FLUX.2 4-step tiny denoise=0.10 clamps to 1 on-manifold tail step");
        }

        /* 5b. 8-step linear step-space schedule checks */
        q4_img_sched_cfg_t scfg;
        q4_img_sched_cfg_for_arch(Q4_IMG_ARCH_FLUX2_KLEIN_4B, 8u, 1024u, 0.5f, 1.0f, &scfg);
        q4_img_sched_state_t sched;
        CHECK(q4_img_sched_init(&sched, &scfg) == Q4_IMG_OK, "8C: init 8-step FLUX.2 scheduler");

        q4_img_inpaint_sched_plan_t p_full, p_half, p_tiny;
        CHECK(q4_img_inpaint_plan_denoise_schedule(&sched, 1.0f, &p_full) == Q4_IMG_OK &&
              p_full.start_step == 0u && p_full.active_steps == 8u,
              "8C: denoise=1.0 uses full 8-step schedule");
        CHECK(q4_img_inpaint_plan_denoise_schedule(&sched, 0.55f, &p_half) == Q4_IMG_OK &&
              p_half.start_step == 4u && p_half.active_steps == 4u &&
              fabsf(p_half.sigma_start - sched.sigmas[4]) < 1e-6f &&
              p_half.sigmas_eff[p_half.active_steps] == 0.0f,
              "8C: 8-step denoise=0.55 runs 4 linear steps starting at on-manifold sigmas[4]");
        CHECK(q4_img_inpaint_plan_denoise_schedule(&sched, 0.05f, &p_tiny) == Q4_IMG_OK &&
              p_tiny.start_step == 7u && p_tiny.active_steps == 1u &&
              fabsf(p_tiny.sigma_start - sched.sigmas[7]) < 1e-6f,
              "8C: 8-step tiny denoise=0.05 clamps to 1 on-manifold tail step");

        /* Differential Diffusion: 3 latent patches with M = {0.0, 0.45, 1.0} */
        const uint32_t C = 4u, hL = 1u, wL = 3u;
        float z_clean[12], z_noise[12], z_step[12];
        const float lmask[3] = { 0.0f, 0.45f, 1.0f };
        for (uint32_t i = 0u; i < 12u; i++) {
            z_clean[i] = 1.0f + (float)i * 0.1f;
            z_noise[i] = -2.0f + (float)i * 0.05f;
        }

        /* High-noise step sigma_cur=0.80 -> sigma_next=0.50:
         * Patch 0 (M=0.0) locked, Patch 1 (M=0.45 < 0.80) locked, Patch 2 (M=1.0 >= 0.80) free! */
        for (uint32_t i = 0u; i < 12u; i++) z_step[i] = 99.0f;
        CHECK(q4_img_inpaint_latent_step_lock(z_step, z_clean, z_noise, lmask,
                                              C, hL, wL, 0.80f, 0.50f, true, 0.0f) == Q4_IMG_OK,
              "8C: Diff-Diffusion high-noise step succeeds");
        bool dd_hi_ok = true;
        for (uint32_t c = 0u; c < C; c++) {
            const float exp0 = 0.50f * z_clean[c * 3u + 0u] + 0.50f * z_noise[c * 3u + 0u];
            const float exp1 = 0.50f * z_clean[c * 3u + 1u] + 0.50f * z_noise[c * 3u + 1u];
            if (fabsf(z_step[c * 3u + 0u] - exp0) > 1e-6f ||
                fabsf(z_step[c * 3u + 1u] - exp1) > 1e-6f ||
                fabsf(z_step[c * 3u + 2u] - 99.0f) > 1e-6f) {
                dd_hi_ok = false;
            }
        }
        CHECK(dd_hi_ok, "8C: Diff-Diffusion locks M=0.0 and M=0.45 at sigma=0.80 while freeing M=1.0");

        /* Low-noise final step sigma_cur=0.35 -> sigma_next=0.0:
         * Patch 0 (M=0.0) stays bit-exact z_clean; Patch 1 (M=0.45 >= 0.35) & Patch 2 (M=1.0) free! */
        for (uint32_t i = 0u; i < 12u; i++) z_step[i] = 77.0f;
        CHECK(q4_img_inpaint_latent_step_lock(z_step, z_clean, z_noise, lmask,
                                              C, hL, wL, 0.35f, 0.0f, true, 0.0f) == Q4_IMG_OK,
              "8C: Diff-Diffusion final step succeeds");
        bool dd_lo_ok = true;
        for (uint32_t c = 0u; c < C; c++) {
            if (z_step[c * 3u + 0u] != z_clean[c * 3u + 0u] ||
                fabsf(z_step[c * 3u + 1u] - 77.0f) > 1e-6f ||
                fabsf(z_step[c * 3u + 2u] - 77.0f) > 1e-6f) {
                dd_lo_ok = false;
            }
        }
        CHECK(dd_lo_ok, "8C: Diff-Diffusion keeps M=0.0 bit-exact z_clean while activating M=0.45 at sigma=0.35");

        /* Mask downsample to latent grid */
        float lat_m[8 * 8];
        CHECK(q4_img_inpaint_downsample_mask_to_latent(soft_in, W, H, 16u, false, lat_m) == Q4_IMG_OK &&
              lat_m[0] == 0.0f && lat_m[4u * 8u + 4u] > 0.99f,
              "8C: downsample soft mask to 16x16 FLUX.2 latent patch grid");
    }

    /* 6. Localized --facefix skin detection, crop planning & PSNR=+inf Snapback compositing */
    {
        const uint32_t FW = 256u, FH = 256u;
        uint8_t *portrait = (uint8_t *)malloc((size_t)FW * FH * 3u);
        uint8_t *non_port = (uint8_t *)malloc((size_t)FW * FH * 3u);
        CHECK(portrait && non_port, "8C: alloc facefix test canvases");
        for (uint32_t y = 0u; y < FH; y++) {
            for (uint32_t x = 0u; x < FW; x++) {
                const size_t o = ((size_t)y * FW + x) * 3u;
                /* Cool blue-teal background (strictly non-skin in YCbCr!) */
                non_port[o + 0u] = (uint8_t)(20u + (x & 31u));
                non_port[o + 1u] = (uint8_t)(90u + (y & 31u));
                non_port[o + 2u] = (uint8_t)(180u + ((x ^ y) & 31u));
                portrait[o + 0u] = non_port[o + 0u];
                portrait[o + 1u] = non_port[o + 1u];
                portrait[o + 2u] = non_port[o + 2u];
                /* Two warm skin-tone face ellipses: (72,96) r=26x32 & (184,112) r=22x26 */
                const float d1 = ((float)x - 72.0f) * ((float)x - 72.0f) / (26.0f * 26.0f) +
                                 ((float)y - 96.0f) * ((float)y - 96.0f) / (32.0f * 32.0f);
                const float d2 = ((float)x - 184.0f) * ((float)x - 184.0f) / (22.0f * 22.0f) +
                                 ((float)y - 112.0f) * ((float)y - 112.0f) / (26.0f * 26.0f);
                if (d1 <= 1.0f || d2 <= 1.0f) {
                    portrait[o + 0u] = 216u;
                    portrait[o + 1u] = 168u;
                    portrait[o + 2u] = 140u;
                }
            }
        }

        q4_img_face_bbox_t det[8];
        uint32_t n_det = 0u;
        CHECK(q4_img_facefix_detect_candidates(non_port, FW, FH, 24u, det, 8u, &n_det) == Q4_IMG_OK &&
              n_det == 0u,
              "8C: --facefix detector emits 0 false positives on non-portrait background");
        CHECK(q4_img_facefix_detect_candidates(portrait, FW, FH, 24u, det, 8u, &n_det) == Q4_IMG_OK &&
              n_det == 2u,
              "8C: --facefix detector locates both portrait faces cleanly");

        q4_img_facefix_cfg_t fcfg;
        q4_img_facefix_cfg_default(&fcfg);
        fcfg.refine_size = 128u;
        fcfg.min_face_px = 24u;
        uint32_t cb_calls = 0u;
        q4_img_facefix_stats_t fst;
        CHECK(q4_img_facefix_run_rgb(portrait, FW, FH, NULL, 0u, &fcfg,
                                     test_facefix_tint_refine_cb, &cb_calls, &fst) == Q4_IMG_OK,
              "8C: --facefix localized refine run succeeds");
        CHECK(cb_calls == 2u && fst.faces_refined == 2u &&
              fst.bg_pixels_locked > (uint64_t)(FW * FH / 3u) &&
              fst.bg_max_abs_diff == 0u && isinf(fst.bg_psnr_db) && fst.bg_psnr_db > 0.0,
              "8C: --facefix refines both faces while locking untouched background at PSNR = +inf");
        /* Confirm face center actually changed while far corner (0,0) stayed bit-exact */
        const size_t c_off = ((size_t)96u * FW + 72u) * 3u;
        CHECK(portrait[c_off + 0u] > 220u &&
              portrait[0] == non_port[0] && portrait[1] == non_port[1] && portrait[2] == non_port[2],
              "8C: --facefix updated face core and preserved far background verbatim");

        free(portrait);
        free(non_port);
    }

    free(canvas); free(gen); free(out_rgb); free(mask_u8); free(soft_in); free(soft_sym);
}

/* =========================================================================
 * 3. Track 4.2-8F Tests: Warm TE KV Prefix Cache + blend_per_batch VAE Decode
 * ========================================================================= */

typedef struct mini_te_weights {
    uint32_t n_layers, H, M, n_heads, n_kv_heads, head_dim;
    float   *embed_tbl; /* [64, H] */
    float   *in_norm[3], *q_proj[3], *k_proj[3], *v_proj[3], *o_proj[3];
    float   *q_norm[3], *k_norm[3], *post_norm[3];
    float   *gate_proj[3], *up_proj[3], *down_proj[3];
} mini_te_weights_t;

static void fill_rand_f32(float *p, size_t n, float scale) {
    for (size_t i = 0u; i < n; i++) p[i] = rng_f32(-scale, scale);
}

static bool mini_te_init(mini_te_weights_t *w) {
    memset(w, 0, sizeof(*w));
    w->n_layers   = 3u;
    w->H          = 32u;
    w->M          = 64u;
    w->n_heads    = 4u;
    w->n_kv_heads = 2u;
    w->head_dim   = 8u;
    const uint32_t qd = w->n_heads * w->head_dim;
    const uint32_t kd = w->n_kv_heads * w->head_dim;

    w->embed_tbl = (float *)malloc(64u * w->H * sizeof(float));
    if (!w->embed_tbl) return false;
    fill_rand_f32(w->embed_tbl, 64u * w->H, 0.5f);

    for (uint32_t l = 0u; l < w->n_layers; l++) {
        w->in_norm[l]   = (float *)malloc(w->H * sizeof(float));
        w->q_proj[l]    = (float *)malloc((size_t)qd * w->H * sizeof(float));
        w->k_proj[l]    = (float *)malloc((size_t)kd * w->H * sizeof(float));
        w->v_proj[l]    = (float *)malloc((size_t)kd * w->H * sizeof(float));
        w->o_proj[l]    = (float *)malloc((size_t)w->H * qd * sizeof(float));
        w->q_norm[l]    = (float *)malloc(w->head_dim * sizeof(float));
        w->k_norm[l]    = (float *)malloc(w->head_dim * sizeof(float));
        w->post_norm[l] = (float *)malloc(w->H * sizeof(float));
        w->gate_proj[l] = (float *)malloc((size_t)w->M * w->H * sizeof(float));
        w->up_proj[l]   = (float *)malloc((size_t)w->M * w->H * sizeof(float));
        w->down_proj[l] = (float *)malloc((size_t)w->H * w->M * sizeof(float));
        if (!w->in_norm[l] || !w->q_proj[l] || !w->k_proj[l] || !w->v_proj[l] ||
            !w->o_proj[l] || !w->q_norm[l] || !w->k_norm[l] || !w->post_norm[l] ||
            !w->gate_proj[l] || !w->up_proj[l] || !w->down_proj[l]) {
            return false;
        }
        for (uint32_t i = 0u; i < w->H; i++) { w->in_norm[l][i] = 1.0f; w->post_norm[l][i] = 1.0f; }
        for (uint32_t i = 0u; i < w->head_dim; i++) { w->q_norm[l][i] = 1.0f; w->k_norm[l][i] = 1.0f; }
        fill_rand_f32(w->q_proj[l],    (size_t)qd * w->H, 0.25f);
        fill_rand_f32(w->k_proj[l],    (size_t)kd * w->H, 0.25f);
        fill_rand_f32(w->v_proj[l],    (size_t)kd * w->H, 0.25f);
        fill_rand_f32(w->o_proj[l],    (size_t)w->H * qd, 0.25f);
        fill_rand_f32(w->gate_proj[l], (size_t)w->M * w->H, 0.20f);
        fill_rand_f32(w->up_proj[l],   (size_t)w->M * w->H, 0.20f);
        fill_rand_f32(w->down_proj[l], (size_t)w->H * w->M, 0.20f);
    }
    return true;
}

static void mini_te_free(mini_te_weights_t *w) {
    free(w->embed_tbl);
    for (uint32_t l = 0u; l < w->n_layers; l++) {
        free(w->in_norm[l]); free(w->q_proj[l]); free(w->k_proj[l]); free(w->v_proj[l]);
        free(w->o_proj[l]); free(w->q_norm[l]); free(w->k_norm[l]); free(w->post_norm[l]);
        free(w->gate_proj[l]); free(w->up_proj[l]); free(w->down_proj[l]);
    }
}

static int mini_te_run(const mini_te_weights_t *w,
                       const int32_t *toks,
                       uint32_t n_tok,
                       uint32_t n_valid,
                       q4_img_te_prefix_cache_t *cache_opt,
                       float *out_concat_3h,
                       float *out_k[3],
                       float *out_v[3],
                       uint32_t *out_prefix_reused) {
    const uint32_t H = w->H, kd = w->n_kv_heads * w->head_dim;
    if (out_prefix_reused) *out_prefix_reused = 0u;

    q4_img_te_prefix_match_t match;
    memset(&match, 0, sizeof(match));
    if (cache_opt) {
        int mrc = q4_img_te_prefix_cache_match(cache_opt, toks, n_tok, n_valid, &match);
        if (mrc != Q4_IMG_OK) return mrc;
        if (match.exact_hit) {
            if (out_prefix_reused) *out_prefix_reused = n_tok;
            return q4_img_te_prefix_cache_read_embeds(cache_opt, match.entry_slot, n_tok, out_concat_3h);
        }
    }

    const uint32_t pref = (cache_opt && match.prefix_hit) ? match.matched_prefix_tokens : 0u;
    if (out_prefix_reused) *out_prefix_reused = pref;

    if (pref > 0u) {
        int erc = q4_img_te_prefix_cache_read_embeds(cache_opt, match.entry_slot, pref, out_concat_3h);
        if (erc != Q4_IMG_OK) return erc;
    }

    const uint32_t n_suf = n_tok - pref;
    float *x_suf = (float *)malloc((size_t)n_suf * H * sizeof(float));
    float *kp    = (pref > 0u) ? (float *)malloc((size_t)pref * kd * sizeof(float)) : NULL;
    float *vp    = (pref > 0u) ? (float *)malloc((size_t)pref * kd * sizeof(float)) : NULL;
    if (!x_suf || (pref > 0u && (!kp || !vp))) {
        free(x_suf); free(kp); free(vp);
        return Q4_IMG_ERR_OOM;
    }

    for (uint32_t i = 0u; i < n_suf; i++) {
        const uint32_t tid = (uint32_t)(toks[pref + i] & 63);
        memcpy(x_suf + (size_t)i * H, w->embed_tbl + (size_t)tid * H, (size_t)H * sizeof(float));
    }

    int rc = Q4_IMG_OK;
    for (uint32_t l = 0u; l < w->n_layers && rc == Q4_IMG_OK; l++) {
        if (pref > 0u) {
            rc = q4_img_te_prefix_cache_read_layer_kv(cache_opt, match.entry_slot, l, pref, kp, vp);
            if (rc != Q4_IMG_OK) break;
        }
        q4_img_te_causal_layer_f32_t ly;
        ly.hidden_size = w->H;
        ly.mlp_dim     = w->M;
        ly.n_heads     = w->n_heads;
        ly.n_kv_heads  = w->n_kv_heads;
        ly.head_dim    = w->head_dim;
        ly.norm_eps    = 1e-6f;
        ly.rope_theta  = 1000000.0f;
        ly.in_norm     = w->in_norm[l];
        ly.q_proj      = w->q_proj[l];
        ly.k_proj      = w->k_proj[l];
        ly.v_proj      = w->v_proj[l];
        ly.o_proj      = w->o_proj[l];
        ly.q_norm      = w->q_norm[l];
        ly.k_norm      = w->k_norm[l];
        ly.post_norm   = w->post_norm[l];
        ly.gate_proj   = w->gate_proj[l];
        ly.up_proj     = w->up_proj[l];
        ly.down_proj   = w->down_proj[l];

        rc = q4_img_te_prefix_eval_layer_f32(&ly, n_tok, n_valid, pref, kp, vp, x_suf,
                                             out_k ? out_k[l] : NULL,
                                             out_v ? out_v[l] : NULL);
        if (rc != Q4_IMG_OK) break;

        /* Tap every layer into [n_tok, 3 * H] matching Qwen3-4B 3-tap concat! */
        for (uint32_t i = 0u; i < n_suf; i++) {
            float *dst = out_concat_3h + (size_t)(pref + i) * (3u * H) + (size_t)l * H;
            memcpy(dst, x_suf + (size_t)i * H, (size_t)H * sizeof(float));
        }
    }

    free(x_suf);
    free(kp);
    free(vp);
    return rc;
}

static void test_track_8f_te_prefix_cache(void) {
    printf("[test] Track 4.2-8F (Part A): Warm Causal TE KV Prefix Cache (0-ULP FP32 & FP16)...\n");

    mini_te_weights_t w;
    CHECK(mini_te_init(&w), "8F-TE: init 3-layer causal GQA mini-TE");

    const uint32_t n_tok = 28u;
    const uint32_t kd    = w.n_kv_heads * w.head_dim;
    const size_t   emb_n = (size_t)n_tok * (3u * w.H);

    /* Prompt A (n_valid=18) and Prompt B (n_valid=22) share first 12 tokens! */
    int32_t tok_a[28], tok_b[28];
    for (uint32_t i = 0u; i < 28u; i++) {
        tok_a[i] = (i < 18u) ? (int32_t)(i + 3u) : 63;
        tok_b[i] = (i < 12u) ? tok_a[i] : ((i < 22u) ? (int32_t)(i + 25u) : 63);
    }

    float *emb_a      = (float *)calloc(emb_n, sizeof(float));
    float *emb_b_cold = (float *)calloc(emb_n, sizeof(float));
    float *emb_b_warm = (float *)calloc(emb_n, sizeof(float));
    float *emb_b_f16  = (float *)calloc(emb_n, sizeof(float));
    float *emb_a_hit  = (float *)calloc(emb_n, sizeof(float));
    float *ka[3] = {NULL, NULL, NULL}, *va[3] = {NULL, NULL, NULL};
    for (uint32_t l = 0u; l < 3u; l++) {
        ka[l] = (float *)malloc((size_t)n_tok * kd * sizeof(float));
        va[l] = (float *)malloc((size_t)n_tok * kd * sizeof(float));
    }

    CHECK(mini_te_run(&w, tok_a, n_tok, 18u, NULL, emb_a, ka, va, NULL) == Q4_IMG_OK,
          "8F-TE: cold run Prompt A succeeds");
    CHECK(mini_te_run(&w, tok_b, n_tok, 22u, NULL, emb_b_cold, NULL, NULL, NULL) == Q4_IMG_OK,
          "8F-TE: cold run Prompt B succeeds");

    q4_img_te_model_sig_t sig;
    memset(&sig, 0, sizeof(sig));
    sig.arch_id       = Q4_IMG_ARCH_QWEN3_4B_TE;
    sig.n_layers      = 3u;
    sig.n_kv_heads    = w.n_kv_heads;
    sig.head_dim      = w.head_dim;
    sig.embed_out_dim = 3u * w.H;
    memset(sig.te_sha256, 0x5A, 32u);

    /* 1. FP32 KV Prefix Cache -> 0-ULP bit-exact parity! */
    q4_img_te_prefix_cache_cfg_t ccfg;
    q4_img_te_prefix_cache_cfg_default(&ccfg);
    ccfg.kv_dtype = Q4_IMG_TE_KV_F32;
    q4_img_te_prefix_cache_t *pc = q4_img_te_prefix_cache_create(&ccfg, &sig);
    CHECK(pc != NULL, "8F-TE: create FP32 prefix cache");

    const float *ck[3] = { ka[0], ka[1], ka[2] };
    const float *cv[3] = { va[0], va[1], va[2] };
    CHECK(q4_img_te_prefix_cache_store(pc, tok_a, n_tok, 18u, ck, cv, emb_a, 18u) == Q4_IMG_OK,
          "8F-TE: store Prompt A KV + embeddings into FP32 cache");

    uint32_t reused = 0u;
    CHECK(mini_te_run(&w, tok_b, n_tok, 22u, pc, emb_b_warm, NULL, NULL, &reused) == Q4_IMG_OK,
          "8F-TE: warm prefix-cached run Prompt B succeeds");
    CHECK(reused == 12u, "8F-TE: matched exact 12-token shared prefix (reused==12)");
    CHECK(memcmp(emb_b_cold, emb_b_warm, emb_n * sizeof(float)) == 0,
          "8F-TE: warm FP32 prefix-cached Prompt B is 0-ULP bit-exact vs cold run");

    /* Exact repeat Prompt A hits full cache with 0 compute */
    uint32_t exact_reused = 0u;
    CHECK(mini_te_run(&w, tok_a, n_tok, 18u, pc, emb_a_hit, NULL, NULL, &exact_reused) == Q4_IMG_OK &&
          exact_reused == n_tok &&
          memcmp(emb_a, emb_a_hit, emb_n * sizeof(float)) == 0,
          "8F-TE: exact prompt hit returns bit-exact cached embeddings");

    q4_img_te_prefix_cache_stats_t pstats;
    q4_img_te_prefix_cache_get_stats(pc, &pstats);
    CHECK(pstats.prefix_hits == 1ULL && pstats.exact_hits == 1ULL &&
          pstats.used_bytes <= pstats.max_bytes && pstats.live_entries == 1u,
          "8F-TE: prefix cache telemetry & RAM accounting accurate");

    /* SHA-256 signature change auto-invalidates cache */
    q4_img_te_model_sig_t sig2 = sig;
    sig2.te_sha256[0] ^= 0xFFu;
    CHECK(q4_img_te_prefix_cache_reset_model(pc, &sig2) == Q4_IMG_OK,
          "8F-TE: reset_model on new SHA-256 succeeds");
    q4_img_te_prefix_cache_get_stats(pc, &pstats);
    CHECK(pstats.live_entries == 0u && pstats.used_bytes == 0u,
          "8F-TE: SHA-256 model signature change auto-clears stale KV entries");
    q4_img_te_prefix_cache_destroy(pc);

    /* 2. FP16 compact KV Prefix Cache -> -50% KV RAM + cosine > 0.9999 */
    ccfg.kv_dtype    = Q4_IMG_TE_KV_F16;
    ccfg.max_entries = 2u;
    q4_img_te_prefix_cache_t *pc16 = q4_img_te_prefix_cache_create(&ccfg, &sig);
    CHECK(pc16 != NULL &&
          q4_img_te_prefix_cache_store(pc16, tok_a, n_tok, 18u, ck, cv, emb_a, 18u) == Q4_IMG_OK,
          "8F-TE: store Prompt A in compact FP16 KV prefix cache");
    uint32_t reused16 = 0u;
    CHECK(mini_te_run(&w, tok_b, n_tok, 22u, pc16, emb_b_f16, NULL, NULL, &reused16) == Q4_IMG_OK &&
          reused16 == 12u,
          "8F-TE: warm FP16 prefix-cached Prompt B succeeds");
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0u; i < emb_n; i++) {
        dot += (double)emb_b_cold[i] * (double)emb_b_f16[i];
        n0  += (double)emb_b_cold[i] * (double)emb_b_cold[i];
        n1  += (double)emb_b_f16[i]  * (double)emb_b_f16[i];
    }
    const double cos_sim = dot / (sqrt(n0 * n1) + 1e-12);
    CHECK(cos_sim > 0.9999, "8F-TE: FP16 KV prefix cache maintains cosine similarity > 0.9999");

    /* LRU eviction check when storing 3 distinct entries into max_entries=2 */
    int32_t tok_c[28], tok_d[28];
    for (uint32_t i = 0u; i < 28u; i++) {
        tok_c[i] = (int32_t)((i + 40u) & 63u);
        tok_d[i] = (int32_t)((i + 51u) & 63u);
    }
    CHECK(q4_img_te_prefix_cache_store(pc16, tok_c, n_tok, 16u, ck, cv, emb_a, 16u) == Q4_IMG_OK &&
          q4_img_te_prefix_cache_store(pc16, tok_d, n_tok, 16u, ck, cv, emb_a, 16u) == Q4_IMG_OK,
          "8F-TE: LRU eviction inserts 3rd entry into max_entries=2 cache cleanly");
    q4_img_te_prefix_cache_get_stats(pc16, &pstats);
    CHECK(pstats.live_entries == 2u && pstats.evictions >= 1ULL,
          "8F-TE: LRU eviction caps live entries at max_entries=2");
    q4_img_te_prefix_cache_destroy(pc16);

    for (uint32_t l = 0u; l < 3u; l++) { free(ka[l]); free(va[l]); }
    free(emb_a); free(emb_b_cold); free(emb_b_warm); free(emb_b_f16); free(emb_a_hit);
    mini_te_free(&w);
}

/* Deterministic nonlinear spatial tile decoder callback used to verify
 * 0-seam & <=1e-6 parity between q4_img_vae_decode_tiled and blend_per_batch! */
static int synth_vae_tile_bpb_cb(const float *tile_lat,
                                 uint32_t c_lat,
                                 uint32_t lh,
                                 uint32_t lw,
                                 float *tile_out,
                                 uint32_t c_out,
                                 uint32_t oh,
                                 uint32_t ow,
                                 void *user) {
    (void)user;
    const uint32_t sf = oh / lh;
    const size_t lsp = (size_t)lh * (size_t)lw;
    const size_t osp = (size_t)oh * (size_t)ow;
    for (uint32_t oy = 0u; oy < oh; oy++) {
        const uint32_t ly = oy / sf;
        const float    fy = (float)(oy % sf) / (float)sf;
        for (uint32_t ox = 0u; ox < ow; ox++) {
            const uint32_t lx = ox / sf;
            const float    fx = (float)(ox % sf) / (float)sf;
            const size_t   lp = (size_t)ly * lw + lx;
            const size_t   op = (size_t)oy * ow + ox;
            for (uint32_t ch = 0u; ch < c_out; ch++) {
                const float v0 = tile_lat[(size_t)(ch % c_lat) * lsp + lp];
                const float v1 = tile_lat[(size_t)((ch + 3u) % c_lat) * lsp + lp];
                const float yv = tanhf(0.7f * v0 + 0.3f * v1 + 0.05f * (fx - fy));
                tile_out[(size_t)ch * osp + op] = yv;
            }
        }
    }
    return Q4_IMG_OK;
}

static int synth_vae_tile_ref_cb(const float *tile_lat,
                                 uint32_t c_lat,
                                 uint32_t lh,
                                 uint32_t lw,
                                 float *tile_rgb,
                                 uint32_t oh,
                                 uint32_t ow,
                                 void *user) {
    return synth_vae_tile_bpb_cb(tile_lat, c_lat, lh, lw, tile_rgb, 3u, oh, ow, user);
}

static void test_track_8f_blend_per_batch_vae(void) {
    printf("[test] Track 4.2-8F (Part B): blend_per_batch Tiled VAE Decode (-36..-42%% RAM & 0 seams)...\n");

    /* 1. Verify Rule-2 RAM reduction at 768px & 1024px (FLUX.2 small & full VAE) */
    {
        q4_img_vae_bpb_cfg_t cfg768, cfg1024;
        q4_img_vae_bpb_cfg_default(&cfg768, 768u, 768u, 16u);
        q4_img_vae_bpb_cfg_default(&cfg1024, 1024u, 1024u, 16u);
        q4_img_vae_bpb_mem_report_t rep768, rep1024;
        CHECK(q4_img_vae_bpb_estimate_memory(768u, 768u, 128u, 3u, 96u, 192u, &cfg768, &rep768) == Q4_IMG_OK,
              "8F-VAE: 768px memory model succeeds");
        CHECK(q4_img_vae_bpb_estimate_memory(1024u, 1024u, 128u, 3u, 96u, 192u, &cfg1024, &rep1024) == Q4_IMG_OK,
              "8F-VAE: 1024px memory model succeeds");
        printf("    [8F-VAE 768px]  naive=%.1f MiB -> bpb=%.1f MiB (total -%.1f%%, stitch -%.1f%%)\n",
               (double)rep768.total_naive_bytes / (1024.0 * 1024.0),
               (double)rep768.total_bpb_bytes   / (1024.0 * 1024.0),
               rep768.scratch_reduction_pct, rep768.stitch_reduction_pct);
        printf("    [8F-VAE 1024px] naive=%.1f MiB -> bpb=%.1f MiB (total -%.1f%%, stitch -%.1f%%)\n",
               (double)rep1024.total_naive_bytes / (1024.0 * 1024.0),
               (double)rep1024.total_bpb_bytes   / (1024.0 * 1024.0),
               rep1024.scratch_reduction_pct, rep1024.stitch_reduction_pct);
        CHECK(rep768.scratch_reduction_pct  >= 36.0 && rep768.stitch_reduction_pct  >= 36.0,
              "8F-VAE: 768px blend_per_batch achieves >= 36% VAE & stitch scratch RAM reduction");
        CHECK(rep1024.scratch_reduction_pct >= 42.0 && rep1024.stitch_reduction_pct >= 42.0,
              "8F-VAE: 1024px blend_per_batch achieves >= 42% VAE & stitch scratch RAM reduction");
    }

    /* 2. Exact parity vs full-accumulator q4_img_vae_decode_tiled (batch=1 & batch=2, non-square) */
    {
        const uint32_t c_lat = 8u, h_lat = 30u, w_lat = 26u, sf = 8u;
        const uint32_t out_h = h_lat * sf, out_w = w_lat * sf;
        const size_t   lat_n = (size_t)c_lat * h_lat * w_lat;
        const size_t   out_n = (size_t)3u * out_h * out_w;

        float   *lat     = (float   *)malloc(lat_n * sizeof(float));
        float   *ref_rgb = (float   *)malloc(out_n * sizeof(float));
        float   *bpb1    = (float   *)malloc(out_n * sizeof(float));
        float   *bpb2    = (float   *)malloc(out_n * sizeof(float));
        float   *bpb_cos = (float   *)malloc(out_n * sizeof(float));
        uint8_t *bpb_u8  = (uint8_t *)malloc((size_t)out_h * out_w * 3u);
        CHECK(lat && ref_rgb && bpb1 && bpb2 && bpb_cos && bpb_u8, "8F-VAE: alloc parity buffers");
        fill_rand_f32(lat, lat_n, 1.2f);

        q4_img_vae_tile_params_t tp_ref = { 96u, 16u, sf };
        CHECK(q4_img_vae_decode_tiled(lat, c_lat, h_lat, w_lat, &tp_ref,
                                      synth_vae_tile_ref_cb, NULL, ref_rgb) == Q4_IMG_OK,
              "8F-VAE: reference q4_img_vae_decode_tiled succeeds");

        q4_img_vae_bpb_cfg_t cfg1 = { 96u, 16u, sf, 1u, false };
        q4_img_vae_bpb_stats_t st1;
        CHECK(q4_img_vae_decode_blend_per_batch_f32(lat, c_lat, h_lat, w_lat, 3u, &cfg1,
                                                    synth_vae_tile_bpb_cb, NULL, bpb1, &st1) == Q4_IMG_OK,
              "8F-VAE: blend_per_batch (batch=1) FP32 decode succeeds");
        CHECK(st1.row_bands_flushed >= 3u && st1.stitch_savings_pct >= 50.0,
              "8F-VAE: rolling row-strip flushes >= 3 bands with >= 50% stitch RAM savings");

        q4_img_vae_bpb_cfg_t cfg2 = { 96u, 16u, sf, 2u, false };
        q4_img_vae_bpb_stats_t st2;
        CHECK(q4_img_vae_decode_blend_per_batch_f32(lat, c_lat, h_lat, w_lat, 3u, &cfg2,
                                                    synth_vae_tile_bpb_cb, NULL, bpb2, &st2) == Q4_IMG_OK,
              "8F-VAE: blend_per_batch (batch=2) FP32 decode succeeds");

        float max_diff1 = 0.0f, max_diff2 = 0.0f;
        for (size_t i = 0u; i < out_n; i++) {
            float d1 = fabsf(ref_rgb[i] - bpb1[i]);
            float d2 = fabsf(ref_rgb[i] - bpb2[i]);
            if (d1 > max_diff1) max_diff1 = d1;
            if (d2 > max_diff2) max_diff2 = d2;
        }
        CHECK(max_diff1 <= 1e-6f && max_diff2 <= 1e-6f,
              "8F-VAE: blend_per_batch (batch=1 & 2) matches full-accum tiler to <= 1e-6 (0 seams)");

        /* Direct RGB8 streaming path (zero full-frame FP32 output buffer!) */
        CHECK(q4_img_vae_decode_blend_per_batch_rgb_u8(lat, c_lat, h_lat, w_lat, &cfg1,
                                                       synth_vae_tile_bpb_cb, NULL, bpb_u8, NULL) == Q4_IMG_OK,
              "8F-VAE: direct RGB8 streaming blend_per_batch succeeds");
        const size_t sp = (size_t)out_h * (size_t)out_w;
        uint32_t max_u8_diff = 0u;
        for (size_t p = 0u; p < sp; p++) {
            for (uint32_t c = 0u; c < 3u; c++) {
                float s = (ref_rgb[c * sp + p] * 0.5f + 0.5f) * 255.0f;
                uint8_t exp_u8 = (s <= 0.0f) ? 0u : (s >= 255.0f ? 255u : (uint8_t)(s + 0.5f));
                uint8_t got_u8 = bpb_u8[p * 3u + c];
                uint32_t dd = (got_u8 > exp_u8) ? (uint32_t)(got_u8 - exp_u8) : (uint32_t)(exp_u8 - got_u8);
                if (dd > max_u8_diff) max_u8_diff = dd;
            }
        }
        CHECK(max_u8_diff == 0u,
              "8F-VAE: direct RGB8 streaming matches full-frame FP32->RGB8 bit-exact (0-LSB diff)");

        /* Cosine feather mode sanity (finite, bounded, no NaN/Inf) */
        q4_img_vae_bpb_cfg_t cfg_cos = { 96u, 16u, sf, 1u, true };
        CHECK(q4_img_vae_decode_blend_per_batch_f32(lat, c_lat, h_lat, w_lat, 3u, &cfg_cos,
                                                    synth_vae_tile_bpb_cb, NULL, bpb_cos, NULL) == Q4_IMG_OK,
              "8F-VAE: cosine-feathered blend_per_batch succeeds");
        bool all_finite = true;
        for (size_t i = 0u; i < out_n; i++) {
            if (!isfinite(bpb_cos[i])) { all_finite = false; break; }
        }
        CHECK(all_finite, "8F-VAE: cosine-feathered output 100% finite");

        free(lat); free(ref_rgb); free(bpb1); free(bpb2); free(bpb_cos); free(bpb_u8);
    }
}

/* =========================================================================
 * 4. Negative & Adversarial Boundary Hardening Tests (Fail-Closed)
 * ========================================================================= */

static void test_negative_boundaries(void) {
    printf("[test] Negative & Boundary Fail-Closed Guards across all 3 v4.2 modules...\n");

    q4_img_overlap_stream_t *ost = NULL;
    CHECK(q4_img_overlap_stream_create(NULL, &ost) == Q4_IMG_ERR_ARG, "neg: overlap NULL cfg");
    q4_img_overlap_cfg_t ocfg;
    q4_img_overlap_cfg_default(&ocfg);
    ocfg.max_block_bytes = 0u;
    CHECK(q4_img_overlap_stream_create(&ocfg, &ost) == Q4_IMG_ERR_ARG, "neg: overlap 0 max_block_bytes");

    q4_img_snapback_metrics_t sm;
    CHECK(q4_img_snapback_apply_rgb(NULL, NULL, NULL, NULL, 0u, 0u, true, NULL, &sm) == Q4_IMG_ERR_ARG,
          "neg: snapback NULL args");
    uint8_t dummy[16] = {0};
    float   fdummy[4] = {0};
    CHECK(q4_img_inpaint_build_soft_mask(dummy, 0x10000u, 2u, 4u, Q4_IMG_FEATHER_INWARD_LOCK, fdummy) == Q4_IMG_ERR_ARG,
          "neg: soft mask oversize width rejected");
    q4_img_sched_state_t bad_sched;
    memset(&bad_sched, 0, sizeof(bad_sched));
    q4_img_inpaint_sched_plan_t plan;
    CHECK(q4_img_inpaint_plan_denoise_schedule(&bad_sched, 0.0f, &plan) == Q4_IMG_ERR_ARG &&
          q4_img_inpaint_plan_denoise_schedule(&bad_sched, 1.5f, &plan) == Q4_IMG_ERR_ARG &&
          q4_img_inpaint_plan_denoise_schedule(&bad_sched, NAN, &plan) == Q4_IMG_ERR_ARG,
          "neg: invalid denoise strengths rejected fail-closed");

    q4_img_face_bbox_t bad_box = { 500u, 500u, 40u, 40u, 1.0f };
    q4_img_facefix_crop_t crop;
    CHECK(q4_img_facefix_plan_crop(&bad_box, 128u, 128u, NULL, &crop) == Q4_IMG_ERR_ARG,
          "neg: out-of-bounds face bbox rejected");

    q4_img_te_model_sig_t bad_sig;
    memset(&bad_sig, 0, sizeof(bad_sig));
    CHECK(q4_img_te_prefix_cache_create(NULL, &bad_sig) == NULL,
          "neg: prefix cache zero-layer signature rejected");

    q4_img_vae_bpb_cfg_t bad_bpb = { 256u, 32u, 0u, 1u, false };
    CHECK(q4_img_vae_decode_blend_per_batch_f32(fdummy, 4u, 2u, 2u, 3u, &bad_bpb,
                                                synth_vae_tile_bpb_cb, NULL, fdummy, NULL) == Q4_IMG_ERR_ARG,
          "neg: blend_per_batch scale_factor=0 rejected");

    /* 64-bit off_t invariant (ILP32 >2 GiB .q4img safety) */
    CHECK(sizeof(off_t) >= 8u, "neg: 64-bit off_t active for >2 GiB .q4img streaming");

    /* Fail-closed runtime range checks on denoise_strength & facefix_denoise */
    {
        char tmp_dir[256];
        v42_get_tmp_dir(tmp_dir, sizeof(tmp_dir));
        char q4_path[512], out_png[512];
        snprintf(q4_path, sizeof(q4_path), "%s/q4img_v42_neg_%ld.q4img", tmp_dir, (long)getpid());
        snprintf(out_png, sizeof(out_png), "%s/q4img_v42_neg_%ld.png", tmp_dir, (long)getpid());
        CHECK(write_synthetic_dit_q4img(q4_path, 2u, 4096u, NULL) == 0,
              "neg: write synthetic container for runtime range-check test");
        q4_img_open_cfg_t ecfg;
        memset(&ecfg, 0, sizeof(ecfg));
        ecfg.dit_path          = q4_path;
        ecfg.verify_sha256     = true;
        ecfg.force_cpu_ref     = true;
        ecfg.stream_slot_bytes = 256u * 1024u;
        q4_img_engine_t *eng = NULL;
        char err[256] = {0};
        CHECK(q4_img_engine_open(&ecfg, &eng, err, sizeof(err)) == Q4_IMG_OK && eng != NULL,
              "neg: open engine for runtime fail-closed range checks");
        if (eng) {
            q4_img_gen_req_t req;
            memset(&req, 0, sizeof(req));
            req.prompt       = "range check";
            req.out_png_path = out_png;
            req.width        = 64u;
            req.height       = 64u;
            req.steps        = 2u;

            req.denoise_strength = -0.1f;
            CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
                  "neg: runtime rejects negative denoise_strength");
            req.denoise_strength = 1.5f;
            CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
                  "neg: runtime rejects denoise_strength > 1.0");
            req.denoise_strength = NAN;
            CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
                  "neg: runtime rejects NaN denoise_strength");
            req.denoise_strength = INFINITY;
            CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
                  "neg: runtime rejects +Inf denoise_strength");

            req.denoise_strength = 0.0f;
            req.facefix          = true;
            req.facefix_denoise  = -0.05f;
            CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
                  "neg: runtime rejects negative facefix_denoise");
            req.facefix_denoise  = 1.25f;
            CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
                  "neg: runtime rejects facefix_denoise > 1.0");
            req.facefix_denoise  = NAN;
            CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
                  "neg: runtime rejects NaN facefix_denoise");
            req.facefix_denoise  = -INFINITY;
            CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
                  "neg: runtime rejects -Inf facefix_denoise");

            q4_img_engine_close(eng);
        }
        (void)unlink(q4_path);
        (void)unlink(out_png);
    }
}

/* =========================================================================
 * 5. Android :image Process Option (A) Env Override ABI Contract (11 Vars)
 * ========================================================================= */

static void unset_all_v42_img_envs(void) {
    static const char *const k_vars[] = {
        "HARMONY_IMG_DIT_CACHE_MB",
        "HARMONY_IMG_DISABLE_GPU_VAE",
        "HARMONY_IMG_CANVAS_PATH",
        "HARMONY_IMG_MASK_PATH",
        "HARMONY_IMG_SNAPBACK_LOCK",
        "HARMONY_IMG_DENOISE",
        "HARMONY_IMG_DIFF_DIFFUSION",
        "HARMONY_IMG_MASK_FEATHER_PX",
        "HARMONY_IMG_FACEFIX",
        "HARMONY_IMG_FACEFIX_DENOISE",
        "HARMONY_IMG_STREAM_2SLOT",
        "HARMONY_IMG_VAE_TILED_BPB",
        "HARMONY_IMG_VAE_TILE_PX"
    };
    for (size_t i = 0u; i < sizeof(k_vars) / sizeof(k_vars[0]); i++) {
        (void)unsetenv(k_vars[i]);
    }
}

static void test_env_override_contract(void) {
    printf("[test] Android :image Option (A) 11 HARMONY_IMG_* Env Override Contract...\n");
    unset_all_v42_img_envs();

    /* 1. Full valid v4.2 FLUX.2 env plan */
    (void)setenv("HARMONY_IMG_CANVAS_PATH", "/data/user/0/app/cache/c.png", 1);
    (void)setenv("HARMONY_IMG_MASK_PATH", "/data/user/0/app/cache/m.png", 1);
    (void)setenv("HARMONY_IMG_SNAPBACK_LOCK", "0", 1);
    (void)setenv("HARMONY_IMG_DENOISE", "0.750", 1);
    (void)setenv("HARMONY_IMG_DIFF_DIFFUSION", "1", 1);
    (void)setenv("HARMONY_IMG_MASK_FEATHER_PX", "16", 1);
    (void)setenv("HARMONY_IMG_FACEFIX", "1", 1);
    (void)setenv("HARMONY_IMG_FACEFIX_DENOISE", "0.400", 1);
    (void)setenv("HARMONY_IMG_STREAM_2SLOT", "1", 1);
    (void)setenv("HARMONY_IMG_VAE_TILED_BPB", "1", 1);
    (void)setenv("HARMONY_IMG_VAE_TILE_PX", "384", 1);

    q4_img_gen_req_t req;
    memset(&req, 0, sizeof(req));
    req.dit_cache_mb = 2048; /* STREAM_2SLOT=1 must force -1 */
    q4_img_gen_req_apply_env_overrides(&req);

    CHECK(req.canvas_image_path && strcmp(req.canvas_image_path, "/data/user/0/app/cache/c.png") == 0,
          "env: HARMONY_IMG_CANVAS_PATH applied");
    CHECK(req.mask_image_path && strcmp(req.mask_image_path, "/data/user/0/app/cache/m.png") == 0,
          "env: HARMONY_IMG_MASK_PATH applied");
    CHECK(req.disable_snapback_lock == true,
          "env: HARMONY_IMG_SNAPBACK_LOCK=0 sets disable_snapback_lock=true");
    CHECK(fabsf(req.denoise_strength - 0.75f) < 1e-5f,
          "env: HARMONY_IMG_DENOISE=0.750 applied");
    CHECK(req.diff_diffusion == true,
          "env: HARMONY_IMG_DIFF_DIFFUSION=1 applied");
    CHECK(req.mask_feather_px == 16u,
          "env: HARMONY_IMG_MASK_FEATHER_PX=16 applied");
    CHECK(req.facefix == true && fabsf(req.facefix_denoise - 0.40f) < 1e-5f,
          "env: HARMONY_IMG_FACEFIX=1 and HARMONY_IMG_FACEFIX_DENOISE=0.400 applied");
    CHECK(req.strict_2slot_stream == true && req.dit_cache_mb == -1,
          "env: HARMONY_IMG_STREAM_2SLOT=1 forces dit_cache_mb=-1");
    CHECK(req.tiled_vae_blend_per_batch == true && req.vae_tile_px == 384u,
          "env: HARMONY_IMG_VAE_TILED_BPB=1 and HARMONY_IMG_VAE_TILE_PX=384 applied");

    /* 2. SNAPBACK_LOCK=1 re-enables hard lock */
    (void)setenv("HARMONY_IMG_SNAPBACK_LOCK", "1", 1);
    q4_img_gen_req_apply_env_overrides(&req);
    CHECK(req.disable_snapback_lock == false,
          "env: HARMONY_IMG_SNAPBACK_LOCK=1 enforces disable_snapback_lock=false");

    /* 3. Fail-closed runtime rejection of malformed/out-of-range env values & orphaned mask */
    char tmp_dir[256];
    v42_get_tmp_dir(tmp_dir, sizeof(tmp_dir));
    char q4_path[512], out_png[512];
    snprintf(q4_path, sizeof(q4_path), "%s/q4img_v42_env_%ld.q4img", tmp_dir, (long)getpid());
    snprintf(out_png, sizeof(out_png), "%s/q4img_v42_env_%ld.png", tmp_dir, (long)getpid());
    CHECK(write_synthetic_dit_q4img(q4_path, 2u, 4096u, NULL) == 0,
          "env: write synthetic container for fail-closed env tests");
    q4_img_open_cfg_t ecfg;
    memset(&ecfg, 0, sizeof(ecfg));
    ecfg.dit_path          = q4_path;
    ecfg.verify_sha256     = true;
    ecfg.force_cpu_ref     = true;
    ecfg.stream_slot_bytes = 256u * 1024u;
    q4_img_engine_t *eng = NULL;
    char err[256] = {0};
    CHECK(q4_img_engine_open(&ecfg, &eng, err, sizeof(err)) == Q4_IMG_OK && eng != NULL,
          "env: open engine for fail-closed env validation");
    if (eng) {
        /* Invalid HARMONY_IMG_DENOISE */
        unset_all_v42_img_envs();
        (void)setenv("HARMONY_IMG_DENOISE", "1.75", 1);
        memset(&req, 0, sizeof(req));
        req.prompt = "env test"; req.out_png_path = out_png;
        q4_img_gen_req_apply_env_overrides(&req);
        CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
              "env: out-of-range HARMONY_IMG_DENOISE fails closed with Q4_IMG_ERR_ARG");

        /* Unparseable HARMONY_IMG_FACEFIX_DENOISE */
        unset_all_v42_img_envs();
        (void)setenv("HARMONY_IMG_FACEFIX_DENOISE", "not-a-float", 1);
        memset(&req, 0, sizeof(req));
        req.prompt = "env test"; req.out_png_path = out_png;
        q4_img_gen_req_apply_env_overrides(&req);
        CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
              "env: non-numeric HARMONY_IMG_FACEFIX_DENOISE fails closed with Q4_IMG_ERR_ARG");

        /* Oversize HARMONY_IMG_MASK_FEATHER_PX */
        unset_all_v42_img_envs();
        (void)setenv("HARMONY_IMG_MASK_FEATHER_PX", "999", 1);
        memset(&req, 0, sizeof(req));
        req.prompt = "env test"; req.out_png_path = out_png;
        q4_img_gen_req_apply_env_overrides(&req);
        CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
              "env: oversize HARMONY_IMG_MASK_FEATHER_PX fails closed with Q4_IMG_ERR_ARG");

        /* Out-of-range HARMONY_IMG_VAE_TILE_PX */
        unset_all_v42_img_envs();
        (void)setenv("HARMONY_IMG_VAE_TILE_PX", "16", 1);
        memset(&req, 0, sizeof(req));
        req.prompt = "env test"; req.out_png_path = out_png;
        q4_img_gen_req_apply_env_overrides(&req);
        CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
              "env: out-of-range HARMONY_IMG_VAE_TILE_PX fails closed with Q4_IMG_ERR_ARG");

        /* Orphaned HARMONY_IMG_MASK_PATH without HARMONY_IMG_CANVAS_PATH */
        unset_all_v42_img_envs();
        (void)setenv("HARMONY_IMG_MASK_PATH", "/data/user/0/app/cache/m.png", 1);
        memset(&req, 0, sizeof(req));
        req.prompt = "env test"; req.out_png_path = out_png;
        q4_img_gen_req_apply_env_overrides(&req);
        CHECK(q4_img_engine_generate(eng, &req, NULL) == Q4_IMG_ERR_ARG,
              "env: orphaned HARMONY_IMG_MASK_PATH without canvas fails closed with Q4_IMG_ERR_ARG");

        q4_img_engine_close(eng);
    }
    unset_all_v42_img_envs();
    (void)unlink(q4_path);
    (void)unlink(out_png);
}

/* =========================================================================
 * Test 7: AutoencoderKLFlux2 Real Encoder (250-Tensor Layout + Patchify/BN)
 * ========================================================================= */

static uint16_t v42_f32_to_bf16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return (uint16_t)(u >> 16u);
}

static void v42_f2_add_td(q4_img_tensor_desc_t *tds, uint32_t *n, uint64_t *off,
                          int16_t bid, uint32_t role, uint16_t qt,
                          uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    q4_img_tensor_desc_t *td = &tds[(*n)++];
    memset(td, 0, sizeof(*td));
    td->role_id  = role;
    td->block_id = bid;
    td->qtype    = qt;
    td->dims[0]  = d0;
    td->dims[1]  = d1;
    td->dims[2]  = d2;
    td->dims[3]  = d3;
    uint64_t elems = (uint64_t)d0;
    if (d1 > 0u) elems *= (uint64_t)d1;
    if (d2 > 0u) elems *= (uint64_t)d2;
    if (d3 > 0u) elems *= (uint64_t)d3;
    const uint64_t elem_b = (qt == (uint16_t)Q4_QT_F32) ? 4ULL : 2ULL;
    td->byte_size   = elems * elem_b;
    td->file_offset = *off;
    *off = (*off + td->byte_size + 4095ULL) & ~4095ULL;
}

static void v42_f2_add_resnet(q4_img_tensor_desc_t *tds, uint32_t *n, uint64_t *off,
                              int16_t bid, uint32_t ci, uint32_t co) {
    v42_f2_add_td(tds, n, off, bid, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, co, 0u, 0u, 0u);
    v42_f2_add_td(tds, n, off, bid, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, co, ci, 3u, 3u);
    v42_f2_add_td(tds, n, off, bid, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, co, 0u, 0u, 0u);
    v42_f2_add_td(tds, n, off, bid, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, co, co, 3u, 3u);
    if (ci != co) {
        v42_f2_add_td(tds, n, off, bid, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, co, 0u, 0u, 0u);
        v42_f2_add_td(tds, n, off, bid, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, co, ci, 1u, 1u);
    }
    v42_f2_add_td(tds, n, off, bid, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, ci, 0u, 0u, 0u);
    v42_f2_add_td(tds, n, off, bid, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, ci, 0u, 0u, 0u);
    v42_f2_add_td(tds, n, off, bid, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, co, 0u, 0u, 0u);
    v42_f2_add_td(tds, n, off, bid, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, co, 0u, 0u, 0u);
}

static bool v42_write_mock_flux2_vae_q4img(const char *path, bool include_encoder,
                                           uint32_t C0, uint32_t C1, uint32_t C2, uint32_t C3) {
    q4_img_tensor_desc_t tds[260];
    uint32_t n = 0u;
    const uint64_t table_off = 4096ULL;
    const uint64_t data_off  = 36864ULL;
    uint64_t off = data_off;

    /* blk -1: decoder (6) + [encoder (6)] + post_quant (2) + [quant (2)] + bn (2) */
    v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, 0u, 0u, 0u);
    v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, 32u, 3u, 3u);
    v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C0, 0u, 0u, 0u);
    v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C0, 0u, 0u, 0u);
    v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, 3u, 0u, 0u, 0u);
    v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, 3u, C0, 3u, 3u);
    if (include_encoder) {
        v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C0, 0u, 0u, 0u);
        v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C0, 3u, 3u, 3u);
        v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, 0u, 0u, 0u);
        v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, 0u, 0u, 0u);
        v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, 64u, 0u, 0u, 0u);
        v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, 64u, C3, 3u, 3u);
    }
    v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, 32u, 0u, 0u, 0u);
    v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, 32u, 32u, 1u, 1u);
    if (include_encoder) {
        v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, 64u, 0u, 0u, 0u);
        v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, 64u, 64u, 1u, 1u);
    }
    v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_BN_MEAN, Q4_QT_F32, 128u, 0u, 0u, 0u);
    v42_f2_add_td(tds, &n, &off, -1, Q4_IMG_ROLE_VAE_BN_VAR,  Q4_QT_F32, 128u, 0u, 0u, 0u);

    /* blk 0: decoder (mid_attn, mid_r0, up0_r0..2, up0_conv) + [encoder (down0_ds, down0_r0..1, mid_attn, mid_r0)] */
    v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, 0u, 0u, 0u);
    v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, 0u, 0u, 0u);
    for (int k = 0; k < 4; k++) {
        v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, 0u, 0u, 0u);
        v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, C3, 0u, 0u);
    }
    v42_f2_add_resnet(tds, &n, &off, 0, C3, C3);
    for (int r = 0; r < 3; r++) v42_f2_add_resnet(tds, &n, &off, 0, C3, C3);
    v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, 0u, 0u, 0u);
    v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, C3, 3u, 3u);
    if (include_encoder) {
        v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C0, 0u, 0u, 0u);
        v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C0, C0, 3u, 3u);
        v42_f2_add_resnet(tds, &n, &off, 0, C0, C0);
        v42_f2_add_resnet(tds, &n, &off, 0, C0, C0);
        v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, 0u, 0u, 0u);
        v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, 0u, 0u, 0u);
        for (int k = 0; k < 4; k++) {
            v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, 0u, 0u, 0u);
            v42_f2_add_td(tds, &n, &off, 0, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C3, C3, 0u, 0u);
        }
        v42_f2_add_resnet(tds, &n, &off, 0, C3, C3);
    }

    /* blk 1: decoder (mid_r1, up1_r0..2, up1_conv) + [encoder (down1_ds, down1_r0..1, mid_r1)] */
    v42_f2_add_resnet(tds, &n, &off, 1, C3, C3);
    v42_f2_add_resnet(tds, &n, &off, 1, C3, C2);
    v42_f2_add_resnet(tds, &n, &off, 1, C2, C2);
    v42_f2_add_resnet(tds, &n, &off, 1, C2, C2);
    v42_f2_add_td(tds, &n, &off, 1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C2, 0u, 0u, 0u);
    v42_f2_add_td(tds, &n, &off, 1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C2, C2, 3u, 3u);
    if (include_encoder) {
        v42_f2_add_td(tds, &n, &off, 1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C1, 0u, 0u, 0u);
        v42_f2_add_td(tds, &n, &off, 1, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C1, C1, 3u, 3u);
        v42_f2_add_resnet(tds, &n, &off, 1, C0, C1);
        v42_f2_add_resnet(tds, &n, &off, 1, C1, C1);
        v42_f2_add_resnet(tds, &n, &off, 1, C3, C3);
    }

    /* blk 2: decoder (up2_r0..2, up2_conv) + [encoder (down2_ds, down2_r0..1)] */
    v42_f2_add_resnet(tds, &n, &off, 2, C2, C1);
    v42_f2_add_resnet(tds, &n, &off, 2, C1, C1);
    v42_f2_add_resnet(tds, &n, &off, 2, C1, C1);
    v42_f2_add_td(tds, &n, &off, 2, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C1, 0u, 0u, 0u);
    v42_f2_add_td(tds, &n, &off, 2, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C1, C1, 3u, 3u);
    if (include_encoder) {
        v42_f2_add_td(tds, &n, &off, 2, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C2, 0u, 0u, 0u);
        v42_f2_add_td(tds, &n, &off, 2, Q4_IMG_ROLE_VAE_GENERIC, Q4_QT_BF16, C2, C2, 3u, 3u);
        v42_f2_add_resnet(tds, &n, &off, 2, C1, C2);
        v42_f2_add_resnet(tds, &n, &off, 2, C2, C2);
    }

    /* blk 3: decoder (up3_r0..2) + [encoder (down3_r0..1)] */
    v42_f2_add_resnet(tds, &n, &off, 3, C1, C0);
    v42_f2_add_resnet(tds, &n, &off, 3, C0, C0);
    v42_f2_add_resnet(tds, &n, &off, 3, C0, C0);
    if (include_encoder) {
        v42_f2_add_resnet(tds, &n, &off, 3, C2, C3);
        v42_f2_add_resnet(tds, &n, &off, 3, C3, C3);
    }

    const uint64_t bn_off = (off + 4095ULL) & ~4095ULL;
    const uint64_t total_b = bn_off + 256ULL * sizeof(float);

    uint8_t *file_buf = (uint8_t *)calloc(1u, (size_t)total_b);
    if (!file_buf) return false;

    q4_img_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic            = Q4_MAGIC_IMG;
    hdr.version          = Q4_IMG_FMT_VERSION;
    hdr.header_bytes     = (uint32_t)sizeof(hdr);
    hdr.arch_id          = (uint32_t)Q4_IMG_ARCH_VAE_FLUX2;
    hdr.component_kind   = (uint32_t)Q4_IMG_COMP_VAE;
    hdr.flags            = Q4_IMG_FLAG_COMMERCIAL_OK | Q4_IMG_FLAG_HAS_VAE_BN;
    hdr.in_channels      = 128u;
    hdr.tensor_table_off = table_off;
    hdr.tensor_count     = n;
    hdr.data_off         = data_off;
    hdr.vae_bn_channels  = 128u;
    hdr.vae_bn_off       = bn_off;
    hdr.total_file_bytes = total_b;
    snprintf(hdr.license_spdx, sizeof(hdr.license_spdx), "Apache-2.0");

    /* Fill deterministic non-zero BF16 weights so encoder outputs non-trivial real activations */
    for (uint32_t i = 0u; i < n; i++) {
        if (tds[i].qtype == (uint16_t)Q4_QT_BF16) {
            const size_t cnt = (size_t)(tds[i].byte_size / 2ULL);
            uint16_t *dst = (uint16_t *)(file_buf + tds[i].file_offset);
            const bool is_norm_w = (tds[i].dims[1] == 0u && (i & 1u) == 1u);
            for (size_t k = 0u; k < cnt; k++) {
                float v = is_norm_w
                        ? (1.0f + 0.01f * (float)((k + i) % 7u))
                        : (((float)((int)((k * 13u + i * 7u) % 19u) - 9)) * 0.015f);
                dst[k] = v42_f32_to_bf16(v);
            }
        }
    }
    /* Non-trivial FP32 BN mean/var in both table and trailing vae_bn_off block */
    float bn_stats[256];
    for (uint32_t c = 0u; c < 128u; c++) {
        bn_stats[c]        = -0.25f + 0.004f * (float)c;
        bn_stats[128u + c] =  0.75f + 0.010f * (float)(c % 17u);
    }
    memcpy(file_buf + bn_off, bn_stats, sizeof(bn_stats));
    memcpy(file_buf, &hdr, sizeof(hdr));
    memcpy(file_buf + table_off, tds, (size_t)n * sizeof(tds[0]));

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(file_buf); return false; }
    const bool ok = (fwrite(file_buf, 1u, (size_t)total_b, fp) == (size_t)total_b);
    fclose(fp);
    free(file_buf);
    return ok;
}

static void test_flux2_vae_encoder_and_patchify(void) {
    printf("[TEST 7] AutoencoderKLFlux2 Real Encoder (250-Tensor Layout + Patchify/BN)\n");

    /* 7a. Exact algebraic inverse: patchify_bn_norm <-> bn_unpatchify */
    {
        const uint32_t H = 4u, W = 6u;
        float bn_mean[128], bn_var[128];
        for (uint32_t c = 0u; c < 128u; c++) {
            bn_mean[c] = -0.35f + 0.006f * (float)c;
            bn_var[c]  =  0.50f + 0.020f * (float)(c % 13u);
        }
        const size_t n_el = 128u * (size_t)H * (size_t)W;
        float *z32_in  = (float *)malloc(n_el * sizeof(float));
        float *z128    = (float *)malloc(n_el * sizeof(float));
        float *z32_out = (float *)malloc(n_el * sizeof(float));
        CHECK(z32_in && z128 && z32_out, "VAE-Enc: allocate patchify/BN round-trip buffers");
        if (z32_in && z128 && z32_out) {
            for (size_t i = 0u; i < n_el; i++) {
                z32_in[i] = sinf((float)i * 0.137f) * 1.75f;
            }
            CHECK(q4_img_flux2_patchify_bn_norm(z32_in, bn_mean, bn_var, 1e-4f, H, W, z128) == Q4_IMG_OK &&
                  q4_img_flux2_bn_unpatchify(z128, bn_mean, bn_var, 1e-4f, H, W, z32_out) == Q4_IMG_OK,
                  "VAE-Enc: patchify_bn_norm + bn_unpatchify execute cleanly");
            float max_err = 0.0f;
            for (size_t i = 0u; i < n_el; i++) {
                float d = fabsf(z32_in[i] - z32_out[i]);
                if (d > max_err) max_err = d;
            }
            CHECK(max_err < 1e-5f, "VAE-Enc: patchify_bn_norm <-> bn_unpatchify round-trip max_err < 1e-5");
            CHECK(q4_img_flux2_patchify_bn_norm(NULL, bn_mean, bn_var, 1e-4f, H, W, z128) == Q4_IMG_ERR_ARG &&
                  q4_img_flux2_patchify_bn_norm(z32_in, bn_mean, bn_var, 1e-4f, 0u, W, z128) == Q4_IMG_ERR_ARG,
                  "VAE-Enc: patchify_bn_norm rejects invalid args fail-closed");
        }
        free(z32_in); free(z128); free(z32_out);
    }

    /* 7b. Exact 250-tensor container ([32,64,96,96], 1:1 isomorphic to shipped vae_flux2_v8_bf16.q4img) */
    char tmp_dir[256];
    v42_get_tmp_dir(tmp_dir, sizeof(tmp_dir));
    char full_path[512], deconly_path[512];
    snprintf(full_path, sizeof(full_path), "%s/q4img_v42_f2vae_full_%ld.q4img", tmp_dir, (long)getpid());
    snprintf(deconly_path, sizeof(deconly_path), "%s/q4img_v42_f2vae_dec_%ld.q4img", tmp_dir, (long)getpid());

    CHECK(v42_write_mock_flux2_vae_q4img(full_path, true, 32u, 64u, 96u, 96u),
          "VAE-Enc: write 250-tensor mock AutoencoderKLFlux2 container");
    CHECK(v42_write_mock_flux2_vae_q4img(deconly_path, false, 32u, 64u, 96u, 96u),
          "VAE-Enc: write decoder-only mock AutoencoderKLFlux2 container");

    q4_img_file_t *vf_full = NULL;
    q4_img_file_t *vf_dec  = NULL;
    char eb[256] = {0};
    CHECK(q4_img_file_open(full_path, false, false, &vf_full, eb, sizeof(eb)) == Q4_IMG_OK &&
          vf_full != NULL && vf_full->tensor_count == 250u,
          "VAE-Enc: open 250-tensor AutoencoderKLFlux2 container cleanly");
    CHECK(q4_img_file_open(deconly_path, false, false, &vf_dec, eb, sizeof(eb)) == Q4_IMG_OK &&
          vf_dec != NULL,
          "VAE-Enc: open decoder-only AutoencoderKLFlux2 container cleanly");

    if (vf_full && vf_dec) {
        q4_img_flux2_vae_enc_layout_t el;
        CHECK(q4_img_flux2_vae_file_valid(vf_full) &&
              q4_img_flux2_vae_parse_enc_layout(vf_full, &el) &&
              q4_img_flux2_vae_file_has_encoder(vf_full),
              "VAE-Enc: full 250-tensor pack passes both decoder & encoder layout validation");
        CHECK(el.n_resnets == 2u && el.has_quant_conv &&
              el.conv_in_b == 6u && el.conv_in_w == 7u &&
              el.norm_out_b == 8u && el.norm_out_w == 9u &&
              el.conv_out_b == 10u && el.conv_out_w == 11u &&
              el.quant_b == 14u && el.quant_w == 15u &&
              el.down_conv_b[0] == 62u && el.mid_gn_b == 80u && el.mid_r[0].conv1_b == 90u &&
              el.down_conv_b[1] == 132u && el.down_r[1][0].has_shortcut && el.mid_r[1].conv1_b == 152u &&
              el.down_conv_b[2] == 188u && el.down_r[2][0].has_shortcut &&
              el.down_r[3][0].conv1_b == 234u && !el.down_r[3][0].has_shortcut &&
              el.down_r[3][1].norm2_w == 249u,
              "VAE-Enc: exact 250-tensor indices match shipped vae_flux2_v8_bf16.q4img 1:1");
        CHECK(q4_img_flux2_vae_file_valid(vf_dec) && !q4_img_flux2_vae_file_has_encoder(vf_dec),
              "VAE-Enc: decoder-only pack cleanly reports has_encoder=false");

        /* Run full real forward encode on 32x32 RGB -> [128, 2, 2] */
        const uint32_t IW = 32u, IH = 32u, WL = 2u, HL = 2u;
        uint8_t rgb[32u * 32u * 3u];
        for (uint32_t y = 0u; y < IH; y++) {
            for (uint32_t x = 0u; x < IW; x++) {
                const size_t p = ((size_t)y * IW + x) * 3u;
                rgb[p + 0u] = (uint8_t)((x * 7u + y * 3u) & 255u);
                rgb[p + 1u] = (uint8_t)((x * 5u + y * 11u + 40u) & 255u);
                rgb[p + 2u] = (uint8_t)((x * 13u + y * 2u + 90u) & 255u);
            }
        }
        float lat_chw[128u * 2u * 2u];
        float lat_hwc[128u * 2u * 2u];
        float lat_stub[128u * 2u * 2u];
        CHECK(q4_img_flux2_vae_encode_rgb_u8(vf_full, NULL, rgb, IW, IH, WL, HL, lat_chw, NULL) == Q4_IMG_OK,
              "VAE-Enc: real AutoencoderKLFlux2 encode succeeds on 32x32 RGB");
        CHECK(q4_img_vae_encode_image(vf_full, rgb, IW, IH, WL, HL, 128u, lat_hwc) == Q4_IMG_OK,
              "VAE-Enc: q4_img_vae_encode_image(c_lat=128) dispatches to real FLUX.2 encoder");
        CHECK(q4_img_vae_encode_image(vf_dec, rgb, IW, IH, WL, HL, 128u, lat_stub) == Q4_IMG_OK,
              "VAE-Enc: decoder-only fallback still succeeds cleanly");

        bool all_finite = true, exact_match = true;
        float diff_vs_stub = 0.0f;
        for (size_t pos = 0u; pos < 4u; pos++) {
            for (uint32_t c = 0u; c < 128u; c++) {
                const float a = lat_chw[(size_t)c * 4u + pos];
                const float b = lat_hwc[pos * 128u + c];
                if (!isfinite(a) || !isfinite(b)) all_finite = false;
                if (fabsf(a - b) > 1e-6f) exact_match = false;
                float ds = fabsf(b - lat_stub[pos * 128u + c]);
                if (ds > diff_vs_stub) diff_vs_stub = ds;
            }
        }
        CHECK(all_finite && exact_match && diff_vs_stub > 1e-3f,
              "VAE-Enc: real CHW/HWC outputs match bit-for-bit, are finite, and replace fake RGB stub");

        /* Pre-patchify [32, 4, 4] + manual patchify_bn_norm must match apply_patchify_bn_norm=true */
        float rgb_chw[3u * 32u * 32u];
        for (size_t i = 0u; i < 32u * 32u; i++) {
            rgb_chw[0u * 1024u + i] = ((float)rgb[i * 3u + 0u] / 127.5f) - 1.0f;
            rgb_chw[1u * 1024u + i] = ((float)rgb[i * 3u + 1u] / 127.5f) - 1.0f;
            rgb_chw[2u * 1024u + i] = ((float)rgb[i * 3u + 2u] / 127.5f) - 1.0f;
        }
        float z32_raw[32u * 4u * 4u];
        float z128_man[128u * 2u * 2u];
        CHECK(q4_img_flux2_vae_encode_rgb_f32_ex(vf_full, NULL, rgb_chw, IH, IW, false, z32_raw, NULL) == Q4_IMG_OK &&
              q4_img_flux2_patchify_bn_norm(z32_raw, vf_full->vae_bn_mean, vf_full->vae_bn_var, 1e-4f, HL, WL, z128_man) == Q4_IMG_OK,
              "VAE-Enc: unpatchified [32,4,4] + manual patchify_bn_norm succeeds");
        float p_err = 0.0f;
        for (size_t i = 0u; i < 512u; i++) {
            float d = fabsf(z128_man[i] - lat_chw[i]);
            if (d > p_err) p_err = d;
        }
        CHECK(p_err < 1e-6f, "VAE-Enc: unpatchified + patchify_bn_norm matches fused encode to < 1e-6");

        /* Fail-closed arg / BN channel guards + #328 Finding #5 32-bit w_lat*16 wrap guards */
        CHECK(q4_img_flux2_vae_encode_rgb_u8(vf_full, NULL, rgb, 30u, 32u, WL, HL, lat_chw, NULL) == Q4_IMG_ERR_ARG,
              "VAE-Enc: mismatched dims fail closed with Q4_IMG_ERR_ARG");
        CHECK(q4_img_flux2_vae_encode_rgb_u8(vf_full, NULL, rgb, 16u, 16u, 0x10000001u, 1u, lat_chw, NULL) == Q4_IMG_ERR_ARG &&
              q4_img_flux2_vae_encode_rgb_u8(vf_full, NULL, rgb, 16u, 16u, 1u, 0x10000001u, lat_chw, NULL) == Q4_IMG_ERR_ARG,
              "VAE-Enc: #328-5 32-bit w_lat*16 / h_lat*16 wrap rejected fail-closed in flux2_vae_encode_rgb_u8");
        CHECK(q4_img_vae_encode_image(vf_full, rgb, 16u, 16u, 0x10000001u, 1u, 128u, lat_hwc) == Q4_IMG_ERR_ARG &&
              q4_img_vae_encode_image(vf_full, rgb, 16u, 16u, 1u, 0x10000001u, 128u, lat_hwc) == Q4_IMG_ERR_ARG,
              "VAE-Enc: #328-5 32-bit w_lat*16 / h_lat*16 wrap rejected fail-closed in q4_img_vae_encode_image");
        vf_full->hdr.vae_bn_channels = 16u;
        CHECK(q4_img_flux2_vae_encode_rgb_u8(vf_full, NULL, rgb, IW, IH, WL, HL, lat_chw, NULL) == Q4_IMG_ERR_FORMAT,
              "VAE-Enc: vae_bn_channels < 128 fails closed with Q4_IMG_ERR_FORMAT");
        vf_full->hdr.vae_bn_channels = 128u;

        /* #328 Finding #4: FastRPC preemption returns Q4_IMG_ERR_PREEMPTED cleanly on untiled & >512px tiled paths */
        {
            const uint32_t TW = 528u, TH = 32u, TWL = 33u, THL = 2u;
            uint8_t *trgb = (uint8_t *)calloc((size_t)TW * TH * 3u, 1u);
            float   *tlat = (float   *)calloc((size_t)128u * TWL * THL, sizeof(float));
            CHECK(trgb && tlat, "VAE-Enc: allocate >512px tiled encode buffers");
            if (trgb && tlat) {
                for (size_t i = 0u; i < (size_t)TW * TH * 3u; i++) trgb[i] = (uint8_t)((i * 17u) & 255u);
                q4_img_dsp_caps_t rcaps;
                q4_img_fastrpc_t *rpc = q4_img_fastrpc_open(NULL, &rcaps);
                if (rpc) {
                    CHECK(q4_img_fastrpc_request_preempt(rpc, true) == Q4_IMG_OK,
                          "VAE-Enc: #328-4 arm FastRPC preemption flag");
                    CHECK(q4_img_flux2_vae_encode_rgb_u8(vf_full, rpc, rgb, IW, IH, WL, HL, lat_chw, NULL) == Q4_IMG_ERR_PREEMPTED,
                          "VAE-Enc: #328-4 untiled canvas encode returns Q4_IMG_ERR_PREEMPTED when preempted");
                    CHECK(q4_img_flux2_vae_encode_rgb_u8(vf_full, rpc, trgb, TW, TH, TWL, THL, tlat, NULL) == Q4_IMG_ERR_PREEMPTED,
                          "VAE-Enc: #328-4 >512px tiled canvas encode returns Q4_IMG_ERR_PREEMPTED when preempted");
                    CHECK(q4_img_fastrpc_clear_preempt(rpc) == Q4_IMG_OK,
                          "VAE-Enc: #328-4 clear FastRPC preemption flag");
                }
                CHECK(q4_img_flux2_vae_encode_rgb_u8(vf_full, rpc, trgb, TW, TH, TWL, THL, tlat, NULL) == Q4_IMG_OK,
                      "VAE-Enc: >512px feathered tiled encode (528x32) succeeds after preempt clear");
                bool tiled_finite = true;
                for (size_t i = 0u; i < (size_t)128u * TWL * THL; i++) {
                    if (!isfinite(tlat[i])) { tiled_finite = false; break; }
                }
                CHECK(tiled_finite, "VAE-Enc: >512px feathered tiled encode outputs 100% finite latents");
                if (rpc) q4_img_fastrpc_close(rpc);
            }
            free(trgb);
            free(tlat);
        }
    }

    q4_img_file_close(vf_full);
    q4_img_file_close(vf_dec);
    (void)unlink(full_path);
    (void)unlink(deconly_path);
}

static void test_flux2_live_ram_vae_decode_planner(void) {
    printf("[TEST 8] FLUX.2 Stage-3 Live Free-RAM VAE Decode Planner (512->384->256 Auto-Tiling)\n");

    const uint64_t MiB = 1024ULL * 1024ULL;
    const uint64_t GiB = 1024ULL * MiB;

    /* 8a. Analytical peak bytes for full AutoencoderKLFlux2 [128,256,512,512] OpenCL vs CPU */
    const uint64_t gpu_1024 = q4_img_flux2_vae_est_peak_bytes(1024u, 1024u, 128u, 256u, 512u, 512u, true);
    const uint64_t gpu_512  = q4_img_flux2_vae_est_peak_bytes(512u,  512u,  128u, 256u, 512u, 512u, true);
    const uint64_t gpu_384  = q4_img_flux2_vae_est_peak_bytes(384u,  384u,  128u, 256u, 512u, 512u, true);
    const uint64_t gpu_256  = q4_img_flux2_vae_est_peak_bytes(256u,  256u,  128u, 256u, 512u, 512u, true);
    const uint64_t cpu_1024 = q4_img_flux2_vae_est_peak_bytes(1024u, 1024u, 128u, 256u, 512u, 512u, false);
    const uint64_t sm_1024  = q4_img_flux2_vae_est_peak_bytes(1024u, 1024u, 96u,  192u, 384u, 384u, true);

    CHECK(gpu_1024 == 3788ULL * MiB, "VAE-Plan: 1024x1024 OpenCL peak == 3788 MiB (3.70 GiB)");
    CHECK(gpu_512  == 1091ULL * MiB, "VAE-Plan: 512x512 OpenCL peak == 1091 MiB");
    CHECK(gpu_384 > 690ULL * MiB && gpu_384 < 710ULL * MiB, "VAE-Plan: 384x384 OpenCL peak ~= 698 MiB");
    CHECK(gpu_256 > 415ULL * MiB && gpu_256 < 420ULL * MiB, "VAE-Plan: 256x256 OpenCL peak ~= 417 MiB");
    CHECK(cpu_1024 < gpu_1024 && cpu_1024 > 2700ULL * MiB, "VAE-Plan: 1024x1024 CPU peak < OpenCL peak and > 2.7 GiB");
    CHECK(sm_1024 < gpu_1024 && sm_1024 == 2892ULL * MiB, "VAE-Plan: small-decoder [96,192,384,384] estimates exact 2892 MiB");

    /* Overflow-safe saturation on adversarial extreme dimensions */
    CHECK(q4_img_flux2_vae_est_peak_bytes(0u, 512u, 128u, 256u, 512u, 512u, true) == 0ULL &&
          q4_img_flux2_vae_est_peak_bytes(UINT32_MAX, UINT32_MAX, 128u, 256u, 512u, 512u, true) == UINT64_MAX,
          "VAE-Plan: zero dims return 0 and extreme UINT32_MAX dims saturate cleanly without UB");

    /* 8b. Roomy 16 GB phone (8 GiB free): 1024x1024 runs untiled (0 overhead on flagship!) */
    q4_img_flux2_decode_plan_t p;
    q4_img_flux2_vae_plan_decode_live(1024u, 1024u, 128u, 256u, 512u, 512u,
                                      true, 8ULL * GiB, false, false, 0u, &p);
    CHECK(!p.use_blend_per_batch && p.planned_est_peak_bytes == gpu_1024,
          "VAE-Plan: roomy 16 GB (8 GiB avail) @ 1024px stays untiled for max speed");

    /* 8c. Busy 12 GB / 16 GB phone (4.6 GiB free, low_ram_device == false!):
     * previously ran untiled 3.70 GiB -> LMKD/OOM; now auto-engages 512px blend_per_batch! */
    q4_img_flux2_vae_plan_decode_live(1024u, 1024u, 128u, 256u, 512u, 512u,
                                      true, 4600ULL * MiB, false, false, 0u, &p);
    CHECK(p.use_blend_per_batch && p.tile_px == 512u && p.overlap_px == 64u,
          "VAE-Plan: busy 12/16 GB (4.6 GiB avail) @ 1024px auto-engages 512px blend_per_batch");

    /* 8d. Busy 12/16 GB (4.6 GiB avail) with small-decoder [96,192,384,384] (2.82 GiB < 3.6 GiB usable) stays untiled! */
    q4_img_flux2_vae_plan_decode_live(1024u, 1024u, 96u, 192u, 384u, 384u,
                                      true, 4600ULL * MiB, false, false, 0u, &p);
    CHECK(!p.use_blend_per_batch,
          "VAE-Plan: small-decoder [96,192,384,384] stays untiled at 4.6 GiB avail");

    /* 8e. 8 GB phone (2.0 GiB avail) @ 1024px: 512px tile (1091 MiB) > 1024 MiB usable -> steps down to 384px! */
    q4_img_flux2_vae_plan_decode_live(1024u, 1024u, 128u, 256u, 512u, 512u,
                                      true, 2ULL * GiB, true, false, 0u, &p);
    CHECK(p.use_blend_per_batch && p.tile_px == 384u && p.overlap_px == 48u &&
          p.planned_est_peak_bytes <= (2ULL * GiB - p.reserve_floor_bytes),
          "VAE-Plan: 8 GB (2.0 GiB avail) @ 1024px steps down 512 -> 384px tile");

    /* 8f. Tight 8 GB phone (1.4 GiB avail) @ 1024px & 512px: steps down to 256px tile (~417 MiB)! */
    q4_img_flux2_vae_plan_decode_live(1024u, 1024u, 128u, 256u, 512u, 512u,
                                      true, 1400ULL * MiB, true, false, 0u, &p);
    CHECK(p.use_blend_per_batch && p.tile_px == 256u && p.overlap_px == 32u,
          "VAE-Plan: tight 8 GB (1.4 GiB avail) @ 1024px steps down to 256px tile");

    q4_img_flux2_vae_plan_decode_live(512u, 512u, 128u, 256u, 512u, 512u,
                                      true, 1600ULL * MiB, true, false, 0u, &p);
    CHECK(p.use_blend_per_batch && p.tile_px == 256u && p.overlap_px == 32u,
          "VAE-Plan: tight 8 GB (1.6 GiB avail) @ 512px auto-tiles with 256px (previously untiled 1091 MiB!)");

    /* 8g. Small 256x256 frame stays untiled even under tight RAM unless force_bpb == true */
    q4_img_flux2_vae_plan_decode_live(256u, 256u, 128u, 256u, 512u, 512u,
                                      true, 1200ULL * MiB, true, false, 0u, &p);
    CHECK(!p.use_blend_per_batch,
          "VAE-Plan: 256x256 frame stays untiled without force_bpb");

    /* 8h. Explicit req_tile_px override honored + live_avail == 0 preserves legacy behavior */
    q4_img_flux2_vae_plan_decode_live(1024u, 1024u, 128u, 256u, 512u, 512u,
                                      true, 1400ULL * MiB, true, true, 512u, &p);
    CHECK(p.use_blend_per_batch && p.tile_px == 512u && p.overlap_px == 64u,
          "VAE-Plan: explicit req_tile_px=512 override honored");

    q4_img_flux2_vae_plan_decode_live(1024u, 1024u, 128u, 256u, 512u, 512u,
                                      true, 0ULL, true, false, 0u, &p);
    CHECK(p.use_blend_per_batch && p.tile_px == 512u && p.overlap_px == 64u,
          "VAE-Plan: live_avail=0 preserves exact legacy low-RAM heuristic");

    q4_img_flux2_vae_plan_decode_live(1024u, 1024u, 128u, 256u, 512u, 512u,
                                      true, 0ULL, false, false, 0u, &p);
    CHECK(!p.use_blend_per_batch,
          "VAE-Plan: live_avail=0 + non-low-RAM preserves exact legacy untiled default");

    q4_img_flux2_vae_plan_decode_live(0u, 1024u, 128u, 256u, 512u, 512u,
                                      true, 1024ULL * MiB, true, true, 0u, &p);
    CHECK(!p.use_blend_per_batch && p.full_est_peak_bytes == 0ULL && p.tile_px == 0u,
          "VAE-Plan: zero dimensions fail closed with zeroed plan");

    /* 8i. CL_DEVICE_MAX_MEM_ALLOC_SIZE & CL_DEVICE_GLOBAL_MEM_SIZE pre-check (Adreno 840 / mid-tier) */
    CHECK(!q4_img_ocl_alloc_within_limits(0ULL, 1024ULL, 1385ULL * MiB, 8ULL * GiB) &&
          !q4_img_ocl_alloc_within_limits(1024ULL, 0ULL, 1385ULL * MiB, 8ULL * GiB),
          "VAE-OCL: zero buffer size rejected fail-closed");
    /* Adreno 840 (1385 MiB max_alloc, 12 GiB global): 1024px single buf 1024 MiB fits, 1536px 2304 MiB rejected */
    CHECK(q4_img_ocl_alloc_within_limits(1024ULL * MiB, 3584ULL * MiB, 1385ULL * MiB, 12ULL * GiB),
          "VAE-OCL: Adreno 840 (1385 MiB max_alloc, 12 GiB global) allows 1024px (1024 MiB buf / 3584 MiB total)");
    CHECK(!q4_img_ocl_alloc_within_limits(2304ULL * MiB, 8064ULL * MiB, 1385ULL * MiB, 12ULL * GiB),
          "VAE-OCL: Adreno 840 rejects single buf > 1385 MiB CL_DEVICE_MAX_MEM_ALLOC_SIZE");
    /* Mid-tier Adreno (512 MiB max_alloc, 6 GiB global): 1024px untiled rejected -> 256px tile (64 MiB/224 MiB) fits! */
    CHECK(!q4_img_ocl_alloc_within_limits(1024ULL * MiB, 3584ULL * MiB, 512ULL * MiB, 6ULL * GiB) &&
          q4_img_ocl_alloc_within_limits(64ULL * MiB, 224ULL * MiB, 512ULL * MiB, 6ULL * GiB),
          "VAE-OCL: mid-tier Adreno (512 MiB max_alloc) rejects untiled 1024px and accepts 256px tile");
    /* Global-mem 87.5% ceiling guard: 4 GiB global -> 3.5 GiB usable -> 3584 MiB (3.50 GiB) passes, 3585 MiB rejected */
    CHECK(q4_img_ocl_alloc_within_limits(1024ULL * MiB, 3584ULL * MiB, 0ULL, 4ULL * GiB) &&
          !q4_img_ocl_alloc_within_limits(1024ULL * MiB, 3585ULL * MiB, 0ULL, 4ULL * GiB),
          "VAE-OCL: CL_DEVICE_GLOBAL_MEM_SIZE 87.5% ceiling enforced cleanly");
    /* Unknown limits (0, 0) pass non-zero allocations */
    CHECK(q4_img_ocl_alloc_within_limits(1024ULL * MiB, 3584ULL * MiB, 0ULL, 0ULL),
          "VAE-OCL: zero/unknown device limits preserve fallback pass-through");
}

/* =========================================================================
 * Test 8: #325 Regressions: overlap_stream IN_USE TOCTOU, VAE BPB underflow,
 *         and facefix uint32 wrap + float-to-uint32 UB
 * ========================================================================= */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int             entered;
    int             release;
    uint8_t         fill_byte;
    int             reads;
} t325_ovl_gate_t;

static int t325_gated_reader(uint64_t file_offset,
                             uint8_t *dst_buf,
                             size_t dst_cap,
                             size_t head_pad,
                             size_t payload_bytes,
                             bool *out_used_odirect,
                             void *user) {
    t325_ovl_gate_t *g = (t325_ovl_gate_t *)user;
    if (!g || !dst_buf || head_pad + payload_bytes > dst_cap) return Q4_IMG_ERR_ARG;
    if (out_used_odirect) *out_used_odirect = false;
    pthread_mutex_lock(&g->mu);
    g->reads++;
    const uint8_t b = (uint8_t)((file_offset >> 12) & 0xFFu);
    if (g->reads == 1) {
        g->entered = 1;
        pthread_cond_broadcast(&g->cv);
        while (!g->release) {
            pthread_cond_wait(&g->cv, &g->mu);
        }
    }
    pthread_mutex_unlock(&g->mu);
    memset(dst_buf + head_pad, b, payload_bytes);
    return Q4_IMG_OK;
}

typedef struct {
    q4_img_overlap_stream_t      *st;
    q4_img_overlap_block_desc_t   blk;
    int                           rc;
} t325_prefetch_arg_t;

static void *t325_prefetch_thread(void *arg) {
    t325_prefetch_arg_t *pa = (t325_prefetch_arg_t *)arg;
    pa->rc = q4_img_overlap_stream_prefetch(pa->st, NULL, &pa->blk, 0u);
    return NULL;
}

static void test_325_img_regressions(void) {
    printf("[test] #325 Image Regressions (overlap IN_USE TOCTOU, BPB underflow, facefix wrap)...\n");

    /* 1. #325-4: TOCTOU race between acquire() -> OVL_SLOT_IN_USE and waiting prefetch() */
    {
        int corruptions = 0;
        int rejected_in_use = 0;
        for (int iter = 0; iter < 16; iter++) {
            t325_ovl_gate_t gate;
            memset(&gate, 0, sizeof(gate));
            pthread_mutex_init(&gate.mu, NULL);
            pthread_cond_init(&gate.cv, NULL);

            q4_img_overlap_cfg_t ocfg;
            q4_img_overlap_cfg_default(&ocfg);
            ocfg.max_block_bytes  = 4096u;
            ocfg.custom_read_fn   = t325_gated_reader;
            ocfg.custom_read_user = &gate;
            q4_img_overlap_stream_t *st = NULL;
            if (q4_img_overlap_stream_create(&ocfg, &st) != Q4_IMG_OK || !st) {
                corruptions++;
                pthread_cond_destroy(&gate.cv);
                pthread_mutex_destroy(&gate.mu);
                break;
            }

            q4_img_overlap_block_desc_t blk0 = {
                .block_id = 0u, .file_offset = 0xA5000ULL, .byte_size = 4096u, .user_tag = 0xA5u
            };
            q4_img_overlap_block_desc_t blk1 = {
                .block_id = 1u, .file_offset = 0x5A000ULL, .byte_size = 4096u, .user_tag = 0x5Au
            };
            if (q4_img_overlap_stream_prefetch(st, NULL, &blk0, 0u) != Q4_IMG_OK) {
                corruptions++;
            }

            /* Wait until loader thread enters blk0 read (slot 0 is in OVL_SLOT_LOADING) */
            pthread_mutex_lock(&gate.mu);
            while (!gate.entered) {
                pthread_cond_wait(&gate.cv, &gate.mu);
            }
            pthread_mutex_unlock(&gate.mu);

            /* Spawn waiting prefetch(slot 0, blk1) while slot 0 is LOADING */
            t325_prefetch_arg_t pa = { st, blk1, -99 };
            pthread_t th_pf;
            pthread_create(&th_pf, NULL, t325_prefetch_thread, &pa);
            struct timespec ts = { 0, 1000000 };
            nanosleep(&ts, NULL);

            /* Unblock loader and immediately acquire(slot 0) on consumer thread */
            pthread_mutex_lock(&gate.mu);
            gate.release = 1;
            pthread_cond_broadcast(&gate.cv);
            pthread_mutex_unlock(&gate.mu);

            q4_img_overlap_slot_view_t view;
            int acq_rc = q4_img_overlap_stream_acquire(st, 0u, &view);
            if (acq_rc == Q4_IMG_OK) {
                const uint8_t expect = (uint8_t)(view.user_tag & 0xFFu);
                /* Hold slot IN_USE briefly to expose any concurrent overwrite under TSan/ASan */
                nanosleep(&ts, NULL);
                for (size_t i = 0u; i < view.valid_bytes; i++) {
                    if (view.payload_ptr[i] != expect) {
                        corruptions++;
                        break;
                    }
                }
                q4_img_overlap_stream_release(st, 0u);
            } else {
                corruptions++;
            }
            pthread_join(th_pf, NULL);
            if (pa.rc == Q4_IMG_ERR_ARG) {
                rejected_in_use++;
            } else if (pa.rc != Q4_IMG_OK) {
                corruptions++;
            }
            q4_img_overlap_stream_destroy(st);
            pthread_cond_destroy(&gate.cv);
            pthread_mutex_destroy(&gate.mu);
        }
        CHECK(corruptions == 0,
              "#325-4 overlap_stream prefetch/acquire race: 0 buffer corruptions across 16 trials");
        (void)rejected_in_use;

        /* Direct post-acquire IN_USE check: prefetch on an IN_USE slot MUST fail closed */
        q4_img_overlap_cfg_t ocfg;
        q4_img_overlap_cfg_default(&ocfg);
        ocfg.max_block_bytes = 4096u;
        t325_ovl_gate_t g2;
        memset(&g2, 0, sizeof(g2));
        g2.release = 1;
        pthread_mutex_init(&g2.mu, NULL);
        pthread_cond_init(&g2.cv, NULL);
        ocfg.custom_read_fn   = t325_gated_reader;
        ocfg.custom_read_user = &g2;
        q4_img_overlap_stream_t *st2 = NULL;
        CHECK(q4_img_overlap_stream_create(&ocfg, &st2) == Q4_IMG_OK && st2 != NULL,
              "#325-4 create direct IN_USE guard stream");
        if (st2) {
            q4_img_overlap_block_desc_t b0 = {
                .block_id = 0u, .file_offset = 0x33000ULL, .byte_size = 4096u, .user_tag = 0x33u
            };
            q4_img_overlap_slot_view_t vw;
            CHECK(q4_img_overlap_stream_prefetch(st2, NULL, &b0, 0u) == Q4_IMG_OK &&
                  q4_img_overlap_stream_acquire(st2, 0u, &vw) == Q4_IMG_OK,
                  "#325-4 acquire slot 0 into OVL_SLOT_IN_USE");
            CHECK(q4_img_overlap_stream_prefetch(st2, NULL, &b0, 0u) == Q4_IMG_ERR_ARG,
                  "#325-4 prefetch on OVL_SLOT_IN_USE returns Q4_IMG_ERR_ARG");
            q4_img_overlap_stream_release(st2, 0u);
            q4_img_overlap_stream_destroy(st2);
        }
        pthread_cond_destroy(&g2.cv);
        pthread_mutex_destroy(&g2.mu);
    }

    /* 2. #325-7.2: Unsigned size_t underflow in q4_img_vae_bpb_estimate_memory when batch_tiles > n_tiles */
    {
        q4_img_vae_bpb_cfg_t cfg = { 512u, 64u, 16u, 2u, false };
        q4_img_vae_bpb_mem_report_t rep;
        CHECK(q4_img_vae_bpb_estimate_memory(512u, 512u, 128u, 3u, 96u, 192u, &cfg, &rep) == Q4_IMG_OK,
              "#325-7.2 single-tile 512x512 batch_tiles=2 estimate succeeds");
        CHECK(rep.total_tiles == 1u &&
              isfinite(rep.scratch_reduction_pct) &&
              rep.scratch_reduction_pct <= 100.0 && rep.scratch_reduction_pct >= -100.0 &&
              isfinite(rep.stitch_reduction_pct) &&
              rep.stitch_reduction_pct <= 100.0 && rep.stitch_reduction_pct >= -100.0,
              "#325-7.2 batch_tiles > n_tiles produces signed finite pct (no ~1e14% size_t underflow)");
    }

    /* 3. #325-7.3: uint32_t addition wrap + float-to-uint32 UB in q4_img_facefix_plan_crop */
    {
        q4_img_face_bbox_t wrap_box = { 100u, 50u, UINT32_MAX, UINT32_MAX, 1.0f };
        q4_img_facefix_cfg_t fcfg;
        q4_img_facefix_cfg_default(&fcfg);
        fcfg.pad_ratio = 2.0f;
        q4_img_facefix_crop_t crop;
        CHECK(q4_img_facefix_plan_crop(&wrap_box, 512u, 512u, &fcfg, &crop) == Q4_IMG_OK &&
              crop.crop_w == 512u && crop.crop_h == 512u &&
              crop.crop_x == 0u && crop.crop_y == 0u,
              "#325-7.3 face->w/h = UINT32_MAX clamps safely without uint32 wraparound");

        q4_img_face_bbox_t huge_box = { 0u, 0u, 4096u, 4096u, 1.0f };
        CHECK(q4_img_facefix_plan_crop(&huge_box, 4096u, 4096u, &fcfg, &crop) == Q4_IMG_OK &&
              crop.crop_w == 4096u && crop.crop_h == 4096u &&
              crop.crop_x <= 4096u - crop.crop_w && crop.crop_y <= 4096u - crop.crop_h,
              "#325-7.3 full-frame face with pad_ratio=2.0 clamps cleanly to image bounds");
    }
}

int main(void) {
    printf("========================================================================\n");
    printf("Harmony v4.2 FLUX.2 Mobile Image Studio Clean-Room Unit & Parity Suite\n");
    printf("========================================================================\n");

    test_track_8g_overlap_stream();
    test_track_8c_inpaint_snapback_facefix();
    test_track_8f_te_prefix_cache();
    test_track_8f_blend_per_batch_vae();
    test_negative_boundaries();
    test_env_override_contract();
    test_flux2_vae_encoder_and_patchify();
    test_flux2_live_ram_vae_decode_planner();
    test_325_img_regressions();

    printf("========================================================================\n");
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    printf("========================================================================\n");
    return (g_fail == 0) ? 0 : 1;
}
