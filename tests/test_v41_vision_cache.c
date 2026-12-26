/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_v41_vision_cache.c - Host unit, bit-exact parity, OOB/sanitizer, and
 *                           multithreaded stress tests for Harmony v4.1 Vision:
 *   1. SHA-256 fail-closed visual cache keying & domain separation ("Q4VC1"/"Q4VP1")
 *   2. On-disk .q4v file identity (size/inode/mtime) invalidation
 *   3. O(1) hash-indexed LRU, refcounted zero-copy handles (acquire_ref/release_ref),
 *      and UAF-free lifetime across eviction, clear, and cache destroy
 *   4. Single-lock multi-image batch lookups (get_batch / acquire_batch), intra-batch
 *      key deduplication, and prefix-preserving MRU promotion
 *   5. Multithreaded concurrent stress test (TSan + ASan/LSan clean)
 *   6. Bit-exact (0-byte / 0-ULP) parity for ARMv8.0-A / host bicubic resize,
 *      LUT/NEON CHW normalize, same-size zero-copy still patch prep, fused
 *      2-frame video patch prep, and Q8_0 / Q8_ROW dot-row tail OOB safety.
 */
#define _POSIX_C_SOURCE 200809L

#include "vision_enc.h"
#include "visual_cache.h"
#include "q4_vision.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                                \
    if (cond) {                                                              \
        g_pass++;                                                            \
    } else {                                                                 \
        g_fail++;                                                            \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
    }                                                                        \
} while (0)

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static uint16_t f32_to_f16_ref(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, 4u);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t m = mant >> 13;
    if ((mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x400u) { m = 0u; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

static float f16_to_f32_ref(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (man == 0u) u = sign;
        else {
            float f = (float)man * (1.0f / 16777216.0f);
            return sign ? -f : f;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (man << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float out = 0.0f;
    memcpy(&out, &u, 4u);
    return out;
}

/* Exact scalar Keys (a=-0.5, Pillow bicubic) reference matching vision_enc.c */
static double ref_keys_cubic(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

static void ref_bicubic_rgb(const uint8_t *src, uint32_t sw, uint32_t sh,
                            uint8_t *dst, uint32_t dw, uint32_t dh) {
    if (sw == dw && sh == dh) {
        memcpy(dst, src, (size_t)sw * sh * 3u);
        return;
    }
    uint8_t *tmp = (uint8_t *)malloc((size_t)sh * dw * 3u);
    if (!tmp) abort();
    /* Horizontal pass */
    {
        double scale = (double)sw / (double)dw;
        double fscale = (scale > 1.0) ? scale : 1.0;
        double support = 2.0 * fscale;
        int ksize = (int)ceil(support) * 2 + 1;
        int32_t *wbuf = (int32_t *)malloc((size_t)ksize * sizeof(int32_t));
        for (uint32_t x = 0u; x < dw; x++) {
            double center = ((double)x + 0.5) * scale;
            int xmin = (int)(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = (int)(center + support + 0.5);
            if (xmax > (int)sw) xmax = (int)sw;
            int count = xmax - xmin;
            double inv_f = 1.0 / fscale;
            double ww = 0.0;
            for (int k = 0; k < count; k++) {
                ww += ref_keys_cubic(((double)(xmin + k) - center + 0.5) * inv_f);
            }
            double inv_s = (ww != 0.0) ? ((double)(1 << 22) / ww) : 0.0;
            for (int k = 0; k < count; k++) {
                double v = ref_keys_cubic(((double)(xmin + k) - center + 0.5) * inv_f) * inv_s;
                wbuf[k] = (v < 0.0) ? (int32_t)(v - 0.5) : (int32_t)(v + 0.5);
            }
            for (uint32_t y = 0u; y < sh; y++) {
                const uint8_t *srow = src + (size_t)y * sw * 3u;
                int64_t r = (1LL << 21), g = (1LL << 21), b = (1LL << 21);
                for (int k = 0; k < count; k++) {
                    const uint8_t *p = srow + (size_t)(xmin + k) * 3u;
                    int64_t wk = (int64_t)wbuf[k];
                    r += (int64_t)p[0] * wk;
                    g += (int64_t)p[1] * wk;
                    b += (int64_t)p[2] * wk;
                }
                int64_t rr = r >> 22, gg = g >> 22, bb = b >> 22;
                if (rr < 0) rr = 0; else if (rr > 255) rr = 255;
                if (gg < 0) gg = 0; else if (gg > 255) gg = 255;
                if (bb < 0) bb = 0; else if (bb > 255) bb = 255;
                uint8_t *dp = tmp + ((size_t)y * dw + x) * 3u;
                dp[0] = (uint8_t)rr; dp[1] = (uint8_t)gg; dp[2] = (uint8_t)bb;
            }
        }
        free(wbuf);
    }
    /* Vertical pass */
    {
        double scale = (double)sh / (double)dh;
        double fscale = (scale > 1.0) ? scale : 1.0;
        double support = 2.0 * fscale;
        int ksize = (int)ceil(support) * 2 + 1;
        int32_t *wbuf = (int32_t *)malloc((size_t)ksize * sizeof(int32_t));
        size_t stride = (size_t)dw * 3u;
        for (uint32_t y = 0u; y < dh; y++) {
            double center = ((double)y + 0.5) * scale;
            int ymin = (int)(center - support + 0.5);
            if (ymin < 0) ymin = 0;
            int ymax = (int)(center + support + 0.5);
            if (ymax > (int)sh) ymax = (int)sh;
            int count = ymax - ymin;
            double inv_f = 1.0 / fscale;
            double ww = 0.0;
            for (int k = 0; k < count; k++) {
                ww += ref_keys_cubic(((double)(ymin + k) - center + 0.5) * inv_f);
            }
            double inv_s = (ww != 0.0) ? ((double)(1 << 22) / ww) : 0.0;
            for (int k = 0; k < count; k++) {
                double v = ref_keys_cubic(((double)(ymin + k) - center + 0.5) * inv_f) * inv_s;
                wbuf[k] = (v < 0.0) ? (int32_t)(v - 0.5) : (int32_t)(v + 0.5);
            }
            uint8_t *drow = dst + (size_t)y * stride;
            for (size_t i = 0u; i < stride; i++) {
                int64_t acc = (1LL << 21);
                for (int k = 0; k < count; k++) {
                    acc += (int64_t)tmp[(size_t)(ymin + k) * stride + i] * (int64_t)wbuf[k];
                }
                int64_t v = acc >> 22;
                if (v < 0) v = 0; else if (v > 255) v = 255;
                drow[i] = (uint8_t)v;
            }
        }
        free(wbuf);
    }
    free(tmp);
}

/* Create minimal valid Q4V1 container on disk for prepare_still/video_patches & stat tests */
static int write_minimal_q4v(const char *path, uint32_t pad_extra_bytes) {
    const uint64_t dir_off  = Q4_VIS_HEADER_BYTES;
    const uint64_t dir_sz   = 2ULL * sizeof(q4_vis_tensor_desc_t);
    const uint64_t data_off = 8192ULL;
    const uint64_t pw_bytes = (uint64_t)16u * 3u * 2u * 16u * 16u * 2u; /* F16 */
    const uint64_t pb_off   = data_off + q4_vis_align_up_u64(pw_bytes, 128ULL);
    const uint64_t pay_sz   = (pb_off - data_off) + 128ULL + (uint64_t)pad_extra_bytes;
    const uint64_t file_sz  = data_off + pay_sz;

    uint8_t *buf = (uint8_t *)calloc(1u, (size_t)file_sz);
    if (!buf) return -1;

    q4_vis_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic              = Q4_VIS_MAGIC;
    hdr.version            = Q4_VIS_VERSION;
    hdr.header_bytes       = Q4_VIS_HEADER_BYTES;
    hdr.flags              = Q4_VFLAG_HAS_HEADER_CRC32 | Q4_VFLAG_HAS_DIR_CRC32;
    hdr.default_dtype      = Q4_VDT_Q8_0;
    hdr.norm_dtype         = Q4_VDT_F32;
    hdr.tensor_align       = 128u;
    hdr.arch_id            = Q4_VARCH_QWEN4_MOE_VISION;
    hdr.tensor_count       = 2u;
    hdr.tensor_dir_off     = dir_off;
    hdr.tensor_dir_bytes   = dir_sz;
    hdr.data_off           = data_off;
    hdr.file_bytes         = file_sz;
    hdr.depth              = 1u;
    hdr.hidden_size        = 16u;
    hdr.num_heads          = 2u;
    hdr.head_dim           = 8u;
    hdr.intermediate_size  = 32u;
    hdr.in_channels        = 3u;
    hdr.patch_size         = 16u;
    hdr.temporal_patch_size = 2u;
    hdr.spatial_merge_size = 2u;
    hdr.pos_grid_size      = 4u;
    hdr.num_pos_embed      = 16u;
    hdr.merger_in_size     = 64u;
    hdr.merger_hidden_size = 64u;
    hdr.out_hidden_size    = 16u;
    hdr.norm_kind          = Q4_VNORM_LAYERNORM;
    hdr.act_kind           = Q4_VACT_GELU_TANH;
    hdr.norm_eps           = Q4_VIS_NORM_EPS_DEF;
    hdr.rope_theta         = Q4_VIS_ROPE_THETA_DEF;
    hdr.image_mean[0] = 0.5f; hdr.image_mean[1] = 0.5f; hdr.image_mean[2] = 0.5f;
    hdr.image_std[0]  = 0.5f; hdr.image_std[1]  = 0.5f; hdr.image_std[2]  = 0.5f;
    hdr.img_min_pixels     = 1024u;
    hdr.img_max_pixels     = 16777216u;
    hdr.vid_min_pixels     = 1024u;
    hdr.vid_max_pixels     = 16777216u;

    q4_vis_tensor_desc_t td[2];
    memset(td, 0, sizeof(td));
    td[0].tid         = Q4_VTID_PATCH_EMBED_W;
    td[0].layer_id    = Q4_VIS_LAYER_GLOBAL;
    td[0].dtype       = Q4_VDT_F16;
    td[0].ndims       = 5u;
    td[0].dims[0]     = 16u; td[0].dims[1] = 3u; td[0].dims[2] = 2u;
    td[0].dims[3]     = 16u; td[0].dims[4] = 16u;
    td[0].file_offset = data_off;
    td[0].byte_size   = pw_bytes;
    td[0].n_elems     = 16ULL * 3u * 2u * 16u * 16u;
    td[0].row_stride_bytes = 3u * 2u * 16u * 16u * 2u;

    td[1].tid         = Q4_VTID_PATCH_EMBED_B;
    td[1].layer_id    = Q4_VIS_LAYER_GLOBAL;
    td[1].dtype       = Q4_VDT_F32;
    td[1].ndims       = 1u;
    td[1].dims[0]     = 16u;
    td[1].file_offset = pb_off;
    td[1].byte_size   = 64u;
    td[1].n_elems     = 16u;
    td[1].row_stride_bytes = 64u;

    memcpy(buf + dir_off, td, sizeof(td));
    hdr.dir_crc32 = q4_vis_crc32(buf + dir_off, (size_t)dir_sz);
    hdr.header_crc32 = 0u;
    memcpy(buf, &hdr, sizeof(hdr));
    hdr.header_crc32 = q4_vis_crc32(buf, Q4_VIS_HEADER_BYTES);
    memcpy(buf, &hdr, sizeof(hdr));

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(buf); return -1; }
    size_t nw = fwrite(buf, 1u, (size_t)file_sz, fp);
    fclose(fp);
    free(buf);
    return (nw == (size_t)file_sz) ? 0 : -1;
}

static void make_test_emb(q4_vis_emb_t *e, float *buf, uint32_t gt, uint32_t gy, uint32_t gx,
                          uint32_t dim, float base_val) {
    memset(e, 0, sizeof(*e));
    e->data = buf;
    e->grid_t = gt;
    e->grid_y = gy;
    e->grid_x = gx;
    e->n_tokens = gt * gy * gx;
    e->out_dim = dim;
    e->src_w = gx * 32u;
    e->src_h = gy * 32u;
    e->resized_w = gx * 32u;
    e->resized_h = gy * 32u;
    e->encode_ms = 12.5;
    snprintf(e->backend_used, sizeof(e->backend_used), "neon-cpu");
    for (uint32_t i = 0u; i < e->n_tokens * dim; i++) {
        buf[i] = base_val + (float)i * 0.001f;
    }
}

/* ---- Test 1: SHA-256 fail-closed keying, option sensitivity & .q4v file identity ---- */
static void test_cache_keying_and_file_identity(void) {
    q4_vis_encode_opts_t o0, o1;
    q4_vis_encode_opts_default(&o0);
    q4_vis_encode_opts_default(&o1);

    q4_visual_cache_key_t z;
    memset(&z, 0, sizeof(z));
    CHECK(!q4_visual_cache_key_valid(NULL), "key_valid(NULL) false");
    CHECK(!q4_visual_cache_key_valid(&z), "key_valid(zero) false");

    const uint8_t img_a[32] = { 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 };
    const uint8_t img_b[32] = { 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,17 };

    q4_visual_cache_key_t k_chk;
    CHECK(q4_visual_cache_make_key_checked(NULL, 16u, "m.q4v", 64u, 64u, &o0, &k_chk) != 0 &&
          !q4_visual_cache_key_valid(&k_chk), "make_key_checked rejects NULL payload");
    CHECK(q4_visual_cache_make_key_checked(img_a, 0u, "m.q4v", 64u, 64u, &o0, &k_chk) != 0,
          "make_key_checked rejects 0 payload_len");
    CHECK(q4_visual_cache_make_key_checked(img_a, sizeof(img_a), "", 64u, 64u, &o0, &k_chk) != 0,
          "make_key_checked rejects empty q4v_path");
    CHECK(q4_visual_cache_make_key_checked(img_a, sizeof(img_a), "m.q4v", 0u, 64u, &o0, &k_chk) != 0,
          "make_key_checked rejects 0 width");
    CHECK(q4_visual_cache_make_key_checked(img_a, sizeof(img_a), "m.q4v", Q4_VIS_MAX_IMG_DIM + 1u, 64u, &o0, &k_chk) != 0,
          "make_key_checked rejects oversized width");

    q4_visual_cache_key_t ka, kb;
    CHECK(q4_visual_cache_make_key_checked(img_a, sizeof(img_a), "m.q4v", 64u, 64u, &o0, &ka) == 0 &&
          q4_visual_cache_key_valid(&ka), "make_key_checked valid");
    CHECK(q4_visual_cache_make_key_checked(img_b, sizeof(img_b), "m.q4v", 64u, 64u, &o0, &kb) == 0,
          "make_key_checked img_b");
    CHECK(memcmp(ka.sha256, kb.sha256, 32u) != 0, "1-bit payload diff changes SHA-256");

    /* Option sensitivity: merger_gelu_tanh, dsp_ref_c, cpu_ref_mode, vid_max_pixels */
    q4_visual_cache_key_t k_opt;
    o1 = o0; o1.merger_gelu_tanh = !o0.merger_gelu_tanh;
    q4_visual_cache_make_key(img_a, sizeof(img_a), "m.q4v", 64u, 64u, &o1, &k_opt);
    CHECK(memcmp(ka.sha256, k_opt.sha256, 32u) != 0, "merger_gelu_tanh changes SHA-256");

    o1 = o0; o1.dsp_ref_c = true;
    q4_visual_cache_make_key(img_a, sizeof(img_a), "m.q4v", 64u, 64u, &o1, &k_opt);
    CHECK(memcmp(ka.sha256, k_opt.sha256, 32u) != 0, "dsp_ref_c changes SHA-256");

    o1 = o0; o1.cpu_ref_mode = true;
    q4_visual_cache_make_key(img_a, sizeof(img_a), "m.q4v", 64u, 64u, &o1, &k_opt);
    CHECK(memcmp(ka.sha256, k_opt.sha256, 32u) != 0, "cpu_ref_mode changes SHA-256");

    o1 = o0; o1.vid_max_pixels = 1234567ULL;
    q4_visual_cache_make_key(img_a, sizeof(img_a), "m.q4v", 64u, 64u, &o1, &k_opt);
    CHECK(memcmp(ka.sha256, k_opt.sha256, 32u) != 0, "vid_max_pixels changes SHA-256");

    /* Legacy #130 NULL-payload contract preserved */
    q4_visual_cache_key_t kn1, kn2;
    q4_visual_cache_make_key(NULL, 1u, "m.q4v", 64u, 64u, &o0, &kn1);
    q4_visual_cache_make_key(NULL, (size_t)UINT32_MAX + 2u, "m.q4v", 64u, 64u, &o0, &kn2);
    CHECK(kn1.payload_bytes == 1ULL && kn2.payload_bytes == (uint64_t)((size_t)UINT32_MAX + 2u) &&
          memcmp(kn1.sha256, kn2.sha256, 32u) != 0, "legacy NULL-payload length separation preserved");

    /* On-disk .q4v identity invalidation */
    char q4v_path[128];
    snprintf(q4v_path, sizeof(q4v_path), "/tmp/test_v41_key_%ld.q4v", (long)getpid());
    CHECK(write_minimal_q4v(q4v_path, 0u) == 0, "write minimal q4v v1");
    q4_visual_cache_key_t kf1, kf2;
    CHECK(q4_visual_cache_make_key_checked(img_a, sizeof(img_a), q4v_path, 64u, 64u, &o0, &kf1) == 0,
          "key with on-disk q4v v1");
    CHECK(write_minimal_q4v(q4v_path, 128u) == 0, "rewrite minimal q4v v2 (size +128)");
    CHECK(q4_visual_cache_make_key_checked(img_a, sizeof(img_a), q4v_path, 64u, 64u, &o0, &kf2) == 0,
          "key with on-disk q4v v2");
    CHECK(memcmp(kf1.sha256, kf2.sha256, 32u) != 0, "on-disk .q4v modification invalidates SHA-256 key");
    unlink(q4v_path);

    /* Multi-image prefix key domain separation, order-sensitivity & fail-closed */
    q4_visual_cache_key_t p_a, p_ab, p_ba, p_aa;
    q4_visual_cache_key_t arr_ab[2] = { ka, kb };
    q4_visual_cache_key_t arr_ba[2] = { kb, ka };
    q4_visual_cache_key_t arr_aa[2] = { ka, ka };
    q4_visual_cache_key_t arr_bad[2] = { ka, z };
    CHECK(q4_visual_cache_make_prefix_key(&ka, 1u, &p_a) == 0, "prefix key [A]");
    CHECK(memcmp(p_a.sha256, ka.sha256, 32u) != 0, "prefix key domain-separated from single image key");
    CHECK(q4_visual_cache_make_prefix_key(arr_ab, 2u, &p_ab) == 0, "prefix key [A,B]");
    CHECK(q4_visual_cache_make_prefix_key(arr_ba, 2u, &p_ba) == 0, "prefix key [B,A]");
    CHECK(q4_visual_cache_make_prefix_key(arr_aa, 2u, &p_aa) == 0, "prefix key [A,A]");
    CHECK(memcmp(p_ab.sha256, p_ba.sha256, 32u) != 0, "prefix key is order-sensitive");
    CHECK(memcmp(p_a.sha256, p_aa.sha256, 32u) != 0, "prefix key is length-sensitive");
    CHECK(q4_visual_cache_make_prefix_key(arr_bad, 2u, &k_opt) != 0 && !q4_visual_cache_key_valid(&k_opt),
          "prefix key rejects zero/invalid element fail-closed");
    CHECK(q4_visual_cache_make_prefix_key(arr_ab, 0u, &k_opt) != 0, "prefix key rejects n=0");
    CHECK(q4_visual_cache_make_prefix_key(arr_ab, Q4_VIS_MAX_TOTAL_SPANS + 1u, &k_opt) != 0,
          "prefix key rejects n>max");
}

/* ---- Test 2: Zero-copy refcounted handles, fail-closed put, eviction & batch prefix-MRU ---- */
static void test_cache_ref_and_batch_mru(void) {
    q4_visual_cache_t *c = q4_visual_cache_create(4u, 1024u * 1024u);
    CHECK(c != NULL, "cache create");

    q4_vis_encode_opts_t opts;
    q4_vis_encode_opts_default(&opts);

    q4_visual_cache_key_t keys[6];
    float raw[6][4 * 64];
    q4_vis_emb_t embs[6];
    for (int i = 0; i < 6; i++) {
        uint8_t msg[16];
        memset(msg, (uint8_t)(i + 1), sizeof(msg));
        CHECK(q4_visual_cache_make_key_checked(msg, sizeof(msg), "v.q4v", 64u, 64u, &opts, &keys[i]) == 0,
              "key i");
        make_test_emb(&embs[i], raw[i], 1u, 2u, 2u, 64u, (float)(i + 1) * 10.0f);
    }

    /* Fail-closed checks */
    q4_visual_cache_key_t z;
    memset(&z, 0, sizeof(z));
    CHECK(q4_visual_cache_put(c, &z, &embs[0]) != 0, "put rejects zero key");
    q4_vis_emb_t bad_grid = embs[0];
    bad_grid.grid_x = 3u; /* 1*2*3 = 6 != n_tokens(4) */
    CHECK(q4_visual_cache_put(c, &keys[0], &bad_grid) != 0, "put rejects grid/token mismatch");

    /* Insert [0..3] (fills capacity=4) */
    for (int i = 0; i < 4; i++) {
        CHECK(q4_visual_cache_put(c, &keys[i], &embs[i]) == 0, "put 0..3");
    }

    /* Acquire zero-copy ref to key[0], keep alive across eviction, clear, and destroy! */
    q4_visual_cache_ref_t hold_ref;
    memset(&hold_ref, 0, sizeof(hold_ref));
    CHECK(q4_visual_cache_acquire_ref(c, &keys[0], &hold_ref), "acquire_ref key[0]");
    CHECK(hold_ref.emb != NULL && hold_ref.emb->n_tokens == 4u &&
          hold_ref.emb->encode_ms == 0.0 &&
          strcmp(hold_ref.emb->backend_used, "vis-cache") == 0 &&
          fabsf(hold_ref.emb->data[0] - 10.0f) == 0.0f,
          "acquire_ref metadata and payload exact");

    /* Multi-image batch query with intra-batch dedup + miss: [0, 1, 0, 5(miss), 2] */
    q4_visual_cache_key_t qk[5] = { keys[0], keys[1], keys[0], keys[5], keys[2] };
    q4_visual_cache_ref_t qrefs[5];
    bool qhits[5] = { false, false, false, false, false };
    q4_visual_cache_batch_res_t bres;
    CHECK(q4_visual_cache_acquire_batch(c, qk, 5u, qrefs, qhits, &bres) == 0, "acquire_batch");
    CHECK(bres.total_hits == 4u && bres.prefix_hit_len == 3u && bres.unique_hits == 3u,
          "acquire_batch counts: total=4 prefix=3 unique=3");
    CHECK(qhits[0] && qhits[1] && qhits[2] && !qhits[3] && qhits[4], "acquire_batch hit mask");
    CHECK(qrefs[0].emb->data == qrefs[2].emb->data && qrefs[0].emb->data == hold_ref.emb->data,
          "acquire_batch shares zero-copy payload across deduped handles");
    for (int i = 0; i < 5; i++) q4_visual_cache_release_ref(&qrefs[i]);

    /* Deep-copy get_batch with same query */
    q4_vis_emb_t qembs[5];
    CHECK(q4_visual_cache_get_batch(c, qk, 5u, qembs, qhits, &bres) == 0, "get_batch");
    CHECK(bres.total_hits == 4u && bres.prefix_hit_len == 3u && bres.unique_hits == 3u,
          "get_batch counts exact");
    CHECK(memcmp(qembs[0].data, raw[0], 4u * 64u * sizeof(float)) == 0 &&
          memcmp(qembs[2].data, raw[0], 4u * 64u * sizeof(float)) == 0 &&
          qembs[0].data != qembs[2].data,
          "get_batch produces independent exact copies");
    for (int i = 0; i < 5; i++) q4_vis_emb_free(&qembs[i]);

    /* Prefix-MRU protection: batch query [0, 1, 2, 3] promotes in reverse so 0 is MRU head & 3 is LRU tail! */
    q4_visual_cache_key_t seq4[4] = { keys[0], keys[1], keys[2], keys[3] };
    q4_visual_cache_ref_t refs4[4];
    CHECK(q4_visual_cache_acquire_batch(c, seq4, 4u, refs4, NULL, &bres) == 0 &&
          bres.prefix_hit_len == 4u, "acquire_batch full 4-image prefix");
    for (int i = 0; i < 4; i++) q4_visual_cache_release_ref(&refs4[i]);

    /* Inserting key[4] MUST evict key[3] (tail), keeping key[0] (prefix head) warm! */
    CHECK(q4_visual_cache_put(c, &keys[4], &embs[4]) == 0, "put key[4] triggers LRU eviction");
    q4_visual_cache_ref_t probe;
    CHECK(q4_visual_cache_acquire_ref(c, &keys[0], &probe), "prefix head key[0] survived eviction");
    q4_visual_cache_release_ref(&probe);
    CHECK(!q4_visual_cache_acquire_ref(c, &keys[3], &probe), "batch tail key[3] was evicted");

    /* Evict key[0] via clear + destroy while hold_ref is STILL alive (ASan checks UAF!) */
    q4_visual_cache_clear(c);
    CHECK(fabsf(hold_ref.emb->data[0] - 10.0f) == 0.0f &&
          fabsf(hold_ref.emb->data[255] - (10.0f + 0.255f)) < 1e-6f,
          "hold_ref remains valid after cache_clear");
    q4_visual_cache_destroy(c);
    CHECK(fabsf(hold_ref.emb->data[0] - 10.0f) == 0.0f &&
          fabsf(hold_ref.emb->data[255] - (10.0f + 0.255f)) < 1e-6f,
          "hold_ref remains valid after cache_destroy");
    q4_visual_cache_release_ref(&hold_ref);
    CHECK(hold_ref.emb == NULL && hold_ref._handle == NULL, "release_ref zeroes handle");
}

/* ---- Test 3: Multithreaded TSan/ASan stress test ---- */
typedef struct {
    q4_visual_cache_t           *cache;
    const q4_visual_cache_key_t *keys;
    uint32_t                     n_keys;
    uint32_t                     tid;
    int                          errors;
} mt_arg_t;

static void *mt_worker(void *p) {
    mt_arg_t *a = (mt_arg_t *)p;
    uint32_t rng = 0x13579BDFu ^ (a->tid * 0x9E3779B9u);
    float tmp[4 * 32];
    q4_vis_emb_t ve;
    for (int it = 0; it < 400; it++) {
        uint32_t op = xorshift32(&rng) % 10u;
        uint32_t ki = xorshift32(&rng) % a->n_keys;
        if (op < 3u) {
            make_test_emb(&ve, tmp, 1u, 2u, 2u, 32u, (float)(ki + 1u));
            (void)q4_visual_cache_put(a->cache, &a->keys[ki], &ve);
        } else if (op < 6u) {
            q4_visual_cache_ref_t r;
            if (q4_visual_cache_acquire_ref(a->cache, &a->keys[ki], &r)) {
                if (fabsf(r.emb->data[0] - (float)(ki + 1u)) > 1e-5f) a->errors++;
                q4_visual_cache_release_ref(&r);
            }
        } else if (op < 8u) {
            q4_vis_emb_t out;
            if (q4_visual_cache_get(a->cache, &a->keys[ki], &out)) {
                if (fabsf(out.data[0] - (float)(ki + 1u)) > 1e-5f) a->errors++;
                q4_vis_emb_free(&out);
            }
        } else if (op == 8u) {
            q4_visual_cache_key_t bk[4] = {
                a->keys[ki], a->keys[(ki + 1u) % a->n_keys],
                a->keys[ki], a->keys[(ki + 2u) % a->n_keys]
            };
            q4_visual_cache_ref_t br[4];
            bool bh[4];
            if (q4_visual_cache_acquire_batch(a->cache, bk, 4u, br, bh, NULL) == 0) {
                for (int j = 0; j < 4; j++) {
                    if (bh[j]) {
                        uint32_t expect_k = (j == 0 || j == 2) ? ki :
                                            (j == 1 ? ((ki + 1u) % a->n_keys) : ((ki + 2u) % a->n_keys));
                        if (fabsf(br[j].emb->data[0] - (float)(expect_k + 1u)) > 1e-5f) a->errors++;
                        q4_visual_cache_release_ref(&br[j]);
                    }
                }
            }
        } else {
            if ((it & 63) == 0 && a->tid == 0u) q4_visual_cache_clear(a->cache);
            q4_visual_cache_stats_t st;
            q4_visual_cache_get_stats(a->cache, &st);
        }
    }
    return NULL;
}

static void test_cache_multithreaded_stress(void) {
    q4_visual_cache_t *c = q4_visual_cache_create(16u, 512u * 1024u);
    CHECK(c != NULL, "mt cache create");
    q4_vis_encode_opts_t opts;
    q4_vis_encode_opts_default(&opts);
    q4_visual_cache_key_t keys[48];
    for (uint32_t i = 0u; i < 48u; i++) {
        uint8_t msg[8];
        memcpy(msg, &i, 4u);
        memcpy(msg + 4u, &i, 4u);
        q4_visual_cache_make_key(msg, sizeof(msg), "mt.q4v", 64u, 64u, &opts, &keys[i]);
    }
    pthread_t th[8];
    mt_arg_t args[8];
    for (uint32_t t = 0u; t < 8u; t++) {
        args[t].cache = c;
        args[t].keys = keys;
        args[t].n_keys = 48u;
        args[t].tid = t;
        args[t].errors = 0;
        CHECK(pthread_create(&th[t], NULL, mt_worker, &args[t]) == 0, "pthread_create");
    }
    int tot_err = 0;
    for (uint32_t t = 0u; t < 8u; t++) {
        pthread_join(th[t], NULL);
        tot_err += args[t].errors;
    }
    CHECK(tot_err == 0, "mt stress 0 data corruption errors");
    q4_visual_cache_destroy(c);
}

/* ---- Test 4: Bit-exact preprocessing (bicubic, norm CHW, still/video patches) & dot OOB ---- */
static void test_vision_preprocess_and_dot_parity(void) {
    uint32_t rng = 0xCAFEBABEu;
    /* 4a. Bicubic 0-byte bit-exactness across prime/odd/aligned sizes */
    const uint32_t cases[][4] = {
        { 1, 1, 1, 1 },
        { 7, 5, 13, 11 },
        { 15, 13, 7, 9 },
        { 33, 31, 64, 32 },
        { 97, 73, 64, 64 },
        { 160, 120, 96, 64 },
        { 64, 64, 64, 64 }
    };
    int bic_bad = 0;
    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        uint32_t sw = cases[ci][0], sh = cases[ci][1], dw = cases[ci][2], dh = cases[ci][3];
        uint8_t *src = (uint8_t *)malloc((size_t)sw * sh * 3u);
        uint8_t *got = (uint8_t *)malloc((size_t)dw * dh * 3u);
        uint8_t *ref = (uint8_t *)malloc((size_t)dw * dh * 3u);
        for (size_t i = 0u; i < (size_t)sw * sh * 3u; i++) src[i] = (uint8_t)(xorshift32(&rng) & 255u);
        CHECK(q4_vis_resize_bicubic_rgb(src, sw, sh, got, dw, dh) == 0, "bicubic rc==0");
        ref_bicubic_rgb(src, sw, sh, ref, dw, dh);
        if (memcmp(got, ref, (size_t)dw * dh * 3u) != 0) bic_bad++;
        free(ref); free(got); free(src);
    }
    CHECK(bic_bad == 0, "bicubic resize 0-byte bit-exact vs scalar Keys reference");

    /* 4b. Normalize CHW 0-ULP bit-exact across tiny (<256) and large (>=256 LUT) planes */
    const uint32_t ncases[][2] = { {3, 2}, {17, 13}, {33, 17}, {64, 64} };
    const float mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
    const float stdv[3] = { 0.26862954f, 0.26130258f, 0.27577711f };
    float max_norm_err = 0.0f;
    for (size_t ci = 0u; ci < sizeof(ncases) / sizeof(ncases[0]); ci++) {
        uint32_t w = ncases[ci][0], h = ncases[ci][1];
        size_t plane = (size_t)w * h;
        uint8_t *rgb = (uint8_t *)malloc(plane * 3u);
        float *chw = (float *)malloc(plane * 3u * sizeof(float));
        for (size_t i = 0u; i < plane * 3u; i++) rgb[i] = (uint8_t)(xorshift32(&rng) & 255u);
        q4_vis_normalize_chw(rgb, w, h, mean, stdv, chw);
        const float inv255 = 1.0f / 255.0f;
        const float invs[3] = { 1.0f / stdv[0], 1.0f / stdv[1], 1.0f / stdv[2] };
        for (size_t i = 0u; i < plane; i++) {
            float r0 = ((float)rgb[3u * i + 0u] * inv255 - mean[0]) * invs[0];
            float g0 = ((float)rgb[3u * i + 1u] * inv255 - mean[1]) * invs[1];
            float b0 = ((float)rgb[3u * i + 2u] * inv255 - mean[2]) * invs[2];
            float er = fabsf(chw[i] - r0);
            float eg = fabsf(chw[plane + i] - g0);
            float eb = fabsf(chw[2u * plane + i] - b0);
            if (er > max_norm_err) max_norm_err = er;
            if (eg > max_norm_err) max_norm_err = eg;
            if (eb > max_norm_err) max_norm_err = eb;
        }
        free(chw); free(rgb);
    }
    CHECK(max_norm_err == 0.0f, "q4_vis_normalize_chw 0.0f (0-ULP) exact");

    /* 4c. Same-size & resized still/video patch prep 0-ULP parity */
    char q4v_path[128];
    snprintf(q4v_path, sizeof(q4v_path), "/tmp/test_v41_prep_%ld.q4v", (long)getpid());
    CHECK(write_minimal_q4v(q4v_path, 0u) == 0, "write minimal q4v for patch prep");
    q4_vis_encode_opts_t opts;
    q4_vis_encode_opts_default(&opts);
    opts.override_min_pixels = true;
    opts.min_pixels = 0u;
    opts.max_pixels = 1048576u;
    opts.vid_max_pixels = 1048576u;

    /* Still same-size 64x64 (zero-copy bypass path!) */
    {
        const uint32_t w = 64u, h = 64u;
        uint8_t *rgb = (uint8_t *)malloc((size_t)w * h * 3u);
        for (size_t i = 0u; i < (size_t)w * h * 3u; i++) rgb[i] = (uint8_t)(xorshift32(&rng) & 255u);
        q4_vis_patches_t sp;
        CHECK(q4_vis_prepare_still_patches(q4v_path, rgb, w, h, &opts, &sp) == 0,
              "still prepare same-size 64x64");
        CHECK(sp.n_patches == 16u && sp.patch_dim == 768u && sp.resized_w == 64u && sp.resized_h == 64u,
              "still 64x64 dims");
        float *chw = (float *)malloc((size_t)w * h * 3u * sizeof(float));
        const float m5[3] = { 0.5f, 0.5f, 0.5f };
        q4_vis_normalize_chw(rgb, w, h, m5, m5, chw);
        float max_e = 0.0f;
        for (uint32_t t = 0u; t < sp.n_patches; t++) {
            uint32_t tx = 0u, ty = 0u;
            q4_vis_patch_xy(t, sp.nx, &tx, &ty);
            const float *got = sp.patches + (size_t)t * 768u;
            for (uint32_t c = 0u; c < 3u; c++) {
                for (uint32_t py = 0u; py < 16u; py++) {
                    for (uint32_t px = 0u; px < 16u; px++) {
                        float refv = chw[((size_t)c * h + ty * 16u + py) * w + tx * 16u + px];
                        float e = fabsf(got[c * 256u + py * 16u + px] - refv);
                        if (e > max_e) max_e = e;
                    }
                }
            }
        }
        CHECK(max_e == 0.0f, "still same-size zero-copy patches 0.0f exact");
        free(chw);
        q4_vis_patches_free(&sp);
        free(rgb);
    }

    /* Video 3 frames (odd count -> duplicates last) 80x64 -> resized 64x64 (cached bicubic + fused 2-frame norm!) */
    {
        const uint32_t w = 80u, h = 64u;
        q4_vis_image_t fr[3];
        for (int f = 0; f < 3; f++) {
            fr[f].w = w; fr[f].h = h;
            fr[f].rgb = (uint8_t *)malloc((size_t)w * h * 3u);
            for (size_t i = 0u; i < (size_t)w * h * 3u; i++) {
                fr[f].rgb[i] = (uint8_t)(xorshift32(&rng) & 255u);
            }
        }
        q4_vis_patches_t vp;
        CHECK(q4_vis_prepare_video_patches(q4v_path, fr, 3u, &opts, &vp) == 0,
              "video prepare 3 frames 80x64");
        CHECK(vp.grid_t == 2u && vp.patch_dim == 1536u && vp.n_patches == vp.grid_t * vp.pw * vp.ph,
              "video dims exact");

        /* Reference: explicit bicubic + q4_vis_normalize_chw + gather */
        const uint32_t rw = vp.resized_w, rh = vp.resized_h;
        uint8_t *r0 = (uint8_t *)malloc((size_t)rw * rh * 3u);
        uint8_t *r1 = (uint8_t *)malloc((size_t)rw * rh * 3u);
        float *c0 = (float *)malloc((size_t)rw * rh * 3u * sizeof(float));
        float *c1 = (float *)malloc((size_t)rw * rh * 3u * sizeof(float));
        const float m5[3] = { 0.5f, 0.5f, 0.5f };
        float max_e = 0.0f;
        const uint32_t N_sp = vp.pw * vp.ph;
        for (uint32_t ti = 0u; ti < vp.grid_t; ti++) {
            uint32_t i0 = ti * 2u;
            uint32_t i1 = (i0 + 1u < 3u) ? (i0 + 1u) : 2u;
            ref_bicubic_rgb(fr[i0].rgb, w, h, r0, rw, rh);
            ref_bicubic_rgb(fr[i1].rgb, w, h, r1, rw, rh);
            q4_vis_normalize_chw(r0, rw, rh, m5, m5, c0);
            q4_vis_normalize_chw(r1, rw, rh, m5, m5, c1);
            for (uint32_t ts = 0u; ts < N_sp; ts++) {
                uint32_t tx = 0u, ty = 0u;
                q4_vis_patch_xy(ts, vp.nx, &tx, &ty);
                const float *got = vp.patches + (size_t)(ti * N_sp + ts) * 1536u;
                for (uint32_t c = 0u; c < 3u; c++) {
                    for (uint32_t py = 0u; py < 16u; py++) {
                        for (uint32_t px = 0u; px < 16u; px++) {
                            size_t off = ((size_t)c * rh + ty * 16u + py) * rw + tx * 16u + px;
                            float e0 = fabsf(got[(c * 2u + 0u) * 256u + py * 16u + px] - c0[off]);
                            float e1 = fabsf(got[(c * 2u + 1u) * 256u + py * 16u + px] - c1[off]);
                            if (e0 > max_e) max_e = e0;
                            if (e1 > max_e) max_e = e1;
                        }
                    }
                }
            }
        }
        CHECK(max_e == 0.0f, "fused video 2-frame patch prep 0.0f exact vs scalar reference");
        free(c1); free(c0); free(r1); free(r0);
        q4_vis_patches_free(&vp);
        for (int f = 0; f < 3; f++) free(fr[f].rgb);
    }
    unlink(q4v_path);

    /* 4d. Tight-buffer ASan OOB + parity check for q4_vis_dot_row_f32 (Q8_0 & Q8_ROW) */
    const uint32_t ks[] = { 1u, 4u, 7u, 8u, 12u, 16u, 28u, 32u, 36u, 48u, 60u, 64u, 72u, 1152u, 4304u };
    float max_dot_err = 0.0f;
    for (size_t ki = 0u; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
        uint32_t K = ks[ki];
        float *x = (float *)malloc((size_t)K * sizeof(float));
        for (uint32_t k = 0u; k < K; k++) x[k] = ((float)(int32_t)(xorshift32(&rng) % 2001u) - 1000.0f) * 0.002f;

        /* Q8_0 tight exact allocation */
        uint32_t nb = (K + 31u) / 32u;
        q4_vis_q8_0_block_t *q8 = (q4_vis_q8_0_block_t *)calloc((size_t)nb, sizeof(*q8));
        double ref_q8 = 0.0;
        for (uint32_t b = 0u; b < nb; b++) {
            float d = 0.01f * (float)((b % 7u) + 1u);
            q8[b].d = f32_to_f16_ref(d);
            float df = f16_to_f32_ref(q8[b].d);
            uint32_t rem = (b * 32u + 32u <= K) ? 32u : (K - b * 32u);
            for (uint32_t j = 0u; j < rem; j++) {
                int8_t q = (int8_t)((int32_t)(xorshift32(&rng) % 255u) - 127);
                q8[b].qs[j] = q;
                ref_q8 += (double)df * (double)q * (double)x[b * 32u + j];
            }
        }
        float got_q8 = q4_vis_dot_row_f32(Q4_VDT_Q8_0, q8, x, K);
        float err_q8 = fabsf(got_q8 - (float)ref_q8);
        if (err_q8 > max_dot_err) max_dot_err = err_q8;
        free(q8);

        /* Q8_ROW tight exact allocation (4 + K bytes — zero trailing slack for ASan!) */
        uint8_t *qr = (uint8_t *)malloc((size_t)(4u + K));
        float dr = 0.017f;
        memcpy(qr, &dr, 4u);
        double ref_qr = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            int8_t q = (int8_t)((int32_t)(xorshift32(&rng) % 255u) - 127);
            qr[4u + k] = (uint8_t)q;
            ref_qr += (double)dr * (double)q * (double)x[k];
        }
        float got_qr = q4_vis_dot_row_f32(Q4_VDT_Q8_ROW, qr, x, K);
        float err_qr = fabsf(got_qr - (float)ref_qr);
        if (err_qr > max_dot_err) max_dot_err = err_qr;
        free(qr);
        free(x);
    }
    CHECK(max_dot_err < 1e-3f, "q4_vis_dot_row_f32 Q8_0/Q8_ROW tight-buffer parity & 0 OOB");
}

int main(void) {
    test_cache_keying_and_file_identity();
    test_cache_ref_and_batch_mru();
    test_cache_multithreaded_stress();
    test_vision_preprocess_and_dot_parity();
    printf("V41 VISION CACHE TEST SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
