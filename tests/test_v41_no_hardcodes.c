/* SPDX-License-Identifier: Apache-2.0
 *
 * test_v41_no_hardcodes.c — Unit & regression verification for v4.1 engine
 *                           hardcode remediation ([C-1..C-3], [H-1..H-8]).
 *
 * MUST be compiled WITHOUT -DQ4_ENABLE_TEST_MOCKS so it directly exercises
 * production fail-closed behavior and verifies zero leaked demo/tmp strings.
 */

#ifdef Q4_ENABLE_TEST_MOCKS
#error "test_v41_no_hardcodes.c must be compiled WITHOUT Q4_ENABLE_TEST_MOCKS"
#endif

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "q4_runtime.h"
#include "kv_spill.h"
#include "q4_kv_streamer.h"
#include "q4_flashadapter_kv.h"
#include "q4_spec_wave_host.h"
#include "dsp/q4_spec_wave.h"
#include "src_img/q4_img_runtime.h"
#include "src_reflex/q4_reflex.h"
#include "src_audio/q4_audio_format.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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

/* =========================================================================
 * Helper: scan binary bytes for runtime-assembled forbidden substrings
 *         (assembled dynamically so this test's own .rodata stays clean)
 * ========================================================================= */
static size_t count_needle_in_file(const char *path, const char *needle) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return (size_t)-1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return (size_t)-1; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return (size_t)-1; }
    rewind(fp);

    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return (size_t)-1; }
    size_t nr = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    if (nr != (size_t)sz) { free(buf); return (size_t)-1; }

    const size_t nlen = strlen(needle);
    size_t hits = 0u;
    if (nlen > 0u && nr >= nlen) {
        for (size_t i = 0u; i + nlen <= nr; i++) {
            if (buf[i] == (uint8_t)needle[0] && memcmp(buf + i, needle, nlen) == 0) {
                hits++;
            }
        }
    }
    free(buf);
    return hits;
}

static bool has_all_distinct_nonzero_u64(const uint64_t *vals, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        if (vals[i] == 0ULL) return false;
        for (size_t j = i + 1u; j < n; j++) {
            if (vals[i] == vals[j]) return false;
        }
    }
    return true;
}

/* =========================================================================
 * Test 1 [C-2]: Production build has 0 kDemoMsg / /data/local/tmp / courtyard
 *               strings and fails closed on forward & all speculative drafters
 * ========================================================================= */
static void test_c2_production_fail_closed(void) {
    printf("[test] 1. [C-2] Production fail-closed draft/forward & zero demo/tmp strings...\n");

    q4_engine_config_t cfg;
    q4_engine_config_default(&cfg);
    cfg.cpu_ref_mode = true;
    cfg.max_context  = 1024u;
    q4_engine_t *eng = q4_engine_open(&cfg);
    CHECK(eng != NULL, "q4_engine_open succeeds without DSP in non-mock build");
    if (!eng) return;

    const q4_hw_info_t *hw = q4_engine_hw_info(eng);
    const uint32_t vocab = (hw && hw->vocab_size > 0u) ? hw->vocab_size : 1024u;
    float *logits = (float *)calloc((size_t)vocab, sizeof(float));
    CHECK(logits != NULL, "alloc logits scratch");

    int32_t tok = 42;
    int32_t sel_toks[8] = {0};
    int32_t tok2[8] = {0};
    float   sel_probs[8] = {0.0f};
    float   p2[8] = {0.0f};
    float   conf_probs[8] = {0.0f};
    bool    flag_out = true;
    q4_spec_tree_t tree;
    memset(&tree, 0, sizeof(tree));

    if (logits) {
        CHECK(q4_engine_forward(eng, &tok, 1u, 0u, NULL, 0u, false, false, logits) < 0,
              "q4_engine_forward fails closed (-1) without DSP in production build");
        CHECK(q4_engine_mtp_draft(eng, tok, 0u, 0u, logits) < 0,
              "q4_engine_mtp_draft fails closed (-1) without DSP in production build");
        CHECK(q4_engine_dflash2_draft_ex(eng, tok, 0u, 4u, NULL, sel_toks, sel_probs) < 0,
              "q4_engine_dflash2_draft_ex fails closed (-1) without DSP in production build");
        CHECK(q4_engine_dflash2_draft_dual_anchor(eng, tok, 43, 0u, 4u, NULL, sel_toks, sel_probs) < 0,
              "q4_engine_dflash2_draft_dual_anchor fails closed (-1) without DSP in production build");
        CHECK(q4_engine_dfly2_draft(eng, tok, 0u, 4u, 256u, sel_toks, sel_probs, conf_probs, &flag_out) < 0,
              "q4_engine_dfly2_draft fails closed (-1) without DSP in production build");
        CHECK(q4_engine_dflash2_draft_top2(eng, tok, 0u, 4u, sel_toks, tok2, sel_probs, p2, &flag_out) < 0,
              "q4_engine_dflash2_draft_top2 fails closed (-1) without DSP in production build");
        CHECK(q4_engine_dflash2_draft_astra(eng, tok, 0u, 4u, &tree, &flag_out) < 0,
              "q4_engine_dflash2_draft_astra fails closed (-1) without DSP in production build");
    }

    free(logits);
    q4_engine_close(eng);

    /* Dynamically construct forbidden strings so they never appear literally in .rodata */
    char needle_demo[64];
    snprintf(needle_demo, sizeof(needle_demo), "%s%s%s", "CPU-ref ", "verification ", "reply");
    char needle_tmp[32];
    snprintf(needle_tmp, sizeof(needle_tmp), "/%s/%s/%s", "data", "local", "tmp");
    char needle_court[48];
    snprintf(needle_court, sizeof(needle_court), "%s %s %s", "sunlit", "stone", "courtyard");

    size_t hits_demo  = count_needle_in_file("/proc/self/exe", needle_demo);
    size_t hits_tmp   = count_needle_in_file("/proc/self/exe", needle_tmp);
    size_t hits_court = count_needle_in_file("/proc/self/exe", needle_court);
    CHECK(hits_demo == 0u,  "production test binary contains 0 kDemoMsg verification reply strings");
    CHECK(hits_tmp == 0u,   "production test binary contains 0 world-tmp path strings");
    CHECK(hits_court == 0u, "production test binary contains 0 hardcoded courtyard prompt strings");
}

/* =========================================================================
 * Test 2 [H-1/H-2/H-7]: Live OS entropy on seed==0; deterministic non-zero seed
 * ========================================================================= */
static void test_h1_h2_h7_live_entropy_seeds(void) {
    printf("[test] 2. [H-1/H-2/H-7] Live OS entropy on seed==0 vs deterministic explicit seed...\n");

    uint64_t img_s[16], rf_s[16], aud_s[16], wave_s[8];
    for (size_t i = 0u; i < 16u; i++) {
        img_s[i] = q4_img_resolve_seed((i & 1u) ? -1LL : 0LL);
        rf_s[i]  = q4_reflex_resolve_seed(0ULL);
        aud_s[i] = q4_aud_resolve_seed(0ULL);
    }
    CHECK(has_all_distinct_nonzero_u64(img_s, 16u), "q4_img_resolve_seed(<=0) yields 16 distinct non-zero seeds");
    CHECK(has_all_distinct_nonzero_u64(rf_s, 16u),  "q4_reflex_resolve_seed(0) yields 16 distinct non-zero seeds");
    CHECK(has_all_distinct_nonzero_u64(aud_s, 16u), "q4_aud_resolve_seed(0) yields 16 distinct non-zero seeds");

    CHECK(q4_img_resolve_seed(42LL) == 42ULL && q4_img_resolve_seed(42LL) == 42ULL,
          "q4_img_resolve_seed(>0) is 100% deterministic");
    CHECK(q4_reflex_resolve_seed(0xCAFEBABEULL) == 0xCAFEBABEULL,
          "q4_reflex_resolve_seed(!=0) is 100% deterministic");
    CHECK(q4_aud_resolve_seed(1337ULL) == 1337ULL,
          "q4_aud_resolve_seed(!=0) is 100% deterministic");

    q4_reflex_sample_cfg_t rscfg;
    q4_reflex_sample_cfg_default(&rscfg);
    CHECK(rscfg.seed == 0ULL, "q4_reflex_sample_cfg_default sets seed=0 (OS entropy default)");

    q4_wave_sample_cfg_t wscfg;
    q4_wave_sample_cfg_default(&wscfg, 248320u);
    CHECK(wscfg.base_seed == 0ULL, "q4_wave_sample_cfg_default sets base_seed=0 (OS entropy default)");

    q4_wave_host_ctx_t wctx;
    CHECK(q4_wave_host_init(&wctx, 248320u, true, 1.0f) == Q4_WAVE_OK, "q4_wave_host_init succeeds");
    q4_wave_shm_t *shm = (q4_wave_shm_t *)calloc(1u, sizeof(*shm));
    CHECK(shm != NULL, "alloc q4_wave_shm_t");
    if (shm) {
        for (size_t i = 0u; i < 8u; i++) {
            CHECK(q4_wave_host_prepare_wave(&wctx, shm, 100, (uint32_t)i, 4u, 32u, 0ULL) == Q4_WAVE_OK,
                  "q4_wave_host_prepare_wave(seed=0) succeeds");
            wave_s[i] = shm->sample_cfg.base_seed;
        }
        CHECK(has_all_distinct_nonzero_u64(wave_s, 8u),
              "q4_wave_host_prepare_wave(seed=0) draws 8 distinct non-zero OS entropy seeds");

        CHECK(q4_wave_host_prepare_wave(&wctx, shm, 100, 0u, 4u, 32u, 0x13579BDFULL) == Q4_WAVE_OK &&
              shm->sample_cfg.base_seed == 0x13579BDFULL,
              "q4_wave_host_prepare_wave(explicit non-zero seed) preserves deterministic seed");
        free(shm);
    }
}

/* =========================================================================
 * Helper: build minimal valid Ming-Image-0.2 .q4img container for empty-prompt test
 * ========================================================================= */
static int write_minimal_ming_dit(const char *path) {
    /* q4_img_ming_dit_file_valid requires arch=MING_IMAGE_02, hidden=3840, in_ch=16,
     * n_single_layers=1 -> min_tensors = 13 + 22 + 26 + 13 = 74. */
    const uint32_t n_tensors = 74u;
    const size_t   bytes_per_tensor = 64u;
    const uint64_t tbl_off  = 4096ULL;
    const uint64_t tbl_sz   = (uint64_t)n_tensors * (uint64_t)sizeof(q4_img_tensor_desc_t);
    const uint64_t data_off = (tbl_off + tbl_sz + 4095ULL) & ~4095ULL;
    const uint64_t stride   = 4096ULL;
    const uint64_t total_b  = data_off + (uint64_t)n_tensors * stride;

    uint8_t *img = (uint8_t *)calloc(1u, (size_t)total_b);
    if (!img) return -1;

    q4_img_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic            = Q4_MAGIC_IMG;
    hdr.version          = Q4_IMG_FMT_VERSION;
    hdr.header_bytes     = (uint32_t)sizeof(q4_img_header_t);
    hdr.arch_id          = (uint32_t)Q4_IMG_ARCH_MING_IMAGE_02;
    hdr.component_kind   = (uint32_t)Q4_IMG_COMP_DIT;
    hdr.flags            = Q4_IMG_FLAG_COMMERCIAL_OK | Q4_IMG_FLAG_HDR_AUTH_SHA256;
    hdr.hidden_size      = 3840u;
    hdr.mlp_dim          = 10240u;
    hdr.n_double_layers  = 0u;
    hdr.n_single_layers  = 1u;
    hdr.n_heads          = 30u;
    hdr.n_kv_heads       = 30u;
    hdr.head_dim         = 128u;
    hdr.in_channels      = 16u;
    hdr.txt_dim          = 2048u;
    hdr.n_rope_axes      = 3u;
    hdr.rope_axes_dims[0] = 32u;
    hdr.rope_axes_dims[1] = 48u;
    hdr.rope_axes_dims[2] = 48u;
    hdr.rope_theta       = 256.0f;
    hdr.norm_eps         = 1e-6f;
    hdr.default_steps    = 4u;
    hdr.default_cfg      = 1.0f;
    hdr.flow_base_shift  = 6.0f;
    hdr.tensor_table_off = tbl_off;
    hdr.tensor_count     = n_tensors;
    hdr.data_off         = data_off;
    hdr.total_file_bytes = total_b;
    snprintf(hdr.license_spdx, sizeof(hdr.license_spdx), "MIT");
    snprintf(hdr.quant_profile, sizeof(hdr.quant_profile), "unit-test-v41");

    q4_img_tensor_desc_t *descs = (q4_img_tensor_desc_t *)(img + tbl_off);
    for (uint32_t i = 0u; i < n_tensors; i++) {
        descs[i].role_id     = (uint32_t)Q4_IMG_ROLE_SGL_LINEAR1;
        descs[i].block_id    = (int16_t)i;
        descs[i].qtype       = Q4_QT_HVX_Q8_G64;
        descs[i].layout_mode = Q4_LAYOUT_HVX_TILE32;
        descs[i].dims[0]     = 64u;
        descs[i].dims[1]     = 64u;
        descs[i].file_offset = data_off + (uint64_t)i * stride;
        descs[i].byte_size   = (uint64_t)bytes_per_tensor;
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

/* =========================================================================
 * Test 3 [H-1]: Empty / NULL image prompt fails cleanly with Q4_IMG_ERR_ARG
 * ========================================================================= */
static void test_h1_empty_image_prompt_fails_closed(void) {
    printf("[test] 3. [H-1] Empty / NULL image prompt fails closed (no silent courtyard)...\n");

    char tdir[] = "/tmp/q4_v41_img_XXXXXX";
    CHECK(mkdtemp(tdir) != NULL, "mkdtemp for image prompt test");

    char dit_path[512], out_png[512];
    snprintf(dit_path, sizeof(dit_path), "%s/ming_min.q4img", tdir);
    snprintf(out_png,  sizeof(out_png),  "%s/out.png", tdir);
    CHECK(write_minimal_ming_dit(dit_path) == 0, "write minimal valid Ming .q4img");

    q4_img_open_cfg_t ocfg;
    q4_img_open_cfg_default(&ocfg);
    ocfg.dit_path      = dit_path;
    ocfg.verify_sha256 = true;
    ocfg.allow_byom    = false;
    ocfg.force_cpu_ref = true;

    q4_img_engine_t *eng = NULL;
    char err[256] = {0};
    int orc = q4_img_engine_open(&ocfg, &eng, err, sizeof(err));
    CHECK(orc == Q4_IMG_OK && eng != NULL, "q4_img_engine_open succeeds on minimal Ming .q4img");

    if (eng) {
        q4_img_gen_req_t req;
        memset(&req, 0, sizeof(req));
        req.width        = 256u;
        req.height       = 256u;
        req.steps        = 1u;
        req.out_png_path = out_png;

        q4_img_gen_stats_t stats;
        memset(&stats, 0, sizeof(stats));

        req.prompt = NULL;
        CHECK(q4_img_engine_generate(eng, &req, &stats) == Q4_IMG_ERR_ARG,
              "q4_img_engine_generate(prompt=NULL) returns Q4_IMG_ERR_ARG");

        req.prompt = "";
        CHECK(q4_img_engine_generate(eng, &req, &stats) == Q4_IMG_ERR_ARG,
              "q4_img_engine_generate(prompt=\"\") returns Q4_IMG_ERR_ARG");

        struct stat st;
        CHECK(lstat(out_png, &st) != 0 && errno == ENOENT,
              "empty/NULL prompt does not write any output image file");

        q4_img_engine_close(eng);
    }

    unlink(out_png);
    unlink(dit_path);
    rmdir(tdir);
}

/* =========================================================================
 * Test 4 [C-3]: Safe temp files (O_NOFOLLOW | O_EXCL, 0600, HARMONY_CACHE_DIR)
 * ========================================================================= */
static bool check_file_equals(const char *path, const char *expected) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    char buf[64];
    size_t nr = fread(buf, 1u, sizeof(buf) - 1u, fp);
    fclose(fp);
    buf[nr] = '\0';
    return strcmp(buf, expected) == 0;
}

static void test_c3_safe_temp_files(void) {
    printf("[test] 4. [C-3] Safe O_NOFOLLOW|O_EXCL temp files, 0600 perms & symlink rejection...\n");

    char tdir[] = "/tmp/q4_v41_tmp_XXXXXX";
    CHECK(mkdtemp(tdir) != NULL, "mkdtemp for temp-file security test");

    char victim[512], sym_kv[512], sym_kvs[512], sym_fa[512], auto_dir[512];
    snprintf(victim,   sizeof(victim),   "%s/victim.txt", tdir);
    snprintf(sym_kv,   sizeof(sym_kv),   "%s/sym_kv.bin", tdir);
    snprintf(sym_kvs,  sizeof(sym_kvs),  "%s/sym_kvs.bin", tdir);
    snprintf(sym_fa,   sizeof(sym_fa),   "%s/sym_fa.bin", tdir);
    snprintf(auto_dir, sizeof(auto_dir), "%s/cache_dir", tdir);

    CHECK(mkdir(auto_dir, 0700) == 0, "create private HARMONY_CACHE_DIR");
    {
        FILE *vf = fopen(victim, "wb");
        CHECK(vf != NULL, "create symlink victim sentinel file");
        if (vf) {
            fputs("DO_NOT_CLOBBER", vf);
            fclose(vf);
        }
    }
    CHECK(symlink(victim, sym_kv) == 0,  "create symlink for kv_spill");
    CHECK(symlink(victim, sym_kvs) == 0, "create symlink for q4_kv_streamer");
    CHECK(symlink(victim, sym_fa) == 0,  "create symlink for q4_flashadapter_kv");

    /* 4a: kv_spill rejects symlink spill_path and leaves victim intact */
    {
        q4_kv_cache_t *kv = q4_kv_create(1u, 256u, 64u, Q4_KV_FMT_K8V4_G64, sym_kv);
        CHECK(kv != NULL, "q4_kv_create with symlink path (lazy open)");
        if (kv) {
            uint8_t k_buf[64u * 512u];
            uint8_t v_buf[64u * 256u];
            uint8_t s_buf[64u * 32u];
            memset(k_buf, 0x11, sizeof(k_buf));
            memset(v_buf, 0x22, sizeof(v_buf));
            memset(s_buf, 0x33, sizeof(s_buf));
            int rc = q4_kv_put_page_planar(kv, 0u, 0u, k_buf, v_buf, s_buf, 64u, true);
            CHECK(rc != 0, "q4_kv_spill rejects symlink path without following");
            CHECK(check_file_equals(victim, "DO_NOT_CLOBBER"), "kv_spill did not clobber symlink target");
            q4_kv_destroy(kv);
        }
    }

    /* 4b: q4_kv_streamer rejects symlink backing_path and leaves victim intact */
    {
        q4_kv_streamer_config_t kscfg;
        q4_kv_streamer_config_default(&kscfg);
        kscfg.backing_path = sym_kvs;
        kscfg.n_qsa_layers = 1u;
        kscfg.max_ctx      = 256u;
        kscfg.n_workers    = 1u;
        kscfg.use_o_direct = false;
        kscfg.unlink_on_open = false;
        q4_kv_streamer_t *ks = q4_kv_streamer_create(&kscfg);
        CHECK(ks != NULL, "q4_kv_streamer_create with symlink path (lazy open)");
        if (ks) {
            uint8_t blk[8u * 800u];
            memset(blk, 0x5A, sizeof(blk));
            int rc = q4_kv_streamer_write_block(ks, 0u, 0u, blk, 8u);
            CHECK(rc != 0, "q4_kv_streamer rejects symlink backing_path without following");
            CHECK(check_file_equals(victim, "DO_NOT_CLOBBER"), "q4_kv_streamer did not clobber symlink target");
            q4_kv_streamer_destroy(ks);
        }
    }

    /* 4c: q4_flashadapter_kv rejects symlink spill_path and leaves victim intact */
    {
        q4_fa_config_t facfg;
        q4_fa_config_default(&facfg);
        facfg.n_qsa_layers        = 1u;
        facfg.active_ring_layers  = 1u;
        facfg.max_ctx_toks        = 256u;
        facfg.min_spill_ctx_toks  = 8u;
        facfg.enable_spill        = true;
        facfg.use_o_direct        = false;
        facfg.unlink_on_open      = false;
        facfg.spill_path          = sym_fa;
        facfg.n_io_workers        = 1u;
        q4_flashadapter_kv_t *fa = q4_fa_create(&facfg);
        CHECK(fa != NULL, "q4_fa_create with symlink spill_path (lazy open)");
        if (fa) {
            float k[512], v[512], idx_k[128];
            for (int i = 0; i < 512; i++) { k[i] = 0.01f * (float)(i & 15); v[i] = -0.02f * (float)(i & 7); }
            for (int i = 0; i < 128; i++) idx_k[i] = 0.05f;
            int spill_rc = 0;
            for (uint32_t pos = 0u; pos < 16u; pos++) {
                int rc = q4_fa_ingest_token(fa, 0u, pos, k, v, idx_k);
                if (rc != 0) { spill_rc = rc; break; }
            }
            CHECK(spill_rc != 0, "q4_flashadapter_kv rejects symlink spill_path without following");
            CHECK(check_file_equals(victim, "DO_NOT_CLOBBER"), "q4_flashadapter_kv did not clobber symlink target");
            q4_fa_destroy(fa);
        }
    }

    /* 4d: Auto-created spill file honors HARMONY_CACHE_DIR, uses 0600 perms & random hex name */
    {
        const char *old_hcd = getenv("HARMONY_CACHE_DIR");
        char saved_hcd[512];
        bool had_old = (old_hcd != NULL);
        if (had_old) snprintf(saved_hcd, sizeof(saved_hcd), "%s", old_hcd);
        setenv("HARMONY_CACHE_DIR", auto_dir, 1);

        q4_kv_cache_t *kv = q4_kv_create(1u, 256u, 64u, Q4_KV_FMT_K8V4_G64, NULL);
        CHECK(kv != NULL, "q4_kv_create(spill_path=NULL) succeeds with HARMONY_CACHE_DIR");
        if (kv) {
            q4_kv_set_unlink_on_open(kv, false);
            uint8_t k_buf[64u * 512u];
            uint8_t v_buf[64u * 256u];
            uint8_t s_buf[64u * 32u];
            memset(k_buf, 0x41, sizeof(k_buf));
            memset(v_buf, 0x42, sizeof(v_buf));
            memset(s_buf, 0x43, sizeof(s_buf));
            CHECK(q4_kv_put_page_planar(kv, 0u, 0u, k_buf, v_buf, s_buf, 64u, true) == 0,
                  "auto-created kv spill writes cleanly into HARMONY_CACHE_DIR");

            DIR *dp = opendir(auto_dir);
            int found = 0;
            bool mode_0600 = false;
            bool non_pid_name = false;
            char predictable[64];
            snprintf(predictable, sizeof(predictable), "q4_kv_spill_%ld.bin", (long)getpid());
            if (dp) {
                struct dirent *de;
                while ((de = readdir(dp)) != NULL) {
                    if (de->d_name[0] == '.') continue;
                    found++;
                    char full[768];
                    snprintf(full, sizeof(full), "%s/%s", auto_dir, de->d_name);
                    struct stat st;
                    if (lstat(full, &st) == 0) {
                        mode_0600 = S_ISREG(st.st_mode) && ((st.st_mode & 0777) == 0600);
                    }
                    non_pid_name = (strncmp(de->d_name, "q4_kv_spill_", 12u) == 0 &&
                                    strcmp(de->d_name, predictable) != 0 &&
                                    strlen(de->d_name) == 12u + 16u + 4u);
                }
                closedir(dp);
            }
            CHECK(found == 1,     "exactly 1 spill file created inside HARMONY_CACHE_DIR");
            CHECK(mode_0600,      "auto-created spill file has strict 0600 permissions");
            CHECK(non_pid_name,   "auto-created spill filename uses 64-bit random hex suffix (not predictable PID)");
            q4_kv_destroy(kv);
        }

        if (had_old) setenv("HARMONY_CACHE_DIR", saved_hcd, 1);
        else unsetenv("HARMONY_CACHE_DIR");
    }

    unlink(sym_kv);
    unlink(sym_kvs);
    unlink(sym_fa);
    unlink(victim);
    rmdir(auto_dir);
    rmdir(tdir);
}

/* =========================================================================
 * Test 5 [H-6]: Dynamic frequency-based core ranking across heterogenous SoCs
 * ========================================================================= */
static void test_h6_dynamic_core_freq_topology(void) {
    printf("[test] 5. [H-6] Dynamic core-frequency ranking across 4L+3B+1P, 4L+4B & 2P+6Perf...\n");

    /* 5a: 4L + 3B + 1P (Snapdragon 8 Gen 2 / Dimensity / Exynos style) */
    {
        const uint64_t freqs[8] = {
            1800000ULL, 1800000ULL, 1800000ULL, 1800000ULL, /* 4 LITTLE */
            2800000ULL, 2800000ULL, 2800000ULL,             /* 3 Big */
            3300000ULL                                       /* 1 Prime */
        };
        q4_tier2_cpu_topo_t topo;
        q4_tier2_rank_cpu_topology(freqs, 8u, 4u, &topo);
        CHECK(topo.n_pool == 4u, "4L+3B+1P: pool has 4 workers");
        CHECK(topo.pool_cpus[0] == 7u && topo.pool_cpus[1] == 6u &&
              topo.pool_cpus[2] == 5u && topo.pool_cpus[3] == 4u,
              "4L+3B+1P: pins strictly Prime+Big {7,6,5,4} and ZERO LITTLE cores [0..3]");

        uint32_t prev_end = 0u, rows[4] = {0};
        bool aligned = true, contiguous = true;
        for (uint32_t w = 0u; w < 4u; w++) {
            uint32_t r0 = 0u, r1 = 0u;
            q4_tier2_compute_row_range(&topo, 2048u, w, 4u, &r0, &r1);
            if (r0 != prev_end) contiguous = false;
            if ((r0 & 31u) != 0u || (r1 & 31u) != 0u || r1 <= r0) aligned = false;
            rows[w] = r1 - r0;
            prev_end = r1;
        }
        CHECK(contiguous && aligned && prev_end == 2048u,
              "4L+3B+1P: tile-aligned exact partition of 2048 rows");
        CHECK(rows[0] > rows[1] && rows[0] > rows[2] && rows[0] > rows[3],
              "4L+3B+1P: Prime core (3.3 GHz) receives strictly more rows than Big cores (2.8 GHz)");
    }

    /* 5b: 4L + 4B */
    {
        const uint64_t freqs[8] = {
            1800000ULL, 1800000ULL, 1800000ULL, 1800000ULL,
            2600000ULL, 2600000ULL, 2600000ULL, 2600000ULL
        };
        q4_tier2_cpu_topo_t topo;
        q4_tier2_rank_cpu_topology(freqs, 8u, 4u, &topo);
        CHECK(topo.n_pool == 4u &&
              topo.pool_cpus[0] == 7u && topo.pool_cpus[1] == 6u &&
              topo.pool_cpus[2] == 5u && topo.pool_cpus[3] == 4u,
              "4L+4B: pins strictly Big cores {7,6,5,4} (ZERO LITTLE cores)");
        uint32_t r0 = 0u, r1 = 0u;
        q4_tier2_compute_row_range(&topo, 2048u, 0u, 4u, &r0, &r1);
        CHECK(r0 == 0u && r1 == 512u, "4L+4B: equal-freq Big cores get uniform 512 rows each");
    }

    /* 5c: 2P + 6Perf (SM8850 Oryon) */
    {
        const uint64_t freqs[8] = {
            3630000ULL, 3630000ULL, 3630000ULL, 3630000ULL, 3630000ULL, 3630000ULL,
            4610000ULL, 4610000ULL
        };
        q4_tier2_cpu_topo_t topo;
        q4_tier2_rank_cpu_topology(freqs, 8u, 6u, &topo);
        CHECK(topo.n_pool == 6u &&
              topo.pool_cpus[0] == 7u && topo.pool_cpus[1] == 6u &&
              topo.pool_cpus[2] == 5u && topo.pool_cpus[3] == 4u &&
              topo.pool_cpus[4] == 3u && topo.pool_cpus[5] == 2u,
              "2P+6Perf (SM8850): ranks {7,6,5,4,3,2}, skipping IRQ cores {0,1}");

        uint32_t prev_end = 0u, rows[6] = {0};
        for (uint32_t w = 0u; w < 6u; w++) {
            uint32_t r0 = 0u, r1 = 0u;
            q4_tier2_compute_row_range(&topo, 2048u, w, 6u, &r0, &r1);
            CHECK(r0 == prev_end, "2P+6Perf: contiguous row split");
            rows[w] = r1 - r0;
            prev_end = r1;
        }
        CHECK(prev_end == 2048u && rows[0] > rows[2] && rows[1] > rows[2],
              "2P+6Perf: exact 2048-row partition with Prime cores receiving more rows than Perf cores");
    }
}

/* =========================================================================
 * Test 6 [H-5/H-7]: Header-driven vision out_dim, mRoPE params & analytical DSpark
 * ========================================================================= */
static void test_h5_h7_header_driven_metadata(void) {
    printf("[test] 6. [H-5/H-7] Header-driven vision stride, mRoPE params & analytical DSpark...\n");

    /* 6a: Dynamic sp->out_dim = 64 in q4_vis_map_prompt_embs (not hardcoded 2048) */
    {
        float emb[4u * 64u];
        for (uint32_t i = 0u; i < 4u * 64u; i++) emb[i] = (float)i;
        q4_vis_span_t sp;
        sp.grid_t  = 1u;
        sp.grid_y  = 2u;
        sp.grid_x  = 2u;
        sp.emb     = emb;
        sp.out_dim = 64u;

        const int32_t toks[7] = {
            10,
            Q4_VIS_TOK_VISION_START,
            Q4_VIS_TOK_IMAGE_PAD, Q4_VIS_TOK_IMAGE_PAD,
            Q4_VIS_TOK_IMAGE_PAD, Q4_VIS_TOK_IMAGE_PAD,
            Q4_VIS_TOK_VISION_END
        };
        const float *ptrs[7] = {NULL};
        int matched = q4_vis_map_prompt_embs(toks, 7u, &sp, 1u, ptrs);
        CHECK(matched == 4 &&
              ptrs[0] == NULL && ptrs[1] == NULL && ptrs[6] == NULL &&
              ptrs[2] == emb + 0u * 64u &&
              ptrs[3] == emb + 1u * 64u &&
              ptrs[4] == emb + 2u * 64u &&
              ptrs[5] == emb + 3u * 64u,
              "q4_vis_map_prompt_embs uses sp.out_dim=64 dynamically instead of hardcoded 2048");
    }

    /* 6b: Parameterized q4_vis_mrope_phase_ex honors custom theta/rotary_dim/section */
    {
        q4_vis_mrope_params_t p_custom;
        p_custom.theta       = 10000.0;
        p_custom.rotary_dim  = 32u;
        p_custom.section[0]  = 6u;
        p_custom.section[1]  = 5u;
        p_custom.section[2]  = 5u;
        p_custom.interleaved = false;

        float c_cust[16], s_cust[16], c_def[32], s_def[32];
        CHECK(q4_vis_mrope_phase_ex(3, 5, 7, &p_custom, c_cust, s_cust) == 0,
              "q4_vis_mrope_phase_ex succeeds with custom rotary_dim=32, theta=10000");
        CHECK(q4_vis_mrope_phase(3, 5, 7, c_def, s_def) == 0,
              "q4_vis_mrope_phase succeeds with default Qwen4 params");
        /* Pair 1 in custom uses pos_t=3 & theta=10000 => angle = 3 * 10000^(-2/32) */
        double exp_ang = 3.0 * pow(10000.0, -2.0 / 32.0);
        CHECK(fabs((double)c_cust[1] - cos(exp_ang)) < 1e-5 &&
              fabs((double)s_cust[1] - sin(exp_ang)) < 1e-5 &&
              fabs((double)c_cust[1] - (double)c_def[1]) > 1e-3,
              "q4_vis_mrope_phase_ex computes exact custom theta/section phases distinct from default");
    }

    /* 6c: Analytical unique-expert occupancy & hardware-configured DSpark cost model */
    {
        float u1 = q4_wave_unique_experts_analytical(1u, 128u, 4u);
        float u2 = q4_wave_unique_experts_analytical(2u, 128u, 4u);
        float exp_u2 = 128.0f * (1.0f - (1.0f - 4.0f / 128.0f) * (1.0f - 4.0f / 128.0f));
        CHECK(fabsf(u1 - 4.0f) < 1e-4f && fabsf(u2 - exp_u2) < 1e-3f,
              "q4_wave_unique_experts_analytical matches exact coupon-collector formula");

        q4_wave_dspark_cfg_t cfg_def, cfg_fast;
        q4_wave_dspark_cfg_default(&cfg_def, true);
        q4_wave_dspark_cfg_default(&cfg_fast, true);
        cfg_fast.n_layers    = 24u;
        cfg_fast.expert_kib  = 256u;
        cfg_fast.ddr_bw_gbps = 96.0f;

        const float confs[8] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        q4_wave_k_plan_t plan_def, plan_fast;
        CHECK(q4_wave_schedule_k(&cfg_def, confs, 8u, 0u, &plan_def) == Q4_WAVE_OK &&
              q4_wave_schedule_k(&cfg_fast, confs, 8u, 0u, &plan_fast) == Q4_WAVE_OK,
              "q4_wave_schedule_k succeeds for default and custom geometry");
        CHECK(plan_fast.est_step_ms < plan_def.est_step_ms,
              "q4_wave_schedule_k reflects custom n_layers/expert_kib/ddr_bw_gbps (lower est_step_ms)");
    }
}

int main(void) {
    printf("=== Harmony v4.1 Anti-Hardcode Verification Suite ===\n");
    test_c2_production_fail_closed();
    test_h1_h2_h7_live_entropy_seeds();
    test_h1_empty_image_prompt_fails_closed();
    test_c3_safe_temp_files();
    test_h6_dynamic_core_freq_topology();
    test_h5_h7_header_driven_metadata();
    printf("\nSUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
