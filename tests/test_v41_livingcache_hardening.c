/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v41_livingcache_hardening.c - Harmony v4.1 Track 4B-Cache
 * LivingCache Fail-Closed SHA-256 & Cross-Quant/Cross-Model Hardening Suite
 *
 * Verifies .q4pc (v1), .q4state (v2 dir + standalone), and .q4ks snapshots:
 *   1. Identity validation & domain-separated derivation (model/tokenizer/quant/rope/geom)
 *   2. Byte-exact round-trip & 0600 permissions across all 4 persistence paths
 *   3. Single-bit payload flip rejection (tokens, 5 sections, AND 4 KiB padding tail)
 *   4. Single-bit header tamper & LCV4 strip/downgrade attack rejection
 *   5. Cross-quant (v4.0.0 2.58 bpw vs v4.1 2.00 bpw) & cross-model/tokenizer/rope/geom isolation
 *   6. Truncated, zero-byte, appended-garbage, oversized, and non-regular adversarial inputs
 *   7. Symlink attack defense (O_NOFOLLOW reads + destination lstat guard + orphan tmp cleanup)
 *   8. Atomic overwrite durability with zero orphan temp residue
 *   9. Multi-threaded TSan concurrent load/save/overwrite/eviction stress (all 3 stores)
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "q4_kv_snapshot.h"
#include "q4_runtime.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static pthread_mutex_t g_chk_mu = PTHREAD_MUTEX_INITIALIZER;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        pthread_mutex_lock(&g_chk_mu);                                        \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                     \
        pthread_mutex_unlock(&g_chk_mu);                                      \
    } while (0)

/* ---- Test filesystem helpers ---- */

static void rm_tree_shallow(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char fp[768];
        int n = snprintf(fp, sizeof(fp), "%s/%s", dir, de->d_name);
        if (n > 0 && (size_t)n < sizeof(fp)) {
            struct stat st;
            if (lstat(fp, &st) == 0 && S_ISDIR(st.st_mode)) {
                rm_tree_shallow(fp);
                (void)rmdir(fp);
            } else {
                (void)unlink(fp);
            }
        }
    }
    closedir(dp);
    (void)rmdir(dir);
}

static bool write_raw_file(const char *path, const void *buf, size_t len) {
    int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) return false;
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t w = write(fd, p + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return false;
        }
        done += (size_t)w;
    }
    return close(fd) == 0;
}

static bool flip_file_bit(const char *path, uint64_t byte_off, uint8_t mask) {
    int fd = open(path, O_RDWR);
    if (fd < 0) return false;
    uint8_t b = 0u;
    if (pread(fd, &b, 1u, (off_t)byte_off) != 1) {
        close(fd);
        return false;
    }
    b ^= mask;
    bool ok = (pwrite(fd, &b, 1u, (off_t)byte_off) == 1);
    if (close(fd) != 0) ok = false;
    return ok;
}

static bool write_file_at(const char *path, uint64_t byte_off, const void *data, size_t len) {
    int fd = open(path, O_RDWR);
    if (fd < 0) return false;
    const uint8_t *p = (const uint8_t *)data;
    size_t done = 0u;
    bool ok = true;
    while (done < len) {
        ssize_t w = pwrite(fd, p + done, len - done, (off_t)(byte_off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        done += (size_t)w;
    }
    if (close(fd) != 0) ok = false;
    return ok;
}

static bool find_single_file_with_suffix(const char *dir, const char *suf,
                                         char *out_path, size_t out_cap) {
    out_path[0] = '\0';
    DIR *dp = opendir(dir);
    if (!dp) return false;
    size_t lsuf = strlen(suf);
    struct dirent *de;
    bool found = false;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        size_t ln = strlen(de->d_name);
        if (ln >= lsuf && strcmp(de->d_name + ln - lsuf, suf) == 0) {
            int n = snprintf(out_path, out_cap, "%s/%s", dir, de->d_name);
            if (n > 0 && (size_t)n < out_cap) {
                found = true;
                break;
            }
        }
    }
    closedir(dp);
    return found;
}

static uint32_t count_tmp_files(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return 0u;
    uint32_t cnt = 0u;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strstr(de->d_name, ".tmp.") != NULL) cnt++;
    }
    closedir(dp);
    return cnt;
}

static void make_identity(q4_cache_identity_t *id,
                          const char *model_tag,
                          const char *tok_tag,
                          const char *quant_profile,
                          double rope_theta,
                          uint32_t n_layers,
                          uint32_t n_kv_heads,
                          uint32_t head_dim) {
    memset(id, 0, sizeof(*id));
    q4_sha256(model_tag, strlen(model_tag), id->model_sha256);
    q4_sha256(tok_tag, strlen(tok_tag), id->tokenizer_sha256);
    q4_cache_identity_hash_quant_profile(quant_profile, strlen(quant_profile),
                                         id->quant_profile_hash);
    id->rope_theta = rope_theta;
    id->n_layers   = n_layers;
    id->n_kv_heads = n_kv_heads;
    id->head_dim   = head_dim;
}

typedef struct synth_fixture {
    int32_t           tokens[16];
    uint8_t           kv[384];
    uint8_t           gdn_s[256];
    uint8_t           gdn_conv[128];
    uint8_t           ple_conv[96];
    uint8_t           aux[64];
    q4_prefix_state_t st;
} synth_fixture_t;

static void init_fixture(synth_fixture_t *fx, uint32_t seed) {
    memset(fx, 0, sizeof(*fx));
    for (uint32_t i = 0u; i < 16u; i++) {
        fx->tokens[i] = (int32_t)(1000u + seed * 100u + i);
    }
    for (size_t i = 0u; i < sizeof(fx->kv); i++)       fx->kv[i]       = (uint8_t)((i * 7u + seed * 13u + 1u) & 0xFFu);
    for (size_t i = 0u; i < sizeof(fx->gdn_s); i++)    fx->gdn_s[i]    = (uint8_t)((i * 11u + seed * 17u + 3u) & 0xFFu);
    for (size_t i = 0u; i < sizeof(fx->gdn_conv); i++) fx->gdn_conv[i] = (uint8_t)((i * 13u + seed * 19u + 5u) & 0xFFu);
    for (size_t i = 0u; i < sizeof(fx->ple_conv); i++) fx->ple_conv[i] = (uint8_t)((i * 17u + seed * 23u + 7u) & 0xFFu);
    for (size_t i = 0u; i < sizeof(fx->aux); i++)      fx->aux[i]      = (uint8_t)((i * 19u + seed * 29u + 9u) & 0xFFu);

    fx->st.kv_format       = Q4_KV_FMT_K8V4_G64;
    fx->st.gdn_state_dtype = Q4_GDN_STATE_DTYPE_FP32;
    fx->st.seq_len         = 16u;
    fx->st.mtp_seq_len     = 14u;
    fx->st.df_ctx_len      = 16u;
    fx->st.df_epoch        = 3u + seed;
    fx->st.ngram_window[0] = fx->tokens[13];
    fx->st.ngram_window[1] = fx->tokens[14];
    fx->st.ngram_window[2] = fx->tokens[15];
    fx->st.has_rng         = true;
    fx->st.rng_state[0]    = 0x0123456789ABCDEFULL ^ (uint64_t)seed;
    fx->st.rng_state[1]    = 0xFEDCBA9876543210ULL + (uint64_t)seed;
    fx->st.rng_state[2]    = 0xA5A5A5A55A5A5A5AULL ^ ((uint64_t)seed << 16u);
    fx->st.rng_state[3]    = 0xDEADBEEFCAFEBABEULL + ((uint64_t)seed << 8u);
    fx->st.moe_top_k       = (uint8_t)Q4_TOP_K_EXPERTS;
    fx->st.moe_k_train     = (uint8_t)Q4_TOP_K_EXPERTS;
    fx->st.moe_norm_cal    = Q4_MOE_CAL_OFF;
    fx->st.kv_bytes        = sizeof(fx->kv);
    fx->st.gdn_s_bytes     = sizeof(fx->gdn_s);
    fx->st.gdn_conv_bytes  = sizeof(fx->gdn_conv);
    fx->st.ple_conv_bytes  = sizeof(fx->ple_conv);
    fx->st.aux_bytes       = sizeof(fx->aux);
    fx->st.kv_data         = fx->kv;
    fx->st.gdn_s_data      = fx->gdn_s;
    fx->st.gdn_conv_data   = fx->gdn_conv;
    fx->st.ple_conv_data   = fx->ple_conv;
    fx->st.aux_data        = fx->aux;
}

static bool fixture_matches_state(const synth_fixture_t *fx, const q4_prefix_state_t *got) {
    return got->kv_format == fx->st.kv_format &&
           got->gdn_state_dtype == fx->st.gdn_state_dtype &&
           got->seq_len == fx->st.seq_len &&
           got->mtp_seq_len == fx->st.mtp_seq_len &&
           got->df_ctx_len == fx->st.df_ctx_len &&
           got->df_epoch == fx->st.df_epoch &&
           got->has_rng == fx->st.has_rng &&
           memcmp(got->ngram_window, fx->st.ngram_window, sizeof(fx->st.ngram_window)) == 0 &&
           memcmp(got->rng_state, fx->st.rng_state, sizeof(fx->st.rng_state)) == 0 &&
           got->kv_bytes == fx->st.kv_bytes && got->kv_data &&
           memcmp(got->kv_data, fx->kv, sizeof(fx->kv)) == 0 &&
           got->gdn_s_bytes == fx->st.gdn_s_bytes && got->gdn_s_data &&
           memcmp(got->gdn_s_data, fx->gdn_s, sizeof(fx->gdn_s)) == 0 &&
           got->gdn_conv_bytes == fx->st.gdn_conv_bytes && got->gdn_conv_data &&
           memcmp(got->gdn_conv_data, fx->gdn_conv, sizeof(fx->gdn_conv)) == 0 &&
           got->ple_conv_bytes == fx->st.ple_conv_bytes && got->ple_conv_data &&
           memcmp(got->ple_conv_data, fx->ple_conv, sizeof(fx->ple_conv)) == 0 &&
           got->aux_bytes == fx->st.aux_bytes && got->aux_data &&
           memcmp(got->aux_data, fx->aux, sizeof(fx->aux)) == 0;
}

typedef struct visit_capture {
    const synth_fixture_t *expect;
    bool                   called;
    bool                   matched;
    bool                   from_ram;
} visit_capture_t;

static int test_visit_cb(void *user,
                         const q4_prefix_state_t *st,
                         uint32_t matched_len,
                         uint8_t anchor_kind,
                         bool from_ram) {
    visit_capture_t *vc = (visit_capture_t *)user;
    vc->called   = true;
    vc->from_ram = from_ram;
    vc->matched  = (matched_len == 16u &&
                    anchor_kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK &&
                    fixture_matches_state(vc->expect, st));
    return 0;
}

/* ============================================================================
 * 1. Identity Validation, Constant-Time Compare & Derivation Tests
 * ========================================================================== */
static void test_01_identity_validation_and_derivation(void) {
    q4_cache_identity_t id_v40, id_v41;
    make_identity(&id_v40, "Qwen4-35B-A3B-v4.0.0", "qwen4-bpe-248320",
                  "v4.0.0-v8-2.58bpw", 1000000.0, 40u, 2u, 256u);
    make_identity(&id_v41, "Qwen4-35B-A3B-v4.0.0", "qwen4-bpe-248320",
                  "v4.1-compact-2.00bpw", 1000000.0, 40u, 2u, 256u);

    CHECK(q4_cache_identity_validate(&id_v40), "T1 valid v4.0.0 2.58bpw identity");
    CHECK(q4_cache_identity_validate(&id_v41), "T1 valid v4.1 2.00bpw identity");
    CHECK(!q4_cache_identity_equal(&id_v40, &id_v41),
          "T1 2.58bpw vs 2.00bpw identities are unequal");
    CHECK(q4_cache_identity_equal(&id_v40, &id_v40),
          "T1 identical identity compares equal");

    uint8_t fp_v40[32], fp_v41[32], fp_v40_again[32];
    CHECK(q4_cache_identity_derive_fp(&id_v40, fp_v40) == 0 &&
          q4_cache_identity_derive_fp(&id_v41, fp_v41) == 0 &&
          q4_cache_identity_derive_fp(&id_v40, fp_v40_again) == 0,
          "T1 derive_fp succeeds for valid identities");
    CHECK(memcmp(fp_v40, fp_v40_again, 32u) == 0 && memcmp(fp_v40, fp_v41, 32u) != 0,
          "T1 derived model_fp is deterministic and distinct across quant profiles");

    /* Invalid identities rejected fail-closed */
    CHECK(!q4_cache_identity_validate(NULL), "T1 NULL identity rejected");
    q4_cache_identity_t bad;
    bad = id_v41; bad.rope_theta = 0.0;              CHECK(!q4_cache_identity_validate(&bad), "T1 rope_theta=0 rejected");
    bad = id_v41; bad.rope_theta = -10000.0;         CHECK(!q4_cache_identity_validate(&bad), "T1 rope_theta<0 rejected");
    bad = id_v41; bad.rope_theta = (double)NAN;      CHECK(!q4_cache_identity_validate(&bad), "T1 rope_theta=NaN rejected");
    bad = id_v41; bad.rope_theta = (double)INFINITY; CHECK(!q4_cache_identity_validate(&bad), "T1 rope_theta=Inf rejected");
    bad = id_v41; bad.n_layers = 0u;                 CHECK(!q4_cache_identity_validate(&bad), "T1 n_layers=0 rejected");
    bad = id_v41; bad.n_layers = Q4_LC_MAX_LAYERS + 1u; CHECK(!q4_cache_identity_validate(&bad), "T1 n_layers>max rejected");
    bad = id_v41; bad.n_kv_heads = 0u;               CHECK(!q4_cache_identity_validate(&bad), "T1 n_kv_heads=0 rejected");
    bad = id_v41; bad.head_dim = 0u;                 CHECK(!q4_cache_identity_validate(&bad), "T1 head_dim=0 rejected");
    bad = id_v41; memset(bad.model_sha256, 0, 32u);       CHECK(!q4_cache_identity_validate(&bad), "T1 zero model_sha256 rejected");
    bad = id_v41; memset(bad.tokenizer_sha256, 0, 32u);   CHECK(!q4_cache_identity_validate(&bad), "T1 zero tokenizer_sha256 rejected");
    bad = id_v41; memset(bad.quant_profile_hash, 0, 32u); CHECK(!q4_cache_identity_validate(&bad), "T1 zero quant_profile_hash rejected");

    uint8_t fp_bad[32];
    memset(fp_bad, 0xFF, sizeof(fp_bad));
    CHECK(q4_cache_identity_derive_fp(&bad, fp_bad) == -1 && fp_bad[0] == 0u && fp_bad[31] == 0u,
          "T1 derive_fp fails closed and zeroes output on invalid identity");

    /* Constant-time byte compare */
    uint8_t ca[16], cb[16];
    memset(ca, 0x5A, sizeof(ca));
    memset(cb, 0x5A, sizeof(cb));
    CHECK(q4_lc_ct_memeq(ca, cb, sizeof(ca)), "T1 ct_memeq equal");
    cb[0] ^= 0x01u;
    CHECK(!q4_lc_ct_memeq(ca, cb, sizeof(ca)), "T1 ct_memeq first-bit diff");
    cb[0] ^= 0x01u; cb[15] ^= 0x80u;
    CHECK(!q4_lc_ct_memeq(ca, cb, sizeof(ca)), "T1 ct_memeq last-bit diff");
    CHECK(q4_lc_ct_memeq(NULL, NULL, 0u) && !q4_lc_ct_memeq(NULL, cb, 1u), "T1 ct_memeq NULL/0 guards");
}

/* ============================================================================
 * 2. Valid Round-Trip & 0600 Permissions Across All 4 Persistence Engines
 * ========================================================================== */
static void test_02_valid_roundtrip_and_perms(const char *root) {
    q4_cache_identity_t id;
    make_identity(&id, "Qwen4-35B-A3B-v4.1", "qwen4-bpe-248320",
                  "v4.1-compact-2.00bpw", 1000000.0, 40u, 2u, 256u);
    synth_fixture_t fx;
    init_fixture(&fx, 1u);

    /* 2a. .q4pc v1 directory (buffered + zero-copy mmap visitor) */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/t2_pc_v1", root);
        q4_prefix_cache_t *pc = q4_prefix_cache_open_v41(dir, &id, 16u, 0u, false, 8u, 8u, Q4_MOE_CAL_OFF);
        CHECK(pc != NULL, "T2a open_v41 .q4pc v1");
        CHECK(q4_prefix_cache_save(pc, fx.tokens, 16u, Q4_PC_ANCHOR_PRE_THINK, &fx.st) == 0,
              "T2a save .q4pc v1");
        CHECK(count_tmp_files(dir) == 0u, "T2a zero orphan .tmp files after .q4pc save");

        char fpath[640];
        CHECK(find_single_file_with_suffix(dir, ".q4pc", fpath, sizeof(fpath)), "T2a locate .q4pc");
        struct stat st;
        CHECK(lstat(fpath, &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0600,
              "T2a .q4pc file has strict 0600 permissions");
        q4_prefix_cache_close(pc);

        /* Reopen across restart and test BOTH mmap visitor (ram_slots=0) AND buffered load */
        pc = q4_prefix_cache_open_v41(dir, &id, 16u, 0u, false, 8u, 8u, Q4_MOE_CAL_OFF);
        CHECK(pc != NULL, "T2a reopen .q4pc v1");
        visit_capture_t vc;
        memset(&vc, 0, sizeof(vc));
        vc.expect = &fx;
        uint32_t mlen = 0u; uint8_t mkind = 0u; bool fram = true;
        int rc_cb = q4_prefix_cache_load_best_cb(pc, fx.tokens, 16u, 16u,
                                                 test_visit_cb, &vc, &mlen, &mkind, &fram);
        CHECK(rc_cb == 1 && vc.called && vc.matched && !vc.from_ram && !fram && mlen == 16u,
              "T2a .q4pc v1 mmap visitor round-trip verified byte-exact");

        q4_prefix_state_t got;
        int rc_ld = q4_prefix_cache_load_best(pc, fx.tokens, 16u, 16u, &got, &mlen, &mkind);
        CHECK(rc_ld == 1 && mlen == 16u && mkind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK &&
              fixture_matches_state(&fx, &got),
              "T2a .q4pc v1 buffered load_best round-trip verified byte-exact");
        q4_prefix_state_free(&got);
        uint64_t cr = 99ULL;
        CHECK(q4_prefix_cache_get_corrupt_rejected(pc, &cr) == 0 && cr == 0ULL,
              "T2a corrupt_rejected == 0 on clean .q4pc");
        q4_prefix_cache_close(pc);
    }

    /* 2b. .q4state v2 directory */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/t2_state_v2", root);
        q4_prefix_cache_t *pc = q4_prefix_cache_open_v41(dir, &id, 16u, 64u, true, 8u, 8u, Q4_MOE_CAL_OFF);
        CHECK(pc != NULL, "T2b open_v41 .q4state v2");
        CHECK(q4_prefix_cache_save(pc, fx.tokens, 16u, Q4_PC_ANCHOR_EXACT, &fx.st) == 0,
              "T2b save .q4state v2");
        char fpath[640];
        CHECK(find_single_file_with_suffix(dir, ".q4state", fpath, sizeof(fpath)), "T2b locate .q4state");
        struct stat st;
        CHECK(lstat(fpath, &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0600 &&
              (st.st_size % 4096) == 0,
              "T2b .q4state v2 is 4 KiB-aligned with strict 0600 permissions");
        q4_prefix_cache_close(pc);

        pc = q4_prefix_cache_open_v41(dir, &id, 16u, 64u, true, 8u, 8u, Q4_MOE_CAL_OFF);
        q4_prefix_state_t got; uint32_t mlen = 0u; uint8_t mkind = 0u;
        int rc = q4_prefix_cache_load_best(pc, fx.tokens, 16u, 16u, &got, &mlen, &mkind);
        CHECK(rc == 1 && mlen == 16u && mkind == (uint8_t)Q4_PC_ANCHOR_EXACT &&
              fixture_matches_state(&fx, &got),
              "T2b .q4state v2 directory round-trip verified byte-exact");
        q4_prefix_state_free(&got);
        q4_prefix_cache_close(pc);
    }

    /* 2c. Standalone .q4state v2 (non-empty + 0-token cold snapshot) */
    {
        char spath[512], cpath[512];
        snprintf(spath, sizeof(spath), "%s/t2_standalone.q4state", root);
        snprintf(cpath, sizeof(cpath), "%s/t2_cold.q4state", root);
        uint64_t fb = 0ULL;
        CHECK(q4_state_file_write_atomic_v41(spath, &id, fx.tokens, 16u, &fx.st, &fb) == 0 &&
              fb == 8192ULL,
              "T2c standalone .q4state v4.1 atomic write");
        struct stat st;
        CHECK(lstat(spath, &st) == 0 && (st.st_mode & 0777) == 0600 && (uint64_t)st.st_size == fb,
              "T2c standalone .q4state has 0600 perms and exact 4 KiB-aligned size");
        q4_prefix_state_t got;
        int32_t *gtoks = NULL; uint32_t gnt = 0u;
        CHECK(q4_state_file_read_verified_v41(spath, &id, &got, &gtoks, &gnt) == 0 &&
              gnt == 16u && gtoks != NULL && memcmp(gtoks, fx.tokens, sizeof(fx.tokens)) == 0 &&
              fixture_matches_state(&fx, &got),
              "T2c standalone .q4state v4.1 read_verified byte-exact");
        free(gtoks);
        q4_prefix_state_free(&got);

        q4_prefix_state_t cold;
        memset(&cold, 0, sizeof(cold));
        cold.ngram_window[0] = cold.ngram_window[1] = cold.ngram_window[2] = -1;
        CHECK(q4_state_file_write_atomic_v41(cpath, &id, NULL, 0u, &cold, &fb) == 0 && fb == 4096ULL,
              "T2c 0-token cold .q4state v4.1 write");
        gtoks = NULL; gnt = 99u;
        CHECK(q4_state_file_read_verified_v41(cpath, &id, &got, &gtoks, &gnt) == 0 &&
              gnt == 0u && gtoks == NULL && got.ngram_window[2] == -1,
              "T2c 0-token cold .q4state v4.1 read_verified");
        q4_prefix_state_free(&got);
    }

    /* 2d. .q4ks snapshot store */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/t2_ks", root);
        q4_kv_snapshot_store_t *ks = q4_kv_snapshot_open_v41(dir, &id, 16ULL * 1024ULL * 1024ULL);
        CHECK(ks != NULL, "T2d open_v41 .q4ks store");
        CHECK(q4_kv_snapshot_save(ks, fx.tokens, 16u, (uint8_t)Q4_PC_ANCHOR_PRE_THINK, &fx.st) == 0,
              "T2d save .q4ks v4.1");
        char fpath[640];
        CHECK(find_single_file_with_suffix(dir, ".q4ks", fpath, sizeof(fpath)), "T2d locate .q4ks");
        struct stat st;
        CHECK(lstat(fpath, &st) == 0 && (st.st_mode & 0777) == 0600,
              "T2d .q4ks file has strict 0600 permissions");
        q4_kv_snapshot_close(ks);

        ks = q4_kv_snapshot_open_v41(dir, &id, 16ULL * 1024ULL * 1024ULL);
        q4_prefix_state_t got; uint8_t ak = 0u; uint32_t mlen = 0u;
        CHECK(q4_kv_snapshot_load_exact(ks, fx.tokens, 16u, &got, &ak) == 1 &&
              ak == (uint8_t)Q4_PC_ANCHOR_PRE_THINK && fixture_matches_state(&fx, &got),
              "T2d .q4ks load_exact round-trip verified byte-exact");
        q4_prefix_state_free(&got);
        CHECK(q4_kv_snapshot_load_best(ks, fx.tokens, 16u, 16u, &got, &mlen, &ak) == 1 &&
              mlen == 16u && fixture_matches_state(&fx, &got),
              "T2d .q4ks load_best round-trip verified byte-exact");
        q4_prefix_state_free(&got);
        q4_kv_snapshot_close(ks);
    }
}

/* ============================================================================
 * 3. Single-Bit Payload Flip Rejection (Every Section + 4 KiB Padding Tail!)
 * ========================================================================== */
static void test_03_single_bit_payload_flip(const char *root) {
    q4_cache_identity_t id;
    make_identity(&id, "Qwen4-35B-A3B-v4.1", "qwen4-bpe-248320",
                  "v4.1-compact-2.00bpw", 1000000.0, 40u, 2u, 256u);
    synth_fixture_t fx;
    init_fixture(&fx, 2u);

    /* Exact byte offsets of every payload section inside the file:
     *   [0..4095]     header
     *   [4096..4159]  tokens (64 B)
     *   [4160..4543]  kv (384 B)
     *   [4544..4799]  gdn_s (256 B)
     *   [4800..4927]  gdn_conv (128 B)
     *   [4928..5023]  ple_conv (96 B)
     *   [5024..5087]  aux (64 B)
     *   [5088..8191]  v2 4 KiB alignment zero-padding (3104 B) */
    const uint64_t pay_offsets[6] = { 4096ULL, 4160ULL + 17ULL, 4544ULL + 99ULL,
                                      4800ULL + 33ULL, 4928ULL + 11ULL, 5024ULL + 63ULL };

    /* 3a. Standalone .q4state v2: flip 1 bit in all 6 payload sections + 4 KiB zero-pad tail */
    for (size_t i = 0u; i < 7u; i++) {
        char spath[512];
        snprintf(spath, sizeof(spath), "%s/t3_state_%zu.q4state", root, i);
        uint64_t fb = 0ULL;
        CHECK(q4_state_file_write_atomic_v41(spath, &id, fx.tokens, 16u, &fx.st, &fb) == 0 && fb == 8192ULL,
              "T3a write clean .q4state for bit-flip test");
        uint64_t off = (i < 6u) ? pay_offsets[i] : 8191ULL; /* last pad byte! */
        CHECK(flip_file_bit(spath, off, 0x01u), "T3a flip 1 bit in .q4state payload/pad");
        q4_prefix_state_t got;
        int32_t *gtoks = NULL; uint32_t gnt = 0u;
        CHECK(q4_state_file_read_verified_v41(spath, &id, &got, &gtoks, &gnt) != 0 &&
              gtoks == NULL && gnt == 0u && got.kv_data == NULL,
              "T3a .q4state rejects single-bit payload/pad flip fail-closed");
    }

    /* 3b. .q4pc v1 directory: test BOTH mmap visitor (ram_slots=0) AND buffered load */
    for (size_t i = 0u; i < 6u; i++) {
        char dir[512], fpath[640];
        snprintf(dir, sizeof(dir), "%s/t3_pcv1_%zu", root, i);
        q4_prefix_cache_t *pc = q4_prefix_cache_open_v41(dir, &id, 8u, 0u, false, 8u, 8u, Q4_MOE_CAL_OFF);
        CHECK(pc != NULL && q4_prefix_cache_save(pc, fx.tokens, 16u, Q4_PC_ANCHOR_EXACT, &fx.st) == 0,
              "T3b save clean .q4pc");
        CHECK(find_single_file_with_suffix(dir, ".q4pc", fpath, sizeof(fpath)), "T3b find .q4pc");
        CHECK(flip_file_bit(fpath, pay_offsets[i], 0x04u), "T3b flip 1 bit in .q4pc payload");

        visit_capture_t vc;
        memset(&vc, 0, sizeof(vc));
        vc.expect = &fx;
        uint32_t ml = 0u; uint8_t mk = 0u; bool fr = false;
        CHECK(q4_prefix_cache_load_best_cb(pc, fx.tokens, 16u, 16u,
                                           test_visit_cb, &vc, &ml, &mk, &fr) == 0 && !vc.called,
              "T3b .q4pc mmap visitor rejects 1-bit payload flip fail-closed");

        q4_prefix_state_t got;
        CHECK(q4_prefix_cache_load_best(pc, fx.tokens, 16u, 16u, &got, &ml, &mk) == 0 &&
              got.kv_data == NULL,
              "T3b .q4pc buffered load rejects 1-bit payload flip fail-closed");
        uint64_t cr = 0ULL;
        CHECK(q4_prefix_cache_get_corrupt_rejected(pc, &cr) == 0 && cr >= 2ULL,
              "T3b .q4pc corrupt_rejected increments on payload tamper");
        q4_prefix_cache_close(pc);
    }

    /* 3c. .q4state v2 directory (including 4 KiB tail pad bit flip!) */
    {
        char dir[512], fpath[640];
        snprintf(dir, sizeof(dir), "%s/t3_pcv2_pad", root);
        q4_prefix_cache_t *pc = q4_prefix_cache_open_v41(dir, &id, 8u, 16u, true, 8u, 8u, Q4_MOE_CAL_OFF);
        CHECK(pc != NULL && q4_prefix_cache_save(pc, fx.tokens, 16u, Q4_PC_ANCHOR_EXACT, &fx.st) == 0,
              "T3c save clean .q4state v2 dir");
        CHECK(find_single_file_with_suffix(dir, ".q4state", fpath, sizeof(fpath)), "T3c find .q4state");
        CHECK(flip_file_bit(fpath, 8190ULL, 0x80u), "T3c flip 1 bit in v2 4 KiB pad tail");
        q4_prefix_state_t got; uint32_t ml = 0u;
        CHECK(q4_prefix_cache_load_best(pc, fx.tokens, 16u, 16u, &got, &ml, NULL) == 0 &&
              got.kv_data == NULL,
              "T3c .q4state v2 dir rejects 1-bit tail-pad flip fail-closed");
        q4_prefix_cache_close(pc);
    }

    /* 3d. .q4ks store: single-bit payload flip in all 6 sections */
    for (size_t i = 0u; i < 6u; i++) {
        char dir[512], fpath[640];
        snprintf(dir, sizeof(dir), "%s/t3_ks_%zu", root, i);
        q4_kv_snapshot_store_t *ks = q4_kv_snapshot_open_v41(dir, &id, 16ULL * 1024ULL * 1024ULL);
        CHECK(ks != NULL && q4_kv_snapshot_save(ks, fx.tokens, 16u, (uint8_t)Q4_PC_ANCHOR_EXACT, &fx.st) == 0,
              "T3d save clean .q4ks");
        CHECK(find_single_file_with_suffix(dir, ".q4ks", fpath, sizeof(fpath)), "T3d find .q4ks");
        CHECK(flip_file_bit(fpath, pay_offsets[i], 0x02u), "T3d flip 1 bit in .q4ks payload");
        q4_prefix_state_t got; uint8_t ak = 0u;
        CHECK(q4_kv_snapshot_load_exact(ks, fx.tokens, 16u, &got, &ak) == -1 && got.kv_data == NULL,
              "T3d .q4ks rejects 1-bit payload flip fail-closed");
        q4_kv_snapshot_stats_t st;
        q4_kv_snapshot_get_stats(ks, &st);
        CHECK(st.corrupt_rejected >= 1ULL, "T3d .q4ks corrupt_rejected incremented");
        q4_kv_snapshot_close(ks);
    }
}

/* ============================================================================
 * 4. Header Tamper & LCV4 Downgrade Attack Rejection
 * ========================================================================== */
static void test_04_header_tamper_and_downgrade(const char *root) {
    q4_cache_identity_t id;
    make_identity(&id, "Qwen4-35B-A3B-v4.1", "qwen4-bpe-248320",
                  "v4.1-compact-2.00bpw", 1000000.0, 40u, 2u, 256u);
    synth_fixture_t fx;
    init_fixture(&fx, 3u);

    /* Critical header byte offsets in q4_pc_hdr_t that were previously UNCOVERED by SHA-256:
     *   12: anchor_kind   20: kv_format     24: gdn_state_dtype  28: seq_len
     *   48: ngram_window  96: created_ns   200: has_rng         208: rng_state
     *  248: moe_top_k    252: reserved[1]  264: lc_ext.ext_flags 280: lc_ext.rope_theta_bits
     *  352: lc_ext.quant 416: lc_ext.hdr_sha 460: lc_ext.reserved 4095: tail reserved */
    const uint64_t hdr_offsets[] = {
        12ULL, 20ULL, 24ULL, 28ULL, 48ULL, 96ULL, 200ULL, 208ULL,
        248ULL, 252ULL, 264ULL, 280ULL, 352ULL, 416ULL, 460ULL, 4095ULL
    };
    const size_t n_hdr_offs = sizeof(hdr_offsets) / sizeof(hdr_offsets[0]);

    for (size_t i = 0u; i < n_hdr_offs; i++) {
        char spath[512];
        snprintf(spath, sizeof(spath), "%s/t4_hdr_%zu.q4state", root, i);
        CHECK(q4_state_file_write_atomic_v41(spath, &id, fx.tokens, 16u, &fx.st, NULL) == 0,
              "T4 write .q4state for header tamper");
        CHECK(flip_file_bit(spath, hdr_offsets[i], 0x01u), "T4 flip 1 header bit");
        q4_prefix_state_t got;
        int32_t *gtoks = NULL; uint32_t gnt = 0u;
        CHECK(q4_state_file_read_verified_v41(spath, &id, &got, &gtoks, &gnt) != 0 &&
              gtoks == NULL && got.kv_data == NULL,
              "T4 standalone .q4state rejects 1-bit header tamper fail-closed");
    }

    /* .q4pc v1 header tamper (both on reopen scan AND on live load after tamper!) */
    {
        char dir[512], fpath[640];
        snprintf(dir, sizeof(dir), "%s/t4_pc_hdr", root);
        q4_prefix_cache_t *pc = q4_prefix_cache_open_v41(dir, &id, 8u, 0u, false, 8u, 8u, Q4_MOE_CAL_OFF);
        CHECK(pc != NULL && q4_prefix_cache_save(pc, fx.tokens, 16u, Q4_PC_ANCHOR_EXACT, &fx.st) == 0,
              "T4 save .q4pc for header tamper");
        CHECK(find_single_file_with_suffix(dir, ".q4pc", fpath, sizeof(fpath)), "T4 locate .q4pc");
        /* Flip kv_format bit (offset 20) while handle is open! */
        CHECK(flip_file_bit(fpath, 20ULL, 0x01u), "T4 flip kv_format bit in .q4pc");
        q4_prefix_state_t got; uint32_t ml = 0u;
        CHECK(q4_prefix_cache_load_best(pc, fx.tokens, 16u, 16u, &got, &ml, NULL) == 0 &&
              got.kv_data == NULL,
              "T4 .q4pc live load rejects kv_format header tamper fail-closed");
        q4_prefix_cache_close(pc);

        /* Reopen scan MUST also reject it at scan time */
        pc = q4_prefix_cache_open_v41(dir, &id, 8u, 0u, false, 8u, 8u, Q4_MOE_CAL_OFF);
        q4_prefix_cache_stats_t ps;
        q4_prefix_cache_get_stats(pc, &ps);
        uint64_t cr = 0ULL;
        CHECK(ps.entries == 0u && q4_prefix_cache_get_corrupt_rejected(pc, &cr) == 0 && cr >= 1ULL,
              "T4 .q4pc reopen scan rejects header-tampered file fail-closed");
        q4_prefix_cache_close(pc);
    }

    /* Downgrade attack: strip LCV4 block (zero bytes 256..511) AND even recompute .q4ks CRC32! */
    {
        uint8_t zeros[Q4_LC_EXT_BYTES];
        memset(zeros, 0, sizeof(zeros));
        uint8_t fp_legacy[32];
        CHECK(q4_cache_identity_derive_fp(&id, fp_legacy) == 0, "T4 derive fp");

        /* 4a. Downgrade on .q4state (zero LCV4 block -> simulates legacy v4.0.0 file!) */
        char spath[512];
        snprintf(spath, sizeof(spath), "%s/t4_downgrade.q4state", root);
        CHECK(q4_state_file_write_atomic_v41(spath, &id, fx.tokens, 16u, &fx.st, NULL) == 0,
              "T4 write .q4state for downgrade test");
        /* Even before zeroing LCV4: identity-sealed file MUST be rejected by legacy reader! */
        q4_prefix_state_t got;
        int32_t *gtoks = NULL; uint32_t gnt = 0u;
        CHECK(q4_state_file_read_verified(spath, fp_legacy, &got, &gtoks, &gnt) != 0,
              "T4 identity-sealed .q4state rejected by unverified legacy reader");

        /* Zeroing LCV4 block MUST be rejected by BOTH v4.1 AND legacy readers! */
        CHECK(write_file_at(spath, Q4_LC_EXT_HDR_OFFSET, zeros, sizeof(zeros)), "T4 strip LCV4");
        CHECK(q4_state_file_read_verified_v41(spath, &id, &got, &gtoks, &gnt) != 0,
              "T4 LCV4-stripped (v4.0.0-style) .q4state rejected by v4.1 reader");
        CHECK(q4_state_file_read_verified(spath, fp_legacy, &got, &gtoks, &gnt) != 0,
              "T4 LCV4-stripped (v4.0.0-style) .q4state rejected by legacy reader (no downgrade!)");

        /* Legacy-saved file (LCV4 HEADER_SHA256 only, no IDENTITY) MUST be rejected by v4.1 reader! */
        char lpath[512];
        snprintf(lpath, sizeof(lpath), "%s/t4_legacy_only.q4state", root);
        CHECK(q4_state_file_write_atomic(lpath, fp_legacy, fx.tokens, 16u, &fx.st) == 0,
              "T4 write legacy LCV4-only .q4state");
        CHECK(q4_state_file_read_verified_v41(lpath, &id, &got, &gtoks, &gnt) != 0,
              "T4 non-identity .q4state rejected by v4.1 identity-bound reader");
        CHECK(q4_state_file_read_verified(lpath, fp_legacy, &got, &gtoks, &gnt) == 0,
              "T4 legacy LCV4-only .q4state still works with legacy reader");
        free(gtoks);
        q4_prefix_state_free(&got);

        /* 4b. Downgrade on .q4ks (strip LCV4 + forge valid IEEE CRC32 -> STILL rejected!) */
        char kdir[512], kfpath[640];
        snprintf(kdir, sizeof(kdir), "%s/t4_ks_downgrade", root);
        q4_kv_snapshot_store_t *ks = q4_kv_snapshot_open_v41(kdir, &id, 16ULL * 1024ULL * 1024ULL);
        CHECK(ks != NULL && q4_kv_snapshot_save(ks, fx.tokens, 16u, (uint8_t)Q4_PC_ANCHOR_EXACT, &fx.st) == 0,
              "T4 save .q4ks for downgrade test");
        CHECK(find_single_file_with_suffix(kdir, ".q4ks", kfpath, sizeof(kfpath)), "T4 find .q4ks");
        q4_kv_snapshot_close(ks);

        /* Identity-sealed .q4ks rejected by legacy q4_kv_snapshot_open even with derived fp */
        q4_kv_snapshot_store_t *ks_leg = q4_kv_snapshot_open(kdir, fp_legacy, 16ULL * 1024ULL * 1024ULL);
        q4_kv_snapshot_stats_t kst;
        q4_kv_snapshot_get_stats(ks_leg, &kst);
        CHECK(ks_leg != NULL && kst.entries == 0u && kst.corrupt_rejected >= 1ULL,
              "T4 identity-sealed .q4ks rejected by legacy q4_kv_snapshot_open");
        q4_kv_snapshot_close(ks_leg);

        /* Read 4 KiB header, zero LCV4, recompute header_crc32 @ offset 64, write back -> REJECTED! */
        uint8_t khdr[4096];
        int kfd = open(kfpath, O_RDONLY);
        CHECK(kfd >= 0 && pread(kfd, khdr, sizeof(khdr), 0) == (ssize_t)sizeof(khdr), "T4 read .q4ks hdr");
        if (kfd >= 0) close(kfd);
        memset(khdr + Q4_LC_EXT_HDR_OFFSET, 0, Q4_LC_EXT_BYTES);
        memset(khdr + 64u, 0, 4u); /* header_crc32 is at offset 64 in q4_ks_hdr_t */
        uint32_t forged_crc = q4_kv_snapshot_crc32(khdr, sizeof(khdr));
        memcpy(khdr + 64u, &forged_crc, 4u);
        CHECK(write_file_at(kfpath, 0ULL, khdr, sizeof(khdr)), "T4 write CRC32-forged LCV4-stripped .q4ks");

        ks = q4_kv_snapshot_open_v41(kdir, &id, 16ULL * 1024ULL * 1024ULL);
        q4_kv_snapshot_get_stats(ks, &kst);
        CHECK(ks != NULL && kst.entries == 0u && kst.corrupt_rejected >= 1ULL,
              "T4 CRC32-forged LCV4-stripped .q4ks rejected by open_v41");
        q4_kv_snapshot_close(ks);

        ks_leg = q4_kv_snapshot_open(kdir, fp_legacy, 16ULL * 1024ULL * 1024ULL);
        q4_kv_snapshot_get_stats(ks_leg, &kst);
        CHECK(ks_leg != NULL && kst.entries == 0u && kst.corrupt_rejected >= 1ULL,
              "T4 CRC32-forged LCV4-stripped .q4ks rejected by legacy open (zero CRC32-only downgrade!)");
        q4_kv_snapshot_close(ks_leg);
    }
}

/* ============================================================================
 * 5. Cross-Quant (2.58 bpw vs 2.00 bpw) & Cross-Model / Tokenizer / RoPE / Geom
 * ========================================================================== */
static void test_05_cross_quant_and_cross_model_isolation(const char *root) {
    q4_cache_identity_t id_258;
    make_identity(&id_258, "Qwen4-35B-A3B-main", "qwen4-bpe-248320-v1",
                  "v4.0.0-v8-2.58bpw", 1000000.0, 40u, 2u, 256u);

    /* 7 single-field mutations covering EVERY required binding invariant */
    q4_cache_identity_t mismatches[7];
    const char *names[7] = {
        "quant_profile (v4.0.0 2.58bpw -> v4.1 2.00bpw Compact Core)",
        "model_sha256",
        "tokenizer_sha256",
        "rope_theta (1M -> 5M)",
        "n_layers (40 -> 32)",
        "n_kv_heads (2 -> 4)",
        "head_dim (256 -> 128)"
    };
    for (int i = 0; i < 7; i++) mismatches[i] = id_258;
    q4_cache_identity_hash_quant_profile("v4.1-compact-2.00bpw", 20u, mismatches[0].quant_profile_hash);
    mismatches[1].model_sha256[0] ^= 0x01u;
    mismatches[2].tokenizer_sha256[31] ^= 0x80u;
    mismatches[3].rope_theta = 5000000.0;
    mismatches[4].n_layers   = 32u;
    mismatches[5].n_kv_heads = 4u;
    mismatches[6].head_dim   = 128u;

    synth_fixture_t fx;
    init_fixture(&fx, 5u);

    char pc1_dir[512], pc2_dir[512], st_path[512], ks_dir[512];
    snprintf(pc1_dir, sizeof(pc1_dir), "%s/t5_pc_v1", root);
    snprintf(pc2_dir, sizeof(pc2_dir), "%s/t5_state_v2", root);
    snprintf(st_path, sizeof(st_path), "%s/t5_standalone.q4state", root);
    snprintf(ks_dir,  sizeof(ks_dir),  "%s/t5_ks", root);

    /* Save valid cache entries under 2.58 bpw identity */
    q4_prefix_cache_t *pc1 = q4_prefix_cache_open_v41(pc1_dir, &id_258, 16u, 0u, false, 8u, 8u, Q4_MOE_CAL_OFF);
    q4_prefix_cache_t *pc2 = q4_prefix_cache_open_v41(pc2_dir, &id_258, 16u, 64u, true, 8u, 8u, Q4_MOE_CAL_OFF);
    q4_kv_snapshot_store_t *ks = q4_kv_snapshot_open_v41(ks_dir, &id_258, 16ULL * 1024ULL * 1024ULL);
    CHECK(pc1 && q4_prefix_cache_save(pc1, fx.tokens, 16u, Q4_PC_ANCHOR_EXACT, &fx.st) == 0, "T5 save .q4pc 2.58bpw");
    CHECK(pc2 && q4_prefix_cache_save(pc2, fx.tokens, 16u, Q4_PC_ANCHOR_EXACT, &fx.st) == 0, "T5 save .q4state dir 2.58bpw");
    CHECK(q4_state_file_write_atomic_v41(st_path, &id_258, fx.tokens, 16u, &fx.st, NULL) == 0, "T5 save standalone .q4state 2.58bpw");
    CHECK(ks && q4_kv_snapshot_save(ks, fx.tokens, 16u, (uint8_t)Q4_PC_ANCHOR_EXACT, &fx.st) == 0, "T5 save .q4ks 2.58bpw");
    q4_prefix_cache_close(pc1);
    q4_prefix_cache_close(pc2);
    q4_kv_snapshot_close(ks);

    /* Every single one of the 7 mismatches MUST be rejected across ALL 4 stores! */
    for (int i = 0; i < 7; i++) {
        char msg[192];
        q4_prefix_state_t got;
        uint32_t ml = 0u; uint8_t mk = 0u;

        q4_prefix_cache_t *m_pc1 = q4_prefix_cache_open_v41(pc1_dir, &mismatches[i], 16u, 0u, false, 8u, 8u, Q4_MOE_CAL_OFF);
        int r1 = q4_prefix_cache_load_best(m_pc1, fx.tokens, 16u, 16u, &got, &ml, &mk);
        snprintf(msg, sizeof(msg), "T5 .q4pc rejects mismatch: %s", names[i]);
        CHECK(m_pc1 != NULL && r1 == 0 && got.kv_data == NULL, msg);
        q4_prefix_cache_close(m_pc1);

        q4_prefix_cache_t *m_pc2 = q4_prefix_cache_open_v41(pc2_dir, &mismatches[i], 16u, 64u, true, 8u, 8u, Q4_MOE_CAL_OFF);
        int r2 = q4_prefix_cache_load_best(m_pc2, fx.tokens, 16u, 16u, &got, &ml, &mk);
        snprintf(msg, sizeof(msg), "T5 .q4state dir rejects mismatch: %s", names[i]);
        CHECK(m_pc2 != NULL && r2 == 0 && got.kv_data == NULL, msg);
        q4_prefix_cache_close(m_pc2);

        int32_t *gtoks = NULL; uint32_t gnt = 0u;
        int r3 = q4_state_file_read_verified_v41(st_path, &mismatches[i], &got, &gtoks, &gnt);
        snprintf(msg, sizeof(msg), "T5 standalone .q4state rejects mismatch: %s", names[i]);
        CHECK(r3 != 0 && gtoks == NULL && got.kv_data == NULL, msg);

        q4_kv_snapshot_store_t *m_ks = q4_kv_snapshot_open_v41(ks_dir, &mismatches[i], 16ULL * 1024ULL * 1024ULL);
        q4_kv_snapshot_stats_t kst;
        q4_kv_snapshot_get_stats(m_ks, &kst);
        int r4 = q4_kv_snapshot_load_exact(m_ks, fx.tokens, 16u, &got, &mk);
        snprintf(msg, sizeof(msg), "T5 .q4ks rejects mismatch: %s", names[i]);
        CHECK(m_ks != NULL && kst.entries == 0u && kst.corrupt_rejected >= 1ULL && r4 == 0, msg);
        q4_kv_snapshot_close(m_ks);
    }

    /* Live identity switch via q4_prefix_cache_set_identity purges RAM, disk index, AND DFlash2 KV ring */
    {
        char df2_dir[512];
        snprintf(df2_dir, sizeof(df2_dir), "%s/t5_live_df2", root);
        q4_prefix_cache_t *pc = q4_prefix_cache_open_v41(df2_dir, &id_258, 16u, 0u, false, 8u, 8u, Q4_MOE_CAL_OFF);
        CHECK(pc != NULL, "T5 live df2 isolation open_v41");
        q4_prefix_cache_set_ram_slots(pc, 2u);

        synth_fixture_t fx_258;
        init_fixture(&fx_258, 55u);
        memset(fx_258.aux, 0xA5, sizeof(fx_258.aux));
        fx_258.st.df_ctx_len = 16u;
        fx_258.st.df_epoch   = 7u;
        CHECK(q4_prefix_cache_save(pc, fx_258.tokens, 16u, Q4_PC_ANCHOR_EXACT, &fx_258.st) == 0,
              "T5 save 2.58bpw state with 0xA5 DFlash2 ring");

        uint8_t rbuf[64];
        memset(rbuf, 0, sizeof(rbuf));
        uint32_t rctx = 0u, rep = 0u;
        size_t rbytes = 0u;
        CHECK(q4_prefix_cache_restore_df2_ring(pc, fx_258.tokens, 16u,
                                               &rctx, &rep, rbuf, sizeof(rbuf), &rbytes) == 1 &&
              rctx == 16u && rep == 7u && rbytes == sizeof(fx_258.aux) && rbuf[0] == 0xA5u,
              "T5 DFlash2 ring restores cleanly under matching 2.58bpw identity");

        q4_prefix_state_t got; uint32_t ml = 0u;
        CHECK(q4_prefix_cache_load_best(pc, fx_258.tokens, 16u, 16u, &got, &ml, NULL) == 1,
              "T5 live hit under 2.58bpw before switch");
        q4_prefix_state_free(&got);

        /* Switch to v4.1 2.00bpw Compact Core identity! */
        CHECK(q4_prefix_cache_set_identity(pc, &mismatches[0]) == 0,
              "T5 live switch to v4.1 2.00bpw identity succeeds");
        CHECK(q4_prefix_cache_load_best(pc, fx_258.tokens, 16u, 16u, &got, &ml, NULL) == 0,
              "T5 live switch immediately isolates RAM & disk entries from 2.58bpw");

        /* Direct restore_df2_ring MUST miss (0 cross-quant DFlash2 ring bleed!) */
        memset(rbuf, 0, sizeof(rbuf));
        rctx = 99u; rep = 99u; rbytes = 99u;
        CHECK(q4_prefix_cache_restore_df2_ring(pc, fx_258.tokens, 16u,
                                               &rctx, &rep, rbuf, sizeof(rbuf), &rbytes) == 0 &&
              rctx == 0u && rep == 0u && rbytes == 0u,
              "T5 restore_df2_ring returns 0 after set_identity (zero 2.58bpw ring bleed)");

        /* Save a no-aux 2.00bpw state for the exact same tokens; load_best MUST NOT rehydrate 2.58bpw aux! */
        synth_fixture_t fx_200 = fx_258;
        fx_200.st.df_ctx_len = 0u;
        fx_200.st.df_epoch   = 0u;
        fx_200.st.aux_data   = NULL;
        fx_200.st.aux_bytes  = 0ULL;
        CHECK(q4_prefix_cache_save(pc, fx_200.tokens, 16u, Q4_PC_ANCHOR_EXACT, &fx_200.st) == 0,
              "T5 save no-aux 2.00bpw state on same tokens");

        /* Check RAM-hit path */
        CHECK(q4_prefix_cache_load_best(pc, fx_200.tokens, 16u, 16u, &got, &ml, NULL) == 1 &&
              got.aux_bytes == 0ULL && got.aux_data == NULL &&
              got.df_ctx_len == 0u && got.df_epoch == 0u,
              "T5 RAM load_best does not rehydrate stale 2.58bpw DFlash2 ring into 2.00bpw");
        q4_prefix_state_free(&got);

        /* Drop RAM slots and check disk-hit path too! */
        q4_prefix_cache_set_ram_slots(pc, 0u);
        CHECK(q4_prefix_cache_load_best(pc, fx_200.tokens, 16u, 16u, &got, &ml, NULL) == 1 &&
              got.aux_bytes == 0ULL && got.aux_data == NULL &&
              got.df_ctx_len == 0u && got.df_epoch == 0u,
              "T5 disk load_best does not rehydrate stale 2.58bpw DFlash2 ring into 2.00bpw");
        q4_prefix_state_free(&got);
        q4_prefix_cache_close(pc);

        /* Also verify a failed disk save (destination symlink trap) does NOT pollute df2_ring_cache! */
        {
            char fail_dir[512], victim[512], trap_path[640];
            snprintf(fail_dir, sizeof(fail_dir), "%s/t5_df2_failed_save", root);
            snprintf(victim, sizeof(victim), "%s/t5_df2_victim.txt", root);
            CHECK(write_raw_file(victim, "CANARY", 6u), "T5 write failed-save canary");
            q4_prefix_cache_t *fpc = q4_prefix_cache_open_v41(fail_dir, &id_258, 8u, 0u, false, 8u, 8u, Q4_MOE_CAL_OFF);
            CHECK(fpc != NULL, "T5 open_v41 for failed-save df2 test");
            uint8_t psha[32];
            q4_sha256(fx_258.tokens, sizeof(fx_258.tokens), psha);
            static const char hx[] = "0123456789abcdef";
            char hex16[17];
            for (int hi = 0; hi < 8; hi++) {
                hex16[hi * 2]     = hx[(psha[hi] >> 4) & 0xFu];
                hex16[hi * 2 + 1] = hx[psha[hi] & 0xFu];
            }
            hex16[16] = '\0';
            snprintf(trap_path, sizeof(trap_path), "%s/%s_16_exact.q4pc", fail_dir, hex16);
            CHECK(symlink(victim, trap_path) == 0, "T5 plant destination symlink trap for failed save");
            CHECK(q4_prefix_cache_save(fpc, fx_258.tokens, 16u, Q4_PC_ANCHOR_EXACT, &fx_258.st) != 0,
                  "T5 disk save fails closed on destination symlink");
            CHECK(q4_prefix_cache_restore_df2_ring(fpc, fx_258.tokens, 16u,
                                                   &rctx, &rep, rbuf, sizeof(rbuf), &rbytes) == 0,
                  "T5 failed disk save does NOT prematurely populate df2_ring_cache");
            q4_prefix_cache_close(fpc);
        }

        /* Also verify RAM-only cache DF2 ring isolation across set_identity */
        uint8_t fp258[32];
        CHECK(q4_cache_identity_derive_fp(&id_258, fp258) == 0, "T5 derive fp for RAM-only DF2 test");
        q4_prefix_cache_t *rpc = q4_prefix_cache_open_ram_only(fp258, 2u, 8u, 8u, Q4_MOE_CAL_OFF);
        CHECK(rpc != NULL &&
              q4_prefix_cache_set_identity(rpc, &id_258) == 0 &&
              q4_prefix_cache_save_ram_only(rpc, fx_258.tokens, 16u, Q4_PC_ANCHOR_EXACT, &fx_258.st) == 0,
              "T5 RAM-only save under 2.58bpw with DFlash2 ring");
        CHECK(q4_prefix_cache_set_identity(rpc, &mismatches[0]) == 0 &&
              q4_prefix_cache_restore_df2_ring(rpc, fx_258.tokens, 16u,
                                               &rctx, &rep, rbuf, sizeof(rbuf), &rbytes) == 0,
              "T5 RAM-only set_identity clears DFlash2 ring (zero cross-quant bleed)");
        q4_prefix_cache_close(rpc);
    }
}

/* ============================================================================
 * 6. Truncated, Zero-Byte, Appended-Garbage & Oversized Adversarial Inputs
 * ========================================================================== */
static void test_06_adversarial_sizes_and_truncation(const char *root) {
    q4_cache_identity_t id;
    make_identity(&id, "Qwen4-35B-A3B-v4.1", "qwen4-bpe-248320",
                  "v4.1-compact-2.00bpw", 1000000.0, 40u, 2u, 256u);
    synth_fixture_t fx;
    init_fixture(&fx, 6u);

    /* 6a. Zero-byte, 1-byte, 4095-byte truncated header */
    {
        char p0[512], p1[512], p4095[512];
        snprintf(p0, sizeof(p0), "%s/t6_zero.q4state", root);
        snprintf(p1, sizeof(p1), "%s/t6_one.q4state", root);
        snprintf(p4095, sizeof(p4095), "%s/t6_4095.q4state", root);
        uint8_t zbuf[4095];
        memset(zbuf, 0xAA, sizeof(zbuf));
        CHECK(write_raw_file(p0, zbuf, 0u) &&
              write_raw_file(p1, zbuf, 1u) &&
              write_raw_file(p4095, zbuf, 4095u), "T6a create truncated files");
        q4_prefix_state_t got; int32_t *toks = NULL; uint32_t nt = 0u;
        CHECK(q4_state_file_read_verified_v41(p0, &id, &got, &toks, &nt) != 0 && !toks, "T6a reject 0-byte");
        CHECK(q4_state_file_read_verified_v41(p1, &id, &got, &toks, &nt) != 0 && !toks, "T6a reject 1-byte");
        CHECK(q4_state_file_read_verified_v41(p4095, &id, &got, &toks, &nt) != 0 && !toks, "T6a reject 4095-byte");
    }

    /* 6b. Truncated payload (-1 byte) and appended trailing garbage (+1 byte, +4096 bytes) */
    {
        char spath[512];
        snprintf(spath, sizeof(spath), "%s/t6_trunc_append.q4state", root);
        uint64_t fb = 0ULL;
        CHECK(q4_state_file_write_atomic_v41(spath, &id, fx.tokens, 16u, &fx.st, &fb) == 0 && fb == 8192ULL,
              "T6b write valid 8192B .q4state");
        CHECK(truncate(spath, (off_t)(fb - 1ULL)) == 0, "T6b truncate by 1 byte");
        q4_prefix_state_t got; int32_t *toks = NULL; uint32_t nt = 0u;
        CHECK(q4_state_file_read_verified_v41(spath, &id, &got, &toks, &nt) != 0,
              "T6b reject 1-byte truncated .q4state");

        CHECK(q4_state_file_write_atomic_v41(spath, &id, fx.tokens, 16u, &fx.st, &fb) == 0, "T6b rewrite clean");
        int fd = open(spath, O_WRONLY | O_APPEND);
        uint8_t extra[4096];
        memset(extra, 0, sizeof(extra));
        CHECK(fd >= 0 && write(fd, extra, 1u) == 1, "T6b append 1 byte");
        if (fd >= 0) close(fd);
        CHECK(q4_state_file_read_verified_v41(spath, &id, &got, &toks, &nt) != 0,
              "T6b reject +1B trailing garbage on .q4state");

        CHECK(q4_state_file_write_atomic_v41(spath, &id, fx.tokens, 16u, &fx.st, &fb) == 0, "T6b rewrite clean #2");
        fd = open(spath, O_WRONLY | O_APPEND);
        CHECK(fd >= 0 && write(fd, extra, sizeof(extra)) == (ssize_t)sizeof(extra), "T6b append 4096 zero bytes");
        if (fd >= 0) close(fd);
        CHECK(q4_state_file_read_verified_v41(spath, &id, &got, &toks, &nt) != 0,
              "T6b reject +4096B appended block on .q4state");
    }

    /* 6c. Crafted header overflows: UINT64_MAX wrap, oversized n_tokens, unknown flags, non-regular dir */
    {
        char spath[512], dpath[512];
        snprintf(spath, sizeof(spath), "%s/t6_overflow.q4state", root);
        snprintf(dpath, sizeof(dpath), "%s/t6_fake_dir.q4state", root);
        CHECK(mkdir(dpath, 0700) == 0, "T6c create directory disguised as .q4state");

        q4_pc_hdr_t bad_h;
        memset(&bad_h, 0, sizeof(bad_h));
        bad_h.magic        = Q4_MAGIC_STATE_V2;
        bad_h.version      = Q4_STATE_V2_VER;
        bad_h.header_bytes = sizeof(q4_pc_hdr_t);
        bad_h.n_tokens     = 2097153u; /* > 2M cap */
        bad_h.kv_bytes     = UINT64_MAX - 4095ULL;
        uint8_t dummy_sha[32];
        memset(dummy_sha, 0x33, sizeof(dummy_sha));
        (void)q4_cache_identity_derive_fp(&id, bad_h.model_fp_sha256);
        CHECK(q4_lc_seal_hdr_4096(&bad_h, SIZE_MAX, &id, dummy_sha) == 0, "T6c seal overflow hdr");
        CHECK(write_raw_file(spath, &bad_h, sizeof(bad_h)), "T6c write overflow .q4state");

        q4_prefix_state_t got; int32_t *toks = NULL; uint32_t nt = 0u;
        CHECK(q4_state_file_read_verified_v41(spath, &id, &got, &toks, &nt) != 0 && !toks,
              "T6c reject oversized n_tokens & UINT64_MAX kv_bytes even with valid LCV4 seal");
        CHECK(q4_state_file_read_verified_v41(dpath, &id, &got, &toks, &nt) != 0 && !toks,
              "T6c reject directory disguised as .q4state");

        /* Oversized n_tokens rejected on write path too! */
        CHECK(q4_state_file_write_atomic_v41(spath, &id, fx.tokens, 2097153u, &fx.st, NULL) != 0,
              "T6c write_atomic_v41 rejects n_tokens > 2097152 fail-closed");
    }

    /* 6d. .q4ks truncated, zero-byte, appended-byte, and oversized payload rejection */
    {
        char dir[512], fpath[640], zero_f[640];
        snprintf(dir, sizeof(dir), "%s/t6_ks", root);
        q4_kv_snapshot_store_t *ks = q4_kv_snapshot_open_v41(dir, &id, 16ULL * 1024ULL * 1024ULL);
        CHECK(ks != NULL && q4_kv_snapshot_save(ks, fx.tokens, 16u, (uint8_t)Q4_PC_ANCHOR_EXACT, &fx.st) == 0,
              "T6d save valid .q4ks");
        CHECK(find_single_file_with_suffix(dir, ".q4ks", fpath, sizeof(fpath)), "T6d find .q4ks");

        /* Append 1 extra byte to valid .q4ks -> MUST reject fail-closed! */
        int fd = open(fpath, O_WRONLY | O_APPEND);
        uint8_t b = 0u;
        CHECK(fd >= 0 && write(fd, &b, 1u) == 1, "T6d append 1 byte to .q4ks");
        if (fd >= 0) close(fd);
        q4_prefix_state_t got; uint8_t ak = 0u;
        CHECK(q4_kv_snapshot_load_exact(ks, fx.tokens, 16u, &got, &ak) == -1 && got.kv_data == NULL,
              "T6d .q4ks rejects +1B trailing byte fail-closed");
        q4_kv_snapshot_close(ks);

        /* Zero-byte file in .q4ks dir rejected on scan */
        snprintf(zero_f, sizeof(zero_f), "%s/zero.q4ks", dir);
        CHECK(write_raw_file(zero_f, &b, 0u), "T6d create 0-byte .q4ks");
        ks = q4_kv_snapshot_open_v41(dir, &id, 16ULL * 1024ULL * 1024ULL);
        q4_kv_snapshot_stats_t kst;
        q4_kv_snapshot_get_stats(ks, &kst);
        CHECK(ks != NULL && kst.entries == 0u && kst.corrupt_rejected >= 2ULL,
              "T6d .q4ks open scan rejects both appended & zero-byte files");
        q4_kv_snapshot_close(ks);
    }
}

/* ============================================================================
 * 7. Symlink Attack Defense (O_NOFOLLOW Reads + Dst Symlink Guard + Orphans)
 * ========================================================================== */
static void test_07_symlink_attacks_and_orphans(const char *root) {
    q4_cache_identity_t id;
    make_identity(&id, "Qwen4-35B-A3B-v4.1", "qwen4-bpe-248320",
                  "v4.1-compact-2.00bpw", 1000000.0, 40u, 2u, 256u);
    synth_fixture_t fx;
    init_fixture(&fx, 7u);

    /* 7a. Standalone .q4state symlink read & write trap */
    {
        char real_st[512], link_st[512], victim[512], write_link[512];
        snprintf(real_st, sizeof(real_st), "%s/t7_real.q4state", root);
        snprintf(link_st, sizeof(link_st), "%s/t7_link.q4state", root);
        snprintf(victim, sizeof(victim), "%s/t7_victim.txt", root);
        snprintf(write_link, sizeof(write_link), "%s/t7_write_trap.q4state", root);

        CHECK(q4_state_file_write_atomic_v41(real_st, &id, fx.tokens, 16u, &fx.st, NULL) == 0,
              "T7a write real .q4state");
        CHECK(symlink(real_st, link_st) == 0, "T7a create read symlink");
        q4_prefix_state_t got; int32_t *toks = NULL; uint32_t nt = 0u;
        CHECK(q4_state_file_read_verified_v41(link_st, &id, &got, &toks, &nt) != 0 && !toks,
              "T7a O_NOFOLLOW rejects symlink on standalone .q4state read");

        const char *canary = "DO_NOT_TOUCH_CANARY_V41";
        CHECK(write_raw_file(victim, canary, strlen(canary)), "T7a write victim canary");
        CHECK(symlink(victim, write_link) == 0, "T7a plant write symlink trap");
        CHECK(q4_state_file_write_atomic_v41(write_link, &id, fx.tokens, 16u, &fx.st, NULL) != 0,
              "T7a atomic write rejects pre-existing destination symlink");
        /* Confirm victim untouched and symlink itself untouched */
        char vbuf[64];
        memset(vbuf, 0, sizeof(vbuf));
        int vfd = open(victim, O_RDONLY);
        ssize_t vr = (vfd >= 0) ? read(vfd, vbuf, sizeof(vbuf) - 1u) : -1;
        if (vfd >= 0) close(vfd);
        CHECK(vr == (ssize_t)strlen(canary) && strcmp(vbuf, canary) == 0,
              "T7a symlink target canary 100% untouched");
        CHECK(count_tmp_files(root) == 0u, "T7a zero orphan .tmp left after rejected symlink write");
    }

    /* 7b. Directory symlinked .q4pc & .q4ks entries + orphan .tmp cleanup */
    {
        char real_dir[512], evil_dir[512], real_file[640], evil_link[640];
        char orphan_reg[640], orphan_link[640], victim[512];
        snprintf(real_dir, sizeof(real_dir), "%s/t7_pc_real", root);
        snprintf(evil_dir, sizeof(evil_dir), "%s/t7_pc_evil", root);
        snprintf(victim, sizeof(victim), "%s/t7_orphan_victim.txt", root);

        q4_prefix_cache_t *pc = q4_prefix_cache_open_v41(real_dir, &id, 8u, 0u, false, 8u, 8u, Q4_MOE_CAL_OFF);
        CHECK(pc && q4_prefix_cache_save(pc, fx.tokens, 16u, Q4_PC_ANCHOR_EXACT, &fx.st) == 0,
              "T7b save real .q4pc");
        CHECK(find_single_file_with_suffix(real_dir, ".q4pc", real_file, sizeof(real_file)), "T7b find real .q4pc");
        q4_prefix_cache_close(pc);

        CHECK(mkdir(evil_dir, 0700) == 0, "T7b mkdir evil_dir");
        snprintf(evil_link, sizeof(evil_link), "%s/symlinked.q4pc", evil_dir);
        snprintf(orphan_reg, sizeof(orphan_reg), "%s/crash.q4pc.tmp.1234", evil_dir);
        snprintf(orphan_link, sizeof(orphan_link), "%s/trap.q4pc.tmp.9999", evil_dir);
        CHECK(symlink(real_file, evil_link) == 0, "T7b plant .q4pc symlink");
        CHECK(write_raw_file(orphan_reg, "partial", 7u), "T7b plant regular orphan .tmp");
        CHECK(write_raw_file(victim, "keep", 4u) && symlink(victim, orphan_link) == 0,
              "T7b plant symlinked orphan .tmp trap");

        pc = q4_prefix_cache_open_v41(evil_dir, &id, 8u, 0u, false, 8u, 8u, Q4_MOE_CAL_OFF);
        q4_prefix_cache_stats_t ps;
        q4_prefix_cache_get_stats(pc, &ps);
        uint64_t cr = 0ULL;
        CHECK(pc != NULL && ps.entries == 0u &&
              q4_prefix_cache_get_corrupt_rejected(pc, &cr) == 0 && cr >= 1ULL,
              "T7b .q4pc open rejects symlinked .q4pc via O_NOFOLLOW");
        CHECK(access(orphan_reg, F_OK) != 0, "T7b regular orphan .tmp cleaned on open");
        CHECK(access(victim, F_OK) == 0, "T7b symlinked .tmp target NEVER unlinked");
        q4_prefix_cache_close(pc);
    }

    /* 7c. Symlinked .q4ks rejected on open scan */
    {
        char ks_real[512], ks_evil[512], ks_file[640], ks_link[640];
        snprintf(ks_real, sizeof(ks_real), "%s/t7_ks_real", root);
        snprintf(ks_evil, sizeof(ks_evil), "%s/t7_ks_evil", root);
        q4_kv_snapshot_store_t *ks = q4_kv_snapshot_open_v41(ks_real, &id, 16ULL * 1024ULL * 1024ULL);
        CHECK(ks && q4_kv_snapshot_save(ks, fx.tokens, 16u, (uint8_t)Q4_PC_ANCHOR_EXACT, &fx.st) == 0,
              "T7c save real .q4ks");
        CHECK(find_single_file_with_suffix(ks_real, ".q4ks", ks_file, sizeof(ks_file)), "T7c find real .q4ks");
        q4_kv_snapshot_close(ks);

        CHECK(mkdir(ks_evil, 0700) == 0, "T7c mkdir ks_evil");
        snprintf(ks_link, sizeof(ks_link), "%s/ks_evil.q4ks", ks_evil);
        CHECK(symlink(ks_file, ks_link) == 0, "T7c plant .q4ks symlink");
        ks = q4_kv_snapshot_open_v41(ks_evil, &id, 16ULL * 1024ULL * 1024ULL);
        q4_kv_snapshot_stats_t kst;
        q4_kv_snapshot_get_stats(ks, &kst);
        CHECK(ks != NULL && kst.entries == 0u && kst.corrupt_rejected >= 1ULL,
              "T7c .q4ks open rejects symlinked .q4ks via O_NOFOLLOW");
        q4_kv_snapshot_close(ks);
    }
}

/* ============================================================================
 * 8. Atomic Overwrite Durability (Zero Orphan Residue, Exact Latest Gen)
 * ========================================================================== */
static void test_08_atomic_overwrite_durability(const char *root) {
    q4_cache_identity_t id;
    make_identity(&id, "Qwen4-35B-A3B-v4.1", "qwen4-bpe-248320",
                  "v4.1-compact-2.00bpw", 1000000.0, 40u, 2u, 256u);

    char dir[512], spath[640];
    snprintf(dir, sizeof(dir), "%s/t8_overwrite", root);
    CHECK(mkdir(dir, 0700) == 0, "T8 mkdir");
    snprintf(spath, sizeof(spath), "%s/live.q4state", dir);

    synth_fixture_t fx;
    for (uint32_t gen = 1u; gen <= 32u; gen++) {
        init_fixture(&fx, gen);
        /* Keep same token prefix so every generation overwrites the same state */
        for (uint32_t i = 0u; i < 16u; i++) fx.tokens[i] = (int32_t)(5000u + i);
        fx.st.ngram_window[0] = fx.tokens[13];
        fx.st.ngram_window[1] = fx.tokens[14];
        fx.st.ngram_window[2] = fx.tokens[15];
        CHECK(q4_state_file_write_atomic_v41(spath, &id, fx.tokens, 16u, &fx.st, NULL) == 0,
              "T8 atomic overwrite generation succeeds");
    }
    CHECK(count_tmp_files(dir) == 0u, "T8 zero orphan .tmp files after 32 overwrites");

    q4_prefix_state_t got;
    int32_t *gtoks = NULL; uint32_t gnt = 0u;
    CHECK(q4_state_file_read_verified_v41(spath, &id, &got, &gtoks, &gnt) == 0 &&
          gnt == 16u && gtoks && memcmp(gtoks, fx.tokens, sizeof(fx.tokens)) == 0 &&
          fixture_matches_state(&fx, &got),
          "T8 final overwritten generation 32 restored byte-exact");
    free(gtoks);
    q4_prefix_state_free(&got);
}

/* ============================================================================
 * 9. Multi-Threaded TSan Concurrent Load / Save / Overwrite / Evict Stress
 * ========================================================================== */

#define TSAN_KEYS 6u

typedef struct tsan_pc_ctx {
    q4_prefix_cache_t  *pc;
    int32_t             keys[TSAN_KEYS][16];
    _Atomic uint32_t    stop;
    _Atomic uint64_t    writes_ok;
    _Atomic uint64_t    reads_hit;
    _Atomic uint64_t    corrupt_reads;
} tsan_pc_ctx_t;

static bool verify_gen_state(const q4_prefix_state_t *st, uint32_t key_idx) {
    if (!st || !st->kv_data || st->kv_bytes != 256u ||
        !st->gdn_s_data || st->gdn_s_bytes != 128u) {
        return false;
    }
    /* First byte of kv_data encodes generation tag; every byte must match that exact gen! */
    const uint8_t gen = st->kv_data[0];
    if (st->df_epoch != ((uint32_t)gen + key_idx * 1000u)) return false;
    for (size_t i = 0u; i < 256u; i++) {
        if (st->kv_data[i] != (uint8_t)(gen ^ (uint8_t)i)) return false;
    }
    for (size_t i = 0u; i < 128u; i++) {
        if (st->gdn_s_data[i] != (uint8_t)((gen + 0x5Au) ^ (uint8_t)i)) return false;
    }
    return true;
}

typedef struct tsan_visit_ctx {
    uint32_t key_idx;
    bool     ok;
} tsan_visit_ctx_t;

static int tsan_pc_visit(void *user, const q4_prefix_state_t *st,
                         uint32_t matched_len, uint8_t anchor_kind, bool from_ram) {
    (void)anchor_kind; (void)from_ram;
    tsan_visit_ctx_t *vc = (tsan_visit_ctx_t *)user;
    vc->ok = (matched_len == 16u) && verify_gen_state(st, vc->key_idx);
    return 0;
}

static void *tsan_pc_writer_thread(void *arg) {
    tsan_pc_ctx_t *ctx = (tsan_pc_ctx_t *)arg;
    uint8_t kv[256], gdn[128];
    for (uint32_t iter = 0u; iter < 40u; iter++) {
        uint32_t k = iter % TSAN_KEYS;
        uint8_t gen = (uint8_t)((iter * 7u + k * 3u + 1u) & 0xFFu);
        for (size_t i = 0u; i < sizeof(kv); i++)  kv[i]  = (uint8_t)(gen ^ (uint8_t)i);
        for (size_t i = 0u; i < sizeof(gdn); i++) gdn[i] = (uint8_t)((gen + 0x5Au) ^ (uint8_t)i);
        q4_prefix_state_t st;
        memset(&st, 0, sizeof(st));
        st.kv_format    = Q4_KV_FMT_K8V4_G64;
        st.seq_len      = 16u;
        st.df_epoch     = (uint32_t)gen + k * 1000u;
        st.kv_bytes     = sizeof(kv);
        st.kv_data      = kv;
        st.gdn_s_bytes  = sizeof(gdn);
        st.gdn_s_data   = gdn;
        if (q4_prefix_cache_save(ctx->pc, ctx->keys[k], 16u, Q4_PC_ANCHOR_EXACT, &st) == 0) {
            atomic_fetch_add(&ctx->writes_ok, 1ULL);
        }
    }
    return NULL;
}

static void *tsan_pc_reader_thread(void *arg) {
    tsan_pc_ctx_t *ctx = (tsan_pc_ctx_t *)arg;
    uint32_t it = 0u;
    while (!atomic_load(&ctx->stop) || it < 30u) {
        uint32_t k = it % TSAN_KEYS;
        if ((it & 1u) == 0u) {
            q4_prefix_state_t got;
            uint32_t ml = 0u;
            int rc = q4_prefix_cache_load_best(ctx->pc, ctx->keys[k], 16u, 16u, &got, &ml, NULL);
            if (rc == 1) {
                if (ml != 16u || !verify_gen_state(&got, k)) {
                    atomic_fetch_add(&ctx->corrupt_reads, 1ULL);
                } else {
                    atomic_fetch_add(&ctx->reads_hit, 1ULL);
                }
                q4_prefix_state_free(&got);
            }
        } else {
            tsan_visit_ctx_t vc = { k, false };
            uint32_t ml = 0u; uint8_t ak = 0u; bool fr = false;
            int rc = q4_prefix_cache_load_best_cb(ctx->pc, ctx->keys[k], 16u, 16u,
                                                  tsan_pc_visit, &vc, &ml, &ak, &fr);
            if (rc == 1) {
                if (!vc.ok) atomic_fetch_add(&ctx->corrupt_reads, 1ULL);
                else        atomic_fetch_add(&ctx->reads_hit, 1ULL);
            }
        }
        q4_prefix_cache_stats_t ps;
        q4_prefix_cache_get_stats(ctx->pc, &ps);
        uint32_t dctx = 0u, dep = 0u;
        size_t dsz = 0u;
        (void)q4_prefix_cache_restore_df2_ring(ctx->pc, ctx->keys[k], 16u,
                                               &dctx, &dep, NULL, 0u, &dsz);
        it++;
    }
    return NULL;
}

typedef struct tsan_state_ctx {
    const char         *path;
    q4_cache_identity_t id;
    int32_t             tokens[16];
    _Atomic uint32_t    stop;
    _Atomic uint64_t    writes_ok;
    _Atomic uint64_t    reads_ok;
    _Atomic uint64_t    corrupt_reads;
} tsan_state_ctx_t;

static void *tsan_state_writer(void *arg) {
    tsan_state_ctx_t *ctx = (tsan_state_ctx_t *)arg;
    uint8_t kv[256], gdn[128];
    for (uint32_t iter = 0u; iter < 40u; iter++) {
        uint8_t gen = (uint8_t)((iter * 13u + 5u) & 0xFFu);
        for (size_t i = 0u; i < sizeof(kv); i++)  kv[i]  = (uint8_t)(gen ^ (uint8_t)i);
        for (size_t i = 0u; i < sizeof(gdn); i++) gdn[i] = (uint8_t)((gen + 0x5Au) ^ (uint8_t)i);
        q4_prefix_state_t st;
        memset(&st, 0, sizeof(st));
        st.kv_format   = Q4_KV_FMT_K8V4_G64;
        st.seq_len     = 16u;
        st.df_epoch    = (uint32_t)gen;
        st.kv_bytes    = sizeof(kv);
        st.kv_data     = kv;
        st.gdn_s_bytes = sizeof(gdn);
        st.gdn_s_data  = gdn;
        if (q4_state_file_write_atomic_v41(ctx->path, &ctx->id, ctx->tokens, 16u, &st, NULL) == 0) {
            atomic_fetch_add(&ctx->writes_ok, 1ULL);
        }
    }
    return NULL;
}

static void *tsan_state_reader(void *arg) {
    tsan_state_ctx_t *ctx = (tsan_state_ctx_t *)arg;
    uint32_t it = 0u;
    while (!atomic_load(&ctx->stop) || it < 30u) {
        q4_prefix_state_t got;
        int32_t *gtoks = NULL; uint32_t gnt = 0u;
        int rc = q4_state_file_read_verified_v41(ctx->path, &ctx->id, &got, &gtoks, &gnt);
        if (rc == 0) {
            if (gnt != 16u || !gtoks ||
                memcmp(gtoks, ctx->tokens, sizeof(ctx->tokens)) != 0 ||
                !verify_gen_state(&got, 0u)) {
                atomic_fetch_add(&ctx->corrupt_reads, 1ULL);
            } else {
                atomic_fetch_add(&ctx->reads_ok, 1ULL);
            }
            free(gtoks);
            q4_prefix_state_free(&got);
        } else {
            /* File already exists before threads start -> atomic rename must NEVER yield corrupt read! */
            atomic_fetch_add(&ctx->corrupt_reads, 1ULL);
        }
        it++;
    }
    return NULL;
}

typedef struct tsan_ks_ctx {
    q4_kv_snapshot_store_t *ks;
    int32_t                 keys[TSAN_KEYS][16];
    _Atomic uint32_t        stop;
    _Atomic uint64_t        writes_ok;
    _Atomic uint64_t        reads_hit;
    _Atomic uint64_t        corrupt_reads;
} tsan_ks_ctx_t;

static void *tsan_ks_writer(void *arg) {
    tsan_ks_ctx_t *ctx = (tsan_ks_ctx_t *)arg;
    uint8_t kv[256], gdn[128];
    for (uint32_t iter = 0u; iter < 35u; iter++) {
        uint32_t k = iter % TSAN_KEYS;
        uint8_t gen = (uint8_t)((iter * 11u + k * 5u + 1u) & 0xFFu);
        for (size_t i = 0u; i < sizeof(kv); i++)  kv[i]  = (uint8_t)(gen ^ (uint8_t)i);
        for (size_t i = 0u; i < sizeof(gdn); i++) gdn[i] = (uint8_t)((gen + 0x5Au) ^ (uint8_t)i);
        q4_prefix_state_t st;
        memset(&st, 0, sizeof(st));
        st.kv_format   = Q4_KV_FMT_K8V4_G64;
        st.seq_len     = 16u;
        st.df_epoch    = (uint32_t)gen + k * 1000u;
        st.kv_bytes    = sizeof(kv);
        st.kv_data     = kv;
        st.gdn_s_bytes = sizeof(gdn);
        st.gdn_s_data  = gdn;
        if (q4_kv_snapshot_save(ctx->ks, ctx->keys[k], 16u, (uint8_t)Q4_PC_ANCHOR_EXACT, &st) == 0) {
            atomic_fetch_add(&ctx->writes_ok, 1ULL);
        }
    }
    return NULL;
}

static void *tsan_ks_reader(void *arg) {
    tsan_ks_ctx_t *ctx = (tsan_ks_ctx_t *)arg;
    uint32_t it = 0u;
    while (!atomic_load(&ctx->stop) || it < 30u) {
        uint32_t k = it % TSAN_KEYS;
        q4_prefix_state_t got; uint8_t ak = 0u; uint32_t ml = 0u;
        int rc = ((it & 1u) == 0u)
               ? q4_kv_snapshot_load_exact(ctx->ks, ctx->keys[k], 16u, &got, &ak)
               : q4_kv_snapshot_load_best(ctx->ks, ctx->keys[k], 16u, 16u, &got, &ml, &ak);
        if (rc == 1) {
            if (!verify_gen_state(&got, k)) {
                atomic_fetch_add(&ctx->corrupt_reads, 1ULL);
            } else {
                atomic_fetch_add(&ctx->reads_hit, 1ULL);
            }
            q4_prefix_state_free(&got);
        } else if (rc < 0) {
            atomic_fetch_add(&ctx->corrupt_reads, 1ULL);
        }
        q4_kv_snapshot_stats_t kst;
        q4_kv_snapshot_get_stats(ctx->ks, &kst);
        it++;
    }
    return NULL;
}

static void test_09_tsan_concurrent_stress(const char *root) {
    q4_cache_identity_t id;
    make_identity(&id, "Qwen4-35B-A3B-v4.1", "qwen4-bpe-248320",
                  "v4.1-compact-2.00bpw", 1000000.0, 40u, 2u, 256u);

    /* 9a. Concurrent .q4pc v1 & .q4state v2 dir stress (max_entries=3 forces active LRU eviction!) */
    for (int mode = 0; mode < 2; mode++) {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/t9_pc_m%d", root, mode);
        q4_prefix_cache_t *pc = q4_prefix_cache_open_v41(dir, &id, 3u, 64u, (mode == 1),
                                                         8u, 8u, Q4_MOE_CAL_OFF);
        CHECK(pc != NULL, "T9a open_v41 for TSan stress");
        q4_prefix_cache_set_ram_slots(pc, (mode == 0) ? 0u : 2u); /* test both mmap & RAM+disk */

        tsan_pc_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.pc = pc;
        for (uint32_t k = 0u; k < TSAN_KEYS; k++) {
            for (uint32_t i = 0u; i < 16u; i++) ctx.keys[k][i] = (int32_t)(8000u + k * 64u + i);
        }
        atomic_init(&ctx.stop, 0u);
        atomic_init(&ctx.writes_ok, 0ULL);
        atomic_init(&ctx.reads_hit, 0ULL);
        atomic_init(&ctx.corrupt_reads, 0ULL);

        pthread_t wth[3], rth[4];
        for (int i = 0; i < 3; i++) pthread_create(&wth[i], NULL, tsan_pc_writer_thread, &ctx);
        for (int i = 0; i < 4; i++) pthread_create(&rth[i], NULL, tsan_pc_reader_thread, &ctx);
        for (int i = 0; i < 3; i++) pthread_join(wth[i], NULL);
        atomic_store(&ctx.stop, 1u);
        for (int i = 0; i < 4; i++) pthread_join(rth[i], NULL);

        uint64_t cr = 99ULL;
        CHECK(q4_prefix_cache_get_corrupt_rejected(pc, &cr) == 0 && cr == 0ULL,
              "T9a zero corrupt_rejected during concurrent load/save/evict");
        CHECK(atomic_load(&ctx.writes_ok) == 120ULL &&
              atomic_load(&ctx.reads_hit) > 0ULL &&
              atomic_load(&ctx.corrupt_reads) == 0ULL &&
              count_tmp_files(dir) == 0u,
              "T9a concurrent .q4pc/.q4state stress: 120 writes, >0 verified hits, 0 torn/corrupt reads");
        q4_prefix_cache_close(pc);
    }

    /* 9b. Concurrent standalone .q4state atomic overwrite stress (single target path!) */
    {
        char dir[512], spath[560];
        snprintf(dir, sizeof(dir), "%s/t9_standalone", root);
        CHECK(mkdir(dir, 0700) == 0, "T9b mkdir");
        snprintf(spath, sizeof(spath), "%s/hot.q4state", dir);

        tsan_state_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.path = spath;
        ctx.id   = id;
        for (uint32_t i = 0u; i < 16u; i++) ctx.tokens[i] = (int32_t)(9000u + i);
        atomic_init(&ctx.stop, 0u);
        atomic_init(&ctx.writes_ok, 0ULL);
        atomic_init(&ctx.reads_ok, 0ULL);
        atomic_init(&ctx.corrupt_reads, 0ULL);

        /* Seed initial valid file before launching readers */
        uint8_t kv0[256], gdn0[128];
        for (size_t i = 0u; i < sizeof(kv0); i++)  kv0[i]  = (uint8_t)(1u ^ (uint8_t)i);
        for (size_t i = 0u; i < sizeof(gdn0); i++) gdn0[i] = (uint8_t)((1u + 0x5Au) ^ (uint8_t)i);
        q4_prefix_state_t st0;
        memset(&st0, 0, sizeof(st0));
        st0.kv_format = Q4_KV_FMT_K8V4_G64; st0.seq_len = 16u; st0.df_epoch = 1u;
        st0.kv_bytes = sizeof(kv0); st0.kv_data = kv0;
        st0.gdn_s_bytes = sizeof(gdn0); st0.gdn_s_data = gdn0;
        CHECK(q4_state_file_write_atomic_v41(spath, &id, ctx.tokens, 16u, &st0, NULL) == 0,
              "T9b seed initial hot.q4state");

        pthread_t wth[3], rth[4];
        for (int i = 0; i < 3; i++) pthread_create(&wth[i], NULL, tsan_state_writer, &ctx);
        for (int i = 0; i < 4; i++) pthread_create(&rth[i], NULL, tsan_state_reader, &ctx);
        for (int i = 0; i < 3; i++) pthread_join(wth[i], NULL);
        atomic_store(&ctx.stop, 1u);
        for (int i = 0; i < 4; i++) pthread_join(rth[i], NULL);

        CHECK(atomic_load(&ctx.writes_ok) == 120ULL &&
              atomic_load(&ctx.reads_ok) >= 120ULL &&
              atomic_load(&ctx.corrupt_reads) == 0ULL &&
              count_tmp_files(dir) == 0u,
              "T9b concurrent standalone .q4state overwrite: 0 torn/failed reads, 0 orphan .tmp");
    }

    /* 9c. Concurrent .q4ks store stress under tight LRU budget (16 KiB -> active eviction!) */
    {
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/t9_ks", root);
        q4_kv_snapshot_store_t *ks = q4_kv_snapshot_open_v41(dir, &id, 16384ULL);
        CHECK(ks != NULL, "T9c open_v41 .q4ks for TSan stress");

        tsan_ks_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.ks = ks;
        for (uint32_t k = 0u; k < TSAN_KEYS; k++) {
            for (uint32_t i = 0u; i < 16u; i++) ctx.keys[k][i] = (int32_t)(7000u + k * 64u + i);
        }
        atomic_init(&ctx.stop, 0u);
        atomic_init(&ctx.writes_ok, 0ULL);
        atomic_init(&ctx.reads_hit, 0ULL);
        atomic_init(&ctx.corrupt_reads, 0ULL);

        pthread_t wth[3], rth[4];
        for (int i = 0; i < 3; i++) pthread_create(&wth[i], NULL, tsan_ks_writer, &ctx);
        for (int i = 0; i < 4; i++) pthread_create(&rth[i], NULL, tsan_ks_reader, &ctx);
        for (int i = 0; i < 3; i++) pthread_join(wth[i], NULL);
        atomic_store(&ctx.stop, 1u);
        for (int i = 0; i < 4; i++) pthread_join(rth[i], NULL);

        q4_kv_snapshot_stats_t kst;
        q4_kv_snapshot_get_stats(ks, &kst);
        CHECK(atomic_load(&ctx.writes_ok) == 105ULL &&
              atomic_load(&ctx.reads_hit) > 0ULL &&
              atomic_load(&ctx.corrupt_reads) == 0ULL &&
              kst.corrupt_rejected == 0ULL &&
              kst.evictions > 0ULL &&
              kst.total_disk_bytes <= 16384ULL &&
              count_tmp_files(dir) == 0u,
              "T9c concurrent .q4ks stress: 105 writes, LRU evictions, 0 corrupt, 0 torn reads");
        q4_kv_snapshot_close(ks);
    }
}

int main(void) {
    char root_tmpl[] = "/tmp/q4_v41_livingcache_XXXXXX";
    char *root = mkdtemp(root_tmpl);
    if (!root) {
        fprintf(stderr, "[FAIL] mkdtemp failed: %s\n", strerror(errno));
        return 1;
    }

    test_01_identity_validation_and_derivation();
    test_02_valid_roundtrip_and_perms(root);
    test_03_single_bit_payload_flip(root);
    test_04_header_tamper_and_downgrade(root);
    test_05_cross_quant_and_cross_model_isolation(root);
    test_06_adversarial_sizes_and_truncation(root);
    test_07_symlink_attacks_and_orphans(root);
    test_08_atomic_overwrite_durability(root);
    test_09_tsan_concurrent_stress(root);

    rm_tree_shallow(root);

    printf("=== test_v41_livingcache_hardening: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
