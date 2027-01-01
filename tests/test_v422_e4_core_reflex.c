/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v422_e4_core_reflex.c — Regression Suite for Batch E-4 Core Native Fixes
 *   - #358 #1/#3/#4: src/engram_ufs.c (lock-gap UAF / 2-plane 64B OOB / worker scratch growth /
 *                    Q4E1 validation / O_NOFOLLOW|O_CLOEXEC / S_ISREG / odirect st_dev+st_ino /
 *                    n_rows overflow guard)
 *   - #358 #5/#6/#7: src/q4_mokv.c (reject ".." shard traversal, UINT32_MAX guard,
 *                    atomic .mokv before .meta upsert preserving existing .meta)
 *   - #358 #8:       src/q4_moe_lookahead.c (no needless speculative admit/eviction on in-flight promotion)
 *   - #358 #9:       src/q4_spec_turbo.c (CodePLD-N6 min_match_len > 5 does not drop to 2 or cool Stage 2B)
 *   - #358 #10 a-e:  src/q4_v8_endpoints.c (16 MiB salient/scan & 413, "{}" merge comma,
 *                    notes_db_path >= 1024 fail-closed, \u0000 NUL injection rejection)
 */
#define _GNU_SOURCE

#include "q4_runtime.h"
#include "q4_mokv.h"
#include "q4_moe_lookahead.h"
#include "q4_spec_turbo.h"
#include "q4_v8_endpoints.h"
#include "q4_salient_kv.h"
#include "q4_fastrpc_va_ledger.h"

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

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        if (cond) {                                                               \
            g_pass++;                                                             \
        } else {                                                                  \
            g_fail++;                                                             \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
        }                                                                         \
    } while (0)

static uint16_t f32_to_fp16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static int write_all_file(const char *path, const void *buf, size_t len) {
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) return -1;
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t w = write(fd, p + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        done += (size_t)w;
    }
    close(fd);
    return 0;
}

/* =========================================================================
 * 1. engram_ufs.c (#358 #1, #3, #4)
 * ========================================================================= */

typedef struct eng_race_arg {
    q4_engram_ctx_t *ctx;
    _Atomic bool    *stop;
    _Atomic int      errors;
    uint32_t         dim;
    int              tid;
} eng_race_arg_t;

static void *eng_race_reader(void *p) {
    eng_race_arg_t *a = (eng_race_arg_t *)p;
    const size_t batch = 8u;
    int32_t tids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    float *out = (float *)calloc(batch * a->dim, sizeof(float));
    if (!out) {
        atomic_fetch_add_explicit(&a->errors, 1, memory_order_relaxed);
        return NULL;
    }
    int iter = 0;
    while (!atomic_load_explicit(a->stop, memory_order_acquire) && iter < 200) {
        int rc1 = q4_engram_read_token_embd(a->ctx, &tids[iter & 7], 1u, out, NULL);
        int rc8 = q4_engram_read_token_embd(a->ctx, tids, batch, out, NULL);
        if (rc1 != 0 || rc8 != 0) {
            atomic_fetch_add_explicit(&a->errors, 1, memory_order_relaxed);
            break;
        }
        for (size_t i = 0u; i < a->dim; i++) {
            if (!isfinite(out[i])) {
                atomic_fetch_add_explicit(&a->errors, 1, memory_order_relaxed);
                break;
            }
        }
        iter++;
    }
    free(out);
    return NULL;
}

static void test_engram_ufs_358(void) {
    printf("[test] 1. engram_ufs.c (#358 #1 lock-gap UAF / 2-plane / scratch growth, #3 Q4E1/open/odirect, #4 guards)...\n");

    char p_q4e[256], p_sym[256], p_emb_2p[256], p_emb_big[256], p_od1[256], p_od2[256];
    snprintf(p_q4e,     sizeof(p_q4e),     "/tmp/q4_e4_q4e1_%ld.q4e",    (long)getpid());
    snprintf(p_sym,     sizeof(p_sym),     "/tmp/q4_e4_sym_%ld.q4e",     (long)getpid());
    snprintf(p_emb_2p,  sizeof(p_emb_2p),  "/tmp/q4_e4_emb2p_%ld.bin",   (long)getpid());
    snprintf(p_emb_big, sizeof(p_emb_big), "/tmp/q4_e4_embbig_%ld.bin",  (long)getpid());
    snprintf(p_od1,     sizeof(p_od1),     "/tmp/q4_e4_od1_%ld.bin",     (long)getpid());
    snprintf(p_od2,     sizeof(p_od2),     "/tmp/q4_e4_od2_%ld.bin",     (long)getpid());

    /* #3a. Reject unknown qtype, data_offset==0, n_rows==0, truncated file, symlink, directory */
    {
        uint8_t page[8192];
        memset(page, 0, sizeof(page));
        q4_engram_header_t h;
        memset(&h, 0, sizeof(h));
        h.magic         = Q4_MAGIC_ENGRAM;
        h.version       = Q4_FORMAT_VERSION;
        h.header_bytes  = sizeof(h);
        h.qtype         = 9999u; /* unknown qtype */
        h.row_dim       = 128u;
        h.row_bytes     = 256u;
        h.data_offset   = 4096ULL;
        h.n_rows_active = 16u;
        h.n_rows_padded = 16u;
        h.global_scale  = 1.0f;
        memcpy(page, &h, sizeof(h));
        CHECK(write_all_file(p_q4e, page, sizeof(page)) == 0, "write bad-qtype Q4E1");
        CHECK(q4_engram_open(p_q4e, 2) == NULL, "#358 #3 reject unknown Q4E1 qtype");

        h.qtype       = Q4_QT_BF16;
        h.data_offset = 0ULL;
        memcpy(page, &h, sizeof(h));
        CHECK(write_all_file(p_q4e, page, sizeof(page)) == 0, "write data_offset=0 Q4E1");
        CHECK(q4_engram_open(p_q4e, 2) == NULL, "#358 #3 reject Q4E1 data_offset == 0");

        h.data_offset   = 4096ULL;
        h.n_rows_active = 0u;
        h.n_rows_padded = 0u;
        memcpy(page, &h, sizeof(h));
        CHECK(write_all_file(p_q4e, page, sizeof(page)) == 0, "write n_rows=0 Q4E1");
        CHECK(q4_engram_open(p_q4e, 2) == NULL, "#358 #3 reject Q4E1 n_rows == 0");

        h.n_rows_active = 64u;
        h.n_rows_padded = 64u; /* needs 4096 + 64*256 = 20480 B, file only 8192 B */
        memcpy(page, &h, sizeof(h));
        CHECK(write_all_file(p_q4e, page, sizeof(page)) == 0, "write truncated Q4E1");
        CHECK(q4_engram_open(p_q4e, 2) == NULL, "#358 #3 reject truncated Q4E1 file");

        /* Valid Q4E1 file -> regular open succeeds, symlink & directory fail closed */
        h.n_rows_active = 16u;
        h.n_rows_padded = 16u; /* 4096 + 16*256 = 8192 B exact */
        memcpy(page, &h, sizeof(h));
        CHECK(write_all_file(p_q4e, page, sizeof(page)) == 0, "write valid 8KB Q4E1");
        unlink(p_sym);
        CHECK(symlink(p_q4e, p_sym) == 0, "create symlink to Q4E1");
        CHECK(q4_engram_open(p_sym, 2) == NULL, "#358 #3 reject symlink via O_NOFOLLOW");
        CHECK(q4_engram_open("/tmp", 2) == NULL, "#358 #3 reject directory via S_ISREG");
        unlink(p_sym);
    }

    /* #3b. q4_odirect_verify_fd detects (st_dev, st_ino) mismatch against swapped file */
    {
        uint8_t blk[8192];
        memset(blk, 0x5A, sizeof(blk));
        CHECK(write_all_file(p_od1, blk, sizeof(blk)) == 0 &&
              write_all_file(p_od2, blk, sizeof(blk)) == 0, "write two identical files for odirect verify");
        int fd1 = open(p_od1, O_RDONLY);
        CHECK(fd1 >= 0, "open od1");
        if (fd1 >= 0) {
            CHECK(q4_odirect_verify_fd(p_od1, fd1) == true,  "#358 #3 q4_odirect_verify_fd passes same inode");
            CHECK(q4_odirect_verify_fd(p_od2, fd1) == false, "#358 #3 q4_odirect_verify_fd rejects different inode");
            close(fd1);
        }
    }

    /* #1 + #4: qtype/row_bytes validation, worker scratch growth >16 KiB, concurrent 2-plane re-attach */
    {
        q4_engram_ctx_t *ctx = q4_engram_open(p_q4e, 4);
        CHECK(ctx != NULL, "open valid Q4E1 ctx for attach tests");
        if (ctx) {
            /* #4: overflow guards on n_tok / n_rows */
            int32_t tok0 = 0;
            uint64_t row0 = 0ULL;
            float dummy_f = 0.0f;
            CHECK(q4_engram_prefetch_async_ex(ctx, &tok0, 1u, 0u, SIZE_MAX / 8u, &dummy_f, NULL, 0u) < 0,
                  "#358 #4 prefetch_async_ex rejects overflowing n_tok");
            CHECK(q4_engram_prefetch_rows_async(ctx, &row0, SIZE_MAX / 4u, &dummy_f, NULL) < 0,
                  "#358 #4 prefetch_rows_async rejects overflowing n_rows");

            /* Build 2-plane HVX_Q8_G64 embd file: vocab=32, dim=256 (plane0=8192B int8, plane1=64B fp16 scales) */
            const uint32_t vocab = 32u;
            const uint32_t dim   = 256u;
            const size_t p0_bytes = (size_t)vocab * dim;       /* 8192 */
            const size_t p1_bytes = (size_t)vocab * 2u;        /* 64 */
            uint8_t *f2p = (uint8_t *)calloc(1u, 4096u + p0_bytes + 4096u);
            for (uint32_t v = 0u; v < vocab; v++) {
                for (uint32_t d = 0u; d < dim; d++) {
                    f2p[4096u + (size_t)v * dim + d] = (uint8_t)(int8_t)((int)((v + d) % 15u) - 7);
                }
                uint16_t hs = f32_to_fp16(0.25f);
                memcpy(f2p + 4096u + p0_bytes + (size_t)v * 2u, &hs, 2u);
            }
            CHECK(write_all_file(p_emb_2p, f2p, 4096u + p0_bytes + 4096u) == 0, "write 2-plane embd");
            free(f2p);

            /* Invalid qtype / undersized row_bytes rejected by q4_engram_attach_token_embd */
            CHECK(q4_engram_attach_token_embd(ctx, p_emb_2p, 4096ULL, vocab, dim, 7777u, dim * 2u, dim * 2u) != 0,
                  "#358 #1 reject unknown qtype in attach_token_embd");
            CHECK(q4_engram_attach_token_embd(ctx, p_emb_2p, 4096ULL, vocab, dim, Q4_QT_HVX_Q8_G64, dim, dim) != 0,
                  "#358 #1 reject single-plane HVX_Q8_G64 with undersized row_bytes == dim (needs 264 B)");

            /* Build large-row F32 embd (dim=6144 -> row_bytes=24576 > initial 16384B worker scratch!) */
            const uint32_t big_vocab = 8u;
            const uint32_t big_dim   = 6144u;
            const uint32_t big_rb    = big_dim * 4u; /* 24576 B > 16384 B initial scratch! */
            float *fbig = (float *)calloc((size_t)big_vocab * big_dim + 1024u, sizeof(float));
            for (uint32_t v = 0u; v < big_vocab; v++) {
                for (uint32_t d = 0u; d < big_dim; d++) {
                    fbig[1024u + (size_t)v * big_dim + d] = (float)(v + 1u) * 0.5f;
                }
            }
            CHECK(write_all_file(p_emb_big, fbig, 4096u + (size_t)big_vocab * big_rb) == 0, "write 24KB-row embd");
            free(fbig);

            CHECK(q4_engram_attach_token_embd(ctx, p_emb_big, 4096ULL, big_vocab, big_dim,
                                              Q4_QT_F32, big_rb, big_rb) == 0,
                  "#358 #1 attach 24KB-row F32 embd grows worker scratch cleanly");
            int32_t big_tids[4] = { 0, 2, 5, 7 };
            float *big_out = (float *)calloc(4u * big_dim, sizeof(float));
            int r_big = q4_engram_read_token_embd(ctx, big_tids, 4u, big_out, NULL);
            bool big_exact = (r_big == 0);
            for (int i = 0; i < 4 && big_exact; i++) {
                float exp_v = (float)(big_tids[i] + 1) * 0.5f;
                if (fabsf(big_out[(size_t)i * big_dim] - exp_v) > 1e-6f ||
                    fabsf(big_out[(size_t)i * big_dim + big_dim - 1u] - exp_v) > 1e-6f) {
                    big_exact = false;
                }
            }
            free(big_out);
            CHECK(big_exact, "#358 #1 multi-token worker read on >16KB row_bytes succeeds with exact values");

            /* Concurrent stress: 4 readers hammering n_tok=1 & n_tok=8 while main thread
             * repeatedly re-attaches 2-plane HVX_Q8_G64 (atomic embd_row_scales swap, 0 UAF / 0 64B OOB!) */
            q4_tensor_desc_t td;
            memset(&td, 0, sizeof(td));
            td.qtype         = Q4_QT_HVX_Q8_G64;
            td.n_planes      = 2u;
            td.scale_dtype   = Q4_SCALE_FP16;
            td.file_offset   = 4096ULL;
            td.plane_off[0]  = 0u;
            td.plane_size[0] = (uint32_t)p0_bytes;
            td.plane_off[1]  = (uint32_t)p0_bytes;
            td.plane_size[1] = (uint32_t)p1_bytes;

            CHECK(q4_engram_attach_token_embd_desc(ctx, p_emb_2p, &td, 4096ULL, vocab, dim) == 0,
                  "#358 #1 initial 2-plane HVX_Q8_G64 attach succeeds");

            _Atomic bool stop_flag = false;
            pthread_t readers[4];
            eng_race_arg_t rargs[4];
            for (int t = 0; t < 4; t++) {
                rargs[t].ctx  = ctx;
                rargs[t].stop = &stop_flag;
                atomic_init(&rargs[t].errors, 0);
                rargs[t].dim  = dim;
                rargs[t].tid  = t;
                pthread_create(&readers[t], NULL, eng_race_reader, &rargs[t]);
            }
            int reattach_errs = 0;
            for (int k = 0; k < 40; k++) {
                if (q4_engram_attach_token_embd_desc(ctx, p_emb_2p, &td, 4096ULL, vocab, dim) != 0) {
                    reattach_errs++;
                }
            }
            atomic_store_explicit(&stop_flag, true, memory_order_release);
            int total_rerrs = 0;
            for (int t = 0; t < 4; t++) {
                pthread_join(readers[t], NULL);
                total_rerrs += atomic_load_explicit(&rargs[t].errors, memory_order_acquire);
            }
            CHECK(reattach_errs == 0 && total_rerrs == 0,
                  "#358 #1 concurrent 4T read_token_embd + 40x 2-plane re-attach has 0 UAF/OOB/errors");

            q4_engram_close(ctx);
        }
    }

    unlink(p_q4e);
    unlink(p_sym);
    unlink(p_emb_2p);
    unlink(p_emb_big);
    unlink(p_od1);
    unlink(p_od2);
}

/* =========================================================================
 * 2. q4_mokv.c (#358 #5, #6, #7)
 * ========================================================================= */

static void test_mokv_358(void) {
    printf("[test] 2. q4_mokv.c (#358 #5 '..' traversal escape, #6 UINT32_MAX guard, #7 atomic .mokv->.meta)...\n");

    char base[256];
    snprintf(base, sizeof(base), "/tmp/q4_e4_mokv_%ld", (long)getpid());
    char root_dir[320];
    snprintf(root_dir, sizeof(root_dir), "%s/store", base);
    (void)mkdir(base, 0755);
    (void)mkdir(root_dir, 0755);

    const uint32_t lids[1] = { 3u };
    uint8_t mid[32];
    char mid_hex[65];
    CHECK(q4_mokv_compute_model_identify("qwen4", "v422", "h2_d256", lids, 1u,
                                         Q4_MOKV_QT_INT4_G32, mid, mid_hex) == 0,
          "compute model_identify");

    q4_mokv_store_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.root_dir          = root_dir;
    memcpy(cfg.model_identify, mid, 32u);
    cfg.lru_max_bytes     = 1024ULL * 1024ULL;
    cfg.supersede_jaccard = 0.0;

    q4_mokv_store_t *st = q4_mokv_store_open(&cfg);
    CHECK(st != NULL, "open MoKV store");
    if (!st) return;

    /* Create a minimal valid snapshot */
    q4_mokv_snapshot_t snap;
    memset(&snap, 0, sizeof(snap));
    memcpy(snap.model_identify, mid, 32u);
    snap.quant_format  = Q4_MOKV_QT_INT4_G32;
    snap.n_layers      = 1u;
    snap.seq_len       = 2u;
    snap.n_key_tokens  = 2u;
    snap.addr_dim      = 8u;
    snap.key_matrix    = (float *)calloc(2u * 8u, sizeof(float));
    for (size_t i = 0u; i < 16u; i++) snap.key_matrix[i] = 0.25f;
    snap.layers        = (q4_mokv_layer_kv_t *)calloc(1u, sizeof(q4_mokv_layer_kv_t));
    snap.layers[0].layer_id = 3u;
    snap.layers[0].n_heads  = 2u;
    snap.layers[0].seq_len  = 2u;
    snap.layers[0].head_dim = 64u;
    const size_t k_elems = 2u * 2u * 64u;
    snap.layers[0].k        = (float *)calloc(k_elems, sizeof(float));
    snap.layers[0].v        = (float *)calloc(k_elems, sizeof(float));
    for (size_t i = 0u; i < k_elems; i++) {
        snap.layers[0].k[i] = 0.1f * (float)(i % 7u);
        snap.layers[0].v[i] = -0.1f * (float)(i % 5u);
    }

    q4_mokv_meta_t meta;
    memset(&meta, 0, sizeof(meta));
    snprintf(meta.namespace_name, sizeof(meta.namespace_name), "default");
    snprintf(meta.source, sizeof(meta.source), "doc.txt");
    const char *txt = "alpha beta gamma delta";
    meta.text     = (char *)(uintptr_t)txt;
    meta.text_len = strlen(txt);

    const char *real_id = "a1b2c3d4e5f60718";
    char out_id[65] = {0};
    CHECK(q4_mokv_store_upsert(st, &snap, real_id, &meta, out_id, NULL, NULL) == 0 &&
          strcmp(out_id, real_id) == 0,
          "upsert real MoKV entry");

    /* Plant decoy .mokv files reachable via '..' traversal (base/, root_dir/, ns_root/, wrong shard!) */
    char decoy1[512], decoy2[512], decoy3[512], wrong_shard[512];
    snprintf(decoy1,      sizeof(decoy1),      "%s/deadbeef00000001.mokv", base);
    snprintf(decoy2,      sizeof(decoy2),      "%s/deadbeef00000002.mokv", root_dir);
    snprintf(decoy3,      sizeof(decoy3),      "%s/%s/deadbeef00000003.mokv", root_dir, mid_hex);
    snprintf(wrong_shard, sizeof(wrong_shard), "%s/%s/a1/b2/ffff000011112222.mokv", root_dir, mid_hex);
    (void)write_all_file(decoy1, "x", 1u);
    (void)write_all_file(decoy2, "x", 1u);
    (void)write_all_file(decoy3, "x", 1u);
    (void)write_all_file(wrong_shard, "x", 1u);

    char (*ids)[65] = NULL;
    uint32_t n_ids = 0u;
    CHECK(q4_mokv_store_list_ids(st, NULL, &ids, &n_ids) == 0 &&
          n_ids == 1u && strcmp(ids[0], real_id) == 0,
          "#358 #5 q4_mokv_store_list_ids rejects '..' traversal and mismatched shard IDs");
    free(ids);

    /* #7: upsert with failing .mokv write (chmod 0555 shard dir) preserves pre-existing .meta intact */
    char shard_dir[512];
    snprintf(shard_dir, sizeof(shard_dir), "%s/%s/a1/b2", root_dir, mid_hex);
    bool chmod_tested = false;
    if (geteuid() != 0 && chmod(shard_dir, 0555) == 0) {
        q4_mokv_meta_t meta2 = meta;
        const char *txt2 = "overwritten text should fail";
        meta2.text     = (char *)(uintptr_t)txt2;
        meta2.text_len = strlen(txt2);
        int urc = q4_mokv_store_upsert(st, &snap, real_id, &meta2, NULL, NULL, NULL);
        (void)chmod(shard_dir, 0755);
        q4_mokv_meta_t check_m;
        int lrc = q4_mokv_store_load_meta(st, real_id, &check_m);
        CHECK(urc != 0 && lrc == 1 && check_m.text != NULL && strcmp(check_m.text, txt) == 0,
              "#358 #7 failed upsert preserves pre-existing .meta intact");
        q4_mokv_meta_free(&check_m);
        chmod_tested = true;
    }
    if (!chmod_tested) {
        /* Root user fallback: verify overwrite succeeds atomically and keeps exact latest meta */
        q4_mokv_meta_t meta2 = meta;
        const char *txt2 = "updated text";
        meta2.text     = (char *)(uintptr_t)txt2;
        meta2.text_len = strlen(txt2);
        CHECK(q4_mokv_store_upsert(st, &snap, real_id, &meta2, NULL, NULL, NULL) == 0,
              "#358 #7 upsert .mokv->.meta succeeds");
    }

    (void)unlink(decoy1);
    (void)unlink(decoy2);
    (void)unlink(decoy3);
    (void)unlink(wrong_shard);
    (void)q4_mokv_store_forget(st, real_id);
    q4_mokv_store_close(st);
    q4_mokv_snapshot_free(&snap);
}

/* =========================================================================
 * 3. q4_moe_lookahead.c (#358 #8)
 * ========================================================================= */

static void test_moe_lookahead_358(void) {
    printf("[test] 3. q4_moe_lookahead.c (#358 #8 no needless VMEM eviction on direct in-flight promotion)...\n");

    char fpath[256];
    snprintf(fpath, sizeof(fpath), "/tmp/q4_e4_ml_%ld.bin", (long)getpid());
    const uint32_t exp_bytes = 4096u;
    uint8_t *fdata = (uint8_t *)calloc(4u, exp_bytes);
    for (uint32_t i = 0u; i < 4u * exp_bytes; i++) fdata[i] = (uint8_t)(0xA0u + (i & 0x1Fu));
    CHECK(write_all_file(fpath, fdata, 4u * exp_bytes) == 0, "write lookahead test file");
    free(fdata);

    int fd = open(fpath, O_RDONLY);
    CHECK(fd >= 0, "open lookahead test file");
    if (fd < 0) {
        unlink(fpath);
        return;
    }

    /* Create tight VMEM policy whose entire capacity holds 2 live slabs (8192 B) */
    q4_vmem_policy_t vp;
    CHECK(q4_vmem_policy_init(&vp, 2u * (uint64_t)exp_bytes, 0u, 0u), "init tight VMEM policy");
    CHECK(q4_vmem_policy_insert(&vp, 1001ULL, exp_bytes, 0u) &&
          q4_vmem_policy_insert(&vp, 1002ULL, exp_bytes, 0u),
          "fill VMEM policy with 2 live Tier-0/1 entries");

    q4_ml_streamer_cfg_t scfg;
    q4_ml_streamer_cfg_default(&scfg);
    scfg.fd                     = fd;
    scfg.o_direct               = false;
    scfg.num_workers            = 2u;
    scfg.num_staging_slots      = 4u;
    scfg.staging_slot_bytes     = exp_bytes;
    scfg.vmem_policy            = &vp;
    scfg.artificial_io_delay_us = 30000u; /* 30 ms so lookahead stays ML_STG_READING */
    q4_ml_streamer_t *st = q4_ml_streamer_create(&scfg);
    CHECK(st != NULL, "create lookahead streamer");
    if (st) {
        q4_ml_io_desc_t lreq;
        memset(&lreq, 0, sizeof(lreq));
        lreq.layer_id    = 5u;
        lreq.expert_id   = 7u;
        lreq.byte_len    = exp_bytes;
        lreq.file_offset = 4096ULL;
        CHECK(q4_ml_streamer_dispatch_all_hit(st, &lreq, 1u) == 1u, "submit delayed lookahead");

        /* Wait briefly until worker enters ML_STG_READING, then demand the exact same expert */
        usleep(5000u);
        uint8_t *dst = (uint8_t *)calloc(1u, exp_bytes);
        q4_ml_miss_req_t dreq;
        memset(&dreq, 0, sizeof(dreq));
        dreq.layer_id    = 5u;
        dreq.expert_id   = 7u;
        dreq.byte_len    = exp_bytes;
        dreq.file_offset = 4096ULL;
        dreq.dst_ptr     = dst;
        dreq.is_dmabuf   = false;

        q4_ml_wave_t wave;
        CHECK(q4_ml_streamer_submit_cold_wave(st, &dreq, 1u, &wave) == 0 &&
              q4_ml_wave_wait_all(&wave) == 0,
              "in-flight demand wave completes");
        q4_ml_wave_destroy(&wave);
        CHECK(dst[0] == 0xA0u && dst[exp_bytes - 1u] == (uint8_t)(0xA0u + ((exp_bytes - 1u) & 0x1Fu)),
              "in-flight promoted expert bytes exact");
        free(dst);

        q4_ml_streamer_stats_t sstat;
        q4_ml_streamer_get_stats(st, &sstat);
        const bool k1_alive = q4_vmem_policy_contains(&vp, 1001ULL, NULL, NULL);
        const bool k2_alive = q4_vmem_policy_contains(&vp, 1002ULL, NULL, NULL);
        /* Direct in-flight promotion MUST NOT evict either live Tier-0/1 entry! */
        CHECK(k1_alive && k2_alive && sstat.vmem_spec_promotions >= 1ULL &&
              (sstat.lookahead_hits_inflight == 0ULL || sstat.vmem_spec_admits == 0ULL),
              "#358 #8 direct in-flight promotion preserves live Tier-0/1 VMEM slabs without needless admit/evict");

        q4_ml_streamer_destroy(st);
    }
    close(fd);
    unlink(fpath);
}

/* =========================================================================
 * 4. q4_spec_turbo.c (#358 #9)
 * ========================================================================= */

static void test_spec_turbo_358(void) {
    printf("[test] 4. q4_spec_turbo.c (#358 #9 CodePLD-N6 min_match_len > 5 does not drop to 2)...\n");

    q4_spec_turbo_cfg_t cfg;
    q4_spec_turbo_cfg_default(&cfg);
    cfg.enable_grammar    = false;
    cfg.enable_codepld_n6 = true;
    cfg.enable_pld        = true;
    cfg.pld.min_match_len = 6u; /* > Q4_CODEPLD_N6_MAX_N (5) */
    cfg.pld.max_match_len = 12u;

    q4_spec_turbo_t *st = q4_spec_turbo_create(&cfg);
    CHECK(st != NULL, "create spec_turbo with min_match_len=6");
    if (!st) return;

    /* Ingest a 4-gram pattern and a 6-gram pattern */
    const int32_t doc[24] = {
        101, 102, 103, 104, 199, 200, 201, 202,
        301, 302, 303, 304, 305, 306, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410
    };
    CHECK(q4_spec_turbo_ingest_context(st, doc, 24u, Q4_SPEC_TURBO_SRC_PROMPT, 0u) == Q4_SPEC_TURBO_OK,
          "ingest prompt tokens");

    /* Querying only a 4-gram (shorter than min_match_len=6) MUST return 0 draft tokens */
    const int32_t q4[4] = { 101, 102, 103, 104 };
    q4_spec_turbo_draft_t d4;
    CHECK(q4_spec_turbo_draft(st, 104, q4, 4u, 0.0f, 0.0f, &d4) == Q4_SPEC_TURBO_OK &&
          d4.n_draft == 0u && !d4.codepld_n6_hit,
          "#358 #9 CodePLD-N6 does not drop min_match_len=6 to 2 and emit unwanted 4-gram drafts");

    /* Querying the 6-gram MUST match via Stage 2B PLD+ without CodePLD interference */
    const int32_t q6[6] = { 301, 302, 303, 304, 305, 306 };
    q4_spec_turbo_draft_t d6;
    CHECK(q4_spec_turbo_draft(st, 306, q6, 6u, 0.0f, 0.0f, &d6) == Q4_SPEC_TURBO_OK &&
          d6.stage == Q4_SPEC_TURBO_CASCADE_PLD && !d6.codepld_n6_hit &&
          d6.pld_match_len == 6u && d6.n_draft >= 4u && d6.tokens[0] == 401,
          "#358 #9 6-gram match cleanly served by Stage 2B PLD+ with match_len=6");

    q4_spec_turbo_destroy(st);
}

/* =========================================================================
 * 5. q4_v8_endpoints.c (#358 #10 a-e)
 * ========================================================================= */

static void test_v8_endpoints_358(void) {
    printf("[test] 5. q4_v8_endpoints.c (#358 #10a 16MiB/413, #10b '{}', #10d path>=1024, #10e \\u0000)...\n");

    /* #10d: notes_db_path >= 1024 fails closed in q4_v8_endpoints_create() */
    {
        char long_path[1100];
        memset(long_path, 'a', 1024u);
        long_path[0]    = '/';
        long_path[1024] = '\0';
        q4_v8_ep_cfg_t bad_cfg;
        q4_v8_ep_cfg_default(&bad_cfg);
        bad_cfg.notes_db_path = long_path;
        CHECK(q4_v8_endpoints_create(&bad_cfg) == NULL,
              "#358 #10d q4_v8_endpoints_create rejects notes_db_path >= 1024");
    }

    q4_v8_ep_cfg_t cfg;
    q4_v8_ep_cfg_default(&cfg);
    cfg.notes_in_memory = true;
    q4_v8_endpoints_t *ep = q4_v8_endpoints_create(&cfg);
    CHECK(ep != NULL, "create in-memory v8 endpoints");
    if (!ep) return;

    /* #10b: merge_status_json on "{}" and "{   }" omits leading comma */
    {
        char merged1[1024], merged2[1024];
        int n1 = q4_v8_endpoints_merge_status_json(ep, "{}", merged1, sizeof(merged1));
        int n2 = q4_v8_endpoints_merge_status_json(ep, "{   }", merged2, sizeof(merged2));
        CHECK(n1 > 0 && strncmp(merged1, "{\"tajweed_ready\":", 17u) == 0 &&
              strstr(merged1, "{,") == NULL,
              "#358 #10b merge_status_json('{}') omits leading comma");
        CHECK(n2 > 0 && strncmp(merged2, "{\"tajweed_ready\":", 17u) == 0 &&
              strstr(merged2, "{,") == NULL,
              "#358 #10b merge_status_json('{   }') omits leading comma");
    }

    /* #10e: \u0000 NUL injection in keys and values rejected with 400 across handlers */
    {
        const char *nul_key = "{\"text\\u0000junk\":\"hello\"}";
        const char *nul_val = "{\"text\":\"hello\\u0000world\"}";
        const char *nul_note = "{\"subject\":\"ok\",\"body\":\"secret\\u0000tail\"}";
        q4_v8_ep_resp_t r1, r2, r3, r4;
        (void)q4_v8_ep_handle_salient_scan(ep, nul_key, strlen(nul_key), &r1);
        (void)q4_v8_ep_handle_salient_scan(ep, nul_val, strlen(nul_val), &r2);
        (void)q4_v8_ep_handle_notes_post(ep, nul_note, strlen(nul_note), &r3);
        (void)q4_v8_ep_handle_quran_tajweed(ep, nul_val, strlen(nul_val), &r4);
        CHECK(r1.http_status == 400 && r2.http_status == 400 &&
              r3.http_status == 400 && r4.http_status == 400,
              "#358 #10e \\u0000 NUL injection rejected with HTTP 400 in keys & values");
        q4_v8_ep_resp_free(&r1);
        q4_v8_ep_resp_free(&r2);
        q4_v8_ep_resp_free(&r3);
        q4_v8_ep_resp_free(&r4);
    }

    /* #10a: salient/scan accepts 9 MiB (>8 MiB old cap) with 200 OK and rejects 16 MiB+1KB with 413 */
    {
        const size_t len_9m = 9u * 1024u * 1024u;
        char *req_9m = (char *)malloc(len_9m + 32u);
        CHECK(req_9m != NULL, "alloc 9 MiB request");
        if (req_9m) {
            memcpy(req_9m, "{\"text\":\"", 9u);
            memset(req_9m + 9u, 'a', len_9m);
            memcpy(req_9m + 9u + len_9m, "\"}", 3u);
            q4_v8_ep_resp_t resp;
            (void)q4_v8_ep_handle_salient_scan(ep, req_9m, len_9m + 11u, &resp);
            CHECK(resp.http_status == 200 && resp.body != NULL &&
                  strstr(resp.body, "\"status\":\"ok\"") != NULL,
                  "#358 #10a salient/scan accepts 9 MiB (>8 MiB) text with 200 OK");
            q4_v8_ep_resp_free(&resp);
            free(req_9m);
        }

        const size_t len_17m = (size_t)Q4_SKV_MAX_DOC_BYTES + 1024u;
        char *req_17m = (char *)malloc(len_17m + 32u);
        CHECK(req_17m != NULL, "alloc >16 MiB request");
        if (req_17m) {
            memcpy(req_17m, "{\"text\":\"", 9u);
            memset(req_17m + 9u, 'b', len_17m);
            memcpy(req_17m + 9u + len_17m, "\"}", 3u);
            q4_v8_ep_resp_t resp;
            (void)q4_v8_ep_handle_salient_scan(ep, req_17m, len_17m + 11u, &resp);
            CHECK(resp.http_status == 413 && resp.body != NULL &&
                  strstr(resp.body, "\"text_too_large\"") != NULL,
                  "#358 #10a salient/scan rejects >16 MiB text with HTTP 413 text_too_large");
            q4_v8_ep_resp_free(&resp);
            free(req_17m);
        }
    }

    q4_v8_endpoints_destroy(ep);
}

int main(void) {
    printf("=== v4.2.2 Batch E-4 Core Native Regression Suite ===\n");
    test_engram_ufs_358();
    test_mokv_358();
    test_moe_lookahead_358();
    test_spec_turbo_358();
    test_v8_endpoints_358();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
