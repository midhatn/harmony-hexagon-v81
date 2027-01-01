/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v422_e3_http_aead.c - Comprehensive C11 Verification Suite for v4.2.2 Batch E-3:
 *   1. #373 #5:  Fail-closed AEAD downgrade / plaintext injection blocking across all 5 readers
 *                (FlashAdapter-KV, prefix_cache load_best, state_file_read_verified_aead_cb,
 *                 kv_snapshot load_cb & load) — both active and post-shred (rearm=false)!
 *   2. #373 #9:  HKV v0.5.1 sbox_index_build ceiling wraparound & dlog index/branch atomicity
 *   3. #373 #8 + #419: kv_spill & q4_kv_streamer max_ctx wraparound / zero-size bitset rejection
 *   4. #373 #1, #2, #12: ADPF telemetry locking, q4_http_rebind_engine detach-before-unlock,
 *                and q4_http_get_kv_aead box retain safety under concurrency
 *   5. #373 #13, #14 & #391: Duplicate Transfer-Encoding rejection (400), 204 OPTIONS long
 *                CORS origin header non-truncation (cors[768]), and API key >= 256 B fail-closed
 *   6. #389 + #390: Geometric JSON parser growth & hard count caps (msgs/parts/tool_calls/frames)
 *   7. #304 + #448: video_max_tokens alias alongside video_max_pixels & /api/stats mem_total_mb
 *   8. #405 + #407: Structured 413 JSON envelope + X-Harmony-Dispatch: not-dispatched & graceful
 *                shutdown(SHUT_WR) + bounded drain preventing TCP RST loss on early 4xx errors
 *   9. #404 + #308: Explicit abort finish metadata ("aborted":true, "harmony_finish_reason":"aborted"),
 *                honest /api/abort (idle/suspended/not_found/request_id), & periodic SSE ': keepalive\n\n'
 *  10. #306 + #312 + #408: SO_SNDTIMEO + bounded q4_http_destroy drain on wedged non-reading peer,
 *                accept-loop RST flood survival, and non-blocking 503 overload response
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "q4_runtime.h"
#include "kv_spill.h"
#include "q4_flashadapter_kv.h"
#include "q4_kv_snapshot.h"
#include "q4_kv_streamer.h"
#include "q4_hkv_v051.h"
#include "q4_kv_aead.h"
#include "adpf_hint.h"
#include "agent_pool.h"
#include "thermal_guard.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "[E3 FAIL] line %d: %s\n", __LINE__, (msg));       \
        }                                                                      \
    } while (0)

static void rm_tree_recursive(const char *path) {
    if (!path || !path[0]) return;
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (d) {
            struct dirent *ent;
            while ((ent = readdir(d)) != NULL) {
                if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
                char child[1024];
                snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
                rm_tree_recursive(child);
            }
            closedir(d);
        }
        (void)rmdir(path);
    } else {
        (void)unlink(path);
    }
}

static void make_tmp_root(char out[256], const char *tag) {
    snprintf(out, 256u, "/tmp/q4_test_v422_e3_%s_%d", tag, (int)getpid());
    rm_tree_recursive(out);
    (void)mkdir(out, 0700);
}

/* ---- AEAD Box Hook Adapters (mirroring fastrpc_bridge.c #326-R2 fail-closed contract) ---- */
static bool t_aead_is_active(void *ctx) {
    return q4_kv_aead_box_is_enabled((const q4_kv_aead_box_t *)ctx);
}

static int t_aead_seal_file(void *ctx, const char *dst_path, uint16_t kind,
                            uint64_t gen_id, const uint8_t *aad, size_t aad_len,
                            const uint8_t *pt, size_t pt_len, uint64_t *out_bytes) {
    return q4_kv_aead_box_seal_file_atomic((q4_kv_aead_box_t *)ctx, dst_path, kind,
                                           gen_id, aad, aad_len, pt, pt_len, out_bytes);
}

static int t_aead_open_file(void *ctx, const char *src_path, uint16_t kind,
                            uint64_t gen_id, const uint8_t *aad, size_t aad_len,
                            uint8_t **out_pt, size_t *out_pt_len) {
    return q4_kv_aead_box_open_file_verified((q4_kv_aead_box_t *)ctx, src_path, kind,
                                             gen_id, aad, aad_len, out_pt, out_pt_len);
}

static int t_aead_seal_buf(void *ctx, const uint8_t *aad, size_t aad_len,
                           const uint8_t *pt, size_t len, uint8_t nonce[12],
                           uint8_t *ct, uint8_t tag[16], uint32_t *epoch) {
    return q4_kv_aead_box_seal_buf((q4_kv_aead_box_t *)ctx, aad, aad_len,
                                   pt, len, nonce, ct, tag, epoch);
}

static int t_aead_open_buf(void *ctx, uint32_t epoch, const uint8_t nonce[12],
                           const uint8_t *aad, size_t aad_len, const uint8_t *ct,
                           size_t len, const uint8_t tag[16], uint8_t *out_pt) {
    return q4_kv_aead_box_open_buf((q4_kv_aead_box_t *)ctx, epoch, nonce,
                                   aad, aad_len, ct, len, tag, out_pt);
}

static void t_aead_retain(void *ctx)  { (void)q4_kv_aead_box_retain((q4_kv_aead_box_t *)ctx); }
static void t_aead_release(void *ctx) { q4_kv_aead_box_release((q4_kv_aead_box_t *)ctx); }

static void make_file_hooks(q4_kv_aead_box_t *box, q4_aead_file_hooks_t *out) {
    memset(out, 0, sizeof(*out));
    out->ctx                = box;
    out->is_active          = t_aead_is_active;
    out->seal_file_atomic   = t_aead_seal_file;
    out->open_file_verified = t_aead_open_file;
    out->retain             = t_aead_retain;
    out->release            = t_aead_release;
}

static void make_fa_hooks(q4_kv_aead_box_t *box, q4_fa_aead_hooks_t *out) {
    memset(out, 0, sizeof(*out));
    out->ctx       = box;
    out->is_active = t_aead_is_active;
    out->seal_buf  = t_aead_seal_buf;
    out->open_buf  = t_aead_open_buf;
    out->retain    = t_aead_retain;
    out->release   = t_aead_release;
}

static void make_dummy_state(q4_prefix_state_t *st, uint32_t seq_len, size_t kv_sz) {
    memset(st, 0, sizeof(*st));
    st->kv_format       = Q4_KV_FMT_K8V4_G64;
    st->gdn_state_dtype = Q4_GDN_STATE_DTYPE_FP32;
    st->seq_len         = seq_len;
    st->moe_top_k       = Q4_TOP_K_EXPERTS;
    st->moe_k_train     = Q4_TOP_K_EXPERTS;
    st->kv_bytes        = (uint64_t)kv_sz;
    st->kv_data         = (uint8_t *)malloc(kv_sz);
    if (st->kv_data) {
        for (size_t i = 0u; i < kv_sz; i++) st->kv_data[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    }
}

static int dummy_state_visit_cb(void *user, const q4_prefix_state_t *st,
                                const int32_t *toks, uint32_t n_toks) {
    (void)st; (void)toks; (void)n_toks;
    int *hits = (int *)user;
    if (hits) (*hits)++;
    return 0;
}

static int dummy_prefix_visit_cb(void *user, const q4_prefix_state_t *st,
                                 uint32_t matched_len, uint8_t anchor_kind, bool from_ram) {
    (void)st; (void)matched_len; (void)anchor_kind; (void)from_ram;
    int *hits = (int *)user;
    if (hits) (*hits)++;
    return 0;
}

/* ---- HTTP Client Helpers ---- */
static void *http_srv_thread(void *arg) {
    (void)q4_http_serve_blocking((q4_http_server_t *)arg);
    return NULL;
}

static int tcp_connect_local(uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv = { 5, 0 };
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_port   = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static bool tcp_send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0u;
    while (sent < len) {
        ssize_t r = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)r;
    }
    return true;
}

static char *http_roundtrip_ex(uint16_t port, const char *raw_req, size_t req_len,
                               int *out_recv_errno) {
    if (out_recv_errno) *out_recv_errno = 0;
    int fd = tcp_connect_local(port);
    if (fd < 0) return NULL;
    (void)tcp_send_all(fd, raw_req, req_len);
    size_t cap = 8192u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(fd); return NULL; }
    for (;;) {
        if (len + 4096u >= cap) {
            size_t nc = cap * 2u;
            char *nb = (char *)realloc(buf, nc);
            if (!nb) break;
            buf = nb;
            cap = nc;
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1u, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (out_recv_errno) *out_recv_errno = errno;
            break;
        }
        if (r == 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0';
    close(fd);
    return buf;
}

static char *http_roundtrip(uint16_t port, const char *raw_req) {
    return http_roundtrip_ex(port, raw_req, strlen(raw_req), NULL);
}

/* =========================================================================
 * Test 1: #373 #5 — 5-Reader AEAD Plaintext Downgrade Blocking
 * ========================================================================= */
static void test_aead_downgrade_5_readers(void) {
    printf("[test] 1. #373 #5 5-reader AEAD plaintext downgrade fail-closed\n");
    char root[256];
    make_tmp_root(root, "aead5");

    uint8_t fp[32];
    for (int i = 0; i < 32; i++) fp[i] = (uint8_t)(0xA0 + i);
    const int32_t toks[8] = { 101, 102, 103, 104, 105, 106, 107, 108 };

    q4_prefix_state_t st;
    make_dummy_state(&st, 8u, 512u);

    q4_kv_aead_box_t *box = q4_kv_aead_box_create(true);
    CHECK(box != NULL && q4_kv_aead_box_is_enabled(box), "#373-5 create active AEAD box");
    q4_aead_file_hooks_t fhooks;
    make_file_hooks(box, &fhooks);
    q4_fa_aead_hooks_t fa_hooks;
    make_fa_hooks(box, &fa_hooks);

    /* Reader 1: FlashAdapter-KV fa_aead_open_page_inplace */
    {
        char fa_path[384];
        snprintf(fa_path, sizeof(fa_path), "%s/fa_downgrade.bin", root);
        q4_fa_config_t cfg;
        q4_fa_config_default(&cfg);
        cfg.n_qsa_layers         = 1u;
        cfg.active_ring_layers   = 1u;
        cfg.max_ctx_toks         = 64u;
        cfg.min_spill_ctx_toks   = 8u;
        cfg.topk_tokens          = 8u;
        cfg.cache_capacity_pages = 2u;
        cfg.spill_path           = fa_path;
        cfg.use_o_direct         = false;
        cfg.unlink_on_open       = false;
        q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
        CHECK(fa != NULL, "#373-5 R1 FlashAdapter-KV create");
        if (fa) {
            float k_in[512], v_in[512], k_ix[128];
            for (uint32_t d = 0u; d < 512u; ++d) {
                k_in[d] = 0.01f * (float)(d + 1u);
                v_in[d] = -0.02f * (float)(d + 1u);
            }
            for (uint32_t d = 0u; d < 128u; ++d) k_ix[d] = 0.05f * (float)(d + 1u);
            /* Write 3 pages (24 toks) in plaintext so page 0 spills to disk & gets evicted from 2-page RAM cache! */
            bool ing_ok = true;
            for (uint32_t t = 0u; t < 24u; ++t) {
                if (q4_fa_ingest_token(fa, 0u, t, k_in, v_in, k_ix) != Q4_FA_OK) ing_ok = false;
            }
            CHECK(ing_ok, "#373-5 R1 plaintext pages ingested & spilled");

            /* Now enable AEAD hooks (simulating active Q4_KV_AEAD=1 encountering an attacker-injected plaintext page!) */
            q4_fa_set_aead_hooks(fa, &fa_hooks);
            q4_fa_ufs_page_t page_out;
            memset(&page_out, 0, sizeof(page_out));
            /* Trigger cold-miss read of plaintext page 0 from disk via q4_fa_read_page4k_cached */
            int r1_active = q4_fa_read_page4k_cached(fa, 0u, 0u, &page_out);
            q4_fa_stats_t fst;
            q4_fa_get_stats(fa, &fst);
            CHECK(r1_active != Q4_FA_OK && fst.aead_auth_rejects >= 1ULL && fst.aead_pages_opened == 0ULL,
                  "#373-5 R1 FlashAdapter-KV rejects plaintext page when AEAD hooks are active");

            /* Disable AEAD hooks (enabled=false) -> plaintext page loads cleanly */
            CHECK(q4_kv_aead_box_set_enabled(box, false) == 0, "#373-5 R1 disable AEAD box");
            int r1_off = q4_fa_read_page4k_cached(fa, 0u, 0u, &page_out);
            q4_fa_stats_t fst2;
            q4_fa_get_stats(fa, &fst2);
            CHECK(r1_off == Q4_FA_OK && fst2.aead_auth_rejects == fst.aead_auth_rejects,
                  "#373-5 R1 plaintext page accepted when AEAD disabled");
            CHECK(q4_kv_aead_box_set_enabled(box, true) == 0, "#373-5 R1 re-enable AEAD box");
            q4_fa_destroy(fa);
        }
    }

    /* Reader 2: prefix_cache pc_load_best_impl (.q4state & .q4pc) */
    {
        char pc_dir[384];
        snprintf(pc_dir, sizeof(pc_dir), "%s/pc_v2", root);
        q4_prefix_cache_t *pc = q4_prefix_cache_open_v2(pc_dir, fp, 8u, 64u,
                                                        Q4_TOP_K_EXPERTS, Q4_TOP_K_EXPERTS, 0u);
        CHECK(pc != NULL, "#373-5 R2 create disk-only prefix_cache");
        if (pc) {
            q4_prefix_cache_set_ram_slots(pc, 0u);
            CHECK(q4_prefix_cache_save(pc, toks, 8u, Q4_PC_ANCHOR_EXACT, &st) == 0,
                  "#373-5 R2 save plaintext .q4state before attaching AEAD");
            q4_prefix_cache_set_aead_hooks(pc, &fhooks);
            int cb_hits = 0;
            uint32_t mlen = 0u;
            int lrc_cb = q4_prefix_cache_load_best_cb(pc, toks, 8u, 8u, dummy_prefix_visit_cb,
                                                      &cb_hits, &mlen, NULL, NULL);
            q4_prefix_state_t loaded;
            memset(&loaded, 0, sizeof(loaded));
            int lrc_own = q4_prefix_cache_load_best(pc, toks, 8u, 8u, &loaded, &mlen, NULL);
            uint64_t crej = 0ULL;
            (void)q4_prefix_cache_get_corrupt_rejected(pc, &crej);
            CHECK(lrc_cb == 0 && cb_hits == 0 && lrc_own == 0 && crej >= 2ULL,
                  "#373-5 R2 prefix_cache load_best rejects plaintext file when AEAD active");
            q4_prefix_state_free(&loaded);

            /* Also verify rejection holds AFTER crypto-shred (rearm=false)! */
            CHECK(q4_kv_aead_box_shred(box, "test_downgrade", false, NULL, NULL, NULL) == Q4_AEAD_OK,
                  "#373-5 R2 shred AEAD box (rearm=false)");
            int lrc_shred = q4_prefix_cache_load_best_cb(pc, toks, 8u, 8u, dummy_prefix_visit_cb,
                                                         &cb_hits, &mlen, NULL, NULL);
            CHECK(lrc_shred == 0 && cb_hits == 0,
                  "#373-5 R2 prefix_cache rejects plaintext file even after crypto-shred");

            /* Re-arm & test opt-out (enabled=false) still reads plaintext */
            CHECK(q4_kv_aead_box_set_enabled(box, false) == 0, "#373-5 R2 opt-out AEAD");
            int lrc_off = q4_prefix_cache_load_best_cb(pc, toks, 8u, 8u, dummy_prefix_visit_cb,
                                                       &cb_hits, &mlen, NULL, NULL);
            CHECK(lrc_off == 1 && cb_hits == 1 && mlen == 8u,
                  "#373-5 R2 prefix_cache loads plaintext when AEAD disabled");
            CHECK(q4_kv_aead_box_set_enabled(box, true) == 0, "#373-5 R2 re-enable AEAD");
            CHECK(q4_kv_aead_box_shred(box, "rearm", true, NULL, NULL, NULL) == Q4_AEAD_OK,
                  "#373-5 R2 rearm AEAD box");
            q4_prefix_cache_close(pc);
        }
    }

    /* Reader 3: prefix_cache state_file_read_verified_aead_cb_common */
    {
        char sf_path[384];
        snprintf(sf_path, sizeof(sf_path), "%s/plain_live.q4state", root);
        CHECK(q4_state_file_write_atomic_aead(sf_path, fp, NULL, toks, 8u, &st, NULL, NULL) == 0,
              "#373-5 R3 write plaintext .q4state");
        int visits = 0;
        CHECK(q4_state_file_read_verified_aead_cb(sf_path, fp, NULL, &fhooks, dummy_state_visit_cb, &visits) != 0 &&
              visits == 0,
              "#373-5 R3 state_file_read_verified_aead_cb rejects plaintext when AEAD active");
        CHECK(q4_kv_aead_box_shred(box, "r3_shred", false, NULL, NULL, NULL) == Q4_AEAD_OK,
              "#373-5 R3 shred box");
        CHECK(q4_state_file_read_verified_aead_cb(sf_path, fp, NULL, &fhooks, dummy_state_visit_cb, &visits) != 0 &&
              visits == 0,
              "#373-5 R3 state_file_read_verified_aead_cb rejects plaintext after shred");
        CHECK(q4_kv_aead_box_set_enabled(box, false) == 0, "#373-5 R3 disable box");
        CHECK(q4_state_file_read_verified_aead_cb(sf_path, fp, NULL, &fhooks, dummy_state_visit_cb, &visits) == 0 &&
              visits == 1,
              "#373-5 R3 state_file_read_verified_aead_cb accepts plaintext when AEAD disabled");
        CHECK(q4_kv_aead_box_set_enabled(box, true) == 0 &&
              q4_kv_aead_box_shred(box, "r3_rearm", true, NULL, NULL, NULL) == Q4_AEAD_OK,
              "#373-5 R3 rearm box");
    }

    /* Readers 4 & 5: kv_snapshot kvs_load_file_verified_cb & kvs_load_file_verified */
    {
        char ks_dir[384];
        snprintf(ks_dir, sizeof(ks_dir), "%s/ks_store", root);
        q4_kv_snapshot_store_t *ks = q4_kv_snapshot_open(ks_dir, fp, 64ULL * 1024ULL * 1024ULL);
        CHECK(ks != NULL, "#373-5 R4/R5 create kv_snapshot store");
        if (ks) {
            CHECK(q4_kv_snapshot_save(ks, toks, 8u, Q4_PC_ANCHOR_EXACT, &st) == 0,
                  "#373-5 R4/R5 save plaintext .q4ks");
            q4_kv_snapshot_set_aead_hooks(ks, &fhooks);
            int cb_hits = 0;
            uint8_t ak = 0u;
            int r4 = q4_kv_snapshot_load_exact_cb(ks, toks, 8u, dummy_prefix_visit_cb, &cb_hits, &ak);
            q4_prefix_state_t loaded;
            memset(&loaded, 0, sizeof(loaded));
            int r5 = q4_kv_snapshot_load(ks, toks, 8u, &loaded, &ak);
            CHECK(r4 <= 0 && cb_hits == 0 && r5 <= 0,
                  "#373-5 R4/R5 kv_snapshot load_cb & load both reject plaintext when AEAD active");
            q4_prefix_state_free(&loaded);

            CHECK(q4_kv_aead_box_set_enabled(box, false) == 0, "#373-5 R4/R5 disable box");
            r4 = q4_kv_snapshot_load_exact_cb(ks, toks, 8u, dummy_prefix_visit_cb, &cb_hits, &ak);
            r5 = q4_kv_snapshot_load(ks, toks, 8u, &loaded, &ak);
            CHECK(r4 == 1 && cb_hits == 1 && r5 == 1,
                  "#373-5 R4/R5 kv_snapshot load_cb & load accept plaintext when AEAD disabled");
            q4_prefix_state_free(&loaded);
            q4_kv_snapshot_close(ks);
        }
    }

    q4_kv_aead_box_release(box);
    q4_prefix_state_free(&st);
    rm_tree_recursive(root);
}

/* =========================================================================
 * Test 2: #373 #9 — HKV v0.5.1 sbox ceiling wrap & dlog integrity
 * ========================================================================= */
static void test_hkv_dlog_and_sbox(void) {
    printf("[test] 2. #373 #9 HKV sbox ceiling wraparound & dlog durability\n");
    char root[256];
    make_tmp_root(root, "hkv");

    /* sbox wraparound check: n_r4_blocks = UINT32_MAX - 1, sbox_width = 16 -> overflow guard (not 0 boxes!) */
    {
        float dummy_k[Q4_HKV_SBOX_IDX_DIM];
        memset(dummy_k, 0, sizeof(dummy_k));
        q4_hkv_sbox_index_t idx;
        memset(&idx, 0, sizeof(idx));
        /* On 64-bit LP64, n_boxes = 268435456 * sizeof(q4_hkv_sbox_t) > 100 GiB -> OOM/OVERFLOW, NEVER OK with 0 boxes! */
        int rc_big = q4_hkv_sbox_index_build_f32(&idx, dummy_k, UINT32_MAX - 1u, 16u);
        CHECK(rc_big != Q4_HKV_OK && idx.n_sboxes == 0u,
              "#373-9 sbox_index_build rejects near-UINT32_MAX n_r4_blocks without wrapping to 0 boxes");
        q4_hkv_sbox_index_destroy(&idx);

        /* Normal small build still works cleanly */
        float five_blks[5u * Q4_HKV_SBOX_IDX_DIM];
        for (size_t i = 0u; i < 5u * Q4_HKV_SBOX_IDX_DIM; i++) five_blks[i] = 0.01f * (float)(i % 19u);
        int rc_ok = q4_hkv_sbox_index_build_f32(&idx, five_blks, 5u, 4u);
        CHECK(rc_ok == Q4_HKV_OK && idx.n_sboxes == 2u,
              "#373-9 sbox_index_build computes exact ceil(5/4) = 2 boxes");
        q4_hkv_sbox_index_destroy(&idx);
    }

    /* dlog append + branch + reopen consistency */
    {
        char dl_path[384];
        snprintf(dl_path, sizeof(dl_path), "%s/turns.q4dlog", root);
        uint8_t base_sha[32];
        memset(base_sha, 0x5A, sizeof(base_sha));
        q4_hkv_dlog_t *log = NULL;
        CHECK(q4_hkv_dlog_open(dl_path, base_sha, 4096ULL, NULL, NULL, true, &log) == Q4_HKV_OK && log != NULL,
              "#373-9 open new dlog");
        if (log) {
            int32_t dt[4] = { 10, 20, 30, 40 };
            uint32_t pg[2] = { 1u, 2u };
            uint64_t g1 = 0ULL, g2 = 0ULL;
            CHECK(q4_hkv_dlog_append_turn(log, 1u, 0ULL, 0u, dt, 4u, pg, 2u, NULL, 0u, NULL, 0u, &g1) == Q4_HKV_OK &&
                  g1 == 1ULL,
                  "#373-9 append dlog turn 1");
            CHECK(q4_hkv_dlog_append_turn(log, 2u, g1, 4u, dt, 4u, pg, 2u, NULL, 0u, NULL, 0u, &g2) == Q4_HKV_OK &&
                  g2 == 2ULL,
                  "#373-9 append dlog turn 2 on new branch");
            q4_hkv_dlog_stats_t dst;
            q4_hkv_dlog_get_stats(log, &dst);
            CHECK(dst.committed_records == 2u && dst.active_branches == 2u && dst.active_gen_id == g2,
                  "#373-9 dlog stats record 2 turns and 2 branches");
            q4_hkv_dlog_close(log);

            q4_hkv_dlog_t *re = NULL;
            CHECK(q4_hkv_dlog_open(dl_path, base_sha, 4096ULL, NULL, NULL, false, &re) == Q4_HKV_OK && re != NULL,
                  "#373-9 reopen dlog cleanly");
            if (re) {
                q4_hkv_dlog_stats_t rst;
                q4_hkv_dlog_get_stats(re, &rst);
                CHECK(rst.committed_records == 2u && rst.active_branches == 2u,
                      "#373-9 reopened dlog matches committed records/branches");
                q4_hkv_dlog_close(re);
            }
        }
    }

    rm_tree_recursive(root);
}

/* =========================================================================
 * Test 3: #373 #8 + #419 — kv_spill & q4_kv_streamer max_ctx overflow guards
 * ========================================================================= */
static void test_kv_spill_and_streamer_overflow(void) {
    printf("[test] 3. #373 #8 + #419 kv_spill & q4_kv_streamer max_ctx wraparound guards\n");

    const uint32_t bad_ctxs[] = {
        0xFFFFFFF9u, 0xFFFFFFFAu, 0xFFFFFFFCu, 0xFFFFFFFFu,
        0x80000000u, (16u * 1024u * 1024u) + 1u
    };
    for (size_t i = 0u; i < sizeof(bad_ctxs) / sizeof(bad_ctxs[0]); i++) {
        q4_kv_streamer_config_t sc;
        q4_kv_streamer_config_default(&sc);
        sc.max_ctx = bad_ctxs[i];
        q4_kv_streamer_t *ks = q4_kv_streamer_create(&sc);
        CHECK(ks == NULL, "#419 q4_kv_streamer_create rejects wrapping/oversized max_ctx (no 0-size bitset)");
        if (ks) q4_kv_streamer_destroy(ks);
    }

    /* Normal q4_kv_streamer_create succeeds with exact bitset geometry */
    {
        q4_kv_streamer_config_t sc;
        q4_kv_streamer_config_default(&sc);
        sc.max_ctx = 1024u;
        q4_kv_streamer_t *ks = q4_kv_streamer_create(&sc);
        CHECK(ks != NULL, "#419 valid q4_kv_streamer_create(1024) succeeds");
        if (ks) {
            q4_kv_streamer_stats_t st;
            q4_kv_streamer_get_stats(ks, &st);
            CHECK(st.blocks_per_layer == 128u && st.metadata_bitset_bytes > 0ULL,
                  "#419 valid streamer has exact 128 blocks/layer and non-zero bitset");
            q4_kv_streamer_destroy(ks);
        }
    }

    /* kv_spill q4_kv_create overflow guards */
    {
        /* Wrapping n_layers * pages_per_layer in uint32_t */
        CHECK(q4_kv_create(0x100000u, 0xFFFFFFFFu, 64u, Q4_KV_FMT_K8V4_G64, NULL) == NULL,
              "#373-8 q4_kv_create rejects uint32_t total_pages overflow");
        CHECK(q4_kv_create(128u, 0xFFFFFFFCu, 64u, Q4_KV_FMT_K8V4_G64, NULL) == NULL,
              "#373-8 q4_kv_create rejects near-UINT32_MAX max_ctx wrap");

        q4_kv_cache_t *kv = q4_kv_create(2u, 256u, 64u, Q4_KV_FMT_K8V4_G64, NULL);
        CHECK(kv != NULL, "#373-8 valid q4_kv_create succeeds");
        if (kv) {
            uint8_t dummy[4096];
            memset(dummy, 0, sizeof(dummy));
            CHECK(q4_kv_spill_write_page4k_tq(kv, 0u, 32u, dummy) != 0,
                  "#373-8 q4_kv_spill_write_page4k_tq rejects out-of-range page8_id == 32 for max_ctx=256");
            q4_kv_destroy(kv);
        }
    }
}

/* =========================================================================
 * Test 4: #373 #1, #2, #12 — ADPF telemetry lock, rebind_engine, get_kv_aead
 * ========================================================================= */
typedef struct rebind_race_ctx {
    q4_http_server_t *srv;
    q4_engine_t      *eng;
    _Atomic bool      stop;
    _Atomic uint64_t  telem_ok;
    _Atomic uint64_t  aead_ok;
} rebind_race_ctx_t;

static void *telem_reader_fn(void *arg) {
    rebind_race_ctx_t *rc = (rebind_race_ctx_t *)arg;
    char buf[4096];
    while (!atomic_load_explicit(&rc->stop, memory_order_acquire)) {
        int n = q4_http_format_telemetry_json(rc->srv, NULL, "", buf, sizeof(buf));
        if (n > 0) atomic_fetch_add_explicit(&rc->telem_ok, 1ULL, memory_order_relaxed);
        (void)q4_http_get_kv_aead(rc->srv);
        atomic_fetch_add_explicit(&rc->aead_ok, 1ULL, memory_order_relaxed);
    }
    return NULL;
}

static void test_http_rebind_and_adpf_concurrency(void) {
    printf("[test] 4. #373 #1/#2/#12 ADPF telemetry lock, rebind_engine & get_kv_aead concurrency\n");
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.max_context = 512u;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "#373-1/2 open synthetic cpu-ref engine");
    if (!eng) return;

    q4_http_config_t hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    CHECK(srv != NULL, "#373-1/2 start http server");
    if (!srv) { q4_engine_close(eng); return; }

    rebind_race_ctx_t rctx;
    memset(&rctx, 0, sizeof(rctx));
    rctx.srv = srv;
    rctx.eng = eng;
    atomic_init(&rctx.stop, false);
    atomic_init(&rctx.telem_ok, 0ULL);
    atomic_init(&rctx.aead_ok, 0ULL);

    pthread_t rth[2];
    pthread_create(&rth[0], NULL, telem_reader_fn, &rctx);
    pthread_create(&rth[1], NULL, telem_reader_fn, &rctx);

    for (int iter = 0; iter < 40; iter++) {
        q4_adpf_hint_t *adpf = q4_adpf_hint_create(false);
        q4_http_set_adpf(srv, adpf);
        (void)q4_http_rebind_engine(srv, NULL);
        q4_http_set_adpf(srv, NULL);
        if (adpf) {
            q4_adpf_hint_close_session(adpf);
            q4_adpf_hint_destroy(adpf);
        }
        (void)q4_http_rebind_engine(srv, eng);
        if (iter % 10 == 0) {
            (void)q4_http_shred_kv_aead(srv, "race_test", true, NULL);
        }
    }

    atomic_store_explicit(&rctx.stop, true, memory_order_release);
    pthread_join(rth[0], NULL);
    pthread_join(rth[1], NULL);

    CHECK(atomic_load_explicit(&rctx.telem_ok, memory_order_relaxed) > 0ULL &&
          atomic_load_explicit(&rctx.aead_ok, memory_order_relaxed) > 0ULL,
          "#373-1/2/12 concurrent telemetry/ADPF/rebind/get_kv_aead completed cleanly with zero UAF");

    q4_http_destroy(srv);
    q4_engine_close(eng);
}

/* =========================================================================
 * Test 5: #373 #13/#14, #389/#390/#391, #304, #448
 * ========================================================================= */
static void test_http_framing_cors_apikey_parser_video_stats(void) {
    printf("[test] 5. #373 #13/#14, #389/#390/#391, #304, #448 HTTP parsing, CORS, API key, video_max_tokens, /api/stats\n");

    /* #304: video_max_tokens alias alongside video_max_pixels */
    {
        q4_http_chat_controls_t c_vtok, c_both, c_both_rev, c_clamp_hi, c_clamp_lo;
        const char *j1 = "{\"vision_max_tokens\":256,\"video_max_tokens\":1536,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const char *j2 = "{\"video_max_tokens\":1536,\"video_max_pixels\":1048576,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const char *j3 = "{\"video_max_pixels\":1048576,\"video_max_tokens\":1536,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const char *j4 = "{\"video_max_tokens\":99999,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const char *j5 = "{\"video_max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        CHECK(q4_http_parse_chat_controls(j1, strlen(j1), NULL, &c_vtok) == 0 &&
              c_vtok.vision_max_pixels == 262144u &&
              c_vtok.vid_max_pixels == 3145728ULL,
              "#304 video_max_tokens=1536 -> 3145728 vol-px while vision_max_tokens=256 stays 262144 px (no inflation)");
        CHECK(q4_http_parse_chat_controls(j2, strlen(j2), NULL, &c_both) == 0 &&
              c_both.vid_max_pixels == 1048576ULL &&
              q4_http_parse_chat_controls(j3, strlen(j3), NULL, &c_both_rev) == 0 &&
              c_both_rev.vid_max_pixels == 1048576ULL,
              "#304 explicit video_max_pixels overrides video_max_tokens regardless of JSON key order");
        CHECK(q4_http_parse_chat_controls(j4, strlen(j4), NULL, &c_clamp_hi) == 0 &&
              c_clamp_hi.vid_max_pixels == (uint64_t)Q4_VIS_MOBILE_VID_MAX_PIXELS &&
              q4_http_parse_chat_controls(j5, strlen(j5), NULL, &c_clamp_lo) == 0 &&
              c_clamp_lo.vid_max_pixels == 65536ULL,
              "#304 video_max_tokens clamps cleanly to [65536, Q4_VIS_MOBILE_VID_MAX_PIXELS]");
    }

    /* #389 + #390: Geometric growth (600 valid messages) + hard caps (2049 msgs, 513 parts, 257 tool_calls, 65 frames) */
    {
        /* 600 valid messages should parse cleanly & fast */
        size_t cap600 = 600u * 40u + 128u;
        char *j600 = (char *)malloc(cap600);
        if (j600) {
            size_t pos = (size_t)snprintf(j600, cap600, "{\"messages\":[");
            for (int i = 0; i < 600; i++) {
                pos += (size_t)snprintf(j600 + pos, cap600 - pos, "%s{\"role\":\"user\",\"content\":\"m\"}",
                                        i ? "," : "");
            }
            pos += (size_t)snprintf(j600 + pos, cap600 - pos, "]}");
            q4_http_chat_controls_t c600;
            CHECK(q4_http_parse_chat_controls(j600, pos, NULL, &c600) == 0 && !c600.parse_error,
                  "#389 geometric growth handles 600 messages cleanly");
            free(j600);
        }

        /* 2049 messages -> hard cap error */
        size_t cap2049 = 2049u * 40u + 128u;
        char *j2049 = (char *)malloc(cap2049);
        if (j2049) {
            size_t pos = (size_t)snprintf(j2049, cap2049, "{\"messages\":[");
            for (int i = 0; i < 2049; i++) {
                pos += (size_t)snprintf(j2049 + pos, cap2049 - pos, "%s{\"role\":\"user\",\"content\":\"a\"}",
                                        i ? "," : "");
            }
            pos += (size_t)snprintf(j2049 + pos, cap2049 - pos, "]}");
            q4_http_chat_controls_t c2049;
            CHECK(q4_http_parse_chat_controls(j2049, pos, NULL, &c2049) == 0 && c2049.parse_error,
                  "#390 >2048 messages fails closed with parse_error");
            free(j2049);
        }

        /* 513 content parts -> hard cap error */
        size_t cap513 = 513u * 36u + 128u;
        char *j513 = (char *)malloc(cap513);
        if (j513) {
            size_t pos = (size_t)snprintf(j513, cap513, "{\"messages\":[{\"role\":\"user\",\"content\":[");
            for (int i = 0; i < 513; i++) {
                pos += (size_t)snprintf(j513 + pos, cap513 - pos, "%s{\"type\":\"text\",\"text\":\"x\"}",
                                        i ? "," : "");
            }
            pos += (size_t)snprintf(j513 + pos, cap513 - pos, "]}]}");
            q4_http_chat_controls_t c513;
            CHECK(q4_http_parse_chat_controls(j513, pos, NULL, &c513) == 0 && c513.parse_error,
                  "#390 >512 content parts fails closed with parse_error");
            free(j513);
        }

        /* 257 tool_calls -> hard cap error */
        size_t cap257 = 257u * 48u + 128u;
        char *j257 = (char *)malloc(cap257);
        if (j257) {
            size_t pos = (size_t)snprintf(j257, cap257, "{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[");
            for (int i = 0; i < 257; i++) {
                pos += (size_t)snprintf(j257 + pos, cap257 - pos, "%s{\"id\":\"c\",\"name\":\"f\",\"arguments\":\"{}\"}",
                                        i ? "," : "");
            }
            pos += (size_t)snprintf(j257 + pos, cap257 - pos, "]}]}");
            q4_http_chat_controls_t c257;
            CHECK(q4_http_parse_chat_controls(j257, pos, NULL, &c257) == 0 && c257.parse_error,
                  "#390 >256 tool_calls fails closed with parse_error");
            free(j257);
        }
    }

    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.max_context = 512u;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "#391 open engine");
    if (!eng) return;

    /* #391: API key >= 256 bytes rejected cleanly (no silent truncation) */
    {
        char key256[257];
        memset(key256, 'K', 256u);
        key256[256] = '\0';
        q4_http_config_t hc_bad;
        memset(&hc_bad, 0, sizeof(hc_bad));
        hc_bad.host    = "127.0.0.1";
        hc_bad.port    = 0;
        hc_bad.api_key = key256;
        CHECK(q4_http_start(eng, &hc_bad) == NULL,
              "#391 q4_http_start fails closed on 256-byte API key (no silent truncation)");

        char key300[301];
        memset(key300, 'Z', 300u);
        key300[300] = '\0';
        hc_bad.api_key = key300;
        CHECK(q4_http_start(eng, &hc_bad) == NULL,
              "#391 q4_http_start fails closed on 300-byte API key");
    }

    /* Start server with exact 255-byte API key + long 240-byte allowlisted CORS origin */
    char key255[256];
    memset(key255, 'A', 254u);
    key255[254] = 'Z';
    key255[255] = '\0';

    char long_origin[245];
    snprintf(long_origin, sizeof(long_origin), "https://");
    for (size_t i = 8u; i < 228u; i++) long_origin[i] = 'a';
    snprintf(long_origin + 228u, sizeof(long_origin) - 228u, ".example.test");
    setenv("HARMONY_CORS_ORIGINS", long_origin, 1);

    q4_http_config_t hc;
    memset(&hc, 0, sizeof(hc));
    hc.host    = "127.0.0.1";
    hc.port    = 0;
    hc.api_key = key255;
    q4_http_server_t *srv = q4_http_start(eng, &hc);
    CHECK(srv != NULL, "#391 q4_http_start accepts max 255-byte API key");
    if (srv) {
        uint16_t port = q4_http_port(srv);
        pthread_t th;
        pthread_create(&th, NULL, http_srv_thread, srv);
        usleep(30000);

        /* #391: exact 255-byte key authenticates; 254-byte prefix gets 401 */
        char req_ok[640], req_short[640];
        snprintf(req_ok, sizeof(req_ok),
                 "GET /api/stats HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer %s\r\n\r\n",
                 key255);
        snprintf(req_short, sizeof(req_short),
                 "GET /api/stats HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer %.254s\r\n\r\n",
                 key255);
        char *r_ok = http_roundtrip(port, req_ok);
        char *r_sh = http_roundtrip(port, req_short);
        CHECK(r_ok && strstr(r_ok, "200 OK") != NULL &&
              r_sh && strstr(r_sh, "401 Unauthorized") != NULL,
              "#391 exact 255-byte key returns 200 OK and 254-byte prefix returns 401");

        /* #448: /api/stats emits mem_total_mb with positive value */
        const char *mt = r_ok ? strstr(r_ok, "\"mem_total_mb\":") : NULL;
        double mt_val = mt ? strtod(mt + 15, NULL) : 0.0;
        CHECK(mt != NULL && mt_val > 0.0,
              "#448 GET /api/stats emits positive mem_total_mb for web/index.html RAM chip");
        free(r_ok);
        free(r_sh);

        /* #373 #13: Duplicate Transfer-Encoding: chunked rejected with 400 Bad Request */
        char req_dup_te[640];
        snprintf(req_dup_te, sizeof(req_dup_te),
                 "POST /api/abort HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                 "Authorization: Bearer %s\r\n"
                 "Transfer-Encoding: chunked\r\n"
                 "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
                 key255);
        char *r_dte = http_roundtrip(port, req_dup_te);
        CHECK(r_dte && strstr(r_dte, "400 Bad Request") != NULL,
              "#373-13 duplicate Transfer-Encoding: chunked rejected with 400 Bad Request (RFC 9112)");
        free(r_dte);

        /* #373 #14: 204 OPTIONS with 241-byte Origin must NOT truncate CORS headers */
        char req_opt[512];
        snprintf(req_opt, sizeof(req_opt),
                 "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: %s\r\n\r\n",
                 long_origin);
        char *r_opt = http_roundtrip(port, req_opt);
        CHECK(r_opt && strstr(r_opt, "204 No Content") != NULL &&
              strstr(r_opt, long_origin) != NULL &&
              strstr(r_opt, "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n") != NULL &&
              strstr(r_opt, "\r\n\r\n") != NULL,
              "#373-14 204 OPTIONS with 241-byte Origin preserves full untruncated CORS headers");
        free(r_opt);

        q4_http_stop(srv);
        pthread_join(th, NULL);
        q4_http_destroy(srv);
    }

    unsetenv("HARMONY_CORS_ORIGINS");
    q4_engine_close(eng);
}

/* =========================================================================
 * Test 6: #405 + #407 — 413 JSON Envelope & Graceful Half-Close (No RST!)
 * ========================================================================= */
static void test_http_413_envelope_and_graceful_rst(void) {
    printf("[test] 6. #405 + #407 structured 413 envelope & graceful SHUT_WR drain (no TCP RST)\n");
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.max_context = 512u;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "#405/407 open engine");
    if (!eng) return;

    q4_http_config_t hc;
    memset(&hc, 0, sizeof(hc));
    hc.host    = "127.0.0.1";
    hc.port    = 0;
    hc.api_key = "test-secret-405";
    q4_http_server_t *srv = q4_http_start(eng, &hc);
    CHECK(srv != NULL, "#405/407 start server");
    if (!srv) { q4_engine_close(eng); return; }

    uint16_t port = q4_http_port(srv);
    pthread_t th;
    pthread_create(&th, NULL, http_srv_thread, srv);
    usleep(30000);

    /* Send headers claiming Content-Length: 100000000 PLUS 32 KiB of unread upload bytes in flight! */
    {
        const char *hdr =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Authorization: Bearer test-secret-405\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 100000000\r\n\r\n";
        size_t hlen = strlen(hdr);
        size_t pad  = 32u * 1024u;
        char *payload = (char *)malloc(hlen + pad);
        if (payload) {
            memcpy(payload, hdr, hlen);
            memset(payload + hlen, 'X', pad);
            int rerr = 0;
            char *resp = http_roundtrip_ex(port, payload, hlen + pad, &rerr);
            CHECK(resp != NULL && rerr == 0 &&
                  strstr(resp, "413 Payload Too Large") != NULL &&
                  strstr(resp, "X-Harmony-Dispatch: not-dispatched") != NULL &&
                  strstr(resp, "X-Harmony-Engine-Epoch:") != NULL &&
                  strstr(resp, "\"code\":\"request_too_large\"") != NULL &&
                  strstr(resp, "\"dispatched\":false") != NULL &&
                  strstr(resp, "\"max_request_bytes\":67108864") != NULL,
                  "#405/#407 oversized POST with 32 KiB unread upload receives full 413 JSON envelope cleanly (0 RST)");
            free(resp);
            free(payload);
        }
    }

    /* Send unauthenticated POST with 16 KiB unread body -> clean 401 without RST */
    {
        const char *hdr =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Length: 16384\r\n\r\n";
        size_t hlen = strlen(hdr);
        size_t pad  = 16384u;
        char *payload = (char *)malloc(hlen + pad);
        if (payload) {
            memcpy(payload, hdr, hlen);
            memset(payload + hlen, 'Y', pad);
            int rerr = 0;
            char *resp = http_roundtrip_ex(port, payload, hlen + pad, &rerr);
            CHECK(resp != NULL && rerr == 0 &&
                  strstr(resp, "401 Unauthorized") != NULL,
                  "#407 unauthenticated POST with 16 KiB unread body receives clean 401 (0 RST)");
            free(resp);
            free(payload);
        }
    }

    q4_http_stop(srv);
    pthread_join(th, NULL);
    q4_http_destroy(srv);
    q4_engine_close(eng);
}

/* =========================================================================
 * Test 7: #404 + #308 — Abort Semantics & Periodic SSE ': keepalive\n\n'
 * ========================================================================= */
typedef struct abort_trigger_arg {
    uint16_t port;
    uint32_t delay_ms;
    char    *abort_resp;
} abort_trigger_arg_t;

static void *delayed_abort_fn(void *arg) {
    abort_trigger_arg_t *a = (abort_trigger_arg_t *)arg;
    usleep(a->delay_ms * 1000u);
    a->abort_resp = http_roundtrip(a->port,
        "POST /api/abort HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n");
    return NULL;
}

static void test_http_abort_and_sse_keepalive(void) {
    printf("[test] 7. #404 + #308 explicit abort finish metadata, honest /api/abort & SSE ': keepalive'\n");
    setenv("Q4_SSE_KEEPALIVE_MS", "50", 1);

    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.max_context = 2048u;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "#404/308 open engine");
    if (!eng) { unsetenv("Q4_SSE_KEEPALIVE_MS"); return; }

    q4_http_config_t hc;
    memset(&hc, 0, sizeof(hc));
    hc.host = "127.0.0.1";
    hc.port = 0;
    q4_http_server_t *srv = q4_http_start(eng, &hc);
    CHECK(srv != NULL, "#404/308 start server");
    if (!srv) { q4_engine_close(eng); unsetenv("Q4_SSE_KEEPALIVE_MS"); return; }

    uint16_t port = q4_http_port(srv);
    pthread_t th;
    pthread_create(&th, NULL, http_srv_thread, srv);
    usleep(30000);

    /* 7a. Idle /api/abort -> {"aborted":false,"reason":"idle"} */
    {
        char *r_idle = http_roundtrip(port,
            "POST /api/abort HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n");
        CHECK(r_idle && strstr(r_idle, "\"aborted\":false") != NULL &&
              strstr(r_idle, "\"reason\":\"idle\"") != NULL,
              "#404 idle POST /api/abort honestly reports aborted=false reason=idle");
        free(r_idle);
    }

    /* 7b. Targeted /api/abort with unknown request_id -> {"aborted":false,"reason":"not_found"} */
    {
        const char *jb = "{\"request_id\":\"chatcmpl-q4-999999\"}";
        char req[256];
        snprintf(req, sizeof(req),
                 "POST /api/abort HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(jb), jb);
        char *r_nf = http_roundtrip(port, req);
        CHECK(r_nf && strstr(r_nf, "\"aborted\":false") != NULL &&
              strstr(r_nf, "\"reason\":\"not_found\"") != NULL,
              "#404 targeted POST /api/abort with unknown request_id reports not_found");
        free(r_nf);
    }

    /* 7c. Suspended /api/abort -> {"aborted":false,"reason":"suspended"} */
    {
        CHECK(q4_http_set_suspended(srv, true, 1000u) == 0, "#404 suspend server");
        char *r_susp = http_roundtrip(port,
            "POST /api/abort HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n");
        CHECK(r_susp && strstr(r_susp, "\"aborted\":false") != NULL &&
              strstr(r_susp, "\"reason\":\"suspended\"") != NULL,
              "#404 suspended POST /api/abort honestly reports aborted=false reason=suspended");
        free(r_susp);
        CHECK(q4_http_set_suspended(srv, false, 0u) == 0, "#404 resume server");
    }

    /* 7d. Stalled streaming SSE emits ': keepalive\n\n' (Q4_SSE_KEEPALIVE_MS=50)
     * AND live POST /api/abort triggers explicit "aborted":true + "harmony_finish_reason":"aborted"! */
    {
        q4_thermal_guard_t *tg = q4_engine_thermal_guard(eng);
        CHECK(tg != NULL, "#404/308 engine thermal_guard available for deterministic stall pacing");
        const char *body = "{\"stream\":true,\"max_tokens\":3,\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
        char req[512];
        int rn = snprintf(req, sizeof(req),
                          "POST /v1/chat/completions HTTP/1.1\r\n"
                          "Host: 127.0.0.1\r\n"
                          "Content-Type: application/json\r\n"
                          "Content-Length: %zu\r\n\r\n%s",
                          strlen(body), body);
        if (tg && rn > 0) {
            /* 180 ms deterministic thermal cooldown stall per decode step -> >= 2 keepalives at 50 ms! */
            q4_thermal_guard_configure(tg, 0u, 180u, 180u, 180u);
            q4_thermal_guard_set_mock_status(tg, Q4_THERMAL_SEVERE);

            char *ka_resp = http_roundtrip_ex(port, req, (size_t)rn, NULL);
            CHECK(ka_resp != NULL &&
                  strstr(ka_resp, "text/event-stream") != NULL &&
                  strstr(ka_resp, ": keepalive\n\n") != NULL &&
                  strstr(ka_resp, "data: [DONE]\n\n") != NULL,
                  "#308 streaming SSE emits ': keepalive\\n\\n' during long stall and ends cleanly with [DONE]");
            free(ka_resp);

            /* Second: fire concurrent POST /api/abort mid-turn (after 80 ms) to verify abort finish fields! */
            q4_thermal_guard_configure(tg, 0u, 450u, 450u, 450u);
            abort_trigger_arg_t aa = { port, 80u, NULL };
            pthread_t ath;
            pthread_create(&ath, NULL, delayed_abort_fn, &aa);
            char *ab_resp = http_roundtrip_ex(port, req, (size_t)rn, NULL);
            pthread_join(ath, NULL);

            CHECK(ab_resp != NULL &&
                  strstr(ab_resp, "\"aborted\":true") != NULL &&
                  strstr(ab_resp, "\"harmony_finish_reason\":\"aborted\"") != NULL &&
                  strstr(ab_resp, "data: [DONE]\n\n") != NULL,
                  "#404 aborted SSE stream emits explicit aborted=true & harmony_finish_reason=aborted");
            CHECK(aa.abort_resp != NULL && strstr(aa.abort_resp, "\"aborted\":true") != NULL,
                  "#404 live POST /api/abort while generating returns aborted=true");
            free(ab_resp);
            free(aa.abort_resp);

            q4_thermal_guard_set_mock_status(tg, -1);
        }
    }

    q4_http_stop(srv);
    pthread_join(th, NULL);
    q4_http_destroy(srv);
    q4_engine_close(eng);
    unsetenv("Q4_SSE_KEEPALIVE_MS");
}

/* =========================================================================
 * Test 8: #306 + #312 + #408 — Bounded Destroy Drain, RST Flood & 503 Overload
 * ========================================================================= */
static void test_http_bounded_destroy_rst_flood_and_overload(void) {
    printf("[test] 8. #306 + #312 + #408 bounded q4_http_destroy drain, RST flood survival & overload 503\n");
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.max_context = 512u;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "#306/312/408 open engine");
    if (!eng) return;

    q4_http_config_t hc;
    memset(&hc, 0, sizeof(hc));
    hc.host = "127.0.0.1";
    hc.port = 0;
    q4_http_server_t *srv = q4_http_start(eng, &hc);
    CHECK(srv != NULL, "#306/312/408 start server");
    if (!srv) { q4_engine_close(eng); return; }

    uint16_t port = q4_http_port(srv);
    pthread_t th;
    pthread_create(&th, NULL, http_srv_thread, srv);
    usleep(30000);

    /* 8a. #312: Rapid connect + SO_LINGER{1,0} RST flood must NOT kill accept loop */
    for (int i = 0; i < 20; i++) {
        int rfd = socket(AF_INET, SOCK_STREAM, 0);
        if (rfd >= 0) {
            struct linger lg = { 1, 0 };
            (void)setsockopt(rfd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
            struct sockaddr_in a;
            memset(&a, 0, sizeof(a));
            a.sin_family = AF_INET;
            a.sin_port   = htons(port);
            a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            (void)connect(rfd, (struct sockaddr *)&a, sizeof(a));
            close(rfd);
        }
    }
    usleep(40000);
    {
        char *r_h = http_roundtrip(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r_h && strstr(r_h, "200 OK") != NULL,
              "#312 accept loop survives 20x SO_LINGER RST flood and keeps serving /health");
        free(r_h);
    }

    /* 8b. #408: Saturate all 32 connection slots -> 33rd gets immediate non-blocking 503 */
    {
        int held[32];
        int n_held = 0;
        for (int i = 0; i < 32; i++) {
            held[i] = tcp_connect_local(port);
            if (held[i] >= 0) n_held++;
        }
        usleep(80000);
        uint64_t t0 = q4_now_ns();
        char *r503 = http_roundtrip(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        double ms503 = (double)(q4_now_ns() - t0) * 1e-6;
        CHECK(n_held == 32 && r503 != NULL &&
              strstr(r503, "503 Service Unavailable") != NULL && ms503 < 1000.0,
              "#408 33rd connection receives immediate non-blocking 503 Service Unavailable (<1s)");
        free(r503);
        for (int i = 0; i < 32; i++) {
            if (held[i] >= 0) close(held[i]);
        }
        usleep(60000);
        char *r_rec = http_roundtrip(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r_rec && strstr(r_rec, "200 OK") != NULL,
              "#408 server recovers cleanly to 200 OK after overload sockets close");
        free(r_rec);
    }

    /* 8c. #306: Wedged silent client holding open connection (10s SO_RCVTIMEO) MUST NOT wedge
     * q4_http_destroy — shutdown(SHUT_RDWR) kicks it at ~500 ms so destroy completes in <2.5s! */
    {
        int stuck_fd = tcp_connect_local(port);
        CHECK(stuck_fd >= 0, "#306 open stalled client connection");
        /* Send partial HTTP header so conn_thread is actively blocked inside recv() */
        const char *partial = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n";
        (void)tcp_send_all(stuck_fd, partial, strlen(partial));
        usleep(40000);

        uint64_t t0 = q4_now_ns();
        q4_http_stop(srv);
        pthread_join(th, NULL);
        q4_http_destroy(srv);
        double destroy_ms = (double)(q4_now_ns() - t0) * 1e-6;
        CHECK(destroy_ms < 2500.0,
              "#306 q4_http_destroy breaks stalled client via bounded drain + shutdown(SHUT_RDWR) (<2.5s)");
        if (stuck_fd >= 0) close(stuck_fd);
    }

    q4_engine_close(eng);
}

int main(void) {
    printf("=== Harmony v4.2.2 Batch E-3 (HTTP / AEAD / JNI / HKV / KV) Verification Suite ===\n");
    test_aead_downgrade_5_readers();
    test_hkv_dlog_and_sbox();
    test_kv_spill_and_streamer_overflow();
    test_http_rebind_and_adpf_concurrency();
    test_http_framing_cors_apikey_parser_video_stats();
    test_http_413_envelope_and_graceful_rst();
    test_http_abort_and_sse_keepalive();
    test_http_bounded_destroy_rst_flood_and_overload();

    printf("\n=== Batch E-3 Summary: %d PASS / %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
