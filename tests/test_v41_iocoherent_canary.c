/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * tests/test_v41_iocoherent_canary.c
 *
 * Host C11 + ASan/LSan/UBSan + TSan verification suite for v4.1 P0 #3:
 * Fail-closed startup 128 B IOCOHERENT DMA-BUF coherence canary -> auto
 * no_dmabuf_sync in src/expert_cache.c.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../src/q4_runtime.h"

/* Additive v4.1 test-visible API exported by src/expert_cache.c (zero edits to q4_runtime.h). */
typedef int (*q4_ecache_canary_echo_fn_t)(void *user, const uint8_t *host_128b,
                                          uint8_t *dsp_readback_128b, uint32_t len);
extern bool q4_ecache_probe_iocoherent_canary_128b(q4_expert_cache_t *ec,
                                                   const q4_rpc_chunk_desc_t *chunk,
                                                   q4_ecache_canary_echo_fn_t echo_fn,
                                                   void *echo_user);
extern bool q4_ecache_is_dmabuf_sync_enabled(const q4_expert_cache_t *ec);

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                   \
    do {                                                                   \
        if (cond) {                                                        \
            g_pass++;                                                      \
        } else {                                                           \
            g_fail++;                                                      \
            fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, (msg));      \
        }                                                                  \
    } while (0)

typedef struct {
    int      fail_on_pass; /* -1 = coherent, 0/1 = flip 1 byte on that pass, 99 = return -1 */
    uint32_t calls;
} echo_ctx_t;

static int test_echo_cb(void *user, const uint8_t *host_128b,
                        uint8_t *dsp_readback_128b, uint32_t len) {
    echo_ctx_t *ctx = (echo_ctx_t *)user;
    if (!ctx || !host_128b || !dsp_readback_128b || len != 128u) return -1;
    uint32_t pass = ctx->calls++;
    if (ctx->fail_on_pass == 99) return -1;
    memcpy(dsp_readback_128b, host_128b, 128u);
    if (ctx->fail_on_pass >= 0 && (uint32_t)ctx->fail_on_pass == pass) {
        dsp_readback_128b[63] ^= 0x01u;
    }
    return 0;
}

typedef struct {
    q4_expert_cache_t        *ec;
    const q4_rpc_chunk_desc_t *chunk;
    _Atomic int               stop;
    _Atomic uint64_t          reads;
} tsan_arg_t;

static void *tsan_reader_thread(void *arg) {
    tsan_arg_t *ta = (tsan_arg_t *)arg;
    uint64_t acc = 0ULL;
    while (!atomic_load_explicit(&ta->stop, memory_order_acquire)) {
        acc += q4_ecache_is_dmabuf_sync_enabled(ta->ec) ? 1ULL : 0ULL;
        if ((acc & 127ULL) == 0ULL) sched_yield();
    }
    atomic_fetch_add_explicit(&ta->reads, acc + 1ULL, memory_order_relaxed);
    return NULL;
}

static void clear_canary_envs(void) {
    unsetenv("Q4_FORCE_DMABUF_SYNC");
    unsetenv("Q4_IOCOHERENT_CANARY");
    unsetenv("Q4_NO_DMABUF_SYNC");
}

int main(void) {
    clear_canary_envs();

    const uint32_t exp_sz = 4096u;
    const uint32_t n_exp  = 4u;
    char tmp_path[128];
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/q4_v41_canary_%u.bin", (unsigned)getpid());
    int ffd = open(tmp_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    CHECK(ffd >= 0, "create backing temp file");
    if (ffd < 0) return 1;

    uint8_t *file_buf = (uint8_t *)calloc(n_exp, exp_sz);
    uint8_t *t1_mem   = NULL;
    CHECK(file_buf != NULL, "alloc file_buf");
    CHECK(posix_memalign((void **)&t1_mem, 4096u, (size_t)n_exp * exp_sz) == 0 && t1_mem != NULL,
          "alloc aligned T1 buffer");
    if (!file_buf || !t1_mem) return 1;

    for (size_t i = 0; i < (size_t)n_exp * exp_sz; ++i) {
        file_buf[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
    }
    CHECK(write(ffd, file_buf, (size_t)n_exp * exp_sz) == (ssize_t)((size_t)n_exp * exp_sz),
          "write backing file");
    close(ffd);

    q4_expert_loc_t locs[4];
    for (uint32_t i = 0u; i < n_exp; ++i) {
        locs[i].file_offset  = (uint64_t)i * exp_sz;
        locs[i].byte_size    = exp_sz;
        locs[i].aligned_size = exp_sz;
    }

    int syn_fd = open(tmp_path, O_RDWR);
    CHECK(syn_fd >= 0, "open synthetic fd");

    /* Fill sentinel pattern in first 128 B to verify exact restoration on both pass & fail. */
    uint8_t orig128[128];
    for (uint32_t i = 0u; i < 128u; ++i) {
        orig128[i] = (uint8_t)(0xD0u ^ (i * 7u));
        t1_mem[i]  = orig128[i];
    }

    q4_rpc_chunk_desc_t chunk;
    memset(&chunk, 0, sizeof(chunk));
    chunk.host_ptr   = t1_mem;
    chunk.dsp_addr   = 0x20000000ULL;
    chunk.size_bytes = (size_t)n_exp * exp_sz;
    chunk.dmabuf_fd  = syn_fd;
    chunk.region_id  = 1u;

    q4_expert_cache_t *ec = q4_ecache_create(tmp_path, 1u, n_exp, locs, exp_sz, &chunk, 1u, 2, NULL);
    CHECK(ec != NULL, "q4_ecache_create succeeds");
    if (!ec) return 1;

    /* 1. Default fail-closed on non-Android / non-DMA-BUF fd: sync MUST stay enabled! */
    CHECK(q4_ecache_is_dmabuf_sync_enabled(ec) == true,
          "default on non-DMA-BUF host fails closed with dmabuf_sync=ON");
    CHECK(memcmp(t1_mem, orig128, 128u) == 0,
          "startup probe preserves original 128 B bytes");

    /* 2. Coherent echo callback (2-pass 128 B roundtrip) -> auto no_dmabuf_sync ON! */
    echo_ctx_t ec_ok = { -1, 0u };
    bool ok = q4_ecache_probe_iocoherent_canary_128b(ec, &chunk, test_echo_cb, &ec_ok);
    CHECK(ok == true, "coherent 128 B canary returns true");
    CHECK(ec_ok.calls == 2u, "coherent canary runs both distinct 128 B passes");
    CHECK(q4_ecache_is_dmabuf_sync_enabled(ec) == false,
          "coherent canary auto-selects no_dmabuf_sync");
    CHECK(memcmp(t1_mem, orig128, 128u) == 0,
          "coherent canary restores original 128 B verbatim");

    /* 3. Non-coherent echo (1-byte flip on pass 0) -> fail-closed sync ON! */
    echo_ctx_t ec_bad0 = { 0, 0u };
    ok = q4_ecache_probe_iocoherent_canary_128b(ec, &chunk, test_echo_cb, &ec_bad0);
    CHECK(ok == false, "pass-0 mismatch fails closed");
    CHECK(ec_bad0.calls == 1u, "pass-0 mismatch aborts early before pass 1");
    CHECK(q4_ecache_is_dmabuf_sync_enabled(ec) == true,
          "pass-0 mismatch re-enables dmabuf_sync fail-closed");
    CHECK(memcmp(t1_mem, orig128, 128u) == 0,
          "pass-0 mismatch restores original 128 B verbatim");

    /* 4. Non-coherent echo (1-byte flip on pass 1) -> fail-closed sync ON! */
    echo_ctx_t ec_bad1 = { 1, 0u };
    ok = q4_ecache_probe_iocoherent_canary_128b(ec, &chunk, test_echo_cb, &ec_bad1);
    CHECK(ok == false, "pass-1 mismatch fails closed");
    CHECK(ec_bad1.calls == 2u, "pass-1 mismatch detected on second pattern");
    CHECK(q4_ecache_is_dmabuf_sync_enabled(ec) == true,
          "pass-1 mismatch keeps dmabuf_sync ON");
    CHECK(memcmp(t1_mem, orig128, 128u) == 0,
          "pass-1 mismatch restores original 128 B verbatim");

    /* 5. Callback error return (-1) -> fail-closed sync ON + restores 128 B! */
    echo_ctx_t ec_err = { 99, 0u };
    ok = q4_ecache_probe_iocoherent_canary_128b(ec, &chunk, test_echo_cb, &ec_err);
    CHECK(ok == false && q4_ecache_is_dmabuf_sync_enabled(ec) == true,
          "echo_fn error fails closed");
    CHECK(memcmp(t1_mem, orig128, 128u) == 0,
          "echo_fn error restores original 128 B verbatim");

    /* 6. Env overrides & precedence */
    setenv("Q4_FORCE_DMABUF_SYNC", "1", 1);
    setenv("Q4_NO_DMABUF_SYNC", "1", 1);
    echo_ctx_t ec_env1 = { -1, 0u };
    ok = q4_ecache_probe_iocoherent_canary_128b(ec, &chunk, test_echo_cb, &ec_env1);
    CHECK(ok == false && ec_env1.calls == 0u && q4_ecache_is_dmabuf_sync_enabled(ec) == true,
          "Q4_FORCE_DMABUF_SYNC=1 takes precedence over Q4_NO_DMABUF_SYNC=1 and skips probe");

    clear_canary_envs();
    setenv("Q4_IOCOHERENT_CANARY", "0", 1);
    echo_ctx_t ec_env2 = { -1, 0u };
    ok = q4_ecache_probe_iocoherent_canary_128b(ec, &chunk, test_echo_cb, &ec_env2);
    CHECK(ok == false && ec_env2.calls == 0u && q4_ecache_is_dmabuf_sync_enabled(ec) == true,
          "Q4_IOCOHERENT_CANARY=0 disables canary fail-closed");

    clear_canary_envs();
    setenv("Q4_NO_DMABUF_SYNC", "1", 1);
    ok = q4_ecache_probe_iocoherent_canary_128b(ec, &chunk, NULL, NULL);
    CHECK(ok == true && q4_ecache_is_dmabuf_sync_enabled(ec) == false,
          "Q4_NO_DMABUF_SYNC=1 overrides sync OFF");
    clear_canary_envs();

    /* 7. Explicit q4_ecache_set_dmabuf_sync(ec, false) still disables sync even if canary=false */
    echo_ctx_t ec_bad_reset = { 0, 0u };
    (void)q4_ecache_probe_iocoherent_canary_128b(ec, &chunk, test_echo_cb, &ec_bad_reset);
    q4_ecache_set_dmabuf_sync(ec, false);
    CHECK(q4_ecache_is_dmabuf_sync_enabled(ec) == false,
          "q4_ecache_set_dmabuf_sync(false) disables sync");
    q4_ecache_set_dmabuf_sync(ec, true);
    CHECK(q4_ecache_is_dmabuf_sync_enabled(ec) == true,
          "q4_ecache_set_dmabuf_sync(true) re-enables sync");

    /* 8. Multi-thread TSan stress: 6 concurrent readers + writer toggling canary & dmabuf_sync */
    tsan_arg_t ta;
    ta.ec    = ec;
    ta.chunk = &chunk;
    atomic_init(&ta.stop, 0);
    atomic_init(&ta.reads, 0ULL);

    pthread_t th[6];
    for (int i = 0; i < 6; ++i) {
        CHECK(pthread_create(&th[i], NULL, tsan_reader_thread, &ta) == 0, "spawn TSan reader");
    }
    for (int iter = 0; iter < 500; ++iter) {
        echo_ctx_t ec_t = { (iter & 1) ? -1 : 0, 0u };
        (void)q4_ecache_probe_iocoherent_canary_128b(ec, &chunk, test_echo_cb, &ec_t);
        q4_ecache_set_dmabuf_sync(ec, (iter & 2) == 0);
    }
    atomic_store_explicit(&ta.stop, 1, memory_order_release);
    for (int i = 0; i < 6; ++i) {
        pthread_join(th[i], NULL);
    }
    CHECK(atomic_load_explicit(&ta.reads, memory_order_acquire) >= 6ULL,
          "TSan concurrent canary readers completed cleanly");
    CHECK(memcmp(t1_mem, orig128, 128u) == 0,
          "128 B preserved verbatim after 500 concurrent canary toggles");

    q4_ecache_destroy(ec);
    close(syn_fd);
    unlink(tmp_path);
    free(t1_mem);
    free(file_buf);

    printf("V41 IOCOHERENT CANARY SUMMARY: passed=%d failed=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
