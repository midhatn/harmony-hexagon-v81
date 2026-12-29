/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * q4_mem_advise.h — Android 16 mTHP / MGLRU / MADV_POPULATE_READ / MADV_COLD /
 *                   MADV_PAGEOUT Safe Memory-Hierarchy Hint Helpers
 *
 * Clean-room ISO C11 + POSIX header-only utility providing:
 *   1. ARM64 64 KiB CONT-PTE / 2 MiB mTHP promotion via MADV_HUGEPAGE on
 *      anonymous or clean file-backed mmap arenas (>= 64 KiB).
 *   2. /proc/meminfo MemAvailable-gated MADV_POPULATE_READ (Linux 5.14+ /
 *      Android 14-16 GKI) to eliminate cold-start minor page-fault storms
 *      without triggering PSI / lmkd OOM kills (falls back to MADV_WILLNEED
 *      when kernel returns EINVAL).
 *   3. Lifecycle MADV_COLD (MGLRU oldest-generation demotion) and MADV_PAGEOUT
 *      (proactive zRAM compression on background suspend) for anonymous host
 *      caches so Android lmkd preserves warm process state instead of SIGKILL.
 *
 * SAFETY INVARIANT (NG-ODIR-DMABUF / VM_PFNMAP):
 *   Every helper accepts `is_dmabuf` and fails closed as a zero-syscall no-op
 *   whenever `is_dmabuf == true` (NEVER calls madvise on rpcmem/DMA-BUF VMAs!).
 */
#ifndef Q4_MEM_ADVISE_H
#define Q4_MEM_ADVISE_H

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Minimum span for ARM64 64 KiB CONT-PTE mTHP promotion (avoids 4 KiB bloat) */
#define Q4_MADV_MTHP_MIN_BYTES          (64u * 1024u)
/* Default /proc/meminfo MemAvailable safety floor for MADV_POPULATE_READ (512 MiB) */
#define Q4_MADV_POPULATE_MIN_HEADROOM_B (512ULL * 1024ULL * 1024ULL)

/* Portable Linux 5.4+ / 5.14+ madvise constants (standard ABI across ARM64 & x86_64) */
#if defined(__linux__) || defined(__ANDROID__)
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE      14
#endif
#ifndef MADV_COLD
#define MADV_COLD          20
#endif
#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT       21
#endif
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
#endif

typedef enum q4_madv_rc_e {
    Q4_MADV_OK            = 0,  /* Hint accepted by kernel (or harmlessly ignored) */
    Q4_MADV_SKIPPED_DMABUF= 1,  /* Refused safely: VM_PFNMAP / DMA-BUF guard */
    Q4_MADV_SKIPPED_SMALL = 2,  /* Span smaller than minimum mTHP threshold */
    Q4_MADV_SKIPPED_MEM   = 3,  /* Refused safely: insufficient MemAvailable headroom */
    Q4_MADV_UNSUPPORTED   = 4,  /* Non-Linux host or kernel returned EINVAL/ENOSYS */
    Q4_MADV_ERR_ARG       = -1  /* NULL pointer or zero length */
} q4_madv_rc_t;

/* Pure /proc/meminfo text parser (isolated for deterministic host unit testing).
 * Parses MemAvailable and MemTotal (kB -> bytes). Returns true iff MemAvailable parsed. */
static inline bool q4_mem_parse_meminfo_text(const char *txt,
                                             uint64_t *out_avail_bytes,
                                             uint64_t *out_total_bytes) {
    if (out_avail_bytes) *out_avail_bytes = 0ULL;
    if (out_total_bytes) *out_total_bytes = 0ULL;
    if (!txt) return false;

    bool got_avail = false;
    const char *p = txt;
    while (*p != '\0') {
        const char *line = p;
        while (*p != '\0' && *p != '\n') p++;
        const size_t line_len = (size_t)(p - line);
        if (*p == '\n') p++;

        unsigned long long kb = 0ULL;
        if (line_len >= 13u && memcmp(line, "MemAvailable:", 13u) == 0) {
            if (sscanf(line + 13u, " %llu", &kb) == 1) {
                if (out_avail_bytes) *out_avail_bytes = (uint64_t)kb * 1024ULL;
                got_avail = true;
            }
        } else if (line_len >= 9u && memcmp(line, "MemTotal:", 9u) == 0) {
            if (sscanf(line + 9u, " %llu", &kb) == 1) {
                if (out_total_bytes) *out_total_bytes = (uint64_t)kb * 1024ULL;
            }
        }
    }
    return got_avail;
}

/* Read live Linux/Android /proc/meminfo MemAvailable + MemTotal (bytes).
 * Returns false fail-closed on non-Linux or unreadable /proc/meminfo. */
static inline bool q4_mem_read_avail_bytes(uint64_t *out_avail_bytes,
                                           uint64_t *out_total_bytes) {
    if (out_avail_bytes) *out_avail_bytes = 0ULL;
    if (out_total_bytes) *out_total_bytes = 0ULL;
#if defined(__linux__) || defined(__ANDROID__)
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return false;
    char buf[1024];
    size_t n = fread(buf, 1u, sizeof(buf) - 1u, f);
    fclose(f);
    buf[n] = '\0';
    return q4_mem_parse_meminfo_text(buf, out_avail_bytes, out_total_bytes);
#else
    return false;
#endif
}

/* Pure headroom predicate (overflow-safe): returns true iff mem_avail >= len + min_headroom. */
static inline bool q4_madv_has_populate_headroom(uint64_t mem_avail_bytes,
                                                 size_t len,
                                                 uint64_t min_headroom_bytes) {
    const uint64_t req = (uint64_t)len;
    if (req > UINT64_MAX - min_headroom_bytes) return false;
    return mem_avail_bytes >= (req + min_headroom_bytes);
}

/* Advise MADV_HUGEPAGE (Android 16 64 KiB ARM64 CONT-PTE / 2 MiB mTHP).
 * Strictly skipped on DMA-BUF/VM_PFNMAP regions or spans < 64 KiB. */
static inline q4_madv_rc_t q4_madvise_hugepage(void *addr, size_t len, bool is_dmabuf) {
    if (!addr || len == 0u) return Q4_MADV_ERR_ARG;
    if (is_dmabuf) return Q4_MADV_SKIPPED_DMABUF;
    if (len < Q4_MADV_MTHP_MIN_BYTES) return Q4_MADV_SKIPPED_SMALL;
#if defined(__linux__) || defined(__ANDROID__)
    if (madvise(addr, len, MADV_HUGEPAGE) == 0) {
        return Q4_MADV_OK;
    }
    return (errno == EINVAL || errno == ENOSYS) ? Q4_MADV_UNSUPPORTED : Q4_MADV_OK;
#else
    return Q4_MADV_UNSUPPORTED;
#endif
}

/* MemAvailable-gated MADV_POPULATE_READ (Linux 5.14+ / Android 14-16 GKI) to prefault
 * page tables without triggering PSI/lmkd pressure. Falls back to MADV_WILLNEED if the
 * running kernel returns EINVAL for MADV_POPULATE_READ.
 * Pass min_headroom_bytes == 0 to use Q4_MADV_POPULATE_MIN_HEADROOM_B (512 MiB). */
static inline q4_madv_rc_t q4_madvise_populate_read_guarded(void *addr,
                                                            size_t len,
                                                            uint64_t min_headroom_bytes,
                                                            bool is_dmabuf) {
    if (!addr || len == 0u) return Q4_MADV_ERR_ARG;
    if (is_dmabuf) return Q4_MADV_SKIPPED_DMABUF;

    const uint64_t headroom = (min_headroom_bytes > 0ULL)
                            ? min_headroom_bytes
                            : Q4_MADV_POPULATE_MIN_HEADROOM_B;
    uint64_t avail_b = 0ULL;
    if (!q4_mem_read_avail_bytes(&avail_b, NULL) ||
        !q4_madv_has_populate_headroom(avail_b, len, headroom)) {
        return Q4_MADV_SKIPPED_MEM;
    }

#if defined(__linux__) || defined(__ANDROID__)
    if (madvise(addr, len, MADV_POPULATE_READ) == 0) {
        return Q4_MADV_OK;
    }
    if (errno == EINVAL) {
#if defined(MADV_WILLNEED)
        if (madvise(addr, len, MADV_WILLNEED) == 0) {
            return Q4_MADV_OK;
        }
#endif
        return Q4_MADV_UNSUPPORTED;
    }
    return (errno == ENOSYS) ? Q4_MADV_UNSUPPORTED : Q4_MADV_OK;
#else
    return Q4_MADV_UNSUPPORTED;
#endif
}

/* Advise idle anonymous/file-backed cache demotion for Android 16 MGLRU + zRAM:
 *   - pageout_to_zram == false -> MADV_COLD (oldest MGLRU generation, 0 copy if RAM free)
 *   - pageout_to_zram == true  -> MADV_PAGEOUT (proactive zRAM compression before lmkd kill)
 * Strictly refuses VM_PFNMAP / DMA-BUF mappings (is_dmabuf == true). */
static inline q4_madv_rc_t q4_madvise_demote_idle(void *addr,
                                                  size_t len,
                                                  bool pageout_to_zram,
                                                  bool is_dmabuf) {
    if (!addr || len == 0u) return Q4_MADV_ERR_ARG;
    if (is_dmabuf) return Q4_MADV_SKIPPED_DMABUF;
#if defined(__linux__) || defined(__ANDROID__)
    const int advice = pageout_to_zram ? MADV_PAGEOUT : MADV_COLD;
    if (madvise(addr, len, advice) == 0) {
        return Q4_MADV_OK;
    }
    return (errno == EINVAL || errno == ENOSYS) ? Q4_MADV_UNSUPPORTED : Q4_MADV_OK;
#else
    (void)pageout_to_zram;
    return Q4_MADV_UNSUPPORTED;
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_MEM_ADVISE_H */
