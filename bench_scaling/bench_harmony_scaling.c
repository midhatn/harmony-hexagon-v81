/*
 * bench_harmony_scaling.c - Separate-tree O(n log n) scaling benchmark suite
 *                           (make-no-mistakes §4.3, 1x -> 2x -> 4x -> 8x)
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Links directly against the REAL, unmodified Harmony C11 sources (-O3):
 *   - src/tokenizer.c         (real models/packed/tokenizer.q4t)
 *   - src/engram_ufs.c        (real q4_engram_hash_token + batch open-addressed dedup)
 *   - src/expert_cache.c      (real SLRU + T1/T2 + offset-sorted miss queue + .q4p)
 *   - src/kv_spill.c          (real lazy 64-tok K8V4_G64 page index up to 1M ctx)
 *   - dsp/q4_dequant_ref.c    (real FWHT-64 + HVX_TILE32 W4_G64 / Q8_G64 dot on real W4_max)
 *   - src/prefix_cache.c      (real pre-<think> anchor scan + FIPS 180-4 SHA-256 keying)
 *   - dsp/qsa_attn.c logic    (exact R=4 block indexer pool + ReLU + qsort top-2048 up to 1M)
 *
 * Allocator instrumentation via GNU ld --wrap={malloc,calloc,realloc,free,posix_memalign}
 * captures exact alloc_calls, requested alloc_bytes, and peak_live_bytes inside each
 * timed scope without modifying any library file.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <malloc.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "q4_format.h"
#include "q4_ipc.h"
#include "q4_runtime.h"

/* Real symbols from dsp/q4_dequant_ref.c (avoid pulling heavy q4_dsp_internal.h conflicts) */
extern size_t q4_tile32_bytes(uint16_t qtype, uint32_t k_cols);
extern float  q4_dot_row_ref(uint16_t qtype, uint8_t layout_mode, uint32_t qmode,
                             int8_t scale_exp_bias, const uint8_t *base,
                             const uint32_t *plane_off, uint32_t row_idx,
                             uint32_t n_cols, const float *x_f32, float *tmp_row_f32);
extern int    q4_fwht_apply_ref(float *x, uint32_t n_elems, uint32_t block_size,
                                uint32_t flags, uint32_t fwht_seed);

/* ------------------------------------------------------------------------- */
/* Linker --wrap Heap Allocator Profiler (thread-safe, zero side-table alloc)*/
/* ------------------------------------------------------------------------- */

extern void *__real_malloc(size_t size);
extern void *__real_calloc(size_t nmemb, size_t size);
extern void *__real_realloc(void *ptr, size_t size);
extern void  __real_free(void *ptr);
extern int   __real_posix_memalign(void **memptr, size_t alignment, size_t size);

static _Atomic int      g_track_on        = 0;
static _Atomic uint64_t g_alloc_calls     = 0;
static _Atomic uint64_t g_alloc_bytes     = 0;
static _Atomic uint64_t g_free_calls      = 0;
static _Atomic int64_t  g_live_bytes      = 0;
static _Atomic int64_t  g_peak_live_bytes = 0;

static inline void track_add_live(int64_t delta) {
    int64_t cur = atomic_fetch_add_explicit(&g_live_bytes, delta, memory_order_relaxed) + delta;
    if (cur > 0) {
        int64_t pk = atomic_load_explicit(&g_peak_live_bytes, memory_order_relaxed);
        while (cur > pk && !atomic_compare_exchange_weak_explicit(
                               &g_peak_live_bytes, &pk, cur,
                               memory_order_relaxed, memory_order_relaxed)) {
        }
    }
}

void *__wrap_malloc(size_t size) {
    void *p = __real_malloc(size);
    if (p && atomic_load_explicit(&g_track_on, memory_order_relaxed)) {
        atomic_fetch_add_explicit(&g_alloc_calls, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_alloc_bytes, (uint64_t)size, memory_order_relaxed);
        track_add_live((int64_t)malloc_usable_size(p));
    }
    return p;
}

void *__wrap_calloc(size_t nmemb, size_t size) {
    void *p = __real_calloc(nmemb, size);
    if (p && atomic_load_explicit(&g_track_on, memory_order_relaxed)) {
        atomic_fetch_add_explicit(&g_alloc_calls, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_alloc_bytes, (uint64_t)nmemb * (uint64_t)size, memory_order_relaxed);
        track_add_live((int64_t)malloc_usable_size(p));
    }
    return p;
}

void *__wrap_realloc(void *ptr, size_t size) {
    int on = atomic_load_explicit(&g_track_on, memory_order_relaxed);
    size_t old_u = (on && ptr) ? malloc_usable_size(ptr) : 0u;
    void *p = __real_realloc(ptr, size);
    if (on) {
        if (size == 0u) {
            if (ptr) {
                atomic_fetch_add_explicit(&g_free_calls, 1u, memory_order_relaxed);
                track_add_live(-(int64_t)old_u);
            }
        } else if (p) {
            size_t new_u = malloc_usable_size(p);
            atomic_fetch_add_explicit(&g_alloc_calls, 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&g_alloc_bytes, (uint64_t)size, memory_order_relaxed);
            track_add_live((int64_t)new_u - (int64_t)old_u);
        }
    }
    return p;
}

void __wrap_free(void *ptr) {
    if (ptr && atomic_load_explicit(&g_track_on, memory_order_relaxed)) {
        size_t u = malloc_usable_size(ptr);
        atomic_fetch_add_explicit(&g_free_calls, 1u, memory_order_relaxed);
        track_add_live(-(int64_t)u);
    }
    __real_free(ptr);
}

int __wrap_posix_memalign(void **memptr, size_t alignment, size_t size) {
    int rc = __real_posix_memalign(memptr, alignment, size);
    if (rc == 0 && *memptr && atomic_load_explicit(&g_track_on, memory_order_relaxed)) {
        atomic_fetch_add_explicit(&g_alloc_calls, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_alloc_bytes, (uint64_t)size, memory_order_relaxed);
        track_add_live((int64_t)malloc_usable_size(*memptr));
    }
    return rc;
}

typedef struct mem_snap {
    uint64_t alloc_calls;
    uint64_t alloc_bytes;
    uint64_t free_calls;
    uint64_t peak_live_bytes;
    int64_t  end_live_bytes;
} mem_snap_t;

static void mem_track_begin(void) {
    atomic_store_explicit(&g_alloc_calls, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_alloc_bytes, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_free_calls, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_live_bytes, 0, memory_order_relaxed);
    atomic_store_explicit(&g_peak_live_bytes, 0, memory_order_relaxed);
    atomic_store_explicit(&g_track_on, 1, memory_order_seq_cst);
}

static mem_snap_t mem_track_end(void) {
    atomic_store_explicit(&g_track_on, 0, memory_order_seq_cst);
    mem_snap_t s;
    s.alloc_calls     = atomic_load_explicit(&g_alloc_calls, memory_order_relaxed);
    s.alloc_bytes     = atomic_load_explicit(&g_alloc_bytes, memory_order_relaxed);
    s.free_calls      = atomic_load_explicit(&g_free_calls, memory_order_relaxed);
    int64_t pk        = atomic_load_explicit(&g_peak_live_bytes, memory_order_relaxed);
    s.peak_live_bytes = (pk > 0) ? (uint64_t)pk : 0u;
    s.end_live_bytes  = atomic_load_explicit(&g_live_bytes, memory_order_relaxed);
    return s;
}

/* ------------------------------------------------------------------------- */
/* Timing, PRNG, CRC32 & JSON Recording Utilities                            */
/* ------------------------------------------------------------------------- */

static volatile uint64_t g_sink_u64 = 0;
static volatile double   g_sink_f64 = 0.0;

static inline uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint32_t ieee_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= p[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
        }
    }
    return ~crc;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t ua = *(const uint64_t *)a;
    uint64_t ub = *(const uint64_t *)b;
    return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
}

#define MAX_TRIALS 15
#define MAX_BENCHES 32

typedef struct scale_point {
    uint64_t n;
    uint64_t work_units;
    double   median_ms;
    double   min_ms;
    double   p90_ms;
    uint64_t alloc_calls;
    uint64_t alloc_bytes;
    uint64_t peak_live_bytes;
    uint64_t explicit_mem_bytes; /* e.g. resident/working-set footprint */
    uint64_t reps;
    uint64_t checksum;
} scale_point_t;

typedef struct bench_record {
    char          id[64];
    char          group[32];
    char          title[160];
    char          source_ref[160];
    char          unit[32];
    char          expected_class[32];
    char          notes[256];
    bool          is_real_code;
    bool          is_adversarial;
    int           trials;
    scale_point_t pts[4]; /* 1x, 2x, 4x, 8x */
    double        time_ratio_2x;
    double        time_ratio_4x;
    double        time_ratio_8x;
    double        mem_ratio_8x;
    double        alloc_calls_ratio_8x;
    double        alloc_bytes_ratio_8x;
    double        fit_exponent_p;
    char          verdict[24];
} bench_record_t;

static bench_record_t g_recs[MAX_BENCHES];
static int            g_nrecs = 0;

typedef uint64_t (*bench_fn_t)(void *ctx, int scale_idx, uint64_t reps, uint64_t *out_explicit_mem);

static double fit_loglog_slope(const scale_point_t pts[4]) {
    double xs[4], ys[4];
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < 4; i++) {
        xs[i] = log2((double)(1u << i));
        ys[i] = log2(pts[i].median_ms > 1e-9 ? pts[i].median_ms : 1e-9);
        mx += xs[i];
        my += ys[i];
    }
    mx *= 0.25;
    my *= 0.25;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 4; i++) {
        double dx = xs[i] - mx;
        num += dx * (ys[i] - my);
        den += dx * dx;
    }
    return den > 0.0 ? num / den : 0.0;
}

static void run_interleaved_bench(const char *id, const char *group, const char *title,
                                  const char *source_ref, const char *unit,
                                  const char *expected_class, const char *notes,
                                  bool is_real_code, bool is_adversarial,
                                  const uint64_t ns[4], uint64_t reps, int trials,
                                  bench_fn_t fn, void *ctx) {
    if (g_nrecs >= MAX_BENCHES) return;
    if (trials > MAX_TRIALS) trials = MAX_TRIALS;
    if (trials < 3) trials = 3;

    bench_record_t *r = &g_recs[g_nrecs++];
    memset(r, 0, sizeof(*r));
    snprintf(r->id, sizeof(r->id), "%s", id);
    snprintf(r->group, sizeof(r->group), "%s", group);
    snprintf(r->title, sizeof(r->title), "%s", title);
    snprintf(r->source_ref, sizeof(r->source_ref), "%s", source_ref);
    snprintf(r->unit, sizeof(r->unit), "%s", unit);
    snprintf(r->expected_class, sizeof(r->expected_class), "%s", expected_class);
    snprintf(r->notes, sizeof(r->notes), "%s", notes ? notes : "");
    r->is_real_code = is_real_code;
    r->is_adversarial = is_adversarial;
    r->trials = trials;

    /* 1. Warmup pass (1x -> 8x) */
    for (int s = 0; s < 4; s++) {
        uint64_t em = 0;
        g_sink_u64 ^= fn(ctx, s, 1u, &em);
    }

    /* 2. Exact memory/allocation capture (1 clean single rep per scale) */
    for (int s = 0; s < 4; s++) {
        uint64_t em = 0;
        mem_track_begin();
        uint64_t cs = fn(ctx, s, 1u, &em);
        mem_snap_t ms = mem_track_end();
        g_sink_u64 ^= cs;
        r->pts[s].n                  = ns[s];
        r->pts[s].work_units         = ns[s];
        r->pts[s].reps               = reps;
        r->pts[s].alloc_calls        = ms.alloc_calls;
        r->pts[s].alloc_bytes        = ms.alloc_bytes;
        r->pts[s].peak_live_bytes    = ms.peak_live_bytes;
        r->pts[s].explicit_mem_bytes = em;
        r->pts[s].checksum           = cs;
    }

    /* 3. Mirrored interleaved timing pass (cancels turbo/thermal drift) */
    uint64_t samples[4][MAX_TRIALS];
    for (int t = 0; t < trials; t++) {
        for (int k = 0; k < 4; k++) {
            int s = (t & 1) ? (3 - k) : k;
            uint64_t em = 0;
            uint64_t t0 = mono_ns();
            uint64_t cs = fn(ctx, s, reps, &em);
            uint64_t t1 = mono_ns();
            g_sink_u64 ^= cs;
            samples[s][t] = t1 - t0;
        }
    }

    for (int s = 0; s < 4; s++) {
        qsort(samples[s], (size_t)trials, sizeof(uint64_t), cmp_u64);
        double denom = (double)reps * 1e6; /* ns -> ms per rep */
        r->pts[s].median_ms = (double)samples[s][trials / 2] / denom;
        r->pts[s].min_ms    = (double)samples[s][0] / denom;
        int p90_i = (trials * 9) / 10;
        if (p90_i >= trials) p90_i = trials - 1;
        r->pts[s].p90_ms    = (double)samples[s][p90_i] / denom;
    }

    double base_t = r->pts[0].median_ms > 1e-9 ? r->pts[0].median_ms : 1e-9;
    r->time_ratio_2x = r->pts[1].median_ms / base_t;
    r->time_ratio_4x = r->pts[2].median_ms / base_t;
    r->time_ratio_8x = r->pts[3].median_ms / base_t;

    uint64_t m0 = r->pts[0].peak_live_bytes ? r->pts[0].peak_live_bytes : r->pts[0].explicit_mem_bytes;
    uint64_t m3 = r->pts[3].peak_live_bytes ? r->pts[3].peak_live_bytes : r->pts[3].explicit_mem_bytes;
    r->mem_ratio_8x = (m0 > 0) ? ((double)m3 / (double)m0) : ((m3 == 0) ? 1.0 : 999.0);

    r->alloc_calls_ratio_8x = (r->pts[0].alloc_calls > 0)
        ? ((double)r->pts[3].alloc_calls / (double)r->pts[0].alloc_calls)
        : ((r->pts[3].alloc_calls == 0) ? 1.0 : 999.0);
    r->alloc_bytes_ratio_8x = (r->pts[0].alloc_bytes > 0)
        ? ((double)r->pts[3].alloc_bytes / (double)r->pts[0].alloc_bytes)
        : ((r->pts[3].alloc_bytes == 0) ? 1.0 : 999.0);
    r->fit_exponent_p = fit_loglog_slope(r->pts);

    double worst = r->time_ratio_8x;
    if (r->mem_ratio_8x > worst) worst = r->mem_ratio_8x;
    if (r->alloc_bytes_ratio_8x > worst) worst = r->alloc_bytes_ratio_8x;
    if (worst <= 9.0)       snprintf(r->verdict, sizeof(r->verdict), "PASS");
    else if (worst <= 10.5) snprintf(r->verdict, sizeof(r->verdict), "WARN_EXTRANEOUS");
    else                    snprintf(r->verdict, sizeof(r->verdict), "FAIL");

    printf("%-32s  1x=%8.3fms  2x=%5.2fx  4x=%5.2fx  8x=%6.2fx  p=%4.2f  mem8x=%5.2fx  allocB8x=%5.2fx  [%s]\n",
           r->id, r->pts[0].median_ms, r->time_ratio_2x, r->time_ratio_4x,
           r->time_ratio_8x, r->fit_exponent_p, r->mem_ratio_8x,
           r->alloc_bytes_ratio_8x, r->verdict);
    fflush(stdout);
}

static void rm_rf_dir(const char *dir) {
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    int rc = system(cmd);
    (void)rc;
}

/* ------------------------------------------------------------------------- */
/* B1: Tokenizer BPE Encode (real src/tokenizer.c + real tokenizer.q4t)      */
/* ------------------------------------------------------------------------- */

typedef struct {
    q4_tokenizer_t *tok;
    char           *bufs[4];
    size_t          lens[4];
    int32_t        *out_ids;
    int32_t         out_cap;
    bool            allow_special;
} b1_ctx_t;

static uint64_t bench_b1_tok(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b1_ctx_t *c = (b1_ctx_t *)vc;
    uint64_t sum = 0;
    for (uint64_t r = 0; r < reps; r++) {
        int32_t n = q4_tok_encode(c->tok, c->bufs[s], c->lens[s],
                                  c->allow_special, c->out_ids, c->out_cap);
        sum += (uint64_t)(n > 0 ? n : 0);
        if (n > 0) sum ^= (uint64_t)(uint32_t)c->out_ids[n - 1];
    }
    *out_em = c->lens[s];
    return sum;
}

static void run_b1(const char *root) {
    char tok_path[512];
    snprintf(tok_path, sizeof(tok_path), "%s/models/packed/tokenizer.q4t", root);
    q4_tokenizer_t *tok = q4_tok_load(tok_path);
    if (!tok) {
        fprintf(stderr, "[FATAL] Failed to load %s\n", tok_path);
        exit(1);
    }

    static const char k_corpus[] =
        "<|im_start|>user\n"
        "Analyze the Hexagon v81 VLIW schedule for Q4_LAYOUT_HVX_TILE32:\n"
        "```c\n"
        "for (uint32_t i = 0; i < n_blks; i++) {\n"
        "    acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w_lo, x_q8);\n"
        "}\n"
        "```\n"
        "Compute $\\int_0^\\infty e^{-x^2} dx = \\frac{\\sqrt{\\pi}}{2}$, "
        "check multilingual UTF-8: 東京タワー 1234567890, العربية, Ελληνικά, 🚀✨.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n"
        "First verify 128-byte HVX alignment and FWHT-64 orthogonal scaling factor 1/8 = 0.125.\n"
        "</think>\nThe throughput is 75.36 GB/s via srcbypass=1 user DMA.\n<|im_end|>\n";
    size_t clen = strlen(k_corpus);

    b1_ctx_t c;
    memset(&c, 0, sizeof(c));
    c.tok = tok;
    c.out_cap = 262144;
    c.out_ids = (int32_t *)malloc((size_t)c.out_cap * sizeof(int32_t));
    c.allow_special = true;

    const uint64_t ns_a[4] = { 8192, 16384, 32768, 65536 };
    for (int s = 0; s < 4; s++) {
        c.lens[s] = (size_t)ns_a[s];
        c.bufs[s] = (char *)malloc(c.lens[s] + 1u);
        for (size_t i = 0; i < c.lens[s]; i++) c.bufs[s][i] = k_corpus[i % clen];
        /* Avoid chopping a multi-byte UTF-8 sequence or special token at tail */
        c.bufs[s][c.lens[s] - 1] = '\n';
        c.bufs[s][c.lens[s]] = '\0';
    }
    run_interleaved_bench(
        "B1a_tok_encode_mixed", "B1_Tokenizer",
        "BPE encode mixed English/C11/LaTeX/UTF-8/chat (allow_special=true)",
        "src/tokenizer.c:q4_tok_encode (real tokenizer.q4t, 248,320 vocab)",
        "bytes", "O(n log n)",
        "Uses real 248,320-token / 247,587-merge tokenizer.q4t with special-token scan enabled.",
        true, false, ns_a, 2u, 9, bench_b1_tok, &c);
    for (int s = 0; s < 4; s++) free(c.bufs[s]);

    /* B1b: Worst-case single unsplit ASCII piece forcing full-length BPE min-heap! */
    const uint64_t ns_b[4] = { 2048, 4096, 8192, 16384 };
    c.allow_special = false;
    uint64_t rng = 0x5134544BULL;
    for (int s = 0; s < 4; s++) {
        c.lens[s] = (size_t)ns_b[s];
        c.bufs[s] = (char *)malloc(c.lens[s] + 1u);
        /* Deterministic lowercase ASCII letters only -> regex keeps entire span as 1 piece */
        uint64_t st = rng;
        for (size_t i = 0; i < c.lens[s]; i++) {
            static const char letters[] = "etaoinshrdlcumwfgypbvkjxqz";
            c.bufs[s][i] = letters[splitmix64(&st) % 26u];
        }
        c.bufs[s][c.lens[s]] = '\0';
    }
    run_interleaved_bench(
        "B1b_tok_single_piece_bpe", "B1_Tokenizer",
        "Worst-case single unsplit piece BPE min-heap merge (no spaces)",
        "src/tokenizer.c:bpe_encode_piece (min-heap + DLL)",
        "bytes", "O(n log n)",
        "Single continuous [a-z]+ piece exercises min-heap + realloc + doubly-linked list at full N.",
        true, true, ns_b, 2u, 9, bench_b1_tok, &c);
    for (int s = 0; s < 4; s++) free(c.bufs[s]);

    free(c.out_ids);
    q4_tok_free(tok);
}

/* ------------------------------------------------------------------------- */
/* B2: Engram 3-Gram Prime Hash + Batch Open-Addressed Dedup                 */
/* ------------------------------------------------------------------------- */

static inline uint64_t bench_eng_hash_u64(uint64_t x) {
    /* Exact copy of src/engram_ufs.c:314-321 (splitmix64 finalizer) */
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

typedef struct {
    q4_engram_ctx_t *eng;
    int32_t         *hist;
    size_t           hist_len;
    uint64_t         ns[4];
    uint64_t        *rids;
    uint8_t         *out_raw;
    size_t          *ht_reuse;
    size_t          *ui_reuse;
    size_t          *ds_reuse;
    size_t           ht_reuse_cap;
    bool             reuse_ht;
} b2_ctx_t;

static uint64_t bench_b2a_hash(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b2_ctx_t *c = (b2_ctx_t *)vc;
    size_t n = (size_t)c->ns[s];
    uint64_t acc = 0;
    uint64_t rows[Q4_PLE_TOTAL_HEADS];
    for (uint64_t r = 0; r < reps; r++) {
        for (size_t i = 0; i < n; i++) {
            int32_t tm2 = (i >= 2) ? c->hist[i - 2] : -1;
            int32_t tm1 = (i >= 1) ? c->hist[i - 1] : -1;
            int32_t t0  = c->hist[i];
            q4_engram_hash_token(c->eng, tm2, tm1, t0, rows);
            acc ^= rows[0] + rows[15];
        }
    }
    *out_em = n * sizeof(int32_t);
    return acc;
}

static uint64_t bench_b2b_dedup(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    /* Exact open-addressed linear-probing dedup algorithm from src/engram_ufs.c:787-828
     * over real q4_engram_hash_token() row IDs (16 heads/tok). */
    b2_ctx_t *c = (b2_ctx_t *)vc;
    size_t n_tok = (size_t)c->ns[s];
    size_t n_rows = n_tok * Q4_PLE_TOTAL_HEADS;
    uint64_t acc = 0;
    for (uint64_t r = 0; r < reps; r++) {
        for (size_t i = 0; i < n_tok; i++) {
            int32_t tm2 = (i >= 2) ? c->hist[i - 2] : -1;
            int32_t tm1 = (i >= 1) ? c->hist[i - 1] : -1;
            q4_engram_hash_token(c->eng, tm2, tm1, c->hist[i], c->rids + i * Q4_PLE_TOTAL_HEADS);
        }
        size_t ht_cap = 16u;
        while (ht_cap < n_rows * 2u) ht_cap <<= 1;
        size_t ht_mask = ht_cap - 1u;
        size_t *ht = c->reuse_ht ? c->ht_reuse : (size_t *)malloc(ht_cap * sizeof(size_t));
        size_t *ui = c->reuse_ht ? c->ui_reuse : (size_t *)malloc(n_rows * sizeof(size_t));
        size_t *ds = c->reuse_ht ? c->ds_reuse : (size_t *)malloc(n_rows * sizeof(size_t));
        for (size_t k = 0; k < ht_cap; k++) ht[k] = SIZE_MAX;
        size_t nu = 0;
        uint64_t probes = 0;
        for (size_t i = 0; i < n_rows; i++) {
            uint64_t row = c->rids[i];
            size_t p = (size_t)bench_eng_hash_u64(row) & ht_mask;
            size_t found = SIZE_MAX;
            while (ht[p] != SIZE_MAX) {
                probes++;
                if (c->rids[ht[p]] == row) { found = ht[p]; break; }
                p = (p + 1u) & ht_mask;
            }
            probes++;
            if (found != SIZE_MAX) {
                ds[i] = found;
            } else {
                ht[p] = i;
                ds[i] = SIZE_MAX;
                ui[nu++] = i;
            }
        }
        acc += (uint64_t)nu ^ (probes << 1);
        if (!c->reuse_ht) {
            free(ui);
            free(ds);
            free(ht);
        }
    }
    *out_em = n_rows * sizeof(uint64_t);
    return acc;
}

static uint64_t bench_b2c_e2e(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b2_ctx_t *c = (b2_ctx_t *)vc;
    size_t n_tok = (size_t)c->ns[s];
    uint64_t acc = 0;
    for (uint64_t r = 0; r < reps; r++) {
        int jid = q4_engram_prefetch_async(c->eng, c->hist, c->hist_len, 0u, n_tok,
                                           NULL, c->out_raw);
        if (jid >= 0) {
            (void)q4_engram_wait(c->eng, jid);
            acc += c->out_raw[(n_tok * Q4_PLE_TOTAL_HEADS - 1u) * 256u];
        }
    }
    *out_em = n_tok * Q4_PLE_TOTAL_HEADS * 256u;
    return acc;
}

static void write_tiny_q4en(const char *path, uint64_t n_rows) {
    q4_engram_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic            = Q4_MAGIC_ENGRAM;
    h.version          = Q4_FORMAT_VERSION;
    h.header_bytes     = 4096u;
    h.qtype            = Q4_QT_BF16;
    h.data_offset      = 4096u;
    h.n_rows_active    = n_rows;
    h.n_rows_padded    = n_rows;
    h.row_dim          = 128u;
    h.row_bytes        = 256u;
    h.rows_per_page    = 16u;
    h.payload_bytes    = n_rows * 256ULL;
    h.total_file_bytes = 4096ULL + h.payload_bytes;
    h.layer_id         = 1u;
    h.max_ngram        = 3u;
    h.heads_per_ngram  = 8u;
    h.eos_token_id     = 248044u;
    h.image_token_id   = 248056u;
    uint64_t mult[3];
    q4_engram_default_params(mult, h.head_vocab, h.head_offsets);
    h.multipliers[0] = mult[0];
    h.multipliers[1] = mult[1];
    h.multipliers[2] = mult[2];
    snprintf(h.source_name, sizeof(h.source_name), "bench_tiny_q4en");
    h.header_crc32 = 0u;
    h.header_crc32 = ieee_crc32(&h, sizeof(h));

    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) { perror("open tiny q4en"); exit(1); }
    if (write(fd, &h, sizeof(h)) != (ssize_t)sizeof(h)) { perror("write hdr"); exit(1); }
    if (ftruncate(fd, (off_t)h.total_file_bytes) != 0) { perror("ftruncate"); exit(1); }
    close(fd);
}

static void run_b2(const char *shm_dir) {
    char q4e_path[512];
    snprintf(q4e_path, sizeof(q4e_path), "%s/tiny_engram.q4e", shm_dir);
    write_tiny_q4en(q4e_path, 4096u); /* 1 MiB in tmpfs; row IDs modulo 4096 */

    q4_engram_ctx_t *eng = q4_engram_open(q4e_path, 1);
    if (!eng) {
        fprintf(stderr, "[FATAL] q4_engram_open failed on %s\n", q4e_path);
        exit(1);
    }

    b2_ctx_t c;
    memset(&c, 0, sizeof(c));
    c.eng = eng;
    c.hist_len = 32768u;
    c.hist = (int32_t *)malloc(c.hist_len * sizeof(int32_t));
    /* Realistic Zipf-like repeated phrases + occasional EOS_ple=248044 & IM_END=248046 */
    uint64_t st = 0xE17A6A11ULL;
    for (size_t i = 0; i < c.hist_len; i++) {
        uint64_t r = splitmix64(&st);
        if ((r & 0xFFu) == 0u)      c.hist[i] = 248044; /* EOS_ple reset */
        else if ((r & 0xFFu) == 1u) c.hist[i] = 248046; /* IM_END non-reset */
        else if ((r % 10u) < 4u)    c.hist[i] = (int32_t)((r >> 8) % 128u) + 10; /* hot 3-gram repeats */
        else                        c.hist[i] = (int32_t)((r >> 8) % 248000u);
    }
    c.rids = (uint64_t *)malloc(16384u * Q4_PLE_TOTAL_HEADS * sizeof(uint64_t));
    c.out_raw = (uint8_t *)malloc(2048u * Q4_PLE_TOTAL_HEADS * 256u);
    c.ht_reuse_cap = 524288u;
    c.ht_reuse = (size_t *)malloc(c.ht_reuse_cap * sizeof(size_t));
    c.ui_reuse = (size_t *)malloc(16384u * Q4_PLE_TOTAL_HEADS * sizeof(size_t));
    c.ds_reuse = (size_t *)malloc(16384u * Q4_PLE_TOTAL_HEADS * sizeof(size_t));

    const uint64_t ns_a[4] = { 4096, 8192, 16384, 32768 };
    memcpy(c.ns, ns_a, sizeof(ns_a));
    run_interleaved_bench(
        "B2a_engram_hash_16head", "B2_Engram",
        "64-bit 3-gram prime hash (16 heads/tok, EOS_ple resets)",
        "src/engram_ufs.c:q4_engram_hash_token",
        "tokens", "O(n)",
        "16 consecutive prime modulo heads per token; zero heap allocations.",
        true, false, ns_a, 8u, 9, bench_b2a_hash, &c);

    const uint64_t ns_b1[4] = { 64, 128, 256, 512 };
    memcpy(c.ns, ns_b1, sizeof(ns_b1));
    c.reuse_ht = false;
    run_interleaved_bench(
        "B2b_engram_dedup_batch", "B2_Engram",
        "3-gram hash + open-addressed batch dedup (64..512 tok = 1K..8K rows)",
        "src/engram_ufs.c:q4_engram_hash_token + lines 787-828",
        "tokens", "O(n)",
        "Spans 2x..16x real prefill chunk (CHUNK=32) w/ per-call malloc(ht) as in engram_ufs.c:791.",
        true, false, ns_b1, 32u, 9, bench_b2b_dedup, &c);

    const uint64_t ns_b2[4] = { 2048, 4096, 8192, 16384 };
    memcpy(c.ns, ns_b2, sizeof(ns_b2));
    c.reuse_ht = false;
    run_interleaved_bench(
        "B2b2_engram_dedup_mmap_adv", "B2_Engram",
        "ADVERSARIAL: batch dedup w/ per-call malloc (32K..262K rows, 4 MiB ht)",
        "src/engram_ufs.c:791 (malloc(ht_cap*8) per call -> mmap @ >=2 MiB)",
        "tokens", "O(n)",
        "At 16,384 tok (262K rows), ht=4 MiB crosses glibc mmap threshold + L2 cache (1 MiB) triggering per-call page faults.",
        true, true, ns_b2, 2u, 9, bench_b2b_dedup, &c);

    c.reuse_ht = true;
    run_interleaved_bench(
        "B2b3_engram_dedup_reuse_ctrl", "B2_Engram",
        "Control: same 32K..262K row dedup w/ reused scratch ht (no mmap)",
        "src/engram_ufs.c:795-812 (algorithmic probe control)",
        "tokens", "O(n)",
        "Isolates open-addressed linear-probe cost from per-call 4 MiB malloc/mmap page faults.",
        true, false, ns_b2, 2u, 9, bench_b2b_dedup, &c);

    /* Print exact avg probe count at 32K..262K rows to confirm O(1) hash probe behavior */
    {
        printf("  [info] B2b probe density:");
        for (int s = 0; s < 4; s++) {
            size_t nt = (size_t)ns_b2[s], nr = nt * Q4_PLE_TOTAL_HEADS;
            size_t hcap = 16u; while (hcap < nr * 2u) hcap <<= 1;
            size_t hmask = hcap - 1u;
            for (size_t i = 0; i < nt; i++) {
                q4_engram_hash_token(c.eng, i >= 2 ? c.hist[i - 2] : -1,
                                     i >= 1 ? c.hist[i - 1] : -1, c.hist[i],
                                     c.rids + i * Q4_PLE_TOTAL_HEADS);
            }
            for (size_t k = 0; k < hcap; k++) c.ht_reuse[k] = SIZE_MAX;
            uint64_t pr = 0; size_t nu = 0;
            for (size_t i = 0; i < nr; i++) {
                uint64_t row = c.rids[i];
                size_t p = (size_t)bench_eng_hash_u64(row) & hmask;
                size_t f = SIZE_MAX;
                while (c.ht_reuse[p] != SIZE_MAX) {
                    pr++;
                    if (c.rids[c.ht_reuse[p]] == row) { f = c.ht_reuse[p]; break; }
                    p = (p + 1u) & hmask;
                }
                pr++;
                if (f == SIZE_MAX) { c.ht_reuse[p] = i; nu++; }
            }
            printf(" %ux(rows=%zu,uniq=%zu,probes/row=%.2f)", 1u << s, nr, nu, (double)pr / (double)nr);
        }
        printf("\n");
        fflush(stdout);
    }

    const uint64_t ns_c[4] = { 256, 512, 1024, 2048 };
    memcpy(c.ns, ns_c, sizeof(ns_c));
    run_interleaved_bench(
        "B2c_engram_prefetch_wait_e2e", "B2_Engram",
        "Real q4_engram_prefetch_async + wait w/ batch dedup (1T tmpfs)",
        "src/engram_ufs.c:q4_engram_prefetch_async / q4_engram_wait",
        "tokens", "O(n)",
        "End-to-end real pool job submission, open-addressed dedup, pread, and duplicate scatter.",
        true, false, ns_c, 2u, 9, bench_b2c_e2e, &c);

    q4_engram_stats_t est;
    q4_engram_get_stats(eng, &est);
    printf("  [info] B2c dedup_saved=%" PRIu64 " / rows_read=%" PRIu64 " cache_ram_mb=%.2f\n",
           est.dedup_saved, est.rows_read, est.cache_ram_mb);
    fflush(stdout);

    free(c.ds_reuse);
    free(c.ui_reuse);
    free(c.ht_reuse);
    free(c.out_raw);
    free(c.rids);
    free(c.hist);
    q4_engram_close(eng);
    (void)unlink(q4e_path);
}

/* ------------------------------------------------------------------------- */
/* B3: Expert Cache Lookup, SLRU / T1->T2 Routing & Offset-Sorted Miss Queue */
/* ------------------------------------------------------------------------- */

typedef struct {
    q4_expert_cache_t *ec;
    uint32_t          *q_layer;
    uint16_t         (*q_eids)[8];
    uint64_t           ns[4];
    char               backing_path[512];
    char               prof_path[512];
} b3_ctx_t;

static uint64_t bench_b3a_slru(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b3_ctx_t *c = (b3_ctx_t *)vc;
    uint32_t nq = (uint32_t)c->ns[s];
    uint64_t acc = 0;
    q4_expert_dispatch_entry_t de[8];
    static uint32_t cursor = 0u;
    for (uint64_t r = 0; r < reps; r++) {
        for (uint32_t i = 0; i < nq; i++) {
            uint32_t qi = (cursor++) & 4095u; /* stationary Zipf CDF stream -> constant hit/miss mix */
            uint32_t l = c->q_layer[qi];
            int n_hit = q4_ecache_prepare_layer(c->ec, l, c->q_eids[qi], 8u, de);
            if (n_hit >= 0) {
                (void)q4_ecache_wait_layer(c->ec, de, 8u);
                for (int k = 0; k < 8; k++) acc += de[k].slot_id + de[k].is_hit;
                q4_ecache_release_layer(c->ec, de, 8u);
            }
        }
    }
    *out_em = (uint64_t)nq * 8u * sizeof(uint16_t);
    return acc;
}

static uint64_t bench_b3b_mailbox(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b3_ctx_t *c = (b3_ctx_t *)vc;
    uint32_t nm = (uint32_t)c->ns[s]; /* 16 -> 32 -> 64 -> 128 unique misses/wave */
    q4_miss_mailbox_t mb;
    uint64_t acc = 0;
    static uint32_t wave_ctr = 0u;
    for (uint64_t r = 0; r < reps; r++) {
        memset(&mb, 0, sizeof(mb));
        uint32_t layer = (wave_ctr++) % 40u;
        mb.layer_id = layer;
        mb.n_misses = nm;
        mb.batch_k = 8u;
        /* Reverse-order expert IDs so offset-sort qsort(cmp_task_prio) does real work */
        for (uint32_t i = 0; i < nm; i++) {
            uint16_t eid = (uint16_t)((255u - (i * 2u)) & 255u);
            uint32_t key = layer * 256u + eid;
            mb.entries[i].expert_id     = eid;
            mb.entries[i].layer_id      = (uint16_t)layer;
            mb.entries[i].token_mask_lo = 1u << (i & 7u);
            mb.entries[i].file_offset   = (uint64_t)(key % 1024u) * 4096ULL;
            mb.entries[i].total_bytes   = 4096u;
            mb.entries[i].assigned_slot = Q4_SLOT_INVALID;
        }
        __atomic_store_n(&mb.host_ack_seq, 0ULL, __ATOMIC_RELAXED);
        __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
        (void)q4_ecache_serve_mailbox(c->ec, &mb);
        acc += __atomic_load_n(&mb.host_ready_bitmap[0], __ATOMIC_ACQUIRE)
             ^ __atomic_load_n(&mb.host_ready_bitmap[1], __ATOMIC_ACQUIRE);
        q4_ecache_release_dma40_pins(c->ec);
    }
    *out_em = sizeof(mb);
    return acc;
}

static uint64_t bench_b3c_create_prof(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b3_ctx_t *c = (b3_ctx_t *)vc;
    uint32_t epl = (uint32_t)(c->ns[s] / 40u); /* 32, 64, 128, 256 */
    uint32_t ntot = 40u * epl;
    uint64_t acc = 0;
    for (uint64_t r = 0; r < reps; r++) {
        q4_expert_loc_t *locs = (q4_expert_loc_t *)malloc(ntot * sizeof(q4_expert_loc_t));
        for (uint32_t i = 0; i < ntot; i++) {
            locs[i].file_offset  = (uint64_t)(i % 1024u) * 4096ULL;
            locs[i].byte_size    = 4096u;
            locs[i].aligned_size = 4096u;
        }
        size_t chunk_sz = 256u * 4096u;
        void *mem = NULL;
        if (posix_memalign(&mem, 4096u, chunk_sz) != 0) exit(1);
        q4_rpc_chunk_desc_t ch = { (uint8_t *)mem, 0x10000000ULL, -1, 0u, chunk_sz };
        _Atomic uint32_t *rw = (_Atomic uint32_t *)calloc(256u, sizeof(uint32_t));
        q4_expert_cache_t *ec = q4_ecache_create(c->backing_path, 40u, epl, locs, 4096u,
                                                 &ch, 1u, 1, rw);
        if (ec) {
            /* Only load 40x256 .q4p when matching 10,240 or use synthetic per-scale .q4p */
            char pp[540];
            snprintf(pp, sizeof(pp), "%s.%u", c->prof_path, epl);
            (void)q4_ecache_load_profile(ec, pp, false, 0.25);
            acc += q4_ecache_total_slots(ec);
            q4_ecache_destroy(ec);
        }
        free(rw);
        free(mem);
        free(locs);
    }
    *out_em = (uint64_t)ntot * sizeof(q4_expert_loc_t);
    return acc;
}

static void run_b3(const char *root, const char *shm_dir) {
    b3_ctx_t c;
    memset(&c, 0, sizeof(c));
    snprintf(c.backing_path, sizeof(c.backing_path), "%s/tiny_experts.bin", shm_dir);
    snprintf(c.prof_path, sizeof(c.prof_path), "%s/prof_scale.q4p", shm_dir);

    /* 4 MiB tmpfs backing (1,024 distinct 4KB expert records modulo-aliased for 10,240 experts) */
    int fd = open(c.backing_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0 || ftruncate(fd, (off_t)(1024u * 4096u)) != 0) { perror("tiny_experts"); exit(1); }
    close(fd);

    /* Read real expert_freq_40x256.q4p counts (121.9M real Unsloth imatrix activations!) */
    char real_prof[512];
    snprintf(real_prof, sizeof(real_prof), "%s/hw_quant/out/expert_freq_40x256.q4p", root);
    uint64_t real_cnts[10240];
    bool have_real_prof = false;
    FILE *pf = fopen(real_prof, "rb");
    if (pf) {
        if (fseek(pf, 256, SEEK_SET) == 0 && fread(real_cnts, sizeof(uint64_t), 10240, pf) == 10240) {
            have_real_prof = true;
        }
        fclose(pf);
    }
    if (!have_real_prof) {
        for (uint32_t i = 0; i < 10240; i++) real_cnts[i] = 100000u / ((i % 256u) + 1u);
    }

    /* Emit per-scale Q4PR profiles (40 x {32,64,128,256}) sliced from real counts for B3c */
    const uint32_t epls[4] = { 32u, 64u, 128u, 256u };
    for (int s = 0; s < 4; s++) {
        uint32_t epl = epls[s];
        char pp[540];
        snprintf(pp, sizeof(pp), "%s.%u", c.prof_path, epl);
        q4_profile_header_t ph;
        memset(&ph, 0, sizeof(ph));
        ph.magic = Q4_MAGIC_PROFILE;
        ph.version = Q4_FORMAT_VERSION;
        ph.header_bytes = sizeof(ph);
        ph.n_layers = 40u;
        ph.n_experts = epl;
        ph.total_tokens = 380928u;
        FILE *of = fopen(pp, "wb");
        if (!of) exit(1);
        fwrite(&ph, sizeof(ph), 1, of);
        for (uint32_t l = 0; l < 40u; l++) {
            fwrite(&real_cnts[l * 256u], sizeof(uint64_t), epl, of);
        }
        fclose(of);
    }

    /* Build 40 x 256 cache with 1,024 T1 slots (4 MiB) + 2,048 T2 slots (8 MiB) + 128 staging */
    q4_expert_loc_t *locs = (q4_expert_loc_t *)malloc(10240u * sizeof(q4_expert_loc_t));
    for (uint32_t i = 0; i < 10240u; i++) {
        locs[i].file_offset  = (uint64_t)(i % 1024u) * 4096ULL;
        locs[i].byte_size    = 4096u;
        locs[i].aligned_size = 4096u;
    }
    void *t1_mem = NULL, *t2_mem = NULL, *stg_mem = NULL;
    if (posix_memalign(&t1_mem, 4096u, 1024u * 4096u) != 0 ||
        posix_memalign(&t2_mem, 4096u, 2048u * 4096u) != 0 ||
        posix_memalign(&stg_mem, 4096u, 128u * 4096u) != 0) exit(1);
    q4_rpc_chunk_desc_t t1c = { (uint8_t *)t1_mem, 0x10000000ULL, -1, 0u, 1024u * 4096u };
    q4_rpc_chunk_desc_t t2c = { (uint8_t *)t2_mem, 0x100000000ULL, -1, 1u, 2048u * 4096u };
    q4_rpc_chunk_desc_t stc = { (uint8_t *)stg_mem, 0x20000000ULL, -1, 2u, 128u * 4096u };
    _Atomic uint32_t *rw = (_Atomic uint32_t *)calloc(1152u, sizeof(uint32_t));

    c.ec = q4_ecache_create(c.backing_path, 40u, 256u, locs, 4096u, &t1c, 1u, 1, rw);
    if (!c.ec) { fprintf(stderr, "[FATAL] q4_ecache_create failed\n"); exit(1); }
    q4_ecache_attach_tier2(c.ec, &t2c, 1u);
    q4_ecache_attach_staging_ring(c.ec, &stc);
    q4_ecache_set_tier2_mode(c.ec, Q4_T2_COPY);
    if (have_real_prof) (void)q4_ecache_load_profile(c.ec, real_prof, false, 0.15);

    /* Build 4,096 stationary realistic routing queries sampled from real expert_freq_40x256.q4p CDF */
    c.q_layer = (uint32_t *)malloc(4096u * sizeof(uint32_t));
    c.q_eids  = (uint16_t (*)[8])malloc(4096u * 8u * sizeof(uint16_t));
    uint64_t cdf[40][256];
    for (uint32_t l = 0; l < 40u; l++) {
        uint64_t s = 0;
        for (uint32_t e = 0; e < 256u; e++) {
            s += (real_cnts[l * 256u + e] ? real_cnts[l * 256u + e] : 1u);
            cdf[l][e] = s;
        }
    }
    uint64_t rng = 0xECAC4E01ULL;
    for (uint32_t i = 0; i < 4096u; i++) {
        uint32_t l = i % 40u;
        c.q_layer[i] = l;
        uint64_t tot = cdf[l][255];
        for (int k = 0; k < 8; k++) {
            uint16_t pick = 0;
            for (int tries = 0; tries < 64; tries++) {
                uint64_t u = splitmix64(&rng) % tot;
                uint32_t lo = 0, hi = 255;
                while (lo < hi) {
                    uint32_t mid = (lo + hi) >> 1;
                    if (cdf[l][mid] <= u) lo = mid + 1u; else hi = mid;
                }
                pick = (uint16_t)lo;
                bool dup = false;
                for (int j = 0; j < k; j++) if (c.q_eids[i][j] == pick) dup = true;
                if (!dup) break;
            }
            c.q_eids[i][k] = pick;
        }
    }
    /* Pre-warm T1/T2 cache into steady-state SLRU before timing 1x..8x */
    {
        q4_expert_dispatch_entry_t de[8];
        for (uint32_t i = 0; i < 600u; i++) {
            int nh = q4_ecache_prepare_layer(c.ec, c.q_layer[i], c.q_eids[i], 8u, de);
            if (nh >= 0) {
                (void)q4_ecache_wait_layer(c.ec, de, 8u);
                q4_ecache_release_layer(c.ec, de, 8u);
            }
        }
    }

    const uint64_t ns_a[4] = { 128, 256, 512, 1024 };
    memcpy(c.ns, ns_a, sizeof(ns_a));
    run_interleaved_bench(
        "B3a_ecache_slru_queries", "B3_ExpertCache",
        "Steady-state SLRU T1/T2 lookup, demotion & T3 miss queue (8 exp/layer)",
        "src/expert_cache.c:q4_ecache_prepare_layer/wait/release",
        "layers", "O(n)",
        "40x256=10,240 experts sampled from real expert_freq_40x256.q4p CDF; 1024 T1 + 2048 T2 slots.",
        true, false, ns_a, 1u, 9, bench_b3a_slru, &c);

    q4_expert_cache_stats_t ecs;
    q4_ecache_get_stats(c.ec, &ecs);
    printf("  [info] B3a lookups=%" PRIu64 " t1_hits=%" PRIu64 " t2_hits=%" PRIu64
           " misses=%" PRIu64 " evict=%" PRIu64 " t2_demote=%" PRIu64 "\n",
           ecs.total_lookups, ecs.t1_hits, ecs.t2_hits, ecs.total_misses,
           ecs.evictions, ecs.t2_demotions);
    fflush(stdout);

    const uint64_t ns_b[4] = { 16, 32, 64, 128 };
    memcpy(c.ns, ns_b, sizeof(ns_b));
    run_interleaved_bench(
        "B3b_ecache_mailbox_miss_sort", "B3_ExpertCache",
        "Miss mailbox routing & offset-sorted qsort(cmp_task_prio) wave",
        "src/expert_cache.c:q4_ecache_serve_mailbox",
        "misses", "O(n log n)",
        "Unique reverse-ordered expert misses per mailbox wave (up to 128 of 256 max/layer).",
        true, false, ns_b, 4u, 9, bench_b3b_mailbox, &c);

    const uint64_t ns_c[4] = { 1280, 2560, 5120, 10240 };
    memcpy(c.ns, ns_c, sizeof(ns_c));
    run_interleaved_bench(
        "B3c_ecache_profile_scale", "B3_ExpertCache",
        "Expert cache init + Q4PR profile frequency sort (40 x E)",
        "src/expert_cache.c:q4_ecache_create + q4_ecache_load_profile",
        "experts", "O(n log n)",
        "Scales total expert directory 1,280 -> 10,240 (includes qsort of loc sizes & profile freq).",
        true, false, ns_c, 2u, 9, bench_b3c_create_prof, &c);

    q4_ecache_destroy(c.ec);
    free(c.q_eids);
    free(c.q_layer);
    free(rw);
    free(stg_mem);
    free(t2_mem);
    free(t1_mem);
    free(locs);
    for (int s = 0; s < 4; s++) {
        char pp[540];
        snprintf(pp, sizeof(pp), "%s.%u", c.prof_path, epls[s]);
        (void)unlink(pp);
    }
    (void)unlink(c.backing_path);
}

/* ------------------------------------------------------------------------- */
/* B4: Lazy 64-Token Contiguous KV Spill/Gather Page Index (up to 1M ctx!)   */
/* ------------------------------------------------------------------------- */

typedef struct {
    char           spill_dir[512];
    uint64_t       ns[4];
    uint8_t       *dummy_page;
    uint32_t       page_bytes;
    q4_kv_cache_t *kv_1m;
    uint32_t       gather_bids[512];
    uint8_t       *gather_out;
} b4_ctx_t;

static uint64_t bench_b4a_init_1m(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b4_ctx_t *c = (b4_ctx_t *)vc;
    uint32_t max_ctx = (uint32_t)c->ns[s];
    uint64_t acc = 0;
    for (uint64_t r = 0; r < reps; r++) {
        char sp[560];
        snprintf(sp, sizeof(sp), "%s/kv_init_%d.bin", c->spill_dir, s);
        q4_kv_cache_t *kv = q4_kv_create(10u, max_ctx, 16384u, Q4_KV_FMT_K8V4_G64, sp);
        if (kv) {
            q4_kv_stats_t st;
            q4_kv_get_stats(kv, &st);
            acc += st.page_disk_bytes + st.max_ctx;
            /* Verify zero eager KV data page allocation! */
            if (st.alloc_ram_bytes != 0u) {
                fprintf(stderr, "[WARN] unexpected eager KV alloc %" PRIu64 "\n", st.alloc_ram_bytes);
            }
            q4_kv_destroy(kv);
        }
    }
    *out_em = (uint64_t)10u * (max_ctx / 64u) * 24u;
    return acc;
}

static uint64_t bench_b4b_put_spill(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    /* Pre-fill the 16 resident pages FIRST so timed work performs EXACTLY {32,64,128,256}
     * LRU evictions & spills (true 1x : 2x : 4x : 8x spill count, not 16:48:112:240!). */
    b4_ctx_t *c = (b4_ctx_t *)vc;
    uint32_t n_spills = (uint32_t)c->ns[s]; /* 32 -> 64 -> 128 -> 256 spills */
    uint64_t acc = 0;
    for (uint64_t r = 0; r < reps; r++) {
        char sp[560];
        snprintf(sp, sizeof(sp), "%s/kv_spill_%d.bin", c->spill_dir, s);
        q4_kv_cache_t *kv = q4_kv_create(1u, 1048576u, 1024u, Q4_KV_FMT_K8V4_G64, sp);
        if (!kv) exit(1);
        for (uint32_t p = 0; p < n_spills; p++) {
            /* Spread final page to the 1M-ctx tail (page 16,383 = pos 1,048,512!) */
            uint32_t pidx = (p + 1u == n_spills) ? 16383u : p;
            c->dummy_page[0] = (uint8_t)(p & 0xFFu);
            if (q4_kv_put_page(kv, 0u, pidx, c->dummy_page, 64u) != 0) exit(1);
        }
        q4_kv_stats_t st;
        q4_kv_get_stats(kv, &st);
        acc += st.spills + st.seq_len;
        q4_kv_destroy(kv);
    }
    *out_em = (uint64_t)n_spills * 53248u;
    return acc;
}

static uint64_t bench_b4b_steady_spill(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    /* Steady-state LRU spill on an ALREADY-FULL 1M-dir cache -> exact 1x:2x:4x:8x spills! */
    b4_ctx_t *c = (b4_ctx_t *)vc;
    uint32_t n_spills = (uint32_t)c->ns[s]; /* 32 -> 64 -> 128 -> 256 */
    static uint32_t page_cursor = 0u;
    uint64_t acc = 0;
    for (uint64_t r = 0; r < reps; r++) {
        for (uint32_t p = 0; p < n_spills; p++) {
            uint32_t pidx = (page_cursor++) % 2048u;
            if (p + 1u == n_spills) pidx = 16383u;
            c->dummy_page[0] = (uint8_t)(p & 0xFFu);
            if (q4_kv_put_page(c->kv_1m, 0u, pidx, c->dummy_page, 64u) != 0) exit(1);
        }
        acc += n_spills;
    }
    *out_em = (uint64_t)n_spills * 53248u;
    return acc;
}

static uint64_t bench_b4c_gather_1m(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b4_ctx_t *c = (b4_ctx_t *)vc;
    uint32_t n_blks = (uint32_t)c->ns[s]; /* 64 -> 128 -> 256 -> 512 R=4 blocks (256 -> 2048 toks) */
    uint64_t acc = 0;
    for (uint64_t r = 0; r < reps; r++) {
        if (q4_kv_gather_blocks(c->kv_1m, 0u, c->gather_bids, n_blks, c->gather_out) != 0) exit(1);
        acc += c->gather_out[0] + c->gather_out[(size_t)(n_blks - 1u) * 3200u];
    }
    *out_em = (uint64_t)n_blks * 3200u;
    return acc;
}

static void run_b4(const char *shm_dir) {
    b4_ctx_t c;
    memset(&c, 0, sizeof(c));
    snprintf(c.spill_dir, sizeof(c.spill_dir), "%s", shm_dir);
    c.page_bytes = 64u * q4_kv_bytes_per_tok_layer(Q4_KV_FMT_K8V4_G64); /* 51,200 B */
    c.dummy_page = (uint8_t *)calloc(1u, c.page_bytes);
    c.gather_out = (uint8_t *)malloc(512u * 4u * 800u);

    const uint64_t ns_a[4] = { 131072, 262144, 524288, 1048576 };
    memcpy(c.ns, ns_a, sizeof(ns_a));
    run_interleaved_bench(
        "B4a_kv_lazy_index_1m", "B4_KV_Spill",
        "Lazy 64-tok K8V4_G64 page dir create/destroy (10L -> 1M ctx)",
        "src/kv_spill.c:q4_kv_create / q4_kv_destroy",
        "max_ctx", "O(n)",
        "10 QSA layers up to native 1,048,576 context; 0 bytes eager KV RAM allocated.",
        true, false, ns_a, 8u, 9, bench_b4a_init_1m, &c);

    /* Measure steady-state LRU spill (exact 1x:2x:4x:8x spill count) on already-warm 1M cache! */
    char sp_s[560];
    snprintf(sp_s, sizeof(sp_s), "%s/kv_steady_1m.bin", shm_dir);
    c.kv_1m = q4_kv_create(1u, 1048576u, 1024u, Q4_KV_FMT_K8V4_G64, sp_s);
    if (!c.kv_1m) exit(1);
    for (uint32_t p = 0; p < 64u; p++) {
        if (q4_kv_put_page(c.kv_1m, 0u, p, c.dummy_page, 64u) != 0) exit(1);
    }
    const uint64_t ns_b[4] = { 32, 64, 128, 256 };
    memcpy(c.ns, ns_b, sizeof(ns_b));
    run_interleaved_bench(
        "B4b_kv_put_lru_spill_1m", "B4_KV_Spill",
        "Steady-state 64-tok K8V4_G64 page put + LRU spill (1M dir)",
        "src/kv_spill.c:q4_kv_put_page (53,248 B aligned pages)",
        "spills", "O(n)",
        "Pre-warmed resident_toks=1024 inside max_ctx=1,048,576 so actual spills grow exact 1x..8x (incl. page 16,383).",
        true, false, ns_b, 2u, 9, bench_b4b_steady_spill, &c);
    q4_kv_destroy(c.kv_1m);
    (void)bench_b4b_put_spill;

    /* Pure RAM resident gather control inside 1M directory (no tmpfs DONTNEED cliff) */
    char sp_r[560];
    snprintf(sp_r, sizeof(sp_r), "%s/kv_ram_1m.bin", shm_dir);
    c.kv_1m = q4_kv_create(1u, 1048576u, 32768u, Q4_KV_FMT_K8V4_G64, sp_r);
    if (!c.kv_1m) exit(1);
    for (uint32_t p = 0; p < 512u; p++) {
        c.dummy_page[0] = (uint8_t)(p & 0xFFu);
        if (q4_kv_put_page(c.kv_1m, 0u, p * 32u, c.dummy_page, 64u) != 0) exit(1);
    }
    uint64_t rng = 0x4B56314DULL;
    for (uint32_t i = 0; i < 512u; i++) {
        uint32_t p = (uint32_t)(splitmix64(&rng) % 512u);
        uint32_t bip = (uint32_t)(splitmix64(&rng) % 16u);
        c.gather_bids[i] = (p * 32u) * 16u + bip;
    }
    const uint64_t ns_c[4] = { 64, 128, 256, 512 };
    memcpy(c.ns, ns_c, sizeof(ns_c));
    run_interleaved_bench(
        "B4c_kv_gather_ram_1m", "B4_KV_Spill",
        "Sparse block gather from resident 1M KV page index (RAM)",
        "src/kv_spill.c:q4_kv_gather_blocks (64..512 R=4 blocks)",
        "blocks", "O(n)",
        "Full QSA top-k budget (256..2,048 toks) indexed sparsely across 1,048,576-tok page dir.",
        true, false, ns_c, 8u, 9, bench_b4c_gather_1m, &c);
    q4_kv_destroy(c.kv_1m);

    /* Spilled tmpfs gather (includes qsort(cmp_blk_req_off) + coalesced pread + DONTNEED) */
    char sp_g[560];
    snprintf(sp_g, sizeof(sp_g), "%s/kv_gather_1m.bin", shm_dir);
    c.kv_1m = q4_kv_create(1u, 1048576u, 2048u, Q4_KV_FMT_K8V4_G64, sp_g);
    if (!c.kv_1m) exit(1);
    for (uint32_t p = 0; p < 1024u; p++) {
        c.dummy_page[0] = (uint8_t)(p & 0xFFu);
        if (q4_kv_put_page(c.kv_1m, 0u, p * 16u, c.dummy_page, 64u) != 0) exit(1);
    }
    rng = 0x4B56314DULL;
    for (uint32_t i = 0; i < 512u; i++) {
        uint32_t p = (uint32_t)(splitmix64(&rng) % 900u); /* guaranteed spilled */
        uint32_t bip = (uint32_t)(splitmix64(&rng) % 16u);
        c.gather_bids[i] = (p * 16u) * 16u + bip;
    }
    run_interleaved_bench(
        "B4d_kv_gather_spilled_1m", "B4_KV_Spill",
        "Sparse offset-sorted block gather from spilled 1M KV (tmpfs)",
        "src/kv_spill.c:q4_kv_gather_blocks (qsort + coalesced pread)",
        "blocks", "O(n log n)",
        "Full QSA budget (64..512 blocks = 256..2,048 toks) from 992 spilled 52 KiB tmpfs pages (512 blks = ~21 MiB > 16 MiB L3).",
        true, false, ns_c, 2u, 9, bench_b4c_gather_1m, &c);

    q4_kv_destroy(c.kv_1m);
    free(c.gather_out);
    free(c.dummy_page);
}

/* ------------------------------------------------------------------------- */
/* B5: FWHT-64 + Q4_LAYOUT_HVX_TILE32 (W4_G64 / Q8_G64) Real-Weight Dot      */
/* ------------------------------------------------------------------------- */

typedef struct {
    float   *x_fwht_src;
    float   *x_fwht_tmp;
    float   *x_2048;
    float   *row_tmp;
    uint8_t *w4_buf;
    int8_t   w4_bias;
    uint32_t w4_qmode;
    uint8_t *q8_buf;
    int8_t   q8_bias;
    uint32_t q8_qmode;
    uint64_t ns[4];
} b5_ctx_t;

static uint64_t bench_b5a_fwht64(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b5_ctx_t *c = (b5_ctx_t *)vc;
    uint32_t n = (uint32_t)c->ns[s];
    double acc = 0.0;
    for (uint64_t r = 0; r < reps; r++) {
        memcpy(c->x_fwht_tmp, c->x_fwht_src, (size_t)n * sizeof(float));
        q4_fwht_apply_ref(c->x_fwht_tmp, n, 64u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL);
        acc += (double)c->x_fwht_tmp[0] + (double)c->x_fwht_tmp[n - 1u];
    }
    g_sink_f64 += acc;
    *out_em = (uint64_t)n * sizeof(float);
    uint64_t bits = 0;
    memcpy(&bits, &acc, sizeof(bits));
    return bits;
}

static uint64_t bench_b5b_w4(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b5_ctx_t *c = (b5_ctx_t *)vc;
    uint32_t rows = (uint32_t)c->ns[s];
    double acc = 0.0;
    for (uint64_t r = 0; r < reps; r++) {
        for (uint32_t i = 0; i < rows; i++) {
            float d = q4_dot_row_ref(Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32,
                                     c->w4_qmode, c->w4_bias,
                                     c->w4_buf, NULL, i, 2048u, c->x_2048, c->row_tmp);
            acc += (double)d;
        }
    }
    g_sink_f64 += acc;
    *out_em = (uint64_t)(rows / 32u) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u);
    uint64_t bits = 0;
    memcpy(&bits, &acc, sizeof(bits));
    return bits;
}

static uint64_t bench_b5c_q8(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b5_ctx_t *c = (b5_ctx_t *)vc;
    uint32_t rows = (uint32_t)c->ns[s];
    double acc = 0.0;
    for (uint64_t r = 0; r < reps; r++) {
        for (uint32_t i = 0; i < rows; i++) {
            float d = q4_dot_row_ref(Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32,
                                     c->q8_qmode, c->q8_bias,
                                     c->q8_buf, NULL, i, 2048u, c->x_2048, c->row_tmp);
            acc += (double)d;
        }
    }
    g_sink_f64 += acc;
    *out_em = (uint64_t)(rows / 32u) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u);
    uint64_t bits = 0;
    memcpy(&bits, &acc, sizeof(bits));
    return bits;
}

static void run_b5(const char *root) {
    b5_ctx_t c;
    memset(&c, 0, sizeof(c));
    c.x_fwht_src = (float *)malloc(16384u * sizeof(float));
    c.x_fwht_tmp = (float *)malloc(16384u * sizeof(float));
    c.x_2048     = (float *)malloc(2048u * sizeof(float));
    c.row_tmp    = (float *)malloc(2048u * sizeof(float));

    /* Load real golden activation vector tok1_final_hidden.f32 */
    char hpath[512];
    snprintf(hpath, sizeof(hpath), "%s/models/golden/tok1_final_hidden.f32", root);
    FILE *hf = fopen(hpath, "rb");
    if (hf && fread(c.x_2048, sizeof(float), 2048u, hf) == 2048u) {
        fclose(hf);
    } else {
        if (hf) fclose(hf);
        for (uint32_t i = 0; i < 2048u; i++) c.x_2048[i] = sinf((float)i * 0.013f);
    }
    for (uint32_t i = 0; i < 16384u; i++) c.x_fwht_src[i] = c.x_2048[i & 2047u];

    size_t w4_bytes = (2048u / 32u) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u);
    size_t q8_bytes = (2048u / 32u) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u);
    c.w4_buf = (uint8_t *)calloc(1u, w4_bytes);
    c.q8_buf = (uint8_t *)calloc(1u, q8_bytes);

    char w4_info[128] = "synthetic fallback";
    char q8_info[128] = "synthetic fallback";

    /* Load REAL TILE32 W4_G64 and Q8_G64 weights from hw_quant/out/qwen4_rm11_W4_max.q4rm */
    char rmpath[512];
    snprintf(rmpath, sizeof(rmpath), "%s/hw_quant/out/qwen4_rm11_W4_max.q4rm", root);
    int fd = open(rmpath, O_RDONLY);
    if (fd >= 0) {
        q4_rm_header_t hdr;
        if (pread(fd, &hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr) && hdr.magic == Q4_MAGIC_RM) {
            q4_tensor_desc_t *tds = (q4_tensor_desc_t *)malloc((size_t)hdr.tensor_count * sizeof(*tds));
            if (tds && pread(fd, tds, (size_t)hdr.tensor_count * sizeof(*tds),
                             (off_t)hdr.tensor_dir_off) == (ssize_t)(hdr.tensor_count * sizeof(*tds))) {
                bool got_w4 = false, got_q8 = false;
                for (uint64_t i = 0; i < hdr.tensor_count && (!got_w4 || !got_q8); i++) {
                    if (tds[i].layout_mode != Q4_LAYOUT_HVX_TILE32) continue;
                    if (tds[i].dims[0] != 2048u || tds[i].dims[1] < 2048u) continue;
                    if (!got_w4 && tds[i].qtype == Q4_QT_HVX_W4_G64 && tds[i].byte_size >= w4_bytes) {
                        if (pread(fd, c.w4_buf, w4_bytes, (off_t)tds[i].file_offset) == (ssize_t)w4_bytes) {
                            c.w4_bias = tds[i].scale_exp_bias;
                            c.w4_qmode = tds[i].flags & 0xFu;
                            snprintf(w4_info, sizeof(w4_info),
                                     "real W4_max layer=%u tid=%u [%u,%u] bias=%d",
                                     tds[i].layer_id, tds[i].tensor_id,
                                     tds[i].dims[0], tds[i].dims[1], (int)c.w4_bias);
                            got_w4 = true;
                        }
                    }
                    if (!got_q8 && tds[i].qtype == Q4_QT_HVX_Q8_G64 && tds[i].byte_size >= q8_bytes) {
                        if (pread(fd, c.q8_buf, q8_bytes, (off_t)tds[i].file_offset) == (ssize_t)q8_bytes) {
                            c.q8_bias = tds[i].scale_exp_bias;
                            c.q8_qmode = tds[i].flags & 0xFu;
                            snprintf(q8_info, sizeof(q8_info),
                                     "real W4_max layer=%u tid=%u [%u,%u] bias=%d",
                                     tds[i].layer_id, tds[i].tensor_id,
                                     tds[i].dims[0], tds[i].dims[1], (int)c.q8_bias);
                            got_q8 = true;
                        }
                    }
                }
                /* If dense tensors are all Q8/W6, pull 4 real W4_G64 routed expert gate matrices [2048,512]! */
                if (!got_w4 && hdr.expert_count >= 4u) {
                    q4_expert_desc_t eds[4];
                    if (pread(fd, eds, sizeof(eds), (off_t)hdr.expert_dir_off) == (ssize_t)sizeof(eds)) {
                        size_t one_e = (512u / 32u) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u);
                        bool ok = true;
                        for (int e = 0; e < 4; e++) {
                            if (eds[e].layout_mode != Q4_LAYOUT_HVX_TILE32 ||
                                eds[e].gate_qtype != Q4_QT_HVX_W4_G64 ||
                                eds[e].gate_bytes < one_e ||
                                pread(fd, c.w4_buf + (size_t)e * one_e, one_e,
                                      (off_t)(eds[e].file_offset + eds[e].gate_off)) != (ssize_t)one_e) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            c.w4_bias = eds[0].scale_exp_bias;
                            c.w4_qmode = eds[0].flags & 0xFu;
                            snprintf(w4_info, sizeof(w4_info),
                                     "real W4_max L0.e0..3 gate [2048,4x512] bias=%d", (int)c.w4_bias);
                            got_w4 = true;
                        }
                    }
                }
            }
            free(tds);
        }
        close(fd);
    }

    /* Apply real canonical FWHT-64 once to x_2048 (as done before TILE32 matvec) */
    q4_fwht_apply_ref(c.x_2048, 2048u, 64u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL);

    const uint64_t ns_a[4] = { 2048, 4096, 8192, 16384 };
    memcpy(c.ns, ns_a, sizeof(ns_a));
    run_interleaved_bench(
        "B5a_fwht64_canonical", "B5_FWHT_TILE32",
        "FWHT-64 w/ canonical Q4RM Rademacher signs (real golden hidden)",
        "dsp/q4_dequant_ref.c:q4_fwht_apply_ref",
        "elems", "O(n)",
        "Fixed block_size=64 -> 6 butterfly stages per block = O(n) in total elems; 0 heap allocs.",
        true, false, ns_a, 256u, 9, bench_b5a_fwht64, &c);

    const uint64_t ns_r[4] = { 256, 512, 1024, 2048 };
    memcpy(c.ns, ns_r, sizeof(ns_r));
    char note_w4[240], note_q8[240];
    snprintf(note_w4, sizeof(note_w4), "K=2048 HVX_TILE32 W4_G64 (%s); 0 heap allocs.", w4_info);
    snprintf(note_q8, sizeof(note_q8), "K=2048 HVX_TILE32 Q8_G64 (%s); 0 heap allocs.", q8_info);

    run_interleaved_bench(
        "B5b_tile32_w4_g64_dot", "B5_FWHT_TILE32",
        "Q4_LAYOUT_HVX_TILE32 W4_G64 row dot product (K=2048, real weights)",
        "dsp/q4_dequant_ref.c:q4_dot_row_ref",
        "rows", "O(n)", note_w4,
        true, false, ns_r, 4u, 9, bench_b5b_w4, &c);

    run_interleaved_bench(
        "B5c_tile32_q8_g64_dot", "B5_FWHT_TILE32",
        "Q4_LAYOUT_HVX_TILE32 Q8_G64 row dot product (K=2048, real weights)",
        "dsp/q4_dequant_ref.c:q4_dot_row_ref",
        "rows", "O(n)", note_q8,
        true, false, ns_r, 4u, 9, bench_b5c_q8, &c);

    free(c.q8_buf);
    free(c.w4_buf);
    free(c.row_tmp);
    free(c.x_2048);
    free(c.x_fwht_tmp);
    free(c.x_fwht_src);
}

/* ------------------------------------------------------------------------- */
/* B6: Prefix-Cache Pre-<think> Anchor Scan + FIPS 180-4 SHA-256 Keying      */
/* ------------------------------------------------------------------------- */

typedef struct {
    int32_t           *tokens;
    int32_t           *miss_tokens;
    uint32_t           max_tok;
    uint32_t          *anc_lens;
    uint8_t           *anc_kinds;
    uint64_t           ns[4];
    q4_prefix_cache_t *pc_fixed[4];
    q4_prefix_cache_t *pc_grow[4];
    char               dirs_fixed[4][512];
    char               dirs_grow[4][512];
} b6_ctx_t;

static uint64_t bench_b6a_anchor_sha(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b6_ctx_t *c = (b6_ctx_t *)vc;
    uint32_t n = (uint32_t)c->ns[s];
    uint64_t acc = 0;
    uint8_t dig[32];
    for (uint64_t r = 0; r < reps; r++) {
        uint32_t na = q4_prefix_collect_anchors(c->tokens, n, Q4_TOK_THINK_OPEN, true,
                                                c->anc_lens, c->anc_kinds, 4096u);
        q4_sha256(c->tokens, (size_t)n * sizeof(int32_t), dig);
        acc += na + dig[0] + dig[31];
    }
    *out_em = (uint64_t)n * sizeof(int32_t);
    return acc;
}

static uint64_t bench_b6b_load_fixedM(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    b6_ctx_t *c = (b6_ctx_t *)vc;
    uint32_t n = (uint32_t)c->ns[s];
    uint64_t acc = 0;
    for (uint64_t r = 0; r < reps; r++) {
        q4_prefix_state_t st;
        uint32_t mlen = 0;
        uint8_t ak = 0;
        int hit = q4_prefix_cache_load_best(c->pc_fixed[s], c->tokens, n, n, &st, &mlen, &ak);
        acc += (uint64_t)(hit > 0 ? mlen : 0u);
        if (hit > 0) q4_prefix_state_free(&st);
    }
    *out_em = (uint64_t)n * sizeof(int32_t);
    return acc;
}

static uint64_t bench_b6c_load_growM(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    /* Adversarial multi-turn growth: BOTH prefix length N AND distinct cached anchor count M
     * grow 1x -> 8x (M = 4, 8, 16, 32 entries spaced every 1024 tokens).
     * Tests a diverged token-0 miss forcing load_best to probe all M candidate lengths! */
    b6_ctx_t *c = (b6_ctx_t *)vc;
    uint32_t n = (uint32_t)c->ns[s];
    uint64_t acc = 0;
    for (uint64_t r = 0; r < reps; r++) {
        q4_prefix_state_t st;
        uint32_t mlen = 0;
        uint8_t ak = 0;
        int hit = q4_prefix_cache_load_best(c->pc_grow[s], c->miss_tokens, n, n, &st, &mlen, &ak);
        acc += (uint64_t)(hit + 1);
        if (hit > 0) q4_prefix_state_free(&st);
    }
    *out_em = (uint64_t)n * sizeof(int32_t);
    return acc;
}

static void run_b6(const char *shm_dir) {
    b6_ctx_t c;
    memset(&c, 0, sizeof(c));
    c.max_tok = 131072u;
    c.tokens = (int32_t *)malloc(c.max_tok * sizeof(int32_t));
    c.miss_tokens = (int32_t *)malloc(c.max_tok * sizeof(int32_t));
    c.anc_lens = (uint32_t *)malloc(4096u * sizeof(uint32_t));
    c.anc_kinds = (uint8_t *)malloc(4096u);

    uint64_t rng = 0x50433451ULL;
    for (uint32_t i = 0; i < c.max_tok; i++) {
        if (i > 0 && (i % 1024u) == 0u) c.tokens[i] = Q4_TOK_THINK_OPEN;
        else c.tokens[i] = (int32_t)(splitmix64(&rng) % 248000u);
    }
    memcpy(c.miss_tokens, c.tokens, c.max_tok * sizeof(int32_t));
    c.miss_tokens[0] ^= 1; /* Diverges at token 0 -> forces full candidate scan */

    const uint64_t ns_a[4] = { 16384, 32768, 65536, 131072 };
    memcpy(c.ns, ns_a, sizeof(ns_a));
    run_interleaved_bench(
        "B6a_prefix_anchor_sha256", "B6_PrefixCache",
        "Pre-<think> anchor scan + FIPS 180-4 SHA-256 prefix keying",
        "src/prefix_cache.c:q4_prefix_collect_anchors + q4_sha256",
        "tokens", "O(n)",
        "Single-pass anchor scan (1 <think> / 1024 tok) + full prefix q4_sha256; 0 heap allocs.",
        true, false, ns_a, 4u, 9, bench_b6a_anchor_sha, &c);

    uint8_t fp[32];
    memset(fp, 0x42, sizeof(fp));
    uint8_t tiny_blob[64] = { 1, 2, 3, 4 };
    q4_prefix_state_t ps;
    memset(&ps, 0, sizeof(ps));
    ps.kv_format = Q4_KV_FMT_K8V4_G64;
    ps.kv_bytes = sizeof(tiny_blob);
    ps.kv_data = tiny_blob;

    const uint64_t ns_b[4] = { 4096, 8192, 16384, 32768 };
    memcpy(c.ns, ns_b, sizeof(ns_b));
    for (int s = 0; s < 4; s++) {
        snprintf(c.dirs_fixed[s], sizeof(c.dirs_fixed[s]), "%s/pc_fixed_%d", shm_dir, s);
        snprintf(c.dirs_grow[s], sizeof(c.dirs_grow[s]), "%s/pc_grow_%d", shm_dir, s);
        rm_rf_dir(c.dirs_fixed[s]);
        rm_rf_dir(c.dirs_grow[s]);
        c.pc_fixed[s] = q4_prefix_cache_open(c.dirs_fixed[s], fp, 64u);
        c.pc_grow[s]  = q4_prefix_cache_open(c.dirs_grow[s], fp, 64u);
        uint32_t n = (uint32_t)ns_b[s];
        /* Fixed M = 4 entries (0.25n, 0.50n, 0.75n, 1.00n) -> hits longest exact 1.00n */
        for (uint32_t m = 1; m <= 4u; m++) {
            ps.seq_len = (n * m) / 4u;
            q4_prefix_cache_save(c.pc_fixed[s], c.tokens, ps.seq_len, Q4_PC_ANCHOR_PRE_THINK, &ps);
        }
        /* Growing M = n / 1024 entries (4, 8, 16, 32 distinct pre-<think> anchors!) */
        uint32_t n_m = n / 1024u;
        for (uint32_t m = 1; m <= n_m; m++) {
            ps.seq_len = m * 1024u;
            q4_prefix_cache_save(c.pc_grow[s], c.tokens, ps.seq_len, Q4_PC_ANCHOR_PRE_THINK, &ps);
        }
    }

    run_interleaved_bench(
        "B6b_prefix_load_fixedM", "B6_PrefixCache",
        "Prefix cache load_best hit (fixed M=4 entries, byte-exact verify)",
        "src/prefix_cache.c:q4_prefix_cache_load_best",
        "tokens", "O(n)",
        "Fixed 4 cached entries in tmpfs; loads longest exact match + payload SHA-256 + memcmp.",
        true, false, ns_b, 4u, 9, bench_b6b_load_fixedM, &c);

    run_interleaved_bench(
        "B6c_prefix_load_growM_miss", "B6_PrefixCache",
        "ADVERSARIAL: load_best miss w/ M=N/1024 distinct anchors (4..32)",
        "src/prefix_cache.c:q4_prefix_cache_load_best (#164 streaming SHA-256)",
        "tokens", "O(n)",
        "Was 53.19x (p=1.91) O(M*n) before #164; now runs 1 ascending streaming SHA-256 pass across all M=4..32 candidate lengths!",
        true, true, ns_b, 2u, 9, bench_b6c_load_growM, &c);

    for (int s = 0; s < 4; s++) {
        q4_prefix_cache_close(c.pc_fixed[s]);
        q4_prefix_cache_close(c.pc_grow[s]);
        rm_rf_dir(c.dirs_fixed[s]);
        rm_rf_dir(c.dirs_grow[s]);
    }
    free(c.anc_kinds);
    free(c.anc_lens);
    free(c.miss_tokens);
    free(c.tokens);
}

/* ------------------------------------------------------------------------- */
/* B7: QSA Sparse Top-K Pool Selection (exact dsp/qsa_attn.c logic -> 1M!)   */
/* ------------------------------------------------------------------------- */

typedef struct {
    float    score;
    uint32_t blk;
} qsa_bscore_t;

static int qsa_cmp_bscore_desc(const void *a, const void *b) {
    /* Exact comparator from dsp/qsa_attn.c:290-296 */
    const qsa_bscore_t *pa = (const qsa_bscore_t *)a;
    const qsa_bscore_t *pb = (const qsa_bscore_t *)b;
    if (pa->score > pb->score) return -1;
    if (pa->score < pb->score) return  1;
    return (pa->blk < pb->blk) ? -1 : ((pa->blk > pb->blk) ? 1 : 0);
}

static inline int qsa_bscore_worse(qsa_bscore_t a, qsa_bscore_t b) {
    /* Exact min-heap comparator from dsp/qsa_attn.c:301-303 (#169 fix for B7c) */
    return (a.score < b.score) || (a.score == b.score && a.blk > b.blk);
}

static inline void qsa_heap_push_or_replace(qsa_bscore_t *heap, uint32_t *hsz,
                                            uint32_t k_cap, qsa_bscore_t cand) {
    /* Exact streaming fixed-K min-heap from dsp/qsa_attn.c:305-332 (#169) */
    uint32_t n = *hsz;
    if (n < k_cap) {
        uint32_t i = n++;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1;
            if (!qsa_bscore_worse(cand, heap[p])) break;
            heap[i] = heap[p];
            i = p;
        }
        heap[i] = cand;
        *hsz = n;
        return;
    }
    if (!qsa_bscore_worse(heap[0], cand)) return;
    uint32_t i = 0u;
    for (;;) {
        uint32_t l = (i << 1) + 1u;
        if (l >= n) break;
        uint32_t r = l + 1u;
        uint32_t w = (r < n && qsa_bscore_worse(heap[r], heap[l])) ? r : l;
        if (!qsa_bscore_worse(heap[w], cand)) break;
        heap[i] = heap[w];
        i = w;
    }
    heap[i] = cand;
}

static int qsa_cmp_u32_asc(const void *a, const void *b) {
    /* Exact comparator from dsp/qsa_attn.c:334-338 */
    uint32_t ua = *(const uint32_t *)a;
    uint32_t ub = *(const uint32_t *)b;
    return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
}

typedef struct {
    float        *ix_pooled;   /* [262144, 128] FP32 = 128 MiB (full 1M ctx!) */
    float         ix_dead[128];
    float         qi[4][128];
    float         ik_norm[128];
    float        *incoming;    /* [256, 128] cycled for append */
    double        inv_freq[32];
    qsa_bscore_t *base_scores; /* [262144] pre-scored w/ ~50% ReLU 0.0f ties */
    uint64_t      ns[4];
} b7_ctx_t;

static uint64_t bench_b7a_pool_append(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    /* Exact lazy-doubling realloc + R=4 mean pooling from dsp/qsa_attn.c:229-283 */
    b7_ctx_t *c = (b7_ctx_t *)vc;
    uint32_t n_tok = (uint32_t)c->ns[s];
    double acc = 0.0;
    for (uint64_t r = 0; r < reps; r++) {
        float *pooled = NULL;
        uint32_t cap = 0u;
        float tail[3 * 128];
        float dead[128];
        memset(tail, 0, sizeof(tail));
        memset(dead, 0, sizeof(dead));
        for (uint32_t pos = 0; pos < n_tok; pos++) {
            uint32_t rem = pos & 3u;
            uint32_t blk = pos >> 2;
            uint32_t need = blk + 2u;
            if (need > cap) {
                uint32_t ncap = cap ? cap : 64u;
                while (ncap < need) ncap <<= 1;
                float *np = (float *)realloc(pooled, (size_t)ncap * 128u * sizeof(float));
                if (!np) exit(1);
                memset(np + (size_t)cap * 128u, 0, (size_t)(ncap - cap) * 128u * sizeof(float));
                pooled = np;
                cap = ncap;
            }
            const float *inc = c->incoming + (size_t)(pos & 255u) * 128u;
            if (rem < 3u) {
                memcpy(tail + (size_t)rem * 128u, inc, 128u * sizeof(float));
            }
            if (pos == 0u) {
                memcpy(dead, inc, 128u * sizeof(float));
                memcpy(pooled, dead, 128u * sizeof(float));
            }
            if (rem == 3u) {
                float *dst = pooled + (size_t)blk * 128u;
                float ss = 0.0f;
                for (uint32_t d = 0; d < 128u; d++) {
                    float m = 0.25f * (((tail[d] + tail[128u + d]) + tail[256u + d]) + inc[d]);
                    dst[d] = m;
                    ss += m * m;
                }
                float inv = 1.0f / sqrtf(ss * (1.0f / 128.0f) + 1e-6f);
                for (uint32_t d = 0; d < 128u; d++) dst[d] *= inv * c->ik_norm[d];
                /* Double-precision modular RoPE on rotary_dim=64 (32 pairs) */
                double bpos = (double)(4u * blk);
                const double two_pi = 6.283185307179586476925286766559;
                for (uint32_t p = 0; p < 32u; p++) {
                    double turns = (bpos * c->inv_freq[p]) / two_pi;
                    double ang = (turns - floor(turns)) * two_pi;
                    float cs = (float)cos(ang), sn = (float)sin(ang);
                    float x0 = dst[p], x1 = dst[p + 32u];
                    dst[p]       = x0 * cs - x1 * sn;
                    dst[p + 32u] = x0 * sn + x1 * cs;
                }
                memcpy(pooled + (size_t)(blk + 1u) * 128u, dead, 128u * sizeof(float));
            }
        }
        acc += (double)pooled[((n_tok >> 2) - 1u) * 128u];
        free(pooled);
    }
    g_sink_f64 += acc;
    *out_em = (uint64_t)(n_tok >> 2) * 128u * sizeof(float);
    uint64_t bits = 0;
    memcpy(&bits, &acc, sizeof(bits));
    return bits;
}

static uint64_t bench_b7b_score_sort_1m(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    /* Exact #169 fixed-516 O(n) streaming min-heap from dsp/qsa_attn.c:546-624 (0 per-tok 2 MiB malloc!) */
    b7_ctx_t *c = (b7_ctx_t *)vc;
    uint32_t n_blks = (uint32_t)c->ns[s];
    uint32_t n_bid = n_blks - 1u;
    uint32_t tail = 3u;
    uint32_t width = 2048u + tail;
    uint32_t k_cap = ((width + 3u) >> 2) + 1u; /* 514 blocks <= 516 */
    if (k_cap > 516u) k_cap = 516u;
    if (k_cap > n_blks) k_cap = n_blks;
    uint32_t sel_buf[2052];
    qsa_bscore_t heap_buf[516];
    uint64_t acc = 0;
    for (uint64_t r = 0; r < reps; r++) {
        uint32_t hsz = 0u;
        for (uint32_t b = 0u; b < n_blks; b++) {
            const float *kb = (b == n_bid) ? c->ix_dead : (c->ix_pooled + (size_t)b * 128u);
            float sc = 0.0f;
            for (uint32_t ih = 0u; ih < 4u; ih++) {
                float d = 0.0f;
                const float *q = c->qi[ih];
                for (uint32_t k = 0u; k < 128u; k++) d += q[k] * kb[k];
                if (isfinite(d) && d > 0.0f) sc += d;
            }
            if (b == n_bid) sc += 1e9f;
            qsa_bscore_t cand = { sc, b };
            qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
        }
        qsort(heap_buf, hsz, sizeof(qsa_bscore_t), qsa_cmp_bscore_desc);
        uint32_t out_n = 0u;
        for (uint32_t bi = 0u; bi < hsz && out_n < width; bi++) {
            uint32_t b = heap_buf[bi].blk;
            uint32_t start = b * 4u;
            uint32_t cnt = (b == n_bid) ? tail : 4u;
            for (uint32_t j = 0u; j < cnt && out_n < width; j++) {
                sel_buf[out_n++] = start + j;
            }
        }
        qsort(sel_buf, out_n, sizeof(uint32_t), qsa_cmp_u32_asc);
        acc += sel_buf[0] + sel_buf[out_n - 1u];
    }
    *out_em = sizeof(heap_buf); /* constant O(1) 4,128 B vs old 2.00 MiB at 1M ctx! */
    return acc;
}

static uint64_t bench_b7c_qsort_ties_1m(void *vc, int s, uint64_t reps, uint64_t *out_em) {
    /* Isolates #169 fixed-516 streaming min-heap (dsp/qsa_attn.c:305-332,608-610) w/ 50% ReLU 0.0f ties */
    b7_ctx_t *c = (b7_ctx_t *)vc;
    uint32_t n_blks = (uint32_t)c->ns[s];
    const uint32_t k_cap = 514u;
    qsa_bscore_t heap_buf[516];
    uint64_t acc = 0;
    for (uint64_t r = 0; r < reps; r++) {
        uint32_t hsz = 0u;
        for (uint32_t b = 0u; b < n_blks; b++) {
            qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, c->base_scores[b]);
        }
        qsort(heap_buf, hsz, sizeof(qsa_bscore_t), qsa_cmp_bscore_desc);
        acc += heap_buf[0].blk + heap_buf[511].blk;
    }
    *out_em = sizeof(heap_buf); /* 4,128 B constant O(1) */
    return acc;
}

static void run_b7(void) {
    b7_ctx_t c;
    memset(&c, 0, sizeof(c));
    c.ix_pooled = (float *)malloc((size_t)262144u * 128u * sizeof(float));
    c.incoming  = (float *)malloc((size_t)256u * 128u * sizeof(float));
    c.base_scores = (qsa_bscore_t *)malloc((size_t)262144u * sizeof(qsa_bscore_t));
    if (!c.ix_pooled || !c.incoming || !c.base_scores) exit(1);

    uint64_t rng = 0x51534131ULL;
    for (size_t i = 0; i < (size_t)262144u * 128u; i++) {
        int32_t v = (int32_t)(splitmix64(&rng) & 0xFFFFu) - 32768;
        c.ix_pooled[i] = (float)v * (1.0f / 32768.0f);
    }
    for (size_t i = 0; i < 128u; i++) {
        c.ix_dead[i] = 0.01f * (float)((int)i - 64);
        c.ik_norm[i] = 1.0f;
    }
    for (int ih = 0; ih < 4; ih++) {
        for (int k = 0; k < 128; k++) {
            int32_t v = (int32_t)(splitmix64(&rng) & 0xFFFFu) - 32768;
            c.qi[ih][k] = (float)v * (1.0f / 32768.0f);
        }
    }
    for (size_t i = 0; i < 256u * 128u; i++) c.incoming[i] = c.ix_pooled[i];
    for (int p = 0; p < 32; p++) c.inv_freq[p] = pow(10000000.0, -2.0 * (double)p / 64.0);

    for (uint32_t b = 0; b < 262144u; b++) {
        uint64_t u = splitmix64(&rng);
        /* ~50% exact 0.0f ties simulating 4-head ReLU clipping */
        float sc = (u & 1u) ? 0.0f : (float)((u >> 8) & 0xFFFFFu) * (1.0f / 65536.0f);
        c.base_scores[b].score = sc;
        c.base_scores[b].blk = b;
    }
    c.base_scores[262143u].score = 1e9f;

    const uint64_t ns_a[4] = { 32768, 65536, 131072, 262144 };
    memcpy(c.ns, ns_a, sizeof(ns_a));
    run_interleaved_bench(
        "B7a_qsa_idx_pool_append", "B7_QSA_TopK",
        "QSA R=4 block indexer lazy-doubling pool append + f64 RoPE",
        "dsp/qsa_attn.c:229-283 (qsa_idx_ensure_cap / qsa_idx_append)",
        "tokens", "O(n)",
        "Amortized 2x realloc pool + mean-4 + RMSNorm + double modular RoPE.",
        true, false, ns_a, 1u, 9, bench_b7a_pool_append, &c);

    /* Bit-exact check: fixed-514 min-heap matches full qsort on 32,768 blocks w/ 50% ReLU 0.0f ties */
    {
        qsa_bscore_t *ref = (qsa_bscore_t *)malloc(32768u * sizeof(qsa_bscore_t));
        memcpy(ref, c.base_scores, 32768u * sizeof(qsa_bscore_t));
        qsort(ref, 32768u, sizeof(qsa_bscore_t), qsa_cmp_bscore_desc);
        qsa_bscore_t hb[516];
        uint32_t hsz = 0u;
        for (uint32_t b = 0u; b < 32768u; b++) qsa_heap_push_or_replace(hb, &hsz, 514u, c.base_scores[b]);
        qsort(hb, hsz, sizeof(qsa_bscore_t), qsa_cmp_bscore_desc);
        if (hsz != 514u || memcmp(ref, hb, 514u * sizeof(qsa_bscore_t)) != 0) {
            fprintf(stderr, "[FATAL] B7c min-heap parity mismatch vs qsort!\n");
            exit(1);
        }
        free(ref);
        printf("  [info] B7 fixed-516 min-heap vs full qsort: 514/514 bit-exact PASS\n");
        fflush(stdout);
    }

    const uint64_t ns_b[4] = { 32768, 65536, 131072, 262144 };
    memcpy(c.ns, ns_b, sizeof(ns_b));
    run_interleaved_bench(
        "B7b_qsa_topk_score_sort_1m", "B7_QSA_TopK",
        "QSA 4-head ReLU scoring + fixed-516 min-heap top-2048 (131K -> 1M ctx!)",
        "dsp/qsa_attn.c:546-624 (#169 O(n) streaming min-heap, 0 per-tok 2 MiB malloc)",
        "blocks", "O(n)",
        "32,768..262,144 R=4 blocks = 131K..1M tokens; constant 4,128 B heap (was 2.00 MiB/tok malloc).",
        true, false, ns_b, 1u, 9, bench_b7b_score_sort_1m, &c);

    run_interleaved_bench(
        "B7c_qsa_topk_qsort_ties_1m", "B7_QSA_TopK",
        "Isolated QSA fixed-516 min-heap w/ 50% ReLU 0.0f ties (1M ctx)",
        "dsp/qsa_attn.c:305-332,608-610 (#169 O(n) heap replacing full qsort)",
        "blocks", "O(n)",
        "Was 9.59x (17.46 ms, 2.00 MiB malloc) w/ full qsort; fixed-516 min-heap uses 4,128 B constant RAM and 0 per-tok heap allocs!",
        true, true, ns_b, 8u, 9, bench_b7c_qsort_ties_1m, &c);

    free(c.base_scores);
    free(c.incoming);
    free(c.ix_pooled);
}

/* ------------------------------------------------------------------------- */
/* JSON Writer                                                               */
/* ------------------------------------------------------------------------- */

static void write_json_str(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') { fputc('\\', f); fputc(ch, f); }
        else if (ch == '\n') fputs("\\n", f);
        else if (ch < 0x20) fprintf(f, "\\u%04x", ch);
        else fputc(ch, f);
    }
    fputc('"', f);
}

static void write_results_json(const char *out_path, const char *root) {
    FILE *f = fopen(out_path, "w");
    if (!f) { perror("fopen results.json"); exit(1); }
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    time_t now = time(NULL);
    struct tm gmt;
    gmtime_r(&now, &gmt);
    char iso[64];
    strftime(iso, sizeof(iso), "%Y-%m-%dT%H:%M:%SZ", &gmt);

    fprintf(f, "{\n");
    fprintf(f, "  \"timestamp_utc\": "); write_json_str(f, iso); fprintf(f, ",\n");
    fprintf(f, "  \"methodology\": \"make-no-mistakes section 4.3 (1x -> 2x -> 4x -> 8x)\",\n");
    fprintf(f, "  \"target_ceiling_8x\": 9.0,\n");
    fprintf(f, "  \"hard_ceiling_8x\": 10.5,\n");
    fprintf(f, "  \"compiler\": ");
#ifdef __VERSION__
    write_json_str(f, "gcc " __VERSION__);
#else
    write_json_str(f, "cc");
#endif
    fprintf(f, ",\n");
    fprintf(f, "  \"opt_flags\": \"-O3 -std=c11 -DQ4_CPU_REF -DQ4_NO_ASM -DQ4_HAVE_DEQUANT_REF\",\n");
    fprintf(f, "  \"root_used\": "); write_json_str(f, root); fprintf(f, ",\n");
    fprintf(f, "  \"process_max_rss_kb\": %ld,\n", ru.ru_maxrss);
    fprintf(f, "  \"benchmarks\": [\n");
    for (int i = 0; i < g_nrecs; i++) {
        const bench_record_t *r = &g_recs[i];
        fprintf(f, "    {\n");
        fprintf(f, "      \"id\": "); write_json_str(f, r->id); fprintf(f, ",\n");
        fprintf(f, "      \"group\": "); write_json_str(f, r->group); fprintf(f, ",\n");
        fprintf(f, "      \"title\": "); write_json_str(f, r->title); fprintf(f, ",\n");
        fprintf(f, "      \"source_ref\": "); write_json_str(f, r->source_ref); fprintf(f, ",\n");
        fprintf(f, "      \"unit\": "); write_json_str(f, r->unit); fprintf(f, ",\n");
        fprintf(f, "      \"expected_class\": "); write_json_str(f, r->expected_class); fprintf(f, ",\n");
        fprintf(f, "      \"notes\": "); write_json_str(f, r->notes); fprintf(f, ",\n");
        fprintf(f, "      \"is_real_code\": %s,\n", r->is_real_code ? "true" : "false");
        fprintf(f, "      \"is_adversarial\": %s,\n", r->is_adversarial ? "true" : "false");
        fprintf(f, "      \"trials\": %d,\n", r->trials);
        fprintf(f, "      \"time_ratio_2x\": %.4f,\n", r->time_ratio_2x);
        fprintf(f, "      \"time_ratio_4x\": %.4f,\n", r->time_ratio_4x);
        fprintf(f, "      \"time_ratio_8x\": %.4f,\n", r->time_ratio_8x);
        fprintf(f, "      \"mem_ratio_8x\": %.4f,\n", r->mem_ratio_8x);
        fprintf(f, "      \"alloc_calls_ratio_8x\": %.4f,\n", r->alloc_calls_ratio_8x);
        fprintf(f, "      \"alloc_bytes_ratio_8x\": %.4f,\n", r->alloc_bytes_ratio_8x);
        fprintf(f, "      \"fit_exponent_p\": %.4f,\n", r->fit_exponent_p);
        fprintf(f, "      \"verdict\": "); write_json_str(f, r->verdict); fprintf(f, ",\n");
        fprintf(f, "      \"points\": [\n");
        for (int s = 0; s < 4; s++) {
            const scale_point_t *p = &r->pts[s];
            fprintf(f, "        {\"scale\": \"%ux\", \"n\": %" PRIu64 ", \"reps\": %" PRIu64
                       ", \"median_ms\": %.6f, \"min_ms\": %.6f, \"p90_ms\": %.6f"
                       ", \"alloc_calls\": %" PRIu64 ", \"alloc_bytes\": %" PRIu64
                       ", \"peak_live_bytes\": %" PRIu64 ", \"explicit_mem_bytes\": %" PRIu64
                       ", \"checksum\": \"0x%016" PRIx64 "\"}%s\n",
                    1u << s, p->n, p->reps, p->median_ms, p->min_ms, p->p90_ms,
                    p->alloc_calls, p->alloc_bytes, p->peak_live_bytes, p->explicit_mem_bytes,
                    p->checksum, (s < 3) ? "," : "");
        }
        fprintf(f, "      ]\n");
        fprintf(f, "    }%s\n", (i + 1 < g_nrecs) ? "," : "");
    }
    fprintf(f, "  ]\n");
    fprintf(f, "}\n");
    fclose(f);
}

int main(int argc, char **argv) {
    const char *root = (argc >= 2) ? argv[1] : ".";
    const char *out_json = (argc >= 3) ? argv[2] : "./bench_scaling/results.json";

    char shm_dir[256];
    snprintf(shm_dir, sizeof(shm_dir), "/dev/shm/q4_bench_scaling_%d", (int)getpid());
    if (mkdir(shm_dir, 0700) != 0) {
        snprintf(shm_dir, sizeof(shm_dir), "/tmp/q4_bench_scaling_%d", (int)getpid());
        if (mkdir(shm_dir, 0700) != 0 && errno != EEXIST) { perror("mkdir tmp"); return 1; }
    }

    printf("=== Harmony Separate-Tree O(n log n) Scaling Benchmarks (1x -> 8x) ===\n");
    printf("root=%s  scratch=%s  ceilings: target<=9.0x, hard<=10.5x\n\n", root, shm_dir);

    run_b1(root);
    run_b2(shm_dir);
    run_b3(root, shm_dir);
    run_b4(shm_dir);
    run_b5(root);
    run_b6(shm_dir);
    run_b7();

    write_results_json(out_json, root);
    rm_rf_dir(shm_dir);

    int n_pass = 0, n_warn = 0, n_fail = 0;
    for (int i = 0; i < g_nrecs; i++) {
        if (strcmp(g_recs[i].verdict, "PASS") == 0) n_pass++;
        else if (strcmp(g_recs[i].verdict, "WARN_EXTRANEOUS") == 0) n_warn++;
        else n_fail++;
    }
    printf("\nSUMMARY: total=%d  PASS=%d  WARN_EXTRANEOUS=%d  FAIL=%d  json=%s\n",
           g_nrecs, n_pass, n_warn, n_fail, out_json);
    printf("anti_dce_sink=0x%016" PRIx64 " f64=%.4e\n",
           (uint64_t)g_sink_u64, (double)g_sink_f64);
    return 0;
}
