/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_overlap_stream.h — Clean-Room Overlapped Double-Buffered linear_2slot
 *                           O_DIRECT DiT Block Streamer (0/N Resident, <= 220 MiB HWM)
 *
 * Track 4.2-8G: Dedicated POSIX prefetch thread overlapping UFS O_DIRECT read of
 * DiT block L+1 with Hexagon v81 HMX (or host CPU-ref) compute of block L over a
 * strict 2-slot ping-pong buffer with zero resident block caching (0/N resident).
 * Guarantees 0-ULP bit-exact output parity vs synchronous sequential streaming
 * and hard-enforces an 8 GB phone high-water mark cap (default 220 MiB).
 */

#ifndef Q4_IMG_OVERLAP_STREAM_H
#define Q4_IMG_OVERLAP_STREAM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_img_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Strict 2-slot ping-pong constants (0/N resident, 4096 B O_DIRECT alignment) */
#define Q4_IMG_OVL_NUM_SLOTS             2u
#define Q4_IMG_OVL_ALIGN_BYTES           4096u
#define Q4_IMG_OVL_DEFAULT_CHUNK_BYTES   (4u * 1024u * 1024u)
#define Q4_IMG_OVL_DEFAULT_HWM_CAP_BYTES (220ULL * 1024ULL * 1024ULL)

typedef struct q4_img_overlap_stream q4_img_overlap_stream_t;

/* Contiguous block byte-range descriptor inside a .q4img container */
typedef struct q4_img_overlap_block_desc {
    uint32_t block_id;
    uint64_t file_offset;
    size_t   byte_size;
    uint32_t user_tag;
} q4_img_overlap_block_desc_t;

/* Acquired read-only view of one loaded ping-pong slot */
typedef struct q4_img_overlap_slot_view {
    const uint8_t *payload_ptr;    /* Exact payload start (host_ptr + head_pad) */
    uint64_t       payload_dsp_va; /* Exact cDSP VA (dsp_va + head_pad, or 0 in CPU mode) */
    int32_t        dmabuf_fd;      /* DMA-BUF fd (-1 in CPU fallback) */
    size_t         valid_bytes;    /* Exact block payload byte count */
    size_t         slot_cap_bytes; /* Allocated 4096B-aligned slot capacity */
    uint64_t       file_offset;    /* Original requested file offset */
    uint32_t       block_id;       /* Block descriptor ID */
    uint32_t       user_tag;       /* Caller opaque tag */
    uint32_t       slot_idx;       /* 0 or 1 */
    bool           is_va40;        /* True when mapped via 40-bit dma40 */
    bool           used_odirect;   /* True when satisfied via O_DIRECT path */
} q4_img_overlap_slot_view_t;

/* Optional custom reader callback (used for deterministic testing or virtual stores).
 * Reads `payload_bytes` starting at `file_offset` into `dst_buf + head_pad`. */
typedef int (*q4_img_overlap_read_fn)(uint64_t file_offset,
                                      uint8_t *dst_buf,
                                      size_t dst_cap,
                                      size_t head_pad,
                                      size_t payload_bytes,
                                      bool *out_used_odirect,
                                      void *user);

/* Per-block compute callback executed while block (seq_idx + 1) prefetches */
typedef int (*q4_img_overlap_compute_fn)(uint32_t seq_idx,
                                         const q4_img_overlap_slot_view_t *slot,
                                         void *user);

typedef struct q4_img_overlap_cfg {
    q4_img_fastrpc_t      *rpc;                  /* Optional FastRPC handle (NULL = CPU/host) */
    size_t                 max_block_bytes;      /* Largest block span in bytes (required > 0) */
    size_t                 chunk_bytes;          /* O_DIRECT pread chunk size (0 => 4 MiB) */
    uint64_t               hwm_cap_bytes;        /* Hard 2-slot HWM cap (0 => 220 MiB) */
    bool                   prefer_va40;          /* Prefer 40-bit dma40 on Hexagon v81 */
    bool                   strict_zero_resident; /* Enforce strict 2-slot 0/N residency */
    q4_img_overlap_read_fn custom_read_fn;       /* Optional reader override (NULL = POSIX) */
    void                  *custom_read_user;
} q4_img_overlap_cfg_t;

typedef struct q4_img_overlap_stats {
    uint64_t blocks_streamed;
    uint64_t total_bytes_read;
    uint64_t odirect_bytes_read;
    uint64_t fallback_bytes_read;
    uint64_t odirect_reads;
    uint64_t bounce_reads;
    uint64_t active_staging_bytes;
    uint64_t peak_staging_bytes;
    uint64_t hwm_cap_bytes;
    uint64_t io_bg_ns;            /* Total background prefetch thread I/O time */
    uint64_t io_wait_ns;          /* Exposed main-thread stall waiting for prefetch */
    uint64_t compute_ns;          /* Total compute callback time */
    uint64_t wall_ns;             /* Last run_schedule end-to-end wall time */
    uint64_t overlap_hidden_ns;   /* I/O time hidden behind compute */
    double   overlap_efficiency_pct;
    bool     hwm_within_cap;
    bool     dma40_active;
    bool     odirect_active;
    bool     strict_zero_resident;
} q4_img_overlap_stats_t;

/* Rule-2 analytical roofline & HWM cost model for linear_2slot streaming */
typedef struct q4_img_overlap_cost_model {
    uint64_t linear_2slot_hwm_bytes;
    double   sequential_wall_ms;
    double   overlapped_wall_ms;
    double   wall_speedup_x;
    double   io_hidden_pct;
    bool     fits_8gb_hwm_cap;
} q4_img_overlap_cost_model_t;

void q4_img_overlap_cfg_default(q4_img_overlap_cfg_t *cfg);

/* Allocate strict 2-slot ping-pong buffers (enforcing 2 * slot_cap <= hwm_cap_bytes)
 * and spawn the dedicated POSIX prefetch thread. */
int  q4_img_overlap_stream_create(const q4_img_overlap_cfg_t *cfg,
                                  q4_img_overlap_stream_t **out_st);

/* Join prefetch thread cleanly and release both slots (0 leaks on any exit path). */
void q4_img_overlap_stream_destroy(q4_img_overlap_stream_t *st);

/* Enqueue asynchronous O_DIRECT prefetch of `blk` into `slot_idx` (0 or 1).
 * Fails closed with Q4_IMG_ERR_ARG if slot is currently IN_USE or blk exceeds cap. */
int  q4_img_overlap_stream_prefetch(q4_img_overlap_stream_t *st,
                                    const q4_img_file_t *file,
                                    const q4_img_overlap_block_desc_t *blk,
                                    uint32_t slot_idx);

/* Wait for `slot_idx` prefetch to finish and transition it to IN_USE. */
int  q4_img_overlap_stream_acquire(q4_img_overlap_stream_t *st,
                                   uint32_t slot_idx,
                                   q4_img_overlap_slot_view_t *out_view);

/* Release `slot_idx` from IN_USE back to FREE so the next prefetch may overwrite it. */
int  q4_img_overlap_stream_release(q4_img_overlap_stream_t *st, uint32_t slot_idx);

/* Cooperative cancellation: aborts pending prefetches and wakes any waiter cleanly. */
void q4_img_overlap_stream_cancel(q4_img_overlap_stream_t *st);
void q4_img_overlap_stream_reset_cancel(q4_img_overlap_stream_t *st);

/* Execute a full N-block overlapped double-buffered pipeline:
 *   Prefetch(block 0 -> slot 0);
 *   for i in 0..N-1:
 *     Acquire(slot i&1);
 *     if i+1 < N: Prefetch(block i+1 -> slot (i+1)&1); // overlaps behind compute!
 *     compute_fn(i, &view, compute_user);
 *     Release(slot i&1);
 * Safely drains any in-flight prefetch before returning on error or cancellation. */
int  q4_img_overlap_stream_run_schedule(q4_img_overlap_stream_t *st,
                                        const q4_img_file_t *file,
                                        const q4_img_overlap_block_desc_t *blocks,
                                        uint32_t n_blocks,
                                        q4_img_overlap_compute_fn compute_fn,
                                        void *compute_user);

void q4_img_overlap_stream_get_stats(const q4_img_overlap_stream_t *st,
                                     q4_img_overlap_stats_t *out_stats);

int  q4_img_overlap_estimate_model(uint32_t n_blocks,
                                   size_t max_block_bytes,
                                   uint64_t total_dit_bytes,
                                   uint32_t n_steps,
                                   double ufs_read_gbps,
                                   double step_compute_ms,
                                   uint64_t hwm_cap_bytes,
                                   q4_img_overlap_cost_model_t *out_model);

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_OVERLAP_STREAM_H */
