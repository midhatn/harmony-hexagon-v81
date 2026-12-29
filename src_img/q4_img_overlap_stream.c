/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_overlap_stream.c — Clean-Room Overlapped Double-Buffered linear_2slot
 *                           O_DIRECT DiT Block Streamer (0/N Resident, <= 220 MiB HWM)
 */

#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "q4_img_overlap_stream.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

_Static_assert(sizeof(off_t) >= 8, "q4_img_overlap_stream requires 64-bit off_t for >2 GiB .q4img files");

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

typedef enum ovl_slot_state_e {
    OVL_SLOT_FREE    = 0,
    OVL_SLOT_QUEUED  = 1,
    OVL_SLOT_LOADING = 2,
    OVL_SLOT_READY   = 3,
    OVL_SLOT_IN_USE  = 4,
    OVL_SLOT_ERROR   = 5
} ovl_slot_state_t;

typedef struct ovl_slot {
    uint8_t                    *raw_ptr;
    uint64_t                    raw_dsp_va;
    int32_t                     dmabuf_fd;
    size_t                      cap_bytes;
    bool                        is_va40;
    bool                        from_rpc;
    ovl_slot_state_t            state;

    /* Queued / loading job parameters */
    const q4_img_file_t        *job_file;
    q4_img_overlap_block_desc_t job_blk;
    size_t                      job_head_pad;

    /* Completed payload metadata */
    size_t                      valid_bytes;
    size_t                      head_pad;
    uint64_t                    file_offset;
    uint32_t                    block_id;
    uint32_t                    user_tag;
    bool                        used_odirect;
    int                         last_rc;
} ovl_slot_t;

struct q4_img_overlap_stream {
    q4_img_fastrpc_t      *rpc;
    size_t                 max_block_bytes;
    size_t                 slot_cap_bytes;
    size_t                 chunk_bytes;
    uint64_t               hwm_cap_bytes;
    bool                   prefer_va40;
    bool                   strict_zero_resident;
    q4_img_overlap_read_fn custom_read_fn;
    void                  *custom_read_user;

    ovl_slot_t             slots[Q4_IMG_OVL_NUM_SLOTS];

    /* Optional VM_PFNMAP EFAULT bounce buffer (allocated lazily by worker only if needed) */
    uint8_t               *bounce_buf;
    size_t                 bounce_cap;

    pthread_mutex_t        mu;
    pthread_cond_t         job_cv;
    pthread_cond_t         done_cv;
    pthread_t              worker_th;
    bool                   sync_inited;
    bool                   worker_running;
    bool                   stop_req;
    bool                   cancel_req;
    uint32_t               next_pick_slot;

    /* Telemetry guarded by mu */
    uint64_t               blocks_streamed;
    uint64_t               total_bytes_read;
    uint64_t               odirect_bytes_read;
    uint64_t               fallback_bytes_read;
    uint64_t               odirect_reads;
    uint64_t               bounce_reads;
    uint64_t               active_staging_bytes;
    uint64_t               peak_staging_bytes;
    uint64_t               io_bg_ns;
    uint64_t               io_wait_ns;
    uint64_t               compute_ns;
    uint64_t               wall_ns;
    bool                   dma40_active;
    bool                   odirect_active;
};

static bool ovl_align_up_checked(size_t v, size_t align, size_t *out) {
    if (align == 0u || (align & (align - 1u)) != 0u) return false;
    if (v > SIZE_MAX - (align - 1u)) return false;
    *out = (v + (align - 1u)) & ~(align - 1u);
    return true;
}

void q4_img_overlap_cfg_default(q4_img_overlap_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->chunk_bytes          = Q4_IMG_OVL_DEFAULT_CHUNK_BYTES;
    cfg->hwm_cap_bytes        = Q4_IMG_OVL_DEFAULT_HWM_CAP_BYTES;
    cfg->prefer_va40          = true;
    cfg->strict_zero_resident = true;
}

static void ovl_slot_free(q4_img_overlap_stream_t *st, ovl_slot_t *sl) {
    if (!sl || !sl->raw_ptr) return;
    if (st->active_staging_bytes >= (uint64_t)sl->cap_bytes) {
        st->active_staging_bytes -= (uint64_t)sl->cap_bytes;
    } else {
        st->active_staging_bytes = 0ULL;
    }
    if (sl->from_rpc && st->rpc) {
        q4_img_fastrpc_free_buf(st->rpc, sl->raw_ptr, sl->dmabuf_fd, sl->cap_bytes, sl->is_va40);
    } else {
        free(sl->raw_ptr);
    }
    sl->raw_ptr     = NULL;
    sl->raw_dsp_va  = 0ULL;
    sl->dmabuf_fd   = -1;
    sl->cap_bytes   = 0u;
    sl->is_va40     = false;
    sl->from_rpc    = false;
    sl->state       = OVL_SLOT_FREE;
}

static int ovl_slot_alloc(q4_img_overlap_stream_t *st, ovl_slot_t *sl, size_t cap_bytes) {
    memset(sl, 0, sizeof(*sl));
    sl->dmabuf_fd = -1;
    sl->state     = OVL_SLOT_FREE;

    if (st->rpc) {
        void    *hp   = NULL;
        int32_t  fd   = -1;
        uint64_t dva  = 0ULL;
        bool     va40 = false;
        int rc = q4_img_fastrpc_alloc_buf(st->rpc, cap_bytes, st->prefer_va40,
                                          &hp, &fd, &dva, &va40);
        if (rc == Q4_IMG_OK && hp) {
            sl->raw_ptr    = (uint8_t *)hp;
            sl->raw_dsp_va = dva;
            sl->dmabuf_fd  = fd;
            sl->cap_bytes  = cap_bytes;
            sl->is_va40    = va40;
            sl->from_rpc   = true;
            if (va40) st->dma40_active = true;
            st->active_staging_bytes += (uint64_t)cap_bytes;
            if (st->active_staging_bytes > st->peak_staging_bytes) {
                st->peak_staging_bytes = st->active_staging_bytes;
            }
            return Q4_IMG_OK;
        }
    }

    void *hp = NULL;
    if (posix_memalign(&hp, Q4_IMG_OVL_ALIGN_BYTES, cap_bytes) != 0 || !hp) {
        return Q4_IMG_ERR_OOM;
    }
    sl->raw_ptr    = (uint8_t *)hp;
    sl->raw_dsp_va = 0ULL;
    sl->dmabuf_fd  = -1;
    sl->cap_bytes  = cap_bytes;
    sl->is_va40    = false;
    sl->from_rpc   = false;
    st->active_staging_bytes += (uint64_t)cap_bytes;
    if (st->active_staging_bytes > st->peak_staging_bytes) {
        st->peak_staging_bytes = st->active_staging_bytes;
    }
    return Q4_IMG_OK;
}

typedef struct ovl_read_result {
    int      rc;
    uint64_t odirect_bytes;
    uint64_t fallback_bytes;
    uint64_t odirect_ops;
    uint64_t bounce_ops;
    bool     used_odirect;
} ovl_read_result_t;

static void ovl_read_posix_chunked(const q4_img_file_t *file,
                                   uint64_t file_offset,
                                   uint8_t *raw_dst,
                                   size_t raw_cap,
                                   size_t head_pad,
                                   size_t byte_size,
                                   size_t chunk_bytes,
                                   uint8_t **io_bounce_buf,
                                   size_t *io_bounce_cap,
                                   uint64_t max_bounce_budget,
                                   ovl_read_result_t *out) {
    memset(out, 0, sizeof(*out));
    if (!file || !raw_dst || byte_size == 0u || head_pad > raw_cap ||
        byte_size > raw_cap - head_pad) {
        out->rc = Q4_IMG_ERR_ARG;
        return;
    }
    if (file_offset > file->file_size || (uint64_t)byte_size > (file->file_size - file_offset)) {
        out->rc = Q4_IMG_ERR_FORMAT;
        return;
    }
    if (chunk_bytes < Q4_IMG_OVL_ALIGN_BYTES) {
        chunk_bytes = Q4_IMG_OVL_DEFAULT_CHUNK_BYTES;
    }

    const uint64_t aligned_off = file_offset - (uint64_t)head_pad;
    const size_t   span_bytes  = head_pad + byte_size;
    if (aligned_off > (uint64_t)INT64_MAX ||
        (uint64_t)span_bytes > (uint64_t)INT64_MAX - aligned_off) {
        out->rc = Q4_IMG_ERR_FORMAT;
        return;
    }
    size_t         od_len      = 0u;
    if ((aligned_off & 4095ULL) == 0ULL && (((uintptr_t)raw_dst & 4095u) == 0u) &&
        file->odirect_ok && file->odirect_fd >= 0) {
        /* Read full 4096-byte aligned interior via O_DIRECT without passing EOF. */
        const uint64_t avail_file = file->file_size - aligned_off;
        size_t want_al = 0u;
        if (ovl_align_up_checked(span_bytes, Q4_IMG_OVL_ALIGN_BYTES, &want_al) &&
            want_al <= raw_cap && (uint64_t)want_al <= avail_file &&
            (uint64_t)want_al <= (uint64_t)INT64_MAX - aligned_off) {
            od_len = want_al;
        } else {
            od_len = span_bytes & ~((size_t)4095u);
        }
    }

    size_t done = 0u;
    bool   od_ok = (od_len > 0u);
    if (od_ok) {
        bool need_bounce = false;
        while (done < od_len) {
            size_t step = od_len - done;
            if (step > chunk_bytes) step = chunk_bytes;
            step &= ~((size_t)4095u);
            if (step == 0u) break;
            if ((uint64_t)done > (uint64_t)INT64_MAX - aligned_off ||
                (uint64_t)step > (uint64_t)INT64_MAX - (aligned_off + (uint64_t)done)) {
                od_ok = false;
                break;
            }
            const off_t pread_off = (off_t)(aligned_off + (uint64_t)done);
            ssize_t r = pread(file->odirect_fd, raw_dst + done, step, pread_off);
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EFAULT) { need_bounce = true; break; }
                od_ok = false;
                break;
            }
            if (r == 0) {
                od_ok = false;
                break;
            }
            done += (size_t)r;
            out->odirect_bytes += (uint64_t)r;
            out->odirect_ops   += 1ULL;
            if ((done & 4095u) != 0u) {
                od_ok = false;
                break;
            }
        }

        /* Android 16 VM_PFNMAP EFAULT bounce fallback bounded inside HWM headroom */
        if (need_bounce && done < od_len && (done & 4095u) == 0u &&
            io_bounce_buf && io_bounce_cap) {
            size_t bcap = 2u * 1024u * 1024u;
            if (max_bounce_budget > 0ULL && (uint64_t)bcap > max_bounce_budget) {
                bcap = (size_t)(max_bounce_budget & ~4095ULL);
            }
            if (bcap >= Q4_IMG_OVL_ALIGN_BYTES) {
                if (!*io_bounce_buf || *io_bounce_cap < bcap) {
                    void *bm = NULL;
                    if (posix_memalign(&bm, Q4_IMG_OVL_ALIGN_BYTES, bcap) == 0 && bm) {
                        free(*io_bounce_buf);
                        *io_bounce_buf = (uint8_t *)bm;
                        *io_bounce_cap = bcap;
                    }
                }
                if (*io_bounce_buf && *io_bounce_cap >= Q4_IMG_OVL_ALIGN_BYTES) {
                    uint8_t *bounce = *io_bounce_buf;
                    const size_t use_bcap = *io_bounce_cap;
                    while (done < od_len) {
                        size_t step = od_len - done;
                        if (step > use_bcap) step = use_bcap;
                        step &= ~((size_t)4095u);
                        if (step == 0u) break;
                        if ((uint64_t)done > (uint64_t)INT64_MAX - aligned_off ||
                            (uint64_t)step > (uint64_t)INT64_MAX - (aligned_off + (uint64_t)done)) {
                            od_ok = false;
                            break;
                        }
                        const off_t pread_off = (off_t)(aligned_off + (uint64_t)done);
                        ssize_t r = pread(file->odirect_fd, bounce, step, pread_off);
                        if (r < 0) {
                            if (errno == EINTR) continue;
                            od_ok = false;
                            break;
                        }
                        if (r == 0) {
                            od_ok = false;
                            break;
                        }
                        memcpy(raw_dst + done, bounce, (size_t)r);
                        done += (size_t)r;
                        out->odirect_bytes += (uint64_t)r;
                        out->odirect_ops   += 1ULL;
                        out->bounce_ops    += 1ULL;
                        if ((done & 4095u) != 0u) {
                            od_ok = false;
                            break;
                        }
                    }
                } else {
                    od_ok = false;
                }
            } else {
                od_ok = false;
            }
        }
    }

    if (od_ok && out->odirect_bytes > 0ULL) {
        out->used_odirect = true;
    }

    /* Buffered pread fallback or unaligned tail (< 4096 B) */
    while (done < span_bytes) {
        size_t step = span_bytes - done;
        if (step > chunk_bytes) step = chunk_bytes;
        if ((uint64_t)done > (uint64_t)INT64_MAX - aligned_off ||
            (uint64_t)step > (uint64_t)INT64_MAX - (aligned_off + (uint64_t)done)) {
            out->rc = Q4_IMG_ERR_FORMAT;
            return;
        }
        const off_t pread_off = (off_t)(aligned_off + (uint64_t)done);
        ssize_t r = pread(file->fd, raw_dst + done, step, pread_off);
        if (r < 0) {
            if (errno == EINTR) continue;
            out->rc = Q4_IMG_ERR_IO;
            return;
        }
        if (r == 0) {
            out->rc = Q4_IMG_ERR_IO;
            return;
        }
        done += (size_t)r;
        out->fallback_bytes += (uint64_t)r;
    }

    out->rc = Q4_IMG_OK;
}

static void *ovl_worker_thread(void *arg) {
    q4_img_overlap_stream_t *st = (q4_img_overlap_stream_t *)arg;
    for (;;) {
        pthread_mutex_lock(&st->mu);
        int pick = -1;
        while (!st->stop_req) {
            for (uint32_t k = 0u; k < Q4_IMG_OVL_NUM_SLOTS; k++) {
                const uint32_t s = (st->next_pick_slot + k) & 1u;
                if (st->slots[s].state == OVL_SLOT_QUEUED) {
                    pick = (int)s;
                    st->next_pick_slot = s ^ 1u;
                    break;
                }
            }
            if (pick >= 0) break;
            pthread_cond_wait(&st->job_cv, &st->mu);
        }
        if (st->stop_req && pick < 0) {
            pthread_mutex_unlock(&st->mu);
            break;
        }

        ovl_slot_t *sl = &st->slots[pick];
        if (st->cancel_req) {
            sl->last_rc     = Q4_IMG_ERR_CANCELLED;
            sl->valid_bytes = 0u;
            sl->state       = OVL_SLOT_ERROR;
            pthread_cond_broadcast(&st->done_cv);
            pthread_mutex_unlock(&st->mu);
            continue;
        }

        /* Snapshot immutable job params and transition to LOADING before unlocking */
        sl->state = OVL_SLOT_LOADING;
        const q4_img_file_t        *file     = sl->job_file;
        const q4_img_overlap_block_desc_t blk = sl->job_blk;
        const size_t                head_pad = sl->job_head_pad;
        uint8_t                    *dst      = sl->raw_ptr;
        const size_t                dst_cap  = sl->cap_bytes;
        const int32_t               dfd      = sl->dmabuf_fd;
        const size_t                chunk    = st->chunk_bytes;
        const q4_img_overlap_read_fn rfn     = st->custom_read_fn;
        void                       *ruser    = st->custom_read_user;
        const uint64_t              rem_hwm  = (st->hwm_cap_bytes > st->active_staging_bytes)
                                             ? (st->hwm_cap_bytes - st->active_staging_bytes)
                                             : 0ULL;
        pthread_mutex_unlock(&st->mu);

        const uint64_t t0 = q4_img_now_ns();
        ovl_read_result_t rres;
        memset(&rres, 0, sizeof(rres));
        if (rfn) {
            bool used_od = false;
            rres.rc = rfn(blk.file_offset, dst, dst_cap, head_pad, blk.byte_size, &used_od, ruser);
            if (rres.rc == Q4_IMG_OK) {
                rres.used_odirect = used_od;
                if (used_od) {
                    rres.odirect_bytes = (uint64_t)blk.byte_size;
                    rres.odirect_ops   = 1ULL;
                } else {
                    rres.fallback_bytes = (uint64_t)blk.byte_size;
                }
            }
        } else {
            ovl_read_posix_chunked(file, blk.file_offset, dst, dst_cap, head_pad,
                                   blk.byte_size, chunk, &st->bounce_buf, &st->bounce_cap,
                                   rem_hwm, &rres);
        }
        if (rres.rc == Q4_IMG_OK && dfd >= 0) {
            q4_img_fastrpc_sync_dmabuf_write(dfd);
        }
        const uint64_t elapsed_ns = q4_img_now_ns() - t0;

        pthread_mutex_lock(&st->mu);
        sl->last_rc = rres.rc;
        st->io_bg_ns += elapsed_ns;
        const uint64_t live_with_bounce = st->active_staging_bytes + (uint64_t)st->bounce_cap;
        if (live_with_bounce > st->peak_staging_bytes) {
            st->peak_staging_bytes = live_with_bounce;
        }
        if (rres.rc == Q4_IMG_OK) {
            sl->valid_bytes   = blk.byte_size;
            sl->head_pad      = head_pad;
            sl->file_offset   = blk.file_offset;
            sl->block_id      = blk.block_id;
            sl->user_tag      = blk.user_tag;
            sl->used_odirect  = rres.used_odirect;
            sl->state         = OVL_SLOT_READY;
            st->blocks_streamed     += 1ULL;
            st->total_bytes_read    += (uint64_t)blk.byte_size;
            st->odirect_bytes_read  += rres.odirect_bytes;
            st->fallback_bytes_read += rres.fallback_bytes;
            st->odirect_reads       += rres.odirect_ops;
            st->bounce_reads        += rres.bounce_ops;
            if (rres.used_odirect) st->odirect_active = true;
        } else {
            sl->valid_bytes  = 0u;
            sl->used_odirect = false;
            sl->state        = OVL_SLOT_ERROR;
        }
        pthread_cond_broadcast(&st->done_cv);
        pthread_mutex_unlock(&st->mu);
    }
    return NULL;
}

int q4_img_overlap_stream_create(const q4_img_overlap_cfg_t *cfg,
                                 q4_img_overlap_stream_t **out_st) {
    if (out_st) *out_st = NULL;
    if (!cfg || !out_st || cfg->max_block_bytes == 0u) return Q4_IMG_ERR_ARG;

    size_t slot_cap = 0u;
    if (!ovl_align_up_checked(cfg->max_block_bytes, Q4_IMG_OVL_ALIGN_BYTES, &slot_cap) ||
        slot_cap == 0u) {
        return Q4_IMG_ERR_ARG;
    }

    const uint64_t hwm_cap = (cfg->hwm_cap_bytes > 0ULL)
                           ? cfg->hwm_cap_bytes
                           : Q4_IMG_OVL_DEFAULT_HWM_CAP_BYTES;
    if ((uint64_t)slot_cap > UINT64_MAX / (uint64_t)Q4_IMG_OVL_NUM_SLOTS) {
        return Q4_IMG_ERR_OOM;
    }
    const uint64_t two_slot_bytes = (uint64_t)slot_cap * (uint64_t)Q4_IMG_OVL_NUM_SLOTS;
    if (two_slot_bytes > hwm_cap) {
        return Q4_IMG_ERR_OOM;
    }

    size_t chunk_bytes = cfg->chunk_bytes ? cfg->chunk_bytes : Q4_IMG_OVL_DEFAULT_CHUNK_BYTES;
    size_t chunk_al = 0u;
    if (!ovl_align_up_checked(chunk_bytes, Q4_IMG_OVL_ALIGN_BYTES, &chunk_al) || chunk_al == 0u) {
        chunk_al = Q4_IMG_OVL_DEFAULT_CHUNK_BYTES;
    }

    q4_img_overlap_stream_t *st = (q4_img_overlap_stream_t *)calloc(1u, sizeof(*st));
    if (!st) return Q4_IMG_ERR_OOM;

    st->rpc                  = cfg->rpc;
    st->max_block_bytes      = cfg->max_block_bytes;
    st->slot_cap_bytes       = slot_cap;
    st->chunk_bytes          = chunk_al;
    st->hwm_cap_bytes        = hwm_cap;
    st->prefer_va40          = cfg->prefer_va40;
    st->strict_zero_resident = cfg->strict_zero_resident;
    st->custom_read_fn       = cfg->custom_read_fn;
    st->custom_read_user     = cfg->custom_read_user;
    st->slots[0].dmabuf_fd   = -1;
    st->slots[1].dmabuf_fd   = -1;

    if (pthread_mutex_init(&st->mu, NULL) != 0) {
        free(st);
        return Q4_IMG_ERR_OOM;
    }
    if (pthread_cond_init(&st->job_cv, NULL) != 0) {
        pthread_mutex_destroy(&st->mu);
        free(st);
        return Q4_IMG_ERR_OOM;
    }
    if (pthread_cond_init(&st->done_cv, NULL) != 0) {
        pthread_cond_destroy(&st->job_cv);
        pthread_mutex_destroy(&st->mu);
        free(st);
        return Q4_IMG_ERR_OOM;
    }
    st->sync_inited = true;

    for (uint32_t s = 0u; s < Q4_IMG_OVL_NUM_SLOTS; s++) {
        int rc = ovl_slot_alloc(st, &st->slots[s], slot_cap);
        if (rc != Q4_IMG_OK) {
            q4_img_overlap_stream_destroy(st);
            return rc;
        }
    }

    if (pthread_create(&st->worker_th, NULL, ovl_worker_thread, st) != 0) {
        q4_img_overlap_stream_destroy(st);
        return Q4_IMG_ERR_OOM;
    }
    st->worker_running = true;

    *out_st = st;
    return Q4_IMG_OK;
}

void q4_img_overlap_stream_destroy(q4_img_overlap_stream_t *st) {
    if (!st) return;
    if (st->sync_inited && st->worker_running) {
        pthread_mutex_lock(&st->mu);
        st->stop_req   = true;
        st->cancel_req = true;
        pthread_cond_broadcast(&st->job_cv);
        pthread_cond_broadcast(&st->done_cv);
        pthread_mutex_unlock(&st->mu);
        (void)pthread_join(st->worker_th, NULL);
        st->worker_running = false;
    }
    if (st->sync_inited) {
        pthread_mutex_lock(&st->mu);
        ovl_slot_free(st, &st->slots[0]);
        ovl_slot_free(st, &st->slots[1]);
        free(st->bounce_buf);
        st->bounce_buf = NULL;
        st->bounce_cap = 0u;
        pthread_mutex_unlock(&st->mu);
        pthread_cond_destroy(&st->done_cv);
        pthread_cond_destroy(&st->job_cv);
        pthread_mutex_destroy(&st->mu);
        st->sync_inited = false;
    } else {
        ovl_slot_free(st, &st->slots[0]);
        ovl_slot_free(st, &st->slots[1]);
        free(st->bounce_buf);
    }
    free(st);
}

int q4_img_overlap_stream_prefetch(q4_img_overlap_stream_t *st,
                                   const q4_img_file_t *file,
                                   const q4_img_overlap_block_desc_t *blk,
                                   uint32_t slot_idx) {
    if (!st || !blk || slot_idx >= Q4_IMG_OVL_NUM_SLOTS || blk->byte_size == 0u ||
        blk->byte_size > st->slot_cap_bytes) {
        return Q4_IMG_ERR_ARG;
    }
    if (!file && !st->custom_read_fn) return Q4_IMG_ERR_ARG;

    /* Compute 4096B head alignment pad; if unaligned near slot cap, fall back to pad=0. */
    size_t head_pad = (size_t)(blk->file_offset & 4095ULL);
    if (head_pad > st->slot_cap_bytes - blk->byte_size) {
        head_pad = 0u;
    }

    pthread_mutex_lock(&st->mu);
    if (st->cancel_req) {
        pthread_mutex_unlock(&st->mu);
        return Q4_IMG_ERR_CANCELLED;
    }
    ovl_slot_t *sl = &st->slots[slot_idx];
    if (sl->state == OVL_SLOT_IN_USE) {
        pthread_mutex_unlock(&st->mu);
        return Q4_IMG_ERR_ARG;
    }
    while (sl->state == OVL_SLOT_QUEUED || sl->state == OVL_SLOT_LOADING) {
        pthread_cond_wait(&st->done_cv, &st->mu);
    }
    if (st->cancel_req || st->stop_req) {
        pthread_mutex_unlock(&st->mu);
        return Q4_IMG_ERR_CANCELLED;
    }
    /* #325-4: Re-check slot state after waking from cond_wait to prevent TOCTOU overwrite of OVL_SLOT_IN_USE. */
    if (sl->state != OVL_SLOT_FREE && sl->state != OVL_SLOT_READY && sl->state != OVL_SLOT_ERROR) {
        pthread_mutex_unlock(&st->mu);
        return Q4_IMG_ERR_ARG;
    }
    sl->job_file     = file;
    sl->job_blk      = *blk;
    sl->job_head_pad = head_pad;
    sl->valid_bytes  = 0u;
    sl->head_pad     = 0u;
    sl->used_odirect = false;
    sl->last_rc      = Q4_IMG_OK;
    sl->state        = OVL_SLOT_QUEUED;
    pthread_cond_signal(&st->job_cv);
    pthread_mutex_unlock(&st->mu);
    return Q4_IMG_OK;
}

int q4_img_overlap_stream_acquire(q4_img_overlap_stream_t *st,
                                  uint32_t slot_idx,
                                  q4_img_overlap_slot_view_t *out_view) {
    if (out_view) memset(out_view, 0, sizeof(*out_view));
    if (!st || !out_view || slot_idx >= Q4_IMG_OVL_NUM_SLOTS) return Q4_IMG_ERR_ARG;

    const uint64_t tw0 = q4_img_now_ns();
    pthread_mutex_lock(&st->mu);
    ovl_slot_t *sl = &st->slots[slot_idx];
    while (sl->state == OVL_SLOT_QUEUED || sl->state == OVL_SLOT_LOADING) {
        pthread_cond_wait(&st->done_cv, &st->mu);
    }
    const uint64_t wait_ns = q4_img_now_ns() - tw0;
    st->io_wait_ns += wait_ns;

    int rc = Q4_IMG_ERR_IO;
    if (sl->state == OVL_SLOT_READY) {
        sl->state = OVL_SLOT_IN_USE;
        out_view->payload_ptr    = sl->raw_ptr + sl->head_pad;
        out_view->payload_dsp_va = sl->raw_dsp_va ? (sl->raw_dsp_va + (uint64_t)sl->head_pad) : 0ULL;
        out_view->dmabuf_fd      = sl->dmabuf_fd;
        out_view->valid_bytes    = sl->valid_bytes;
        out_view->slot_cap_bytes = sl->cap_bytes;
        out_view->file_offset    = sl->file_offset;
        out_view->block_id       = sl->block_id;
        out_view->user_tag       = sl->user_tag;
        out_view->slot_idx       = slot_idx;
        out_view->is_va40        = sl->is_va40;
        out_view->used_odirect   = sl->used_odirect;
        rc = Q4_IMG_OK;
    } else if (sl->state == OVL_SLOT_ERROR) {
        rc = (sl->last_rc != Q4_IMG_OK) ? sl->last_rc : Q4_IMG_ERR_IO;
        sl->state = OVL_SLOT_FREE;
    } else {
        rc = Q4_IMG_ERR_ARG;
    }
    pthread_mutex_unlock(&st->mu);
    return rc;
}

int q4_img_overlap_stream_release(q4_img_overlap_stream_t *st, uint32_t slot_idx) {
    if (!st || slot_idx >= Q4_IMG_OVL_NUM_SLOTS) return Q4_IMG_ERR_ARG;
    pthread_mutex_lock(&st->mu);
    ovl_slot_t *sl = &st->slots[slot_idx];
    if (sl->state == OVL_SLOT_IN_USE || sl->state == OVL_SLOT_READY || sl->state == OVL_SLOT_ERROR) {
        sl->state       = OVL_SLOT_FREE;
        sl->valid_bytes = 0u;
        pthread_cond_broadcast(&st->done_cv);
        pthread_mutex_unlock(&st->mu);
        return Q4_IMG_OK;
    }
    pthread_mutex_unlock(&st->mu);
    return Q4_IMG_ERR_ARG;
}

void q4_img_overlap_stream_cancel(q4_img_overlap_stream_t *st) {
    if (!st || !st->sync_inited) return;
    pthread_mutex_lock(&st->mu);
    st->cancel_req = true;
    pthread_cond_broadcast(&st->job_cv);
    pthread_cond_broadcast(&st->done_cv);
    pthread_mutex_unlock(&st->mu);
}

void q4_img_overlap_stream_reset_cancel(q4_img_overlap_stream_t *st) {
    if (!st || !st->sync_inited) return;
    pthread_mutex_lock(&st->mu);
    st->cancel_req = false;
    pthread_mutex_unlock(&st->mu);
}

int q4_img_overlap_stream_run_schedule(q4_img_overlap_stream_t *st,
                                       const q4_img_file_t *file,
                                       const q4_img_overlap_block_desc_t *blocks,
                                       uint32_t n_blocks,
                                       q4_img_overlap_compute_fn compute_fn,
                                       void *compute_user) {
    if (!st || !blocks || n_blocks == 0u || !compute_fn) return Q4_IMG_ERR_ARG;
    if (!file && !st->custom_read_fn) return Q4_IMG_ERR_ARG;

    const uint64_t t_wall0 = q4_img_now_ns();
    bool slot_pending[Q4_IMG_OVL_NUM_SLOTS] = { false, false };

    int rc = q4_img_overlap_stream_prefetch(st, file, &blocks[0], 0u);
    if (rc != Q4_IMG_OK) return rc;
    slot_pending[0] = true;

    for (uint32_t i = 0u; i < n_blocks; i++) {
        const uint32_t cur = i & 1u;
        const uint32_t nxt = cur ^ 1u;

        q4_img_overlap_slot_view_t view;
        rc = q4_img_overlap_stream_acquire(st, cur, &view);
        slot_pending[cur] = false;
        if (rc != Q4_IMG_OK) break;

        /* Launch prefetch of block (i + 1) into the opposite ping-pong slot BEFORE
         * running compute on block i -> full UFS O_DIRECT || Hexagon HMX overlap! */
        if (i + 1u < n_blocks) {
            int prc = q4_img_overlap_stream_prefetch(st, file, &blocks[i + 1u], nxt);
            if (prc != Q4_IMG_OK) {
                (void)q4_img_overlap_stream_release(st, cur);
                rc = prc;
                break;
            }
            slot_pending[nxt] = true;
        }

        const uint64_t tc0 = q4_img_now_ns();
        int crc = compute_fn(i, &view, compute_user);
        const uint64_t comp_dt = q4_img_now_ns() - tc0;

        pthread_mutex_lock(&st->mu);
        st->compute_ns += comp_dt;
        pthread_mutex_unlock(&st->mu);

        (void)q4_img_overlap_stream_release(st, cur);
        if (crc != Q4_IMG_OK) {
            rc = crc;
            break;
        }
    }

    /* Drain any in-flight prefetched slot cleanly so zero dangling jobs remain on error! */
    for (uint32_t s = 0u; s < Q4_IMG_OVL_NUM_SLOTS; s++) {
        if (slot_pending[s]) {
            q4_img_overlap_slot_view_t drain_view;
            if (q4_img_overlap_stream_acquire(st, s, &drain_view) == Q4_IMG_OK) {
                (void)q4_img_overlap_stream_release(st, s);
            }
            slot_pending[s] = false;
        }
    }

    const uint64_t wall_dt = q4_img_now_ns() - t_wall0;
    pthread_mutex_lock(&st->mu);
    st->wall_ns += wall_dt;
    pthread_mutex_unlock(&st->mu);
    return rc;
}

void q4_img_overlap_stream_get_stats(const q4_img_overlap_stream_t *st,
                                     q4_img_overlap_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!st) return;

    q4_img_overlap_stream_t *mst = (q4_img_overlap_stream_t *)st;
    pthread_mutex_lock(&mst->mu);
    out_stats->blocks_streamed      = mst->blocks_streamed;
    out_stats->total_bytes_read     = mst->total_bytes_read;
    out_stats->odirect_bytes_read   = mst->odirect_bytes_read;
    out_stats->fallback_bytes_read  = mst->fallback_bytes_read;
    out_stats->odirect_reads        = mst->odirect_reads;
    out_stats->bounce_reads         = mst->bounce_reads;
    out_stats->active_staging_bytes = mst->active_staging_bytes;
    out_stats->peak_staging_bytes   = mst->peak_staging_bytes;
    out_stats->hwm_cap_bytes        = mst->hwm_cap_bytes;
    out_stats->io_bg_ns             = mst->io_bg_ns;
    out_stats->io_wait_ns           = mst->io_wait_ns;
    out_stats->compute_ns           = mst->compute_ns;
    out_stats->wall_ns              = mst->wall_ns;
    out_stats->hwm_within_cap       = (mst->peak_staging_bytes <= mst->hwm_cap_bytes);
    out_stats->dma40_active         = mst->dma40_active;
    out_stats->odirect_active       = mst->odirect_active;
    out_stats->strict_zero_resident = mst->strict_zero_resident;
    pthread_mutex_unlock(&mst->mu);

    if (out_stats->io_bg_ns > out_stats->io_wait_ns) {
        out_stats->overlap_hidden_ns = out_stats->io_bg_ns - out_stats->io_wait_ns;
    } else {
        out_stats->overlap_hidden_ns = 0ULL;
    }
    if (out_stats->io_bg_ns > 0ULL) {
        out_stats->overlap_efficiency_pct =
            100.0 * (double)out_stats->overlap_hidden_ns / (double)out_stats->io_bg_ns;
    }
}

int q4_img_overlap_estimate_model(uint32_t n_blocks,
                                  size_t max_block_bytes,
                                  uint64_t total_dit_bytes,
                                  uint32_t n_steps,
                                  double ufs_read_gbps,
                                  double step_compute_ms,
                                  uint64_t hwm_cap_bytes,
                                  q4_img_overlap_cost_model_t *out_model) {
    if (!out_model || n_blocks == 0u || max_block_bytes == 0u || total_dit_bytes == 0ULL ||
        n_steps == 0u || !(ufs_read_gbps > 0.0) || !isfinite(ufs_read_gbps) ||
        !(step_compute_ms > 0.0) || !isfinite(step_compute_ms)) {
        return Q4_IMG_ERR_ARG;
    }
    memset(out_model, 0, sizeof(*out_model));
    size_t slot_cap = 0u;
    if (!ovl_align_up_checked(max_block_bytes, Q4_IMG_OVL_ALIGN_BYTES, &slot_cap)) {
        return Q4_IMG_ERR_ARG;
    }
    const uint64_t cap = (hwm_cap_bytes > 0ULL) ? hwm_cap_bytes : Q4_IMG_OVL_DEFAULT_HWM_CAP_BYTES;
    const uint64_t hwm = (uint64_t)slot_cap * (uint64_t)Q4_IMG_OVL_NUM_SLOTS;

    /* Per-step UFS read time (GB/s decimal = 1e9 B/s -> bytes / (gbps * 1e6) ms) */
    const double step_io_ms     = (double)total_dit_bytes / (ufs_read_gbps * 1.0e6);
    const double blk_io_ms      = step_io_ms / (double)n_blocks;
    const double blk_comp_ms    = step_compute_ms / (double)n_blocks;
    const double step_seq_ms    = step_compute_ms + step_io_ms;
    /* Block 0 read is exposed; blocks 1..N-1 overlap max(blk_comp, blk_io) + final tail */
    const double blk_pipe_ms    = (blk_comp_ms > blk_io_ms) ? blk_comp_ms : blk_io_ms;
    const double step_ovl_ms    = blk_io_ms + (double)(n_blocks - 1u) * blk_pipe_ms + blk_comp_ms;

    out_model->linear_2slot_hwm_bytes = hwm;
    out_model->sequential_wall_ms     = step_seq_ms * (double)n_steps;
    out_model->overlapped_wall_ms     = step_ovl_ms * (double)n_steps;
    out_model->wall_speedup_x         = (step_ovl_ms > 0.0) ? (step_seq_ms / step_ovl_ms) : 1.0;
    const double hidden_ms            = (step_seq_ms > step_ovl_ms) ? (step_seq_ms - step_ovl_ms) : 0.0;
    out_model->io_hidden_pct          = (step_io_ms > 0.0) ? (100.0 * hidden_ms / step_io_ms) : 0.0;
    out_model->fits_8gb_hwm_cap       = (hwm <= cap);
    return Q4_IMG_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
