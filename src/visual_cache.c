/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * visual_cache.c - Bounded Content-Hashed O(1) LRU Visual Embedding Cache (Q4V1)
 *
 * v4.1:
 *   - O(1) chained hash index + doubly-linked LRU with refcounted immutable payloads
 *     (single allocation per insert; deep copies run completely outside mutex).
 *   - Domain-separated SHA-256 fail-closed keying (single-image "Q4VC1\0" and
 *     multi-image sequence/prefix "Q4VP1\0"), folding .q4v file identity when present.
 *   - Zero-copy borrowed read handles and single-lock multi-image batch lookups with
 *     intra-batch deduplication & reverse-order prefix-preserving MRU promotion.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "visual_cache.h"
#include "q4_runtime.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct vis_emb_payload {
    _Atomic uint32_t refcnt;
    uint32_t         _pad;
    size_t           nbytes;
    q4_vis_emb_t     emb;
    float            data[]; /* Flexible array; emb.data points here */
} vis_emb_payload_t;

typedef struct vis_cache_node {
    q4_visual_cache_key_t  key;
    vis_emb_payload_t     *payload;
    size_t                 emb_bytes;
    uint32_t               bucket;
    struct vis_cache_node *hash_next;
    struct vis_cache_node *prev;
    struct vis_cache_node *next;
} vis_cache_node_t;

struct q4_visual_cache {
    pthread_mutex_t    mu;
    uint32_t           max_entries;
    size_t             max_bytes;
    uint32_t           entries;
    size_t             bytes_used;
    uint64_t           hits;
    uint64_t           misses;
    uint64_t           evictions;
    vis_cache_node_t  *head; /* MRU */
    vis_cache_node_t  *tail; /* LRU */
    vis_cache_node_t **buckets;
    uint32_t           n_buckets; /* Always power of 2 */
};

static inline void put_le32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void put_le64(uint8_t *dst, uint64_t v) {
    put_le32(dst + 0u, (uint32_t)(v & 0xFFFFFFFFULL));
    put_le32(dst + 4u, (uint32_t)(v >> 32));
}

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool ct_eq32(const uint8_t a[32], const uint8_t b[32]) {
    uint8_t diff = 0u;
    for (size_t i = 0u; i < 32u; i++) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0u;
}

bool q4_visual_cache_key_valid(const q4_visual_cache_key_t *key) {
    if (!key) return false;
    uint8_t acc = 0u;
    for (size_t i = 0u; i < sizeof(key->sha256); i++) {
        acc |= key->sha256[i];
    }
    return acc != 0u;
}

static uint32_t key_bucket(const q4_visual_cache_key_t *k, uint32_t n_buckets) {
    uint64_t s0 = 0ULL;
    for (size_t i = 0u; i < 8u; i++) {
        s0 |= ((uint64_t)k->sha256[i]) << (i * 8u);
    }
    uint64_t h = k->fnv1a ^ s0 ^ (k->payload_bytes * 0x9E3779B97F4A7C15ULL);
    h ^= (h >> 33);
    return (uint32_t)(h & (uint64_t)(n_buckets - 1u));
}

static bool key_equal(const q4_visual_cache_key_t *a, const q4_visual_cache_key_t *b) {
    return a->fnv1a == b->fnv1a &&
           a->payload_bytes == b->payload_bytes &&
           a->src_w == b->src_w &&
           a->src_h == b->src_h &&
           a->min_pixels == b->min_pixels &&
           a->max_pixels == b->max_pixels &&
           a->flags == b->flags &&
           ct_eq32(a->sha256, b->sha256);
}

void q4_visual_cache_make_key(const void *payload,
                              size_t payload_len,
                              const char *q4v_path,
                              uint32_t src_w,
                              uint32_t src_h,
                              const q4_vis_encode_opts_t *opts,
                              q4_visual_cache_key_t *out_key) {
    if (!out_key) return;
    memset(out_key, 0, sizeof(*out_key));

    const uint32_t min_px = opts ? opts->min_pixels : 0u;
    const uint32_t max_px = (opts && opts->max_pixels > 0u) ? opts->max_pixels : Q4_VIS_MOBILE_MAX_PIXELS;
    const uint64_t vid_max_px = opts ? opts->vid_max_pixels : 0ULL;
    const uint32_t flags  = (opts && opts->override_min_pixels ? 1u  : 0u) |
                            (opts && opts->merger_gelu_tanh    ? 2u  : 0u) |
                            (opts && opts->dsp_ref_c           ? 4u  : 0u) |
                            (opts && opts->cpu_ref_mode        ? 8u  : 0u) |
                            (payload != NULL                   ? 16u : 0u);
    const char *vp        = q4v_path ? q4v_path : "";
    const size_t vp_len   = strlen(vp);

    /* Fold on-disk .q4v file identity when stat-able so swapping a .q4v checkpoint
     * at the same path automatically invalidates stale cached embeddings fail-closed. */
    uint64_t q4v_fsize = 0ULL;
    uint64_t q4v_ino   = 0ULL;
    uint64_t q4v_msec  = 0ULL;
    uint64_t q4v_mnsec = 0ULL;
    if (vp_len > 0u) {
        struct stat st;
        if (stat(vp, &st) == 0) {
            q4v_fsize = (uint64_t)st.st_size;
            q4v_ino   = (uint64_t)st.st_ino;
            q4v_msec  = (uint64_t)st.st_mtim.tv_sec;
            q4v_mnsec = (uint64_t)st.st_mtim.tv_nsec;
        }
    }

    static const uint8_t k_dom_img[6] = { 'Q', '4', 'V', 'C', '1', 0 };
    uint8_t meta_bytes[5u * 4u + 7u * 8u];
    put_le32(meta_bytes +  0u, src_w);
    put_le32(meta_bytes +  4u, src_h);
    put_le32(meta_bytes +  8u, min_px);
    put_le32(meta_bytes + 12u, max_px);
    put_le32(meta_bytes + 16u, flags);
    put_le64(meta_bytes + 20u, (uint64_t)payload_len);
    put_le64(meta_bytes + 28u, (uint64_t)vp_len);
    put_le64(meta_bytes + 36u, vid_max_px);
    put_le64(meta_bytes + 44u, q4v_fsize);
    put_le64(meta_bytes + 52u, q4v_ino);
    put_le64(meta_bytes + 60u, q4v_msec);
    put_le64(meta_bytes + 68u, q4v_mnsec);

    q4_sha256_ctx_t sctx;
    q4_sha256_init(&sctx);
    q4_sha256_update(&sctx, k_dom_img, sizeof(k_dom_img));
    q4_sha256_update(&sctx, meta_bytes, sizeof(meta_bytes));
    if (vp_len > 0u) q4_sha256_update(&sctx, vp, vp_len);
    if (payload && payload_len > 0u) q4_sha256_update(&sctx, payload, payload_len);
    q4_sha256_final(&sctx, out_key->sha256);

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, k_dom_img, sizeof(k_dom_img));
    h = fnv1a_update(h, meta_bytes, sizeof(meta_bytes));
    if (vp_len > 0u) h = fnv1a_update(h, vp, vp_len);
    if (payload && payload_len > 0u) h = fnv1a_update(h, payload, payload_len);

    out_key->fnv1a         = h;
    out_key->payload_bytes = (uint64_t)payload_len;
    out_key->src_w         = src_w;
    out_key->src_h         = src_h;
    out_key->min_pixels    = min_px;
    out_key->max_pixels    = max_px;
    out_key->flags         = flags;
}

int q4_visual_cache_make_key_checked(const void *payload,
                                     size_t payload_len,
                                     const char *q4v_path,
                                     uint32_t src_w,
                                     uint32_t src_h,
                                     const q4_vis_encode_opts_t *opts,
                                     q4_visual_cache_key_t *out_key) {
    if (!out_key) return -1;
    memset(out_key, 0, sizeof(*out_key));
    if (!payload || payload_len == 0u || !q4v_path || q4v_path[0] == '\0') return -1;
    if (src_w == 0u || src_h == 0u ||
        src_w > Q4_VIS_MAX_IMG_DIM || src_h > Q4_VIS_MAX_IMG_DIM) {
        return -1;
    }
    if ((uint64_t)src_w * (uint64_t)src_h > (uint64_t)Q4_VIS_MAX_DECODED_PIXELS) return -1;
    if ((uint64_t)payload_len > (uint64_t)Q4_VIS_MAX_DECODED_PIXELS * 3ULL) return -1;

    q4_visual_cache_make_key(payload, payload_len, q4v_path, src_w, src_h, opts, out_key);
    return q4_visual_cache_key_valid(out_key) ? 0 : -1;
}

int q4_visual_cache_make_prefix_key(const q4_visual_cache_key_t *keys,
                                    uint32_t n_images,
                                    q4_visual_cache_key_t *out_prefix_key) {
    if (!out_prefix_key) return -1;
    memset(out_prefix_key, 0, sizeof(*out_prefix_key));
    if (!keys || n_images == 0u || n_images > Q4_VIS_MAX_TOTAL_SPANS) return -1;

    static const uint8_t k_dom_pfx[6] = { 'Q', '4', 'V', 'P', '1', 0 };
    uint8_t hdr_b[4];
    put_le32(hdr_b, n_images);

    q4_sha256_ctx_t sctx;
    q4_sha256_init(&sctx);
    q4_sha256_update(&sctx, k_dom_pfx, sizeof(k_dom_pfx));
    q4_sha256_update(&sctx, hdr_b, sizeof(hdr_b));

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, k_dom_pfx, sizeof(k_dom_pfx));
    h = fnv1a_update(h, hdr_b, sizeof(hdr_b));

    uint64_t total_payload = 0ULL;
    for (uint32_t i = 0u; i < n_images; i++) {
        if (!q4_visual_cache_key_valid(&keys[i])) {
            memset(out_prefix_key, 0, sizeof(*out_prefix_key));
            return -1;
        }
        uint8_t elem[32u + 8u + 8u + 5u * 4u];
        memcpy(elem, keys[i].sha256, 32u);
        put_le64(elem + 32u, keys[i].fnv1a);
        put_le64(elem + 40u, keys[i].payload_bytes);
        put_le32(elem + 48u, keys[i].src_w);
        put_le32(elem + 52u, keys[i].src_h);
        put_le32(elem + 56u, keys[i].min_pixels);
        put_le32(elem + 60u, keys[i].max_pixels);
        put_le32(elem + 64u, keys[i].flags);
        q4_sha256_update(&sctx, elem, sizeof(elem));
        h = fnv1a_update(h, elem, sizeof(elem));
        if (keys[i].payload_bytes <= UINT64_MAX - total_payload) {
            total_payload += keys[i].payload_bytes;
        } else {
            total_payload = UINT64_MAX;
        }
    }

    q4_sha256_final(&sctx, out_prefix_key->sha256);
    out_prefix_key->fnv1a         = h;
    out_prefix_key->payload_bytes = total_payload;
    out_prefix_key->src_w         = n_images;
    out_prefix_key->src_h         = keys[0].src_h;
    out_prefix_key->min_pixels    = keys[0].min_pixels;
    out_prefix_key->max_pixels    = keys[0].max_pixels;
    out_prefix_key->flags         = 0x80000000u | (keys[0].flags & 0xFFFFu);
    return q4_visual_cache_key_valid(out_prefix_key) ? 0 : -1;
}

static size_t emb_payload_bytes(const q4_vis_emb_t *e) {
    if (!e || !e->data || e->n_tokens == 0u || e->out_dim == 0u) return 0u;
    if (e->grid_t != 0u || e->grid_y != 0u || e->grid_x != 0u) {
        if (e->grid_t == 0u || e->grid_y == 0u || e->grid_x == 0u) return 0u;
        const uint64_t xy = (uint64_t)e->grid_y * (uint64_t)e->grid_x;
        if (xy > UINT64_MAX / (uint64_t)e->grid_t) return 0u;
        if ((uint64_t)e->grid_t * xy != (uint64_t)e->n_tokens) return 0u;
    }
    const size_t nt = (size_t)e->n_tokens;
    const size_t od = (size_t)e->out_dim;
    const size_t max_elems = SIZE_MAX / sizeof(float);
    if (nt > max_elems || od > max_elems / nt) return 0u;
    return nt * od * sizeof(float);
}

static vis_emb_payload_t *payload_create(const q4_vis_emb_t *src, size_t nb) {
    if (!src || nb == 0u || nb > SIZE_MAX - sizeof(vis_emb_payload_t)) return NULL;
    vis_emb_payload_t *p = (vis_emb_payload_t *)malloc(sizeof(vis_emb_payload_t) + nb);
    if (!p) return NULL;
    atomic_init(&p->refcnt, 1u);
    p->_pad          = 0u;
    p->nbytes        = nb;
    p->emb           = *src;
    p->emb.data      = p->data;
    p->emb.encode_ms = 0.0;
    snprintf(p->emb.backend_used, sizeof(p->emb.backend_used), "vis-cache");
    memcpy(p->data, src->data, nb);
    return p;
}

static inline void payload_retain(vis_emb_payload_t *p) {
    if (p) (void)atomic_fetch_add_explicit(&p->refcnt, 1u, memory_order_relaxed);
}

static inline void payload_release(vis_emb_payload_t *p) {
    if (!p) return;
    if (atomic_fetch_sub_explicit(&p->refcnt, 1u, memory_order_acq_rel) == 1u) {
        free(p);
    }
}

static int payload_clone_to_emb(const vis_emb_payload_t *p, q4_vis_emb_t *dst) {
    if (!p || !dst || p->nbytes == 0u) return -1;
    float *buf = (float *)malloc(p->nbytes);
    if (!buf) return -1;
    memcpy(buf, p->data, p->nbytes);
    *dst      = p->emb;
    dst->data = buf;
    return 0;
}

static void list_unlink(q4_visual_cache_t *c, vis_cache_node_t *n) {
    vis_cache_node_t *prev = n->prev;
    vis_cache_node_t *next = n->next;
    if (prev == n) prev = NULL;
    if (next == n) next = NULL;
    if (n == c->head || !prev) c->head = next;
    if (prev)                  prev->next = next;
    if (n == c->tail || !next) c->tail = prev;
    if (next)                  next->prev = prev;
    n->prev = NULL;
    n->next = NULL;
}

static void list_push_front(q4_visual_cache_t *c, vis_cache_node_t *n) {
    n->prev = NULL;
    n->next = c->head;
    if (c->head) c->head->prev = n;
    else         c->tail       = n;
    c->head = n;
}

static void hash_insert(q4_visual_cache_t *c, vis_cache_node_t *n) {
    const uint32_t b = key_bucket(&n->key, c->n_buckets);
    n->bucket        = b;
    n->hash_next     = c->buckets[b];
    c->buckets[b]    = n;
}

static void hash_remove(q4_visual_cache_t *c, vis_cache_node_t *n) {
    vis_cache_node_t **pp = &c->buckets[n->bucket];
    while (*pp) {
        if (*pp == n) {
            *pp = n->hash_next;
            n->hash_next = NULL;
            return;
        }
        pp = &(*pp)->hash_next;
    }
}

static vis_cache_node_t *hash_find(const q4_visual_cache_t *c, const q4_visual_cache_key_t *key) {
    const uint32_t b = key_bucket(key, c->n_buckets);
    for (vis_cache_node_t *n = c->buckets[b]; n != NULL; n = n->hash_next) {
        if (key_equal(&n->key, key)) return n;
    }
    return NULL;
}

static void node_free(vis_cache_node_t *n) {
    if (!n) return;
    payload_release(n->payload);
    free(n);
}

static uint32_t choose_buckets(uint32_t max_entries) {
    uint32_t nb = 16u;
    uint32_t target = (max_entries <= 32768u) ? (max_entries * 2u) : 65536u;
    if (target < 16u) target = 16u;
    while (nb < target && nb < 65536u) nb <<= 1;
    return nb;
}

q4_visual_cache_t *q4_visual_cache_create(uint32_t max_entries, size_t max_bytes) {
    q4_visual_cache_t *c = (q4_visual_cache_t *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->max_entries = (max_entries > 0u) ? max_entries : Q4_VIS_CACHE_DEFAULT_ENTRIES;
    c->max_bytes   = (max_bytes   > 0u) ? max_bytes   : Q4_VIS_CACHE_DEFAULT_BYTES;
    c->n_buckets   = choose_buckets(c->max_entries);
    c->buckets     = (vis_cache_node_t **)calloc(c->n_buckets, sizeof(vis_cache_node_t *));
    if (!c->buckets) {
        free(c);
        return NULL;
    }
    pthread_mutex_init(&c->mu, NULL);
    return c;
}

void q4_visual_cache_clear(q4_visual_cache_t *c) {
    if (!c) return;
    pthread_mutex_lock(&c->mu);
    vis_cache_node_t *cur = c->head;
    while (cur) {
        vis_cache_node_t *nxt = cur->next;
        node_free(cur);
        cur = nxt;
    }
    memset(c->buckets, 0, (size_t)c->n_buckets * sizeof(vis_cache_node_t *));
    c->head       = NULL;
    c->tail       = NULL;
    c->entries    = 0u;
    c->bytes_used = 0u;
    pthread_mutex_unlock(&c->mu);
}

void q4_visual_cache_destroy(q4_visual_cache_t *c) {
    if (!c) return;
    q4_visual_cache_clear(c);
    pthread_mutex_destroy(&c->mu);
    free(c->buckets);
    free(c);
}

bool q4_visual_cache_acquire_ref(q4_visual_cache_t *c,
                                 const q4_visual_cache_key_t *key,
                                 q4_visual_cache_ref_t *out_ref) {
    if (!out_ref) return false;
    out_ref->emb     = NULL;
    out_ref->_handle = NULL;
    if (!c || !q4_visual_cache_key_valid(key)) return false;

    pthread_mutex_lock(&c->mu);
    vis_cache_node_t *n = hash_find(c, key);
    if (n && n->payload) {
        vis_emb_payload_t *p = n->payload;
        payload_retain(p);
        if (n != c->head) {
            list_unlink(c, n);
            list_push_front(c, n);
        }
        c->hits++;
        pthread_mutex_unlock(&c->mu);
        out_ref->emb     = &p->emb;
        out_ref->_handle = p;
        return true;
    }
    c->misses++;
    pthread_mutex_unlock(&c->mu);
    return false;
}

void q4_visual_cache_release_ref(q4_visual_cache_ref_t *ref) {
    if (!ref) return;
    vis_emb_payload_t *p = (vis_emb_payload_t *)ref->_handle;
    ref->emb     = NULL;
    ref->_handle = NULL;
    payload_release(p);
}

bool q4_visual_cache_get(q4_visual_cache_t *c,
                         const q4_visual_cache_key_t *key,
                         q4_vis_emb_t *out_emb) {
    if (!out_emb) return false;
    memset(out_emb, 0, sizeof(*out_emb));
    if (!c || !q4_visual_cache_key_valid(key)) return false;

    q4_visual_cache_ref_t ref = { NULL, NULL };
    if (!q4_visual_cache_acquire_ref(c, key, &ref)) return false;

    const vis_emb_payload_t *p = (const vis_emb_payload_t *)ref._handle;
    const int rc = payload_clone_to_emb(p, out_emb);
    q4_visual_cache_release_ref(&ref);
    if (rc != 0) {
        pthread_mutex_lock(&c->mu);
        if (c->hits > 0ULL) c->hits--;
        pthread_mutex_unlock(&c->mu);
        memset(out_emb, 0, sizeof(*out_emb));
        return false;
    }
    return true;
}

static int batch_acquire_internal(q4_visual_cache_t *c,
                                  const q4_visual_cache_key_t *keys,
                                  uint32_t n_images,
                                  vis_emb_payload_t **out_payloads,
                                  bool *out_hit_flags,
                                  q4_visual_cache_batch_res_t *out_res) {
    vis_cache_node_t *stack_nodes[32];
    vis_cache_node_t **nodes = stack_nodes;
    if (n_images > 32u) {
        nodes = (vis_cache_node_t **)calloc(n_images, sizeof(vis_cache_node_t *));
        if (!nodes) return -1;
    } else {
        memset(stack_nodes, 0, (size_t)n_images * sizeof(vis_cache_node_t *));
    }

    uint32_t total_hits = 0u;
    uint32_t unique_hits = 0u;

    pthread_mutex_lock(&c->mu);
    for (uint32_t i = 0u; i < n_images; i++) {
        out_payloads[i] = NULL;
        if (!q4_visual_cache_key_valid(&keys[i])) {
            c->misses++;
            continue;
        }
        /* Intra-batch key deduplication: skip redundant hash probe for repeated images */
        int dup_idx = -1;
        for (uint32_t j = 0u; j < i; j++) {
            if (key_equal(&keys[j], &keys[i])) {
                dup_idx = (int)j;
                break;
            }
        }
        vis_cache_node_t *n = (dup_idx >= 0) ? nodes[dup_idx] : hash_find(c, &keys[i]);
        nodes[i] = n;
        if (n && n->payload) {
            payload_retain(n->payload);
            out_payloads[i] = n->payload;
            c->hits++;
            total_hits++;
            if (dup_idx < 0) unique_hits++;
        } else {
            c->misses++;
        }
    }

    /* Prefix-preserving MRU promotion: promote hits in reverse order (n_images-1 -> 0)
     * so earlier prefix images (keys[0], keys[1], ...) sit at MRU head and resist
     * sequential-scan Belady eviction when new images are inserted on subsequent turns! */
    for (uint32_t k = n_images; k > 0u; k--) {
        vis_cache_node_t *n = nodes[k - 1u];
        if (n && n != c->head) {
            list_unlink(c, n);
            list_push_front(c, n);
        }
    }
    pthread_mutex_unlock(&c->mu);

    if (nodes != stack_nodes) free(nodes);

    uint32_t prefix_len = 0u;
    bool prefix_open = true;
    for (uint32_t i = 0u; i < n_images; i++) {
        const bool hit = (out_payloads[i] != NULL);
        if (out_hit_flags) out_hit_flags[i] = hit;
        if (prefix_open && hit) prefix_len++;
        else                    prefix_open = false;
    }
    if (out_res) {
        out_res->total_hits     = total_hits;
        out_res->prefix_hit_len = prefix_len;
        out_res->unique_hits    = unique_hits;
    }
    return 0;
}

int q4_visual_cache_acquire_batch(q4_visual_cache_t *c,
                                  const q4_visual_cache_key_t *keys,
                                  uint32_t n_images,
                                  q4_visual_cache_ref_t *out_refs,
                                  bool *out_hit_flags,
                                  q4_visual_cache_batch_res_t *out_res) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!c || !keys || !out_refs || n_images == 0u || n_images > Q4_VIS_MAX_TOTAL_SPANS) {
        return -1;
    }
    for (uint32_t i = 0u; i < n_images; i++) {
        out_refs[i].emb     = NULL;
        out_refs[i]._handle = NULL;
        if (out_hit_flags) out_hit_flags[i] = false;
    }

    vis_emb_payload_t *stack_p[32];
    vis_emb_payload_t **payloads = stack_p;
    if (n_images > 32u) {
        payloads = (vis_emb_payload_t **)calloc(n_images, sizeof(vis_emb_payload_t *));
        if (!payloads) return -1;
    }

    int rc = batch_acquire_internal(c, keys, n_images, payloads, out_hit_flags, out_res);
    if (rc == 0) {
        for (uint32_t i = 0u; i < n_images; i++) {
            if (payloads[i]) {
                out_refs[i].emb     = &payloads[i]->emb;
                out_refs[i]._handle = payloads[i];
            }
        }
    }
    if (payloads != stack_p) free(payloads);
    return rc;
}

int q4_visual_cache_get_batch(q4_visual_cache_t *c,
                              const q4_visual_cache_key_t *keys,
                              uint32_t n_images,
                              q4_vis_emb_t *out_embs,
                              bool *out_hit_flags,
                              q4_visual_cache_batch_res_t *out_res) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!c || !keys || !out_embs || n_images == 0u || n_images > Q4_VIS_MAX_TOTAL_SPANS) {
        return -1;
    }
    for (uint32_t i = 0u; i < n_images; i++) {
        memset(&out_embs[i], 0, sizeof(out_embs[i]));
        if (out_hit_flags) out_hit_flags[i] = false;
    }

    vis_emb_payload_t *stack_p[32];
    vis_emb_payload_t **payloads = stack_p;
    if (n_images > 32u) {
        payloads = (vis_emb_payload_t **)calloc(n_images, sizeof(vis_emb_payload_t *));
        if (!payloads) return -1;
    }

    if (batch_acquire_internal(c, keys, n_images, payloads, out_hit_flags, out_res) != 0) {
        if (payloads != stack_p) free(payloads);
        return -1;
    }

    /* Perform all deep copies outside the mutex! */
    int rc = 0;
    for (uint32_t i = 0u; i < n_images; i++) {
        if (payloads[i] && rc == 0) {
            if (payload_clone_to_emb(payloads[i], &out_embs[i]) != 0) {
                rc = -1;
            }
        }
        payload_release(payloads[i]);
        payloads[i] = NULL;
    }
    if (payloads != stack_p) free(payloads);

    if (rc != 0) {
        for (uint32_t i = 0u; i < n_images; i++) {
            q4_vis_emb_free(&out_embs[i]);
            if (out_hit_flags) out_hit_flags[i] = false;
        }
        if (out_res) memset(out_res, 0, sizeof(*out_res));
    }
    return rc;
}

int q4_visual_cache_put(q4_visual_cache_t *c,
                        const q4_visual_cache_key_t *key,
                        const q4_vis_emb_t *emb) {
    if (!c || !q4_visual_cache_key_valid(key) || !emb) return -1;
    const size_t nb = emb_payload_bytes(emb);
    if (nb == 0u || nb > c->max_bytes) return -1;

    vis_cache_node_t *fresh = (vis_cache_node_t *)calloc(1, sizeof(*fresh));
    if (!fresh) return -1;
    vis_emb_payload_t *payload = payload_create(emb, nb);
    if (!payload) {
        free(fresh);
        return -1;
    }
    fresh->key       = *key;
    fresh->payload   = payload;
    fresh->emb_bytes = nb;

    pthread_mutex_lock(&c->mu);
    /* O(1) duplicate key replacement */
    vis_cache_node_t *old = hash_find(c, key);
    if (old) {
        hash_remove(c, old);
        list_unlink(c, old);
        c->entries--;
        c->bytes_used -= old->emb_bytes;
        node_free(old);
    }
    /* Evict LRU tail entries while exceeding entry count or byte budget */
    while (c->tail != NULL &&
           (c->entries >= c->max_entries || c->bytes_used + nb > c->max_bytes)) {
        vis_cache_node_t *vic = c->tail;
        hash_remove(c, vic);
        list_unlink(c, vic);
        c->entries--;
        c->bytes_used -= vic->emb_bytes;
        c->evictions++;
        node_free(vic);
    }
    hash_insert(c, fresh);
    list_push_front(c, fresh);
    c->entries++;
    c->bytes_used += nb;
    pthread_mutex_unlock(&c->mu);
    return 0;
}

void q4_visual_cache_get_stats(const q4_visual_cache_t *c, q4_visual_cache_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!c) return;
    q4_visual_cache_t *mc = (q4_visual_cache_t *)c;
    pthread_mutex_lock(&mc->mu);
    out->hits        = mc->hits;
    out->misses      = mc->misses;
    out->evictions   = mc->evictions;
    out->entries     = mc->entries;
    out->max_entries = mc->max_entries;
    out->bytes_used  = mc->bytes_used;
    out->max_bytes   = mc->max_bytes;
    pthread_mutex_unlock(&mc->mu);
}
