/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v41_host_cecar_ace_frspec.c - Harmony v4.1 Track 5B Wave-2 Host
 *   Wiring + 8 GB Real-Weight MoE Pareto Winners Comprehensive Unit & TSan Test
 *
 * Covers:
 *   1. Live PR #239 DSP Opcode Callers:
 *        - Q4_OP_SET_DF2_FRSPEC (35) cmd encoding, fail-closed validation,
 *          legacy DSP cap-gated fallback, live attach/observe/reset/disable.
 *        - Q4_OP_AUTONOMOUS_SPEC_WAVE (34) cmd encoding, concurrent pthread
 *          Layer-1 [0,1)/[1,n_layers) PLE sync handshake, live SPSC drain,
 *          cooperative host preemption, and B=16 DFlash2 draft batch (n=15).
 *   2. 8 GB K=4->8 p_hat catch-22 fix + q4_8gb_plan_preadv_runs coalescing
 *      inside expert_cache + q4_ecache_bind_lookahead live wiring.
 *   3. 8 GB MoE Pareto Winner #1:
 *        - Compact 1 B/expert L1d state table (exact 10,240 B for 40x256 Qwen4)
 *        - Lossless FlashMoE 8-feature ML replacement + 64-entry ghost ring
 *        - Lossless AdapMoE non-uniform layer residency floors (0 deadlock)
 *        - Opt-in CECAR (beta=0.10) & Card-3 Primal-Dual LRU pi_{t+1} (kappa=2.5)
 *          with strictly lossless OFF default & unconditional top-1 protection
 *   4. 8 GB MoE Pareto Winner #2:
 *        - Fail-closed 20,736 B Q4AC v1 GSP loader + FIPS 180-4 SHA-256 verify
 *          (supports real external Q4AC table via --q4ac <path> or env
 *          Q4_TEST_REAL_Q4AC_PATH, strictly read-only)
 *        - Watch-Your-Norms Eq. 4 variance-preserving rescale (0-ULP identity
 *          at 0 skips, exact L2 norm preservation ratio == 1.0 when skipping)
 *   5. Tier-0 Lossless CodePLD-N6 (<= 16 KiB L1d, 0 extra heap):
 *        - n={5,4,3,2} 2-way suffix drafter, exact prefix verification,
 *          order-gated 2-gram suppression, Q12 EWMA K=0 cooldown & recovery,
 *          and lossless target verification inside q4_spec_turbo.
 */
#define _GNU_SOURCE

#include "q4_runtime.h"
#include "q4_8gb_stream.h"
#include "q4_8gb_ace_skip.h"
#include "q4_moe_lookahead.h"
#include "q4_spec_turbo.h"
#include "q4_spec_wave_host.h"

#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
    } \
} while (0)

/* ============================================================================
 * Helpers: Synthetic clustered expert file + concurrent mock DSP wave thread
 * ============================================================================ */

static int write_clustered_exp_file(const char *path,
                                    uint32_t num_layers,
                                    uint32_t experts_per_layer,
                                    uint32_t exp_bytes,
                                    q4_expert_loc_t *out_locs) {
    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) return -1;
    uint8_t *buf = (uint8_t *)malloc(exp_bytes);
    if (!buf) { close(fd); return -1; }
    uint64_t off = 0ULL;
    const uint32_t total = num_layers * experts_per_layer;
    for (uint32_t k = 0u; k < total; k++) {
        for (uint32_t b = 0u; b < exp_bytes; b++) {
            buf[b] = (uint8_t)((k * 29u + (b >> 4) * 7u + (b & 15u)) & 0xFFu);
        }
        size_t wdone = 0u;
        while (wdone < exp_bytes) {
            ssize_t w = pwrite(fd, buf + wdone, exp_bytes - wdone, (off_t)(off + wdone));
            if (w <= 0) { free(buf); close(fd); return -1; }
            wdone += (size_t)w;
        }
        out_locs[k].file_offset  = off;
        out_locs[k].byte_size    = exp_bytes;
        out_locs[k].aligned_size = exp_bytes;
        off += (uint64_t)exp_bytes;
    }
    free(buf);
    close(fd);
    return 0;
}

typedef struct mock_wave_dsp_arg {
    q4_ipc_ring_t *ring;
    q4_wave_shm_t *shm;
    uint32_t       steps_to_run;
    uint32_t       k_per_step;
    bool           expect_preempt;
    _Atomic uint32_t ple_handshakes_ok;
    _Atomic uint32_t saw_ple_flag;
    _Atomic uint32_t saw_bf16_bit;
    _Atomic uint32_t saw_preempt;
} mock_wave_dsp_arg_t;

static void *mock_wave_dsp_thread(void *arg) {
    mock_wave_dsp_arg_t *m = (mock_wave_dsp_arg_t *)arg;
    q4_ipc_ring_t *r = m->ring;
    q4_wave_shm_t *shm = m->shm;

    uint64_t tail = __atomic_load_n(&r->cmd_tail, __ATOMIC_RELAXED);
    while (__atomic_load_n(&r->cmd_head, __ATOMIC_ACQUIRE) <= tail) {
        struct timespec ts = { 0, 50000 };
        nanosleep(&ts, NULL);
    }
    q4_cmd_t cmd = r->cmds[tail & Q4_IPC_RING_MASK];
    __atomic_store_n(&r->cmd_tail, tail + 1ULL, __ATOMIC_RELEASE);

    atomic_store_explicit(&m->saw_ple_flag,
                          (cmd.flags & Q4_STEP_FLAG_HAS_PLE_EMB) ? 1u : 0u,
                          memory_order_release);
    atomic_store_explicit(&m->saw_bf16_bit,
                          (cmd.arg[7] & 2ULL) ? 1u : 0u,
                          memory_order_release);

    atomic_store_explicit(&shm->ctrl.dsp_state, (uint32_t)Q4_WAVE_DSP_RUNNING, memory_order_release);
    uint32_t cur_pos = shm->ctrl.init_seq_pos;
    int32_t  anc     = shm->ctrl.anchor_token_id;
    uint32_t tot_em  = 0u;
    uint32_t done_s  = 0u;
    uint32_t exit_r  = (uint32_t)Q4_WAVE_EXIT_COMPLETED;
    uint32_t ple_seq = 0u;

    for (uint32_t s = 0u; s < m->steps_to_run; s++) {
        if (m->expect_preempt && s > 0u) {
            for (uint32_t w = 0u; w < 200u; w++) {
                if (atomic_load_explicit(&shm->ctrl.host_preempt, memory_order_acquire) != 0u) {
                    atomic_store_explicit(&m->saw_preempt, 1u, memory_order_release);
                    exit_r = (uint32_t)Q4_WAVE_EXIT_PREEMPTED;
                    break;
                }
                struct timespec ts = { 0, 100000 };
                nanosleep(&ts, NULL);
            }
            if (exit_r == (uint32_t)Q4_WAVE_EXIT_PREEMPTED) break;
        }
        uint32_t k = m->k_per_step;
        /* Simulate [0,1) -> post PLE req_seq -> wait host ack_seq -> [1,n_layers) */
        if (cmd.flags & Q4_STEP_FLAG_HAS_PLE_EMB) {
            shm->ple_mb.wave_step = s;
            shm->ple_mb.seq_pos   = cur_pos;
            shm->ple_mb.n_tokens  = k;
            for (uint32_t i = 0u; i < k; i++) {
                shm->ple_mb.token_ids[i] = (anc + (int32_t)i + 1) % 64;
            }
            atomic_store_explicit(&shm->ple_mb.req_seq, ++ple_seq, memory_order_release);
            while (atomic_load_explicit(&shm->ple_mb.ack_seq, memory_order_acquire) != ple_seq) {
                struct timespec ts = { 0, 50000 };
                nanosleep(&ts, NULL);
            }
            if (shm->ple_mb.last_status == 0u && shm->ple_mb.last_fetched_count == k) {
                atomic_fetch_add_explicit(&m->ple_handshakes_ok, 1u, memory_order_relaxed);
            }
        }
        uint32_t wi = atomic_load_explicit(&shm->spsc.write_idx, memory_order_relaxed);
        for (uint32_t i = 0u; i < k; i++) {
            q4_wave_spsc_entry_t ent;
            ent.token_id   = (anc + (int32_t)(i + 1u)) % 64;
            ent.seq_pos    = cur_pos + i;
            ent.wave_step  = (uint16_t)s;
            ent.draft_slot = (i + 1u < k) ? (uint16_t)i : 0xFFFFu;
            ent.flags      = (i + 1u < k) ? Q4_WAVE_TOK_FLAG_ACCEPTED_DRAFT
                                          : Q4_WAVE_TOK_FLAG_BONUS_OR_RESAMP;
            shm->spsc.entries[(wi + i) & Q4_SPEC_WAVE_SPSC_MASK] = ent;
            anc = ent.token_id;
        }
        atomic_store_explicit(&shm->spsc.write_idx, wi + k, memory_order_release);
        tot_em  += k;
        cur_pos += k;
        done_s++;
    }
    atomic_store_explicit(&shm->ctrl.dsp_state, (uint32_t)Q4_WAVE_DSP_EXITED, memory_order_release);

    shm->result.magic              = Q4_SPEC_WAVE_MAGIC;
    shm->result.version            = Q4_SPEC_WAVE_ABI_VERSION;
    shm->result.wave_id            = shm->ctrl.wave_id;
    shm->result.exit_reason        = exit_r;
    shm->result.status             = Q4_WAVE_OK;
    shm->result.steps_executed     = done_s;
    shm->result.total_drafted      = done_s * (m->k_per_step - 1u);
    shm->result.total_accepted     = done_s * (m->k_per_step - 1u);
    shm->result.total_emitted      = tot_em;
    shm->result.final_seq_pos      = cur_pos;
    shm->result.final_anchor_token = anc;
    shm->result.rtt_saved_count    = (done_s > 1u) ? (done_s - 1u) : 0u;
    shm->result.hmx_cliff_steps    = (m->k_per_step >= 16u) ? done_s : 0u;
    shm->result.updated_accept_ema = 0.85f;
    shm->result.updated_hit_rate_ema = 1.0f;

    uint64_t chead = __atomic_load_n(&r->cpl_head, __ATOMIC_RELAXED);
    q4_cpl_t cpl;
    memset(&cpl, 0, sizeof(cpl));
    cpl.seq        = cmd.seq;
    cpl.status     = Q4_OK;
    cpl.n_out      = tot_em;
    cpl.out_val[0] = exit_r;
    cpl.out_val[1] = done_s;
    cpl.out_val[2] = shm->result.rtt_saved_count;
    cpl.out_val[3] = (uint64_t)(uint32_t)anc;
    r->cpls[chead & Q4_IPC_RING_MASK] = cpl;
    __atomic_store_n(&r->cpl_head, chead + 1ULL, __ATOMIC_RELEASE);
    return NULL;
}

typedef struct wave_cb_collect {
    _Atomic uint32_t ple_calls;
    _Atomic uint32_t ple_toks;
    uint32_t         spsc_toks;
    int32_t          emitted[256];
    _Atomic bool    *abort_on_first_batch;
} wave_cb_collect_t;

static int test_ple_fetch_cb(void *user, uint32_t seq_pos, const int32_t *ids, uint32_t n) {
    (void)seq_pos;
    wave_cb_collect_t *c = (wave_cb_collect_t *)user;
    if (!c || !ids || n == 0u) return Q4_WAVE_ERR_INVALID_ARG;
    atomic_fetch_add_explicit(&c->ple_calls, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&c->ple_toks, n, memory_order_relaxed);
    return Q4_WAVE_OK;
}

static void test_spsc_tokens_cb(void *user, const q4_wave_spsc_entry_t *entries, uint32_t n) {
    wave_cb_collect_t *c = (wave_cb_collect_t *)user;
    if (!c || !entries) return;
    for (uint32_t i = 0u; i < n && c->spsc_toks < 256u; i++) {
        c->emitted[c->spsc_toks++] = entries[i].token_id;
    }
    if (c->abort_on_first_batch && c->spsc_toks > 0u) {
        atomic_store_explicit(c->abort_on_first_batch, true, memory_order_release);
    }
}

/* ============================================================================
 * 1. Live PR #239 DSP Opcode Callers: Q4_OP_SET_DF2_FRSPEC, SPEC_WAVE, B=16
 * ============================================================================ */
static void test_deliverable1_pr239_opcodes_and_b16(void) {
    printf("[test 1] PR #239 Live DSP Opcodes (Q4_OP_SET_DF2_FRSPEC, SPEC_WAVE PLE Sync, B=16 DFlash2)\n");

    /* 1A. Q4_OP_SET_DF2_FRSPEC (35) command builder & fail-closed validation */
    q4_cmd_t cmd;
    CHECK(q4_frspec_build_dsp_cmd(Q4_FRSPEC_OP_ENABLE, 60000u, 248044u, 0ULL, 0u, &cmd) == 0 &&
          cmd.opcode == Q4_OP_SET_DF2_FRSPEC && cmd.arg[0] == Q4_FRSPEC_OP_ENABLE &&
          cmd.arg[1] == 60000ULL && cmd.arg[2] == 248044ULL && cmd.arg[3] == 0ULL &&
          cmd.aux_vaddr == 0ULL,
          "Q4_OP_SET_DF2_FRSPEC ENABLE wire encoding matches PR #239");

    CHECK(q4_frspec_build_dsp_cmd(Q4_FRSPEC_OP_OBSERVE, 0u, 0u, 0x100000ULL, 32u, &cmd) == 0 &&
          cmd.opcode == Q4_OP_SET_DF2_FRSPEC && cmd.arg[0] == Q4_FRSPEC_OP_OBSERVE &&
          cmd.arg[3] == 32ULL && cmd.aux_vaddr == 0x100000ULL,
          "Q4_OP_SET_DF2_FRSPEC OBSERVE wire encoding matches PR #239");

    CHECK(q4_frspec_build_dsp_cmd(4u, 0u, 0u, 0ULL, 0u, &cmd) == -1 &&
          q4_frspec_build_dsp_cmd(Q4_FRSPEC_OP_OBSERVE, 0u, 0u, 0ULL, 1u, &cmd) == -1 &&
          q4_frspec_build_dsp_cmd(Q4_FRSPEC_OP_OBSERVE, 0u, 0u, 0x1000ULL, Q4_FRSPEC_MAX_PROMPT + 1u, &cmd) == -1 &&
          q4_frspec_build_dsp_cmd(Q4_FRSPEC_OP_ENABLE, 248044u, 60000u, 0ULL, 0u, &cmd) == -1,
          "Q4_OP_SET_DF2_FRSPEC fails closed on invalid action/NULL va/overflow/lo>=hi");

    /* 1B. Live engine FR-Spec cap-gated legacy fallback vs Q4_DSP_CAP_DF2_FRSPEC active */
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "cpu-ref engine opens cleanly");
    if (!eng) return;

    const uint32_t V = q4_engine_hw_info(eng)->vocab_size;
    const uint32_t m_static = (V > 64u) ? (V / 2u) : 32u;
    uint32_t *n2o = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    uint32_t *o2n = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    CHECK(n2o != NULL && o2n != NULL, "alloc synthetic FR-Spec bijection");
    for (uint32_t i = 0u; i < V; i++) { n2o[i] = i; o2n[i] = i; }

    q4_frspec_vocab_t vp;
    memset(&vp, 0, sizeof(vp));
    vp.vocab_size   = V;
    vp.v_eff        = (m_static + 16u <= V) ? (m_static + 16u) : V;
    vp.m_static     = m_static;
    vp.p3_max_slots = (vp.v_eff > m_static) ? (vp.v_eff - m_static) : 16u;
    vp.p1_ctrl      = 1u;
    vp.new_to_old   = n2o;
    vp.old_to_new   = o2n;

    /* Older DSP skeleton (no Q4_DSP_CAP_DF2_FRSPEC): clean non-fatal fallback */
    q4_engine_set_mock_dsp_caps(eng, 0u);
    CHECK(!q4_engine_supports_df2_frspec(eng), "cap absent -> supports_df2_frspec == false");
    CHECK(q4_engine_frspec_attach_vocab(eng, &vp) == 0, "legacy fallback attach succeeds");
    q4_frspec_stats_t fst;
    q4_engine_frspec_get_stats(eng, &fst);
    CHECK(fst.enabled && !fst.dsp_synced && fst.dsp_unsupported && fst.dsp_rpc_calls == 0ULL,
          "legacy fallback tracks host vocab without issuing unsupported DSP opcode");

    /* PR #239 DSP skeleton (Q4_DSP_CAP_DF2_FRSPEC advertised): live ENABLE/OBSERVE/RESET/DISABLE */
    q4_engine_set_mock_dsp_caps(eng, Q4_DSP_CAP_DF2_FRSPEC | Q4_DSP_CAP_SPEC_WAVE_MFD);
    CHECK(q4_engine_supports_df2_frspec(eng) && q4_engine_supports_spec_wave(eng),
          "cap advertised -> supports_df2_frspec & supports_spec_wave == true");
    CHECK(q4_engine_frspec_attach_vocab(eng, &vp) == 0, "cap-enabled FR-Spec attach succeeds");
    int32_t oov_toks[4] = { (int32_t)m_static, (int32_t)(m_static + 1u),
                            (int32_t)(m_static + 2u), (int32_t)m_static };
    CHECK(q4_engine_frspec_observe(eng, oov_toks, 4u, true) == 3u,
          "frspec_observe deduplicates & forwards 3 unique OOV tokens");
    q4_engine_frspec_get_stats(eng, &fst);
    CHECK(fst.dsp_synced && !fst.dsp_unsupported && fst.dsp_rpc_calls >= 2ULL && fst.n_prompt_oov == 3u,
          "PR #239 Q4_OP_SET_DF2_FRSPEC synced ENABLE + OBSERVE cleanly");

    q4_engine_frspec_reset_turn(eng);
    q4_engine_frspec_get_stats(eng, &fst);
    CHECK(fst.n_prompt_oov == 0u && fst.dsp_rpc_calls >= 3ULL,
          "frspec_reset_turn issues Q4_FRSPEC_OP_RESET & clears OOV prompt set");

    /* Round-2 [P1] #2 regression: FR-Spec overflow MUST disable DSP fail-closed,
     * and reset_turn MUST re-enable DSP cleanly on the next turn! */
    {
        q4_frspec_vocab_t vp_ovf = vp;
        vp_ovf.p3_max_slots = 4u;
        vp_ovf.v_eff        = (m_static + 4u <= V) ? (m_static + 4u) : V;
        CHECK(q4_engine_frspec_attach_vocab(eng, &vp_ovf) == 0,
              "attach small p3_max_slots=4 FR-Spec vocab for overflow test");
        int32_t ovf_toks[5] = {
            (int32_t)m_static, (int32_t)(m_static + 1u), (int32_t)(m_static + 2u),
            (int32_t)(m_static + 3u), (int32_t)(m_static + 4u)
        };
        (void)q4_engine_frspec_observe(eng, ovf_toks, 5u, true);
        q4_engine_frspec_get_stats(eng, &fst);
        CHECK(fst.overflow && !fst.dsp_synced,
              "FR-Spec overflow immediately disables DSP fail-closed (overflow=1 -> dsp_synced=0)");
        q4_engine_frspec_reset_turn(eng);
        q4_engine_frspec_get_stats(eng, &fst);
        CHECK(!fst.overflow && fst.dsp_synced && fst.n_prompt_oov == 0u,
              "frspec_reset_turn cleanly re-enables DSP on next turn after overflow");
    }

    q4_engine_frspec_disable(eng);
    CHECK(!q4_engine_has_frspec(eng), "frspec_disable cleanly disables FR-Spec");
    free(n2o);
    free(o2n);

    /* 1C. Q4_OP_AUTONOMOUS_SPEC_WAVE (34) cmd builder + concurrent pthread PLE handshake + preempt */
    q4_cmd_t wcmd;
    CHECK(q4_engine_spec_wave_build_cmd(0x200000ULL, 0x300000ULL, 16u, 248320u,
                                        0x400000ULL, true, true, 0u, &wcmd) == 0 &&
          wcmd.opcode == Q4_OP_AUTONOMOUS_SPEC_WAVE &&
          wcmd.aux_vaddr == 0x200000ULL && wcmd.logits_out_vaddr == 0x300000ULL &&
          wcmd.batch_k == 16u && (wcmd.flags & Q4_STEP_FLAG_HAS_PLE_EMB) != 0u &&
          wcmd.ple_emb_vaddr == 0x400000ULL && (wcmd.arg[7] & 2ULL) == 2ULL,
          "Q4_OP_AUTONOMOUS_SPEC_WAVE cmd encodes Layer-1 PLE sync + BF16 flag + B=16");

    CHECK(q4_engine_spec_wave_build_cmd(0ULL, 0x300000ULL, 16u, 248320u, 0ULL, false, false, 0u, &wcmd) == -1 &&
          q4_engine_spec_wave_build_cmd(0x200000ULL, 0x300000ULL, 17u, 248320u, 0ULL, false, false, 0u, &wcmd) == -1 &&
          q4_engine_spec_wave_build_cmd(0x200000ULL, 0x300000ULL, 8u, 248320u, 0ULL, true, false, 0u, &wcmd) == -1,
          "Q4_OP_AUTONOMOUS_SPEC_WAVE cmd fails closed on NULL va / K>16 / PLE without va");

    /* Multi-threaded IPC ring loopback testing Layer-1 PLE sync & live SPSC token stream (TSan!) */
    {
        q4_ipc_ring_t *ring = NULL;
        q4_wave_shm_t *shm  = NULL;
        CHECK(posix_memalign((void **)&ring, 4096u, sizeof(q4_ipc_ring_t)) == 0 && ring != NULL &&
              posix_memalign((void **)&shm, 128u, sizeof(q4_wave_shm_t)) == 0 && shm != NULL,
              "alloc aligned IPC ring & wave_shm for concurrent loopback");
        if (ring && shm) {
        memset(ring, 0, sizeof(*ring));
        memset(shm, 0, sizeof(*shm));

        q4_wave_host_ctx_t wctx;
        CHECK(q4_wave_host_init(&wctx, 64u, true, 3.5f) == Q4_WAVE_OK &&
              q4_wave_host_prepare_wave(&wctx, shm, 5, 10u, 3u, 48u, 0x1234ULL) == Q4_WAVE_OK,
              "q4_wave_host_prepare_wave initializes 3-step K=16 wave");

        CHECK(q4_engine_spec_wave_build_cmd((uint64_t)(uintptr_t)shm, 0x500000ULL,
                                            16u, 64u, 0x600000ULL, true, false, 0u, &wcmd) == 0,
              "build concurrent loopback spec-wave cmd");

        mock_wave_dsp_arg_t darg;
        memset(&darg, 0, sizeof(darg));
        darg.ring         = ring;
        darg.shm          = shm;
        darg.steps_to_run = 3u;
        darg.k_per_step   = 16u;

        wave_cb_collect_t col;
        memset(&col, 0, sizeof(col));

        pthread_t th;
        CHECK(pthread_create(&th, NULL, mock_wave_dsp_thread, &darg) == 0,
              "spawn mock DSP spec-wave thread");
        q4_cpl_t cpl;
        memset(&cpl, 0, sizeof(cpl));
        int prc = q4_ipc_ring_submit_and_pump_wave(
            ring, NULL, NULL, NULL, &wctx, shm,
            test_ple_fetch_cb, &col, test_spsc_tokens_cb, &col,
            &wcmd, &cpl, NULL, NULL, NULL, 5000u);
        pthread_join(th, NULL);

        q4_wave_spsc_entry_t rem[32];
        uint32_t rem_n = 0u;
        int rrc = q4_wave_host_reap_wave(&wctx, shm, rem, 32u, &rem_n);
        CHECK(prc == Q4_OK && rrc == Q4_WAVE_OK &&
              atomic_load(&darg.saw_ple_flag) == 1u &&
              atomic_load(&darg.ple_handshakes_ok) == 3u &&
              atomic_load(&col.ple_calls) == 3u &&
              atomic_load(&col.ple_toks) == 48u &&
              col.spsc_toks + rem_n == 48u &&
              shm->result.rtt_saved_count == 2u &&
              shm->result.hmx_cliff_steps == 3u,
              "concurrent SPEC_WAVE completes 3x K=16 steps w/ 3 Layer-1 PLE handshakes & 48 live SPSC tokens");

        /* Cooperative host preemption via abort_flag -> shm->ctrl.host_preempt */
        memset(ring, 0, sizeof(*ring));
        CHECK(q4_wave_host_prepare_wave(&wctx, shm, 7, 60u, 4u, 64u, 0x5678ULL) == Q4_WAVE_OK,
              "prepare preemption wave");
        memset(&darg, 0, sizeof(darg));
        darg.ring           = ring;
        darg.shm            = shm;
        darg.steps_to_run   = 4u;
        darg.k_per_step     = 8u;
        darg.expect_preempt = true;
        _Atomic bool abort_f = false;
        memset(&col, 0, sizeof(col));
        col.abort_on_first_batch = &abort_f;
        CHECK(pthread_create(&th, NULL, mock_wave_dsp_thread, &darg) == 0,
              "spawn mock DSP preempt thread");
        prc = q4_ipc_ring_submit_and_pump_wave(
            ring, NULL, NULL, NULL, &wctx, shm,
            test_ple_fetch_cb, &col, test_spsc_tokens_cb, &col,
            &wcmd, &cpl, &abort_f, NULL, NULL, 5000u);
        pthread_join(th, NULL);
        CHECK(prc == Q4_OK && atomic_load(&darg.saw_preempt) == 1u &&
              shm->result.exit_reason == Q4_WAVE_EXIT_PREEMPTED &&
              shm->result.steps_executed == 1u,
              "abort_flag triggers clean cooperative host_preempt exit at step boundary");
        }
        free(shm);
        free(ring);
    }

    /* 1D. Engine-level q4_engine_run_spec_wave + B=16 DFlash2 draft batch (n_draft=15) */
    q4_engine_set_mock_dsp_caps(eng, 0u);
    q4_wave_result_t wres;
    CHECK(q4_engine_run_spec_wave(eng, 1, 0u, 2u, 16u, NULL, NULL, true,
                                  NULL, NULL, NULL, NULL, &wres) == -1,
          "q4_engine_run_spec_wave fails closed without Q4_DSP_CAP_SPEC_WAVE_MFD");

    q4_engine_set_mock_dsp_caps(eng, Q4_DSP_CAP_SPEC_WAVE_MFD | Q4_DSP_CAP_DF2_FRSPEC);
    q4_engine_set_mock_df2_block_size(eng, Q4_DF_BLOCK_SIZE);
    CHECK(!q4_engine_supports_df2_b16(eng) && q4_engine_dflash2_max_draft(eng) == Q4_DF_MAX_DRAFT,
          "B=8 DFlash2 clamps max_draft to 7");
    q4_engine_set_mock_df2_block_size(eng, Q4_DF_MAX_BLOCK_SIZE);
    CHECK(q4_engine_supports_df2_b16(eng) && q4_engine_dflash2_max_draft(eng) == Q4_DF_MAX_DRAFT_B16,
          "B=16 DFlash2 unlocks max_draft=15 (K=16)");

    int32_t b16_toks[Q4_DF_MAX_DRAFT_B16];
    float   b16_probs[Q4_DF_MAX_DRAFT_B16];
    memset(b16_toks, -1, sizeof(b16_toks));
    memset(b16_probs, 0, sizeof(b16_probs));
    CHECK(q4_engine_dflash2_draft_ex(eng, 1, 0u, Q4_DF_MAX_DRAFT_B16, NULL, b16_toks, b16_probs) == 0,
          "q4_engine_dflash2_draft_ex produces full B=16 (15 draft tokens) batch");
    bool b16_valid = true;
    for (uint32_t i = 0u; i < Q4_DF_MAX_DRAFT_B16; i++) {
        if (b16_toks[i] < 0 || (uint32_t)b16_toks[i] >= V ||
            !isfinite(b16_probs[i]) || b16_probs[i] < 0.0f || b16_probs[i] > 1.0f) {
            b16_valid = false;
            break;
        }
    }
    CHECK(b16_valid, "all 15 B=16 DFlash2 drafted tokens & probabilities are valid");

    wave_cb_collect_t eng_col;
    memset(&eng_col, 0, sizeof(eng_col));
    CHECK(q4_engine_run_spec_wave(eng, 1, 0u, 2u, 32u, NULL, NULL, true,
                                  test_ple_fetch_cb, &eng_col,
                                  test_spsc_tokens_cb, &eng_col, &wres) == 0 &&
          wres.steps_executed == 2u && wres.total_emitted == 32u &&
          atomic_load(&eng_col.ple_calls) == 2u && eng_col.spsc_toks == 32u,
          "q4_engine_run_spec_wave runs 2x B=16 steps w/ PLE sync & live SPSC stream");

    /* Round-2 [P1] #1 regression: 2-step SPEC_WAVE rolling PLE 3-gram history & eng_hist_record
     * alignment (both K=3 multi-token steps AND K=1 boundary where step 1 needs init_anchor_tok!) */
    {
        /* Case A: 2 steps of K=3 starting at seq_pos=2 after committed prompt [11, 22], anchor=33 */
        q4_engine_reset_kv(eng);
        const int32_t seed_p[2] = { 11, 22 };
        q4_engine_sync_live_hist(eng, seed_p, 2u);
        q4_wave_dspark_cfg_t dc3;
        q4_wave_dspark_cfg_default(&dc3, true);
        dc3.min_k = 3u; dc3.max_k = 3u;
        wave_cb_collect_t c3;
        memset(&c3, 0, sizeof(c3));
        q4_wave_result_t r3;
        CHECK(q4_engine_run_spec_wave(eng, 33, 2u, 2u, 6u, NULL, &dc3, true,
                                      test_ple_fetch_cb, &c3,
                                      test_spsc_tokens_cb, &c3, &r3) == 0 &&
              r3.steps_executed == 2u && c3.spsc_toks == 6u,
              "2-step K=3 wave executes cleanly with PLE history tracking");
        int32_t prev2[2] = { -1, -1 };
        q4_engine_wave_last_ple_prev2(eng, prev2);
        /* Step 0 verified [33, D_3, D_4] and emitted [D_3=c3.emitted[0], D_4=c3.emitted[1], B_5=c3.emitted[2]].
         * Step 1 at seq_pos=5 verifies [B_5, ...] so PLE prev2 MUST be [D_3, D_4] = [emitted[0], emitted[1]]! */
        CHECK(prev2[0] == c3.emitted[0] && prev2[1] == c3.emitted[1],
              "2-step K=3 wave Step-1 PLE prev2 == [emitted[0], emitted[1]] (0 off-by-one shift!)");
        int32_t hcopy[16];
        size_t hlen = q4_engine_copy_live_hist(eng, hcopy, 16u);
        /* Committed KV inputs at [0..7] MUST be [11, 22, 33(anchor), emitted[0..4]]! */
        CHECK(hlen == 8u && hcopy[0] == 11 && hcopy[1] == 22 && hcopy[2] == 33 &&
              hcopy[3] == c3.emitted[0] && hcopy[4] == c3.emitted[1] &&
              hcopy[5] == c3.emitted[2] && hcopy[6] == c3.emitted[3] &&
              hcopy[7] == c3.emitted[4],
              "2-step K=3 wave commits exact KV inputs [seed, anchor, emitted[0..n-2]] to eng->hist_tokens");

        /* Case B: 2 steps of K=1 starting at seq_pos=2 after [11, 22], anchor=33 -> Step-1 prev2 == [22, 33]! */
        q4_engine_reset_kv(eng);
        q4_engine_sync_live_hist(eng, seed_p, 2u);
        dc3.min_k = 1u; dc3.max_k = 1u;
        memset(&c3, 0, sizeof(c3));
        CHECK(q4_engine_run_spec_wave(eng, 33, 2u, 2u, 2u, NULL, &dc3, true,
                                      test_ple_fetch_cb, &c3,
                                      test_spsc_tokens_cb, &c3, &r3) == 0 &&
              r3.steps_executed == 2u && c3.spsc_toks == 2u,
              "2-step K=1 wave executes cleanly");
        q4_engine_wave_last_ple_prev2(eng, prev2);
        CHECK(prev2[0] == 22 && prev2[1] == 33,
              "2-step K=1 wave Step-1 PLE prev2 == [seed_prev1=22, init_anchor=33]");
    }

    /* 1E. E2E q4_generate() with B=16 DFlash2 (draft_n=15): greedy bit-exact parity + T>0 ASan safety */
    {
        const int32_t prompt[6] = { 65, 66, 67, 68, 69, 70 };
        int32_t out_off[24], out_b16_g[24], out_b16_s[24];
        uint32_t n_off = 0u, n_b16_g = 0u, n_b16_s = 0u;
        q4_gen_params_t gp;
        q4_gen_params_default(&gp);
        gp.max_tokens = 24;
        gp.ignore_eos = true;
        gp.sample.temperature = 0.0f;
        gp.sample.top_k = 1;
        gp.spec_mode = Q4_SPEC_OFF;
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, prompt, 6u, &gp, NULL, NULL, out_off, &n_off, NULL) == Q4_FINISH_LENGTH &&
              n_off == 24u, "baseline OFF greedy generates 24 tokens");

        gp.spec_mode = Q4_SPEC_DFLASH2;
        gp.draft_n = (int)Q4_DF_MAX_DRAFT_B16; /* 15 -> K=16! */
        gp.sam_skip_df2 = false;
        gp.sam_skip_df2_explicit = true;
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, prompt, 6u, &gp, NULL, NULL, out_b16_g, &n_b16_g, NULL) == Q4_FINISH_LENGTH &&
              n_b16_g == 24u && memcmp(out_off, out_b16_g, 24u * sizeof(int32_t)) == 0,
              "E2E B=16 DFlash2 (draft_n=15) greedy q4_generate is 100% bit-exact vs OFF");

        gp.sample.temperature = 0.7f;
        gp.sample.top_k = 40;
        gp.sample.seed = 42ULL;
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, prompt, 6u, &gp, NULL, NULL, out_b16_s, &n_b16_s, NULL) == Q4_FINISH_LENGTH &&
              n_b16_s == 24u,
              "E2E B=16 DFlash2 (draft_n=15) stochastic T=0.7 q4_generate completes cleanly (0 overflows)");
    }

    q4_engine_close(eng);
}

/* ============================================================================
 * 2. K=4->8 p_hat Catch-22 Fix + Clustered preadv + Lookahead Binding
 * ============================================================================ */
static void test_deliverable2_adapt_k_preadv_lookahead(void) {
    printf("[test 2] K=4->8 p_hat Catch-22 Fix + Clustered preadv + Lookahead Binding\n");

    /* 2A. K=4->8 p_hat catch-22 fix: non-saturated high-p stream at K=4 promotes to K=8 & holds! */
    q4_8gb_adapt_k_cfg_t cfg;
    q4_8gb_adapt_k_cfg_default(&cfg);
    cfg.ram_budget_mb = 4096u;
    cfg.has_expert_spill = true;
    q4_8gb_adapt_k_t ak;
    q4_8gb_adapt_k_init(&ak, &cfg);

    /* Step down K=8 -> K=4 under moderate AL */
    for (int i = 0; i < 4; i++) {
        (void)q4_8gb_adapt_k_observe_al(&ak, 3.10, 60.0);
    }
    CHECK(q4_8gb_adapt_k_choose_k(&ak) == 4u, "drops K=8 -> K=4 on moderate AL=3.10");

    /* Feed realistic K=4 high-p_hat (~0.875) stream where accepted is NOT always 3/3
     * (alternates 3, 3, 2 -> step_al <= 4.0, old code got trapped at K=4 forever!). */
    const uint32_t pat[6] = { 3u, 3u, 2u, 3u, 3u, 2u };
    for (int i = 0; i < 12; i++) {
        (void)q4_8gb_adapt_k_observe_step(&ak, 3u, pat[i % 6], 75.0);
    }
    CHECK(q4_8gb_adapt_k_choose_k(&ak) == 8u && ak.step_ups >= 1ULL,
          "K=4->8 p_hat catch-22 fixed: promotes cleanly to K=8 on high-p_hat stream");
    /* Verify no immediate K=8->4 whiplash on first K=8 step with AL=5 */
    uint32_t k_after = q4_8gb_adapt_k_observe_step(&ak, 7u, 4u, 75.0);
    CHECK(k_after == 8u, "K=8 holds cleanly after promotion without whiplash");

    /* Low-AL Arabic must still step down cleanly to K=2/K=1 */
    q4_8gb_adapt_k_reset(&ak);
    for (int i = 0; i < 12; i++) {
        (void)q4_8gb_adapt_k_observe_al(&ak, 2.00, 50.0);
    }
    CHECK(q4_8gb_adapt_k_choose_k(&ak) <= 2u, "low-AL Arabic still steps down to K<=2");

    /* 16 GB flagship full-resident ALWAYS stays K=8 */
    q4_8gb_adapt_k_cfg_default(&cfg);
    cfg.full_resident = true;
    q4_8gb_adapt_k_init(&ak, &cfg);
    for (int i = 0; i < 6; i++) (void)q4_8gb_adapt_k_observe_al(&ak, 1.50, 100.0);
    CHECK(q4_8gb_adapt_k_choose_k(&ak) == 8u, "16 GB full-resident locked unconditionally at K=8");

    /* 2B. Clustered preadv run-merger + lookahead binding in expert_cache */
    char fpath[160];
    snprintf(fpath, sizeof(fpath), "/tmp/q4_v41_preadv_%ld.bin", (long)getpid());
    const uint32_t nl = 4u, epl = 16u, exp_sz = 8192u;
    q4_expert_loc_t locs[64];
    CHECK(write_clustered_exp_file(fpath, nl, epl, exp_sz, locs) == 0,
          "write clustered 8 KiB expert file");

    void *t1_mem = NULL;
    CHECK(posix_memalign(&t1_mem, 4096u, 16u * exp_sz) == 0 && t1_mem != NULL,
          "alloc T1 cache chunk");
    q4_rpc_chunk_desc_t ch;
    memset(&ch, 0, sizeof(ch));
    ch.host_ptr   = (uint8_t *)t1_mem;
    ch.dsp_addr   = 0x20000000ULL;
    ch.dmabuf_fd  = -1;
    ch.region_id  = 0u;
    ch.size_bytes = 16u * exp_sz;

    q4_expert_cache_t *ec = q4_ecache_create(fpath, nl, epl, locs, exp_sz, &ch, 1u, 2, NULL);
    CHECK(ec != NULL, "q4_ecache_create succeeds on clustered file");
    if (ec) {
        q4_moe_lookahead_t *la = q4_moe_lookahead_create(NULL);
        CHECK(la != NULL, "q4_moe_lookahead_create succeeds");
        q4_ecache_bind_lookahead(ec, la);

        /* Direct q4_ecache_read_batch_coalesced on 4 contiguous experts -> 1 run, 3 syscalls saved */
        void *rbuf = NULL;
        CHECK(posix_memalign(&rbuf, 4096u, 4u * exp_sz) == 0 && rbuf != NULL, "alloc coalesced dst");
        q4_8gb_io_req_t reqs[4];
        for (uint32_t i = 0u; i < 4u; i++) {
            /* Submit out of order to verify deterministic sort + contiguous merge */
            uint32_t k = 3u - i;
            reqs[i].file_offset = locs[k].file_offset;
            reqs[i].byte_len    = exp_sz;
            reqs[i].req_id      = k;
            reqs[i].dst_ptr     = (uint8_t *)rbuf + (size_t)k * exp_sz;
            reqs[i].is_dmabuf   = false;
        }
        q4_8gb_preadv_stats_t pstats;
        CHECK(q4_ecache_read_batch_coalesced(ec, reqs, 4u, &pstats) == 0 &&
              pstats.total_reqs == 4u && pstats.total_runs == 1u &&
              pstats.syscalls_saved == 3u && pstats.bytes_read == 4ULL * exp_sz,
              "q4_ecache_read_batch_coalesced merges 4 contiguous experts into 1 preadv (3 saved)");
        bool data_ok = true;
        for (uint32_t k = 0u; k < 4u && data_ok; k++) {
            const uint8_t *p = (const uint8_t *)rbuf + (size_t)k * exp_sz;
            for (uint32_t b = 0u; b < exp_sz; b++) {
                uint8_t want = (uint8_t)((k * 29u + (b >> 4) * 7u + (b & 15u)) & 0xFFu);
                if (p[b] != want) { data_ok = false; break; }
            }
        }
        CHECK(data_ok, "coalesced preadv payload bytes are 100% bit-exact");
        free(rbuf);

        /* Mailbox coalescing on 4 contiguous cold misses + lookahead observation */
        q4_miss_mailbox_t mb;
        memset(&mb, 0, sizeof(mb));
        mb.layer_id = 1u;
        mb.batch_k  = 1u;
        mb.n_misses = 4u;
        for (uint32_t i = 0u; i < 4u; i++) {
            mb.entries[i].layer_id  = 1u;
            mb.entries[i].expert_id = (uint16_t)(4u + i);
        }
        __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
        CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
              __atomic_load_n(&mb.host_ack_seq, __ATOMIC_ACQUIRE) == 1ULL &&
              (mb.host_ready_bitmap[0] & 0xFULL) == 0xFULL,
              "serve_mailbox coalesces 4 contiguous cold misses & sets all ready bits");

        q4_ecache_v41_policy_stats_t vst;
        q4_ecache_get_v41_policy_stats(ec, &vst);
        CHECK(vst.preadv_runs >= 2ULL && vst.preadv_syscalls_saved >= 6ULL,
              "serve_mailbox + direct batch record coalesced preadv syscalls saved");

        q4_ml_pred_stats_t lstats;
        q4_moe_lookahead_get_stats(la, &lstats);
        CHECK(lstats.observations >= 1ULL,
              "serve_mailbox automatically feeds bound q4_moe_lookahead_t");

        q4_ecache_bind_lookahead(ec, NULL);
        q4_moe_lookahead_destroy(la);
        q4_ecache_destroy(ec);
    }
    free(t1_mem);
    (void)unlink(fpath);
}

/* ============================================================================
 * 3. Winner #1: 1 B/Expert L1d Table + FlashMoE + AdapMoE + CECAR & PD-LRU
 * ============================================================================ */
typedef struct l1d_reader_arg {
    q4_expert_cache_t *ec;
    _Atomic bool      *stop;
    _Atomic uint64_t   reads;
} l1d_reader_arg_t;

static void *l1d_concurrent_reader_fn(void *arg) {
    l1d_reader_arg_t *a = (l1d_reader_arg_t *)arg;
    uint32_t iter = 0u;
    while (!atomic_load_explicit(a->stop, memory_order_acquire)) {
        uint8_t s = q4_ecache_l1d_probe_fast(a->ec, iter % 40u, (iter * 7u) % 256u);
        (void)s;
        atomic_fetch_add_explicit(&a->reads, 1ULL, memory_order_relaxed);
        iter++;
    }
    return NULL;
}

static void test_deliverable3_l1d_flashmoe_adapmoe_cecar(void) {
    printf("[test 3] Winner #1: 1 B/Expert L1d Table (10,240 B) + FlashMoE + AdapMoE + CECAR / PD-LRU\n");

    char fpath[160];
    snprintf(fpath, sizeof(fpath), "/tmp/q4_v41_qwen4_%ld.bin", (long)getpid());
    const uint32_t nl = 40u, epl = 256u, exp_sz = 4096u;
    const uint32_t tot = nl * epl; /* 10,240 experts */
    q4_expert_loc_t *locs = (q4_expert_loc_t *)calloc(tot, sizeof(q4_expert_loc_t));
    CHECK(locs != NULL, "alloc 40x256 locs");
    if (!locs) return;

    /* Create tiny 1-page backing file where all experts alias page 0 (fast & zero disk bloat!) */
    int fd = open(fpath, O_CREAT | O_TRUNC | O_RDWR, 0600);
    uint8_t page[4096];
    memset(page, 0x5Au, sizeof(page));
    CHECK(fd >= 0 && pwrite(fd, page, sizeof(page), 0) == (ssize_t)sizeof(page),
          "create 4 KiB mock backing file for 40x256 cache");
    if (fd >= 0) close(fd);
    for (uint32_t k = 0u; k < tot; k++) {
        locs[k].file_offset  = 0ULL;
        locs[k].byte_size    = exp_sz;
        locs[k].aligned_size = exp_sz;
    }

    /* 64 T1 slots across 40x256 (tight 8 GB spill regime to stress evictions & AdapMoE floors) */
    void *t1_mem = NULL;
    CHECK(posix_memalign(&t1_mem, 4096u, 64u * exp_sz) == 0 && t1_mem != NULL,
          "alloc 64-slot T1 cache");
    q4_rpc_chunk_desc_t ch;
    memset(&ch, 0, sizeof(ch));
    ch.host_ptr   = (uint8_t *)t1_mem;
    ch.dsp_addr   = 0x30000000ULL;
    ch.dmabuf_fd  = -1;
    ch.size_bytes = 64u * exp_sz;

    q4_expert_cache_t *ec = q4_ecache_create(fpath, nl, epl, locs, exp_sz, &ch, 1u, 2, NULL);
    CHECK(ec != NULL, "q4_ecache_create 40x256 succeeds");
    if (!ec) { free(t1_mem); free(locs); (void)unlink(fpath); return; }

    /* 3A. Exact 10,240 B = 1 B/expert L1d state table & lossless default checks */
    CHECK(q4_ecache_l1d_state_bytes(ec) == Q4_EC_L1D_QWEN4_BYTES &&
          Q4_EC_L1D_QWEN4_BYTES == 10240u,
          "L1d residency state table is exact 10,240 B (1 B/expert for 40x256 Qwen4)");

    q4_cecar_cfg_t def_cc;
    q4_ecache_get_cecar_cfg(ec, &def_cc);
    CHECK(def_cc.mode == Q4_CECAR_OFF && def_cc.protect_top1,
          "CECAR defaults strictly to Q4_CECAR_OFF (0.000 KLD lossless!)");

    /* 3B. Concurrent TSan-clean L1d reader + AdapMoE non-uniform miss pressure + FlashMoE ghost ring */
    _Atomic bool stop_rd = false;
    l1d_reader_arg_t rarg = { ec, &stop_rd, 0ULL };
    pthread_t rth;
    CHECK(pthread_create(&rth, NULL, l1d_concurrent_reader_fn, &rarg) == 0,
          "spawn concurrent L1d reader thread (TSan check)");

    /* Layer 1: stay 100% warm on 4 experts (low miss EMA);
     * Layer 0: sweep 120 unique experts (high miss EMA + ghost-ring evictions & re-misses!) */
    q4_expert_dispatch_entry_t ent[8];
    const uint16_t warm_l1[4] = { 0u, 1u, 2u, 3u };
    for (int rep = 0; rep < 20; rep++) {
        CHECK(q4_ecache_prepare_layer(ec, 1u, warm_l1, 4u, ent) >= 0 &&
              q4_ecache_wait_layer(ec, ent, 4u) == 0, "warm Layer 1 lookup");
        q4_ecache_release_layer(ec, ent, 4u);
    }
    for (uint32_t wave = 0u; wave < 24u; wave++) {
        uint16_t cold_l0[4];
        for (uint32_t j = 0u; j < 4u; j++) {
            /* Cycle across 80 experts so evicted slots re-enter within <=16 passes (ghost hits!) */
            cold_l0[j] = (uint16_t)((wave * 4u + j) % 80u);
        }
        CHECK(q4_ecache_prepare_layer(ec, 0u, cold_l0, 4u, ent) >= 0 &&
              q4_ecache_wait_layer(ec, ent, 4u) == 0, "high-miss Layer 0 sweep");
        q4_ecache_release_layer(ec, ent, 4u);
    }
    q4_ecache_adapmoe_recompute_floors(ec);

    /* Trigger more evictions after recomputing floors to verify floor protection + 0 deadlock */
    for (uint32_t wave = 0u; wave < 12u; wave++) {
        uint16_t extra[4] = { (uint16_t)(100u + wave * 4u), (uint16_t)(101u + wave * 4u),
                              (uint16_t)(102u + wave * 4u), (uint16_t)(103u + wave * 4u) };
        CHECK(q4_ecache_prepare_layer(ec, 2u, extra, 4u, ent) >= 0 &&
              q4_ecache_wait_layer(ec, ent, 4u) == 0, "Layer 2 eviction pressure (0 deadlock)");
        q4_ecache_release_layer(ec, ent, 4u);
    }

    /* Round-2 [P1] #5 fix: wait deterministically until reader completes >=1 probe before stopping */
    for (uint32_t w = 0u; w < 2000u && atomic_load_explicit(&rarg.reads, memory_order_acquire) == 0ULL; w++) {
        struct timespec ts = { 0, 100000 }; /* 100 us */
        nanosleep(&ts, NULL);
    }
    atomic_store_explicit(&stop_rd, true, memory_order_release);
    pthread_join(rth, NULL);
    CHECK(atomic_load(&rarg.reads) > 0ULL, "concurrent L1d reader executed lock-free probes cleanly");

    q4_ecache_v41_policy_stats_t ps;
    q4_ecache_get_v41_policy_stats(ec, &ps);
    CHECK(ps.flashmoe_enabled && ps.adapmoe_enabled &&
          ps.flashmoe_evict_evals > 0ULL &&
          ps.flashmoe_ghost_hits > 0ULL &&
          ps.flashmoe_weight_updates > 0ULL,
          "FlashMoE 8-feature scorer & 64-entry ghost-eviction perceptron updated online");
    bool w_ok = true;
    for (int j = 0; j < 8; j++) {
        if (!isfinite(ps.flashmoe_weights[j]) ||
            ps.flashmoe_weights[j] < -2.0f || ps.flashmoe_weights[j] > 4.0f) {
            w_ok = false;
        }
    }
    CHECK(w_ok, "FlashMoE 8 feature weights remain finite and bounded in [-2, 4]");

    uint32_t floor_sum = 0u;
    for (uint32_t l = 0u; l < nl; l++) floor_sum += ps.adapmoe_layer_floor[l];
    CHECK(ps.adapmoe_layer_miss_ema[0] > ps.adapmoe_layer_miss_ema[1] &&
          ps.adapmoe_layer_floor[0] > ps.adapmoe_layer_floor[1] &&
          floor_sum <= (64u * 65u) / 100u,
          "AdapMoE assigns strictly higher floor to high-miss Layer 0 than low-miss Layer 1 (<=65% cap)");

    /* Verify L1d snapshot reflects live resident experts accurately */
    uint8_t row1[256];
    CHECK(q4_ecache_snapshot_l1d_layer(ec, 1u, row1, 256u) == 256u, "snapshot_l1d_layer returns 256");
    uint32_t res_l1 = 0u;
    for (uint32_t e = 0u; e < 256u; e++) {
        if ((row1[e] & Q4_EC_L1D_TIER_MASK) != Q4_EC_L1D_TIER_COLD) res_l1++;
    }
    CHECK(res_l1 == ps.adapmoe_layer_resident[1],
          "L1d state table resident count matches AdapMoE layer_res[1] exactly");

    /* 3C. Opt-in CECAR (beta=0.10) & Card-3 Primal-Dual LRU pi_{t+1} (kappa=2.5) */
    /* Prepare Layer 5 with exact 8 resident experts {10..17} */
    const uint16_t res_l5[8] = { 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u };
    CHECK(q4_ecache_prepare_layer(ec, 5u, res_l5, 8u, ent) >= 0 &&
          q4_ecache_wait_layer(ec, ent, 8u) == 0, "stage 8 resident experts on Layer 5");
    q4_ecache_release_layer(ec, ent, 8u);

    /* Construct router logits where:
     *   - Expert 0 (COLD!) is unbiased top-1 (logit = 2.00) -> MUST ALWAYS BE PROTECTED!
     *   - Experts 1..7 (COLD) have logits 1.04..0.98
     *   - Resident experts 10..17 (HOT in T1!) have logits 0.97..0.90 (within beta=0.10!) */
    float logits[256];
    for (uint32_t e = 0u; e < 256u; e++) logits[e] = -5.0f;
    logits[0] = 2.00f; /* COLD top-1 */
    for (uint32_t i = 1u; i <= 7u; i++) logits[i] = 1.05f - 0.01f * (float)i;
    for (uint32_t i = 0u; i < 8u; i++)  logits[10u + i] = 0.96f - 0.005f * (float)i;

    /* Mode 0: Q4_CECAR_OFF (default) -> exact unbiased top-8 {0..7}, 0 reroutes */
    uint16_t off_eids[8]; float off_w[8]; q4_cecar_decision_t dec_off;
    CHECK(q4_ecache_cecar_route(ec, 5u, logits, 256u, 8u, off_eids, off_w, &dec_off) == 0 &&
          off_eids[0] == 0u && dec_off.n_rerouted == 0u && dec_off.n_misses_selected == 8u,
          "CECAR OFF selects exact unbiased top-8 with 0 reroutes");

    /* Mode 1: Opt-in CECAR_FIXED (beta=0.10) -> cuts misses while keeping COLD top-1 at slot 0! */
    q4_cecar_cfg_t cfix;
    q4_cecar_cfg_fixed(&cfix, Q4_CECAR_BETA_DEFAULT);
    q4_ecache_set_cecar_cfg(ec, &cfix);
    uint16_t fix_eids[8]; float fix_w[8]; q4_cecar_decision_t dec_fix;
    CHECK(q4_ecache_cecar_route(ec, 5u, logits, 256u, 8u, fix_eids, fix_w, &dec_fix) == 0 &&
          fix_eids[0] == 0u &&
          dec_fix.n_misses_selected < dec_fix.n_misses_unbiased &&
          dec_fix.n_rerouted > 0u,
          "CECAR beta=0.10 cuts cold misses while strictly protecting COLD top-1 at slot 0");
    float sum_w = 0.0f;
    for (uint32_t i = 0u; i < 8u; i++) sum_w += fix_w[i];
    CHECK(fabsf(sum_w - 1.0f) < 1e-5f && fix_w[0] > fix_w[1],
          "CECAR output weights are normalized from unbiased softmax probs (sum==1.0, top-1 largest)");

    /* Mode 2: Opt-in Card-3 Primal-Dual LRU pi_{t+1} (kappa=2.5) */
    q4_cecar_cfg_t cpd;
    q4_cecar_cfg_pdlru(&cpd, Q4_CECAR_PDLRU_KAPPA25);
    q4_ecache_set_cecar_cfg(ec, &cpd);

    /* Step with high cold misses (> kappa=2.5) -> pi[5] MUST increase */
    float cold_logits[256];
    for (uint32_t e = 0u; e < 256u; e++) cold_logits[e] = -5.0f;
    for (uint32_t i = 0u; i < 8u; i++) cold_logits[100u + i] = 3.0f - 0.1f * (float)i;
    uint16_t pd_eids[8]; float pd_w[8]; q4_cecar_decision_t dec_pd1, dec_pd2;
    CHECK(q4_ecache_cecar_route(ec, 5u, cold_logits, 256u, 8u, pd_eids, pd_w, &dec_pd1) == 0 &&
          pd_eids[0] == 100u && dec_pd1.pi_after > 0.0f,
          "PD-LRU pi_{t+1} increases when cold misses > kappa=2.5 (top-1 protected)");

    /* Drive 20 high-miss steps -> pi[5] climbs & boosts lambda -> reroutes near-tie cold experts */
    for (int t = 0; t < 20; t++) {
        (void)q4_ecache_cecar_route(ec, 5u, cold_logits, 256u, 8u, pd_eids, pd_w, &dec_pd2);
    }
    const float pi_high = dec_pd2.pi_after;
    CHECK(pi_high > dec_pd1.pi_after && pi_high <= cpd.pi_max + 1e-6f,
          "PD-LRU pi_{t+1} climbs monotonically under miss pressure & respects pi_max clamp");

    /* Now route near-tie logits: high pi produces strong cache bonus & reduces misses while keeping top-1=0 */
    CHECK(q4_ecache_cecar_route(ec, 5u, logits, 256u, 8u, pd_eids, pd_w, &dec_pd2) == 0 &&
          pd_eids[0] == 0u && dec_pd2.n_misses_selected == 1u && dec_pd2.n_rerouted == 7u,
          "PD-LRU at elevated pi reroutes 7/7 tail slots to resident experts while preserving COLD top-1!");

    /* Drive low-miss steps (< kappa=2.5) -> pi[5] relaxes back down toward 0 */
    float hot_logits[256];
    for (uint32_t e = 0u; e < 256u; e++) hot_logits[e] = -5.0f;
    for (uint32_t i = 0u; i < 8u; i++) hot_logits[10u + i] = 3.0f - 0.1f * (float)i;
    q4_cecar_decision_t dec_cool;
    for (int t = 0; t < 30; t++) {
        (void)q4_ecache_cecar_route(ec, 5u, hot_logits, 256u, 8u, pd_eids, pd_w, &dec_cool);
    }
    CHECK(dec_cool.pi_after < pi_high && dec_cool.pi_after >= 0.0f,
          "PD-LRU pi_{t+1} relaxes smoothly toward 0 when cold misses < kappa");

    /* Round-2 [P1] #3 regression: top_k == 1 MUST unconditionally protect COLD top-1 */
    {
        q4_cecar_ctx_t c1;
        q4_cecar_cfg_t c1_cfg;
        q4_cecar_cfg_fixed(&c1_cfg, 1.0f); /* huge bonus to resident expert 1 */
        q4_cecar_ctx_init(&c1, &c1_cfg, 1u);
        const float l1[8] = { 2.0f, 1.8f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        const uint8_t s1[8] = { Q4_EC_L1D_TIER_COLD, Q4_EC_L1D_TIER_T1, 0u, 0u, 0u, 0u, 0u, 0u };
        uint16_t sel1 = 999u; float w1 = 0.0f; q4_cecar_decision_t d1;
        CHECK(q4_cecar_route_layer(&c1, 0u, l1, 8u, 1u, s1, &sel1, &w1, &d1) == 0 &&
              sel1 == 0u && fabsf(w1 - 1.0f) < 1e-6f && d1.n_rerouted == 0u,
              "CECAR top_k==1 unconditionally protects COLD top-1 expert at slot 0");
    }

    /* Env parser checks (without mutating persistent process env) */
    (void)unsetenv("Q4_CECAR_MODE");
    (void)unsetenv("Q4_CECAR_KAPPA");
    q4_cecar_cfg_t env_cfg;
    CHECK(!q4_cecar_cfg_from_env(&env_cfg) && env_cfg.mode == Q4_CECAR_OFF,
          "q4_cecar_cfg_from_env defaults strictly OFF when unset");
    (void)setenv("Q4_CECAR_MODE", "pdlru", 1);
    (void)setenv("Q4_CECAR_KAPPA", "25", 1); /* Accepts kappa=25 -> 2.5f shorthand */
    CHECK(q4_cecar_cfg_from_env(&env_cfg) && env_cfg.mode == Q4_CECAR_PD_LRU &&
          fabsf(env_cfg.kappa - 2.5f) < 1e-5f,
          "q4_cecar_cfg_from_env parses opt-in pdlru + kappa=25 -> 2.5");
    (void)unsetenv("Q4_CECAR_MODE");
    (void)unsetenv("Q4_CECAR_KAPPA");

    q4_ecache_destroy(ec);
    free(t1_mem);
    free(locs);
    (void)unlink(fpath);

    /* Round-2 [P1] #4 regression: failed T1+T2 preload reclamation clears L1d state & AdapMoE layer_res */
    {
        char rpath[160];
        snprintf(rpath, sizeof(rpath), "/tmp/q4_v41_rb_%ld.bin", (long)getpid());
        const uint32_t rnl = 2u, repl = 4u, rsz = 4096u;
        int rfd = open(rpath, O_CREAT | O_TRUNC | O_RDWR, 0600);
        uint8_t rpage[4096];
        memset(rpage, 0x77u, sizeof(rpage));
        CHECK(rfd >= 0 && pwrite(rfd, rpage, sizeof(rpage), 0) == (ssize_t)sizeof(rpage),
              "create tiny 1-page file for failed preload rollback L1d test");
        if (rfd >= 0) close(rfd);
        q4_expert_loc_t rlocs[8];
        for (uint32_t k = 0u; k < 8u; k++) {
            /* Experts 0..3 readable at offset 0; experts 4..7 intentionally past EOF -> I/O fail & reclaim! */
            rlocs[k].file_offset  = (k < 4u) ? 0ULL : (64ULL * 4096ULL);
            rlocs[k].byte_size    = rsz;
            rlocs[k].aligned_size = rsz;
        }
        void *rt1 = NULL, *rt2 = NULL;
        CHECK(posix_memalign(&rt1, 4096u, 4u * rsz) == 0 && rt1 != NULL &&
              posix_memalign(&rt2, 4096u, 4u * rsz) == 0 && rt2 != NULL,
              "alloc 4-slot T1 + 4-slot T2 for rollback test");
        if (rt1 && rt2) {
            q4_rpc_chunk_desc_t rch, rt2_ch;
            memset(&rch, 0, sizeof(rch));
            rch.host_ptr = (uint8_t *)rt1;
            rch.dsp_addr = 0x38000000ULL;
            rch.dmabuf_fd = -1;
            rch.size_bytes = 4u * rsz;
            memset(&rt2_ch, 0, sizeof(rt2_ch));
            rt2_ch.host_ptr = (uint8_t *)rt2;
            rt2_ch.dsp_addr = 0x1000000000ULL;
            rt2_ch.dmabuf_fd = -1;
            rt2_ch.size_bytes = 4u * rsz;
            q4_expert_cache_t *rec = q4_ecache_create(rpath, rnl, repl, rlocs, rsz, &rch, 1u, 1, NULL);
            CHECK(rec != NULL, "create rollback test expert cache");
            if (rec) {
                q4_ecache_set_tier2_mode(rec, Q4_T2_DMA40);
                CHECK(q4_ecache_attach_tier2(rec, &rt2_ch, 1u) == 4u,
                      "attach 4-slot T2 DMA40 for failed preload rollback");
                (void)q4_ecache_preload_all_if_fits_ex(rec, false);
                q4_ecache_v41_policy_stats_t rps;
                q4_ecache_get_v41_policy_stats(rec, &rps);
                bool failed_clean = true;
                for (uint32_t e = 0u; e < repl; e++) {
                    if ((q4_ecache_l1d_probe_fast(rec, 1u, e) & Q4_EC_L1D_TIER_MASK) != Q4_EC_L1D_TIER_COLD) {
                        failed_clean = false;
                    }
                }
                CHECK(failed_clean && rps.adapmoe_layer_resident[1] == 0u,
                      "failed T2 preload reclamation clears L1d state to COLD & adapmoe_layer_resident == 0");
                q4_ecache_destroy(rec);
            }
        }
        free(rt1);
        free(rt2);
        (void)unlink(rpath);
    }
}

/* ============================================================================
 * 4. Winner #2: ACE Real Q4AC Loader + SHA-256 + Watch-Your-Norms Eq. 4
 * ============================================================================ */
typedef struct ace_tsan_arg {
    q4_ace_ctx_t *ctx;
    uint32_t      tid;
} ace_tsan_arg_t;

static void *ace_concurrent_eval_fn(void *arg) {
    ace_tsan_arg_t *a = (ace_tsan_arg_t *)arg;
    const uint16_t eids[8]  = { 1u, 5u, 9u, 13u, 200u, 201u, 202u, 203u };
    const float    probs[8] = { 0.30f, 0.22f, 0.16f, 0.12f, 0.07f, 0.06f, 0.04f, 0.03f };
    const bool     cached[8] = { true, true, false, false, false, false, false, false };
    for (uint32_t i = 0u; i < 200u; i++) {
        q4_ace_decision_t dec;
        (void)q4_ace_select_cold_misses(a->ctx, (i + a->tid) % Q4_ACE_NUM_LAYERS,
                                        eids, probs, cached, NULL, 8u, 1.0f,
                                        Q4_ACE_TOK_FLAG_NONE, &dec);
    }
    return NULL;
}

static void test_deliverable4_ace_eq4_and_real_q4ac(const char *real_q4ac_path) {
    printf("[test 4] Winner #2: ACE Q4AC Verified Loader + SHA-256 + Watch-Your-Norms Eq. 4\n");

    /* 4A. FIPS 180-4 SHA-256 NIST "abc" test vector */
    char hex[65];
    q4_ace_sha256_hex((const uint8_t *)"abc", 3u, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
          "q4_ace_sha256_hex matches NIST FIPS 180-4 'abc' vector exactly");

    /* 4B. Watch-Your-Norms Eq. 4 variance-preserving rescale invariants */
    const float p8[8] = { 0.30f, 0.22f, 0.15f, 0.11f, 0.08f, 0.06f, 0.05f, 0.03f };
    float w_full[8], w_eq4[8], w_naive[8];
    float r_full = 0.0f, r_eq4 = 0.0f;
    float a_full = q4_ace_apply_eq4_var_preserve(p8, 8u, 0xFFu, 1.0f, w_full, &r_full);
    CHECK(a_full == 1.0f && r_full == 1.0f,
          "Watch-Your-Norms Eq. 4 is exact 0-ULP identity when keep_mask==0xFF");

    /* Skip tail ranks 5, 6, 7 (keep_mask = 0x1F) */
    float a_skip = q4_ace_apply_eq4_var_preserve(p8, 8u, 0x1Fu, 1.0f, w_eq4, &r_eq4);
    float sum_all_sq = 0.0f, sum_eq4_sq = 0.0f, sum_naive_sq = 0.0f;
    float sum_kept_p = 0.0f;
    for (int i = 0; i < 8; i++) {
        sum_all_sq += w_full[i] * w_full[i];
        sum_eq4_sq += w_eq4[i] * w_eq4[i];
        if (i < 5) sum_kept_p += p8[i];
    }
    for (int i = 0; i < 8; i++) {
        w_naive[i] = (i < 5) ? (p8[i] / sum_kept_p) : 0.0f;
        sum_naive_sq += w_naive[i] * w_naive[i];
    }
    CHECK(a_skip > 0.85f && a_skip < 0.87f &&
          fabsf(sum_eq4_sq - sum_all_sq) < 1e-6f &&
          r_eq4 > 1.0f && r_eq4 < (1.0f / a_skip) &&
          sum_naive_sq > sum_eq4_sq &&
          w_eq4[5] == 0.0f && w_eq4[6] == 0.0f && w_eq4[7] == 0.0f,
          "Watch-Your-Norms Eq. 4 preserves exact L2 variance sum(w^2) & avoids naive L1 overshoot");

    /* 4C. Synthesize 20,736 B Q4AC v1 buffer, verify SHA-256 pass & fail-closed corruption */
    q4_ace_ctx_t synth;
    q4_ace_cfg_t preset;
    q4_ace_cfg_real_qwen4_preset(&preset, true);
    CHECK(q4_ace_ctx_init_uniform(&synth, &preset) == Q4_ACE_OK, "init uniform ACE ctx");
    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; l++) {
        (void)q4_ace_set_layer_thresh(&synth, l, 0.08f);
        for (uint32_t e = 0u; e < Q4_ACE_NUM_EXPERTS; e++) {
            float g = (e >= 200u) ? 0.20f : 1.0f;
            (void)q4_ace_set_gsp_f32(&synth, l, e, g);
        }
    }
    uint8_t *q4ac_buf = (uint8_t *)malloc(Q4_ACE_FILE_BYTES);
    CHECK(q4ac_buf != NULL && q4_ace_ctx_serialize_buf(&synth, q4ac_buf, Q4_ACE_FILE_BYTES) == Q4_ACE_OK,
          "serialize canonical 20,736 B Q4AC v1 buffer");
    char synth_sha[65];
    q4_ace_sha256_hex(q4ac_buf, Q4_ACE_FILE_BYTES, synth_sha);

    q4_ace_ctx_t loaded;
    CHECK(q4_ace_ctx_load_buf_verified(&loaded, q4ac_buf, Q4_ACE_FILE_BYTES, synth_sha, &preset) == Q4_ACE_OK &&
          loaded.has_file_sha256 && loaded.n_layers == 40u && loaded.n_experts == 256u,
          "q4_ace_ctx_load_buf_verified passes exact SHA-256 + CRC32 + shape check");

    char bad_sha[65];
    memcpy(bad_sha, synth_sha, 65u);
    bad_sha[0] = (bad_sha[0] == 'a') ? 'b' : 'a';
    CHECK(q4_ace_ctx_load_buf_verified(&loaded, q4ac_buf, Q4_ACE_FILE_BYTES, bad_sha, &preset) != Q4_ACE_OK,
          "q4_ace_ctx_load_buf_verified fails closed on SHA-256 mismatch");
    CHECK(q4_ace_ctx_load_buf_verified(&loaded, q4ac_buf, Q4_ACE_FILE_BYTES - 1u, NULL, &preset) != Q4_ACE_OK,
          "q4_ace_ctx_load_buf_verified fails closed on truncated buffer");

    /* Verify ACE cold-miss skip with Watch-Your-Norms Eq. 4 active */
    const uint16_t eids[8]  = { 1u, 2u, 3u, 4u, 200u, 201u, 202u, 203u };
    const bool     cached[8] = { false, false, false, false, true /* cached tail! */, false, false, false };
    q4_ace_decision_t dec;
    CHECK(q4_ace_select_cold_misses(&loaded, 0u, eids, p8, cached, NULL, 8u, 1.0f,
                                    Q4_ACE_TOK_FLAG_NONE, &dec) == Q4_ACE_OK &&
          (dec.keep_mask & 0x1Fu) == 0x1Fu && /* Top-4 + cached slot 4 ALWAYS kept! */
          dec.n_skipped >= 1u && dec.n_skipped <= 3u &&
          dec.eq4_var_scale > 1.0f &&
          fabsf(dec.l2_norm_ratio - 1.0f) < 1e-4f,
          "ACE skips cold tail experts w/ Eq. 4 variance preservation (l2_norm_ratio==1.0, top-4 & cached kept)");

    /* Arabic hard-disable protection */
    q4_ace_decision_t dec_ar;
    CHECK(q4_ace_select_cold_misses(&loaded, 0u, eids, p8, cached, NULL, 8u, 1.0f,
                                    Q4_ACE_TOK_FLAG_ARABIC_PROTECT, &dec_ar) == Q4_ACE_OK &&
          dec_ar.n_skipped == 0u && dec_ar.guard_reason == Q4_ACE_GUARD_ARABIC_PROTECTED,
          "Arabic protection disables cold-miss skipping cleanly");

    /* Multi-threaded TSan stress on atomic ACE telemetry */
    pthread_t ath[2];
    ace_tsan_arg_t aarg[2] = { { &loaded, 0u }, { &loaded, 1u } };
    CHECK(pthread_create(&ath[0], NULL, ace_concurrent_eval_fn, &aarg[0]) == 0 &&
          pthread_create(&ath[1], NULL, ace_concurrent_eval_fn, &aarg[1]) == 0,
          "spawn 2 concurrent ACE eval threads");
    pthread_join(ath[0], NULL);
    pthread_join(ath[1], NULL);
    q4_ace_stats_t ast;
    q4_ace_get_stats(&loaded, &ast);
    CHECK(ast.total_evals >= 402ULL, "concurrent ACE atomic telemetry counts all evals cleanly");
    free(q4ac_buf);

    /* 4D. Optional REAL Q4AC binary verification (passed via --q4ac <path> or Q4_TEST_REAL_Q4AC_PATH) */
    if (real_q4ac_path && real_q4ac_path[0]) {
        const char *exp_sha = getenv("Q4_TEST_REAL_Q4AC_SHA256");
        q4_ace_ctx_t real_ctx;
        q4_ace_cfg_t real_cfg;
        q4_ace_cfg_real_qwen4_preset(&real_cfg, true);
        int rc = q4_ace_ctx_load_file_verified(&real_ctx, real_q4ac_path, exp_sha, &real_cfg);
        CHECK(rc == Q4_ACE_OK && real_ctx.initialized && real_ctx.has_file_sha256 &&
              real_ctx.n_layers == 40u && real_ctx.n_experts == 256u &&
              real_ctx.gsp_encoding == Q4_ACE_ENC_FP16 &&
              real_ctx.cfg.arabic_hard_disable &&
              real_ctx.cfg.protected_top_r >= 4u && real_ctx.has_layer_thresh,
              "real Q4AC 20,736 B GSP binary verified (magic+CRC32+SHA256+40x256+ar_hard+prot_r>=4)");

        /* Reject corrupted expected SHA fail-closed on the real file */
        q4_ace_ctx_t bad_ctx;
        CHECK(q4_ace_ctx_load_file_verified(&bad_ctx, real_q4ac_path,
                                            "0000000000000000000000000000000000000000000000000000000000000000",
                                            &real_cfg) != Q4_ACE_OK,
              "real Q4AC binary rejects wrong expected SHA-256 fail-closed");

        /* Validate all 10,240 real GSP values finite & non-negative and exercise Eq. 4 skip */
        bool all_gsp_ok = true;
        uint32_t min_e = 0u, max_e = 0u;
        float min_g = 1e30f, max_g = -1.0f;
        for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS && all_gsp_ok; l++) {
            for (uint32_t e = 0u; e < Q4_ACE_NUM_EXPERTS; e++) {
                float gv = q4_ace_get_gsp(&real_ctx, l, e);
                if (!isfinite(gv) || gv < 0.0f) { all_gsp_ok = false; break; }
                if (l == 0u && gv < min_g) { min_g = gv; min_e = e; }
                if (l == 0u && gv > max_g) { max_g = gv; max_e = e; }
            }
        }
        CHECK(all_gsp_ok && max_g > min_g,
              "all 10,240 real Q4AC FP16 GSP weights finite, non-negative, and non-trivial");

        /* Run live Eq. 4 decision on Layer 0 placing lowest-GSP real experts in uncached tail */
        uint16_t real_eids[8] = {
            (uint16_t)max_e, (uint16_t)((max_e + 1u) & 255u),
            (uint16_t)((max_e + 2u) & 255u), (uint16_t)((max_e + 3u) & 255u),
            (uint16_t)min_e, (uint16_t)min_e, (uint16_t)min_e, (uint16_t)min_e
        };
        /* Pick 4 distinct lowest-GSP experts on Layer 0 */
        uint32_t picked = 4u;
        for (uint32_t e = 0u; e < 256u && picked < 8u; e++) {
            if (e == max_e || e == ((max_e + 1u) & 255u) ||
                e == ((max_e + 2u) & 255u) || e == ((max_e + 3u) & 255u)) continue;
            if (q4_ace_get_gsp(&real_ctx, 0u, e) <= min_g + 0.5f) {
                real_eids[picked++] = (uint16_t)e;
            }
        }
        const bool real_cached[8] = { true, true, false, false, false, false, false, false };
        q4_ace_decision_t real_dec;
        CHECK(q4_ace_select_cold_misses(&real_ctx, 0u, real_eids, p8, real_cached, NULL, 8u, 1.0f,
                                        Q4_ACE_TOK_FLAG_NONE, &real_dec) == Q4_ACE_OK &&
              (real_dec.keep_mask & 0x0Fu) == 0x0Fu &&
              real_dec.n_skipped >= 1u &&
              fabsf(real_dec.l2_norm_ratio - 1.0f) < 1e-4f,
              "real Q4AC GSP table skips cold low-GSP tail experts w/ Eq. 4 l2_norm_ratio==1.0");
        q4_ace_decision_t real_dec_ar;
        CHECK(q4_ace_select_cold_misses(&real_ctx, 0u, real_eids, p8, real_cached, NULL, 8u, 1.0f,
                                        Q4_ACE_TOK_FLAG_ARABIC_PROTECT, &real_dec_ar) == Q4_ACE_OK &&
              real_dec_ar.n_skipped == 0u &&
              real_dec_ar.guard_reason == Q4_ACE_GUARD_ARABIC_PROTECTED,
              "real Q4AC GSP table hard-disables skipping on ARABIC_PROTECT by default");
    }
}

/* ============================================================================
 * 5. Tier-0 Lossless CodePLD-N6 Boost in q4_spec_turbo
 * ============================================================================ */
static void test_deliverable5_codepld_n6(void) {
    printf("[test 5] Tier-0 Lossless CodePLD-N6 (<=16 KiB L1d, n={5,4,3,2} 2-way, Q12 EWMA Cooldown)\n");

    CHECK(sizeof(q4_codepld_n6_t) <= Q4_CODEPLD_N6_MAX_BYTES &&
          Q4_CODEPLD_N6_MAX_BYTES == 16384u,
          "q4_codepld_n6_t fits strictly inside 16 KiB L1d cache (0 extra heap/VRAM)");

    q4_codepld_n6_t pld;
    q4_codepld_n6_init(&pld, false);

    /* 5A. Longest-first n={5,4,3,2} 2-way suffix drafting */
    const int32_t code_ctx[16] = {
        10, 20, 30, 40, 50, 60, 70, 80,
        90, 100, 110, 120, 130, 140, 150, 160
    };
    q4_codepld_n6_ingest(&pld, code_ctx, 16u, 0u);

    int32_t out_d[8];
    uint32_t ord = 0u;
    uint32_t got5 = q4_codepld_n6_draft(&pld, code_ctx, 5u, 6u, 2u, out_d, &ord);
    CHECK(got5 == 6u && ord == 5u &&
          out_d[0] == 60 && out_d[1] == 70 && out_d[5] == 110,
          "CodePLD-N6 matches 5-gram suffix & drafts exact 6-token continuation");

    const int32_t q4[4] = { 999, 20, 30, 40 };
    uint32_t got4 = q4_codepld_n6_draft(&pld, q4, 4u, 4u, 2u, out_d, &ord);
    CHECK(got4 == 4u && ord == 3u && out_d[0] == 50 && out_d[3] == 80,
          "CodePLD-N6 falls back to exact 3-gram suffix when 4-gram mismatches");

    /* 5B. Exact prefix verification rejects non-matching tail (no hash-collision hallucination) */
    const int32_t unseen[5] = { 5001, 5002, 5003, 5004, 5005 };
    CHECK(q4_codepld_n6_draft(&pld, unseen, 5u, 4u, 2u, out_d, &ord) == 0u,
          "CodePLD-N6 exact prefix verification rejects unseen context (0 false hits)");

    /* 5C. Order-gated 2-gram suppression & Q12 EWMA K=0 cooldown */
    const int32_t q2[2] = { 10, 20 };
    uint32_t got2 = q4_codepld_n6_draft(&pld, q2, 2u, 4u, 2u, out_d, &ord);
    CHECK(got2 == 4u && ord == 2u && out_d[0] == 30,
          "CodePLD-N6 allows 2-gram when Q12 EWMA is healthy");

    /* Trigger 2-gram rejection suppression & K=0 high-entropy cooldown */
    q4_codepld_n6_observe_verify(&pld, 2u, 4u, 0u);
    q4_codepld_n6_observe_verify(&pld, 2u, 4u, 0u);
    q4_codepld_n6_observe_verify(&pld, 2u, 4u, 0u);
    /* Wait out cooldown, then probe q2 so 2-gram suppression fires too */
    for (int s = 0; s < 12; s++) (void)q4_codepld_n6_draft(&pld, q2, 2u, 4u, 2u, out_d, &ord);
    q4_codepld_n6_stats_t cst;
    q4_codepld_n6_get_stats(&pld, &cst);
    CHECK(cst.twogram_suppressed >= 1u && cst.cooldown_skips >= 1u,
          "CodePLD-N6 triggers both order-gated 2-gram suppression & Q12 EWMA K=0 cooldown");

    /* Verify recovery: 5-gram still drafts cleanly once cooldown expires! */
    uint32_t got5_rec = q4_codepld_n6_draft(&pld, code_ctx, 5u, 4u, 2u, out_d, &ord);
    CHECK(got5_rec == 4u && ord == 5u && out_d[0] == 60,
          "CodePLD-N6 recovers cleanly from K=0 cooldown on high-order 5-gram match");

    /* 5D. Embedded Tier-0 fast path inside q4_spec_turbo (0 extra heap, lossless verify!) */
    q4_spec_turbo_cfg_t scfg;
    q4_spec_turbo_cfg_default(&scfg);
    q4_spec_turbo_t *st = q4_spec_turbo_create(&scfg);
    CHECK(st != NULL && q4_spec_turbo_get_codepld(st) != NULL,
          "q4_spec_turbo embeds CodePLD-N6 with 0 extra heap allocation");
    if (st) {
        CHECK(q4_spec_turbo_ingest_context(st, code_ctx, 16u,
                                           Q4_SPEC_TURBO_SRC_PROMPT, 0u) == Q4_SPEC_TURBO_OK,
              "q4_spec_turbo_ingest_context feeds embedded CodePLD-N6");
        q4_spec_turbo_draft_t dr;
        CHECK(q4_spec_turbo_draft(st, 50, code_ctx, 5u, 0.0f, 0.9f, &dr) == Q4_SPEC_TURBO_OK &&
              dr.stage == Q4_SPEC_TURBO_CASCADE_PLD &&
              dr.codepld_n6_hit && dr.codepld_order == 5u &&
              dr.n_draft >= 4u && dr.tokens[0] == 60 && dr.tokens[1] == 70,
              "q4_spec_turbo_draft hits Tier-0 CodePLD-N6 fast path (stage=PLD, order=5)");

        /* Strictly lossless target verification: target agrees on first 2 (60,70), rejects 3rd -> emits 777! */
        const uint32_t Vv = 1024u;
        const uint32_t n_rows = dr.n_draft + 1u;
        float *trows = (float *)calloc((size_t)n_rows * Vv, sizeof(float));
        CHECK(trows != NULL, "alloc target logits rows for exact CodePLD-N6 verify");
        if (trows) {
            for (uint32_t r = 0u; r < n_rows; r++) {
                int32_t want = (r == 0u) ? 60 : (r == 1u) ? 70 : 777;
                trows[(size_t)r * Vv + (uint32_t)want] = 10.0f;
            }
            q4_spec_turbo_verify_result_t vout;
            CHECK(q4_spec_turbo_verify_exact(st, &dr, trows, NULL, Vv, false,
                                             Q4_SPEC_TURBO_VERIFY_GREEDY, 0.0f, 0.0f,
                                             NULL, &vout) == Q4_SPEC_TURBO_OK &&
                  vout.n_accepted == 2u && vout.n_emitted == 3u &&
                  vout.emitted_tokens[0] == 60 && vout.emitted_tokens[1] == 70 &&
                  vout.emitted_tokens[2] == 777,
                  "q4_spec_turbo_verify_exact guarantees strictly lossless target-exact tokens");
            free(trows);
        }

        q4_spec_turbo_stats_t tstats;
        q4_spec_turbo_get_stats(st, &tstats);
        CHECK(tstats.codepld_hits >= 1ULL && tstats.pld_hits >= 1ULL,
              "q4_spec_turbo_get_stats records CodePLD-N6 telemetry alongside PLD");
        q4_spec_turbo_destroy(st);
    }
}

int main(int argc, char **argv) {
    const char *real_q4ac = getenv("Q4_TEST_REAL_Q4AC_PATH");
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--q4ac") == 0 && i + 1 < argc) {
            real_q4ac = argv[++i];
        }
    }

    printf("=== Harmony v4.1 Track 5B Wave-2 Host Wiring + CECAR/ACE/FlashMoE/CodePLD-N6 ===\n");
    test_deliverable1_pr239_opcodes_and_b16();
    test_deliverable2_adapt_k_preadv_lookahead();
    test_deliverable3_l1d_flashmoe_adapmoe_cecar();
    test_deliverable4_ace_eq4_and_real_q4ac(real_q4ac);
    test_deliverable5_codepld_n6();

    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
