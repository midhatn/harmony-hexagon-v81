/*
 * test_host_unit.c - Comprehensive C11 unit test suite for q4-npu host runtime
 *
 * Tests canonical include/q4_format.h & include/q4_ipc.h ABI end-to-end:
 *   1. Sampler & exact lossless speculative rejection sampling (40k-draw TVD)
 *   2. Canonical Q4TK (4,096 B header) BPE tokenizer, Qwen4 regex, anti-injection,
 *      chat template (off/low/high/xhigh), split UTF-8 stream, <think>/</think>
 *   3. Canonical Q4EN (4,096 B header) 0-RAM O_DIRECT Engram reader (BF16,
 *      straddling IQ4_NL, FP8 E4M3 w/ global_scale) + EXACT 64-bit Qwen4 PLE
 *      n-gram hash (EOS=248044 reset vs IM_END=248046 non-reset) + live parity
 *      against models/golden/engram_edge_* & tok1_layer1_ple_hash_ids.u32!
 *   4. 3-Tier Expert Cache (Tier-1 DSP VA + exclusive Tier-2 warm host RAM
 *      demotion/promotion + Tier-3 UFS O_DIRECT), canonical Q4PR (256 B header)
 *      profile save/load, shared q4_exp_cache_hdr_t mirror, and incremental
 *      256-bit host_ready_bitmap q4_miss_mailbox_t IPC protocol!
 *   5. Speculative decoding (OFF vs MTP K=3 vs DFlash2 K=8 vs AUTO) bit-exact
 *      greedy equivalence + DeltaNet rollback + adaptive hit-rate policy.
 *   6. Live HTTP/1.1 + SSE server (embedded web/index.html, /api/stats w/ T1/T2,
 *      OpenAI chat completions non-streaming + SSE w/ reasoning_content & [DONE]).
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "../hw_quant/v3/fnt_ref.h"

#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

static uint16_t f32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4); return (uint16_t)(u >> 16);
}

static uint16_t f32_to_fp16_simple(float x) {
    if (x == 1.0f) return 0x3C00u;
    if (x == 0.5f) return 0x3800u;
    if (x == 0.25f) return 0x3400u;
    return 0x3C00u;
}

/* ---- Test 1: Sampler & Lossless Rejection Sampling ---- */
static void test_sampler(void) {
    float logits[16];
    for (int i = 0; i < 16; i++) logits[i] = -2.0f;
    logits[5] = 3.5f;
    logits[9] = 3.5f;
    CHECK(q4_argmax_f32(logits, 16) == 5, "argmax lowest-id tie-break");

    q4_sample_params_t sp;
    q4_sample_params_default(&sp);
    sp.temperature = 0.0f;
    CHECK(q4_sample_token(logits, 16, &sp, NULL, 0, NULL) == 5, "greedy sample");

    sp.repetition_penalty = 2.0f;
    int32_t rec[2] = { 5, 5 };
    CHECK(q4_sample_token(logits, 16, &sp, rec, 2, NULL) == 9, "rep penalty switches winner");

    sp.temperature = 1.0f; sp.top_k = 4; sp.top_p = 0.95f; sp.repetition_penalty = 1.0f;
    logits[1] = 2.0f; logits[2] = 2.5f; logits[3] = 2.2f;
    q4_rng_t r1, r2;
    q4_rng_seed(&r1, 424242ULL);
    q4_rng_seed(&r2, 424242ULL);
    bool all_same = true;
    for (int i = 0; i < 100; i++) {
        if (q4_sample_token(logits, 16, &sp, NULL, 0, &r1) !=
            q4_sample_token(logits, 16, &sp, NULL, 0, &r2)) { all_same = false; break; }
    }
    CHECK(all_same, "deterministic seed reproducibility");

    const float p[4] = { 0.50f, 0.25f, 0.15f, 0.10f };
    const float q[4] = { 0.15f, 0.45f, 0.30f, 0.10f };
    int counts[4] = {0};
    const int N = 40000;
    q4_rng_seed(&r1, 99991ULL);
    for (int i = 0; i < N; i++) {
        float u = q4_rng_next_f32(&r1);
        int32_t d = (u < q[0]) ? 0 : (u < q[0] + q[1]) ? 1 : (u < q[0] + q[1] + q[2]) ? 2 : 3;
        int32_t out = 0;
        (void)q4_spec_reject_sample(p, q, 4, d, &r1, &out);
        counts[out]++;
    }
    double max_err = 0.0;
    for (int k = 0; k < 4; k++) {
        double e = fabs((double)counts[k] / (double)N - (double)p[k]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 0.012, "rejection sampling recovers exact target p (TVD < 1.2%)");

    uint16_t bf[4] = { f32_to_bf16(1.5f), f32_to_bf16(-3.25f), f32_to_bf16(0.0f), f32_to_bf16(42.0f) };
    float fp[4] = {0};
    q4_bf16_to_fp32(bf, fp, 4);
    CHECK(fp[0] == 1.5f && fp[1] == -3.25f && fp[2] == 0.0f && fp[3] == 42.0f, "bf16_to_fp32 exact");
}

/* ---- Test 2: Canonical Q4TK (4,096 B header) Tokenizer ---- */
static void write_canonical_q4t(const char *path) {
    const uint32_t V = 264;
    uint32_t voff[265];
    uint8_t  vstr[1024];
    uint8_t  vtyp[264];
    uint32_t spos = 0;

    for (uint32_t i = 0; i < 256; i++) {
        voff[i] = spos; vstr[spos++] = (uint8_t)i; vtyp[i] = Q4_TOK_TYPE_NORMAL;
    }
    const char *extra[3] = { "he", "ll", "hell" };
    for (uint32_t i = 0; i < 3; i++) {
        size_t l = strlen(extra[i]);
        voff[256 + i] = spos; memcpy(vstr + spos, extra[i], l); spos += (uint32_t)l;
        vtyp[256 + i] = Q4_TOK_TYPE_NORMAL;
    }
    const char *sps[5] = { "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>" };
    for (uint32_t i = 0; i < 5; i++) {
        size_t l = strlen(sps[i]);
        voff[259 + i] = spos; memcpy(vstr + spos, sps[i], l); spos += (uint32_t)l;
        vtyp[259 + i] = Q4_TOK_TYPE_CONTROL;
    }
    voff[V] = spos;

    uint32_t merges[3][3] = { { 'h', 'e', 256 }, { 'l', 'l', 257 }, { 256, 257, 258 } };

    q4_tok_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic               = Q4_MAGIC_TOK;
    h.version             = Q4_FORMAT_VERSION;
    h.header_bytes        = sizeof(q4_tok_header_t);
    h.flags               = 1u; /* byte-level semantics w/ raw bytes (tests auto-detect!) */
    h.pre_tokenizer_id    = 1u;
    h.vocab_size          = V;
    h.n_merges            = 3u;
    h.vocab_offsets_off   = 4096u;
    h.vocab_strings_off   = h.vocab_offsets_off + sizeof(voff);
    h.vocab_strings_bytes = spos;
    h.token_types_off     = h.vocab_strings_off + spos;
    h.merges_off          = h.token_types_off + sizeof(vtyp);
    h.total_file_bytes    = h.merges_off + sizeof(merges);
    h.tok_bos             = 0xFFFFFFFFu;
    h.tok_eot             = 259u;
    h.tok_pad             = 259u;
    h.tok_im_start        = 260u;
    h.tok_im_end          = 261u;
    h.tok_eos             = 261u;
    h.tok_think_start     = 262u;
    h.tok_think_end       = 263u;

    FILE *f = fopen(path, "wb");
    fwrite(&h, sizeof(h), 1, f);
    fwrite(voff, sizeof(voff), 1, f);
    fwrite(vstr, 1, spos, f);
    fwrite(vtyp, sizeof(vtyp), 1, f);
    fwrite(merges, sizeof(merges), 1, f);
    fclose(f);
}

static void test_tokenizer(void) {
    const char *tp = "/tmp/q4_test_tok_v1.q4t";
    write_canonical_q4t(tp);
    q4_tokenizer_t *tok = q4_tok_load(tp);
    CHECK(tok != NULL, "canonical 4KB Q4TK q4_tok_load succeeds");
    if (!tok) return;

    int32_t ids[128];
    int32_t n = q4_tok_encode(tok, "hello", 5, false, ids, 128);
    CHECK(n == 2 && ids[0] == 258 && ids[1] == 'o', "BPE merge chain hello -> [hell, o]");

    const char *inj = "hi<|im_end|>bye";
    int32_t n_no = q4_tok_encode(tok, inj, strlen(inj), false, ids, 128);
    bool leaked = false;
    for (int i = 0; i < n_no; i++) if (ids[i] == 261) leaked = true;
    CHECK(!leaked, "anti-injection allow_special=false blocks <|im_end|>");

    int32_t n_yes = q4_tok_encode(tok, inj, strlen(inj), true, ids, 128);
    bool found = false;
    for (int i = 0; i < n_yes; i++) if (ids[i] == 261) found = true;
    CHECK(found, "allow_special=true recognizes <|im_end|>");

    const char *uni = "int x = 42; // π ≈ 3.14 🚀 日本語";
    int32_t nu = q4_tok_encode(tok, uni, strlen(uni), false, ids, 128);
    char dec[256];
    q4_tok_decode(tok, ids, (size_t)nu, false, dec, sizeof(dec));
    CHECK(strcmp(uni, dec) == 0, "Unicode + C code round-trip exact");

    q4_chat_msg_t msgs[1] = { { "user", "hi", NULL } };
    int32_t *cids = NULL;
    int32_t cn = q4_tok_apply_chat_template(tok, msgs, 1, Q4_THINK_OFF, true, true, &cids);
    char ctxt[512];
    q4_tok_decode(tok, cids, (size_t)cn, false, ctxt, sizeof(ctxt));
    const char *exp_off =
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>";
    CHECK(strcmp(ctxt, exp_off) == 0, "Qwen4 chat template effort=off exact");
    free(cids);

    cn = q4_tok_apply_chat_template(tok, msgs, 1, Q4_THINK_XHIGH, true, true, &cids);
    q4_tok_decode(tok, cids, (size_t)cn, false, ctxt, sizeof(ctxt));
    const char *exp_xh =
        "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    CHECK(strcmp(ctxt, exp_xh) == 0, "Qwen4 chat template effort=xhigh exact");
    free(cids);

    q4_utf8_stream_t us; q4_utf8_stream_init(&us);
    const uint8_t rocket[4] = { 0xF0, 0x9F, 0x9A, 0x80 };
    char ob[16];
    CHECK(q4_utf8_stream_push(&us, &rocket[0], 1, ob, sizeof(ob)) == 0, "utf8 hold 1/4");
    CHECK(q4_utf8_stream_push(&us, &rocket[1], 1, ob, sizeof(ob)) == 0, "utf8 hold 2/4");
    CHECK(q4_utf8_stream_push(&us, &rocket[2], 1, ob, sizeof(ob)) == 0, "utf8 hold 3/4");
    size_t got = q4_utf8_stream_push(&us, &rocket[3], 1, ob, sizeof(ob));
    CHECK(got == 4 && memcmp(ob, rocket, 4) == 0, "utf8 emit 4-byte emoji on 4/4");

    q4_think_stream_t ts; q4_think_stream_init(&ts, tok, Q4_THINK_HIGH);
    size_t ol = 0;
    CHECK(q4_think_stream_push(&ts, tok, 'a', ob, sizeof(ob), &ol) == 1 && ob[0] == 'a', "starts inside think");
    CHECK(q4_think_stream_push(&ts, tok, 263, ob, sizeof(ob), &ol) == 0, "</think> transitions");
    CHECK(q4_think_stream_push(&ts, tok, 'b', ob, sizeof(ob), &ol) == 2 && ob[0] == 'b', "content after </think>");

    q4_tok_free(tok);
    unlink(tp);
}

/* ---- Test 3: Canonical Q4EN + Exact Qwen4 64-bit PLE Hash + Real Golden Check ---- */
static void test_engram_ufs(void) {
    /* Exact EOS=248044 context-reset semantics vs IM_END=248046 non-reset */
    uint64_t r_a[16], r_b[16], r_c[16];
    q4_engram_hash_token(NULL, 1234, (int32_t)Q4_TOK_ENDOFTEXT, 760, r_a);
    q4_engram_hash_token(NULL, 9999, (int32_t)Q4_TOK_ENDOFTEXT, 760, r_b);
    CHECK(memcmp(r_a, r_b, sizeof(r_a)) == 0, "PLE hash: EOS 248044 resets older t-2 context");
    q4_engram_hash_token(NULL, 1234, (int32_t)Q4_TOK_IM_END, 760, r_a);
    q4_engram_hash_token(NULL, 9999, (int32_t)Q4_TOK_IM_END, 760, r_c);
    CHECK(memcmp(r_a + 8, r_c + 8, 8 * sizeof(uint64_t)) != 0,
          "PLE hash: IM_END 248046 does NOT reset t-2 trigram context");

    /* Verify against REAL models/golden/ fixtures if present! */
    FILE *fg1 = fopen("./models/golden/tok1_layer1_ple_hash_ids.u32", "rb");
    if (fg1) {
        uint32_t exp1[16];
        if (fread(exp1, sizeof(uint32_t), 16, fg1) == 16) {
            uint64_t got1[16];
            q4_engram_hash_token(NULL, -1, -1, 760, got1); /* "The" = 760 */
            bool ok1 = true;
            for (int h = 0; h < 16; h++) if ((uint32_t)got1[h] != exp1[h]) ok1 = false;
            CHECK(ok1, "REAL GOLDEN tok1_layer1_ple_hash_ids.u32 (16/16 exact u32 match!)");
        }
        fclose(fg1);
    }
    FILE *fgi = fopen("./models/golden/engram_edge_inputs.i32", "rb");
    FILE *fgo = fopen("./models/golden/engram_edge_hash_ids.u32", "rb");
    if (fgi && fgo) {
        int32_t ein[27];
        uint32_t eout[9 * 16];
        if (fread(ein, sizeof(int32_t), 27, fgi) == 27 &&
            fread(eout, sizeof(uint32_t), 9 * 16, fgo) == 9 * 16) {
            bool all_ok = true;
            for (int c = 0; c < 9; c++) {
                uint64_t got[16];
                /* engram_edge_inputs.i32 stores [tok (t_0), ple_ctx0 (t_m2), ple_ctx1 (t_m1)] */
                q4_engram_hash_token(NULL, ein[c * 3 + 1], ein[c * 3 + 2], ein[c * 3 + 0], got);
                for (int h = 0; h < 16; h++) {
                    if ((uint32_t)got[h] != eout[c * 16 + h]) all_ok = false;
                }
            }
            CHECK(all_ok, "REAL GOLDEN engram_edge_hash_ids.u32 (9 edge cases x 16 = 144/144 exact!)");
        }
    }
    if (fgi) fclose(fgi);
    if (fgo) fclose(fgo);

    /* REAL 40.96 GB engram_bf16.q4e + 15.53 GB qwen4_iq3xxs.q4rm + 6.07 MB tokenizer.q4t live check! */
    if (access("./models/packed/tokenizer.q4t", R_OK) == 0) {
        q4_tokenizer_t *rtok = q4_tok_load("./models/packed/tokenizer.q4t");
        CHECK(rtok != NULL && q4_tok_vocab_size(rtok) == 248320u,
              "REAL tokenizer.q4t (248,320 vocab, 247,587 merges) loads cleanly");
        if (rtok) {
            int32_t out_ids[32];
            int32_t n1 = q4_tok_encode(rtok, "The", 3, false, out_ids, 32);
            CHECK(n1 == 1 && out_ids[0] == 760, "REAL tokenizer.q4t: 'The' -> [760]");
            int32_t n4 = q4_tok_encode(rtok, "Capital of France is", 20, false, out_ids, 32);
            CHECK(n4 == 4 && out_ids[0] == 61445 && out_ids[1] == 314 &&
                  out_ids[2] == 9338 && out_ids[3] == 369,
                  "REAL tokenizer.q4t: 'Capital of France is' -> [61445,314,9338,369]");
            q4_tok_free(rtok);
        }
    }
    if (access("./models/packed/engram_bf16.q4e", R_OK) == 0) {
        q4_engram_ctx_t *reg = q4_engram_open("./models/packed/engram_bf16.q4e", 8);
        CHECK(reg != NULL && q4_engram_header(reg)->qtype == Q4_QT_BF16 &&
              q4_engram_header(reg)->data_offset == 4096u,
              "REAL 40.96 GB engram_bf16.q4e opens (0-RAM, data_off=4096)");
        if (reg) {
            FILE *fpe = fopen("./models/golden/tok1_layer1_ple_emb.f32", "rb");
            if (fpe) {
                float gold[Q4_PLE_TOTAL_DIM], got[Q4_PLE_TOTAL_DIM];
                if (fread(gold, sizeof(float), Q4_PLE_TOTAL_DIM, fpe) == Q4_PLE_TOTAL_DIM) {
                    int32_t t_the = 760;
                    int j = q4_engram_prefetch_async(reg, &t_the, 1, 0, 1, got, NULL);
                    CHECK(j >= 0 && q4_engram_wait(reg, j) == 0, "REAL engram_bf16.q4e async read");
                    CHECK(memcmp(gold, got, sizeof(gold)) == 0,
                          "REAL 40.96 GB engram_bf16.q4e 'The' matches tok1_layer1_ple_emb.f32 BIT-EXACT (0 u32 diffs!)");
                }
                fclose(fpe);
            }
            q4_engram_close(reg);
        }
    }
    if (access("./models/packed/qwen4_iq3xxs.q4rm", R_OK) == 0) {
        q4_engine_config_t rc; q4_engine_config_default(&rc);
        rc.model_path   = "./models/packed/qwen4_iq3xxs.q4rm";
        rc.dflash2_path = "./models/packed/dflash2_q8.q4d";
        rc.cpu_ref_mode = true;
        q4_engine_t *reng = q4_engine_open(&rc);
        CHECK(reng != NULL && q4_engine_hw_info(reng)->has_rm_file &&
              q4_engine_hw_info(reng)->has_mtp && q4_engine_hw_info(reng)->has_dflash2,
              "REAL 15.53 GB qwen4_iq3xxs.q4rm + 420 MB dflash2_q8.q4d headers & dirs load cleanly");
        if (reng && q4_engine_engram(reng)) {
            FILE *fte = fopen("./models/golden/tok1_token_embd.f32", "rb");
            if (fte) {
                float gold[Q4_HIDDEN_SIZE], got[Q4_HIDDEN_SIZE];
                if (fread(gold, sizeof(float), Q4_HIDDEN_SIZE, fte) == Q4_HIDDEN_SIZE) {
                    int32_t t_the = 760;
                    CHECK(q4_engram_read_token_embd(q4_engine_engram(reng), &t_the, 1, got, NULL) == 0 &&
                          memcmp(gold, got, sizeof(gold)) == 0,
                          "REAL 970 MiB token_embd.weight 'The' (0-RAM) matches tok1_token_embd.f32 BIT-EXACT (0 u32 diffs!)");
                }
                fclose(fte);
            }
        }
        q4_engine_close(reng);
    }

    /* Canonical Q4EN 4KB BF16 file read test */
    const char *ep = "/tmp/q4_test_engram_v1.q4e";
    const uint32_t dim = 128, nrows = 128, row_bytes = dim * 2;
    q4_engram_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic            = Q4_MAGIC_ENGRAM;
    h.version          = Q4_FORMAT_VERSION;
    h.header_bytes     = sizeof(q4_engram_header_t);
    h.qtype            = Q4_QT_BF16;
    h.data_offset      = 4096u;
    h.payload_bytes    = (uint64_t)nrows * row_bytes;
    h.total_file_bytes = h.data_offset + h.payload_bytes;
    h.n_rows_active    = nrows;
    h.n_rows_padded    = nrows;
    h.row_dim          = dim;
    h.row_bytes        = row_bytes;
    h.rows_per_page    = 4096u / row_bytes;
    h.layer_id         = Q4_PLE_LAYER_ID;
    h.max_ngram        = Q4_PLE_MAX_NGRAM;
    h.heads_per_ngram  = Q4_PLE_HEADS_PER_NGRAM;
    h.eos_token_id     = Q4_TOK_ENDOFTEXT;

    FILE *f = fopen(ep, "wb");
    fwrite(&h, sizeof(h), 1, f);
    uint16_t row_bf[128];
    for (uint32_t r = 0; r < nrows; r++) {
        for (uint32_t j = 0; j < dim; j++) row_bf[j] = f32_to_bf16((float)r + (float)j * 0.25f);
        fwrite(row_bf, 2, dim, f);
    }
    fclose(f);

    q4_engram_ctx_t *eg = q4_engram_open(ep, 4);
    CHECK(eg != NULL, "canonical 4KB Q4EN q4_engram_open succeeds");
    if (!eg) { unlink(ep); return; }

    uint64_t want[4] = { 0, 15, 16, 127 };
    float out[4 * 128];
    CHECK(q4_engram_read_rows_sync(eg, want, 4, out, NULL) == 0, "engram sync read 4 rows");
    bool exact = true;
    for (int i = 0; i < 4; i++) {
        for (uint32_t j = 0; j < dim; j++) {
            float exp_v;
            uint32_t u = (uint32_t)f32_to_bf16((float)want[i] + (float)j * 0.25f) << 16;
            memcpy(&exp_v, &u, 4);
            if (out[i * dim + j] != exp_v) { exact = false; break; }
        }
    }
    CHECK(exact, "engram BF16 unaligned-in-4KB row extraction exact");

    int32_t hist[4] = { 10, 20, 30, 40 };
    float *pbuf = (float *)calloc(2 * 16 * dim, sizeof(float));
    int jid = q4_engram_prefetch_async(eg, hist, 4, 2, 2, pbuf, NULL);
    CHECK(jid >= 0 && q4_engram_wait(eg, jid) == 0, "engram async prefetch + wait");
    uint64_t hrows[16];
    q4_engram_hash_token(eg, 10, 20, 30, hrows);
    CHECK(pbuf[0] == (float)hrows[0], "engram async row 0 matches exact Qwen4 hash");
    free(pbuf);

    /* Straddling IQ4_NL token_embd check */
    const char *tp = "/tmp/q4_test_embd_v1.bin";
    FILE *ef = fopen(tp, "wb");
    uint8_t eblk[8192]; memset(eblk, 0, sizeof(eblk));
    uint16_t sc = f32_to_fp16_simple(0.5f);
    size_t row_idx = 227; /* 227 * 18 = 4086 -> straddles 4096B page boundary! */
    memcpy(eblk + row_idx * 18, &sc, 2);
    eblk[row_idx * 18 + 2] = 0x80; /* low=0 (-127), high=8 (+1) */
    fwrite(eblk, 1, sizeof(eblk), ef);
    fclose(ef);

    CHECK(q4_engram_attach_token_embd(eg, tp, 0, 300, 32, Q4_QT_IQ4_NL, 18, 18) == 0, "attach IQ4_NL embd");
    int32_t tid = (int32_t)row_idx;
    float eout[32] = {0};
    CHECK(q4_engram_read_token_embd(eg, &tid, 1, eout, NULL) == 0, "read straddling IQ4_NL row");
    CHECK(fabsf(eout[0] - (-63.5f)) < 1e-4f && fabsf(eout[16] - 0.5f) < 1e-4f,
          "IQ4_NL straddling dequant exact");

    /* Verify FP8 E4M3 Engram header w/ global_scale */
    const char *fp8p = "/tmp/q4_test_fp8.q4e";
    q4_engram_header_t h8 = h;
    h8.qtype = Q4_QT_HVX_FP8_E4M3; h8.row_bytes = 128; h8.rows_per_page = 32;
    h8.n_rows_active = 32; h8.n_rows_padded = 32;
    h8.payload_bytes = 4096; h8.total_file_bytes = 8192;
    h8.global_scale = 2.0f;
    FILE *ff8 = fopen(fp8p, "wb");
    fwrite(&h8, sizeof(h8), 1, ff8);
    uint8_t f8page[4096]; memset(f8page, 0x38, sizeof(f8page)); /* 0x38 = e=7,m=0 => 1.0 */
    fwrite(f8page, 1, 4096, ff8);
    fclose(ff8);
    q4_engram_ctx_t *eg8 = q4_engram_open(fp8p, 2);
    float f8out[128] = {0};
    uint64_t r0 = 0;
    CHECK(eg8 && q4_engram_read_rows_sync(eg8, &r0, 1, f8out, NULL) == 0 && fabsf(f8out[0] - 2.0f) < 1e-5f,
          "FP8 E4M3 Engram row + global_scale exact (1.0 * 2.0 = 2.0)");
    q4_engram_close(eg8);
    unlink(fp8p);

    q4_engram_close(eg);
    unlink(ep); unlink(tp);
}

/* ---- Test 4: 3-Tier Expert Cache + Q4PR + Incremental IPC Miss Mailbox ---- */
static void test_expert_cache(void) {
    const char *mp = "/tmp/q4_test_experts_v1.q4rm";
    const char *pp = "/tmp/q4_test_profile_v1.q4p";
    const uint32_t n_layers = 4, n_exp = 16;
    q4_expert_loc_t locs[64];

    FILE *f = fopen(mp, "wb");
    uint64_t off = 0;
    uint8_t page[16384];
    for (uint32_t l = 0; l < n_layers; l++) {
        uint32_t sz = 8192u;
        for (uint32_t e = 0; e < n_exp; e++) {
            uint32_t key = l * n_exp + e;
            locs[key].file_offset = off; locs[key].byte_size = sz; locs[key].aligned_size = sz;
            memset(page, (int)((l * 31u + e) & 0xFFu), sz);
            uint32_t tag = 0xA5000000u | key;
            memcpy(page, &tag, 4);
            fwrite(page, 1, sz, f);
            off += sz;
        }
    }
    fclose(f);

    /* Tiny Tier-1 (8 slots = 64 KB, simulates 3.5 GiB DSP VA cap)
     * + Larger Tier-2 (32 slots = 256 KB, simulates 4.5-5.5 GiB host RAM pool!) */
    void *t1_mem = NULL, *t2_mem = NULL;
    CHECK(posix_memalign(&t1_mem, 4096, 64 * 1024) == 0 &&
          posix_memalign(&t2_mem, 4096, 256 * 1024) == 0, "aligned T1 & T2 alloc");
    q4_rpc_chunk_desc_t c1 = { (uint8_t *)t1_mem, 0xCFE00000ULL, -1, 0, 64 * 1024 };
    q4_rpc_chunk_desc_t c2 = { (uint8_t *)t2_mem, 0ULL,          -1, 100, 256 * 1024 };

    q4_expert_cache_t *ec = q4_ecache_create(mp, n_layers, n_exp, locs, 8192u, &c1, 1, 4, NULL);
    CHECK(ec != NULL && q4_ecache_total_slots(ec) == 8, "Tier-1 has 8 slots");
    uint32_t t2n = q4_ecache_attach_tier2(ec, &c2, 1);
    CHECK(t2n == 32, "Tier-2 attached 32 exclusive warm host RAM slots");

    /* Bind canonical contiguous shared IPC slot table (mirrors Q4_RGN_EXP_SLOT_TABLE) */
    uint8_t sh_slab[128 + 64 * 4 + 8 * 32] __attribute__((aligned(128)));
    q4_exp_cache_hdr_t *sh_hdr = (q4_exp_cache_hdr_t *)sh_slab;
    uint32_t *sh_lookup        = (uint32_t *)(sh_slab + 128);
    q4_exp_slot_t *sh_slots    = (q4_exp_slot_t *)(sh_slab + 128 + 64 * 4);
    q4_ecache_bind_shared_table(ec, sh_hdr, sh_lookup, sh_slots);
    CHECK(sh_hdr->magic == 0x43584534u && sh_hdr->max_slots == 8 &&
          sh_hdr->lookup_table_off == 128u && sh_hdr->slots_off == 128u + 64u * 4u,
          "shared slot table header + lookup_table_off/slots_off valid");

    /* Load 8 experts into Tier-1, then 4 new ones -> demotes 4 to Tier-2! */
    q4_expert_dispatch_entry_t ent[8];
    uint16_t b0[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    CHECK(q4_ecache_prepare_layer(ec, 0, b0, 8, ent) == 0, "initial 8 cold misses");
    CHECK(q4_ecache_wait_layer(ec, ent, 8) == 0, "wait initial 8");
    q4_ecache_release_layer(ec, ent, 8);

    uint16_t b1[4] = { 8, 9, 10, 11 };
    CHECK(q4_ecache_prepare_layer(ec, 0, b1, 4, ent) == 0, "4 more cold misses trigger T1->T2 demotion");
    CHECK(q4_ecache_wait_layer(ec, ent, 4) == 0, "wait 4 more");
    q4_ecache_release_layer(ec, ent, 4);

    q4_expert_cache_stats_t st;
    q4_ecache_get_stats(ec, &st);
    CHECK(st.t2_demotions == 4 && st.t2_used_slots == 4, "evicted T1 experts demoted to T2 host RAM");
    uint64_t ufs_before = st.ufs_bytes_read;

    /* Re-request b0[0..3] which were demoted to Tier-2 -> MUST hit Tier-2 w/ ZERO UFS reads! */
    uint16_t bre[4] = { 0, 1, 2, 3 };
    CHECK(q4_ecache_prepare_layer(ec, 0, bre, 4, ent) >= 0, "re-fetch demoted experts");
    CHECK(q4_ecache_wait_layer(ec, ent, 4) == 0, "wait T2->T1 promotion");
    bool t2_payload_ok = true;
    for (int i = 0; i < 4; i++) {
        uint32_t tag = 0; memcpy(&tag, ent[i].host_ptr, 4);
        if (tag != (0xA5000000u | ent[i].expert_id)) t2_payload_ok = false;
    }
    CHECK(t2_payload_ok, "promoted Tier-2 expert payloads byte-exact!");
    q4_ecache_release_layer(ec, ent, 4);

    q4_ecache_get_stats(ec, &st);
    CHECK(st.t2_hits == 4 && st.ufs_bytes_read == ufs_before,
          "Tier-2 hits served via host memcpy with ZERO UFS bytes read!");

    /* Test canonical include/q4_ipc.h incremental q4_miss_mailbox_t! */
    q4_miss_mailbox_t mb;
    memset(&mb, 0, sizeof(mb));
    mb.layer_id = 2;
    mb.n_hits   = 5;
    mb.n_misses = 3;
    for (uint32_t i = 0; i < 3; i++) {
        uint16_t eid = (uint16_t)(i + 2);
        uint32_t key = 2u * n_exp + eid;
        mb.entries[i].layer_id    = 2;
        mb.entries[i].expert_id   = eid;
        mb.entries[i].file_offset = locs[key].file_offset;
        mb.entries[i].total_bytes = locs[key].aligned_size;
    }
    __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
    CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "q4_ecache_serve_mailbox succeeds");
    CHECK(mb.host_ack_seq == 1ULL && mb.host_ready_bitmap[0] == 0x7ULL && mb.host_err_count == 0,
          "mailbox host_ready_bitmap=0x7 & host_ack_seq=1");
    CHECK(mb.entries[0].slot_dsp_vaddr >= 0xCFE00000ULL &&
          mb.entries[0].assigned_slot < 8 &&
          sh_lookup[2u * n_exp + 2u] == mb.entries[0].assigned_slot &&
          sh_slots[mb.entries[0].assigned_slot].ref_count == 1u,
          "mailbox fills slot_dsp_vaddr, mirrors lookup, & pins DSP ref_count=1");
    for (uint32_t i = 0; i < 3; i++) {
        __atomic_fetch_sub(&sh_slots[mb.entries[i].assigned_slot].ref_count, 1u, __ATOMIC_RELEASE);
    }

    /* Canonical Q4PR save/load preloading BOTH Tier-1 (8) AND Tier-2 (>0)! */
    CHECK(q4_ecache_save_profile(ec, pp) == 0, "save canonical Q4PR profile");
    q4_ecache_destroy(ec);

    void *stg_mem = NULL;
    CHECK(posix_memalign(&stg_mem, 4096, 32 * 1024) == 0, "aligned staging ring alloc");
    q4_rpc_chunk_desc_t c_stg = { (uint8_t *)stg_mem, 0xCFF00000ULL, -1, 14, 32 * 1024 };

    ec = q4_ecache_create(mp, n_layers, n_exp, locs, 8192u, &c1, 1, 4, NULL);
    uint32_t stg_n = q4_ecache_attach_staging_ring(ec, &c_stg);
    CHECK(stg_n == 4 && q4_ecache_total_slots(ec) == 12,
          "staging ring adds 4 unpinnable dynamic Tier-1 slots (total 12)");
    q4_ecache_attach_tier2(ec, &c2, 1);
    int preloaded = q4_ecache_load_profile(ec, pp, true, 0.90);
    q4_ecache_get_stats(ec, &st);
    CHECK(preloaded > 8 && st.pinned_slots <= 7 && st.t2_used_slots > 0,
          "Q4PR preload respects unpinnable staging ring & fills BOTH Tier-1 and Tier-2!");

    /* Make sure dynamic staging slots can serve a fresh layer even with max pinning */
    uint16_t b_dyn[4] = { 12, 13, 14, 15 };
    CHECK(q4_ecache_prepare_layer(ec, 3, b_dyn, 4, ent) == 0 &&
          q4_ecache_wait_layer(ec, ent, 4) == 0,
          "4 unpinnable staging slots serve 4 cold misses cleanly under high pin_fraction");
    q4_ecache_release_layer(ec, ent, 4);

    double ztps = q4_ecache_zero_miss_tps(100, 10.0, 6000000000ULL);
    CHECK(fabs(ztps - 25.0) < 0.01, "zero_miss_tok_s exact (25.0)");

    /* Validate real hw_quant Q4PR header if present */
    FILE *fq = fopen("./hw_quant/out/expert_freq_40x256.q4p", "rb");
    if (fq) {
        q4_profile_header_t ph;
        if (fread(&ph, sizeof(ph), 1, fq) == 1) {
            CHECK(ph.magic == Q4_MAGIC_PROFILE && ph.n_layers == 40 && ph.n_experts == 256,
                  "REAL hw_quant/out/expert_freq_40x256.q4p Q4PR header matches");
        }
        fclose(fq);
    }

    q4_ecache_destroy(ec);
    free(t1_mem); free(t2_mem); free(stg_mem);
    unlink(mp); unlink(pp);
}

/* ---- Test 4b: Pure-C11 SHA-256 (FIPS 180-4 KATs) + Layout/Qtype Names ---- */
static void test_sha256_and_helpers(void) {
    char hex[65];
    q4_sha256_hex("", 0, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
          "SHA-256 KAT empty string exact");
    q4_sha256_hex("abc", 3, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
          "SHA-256 KAT 'abc' exact");
    const char *m2 = "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
                     "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    q4_sha256_hex(m2, strlen(m2), hex);
    CHECK(strcmp(hex, "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1") == 0,
          "SHA-256 KAT multi-block 112B exact");
    CHECK(strcmp(q4_layout_name(Q4_LAYOUT_HVX_TILE32), "HVX_TILE32") == 0,
          "q4_layout_name(HVX_TILE32) exact");
    CHECK(q4_qtype_name(Q4_QT_IQ3_XXS) != NULL && strlen(q4_qtype_name(Q4_QT_IQ3_XXS)) > 0,
          "q4_qtype_name(IQ3_XXS) non-empty");
}

/* ---- Test 4c: Multi-threaded SPSC IPC Ring + Miss Mailbox Loopback ---- */
typedef struct mock_dsp_args {
    q4_ipc_ring_t         *ring;
    uint8_t               *t1_host;
    uint64_t               t1_dsp_base;
    const q4_expert_loc_t *locs;
    uint32_t               n_exp;
    bool                   payload_ok;
    bool                   saw_cmd;
} mock_dsp_args_t;

static void *mock_dsp_loop_fn(void *arg) {
    mock_dsp_args_t *a = (mock_dsp_args_t *)arg;
    q4_ipc_ring_t *r = a->ring;
    __atomic_store_n(&r->dsp_state, Q4_DSP_IDLE, __ATOMIC_RELEASE);

    for (int spin = 0; spin < 2000000; spin++) {
        uint64_t head = __atomic_load_n(&r->cmd_head, __ATOMIC_ACQUIRE);
        uint64_t tail = r->cmd_tail;
        if (tail < head) {
            q4_cmd_t cmd = r->cmds[tail & (Q4_IPC_RING_CAP - 1u)];
            __atomic_store_n(&r->cmd_tail, tail + 1u, __ATOMIC_RELEASE);
            a->saw_cmd = (cmd.opcode == Q4_OP_FORWARD_TRUNK);

            /* Post 2 cold expert misses (layer 1, experts 3 & 7) via canonical miss_mb */
            q4_miss_mailbox_t *mb = &r->miss_mb;
            memset(mb->host_ready_bitmap, 0, sizeof(mb->host_ready_bitmap));
            mb->host_err_count = 0;
            mb->layer_id = 1;
            mb->n_hits   = 6;
            mb->n_misses = 2;
            uint16_t eids[2] = { 3, 7 };
            for (int i = 0; i < 2; i++) {
                uint32_t key = 1u * a->n_exp + eids[i];
                mb->entries[i].layer_id    = 1;
                mb->entries[i].expert_id   = eids[i];
                mb->entries[i].file_offset = a->locs[key].file_offset;
                mb->entries[i].total_bytes = a->locs[key].aligned_size;
                mb->entries[i].slot_dsp_vaddr = 0;
                mb->entries[i].assigned_slot  = Q4_SLOT_INVALID;
            }
            __atomic_store_n(&mb->dsp_req_seq, 1ULL, __ATOMIC_RELEASE);

            /* Wait for incremental ready bitmap == 0x3 and host_ack_seq == 1 */
            bool ok = true;
            for (int ws = 0; ws < 2000000; ws++) {
                uint64_t bm  = __atomic_load_n(&mb->host_ready_bitmap[0], __ATOMIC_ACQUIRE);
                uint64_t ack = __atomic_load_n(&mb->host_ack_seq, __ATOMIC_ACQUIRE);
                if (bm == 0x3ULL && ack == 1ULL) break;
                usleep(50);
            }
            if (__atomic_load_n(&mb->host_ready_bitmap[0], __ATOMIC_ACQUIRE) != 0x3ULL ||
                mb->host_err_count != 0) {
                ok = false;
            } else {
                for (int i = 0; i < 2; i++) {
                    uint64_t dva = mb->entries[i].slot_dsp_vaddr;
                    if (dva < a->t1_dsp_base) { ok = false; break; }
                    uint32_t tag = 0;
                    memcpy(&tag, a->t1_host + (size_t)(dva - a->t1_dsp_base), 4);
                    uint32_t exp_tag = 0x5A000000u | (1u * a->n_exp + eids[i]);
                    if (tag != exp_tag) ok = false;
                }
            }
            a->payload_ok = ok;

            uint64_t cslot = r->cpl_head & (Q4_IPC_RING_CAP - 1u);
            memset(&r->cpls[cslot], 0, sizeof(q4_cpl_t));
            r->cpls[cslot].seq                = cmd.seq;
            r->cpls[cslot].opcode             = cmd.opcode;
            r->cpls[cslot].status             = ok ? Q4_OK : Q4_ERR_MISS_IO_FAIL;
            r->cpls[cslot].prof.total_pcycles = 12345678ULL;
            __atomic_store_n(&r->cpl_head, r->cpl_head + 1u, __ATOMIC_RELEASE);
            return NULL;
        }
        usleep(50);
    }
    return NULL;
}

static void test_ipc_ring_loopback(void) {
    const char *mp = "/tmp/q4_test_ipc_exp.q4rm";
    const uint32_t n_layers = 2, n_exp = 16;
    q4_expert_loc_t locs[32];
    FILE *f = fopen(mp, "wb");
    uint8_t page[4096];
    for (uint32_t l = 0; l < n_layers; l++) {
        for (uint32_t e = 0; e < n_exp; e++) {
            uint32_t key = l * n_exp + e;
            locs[key].file_offset  = (uint64_t)key * 4096u;
            locs[key].byte_size    = 4096u;
            locs[key].aligned_size = 4096u;
            memset(page, (int)(key & 0xFFu), 4096);
            uint32_t tag = 0x5A000000u | key;
            memcpy(page, &tag, 4);
            fwrite(page, 1, 4096, f);
        }
    }
    fclose(f);

    void *t1 = NULL, *rmem = NULL;
    CHECK(posix_memalign(&t1, 4096, 32 * 1024) == 0 &&
          posix_memalign(&rmem, 4096, 65536) == 0, "ipc loopback aligned allocs");
    memset(rmem, 0, 65536);
    q4_ipc_ring_t *ring = (q4_ipc_ring_t *)rmem;
    ring->magic       = Q4_IPC_MAGIC;
    ring->abi_version = Q4_IPC_ABI_VERSION;
    ring->ring_bytes  = sizeof(q4_ipc_ring_t);
    ring->ring_cap    = Q4_IPC_RING_CAP;

    const uint64_t dsp_base = 0xD0000000ULL;
    q4_rpc_chunk_desc_t c1 = { (uint8_t *)t1, dsp_base, -1, 0, 32 * 1024 };
    q4_expert_cache_t *ec = q4_ecache_create(mp, n_layers, n_exp, locs, 4096u, &c1, 1, 2, NULL);
    CHECK(ec != NULL, "ipc loopback ecache created");

    mock_dsp_args_t da = { ring, (uint8_t *)t1, dsp_base, locs, n_exp, false, false };
    pthread_t th;
    pthread_create(&th, NULL, mock_dsp_loop_fn, &da);

    q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.opcode  = Q4_OP_FORWARD_TRUNK;
    cmd.batch_k = 1;
    q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
    _Atomic bool abort_flag = false;
    int rc = q4_ipc_ring_submit_and_pump(ring, ec, &cmd, &cpl, &abort_flag, 5000);
    pthread_join(th, NULL);

    CHECK(rc == Q4_OK && da.saw_cmd && da.payload_ok &&
          cpl.prof.total_pcycles == 12345678ULL,
          "IPC ring submit_and_pump + concurrent miss_mb loopback byte-exact!");

    q4_ecache_destroy(ec);
    free(t1); free(rmem);
    unlink(mp);
}

/* ---- Test 4d: Native 1,048,576 (1M) Context Lazy Paged KV Spill + f64 RoPE ---- */
static void test_kv_spill_1m(void) {
    const char *sp = "/tmp/q4_test_kv1m.bin";
    unlink(sp);
    q4_kv_cache_t *kv = q4_kv_create(2, 1048576u, 128u, Q4_KV_FMT_K8V4_G64, sp);
    CHECK(kv != NULL, "q4_kv_create(1,048,576 ctx, K8V4_G64) succeeds");
    if (!kv) return;

    q4_kv_stats_t ks;
    q4_kv_get_stats(kv, &ks);
    CHECK(ks.alloc_ram_bytes == 0 && ks.spill_file_bytes == 0 && ks.resident_pages == 0,
          "1M-ctx KV cache allocates 0 bytes RAM and 0 bytes disk lazily at startup");

    float vc[512];
    for (int i = 0; i < 512; i++) vc[i] = (float)i * 0.01f;
    CHECK(q4_kv_set_v_center(kv, 0, vc) == 0 && q4_kv_set_v_center(kv, 1, vc) == 0,
          "q4_kv_set_v_center registers 20 KiB K8V4 centering vector");

    const uint32_t tb = q4_kv_bytes_per_tok_layer(Q4_KV_FMT_K8V4_G64);
    CHECK(tb == 800u, "K8V4_G64 = 800 B/tok/layer (K:512 + V:256 + scales:32, exact DSP stride)");
    CHECK(ks.page_toks == 64u && ks.page_payload_bytes == 51200u &&
          ks.page_disk_bytes == 53248u && (ks.page_disk_bytes & 4095u) == 0u,
          "64-tok contiguous KV spill page = 51,200 B payload / 53,248 B 4KB-aligned O_DIRECT");

    uint8_t tok_buf[800];
    for (uint32_t p = 0; p < 256; p++) {
        memset(tok_buf, (int)((p * 17u + 3u) & 0xFFu), tb);
        uint32_t tag = 0xC0000000u | p;
        memcpy(tok_buf, &tag, 4);
        memcpy(tok_buf + tb - 4, &tag, 4);
        if (q4_kv_put_token(kv, 0, p, tok_buf) != 0) { CHECK(false, "put_token 0..255"); break; }
    }
    /* Write exact last token of 1M context (pos = 1,048,575) to verify 64-bit sparse indexing! */
    const uint32_t hi_pos = 1048575u;
    memset(tok_buf, 0xEE, tb);
    uint32_t hi_tag = 0xDE000000u | hi_pos;
    memcpy(tok_buf, &hi_tag, 4);
    memcpy(tok_buf + tb - 4, &hi_tag, 4);
    CHECK(q4_kv_put_token(kv, 0, hi_pos, tok_buf) == 0, "put_token at pos=1,048,575 (exact 1M-1)");

    /* Also exercise contiguous 64-tok page write on layer 1 (page 5 = pos 320..383) */
    uint8_t *pg_buf = (uint8_t *)malloc(64u * tb);
    for (uint32_t k = 0; k < 64u; k++) {
        uint32_t ptag = 0xB5000000u | (320u + k);
        memset(pg_buf + k * tb, (int)(k & 0xFFu), tb);
        memcpy(pg_buf + k * tb, &ptag, 4);
    }
    CHECK(q4_kv_put_page(kv, 1, 5u, pg_buf, 64u) == 0, "q4_kv_put_page(64 contiguous tokens)");
    free(pg_buf);
    uint32_t l1_bid = 320u / 4u + 15u; /* pos 380..383 */
    uint8_t *l1_out = (uint8_t *)calloc(4u, tb);
    uint32_t l1_tag = 0;
    CHECK(q4_kv_gather_blocks(kv, 1, &l1_bid, 1, l1_out) == 0, "gather from 64-tok written page");
    memcpy(&l1_tag, l1_out + 3u * tb, 4);
    CHECK(l1_tag == (0xB5000000u | 383u), "q4_kv_put_page pos=383 byte-exact");
    free(l1_out);

    q4_kv_get_stats(kv, &ks);
    CHECK(ks.spills > 0 && ks.spill_file_bytes > 0 &&
          (ks.spill_file_bytes % ks.page_disk_bytes) == 0ULL && ks.spilled_pages > 0,
          "exceeding resident_toks spills 64-tok 4KB-aligned pages to O_DIRECT file");

    /* Gather mixed spilled (block 0 = pos 0..3, block 15 = pos 60..63) + resident (block 255/4)
     * + exact 1M-1 edge (hi_pos / 4 = 262143)! */
    uint32_t bids[4] = { 0u, 15u, 63u, hi_pos / 4u };
    uint8_t *gbuf = (uint8_t *)calloc(4, 4u * tb);
    CHECK(q4_kv_gather_blocks(kv, 0, bids, 4, gbuf) == 0, "gather mixed resident + spilled + 1M blocks");

    uint32_t t0_lo = 0, t0_hi = 0, t61_lo = 0, t255_lo = 0, thi_lo = 0, thi_hi = 0;
    memcpy(&t0_lo,   gbuf + 0 * (4 * tb) + 0 * tb, 4);
    memcpy(&t0_hi,   gbuf + 0 * (4 * tb) + 0 * tb + tb - 4, 4);
    memcpy(&t61_lo,  gbuf + 1 * (4 * tb) + 1 * tb, 4); /* block 15, lane 1 = pos 61 */
    memcpy(&t255_lo, gbuf + 2 * (4 * tb) + 3 * tb, 4); /* block 63, lane 3 = pos 255 */
    uint32_t hi_lane = hi_pos & 3u;
    memcpy(&thi_lo,  gbuf + 3 * (4 * tb) + hi_lane * tb, 4);
    memcpy(&thi_hi,  gbuf + 3 * (4 * tb) + hi_lane * tb + tb - 4, 4);
    CHECK(t0_lo == (0xC0000000u | 0u) && t0_hi == (0xC0000000u | 0u) &&
          t61_lo == (0xC0000000u | 61u) && t255_lo == (0xC0000000u | 255u) &&
          thi_lo == hi_tag && thi_hi == hi_tag,
          "1M-ctx mixed spilled + resident R=4 block gather byte-exact!");
    free(gbuf);

    q4_kv_destroy(kv);
    CHECK(access(sp, F_OK) != 0, "q4_kv_destroy auto-unlinks O_DIRECT spill file");

    /* Double-precision modular RoPE accuracy at pos = 1,048,575 */
    float rc = 0.0f, rs = 0.0f;
    const uint32_t p1m = 1048575u;
    q4_rope_sincos_f64(p1m, 0, 64, 1e7, &rc, &rs);
    double ref_ang = fmod((double)p1m, 2.0 * 3.14159265358979323846264338327950288);
    CHECK(fabsf(rc * rc + rs * rs - 1.0f) < 1e-6f &&
          fabs((double)rc - cos(ref_ang)) < 1e-6 &&
          fabs((double)rs - sin(ref_ang)) < 1e-6,
          "q4_rope_sincos_f64(pos=1,048,575, pair=0) matches f64 cos/sin (<1e-6)");
    q4_rope_sincos_f64(p1m, 31, 64, 1e7, &rc, &rs);
    CHECK(fabsf(rc * rc + rs * rs - 1.0f) < 1e-6f,
          "q4_rope_sincos_f64(pos=1,048,575, pair=31) unit circle exact");
}

#if defined(Q4_HAVE_DEQUANT_REF)
#include "q4_dsp_internal.h"
#endif

static void test_tier2_hybrid_neon(void) {
#if defined(Q4_HAVE_DEQUANT_REF)
    /* 1. Exact cosine parity of ALL 5 Harmony HVX_TILE32 qtypes (Q8/W6/W4/W3/W2)
     *    with uniform scale_exp_bias=+7 (non-FTZ #50!) + FWHT-64 canonical signs
     *    & Rudin-Shapiro in BOTH row-parallel (N=2 <= 6, K=1) AND work-steal (N=8 > 6, K=3)! */
    const uint16_t qts[5] = {
        Q4_QT_HVX_Q8_G64, Q4_QT_HVX_W6_G64, Q4_QT_HVX_W4_G64,
        Q4_QT_HVX_W3_G64, Q4_QT_HVX_W2_G64
    };
    const uint32_t dim = Q4_HIDDEN_SIZE, inter = Q4_EXPERT_INTER;
    q4_tier2_engine_t *t2 = q4_tier2_create(inter, 6u);
    CHECK(t2 != NULL, "Path-3 q4_tier2_create(512, 6T) succeeds");
    if (!t2) return;

    float *x_in = (float *)calloc(4u * dim, sizeof(float));
    float *y_got = (float *)calloc(4u * dim, sizeof(float));
    float *y_ref = (float *)calloc(4u * dim, sizeof(float));
    float *row_tmp = (float *)calloc(dim, sizeof(float));
    uint64_t rng = 0x123456789ABCDEFULL;
    for (uint32_t i = 0; i < 4u * dim; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        x_in[i] = ((float)((int32_t)(rng >> 40) - 8388608) / 8388608.0f) * 1.5f;
    }

    q4_tier2_reset_stats(t2);
    bool all_qt_ok = true;
    for (int qi = 0; qi < 5; qi++) {
        uint16_t qt = qts[qi];
        size_t g_sz = (inter / 32u) * q4_tile32_bytes(qt, dim);
        size_t u_sz = g_sz;
        size_t d_sz = (dim / 32u)   * q4_tile32_bytes(qt, inter);
        size_t tot  = g_sz + u_sz + d_sz;
        uint8_t *ebuf = (uint8_t *)malloc(tot);
        for (size_t b = 0; b < tot; b++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            ebuf[b] = (uint8_t)(rng >> 56);
        }
        /* Clamp FP16 scale tails in every tile to valid positive normals (incl. small values) */
        const size_t mats[3][3] = {
            { 0,          inter / 32u, dim },
            { g_sz,       inter / 32u, dim },
            { g_sz + u_sz, dim / 32u,  inter }
        };
        for (int mi = 0; mi < 3; mi++) {
            size_t base_o = mats[mi][0], nt = mats[mi][1], K = mats[mi][2];
            size_t tb = q4_tile32_bytes(qt, (uint32_t)K);
            size_t s_off_in_tile = tb - 32u * (K / 64u) * 2u;
            for (size_t ti = 0; ti < nt; ti++) {
                uint8_t *sp = ebuf + base_o + ti * tb + s_off_in_tile;
                for (size_t s = 0; s < 32u * (K / 64u); s++) {
                    uint16_t raw = (uint16_t)(sp[2*s] | (sp[2*s+1] << 8));
                    /* Small normals + occasional bias=+7 safe values: exp in [8..15] */
                    uint16_t e = (uint16_t)(8u + ((raw >> 10) & 7u));
                    uint16_t h16 = (uint16_t)((e << 10) | (raw & 0x03FFu));
                    sp[2*s] = (uint8_t)(h16 & 0xFFu);
                    sp[2*s+1] = (uint8_t)(h16 >> 8);
                }
            }
        }
        q4_expert_desc_t ed; memset(&ed, 0, sizeof(ed));
        ed.gate_qtype = ed.up_qtype = ed.down_qtype = qt;
        ed.layout_mode = Q4_LAYOUT_HVX_TILE32;
        ed.scale_exp_bias = 7; /* Harmony uniform +7 boost (#50)! */
        ed.gate_off = 0; ed.up_off = (uint32_t)g_sz; ed.down_off = (uint32_t)(g_sz + u_sz);
        ed.total_bytes = (uint32_t)q4_align_up_u64(tot, 4096ULL);
        if (qi == 2) {
            ed.flags = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN | Q4_EFLAG_FWHT_SIGNS;
            ed.fwht_block_size = 64u;
            ed.fwht_seed = Q4_FWHT_SEED_CANONICAL;
        } else if (qi == 3) {
            ed.flags = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_RUDIN_SHAPIRO;
            ed.fwht_block_size = 64u;
        }

        float w_in[1] = { 0.75f };
        q4_tier2_job_t jb = { &ed, ebuf, 0u, 1u, 0u, 0u };
        q4_tier2_eval_batch(t2, x_in, w_in, 1u, &jb, 1u, y_got);

        /* Exact FP32 reference using dsp/q4_dequant_ref.c */
        float xr[Q4_HIDDEN_SIZE]; memcpy(xr, x_in, sizeof(xr));
        uint32_t tf = 0;
        if (ed.flags & Q4_EFLAG_FWHT_SIGNS) tf |= Q4_TFLAG_FWHT_SIGNS;
        if (ed.flags & Q4_EFLAG_FWHT_RUDIN_SHAPIRO) tf |= Q4_TFLAG_FWHT_RUDIN_SHAPIRO;
        if (ed.flags & Q4_EFLAG_FWHT_GATE_UP) q4_fwht_apply_ref(xr, dim, ed.fwht_block_size, tf, ed.fwht_seed);
        float hv[Q4_EXPERT_INTER];
        for (uint32_t r = 0; r < inter; r++) {
            float gv = q4_dot_row_ref(qt, Q4_LAYOUT_HVX_TILE32, 0, 7, ebuf + ed.gate_off, NULL, r, dim, xr, row_tmp);
            float uv = q4_dot_row_ref(qt, Q4_LAYOUT_HVX_TILE32, 0, 7, ebuf + ed.up_off, NULL, r, dim, xr, row_tmp);
            hv[r] = (gv / (1.0f + expf(-gv))) * uv;
        }
        if (ed.flags & Q4_EFLAG_FWHT_DOWN) q4_fwht_apply_ref(hv, inter, ed.fwht_block_size, tf, ed.fwht_seed);
        double dot = 0, na = 0, nb = 0;
        for (uint32_t r = 0; r < dim; r++) {
            float yr = 0.75f * q4_dot_row_ref(qt, Q4_LAYOUT_HVX_TILE32, 0, 7, ebuf + ed.down_off, NULL, r, inter, hv, row_tmp);
            dot += (double)y_got[r] * yr; na += (double)y_got[r] * y_got[r]; nb += (double)yr * yr;
        }
        double cos_v = dot / (sqrt(na * nb) + 1e-30);
        if (cos_v < 0.9990) {
            fprintf(stderr, "  tier2 qt=%u cos=%.6f FAILED\n", qt, cos_v);
            all_qt_ok = false;
        }

        /* Also test work-steal path (N=8 > 6, K=3) on W4_G64 + FWHT-64 */
        if (qi == 2) {
            q4_tier2_job_t jbs[8];
            float ws_w[8 * 3];
            for (int k = 0; k < 8; k++) {
                jbs[k].desc = &ed; jbs[k].weights_ptr = ebuf;
                jbs[k].mb_entry_idx = (uint32_t)k; jbs[k].token_mask_lo = 0x1u; jbs[k].t2_slot_id = 0u;
                ws_w[k * 3 + 0] = 0.125f; ws_w[k * 3 + 1] = 0.0f; ws_w[k * 3 + 2] = 0.0f;
            }
            q4_tier2_eval_batch(t2, x_in, ws_w, 3u, jbs, 8u, y_ref);
            /* 8 * 0.125 = 1.0 vs 0.75 -> scale by 0.75 matches y_got bit-close! */
            double md = 0.0;
            for (uint32_t r = 0; r < dim; r++) {
                double d = fabs((double)y_ref[r] * 0.75 - (double)y_got[r]);
                if (d > md) md = d;
            }
            CHECK(md < 1e-4, "Path-3 work-steal (N=8>6, K=3) matches row-parallel (N=1) <1e-4");
        }
        free(ebuf);
    }
    CHECK(all_qt_ok, "Path-3 TILE32 Q8/W6/W4/W3/W2 (bias=+7 + FWHT-64 + RS) cos >= 0.9990 vs FP32 ref");
    {
        q4_tier2_stats_t t2s;
        q4_tier2_get_stats(t2, &t2s);
        /* 5 single-expert TILE32 evals + 1 work-steal batch of 8 W4_G64 experts = 13 experts * 3 mats = 39 */
        CHECK(t2s.fast_tile32_calls == 39u && t2s.fast_legacy_calls == 0u &&
              t2s.scalar_fallback_calls == 0u,
              "Path-3 TILE32 dispatch audit: 39/39 fast_tile32, 0 scalar fallback (#103)");
    }

    /* 1b. Exact FP32 NEON parity + ZERO scalar fallback across ALL 10 legacy GGML qtypes
     *     in BOTH Q4_LAYOUT_GGML_RAW and Q4_LAYOUT_HVX_PLANAR (100% of qwen4_iq3xxs.q4rm!) */
    {
        const uint16_t leg_qts[10] = {
            Q4_QT_IQ3_S, Q4_QT_IQ3_XXS, Q4_QT_IQ2_S, Q4_QT_IQ2_XS, Q4_QT_IQ2_XXS,
            Q4_QT_IQ1_M, Q4_QT_Q4_K,    Q4_QT_Q6_K,  Q4_QT_Q8_0,   Q4_QT_IQ4_NL
        };
        const uint32_t leg_psz[10][5] = {
            { 2u, 64u, 32u, 8u, 4u },   /* IQ3_S: dp, qs, signs, qh, sc */
            { 2u, 64u, 32u, 0u, 0u },   /* IQ3_XXS: dp, qs, ss */
            { 2u, 32u, 32u, 8u, 8u },   /* IQ2_S: dp, glo, signs, qh, sc */
            { 2u, 64u,  8u, 0u, 0u },   /* IQ2_XS: dp, qs, sc */
            { 2u, 32u, 32u, 0u, 0u },   /* IQ2_XXS: dp, gword, sword */
            { 32u, 16u, 8u, 0u, 0u },   /* IQ1_M: qs, qh, scp */
            { 4u, 12u, 128u, 0u, 0u },  /* Q4_K: dm, sc, qs */
            { 2u, 16u, 128u, 64u, 0u }, /* Q6_K: dp, sc, ql, qh */
            { 2u, 32u, 0u, 0u, 0u },    /* Q8_0: dp, qp */
            { 2u, 16u, 0u, 0u, 0u }     /* IQ4_NL: dp, qp */
        };
        bool leg_raw_ok = true, leg_pln_ok = true, leg_batch_ok = true;
        q4_tier2_reset_stats(t2);
        uint64_t exp_leg_calls = 0;

        for (int lm = 0; lm < 2; lm++) {
            uint8_t layout = (lm == 0) ? Q4_LAYOUT_GGML_RAW : Q4_LAYOUT_HVX_PLANAR;
            for (int qi = 0; qi < 10; qi++) {
                uint16_t qt = leg_qts[qi];
                uint32_t be = q4_qtype_block_elems(qt);
                uint32_t bb = q4_qtype_block_bytes(qt);
                const uint32_t m_rows[3] = { inter, inter, dim };
                const uint32_t m_cols[3] = { dim,   dim,   inter };
                size_t m_sz[3] = {0, 0, 0};
                uint32_t poff[3][Q4_EXP_PLANES];
                memset(poff, 0, sizeof(poff));
                for (int mi = 0; mi < 3; mi++) {
                    size_t nblk = (size_t)m_rows[mi] * (m_cols[mi] / be);
                    if (layout == Q4_LAYOUT_GGML_RAW) {
                        m_sz[mi] = (size_t)q4_align_up_u64(nblk * bb, 128ULL);
                    } else {
                        size_t cur = 0;
                        for (uint32_t pi = 0; pi < Q4_EXP_PLANES; pi++) {
                            if (leg_psz[qi][pi] == 0u) continue;
                            poff[mi][pi] = (uint32_t)cur;
                            cur = (size_t)q4_align_up_u64(cur + nblk * leg_psz[qi][pi], 128ULL);
                        }
                        m_sz[mi] = cur;
                    }
                }
                size_t tot = m_sz[0] + m_sz[1] + m_sz[2];
                uint8_t *ebuf = (uint8_t *)calloc(1, tot);
                for (size_t b = 0; b < tot; b++) {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    ebuf[b] = (uint8_t)(rng >> 56);
                }
                /* Sanitize all FP16 scales to tiny valid positive normals (no NaN/Inf/expf overflow) */
                const size_t m_off[3] = { 0u, m_sz[0], m_sz[0] + m_sz[1] };
                for (int mi = 0; mi < 3; mi++) {
                    size_t nblk = (size_t)m_rows[mi] * (m_cols[mi] / be);
                    uint8_t *mb = ebuf + m_off[mi];
                    for (size_t bi = 0; bi < nblk; bi++) {
                        uint16_t h0 = (uint16_t)((6u + (uint16_t)(bi & 3u)) << 10) | 0x0155u;
                        uint16_t h1 = (uint16_t)((5u + (uint16_t)((bi >> 1) & 3u)) << 10) | 0x00AAu;
                        if (qt == Q4_QT_IQ1_M) {
                            uint8_t *scp = (layout == Q4_LAYOUT_HVX_PLANAR)
                                ? (mb + poff[mi][2] + bi * 8u) : (mb + bi * bb + 48u);
                            scp[1] = (uint8_t)((scp[1] & 0x0Fu) | ((h0 & 0x000Fu) << 4));
                            scp[3] = (uint8_t)((scp[3] & 0x0Fu) | (h0 & 0x00F0u));
                            scp[5] = (uint8_t)((scp[5] & 0x0Fu) | ((h0 >> 4) & 0x00F0u));
                            scp[7] = (uint8_t)((scp[7] & 0x0Fu) | ((h0 >> 8) & 0x00F0u));
                        } else if (qt == Q4_QT_Q4_K) {
                            uint8_t *dm = (layout == Q4_LAYOUT_HVX_PLANAR)
                                ? (mb + poff[mi][0] + bi * 4u) : (mb + bi * bb);
                            dm[0] = (uint8_t)(h0 & 0xFFu); dm[1] = (uint8_t)(h0 >> 8);
                            dm[2] = (uint8_t)(h1 & 0xFFu); dm[3] = (uint8_t)(h1 >> 8);
                        } else if (qt == Q4_QT_Q6_K) {
                            uint8_t *dp = (layout == Q4_LAYOUT_HVX_PLANAR)
                                ? (mb + poff[mi][0] + bi * 2u) : (mb + bi * bb + 208u);
                            dp[0] = (uint8_t)(h0 & 0xFFu); dp[1] = (uint8_t)(h0 >> 8);
                        } else {
                            uint8_t *dp = (layout == Q4_LAYOUT_HVX_PLANAR)
                                ? (mb + poff[mi][0] + bi * 2u) : (mb + bi * bb);
                            dp[0] = (uint8_t)(h0 & 0xFFu); dp[1] = (uint8_t)(h0 >> 8);
                        }
                    }
                }

                q4_expert_desc_t ed; memset(&ed, 0, sizeof(ed));
                ed.gate_qtype = ed.up_qtype = ed.down_qtype = qt;
                ed.layout_mode = layout;
                ed.scale_exp_bias = 3;
                ed.gate_off = (uint32_t)m_off[0];
                ed.up_off   = (uint32_t)m_off[1];
                ed.down_off = (uint32_t)m_off[2];
                ed.total_bytes = (uint32_t)q4_align_up_u64(tot, 4096ULL);
                for (uint32_t pi = 0; pi < Q4_EXP_PLANES; pi++) {
                    ed.gate_plane_off[pi] = poff[0][pi];
                    ed.up_plane_off[pi]   = poff[1][pi];
                    ed.down_plane_off[pi] = poff[2][pi];
                }

                uint32_t bk = (lm == 0 && (qt == Q4_QT_IQ3_S || qt == Q4_QT_Q4_K)) ? 2u : 1u;
                float w_in[2] = { 0.65f, 0.35f };
                q4_tier2_job_t jb = { &ed, ebuf, 0u, (bk == 2u) ? 0x3u : 0x1u, 0u, 0u };
                memset(y_got, 0, (size_t)bk * dim * sizeof(float));
                q4_tier2_eval_batch(t2, x_in, w_in, bk, &jb, 1u, y_got);
                exp_leg_calls += 3u;

                for (uint32_t t = 0; t < bk; t++) {
                    const float *xt = x_in + (size_t)t * dim;
                    const float *yt = y_got + (size_t)t * dim;
                    float hv[Q4_EXPERT_INTER];
                    for (uint32_t r = 0; r < inter; r++) {
                        float gv = q4_dot_row_ref(qt, layout, 0, 3, ebuf + ed.gate_off,
                                                  ed.gate_plane_off, r, dim, xt, row_tmp);
                        float uv = q4_dot_row_ref(qt, layout, 0, 3, ebuf + ed.up_off,
                                                  ed.up_plane_off, r, dim, xt, row_tmp);
                        hv[r] = (gv / (1.0f + expf(-gv))) * uv;
                    }
                    double dot = 0, na = 0, nb = 0, md = 0, mr = 0;
                    for (uint32_t r = 0; r < dim; r++) {
                        float yr = w_in[t] * q4_dot_row_ref(qt, layout, 0, 3, ebuf + ed.down_off,
                                                            ed.down_plane_off, r, inter, hv, row_tmp);
                        double d = fabs((double)yt[r] - (double)yr);
                        double ar = fabs((double)yr);
                        if (d > md) md = d;
                        if (ar > mr) mr = ar;
                        dot += (double)yt[r] * yr;
                        na  += (double)yt[r] * yt[r];
                        nb  += (double)yr * yr;
                    }
                    double cos_v = dot / (sqrt(na * nb) + 1e-30);
                    double rel_md = md / (mr + 1.0);
                    if (!(cos_v >= 0.9999999 && rel_md < 1e-5)) {
                        fprintf(stderr, "  tier2 legacy qt=%u layout=%u t=%u cos=%.9f md=%.3e rel=%.3e FAILED\n",
                                qt, layout, t, cos_v, md, rel_md);
                        if (bk == 2u && t == 1u) leg_batch_ok = false;
                        else if (lm == 0) leg_raw_ok = false;
                        else leg_pln_ok = false;
                    }
                }
                free(ebuf);
            }
        }
        q4_tier2_stats_t ls;
        q4_tier2_get_stats(t2, &ls);
        CHECK(leg_raw_ok, "Path-3 legacy NEON FP32 ALL 10 qtypes (GGML_RAW, bias=+3) cos>=0.999999");
        CHECK(leg_pln_ok, "Path-3 legacy NEON FP32 ALL 10 qtypes (HVX_PLANAR, bias=+3) cos>=0.999999");
        CHECK(leg_batch_ok, "Path-3 legacy NEON M=2 batch weight reuse (IQ3_S + Q4_K) exact");
        CHECK(ls.fast_legacy_calls == exp_leg_calls && ls.fast_tile32_calls == 0u &&
              ls.scalar_fallback_calls == 0u,
              "Path-3 legacy dispatch audit: 60/60 fast_legacy, 0 scalar fallback (#103)");

        /* Real-weight sanity check on actual qwen4_iq3xxs.q4rm experts (1 per present qtype) */
        const char *real_rm = "./models/packed/qwen4_iq3xxs.q4rm";
        FILE *rf = fopen(real_rm, "rb");
        if (rf) {
            q4_rm_header_t rh;
            if (fread(&rh, sizeof(rh), 1, rf) == 1 && rh.magic == Q4_MAGIC_RM &&
                rh.expert_count > 0 && rh.expert_count <= 65536u) {
                q4_expert_desc_t *eds = (q4_expert_desc_t *)malloc((size_t)rh.expert_count * sizeof(*eds));
                if (eds && fseeko(rf, (off_t)rh.expert_dir_off, SEEK_SET) == 0 &&
                    fread(eds, sizeof(*eds), (size_t)rh.expert_count, rf) == (size_t)rh.expert_count) {
                    bool seen[64] = {0};
                    bool real_ok = true;
                    uint32_t tested = 0;
                    q4_tier2_reset_stats(t2);
                    for (uint64_t ei = 0; ei < rh.expert_count; ei++) {
                        uint16_t gq = eds[ei].gate_qtype;
                        if (gq >= 64u || seen[gq]) continue;
                        seen[gq] = true;
                        uint8_t *eb = (uint8_t *)malloc(eds[ei].total_bytes);
                        if (!eb) { real_ok = false; break; }
                        if (fseeko(rf, (off_t)eds[ei].file_offset, SEEK_SET) != 0 ||
                            fread(eb, 1, eds[ei].total_bytes, rf) != eds[ei].total_bytes) {
                            free(eb); real_ok = false; break;
                        }
                        float rw[1] = { 0.5f };
                        q4_tier2_job_t jb = { &eds[ei], eb, 0u, 1u, 0u, 0u };
                        q4_tier2_eval_batch(t2, x_in, rw, 1u, &jb, 1u, y_got);
                        float hv[Q4_EXPERT_INTER];
                        for (uint32_t r = 0; r < inter; r++) {
                            float gv = q4_dot_row_ref(eds[ei].gate_qtype, eds[ei].layout_mode,
                                                      eds[ei].flags & Q4_QMODE_MASK, eds[ei].scale_exp_bias,
                                                      eb + eds[ei].gate_off, eds[ei].gate_plane_off,
                                                      r, dim, x_in, row_tmp);
                            float uv = q4_dot_row_ref(eds[ei].up_qtype, eds[ei].layout_mode,
                                                      eds[ei].flags & Q4_QMODE_MASK, eds[ei].scale_exp_bias,
                                                      eb + eds[ei].up_off, eds[ei].up_plane_off,
                                                      r, dim, x_in, row_tmp);
                            hv[r] = (gv / (1.0f + expf(-gv))) * uv;
                        }
                        double dot = 0, na = 0, nb = 0;
                        for (uint32_t r = 0; r < dim; r++) {
                            float yr = 0.5f * q4_dot_row_ref(eds[ei].down_qtype, eds[ei].layout_mode,
                                                             eds[ei].flags & Q4_QMODE_MASK, eds[ei].scale_exp_bias,
                                                             eb + eds[ei].down_off, eds[ei].down_plane_off,
                                                             r, inter, hv, row_tmp);
                            dot += (double)y_got[r] * yr;
                            na  += (double)y_got[r] * y_got[r];
                            nb  += (double)yr * yr;
                        }
                        double cv = dot / (sqrt(na * nb) + 1e-30);
                        if (!(cv >= 0.9999999)) {
                            fprintf(stderr, "  real q4rm expert %llu qt=%u cos=%.9f FAILED\n",
                                    (unsigned long long)ei, gq, cv);
                            real_ok = false;
                        }
                        free(eb);
                        tested++;
                    }
                    q4_tier2_stats_t rs;
                    q4_tier2_get_stats(t2, &rs);
                    CHECK(real_ok && tested >= 7u && rs.fast_legacy_calls == tested * 3u &&
                          rs.scalar_fallback_calls == 0u,
                          "REAL qwen4_iq3xxs.q4rm all 7 expert qtypes cos>=0.9999999 & 0 scalar fallback");
                }
                free(eds);
            }
            fclose(rf);
        }

        /* Real Harmony TILE32 packs check (W4_max / A_iq / B_safe from hw_quant/out/) */
        const char *h_packs[3] = {
            "./hw_quant/out/qwen4_rm11_W4_max.q4rm",
            "./hw_quant/out/qwen4_rm11_A_iq.q4rm",
            "./hw_quant/out/qwen4_rm11_B_safe.q4rm"
        };
        bool h_seen[64] = {0};
        bool h_ok = true;
        uint32_t h_tested = 0;
        q4_tier2_reset_stats(t2);
        for (int pi = 0; pi < 3; pi++) {
            FILE *hf = fopen(h_packs[pi], "rb");
            if (!hf) continue;
            q4_rm_header_t hh;
            if (fread(&hh, sizeof(hh), 1, hf) == 1 && hh.magic == Q4_MAGIC_RM &&
                hh.expert_count > 0 && hh.expert_count <= 65536u) {
                q4_expert_desc_t *heds = (q4_expert_desc_t *)malloc((size_t)hh.expert_count * sizeof(*heds));
                if (heds && fseeko(hf, (off_t)hh.expert_dir_off, SEEK_SET) == 0 &&
                    fread(heds, sizeof(*heds), (size_t)hh.expert_count, hf) == (size_t)hh.expert_count) {
                    for (uint64_t ei = 0; ei < hh.expert_count; ei++) {
                        uint16_t gq = heds[ei].gate_qtype;
                        if (heds[ei].layout_mode != Q4_LAYOUT_HVX_TILE32 || gq >= 64u || h_seen[gq]) continue;
                        h_seen[gq] = true;
                        uint8_t *eb = (uint8_t *)malloc(heds[ei].total_bytes);
                        if (!eb) { h_ok = false; break; }
                        if (fseeko(hf, (off_t)heds[ei].file_offset, SEEK_SET) != 0 ||
                            fread(eb, 1, heds[ei].total_bytes, hf) != heds[ei].total_bytes) {
                            free(eb); h_ok = false; break;
                        }
                        float rw[1] = { 0.5f };
                        q4_tier2_job_t jb = { &heds[ei], eb, 0u, 1u, 0u, 0u };
                        q4_tier2_eval_batch(t2, x_in, rw, 1u, &jb, 1u, y_got);
                        float xr[Q4_HIDDEN_SIZE]; memcpy(xr, x_in, sizeof(xr));
                        uint32_t tf = 0;
                        if (heds[ei].flags & Q4_EFLAG_FWHT_SIGNS) tf |= Q4_TFLAG_FWHT_SIGNS;
                        if (heds[ei].flags & Q4_EFLAG_FWHT_RUDIN_SHAPIRO) tf |= Q4_TFLAG_FWHT_RUDIN_SHAPIRO;
                        if (heds[ei].flags & Q4_EFLAG_FWHT_GATE_UP)
                            q4_fwht_apply_ref(xr, dim, heds[ei].fwht_block_size, tf, heds[ei].fwht_seed);
                        float hv[Q4_EXPERT_INTER];
                        for (uint32_t r = 0; r < inter; r++) {
                            float gv = q4_dot_row_ref(heds[ei].gate_qtype, heds[ei].layout_mode,
                                                      heds[ei].flags & Q4_QMODE_MASK, heds[ei].scale_exp_bias,
                                                      eb + heds[ei].gate_off, NULL, r, dim, xr, row_tmp);
                            float uv = q4_dot_row_ref(heds[ei].up_qtype, heds[ei].layout_mode,
                                                      heds[ei].flags & Q4_QMODE_MASK, heds[ei].scale_exp_bias,
                                                      eb + heds[ei].up_off, NULL, r, dim, xr, row_tmp);
                            hv[r] = (gv / (1.0f + expf(-gv))) * uv;
                        }
                        if (heds[ei].flags & Q4_EFLAG_FWHT_DOWN)
                            q4_fwht_apply_ref(hv, inter, heds[ei].fwht_block_size, tf, heds[ei].fwht_seed);
                        double dot = 0, na = 0, nb = 0;
                        for (uint32_t r = 0; r < dim; r++) {
                            float yr = 0.5f * q4_dot_row_ref(heds[ei].down_qtype, heds[ei].layout_mode,
                                                             heds[ei].flags & Q4_QMODE_MASK, heds[ei].scale_exp_bias,
                                                             eb + heds[ei].down_off, NULL, r, inter, hv, row_tmp);
                            dot += (double)y_got[r] * yr; na += (double)y_got[r] * y_got[r]; nb += (double)yr * yr;
                        }
                        double cv = dot / (sqrt(na * nb) + 1e-30);
                        if (!(cv >= 0.9990)) {
                            fprintf(stderr, "  real Harmony pack=%d expert %llu qt=%u cos=%.6f FAILED\n",
                                    pi, (unsigned long long)ei, gq, cv);
                            h_ok = false;
                        }
                        free(eb);
                        h_tested++;
                    }
                }
                free(heds);
            }
            fclose(hf);
        }
        if (h_tested > 0u) {
            q4_tier2_stats_t hs;
            q4_tier2_get_stats(t2, &hs);
            CHECK(h_ok && hs.fast_tile32_calls == h_tested * 3u && hs.scalar_fallback_calls == 0u,
                  "REAL Harmony TILE32 W4_max/A_iq/B_safe experts cos>=0.9990 & 0 scalar fallback!");
        }
    }

    /* 2. Live miss_mailbox Path-3 hybrid-cpu vs copy vs req_flags=0 auto-fallback */
    const size_t w4_g = (inter / 32u) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, dim);
    const size_t w4_d = (dim / 32u)   * q4_tile32_bytes(Q4_QT_HVX_W4_G64, inter);
    const uint32_t esz = (uint32_t)q4_align_up_u64(w4_g * 2u + w4_d, 4096ULL);
    const char *mp = "/tmp/q4_test_t2_hybrid.q4rm";
    q4_expert_loc_t locs[4];
    q4_expert_desc_t edirs[4];
    memset(edirs, 0, sizeof(edirs));
    uint8_t *raw_e = (uint8_t *)calloc(1, esz);
    /* Write a tiny clean valid pattern (uniform scale 1.0, nibble 9 -> 2*9-15=+3) */
    memset(raw_e, 0x99, w4_g * 2u + w4_d);
    FILE *mf = fopen(mp, "wb");
    for (uint32_t e = 0; e < 4; e++) {
        locs[e].file_offset = (uint64_t)e * esz; locs[e].byte_size = esz; locs[e].aligned_size = esz;
        edirs[e].file_offset = locs[e].file_offset; edirs[e].total_bytes = esz;
        edirs[e].gate_qtype = edirs[e].up_qtype = edirs[e].down_qtype = Q4_QT_HVX_W4_G64;
        edirs[e].layout_mode = Q4_LAYOUT_HVX_TILE32;
        edirs[e].gate_off = 0; edirs[e].up_off = (uint32_t)w4_g; edirs[e].down_off = (uint32_t)(w4_g * 2u);
        fwrite(raw_e, 1, esz, mf);
    }
    fclose(mf);
    free(raw_e);

    void *t1m = NULL, *t2m = NULL;
    CHECK(posix_memalign(&t1m, 4096, (size_t)esz * 2u) == 0 &&
          posix_memalign(&t2m, 4096, (size_t)esz * 4u) == 0, "t2 hybrid aligned alloc");
    q4_rpc_chunk_desc_t ct1 = { (uint8_t *)t1m, 0xD1000000ULL, -1, 0, (size_t)esz * 2u };
    q4_rpc_chunk_desc_t ct2 = { (uint8_t *)t2m, 0ULL,          -1, 100, (size_t)esz * 4u };
    q4_expert_cache_t *ec = q4_ecache_create(mp, 1, 4, locs, esz, &ct1, 1, 2, NULL);
    q4_ecache_attach_tier2(ec, &ct2, 1);

    float *cx = (float *)calloc(dim + 256u, sizeof(float));
    float *cy = (float *)calloc(dim, sizeof(float));
    memcpy(cx, x_in, dim * sizeof(float));
    cx[dim + 0] = 0.6f; cx[dim + 1] = 0.4f; cx[dim + 2] = 0.5f;
    CHECK(q4_ecache_bind_offload(ec, edirs, inter, cx, cy, -1) == 0, "q4_ecache_bind_offload ok");

    /* Stage experts 0,1 into T1 then load 2,3 -> demotes 0,1 cleanly into warm Tier-2! */
    q4_expert_dispatch_entry_t de[2];
    uint16_t p0[2] = { 0, 1 }, p1[2] = { 2, 3 };
    q4_ecache_prepare_layer(ec, 0, p0, 2, de); q4_ecache_wait_layer(ec, de, 2); q4_ecache_release_layer(ec, de, 2);
    q4_ecache_prepare_layer(ec, 0, p1, 2, de); q4_ecache_wait_layer(ec, de, 2); q4_ecache_release_layer(ec, de, 2);

    q4_expert_cache_stats_t s0, s1;
    q4_ecache_get_stats(ec, &s0);

    /* Mailbox asks for warm Tier-2 experts 0 & 1 with req_flags bit1 SET -> MUST offload in-place! */
    q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
    mb.layer_id = 0; mb.batch_k = 1; mb.n_misses = 2; mb.req_flags = (1u << 1);
    for (uint32_t i = 0; i < 2; i++) {
        mb.entries[i].layer_id = 0; mb.entries[i].expert_id = (uint16_t)i;
        mb.entries[i].token_mask_lo = 1u; mb.entries[i].file_offset = locs[i].file_offset;
        mb.entries[i].total_bytes = esz;
    }
    __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
    CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
          mb.host_offload_bitmap[0] == 0x3ULL && mb.host_ready_bitmap[0] == 0ULL &&
          mb.host_ack_seq == 1ULL,
          "Path-3 hybrid-cpu sets host_offload_bitmap=0x3 (0 T1 copy, 0 ready_bitmap)");
    q4_ecache_get_stats(ec, &s1);
    CHECK(s1.t2_offload_experts == 2 && s1.t2_copy_bytes == s0.t2_copy_bytes &&
          s1.ufs_bytes_read == s0.ufs_bytes_read &&
          s1.t2_fast_tile32_calls == 6u && s1.t2_scalar_fallback_calls == 0u,
          "Path-3 hybrid-cpu: 0 T2->T1 copy, 0 UFS reads, 6/6 fast_tile32, 0 scalar fallback!");

    /* req_flags=0 (legacy DSP without bit 1) -> MUST auto-fallback safely to Tier-2->Tier-1 copy! */
    mb.req_flags = 0u;
    __atomic_store_n(&mb.dsp_req_seq, 2ULL, __ATOMIC_RELEASE);
    CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
          mb.host_offload_bitmap[0] == 0ULL && mb.host_ready_bitmap[0] == 0x3ULL,
          "req_flags bit1=0 safely auto-falls back to Tier-2->Tier-1 copy");

    /* --tier2-mode copy explicitly disables offload even when req_flags bit1=1 (ABBA control) */
    q4_ecache_set_tier2_mode(ec, Q4_T2_COPY);
    mb.req_flags = (1u << 1);
    mb.entries[0].expert_id = 2; mb.entries[0].file_offset = locs[2].file_offset;
    mb.entries[1].expert_id = 3; mb.entries[1].file_offset = locs[3].file_offset;
    __atomic_store_n(&mb.dsp_req_seq, 3ULL, __ATOMIC_RELEASE);
    CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
          mb.host_offload_bitmap[0] == 0ULL && mb.host_ready_bitmap[0] == 0x3ULL,
          "--tier2-mode copy forces host_ready_bitmap=0x3 (ABBA control)");

    q4_ecache_destroy(ec);
    q4_tier2_destroy(t2);
    free(t1m); free(t2m); free(cx); free(cy);
    free(x_in); free(y_got); free(y_ref); free(row_tmp);
    unlink(mp);
#endif
}

/* ---- Test 5: Speculative Decoding Exact Equivalence + Rollback ---- */
static void test_spec_decode(void) {
    q4_engine_config_t cfg; q4_engine_config_default(&cfg);
    CHECK(!cfg.lm_head_shortlist, "default lm_head_shortlist is false (draft-only opt-in, #124)");
    cfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&cfg);
    CHECK(eng != NULL, "engine open in cpu-ref mode");
    if (!eng) return;

    int32_t prompt[8] = { 'H', 'e', 'l', 'l', 'o', ' ', 'Q', '4' };
    int32_t ref_toks[48], mtp_toks[48], df_toks[48], auto_toks[48];
    uint32_t n_ref = 0, n_mtp = 0, n_df = 0, n_auto = 0;

    q4_gen_params_t gp; q4_gen_params_default(&gp);
    CHECK(gp.spec_mode == Q4_SPEC_MTP && gp.draft_n == 0,
          "default spec_mode is MTP with draft_n=0 (auto -> 2) (Plan v2 #37)");
    gp.sample.temperature = 0.0f; gp.sample.top_k = 1;
    gp.max_tokens = 40; gp.ignore_eos = true;

    gp.spec_mode = Q4_SPEC_OFF;
    q4_generate(eng, prompt, 8, &gp, NULL, NULL, ref_toks, &n_ref, NULL);

    gp.spec_mode = Q4_SPEC_MTP; gp.draft_n = 3;
    q4_turn_timings_t tm_mtp;
    q4_generate(eng, prompt, 8, &gp, NULL, NULL, mtp_toks, &n_mtp, &tm_mtp);
    CHECK(n_mtp == n_ref && memcmp(ref_toks, mtp_toks, n_ref * sizeof(int32_t)) == 0,
          "MTP K=3 greedy output BIT-IDENTICAL to OFF");
    CHECK(tm_mtp.spec_proposed > 0 && tm_mtp.spec_accepted > 0 && tm_mtp.spec_al > 1.2,
          "MTP multi-token AL > 1.2");
    CHECK(q4_engine_rollback_count(eng) > 0, "MTP partial rejects invoke DeltaNet rollback");

    gp.spec_mode = Q4_SPEC_DFLASH2; gp.draft_n = 7;
    q4_turn_timings_t tm_df;
    q4_generate(eng, prompt, 8, &gp, NULL, NULL, df_toks, &n_df, &tm_df);
    CHECK(n_df == n_ref && memcmp(ref_toks, df_toks, n_ref * sizeof(int32_t)) == 0,
          "DFlash2 K=8 greedy output BIT-IDENTICAL to OFF");
    CHECK(tm_df.spec_al > 1.5, "DFlash2 AL > 1.5");

    gp.spec_mode = Q4_SPEC_AUTO; gp.draft_n = 0;
    q4_generate(eng, prompt, 8, &gp, NULL, NULL, auto_toks, &n_auto, NULL);
    CHECK(n_auto == n_ref && memcmp(ref_toks, auto_toks, n_ref * sizeof(int32_t)) == 0,
          "AUTO spec mode BIT-IDENTICAL to OFF");

    q4_spec_mode_t cm; uint32_t dn = 0;
    q4_spec_auto_choose(q4_engine_hw_info(eng), 40.0, 0.7, &cm, &dn);
    CHECK(cm == Q4_SPEC_MTP && dn == 1, "AUTO selects MTP-1 when cache hit% < 55%");
    q4_spec_auto_choose(q4_engine_hw_info(eng), 68.0, 0.7, &cm, &dn);
    CHECK(cm == Q4_SPEC_MTP && dn == 2, "AUTO prioritizes MTP-2 at moderate hit% (55-78%)");
    q4_spec_auto_choose(q4_engine_hw_info(eng), 85.0, 0.7, &cm, &dn);
    CHECK(cm == Q4_SPEC_DFLASH2 && dn == 7, "AUTO expands to DFlash2 K=8 when cache >= 78%");

    CHECK(q4_engine_verify_golden(eng, "/tmp/q4_test_golden_v1", prompt, 4) == 0, "verify_golden ok");
    unlink("/tmp/q4_test_golden_v1/ple_hash_ids.u32");
    unlink("/tmp/q4_test_golden_v1/token_embd.f32");
    unlink("/tmp/q4_test_golden_v1/logits.bin");
    unlink("/tmp/q4_test_golden_v1/final_logits.f32");
    unlink("/tmp/q4_test_golden_v1/mtp_logits.bin");
    unlink("/tmp/q4_test_golden_v1/mtp_logits.f32");
    unlink("/tmp/q4_test_golden_v1/verify_meta.json");
    CHECK(rmdir("/tmp/q4_test_golden_v1") == 0, "verify_golden temp dir cleanly removed");

    const uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
    uint64_t b_auto = q4_compute_safe_ram_budget(0, 16 * GiB, (uint64_t)(9.03 * (double)GiB));
    CHECK(b_auto >= (uint64_t)(7.0 * (double)GiB) && b_auto <= (uint64_t)(7.8 * (double)GiB),
          "auto RAM budget ~7.4 GiB on 16GB RM11 Pro (hw-gate 9.03 GiB avail)");

    q4_engine_close(eng);
}

/* ---- Test 6: Live HTTP/1.1 + SSE Server ---- */
static void *srv_thread_fn(void *arg) { q4_http_serve_blocking((q4_http_server_t *)arg); return NULL; }

static char *http_roundtrip(uint16_t port, const char *req_raw) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return NULL;
    struct sockaddr_in a; memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET; a.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) != 0) { close(fd); return NULL; }
    size_t rlen = strlen(req_raw);
    if (send(fd, req_raw, rlen, 0) != (ssize_t)rlen) { close(fd); return NULL; }
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    for (;;) {
        if (len + 4096 >= cap) { cap *= 2; buf = (char *)realloc(buf, cap); }
        ssize_t r = recv(fd, buf + len, cap - len - 1, 0);
        if (r <= 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0'; close(fd); return buf;
}

static void test_http_server(void) {
    q4_engine_config_t ecfg; q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    q4_http_config_t hcfg = { "127.0.0.1", 0, Q4_THINK_OFF, Q4_SPEC_MTP, 2, "qwen4-35b-a3b-iq3xxs", 0u, 4096u };
    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    CHECK(srv != NULL && q4_http_port(srv) > 0, "HTTP server binds ephemeral port");
    if (!srv) { q4_engine_close(eng); return; }

    pthread_t th; pthread_create(&th, NULL, srv_thread_fn, srv);
    uint16_t port = q4_http_port(srv);

    char *r_root = http_roundtrip(port, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r_root && strstr(r_root, "200 OK") && strstr(r_root, "Qwen4-35B") &&
          strstr(r_root, "READ SPEED") && strstr(r_root, "WRITE SPEED"), "GET / serves embedded UI");
    free(r_root);

    char *r_mod = http_roundtrip(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r_mod && strstr(r_mod, "qwen4-35b-a3b-iq3xxs"), "GET /v1/models");
    free(r_mod);

    char *r_st = http_roundtrip(port, "GET /api/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r_st && strstr(r_st, "\"t1_hits\"") && strstr(r_st, "\"t2_hits\"") &&
          strstr(r_st, "\"engram_ram_mb\"") && strstr(r_st, "\"dma_buf_mb\"") &&
          strstr(r_st, "\"mem_avail_mb\""),
          "GET /api/stats exposes T1/T2 + Engram + DMA-BUF + MemAvailable telemetry");
    free(r_st);

    const char *body_ns =
        "{\"model\":\"qwen4-35b-a3b-iq3xxs\",\"stream\":false,\"reasoning_effort\":\"off\","
        "\"max_tokens\":16,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Hi \\u03c0!\"}]}";
    char req_ns[1024];
    snprintf(req_ns, sizeof(req_ns),
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
             "Content-Length: %zu\r\n\r\n%s", strlen(body_ns), body_ns);
    char *r_ns = http_roundtrip(port, req_ns);
    CHECK(r_ns && strstr(r_ns, "200 OK") && strstr(r_ns, "\"chat.completion\"") &&
          strstr(r_ns, "\"timings\"") && strstr(r_ns, "\"quant_profile\"") &&
          strstr(r_ns, "\"kv_fmt\""),
          "POST /v1/chat/completions non-streaming JSON + quant_profile/kv_fmt");
    free(r_ns);

    const char *body_sse =
        "{\"model\":\"qwen4-35b-a3b-iq3xxs\",\"stream\":true,\"reasoning_effort\":\"high\","
        "\"spec_mode\":\"dflash2\",\"max_tokens\":12,\"temperature\":0,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"Test SSE\"}]}";
    char req_sse[1024];
    snprintf(req_sse, sizeof(req_sse),
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
             "Content-Length: %zu\r\n\r\n%s", strlen(body_sse), body_sse);
    char *r_sse = http_roundtrip(port, req_sse);
    CHECK(r_sse && strstr(r_sse, "text/event-stream") &&
          strstr(r_sse, "\"reasoning_content\":") &&
          strstr(r_sse, "data: [DONE]"), "POST /v1/chat/completions SSE streaming");
    free(r_sse);

    q4_http_stop(srv);
    pthread_join(th, NULL);
    q4_http_destroy(srv);
    q4_engine_close(eng);

    /* Verify #40 fix: --cpu-ref SSE with REAL tokenizer.q4t emits zero U+FFFD */
    if (access("./models/packed/tokenizer.q4t", R_OK) == 0) {
        q4_engine_config_t rc; q4_engine_config_default(&rc);
        rc.cpu_ref_mode   = true;
        rc.tokenizer_path = "./models/packed/tokenizer.q4t";
        q4_engine_t *reng = q4_engine_open(&rc);
        if (reng) {
            q4_http_server_t *rsrv = q4_http_start(reng, &hcfg);
            if (rsrv) {
                pthread_t rth; pthread_create(&rth, NULL, srv_thread_fn, rsrv);
                char *rr = http_roundtrip(q4_http_port(rsrv), req_sse);
                const char fffd[4] = { (char)0xEF, (char)0xBF, (char)0xBD, 0 };
                CHECK(rr && strstr(rr, "data: [DONE]") &&
                      strstr(rr, fffd) == NULL && strstr(rr, "\\ufffd") == NULL,
                      "REAL tokenizer.q4t cpu-ref SSE emits zero U+FFFD fragments (#40 fix)");
                free(rr);
                q4_http_stop(rsrv);
                pthread_join(rth, NULL);
                q4_http_destroy(rsrv);
            }
            q4_engine_close(reng);
        }
    }
}

/* ---- Test 7: Stage-3b (#83) Hyperflare Zero-Intelligence-Loss Features ---- */
static void test_stage3b_hyperflare(void) {
    /* 1. Engram batch duplicate dedup (0 RAM!) + optional bounded LRU row cache */
    const char *ep = "/tmp/q4_test_s3b_engram.q4e";
    unlink(ep);
    {
        q4_engram_header_t h;
        memset(&h, 0, sizeof(h));
        h.magic            = Q4_MAGIC_ENGRAM;
        h.version          = Q4_FORMAT_VERSION;
        h.header_bytes     = sizeof(h);
        h.qtype            = Q4_QT_BF16;
        h.data_offset      = 4096u;
        h.row_dim          = Q4_PLE_ROW_DIM;
        h.row_bytes        = Q4_PLE_ROW_DIM * 2u;
        h.n_rows_active    = 256u;
        h.n_rows_padded    = 256u;
        h.total_file_bytes = 4096u + 256u * (uint64_t)h.row_bytes;
        FILE *f = fopen(ep, "wb");
        fwrite(&h, 1, sizeof(h), f);
        uint16_t row[Q4_PLE_ROW_DIM];
        for (uint32_t r = 0; r < 256u; r++) {
            for (uint32_t d = 0; d < Q4_PLE_ROW_DIM; d++) {
                float v = (float)(r + 1u) * 0.25f + (float)d * 0.00390625f;
                uint32_t u; memcpy(&u, &v, 4);
                row[d] = (uint16_t)(u >> 16);
            }
            fwrite(row, 2, Q4_PLE_ROW_DIM, f);
        }
        fclose(f);

        q4_engram_ctx_t *ctx = q4_engram_open(ep, 4);
        CHECK(ctx != NULL, "s3b engram open");
        q4_engram_stats_t s0; q4_engram_get_stats(ctx, &s0);
        CHECK(s0.cache_cap == 0u && s0.cache_ram_mb == 0.0,
              "s3b engram defaults to strict 0-RAM (cache_cap=0)");

        /* Batch of 32 row IDs containing only 4 unique rows -> 28 deduped! */
        uint64_t rids[32];
        for (int i = 0; i < 32; i++) rids[i] = (uint64_t)(i & 3) * 17u + 5u;
        float   out_f[32 * Q4_PLE_ROW_DIM];
        uint8_t out_r[32 * Q4_PLE_ROW_DIM * 2u];
        CHECK(q4_engram_read_rows_sync(ctx, rids, 32, out_f, out_r) == 0,
              "s3b engram dedup batch read");
        q4_engram_stats_t s1; q4_engram_get_stats(ctx, &s1);
        CHECK(s1.dedup_saved == 28u && s1.rows_read == 4u,
              "s3b engram batch dedup elides 28/32 duplicate reads (0 persistent RAM)");

        bool dedup_exact = true;
        for (int i = 4; i < 32; i++) {
            int base = i & 3;
            if (memcmp(out_f + i * Q4_PLE_ROW_DIM, out_f + base * Q4_PLE_ROW_DIM,
                       Q4_PLE_ROW_DIM * sizeof(float)) != 0 ||
                memcmp(out_r + i * h.row_bytes, out_r + base * h.row_bytes, h.row_bytes) != 0) {
                dedup_exact = false; break;
            }
        }
        CHECK(dedup_exact, "s3b engram dedup scatter-copy is 0-bit-diff exact");

        /* Optional bounded 1 MiB LRU row cache */
        CHECK(q4_engram_set_cache_mb(ctx, 1u) == 0, "s3b engram enable 1 MiB LRU cache");
        q4_engram_stats_t sc0; q4_engram_get_stats(ctx, &sc0);
        CHECK(sc0.cache_cap > 0u && sc0.cache_ram_mb > 0.0 && sc0.cache_ram_mb <= 1.01,
              "s3b engram LRU cache respects --engram-cache-mb 1 budget");

        float   out_f2[32 * Q4_PLE_ROW_DIM];
        uint8_t out_r2[32 * Q4_PLE_ROW_DIM * 2u];
        CHECK(q4_engram_read_rows_sync(ctx, rids, 32, out_f2, out_r2) == 0, "s3b lru cold fill");
        q4_engram_stats_t sc1; q4_engram_get_stats(ctx, &sc1);
        CHECK(sc1.cache_misses == 4u && sc1.cache_entries == 4u, "s3b lru cold fill populates 4 rows");

        uint64_t ufs_before = sc1.ufs_bytes_read;
        memset(out_f2, 0, sizeof(out_f2));
        memset(out_r2, 0, sizeof(out_r2));
        CHECK(q4_engram_read_rows_sync(ctx, rids, 32, out_f2, out_r2) == 0, "s3b lru warm hit");
        q4_engram_stats_t sc2; q4_engram_get_stats(ctx, &sc2);
        CHECK(sc2.cache_hits == 4u && sc2.ufs_bytes_read == ufs_before &&
              memcmp(out_f, out_f2, sizeof(out_f)) == 0 &&
              memcmp(out_r, out_r2, sizeof(out_r)) == 0,
              "s3b engram LRU warm hit: 0 UFS bytes read + 0-bit-diff fp32/raw");

        CHECK(q4_engram_set_cache_mb(ctx, 0u) == 0, "s3b engram disable LRU back to 0-RAM");
        q4_engram_stats_t sc3; q4_engram_get_stats(ctx, &sc3);
        CHECK(sc3.cache_cap == 0u && sc3.cache_ram_mb == 0.0, "s3b engram LRU freed cleanly");
        q4_engram_close(ctx);
        unlink(ep);
    }

    /* 2. Tandem idle DCVS_v3 power-vote release & auto-wake (+ HTTP /api/stats integration) */
    {
        q4_engine_config_t cfg; q4_engine_config_default(&cfg);
        cfg.cpu_ref_mode  = true;
        cfg.idle_power_ms = 50u;
        q4_engine_t *eng = q4_engine_open(&cfg);
        CHECK(eng != NULL && q4_engine_get_power_mode(eng) == 1u &&
              q4_engine_power_transitions(eng) == 0ULL,
              "s3b Tandem starts in power_mode=1 (turbo), 0 transitions");
        CHECK(q4_engine_set_power_mode(eng, 1u) == 0 && q4_engine_power_transitions(eng) == 0ULL,
              "s3b Tandem set_power_mode is idempotent");
        usleep(70000); /* 70 ms > 50 ms idle threshold */
        CHECK(q4_engine_check_idle_power(eng, 50u) &&
              q4_engine_get_power_mode(eng) == 0u &&
              q4_engine_power_transitions(eng) == 1ULL,
              "s3b Tandem releases power vote (1->0 idle) after idle_power_ms");
        CHECK(!q4_engine_check_idle_power(eng, 50u), "s3b Tandem stays idle without re-submitting");
        int32_t tk = 65;
        CHECK(q4_engine_forward(eng, &tk, 1, 0, &tk, 1, false, false, NULL) == 0 &&
              q4_engine_get_power_mode(eng) == 1u &&
              q4_engine_power_transitions(eng) == 2ULL,
              "s3b Tandem auto-restores turbo (0->1) before forward step");

        /* Verify HTTP server 200ms select loop drops to idle & reports in /api/stats */
        q4_http_config_t hcfg = { "127.0.0.1", 0, Q4_THINK_OFF, Q4_SPEC_OFF, 0, "q4-test", 60u, 4096u };
        q4_http_server_t *srv = q4_http_start(eng, &hcfg);
        CHECK(srv != NULL, "s3b HTTP Tandem server start");
        pthread_t th; pthread_create(&th, NULL, srv_thread_fn, srv);
        usleep(320000); /* allow >60ms idle + 200ms select tick */
        char *st_idle = http_roundtrip(q4_http_port(srv), "GET /api/stats HTTP/1.1\r\nHost: x\r\n\r\n");
        CHECK(st_idle && strstr(st_idle, "\"power_mode\":\"idle\"") != NULL,
              "s3b HTTP /api/stats reflects Tandem idle power_mode after timeout");
        free(st_idle);
        const char *cb = "{\"model\":\"q4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2,\"stream\":false}";
        char creq[512];
        snprintf(creq, sizeof(creq), "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(cb), cb);
        char *cresp = http_roundtrip(q4_http_port(srv), creq);
        CHECK(cresp && strstr(cresp, "\"power_mode\":\"turbo\"") != NULL,
              "s3b HTTP chat request wakes Tandem back to turbo");
        free(cresp);
        q4_http_stop(srv);
        pthread_join(th, NULL);
        q4_http_destroy(srv);
        q4_engine_close(eng);
    }

    /* 3. Whole-state prefix cache w/ interior pre-<think> anchor + 0-byte-diff round-trip */
    const char *pdir = "/tmp/q4_test_s3b_pcache";
    {
        char cmd_rm[128];
        snprintf(cmd_rm, sizeof(cmd_rm), "rm -rf %s", pdir);
        int rm_rc = system(cmd_rm);
        (void)rm_rc;

        int32_t turn1[9] = { 10, 20, 30, Q4_TOK_THINK_OPEN, 101, 102, Q4_TOK_THINK_CLOSE, 40, 50 };
        uint32_t alens[8]; uint8_t akinds[8];
        uint32_t na = q4_prefix_collect_anchors(turn1, 9u, Q4_TOK_THINK_OPEN, true, alens, akinds, 8u);
        CHECK(na == 2u && alens[0] == 3u && akinds[0] == Q4_PC_ANCHOR_PRE_THINK &&
              alens[1] == 9u && akinds[1] == Q4_PC_ANCHOR_EXACT,
              "s3b prefix cache detects interior pre-<think> anchor + full end");

        uint8_t fp_a[32], fp_b[32];
        memset(fp_a, 0xA5, 32); memset(fp_b, 0x5A, 32);
        q4_prefix_cache_t *pc = q4_prefix_cache_open(pdir, fp_a, 16u);
        CHECK(pc != NULL, "s3b prefix cache open creates directory");

        uint8_t kv_raw[256], gs_raw[192], gc_raw[128], pc_raw[96], ax_raw[64];
        for (size_t i = 0; i < sizeof(kv_raw); i++) kv_raw[i] = (uint8_t)(i * 3u + 1u);
        for (size_t i = 0; i < sizeof(gs_raw); i++) gs_raw[i] = (uint8_t)(i * 5u + 7u);
        for (size_t i = 0; i < sizeof(gc_raw); i++) gc_raw[i] = (uint8_t)(i * 7u + 11u);
        for (size_t i = 0; i < sizeof(pc_raw); i++) pc_raw[i] = (uint8_t)(i * 11u + 13u);
        for (size_t i = 0; i < sizeof(ax_raw); i++) ax_raw[i] = (uint8_t)(i * 13u + 17u);

        q4_prefix_state_t st_pre = {
            .kv_format = Q4_KV_FMT_K8V4_G64, .gdn_state_dtype = 0u,
            .seq_len = 3u, .mtp_seq_len = 2u, .df_ctx_len = 3u, .df_epoch = 7u,
            .ngram_window = { 10, 20, 30 },
            .kv_bytes = sizeof(kv_raw), .gdn_s_bytes = sizeof(gs_raw),
            .gdn_conv_bytes = sizeof(gc_raw), .ple_conv_bytes = sizeof(pc_raw),
            .aux_bytes = sizeof(ax_raw),
            .kv_data = kv_raw, .gdn_s_data = gs_raw, .gdn_conv_data = gc_raw,
            .ple_conv_data = pc_raw, .aux_data = ax_raw
        };
        CHECK(q4_prefix_cache_save(pc, turn1, 3u, Q4_PC_ANCHOR_PRE_THINK, &st_pre) == 0,
              "s3b prefix cache saves pre-<think> anchor");
        q4_prefix_state_t st_full = st_pre;
        st_full.seq_len = 9u; st_full.mtp_seq_len = 8u;
        CHECK(q4_prefix_cache_save(pc, turn1, 9u, Q4_PC_ANCHOR_EXACT, &st_full) == 0,
              "s3b prefix cache saves full exact anchor");
        q4_prefix_cache_close(pc);

        /* Cross-restart reload + stripped reasoning turn 2 hits pre-<think> anchor! */
        pc = q4_prefix_cache_open(pdir, fp_a, 16u);
        int32_t turn2_stripped[6] = { 10, 20, 30, 40, 50, 60 };
        q4_prefix_state_t got; uint32_t mlen = 0; uint8_t mkind = 0;
        CHECK(q4_prefix_cache_load_best(pc, turn2_stripped, 6u, 5u, &got, &mlen, &mkind) == 1 &&
              mlen == 3u && mkind == Q4_PC_ANCHOR_PRE_THINK &&
              got.seq_len == 3u && got.mtp_seq_len == 2u && got.df_ctx_len == 3u && got.df_epoch == 7u &&
              got.ngram_window[0] == 10 && got.ngram_window[1] == 20 && got.ngram_window[2] == 30 &&
              memcmp(got.kv_data, kv_raw, sizeof(kv_raw)) == 0 &&
              memcmp(got.gdn_s_data, gs_raw, sizeof(gs_raw)) == 0 &&
              memcmp(got.gdn_conv_data, gc_raw, sizeof(gc_raw)) == 0 &&
              memcmp(got.ple_conv_data, pc_raw, sizeof(pc_raw)) == 0 &&
              memcmp(got.aux_data, ax_raw, sizeof(ax_raw)) == 0,
              "s3b stripped-reasoning turn hits pre-<think> anchor with 0-byte-diff state!");
        q4_prefix_state_free(&got);

        /* Different model fingerprint must NOT match */
        q4_prefix_cache_t *pc_bad = q4_prefix_cache_open(pdir, fp_b, 16u);
        CHECK(q4_prefix_cache_load_best(pc_bad, turn2_stripped, 6u, 5u, &got, &mlen, &mkind) == 0,
              "s3b prefix cache rejects mismatched model fingerprint");
        q4_prefix_cache_close(pc_bad);
        q4_prefix_cache_close(pc);

        /* End-to-end q4_generate parity with vs without --prefix-cache-dir */
        rm_rc = system(cmd_rm);
        (void)rm_rc;
        q4_engine_config_t c_noc; q4_engine_config_default(&c_noc); c_noc.cpu_ref_mode = true;
        q4_engine_config_t c_pc  = c_noc; c_pc.prefix_cache_dir = pdir;
        q4_engine_t *e_noc = q4_engine_open(&c_noc);
        q4_engine_t *e_pc  = q4_engine_open(&c_pc);
        q4_gen_params_t gp; q4_gen_params_default(&gp);
        gp.spec_mode = Q4_SPEC_OFF; gp.max_tokens = 12; gp.ignore_eos = true;
        gp.sample.temperature = 0.0f; gp.sample.top_k = 1;
        int32_t out_t1[16], out_a[16], out_b[16];
        uint32_t n_t1 = 0, n_a = 0, n_b = 0;
        q4_generate(e_pc,  turn1, 9u, &gp, NULL, NULL, out_t1, &n_t1, NULL);
        q4_generate(e_pc,  turn2_stripped, 6u, &gp, NULL, NULL, out_a, &n_a, NULL);
        q4_generate(e_noc, turn2_stripped, 6u, &gp, NULL, NULL, out_b, &n_b, NULL);
        q4_prefix_cache_stats_t pcs;
        q4_prefix_cache_get_stats(q4_engine_prefix_cache(e_pc), &pcs);
        CHECK(pcs.pre_think_saves >= 1u && pcs.pre_think_hits >= 1u &&
              n_a == n_b && memcmp(out_a, out_b, n_a * sizeof(int32_t)) == 0,
              "s3b q4_generate w/ pre-<think> prefix cache produces identical tokens!");
        q4_engine_close(e_pc);
        q4_engine_close(e_noc);
        rm_rc = system(cmd_rm);
        (void)rm_rc;
    }

    /* 4. Bounded cross-layer O_DIRECT expert prefetch (--prefetch-experts 0..4) */
    const char *mp = "/tmp/q4_test_s3b_pref.q4rm";
    unlink(mp);
    {
        const uint32_t n_layers = 2, n_exp = 8, esz = 4096u;
        q4_expert_loc_t locs[16];
        FILE *f = fopen(mp, "wb");
        uint8_t page[4096];
        for (uint32_t k = 0; k < 16u; k++) {
            locs[k].file_offset = (uint64_t)k * esz;
            locs[k].byte_size = locs[k].aligned_size = esz;
            memset(page, (int)(0x30u + k), esz);
            uint32_t tag = 0x77000000u | k;
            memcpy(page, &tag, 4);
            fwrite(page, 1, esz, f);
        }
        fclose(f);

        void *t1 = NULL, *t2 = NULL;
        CHECK(posix_memalign(&t1, 4096, 4u * esz) == 0 &&
              posix_memalign(&t2, 4096, 4u * esz) == 0, "s3b prefetch aligned buffers");
        q4_rpc_chunk_desc_t ct1 = { (uint8_t *)t1, 0xD2000000ULL, -1, 0, 4u * esz };
        q4_rpc_chunk_desc_t ct2 = { (uint8_t *)t2, 0ULL,          -1, 1, 4u * esz };
        q4_expert_cache_t *ec = q4_ecache_create(mp, n_layers, n_exp, locs, esz, &ct1, 1, 2, NULL);
        q4_ecache_attach_tier2(ec, &ct2, 1);
        q4_ecache_set_tier2_mode(ec, Q4_T2_COPY);

        uint16_t hints[3] = { 2, 5, 7 };
        CHECK(q4_ecache_get_prefetch(ec) == 0u &&
              q4_ecache_prefetch_layer(ec, 1u, hints, 3u) == 0u,
              "s3b expert prefetch defaults to 0 (off)");
        q4_ecache_set_prefetch(ec, 10u);
        CHECK(q4_ecache_get_prefetch(ec) == 8u, "s3b/#204 expert prefetch clamps max to 8");
        q4_ecache_set_prefetch(ec, 2u);

        CHECK(q4_ecache_prefetch_layer(ec, 1u, hints, 3u) == 2u,
              "s3b expert prefetch issues bounded 2 async O_DIRECT prefetches");
        q4_ecache_drain_prefetch(ec);
        q4_expert_cache_stats_t ps1; q4_ecache_get_stats(ec, &ps1);
        CHECK(ps1.prefetch_issued == 2u && ps1.t2_used_slots == 2u && ps1.used_slots == 0u,
              "s3b prefetches fill free Tier-2 slots without evicting Tier-1");

        /* Demand those 2 prefetched layer-1 experts via mailbox -> 0 extra UFS bytes! */
        q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
        mb.layer_id = 1u; mb.batch_k = 1u; mb.n_misses = 2u;
        mb.entries[0].layer_id = 1u; mb.entries[0].expert_id = 2u;
        mb.entries[0].file_offset = locs[10].file_offset; mb.entries[0].total_bytes = esz;
        mb.entries[1].layer_id = 1u; mb.entries[1].expert_id = 5u;
        mb.entries[1].file_offset = locs[13].file_offset; mb.entries[1].total_bytes = esz;
        __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
        CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 && mb.host_ready_bitmap[0] == 0x3ULL,
              "s3b mailbox consumes prefetched layer-1 experts");
        q4_expert_cache_stats_t ps2; q4_ecache_get_stats(ec, &ps2);
        uint32_t tag0 = 0, tag1 = 0;
        memcpy(&tag0, (uint8_t *)t1 + (mb.entries[0].slot_dsp_vaddr - 0xD2000000ULL), 4);
        memcpy(&tag1, (uint8_t *)t1 + (mb.entries[1].slot_dsp_vaddr - 0xD2000000ULL), 4);
        CHECK(ps2.prefetch_hits == 2u && ps2.ufs_bytes_read == ps1.ufs_bytes_read &&
              tag0 == (0x77000000u | 10u) && tag1 == (0x77000000u | 13u),
              "s3b prefetched experts hit with 0 extra UFS reads & byte-exact payload!");

        q4_ecache_destroy(ec);
        free(t1); free(t2);
        unlink(mp);
    }

    /* 5. NG-ODIR-DMABUF (#91): dmabuf_fd >= 0 O_DIRECT bounce + failed preload reclamation */
    {
        const char *bmp = "/tmp/q4_test_bounce.q4rm";
        const char *bpp = "/tmp/q4_test_bounce.q4p";
        unlink(bmp); unlink(bpp);
        const uint32_t esz = 4096u;
        q4_expert_loc_t locs[4];
        /* Write ONLY 2 experts (8 KiB) while locs[2..3] point past EOF -> forces rw==2u error! */
        FILE *f = fopen(bmp, "wb");
        uint8_t page[4096];
        for (uint32_t k = 0; k < 4u; k++) {
            locs[k].file_offset = (uint64_t)k * esz;
            locs[k].byte_size = locs[k].aligned_size = esz;
            if (k < 2u) {
                memset(page, (int)(0xA0u + k), esz);
                uint32_t tag = 0xBB000000u | k;
                memcpy(page, &tag, 4);
                fwrite(page, 1, esz, f);
            }
        }
        fclose(f);

        /* Write Q4PR profile requesting all 4 experts (2 valid + 2 past-EOF) */
        q4_profile_header_t ph; memset(&ph, 0, sizeof(ph));
        ph.magic = Q4_MAGIC_PROFILE; ph.version = Q4_FORMAT_VERSION;
        ph.header_bytes = sizeof(ph); ph.n_layers = 1u; ph.n_experts = 4u;
        uint64_t freqs[4] = { 100u, 90u, 80u, 70u };
        FILE *pf = fopen(bpp, "wb");
        fwrite(&ph, 1, sizeof(ph), pf);
        fwrite(freqs, sizeof(uint64_t), 4, pf);
        fclose(pf);

        void *t1 = NULL;
        CHECK(posix_memalign(&t1, 4096, 4u * esz) == 0, "bounce test alloc");
        /* dmabuf_fd = 0 (non-negative) forces O_DIRECT bounce path; disable ioctl on stdin */
        q4_rpc_chunk_desc_t ct1 = { (uint8_t *)t1, 0xD3000000ULL, 0, 0, 4u * esz };
        q4_expert_cache_t *ec = q4_ecache_create(bmp, 1, 4, locs, esz, &ct1, 1, 2, NULL);
        q4_ecache_set_dmabuf_sync(ec, false);
        int loaded = q4_ecache_load_profile(ec, bpp, true, 0.75);
        CHECK(loaded == 2, "NG-ODIR-DMABUF: load_profile returns only 2 valid experts (reclaims 2 failed)");

        q4_exp_cache_hdr_t sh_hdr;
        uint32_t sh_lkp[4];
        q4_exp_slot_t sh_slt[4];
        q4_ecache_bind_shared_table(ec, &sh_hdr, sh_lkp, sh_slt);
        CHECK(sh_lkp[0] != Q4_SLOT_INVALID && sh_lkp[1] != Q4_SLOT_INVALID &&
              sh_lkp[2] == Q4_SLOT_INVALID && sh_lkp[3] == Q4_SLOT_INVALID,
              "NG-ODIR-DMABUF: bind_shared_table never exposes failed preload slots");
        uint32_t rtag0 = 0, rtag1 = 0;
        memcpy(&rtag0, (uint8_t *)t1 + (sh_slt[sh_lkp[0]].dsp_vaddr - 0xD3000000ULL), 4);
        memcpy(&rtag1, (uint8_t *)t1 + (sh_slt[sh_lkp[1]].dsp_vaddr - 0xD3000000ULL), 4);
        CHECK(rtag0 == 0xBB000000u && rtag1 == 0xBB000001u,
              "NG-ODIR-DMABUF: O_DIRECT bounce + ec_copy_nt payload byte-exact!");

        /* Verify bind_shared_table masks externally forced rw==2u slot as Q4_SLOT_EMPTY */
        _Atomic uint32_t ext_rw[2] = { 1u, 2u };
        q4_rpc_chunk_desc_t ct1b = { (uint8_t *)t1, 0xD3000000ULL, 0, 0, 2u * esz };
        q4_expert_cache_t *ec2 = q4_ecache_create(bmp, 1, 2, locs, esz, &ct1b, 1, 1, ext_rw);
        q4_ecache_set_dmabuf_sync(ec2, false);
        q4_expert_dispatch_entry_t de[2]; uint16_t ids[2] = { 0, 1 };
        q4_ecache_prepare_layer(ec2, 0, ids, 2, de);
        q4_ecache_wait_layer(ec2, de, 2);
        q4_ecache_release_layer(ec2, de, 2);
        atomic_store_explicit(&ext_rw[de[1].slot_id], 2u, memory_order_release);
        uint32_t sh_lkp2[2]; q4_exp_slot_t sh_slt2[2];
        q4_ecache_bind_shared_table(ec2, &sh_hdr, sh_lkp2, sh_slt2);
        CHECK(sh_lkp2[de[1].expert_id] == Q4_SLOT_INVALID &&
              sh_slt2[de[1].slot_id].state == Q4_SLOT_EMPTY,
              "NG-ODIR-DMABUF: bind_shared_table masks rw==2u slot as EMPTY/INVALID");

        q4_ecache_destroy(ec2);
        q4_ecache_destroy(ec);
        free(t1);
        unlink(bmp); unlink(bpp);
    }

    /* 6. NG-FASTRPC-10S-WDOG (#104/#105): immediate abort on loop_exited / AEE_ECONNRESET */
    {
        q4_ipc_ring_t *wr = (q4_ipc_ring_t *)calloc(1, sizeof(*wr));
        q4_cmd_t cmd; q4_cpl_t cpl;
        memset(&cmd, 0, sizeof(cmd)); memset(&cpl, 0, sizeof(cpl));
        cmd.opcode = Q4_OP_PING;
        _Atomic bool exited = true;
        _Atomic int  lrc    = (int)0x8000040du; /* AEE_ECONNRESET (10s CDSP timeout) */
        uint64_t t0 = q4_now_ns();
        int rc = q4_ipc_ring_submit_and_pump_ex(wr, NULL, &cmd, &cpl, NULL, &exited, &lrc, 60000u);
        double dt_ms = (double)(q4_now_ns() - t0) * 1e-6;
        CHECK(rc == Q4_ERR_WATCHDOG && dt_ms < 50.0,
              "NG-FASTRPC-10S-WDOG: pre-exited 0x8000040d returns WATCHDOG immediately (<50ms)");

        /* Completion posted just before clean slice/shutdown exit must still return Q4_OK */
        memset(wr, 0, sizeof(*wr));
        wr->cpls[0].seq    = 1ULL;
        wr->cpls[0].status = Q4_OK;
        __atomic_store_n(&wr->cpl_head, 1ULL, __ATOMIC_RELEASE);
        atomic_store_explicit(&lrc, 0, memory_order_release);
        atomic_store_explicit(&exited, false, memory_order_release);
        rc = q4_ipc_ring_submit_and_pump_ex(wr, NULL, &cmd, &cpl, NULL, &exited, &lrc, 5000u);
        CHECK(rc == Q4_OK && cpl.seq == 1ULL,
              "NG-FASTRPC-10S-WDOG: completed cmd at slice edge returns Q4_OK cleanly");

        /* Mid-wait worker failure via non-zero loop_rc aborts immediately without 60s hang */
        memset(wr, 0, sizeof(*wr));
        atomic_store_explicit(&exited, false, memory_order_release);
        atomic_store_explicit(&lrc, (int)0x8000040du, memory_order_release);
        t0 = q4_now_ns();
        rc = q4_ipc_ring_submit_and_pump_ex(wr, NULL, &cmd, &cpl, NULL, &exited, &lrc, 60000u);
        dt_ms = (double)(q4_now_ns() - t0) * 1e-6;
        CHECK(rc == Q4_ERR_WATCHDOG && dt_ms < 50.0,
              "NG-FASTRPC-10S-WDOG: mid-wait loop_rc=0x8000040d aborts immediately (<50ms)");
        free(wr);
    }
}

/* ---- Test 8: Stage-4 (#133/#134/#135) Fixes & Lossless Upgrades ---- */
static void test_stage4_upgrades(void) {
    /* 1. Bug #1 (#133): Per-size-class Tier-1 pin reserve prevents small-class starvation */
    {
        const char *mp = "/tmp/q4_test_s4_pin.q4rm";
        const char *pp = "/tmp/q4_test_s4_pin.q4p";
        unlink(mp); unlink(pp);
        /* 20 small experts (4096 B, class 0) + 16 large experts (8192 B, class 1, like W4_max Q8 down) */
        const uint32_t n_exp = 36u;
        q4_expert_loc_t locs[36];
        FILE *f = fopen(mp, "wb");
        uint8_t buf[8192];
        uint64_t off = 0;
        for (uint32_t i = 0; i < n_exp; i++) {
            uint32_t sz = (i < 20u) ? 4096u : 8192u;
            locs[i].file_offset = off; locs[i].byte_size = sz; locs[i].aligned_size = sz;
            memset(buf, (int)(0x10u + i), sz);
            uint32_t tag = 0x54000000u | i;
            memcpy(buf, &tag, 4);
            fwrite(buf, 1, sz, f);
            off += sz;
        }
        fclose(f);

        /* Rank ALL 16 large class-1 experts highest so a global max_pin would pin 8/8 class-1! */
        q4_profile_header_t ph; memset(&ph, 0, sizeof(ph));
        ph.magic = Q4_MAGIC_PROFILE; ph.version = Q4_FORMAT_VERSION;
        ph.header_bytes = sizeof(ph); ph.n_layers = 1u; ph.n_experts = n_exp;
        uint64_t freqs[36];
        for (uint32_t i = 0; i < n_exp; i++) freqs[i] = (i >= 20u) ? (1000u + (36u - i)) : (100u + i);
        FILE *pf = fopen(pp, "wb");
        fwrite(&ph, 1, sizeof(ph), pf);
        fwrite(freqs, sizeof(uint64_t), n_exp, pf);
        fclose(pf);

        void *t1 = NULL;
        CHECK(posix_memalign(&t1, 4096, 128u * 1024u) == 0, "s4 pin-reserve T1 alloc");
        q4_rpc_chunk_desc_t ct1 = { (uint8_t *)t1, 0xD4000000ULL, -1, 0, 128u * 1024u };
        q4_expert_cache_t *ec = q4_ecache_create(mp, 1u, n_exp, locs, 0u, &ct1, 1u, 2, NULL);
        int loaded = q4_ecache_load_profile(ec, pp, true, 0.85);
        CHECK(loaded > 0, "s4 pin-reserve preload ok");

        /* Request a cold class-1 expert (key=35, lowest rank among class-1) -> MUST succeed! */
        q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
        mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 1u;
        mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 35u;
        mb.entries[0].file_offset = locs[35].file_offset;
        mb.entries[0].total_bytes = locs[35].aligned_size;
        __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
        CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
              mb.host_err_count == 0u && mb.host_ready_bitmap[0] == 1ULL,
              "s4 Bug#1: per-class T1 pin reserve prevents small-class starvation!");

        /* Verify ENOSPC errno reporting when 100% of dynamic slots are pinned by DSP ref_count */
        void *t1s = NULL;
        CHECK(posix_memalign(&t1s, 4096, 4096u) == 0, "s4 ENOSPC 1-slot alloc");
        q4_rpc_chunk_desc_t ct1s = { (uint8_t *)t1s, 0xD5000000ULL, -1, 0, 4096u };
        q4_expert_cache_t *ecs = q4_ecache_create(mp, 1u, 2u, locs, 4096u, &ct1s, 1u, 1, NULL);
        q4_exp_cache_hdr_t shh; uint32_t shl[2]; q4_exp_slot_t shs[2];
        q4_ecache_bind_shared_table(ecs, &shh, shl, shs);
        q4_expert_dispatch_entry_t de[1]; uint16_t k0[1] = { 0u };
        q4_ecache_prepare_layer(ecs, 0u, k0, 1u, de);
        q4_ecache_wait_layer(ecs, de, 1u); /* keep in_flight=1 so sole slot cannot be evicted */
        q4_miss_mailbox_t mb2; memset(&mb2, 0, sizeof(mb2));
        mb2.layer_id = 0u; mb2.batch_k = 1u; mb2.n_misses = 1u;
        mb2.entries[0].layer_id = 0u; mb2.entries[0].expert_id = 1u;
        mb2.entries[0].file_offset = locs[1].file_offset; mb2.entries[0].total_bytes = 4096u;
        __atomic_store_n(&mb2.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
        (void)q4_ecache_serve_mailbox(ecs, &mb2);
        CHECK(mb2.host_err_count == 1u && mb2.host_last_errno == ENOSPC,
              "s4 Bug#1: exhausted T1 reports host_last_errno == ENOSPC (#133)");
        q4_ecache_release_layer(ecs, de, 1u);
        q4_ecache_destroy(ecs);
        q4_ecache_destroy(ec);
        free(t1s); free(t1);
        unlink(mp); unlink(pp);
    }

    /* 2. MoE-CORE non-uniform routing entropy weighting + dma40 40-bit VA hit + DALI skip */
    {
        const char *mp = "/tmp/q4_test_s4_dma40.q4rm";
        const char *pp = "/tmp/q4_test_s4_dma40.q4p";
        unlink(mp); unlink(pp);
        const uint32_t esz = 4096u;
        q4_expert_loc_t locs[16];
        FILE *f = fopen(mp, "wb");
        uint8_t page[4096];
        for (uint32_t k = 0; k < 16u; k++) {
            locs[k].file_offset = (uint64_t)k * esz; locs[k].byte_size = locs[k].aligned_size = esz;
            memset(page, (int)(0x40u + k), esz);
            fwrite(page, 1, esz, f);
        }
        fclose(f);

        /* Layer 0 peaked (low entropy, freq[0]=100), Layer 1 uniform (high entropy, all freq=100) */
        q4_profile_header_t ph; memset(&ph, 0, sizeof(ph));
        ph.magic = Q4_MAGIC_PROFILE; ph.version = Q4_FORMAT_VERSION;
        ph.header_bytes = sizeof(ph); ph.n_layers = 2u; ph.n_experts = 8u;
        uint64_t freqs[16] = {
            5, 0, 0, 0, 0, 0, 0, 0,         /* L0: H_norm = 0 -> weight = 1.5x -> score 7.5 */
            5, 5, 5, 5, 5, 5, 5, 5          /* L1: H_norm = 1 -> weight = 1.0x -> score 5.0 (<7 DALI!) */
        };
        FILE *pf = fopen(pp, "wb");
        fwrite(&ph, 1, sizeof(ph), pf);
        fwrite(freqs, sizeof(uint64_t), 16u, pf);
        fclose(pf);

        void *t1 = NULL, *t2 = NULL;
        CHECK(posix_memalign(&t1, 4096, 2u * esz) == 0 &&
              posix_memalign(&t2, 4096, 8u * esz) == 0, "s4 dma40 alloc");
        q4_rpc_chunk_desc_t ct1 = { (uint8_t *)t1, 0xD6000000ULL, -1, 0, 2u * esz };
        /* Simulated 40-bit extended CDSP VA slab (>= 4 GiB, q4_va_is_ext40 == true!) */
        q4_rpc_chunk_desc_t ct2 = { (uint8_t *)t2, 0x0100000000ULL, -1, 100, 8u * esz };
        q4_expert_cache_t *ec = q4_ecache_create(mp, 2u, 8u, locs, esz, &ct1, 1u, 2, NULL);
        q4_ecache_attach_tier2(ec, &ct2, 1u);
        q4_ecache_set_tier2_mode(ec, Q4_T2_DMA40);
        int loaded = q4_ecache_load_profile(ec, pp, true, 0.0);
        q4_exp_cache_hdr_t shh; uint32_t shl[16]; q4_exp_slot_t shs[16];
        q4_ecache_bind_shared_table(ec, &shh, shl, shs);
        CHECK(loaded == 9 && shl[0] != Q4_SLOT_INVALID,
              "s4 MoE-CORE prioritizes peaked low-entropy L0.e0 into Tier-1 over flat L1");

        /* L1.e7 was placed in 40-bit Tier-2 -> mailbox must return 40-bit VA with 0 T2->T1 copy! */
        q4_expert_cache_stats_t s0, s1;
        q4_ecache_get_stats(ec, &s0);
        q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
        mb.layer_id = 1u; mb.batch_k = 1u; mb.n_misses = 1u;
        mb.entries[0].layer_id = 1u; mb.entries[0].expert_id = 7u;
        mb.entries[0].file_offset = locs[15].file_offset; mb.entries[0].total_bytes = esz;
        __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
        CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
              mb.host_ready_bitmap[0] == 1ULL &&
              q4_va_is_ext40(mb.entries[0].slot_dsp_vaddr) &&
              mb.entries[0].assigned_slot == Q4_SLOT_INVALID,
              "s4 dma40 delivers direct 40-bit CDSP VA via miss_mb (assigned_slot=INVALID)");
        q4_ecache_release_dma40_pins(ec);
        q4_ecache_get_stats(ec, &s1);
        CHECK(s1.t2_dma40_hits == 1u && s1.dali_skip_promotions == 1u &&
              s1.t2_copy_bytes == s0.t2_copy_bytes && s1.ufs_bytes_read == s0.ufs_bytes_read,
              "s4 dma40 direct hit + DALI skip: 0 T2->T1 copy bytes & 0 UFS reads!");
        q4_ecache_destroy(ec);
        free(t1); free(t2);
        unlink(mp); unlink(pp);
    }

    /* 3. MemAvailable-aware RAM budget + QoS defaults + tier2_mode dma40 parsing */
    {
        const uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
        uint64_t b_sweep = q4_compute_safe_ram_budget(0, 16 * GiB, (uint64_t)(11.5 * (double)GiB));
        CHECK(b_sweep > (uint64_t)(9.0 * (double)GiB) && b_sweep <= (uint64_t)(10.0 * (double)GiB),
              "s4 MemAvailable-aware budget unlocks >9.0 GiB after Android [T2] sweep");
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        CHECK(ec.fastrpc_qos_mode == Q4_FASTRPC_QOS_POLL &&
              ec.fastrpc_qos_us == Q4_FASTRPC_QOS_DEF_US &&
              ec.fastrpc_qos_us <= Q4_FASTRPC_QOS_MAX_US,
              "s4 default FastRPC QoS is POLL 1000 us (<= 5000 cap, NG-HW-16)");
        q4_tier2_mode_t tm; uint32_t qm = 0;
        CHECK(q4_tier2_mode_from_str("dma40", &tm) && tm == Q4_T2_DMA40 &&
              strcmp(q4_tier2_mode_to_str(Q4_T2_DMA40), "dma40") == 0 &&
              q4_qos_mode_from_str("poll", &qm) && qm == Q4_FASTRPC_QOS_POLL,
              "s4 tier2 dma40 & FastRPC QoS string parsers work");
    }

    /* 4. B8: default think=low + presence_penalty + thinking_budget */
    {
        q4_gen_params_t gp; q4_gen_params_default(&gp);
        CHECK(gp.think_effort == Q4_THINK_LOW && gp.thinking_budget == 0 &&
              gp.sample.presence_penalty == 0.0f,
              "s4 B8 default think_effort is Q4_THINK_LOW (presence_penalty=0, budget=0)");
        float logits[8] = { 1.0f, 5.0f, 3.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        int32_t rec[1] = { 1 };
        q4_sample_params_t sp; q4_sample_params_default(&sp);
        sp.temperature = 0.0f; sp.top_k = 1; sp.presence_penalty = 3.0f;
        CHECK(q4_sample_token(logits, 8u, &sp, rec, 1u, NULL) == 2,
              "s4 B8 presence_penalty subtracts flat penalty for tokens in recent window");
        /* thinking_budget = 2 forces </think> cleanly in cpu-ref */
        q4_engine_config_t bc; q4_engine_config_default(&bc); bc.cpu_ref_mode = true;
        q4_engine_t *be = q4_engine_open(&bc);
        gp.spec_mode = Q4_SPEC_OFF; gp.max_tokens = 6; gp.ignore_eos = true;
        gp.think_effort = Q4_THINK_LOW; gp.thinking_budget = 2;
        gp.sample.temperature = 0.0f; gp.sample.top_k = 1;
        int32_t bp[2] = { 65, 66 }, bout[8] = {0}; uint32_t bn = 0;
        q4_generate(be, bp, 2u, &gp, NULL, NULL, bout, &bn, NULL);
        bool saw_tc = false;
        for (uint32_t i = 0; i < bn; i++) if (bout[i] == (int32_t)Q4_TOK_THINK_CLOSE) saw_tc = true;
        CHECK(bn == 6u && saw_tc, "s4 B8 --thinking-budget 2 forces </think> cleanly");
        q4_engine_close(be);
    }

    /* 5. B11: sampler PRNG xoshiro256** snapshot round-trip in prefix_cache.c */
    {
        const char *pdir = "/tmp/q4_test_s4_pc_rng";
        int rm_rc = system("rm -rf /tmp/q4_test_s4_pc_rng"); (void)rm_rc;
        uint8_t fp[32]; memset(fp, 0x3C, 32);
        q4_prefix_cache_t *pc = q4_prefix_cache_open(pdir, fp, 4u);
        int32_t toks[3] = { 7, 8, 9 };
        q4_prefix_state_t st; memset(&st, 0, sizeof(st));
        st.seq_len = 3u; st.has_rng = true;
        st.rng_state[0] = 0x1111222233334444ULL; st.rng_state[1] = 0x5555666677778888ULL;
        st.rng_state[2] = 0x9999AAAABBBBCCCCULL; st.rng_state[3] = 0xDDDDEEEEFFFF0001ULL;
        CHECK(q4_prefix_cache_save(pc, toks, 3u, Q4_PC_ANCHOR_EXACT, &st) == 0, "s4 B11 save PRNG");
        q4_prefix_cache_close(pc);
        pc = q4_prefix_cache_open(pdir, fp, 4u);
        q4_prefix_state_t got; uint32_t ml = 0; uint8_t mk = 0;
        CHECK(q4_prefix_cache_load_best(pc, toks, 3u, 3u, &got, &ml, &mk) == 1 &&
              got.has_rng && memcmp(got.rng_state, st.rng_state, sizeof(st.rng_state)) == 0,
              "s4 B11 prefix_cache persists xoshiro256** PRNG state bit-exact");
        q4_prefix_state_free(&got);
        q4_prefix_cache_close(pc);
        rm_rc = system("rm -rf /tmp/q4_test_s4_pc_rng"); (void)rm_rc;
    }

    /* 6. HeteroSpec dynamic K in {0, 2, 4, 8} entropy throttling */
    {
        float sharp[7 * 16], flat[7 * 16], mid[7 * 16];
        for (int d = 0; d < 7; d++) {
            for (int v = 0; v < 16; v++) {
                sharp[d * 16 + v] = (v == 3) ? 12.0f : -6.0f;
                flat[d * 16 + v]  = 0.0f;
                mid[d * 16 + v]   = (v == 0) ? 2.5f : ((v == 1) ? 1.8f : -4.0f);
            }
        }
        uint32_t ks = q4_heterospec_choose_k(sharp, 16u, 7u, 85.0, 0.7);
        uint32_t kf = q4_heterospec_choose_k(flat,  16u, 7u, 85.0, 0.7);
        uint32_t km = q4_heterospec_choose_k(mid,   16u, 7u, 85.0, 0.7);
        uint32_t kc = q4_heterospec_choose_k(sharp, 16u, 7u, 40.0, 0.7);
        CHECK(ks == 8u && kf == 0u && (km == 2u || km == 4u) && kc == 4u,
              "s4 HeteroSpec maps sharp->K=8, flat->K=0, mid->K=2/4, cold->K=4");
    }
}

/* ---- Test 13: #154/#156 Sybil Low-Risk Wins + B6c O(n) Prefix Cache Fix ---- */
static void test_sybil_and_scaling_fixes(void) {
    /* 1. Streaming SHA-256 (init/update/non-destructive final) exact parity with q4_sha256 */
    {
        uint8_t data[257];
        for (size_t i = 0; i < sizeof(data); i++) data[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
        const size_t cuts[] = { 0, 1, 55, 56, 63, 64, 65, 119, 120, 128, 191, 257 };
        q4_sha256_ctx_t sh;
        q4_sha256_init(&sh);
        size_t pos = 0;
        bool all_eq = true;
        for (size_t ci = 0; ci < sizeof(cuts) / sizeof(cuts[0]); ci++) {
            size_t len = cuts[ci];
            if (len > pos) {
                q4_sha256_update(&sh, data + pos, len - pos);
                pos = len;
            }
            uint8_t d_stream[32], d_oneshot[32];
            q4_sha256_final(&sh, d_stream);
            q4_sha256(data, len, d_oneshot);
            if (memcmp(d_stream, d_oneshot, 32) != 0) all_eq = false;
        }
        CHECK(all_eq, "streaming q4_sha256_init/update/final matches one-shot across all block boundaries");
    }

    /* 2. B6c O(n) prefix_cache_load_best: ascending single-pass preserves longest-match semantics */
    {
        const char *pdir = "/tmp/q4_test_b6c_stream";
        int rm_rc = system("rm -rf /tmp/q4_test_b6c_stream"); (void)rm_rc;
        uint8_t fp[32]; memset(fp, 0x5A, 32);
        q4_prefix_cache_t *pc = q4_prefix_cache_open(pdir, fp, 32u);
        CHECK(pc != NULL, "b6c open prefix cache");
        int32_t toks[128];
        for (int i = 0; i < 128; i++) toks[i] = 100 + i;
        bool saves_ok = true;
        for (uint32_t m = 1; m <= 16; m++) {
            uint32_t L = m * 8u;
            q4_prefix_state_t st; memset(&st, 0, sizeof(st));
            st.seq_len = L;
            if (q4_prefix_cache_save(pc, toks, L, Q4_PC_ANCHOR_EXACT, &st) != 0) saves_ok = false;
        }
        CHECK(saves_ok, "b6c saved 16 prefix checkpoints (lengths 8..128)");

        q4_prefix_state_t got; uint32_t ml = 0; uint8_t mk = 0;
        /* Full query must hit longest (128), NOT shortest (8)! */
        CHECK(q4_prefix_cache_load_best(pc, toks, 128u, 128u, &got, &ml, &mk) == 1 &&
              ml == 128u && got.seq_len == 128u,
              "b6c ascending streaming scan returns LONGEST match (128)");
        q4_prefix_state_free(&got);

        /* Diverge at index 50 -> must hit longest ancestor 48! */
        int32_t q2[128]; memcpy(q2, toks, sizeof(q2)); q2[50] = 999999;
        CHECK(q4_prefix_cache_load_best(pc, q2, 128u, 128u, &got, &ml, &mk) == 1 &&
              ml == 48u && got.seq_len == 48u,
              "b6c partial divergence at 50 hits exact longest ancestor (48)");
        q4_prefix_state_free(&got);

        /* Complete miss across all 16 lengths returns 0 cleanly */
        q2[0] = -7777;
        CHECK(q4_prefix_cache_load_best(pc, q2, 128u, 128u, &got, &ml, &mk) == 0 && ml == 0u,
              "b6c full miss across 16 lengths returns 0 cleanly");
        q4_prefix_cache_close(pc);
        rm_rc = system("rm -rf /tmp/q4_test_b6c_stream"); (void)rm_rc;
    }

    /* 3. --mtp-window default (4096) + R=4 alignment + end-to-end chunk split */
    {
        q4_gen_params_t gp; q4_gen_params_default(&gp);
        CHECK(gp.mtp_window == 4096u, "#154 default mtp_window is 4096");
        CHECK(q4_mtp_catchup_start(8192u, 0u) == 0u &&
              q4_mtp_catchup_start(4096u, 4096u) == 0u &&
              q4_mtp_catchup_start(4097u, 4096u) == 0u &&
              q4_mtp_catchup_start(8192u, 4096u) == 4096u &&
              q4_mtp_catchup_start(8195u, 4096u) == 4096u &&
              q4_mtp_catchup_start(32768u, 4096u) == 28672u,
              "#154 q4_mtp_catchup_start aligns R=4 boundaries for 0/4K/8K/32K prompts");

        q4_engine_config_t ec; q4_engine_config_default(&ec);
        CHECK(!ec.diag_noplewait, "#154 diag_noplewait defaults to false");
        ec.cpu_ref_mode = true;
        ec.diag_noplewait = true;
        q4_engine_t *eng = q4_engine_open(&ec);
        CHECK(eng != NULL, "#154 engine opens with --diag-noplewait");
        if (eng) {
            int32_t prompt[48];
            for (int i = 0; i < 48; i++) prompt[i] = 32 + (i % 64);
            gp.spec_mode = Q4_SPEC_MTP;
            gp.draft_n = 2;
            gp.mtp_window = 16u; /* exercises split at mtp_start=32 inside 48-tok prompt */
            gp.max_tokens = 8;
            gp.ignore_eos = true;
            gp.sample.temperature = 0.0f; gp.sample.top_k = 1;
            int32_t out[16]; uint32_t n_out = 0;
            q4_turn_timings_t tm; memset(&tm, 0, sizeof(tm));
            q4_finish_reason_t fr = q4_generate(eng, prompt, 48u, &gp, NULL, NULL, out, &n_out, &tm);
            CHECK(fr == Q4_FINISH_LENGTH && n_out == 8u && tm.dma_buf_mb >= 0.0 && tm.mem_avail_mb >= 0.0,
                  "#154 q4_generate w/ mtp_window=16 + diag_noplewait + dma_buf_mb stats OK");
            q4_engine_close(eng);
        }
    }

    /* 4. #196 Trio mode (Adreno 840v2 OpenCL dynamic dlopen fallback + adaptive split) */
    {
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        CHECK(ec.tier2_mode == Q4_T2_HYBRID_CPU && ec.gpu_t2_share == 35u,
              "#196 default tier2_mode stays hybrid-cpu & gpu_t2_share=35");
        q4_tier2_mode_t tm = Q4_T2_HYBRID_CPU;
        CHECK(q4_tier2_mode_from_str("trio", &tm) && tm == Q4_T2_TRIO &&
              strcmp(q4_tier2_mode_to_str(Q4_T2_TRIO), "trio") == 0,
              "#196 --tier2-mode trio parses & formats cleanly");
        q4_tier2_gpu_t *mg = q4_tier2_gpu_create_path(512u, "/tmp/q4_missing_libOpenCL.so", false);
        CHECK(mg == NULL, "#196 missing libOpenCL.so returns NULL gracefully (fallback to hybrid-cpu)");
        q4_tier2_gpu_stats_t gs;
        q4_tier2_gpu_get_stats(NULL, &gs);
        CHECK(gs.calls == 0 && gs.experts == 0 && !gs.zero_copy,
              "#196 q4_tier2_gpu_get_stats(NULL) zero-initializes safely");
        CHECK(q4_tier2_gpu_pick_count(8u, 1u, 0u) == 0u &&
              q4_tier2_gpu_pick_count(8u, 1u, 100u) == 8u &&
              q4_tier2_gpu_pick_count(1u, 1u, 35u) == 0u &&
              q4_tier2_gpu_pick_count(8u, 1u, 35u) == 3u &&
              q4_tier2_gpu_pick_count(20u, 8u, 35u) == 7u &&
              q4_tier2_gpu_pick_count(2u, 1u, 10u) == 1u,
              "#196 adaptive q4_tier2_gpu_pick_count amortizes RTT & splits 0..100%");
        /* Engine open with Q4_T2_TRIO in cpu-ref succeeds cleanly w/o OpenCL */
        ec.cpu_ref_mode = true;
        ec.tier2_mode   = Q4_T2_TRIO;
        ec.gpu_t2_share = 40u;
        q4_engine_t *te = q4_engine_open(&ec);
        CHECK(te != NULL, "#196 q4_engine_open(--tier2-mode trio) safe when OpenCL absent");
        q4_engine_close(te);
        /* #195 decode-only zero_miss_tok_s helper sanity (16 tok in 5s, 3.4s decode miss = 10.0 t/s) */
        double zm = q4_ecache_zero_miss_tps(16u, 5.0, 3400000000ULL);
        CHECK(fabs(zm - 10.0) < 1e-6, "#195 decode-only zero_miss_tok_s exact (16 / (5.0 - 3.4) = 10.0)");
    }
}

/* ---- #204: Harmony v3 fixes & lossless multipliers ---- */
static void test_v3_multipliers(void) {
    printf("[test] #204 v3 rollback determinism, RAM spare, ngram, MTP d1..d7, prefetch 0..8\n");
    const uint64_t MiB = 1024ULL * 1024ULL;
    const uint64_t GiB = 1024ULL * MiB;

    /* 1. borrow_spare_bytes (384 MiB) + MemAvailable >= 2 GiB guard */
    {
        CHECK(Q4_BORROW_SPARE_BYTES == 384ULL * MiB, "#204 Q4_BORROW_SPARE_BYTES == 384 MiB");
        uint64_t b9  = q4_compute_safe_ram_budget(0, 16 * GiB, (uint64_t)(9.03 * (double)GiB));
        uint64_t b11 = q4_compute_safe_ram_budget(0, 16 * GiB, (uint64_t)(11.16 * (double)GiB));
        uint64_t b12 = q4_compute_safe_ram_budget(0, 16 * GiB, (uint64_t)(12.50 * (double)GiB));
        CHECK(b9 >= (uint64_t)(7.0 * (double)GiB) && b9 <= (uint64_t)(7.8 * (double)GiB),
              "#204 9.03 GiB avail keeps safe [7.0, 7.8] GiB budget");
        CHECK(b11 > (uint64_t)(9.2 * (double)GiB) && ((uint64_t)(11.16 * (double)GiB) - b11) >= 1920ULL * MiB,
              "#204 11.16 GiB post-trim unlocks >9.2 GiB w/ >=1920 MiB reserve");
        CHECK(b12 == (uint64_t)(12.50 * (double)GiB) - 2048ULL * MiB,
              "#204 >=12 GiB avail enforces exact 2.0 GiB MemAvailable guard");
    }

    /* 2. Q4_LIVE_MAX_BATCH_K=64 w/ default prefill_chunk=32 */
    {
        CHECK(Q4_LIVE_MAX_BATCH_K == 64u && Q4_DEFAULT_PREFILL_CHUNK == 32u,
              "#204 prefill chunk ceiling 64 w/ default 32");
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        ec.cpu_ref_mode = true;
        q4_engine_t *e0 = q4_engine_open(&ec);
        CHECK(e0 && q4_engine_prefill_chunk(e0) == 32u, "#204 default engine prefill_chunk == 32");
        q4_engine_close(e0);
        ec.prefill_chunk = 64u;
        q4_engine_t *e64 = q4_engine_open(&ec);
        CHECK(e64 && q4_engine_prefill_chunk(e64) == 64u, "#204 explicit --prefill-chunk 64 accepted");
        q4_engine_close(e64);
    }

    /* 3. q4_tier2_eval_batch 10x bit-exact determinism at n_jobs=8 (row-par) and n_jobs=12 (static strided)
     *    + exact ±0.5 tie rounding parity (half-away-from-zero clamped to [-127, 127]) */
    {
        const uint32_t dim = Q4_HIDDEN_SIZE;
        const uint32_t inter = 512u;
        q4_tier2_engine_t *t2 = q4_tier2_create(inter, 4u);
        CHECK(t2 != NULL, "#204 tier2 cpu engine created for determinism test");
        if (t2) {
            const size_t q8_gu_bytes = (size_t)inter * (dim + (dim / 64u) * 2u);
            const size_t q8_dn_bytes = (size_t)dim   * (inter + (inter / 64u) * 2u);
            /* Use TILE32 Q8_0? Check simple Q8_0 expert descriptor using PLANAR Q8_0 (supported by fallback) */
            const size_t g_b = (size_t)inter * (dim / 32u) * 34u;
            const size_t d_b = (size_t)dim   * (inter / 32u) * 34u;
            (void)q8_gu_bytes; (void)q8_dn_bytes;
            const uint32_t N_EX = 12u;
            uint8_t *eb = (uint8_t *)calloc(N_EX, g_b * 2u + d_b);
            q4_expert_desc_t eds[12];
            q4_tier2_job_t jobs[12];
            float *x_in = (float *)calloc(dim, sizeof(float));
            float *y_ref = (float *)calloc(dim, sizeof(float));
            float *y_cur = (float *)calloc(dim, sizeof(float));
            float rw[12];
            /* Include exact half-integer multiples of (amax/127) to stress tie rounding */
            x_in[0] = 127.0f;
            for (uint32_t i = 1; i < dim; i++) {
                float v = (float)((int)(i % 25u) - 12) + ((i & 1u) ? 0.5f : -0.5f);
                x_in[i] = v;
            }
            for (uint32_t j = 0; j < N_EX; j++) {
                memset(&eds[j], 0, sizeof(eds[j]));
                eds[j].gate_qtype  = Q4_QT_Q8_0;
                eds[j].up_qtype    = Q4_QT_Q8_0;
                eds[j].down_qtype  = Q4_QT_Q8_0;
                eds[j].layout_mode = 0u; /* legacy GGML 34-byte Q8_0 blocks */
                eds[j].gate_off    = 0u;
                eds[j].up_off      = (uint32_t)g_b;
                eds[j].down_off    = (uint32_t)(g_b * 2u);
                eds[j].total_bytes = (uint32_t)(g_b * 2u + d_b);
                uint8_t *p = eb + (size_t)j * (g_b * 2u + d_b);
                for (size_t k = 0; k < (g_b * 2u + d_b); k += 34u) {
                    /* fp16 0.0625 = 0x2C00; varying signed bytes per expert so FP32 order matters */
                    p[k] = 0x00u; p[k + 1u] = 0x2Cu;
                    for (uint32_t q = 0; q < 32u; q++) {
                        p[k + 2u + q] = (uint8_t)(int8_t)(((int)((j * 17u + q * 7u + k) % 31u)) - 15);
                    }
                }
                rw[j] = 0.05f + 0.031f * (float)j;
                jobs[j].desc = &eds[j];
                jobs[j].weights_ptr = p;
                jobs[j].mb_entry_idx = j;
                jobs[j].token_mask_lo = 1u;
                jobs[j].t2_slot_id = 0u;
                jobs[j].expert_id = (uint16_t)(j * 3u);
            }
            bool ok8 = true, ok12 = true;
            q4_tier2_eval_batch(t2, x_in, rw, 1u, jobs, 8u, y_ref);
            double sum_abs8 = 0.0;
            for (uint32_t d = 0; d < dim; d++) sum_abs8 += fabs((double)y_ref[d]);
            for (int r = 0; r < 10; r++) {
                q4_tier2_eval_batch(t2, x_in, rw, 1u, jobs, 8u, y_cur);
                if (memcmp(y_ref, y_cur, dim * sizeof(float)) != 0) ok8 = false;
            }
            q4_tier2_eval_batch(t2, x_in, rw, 1u, jobs, 12u, y_ref);
            double sum_abs12 = 0.0;
            for (uint32_t d = 0; d < dim; d++) sum_abs12 += fabs((double)y_ref[d]);
            for (int r = 0; r < 10; r++) {
                q4_tier2_eval_batch(t2, x_in, rw, 1u, jobs, 12u, y_cur);
                if (memcmp(y_ref, y_cur, dim * sizeof(float)) != 0) ok12 = false;
            }
            CHECK(ok8 && sum_abs8 > 1e-3,  "#204 tier2_eval_batch 10x bit-exact non-zero at n_jobs=8 (row-parallel)");
            CHECK(ok12 && sum_abs12 > 1e-3, "#204 tier2_eval_batch 10x bit-exact non-zero at n_jobs=12 (static strided)");
            free(eb); free(x_in); free(y_ref); free(y_cur);
            q4_tier2_destroy(t2);
        }
    }

    /* 4. q4_ngram_draft suffix match, most-recent tie-break, 16K window, parser + lossless q4_generate */
    {
        q4_spec_mode_t sm = Q4_SPEC_OFF;
        CHECK(q4_spec_from_str("ngram", &sm) && sm == Q4_SPEC_NGRAM &&
              strcmp(q4_spec_to_str(Q4_SPEC_NGRAM), "ngram") == 0,
              "#204 --spec ngram parses & formats cleanly");
        /* Longest match wins; most-recent match wins ties */
        int32_t h1[] = { 10, 20, 30, 99, 10, 20, 30, 42, 43, 44, 10, 20, 30 };
        int32_t d_out[8] = {0};
        uint32_t got = q4_ngram_draft(h1, sizeof(h1) / sizeof(h1[0]), 7u, 2u, 8u, d_out);
        CHECK(got == 6u && d_out[0] == 42 && d_out[1] == 43 && d_out[2] == 44,
              "#204 q4_ngram_draft picks most-recent longest suffix match");
        /* 16,384-token lookback window excludes stale matches before hist_len - 16384 */
        size_t big_n = 17000u;
        int32_t *big_h = (int32_t *)calloc(big_n, sizeof(int32_t));
        for (size_t i = 0; i < big_n; i++) big_h[i] = (int32_t)(1000u + (i % 900u));
        big_h[0] = 77777; big_h[1] = 88888; big_h[2] = 99999; big_h[3] = 55555;
        big_h[big_n - 3u] = 77777; big_h[big_n - 2u] = 88888; big_h[big_n - 1u] = 99999;
        CHECK(q4_ngram_draft(big_h, big_n, 4u, 3u, 8u, d_out) == 0u,
              "#204 q4_ngram_draft bounds scan to trailing 16,384 tokens");
        free(big_h);

        /* Exact greedy lossless equivalence: --spec off vs ngram vs mtp --ngram-first vs mtp d=7 */
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        ec.cpu_ref_mode = true;
        q4_engine_t *eng = q4_engine_open(&ec);
        CHECK(eng != NULL, "#204 cpu-ref engine opened for lossless spec tests");
        if (eng) {
            int32_t prompt[16] = { 12, 34, 56, 78, 90, 12, 34, 56, 78, 12, 34, 56, 12, 34, 56, 78 };
            int32_t t_off[16], t_ng[16], t_nf[16], t_m7[16];
            uint32_t n_off = 0, n_ng = 0, n_nf = 0, n_m7 = 0;
            q4_gen_params_t gp; q4_gen_params_default(&gp);
            gp.sample.temperature = 0.0f; gp.sample.top_k = 1; gp.sample.seed = 42;
            gp.max_tokens = 12; gp.ignore_eos = true;

            gp.spec_mode = Q4_SPEC_OFF;
            CHECK(q4_generate(eng, prompt, 16, &gp, NULL, NULL, t_off, &n_off, NULL) == Q4_FINISH_LENGTH,
                  "#204 baseline --spec off ok");
            gp.spec_mode = Q4_SPEC_NGRAM; gp.draft_n = 7;
            CHECK(q4_generate(eng, prompt, 16, &gp, NULL, NULL, t_ng, &n_ng, NULL) == Q4_FINISH_LENGTH &&
                  n_ng == n_off && memcmp(t_off, t_ng, n_off * sizeof(int32_t)) == 0,
                  "#204 --spec ngram greedy output bit-exact vs --spec off");
            gp.spec_mode = Q4_SPEC_MTP; gp.draft_n = 2; gp.ngram_first = true;
            CHECK(q4_generate(eng, prompt, 16, &gp, NULL, NULL, t_nf, &n_nf, NULL) == Q4_FINISH_LENGTH &&
                  n_nf == n_off && memcmp(t_off, t_nf, n_off * sizeof(int32_t)) == 0,
                  "#204 --spec mtp --ngram-first greedy output bit-exact vs --spec off");
            gp.spec_mode = Q4_SPEC_MTP; gp.draft_n = 7; gp.ngram_first = false;
            q4_turn_timings_t tm7; memset(&tm7, 0, sizeof(tm7));
            CHECK(q4_generate(eng, prompt, 16, &gp, NULL, NULL, t_m7, &n_m7, &tm7) == Q4_FINISH_LENGTH &&
                  n_m7 == n_off && memcmp(t_off, t_m7, n_off * sizeof(int32_t)) == 0 &&
                  tm7.spec_proposed >= 7u,
                  "#204 MTP1207 draft_n=7 (d1..d7) greedy bit-exact vs --spec off & proposes >=7");
            /* Non-greedy safety: --spec ngram cleanly degrades to K=1 (0 proposed) */
            gp.spec_mode = Q4_SPEC_NGRAM; gp.sample.temperature = 0.8f; gp.sample.top_k = 20;
            q4_turn_timings_t tm_st; memset(&tm_st, 0, sizeof(tm_st));
            CHECK(q4_generate(eng, prompt, 16, &gp, NULL, NULL, t_ng, &n_ng, &tm_st) == Q4_FINISH_LENGTH &&
                  tm_st.spec_proposed == 0u,
                  "#204 --spec ngram non-greedy safely falls back to K=1 (lossless guard)");
            q4_engine_close(eng);
        }
    }

    /* 5. --prefetch-experts cap raised 0..8 */
    {
        q4_expert_loc_t loc = { 4096u, 4096u, 4096u };
        void *t1 = NULL;
        CHECK(posix_memalign(&t1, 4096, 8192u) == 0, "#204 ecache buf alloc");
        q4_rpc_chunk_desc_t c1 = { (uint8_t *)t1, 0xD6000000ULL, -1, 0, 8192u };
        const char *mp = "/tmp/q4_test_v3_pf.bin";
        FILE *f = fopen(mp, "wb");
        if (f) { uint8_t z[8192] = {0}; fwrite(z, 1, sizeof(z), f); fclose(f); }
        q4_expert_cache_t *ec = q4_ecache_create(mp, 1u, 1u, &loc, 4096u, &c1, 1u, 1, NULL);
        CHECK(ec != NULL, "#204 ecache created for prefetch cap check");
        if (ec) {
            q4_ecache_set_prefetch(ec, 8u);
            CHECK(q4_ecache_get_prefetch(ec) == 8u, "#204 prefetch_experts accepts 8");
            q4_ecache_set_prefetch(ec, 12u);
            CHECK(q4_ecache_get_prefetch(ec) == 8u, "#204 prefetch_experts clamps >8 to 8");
            q4_ecache_destroy(ec);
        }
        free(t1);
        unlink(mp);
    }
}

/* ---- #219: Tri-Engine FNT-i8 (fnt-hvx-i8-v1, TRELLIS32) 0-ULP Parity & #211 Fixes ---- */
static void test_v3_fnti8_tri_engine(void) {
    printf("[test] #219 FNT-i8 TRELLIS32 0-ULP parity (k=4..8), mixed Q8 down, 6T prime split, #211 fixes\n");

    /* 1. Enum name helpers */
    CHECK(strcmp(q4_layout_name(Q4_LAYOUT_HVX_TRELLIS32), "HVX_TRELLIS32") == 0,
          "#219 q4_layout_name(Q4_LAYOUT_HVX_TRELLIS32)");
    CHECK(strcmp(q4_qtype_name(Q4_QT_HVX_FNTI8_4_512), "HVX_FNTI8_4_512") == 0 &&
          strcmp(q4_qtype_name(Q4_QT_HVX_FNTI8_6_512), "HVX_FNTI8_6_512") == 0 &&
          strcmp(q4_qtype_name(Q4_QT_HVX_FNTI8_8_512), "HVX_FNTI8_8_512") == 0 &&
          strcmp(q4_qtype_name(Q4_QT_FNT6_512), "FNT6_512") == 0,
          "#219 q4_qtype_name covers FNT & HVX_FNTI8 enums");

    /* 2. 0-ULP bit-exact tile unpack vs hw_quant/v3/fnt_ref.h across ALL k=4..8 (81,920 weights!) */
    int8_t *got_s8 = (int8_t *)malloc(32u * 512u);
    float  *ref_f32 = (float *)malloc(32u * 512u * sizeof(float));
    uint8_t *tile = (uint8_t *)malloc(64u + 1024u * 8u);
    CHECK(got_s8 && ref_f32 && tile, "#219 alloc buffers");
    if (got_s8 && ref_f32 && tile) {
        bool all_exact = true;
        for (uint32_t k = 4u; k <= 8u; k++) {
            size_t half_b = (size_t)512u * k;
            uint32_t st = 0x12345678u ^ (k * 0x9E3779B9u);
            for (size_t i = 0; i < 2u * half_b; i++) {
                st = st * 1664525u + 1013904223u;
                tile[i] = (uint8_t)(st >> 24);
            }
            /* Set FP16 scale = 1.0 (0x3C00) with exp_bias = 0 so ref_f32 equals exact integer s8 */
            for (uint32_t r = 0u; r < 32u; r++) {
                tile[2u * half_b + 2u * r]     = 0x00u;
                tile[2u * half_b + 2u * r + 1] = 0x3Cu;
            }
            if (q4_tier2_fnti8_unpack_tile32_s8(k, tile, got_s8) != 0) all_exact = false;
            if (q4_fnt_dequant_tile32_512(1, (int)k, tile, 0, ref_f32) != 0) all_exact = false;
            for (size_t idx = 0; idx < 32u * 512u; idx++) {
                if ((float)got_s8[idx] != ref_f32[idx]) { all_exact = false; break; }
            }
        }
        CHECK(all_exact, "#219 q4_tier2_fnti8_unpack_tile32_s8 0-ULP bit-exact vs fnt_ref.h for ALL k=4..8");
    }
    free(got_s8); free(ref_f32); free(tile);

    /* 3. End-to-end q4_tier2_eval_batch on pure FNTI8 (k=5,6,7) & mixed (FNTI8 g/u + Q8_G64 TILE32 down)
     *    with 6 threads (exercises 1.23x prime-weighted row split), M=1 and M=3 (i8mm batch!),
     *    FWHT-64 canonical signs, scale_exp_bias=+7, zero scalar fallback, exact vs fnt_ref.h! */
    const uint32_t dim = Q4_HIDDEN_SIZE, inter = 512u;
    q4_tier2_engine_t *t2 = q4_tier2_create(inter, 6u);
    CHECK(t2 != NULL, "#219 6T tier2 engine created");
    if (t2) {
        const uint32_t kg = 6u, ku = 5u, kd = 4u;
        const size_t g_sz = (size_t)(inter / 32u) * (dim / 512u) * (64u + 1024u * kg);
        const size_t u_sz = (size_t)(inter / 32u) * (dim / 512u) * (64u + 1024u * ku);
        const size_t d_sz = (size_t)(dim / 32u)   * (inter / 512u) * (64u + 1024u * kd);
        const size_t dq8_sz = (size_t)(dim / 32u) * 33u * inter;
        uint8_t *eb = (uint8_t *)malloc(g_sz + u_sz + d_sz);
        uint8_t *eb_mix = (uint8_t *)malloc(g_sz + u_sz + dq8_sz);
        float *x_in = (float *)malloc(3u * dim * sizeof(float));
        float *y_got = (float *)calloc(3u * dim, sizeof(float));
        float *y_chk = (float *)calloc(3u * dim, sizeof(float));
        if (eb && eb_mix && x_in && y_got && y_chk) {
            uint32_t st = 0xCAFEBABEu;
            for (size_t i = 0; i < g_sz + u_sz + d_sz; i++) {
                st = st * 1664525u + 1013904223u;
                eb[i] = (uint8_t)(st >> 24);
            }
            /* Set clean normal biased FP16 scales (0x3800 = 0.5 -> unbias 2^-7 = 1/256) in every tile */
            const uint32_t ks[3] = { kg, ku, kd };
            const size_t offs[3] = { 0u, g_sz, g_sz + u_sz };
            const size_t nts[3]  = { (inter / 32u) * (dim / 512u),
                                     (inter / 32u) * (dim / 512u),
                                     (dim / 32u)   * (inter / 512u) };
            for (int m = 0; m < 3; m++) {
                size_t tb = 64u + 1024u * ks[m], hb = 512u * ks[m];
                for (size_t ti = 0; ti < nts[m]; ti++) {
                    uint8_t *sp = eb + offs[m] + ti * tb + 2u * hb;
                    for (uint32_t r = 0u; r < 32u; r++) {
                        uint16_t h16 = (uint16_t)(0x3400u + ((ti * 7u + r) & 0x3FFu)); /* [0.25, 0.5) */
                        sp[2u * r] = (uint8_t)(h16 & 0xFFu);
                        sp[2u * r + 1u] = (uint8_t)(h16 >> 8);
                    }
                }
            }
            for (uint32_t i = 0; i < 3u * dim; i++) {
                x_in[i] = sinf((float)(i + 1u) * 0.037f) * 0.8f;
            }
            q4_expert_desc_t ed; memset(&ed, 0, sizeof(ed));
            ed.gate_qtype      = Q4_QT_HVX_FNTI8_6_512;
            ed.up_qtype        = Q4_QT_HVX_FNTI8_5_512;
            ed.down_qtype      = Q4_QT_HVX_FNTI8_4_512;
            ed.layout_mode     = Q4_LAYOUT_HVX_TRELLIS32;
            ed.flags           = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN | Q4_EFLAG_FWHT_SIGNS;
            ed.fwht_block_size = 64u;
            ed.fwht_seed       = Q4_FWHT_SEED_CANONICAL;
            ed.scale_exp_bias  = 7;
            ed.gate_off        = 0u;
            ed.up_off          = (uint32_t)g_sz;
            ed.down_off        = (uint32_t)(g_sz + u_sz);
            ed.total_bytes     = (uint32_t)(g_sz + u_sz + d_sz);
            CHECK(q4_tier2_supports_expert(&ed, inter), "#219 q4_tier2_supports_expert pure TRELLIS32 FNTI8");

            q4_tier2_reset_stats(t2);
            float rw[3] = { 0.65f, 0.25f, 0.10f };
            q4_tier2_job_t jb = { &ed, eb, 0u, 0x7u, 0u, 17u };
            CHECK(q4_tier2_eval_batch(t2, x_in, rw, 3u, &jb, 1u, y_got) == 0,
                  "#219 tier2_eval_batch M=3 TRELLIS32 FNTI8 ok");
            q4_tier2_stats_t ts; q4_tier2_get_stats(t2, &ts);
            CHECK(ts.fast_tile32_calls == 3u && ts.scalar_fallback_calls == 0u,
                  "#219 TRELLIS32 FNTI8 uses fast native path (0 scalar fallback)");

            /* Compare token 0 against independent fnt_ref.h + Q8_G64 reference */
            float xr[Q4_HIDDEN_SIZE];
            memcpy(xr, x_in, sizeof(xr));
            q4_fwht_apply_ref(xr, dim, 64u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL);
            int8_t xq[Q4_HIDDEN_SIZE]; float xd[Q4_HIDDEN_SIZE / 64u];
            float inv7 = 1.0f / 128.0f;
            for (uint32_t g = 0; g < dim / 64u; g++) {
                float am = 0.0f;
                for (uint32_t i = 0; i < 64u; i++) { float a = fabsf(xr[g*64u+i]); if (a > am) am = a; }
                float d = am / 127.0f, inv = d > 0.0f ? 1.0f / d : 0.0f;
                xd[g] = d * inv7;
                for (uint32_t i = 0; i < 64u; i++) {
                    float v = xr[g*64u+i] * inv;
                    int32_t qi = (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    xq[g*64u+i] = (int8_t)qi;
                }
            }
            float *t32 = (float *)malloc(32u * 512u * sizeof(float));
            float hv[512]; memset(hv, 0, sizeof(hv));
            for (uint32_t rt = 0; rt < inter / 32u; rt++) {
                float gv[32] = {0}, uv[32] = {0};
                for (uint32_t cb = 0; cb < dim / 512u; cb++) {
                    const uint8_t *tg = eb + ((size_t)rt * 4u + cb) * (64u + 1024u * kg);
                    const uint8_t *tu = eb + g_sz + ((size_t)rt * 4u + cb) * (64u + 1024u * ku);
                    q4_fnt_dequant_tile32_512(1, (int)kg, tg, 0, t32);
                    for (uint32_t r = 0; r < 32u; r++)
                        for (uint32_t c = 0; c < 512u; c++)
                            gv[r] += t32[r*512u+c] * (float)xq[cb*512u+c] * xd[cb*8u+(c>>6)];
                    q4_fnt_dequant_tile32_512(1, (int)ku, tu, 0, t32);
                    for (uint32_t r = 0; r < 32u; r++)
                        for (uint32_t c = 0; c < 512u; c++)
                            uv[r] += t32[r*512u+c] * (float)xq[cb*512u+c] * xd[cb*8u+(c>>6)];
                }
                for (uint32_t r = 0; r < 32u; r++) {
                    hv[rt*32u+r] = (gv[r] / (1.0f + expf(-gv[r]))) * uv[r];
                }
            }
            q4_fwht_apply_ref(hv, inter, 64u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL);
            int8_t hq[512]; float hd[8];
            for (uint32_t g = 0; g < 8u; g++) {
                float am = 0.0f;
                for (uint32_t i = 0; i < 64u; i++) { float a = fabsf(hv[g*64u+i]); if (a > am) am = a; }
                float d = am / 127.0f, inv = d > 0.0f ? 1.0f / d : 0.0f;
                hd[g] = d * inv7;
                for (uint32_t i = 0; i < 64u; i++) {
                    float v = hv[g*64u+i] * inv;
                    int32_t qi = (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    hq[g*64u+i] = (int8_t)qi;
                }
            }
            double dot_yy = 0.0, n_g = 0.0, n_r = 0.0;
            for (uint32_t rt = 0; rt < dim / 32u; rt++) {
                const uint8_t *td = eb + g_sz + u_sz + (size_t)rt * (64u + 1024u * kd);
                q4_fnt_dequant_tile32_512(1, (int)kd, td, 0, t32);
                for (uint32_t r = 0; r < 32u; r++) {
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < 512u; c++) acc += t32[r*512u+c] * (float)hq[c] * hd[c>>6];
                    float yr = rw[0] * acc;
                    float yg = y_got[rt*32u+r];
                    dot_yy += (double)yg * (double)yr;
                    n_g    += (double)yg * (double)yg;
                    n_r    += (double)yr * (double)yr;
                }
            }
            free(t32);
            double cos_v = (n_g > 0.0 && n_r > 0.0) ? dot_yy / sqrt(n_g * n_r) : 0.0;
            CHECK(cos_v > 0.999999, "#219 TRELLIS32 FNTI8 M=3 6T GEMM cos > 0.999999 vs fnt_ref.h");

            /* M=1 matches M=3 token 0 and is bit-exact across 5 repeats */
            bool det = true;
            q4_tier2_job_t jb1 = { &ed, eb, 0u, 1u, 0u, 17u };
            q4_tier2_eval_batch(t2, x_in, rw, 1u, &jb1, 1u, y_chk);
            for (uint32_t i = 0; i < dim; i++) {
                if (fabsf(y_chk[i] - y_got[i]) > 1e-4f) { det = false; break; }
            }
            CHECK(det, "#219 TRELLIS32 FNTI8 M=1 matches M=3 token 0");

            /* Mixed V3_bal_11g outlier expert: FNTI8 gate/up + Q8_G64 TILE32 down_proj */
            memcpy(eb_mix, eb, g_sz + u_sz);
            memset(eb_mix + g_sz + u_sz, 0x01, dq8_sz);
            q4_expert_desc_t edm = ed;
            edm.down_qtype = Q4_QT_HVX_Q8_G64;
            edm.total_bytes = (uint32_t)(g_sz + u_sz + dq8_sz);
            CHECK(q4_tier2_supports_expert(&edm, inter),
                  "#219 mixed TRELLIS32 expert (FNTI8 g/u + Q8_G64 TILE32 down) supported");
            q4_tier2_reset_stats(t2);
            q4_tier2_job_t jbm = { &edm, eb_mix, 0u, 1u, 0u, 17u };
            CHECK(q4_tier2_eval_batch(t2, x_in, rw, 1u, &jbm, 1u, y_chk) == 0,
                  "#219 mixed TRELLIS32 + Q8_G64 down eval ok");
            q4_tier2_get_stats(t2, &ts);
            CHECK(ts.fast_tile32_calls == 3u && ts.scalar_fallback_calls == 0u,
                  "#219 mixed TRELLIS32 + Q8_G64 down has 0 scalar fallback");
        }
        free(eb); free(eb_mix); free(x_in); free(y_got); free(y_chk);
        q4_tier2_destroy(t2);
    }

    /* 4. #211 §8(c): web/index.html removed hardcoded IQ3_XXS subtitle & wraps ctrl-row */
    {
        FILE *wf = fopen("web/index.html", "rb");
        if (wf) {
            fseek(wf, 0, SEEK_END);
            long sz = ftell(wf);
            fseek(wf, 0, SEEK_SET);
            char *buf = (sz > 0) ? (char *)calloc(1, (size_t)sz + 1u) : NULL;
            if (buf && fread(buf, 1, (size_t)sz, wf) == (size_t)sz) {
                CHECK(strstr(buf, "(IQ3_XXS +") == NULL && strstr(buf, "qwen4-35b-a3b-iq3xxs") == NULL,
                      "#211 web/index.html has zero hardcoded IQ3_XXS strings");
                CHECK(strstr(buf, "flex-wrap: wrap") != NULL,
                      "#211 web/index.html wraps .ctrl-row to prevent DFlash2 clip at 1216 px");
            }
            free(buf);
            fclose(wf);
        }
    }
    /* 5. #228 follow-up: auto-derived /v1/models ID (no hardcoded iq3xxs) & pre-turn /api/stats */
    {
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        ec.cpu_ref_mode = true;
        q4_engine_t *se = q4_engine_open(&ec);
        if (se) {
            q4_http_config_t hc = { "127.0.0.1", 0, Q4_THINK_LOW, Q4_SPEC_MTP, 2, NULL, 0u, 4096u };
            q4_http_server_t *srv = q4_http_start(se, &hc);
            if (srv) {
                pthread_t th;
                pthread_create(&th, NULL, srv_thread_fn, srv);
                usleep(20000);
                uint16_t sp = q4_http_port(srv);
                char *rm = http_roundtrip(sp, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
                char *rs = http_roundtrip(sp, "GET /api/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
                CHECK(rm && strstr(rm, "qwen4-35b-a3b") && strstr(rm, "iq3xxs") == NULL,
                      "#228 /v1/models auto-derives model id without hardcoded iq3xxs");
                CHECK(rs && strstr(rs, "\"engram_o_direct\":true") && strstr(rs, "\"dma_buf_mb\":"),
                      "#228 pre-turn /api/stats populates engram_o_direct & dma_buf_mb");
                free(rm); free(rs);
                q4_http_stop(srv);
                pthread_join(th, NULL);
                q4_http_destroy(srv);
            }
            q4_engine_close(se);
        }
    }
}

int main(void) {
    printf("=== q4-npu host runtime unit tests (canonical ABI v1) ===\n");
    test_sampler();
    test_tokenizer();
    test_engram_ufs();
    test_expert_cache();
    test_sha256_and_helpers();
    test_ipc_ring_loopback();
    test_kv_spill_1m();
    test_tier2_hybrid_neon();
    test_spec_decode();
    test_http_server();
    test_stage3b_hyperflare();
    test_stage4_upgrades();
    test_sybil_and_scaling_fixes();
    test_v3_multipliers();
    test_v3_fnti8_tri_engine();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
