# Qwen4-35B-A3B Exact Mathematical Specification (`qwen4exp` / `q4_lite`)

**Status:** Ground-truth frozen specification for `q4-npu` (ARM64 host + Hexagon v81 cDSP bare-metal engine).  
**Primary Baseline Checkpoint:** `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, 3.25 bpw, incl. Dec 7 2026 MTP `blk.40` from `Qwen/Qwen4-35B-A3B@e45bb95`)  
**Engram Table:** `per_layer_token_embd.weight` (`128 × 160,003,584`, BF16, 40,960,917,504 B payload, 0 MB RAM via UFS `O_DIRECT`)  
**Parallel Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` (395,158,784 BF16 params, 81 tensors, SHA256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`)  
**Verified Against:** Strata `qwen4exp` / `q4_lite` engine (`<STRATA_ROOT>/engine\`), local `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` empirical tensor weights, local `Qwen4-35B-A3B-engram-BF16.gguf`, ISTA-DASLab `IQ3_XXS.rco-allocation.txt`, and `RadixArk/Qwen4-35B-A3B-Dflash2/config.json`.

---

## 0. Critical Gotchas Summary (Read Before Coding!)

| # | Subtle Detail | Exact Ground Truth | Common Bug to Avoid |
|---|---|---|---|
| 1 | **GGUF RMSNorm weights** | **ALREADY include Gemma `+1.0` offset** (empirically verified: means ~0.14..4.18). Compute `x * rsqrt(mean(x^2)+eps) * gamma`. | Adding `+1.0` a second time (only raw HF `Qwen4-35B-A3B` safetensors needs `1+w`, and even there **NOT** for `linear_attn.norm.weight`!). |
| 2 | **`DFlash2` RMSNorm weights** | `config.json`: `"use_gemma_norm": false`. Direct `x * rsqrt(mean(x^2)+eps) * gamma`. | Adding `+1.0` to DFlash2 norms. |
| 3 | **GGUF `ssm_a` tensor** | **ALREADY stores `-exp(A_log)`** (all 32 entries strictly negative, e.g. `blk.0`: min `-237.16`, max `-0.0048`). | Applying `-exp()` again on GGUF `ssm_a` (only raw HF `A_log` needs `-exp()`). |
| 4 | **GDN V-head pairing (`qh` of `vh`)** | llama.cpp GGUF reorders V heads to **tiled** order (`_LinearAttentionVReorderBase`): **`qh = vh % 16`** (`vh & 15`). Raw HF safetensors (`Q4-RM11-HVX` from Colab) uses **grouped** order **`qh = vh / 2`** (`vh >> 1`) unless reordered at pack time! | Mixing tiled and grouped order — `.q4rm` header records explicit `Q4_MODEL_FLAG_GDN_PAIR_GROUPED` (`0` = tiled `vh % 16`, `1` = grouped `vh / 2`). **Repacker SHOULD normalize everything to tiled (`vh % 16`) or set the flag!** |
| 5 | **GDN output gate activation** | **`sigmoid(z)`** (`1 / (1 + exp(-z))`), NOT `silu(z)`! (`silu(z)` is Qwen3.6 / `qwen35moe`). | Using `silu(z)` in `ssm_norm`. |
| 6 | **GDN Q/K norm vs output norm** | Q and K use **L2 norm** (`x / sqrt(sum(x^2) + eps)`, NO `/128`, NO gamma). Output uses **RMSNorm** (`o / sqrt(mean(o^2) + eps) * gamma[d]`) AFTER scaling `o = (S^T q) / sqrt(128)`. | Dividing by 128 in Q/K L2 norm, or forgetting `1/sqrt(128)` before `ssm_norm`. |
| 7 | **GGUF `ssm_beta_alpha.weight` split** | Rows `[0, 32)` = **`beta`**, rows `[32, 64)` = **`alpha`**. | Putting `alpha` first! |
| 8 | **Hyper-Connections scaling** | `lo = silu((W_down @ hn) / 4)`, `mixed = (1/4) * sum_c sigmoid(u[c]) * hn[c]`, residual write `R'[c] = R[c] + block_out * 2 * sigmoid(inject[c] / 4)`. | Missing `/4` inside `silu`/`sigmoid`, or missing `2.0 *` on residual inject. |
| 9 | **PLE / Engram dilated conv1d** | Layer `1` (0-based), BEFORE `hc_attn`. Kernel `4`, **dilation = `3`** (`t-9, t-6, t-3, t`), history length **`9`** rows of `8192` floats. Input is **`norm_conv(gated)`** (post-norm!), NOT raw `gated`. | Using dilation=1, history=3, or feeding unnormalized `gated`. |
| 10 | **PLE / Engram gate formula** | **Signed square root**: `s[c] = (key[c] · query[c]) / sqrt(2048)`, `gate[c] = sigmoid(sgn(s[c]) * sqrt(max(|s[c]|, 1e-6)))`. | Plain `sigmoid(s[c])`. |
| 11 | **PLE / Engram `ple_conv1d.weight` dtype** | `BF16` in ISTA-DASLab `GSQ-RCO`, `F16` in Unsloth `UD-Q6_K_XL`. | Hardcoding `F16` — `.q4rm` stores it widened losslessly to `F32`. |
| 12 | **QSA `attn_q.weight` layout** | `[2048, 8192]` = **16 heads interleaved `[q(256) | gate(256)]`** (stride 512 per head), NOT `[16×q | 16×gate]`. | Splitting rows `[0,4096)` / `[4096,8192)`. |
| 13 | **QSA indexer scores** | `sum_{h=0..3} ReLU(q_idx[h] · pooled_k[b])` — **NO `1/sqrt(128)` scale**. Unfinished tail block (`n_kv % 4 != 0`) uses cell-0 dead key + **`+1e9f`**. Pooled keys RoPE'd at block-start position `4*b`. | Scaling indexer dots or dropping unfinished tail tokens. |
| 14 | **Final output norm** | **NONE** (`output_norm.weight` does not exist). Uses `output_hc_{norm,down,up}` (same HC read without `inject`) straight into `output.weight`. | Looking for `output_norm.weight`. |
| 15 | **MTP `nextn.hnorm` reduction** | Flat RMSNorm over all `8192` (`4×2048`) elements (HF/vLLM default; 0.89/0.86/0.85 greedy accept). llama.cpp uses per-stream `4×2048` (`Q4_MTP_FLAG_HNORM_PER_STREAM`). | Not parameterizing the flag for golden check against llama.cpp vs HF. |
| 16 | **DFlash2 target taps** | `target_layer_ids = [19, 23, 27, 31, 35]` are **`block-input` taps** = the `mixed` `[2048]` vector (post `hc_attn` read, pre-attention) of layers **`[20, 24, 28, 32, 36]`** (`layer + 1`)! | Tapping stream-averaged output of layers `19..35` (that was Flash-Next, drops Qwen4 AL dramatically!). |
| 17 | **DFlash2 block attention mask** | **Bidirectional** within the 8-row draft block (all 8 rows see all 8 block keys + committed sliding-window ring rows with `anchor_pos + row - j < 2048`). | Applying strict lower-triangular causal mask inside the 8 draft rows. |
| 18 | **DFlash2 `candidate_selector`** | Re-ranks the **top-16 `unary` logits from target `lm_head`** (rows `1..7`) via rank-256 bilinear transition `pred_cb[prev] * hp[i] · succ_cb[cand]`. Does **NOT** skip `lm_head` completely (optional pruned `draft_vocab` accelerates `lm_head`). | Dropping `lm_head` unary scores. |
| 19 | **DFlash2 `rope_theta` & dynamic conv** | `rope_theta = 10,000,000` (10M), full RoPE `128` dims (`partial_rotary_factor = 1.0`). Conv `groups = 2048/16 = 128`, `dyn_stride = 512` (`256` prepare + `256` finish). | Using Flash-Next's `theta=10000` or `dyn_stride=640`. |
| 20 | **Chat template system turn** | ALWAYS prepends `<|im_start|>system\nReasoning effort is set to <effort>.<|im_end|>\n`. User's `system` prompt is a **second** system turn. `<think>` / `</think>` have **NO trailing newline**. | Merging into one turn or inserting `\n` after `<think>`. |

---

## 1. Model Geometry & GGUF Metadata Constants

Conventions used throughout this document:
- **GGUF tensor shapes** are listed in GGML order `[ne0, ne1, ...]` where `ne0` is contiguous/fastest (input columns of a 2D matrix `W`). In row-major math notation, a matrix `W` with GGUF dims `[K, M]` has `M` rows and `K` columns, computing `y = W @ x` (`y ∈ R^M`, `x ∈ R^K`).
- **Floating-point operators:**
  - `sigmoid(x) = 1.0f / (1.0f + expf(-x))`
  - `silu(x) = x * sigmoid(x) = x / (1.0f + expf(-x))`
  - `softplus(x) = (x > 20.0f) ? x : log1pf(expf(x))`
  - `relu(x) = (x > 0.0f) ? x : 0.0f`
  - `rms_norm(x, gamma, D, eps)`: `y[i] = x[i] * rsqrtf((1/D) * sum_{j=0}^{D-1} x[j]^2 + eps) * gamma[i]`
  - `grouped_rms_norm(x, gamma, HC, D, eps)`: independent `rms_norm` on each contiguous slice `c ∈ [0, HC)` of length `D`, with `gamma` slice `[c*D .. (c+1)*D)`.
  - `l2_norm(x, D, eps)`: `y[i] = x[i] * rsqrtf(sum_{j=0}^{D-1} x[j]^2 + eps)` (no `/D`, no `gamma`).

| GGUF Metadata Key | Exact Value | Symbol |
|---|---|---|
| `general.architecture` | `"qwen4exp"` | — |
| `qwen4exp.block_count` | `41` (`40` trunk + `1` MTP) | `L_tot` (`L = 40`) |
| `qwen4exp.nextn_predict_layers` | `1` (`blk.40`) | `L_mtp` |
| `qwen4exp.context_length` | `1048576` | `C_max` |
| `qwen4exp.embedding_length` | `2048` | `N` |
| `tokenizer.ggml.tokens` length | `248320` | `V` |
| `qwen4exp.attention.layer_norm_rms_epsilon` | `1e-6` (`9.999999974752427e-7f`) | `ε` |
| `qwen4exp.hyper_connection.count` | `4` | `HC` |
| `qwen4exp.hyper_connection.low_rank` | `256` | `LR` |
| *(derived)* `HC * N` | `8192` | `HC_DIM` |
| `qwen4exp.full_attention_interval` | `4` | — |
| `qwen4exp.attention.recurrent_layers` | `[T,T,T,F] × 10 + [F]` (41 bools) | GDN if `l % 4 != 3` |
| `qwen4exp.ssm.state_size` | `128` | `S` |
| `qwen4exp.ssm.group_count` | `16` | `HK` |
| `qwen4exp.ssm.time_step_rank` | `32` (`VPK = HV/HK = 2`) | `HV` |
| `qwen4exp.ssm.inner_size` | `4096` (`HV * S`) | `V_DIM` |
| `qwen4exp.ssm.conv_kernel` | `4` (`3` history taps) | `K_ssm` |
| *(derived)* `2*HK*S + HV*S` | `8192` | `C_ssm` |
| `qwen4exp.attention.head_count` | `16` | `NH` |
| `qwen4exp.attention.head_count_kv` | `2` (GQA 8:1) | `NKV` |
| `qwen4exp.attention.key_length` / `value_length` | `256` | `HD` |
| `qwen4exp.rope.dimension_count` | `64` (`0.25 * HD`) | `N_ROT` |
| `qwen4exp.rope.freq_base` | `10000000.0` (`1e7`) | `θ` |
| `qwen4exp.rope.dimension_sections` | `[11, 11, 10, 0]` | IMRoPE |
| `qwen4exp.attention.indexer.head_count` | `4` | `IH` |
| `qwen4exp.attention.indexer.key_length` | `128` | `ID` |
| `qwen4exp.attention.indexer.top_k` | `2048` | `I_BUDGET` |
| `qwen4exp.attention.compress_ratios` | `[0,0,0,4] × 10 + [4]` (41 ints) | `IR = 4` |
| `qwen4exp.expert_count` | `256` | `E` |
| `qwen4exp.expert_used_count` | `8` | `K_moe` |
| `qwen4exp.expert_feed_forward_length` | `512` | `FF` |
| `qwen4exp.expert_shared_feed_forward_length` | `512` | `FF_SH` |
| `qwen4exp.ple.layers` | `[1]` (0-based layer index!) | — |
| `qwen4exp.ple.ngram_size` | `3` (bigrams + trigrams) | `NG` |
| `qwen4exp.ple.heads_per_ngram` | `8` (`16` total heads) | `NH_ng` |
| `qwen4exp.ple.conv_kernel` | `4` (dilation = `NG = 3`, hist = `9`) | `K_ple` |
| `qwen4exp.embedding_length_per_layer_input` | `128` (`16 * 128 = 2048`) | `D_ple` |
| `qwen4exp.ple.eos_token_id` | `248044` (`<|endoftext|>`) | `EOS_ple` |
| `qwen4exp.ple.image_token_id` | `248056` (`<|image_pad|>`) | `IMG_ple` |

---

## 2. High-Level Trunk Forward Pass (Layers `0..39`)

Given input token IDs `tok[0..T-1]` at absolute positions `pos[0..T-1]` (contiguous `pos0 + t` during text prefill/decode):

1. **Token Embedding & 4-Stream Hyper-Connection Expansion:**
   - Look up row `tok[t]` from `token_embd.weight` (`[2048, 248320]`, BF16 — 4,096 B/row on UFS `O_DIRECT`). Widen BF16 → FP32: `e[t, d]`.
   - Replicate identically across all `HC = 4` residual streams (no scaling):
     ```
     R[t, c, d] = e[t, d]   for c = 0..3, d = 0..2047    (flat shape [T, 8192])
     ```
2. **For each trunk layer `l = 0..39`:**
   - **If `l == 1` (PLE / Engram layer):** `R <- PLE_Block(R, tok, ple_ctx, ple_hist)` (Section 4).
   - **Attention Hyper-Connection Read:** `(x_attn, inj_attn) = HC_Read(R, hc_attn_*)` (Section 3).
   - **DFlash2 Block-Input Tap (if enabled):** if `l ∈ {20, 24, 28, 32, 36}` (i.e. `target_layer_id + 1` for `[19, 23, 27, 31, 35]`), copy `x_attn[t, 0..2047]` into tap slot `idx ∈ {0..4}` (Section 9.2)!
   - **Sequence Mixer:**
     - If `l % 4 != 3` (30 layers): `y_attn = GDN_Layer(l, x_attn)` (Section 5).
     - If `l % 4 == 3` (10 layers): `y_attn = QSA_Layer(l, x_attn, pos)` (Section 6).
   - **Attention Hyper-Connection Write:** `R <- HC_Write(R, y_attn, inj_attn)` (Section 3).
   - **FFN Hyper-Connection Read:** `(x_ffn, inj_ffn) = HC_Read(R, hc_ffn_*)` (Section 3).
   - **MoE Block (256 routed top-8 + 1 gated shared expert):** `y_ffn = MoE_Layer(l, x_ffn)` (Section 7).
   - **FFN Hyper-Connection Write:** `R <- HC_Write(R, y_ffn, inj_ffn)` (Section 3).
3. **Save `R_trunk = R` (`[T, 8192]`)** if MTP (`blk.40`) is active!
4. **Final Output Hyper-Connection Read (no inject):**
   - `x_final = HC_Read_NoInject(R, output_hc_norm, output_hc_down, output_hc_up)` → `[T, 2048]`.
5. **LM Head Projection (only for positions needing logits):**
   - `logits[t, v] = (output.weight @ x_final[t])[v]` for `v = 0..248319` (`output.weight` is untied, `[2048, 248320]`).

---

## 3. 4-Stream Hyper-Connections (`hc_*`, `Qwen4MoeTextGatedResidual`)

In GGUF, `hc_{attn,ffn}_down_inject.weight` has shape `[8192, 260]` and splits along the output dimension (`ne1`) with zero re-quantization:
- `W_down`: rows `[0, 256)` → `[8192, 256]` (`LR × HC_DIM`)
- `W_inject`: rows `[256, 260)` → `[8192, 4]` (`HC × HC_DIM`)
- `W_up`: `hc_{attn,ffn}_up.weight` → `[256, 8192]` (`HC_DIM × LR`)
- `w_norm`: `hc_{attn,ffn}_norm.weight` → `[8192]` (F32, **already `1 + w` in GGUF**)

### 3.1 `HC_Read(R, w_norm, W_down, W_up, W_inject)` (per token)

1. **Per-stream grouped RMSNorm** (`HC = 4` independent groups of `N = 2048`):
   ```
   for c in 0..3:
     rs[c] = rsqrtf( (1 / 2048) * sum_{d=0}^{2047} R[c, d]^2 + 1e-6 )
     hn[c, d] = R[c, d] * rs[c] * w_norm[c, d]
   ```
   *(Algebraic optimization on DSP: `rs[c]` factors out of linear matmuls per stream slice — compute `xs = R * w_norm`, accumulate partial dots per stream, then multiply by `rs[c]` as Strata's `hc.cuh` does!)*
2. **Low-rank down projection + scaled SiLU:**
   ```
   t_lo[r] = sum_{i=0}^{8191} W_down[r, i] * hn_flat[i]     for r = 0..255
   lo[r]   = silu( t_lo[r] * 0.25f )                        (1 / HC = 0.25)
   ```
3. **Low-rank up projection + sigmoid gating + stream average:**
   ```
   u[c, d]  = sum_{r=0}^{255} W_up[c*2048 + d, r] * lo[r]   for c = 0..3, d = 0..2047
   mixed[d] = 0.25f * sum_{c=0}^{3} ( sigmoid(u[c, d]) * hn[c, d] )
   ```
4. **Residual injection logits** *(omitted for `output_hc` and `nextn.hc_head`)*:
   ```
   inject[c] = sum_{i=0}^{8191} W_inject[c, i] * hn_flat[i] for c = 0..3
   ```

### 3.2 `HC_Write(R, block_out, inject)` (per token)

```
for c in 0..3:
  g_inj[c] = 2.0f * sigmoid( inject[c] * 0.25f )             (1 / HC = 0.25)
  for d in 0..2047:
    R'[c, d] = R[c, d] + block_out[d] * g_inj[c]
```

*Note on fusion:* `HC_Write` of sub-layer `k` can be fused directly into the input read of sub-layer `k+1`'s `HC_Read` (updating `R` in place once).

---

## 4. Layer-1 PLE / 20.48B Engram Module (`blk.1.ple_*`)

Runs **once per token** at the start of **layer `1`** (`0`-based), **before** `blk.1.hc_attn`.

### 4.1 Exact 64-Bit N-Gram Hash Constants (verbatim from GGUF KV metadata)

- `NG = 3` (`g = 2` bigrams → heads `0..7`, `g = 3` trigrams → heads `8..15`), `NH_ng = 8`, total `16` heads.
- `EOS_ple = 248044` (`<|endoftext|>`). Initial context at sequence start (`pos == 0`): `ple_ctx[0] = 248044`, `ple_ctx[1] = 248044`.
- `IMG_ple = 248056` (`<|image_pad|>`, placeholder when hashing embeddings-only multimodal tokens).
- **Multipliers (`uint64_t[3]` — exact 45-bit odd integers, NEVER convert through FP32!):**
  ```c
  mult[3] = { 23703573157769ULL, 20109073645365ULL, 8052911324071ULL };
  ```
- **Head vocab sizes (`uint64_t[16]`, 16 consecutive primes ≥ 10,000,000):**
  ```c
  vocab[16] = {
      10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
      10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
      10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
      10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
  };
  ```
- **Head offsets (`uint64_t[16]`, prefix sum of `vocab`, total = `160,003,584` rows):**
  ```c
  offset[16] = {
              0ULL,  10000019ULL,  20000098ULL,  30000201ULL,
       40000322ULL,  50000461ULL,  60000602ULL,  70000771ULL,
       80000960ULL,  90001183ULL, 100001412ULL, 110001659ULL,
      120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
  };
  ```
  Verify: `150002747 + 10000339 = 160003086`? **Wait — let's verify exact sum in `engram-BF16.gguf`!** `150002747 + 10000339 = 160,003,086`, while GGUF `per_layer_token_embd.weight` has `160,003,584` rows (**498 trailing zero/pad rows** rounded up to a multiple of 512: `312,507 × 512 = 160,003,584`!). Every valid hashed `row_id` satisfies `0 <= row_id < 160,003,086 < 160,003,584`!

### 4.2 Row Index Computation & Table Gather

Form `hist[0 .. T+1] = [ple_ctx[0], ple_ctx[1], tok[0], ..., tok[T-1]]`. For token `i ∈ [0, T)`, let `p = i + 2`:

```c
uint64_t sh[3];
for (int s = 0; s < 3; ++s) {
    bool ok = true;
    for (int q = p - s; q < p; ++q) {       // EOS strictly before p cuts older context
        if (hist[q] == 248044) { ok = false; break; }
    }
    sh[s] = (uint64_t)(ok ? hist[p - s] : 248044);
}
uint64_t mix2 = (sh[0] * mult[0]) ^ (sh[1] * mult[1]);
uint64_t mix3 = mix2 ^ (sh[2] * mult[2]);
for (int hh = 0; hh < 8; ++hh) {
    row_id[i][0 + hh] = (uint32_t)(mix2 % vocab[0 + hh] + offset[0 + hh]);  // bigram
    row_id[i][8 + hh] = (uint32_t)(mix3 % vocab[8 + hh] + offset[8 + hh]);  // trigram
}
```
- Note: When `hist[p] == 248044` (`s = 0`), the inner loop `q < p` is empty, so `sh[0] = 248044`. Only `248044` (`<|endoftext|>`) cuts context; `248046` (`<|im_end|>`) does **NOT**.
- Note: Products `sh[s] * mult[s]` are `<= 248319 * 2.37e13 ≈ 5.89e18 < 2^63 - 1`, so unsigned/signed 64-bit multiplication never overflows!
- Gather 16 rows of 128 BF16 elements (256 B each = 4,096 B total per token) via `O_DIRECT` `pread` and **concatenate** in head order `h = 0..15` into `emb[i] ∈ R^{2048}`:
  ```
  emb[i, h*128 + j] = bf16_to_fp32( table[ row_id[i][h], j ] )
  ```
- After committing `n_keep` tokens: `ple_ctx` updates to the last 2 committed tokens `[hist[n_keep], hist[n_keep + 1]]` (so during speculative verify, hold `ple_ctx` untouched until accept count `n_keep` is decided!).

### 4.3 PLE Projection, Signed-Sqrt Gate, Dilated Causal Conv1d, & 3-Way Residual

Tensors in `blk.1`:
- `ple_key.weight`: `[2048, 8192]` (BF16 in IQ3_XXS)
- `ple_value.weight`: `[2048, 2048]` (BF16 in IQ3_XXS)
- `ple_norm_key.weight`: `[8192]` (F32, direct gamma)
- `ple_norm_query.weight`: `[8192]` (F32, direct gamma)
- `ple_norm_conv.weight`: `[8192]` (F32, direct gamma)
- `ple_conv1d.weight`: `[4, 8192]` (`ne0 = 4` fastest: `kW[c * 4 + k]`, tap `k = 0` oldest, `k = 3` current; stored as F32 in `.q4rm`)

Persistent per-sequence state:
- `ple_hist`: `[8192, 9]` FP32 (288 KiB; initialized to `0.0f` at sequence start). Row `0` is oldest (`t - 9`), row `8` is most recent committed (`t - 1`).

For each token `t ∈ [0, T)` (with input 4-stream residual `H = R[t] ∈ R^{4×2048}`):
1. **Key & Value projections:**
   ```
   k_raw = W_ple_key   @ emb[t]          // [8192]
   val   = W_ple_value @ emb[t]          // [2048]
   ```
2. **Per-stream grouped RMSNorm** (`4 × 2048`, `ε = 1e-6`):
   ```
   key   = grouped_rms_norm(k_raw, ple_norm_key,   4, 2048, 1e-6)
   query = grouped_rms_norm(H,     ple_norm_query, 4, 2048, 1e-6)
   ```
3. **Per-stream signed-square-root sigmoid gate:**
   ```
   for c in 0..3:
     s[c]    = ( sum_{d=0}^{2047} key[c, d] * query[c, d] ) / sqrtf(2048.0f)
     mag[c]  = sqrtf( fmaxf( fabsf(s[c]), 1e-6f ) )
     sgn[c]  = (s[c] > 0.0f) ? 1.0f : ((s[c] < 0.0f) ? -1.0f : 0.0f)
     gate[c] = sigmoid( sgn[c] * mag[c] )
   ```
4. **Broadcast gated value & conv pre-norm:**
   ```
   gated[c, d] = val[d] * gate[c]                                    // [8192]
   normd[t]    = grouped_rms_norm(gated, ple_norm_conv, 4, 2048, 1e-6) // [8192]
   ```
5. **Depthwise causal dilated Conv1d (`kernel = 4`, `dilation = 3`, taps `t-9, t-6, t-3, t`) + SiLU:**
   ```
   for ch in 0..8191:
     acc = 0.0f
     for k in 0..3:
       p = t - 9 + 3 * k                // k=0: t-9, k=1: t-6, k=2: t-3, k=3: t
       x_tap = (p >= 0) ? normd[p, ch] : ple_hist[ch, 9 + p]
       acc += kW[ch * 4 + k] * x_tap
     conv_out[ch] = silu(acc)
   ```
6. **Three-way residual update:**
   ```
   R[t, ch] = H[ch] + gated[ch] + conv_out[ch]   for ch = 0..8191
   ```
7. **State commit** (after `n_keep` accepted tokens; do NOT mutate during speculative verify before accept count is known!):
   ```
   for ch in 0..8191, r in 0..8:
     p = n_keep - 9 + r
     ple_hist_new[ch, r] = (p >= 0) ? normd[p, ch] : ple_hist[ch, n_keep + r]
   ```

---

## 5. Gated DeltaNet Linear Attention (30 Layers: `l % 4 != 3`)

Present in layers `0,1,2, 4,5,6, 8,9,10, 12,13,14, 16,17,18, 20,21,22, 24,25,26, 28,29,30, 32,33,34, 36,37,38`.

### 5.1 Tensors & GGUF Merged Splits

- `attn_qkv_gate.weight` `[2048, 12288]` splits along output rows (`ne1`):
  - `attn_qkv.weight`: rows `[0, 8192)` → `q[0..2047]` (`16×128`), `k[2048..4095]` (`16×128`), `v[4096..8191]` (`32×128`)
  - `attn_gate.weight`: rows `[8192, 12288)` → `z[0..4095]` (`32×128`)
- `ssm_beta_alpha.weight` `[2048, 64]` splits along output rows (`ne1`):
  - `ssm_beta.weight`: rows `[0, 32)` (**FIRST!**)
  - `ssm_alpha.weight`: rows `[32, 64)` (**SECOND!**)
- `ssm_a`: `[32]` (F32, **already `-exp(A_log) < 0` in GGUF!**)
- `ssm_dt.bias`: `[32]` (F32)
- `ssm_conv1d.weight`: `[4, 8192]` (F32, `ne0 = 4` fastest: `w[c * 4 + k]`, `k = 0` oldest, `k = 3` current)
- `ssm_norm.weight`: `[128]` (F32, shared across all 32 value heads, direct gamma — never `+1`)
- `ssm_out.weight`: `[4096, 2048]`

### 5.2 Persistent State (Per GDN Layer)

- Recurrent matrix state `S_mat`: **`32` heads × `128 × 128` FP32** = `2,097,152 B` (**2.00 MiB/layer**, **60.0 MiB** across 30 layers!).
  - *Note:* Always store `S_mat` in **FP32** (never FP16!) in DDR/RPCMEM to prevent long-context decay drift; inside HMX chunked prefill, cast chunk operands cleanly while keeping inter-chunk `S_mat` accumulation in FP32.
- Causal conv1d history `conv_hist`: **`8192 × 3` FP32** = `98,304 B` (`96 KiB/layer`, `2.81 MiB` across 30 layers). Initialized to `0.0f`.

### 5.3 Head Pairing Rule (`qh` for Value Head `vh ∈ [0, 31]`)

- **GGUF / Tiled order (`Q4_MODEL_FLAG_GDN_PAIR_GROUPED == 0`, default):**
  ```c
  int qh = vh % 16;   // vh & 15   (V heads 0..15 pair with Q/K 0..15; 16..31 pair with Q/K 0..15)
  ```
- **Raw HF safetensors / Grouped order (`Q4_MODEL_FLAG_GDN_PAIR_GROUPED == 1`):**
  ```c
  int qh = vh / 2;    // vh >> 1   (V heads 2k, 2k+1 pair with Q/K k)
  ```
  *Recommendation:* Offline `.q4rm` packers exporting from HF (`hw-quant`) should reorder V heads to tiled order using llama.cpp's permutation `reshape(16, 2, hd).transpose(1, 0, 2)` on `v`, `z`, `beta`, `alpha`, `ssm_a`, `ssm_dt`, `conv1d[4096:]`, and `ssm_out` columns so the DSP has a single fast path (`vh & 15`) — while still honoring `Q4_MODEL_FLAG_GDN_PAIR_GROUPED` if set.

### 5.4 Exact Equations (Batch `t = 0..T-1`, input `x[t] ∈ R^{2048}`)

1. **Input Projections:**
   ```
   qkv[t] = W_qkv   @ x[t]     // [8192]
   z[t]   = W_gate  @ x[t]     // [4096]
   b[t]   = W_beta  @ x[t]     // [32]
   a[t]   = W_alpha @ x[t]     // [32]
   ```
2. **Decay Gate & Step Size (`vh = 0..31`):**
   ```
   gate[t, vh] = ssm_a[vh] * softplus( a[t, vh] + ssm_dt[vh] )   // <= 0
   g[t, vh]    = expf( gate[t, vh] )                              // in (0, 1]
   beta[t, vh] = sigmoid( b[t, vh] )                              // in (0, 1)
   ```
   where `softplus(v) = (v > 20.0f) ? v : log1pf(expf(v))`.
3. **Depthwise Causal Conv1d (`kernel = 4`, `dilation = 1`) + SiLU:**
   ```
   for c in 0..8191:
     sum = 0.0f
     for k in 0..3:
       j = t - 3 + k
       xk = (j >= 0) ? qkv[j, c] : conv_hist[c, j + 3]
       sum += conv_w[c * 4 + k] * xk
     h[t, c] = silu(sum)
   ```
4. **Per-Head L2 Normalization on `q` and `k` ONLY (`v` is NOT normalized!):**
   ```
   for qh in 0..15:
     q[t, qh, :] = l2_norm( h[t,        qh*128 : (qh+1)*128], 128, 1e-6 )
     k[t, qh, :] = l2_norm( h[t, 2048 + qh*128 : 2048 + (qh+1)*128], 128, 1e-6 )
   for vh in 0..31:
     v[t, vh, :] = h[t, 4096 + vh*128 : 4096 + (vh+1)*128]
   ```
5. **Delta-Rule Recurrence** (per value head `vh = 0..31`, `qh = pair(vh)`, `S_mat[vh] ∈ R^{128×128}` indexed `[row_k, col_v]`):
   ```
   kv[col]    = sum_{r=0}^{127} S_mat[vh][r, col] * k[t, qh, r]          // S^T k
   delta[col] = ( v[t, vh, col] - g[t, vh] * kv[col] ) * beta[t, vh]
   S_mat[vh][r, col] = g[t, vh] * S_mat[vh][r, col] + k[t, qh, r] * delta[col]
   o[t, vh, col]     = ( sum_{r=0}^{127} S_mat[vh][r, col] * q[t, qh, r] ) * (1.0f / sqrtf(128.0f))
   ```
   *Note:* `o` uses the **updated** `S_mat[vh]`! `1 / sqrt(128) = 0.08838834764831845f`.
6. **Chunk-Parallel WY Formulation (for HMX Prefill, chunk size `BT = 32` or `64`):**
   Exact algebraically equivalent block form over a chunk `t ∈ [0, BT)` for head `vh`:
   - Cumulative log-decay: `G[t] = sum_{i=0}^{t} gate[i, vh]`.
   - Strict lower-triangular matrix `A ∈ R^{BT×BT}`:
     `A[i, j] = beta[i] * exp(G[i] - G[j]) * (k[i] · k[j])` for `i > j`, else `0`.
   - Forward substitution: `T_wy = (I + A)^{-1}` (`BT × BT` unit lower triangular).
   - `W_wy = T_wy @ (diag(beta * exp(G)) @ K)` (`[BT, 128]`), `U_wy = T_wy @ (diag(beta) @ V)` (`[BT, 128]`).
   - Pseudo-value correction: `V_new = U_wy - W_wy @ S_prev` (**HMX GEMM!**).
   - Inter-chunk + intra-chunk output:
     `O = ( (diag(exp(G)) @ Q) @ S_prev + ((Q @ K^T) ⊙ M_causal_decay) @ V_new ) * rsqrt(128)` (**HMX GEMMs!**), where `M_causal_decay[i, j] = exp(G[i] - G[j])` for `i >= j`, else `0`.
   - State update: `S_next = exp(G[BT-1]) * S_prev + (diag(exp(G[BT-1] - G)) @ K)^T @ V_new` (**HMX GEMM!**).
7. **Gated Per-Head RMSNorm (`sigmoid` gate!):**
   ```
   for vh in 0..31:
     inv_rms = rsqrtf( (1 / 128) * sum_{d=0}^{127} o[t, vh, d]^2 + 1e-6 )
     y_norm[t, vh, d] = o[t, vh, d] * inv_rms * ssm_norm[d] * sigmoid( z[t, vh, d] )
   ```
8. **Output Projection:**
   ```
   y_attn[t] = W_ssm_out @ y_norm_flat[t]    // [2048]
   ```
9. **Conv History Update (on commit of `n_keep` tokens):**
   ```
   for c in 0..8191, j in 0..2:
     idx = n_keep + j
     conv_hist_new[c, j] = (idx < 3) ? conv_hist[c, idx] : qkv[idx - 3, c]
   ```

### 5.5 Speculative Verification & Bit-Exact State Rollback

During speculative verify of `K` tokens (`K ∈ [2, 8]` for MTP/DFlash2):
- **Non-mutating verify option (recommended — ZERO 60 MB rollback copy!):**
  - Load `S_mat[vh]` into VTCM (32 × 64 KiB = **2.0 MiB**, fits completely inside 8 MB VTCM for one layer — or stream 4 heads = 256 KiB at a time!).
  - Run all `K` steps inside VTCM producing `o[0..K-1]` **without writing `S_mat` or `conv_hist` back to DDR**.
  - Save only the tiny per-token inputs `(qkv[0..K-1], h[0..K-1], gate[0..K-1], beta[0..K-1])` per layer: `30 * 8 * (8192*2 + 64) * 4 ≈ 15.0 MiB` (or even **smaller**: save only `qkv[0..K-1]`, or save post-verify `S_mat` snapshot).
  - Wait — even simpler when `S_mat` is updated in-place: **replay only `n_keep` steps** (`1..K`) on commit, saving **60 MB DDR checkpoint writes**! Compare: replaying `n_keep ≤ 8` steps of `(k, v, gate, beta)` per GDN layer requires only `15 MiB` scratch (or `~7.5 MiB` keeping `h` in FP32 and recomputing conv for `conv_hist`) and is **bit-exact** to single-token decode! Both non-mutating replay (`Q4_STEP_FLAG_VERIFY_NOMUT` + `Q4_OP_COMMIT_STATE`) and checkpoint/restore (`Q4_OP_STATE_SAVE` / `Q4_OP_STATE_RESTORE`) are exposed in `q4_ipc.h`.

---

## 6. Qwen Sparse Attention — QSA (10 Layers: `l % 4 == 3`)

Present in layers `3, 7, 11, 15, 19, 23, 27, 31, 35, 39` (and `blk.40` MTP).

### 6.1 Tensors

- `attn_q.weight`: `[2048, 8192]` (`NH=16` heads, **each head has 512 rows: `[query(256) | gate(256)]`**!)
- `attn_k.weight`: `[2048, 512]` (`NKV=2` heads × `256`)
- `attn_v.weight`: `[2048, 512]` (`NKV=2` heads × `256`)
- `attn_output.weight`: `[4096, 2048]`
- `attn_q_norm.weight`: `[256]` (F32, shared across 16 Q heads, direct gamma)
- `attn_k_norm.weight`: `[256]` (F32, shared across 2 KV heads, direct gamma)
- `indexer.q_proj.weight`: `[2048, 512]` (`IH=4` heads × `128`, BF16)
- `indexer.k_proj.weight`: `[2048, 128]` (`1` key head × `128`, BF16)
- `indexer.q_norm.weight`: `[128]` (F32, shared across 4 indexer Q heads, direct gamma)
- `indexer.k_norm.weight`: `[128]` (F32, direct gamma)

*(Note: In raw HF safetensors, `indexer.index_qk_proj.weight` is fused `[2048, 640]` = `q_proj[0..511]` + `k_proj[512..639]`; GGUF already splits it.)*

### 6.2 Partial Interleaved M-RoPE (`N_ROT = 64`, `θ = 10,000,000`)

NeoX half-split layout over the first `64` channels (`half = 32` pairs, `pair ∈ [0, 31]`). Channels `[64 .. head_dim-1]` are **unchanged** (`head_dim = 256` for Q/K, `128` for indexer Q/K):

```c
// Precompute in float64 to avoid precision loss at long contexts (32K..1M)!
double inv_freq[32];
for (int p = 0; p < 32; ++p)
    inv_freq[p] = pow(10000000.0, -2.0 * (double)p / 64.0);

// Interleaved M-RoPE sections [11, 11, 10, 0]:
// For multimodal position triple (pos_t, pos_h, pos_w), sector = p % 3 (0->t, 1->h, 2->w).
// For pure text tokens, pos_t == pos_h == pos_w == pos!
double angle = (double)pos_sector * inv_freq[p];
float c = cosf((float)angle), s = sinf((float)angle);
float a = x[p], b = x[p + 32];
y[p]      = a * c - b * s;
y[p + 32] = a * s + b * c;
// for d >= 64: y[d] = x[d]
```

### 6.3 Projections, QK-Norm, RoPE, & KV Cache (INT8 / FP16)

For token `t` at position `pos`:
1. `q_full = W_q @ x[t]` (`[16, 512]`), `k_raw = W_k @ x[t]` (`[2, 256]`), `v = W_v @ x[t]` (`[2, 256]`).
2. `q[h] = RoPE_64( rms_norm(q_full[h, 0:256], attn_q_norm, 256, 1e-6), pos )` for `h = 0..15`.
3. `k[kh] = RoPE_64( rms_norm(k_raw[kh, 0:256], attn_k_norm, 256, 1e-6), pos )` for `kh = 0..1`.
4. **KV Cache Append at slot `pos`:**
   - **Default `INT8` (group-64, FP16 scale):** Strata measured KL = `0.0070` vs FP16, 100% needle recall up to 1M ctx.
     - Per head (`256` dims = `4` groups of `64`):
       ```c
       amax   = max_{i=0..63} |x[g*64 + i]|;
       s_fp16 = f32_to_f16_rn(amax / 127.0f);
       sf     = f16_to_f32(s_fp16);              // quantize against STORED FP16 scale!
       inv    = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
       q[i]   = clamp(lrintf(x[g*64 + i] * inv), -127, 127);
       ```
     - Bytes per token per QSA layer: `2 * 2 * (256 * 1 + 4 * 2) = 1,056 B` (`10,560 B/tok` across all 10 QSA layers = **330 MiB @ 32K ctx**, **82.5 MiB @ 8K ctx**!).
   - **Optional `FP16`:** `2,048 B/tok/layer` (`20,480 B/tok` total, **640 MiB @ 32K ctx**).

### 6.4 QSA Block Indexer (`R = 4`, `budget = 2048`)

Per-layer indexer state:
- `ix_tail`: `[3, 128]` FP32 — raw indexer keys of the current unfinished 4-cell block (`slot = pos % 4 ∈ {0,1,2}`), rounded through IEEE FP16 (`f16_to_f32(f32_to_f16_rn(raw))`).
- `ix_dead`: `[128]` FP32 — spare pooled key derived at `pos == 0` (cell 0 repeated 4× → RMSNorm → RoPE at pos `0`).
- `ix_pooled`: `[max_ctx / 4 + 1, 128]` FP32 (at 32K ctx: `8193 × 512 B = 4.0 MiB/layer`, 40 MiB total — can optionally store FP16 for 20 MiB!).

**Indexer Append** (for each incoming cell at position `pos`):
1. `ki_raw = W_idx_k @ x[t]` (`[128]`), `incoming[d] = f16_to_f32(f32_to_f16_rn(ki_raw[d]))`.
2. If `pos % 4 < 3`: `ix_tail[pos % 4, d] = incoming[d]`.
3. If `pos == 0`:
   - `mean = incoming` (`0.25 * (incoming + incoming + incoming + incoming)`).
   - `y = RoPE_64( rms_norm(mean, indexer.k_norm, 128, 1e-6), pos = 0 )`.
   - `ix_pooled[0] = ix_dead = y`.
4. If `pos % 4 == 3` (completed block `b = pos / 4`):
   - `mean[d] = 0.25f * (((ix_tail[0, d] + ix_tail[1, d]) + ix_tail[2, d]) + incoming[d])`.
   - `ix_pooled[b] = RoPE_64( rms_norm(mean, indexer.k_norm, 128, 1e-6), pos = 4 * b )`.
   - `ix_pooled[b + 1] = ix_dead`.

**Indexer Query & Block Selection** (for query at position `pos`, `n_kv = pos + 1`, `n_bid = n_kv / 4`):
- Selection width: `width = min(n_kv, 2048 + (n_kv % 4))` (HF exact; note llama.cpp graph uses `min(n_kv, 2051)` — identical when `n_kv <= 2048` and differs by at most 3 cells at the threshold).
- **Fast path when `n_kv <= width` (all contexts ≤ 2,048 tokens!):** Select ALL cells `0 .. n_kv - 1` (skip scoring & top-k completely!).
- **Sparse path when `n_kv > width`:**
  1. `qi_raw = W_idx_q @ x[t]` (`[4, 128]`).
  2. `qi[h] = RoPE_64( rms_norm(qi_raw[h], indexer.q_norm, 128, 1e-6), pos )` for `h = 0..3`.
  3. For each block `b ∈ [0, n_bid]`:
     - `kb = (b == n_bid) ? ix_dead : ix_pooled[b]`.
     - `score[b] = sum_{h=0}^{3} relu( dot(qi[h], kb) )` (**no `1/sqrt(128)` factor!**).
     - If `b == n_bid && (n_kv % 4 != 0)`: `score[b] += 1e9f` (forces the unfinished tail block to always be selected).
  4. Select the top `width` cells by descending `score[b]` (weight `4` for `b < n_bid`, weight `n_kv % 4` for `b == n_bid`), ties broken by **lowest block/cell index**. Emit selected cell indices `sel_ids[0 .. width-1]` in ascending order.
  *(Speculative rollback: snapshot `ix_tail` (`3 × 128 × 4 = 1.5 KiB/layer`) before verify window; on commit of `n_keep`, restore `ix_tail` and replay append for `0 .. n_keep-1`. Rejected KV slots past `pos0 + n_keep` are simply overwritten later!)*

### 6.5 Grouped-Query Attention, Sigmoid Output Gate, & Output Projection

- Scale factor: **`scale = 1.0f / sqrtf(256.0f) = 0.0625f`**.
- GQA mapping: query head `h ∈ [0, 15]` attends to KV head **`kh = h / 8`** (`h >> 3`, i.e. heads `0..7 → kh=0`, heads `8..15 → kh=1`).
- Standard causal online softmax over selected cells `j ∈ sel_ids[0 .. width-1]` (all satisfy `j <= pos`):
  ```
  logits[m] = dot(q[h], K[kh, sel_ids[m]]) * 0.0625f
  p         = softmax(logits[0 .. width-1])
  attn[h]   = sum_{m=0}^{width-1} p[m] * V[kh, sel_ids[m]]       // [256]
  ```
- **Per-head sigmoid output gate** (using second half of each head's `q_full` row!):
  ```
  gated_attn[h, d] = attn[h, d] * sigmoid( q_full[h, 256 + d] )  // h=0..15, d=0..255
  ```
- **Output projection:**
  ```
  y_attn = W_o @ gated_attn_flat                                  // [2048]
  ```

---

## 7. Mixture-of-Experts Block (Every Layer `0..39` and `blk.40`)

Input: `x ∈ R^{2048}` (from `hc_ffn` read).

### 7.1 Router (Softmax Top-8, Renormalized)

- `r_logits[e] = (ffn_gate_inp.weight @ x)[e]` for `e = 0..255` (`[2048, 256]`, F32).
- `p = softmax(r_logits)` over all 256 experts (replace NaN with `-FLT_MAX`).
- Select top `K_moe = 8` expert IDs `ids[0..7]` by descending `p[e]`, **lowest expert ID wins ties**.
- Renormalize weights (floor prevents div-by-zero):
  ```
  w_sum = fmaxf( sum_{r=0}^{7} p[ids[r]], 6.103515625e-5f )      // 2^-14
  w[r]  = p[ids[r]] / w_sum                                      // NO extra scaling factor!
  ```
  *(Note: mathematically identical to taking top-8 of raw `r_logits` then 8-way softmax since `exp` is monotonic and `1/Z` cancels.)*

### 7.2 Routed Experts (`e = ids[r]`, `r = 0..7`)

Per expert matrices (`FF = 512`, `N = 2048`):
- `W_gate_e`: `[2048, 512]`
- `W_up_e`: `[2048, 512]`
- `W_down_e`: `[512, 2048]`
```
g_e   = W_gate_e @ x                    // [512]
u_e   = W_up_e   @ x                    // [512]
act_e = silu(g_e) * u_e                 // [512] (SwiGLU, kept in VTCM!)
y_e   = W_down_e @ act_e                // [2048]
```

### 7.3 Gated Shared Expert

- `W_gate_sh`: `[2048, 512]`, `W_up_sh`: `[2048, 512]`, `W_down_sh`: `[512, 2048]`, `w_sg`: `[2048]` (F32).
```
sg   = sigmoid( dot(w_sg, x) )          // scalar in (0, 1)
y_sh = sg * ( W_down_sh @ ( silu(W_gate_sh @ x) * (W_up_sh @ x) ) )
```

### 7.4 Combine

```
y_ffn[d] = y_sh[d] + sum_{r=0}^{7} w[r] * y_{ids[r]}[d]    for d = 0..2047
```

---

## 8. Multi-Token Prediction — Dec 7 2026 MTP Block (`blk.40`)

Shipped inside `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` as the 30-tensor `blk.40.*` block (`Qwen/Qwen4-35B-A3B` commit `e45bb95`, Dec 7 2026, quantized to `Q4_K` with `BF16` indexer projections and `F32` norms/routers; total **464.24 MiB** = 32.24 MiB dense + 432.00 MiB routed experts).

### 8.1 Column Split of `blk.40.nextn.eh_proj.weight`

GGUF `blk.40.nextn.eh_proj.weight` has shape `[4096, 2048]` (2,048 rows × 4,096 input columns; `Q4_K` has `16` superblocks of 256 per row). Because `2048 % 256 == 0`, each row splits cleanly **with zero re-quantization**:
- `fc_embedding`: columns `[0, 2048)` (`8` superblocks/row) → `[2048, 2048]`
- `fc_hidden`: columns `[2048, 4096)` (`8` superblocks/row) → `[2048, 2048]`

### 8.2 Exact Forward Pass (Cell `i` → Predicts Token at Position `i + 2`)

Inputs for cell `i` (RoPE position **`i`**):
- `tok_next = token_id[i + 1]` (the newly sampled or prompt token at `i + 1`)
- `R_in[i] ∈ R^{4×2048}`: trunk's post-layer-39 4-stream residual `R_trunk[i]` (on draft step 1), OR MTP's own post-MoE 4-stream residual `R_mtp[i-1]` (when chaining draft steps 2, 3, ...!).

Steps:
1. **Embedding branch:**
   ```
   e_norm = rms_norm( embed(tok_next), blk.40.nextn.enorm.weight, 2048, 1e-6 )
   e2     = fc_embedding @ e_norm                                  // [2048]
   ```
2. **Hidden branch:**
   - **Default (`Q4_MTP_FLAG_HNORM_PER_STREAM == 0`, HF/vLLM/Strata):** ONE flat RMSNorm over all `8192` elements:
     ```
     h_norm = rms_norm( R_in_flat, blk.40.nextn.hnorm.weight, 8192, 1e-6 )
     ```
   - **Optional (`Q4_MTP_FLAG_HNORM_PER_STREAM == 1`, llama.cpp graph):** Grouped `4 × 2048`:
     ```
     h_norm = grouped_rms_norm( R_in, blk.40.nextn.hnorm.weight, 4, 2048, 1e-6 )
     ```
   - Project **each** of the 4 streams independently with the **same** `fc_hidden` (`[2048, 2048]`), then broadcast-add `e2`:
     ```
     for c in 0..3:
       R_m[c] = (fc_hidden @ h_norm[c]) + e2                       // [2048]
     ```
3. **Transformer Layer (identical to a trunk QSA layer, with `blk.40`'s own KV cache & indexer state):**
   - `(x_a, inj_a) = HC_Read(R_m, blk.40.hc_attn_*)`
   - `y_a = QSA_Layer(40, x_a, pos = i)` *(Note: dense attention over `blk.40`'s KV is exact for `n_kv <= 2048`; sparse indexer runs for `n_kv > 2048` using `blk.40.indexer.*`!)*
   - `R_m <- HC_Write(R_m, y_a, inj_a)`
   - `(x_f, inj_f) = HC_Read(R_m, blk.40.hc_ffn_*)`
   - `y_f = MoE_Layer(40, x_f)` (256 Q4_K experts, top-8 + 1 gated shared expert)
   - `R_m <- HC_Write(R_m, y_f, inj_f)`
   - Save `R_m` to feed the next chained draft step (`step + 1`).
4. **Final MTP Mixer & Shared Target LM Head:**
   - `x_head = HC_Read_NoInject(R_m, blk.40.nextn.hc_head_norm, blk.40.nextn.hc_head_down, blk.40.nextn.hc_head_up)`
   - `logits_draft = output.weight @ x_head` *(shared target `lm_head`, or optional pruned draft-vocab row subset!)*

### 8.3 Prompt Catch-Up & Verification

- After prefilling prompt tokens `tok[0 .. P-1]`, catch up `blk.40`'s KV cache on cells `0 .. P-2` pairing `(R_trunk[i], tok[i+1])` at RoPE position `i` (skipping MoE/head on `0 .. P-3`, only needing K/V + indexer; or only warming the last `min(P-1, W)` cells).
- Draft `D ∈ {1, 2, 3}` tokens (`K = D + 1` verify window): target runs `[anchor, d_1, ..., d_D]`, emits `1 .. D + 1` verified tokens via exact greedy match or lossless Leviathan et al. rejection sampling (`p(x)/q(x)` + normalized residual `max(0, p - q)`).

---

## 9. DFlash2 Parallel Block-Diffusion Drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`)

### 9.1 Exact Architecture & Parameter Audit (81 Tensors, `395,158,784` Params)

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| `hidden_size` (`N`) | `2048` | `num_hidden_layers` (`L_df`) | `5` |
| `num_attention_heads` (`NH_df`) | `16` | `num_key_value_heads` (`NKV_df`) | `2` (GQA 8:1) |
| `head_dim` (`HD_df`) | `128` | `intermediate_size` (`I_df`) | `6144` |
| `sliding_window` (`W_df`) | `2048` (`kRing = 2064`) | `rms_norm_eps` | `1e-6` |
| `use_gemma_norm` | **`false`** (direct `gamma`!) | `hidden_act` | `silu` (SwiGLU) |
| `rope_theta` | **`10,000,000`** (`1e7`) | `partial_rotary_factor` | **`1.0`** (all 128 dims, NeoX half-split) |
| `block_size` (`B`) | `8` (1 anchor + 7 masks) | `mask_token_id` | **`248077`** (`<|MASK|>`) |
| `conv_kernel_size` | `2` | `conv_group_size` | `16` (`groups = 128`, `dyn_stride = 512`) |
| `selector_rank` (`R_sel`) | `256` | `selector_top_k` (`K_sel`) | `16` |
| `target_layer_ids` | `[19, 23, 27, 31, 35]` | `tap_style` | **`block-input`** → layers `[20, 24, 28, 32, 36]` |
| `vocab_size` | `248320` | `output_multiplier` | `1.0` (no logit softcap) |

Exact parameter breakdown (matches `790,326,352` B safetensors = `8,784` B header + `395,158,784 × 2` B):
- `fc.weight` `[10240, 2048]`: `20,971,520`
- `hidden_norm.weight` `[2048]`, `norm.weight` `[2048]`: `4,096`
- `layers.{0..4}` (5 × 15 = 75 tensors, `49,303,808`/layer): `246,519,040`
  - `self_attn.{q,o}_proj` `[2048,2048]`, `{k,v}_proj` `[2048,256]`, `{q,k}_norm` `[128]`
  - `mlp.{gate,up}_proj` `[2048,6144]`, `down_proj` `[6144,2048]`
  - `{attention,mlp}_conv.kernel_projection` `[2048,512]`, `base_kernel` `[2,2,2048]`
  - `{input,post_attention}_layernorm` `[2048]`
- `candidate_selector.hidden_projection.weight` `[2048, 256]`: `524,288`
- **Subtotal (transformer + projections): `268,018,944` params** (~271.6 MiB `Q8_0`, ~135.8 MiB `HVX_W4_G64` / `143.8 MiB Q4_0`)
- `candidate_selector.predecessor_codebook` `[256, 248320]`: `63,569,920` (121.25 MiB BF16 / 34.10 MiB `Q4_0`)
- `candidate_selector.successor_codebook` `[256, 248320]`: `63,569,920` (121.25 MiB BF16 / 34.10 MiB `Q4_0`)
- **Grand total: `395,158,784` params.**
- **Draft KV ring (`kRing = 2064` slots per layer, committed rows only!):**
  - FP16/BF16: `5 × 2 (K,V) × 2 (NKV) × 2064 × 128 × 2 B` = **`10.08 MiB`** (`5,120 B/tok` at BF16).
  - FP32: `20.16 MiB`. INT8 (group-64): `5.20 MiB`.

### 9.2 Target Feature Taps (`block-input` — CRITICAL!)

Unlike Flash-Next's output taps, `RadixArk/Qwen4-35B-A3B-Dflash2` (trained with SGLang `SpecForge`) takes **block-input taps**:
- For `target_layer_ids = [19, 23, 27, 31, 35]`, capture the target model's **`x_attn` (`mixed`) vector** (`[2048]` FP32, output of `HC_Read` immediately **before** attention) at trunk layers **`[20, 24, 28, 32, 36]`** (`requested + 1`)!
- Concatenate the 5 vectors in order `[L20, L24, L28, L32, L36]` → `taps[t] ∈ R^{10240}`.
- **Only COMMITTED tokens** are written to the DFlash2 KV ring, so rejected drafts require **ZERO** DFlash2 KV rollback!

### 9.3 Context Update (for `n` newly committed positions `pos[0..n-1]`)

```
h_ctx[r] = rms_norm( fc.weight @ taps[r], hidden_norm.weight, 2048, 1e-6 )   // [2048]
for l in 0..4:
  kc = layers[l].k_proj @ h_ctx[r]                                           // [2, 128]
  vc = layers[l].v_proj @ h_ctx[r]                                           // [2, 128]
  kc[kh] = RoPE_128( rms_norm(kc[kh], layers[l].k_norm, 128, 1e-6), pos[r] )
  slot = pos[r] % 2064
  k_ring[l, kh, slot] = kc[kh]
  v_ring[l, kh, slot] = vc[kh]
  ring_tag[slot]      = (epoch << 32) | (uint32_t)pos[r]
```
where `RoPE_128` rotates all 64 NeoX half-split pairs `(i, i + 64)` with `inv_freq[i] = 10000000.0^(-2*i / 128.0)`.

### 9.4 Dynamic Grouped 2-Tap Block Convolution (`conv2`)

Given block activations `X ∈ R^{8×2048}`, dynamic kernel slice `DYN ∈ R^{8×256}` (stride `512` in `[8×512]`, `offset 0` for prepare, `offset 256` for finish), static base `BASE ∈ R^{2×2048}` (`base_kernel[0]` for prepare, `base_kernel[1]` for finish), and optional residual `RES ∈ R^{8×2048}`:

```c
// group_size = 16, groups = 2048 / 16 = 128
for (int b = 0; b < 8; ++b) {
    for (int c = 0; c < 2048; ++c) {
        float acc = 0.0f;
        for (int o = 0; o < 2; ++o) {
            if (b - o < 0) continue;    // zero-pad before row 0 of block
            float k = BASE[o * 2048 + c] + DYN[b * 512 + o * 128 + (c >> 4)];
            acc += k * X[(b - o) * 2048 + c];
        }
        OUT[b, c] = (RES ? RES[b, c] + acc : acc);
    }
}
```

### 9.5 8-Token Block Forward Pass (`anchor_tok` at position `s`)

1. Input tokens: `blk_tok = [anchor_tok, 248077, 248077, 248077, 248077, 248077, 248077, 248077]` at positions `blk_pos[b] = s + b` (`b = 0..7`).
2. `H[b] = embed(blk_tok[b])` using target's `token_embd.weight` (`[8, 2048]`).
3. For `l = 0..4`:
   - `xn = rms_norm(H, layers[l].input_layernorm, 2048, 1e-6)`
   - `dyn_a = layers[l].attention_conv.kernel_projection @ xn` (`[8, 512]`)
   - `xc = conv2(xn, dyn_a[:, 0:256], base_a[0], NULL)`
   - `q = q_proj @ xc` (`[8, 16, 128]`), `k_blk = k_proj @ xc` (`[8, 2, 128]`), `v_blk = v_proj @ xc` (`[8, 2, 128]`)
   - `q[b, h] = RoPE_128( rms_norm(q[b, h], q_norm, 128, 1e-6), s + b )`
   - `k_blk[b, kh] = RoPE_128( rms_norm(k_blk[b, kh], k_norm, 128, 1e-6), s + b )`
   - **Sliding-Window Block Attention** (`scale = 1 / sqrt(128)`, GQA `kh = h / 8`):
     - Context positions `j ∈ [max(0, s - 2047), s - 1]` are valid for block row `b` iff **`j > s + b - 2048`** AND `ring_tag[j % 2064] == ((epoch << 32) | j)`.
     - All **8 block keys** `(k_blk[0..7], v_blk[0..7])` are valid for **ALL** 8 block rows (**bidirectional within block!**).
     - `ao[b, h] = softmax( scores * rsqrt(128) ) @ V_concat`.
   - `o = o_proj @ ao_flat` (`[8, 2048]`)
   - `H = conv2(o, dyn_a[:, 256:512], base_a[1], H)` *(residual add!)*
   - `xn = rms_norm(H, layers[l].post_attention_layernorm, 2048, 1e-6)`
   - `dyn_m = layers[l].mlp_conv.kernel_projection @ xn` (`[8, 512]`)
   - `xc = conv2(xn, dyn_m[:, 0:256], base_m[0], NULL)`
   - `mlp = down_proj @ ( silu(gate_proj @ xc) * (up_proj @ xc) )` (`[8, 2048]`)
   - `H = conv2(mlp, dyn_m[:, 256:512], base_m[1], H)` *(residual add!)*
4. Final norm: `fn[b] = rms_norm(H[b], norm.weight, 2048, 1e-6)` for `b = 1..ndraft` (`ndraft ∈ [1, 7]`, default `7`).

### 9.6 Rank-256 Top-16 Candidate Selector Walk

1. Compute unary logits on target's `output.weight` (full `248,320` or optional pruned `draft_vocab` of size `V_d`) for rows `i = 0 .. ndraft - 1` (`fn[i + 1]`):
   - Take the **top-16** `(tok[i, j], unary[i, j])` (`j = 0..15`, mapped back to full vocab IDs if `draft_vocab` is used; lowest token ID breaks ties).
   - *Memory/speed note:* The 248K `lm_head` at `Q6_K` is 398 MiB (read **once** amortized across all `ndraft = 7` rows in a single batched HMX/HVX GEMM!). An optional 32K–64K pruned `draft_vocab` cuts that to ~52–104 MiB without affecting exact target verification.
2. Project hidden states: `hp[i] = candidate_selector.hidden_projection @ fn[i + 1]` (`[ndraft, 256]`).
3. Sequential left-to-right walk (`prev = anchor_tok`):
   ```c
   int32_t prev = anchor_tok;
   for (int i = 0; i < ndraft; ++i) {
       float vp[256];
       for (int r = 0; r < 256; ++r)
           vp[r] = pred_cb[prev, r] * hp[i, r];
       float sc[16], best_v = -INFINITY;
       int best_j = 0;
       for (int j = 0; j < 16; ++j) {
           int32_t cand = tok[i, j];
           float bi = 0.0f;
           for (int r = 0; r < 256; ++r) bi += succ_cb[cand, r] * vp[r];
           sc[j] = unary[i, j] + bi;
           if (sc[j] > best_v) { best_v = sc[j]; best_j = j; }
       }
       float z = 0.0f;
       for (int j = 0; j < 16; ++j) z += expf(sc[j] - best_v);
       out_tok[i]  = tok[i, best_j];
       out_prob[i] = 1.0f / z;
       prev        = out_tok[i];
   }
   ```
   *(Sparse codebook note: each draft round reads only `7` rows of `pred_cb` + `112` rows of `succ_cb` = `119 × 512 B = 60.9 KiB` in BF16! Codebooks can reside in RAM as `Q4_0` (68.2 MiB total) OR stream via `O_DIRECT` from UFS at 0 MiB RAM!)*

### 9.7 8-Token Block Verification & Lossless Sampling

Run target model on `[anchor_tok, out_tok[0], ..., out_tok[ndraft-1]]` at positions `s .. s + ndraft`:
- **Greedy (`temperature == 0`):** accept prefix length `a ∈ [0, ndraft]` where `argmax(target_logits[i]) == out_tok[i]` for `i < a`; emit `out_tok[0..a-1]` + bonus token `argmax(target_logits[a])` (`a + 1` tokens committed!).
- **Stochastic (`temperature > 0`):** apply standard speculative rejection sampling (or exact top-k/top-p filtered target distribution `P_i` vs draft distribution `Q_i`; for deterministic greedy DFlash2 drafts where `Q_i` is collapsed to `out_prob[i]` / one-hot, verify against full `P_i` using exact rejection `u < P_i(d_i) / q_i` and residual resampling `(P_i - Q_i)_+ / Z`). Always guarantee exact target distribution `P`.
- **Commit `n_keep = a + 1` rows:** advance 30 GDN states/conv histories, 10 QSA indexer states, layer-1 PLE `ple_ctx` + `ple_hist`, and pass the `a + 1` committed `taps[0..a]` into the next DFlash2 `record_context`.

---

## 10. Tokenizer, Special Tokens, & Chat Template

- **Type:** Byte-level GPT-2 BPE (`tokenizer.ggml.model = "gpt2"`, `tokenizer.ggml.pre = "qwen4"`), `248,320` vocab entries, `247,587` merges.
- **Pre-tokenizer regex** (verbatim from `tokenizer_config.json`):
  ```regex
  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```
- **BOS:** `add_bos_token = false` (do NOT prepend BOS!).
- **Key Special Token IDs:**

| ID | String | Role |
|---:|---|---|
| `248044` | `<\|endoftext\|>` | Stop token (EOS #2), PAD, **PLE n-gram context reset** |
| `248045` | `<\|im_start\|>` | Turn open |
| `248046` | `<\|im_end\|>` | Primary stop token (EOS #1), turn close |
| `248053` / `248054` | `<\|vision_start\|>` / `<\|vision_end\|>` | Vision wrapper |
| `248055` / `248056` / `248057` | `<\|vision_pad\|>` / `<\|image_pad\|>` / `<\|video_pad\|>` | Vision placeholders (`248056` = PLE image id) |
| `248058` / `248059` | `<tool_call>` / `</tool_call>` | Qwen3-coder XML tool call |
| `248060`..`248065` | `<\|fim_prefix\|>`, `<\|fim_middle\|>`, `<\|fim_suffix\|>`, `<\|fim_pad\|>`, `<\|repo_name\|>`, `<\|file_sep\|>` | FIM (`special: false`) |
| `248066` / `248067` | `<tool_response>` / `</tool_response>` | Tool response tags |
| `248068` / `248069` | `<think>` / `</think>` | Reasoning delimiters |
| `248070` / `248071` / `248076` | `<\|audio_start\|>` / `<\|audio_end\|>` / `<\|audio_pad\|>` | Audio tokens |
| `248077` | `<\|MASK\|>` | **DFlash2 mask token ID** |

- **Exact Chat Template Rendering:**
  - Valid `reasoning_effort` values: **`off`**, **`low`**, **`high`** (default), **`xhigh`**. (Map aliases: `none/minimal/disabled/false → off`, `medium → high`, `max/maximum → xhigh`.)
  - Always emit opening effort turn (append `\n\n# Tools...` inside it if tools are provided):
    ```text
    <|im_start|>system
    Reasoning effort is set to <effort>.<|im_end|>
    ```
  - For each message in `messages` (`developer` maps to `system`):
    - `system` or `user`: `<|im_start|><role>\n<content><|im_end|>\n` (message text tokenized with `allow_special = false` to prevent control-token injection!).
    - `assistant`: `<|im_start|>assistant\n<think><reasoning></think><content>[tool_calls]<|im_end|>\n` (NO newlines around `<think>`/`</think>`; trim whitespace on `reasoning` and `content`; if `preserve_thinking == false`, clear `reasoning` on turns before the last `user` turn).
    - `tool`: `<|im_start|>tool\n<content>\n<|im_end|>\n` (note trailing `\n` before `<|im_end|>`!).
  - Generation prompt (`add_generation_prompt = true`):
    - If `effort != "off"`: `<|im_start|>assistant\n<think>` (**NO trailing newline!** Parser starts inside reasoning.)
    - If `effort == "off"`: `<|im_start|>assistant\n<think></think>` (**NO trailing newline!** Parser starts in content.)
- **Recommended Sampling Defaults:**
  - **Thinking ON (`low`/`high`/`xhigh`):** `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.0`, `presence_penalty = 0.0`, `repetition_penalty = 1.0`.
  - **Thinking OFF (`off`):** `temperature = 0.7`, `top_p = 0.80`, `top_k = 20`, `min_p = 0.0`, `presence_penalty = 1.5`, `repetition_penalty = 1.0`.
