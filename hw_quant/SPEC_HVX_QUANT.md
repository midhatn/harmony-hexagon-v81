# `Q4-RM11-HVX` Hardware-Specific Quantization Specification (v1.1 — Synced to `q4_format.h` + Diamond v1–v3)

**Target Device:** Redmagic 11 Pro (`NX809J`, SM8850 / Snapdragon 8 Elite Gen 5)  
**Target Compute:** Hexagon v81 cDSP (128B HVX SIMD, 8 MB VTCM, raw Deep-HMX `:deep`) — **zero-copy layout-compatible** with Adreno 840 v2 OpenCL/Vulkan and Oryon CPU ARMv9 NEON/SVE2/SME  
**Target Models:** `Qwen/Qwen4-35B-A3B` (40 trunk layers + Dec 7, 2026 `blk.40` MTP; 20.48B BF16 Engram untouched on UFS `O_DIRECT` at 0 MB RAM) + `RadixArk/Qwen4-35B-A3B-Dflash2` (395.16M BF16)  
**Reference C11 Implementation:** [hvx_quant_ref.h](../hw_quant/hvx_quant_ref.h) (verified bit-exact, 0 warnings `-std=c11 -Wall -Wextra -Werror`, `max_abs_diff = 0.0`)  
**Colab A100 Pipeline:** [colab_quantize_qwen4_hvx.py](../hw_quant/colab_quantize_qwen4_hvx.py)

---

## 1. Executive Summary & Real-Data Feasibility Verdict

An exact byte audit of our primary baseline `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, 3.25 bpw, `14.023 GB` trunk, 100.2% benchmark recovery) reveals why single-token decode leaves major throughput on the table on SM8850:

| Component | Params (M) | `IQ3_XXS` (MB) | `IQ3_XXS` bpw | Active / tok (MB) | Share of K=1 Decode |
|---|---:|---:|---:|---:|---:|
| `deltanet_proj` (30L) | 1,010.57 | 641.14 | 5.08 | 641.14 | 28.0% |
| `output.weight` (`lm_head`) | 508.56 | 417.18 | 6.56 | 417.18 | 18.2% |
| `hyper_conn` (`hc_*`, 80×) | 338.17 | 359.30 | 8.50 | 359.30 | 15.7% |
| `qsa_attn_proj` (10L) | 272.63 | 195.17 | 5.73 | 195.17 | 8.5% |
| `shared_expert` (40L) | 125.83 | 133.69 | 8.50 | 133.69 | 5.8% |
| `router` (`ffn_gate_inp`, 40L) | 21.05 | 84.21 | 32.00 | 84.21 | 3.7% |
| `engram_ple_proj` (L1) | 21.00 | 42.01 | 16.00 | 42.01 | 1.8% |
| `qsa_indexer_proj` (10L) | 13.11 | 26.21 | 16.00 | 26.21 | 1.1% |
| `output_hc` + `norms_small` | 5.88 | 15.13 | 20.59 | 15.13 | 0.7% |
| **Total Dense + `lm_head`** | **2,316.80** | **1,914.04** | **6.61** | **1,914.04** | **83.5%** |
| Routed `gate` + `up` (40×256) | 21,474.84 | 7,746.88 | 2.89 | 242.09 | 10.6% |
| Routed `down` (40×256) | 10,737.42 | 4,362.08 | 3.25 | 136.31 | 5.9% |
| **Total Trunk (excl. embd/MTP)** | **34,529.06** | **14,023.00** | **3.25** | **2,292.45** | **100.0%** |

> **Key Finding 1 — Dense Dominates Decode (83.5%):** `1,914.04 MB` of every single-token decode (`2,292.45 MB`) is dense trunk + `lm_head` — including `84.21 MB` of F32 routers (whose BF16 origin in `Qwen/Qwen4-35B-A3B` loses 0 bits at BF16: measured `324.82 dB` SQNR!) and `359.30 MB` of `Q8_0` Hyper-Connections.  
> **Key Finding 2 — `FWHT-64` + Full-Gram GPTQ Adds Up to `+10.14 dB` (10.3× Lower MSE) at 4-Bit:** Using real 2.44M-token BF16 Gram matrices (`gostar77/qwen4-35b-a3b-hessians`), `blk.0.attn_qkv_gate` at `HVX_W4_G64` (`4.25 bpw`) jumps from `23.90 dB` (raw RTN) to **`34.04 dB`** (`FWHT-64 + GPTQ`) — matching 6.25-bit `Q6_K` at 4.25 bpw! `output.weight` jumps `+2.65 dB` (`22.05 → 24.71 dB`).  
> **Key Finding 3 — Extreme Per-Expert Skew (Unexploitable in GGUF):** On Unsloth's real 121,907,058-activation calibration trace (`imatrix_unsloth.gguf_file`, 93 × 4096-tok chunks, all 10,240 experts active):
> - Routing counts span **`1` to `98,332`** (`max/median = 9.81×`, `p95/p05 = 14.79×`, median Gini `0.378`).
> - Top **32 experts (0.3%)** hold **`22.27%`** of all `ffn_down` Hessian energy (`Σ x²`); `L36.e17` alone reaches `tr(H_down) = 20,034` (**1,231×** median `16.27`). Top **50%** hold **`96.26%`**.
> - Bottom **30%** (cold UFS-resident experts) hold only **`1.19%`** of `ffn_down` Hessian energy — ideal for **`HVX_W2_G64` (`864 KiB/expert`, 25% smaller than `IQ3_XXS`!)**.
> **Key Finding 4 — Verdict:** **GO** for **Profiles A & B** (and **Hybrid `HVX_W4` Dense + `GSQ-RCO` Experts**); **EARLY-STOP WARNING** on **Profile C (`7.5–8.5 GB`)** because even 100% `W2_G64` (`2.25 bpw`) experts total `9.060 GB` (`10.19 GB` trunk) with `3.43×` weighted MSE vs `W3_G64`, and Strata's published **QAT** `Compact` pack (`2.13 bpw` experts, `11.49 GB`) already shows a `16×` KL jump (`0.213` vs `0.013`).

---

## 2. December 2026 HuggingFace Ecosystem Survey

Existing public assets verified via HuggingFace API:

| Repo / Dataset | Type | Size | Relevance to `Q4-RM11-HVX` |
|---|---|---:|---|
| `Qwen/Qwen4-35B-A3B` | Base BF16 (55 files) | 113.68 GB | Ground-truth source weights (zero double-quantization); includes Dec 7, 2026 MTP (`e45bb952`) |
| `Qwen/Qwen4-35B-A3B-FP8` | Official FP8 | 60.20 GB | Alternative source if BF16 download/VRAM constrained |
| **`gostar77/qwen4-35b-a3b-hessians`** | **Full BF16 Gram matrices (`RADGRAM2`)** | **18.91 GB** | **2.44M self-generated tokens (907 docs, 12 sources, thinking `none..xhigh`, BF16 Engram active!): full `K×K` `H = X^T X` for ALL trunk linears + `lm_head` + per-expert `512×512` `ffn_down_exps` (256/layer, median 67,764 rows/expert!)** |
| **`unsloth/Qwen4-35B-A3B-GGUF`** (`imatrix_unsloth.gguf_file`) | **GGUF v3 imatrix** | **0.389 GB** | **Downloaded locally** (`hw_quant/calib/`); 121.9M expert activations (93×4096 chunks), per-expert `counts`, `in_sum`, `in_sum2` for all 632 tensors incl. `hc_*`, `ple_*`, `router` |
| `hermitdave/Qwen4-35B-A3B-imatrix` | BF16 G64 `error_db.json` + imatrix | 0.199 GB | Downloaded `error_db.json` (533 KB); 524K-tok per-layer bitwidth sweep (`2/3/4/6/8b`), note PLE was disabled during capture |
| `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | GSQ-RCO `IQ2_S..IQ3_S` | 13.4–16.6 GB | Primary baseline (`IQ3_XXS`: 76.08 avg = **100.2%** recovery; `Q2_K_XL`: 96.0%; `IQ2_S`: 95.3%). RCO allocation files downloaded |
| `ttindall/qwen4-35b-a3b-kld-study` | WikiText-2 BF16 KLD ref | 12.67 GB | Published KLD: `UD-Q6_K_XL` `0.02690` (93.33% top-1, PPL `7.5236` vs BF16 `7.5257`); `UD-IQ4_XS` `0.06587` (89.72% top-1) |
| `gostar77/qwen4-35b-a3b-iq5r-df2-radiance` | FWHT-128 + GPTQ trellis | 63.3 GB | Key lesson: Qwen4 is sensitive in `hyper_conn` (`hc_*`), router, and norms — keeping `hc_*` high precision beats FP8 `hc_*` |
| `strata-engine/Qwen4-35B-A3B-Strata` | QAT per-expert packs | 11.5–28.1 GB | Key lesson: `Compact` (11.49 GB, 2.13 bpw QAT experts) hits KL `0.213` (3.69% sure-word flips) vs `Balanced` `0.027` (0.13%) |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | Experts-only NVFP4 W4A4 | 46.92 GB | Blackwell-targeted; validates 4-bit routed experts match BF16 AIME25 (88.33%) & GSM8K (98.5% vs 99.0%) |
| `RadixArk/Qwen4-35B-A3B-Dflash2` | 5-layer draft (BF16) | 0.790 GB | Verified locally (`models/dflash2/`); pooled AL `4.354` (T=1.0) / `4.664` (greedy) |
| `turboderp/Qwen4-35B-A3B-exl3` | EXL3 trellis (`2.17..6.08 bpw`) | — | Hadamard + trellis GPU reference |

> **Local `expert-profile-40x256.bin` check:** Inspected `<STRATA_ROOT>/models\Qwen4-35B-A3B\expert-profile-40x256.bin` (81,944 B, magic `STRP`): confirmed it is a **uniform dummy identity ranking `(0, 1, 2, ...)`**, NOT real routing frequencies. We replaced it with our calibrated `hw_quant/calib/expert_freq_40x256.bin` (`Q4EF` header) built from Unsloth's 121.9M real activations (to be merged with `gostar77`'s 2.44M-token counts during Colab run).

---

## 3. Phase 1 Real-Data Measurements (RTX 4070, Real Qwen4 Weights)

### 3.1 Rotation Choice: `FWHT-64` vs `FWHT-128` vs `D · FWHT-64` (`W4_G64` mid-riser, opt-clip)

Measured on real `Q8_0` near-lossless dense weights & `Q6_K` routed experts (`hw_quant/scripts/phase1_ceiling.py`):

| Tensor | Excess Kurtosis (raw → H64) | `W4_raw` SQNR | `W4_H64` SQNR | `W4_H128` SQNR | `W4_D·H64` SQNR | Gain |
|---|---:|---:|---:|---:|---:|---:|
| `output.weight[0:8K]` | 0.55 → 0.13 | 20.09 dB | **20.57 dB** | 20.56 dB | 20.58 dB | +0.48 dB |
| `blk.0.attn_qkv_gate` | 58.85 → 1.66 | 17.98 dB | **20.72 dB** | 20.66 dB | 20.72 dB | **+2.74 dB** |
| `blk.0.ssm_out` | 47.12 → 5.24 | 17.53 dB | **20.77 dB** | 20.68 dB | 20.77 dB | **+3.24 dB** |
| `blk.0.ffn_gate_shexp` | 102.77 → 2.09 | 16.18 dB | **20.99 dB** | 20.90 dB | 20.98 dB | **+4.81 dB** |
| `blk.0.ffn_down_shexp` | 148.51 → 6.69 | 16.15 dB | **20.99 dB** | 20.85 dB | 20.98 dB | **+4.84 dB** |
| `blk.0.hc_attn_down` | 52.85 → 3.95 | 16.42 dB | **20.87 dB** | 20.77 dB | 20.87 dB | **+4.45 dB** |
| `blk.0.hc_attn_up` | 191.34 → 19.58 | 16.40 dB | 19.97 dB | 19.68 dB | **20.90 dB** | **+4.50 dB** *(+0.93 from `D`!)* |
| `blk.19.hc_ffn_up` | 16.12 → 3.94 | 17.21 dB | 20.39 dB | 20.08 dB | **20.82 dB** | **+3.61 dB** *(+0.43 from `D`!)* |
| `blk.39.ffn_gate e64` *(outlier)* | 106.8 → 2.7 | 15.82 dB | **21.05 dB** | — | 21.04 dB | **+5.23 dB** *(W2: +4.74 dB!)* |
| `blk.35.ffn_gate e80` *(outlier)* | 63.9 → 1.3 | 17.48 dB | **20.77 dB** | — | 20.77 dB | **+3.29 dB** *(W2: +2.87 dB!)* |
| `DFlash2 fc.weight` (BF16) | 6.10 → ~0.2 | 17.88 dB | **20.71 dB** | — | — | **+2.83 dB** |

**Design decision:** Use **`FWHT-64`** (`fwht_block_size = 64`) as the default across all rotated linears:
1. Beats or matches `FWHT-128` (+0.01 to +0.14 dB) when paired with `G64` scales.
2. Normalization constant is an **exact power of two**: `1 / sqrt(64) = 1/8 = 0.125` (zero irrational rounding).
3. Fits **two independent 64-element FP16 blocks inside a single 128B HVX register** (6 butterfly stages, zero cross-register shuffles, `< 0.15%` runtime cost).
4. Optional 1-bit flag **`Q4_TENSOR_FLAG_FWHT_SIGN`** (`bit 0`) applies the fixed balanced Rademacher sign mask **`Q4_FWHT_SIGN_LO`** (`popcount == 32`, zero DC bias) before the butterfly — specifically eliminating Hadamard DC pile-up on `hc_*_up` (`+0.43` to `+0.93 dB`).

### 3.2 Grid & Clipping Choice: Mid-Riser Symmetric `2*q - (2^b - 1)` + MSE-Optimal Clipping

Measured on real `blk.19` routed experts (`L19_exp_gate[0:16]`, Group-64, `FWHT-64`):

| Grid / Clip | bpw | SQNR (raw) | SQNR (`FWHT-64`) | Symbol Entropy `H(q)` | Notes |
|---|---:|---:|---:|---:|---|
| `W4` sym `[-7..+7]` absmax | 4.25 | 19.10 dB | 19.38 dB | 3.502 b / 4b | 1 wasted code |
| `W4` twos-comp `[-8..+7]` opt | 4.25 | 19.98 dB | 20.29 dB | 3.702 b / 4b | asymmetric |
| **`W4` mid-riser `2q-15` opt** | **4.25** | 20.22 dB | **20.57 dB** | **3.687 b / 4b** | **+1.19 dB free!** |
| `W4` affine `[0..15]` opt | 4.50 | 21.14 dB | 21.33 dB | 3.793 b / 4b | +0.25 bpw cost |
| `W3` sym `[-3..+3]` opt | 3.25 | 13.46 dB | 13.72 dB | 2.607 b / 3b | 1 wasted code |
| `W3` twos-comp `[-4..+3]` opt | 3.25 | 14.16 dB | 14.39 dB | 2.756 b / 3b | asymmetric |
| **`W3` mid-riser `2q-7` opt** | **3.25** | 14.51 dB | **14.80 dB** | **2.783 b / 3b** | **+1.08 dB free!** |
| `W3` affine `[0..7]` opt | 3.50 | 15.10 dB | 15.28 dB | 2.834 b / 3b | +0.25 bpw cost |
| `W2` mid-riser absmax | 2.25 | 5.59 dB | 5.94 dB | 1.455 b / 2b | unclipped disaster |
| `W2` ternary `{-1,0,+1}` opt | 2.25 | 7.18 dB | 7.32 dB | 1.539 b / 2b | loses 2.13 dB! |
| `W2` twos-comp `[-2..+1]` opt | 2.25 | 8.31 dB | 8.42 dB | 1.797 b / 2b | loses 1.03 dB! |
| **`W2` mid-riser `2q-3` opt** | **2.25** | 9.24 dB | **9.45 dB** | **1.908 b / 2b (95.4%!)** | **+3.51 dB vs absmax!** |
| `W2` affine `[0..3]` opt | 2.50 | 9.38 dB | 9.54 dB | 1.923 b / 2b | +0.25 bpw for +0.09 dB |

Group-size sweep (`L19_exp_down`, mid-riser opt-clip): `W4`: G32 `21.34 dB` (4.50) / **G64 `20.56 dB` (4.25)** / G128 `20.03 dB` (4.125); `W3`: G32 `15.31` / **G64 `14.79`** / G128 `14.52`; `W2`: G32 `9.67` / **G64 `9.44`** / G128 `9.32`. **G64** is the optimal SQNR/bpw/HVX-lane sweet spot.

### 3.3 Full-Gram Hessian-Weighted GPTQ Gains (`gostar77` 2.44M-token BF16 Grams)

`H-SQNR = 10 log10( tr(W H W^T) / tr((W - Wq) H (W - Wq)^T) )`:

| Tensor | Format | Raw RTN | `FWHT-64` RTN | Raw GPTQ | **`FWHT-64` + GPTQ** | Total Gain |
|---|---:|---:|---:|---:|---:|---:|
| `blk.0.attn_qkv_gate` | `W4_G64` | 23.90 dB | 30.19 dB | 30.47 dB | **34.04 dB** | **+10.14 dB** |
| `blk.0.attn_qkv_gate` | `W3_G64` | 15.00 dB | 23.87 dB | 24.19 dB | **28.20 dB** | **+13.20 dB** |
| `output.weight[0:8K]` | `W4_G64` | 22.05 dB | 22.42 dB | 23.70 dB | **24.71 dB** | **+2.65 dB** |
| `output.weight[0:8K]` | `W3_G64` | 16.39 dB | 16.59 dB | 18.02 dB | **18.95 dB** | **+2.56 dB** |
| `blk.19.exp0.down` *(pooled H)* | `W4/W3/W2` | 20.37 / 14.65 / 9.34 | 20.56 / 14.79 / 9.44 | 20.42 / 14.71 / 9.40 | **20.61 / 14.85 / 9.51** | +0.17–0.24 dB *(per-expert H used on Colab!)* |

---

## 4. Exact Binary Bit Layouts (`N_TILE = 32`, `GROUP_SIZE = 64`)

Every quantized linear in `Qwen4-35B-A3B` and `DFlash2` satisfies `K ∈ {256, 512, 2048, 4096, 6144, 8192, 10240}` (`K % 256 == 0`; and `K % 512 == 0` for all `W3`/`W2` candidates) and `N % 32 == 0` (once `hc_*_down_inject[8192, 260]` is split into `down[8192, 256]` + FP16 `inject[8192, 4]`, verified in `#13`).

A weight matrix `W[N, K]` (row-major `N` output rows, `K` input columns) is stored as **`N / 32` contiguous self-contained 32-row tiles** (matching Deep-HMX's 32-row croton height and keeping scales adjacent to quants for single-descriptor `qurt_user_dma` transfers and clean NPU/GPU row-splitting on `lm_head` = `7,760 × 32` tiles). **Zero per-tile header bytes.**

| Enum Name (`include/q4_format.h`) | ID | bpw | Formula (`s` = stored `fp16` × `shift`) | Scale Shift (`v2`) | FP16 Magic-Bias (`0-ULP!`) | Tile Bytes (`32 × K`) | Per-Expert Matrix (`1,048,576` w) |
|---|---:|---:|---|---:|---|---:|---:|
| `Q4_QT_HVX_Q8_G64` | **40** | 8.25 | `w = s * ((int8_t)q / 128)` | `128 (2^7)` | `(0x4800\|(q+128)) + (-9.0h = 0xC880)` | `33 * K` | `1,081,344 B` (`1,056 KiB` = `264×4KB`) |
| `Q4_QT_HVX_W6_G64` *(opt)* | **41** | 6.25 | `w = s * ((2*q - 63) / 64)` | `64 (2^6)` | `(0x4C01\|(q<<1)) + (-17.0h = 0xCC40)` | `25 * K` | `819,200 B` (`800 KiB` = `200×4KB`) |
| `Q4_QT_HVX_W4_G64` | **42** | 4.25 | `w = s * ((2*q - 15) / 16)` | `16 (2^4)` | `(0x5401\|(q<<1)) + (-65.0h = 0xD410)` | `17 * K` | `557,056 B` (`544 KiB` = `136×4KB`) |
| `Q4_QT_HVX_W3_G64` | **43** | 3.25 | `w = s * ((2*q - 7) / 8)` | `8 (2^3)` | `(0x5801\|(q<<1)) + (-129.0h = 0xD808)` | `13 * K` | `425,984 B` (`416 KiB` = `104×4KB`) |
| `Q4_QT_HVX_W2_G64` | **44** | 2.25 | `w = s * ((2*q - 3) / 4)` | `4 (2^2)` | `(0x5C01\|(q<<1)) + (-257.0h = 0xDC04)` | `9 * K` | `294,912 B` (`288 KiB` = `72×4KB`) |

> **Mandatory Zero-Scale Rule:** If a 64-weight group is all-zero or its FP16 scale underflows to `0x0000`/`0x8000` (e.g., `DFlash2` `successor_codebook` has **5,060 exact-zero rows**!), encoders MUST store `scale = 0x0000` and `q = 0` (never divide by `0.0` → `NaN`), and decoders compute `0.0f * (2*q - bias) == 0.0f`.

### 4.1 Sub-Plane Byte Ordering Inside Each 32-Row Tile (All Sub-Planes 128B-Aligned!)

1. **`HVX_Q8_G64` (`33 * K` bytes):**
   - `[0 .. 32*K - 1]`: `int8_t q[32][K]` row-major.
   - `[32*K .. 33*K - 1]`: `uint16_t scales[32][K/64]` row-major IEEE-754 `fp16`.

2. **`HVX_W4_G64` (`17 * K` bytes — split-nibble 128B HVX chunks, ZERO shuffles!):**
   - `[0 .. 16*K - 1]`: `uint8_t q_plane[32][K/2]` = 32 rows × `(K/256)` chunks of **128 bytes**.
     Within chunk `c` (`col_base = c * 256`), for `i = 0..127`:
     - `byte[i] bits[3:0] = q[col_base +       i]` *(contiguous groups `g0, g1`!)*
     - `byte[i] bits[7:4] = q[col_base + 128 + i]` *(contiguous groups `g2, g3`!)*
   - `[16*K .. 17*K - 1]`: `uint16_t scales[32][K/64]` row-major `fp16`.

3. **`HVX_W2_G64` (`9 * K` bytes — split-crumb 128B HVX chunks, ZERO shuffles!):**
   - `[0 .. 8*K - 1]`: `uint8_t q_plane[32][K/4]` = 32 rows × `(K/512)` chunks of **128 bytes**.
     Within chunk `c` (`col_base = c * 512`), for `i = 0..127`:
     - `byte[i] bits[1:0] = q[col_base +       i]` *(groups `g0, g1`)*
     - `byte[i] bits[3:2] = q[col_base + 128 + i]` *(groups `g2, g3`)*
     - `byte[i] bits[5:4] = q[col_base + 256 + i]` *(groups `g4, g5`)*
     - `byte[i] bits[7:6] = q[col_base + 384 + i]` *(groups `g6, g7`)*
   - `[8*K .. 9*K - 1]`: `uint16_t scales[32][K/64]` row-major `fp16`.

4. **`HVX_W3_G64` (`13 * K` bytes — planar `lo2` + row-pair `hi1`, 100% 128B-aligned even at `K=512`!):**
   - `[0 .. 8*K - 1]`: `lo2_plane` — identical to `HVX_W2_G64` holding `q & 0x03`.
   - `[8*K .. 12*K - 1]`: `hi1_plane` — **16 row-pairs** `p = 0..15` (rows `2p` and `2p+1`), each `(K/512)` chunks of **128 bytes**.
     Within pair `p`, chunk `c` (`col_base = c * 512`), for `i = 0..127`:
     - `bit 0..3` = `(q[row=2p,   col_base + seg*128 + i] >> 2) & 1` for `seg = 0..3`
     - `bit 4..7` = `(q[row=2p+1, col_base + seg*128 + i] >> 2) & 1` for `seg = 0..3`
   - `[12*K .. 13*K - 1]`: `uint16_t scales[32][K/64]` row-major `fp16`.

5. **`HVX_W6_G64` *(reserved/optional)* (`25 * K` bytes):**
   - `[0 .. 16*K - 1]`: `lo4_plane` (`q & 0x0F`, identical to `HVX_W4_G64`).
   - `[16*K .. 24*K - 1]`: `hi2_plane` (`(q >> 4) & 0x03`, identical to `HVX_W2_G64`).
   - `[24*K .. 25*K - 1]`: `uint16_t scales[32][K/64]` row-major `fp16`.

### 4.2 Fast Hexagon v81 HVX Unpack & `vrmpy` Identity (Zero `vgather`, Exhaustively Verified!)

Because HVX lacks byte-granular shift instructions, unpacking uses **unsigned halfword shifts (`vlsr.uh` / `vasl.uh`) + `vand` mask**. We exhaustively proved across all `65,536 × 13 = 851,968` byte pairs (`test_hvx_codec.c`) that there is **ZERO cross-byte bit contamination**:
- `W4`: `v01 = vand(v, 0x0F)`; `v23 = vand(vlsr.uh(v, #4), 0x0F)` → **2 ops / 256 weights**
- `W2`: `v_seg = vand(vlsr.uh(v, #(2*seg)), 0x03)` (`seg = 0..3`) → **1.75 ops / 128 weights**
- `W3`: load ONE 128B `v_hi` shared across **8 × 128 = 1,024 weights** (2 adjacent rows!): for `k = 0..7`, shift `v_hi` so bit `k` lands directly in **bit 2** (`k<2 ? vasl.uh(2-k) : vlsr.uh(k-2)`), `vand(#0x04)`, `vor(v_lo)` → **~2 ops / 128 weights, zero predicates!**
- **Unsigned `vrmpy` dot-product identity (no signed bias inside `K` loop!):**
  Given activation group `x[0..63] ≈ s_x · qx[0..63]` (`int8_t qx`) with precomputed scalar **`sum_qx = Σ qx[i]`** (computed ONCE per token/layer, amortized across all `N` rows!):
  $$\sum_{i=0}^{63} w_i x_i = (s_w s_x)\left(2 \sum_{i=0}^{63} q_i \, qx_i - \text{bias} \cdot \text{sum\_qx}\right), \quad \text{bias} \in \{3, 7, 15, 63\}$$
  Direct `Q6_Vw_vrmpy_VubVb(v_q, v_qx)` operates on unsigned `q_i` (`lanes 0..15` = group `g_even`, `lanes 16..31` = group `g_odd`, max mag `64 × 15 × 127 = 121,920`, zero `int32` overflow!).
- **Deep-HMX FP16 croton unpack:** `v_s8 = vsub.b(vadd.b(v_q, v_q), v_bias)` produces signed odd `int8` (`{-3,-1,+1,+3}`, `{-7..+7}`, `{-15..+15}`) → widen to FP16 → multiply by broadcast `s_w` → `vdelta` into 2KB HMX croton.
- **Adreno 840 v2 OpenCL & Oryon ARM SME:** `uchar16`/`uint4` coalesced loads unpack identical bit positions with zero lane permutes.

### 4.3 `FWHT-64` Butterfly Specification

For any tensor with `fwht_block_size == 64` (or `128`):
1. If `flags & Q4_TENSOR_FLAG_FWHT_SIGN`: negate lane `i` where `(Q4_FWHT_SIGN_LO >> i) & 1` (`0x9D36C6A3596AC534ULL`, `popcount = 32`; for `B=128`, upper 64 lanes use `Q4_FWHT_SIGN_HI = 0x6A953C5AC356995AULL`, `popcount = 32`).
2. Run standard Sylvester radix-2 butterfly (`step = 1, 2, 4, 8, 16, 32` for `B=64`): `(a, b) ← (a + b, a - b)`.
3. Multiply every lane by **`0.125f`** (`1/sqrt(64)` exact!).
Because `R = diag(d) · H_B` satisfies `R R^T = I`, **both** offline weight rotation `W_rot = W · R` and online activation rotation `x_rot = x · R` call the **exact same function** (`x_rot · W_rot^T = x · W^T`).

---

## 5. Exact Alignment With `include/q4_format.h` (+ 3 Minimal Additions Proposed to `@arch-spec`)

`include/q4_format.h` **already defines** `Q4_QT_HVX_Q8_G64 = 40`, `W6_G64 = 41`, `W4_G64 = 42`, `W3_G64 = 43`, `W2_G64 = 44`, `Q4_QMODE_DEFAULT = 0` (mid-riser `2q-(2^b-1)`), `Q4_TFLAG_FWHT_SIGNS = (1<<7)`, `q4_expert_desc_t` (128B per-expert independent `gate/up/down` qtypes + `freq_rank`/`freq_prob`), split HC tensor IDs (`Q4_TID_HC_*_DOWN = 16/18`, `INJECT = 17/19`), `Q4_DF_FLAG_CODEBOOK_ODIRECT`, and `Q4_MAGIC_PROFILE` (`"Q4PR"`).

We propose only **2 minimal additive constants** (zero breaking struct changes; uses existing `int8_t scale_exp_bias` = `+7/+6/+4/+3/+2` instead of consuming a flag bit, since bit 10 is already `Q4_TFLAG_FWHT_RUDIN_SHAPIRO`!):
1. `Q4_LAYOUT_HVX_TILE32 = 5` (or a `q4_swizzle_id_t` value under `Q4_LAYOUT_HVX_SWIZZLED = 4`) — self-contained 32-row, 128B-chunked planar tiles (`[q_lo | (q_hi) | scales]`) eliminating `vshuff` permutes on 128B HVX (1 load + 2 `.uh` shift-masks directly align with linear `x[0..127]`, row-pair `hi1` feeds 1,024 weights/load!) and matching Deep-HMX's 32-row croton + single-descriptor `qurt_user_dma` transfers. (Distinct from `Q4_LAYOUT_HVX_PLANAR = 1` per-64-group SoA; identical byte count!)
2. Canonical Rademacher sign seed `Q4_FWHT_SEED_CANONICAL = 0x5134524Du` (`"Q4RM"`) mapping to `Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534ULL` & `Q4_FWHT_SIGN_HI = 0x6A953C5AC356995AULL` (`popcount = 32` each; verified **`+0.98 dB`** on `blk.0.hc_attn_up`, `+0.41 dB` on `blk.19.hc_ffn_up`).

*(Per `#23` Pillar 5, `colab_quantize_qwen4_hvx.py` defaults **`lm_head` to `W6_G64` (`397.3 MB`, `32.6 dB`) / `Q8_G64` (`524.5 MB`, `44.6 dB`) + exports the `63.57 MB` `Q4_QT_HVX_W1_SIGN` (`id=49`) 1-bit `FWHT-64` shortlist + `485 KB` FP16 row norms** for 6.2×–8.2× cheaper draft reads; use `--lm-fmt W4` to explicitly A/B test 4-bit `lm_head`.)*

*(Minor read-only doc comment corrections spotted in `include/q4_format.h`: `hc_*_up` GGUF dims are `[256, 8192]` not `[256, 2048]`; `ple_key` is `[2048, 8192]` and `ple_value` is `[2048, 2048]` (swapped in comments); `blk.40.nextn.eh_proj` in GGUF is `[4096, 2048]` not `[10240, 8192]`.)*

---

## 6. Exact Real-Data Pareto Profiles & Cache/Speed Projections

Solved via globally optimal convex marginal-utility knapsack (`hw_quant/scripts/solve_pareto.py`) over all `10,240 × 2` expert matrix groups (`gate/up`, `down`), weighting intra-layer normalized Unsloth Hessian energy (`70%`) + routing probability (`30%`) × ISTA-DASLab RCO layer priors. All numbers assume `8.0 GiB` safe RAM budget (`180 MiB` DFlash2 + `350 MiB` INT8 KV/DeltaNet state; `IQ3_XXS` uses `250 MiB` drafter), **20B BF16 Engram on UFS `O_DIRECT` (0 MB RAM)**.

| Profile | Trunk (GB / bpw) | Dense+Out (MB) | Exp avg bpw | K=1 Active (MB) | Zero-Miss Speedup | 8 GiB Cache Experts | Static Hit % *(no LRU)* | Static UFS Miss (MB/tok) | Avg Miss Size (KiB) | Weighted Exp MSE *(vs unif W3)* | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`GSQ-RCO IQ3_XXS`** *(baseline)* | 14.02 / 3.25 | 1,914.0 | 3.01 | 2,292.4 | 1.00× | 5,252 (51.3%) | 76.38% | 93.2 | 1,155 | *ref (100.2% task)* | Track 1 baseline |
| **Hybrid (`HVX_W4` dense + `IQ3_XXS` exp)** | 13.41 / 3.11 | 1,301.3 | 3.01 | 1,679.7 | **1.36×** | 5,820 (56.8%) | ~81.0% | ~73.0 | 1,155 | *ref (IQ3 experts)* | Zero-risk fast win! |
| **Profile A-cons** (`HC=Q8`, `3.00b` exp) | 13.61 / 3.15 | 1,533.4 | 3.00 | 1,956.4 | **1.17×** | 4,951 (48.3%) | 73.76% | 94.4 | 1,098 | **0.992×** | Safe HC gate |
| **Profile A-fast** (`HC=W4`, `3.00b` exp) | 13.43 / 3.11 | 1,345.3 | 3.00 | 1,768.3 | **1.30×** | 5,110 (49.9%) | 75.12% | 89.2 | 1,094 | **0.992×** | KL-gated on `HC` |
| **Profile B-turbo** (`HC=W4`, `2.60b` exp) | **11.77 / 2.73** | **1,301.3** | **2.60** | **1,662.9** | **1.38×** | **6,154 (60.1%)** | **83.20%** | **50.6 (-46%!)** | **919** | 1.736× *(½ of W2!)* | **Primary speed+IQ target** |
| **Profile B-safe** (`HC=Q8`, `2.60b` exp) | 12.00 / 2.78 | 1,533.4 | 2.60 | 1,895.0 | **1.21×** | 5,930 (57.9%) | 81.50% | 56.4 (-40%!) | 930 | 1.736× | Fallback if `HC=W4` hurts KL |
| **Profile C-floor** (`all W2_G64`) | 10.19 / 2.36 | 1,130.7 | 2.25 | 1,413.9 | 1.62× | 7,802 (76.2%) | 93.22% | 19.2 | 864 | **3.413×** | **Likely NO-GO (KL gate!)** |

> **Honest Note on Dense Floor:** Total dense params = `2,316.80M`. Uniform `HVX_W4_G64` (`4.25 bpw`) is mathematically `1,230.8 MB` (`1,173.8 MiB`), plus exact `FP16`/`F32`/`Q8` sensitive tensors = **`1,301 MB`** (`HC=W4`) or **`1,469–1,533 MB`** (`HC=Q8`). Pushing dense lower requires `W3_G64` on `deltanet_qkvg` (already measured `28.20 dB` with `FWHT-64 + GPTQ` — `-94.4 MB` → `1,207 MB` — included as a Colab KL ablation!).  
> **Honest Note on Profile C (`7.5–8.5 GB`):** `32.212B` routed expert params at `2.25 bpw` alone = `9.060 GB`. Reaching `8.0 GB` requires `< 1.70 bpw` sub-2-bit coding, where even full **QAT** `Strata Compact` (`2.13 bpw`, `11.49 GB`) loses 16× KL (`0.213` vs `0.013`). Profile C is tested strictly as a quality gate and NOT recommended unless KL passes.

### Pinned Real-Silicon SM8850 K=1 Decode Projections *(using `hw-gate` `#25` measured hardware numbers!)*

Hardware inputs (`Redmagic 11 Pro NX809J`, `2,112 MHz` cDSP, `1,785 MHz` HMX, `8× 128B` HVX, `25 °C`):
- **`uDMA srcbypass=1` DDR→VTCM:** `75.36 GB/s` (`0%` HVX cycles!)
- **HVX `vgather.w` LUT in-BW:** `22.7 GB/s` (`16.6 GB/s` FP16) — **3.3–4.5× slower than uDMA!**
- **HVX planar zero-LUT in-BW:** `W4_G64→i8` **`320.0 GB/s`**, `W3_G64→i8` **`163.1 GB/s`**, `W4_G64→FP16` **`75.4 GB/s`** (100% DDR-bound!)
- **Two-Tier RAM (`8.50 GiB` safe prod vs `9.50 GiB` max):** Tier-1 pinned 32-bit DSP VA = **`3.50 GiB`** (incl. dense + `144 MB` DFlash2 + `260 MiB` `K8V4` KV/states + `96 MiB` staging ring + `64.1 MB` 1-bit `lm_head` shortlist); Tier-2 warm host `rpcmem` = **`5.00 GiB`** (`54.9 GB/s` Oryon `memcpy`).
- **Tier-3 UFS 4.1 `O_DIRECT`:** `1.18 MB` rand QD8 = **`3,551.4 MB/s`**; Engram `16 × 4 KB` QD16 = **`0.12 ms/tok`** (`528.9 MB/s`, 0 MB RAM).

*(Plain `K=1` decode `tok/s` — **BEFORE** Dec 7 MTP / DFlash2 speculative decoding!)*

| Profile (`hw_quant/scripts/pin_silicon_projections.py`) | Trunk (GB) | Dense / Active (MB) | T1 (3.5G VA) / T2 (5G RAM) / T3 Miss | Exp DMA / Unpack (ms) | UFS Static (ms) | Zero-Miss (t/s) | SLRU Warm (t/s) | Cold Static (t/s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`GSQ-RCO IQ3_XXS`** *(vgather i8)* | 14.02 | 1,914 / 2,292 | 1,189 (29.8%) / 4,602 (50.8%) / 19.4% | 5.0 / **16.7** | 21.6 | 23.7 | 22.8 | 20.5 |
| **Hybrid** (`B_safe` dense + `IQ3` exp) | 13.78 | 1,671 / 2,049 | 1,355 (32.5%) / 4,584 (49.2%) / 18.3% | 5.0 / **16.7** | 20.4 | 25.7 | 24.6 | 22.5 |
| **`A_cons`** (`lm=Q8, hc=Q8, 3.00b`) | 13.90 | 1,817 / 2,240 | 907 (24.9%) / 4,235 (50.5%) / 24.6% | 5.6 / **2.6** | 24.8 | **33.5** (+41%) | 25.9 | 19.6 |
| **`A_fast`** (`lm=W6, hc=W4, 3.00b`) | 13.58 | 1,503 / 1,926 | 1,133 (28.9%) / 4,280 (48.7%) / 22.4% | 5.6 / **2.6** | 22.5 | **38.9** (+64%) | 30.2 | 22.5 |
| **`B_safe` ★** (`lm=W6, hc=Q8, 2.60b`) | **12.14** | 1,671 / 2,033 | 1,209 (30.1%) / 5,086 (54.1%) / **15.8%** | 4.8 / **2.2** | **13.3** | **36.9 (+56%)** | **32.6 (+43%)** | **26.8 (+31%)** |
| **`B_turbo`** (`lm=W6, hc=W4, 2.60b`) | **11.94** | 1,474 / 1,836 | 1,383 (33.0%) / 5,108 (52.5%) / **14.4%** | 4.8 / **2.2** | **12.0** | **40.9 (+73%)** | **36.6 (+61%)** | **30.0 (+46%)** |
| **`B_turbo_lm4`** (`lm=W4, hc=W4, 2.6b`) | 11.82 | 1,347 / 1,708 | 1,499 (34.9%) / 5,119 (51.6%) / **13.5%** | 4.8 / **2.2** | **11.2** | **43.9 (+85%)** | **39.6 (+74%)** | **32.4 (+58%)** |
| **`C_floor`** *(all W2, gate only!)* | 10.25 | 1,186 / 1,469 | 2,249 (46.2%) / 6,068 (49.2%) / 4.6% | 3.8 / **1.7** | 3.6 | 51.0 | 47.9 | 47.9 |

*Notes: (1) `IQ3_XXS` predicted `22.8 tok/s` matches `@redp314`'s reported `~22 tg` on Galaxy Z Fold 8! Its `16.7 ms` `vgather` stall explains why removing LUTs is a **`7.6×` unpack speedup (`16.7 → 2.2 ms`)** — even bigger than dense byte reduction! (2) **`B_safe`** (`lm=W6 + 1bit shortlist`, `hc=Q8`, `ao=W6`, `2.60b` per-expert `W2/W3/W4/Q8`) is the **#1 recommended production target** under `#23`'s safety laws; `B_turbo` adds another `+4.0 tok/s` if Colab KL clears `hc=W4` (`D·FWHT-64`). (3) Oryon ARM SME (`0.34 TFLOPS` FP16, `80×` slower than HMX) and Adreno GPU bandwidth split (`64.5 < 75.36 GB/s` solo uDMA) are confirmed NO-GOs per `#25`.*

---

## 7. `RadixArk/Qwen4-35B-A3B-Dflash2` Quantization Plan

Verified from exact BF16 `models/dflash2/model.safetensors` (`395.16M` params, `790.3 MB` BF16) + `#13`:
- **5 Transformer layers + `fc` + `conv` (`267.5M` params):** `HVX_W4_G64 + FWHT-64` → **`142.1 MB`** (`fc.weight` gains `+2.83 dB`: `17.88 → 20.71 dB`; all attention/MLP linears reach `20.55–20.57 dB`). Keep tiny `base_kernel` (`40 KB`), `norms` (`30 KB`), and `hidden_projection[256, 2048]` (`1.0 MB` FP16 / `0.54 MB` Q8) at high precision.
- **`candidate_selector` codebooks (`predecessor_codebook[248320,256]` + `successor_codebook[248320,256]` = `127.14M` params):**
  - Per `#13`, these run **after** `lm_head` + top-16 selection (only `16` successor rows + `1` predecessor row = **8.5 KB/draft token**!).
  - **`successor_codebook` has 5,060 exact-zero rows** (handled via zero-scale guard!).
  - Measured on 128 real token queries:
    - `HVX_Q8_G64` (`65.6 MB × 2 = 131.2 MB`): `44.54 dB`, `top1 = 96.9%`, **`top1_in_16 = 100.0%`**, **`recall@16 = 98.73%`** *(RECOMMENDED — store in RAM or stream on-demand via UFS `O_DIRECT` at 0 MB RAM!)*
    - `HVX_W4_G64` (`33.8 MB × 2 = 67.6 MB`): `20.52 dB`, `top1 = 79.7%`, `top1_in_16 = 100.0%`, `recall@16 = 85.79%`.
- **Total active DFlash2 DRAM footprint:** **`~144 MB`** (if codebooks on UFS `O_DIRECT`) or **`~275 MB`** (all resident with `Q8_G64` codebooks) — down from `790 MB` BF16!

---

## 8. Colab A100 Calibration & Quality Gate Protocol

See [colab_quantize_qwen4_hvx.py](../hw_quant/colab_quantize_qwen4_hvx.py):
1. Stream `Qwen/Qwen4-35B-A3B` BF16 shard-by-shard (zero double-quantization, peak disk `< 35 GB`).
2. Stream `gostar77/qwen4-35b-a3b-hessians` per-layer trunk Grams + per-expert `512×512` `ffn_down_exps` Grams (2.44M real tokens across WildChat, OpenCodeReasoning, Magicoder, SWE-agent, OpenR1-Math, OpenThoughts, tool-calls, Wikipedia 15 langs, Aya), supplemented with `unsloth/imatrix_unsloth.gguf_file` for `hc_*`, `ple_*`, `indexer`, and 35 low-count experts.
3. Run fast **Component KL Ablations** before locking the full pack:
   - `hyper_conn` (`hc_*_down/up`): `HVX_W4_G64 (D·FWHT-64)` vs `HVX_W6_G64` vs `HVX_Q8_G64`
   - `output.weight` (`lm_head`): `HVX_W4_G64 (FWHT-64+GPTQ)` vs `HVX_W6_G64` vs `Q6_K`
   - `deltanet attn_qkv_gate`: `HVX_W4_G64` vs `HVX_W3_G64` (GPTQ reached `28.20 dB`!)
4. Run full end-to-end **PPL + Mean/Median/p99 KL + Top-1 agreement** vs BF16 (and vs `GSQ-RCO IQ3_XXS`) on held-out real multi-domain text (WikiText-2 + C/Python code + GSM8K/MATH) + **`DFlash2` `W4_G64` acceptance length `AL`**.
5. **Hard Stop Gate:** Do NOT ship any profile with mean WikiText-2 KLD `> 0.12`, sure-word flip `> 2%`, `Divergence-300@32` loop regression, or degraded coherence on math/code reasoning prompts.

---

## 9. Diamond v1–v3, Prior MoE Plan & Hexagon v81 HMX Synthesis (`#17`, `#19`, `#20`)

Every applicable technique from the user's prior `midhatn/voltasm` (`DIAMOND_V1_TO_V3_MANUAL.md`, PRs `#53–#58`) and `qwen38_flash_next_v100_quant_plan.md` was empirically evaluated on **real `Qwen4-35B-A3B` weights** (`hw_quant/scripts/audit_diamond_upgrades.py`):

| Technique | Measured Result on Real `Qwen4-35B-A3B` | Decision |
|---|---|---|
| **Diamond v2 `2^b` FP16 scale-shift** (`128/64/16/8/4`) | `blk.0.hc_attn_up` subnormals `2 → 0`; `DFlash2 successor_codebook` subnormals **`22,054 → 3,607 (−83.6%)`**, full underflows **`1,353 → 193 (−85.7%)`**, `0` overflows (`max = 1.698` vs `65504`). | **ADOPTED** (default ON via `scale_exp_bias` = `+7/+6/+4/+3/+2`, `0 B` / `0` ops!) |
| **0-ULP FP16 magic-bias register unpack** | Exhaustively verified `0.0e+00` error across all `348` codes (`Q8/W6/W4/W3/W2`: `0x4800/-9h`, `0x4C01/-17h`, `0x5401/-65h`, `0x5801/-129h`, `0x5C01/-257h`). | **ADOPTED** (feeds Deep-HMX `.hf` & Adreno 840v2 OpenCL with zero `I2F`!) |
| **`ScaleAuditStats` fail-closed gate** | Tracks `total/zero/subnormal/nan_or_inf/nz_min/nz_max`; aborts on `NaN`/`Inf`/`|s| >= 65520`. | **ADOPTED** (in `hvx_quant_ref.h` + `colab_quantize_qwen4_hvx.py`) |
| **Diamond v1 `FP6-E2M3` vs uniform `W6_G64` (`6.25 bpw`)** | Raw (unrotated): `FP6` wins `+1.96..+2.72 dB`. **After `FWHT-64`:** uniform **`W6_G64` beats `FP6-E2M3` by `+0.58..+0.91 dB`** (`32.61–32.94` vs `32.04 dB`) AND runs on integer `vrmpy`! | **KEEP uniform `W6_G64`** (when `FWHT-64` is on!) |
| **Lossless multilingual 1-bit `FWHT-64` `lm_head` shortlist** (`voltasm` `#53/#54`) | Bit 3 of mid-riser `W4_G64` (`q >= 8`) **IS `sign(W_rot)`** (`0 B` disk, `60.6 MiB` RAM + `485 KB` FP16 row norms!). Proxy real-row test: `top-1024` (`0.4%` vocab) gets **`100%` top-1, `90.1%` recall@16** (`top-2048`: `93.4%`). | **ADOPTED** as opt-in `--frspec 1bit` (cuts draft `lm_head` reads **4.2×–6.5×** losslessly for BOTH Dec 7 `MTP` and `DFlash2`!) |
| **Diamond v3 zero-training Hybrid Splice** | Splice Colab `HVX_W4_G64 + FWHT-64 + GPTQ` dense spine (~90s build, 2 shards!) onto ISTA-DASLab's 100.2%-recovery `GSQ-RCO IQ3_XXS` routed experts (`2,292 → 1,680 MB/tok` = **`1.36×`** faster decode, zero GSQ retraining cost!). | **ADOPTED** as immediate zero-risk fast-path alongside full `Q4-RM11-HVX`! |
| **4-layer rare-expert calibration defense** (`#19`) | `nrows >= 2048`: `λ=0.01` full-Gram GPTQ; `512 <= nrows < 2048`: progressive ridge shrinkage toward `diag(H)` (`λ→0.10`); `< 512`: fall back to layer-pooled Gram / `SINQ` / FWHT+RTN. | **ADOPTED** in `colab_quantize_qwen4_hvx.py` |
| **Hexagon v81 native HMX `.ub/.b` (INT8), `.n` (INT4), `.f8` (FP8)** | Mid-riser `W4/W3/W2` unpacks directly to signed odd `int8` (`[-15..15]`, `[-7..7]`, `[-3..3]`) for native `activation.ub:deep` × `weight.b:deep` HMX (`#16`, `HEXAGON_V81_HMX_NOTES.md`), AND `Q4_QMODE_TWOS_COMP` (`[-8..7]`) supports native `weight.n[:2x]` if `hw-gate` proves net speedup! | **COMPATIBLE** (pending `hw-gate` silicon measurement) |
| **Cross-provider `hyper_conn` sensitivity** | Qwen FP8 (`BF16`), GSQ-RCO (`Q8_0`), Unsloth (`Q8_0`), Radiance IQ5R (`BF16`) all protect `hc_*_down/up` ≥ 8-bit. | **Safe default `Q8_G64`** (`A_cons`/`B_safe`); `W4_G64` (`D·FWHT-64`) strictly gated by Colab KL! |
| **`K8V4` KV cache + `20 KiB` `kv_v_center` sidecar** | `g=64` cleanly separates `RoPE[0..63]` from `NoPE[64..255]`. Never drop `K` to 4-bit (`NO-GO` graveyard!). | **RECOMMENDED** companion (`64K` ctx in `~532 MB` for 10 QSA layers) |
| **`HEXAGON_Tools 21.0.04` `qf32` branch PHI bug (`#20`)** | Convert `qf32 → sf` before any branch inside `hvx_fwht_v81.S`! | **FLAGGED** to `@dsp-kernels` |
| **Clean-room License Discipline** | `Qwen/Qwen4-35B-A3B` is **Apache-2.0** (verified vs `Qwen3.8-Flash-Next`'s Qwen Community 1.0). Zero `GPL-3.0` (`QTIP`/`QuIP#`) or `CC-BY-NC-4.0` (`SpinQuant`) code. | **VERIFIED** (100% clean-room Apache-2.0) |

### Verified Local Artifacts (`hw_quant/out/`)
- `expert_freq_40x256.q4p` (`123,136 B`, `"Q4PR"` v1 header verified by `tests/q4_format_verifier.py`; 121.9M real Unsloth activations, 380,928 tokens)
- `dflash2_hvx_w4q8.q4d` (`275,714,048 B`, **`"Q4DF"` v1.0** — 4,096 B header w/ IEEE CRC32, `q4_scale_audit_t` @ 504, `Q4_DF_TAP_BLOCK_INPUT=1`, `Q4_DF_FLAG_CODEBOOK_ODIRECT`, `scale_exp_bias=+7`, 81/81 tensors CRC32 verified by BOTH C11 `validate_q4_container.exe` AND `tests/q4_format_verifier.py`; min `W4=20.51 dB`, min `Q8=44.53 dB`, SHA-256 `426ebd6102886085...`) *(legacy `dflash2_hvx_w4q8.q4d.bin` retained temporarily during `#43` staging)*
- `test_hvx_codec.exe` & `validate_q4_container.exe` (strict `-std=c11 -O3 -Wall -Wextra -Werror -pedantic` against `#31` `include/q4_format.h`, all 17 `_Static_assert` `sizeof`/`offsetof` checks PASS)

---

## 10. v1.2 Sync (`#31` ABI Freeze, Uniform `bias=+7`, `#41` 1M Context, `#42` Intelligence-First Profiles)

1. **`#31` ABI Sync:** `Q4_LAYOUT_HVX_TILE32 = 5`, `Q4_SWZ_HVX_TILE32 = 5`, `Q4_FWHT_SEED_CANONICAL = 0x5134524D`, `Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534ULL`, `Q4_FWHT_SIGN_HI = 0x6A953C5AC356995AULL`, `Q4_TID_LM_HEAD_1BIT = 6`, `Q4_TID_LM_HEAD_RNORM = 7`, `Q4_TID_KV_V_CENTER = 50`, and `q4_scale_audit_t` (`32 B` @ 880 in `q4_rm_header_t`, @ 504 in `q4_dflash2_header_t`) are all frozen in `include/q4_format.h`.
2. **Uniform `scale_exp_bias = +7` (`128×`):** Resolves the single-field `q4_expert_desc_t.scale_exp_bias` unambiguously across mixed `(gate_qtype, down_qtype)` experts with ZERO ABI changes, matches `q4_format.h`'s `(0, +7, +8)` doc comment, shares **one** FP16 magic-bias OR-mask (`0x4801` for `W2..W6`, `0x4800` for `Q8`; sub constants `0xC804 / 0xC808 / 0xC810 / 0xC840 / 0xC880` — exhaustively verified **0-ULP in binary16** across all 348 codes!), and cuts `DFlash2 successor_codebook` subnormals by **−83.5%** (`20,701 → 3,414`, `0` overflows, `max = 1.071 << 65504`).
3. **Critical HF→`.q4rm` Normalization & `gostar77` Gram Alignment:**
   - Empirically verified `gostar77/qwen4-35b-a3b-hessians` `blk.0.ssm_out.input.safetensors` (`4096×4096`) is in **HF grouped V-head order** (`r = 0.99835` vs `0.12865` tiled against Unsloth GGUF imatrix!). `colab_quantize_qwen4_hvx.py` reorders **all 8 GDN V-head tensors AND `H_ssm_out`** to GGUF tiled order (`[16,2,*] → [2,16,*]`, `vh & 15`, `Q4_MODEL_FLAG_GDN_PAIR_GROUPED = 0`).
   - Folds `(1 + w)` into Gemma RMSNorms **except `linear_attn.norm.weight`** (plain `w`); negates `A_log → -exp(A_log)`; splits `indexer.index_qk_proj [640,2048]` into `Q[512]` + `K[128]`; filters `model.visual.*` and asserts `ple_embedding` 64-bit hash tensors match `q4_format.h`.
   - Sets `max_position_embd = 1,048,576` (`#41` full native 1M ctx) and embeds calibrated **`20 KiB` `K8V4` `kv_v_center`** (`Q4_TID_KV_V_CENTER = 50`, `[10, 512]` F32 from real BF16 eval tokens).
4. **VTCM-Safe Expert Outlier Cap:** `W6`/`Q8` outlier promotion is restricted to `down_proj`, guaranteeing **`max_expert_bytes <= 2,144 KiB <= 2,176 KiB`** (double-buffered DSP VTCM ping-pong slot!).
5. **Intelligence-First Colab A100 Profile Suite (`#42`, amortized in ONE single streaming pass):**

| Profile | Role | Dense+LM | Experts | Trunk Size (`GB` / `GiB`) | Avg Exp BPW | `W2` Experts | `MaxExp` | Cached (8.5 GiB) | Static Hit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`W4_max`** ★1 | Near-lossless BF16 | `2.221 G` (`lm=Q8, hc=Q8, shexp=Q8, ao=Q8, q/gdn=W6`) | `17.180 G` (`10,240 W4` gu; `10,112 W4 + 128 Q8` dn) | **`19.40 GB`** (`18.07 GiB`) | `4.267` | **0** *(0 W3!)* | `2,144 KiB` | `3,804` | `63.9%` |
| **`A_iq`** ★2 | High-IQ sweet spot (`≈ IQ3_XXS` size, 0 `vgather`) | `1.763 G` (`lm=W6, hc=Q8, shexp=W6, ao=W6, q/gdn=W4`) | `13.350 G` (`9,701 W3 + 539 W4` gu; `9,317 W3 + 917 W4 + 6 W6` dn) | **`15.11 GB`** (`14.08 GiB`) | `3.316` | **0** | `1,888 KiB` | `5,180` | `76.3%` |
| **`B_safe`** | Secondary speed ref | `1.714 G` (`lm=W6, hc=Q8, shexp=W4, ao=W6, q/gdn=W4`) | `10.470 G` (`W2/W3/W4/W6` knapsack) | `12.18 GB` (`11.35 GiB`) | `2.600` | `7,305` gu / `6,110` dn | `1,632 KiB` | `6,266` | `84.4%` |
| *Sidecars* | Instant zero-recalib splice | `lm_head_w6.q4sc` (`397 MB`), `lm_head_w4.q4sc` (`270 MB`), `hc_w4.q4sc` (`178 MB`) | — | — | — | — | — | — | — |

---

## 11. Final Measured True-BF16 Evaluation & Assembled Deliverables (v1.0 Complete)

Executed single-pass streaming calibration + lockstep FP32 evaluation against exact `Qwen/Qwen4-35B-A3B` BF16 (**exact BF16 Engram active** from `engram_bf16.q4e`, **4,096 held-out tokens** = `16 × 256` across `wikitext2: 8`, `code: 2`, `math: 2`, `multilingual: 2`, `general: 2`) on dual `Tesla V100-SXM2-16GB` in **65.5 min** (`0` errors, full-correlated `globalH` GPTQ scale refit on dense + `lm_head`, 254–256/256 per-expert `512×512` `ffn_down_exps` Grams).

### 11.1 End-to-End True-BF16 Quality Table (`hw_quant/out/eval_report.json`)

Hard quality stop gates: `mean KLD <= 0.12`, `sure-word flip (p >= 0.90) <= 2.0%`, `quant_induced_loops == 0` *(raw teacher-forced argmax 8-gram scan gives `repetition_loops = 1` on all 3 profiles, matching **exact BF16 itself** on `seq[8]` code boilerplate `4×` → `0` quant-induced loops)*.

| Profile | Total File (`.q4rm` incl. embed+MTP) | Dense / LM / Experts / MTP / Embed | `max_exp` | `L39 cos` | BF16 PPL | Quant PPL (Δln) | Mean KLD | Med / p99 KLD | Top-1 | Top-5 | Sure Flip | Gate |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`W4_max` ★1** | **21,142,601,728 B** (`21.14 GB` / `19.69 GiB`) | `1896.8 / 588.5 / 17179.9 / 458.8 / 1017.1 MB` | `2,144 KiB` | `0.98026` | `7.9848` | **`8.1490`** (`+2.04%`) | **`0.06774`** | `0.01894 / 0.8006` | **`90.48%`** | **`99.41%`** | **`0.35%`** (`5/1437`) | **PASS** |
| **`A_iq` ★2** | **16,613,146,624 B** (`16.61 GB` / `15.47 GiB`) | `1324.2 / 461.4 / 13350.1 / 458.8 / 1017.1 MB` | `1,888 KiB` | `0.95816` | `7.9848` | `8.5254` (`+6.55%`) | `0.15994` | `0.05002 / 1.8879` | `85.42%` | `98.49%` | `1.32%` (`19/1437`) | **FAIL** *(>0.12)* |
| **`B_safe`** | **13,661,798,400 B** (`13.66 GB` / `12.72 GiB`) | `1252.9 / 461.4 / 10470.0 / 458.8 / 1017.1 MB` | `1,632 KiB` | `0.92416` | `7.9848` | `8.8597` (`+10.40%`) | `0.29768` | `0.09697 / 3.4772` | `79.91%` | `97.05%` | `1.60%` (`23/1437`) | **FAIL** *(>0.12)* |

- **Per-domain Mean KLD (Top-1, Sure-Flips):**
  - `code` (`512` tok): `W4_max` **`0.01902`** (`96.68%`, `0/383`, `100%` top-5) | `A_iq` `0.04364` (`94.92%`, `0/383`) | `B_safe` `0.06916` (`93.16%`, `0/383`)
  - `math` (`512` tok): `W4_max` **`0.02777`** (`95.70%`, `0/275`) | `A_iq` `0.05769` (`93.55%`, `0/275`, PPL `−0.34%`) | `B_safe` `0.13997` (`88.28%`, `1/275`)
  - `general` (`512` tok): `W4_max` **`0.06089`** (`89.45%`, `0/143`) | `A_iq` `0.12649` (`83.01%`, `0/143`) | `B_safe` `0.25544` (`75.78%`, `0/143`)
  - `wikitext2` (`2,048` tok): `W4_max` **`0.08053`** (`88.43%`, `1/440`) | `A_iq` `0.20245` (`82.37%`, `13/440`) | `B_safe` `0.36406` (`76.66%`, `18/440`)
  - `multilingual` (`512` tok): `W4_max` **`0.11214`** (`88.28%`, `4/196`) | `A_iq` `0.24185` (`82.42%`, `6/196`) | `B_safe` `0.46065` (`75.39%`, `4/196`)
- **Optional `W4_max` + `sidecar_lm_head_w6.q4sc` splice (`−127 MB` active head):** Mean KLD = `0.06834` (`ΔKLD = +0.000599` vs `Q8_G64`), Top-1 = `90.23%`, Sure-flip = `0.35%`.
- **Isolated `lm_head` (real BF16 `x_final`):** `Q8_G64` `KLD=0.000034` (`99.73%`), `W6_G64` `0.000532` (`98.75%`), `W4_G64` `0.008449` (`94.36%`), all `0.000%` sure-flip (`0/1437`).
- **1-bit `FWHT-64` `lm_head` shortlist (`n=512` real BF16 `x_final`):** `top-256` `R@1=91.80%`, `top-512` `95.12%`, `top-1024` **`96.48%`** (`R@16=88.16%`), `top-2048` **`98.05%`** (`92.54%`), `top-4096` **`98.44%`** (`95.36%`). *(Note: below strict `99.0%` lossless `top-1024` threshold → use `top-2048`/`4096` for draft shortlist or opt-in `--frspec 1bit` only!)*
- **`K8V4` `kv_v_center.f32`:** `20,480 B` (`[10, 512]` F32 across all 10 QSA layers), `max|mu| = 2.8689` (embedded via `Q4_TID_KV_V_CENTER = 50`).

### 11.2 `DFlash2` Real-Tap Speculative Parity (`dflash2_hvx_w4q8.q4d`, `275.7 MB` vs `790.3 MB` BF16)

Evaluated over `14` real WikiText-2 held-out anchor blocks (`pos=32..240`, `ndraft=7`, exact block-input taps `[L20, L24, L28, L32, L36]`, shared `Q8_G64` head proxy):
- **BF16 DFlash2 ref (BF16 taps):** `AL(GT) = 1.714` | `AL(target-greedy) = 2.000`
- **`Q4DF` + `bf16` taps (`Q8`):** `cos=0.98975`, `KLD=0.0417`, `top1=84.7%`, `sel=71.4%`, **`AL(GT)=1.714 (100.0%)`**, **`AL(greedy)=2.000 (100.0%)`**
- **`Q4DF` + `W4_max` taps (`Q8`):** `cos=0.98527`, `KLD=0.0711`, `top1=76.5%`, `sel=66.3%`, **`AL(GT)=1.786 (104.2%)`**, **`AL(greedy)=2.000 (100.0%)`**
- **`Q4DF` + `W4_max` taps (`W6`):** `cos=0.98515`, `KLD=0.0719`, `top1=75.5%`, `sel=66.3%`, **`AL(GT)=1.786 (104.2%)`**, **`AL(greedy)=2.000 (100.0%)`**
- **`Q4DF` + `A_iq` taps (`W6`):** `cos=0.97608`, `KLD=0.1521`, `top1=71.4%`, `sel=55.1%`, **`AL(GT)=1.786 (104.2%)`**, **`AL(greedy)=2.000 (100.0%)`**
- **`Q4DF` + `B_safe` taps (`W6`):** `cos=0.96103`, `KLD=0.2867`, `top1=63.3%`, `sel=50.0%`, **`AL(GT)=1.714 (100.0%)`**, **`AL(greedy)=2.000 (100.0%)`**

### 11.3 Verification & SHA-256 Checksums (`hw_quant/out/SHA256SUMS.txt`)

- **`validate_q4_container.exe` (17/17 C11 `_Static_assert` checks):** **PASS** on all 3 `.q4rm` (`tensors=943, experts=10496, ctx=1048576, CRC32 OK, audit(nan=0, inf=0, sub=0, zero=0)` — **zero subnormal scales across all 35B parameters!**).
- **`tests/q4_format_verifier.py`:** **PASS** on `W4_max`, `A_iq`, `B_safe`, `dflash2_hvx_w4q8.q4d` (`81` tensors, `min_cos=1.0`), and `expert_freq_40x256.q4p`.
- **C11 `hvx_quant_ref.h` `TILE32` spot-check (`120` real tiles across `Q8/W6/W4/W3/W2`):** `max_diff = 0.0e+00`, `u32_diff = 0`, `non_finite = 0`.
- **Clean-room HF staging bundle (`hw_quant/hf_stage/{LICENSE,NOTICE,README.md,eval_report.json,SHA256SUMS.txt}`):** `0` hygiene leaks; held pending `@verifier` approval before publishing to `MidhatN/Qwen4-35B-A3B-HexagonV81`.

| File | Bytes | SHA-256 |
|---|---:|---|
| `qwen4_rm11_W4_max.q4rm` | `21,142,601,728` | `aee4c8dfd8d094093952ce61a8b28889637dfa53f8636c78c7b1bc772a62defd` |
| `qwen4_rm11_A_iq.q4rm` | `16,613,146,624` | `507a7fd9173e291e333b8d4cc8605cb2003f6d80e8450bad48c6855379b6287b` |
| `qwen4_rm11_B_safe.q4rm` | `13,661,798,400` | `5cf64c5f71feca0bf5ef127d714f044e774ecbd230cffc4df948969049a4444d` |
| `dflash2_hvx_w4q8.q4d` | `275,714,048` | `426ebd610288608533b07dbcfa9aa88aae88de690a2c749ae255742bb4343e47` |
| `expert_freq_40x256.q4p` | `123,136` | `80dc8e1d7aab400a3baff0fe03dbc51186e05a4a51f742b17dac24a3361b5e2d` |
| `kv_v_center.f32` | `20,480` | `771b3508450fa81d074925a023cc25b62dece3d87bbd241c584d5e3ba624b7b6` |
| `sidecar_lm_head_w6.q4sc` | `397,312,000` | `c6abb8a128934acf299a49874aab006d3eb28383f5d5bea43cd8963fc6d2bb90` |
| `sidecar_lm_head_w4.q4sc` | `270,172,160` | `27dae43d0627f73f525a602042c7a7153e616716260bfbb4ccb0cfff6916fce9` |
| `sidecar_hc_w4.q4sc` | `180,486,144` | `3e83b14bf1828fb71d4250a0d3d6320de2dfd2fe99c7053cfafca5d2a0b829cd` |
| `eval_report.json` | `31,934` | `1b897ad01d043f0dc92d726358e8ddc7f3666e5947744f2998ec4928085e7665` |

### 11.4 Negative Results & Optional Harmony v2 Roadmap (`0` ABI Break)
- **Rejected `diag`/`blk64` per-group scale refit:** regressed `−0.31..−4.93 dB` vs correlated `globalH` (`+0.06..+0.27 dB`, 12/12 wins).
- **LPBQ scale ratios (`s_max/s_min`):** `blk.0.mlp_hc_down` `med=7.33 (p95=11.96)`, `blk.0.ssm_out` `med=4.37 (p95=10.64)` — confirms keeping `Q8_G64` + direct FP16 biased scales (`+7`).
- **v2 zero-ABI-break improvement levers (per `#113` audit of v1):** (1) apply batched `globalH` scale refit to all 32.21B routed experts (not only dense + `lm_head`); (2) replace pooled `H_gu` with router-conditioned `g_{t,e}^2`-weighted per-expert `H_gu^{(e)}` (targets the `5.9×` multilingual KLD gap `0.1121` vs `code 0.0190`); (3) add asymmetric cross-layer `QEP`/`Qronos` compensation across `L12–L24` + permissive calibration sources.



