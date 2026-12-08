---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
license: apache-2.0
language:
  - en
  - zh
  - multilingual
pipeline_tag: text-generation
library_name: harmony
tags:
  - qwen4
  - moe
  - hexagon-v81
  - snapdragon
  - sm8850
  - npu
  - harmony
  - gptq
  - fwht
  - tile32
  - speculative-decoding
  - dflash2
  - mtp
  - engram
  - edge-ai
---

# Qwen4-35B-A3B-HexagonV81

**Hardware-native, zero-LUT planar quantizations of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (including the December 7, 2026 `blk.40` MTP layer) and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), co-designed specifically for Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon v81 cDSP + Oryon Gen 3 CPU + UFS 4.1 `O_DIRECT`) and the Harmony bare-metal C11 / VLIW assembly engine.**

- **License:** [Apache-2.0](./LICENSE) (see [NOTICE](./NOTICE) for full upstream attribution; strictly clean-room from BF16 weights with zero double quantization and zero GPL/CC-BY-NC code).
- **Zero Inner-Loop LUTs:** Built in **`Q4_LAYOUT_HVX_TILE32`** (`q4_format.h` v1.0) — self-contained 32-row, 128-byte chunked planar bitplanes (`W2`, `W3`, `W4`, `W6`, `Q8` at group size `G=64`) shared **zero-copy** between Hexagon v81 HVX (`vrmpy.ub.b`), Deep-HMX FP16 prefill (`27.41 TFLOPS`), and ARM64 Oryon NEON (`vdotq_s32`) with **zero weight transposition**.
- **Per-Expert Mixed Precision:** Unlike layer-uniform GGUF quantization, `.q4rm` v1 assigns independent `(gate_qtype, up_qtype, down_qtype)` to each of the `40 × 256 = 10,240` routed experts based on calibrated Hessian energy and routing frequency, with every expert record **4,096-byte aligned** for single-call UFS 4.1 `O_DIRECT` streaming.
- **0 MB RAM Engram (`engram_bf16.q4e`):** Preserves the full 20.48B-parameter (`160,003,584 × 128`) BF16 n-gram Per-Layer Embedding table losslessly on UFS 4.1 storage (4 KiB page-aligned at offset `4096`), reading 16 rows per token in **`~0.12 ms`** at QD16 (`528.9 MB/s`).

---

## Why Not Standard Codebook Quantization (`IQ2`/`IQ3`) on Hexagon v81?

On live Snapdragon 8 Elite Gen 5 (`SM8850`, Redmagic 11 Pro `NX809J`, Android 16, `8× 128B HVX`, `8.00 MiB VTCM`, `2,112 MHz` core), HVX `vgather` LUT lookups share the VTCM crossbar and saturate **3.3×–4.5× slower than LPDDR5X DMA bandwidth**:

| Dequant / Unpack Kernel (8T VTCM, Live SM8850) | Output BW | Effective Compressed Input BW | Cost (`pcyc / 256 wt`) | vs. `uDMA srcbypass=1` (`75.36 GB/s`) |
| :--- | ---: | ---: | ---: | :--- |
| `vgather.h + XOR + vmpy.hf` (IQ codebook style) | `86.6 GB/s` | **`16.6 GB/s`** | `10.79` | **4.5× ALU/crossbar bottlenecked** |
| `vgather.w` (IQ codebook 256×8B LUT) | `59.2 GB/s` | **`22.7 GB/s`** | `7.88` | **3.3× ALU/crossbar bottlenecked** |
| Planar zero-LUT **`HVX_W3_G64` (`2b+1b → i8`)** | `401.6 GB/s` | **`163.1 GB/s`** | `1.16` | **2.2× faster than DDR (hidden!)** |
| Planar zero-LUT **`HVX_W4_G64` (`4b → i8`)** | `602.4 GB/s` | **`320.0 GB/s`** | `0.77` | **4.2× faster than DDR (hidden!)** |
| Planar zero-LUT **`HVX_W4_G64` (`4b → FP16`)** | `284.0 GB/s` | **`75.4 GB/s`** | `3.29` | Matches DDR peak |

Eliminating `vgather` shifts decode back to the **`75.36 GB/s`** hardware `uDMA srcbypass=1` roofline while reading the **exact same bytes** on Oryon ARM64 NEON (`vdotq_s32`) for warm Tier-2 RAM experts (eliminating the `3×` DRAM copy amplification imposed by Hexagon's `3.50 GiB` simultaneous 32-bit DSP VA limit).

---

## Available Files & Profiles

> **Note:** Cells marked `TBD` will be populated directly from `eval_report.json` and on-device SHA-256 verification once the final quantization pass finishes.

| File | Format / Profile | Protected Dense & `lm_head` | Routed Expert Mix (`10,240` experts) | Target Role | Size (Bytes) | SHA-256 |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| `qwen4_hvx_w4max.q4rm` | **`W4_max`** ★ Quality | All dense + GDN + QSA + `hc_*` + `shexp` + `lm_head` at **`Q8_G64`** + 1-bit FWHT shortlist | `10,240 W4` gate/up; `10,112 W4 + 128 Q8` down (`0 W2`, `0 W3`, max `2,144 KiB/exp`) | Highest accuracy (~19.66 GB trunk) | `TBD` | `TBD` |
| `qwen4_hvx_aiq.q4rm` | **`A_iq`** ★ Balanced | High-precision dense + late `blk.24..39` `ssm_out` at **`W6_G64`** + protected `lm_head` + 1-bit shortlist | Per-expert `W3 / W4 / W6` (**`0 W2`**, max `1,888 KiB/exp`) | Best quality / size (~15.14 GB trunk) | `TBD` | `TBD` |
| `qwen4_hvx_bsafe.q4rm` | **`B_safe`** ★ Speed (16 GB) | Protected `hc=Q8`, `attn_output=W6`, `lm_head=W6` + 63.6 MB 1-bit shortlist | Per-expert Pareto `W2 / W3 / W4` (~`2.60 bpw` avg) | Peak cache hit on 16 GB phones (~12.14 GB trunk) | `TBD` | `TBD` |
| `dflash2_hvx_w4q8.q4d` | **DFlash2 Drafter** | 5-layer transformer + projections at `HVX_W4_G64` (`143.37 MB`) | `predecessor` & `successor` rank-256 codebooks at `HVX_Q8_G64` (`131.11 MB`, 4 KiB aligned) | Parallel 7-token draft / 8-token verify | `275,714,048` | `426ebd610288608533b07dbcfa9aa88aae88de690a2c749ae255742bb4343e47` |
| `tokenizer.q4t` | **Binary Tokenizer** | `248,320` tokens, `247,587` BPE merges, special tokens (`<\|MASK\|>=248077`) | — | Zero-dependency C11 tokenizer | `TBD` | `TBD` |
| `expert_freq_40x256.q4p` | **Routing Profile** | `40 × 256` calibrated activation counts (`Q4PR` v1) | — | Hot Tier-1/Tier-2 cache pre-warming | `123,136` | `TBD` |
| `eval_report.json` | **Verification Report** | Real BF16 KLD, WikiText-2 PPL, layer cosines, `ScaleAuditStats` | — | Full reproducibility audit | `TBD` | `TBD` |

### External BF16 Engram Table (Optional 0-RAM Pack)
To preserve exact BF16 Engram (`160,003,584 × 128` rows, `40,960,917,504 B` payload) without duplicating 41 GB on Hugging Face, build `engram_bf16.q4e` (`40,960,921,600 B`) locally from the official `Qwen/Qwen4-35B-A3B` BF16 checkpoint by prepending the 4,096-byte `Q4EN` header (fixing GGUF's unaligned 192-byte offset so every 256 B row lies strictly within a single 4 KiB `O_DIRECT` page: 16 rows/page, zero page straddles).

---

## Model Architecture Summary (`Qwen4-35B-A3B`)

- **40 Trunk Layers (`H = 2048`):** 30 Gated DeltaNet linear-attention layers (`16` K heads, `32` V heads tiled `v_h % 16`, `d = 128`, `conv1d k = 4`, **`sigmoid(z)`** output gate) interleaved 3:1 with 10 Qwen Sparse Attention (QSA) layers (`L ∈ {3,7,11,15,19,23,27,31,35,39}`, `16` Q / `2` KV heads, `d = 256`, partial IMRoPE `64` dims `[11,11,10,0]`, `theta = 1e7`, `R = 4` block indexer selecting `top_k = 2048` tokens).
- **4-Stream Hyper-Connections (`GatedResidual`, `hc_count = 4`, `hc_lowrank = 256`):** Low-rank residual projection (`silu(down / 4)`) + dynamic injection gate (`2 * sigmoid(inject / 4)`). Not Sinkhorn mHC.
- **Layer-1 Engram / PLE (`blk.1` only):** `2`-gram and `3`-gram hashed embeddings (`16` heads × `128` dims = `2048`, 16 primes `10,000,019..10,000,339`, exact 64-bit odd multipliers `[23703573157769, 20109073645365, 8052911324071]`, EOS `248044` window reset), signed-sqrt gate, dilated depthwise causal `conv1d` (`kernel = 4`, **`dilation = 3` → `state_len = 9`**).
- **MoE FFN:** `256` routed experts (`top-8`, `I = 512`, SwiGLU) + `1` sigmoid-gated shared expert (`I = 512`).
- **December 7, 2026 Native MTP (`blk.40`):** Single QSA + MoE layer (`nextn.eh_proj [4096, 2048]` shared per stream; flat `8192`-dim `nextn.hnorm`).
- **DFlash2 Speculative Drafter (`395,158,784` params):** 5 sliding-window-2048 layers (`16` Q / `2` KV heads, `d = 128`, full NeoX RoPE `theta = 1e7`, `block-input` target taps from layers **`[20, 24, 28, 32, 36]`**, grouped dynamic 2-tap conv `G = 16`, and rank-256 trilinear Markov `CandidateSelector` reranking `top_k = 16` outputs after `lm_head`).

---

## Quantization Methodology (`Q4-RM11-HVX`)

1. **Direct BF16 Source (No Double Quantization):** All tensors are quantized directly from official BF16 `Qwen/Qwen4-35B-A3B` weights with folded RMSNorm gammas (`1 + w` pre-applied) and pre-negated `ssm_a`.
2. **Block-64 Fast Walsh-Hadamard Transform (`FWHT-64`):**
   - Orthonormal Sylvester Hadamard matrix $H_{64} / 8$ (exact power-of-two scale `0.125`, zero irrational rounding; beats `FWHT-128` by `+0.01..+0.14 dB` at `G=64` and fits two independent blocks per 128B HVX register).
   - Balanced Rademacher sign mask (`Q4_FWHT_SEED_CANONICAL = 0x5134524D`, `Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534ULL`, `popcount = 32`) eliminates Hadamard DC pile-up on `hc_*_up` (`+0.43` to `+0.93 dB`).
3. **2.44M-Token Full-Gram GPTQ + Correlated Scale Refit:**
   - Uses full `K × K` BF16 Gram matrices (`H = X^T X`) from [`gostar77/qwen4-35b-a3b-hessians`](https://huggingface.co/gostar77/qwen4-35b-a3b-hessians) captured with BF16 Engram active.
   - Example real-weight Hessian-SQNR gains: `blk.0.attn_qkv_gate` `W4_G64` `23.90 → 34.04 dB` (`+10.14 dB`), `W3_G64` `15.00 → 28.20 dB` (`+13.20 dB`).
   - Exact simultaneous **full-correlated `globalH` scale refit** solving $(U^T H U)\, s = U^T H w$ with a strict per-row zero-regression guard (`+0.06..+0.27 dB`, `12/12` wins; naive per-group diagonal refit regresses `−0.31` to `−4.93 dB` and was rejected).
4. **Mid-Riser Symmetric Grids + Zero-Bias Dot Product (`G = 64`):**
   - Odd symmetric levels $w_j = d \cdot (2 q_j - C)$ where $C = 2^b - 1 \in \{3, 7, 15, 63\}$ (`W2..W6`), and signed `int8_t` for `Q8_G64`.
   - Algebraic dot-product identity avoids subtracting `C` inside inner loops on both HVX (`vrmpy.ub.b`) and ARM64 NEON (`vdotq_s32`):
     $$\sum_{j=0}^{63} (2 q_j - C)\, a_j = 2 \sum_{j=0}^{63} q_j a_j - C \sum_{j=0}^{63} a_j$$
   - After `FWHT-64` Gaussianization, uniform mid-riser `W6_G64` beats `FP6-E2M3` by `+0.58..+0.91 dB` (`32.61–32.94` vs `32.04 dB`).
5. **Subnormal FP16 Scale Auditing (`scale_exp_bias`):**
   - Every container embeds `q4_scale_audit_t` (`NaN = 0`, `Inf = 0`, non-FTZ). Scales are boosted by `2^scale_exp_bias` (e.g., `+7` / `+8`, eliminating `83.6%` of subnormals and `85.7%` of underflows on DFlash2 `successor_codebook`, `0` trunk subnormals) and unscaled at zero extra cost during HMX `bias = mxmem2` conversion or group reduction.
6. **`Q4_LAYOUT_HVX_TILE32` Memory Layout (`.q4rm` v1, ID `5`):**
   - Self-contained 32-row, 128B-chunked planar tiles `[q_lo | (q_hi) | fp16 scales]` (`256 w`/128B for `W4`, `512 w`/128B for `W2/W3`, row-pair `hi1` feeding `1,024 w`/load).
   - Eliminates all `vshuff` permutes on 128B HVX, aligns directly to 32-row Deep-HMX crotons, keeps scales contiguous for single-descriptor `qurt_user_dma`, and requires **0 bytes of padding** on every `2048 × 512` expert matrix (`W2=288`, `W3=416`, `W4=544`, `W6=800`, `Q8=1,056 KiB` — all exact multiples of `4,096 B`).
7. **Lossless 1-Bit `FWHT-64` `lm_head` Shortlist (`--frspec 1bit`):**
   - Protects full `lm_head` at `Q8`/`W6` while adding an optional `63.6 MiB` 1-bit sign matrix (`Q4_QT_HVX_W1_SIGN`) + `485 KiB` row L2 norms for fast `top-1024` exact reranking during drafting (`100%` top-1 recall / `90.1%` recall@16 on real-row checks, cutting draft `lm_head` traffic ~`7.7×`).

---

## Verified Hardware Measurements (Redmagic 11 Pro `NX809J`, `SM8850`, Android 16)

Measured directly on real silicon (not synthetic approximations; `DCVS_v3 MAX` + `CENG_bus MAX` + `HMX_v2 EXP_MAX`, battery `25–33 °C`):

| Hardware Gate | Measured Value | Notes |
| :--- | :--- | :--- |
| Hexagon v81 Unsigned PD / VTCM | Open (`rc=0x0`) / **`8.00 MiB` contiguous** | `12` HW threads, `8× 128B HVX`, `1` HMX (`2,112 / 1,785 MHz`) |
| HMX v81 FP16 `:deep` (`K=2048` chained `2×1024`) | **`26.89–26.97 TFLOPS`** (`27.41T` acc-only) | `max_err = 0` (`0/2048` mismatches); 93.7% of peak |
| Hardware `uDMA srcbypass=1` (DDR → VTCM) | **`75.36 GB/s`** | `512/512` byte-exact, 0% HVX cycles |
| Oryon CPU `6T [2..7]` NEON `vdotq_s32` (under `CENG_bus MAX`) | **`69.72–72.98 GB/s`** solo | In-place Tier-2 `W4_G64`: `24.8–29.4 µs/exp` (`1×` DRAM!) |
| Concurrent `NPU uDMA + CPU 6T W4_G64` (Path 3) | **`70.19 GB/s`** (`58.13 + 12.05`) | Cuts full MoE `14.16 → 7.73–8.22 ms` (`1.72–1.83×` vs copy!) |
| Simultaneous 32-bit DSP VA (`fastrpc_mmap`) | **`3.50 GiB` exact** (`7 × 512 MiB`) | Solved via 3-tier cache: T1 DSP VA + T2 warm host RAM + T3 UFS |
| UFS 4.1 `O_DIRECT` (4 KiB rand / 1.18 MiB rand) | **`528.9 MB/s`** (QD16) / **`3,551.4 MB/s`** (QD8) | 16 Engram rows = `~0.12 ms`; cold expert = `341 µs` |

---

## Quality Evaluation (`eval_report.json`)

### Layer-0 Early Sanity Check (Verified on 4,096 Real Tokens vs. BF16)

| Profile | Layer-0 Hidden-State Cosine vs. BF16 |
| :--- | :---: |
| `W4_max` | **`0.99973`** |
| `A_iq` | **`0.99919`** |
| `B_safe` | **`0.99738`** |

### Full 40-Layer Evaluation vs. Official BF16 (`TBD` — pending final pass)

| Profile | WikiText-2 PPL | BF16 KL Divergence | Top-1 Agreement | Top-5 Agreement | `Divergence-300@32` | `ScaleAuditStats` (`NaN`/`Inf`/Subnormal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen4-35B-A3B` (BF16 ref) | `TBD` | `0.00000` | `100.0%` | `100.0%` | `0` | — |
| `W4_max` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `A_iq` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `B_safe` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

---

## End-to-End On-Device Benchmarks (`TBD` — pending live ABBA runs)

All end-to-end throughput numbers will be recorded via idle-hardware, thermally-preflighted, **ABBA-interleaved** runs on Redmagic 11 Pro (`NX809J`, 16 GB RAM, `O_DIRECT` cold-cache enforced):

| Profile | Spec Mode | Context | Prefill (`tok/s`) | Decode Zero-Miss (`tok/s`) | Decode End-to-End (`tok/s`) | Accept Len (AL) | Cache Hit % | Peak RSS (`GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W4_max` | `off` | `512` | `TBD` | `TBD` | `TBD` | `1.00` | `TBD` | `TBD` |
| `A_iq` | `mtp` | `512` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `B_safe` | `mtp` | `512` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `B_safe` | `dflash2` | `512` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `B_safe` | `auto` | `4096` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

---

## Quickstart (Harmony Bare-Metal Engine on Snapdragon 8 Elite Gen 5)

Download the desired `.q4rm` pack, `tokenizer.q4t`, `expert_freq_40x256.q4p`, and optionally `dflash2_hvx_w4q8.q4d` (use wired USB-C for multi-GB transfers) into a working directory on device alongside `q4-npu` and `libq4_dsp_skel.so`:

```bash
# Single-prompt CLI run (with 0-RAM BF16 Engram + Path-3 hybrid Tier-2 NEON)
ADSP_LIBRARY_PATH="$PWD" LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 \
./q4-npu \
  --model qwen4_hvx_bsafe.q4rm \
  --tokenizer tokenizer.q4t \
  --engram engram_bf16.q4e \
  --expert-profile expert_freq_40x256.q4p \
  --tier2-mode hybrid-cpu \
  --spec mtp \
  --think low \
  --prompt "Explain why planar bitplanes beat LUT gathers on Hexagon HVX."

# Offline mobile Web UI + OpenAI-compatible SSE API (http://127.0.0.1:8080)
ADSP_LIBRARY_PATH="$PWD" LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 \
./q4-npu \
  --model qwen4_hvx_bsafe.q4rm \
  --tokenizer tokenizer.q4t \
  --engram engram_bf16.q4e \
  --dflash2 dflash2_hvx_w4q8.q4d \
  --expert-profile expert_freq_40x256.q4p \
  --spec auto \
  --serve --host 127.0.0.1 --port 8080
```

> **Android 16 / Termux Note:** Avoid prepending `/vendor/lib64` globally when mixing OpenCL and FastRPC. Pass `--think` (or API field `reasoning_effort`) in `{off, low, high, xhigh}` (`default` matches the official Qwen4 chat template). Recommended defaults: temperature `0.7` (`0.6`–`1.0` for thinking), `top_p = 0.8`–`0.95`, `top_k = 20`.

---

## Container Format & Binary Integrity

All `.q4rm` / `.q4e` / `.q4d` / `.q4t` / `.q4p` files follow the immutable additive **v1.0 little-endian C11 ABI** (`header_bytes = 4096`, `magic ∈ {"Q4RM","Q4EN","Q4DF","Q4TK","Q4PR"}`, binary-identical across LP64 ARM64 and ILP32 Hexagon v81). Verify downloads before running:

```bash
sha256sum -c SHA256SUMS.txt
```

## Limitations & Scope

- **Hardware target:** Optimized specifically for Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon v81) via FastRPC unsigned PD. Standard GGUF runners (`llama.cpp`, `ollama`) cannot directly load `.q4rm` containers.
- **No blanket 2-bit variant:** An all-`W2_G64` 256-expert checkpoint still measures `10.19 GB` (`9.06 GB` experts) with `3.41×` higher MSE than `W3_G64`; `W2_G64` is used **only** selectively in `B_safe` for low-Hessian cold experts (never in `W4_max` or `A_iq`).
- **Safety:** Inherits all capabilities, biases, and safety considerations of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## Citation & Acknowledgments

Built upon [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), [`gostar77/qwen4-35b-a3b-hessians`](https://huggingface.co/gostar77/qwen4-35b-a3b-hessians), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), and [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) calibration statistics. All upstream rights remain with their respective authors under the [Apache License 2.0](./LICENSE).
