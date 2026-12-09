# Beyond-DDR Decoding & Speculative Inference Survey + Harmony v3 Extrapolation (Dec 2026)

> **Date:** 2026-12-08 | **Target:** `Qwen/Qwen4-35B-A3B` (`Apache-2.0`, 40L × 256E top-8 MoE, 30 GDN + 10 QSA + 20B Engram `PLE` at `blk.1` + native MTP `blk.40`) on **Snapdragon 8 Elite Gen 5 (`SM8850`)** / Hexagon `v81` (`2,112 MHz` cDSP, `1,785 MHz` HMX `27.41 TFLOPS` peak / `13.705` @ `50%` MFU, `8× 128 B` HVX, `8 MiB` VTCM, `16 GB` LPDDR5X, Android 16, UFS 4.1 `3,551.4 MB/s`).
> **Scope:** Live May–Dec 2026 primary-source audit (arXiv API, HuggingFace API, GitHub API) covering parallel/block-diffusion drafting, autoregressive tree/chain drafters, model-free retrieval & Jacobi/diffusion decoding, MoE speculative verification & expert budgeting, layer-ahead prefetching, exact lossless `lm_head` acceleration, and Dec 2026 speed records — culminating in **3 concrete multiplicative Harmony v3 stacks** aligned directly with [`TRI_ENGINE_QUANT_V3_DEC2026.md`](TRI_ENGINE_QUANT_V3_DEC2026.md) (`Q4-RM11-TRI`, `#206`).
> **License Rule:** Clean-room `Apache-2.0`. Any `GPL`, `AGPL`, `CC-BY-NC`, or custom/proprietary license (notably **`eagle-hq/EAGLE-4`**) is strictly **math-only reference** — zero code copy.

---

## Executive TL;DR — Can Beyond-DDR Decoding Hit 100×?

Measured `SM8850` baselines (board `#97`, `#147`, `#204`):
- **Legacy scalar C baseline (`#97`):** `0.24 tok/s` → `100×` = **`24.0 tok/s`**.
- **Harmony v2 `W4_max_v2` 1,024-tok decode (`#204`, `c11_ring_buffer_v2`):** `2.35 tok/s` (`425.5 ms/tok`: `moe_miss=147.7`, `hc=75.0`, `qsa=58.9`, `gdn=46.0`, `shared=20.7`, `dma_wait=9.9`, `lm_head=9.1 ms @ 58.9 GB/s`) → `100×` = **`235.0 tok/s`**.
- **Measured LPDDR5X fabric (`#25`, `#147`, `#204`):** Live `lm_head` proven **`58.9 GB/s`** (`86.6%` of `68.0 GB/s` nominal 40-bit `dma40` mid-band; `62.46–71.4 GB/s` measured `T1+T2` `7,142 MiB` verified `cos=1.000000000000`; solo 32b `uDMA src_bypass=1` = `75.36 GB/s`).

**Honest Physics Answer:**
1. **`100×` vs `0.24 tok/s` (`24.0 tok/s`) is beaten *without any speculation*** once two bottlenecks are cleared: (a) **zero-miss RAM residency** via `V3-Res100-IQ` (`10.06 GiB`, `2.244 bpw` `TRI_FNT_I8`, `#206`) eliminating `147.7 ms/tok` UFS misses, and (b) **uDMA-pipelined dense spine** matching `lm_head`'s already-proven `58.9 GB/s` → **`26.7 tok/s` (`111×`)** at `58.9 GB/s` (`30.7 tok/s` / `128×` at `68.0 GB/s`).
2. **Speculative decoding multiplies past the DDR wall into `43–122 tok/s` (lossless) on general/code/math:**
   - **Stack 1 (Ship-First Lossless):** `V3-Res100-IQ` + cascaded `SAM` suffix automaton → native `MTP-1/2` (`DCHAIN`, `W1_SIGN`) = **`42.8–50.4 tok/s`** (`178–210×` vs `0.24`, `18–21×` vs `2.35`) at `58.9 GB/s` (`49.2–58.0` @ `68.0 GB/s`); bursts to **`175.1–201.6 tok/s`** on repetitive code-edit/RAG (`SAM k=15`, `AL=11`).
   - **Stack 2 (Lossless Coding/Math Rocket):** Stack 1 + **`RadixArk/Qwen4-35B-A3B-Dflash2` (`k=7`) with 1-pass batched `W1_SIGN` (`94.4 MB` vs `3,671 MB` naive `7×` full head!)** + `HybridSpec` adaptive verification length = **`50.7 tok/s`** (MT-Bench `AL=3.01`), **`78.6 tok/s`** (6-bench pooled `AL=4.66`), **`89.8 tok/s`** (HumanEval `AL=4.93`), **`105.7 tok/s`** (GSM8K `AL=5.80`) at `58.9 GB/s` (**`90.5–121.7 tok/s`** @ `68.0 GB/s`!).
   - **Stack 3 (Lab Ceiling, Exact `lm_head` + Tree + Opt-In Lossy `MoE-Spec`):** Adds **exact SVD/cone-tree Cauchy-Schwarz `lm_head`** (`397 → ~85–120 MB` target read, gated by a 30-second Rule #1 singular-value pilot) + **`Arbora` `W=16` frozen-DFlash2 tree** (`+25.5%` lossless `AL`) + opt-in **`MoE-Spec` `0.7×` expert cap** *(lossy, explicitly labeled)* = **`85.9–133.7 tok/s`** @ `58.9 GB/s` (**`98.8–154.0 tok/s`** @ `68.0 GB/s`), and **`189.3–217.9 tok/s`** (`81–93×` vs `2.35`, `789–908×` vs `0.24`) on `SAM k=15` edits.
3. **`235 tok/s` (`100×` vs `2.35 tok/s`) on open-ended single-stream prose is forbidden by physics** under lossless target weights (`~2.9–3.4 GB/step` @ `68 GB/s` = `43–50 ms/step` requires `AL ≥ 10–12` tokens/step, which only occurs on verbatim copy/edit/RAG via `SAM`/`SuffixDecoding`, not novel prose).

**Top 5 Surprises Discovered in Live Dec 2026 Primary Sources:**
1. **`Piggy12/Qwen4-35B-A3B-dmtp` (`arXiv:2611.37561`, `Apache-2.0`) is CPT-only and taps DIFFERENT target layers than `RadixArk/Dflash2`:** `DMTP` taps `[0, 10, 20, 30, 39]` (`4 SWA + 1 full attn [4]`, `~359M`, `feature_source=post_next_hc_mix`, macro `AL=3.5528`), whereas `RadixArk/Dflash2` taps `[19, 23, 27, 31, 35]` (`5 SWA`, `395.2M`, pooled greedy `AL=4.664`). Harmony's `.q4d` header *must* parameterize tap layer IDs, feature source, and per-layer attention type (`llama.cpp#33879`).
2. **`HybridSpec` (`arXiv:2611.04055`, Nov 2026) proves hybrid GDN-MoE verification latency spikes `+71%` from length `4 → 16`** (`Qwen3.6-35B-A3B` + `DFlash`, vs `4–6%` on dense `Qwen3-4B`) due to GDN recurrent state recovery + MoE expert union — static `k` wastes bandwidth on hard tokens.
3. **Lean-verified MoE dedup theorem (`arXiv:2610.34440`, Oct 2026):** Expert deduplication beats per-slot reads iff unique-expert share $\bar{u}(n) < r(n) = \mathrm{BW}_{\text{dedup}} / \mathrm{BW}_{\text{slot}}$. In `llama.cpp`/MLX, $r \in [0.32, 0.75]$ delayed break-even to $n=5..8$; Hexagon `v81` `uDMA` + `Deep-HMX 64C` preserves whole-expert streaming ($r \ge 0.85$), unlocking dedup wins **even at `m=2` (`MTP-1`)**.
4. **Zero public `EAGLE-3`/`EAGLE-4` checkpoints exist for `Qwen4-35B-A3B` as of 2026-12-08**, and **`eagle-hq/EAGLE-4` carries a custom non-OSI license (`Eagle-4`, `NOASSERTION`)** — `DFlash2`, native `MTP`, and `DMTP` completely own the `Qwen4` ecosystem (`Apache-2.0`).
5. **Two Dec 2026 papers unlock frozen `DFlash2` without retraining:** **`Arbora` (`arXiv:2611.38735`)** turns DFlash2's `top-16` candidate selector into a multi-path tree (`+25.5%` lossless `AL`), and **`HeadStart` (`arXiv:2612.06227`)** overlaps next-block drafting with current-block verification (`+54` pp AR speedup on H200 — though DDR NoC sharing caps concurrent benefit on `SM8850`).

---

## 1. Parallel & Block-Diffusion Drafting (`DFlash` → `DFlash2` → `DMTP` → `DFlash3`)

Block-diffusion drafters replace sequential autoregressive draft rollouts with a **single parallel forward pass** conditioned on fused target hidden states (`kv_inject_method = "fc"`).

### 1.1 Key Verified Papers (Feb–Dec 2026)

| Method / Paper | arXiv / Repo | Date | License | Core Innovation |
| :--- | :--- | :--- | :--- | :--- |
| **`DFlash`** | [`arXiv:2602.06036v2`](https://arxiv.org/abs/2602.06036) · [`z-lab/dflash`](https://github.com/z-lab/dflash) (`★6,286`) | 2026-02-05 (upd 05-28) | MIT | Original block-diffusion speculative drafter: lightweight bidirectional/causal draft stack attends to projected target-layer features to fill `k` masked slots in 1 pass. |
| **`DNeo`** | [`arXiv:2611.21925v1`](https://arxiv.org/abs/2611.21925) | 2026-11-16 | Paper | Improved target feature encoding for parallel speculative-diffusion drafters. |
| **`Wavefront`** | [`arXiv:2611.31638v1`](https://arxiv.org/abs/2611.31638) | 2026-11-23 | Paper | Low-rank drafting + parallel causal refinement restoring intra-block token dependence lost in independent masked prediction. |
| **`Parallel-Parallel SD`** | [`arXiv:2611.37439v1`](https://arxiv.org/abs/2611.37439) | 2026-11-27 | Paper | Removes latent-conditioning serial stall between parallel target verification and parallel draft start. |
| **`DMTP`** | [`arXiv:2611.37561v2`](https://arxiv.org/abs/2611.37561) · [`Sylvan820/sglang-dmtp`](https://github.com/Sylvan820/sglang-dmtp) (`★135`) · [blog](https://sylvan820.github.io/D-MTP/) | 2026-11-27 | Apache-2.0 | **Native MTP proposes `T1`** (high OOD first-token hit rate); **`DFlash2` drafts `T2..T7` in parallel**, conditioning on `T1` + rank-256 residual: `E(T1) ← E(T1) + W_up W_down RMSNorm(h_MTP)` (**no SiLU!**). |
| **`Arbora`** | [`arXiv:2611.38735v1`](https://arxiv.org/abs/2611.38735) | 2026-11-28 | Paper | Keeps **`DFlash2` frozen**; lightweight mixture-of-speculators path scorer re-ranks `DFlash2`'s per-position candidates into a **verified tree**, raising **lossless `AL` by `+25.5%`** (plus online domain adaptation). |
| **`LinearSpec`** | [`arXiv:2612.02985v1`](https://arxiv.org/abs/2612.02985) | 2026-12-02 | Paper | Drafts directly from hybrid target recurrent/linear memory, avoiding separate growing draft KV cache on long documents. |
| **`Far, Not Just Long`** | [`arXiv:2612.03576v1`](https://arxiv.org/abs/2612.03576) | 2026-12-02 | Paper | Proves long-context `AL` collapse is driven by copy/reference *distance*, not total prompt length — explaining why SWA-2048 drafters drop beyond 2K retrieval spans. |
| **`DStreamer`** | [`arXiv:2612.04814v1`](https://arxiv.org/abs/2612.04814) | 2026-12-03 | Paper | Acceptance-aligned diffusion streaming for batched serving & online RLVR. |
| **`HeadStart`** | [`arXiv:2612.06227v1`](https://arxiv.org/abs/2612.06227) | 2026-12-03 | Paper | Intermediate verifier probe predicts `(first_reject_pos, correction_token)` mid-pass; frozen `DFlash` prepares packed continuations concurrently (`+54` pp AR speedup w/ `DFlash` on H200, greedy-exact). |
| **`NarrowSpec`** | [`arXiv:2611.23835v1`](https://arxiv.org/abs/2611.23835) | 2026-11-18 | Paper | Shows draft hidden width need not equal target `d_model=2048` (key design input if Harmony ever distills a custom sub-150M drafter). |
| **`Weights That Stay`** | [`arXiv:2611.00506v1`](https://arxiv.org/abs/2611.00506) | 2026-10-31 | Paper | Quantifies how serial draft correction heads repeatedly stream the immutable vocabulary projection from memory; argues for on-chip/batched head reads. |

> **`DFlash3` status (2026-12-08):** **Not yet released.** Live HuggingFace query `dflash3` returned only a single 0-download experimental repo (`zeng164/zeng_dflash3_SpecPilot`, mod `2026-11-26`), and `z-lab/dflash` remains on `DFlash`/`DFlash2` (`pushed=2026-12-02`).

### 1.2 Live HuggingFace `Qwen4-35B-A3B` Drafter Comparison (`2026-12-08`)

Side-by-side verification from live `config.json` and `README.md` fetches:

| Property | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) |
| :--- | :--- | :--- |
| **Downloads / Modified / License** | **69,554 dl** · 167 likes · `2026-12-03` · `Apache-2.0` | New CPT release · `Apache-2.0` (ref PR [`sglang#50270`](https://github.com/sgl-project/sglang/pull/50270)) |
| **Architecture Class** | `DFlash2DraftModel` (5L, 81 BF16 tensors) | `DFlash2DraftModel` + rank-256 MTP residual (`no SiLU`) |
| **Parameters (BF16)** | **`395,158,784`** (`dflash2_hvx_w4q8.q4d` = `275.71 MB`: `144.60 MB` 5L+`fc`+proj + `2×65.56 MB` codebooks) | **`~359M`** (`intermediate_size=512`, `d=2048`, `16 Q / 2 KV`, `head_dim=256`, `partial_rotary=0.25`, MRoPE `[11,11,10]`) |
| **Attention Layout** | 5× sliding window (`2048`) | **4× sliding (`2048`) + 1× full attention (`layer 4`)** |
| **Target Tap Layers (`target_layer_ids`)** | **`[19, 23, 27, 31, 35]`** | **`[0, 10, 20, 30, 39]`** (`feature_source=post_next_hc_mix`, `fc_in_features=10240`) |
| **Block Size / Mask** | `8` (1 anchor + 7 proposals) | `8` (`A`, `T1` from `blk.40` MTP, 6 `MASK` `id=248280`) |
| **Candidate Selector** | Rank `256`, `top_k = 16` | Rank `256`, `top_k = 16` |
| **Draft KV Cache (BF16)** | `5,120 B/tok` | `5,120 B/tok` (bounded at 2048 on L0–L3, full on L4) |
| **Training Stage** | Full target-aligned SFT/distill | **CPT-only** (agent/VL/long-ctx; README notes SFT on OPC/code pending) |
| **Verified `AL` — GSM8K** | `5.535` (T=1.0) / **`5.800`** (greedy) | `4.6154` |
| **Verified `AL` — MATH-500** | `5.017` (T=1.0) / **`5.385`** (greedy) | `4.3418` |
| **Verified `AL` — HumanEval** | `4.519` (T=1.0) / **`4.933`** (greedy) | `3.8242` |
| **Verified `AL` — MBPP** | `4.521` (T=1.0) / **`4.817`** (greedy) | `3.8757` (Sanitized) |
| **Verified `AL` — AIME** | `3.982` / **`4.329`** (AIME 2026, 30 calls) | `3.6266` (AIME 2024) |
| **Verified `AL` — Chat** | `2.785` / **`3.008`** (MT-Bench) | `2.6194` (Alpaca) |
| **Summary `AL`** | **`4.354` (T=1.0) / `4.664` (greedy)** (2,430 pooled, `NVFP4`, 40K ctx) | **`3.5528`** macro average (128K in / 64K out) |

**Other active HF `Qwen4-35B-A3B` draft ports (Dec 3–7, 2026):** `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF` (`12,080 dl`), `MLXBits/Qwen4-35B-A3B-NVFP4-DFlash2-basalt` (`8,484 dl`, `Apache-2.0`), `linsonkurian/Qwen4-35B-A3B-Dflash2-GGUF` (`4,605 dl`), `ponzles/Qwen4-35B-A3B-DFlash2-FP4-GGUF` (`3,912 dl`, `Apache-2.0`), `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` (`823 dl`, `Apache-2.0`, Dec 7), `exalandru/Qwen4-35B-A3B-Dflash2-MLX-8bit`/`4bit` (`450`/`313 dl`, Dec 7). Native MTP quant dominance: `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (`85,636 dl`), `oQ6e-mtp` (`25,756 dl`), `oQ8e-mtp` (`19,521 dl`), `FreedomAISVR/Qwen4-35B-A3B-MTP-MXFP4-MOE-GGUF` (`15,157 dl`).

**Key Upstream Engine PRs (Live Dec 2026):**
- [`ik_llama.cpp#3103`](https://github.com/ikawrakow/ik_llama.cpp/pull/3103) *(merged 2026-12-07)*: `qwen4: DFlash2 speculative decoding` (alongside [`#3109`](https://github.com/ikawrakow/ik_llama.cpp/pull/3109) fusing hyper-connection down & inject projections!).
- [`llama.cpp#33695`](https://github.com/ggml-org/llama.cpp/pull/33695) *(open 2026-12-08)*: `Qwen4-35B-A3B` DFlash2 support & conversion path; [`#33879`](https://github.com/ggml-org/llama.cpp/pull/33879) *(open 2026-12-08)*: selectable DFlash layer-input source via flag/metadata/self-test.
- [`sglang#55374`](https://github.com/sgl-project/sglang/pull/55374) *(merged 2026-12-08)*: Restrict `DFlash2` draft candidates to `--speculative-token-map` (`d2t` vocab trim!).
- [`sglang#51065`](https://github.com/sgl-project/sglang/pull/51065) *(merged 2026-12-08)*: Back pinned `PLE` (Engram) host table with transparent huge pages.
- [`llama.cpp#29143`](https://github.com/ggml-org/llama.cpp/pull/29143) *(merged 2026-12-05)*: `d2t` draft-vocabulary trim for native MTP speculative decoding.

**Implication for Harmony v3:** Ship **`RadixArk/Dflash2`** first (`AL=4.664` pooled greedy, **already quantized on disk** as `dflash2_hvx_w4q8.q4d`, `275.71 MB`!), store `target_layer_ids` + `feature_source` + `full_attention_layer_ids` in `.q4d` metadata, and include the tiny `~1.05M`-param `W_up W_down RMSNorm(h_MTP)` hook so any SFT'd `DMTP` checkpoint drops in with zero kernel rewrite. **Note on `DMTP` byte cost:** `DMTP` adds `~89 MB` per step (`blk.40` dense `31.0 MB` + `8E` `7.1 MB` + `W1_SIGN` `68.4 MB` minus `13.1 MB` smaller 5L draft and `4.3 MB` 1 fewer rerank) — therefore `DMTP` only beats `RadixArk/Dflash2` when its `AL` exceeds `DFlash2` by **`> 2.8%`** (`+0.13` tokens at `AL=4.66`), which an SFT'd `DMTP` checkpoint (especially on long-context > 2K via its L4 full-attention layer!) should easily surpass.

---

## 2. Autoregressive Tree & Chain Drafters (`MTP`, `EAGLE-3/4`, `Medusa`, `SpecForge`)

### 2.1 Native `blk.40` Multi-Token Prediction (`MTP-1..d16`)
- **`Qwen4-35B-A3B` ships native `blk.40` MTP (`31.03 MB` dense + `427.82 MB` `W4` experts / `13.37 MB` active 8E; `7.06 MB` active under `V3-Res100-IQ` `2.244 bpw`!).**
- **2026 MTP research verified on arXiv:**
  - **`BitMTP` (`arXiv:2610.28500`, Oct 2026):** Studies ultra-low-bit backbones + MTP; warns that naive masked/low-bit drafting loses intermediate conditioning without careful quantization preservation. **Action:** Keep `blk.40` dense & router high-precision (`Q8`/`TRI_W4_LPBQ64`) even on `V3-Res100-IQ`!
  - **`Adaptive MTP` (`arXiv:2610.28619`, Oct 2026) & `EntMTP` (`arXiv:2606.27550`, Jun 2026):** Dynamically modulate MTP speculation depth from next-token entropy (`H(p)`): emit `k=1` on high-entropy prose transitions, `k=2..3` (or fall through to `DFlash2`) on low-entropy code/boilerplate.
  - **`MTP Done Right` (`arXiv:2610.38331v2`, Oct 2026):** Identifies pretraining gradient interference (training-side; confirms why native `blk.40` is strongest at `T+1` and rolls off rapidly beyond `T+3`).
  - **`On-Policy Expected AL` (`arXiv:2611.31256`, Oct 2026):** Trains drafters directly on expected accepted prefix length rather than token CE.
  - **`Phrase-Level SD` (`arXiv:2611.12464`, Nov 2026):** Multi-token phrase units on frozen target.
- **Why deep linear `MTP (d5..d16)` loses to `DFlash2` on `SM8850`:**
  1. Each recursive `MTP` step *serially* re-reads `blk.40` (`38.1 MB`) **plus** the draft `lm_head` shortlist (`68.4 MB` `W1_SIGN`) = **`106.5 MB/token`**. At `k=7`, sequential `MTP-7` reads **`745.5 MB`** (vs **`239.1 MB`** for 1-pass batched `DFlash2` `k=7` — **`3.12×` less draft bandwidth**!) and suffers compounding distribution drift beyond `k=3`.
  2. Real-hardware proof (`#150`, `sybil-solutions/inference-optimisation-skill` PRs `#38/#40`): `MTP k=2` gave **`+48%`** on RX 9070 XT (`31.69 → 47.40 tok/s`), `k=3` on RX 7900 XTX (`136.47 tok/s`), and **on-device chained `DCHAIN=1/2`** (eliminating host-device sync between verify → commit → draft!) jumped RTX 3090 USB from `67.6 → 101.2 tok/s`, while `--mtp-window 4096` lifted `pp8k +49%` / `pp32k +44%`. **Harmony should run `MTP` chained inside the cDSP slice (`DCHAIN`) with zero FastRPC round-trips!**

### 2.2 `EAGLE-3`, `EAGLE-4`, `Medusa` & `SpecForge` / `SpecBundle`
- **`EAGLE-3` ([`arXiv:2503.01840v3`](https://arxiv.org/abs/2503.01840)):** Direct token prediction + multi-layer feature fusion ("training-time test"). Standard ecosystem training toolkit: [`sgl-project/SpecForge`](https://github.com/sgl-project/SpecForge) (`★1,315`, MIT, pushed `2026-12-07`) and [`deepseek-ai/DeepSpec`](https://github.com/deepseek-ai/DeepSpec) (`★7,356`, MIT).
- **`EAGLE-4` ([`eagle-hq/EAGLE-4`](https://github.com/eagle-hq/EAGLE-4), `★1,220`, pushed `2026-12-04`, custom `Eagle-4` license = `NOASSERTION`!):** Ships `eagle-harness` (cost-calibrated online controller switching between **dynamic trees** at low batch and **dynamic chains** at high batch up to `c=512`), reporting up to **`3.4×` lossless speedup** on `Qwen3.8-27B` (4× B300, temp 0). **Two blockers for Harmony:** (1) **NO `Qwen4-35B-A3B` checkpoint exists** (only `Qwen3.8-27B-EAGLE4`), and (2) **non-Apache/MIT license** — borrow only the *math concept* of cost-calibrated tree-vs-chain depth selection (clean-room!).
- **`Medusa`:** Superseded by native `blk.40` MTP + `DFlash2` on `Qwen4-35B-A3B`; requires training `K` full `[2048, 248320]` parallel heads (`508M` params *per head* = `>1 GB` each!). **SKIP.**

---

## 3. Model-Free Retrieval & Parallel Fixed-Point Decoding

| Method | Primary Source | License | Draft Weight Bytes | CPU Overhead | Best Workload | Verdict for Harmony v3 |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| **`SAM-Decoding`** | [`arXiv:2411.10666v3`](https://arxiv.org/abs/2411.10666) | Academic / clean-room C | **`0 MB`** | **`O(1)`/step** (`<50 µs` on Oryon L2) | Any repeat: code edits, RAG, JSON, CoT self-reference (`+18%+` over naive n-gram; additive w/ neural draft!) | **ADOPT FIRST (Cascade Tier 0)** |
| **`SuffixDecoding`** | [`arXiv:2411.04975v3`](https://arxiv.org/abs/2411.04975) (Snowflake Arctic Inference / vLLM) | Apache-2.0 | **`0 MB`** | Sub-ms dynamic suffix tree | Multi-turn agentic loops, SWE-bench diffs, self-refinement (`2.8–5.3×` on agent tasks) | **ADOPT (adaptive depth rule)** |
| **`ngram-map-k` / `ngram-mod`** | `llama.cpp` | MIT | **`0 MB`** | Trivial hash lookup | Fixed-`n` prompt copying (strictly dominated by longest-suffix `SAM`!) | **SUPERSEDED by `SAM`** |
| **`Lookahead Decoding`** | [`arXiv:2402.02057v1`](https://arxiv.org/abs/2402.02057) | Apache-2.0 | `0 MB` | Low | Dense multi-GPU (`1.8–4×`). On **sparse MoE**, extra parallel n-gram window tokens explode unique experts! | **SKIP** (hurts MoE DDR bytes) |
| **`CLLM` (Consistency LLM)** | [`arXiv:2403.00835v4`](https://arxiv.org/abs/2403.00835) | Apache-2.0 | `0 MB` | Low | Requires target-model fine-tuning on Jacobi trajectories (`2.4–3.4×`). Frozen target fails (`AL ≈ 1.1`). | **SKIP** (frozen target rule) |
| **`Jacobi Forcing`** | [`arXiv:2512.14681v1`](https://arxiv.org/abs/2512.14681) (ICML 2026) | Paper | `0 MB` | Low | Progressive causal trajectory distillation keeping exact KV reuse. Requires full target weight distillation. | **SKIP** (no `Qwen4` checkpoint) |
| **`Early-Bird` / `CAPDEC` / `cd1`** | [`2609.16450`](https://arxiv.org/abs/2609.16450) · [`2612.08309`](https://arxiv.org/abs/2612.08309) · [`2612.11346`](https://arxiv.org/abs/2612.11346) | Papers | N/A | N/A | Native/masked diffusion LLMs (dLLMs), not causal AR `Qwen4-35B-A3B`. | **SKIP** (wrong target class) |

**Why `SAM` + Neural Draft Cascade Is Pure Free Speed on `SM8850`:**
Build a tiny dynamic **Suffix Automaton** (`~2–4 MB` in Oryon CPU cache for 64K tokens) over `(prompt + generated_tokens + optional static code/chat corpus)`. Before every draft call:
- Query exact longest suffix match length $L_{\text{match}}$ in **`O(1)` (`< 0.05 ms`)**.
- **If $L_{\text{match}} \ge 4$:** Emit $k = \min(15, 2 \cdot L_{\text{match}})$ continuation tokens **with `0 MB` of draft weight reads** (skipping both `MTP` `106.5 MB` and `DFlash2` `239.1 MB`!).
- **If $L_{\text{match}} < 4$:** Fall straight through to `MTP-1/2` (Stack 1) or `DFlash2`/`DMTP` (Stack 2/3) — **strictly 100% lossless** at both greedy and arbitrary temperature sampling!
- **Bonus (`llama.cpp#33373`, merged 2026-12-02):** Avoid re-verifying tokens on checkpoint replay at `temp=0`.

---

## 4. MoE-Specific Speculative Verification & Expert Budgeting

Unlike dense models where verifying `m=8` tokens reads *identical* weight bytes (`1×` dense), a `256E top-8` MoE target reads the **union** of unique experts activated across all `m` tokens in each of the 40 layers!

### 4.1 Exact Unique-Expert Math (`E = 256`, `top-8` per token)
Let $u_{\text{iid}}(m) = 256 \left[1 - (248/256)^m\right]$. Consecutive tokens exhibit strong **routing locality** (`sybil` PR `#33` measured `0.60×` of i.i.d. on Strix Halo; corroborated by `arXiv:2610.38981` across 10 MoEs 30B–1T!). Parameterizing incremental expansion as $u_\rho(m) = 8 + \rho \cdot (u_{\text{iid}}(m) - 8)$ (so $u_\rho(1) \equiv 8$ strictly):

| Verify Width `m` (`1+k`) | `u_iid(m)` (`%` of 256E) | Correlated Chat `ρ=0.60` | Correlated Code `ρ=0.45` | `MoE-Spec` `0.7×` Cap (`ρ=0.60`, *lossy*) | `W4_max` Expert GB (`40L`) | `V3-Res100-IQ` Expert GB (`40L`, `#206`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** (no-spec) | `8.00` (`3.1%`) | `8.00` | `8.00` | `8.00` | `0.54 GB` | **`0.28 GB`** |
| **2** (`MTP-1`) | `15.75` (`6.2%`) | `12.65` | `11.49` | `8.85` | `0.85 GB` | **`0.45 GB`** |
| **3** (`MTP-2`) | `23.26` (`9.1%`) | `17.15` | `14.87` | `12.01` | `1.15 GB` | **`0.61 GB`** |
| **4** (`k=3`) | `30.53` (`11.9%`) | `21.52` | `18.14` | `15.06` | `1.44 GB` | **`0.76 GB`** |
| **8** (`DFlash2 k=7`) | `57.42` (`22.4%`) | **`37.65`** | **`30.24`** | `26.36` | `2.53 GB` | **`1.33 GB`** (`1.07 GB` code) |
| **12** (`k=11`) | `81.10` (`31.7%`) | `51.86` | `40.90` | `36.30` | `3.48 GB` | **`1.83 GB`** |
| **16** (`SAM`/`Tree`) | `101.96` (`39.8%`) | `64.38` | `50.28` | `45.06` | `4.32 GB` | **`2.27 GB`** (`1.77 GB` code) |

> **Why `FNT-i8` (`2.244 bpw`) and Speculative Decoding Are *Super-Multiplicative*:** Under `W4_max`, jumping from `m=1 → m=8` adds **`+1.99 GB`** of expert reads (`+64%` step cost). Under `V3-Res100-IQ`, the exact same `m=1 → m=8` adds only **`+1.05 GB`** (`+0.79 GB` on code!), **AND** drops `100%` of UFS misses!

### 4.2 Verified 2026 MoE Speculative Papers (Lossless vs Lossy)

| Method | arXiv / Repo | Date | Target Output | Core Mechanism & Reported Gain | Harmony v3 Fit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`HybridSpec`** | [`arXiv:2611.04055v1`](https://arxiv.org/abs/2611.04055) | 2026-11-02 | **100% Lossless** | Built specifically for **hybrid GDN-MoE** (`Qwen3.6-35B-A3B` + `DFlash`). Shows verify latency grows **`+71%` from `m=4→16`** (GDN state rollback + MoE union). Picks optimal `m` online from draft-side acceptance probs + measured latency table. | **ADOPT (Mandatory!)** — 50-line controller in cDSP. |
| **`Expert Bytes` (Lean-verified)** | [`arXiv:2610.34440v1`](https://arxiv.org/abs/2610.34440) | 2026-10-25 | **100% Lossless** | Proves optimal draft length is a monotone staircase in `α`; deduplication wins iff $\bar{u}(n) < r(n) = \mathrm{BW}_{\text{dedup}} / \mathrm{BW}_{\text{slot}}$. In `llama.cpp`/MLX, $r=0.32..0.75$ hurt small `n`. | **ADOPT** — group tokens per expert before `uDMA` + **`Deep-HMX 64C`** so $r(n) \ge 0.85$. |
| **`Why SD Works Better on MoE`** | [`arXiv:2610.38981v1`](https://arxiv.org/abs/2610.38981) | 2026-10-28 | Analysis | Evaluates 10 MoEs (30B–1T, 8–512E): fine-grained MoEs achieve *higher* speedup at `B=1` than i.i.d. predicts due to temporal routing overlap + L2 cache hits + higher MoE kernel BW efficiency vs attention. | Validates `ρ ≈ 0.45–0.60` assumption (verify empirically on real `Qwen4` traces!). |
| **`SpecFit`** | [`arXiv:2610.15417v1`](https://arxiv.org/abs/2610.15417) | 2026-10-11 | **100% Lossless** | Exact search over ancestor-closed draft subtrees maximizing `E[accepted] / T(nodes, submodular_expert_union)` — drops tail draft tokens that trigger expensive extra expert loads. | **ADOPT** for `W4_max` / `V3-A_iq` offloaded profiles & `Arbora` trees! |
| **`Less Experts, Faster Decoding`** | [`arXiv:2607.12696v1`](https://arxiv.org/abs/2607.12696) | 2026-07-14 | **100% Lossless** | Cost-aware draft selection balancing acceptance probability against incremental MoE expert activation cost. | Subsumed into `HybridSpec` + `SpecFit`. |
| **`MoE-Coactivation`** | [`arXiv:2609.22471v1`](https://arxiv.org/abs/2609.22471) | 2026-09-18 | **100% Lossless** | Uses expert co-activation priors to schedule/pack shared experts across verified tokens. | Aligns with expert-grouped VTCM batching. |
| **`MoE-Spec`** | [`arXiv:2602.16052v1`](https://arxiv.org/abs/2602.16052) | 2026-02-17 | **LOSSY** *(opt-in!)* | Training-free **fixed per-layer expert capacity cap** during verification: drops lowest-contributing tail experts across the draft batch (`+10–30%` over `EAGLE-3`). | **OPT-IN ONLY** (`--moe-spec-cap 0.7`, disabled by default; NEVER truncate anchor token `pos 0`!). |
| **`RIVET`** | [`arXiv:2612.01990v1`](https://arxiv.org/abs/2612.01990) | 2026-12-01 | **100% Lossless** | Training-free self-SD: skips low-impact FFN layers + router-budgeted sparse draft path, verified by full target. | **TEST ONLY** if `DFlash2` unavailable (`DFlash2` is `14×` smaller!). |
| **`S2-MoE`** | [`arXiv:2608.15018v2`](https://arxiv.org/abs/2608.15018) · [`angerybob/S2-MoE`](https://github.com/angerybob/S2-MoE) | 2026-08-15 | **Lossless / hybrid** | Edge self-SD in `llama.cpp`: routing-aware adaptive expansion + reuse-aware expert gating (`~2.0×` avg, up to `5.3×`). | Borrow reuse-aware gating idea for `DraftExpert` fallback. |
| **`DraftExpert`** | [`arXiv:2607.24434v1`](https://arxiv.org/abs/2607.24434) | 2026-07-27 | **100% Lossless** | Targets **Flash→mobile NPU**! Self-distills 1 resident draft expert/layer (`shared+top-1+draft`) + confidence–expansion truncation. | Useful **only** for future models lacking `MTP`/`DFlash2`. |
| **`SpecMoE`** | [`arXiv:2604.10152v1`](https://arxiv.org/abs/2604.10152) | 2026-04-11 | **100% Lossless** | Self-assisted SD for CPU-offloaded MoE (DAC 2026). | Superseded by zero-miss `V3-Res100-IQ` + `DFlash2`. |

> **Note on `EVICT`:** Live arXiv check returned **`arXiv:2611.15842v1`** (*Fewer Expert Transfers Without Changing Routing: Expert Eviction for MoE Offloading*, 2026-11-11) — an exact cache eviction policy rather than a draft-tree prefix-truncation paper. For draft-tree truncation, cite the verified **`SpecFit` (`arXiv:2610.15417`)** and **`HybridSpec` (`arXiv:2611.04055`)**!
> **GDN State Rollback Catch on `Qwen4-35B-A3B`:** With `30` GDN layers (`125.83 MB` FP32 state R+W per token!), verifying `m=8` tokens **MUST** snapshot or recompute only up to the accepted prefix `a ≤ m` **inside the chunk-parallel VTCM pass** (writing out the state only for `pos = a`, NOT storing `8 × 60 MiB = 480 MiB` of redundant FP32 checkpoints in LPDDR5X!). Keeping a 1-slot snapshot of `S_0` (`60 MiB` already resident) and doing chunk-delta rollback after verifying the logits (or updating `S` directly once `a` is chosen via an ultra-cheap recurrent replay over the `a` accepted `(q, k, v, α, β)` vectors cached in `< 4 MiB`!) saves **`> 400 MiB` RAM** and keeps GDN DDR traffic flat at **`1×` R+W (`125.83 MB`) per verify step**!

---

## 5. Speculative Layer-Ahead Expert Prefetching vs Zero-Miss Residency

| Method | Verified arXiv | Date | Key Idea | Why Zero-Miss `FNT-i8` Wins on `SM8850` |
| :--- | :--- | :--- | :--- | :--- |
| **`SP-MoE`** | [`arXiv:2510.10302v3`](https://arxiv.org/abs/2510.10302) | 2025-10-11 (upd 2026-12-03) | Unites SD + prefetch with cutoff-layer policy to cap bus contention. | Good **only** for `V3-A_iq` (`13.13 GiB`) / `W4_max` (`21.14 GB`) fallback. |
| **`Specter`** *(prev. `MoE-SpeQ`)* | [`arXiv:2511.14102v3`](https://arxiv.org/abs/2511.14102) | 2025-11-18 (upd 2026-10-22) | Quantized on-device drafter reveals multi-step future routing to overlap H2D transfers. | Same: **great for `W4_max` UFS**, irrelevant at 100% RAM fit. |
| **`FlashMoE`** | [`arXiv:2601.17063v2`](https://arxiv.org/abs/2601.17063) | 2026-01-22 (upd 2026-10-05) | ML-based SSD cache replacement for edge MoEs. | Beats LRU by small margin; `arXiv:2611.15842` offers deterministic Belady-style eviction. |
| **`Speculating Experts`** | [`arXiv:2603.19289v1`](https://arxiv.org/abs/2603.19289) | 2026-03-09 | Uses current residual to prefetch next-layer experts across PCIe. | Note: `2603.19289` is *Speculating Experts* (distinct from `SPICE` below!). |
| **`SpecPrefetch`** | [`arXiv:2607.24787v2`](https://arxiv.org/abs/2607.24787) | 2026-06-24 (upd 07-30) | Parameter-efficient adapter predicts layer `L+1` routing early. | Needs trained adapter per checkpoint. |
| **`SPICE`** | [`arXiv:2608.21240v2`](https://arxiv.org/abs/2608.21240) | 2026-08-21 (upd 09-07) | Speculative prefetch + **low-rank expert surrogates** on cache miss *(lossy on miss)*. | Avoids stalling on miss at small KLD hit. |
| **`Edge0`** | [`arXiv:2609.18063v2`](https://arxiv.org/abs/2609.18063) | 2026-09-16 | Per-layer **prerouter** predicts `L+1` 1 token ahead **and replaces native routing**, recovered by unmerged LoRA (`20 tok/s` 35B MoE in `3 GiB` RAM from SSD!). | Brilliant for `8 GB` phones — **too lossy/requires retraining** for `16 GB` RM11 Pro where `V3-Res100-IQ` fits 100% in RAM! |
| **`Prefetch-Steered Routing`** | [`arXiv:2610.34721v1`](https://arxiv.org/abs/2610.34721) | 2026-10-26 | Fixes non-determinism of async prefetch + cache-biased routing for eval harnesses. | Good engineering hygiene if ever adding cache-biased routing. |
| **`PACER`** | [`arXiv:2612.02987v1`](https://arxiv.org/abs/2612.02987) | 2026-12-02 | Prefetch/caching for HBF (stacked NAND flash). | Future hardware (>100 GB/s flash), not UFS 4.1 (`3.55 GB/s`). |

**Physics Proof — Why `V3-Res100-IQ` (0% UFS) Crushes `V3-A_iq` (4% UFS) Under Speculation:**
- At `m=8` (`u = 37.65` unique experts/layer × `40L` = `1,506` expert reads/step), even a **`4%` miss rate** (`96%` Zipf hit rate on `V3-A_iq`, `1.182 MB`/exp) triggers **`60.2` UFS misses = `71.2 MB`**, costing **`20.0 ms` serialized** (`3,551 MB/s` peak QD8 — **worse at shallow QD1!**) and dropping `DFlash2` `AL=4.66` throughput from **`77.3 → 53.0 tok/s` (`−31.4%`)** if unhidden, plus heavy NAND flash energy/wear & thermal throttling!
- On `W4_max` (`~50%` miss rate), `753` misses × `1.678 MB` = `1.26 GB` from UFS = **`356 ms/step`**, collapsing `DFlash2` to `13 tok/s`. **Only Engram `PLE` (`16×4 KB = 64 KB/tok`, `0.12 ms/tok` at QD16) belongs on UFS 4.1** — and because `PLE` is looked up purely by *token IDs* at `blk.1`, all `m` draft tokens' `PLE` gathers can be issued in **one parallel `io_uring`/QD16 batch at the very start of the step** (`0.96 ms` total for `m=8`, 100% overlapped with DDR `blk.0` DMA!).
- When serving `V3-A_iq` (`13.13 GiB`, higher-KLD quality profile `~0.055–0.075`), layer-ahead prefetch via **`SP-MoE` / `Specter`** using `blk.40` / `L+1` linear lookahead **can** hide `~70–100%` of the `20 ms` UFS read behind `66 ms` DDR `uDMA` (`53.0 → 69.6 tok/s` @ `58.9 GB/s`).

---

## 6. Lossless Exact `lm_head` Acceleration (`V = 248,320`, `d = 2,048`)

`Qwen4-35B-A3B`'s `output.weight` (`[248,320 × 2,048]`) is **`524.45 MB` (`Q8_0`)** or **`397.31 MB` (`W6`)** — **`18.5%`** of `V3-Res100-IQ` single-token reads and **`74%`** of *naive* `DFlash2` draft cost if run 7× separately!

### 6.1 Draft-Side `lm_head` (Already Solved via 1-Pass Batched `W1_SIGN`!)
| Strategy | Total Draft Head Read (`k=7` `DFlash2` pos) | Exactness / Acceptance Risk |
| :--- | ---: | :--- |
| Naive `7×` full `Q8_0` `lm_head` | `3,671.2 MB` (`62.3 ms` @ `58.9 GB/s`!) | Exact (catastrophically slow) |
| Sequential `7×` `W1_SIGN` (`64.07 + 4.33 MB` `K=2048`) | `478.8 MB` (`8.1 ms`) | Lossless target (draft only) |
| **1-Pass Batched `W1_SIGN`** (stream `64.07 MB` **once** against `7×` rotated `h` in VTCM + `7 × 4.33 MB` rerank!) | **`94.38 MB` (`1.60 ms`!)** | **`−97.4%` vs naive**, **`−80.3%` vs seq**! |
| Optional 2-bit `radiance` shortlist (`#206`, `127 MiB` + `K=128` rerank) | `127 + 7×0.27 = 128.9 MB` | Tighter recall if `W1_SIGN` misses top-16 |
| Trimmed `106K` `Q4_0` vocab (`d2t`, `llama.cpp#29143` / `sglang#55374`) | `~122 MB` | **WARNING (`sybil#32` M5 Air):** 4-bit draft head won microbench (`8.09→2.76 ms`) yet **LOST E2E** from top-16 drift! Always A/B acceptance rate on real prompts! |

> **Target-Side Multi-Token Amortization Note:** For `m=8` target verification with dense `W6` `lm_head`, **batch all `m` hidden states `[m, 2048]` against `output.weight` in ONE pass** (`397.3 MB` total = `49.7 MB/tok`!). Never run `m` separate GEMVs (`3,178 MB`!).

### 6.2 Mathematically Exact Lossless Target `lm_head` (`SVD` + Cauchy-Schwarz / Cone-Tree Dual Bounds)
Can we shrink that `397.3 MB` (`W6`) / `524.5 MB` (`Q8_0`) **target** `lm_head` read **without losing a single greedy bit** (zero quality degradation)?

**Exact Theorem (Truncated SVD + Cauchy-Schwarz Residual Certificate):**
Decompose $W \in \mathbb{R}^{V \times d}$ offline as $W = U_r \Sigma_r V_r^\top + R$, where $U_r \Sigma_r \in \mathbb{R}^{V \times r}$, $V_r \in \mathbb{R}^{d \times r}$ has orthonormal columns, and $R = W - U_r \Sigma_r V_r^\top$ has rows $R_v \perp \mathrm{col}(V_r)$. For any hidden state $h \in \mathbb{R}^d$, split $h_\parallel = V_r^\top h \in \mathbb{R}^r$ and $h_\perp = h - V_r h_\parallel$ (so $\|h_\perp\|_2 = \sqrt{\|h\|_2^2 - \|h_\parallel\|_2^2}$). Because $R_v \perp V_r h_\parallel$, for every vocabulary row $v \in \{1,\dots,V\}$:

$$z_v = w_v^\top h = \underbrace{(U_r \Sigma_r)_v \cdot h_\parallel}_{\hat{z}_v \text{ (low-rank score)}} + R_v \cdot h_\perp \quad \Longrightarrow \quad \boxed{\left|z_v - \hat{z}_v\right| \le \|R_v\|_2 \cdot \|h_\perp\|_2}$$

**Exact Branch-and-Bound Greedy / Top-`k` Algorithm (provably bit-identical `argmax` & `top-k`):**
1. **Pass 1 (Compact Low-Rank Scan — `32.8 MB` for `r=128`, `int8` + scale + `fp16` `‖R_v‖₂`):** Compute `h_∥` (`0.52 MB` `V_r`), `‖h_⊥‖₂`, and exact quantized-error-padded upper bound $\mathrm{UB}_v = \hat{z}_v + (\|R_v\|_2 + \epsilon_{q,v}) \|h_\perp\|_2$ for all `248,320` tokens.
   - *Tighter variant (Block/Cone-Tree BnB):* Cluster `V` into `1,940` blocks of `128` rows (spherical k-means) with centroid `c_b` and radius $\rho_b = \max_{v \in b} \|w_v - c_b\|_2$; skip entire 128-row blocks where $c_b^\top h + \rho_b \|h\|_2 < \tau$.
2. **Threshold Seed:** Evaluate **exact** `W6`/`Q8_0` logits for the top `64` rows ranked by $\hat{z}_v$ (or `top-k` for exact `top-k` sampling, plus the `m` drafted token IDs during speculative verify!). Let $\tau$ be the `k`-th highest exact logit (`k=1` for greedy).
3. **Exact Certified Prune + Scatter-Verify:** Any row with $\mathrm{UB}_v < \tau$ is **mathematically impossible** to beat $\tau$ — skip it! Evaluate exact `W6`/`Q8_0` logits *only* for the surviving set $\mathcal{S} = \{v : \mathrm{UB}_v \ge \tau\}$.
   - *Storage overhead:* `32.8 MB` (`r=128` `int8` `UΣ` `31.78 MB` + `fp16` `‖R_v‖₂` `0.50 MB` + `V_r` `0.52 MB`).
   - *Bandwidth cost if survivor rate `|S|/V = 10%`:* `32.8 + 39.7 = 72.5 MB` (modeled conservatively at **`85 MB`** for `m=1`, **`100 MB`** for `m=8` union, **`120 MB`** for `m=16` union — **`3.3–4.7×` smaller than `397.3 MB` `W6`**, **`4.4–6.2×` smaller than `524.5 MB` `Q8_0`!**).
   - *Temperature sampling caveat:* Exact softmax normalization $Z = \sum_v e^{z_v}$ still yields provable tight bounds $Z \in [\sum e^{\mathrm{LB}_v}, \sum e^{\mathrm{UB}_v}]$ sufficient for **exact speculative rejection sampling** (`u < p(x)/q(x)`) whenever the decision does not straddle `[LB, UB]`, falling back to full scan only on rare borderline draws!

> **MANDATORY Rule #1 Feasibility Gate (30-Second Pilot Before Coding!):** High-dimensional token embeddings (`V=248K`) often have **flat singular-value tails**, which can inflate `‖R_v‖₂ · ‖h_⊥‖₂` and push survivor rate `|S|/V` above `50%` (where dense `397 MB` sequential uDMA wins!). Run a 30-second Python SVD check on real `Qwen4-35B-A3B` `output.weight` + 100 real hidden states from `blk.39` measuring exact `|S|/V` at `r ∈ {64, 128, 256}` (greedy `k=1` and `top-k=20`). **Only build the Hexagon kernel if median `|S|/V ≤ 20%` (`≤ 120 MB` effective read)!**

---

## 7. Latest `Qwen4-35B-A3B` & Mobile Speed Records (Verified 2026-12-08)

| Platform / Engine | Hardware | Config / Method | Measured Speed | Source |
| :--- | :--- | :--- | :--- | :--- |
| **`llm.asm`** (bare-metal CUDA/PTX) | RTX 3090 (`936 GB/s`) | Custom asm kernel | `~150 tok/s` | Prior audited survey (`BARE_METAL_ASM_ENGINES_2026.md`, `#112`) |
| **`qwen4-35b-a3b-3090-usb`** (`MIT`) | RTX 3090 (USB4!) | `MTP` + chained on-device `DCHAIN=1/2` + `106K` `Q4_0` head + `--mtp-window 4096` | **`137.5 tok/s`** (`67.6 → 101.2` from `DCHAIN`) | Audited `#150` / [`SYBIL_INFERENCE_OPT_SKILL_2026.md`](SYBIL_INFERENCE_OPT_SKILL_2026.md) |
| **Strata (`sybil#38`)** | RX 7900 XTX (`960 GB/s`) | `Qwen4-35B-A3B` + `MTP k=3` | **`136.47 tok/s`** | `sybil-solutions/inference-optimisation-skill#38` (`#151`) |
| **`sybil#40`** | RX 9070 XT | `Qwen4-35B-A3B` + `MTP k=2` | **`47.40 tok/s`** (`+48%` vs `31.69`) | `sybil-solutions/inference-optimisation-skill#40` (`#151`) |
| **`youssofal/MTPLX`** (`Apache-2.0`, `★2,989`) | Apple M5 Max | Native exact MTP (`Inkling 2 Mini` / `Flash Next`, plus `Qwen4` `MTPLX` pack `3,874 dl`) | `125–128.8 tok/s` | [`github.com/youssofal/MTPLX`](https://github.com/youssofal/MTPLX) |
| **SGLang (`NVFP4` + `DFlash2`)** | NVIDIA GB300 TP1 (`c=64`, 40K ctx) | `RadixArk/Qwen4-35B-A3B-Dflash2` (`k=7`) | `AL = 4.664` greedy (`4.354` T=1.0) | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |
| **Paolo Rosson (`@redp314` / `pangoleen`)** | Galaxy Z Fold 8 (`SM8850` `v81`) / DGX Spark | **Live check `2026-12-08`:** No new blog post on [`paolorosson.com/notes`](https://paolorosson.com/notes) since Sep 9, 2026 (`Qwen3.8-Flash-Next` 52 t/s; `Qwen3.8-27B` + `DFlash2` 70 t/s 1-stream / 387 t/s 32-stream); no public `pangoleen` `Qwen4`/Hexagon repo pushed since Nov 25 (`riemann-explorer`). | Fold 8 bare-metal `v81` remains closed-source (Dec 7 X post) | [`paolorosson.com/notes`](https://paolorosson.com/notes) · [`github.com/pangoleen`](https://github.com/pangoleen) |
| **`th0rgal` Hexagon `v79` engine** | `SM8750` (8 Elite) | Custom HVX/HMX baseline | `102.98 pp512` / `7.25 tg` | Audited `#112` |
| **Harmony v2 (`#204`, current)** | Redmagic 11 Pro (`SM8850` `v81`) | `W4_max_v2` `c11_ring_buffer_v2` (unpipelined + UFS misses); `arm5` `Deep-HMX 64C` | `2.35 tg` / `4.4 pp128` (`lm_head` **`58.9 GB/s`**) | Live silicon measurement `#204` |

---

## 8. Harmony v3 Extrapolation — Top 3 Concrete Multiplicative Stacks on `SM8850`

Every byte below is computed directly in SI (`1 GB = 10⁹ B`, matching decimal `GB/s`) from verified `.q4rm`/`.q4d` headers and `#206`'s **`V3-Res100-IQ`** spec (`10.06 GiB`, `100.0%` fit inside `10.5 GiB` post-trim RAM):
- **Shared parameters (4K ctx):** `state_4k = 145.49 MB` (`125.83 MB` GDN FP32 R+W kept `1×` via VTCM chunk-parallel replay + `19.66 MB` QSA 4K KV), compute = `6.0 GFLOP/tok ÷ 13.705 TFLOPS (50% MFU HMX) = 0.438 ms/tok`, UFS Engram `PLE = 0.12 ms/tok` (batched QD16), fixed dispatch/sync margin = **`1.0 ms/step`**.
- **`V3-Res100-IQ` (`#206`):** `dense = 1,324.3 MB` (**keeping `hc_*` high-precision** per `gostar77` KLD law in `#206` — **do NOT quantize `hc_*` to W4**!), `lm_head = 397.31 MB` (`W6`), routed experts (`2.244 bpw` `TRI_FNT_I8`) = **`35.295 MB` per unique expert across 40L** (`8E = 282.36 MB`).
- **Draft reads per step:** `MTP-1 = 106.5 MB` (`31.03 + 7.06 + 68.40 W1_SIGN`), `MTP-2 = 213.0 MB`, `DFlash2 k=7 (batched W1_SIGN) = 239.1 MB` (`144.60 + 0.11 cb + 94.38`), `DMTP k=7 = 328.1 MB`, `SAM = 0.0 MB`.
- **Two latency modes shown:** `ov` = pipelined (`max(bw_ms, cmp_ms, ufs_ms) + 1.0 ms`), `ser` = serialized UFS (`bw_ms + ufs_ms + 1.0 ms`).

### 8.1 Exact Roofline Table (`58.9 GB/s` Proven Live vs `68.0 GB/s` DMA40 Roof)

| Stack / Configuration | `m` | Unique `u(m)` | Bytes/Step | `AL` | `tok/s` @ **58.9 GB/s** (`ser`) | `tok/s` @ **68.0 GB/s** (`ser`) | vs `0.24` (`58.9→68`) | vs `2.35` (`58.9→68`) | Exact? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| *Ref:* `W4_max` warm no-spec (0-miss roof) | 1 | 8.0 | `3.10 GB` | 1.00 | `18.6` (`18.6`) | `21.4` (`21.4`) | `78–89×` | `7.9–9.1×` | Yes |
| *Ref:* `W4_max` + `DF2 k=7` (pooled, 0-miss) | 8 | 37.7 | `5.33 GB` | 4.66 | `50.9` (`50.4`) | `58.7` (`58.0`) | `212–244×` | `21.7–25.0×` | Yes |
| **Base:** `V3-Res100-IQ` no-spec (100% RAM) | 1 | 8.0 | `2.15 GB` | 1.00 | **`26.7`** (`26.6`) | **`30.7`** (`30.6`) | **`111–128×`** | `11.3–13.0×` | Yes |
| **Stack 1:** `V3` + `MTP-1` (`DCHAIN`, `W1_SIGN`) | 2 | 12.6 | `2.42 GB` | 1.80 | **`42.8`** (`42.5`) | **`49.2`** (`48.9`) | `178–205×` | `18.2–20.9×` | Yes |
| **Stack 1:** `V3` + `MTP-2` (`DCHAIN`, `W1_SIGN`) | 3 | 17.2 | `2.69 GB` | 2.35 | **`50.4`** (`50.0`) | **`58.0`** (`57.5`) | `210–242×` | `21.5–24.7×` | Yes |
| **Stack 1:** `V3` + `SAM k=15` (edit/RAG burst) | 16 | 50.3 | `3.64 GB` | 11.00 | **`175.1`** (`169.9`) | **`201.6`** (`194.8`) | `729–840×` | **`74.5–85.8×`** | Yes |
| **Stack 2:** `V3` + `DF2 k=7` (MT-Bench **i.i.d.** worst!) | 8 | 57.4 | `4.13 GB` | 3.01 | `42.3` (`41.7`) | `48.7` (`48.0`) | `176–203×` | `18.0–20.7×` | Yes |
| **Stack 2:** `V3` + `DF2 k=7` (MT-Bench `ρ=0.60`) | 8 | 37.7 | `3.44 GB` | 3.01 | **`50.7`** (`49.9`) | **`58.4`** (`57.4`) | `211–243×` | `21.6–24.9×` | Yes |
| **Stack 2:** `V3` + `DF2 k=7` (**6-bench pooled**) | 8 | 37.7 | `3.44 GB` | **4.66** | **`78.6`** (`77.3`) | **`90.5`** (`88.8`) | **`327–377×`** | **`33.4–38.5×`** | Yes |
| **Stack 2:** `V3` + `DF2 k=7` (HumanEval `ρ=0.45`) | 8 | 30.2 | `3.17 GB` | **4.93** | **`89.8`** (`88.3`) | **`103.4`** (`101.4`) | `374–431×` | `38.2–44.0×` | Yes |
| **Stack 2:** `V3` + `DF2 k=7` (GSM8K `ρ=0.45`) | 8 | 30.2 | `3.17 GB` | **5.80** | **`105.7`** (`103.9`) | **`121.7`** (`119.3`) | `440–507×` | **`45.0–51.8×`** | Yes |
| **Stack 2:** `V3` + `DMTP k=7` (post-SFT est.) | 8 | 30.2 | `3.26 GB` | 5.60 | `99.3` (`97.6`) | `114.3` (`112.1`) | `414–476×` | `42.3–48.7×` | Yes |
| **Stack 2 (Hi-IQ):** `V3-A_iq` (`4%` UFS) + `DF2` | 8 | 37.7 | `3.89 GB` | 4.66 | `69.6` (`53.0`) | `80.1` (`58.9`) | `290–334×` | `29.6–34.1×` | Yes |
| **Stack 3:** `V3` + `SVD-BnB` lh (no-spec) | 1 | 8.0 | `1.84 GB` | 1.00 | `31.1` (`30.9`) | `35.7` (`35.5`) | `129–149×` | `13.2–15.2×` | Yes† |
| **Stack 3:** `V3` + `SVD-BnB` + `DF2 k=7` (pooled) | 8 | 37.7 | `3.14 GB` | 4.66 | **`85.9`** (`84.4`) | **`98.8`** (`96.9`) | `358–412×` | `36.5–42.1×` | Yes† |
| **Stack 3:** `V3` + `SVD-BnB` + `DF2 k=7` (GSM8K) | 8 | 30.2 | `2.88 GB` | 5.80 | **`116.4`** (`114.2`) | **`134.0`** (`131.1`) | `485–558×` | `49.5–57.0×` | Yes† |
| **Stack 3\*:** + `MoE-Spec 0.7×` expert cap | 8 | 21.2 | `2.56 GB` | 5.50 | `123.9` (`121.3`) | `142.5` (`139.1`) | `516–594×` | `52.7–60.7×` | **No\*** |
| **Stack 3\*:** + `Arbora W=16` tree + `MoE-Spec` | 16 | 35.2 | `3.11 GB` | 7.20 | **`133.7`** (`129.1`) | **`154.0`** (`147.9`) | `557–641×` | **`56.9–65.5×`** | **No\*** |
| **Stack 3:** `V3` + `SVD-BnB` + `SAM k=15` (edit) | 16 | 50.3 | `3.36 GB` | 11.00 | **`189.3`** (`183.2`) | **`217.9`** (`209.9`) | `789–908×` | **`80.5–92.7×`** | Yes† |

*†`SVD-BnB` is exact bit-identical `argmax`/`top-k` **if** the 30-second Rule #1 singular-value pilot confirms `|S|/V ≤ 15–20%`. \*`MoE-Spec` is explicitly **lossy** (tail experts dropped on draft tokens `1..m-1`; anchor token `0` kept exact!). Notice HMX compute is **never** the bottleneck even at `m=16` (`cmp = 7.0 ms` vs `bw = 45.8–61.8 ms` — **`6.5–8.8×` compute headroom**!).*

### 8.2 Architecture Blueprint of the 3 Concrete Stacks

1. **Stack 1 — Lossless Generalist (Ship First, Lowest Risk):**
   - `V3-Res100-IQ` (`10.06 GiB`, `0%` UFS misses) + uDMA-pipelined dense spine (`≥ 58.9 GB/s`) + **Oryon CPU `SAM` suffix automaton** (`< 0.05 ms`, `0 MB` weight read) cascaded into **in-slice chained native `blk.40` `MTP-1/2` (`DCHAIN`, `W1_SIGN`)** + `--mtp-window 4096` prefill + batched QD16 `PLE` gather.
   - **Why first:** Zero extra model downloads (`blk.40` is already in `Qwen4-35B-A3B`!), zero KLD drift vs target, **`42.8–58.0 tok/s`** general / **`175–202 tok/s`** edit-repeat!
2. **Stack 2 — Lossless Coding / Math Rocket (Primary v3 Target):**
   - Everything in Stack 1 + **`RadixArk/Qwen4-35B-A3B-Dflash2` (`k=7`)** with:
     - **1-pass batched `W1_SIGN`** (`94.4 MB` total draft head for all 7 positions),
     - **`HybridSpec` dynamic depth selector** (`m ∈ {2, 4, 6, 8}` chosen online from draft confidence & calibrated step-time curve — notice at i.i.d. MT-Bench `AL=3.01`, `MTP-2` `50.4 tok/s` *beats* `DF2 k=7` i.i.d. `42.3 tok/s`!),
     - **Expert-grouped `uDMA` → `Deep-HMX 64C` (`kernel_id=11`)** keeping $r(n) \ge 0.85$ (`arXiv:2610.34440`),
     - **VTCM chunk-parallel GDN state update + replay** (`1×` FP32 R+W = `125.83 MB`, zero `480 MiB` checkpoint bloat!),
     - Parameterized `.q4d` header (`target_layer_ids`, `feature_source`, `full_attention_layer_ids`, rank-256 `DMTP` residual hook).
   - **Target:** **`78.6–90.5 tok/s`** pooled (`AL=4.66`), **`105.7–121.7 tok/s`** GSM8K!
3. **Stack 3 — Max-Velocity Lab Ceiling (Gated + Opt-In):**
   - Everything in Stack 2 + (a) **SVD / cone-tree Cauchy-Schwarz exact greedy `lm_head`** *(gated by 30-sec Rule #1 pilot!)*, (b) **`Arbora` candidate-aware `W=12..16` tree over frozen `DFlash2`** (`SpecFit` submodular expert-union subtree pruning), (c) **opt-in `--moe-spec-cap 0.7`** *(lossy, disabled by default)*, and (d) evaluate **tri-engine `HeadStart`** carefully (*only* run intermediate verifier probe in VTCM/L2 so Adreno/CPU never steal LPDDR5X bandwidth from cDSP `uDMA` — remember `#25/#147`: concurrent `uDMA+CPU` shares the same `~70.2 GB/s` bus!).

---

## 9. Clean-Room License & Adoption Matrix

| Technique / Project | License | Status | Decision | Next Gate / Note |
| :--- | :--- | :--- | :--- | :--- |
| **`SAM-Decoding` (`arXiv:2411.10666`) + `SuffixDecoding` (`2411.04975`)** | Apache-2.0 / clean-room | Paper + OSS | **ADOPT (P0)** | Implement `~200`-LOC C99 dynamic SAM on Oryon CPU; `0` weight bytes. |
| **Native `blk.40` `MTP-1/2` + `DCHAIN` + `--mtp-window 4096`** | Apache-2.0 (`Qwen4`) | Built-in | **ADOPT (P0)** | Keep inside `4.0 s` FastRPC slice (`#104`); `0` host RTTs. |
| **`RadixArk/Qwen4-35B-A3B-Dflash2` + 1-pass batched `W1_SIGN`** | Apache-2.0 | On disk (`.q4d`) | **ADOPT (P0)** | Parameterize tap IDs `[19,23,27,31,35]` & SWA layout in `.q4d` header. |
| **`HybridSpec` (`arXiv:2611.04055`) + `Expert Bytes` (`2610.34440`)** | Paper (clean-room math) | Verified | **ADOPT (P0)** | Measure real `ρ` & `r(n)` on `SM8850` traces; dynamic `m ∈ {2,4,6,8}`. |
| **`Piggy12/Qwen4-35B-A3B-dmtp` (`arXiv:2611.37561`)** | Apache-2.0 | HF (CPT-only) | **TEST IN CCC (P1)** | Wire rank-256 linear residual (`no SiLU`) + L4 full-attn; track SFT update. |
| **`SVD + Cauchy-Schwarz` exact `lm_head` BnB** | Textbook math | Clean-room | **TEST IN CCC (P1)** | **Rule #1 Gate:** 30-sec pilot on real `output.weight`; build only if `|S|/V ≤ 20%`. |
| **`Arbora` (`2611.38735`) + `SpecFit` (`2610.15417`)** | Paper (clean-room math) | Verified | **TEST IN CCC (P2)** | Frozen `DFlash2` `top-16` candidate tree + submodular expert-union prune. |
| **`MoE-Spec` (`2602.16052`)** | Paper (clean-room math) | Verified | **TEST (OPT-IN)** | **Lossy!** Never truncate anchor `pos 0`; require explicit flag + KLD check. |
| **`SP-MoE` (`2510.10302`) / `Specter` (`2511.14102`)** | Paper (clean-room math) | Verified | **FALLBACK ONLY** | Only for `V3-A_iq` (`13.13 GiB`) / `W4_max` (`21.14 GB`) partial-UFS tiers. |
| **`HeadStart` (`2612.06227`)** | Paper (clean-room math) | Verified | **TEST (P2)** | Verify zero LPDDR5X NoC steal vs `uDMA` (`70.2 GB/s` cap). |
| **`eagle-hq/EAGLE-4`** | **Custom (`NOASSERTION`)** | Restricted | **SKIP (Math-only)** | No `Qwen4` checkpoint + non-OSI license. Never copy code! |
| **`Lookahead` / `CLLM` / `Jacobi Forcing` / `Early-Bird` / `Medusa`** | Various | Verified | **SKIP** | Hurts MoE bytes (`Lookahead`), needs target retraining (`CLLM`/`Jacobi`/`Medusa`), or dLLM-only (`Early-Bird`). |
| **`Edge0` (`2609.18063`)** | OSS + Paper | Verified | **SKIP (on 16 GB)** | Prerouter replaces native routing (lossy + LoRA needed); save for 8 GB phones. |
| **4-bit `106K` trimmed draft `lm_head` (`d2t`)** | MIT (`llama.cpp#29143`) | Verified | **SKIP unless A/B beats** | `sybil#32` showed top-16 drift loses E2E vs exact-rerank `W1_SIGN`. |

---

## 10. Verified Canonical Source Index (2026-12-08)

**arXiv Primary Papers (49 verified via `export.arxiv.org` API):**
- `2402.02057` Lookahead Decoding — https://arxiv.org/abs/2402.02057
- `2403.00835` CLLMs — https://arxiv.org/abs/2403.00835
- `2411.04975` SuffixDecoding — https://arxiv.org/abs/2411.04975
- `2411.10666` SAM-Decoding — https://arxiv.org/abs/2411.10666
- `2503.01840` EAGLE-3 — https://arxiv.org/abs/2503.01840
- `2510.10302` SP-MoE — https://arxiv.org/abs/2510.10302
- `2510.26577` Cost-Aware Dynamic Tree — https://arxiv.org/abs/2510.26577
- `2511.14102` Specter (v3) — https://arxiv.org/abs/2511.14102
- `2512.14681` Jacobi Forcing — https://arxiv.org/abs/2512.14681
- `2601.17063` FlashMoE — https://arxiv.org/abs/2601.17063
- `2602.06036` DFlash — https://arxiv.org/abs/2602.06036
- `2602.16052` MoE-Spec — https://arxiv.org/abs/2602.16052
- `2603.19289` Speculating Experts — https://arxiv.org/abs/2603.19289
- `2604.10152` SpecMoE — https://arxiv.org/abs/2604.10152
- `2606.27550` EntMTP — https://arxiv.org/abs/2606.27550
- `2607.12696` Less Experts, Faster Decoding — https://arxiv.org/abs/2607.12696
- `2607.24434` DraftExpert — https://arxiv.org/abs/2607.24434
- `2607.24787` SpecPrefetch — https://arxiv.org/abs/2607.24787
- `2608.15018` S2-MoE — https://arxiv.org/abs/2608.15018
- `2608.21240` SPICE — https://arxiv.org/abs/2608.21240
- `2609.16450` Early-Bird Decoding — https://arxiv.org/abs/2609.16450
- `2609.18063` Edge0 — https://arxiv.org/abs/2609.18063
- `2609.22471` MoE SD via Coactivation — https://arxiv.org/abs/2609.22471
- `2610.15417` SpecFit — https://arxiv.org/abs/2610.15417
- `2610.28500` BitMTP — https://arxiv.org/abs/2610.28500
- `2610.28619` Adaptive MTP — https://arxiv.org/abs/2610.28619
- `2610.34440` MoE Expert Bytes & Best Draft Length — https://arxiv.org/abs/2610.34440
- `2610.34721` Prefetch-Steered Routing — https://arxiv.org/abs/2610.34721
- `2610.38331` MTP Done Right — https://arxiv.org/abs/2610.38331
- `2610.38981` Why SD Works Better on Sparse MoE — https://arxiv.org/abs/2610.38981
- `2611.00506` Weights That Stay — https://arxiv.org/abs/2611.00506
- `2611.04055` HybridSpec (GDN-MoE) — https://arxiv.org/abs/2611.04055
- `2611.12464` Phrase-Level SD — https://arxiv.org/abs/2611.12464
- `2611.15842` Expert Eviction for MoE Offloading — https://arxiv.org/abs/2611.15842
- `2611.21925` DNeo — https://arxiv.org/abs/2611.21925
- `2611.23835` NarrowSpec — https://arxiv.org/abs/2611.23835
- `2611.31256` On-Policy Expected AL — https://arxiv.org/abs/2611.31256
- `2611.31638` Wavefront — https://arxiv.org/abs/2611.31638
- `2611.37439` Parallel-Parallel SD — https://arxiv.org/abs/2611.37439
- `2611.37561` DMTP — https://arxiv.org/abs/2611.37561
- `2611.38735` Arbora — https://arxiv.org/abs/2611.38735
- `2612.01990` RIVET — https://arxiv.org/abs/2612.01990
- `2612.02985` LinearSpec — https://arxiv.org/abs/2612.02985
- `2612.02987` PACER — https://arxiv.org/abs/2612.02987
- `2612.03576` Far, Not Just Long — https://arxiv.org/abs/2612.03576
- `2612.04814` DStreamer — https://arxiv.org/abs/2612.04814
- `2612.06227` HeadStart — https://arxiv.org/abs/2612.06227
- `2612.08309` CAPDEC — https://arxiv.org/abs/2612.08309
- `2612.11346` cd1 — https://arxiv.org/abs/2612.11346

*(Total: **49 unique verified arXiv abstracts**!)*

**HuggingFace Checkpoints & GitHub Repos / PRs:**
- https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
- https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp
- https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
- https://github.com/z-lab/dflash
- https://github.com/Sylvan820/sglang-dmtp · https://sylvan820.github.io/D-MTP/
- https://github.com/sgl-project/SpecForge
- https://github.com/deepseek-ai/DeepSpec
- https://github.com/youssofal/MTPLX
- https://github.com/angerybob/S2-MoE
- https://github.com/eagle-hq/EAGLE-4 *(custom license — math-only!)*
- https://github.com/sybil-solutions/inference-optimisation-skill
- https://github.com/ikawrakow/ik_llama.cpp/pull/3103 · https://github.com/ikawrakow/ik_llama.cpp/pull/3109
- https://github.com/ggml-org/llama.cpp/pull/33695 · https://github.com/ggml-org/llama.cpp/pull/33879 · https://github.com/ggml-org/llama.cpp/pull/29143 · https://github.com/ggml-org/llama.cpp/pull/33373
- https://github.com/sgl-project/sglang/pull/50270 · https://github.com/sgl-project/sglang/pull/55374 · https://github.com/sgl-project/sglang/pull/51065
- https://paolorosson.com/notes · https://github.com/pangoleen
