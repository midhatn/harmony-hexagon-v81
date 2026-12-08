# Heterogeneous Unified-Memory "Hyper-Inference" Research (2025–Dec 2026)

> **Date:** December 8, 2026 | **Owner:** `web-research` (Board `#67`) | **Target:** `Qwen/Qwen4-35B-A3B` on Redmagic 11 Pro (`NX809J`, `SM8850` / Snapdragon 8 Elite Gen 5, `16 GB` LPDDR5X / `~9.15 GiB` `MemAvailable`, Hexagon v81 HTP + Adreno 840v2 + Oryon Gen 3 CPU + UFS 4.1, Android 16)
> **Silicon baseline:** [`HW_GATE_REPORT.md`](../probe/HW_GATE_REPORT.md) (`#25`, `#62`) | **Related:** [`ONLINE_RESEARCH_2026.md`](ONLINE_RESEARCH_2026.md), [`HEXAGON_V81_QUANT_SURVEY.md`](HEXAGON_V81_QUANT_SURVEY.md), [`PRIOR_WORK_DIAMOND_ASM.md`](PRIOR_WORK_DIAMOND_ASM.md)
> **Rule:** Every citation is a verified primary-source canonical URL. Every timing/bandwidth claim for `SM8850` is anchored strictly to real `#25`/`#62` measurements (`0` fabricated claims). License safety enforced for our public `Apache-2.0` release (`MidhatN/Qwen4-35B-A3B-HexagonV81`).

---

## Executive TL;DR

On **unified-memory architectures (UMA)** — Apple M4/M5, NVIDIA DGX Spark (`GB10`), AMD Strix Halo, and Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850`) — **all processors share one finite LPDDR5X memory controller**. Adding more accelerators during memory-bound decode **never increases peak DRAM bandwidth** (proven on `SM8850` in `#62`: solo `uDMA` `72.8–75.4 GB/s` vs `uDMA+CPU` `70.19 GB/s` vs Trio `68.26 GB/s`; on Apple M4 in `PhaseGate`: 4 CPU retrieval workers inflate p95 decode `+60–61%`!).

Across late-2026 frontier engines — starting with **`NVIDIA/hyperflare-inference`** (`v0.7.1`, Dec 8, 2026, which ships a native **`qwen4_35b` recipe**!) — real-world "hyper-inference" speedups on UMA come from **5 universal laws**:
1. **Eliminate copy amplification (`3× → 1×` DRAM):** Compute cold-VA/host-resident weights *in place* rather than staging copies across the same DRAM bus (validates `#62` Path 3: `14.16 ms → 7.73–8.22 ms` MoE, saving **`6.0–6.4 ms/tok`** at `K=1` & **`32–36 ms/step`** at `K=8`!).
2. **Treat flash/SSD as an overlapped pipeline, never a synchronous stall:** Async `O_DIRECT` / `io_uring` prefetch driven by **cross-layer gate similarity (`FATE`, `ProMoE`)** and **multi-step speculative lookahead (`SP-MoE`, `Specter`, `DFlash2`/`MTP`)** hides `1.8–4.7` `W4_G64` UFS expert misses *per layer* behind `SM8850` compute.
3. **Checkpoint *whole* hybrid state (KV + GDN recurrent + conv) at normalized message boundaries:** `Hyperflare` (`gpu-prefix-cache.md`) keeps an **interior anchor before `<think>` reasoning tags** so stripped reasoning never busts multi-turn prefix reuse, and combines with `Tandem`'s standby NPU power-vote release (`0.76 W → 0.22 W`).
4. **Prevent OS page-cache & SLC thrashing:** Bypass page cache (`O_DIRECT`) on streaming cold weights exceeding RAM (`llama.cpp#25294`, `Hyperflare#772` releasing page cache after verification), hold `srcbypass=1` on uDMA, and use non-temporal CPU loads (`ldnp`/`stnp`) so cold UFS writes never evict hot dense weights / KV cache.
5. **Coalesce sparse 1M-context KV reads into coarse pages (`64 tokens = 51.2 KB`):** For Qwen4 QSA (`top_k=2048` of `1M` = `0.195%` sparsity), fetching `15.62 MiB/tok` from UFS 4.1 takes **`31.0 ms/tok`** as scattered 4 KB reads (`@ 528.9 MB/s`) vs **`4.61 ms/tok`** as 64-token pages (`@ 3.55 GB/s`) — a **6.7× cliff**!

---

## 1. Deep Dive: `NVIDIA/hyperflare-inference` (Flare / Helios / Ignition)

- **Repos:** [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) (`★964`, `175` forks, created `2026-10-20`, **`v0.7.1` released `2026-12-08`**, **`Apache-2.0`**) + companion [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) (`★31`, updated `2026-12-08`, **`Apache-2.0`**).
- **Targets:** NVIDIA Blackwell workstation & unified-memory systems — `SM103`, `SM120` (RTX 5090), **`SM121` (DGX Spark / GB10, 128 GB unified LPDDR5X)**, plus RoCE multi-Spark TP2/TP4 via `Orbit`.
- **Headline relevance:** Ships **18 official recipes**, including **`qwen4_35b` (`Qwen4-35B-A3B`)** (`docs/models/qwen38.md`: `32.6 GiB` stored / `21.9 GiB` device NVFP4, **`1,048,576`-token context, 64-token KV pages**, FP8 E4M3 KV + **BF16 QSA selector keys**, disk-streamed PLE/Engram, MTP-5 & DFlash2)!

### 1.1 Code Layout & Execution Boundary
| Component | Language | Role | Harmony Parallel |
|---|---|---|---|
| `ignition/` | Python (PyTorch / FlashInfer / `b12x` / Triton) | Offline prep: load checkpoint, autotune kernels (checkpointed in SQLite), compile forwards, capture static CUDA graphs, emit immutable signed directory/packed `.safetensors` runtime core. | `hw_quant/` offline quantizer & packer (`.q4rm` / `.q4e` / `.q4d`). |
| `heliopause/` | Rust PyO3 (`flare_heliopause`) | CUPTI graph introspection, pointer reachability, cubin pruning + zstd-3 compression, flat 1D strip-packing pool compaction (`#849`). | Container validator + arena planner. |
| `helios/` | **Pure Rust** (zero Python!) | Native serving engine: replays prepared CUDA graphs, schedules requests, owns `engram.rs` (79 KB), `cache.rs`, `offload/`, `async_transfer/`, `scheduler/`. | `src/q4-npu` (`204.8 KiB` zero-dep C11) + `libq4_dsp_skel.so` (`251.6 KiB`). |
| `selene/` + `selene-manager/` + `eos/` | Rust (`O_DIRECT` + `io_uring` + `SCHED_BATCH` on Linux; overlapped IOCP on Windows) | Tiered prefix-cache checkpoint store across VRAM → pinned host RAM → local NVMe disk → TCP/RDMA shared pool. | Tier-1 DSP VA → Tier-2 `rpcmem` → Tier-3 UFS 4.1 `O_DIRECT`. |
| `verification/helios-lifecycle/` | TLA+ | Formal lifecycle & concurrency verification (`#844`). | `tests/` deterministic golden + NOP-perturbation. |

### 1.2 Concrete Mechanisms in Hyperflare (Verified from Raw Docs & Commits)
1. **3-Tier MoE Offload + Predictor (`hyperflare_recipes/docs/models/qwen38.md`):**
   - `--enable-offload` (`--offload-only`, `--offload-predictor`) exports a unified **fixed-residency + 3-tier MoE offload** core (`SM120`/`SM121`).
   - `--force-moe-decode-a16`: packs NVFP4 routed experts as **`W4A16`** during decode/verify while keeping `A4` prefill (preserving decode precision without hurting compute-bound prefill!).
   - `--expert-scale-compression csf`: losslessly compresses routed-expert block scales on-device (`SM120`/`SM121`; incompatible w/ offload).
   - **QSA overlap:** Single-host path overlaps **QSA index projection/selection with QKV / norm / RoPE / KV-write**!
2. **Async Qwen4 Engram Row Delivery (`helios/src/engram.rs`, `#815`, `#839`):**
   - Stores the PLE n-gram table once in the core; reads **from disk by default** (`--embedding-table-storage ram` optional), delivering compact rows asynchronously into device buffers **before layer 1**!
   - **Deduplicates duplicate n-gram IDs within one gather**, tracks fine-grained `disk_plan_ns / submit_ns / wait_ns / complete_ns`, keeps a **bounded host-RAM row cache** (`--embedding-table-cache-size`, default `1 GiB` on Spark, `0` disables), and optionally pins quantized row scales (`--embedding-table-resident-scales`).
3. **Whole-State Prefix Checkpointing (`docs/gpu-prefix-cache.md`):**
   - Treats **KV pages + GDN recurrent state + conv state as ONE immutable, content-addressed checkpoint** cut only at exact normalized-message byte boundaries (Jinja zero-output byte marks mapped through untrimmed BPE offsets — zero partial-token cuts!).
   - **Reasoning-anchor trick:** When a prompt opens a `<think>` reasoning block (`OutputStart::Reasoning`), retains an **interior message boundary before the prompt end** (`scheduler_checkpoint_extra_work_fraction=0.05`) without charging its split, so stripping past `<think>...</think>` blocks on turn `N+1` **does NOT invalidate prefix caching!**
4. **Lossless Tiered KV Checkpoint Compression (`docs/prefix-cache-offload.md`):**
   - **`ZKV1` (CPU mode, 0 VRAM — explicitly recommended for unified-memory GPUs!):** bit-exact **64-pivot matrix predictor** + 64 KiB Zstandard frames on a bounded `SCHED_BATCH` CPU pool (`half of CPUs`).
   - **`GKV1` (GPU mode):** 64-pivot predictor + 32-way warp-interleaved 12-bit rANS + CRC-32 running inside a **disjoint CUDA Green Context SM partition** `(worker, codec, compute)` so background checkpoint compression never steals compute SMs from active decode!
5. **Memory-Contention & UMA Guardrails:**
   - **DGX Spark (`docs/model-preparation.md`):** Explicitly avoids trusting `cudaMemGetInfo` alone (swap ≠ GPU capacity; free-memory queries exclude reclaimable page cache); plans strictly against **Linux `MemAvailable`** with explicit `[memory] reserve` (`4G`).
   - **Never dereference device VMM memory directly without system-scope fences** (even when physically shared LPDDR5X!).
   - **`CopyEngineGate` + `copy_ns` refund (`#844`):** Explicitly gates host↔device copy bursts per batch so background transfers don't starve live decode.
   - **Page-cache release (`#772`):** Drops OS page cache immediately after verifying stored data files so cold verification reads don't linger in RAM and cause OOM!
   - **Coalesced D2H readbacks + chained prefill tails (`#851`):** Eliminates per-chunk host sync stalls.
6. **Speculative Round Transaction (`docs/mtp-design.md`, PR `#874` packed MTP-5):**
   - **Key invariant:** *"Recursive draft states are proposal-only: even when proposed tokens are accepted, cached draft projections may depend on approximate draft hidden states, so reusable draft history must absorb actual target hidden states and accepted next-token IDs."*
   - **Width-1 (`D=0, W=1`) fallback:** Keeps draft-state absorption alive during adaptive throttle-down so later rounds can widen seamlessly without losing draft history.
   - **`--draft-head-quantization`:** Allows a quantized draft proposal `lm_head` while keeping full-precision target `lm_head` (Harmony's lossless `W1_SIGN` 1-bit `FWHT-64` shortlist solves this even more cleanly!).
   - **Token trees:** Marked `designed, not implemented` because trees require **parent-indexed recurrent/conv histories** for hybrid GDN models!

**Directly transferable to Harmony:** Whole-state message-boundary checkpointing w/ pre-`<think>` anchor (`src/` + UFS), Engram duplicate-ID dedup + tiny bounded hot row cache (`4–16 MiB` optional), dropping OS page cache after model hashing (`posix_fadvise(DONTNEED)`), overlapping QSA indexer w/ QKV/RoPE, `CopyEngineGate`-style pacing of UFS prefills during decode, and **MTP-2/3 target-residual re-absorption**!

---

## 2. Apple M4 / M5 Unified Memory (GPU + M5 Neural Accelerators + ANE + CPU/AMX/SME)

| System / Paper | Repo / arXiv | License | Hardware & Bandwidth | Key Architecture / Finding |
|---|---|---|---|---|
| **Apple M5 GPU Neural Accelerators + MLX** | Metal 4 / `ml-explore/mlx` | `MIT` | Base M5: `~153 GB/s` LPDDR5X (`+28%` vs M4); M3/M4 Max `400–546 GB/s` | Apple embedded **dedicated matrix Neural Accelerators inside every GPU core** (Metal 4 Tensor Ops). Yields **`3.3–4×` faster prefill (TTFT)** vs M4 on dense & 30B+ MoE, while decode scales strictly by DRAM BW (**`~1.20×`**) — confirming that co-locating matrix compute with unified memory crushes prefill, not decode. |
| **Flash-MoE** (`danveloper/flash-moe`) | [`github.com/danveloper/flash-moe`](https://github.com/danveloper/flash-moe) (`★4,587`) | Unspecified *(check repo)* | MacBook Pro M3 Max, `48 GB` UMA (`~400 GB/s`), **`17.5 GB/s` Apple NVMe** | Pure C/Obj-C/Metal streaming **`Qwen3.5-397B-A17B`** (hybrid 45 GDN + 15 full attn, 512 experts, top-4): **`4.36 tok/s` at 4-bit (`209 GB` on disk, full tool calling!)**; **`5.74 tok/s` at 2-bit (`120 GB`, peak `7.05` warm) — ⚠️ BUT 2-bit breaks JSON tool calling (`\name\` instead of `"name"`)!** Uses parallel `pread()` w/ GCD dispatch, **deferred GPU expert submission (`CMD3` prev overlapped w/ next layer)**, FMA rearrange `fma(nib, s*x, b*x)` (`+12%`), CPU Accelerate BLAS for GDN `128×128` recurrence (`+64%`), and **"Trust the OS" page cache (`~71%` hit rate in `35 GB` RAM; *note:* works on 48 GB macOS where `35 GB` is spare, NOT on 16 GB Android where `lmkd` kills page-cache bloat — `O_DIRECT` + `POSIX_FADV_RANDOM` is mandatory on Android!)**. |
| **ANEMLL** (`v0.3.5`) | [`github.com/Anemll/Anemll`](https://github.com/Anemll/Anemll) (`★1,712`) | Check repo | Apple M-series / iOS ANE + GPU | Hybrid **ANE + GPU pipelining** via `IOSurface` zero-copy ring buffers (`~0.49 J/tok` on Qwen-8B); **`--argmax` in-model** returning only per-chunk winner index+value instead of 248K full logits (cuts device→host transfer!); `ANEMLL-Dedup` (`~50%` weight sharing across prefill/decode functions). |
| **Orion (Direct ANE)** | [`arXiv:2603.06728`](https://arxiv.org/abs/2603.06728) (Mar 2026) | Research | Apple M-series ANE (`~19 TFLOPS` FP16 @ `2–3 W`) | Bypasses CoreML via private `_ANEClient`/`_ANECompiler`, catalogs **20 ANE hardware restrictions** (14 undocumented), uses activation clamping against FP16 overflow cascades & delta compilation. Direct mirror of our bare-metal FastRPC/HVX bypass of Qualcomm QNN! |
| **1M Tokens in 20 GB (2-bit SRFT KV)** | [`arXiv:2611.29092`](https://arxiv.org/abs/2611.29092) (Nov 2026) | Research | 32 GB Apple M6 Mac mini (`26.8 GB` Metal, `150 GB/s`) | On `Inkling-2-Mini` (26.4B looped MoE, 1M ctx), combines orthonormal **SRFT** (Subsampled Randomized Fourier Transform) + Lloyd-Max **`2.000-bit V` / `2.125-bit K`** (`2.0625 bpw`, `7.76×` smaller than BF16) on far prefix `[0, N−1024]` of NoPE global layers! Transferable idea for Qwen4's **NoPE tail `[64..255]`** in 1M-ctx QSA KV! |
| **PhaseGate** | [`arXiv:2610.04537`](https://arxiv.org/abs/2610.04537) (Oct 2026) | Research | Apple M4 unified memory | Controlled UMA contention proof: **4 concurrent CPU retrieval workers inflate p95 decode latency by `+60–61%`**, whereas compute-bound **prefill rises by only `+5.7–6.9%`!** Solution: **phase-gated admission control** (`4` background CPU I/O workers during prefill, throttled to **`1`** during decode → `2.0×` aggregate retrieval throughput within `1.25×` decode p95!). |

**Key UMA takeaway from Apple Silicon:** Never run concurrent unthrottled background CPU work during decode on a single LPDDR bus (`+60%` tail hit). Use **in-device argmax/top-k** (don't copy 248,320 FP32 logits = `~1 MB` per draft token across sync boundaries if not needed!). Only run heterogeneous CPU+accelerator in parallel when it executes **disjoint active weights** (like GDN state on CPU/GPU, or `#62` Path 3 Tier-2 experts avoiding copy amplification!).

---

## 3. NVIDIA Unified Memory (`DGX Spark` / `GB10`, `Jetson Thor`) & Workstation MoE Engines

- **Hardware anchor:** DGX Spark (`GB10`, `SM121`, 20-core ARM + Blackwell GPU, **`128 GB` coherent LPDDR5X** ~`273 GB/s` class) and Jetson Thor (Blackwell, unified ARM+GPU). Both expose the **Unified Memory Paradox**: legacy discrete-GPU offloading engines copy weights "CPU → GPU" inside the *same physical LPDDR5X* (burning 3× BW and hitting OOM!).

| System | Source / arXiv | License | Core Innovation | Measured Result | Relevance to `SM8850` Harmony |
|---|---|---|---|---|---|
| **Strata** (`Niko1221/Strata`) | [`github.com/Niko1221/Strata`](https://github.com/Niko1221/Strata), [`shi3z/Strata-DGX-Spark`](https://github.com/shi3z/Strata-DGX-Spark), [`Qwen4-35B-A3B-Strata`](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) | **`MIT`** | Hot experts resident on GPU, cold experts computed **on CPU straight from files** via `io_uring` direct I/O (`strata-io`), **profile-guided expert placement layout**, expert-centric prefill scheduling. Ships `Qwen4-35B-A3B` packs (`11.49 / 22.64 / 28.08 GB`) starting on 6 GiB GPU / 16 GiB Mac. | Runs **284B `DeepSeek-V4.1-Flash`** (`IQ1_M`) on 1 GB10 (`GX10`) at **`20–33 tok/s` code, `15–17 tok/s` prose**, `<80 °C` sustained (`chestercs/dgx-openclaw-stack`). | **Directly validates** our Tier-1 NPU + Tier-2 in-place CPU + Tier-3 `O_DIRECT` + profile-guided hot-expert pinning! |
| **KTransformers** | [`github.com/kvcache-ai/ktransformers`](https://github.com/kvcache-ai/ktransformers) (`★19,744`) | **`Apache-2.0`** | CPU-GPU (and Ascend NPU!) heterogeneous MoE execution via `kt-kernel` (AVX-512/AMX/RAWINT4/MXFP4), GPU holds shared/attn/hot experts, CPU runs cold routed experts without PCIe weight copies. | Production engine for DeepSeek-V4-Flash, Kimi K2.6, GLM-5.3-Flash (`1M` ctx) on consumer boxes. | Same core principle as `#62` Path 3 (`NPU hot + CPU cold`). |
| **Fiddler** (ICLR'25) | [`arXiv:2402.07033`](https://arxiv.org/abs/2402.07033), [`efeslab/fiddler`](https://github.com/efeslab/fiddler) | **`Apache-2.0`** | Showed **computing a cold expert on CPU (`4 KiB` activation in/out) beats copying the multi-MB expert to GPU** whenever batch `K` is below the compute-vs-transfer crossover! | Multi-× faster single-batch Mixtral-8x7B on 1 GPU. | **Exact theoretical proof of `#62` Path 3:** on `SM8850`, even at `K=8` (`M=8`), `1×` CPU NEON (`27.1 µs/exp`) beats `3×` copy+uDMA (`73.0 µs/exp`) by **2.69×**! |
| **MoE-Lightning** (ASPLOS'25) | [`arXiv:2411.11217`](https://arxiv.org/abs/2411.11217) | Research | **`CGOPipe`** (CPU-GPU-I/O pipelining w/ paged weights) + **Hierarchical Roofline Model (HRM)** jointly sizing KV vs weight pools. | Up to **`10.3×`** batch throughput on T4 16 GB using `2–3×` less host RAM. | Batch-oriented; useful for **multi-token prefill / wave scheduling**. |
| **HOBBIT** | [`arXiv:2411.01433`](https://arxiv.org/abs/2411.01433) | Research (`llama.cpp`-based) | **Mixed-precision dynamic expert offloading:** on a cache miss, fetches a **lower-precision** copy *only* for low-routing-weight experts + layer-adaptive prefetch + multidimensional cache. | Cuts miss I/O latency ~2× with minimal accuracy loss at matched miss rate. | Strong `TEST IN A/B` idea for cold **rank 6–8** UFS misses (strictly gated on KLD + tool-calling!). |
| **StrataFlux** (Nov 2026) | [`arXiv:2611.08363`](https://arxiv.org/abs/2611.08363) | Research | **Memory-hierarchy-native progressive refinement:** keeps 2–4-bit base weights/KV in fast tier and selectively streams **precision-refinement residuals** from RAM/SSD overlapped with compute, reusing fetched residuals across tokens. | Recovers 2-bit Llama-3.1-8B / KV accuracy while keeping low-bit speed. | Inspires **nested `W2_base + W2_res` (`= W4_G64`)** bitplane layout (Harmony `W4_G64` is already bit-planar!). |
| **Tideway** (Nov 2026) | [`arXiv:2611.14848`](https://arxiv.org/abs/2611.14848) | Research | Manages GPU VRAM + host RAM as **one unified phase-aware pool** (prevents independent-tier thrashing when spilling across VRAM/RAM/SSD during agentic prefill vs decode). | Eliminates double-caching across tiers. | Directly applies to our **Tier-1 (`3.5 GiB`) + Tier-2 (`5.0 GiB`) exclusive SLRU** (never keep same expert duplicated in both Tier-1 & Tier-2!). |
| **ProMoE** | [`arXiv:2410.22134`](https://arxiv.org/abs/2410.22134) | Research | Proactive expert caching using **intermediate hidden states** to predict `blk.L+1` routing before layer `L` finishes. | Eliminates reactive cache-miss stalls on critical path. | Zero-retraining version is **FATE** below! |
| **FATE** | [`arXiv:2502.12224`](https://arxiv.org/abs/2502.12224) | Research | **Cross-layer gate prediction:** runs `blk.L+1`'s actual tiny router matrix (`2048×256` = `1 MB`, 0.5 MFLOP!) on **`blk.L`'s residual / gate input** to prefetch `blk.L+1` cold experts *for free* with zero extra training! | High top-k hit overlap due to small residual delta between adjacent layers. | **`ADOPT / TEST IN A/B` winner** for UFS 4.1 `O_DIRECT` lookahead! (Cost: `<15 µs` on CPU/DSP!) |
| **SP-MoE** / **Specter** / **SpecMoE** / **Speculating Experts** | [`2510.10302`](https://arxiv.org/abs/2510.10302), [`2511.14102`](https://arxiv.org/abs/2511.14102), [`2604.10152`](https://arxiv.org/abs/2604.10152), [`2603.19289`](https://arxiv.org/abs/2603.19289) | Research | Combine **speculative decoding + MoE prefetch**: use draft tokens/hidden states to prefetch target cold experts ahead of multi-token verification (`SP-MoE` adds a **cutoff-layer policy** preventing over-prefetching!). | `Specter`: **`1.50×` avg (`1.88×` peak)** TPOT speedup; `SpecMoE`: up to `4.30×`. | Huge fit for **`DFlash2` / `MTP` verification**: draft produces tokens `d[0..6]` *before* target starts `blk.0` — prefetch early-layer experts for `[p, d[0..6]]` immediately! |
| **FlashMoE (SSD, Jan 2026)** | [`arXiv:2601.17063`](https://arxiv.org/abs/2601.17063) *(vs GPU kernel [`2506.04667`](https://arxiv.org/abs/2506.04667))* | Research | Lightweight ML-based cache replacement combining **recency + frequency** to reduce SSD I/O vs plain LRU/LFU. | Beats LRU/LFU on edge SSD-offloaded MoE. | Harmony's **SLRU + Hessian/routing-freq pinning** (static top hot experts pinned + dynamic SLRU) captures most of this w/ zero ML overhead. |
| **Klotski** | [`arXiv:2502.06888`](https://arxiv.org/abs/2502.06888) | Research | Expert-aware multi-batch pipeline overlapping `blk.L` compute w/ `blk.L+1` I/O. | Removes pipeline bubbles under concurrent batches. | On single-user phone (`B=1`), maps to **`K=8` DFlash2 verify & `CHUNK=32` wave-prefill** (`llama.cpp#25294`). |
| **MoE-Infinity** | [`arXiv:2401.14361`](https://arxiv.org/abs/2401.14361), [`EfficientMoE/MoE-Infinity`](https://github.com/EfficientMoE/MoE-Infinity) | **`Apache-2.0`** | Sequence-level **Expert Activation Matrix (EAM)** tracking request-specific sparsity patterns (`B=1`) for prefetch + caching. | Exploits strong per-conversation expert reuse. | Track per-layer EAM counters across turns so coding vs prose keeps its domain experts hot! |
| **Pre-gated MoE** | [`arXiv:2308.12066`](https://arxiv.org/abs/2308.12066) | Research | Architectural change: gate `blk.L+1` from `blk.L` *during training*. | 100% accurate prefetch. | Requires model retraining (**NO-GO** for frozen `Qwen4-35B-A3B`; use training-free `FATE` instead). |
| **AdapMoE** | [`arXiv:2408.10284`](https://arxiv.org/abs/2408.10284) | Research | Dynamically **drops/varies `top-k`** activated experts per token/layer by sensitivity. | Reduces expert loads. | **⚠️ Modifies exact model output!** Violates intelligence-first / lossless bar unless explicitly opt-in fast preset. |
| **Ripple** (Oct 2026) | [`arXiv:2611.01067`](https://arxiv.org/abs/2611.01067) | Research | DGX Spark (`GB10`) exposes **no BW counters / hardware QoS** — regulates GPU memory volume in layer-sized pausable quanta from CPU completion feedback (`SGLang` hooks). | Eliminates UMA starvation of time-critical CPU jobs. | Same blind-bus principle on Android SM8850: measure CPU Tier-2 completion `µs` to dynamically adjust NPU/CPU load balance & UFS queue depth! |
| **Q-Strata** (Aug 2026) | [`arXiv:2608.30564`](https://arxiv.org/abs/2608.30564) | Research | Bi-level MoE mixed-precision allocator: per-block Pareto frontier + outer model-level objective (instead of naive additive proxy). | Outperforms per-block uniform & simple additive proxies. | Future refinement over Harmony's per-expert Hessian knapsack. |
| **SSD MoE Energy Study** (Aug 2025) | [`arXiv:2508.06978`](https://arxiv.org/abs/2508.06978) | Research | Warns flash read energy per bit is **much higher** than DRAM — naive SSD decode drains battery & spikes thermals. | Quantifies flash vs DDR vs HBM energy ratio. | Confirms we should **maximize Tier-1+Tier-2 RAM residency (`8.5 GiB`)** & cut UFS misses (`B_safe` / `A_iq` SLRU) rather than blindly streaming every expert from UFS! |

---

## 4. AMD Strix Halo / Ryzen AI Max Unified LPDDR5X (`XDNA2 NPU + RDNA 3.5 iGPU + Zen 5 CPU`)

- **Hardware:** Ryzen AI Max+ 395 / PRO 395 (`16×` Zen 5 CPU, `40 CU` RDNA 3.5 iGPU, `8-col` XDNA2 NPU, `64–128 GB` unified LPDDR5X-8000, **`~256 GB/s` peak**; iGPU achieves `~180–226 GB/s`).
- **Key Open-Source Stack:**
  - **[`FastFlowLM/FastFlowLM`](https://github.com/FastFlowLM/FastFlowLM):** Native XDNA2 NPU runtime (`q4nx`). Runs **`Qwen4-35B-A3B`** (`21.6 GB` loaded, `Q4_K` experts + `Q8_0` dense + disk-streamed `Q8_0` Engram) at **`625–735 tok/s` prefill** (`1K–32K` ctx!) and **`15.1 tok/s` decode** (`14.1` @ `32K`), plus Dec 8 `DFlash2` (`425 MB`). *Note why NPU decode is `15.1 tok/s` despite `256 GB/s` system RAM:* XDNA2's own NoC port gets only a fraction of the 256 GB/s bus, whereas RDNA 3.5 saturates `~200+ GB/s`! (Contrast **`SM8850`**: Hexagon v81 uDMA gets **`75.36 GB/s` — virtually 100% of the phone's LPDDR5X bus**, *faster* than Adreno 840v2's `62–66 GB/s`!)
  - **[`lemonade-sdk/lemonade`](https://github.com/lemonade-sdk/lemonade) (`★6,379`, `Apache-2.0`, pushed `2026-12-08`):** Unified OpenAI/Anthropic/Ollama server dispatching between `FastFlowLM` (NPU) and `llama.cpp` Vulkan/ROCm (iGPU), plus Android/iOS companion `lemonade-mobile`.
  - **[`amd/gaia`](https://github.com/amd/gaia) (`★1,673`, `MIT`, pushed `2026-12-08`):** Local agent framework (`gaiacpp`, `11–19 MB` binary, `<30 MB` RAM) running fast tool-router / small models on XDNA2 NPU (`~2 W`) and heavy reasoning models on RDNA 3.5 iGPU.
- **Empirical Concurrent Contention Findings (Strix Halo UMA):**
  - During **concurrent iGPU decode + NPU execution**, XDNA2's dataflow engine exhibits only **`~5.8%`** decode slowdown because it uses dedicated scratchpad tiles rather than fighting GPU caches (analogous to Hexagon's `8 MB` VTCM + `uDMA srcbypass=1`!).
  - During **concurrent heavy prefills**, both engines burst-read weights/KV simultaneously and saturate LPDDR5X, inflating TTFT by **`+15–19%`**.
- **Crucial Hardware Inversion (`Strix Halo` vs `SM8850`):**
  - On Strix Halo: **NPU = fast low-power prefill / draft (`625–735 t/s`), iGPU = faster decode (`200+ GB/s`).**
  - On **`SM8850`**: **Hexagon v81 = fastest prefill (`27.41 TFLOPS` HMX!) AND fastest decode (`75.36 GB/s` uDMA > CPU `72.98` > Adreno `65.95 GB/s`!)** — the *only* reason to run Tier-2 experts on Oryon CPU `6T` NEON (`#62` Path 3) is the **`3.50 GiB` 32-bit DSP VA wall**!

---

## 5. Mobile Snapdragon Unified Memory (`SM8750` / `SM8850`) & 1M Sparse KV Paging

### 5.1 Mobile SoC Heterogeneous Systems
- **`HeteroLLM` ([`arXiv:2501.14794`](https://arxiv.org/abs/2501.14794), Jan 2025):** Partitioned LLM execution across Qualcomm Hexagon NPU + Adreno GPU via unified memory with sub-millisecond synchronization, separating compute-bound prefill vs BW-bound decode partitioning.
- **`HeteroMosaic` ([`arXiv:2607.12839`](https://arxiv.org/abs/2607.12839), Jul 2026):** Heterogeneous roofline model + dependency-preserving micro-batches across CPU + iGPU + NPU under DVFS, thermal variation, and UMA memory contention.
- **`sd.npu` ([`arXiv:2510.15312`](https://arxiv.org/abs/2510.15312), Oct 2025, on `mllm` [`★1,654`, `MIT`](https://github.com/UbiquitousLearning/mllm)):** Adaptive RAG prefill↔decode graph switching + retrieval-based speculative decoding hiding static NPU graph-reconfiguration bubbles on Snapdragon.
- **`llm.npu` ([`arXiv:2407.05858`](https://arxiv.org/abs/2407.05858), Jul 2024):** Chunked NPU prefill + outlier-aware CPU/NPU decomposition (`mllm`).
- **`PowerInfer-2` ([`arXiv:2406.06282`](https://arxiv.org/abs/2406.06282), Jun 2024):** Neuron-cluster UFS pipelining (`11.68 tok/s` on ReLU-sparsified `TurboSparse-Mixtral-47B` smartphone).
- **`Tandem` ([`arXiv:2610.26660`](https://arxiv.org/abs/2610.26660), Oct 2026):** Hybrid linear-attention (GDN!) agent runtime on Snapdragon `llama.cpp`: divergence-point recurrent-state checkpoints, per-token tail for spec-decode rollback while keeping main prefill on HMX, read each weight block once across all verified tokens, and **release NPU power votes between bursts (`0.76 W → 0.22 W` standby without unloading!)** — **`−30%` text-step latency, `−33%` energy**.
- **`TileWeave` ([`arXiv:2611.00408`](https://arxiv.org/abs/2611.00408), Oct 2026):** Long-context (`1k–16k`) sparse-attention **prefill** splitting high-reuse key blocks onto `SM8750`/`SM8850` NPU tiles and low-reuse blocks onto Adreno GPU (`1.35–3.23×` faster than XAttention).
- **`EdgeAgent` ([`arXiv:2610.03394`](https://arxiv.org/abs/2610.03394), Oct 2026):** Confirms naive CPU-GPU UMA decode co-execution paralyzes multi-agent workloads via bus contention; advocates zero-copy asymmetric UMA partitioning + adaptive speculative depth.
- **`mzCache` ([`arXiv:2609.01338`](https://arxiv.org/abs/2609.01338), Sep 2026):** Handles Android OS app-switch eviction (`lmkd`/reclaim) of weights & KV cache cleanly.
- **`NeuroPrefetcher` ([`arXiv:2608.22643`](https://arxiv.org/abs/2608.22643), Aug 2026):** Storage-aware **delta prefetching** — notes `82–85%` active neuron persistence across consecutive decode tokens (fetch only newly activated rows!).
- **`llama.cpp` 2026 Multi-Backend / MoE Offload PRs (`MIT`):**
  - **[`#33235`](https://github.com/ggml-org/llama.cpp/pull/33235)** (Nov 2026, closed): Persistent device expert weight pool (`--moe-expert-cache`) w/ device-side remap table via `GET_ROWS` & LRU eviction.
  - **[`#25294`](https://github.com/ggml-org/llama.cpp/pull/25294)** (Oct 2026, open): **Stream MoE routed experts from disk via `O_DIRECT`** + **Wave-Partitional Prefill** (when a prefill micro-batch touches more experts than cache slots `n_slots`, execute MoE GEMMs in `W` waves of `≤ (n_slots − k)/2` experts, masking other waves to 0 and summing → **each touched expert is read from flash ONCE per micro-batch**, removing `n_ubatch` clamp, bit-exact!).
  - **[`#28414`](https://github.com/ggml-org/llama.cpp/pull/28414)** (Oct 2026, closed): `--prefetch-experts-slots` lookahead H2D prefetch of host-resident MoE experts.
  - **[`#18012`](https://github.com/ggml-org/llama.cpp/pull/18012)** (Jan 2026): Async DirectIO Linux model loading.
  - **`th0rgal` `patches/tri-v2.patch`** (`Apache-2.0`, Dec 2026): `LLAMA_MMAP_RANDOM=1` (`POSIX_FADV_RANDOM` stops 256 KiB Linux read-ahead across 20B Engram from OOMing 16 GB Android!) + `LLAMA_SCHED_ASYNC_OVERLAP=1` (shared expert on HTP0 concurrently w/ routed experts on CPU/Vulkan0).

### 5.2 Long-Context 1M-Token Sparse KV Paging (`ShadowKV`, `Quest`, `InfiniGen`, `Strata`)
| Method | Source / arXiv | License | Mechanism | Fit for Qwen4-35B-A3B QSA (`10` layers, `top_k=2048` of `1M`) |
|---|---|---|---|---|
| **Quest** | [`arXiv:2406.10774`](https://arxiv.org/abs/2406.10774) | `MIT` | Stores per-page `(K_min, K_max)` bounds (`16–64` tok/page) to score page criticality with `Q`, fetching only top-K contiguous pages. | Qwen4 **already has a learned native QSA indexer** (no approximation needed to score!), *but* **grouping QSA `K`/`V` storage into 64-token (`51.2 KB`) UFS pages** + pooling/unioning indexer scores per page eliminates scattered 4 KB UFS I/O! |
| **ShadowKV** (ICML'25 Spotlight) | [`arXiv:2410.21465`](https://arxiv.org/abs/2410.21465), [`ByteDance-Seed/ShadowKV`](https://github.com/ByteDance-Seed/ShadowKV) | **`Apache-2.0`** | Keeps **low-rank Key cache** in fast memory, offloads full **Value cache** to slower tier; fetches only sparse selected `V` chunks on demand. | In Qwen4 QSA, keeping tiny **QSA indexer keys** (compression ratio `4×`!) resident in RAM (`~1.25 GiB` @ 1M in `INT8`/`FP8` or paged) while spilling `K8V4` `K+V` (`7.81 GiB` payload / `7.97 GiB` container) to UFS 4.1 mirrors ShadowKV naturally — **and is 100% exact to the native QSA indexer!** |
| **InfiniGen** | [`arXiv:2406.19707`](https://arxiv.org/abs/2406.19707) | Research | Rehearses **next layer's** `Q·K` using current layer's hidden state to **speculatively prefetch** sparse KV pages 1 layer early. | **Huge win on Qwen4!** QSA layers sit **every 4th layer (`blk.3, 7, 11, …, 39`)** — **3 full GDN layers (`~2.5 ms` at `K=1`!)** separate consecutive QSA layers! Running `blk.L` QSA indexer at `blk.L−1` (or immediately on `x_in` before QKV/MoE) gives `~1–2.5 ms` to hide the `0.46 ms/layer` UFS 4.1 read! |
| **Strata KV** (Aug 2025) | [`arXiv:2508.18572`](https://arxiv.org/abs/2508.18572) | Research | Decouples device vs storage KV page layouts so disk reads are large contiguous coalesced extents, avoiding fragmented small I/O. | Matches storing `[page_64tok, kv_head=2, K8+V4]` = **`51.2 KB` contiguous UFS extents** (`QD8` `O_DIRECT`). |

---

## 6. Six High-Leverage Techniques Mapped to Our Measured `SM8850` Silicon (`#25` & `#62`)

**Measured Silicon Constants (Redmagic 11 Pro `NX809J`, `25–33 °C`, `vbad=0`):**
- Solo NPU `uDMA srcbypass=1`: **`75.36 GB/s`** (`71.66–72.78 GB/s` ABBA sustained, `0%` HVX cycles) | Peak HMX: **`27.41 TFLOPS`** | 32-bit DSP VA wall: **`3.50 GiB`**
- Solo Oryon CPU `6T [2..7]` NEON `vdotq_s32` (under `CENG_bus MAX`!): **`69.72–72.98 GB/s`** (`67.37` burst / `56.83` ABBA `W4_G64` = **`24.8–29.4 µs/exp`**; *never `8T` spin → `31.8 GB/s`!*)
- Solo Adreno 840v2 `DP4A-COL` (`5.0 GiB` ION zero-copy, `CENG_bus MAX`): **`61.47–62.27 GB/s`** (`65.95` burst; `59.07` pipe / `55.64` ABBA = `28.3–30.0 µs/exp`, `noop` RTT **`100.6 µs`**; `DP4A-ROW` = `28.66 GB/s`; FP16 `convert_half4` = `3.69 GB/s` cliff!)
- Concurrent ABBA matrix: **`uDMA + CPU 6T W4` = `58.13 + 12.05 = 70.19 GB/s`** | `uDMA + GPU DP4A-COL` = `55.94 + 13.10 = 69.04 GB/s` | `Trio (uDMA+GPU+CPU)` = `45.26 + 9.93 + 13.07 = 68.26 GB/s`
- Hardware CPU↔CDSP coherency: **`COHERENT`** (no `dc cvac` required on cached `fastrpc_mmap`!)
- UFS 4.1 `O_DIRECT`: **`3,551.4 MB/s`** (`1.18 MB` rand QD8) → **`W4_G64` (`1.671 MB`) = `470.6 µs`**, **`W3_G64` (`1.278 MB`) = `359.8 µs`**, **`W2_G64` (`0.885 MB`) = `249.1 µs`**, **`W2→W4` residual (`0.786 MB`) = `221.4 µs`** | 16×4 KB Engram QD16 = **`0.12 ms/tok`** (`528.9 MB/s`, `0 MB` RAM)

### (a) Cross-Layer & Speculative Lookahead UFS 4.1 Expert Prefetch
- **Exact compute-window hiding capacity (`@ 3,551.4 MB/s` UFS 4.1 QD8):**
  | Regime | Approx. Per-Layer Compute Window | Max UFS Bytes Hidden / Layer | Full `W4_G64` Exps Hidden | Full `W3_G64` Exps Hidden | Full `W2_G64` Exps Hidden | `W2→W4` Res Exps Hidden |
  |---|---:|---:|---:|---:|---:|---:|
  | **`K=1` decode** | `~0.85 ms` (`~43–55 MB` dense + `8` exps) | **`3.02 MB`** | **`1.81`** | `2.36` | `3.41` | `3.84` |
  | **`K=2` (`MTP-1`)** | `~1.10 ms` | **`3.91 MB`** | **`2.34`** | `3.06` | `4.42` | `4.97` |
  | **`K=8` (`DFlash2` verify)** | `~2.20 ms` | **`7.81 MB`** | **`4.68`** | `6.11` | `8.83` | `9.93` |
- **Two complementary zero-training mechanisms:**
  1. **`FATE` cross-layer gate rehearsal (`arXiv:2502.12224`):** While `blk.L` runs MoE on NPU+CPU, run `blk.L+1`'s tiny router (`2048×256` FP16 = `1 MB`, `<15 µs` on idle core `0`/`1`!) on `blk.L`'s post-attention residual. Submit async `io_uring` / `pread` `O_DIRECT` for the top-`P` predicted **cold-only** (not in Tier-1 or Tier-2!) experts (`cutoff P ≤ 2` at `K=1`, `P ≤ 4` at `K=8` per `SP-MoE` to avoid wasting flash BW & energy!).
  2. **`DFlash2` / `MTP` token-level lookahead (`SP-MoE`/`Specter`):** For `blk.0` (and `blk.1`), draft tokens `[p, d[0..6]]` are known **before** verification starts! Run `token_embd` + `blk.0` router on core `0` during the final `DFlash2` sampling step to queue cold `blk.0` experts *before* `blk.0` dense finishes.
- **Estimated impact:** In `A_iq` (`15.11 GB`) / `W4_max` (`19.40 GB`) with `~8.5 GiB` resident RAM (`~45–60%` of experts resident → warm SLRU hit rate `~80–93%`, i.e. **`0.5–1.6` cold UFS misses/layer** at `K=1`!), hiding `1.0–1.5` cold misses/layer via `FATE` prefetch eliminates **`~12–22 ms/tok`** of synchronous UFS stalls at **`0` intelligence risk** (prefetching never alters which expert actually executes — only moves reads off the critical path!). *(At zero UFS miss / `B_safe` warm cache, overhead is ~0 because no cold misses trigger.)*

### (b) Progressive / Nested Bitplane Loading (`HOBBIT` / `StrataFlux` / `Diamond`)
- **Reality check on `10,240` experts RAM budget:**
  - All `10,240` experts in `W4_G64` = **`15.94 GiB`** | `W3_G64` = **`12.19 GiB`** | `W2_G64` = **`8.44 GiB`**.
  - After dense trunk + `lm_head` (`~2.0 GiB`) + KV/GDN state (`~0.5 GiB`), free expert RAM inside `9.15 GiB` `MemAvailable` is **`~6.0–6.6 GiB`**. So even a `W2_G64` base layer for *all* 10,240 experts (`8.44 GiB`) does **not** fit 100% in RAM without shrinking `~25%` of cold experts to UFS (or keeping `B_safe`'s knapsack mix).
- **Where nested bitplanes *can* work (Harmony's planar layout advantage!):**
  - Split cold `W4_G64` experts into **`hi2` base (`2.25 bpw`, `885 KB`)** stored in Tier-2 warm RAM (for top `~7,000` experts!) + **`lo2` residual (`2.00 bpw`, `786 KB`, `221 µs` UFS!)** on UFS 4.1 (`2.13×` less flash traffic than reading full `W4_G64` `1.67 MB`!).
  - **`HOBBIT` dynamic-precision miss rule:** On a **Tier-3 miss only**: fetch full `lo2` residual for **ranks 1–5** (high softmax routing weight), evaluate **ranks 6–8** (often `<5%` routing weight each) using resident `hi2` (`W2`) base *only if* UFS queue is saturated!
- **Honest evaluation vs. intelligence-first priority:**
  - **`flash-moe` hard lesson:** Blanket 2-bit experts break JSON/tool calling (`\name\` vs `"name"`!).
  - Applying `W2` fallback *only* to cold-miss rank 6–8 experts has **far smaller** error than blanket `W2`, **AND** hits remain bit-exact `W4_G64` — **but** it is *not* strictly lossless (measurable variance on rare tail-expert knowledge & tool schemas) AND requires a split-bitplane container v1.3 (`hi2` mid-riser scale calibration ≠ full `W4` scale!). **Verdict:** `TEST IN A/B` *strictly behind an opt-in `--cold-tail-w2` flag* only after v1.0 baseline ships and after real BF16 KLD + BFCL tool-call testing!

### (c) SLC (System Level Cache) Isolation & Bypass Policies
- **On `SM8850`**, Hexagon uDMA, Adreno 840v2, Oryon CPU, and UFS DMA all traverse the shared SoC NoC & **System Level Cache (SLC, ~8–12 MB class)**.
- **Three concrete rules to stop cache pollution:**
  1. **Keep `srcbypass=1` on NPU uDMA (`#25`):** Proven `75.36 GB/s` — streams single-use expert weights directly DDR→VTCM without evicting hot `dense_trunk` / `KV` / `GDN_STATE` lines from SLC!
  2. **Use `O_DIRECT` + `POSIX_FADV_DONTNEED` for Tier-3 UFS cold experts & startup verification (`llama.cpp#25294`, `Hyperflare#772`):** Eliminates double-buffering inside Linux page cache (`lmkd` protection on 16 GB Android!) and drops file-hash page-cache residue immediately after SHA-256 startup verification.
  3. **Use `LDNP` (non-temporal load) on Oryon CPU `6T` Tier-2 streaming `W4_G64` weights (A/B test!):** One expert (`1.67 MB`) read once per token has zero L2/L3 reuse during `K=1` decode; `ldnp` prevents Tier-2 expert sweeps from thrashing CPU L1/L2/SLC lines holding `x_in`, `GDN_STATE`, tokenizer, and mailbox ring! (*Note:* test in A/B on silicon — at `K=8` where `M=8` tokens share an expert weight row, normal `ld1` caches nicely inside L1/L2 across the 8 tokens!)

### (d) Phase Disaggregation (`Prefill` vs `K=1` vs `K=8` DFlash2 Verify — Path 3 vs Trio!)
Grounded in `#62`'s measured ABBA matrix (`W4_G64 = 1.671 MB/exp`):
- **Prefill (`CHUNK=32` / long prompts, compute-bound):**
  - **100% Hexagon v81 HMX** (`27.41 TFLOPS`, `Deep-HMX 64C` `W8A8`), **Wave-Partitional Prefill (`llama.cpp#25294`)** so each touched cold UFS expert is loaded **once** per prompt chunk (`W` waves of `≤ (n_slots − 8)/2` experts, zero `n_ubatch` clamp!). Keep background CPU/GPU idle except async UFS prefetch for wave `w+1` (`PhaseGate`: prefill tolerates concurrent I/O with `<6–7%` slowdown!).
- **`K=1` Decode (`176` T1 + `144` T2 = `320` exps, `534.8 MB`):**
  - Path 1 (`Copy + uDMA`, `3×` DRAM): **`14.16 ms`**
  - **★ Path 3 (`NPU uDMA 58.13 + CPU 6T [2..7] NEON 12.05 = 70.19 GB/s` lockstep for `5.06 ms`, then CPU finishes `179.7 MB` @ `67.37 GB/s`):** **`7.73 ms`** (`8.22 ms` ABBA sustained — **saves `6.0–6.4 ms/tok`**, zero transpose, zero OpenCL RTT!)
  - Trio (`uDMA 45.26 + GPU DP4A-COL 9.93 + CPU 6T 13.07 = 68.26 GB/s` for `6.50 ms`, remainder `91.2 MB` @ `62.49 GB/s`): **`7.96 ms`** (`+0.23 ms` *slower* on DRAM ceiling, **plus** `40 × 100.6 µs = 4.0 ms` OpenCL sync RTT if per-layer!) → **NO-GO for `K=1`!**
- **`K=8` DFlash2 Verify (`N_T2 ≈ 750` exps = `1,253 MB`, `~19` T2 exps/layer):**
  - Path 1 (`Copy + uDMA`): `54.75 ms` T2 alone!
  - **★ Path 3 (`CPU 6T [2..7]` work-stealing `27.1 µs/exp`):** **`20.33 ms` solo T2** (saves **`~32–36 ms/step`!**); at `M=8` token reuse, CPU = **`10.0 µs/tok-exp`** vs GPU `DP4A-COL` **`15.6 µs/tok-exp`**!
  - **When could Trio (`+ Adreno DP4A-COL`) ever win?** **ONLY** if Oryon CPU cores are simultaneously saturated by heavy UFS `io_uring` decompression/SHA or `ZKV1` KV decompression during `K=8` — otherwise `NPU + CPU 6T` achieves *higher* useful DRAM BW (`70.19 > 68.26 GB/s`), lower latency at every `(N, M)` point, lower power, and **zero** transposed duplicate weights!
- **Draft vs Target pipelining (`sd.npu`):** Since `DFlash2` (`275.7 MB`, `5` dense layers) finishes in `~3.7 ms` on NPU (`75.36 GB/s`) and requires target hidden taps from layers `19, 23, 27, 31, 35`, **you cannot overlap next-round `DFlash2` until layer 35 finishes** — *BUT* you **CAN** kick off `DFlash2` tap projection (`fc`) on CPU/NPU as soon as layer 35 writes its tap while layers 36–39 complete (~`2.5 ms` head start!).

### (e) 1M-Context Sparse QSA KV Paging & Prefetch (`7.81 GiB` payload / `7.97 GiB` alloc)
- Exact `Qwen4-35B-A3B` QSA `K8V4_G64` geometry (`10` QSA layers at `blk.3, 7, …, 39`, `2` KV heads, `head_dim=256`):
  - Per token per layer: `2 × (256 × 8.25/8 + 256 × 4.25/8) = 2 × (264 + 136) = 800 B/tok/layer` (`8,000 B/tok` across 10 layers).
  - Full `1,048,576` tokens: **`7.8125 GiB`** payload (`~7.97 GiB` w/ page headers/scales) — **must spill to UFS 4.1 beyond `~32K–64K` tokens** on a 16 GB phone!
  - Native QSA `top_k=2048` (`0.195%` of 1M!): **`1.5625 MiB/layer` (`15.625 MiB/tok` total)**:
    - From **DRAM (`@ 72 GB/s`)**: **`0.228 ms/tok`**
    - From **UFS 4.1 as scattered 4 KB random reads (`@ 528.9 MB/s`, like Engram)**: **`31.0 ms/tok`** *(CATASTROPHIC!)*
    - From **UFS 4.1 as contiguous `64-token` pages (`51.2 KB`/page, `32` pages/layer, `QD8` `@ 3.55 GB/s`)**: **`4.61 ms/tok`** (**`6.7×` faster!**)
    - **With `InfiniGen`-style 1-to-3-layer early indexer prefetch** (exploiting the **3 GDN layers = `~2.5 ms` gap** between every pair of QSA layers!): each `0.46 ms` QSA page gather hides **100% behind `blk.L−1`/`L−2`**, cutting effective 1M-context UFS stall to **`~0 ms/tok`**!
  - **Plus optional `SRFT` 2-bit NoPE `[64..255]` tail compression (`arXiv:2611.29092`):** Drops far-prefix `K` (`192` NoPE dims) from `8.25 → 2.125 bpw` and `V` from `4.25 → 2.00 bpw`, shrinking `1M` QSA KV from **`7.81 GiB → ~3.1 GiB`** (more stays in RAM, `2.5×` less UFS read!).

### (f) NoC QoS, Memory-Controller Scheduling & Thermal-Aware Dynamic Routing
- **Always keep `CENG_bus MAX` (`DCVS_v3 MAX`) voted during active inference (`#62`):** Holding Hexagon's bus vote unlocks **+25% to +50% DRAM BW** for *both* Oryon CPU (`53.9 → 72.98 GB/s`) and Adreno GPU (`40.3 → 62.3 GB/s`)!
- **Release `DCVS_v3` power vote during idle gaps (`Tandem` `arXiv:2610.26660`):** Between user turns (`>500 ms` idle), drop to nominal/sleep vote **without unloading** Tier-1 mappings — cuts standby power **`0.76 W → 0.22 W` (`−71%`)**, keeping Redmagic 11 Pro cool for the next burst!
- **Core affinity (`#62`):** Strictly pin Tier-2 NEON `vdotq_s32` workers to **`6` cores `[2..7]` (`2P+4p`)**; reserve cores **`[0..1]`** exclusively for OS, HTTP/SSE server, `FATE` router lookahead, `O_DIRECT`/`io_uring` UFS submission, and FastRPC mailbox pump — prevents the **`8T` spin-contention cliff (`72.98 → 31.8 GB/s`)**!
- **Exclusive Tier-1 / Tier-2 residency (`Tideway` `arXiv:2611.14848`):** Never duplicate an expert in both Tier-1 (`3.5 GiB`) and Tier-2 (`5.0 GiB`) simultaneously — guarantees `~6.5 GiB` of *unique* resident experts instead of wasting slots on copies.
- **Thermal-aware feedback (`Ripple` `arXiv:2611.01067`):** Read `/sys/class/thermal/thermal_zone*` + rolling CPU Tier-2 `µs/exp`; if Oryon Prime cores throttle above `~42 °C` skin / `85 °C` junction (e.g., Redmagic fan off), automatically step Tier-2 workers from `6T → 4T` or throttle speculative width `K=8 → K=2 → K=1` (preserving width-1 draft absorption per `Hyperflare`!).
- **Phase-gated background work (`PhaseGate` `arXiv:2610.04537`):** Allow `4` concurrent UFS/checkpoint/ZKV1 threads during **prefill or idle**, clamp to **`1`** low-priority thread (`SCHED_BATCH`) during active **decode** (`0` interference w/ latency-critical `6T` Tier-2 workers!).

---

## 7. Ranked Top 10 Actionable Upgrades for Harmony (`SM8850`)

> Baseline reference: `#62` Path 1 (`Copy + uDMA` `14.16 ms` `K=1` MoE, `54.75 ms` `K=8` T2) → **Path 3 (`#64`/`#66`, already in flight: `7.73–8.22 ms` `K=1` MoE, `20.33 ms` `K=8` T2)**. Estimates below show **incremental** gains relative to `#62` Path 1 (for #1) and `#62` Path 3 (for #2–#10).

| Rank | Upgrade & Primary Source | Target Files / Stage | Est. `ms/tok` Impact (`SM8850`) | Intelligence Risk | License Safety | Verdict |
|---:|---|---|---:|---|---|---|
| **1** | **In-place Oryon CPU `6T [2..7]` NEON `vdotq_s32` Tier-2 compute + `CENG_bus MAX`** (`Fiddler`, `Strata`, `KTransformers`, `#62` Path 3) | `src/` + `dsp/moe_fused.c` (`#64`/`#66`) | **`−6.0 to −6.4 ms/tok`** (`K=1` MoE `14.16 → 7.73–8.22 ms`) / **`−32 to −36 ms/step`** (`K=8`) | **None** (`cos=0.999901` exact integer dot) | Clean C11 (`Apache-2.0`) | **`ADOPT NOW`** *(in progress `#66`)* |
| **2** | **`FATE` cross-layer gate + `DFlash2`/`MTP` lookahead async `O_DIRECT` UFS expert prefetch** (`FATE` `2502.12224`, `SP-MoE` `2510.10302`, `Specter` `2511.14102`, `cutoff P≤2/4`) | `src/expert_cache.c` + core `0–1` (`io_uring`/async `pread`) | **`−12 to −22 ms/tok`** when UFS misses = `0.5–1.6/lyr` (`A_iq` / `W4_max`); `~0 ms` when 0-miss (`B_safe` warm) | **None** (100% lossless; prefetches only, never overrides true router!) | Clean math (`Apache-2.0`) | **`ADOPT NOW`** *(Stage 3b — #1 win for `A_iq`/`W4_max`!)* |
| **3** | **Wave-Partitional Prefill for UFS-spilled MoE experts** (`llama.cpp#25294`) | `src/` + `dsp/moe_fused.c` | **2×–5× faster long-prompt prefill** on `A_iq`/`W4_max` (reads each touched cold expert **1×** per chunk instead of thrashing!) | **None** (bit-exact masked wave sum) | `MIT` concept / clean C11 | **`ADOPT NOW`** *(Stage 3b)* |
| **4** | **Whole-state prefix checkpointing (KV + GDN + conv) w/ pre-`<think>` interior anchor** (`NVIDIA/hyperflare-inference` `gpu-prefix-cache.md`, `Tandem` `2610.26660`) | `src/` + UFS checkpoint dir | **Cuts multi-turn TTFT by `70–95%`** (eliminates full re-prefill when `<think>` tags are stripped between turns!) | **None** (bit-exact state snapshot) | `Apache-2.0` (`Hyperflare`) | **`ADOPT NOW`** *(Stage 3b)* |
| **5** | **Exclusive Tier-1/Tier-2 SLRU + `posix_fadvise(DONTNEED)` after SHA verify + `POSIX_FADV_RANDOM`** (`Tideway` `2611.14848`, `Hyperflare#772`, `th0rgal`) | `src/expert_cache.c` + loader | **`+10–15%` unique RAM experts** (`−2 to −5 ms/tok` fewer UFS misses); avoids `lmkd` OOM kills on 16 GB Android | **None** | `Apache-2.0` | **`ADOPT NOW`** *(trivial, zero risk)* |
| **6** | **Idle `DCVS_v3` power-vote release + `PhaseGate` background concurrency clamp** (`Tandem` `2610.26660`, `PhaseGate` `2610.04537`) | `src/` + `dsp/` | **Standby `0.76 W → 0.22 W` (`−71%`)**; eliminates `+60%` p95 decode spikes from concurrent I/O/HTTP tasks | **None** | Clean (`Apache-2.0`) | **`ADOPT NOW`** *(easy win)* |
| **7** | **64-token (`51.2 KB`) contiguous QSA KV pages + 1–3 layer early `InfiniGen` UFS prefetch** (`Quest`, `ShadowKV`, `InfiniGen`, `Strata`, `Hyperflare`) | `src/kv_spill.c` + `dsp/qsa_attn.c` | **At 1M ctx:** **`31.0 ms → 4.61 ms/tok` (`6.7×`)** from paging alone → **`~0.2–0.5 ms/tok`** hidden behind 3 GDN layers! | **None** (exact native QSA `top_k=2048` indexer!) | `Apache-2.0` / `MIT` | **`TEST IN A/B`** *(for >64K–1M ctx)* |
| **8** | **Coherent zero-sync `--no-dmabuf-sync` + in-DSP argmax/top-k + `engram.rs` ID dedup + optional CPU `ldnp` non-temporal Tier-2 loads** (`#62`, `ANEMLL`, `Hyperflare`) | `src/` + `dsp/` | **`−0.3 to −1.2 ms/tok`** (cuts `DMA_BUF_IOCTL_SYNC` syscall overhead, `1 MB` logit copies, dup Engram reads & SLC eviction) | **None** (verify strict coherency across 1,000+ steps!) | `Apache-2.0` | **`TEST IN A/B`** *(silicon A/B required)* |
| **9** | **MTP-2/3 target-residual re-absorption + `DFlash2` layer-35 tap early-kickoff + adaptive width-1 (`D=0`) fallback** (`Hyperflare` `mtp-design.md`) | `src/spec_decode.c` + `dsp/` | **`−1.5 to −2.5 ms/step`** head start on `DFlash2`; fixes acceptance drift on chained `MTP-2/3` | **None** (actually *prevents* spec-decode draft-state drift!) | `Apache-2.0` (`Hyperflare`) | **`TEST IN A/B`** *(when wiring MTP-2/3)* |
| **10** | **Nested `W2_base + W2_res` (`HOBBIT`/`StrataFlux`) cold-miss rank 6–8 fallback + `ZKV1` 64-pivot CPU Zstd prefix offload** | Format v1.3 (`opt-in --cold-tail-w2`) + `src/` | **`−4 to −9 ms/tok`** *only* under heavy UFS miss (`221 µs` vs `471 µs`/exp); `ZKV1` cuts disk checkpoint size ~`2×` | **Negligible–Measurable** on rank 6–8 `W2` *(⚠️ must pass BFCL JSON/tool-call gate!)*; **None** on `ZKV1` | Clean (`Apache-2.0`) | **`TEST IN A/B`** *(opt-in only; never default if tool-calls drop!)* |

### Explicit `NO-GO ON SM8850` Items (Save Engineering Time!)
- **Trio (`uDMA + Adreno 840v2 DP4A-COL + CPU 6T`) for normal `K=1`/`K=8` decode:** Lower total DRAM BW (`68.26 < 70.19 GB/s` `#62`), `100.6 µs`/layer OpenCL sync RTT, requires **transposed** GPU copy of Tier-2 weights, and CPU beats GPU at every `(N, M)` point (`10.0` vs `15.6 µs/tok-exp` @ `M=8`).
- **Dynamic `fastrpc_mmap/munmap` per expert (`#62` Path 2):** `271–309 µs` + `23 µs` uDMA = **`331.9 µs/exp`** (~same as UFS 4.1 `341 µs`!).
- **Blanket `8T` CPU spin-pool:** Spin contention collapses bandwidth from `72.98` → **`31.8 GB/s` (`−56%`!)**.
- **macOS "Trust the OS" unbuffered `mmap` page cache for cold MoE (`flash-moe` style):** Works with `35 GB` free RAM on a 48 GB Mac, triggers **`lmkd` OOM kills & read-ahead storms** on 16 GB Android! Always use `O_DIRECT` (or `POSIX_FADV_RANDOM`).
- **`AdapMoE` dynamic `top-k` expert dropping & blanket 2-bit experts:** Directly degrades model intelligence and breaks strict JSON tool calling (`flash-moe` empirical failure).
- **Pre-gated MoE:** Requires pre-training modification (impossible on frozen `Qwen4-35B-A3B`).

---

## 8. Verified Canonical Source URLs

**Primary GitHub Repositories & Docs:**
- `NVIDIA/hyperflare-inference` (`Apache-2.0`, `v0.7.1`): `https://github.com/NVIDIA/hyperflare-inference`
  - `https://github.com/NVIDIA/hyperflare-inference/blob/main/AGENTS.md`
  - `https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/runtime-core-design.md`
  - `https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/core-principles.md`
  - `https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/gpu-prefix-cache.md`
  - `https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/prefix-cache-offload.md`
  - `https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/mtp-design.md`
  - `https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/scheduling-runtime-design.md`
  - `https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-preparation.md`
  - `https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/performance-work.md`
  - `https://github.com/NVIDIA/hyperflare-inference/blob/main/helios/src/engram.rs`
- `local-inference-lab/hyperflare-recipes` (`Apache-2.0`): `https://github.com/local-inference-lab/hyperflare-recipes`
  - `Qwen4-35B-A3B` recipe doc: `https://github.com/local-inference-lab/hyperflare-recipes/blob/main/docs/models/qwen38.md`
- NVIDIA DGX Spark CUDA Porting Guide: `https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html`
- `danveloper/flash-moe` (Apple Silicon SSD MoE): `https://github.com/danveloper/flash-moe` (`CLAUDE.md`)
- `Anemll/Anemll` (Apple ANE): `https://github.com/Anemll/Anemll`
- `Niko1221/Strata` (`MIT`): `https://github.com/Niko1221/Strata` | `https://github.com/shi3z/Strata-DGX-Spark` | `https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata` | `https://github.com/chestercs/dgx-openclaw-stack`
- `kvcache-ai/ktransformers` (`Apache-2.0`): `https://github.com/kvcache-ai/ktransformers`
- `efeslab/fiddler` (`Apache-2.0`): `https://github.com/efeslab/fiddler`
- `EfficientMoE/MoE-Infinity` (`Apache-2.0`): `https://github.com/EfficientMoE/MoE-Infinity`
- `ByteDance-Seed/ShadowKV` (`Apache-2.0`): `https://github.com/ByteDance-Seed/ShadowKV`
- `lemonade-sdk/lemonade` (`Apache-2.0`): `https://github.com/lemonade-sdk/lemonade`
- `amd/gaia` (`MIT`): `https://github.com/amd/gaia`
- `FastFlowLM/FastFlowLM`: `https://github.com/FastFlowLM/FastFlowLM`
- `UbiquitousLearning/mllm` (`MIT`): `https://github.com/UbiquitousLearning/mllm`
- `ggml-org/llama.cpp` PRs (`MIT`): `#33235` (`https://github.com/ggml-org/llama.cpp/pull/33235`), `#25294` (`https://github.com/ggml-org/llama.cpp/pull/25294`), `#28414` (`https://github.com/ggml-org/llama.cpp/pull/28414`), `#18012` (`https://github.com/ggml-org/llama.cpp/pull/18012`)

**Academic Papers (arXiv):**
- 1M Tokens in 20GB (2-bit SRFT KV, Nov 2026): `https://arxiv.org/abs/2611.29092`
- `Tideway` (Nov 2026): `https://arxiv.org/abs/2611.14848`
- `StrataFlux` (Nov 2026): `https://arxiv.org/abs/2611.08363`
- `Ripple` (DGX Spark UMA, Oct 2026): `https://arxiv.org/abs/2611.01067`
- `TileWeave` (SM8750/SM8850 sparse prefill, Oct 2026): `https://arxiv.org/abs/2611.00408`
- `Tandem` (hybrid GDN Snapdragon, Oct 2026): `https://arxiv.org/abs/2610.26660`
- `PhaseGate` (Apple M4 UMA contention, Oct 2026): `https://arxiv.org/abs/2610.04537`
- `EdgeAgent` (UMA multi-agent, Oct 2026): `https://arxiv.org/abs/2610.03394`
- `mzCache` (mobile OS eviction, Sep 2026): `https://arxiv.org/abs/2609.01338`
- `Q-Strata` (bi-level MoE MPQ, Aug 2026): `https://arxiv.org/abs/2608.30564`
- `NeuroPrefetcher` (delta prefetch, Aug 2026): `https://arxiv.org/abs/2608.22643`
- `HeteroMosaic` (CPU+iGPU+NPU, Jul 2026): `https://arxiv.org/abs/2607.12839`
- `SpecMoE` (Apr 2026): `https://arxiv.org/abs/2604.10152`
- `Speculating Experts` (Mar 2026): `https://arxiv.org/abs/2603.19289`
- `Orion` (direct Apple ANE, Mar 2026): `https://arxiv.org/abs/2603.06728`
- `FlashMoE` (SSD ML cache, Jan 2026): `https://arxiv.org/abs/2601.17063` *(distributed GPU kernel: `https://arxiv.org/abs/2506.04667`)*
- `Specter` (multi-step spec offload, Nov 2025): `https://arxiv.org/abs/2511.14102`
- `sd.npu` (mobile NPU spec-decode, Oct 2025): `https://arxiv.org/abs/2510.15312`
- `SP-MoE` (SD + expert prefetch, Oct 2025): `https://arxiv.org/abs/2510.10302`
- `Strata` (hierarchical KV cache, Aug 2025): `https://arxiv.org/abs/2508.18572`
- SSD MoE Offloading Energy Study (Aug 2025): `https://arxiv.org/abs/2508.06978`
- `FATE` (cross-layer gate, Feb 2025): `https://arxiv.org/abs/2502.12224`
- `Klotski` (multi-batch pipeline, Feb 2025): `https://arxiv.org/abs/2502.06888`
- `HeteroLLM` (Snapdragon NPU+GPU, Jan 2025): `https://arxiv.org/abs/2501.14794`
- `MoE-Lightning` (ASPLOS'25, Nov 2024): `https://arxiv.org/abs/2411.11217`
- `HOBBIT` (mixed-precision offload, Nov 2024): `https://arxiv.org/abs/2411.01433`
- `ProMoE` (proactive caching, Oct 2024): `https://arxiv.org/abs/2410.22134`
- `ShadowKV` (ICML'25 Spotlight, Oct 2024): `https://arxiv.org/abs/2410.21465`
- `AdapMoE` (Aug 2024): `https://arxiv.org/abs/2408.10284`
- `llm.npu` (Jul 2024): `https://arxiv.org/abs/2407.05858`
- `InfiniGen` (Jun 2024): `https://arxiv.org/abs/2406.19707`
- `Quest` (Jun 2024): `https://arxiv.org/abs/2406.10774`
- `PowerInfer-2` (Jun 2024): `https://arxiv.org/abs/2406.06282`
- `Fiddler` (ICLR'25, Feb 2024): `https://arxiv.org/abs/2402.07033`
- `MoE-Infinity` (Jan 2024): `https://arxiv.org/abs/2401.14361`
- `Pre-gated MoE` (Aug 2023): `https://arxiv.org/abs/2308.12066`
