# AMD Strix Halo / Strix Point / XDNA 2 Unified-Memory LLM Inference & Bare-Metal `AIE2P` Survey (2025–Dec 2026)

> **Date:** 2026-12-08 | **Author:** `res-amd-strix` (Swarm Survey `#99`)  
> **Target Consumer:** Harmony co-designed Hexagon v81 ASM + quantization architecture (``)  
> **Companion Context:** Extends the 14-line summary in [`HYPER_INFERENCE_RESEARCH_2026.md`](../HYPER_INFERENCE_RESEARCH_2026.md#L110-L123) and maps every finding onto real-silicon `SM8850` measurements from [`HW_GATE_REPORT.md`](../../probe/HW_GATE_REPORT.md).  
> **Scope & Verification Policy:** Every repository lists an explicit license verdict (`MIT` / `Apache-2.0` / `GPL-2.0` / `LGPL-2.1` / `Proprietary` / `Dual`). All numbers distinguish **Verified Measurements** (primary paper, repo README/doc, or benchmark suite), **Vendor Claims**, and **Unverified Roadmap Leaks**.

---

## Executive Summary

AMD's **Strix Point / Strix Halo (`Ryzen AI Max+ 395`)** architecture is the closest desktop/workstation structural cousin to Qualcomm's **SM8850 (Snapdragon 8 Elite Gen 5 / Hexagon v81)** — both pair a **VLIW + wide-vector/matrix NPU backed by software-managed SRAM scratchpads and explicit DMA engines** with a **high-bandwidth iGPU** and **wide-SIMD CPU** over a **single shared LPDDR5X unified memory controller**. Yet comparing them reveals a **critical hardware inversion** and **five directly transferable low-level design breakthroughs**:

1. **The Unified-Memory Bandwidth Inversion (`XDNA 2` vs `Hexagon v81`):** On Strix Halo (`256 GB/s` peak / `~215 GB/s` sustained LPDDR5X-8000), XDNA 2's Infinity Fabric port tops out at **`~62.7 GB/s` peak (`47–57 GB/s` sustained)** per `atassis/xdna-engine`'s real-silicon characterization — causing NPU vector tiles to sit **97.6%–99.2% idle** during DRAM-streamed decode while RDNA 3.5 (40 CUs, `gfx1151`) saturates **`~215 GB/s`**. On **SM8850**, the hierarchy is **inverted**: Hexagon v81 `uDMA srcbypass=1` reaches **`75.36 GB/s`**, beating both Oryon CPU `6T` (`72.98 GB/s`) and Adreno 840v2 (`65.95 GB/s`). Therefore, Strix Halo's NPU-prefill / iGPU-decode split (`OGA Hybrid`) is the *wrong* template for SM8850; Harmony's *only* reason for heterogeneous decode (`Path 3`: CPU `6T` NEON `sdot`) is the **32-bit `3.50 GiB` DSP VA ceiling**.
2. **`ROCm/FastFlowLM` Fully Open-Sourced (`v1.0.15`, Dec 2026):** Now hosted under AMD's official `ROCm` org (`~2.1k★`, `~2,990` commits), `FastFlowLM` released its entire NPU kernel source, engine libraries, prebuilt `aiebu`, and `Q4NX` converter under `flm-dev-kit/` (**MIT License**) in Dec 2026 alongside native **`Qwen4-35B-A3B-NPU2`** (35B total / 3B active + 20.5B Engram table) and **`DFlash2`** speculative draft support.
3. **Exact Register-Resident Tile Formats (`Q4NX`, `TileFuse`, `ROCmFPX`):**
   - **`Q4NX` (`arXiv:2602.06063`):** `32×256` weight blocks (`4,096 B` int4 + `256×2 B` `bf16` scales + `256×2 B` pre-converted `bf16` offsets `m_g` = **`5,120 B` = `5.0 KiB`**, `g=32`, **`5.00 bpw`**), dequantized inline inside **`FusedDQP`** with zero DRAM round-trips.
   - **`TileFuse` (`arXiv:2606.11357`):** Interleaved pre-tiling packs quantization metadata inline with AWQ `W4A16`/`W8A16` tiles (scaling to `32K` dims), giving **+121.6% GEMM** and **+281% GEMV** speedups over FP baselines on XDNA 2.
   - **`charlie12345/ROCmFPX` (`MIT`):** **`Q2_0_ROCMFPX` (`ROCmFP2`)** packs **`32` weights into `10 bytes` (`2.50 bpw`)** using a **LUT-free `S40` codebook `{-4, -1, +1, +4}` + dual `UE4M3` microscales**. Mixed **`ROCmFP2` gate/up + `ROCmFP3` down** fits 284B `DeepSeek-V4-Flash` into 128 GB Strix Halo (`~102 GB`, `~20–32 tok/s`). Because `{-4, -1, +1, +4}` decodes in **2 HVX `vmux` instructions (zero `vgather` LUT!)**, this directly bypasses SM8850's `vgather` bottleneck (`16.6–22.7 GB/s`).
4. **`llama.cpp` `rocWMMA` Removal Warning (`PR #26046` / `#26760`):** Stale Strix Halo guides still tell users to compile `-DGGML_HIP_ROCWMMA_FATTN=ON`, but upstream `ggml-org/llama.cpp` **removed** it in PRs `#26046` & `#26760` due to severe `gfx1151` prefill regressions. Current `gfx1151` speed relies on native HIP FlashAttention + `ROCBLAS_USE_HIPBLASLT=1`, PR `#30885` (`bf16` WMMA operand fix), Vulkan INT8 `VK_KHR_cooperative_matrix` (PR `#27952`), and `gfx1151`-specific `coopmat` tile tuning (Issue `#28843`, +35–75% prefill).
5. **Dispatch-Collapsing & Persistent On-Chip Decode (`xdna-engine` & `HeteroMosaic`):** `atassis/xdna-engine` proves host-to-NPU dispatch latency destroys decode (`12`-layer decode collapsed from `~33` dispatches → `1` resident dispatch; `Qwen3-0.6B` from `~366` → `~170` configures/tok). `HeteroMosaic` (`arXiv:2607.12839`, MICRO 59, `Apache-2.0`) proves dependency-preserving micro-batch scheduling across CPU+iGPU+NPU beats coarse whole-layer splits by **up to `2.05×` over `llama.cpp`** and cuts energy by **up to `45.3%`**.

---

## Master Inventory: Repositories, PRs & Academic Papers Surveyed

> **Totals:** **28 surveyed entries** (**27 distinct GitHub repositories** + `LM Studio`; 32 incl. noted sub-repos/forks), **8 upstream `ggml-org/llama.cpp` PRs + 1 tuning issue** (plus Linux kernel `amdxdna` 6.14–6.18 series), and **7 peer-reviewed/arXiv papers**.

### Table 0A — Software Repositories & Exact Licenses

| # | Repository / Project | URL | Category | Exact License | Harmony Reuse Status | Key Version / Date |
|---|---|---|---|---|---|---|
| 1 | `ROCm/FastFlowLM` *(formerly `FastFlowLM/FastFlowLM`)* | [github.com/ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM) | Bare-metal XDNA 2 LLM runtime + `flm-dev-kit/` | **MIT** (CLI, runtime, `flm-dev-kit/` kernel sources & Q4NX converter); prebuilt `.xclbin` binaries historically under *FastFlowLM NPU Binary License* (free commercial redistribution, unmodified) | **CLEAN (MIT sources)** — verify per-file headers; skip binary blobs | `v1.0.15` (Dec 2026), ~2.1k★, ~2,990 commits, 70+ tags |
| 2 | `Xilinx/mlir-aie` (`amd/IRON`) | [github.com/Xilinx/mlir-aie](https://github.com/Xilinx/mlir-aie) | Close-to-metal Python/MLIR NPU compiler | **Apache-2.0 WITH LLVM-exception** | **CLEAN** | Active 2026 (`aie2p`/`npu2`) |
| 3 | `Xilinx/llvm-aie` ("Peano") | [github.com/Xilinx/llvm-aie](https://github.com/Xilinx/llvm-aie) | LLVM backend (`--target=aie2p-none-unknown-elf`) | **Apache-2.0 WITH LLVM-exception** | **CLEAN** | Active 2026 |
| 4 | `Xilinx/mlir-air` | [github.com/Xilinx/mlir-air](https://github.com/Xilinx/mlir-air) | Loop-nest MLIR dialect lowering to `mlir-aie` | **MIT** | **CLEAN** | Active 2025–2026 |
| 5 | `Xilinx/aiebu` | [github.com/Xilinx/aiebu](https://github.com/Xilinx/aiebu) | AIE binary utilities / control-code ELF assembler | **MIT** | **CLEAN** | Active 2026 |
| 6 | `Xilinx/XRT` | [github.com/Xilinx/XRT](https://github.com/Xilinx/XRT) | Xilinx Runtime userspace + kernel drivers | **Apache-2.0** (userspace); **GPL-2.0 / Apache-2.0** dual (kernel modules `xocl`/`xclmgmt`/`zocl`) | **CLEAN** (userspace only) | Active 2026 |
| 7 | `amd/xdna-driver` *(upstream `drivers/accel/amdxdna`)* | [github.com/amd/xdna-driver](https://github.com/amd/xdna-driver) | Linux kernel DRM accel driver + XRT plugin shims | **GPL-2.0** (kernel `amdxdna.ko`); **GPL-2.0 WITH Linux-syscall-note** (UAPI headers); userspace plugin dual **Apache-2.0 / LicenseRef-AMD-Proprietary**; firmware blobs proprietary (`linux-firmware`) | **CONCEPT-ONLY** (GPL-2.0 kernel) | Mainlined Linux 6.14 (2025) → v1.0 across 6.15–6.18+ |
| 8 | `atassis/xdna-engine` | [github.com/atassis/xdna-engine](https://github.com/atassis/xdna-engine) | Bare-metal Rust + hand-written AIE2P kernel engine | **Apache-2.0** | **CLEAN** | Active 2026 (~15 Rust crates) |
| 9 | `glassescrab/mlir-aie` (`TileFuse` branch) | [github.com/glassescrab/mlir-aie](https://github.com/glassescrab/mlir-aie) | `TileFuse` W4A16/W8A16 fused AIE2P kernels (`feature/update-mix-mm-int4-verification`) | Fork of `mlir-aie` (**Apache-2.0 WITH LLVM-exception**); paper/artifacts **CC BY 4.0** | **CLEAN** (verify branch `LICENSE`) | Jun 2026 (`arXiv:2606.11357`) |
| 10 | `UIUC-ChenLab/heteroMosaic` | [github.com/UIUC-ChenLab/heteroMosaic](https://github.com/UIUC-ChenLab/heteroMosaic) | CPU+iGPU+NPU task-graph micro-batch scheduler | **Apache-2.0** (vendored `BS::thread_pool` & nlohmann JSON under own MIT notices) | **CLEAN** | Jul 2026 (`arXiv:2607.12839`) |
| 11 | `artlite-project/artlite` | [github.com/artlite-project/artlite](https://github.com/artlite-project/artlite) | Native XDNA 2 inference engine & API server | **LGPL-2.1** | **FLAGGED — CONCEPT-ONLY** (LGPL-2.1 copyleft) | Active 2026 (~5★) |
| 12 | `cornell-zhang/allo` | [github.com/cornell-zhang/allo](https://github.com/cornell-zhang/allo) | Composable MLIR accelerator design language (AIE backend) | **Apache-2.0** | **CLEAN** | PLDI '24 + 2025–2026 XDNA 2 lowering |
| 13 | `arc-research-lab/Aries` *(Sharc Lab)* | [github.com/arc-research-lab/Aries](https://github.com/arc-research-lab/Aries) | Agile MLIR compilation flow for AMD AIE arrays | **Unverified root LICENSE** (verify repo root before copying; MLIR deps Apache-2.0+LLVM) | **VERIFY BEFORE COPY** | FPGA '25 (Best Paper Nominee) |
| 14 | `nod-ai/iree-amd-aie` | [github.com/nod-ai/iree-amd-aie](https://github.com/nod-ai/iree-amd-aie) | IREE compiler/runtime plugin for AMD AIE | **Apache-2.0** | **CLEAN** | Active 2025–2026 |
| 15 | `amd/RyzenAI-SW` | [github.com/amd/RyzenAI-SW](https://github.com/amd/RyzenAI-SW) | Official Ryzen AI SW demos, Hybrid OGA flow | **MIT** (wrapper/examples) + **AMD Proprietary** (VitisAI EP binaries & installers) | **CONCEPT-ONLY** for binary EP; MIT examples clean | v1.5 → v1.9 (2025–2026) |
| 16 | `lemonade-sdk/lemonade` *(+ `ryzenai-server`, `amdgpu-server`)* | [github.com/lemonade-sdk/lemonade](https://github.com/lemonade-sdk/lemonade) | Unified OpenAI/Anthropic local router (FLM + `llama.cpp` + OGA) | **Apache-2.0** (wrapper; vendor NPU runtimes remain under own terms) | **CLEAN** | Active Dec 2026 (`★6,379`) |
| 17 | `amd/gaia` | [github.com/amd/gaia](https://github.com/amd/gaia) | Local agent framework (`gaiacpp`, NPU router + iGPU reasoner) | **MIT** | **CLEAN** | Active Dec 2026 (`★1,673`) |
| 18 | `microsoft/onnxruntime-genai` (`OGA`) | [github.com/microsoft/onnxruntime-genai](https://github.com/microsoft/onnxruntime-genai) | Generative loop runtime (KV cache, sampling, Hybrid EP) | **MIT** (stock upstream lacks proprietary AMD NPU EP) | **CLEAN** | Active 2026 |
| 19 | `amd/Quark` | [github.com/amd/Quark](https://github.com/amd/Quark) | PyTorch/ONNX quantization toolkit (BFP16, MX, AWQ, QuaRot) | **MIT** | **CLEAN** | Active 2026 |
| 20 | `ROCm/TheRock` | [github.com/ROCm/TheRock](https://github.com/ROCm/TheRock) | Modular open-source HIP/ROCm build & release system | **MIT** (core permissive; GPU firmware blobs closed) | **CLEAN** | ROCm 7.0 (2025-09-16) → 7.2+ (2026) |
| 21 | `ggml-org/llama.cpp` | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF LLM runtime (HIP/ROCm, Vulkan, CPU AVX-512) | **MIT** | **CLEAN** | Active Dec 2026 (PR `#30885`+) |
| 22 | `ikawrakow/ik_llama.cpp` | [github.com/ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | Low-bit CPU/hybrid fork (1.8–2 bpw IQ quants, MoE `-ot`) | **MIT** | **CLEAN** | Active 2026 |
| 23 | `charlie12345/ROCmFPX` *(downstream: `HarshaVardhan3002/ROCmFPX`, `julianmb/ds4fa`)* | [github.com/charlie12345/ROCmFPX](https://github.com/charlie12345/ROCmFPX) | `llama.cpp` fork with `ROCmFP2/3/4/6/8` (`S40` + `UE4M3`) | **MIT** | **CLEAN** | Active 2026 |
| 24 | `kvcache-ai/ktransformers` | [github.com/kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers) | Heterogeneous CPU AVX-512 + GPU MoE engine | **Apache-2.0** | **CLEAN** | Active 2026 |
| 25 | `vllm-project/vllm` | [github.com/vllm-project/vllm](https://github.com/vllm-project/vllm) | Batched serving engine (patched Triton/ROCm on `gfx1151`) | **Apache-2.0** | **CLEAN** | Active 2026 |
| 26 | `lhl/strix-halo-testing` | [github.com/lhl/strix-halo-testing](https://github.com/lhl/strix-halo-testing) | Canonical Strix Halo `llama-bench` test suite & logs | **Apache-2.0** | **CLEAN** | Active 2025–2026 |
| 27 | `kyuz0/amd-strix-halo-toolboxes` *(+ `amd-strix-halo-vllm-toolboxes`)* | [github.com/kyuz0/amd-strix-halo-toolboxes](https://github.com/kyuz0/amd-strix-halo-toolboxes) | Containerized ROCm/Vulkan/vLLM Strix Halo toolboxes | **No standard root LICENSE**; bundled FP8 helper scripts include **PolyForm Noncommercial 1.0** | **FLAGGED — BENCHMARK/REF ONLY** | Active 2025–2026 |
| 28 | `LM Studio` | [lmstudio.ai](https://lmstudio.ai) | Consumer GUI wrapper (`llama.cpp` ROCm/Vulkan) | **Proprietary** (free personal & commercial use under updated terms; closed source) | **NO CODE REUSE** | Active 2026 |

*(28 cataloged entries above: 27 GitHub repositories + `LM Studio`, excluding additional inline-referenced companion repos `ryzenai-server`, `amdgpu-server`, `HarshaVardhan3002/ROCmFPX`, `julianmb/ds4fa`, and `amd-strix-halo-vllm-toolboxes`.)*

### Table 0B — Tracked Upstream `ggml-org/llama.cpp` PRs / Issues & Key Papers

| Type | ID | Title / Topic | Status / Significance |
|---|---|---|---|
| PR | [`llama.cpp#8035`](https://github.com/ggml-org/llama.cpp/pull/8035) | `ggml-cuda: Adding support for unified memory` | Merged — introduces `GGML_CUDA_ENABLE_UNIFIED_MEMORY` (`hipMallocManaged` / UVM path) |
| PR | [`llama.cpp#24186`](https://github.com/ggml-org/llama.cpp/pull/24186) | `vulkan: check coopmat2 features before reporting support` | Merged — guards `coopmat2` capability reporting across Vulkan drivers |
| PR | [`llama.cpp#26046`](https://github.com/ggml-org/llama.cpp/pull/26046) / [`#26760`](https://github.com/ggml-org/llama.cpp/pull/26760) | Remove `GGML_HIP_ROCWMMA_FATTN` (`ci: rm GGML_HIP_ROCWMMA_FATTN`) | **Merged (CRITICAL)** — deleted `rocWMMA` FlashAttention flag due to severe `gfx1151` prefill regression |
| PR | [`llama.cpp#26636`](https://github.com/ggml-org/llama.cpp/pull/26636) | `llama: add backends of the other model to the context` | Merged — fixes shared-tensor device mapping for heterogeneous DFlash draft/target models |
| PR | [`llama.cpp#27342`](https://github.com/ggml-org/llama.cpp/pull/27342) | `spec: add DFlash2 support (local convolution + candidate selector)` | Merged — upstream `--spec-type draft-dflash` block-diffusion speculative decoding |
| PR | [`llama.cpp#27952`](https://github.com/ggml-org/llama.cpp/pull/27952) | Vulkan INT8 `VK_KHR_cooperative_matrix` matmul for RDNA3/RDNA4 | Merged — unlocks Vulkan hardware INT8 cooperative matrix on `gfx11xx`/`gfx12xx` |
| Issue | [`llama.cpp#28843`](https://github.com/ggml-org/llama.cpp/issues/28843) | `gfx1151` Vulkan `coopmat` tile-size tuning | Generic `{256, 128, 128}` dGPU tiles hurt Strix Halo; retuning recovers **+35%–75%** prefill |
| PR | [`llama.cpp#30885`](https://github.com/ggml-org/llama.cpp/pull/30885) | `hip: fix bf16 WMMA operand vector type for gfx11/gfx12` (`waltercool`) | Fixes HIP `bf16` WMMA operand types for `gfx1150`/`gfx1151` on modern LLVM/ROCm |
| Paper | [`arXiv:2404.04815`](https://arxiv.org/abs/2404.04815) | *Allo: A Programming Model for Composable Accelerator Design* (PLDI '24) | Cornell Zhang Group; Python/MLIR ADL with XDNA 2 AIE attention lowering |
| Paper | [`DOI:10.1145/3706628.3708870`](https://dl.acm.org/doi/10.1145/3706628.3708870) | *ARIES: An Agile MLIR-Based Compilation Flow for Reconfigurable Devices with AI Engines* (FPGA '25, Best Paper Nominee) | Zhuang et al. (Sharc Lab / Cornell / Brown) — unified MLIR IR for AIE arrays |
| Paper | [`arXiv:2504.18430`](https://arxiv.org/abs/2504.18430) | *Efficiency, Expressivity, and Extensibility in a Close-to-Metal NPU Programming Interface* (IEEE FCCM '25) | Hunhoff, Neuendorffer et al. (AMD) — defines `IRON` / `mlir-aie` |
| Paper | [`arXiv:2510.14871`](https://arxiv.org/abs/2510.14871) | *From Loop Nests to Silicon: Mapping AI Workloads onto AMD NPUs with MLIR-AIR* | AMD — lowers loop nests to spatial `air`+`aie` dialects for GEMM & attention |
| Paper | [`arXiv:2602.06063`](https://arxiv.org/abs/2602.06063) | *Mapping Gemma3 onto an Edge Dataflow Architecture* (Feb 2026) | Du, Yu, Xu, Ni, Cai, Yang, Wei (Clemson / FastFlowLM) — `FlowQKV`, `FlowKV-SWA`, `FusedDQP`, `Q4NX` |
| Paper | [`arXiv:2606.11357`](https://arxiv.org/abs/2606.11357) | *TileFuse: A Fused Mixed-Precision Kernel Library for Efficient Quantized LLM Inference on AMD NPUs* (Jun 2026) | Pang, Jun, Liu, Chen (UIUC) — fused W4A16/W8A16 unpack+dequant+GEMM/GEMV |
| Paper | [`arXiv:2607.12839`](https://arxiv.org/abs/2607.12839) | *HeteroMosaic: Exposing and Exploiting Heterogeneous Execution Opportunities for Energy-Efficient Edge LLM Inference* (MICRO 59, Jul 2026) | UIUC ChenLab + AMD CoE — CPU+iGPU+NPU task-graph micro-batch scheduler |

---

## 1. Bare-Metal XDNA 2 (`AIE2P`) NPU Architecture, Assembly/MLIR Kernels & LLM Engines

### 1.1 `AIE2P` / XDNA 2 Microarchitecture (vs XDNA 1 `AIE2` & Hexagon v81)

AMD's **XDNA 2** (`npu2`, target triple `aie2p-none-unknown-elf`) scales XDNA 1 (`AIE2`, `4×5 = 20` tiles in Phoenix/Hawk Point) to a **2D spatial grid of `4×8 = 32` AI Engine compute tiles**, sitting above **8 L2 Memory Tiles (`MemTile`)** and **8 Shim Interface Tiles** (`AM027` AIE-ML v2 lineage):

```
┌──────┬──────┬──────┬──────┬──────┬──────┬──────┬──────┐
│ CT03 │ CT13 │ CT23 │ CT33 │ CT43 │ CT53 │ CT63 │ CT73 │  Row 5  ─┐
│ CT02 │ CT12 │ CT22 │ CT32 │ CT42 │ CT52 │ CT62 │ CT72 │  Row 4   │ 32 Compute Tiles (4×8)
│ CT01 │ CT11 │ CT21 │ CT31 │ CT41 │ CT51 │ CT61 │ CT71 │  Row 3   │ 64 KiB L1 each = 2.0 MiB total
│ CT00 │ CT10 │ CT20 │ CT30 │ CT40 │ CT50 │ CT60 │ CT70 │  Row 2  ─┘ (cascade buses + neighbor share)
├──────┼──────┼──────┼──────┼──────┼──────┼──────┼──────┤
│ MT0  │ MT1  │ MT2  │ MT3  │ MT4  │ MT5  │ MT6  │ MT7  │  Row 1  ── 8 MemTiles × 512 KiB = 4.0 MiB L2
├──────┼──────┼──────┼──────┼──────┼──────┼──────┼──────┤
│ SH0  │ SH1  │ SH2  │ SH3  │ SH4  │ SH5  │ SH6  │ SH7  │  Row 0  ── Shim DMAs ↔ Infinity Fabric / IOMMU
└──────┴──────┴──────┴──────┴──────┴──────┴──────┴──────┘
              ▲  ~47–57 GB/s achieved / ~62.7 GB/s measured IF ceiling (xdna-engine)  ▲
              └─────────────────── Shared LPDDR5X Unified Memory ────────────────────┘
```

**Core Compute-Tile Programming Primitives (`AM027` / `llvm-aie` / `mlir-aie`):**
- **7-Way VLIW Execution Packet** (issued per cycle inside each tile):
  1. `1×` 32-bit scalar RISC / address-generation op
  2. `2×` register move ops
  3. `2×` **512-bit vector loads** (`VLDA`, `VLDB`, incl. unaligned `vlda.pop`)
  4. `1×` **512-bit vector store**
  5. `1×` vector / matrix MAC op (`VMAC` / `mmul`)
- **Software-Managed Scratchpad Hierarchy (zero hardware cache coherence overhead!):**
  - **L1 Local Data Memory:** **`64 KiB`** per compute tile (`32 × 64 KiB = 2.0 MiB` aggregate), split into **`8 × 32-byte` single-port banks** delivering up to **`256 B/cycle`** local bandwidth per tile.
  - **L2 MemTile SRAM:** **`512 KiB`** per memory tile (`8 × 512 KiB = 4.0 MiB` aggregate) absorbing spatial multicast, stride transposes, and double-buffered host tiles. Total array SRAM = **`6.0 MiB` distributed** (vs SM8850 Hexagon v81's **`8.0 MiB` flat contiguous VTCM**).
- **Explicit DMA + Buffer Descriptors (BDs) + Hardware Semaphore Locks:**
  - Every Shim Tile, MemTile, and Compute Tile embeds autonomous DMA channels driven by **Buffer Descriptor (BD) chains** encoding multi-dimensional address strides (`wrap`/`stride` in 3D/4D tensors) with zero CPU/scalar intervention.
  - **Hardware Locks** enforce producer/consumer ping-pong double buffering (`acquire(empty) → DMA write → release(full)` / `acquire(full) → VMAC → release(empty)`), directly mirroring Hexagon v81's `dmstart` / `dmwait` / descriptor-chaining synchronization pattern.
- **Cascade Interconnect:** Direct register-to-register accumulator buses linking adjacent compute tiles so partial `fp32`/wide sums flow through a systolic chain without touching L1 SRAM — eliminating bank conflicts on deep-$K$ reductions. (Hexagon v81 achieves the analogous effect within a single core using HMX's persistent `:deep` accumulator file without writing partials back to VTCM!)
- **Peak MAC Density per Compute Tile (`AM027` — *caveat below*):**
  - `INT8 × INT8`: **`512` MAC/cycle/tile** (`32 × 512 × 2 = 32,768 ops/cyc` → `50.0 TOPS` @ `1.526 GHz`, `55.0 TOPS` @ `1.678 GHz`)
  - `BFP16` (`bfp16ebs8`): **`512` MAC/cycle/tile** (doubles 16-bit FP throughput over `bf16`!)
  - `BF16` / `FP16`: **`256` MAC/cycle/tile**
  - `FP8` (E4M3/E5M2) & `MX9`: **`512` MAC/cycle/tile**; `MX6`: **`1,024` MAC/cycle/tile**
  - *Verification Caveat:* `FP8`, `MX9`, `MX6`, and `MX4` native MAC specifications come from the **Versal AIE-ML v2 (`AM027`)** architecture manual. Consumer **Ryzen AI XDNA 2 (`npu2`, Strix Point/Halo)** silicon publicly exposes **`INT8`, `INT4` (weight), `BF16`, and `BFP16` (`bfp16ebs8`/`bfp16ebs16`)** via `mlir-aie` / `VitisAI EP`; `FP8`/`MX6` hardware exposure on client `npu2` is **not independently verified**.

---

### 1.2 `ROCm/FastFlowLM` (FLM) — Bare-Metal XDNA 2 LLM/VLM/MoE Runtime

- **Repository:** [`ROCm/FastFlowLM`](https://github.com/ROCm/FastFlowLM) (formerly `FastFlowLM/FastFlowLM`; core team joined AMD/ROCm). **~2.1k★, ~195 forks, ~2,990 commits, 70+ release tags**, ~17 MB binary, local OpenAI/REST server (`localhost:52625`), context windows up to **256K tokens**.
- **License Milestone (`v1.0.15`, Dec 2026):** Historically dual-licensed (MIT orchestration/CLI + proprietary *FastFlowLM NPU Binary License* for pre-compiled `.xclbin` kernels). In **December 2026 (`v1.0.15`)**, covered by Phoronix, AMD/FastFlowLM **open-sourced the NPU backend inside `flm-dev-kit/` under MIT** — including NPU engine libraries, kernel source codes, prebuilt `aiebu` linking utilities, build instructions, and the **`Q4NX` weight converter**. *(Always confirm individual `.xclbin` vs source-file headers if distributing downstream.)*
- **Core Dataflow Architecture (`arXiv:2602.06063`, Du et al., Feb 2026):**
  1. **`FlowQKV` (Prefill Attention):** Chunked, pipelined QKV projection & tiled attention streamed across the `4×8` compute-tile grid to keep intermediate $QK^T$ scores inside L1/MemTile SRAM and hide Shim DMA latency. Supports `2.9×` faster Qwen3.5 prefill in `v1.0.15` (release-note claim).
  2. **`FlowKV` & `FlowKV-SWA` (Decode Attention):** Restructured decode attention minimizing DRAM fetches of KV pages, with a dedicated sliding-window attention variant (`FlowKV-SWA`) for models like Gemma 3 (and hybrid linear/sparse attention in Qwen 3.5/3.6/4).
  3. **`FusedDQP` (Fused Dequantization & Projection):** Streams `5.0 KiB` `Q4NX` (`32×256`, `g=32`) blocks directly into compute-tile local memory, unpacks 4-bit weights inside vector registers using native `bf16` (or `bfp16ebs8`) math paths, and fuses scale/offset application directly into the MVM/GEMV projection — eliminating any standalone dequant writeback buffer.
  4. **SoC Dual-Rail Support (`oga-hipep`):** In addition to pure XDNA 2 NPU execution (`-NPU2` Hugging Face builds), FLM supports an integrated Radeon iGPU backend via the HIP Execution Provider.
- **MoE, `Qwen4-35B-A3B`, `Engram`, & `DFlash2` (`v1.0.15`, Dec 2026):**
  - Supports Alibaba's **`Qwen4-35B-A3B`** (`qwen4:35b-a3b` / `Qwen4-35B-A3B-NPU2`): hybrid linear/sparse attention MoE (~35B total, ~3B active), **20.5B-parameter Engram n-gram embedding table** (decoder layer 2, streamable from SSD/RAM in `Q8_0`), MTP module, and native 1M context architecture (256K supported in FLM).
  - Supports **DFlash2** speculative drafting (`Qwen3.5-4B-DFlash2-NPU2`, Dec 2026 `425 MB` Qwen4 DFlash2 draft sidecar noted in local project doc) and MiniCPM5.

#### Table 1 — `FastFlowLM` Reported Benchmarks & Speedups

| Model / Study | Hardware / RAM Tier | Quant / Format | Prefill / TTFT | Decode (`tok/s`) | Power / Efficiency | Evidence Class |
|---|---|---|---|---|---|---|
| `Qwen4-35B-A3B` | Strix Halo (64–128 GB) | `Q4_K` exp + `Q8_0` dense + disk `Q8_0` Engram (`21.6 GB` loaded) | `625–735 tok/s` (`1K–32K` ctx) | `15.1 tok/s` (`14.1` @ `32K`) | NPU rail | Previously cited in `HYPER_INFERENCE_RESEARCH_2026.md` (cross-check against HF card) |
| `Qwen3.6-35B-A3B-NPU2` | 64 GB / Strix Halo | `Q4NX` (`20.6 GB`) | TTFT `~3.13 s` | `~17.2 tok/s` | ~6 W NPU rail* | Community/review benchmark |
| `Qwen3.5-9B-NPU2` | 32 GB Ryzen AI | `Q4NX` (`7.6 GB`) | TTFT `~1.11 s` | `~9.5 tok/s` | ~6 W NPU rail* | Community/review benchmark |
| `Gemma4-12B-IT-NPU2` | 32 GB Ryzen AI | `Q4NX` (`8.7 GB`) | TTFT `~1.70 s` | `~6.8 tok/s` | ~6 W NPU rail* | Community/review benchmark |
| `Qwen3-VL-4B-Instruct-NPU2` | 16 GB Ryzen AI | `Q4NX` (`3.9 GB`) | TTFT `~1.05 s` | `~20.5 tok/s` | ~6 W NPU rail* | Community/review benchmark |
| `LFM3-1.7B-NPU2` | 16 GB Ryzen AI | `Q4NX` (`1.5 GB`) | TTFT `~0.12 s` | `~40.7 tok/s` | ~6 W NPU rail* | Community/review benchmark |
| `Qwen3-0.6B` | Ryzen AI XDNA 2 | `Q4NX` | `1,300+ tok/s` (2K prompt) | `~80 tok/s` | `<2 W`–`6 W` | Vendor / `fastflowlm.com` claim |
| `GPT-OSS 20B` MoE class | Ryzen AI XDNA 2 | 4-bit NPU | — | `~19 tok/s` | Low power | Vendor / `fastflowlm.com` claim |
| `Gemma 3` family (`arXiv:2602.06063`) | Ryzen AI XDNA 2 *(vs smaller laptop iGPU & CPU)* | `Q4NX` (`FusedDQP`) | **5.2×–7.5×** vs iGPU; **23.7×–33.5×** vs CPU | **4.8×–5.9×** vs iGPU; **2.2×–2.7×** vs CPU | **67.2×–96.7×** vs iGPU; **157.7×–222.9×** vs CPU | Peer-reviewed preprint (**caveat:** laptop-class iGPU baseline, *not* Strix Halo 40-CU RDNA 3.5!) |

> **Why `arXiv:2602.06063` beats iGPU by 5× while Strix Halo `llama.cpp` beats NPU by 3×:** Always check the iGPU baseline! Thin-and-light laptops (Strix Point / Krackan Point, 8–16 CU iGPU, unoptimized ONNX/DML or power-capped CPU) are dramatically slower than Strix Halo's 40-CU `gfx1151` reading `~215 GB/s` via tuned `llama.cpp` Vulkan/HIP. On Strix Halo (`Qwen3-8B` quantized), community tests measure `~10 tok/s` decode / `1.93 s` TTFT (~600 tok) on XDNA 2 NPU vs **`30+ tok/s` / `0.34 s` TTFT** on RDNA 3.5 iGPU!

---

### 1.3 Open-Source MLIR/LLVM Compiler & Driver Stack (`IRON`, `Peano`, `amdxdna`)

| Layer | Repository | Key Technical Mechanism |
|---|---|---|
| High-level Loop / ADL | `Xilinx/mlir-air` (`arXiv:2510.14871`, MIT), `cornell-zhang/allo` (`arXiv:2404.04815`, Apache-2.0), `arc-research-lab/Aries` (FPGA '25), `nod-ai/iree-amd-aie` (Apache-2.0) | Lowers Python/MLIR loop nests into spatial `air`/`aie` tile placement, automatic herd tiling, double-buffered DMA transfers, and transformer attention blocks. |
| Close-to-Metal API | `Xilinx/mlir-aie` / `amd/IRON` (`arXiv:2504.18430`, FCCM '25, Apache-2.0+LLVM) | Explicit Python description of `ObjectFifo` producer/consumer channels (auto-lowered to DMA BDs + hardware locks!), tile placement, and prebuilt op library (`GEMM`, `GEMV`, `MHA`/`GQA`, `RMSNorm`, `RoPE`, activations) for `npu1`/`npu2`. |
| VLIW Vector Compiler | `Xilinx/llvm-aie` ("Peano", Apache-2.0+LLVM) | Open LLVM/Clang fork emitting `aie2p-none-unknown-elf` binaries; schedules 7-slot VLIW bundles, `block_vector` types, unaligned `vlda.pop`, and `aie_api` intrinsics (incl. `-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`). |
| Control-Code Assembler | `Xilinx/aiebu` (MIT) | Assembles AIE2/AIE2P/AIE2PS DMA sequence & tile control code into target ELF binaries executed by the NPU microcontroller firmware. |
| Runtime & Kernel Driver | `Xilinx/XRT` (Apache-2.0) + `amd/xdna-driver` (mainline Linux `drivers/accel/amdxdna/`, GPL-2.0) | Merged in **Linux 6.14** (early 2025), evolved to **v1.0 across 6.15–6.18+**: supports expandable NPU firmware heaps, `AMDXDNA_BO_SHMEM` (`drm_gem_shmem_create`), `AMDXDNA_BO_DEV_HEAP` (`drm_mm`), `AMDXDNA_EXEC_CMD` direct submission, **AMD IOMMU Shared Virtual Addressing (SVA)**, non-IOMMU carveout fallback (`amdxdna_cbuf.c`), and **DMA-BUF zero-copy** (`amdxdna_gem_prime_import` / `sg_table`) with display/V4L2/GPU nodes. |

---

### 1.4 Community & Academic Bare-Metal XDNA 2 Engines

1. **`atassis/xdna-engine` (`Apache-2.0` — Direct Structural Analog to Harmony!):**
   - Written in **Rust** (~15 internal crates under `rust/`) driving Linux `/dev/accel/accel0` directly via `AMDXDNA_EXEC_CMD` + dozens of **hand-written AIE2P assembly/intrinsic kernels** (`GEMM`, `GEMV`, `MHA`, cascade FFNs, `LayerNorm`, convolutions) compiled with `IRON`/`mlir-aie`.
   - **Verified Real-Silicon Findings (`docs/data-movement-thesis.md`):**
     - Measured XDNA 2 **Infinity Fabric ceiling = `~62.7 GB/s`**, with practical sustained read bandwidth **`47–57 GB/s`** — *well below* DRAM theoretical peak on multi-channel platforms.
     - During standard DRAM-streamed LLM decode, compute tiles sit **`97.6%–99.2%` idle**!
     - Per-token latency floor **`~3.5–4.2 ms/token`** dominated by layout & dispatch overheads.
     - **Resident Multi-Op Fusion:** Collapsed a 12-layer transformer decode from **`~33` host dispatches → `1` single resident NPU dispatch**; on `Qwen3-0.6B`, cut reconfiguration calls from **`~366` → `~170` configures/token**, reaching **`~18.3 tok/s`** purely via open-source toolchain (`Gemma 3-270M` & `Gemma 4-12B` share the same unified decode rail).
2. **`TileFuse` (`arXiv:2606.11357`, UIUC, Jun 2026 — `glassescrab/mlir-aie`):**
   - First open-source close-to-metal mixed-precision library mapping standard **AWQ-style `W4A16` and `W8A16`** onto XDNA 2 via `mlir-aie` + `Peano` (`-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`).
   - **Three Core Tricks:** (a) fused unpack + dequant + `GEMM`/`GEMV` microkernel (`m64/k128/n64` tile hierarchy); (b) **interleaved pre-tiling layout** packing scales/zero-points *adjacent to* weight sub-tiles in DRAM so a single linear DMA burst streams both weights and metadata (supports matrices up to **`32K`**); (c) dedicated **GEMV array-level dataflow** redesign saturating all 32 (`4×8`) tiles at $M=1$.
   - **Reported Results (Verified Paper Numbers):** **`+121.6%` GEMM** and **`+281%` GEMV** speedups over FP baselines; **`>2×` performance and energy efficiency** over iGPU GEMM baseline; **`2.0×` lower end-to-end prefill latency** and **`>64.6%` lower energy** on Ryzen AI laptops.
3. **`HeteroMosaic` (`arXiv:2607.12839`, MICRO 59, Jul 2026 — `UIUC-ChenLab/heteroMosaic`, `Apache-2.0`):**
   - PyTorch C++ heterogeneity-first scheduler across CPU + iGPU + NPU on unified-memory AMD Ryzen AI SoCs (tested on NPU-heavy, balanced, and iGPU-heavy profiles spanning Strix Point / Strix Halo).
   - Replaces static whole-model / whole-layer assignment with: (a) **heterogeneous roofline modeling**; (b) **dependency-preserving micro-batching** overlapping dependent operators across NPU + iGPU + CPU; (c) **trace-guided co-optimization** capturing real-world unified-memory contention and DVFS throttling.
   - **Reported Results:** On a balanced Ryzen AI SoC, up to **`1.73×` vs iGPU**, **`1.78×` vs NPU**, **`2.05×` vs `llama.cpp`**, **`2.35×` vs prior heterogeneous edge frameworks**, and **`45.3%` lower energy**.
4. **`artlite-project/artlite` (`LGPL-2.1` — Flagged, Do Not Copy Code):** C++ native XDNA 2 engine exposing OpenAI/Anthropic APIs for LLMs, vision, speech, and Stable Diffusion with resident fused decode rails (~5★).
5. **`ggml-org/llama.cpp` Experimental `ggml-xdna` Efforts:** Community feature requests and experimental out-of-tree forks map `GGML_OP_MUL_MAT` onto `.xclbin` binaries via XRT/IRON (demonstrating compact Llama 3.2 decode on Linux `amdxdna`), **not merged upstream** due to kernel dispatch latency and graph-reconfiguration overhead per layer shape.

---

### 1.5 Official AMD Hybrid Ecosystem: `RyzenAI-SW`, `Lemonade`, `GAIA`, `OGA Hybrid`

- **`amd/RyzenAI-SW` (`v1.5 → v1.9`, MIT examples + Proprietary `VitisAI EP`):** Implements **Hybrid LLM Execution** over Microsoft's **`onnxruntime-genai` (`OGA`, MIT)**:
  - **Prefill (NPU via `VitisAIExecutionProvider`):** Compute-bound prompt projections run on XDNA 2 (quantized via `amd/Quark`) for low-power fast TTFT.
  - **Decode (iGPU via `DirectML` on Windows / `AMDGPU EP` or `HIP EP` on Linux):** Bandwidth-bound autoregressive token generation runs on the Radeon iGPU.
  - **Shared-Memory KV Cache Handoff:** `OGA` pre-allocates KV-cache tensors inside unified physical LPDDR5X so the prefill-generated KV buffer is referenced in-place by the iGPU decode loop, avoiding PCIe-style host↔device copies. *(Caveat: Stock upstream `onnxruntime-genai` lacks the proprietary AMD NPU EP; AMD ships custom OGA wheels.)*
- **`lemonade-sdk/lemonade` (`Apache-2.0`, `★6,379`, active Dec 2026):** AMD-sponsored unified model router exposing OpenAI/Anthropic/Ollama APIs across `FastFlowLM` (NPU), `ryzenai-server` (OGA/VitisAI), `amdgpu-server` (OGA GPU), and `llama.cpp` Vulkan/ROCm. Routes multimodal jobs (LLM, VLM, Whisper, SDXL) dynamically by backend capability.
- **`amd/gaia` (`MIT`, `★1,673`, active Dec 2026):** Local agentic RAG framework (`gaiacpp`, `11–19 MB` binary, `<30 MB` RAM) pioneering **role-disaggregated dual-engine inference**: lightweight tool-router / classifier models stay pinned on **XDNA 2 NPU (`~2 W`)** while heavy reasoning models run on **RDNA 3.5 iGPU**.

---

## 2. Unified-Memory Contention, Allocation & Partitioning (Strix Halo → Medusa)

### 2.1 Silicon Roadmap & Memory Bandwidth Comparison

| Platform (Series) | GPU Target / CUs | CPU Cores (AVX-512) | NPU (`XDNA`) | Memory Bus & Speed | Peak BW (`GB/s`) | Sustained BW (`GB/s`) | Status |
|---|---|---|---|---|---:|---:|---|
| **Strix Point** (Ryzen AI 300) | RDNA 3.5 `gfx1150` (12–16 CU) | 12C Zen 5 / 5c | XDNA 2 (`4×8`, 50–55 TOPS) | 128-bit LPDDR5X-7500/8000 | `120–128` | `~90–105` | **Shipped (Verified)** |
| **Strix Halo** (`Ryzen AI Max+ 395`) | RDNA 3.5 `gfx1151` (**40 CU**, **32 MB MALL**) | 16C Zen 5 (full-width AVX-512) | XDNA 2 (`4×8`, 50 TOPS) | **256-bit LPDDR5X-8000** (up to 128 GB) | **`256.0`** | **`~215`** (iGPU) / **`47–57`** (NPU) | **Shipped (Verified)** |
| **Gorgon Point / Halo** (Ryzen AI 400 refresh) | RDNA 3.5 derivative | Zen 5 refresh | XDNA 2 | 256-bit LPDDR5X-**8533** (Halo) | **`273.1`** | TBD | Refresh / 2026 |
| **Medusa Point** (Ryzen AI 500 mobile) | RDNA 4m *(leak)* | Zen 6 + Zen 6c (e.g. 10C/20T ES) | **XDNA 3** *(leak)* | DDR5 / LPDDR5X | TBD | TBD | **Unverified Leak** |
| **Medusa Halo** (Ryzen AI Max 500) | up to **48 CU RDNA 5 / UDNA** *(leak)* | up to **24C uniform Zen 6** *(leak)* | **XDNA 3** *(leak)* | **LPDDR6-14400** (256–384-bit) *(leak)* | **`460.8–691.2`** *(leak)* | TBD | **Unverified Leak** |

*(Math check: `256 bit / 8 × 8.0 GT/s = 256.0 GB/s`; `32 B × 8.533 GT/s = 273.06 GB/s`; `32 B × 14.4 GT/s = 460.8 GB/s`; `48 B × 14.4 GT/s = 691.2 GB/s`.)*

---

### 2.2 Linux & Windows Shared-Memory Allocation Mechanics

Getting `96–120 GiB` of a `128 GiB` Strix Halo box reliably addressable by the GPU + NPU without kernel panics or OOMs requires avoiding static BIOS carve-outs:

1. **The Static BIOS UMA Carve-Out Trap:** Setting a huge static UMA Frame Buffer (e.g., `96 GB`) in BIOS hides that RAM permanently from the host OS, starving file caches, model loaders, and CPU fallbacks. **Best practice:** keep BIOS UMA minimal (**`512 MB` – `2 GB` or `Auto`**).
2. **Windows 11 — Variable Graphics Memory (VGM):** Configured via AMD Adrenalin (*Performance → Tuning*), dynamically scaling GPU-addressable shared memory up to **`96–112 GB`** on a `128 GB` machine while keeping OS headroom.
3. **Linux — `ttm.pages_limit` (Replacing Deprecated `amdgpu.gttsize`):**
   - `amdgpu.gttsize` triggers kernel deprecation warnings (`please use ttm.pages_limit`).
   - Modern Linux (Mesa RADV / ROCm) dynamically grows GPU-pinned system memory via **TTM (Translation Table Manager)** configured in GRUB / `grubby` in **4-KiB pages** (`1 page = 4,096 B`; `1 GiB = 262,144 pages`):
     - `96 GiB` → `ttm.pages_limit=25165824`
     - `112 GiB` → `ttm.pages_limit=29360128`
     - `120 GiB` → `ttm.pages_limit=31457280` *(Note: `30720000` seen in community guides is `120 × 256,000 ≈ 117.19 GiB`, safely leaving `~10.8 GiB` for Linux!)*
     - Pair with matching `ttm.page_pool_size` for fast large-buffer recycling without zero-fill storms.
4. **Zero-Copy `DMA-BUF` & IOMMU SVA (`amdgpu` ↔ `amdxdna`):** `amdxdna` leverages Linux DRM `prime` (`amdxdna_gem_prime_import`, scatter-gather tables) and **AMD IOMMU Shared Virtual Addressing (SVA)** so buffers allocated via `AMDXDNA_BO_SHMEM` or GPU GEM objects share physical pages directly — analogous to Android's **`rpcmem_alloc2` / `ION` / `DMA-BUF`** + `FASTRPC_MAP_FD` (except SM8850 CDSP is crippled by a **32-bit `void*` VA space** capping simultaneous mappings at `3.50 GiB`, whereas Strix Halo's IOMMU SVA is 64-bit!).
5. **Hardened `llama.cpp` ROCm Runtime Knobs (Strix Halo `gfx1151`):**
   - `HSA_ENABLE_SDMA=0`: Disables System DMA copy engines during HSA memory migrations to prevent unified-memory deadlocks, GPU hangs, and silent page-fault corruption loops under sustained generation.
   - `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` (introduced in **`llama.cpp` PR `#8035`**): Routes allocations via `hipMallocManaged()`, avoiding duplicate staging buffers across the unified pool.
   - `--no-mmap`: **Mandatory stability/perf flag on ROCm Strix Halo** — lazy `mmap` page-ins trigger massive loading slowdowns or infinite page-fault loops when GPU shaders fault gigabytes of GGUF weights.
   - `ROCBLAS_USE_HIPBLASLT=1`: Enables `gfx1151`-tuned `hipBLASLt` GEMM kernels on ROCm `7.2+` (massive prompt-processing boost).
   - `--threads 8` (out of 16 Zen 5 cores): Caps CPU memory-controller pressure during GPU-offloaded runs so CPU cache refills don't starve iGPU bursts.

---

### 2.3 MALL Cache Thrashing & 3-Engine Memory Contention

- **32 MB MALL (Memory Attached Last-Level Cache):** Buffers iGPU traffic in front of the 256-bit LPDDR5X-8000 controllers. Because multi-GB autoregressive LLM weights stream once per token (`reuse = 1`), MALL provides **zero weight reuse** during `K=1` decode and primarily protects activations, KV-cache tails, and small dense embeddings — unless oversized CPU thread counts or unaligned `-b`/`-ub` batch strides thrash it.
- **Empirical Concurrent Contention Profile:**
  - **iGPU Decode + Background NPU Execution:** Only **`~5.8%` iGPU decode slowdown** (cited in local survey) when XDNA 2 executes out of its own software-managed `6.0 MiB` scratchpad without polluting MALL/L2 caches — *exact conceptual twin* to SM8850 Hexagon v81's `8.0 MiB` VTCM + `uDMA srcbypass=1` bypassing CDSP L2 (`+66%` over cached uDMA!).
  - **Concurrent Heavy Prefills (NPU + iGPU):** Both burst-read multi-GB weights & KV simultaneously and saturate the shared memory controller, inflating **TTFT by `+15%–19%`**.
  - **Sustained Single-Master Bandwidth Wall (`~215 GB/s`):** Even though XDNA 2, RDNA 3.5, and 16C Zen 5 are physically independent compute engines, adding a second memory-streaming master during bandwidth-bound decode **cannot raise aggregate throughput past the `~215 GB/s` DRAM ceiling** — identical to SM8850's ABBA-interleaved measurement in [`HW_GATE_REPORT.md`](../../probe/HW_GATE_REPORT.md#L465-L488), where solo `uDMA` (`71.7–75.4 GB/s`) beats or matches `uDMA + CPU 6T` (`70.19 GB/s`) and 3-way `Trio` (`68.26 GB/s`).

---

### 2.4 Software Backends & `ROCm/TheRock` Evolution

- **`ROCm/TheRock` (`MIT`):** Modular, componentized open-source build system for HIP/ROCm. Delivered early community `gfx1151` preview wheels before official integration matured across **ROCm 7.0.0 (released 2025-09-16) → ROCm 7.1 → ROCm 7.2+ (2026)**.
- **`llama.cpp` ROCm/HIP vs Vulkan (`RADV` / `AMDVLK`):**
  - **CRITICAL `rocWMMA` Correction:** Early 2025 guides recommended `-DGGML_HIP_ROCWMMA_FATTN=ON`. In 2026, **`llama.cpp` PRs `#26046` & `#26760` removed `GGML_HIP_ROCWMMA_FATTN`** after it caused severe prefill regressions on `gfx1151`. Use native HIP FlashAttention (`-fa on`) + `-DGPU_TARGETS=gfx1151` + `ROCBLAS_USE_HIPBLASLT=1` + PR `#30885` (`bf16` WMMA operand fix).
  - **Vulkan (`RADV`):** Often faster or lower-overhead on single-stream `K=1` decode and easier to deploy without full ROCm; leverages `VK_KHR_cooperative_matrix` (INT8 matmul added in **PR `#27952`**) and `coopmat2` feature guards (**PR `#24186`**). **Issue `#28843`** showed generic discrete-GPU tiles `{256, 128, 128}` hurt Strix Halo prefill; retuning tiles for `gfx1151` recovers **`+35%–75%`** prefill throughput.
- **`vLLM` (`Apache-2.0`) via `kyuz0/amd-strix-halo-vllm-toolboxes`:** Requires *TheRock* nightly PyTorch + AOTriton stacks and source patches (e.g., bypassing missing `amdsmi` hooks on `gfx1151`). Excels at **batched multi-user throughput** (and dual-node **TP2 RoCE/RDMA** clusters), whereas single-user (`c=1`) latency favors `llama.cpp`. *(License warning: bundled FP8 helper scripts carry `PolyForm Noncommercial 1.0`!)*
- **`ik_llama.cpp` (`MIT`):** Key fork for ultra-low-bit `1.8–2.0 bpw` quants, repacked CPU AVX-512 kernels, and fine-grained regex tensor overrides (`-ot`) for splitting MoE hot/cold experts.
- **`ktransformers` (`Apache-2.0`):** Offloads cold MoE experts to Zen 5 **AVX-512** CPU cores while keeping shared attention/KV/hot experts on GPU — vital when models exceed single-GPU VRAM, less critical on 128 GB Strix Halo when all experts fit in unified memory.
- **`LM Studio` (`Proprietary`, free commercial use):** Consumer GUI bundling `llama.cpp` ROCm/Vulkan backends with one-click guardrails for unified memory.

#### Table 2 — Measured / Reported Strix Halo (`Ryzen AI Max+ 395`, 128 GB) MoE & Dense Benchmarks

| Model (Total / Active) | Quant / Size | Engine / Backend | Concurrency | Prefill (`pp512` / TTFT) | Decode (`tg128` / `tok/s`) | Evidence Class |
|---|---|---|---:|---|---|---|
| **`Qwen4-35B-A3B`** (`35B / 3B` + 20.5B Engram) | `Q4` / `Q4_K` GGUF | `llama.cpp` (iGPU, no spec) | `c=1` | `~600+ tok/s` | `~49 tok/s` | Community report |
| **`Qwen4-35B-A3B`** | `Q4` + **MTP / spec opts** | `llama.cpp` (iGPU) | `c=1` | `~600+ tok/s` | **`64–70+ tok/s`** | Community report |
| **`Qwen4-35B-A3B-NPU2`** | `Q4_K` exp + `Q8_0` dense (`21.6 GB`) | `FastFlowLM` (XDNA 2 NPU) | `c=1` | `625–735 tok/s` (`1K–32K`) | `15.1 tok/s` (`14.1` @ `32K`) | Local survey citation |
| **`Qwen3-30B-A3B`** (`30B / 3B`) | `Q4` (`-fa on`) | `llama.cpp` (Vulkan / HIP) | `c=1` | `600+ tok/s` (`pp512`) | `~66 tok/s` (`tg128`) | Level1Techs / community |
| **`Qwen3.6-35B-A3B`** (`35B / 3B`) | `BF16` | `vLLM` (TP1 Triton / TP2 RoCE) | Batched (ShareGPT) | — | **`180.13` / `292.84 tok/s`** *(aggregate!)* | `kyuz0` toolbox bench |
| **`Qwen3.6-35B-A3B`** (`35B / 3B`) | `AWQ-4bit` | `vLLM` (TP1 Triton / TP2 RoCE) | Batched (ShareGPT) | — | **`181.08` / `296.14 tok/s`** *(aggregate!)* | `kyuz0` toolbox bench |
| **`Qwen3.5-122B-A10B`** (`122B / 10B`) | `AWQ-4bit` | `vLLM` (TP1 / TP2 RoCE) | Batched (ShareGPT) | — | **`58.41` / `105.25 tok/s`** *(aggregate!)* | `kyuz0` toolbox bench |
| **`Qwen3.5-122B-A10B`** (`122B / 10B`) | `AWQ-8bit` | `vLLM` (TP2 RoCE) | Batched (ShareGPT) | — | **`74.05 tok/s`** *(aggregate!)* | `kyuz0` toolbox bench |
| **`gpt-oss-120b`** (`120B` MoE) | `MXFP4` / `Q4` | `llama.cpp` (iGPU) | `c=1` | — | **`27–56 tok/s`** (`~33.8` typical) | Community benchmark sweep |
| **`Qwen3-235B-A22B`** (`235B / 22B`) | `Q3_K` (`~101 GB`) | `llama.cpp` (Linux 110 GB GTT) | `c=1` | Hundreds `tok/s` | **`~11 tok/s`** | Community review (tight KV!) |
| **`DeepSeek-V4-Flash`** (`284B` MoE) | `ROCmFP2/3-MIX` (`~102 GB`, `2.76–2.88 bpw`) | `ROCmFPX` (`llama.cpp` fork, + `DSpark` draft) | `c=1` | — | **`~20–32 tok/s`** | Repo / community report |
| **`DeepSeek-R1`** (`671B` MoE) | `Q4` / `Q2` | **Does NOT fit 1× 128 GB** → needs **4× Strix Halo RPC** (`335–400+ GB`) | `c=1` | — | Cluster-bound | Verified capacity floor |
| **`Qwen3-8B`** (dense) | `Q4` | `FastFlowLM` NPU vs `llama.cpp` iGPU | `c=1` | `1.93 s` (NPU) vs `0.34 s` (iGPU) (`~600 tok`) | `~10` (NPU) vs `30+ tok/s` (iGPU) | Community A/B benchmark |

> **Important Distinction:** `vLLM` numbers (`180–296 tok/s`) are **high-concurrency aggregate ShareGPT throughput** (amortizing weight reads across many simultaneous users), *not* single-user latency (`c=1`). Single-user decode on Strix Halo cannot exceed `Sustained_BW / Active_Bytes_Per_Token` (`215 GB/s ÷ 2.0 GB ≈ 107 tok/s` theoretical ceiling for 3B active @ ~5 bpw including KV & overhead).

---

### 2.5 How 3 Engines Partition MoE, Prefill/Decode, Speculative Drafting & KV Cache

| Workload Dimension | Strategy on Strix Halo (128 GB UMA) | Key Pitfall / Empirical Finding |
|---|---|---|
| **MoE Hot vs Cold Experts** | Because models ≤110 GB fit wholly in GTT, keep **all experts on RDNA 3.5 iGPU** (`-ngl 999`). Only split cold experts to Zen 5 AVX-512 (`-ot` regex in `llama.cpp`/`ik_llama.cpp`, or `ktransformers`) when exceeding allocatable GTT or running >128 GB models via NVMe `mmap`. | Splitting experts CPU+iGPU when both already fit inside the *same* 256 GB/s LPDDR5X bus wastes synchronization latency without creating extra DRAM bandwidth! |
| **Prefill vs Decode** | On **thin laptops (Strix Point)**: `OGA Hybrid` puts **prefill on NPU** (`VitisAI EP`), **decode on iGPU** (`DML`/`AMDGPU EP`). On **Strix Halo (40 CU)**: RDNA 3.5 beats NPU on *both* latency-critical prefill (`0.34s` vs `1.93s`) and decode (`30+` vs `10 tok/s`), unless optimizing for **Joules/token** or running **background agent routing** (`amd/gaia`). | `HeteroMosaic` (`arXiv:2607.12839`) proves **fine-grained micro-batch overlap** beats coarse whole-phase switching when compute dominates (prefill / batched). |
| **Draft vs Verify (Speculative)** | Three active paths in Dec 2026: (1) **Embedded MTP / NextN heads** (`--spec-type draft-mtp`) — *preferred* on single-user Strix Halo (`49 → 64–70+ tok/s` on Qwen4-35B-A3B); (2) **`DFlash2` block-diffusion drafter** (`--spec-type draft-dflash`, **`llama.cpp` PR `#27342`**, + **`PR #26636`** cross-backend tensor fix); (3) **`DSpark`** paired with `ROCmFPX`. | On bandwidth-starved Strix Halo, heavy standalone `DFlash2` draft passes compete with target verification for the same `215 GB/s` bus (unlike RTX 5090's `1.79 TB/s`), making tiny embedded MTP or ultra-compact NPU draft models (`~425 MB`) critical! |
| **KV Cache & `Engram`** | Zero-copy shared physical pages (`hipMallocManaged` / `DMA-BUF` / `OGA` pre-allocated KV). For **`Qwen4-35B-A3B`'s 20.5B Engram table** (layer 2 n-gram lookup, `Q8_0` ≈ `20+ GB`), stream sparse per-token rows lazily from NVMe/host RAM (`FastFlowLM` & `llama.cpp`) rather than pinning inside active compute memory. | Matches Harmony's UFS 4.1 `O_DIRECT` Engram row fetch (`4 KB rand QD16 = 528.9 MB/s, 7.7 µs/row`)! |

---

## 3. Hardware-Specific Quantization for AMD XDNA 2 (`AIE2P`) & RDNA 3.5 (`gfx1151`)

### 3.1 `amd/Quark` (`MIT`) Capabilities Matrix

[`amd/Quark`](https://github.com/amd/Quark) is AMD's unified PyTorch + ONNX quantization toolkit feeding Microsoft Olive, Ryzen AI SW (`VitisAI EP`), vLLM, and ROCm:
- **Post-Training Algorithms:** **`AWQ`** (salient-weight channel scaling), **`GPTQ`** (Hessian second-order error compensation), **`SmoothQuant`** (per-channel activation→weight outlier migration), **`QuaRot` / Hadamard Rotation** (online/offline orthogonal transforms flattening extreme activation outliers prior to low-bit quantization).
- **Group Granularity:** Per-tensor, per-channel, and group-wise **`g32 / g64 / g128`** (plus `ebs8` / `ebs16` for BFP).
- **Native Block/Microscaling Types:** `BFP16` (`PerBlockBFPObserver` → `bfp16ebs8`), **`MXINT8`**, **`MXFP4`**, **`MXFP6`** (OCP Microscaling standard, block-32 shared `E8M0` exponent), `W4A16`, `W4A8`, `A8W8`, `FP8` (`E4M3`/`E5M2`).

### 3.2 Exact Bit-Level Formats, Tile Packing & Zero-LUT Unpacking

#### Table 3 — Hardware Co-Designed Quantization Formats Compared

| Format (Source) | Codebook / Element Type | Scale / Zero Format | Block / Group Size | Bytes / Block | **Eff. `bpw`** | BW Savings vs FP16/BF16 | LUT Required? | Native Hardware Target |
|---|---|---|---:|---:|---:|---:|---|---|
| **`BF16`** (baseline) | 1s + 8e + 7m | per-element exp | `1` | `2 B / 1` | **`16.00`** | `0%` | No | AIE2P (`256` MAC/cyc), RDNA 3.5 (`512` ops/cyc/CU) |
| **`bfp16ebs8`** (AIE2P / `Quark`) | 8-bit two's-complement mantissa | 1× `8-bit` shared exp | `8` | **`9 B / 8`** | **`9.00`** | **`43.75%`** | No | **AIE2P native (`512` MAC/cyc/tile!)** |
| **`bfp16ebs16`** (AIE2P `aie_api`) | 8-bit two's-complement mantissa | 1× `8-bit` shared exp | `16` | **`17 B / 16`** | **`8.50`** | **`46.88%`** | No | AIE2P `aie_api` block vector |
| **`MXINT8`** (OCP MX / `Quark`) | signed `int8` | 1× `E8M0` shared exp | `32` | `33 B / 32` | **`8.25`** | `48.44%` | No | AIE2P / CDNA / RDNA emulated |
| **`MXFP6`** (`E3M2`/`E2M3`, OCP) | 6-bit FP | 1× `E8M0` shared exp | `32` | `25 B / 32` | **`6.25`** | `60.94%` | Small / bitfield | `AM027` (`1024` MAC/cyc) / Quark |
| **`Q4NX`** (`FastFlowLM`, MIT) | unsigned `uint4` (`0..15`) | `bf16` scale $d_g$ + **`bf16` offset $m_g$** | `g=32` in **`32×256` tile** | **`5,120 B / 8,192`** | **`5.00`** | **`68.75%`** | **No** (FMA in reg) | XDNA 2 via `FusedDQP` (`bf16`/`bfp16ebs8`) |
| **`MXFP4`** (`E2M1`, OCP / `gpt-oss`) | 4-bit FP (`E2M1`) | 1× `E8M0` shared exp | `32` | `17 B / 32` | **`4.25`** | **`73.44%`** | **Tiny 16-entry or shift** | `llama.cpp` / Quark / RDNA 3.5 MMQ |
| **Harmony `W4_G64`** *(sym ref)* | signed `int4` planar | 1× `fp16` scale | `g=64` | `34 B / 64` | **`4.25`** | **`73.44%`** | **No** (`320 GB/s` HVX!) | **SM8850 Hexagon v81 (`HVX→i8/fp16`)** |
| **`ROCmFP4`** (`charlie12345`, MIT) | 4-bit inline codes | `UE4M3`/microscale | `32` | `~17 B / 32` | **`~4.25+`** | `~73.4%` | **No** (inline arithmetic) | RDNA 3/3.5/4 HIP + Vulkan |
| **`ROCmFP3`** (`charlie12345`, MIT) | 3-bit inline codes | microscale | `32` | `~14 B / 32` | **`~3.50`** | **`78.1%`** | **No** (inline arithmetic) | RDNA 3.5 MoE **`down_proj`** |
| **Harmony `W3_G64`** *(sym ref)* | signed `int3` planar | 1× `fp16` scale | `g=64` | `26 B / 64` | **`3.25`** | **`79.69%`** | **No** (`163.1 GB/s` HVX!) | **SM8850 Hexagon v81** |
| **`ROCmFP2` / `Q2_0_ROCMFPX`** (MIT) | **2-bit `S40`: `{-4, -1, +1, +4}`** | **dual `UE4M3` (`2 B` / 32w)** | **`32`** (`16`/scale) | **`10 B / 32`** | **`2.50`** | **`84.38%`** | **No** (2-op mux!) | RDNA 3.5 MoE **`gate_proj`/`up_proj`** |

#### Key Microarchitectural Packing Tricks

1. **`bfp16ebs8` Non-Power-of-Two Alignment & `-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`:**
   - Because `9 bytes / 8 elements` (`72 bits`) breaks power-of-two byte alignment, AIE2P separates exponents and mantissas inside packed `block_vector` tiles (e.g., 64 signed 8-bit mantissas = `64 B` + 8 shared 8-bit exponents = `8 B` = `72 B` tile) and eliminates per-element floating-point exponent alignment trees in silicon.
   - Compiling kernels with `-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16` swaps `bf16` `mmul` calls to block-floating-point `bfp16ebs8`, trading negligible rounding error for up to **2× MAC throughput** (`256 → 512 MAC/cyc/tile`).
   - *Hexagon v81 Insight:* Hexagon v81 HMX natively runs `INT8×UINT8`, `FP8×FP8`, and `UINT8×INT4` alongside `FP16` (`27.41 TFLOPS`!). Grouping weights into shared-exponent `int8` mantissas + `E8M0`/`fp16` block scale (like `bfp16ebs8` / `MXINT8`) directly maps to HMX's native `activation.ub + weight.b` and `activation.ub + weight.n` pipelines!
2. **`Q4NX` Exact Layout & Offline Zero-Point Pre-Conversion (`FastFlowLM`):**
   - Dequantization equation: $\hat{w}_i = d_g \cdot w_{qi} + m_g$, with $w_{qi} \in \{0,\dots,15\}$, $g = 32$.
   - A `32×256` tile = `8,192` weights (`256` groups along columns): `[4,096 B int4 weights | 512 B bf16 scales | 512 B bf16 offsets m_g] = 5,120 B (5.0 KiB)`.
   - Crucially, `m_g` is **pre-converted offline to `bf16`** (not stored as `int4` zero-point requiring runtime int→float conversion + subtraction + multiply!), turning runtime dequant inside `FusedDQP` into a single fused multiply-add. *(Trade-off: `5.00 bpw` costs **+17.6% DRAM bandwidth** vs symmetric `W4_G64` `4.25 bpw`!)*
3. **`TileFuse` Interleaved Pre-Tiling (Single-Burst Metadata):**
   - Separate DRAM pointers for `weights[]`, `scales[]`, and `zeros[]` force **3 independent DMA streams** (3 BD chains, 3 TLB walks, DRAM row-buffer misses on sparse MoE expert fetches!). Interleaving `[tile_weights, tile_scales, tile_zeros]` contiguously inside every `(m, k, n)` tile lets **one contiguous chained DMA** (`dmstart`) pull everything needed for a compute tile.
4. **`ROCmFPX` `S40` (`{-4, -1, +1, +4}`) & Sensitivity-Matched MoE Mixing:**
   - Standard uniform 2-bit `{-2, -1, +1, +2}` under-represents heavy-tailed LLM weights; Gaussian-optimal **`S40 = {-4, -1, +1, +4}`** captures `4:1` outlier ratio using **exact integers** with zero lookup table!
   - Paired with **dual `UE4M3` microscales** (`2 B` per `32` weights = 1 scale per 16 weights), total size is `8 B + 2 B = 10 B / 32 w = 2.50 bpw`.
   - **Asymmetric SwiGLU MoE Bit Allocation:** Assigning **`2.50 bpw` to `gate_proj` & `up_proj`**, **`3.50 bpw` to `down_proj`** (which carries post-SiLU outlier spikes directly into the residual stream!), and **`4.25+ bpw` to dense/attention** yields **`2.76–2.88 bpw` average** without catastrophic perplexity collapse on 284B `DeepSeek-V4-Flash`.
5. **RDNA 3.5 `gfx1151` WMMA Capabilities:**
   - Per CU per cycle (wavefront `wave64`): **`FP16`/`BF16` = `512` ops/cyc**, **`INT8` = `512` ops/cyc**, **`INT4` = `1,024` ops/cyc**.
   - Across 40 CUs, `gfx1151` delivers massive matrix compute for prefill (using `hipBLASLt` / Vulkan `coopmat` / `MMQ`), while `c=1` decode remains strictly bound by `~215 GB/s` LPDDR5X bandwidth.

---

## 4. Actionable Transfer Matrix to Harmony (`SM8850` / Hexagon v81)

### 4.1 Side-by-Side Hardware Comparison: `Strix Halo` vs `SM8850`

| Architectural Axis | AMD Strix Halo (`Ryzen AI Max+ 395`) | Qualcomm `SM8850` (Redmagic 11 Pro, Measured) | Architectural Consequence for Harmony |
|---|---|---|---|
| **NPU ISA & Pipeline** | `AIE2P` (`XDNA 2`): 32× 7-way VLIW tiles, 512-bit vector, cascade bus | **Hexagon v81**: 12 HW threads, 4-way VLIW + **8× 1024-bit (128B) HVX** + **HMX** | Both are explicit-DMA VLIW scratchpad NPUs; HVX vectors are **2× wider** (`128B` vs `64B`). |
| **NPU On-Chip Scratchpad** | `6.0 MiB` **distributed** (`32×64 KiB` L1 + `8×512 KiB` L2 MemTile) | **`8.00 MiB` flat contiguous VTCM** (locked!) | **Huge SM8850 advantage:** no multi-hop spatial partitioning or 64 KiB per-tile fragmentation! |
| **NPU Peak Compute** | `50 TOPS` INT8/BFP16 (`~1.53 GHz`) | **`27.41 TFLOPS` FP16 HMX** (`1,785 MHz`) + native `INT8`/`FP8`/`INT4` ISAs | SM8850 HMX has higher FP16 density & single-tile `:deep` accumulator (`6,481 MAC/pcyc`). |
| **System RAM Peak / Bus** | `256.0 GB/s` (256-bit LPDDR5X-8000, up to 128 GB) | `~77–85 GB/s` LPDDR5X (`9.50 GiB` safe `rpcmem`) | Strix Halo has `~3.2×` DRAM BW and `~12×` capacity. |
| **NPU DRAM Read BW** | **`47–57 GB/s`** sustained (`~62.7 GB/s` IF ceiling = **~24% of bus!**) | **`75.36 GB/s`** `uDMA srcbypass=1` (**~95%+ of bus!**) | **INVERSION:** Hexagon v81 owns the whole memory bus (`0%` HVX cycles!). |
| **iGPU DRAM Read BW** | **`~215 GB/s`** (RDNA 3.5 40 CU, `~84%` of bus) | **`61.99–65.95 GB/s`** (Adreno 840v2 OpenCL ZC) | On SM8850, iGPU is *slower* than NPU `uDMA` (`DP4A-COL` = `55.64 GB/s`). |
| **CPU DRAM Read BW** | 16C Zen 5 AVX-512 (shares 256 GB/s) | **`72.98 GB/s`** (Oryon `6T` NEON; `W4_G64 sdot` = `55.5–56.8 GB/s`) | Oryon `6T` matches GPU BW with **zero transpose** and **zero `101 µs` OpenCL RTT**! |
| **Concurrent Multi-Master** | iGPU+NPU: ~5.8% decode penalty; +15–19% prefill TTFT | **`uDMA + CPU 6T W4_G64 = 70.19 GB/s`** (`58.13 + 12.05`); Trio = `68.26 GB/s` | Neither platform exceeds 1× physical DRAM BW; hybrid eliminates Path 1's **`3×` copy amp**. |
| **Address Space / Mapping** | 64-bit IOMMU SVA (`96–120 GiB` via `ttm.pages_limit`) | **32-bit DSP VA (`3.50 GiB` cap, `7×512 MiB`!)** | `3.50 GiB` VA ceiling is the *sole* reason Harmony uses Tier-2 CPU `6T` (`Path 3`)! |
| **Cache Bypass Mechanism** | Dedicated tile SRAM bypasses 32 MB MALL | **`uDMA srcbypass=1`** bypasses CDSP L2 (`75.36` vs `45.36 GB/s`, **`+66%`!**) | Exact same architectural law: never pollute small caches with streaming MoE weights! |
| **Storage Bandwidth** | PCIe Gen4 NVMe (`~5–7 GB/s`) | **UFS 4.1 `O_DIRECT`**: **`3.55 GB/s`** (1.18 MB QD8, `341 µs`/exp); **`528.9 MB/s`** (`4 KB` QD16, `7.7 µs`/row) | Cold Engram / Tier-3 experts demand ultra-low `bpw` + QD8–16 async lookahead. |

---

### 4.2 18-Item Transfer Matrix (`ADOPT` / `TEST` / `SKIP-WITH-REASON`)

| # | Technique / Finding | AMD Source (Repo / Paper) | License Check | Verdict | Concrete Mapping to Harmony (`SM8850`) | Expected Impact / Bound |
|---|---|---|---|---|---|---|
| **1** | **LUT-free `S40` 2-bit Codebook `{-4, -1, +1, +4}` + Dual Microscales (`2.50 bpw`)** | `charlie12345/ROCmFPX` (`Q2_0_ROCMFPX`) | **MIT (CLEAN)** | **TEST** *(Real-Data Gate First!)* | Decode 2-bit planar `(s, m)` via **2 HVX `vmux` ops** (0 `vgather`!). Apply to **Tier-3 / cold MoE `gate_proj` & `up_proj`** (keep `down_proj` at `W3_G64` `3.25 bpw`). | **-41.2% size** vs `W4_G64` (`2.50` vs `4.25 bpw`); UFS read `341 µs → ~200 µs`; **+54.5% Tier-1 expert capacity** (`2.75 bpw` avg SwiGLU!). |
| **2** | **Asymmetric SwiGLU MoE Bit Allocation** (`gate/up` lower bit than `down`) | `charlie12345/ROCmFPX` (DeepSeek-V4-Flash recipe) | **MIT (CLEAN)** | **ADOPT** | Pack `gate_proj`/`up_proj` at **`W3_G64` (`3.25 bpw`)** (or `S40` `2.50 bpw` if KL passes) while keeping `down_proj` at **`W4_G64` (`4.25 bpw`)** to protect post-SiLU outlier spikes. | Cuts MoE footprint **16%–35%** with minimal perplexity loss vs uniform compression; directly increases Tier-1 `3.50 GiB` hit rate! |
| **3** | **Interleaved Pre-Tiling (Inline Weight + Scale Metadata)** | `TileFuse` (`arXiv:2606.11357`), `FastFlowLM` `Q4NX` | **Apache-2.0+LLVM / MIT (CLEAN)** | **ADOPT** | Pack `[subtile_weights \| subtile_scales]` contiguously per expert tile inside `PACK_FORMAT_SPEC.md` so **1 chained `uDMA` descriptor** fetches both with zero extra TLB/row-buffer misses. | Eliminates split-pointer `dmstart` overhead & DRAM bank thrashing on sparse MoE reads. |
| **4** | **`FusedDQP` (In-Register Dequant + Projection, Zero Round-Trip)** | `FastFlowLM` (`arXiv:2602.06063`, `flm-dev-kit/`) | **MIT (CLEAN)** | **ADOPT** | Already aligned with Harmony's VTCM double-buffered planar `W4_G64→i8` (`320 GB/s` HVX!) directly feeding HMX tiles without writing full dequant matrices back to DDR. | Keeps effective DDR traffic strictly `1×` quantized bytes (`75.36 GB/s` ceiling). |
| **5** | **Persistent Single-Dispatch Multi-Layer Decode Loop** | `atassis/xdna-engine` (`docs/data-movement-thesis.md`) | **Apache-2.0 (CLEAN)** | **ADOPT** *(≤4.0 s slice!)* | Collapse per-layer FastRPC round-trips into a **single resident CDSP session call per token** (or per `K=8` verify step), using shared-memory atomic doorbell (`host_offload_bitmap` `#55`) to wake Oryon CPU `6T` for Tier-2 experts. **Respect `NG-FASTRPC-10S-WDOG` (`#104`):** self-return at **`4.0 s` cooperative slices** (`~25 µs` re-entry = `0.0006%` overhead) so Android 16 CDSP never triggers the `10.0 s` `AEE_ECONNRESET` kill! | Eliminates per-layer FastRPC RPC/ioctl jitter (mirrors `xdna-engine`'s `33 → 1` dispatch win!) while staying safe under the `10.0 s` watchdog. |
| **6** | **Explicit `QuaRot` / Hadamard Rotation + `AWQ` Calibration** | `amd/Quark` | **MIT (CLEAN)** | **TEST** | Run offline **`amd/Quark`** Hadamard rotation (`QuaRot`) + `AWQ`/`SmoothQuant` before quantizing `Qwen4-35B-A3B` to `W3_G64` / `S40` (`2.50 bpw`) and `INT8`/`INT4` HMX activations. | Mitigates `down_proj` & activation outliers that otherwise degrade `W4A8` / `2.5–3.25 bpw` quality. |
| **7** | **Micro-Batched Overlap (`HeteroMosaic` Roofline Scheduler)** | `UIUC-ChenLab/heteroMosaic` (`arXiv:2607.12839`) | **Apache-2.0 (CLEAN)** | **ADOPT** *(for Tier-1/Tier-2 overlap)* | Inside each MoE layer, immediately fire Tier-2 experts (`host_offload_bitmap`) to **Oryon CPU `6T`** while Hexagon `uDMA` runs Tier-1 experts (`58.13 + 12.05 = 70.19 GB/s`), hiding CPU latency inside the `5.06 ms` NPU window. | Proven **`7.73–8.22 ms`** full MoE vs `14.16 ms` Path 1 (**`1.72×–1.83×` speedup**, already confirmed in `HW_GATE_REPORT.md`!). |
| **8** | **Embedded `MTP` vs Compact `DFlash2` Speculative Drafting** | `llama.cpp#27342`, `#26636`, `FastFlowLM v1.0.15` | **MIT (CLEAN)** | **TEST** *(A/B on idle SM8850)* | On bandwidth-bound unified RAM (both Strix Halo & SM8850!), benchmark **`Qwen4` native MTP** (tiny RAM/BW cost) vs **`425 MB` `DFlash2` drafter** (`K=8` batch amortizes expert reads over 8 tokens, though `750` Tier-2 experts run `18.6–22.1 ms`). | Strix Halo gained **+30%–43%** (`49 → 64–70+ tok/s`) from MTP; verify acceptance rate vs verify bandwidth cost on SM8850! |
| **9** | **`FlowQKV` / `FlowKV-SWA` Chunked Attention inside VTCM** | `FastFlowLM` (`arXiv:2602.06063`) | **MIT (CLEAN)** | **ADOPT** | Tile `Qwen4` hybrid linear/sparse attention (`QSA`) inside `8 MiB` contiguous VTCM so partial $QK^T$ blocks never spill to LPDDR5X; stream sparse KV pages asynchronously via `uDMA`. | Protects TTFT and `1M`-context decode latency (zero intermediate DRAM traffic). |
| **10** | **Disk-Streamed `Q8_0` `Engram` Layer-2 Lookup** | `FastFlowLM v1.0.15` (`Qwen4-35B-A3B-NPU2`) | **MIT (CLEAN)** | **ADOPT** | Keep 20.5B `Engram` table (`Q8_0` / `W4`) on **UFS 4.1** and issue **`QD8–QD16` `O_DIRECT` async reads** (`7.7 µs/4KB row`!) overlapped with Layer 0–1 compute — zero `rpcmem` waste. | Saves **20+ GB RAM** (mandatory on `16 GB` / `9.5 GiB` `rpcmem` phone!). |
| **11** | **Cache-Bypass Streaming & CPU Thread Throttling** | Strix Halo `MALL` tuning (`--threads 8`) | **Concept (CLEAN)** | **ADOPT** | Keep **`uDMA srcbypass=1`** always-on (`+66%` vs cached) and cap Oryon Tier-2 workers at **`6T` (`2P+4p`, NOT 8T!)** to leave headroom for scheduler/prefetches and thermal budget. | Preserves `70.19 GB/s` useful sum with `0` L2/SLC thrashing. |
| **12** | **Eager Weight Loading (`--no-mmap` equivalent for active tiers)** | Strix Halo ROCm `llama.cpp` | **Concept (CLEAN)** | **ADOPT** *(for Tier-1/Tier-2)* | Pre-load Tier-1 (`3.50 GiB` `FASTRPC_MAP_FD`) and Tier-2 (`~5.0 GiB` `rpcmem`) eagerly via `O_DIRECT` / chunked reads — never rely on lazy page faults for hot mapped DSP memory. | Prevents page-fault stalls & `lmkd` unpredictability. |
| **13** | **Shared-Exponent `BFP16` (`bfp16ebs8`) / `MXINT8` for Activations & Dense** | `AM027`, `amd/Quark`, `mlir-aie` | **MIT / Apache-2.0 (CLEAN)** | **TEST** | Evaluate `MXINT8` (`g=32`) / `E8M0`-scaled `int8` activation blocks driving HMX native `activation.ub + weight.b` (and `weight.n`) instead of `FP16` for prefill GEMMs. | Potentially up to **`2×` HMX prefill compute** over `27.41 TFLOPS` FP16 if scaling overhead stays hidden in HVX! |
| **14** | **Retuned Device-Specific GEMM Tile Shapes (`Issue #28843`)** | `llama.cpp#28843` (`gfx1151` coopmat) | **MIT (CLEAN)** | **ADOPT** *(if Stage-3 GPU enabled)* | If Adreno 840v2 `Path 4` (`DP4A-COL`) is ever enabled, sweep tile sizes directly on Adreno 840v2 rather than reusing desktop GPU defaults. | `gfx1151` recovered **+35%–75%** prefill purely from tile-size retuning. |
| **15** | **`Q4NX` Dual-`bf16` Offset Layout (`5.00 bpw`, `g=32`)** | `FastFlowLM` `Q4NX` | **MIT (CLEAN)** | **SKIP-WITH-REASON** | Storing `bf16` scale *and* `bf16` offset `m_g` every 32 weights inflates size to **`5.00 bpw`** (**`+17.6%` DRAM bytes** vs symmetric `W4_G64` `4.25 bpw`, **`+53.8%`** vs `W3_G64` `3.25 bpw`!). | On memory-bound SM8850 decode (`75.36 GB/s`), `+17.6%` bytes = **`-15%` tok/s** for tiny accuracy gain on rotated/AWQ weights. |
| **16** | **OGA Hybrid Split (NPU Prefill + iGPU Decode)** | `amd/RyzenAI-SW` / `OGA` | Proprietary EP | **SKIP-WITH-REASON** | Exploits Strix Halo's slow NPU fabric (`50 GB/s`) vs fast iGPU (`215 GB/s`). On SM8850, **Hexagon v81 (`75.36 GB/s` + `27.41 TFLOPS`) beats Adreno 840v2 (`65.95 GB/s`) at *both* prefill and decode!** | Moving decode to Adreno *loses* `-13% to -26%` BW and adds `101 µs` OpenCL RTT. |
| **17** | **`rocWMMA` / Generic Library Wrapper for FlashAttention** | `llama.cpp#26046` / `#26760` | MIT | **SKIP-WITH-REASON** | Even on AMD's own silicon, `rocWMMA` regressed `gfx1151` prefill so badly it was deleted upstream. Don't wrap HMX attention in generic vendor layers (`QNN`/`SNPE`) — stay hand-tuned Hexagon v81 ASM. | Avoids abstraction regressions & unaligned scratchpad stalls. |
| **18** | **64-bit Dynamic `mmap`/GTT Growth (`ttm.pages_limit`) & `artlite` code** | Linux `amdgpu` / `artlite-project/artlite` | GPL-2.0 / **LGPL-2.1** | **SKIP-WITH-REASON** | SM8850's CDSP hardware `sizeof(void*)=4` physically forbids >`3.50 GiB` simultaneous mapping (`Path 2a` dynamic `2 MiB` remap = `331.9 µs/exp` — almost as slow as UFS `341 µs`!). Also skip `artlite` (**LGPL-2.1**) and `kyuz0` FP8 helper scripts (**PolyForm NC**). | Hardware wall + strict Apache-2.0/MIT license hygiene. |

---

### 4.3 Deep Technical Sketch: Two High-Leverage Harmony Transfers

#### Transfer A — Zero-LUT `S40` (`2.50 bpw`) Planar Cold-Expert Unpack on Hexagon v81 HVX

Inspired by `charlie12345/ROCmFPX` (`MIT`, `Q2_0_ROCMFPX`), each 2-bit weight uses the **Gaussian-tailed symmetric codebook `S40 = {-4, -1, +1, +4}`** encoded as two **planar bitplanes** (`sign_bit s`, `mag_bit m`) so **128 weights** pack into just **`32 bytes`** (`16 B` `s`-plane + `16 B` `m`-plane):

```
Code (s, m) -> Value:   (0, 0) -> +1   |   (0, 1) -> +4   |   (1, 0) -> -1   |   (1, 1) -> -4
```

- **HVX v81 Unpack (128 `int8` weights in 128-byte register `Vd`, ZERO `vgather` LUT!):**
  1. Expand 16-byte `m`-plane bits → HVX vector predicate `Qm` (`vbits_to_pred` / `vand` + `vcmp.eq`).
  2. Expand 16-byte `s`-plane bits → HVX vector predicate `Qs`.
  3. `Vmag = vmux(Qm, V_const_4, V_const_1)` *(1 instruction → `{+1, +4}`)*
  4. `Vneg = vsub(V_zero, Vmag)` *(or pre-loaded `vmux(Qm, V_const_neg4, V_const_neg1)` in parallel slot!)*
  5. `Vd   = vmux(Qs, Vneg, Vmag)` *(1 instruction → `{-4, -1, +1, +4}` signed `int8`!)*
- **Storage & Bandwidth Payoff (`g=64`, matching Harmony's block cadence):**
  - Dual `UE4M3` microscales per 32w (`4 B / 64w`): `16 B + 4 B = 20 B / 64w =` **`2.50 bpw`** (**`-41.2%`** vs `W4_G64` `4.25 bpw`).
  - Mixed SwiGLU (`gate` + `up` @ `S40 2.50 bpw`, `down` @ `W3_G64 3.25 bpw`): average = `(2.50 + 2.50 + 3.25) / 3 =` **`2.75 bpw`** (**`-35.3%` bytes**, **`+54.5%` more experts inside the `3.50 GiB` Tier-1 DSP VA ceiling!**).
  - **Pre-Implementation Perf Gate (Mandatory):** Before writing Hexagon v81 ASM for `S40`, quantize real **`Qwen4-35B-A3B`** routed expert tensors (both with and without `amd/Quark` `QuaRot` Hadamard rotation) and verify perplexity / KL-divergence & activation error stay within tolerance!

#### Transfer B — Single-Dispatch `ObjectFifo`-Style VTCM Ping-Pong (`IRON` + `xdna-engine` + `TileFuse`)

Mapping `mlir-aie`'s `ObjectFifo` + `xdna-engine`'s resident loop directly onto SM8850's **`8.00 MiB` contiguous VTCM**:
- Partition VTCM statically across **Ping (`~3.0 MiB`)**, **Pong (`~3.0 MiB`)**, **Activations + QSA Attention Tile (`~1.5 MiB`)**, and **Scratch/Descriptors (`~0.5 MiB`)**.
- Interleave `[weights | scales]` contiguously inside every expert block (`TileFuse` rule) so each Tier-1 expert triggers **one single `dmstart` (`srcbypass=1`)** pulling directly into Ping while HMX/HVX drains Pong (`75.36 GB/s`, `0%` HVX stalls).
- Keep the **entire 1-token (or `K=8` DFlash2) multi-layer loop resident inside one FastRPC call** (`xdna-engine` rule), **bounded by `4.0 s` cooperative slice re-entry (`NG-FASTRPC-10S-WDOG`, `#104`)** to stay `2.5×` below SM8850's hard `10.0 s` `FASTRPC_USERPD_TIMEOUT`; communicate per-layer Tier-2 indices to Oryon `6T` (`Path 3`) via lock-free shared `rpcmem` cacheline atomics (`host_offload_bitmap`) instead of returning to Android userspace on every layer.

---

## 5. Open Verification Items & Recommended Next Steps

1. **Real-Data `S40` (`2.50 bpw`) + `QuaRot` Gate:** Run an offline PyTorch/`amd/Quark` script on `Qwen4-35B-A3B` routed experts comparing uniform `W4_G64` (`4.25 bpw`), mixed `W3_G64`/`W4_G64` (`3.58 bpw`), and `S40`/`W3_G64` (`2.75 bpw`) with `KL-div` and WikiText-2 / coding-prompt perplexity *before* authoring HVX ASM.
2. **`MTP` vs `DFlash2` Idle-Silicon A/B:** Once Harmony's `Path 3` decode kernel is live, measure real acceptance length $\alpha$ vs verify wall-time (`K=1` `7.7–8.2 ms` vs `K=8` `~20–24 ms`) for `Qwen4` embedded `MTP` vs the `425 MB` `DFlash2` draft model (re-checking Strix Halo's lesson that lighter embedded MTP can beat heavy standalone draft models on memory-bound UMA!).
3. **Inspect `ROCm/FastFlowLM`'s `flm-dev-kit/` (`MIT`):** Audit its Dec 2026 `FlowQKV` / `FlowKV-SWA` tiling schedule and `Qwen4-35B-A3B` Engram `Q8_0` disk-streaming prefetcher for edge-case fixes on long-context hybrid linear/sparse attention.
4. **Verify Unchecked Third-Party Headers:** Do **not** import source code from `artlite-project/artlite` (`LGPL-2.1`), `amd/xdna-driver` (`GPL-2.0` kernel), `kyuz0/amd-strix-halo-vllm-toolboxes` FP8 helpers (`PolyForm Noncommercial 1.0`), or `arc-research-lab/Aries` (until root `LICENSE` is explicitly checked).
5. **Confirm `MXINT8` / `INT4` HMX Prefill Speedup:** Benchmark `activation.ub + weight.b` and `activation.ub + weight.n` sustained TFLOPS vs `27.41 TFLOPS` FP16 on SM8850 (inspired by AIE2P's `bfp16ebs8` 2× throughput gain over `bf16`).

---

## 6. Key Canonical References

- **FastFlowLM:** [github.com/ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM) | [fastflowlm.com](https://fastflowlm.com) | `arXiv:2602.06063` (*Mapping Gemma3 onto an Edge Dataflow Architecture*, Du et al., 2026)
- **MLIR-AIE / IRON / Peano / AIR / AIEBU / XRT:** [github.com/Xilinx/mlir-aie](https://github.com/Xilinx/mlir-aie) | [github.com/Xilinx/llvm-aie](https://github.com/Xilinx/llvm-aie) | [github.com/Xilinx/mlir-air](https://github.com/Xilinx/mlir-air) | [github.com/Xilinx/aiebu](https://github.com/Xilinx/aiebu) | [github.com/Xilinx/XRT](https://github.com/Xilinx/XRT) | `arXiv:2504.18430` (FCCM '25) | `arXiv:2510.14871`
- **Linux XDNA Driver:** [github.com/amd/xdna-driver](https://github.com/amd/xdna-driver) (mainline `drivers/accel/amdxdna/`, Linux 6.14+)
- **Community Bare-Metal XDNA 2 & Schedulers:** [github.com/atassis/xdna-engine](https://github.com/atassis/xdna-engine) | [github.com/glassescrab/mlir-aie](https://github.com/glassescrab/mlir-aie) (`arXiv:2606.11357`, *TileFuse*) | [github.com/UIUC-ChenLab/heteroMosaic](https://github.com/UIUC-ChenLab/heteroMosaic) (`arXiv:2607.12839`, *HeteroMosaic*, MICRO 59) | [github.com/cornell-zhang/allo](https://github.com/cornell-zhang/allo) (`arXiv:2404.04815`) | [github.com/arc-research-lab/Aries](https://github.com/arc-research-lab/Aries) (`DOI:10.1145/3706628.3708870`) | [github.com/nod-ai/iree-amd-aie](https://github.com/nod-ai/iree-amd-aie) | [github.com/artlite-project/artlite](https://github.com/artlite-project/artlite) *(LGPL-2.1)*
- **AMD Hybrid Ecosystem & Quantization:** [github.com/amd/RyzenAI-SW](https://github.com/amd/RyzenAI-SW) | [github.com/lemonade-sdk/lemonade](https://github.com/lemonade-sdk/lemonade) | [github.com/amd/gaia](https://github.com/amd/gaia) | [github.com/microsoft/onnxruntime-genai](https://github.com/microsoft/onnxruntime-genai) | [github.com/amd/Quark](https://github.com/amd/Quark) | [github.com/charlie12345/ROCmFPX](https://github.com/charlie12345/ROCmFPX)
- **Strix Halo GPU / UMA Runtimes & Benchmarks:** [github.com/ROCm/TheRock](https://github.com/ROCm/TheRock) | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`#8035`, `#24186`, `#26046`, `#26636`, `#26760`, `#27342`, `#27952`, `#28843`, `#30885`) | [github.com/ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | [github.com/kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers) | [github.com/vllm-project/vllm](https://github.com/vllm-project/vllm) | [github.com/lhl/strix-halo-testing](https://github.com/lhl/strix-halo-testing) | [github.com/kyuz0/amd-strix-halo-toolboxes](https://github.com/kyuz0/amd-strix-halo-toolboxes) | [github.com/kyuz0/amd-strix-halo-vllm-toolboxes](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes)
- **Hardware Reference:** AMD *Versal Adaptive SoC AIE-ML v2 Architecture Manual* (`AM027`); `tnzr.org` (*"Hello XDNA!"* `bfp16ebs8` notes); `strixhalo.wiki`
