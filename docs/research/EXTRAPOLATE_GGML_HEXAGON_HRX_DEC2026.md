# Primary-Source ISA & Microarchitecture Audit — `ggml-org/llama.cpp` `ggml-hexagon` & `ggml-hrx`

- **Audit Date:** `2026-12-09` (upstream `master`, latest commits `4a31d3eb` & `756aea70`, **`2026-12-09`**)
- **License:** **`MIT`** (`ggml-org/llama.cpp`) — 100% clean-room / attribution safe.
- **Scope Clarification:**
  - `ggml/src/ggml-hexagon/` (**Qualcomm Hexagon HTP/HVX/HMX**, maintained by Qualcomm engineers incl. Max Krasnyansky): **`130+` files** including dedicated `hmx-queue`, `dma-pipeline`, `dma-proxy`, `hmx-w8a8-utils`, `gated-delta-net-ops.c` (207 KB), `dsv4-hc-ops.c` (84 KB), `lightning-indexer-ops.c` (85 KB), `matmul-hmx-{f16,w8a8}.c`, and `hvx-mm-kernels-smallk.h`.
  - `ggml/src/ggml-hrx/` (**AMD RDNA3/3.5/4 `gfx1100–gfx1201` experimental Loom/MLIR GPU JIT backend**, `TinyStories-15M`, added `2026-11-30`): **NOT a Hexagon backend**, though its kernel-routing RFC and cross-packet quant load-reuse conventions transfer cleanly to Harmony's Adreno 840v2 OpenCL backend.

## 1. Highest-Leverage Pure-Assembly Hexagon v81 Extrapolations (`ggml-hexagon`)

1. **`P0 GO` — Dedicated Asynchronous `hmx-queue` Thread (`htp/hmx-queue.{h,c}`):**
   - Single QuRT worker holds `HAP_compute_res_hmx_lock()` persistently (eliminating lock/unlock jitter across ops), **explicitly calls `qurt_hvx_unlock()` before spinning/sleeping** so it never hogs one of the 8 HVX contexts while idle, spins **`HMX_QUEUE_POLL_COUNT = 2000`** `hex_pause()` iterations specifically for **`__HVX_ARCH__ > 79` (`SM8850` v81+!)** (vs `1` on v79 and older!), drains HMX VTCM writes with `asm volatile("syncht" ::: "memory")`, and publishes completion on a separate L2-cacheline-aligned `idx_read`.
   - **Harmony use:** HVX workers continuously unpack `FNT-i8` / `FITQ` / `27L ViT Q8_0` weights into VTCM ping-pong slots while `hmx-queue` keeps SM8850's single HMX unit saturated with `0` idle bubbles.

2. **`P0 GO` — Hardware-Direct `W8A8` Dynamic Right-Shift & Zero-Point Bias (`htp/hmx-w8a8-utils.h:951–1067`):**
   - Fuses signed `int8` column sum (`v_sum_w`) and L1 norm (`v_l1_w`) directly into the HVX→VTCM tile unpack store (`2× Q6_Vw_vrmpyacc_VwVbVb` with `v_ones_s8` and `Q6_Vb_vabs_Vb`).
   - Computes exact overflow-free tightest power-of-2 shift `v_p = max(0, 17 - Q6_Vuw_vcl0_Vuw(v_l1_w << 7))` (since `127 * l1_w < 32768 * 2^p`), adds half-ULP nearest rounding `v_rnd = (1 << v_p) >> 1`, folds the `-128 * v_sum_w` activation zero-point offset straight into the HMX integer bias `v_ib = (32768 << v_p) + v_rnd - (v_sum_w << 7)`, and emits `v_exp_hi = (16 - v_p) << 10` / `v_exp_lo = (24 - v_p) << 10`.
   - Branchless signed-magnitude rescale via `hmx_qf32_to_i32_zp128` (`+ 0x43008000` [`128.5f`] in `qf32 → sf → i32`, then `vxor 0x80`).
   - **Harmony use:** Unlocks **`~55 TOPS` INT8 HMX** (`2×` FP16 rate) directly from `FNT-i8`, `FITQ SyAv`, `Q8_0`, and **`qwen4_vision_q8.q4v` 27L ViT** (`6.93 s → <100 ms` target!) without expanding weights to FP16.

3. **`P0 GO` — Dummy-Push Pointer-Recycling `dma-pipeline` & `dma-proxy` (`htp/dma-pipeline.h`, `htp/dma-proxy.c`):**
   - `dma_pipe_io_run` pre-seeds the ring with **zero-`nrows` dummy output descriptors** holding `out_buf[0..1]` in `.src`, then calls `dma_queue_pop(dma_q).src` / `.dst` in steady state to recycle ping-pong VTCM pointers directly through the hardware FIFO (zero side state, branch-free).
   - `dma-proxy` guards `volatile dma_descriptor_2d *hw_desc` `dmpoll()` loops with `#pragma clang loop vectorize(disable) interleave(disable)` to stop LLVM 21 from distorting polling latency.

4. **`P0 GO` — Chunked HMX Gated DeltaNet Prefill Formula (Commit `7258196b`, `#33831`, `2026-12-05`):**
   - Eliminate all `vscatter`/`vextract` ops; run **2-group HMX/HVX ping-pong** with **odd-stride VTCM bank padding** (`+128 B` to eliminate 32-bank conflicts during state transposes), **Wave-4 HVX micro-kernels**, **`:deep` HMX GEMMs**, `dual_hvx`, `ddr_spad_base` staging (zero stack spills), and single-pass fused `S *= g` + dot `S · k` (`gdn_mul_dot_f32` / `gdn_add_scaled_dot_f32`).
   - Pairs orthogonally with `anemll-forge`'s exact 3-step factored WY inverse `(I - N)(I + N^2)(I + N^4)` and `PolyStrata#590`'s `GDN_PAIR`.

5. **`P0 GO` — Parallel Factored 2-Step Newton-Raphson HVX Sigmoid (`htp/dsv4-hc-ops.c:1356–1395`, `#33565`):**
   - Range-clamp → `1.5 * 2^23` (`12582912.0f`) magic round → 1-cycle `Q6_Vw_vaslacc_VwVwR(v3, in_int, 24)` exponent injection → negative reciprocal seed `0xFEEEEBB3 - dn` → **parallel factored NR**: `p = (v3 * r) * (2 + rd)`, `q = 1 + (1 + rd)^2`, `out = p * q`. Halves critical-path latency for `HC` gates, `GDN` beta, and `DFlash2` / SwiGLU activations.

6. **`P1 GO` — Epilogue Fusions, Small-K Kernels, Tooling & Errata Validation:**
   - **GLU L1D tiling (`bd9a15f6`):** Stage `32×64` W8A8 `GLU` tiles in L1D (strip scratch in `ddr_spad_base`, never stack) with direct `Wqf32 → Vhf` pack + SW-pipelined 1-vec FP16 strips.
   - **Online FWHT + RMSNorm fusion (`c2d2fc6a`):** Fuse RMSNorm and online FWHT directly into `mul_mat` activation quant producer (zero DDR write-read round-trip).
   - **Small-K & safety (`4a31d3eb`):** Separate tiny-K batched HVX kernel (`hvx-mm-kernels-smallk.h`) for `router`/`HC`; zero-pad `K` to 32 on flat HMX 2D paths; cap FA softmax sink exponent when 0 keys visible (prevents `NaN`).
   - **Upstream LLVM 21 confirmation (`aa16847d`, `#34016`, `2026-12-07`):** Independently confirms Harmony's `NG-ISA-11` (`HEXAGON_Tools 21.0.04` `qf32` branch PHI miscompile emitting `vadd.sf` on unconverted `qf32` bits across tail branches) + flags IEEE `INF` edge cases in `f16↔f32`.
   - **Link flags (`cmake-toolchain.cmake`):** Ensure `-mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -fpic -Wl,-Bsymbolic` (`-Bsymbolic` removes PLT indirection on intra-`.so` hot calls).
   - **Long-context sparse indexer reference:** `htp/lightning-indexer-ops.c` (85 KB) is available under MIT when optimizing `32K–256K` QSA indexer latency.

## 2. Adreno 840v2 OpenCL & Kernel-Design Extrapolations (`ggml-hrx`)
- **Explicit host-side motif routing (`157.6 ms → 24.5 ms` compile time, `6.4×` faster JIT):** Dispatch dedicated narrow OpenCL kernels (e.g., tiled FP16 `32×32` ViT GEMM to replace our `104.8 s` un-tiled v1 shader, paired-row `FNT-i8` decode, odd-`K` tail) instead of branch-heavy mega-kernels.
- **Native partial last-superblock decode** (`K % 32 != 0`, matching ViT `mlp.linear_fc2 K=4304`) without falling back to slow scalar/tiled kernels.
- **Cross-packet scale & packed-byte load reuse:** Hoist block scale `d` and packed bytes in registers across 4 packets per row rather than issuing redundant per-packet `vload`/`load`.
- **Mapped readback vs explicit D2H copy (`gfx1201` note):** Keep `CL_MEM_ION_HOST_PTR_QCOM` zero-copy mapped buffers for small results.
