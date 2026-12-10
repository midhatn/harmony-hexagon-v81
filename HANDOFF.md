# HANDOFF.md — Project Checkpoint & Open Priorities

> **Last updated:** `2026-12-10`  
> **Canonical rules:** [`AGENTS.md`](AGENTS.md) · **Full roadmap:** [`ROADMAP.md`](ROADMAP.md) · **Workflow & review:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · **HF weights rules:** [`docs/HUGGINGFACE_POLICY.md`](docs/HUGGINGFACE_POLICY.md)  
> **Note:** This document summarizes verified project-wide baselines and the immediate handoff queue. Update it only when a project-wide milestone changes — track day-to-day task claims and discussion in GitHub Issues and PRs.

---

## 1. Current Verified Baselines (Live `SM8850`, Stock `2,112 MHz` DSP)

All live measurements below were recorded on an unrooted 16 GB Android 16 `SM8850` phone (`NX809J`, `8.00 MiB` VTCM, `9.5 GiB` `dma40` unless noted, explicit `--tokenizer tokenizer.q4t`, `0` fallbacks). Full tables live in [`tests/BENCHMARK_REPORT.md`](tests/BENCHMARK_REPORT.md) §15–§15.3.

- **Active verified DSP skeleton (v3 `FNT-i8`):** `arm15_quant_rocket.so` (`452,352 B`, `SHA-256: 53f5aa4f7aec98af...`, `0 DT_NEEDED`, `0` inner spills, `59` HW loops).
  - Golden parity (`V3_bal_11g`, `tok1 = 760`): `cos = 0.9999411` vs `host-ref` (`max = 0.15311`, `5/5` exact top-5), `cos = 0.9948603` vs BF16 oracle, `top1 = 2614`, `nan = 0`, `inf = 0`, `rollback_exact = true` (`rollback_max_abs_diff = 0`).
  - **C11 palindrome (`39+64`, `V35_zipf_12g`, `14.24 GB`, `31–33°C` batt):**
    - `mtp d=3 --shortlist`: `9.8` read / **`11.4` write tok/s (`16.0` zero-miss)** — `5.40 / 7.58 tok/s/GHz`, `87%` acc (`AL = 3.37`), `80.8%` cache hit, `9,286 ms` total.
    - `dflash2 d=4 --shortlist`: `10.3` read / `9.8` write (`16.2` zero-miss), `88%` acc (`AL = 4.27`), `df2 = 809.2 ms`.
  - **Other packs (`39+64`, `mtp d=3 --shortlist`):**
    - `V3_bal_11g` (`14.29 GB`): `9.7` r / **`11.3` w (`15.9` zm)** (`5.35 / 7.53 tok/s/GHz`).
    - `V3_iq_13g` (`16.34 GB`, `4,096`-tok BF16 `KLD = 0.11105` **PASS**): `9.6` r / `9.8` w (**`16.9` zm**, **`8.00 tok/s/GHz`** peak).
    - `V3_max_17g` (`20.36 GB`, `KLD = 0.05445` **PASS**): `9.0` r / `6.8` w (`14.6` zm).
  - **Long prompt (`378+32 c64`, `V35_zipf_12g`, `spec off`):** `9.8` r (`38.42 s`) / `9.5` w (`12.4` zm), `moe = 20,998 ms` (`--layer-major 1` verified 0-ULP bit-exact, saving `1.23–1.49 GB` UFS on `V35_zipf_12g` and `4.13 GB` on `V3_max_17g`).
- **Active verified host binaries (`RUNPATH=[/vendor/lib64]`, exact `4 NEEDED`: `libcdsprpc.so`, `libdl.so`, `libm.so`, `libc.so`):**
  - `q4-npu-v38` (`537,328 B`, `SHA-256: a4a870efc72e9d20...`): Added `4×4` ARMv8.2-A `vdotq_s32` (`sdot`) micro-kernel + `tanhf` GELU for the 27L `Q8_0` ViT (`src/vision_enc.c`). Standalone `--vision-dump-emb` back-to-back A/B at `26.0°C` batt (idle screen-off CPU governor `384–537 / 768 MHz`):
    - `golden_224.png` (`7×7`, `49` toks): `7,940.6 ms → 2,409.6 ms` (**`3.30×`**), `cos = 0.9985577` vs golden (`0` NaN/Inf).
    - `shapes_384x256.png --vision-preset 64` (`6×9`, `54` toks): `9,113.1 ms → 2,709.3 ms` (**`3.36×`**), `cos = 0.9956947` vs `v37`.
    - `shapes_384x256.png --vision-preset 128` (`8×12`, `96` toks): `16,571.4 ms → 6,105.7 ms` (**`2.71×`**), `cos = 0.9993877` vs `v37`.
    - E2E multimodal sanity (`V3_iq_13g`, `7 GiB`, preset `64`, `26.0→26.0°C` batt, `VmRSS: 25 MB`): **3/3 PASS** (`Red square`, `Blue circle`, `Green rectangle`).
  - `q4-npu-v39` (`537,592 B`, `SHA-256: a704d255a5f2966b...`): Additive Harmony v4 `FITQ 1.0` wiring (`qtype = 60..63`, `Q4_LAYOUT_HVX_FITQ32 = 7` auto-`dma40`, histogram log, `tests/q4_format_verifier.py` entries, `341/341` unit tests pass, `0` warnings, `194` `sdot` insns preserved).
- **Backward-compat v4 skeleton boot (`arm16_fitq_v81.so` + `q4-npu-v39`):** Passed live `SM8850` `--verify-golden --tokens 760` on `V3_bal_11g` (`top1_id = 2614`, `rollback_exact = true`, `rollback_max_abs_diff = 0`).

---

## 2. Harmony Quant v4 (`FITQ 1.0`, 100%-RAM-Fit) Status

### Completed & Verified
- **Real-data A100-80GB ceiling gate (`hw_quant/v4/fitq_upstream_bench.json`):** Using upstream Apache-2.0 `Morrowmake/fitq` (commit `06529180b5362799fbd9252a6b619152e55c26aa`, `hx_pmfast32`), **16/16** tested `Qwen/Qwen4-35B-A3B` expert matrices (`L00, L15, L24, L36`, 2 experts each, `damp = 0.01 mean`, `post_sv = True`) beat exact 65,536-state `FNT-i8` Viterbi (`0/4096` wire mismatches vs `hw_quant/v4/fitq_ref.h`):
  - `t2 keep=256` (`2.008 / 2.034 bpw`): `+0.591 dB` weighted `H_in` (`gu: 16.002` vs `15.293`, `dn: 12.447 / 12.697 2S` vs `12.093 / 12.111`).
  - `t2 keep=512` (`★ selected`): **`+0.684 dB`** weighted `H_in` (`gu: 16.095 / 16.418 2S`, `dn: 12.541 / 12.791 2S`, `dn` tail-MSE ratio `0.920`), `L00 gu +1.69 / +1.78 dB`, outlier `L36.e17 dn +1.196 dB`, peak at `scale_mult = 1.000` with `unit_t2 = 0.018788149`.
  - *(Note: earlier `hw_quant/v4/v4_fitq_pilot_report_clean.json` scored `−0.179 dB` strictly due to eager-PyTorch `beam=16` and an incorrect `t2` unit constant `0.020539`; retained unmodified for audit transparency.)*
- **Additive ABI (`include/q4_format.h`):** `Q4_QT_HVX_FITQ_{T2,T2P5,T3,T4} = 60..63`, `Q4_LAYOUT_HVX_FITQ32 = 7`, exact 128-byte `q4_fitq_mat_hdr_t` (`"FTQ1"`, `reserved[84]`, `_Static_assert(sizeof == 128)`).
- **Canonical reference & encoder (`hw_quant/v4/`):**
  - `fitq_ref.h` and `fitq_syav_codecs.py` synced to `FITQ_UNIT_T2_F32 = 0.018788149f` and upstream 4-lane planar `t4` fine-word packing (`(fine_words[t >> 2] >> (2 * (t & 3))) & 0x03030303u`).
  - `colab_v4_encode_ram95g.py` (exact 1,057-line Apache-2.0 resumable encoder used for `L00..L23`; `py_compile` exit `0`).
  - `V4_RAM95G_MANIFEST.json` (exact rotation equation, dequant constants, `t4` auto-promotion policy, and `layer_LL.pt` tensor schema).
- **Streaming `.q4rm` splicer (`hw_quant/v4/merge_v4_fitq_q4rm.py`):** Passed `--selftest` (`max_abs = 0` vs `fitq_ref.h` compiled with `gcc`) and full 40-layer structural verification in `27.15 s` (`passed: true, issues: []`, exact 2-class slab split `10,080 × 776 KiB` + `160 × 1,032 KiB`, `0 B` internal slab waste; `9.472 GiB` weights / `9.736 GiB` total w/ 4K KV using `A_iq_v2` dense + `W4_G64` `lm_head`, or `9.687 GiB` weights / `9.951 GiB` total using `W4_max_v2` `Q8_G64` dense).
- **Hexagon v81 VLIW assembly (`dsp/asm/hvx_fitq_v81.S`, `dsp/q4_fitq_ops.c`, `dsp/q4_fitq_v81.h`):**
  - **Offline 1T `hexagon-sim --mv81` ONLY (not live silicon throughput):** `max_abs_i32 = 0` on all 4 kernels (`t2_k1`, `t2_k2`, `t2_k4`, `t4_k1`), `0` inner spills, `0` warnings.
    - `t2_tile32_k1`: `3.11` VLIW pkts / 128w (`9.34 pcyc/128w`, `0 B` frame; `4.44×` vs `FNT-i8 k4` sim `41.44`).
    - `t2_tile32_k2`: `1.91` pkts / 128w-tok (`5.75 pcyc/128w-tok`).
    - `t2_tile32_k4`: `1.27` pkts / 128w-tok (`3.83 pcyc/128w-tok`; `4.62×` vs `FNT-i8 k4 nt=4` sim `17.69`).
    - HVX `epilogue_512`: `681 pcyc` (`29.8×` vs initial scalar `20,325`, `max_rel = 9.805e-08`, exact `int64` floor-split DC removal + non-FTZ FP16→FP32).
    - Full 1-expert `gate_t2 + up_t2 + SwiGLU + down_t2` 1T sim: `302,673 / 213,573 / 165,851 pcyc/tok` (`nt = 1 / 2 / 4`, `rel_i8_vs_fp64 = 9.19e-8 .. 1.51e-7`).

### Built — **NOT YET Verified on Live `SM8850` Silicon**
- **`arm17_fitq_v81.so` (`dsp/q4_fitq_v81.h`, `dsp/q4_fitq_ops.c`, `dsp/moe_fused.c`, `dsp/tests_sim/test_fitq_sim.c`):**
  - **Why built:** Initial `arm16_fitq_v81.so` parsed an `L00`-replicated `FITQ32` harness cleanly (`auto-dma40`, `fitq32=10240`, `nan=0`), then triggered a CDSP PD reset (`ring_loop_rc = 0x8000040d`) at `mb_layer = 0` on both `10G` and `7G` budgets due to oversized FastRPC caller-thread stack frames (`~9.1 KiB` in `moe_fitq_prepare_gu_cache`, `~8.7 KiB` in `q4_fitq_mat_forward_f32`).
  - **What changed:** Moved temporary scratch buffers off the caller stack into aligned heap state; aligned 128 B headers and `< 128 B` HVX copies.
  - **Already verified offline:** `dsp/build_dsp.sh all` (`0` warnings, `v81_flag = True`, `0 DT_NEEDED`, `0` inner spills across all 4 `.S` objects, `65` HW loops total: `33 + 11 + 15 + 6`), caller `allocframe` reduced to `moe_fitq_prepare_gu_cache = 0x40 B`, `q4_fitq_mat_forward_f32 = 0x300 B`, `q4_fitq_gate_up_forward_f32 = 0x138 B`, `moe_eval_expert = 0xc0 B`, `q4_fitq_copy_128b = 0x80 B`; `host-ref` `test_golden_host --unit-only`: **`total_fails = 0`**. `SHA-256: 8e84dc6209232f14...` (`502,528 B`).
  - **Pending (unverified):** Re-running `test_fitq_sim.elf` on `hexagon-sim --mv81` (optional regression check), pushing `arm17_fitq_v81.so` to `SM8850`, confirming `V3_bal_11g` golden parity (`tok1 = 760`), and booting the `FITQ32` `L00`-replicated harness to confirm the `0x8000040d` fault is resolved and profile live `FITQ 1.0` `tok/s` (`moe` ms, `dma_wait` ms, `dma_buf` hit %).

### In Progress Offline (Maintainer Checkpoint — Weights Excluded from Git)
- **`V4_fitq_ram95g` 40-layer (+ `blk.40` MTP) GPU encode:**
  - **Completed & SHA-256 verified offline:** **`24 / 41` layers** (`layer_00.pt .. layer_23.pt`, `195.6 MiB` each, `c11_mism = 0` on all 24 layers, `54.4 min` on `A100-SXM4-80GB`, `L11.e154` pinned to `t4` at `30.217 dB` `2S`). Mean `L00..L23`: `gu H_in = 15.024 dB`, `dn_t2 H_in = 12.589 dB`, `dn_t2 2S = 12.733 dB`. No cloud GPU runtime is currently active.
  - **Remaining:** **`17` layers** (`layer_24.pt .. layer_39.pt` + MTP `layer_40.pt`; `~38.5 min` at `~136 s/layer` on `A100-80GB`), resumable directly using `hw_quant/v4/colab_v4_encode_ram95g.py` and the exact contract in `hw_quant/v4/V4_RAM95G_MANIFEST.json`. (Mandatory pins in remaining range: `L24.e247`, `L36.e17`.)

---

## 3. Immediate Next Queue (Claim an Issue Before Starting)

1. **Verify `arm17_fitq_v81.so` on live `SM8850` silicon** (requires device): backward-compat `V3_bal_11g` `--verify-golden --tokens 760`, then boot `FITQ32` `L00`-replicated harness (`0x8000040d` resolved check + frequency/temp-normalized timing breakdown, explicitly labeled as a single-layer-replicated harness).
2. **Finish `V4_fitq_ram95g` layers `L24..L40` + `4,096`-token BF16 KLD eval** (requires A100/H100 GPU + maintainer's `L00..L23` checkpoints for full KLD/merge): resume `hw_quant/v4/colab_v4_encode_ram95g.py` from `L24`, verify `L24.e247` and `L36.e17` `t4` pins and `c11_mism = 0`, run full true-BF16 `4,096`-token KLD check before shutting down the GPU, then merge with `hw_quant/v4/merge_v4_fitq_q4rm.py --mtp-fitq layer_40.pt` (saves `~207 MiB` vs base `W4_G64` MTP so `T1 + T2` reaches 100% RAM residency at stock `10.8–11.0 GiB` `MemAvailable`).
3. **Full-model `V4_fitq_ram95g` live `SM8850` benchmark suite** (after #1 and #2): stock-clock frequency/temp-normalized `tok/s` and `tok/s/GHz` across `off`, `mtp d=1/3 --shortlist`, `dflash2 d=4 --shortlist`, long-prompt `378+32 c64`, and `--layer-major 0|1`, plus update `README.md` top banner and `tests/BENCHMARK_REPORT.md`.
4. **Independent code tasks (no `SM8850` or GPU required to draft; clearly mark silicon verification pending):**
   - Async `hmx-queue` design + dynamic-shift W8A8 INT8 Deep-HMX tiled prefill / 27L ViT (`< 100 ms` target — check roofline & errata first).
   - Embedded `web/index.html` photo token-budget preset buttons (`64t / 128t / 192t / 256t`).
   - Multi-turn dual recurrent prefix checkpoints + UFS prefix ring.
   - Optional: refresh `README.md` headline badge/section once `V4_fitq_ram95g` passes full KLD and live silicon benchmarks.

## 4. Explicitly Held (Do NOT Execute Without Maintainer Approval)
- **Hugging Face release (`MidhatN/Qwen4-35B-A3B-HexagonV81`):** Upload held until maintainer explicitly approves (follow [`docs/HUGGINGFACE_POLICY.md`](docs/HUGGINGFACE_POLICY.md)).
- **Overclocking / thermal-ceiling sweeps:** Only after stock-clock frequency- and temperature-normalized baselines are locked.
