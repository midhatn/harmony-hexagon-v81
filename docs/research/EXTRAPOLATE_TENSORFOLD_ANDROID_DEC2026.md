# Extrapolation: `ThinkOffApp/tensorfold-android` & `ThinkOffApp/TensorFold@android-vulkan` (Dec 9, 2026)

- **Primary URL (app wrapper):** `https://github.com/ThinkOffApp/tensorfold-android` (pushed `2026-12-09T20:43:13Z`)
  - **License:** **`AGPL-3.0-only`** (`app/`, `scripts/`, `tests/`, Gradle files) — **EXCLUDED! Copy ZERO code, JNI, Java, or scripts.**
- **Upstream engine repo/branch:** `https://github.com/ThinkOffApp/TensorFold/tree/android-vulkan` @ commit `d7e9f05617daf7d76cc3c9d5b448cff6ab78cfa1` (fork of `ashhart/TensorFold`)
  - **License:** **`Apache-2.0`** (clean-room compatible for architectural/shader extrapolation).
- **Model checkpoint used:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`Apache-2.0`, `~47 GB` on storage) + offline-requantized `mtp_experts_nvfp4.safetensors` (`requant_mtp_nvfp4.py`, shrinks BF16 `blk.40` MTP experts to NVFP4 for 2-tok/pass speculative drafting).

## 1. Key Published Numbers on Same-Generation Adreno 840 (SM8850 Class, 12 GB RAM, Vulkan 1.4.295)
Settings: cold fresh-process cache (**`4,608 MB`** expert cache — vs Harmony's `6,656 MiB` T1+T2 on 16 GB), **`TF_VK_Q4=1`** (4-bit `g64` dense body + 4-bit `lm_head`, drops teacher-forced top-1 match vs 8-bit CPU ref from **`97.9%`** [8b] → **`87.0%`** [4b body / 8b head] → **`85.9%`** [4b body + head]!), **`TF_VK_MTP=1`** (draft 1 / verify 2 via dedicated `*_m2.comp` shaders), `SKIN 33.3–35.0°C`:

| Prompt | Out | Draft Acc | Cache Hit | Z Fold8 | S26 Ultra | Start-up |
|---|---:|---:|---:|---:|---:|---|
| Story (lighthouse) | 135 | 46/89 | 91.3% | `10.89 tok/s` | `8.99 tok/s` | Fold8 `7.2–12.4 s` |
| Short fact (Finland) | 9 | 4/5 | 78.3% | `11.24 tok/s` | `9.51 tok/s` | S26U `5.7–6.0 s` |
| Finnish (sauna) | 219 | 64/155 | 92.8% | `7.56 tok/s` | `9.20 tok/s` | — |
| List (Norway, 10 items) | 256 | 109/146 | 89.7% | `8.23 tok/s` | `10.74 tok/s` | — |
| Arithmetic (train) | 44 | 20/24 | 84.2% | `11.54 tok/s` | `10.17 tok/s` | — |
| Code (palindrome) | 256 | 119/135 | 84.7% | `10.45 tok/s` | `8.80 tok/s` | — |

Demo screenshot (S26 Ultra, 669 tokens HTML particle page): **`7.26 tok/s` decode**.

## 2. Six Concrete Extrapolations for Harmony (Hexagon v81 Bare-Metal)
1. **Dedicated `K=2` (`*_m2`) specialized decode-verify kernels!** TensorFold compiles a paired `*_m2.comp` variant for *every* hot op (`hc_up_mix_q4_m2`, `hc_wb_norm_m2`, `gdn_front_m2`, `gdn_recur_m2`, `ple_conv_m2`, `router_logits_m2`, `shared_gate_up_act_q4_m2`, `moe_gate_up_silu_m2`, `moe_nvfp4_tg32_m2`, `q4_gemv_m2`, `q8_gemv_m2`, `writeback_m2`) so **1-token MTP draft + 2-token verify executes in the exact same single weight-load bandwidth pass** (near `2×` decode whenever MTP accepts — their table gets `46–119` accepts out of `89–155` draft steps = **`~41–88%`** step ratio, pushing `~5–6 tok/s` raw up to `8.8–11.5 tok/s`!).
   - *Action for Harmony:* Specialize `K=2` (and `K=4`) lockstep activation broadcast in our Hexagon v81 `FNT-i8` (`TRELLIS32`), `FITQ` v4, and `TILE32` dense `q4/q8` HVX kernels so `mtp1`/`mtp3` verify reads weights & FP32 GDN state `S` **once** instead of multiplying latency!
2. **Keep dense body high precision (`W6`/`Q8`), confirm 4-bit body accuracy cliff!** TensorFold's own teacher-forced audit quantifies the exact penalty of dropping `Qwen4-35B-A3B` dense weights to 4-bit `g64`: top-1 match vs 8-bit falls **`97.9% → 87.0%` (`−10.9 pp`)**, while dropping `lm_head` 8b→4b costs only `−1.1 pp` (`87.0% → 85.9%`).
   - *Action for Harmony:* Directly validates our **`V4_fitq_ram95g`** primary spec (`hw_quant/v4/SPEC_FITQ_V4.md`): keep `GDN/QSA/shared/PLE/idx` at **`t6` / `W6_G64`** (NOT naive 4-bit!) and quantize `lm_head` to `Q4_G64` (`257.7 MiB`, saving `~304 MiB` at minimal `~1.1 pp` drift) with `GDN S` in FP32 (`60 MiB`)! Also offer an opt-in `--dense-fast` speed tier (`V4_fitq_ram90g`, 4-bit dense) clearly labeled as a speed/accuracy tradeoff.
3. **Quantize `blk.40` MTP routed experts down from BF16 (or W4 → `t2`/NVFP4)!** Harmony already packs `blk.40` MTP experts in `HVX_W4_G64` (`461 MiB`, far smaller than upstream BF16); dropping `blk.40` experts to **`t2` (`~195 MiB`)** in v4 keeps 100% of MTP warm inside `dma_buf` with `−266 MiB` saved!
4. **Fused `moe_gate_up_silu` + `moe_combine_shared` + `shared_gate_up_act` + `hc_wb_norm` kernels:** Every unfused intermediate writeback (`g_buf`, `u_buf`, `y_sh`, `y_routed`) wastes memory traffic and barrier dispatch latency on SM8850 (independently confirmed today when moving `moe_eval_expert` `g_buf`/`u_buf` out of `vtcm->moe.inter` cut `moe_miss` **`2.04×`** from `72.7 s → 35.7 s`!).
   - *Action for Harmony:* Fuse **`SiLU(gate) * up` + FP32→INT8 activation pack** directly into `q4_fnt_gu_worker` (eliminating the single-thread scalar `moe_silu` `expf()` pass over `512 × nt` elements across 40 layers!).
5. **Cold-start & `power_ablation.sh` split (compute vs flash power) + skin thermal status logging:** Measure `start-up load time` (Harmony preloads `6,518–7,010` experts, worth adding an optional lazy-preload fast-start flag for interactive chat!) and log Android thermal status + battery current draw (`compute` vs `UFS flash` W) in our verification harness.
6. **Direct competitive standing (live right now on SM8850):**
   - TensorFold Android hits `8.80 tok/s` (S26 Ultra) / `10.45 tok/s` (Fold8) on **Code** using **4-bit dense (`85.9%` top-1 match)** + **2-tok MTP drafting** + **`47 GB` storage**.
   - Harmony `arm13` + `q4-npu-v36` **just hit `8.8 tok/s` (`spec=OFF` single-token decode!)** on `V35_zipf_12g` (`14.24 GB`, **`3.3×` smaller on disk**, full high-precision `W6/Q8` dense body, native 27L Vision, `2,112 MHz` stock clock, `34°C` battery) — before enabling **`MTP` speculative decoding** (`K=2/4`), **`--layer-major 1` prefill**, **fused HVX `SiLU*up`**, **`INT8 HMX`**, or **100%-RAM-resident `V4_fitq_ram95g`**!
   - Also notes browser-side UX win (Apache-2.0 clean-room idea, NOT copying their AGPL Java): we can add Web Speech API voice input/TTS and live HTML preview iframe to our embedded `127.0.0.1:8080` single-binary web UI later if desired (0 APK, 0 AGPL!).
