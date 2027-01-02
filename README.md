<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Engine `v5.0` — Bare-Metal Qualcomm Hexagon `v85`/`v81`/`v79` + Adreno + ARM64 Inference Suite

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Verification: TRUST.md](https://img.shields.io/badge/Verification-TRUST.md%20%2868%2F68%20ASM%20%2B%20CBMC%2010%2F10%29-blue.svg)](TRUST.md)
[![Target: Hexagon v85 / v81 / v79](https://img.shields.io/badge/DSP-Hexagon%20v85%20%7C%20v81%20%7C%20v79%20%28SM8750--SM89xx%29-red.svg)](docs/SUPPORTED_DEVICES_MATRIX.md)
[![Model: Qwen4-35B-A3B + Voice + AV Video + FLUX.2 + Waraqa OCR](https://img.shields.io/badge/Suite-Qwen4--35B--A3B%20%2B%20Voice%2FAV%20%2B%20FLUX.2%20%2B%20Waraqa-purple.svg)](docs/QWEN4_MATH_SPEC.md)
[![Status: Engine v5.0.0](https://img.shields.io/badge/Engine-v5.0.0%20%7C%208%2F12%2F16GB%202.02bpw%20%7C%2038.4%20wall%20%2F%2043.8%20zm%20Code%20%7C%20561%20tok%2Fs%20Prefill%20%7C%2035.3x%20AR%20ASR-brightgreen.svg)](https://github.com/midhatn/harmony-hexagon-v81/releases/tag/v5.0.0)

**Harmony** is a from-scratch, zero-framework, bare-metal **C11 + Hexagon `v85`/`v81`/`v79` VLIW/HVX/HMX + Adreno OpenCL/Vulkan + ARM64 `I8MM`/`SDOT`/NEON** on-device inference suite and hardware co-designed quantization toolchain (`FITQ 2.0.7`, `C2A W2`, `Q4E2`, `Q4D`, `Q4VP`, `HQUR`, `Q4IM`, `Q4OCR001`, `Q4AU`, `Q4ST`). **[Engine `v5.0.0`](https://github.com/midhatn/harmony-hexagon-v81/releases/tag/v5.0.0)** (`36deff0`, `17/17` verified binary assets + `SHA256SUMS.txt` + keyless Sigstore SLSA attestation, `>300k` net LOC purged under a strict `Apache-2.0` / `MIT` / `BSD` / `CC-BY-3.0` commercial license firewall) unifies **five** on-device native pillars for retail unrooted **`>= 8 GB` RAM** Snapdragon flagships (**live silicon-verified on `SM8850` Hexagon `v81`**; compiled, `check_asm.py` & `hexagon-sim` verified for `SM8845` `v81` Beta, `SM8750` `v79` Beta, and forward-compatible `SM8950`/`SM8975` `v85` Beta):

1. **Bare-Metal `Qwen4-35B-A3B` (55.48B) Hexagon `v85`/`v81`/`v79` LLM Engine (`dsp/`, `src/`):** Universal **`2.02 bpw` FITQ 2.0.7 + Dual-Regime Heal (`Qwen4-35B-A3B-Harmony-V50-2.02bpw.q4rm`, `9.02 GiB`)** + Arabic-enriched **`DFlash-2`** (`dflash2_harmony_v50_ar_w4q8.q4d`, `23,707 -> 0` dead codebook groups revived) + `FR-Spec` `.q4vp` + `C2A W2` LM-head + `RBA` (`>=64K` / `<=16K` 0-ULP native) + `HorizonKV` BrowSA & `mnemo-kv` + `DECODE_SPLIT_OVERLAP` + `Q4AE` AES-256-GCM KV crypto-shred: live `SM8850` verified **`560.55 tok/s`** `P=2000` / **`542.21 tok/s`** `P=4096` lossless prefill (`16 GB`), **`276.78 tok/s`** `P=2000` (`8 GB`), **`38.4 tok/s` wall / `43.8 tok/s` zero-miss** (`16 GB` Code, `AL=6.10`; `39.8 tok/s` @ `4.4 GHz`), **`23.0 / 40.5 tok/s`** (`8 GB` Code), **`23.1 / 27.4 tok/s`** (`16 GB` EN), **`15.3 / 17.6 tok/s`** (`16 GB` AR), **`15.4 / 18.6 tok/s`** (`16 GB` Quran `--strict`, `135/135` chars 100% bit-exact `16G == 8G == --spec off`), Canonical 5-AR LM-Eval **`67.88%`** (`+1.20 pp` vs `v4.2.2`, native `arabicmmlu` **`70.41%`**, `wikitext` PPL **`11.827`**), Sacred Quran **`5/5` (`100.0%`)**, and **10-min continuous thermal soak (`603 s`, `31/31` HTTP 200, `9,377` tokens, `99.5%` Code retention, `THERMAL_STATUS=0 (NONE)` `117/117`, `0` CDSP SSR / `0` scalar fallbacks)**.
2. **Bare-Metal Full-Duplex Bilingual Voice Engine (`src_audio/`, `hw_quant/audio/`):** ARM64 `I8MM`/`SDOT` (`libharmony_audio_engine.so`, `16 KB PT_LOAD`, `0%` NPU contention, `0 MB` idle RAM on voice close) — **`Cohere Transcribe 2.0 Nano`** (`280.6 MiB`, `Apache-2.0`): live `SM8850` (6T) **AR `283.90 ms` (`35.3×` RT)**, **EN `190.87 ms` (`46.1×` RT)**, **AR+EN Code-Switch `82.02 ms` (`34.0×` RT)** with Aho-Corasick hotwords, `500 ms` provisional streaming partials & `10 ms` CTC word timestamps + **`Smart Turn v3.2`** (`7.9 MiB`, `66.5–82.6 ms`, `BSD-2-Clause`) + optional BYOM **`TelegramMessenger/TinyASR`** (`Apache-2.0`, 12-dialect Arabic Zipformer2-TDT, `225.99 ms`, `44.3×` RT).
3. **Pure-C11 Audio-Visual Video Understanding Engine (`src_audio/q4_av_*`, `libharmony_av_video_engine.so` & `q4-av-video`):** `227 KB` JNI `.so`, `5` JNI exports, `14.42 MiB` pack providing on-device speaker diarization (`3D-Speaker CAM++`, `Apache-2.0`), soundscape detection (`CED-Tiny`, `Apache-2.0`), face detection (**`metrika-labs/FaceDetector-small`**, `Apache-2.0`, `score=0.9354`, zero WIDER-FACE), and active speaker attribution (`LR-ASD`, `MIT`).
4. **Bare-Metal Hexagon `v85`/`v81`/`v79` + Adreno OpenCL Image Studio Engine (`dsp_img/`, `src_img/`):** Certified universal **`8 GB / 16 GB` `4.31 GiB` `ET_N/2` `FLUX.2-klein-4B`** bundle (`Apache-2.0`, 4-step DiT + `Qwen3-4B` `Q8_G64`-embed TE + **`FLUX.2-small-decoder`** BF16 VAE, `256×256` `13.55 s` / `512×512` `26.38 s`, Path-A-strict UFS streaming on 8 GB) + pure-C11 **`madebyollin/taef2`** (`MIT`, `2.71 MiB`) live step previews (**`485.26 ms/step`**, `3.80×` faster 4-step preview budget, `0`-ULP bit-identical) + pure-C11 **`QuickSRNetLarge 4×`** (`BSD-3-Clause`, `0.90 MiB`) feathered-tile `256->1024` upscaler (`1.62–1.65 s`, end-to-end `1024×1024` in **`16.06 s`**).
5. **Bare-Metal ARM64 `I8MM`/`SDOT` + Hexagon HMX Arabic & Uthmani Mushaf OCR (`src_ocr/`, `dsp_img/`, `hw_quant/ocr/`):** `libharmony_ocr_engine.so` (`16 KB PT_LOAD`) powering **`Waraqa Turath H=96`** (`33.4 MiB`, `Apache-2.0`, live `SM8850` **`130.71–141.52 ms/page`**, `-25.6%` faster vs `v4.2.1`, `fallbacks=0`, pure-C11 searchable stacked-diacritic Arabic PDF 1.4 export) + **`Tanzil HQUR`** (`CC BY 3.0`) 100% verbatim Hafs 'an 'Asim Quran verifier.
6. **Universal `8/12/16 GB` Snapdragon Support & Permanent Safety Gates (`v5.0.0`):** Triple-target `v85` + `v81` + `v79` DSP skeletons (`6/6` ELFs passing `tests/check_asm.py` `68/68` self-test, `0/0/0/0/0` hazards, `hmx_cb_hvx=0`, `l2f=2`, `DT_NEEDED=[]`), `10/10` `16 KB PT_LOAD` ARM64 ELFs (`5` Play JNI + `5` CLIs, NDK `--gc-sections` + `--icf=safe`), `5/5` GNU Build-ID native debug symbols, `Q4AE` AES-256-GCM KV encryption + `0 ms` crypto-shred, `IRIDIS` off-Prime thermal affinity & Adreno step-down, `CBMC 6.6.0` (`10/10` harnesses), `ASan/LSan/UBSan` fuzz gates, and **`midhatn/harmony-android` `v5.0.0`** (`versionCode = 24`, `1,300/1,300` Play + `1,300/1,300` Sideload tests, `PLAY_PERMS = 12`, `FORBIDDEN_PERMS_COUNT = 0`).

---

## Verification Boundary & Trust Model ([`TRUST.md`](TRUST.md))

Harmony separates **mechanically enforced build gates**, **oracle-tested parity**, and **explicit platform assumptions** in [**`TRUST.md`**](TRUST.md):

- **Mechanically Verified on Every Build ([`tests/run_v30_release_gate.py`](tests/run_v30_release_gate.py) — `v5.0.0` `19/19 PASS` / `v3.0` historical `33/33 PASS` + `EG-B12` Formal Gate):** Static Hexagon `v85`/`v81`/`v79` ELF/ASM audit across all `6/6` DSP ELFs (`tests/check_asm.py` `68/68` self-test: `0/0/0/0/0` hazards, `0` spills, `0` nested calls, `0` banned `.sf` ops, `hmx_cb_hvx=0`, `l2f=2`, `0` `DT_NEEDED`, `<= 4096 B` frames), **`CBMC 6.6.0` (`10/10` harnesses `VERIFICATION SUCCESSFUL`, `18,284` checked properties, `0` failed) + Clang `21.1.8` Static Analyzer (`0` compile errors / `0` HIGH findings across all active C11 TUs including `src_audio/q4_av_*`)**, 4-thread `hexagon-sim` E2E gates (`dma_oob=0`, `dma_overlap=0`, `fails=0`), ARM64 `16 KB` `PT_LOAD` (`0x4000`) + `-fstack-protector-strong` + `-D_FORTIFY_SOURCE=2` & `AAPCS64`/`0`-relocation OCR+Audio ASM ELF audits, verified Play JNI export surfaces (`5/5` Play JNI libraries with `0` forbidden `DT_NEEDED` and `5/5` GNU Build-ID `.so.dbg` parity), Adreno Vulkan SPIR-V 1.6 guardrails (`G1–G4`, `0` violations), **`tests/run_asan_ubsan_gate.sh` (`0` ASan / `0` LSan / `0` UBSan across all host/img/ocr/audio/av-video C11 suites + adversarial fuzz targets)**, `hw_quant/` unittest suites (`audio`, `image`, `ocr`, `v7`, `video`), load-time HW `SHA-256` verification, `tests/check_numbers_ledger.py` (`114/114 PASS`), and `0` telemetry / `PLAY_PERMS = 12` / `FORBIDDEN_PERMS_COUNT = 0` (Google Play flavor).
- **Oracle-Tested Parity:** `test_golden_host --unit-only` (`total_fails=0`), `test_kernels_sim` & `test_decode_regression_sim` (`fails=0` on `v81`/`v79`/`v85`), full host/img/OCR/audio/AV-Video C11 suites (`0.00%` CER + searchable Arabic PDF, `0` ASan/UBSan), **`1,300/1,300` Play + `1,300/1,300` Sideload** Android unit tests, `harmony_mcp v1.2.2` Go `-race` tests (`0` races), and live `SM8850` silicon verification (`v5.0.0` Equal-VRAM A/B, 5-pillar multimodal smoke, `10-min` continuous thermal soak, `NDGuard` `10×` greedy repeatability, LM-Eval Canonical 5-AR `67.88%`, Sacred Quran `5/5` `100.0%`).
- **Explicit TCB & Future Scope:** Qualcomm FastRPC/QuRT/cDSP firmware, Android OS/Bionic/ART/AudioRecord AEC, Adreno drivers, and compilers are documented as trusted platform components; Snapdragon 8 Gen 6 silicon micro-tuning waits for physical Gen 6 hardware (while `v85` LLM + Image skeletons ship compiled, `check_asm` & `hexagon-sim` verified), and phone video generation is deferred ([`ROADMAP.md`](ROADMAP.md), [`TRUST.md`](TRUST.md)).

---

## 4-Repo Cross-Connected Harmony Ecosystem (Single Source of Truth)

This repository (`midhatn/harmony-hexagon-v81`) is the **pure bare-metal inference engine, DSP/ARM64 assembly, runtime library, and quantization toolchain**. All four decoupled repositories are cryptographically cross-pinned and independently verifiable with a single command (`python3 -B tests/verify_cross_repo_truth.py --live --check-urls`):

| Repo | Repository & Release | License | Role & Cross-Repo Verification Contract |
| :--- | :--- | :---: | :--- |
| **1. Bare-Metal Engine *(this repo)*** | [**`midhatn/harmony-hexagon-v81`**](https://github.com/midhatn/harmony-hexagon-v81) ([`v5.0.0`](https://github.com/midhatn/harmony-hexagon-v81/releases/tag/v5.0.0)) | `Apache-2.0` *(+ MIT skill)* | Bare-metal Hexagon `v85`/`v81`/`v79` LLM (`dsp/`) & Image (`dsp_img/`) skeletons (`6/6` passing `check_asm.py`, `0 DT_NEEDED`; `v81` live `SM8850`-verified, `v79`/`v85` compiled & sim-verified), `5` Play-compliant `16 KB` `PT_LOAD` ARM64 JNI `.so`s (incl. `libharmony_av_video_engine.so`) + `5` CLIs + `5/5` GNU Build-ID debug symbols (`17/17` verified assets), `CBMC 6.6.0` `10/10` + `ASan`/`UBSan` + fuzz gate, keyless OIDC provenance ([`.github/workflows/release-attest.yml`](.github/workflows/release-attest.yml)), end-to-end build guide ([`REPRODUCE.md`](REPRODUCE.md)), and `hw_quant/` packers. **`android/` is excluded from this repo.** |
| **2. Standalone Android 16 App** | [**`midhatn/harmony-android`**](https://github.com/midhatn/harmony-android) ([`v5.0.0`](https://github.com/midhatn/harmony-android/releases/tag/v5.0.0)) | `Apache-2.0` | **"Harmony: Offline Private AI"** — Jetpack Compose Android 12–16 client (`com.harmony.qwen4` `versionCode = 24` & GitHub Sideload `com.harmony.qwen4.direct`, zero GMS/MLKit) decoupled from the engine via SHA-256-pinned `ENGINE_VERSION.json` (`12` staged engine assets from `36deff0`), ultra-clean 3-Option Catalog (`19.73 GiB` Core AI `2.02 bpw`, `344.27 MiB` Voice + AV-Video + Quran Hifz, `4.31 GiB` universal `FLUX.2` for `>= 8 GB` RAM), `PLAY_PERMS = 12`, `FORBIDDEN_PERMS_COUNT = 0`, and `16 KB` `zipalign -c -P 16 4` PASS. |
| **3. Universal MCP Companion** | [**`midhatn/harmony_mcp`**](https://github.com/midhatn/harmony_mcp) ([`v1.2.2`](https://github.com/midhatn/harmony_mcp/releases/tag/v1.2.2)) | `MIT` | Pure-Go (`CGO_ENABLED=0`) Windows/macOS/Linux desktop & server companion (`5/5` OS/arch builds, byte-for-byte SLSA attested, `0` races): MCP `2026-07-28` `harmony://*` resources, prompts & tasks, user-level autostart daemon, SSE `Last-Event-ID` replay, pure-Go RFC 9649 VP8L WebP, Linux/macOS/Windows GUI drivers, `--tls` ECDSA P-256 TOFU QR pairing, `Cf`/`Cc` sanitizer, and embedded `stdio` MCP Hub ([`docs/UNIVERSAL_MCP_ARCHITECTURE.md`](docs/UNIVERSAL_MCP_ARCHITECTURE.md)). |
| **4. Companion Model Hub** | [**`MidhatN/Harmony-v5`**](https://huggingface.co/MidhatN/Harmony-v5) (**PUBLIC LIVE `v5.0.0` Hub**) | `Apache-2.0` / `MIT` / `BSD-2-Clause` / `BSD-3-Clause` / `CC BY 3.0` | Official Hugging Face Hub (`manifest.json`, `harmony_v5_core_pack.json`, `manifests/SHA256SUMS.json`): universal `9.02 GiB` `2.02 bpw` FITQ 2.0.7 + Dual-Regime Heal Core (`Qwen4-35B-A3B-Harmony-V50-2.02bpw.q4rm`) + Arabic `DFlash-2` + `W2` LM-head + `FR-Spec` `.q4vp` + `Waraqa Turath H=96` + `Tanzil HQUR`, `Cohere 2.0 Nano` + `Smart Turn v3.2` + `14.42 MiB` AV-Video Pack, and universal `4.31 GiB` `ET_N/2` `FLUX.2-klein-4B` + `FLUX.2-small-decoder` + `TAEF2` + `QuickSRNetLarge 4×`. *(Immutable [`MidhatN/Harmony-v4`](https://huggingface.co/MidhatN/Harmony-v4) and legacy [`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81) remain untouched read-only.)* |

```mermaid
flowchart LR
    subgraph ENG["midhatn/harmony-hexagon-v81 (v5.0.0 · 36deff0)"]
        direction TB
        P1["1. LLM Engine (dsp/ + src/)<br/>Hexagon v85/v81/v79 HVX/HMX + 40-bit uDMA<br/>Qwen4-35B FITQ 2.0.7 + Arabic DFlash-2 + Q4AE"]
        P2["2. Voice Engine (src_audio/)<br/>ARM64 I8MM/SDOT · 0% NPU<br/>Cohere 2.0 Nano + Smart Turn v3.2 + TinyASR"]
        P3["3. AV-Video Engine (src_audio/q4_av_*)<br/>Pure-C11 ARM64 · 227 KB JNI<br/>FaceDetector-small + CED-Tiny + CAM++ + LR-ASD"]
        P4["4. Image Studio (dsp_img/ + src_img/)<br/>Hexagon v85/v81/v79 + Adreno OpenCL<br/>FLUX.2-klein-4B + small-decoder + TAEF2 + QuickSRNet"]
        P5["5. Arabic OCR (src_ocr/ + dsp_img/)<br/>ARM64 I8MM + HMX · Searchable PDF 1.4<br/>Waraqa Turath H=96 + Tanzil HQUR Verifier"]
    end

    HUB["MidhatN/Harmony-v5 (HF Hub)<br/>19.73 GiB Core · 344.27 MiB Voice/AV · 4.31 GiB Image<br/>SHA-256 Verified · Permissive Licenses Only"]
    APP["midhatn/harmony-android (v5.0.0)<br/>5 ARM64 JNI .so + 6 DSP Skeletons<br/>Play .aab (v24) + Sideload .apk"]
    MCP["midhatn/harmony_mcp (v1.2.2)<br/>Zero-CGo Go Companion · TLS TOFU"]

    HUB -->|"O_DIRECT / mmap · SHA-256"| ENG
    ENG -->|"17/17 SLSA-Attested Binaries<br/>16 KB PT_LOAD · 0/0/0/0/0 Hazards"| APP
    APP <-->|"Loopback API + LAN/Tailscale MCP"| MCP
```

```bash
# Verify SHA-256, license, release-asset & live URL parity across all 4 public repositories
python3 -B tests/verify_cross_repo_truth.py --live --check-urls
```

> **Contributors & AI Agents (All Providers):** Read [**`AGENTS.md`**](AGENTS.md) first (single source of truth; mirrored by thin pointers in `CLAUDE.md`, `GEMINI.md`, and `.github/copilot-instructions.md`), review [**`TRUST.md`**](TRUST.md) for verification boundaries, check [**`HANDOFF.md`**](HANDOFF.md) & [**`ROADMAP.md`**](ROADMAP.md) for active milestones, and follow [**`CONTRIBUTING.md`**](CONTRIBUTING.md) before opening an Issue or PR.
>
> **Flagship Errata Report:** Read [**`BUGS_AND_SILICON_ERRATA.md`**](BUGS_AND_SILICON_ERRATA.md) and [**`docs/NO_GO_GRAVEYARD.md`**](docs/NO_GO_GRAVEYARD.md) for the complete, reproducible engineering catalog of **every Hexagon `v81`/`v79` ISA/silicon erratum, Android 16 FastRPC/kernel trap, real-weight parity bug, `O(n²)` scaling defect, and negative result** discovered and fixed on real silicon.

---

## Supported Devices — Tier 1 Zero-Day (`129` Verified Models Worldwide, Universal `>= 8 GB` RAM)

> **Universal Memory Policy (`v5.0`):** With the `9.02 GiB` universal `2.02 bpw` FITQ 2.0.7 Core and `4.31 GiB` `ET_N/2` `FLUX.2-klein-4B` Image Pack, **Harmony `v5.0` runs on `>= 8 GB` RAM Snapdragon flagships** (`8 GB` automatic UFS streaming with `PD-LRU` + `HARMONY_IMG_DIT_CACHE_MB=-1`, `12 GB` Compact streaming, and **`16 GB / 24 GB` Recommended** for `100%`-RAM trunk residency). Below is the verified Tier-1 Snapdragon hardware roster across **129 verified hardware models (`155+` regional/edition SKUs, `23` OEMs, `22` built-in active-fan devices)**: **`116` models** with **`16 GB / 24 GB` Recommended** trims and **`13` models** capped at **`12 GB`** (devices with `<= 6 GB` RAM remain excluded from multi-GB NPU downloads; non-Qualcomm ARM64 devices fall back to CPU / BYOM). Full searchable tables & primary sources: [**`docs/TIER1_ALL_DEVICES.md`**](docs/TIER1_ALL_DEVICES.md) · Silicon & Play Console targeting matrix: [**`docs/SUPPORTED_DEVICES_MATRIX.md`**](docs/SUPPORTED_DEVICES_MATRIX.md).

### Tier 1 Zero-Day SoC & Form-Factor Summary (`0` DSP / Host Edits Required)

| Tier & Snapdragon SoC (Hexagon ISA · Adreno GPU) | Status | Smartphones | Gaming Phones | Foldables & Flips | Tablets | Handhelds | Dev Kits / SOMs | **Total** | `16/24 GB` / `12 GB` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Tier 1A · `SM8850` Family** *(8 Elite Gen 5 · `v81` `8` HVX `40b` VA · Adreno `840`)* | **Live Verified** | 26 | 10 | 6 | 8 | 0 | 1 | **51** | `47` / `4` |
| **Tier 1B · `SM8845`** *(8 Gen 5 · `v81` `8` HVX `40b` VA · Adreno `829` HPM-safe)* | **Zero-Day Beta** | 9 | 1 | 1 | 4 | 0 | 0 | **15** | `11` / `4` |
| **Tier 1C · `SM8750` Family / `Q-8750`** *(8 Elite · `v79` `6` HVX `32b` VA · Adreno `830`)* | **Zero-Day Beta (`v79` ELF/Sim)** | 30 | 11 | 10 | 7 | 3 | 2 | **63** | `58` / `5` |
| **Tier 1D · `SM8950` / `SM8975`** *(Gen 6 · `v85` `12 MiB` VTCM · Forward-Compat)* | **Forward-Compat Beta (`v85` ELF/Sim)** | — | — | — | — | — | — | *(pending launch)* | `>= 12 GB` |
| **ALL TIER 1 SHIPPED TOTAL** | **Zero-Day Ready** | **65** | **22** | **17** | **19** | **3** | **3** | **129** | **`116` / `13`** |

### Complete Verified 129-Device Roster (Expand by SoC Family — All 6 Form Factors)

<details>
<summary><strong>Tier 1A — Snapdragon 8 Elite Gen 5 (<code>SM8850</code> · Hexagon v81 · Adreno 840 · Live Verified): All 51 Verified Devices (47 × 16/24 GB Rec, 4 × 12 GB Only)</strong></summary>

#### Smartphones (26)
- **`16 GB / 24 GB` Recommended (24):** **Galaxy S26 Ultra** (`SM8850-1-AD`, `12 GB`, **`16 GB`** *(512 GB / 1 TB)*); **Xiaomi 17** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Pro Max** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Max** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Xiaomi 17 Ultra Leica Edition** *(CN)* / **Leica Leitzphone powered by Xiaomi** *(Global)* (`SM8850-AC`, **`16 GB`**); **Redmi K90 Pro Max** *(CN, incl. Lamborghini Ed.)* / **POCO F8 Ultra** *(Global)* (`SM8850-AC`, `12 GB`, **`16 GB`**); **Redmi K100 Pro Max** *(CN)* / **POCO F9 Ultra** *(Global)* (`SM8850-AC`, **`16 GB`**); **Redmi K100 Pro** *(CN)* / **POCO F9 Pro** *(Global)* (`SM8850-1-AB`, `12 GB`, **`16 GB`**); **OnePlus 15** (`SM8850-AC`, `12 GB`, **`16 GB`**); **OnePlus 15T** (`SM8850-AC`, `12 GB`, **`16 GB`**); **OPPO Find X9 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(Ultra ONLY — base/Pro Dimensity excluded)*; **vivo X300 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(Ultra ONLY — base/Pro Dimensity excluded)*; **Realme GT 8 Pro** *(incl. Aston Martin F1 Limited Edition)* (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic8** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic8 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic8 RSR (Porsche Design)** (`SM8850-AC`, **`16 GB`**, **`24 GB`**); **Honor Magic9** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Magic9 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Honor Robot Phone** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Nubia Z80 Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Nubia NaviX Ultra** (`SM8850-AC`, `12 GB`, **`16 GB`**); **Sony Xperia 1 VIII** (`SM8850-AC`, `12 GB`, **`16 GB`** *(select trims)*).
- **`12 GB`-Only Supported (2):** **Galaxy S26+** *(US / Canada / China / Japan ONLY)* (`SM8850-1-AD`, `12 GB`) *(US/CA/CN/JP ONLY; EU/KR/IN/RoW Exynos 2600 excluded)*; **Galaxy S26** *(US / Canada / China / Japan ONLY)* (`SM8850-1-AD`, `12 GB`) *(US/CA/CN/JP ONLY; EU/KR/IN/RoW Exynos 2600 excluded)*.

#### Gaming Phones (10)
- **`16 GB / 24 GB` Recommended (10):** **RedMagic 11 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**, **`24 GB`**) *(Live Verified Ref; active fan)*; **RedMagic 11 Pro+** *(incl. Golden Saga Limited Edition 24 GB)* (`SM8850-AC`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 11S Pro** (`SM8850-1-AD`, `12 GB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 11S Pro+** (`SM8850-1-AD`, **`16 GB`**, **`24 GB`**) *(active fan)*; **iQOO 15** (`SM8850-AC`, `12 GB`, **`16 GB`**); **iQOO 15 Ultra** (`SM8850-AC`, **`16 GB`**, **`24 GB`**) *(active fan)*; **iQOO Neo 12** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(active fan)*; **Honor Win** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(active fan)*; **OnePlus Ace 7 Pro** (`SM8850-AC`, `12 GB`, **`16 GB`**) *(active fan)*; **OnePlus Ace 7** (`SM8850-1-AB`, `12 GB`, **`16 GB`**) *(active fan)*.

#### Foldables & Flips (6)
- **`16 GB / 24 GB` Recommended (5):** **Galaxy Z Fold 8** (Book, `SM8850-1-AD`, `12 GB`, **`16 GB`** *(1 TB)*); **Galaxy Z Fold 8 Ultra** (Book, `SM8850-1-AD`, **`16 GB`**); **Samsung W27** *(China Telecom Luxury Ed.)* (Book, `SM8850-1-AD`, **`16 GB`**); **Honor Magic V6** (Book, `SM8850-AC`, `12 GB`, **`16 GB`**); **OPPO Find N6** (Book, `SM8850-5-AC` *(7C)* / `-AC`, `12 GB`, **`16 GB`**).
- **`12 GB`-Only Supported (1):** **Galaxy Z Flip 8** *(US / Canada / China ONLY)* (Flip, `SM8850-1-AD`, `12 GB`) *(US/CA/CN ONLY; RoW Exynos 2600 excluded)*.

#### Tablets & Gaming Tablets (8)
- **`16 GB / 24 GB` Recommended (7):** **Legion Y700 Gen 5 / Y700 AI** *(CN)* / **Legion Tab Gen 5** *(Global)* (`8.8"` 165 Hz, `SM8850-1-AD` / `-AC`, `12 GB`, **`16 GB`**, **`24 GB`**); **RedMagic Astra 2** *(Global)* / **Gaming Tablet 5 Pro** *(CN)* (`9.06"` 185 Hz OLED, `SM8850-AC`, `12 GB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **Honor MagicPad 3 Pro (13.3")** (`13.3"`, `SM8850-AC`, `12 GB`, **`16 GB`**); **iQOO Pad Pro 8.8** (`8.8"` 165 Hz OLED, `SM8850-AC`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*) *(active fan)*; **vivo Pad 6 Pro** / **iQOO Pad 6 Pro** (`13.2"` 4K 144 Hz, `SM8850-AC`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*); **OnePlus Pad 4** *(Global)* / **OnePlus Pad 3 Pro** *(CN)* (`13.2"` 3.4K 144 Hz, `SM8850-AC`, `12 GB`, **`16 GB`** *(CN Pro; exclude 8 GB!)*) *(>=12 GB trims only)*; **OPPO Pad 5 Pro** *(CN)* (`13.2"` 3.4K 144 Hz, `SM8850-AC`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*).
- **`12 GB`-Only Supported (1):** **Honor WIN Pad** *(Honor WIN Tablet)* (`8.4"` 240 Hz OLED, `SM8850-AC`, `12 GB` *(exclude 8 GB!)*) *(active fan)*.

#### Other / Rugged / XR / Dev Kits (1)
- **`16 GB / 24 GB` Recommended (1):** **Qualcomm SM8850 QRD / MTP / HDK** (Reference Phone / Dev Kit, `SM8850-AC`, `12 GB`, **`16 GB`**, **`24 GB`**).

</details>

<details>
<summary><strong>Tier 1B — Snapdragon 8 Gen 5 (<code>SM8845</code> · Hexagon v81 · Adreno 829 · Zero-Day Beta): All 15 Verified Devices (11 × 16 GB Rec, 4 × 12 GB Only)</strong></summary>

#### Smartphones (9)
- **`16 GB / 24 GB` Recommended (6):** **OnePlus Ace 6T** *(CN)* / **OnePlus 15R** *(Global / India)* (`SM8845`, `12 GB`, **`16 GB`**); **iQOO Z11 Turbo** *(CN)* / **iQOO 15R** *(India / Global)* (`SM8845`, `12 GB`, **`16 GB`**); **Realme Neo 8** (`SM8845`, `12 GB`, **`16 GB`**); **Motorola Signature** (`SM8845`, `12 GB`, **`16 GB`**); **vivo S50 Pro mini** *(CN)* / **vivo X300 FE** *(Global)* (`SM8845`, `12 GB`, **`16 GB`** *(CN only; exclude 8 GB!)*) *(>=12 GB trims only)*; **Honor 700 Pro** (`SM8845`, `12 GB`, **`16 GB`**).
- **`12 GB`-Only Supported (3):** **iQOO Z12 Turbo** (`SM8845`, `12 GB` *(exclude 8 GB!)*); **Motorola Edge Max** *(Edge 70 Max)* (`SM8845`, `12 GB` *(exclude 8 GB!)*); **vivo X300 E** (`SM8845`, `12 GB`).

#### Gaming Phones (1)
- **`16 GB / 24 GB` Recommended (1):** **Lenovo Legion Y70 (2026)** (`SM8845`, `12 GB`, **`16 GB`**).

#### Foldables & Flips (1)
- **`16 GB / 24 GB` Recommended (1):** **Motorola Razr Fold** *(2026)* (Book, `SM8845`, **`16 GB`**).

#### Tablets (4)
- **`16 GB / 24 GB` Recommended (3):** **Honor MagicPad 4** (`12.3"` 165 Hz OLED, `SM8845`, `12 GB`, **`16 GB`**); **Honor MagicPad 3 (12.3" OLED)** (`12.3"` OLED, `SM8845`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*); **Xiaomi Pad 9 Pro** (`3.2K` 144 Hz, `SM8845`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*).
- **`12 GB`-Only Supported (1):** **OPPO Pad Mini** (`8.8"` 2.5K 144 Hz AMOLED, `SM8845`, `12 GB` *(exclude 8 GB!)*).

</details>

<details>
<summary><strong>Tier 1C — Snapdragon 8 Elite / Dragonwing Q-8750 (<code>SM8750</code> · Hexagon v79 · Adreno 830 · Zero-Day Beta): All 63 Verified Devices (58 × 16/24 GB Rec, 5 × 12 GB Only)</strong></summary>

#### Smartphones (30)
- **`16 GB / 24 GB` Recommended (26):** **Galaxy S25 Ultra** (`SM8750-AC`, `12 GB`, **`16 GB`** *(select 1 TB)*) *(proven v79)*; **Xiaomi 15** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Xiaomi 15 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Xiaomi 15 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**) *(proven v79)*; **Redmi K80 Pro** *(CN, incl. Lamborghini Ed.)* / **POCO F7 Ultra** *(Global)* (`SM8750-AB`, `12 GB`, **`16 GB`**); **Redmi K90** *(CN)* / **POCO F8 Pro** *(Global)* (`SM8750-AB`, `12 GB`, **`16 GB`**); **Redmi K90 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Redmi K100** *(Base)* (`SM8750-AB`, `12 GB`, **`16 GB`**); **OnePlus 13** (`SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`** *(CN)*); **OnePlus 13T** *(CN)* / **OnePlus 13s** *(India / Global)* (`SM8750-AB`, `12 GB`, **`16 GB`** *(13T CN only)*); **OnePlus Ace 5 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**); **OnePlus Ace 6** (`SM8750-AB`, `12 GB`, **`16 GB`**); **OPPO Find X8 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**) *(Ultra ONLY — base/Pro Dimensity excluded)*; **vivo X200 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**) *(Ultra ONLY — base/Pro Dimensity excluded)*; **Realme GT 7 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Realme GT 7 Pro Racing Edition** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Realme GT 8** *(CN Standard)* (`SM8750-AB`, `12 GB`, **`16 GB`**); **Honor Magic7** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Honor Magic7 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**) *(proven v79)*; **Honor Magic7 RSR (Porsche Design)** (`SM8750-AB`, **`16 GB`**, **`24 GB`**); **Honor 500 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Honor 600 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Nubia Z70 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`**); **Nubia Z70S Ultra** *(incl. Photographer Edition)* (`SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`**); **ASUS Zenfone 12 Ultra** (`SM8750-AB`, `12 GB`, **`16 GB`**); **VERTU Agent Q** (`SM8750-AB`, **`16 GB`**).
- **`12 GB`-Only Supported (4):** **Galaxy S25+** (`SM8750-AC`, `12 GB`); **Galaxy S25** (`SM8750-AC`, `12 GB`); **Galaxy S25 Edge** (`SM8750-AC`, `12 GB`); **Sony Xperia 1 VII** (`SM8750-AB`, `12 GB`).

#### Gaming Phones (11)
- **`16 GB / 24 GB` Recommended (11):** **RedMagic 10 Pro** (`SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 10 Pro+** *(incl. RedMagic X Golden Saga 24 GB)* (`SM8750-AB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 10S Pro** (`SM8750-AC`, `12 GB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 10S Pro+** (`SM8750-AC`, **`16 GB`**, **`24 GB`**) *(active fan)*; **RedMagic 11 Air** *(2026)* (`SM8750-AB`, `12 GB`, **`16 GB`**) *(active fan)*; **ASUS ROG Phone 9** (`SM8750-AB`, `12 GB`, **`16 GB`**); **ASUS ROG Phone 9 Pro** *(incl. Pro Edition 24 GB)* (`SM8750-AB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **iQOO 13** (`SM8750-AB`, `12 GB`, **`16 GB`**); **iQOO Neo 11** (`SM8750-AB`, `12 GB`, **`16 GB`**); **Honor GT Pro** (`SM8750-AC`, `12 GB`, **`16 GB`**); **Honor Win RT** (`SM8750-AB`, `12 GB`, **`16 GB`**) *(active fan)*.

#### Foldables & Flips (10)
- **`16 GB / 24 GB` Recommended (9):** **Galaxy Z Fold 7** (Book, `SM8750-AC`, `12 GB`, **`16 GB`** *(1 TB)*); **Samsung W26** *(China Telecom Luxury Ed.)* (Book, `SM8750-AC`, **`16 GB`**); **Galaxy Z TriFold** *(Late 2025)* (Tri-Fold, `SM8750-AC`, **`16 GB`**); **OPPO Find N5** (Book, `SM8750-3-AB` *(7C)*, **`16 GB`**); **Honor Magic V5** (Book, `SM8750-AB`, `12 GB`, **`16 GB`**); **Xiaomi MIX Flip 2** (Flip, `SM8750-AB`, `12 GB`, **`16 GB`**); **Motorola Razr 60 Ultra** *(Global)* / **Razr Ultra 2025** *(US)* (Flip, `SM8750-AB`, **`16 GB`**) *(proven v79)*; **Motorola Razr 70 Ultra** *(Apr 2026)* (Flip, `SM8750-AB`, **`16 GB`**); **VERTU Quantum Flip** (Flip, `SM8750-AB`, **`16 GB`**).
- **`12 GB`-Only Supported (1):** **Nubia Fold** *(Dec 2025)* (Book, `SM8750-AB`, `12 GB`).

#### Tablets & Gaming Tablets (7)
- **`16 GB / 24 GB` Recommended (7):** **RedMagic Astra** *(Global)* / **Gaming Tablet 3 Pro** *(CN)* (`9.06"` OLED, `SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`**) *(active fan)*; **Lenovo Legion Y700 (Gen 4 / 2025)** (`8.8"` 165 Hz, `SM8750-AB`, `12 GB`, **`16 GB`**); **Lenovo Legion Y900 13" (2026)** (`13.0"` 4K 144 Hz, `SM8750-AB`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*); **Lenovo Yoga Tab Plus Gen 2 (Late 2026)** (`13.0"` 4K 144 Hz, `SM8750-AB`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*); **OnePlus Pad 3** *(Global)* / **OnePlus Pad 2 Pro** *(CN)* (`13.2"` 3.4K 144 Hz, `SM8750-AB`, `12 GB`, **`16 GB`** *(exclude 8 GB CN!)*); **OPPO Pad 4 Pro** *(CN)* (`13.2"` 3.4K 144 Hz, `SM8750-AB`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*); **Xiaomi Pad 8 Pro** (`11.2"` 3.2K 144 Hz, `SM8750-AB`, `12 GB`, **`16 GB`** *(exclude 8 GB!)*).

#### Android Gaming Handhelds (3)
- **`16 GB / 24 GB` Recommended (3):** **AYN Odin 3** *(Pro / Max / Ultra trims ONLY)* (`6.0"` 120 Hz AMOLED, `Dragonwing Q8` *(modem-less `SM8750`)*, `12 GB` *(Pro)*, **`16 GB`** *(Max)*, **`24 GB`** *(Ultra)*) *(>=12 GB trims only; active fan)*; **AYN Odin 3 Portal** (`7.0"` 120 Hz AMOLED, `Dragonwing Q8` *(modem-less `SM8750`)*, `12 GB`, **`16 GB`** *(exclude any 8 GB!)*) *(active fan)*; **KONKR Pocket FIT Elite** *(12 / 16 / 24 GB trims ONLY)* (`6.0"` 144 Hz LCD, `SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`** *(B.Duck Ed.)*) *(>=12 GB trims only; active fan)*.

#### Other / Rugged / XR / Dev Kits & Embedded SOMs (2)
- **`16 GB / 24 GB` Recommended (2):** **Qualcomm SM8750 QRD / MTP / HDK** (Reference Phone / Dev Kit, `SM8750-AB`, `12 GB`, **`16 GB`**, **`24 GB`**); **TurboX C8750 SOM / Dragonwing Q-8750 (`CQ8750S`) Dev Kit** (Embedded SOM / Edge Kit, `Dragonwing Q-8750` *(`SM8750` edge)*, **`16 GB`** *(arch supports up to 24 GB)*) *(UFS 3.1 SOM)*.

</details>

### Planned / Future Roadmap (Tier 2 — NOT Zero-Day) & Critical Exclusion Traps

- **Tier 2 — Planned / Future Roadmap (`>= 12 GB` Trims Only, NOT Zero-Day):** `Hexagon v75` (`SM8650` Snapdragon 8 Gen 3, `SM8735` Snapdragon 8s Gen 4) and `Hexagon v73` (`SM8550` Snapdragon 8 Gen 2, `SM8635` 8s Gen 3, `SM7675` 7+ Gen 3) require planned `-mv75` / `-mv73` DSP skeleton ports (see [**`docs/SUPPORTED_DEVICES_MATRIX.md`**](docs/SUPPORTED_DEVICES_MATRIX.md) §2.2 & §3.4).
- **Regional Exynos Splits (Excluded!):** Samsung **Galaxy S26 / S26+** in EU/KR/IN/RoW and **Galaxy Z Flip 8** in RoW/EU/KR/IN ship **Exynos 2600**, and **ALL Galaxy Z Flip 7** units ship **Exynos 2500** (NO Hexagon NPU -> Excluded!). By contrast, Galaxy S26 Ultra, S25 series, Z Fold 7/8, and Z TriFold are 100% Snapdragon worldwide.
- **Dimensity, Custom-Silicon & XR Lookalikes (Excluded!):** Base/Pro **OPPO Find X9/X8** & **vivo X300/X200** (ONLY `Ultra` uses Snapdragon!), **Galaxy Tab S10/S11** (Dimensity), **Xiaomi 15S Pro / MIX Fold 5** (`Xring`), **Nubia Flip** series, **Samsung Galaxy XR** (`XR2+ Gen 2`), and cancelled **ASUS ROG Phone 10 / Zenfone 13**.
- **Gaming Handheld & Tier 2 Lookalike Traps (Excluded!):** Only true **`SM8750` / `Dragonwing Q8`** handhelds (`AYN Odin 3` Pro/Max/Ultra, `AYN Odin 3 Portal`, `KONKR Pocket FIT Elite` `>= 12 GB`) qualify! **EXCLUDED:** `Snapdragon G3 Gen 3` / `G3x Gen 2` handhelds (`AYANEO Pocket S2/S/EVO/DS`, base `KONKR Pocket FIT`, `OneXSugar Sugar 1`, cancelled `Pocket S3`), `Retroid Pocket 6` (8 Gen 2), `RedMagic 10 Air` / `ROG Phone 9 FE` / `vivo X Fold 5` (`SM8650`), `Meizu 22` / `Sharp AQUOS R11` / `Nothing Phone (3)` (`SM8735`). Note: upcoming `SM8950`/`SM8975` Gen 6 flagships (`>= 12 GB`) are tracked as **Forward-Compatible `v85` Beta** (`libq4_dsp_skel_v85.so` compiled, `check_asm` & `hexagon-sim` verified; live silicon pending launch — see [**`docs/TIER1_ALL_DEVICES.md`**](docs/TIER1_ALL_DEVICES.md)).
- **`8 GB` Trim Guidance & OEM Caveats:** **17 Tier 1 models** also sell an **`8 GB` base trim** (e.g. `Honor WIN Pad`, `iQOO Pad Pro 8.8`, `Xiaomi Pad 8 Pro/9 Pro`, `OPPO Pad Mini`, `AYN Odin 3 Base`, `KONKR Pocket FIT Elite 8 GB`) — supported in `v5.0` via automatic UFS streaming (`--ram-budget-mb 2800`, `PD-LRU`, `HARMONY_IMG_DIT_CACHE_MB=-1`) while `16/24 GB` trims remain recommended for `100%`-RAM residency. On `8 GB` and `12 GB` phones, disable OEM **Virtual RAM Expansion** (ColorOS/OxygenOS/HyperOS); on Samsung/HyperOS/handheld ROMs, Harmony's live `nativeProbeNpuFastRpc` probe detects any Knox DEFEX / SELinux restriction cleanly.

---

## Live Status & Verified Benchmarks — Harmony Engine `v5.0.0` (Measured on `SM8850` Silicon)

Every number in this repository is strictly measured on real Snapdragon silicon, offline cycle-accurate ISA simulation (explicitly labeled), or real model weights — **zero synthetic benchmarks, zero fabricated estimates** (full verification boundary in [`TRUST.md`](TRUST.md); detailed tables in [`docs/SCORECARD.md`](docs/SCORECARD.md) & [`tests/BENCHMARK_REPORT.md`](tests/BENCHMARK_REPORT.md)).

### Harmony Engine `v5.0.0` (`36deff0`) — Core LLM Live `SM8850` Silicon (`V50-2.02bpw` + Arabic `DFlash-2`)

![Harmony v5.0.0 Snapdragon SM8850 Live-Silicon Speedups](https://huggingface.co/MidhatN/Harmony-v5/resolve/main/assets/charts/v50_02_sm8850_silicon_speedups.png)

![Harmony v5.0.0 Bilingual & Arabic Intelligence Benchmarks](https://huggingface.co/MidhatN/Harmony-v5/resolve/main/assets/charts/v50_01_intelligence_arabic_bilingual.png)

| Benchmark / Suite | Configuration (`SM8850` Hexagon `v81`, `0%` Idle, `2,112 MHz` Stock) | Verified `v5.0.0` Result | Parity / Notes |
| :--- | :--- | :--- | :--- |
| **Lossless Prefill (`16 GB`)** | `--spec off`, `b=0`, `Qwen4-35B-A3B-Harmony-V50-2.02bpw.q4rm` | **`560.55 tok/s`** (`P=2000`) · **`542.21 tok/s`** (`P=4096`) | `0` scalar fallbacks, `dsp_teardown errs=0` |
| **Lossless Prefill (`8 GB`)** | `--spec off`, `k_super=512` (`8 GB` tier config) | **`276.78 tok/s`** (`P=2000`) | Universal `8 GB` UFS streaming |
| **Code Decode (`16 GB`)** | Shipping default (`Q4AC-GSP/Auto PD-LRU` + Arabic `DFlash-2`) | **`38.4 tok/s` wall / `43.8 tok/s` zm** (`AL=6.10`, `80%` acc) | **`39.8 tok/s`** @ `4.4 GHz`; `24/24` `rc=0`, `sfb=0` |
| **Code Decode (`8 GB`)** | Shipping default (`--ram-budget-mb 2800` + Arabic `DFlash-2`) | **`23.0 tok/s` wall / `40.5 tok/s` zm** (`AL=5.33`) | **`26.6 tok/s`** @ `4.4 GHz` |
| **English Decode (`16 GB` / `8 GB`)** | Shipping default (`Q4AC-GSP/Auto PD-LRU` + Arabic `DFlash-2`) | **`23.1 / 27.4 tok/s`** (`16G`, `AL=3.88`) · **`16.2 / 27.1 tok/s`** (`8G`, `AL=3.66`) | `0` downshifts |
| **Arabic Decode (`16 GB`)** | Shipping default (`AR ACE` hard-off + Arabic `DFlash-2`) | **`15.3 tok/s` wall / `17.6 tok/s` zm** (`AL=1.16`) | `23,707 -> 0` dead codebook groups revived (`216 -> 0` AR rows) |
| **Sacred Quran (`16 GB` `--strict`)** | `--strict b=0` + Arabic `DFlash-2` (warm `--serve`: `23.7–28.9 tok/s`) | **`15.4 tok/s` wall / `18.6 tok/s` zm** (`AL=1.60`) | **`135/135` chars `100%` bit-exact** `16G == 8G == --spec off` |
| **Equal-VRAM Engine A/B vs `v4.2.2`** | Same `v4.2.2` weights, `--ram-budget-mb 7500` (`7485 MiB`) & `2800` (`2796 MiB`) | `16G_CODE`: **`+25.1%` read (`115.8`) / `+8.5%` write (`29.4 t/s`)**, `VmRSS 140 -> 113 MB` · `16G_AR`: **`+29.6%` read (`110.9`)** · `8G_CODE`: **`17.4 t/s (+4.2%)`** | `8G_AR` two-pass cache **`82.4% (+9.0 pp vs v4 73.4%)`**; `HARMONY_V5_PREFETCH_MODE=off` kill-switch verified |
| **LM-Eval Intelligence (`Q4` Engram ON)** | Apples-to-apples vs `v4.2.2` (`V50-2.02bpw.q4rm`, SHA-256 `532415b5..`) | **Canonical 5-AR `67.88%` (`+1.20 pp`, `96.83%` BF16)** · Native `arabicmmlu` **`70.41%` (`+1.75 pp`)** · All-9 Macro **`66.55%` (`+0.41 pp`)** · `wikitext` PPL **`11.827` (`-0.159`)** | `include_base_44_arabic` **`66.67% (+3.99 pp)`** · `MizanBench-v2` **`59.44%`** · Silicon `quran5` **`5/5` (`100.0%`, `KL=0.023320`)** · `bleed10` **`8/10`** raw (`10/10` real AR clean, `0` loops) |
| **10-Min Continuous Thermal Soak** | `36deff0` persistent `--serve`, `603 s` back-to-back Code + AR turns | **`31/31` HTTP 200**, **`9,377` tokens**, **`CODE 99.5%` retention** (`15.85 -> 15.76 tok/s`), **`AR 92.2%`** (`12.73 -> 11.74 tok/s`), **`THERMAL_STATUS=0 (NONE)` `117/117` (`100%`)** | `19,096` FastRPC cmds @ `2,112 MHz`, **`0` CDSP SSR / `0` errs / `0` fallbacks**; unplugged `615 s` power baseline: **`7.57 W` mean** (`2.27 total tok/J`, skin `26.91 -> 35.48°C`) |
| **`NDGuard` `10×` Repeatability** | Cold `16G --spec off --strict` Sacred Quran (`10` runs) | **`9/10` bit-identical SHA-256** (`10/10` valid Uthmani, `0` word/letter/harakat flips) | Single `١`/`۝١` tie-break traced to async UFS miss-stream completion order; `0` HMX corruption |

### Harmony Engine `v5.0.0` (`36deff0`) — All 5 Native Pillars Multimodal Live `SM8850` Silicon

| Pillar | Binary & Model Pack (`MidhatN/Harmony-v5`) | Verified `v5.0.0` `SM8850` Silicon Result |
| :--- | :--- | :--- |
| **Pillar 1 — Core LLM & Vision** | `libharmony_engine.so` (`4.15 MB`) + `libq4_dsp_skel{,_v79,_v85}.so` (`3.08–3.11 MB`) + `V50-2.02bpw` + Arabic `DFlash-2` + `27L` Vision | **`560.55 tok/s`** `P=2000`, **`38.4 / 43.8 tok/s`** Code (`16G`), **`23.0 / 40.5 tok/s`** Code (`8G`), **`100%` bit-exact Quran**, **`67.88%`** 5-AR LM-Eval, `603 s` `0`-throttle thermal soak |
| **Pillar 2 — Full-Duplex Bilingual Voice** | `libharmony_audio_engine.so` (`482 KB`, `16 KB PT_LOAD`, `0%` NPU) + `Cohere 2.0 Nano` (`280.6 MiB`) + `Smart Turn v3.2` (`7.9 MiB`) + optional BYOM `TinyASR` | **`Cohere 2.0 Nano` (6T):** AR `10.02s ->` **`283.90 ms` (`35.3×` RT)**, EN `8.80s ->` **`190.87 ms` (`46.1×` RT)**, AR+EN Code-Switch `2.79s ->` **`82.02 ms` (`34.0×` RT)** — 100% verbatim (+ Aho-Corasick hotwords, `500 ms` partials, `10 ms` CTC timestamps) · **`Smart Turn v3.2` (4T):** **`66.5–82.6 ms`** (`eot_prob=0.9088`) · **`TinyASR` BYOM (6T):** **`225.99 ms` (`44.3×` RT)** |
| **Pillar 3 — Pure-C11 AV-Video** | `libharmony_av_video_engine.so` (`227 KB`, `5` JNI exports) + `q4-av-video` + `14.42 MiB` pack (`FaceDetector-small`, `CED-Tiny`, `CAM++`, `LR-ASD`) | **`FaceDetector-small` (`Apache-2.0`, `thr=0.65`):** `n_faces=1`, `score=0.9354` (zero WIDER-FACE) · full 4-model `10 s` audio-visual timeline verified on `SM8850` |
| **Pillar 4 — Bare-Metal Image Studio** | `libharmony_image_engine.so` (`588 KB`) + `libq4_img_skel{,_v79,_v85}.so` (`833–837 KB`) + universal `4.31 GiB` `ET_N/2` `FLUX.2-klein-4B` + `small-decoder` + `TAEF2` + `QuickSRNetLarge 4×` | **`FLUX.2` + `small-decoder`:** `256×256` **`13.55 s`** (`dit 10.27 s`, `vae 300.4 ms`), `512×512` **`26.38 s`** (`dit 22.06 s`, `vae 1,297.9 ms`) · **`TAEF2` (`2.71 MiB`):** **`485.26 ms/step`** (`2.86×` faster/step; 4-step preview **`3.80×`** faster `5,553.6 -> 1,463.2 ms`, `0`-ULP bit-identical) · **`QuickSRNetLarge 4×` (`0.90 MiB`):** `256->1024` **`1,622.3 ms`** JNI / `1,646.48 ms` CLI · full end-to-end **`1024×1024` in `16.06 s`** |
| **Pillar 5 — Waraqa Arabic OCR & PDF** | `libharmony_ocr_engine.so` (`427 KB`, `16 KB PT_LOAD`) + `Waraqa Turath H=96` (`33.4 MiB`, `Apache-2.0`) + `Tanzil HQUR` (`CC BY 3.0`) | **`Waraqa Turath H=96` (6T):** **`130.71–141.52 ms/page`** (**`-25.6%` faster** vs `v4.2.1` `175.68 ms`, `fallbacks=0`, 100% verbatim Arabic w/ tashkeel) + pure-C11 searchable stacked-diacritic Arabic PDF 1.4 export (`81.07 ms` 2L / `324.20 ms` 30L) |

### Certified `v5.0.0` (`36deff0`) Release Artifact Manifest (`17/17` SLSA-Attested Assets)

- **6/6 Hexagon DSP Skeletons (`check_asm.py` `68/68` self-test PASS, `0/0/0/0/0` hazards, `hmx_cb_hvx=0`, `l2f=2`, `DT_NEEDED=[]`):** `libq4_dsp_skel.so` (`v81`, `3,105,632 B`), `libq4_dsp_skel_v79.so` (`v79`, `3,081,120 B`), `libq4_dsp_skel_v85.so` (`v85`, `3,105,856 B`), `libq4_img_skel.so` (`v81`, `837,144 B`), `libq4_img_skel_v79.so` (`v79`, `832,952 B`), `libq4_img_skel_v85.so` (`v85`, `837,144 B`).
- **5/5 Play ARM64 JNI Libraries (`16 KB PT_LOAD 0x4000`, `0` forbidden `DT_NEEDED`, `5/5` GNU Build-ID `.so.dbg` parity) + 5/5 Standalone CLIs + Play Symbols Zip:** `libharmony_engine.so` (`4,145,040 B`) / `q4-npu` (`4,192,600 B`), `libharmony_image_engine.so` (`588,360 B`) / `q4-img` (`603,432 B`), `libharmony_ocr_engine.so` (`426,808 B`) / `q4-ocr` (`422,192 B`), `libharmony_audio_engine.so` (`482,264 B`) / `q4-audio` (`463,328 B`), `libharmony_av_video_engine.so` (`227,328 B`) / `q4-av-video` (`232,640 B`), `harmony-native-debug-symbols-arm64-v8a.zip` (`1,375,901 B`). Full SHA-256 digests and keyless Sigstore provenance attestations live on the [**`v5.0.0` GitHub Release**](https://github.com/midhatn/harmony-hexagon-v81/releases/tag/v5.0.0).

<details>
<summary><strong>Historical <code>v0.6</code>–<code>v3.0.1</code> Engineering Baselines &amp; <code>docs/benchmarks/numbers.json</code> Ledger Receipts (Expand)</strong></summary>

### Historical Harmony Engine `v3.0` — 5-Pillar Silicon & Gate Baseline (`numbers.json` Ledger)

| Pillar | Engine / Subsystems | Verified `SM8850` Silicon & `v3.0` Gate Results |
| :--- | :--- | :--- |
| **Pillar 1 — `Qwen4-35B-A3B` LLM Engine (`v3.0.0` Final)** | Bare-Metal Hexagon `v85`/`v81`/`v79` + Wave `1K/150` + `V6-B AC` + `C2A W2` + `EG-B3..B11` (`libq4_dsp_skel.so` `813523f3...`, `q4-npu` `6e6e413f...`) | **`0` scalar / `0` `tile32` fallbacks** · **Wave `1K/150` `P=2000` (`K_super=2048`, Vulkan `v2-int8`, `--spec off`):** **`673.2 tok/s` NPU zero-miss** (`384.8 tok/s` wall under 60% spill; `2,971 ms` compute, **`+24.9%`** vs `539` / `514.62 tok/s` Solo NPU) · **Wave `1K/150` Decode (HVX QSA + lazy-`EG-B9` `W=128` FP16 tail, `qsa -2.30×..2.95×`):** Code **`36.0 tok/s` zm / `24.3` wall**, Coupled `T=0.7` **`24.9 tok/s` zm / `18.4` wall (`+44.9%`)**, `M=1` solo **`20.7 tok/s` zm / `15.3` wall** (`lm_head=3.75 ms/tok`), Arabic **`12.0` zm / `8.6` wall** · **`V5-A` / `V6-B` `DFlash2 K=8 + W2`:** `33.9 tok/s` wall (`40.1 tok/s` -> `45.9 tok/s` zm on `V5-A`, `34.6 tok/s` wall on `V6-B AC`) · **`EG-B10` Dual-Anchor Prefix:** **`5.00×`** faster sibling TTFT (`31.74 -> 6.35 s`, **`7.56×`** less UFS I/O `60.2 -> 7.97 GB`) · **`EG-B3` `Astra-Tree K=8`** (`+20.4%` Code, `+18.4%` AR) · **`EG-B4` `hc_ffn` Prefetch** (`+10.9%` 12 GB spill) · **`EG-B5` Live `DFly2` `Q4DY` (`0 B` KV):** primary `Shisuiki v2` 64t **`AL = 4.27` (`56%`), `20.9` w / `31.3` zm tok/s (`+49.3%` w / `+51.2%` zm**, `27.1 ms/step`), 128t **`AL = 3.28` (`15.4` w / `20.7` zm)**; secondary experimental `Aktor QSA-5L` (`AL = 1.28`) · **`FIX-09`+`EG-A6` Reflex `0.8B`:** `42.06` dec / `49.90` prefill tok/s (`0%` NPU) |
| **Pillar 2 — Full-Duplex Bilingual Voice (`v3.0.0` Final)** | Bare-Metal ARM64 `I8MM`/`SDOT` (`src_audio/`, `hw_quant/audio/`, `libharmony_audio_engine.so` `498818a6...`, **`11/11` JNI**, `0%` NPU contention, `0 MB` idle RAM) | **LIVE on HF & Live `SM8850` (`6T` `arm64_i8mm_smmla`):** **`Cohere Transcribe 2.0 Nano`** (`280.56 MiB`, `9ecae1ab...`, Apache-2.0): EN `7.86 s -> 700.3 ms` (**`RTF 0.0891`, `11.2×` RT**), AR `10.34 s -> 992.3 ms` (**`RTF 0.0960`, `10.4×` RT**), `3.42 s` turn **`290.7 ms` (`11.8×` RT)** · **`AUD-03` `Cohere Transcribe 2.0 (2B)`** (`1.192 GiB`, `11f683dd...`, Apache-2.0): **`RTF 0.3174` (`3.15×` RT EN)** & **`RTF 0.1827` (`5.47×` RT AR)**, word-perfect EN+AR · **`Audar-TTS-V1-Flash + NeuCodec Q8_0`** (`752.35 MiB`, `45.26 dB` SQNR, `32f37891...`, AudarAI Open v1.0 + Apache-2.0, `6/6` ear-verified): incremental `16`/`25`-tok `NeuCodec` + `48`-sample Hann crossfade, `<= 20 ms` `nativeTtsAbort` barge-in, warm EN **`70.0 Hz` (`RTF 0.853`)**, Gulf/Saudi AR **`61.4 Hz` (`RTF 0.932`)**, MSA AR **`69.4 Hz` (`RTF 0.881`)** |
| **Pillar 3 — Bare-Metal Image Engine (`v3.0.0` Final)** | Hexagon `v81`/`v79` + Adreno OpenCL (`dsp_img/`, `src_img/`, `libharmony_image_engine.so` `fb10f872...`, `5/5` JNI) | **`Ming-Image-0.2-Design`** (`12` steps, `512×512`) = **`42.17 s`** (**`9.29×`**) · **`IMG-01`/`IMG-02` Pro Packs LIVE on HF:** `ming_image_02_layer_dit_fp8.q4img` (`5.752 GiB`, `g_cnt 1..8`), `ming_bailing_vit_q8g64.q4img` (`846.75 MiB`), `ming_bailing_te_w4g64_vision.q4img` (`10.857 GiB`) · **`FLUX.2-klein-4B`** (`4` steps, `512×512`) = **`13.04 s`** (**`30.05×`**) · Zero-OOM `Qwen4` suspend/resume handoff · `87/87` ASan/UBSan PASS *(hardened `v3.0.1`: `694afba9...`, `97/97`)* |
| **Pillar 4 — Waraqa Arabic OCR & Searchable PDF (`v3.0.0` Final)** | Bare-Metal ARM64 `I8MM`/`SDOT` + Hexagon HMX (`src_ocr/`, `dsp_img/`, `libharmony_ocr_engine.so` `bee0f3e7...`, `9/9` JNI) | **`13.50 MB`** `waraqa_v1_q8.q4ocr` (**`0.00%` CER**, **`216 ms`** real Arabic page, **`< 30 MB` RAM**) + **`OCR-02`** **`35.02 MB`** `Waraqa Turath H=96` (`cos=0.99995`, **`0.00%` CER**, **`67.8 ms`** 2L CPU / **`494 ms`** 30L HMX, `0`-byte diff across `--runs 3`) + **`OCR-04`** pure-C11 searchable stacked-diacritic Arabic PDF 1.4 (**`81.07 ms`** 2L `21.5 KB` PDF, **`324.20 ms`** 30L `290 KB` PDF live SM8850; `112/112` ASan/UBSan PASS; *hardened `v3.0.1`: `fc5fca55...`, `124/124`*) |
| **Pillar 5 — Tier-1 Matrix, Formal `CBMC` & `v3.0.1` Gate** | Triple-target `v85`/`v81`/`v79` DSP skeletons (`5/5` ELFs) + `tests/run_v30_release_gate.py` + `EG-B12` `CBMC 6.6.0` + Clang `21.1.8` + `harmony_mcp v1.2.0` | **`33/33 PASS` + `CBMC 10/10 VERIFICATION SUCCESSFUL` (`18,284` checked properties, `0` failed) + `3,904,092` formal contract assertions (`0` failed) + `7/7` modules / `82/82` C11 TUs (`0` compile errors / `0` HIGH findings):** `5/5` DSP ELFs `0/0/0/0/0` hazards & `DT_NEEDED=0` (`v81` live `SM8850`-verified; `v79`/`v85` ELF/sim-verified), `5/5` Play JNI libs `16 KB PT_LOAD 0x4000` (`-fstack-protector-strong`, `-D_FORTIFY_SOURCE=2`), `2,194` C11 unit tests + `14,000` fuzz inputs (`T0..T6`) `0` ASan/LSan/UBSan, `617/617` Play + `623/623` Sideload Android PASS, `PLAY_PERMS = 11`, `FORBIDDEN_PERMS_COUNT = 0`, `harmony_mcp v1.2.0` `5/5` OS/arch SLSA attested, `numbers.json` ledger PASS |

### Official Original Upstream vs Shipped Harmony `v3.0.0` Intelligence Benchmarks ([`tools/hf_intelligence_eval/`](tools/hf_intelligence_eval/))

Every shipped Harmony `v3.0.0` pack is benchmarked side-by-side against its untouched upstream FP16/BF16/FP32 Hugging Face checkpoint (full tables, 420-doc KLD receipts, and `v300_01..04.{png,svg}` charts on **[`MidhatN/Qwen4-35B-A3B-HexagonV81`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81)** & [`docs/SCORECARD.md`](docs/SCORECARD.md) §4G; ASR/TTS/OCR/Image execute Harmony's native C11 binaries, Core 35B LLM evaluates C11 `q4_dequant_bridge`-dequantized weights in PyTorch FP16, and Vision ViT / Reflex `0.8B` evaluate Python-dequantized weights in NumPy/PyTorch — see [`tools/hf_intelligence_eval/README.md`](tools/hf_intelligence_eval/README.md)):

- **Core 35B LLM (`lm_eval 0.4.13`, 9 EN+AR tasks, `12,063` Qs):** Original `Qwen/Qwen4-35B-A3B` (`~111 GB`) `68.72%` macro vs Shipped `Harmony V6-B + Q4E2` (`22.74 GB`, `4.9×` smaller) **`68.59%` macro (`99.81%` retention — EN `98.60%`, AR `100.73%`)**; MMLU EN `81.96% ->` **`81.44%`** (`EN CS 98.78%`, `EN Math 96.36%`), Arabic-MMLU `61.93% ->` **`59.47%`**, INCLUDE-44 AR `66.85% ->` **`67.03%`**, AlGhafa MSA `76.42% ->` **`79.44%`**, AlGhafa Dialects `62.00% ->` **`64.20%`**, WikiText-2 `12.2247 ->` **`12.3656` PPL**; 420-doc KLD **`0.0839`** (`90.86%` Top-1, 7-dom macro `0.0791`), 26-doc Arabic KLD **`0.1787`** (`PPL 20.74 -> 20.14`).
- **All 6 Multimodal Subsystems:** `Cohere Nano` FLEURS WER EN **`4.64%`** (vs `4.66%`) / AR **`6.69%`** (vs `5.05%`, `3.6×` smaller), `Cohere 2B Pro` EN **`3.58%`** / AR **`5.62%`** (`3.2×` smaller); `Audar TTS Q8` Gulf AR **`1.64%` WER (`0.48%` CER)** & EN 10/10 exact (`Cohere-2B` oracle); `Waraqa Turath H=96` OCR (`50` real pages) **`0.069%` base CER** vs FP32 `0.063%` (`3.80×` smaller); `Vision 27L ViT` **`0.99983` mean cos** (`34.87 dB` SQNR); `Tier-0 Reflex 0.8B` **`31.58%` AR-MMLU** (`+2.95 pp`, `5.1×` smaller); `Ming-Image-0.2-Design` `1024×1024` edit **`29.93 dB` PSNR / `0.9691` SSIM / `0.9127` ArcFace** (vs BF16 `0.9126`).

#### Final Engine `v3.0.1` Certified DSP & Play JNI Gate Summary (`9c08938`, `tests/run_v30_release_gate.py`, `33/33 PASS`, `15/15` SLSA Attested)
- **All `5/5` DSP Skeletons (`0` warnings, `0 DT_NEEDED`, `0/0/0/0/0` hazards, `allocframe <= 4096 B`, `test_kernels_sim` + `test_decode_regression_sim` `fails=0`):**
  - `libq4_dsp_skel.so` (`v81`, live `SM8850`-verified, `1,818,848 B`, `61476417...`), `libq4_dsp_skel_v79.so` (`v79` Beta, `1,802,496 B`, `3f369da3...`), `libq4_dsp_skel_v85.so` (`v85` Gen 6 Beta, `1,819,040 B`, `7c9c1a59...`), `libq4_img_skel.so` (`v81`, live `SM8850`-verified, `700,056 B`, `4cfb594a...`), `libq4_img_skel_v79.so` (`v79` Beta, `695,896 B`, `2dad024b...`).
- **All `5/5` Play ARM64 JNI Libraries (`16 KB PT_LOAD 0x4000`, `-fstack-protector-strong`, `-D_FORTIFY_SOURCE=2`, `0` vendor `DT_NEEDED`, `0` `RUNPATH`, `LEGACY_JNI_SIG_DIFF = 0`):**
  - `libharmony_engine.so` (`2,709,600 B`, `7907f642...`, `11` `Java_*` / `13` exports), `libharmony_image_engine.so` (`392,240 B`, `694afba9...`, `5` `Java_*` / `7` exports), `libharmony_ocr_engine.so` (`314,896 B`, `fc5fca55...`, `7` `Java_*` / `9` exports), `libharmony_reflex_engine.so` (`108,360 B`, `2672599c...`, `17` `Java_*` / `19` exports), `libharmony_audio_engine.so` (`232,496 B`, `1474fbc5...`, `11` `Java_*` exports); standalone CLIs `q4-npu` (`2,728,584 B`, `c7a48815...`), `q4-img` (`400,344 B`, `4255cbb4...`), `q4-ocr` (`313,672 B`, `4a3aa03d...`), `q4-reflex` (`101,296 B`, `7df603cc...`), `q4-audio` (`225,816 B`, `e665ccd7...`).
- **Hardening & Speed Parity (`v3.0.0 -> v3.0.1`):** Resolves all `57` audited issues (`#83`–`#139`) with zero JNI ABI breaks and idle `SM8850` A→B→B→A speed parity verified in [`docs/SCORECARD.md`](docs/SCORECARD.md) §4H.
- *(Historical `Engine v2.0.0` baseline: `V5-A` Solo NPU `P=2000` `390–397 tok/s`, `DFlash2 K=8` `46.2 tok/s` zm (64t) / `30.1 w` (`37.5 zm`, 128t), `1,312/1,312` host + `35/35` OCR tests PASS.)*

### 0A. Historical `SM8850` `v1.0.0-arm32c` Milestone (`arm32c_v10_final_{v81,v79}.so`, Stock `2,112 MHz`, `scalar_fallbacks=0`)
- **Active Release Binaries (`0` FastRPC IDL changes, `0` scalar fallbacks, `HYGIENE_LEAKS=0`):**
  - `arm32c_v10_final_v81.so` (== `libq4_dsp_skel.so`): `1,147,616 B`, SHA-256 `822ad01517806933...`, `e_flags=0x81`, `0 DT_NEEDED`, `SONAME=[libq4_dsp_skel.so]`, `spills=0`, `calls=0`, `banned_ieee=0`, `q4_qsa_layer_forward=24 B`, `MAX_ALLOCFRAME=3,656 B`, `HMX_DEEP_HVX0=11/11`, `test_golden_host` `fails=0`, `hexagon-sim --mv81` `fails=0`.
  - `arm32c_v10_final_v79.so` *(SM8750 Beta, == `libq4_dsp_skel_v79.so`)*: `1,135,392 B`, SHA-256 `abba4be24338b63f...`, `e_flags=0x79`, `0 DT_NEEDED`, `SONAME=[libq4_dsp_skel.so]`, `MAX_ALLOCFRAME=3,656 B`, `HMX_DEEP_HVX0=11/11`, `hexagon-sim --mv79` `fails=0`.
  - `libharmony_engine.so`: `1,238,072 B`, SHA-256 `bcfb5708ca20a1a0...`, `4× LOAD 0x4000`, `5` public NDK `NEEDED`, `JNI_EXPORT_COUNT=8` (zero-JNI-break env vars for `.q4state`, Two-Pass `K_super`, overlay, RAM LRU, Top-K).
  - `q4-npu`: `1,252,232 B`, SHA-256 `953e7fe83d6999bb...`, `4 NEEDED`, `0` `libvulkan.so` in `DT_NEEDED`, **`963/963` host unit tests PASS**.
- **Track A — `Harmony V4 AC FITQ32` + `Q4` Page-4K Engram (`arm32c_v10_final_v81.so`, Stock `2,112 MHz`, `scalar_fallbacks=0`):**
  - **`P=2000` Warm Prefill:** **`151.89 tok/s`** (`13.17 s`, `K_super=1024`, **SOLO NPU `0%` GPU**, **`+26.5%`** vs `v0.6` `120.06` / **`+32.7%`** vs `v0.6` `114.48` NPU+GPU!).
  - **`P=512` Cold Prefill:** **`99.37 tok/s`** (`5.15 s`, **SOLO NPU `0%` GPU**, **`+81.9%`** via HMX Miss-Drain, **`+19.2%`** vs `v0.6` NPU+GPU!).
  - **`P=1802` Cold `needle_1780`:** **`115.0 tok/s`** (`15.68 s`, **SOLO NPU `0%` GPU** + Live DFlash2 `AL=4.00`, exact **`COBALT-FALCON-7492`** PASS!).
  - **Wave-15B `.q4state` v2 UFS 4.0 Session Resume (`1,802` tok):** **`0.60 s`** (`2,981.9 tok/s` eff., **`31.6×` faster TTFT**!) + RAM-only `POST /api/prewarm` (`0 B` flash wear, `202` silent thermal/memory/busy guards).
  - **Wave-15A-2 Fused `OP=19` (`Q4_OP_SPEC_COMMIT_AND_DRAFT`) + `128 KiB` `Q4_RGN_IO_CTRL`:** **`-31%` to `-43%` FastRPC commands**, **`-99.75%` cache-sync span** (`102 → 0.25 MiB`).
  - **Wave-14C-1 `--draft-adaptive` (`K ∈ {4,6,8}`, SM8850-calibrated `0.86 / 0.92`) & Wave-14C-2 `--draft-tree` (`1–2` fork `K=8` spine tree, `+0 B` DDR via VTCM `s_tile`):** structured decode **`30.6 tok/s` zero-miss (`22.7 tok/s` wall, `AL=6.56`)** / **`AL=7.11` (`29.3 tok/s` zero-miss, `22.9 tok/s` wall)**!
  - **Wave-13C (`OP=25/26` Layer-Major Weight-Stationary Dense):** auto-gated to `fitq_dense > 0` (ready for `Harmony V5-A`'s `75` native `FTQ1-t4` dense mats; blueprint [`docs/WAVE13C_14C2_15A2_BLUEPRINT.md`](docs/WAVE13C_14C2_15A2_BLUEPRINT.md)).
  - **Wave-15C Tier-2 Prep ([`tools/split_hvx_dual_shift.py`](tools/split_hvx_dual_shift.py)):** `3,141 → 0` ASM errors on `-mv75`/`-mv73`, `10/10` bit-exact `hexagon-sim` FNV-1a parity!
- **Track B — Common Community Reference (`ISTA-DASLab GSQ-RCO IQ2_S` + `Unsloth IQ4_NL` Engram, `SM8850`, `8.74 GB` RAM):**
  - Verified live coherent output + `DFlash2` (`AL=2.46`) + `0.03 ms` `engram_iq4nl.q4e` `O_DIRECT` wait at **`0.8 tok/s` prefill / `0.4 tok/s` decode** (`hmx=0.0 ms`), proving **`190×` prefill / `61×` decode** hardware co-design gain of `FITQ32` on Hexagon `v81`!

### 0B. Historical `SM8850` Wave-11B Baseline (`v0.6.0-arm29a`: `arm29a_wave11b_{v81,v79}.so` + `q4-npu-v66`, Stock `2,112 MHz`)
- **Active Release Binaries (`0` FastRPC IDL changes, `0` scalar fallbacks, `HYGIENE_LEAKS=0`):**
  - `arm29a_wave11b_v81.so` (`1,013,696 B`, SHA-256 `b61d929f30344e98...`, `e_flags=0x81`, `0 DT_NEEDED`, `0` inner spills/calls, `banned_ieee=0`, `q4_qsa_layer_forward=448 B`, `MAX_ALLOCFRAME=3,648 B`, `PURE_HMX_AUDIT 6/6 + BS_S2 2/2 PASS`, `test_golden_host` `8T/6T/1T` `fails=0`, `hexagon-sim --mv81` `fails=0`).
  - `arm29a_wave11b_v79.so` *(SM8750 Beta, `1,001,472 B`, SHA-256 `3844049ad18314a4...`, `e_flags=0x79`, `0 DT_NEEDED`, `hexagon-sim --mv79` `fails=0`)*.
  - `libharmony_engine.so` (`1,165,744 B`, SHA-256 `fe6fc9147cd8a351...`, 4× `LOAD 0x4000`, 5 public NDK `NEEDED`, `JNI_EXPORT_COUNT=8`, Play APK default `K=128, gpu=55%`, automatic sticky L0 `Q4PC` RAM LRU).
  - `q4-npu` (`1,178,624 B`, SHA-256 `1868d67630bca58d...`, 4 `NEEDED`, `0` `libvulkan.so` in `DT_NEEDED`, **`814/814` unit tests PASS**).
- **Live `SM8850` Stock-Clock Prefill World Record (`V4_fitq_10g_ac.q4rm`, `engram_page4k_q4.q4e2`, `ram=9600`, `dmabuf_sync=on`, `mWakefulness=Awake`):**
  - **`K=128` + Adreno 840 Vulkan 1.4 (`gpu=55%`):** **`P=2000 = 114.48 tok/s` (`17.47 s`, `54.20 tok/s/GHz` — #1 all-time smartphone world record, surpassing closed-source `omko-ai` `109.2 tok/s` and `+35.1%` over `v0.5.0-arm27b` `84.72 tok/s`!)** · **`P=512 = 81.39 tok/s`** (`83.09 tok/s` w/ `DFlash2`, `82.33 tok/s` @ `gpu=45%`) · `qsa` dropped **`2.97×`** (`7,481 → 2,522 ms`, `-4.96 s` via `BS-S2` 8T HMX QSA FlashAttention) · `shared` **`1.60×–2.15×`** faster (`680 ms`) · `K=128` `buf_fwht_rot` `0-Malloc` (`31.50 MiB <= 32 MiB` CDSP heap).
  - **`K=128` Solo Hexagon `v81` NPU (`gpu=0%`):** **`P=2000 = 105.63 tok/s`** (`18.93 s`, `+58%` over `arm27b` solo `66.8 tok/s`, ZERO GPU!).
  - **`DFlash2` (`draft-n=3`, `K=128 gpu=55%`):** **`P=512 = 83.09 tok/s`** · **`P=2000 = 111.90 tok/s`** · `AL=4.923` (`zero-miss 20.47 tok/s`), `0` GPU calls during decode.
  - **Long-Context Dense & Sparse `BS-S2` Needle Retrieval:** `needle_1780` (`1,802` tok, `<=2048` dense, `95.5 tok/s` cold) & `needle_2600` (`2,753` tok, `>2048` sparse `4KVP`, `86.4 tok/s` cold) BOTH retrieved exact **`COBALT-FALCON-7492` (`Entry #409`)** on first try.
- **Live `BS-S1` Whole-State `Q4PC` Prefix Cache + OpenAI `logprobs` + `Swift-Qwen4` Overlay + Zero-Dep RSI SDK:**
  - **In-RAM `--serve` `Q4PC` LRU (`q4-npu-v66`):** Cold `549` tok `15,667 ms` TTFT → **Warm exact RAM hit (`547/549`):** **`220.4 ms` TTFT (`71.1×` faster; `0.6 ms` load + `11.4 ms` sync, `0`-byte exact diff)** · **Sticky L0 `system`-prompt hit on a brand-new user question (`527/555`) + SSE `"logprobs": true, "top_logprobs": 3`:** **`588.0 ms` TTFT (`26.6×` faster; `0.7 ms` load + `16.7 ms` sync)**.
  - **`Swift-Qwen4` Runtime Overlay (`--dense-overlay swift_attn_overlay_v4.q4sc`, `1.04 GiB`, `+0 B` RAM):** Patches `130` dense attention/GDN matrices in place with shorter `<think>` chains and higher `DFlash2` acceptance (`89%→90%` math, `72%→75%` code).
  - **Termux / Hermes On-Device Verifiable RSI SDK ([`tools/harmony_rsi.py`](tools/harmony_rsi.py)):** Zero-third-party-dependency Python 3.10+ client (`6/6` mock-SSE tests PASS) integrating sticky L0 `Q4PC`, `DeepConf` logprobs early-stop, and isolated local Python/C11 sandbox verification.
  - **Next Milestone (`Harmony V5-A`, Rule #1 Sim Gate `STRONG GO` — archived in [`docs/ARCHIVE_MANIFEST_V5.md`](docs/ARCHIVE_MANIFEST_V5.md)):** Verified on `hexagon-sim --mv81` & `--mv79` that native `FITQ-t4` (`Q3`, `4.0 bpw`) unpacks with `0` transpose ops directly into bit-exact HMX croton order (`cos=1.000000` under `50×` spikes, **`1.81×–2.15×`** faster dense prefill, **`1.77×–2.16×`** faster `K=4` decode, **`-376.4 MiB`** Tier-1 RAM reclaimed to upgrade `~3,200` routed experts!).

### 1. Live `SM8850` Wave-8 Silicon Baseline (`arm25a_wave8_{v81,v79}.so`, Stock `2,112 MHz`, Zero Overclock)
- **Active DSP Skeletons (`0` FastRPC IDL changes, `0` extra RAM, blueprint [`docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md`](docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md)):**
  - `dsp/build/arm25a_wave8_v81.so` (`915,744 B`, SHA-256 `f568cb3e569395b8...`, `e_flags = 0x81`, `0 DT_NEEDED`, **`195` HW loops / `0` spills / `0` calls / `banned_ieee = 0`**, `MAX_ALLOCFRAME = 3,744 B`, `PURE_HMX_AUDIT_6_OF_6 = PASS`, `test_golden_host fails = 0`, `hexagon-sim --mv81 fails = 0`).
  - `dsp/build/arm25a_wave8_v79.so` *(SM8750 Beta, `915,904 B`, SHA-256 `369d99ff1ffd531b...`, `e_flags = 0x79`, `0 DT_NEEDED`, `hexagon-sim --mv79 fails = 0`)*.
  - Implements all 4 Wave-8 P0/P1 wins: **`mtp` (`blk.40`) `K=64` batched catchup**, **unified `hc` overhaul** (8T `q4_hc_write`, `k2`/`k4` `w_up`, `super_pairs 4→16`, pure-HVX `fill_i8_bias`), **zero-L2-thrash `uDMA srcbypass=1` 3-slot VTCM `q4_deltanet_commit`**, and **100% lock-free 8T `gdn`** (vectorized `W6`/`W4` scatter + shared `act_crot` + `.qf32` `bt32_hvx` + Split VTCM `wy_scratch`, ZERO 1T HMX serialization).
- **Paired Live `SM8850` A/B (`2,112 MHz` stock, `q4-npu-v52`, `V4_fitq_10g_base.q4rm` + `engram_page4k_i8.q4e2`, `chunk=64`, `0` scalar fallbacks, `loop_rc=0x0`, exact greedy `<think> 391 </think> 391` & exact spec-acceptance parity):**
  - **`--spec mtp` (`P=512, 2000`, `D=64`, exact `76.00%` / `84.78%` MTP accept):**
    - `dsp_prof total`: **`71,116.1 → 55,594.7 ms` (`1.28×`, `−15.52 s`!)**
    - `gdn`: **`15,947.7 → 9,962.2 ms` (`1.60×`, `−5.99 s`)** · `mtp`: **`7,736.1 → 3,344.5 ms` (`2.31×`, `−4.39 s`)** · `hmx`: **`10,921.4 → 7,405.3 ms` (`1.48×`, `−3.52 s`)** · `hc`: **`8,844.0 → 7,641.0 ms` (`1.16×`, `−1.20 s`)**.
    - Prefill: **`P=512` `41.81 → 56.84 tok/s` (`+36.0%`)** · **`P=2000` `42.16 → 53.99 tok/s` (`+28.1%`, `−10.40 s`)**.
    - Zero-miss decode (`mtp`): **`P=512` `13.44 → 15.35 tok/s` (`+14.2%`)** · **`P=2000` `12.52 → 14.61 tok/s` (`+16.7%`**, wall **`8.94 → 11.55 tok/s` `+29.2%`**).
  - **`--spec dflash2` (OceanZ DFlash2, `P=512, 2000`, `D=64`, exact `29.79%` / `37.50%` DF2 accept):**
    - `dsp_prof total`: **`68,911.1 → 63,294.0 ms` (`1.09×`, `−5.62 s`)** · `gdn`: **`15,394.6 → 11,289.2 ms` (`1.36×`)** · `hmx`: **`10,065.4 → 7,327.8 ms` (`1.37×`)** · `P=2000` prefill: **`46.51 → 53.23 tok/s` (`+14.4%`, `−5.43 s`)** · `38-tok` smoke zero-miss decode: **`14.3 → 17.1 tok/s` (`+19.6%`)**.
  - **Offline 1T `hexagon-sim --mv81` A/B (`fails = 0`, `0-bit`/`0-ULP` parity, NOT live silicon):** `fill_i8_bias(32g)` **`3.05×`** (`9,165→3,003`), `W6_scat` **`7.00×`** (`10,230→1,461`), `W4_scat` **`9.86×`** (`5,325→540`), `k256 Q8` **`1.27×`** (+4× fewer weight loads), `bt32_hvx .qf32` `gemm8x128` **`1.34×`** (`24,912→18,636`), `rank8x128` **`1.79×`** (`40,200→22,425`).

### 2. Wave-7 4-Code DSP Skeletons (Published `v0.4.0-arm24a` — Offline `hexagon-sim --mv81` & `--mv79` Verified)
- **`dsp/build/arm24a_fitq4code_v81.so`** (`894,496 B`, SHA-256 `a74b864f695cd678...`, `0 DT_NEEDED`, ELF `0x81`) & **`dsp/build/arm24a_fitq4code_v79.so`** *(SM8750 Beta, `894,656 B`, SHA-256 `39ca05a3982b85f4...`, `0 DT_NEEDED`, ELF `0x79`)*:
  - **0 scalar fallbacks across ALL 4 FITQ codes `{t2, t2p5, t3, t4}`** (`192` HW loops / `0` spills, `t2p5`/`t3` `10.94 pcyc/128w` `k1` / `3.90` `k4` — `1.55×` faster than `t4`, `hexagon-sim --mv81` & `--mv79` `fails = 0`; inherited intact into `arm25a`).

### 3. Wave-6 Live `SM8850` & Android 16 `untrusted_app` APK Baselines (`arm23b` + `v50`)
- **Live-Proven Wave-6 DSP Baseline (`v81`):** `dsp/build/arm23b_p12_loop_v81.so` (`869,664 B`, SHA-256 `87de7c8076898227...`, `0 DT_NEEDED`, `0` inner spills across `538` funcs / `182` HW loops, `MAX_ALLOCFRAME = 3,744 B`, `q4_qsa_layer_forward = 416 B`, `PURE_HMX_AUDIT_6_OF_6 = PASS`).
- **Wave-6 Live `SM8850` Kernel & Prefill Gains (`V4_fitq_10g_base`, `dma40`, `0` scalar fallbacks, OceanZ DFlash2):**
  - **`ple` (Thread-9 scaled-FP16 Deep-HMX for `BF16` & `HVX_P12_BF16`):** **`16,541 → 481 ms` (`34.4×`!)** *(1T sim `27.75×` / `22.89×`, `cos = 1.0000000 / 0.9999999`)*.
  - **`router`:** **`3,078 → 722 ms` (`4.3×`!)**.
  - **`hc` (32-ch L1D/VTCM-tiled fused mHC, `−320 MiB` DRAM / 64-tok chunk):** **`8,376 → 6,196 ms` (`−26.0%`)**.
  - **FITQ `moe_fused.c` DMA/ref_count fix (`V4` vs `V3`, `P=512+2000`, `0` `rc=-8`):** `moe_hit` **`14,966.7 → 7,813.8 ms` (`1.92×`)**, `mtp` **`11,640.5 → 5,027.2 ms` (`2.32×`)**, `UFS` **`25.7 → 7.4 GB` (`3.5×` less)**.
  - **OceanZ DFlash2 Prefill (`SM8850` stock `2,112 MHz`):** **`P=512` `66.0 tok/s` (`31.25 tok/s/GHz`)** · **`P=2000` `54.8 tok/s` (`25.95 tok/s/GHz`)**.
- **Live Android 16 `untrusted_app` APK Verification ([`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) `cb71425` [verified on `8599b13` + `arm23b` + `v50` `libharmony_engine.so` + `V4_fitq_10g_base`]):**
  - **`OK 2/2` (`11.6 s`)**: **`read 29.58 tok/s`**, **`zero_miss 24.01 tok/s` (`11.37 tok/s/GHz`)**, **`88.9%` MTP accept**, **`90.15%` warm hit**, **`mem_total 15,235 MB`** cleanly isolated from `12,288 MB` OEM virtual swap (`SwapTotal`).
- **Play-Compliant JNI & Host Runtime (`v50` + Sprint B HTTP Controls):**
  - `src/build/libharmony_engine.so` (`751,568 B`, SHA-256 `1461aee7a7400894...`): 16 KB page-aligned (`4/4 LOAD Align 0x4000`), ONLY 5 public NDK `DT_NEEDED` (`0` `libcdsprpc.so`, `0` `RUNPATH`), `8` exported Harmony JNI symbols (including `nativeProbeNpuFastRpc`), `160` ARM64 `smmla` (`i8mm`) isolated.
  - `src/build/q4-npu` (`765,088 B`, SHA-256 `6ce2ad33f94b6d49...`): exact `4 NEEDED`, `RUNPATH=[/vendor/lib64]`, **`705/705` host unit tests PASS** (incl. per-request `/v1/chat/completions` `thinking_budget`, `chat_template_kwargs.enable_thinking`, `loop_guard`, `vision_max_pixels` / `vision_max_tokens`), `160` `smmla`.
- **Bare-Metal AArch64 NEON `ENGRAM_PAGE4K_Q4` (`Q4_QT_ENGRAM_P4K_Q4_LLOYD = 71`, `src/engram_neon.S`, `10.57 GB`):**
  - `q4_engram_q4_lloyd_row_to_fp32_neon`: **`67` instructions**, `4` pre-scale `fmul`, **`0` inner `fmul`**, `8` 4-reg `tbl`, **`0` spills**, `0` callee-save, **`0-ULP` bit-exact** (non-FTZ subnormal FP16), **`906,876` cached Q4 rows in `64 MiB` (`1.87×` denser** than `486,296` `I8` rows, `62` rows/4K super-page, `0%` straddle).
- **27L `Q8_0` ViT & Device Tooling:**
  - Oryon ARMv8.4 `i8mm` (`24` `smmla`) + persistent condvar `vis_pool_t` + 4× query-tiled NEON attention + Android 16 `dlopen` ADPF: cold-start `golden_224.png` **`3,796.3 ms → 421.0 ms` (`9.02×`)**, `V42_BIT_EXACT = TRUE`; E2E multimodal `shapes_384x256 p64` **3/3 PASS** (`18.3` zm, `100%` MTP).
  - `tools/q4_fastpush.py` + `tools/q4_fastrecv.c`: **`25.44 MB/s` (`4.17×` vs wireless `adb push`)**.
  - `tools/q4_bench_norm.py`: daily-driver contention-aware normalizer (`15.1% → 2.5%` clock-drift variance).

### 4. Harmony v4 Trunk & 40-Layer Engram Quantization Ceilings (`A100` & NVIDIA Blackwell GPU True-BF16 Eval)
- **`A100` 4-Code `{t2, t2p5, t3, t4}` Trunk Champion (`10.54 GiB` → `10.28 GiB` w/ `p12`, pre-AlphaCentauri base):**
  - Allocation: `t2: 16,141`, `t2p5: 3,476`, `t3: 840`, `t4: 637` (beating 3-code `{t2, t4}` base `0.1152 / 0.1574` across every metric; now natively executed with `0` scalar fallbacks in `arm24a`):
  - **Equal-Domain Macro KL `0.11002`**, **Pooled KL `0.14998`**, **Top-1 `89.81%`** (`Code 94.3%`, `Agentic 94.4%`, `Parallel Tools 97.8%`, `+1.95%` PPL).
- **NVIDIA Blackwell GPU `AlphaCentauri` Distillation (`+0 B` RAM):** **`−6.06%` `val_fwd`**, **`−6.78%` `val_rev`**, **`−21.6%` `hc_flips`**.
- **Real-Data `A100` `16×2048` (`18,809` scored tokens, `524K` active rows) 40-Layer Engram Ceiling:**
  - **`ENGRAM_PAGE4K_I8` (`engram_page4k_i8.q4e2`, `21.14 GB` — Max Intelligence):** **`0.0104` Macro KL / `0.0131` Pooled KL**, **`96.02%` Top-1**, `0.64%` rel L2 / `43.9 dB` SQNR, `4/11,573` HC flips.
  - **`ENGRAM_PAGE4K_Q4` (`engram_page4k_q4.q4e2`, `10.57 GB` empirical `Lloyd-4` — Compact / 2× Faster Download):** packed `10,570,530,816 B` (`payload_sha256 5e228f88...`, `gcc:PASS max_abs=0.0`), **`0.0151` Macro KL / `0.0192` Pooled KL**, **`95.49%` Top-1**, `9.32%` rel L2 / `20.6 dB` SQNR, `3/11,573` HC flips, `1.87×` denser `906,876`-row `64 MiB` CLOCK cache.
- **Honesty Notes:**
  - Public Hugging Face weights ([`MidhatN/Harmony-v5`](https://huggingface.co/MidhatN/Harmony-v5) / immutable [`MidhatN/Harmony-v4`](https://huggingface.co/MidhatN/Harmony-v4)) are **LIVE** with SHA-256 `manifest.json`, `SHA256SUMS.json`, `NOTICE`, and strictly permissive upstream licensing (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, and `CC BY 3.0` for Tanzil verbatim Quran text).
  - Overclocking / thermal-ceiling sweeps remain intentionally **excluded** from leaderboard records — all Harmony headline numbers run strictly at stock `2,112 MHz` clocks.

</details>

---

## Architecture Overview (`v5.0.0`)

| Model / Runtime Component | Specification | Residency on Snapdragon `SM8850` |
| :--- | :--- | :--- |
| **Trunk (`40` layers)** | `30` Gated DeltaNet (`sigmoid(z)` gate, FP32 state `S`) + `10` QSA sparse attention (`R=4` pool indexer, `1,048,576` native ctx, `RBA >=64K`) + `4`-stream Hyper-Connections (`hc_count=4`) | Resident in LPDDR5X (`9.02 GiB` universal `2.02 bpw` `V50` FITQ 2.0.7 + Dual-Regime Heal via 40-bit DMA; `100%`-RAM-fit on `16 GB`, automatic UFS streaming with `PD-LRU` on `8/12 GB`) |
| **Routed MoE + Shared** | `256` routed experts (`top-8`), `1` shared expert (`sigmoid` gate), `H=2048, I=512` | Hot/warm experts via 40-bit `dma40` (`62.46 GB/s`) or Path-3 CPU `6T [2..7]` NEON (`70.19 GB/s` concurrent); cold tail via UFS 4.1 `O_DIRECT` (`3.55 GB/s` QD8) |
| **20.48B Engram / PLE (`blk.1`)** | `Q4E2` `ENGRAM_PAGE4K_Q4` (`9.84 GiB`, `906,876` LRU via `src/engram_neon.S`, default), optional `ENGRAM_PAGE4K_I8`, or lossless BF16 | **`0 MiB` required RAM** (opt. `64 MiB` CLOCK LRU + `ple_warmseed_226k.bin`) — streamed over UFS 4.1 `O_DIRECT` (`0.12 ms` / 16 rows at QD16) overlapped with `blk.0` |
| **Speculative Decoding** | **Arabic-Enriched `DFlash-2` GU64** (`dflash2_harmony_v50_ar_w4q8.q4d`, `262.9 MiB`, `0` dead codebook groups) + `FR-Spec` `.q4vp` `65,536`-token shortlist + `C2A W2` LM-head (`121.7 MiB`) + lossless `O(1)` `SAM` / `SuffixDecoding` | Resident (`~385 MiB` total), lossless exact target verification + `DECODE_SPLIT_OVERLAP` & `DSpine` copy-draft bypass |
| **KV Cache (up to `1M` ctx)** | `K8V4_G64` (`RoPE [0..63]` / `NoPE [64..255]` + `20 KiB` `kv_v_center`) + `W=128` (`2.50 MiB`) FP16 rolling tail + `HorizonKV` BrowSA / `mnemo-kv` + `Q4AE` AES-256-GCM AEAD (`0 ms` crypto-shred) | Lazy page table (`0 B` eager KV RAM) + encrypted disk spill; optional `q8_0` compaction for inactive `B >= 4` multi-agent GDN snapshots (`60.00 -> 15.9375 MiB/slot`) |
| **Binary Containers (`include/q4_format.h`)** | Strict C11 (`<stdint.h>` only), `4096 B` aligned headers: `.q4rm`, `.q4sc`, `.q4e2`, `.q4d`, `.q4vp`, `.q4t`, `.q4p`, `.q4ep`, `.q4v`, `.q4qr`, `.q4img`, `.q4ocr`, `.q4aud`, `.q4st` | Zero-copy FastRPC + `O_DIRECT` aligned + fail-closed SHA-256 / header bounds |
| **Image Studio Engine (`dsp_img/`, `src_img/`)** | Bare-metal Hexagon `v85`/`v81`/`v79` + Adreno OpenCL (`FLUX.2-klein-4B` `ET_N/2` + `FLUX.2-small-decoder` VAE + pure-C11 `TAEF2` live preview `485 ms/step` + `QuickSRNetLarge 4×` upscaler), `.q4img` container | Exclusive NPU lease with zero-OOM `Qwen4` suspend/resume handoff (`libharmony_image_engine.so`, `588 KB`, `16 KB` `PT_LOAD`, `5` `Java_*` / `7` total JNI exports) |
| **Waraqa Arabic OCR (`src_ocr/`, `hw_quant/ocr/`)** | Bare-metal ARM64 `I8MM` (`SMMLA`) / `SDOT` + ARMv8-A HW `SHA-256` DBNet + 6L Reader + UAX #9 BiDi + pure-C11 Searchable PDF 1.4 (`427 KB` `.so`, `33.4 MiB` `Waraqa Turath H=96`, `130.7–141.5 ms/page`, `0.00%` CER) | **`< 30 MB` RAM**, zero `Qwen4` NPU unload + `Tanzil HQUR` verbatim Quran verifier (`7` `Java_*` / `9` total JNI exports) |
| **Full-Duplex Voice & AV-Video (`src_audio/`, `hw_quant/{audio,video}/`)** | Bare-metal ARM64 `I8MM`/`SDOT` (`Cohere Transcribe 2.0 Nano` `35.3–46.1×` RT + `Smart Turn v3.2` + optional BYOM `TinyASR` + pure-C11 AV-Video `FaceDetector-small` / `CED-Tiny` / `CAM++` / `LR-ASD`) | **`0%` NPU contention**, **`0 MB` idle RAM** (`munmap` + `madvise` on voice close), `libharmony_audio_engine.so` (`482 KB`) + `libharmony_av_video_engine.so` (`227 KB`, `16 KB PT_LOAD`) |
| **Host CLI & JNI (`src/`, `src_img/`, `src_ocr/`, `src_audio/`)** | ARM64 C11 `q4-npu` / `q4-img` / `q4-ocr` / `q4-audio` / `q4-av-video` + `5` Play-compliant `16 KB` `PT_LOAD` JNI libs (`libharmony_{engine,image_engine,ocr_engine,audio_engine,av_video_engine}.so`) + loopback OpenAI API (`http://127.0.0.1:8080`) | Loopback-only default (`0` telemetry, `PLAY_PERMS = 12`, `FORBIDDEN_PERMS_COUNT = 0` on Play) |
| **Verification Boundary (`TRUST.md`)** | Automated release gate ([`tests/run_v30_release_gate.py`](tests/run_v30_release_gate.py), `v5.0.0` `19/19 PASS`) + `CBMC 6.6.0` (`10/10` / `18,284` props) + Clang `21.1.8` Static Analyzer (`0` HIGH) + `ASan`/`UBSan` + fuzz gate ([`tests/run_asan_ubsan_gate.sh`](tests/run_asan_ubsan_gate.sh)) + `114/114` `numbers.json` + repo hygiene | Read-only containerized verification (`/work:ro`); explicit TCB documented in [`TRUST.md`](TRUST.md) |

---

## Verified Live `SM8850` Silicon Ceilings (Android 16)

All measurements recorded on idle hardware (`probe/HW_GATE_REPORT.md`, `probe/tier2_hybrid_probe.c`, `probe/dma40_qos_host.c`, `docs/SCORECARD.md`):

| Hardware Metric | Measured Value | Condition / Notes |
| :--- | :--- | :--- |
| **Hexagon v81 Topology** | `ARCH_VER=0x8081`, `12` HW threads, `8×128B` HVX, `1` HMX, **`8.00 MiB` VTCM** | Unsigned PD `rc=0x0`; turbo `2,112 MHz` core / `1,785 MHz` HMX |
| **HMX v81 FP16 `:deep` GEMM** | **`27.41 TFLOPS`** acc (`26.97T` chained `K=2048`) | `max_err = 0`; `wgt_ctrl` is 16-bit (`max K = 1024`/op) |
| **Solo 32-bit `uDMA` (`srcbypass=1`)** | **`75.36 GB/s`** DDR → VTCM (`16.1 µs` / `1.18 MiB` expert) | `512/512` byte-exact; cached `45.36 GB/s` |
| **40-bit Extended-VA `uDMA` (`desc_type=10`)** | **`7.50 GiB` simultaneous VA** (`15×512 MiB`), **`62.46 GB/s`** sustained | Mixed `2.0 GiB 32b + 5.5 GiB 40b`; dynamic `512M` map/unmap **`225.7 µs`** (`26×` faster than 32-bit `5.94 ms`) |
| **FastRPC `RPC_POLL_QOS(1000 µs)`** | **`56.0 µs` p50 RTT** (`−40%` vs `93.7 µs` default) | `10,000 µs` rejected (`rc = 0xe`, `NG-HW-16`) |
| **HVX Planar Zero-LUT vs `vgather` (8T VTCM)** | **`W4_G64→i8`: `320.0 GB/s`** · **`W3→i8`: `163.1 GB/s`** · `vgather`: `16.6–22.7 GB/s` | `vgather` scales only `1.53×` 1T→8T (`14×` slower than planar `W4`!) |
| **SM8850 Bandwidth Inversion (`CENG_bus MAX`)** | NPU `uDMA` **`75.36`** > CPU `6T [2..7]` NEON **`72.98`** > Adreno `840v2` **`61.5–66.0 GB/s`** | Concurrent `uDMA + CPU 6T` (Path 3): **`70.19 GB/s`** (`1×` DRAM); Oryon SME `0.34 TFLOPS` (**NO-GO**) |
| **UFS 4.1 `O_DIRECT` (No Page Cache)** | `4 KiB` QD16: **`528.9 MB/s`** (`0.12 ms`/16 Engram rows) · `1.18 MiB` QD8: **`3,551.4 MB/s`** | `341 µs` / cold expert |

> **Why SM8850 differs from Apple M4/M5 and AMD Strix Halo:** Desktop/laptop UMA SoCs give the iGPU `3.5×–9×` *more* memory bandwidth than the NPU. On Snapdragon `SM8850`, the hierarchy is **inverted**: Hexagon `uDMA` (`75.36 GB/s`) is the fastest master on the SoC, capturing `78–83%` of bus arbitration under contention. See [`docs/research/HARMONY_V2_MASTER_SYNTHESIS.md`](docs/research/HARMONY_V2_MASTER_SYNTHESIS.md).

---

## Harmony v1 / v2 / v3 / v4 Quantization Progression (Real BF16 Eval)

Quantized strictly from original BF16 `Qwen/Qwen4-35B-A3B` (never double-quantized) with exact BF16 Engram `engram_bf16.q4e`. **Harmony v4 (`FITQ32`)** compresses the entire 40L trunk to **`~10.28–10.54 GiB`** (100% RAM-resident on 16 GB phones!) while beating `v3` `V3_iq_13g` (`16.34 GB`) in equal-domain Macro KL:

### Harmony v4 (`FITQ32`, A100 Multi-Domain Held-Out Eval + NVIDIA Blackwell GPU Distillation)

| Profile / Variant | Codec & Allocation | Size | Macro KL | Pooled KL | Top-1 Agree | Domain Highlights / Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`V4` 4-Code Champion *(pre-AlphaCentauri base)*** | `FITQ32` `{t2: 16,141, t2p5: 3,476, t3: 840, t4: 637}` | `10.54 GiB` (`10.28 GiB` w/ `p12`) | **`0.11002`** | **`0.14998`** | **`89.81%`** | **`Code 94.3%`**, **`Agentic 94.4%`**, **`Parallel Tools 97.8%`**, `+1.95%` PPL; beats 3-code `{t2, t4}` base (`0.1152 / 0.1574`) across every metric; natively supported in `arm24a` (`0` fallbacks) |
| **`V4` `AlphaCentauri` Distillation** | `+0 B` RAM distillation on `V4` | `+0 B` | **`−6.06%` `val_fwd`** | **`−6.78%` `val_rev`** | — | **`−21.6%` `hc_flips`** at zero runtime memory cost |
| **`ENGRAM_PAGE4K_I8` *(Max Intelligence)*** | `Q4E2` `INT8` (`16×2048` 40L `18,809` tok / `524K` rows) | `21.14 GB` | **`0.0104`** | **`0.0131`** | **`96.02%`** | `0.64%` rel L2 / `43.9 dB` SQNR, `4/11,573` HC flips, `486,296` rows in `64 MiB` cache |
| **`ENGRAM_PAGE4K_Q4` *(Compact / 2× Faster Download)*** | `Q4E2` empirical `Lloyd-4` (`10,570,530,816 B`, `5e228f88...`) | `10.57 GB` | **`0.0151`** | **`0.0192`** | **`95.49%`** | `9.32%` rel L2 / `20.6 dB` SQNR, `3/11,573` HC flips, `1.87×` denser `906,876`-row `64 MiB` cache (`gcc:PASS max_abs=0.0`) |

### Harmony v1 / v2 / v3 Historical Reference (`4,096`-Token Real BF16 Eval, `BF16 PPL = 7.9848`)

| Profile | Gen / Codec | Exact Disk Size | PPL (`BF16 = 7.9848`) | Mean KLD | Top-1 Agree | Top-5 Contain | Sure Flips (`n=1,437`) | Gate (`KLD ≤ 0.12`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`V3_max_17g` ★★★** | **v3 `FNT-i8` (`4.066b`)** | `20.361 GB` | `8.1227` | **`0.05445` (`−16.0%` vs v2)** | **`90.58%`** | **`99.61%`** | **`3` (`0.21%`)** | **PASS** |
| **`V3_iq_13g` ★★** | **v3 `FNT-i8` (`3.068b`)** | `16.339 GB` | `8.1640` | **`0.11105` (`−21.2%` vs v2)** | `86.77%` | `98.83%` | `12` (`0.84%`) | **PASS** |
| **`V3_bal_11g` ★** | **v3 `FNT-i8` (`2.559b`)** | `14.290 GB` | `8.2822` | `0.17727` (`−40.5%` vs `B_safe`) | `84.06%` | `98.24%` | `12` (`0.84%`) | Compact (`>0.12`) |
| `W4_max_v2` | v2 `TILE32` (`4.283b`) | `21.234 GB` | **`8.0711`** | `0.06486` (`−4.3%` vs v1) | `89.67%` | `99.51%` | `7` (`0.49%`) | **PASS** |
| `A_iq_v2` | v2 `TILE32` (`3.268b`) | `16.790 GB` | `8.2760` | `0.14100` (`−11.8%` vs v1) | `85.67%` | `98.41%` | `17` (`1.18%`) | `FAIL (>0.12)` |
| `W4_max` | v1 `TILE32` (`4.283b`) | `21.143 GB` | `8.1490` | `0.06774` | `90.48%` | `99.41%` | `5` (`0.35%`) | **PASS** |

---

## Separate-Tree `O(n log n)` Scaling Verification (Archived in [`docs/ARCHIVE_MANIFEST_V5.md`](docs/ARCHIVE_MANIFEST_V5.md))

Linking real unmodified C11 runtime code against real artifacts (`tokenizer.q4t`, `expert_freq_40x256.q4p`, `W4_max.q4rm`), mirrored interleaved 9-trial medians from `1x → 2x → 4x → 8x` with GNU `ld --wrap` heap profiling (historical standalone `bench_scaling/` harness archived for `v5.0` — see [`docs/ARCHIVE_MANIFEST_V5.md`](docs/ARCHIVE_MANIFEST_V5.md)):

- **Post-fix verification (`17 PASS / 1 WARN / 5 cache-hierarchy FAIL` — ZERO quadratic bugs remaining!):**
  - `B6c_prefix_load_growM_miss` (`4K→32K`, `M=4..32` full misses): **`53.19×` (`p=1.91`, `5.43 ms`) → `8.23×` (`p=1.01`, `0.346 ms` — `15.7×` faster, `PASS`)** via single ascending streaming SHA-256 pass (`src/prefix_cache.c`).
  - `B7b_qsa_topk_score_sort_1m` (`1M` ctx): **`7.97×` (`p=1.00`, `80.21 ms`, `mem=1.00×`, `PASS`)** — eliminated `2.00 MiB/tok` `malloc` via reused `4,128 B` fixed-516 min-heap (`dsp/qsa_attn.c`).
  - `B7c_qsa_topk_qsort_ties_1m` (`50%` ReLU `0.0f` ties): **`9.59×` (`17.46 ms`) → `3.85×` (`p=0.62`, `0.292 ms` — `59.8×` faster, `514/514` bit-exact, `PASS`)**.

---

## Repository Map

| Path | Description |
| :--- | :--- |
| [**`REPRODUCE.md`**](REPRODUCE.md) | Complete copy-paste external reproducibility handbook: Hexagon DSP ELFs, Play JNI `.so`s + CLIs, ASan/Fuzz/CBMC/ledger/4-repo gates, `hw_quant/` model packing, and live SM8850 benchmarks |
| [**`TRUST.md`**](TRUST.md) | Transparent verification boundary & trust model: mechanically verified build + `CBMC 6.6.0` + Clang `21.1.8` Static Analyzer + `ASan`/`UBSan`/fuzz gates vs. oracle-tested parity vs. explicit platform TCB |
| [**`BUGS_AND_SILICON_ERRATA.md`**](BUGS_AND_SILICON_ERRATA.md) | Complete catalog of all Hexagon `v85`/`v81`/`v79` ISA/silicon errata, Android 16 FastRPC traps, parity bugs, scaling defects & negative results |
| [`include/`](include/) | Strict C11 (`<stdint.h>` only) cross-ABI headers: `q4_format.h`, `q4_img_format.h`, `q4_agent_pool.h`, `q4_audio_format.h`, `q4_vision.h`, & `q4_ipc.h` (`52,096 B` cacheline-disjoint ring + 40-bit VA + `128 KiB` `Q4_RGN_IO_CTRL`) |
| [`dsp/`](dsp/) | Bare-metal Hexagon `v85`, `v81` & `v79` LLM cDSP engine (`C11` + `dsp/asm/*.S`: `hmx_gemm_v81.S`, `hvx_dequant_iq.S`, `hvx_elem_v81.S`, `hvx_fitq_v81.S`, `hvx_lmhead_w2_v81.S`, `0 DT_NEEDED`) |
| [`dsp_img/`](dsp_img/) | Bare-metal Hexagon `v85`, `v81` & `v79` Image cDSP engine (`img_attn.c`, `img_gemm.c`, `img_hmx_crouton_v2.c`, `q4_img_dsp_main.c`, `dsp_img/asm/hvx_img_ops_v81.S`, `0 DT_NEEDED`) |
| [`src/`](src/) | ARM64 Android/Termux LLM host runtime, coalesced preload `DMA_BUF_IOCTL_SYNC`, `--lm-head-w2` & `--dflash2` loaders, `FR-Spec` `.q4vp`, `RBA` / `HorizonKV` / `Q4AE` AEAD, Vulkan `vk_pb_*` shaders & Play-compliant `16 KB` JNI (`libharmony_engine.so`, `q4-npu`) |
| [`src_img/`](src_img/) | ARM64 Image Studio host runtime & Adreno OpenCL VAE/DiT/Text-Encoder (`q4-img`, `libharmony_image_engine.so`, `FLUX.2-klein-4B` `ET_N/2` + `FLUX.2-small-decoder` + pure-C11 `TAEF2` + `QuickSRNetLarge 4×`) |
| [`src_ocr/`](src_ocr/) | Bare-metal ARM64 `I8MM`/`SDOT` Waraqa Arabic OCR & pure-C11 Searchable PDF 1.4 engine (`libharmony_ocr_engine.so`, `q4-ocr`, `src_ocr/asm/ocr_gemm_aarch64.S`, HW ARMv8-A `SHA-256`, HarfBuzz `F=2`, `0.00%` CER) |
| [`src_audio/`](src_audio/) | Bare-metal ARM64 `I8MM`/`SDOT` Full-Duplex Bilingual Voice & AV-Video engine (`libharmony_audio_engine.so`, `libharmony_av_video_engine.so`, `q4-audio`, `q4-av-video`, `Cohere Transcribe 2.0 Nano`, optional BYOM `TinyASR`, `Smart Turn v3.2`, `FaceDetector-small` + `CED-Tiny` + `CAM++` + `LR-ASD`) |
| [`scripts/`](scripts/) | Termux installation and launch helpers (`termux_install_harmony.sh`, `termux_launch.sh`) |
| [`hw_quant/`](hw_quant/) | Co-designed `FITQ 2.0.7` (`v7/`), `Q4E2` (`engram/`), `Q4IM` (`image/`), `Q4OCR001` (`ocr/`), `Q4AU` (`audio/`), & `video/` packers (historical `v3..v6`, `dflash2_v5`, `probe/`, `bench_scaling/`, `web/` archived in [`docs/ARCHIVE_MANIFEST_V5.md`](docs/ARCHIVE_MANIFEST_V5.md)) |
| [`tools/`](tools/) | Lossless GGML/HF/FITQ/p12/DFlash-2/Swift-overlay packers, Tier-2 `v75`/`v73` HVX splitter (`split_hvx_dual_shift.py`), eval harness (`eval_harmony_suite.py`), zero-dep RSI SDK (`harmony_rsi.py`), fast multi-stream pusher (`q4_fastpush.py` / `q4_fastrecv.c`), and contention-aware benchmark normalizer (`q4_bench_norm.py`) |
| [`tests/`](tests/) | Automated certification gate ([`run_v30_release_gate.py`](tests/run_v30_release_gate.py)), `CBMC 6.6.0` + Clang Static Analyzer gate ([`run_static_analysis_gate.sh`](tests/run_static_analysis_gate.sh)), `ASan`/`UBSan` + fuzz gate ([`run_asan_ubsan_gate.sh`](tests/run_asan_ubsan_gate.sh), [`fuzz/fuzz_containers_and_http.c`](tests/fuzz/fuzz_containers_and_http.c)), 4-repo truth verifier ([`verify_cross_repo_truth.py`](tests/verify_cross_repo_truth.py)), benchmark ledger checker ([`check_numbers_ledger.py`](tests/check_numbers_ledger.py)), static ELF/VLIW hazard auditor ([`check_asm.py`](tests/check_asm.py)), container verifier ([`q4_format_verifier.py`](tests/q4_format_verifier.py)), & live benchmark reports ([`tests/BENCHMARK_REPORT.md`](tests/BENCHMARK_REPORT.md)) |
| [`docs/`](docs/) | [`ARCHIVE_MANIFEST_V5.md`](docs/ARCHIVE_MANIFEST_V5.md), [`AUDIO_VOICE_ARCHITECTURE.md`](docs/AUDIO_VOICE_ARCHITECTURE.md), [`PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md`](docs/PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md), [`UNIVERSAL_MCP_ARCHITECTURE.md`](docs/UNIVERSAL_MCP_ARCHITECTURE.md), [`PARALLEL_MULTI_AGENT_ABI.md`](docs/PARALLEL_MULTI_AGENT_ABI.md), [`TIER1_ALL_DEVICES.md`](docs/TIER1_ALL_DEVICES.md), [`SUPPORTED_DEVICES_MATRIX.md`](docs/SUPPORTED_DEVICES_MATRIX.md), [`QWEN4_MATH_SPEC.md`](docs/QWEN4_MATH_SPEC.md), [`HEXAGON_V81_HMX_NOTES.md`](docs/HEXAGON_V81_HMX_NOTES.md), [`PACK_FORMAT_SPEC.md`](docs/PACK_FORMAT_SPEC.md), [`NO_GO_GRAVEYARD.md`](docs/NO_GO_GRAVEYARD.md), [`SCORECARD.md`](docs/SCORECARD.md), [`docs/hf_release/`](docs/hf_release/) |
| **`docs/research/`** | Deep-research surveys (~850+ KiB): Apple MLX/ANE, AMD Strix XDNA2, Mixed-IC UMA, Bare-Metal ASM, Co-Designed Quants, Qwen4 PRs, Android 16 OS, Master Synthesis, `FITQ` vs `EXL3`, Engram HW Quant, Beyond-DDR Decoding |
| [`.agents/skills/inference-optimisation/`](.agents/skills/inference-optimisation/) | Patched **MIT** `sybil-solutions/inference-optimisation-skill` (7 upstream PR fixes + SM8850 `ceiling.py` JSON configs) |

*(Looking for the Jetpack Compose Android 16 app? See [**`midhatn/harmony-android`**](https://github.com/midhatn/harmony-android). Looking for the desktop/server MCP companion? See [**`midhatn/harmony_mcp`**](https://github.com/midhatn/harmony_mcp).)*

---

## Quickstart (Build, Verify & Run)

For the full copy-paste reproduction handbook (including `hw_quant/` model packing from upstream Hugging Face checkpoints and CLI benchmark invocations), see [**`REPRODUCE.md`**](REPRODUCE.md).

### 1. Build & Verify All `v5.0.0` Artifacts (`6` DSP ELFs + `5` Play JNI `.so`s + `5` CLIs)
Requires Qualcomm Hexagon SDK `6.7.0.0` (`HEXAGON_Tools 21.0.04`) and Android NDK `r29` via `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`:

```bash
# 1) Build all 6 bare-metal Hexagon DSP skeletons (LLM v81/v79/v85 + Image v81/v79/v85, 0 DT_NEEDED)
#    and all 5 Play-compliant 16 KB ARM64 JNI libs + 5 standalone ARM64 CLIs inside Docker
docker run --rm -v "$PWD:/work" ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash -c '
  set -euo pipefail
  for arch in v81 v79 v85; do HEXAGON_ARCH=$arch bash /work/dsp/build_dsp.sh all; done
  for arch in v81 v79 v85; do HEXAGON_ARCH=$arch bash /work/dsp_img/build_img_dsp.sh all; done
  for mode in android-jni android; do
    bash /work/src/build_host.sh "$mode"
    bash /work/src_img/build_img_host.sh "$mode"
    bash /work/src_ocr/build_ocr_host.sh "$mode"
    bash /work/src_audio/build_audio.sh "$mode"
  done
  bash /work/src_audio/build_audio.sh av-video-jni
'

# 2) Run automated release certification gate, CBMC/CSA formal proofs, ledger & 4-repo truth check
python3 -B tests/run_v30_release_gate.py --fuzz-iters 2000
bash tests/run_static_analysis_gate.sh
python3 -B tests/check_numbers_ledger.py
python3 -B tests/verify_cross_repo_truth.py --live --check-urls
```

### 2. Run on a Tier-1 Snapdragon Flagship (`SM8850`, Android 16)
Push `src/build/q4-npu`, `dsp/build/libq4_dsp_skel.so`, and packed `v5.0.0` weights from [**`MidhatN/Harmony-v5`**](https://huggingface.co/MidhatN/Harmony-v5) (`Qwen4-35B-A3B-Harmony-V50-2.02bpw.q4rm`, `lm_head_2bit_fwht128_v50.q4sc`, `engram_page4k_q4.q4e2`, `dflash2_harmony_v50_ar_w4q8.q4d`, `tokenizer.q4t`) to `/data/local/tmp/q4/` (avoid `/sdcard` FUSE for `O_DIRECT`):

```bash
export ADSP_LIBRARY_PATH="/data/local/tmp/q4;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp"
export LD_LIBRARY_PATH="/vendor/lib64:/data/local/tmp/q4"

# CLI decode with V5.0 2.02 bpw FITQ 2.0.7 + C2A W2 LM-head + Arabic-enriched DFlash-2
./q4-npu \
  --model Qwen4-35B-A3B-Harmony-V50-2.02bpw.q4rm \
  --lm-head-w2 lm_head_2bit_fwht128_v50.q4sc \
  --engram engram_page4k_q4.q4e2 \
  --dflash2 dflash2_harmony_v50_ar_w4q8.q4d \
  --tokenizer tokenizer.q4t \
  --tier2-mode dma40 \
  --kv-fmt auto \
  --spec dflash2 \
  --think low \
  --prompt "Explain why Snapdragon SM8850 exhibits bandwidth inversion vs desktop UMA SoCs."

# Local offline mobile SSE Web UI & OpenAI-compatible API (http://127.0.0.1:8080)
./q4-npu \
  --model Qwen4-35B-A3B-Harmony-V50-2.02bpw.q4rm \
  --lm-head-w2 lm_head_2bit_fwht128_v50.q4sc \
  --engram engram_page4k_q4.q4e2 \
  --dflash2 dflash2_harmony_v50_ar_w4q8.q4d \
  --tokenizer tokenizer.q4t \
  --tier2-mode dma40 --kv-fmt auto --spec auto \
  --serve --host 127.0.0.1 --port 8080
```

For the native Android 12–16 Jetpack Compose UI (**Harmony: Offline Private AI**, published on Google Play & GitHub Releases), clone [**`midhatn/harmony-android`**](https://github.com/midhatn/harmony-android) — it consumes all `5` ARM64 Play JNI libraries (`libharmony_{engine,image_engine,ocr_engine,audio_engine,av_video_engine}.so`) and all `6` Hexagon `v85`/`v81`/`v79` DSP skeletons pinned by SHA-256 in `ENGINE_VERSION.json` (see [`TRUST.md`](TRUST.md) for the complete frozen JNI contract).

### 3. Roofline Calculator
```bash
# Smoke-test SM8850 roofline ceiling calculator
python3 .agents/skills/inference-optimisation/scripts/ceiling.py \
  .agents/skills/inference-optimisation/examples/ceiling-sm8850-w4max.json
```

---

## Research & References

All engine runtime kernels and quantization toolchains are clean-room **Apache-2.0** implementations (except the patched MIT roofline skill in `.agents/skills/inference-optimisation/`), citing the foundational papers, codecs, and reference systems used by `midhatn/harmony-hexagon-v81`:

- **Quantization, Distillation & Bit-Packing:**
  - **FITQ 2.0 (`Morrowmake/fitq`):** [`https://github.com/Morrowmake/fitq`](https://github.com/Morrowmake/fitq) (commit `06529180b5362799fbd9252a6b619152e55c26aa`, `Apache-2.0` code & CUDA encoders / `CC-BY-4.0` `FORMAT.md`; upstream `NOTICE` acknowledges `mattbelli/ds41-flash-3x80gb`) — foundational quantization codec and `FORMAT.md v2.0.7` specification powering Harmony's Hexagon `v85`/`v81`/`v79` `FITQ 2.0` kernels and `hw_quant/v7/` toolchain.
  - **Millie 2:** Ben Krause (*LLMs For All*), *Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context*, `arXiv:2611.41874` (2026) — fixed-code log-parameterized shared-scale recovery distillation (`hw_quant/v7/`) and Eq. 4 long-context RBA (`>=64K`) gating (`src/`).
  - **GPTQ:** Elias Frantar et al., ICLR 2023, `arXiv:2210.17323` — Hessian-guided post-training quantization baseline.
  - **QuIP# & QuaRot:** Fast Walsh-Hadamard incoherence processing (`QuIP#`, `arXiv:2402.04396`; `QuaRot`, `arXiv:2404.00456`) and **Flash-Hadamard** ([`https://github.com/latrixlabs/flash-hadamard`](https://github.com/latrixlabs/flash-hadamard), `Apache-2.0`) for `FWHT-128`/`512` `down_proj` outlier flattening.
  - **exl3-fast-quant** (`MiaAI-Lab/exl3-fast-quant`, `MIT`) — closed-form post-LDLQ row-scale refit; **hexengine** (`abdelkareemkobo/hexengine`, `MIT`) — 2-bit `FWHT-128` nibble-LUT LM-head shortlist inspiration; **voltasm** ([`https://github.com/midhatn/voltasm`](https://github.com/midhatn/voltasm)) — Diamond bitplane layout, FP16 magic-bias unpacking, and subnormal exponent-bias auditing.
- **Speculative Decoding & Vocabulary Shortlists:**
  - **DFlash:** Jian Chen, Yesheng Liang, Zhijian Liu (UC San Diego / Z Lab), *DFlash: Block Diffusion for Flash Speculative Decoding*, `arXiv:2602.06036` (2026) — block-diffusion parallel speculative decoding architecture powering Harmony's Hexagon `DFlash-2` drafter (`dsp/`, `src/`, `hw_quant/v7/`).
  - **FR-Spec:** *FR-Spec: Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling*, `arXiv:2502.14856` ([`https://github.com/thunlp/FR-Spec`](https://github.com/thunlp/FR-Spec)) — frequency-ranked `65,536`-token vocabulary shortlist permutation (`.q4vp`) for speculative LM-head verification.
  - **WiSE-FT:** Mitchell Wortsman, Gabriel Ilharco, Ludwig Schmidt et al., *Robust Fine-Tuning of Zero-Shot Models*, `arXiv:2109.01903` ([`https://github.com/mlfoundations/wise-ft`](https://github.com/mlfoundations/wise-ft)) — weight-space ensembling for `DFlash-2` drafter Pareto blending (`hw_quant/v7/`).
  - **SuffixDecoding / FreeLong / DraftBridge** — zero-malloc arena suffix decoding, `128K` adaptive-stride anchor indexing, and neural-suffix draft merging; **NVIDIA/Model-Optimizer** (`Apache-2.0`) — fail-closed `DFlash-2` tap-layer-ID validation inspiration.
- **Hexagon NPU, KV Cache, Thermal Isolation & Runtime Systems (clean-room inspiration, zero vendored code):**
  - **NDGuard:** Shubham Gupta, Gagan Adithya Reddy, Aarav Muni, Pranav Gangwal, Aryama V Murthy, Priyesh Shukla, *NDGuard: Detecting and Fixing LLM Inference Nondeterminism on Edge NPUs*, `arXiv:2612.40881` (2026), [`https://github.com/Shub-amG-upta/ndguard`](https://github.com/Shub-amG-upta/ndguard) (`MIT`) — Hexagon NPU thermal/contention isolation and single-model HMX repeatability verification.
  - **MobiInfer** (`IPADS-SAI/MobiInfer`) — adaptive `SpecMD` (Least-Stale) speculative decoding, fused `BLOCK_PICK`, HVX `vgather`/top-K, `v85` `12 MiB` VTCM bootstrap, `check_asm.py` ELF guards, and `8 GB` UFS `O_DIRECT` per-layer floors.
  - **HorizonKV** (`ashhart/HKV`, `MIT`) — staggered KV refresh, layerwise L4 spill, SBOX pruning, active `<think>` GC, `AES-256-GCM` AEAD + `0 ms` crypto-shred, append-only `.q4state` delta log, and zero-read-amp prefill.
  - **IRIDIS** — mobile off-Prime thermal affinity re-pinning with `RLIMIT_NICE`/`CAP_SYS_NICE` guard, NDK `--gc-sections`/`--icf=safe`, and Adreno `clSetPerfHintQCOM` thermal step-down.
  - **ik_llama.cpp** (`MIT`) & **llama.cpp** (`ggml-org/llama.cpp`, `MIT`) — sparse top-p/min-p sampling, `DFlash-2` sparse verify, `W8A8` DDR 2D tile cost model, `8 GB` UFS zero-I/O harvest, and strict HTTP/JSON special-token boundary hardening.
  - **MNN** (`alibaba/MNN`, `Apache-2.0`) — indirect `vmem`/`vmemu` live-`qf32` ELF hazard checks (`check_asm.py`), speculative budget guards, and ARM64 host math; **LiteRT-LM** (`google-ai-edge/LiteRT-LM`, `Apache-2.0`) — fail-closed checkpoint/rollback and state corruption guards.
  - **SGLang** (`sgl-project/sglang`, `Apache-2.0`) — closed-`</think>` trailing-turn detection for speculative/grammar alignment; **whisper.cpp** (`ggml-org/whisper.cpp`, `MIT`) — fail-closed non-finite/out-of-range audio metadata & CLI guards; **NexaAI** (`Apache-2.0`) — strict OpenAI/Anthropic HTTP parameter & `output_config.effort` parsing; **nuqta-ocr** (`Apache-2.0`) — native C11 Uthmani-to-Modern-Imla'i rasm-level parity (`normalize_uthmani=false` default preserving 100% verbatim Sacred Quran text).
  - **Roofline & Benchmarking Skill:** [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (`MIT`, preserved verbatim in `.agents/skills/inference-optimisation/`).
- **Supported Upstream Model Architectures:** `Qwen/Qwen4-35B-A3B` & `Qwen/Qwen3-4B`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `OceanZ/Qwen4-35B-A3B-DFlash2`, `ukisai/Swift-Qwen4-35B-A3B`, `unsloth/Qwen4-35B-A3B-GGUF` (calibration imatrix), `CohereLabs/cohere-transcribe-2.0-nano` & `cohere-transcribe-2.0`, `TelegramMessenger/TinyASR` (`dkaraush/tinyasr`), `pipecat-ai/smart-turn-v3`, `ieasybooks/waraqa` & `Manny8777/waraqa-turath-h96`, `Tanzil` canonical Hafs Quran DB (`CC BY 3.0`), `black-forest-labs/FLUX.2-klein-4B` & `FLUX.2-small-decoder`, `FireRedTeam/FireRed-Image-Edit-1.1`, `madebyollin/taef2`, Qualcomm AI Hub `QuickSRNetLarge` (`quic/aimet-model-zoo`), `mispeech/ced-tiny`, ModelScope `3D-Speaker CAM++`, `metrika-labs/FaceDetector-small`, and `Junhua-Liao/LR-ASD` (see [`NOTICE`](NOTICE) for full provenance and licenses). *(Android client UI dependencies are maintained in `midhatn/harmony-android/NOTICE` and packaged model hub provenance in `MidhatN/Harmony-v5/NOTICE`.)*

---

## Community Acknowledgments

Harmony thanks [**Hashem Alamoudi (`@abualhesh`)**](https://github.com/abualhesh), Harmony's founding community security, concurrency, DSP, JNI, and quantization auditor, whose deep audits across **61 closed community audit issues** (**32** in `harmony-hexagon-v81`, including the P0 Tier-2 FITQ fix `#205`, Gate-Zero audits `#294`–`#305`, and Round-2 audits `#325`–`#328`, plus **29** in `harmony-android`, including Gate-Zero audits `#198`–`#211` and Round-2 audits `#223`, `#225`, and `#226`) dramatically strengthened the safety, correctness, and real-device reliability of the entire Harmony ecosystem. See [**`CONTRIBUTORS.md`**](CONTRIBUTORS.md) for the full contributor roll and issue ledger.

---

## Licensing & Attribution

- **Harmony Engine, Quantization Scripts, Probes, Specs & Research:** [Apache License 2.0](LICENSE) — see [NOTICE](NOTICE) for full attributions and clean-room boundaries.
- **`.agents/skills/inference-optimisation/`:** Patched derivative of [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) under the **MIT License** (verbatim license preserved inside that directory and attributed in [`NOTICE`](NOTICE)).
- **Upstream Model Weights (not stored in this repo):** `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen3-4B`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `OceanZ/Qwen4-35B-A3B-DFlash2`, `CohereLabs/cohere-transcribe-2.0-nano`, `CohereLabs/cohere-transcribe-2.0`, `TelegramMessenger/TinyASR` (`dkaraush/tinyasr`), `ieasybooks/waraqa`, `Manny8777/waraqa-turath-h96`, `black-forest-labs/FLUX.2-klein-4B`, `black-forest-labs/FLUX.2-small-decoder`, `mispeech/ced-tiny`, `ModelScope 3D-Speaker CAM++`, and `metrika-labs/FaceDetector-small` remain subject to **Apache-2.0**; `pipecat-ai/smart-turn-v3` remains subject to **BSD-2-Clause**; `Qualcomm AI Hub QuickSRNetLarge` (`quic/aimet-model-zoo`, DIV2K) remains subject to **BSD-3-Clause**; `Tanzil` canonical Hafs Quran text remains subject to **CC BY 3.0** (100% verbatim); `madebyollin/taef2` and `Junhua-Liao/LR-ASD` remain subject to the **MIT License**; and `Morrowmake/fitq` code is **Apache-2.0** (`FORMAT.md` `CC-BY-4.0`). See [`NOTICE`](NOTICE) for full attributions.
- All code in this repository is strictly free of GPL/AGPL/LGPL, BUSL-1.1, OOML v1.0, CC-BY-NC, and proprietary third-party code (see license blocklist in [`CONTRIBUTING.md`](CONTRIBUTING.md) §6).
