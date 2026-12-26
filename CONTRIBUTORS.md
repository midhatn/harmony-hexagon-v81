<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Contributors

Harmony is built by contributors who hold bare-metal mobile AI to rigorous standards of security, memory safety, concurrency correctness, and numerical truth.

---

## Founding Community Security, Concurrency, DSP, JNI & Quantization Auditor

### Hashem Alamoudi ([`@abualhesh`](https://github.com/abualhesh))

Harmony gratefully honors **Hashem Alamoudi (`@abualhesh`)** as the project's founding community auditor across **28 community issues** spanning both the bare-metal Hexagon/ARM64 engine (**16 issues** in [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81)) and the Android 16 client (**12 issues** in [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android)).

His deep, methodical security, concurrency, ILP32/DSP, JNI/CheckJNI, quantization, and live-device audits uncovered and drove resolution of critical native and application-layer defects — including the **P0 Tier-2 FITQ live 25x slowdown/correctness defect (`#205`)**, ILP32 VTCM/heap overflows, JNI reference/OOM guards, CDSP preemption & lock-ordering hazards, fail-open SHA-256 bypasses, LAN MCP authentication & SSRF protections, Arabic ReDoS/RTL hardening, and real-device stability fixes.

#### `midhatn/harmony-hexagon-v81` (16 Issues)

| Issue | Scope & Impact |
| :--- | :--- |
| [`#170`](https://github.com/midhatn/harmony-hexagon-v81/issues/170) | Orphan `.q4sc` handling during W2 LM-head auto-discovery, fallback retry, and `q4_engine_open` error surfacing |
| [`#171`](https://github.com/midhatn/harmony-hexagon-v81/issues/171) | App-private verified-pack stamp cache eliminating `>5 s` SHA-256 re-hash on Live Voice reopen |
| [`#172`](https://github.com/midhatn/harmony-hexagon-v81/issues/172) | Clean `hexagon-v85` backend reporting and Android JNI open/init failure logging |
| [`#173`](https://github.com/midhatn/harmony-hexagon-v81/issues/173) | Lock ordering on `/shrink` + `/reclaim`, `poll()` FD `>1024` safety, SM8750 `v79` vision pre-check, and SMMU refcount fixes |
| [`#174`](https://github.com/midhatn/harmony-hexagon-v81/issues/174) | Ming TE buffer flush before fallback, router OOM/bounds guards, and JNI OOM + DSP path latch |
| [`#175`](https://github.com/midhatn/harmony-hexagon-v81/issues/175) | Refcounted JNI handle registries, thread-safe TTS/Reflex locks, sticky close guard, bounds checks, and OCR `v85`/`v79` DSP probing |
| [`#181`](https://github.com/midhatn/harmony-hexagon-v81/issues/181) | BUG-6 `+-Inf` KV dequant / HMX NaN poisoning prevention, HVX GDN NaN masking, pipeline external abort handling, and converter SQNR/kurtosis fixes |
| [`#189`](https://github.com/midhatn/harmony-hexagon-v81/issues/189) | Deep audit: non-atomic `double_block` preemption, VTCM yield desync, CDSP idle-watcher busy-spin, and ILP32 `vision_vit` `size_t` overflow |
| [`#197`](https://github.com/midhatn/harmony-hexagon-v81/issues/197) | Deep audit: `mtp.layers.0` -> trunk layer 0 `.q4rm` corruption, `BilingualKLFlipGuard` NaN rollback poisoning, and transposed expert backprop gradient |
| [`#200`](https://github.com/midhatn/harmony-hexagon-v81/issues/200) | Deep audit: ILP32 FITQ2 heap overflow, `out_signs` truncation, `q4_linear_fitq2` wraparound, Q4VLOCR SHA-256 bypass, ASR `size_t` overflows, Reflex scratch aliasing, and JNI CheckJNI aborts |
| [**`#205` (P0)**](https://github.com/midhatn/harmony-hexagon-v81/issues/205) | **P0 Tier-2 FITQ live 25x slowdown/gibberish fix** + 9 CRITICAL/HIGH native bugs (`expert_cache` / `http_server` UAFs, `spec_decode` DFlash2 holes, integer overflows) |
| [`#206`](https://github.com/midhatn/harmony-hexagon-v81/issues/206) | Deep audit: CDSP Hypervisor & Audio HMX bugs (ILP32 VTCM/weight overflows, host barge-in priority inversion, DSP sticky preempt livelock, wake vote leak) |
| [`#209`](https://github.com/midhatn/harmony-hexagon-v81/issues/209) | Deep audit: Q4VLOCR CLI/JNI security & stability bugs (fail-open SHA-256 bypass, ART CheckJNI OOM `SIGABRT`, FIFO hang/symlink bypass, Mushaf strip JSON drop, ViT/LLM OOM bombs) |
| [`#212`](https://github.com/midhatn/harmony-hexagon-v81/issues/212) | Deep audit: `EngramAsync` slot leak & UTF-8 truncation, Tajweed canonical Tatweel/Saktah/Ayah/Jalalah/`u16` wrap, audio CheckJNI OOM, and SILMA heap overflow |
| [`#214`](https://github.com/midhatn/harmony-hexagon-v81/issues/214) | Deep audit across `salient_kv`, `notes_mem`, and `dsp` (19 CRITICAL/HIGH bugs: OOB reads, journal corruption, CDSP LPM PD-kill deadlock) |
| [`#215`](https://github.com/midhatn/harmony-hexagon-v81/issues/215) | Deep audit across `img` / `dsp_img` (8 CRITICAL/HIGH bugs: cancel/preempt brick, HVX OOB/scale guards, OpenCL NaN audit, `TokCache`) |

#### `midhatn/harmony-android` (12 Issues)

| Issue | Scope & Impact |
| :--- | :--- |
| [`#149`](https://github.com/midhatn/harmony-android/issues/149) | JSON-array `.q4sc.json` manifests, `Q4_LM_HEAD_W2=0` fallback, and startup error surfacing |
| [`#150`](https://github.com/midhatn/harmony-android/issues/150) | Lowering Ming-Image-0.2-Design streaming RAM admission gate for 12 GB phones |
| [`#151`](https://github.com/midhatn/harmony-android/issues/151) | Moving `triggerFullDuplexManualOverride` off Main thread, W2 LM-Head card switch/copy, Arabic RTL & landscape padding |
| [`#154`](https://github.com/midhatn/harmony-android/issues/154) | `:image_gen`/`Qwen4` lifecycle race prevention, Waraqa HMX VTCM release, `DspSkelExtractor` & Reflex/Voice thread safety |
| [`#155`](https://github.com/midhatn/harmony-android/issues/155) | OOXML XLSX bounds/sparse formulas/UTF-16 XXE/ZIP ratio hardening, 3-pack companion progress, V7 W2 pairing & manifest subdir paths |
| [`#156`](https://github.com/midhatn/harmony-android/issues/156) | AGP 8.x startup-prof DEX layout, `StreamingTokenCoalescer` serialization, UsageUpdate/abort/Markdown/WAL/Keystore/SAF/hydration fixes |
| [`#158`](https://github.com/midhatn/harmony-android/issues/158) | Deep audit & live Arabic/Model test: P0 `Q4DY` DFly2 rejection, `prompt_architect` timeouts, Android 17 LiveVoice nav-bar overlap, Arabic RTL, and 8 Download/Cache fixes |
| [`#159`](https://github.com/midhatn/harmony-android/issues/159) | Deep audit: 15 Security, MCP, WebView CUA, Android 17 Local Network, CreativeStudio, CrossDevice & Office Engine bugs |
| [`#160`](https://github.com/midhatn/harmony-android/issues/160) | Deep audit: 8 GB `v3.0.1` OOM unlock, Incognito leaks in async Send/Attach, `onTrimMemory`/`onStop` Send abort, AudioTrack speed bug, and Arabic Settings localization |
| [`#163`](https://github.com/midhatn/harmony-android/issues/163) | Deep audit: 10 CRITICAL/HIGH Android security & reliability bugs (LAN `/mcp` auth bypass, AppFunctions IPC consent bypass, MCP approval clickjacking, PNG bomb OOM, octal IPv4 SSRF, Incognito leaks, cancelled-think corruption, Arabic RTL/ETA) |
| [`#164`](https://github.com/midhatn/harmony-android/issues/164) | Deep audit: CRITICAL `O(N^2)` Arabic poetry ReDoS (Main-Thread ANR), `verify_arabic_meter` unbounded DoS & exposure bypass, and `LiveVoiceDialog` 3-button nav-bar clipping |
| [`#165`](https://github.com/midhatn/harmony-android/issues/165) | Deep audit: 7 CRITICAL/HIGH bugs (LAN `/mcp` unauthenticated bind & key lockout, stale reconfigure/handoff race, HTML5 comment CSP bypass, `LiveCanvasSheet` WebView/RTL, `SafeAndroidIntents` JSON null) |

---

## How to Contribute

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md) for guidelines on reporting security or correctness bugs, opening pull requests, running the verification gates, and maintaining Apache-2.0 provenance hygiene.
