<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Contributors

Harmony is built by contributors who hold bare-metal mobile AI to rigorous standards of security, memory safety, concurrency correctness, and numerical truth.

---

## Founding Community Security, Concurrency, DSP, JNI & Quantization Auditor

### Hashem Alamoudi ([`@abualhesh`](https://github.com/abualhesh))

Harmony gratefully honors **Hashem Alamoudi (`@abualhesh`)** as the project's founding community auditor across **61 closed community audit issues** spanning both the bare-metal Hexagon/ARM64 engine (**32 issues** in [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81)) and the Android 16 client (**29 issues** in [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android)).

His deep, methodical security, concurrency, ILP32/DSP, JNI/CheckJNI, quantization, and live-device audits uncovered and drove resolution of critical native and application-layer defects — including the **P0 Tier-2 FITQ live 25x slowdown/correctness defect (`#205`)**, P0 Hexagon VTCM 4 MiB TLB crossings & `dcinva`/`syncht` hazards (`#303`), P0 8 GB `W=1024` OOB `q4_dcache_flush_inv` CDSP crash (`#325`), P0 FLUX.2 VAE/OCR/AV-Video heap overflows (`#301`, `#302`, `#305`), wired KV-AEAD crypto-shred & prefix-cache hardening (`#326`–`#328`), ILP32 VTCM/heap overflows, JNI reference/OOM guards, CDSP preemption & lock-ordering hazards, fail-open SHA-256 bypasses, LAN MCP TOFU/authentication & SSRF protections, Arabic ReDoS/RTL/BiDi hardening, and real-device Android 16/17 stability fixes.

#### `midhatn/harmony-hexagon-v81` (32 Issues)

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
| [`#294`](https://github.com/midhatn/harmony-hexagon-v81/issues/294) | Replace banned `NG-ISA-01` `Q6_Vsf_vsub_VsfVsf` & clamp `NaN`/`<0` in HVX QSA/TQ softmax |
| [`#295`](https://github.com/midhatn/harmony-hexagon-v81/issues/295) | Keep FITQ2 MoE User-DMA prefetch on `wid == 0` (per-thread DMA ownership violation) |
| [`#296`](https://github.com/midhatn/harmony-hexagon-v81/issues/296) | Wait async HMX before returning on barrier error (stack UAF) & propagate `bar.err_code` |
| [`#297`](https://github.com/midhatn/harmony-hexagon-v81/issues/297) | Fix 3 sink-preserving DFlash2 KV ring bugs (`.q4pc` tag/stride corruption, legacy rewind, prefill sinks) |
| [`#298`](https://github.com/midhatn/harmony-hexagon-v81/issues/298) | Fix 4 `q4_av_video_jni.c` bugs, 6 `q4_engram_hotpin.c` bounds/TOCTOU/LFS bugs & legacy V8 TID collision |
| [`#299`](https://github.com/midhatn/harmony-hexagon-v81/issues/299) | Fix Coupled Gumbel raw `base_seed` drop, WB cacheline dirty clobbers, stale PLE mailbox ack & SMMU quarantine map/refcount leaks |
| [`#300`](https://github.com/midhatn/harmony-hexagon-v81/issues/300) | Fix Q4AL `uint32` wrap OOB, shared agent-slot races, ADPF lock mismatch, `tool_call` cubic DoS, `/api/prewarm` JSON injection & file-open hardening |
| [`#301`](https://github.com/midhatn/harmony-hexagon-v81/issues/301) | Fix 2 P0 `.q4ocr` heap overflows (`pad_right` wrap, Q8 shape/K mismatch), P1 `.q4rf` SHA-256 bypass, prefill wrap, rotate UB & audio resampler overflows |
| [`#302`](https://github.com/midhatn/harmony-hexagon-v81/issues/302) | Fix P0 FLUX.2 VAE `vae_bn_channels` over-read, P1 missing `DMA_BUF_IOCTL_SYNC` on TE/DiT/scratch, ILP32 DSP dcache overflow, VAE alloc wrap, PNG tmp race & OOM |
| [`#303`](https://github.com/midhatn/harmony-hexagon-v81/issues/303) | Fix P0 missing `syncht` after `dcinva` & state-import clobber, P0 HMX 4 MiB TLB crossings in VTCM planner, P1 HVX W2 subnormal FTZ, agent slot unbind leak & barrier/uDMA hazards |
| [`#304`](https://github.com/midhatn/harmony-hexagon-v81/issues/304) | Update `termux_launch.sh` v4.1 asset priority & sidecars, fix `fastrpc-cdsp-secure` doctor check, IPv6 status URL & cmdline API key exposure |
| [`#305`](https://github.com/midhatn/harmony-hexagon-v81/issues/305) | Fix P0 AV-Video heap/ILP32 overflows, `qsort` NaN UB, NULL tensor data & CLI bugs across CAM++, CED-Tiny, Diarize & YuNet/LR-ASD |
| [`#325`](https://github.com/midhatn/harmony-hexagon-v81/issues/325) | Fix P0 8 GB `W=1024` OOB `q4_dcache_flush_inv` past State DMA-BUF slab, `train_dflash2_arabic_onpolicy.py` `cmd_train` bugs, `agent_pool` P0 livelock/priority theft, `overlap_stream` `IN_USE` TOCTOU, Mode-A HMX VTCM guard, `O_NONBLOCK` FIFO-DoS & image math bounds |
| [`#326`](https://github.com/midhatn/harmony-hexagon-v81/issues/326) | Wire live `q4_kv_aead_box_t` + 0 ms crypto-shred across `.q4state`/`.q4pc`/`.q4ks`/4 KiB spill, fix float32 `min_v == max_l` sampler bug, adaptive prefix-cache resave, HKV `R=16` stagger, `pread` SIGBUS immunity & JNI ABI parity verifier gaps |
| [`#327`](https://github.com/midhatn/harmony-hexagon-v81/issues/327) | Fix fused DSP commit-and-draft `B=8` width, ZRA 2x FP32 budget parity, DASC `S=c*U` decay direction, GDN checkpoint `seq_len` mismatch & FreeLong trie rotation preservation |
| [`#328`](https://github.com/midhatn/harmony-hexagon-v81/issues/328) | Fix missing abort `dcache_flush_inv` in `q4_dsp_exec_gemm_precrot`, Supertonic-3 runtime teardown UAF, 35s NPU fallback stall, canvas VAE encode preemption/cancel latch & 32-bit `w_lat*16` wrap |

#### `midhatn/harmony-android` (29 Issues)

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
| [`#198`](https://github.com/midhatn/harmony-android/issues/198) | Fix live metered-Wi-Fi download stall, redirect SSRF, 429 worker race, `.q4ep` manifest drop & UIDT network/`jobId` bugs |
| [`#199`](https://github.com/midhatn/harmony-android/issues/199) | Fix P0 `*.ts.net`/CGNAT blind TOFU TLS downgrade, mDNS/`ts=` hijack, SSE races, IPv6 SSRF, ReDoS & HTML5 CSP |
| [`#200`](https://github.com/midhatn/harmony-android/issues/200) | Fix 6s WakeLock grace drop, stop-fence races, 5 `HardwareLeaseScheduler` bugs, 4K burst OOM, Incognito WAV & DB stall |
| [`#201`](https://github.com/midhatn/harmony-android/issues/201) | Fix `O(N^3)` `ArabicAsrItn` DoS & Tatweel offset, 7 `ArabicTypographyHarmonizer` bugs, BYOM l10n & bare Unix path leak |
| [`#202`](https://github.com/midhatn/harmony-android/issues/202) | Fix `RECONCILE_REQUIRED` defeat, MCP rug-pull bypass, pre-auth CR DoS, WebView CUA DOM/cookie/Incognito leaks & AppFunctions secret/timeout bugs |
| [`#203`](https://github.com/midhatn/harmony-android/issues/203) | Fix 32 MiB simultaneous DOM OOM in `OfficePackageSecurity`, XLSX formula OOM/UNC bypass/Int32 overflow & `HtmlToMarkdown` ReDoS |
| [`#204`](https://github.com/midhatn/harmony-android/issues/204) | Fix Neural TTS speed-squared double-scaling, stale Markdown `produceState`, Quran OCR SHA-256/handle bypass, Studio Incognito leaks & clipboard `EXTRA_IS_SENSITIVE` |
| [`#205`](https://github.com/midhatn/harmony-android/issues/205) | Fix Sideload `adb shell` unquoted metachars/`InnerActivity`, broken mid-step touch kill switch, CoPilot teardown/clock, Arabic OTP redaction & `UI_HIDDEN` trim race |
| [`#206`](https://github.com/midhatn/harmony-android/issues/206) | Fix `editAndResend` `ContentSafetyFilter` bypass & notification leak, Incognito disk/RAM/Office-collateral leaks, unbounded OCR Base64 OOM & DNS leak in diagnostics |
| [`#207`](https://github.com/midhatn/harmony-android/issues/207) | Fix bound-service no-op stop on QS Tile & low-battery suspend, `SafeAndroidIntents` `<queries>`/`SET_ALARM`, unobserved `navigateToChatNonce` & KeepAlive restart loop |
| [`#208`](https://github.com/midhatn/harmony-android/issues/208) | Fix `forkConversationFrom` compaction corruption, background stream artifact/token loss, `CancellationException` split-brain, LSC delete resurrection/OOM, Arabic `MemoryExtractor` & Studio crash loop |
| [`#209`](https://github.com/midhatn/harmony-android/issues/209) | Fix P0 ViT safety fail-open bypass in illustrated artifacts, P0 SAF `.q4sc.json` ELF bypass & publish-before-validate TOCTOU, missing OkHttp `followRedirects(false)` SSRF, unbounded body OOM & SSE error drop |
| [`#210`](https://github.com/midhatn/harmony-android/issues/210) | Fix DOCX template re-interpolation OOM, destructive `execCreate`, nested DOCX/ODT drop, `MediaCodec` buffer lock & 24/32-bit PCM corruption, WAV Long overflow, double-lam prosody, TashkeelKitab SHA-256/font-fallback & live Arabic ETA BiDi scramble |
| [`#211`](https://github.com/midhatn/harmony-android/issues/211) | Live Android 17 fixes for multi-pack UIDT semaphore starvation & missing `updateTransferredNetworkBytes`, hardcoded English `engineStatusBanner` in Arabic RTL, frozen storage-used counter, landscape starter clipping & predictive back |
| [`#223`](https://github.com/midhatn/harmony-android/issues/223) | Fix P0 volatile UIDT queue drop & process-death wipe, `WaraqaOcr` missing `OCR_HMX` lease, Voice NPU revoke handle leak, `HtpLifecycleGuard` 60s timer/crash-recovery, `OrdinaryArabicScriptConverter` corruptions, `HtmlToMarkdown` Unicode crash, BYOM cancel, CUA kill-switch race & Studio CSP |
| [`#225`](https://github.com/midhatn/harmony-android/issues/225) | Fix P0 gallery EXIF rotation loss, anisotropic stretch & brush-vs-Snapback misalignment, double-feathered Snapback alpha-squared halo & 46 MiB heap spike, leaked `flux2StudioConfig`, small-mask lockout, cyan eraser overlay & Base64 OOM/temp leaks |
| [`#226`](https://github.com/midhatn/harmony-android/issues/226) | Fix vacuous 0/0 16 KB ELF probe, crypto-shred skips & `CancellationException` swallow, `Q4pcCacheManager` temp/Q4AE leaks, Q4AE/perf wire mismatches, thermal diff-gate race, Main-Thread Binder IPC/TTL drop, native FastRPC RTT & UI-thread ADPF clock mismatch |

---

## How to Contribute

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md) for guidelines on reporting security or correctness bugs, opening pull requests, running the verification gates, and maintaining Apache-2.0 provenance hygiene.
