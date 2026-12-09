# Primary-Source Audit & Harmony Extrapolation: `int3ks/BigMoeOnEdge-Snap` (Dec 2026)

> **Date:** 2026-12-09  
> **Primary Source:** [`https://github.com/int3ks/BigMoeOnEdge-Snap`](https://github.com/int3ks/BigMoeOnEdge-Snap) (**BigMoeOnEdge²**, commit `1bbd90d6b3`, release **`v8.11`**, pushed `2026-12-08T10:56:44Z`)  
> **Audit Scope:** Full live primary-source inspection (root metadata, `LICENSE`, `NOTICE`, `README.md`, `CHANGELOG.md`, `CLAUDE.md`, `AndroidManifest.xml`, `.github/workflows/android-npu.yml`, `scripts/build-hexagon-onedge-engine.sh`, `docs/*`, `patches/*`, all core C++ streaming/I/O/memory/NPU modules under `app/src/main/cpp/core/`, `perf_tuning.h`, and Android runtime controllers under `app/src/main/java/com/bigmoe/onedge/core/`). **0 ADB calls, 0 code edits, strictly clean-room systems/mathematical extrapolation.**  
> **Target Comparison Engine:** **Harmony** on RedMagic 11 Pro (`NX809J`, Qualcomm `SM8850` Snapdragon 8 Elite Gen 5 — Hexagon v81 `8×HVX` + `HMX` `27.41 TFLOPS` + `8 MiB` VTCM + `62.5 GB/s` 40-bit `dma40` + `75.4 GB/s` 32-bit `uDMA`, Adreno 840v2 `18 MB` HPM, Oryon Gen 3 `6T` + `24 MB` L2, UFS 4.1 `3.55 GB/s`, `Qwen4-35B-A3B` + `40.96 GB` exact BF16 Engram + `FNT-i8` / `FITQ` v4 + `DFlash2`/`MTP`/`SAM` + `27L` ViT Vision).

---

## 1. Repository Metadata, Lineage & Primary-Source License Audit

| Field | Verified Value (Live GitHub API / Git Tree `2026-12-09`) |
| :--- | :--- |
| **Repository** | [`https://github.com/int3ks/BigMoeOnEdge-Snap`](https://github.com/int3ks/BigMoeOnEdge-Snap) (Owner: Thomas Leppkes / `int3ks`) |
| **Created / Last Push** | `2026-10-28T17:32:12Z` / `2026-12-08T10:56:44Z` (head `1bbd90d6b3`, `3,785` blobs, `12` stars, `0` forks) |
| **Latest Release** | [`v8.11`](https://github.com/int3ks/BigMoeOnEdge-Snap/releases/tag/v8.11) (`BigMoeOnEdge-Snap-NPU-8.11-1bbd90d.apk`, `65.44 MB`, `2026-12-08T10:56Z`; rapid CI release cadence `v7.82..v8.11` over Dec 6–8) |
| **Issues & PRs (`state=all`)** | **`0` issues, `0` PRs** (all iteration occurs directly on `main` + CI Actions) |
| **Branches (4)** | `main` (`1bbd90d6b3`, authoritative); `ccr-f4c37b4d-hstacq` (behind 106, ahead 0); `upstream-sync-2026-11` (behind 231, ahead 0); `test-baseline` (diverged +2/-240 CI unit-test baseline) |
| **Fork Ancestry** | Fork of [`hamodexd217/BigMoeOnEdge-plus`](https://github.com/hamodexd217/BigMoeOnEdge-plus) (`0.6.0` + selective `0.6.5`/`0.7.0`), which forks [`Helldez/BigMoeOnEdge`](https://github.com/Helldez/BigMoeOnEdge) (`0.28.0` C++ core baseline + backported features from `0.34–0.46.1` through `53868ae`). Vendors [`Helldez/llama.cpp`](https://github.com/Helldez/llama.cpp) branch `bmoe/expert-ready-hook-0411` (`7ac98f4`, upstream `v0.9.0`) + `patches/0001..0010` (`0005` absent from archive). |

### Exact License Audit (0 GPL / AGPL / CC-BY-NC / Proprietary Blockers)
| Component | Primary Source File Verified | Exact OSI License | Compliance Note |
| :--- | :--- | :---: | :--- |
| **`int3ks/BigMoeOnEdge-Snap`** | Root `LICENSE` (`11,869 B`) + `NOTICE` (`1,105 B`) | **`Apache-2.0`** | Permissive; keep `NOTICE` attribution if reusing code (Harmony uses clean-room ideas/math only). |
| **`Helldez/BigMoeOnEdge` (`core/`)** | `NOTICE` (`0.28` baseline + `0.34–0.46.1` ports) | **`Apache-2.0`** | Permissive. |
| **`hamodexd217/BigMoeOnEdge-plus`** | `NOTICE` (README declaration) | **`Apache-2.0`** | Permissive. |
| **Vendored `llama.cpp` / `ggml`** | `app/src/main/assets/about/LICENSE-llama.cpp.txt` | **`MIT`** | Permissive. |
| **Android Jetpack / Kotlin deps** | `NOTICE` | **`Apache-2.0`** | Permissive. |

---

## 2. How `BigMoeOnEdge-Snap` Runs Big MoEs on Snapdragon (Exact Architecture & Measured Numbers)

### 2.1 Same-SoC Real Benchmarks (`SM8850` Honor MagicPad 3 Pro & `SM8750` Galaxy S25 Ultra)
Because `int3ks` develops directly on an **Honor MagicPad 3 Pro 13.3 (`SM8850` Snapdragon 8 Elite Gen 5, 16 GB RAM, external fan)** — the **exact same SoC and RAM tier** as Harmony's RedMagic 11 Pro `NX809J` — these primary-source numbers (`README.md:71–116`) provide a direct real-silicon yardstick:

| Device (SoC / RAM / Cooling) | `Qwen4-35B-A3B` Quant | Config | Prefill (`pp`) | Decode (`tg`) | Expert Cache Hit | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Honor MagicPad 3 Pro** (`SM8850`, 16 GB, ext. fan) | `abliterated UD-Q4_K_M` | 4T CPU, 16k ctx, `3.5–3.6 GB` cache, NPU prefill ON, MTP OFF | **`46 t/s`** (`461` tok) | **`9.8 t/s`** warm (`9.1` earlier) | **`96–97%`** | Engram on flash (`mmap` + `MADV_RANDOM`) |
| **Honor MagicPad 3 Pro** (`SM8850`, 16 GB, ext. fan) | `orcarouter` Mix-33G (`IQ4_XS/Q4_K` exp, `Q8_0` dense) | 5T CPU (Auto cores step 2), 16k ctx, `3.9 GB` cache, NPU prefill ON, MTP OFF | **`62 t/s`** (`431` tok) | **`10.0 t/s`** med (`9.5–11.1`; `9.5` over `1,151` tok) | **`97–98%`** | Best measured sustained config |
| **Samsung Galaxy S25 Ultra** (`SM8750`, 12 GB, no fan) | `abliterated Q4_0` | 5T CPU, 8k ctx, `3.4 GB` cache, Auto cores step 2, n-gram OFF | **`57 t/s`** | **`5.8 t/s`** (at throttle step 2) | — | Heat-limited; `UD-Q4_K_M` failed NPU load on 12 GB |

**Additional Measured Empirical Findings Embedded in Source Code & Logs:**
1. **CPU Core Pinning + Persistent Pools (`README.md:396–402`, `perf_tuning.h`, `patches/0007`–`0008`):** Pinning persistent `ggml` worker threads 1-core-per-thread via `llama_set_graph_compute_hook` lifted Galaxy S25 Ultra stuttering decode from **`~1.2 -> ~6 t/s` (`~5×`)**. Required `patches/0008-llama-detach-threadpool.patch` to fix a use-after-free hang in `ggml_threadpool_pause` when rebuilding pools mid-session.
2. **MTP on Flash-Streamed MoE Regressed (`README.md:103–108`, `config.h:352–355`):** Both standalone and embedded `Mix-33G` MTP heads made decode **slower** on both devices (`19–24%` acceptance), because verifying `1 + draft_max` tokens widens unique routed experts per layer (`97.1%` of extra streamed bytes at `draft=3`!).
3. **Decayed-Frequency Eviction (`config.h:92–99`, `expert_stream_source.cpp:896–957`):** Upstream `Helldez#505` (`half_life = 8` tokens) lifted tight-cache `Qwen3.6-35B-A3B` (`440 MiB` cache) from **`0% -> 27%` hit (`6.1 -> 8.5 tok/s`)**, and cut flash bytes read **`-4% to -5%`** at `1,170–2,900 MiB`.
4. **Android `MADV_FREE` `100%` Starvation Pathology (`config.h:76–82`):** Upstream offered `100%` of non-active experts to `MADV_FREE`; on swapless/Android `kswapd` (MagicPad `SM8850`, `8,500 MiB` budget), `kswapd` aggressively harvested offered pages first, collapsing the budget down to 1 token's cycle! Capping offered share at **`cache_discard_pct = 25%`** (coldest 25% only) eliminated the collapse.
5. **Dense Weights `Anon` Swap Collapse (`CHANGELOG.md:59`, `dense_weights.cpp:128`):** On `<16 GB` devices (`<14 GiB` reported) with OEM flash-swap (Samsung RAM Plus / Honor RAM Turbo), `Anon` dense weights were swapped to flash while backgrounded, collapsing decode to **`0.1 t/s`** (fixed by defaulting `<16 GB` to `Mmap`, `>=16 GB` to `Anon`). Conversely, leaving `token_embd` mmap'd when it fits lost **`-16%` decode**.
6. **Android `appCategory="game"` Trap (`AndroidManifest.xml:39–46`):** Raised foreground clocks on OxygenOS (`1.9/1.65 -> 3.32/3.80 GHz`), **but** on Galaxy S25 Ultra caused Samsung's game service to pin decode clocks to **`~2 GHz (min=max)` after ~6 s** (removed in `v7.36`).
7. **NPU Loader Thread Bottleneck (`config.h:427–432`):** With `DeviceExpertArena` streaming `Q4_K_M` experts into HTP slots, `4` loader threads left HTP stalled **`10.3 s` of `15.1 s`**, whereas `8` loaders cut stall to **`5.0 s` of `10.0 s`** (K-quant repacking on CPU is the bottleneck!).
8. **Logits Reservation Bloat (`config.h:462–466`, `prefill_path.cpp:212–218`):** `llama.cpp` pre-reserved compute scratch for CPU-wide `ubatch=2048` (`2.2 GiB` vs `136 MiB` needed on device) + `2,048 × 248K` vocab logits (`2.0 GiB`!); capping `max_outputs = 128` and re-reserving on device saved **`~2–4 GiB` RAM**.
9. **Stale-Gate Routing Prediction Accuracy (`config.h:259–260, 291–298`, `router_hook.h:386–444`):** `L+1` stale-gate GEMV predicted **`~89%`** of routed slots on 128-expert models (vs **`~43%`** prev-token temporal prefetch), while `L+2` async off-thread prediction avoids a `~20 ms/tok` eval barrier. Committing to stale-gate (`route_ahead`) flipped **`15–20%`** of slots at `N=1` (lossy!).
10. **Storage & `O_DIRECT` Realities (`file_reader.cpp:43–73`, `mapping_release.cpp:310–312`, `OPEN_IDEAS.md:58–61`):**
    - Uses plain **`4`-lane `pread()` with `O_DIRECT`** (`config.h:116`, `4` = measured UFS 4 sweet spot on CPU decode; **0 `io_uring`, 0 `libaio`, 0 `preadv2`**!).
    - **Android FUSE silent-corruption bug (`file_reader.cpp:43–64`):** On emulated `/storage/emulated/` volumes, `open(O_DIRECT)` can *succeed* yet read **silent garbage**; `FileReader::open()` reads one aligned block at `fsize/2` both direct and buffered and `memcmp`s them!
    - **Android F2FS does NOT serialize concurrent `O_DIRECT` against live `mmap` (`mapping_release.cpp:310–312`)** (unlike Windows, where live file sections crushed 4-lane reads to 1 lane).
    - **Qwen4 Engram (`per_layer_token_embd`, `~11 GB` Q4):** Bypassed `RowStream` via `keep_mapped` (`mmap` + `MADV_RANDOM` + `llama_prefetch_rows(MADV_WILLNEED)`), costing **`~14%`** of decode time on Galaxy S25 (`OPEN_IDEAS.md:61`).

### 2.2 Complete Subsystem Architecture Summary
| Subsystem | Exact Mechanism in `BigMoeOnEdge-Snap` (`file:lines`) |
| :--- | :--- |
| **Compute Placement** | **CPU-only decode** (`4–5T` Oryon, `ggml-cpu`, `armv8.2-a+dotprod+fp16`, **no OpenCL/Vulkan GPU**: `-DGGML_OPENCL=OFF`) + **Optional Hexagon HTP prefill only** (`HTP0` via `ggml-hexagon` `libggml-htp-v{73,75,79,81}.so`, `min_tokens=32`). Rebinds tensor pointers host<->device per graph (`PrefillDevice::place`). |
| **NPU Prefill Streaming** | `DeviceExpertArena` (`device_arena.cpp`): **2 ping-pong device slots** for experts + **2 ping-pong slots** for per-layer dense weights (auto-converting unsupported matmul dtypes to `Q8_0`/`F16`). `8` CPU loader threads copy hits from host expert cache (`from_cache=true`) or `O_DIRECT` read+repack misses; switches from routed subset to whole-layer read when `n_used > 0.85 * n_expert` (`routed_full_frac=0.85`). |
| **Expert Cache & Virtual Mem** | `ExpertStreamSource` (`expert_stream_source.h/cpp`): Reserves full virtual address span per `(layer, proj)` via `mmap(MAP_PRIVATE\|MAP_ANONYMOUS\|MAP_NORESERVE)`, commits on demand, releases on eviction via `madvise(MADV_DONTNEED)`. **Decayed-frequency eviction** (`freq_weight *= 2^(1/8)` per pass, O(1) touch) + **prefill cold-admission** (`>=32` tok enter at LRU tail). |
| **Android `lmkd` / ZRAM Defense** | Three cooperating layers: (1) **`MADV_FREE` discardable tail** (`platform_io.cpp:321–346`, `discardable_entries.cpp`) offering coldest `25%` + grown excess above `cache_keep_mib`, with race-free `w[0]=w[0]` -> non-zero scan reclaim; (2) **`CacheBrake`** (`cache_brake.h`): halves budget only when **both** compute stalls `>=2.0×` 16-tok median **and** `mincore()` confirms `>=10%` pages lost; (3) **`CacheGrow.kt` + `MemoryWatch.kt`**: grows cache in `250 MiB` steps while `MemAvailable > reserve` & `VmSwap` flat, shrinks on `VmSwap` rise `>=16 MiB`, persists low-water RAM to flash (`fd.sync()`) to diagnose `lmkd`/freezes, and runs `ModelLoadedService` (`specialUse` FGS, no idle WakeLock). |
| **Reclaim-Exempt Dense Option** | `platform_io.cpp:545–588`: `--dense-weights ahwb` allocates per-tensor `AHardwareBuffer` (`AHARDWAREBUFFER_FORMAT_BLOB`, `CPU_READ_OFTEN\|CPU_WRITE_OFTEN`, max `0x7FFFFFFF` = `2 GiB - 1` lock cap) — DMA-BUF immune to ZRAM compression/reclaim. |
| **I/O Overlap & Prefetch** | `4` `O_DIRECT` `FileReader` lanes (`4096 B` bounce) + `ggml-cpu` expert-ready hook (`patches/0002`, cacheline-aligned `alignas(64) ReadyFlag`), optional `io_two_wave` (publish proj 0 before committing proj 1–2), temporal prefetch (`prev_ids`), async `L+2` stale-gate predictive prefetch (`spec_max=2` + `wd_min_frac=0.98` watchdog), opt-in lossy `drop_cold_frac` / `substitute_lambda` / `route_ahead`. |
| **Packaging & UX** | APK extracts `assets/hexagon/libggml-htp-v*.so` -> `files/hexagon-dsp` & prepends `ADSP_LIBRARY_PATH` (`HexagonRuntimeSetup.kt`); `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`; on-demand `mmproj` load/free per image turn (`61a8621847`); splits Qwen4 Engram table into shard 2/2 (`core/Engram.kt`) and strips MTP head (`core/MtpStrip.kt`); fails closed on `fastrpc_mmap` errors without blind retries (`ModelFamilies.isNpuMemoryError`). |

---

## 3. Head-to-Head Comparison: `BigMoeOnEdge-Snap` vs. Harmony (`SM8850` RedMagic 11 Pro)

| Dimension | `BigMoeOnEdge-Snap` (`v8.11`, MagicPad 3 Pro `SM8850`) | Harmony (`SM8850` RedMagic 11 Pro `NX809J`) | Advantage & Architectural Takeaway |
| :--- | :--- | :--- | :--- |
| **Decode Engine** | CPU-only (`4–5T` Oryon `ggml-cpu`, `armv8.2-a+dotprod+fp16`), **`9.8–10.0 t/s`** (`UD-Q4_K_M` / `Mix-33G`) | Bare-metal **Hexagon v81 `8×HVX` + `HMX` + `40-bit dma40`** (`62.5–75.4 GB/s`) + Oryon `6T` (`70–73 GB/s`) + Adreno `840v2` trio | **Harmony** owns full NPU decode bandwidth & custom LUT-free `TILE32` / `FITQ v4` kernels (vs `BigMoe` CPU-only decode). |
| **Prefill Engine** | `ggml-hexagon` `HTP0` via 2-slot ping-pong (`DeviceExpertArena` repacks on CPU): **`46–62 t/s`** (`431–461` tok) | Bare-metal **Hexagon v81 `HMX` (`27.41 TFLOPS`)** reading `7.1–9.5 GiB` persistent `dma40` (`0` runtime repack!) | **Harmony (`>10×` ceiling!)** — `BigMoe` stalls 50% of prefill repacking K-quants into 2 ping-pong HTP slots (`config.h:431`). |
| **Resident Expert RAM (`16 GB`)** | `3.5–3.9 GB` CPU anon cache (`96–98%` hit on 430-tok coding/chat) + `~2.5 GB` dense + `16k` KV | **`7.14–9.5 GiB`** simultaneous `dma40` (`3.50 GiB` 32b T1 + `3.65–6.0 GiB` 40b T2, `VmRSS = 46–51 MB`!) | **Harmony** holds `~2.5×` more resident experts inside reclaim-exempt DMA-BUF! |
| **Qwen4 Engram (`per_layer_token_embd`)** | `~11 GB` Q4 `mmap` + `MADV_RANDOM` + `MADV_WILLNEED` (`~14%` S25 decode wait; splits out as shard 2/2) | **`40.96 GB` exact BF16** via `O_DIRECT` + `SlackTier` `[0,1)` overlap (+ planned `64 MiB` host row cache `#275`) | **Harmony** preserves exact BF16 without `lmkd` `mmap` page-cache bloat (`NG-SYS-03`). |
| **Speculative Decoding** | `MTP` (`draft=3`) **net slower** (`19–24%` acc); `n-gram` prompt lookup (`3..12`) | `DFlash2` (`arm10`), `MTP` (`K=512` `W1_SIGN` shortlist), adaptive `SAM` (cap `6`), `--spec auto --hybrid-spec` EMA cost model | **Harmony** — `BigMoe` independently confirms why un-gated `K=3` MTP loses on flash-streamed MoE. |
| **Cache Eviction & `lmkd` Resilience** | **Best-in-class:** `O(1)` decayed-frequency (`H=8`), prefill cold-admission, `25%` `MADV_FREE` discardable tail, two-signal `CacheBrake`, `MemoryWatch` crash low-water log | Static `.q4p` Zipf + `MoE-CORE` + `DALI` skip (`freq<7`); `MemAvailable` 18% reserve; no `MADV_FREE` / `CacheBrake` yet | **`BigMoe` leads on runtime Android memory-pressure adaptation** -> direct `GO` imports below! |
| **Thermal / Core Control** | **`AutoCores.kt`**: live mid-decode core scaling via `PowerManager` thermal status + `48`-tok speed windows | Static `6T` pinned to `[2..7]` (`NG-HW-14`); RedMagic 24k RPM fan + Charge Separation | **`BigMoe`'s `AutoCores` pattern** cleanly complements Harmony's static `[2..7]` pin when unplugged / passively cooled! |
| **Vision (`27L` ViT)** | `mmproj` (`~0.9 GB` F16) **loaded on-demand per image turn and freed immediately on exit** | `qwen4_vision_q8.q4v` (`cpu` + Adreno `OpenCL`) | Adopt **`BigMoe`'s on-demand load/free lifecycle** for `:8080` text-only RAM zero-overhead! |

---

## 4. Concrete Clean-Room Extrapolations for Harmony (`GO` / `TEST-CEILING-FIRST` / `NO-GO`)

Evaluated strictly under our **Real-Data Ceiling First** & **Full-System Cost Accounting** guardrails:

### `GO` — Adopt Directly (High-Leverage, Zero Quality Loss, Zero Hardware Risk)

1. **`O(1)` Multiplicative Decayed-Frequency Eviction (`half_life = 8`) + Prefill Cold-Admission (`n_tok >= 32`) (`src/expert_cache.c`):**
   - **Mechanism (`expert_stream_source.cpp:896–957`, `config.h:92–108`):** Maintain a single `double freq_weight` multiplied by $2^{1/H}$ (`H = 8` tokens, configurable) on each new token pass (`il <= last_il`). On every expert hit, do `cfreq[id] += freq_weight` (**`O(1)`**, no sweep!). Rescale all scores by `1.0 / freq_weight` only when `freq_weight > 1e200`. Break ties by LRU recency. During wide prefill chunks (`n_tok >= 32`), admit misses at the **cold LRU tail** (`cold_batch_`) and skip `freq_touch` so a single prompt sweep never evicts the hot decode Zipf core!
   - **Real-Data Basis:** Upstream `Helldez#505` measured `-4% to -5%` fewer flash bytes read on multi-GB caches (`0% -> 27%` hit on tight caches), and `BigMoe` hit **`97–98%` hit rate** on `SM8850` with only `3.9 GB` cache! Pairs naturally with Harmony's `MoE-CORE` profile init & `DALI` cold-promotion skip (`#144`) — **0% accuracy loss, `<1 µs` CPU cost**.

2. **Open-Time `O_DIRECT` Byte-Verification Self-Test + Strict Overflow-Safe EOF Guard (`src/expert_cache.c`, Engram loader):**
   - **Mechanism (`file_reader.cpp:43–73, 115–120`):** Immediately after `open(..., O_DIRECT)`, read one aligned `4 KiB` (`sysconf(_SC_PAGESIZE)`) block at `fsize / 2` using BOTH the `O_DIRECT` fd and a temporary buffered fd, `memcmp()` them, and emit a loud error / safe fallback if they diverge (catches Android FUSE/emulated `/storage/emulated` silent garbage!). Also check `off > fsize || nbytes > fsize - off` before every read to catch truncated shards cleanly.
   - **Cost:** `<0.2 ms` once at startup; prevents catastrophic silent corruption when users store `.q4rm`/`.q4e` on external/FUSE paths.

3. **On-Demand `27L` ViT Vision Encoder Load/Free Lifecycle (`src/http_server.c`, `src/cli_main.c`):**
   - **Mechanism (`CHANGELOG.md:65`):** When `--vision qwen4_vision_q8.q4v` is passed to `:8080`, validate header at startup only; load vision weights on demand when an `/v1/chat/completions` turn carries `image_url`, encode the image embeddings into the trunk, and **immediately free the vision weight buffer on every exit path** (OS page cache keeps subsequent image reloads fast).
   - **Impact:** Guarantees **`0 MB` vision RAM overhead** during text-only turns so all `MemAvailable` stays dedicated to Tier-2 `dma40` experts (`V3_iq_13g` / `V3_max_17g` / `FITQ v4`).

4. **Two-Signal `CacheBrake` + `25%` `MADV_FREE` Discardable Tail (for `--tier2-mode hybrid-cpu`) & `MemoryWatch` / Fail-Closed FastRPC Discipline (for `dma40`):**
   - **For `--tier2-mode hybrid-cpu` (anon `posix_memalign` Tier-2):** Offer ONLY the coldest **`<=25%`** (never `100%` — avoids MagicPad `kswapd` starvation collapse!) via `madvise(MADV_FREE)`; use Linux race-free reclaim (`volatile uint64_t *w; w[0] = w[0];` then scan `w[1..words-1] != 0`) before hitting an offered slot; add `CacheBrake` (`2.0×` median compute stall **AND** `mincore()` `>=10%` lost pages -> halve heap budget) + log `VmSwap` & `ru_majflt/tok` in `-v` telemetry!
   - **For `--tier2-mode dma40` (primary Harmony path):** Since `rpcmem` DMA-BUF slabs are already reclaim-exempt off `VmRSS` (`46–51 MB` RSS in `#147`), `MADV_FREE` does not apply to DMA-BUF. Instead adopt `BigMoe`'s two `dma40`-specific resilience patterns: (a) **fail closed on `fastrpc_mmap` / `rpcmem_alloc` failures** with an actionable message instead of blind retry loops (`ModelFamilies.isNpuMemoryError`), and (b) persist `MemAvailable` low-water marks (`MemoryWatch.kt`, `fsync` every `64 MiB` drop / `10 s`) during soak runs so any `lmkd` kill reveals its exact RAM cliff!

5. **Android 16 Packaging & Thermal-Adaptive CPU Pool Blueprint (for Harmony APK / `:8080` Daemon):**
   - **APK NPU Packaging (`HexagonRuntimeSetup.kt`, `AndroidManifest.xml:67–69`):** Bundle `libq4_dsp_skel.so` under `assets/hexagon/`, extract to `filesDir/hexagon-dsp`, prepend to `ADSP_LIBRARY_PATH` (preserving vendor paths, avoiding `LD_LIBRARY_PATH` `/vendor/lib64` clash `NG-ISA-08`), declare `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`, and run a `specialUse` `ModelLoadedService` (live `MemAvailable`/`VmSwap` notification, **no idle `WakeLock`**; hold `WakeLock` only during active generation).
   - **`appCategory` Caution (`AndroidManifest.xml:39–46`):** Do **not** blindly set `android:appCategory="game"` without ABBA verification on `NX809J` (Samsung throttled `game` apps to `~2 GHz` after 6 s!).
   - **Thermal-Aware `AutoCores` (`AutoCores.kt`):** Keep Harmony's proven `[2..7]` `6T` pin (`NG-HW-14`) while cool (remember `AThermal` `STATUS_LIGHT` is normal steady-state on `SM8850`!), and shed slowest cores (`2` at a time, down to `2` min, `20 s` cooldown) only if `AThermal_getCurrentThermalStatus() >= MODERATE` (or custom RedMagic fan-off thermal runs). Also verify Harmony's `:8080` server supports **Qwen3-Coder `<function=...><parameter=...>` XML tool parsing** (`CHANGELOG.md:93`) and **`reasoning_effort` template passthrough** (`1bbd90d6b3`) for `Qwen4-35B-A3B`!

---

### `TEST-CEILING-FIRST` — Measure Real-Silicon Ceiling Before Committing

1. **Retention-Only Stale-Gate `L+2` Routing Predictor (`predict_spec_max = 0`) (`router_hook.h:386–444`, `config.h:254–279`):**
   - **Idea:** Run layer `L+2`'s tiny router GEMV (`2048 × 256` = `0.5M` MACs, `<50 µs` on idle core `cpu[0]`) off the critical path using layer `L`'s residual stream, and **only call `retain()`** (pin predicted resident experts against eviction by layers `L..L+1`, **0 speculative UFS bytes read, 100% lossless!**), guarded by `BigMoe`'s self-disarming sampled fresh-gate watchdog (`wd_min_frac = 0.98` every `512` routings).
   - **Ceiling Check First:** Measure real `Qwen4-35B-A3B` stale-2 slot agreement & eviction-re-read rate (`rereads_` churn counter!) on `V3_iq_13g` / `V3_max_17g` at `9.5 GiB` cache — only wire speculative `spec_max = 1..2` UFS prefetch if `UFS miss > 5%` AND `churn / misses > 20%`!

2. **Prefill Cache-Backed Layer Streaming + `routed_full_frac = 0.85` Crossover (`device_arena.cpp:549–625`):**
   - **Idea:** During cold long-prompt prefill (`n_tok >= 32` on `V3_max_17g` where `~7–8 GiB` experts sit on UFS), check how many unique experts a layer activates: if `> 85%` (`>217 / 256`), issue **1 contiguous sequential UFS bulk read** of the layer's cold experts instead of `220+` random expert reads; below `85%`, copy resident hits from `dma40` RAM (`from_cache`) and read only misses.
   - **Ceiling Check First:** Benchmark `1×` contiguous sequential `O_DIRECT` read vs `220×` offset-sorted QD8 reads on `NX809J` UFS 4.1 (`454 GB` F2FS) — adopt only if sequential beats scattered by `>= 10%` on `pp512`/`pp4096`.

3. **Two-Wave Projection-Major UFS Publish (`io_two_wave`, `config.h:128–135`):**
   - **Idea:** On cold expert misses, publish `gate`+`up` UFS reads *first* so HVX/HMX starts computing `SwiGLU(gate, up)` while `down_proj` finishes reading on UFS lanes.
   - **Ceiling Check First:** Only matters if `moe_miss` dominates (`V3_max_17g` cold turns) and `gate`/`up`/`down` are stored in separate aligned extents; measure net wall-time delta in CCC (`margin >= 2%`).

4. **`AHardwareBuffer` (`AHARDWAREBUFFER_FORMAT_BLOB`, `<= 2 GiB - 1`) for Reclaim-Exempt Host CPU Buffers (`platform_io.cpp:547–588`):**
   - **Idea:** Use `AHardwareBuffer_allocate(BLOB)` for host-only structures (e.g., `64 MiB` Engram row cache or `--tier2-mode hybrid-cpu` buffers) so Android `kswapd` cannot swap them to ZRAM while backgrounded.
   - **Ceiling Check First:** Verify `VmSwap` on `NX809J` with Extended RAM OFF — if `VmSwap == 0` during sustained serving and `dma40` is default, `AHWB` buys nothing (`0%` gain) while introducing `VM_PFNMAP` (`NG-ODIR-DMABUF` bounce needed).

---

### `NO-GO` — Explicitly Rejected for Harmony (With Real-Data / Architectural Proof)

| Rejected Idea from `BigMoeOnEdge-Snap` | Exact Root Cause / Real-Data Proof |
| :--- | :--- |
| **Lossy routing overrides (`route_ahead`, `drop_cold_frac`, `substitute_lambda`)** | `BigMoe`'s own comments (`config.h:206–298`) document `route_ahead` flips **`15–20%`** of slots at `N=1` (compounding residual error) and all three make greedy output **non-deterministic / cache-state-dependent**. Violates Harmony's lossless parity & `KLD` gates (`96–98%` hit rate already achievable losslessly on 16 GB!). |
| **CPU-only decode + 2-slot ping-pong `ggml-hexagon` prefill (`PrefillDevice`/`DeviceExpertArena`)** | Caps `SM8850` at **`46–62 t/s` prefill** (50% stall repacking K-quants into 2 slots) and **`9.8–10.0 t/s` decode** (`3.5–3.9 GB` cache). Harmony's bare-metal Hexagon v81 HMX + persistent `7.1–9.5 GiB` 40-bit `dma40` eliminates per-prompt repacking and targets an order of magnitude higher prefill. |
| **OS `mmap` + `MADV_WILLNEED` for `40.96 GB` BF16 Engram** | `BigMoe` only used `mmap` on a `~11 GB` Q4 table (still costing `~14%` S25 decode time, `OPEN_IDEAS.md:61`). On Harmony's exact **`40.96 GB` BF16** table, `mmap` balloons page cache and trips `lmkd` (`NG-SYS-03`); `O_DIRECT` + `SlackTier` + bounded `64 MiB` user-space row cache (`#275`) is strictly superior. |
| **`RowStream` (`16 KiB` slab) on `token_embd`** | `BigMoe` itself measured `-16%` decode regression when leaving `token_embd` out of resident RAM (`dense_weights.cpp:128`); `int8row` `embed_tokens` (`#276`) saves `-507 MB` cleanly without flash stalls. |
| **`mapping_release.cpp` (`munmap` + `PROT_NONE` placeholder)** | Windows-only win (fixes Windows section serialization of 4-lane unbuffered reads); `BigMoe` verified **Android F2FS does NOT serialize concurrent `O_DIRECT` against live `mmap`** (`mapping_release.cpp:310–312`). |
| **Unthresholded `K=3` MTP on flash-streamed MoE** | Independently falsified by `int3ks` on BOTH `SM8850` and `SM8750` (`19–24%` acc, `97.1%` extra streamed bytes from expert-union widening -> net slower!). Confirms Harmony's `--spec auto --hybrid-spec` EMA cost model + `MTP-1`/`DFlash2`/`SAM` cap. |

---

## 5. Primary-Source Citations & Verification Index

1. **Repo & Metadata:** [`https://github.com/int3ks/BigMoeOnEdge-Snap`](https://github.com/int3ks/BigMoeOnEdge-Snap) (commit `1bbd90d6b3`, release [`v8.11`](https://github.com/int3ks/BigMoeOnEdge-Snap/releases/tag/v8.11), `2026-12-08`).
2. **Licenses & Lineage:** `LICENSE` (`Apache-2.0`), `NOTICE`, `app/src/main/assets/about/LICENSE-llama.cpp.txt` (`MIT`), `docs/UPSTREAM_WATCH.md`, [`https://github.com/Helldez/BigMoeOnEdge`](https://github.com/Helldez/BigMoeOnEdge), [`https://github.com/hamodexd217/BigMoeOnEdge-plus`](https://github.com/hamodexd217/BigMoeOnEdge-plus), [`https://github.com/Helldez/llama.cpp`](https://github.com/Helldez/llama.cpp).
3. **Benchmarks & Engine Behavior:** `README.md` (`L46–116`, `L356–431`), `CHANGELOG.md` (`L5–165`), `CLAUDE.md`, `docs/OPEN_IDEAS.md`, `docs/OPEN_FLASH_NEXT.md`, `docs/npu-android-build.md`, `patches/README.md`, `patches/0006`–`0010`.
4. **Core C++ Sources Audited:** `app/src/main/cpp/perf_tuning.h`, `app/src/main/cpp/core/include/bmoe/config.h`, `app/src/main/cpp/core/src/io/{platform_io.cpp,file_reader.cpp,mapping_release.cpp}`, `app/src/main/cpp/core/src/engine/{cache_brake.h,prefill_device.cpp,prefill_path.cpp}`, `app/src/main/cpp/core/src/moe/{dense_weights.cpp,device_arena.cpp,discardable_entries.cpp,expert_stream_source.h,expert_stream_source.cpp,router_hook.h,row_stream.h}`.
5. **Android Runtime / Packaging Audited:** `app/src/main/AndroidManifest.xml`, `.github/workflows/android-npu.yml`, `scripts/build-hexagon-onedge-engine.sh`, `app/src/main/java/com/bigmoe/onedge/core/{AutoCores.kt,CacheGrow.kt,MemoryWatch.kt,ModelLoadedService.kt,HexagonRuntimeSetup.kt,ModelFamilies.kt}`.
