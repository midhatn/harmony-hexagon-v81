# Harmony Quant v4 — 100%-RAM-Fit `FITQ SyAv` Codec Specification (`V4_fitq_ram10g`)

> **Status:** Sprint 4 offline spec + clean-room C11/PyTorch reference + A100 Rule #1 ceiling pilot (`hw_quant/v4/`).  
> **Scope & Immutability:** `hw_quant/v4/` only; `hw_quant/out/`, `out_v2/`, `v3/`, `include/`, `dsp/`, `src/` untouched.  
> **Attribution & License:** Clean-room **Apache-2.0**. Zero GPL/AGPL/LGPL, `OOML v1.0`, or CC-BY-NC code.  
> *"Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0."*  
> Closed-form `post_ldlq_sv` row-scale refit follows `MiaAI-Lab/exl3-fast-quant` (MIT). `FWHT-128/512` `down_proj` outlier flattening cites `latrixlabs/flash-hadamard` (Apache-2.0).

---

## 1. Motivation & Baseline Segment Audit (Why v3.5 Spills to UFS 4.1)

Live Redmagic 11 Pro (`SM8850`, Hexagon v81 @ `2.112 GHz`, `8×128B` HVX, Deep-HMX 64C `27.41 TFLOPS` FP16 / `~55 TOPS` INT8, `8 MiB` VTCM, `~62.5–71.4 GB/s` `dma40`, `~11.0 GiB` live free `MemAvailable`, UFS 4.1 `3.55 GB/s`) hits **`12.1–13.85 tok/s` zero-miss (`zm`)** today on `arm11_vision.so`, dropping to **`4.4–7.5 tok/s` wall** strictly because v3/v3.5 packs exceed `10.5 GiB` and suffer `11–45%` UFS expert misses.

Exact `.q4rm` header segment audit (read directly from container headers at byte offset `192`):

| Live Container | Total File | `dense` (`L0..39`) | `lm_head` (`248320×2048`) | `embed_tokens` (BF16) | Routed Experts (`32.212B`) | `blk.40` MTP | Non-Exp Resident (`dense+lm`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`V3_bal_11g.q4rm`** | `14.29 GB` (`13.31 GiB`) | **`1,808.9 MiB`** (`1.767 GiB`) | **`561.3 MiB`** (`0.548 GiB`) | `970.0 MiB` | `9,825.8 MiB` (`9.595 GiB`, `2.559 bpw`) | `461.1 MiB` | **`2,370.2 MiB` (`2.315 GiB`)** |
| **`V35_zipf_12g.q4rm`** | `14.24 GB` (`13.26 GiB`) | `1,808.9 MiB` | `561.3 MiB` | `970.0 MiB` | `9,779.2 MiB` (`9.550 GiB`, `2.547 bpw`) | `461.1 MiB` | `2,370.2 MiB` (`2.315 GiB`) |
| **`A_iq_v2.q4rm`** (`W6/Q8` ref) | `16.79 GB` (`15.64 GiB`) | **`1,588.9 MiB`** (`1.552 GiB`) | **`440.0 MiB`** (`0.430 GiB`) | `970.0 MiB` | `12,550.4 MiB` (`12.256 GiB`, `3.268 bpw`) | `461.1 MiB` | **`2,028.9 MiB` (`1.981 GiB`)** |

**Exact metadata overhead reclaimed on `32,212,254,720` routed weights (`40L × 256 × 3 × 1,048,576`):**
- `G32-FP16` scales: `0.5000 bpw` = **`1,920.0 MiB` (`1.875 GiB`)**
- `G64-FP16` scales (Harmony v1/v2): `0.2500 bpw` = **`960.0 MiB` (`0.938 GiB`)**
- `FNT-i8 G512` scales (Harmony v3/v3.5): `0.03125 bpw` = **`120.0 MiB` (`0.117 GiB`)**
- **`FITQ` per-row FP16 `s_row` + 1b per-expert `out_signs` (shared `in_signs` on `gate_up`, per-expert `in_signs` + `out_signs` on `down`):**
  - `gate_proj` (`512×2048`): `0.0083 bpw` (`1,088 B/mat` → `10.63 MiB`)
  - `up_proj` (`512×2048`): `0.0083 bpw` (`1,088 B/mat` → `10.63 MiB`)
  - `down_proj` (`2048×512`): `0.0337 bpw` (`4,416 B/mat` incl. per-expert `in_signs` + `out_signs` → `43.13 MiB`; `0.0332 bpw` if `in_signs` excluded)
  - **Total FITQ routed metadata:** **`64.38 MiB` (`0.0629 GiB` = `0.0168 bpw` avg)** — saving **`1,855.6 MiB`** vs `G32-FP16`, **`895.6 MiB`** vs `G64`, and **`55.6 MiB`** vs `FNT-i8 G512`!
- **Per-expert `out_signs` mandate (FITQ Issue `#1`):** NEVER share `out_signs` across routed `down_proj` (caused `+2.24%` KL / `+7.96%` math regression on `Qwen4-35B-A3B`). Per-expert `out_signs` costs only `2.5 MiB` (`2048 b × 10,240 = 2.62 MB`) and `~48 µs/tok` across 40L (`16 × FWHT-128 × 8 experts × 40L`).

---

## 2. Exact 100%-RAM-Fit Byte-Budget Tables (`<= 9.50 GiB` and `<= 9.00 GiB` `dma_buf`)

All `40.96 GB` BF16 Engram (or optional `10.73 GiB` `IQ4_NL` / `19.07 GiB` `FP8` sidecar) remains on UFS `O_DIRECT` (`0 MiB` RAM). `27L` Vision `.q4v` (`436–458 MiB`) loads lazily and is `munmap`'d on text-only turns (`0 MiB` RAM). Zero `Q1_0` experts anywhere (hard floor `>= t2 = 2.00 bpw`).

**Exact `KV = k8v4` + GDN recurrent state `S` runtime budget:**
- **GDN recurrent state `S` (30L × 32 V-heads × `128×128`):** **Keep FP32 = `60.0 MiB` (`62.91 MB`)!** Per A100 Probe `(a)` (`hw_quant/v3/probes_a100/v35_probes_report.json`), BF16 `S` (`ΔKLD = 0.01553`) and FP16 `S` (`ΔKLD = 0.00687`) both **FAIL** the strict `< 0.002` gate.
- **QSA KV cache (10L × 4 KV-heads × `256` head_dim = `10,240` elems/tok/tensor):** `FP16` = `40.0 KiB/tok` (`160.0 MiB` @ 4K); **`k8v4` (`G=64` FP16 scale)** = `10,560 B (K) + 5,440 B (V) = 15.625 KiB/tok` → **`31.3 MiB` @ 2K**, **`62.5 MiB` @ 4K**, **`125.0 MiB` @ 8K** (`2.56×` smaller than FP16!).
- **`embed_tokens` (`248,320 × 2048` = `508.56M`):**
  - BF16 resident: `970.0 MiB` (`1,017.1 MB`)
  - `int8row` resident (`2048 B + 2 B FP16` padded to `2056 B/row`): `486.9 MiB` (`510.5 MB`, saves **`−483.1 MiB`**)
  - **Async-`pread` UFS `int8row` (recommended for `<= 9.5 GiB` tiers):** **`0.0 MiB` RAM** (`1` single `4 KiB` `O_DIRECT` page per token = `< 0.05 ms` on UFS 4.1!).

**Exact `dma_buf` Comparison Table (all MiB = `2^20 B`, GiB = `2^30 B`):**

| Component | Exact Params | **`V4_fitq_ram90g`** *(Strict `<= 9.00 GiB`)* | **`V4_fitq_ram95g`** *(Primary `<= 9.50 GiB`)* | **`V4_fitq_ram98g_zipf`** *(Zipf+Floor `<= 9.85 GiB`)* | **`V4_fitq_10g_emb`** *(`int8row` Emb in RAM)* |
|---|---:|---:|---:|---:|---:|
| **`routed_experts` base (`t2`, `2.0b`)** | `32,212.3 M` | `7,680.0 MiB` | `7,680.0 MiB` | `7,680.0 MiB` | `7,680.0 MiB` |
| **Outlier `down_proj` → `t4` (`+256 KiB/exp`)** | *(subset)* | `16.0 MiB` (`64` exp) | `32.0 MiB` (`128` exp) | `32.0 MiB` (`128` exp) | `32.0 MiB` (`128` exp) |
| **Zipf/cliff `down_proj` → `t2p5` / `t3`†** | *(subset)* | `0.0 MiB` | `0.0 MiB` | `320.0 MiB` (`3072` `t2p5` + `1024` `t3`) | `0.0 MiB` |
| **`FITQ` routed metadata (`s_row` + per-exp signs)** | — | `64.4 MiB` | `64.4 MiB` | `64.4 MiB` | `64.4 MiB` |
| *Routed Subtotal (eff. bpw)* | `32,212.3 M` | **`7,760.4 MiB`** (`2.021b`) | **`7,776.4 MiB`** (`2.025b`) | **`8,096.4 MiB`** (`2.108b`) | **`7,776.4 MiB`** (`2.025b`) |
| **`hyper_connections` (`HC=8b` `plain8` + BF16)** | `343.0 M` | `336.8 MiB` | `336.8 MiB` | `336.8 MiB` | `336.8 MiB` |
| **`GDN` + `QSA` + `shared` + `PLE` + `idx`‡** | `1,444.2 M` | `704.1 MiB` (`t4`)* | `1,041.3 MiB` (`t6`) | `1,041.3 MiB` (`t6`) | `1,041.3 MiB` (`t6`) |
| **`routers` (`40L mlp.gate`, exact BF16)** | `21.0 M` | `40.0 MiB` | `40.0 MiB` | `40.0 MiB` | `40.0 MiB` |
| **`lm_head` (`248,320 × 2048`)** | `508.6 M` | `243.0 MiB` (`t4`) | `257.7 MiB` (`Q4_G64`) | `303.6 MiB` (`t5`) | `257.7 MiB` (`Q4_G64`) |
| **`embed_tokens` (`int8row` `486.9 MiB` on disk)** | `508.6 M` | `0.0 MiB` (UFS `pread`) | `0.0 MiB` (UFS `pread`) | `0.0 MiB` (UFS `pread`) | `486.9 MiB` (RAM) |
| **Weight `dma_buf` Subtotal** | **`34,529.1 M`** | **`9,084.3 MiB` (`8.871 GiB`)** | **`9,452.2 MiB` (`9.231 GiB`)** | **`9,818.1 MiB` (`9.588 GiB`)** | **`9,939.1 MiB` (`9.706 GiB`)** |
| **Runtime: GDN FP32 `S` + KV `k8v4` + scratch** | — | `128.0 MiB` (`2K` ctx) | `272.0 MiB` (`4K` ctx) | `272.0 MiB` (`4K` ctx) | `272.0 MiB` (`4K` ctx) |
| **TOTAL `dma_buf` (0% UFS expert misses!)** | — | **`9,212.3 MiB` (`8.996 GiB`)** | **`9,724.2 MiB` (`9.496 GiB`)** | **`10,090.1 MiB` (`9.854 GiB`)** | **`10,211.1 MiB` (`9.972 GiB`)** |
| **Headroom inside `11.0 GiB` live `MemAvailable`** | — | **`+2.00 GiB`** | **`+1.50 GiB`** | **`+1.15 GiB`** | **`+1.03 GiB`** |
| **Active read / decode tok (`top-8` + dense + `lm`)** | — | `~0.98–1.05 GB` | `~1.26–1.30 GB` | `~1.31–1.35 GB` | `~1.26–1.30 GB` |
| **Unquantized `Q4RM` disk (`+int8row emb`, no MTP)** | — | `9.57 GiB` (`10.28 GB`) | `9.71 GiB` (`10.42 GB`) | `10.06 GiB` (`10.81 GB`) | `9.71 GiB` (`10.42 GB`) |

*\*Rule #1 note on `V4_fitq_ram90g`: dropping `GDN/QSA/shared` from `t6` (`1,041.3 MiB`) to `t4` (`704.1 MiB`, or `Q4_G64` `741.8 MiB` → `9.03 GiB` total) saves `337.2 MiB` and hits **`8.996 GiB <= 9.00 GiB`**, but MUST pass a logit-KL gate before shipping because `GDN/QSA` drive 40-layer recurrent transport. **`V4_fitq_ram95g` (`9.496 GiB`) keeps full `t6` protection on `GDN/QSA/shared/PLE/idx` AND `HC=8b` while leaving `+1.50 GiB` free margin!***  
*†Comparison vs `V35_zipf_12g` (`#269` audit): `V35_zipf_12g` (`2.547 bpw`, `9.55 GiB` experts alone → `11.86 GiB` trunk w/ `2.31 GiB` `Q8` dense!) spilled to UFS AND starved `63.4%` (`6,494`) of `gu` + `15.8%` (`1,622`) of `dn` down to `FNT4` (`47.5×` sensitivity spread). `V4_fitq_ram98g_zipf` puts the tempered floor at `t2` (zero `Q1_0`), funds `+0.5b/+1.0b` asymmetrically on the hottest/cliff `down_proj` matrices + top `128` `dn_outlier` (`L36.e17`, `L24.e247`, `L11.e154`, `L37.e88/6/12`, ...) at `t4` using FITQ's worst-domain objective (`0.7*max + 0.3*mean`) + PR `#10` in-place blended `Hq`, AND shrinks resident `dense+lm_head` from `2,370 MiB` → `1,682 MiB` (`−688 MiB`) to achieve **100% RAM residency (`0%` UFS expert misses)**!*  
*‡With `A_iq_v2`'s existing `W6_G64` kernel (`6.25b`) instead of `t6` (`6.03b`), add only `~+40 MiB` (zero new dense DSP kernel needed!).*  
*§Adding optional `W1_SIGN` `lm_head` draft shortlist adds `+60.6 MiB`; optional `blk.40` MTP `t2/t6` adds `+251.8 MiB` (`205 MB` routed + `59 MB` dense).*

---

## 3. Exact `FITQ SyAv` & `Q3` Bit Layout and Hexagon v81 HVX / Deep-HMX Math

### 3.1 Tile Geometry & Bit-Exact Decode (`hw_quant/v4/fitq_ref.h`)
- **`16×16` tiles** (`256` weights = `64` steps `t ∈ [0..63]` of `V = 4` consecutive cols: row `r = t >> 2`, col `c0 = (t & 3) << 2`).
- Circular **MSB-first** bit-stream of `B = 64 · kS` bits (`W_c = B / 32` `u32` words). Step `t` reads the `32`-bit window `x` ending immediately before bit `(t + 1) · kS mod B`.
- **`SyAv` (`t2`: `kS=8, 64 B`, byte-aligned; `t2p5`: `kS=10, 80 B`; `t3`: `kS=12, 96 B`):**
  ```c
  r1 = x * SYA_K[t & 3];       // {0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED}
  y  = r1 & 0x87878787u;
  r  = y * 0x11u + r1;         // Bit-exact mod 2^32 to: r1 + y + (y << 4)
  // 4 packed uint8 lanes q[0..3] in [0..255], c256 = 32347 (centre = 126.35546875)
  ```
- **`Q3` split-trellis (`t4`: `kS = 8c + 8f = 16, 128 B`, `q ∈ [0..57]`, `c256 = 7296`, `centre = 28.5`):** `16` coarse byte-aligned `u32` words + `16` fine `u32` words (`2b/wt`, `sc=1, delta=4`). Values lie in `[0..57] <= 127` (valid signed `int8` with **0 XOR ops**!).
- **Direct-`INT8` epilogue (`FORMAT.md` §9.3 & Issue `#1`):**
  - `u8 × s8` (`vrmpy.ub.b`): `y~_r = (256 * acc_u - c256 * sum_a) * (amax / 127) * unit * s_row[r] / 256`
  - Signed `s8 × s8` (`q_s = q_u ^ 0x80` for `SyAv`): replace `-32347 * sum_a` with **`+421 * sum_a`** (`0` rounding error — exact `int64` identity verified in self-test!).
- **Harmony HVX Lockstep Layout (`FITQ_TILE32`):** Transpose every `32` vertically consecutive `16×16` tiles from `u32[32][W]` to `u32[W][32]`. All `32` `uint32_t` lanes of one `128 B` HVX register process step `t` in lockstep, sharing the **exact scalar multiplier `SYA_K[t & 3]`** (note: `Q6_Vw_vmpyi_VwR` does not exist in HVX ISA; `hexagon-clang -mv81 -mhvx -mhvx-length=128B -O3` lowers 32-bit `x * K` to `vmpyieo(v.h, k.h)` + `vmpyie(v.w, k.uh)` — `2` MPY ops vs `4`, **`4` compiled VLIW packets/128w**!) and the **exact 4-byte packed `int8` activation word `a4`** (`Q6_Vw_vrmpyacc_VwVubRb`) — **zero LUT, zero `vgather`, zero cross-lane reduction in the inner loop!**
- **Rotation width:** `gate_up_proj` (`K=2048`): `rot_in ∈ {128, 512}` (shared `in_signs`), `rot_out ∈ {1, 128}`. `down_proj` (`K=512`): **`rot_in = 512`** (9 butterfly stages across 8 FP16 HVX regs `v0..v7`, 0 spills — crushes `L15`'s `133.91×` SwiGLU spike!) with **`rot_out = 128` + per-expert `out_signs`**.

### 3.2 Hexagon v81 HVX Instruction Count per `128` Weights (Theoretical — Pending `hexagon-sim --mv81`!)

Target DDR budget at `70 GB/s` across `8×` HVX @ `2.112 GHz` (`16.896 Gvec-cyc/s`):

| Codec | Bytes / 128w | DMA Budget (cyc/128w) | Window Extract (ops/128w) | Core Hash (ops/128w) | Dot Product (ops/128w) | Total Vec Ops / **MPY** per 128w | LUT / `vgather` | Direct `INT8` Deep-HMX (`~55 TOPS`)? |
|---|---:|---:|---|---|---|---:|:-:|:---|
| **`FITQ t2` (`SyAv`, Var. A `vmpyiacc`)** | `32 B` | `7.72` | `~2.75` (`0.25 vmem`+`vasl #8`+`vor`+unpack) | `3` (`vmpyi.w`, `vand`, `vmpyiacc.w #0x11`) | `1` (`vrmpyacc.ub.b`) | **`~6.75` / `3` MPY** | `0` | **YES** (`+1 vxor 0x80` if signed `s8` croton) |
| **`FITQ t2` (`SyAv`, Var. B shift-add)** | `32 B` | `7.72` | `~2.75` | `5` (`vmpyi.w`, `vand`, `vasl #4`, `2×vadd.w`) | `1` (`vrmpyacc.ub.b`) | **`~8.75` / `2` MPY** | `0` | **YES** (frees 1 MPY slot; `−60%` MPY vs `FNT-i8`) |
| **`FITQ t2p5` (`SyAv`, `kS=10`)** | `40 B` | `9.65` | `~3.31` (`0.31 vmem`+`vasl`+`vlsr`+`vor`) | `3` (`vmpyi.w`, `vand`, `vmpyiacc.w #0x11`) | `1` (`vrmpyacc.ub.b`) | **`~7.31` / `3` MPY** | `0` | **YES** (`+1 vxor 0x80` if signed `s8`) |
| **`FITQ t3` (`SyAv`, `kS=12`)** | `48 B` | `11.59` | `~3.38` (`0.38 vmem`+`vasl`+`vlsr`+`vor`) | `3` (`vmpyi.w`, `vand`, `vmpyiacc.w #0x11`) | `1` (`vrmpyacc.ub.b`) | **`~7.38` / `3` MPY** | `0` | **YES** (`+1 vxor 0x80` if signed `s8`) |
| **`FITQ t4` (`Q3`, `kS=8c+8f`)** | `64 B` | `15.45` | `~2.75` coarse + `~3.0` fine expand | `8` (`2×vmpyi.w`, `3×vand`, `vlsr`, `2×vadd.w`) | `1` (`vrmpyacc.b.b`) | **`~14.75` / `3` MPY** | `0` | **YES** (**`0` XOR ops**, `q ∈ [0..57]`) |
| **`FNT-i8` (`TRELLIS32`, live v3)** | `32.5–48.5 B` | `7.8–11.7` | `~2.5` (`vasl`+`vor`+planar) | `9–11` (`4×vmpyi.h`, `3×vavg.b:rnd`, xors/adds) | `1` (`vrmpyacc.b.b`) | **`~12.5–14.5` / `5` MPY** | `0` | **YES** (already signed `s8`) |

- **Deep-HMX INT8 prefill (`pp=128..512`) & speculative verify (`K=4..16`):** Unpacked `32 × 4B` `u8`/`s8` lanes write directly into VTCM staging and swizzle into `32×32` INT8 crotons (`vshuff`/`vdeal`, **zero `f32↔f16` conversion loop**, zero `vgather`), feeding Deep-HMX INT8 (`~55 TOPS`). The single scalar offset `−c256 · Σa` (or `+421 · Σa`) folds into the FP32 epilogue prior to `R_out⁻¹`. *(Verify actual dual-MPY v81 packet scheduling in `hexagon-sim --mv81` before committing kernel code — note `v81` throughput of `Q6_Vw_vmpyiacc_VwVwR` vs shift-add `vasl+2×vadd` determines whether Var. A or Var. B wins on real silicon!)*

---

## 4. Deliverables & Local Parity Self-Test (Unit Check Only — No Perf Claims)

All files live in `hw_quant/v4/`:
- `fitq_ref.h`: strict ISO C11 (`-std=c11 -O3 -Wall -Wextra -Werror`) table-free reference decoders (`t2`, `t2p5`, `t3`, `t4`), `FITQ_TILE32` lane decoder, HVX shift-add equivalence helper, and exact `int64` `u8×s8` vs `s8×s8` accumulator check.
- `fitq_syav_codecs.py`: Apache-2.0 PyTorch/NumPy reference + vectorized tail-biting beam-Viterbi encoder (exact pinned circular seam closure `assert s_end == s0`), `FWHT-{64,128,512,2048}`, per-expert `out_signs`, FITQ PR `#10` in-place blended expert Hessian, FP64 single-pass reverse `BlockLDLQ` (`block_size=16`), optional `h_out_diag` row weighting, and `post_ldlq_sv` closed-form row-scale refit.
- `colab_v4_fitq_pilot.py`: self-contained A100 Rule #1 ceiling pilot on real `Qwen/Qwen4-35B-A3B` layers `L00`, `L15` (`133.91×` worst SwiGLU spike), `L24` (cosine trough), `L36` (pinning `e=17`), outputting `GO_FITQ_V4` / `GO_FWHT512_FNTI8_HYBRID` / `NO_GO_STAY_V3`.

**Exact A100 Rule #1 Pilot Command (do NOT launch until idle A100 is assigned):**
```bash
# Fast ~3-min check:
python3 -u colab_v4_fitq_pilot.py --layers 0,15,24,36 --n-experts 2 --codes t2,t2p5,t3 --beam 16 --out-json /content/v4_fitq_pilot_report.json
# Standard ~8-min gate (exact t2 256-branch beam=32):
python3 -u colab_v4_fitq_pilot.py --layers 0,15,24,36 --n-experts 4 --codes t2,t2p5,t3 --beam 32 --branch-cap 256 --out-json /content/v4_fitq_pilot_report.json
```

**Local Synthetic Parity Self-Test (`gcc -std=c11 -O3 -Wall -Wextra -Werror`, `64` tiles = `16,384w`/codec):**
- `t2` (`64 B/tile`), `t2p5` (`80 B/tile`), `t3` (`96 B/tile`), `t4` (`128 B/tile`): **`max_abs = 0`**, **`hvx_mism = 0`**, **`tile32_mism = 0`**, **`u8_vs_s8_dot_mism = 0`** across all 4 codecs (`65,536/65,536` weights exact!).
- Empirical random-state distribution: `SyAv` mean `126.42–127.13` (normative `126.36`), range `[0, 255]`; `t4` mean `28.51` (normative `28.50`), range `[0, 57]`.
- `FWHT-{64, 128, 512}` orthonormal round-trip error `< 1e-6`.
- End-to-end `BlockLDLQ` + tail-biting beam-Viterbi + `fitq_ref.h` C11 decode round-trip: **`max_u8_diff = 0`** on all 4 codecs (`t2/t2p5/t3/t4`, FP32 `W_dq` diff `0.00e+00 .. 1.86e-08`).
