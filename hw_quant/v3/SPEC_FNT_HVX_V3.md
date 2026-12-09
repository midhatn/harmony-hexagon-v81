# Harmony Quant v3 — Table-Free HVX-Native Integer Trellis (`FNT-i8`) & `FNT-k/512` Spec

> **Status:** Draft spec + self-contained Colab `H100`/`A100`/`G4` pilot & 40-layer encoder ready (`hw_quant/v3/`).  
> **ABI Hygiene:** **0 edits** to `include/q4_format.h` (draft enum IDs proposed below for `@arch-spec` approval *only after* the real-tensor 3-layer pilot clears the Rule #1 gate).  
> **Immutability:** `hw_quant/out/` (v1) and `hw_quant/out_v2/` (v2) untouched; HF upload (`MidhatN/Qwen4-35B-A3B-HexagonV81`) held pending v3 (`#204`).  
> **License:** Clean-room **Apache-2.0** (zero GPL/QTIP source; cites `turbo-tan/tqllm` `@Scoobylolo` Apache-2.0 verbatim `fnt-c2w16-v1` math and independent 16-bit odd multipliers for `fnt-hvx-i8-v1`).

---

## 1. Motivation: Breaking the UFS 4.1 Cold-Miss Wall on 16 GB Redmagic 11 Pro

Live SM8850 silicon measurements (`#203`/`#204`) show **`W4_max_v2`** (`21.23 GB`, `41–50%` RAM fit) spending **`147.7 ms/tok` on `moe_miss`** (UFS 4.1 `3.55 GB/s`), whereas `lm_head` hits **`58.9 GB/s` (`9.1 ms/tok`)**. Uniform scalar `W3_G64` (`A_iq_v2`, `16.79 GB`) reaches `KLD = 0.14100` (near the Shannon distortion floor for 7-level mid-riser scalar quant).

Table-free tail-biting bitshift trellis codecs (`L=16`, `G=512`, `k ∈ {4..8}` bits/pair → `2.031–4.031 bpw`) gain **`+2.0 to +2.6 dB`** Gaussian rate-distortion over scalar `W2/W3/W4_G64` **with zero LUT / zero `vgather`**, shrinking routed experts from `16.00 GiB` to **`8.00–11.50 GiB` (`72–100%` RAM residency under `9.0–10.5 GiB` `dma40`!)** — cutting `0.250 → 0.03125 bpw` scale overhead (`−881 MB`!).

- **Why verbatim `tqllm` `fnt-c2w16-v1` is ALU-bound on Hexagon v81 HVX:** Its 32-bit FP16 hash requires **`10–12` HVX MPY ops / 128w** (`22.8–27.3 GB/s` = `11.2–14.0 ms/tok` active vs `3.4–6.7 ms/tok` uDMA) and cannot use `vrmpy.b.b` or `Deep-HMX 64C int8`!
- **Our clean-room HVX-native `fnt-hvx-i8-v1` (`FNT-i8`) solution:** Replaces the 32-bit FP16 hash with **16-bit `vmpyi.h` + exact zero-bias `vavg(Vu.b, Vv.b):rnd` Irwin-Hall(4) signed `int8`** (`128` weights fit in **1 single 128B HVX register!**), feeding directly into:
  - **HVX `vrmpy.b.b`** (`1` MPY op / 128w → **`4–5` total MPY ops / 128w**, **`~70–95 GB/s` DDR-bound!**)
  - **Deep-HMX 64C `int8`** crotons (zero FP16→INT8 requant on `arm5`/`arm6` prefill!)
  - **ARM64 Oryon NEON** (`vmulq_u16` + `vrhaddq_s8` + `vdotq_s32`, **`~3.5–4×` faster** than verbatim FP16 `FNT`!)

---

## 2. Exact Hash Specifications (`hw_quant/v3/fnt_ref.h`)

All three codecs share `L = 16`-bit circular sliding window `w ∈ [0, 65535]`, `k ∈ {4, 5, 6, 7, 8}` bits per weight pair (`64` pairs = `128` weights per circular stream, `4` streams per `G = 512` shared biased FP16 scale with `scale_exp_bias = +7`).

1. **`fnt_c2w16` (verbatim Apache-2.0 `tqllm` `fnt-c2w16-v1`, FP16):**
   - `y = (w * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFF`
   - `z = y * 0x2C1B3C6D + 0x9E3779B9`, `z2 = z * 0x297A2D39 + 0x7F4A7C15`
   - `out = __hadd2((z & 0x8FFF8FFF) ^ 0x3B603B60, (z2 & 0x8FFF8FFF) ^ 0x3B603B60)`
2. **`fnt_i8_4mpy` (clean-room `fnt-hvx-i8-v1`, `4× vmpyi.h + 1× vrmpy.b.b = 5 MPY / 128w`):**
   ```c
   uint16_t x0 = w ^ (w >> 8);
   uint16_t a  = x0 * 0x9E37u + 0x7F4Au;   // vmpyi.h + vadd.h (1 MPY)
   uint16_t b  = (a ^ (a >> 8)) * 0xC2B5u + 0x517Du; // (1 MPY)
   uint16_t c  = (b ^ (b >> 8)) * 0x85EBu + 0x27D5u; // (1 MPY)
   uint16_t d  = (c ^ (c >> 8)) * 0xB4C9u + 0x369Bu; // (1 MPY)
   // Treat 64x u16 as 128x signed int8 bytes; vavg.b:rnd == (x+y+1)>>1 has E = 0.0000 EXACT!
   s1 = vavg(a.b, b.b):rnd;   s2 = vavg(c.b, d.b):rnd;   q = vavg(s1, s2):rnd;
   // Dot product: Vacc.w += vrmpy(q.b, Vx.b) (1 MPY for all 128 weights!)
   ```
3. **`fnt_i8_3mpy` (clean-room `fnt-hvx-i8-3m`, `3× vmpyi.h + 1× vrmpy.b.b = 4 MPY / 128w`):**
   - Replaces the 4th `vmpyi.h` with `d = (a ^ bswap16(c)) + 0x3C6Eu` (`0` MPY!).

---

## 3. Unit-Test Sanity Check: Codebook Stats & Exact `N(0,1)` Tail-Biting Viterbi SQNR

> **Disclaimer (Engineering Guardrail #1):** The numbers below are **synthetic unit-Gaussian `N(0,1)` codec verification tests** (`16 × 512 = 8,192` weights, `warm=32,32`, `n_scales=3`, pinned tail-biting seam closure) confirming bit-exact math and theoretical parity — **NOT** real-model performance justification. Real-tensor `Qwen/Qwen4-35B-A3B` H-SQNR is gated by `colab_v3_pilot.py` on `L00 / L24 / L36`.

### Codebook Statistics (`65,536 × 2` pairs)
| Codec | Mean (DC bias) | Std | Max `\|z\|` | Kurtosis | Pair Corr `r` | Unique Pairs | MPY / 128w (incl. dot) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fnt_c2w16` (FP16) | `+0.00013` | `1.245` | `3.19` | `2.880` | `+0.00079` | `65,488` | `10` (`12` w/ `vadd.qf16`) |
| **`fnt_i8_4mpy` (`s8`)** | **`+0.00044`** | `36.936` | `3.28` | `2.705` | `+0.00293` | `22,331` | **`5`** (`4 vmpyi.h + 1 vrmpy`) |
| **`fnt_i8_3mpy` (`s8`)** | `+0.07146` | `36.941` | `3.25` | `2.687` | `+0.00217` | `22,344` | **`4`** (`3 vmpyi.h + 1 vrmpy`) |

### Measured Unit-Gaussian `N(0,1)` Tail-Biting Viterbi SQNR (`dB`, `G = 512`, `n_scales = 3`)
| Codec | `k=4` (`2.031b`) | `k=5` (`2.531b`) | `k=6` (`3.031b`) | `k=7` (`3.531b`) | `k=8` (`4.031b`) |
|---|---:|---:|---:|---:|---:|
| *`tqllm` published `fnt-c2w16-v1` ref* | *`11.46 dB`* | *`14.39 dB`* | *`17.30 dB`* | *`20.09 dB`* | *`22.84 dB`* |
| `fnt_c2w16` (ours, pinned seam) | `11.57 dB` | `14.46 dB` | `17.45 dB` | `20.28 dB` | `23.14 dB` |
| **`fnt_i8_4mpy` (5 MPY, `int8`)** | **`11.59 dB`** | **`14.53 dB`** | **`17.40 dB`** | **`20.31 dB`** | **`23.16 dB`** |
| **`fnt_i8_3mpy` (4 MPY, `int8`)** | `11.56 dB` | `14.43 dB` | `17.37 dB` | `20.27 dB` | `23.02 dB` |
| *Optimal clipped Mid-Riser `G=64` ref* | *`9.45 dB` (`2.25b`)* | — | *`14.80 dB` (`3.25b`)* | — | *`20.57 dB` (`4.25b`)* |

- **Key finding:** **`fnt_i8_4mpy` matches/beats verbatim FP16 `fnt_c2w16` on 4 of 5 bit-widths** (`+0.02, +0.07, −0.05, +0.03, +0.02 dB`) at **half the HVX MPY ops**! Even 4-MPY `fnt_i8_3mpy` stays within `0.01–0.12 dB`!
- **Correlated `BlockLDLQ` (`k=6`, `K=1024`, `--damp-form median`):** `RTN = 17.38 dB → LDLQ+globalH = 18.69 dB (+1.31 dB)`.
- **C11 `fnt_ref.h` parity (`gcc -std=c11 -O3 -Wall -Wextra -Werror`):** **`15/15` `(codec × k)`** on BOTH row-major AND `TRELLIS32` layouts = **`0 ULP` diff** vs Python!

---

## 4. `Q4_LAYOUT_HVX_TRELLIS32` Lane-Transposed Tile Layout (Zero Unaligned Bit Extract!)

In verbatim row-major `FNT-k/512`, unaligned `k ∈ {5,6,7}` streams take `16–20` HVX ops per 128w just to extract overlapping 16-bit windows. `Q4_LAYOUT_HVX_TRELLIS32` eliminates all unaligned bit extraction with **zero extra bytes** (`32 × (2 + 32k) = 64 + 1024k B` per `32 × 512` tile; every `2048 × 512` matrix is an exact multiple of `4,096 B` `O_DIRECT`!):

- **Two 64-stream planar halves** `h ∈ {0, 1}` (`h=0`: rows `0..31` × streams `0,1`; `h=1`: rows `0..31` × streams `2,3`; `lane = r*2 + (st & 1)`):
  - `lo4[64][32]` (`2,048 B`): step `p=0..63`, byte `j` = `lo4(lane 2j) | (lo4(lane 2j+1) << 4)`.
  - If `k > 4`, `(k − 4)` planar 1-bit masks, each `64 × 8 = 512 B` (`lane` = bit index, LSB-first).
- **Trailing `scales[32]` (`64 B`):** 32 biased FP16 scales (`scale_exp_bias = +7`), one per row `r = 0..31`.
- **HVX decode inner loop:** All 64 lanes sit inside **1 single 128B HVX `uint16` register `Vw`**. Advancing all 64 streams by 1 step takes only **`Vw = vasl(Vw, k) | sym_vec`** (`2` ALU ops for every `k ∈ {4..8}`!).

---

## 5. Draft Non-Breaking `include/q4_format.h` Proposal (for `@arch-spec`, NOT YET APPLIED)

Current `q4_qtype_t` ends at `Q4_QT_HVX_W1_SIGN = 49`; `q4_layout_mode_t` ends at `Q4_LAYOUT_HVX_TILE32 = 5`:

```c
/* Proposed additions ONLY after colab_v3_pilot.py clears Rule #1 gate: */
Q4_QT_FNT4_512          = 50, /* fnt-c2w16-v1,  blk=512, 130 B (2.03125 bpw) */
Q4_QT_FNT5_512          = 51, /* fnt-c2w16-v1,  blk=512, 162 B (2.53125 bpw) */
Q4_QT_FNT6_512          = 52, /* fnt-c2w16-v1,  blk=512, 194 B (3.03125 bpw) */
Q4_QT_FNT7_512          = 53, /* fnt-c2w16-v1,  blk=512, 226 B (3.53125 bpw) */
Q4_QT_FNT8_512          = 54, /* fnt-c2w16-v1,  blk=512, 258 B (4.03125 bpw) */
Q4_QT_HVX_FNTI8_4_512   = 55, /* fnt-hvx-i8-v1, blk=512, 130 B (2.03125 bpw) */
Q4_QT_HVX_FNTI8_5_512   = 56, /* fnt-hvx-i8-v1, blk=512, 162 B (2.53125 bpw) */
Q4_QT_HVX_FNTI8_6_512   = 57, /* fnt-hvx-i8-v1, blk=512, 194 B (3.03125 bpw) */
Q4_QT_HVX_FNTI8_7_512   = 58, /* fnt-hvx-i8-v1, blk=512, 226 B (3.53125 bpw) */
Q4_QT_HVX_FNTI8_8_512   = 59, /* fnt-hvx-i8-v1, blk=512, 258 B (4.03125 bpw) */

Q4_LAYOUT_HVX_TRELLIS32 = 6   /* 32-row lane-transposed 64-stream planar tile */
```
*(No existing struct size, offset, or enum changes — 100% backwards-compatible with v1/v2 `.q4rm` containers!)*

---

## 6. 16 GB Redmagic 11 Pro (`dma40`) Allocation & Residency Plan (`--dry-run-alloc` verified)

Every routed expert across all 4 profiles is an exact `4,096 B` multiple and `<= 2,088 KiB <= 2,176 KiB` VTCM double-buffer slot! Applies `tqllm fnt.md` shallow-`gu` → deep-`dn` shift and keeps top outlier `down_proj` (always incl. `L36.e17`) in `Q8_G64` (per `PR #135`). Assumes `0.40 GiB` KV/DF2/scratch.

| Profile | Avg Exp BPW | Exp Size (`GiB`) | Trunk (`GiB`, w/ dense+lm) | Full `.q4rm` (`GB`, w/ emb+MTP) | `MaxExp` | Fit @ `9.0 GiB` | Fit @ `10.5 GiB` | `Q8` `down` | Est. Harmony KLD* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`V3_res_9g`** | `2.133` | **`8.00`** | **`9.64`** | `11.85` | `1,576 KiB` | **`87.0%`** | **`100.0%`!** | `32` | `0.115–0.160` |
| **`V3_bal_11g` ★** | `2.559` | **`9.60`** | **`11.24`** | `13.57` | `1,704 KiB` | **`72.5%`** | **`88.1%`** | `64` | **`0.075–0.100`** |
| **`V3_iq_13g`** | `3.068` | `11.50` | `13.48` | `15.98` | `1,832 KiB` | `57.5%` | `70.6%` | `128` | `0.045–0.062` |
| **`V3_max_17g`** | `4.066` | `15.25` | `17.56` | `20.36` | `2,088 KiB` | `41.2%` | `51.1%` | `256` | `0.032–0.044` |
| *`W4_max_v2` (meas.)* | *`4.283`* | *`16.06`* | *`19.78`* | *`21.23`* | *`2,144 KiB`* | *`41%`* | *`50%`* | *`256`* | *`0.06486` (meas.)* |
| *`A_iq_v2` (meas.)* | *`3.268`* | *`12.26`* | *`15.64`* | *`16.79`* | *`1,632 KiB`* | *`56%`* | *`68%`* | *`0`* | *`0.14100` (meas.)* |

*\*Estimated until `colab_v3_pilot.py` + 40L true-BF16 eval complete.*

---

## 7. Colab `H100` / `A100` / `G4` Execution Commands

Upload `hw_quant/v3/{fnt_codecs.py,colab_v3_pilot.py,colab_v3_encode_40l.py}` into `/content/v3/`:

```bash
pip -q install -U huggingface_hub safetensors torch numpy ninja
# Step 1: 15-min Rule #1 Real-Tensor Pilot Gate (L00, L24 trough, L36 incl. e17; < 12 GB disk!)
python3 -u /content/v3/colab_v3_pilot.py \
  --layers 0,24,36 --n-experts 8 --k-list 4,5,6,7,8 \
  --codecs fnt_c2w16,fnt_i8_4mpy,fnt_i8_3mpy --n-scales 3 --warm-ab 32,32 \
  --out-json /content/v3_pilot_report.json --verbose-cuda

# Step 2 (ONLY if verdict == GO_FNT_I8_* and hexagon-sim <= 12 pcyc/128w!): Full 40L Encode
# Auto-JIT-compiles fnt_viterbi_kernel CUDA C++ w/ exact pinned tail-biting seam closure!
python3 -u /content/v3/colab_v3_encode_40l.py \
  --profile V3_bal_11g --codec fnt_i8_4mpy --layout trellis32 \
  --fwht 128 --damp-form median --n-scales 3 --warm-ab 32,32 \
  --out-dir /content/harmony_v3_out --cache-dir /tmp/harmony_v3_cache
```

**Rule #1 Go/No-Go Ship Criteria:**
- `colab_v3_pilot.py` returns `GO_FNT_I8_4MPY` (or `GO_FNT_I8_3MPY`): mean real-tensor `k=6` (`3.03 bpw`) H-SQNR **`>= +1.5 dB`** over `W3_G64` **AND** retains **`>= 85%`** of verbatim `fnt_c2w16` gain.
- Companion `hexagon-sim --mv81` microbenchmark confirms **`<= 12 pcyc/128w`** (`>= 70 GB/s` @ 8× HVX, DDR-bound).
- If neither holds, report negative result transparently and remain on Harmony Quant v2 (`W4_max_v2` / `A_iq_v2`).
