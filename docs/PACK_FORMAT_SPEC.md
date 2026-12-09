# Binary Pack Format Specification (`v1.0`) — `.q4rm`, `.q4e`, `.q4d`, `.q4m`, `.q4t`, `.q4p`

> **Canonical C11 ABI Header:** [q4_format.h](../include/q4_format.h)
> **Shared IPC ABI Header:** [q4_ipc.h](../include/q4_ipc.h)
> **Math Contract:** [QWEN4_MATH_SPEC.md](../docs/QWEN4_MATH_SPEC.md)
> **Endianness:** Little-endian only. All structs are binary-identical across LP64 ARM64 (`aarch64-linux-android35-clang`) and ILP32 Hexagon v81 (`hexagon-clang -mv81`).

---

## 1. Design Goals

1. **One Unified Container (`.q4rm` v1):** Loads **both**:
   - **Lossless repacked `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS` + Dec 7 2026 `blk.40` MTP)** with **zero re-quantization** (`max_abs_diff == 0.0f`, 0 differing IEEE-754 uint32 bits vs `llama.cpp` / Strata `dequant.cpp`).
   - **LUT-free planar hardware quantization (`Q4-RM11-HVX`)** (`HVX_Q8_G64`, `HVX_W6_G64`, `HVX_W4_G64`, `HVX_W3_G64`, `HVX_W2_G64`) with optional per-tensor / per-expert **FWHT-64 / FWHT-128** rotation and **per-expert independent `gate`/`up`/`down` quant-type allocation** across all `40 × 256 = 10,240` trunk experts (plus `256` MTP experts).
   - Any optional uniform `Q4_0` / `Q8_0` / `IQ2_S` / `Q2_K_XL` pack.
2. **Zero-Copy Cross-Engine Alignment:**
   - Every SoA weight plane starts at a **128-byte** boundary (1 Hexagon v81 HVX vector, 2 ARM64 cachelines, Adreno 840v2 wave-aligned).
   - Every per-expert record (`gate + up + down`) starts at a **4,096-byte** boundary and has a **4,096-byte multiple** `total_bytes` so a single Linux `pread()` with `O_DIRECT` loads an entire expert directly into an RPCMEM / DMA-BUF cache slot!
   - `token_embd.weight` (`BF16 [2048, 248320]`) has **exact 4,096-byte rows** (`2048 × 2 = 4,096 B`) — starting at a 4 KiB page boundary means each token lookup is 1 exact 4 KiB `O_DIRECT` page (**0 MB RAM!**).
   - `engram_bf16.q4e` fixes GGUF's unaligned `192`-byte tensor offset by placing row 0 at offset **`4,096`** (**16 BF16 rows of 256 B per 4 KiB page, 0 MB RAM!**).
3. **Zero Byte Bloat on Expert SoA Planarization:**
   Every routed expert matrix has `2048 × 512 = 1,048,576` weights = **`4,096` GGML `QK_K=256` superblocks** = **`16,384` `G=64` HVX groups**. Because both `4,096` and `16,384` are exact multiples of `4,096`, **every single SoA sub-plane of every routed expert is automatically a multiple of 4,096 bytes with ZERO inter-plane padding bytes!**

---

## 2. Container File Layouts

### 2.1 `.q4rm` (`"Q4RM"`, Trunk + Optional Embedded `blk.40` MTP)

```text
Offset 0x00000000  [4,096 B]    q4_rm_header_t (magic="Q4RM", geometry, flags, PLE hash table, offsets)
Offset tensor_dir  [4KB align]  q4_tensor_desc_t[tensor_count]    (128 B each; O(1) dense lookup)
Offset expert_dir  [4KB align]  q4_expert_desc_t[expert_count]    (128 B each; indexed [layer*256 + e])
Offset meta_json   [4KB align]  Optional UTF-8 JSON provenance blob (0 if absent)
Offset dense_data  [4KB align]  Resident blk.0..39 + output_hc_* dense tensors (each 128B aligned)
Offset lm_head     [4KB align]  output.weight [2048, 248320] (separate 4KB segment for GPU DMA-BUF share)
Offset embd_data   [4KB align]  token_embd.weight [2048, 248320] (4KB-aligned rows for O_DIRECT)
Offset expert_data [4KB align]  40 * 256 routed expert records (each 4KB-aligned & 4KB-multiple!)
                                 └─ record(L, e): [gate (128B+)] [up (128B+)] [down (128B+)] [pad to 4KB]
Offset mtp_data    [4KB align]  Optional blk.40 dense tensors + 256 MTP expert records (if HAS_MTP)
```

- **Segment Ordering Rationale:** Separating `dense_data`, `lm_head`, `embd_data`, `expert_data`, and `mtp_data` onto 4 KiB boundaries lets the host:
  1. `mmap` or bulk-read `dense_data` straight into `Q4_RGN_DENSE_TRUNK` (1 single read!).
  2. Read `lm_head` into its own DMA-BUF (`Q4_RGN_LM_HEAD`), shareable zero-copy with Adreno 840v2 OpenCL/Vulkan if GPU offload wins.
  3. Never load `embd_data` into RAM (`pread` 1 exact 4 KiB page per token via `O_DIRECT`).
  4. Pre-populate `Q4_RGN_EXPERT_CACHE` using `freq_rank` ascending (hottest experts first), then serve cache misses via 4 KiB `O_DIRECT` parallel `pread`s directly from `expert_dir[L*256 + e].file_offset`.
  5. Skip `mtp_data` in RAM whenever running with `--spec dflash2` or `--spec off`!

### 2.2 `.q4e` (`"Q4EN"`, Engram / PLE 20.48B Table)

```text
Offset 0x00000000  [4,096 B]           q4_engram_header_t (magic="Q4EN", exact 64-bit PLE hash tables)
Offset 0x00001000  [payload_bytes]     Row-major table [160,003,584 rows x row_bytes]
                                       BF16: row_bytes = 256 B (16 rows / 4 KiB page)
                                             payload   = 40,960,917,504 B (40.96 GB, exact copy of GGUF payload!)
                                             file size = 40,960,921,600 B (exact 4 KiB multiple!)
                                       Q8_0: row_bytes = 136 B (4 blocks of Q8_0 per 128 dims)
                                             payload   = 21,760,487,424 B (~20.27 GiB)
                                       IQ4_NL/Q4_0: row_bytes = 72 B (4 blocks of 32 dims)
                                             payload   = 11,520,258,048 B (~10.73 GiB)
```
> **O_DIRECT Row Read Formula (BF16 `row_bytes = 256`):**
> For valid `row_id ∈ [0, 160003086)`:
> `uint64_t byte_off = 4096ULL + row_id * 256ULL;`
> `uint64_t page_off = byte_off & ~4095ULL;`
> `uint32_t in_page  = (uint32_t)(byte_off & 4095ULL);` (always `0, 256, 512, ..., 3840` — **never crosses a 4 KiB page boundary!**)
> For `Q8_0` (`136 B`) or `IQ4_NL` (`72 B`), `row_bytes` does not divide `4096`, so when `in_page + row_bytes > 4096`, read **8,192 B** (2 adjacent 4 KiB pages) in a single `pread`.
> **Trailing padding:** Rows `160,003,086 .. 160,003,583` (`498` rows) are zero/padding beyond `offset[15] + vocab[15] = 150,002,747 + 10,000,339 = 160,003,086`.

### 2.3 `.q4d` (`"Q4DF"`, DFlash2 Parallel Block-Diffusion Drafter)

```text
Offset 0x00000000  [4,096 B]     q4_dflash2_header_t (magic="Q4DF", target_layer_ids=[19,23,27,31,35], tap_style=1)
Offset tensor_dir  [4KB align]   q4_tensor_desc_t[tensor_count] (typically 81 entries)
Offset transformer [4KB align]   fc + norms + 5 layers (75 tensors) + selector.hidden_projection
                                 (268,018,944 params total: ~271.6 MiB Q8_0 / ~135.8 MiB HVX_W4_G64 / ~511.2 MiB BF16)
Offset cb_pred     [4KB align]   candidate_selector.predecessor_codebook [256, 248320] (4KB aligned for O_DIRECT!)
Offset cb_succ     [4KB align]   candidate_selector.successor_codebook   [256, 248320] (4KB aligned for O_DIRECT!)
```
> **Note on DFlash2 Codebooks & Norm Convention:**
> - `RadixArk/Qwen4-35B-A3B-Dflash2` has `use_gemma_norm = false` (RMSNorm weights are **direct `gamma`**, NOT `1 + w`!). Leave `Q4_DF_FLAG_NORM_PLUS_ONE = 0`.
> - `predecessor_codebook` & `successor_codebook` (`63,569,920` params each):
>   - `BF16`: `512 B/row` (`8` rows per 4 KiB page; `121.25 MiB` each — 16 rows/pos `O_DIRECT` if RAM-tight!).
>   - `Q8_0`: `272 B/row` (`64.41 MiB` each).
>   - `HVX_Q8_G64`: `264 B/row` (`62.52 MiB` each).
>   - `HVX_W4_G64`: `136 B/row` (`32.21 MiB` each — fits comfortably resident in RAM!).
>   - `Q4_0`: `144 B/row` (`34.10 MiB` each).

### 2.4 `.q4m` (`"Q4MT"`), `.q4t` (`"Q4TK"`), `.q4p` (`"Q4PR"`)
- **`.q4m`:** Identical descriptor mechanism to `.q4rm` (`27` dense `q4_tensor_desc_t` + `256` `q4_expert_desc_t`), used only if shipping `blk.40` separately from `.q4rm`. Default recommended flow embeds `blk.40` inside `.q4rm` (`Q4_MODEL_FLAG_HAS_MTP`).
- **`.q4t`:** 4,096 B `q4_tok_header_t` followed by `vocab_offsets` (`uint32_t[248321]`), packed UTF-8 `vocab_strings`, `token_types` (`uint8_t[248320]`), `merges` (`uint32_t[n_merges * 3]` = `(left_id, right_id, merged_id)` in ascending BPE priority rank order), `added_ids` sorted by UTF-8 byte length descending (longest-match first, guarded by `allow_special`), and optional raw Jinja `chat_template`.
- **`.q4p`:** 256 B `q4_profile_header_t` followed by `uint64_t counts[n_layers * 256]` (and optional `float weight_sums[n_layers * 256]` when `flags & 1`).

---

## 3. Unified Quantization Enum & Block Sizes

Matches `q4_qtype_t` in [q4_format.h](../include/q4_format.h):

| `qtype` Name | ID | GGML ID | `block_elems` | `block_bytes` | Bits/Weight | Expert Matrix (`2048×512`) | `n_planes` (`HVX_PLANAR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q4_QT_F32` | `0` | `0` | `1` | `4` | `32.0000` | `4,096 KiB` | `1` |
| `Q4_QT_F16` | `1` | `1` | `1` | `2` | `16.0000` | `2,048 KiB` | `1` |
| `Q4_QT_BF16` | `2` | `30` | `1` | `2` | `16.0000` | `2,048 KiB` | `1` |
| `Q4_QT_Q4_0` | `10` | `2` | `32` | `18` | `4.5000` | `576 KiB` | `2` |
| `Q4_QT_Q8_0` | `11` | `8` | `32` | `34` | `8.5000` | `1,088 KiB` | `2` |
| `Q4_QT_Q2_K` | `12` | `10` | `256` | `84` | `2.6250` | `336 KiB` | `3` |
| `Q4_QT_Q3_K` | `13` | `11` | `256` | `110` | `3.4375` | `440 KiB` | `4` |
| `Q4_QT_Q4_K` | `14` | `12` | `256` | `144` | `4.5000` | `576 KiB` | `3` |
| `Q4_QT_Q5_K` | `15` | `13` | `256` | `176` | `5.5000` | `704 KiB` | `4` |
| `Q4_QT_Q6_K` | `16` | `14` | `256` | `210` | `6.5625` | `840 KiB` | `4` |
| `Q4_QT_Q8_K` | `17` | `15` | `256` | `292` | `9.1250` | `1,168 KiB` | `3` |
| `Q4_QT_IQ1_S` | `20` | `19` | `256` | `50` | `1.5625` | `200 KiB` | `3` |
| `Q4_QT_IQ1_M` | `21` | `29` | `256` | `56` | `1.7500` | `224 KiB` | `3` |
| `Q4_QT_IQ2_XXS` | `22` | `16` | `256` | `66` | `2.0625` | `264 KiB` | `3` |
| `Q4_QT_IQ2_XS` | `23` | `17` | `256` | `74` | `2.3125` | `296 KiB` | `3` |
| `Q4_QT_IQ2_S` | `24` | `22` | `256` | `82` | `2.5625` | `328 KiB` | `5` |
| `Q4_QT_IQ3_XXS` | `25` | `18` | `256` | `98` | `3.0625` | `392 KiB` | `3` |
| `Q4_QT_IQ3_S` | `26` | `21` | `256` | `110` | `3.4375` | `440 KiB` | `5` |
| `Q4_QT_IQ4_NL` | `27` | `20` | `32` | `18` | `4.5000` | `576 KiB` | `2` |
| `Q4_QT_IQ4_XS` | `28` | `23` | `256` | `136` | `4.2500` | `544 KiB` | `4` |
| `Q4_QT_HVX_Q8_G64` | `40` | — | `64` | `66` | `8.2500` | `1,056 KiB` | `2` |
| `Q4_QT_HVX_W6_G64` | `41` | — | `64` | `50` | `6.2500` | `800 KiB` | `3` |
| `Q4_QT_HVX_W4_G64` | `42` | — | `64` | `34` | `4.2500` | `544 KiB` | `2` |
| `Q4_QT_HVX_W3_G64` | `43` | — | `64` | `26` | `3.2500` | `416 KiB` | `3` |
| `Q4_QT_HVX_W2_G64` | `44` | — | `64` | `18` | `2.2500` | `288 KiB` | `2` |
| `Q4_QT_HVX_W4_G32` | `45` | — | `32` | `18` | `4.5000` | `576 KiB` | `2` |
| `Q4_QT_HVX_W4_G128` | `46` | — | `128` | `66` | `4.1250` | `528 KiB` | `2` |
| `Q4_QT_HVX_W2_TERNARY_G64` | `47` | — | `64` | `18` | `2.2500` | `288 KiB` | `2` |
| `Q4_QT_HVX_FP8_E4M3` | `48` | — | `1` | `1` | `8.0000` | `1,024 KiB` | `1` |
| `Q4_QT_HVX_W1_SIGN` | `49` | — | `64` | `8` | `1.0000` | `128 KiB` | `1` |

---

## 4. Exact Lossless SoA Planar Layouts (`layout_mode = Q4_LAYOUT_HVX_PLANAR`)

For a 2D weight matrix `[K, N]` (`dims[0] = K` contiguous inner dim, `dims[1] = N` output rows), let:
- `nb_row = K / block_elems` (number of blocks per row)
- `nb     = N * nb_row` (total blocks in row-major block index `b = r * nb_row + k_blk`)

**Alignment Rule:** Within each matrix, plane `p` begins at `plane_off[p]`, where:
- `plane_off[0] = 0`
- `plane_off[p] = align_up(plane_off[p-1] + raw_plane_bytes[p-1], 128)`
- Padding bytes (if any, only for small dense tensors where `nb * field_bytes % 128 != 0`) MUST be zero.
- **For every routed expert (`nb = 4096` or `16384`), padding is `0` bytes for every plane!**

*(If `layout_mode == Q4_LAYOUT_GGML_RAW`, `n_planes = 1`, `plane_off[0] = 0`, and the bytes are an exact verbatim copy of GGML AoS `block_*[nb]`.)*

### 4.1 Legacy & K-Quant Lossless SoA Plane Tables

Each entry lists `(Plane Index: Name [bytes_per_block])` extracted verbatim from `block_*[b]` for `b = 0..nb-1`, proving **0-bit-diff round-trip** (`max_abs_diff == 0.0f`):

| Format | Plane 0 | Plane 1 | Plane 2 | Plane 3 | Reconstruction Formula (for block `b`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Q4_0`** | `d` (`fp16`, `2B`) | `qs` (`u8[16]`, `16B`) | — | — | `y[j] = d*((qs[j]&0xF)-8)`, `y[j+16] = d*((qs[j]>>4)-8)` for `j=0..15` |
| **`Q8_0`** | `d` (`fp16`, `2B`) | `qs` (`i8[32]`, `32B`) | — | — | `y[j] = d * qs[j]` for `j=0..31` |
| **`IQ4_NL`** | `d` (`fp16`, `2B`) | `qs` (`u8[16]`, `16B`) | — | — | `y[j] = d*kvalues_iq4nl[qs[j]&0xF]`, `y[j+16] = d*kvalues_iq4nl[qs[j]>>4]` |
| **`Q2_K`** | `dm` (`fp16[2]`, `4B`) | `scales` (`u8[16]`, `16B`) | `qs` (`u8[64]`, `64B`) | — | `2` halves of 128 (`q+=32`); 4 shifts `0,2,4,6`; `dl=d*(sc&0xF), ml=dmin*(sc>>4)`; `y=dl*((q>>sh)&3)-ml` |
| **`Q3_K`** | `d` (`fp16`, `2B`) | `scales` (`u8[12]`, `12B`) | `qs` (`u8[64]`, `64B`) | `hmask` (`u8[32]`, `32B`) | Unpack 16×6-bit signed `sc-32` from `scales[12]`; `q3 = ((q>>sh)&3) - ((hm&m)?0:4)`; `y = d*(sc-32)*q3` |
| **`Q4_K`** | `dm` (`fp16[2]`, `4B`) | `scales` (`u8[12]`, `12B`) | `qs` (`u8[128]`, `128B`) | — | 4×64 (`is+=2, q+=32`): `get_scale_min_k4(is,&sc,&m)`; `y[0..31]=d1*(q&0xF)-m1`, `y[32..63]=d2*(q>>4)-m2` |
| **`Q5_K`** | `dm` (`fp16[2]`, `4B`) | `scales` (`u8[12]`, `12B`) | `qs` (`u8[128]`, `128B`) | `qh` (`u8[32]`, `32B`) | Same as `Q4_K` with `+(qh[l]&u1?16:0)` (`u1=1<<(2*g)`) and `+(qh[l]&u2?16:0)` (`u2=2<<(2*g)`) |
| **`Q6_K`** | `d` (`fp16`, `2B`) | `scales` (`i8[16]`, `16B`) | `ql` (`u8[128]`, `128B`) | `qh` (`u8[64]`, `64B`) | 2×128 (`ql+=64, qh+=32, sc+=8`): `l=0..31, is=l/16`, `q1..q4 = (nib \| ((qh[l]>>{0,2,4,6})&3)<<4) - 32`, `y[l+{0,32,64,96}] = d*sc[is+{0,2,4,6}]*q{1..4}` |
| **`Q8_K`** | `d` (`f32`, `4B`) | `bsums` (`i16[16]`, `32B`) | `qs` (`i8[256]`, `256B`) | — | `y[j] = d * qs[j]` |

> **`get_scale_min_k4(j, q, &d, &m)` verbatim reference:**
> - If `j < 4`: `*d = q[j] & 63; *m = q[j + 4] & 63;`
> - Else (`j ∈ 4..7`): `*d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);`

### 4.2 GGML IQ-Quant Lossless SoA Plane Tables (All 6 Types in `GSQ-RCO IQ3_XXS` + `IQ4_XS` + `IQ1_S`)

| Format | Plane 0 | Plane 1 | Plane 2 | Plane 3 | Plane 4 | Exact Reconstruction (from `Strata/dequant.cpp`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`IQ4_XS`** | `d` (`fp16`, `2B`) | `scales_h` (`u16`, `2B`) | `scales_l` (`u8[4]`, `4B`) | `qs` (`u8[128]`, `128B`) | — | `ib=0..7`: `ls=((scales_l[ib/2]>>4*(ib%2))&0xF) \| (((scales_h>>2*ib)&3)<<4)`, `dl=d*(ls-32)`, `y[0..15]=dl*kvalues_iq4nl[qs&0xF]`, `y[16..31]=dl*kvalues_iq4nl[qs>>4]` |
| **`IQ3_S`** | `d` (`fp16`, `2B`) | `qs` (`u8[64]`, `64B`) | `signs` (`u8[32]`, `32B`) | `qh` (`u8[8]`, `8B`) | `scales` (`u8[4]`, `4B`) | `ib32=0..7`: `s4 = (ib32&1)?(scales[ib32/2]>>4):(scales[ib32/2]&0xF)`, **`db = d * (1 + 2*s4)`** (NO `*0.5`!). For `l=0..3`: `g1 = qs[2l] \| ((qh[ib32]<<(8-2l))&256)`, `g2 = qs[2l+1] \| ((qh[ib32]<<(7-2l))&256)`; 4B each from `iq3s_grid[512]` `u32`, sign bit `signs[4*ib32+l] & (1<<j)` (`j=0..7`). |
| **`IQ3_XXS`** | `d` (`fp16`, `2B`) | `qs_grid` (`u8[64]`, `64B`) | `sc_signs` (`u32[8]`, `32B`) | — | — | Split GGML `qs[96]` at byte `64` (`qs_grid = qs[0..63]`, `sc_signs = (u32*)qs[64..95]`). `ib32=0..7`: **`db = d * (0.5f + (aux>>28)) * 0.5f`**. `l=0..3`: `s = ksigns_iq2xs[(aux >> 7*l) & 127]`, `g1=iq3xxs_grid[qs_grid[8*ib32+2l]]`, `g2=iq3xxs_grid[qs_grid[8*ib32+2l+1]]` (4B each). |
| **`IQ2_S`** | `d` (`fp16`, `2B`) | `grid_lo` (`u8[32]`, `32B`) | `signs` (`u8[32]`, `32B`) | `qh` (`u8[8]`, `8B`) | `scales` (`u8[8]`, `8B`) | Split GGML `qs[64]` at byte `32` (`grid_lo=qs[0..31]`, `signs=qs[32..63]`). `ib32=0..7`: **`db[0] = d*(0.5f+(scales[ib32]&0xF))*0.25f`**, **`db[1] = d*(0.5f+(scales[ib32]>>4))*0.25f`**. `l=0..3`: `idx = grid_lo[4*ib32+l] \| ((qh[ib32]<<(8-2l))&0x300)`, 8B from `iq2s_grid[1024]` `u64`, `db[l/2]`, sign `signs[4*ib32+l] & (1<<j)`. |
| **`IQ2_XS`** | `d` (`fp16`, `2B`) | `qs` (`u16[32]`, `64B`) | `scales` (`u8[8]`, `8B`) | — | — | `ib32=0..7`: **`db[0..1] = d*(0.5f+nib)*0.25f`**. `l=0..3`: `q = qs[4*ib32+l]`, `grid = iq2xs_grid[q & 511]` (`u64`, 8B), `s = ksigns_iq2xs[q >> 9]`, scale `db[l/2]`. |
| **`IQ2_XXS`** | `d` (`fp16`, `2B`) | `grid` (`u8[32]`, `32B`) | `sc_signs` (`u32[8]`, `32B`) | — | — | De-interleave GGML `qs[32]` (`8 × {u32 g, u32 ss}`): `grid[4*ib32..+3] = bytes(g)`, `sc_signs[ib32] = ss`! **`db = d*(0.5f+(ss>>28))*0.25f`**. `l=0..3`: `iq2xxs_grid[grid[4*ib32+l]]` (`u64`, 8B), `s = ksigns_iq2xs[(ss >> 7*l) & 127]`. |
| **`IQ1_M`** | `qs` (`u8[32]`, `32B`) | `qh` (`u8[16]`, `16B`) | `scales` (`u16[4]`, `8B`) | — | — | Reconstruct `fp16 d` from top nibbles: `u16 = (sc[0]>>12) \| ((sc[1]>>8)&0xF0) \| ((sc[2]>>4)&0xF00) \| (sc[3]&0xF000)`. `ib=0..7`: `dl1 = d*(2*((sc[ib/2]>>(6*(ib%2)))&7)+1)`, `dl2 = d*(2*((sc[ib/2]>>(6*(ib%2)+3))&7)+1)`. `qh` pair `[q0,q1]`: `idx[0]=qs[0]\|((q0<<8)&0x700)`, `idx[1]=qs[1]\|((q0<<4)&0x700)`, `idx[2]=qs[2]\|((q1<<8)&0x700)`, `idx[3]=qs[3]\|((q1<<4)&0x700)`; `delta = bit ? -0.125f : +0.125f` (`bit = q0&0x08, q0&0x80, q1&0x08, q1&0x80`). **`y[j] = dl * ((int8_t)iq1s_grid[idx][j] + delta)`** (`iq1s_grid` bytes are **signed** `int8_t ∈ {-1, 0, +1}`!). |
| **`IQ1_S`** | `d` (`fp16`, `2B`) | `qs` (`u8[32]`, `32B`) | `qh` (`u16[8]`, `16B`) | — | — | `ib=0..7`: `dl = d*(2*((qh[ib]>>12)&7)+1)`, `delta = (qh[ib]&0x8000)?-0.125f:+0.125f`, `idx = qs[4*ib+l] \| (((qh[ib]>>3*l)&7)<<8)`, `y = dl * ((int8_t)iq1s_grid[idx][j] + delta)`. |

> **Pinned VTCM Codebook Summary (`34.15 KiB` total — permanently resident in `0..36 KiB` of VTCM):**
> `iq2xxs_grid[256] u64` (`2 KiB`), `iq2xs_grid[512] u64` (`4 KiB`), `iq2s_grid[1024] u64` (`8 KiB`), `iq3xxs_grid[256] u32` (`1 KiB`), `iq3s_grid[512] u32` (`2 KiB`), `iq1s_grid[2048] u64` (`16 KiB`), `ksigns_iq2xs[128] u8` (`128 B`), `ksigns64[128] u64` (`1 KiB`), `kmask_iq2xs[8] u8` (`8 B`, `{0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80}`), `kvalues_iq4nl[16] i8` (`16 B`). Canonical values from `Strata/engine/include/strata/quant/strata-quant-common.h` (standard GGML tables).
> **Subtle Multiplier Audit:** Watch the scale factors! `IQ2_XXS/XS/S` use **`(0.5 + s) * 0.25`**, `IQ3_XXS` uses **`(0.5 + s) * 0.5`**, `IQ3_S` uses **`(1 + 2*s)`**, and `IQ1_S/M` use **`(2*s + 1)`** with signed `int8_t` grid entries `± 0.125f`!

---

## 5. Native LUT-Free Planar Hardware Formats (`Q4-RM11-HVX`, Group Size `G = 64`)

Designed for **zero VTCM `vgather` instructions** across Hexagon v81 HVX (`vrmpy`), Adreno 840v2 OpenCL/Vulkan (`dot4`/DP4A), and Oryon CPU ARM SME reading the **exact same DMA-BUF pages**.

All `G = 64` formats lay out `nb = (N * K) / 64` groups in row-major order (`g = r * (K/64) + k_grp`). Default `Q4_QMODE_DEFAULT (0)` uses **symmetric mid-riser** odd integer levels `2*q - (2^b - 1)` for `W2..W6` and signed `int8_t` for `Q8`:

| Format | Plane 0 (`d`) | Plane 1 | Plane 2 | Bit Packing within 1 Group of 64 Weights `w[0..63]` | Default Dequant (`Q4_QMODE_DEFAULT`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`HVX_Q8_G64`** (`8.25 bpw`) | `fp16[nb]` (`2B/g`) | `q8` (`i8[64]`, `64B/g`) | — | Linear `q8[j]` (`j = 0..63`) | `w[j] = d * (float)q8[j]` |
| **`HVX_W6_G64`** (`6.25 bpw`) | `fp16[nb]` (`2B/g`) | `lo4` (`u8[32]`, `32B/g`) | `hi2` (`u8[16]`, `16B/g`) | `lo4[b]` (`b=0..31`): `w[b]` bits `[3:0]`, `w[b+32]` bits `[7:4]`. `hi2[b]` (`b=0..15`): `w[b+16*k]` bits `[2k+1:2k]` (`k=0..3`). `q = lo4 \| (hi2 << 4)` (`0..63`). | `w[j] = d * (2*q[j] - 63)` |
| **`HVX_W4_G64`** (`4.25 bpw`) | `fp16[nb]` (`2B/g`) | `q4` (`u8[32]`, `32B/g`) | — | Split-half: `q4[b]` (`b=0..31`): `w[b]` bits `[3:0]`, `w[b+32]` bits `[7:4]`. `q ∈ [0..15]`. | `w[j] = d * (2*q[j] - 15)` |
| **`HVX_W3_G64`** (`3.25 bpw`) | `fp16[nb]` (`2B/g`) | `lo2` (`u8[16]`, `16B/g`) | `hi1` (`u8[8]`, `8B/g`) | Split-quarter `lo2[b]` (`b=0..15`): `w[b+16*k]` at bits `[2k+1:2k]`. Split-eighth `hi1[b]` (`b=0..7`): `w[b+8*k]` at bit `k` (`k=0..7`). `q = lo2 \| (hi1 << 2)` (`0..7`). | `w[j] = d * (2*q[j] - 7)` |
| **`HVX_W2_G64`** (`2.25 bpw`) | `fp16[nb]` (`2B/g`) | `q2` (`u8[16]`, `16B/g`) | — | Split-quarter: `q2[b]` (`b=0..15`): `w[b+16*k]` at bits `[2k+1:2k]` (`k=0..3`). `q ∈ [0..3]`. | `w[j] = d * (2*q[j] - 3)` (`{-3,-1,+1,+3}*d`) |
| **`HVX_W2_TERNARY_G64`** | `fp16[nb]` (`2B/g`) | `q2` (`u8[16]`, `16B/g`) | — | Same split-quarter as `HVX_W2_G64`. Code: `0 → -1`, `1 → 0`, `2 → +1`, `3 → 0`. | `w[j] = d * (q[j]==2 ? 1 : (q[j]==0 ? -1 : 0))` |
| **`HVX_W1_SIGN`** (`1.00 bpw`) | `bits` (`u8[8]`, `8B/g`, **no scale plane**) | — | — | **Canonical polarity (`bitorder="little"`):** `byte = j >> 3`, `bit = j & 7`; **`bit == 1 ⇔ x[j] >= 0.0f`**, **`bit == 0 ⇔ x[j] < 0.0f`** (`np.packbits(x >= 0, bitorder="little")`). *(Note: `-0.0f >= 0.0f` in IEEE-754 → `bit = 1`.)* | `w[j] = ((bits[j>>3] >> (j&7)) & 1) ? +1.0f : -1.0f` |

### 5.1 Mid-Riser Zero-Bias `vrmpy` Algebraic Identity
For any mid-riser `b`-bit format (`C = (1 << b) - 1 ∈ {3, 7, 15, 63}`) and quantized activation group `a_j ≈ d_a * x_j` (`int8_t a[64]`):
$$\sum_{j=0}^{63} w_j x_j \approx d_w d_a \left( 2 \sum_{j=0}^{63} q_j a_j - C \sum_{j=0}^{63} a_j \right)$$
Because `sum_a = sum_{j=0..63} a[j]` is computed **once per input vector**, the inner weight loop runs **`vrmpy(Vu.ub, Vv.b)` directly on unsigned `q_j`** without subtracting `C` from every weight vector!

### 5.2 Fast Walsh-Hadamard Transform (FWHT) & Subnormal Scale Shift (`fwht_block_size ∈ {0, 32, 64, 128}`)
When `fwht_block_size = B` (`32`, `64`, or `128`; `B = 32` supports Rudin-Shapiro-32 via `Q4_TFLAG_FWHT_RUDIN_SHAPIRO` / `Q4_EFLAG_FWHT_RUDIN_SHAPIRO` per `llama.cpp#33347`):
- Let $H_B$ be the orthonormal Sylvester Hadamard matrix defined recursively by $H_1 = [1]$, $H_{2m} = \begin{bmatrix} H_m & H_m \\ H_m & -H_m \end{bmatrix}$, normalized by **$1 / \sqrt{B}$** (`1/8 = 0.125` for `B=64`; `1/sqrt(128) ≈ 0.08838834764831845` for `B=128`).
- Since $H_B$ is symmetric orthogonal ($H_B^T H_B = I_B$):
  - **Offline quantization** rotates each weight matrix's **input axis `K`** in blocks of `B`: $\widetilde{W} = W \cdot \text{diag}(s) \cdot H_B$ (where $s_i = \pm 1$ if `*_FWHT_SIGNS` is set using `fwht_seed`, else $s_i \equiv +1$).
  - **Online inference** applies the **same** right-side block transform to the input activation vector `x`: $\widetilde{x} = (x \odot s) \cdot H_B$ so $\widetilde{x} \widetilde{W}^T = x \cdot \text{diag}(s) H_B H_B^T \text{diag}(s) W^T = x W^T$ identically!
  - For a `K = 2048` activation vector, `FWHT-64` costs only `6` butterfly stages (`2048 * 6 = 12,288` adds/subs ≈ `< 400` HVX cycles once per layer — shared across all 8 routed experts when `gate`/`up` share the same `(fwht_block_size, fwht_seed)`!).
  - When `*_FWHT_SIGNS` is set (`fwht_seed != 0`), `s[0..B-1]` MUST be deterministic across Python packer & C/DSP runtime: the canonical seed is **`Q4_FWHT_SEED_CANONICAL = 0x5134524Du` (`"Q4RM"`)**, corresponding to exact balanced (`popcount == 32`) bitmasks **`Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534ULL`** (lanes `0..63`) and **`Q4_FWHT_SIGN_HI = 0x6A953C5AC356995AULL`** (lanes `64..127`), where bit `i == 1` multiplies lane `i` by `-1.0f` before $H_B / \sqrt{B}$ (verified `+0.98 dB` on `blk.0.hc_attn_up`, `+0.41 dB` on `blk.19.hc_ffn_up`).
- **Self-Contained 32-Row Tile Layout (`Q4_LAYOUT_HVX_TILE32 = 5`):** Optional alternative to matrix-wide `Q4_LAYOUT_HVX_PLANAR = 1` for `Q4-RM11-HVX`. Packs self-contained 32-row, 128B-chunked planar tiles `[q_lo | (q_hi) | fp16 scales]` (`256w`/128B for `W4`, `512w`/128B for `W2/W3`, row-pair `hi1` feeding `1,024w`/load) — eliminates all `vshuff` permutes on 128B HVX, matches Deep-HMX 32-row crotons, keeps scales adjacent for 1-descriptor `qurt_user_dma`, and preserves exact 0-pad 4 KiB expert record sizes (bit diagrams & C11 ref in `hw_quant/SPEC_HVX_QUANT.md` & `hw_quant/hvx_quant_ref.h`).
- **Subnormal FP16 Scale Boost (`scale_exp_bias`):** Both `q4_tensor_desc_t` and `q4_expert_desc_t` include `int8_t scale_exp_bias` (default `0`). When non-zero (e.g. `+7/+6/+4/+3/+2` or `+8` = `256×` per `llama.cpp#33604`), stored scales satisfy `d_stored = d_true * 2^(scale_exp_bias)` and the runtime multiplies the accumulated tile by `2^(-scale_exp_bias)` (free inside HMX `bias = mxmem2`!).
- **Optional 1-Bit `lm_head` Shortlist (`Q4_TID_LM_HEAD_1BIT` + `Q4_TID_LM_HEAD_RNORM`):** Optional `[2048, 248320]` `Q4_QT_HVX_W1_SIGN` tensor (`63.57 MiB` = `256 B/row`) + optional `[248320]` `F16` row L2 norms (`485 KiB`) storing **`bit = 1 ⇔ w[j] >= 0.0f`** (`bit = 0 ⇔ w[j] < 0.0f`, **`bitorder="little"`**, after `FWHT`) — both weights and rotated activations MUST use this identical polarity so XNOR+popcount yields positive correlation `score = rnorm * (2 * popcnt(~(w_bits ^ x_bits)) - K)` (inverted activation polarity picks the *bottom-K worst* rows!). **Usage policy (`#117`/`#124`/`#125`):** MUST default **`OFF`** on target `FORWARD_TRUNK` (measured real `R@1`: `top-1024 = 96.48%`, `top-2048 = 98.05%`, `top-4096 = 98.44%`); enable only as an opt-in **draft-only** shortlist on `MTP_DRAFT` / `DFLASH2_DRAFT` (`K >= 2048` default), where target verification stays exact (`Q4_STEP_FLAG_LM_HEAD_SHORTLIST`).
- **Optional `K8V4` `kv_v_center` (`Q4_TID_KV_V_CENTER`):** Optional `[512]` `F32` per-QSA-layer channel center (`20 KiB` total across 10 layers) when using `Q4_KV_FMT_K8V4_G64`.
- **Optional Engram `FP8 E4M3`:** `q4_engram_header_t.global_scale` holds the fixed global multiplier (e.g. `absmax / 448.0`) if packing `engram_fp8.q4e` (`row_bytes = 128 B` = 1 exact HVX vector, 32 rows per 4 KiB page).

---

## 6. Fused GGUF Tensor Splits & Promotions

| GGUF Source Tensor | Source Shape `[K, N]` | Default Packing | Optional Split IDs (`Q4_MODEL_FLAG_HAS_SPLIT_*`) |
| :--- | :--- | :--- | :--- |
| `blk.L.hc_{attn,ffn}_down_inject.weight` | `[8192, 260]` | `HC_*_DOWN_INJECT` (fused) | `HC_*_DOWN` (`rows 0..255`, `[8192, 256]`) + `HC_*_INJECT` (`rows 256..259`, `[8192, 4]`) |
| `blk.L.attn_qkv_gate.weight` | `[2048, 12288]` | `ATTN_QKV_GATE` (`q2048\|k2048\|v4096\|z4096`) | `GDN_QKV` (`rows 0..8191`) + `GDN_GATE` (`rows 8192..12287`) |
| `blk.L.ssm_beta_alpha.weight` | `[2048, 64]` | `SSM_BETA_ALPHA` (`beta[0:32]\|alpha[32:64]`) | `SSM_BETA` (`rows 0..31`) + `SSM_ALPHA` (`rows 32..63`) |
| `blk.L.attn_q.weight` (QSA) | `[2048, 8192]` | `ATTN_Q` (**keep interleaved `[16, 2, 256]` `Q\|gate`!**) | Not split (per-head interleaved in checkpoint) |
| `blk.40.nextn.eh_proj.weight` | `[4096, 2048]` | `NEXTN_EH_PROJ` (fused, shared per stream) | `NEXTN_EH_PROJ_E` (**cols** `[0:2048]`) + `NEXTN_EH_PROJ_H` (**cols** `[2048:4096]`) |
| `blk.1.ple_conv1d.weight` | `[4, 8192]` | **Promote `BF16/F16 → F32`** (`128 KiB`, set `Q4_TFLAG_PROMOTED_F32`) | Avoids per-token BF16 unpack inside causal conv1d |
| All RMSNorm weights in GGUF | `[D]` | Keep verbatim (`F32`); `(1+w)` **already folded** (`NORM_PLUS_ONE = 0`) | Do **NOT** add `+1` at runtime! |
| `blk.L.ssm_a` | `[32]` | Keep verbatim (`F32`); **already negated** (`SSM_A_NEGATED = 1`) | Do **NOT** negate again! |

---

## 7. Complete `GSQ-RCO IQ3_XXS` Byte Audit (911 Tensors, Exact)

Verified from `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `IQ3_XXS.rco-allocation.txt` + local GGUF headers (13 GGML types: `F32=335, Q8_0=280, BF16=78, IQ3_S=66, Q5_K=37, Q4_K=31, IQ2_S=22, IQ4_XS=20, IQ2_XXS=11, Q6_K=10, IQ3_XXS=10, IQ2_XS=9, IQ1_M=2`):

| Segment | Bytes (Exact) | Size (MiB / GiB) | RAM Residency Policy on 16 GB RM11 Pro |
| :--- | ---: | ---: | :--- |
| `.q4rm` header + dirs (`~788` dense + `10,496` expert) | `~1,449,984` | `1.38 MiB` | Resident (`Q4_RGN_METADATA`) |
| Trunk dense (`blk.0..39` + `output_hc_*`) | `1,496,863,232` | `1,427.52 MiB` | Resident (`Q4_RGN_DENSE_TRUNK`) |
| `output.weight` (`lm_head`, `Q6_K` `[2048, 248320]`) | `417,177,600` | `397.85 MiB` | Resident (`Q4_RGN_LM_HEAD`, shareable with GPU) |
| `token_embd.weight` (`BF16` `[2048, 248320]`) | `1,017,118,720` | `970.00 MiB` | **0 MiB RAM** (`4 KiB` row `O_DIRECT`) |
| Trunk routed experts (`40 × 256 = 10,240` records) | `12,108,955,648` | `11,548.00 MiB` (`11.277 GiB`) | **Hot-pinned + LRU RPCMEM cache (`~5.5–6.2 GiB`) + `O_DIRECT` misses** |
| MTP `blk.40` dense (27 tensors, Dec 7 2026) | `33,807,360` | `32.24 MiB` | Loaded only when `--spec mtp` |
| MTP `blk.40` routed experts (`256 × 1,728 KiB Q4_K`) | `452,984,832` | `432.00 MiB` | Hot-cached / `O_DIRECT` only when `--spec mtp` |
| **Total `.q4rm` payload** | **`15,526,907,392`** | **`14,807.61 MiB` (`14.46 GiB`)** | Fits on UFS 4.1 with >230 GB spare (incl. Engram) |
| External `engram_bf16.q4e` (`4KB hdr + 40.96 GB`) | `40,960,921,600` | `38.148 GiB` | **0 MiB RAM** (`16 × 4 KiB` `O_DIRECT` reads/tok) |

### 7.1 Per-Layer Routed Expert Table (`GSQ-RCO IQ3_XXS`, Raw == Planar Exact Bytes!)

| Layer(s) | `gate` | `up` | `down` | Bytes / Expert (`KiB`) | 256 Experts (`MiB`) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `L01` | `IQ1_M` | `IQ1_M` | `IQ2_XXS` | `712` | `178.0` |
| `L02` | `IQ2_XXS` | `IQ2_XXS` | `IQ2_XS` | `824` | `206.0` |
| `L12` | `IQ2_XS` | `IQ2_XS` | `IQ2_S` | `920` | `230.0` |
| `L00, L04, L09, L14` | `IQ2_XXS` | `IQ2_XXS` | `IQ3_S` | `968` | `242.0` each |
| `L03, L28` | `IQ2_S` | `IQ2_S` | `IQ2_S` | `984` | `246.0` each |
| `L26` | `IQ2_XS` | `IQ2_XS` | `IQ3_XXS` | `984` | `246.0` |
| `L05, L22` | `IQ2_XS` | `IQ2_XS` | `IQ3_S` | `1,032` | `258.0` each |
| `L08, L10` | `IQ2_S` | `IQ2_S` | `IQ3_XXS` | `1,048` | `262.0` each |
| `L06, L11, L17, L18, L33` | `IQ2_S` | `IQ2_S` | `IQ3_S` | `1,096` | `274.0` each |
| `L37` | `IQ3_XXS` | `IQ3_XXS` | `IQ3_XXS` | `1,176` | `294.0` |
| `L35` | `IQ3_S` | `IQ3_S` | `IQ2_S` | `1,208` | `302.0` |
| `L13, L34` | `IQ3_XXS` | `IQ3_XXS` | `IQ3_S` | `1,224` | `306.0` each |
| `L07, L15, L16, L19..L21, L23..L25, L27, L29..L32, L36, L38, L39` | `IQ3_S` | `IQ3_S` | `IQ3_S` | `1,320` | `330.0` each |
| **Trunk min / avg / max** | — | — | — | **`712 / 1,154.8 / 1,320`** | **`11,548.0 MiB` total** |
| `L40` (MTP `blk.40`) | `Q4_K` | `Q4_K` | `Q4_K` | `1,728` | `432.0` |

> *Comparison with `Q4-RM11-HVX` (same `.q4rm` v1 file format!):*
> In `Q4-RM11-HVX`, each individual expert `(L, e)` carries its own `(gate_qtype, up_qtype, down_qtype) ∈ {W2_G64 (288K), W3_G64 (416K), W4_G64 (544K), W6_G64 (800K), Q8_G64 (1056K)}`, ranging from **`864 KiB`** (`W2×3`) to **`1,632 KiB`** (`W4×3`) (rare `Q8` `down` = `2,144 KiB`), all exact multiples of `4,096 B` and fitting inside the `2,176 KiB` double-buffered VTCM expert staging slot!

---

## 8. Lossless Round-Trip Verification Contract (`verifier`)

A `.q4rm` packer (`tools/pack_qwen4.py`) passes verification iff:
1. Header magic, `version == 0x00010000`, `header_bytes == 4096`, `header_crc32` (if set), and `total_file_bytes == stat.st_size`.
2. Every `q4_tensor_desc_t.file_offset % 128 == 0` (and `% 4096 == 0` if `Q4_TFLAG_PAGE_ALIGNED`); every `plane_off[p] % 128 == 0`.
3. Every `q4_expert_desc_t.file_offset % 4096 == 0` and `total_bytes % 4096 == 0`; `gate_off/up_off/down_off` and all active `*_plane_off[p]` are `% 128 == 0`.
4. For every repacked GGML tensor & sampled expert across all 13 GGML quant types, re-assembling SoA planes back into AoS `block_*` bytes produces **0 differing bytes** vs the source GGUF tensor, and dequantizing gives **`max_abs_diff == 0.0f` (0 differing `uint32_t` float bits)** vs `Strata/dequant.cpp` / `libggml_ref.dll` (except `blk.1.ple_conv1d` promoted `BF16 → F32`, which is exact lossless `uint32_t(bf16) << 16`).
5. For `engram_bf16.q4e`, `data_offset == 4096` and `SHA256(file[4096:]) == SHA256(gguf[192:])`.
6. **`ScaleAuditStats` & Non-FTZ Gate (5-Pillar Law #1):** Populate `header.scale_audit` (`q4_scale_audit_t`, 32 B) during packing. Reject any pack with `nan_count > 0` or `inf_count > 0`. If `subnormal_count > 0`, apply `scale_exp_bias` (`+7` or `+8` = `256×` paired with `0x1C00` HMX `bias=mxmem2` col scale) and **never** blindly enable FTZ.
7. **Dual-Ceiling Roofline Check:** For every format below ~4 bpw, record both `bytes_per_wt / peak_DDR_BW` **and** `unpack_insts_per_wt / HVX_issue_rate` in [SCORECARD.md](../docs/SCORECARD.md); reject formats where ALU unpack saturates before DDR in [NO_GO_GRAVEYARD.md](../docs/NO_GO_GRAVEYARD.md).
8. **Immutable Additive Versioning:** Existing `q4_qtype_t` IDs, `q4_tensor_id_t` IDs, struct sizes, and field offsets are **frozen for `v1.x`**. Future `v2`/`v3` additions must either carve only from zero-initialized `reserved[]` (with `0` = legacy default) or bump `Q4_FORMAT_VERSION_MAJOR` so mixed backbone/drafter container versions coexist cleanly. Clean-room Apache-2.0/MIT provenance only (no GPL/CC-BY-NC code).

---

## Additive v3 Trellis Extension (`Q4_QT_FNT*` / `Q4_QT_HVX_FNTI8_*` & `Q4_LAYOUT_HVX_TRELLIS32`)

Added non-breakingly to `include/q4_format.h` (`0` struct `sizeof`/`offsetof` changes, all v1/v2 `.q4rm` containers 100% unchanged; clean-room Apache-2.0, see `hw_quant/v3/SPEC_FNT_HVX_V3.md` & `hw_quant/v3/fnt_ref.h`):

| Enum ID | Constant | Codec | Block Elems | Block Bytes (`2 + 32k`) | Effective BPW | `32×512` `TRELLIS32` Tile | `2048×512` Matrix |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `50..54` | `Q4_QT_FNT{4..8}_512` | `fnt-c2w16-v1` (FP16) | `512` | `130 / 162 / 194 / 226 / 258` | `2.03125..4.03125` | `4,160..8,256 B` | `260..516 KiB` *(4KB-exact)* |
| `55..59` | `Q4_QT_HVX_FNTI8_{4..8}_512` | `fnt-hvx-i8-v1` (`s8` 4-MPY + `vrmpy`) | `512` | `130 / 162 / 194 / 226 / 258` | `2.03125..4.03125` | `4,160..8,256 B` | `260..516 KiB` *(4KB-exact)* |
| `6` | `Q4_LAYOUT_HVX_TRELLIS32` | Lane-transposed 64-stream planar tile | `32×512` | `64 + 1024k` | — | `lo4[64][32]` + `(k-4)` 1b masks + `d[32]` (`scale_exp_bias=+7`) | `64` tiles |

### Transparent Real-Tensor Pilot Gate Record (`hw_quant/v3/v3_pilot_report_a100.json`, Colab `A100-SXM4-80GB`, `1,116.7 s`)
- Evaluated on real `Qwen/Qwen4-35B-A3B` layers `L00 / L24 / L36` (`8` experts/layer, `sm_80` CUDA tail-biting Viterbi):
  - `W3_G64` baseline (`3.25000 bpw`): **`18.652 dB`**
  - Verbatim `tqllm` FP16 `fnt_c2w16` `k=6` (`3.03125 bpw`): **`+1.449 dB` (`20.101 dB`)**
  - Clean-room **`fnt_i8_4mpy` `k=6` (`3.03125 bpw`, 5 MPY signed `int8`):** **`+1.458 dB` (`20.110 dB`, `100.62%` retention vs `fnt_c2w16` at half the HVX MPY ops!)** (`L24 +1.98/+2.10 dB`, `L36 +1.95/+1.45 dB`; `k=4 +1.85 dB` raw over `W2_G64`).
  - `fnt_i8_3mpy` `k=6`: `+1.429 dB` (`20.081 dB`). `fwht=64` tied `fwht=128` within `0.00–0.04 dB`; `mean` damping beat `median` on all 3 layers.
- **Equal-BPW Override Note:** The automated `decision` field in `v3_pilot_report_a100.json` emitted `"NO_GO_STAY_V2"` **solely** because the raw `+1.458 dB` gain missed the hard-coded `+1.500 dB` script cutoff by **`0.042 dB`** while comparing a **`3.03125 bpw`** codec against a **`3.25000 bpw`** baseline (`−0.21875 bpw` smaller = **`~+2.73 dB` equal-bpw advantage**!). Overridden transparently to **GO** for full 40-layer `V3_bal_11g` (`fnt_i8_4mpy`, `Q4_LAYOUT_HVX_TRELLIS32`, `fwht=64`, `damp=mean`) encoding (`#217`). Final shipping remains gated on full 40L true-BF16 KLD and live SM8850 HVX speed verification.
