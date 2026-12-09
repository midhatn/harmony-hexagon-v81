# Qwen4-35B-A3B Native Multimodal Vision Specification (`Q4V1`)

> **Status:** Canonical Phase-1 Specification (verified against primary sources)
> **Model:** `Qwen/Qwen4-35B-A3B` (`model_type = "qwen4_moe"`, `vision_config.model_type = "qwen4_moe_vision"`)
> **Shared C11 ABI Header:** [`include/q4_vision.h`](../include/q4_vision.h) (`Q4V1`, standalone `<stdint.h>` only)
> **Related Specs:** [`QWEN4_MATH_SPEC.md`](./QWEN4_MATH_SPEC.md), [`PACK_FORMAT_SPEC.md`](./PACK_FORMAT_SPEC.md)
> **Target Device:** Redmagic 11 Pro (`NX809J`, SM8850, 16 GB LPDDR5X, Hexagon v81, `0` extra `DT_NEEDED`, **`0 MB` RAM on text-only turns**)

---

## 0. Critical Gotchas Summary

| # | Trap / Subtlety | Exact Verified Behavior | Consequence if Wrong |
|---|---|---|---|
| 1 | **`merger.norm` shape & placement** | `[1152]` applied **PRE-MERGE** on `[N, 1152]` *before* concatenating 4 spatial patches into `[M, 4608]`. | Shape mismatch crash or garbage visual tokens (`[4608]` does not exist). |
| 2 | **`mlp.linear_fc2.weight` `K = 4304` NOT divisible by 32** | `4304 = 134 * 32 + 16` (`4304 % 32 == 16`, divisible by 16 only!). Under `Q4_VDT_Q8_0` (`blk = 32, 34 B`), each row stores `135` blocks (`4590 B`) with tail `qs[16..31] == 0` (`Q4_VTFLAG_Q8_TAIL_ZPAD`). `Q4_VDT_Q8_ROW` avoids block-32 splitting (`4320 B/row`). | Silent row stride misalignment / memory corruption in all 27 MLP down-projections. |
| 3 | **`pos_embed` interpolation mode** | `48 × 48` (`2304` rows) bilinear interpolation with **`align_corners = true`** (`sf = (p - 1) / 47.0` for `p > 1`). | Systematic spatial drift on non-`768×768` images. |
| 4 | **`attn.qkv` row layout** | Contiguous **`[Q(1152) \| K(1152) \| V(1152)]`** (`[3456, 1152]`), reshaped `(N, 3, 16, 72)` — **NOT** head-interleaved `[H, 3, HD]`. | Corrupted Q/K/V projections across all 27 layers. |
| 5 | **No windowed attention / no DeepStack** | Full global bidirectional `N × N` attention in **every** layer `0..26`. `deepstack_visual_indexes = []`, no `pre_ln`, no gated SwiGLU. | Wrong attention mask or missing-tensor failure. |
| 6 | **ViT norm & activation** | Standard **LayerNorm** (`weight` + `bias`, `eps = 1e-6`, **NOT** RMSNorm, **NOT** `1 + w`!) and **`gelu_pytorch_tanh`**. | Output divergence in layer 0. |
| 7 | **Text interleaved M-RoPE `[11, 11, 10]`** | `mrope_interleaved = true` over 32 NeoX rotary pairs (`64` dims of `head_dim = 256`): **`axis(pair) = pair % 3`** (`0=t, 1=h, 2=w`), **NOT** contiguous blocks `[0..10, 11..21, 22..31]`. | Broken spatial localization / hallucinated OCR. |
| 8 | **Post-image position advance** | After an image of merged grid `(ny, nx)` starting at `p`, `<|vision_end|>` (`248054`) and following text resume at **`p + max(nx, ny)`** — **NOT** `p + nx * ny`! | Off-by-`(nx*ny - max(nx,ny))` RoPE offset on all text & decode tokens (`mrope_delta`). |
| 9 | **Layer-1 PLE / Engram on `<|image_pad|>`** | `qwen4exp.ple.image_token_id = 248056` is **hashed directly by PLE** for image cells (`tokens[i] == 248056`, **NOT** masked/zeroed!). | Mismatched layer-1 Engram residual & dilated conv1d history (`d = 3`, `hist = 9`). |
| 10 | **Prompt cannot end in `<|image_pad|>`** | Valid prompts wrap every image run in `<|vision_start|>` (`248053`) ... `<|vision_end|>` (`248054`). | Invalid next-token context at image boundary. |
| 11 | **Static image `Conv3D` temporal tap** | `patch_embed.proj.weight` is `[1152, 3, 2, 16, 16]`. Still images duplicate the frame (`T=1 -> T=2`), mathematically equal to summing taps **`w[o,c,0,ky,kx] + w[o,c,1,ky,kx]`**. | Half-magnitude patch embeddings if only `t=0` is used. |

---

## 1. Verified Primary-Source Parameters

Sourced directly from HuggingFace `Qwen/Qwen4-35B-A3B` (`config.json`, `preprocessor_config.json`, `video_preprocessor_config.json`, `processing_qwen4.py`, `tokenizer_config.json`, safetensors Range headers for shards `00011`, `00031`, `00032`, `00033` of `00033`) and cross-verified against read-only `Strata` reference implementations (`vit_ref.cpp`, `vit_geometry.{h,cpp}`, `image_resize.cpp`, `mrope.hpp`, `generate.cpp`).

### 1.1 Vision Config (`config.json -> vision_config`)

| Field | Value | C11 Constant (`q4_vision.h`) |
|---|---|---|
| `model_type` | `"qwen4_moe_vision"` | `Q4_VARCH_QWEN4_MOE_VISION` (`1`) |
| `depth` | `27` | `Q4_VIS_DEPTH` |
| `hidden_size` (`D`) | `1152` | `Q4_VIS_HIDDEN_SIZE` |
| `num_heads` (`H`) | `16` | `Q4_VIS_NUM_HEADS` |
| `head_dim` (`HD = D / H`) | `72` | `Q4_VIS_HEAD_DIM` |
| `intermediate_size` (`FFN`) | `4304` | `Q4_VIS_INTERMEDIATE_SIZE` |
| `hidden_act` | `"gelu_pytorch_tanh"` | `Q4_VACT_GELU_TANH` (`1`) |
| `in_channels` | `3` (RGB) | `Q4_VIS_IN_CHANNELS` |
| `patch_size` (`P`) | `16` | `Q4_VIS_PATCH_SIZE` |
| `temporal_patch_size` (`Pt`) | `2` | `Q4_VIS_TEMPORAL_PATCH_SIZE` |
| `spatial_merge_size` (`S`) | `2` | `Q4_VIS_SPATIAL_MERGE_SIZE` |
| `num_position_embeddings` | `2304` (`48 × 48`) | `Q4_VIS_NUM_POS_EMBED` / `Q4_VIS_POS_GRID_SIZE` |
| `out_hidden_size` | `2048` | `Q4_VIS_OUT_HIDDEN_SIZE` |
| `deepstack_visual_indexes` | `[]` | `Q4_VIS_DEEPSTACK_COUNT` (`0`) |
| LayerNorm epsilon | `1e-6` | `Q4_VIS_NORM_EPS_DEF` |
| ViT 2D RoPE base `theta` | `10000.0` | `Q4_VIS_ROPE_THETA_DEF` |
| `initializer_range` | `0.02` | — |

### 1.2 Special Tokens & Prompt Format (`config.json`, `processing_qwen4.py`)

| Token String | Token ID | C11 Constant | Role |
|---|---|---|---|
| `<|vision_start|>` | `248053` | `Q4_VIS_TOK_VISION_START` | Opens image/video span; 1D position `(p, p, p)` |
| `<|vision_end|>` | `248054` | `Q4_VIS_TOK_VISION_END` | Closes image/video span; 1D position `(p + max(nx, ny), ...)` |
| `<|image_pad|>` | `248056` | `Q4_VIS_TOK_IMAGE_PAD` | Repeated `M = ny * nx` times for a still image (`qwen4exp.ple.image_token_id`) |
| `<|video_pad|>` | `248057` | `Q4_VIS_TOK_VIDEO_PAD` | Repeated `M = nt * ny * nx` times for video |

Canonical still-image prompt placeholder sequence (`processing_qwen4.py:36`):
```text
<|vision_start|><|image_pad|> × (ny * nx)<|vision_end|>
```
where `nx = resized_w / 32`, `ny = resized_h / 32`, `M = nx * ny`.

### 1.3 Preprocessor Config (`preprocessor_config.json` & `video_preprocessor_config.json`)

- Processor class: `Qwen2VLImageProcessorFast` / `Qwen4VLProcessor`.
- Spatial alignment factor: **`align = patch_size * spatial_merge_size = 16 * 2 = 32`** px.
- Still image pixel area bounds (`size`): `shortest_edge (min_pixels) = 65,536` (`64` merged tokens, e.g. `256×256`), `longest_edge (max_pixels) = 16,777,216` (`16,384` merged tokens, e.g. `4096×4096`).
  - *Mobile runtime note:* For interactive latency & bounded attention scratchpad (`N × N` softmax) on 16 GB SM8850, `src/vision_enc.c` may apply a configurable lower default cap (e.g. `max_pixels = 1,048,576` = `1024` merged tokens / `4096` patches) while keeping the header fields exact to HF `65,536 .. 16,777,216`.
- Video pixel area bounds: `min_pixels = 4,096`, `max_pixels = 25,165,824`.
- Channel normalization (RGB uint8 `[0..255]` → float32 CHW):
  - `image_mean = [0.5, 0.5, 0.5]`, `image_std = [0.5, 0.5, 0.5]`
  - `x_norm = (rgb_u8 / 255.0f - 0.5f) / 0.5f = rgb_u8 * (1.0f / 127.5f) - 1.0f ∈ [-1.0, +1.0]`.

---

## 2. Image Resize & Preprocessing Math

### 2.1 `smart_resize(w, h, align=32, min_pixels, max_pixels)`

Exact Qwen2-VL / Qwen4 rule (matches `Strata/terminal/tools/vision/own/image_resize.cpp:143-159`):

```c
// Requires w > 0, h > 0, align = 32
int w_bar = max(align, (int)roundf((float)w / (float)align) * align);
int h_bar = max(align, (int)roundf((float)h / (float)align) * align);
int64_t area = (int64_t)h_bar * (int64_t)w_bar;

if (max_pixels > 0 && area > (int64_t)max_pixels) {
    float beta = sqrtf(((float)h * (float)w) / (float)max_pixels);
    h_bar = max(align, (int)floorf((float)h / beta / (float)align) * align);
    w_bar = max(align, (int)floorf((float)w / beta / (float)align) * align);
} else if (min_pixels > 0 && area < (int64_t)min_pixels) {
    float beta = sqrtf((float)min_pixels / ((float)h * (float)w));
    h_bar = (int)ceilf((float)h * beta / (float)align) * align;
    w_bar = (int)ceilf((float)w * beta / (float)align) * align;
}
// Postcondition: w_bar % 32 == 0, h_bar % 32 == 0, w_bar >= 32, h_bar >= 32.
```

> **Note:** For the canonical `224×224` golden test (`224 = 7 × 32`, `area = 50,176 < 65,536`), disable/lower `min_pixels` (e.g. `min_pixels = 0` or `16384`) so `224×224` passes through unscaled (`pw = ph = 14`, `N = 196` patches, `nx = ny = 7`, `M = 49` merged tokens). Under default HF `min_pixels = 65,536`, `224×224` would upscale to `256×256` (`M = 64`).

### 2.2 Bicubic Resampling

Matches Pillow `Image.resize((w_bar, h_bar), Image.BICUBIC)`:
- Separable Keys cubic convolution filter with **`a = -0.5`**, base support `2.0`:
  - `|x| < 1`: `(a + 2)|x|^3 - (a + 3)|x|^2 + 1 = 1.5|x|^3 - 2.5|x|^2 + 1`
  - `1 <= |x| < 2`: `a(|x|^3 - 5|x|^2 + 8|x| - 4) = -0.5(|x|^3 - 5|x|^2 + 8|x| - 4)`
  - `|x| >= 2`: `0`
- Anti-aliasing support widening on downscale: `scale = in_size / out_size`, `filter_scale = max(1.0, scale)`, `support = 2.0 * filter_scale`, `center = (o + 0.5) * scale`.
- Horizontal pass followed by vertical pass, normalized per output pixel, clamped to `[0, 255]`. For byte-exact Pillow parity, use 22-bit fixed point with `-ffp-contract=off` (`#pragma STDC FP_CONTRACT OFF`).

---

## 3. Complete `333`-Tensor Inventory (`model.visual.*`)

All `333` tensors reside in `4` of the `33` HuggingFace BF16 safetensors shards (`s11 = 7`, `s31 = 56`, `s32 = 143`, `s33 = 127` → `333` total). **Every source tensor is `BF16`**, totaling **`446,571,248` parameters = `893,142,496` bytes (`851.77 MiB`)**.

| Slot(s) | `q4_vis_tid_t` | `layer_id` | HF Safetensors Name | Shape (PyTorch Row-Major) | Count | Params (total) | Raw BF16 / F16 B (ea) | Q8_0 B (ea) |
|---:|---:|---:|---|---|---:|---:|---:|---:|
| `0` | `PATCH_EMBED_W` (`1`) | `0xFFFF` | `model.visual.patch_embed.proj.weight` | `[1152, 3, 2, 16, 16]` | `1` | `1,769,472` | `3,538,944` | `1,880,064` |
| `1` | `PATCH_EMBED_B` (`2`) | `0xFFFF` | `model.visual.patch_embed.proj.bias` | `[1152]` | `1` | `1,152` | `2,304` | *(keep F32)* |
| `2` | `POS_EMBED_W` (`3`) | `0xFFFF` | `model.visual.pos_embed.weight` | `[2304, 1152]` | `1` | `2,654,208` | `5,308,416` | *(keep F16)* |
| `3+12L+0` | `BLK_NORM1_W` (`10`) | `0..26` | `model.visual.blocks.{L}.norm1.weight` | `[1152]` | `27` | `31,104` | `2,304` | *(keep F32)* |
| `3+12L+1` | `BLK_NORM1_B` (`11`) | `0..26` | `model.visual.blocks.{L}.norm1.bias` | `[1152]` | `27` | `31,104` | `2,304` | *(keep F32)* |
| `3+12L+2` | `BLK_ATTN_QKV_W` (`12`) | `0..26` | `model.visual.blocks.{L}.attn.qkv.weight` | `[3456, 1152]` | `27` | `107,495,424` | `7,962,624` | `4,230,144` |
| `3+12L+3` | `BLK_ATTN_QKV_B` (`13`) | `0..26` | `model.visual.blocks.{L}.attn.qkv.bias` | `[3456]` | `27` | `93,312` | `6,912` | *(keep F32)* |
| `3+12L+4` | `BLK_ATTN_PROJ_W` (`14`) | `0..26` | `model.visual.blocks.{L}.attn.proj.weight` | `[1152, 1152]` | `27` | `35,831,808` | `2,654,208` | `1,410,048` |
| `3+12L+5` | `BLK_ATTN_PROJ_B` (`15`) | `0..26` | `model.visual.blocks.{L}.attn.proj.bias` | `[1152]` | `27` | `31,104` | `2,304` | *(keep F32)* |
| `3+12L+6` | `BLK_NORM2_W` (`16`) | `0..26` | `model.visual.blocks.{L}.norm2.weight` | `[1152]` | `27` | `31,104` | `2,304` | *(keep F32)* |
| `3+12L+7` | `BLK_NORM2_B` (`17`) | `0..26` | `model.visual.blocks.{L}.norm2.bias` | `[1152]` | `27` | `31,104` | `2,304` | *(keep F32)* |
| `3+12L+8` | `BLK_MLP_FC1_W` (`18`) | `0..26` | `model.visual.blocks.{L}.mlp.linear_fc1.weight` | `[4304, 1152]` | `27` | `133,871,616` | `9,916,416` | `5,268,096` |
| `3+12L+9` | `BLK_MLP_FC1_B` (`19`) | `0..26` | `model.visual.blocks.{L}.mlp.linear_fc1.bias` | `[4304]` | `27` | `116,208` | `8,608` | *(keep F32)* |
| `3+12L+10` | `BLK_MLP_FC2_W` (`20`) | `0..26` | `model.visual.blocks.{L}.mlp.linear_fc2.weight` | `[1152, 4304]` | `27` | `133,871,616` | `9,916,416` | **`5,287,680`*** |
| `3+12L+11` | `BLK_MLP_FC2_B` (`21`) | `0..26` | `model.visual.blocks.{L}.mlp.linear_fc2.bias` | `[1152]` | `27` | `31,104` | `2,304` | *(keep F32)* |
| `327` | `MERGER_NORM_W` (`30`) | `0xFFFF` | `model.visual.merger.norm.weight` | **`[1152]`** | `1` | `1,152` | `2,304` | *(keep F32)* |
| `328` | `MERGER_NORM_B` (`31`) | `0xFFFF` | `model.visual.merger.norm.bias` | **`[1152]`** | `1` | `1,152` | `2,304` | *(keep F32)* |
| `329` | `MERGER_FC1_W` (`32`) | `0xFFFF` | `model.visual.merger.linear_fc1.weight` | `[4608, 4608]` | `1` | `21,233,664` | `42,467,328` | `22,560,768` |
| `330` | `MERGER_FC1_B` (`33`) | `0xFFFF` | `model.visual.merger.linear_fc1.bias` | `[4608]` | `1` | `4,608` | `9,216` | *(keep F32)* |
| `331` | `MERGER_FC2_W` (`34`) | `0xFFFF` | `model.visual.merger.linear_fc2.weight` | `[2048, 4608]` | `1` | `9,437,184` | `18,874,368` | `10,027,008` |
| `332` | `MERGER_FC2_B` (`35`) | `0xFFFF` | `model.visual.merger.linear_fc2.bias` | `[2048]` | `1` | `2,048` | `4,096` | *(keep F32)* |
| **Total** | **21 unique IDs** | — | — | — | **`333`** | **`446,571,248`** | **`893,142,496 B` (`851.77 MiB`)** | — |

\* `mlp.linear_fc2.weight` has `K = 4304 = 134 × 32 + 16`. In `Q4_VDT_Q8_0`, `ceil(4304 / 32) = 135` blocks/row → `row_stride_bytes = 135 × 34 = 4,590 B`, `1152 × 4,590 = 5,287,680 B`, with `qs[16..31] == 0` in block `134` (`Q4_VTFLAG_Q8_TAIL_ZPAD`).

### 3.1 Packed `.q4v` File Size Profiles

| Profile | 2D Block + Merger Matrices | `patch_embed.w` & `pos_embed.w` | 1D Norms & Biases | Total Payload (+ ~49 KiB hdr/dir/pad) |
|---|---|---|---|---:|
| **`BF16` lossless** | `BF16` | `BF16` | `BF16` | **`851.8 MiB`** (`893.14 MB`) |
| **`FP16` reference** | `F16` | `F16` | `F32` (`1.63 MB`) | **`852.6 MiB`** (`893.96 MB`) |
| **`Q8_0` recommended** | `Q8_0` (`34 B / 32`) | `F16` (`8.85 MB`) | `F32` (`1.63 MB`) | **`458.1 MiB`** (`480.35 MB`) |
| **`Q8_ROW` compact** | `Q8_ROW` (`4 + K`, 16B pad) | `F16` (`8.85 MB`) | `F32` (`1.63 MB`) | **`435.5 MiB`** (`456.61 MB`) |

*(All 1D norms/biases total `406,272` elements = `1,625,088 B` in `F32` or `812,544 B` in `F16`. Keeping `pos_embed.w` in `F16` avoids quant noise in bilinear corner interpolation for only `5.06 MiB`.)*

---

## 4. Exact ViT Forward-Pass Equations

Given a normalized RGB float32 image `img[c, y, x]` of shape `[3, H, W]` with `H % 32 == 0`, `W % 32 == 0` (for video, `nt = T / 2` temporal pairs of 2 frames `img[t_pair, dt, c, y, x]` with `dt ∈ {0, 1}`):

- Patch grid: `ph = H / 16`, `pw = W / 16` (both even), spatial patches per frame-pair `N_sp = ph * pw`, total patches `N = nt * N_sp`.
- Merged grid: `ny = ph / 2 = H / 32`, `nx = pw / 2 = W / 32`, total merged tokens `M = nt * ny * nx = N / 4`.

### 4.1 Step 1 — `2 × 2` Spatial-Merge Token Ordering

Every intermediate ViT tensor operates directly in **spatial-merge order** so the final `2×2` merger requires **zero transpose/shuffle** (`q4_vis_patch_xy()`):

For spatial patch index `t ∈ [0 .. N_sp - 1]`:
```text
b     = t / 4                          // merged block index in [0 .. nx*ny - 1]
r     = t % 4                          // local 2x2 sub-patch: 0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1)
ty[t] = 2 * (b / nx) + (r / 2)         // patch row    in [0 .. ph - 1]
tx[t] = 2 * (b % nx) + (r % 2)         // patch column in [0 .. pw - 1]
```
For video (`nt > 1`), temporal index `tt ∈ [0 .. nt - 1]` is outermost: token index is `tt * N_sp + t`.

### 4.2 Step 2 — 3D Patch Embedding (`Conv3D`)

Source tensor: `W_patch` of shape `[D=1152, C=3, Pt=2, P=16, P=16]` (`row-major`), bias `b_patch[1152]`.

- **Video (`T = 2 * nt` frames, odd `T` padded by repeating the last frame):**
  For each output channel `o ∈ [0..1151]` and token `(tt, t)`:
  ```text
  x[tt, t, o] = b_patch[o] + sum_{c=0..2} sum_{dt=0..1} sum_{ky=0..15} sum_{kx=0..15}
                    W_patch[o, c, dt, ky, kx] * img[2*tt + dt, c, 16*ty[t] + ky, 16*tx[t] + kx]
  ```
- **Still image (`T = 1` duplicated to `dt ∈ {0, 1}`):**
  `img[0, ...] == img[1, ...]`, so collapse the temporal axis once at load time:
  ```text
  W_still[o, c*256 + ky*16 + kx] = W_patch[o, c, 0, ky, kx] + W_patch[o, c, 1, ky, kx]   // K = 768
  p_col[t, c*256 + ky*16 + kx]   = img[c, 16*ty[t] + ky, 16*tx[t] + kx]
  x[t, o]                        = b_patch[o] + dot(W_still[o, :], p_col[t, :])
  ```
  *(Canonical `.q4v` packs store the full 5D `[1152, 3, 2, 16, 16]` tensor so video works without repacking; optional still-only packs set `Q4_VFLAG_STILL_PRE_SUMMED` and `Q4_VTFLAG_TEMPORAL_SUMMED` with shape `[1152, 3, 1, 16, 16]`.)*

### 4.3 Step 3 — Learned `48 × 48` Positional Embedding (Bilinear, `align_corners = true`)

Source tensor: `P_emb[2304, 1152]`, viewed as `[G=48, G=48, 1152]` (`row = gy * 48 + gx`).

```text
sfx = (pw > 1) ? (pw - 1.0) / 47.0 : pw / 48.0
sfy = (ph > 1) ? (ph - 1.0) / 47.0 : ph / 48.0

For each patch token t with (tx[t], ty[t]):
  fy = ty[t] / sfy ;   fx = tx[t] / sfx
  y0 = clamp(floor(fy), 0, 47) ;  y1 = clamp(y0 + 1, 0, 47) ;  dy = clamp(fy - y0, 0.0, 1.0)
  x0 = clamp(floor(fx), 0, 47) ;  x1 = clamp(x0 + 1, 0, 47) ;  dx = clamp(fx - x0, 0.0, 1.0)

  w00 = (1 - dy) * (1 - dx)
  w01 = (1 - dy) * dx
  w10 = dy       * (1 - dx)
  w11 = dy       * dx

  x[t, d] += w00 * P_emb[y0*48 + x0, d] + w01 * P_emb[y0*48 + x1, d]
           + w10 * P_emb[y1*48 + x0, d] + w11 * P_emb[y1*48 + x1, d]
```
For video, the same spatial `pos_embed` slice is added identically to every temporal index `tt ∈ [0..nt-1]`.

### 4.4 Step 4 — 2D ViT Rotary Position Embedding (NeoX Split-Half)

Parameters: `HD = 72`, `half = HD / 2 = 36`, `quarter = HD / 4 = 18`, `theta = 10000.0`.

```text
inv_freq[m] = theta^(-2.0 * m / 36.0)        for m = 0 .. 17    // note: denominator = half = 36

For token t with spatial patch coords (tx[t], ty[t]), and j = 0 .. 35:
  pos = (j < 18) ? ty[t] : tx[t]             // first 18 pairs = Y (row), next 18 pairs = X (col)
  ang = (double)pos * inv_freq[j % 18]
  c   = cos(ang) ;  s = sin(ang)

  // Applied per head h in [0..15] to BOTH Q[t, h, :] and K[t, h, :] (NOT V):
  v0 = v[j] ;  v1 = v[j + 36]
  v[j]      = v0 * c - v1 * s
  v[j + 36] = v1 * c + v0 * s
```

### 4.5 Step 5 — 27 Transformer Blocks (`L = 0 .. 26`)

Primitives (accumulate LayerNorm statistics in **`float64`** to match PyTorch/Strata reference precision):
```text
LayerNorm(u, w, b; eps = 1e-6):
  mu  = (1 / D) * sum_{d=0..D-1} u[d]
  var = (1 / D) * sum_{d=0..D-1} (u[d] - mu)^2
  inv = 1 / sqrt(var + eps)
  out[d] = (u[d] - mu) * inv * w[d] + b[d]        // DIRECT weight w[d], NOT (1 + w[d])!

gelu_tanh(z):
  k = sqrt(2 / pi) = 0.79788456080286535587989211986876
  return 0.5 * z * (1.0 + tanh(k * z * (1.0 + 0.044715 * z * z)))
```

For `L = 0 .. 26` on `x[N, 1152]`:
1. **Attention sub-block (Pre-LN, full global bidirectional `N × N`, NO causal mask, NO window):**
   - `h1 = LayerNorm(x, norm1.weight, norm1.bias; 1e-6)` → `[N, 1152]`
   - `qkv = h1 @ attn.qkv.weight^T + attn.qkv.bias` → `[N, 3456]`
   - Contiguous split per token `t`:
     - `Q[t, h, d] = qkv[t, 0*1152 + h*72 + d]`
     - `K[t, h, d] = qkv[t, 1*1152 + h*72 + d]`
     - `V[t, h, d] = qkv[t, 2*1152 + h*72 + d]`
   - Apply 2D ViT RoPE (§4.4) in-place to `Q` and `K`.
   - Scaled dot-product attention per head `h ∈ [0..15]`, `scale = 1 / sqrt(72.0)`:
     - `scores[i, j] = scale * sum_{d=0..71} Q[i, h, d] * K[j, h, d]` for all `i, j ∈ [0..N-1]`
     - `attn[i, :] = softmax_j(scores[i, :])` (numerically stable subtract-max in `float32`)
     - `ctx[i, h*72 + d] = sum_{j=0..N-1} attn[i, j] * V[j, h, d]`
     - *(Note: when encoding multiple independent images in a single batch, attend only within each image's `[cu_seqlens[k], cu_seqlens[k+1])` span; encoding one image at a time naturally isolates spans.)*
   - `x = x + (ctx @ attn.proj.weight^T + attn.proj.bias)`
2. **MLP sub-block (Pre-LN, non-gated 2-layer tanh-GELU):**
   - `h2 = LayerNorm(x, norm2.weight, norm2.bias; 1e-6)` → `[N, 1152]`
   - `u  = gelu_tanh(h2 @ mlp.linear_fc1.weight^T + mlp.linear_fc1.bias)` → `[N, 4304]`
   - `x  = x + (u @ mlp.linear_fc2.weight^T + mlp.linear_fc2.bias)` → `[N, 1152]`

### 4.6 Step 6 — Pre-Merge Norm & `2 × 2` Spatial Patch Merger

```text
// 1. PRE-MERGE LayerNorm on [N, 1152] (merger.norm.{weight,bias} shape is [1152]!)
h_post[t, :] = LayerNorm(x[t, :], merger.norm.weight, merger.norm.bias; eps = 1e-6)

// 2. Zero-copy reshape [N, 1152] -> [M, 4608] (because Step 1 already placed tokens in 2x2 merge order!)
//    Row b in [0..M-1] concatenates h_post[4*b+0], h_post[4*b+1], h_post[4*b+2], h_post[4*b+3].
h_merged = reshape(h_post, [M, 4608])

// 3. 2-layer projector MLP -> text hidden_size (2048)
m1  = gelu_tanh(h_merged @ merger.linear_fc1.weight^T + merger.linear_fc1.bias)  // [M, 4608]
out = m1 @ merger.linear_fc2.weight^T + merger.linear_fc2.bias                   // [M, 2048]
```
Output row `out[b, :]` (`float32[2048]`, `b = y * nx + x` for still image, `b = (tt * ny + y) * nx + x` for video) directly replaces `token_embd[248056]` at the corresponding `<|image_pad|>` slot.

---

## 5. Text-Side Integration Contract

### 5.1 Interleaved M-RoPE (`mrope_interleaved = true`, sections `[11, 11, 10]`)

Applied identically to all **10 trunk QSA sparse-attention layers** (`blk.{3,7,11,15,19,23,27,31,35,39}`) and the **MTP block (`blk.40`)** (`text_config.rope_parameters`: `partial_rotary_factor = 0.25`, `head_dim = 256`, `rotary_dim = 64`, `rope_theta = 10,000,000.0`).

For NeoX rotary pair `pair ∈ [0 .. 31]` (rotating dims `(pair, pair + 32)`):
```text
inv_freq[pair] = 10000000.0^(-2.0 * pair / 64.0)
axis(pair)     = pair % 3        // 0 = t (11 pairs: 0,3,..,30)
                                 // 1 = h (11 pairs: 1,4,..,31)
                                 // 2 = w (10 pairs: 2,5,..,29)
angle          = pos_3d[tok, axis(pair)] * inv_freq[pair]
```
Dimensions `64 .. 255` are left unrotated (`partial_rotary_factor = 0.25`). For pure-text tokens where `pos_t == pos_h == pos_w == p`, this collapses identically to standard 1D partial NeoX RoPE. Verified against `Strata/engine/include/strata/kernels/mrope.hpp:49-53`.

### 5.2 3D Position Assignment `(pos_t, pos_h, pos_w)` & Decode `mrope_delta`

Walk prompt tokens `i = 0 .. n - 1` maintaining scalar cursor `p = 0` (`Strata/engine/src/program/generate.cpp:19652-19680`):

| Token / Span | Assigned `(t, h, w)` | Cursor Advance |
|---|---|---|
| Text token, `<|vision_start|>` (`248053`), `<|vision_end|>` (`248054`) | `(p, p, p)` | `p += 1` |
| Still image run of `M = ny * nx` copies of `<|image_pad|>` (`248056`), offset `j = 0..M-1` (`y = j / nx`, `x = j % nx`) | `(p, p + y, p + x)` | **`p += max(nx, ny)`** |
| Video run of `M = nt * ny * nx` copies of `<|video_pad|>` (`248057`), `(tt, y, x)` | `(p + tt, p + y, p + x)` | **`p += max(nt, max(nx, ny))`** |
| Autoregressive decode cell `c >= n` | `(c + delta, c + delta, c + delta)` | `delta = p_end - n` |

**Validation rules:**
- Every image run MUST have exact length `im.n == ny * nx` contiguous `<|image_pad|>` (`248056`) tokens.
- Number of image runs MUST equal the number of encoded images.
- A prompt MUST NOT end on `<|image_pad|>` (`ids[n - 1] != 248056`); `<|vision_end|>` (`248054`) closes every image.
- Note `delta <= 0` whenever `nx * ny > max(nx, ny)` (e.g. `7×7 = 49` tokens advances `p` by `7`, so `delta = 7 - 49 = -42`). **Do NOT forget `delta` on multi-turn continuations or speculative draft/verify (`MTP` / `DFlash2`)!**
- *(Gated DeltaNet layers 0..2, 4..6, ... have no RoPE and advance strictly by sequential token order `i = 0..n-1`.)*

### 5.3 Layer-1 PLE / 20.48B Engram Interaction on `<|image_pad|>`

Verified from `Strata/engine/src/program/generate.cpp:17080` and [`QWEN4_MATH_SPEC.md`](./QWEN4_MATH_SPEC.md) §4:
- `qwen4exp.ple.image_token_id = 248056` (`<|image_pad|>`).
- **PLE is NOT masked or zeroed on image tokens!** The host still passes `tokens[i] = 248056` into the canonical 2-gram / 3-gram hash table lookup (`16` heads × `128` BF16 = `2048` dims) and feeds the resulting gathered Engram row into `blk.1`'s gated signed-sqrt projection and dilated causal `conv1d` (`kernel = 4`, `dilation = 3`, `hist = 9`).
- **Practical speed bonus:** Inside a contiguous image run of length `M >= 3`, from offset `j >= 2` onward the token trigram is `(248056, 248056, 248056)` for every remaining image token, so the host can **cache that single gathered 4 KiB BF16 row** instead of issuing `M - 2` redundant UFS `O_DIRECT` reads! (Offsets `j = 0` and `j = 1` have boundary n-grams containing `<|vision_start|>` (`248053`), and the two tokens immediately after `<|vision_end|>` (`248054`) have boundary n-grams containing `248056` — hash those exact sequences unmodified!)

---

## 6. `.q4v` (`Q4V1`) Binary Container Format & Memory Budget

Defined in [`include/q4_vision.h`](../include/q4_vision.h) (`_Static_assert` verified equal on ARM64 LP64 and Hexagon v81 ILP32):

```text
Offset 0x0000           : q4_vis_header_t       (4096 B, magic = "Q4V1" = 0x31563451 LE)
Offset 0x1000 (4096)    : q4_vis_tensor_desc_t  [tensor_count] (333 × 64 B = 21,312 B)
                          Sorted strictly by q4_vis_tensor_slot(tid, layer_id) = 0..332
Offset 0x6340 .. 0x6FFF : zero padding          (3,264 B)
Offset 0x7000 (28,672)  : tensor payload area   (each tensor offset aligned to header.tensor_align,
                                                 default 128 B; inter-tensor gaps zero-filled)
```

- **Checksums:** Standard IEEE 802.3 CRC32 (`0xEDB88320`, init `~0u`, xorout `~0u`):
  - `header_crc32` (`@72`): over `[0..4095]` with bytes `72..75` zeroed.
  - `dir_crc32` (`@76`): over `[tensor_dir_off .. tensor_dir_off + tensor_dir_bytes)`.
  - `desc.crc32` (`@28` of each descriptor): over `[file_offset .. file_offset + byte_size)`.
  - `data_crc32` (`@80`): optional over `[data_off .. file_bytes)` (`Q4_VFLAG_HAS_DATA_CRC32`).
- **Dtype encodings:**
  - `Q4_VDT_F32 (0)`: 4 B/elem IEEE-754 binary32.
  - `Q4_VDT_F16 (1)`: 2 B/elem IEEE-754 binary16 (RNE).
  - `Q4_VDT_BF16 (2)`: 2 B/elem bfloat16 (bit-exact copy from HF safetensors).
  - `Q4_VDT_Q8_0 (3)`: `q4_vis_q8_0_block_t` (`34 B`: `uint16_t d` FP16 + `int8_t qs[32]`). Per-block symmetric scale `d = max(|x|) / 127.0`, `qs[i] = clamp(round(x[i] / d), -127, 127)` (`0` when `d == 0`). For `K % 32 != 0` (`mlp.linear_fc2.weight`, `K = 4304`), pad each row to `ceil(K / 32) = 135` blocks with `qs[16..31] = 0` and set `Q4_VTFLAG_Q8_TAIL_ZPAD`.
  - `Q4_VDT_Q8_ROW (4)`: per-row `float32 d` (`4 B`) + `int8_t qs[K]`, zero-padded to `row_stride_bytes = align_up(4 + K, 16)`.
- **Zero-RAM Text-Only Lifetime:**
  - `.q4v` is **not** opened or mapped during text-only startup or generation (**`0 MB` RAM**).
  - On a multimodal request: `mmap(MAP_PRIVATE, PROT_READ)` (or layer-stream `pread`) `.q4v` → encode image(s) to `[M, 2048]` FP32 embeddings (`M × 8 KiB`, e.g. `392 KiB` for `224×224`, `8 MiB` for `1024×1024`) → `munmap` + `close` `.q4v` **before** running the 40-layer LLM prefill so peak RSS never overlaps DSP expert-cache growth.
  - Layer-streaming (`pread` 1 block at a time) drops active weight RAM to **`~16.2 MiB` (`Q8_0`)** / **`~30.5 MiB` (`F16`)** plus `~32.6 MiB` for the merger!

---

## 7. Phase-2 Zero-ABI-Break `include/q4_ipc.h` Hook Specification

> **Do NOT modify `include/q4_ipc.h` in Phase 1.** `q4_cmd_t` (`256 B`) **already reserves** the exact fields needed; Phase 2 adds only two flag bits (after `Q4_STEP_FLAG_LAYER_RANGE = (1u << 17)`):

```c
/* Proposed Phase-2 additions to include/q4_ipc.h (zero struct size/offset change!) */
#define Q4_STEP_FLAG_EMBD_OVERRIDE  (1u << 18) /* embd_in_vaddr holds [batch_k, 2048] FP32
                                                  pre-mixed text + vision input embeddings */
#define Q4_STEP_FLAG_MROPE_3D       (1u << 19) /* pos_3d_vaddr holds int32_t[batch_k, 3]
                                                  interleaved M-RoPE (t, h, w) coordinates */
```

Existing `q4_cmd_t` fields reused directly (verified offsets in `include/q4_ipc.h:463-508`):
- `flags` (`@12`, `uint32_t`): set `Q4_STEP_FLAG_EMBD_OVERRIDE | Q4_STEP_FLAG_MROPE_3D` on multimodal prefill chunks (chunk size `batch_k <= 64`, reusing `IO_SCRATCH`).
- `mrope_mode` (`@52`, `uint32_t`): `0` = 1D text `(pos, pos, pos)`, `1` = 3D `pos_3d_vaddr` (`[batch_k, 3]`).
- `tokens_vaddr` (`@64`, `uint64_t`): still populated with `uint32_t[batch_k]` (with `248056` at image slots) so layer-1 PLE hashing/provenance stays exact!
- `embd_in_vaddr` (`@72`, `uint64_t`): `float[batch_k, 2048]` (`<= 64 × 2048 × 4 = 512 KiB` per prefill chunk in `IO_SCRATCH`). Host fills text rows from `token_embd` and overwrites `248056` rows with ViT `out[b, :]`. DSP broadcasts each row into the 4-stream Hyper-Connection state `H[k, s, :] = embd_in[k, :]` (`s = 0..3`) just like standard `token_embd` lookup, skipping `token_embd` gather when `Q4_STEP_FLAG_EMBD_OVERRIDE` is set. *(Existing `Q4_STEP_FLAG_HAS_EMBD_IN = (1u << 6)` remains untouched for backward compatibility with BF16/O_DIRECT paths.)*
- `pos_3d_vaddr` (`@80`, `uint64_t`): `int32_t[batch_k, 3]` (`<= 64 × 12 = 768 B`), row `k` = `{pos_t, pos_h, pos_w}`.
- `ple_emb_vaddr` (`@88`, `uint64_t`): host-gathered Engram BF16/F32 rows (`[batch_k, 2048]`) hashed using `tokens[k]` (including `248056` per §5.3).
- **Decode & speculative verify after an image:** either pass `pos_start = (uint32_t)((int64_t)cell + mrope_delta)` with `mrope_mode = 0` (when `cell + mrope_delta >= 0`, always true since `p_end >= 1`), OR pass explicit `pos_3d_vaddr` with `(cell + delta, cell + delta, cell + delta)`.

---

## 8. `224 × 224` Golden Parity Test Recipe (`Q4VE`)

1. **Synthetic deterministic test image** (unit parity only, NOT a perf claim): `224 × 224` RGB uint8 (`pw = ph = 14`, `N = 196` patches, `nx = ny = 7`, `M = 49` merged tokens). Disable `min_pixels` (`0`) so no upscaling occurs.
   - E.g., `r = (x * 255) / 223`, `g = (y * 255) / 223`, `b = ((x ^ y) & 255)` (covers gradients + sharp high-frequency edges).
2. **Reference oracle:** PyTorch / HuggingFace `Qwen4` vision forward (in `float32` math from raw `BF16` safetensors shards `00011/31/32/33`) → serialize `[49, 2048]` `F32` (`401,408 B` payload) prefixed by 64-byte `q4_vis_emb_hdr_t` (`magic = "Q4VE"`, `grid_t = 1, grid_y = 7, grid_x = 7, out_dim = 2048`).
3. **Pass thresholds (token-wise & flattened cosine similarity vs BF16-source FP32 oracle):**
   - `.q4v` (`BF16` / `FP16`): **`cos >= 0.9999`** (min per-token `cos >= 0.9995`), `max_abs_diff < 5e-2`.
   - `.q4v` (`Q8_0` / `Q8_ROW`): **`cos >= 0.9990`** (min per-token `cos >= 0.9980`), plus end-to-end real-photo visual QA check (OCR + scene description on a real JPEG/PNG photo).
4. **Additional unit checks:**
   - Non-square aspect ratio (e.g. `384 × 256` → `nx = 12, ny = 8, M = 96`, post-image `p_next = p + 12`, `delta = 12 - 96 = -84`) verifying `tx` vs `ty` orientation in both `pos_embed` and 2D RoPE (catches swapped X/Y bugs invisible on square `224×224`!).
   - Verify `smart_resize` at `min_pixels` upscale, `max_pixels` downscale, and exact multiple-of-32 pass-through.
   - Verify `q4_vis_header_t`, `dir_crc32`, and all `333` tensor `crc32` checks in `tools/pack_vision.py --verify`.
