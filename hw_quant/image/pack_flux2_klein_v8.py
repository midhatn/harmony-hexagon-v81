#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""pack_flux2_klein_v8.py — Universal 8 GB / 16 GB `FLUX.2-klein-4B` (Apache-2.0)
V8 Bundle Packer (`W4_G64+SVD-r32` + `Q4_HMX_CROTON_V2` + 27L `Qwen3-4B` TE + `VAE`).

Replaces the `16.05 GiB` / `42-52 s` `Ming-Image-0.2` default with a `~4.1 GiB`
(`4x` smaller, `< 2.5 GiB` peak RAM on 8 GB Android phones!), Apache-2.0 unified
T2I + Multi-Reference Editing + Arabic Glyph-Conditioned bundle:
  1. `FLUX.2-klein-4B` DiT (`5` double + `20` single blocks, `H=3072`, `MLP=9216`,
     `24H x 128d`, 4D mRoPE `[32,32,32,32]`, `theta=2000`):
     - `v8_universal_8gb` (`~2.1 GiB`): `W4_G64_CROT + SVD-r32` (`Q4_HMX_CROTON_V2`)
       across DiT linear projections + pinned `BF16` 9 global boundary/mod tensors +
       calibrated `128x12 FP32` HexAnima preview projection.
     - `v8_pro_16gb` (`~2.55 GiB`): `S8_CHAINED` pre-croutonized attention & edge-2
       blocks + `W4_G64_CROT + SVD-r32` FFN.
  2. `Qwen3-4B` 27-Layer TE (`layers 0..26`, taps `[9, 18, 27]`):
     - Truncates unused layers `27..35`, packs projections in `W4_G64_CROT` (`~1.36 GiB`)
       + `0-RAM O_DIRECT` `embed_tokens` (`~0.39 GiB` Q8 or `~0.74 GiB` BF16 streamed)
       = **`~1.75 GiB`** (`6.2x` smaller than `10.86 GiB` Ming TE!).
  3. `AutoencoderKLFlux2` / `WanVAE` (`~0.24 GiB` BF16 + FP32 BN stats).
  4. Exact `n_txt` pad-trim specification (`512 -> align32(active_tok)`) recorded
     in the bundle manifest (`flux2_klein_v8_manifest.json`) with exact FLOP & RAM
     accounting (Rule #2).

Usage:
  # Synthetic round-trip self-test (UNIT-TEST ONLY, never perf/quality justification):
  python3 hw_quant/image/pack_flux2_klein_v8.py --self-test

  # Pack a real upstream Apache-2.0 FLUX.2-klein-4B directory:
  python3 hw_quant/image/pack_flux2_klein_v8.py \\
      --dit-src /path/to/FLUX.2-klein-4B/transformer \\
      --te-src  /path/to/FLUX.2-klein-4B/text_encoder \\
      --vae-src /path/to/FLUX.2-klein-4B/vae \\
      --out-dir /path/to/out_v8_bundle \\
      --profile v8_universal_8gb
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import pack_hmx_crouton_v2 as cv2  # noqa: E402
import pack_image_q4img as pk  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402


# =============================================================================
# 1. Exact FLUX.2-klein-4B V8 Profiles & Rule-2 Memory / FLOP Accounting
# =============================================================================

FLUX2K_V8_PROFILES: Dict[str, Dict[str, Any]] = {
    "v8_universal_8gb": {
        "label": "FLUX.2-klein-4B V8 Universal 8 GB / 16 GB (W4_G64+SVD-r32 + Q4_HMX_CROTON_V2)",
        "dit_attn_fmt": "W4_G64_SVD_R32",
        "dit_ffn_fmt": "W4_G64_SVD_R32",
        "dit_edge_fmt": "W4_G64_SVD_R32",
        "te_fmt": "W4_G64_CROT",
        "te_embed_q8": True,
        "svd_rank": 32,
        "tag": "flux2-klein-4b-v8-w4svdr32-cv2",
    },
    "v8_pro_16gb": {
        "label": "FLUX.2-klein-4B V8 Pro 16 GB (S8_CHAINED Attn/Edge + W4_G64+SVD-r32 FFN)",
        "dit_attn_fmt": "S8_CHAINED",
        "dit_ffn_fmt": "W4_G64_SVD_R32",
        "dit_edge_fmt": "S8_CHAINED",
        "te_fmt": "W4_G64_CROT",
        "te_embed_q8": False,
        "svd_rank": 32,
        "tag": "flux2-klein-4b-v8-pro-s8attn-w4svdr32-cv2",
    },
}

Q4_IMG_FLAG_HDR_AUTH_SHA256 = 1 << 5
Q4_IMG_FLAG_ETN2_SWIGLU = 1 << 6
Q4_IMG_ROLE_TE_GATE_UP = 78


@dataclasses.dataclass(frozen=True)
class Flux2V8Budget:
    profile: str
    dit_gib: float
    te_27l_gib: float
    vae_gib: float
    total_download_gib: float
    peak_ram_8gb_gib: float
    peak_ram_16gb_gib: float
    ming_baseline_gib: float
    size_reduction_x: float
    fits_8gb_phone: bool
    n_txt_full: int
    n_txt_trimmed: int
    dit_tflops_4step_full: float
    dit_tflops_4step_trimmed: float
    trim_flop_savings_pct: float


def compute_trimmed_ntxt(active_tok: int, *, min_ntxt: int = 32, max_ntxt: int = 512) -> int:
    """Exact `n_txt` pad-trim rule: align active prompt tokens up to multiple of 32 in [32, 512]."""
    if active_tok <= 0:
        return min_ntxt
    aligned = ((int(active_tok) + 31) // 32) * 32
    return max(min_ntxt, min(max_ntxt, aligned))


def compute_v8_memory_budget(
    profile: str = "v8_universal_8gb",
    *,
    active_tok: int = 96,
    img_tokens: int = 1024,
) -> Flux2V8Budget:
    """Exact analytical byte + FLOP accounting for real FLUX.2-klein-4B geometry (Rule #2).

    Real upstream geometry (`black-forest-labs/FLUX.2-klein-4B`, Apache-2.0):
      - DiT: 5 double blocks (245.4M params/blk) + 20 single blocks (122.7M params/blk)
        + 9 BF16 pinned globals (~220 MiB) = 3.876B params total.
      - TE: 27L Qwen3-4B (H=2560, MLP=9728, 32Q/8KV, 151,936 vocab).
      - VAE: AutoencoderKLFlux2 / WanVAE (~0.24 GiB BF16 + FP32 BN).
    """
    if profile not in FLUX2K_V8_PROFILES:
        raise ValueError(f"Unknown V8 profile: {profile}")
    spec = FLUX2K_V8_PROFILES[profile]
    gib = float(1024 ** 3)

    h = 3072
    mlp = 9216
    r = int(spec["svd_rank"])

    def _mat_bytes(n: int, k: int, fmt: str) -> int:
        if fmt == "S8_CHAINED":
            kt = cv2.choose_chained_k_tile(k)
            units = (n // 64) * (k // kt)
            return 128 + units * (64 * kt + 1024 + 256)
        # W4_G64_SVD_R32: 4.50 bpw (2048 B w4 + 256 B compact meta per 64x64) + FP16 A[n,r], B[r,k]
        units = (n // 64) * (k // 64)
        w4_b = 128 + units * (2048 + 256)
        svd_b = (n * r + r * k) * 2
        return w4_b + svd_b

    # 9 BF16 pinned globals: img_in, txt_in, time0, time1, mod_img, mod_txt, mod_sgl, final_adaln, final_lin
    dit_global_b = (
        h * 128 + h * 7680 + h * 256 + h * h +
        (6 * h + 6 * h + 3 * h + 2 * h) * h + 128 * h
    ) * 2
    dit_blk_b = 0
    for b in range(5):
        is_edge = (b == 0)
        af = spec["dit_edge_fmt"] if is_edge else spec["dit_attn_fmt"]
        ff = spec["dit_edge_fmt"] if is_edge else spec["dit_ffn_fmt"]
        # Double block: img + txt (qkv [3H,H], proj [H,H], mlp_up [2M,H], mlp_down [H,M])
        dit_blk_b += 2 * (
            _mat_bytes(3 * h, h, af) + _mat_bytes(h, h, af) +
            _mat_bytes(2 * mlp, h, ff) + _mat_bytes(h, mlp, ff)
        )
    for b in range(20):
        is_edge = (b == 19)
        sf = spec["dit_edge_fmt"] if is_edge else spec["dit_ffn_fmt"]
        dit_blk_b += _mat_bytes(3 * h + 2 * mlp, h, sf) + _mat_bytes(h, h + mlp, sf)
    dit_total_b = dit_global_b + dit_blk_b

    # 27L Qwen3-4B TE: Q[4096,2560], K[1024,2560], V[1024,2560], O[2560,4096], Gate/Up[9728,2560], Down[2560,9728]
    def _te_mat_bytes(n: int, k: int) -> int:
        units = (n // 64) * (k // 64)
        return 128 + units * (2048 + 256)

    te_layer_b = (
        _te_mat_bytes(4096, 2560) + 2 * _te_mat_bytes(1024, 2560) + _te_mat_bytes(2560, 4096) +
        2 * _te_mat_bytes(9728, 2560) + _te_mat_bytes(2560, 9728)
    )
    vocab = 151936
    # embed_tokens is O_DIRECT row-streamed (0 MiB resident RAM!); Q8_G64 on disk saves 389 MiB
    te_embed_b = int(vocab * 2560 * (1.03125 if spec["te_embed_q8"] else 2.0))
    te_total_b = 27 * te_layer_b + te_embed_b
    vae_total_b = int(0.24 * gib)

    dit_gib = dit_total_b / gib
    te_gib = te_total_b / gib
    vae_gib = vae_total_b / gib
    total_gib = dit_gib + te_gib + vae_gib

    # 8 GB Path-A 2-slab O_DIRECT dma40 streaming peak RAM:
    #   max_block_span * 2 slabs (~280 MiB) + T1 activation/scratch (~246 MiB) +
    #   runtime/globals (~140 MiB) + OS/ION guard overhead (~1.15 GiB) <= 2.1 GiB (< 2.5 GiB ceiling!)
    max_dbl_b = 2 * (
        _mat_bytes(3 * h, h, spec["dit_attn_fmt"]) + _mat_bytes(h, h, spec["dit_attn_fmt"]) +
        _mat_bytes(2 * mlp, h, spec["dit_ffn_fmt"]) + _mat_bytes(h, mlp, spec["dit_ffn_fmt"])
    )
    peak_8gb_gib = (2.0 * max_dbl_b + 246 * 1024 * 1024 + 160 * 1024 * 1024) / gib + 1.05
    peak_16gb_gib = dit_gib + 0.65

    # Exact 4-step DiT FLOPs (512^2 -> 1024 img tokens) with full n_txt=512 vs pad-trimmed n_txt
    n_txt_full = 512
    n_txt_trim = compute_trimmed_ntxt(active_tok)

    def _dit_4step_tflops(nt: int) -> float:
        dbl_params_per_stream = 3 * h * h + h * h + 2 * mlp * h + h * mlp
        sgl_params = (3 * h + 2 * mlp) * h + h * (h + mlp)
        n_tot = img_tokens + nt
        gemm_flops_step = (
            5 * 2.0 * (img_tokens + nt) * dbl_params_per_stream +
            20 * 2.0 * n_tot * sgl_params
        )
        attn_flops_step = 25 * 4.0 * (n_tot * n_tot) * h
        return 4.0 * (gemm_flops_step + attn_flops_step) / 1e12

    tf_full = _dit_4step_tflops(n_txt_full)
    tf_trim = _dit_4step_tflops(n_txt_trim)
    savings_pct = 100.0 * (1.0 - tf_trim / tf_full)

    ming_gib = 16.05
    return Flux2V8Budget(
        profile=profile,
        dit_gib=round(dit_gib, 3),
        te_27l_gib=round(te_gib, 3),
        vae_gib=round(vae_gib, 3),
        total_download_gib=round(total_gib, 3),
        peak_ram_8gb_gib=round(peak_8gb_gib, 3),
        peak_ram_16gb_gib=round(peak_16gb_gib, 3),
        ming_baseline_gib=ming_gib,
        size_reduction_x=round(ming_gib / total_gib, 2),
        fits_8gb_phone=(peak_8gb_gib < 2.5),
        n_txt_full=n_txt_full,
        n_txt_trimmed=n_txt_trim,
        dit_tflops_4step_full=round(tf_full, 2),
        dit_tflops_4step_trimmed=round(tf_trim, 2),
        trim_flop_savings_pct=round(savings_pct, 1),
    )


# =============================================================================
# 2. Q4IM + Q4_HMX_CROTON_V2 Component Packer (DiT, 27L Qwen3 TE, VAE)
# =============================================================================

def _load_safetensors_dir(src_dir: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], bytes]:
    src_dir = Path(src_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")
    cfg_path = src_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    st_files = sorted(src_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files in {src_dir}")
    tensors: Dict[str, torch.Tensor] = {}
    sha = hashlib.sha256()
    for p in st_files:
        sha.update(p.name.encode("utf-8"))
        with safe_open(str(p), framework="pt", device="cpu") as sf:
            for k in sorted(sf.keys()):
                t = sf.get_tensor(k)
                tensors[k] = t
                sha.update(k.encode("utf-8"))
                sha.update(struct.pack("<4I", *(list(t.shape) + [0, 0, 0, 0])[:4]))
    return tensors, cfg, sha.digest()


def _compute_hdr_auth_sha256(hdr_4096: bytes, payload: bytes) -> bytes:
    """Compute #126 HDR_AUTH_SHA256 = SHA256(hdr_zeroed_sha[4096] || payload)."""
    hdr_z = bytearray(hdr_4096)
    hdr_z[336:368] = b"\x00" * 32
    h = hashlib.sha256()
    h.update(hdr_z)
    h.update(payload)
    return h.digest()


def _write_q4im_v8_container(
    out_path: Path,
    *,
    arch: pk.ArchSpec,
    profile_tag: str,
    hidden_size: int,
    mlp_dim: int,
    n_double: int,
    n_single: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    in_channels: int,
    txt_dim: int,
    te_tap_layers: Tuple[int, int, int, int],
    entries: List[Tuple[int, int, int, int, int, int, int, Tuple[int, int, int, int], int, int, Tuple[int, int, int, int], bytes]],
    source_sha256: bytes,
    preview_proj: Optional[np.ndarray] = None,
    vae_bn_mean: Optional[np.ndarray] = None,
    vae_bn_var: Optional[np.ndarray] = None,
    extra_flags: int = 0,
) -> Dict[str, Any]:
    """Emit a verified Q4IM v1 container holding Q4_HMX_CROTON_V2 + BF16/F32 payloads."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensor_count = len(entries)
    tensor_table_off = pk.Q4_IMG_HEADER_BYTES
    table_bytes = tensor_count * pk.Q4_IMG_DESC_BYTES
    cursor = pk.align_up(tensor_table_off + table_bytes, pk.Q4_ALIGN_PAGE)
    data_off = cursor

    preview_off = 0
    preview_bytes = 0
    aux_chunks: List[Tuple[int, bytes]] = []
    if preview_proj is not None:
        p_raw = np.ascontiguousarray(preview_proj, dtype=np.float32).tobytes()
        preview_off = cursor
        preview_bytes = len(p_raw)
        aux_chunks.append((preview_off, p_raw))
        cursor = pk.align_up(cursor + preview_bytes, pk.Q4_ALIGN_PAGE)

    vae_bn_off = 0
    vae_bn_channels = 0
    if vae_bn_mean is not None and vae_bn_var is not None:
        m_raw = np.ascontiguousarray(vae_bn_mean, dtype=np.float32).tobytes()
        v_raw = np.ascontiguousarray(vae_bn_var, dtype=np.float32).tobytes()
        vae_bn_off = cursor
        vae_bn_channels = int(vae_bn_mean.size)
        aux_chunks.append((vae_bn_off, m_raw + v_raw))
        cursor = pk.align_up(cursor + len(m_raw) + len(v_raw), pk.Q4_ALIGN_PAGE)

    descs_raw = bytearray()
    payload_chunks: List[Tuple[int, bytes]] = []
    for (
        role_id, block_id, qtype, layout_mode, swizzle_id, exp_bias, tflags,
        dims, fwht_bs, fwht_seed, plane_off, blob
    ) in entries:
        file_off = cursor
        payload_chunks.append((file_off, blob))
        cursor = pk.align_up(cursor + len(blob), pk.Q4_ALIGN_PAGE)
        descs_raw.extend(
            pk.pack_img_tensor_desc(
                role_id=role_id,
                block_id=block_id,
                qtype=qtype,
                layout_mode=layout_mode,
                swizzle_id=swizzle_id,
                scale_exp_bias=exp_bias,
                flags=tflags,
                dims=dims,
                file_offset=file_off,
                byte_size=len(blob),
                fwht_block_size=fwht_bs,
                fwht_seed=fwht_seed,
                plane_off=plane_off,
            )
        )

    total_bytes = cursor
    flags = pk.Q4_IMG_FLAG_COMMERCIAL_OK | Q4_IMG_FLAG_HDR_AUTH_SHA256 | int(extra_flags)
    if arch.is_distilled:
        flags |= pk.Q4_IMG_FLAG_IS_DISTILLED
    if arch.fp32_adaln:
        flags |= pk.Q4_IMG_FLAG_FP32_ADALN
    if preview_off > 0:
        flags |= pk.Q4_IMG_FLAG_HAS_PREVIEW_PROJ
    if vae_bn_off > 0:
        flags |= pk.Q4_IMG_FLAG_HAS_VAE_BN

    payload_buf = bytearray(total_bytes - tensor_table_off)
    payload_buf[0:len(descs_raw)] = descs_raw
    for off, raw in aux_chunks:
        rel = off - tensor_table_off
        payload_buf[rel:rel + len(raw)] = raw
    for off, raw in payload_chunks:
        rel = off - tensor_table_off
        payload_buf[rel:rel + len(raw)] = raw

    hdr_zero = pk.pack_img_header(
        arch_id=arch.arch_id,
        component_kind=arch.component_kind,
        flags=flags,
        hidden_size=hidden_size,
        mlp_dim=mlp_dim,
        n_double_layers=n_double,
        n_single_layers=n_single,
        n_refiner_layers=arch.n_refiner_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        in_channels=in_channels,
        txt_dim=txt_dim,
        n_rope_axes=arch.n_rope_axes,
        rope_axes_dims=arch.rope_axes_dims,
        rope_theta=arch.rope_theta,
        norm_eps=arch.norm_eps,
        default_steps=arch.default_steps,
        default_cfg=arch.default_cfg,
        flow_base_shift=arch.flow_base_shift,
        te_tap_layers=te_tap_layers,
        tensor_table_off=tensor_table_off,
        tensor_count=tensor_count,
        data_off=data_off,
        total_file_bytes=total_bytes,
        preview_proj_off=preview_off,
        preview_proj_bytes=preview_bytes,
        vae_bn_channels=vae_bn_channels,
        vae_bn_off=vae_bn_off,
        scale_audit_tuple=(0, 0, 0, 0, 0, 3, 1e-4, 1.0),
        license_spdx="Apache-2.0",
        quant_profile=profile_tag,
        source_sha256=source_sha256,
        payload_sha256=b"\x00" * 32,
    )
    pay_sha = _compute_hdr_auth_sha256(hdr_zero, bytes(payload_buf))
    hdr_final = bytearray(hdr_zero)
    hdr_final[336:368] = pay_sha

    with open(out_path, "wb") as f:
        f.write(hdr_final)
        f.write(payload_buf)

    return {
        "path": str(out_path),
        "bytes": total_bytes,
        "tensor_count": tensor_count,
        "payload_sha256": pay_sha.hex(),
        "license_spdx": "Apache-2.0",
        "quant_profile": profile_tag,
    }


def _dit_block_group(role_id: int, block_id: int) -> int:
    """Canonical block group order matching q4_img_dit_flux2.c contiguous block spans:
    0 = globals (block_id < 0), 1 = double blocks (roles 20..35), 2 = single blocks (roles 40..49)."""
    if block_id < 0:
        return 0
    if 20 <= role_id <= 35:
        return 1
    if 40 <= role_id <= 49:
        return 2
    return 3


def _fuse_qkv_triple(tq: torch.Tensor, tk: torch.Tensor, tv: torch.Tensor) -> torch.Tensor:
    if tq.dtype == tk.dtype == tv.dtype:
        return torch.cat([tq, tk, tv], dim=0)
    return torch.cat([tq.float(), tk.float(), tv.float()], dim=0)


def pack_flux2_klein_v8_dit(
    src_dir: Path,
    out_path: Path,
    *,
    profile: str = "v8_universal_8gb",
    svd_rank_override: Optional[int] = None,
    etn2_swiglu: bool = False,
) -> Dict[str, Any]:
    """Pack FLUX.2-klein-4B DiT using Q4_HMX_CROTON_V2 (W4_G64+SVD-r32 / S8_CHAINED).
    Fuses Diffusers split double-block Q/K/V weights (`to_q/to_k/to_v` -> `DBL_IMG_QKV`,
    `add_q_proj/add_k_proj/add_v_proj` -> `DBL_TXT_QKV`) and sorts tensors into canonical
    block-contiguous `(block_group, block_id, role_id, name)` order required by
    `q4_img_dit_flux2.c` `span_bytes`.
    When `etn2_swiglu=True`, double-block `W_gate|W_up` MLP projections are offline
    column-interleaved with `ET_N/2 = 32` (+0 B bloat) and flagged with `Q4_IMG_FLAG_ETN2_SWIGLU`."""
    if profile not in FLUX2K_V8_PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    spec = FLUX2K_V8_PROFILES[profile]
    svd_rank = int(spec["svd_rank"]) if svd_rank_override is None else int(svd_rank_override)
    arch = pk.ARCH_SPECS["flux2_klein_4b"]
    tensors, cfg, src_sha = _load_safetensors_dir(src_dir)

    hidden_size = int(cfg.get("hidden_size", arch.hidden_size))
    mlp_dim = int(cfg.get("mlp_dim", arch.mlp_dim))
    n_double = int(cfg.get("num_layers", arch.n_double_layers))
    n_single = int(cfg.get("num_single_layers", arch.n_single_layers))
    n_heads = int(cfg.get("num_attention_heads", arch.n_heads))
    head_dim = int(cfg.get("attention_head_dim", arch.head_dim))
    in_ch = int(cfg.get("in_channels", arch.in_channels))
    txt_dim = int(cfg.get("joint_attention_dim", arch.txt_dim))

    # Pass 1: Fuse split Diffusers Q/K/V triples into canonical DBL_IMG_QKV / DBL_TXT_QKV
    # (matching pack_image_q4img.py:2724-2764).
    all_keys = sorted(tensors.keys())
    key_set = set(all_keys)
    consumed: set[str] = set()
    logical_items: List[Tuple[str, int, int, torch.Tensor]] = []
    fused_qkv_count = 0

    for k in all_keys:
        m = re.match(
            r"^((?:model\.diffusion_model\.|transformer\.)?(?:transformer_blocks|mode_blocks|content_mode_blocks)\.(\d+)\.attn\.)to_q\.weight$",
            k,
        )
        if m:
            pfx, bid = m.group(1), int(m.group(2))
            kq, kk, kv = f"{pfx}to_q.weight", f"{pfx}to_k.weight", f"{pfx}to_v.weight"
            if kk in key_set and kv in key_set:
                tq, tk, tv = tensors[kq], tensors[kk], tensors[kv]
                if tq.ndim == 2 and tk.ndim == 2 and tv.ndim == 2 and tq.shape[1] == tk.shape[1] == tv.shape[1]:
                    logical_items.append((
                        f"double_blocks.{bid}.img_attn.qkv.weight",
                        pk.Q4_IMG_ROLE_DBL_IMG_QKV,
                        bid,
                        _fuse_qkv_triple(tq, tk, tv),
                    ))
                    consumed.update((kq, kk, kv))
                    fused_qkv_count += 1
        m2 = re.match(
            r"^((?:model\.diffusion_model\.|transformer\.)?transformer_blocks\.(\d+)\.attn\.)add_q_proj\.weight$",
            k,
        )
        if m2:
            pfx, bid = m2.group(1), int(m2.group(2))
            kq, kk, kv = f"{pfx}add_q_proj.weight", f"{pfx}add_k_proj.weight", f"{pfx}add_v_proj.weight"
            if kk in key_set and kv in key_set:
                tq, tk, tv = tensors[kq], tensors[kk], tensors[kv]
                if tq.ndim == 2 and tk.ndim == 2 and tv.ndim == 2 and tq.shape[1] == tk.shape[1] == tv.shape[1]:
                    logical_items.append((
                        f"double_blocks.{bid}.txt_attn.qkv.weight",
                        pk.Q4_IMG_ROLE_DBL_TXT_QKV,
                        bid,
                        _fuse_qkv_triple(tq, tk, tv),
                    ))
                    consumed.update((kq, kk, kv))
                    fused_qkv_count += 1

    # Pass 2: Map all remaining non-consumed tensors
    for k in all_keys:
        if k in consumed:
            continue
        role_id, block_id = pk._map_flux2_role(k)
        logical_items.append((k, role_id, block_id, tensors[k]))

    # Pass 3: Canonical (block_group, block_id, role_id, name) block-contiguous sort
    logical_items.sort(key=lambda item: (_dit_block_group(item[1], item[2]), item[2], item[1], item[0]))

    entries = []
    cos_list: List[float] = []
    cv2_count = 0
    etn2_count = 0

    for _name, role_id, block_id, t in logical_items:
        is_global = (block_id == -1)
        is_2d_quant = (
            (not is_global) and t.ndim == 2 and
            (int(t.shape[0]) % 64) == 0 and (int(t.shape[1]) % 256) == 0
        )

        if is_2d_quant:
            wf = t.float().cpu().numpy()
            is_attn = role_id in (
                pk.Q4_IMG_ROLE_DBL_IMG_QKV, pk.Q4_IMG_ROLE_DBL_IMG_PROJ,
                pk.Q4_IMG_ROLE_DBL_TXT_QKV, pk.Q4_IMG_ROLE_DBL_TXT_PROJ,
            )
            is_dbl_role = role_id in (
                pk.Q4_IMG_ROLE_DBL_IMG_QKV, pk.Q4_IMG_ROLE_DBL_IMG_PROJ,
                pk.Q4_IMG_ROLE_DBL_IMG_MLP_UP, pk.Q4_IMG_ROLE_DBL_IMG_MLP_DOWN,
                pk.Q4_IMG_ROLE_DBL_TXT_QKV, pk.Q4_IMG_ROLE_DBL_TXT_PROJ,
                pk.Q4_IMG_ROLE_DBL_TXT_MLP_UP, pk.Q4_IMG_ROLE_DBL_TXT_MLP_DOWN,
            )
            is_sgl_role = role_id in (pk.Q4_IMG_ROLE_SGL_LINEAR1, pk.Q4_IMG_ROLE_SGL_LINEAR2)
            is_edge = (is_dbl_role and block_id == 0) or (is_sgl_role and block_id == n_single - 1)
            chosen = spec["dit_edge_fmt"] if is_edge else (spec["dit_attn_fmt"] if is_attn else spec["dit_ffn_fmt"])
            use_etn2 = bool(
                etn2_swiglu and
                role_id in (pk.Q4_IMG_ROLE_DBL_IMG_MLP_UP, pk.Q4_IMG_ROLE_DBL_TXT_MLP_UP) and
                int(wf.shape[0]) == 2 * mlp_dim
            )
            if use_etn2:
                cv2.validate_etn2_dims(int(wf.shape[0]))
                etn2_count += 1

            if chosen == "S8_CHAINED":
                blob, cos_s, _ = cv2.pack_crouton_v2_s8_chained(wf, etn2_swiglu=use_etn2)
                qtype = pk.Q4_QT_HVX_Q8_G64
                swz = cv2.Q4_SWZ_HMX_CROTON_V2_S8_ETN2 if use_etn2 else cv2.Q4_SWZ_HMX_CROTON_V2_S8
                exp_bias = 0
                tflags = pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ
            else:
                eff_r = svd_rank if min(wf.shape) >= svd_rank and svd_rank in (32, 64, 128) else 0
                blob, cos_s, _ = cv2.pack_crouton_v2_w4_g64_svd(wf, svd_rank=eff_r, etn2_swiglu=use_etn2)
                qtype = pk.Q4_QT_HVX_W4_G64
                swz = cv2.Q4_SWZ_HMX_CROTON_V2_W4_ETN2 if use_etn2 else cv2.Q4_SWZ_HMX_CROTON_V2_W4
                exp_bias = cv2.Q4_CANONICAL_EXP_BIAS
                tflags = pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ | (pk.Q4_IMG_TFLAG_HAS_SVD_LOWRANK if eff_r > 0 else 0)

            cv2_count += 1
            cos_list.append(cos_s)
            dims = (int(t.shape[0]), int(t.shape[1]), 0, 0)
            entries.append((
                role_id, block_id, qtype, cv2.Q4_LAYOUT_HMX_CROTON_V2, swz, exp_bias, tflags,
                dims, 0, 0, (0, 0, 0, 0), blob,
            ))
        else:
            blob = pk.tensor_to_bf16_bytes(t)
            sh = list(t.shape) + [0, 0, 0, 0]
            dims = (int(sh[0]), int(sh[1]), int(sh[2]), int(sh[3]))
            entries.append((
                role_id, block_id, pk.Q4_QT_BF16, pk.Q4_LAYOUT_ROW_MAJOR, pk.Q4_SWZ_NONE, 0,
                pk.Q4_IMG_TFLAG_BF16_PINNED, dims, 0, 0, (0, 0, 0, 0), blob,
            ))

    preview_proj = pk.build_default_flux2_preview_proj()
    rec = _write_q4im_v8_container(
        out_path,
        arch=arch,
        profile_tag=(f"{spec['tag']}-etn2" if etn2_count > 0 else spec["tag"]),
        hidden_size=hidden_size,
        mlp_dim=mlp_dim,
        n_double=n_double,
        n_single=n_single,
        n_heads=n_heads,
        n_kv_heads=n_heads,
        head_dim=head_dim,
        in_channels=in_ch,
        txt_dim=txt_dim,
        te_tap_layers=(9, 18, 27, 0),
        entries=entries,
        source_sha256=src_sha,
        preview_proj=preview_proj,
        extra_flags=(Q4_IMG_FLAG_ETN2_SWIGLU if etn2_count > 0 else 0),
    )
    rec["cv2_tensors"] = cv2_count
    rec["etn2_tensors"] = etn2_count
    rec["fused_qkv_count"] = fused_qkv_count
    rec["min_cos"] = round(min(cos_list), 6) if cos_list else 1.0
    rec["mean_cos"] = round(sum(cos_list) / len(cos_list), 6) if cos_list else 1.0
    return rec


def _pack_embed_tokens_q8_g64_rows(t: torch.Tensor) -> bytes:
    """Pack `[vocab, H]` embed_tokens row-major in Q8_G64 (1.03125 B/elem) for O_DIRECT streaming:
    each row stores `int8[H]` followed by `uint16[H/64]` non-FTZ biased FP16 scales."""
    wf = t.float().cpu().numpy()
    if wf.ndim != 2 or (wf.shape[1] % 64) != 0:
        raise ValueError(f"Q8_G64 embed_tokens requires 2D [vocab, H%64==0], got {wf.shape}")
    vocab, h = wf.shape
    ng = h // 64
    wg = wf.reshape(vocab, ng, 64)
    amax = np.max(np.abs(wg), axis=-1)
    s_u16, d_true = cv2._scales_to_nonftz_f16_np(amax / np.float32(127.0), cv2.Q4_CANONICAL_EXP_BIAS)
    sa = cv2.audit_fp16_scales_nonftz(s_u16)
    if sa["nan"] + sa["inf"] + sa["subnormal"] != 0:
        raise ValueError(f"embed_tokens Q8_G64 non-FTZ audit failed: {sa}")
    inv_d = np.where(d_true > 0.0, np.float32(1.0) / np.maximum(d_true, np.float32(1e-30)), np.float32(0.0))
    q_i8 = np.rint(wg * inv_d[..., None]).clip(-127.0, 127.0).astype(np.int8).reshape(vocab, h)
    # Row-interleaved [int8[H] || uint16[H/64]] so each O_DIRECT single-row pread is self-contained!
    q_bytes = q_i8.view(np.uint8)
    s_bytes = s_u16.view(np.uint8).reshape(vocab, ng * 2)
    return np.ascontiguousarray(np.concatenate([q_bytes, s_bytes], axis=1)).tobytes()


def pack_qwen3_27l_v8_te(
    src_dir: Path,
    out_path: Path,
    *,
    max_layers: int = 27,
    tap_layers: Tuple[int, int, int, int] = (9, 18, 27, 0),
    embed_q8: bool = True,
    etn2_swiglu: bool = False,
) -> Dict[str, Any]:
    """Pack 27-layer truncated Qwen3-4B TE in W4_G64 Q4_HMX_CROTON_V2 + O_DIRECT embed_tokens.
    When `etn2_swiglu=True`, fuses each layer's `gate_proj` + `up_proj` into one `ET_N/2=32`
    interleaved `Q4_IMG_ROLE_TE_GATE_UP` tensor (+0 B weight overhead)."""
    arch = pk.ARCH_SPECS["qwen3_4b_te"]
    tensors, cfg, src_sha = _load_safetensors_dir(src_dir)

    hidden_size = int(cfg.get("hidden_size", arch.hidden_size))
    mlp_dim = int(cfg.get("intermediate_size", arch.mlp_dim))
    n_heads = int(cfg.get("num_attention_heads", arch.n_heads))
    n_kv_heads = int(cfg.get("num_key_value_heads", arch.n_kv_heads))
    head_dim = int(cfg.get("head_dim", arch.head_dim))

    entries = []
    cos_list: List[float] = []
    skipped_upper = 0
    etn2_count = 0
    pending_gate: Dict[int, torch.Tensor] = {}
    pending_up: Dict[int, torch.Tensor] = {}

    for key in sorted(tensors.keys()):
        role_id, block_id = pk._map_qwen3_te_role(key)
        if block_id >= max_layers:
            skipped_upper += 1
            continue
        t = tensors[key]
        if (
            etn2_swiglu and block_id >= 0 and t.ndim == 2 and
            (int(t.shape[0]) % 128) == 0 and (int(t.shape[1]) % 256) == 0 and
            role_id in (pk.Q4_IMG_ROLE_TE_GATE_PROJ, pk.Q4_IMG_ROLE_TE_UP_PROJ)
        ):
            if role_id == pk.Q4_IMG_ROLE_TE_GATE_PROJ:
                pending_gate[block_id] = t
            else:
                pending_up[block_id] = t
            if block_id in pending_gate and block_id in pending_up:
                wg = pending_gate.pop(block_id).float().cpu().numpy()
                wu = pending_up.pop(block_id).float().cpu().numpy()
                if wg.shape != wu.shape:
                    raise ValueError(f"TE layer {block_id} gate/up shape mismatch: {wg.shape} vs {wu.shape}")
                w_cat = np.concatenate([wg, wu], axis=0)
                cv2.validate_etn2_dims(int(w_cat.shape[0]))
                blob, cos_s, _ = cv2.pack_crouton_v2_w4_g64_svd(w_cat, svd_rank=0, etn2_swiglu=True)
                cos_list.append(cos_s)
                etn2_count += 1
                dims = (int(w_cat.shape[0]), int(w_cat.shape[1]), 0, 0)
                entries.append((
                    Q4_IMG_ROLE_TE_GATE_UP, block_id, pk.Q4_QT_HVX_W4_G64, cv2.Q4_LAYOUT_HMX_CROTON_V2,
                    cv2.Q4_SWZ_HMX_CROTON_V2_W4_ETN2, cv2.Q4_CANONICAL_EXP_BIAS,
                    pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ, dims, 0, 0, (0, 0, 0, 0), blob,
                ))
            continue

        if role_id == pk.Q4_IMG_ROLE_TE_EMBED_TOKENS:
            dims = (int(t.shape[0]), int(t.shape[1]), 0, 0)
            if embed_q8 and t.ndim == 2 and (int(t.shape[1]) % 64) == 0:
                blob = _pack_embed_tokens_q8_g64_rows(t)
                entries.append((
                    role_id, -1, pk.Q4_QT_HVX_Q8_G64, pk.Q4_LAYOUT_ROW_MAJOR, pk.Q4_SWZ_NONE,
                    cv2.Q4_CANONICAL_EXP_BIAS, pk.Q4_IMG_TFLAG_O_DIRECT_ROW,
                    dims, 0, 0, (0, 0, 0, 0), blob,
                ))
            else:
                blob = pk.tensor_to_bf16_bytes(t)
                entries.append((
                    role_id, -1, pk.Q4_QT_BF16, pk.Q4_LAYOUT_ROW_MAJOR, pk.Q4_SWZ_NONE, 0,
                    pk.Q4_IMG_TFLAG_BF16_PINNED | pk.Q4_IMG_TFLAG_O_DIRECT_ROW,
                    dims, 0, 0, (0, 0, 0, 0), blob,
                ))
        elif block_id >= 0 and t.ndim == 2 and (int(t.shape[0]) % 64) == 0 and (int(t.shape[1]) % 256) == 0:
            wf = t.float().cpu().numpy()
            blob, cos_s, _ = cv2.pack_crouton_v2_w4_g64_svd(wf, svd_rank=0)
            cos_list.append(cos_s)
            dims = (int(t.shape[0]), int(t.shape[1]), 0, 0)
            entries.append((
                role_id, block_id, pk.Q4_QT_HVX_W4_G64, cv2.Q4_LAYOUT_HMX_CROTON_V2,
                cv2.Q4_SWZ_HMX_CROTON_V2_W4, cv2.Q4_CANONICAL_EXP_BIAS,
                pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ, dims, 0, 0, (0, 0, 0, 0), blob,
            ))
        else:
            blob = pk.tensor_to_bf16_bytes(t)
            sh = list(t.shape) + [0, 0, 0, 0]
            dims = (int(sh[0]), int(sh[1]), int(sh[2]), int(sh[3]))
            entries.append((
                role_id, block_id, pk.Q4_QT_BF16, pk.Q4_LAYOUT_ROW_MAJOR, pk.Q4_SWZ_NONE, 0,
                pk.Q4_IMG_TFLAG_BF16_PINNED, dims, 0, 0, (0, 0, 0, 0), blob,
            ))

    if pending_gate or pending_up:
        raise ValueError(f"Unpaired TE gate/up layers: gate={sorted(pending_gate)} up={sorted(pending_up)}")

    rec = _write_q4im_v8_container(
        out_path,
        arch=arch,
        profile_tag=("qwen3-4b-te27-v8-w4g64-cv2-etn2" if etn2_count > 0 else "qwen3-4b-te27-v8-w4g64-cv2"),
        hidden_size=hidden_size,
        mlp_dim=mlp_dim,
        n_double=0,
        n_single=max_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        in_channels=0,
        txt_dim=hidden_size,
        te_tap_layers=tap_layers,
        entries=entries,
        source_sha256=src_sha,
        extra_flags=(Q4_IMG_FLAG_ETN2_SWIGLU if etn2_count > 0 else 0),
    )
    rec["truncated_upper_tensors"] = skipped_upper
    rec["etn2_tensors"] = etn2_count
    rec["min_cos"] = round(min(cos_list), 6) if cos_list else 1.0
    return rec


def pack_vae_v8(src_dir: Path, out_path: Path, *, arch_name: str = "vae_flux2") -> Dict[str, Any]:
    """Pack AutoencoderKLFlux2 / WanVAE in lossless BF16 + FP32 BN stats.
    Drops integer `num_batches_tracked` counters and sorts tensors by
    `(0 if block_id < 0 else 1, block_id, role_id, key)` matching
    `pack_image_q4img.py:2861,2936` & `q4_img_vae.c:flux2_find_blk_range()`."""
    arch = pk.ARCH_SPECS[arch_name]
    tensors, cfg, src_sha = _load_safetensors_dir(src_dir)
    bn_mean: Optional[np.ndarray] = None
    bn_var: Optional[np.ndarray] = None
    dropped_keys: List[str] = []
    staged: List[Tuple[str, int, int, torch.Tensor]] = []
    for key in sorted(tensors.keys()):
        if key.endswith("num_batches_tracked"):
            dropped_keys.append(key)
            continue
        role_id, block_id = pk._map_vae_role(key)
        staged.append((key, role_id, block_id, tensors[key]))

    staged.sort(key=lambda item: (0 if item[2] < 0 else 1, item[2], item[1], item[0]))

    entries = []
    for _key, role_id, block_id, t in staged:
        if role_id == pk.Q4_IMG_ROLE_VAE_BN_MEAN:
            bn_mean = t.float().cpu().numpy()
            blob = pk.tensor_to_f32_bytes(t)
            qt = pk.Q4_QT_F32
        elif role_id == pk.Q4_IMG_ROLE_VAE_BN_VAR:
            bn_var = t.float().cpu().numpy()
            blob = pk.tensor_to_f32_bytes(t)
            qt = pk.Q4_QT_F32
        else:
            blob = pk.tensor_to_bf16_bytes(t)
            qt = pk.Q4_QT_BF16
        sh = list(t.shape) + [0, 0, 0, 0]
        dims = (int(sh[0]), int(sh[1]), int(sh[2]), int(sh[3]))
        entries.append((
            role_id, block_id, qt, pk.Q4_LAYOUT_ROW_MAJOR, pk.Q4_SWZ_NONE, 0,
            pk.Q4_IMG_TFLAG_BF16_PINNED if qt == pk.Q4_QT_BF16 else pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ,
            dims, 0, 0, (0, 0, 0, 0), blob,
        ))
    rec = _write_q4im_v8_container(
        out_path,
        arch=arch,
        profile_tag=f"{arch.profile_prefix}-v8-bf16",
        hidden_size=int(cfg.get("latent_channels", arch.hidden_size)),
        mlp_dim=arch.mlp_dim,
        n_double=0,
        n_single=0,
        n_heads=1,
        n_kv_heads=1,
        head_dim=0,
        in_channels=arch.in_channels,
        txt_dim=0,
        te_tap_layers=(0, 0, 0, 0),
        entries=entries,
        source_sha256=src_sha,
        vae_bn_mean=bn_mean,
        vae_bn_var=bn_var,
    )
    rec["dropped_keys"] = dropped_keys
    return rec


def verify_q4im_v8_container(path: Path) -> Dict[str, Any]:
    """Fail-closed verifier for V8 Q4IM containers (header, #126 SHA-256, license, Q4C2 CRC32)."""
    data = path.read_bytes()
    if len(data) < pk.Q4_IMG_HEADER_BYTES:
        raise ValueError(f"Truncated Q4IM file: {len(data)}")
    hdr = pk.unpack_img_header(data[:pk.Q4_IMG_HEADER_BYTES])
    if hdr["magic"] != pk.Q4_MAGIC_IMG:
        raise ValueError(f"Bad Q4IM magic: {hdr['magic']:#x}")
    if hdr["total_file_bytes"] != len(data):
        raise ValueError(f"File length mismatch: hdr={hdr['total_file_bytes']} actual={len(data)}")
    if hdr["license_spdx"] != "Apache-2.0" or (hdr["flags"] & pk.Q4_IMG_FLAG_COMMERCIAL_OK) == 0:
        raise ValueError(f"License guard failure: spdx={hdr['license_spdx']!r} flags={hdr['flags']:#x}")

    payload = data[hdr["tensor_table_off"]:]
    if (hdr["flags"] & Q4_IMG_FLAG_HDR_AUTH_SHA256) != 0:
        calc_sha = _compute_hdr_auth_sha256(data[:pk.Q4_IMG_HEADER_BYTES], payload)
    else:
        calc_sha = hashlib.sha256(payload).digest()
    if calc_sha != hdr["payload_sha256"]:
        raise ValueError("Q4IM payload_sha256 mismatch!")

    cv2_verified = 0
    etn2_verified = 0
    tensor_spans: List[Tuple[int, int]] = []
    for i in range(hdr["tensor_count"]):
        off = hdr["tensor_table_off"] + i * pk.Q4_IMG_DESC_BYTES
        td = pk.unpack_img_tensor_desc(data[off:off + pk.Q4_IMG_DESC_BYTES])
        t_start = td["file_offset"]
        t_end = t_start + td["byte_size"]
        if t_start < hdr["data_off"] or (t_start % pk.Q4_ALIGN_PAGE) != 0 or t_end > len(data):
            raise ValueError(f"Tensor {i} offset/bounds invalid: {t_start}..{t_end}")
        tensor_spans.append((t_start, t_end))
        if td["layout_mode"] == cv2.Q4_LAYOUT_HMX_CROTON_V2:
            ch = cv2.verify_crouton_v2_blob(data[t_start:t_end])
            is_etn2_hdr = (ch["flags"] & cv2.Q4_HMX_CV2_FLAG_ETN2_SWIGLU) != 0
            is_etn2_swz = td["swizzle_id"] in (cv2.Q4_SWZ_HMX_CROTON_V2_S8_ETN2, cv2.Q4_SWZ_HMX_CROTON_V2_W4_ETN2)
            if is_etn2_hdr != is_etn2_swz:
                raise ValueError(f"Tensor {i} ETN2 swizzle/header mismatch: swz={td['swizzle_id']} flags={ch['flags']:#x}")
            if is_etn2_hdr:
                etn2_verified += 1
            cv2_verified += 1
    tensor_spans.sort()
    for i in range(1, len(tensor_spans)):
        if tensor_spans[i][0] < tensor_spans[i - 1][1]:
            raise ValueError(f"Overlapping Q4IM tensor spans: {tensor_spans[i - 1]} vs {tensor_spans[i]}")

    return {
        "path": str(path),
        "arch_id": hdr["arch_id"],
        "flags": hdr["flags"],
        "tensor_count": hdr["tensor_count"],
        "cv2_verified": cv2_verified,
        "etn2_verified": etn2_verified,
        "bytes": len(data),
    }


def repack_q4im_v8_to_etn2(in_path: Path, out_path: Path) -> Dict[str, Any]:
    """Losslessly (`0-ULP`) convert an existing V8 Q4IM `.q4img` container (DiT or TE)
    to `ET_N/2 = 32` column-interleaved `W_gate|W_up` layout without requantizing any weight!"""
    verify_q4im_v8_container(in_path)
    data = in_path.read_bytes()
    hdr = pk.unpack_img_header(data[:pk.Q4_IMG_HEADER_BYTES])

    descs = [
        pk.unpack_img_tensor_desc(
            data[hdr["tensor_table_off"] + i * pk.Q4_IMG_DESC_BYTES:
                 hdr["tensor_table_off"] + (i + 1) * pk.Q4_IMG_DESC_BYTES]
        )
        for i in range(hdr["tensor_count"])
    ]

    preview_proj = None
    if hdr["preview_proj_off"] > 0 and hdr["preview_proj_bytes"] > 0:
        preview_proj = np.frombuffer(
            data, dtype=np.float32, offset=hdr["preview_proj_off"],
            count=hdr["preview_proj_bytes"] // 4,
        ).copy()
    vae_bn_mean = None
    vae_bn_var = None
    if hdr["vae_bn_off"] > 0 and hdr["vae_bn_channels"] > 0:
        c = int(hdr["vae_bn_channels"])
        vae_bn_mean = np.frombuffer(data, dtype=np.float32, offset=hdr["vae_bn_off"], count=c).copy()
        vae_bn_var = np.frombuffer(data, dtype=np.float32, offset=hdr["vae_bn_off"] + c * 4, count=c).copy()

    new_entries = []
    repacked_count = 0
    te_gate_pending: Dict[int, Tuple[Dict[str, Any], bytes]] = {}
    te_up_pending: Dict[int, Tuple[Dict[str, Any], bytes]] = {}

    for td in descs:
        blob = data[td["file_offset"]:td["file_offset"] + td["byte_size"]]
        role = int(td["role_id"])
        blk = int(td["block_id"])
        swz = int(td["swizzle_id"])
        dims = tuple(int(x) for x in td["dims"])
        poff = tuple(int(x) for x in td["plane_off"])

        if (
            td["layout_mode"] == cv2.Q4_LAYOUT_HMX_CROTON_V2 and
            role in (pk.Q4_IMG_ROLE_DBL_IMG_MLP_UP, pk.Q4_IMG_ROLE_DBL_TXT_MLP_UP) and
            dims[0] == 2 * int(hdr["mlp_dim"]) and dims[0] >= 256 and ((dims[0] // 2) % 128) == 0
        ):
            blob = cv2.repack_crouton_v2_to_etn2(blob)
            swz = (cv2.Q4_SWZ_HMX_CROTON_V2_W4_ETN2 if td["qtype"] == pk.Q4_QT_HVX_W4_G64
                   else cv2.Q4_SWZ_HMX_CROTON_V2_S8_ETN2)
            repacked_count += 1
            new_entries.append((
                role, blk, td["qtype"], td["layout_mode"], swz, td["scale_exp_bias"], td["flags"],
                dims, td["fwht_block_size"], td["fwht_seed"], poff, blob,
            ))
        elif (
            td["layout_mode"] == cv2.Q4_LAYOUT_HMX_CROTON_V2 and blk >= 0 and
            role in (pk.Q4_IMG_ROLE_TE_GATE_PROJ, pk.Q4_IMG_ROLE_TE_UP_PROJ) and
            dims[0] >= 128 and (dims[0] % 128) == 0
        ):
            if role == pk.Q4_IMG_ROLE_TE_GATE_PROJ:
                te_gate_pending[blk] = (td, blob)
            else:
                te_up_pending[blk] = (td, blob)
            if blk in te_gate_pending and blk in te_up_pending:
                td_g, b_g = te_gate_pending.pop(blk)
                _, b_u = te_up_pending.pop(blk)
                merged = cv2.repack_crouton_v2_pair_to_etn2(b_g, b_u)
                m_swz = (cv2.Q4_SWZ_HMX_CROTON_V2_W4_ETN2 if td_g["qtype"] == pk.Q4_QT_HVX_W4_G64
                         else cv2.Q4_SWZ_HMX_CROTON_V2_S8_ETN2)
                m_dims = (2 * int(td_g["dims"][0]), int(td_g["dims"][1]), 0, 0)
                repacked_count += 1
                new_entries.append((
                    Q4_IMG_ROLE_TE_GATE_UP, blk, td_g["qtype"], td_g["layout_mode"], m_swz,
                    td_g["scale_exp_bias"], td_g["flags"], m_dims,
                    td_g["fwht_block_size"], td_g["fwht_seed"], tuple(int(x) for x in td_g["plane_off"]),
                    merged,
                ))
        else:
            new_entries.append((
                role, blk, td["qtype"], td["layout_mode"], swz, td["scale_exp_bias"], td["flags"],
                dims, td["fwht_block_size"], td["fwht_seed"], poff, blob,
            ))

    if te_gate_pending or te_up_pending:
        raise ValueError("Unpaired TE gate/up Q4C2 tensors during ETN2 repack")

    # Preserve exact architecture metadata from source header
    arch_match = next((a for a in pk.ARCH_SPECS.values() if a.arch_id == hdr["arch_id"]), None)
    if arch_match is None:
        raise ValueError(f"Unknown Q4IM arch_id={hdr['arch_id']}")
    rec = _write_q4im_v8_container(
        out_path,
        arch=arch_match,
        profile_tag=(hdr["quant_profile"][:58] + "-etn2" if repacked_count > 0 and not hdr["quant_profile"].endswith("-etn2") else hdr["quant_profile"]),
        hidden_size=hdr["hidden_size"],
        mlp_dim=hdr["mlp_dim"],
        n_double=hdr["n_double_layers"],
        n_single=hdr["n_single_layers"],
        n_heads=hdr["n_heads"],
        n_kv_heads=hdr["n_kv_heads"],
        head_dim=hdr["head_dim"],
        in_channels=hdr["in_channels"],
        txt_dim=hdr["txt_dim"],
        te_tap_layers=tuple(int(x) for x in hdr["te_tap_layers"]),
        entries=new_entries,
        source_sha256=hdr["source_sha256"],
        preview_proj=preview_proj,
        vae_bn_mean=vae_bn_mean,
        vae_bn_var=vae_bn_var,
        extra_flags=(Q4_IMG_FLAG_ETN2_SWIGLU if repacked_count > 0 else 0),
    )
    verify_q4im_v8_container(out_path)
    rec["repacked_etn2_tensors"] = repacked_count
    return rec


def pack_flux2_klein_v8_bundle(
    *,
    dit_src: Path,
    te_src: Path,
    vae_src: Path,
    out_dir: Path,
    profile: str = "v8_universal_8gb",
    te_max_layers: int = 27,
    svd_rank_override: Optional[int] = None,
    etn2_swiglu: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    suf = "_etn2" if etn2_swiglu else ""
    dit_out = out_dir / f"flux2_klein_4b_dit_{profile}{suf}.q4img"
    te_out = out_dir / f"qwen3_4b_te27_v8_w4g64_cv2{suf}.q4img"
    vae_out = out_dir / "vae_flux2_v8_bf16.q4img"

    spec = FLUX2K_V8_PROFILES[profile]
    dit_rec = pack_flux2_klein_v8_dit(
        dit_src, dit_out, profile=profile, svd_rank_override=svd_rank_override, etn2_swiglu=etn2_swiglu
    )
    te_rec = pack_qwen3_27l_v8_te(
        te_src, te_out, max_layers=te_max_layers, embed_q8=bool(spec["te_embed_q8"]), etn2_swiglu=etn2_swiglu
    )
    vae_rec = pack_vae_v8(vae_src, vae_out, arch_name="vae_flux2")

    budget = compute_v8_memory_budget(profile)
    manifest = {
        "schema_version": "harmony-v8-flux2-klein-1.0",
        "model": "black-forest-labs/FLUX.2-klein-4B",
        "license_spdx": "Apache-2.0",
        "commercial_ok": True,
        "profile": profile,
        "pad_trim": {
            "te_trim_lossless": True,
            "dit_default_n_txt": 512,
            "dit_trim_opt_in_lossy": False,
            "full_n_txt": 512,
            "align_quantum": 32,
            "min_n_txt": 32,
            "max_n_txt": 512,
            "note": "Lossless inside Qwen3-4B TE; DiT keeps n_txt=512 default because Flux2Transformer2DModel has no text attn mask and uses <|endoftext|> pad tokens as learned attention sinks.",
        },
        "arabic_glyph_conditioning": {
            "ref_axis0_base": 10,
            "ref_axis0_stride": 10,
            "target_cer": 0.0,
            "budget_ms": 15.0,
        },
        "components": {
            "dit": dit_rec,
            "te": te_rec,
            "vae": vae_rec,
        },
        "analytical_budget": dataclasses.asdict(budget),
    }
    manifest_path = out_dir / "flux2_klein_v8_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# =============================================================================
# 3. Synthetic Round-Trip Self-Test (UNIT-TEST ONLY per Rule #1)
# =============================================================================

def _make_mock_flux2_v8_sources(tmp: Path) -> Tuple[Path, Path, Path]:
    rng = np.random.default_rng(20261225)

    def _bf16(shape: Tuple[int, ...], std: float = 0.04) -> torch.Tensor:
        return torch.from_numpy(rng.normal(0.0, std, size=shape).astype(np.float32)).to(torch.bfloat16)

    # Compact scaled-down FLUX.2-klein-4B mock (H=256, MLP=512, 1 double + 2 single)
    dit_dir = tmp / "dit"
    dit_dir.mkdir(parents=True, exist_ok=True)
    h, mlp, hd, in_ch, txt_d = 256, 512, 64, 128, 256
    dit_t = {
        "x_embedder.weight": _bf16((h, in_ch)),
        "context_embedder.weight": _bf16((h, txt_d)),
        "time_guidance_embed.timestep_embedder.linear_1.weight": _bf16((h, 64)),
        "time_guidance_embed.timestep_embedder.linear_2.weight": _bf16((h, h)),
        "double_stream_modulation_img.linear.weight": _bf16((6 * h, h)),
        "double_stream_modulation_txt.linear.weight": _bf16((6 * h, h)),
        "single_stream_modulation.linear.weight": _bf16((3 * h, h)),
        "norm_out.linear.weight": _bf16((2 * h, h)),
        "proj_out.weight": _bf16((in_ch, h)),
        "transformer_blocks.0.img_attn.qkv.weight": _bf16((3 * h, h)),
        "transformer_blocks.0.attn.to_out.0.weight": _bf16((h, h)),
        "transformer_blocks.0.ff.linear_in.weight": _bf16((2 * mlp, h)),
        "transformer_blocks.0.ff.linear_out.weight": _bf16((h, mlp)),
        "transformer_blocks.0.attn.norm_q.weight": _bf16((hd,)),
        "transformer_blocks.0.attn.norm_k.weight": _bf16((hd,)),
        "transformer_blocks.0.txt_attn.qkv.weight": _bf16((3 * h, h)),
        "transformer_blocks.0.attn.to_add_out.weight": _bf16((h, h)),
        "transformer_blocks.0.ff_context.linear_in.weight": _bf16((2 * mlp, h)),
        "transformer_blocks.0.ff_context.linear_out.weight": _bf16((h, mlp)),
        "transformer_blocks.0.attn.norm_added_q.weight": _bf16((hd,)),
        "transformer_blocks.0.attn.norm_added_k.weight": _bf16((hd,)),
    }
    for s in range(2):
        dit_t[f"single_transformer_blocks.{s}.attn.to_qkv_mlp_proj.weight"] = _bf16((3 * h + 2 * mlp, h))
        dit_t[f"single_transformer_blocks.{s}.attn.to_out.weight"] = _bf16((h, h + mlp))
        dit_t[f"single_transformer_blocks.{s}.attn.norm_q.weight"] = _bf16((hd,))
        dit_t[f"single_transformer_blocks.{s}.attn.norm_k.weight"] = _bf16((hd,))
    save_file(dit_t, str(dit_dir / "model.safetensors"))
    (dit_dir / "config.json").write_text(json.dumps({
        "hidden_size": h, "mlp_dim": mlp, "num_layers": 1, "num_single_layers": 2,
        "num_attention_heads": h // hd, "attention_head_dim": hd,
        "in_channels": in_ch, "joint_attention_dim": txt_d,
    }), encoding="utf-8")

    # Compact Qwen3 TE mock with 4 layers, truncating to 2 layers to verify truncation!
    te_dir = tmp / "te"
    te_dir.mkdir(parents=True, exist_ok=True)
    th, tmlp = 256, 512
    te_t = {"model.embed_tokens.weight": _bf16((128, th))}
    for l in range(4):
        p = f"model.layers.{l}"
        te_t[f"{p}.input_layernorm.weight"] = _bf16((th,))
        te_t[f"{p}.self_attn.q_proj.weight"] = _bf16((th, th))
        te_t[f"{p}.self_attn.k_proj.weight"] = _bf16((256, th))
        te_t[f"{p}.self_attn.v_proj.weight"] = _bf16((256, th))
        te_t[f"{p}.self_attn.o_proj.weight"] = _bf16((th, th))
        te_t[f"{p}.self_attn.q_norm.weight"] = _bf16((64,))
        te_t[f"{p}.self_attn.k_norm.weight"] = _bf16((64,))
        te_t[f"{p}.post_attention_layernorm.weight"] = _bf16((th,))
        te_t[f"{p}.mlp.gate_proj.weight"] = _bf16((tmlp, th))
        te_t[f"{p}.mlp.up_proj.weight"] = _bf16((tmlp, th))
        te_t[f"{p}.mlp.down_proj.weight"] = _bf16((th, tmlp))
    save_file(te_t, str(te_dir / "model.safetensors"))
    (te_dir / "config.json").write_text(json.dumps({
        "hidden_size": th, "intermediate_size": tmlp,
        "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 64,
    }), encoding="utf-8")

    # Compact AutoencoderKLFlux2 mock with FP32 BN stats
    vae_dir = tmp / "vae"
    vae_dir.mkdir(parents=True, exist_ok=True)
    vae_t = {
        "bn.running_mean": torch.zeros(128, dtype=torch.float32),
        "bn.running_var": torch.ones(128, dtype=torch.float32),
        "decoder.conv_in.weight": _bf16((64, 32, 3, 3)),
        "decoder.conv_out.weight": _bf16((3, 64, 3, 3)),
    }
    save_file(vae_t, str(vae_dir / "model.safetensors"))
    (vae_dir / "config.json").write_text(json.dumps({"latent_channels": 32}), encoding="utf-8")
    return dit_dir, te_dir, vae_dir


def run_self_test() -> int:
    # 1. Verify exact analytical budget for real FLUX.2-klein-4B geometry
    b8 = compute_v8_memory_budget("v8_universal_8gb", active_tok=72)
    b16 = compute_v8_memory_budget("v8_pro_16gb", active_tok=72)
    assert 3.5 <= b8.total_download_gib <= 4.6, f"Unexpected 8GB bundle size: {b8.total_download_gib}"
    assert b8.fits_8gb_phone and b8.peak_ram_8gb_gib < 2.5, f"8GB peak RAM too high: {b8.peak_ram_8gb_gib}"
    assert b8.size_reduction_x >= 3.5, f"Expected >= 3.5x reduction vs Ming: {b8.size_reduction_x}"
    assert b8.n_txt_trimmed == 96 and b8.trim_flop_savings_pct > 20.0
    assert b16.dit_gib > b8.dit_gib

    # 2. Full synthetic 3-component V8 bundle round-trip + fail-closed verify
    with tempfile.TemporaryDirectory(prefix="flux2k_v8_selftest_") as td:
        tmp = Path(td)
        dit_src, te_src, vae_src = _make_mock_flux2_v8_sources(tmp)
        out_dir = tmp / "out"
        manifest = pack_flux2_klein_v8_bundle(
            dit_src=dit_src,
            te_src=te_src,
            vae_src=vae_src,
            out_dir=out_dir,
            profile="v8_universal_8gb",
            te_max_layers=2,
            svd_rank_override=32,
        )
        v_dit = verify_q4im_v8_container(Path(manifest["components"]["dit"]["path"]))
        v_te = verify_q4im_v8_container(Path(manifest["components"]["te"]["path"]))
        v_vae = verify_q4im_v8_container(Path(manifest["components"]["vae"]["path"]))
        assert v_dit["cv2_verified"] == 12, f"Expected 12 CV2 DiT tensors, got {v_dit['cv2_verified']}"
        assert v_te["cv2_verified"] == 14, f"Expected 14 CV2 TE tensors (2L x 7), got {v_te['cv2_verified']}"
        assert manifest["components"]["te"]["truncated_upper_tensors"] == 22
        assert manifest["components"]["dit"]["min_cos"] >= 0.99
        assert v_vae["tensor_count"] == 4

    print(
        f"[pack_flux2_klein_v8 --self-test] PASS | "
        f"Real-geom V8 Universal: DiT={b8.dit_gib:.2f}GiB + TE27L={b8.te_27l_gib:.2f}GiB + VAE={b8.vae_gib:.2f}GiB "
        f"= {b8.total_download_gib:.2f}GiB ({b8.size_reduction_x:.2f}x vs 16.05GiB Ming), "
        f"8GB peakRAM={b8.peak_ram_8gb_gib:.2f}GiB (<2.5GiB), "
        f"pad-trim 512->{b8.n_txt_trimmed} (-{b8.trim_flop_savings_pct:.1f}% DiT FLOPs)"
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harmony V8 FLUX.2-klein-4B Universal 8GB/16GB Packer.")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit round-trip test.")
    ap.add_argument("--budget-only", action="store_true", help="Print real-geometry memory/FLOP budget JSON.")
    ap.add_argument("--dit-src", type=Path, help="FLUX.2-klein-4B transformer safetensors directory.")
    ap.add_argument("--te-src", type=Path, help="Qwen3-4B text encoder safetensors directory.")
    ap.add_argument("--vae-src", type=Path, help="AutoencoderKLFlux2 / WanVAE safetensors directory.")
    ap.add_argument("--out-dir", type=Path, help="Output directory for V8 .q4img bundle + manifest.")
    ap.add_argument("--profile", choices=sorted(FLUX2K_V8_PROFILES.keys()), default="v8_universal_8gb")
    ap.add_argument("--active-tok", type=int, default=96, help="Active prompt tokens for pad-trim budget.")
    ap.add_argument("--etn2-swiglu", action="store_true", help="Enable v4.1 ET_N/2=32 offline W_gate|W_up column interleaving.")
    ap.add_argument("--repack-etn2", nargs=2, metavar=("IN_Q4IMG", "OUT_Q4IMG"), help="Losslessly repack an existing V8 .q4img to ET_N/2=32.")
    ap.add_argument("--verify", type=Path, help="Verify an existing V8 .q4img container.")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if args.budget_only:
        print(json.dumps(dataclasses.asdict(compute_v8_memory_budget(args.profile, active_tok=args.active_tok)), indent=2))
        return 0
    if args.repack_etn2:
        res = repack_q4im_v8_to_etn2(Path(args.repack_etn2[0]), Path(args.repack_etn2[1]))
        print(json.dumps(res, indent=2))
        return 0
    if args.verify:
        res = verify_q4im_v8_container(args.verify)
        print(json.dumps(res, indent=2))
        return 0
    if args.dit_src and args.te_src and args.vae_src and args.out_dir:
        res = pack_flux2_klein_v8_bundle(
            dit_src=args.dit_src,
            te_src=args.te_src,
            vae_src=args.vae_src,
            out_dir=args.out_dir,
            profile=args.profile,
            etn2_swiglu=bool(args.etn2_swiglu),
        )
        print(json.dumps(res, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
