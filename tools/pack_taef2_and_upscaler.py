#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""pack_taef2_and_upscaler.py — Clean-Room Q4IM (.q4img) Packer & Verifier for
Harmony v5.0 Image Studio:
  - madebyollin/taef2 (`Q4_IMG_ARCH_VAE_TAEF2 = 24`, MIT, 32-ch FLUX.2 tiny decoder)
  - Qualcomm AI Hub QuickSRNetLarge 4x (`Q4_IMG_ARCH_SR_QUICKSRNET_L = 30`, BSD-3-Clause, scratch DIV2K)

Emits exact Q4IM v1 binary containers matching `include/q4_img_format.h` &
`src_img/q4_img_loader.c` byte-for-byte:
  - 4096 B `q4_img_header_t` (magic "Q4IM", version 1, `Q4_IMG_FLAG_COMMERCIAL_OK |
    Q4_IMG_FLAG_HDR_AUTH_SHA256`, commercial SPDX `"MIT"` / `"BSD-3-Clause"`,
    `q4_scale_audit_t` finite-weight audit, FIPS 180-4 `source_sha256` &
    header-authenticated `payload_sha256`)
  - 128 B `q4_img_tensor_desc_t` table starting at offset 4096
  - 4096 B page-aligned row-major tensor payloads (BF16 4D convs + F32 1D biases/norms
    by default, or `--dtype f32` for full FP32)
"""

from __future__ import annotations

import argparse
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


# =============================================================================
# 1. Locked Q4IM ABI Constants (`include/q4_format.h` & `include/q4_img_format.h`)
# =============================================================================

Q4_MAGIC_IMG = 0x4D493451        # "Q4IM" little-endian
Q4_IMG_FMT_VERSION = 1
Q4_IMG_HEADER_BYTES = 4096
Q4_IMG_DESC_BYTES = 128
Q4_ALIGN_PAGE = 4096

Q4_QT_F32 = 0
Q4_QT_F16 = 1
Q4_QT_BF16 = 2

Q4_LAYOUT_ROW_MAJOR = 3
Q4_SWZ_NONE = 0

Q4_IMG_ARCH_VAE_TAEF2 = 24
Q4_IMG_ARCH_SR_QUICKSRNET_L = 30

Q4_IMG_COMP_VAE = 3
Q4_IMG_COMP_UPSCALER = 5

Q4_IMG_ROLE_VAE_GENERIC = 80
Q4_IMG_ROLE_SR_GENERIC = 85

Q4_IMG_FLAG_COMMERCIAL_OK = 1 << 0
Q4_IMG_FLAG_HDR_AUTH_SHA256 = 1 << 5

Q4_IMG_TFLAG_BF16_PINNED = 1 << 0
Q4_IMG_TFLAG_FP32_ACCUM_REQ = 1 << 1

ALLOWED_COMMERCIAL_SPDX = frozenset({"Apache-2.0", "MIT", "BSD-3-Clause"})

_HDR_PAYLOAD_SHA256_OFF = 336
_HDR_PAYLOAD_SHA256_LEN = 32

_IMG_TDESC_FMT = "<IhHBBbB4I4xQQII4I56s"
assert struct.calcsize(_IMG_TDESC_FMT) == Q4_IMG_DESC_BYTES
assert struct.calcsize("<IhHBBbB4I4x") == 32
assert struct.calcsize("<IhHBBbB4I4xQQII4I") == 72

_IMG_HDR_FMT = "<17I4IffIff4IQIIQQQIIQ6I2f32s64s32s32s3728s"
assert struct.calcsize(_IMG_HDR_FMT) == Q4_IMG_HEADER_BYTES
assert struct.calcsize("<17I4IffIff4I") == 120
assert struct.calcsize("<17I4IffIff4IQIIQQQIIQ") == 176
assert struct.calcsize("<17I4IffIff4IQIIQQQIIQ6I2f32s64s32s") == 336
assert struct.calcsize("<17I4IffIff4IQIIQQQIIQ6I2f32s64s32s32s") == 368


class PackError(RuntimeError):
    """Raised on invalid checkpoint schema, license violation, or verification failure."""


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even float32 -> uint16 BF16 (bit-exact w/ q4_img_f32_to_bf16)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    nan_q = (u32 >> np.uint32(16)) | np.uint32(0x0040)
    out = np.where(is_nan, nan_q, rounded).astype(np.uint16)
    return np.ascontiguousarray(out, dtype="<u2")


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(u16, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def sha256_file(path: Path) -> bytes:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.digest()


def sha256_range(path: Path, start: int, end: int, prefix: bytes = b"") -> bytes:
    h = hashlib.sha256()
    if prefix:
        h.update(prefix)
    rem = end - start
    with open(path, "rb") as f:
        f.seek(start)
        while rem > 0:
            chunk = f.read(min(rem, 1024 * 1024))
            if not chunk:
                raise PackError(f"Unexpected EOF hashing {path} ({rem} bytes remaining)")
            h.update(chunk)
            rem -= len(chunk)
    return h.digest()


def pack_tensor_desc(
    *,
    role_id: int,
    block_id: int,
    qtype: int,
    flags: int,
    dims: Sequence[int],
    file_offset: int,
    byte_size: int,
) -> bytes:
    d4 = [int(dims[i]) if i < len(dims) else 0 for i in range(4)]
    rec = struct.pack(
        _IMG_TDESC_FMT,
        int(role_id),
        int(block_id),
        int(qtype),
        Q4_LAYOUT_ROW_MAJOR,
        Q4_SWZ_NONE,
        0,  # scale_exp_bias
        int(flags),
        d4[0], d4[1], d4[2], d4[3],
        int(file_offset),
        int(byte_size),
        0,  # fwht_block_size
        0,  # fwht_seed
        0, 0, 0, 0,  # plane_off
        b"\x00" * 56,
    )
    assert len(rec) == Q4_IMG_DESC_BYTES
    return rec


def unpack_tensor_desc(buf: bytes) -> Dict[str, Any]:
    if len(buf) != Q4_IMG_DESC_BYTES:
        raise PackError(f"Tensor desc must be {Q4_IMG_DESC_BYTES} B, got {len(buf)}")
    v = struct.unpack(_IMG_TDESC_FMT, buf)
    return {
        "role_id": v[0],
        "block_id": v[1],
        "qtype": v[2],
        "layout_mode": v[3],
        "swizzle_id": v[4],
        "scale_exp_bias": v[5],
        "flags": v[6],
        "dims": (v[7], v[8], v[9], v[10]),
        "file_offset": v[11],
        "byte_size": v[12],
        "fwht_block_size": v[13],
        "fwht_seed": v[14],
        "plane_off": (v[15], v[16], v[17], v[18]),
    }


def pack_img_header(
    *,
    arch_id: int,
    component_kind: int,
    flags: int,
    hidden_size: int,
    mlp_dim: int,
    n_double_layers: int,
    n_single_layers: int,
    in_channels: int,
    norm_eps: float,
    default_steps: int,
    tensor_table_off: int,
    tensor_count: int,
    data_off: int,
    total_file_bytes: int,
    scale_audit_tuple: Tuple[int, int, int, int, int, int, float, float],
    license_spdx: str,
    quant_profile: str,
    source_sha256: bytes,
    payload_sha256: bytes,
) -> bytes:
    if license_spdx not in ALLOWED_COMMERCIAL_SPDX:
        raise PackError(
            f"Refusing to pack non-commercial license '{license_spdx}' "
            f"(allowed: {sorted(ALLOWED_COMMERCIAL_SPDX)})"
        )
    lic_b = license_spdx.encode("ascii")[:31].ljust(32, b"\x00")
    qpr_b = quant_profile.encode("ascii")[:63].ljust(64, b"\x00")
    src_b = (bytes(source_sha256) + b"\x00" * 32)[:32]
    pay_b = (bytes(payload_sha256) + b"\x00" * 32)[:32]
    hdr = struct.pack(
        _IMG_HDR_FMT,
        Q4_MAGIC_IMG,
        Q4_IMG_FMT_VERSION,
        Q4_IMG_HEADER_BYTES,
        int(arch_id),
        int(component_kind),
        int(flags),
        int(hidden_size),
        int(mlp_dim),
        int(n_double_layers),
        int(n_single_layers),
        0,  # n_refiner_layers
        0,  # n_heads
        0,  # n_kv_heads
        0,  # head_dim
        int(in_channels),
        0,  # txt_dim
        0,  # n_rope_axes
        0, 0, 0, 0,  # rope_axes_dims
        0.0,  # rope_theta
        float(norm_eps),
        int(default_steps),
        1.0,  # default_cfg
        0.0,  # flow_base_shift
        0, 0, 0, 0,  # te_tap_layers
        int(tensor_table_off),
        int(tensor_count),
        0,  # reserved0
        int(data_off),
        int(total_file_bytes),
        0,  # preview_proj_off
        0,  # preview_proj_bytes
        0,  # vae_bn_channels
        0,  # vae_bn_off
        *scale_audit_tuple,
        lic_b,
        qpr_b,
        src_b,
        pay_b,
        b"\x00" * (Q4_IMG_HEADER_BYTES - 368),
    )
    assert len(hdr) == Q4_IMG_HEADER_BYTES
    return hdr


def unpack_img_header(buf: bytes) -> Dict[str, Any]:
    if len(buf) != Q4_IMG_HEADER_BYTES:
        raise PackError(f"Header must be {Q4_IMG_HEADER_BYTES} B, got {len(buf)}")
    v = struct.unpack(_IMG_HDR_FMT, buf)
    return {
        "magic": v[0],
        "version": v[1],
        "header_bytes": v[2],
        "arch_id": v[3],
        "component_kind": v[4],
        "flags": v[5],
        "hidden_size": v[6],
        "mlp_dim": v[7],
        "n_double_layers": v[8],
        "n_single_layers": v[9],
        "n_refiner_layers": v[10],
        "n_heads": v[11],
        "n_kv_heads": v[12],
        "head_dim": v[13],
        "in_channels": v[14],
        "txt_dim": v[15],
        "n_rope_axes": v[16],
        "rope_axes_dims": (v[17], v[18], v[19], v[20]),
        "rope_theta": v[21],
        "norm_eps": v[22],
        "default_steps": v[23],
        "default_cfg": v[24],
        "flow_base_shift": v[25],
        "te_tap_layers": (v[26], v[27], v[28], v[29]),
        "tensor_table_off": v[30],
        "tensor_count": v[31],
        "reserved0": v[32],
        "data_off": v[33],
        "total_file_bytes": v[34],
        "preview_proj_off": v[35],
        "preview_proj_bytes": v[36],
        "vae_bn_channels": v[37],
        "vae_bn_off": v[38],
        "scale_audit": v[39:47],
        "license_spdx": v[47].split(b"\x00", 1)[0].decode("ascii", errors="replace"),
        "quant_profile": v[48].split(b"\x00", 1)[0].decode("ascii", errors="replace"),
        "source_sha256": v[49],
        "payload_sha256": v[50],
    }


# =============================================================================
# 2. Checkpoint Loaders (PyTorch .pth/.pth.tar and .safetensors)
# =============================================================================

def load_state_dict_numpy(src_path: Path) -> Dict[str, np.ndarray]:
    """Load PyTorch or safetensors checkpoint into {key: float32 ndarray}."""
    suffix = src_path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors import safe_open
        sd: Dict[str, np.ndarray] = {}
        with safe_open(str(src_path), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                sd[k] = sf.get_tensor(k).detach().cpu().float().numpy()
        return sd

    import torch
    obj = torch.load(str(src_path), map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            raw = obj["state_dict"]
        elif "params_ema" in obj and isinstance(obj["params_ema"], dict):
            raw = obj["params_ema"]
        elif "params" in obj and isinstance(obj["params"], dict):
            raw = obj["params"]
        else:
            raw = obj
    else:
        raise PackError(f"Unsupported checkpoint object type: {type(obj)}")

    out: Dict[str, np.ndarray] = {}
    for k, v in raw.items():
        if hasattr(v, "detach"):
            out[str(k)] = v.detach().cpu().float().numpy()
    if not out:
        raise PackError(f"No tensors found in checkpoint {src_path}")
    return out


# =============================================================================
# 3. Canonical Tensor Plans for TAEF2 & QuickSRNetLarge
# =============================================================================

def normalize_taef2_state_dict(sd: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Accept either `madebyollin/taesd` `taef2_decoder.pth` keys (`1.weight`,
    `3.pool.0.weight`, ...) or HF `madebyollin/taef2` `taef2.safetensors` keys
    (`decoder.layers.0.weight`, `decoder.layers.2.pool.0.weight`, ...)."""
    if "1.weight" in sd:
        return sd
    out: Dict[str, np.ndarray] = {}
    for k, v in sd.items():
        if k.startswith("decoder.layers."):
            parts = k.split(".")
            idx = int(parts[2]) + 1
            out[".".join([str(idx)] + parts[3:])] = v
        elif k.startswith("decoder."):
            out[k[len("decoder."):]] = v
    if "1.weight" not in out:
        raise PackError("Could not locate TAEF2 decoder keys ('1.weight' or 'decoder.layers.0.weight')")
    return out


def build_taef2_plan(
    sd_raw: Dict[str, np.ndarray],
) -> Tuple[Dict[str, Any], List[Tuple[str, int, int, np.ndarray, Tuple[int, int, int, int]]]]:
    """Build exact 79-tensor canonical plan for madebyollin/taef2 Decoder."""
    sd = normalize_taef2_state_dict(sd_raw)
    plan: List[Tuple[str, int, int, np.ndarray, Tuple[int, int, int, int]]] = []

    def req(key: str, block_id: int, expected_shape: Tuple[int, ...]) -> None:
        if key not in sd:
            raise PackError(f"TAEF2 missing required tensor '{key}'")
        arr = np.ascontiguousarray(sd[key], dtype=np.float32)
        if tuple(arr.shape) != expected_shape:
            raise PackError(f"TAEF2 tensor '{key}' shape {arr.shape} != expected {expected_shape}")
        if arr.ndim == 4:
            dims = (arr.shape[0], arr.shape[1], arr.shape[2], arr.shape[3])
        elif arr.ndim == 1:
            dims = (arr.shape[0], 0, 0, 0)
        else:
            raise PackError(f"TAEF2 tensor '{key}' unexpected ndim={arr.ndim}")
        plan.append((key, Q4_IMG_ROLE_VAE_GENERIC, block_id, arr, dims))

    # Infer base channel width C (64) and latent channels (32) from 1.weight
    if "1.weight" not in sd:
        raise PackError("TAEF2 missing '1.weight'")
    w1 = sd["1.weight"]
    if w1.ndim != 4 or w1.shape[2:] != (3, 3):
        raise PackError(f"TAEF2 '1.weight' unexpected shape {w1.shape}")
    c_base = int(w1.shape[0])
    c_lat = int(w1.shape[1])
    c_gn = c_base * 4

    # [0..1] conv_in: 32 -> C
    req("1.weight", -1, (c_base, c_lat, 3, 3))
    req("1.bias", -1, (c_base,))

    # [2..31] 3 midblocks with GroupNorm pool (layers 3, 4, 5) -> block_id 0, 1, 2
    for b in range(3):
        L = 3 + b
        req(f"{L}.conv.0.weight", b, (c_base, c_base, 3, 3))
        req(f"{L}.conv.0.bias", b, (c_base,))
        req(f"{L}.conv.2.weight", b, (c_base, c_base, 3, 3))
        req(f"{L}.conv.2.bias", b, (c_base,))
        req(f"{L}.conv.4.weight", b, (c_base, c_base, 3, 3))
        req(f"{L}.conv.4.bias", b, (c_base,))
        req(f"{L}.pool.0.weight", b, (c_gn, c_base, 1, 1))
        req(f"{L}.pool.1.weight", b, (c_gn,))
        req(f"{L}.pool.1.bias", b, (c_gn,))
        req(f"{L}.pool.3.weight", b, (c_base, c_gn, 1, 1))

    # [32] Upsample 0 conv (layer 7, no bias)
    req("7.weight", 10, (c_base, c_base, 3, 3))

    # [33..50] 3 blocks (layers 8, 9, 10) -> block_id 3, 4, 5
    for b in range(3):
        L = 8 + b
        req(f"{L}.conv.0.weight", 3 + b, (c_base, c_base, 3, 3))
        req(f"{L}.conv.0.bias", 3 + b, (c_base,))
        req(f"{L}.conv.2.weight", 3 + b, (c_base, c_base, 3, 3))
        req(f"{L}.conv.2.bias", 3 + b, (c_base,))
        req(f"{L}.conv.4.weight", 3 + b, (c_base, c_base, 3, 3))
        req(f"{L}.conv.4.bias", 3 + b, (c_base,))

    # [51] Upsample 1 conv (layer 12, no bias)
    req("12.weight", 11, (c_base, c_base, 3, 3))

    # [52..69] 3 blocks (layers 13, 14, 15) -> block_id 6, 7, 8
    for b in range(3):
        L = 13 + b
        req(f"{L}.conv.0.weight", 6 + b, (c_base, c_base, 3, 3))
        req(f"{L}.conv.0.bias", 6 + b, (c_base,))
        req(f"{L}.conv.2.weight", 6 + b, (c_base, c_base, 3, 3))
        req(f"{L}.conv.2.bias", 6 + b, (c_base,))
        req(f"{L}.conv.4.weight", 6 + b, (c_base, c_base, 3, 3))
        req(f"{L}.conv.4.bias", 6 + b, (c_base,))

    # [70] Upsample 2 conv (layer 17, no bias)
    req("17.weight", 12, (c_base, c_base, 3, 3))

    # [71..76] Final block (layer 18) -> block_id 9
    req("18.conv.0.weight", 9, (c_base, c_base, 3, 3))
    req("18.conv.0.bias", 9, (c_base,))
    req("18.conv.2.weight", 9, (c_base, c_base, 3, 3))
    req("18.conv.2.bias", 9, (c_base,))
    req("18.conv.4.weight", 9, (c_base, c_base, 3, 3))
    req("18.conv.4.bias", 9, (c_base,))

    # [77..78] conv_out: C -> 3 RGB
    req("19.weight", -1, (3, c_base, 3, 3))
    req("19.bias", -1, (3,))

    assert len(plan) == 79
    meta = {
        "arch_id": Q4_IMG_ARCH_VAE_TAEF2,
        "component_kind": Q4_IMG_COMP_VAE,
        "license_spdx": "MIT",
        "quant_profile_base": "taef2-flux2-dec",
        "hidden_size": c_base,
        "mlp_dim": c_gn,
        "n_double_layers": 3,   # midblock GN blocks
        "n_single_layers": 10,  # total residual blocks
        "in_channels": c_lat,
        "norm_eps": 1e-5,
        "default_steps": 8,     # 8x spatial upsampling from 32-ch latent
    }
    return meta, plan


def build_quicksrnet_plan(
    sd: Dict[str, np.ndarray],
) -> Tuple[Dict[str, Any], List[Tuple[str, int, int, np.ndarray, Tuple[int, int, int, int]]]]:
    """Build canonical plan for AIMET QuickSRNet (Small/Medium/Large, 2x/3x/4x)."""
    # Strip optional 'module.' prefix
    cleaned: Dict[str, np.ndarray] = {}
    for k, v in sd.items():
        nk = k[len("module."):] if k.startswith("module.") else k
        cleaned[nk] = v
    sd = cleaned

    if "cnn.0.weight" not in sd or "conv_last.weight" not in sd:
        raise PackError("QuickSRNet checkpoint missing 'cnn.0.weight' or 'conv_last.weight'")

    w0 = np.ascontiguousarray(sd["cnn.0.weight"], dtype=np.float32)
    w_last = np.ascontiguousarray(sd["conv_last.weight"], dtype=np.float32)
    if w0.ndim != 4 or w0.shape[1:] != (3, 3, 3):
        raise PackError(f"QuickSRNet cnn.0.weight unexpected shape {w0.shape}")
    num_ch = int(w0.shape[0])

    if w_last.ndim != 4 or w_last.shape[1:] != (num_ch, 3, 3) or (w_last.shape[0] % 3) != 0:
        raise PackError(f"QuickSRNet conv_last.weight unexpected shape {w_last.shape}")
    s2 = int(w_last.shape[0]) // 3
    scale = int(round(math.sqrt(s2)))
    if scale * scale != s2 or scale < 2 or scale > 8:
        raise PackError(f"QuickSRNet unsupported pixel_shuffle factor from out_ch={w_last.shape[0]}")

    # Discover sequential cnn.{2*i}.weight indices
    cnn_indices: List[int] = []
    for k in sd.keys():
        m = re.fullmatch(r"cnn\.(\d+)\.weight", k)
        if m:
            cnn_indices.append(int(m.group(1)))
    cnn_indices.sort()
    if not cnn_indices or cnn_indices[0] != 0:
        raise PackError(f"QuickSRNet invalid cnn indices: {cnn_indices}")
    n_inter = len(cnn_indices) - 1

    has_anchor = "anchor.net.weight" in sd
    plan: List[Tuple[str, int, int, np.ndarray, Tuple[int, int, int, int]]] = []

    def req(key: str, block_id: int, expected_shape: Tuple[int, ...]) -> None:
        if key not in sd:
            raise PackError(f"QuickSRNet missing tensor '{key}'")
        arr = np.ascontiguousarray(sd[key], dtype=np.float32)
        if tuple(arr.shape) != expected_shape:
            raise PackError(f"QuickSRNet '{key}' shape {arr.shape} != expected {expected_shape}")
        dims = (
            (arr.shape[0], arr.shape[1], arr.shape[2], arr.shape[3])
            if arr.ndim == 4
            else (arr.shape[0], 0, 0, 0)
        )
        plan.append((key, Q4_IMG_ROLE_SR_GENERIC, block_id, arr, dims))

    for blk_i, idx in enumerate(cnn_indices):
        cin = 3 if blk_i == 0 else num_ch
        req(f"cnn.{idx}.weight", blk_i, (num_ch, cin, 3, 3))
        req(f"cnn.{idx}.bias", blk_i, (num_ch,))

    out_ch = 3 * scale * scale
    req("conv_last.weight", -1, (out_ch, num_ch, 3, 3))
    req("conv_last.bias", -1, (out_ch,))

    if has_anchor:
        req("anchor.net.weight", -2, (out_ch, 3, 1, 1))
        req("anchor.net.bias", -2, (out_ch,))

    meta = {
        "arch_id": Q4_IMG_ARCH_SR_QUICKSRNET_L,
        "component_kind": Q4_IMG_COMP_UPSCALER,
        "license_spdx": "BSD-3-Clause",
        "quant_profile_base": f"quicksrnet-large-{scale}x",
        "hidden_size": num_ch,
        "mlp_dim": 0,
        "n_double_layers": 1 if has_anchor else 0,  # use_ito_connection
        "n_single_layers": n_inter,                # num_intermediate_layers
        "in_channels": 3,
        "norm_eps": 0.0,
        "default_steps": scale,
    }
    return meta, plan


# =============================================================================
# 4. Q4IM Writer & Fail-Closed Verifier
# =============================================================================

def pack_state_dict_to_q4img(
    *,
    arch: str,
    sd: Dict[str, np.ndarray],
    out_path: Path,
    dtype_mode: str = "bf16",
    source_sha256: bytes = b"\x00" * 32,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    arch_norm = arch.strip().lower()
    if arch_norm in ("taef2", "vae_taef2"):
        meta, plan = build_taef2_plan(sd)
    elif arch_norm in ("quicksrnet", "quicksrnet_large", "quicksrnet_l"):
        meta, plan = build_quicksrnet_plan(sd)
    else:
        raise PackError(f"Unknown arch '{arch}' (expected taef2 or quicksrnet_large)")

    if dtype_mode not in ("bf16", "f32"):
        raise PackError(f"Unsupported dtype_mode '{dtype_mode}' (expected bf16 or f32)")

    tensor_count = len(plan)
    tensor_table_off = Q4_IMG_HEADER_BYTES
    data_off = align_up(tensor_table_off + tensor_count * Q4_IMG_DESC_BYTES, Q4_ALIGN_PAGE)

    nan_count = 0
    inf_count = 0
    zero_count = 0
    min_abs_nz = float("inf")
    max_abs_val = 0.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")

    desc_blobs: List[bytes] = []
    manifest_tensors: List[Dict[str, Any]] = []

    try:
        with open(tmp_path, "wb") as f:
            f.write(b"\x00" * data_off)
            for idx, (name, role_id, block_id, arr, dims) in enumerate(plan):
                if not np.all(np.isfinite(arr)):
                    nan_count += int(np.isnan(arr).sum())
                    inf_count += int(np.isinf(arr).sum())
                    raise PackError(f"Tensor '{name}' contains NaN/Inf values")

                abs_a = np.abs(arr)
                nz = abs_a[abs_a > 0.0]
                zero_count += int(arr.size - nz.size)
                if nz.size > 0:
                    mn = float(nz.min())
                    mx = float(nz.max())
                    if mn < min_abs_nz:
                        min_abs_nz = mn
                    if mx > max_abs_val:
                        max_abs_val = mx

                # 4D conv weights: BF16 when dtype_mode == "bf16"; 1D biases/norms/PReLU: FP32
                use_bf16 = (dtype_mode == "bf16" and arr.ndim == 4)
                if use_bf16:
                    payload = f32_to_bf16_u16(arr).tobytes()
                    qtype = Q4_QT_BF16
                    tflags = Q4_IMG_TFLAG_BF16_PINNED | Q4_IMG_TFLAG_FP32_ACCUM_REQ
                else:
                    payload = np.ascontiguousarray(arr, dtype="<f4").tobytes()
                    qtype = Q4_QT_F32
                    tflags = Q4_IMG_TFLAG_FP32_ACCUM_REQ

                cur_pos = f.tell()
                pad = (-cur_pos) & (Q4_ALIGN_PAGE - 1)
                if pad:
                    f.write(b"\x00" * pad)
                file_off = f.tell()
                assert (file_off & (Q4_ALIGN_PAGE - 1)) == 0
                f.write(payload)
                byte_sz = len(payload)

                desc_blobs.append(
                    pack_tensor_desc(
                        role_id=role_id,
                        block_id=block_id,
                        qtype=qtype,
                        flags=tflags,
                        dims=dims,
                        file_offset=file_off,
                        byte_size=byte_sz,
                    )
                )
                manifest_tensors.append({
                    "index": idx,
                    "name": name,
                    "role_id": role_id,
                    "block_id": block_id,
                    "qtype": qtype,
                    "dims": list(dims),
                    "file_offset": file_off,
                    "byte_size": byte_sz,
                })

            end_pos = f.tell()
            end_pad = (-end_pos) & (Q4_ALIGN_PAGE - 1)
            if end_pad:
                f.write(b"\x00" * end_pad)
            total_file_bytes = f.tell()

            f.seek(tensor_table_off)
            for db in desc_blobs:
                f.write(db)
            f.flush()

        audit_tuple = (
            nan_count,
            inf_count,
            0,  # overflow_count
            0,  # subnormal_count
            zero_count,
            0x3,  # flags: audit populated + verified
            0.0 if not math.isfinite(min_abs_nz) else float(min_abs_nz),
            float(max_abs_val),
        )
        hdr_flags = Q4_IMG_FLAG_COMMERCIAL_OK | Q4_IMG_FLAG_HDR_AUTH_SHA256
        quant_profile = f"{meta['quant_profile_base']}-{dtype_mode}-v1"

        hdr_zeroed = pack_img_header(
            arch_id=meta["arch_id"],
            component_kind=meta["component_kind"],
            flags=hdr_flags,
            hidden_size=meta["hidden_size"],
            mlp_dim=meta["mlp_dim"],
            n_double_layers=meta["n_double_layers"],
            n_single_layers=meta["n_single_layers"],
            in_channels=meta["in_channels"],
            norm_eps=meta["norm_eps"],
            default_steps=meta["default_steps"],
            tensor_table_off=tensor_table_off,
            tensor_count=tensor_count,
            data_off=data_off,
            total_file_bytes=total_file_bytes,
            scale_audit_tuple=audit_tuple,
            license_spdx=meta["license_spdx"],
            quant_profile=quant_profile,
            source_sha256=source_sha256,
            payload_sha256=b"\x00" * 32,
        )
        payload_sha = sha256_range(tmp_path, tensor_table_off, total_file_bytes, prefix=hdr_zeroed)
        hdr_final = (
            hdr_zeroed[:_HDR_PAYLOAD_SHA256_OFF]
            + payload_sha
            + hdr_zeroed[_HDR_PAYLOAD_SHA256_OFF + _HDR_PAYLOAD_SHA256_LEN:]
        )

        with open(tmp_path, "r+b") as f:
            f.seek(0)
            f.write(hdr_final)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    file_sha = sha256_file(out_path).hex()
    return {
        "path": str(out_path),
        "arch": arch_norm,
        "arch_id": meta["arch_id"],
        "component_kind": meta["component_kind"],
        "license_spdx": meta["license_spdx"],
        "quant_profile": quant_profile,
        "tensor_count": tensor_count,
        "total_file_bytes": total_file_bytes,
        "payload_sha256": payload_sha.hex(),
        "file_sha256": file_sha,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "tensors": manifest_tensors,
    }


def verify_q4img(path: Path) -> Dict[str, Any]:
    """Fail-closed Q4IM verifier matching `src_img/q4_img_loader.c`."""
    st = path.stat()
    if st.st_size < Q4_IMG_HEADER_BYTES:
        raise PackError(f"File too small ({st.st_size} B < 4096 B)")

    with open(path, "rb") as f:
        hdr_raw = f.read(Q4_IMG_HEADER_BYTES)
        hdr = unpack_img_header(hdr_raw)

        if hdr["magic"] != Q4_MAGIC_IMG:
            raise PackError(f"Bad magic: 0x{hdr['magic']:08x}")
        if hdr["version"] != Q4_IMG_FMT_VERSION or hdr["header_bytes"] != Q4_IMG_HEADER_BYTES:
            raise PackError(f"Bad version/header_bytes: {hdr['version']}/{hdr['header_bytes']}")
        if (hdr["flags"] & Q4_IMG_FLAG_COMMERCIAL_OK) == 0:
            raise PackError("Missing Q4_IMG_FLAG_COMMERCIAL_OK")
        if (hdr["flags"] & Q4_IMG_FLAG_HDR_AUTH_SHA256) == 0:
            raise PackError("Missing Q4_IMG_FLAG_HDR_AUTH_SHA256")
        if hdr["license_spdx"] not in ALLOWED_COMMERCIAL_SPDX:
            raise PackError(f"License '{hdr['license_spdx']}' not in {sorted(ALLOWED_COMMERCIAL_SPDX)}")
        if hdr["total_file_bytes"] != st.st_size:
            raise PackError(f"total_file_bytes {hdr['total_file_bytes']} != file size {st.st_size}")
        if (hdr["tensor_table_off"] & 4095) != 0 or (hdr["data_off"] & 4095) != 0:
            raise PackError("tensor_table_off or data_off not 4096B aligned")

        tbl_bytes = hdr["tensor_count"] * Q4_IMG_DESC_BYTES
        if hdr["tensor_table_off"] + tbl_bytes > hdr["data_off"]:
            raise PackError("Tensor table overlaps data_off")

        f.seek(hdr["tensor_table_off"])
        descs = [unpack_tensor_desc(f.read(Q4_IMG_DESC_BYTES)) for _ in range(hdr["tensor_count"])]
        for i, td in enumerate(descs):
            if (td["file_offset"] & 4095) != 0:
                raise PackError(f"Tensor {i} offset {td['file_offset']} not 4096B aligned")
            if td["file_offset"] < hdr["data_off"] or td["file_offset"] + td["byte_size"] > hdr["total_file_bytes"]:
                raise PackError(f"Tensor {i} range out of bounds")
            elems = 1
            for d in td["dims"]:
                if d > 0:
                    elems *= d
            bpe = 2 if td["qtype"] in (Q4_QT_BF16, Q4_QT_F16) else 4
            if td["byte_size"] != elems * bpe:
                raise PackError(f"Tensor {i} byte_size {td['byte_size']} != {elems * bpe}")

    hdr_zeroed = (
        hdr_raw[:_HDR_PAYLOAD_SHA256_OFF]
        + (b"\x00" * _HDR_PAYLOAD_SHA256_LEN)
        + hdr_raw[_HDR_PAYLOAD_SHA256_OFF + _HDR_PAYLOAD_SHA256_LEN:]
    )
    calc_sha = sha256_range(path, hdr["tensor_table_off"], hdr["total_file_bytes"], prefix=hdr_zeroed)
    if calc_sha != hdr["payload_sha256"]:
        raise PackError(
            f"payload_sha256 mismatch: header={hdr['payload_sha256'].hex()} calc={calc_sha.hex()}"
        )

    return {
        "verified": True,
        "path": str(path),
        "arch_id": hdr["arch_id"],
        "component_kind": hdr["component_kind"],
        "license_spdx": hdr["license_spdx"],
        "quant_profile": hdr["quant_profile"],
        "tensor_count": hdr["tensor_count"],
        "total_file_bytes": hdr["total_file_bytes"],
        "payload_sha256": hdr["payload_sha256"].hex(),
        "file_sha256": sha256_file(path).hex(),
    }


# =============================================================================
# 5. Offline Self-Test (`--selftest`, zero external checkpoints or torch needed)
# =============================================================================

def _make_synthetic_taef2(rng: np.random.Generator, c_base: int = 8) -> Dict[str, np.ndarray]:
    c_gn = c_base * 4
    sd: Dict[str, np.ndarray] = {}
    sd["1.weight"] = rng.standard_normal((c_base, 32, 3, 3)).astype(np.float32) * 0.05
    sd["1.bias"] = np.zeros((c_base,), dtype=np.float32)
    for b in range(3):
        L = 3 + b
        for sub in (0, 2, 4):
            sd[f"{L}.conv.{sub}.weight"] = rng.standard_normal((c_base, c_base, 3, 3)).astype(np.float32) * 0.05
            sd[f"{L}.conv.{sub}.bias"] = np.zeros((c_base,), dtype=np.float32)
        sd[f"{L}.pool.0.weight"] = rng.standard_normal((c_gn, c_base, 1, 1)).astype(np.float32) * 0.05
        sd[f"{L}.pool.1.weight"] = np.ones((c_gn,), dtype=np.float32)
        sd[f"{L}.pool.1.bias"] = np.zeros((c_gn,), dtype=np.float32)
        sd[f"{L}.pool.3.weight"] = rng.standard_normal((c_base, c_gn, 1, 1)).astype(np.float32) * 0.05
    for up_l in (7, 12, 17):
        sd[f"{up_l}.weight"] = rng.standard_normal((c_base, c_base, 3, 3)).astype(np.float32) * 0.05
    for L in (8, 9, 10, 13, 14, 15, 18):
        for sub in (0, 2, 4):
            sd[f"{L}.conv.{sub}.weight"] = rng.standard_normal((c_base, c_base, 3, 3)).astype(np.float32) * 0.05
            sd[f"{L}.conv.{sub}.bias"] = np.zeros((c_base,), dtype=np.float32)
    sd["19.weight"] = rng.standard_normal((3, c_base, 3, 3)).astype(np.float32) * 0.05
    sd["19.bias"] = np.full((3,), 0.5, dtype=np.float32)
    return sd


def _make_synthetic_quicksrnet(
    rng: np.random.Generator, num_ch: int = 8, n_inter: int = 3, scale: int = 4
) -> Dict[str, np.ndarray]:
    sd: Dict[str, np.ndarray] = {}
    sd["cnn.0.weight"] = rng.standard_normal((num_ch, 3, 3, 3)).astype(np.float32) * 0.05
    sd["cnn.0.bias"] = np.zeros((num_ch,), dtype=np.float32)
    for i in range(1, n_inter + 1):
        sd[f"cnn.{2*i}.weight"] = rng.standard_normal((num_ch, num_ch, 3, 3)).astype(np.float32) * 0.05
        sd[f"cnn.{2*i}.bias"] = np.zeros((num_ch,), dtype=np.float32)
    out_ch = 3 * scale * scale
    sd["conv_last.weight"] = rng.standard_normal((out_ch, num_ch, 3, 3)).astype(np.float32) * 0.02
    sd["conv_last.bias"] = np.zeros((out_ch,), dtype=np.float32)
    sd["anchor.net.weight"] = rng.standard_normal((out_ch, 3, 1, 1)).astype(np.float32) * 0.1
    sd["anchor.net.bias"] = np.zeros((out_ch,), dtype=np.float32)
    return sd


def run_selftest() -> None:
    rng = np.random.default_rng(20260501)
    # 1. Verify BF16 RNE round-trip properties
    vals = np.array([0.0, -0.0, 1.0, -1.0, 3.1415927, 1e-4, -65504.0], dtype=np.float32)
    rt = bf16_u16_to_f32(f32_to_bf16_u16(vals))
    assert np.all(np.isfinite(rt))
    assert float(np.max(np.abs(rt - vals) / np.maximum(np.abs(vals), 1e-6))) < 0.005

    with tempfile.TemporaryDirectory(prefix="q4img_taef2_sr_selftest_") as td:
        tdir = Path(td)
        cases = [
            ("taef2", _make_synthetic_taef2(rng), Q4_IMG_ARCH_VAE_TAEF2, "MIT", 79),
            ("quicksrnet_large", _make_synthetic_quicksrnet(rng), Q4_IMG_ARCH_SR_QUICKSRNET_L, "BSD-3-Clause", 12),
        ]
        for arch_name, sd, want_arch, want_lic, want_n in cases:
            out_p = tdir / f"{arch_name}.q4img"
            res = pack_state_dict_to_q4img(
                arch=arch_name,
                sd=sd,
                out_path=out_p,
                dtype_mode="bf16",
                source_sha256=hashlib.sha256(arch_name.encode()).digest(),
            )
            assert res["arch_id"] == want_arch
            assert res["license_spdx"] == want_lic
            assert res["tensor_count"] == want_n
            ver = verify_q4img(out_p)
            assert ver["verified"] is True
            assert ver["payload_sha256"] == res["payload_sha256"]

            # Tamper check: flip 1 header byte (non-SHA) -> MUST fail HDR_AUTH_SHA256!
            corrupt_p = tdir / f"{arch_name}_corrupt.q4img"
            raw = bytearray(out_p.read_bytes())
            raw[24] ^= 0x01  # flip hidden_size LSB
            corrupt_p.write_bytes(bytes(raw))
            failed = False
            try:
                verify_q4img(corrupt_p)
            except PackError:
                failed = True
            assert failed, f"Tamper check failed to catch header mutation on {arch_name}"

        # Also test HF safetensors key mapping for TAEF2
        syn_taef2 = _make_synthetic_taef2(rng, c_base=4)
        hf_sd: Dict[str, np.ndarray] = {}
        for k, v in syn_taef2.items():
            parts = k.split(".")
            hf_sd[".".join(["decoder", "layers", str(int(parts[0]) - 1)] + parts[1:])] = v
        out_hf = tdir / "taef2_hf.q4img"
        res_hf = pack_state_dict_to_q4img(arch="taef2", sd=hf_sd, out_path=out_hf, dtype_mode="bf16")
        assert res_hf["tensor_count"] == 79
        assert verify_q4img(out_hf)["verified"] is True

        # Reject NaN weights fail-closed
        bad_sd = _make_synthetic_quicksrnet(rng)
        bad_sd["cnn.0.weight"][0, 0, 0, 0] = np.nan
        nan_rejected = False
        try:
            pack_state_dict_to_q4img(arch="quicksrnet_large", sd=bad_sd, out_path=tdir / "bad.q4img")
        except PackError:
            nan_rejected = True
        assert nan_rejected, "NaN weight was not rejected"

    print("[PASS] pack_taef2_and_upscaler.py --selftest (TAEF2 + QuickSRNetLarge + HDR_AUTH_SHA256 tamper + NaN guard)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pack/verify TAEF2 & QuickSRNetLarge Q4IM containers")
    ap.add_argument("--selftest", action="store_true", help="Run offline packer/verifier self-test")
    ap.add_argument("--verify", type=Path, help="Verify an existing .q4img container")
    ap.add_argument(
        "--arch",
        choices=["taef2", "quicksrnet_large"],
        help="Target architecture to pack",
    )
    ap.add_argument("--src", type=Path, help="Input checkpoint (.pth, .pth.tar, or .safetensors)")
    ap.add_argument("--out", type=Path, help="Output .q4img file path")
    ap.add_argument("--dtype", choices=["bf16", "f32"], default="bf16", help="4D conv weight storage dtype")
    ap.add_argument("--manifest", type=Path, help="Optional JSON manifest output path")
    args = ap.parse_args(argv)

    if args.selftest:
        run_selftest()
        return 0

    if args.verify is not None:
        info = verify_q4img(args.verify)
        print(json.dumps(info, indent=2))
        return 0

    if not args.arch or not args.src or not args.out:
        ap.error("--arch, --src, and --out are required unless --selftest or --verify is specified")

    src_sha = sha256_file(args.src)
    sd = load_state_dict_numpy(args.src)
    summary = pack_state_dict_to_q4img(
        arch=args.arch,
        sd=sd,
        out_path=args.out,
        dtype_mode=args.dtype,
        source_sha256=src_sha,
    )
    ver = verify_q4img(args.out)
    assert ver["verified"] is True
    summary["verified"] = True
    summary["source_sha256"] = src_sha.hex()

    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print compact summary without huge per-tensor list
    compact = {k: v for k, v in summary.items() if k != "tensors"}
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
