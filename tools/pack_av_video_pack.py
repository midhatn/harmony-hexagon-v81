#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
tools/pack_av_video_pack.py
===========================

100% Clean-Room Apache-2.0 / MIT Packer for Harmony v5.0's Pure-C11
Audio-Visual Video Understanding Pack (~14.60 MiB Q4AU v1 Q8_0_g32):

  1. ced_tiny_q8.q4aud             (Apache-2.0, ~5.8 MiB) — mispeech/ced-tiny
       AudioSet-527 ViT (16 kHz, 64-Mel, 16x16 non-overlapping patch GEMM,
       12L d=192 3H), pack-time folded init_bn, curated human-useful event
       allowlist & alert metadata, full 527 class labels in vocab blob.
  2. campp_voxceleb_q8.q4aud       (Apache-2.0, ~7.8 MiB) — 3D-Speaker CAM++
       en_voxceleb speaker embedder (16 kHz, 80-Mel Kaldi fbank, FCM +
       TDNN + 3 Dense-TDNN CAM++ blocks + stats pool + BN-folded dense).
  3. facedet_metrika_small_q8.q4aud (Apache-2.0, ~0.1 MiB) — metrika-labs/FaceDetector-small
       Open-Images 160K face detector (320x180 default input, shared head
       convs sh.0..2, use_kps=0, ZERO WIDER FACE data, BN already folded).
  4. lrasd_q8.q4aud                (MIT,        ~0.9 MiB) — Junhua-Liao/LR-ASD
       Audio-Visual active speaker scorer (112x112 luma lip crop + 13-MFCC
       @ 25 fps, strictly traced-edge BN folding with eps=1e-3).

Zero GPL code. Zero ONNX Runtime / `onnx` Python package required (uses a
clean minimal protobuf wire reader for ONNX GraphProto/TensorProto).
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hw_quant.audio.q4aud_io import (  # noqa: E402
    FLAG_BILINGUAL_AR_EN,
    FLAG_COMMERCIAL_OK,
    FLAG_HAS_SHA256,
    MODEL_KIND_AV_CAMPP,
    MODEL_KIND_AV_CED_TINY,
    MODEL_KIND_AV_FACEDET,
    MODEL_KIND_AV_LRASD,
    QT_F16,
    QT_F32,
    QT_Q8_0_G32,
    decode_tensor,
    load_q4aud_tensor,
    read_and_verify_q4aud,
    write_q4aud,
)

# Curated human-useful AudioSet event names (resolved dynamically against config.json id2label).
# Explicitly excludes meta-artifacts such as "Radio", "Speech synthesizer", "Narration",
# and "Inside, small room" (verified via Rule-1 real-clip audit).
CURATED_ALLOWLIST_LABELS: Tuple[str, ...] = (
    "Shout",
    "Yell",
    "Screaming",
    "Whispering",
    "Laughter",
    "Baby laughter",
    "Giggle",
    "Snicker",
    "Belly laugh",
    "Chuckle",
    "Crying",
    "Baby cry",
    "Whimper",
    "Sigh",
    "Singing",
    "Gasp",
    "Cough",
    "Sneeze",
    "Clapping",
    "Cheering",
    "Applause",
    "Crowd",
    "Dog",
    "Bark",
    "Cat",
    "Meow",
    "Bird",
    "Bird vocalization",
    "Music",
    "Musical instrument",
    "Background music",
    "Jingle (music)",
    "Wind",
    "Thunderstorm",
    "Thunder",
    "Rain",
    "Traffic noise",
    "Vehicle horn",
    "Emergency vehicle",
    "Police car (siren)",
    "Ambulance (siren)",
    "Fire engine",
    "Doorbell",
    "Knock",
    "Alarm",
    "Telephone bell ringing",
    "Siren",
    "Civil defense siren",
    "Smoke detector",
    "Fire alarm",
    "Camera",
    "Single-lens reflex camera",
    "Explosion",
    "Gunshot",
)

CURATED_ALERT_LABELS: Tuple[str, ...] = (
    "Screaming",
    "Emergency vehicle",
    "Police car (siren)",
    "Ambulance (siren)",
    "Fire engine",
    "Alarm",
    "Siren",
    "Civil defense siren",
    "Smoke detector",
    "Fire alarm",
    "Explosion",
    "Gunshot",
)


# =============================================================================
# 1. Minimal Pure-Python ONNX Protobuf Wire Reader (Zero `onnx` package dep)
# =============================================================================

def _pb_read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
    raise ValueError("Truncated protobuf varint")


def _pb_parse_fields(buf: bytes) -> List[Tuple[int, int, Any]]:
    pos = 0
    n = len(buf)
    fields: List[Tuple[int, int, Any]] = []
    while pos < n:
        tag, pos = _pb_read_varint(buf, pos)
        fn = tag >> 3
        wt = tag & 7
        if wt == 0:
            v, pos = _pb_read_varint(buf, pos)
        elif wt == 1:
            v = buf[pos : pos + 8]
            pos += 8
        elif wt == 2:
            ln, pos = _pb_read_varint(buf, pos)
            v = buf[pos : pos + ln]
            pos += ln
        elif wt == 5:
            v = buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")
        fields.append((fn, wt, v))
    return fields


def _pb_i64(u: int) -> int:
    return u if u < (1 << 63) else u - (1 << 64)


def _pb_parse_tensor_proto(buf: bytes) -> Tuple[str, np.ndarray]:
    dims: List[int] = []
    dt = 0
    name = ""
    raw_data: Optional[bytes] = None
    float_data: List[float] = []
    int32_data: List[int] = []
    int64_data: List[int] = []
    for fn, wt, v in _pb_parse_fields(buf):
        if fn == 1:
            if wt == 0:
                dims.append(int(v))
            else:
                p = 0
                while p < len(v):
                    x, p = _pb_read_varint(v, p)
                    dims.append(int(x))
        elif fn == 2:
            dt = int(v)
        elif fn == 4:
            if wt == 5:
                float_data.append(struct.unpack("<f", v)[0])
            else:
                float_data.extend(struct.unpack(f"<{len(v) // 4}f", v))
        elif fn == 5:
            if wt == 0:
                int32_data.append(v if v < (1 << 31) else v - (1 << 32))
            else:
                p = 0
                while p < len(v):
                    x, p = _pb_read_varint(v, p)
                    int32_data.append(x if x < (1 << 31) else x - (1 << 32))
        elif fn == 7:
            if wt == 0:
                int64_data.append(_pb_i64(v))
            else:
                p = 0
                while p < len(v):
                    x, p = _pb_read_varint(v, p)
                    int64_data.append(_pb_i64(x))
        elif fn == 8:
            name = v.decode("utf-8", "replace")
        elif fn == 9:
            raw_data = v
    shape = tuple(dims)
    dt_map = {
        1: np.dtype("<f4"),
        2: np.dtype("u1"),
        3: np.dtype("i1"),
        6: np.dtype("<i4"),
        7: np.dtype("<i8"),
        10: np.dtype("<f2"),
        11: np.dtype("<f8"),
    }
    np_dt = dt_map.get(dt, np.dtype("<f4"))
    if raw_data is not None:
        arr = np.frombuffer(raw_data, dtype=np_dt).copy().reshape(shape)
    elif float_data:
        arr = np.array(float_data, dtype=np.float32).reshape(shape)
    elif int64_data:
        arr = np.array(int64_data, dtype=np.int64).reshape(shape)
    elif int32_data:
        arr = np.array(int32_data, dtype=np.int32).reshape(shape)
    else:
        arr = np.zeros(shape, dtype=np_dt)
    return name, arr


def _pb_parse_attr(buf: bytes) -> Tuple[str, Any]:
    aname = ""
    atype = 0
    fval: Optional[float] = None
    ival: Optional[int] = None
    sval: Optional[str] = None
    tval: Optional[np.ndarray] = None
    floats: List[float] = []
    ints: List[int] = []
    for fn, wt, v in _pb_parse_fields(buf):
        if fn == 1:
            aname = v.decode("utf-8", "replace")
        elif fn == 2:
            fval = struct.unpack("<f", v)[0]
        elif fn == 3:
            ival = _pb_i64(v)
        elif fn == 4:
            sval = v.decode("utf-8", "replace")
        elif fn == 5:
            _, tval = _pb_parse_tensor_proto(v)
        elif fn == 7:
            if wt == 5:
                floats.append(struct.unpack("<f", v)[0])
            else:
                floats.extend(struct.unpack(f"<{len(v) // 4}f", v))
        elif fn == 8:
            if wt == 0:
                ints.append(_pb_i64(v))
            else:
                p = 0
                while p < len(v):
                    x, p = _pb_read_varint(v, p)
                    ints.append(_pb_i64(x))
        elif fn == 20:
            atype = int(v)
    if atype == 1:
        return aname, fval
    if atype == 2:
        return aname, ival
    if atype == 3:
        return aname, sval
    if atype == 4:
        return aname, tval
    if atype == 6:
        return aname, floats
    if atype == 7:
        return aname, ints
    return aname, None


def load_onnx_graph(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Parse ONNX ModelProto nodes + initializers using Python stdlib + NumPy only."""
    raw = Path(path).read_bytes()
    gbufs = [v for fn, wt, v in _pb_parse_fields(raw) if fn == 7]
    if not gbufs:
        raise ValueError(f"ONNX file missing GraphProto: {path}")
    gbuf = gbufs[0]
    nodes: List[Dict[str, Any]] = []
    inits: Dict[str, np.ndarray] = {}
    for fn, wt, v in _pb_parse_fields(gbuf):
        if fn == 1:
            ni: List[str] = []
            no: List[str] = []
            op = ""
            name = ""
            attrs: Dict[str, Any] = {}
            for f2, w2, v2 in _pb_parse_fields(v):
                if f2 == 1:
                    ni.append(v2.decode("utf-8", "replace"))
                elif f2 == 2:
                    no.append(v2.decode("utf-8", "replace"))
                elif f2 == 3:
                    name = v2.decode("utf-8", "replace")
                elif f2 == 4:
                    op = v2.decode("utf-8", "replace")
                elif f2 == 5:
                    ak, av = _pb_parse_attr(v2)
                    attrs[ak] = av
            nodes.append({"op": op, "name": name, "in": ni, "out": no, "attrs": attrs})
        elif fn == 5:
            tname, arr = _pb_parse_tensor_proto(v)
            inits[tname] = arr
    return nodes, inits


# =============================================================================
# 2. Pure-NumPy DSP Filterbank Builders (Exact Parity with Torchaudio / Kaldi / PSF)
# =============================================================================

def build_htk_mel_fb(
    sr: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
    kaldi_scale: bool = False,
) -> np.ndarray:
    """Build exact HTK/Kaldi triangular Mel filterbank [n_mels, n_fft//2 + 1] FP32."""
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, float(sr) / 2.0, n_freqs, dtype=np.float64)
    if kaldi_scale:
        # Kaldi: 1127 * ln(1 + f / 700), evaluated in mel domain (matches torchaudio.compliance.kaldi.fbank)
        m_min = 1127.0 * math.log(1.0 + f_min / 700.0)
        m_max = 1127.0 * math.log(1.0 + f_max / 700.0)
        m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
        f_mels = 1127.0 * np.log(1.0 + freqs / 700.0)
        fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
        for m in range(n_mels):
            lo, mid, hi = m_pts[m], m_pts[m + 1], m_pts[m + 2]
            up = (f_mels - lo) / max(mid - lo, 1e-30)
            dn = (hi - f_mels) / max(hi - mid, 1e-30)
            fb[m] = np.maximum(0.0, np.minimum(up, dn))
        return fb.astype(np.float32)

    # Torchaudio HTK MelSpectrogram default: 2595 * log10(1 + f / 700), linear in Hz
    m_min = 2595.0 * math.log10(1.0 + f_min / 700.0)
    m_max = 2595.0 * math.log10(1.0 + f_max / 700.0)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    hz_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(n_mels):
        lo, mid, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - lo) / max(mid - lo, 1e-30)
        dn = (hi - freqs) / max(hi - mid, 1e-30)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    return fb.astype(np.float32)


def build_periodic_hann(win_length: int) -> np.ndarray:
    n = np.arange(win_length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * math.pi * n / float(win_length))).astype(np.float32)


def build_povey_window(win_length: int) -> np.ndarray:
    n = np.arange(win_length, dtype=np.float64)
    return np.power(0.5 - 0.5 * np.cos(2.0 * math.pi * n / float(win_length - 1)), 0.85).astype(np.float32)


def build_psf_mfcc_tables(
    sr: int = 16000,
    n_fft: int = 512,
    n_filt: int = 26,
    num_cep: int = 13,
    cep_lifter: int = 22,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact python_speech_features 26-Mel FB, 13x26 ortho DCT-II, and 13 lifter."""
    low_mel = 2595.0 * math.log10(1.0 + 0.0 / 700.0)
    high_mel = 2595.0 * math.log10(1.0 + (sr / 2.0) / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, n_filt + 2, dtype=np.float64)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / float(sr)).astype(np.int64)
    fb = np.zeros((n_filt, n_fft // 2 + 1), dtype=np.float64)
    for j in range(n_filt):
        b0, b1, b2 = int(bins[j]), int(bins[j + 1]), int(bins[j + 2])
        for i in range(b0, b1):
            fb[j, i] = (i - b0) / max(b1 - b0, 1)
        for i in range(b1, b2):
            fb[j, i] = (b2 - i) / max(b2 - b1, 1)
    k_idx = np.arange(num_cep, dtype=np.float64)[:, None]
    n_idx = np.arange(n_filt, dtype=np.float64)[None, :]
    dct_m = np.cos(math.pi * k_idx * (2.0 * n_idx + 1.0) / (2.0 * float(n_filt)))
    dct_m[0] *= math.sqrt(1.0 / float(n_filt))
    dct_m[1:] *= math.sqrt(2.0 / float(n_filt))
    lifter = 1.0 + (float(cep_lifter) / 2.0) * np.sin(
        math.pi * np.arange(num_cep, dtype=np.float64) / float(cep_lifter)
    )
    return fb.astype(np.float32), dct_m.astype(np.float32), lifter.astype(np.float32)


def fold_bn_affine(
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray]:
    scale = gamma.astype(np.float64) / np.sqrt(var.astype(np.float64) + float(eps))
    bias = beta.astype(np.float64) - mean.astype(np.float64) * scale
    return scale.astype(np.float32), bias.astype(np.float32)


def fold_conv_bn_np(
    w: np.ndarray,
    b_opt: Optional[np.ndarray],
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray]:
    scale = gamma.astype(np.float64) / np.sqrt(var.astype(np.float64) + float(eps))
    b = b_opt.astype(np.float64) if b_opt is not None else np.zeros_like(mean, dtype=np.float64)
    w_shape = [-1] + [1] * (w.ndim - 1)
    wf = (w.astype(np.float64) * scale.reshape(w_shape)).astype(np.float32)
    bf = ((b - mean.astype(np.float64)) * scale + beta.astype(np.float64)).astype(np.float32)
    return wf, bf


# =============================================================================
# 3. Model 1: CED-Tiny Packer (Apache-2.0, mispeech/ced-tiny)
# =============================================================================

def pack_ced_tiny(ced_dir: Path, out_path: Path) -> Dict[str, Any]:
    from safetensors import safe_open

    cfg = json.loads((ced_dir / "config.json").read_text(encoding="utf-8"))
    id2label_raw = cfg.get("id2label", {})
    n_classes = int(cfg.get("outputdim", len(id2label_raw)))
    labels = [str(id2label_raw.get(str(i), f"class_{i}")) for i in range(n_classes)]
    vocab_bytes = ("\n".join(labels) + "\n").encode("utf-8")

    # Resolve allowlist & alert IDs dynamically from config.json labels
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}
    allowlist_ids = sorted({label_to_id[nm] for nm in CURATED_ALLOWLIST_LABELS if nm in label_to_id})
    alert_ids = sorted({label_to_id[nm] for nm in CURATED_ALERT_LABELS if nm in label_to_id})
    speech_id = int(label_to_id.get("Speech", 0))

    sr = 16000
    n_fft = int(cfg.get("n_fft", 512))
    win_size = int(cfg.get("win_size", 512))
    hop_size = int(cfg.get("hop_size", 160))
    n_mels = int(cfg.get("n_mels", 64))
    f_min = float(cfg.get("f_min", 0.0))
    f_max = float(cfg.get("f_max", 8000.0))
    embed_dim = int(cfg.get("embed_dim", 192))
    depth = int(cfg.get("depth", 12))
    num_heads = int(cfg.get("num_heads", 3))
    patch_size = int(cfg.get("patch_size", 16))
    patch_stride = int(cfg.get("patch_stride", 16))

    sd: Dict[str, np.ndarray] = {}
    with safe_open(str(ced_dir / "model.safetensors"), framework="numpy") as f:
        for k in f.keys():
            sd[k] = np.ascontiguousarray(f.get_tensor(k))

    fb = build_htk_mel_fb(sr, n_fft, n_mels, f_min, f_max, kaldi_scale=False)
    win = build_periodic_hann(win_size)
    bn_s, bn_b = fold_bn_affine(
        sd["encoder.init_bn.weight"],
        sd["encoder.init_bn.bias"],
        sd["encoder.init_bn.running_mean"],
        sd["encoder.init_bn.running_var"],
        eps=1e-5,
    )

    patch_w = sd["encoder.patch_embed.proj.weight"].reshape(embed_dim, patch_size * patch_size)
    patch_b = sd["encoder.patch_embed.proj.bias"].astype(np.float32)
    fpe = np.ascontiguousarray(sd["encoder.freq_pos_embed"][0, :, :, 0].T.astype(np.float32))  # [F_p, D]
    tpe = np.ascontiguousarray(sd["encoder.time_pos_embed"][0, :, 0, :].T.astype(np.float32))  # [T_p_max, D]
    mlp_dim = int(sd["encoder.blocks.0.mlp.fc1.weight"].shape[0])

    tensors: List[Tuple[str, np.ndarray, int]] = [
        ("mel.fb", fb, QT_F32),
        ("mel.window", win, QT_F32),
        ("init_bn.scale", bn_s, QT_F32),
        ("init_bn.bias", bn_b, QT_F32),
        ("patch.weight", patch_w, QT_Q8_0_G32),
        ("patch.bias", patch_b, QT_F32),
        ("freq_pos_embed", fpe, QT_F32),
        ("time_pos_embed", tpe, QT_F32),
    ]
    for i in range(depth):
        p = f"encoder.blocks.{i}"
        tensors.extend([
            (f"blk.{i}.n1.w", sd[f"{p}.norm1.weight"].astype(np.float32), QT_F32),
            (f"blk.{i}.n1.b", sd[f"{p}.norm1.bias"].astype(np.float32), QT_F32),
            (f"blk.{i}.qkv.w", sd[f"{p}.attn.qkv.weight"].astype(np.float32), QT_Q8_0_G32),
            (f"blk.{i}.qkv.b", sd[f"{p}.attn.qkv.bias"].astype(np.float32), QT_F32),
            (f"blk.{i}.proj.w", sd[f"{p}.attn.proj.weight"].astype(np.float32), QT_Q8_0_G32),
            (f"blk.{i}.proj.b", sd[f"{p}.attn.proj.bias"].astype(np.float32), QT_F32),
            (f"blk.{i}.n2.w", sd[f"{p}.norm2.weight"].astype(np.float32), QT_F32),
            (f"blk.{i}.n2.b", sd[f"{p}.norm2.bias"].astype(np.float32), QT_F32),
            (f"blk.{i}.fc1.w", sd[f"{p}.mlp.fc1.weight"].astype(np.float32), QT_Q8_0_G32),
            (f"blk.{i}.fc1.b", sd[f"{p}.mlp.fc1.bias"].astype(np.float32), QT_F32),
            (f"blk.{i}.fc2.w", sd[f"{p}.mlp.fc2.weight"].astype(np.float32), QT_Q8_0_G32),
            (f"blk.{i}.fc2.b", sd[f"{p}.mlp.fc2.bias"].astype(np.float32), QT_F32),
        ])
    tensors.extend([
        ("norm.w", sd["encoder.norm.weight"].astype(np.float32), QT_F32),
        ("norm.b", sd["encoder.norm.bias"].astype(np.float32), QT_F32),
        ("out.n.w", sd["outputlayer.0.weight"].astype(np.float32), QT_F32),
        ("out.n.b", sd["outputlayer.0.bias"].astype(np.float32), QT_F32),
        ("out.w", sd["outputlayer.1.weight"].astype(np.float32), QT_Q8_0_G32),
        ("out.b", sd["outputlayer.1.bias"].astype(np.float32), QT_F32),
    ])

    meta = {
        "schema": "harmony_av_ced_tiny_v1",
        "license": "Apache-2.0",
        "source": "mispeech/ced-tiny",
        "sample_rate": sr,
        "n_mels": n_mels,
        "n_fft": n_fft,
        "win_size": win_size,
        "hop_size": hop_size,
        "f_min": f_min,
        "f_max": f_max,
        "embed_dim": embed_dim,
        "depth": depth,
        "num_heads": num_heads,
        "mlp_dim": mlp_dim,
        "patch_size": patch_size,
        "patch_stride": patch_stride,
        "freq_patches": int(fpe.shape[0]),
        "max_time_patches": int(tpe.shape[0]),
        "n_classes": n_classes,
        "speech_class_id": speech_id,
        "speech_vad_threshold": 0.25,
        "event_threshold": 0.30,
        "alert_threshold": 0.15,
        "ln_eps": 1e-6,
        "out_ln_eps": 1e-5,
        "log_clamp_min": 1e-10,
        "allowlist_ids": allowlist_ids,
        "alert_ids": alert_ids,
    }
    return write_q4aud(
        out_path,
        model_kind=MODEL_KIND_AV_CED_TINY,
        sample_rate=sr,
        n_mel_bins=n_mels,
        n_fft=n_fft,
        hop_length=hop_size,
        tensors=tensors,
        meta_dict=meta,
        vocab_bytes=vocab_bytes,
        flags=FLAG_HAS_SHA256 | FLAG_COMMERCIAL_OK | FLAG_BILINGUAL_AR_EN,
    )


# =============================================================================
# 4. Model 2: 3D-Speaker CAM++ Packer (Apache-2.0, en_voxceleb)
# =============================================================================

def pack_campp(campp_onnx: Path, out_path: Path) -> Dict[str, Any]:
    nodes, inits = load_onnx_graph(campp_onnx)
    by_name = {n["name"]: n for n in nodes}

    def get_conv(node_name: str) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        n = by_name[node_name]
        w = inits[n["in"][1]].astype(np.float32)
        b = inits[n["in"][2]].astype(np.float32) if len(n["in"]) > 2 else None
        return w, b, n["attrs"]

    def get_bn_affine(node_name: str) -> Tuple[np.ndarray, np.ndarray]:
        n = by_name[node_name]
        eps = float(n["attrs"].get("epsilon", 1e-5))
        # Gamma/beta can be initializers or Constant node outputs
        def _resolve(tname: str, default_val: float, n_ch: int) -> np.ndarray:
            if tname in inits:
                return inits[tname].astype(np.float32)
            for cn in nodes:
                if cn["op"] == "Constant" and cn["out"] and cn["out"][0] == tname:
                    val = cn["attrs"].get("value")
                    if isinstance(val, np.ndarray):
                        return val.astype(np.float32)
            return np.full((n_ch,), default_val, dtype=np.float32)

        rm = inits[n["in"][3]].astype(np.float32)
        rv = inits[n["in"][4]].astype(np.float32)
        gamma = _resolve(n["in"][1], 1.0, len(rm))
        beta = _resolve(n["in"][2], 0.0, len(rm))
        return fold_bn_affine(gamma, beta, rm, rv, eps)

    # Detect block depths & dilations dynamically from the ONNX graph
    block_depths: List[int] = []
    block_dilations: List[int] = []
    for blk in (1, 2, 3):
        ids = sorted({
            int(m.group(1))
            for n in nodes
            for m in [re.search(rf"/block{blk}/tdnnd(\d+)/", n["name"])]
            if m
        })
        if not ids:
            raise ValueError(f"CAM++ ONNX missing block{blk} layers")
        block_depths.append(len(ids))
        loc_n = by_name[f"/xvector/block{blk}/tdnnd1/cam_layer/linear_local/Conv"]
        block_dilations.append(int(loc_n["attrs"].get("dilations", [1])[0]))

    seg_pool_n = by_name["/xvector/block1/tdnnd1/cam_layer/AveragePool"]
    seg_pool_size = int(seg_pool_n["attrs"].get("kernel_shape", [100])[0])

    sr = 16000
    n_mels = 80
    n_fft = 512
    win_len = 400
    hop_len = 160
    fb = build_htk_mel_fb(sr, n_fft, n_mels, 20.0, 8000.0, kaldi_scale=True)
    win = build_povey_window(win_len)

    tensors: List[Tuple[str, np.ndarray, int]] = [
        ("fbank.fb", fb, QT_F32),
        ("fbank.window", win, QT_F32),
    ]

    def add_conv2d(tprefix: str, node_name: str) -> None:
        w, b, _ = get_conv(node_name)
        co, ci, kh, kw = w.shape
        w2 = np.ascontiguousarray(w.reshape(co, ci * kh * kw))
        qt = QT_Q8_0_G32 if (ci * kh * kw) >= 32 else QT_F32
        tensors.append((f"{tprefix}.w", w2, qt))
        if b is not None:
            tensors.append((f"{tprefix}.b", b, QT_F32))

    # FCM 2D ResNet head
    add_conv2d("head.c1", "/head/conv1/Conv")
    for lyr in (1, 2):
        for sub in (0, 1):
            add_conv2d(f"head.l{lyr}.{sub}.c1", f"/head/layer{lyr}/layer{lyr}.{sub}/conv1/Conv")
            add_conv2d(f"head.l{lyr}.{sub}.c2", f"/head/layer{lyr}/layer{lyr}.{sub}/conv2/Conv")
            sc_name = f"/head/layer{lyr}/layer{lyr}.{sub}/shortcut/shortcut.0/Conv"
            if sc_name in by_name:
                add_conv2d(f"head.l{lyr}.{sub}.sc", sc_name)
    add_conv2d("head.c2", "/head/conv2/Conv")

    # TDNN front-end
    tdnn_w, tdnn_b, tdnn_attrs = get_conv("/xvector/tdnn/linear/Conv")
    tdnn_stride = int(tdnn_attrs.get("strides", [2])[0])
    tdnn_k = int(tdnn_w.shape[2])
    tensors.append(("tdnn.w", np.ascontiguousarray(tdnn_w.reshape(tdnn_w.shape[0], -1)), QT_Q8_0_G32))
    if tdnn_b is not None:
        tensors.append(("tdnn.b", tdnn_b, QT_F32))

    # 3 Dense-TDNN CAM++ blocks + transitions
    for b_idx, depth in enumerate(block_depths, start=1):
        for j in range(1, depth + 1):
            bn_s, bn_b = get_bn_affine(f"/xvector/block{b_idx}/tdnnd{j}/nonlinear1/batchnorm/BatchNormalization")
            tensors.append((f"b{b_idx}.d{j}.bn.s", bn_s, QT_F32))
            tensors.append((f"b{b_idx}.d{j}.bn.b", bn_b, QT_F32))

            w_l1, b_l1, _ = get_conv(f"/xvector/block{b_idx}/tdnnd{j}/linear1/Conv")
            tensors.append((f"b{b_idx}.d{j}.l1.w", np.ascontiguousarray(w_l1[:, :, 0]), QT_Q8_0_G32))
            if b_l1 is not None:
                tensors.append((f"b{b_idx}.d{j}.l1.b", b_l1, QT_F32))

            w_loc, _, _ = get_conv(f"/xvector/block{b_idx}/tdnnd{j}/cam_layer/linear_local/Conv")
            tensors.append((f"b{b_idx}.d{j}.loc.w", np.ascontiguousarray(w_loc.reshape(w_loc.shape[0], -1)), QT_Q8_0_G32))

            w_c1, b_c1, _ = get_conv(f"/xvector/block{b_idx}/tdnnd{j}/cam_layer/linear1/Conv")
            tensors.append((f"b{b_idx}.d{j}.c1.w", np.ascontiguousarray(w_c1[:, :, 0]), QT_Q8_0_G32))
            if b_c1 is not None:
                tensors.append((f"b{b_idx}.d{j}.c1.b", b_c1, QT_F32))

            w_c2, b_c2, _ = get_conv(f"/xvector/block{b_idx}/tdnnd{j}/cam_layer/linear2/Conv")
            tensors.append((f"b{b_idx}.d{j}.c2.w", np.ascontiguousarray(w_c2[:, :, 0]), QT_Q8_0_G32))
            if b_c2 is not None:
                tensors.append((f"b{b_idx}.d{j}.c2.b", b_c2, QT_F32))

        tr_bn_s, tr_bn_b = get_bn_affine(f"/xvector/transit{b_idx}/nonlinear/batchnorm/BatchNormalization")
        tensors.append((f"tr{b_idx}.bn.s", tr_bn_s, QT_F32))
        tensors.append((f"tr{b_idx}.bn.b", tr_bn_b, QT_F32))
        w_tr, b_tr, _ = get_conv(f"/xvector/transit{b_idx}/linear/Conv")
        tensors.append((f"tr{b_idx}.w", np.ascontiguousarray(w_tr[:, :, 0]), QT_Q8_0_G32))
        if b_tr is not None:
            tensors.append((f"tr{b_idx}.b", b_tr, QT_F32))

    # Dense + final BatchNormalization folded at pack time!
    w_dense, b_dense, _ = get_conv("/xvector/dense/linear/Conv")
    w_dense_2d = np.ascontiguousarray(w_dense[:, :, 0])
    embed_dim = int(w_dense_2d.shape[0])
    final_bn_name = "/xvector/dense/nonlinear/batchnorm/BatchNormalization"
    if final_bn_name in by_name:
        bn_s, bn_b = get_bn_affine(final_bn_name)
        w_dense_f = (w_dense_2d.astype(np.float64) * bn_s.astype(np.float64)[:, None]).astype(np.float32)
        b_dense_0 = b_dense.astype(np.float64) if b_dense is not None else np.zeros((embed_dim,), dtype=np.float64)
        b_dense_f = (b_dense_0 * bn_s.astype(np.float64) + bn_b.astype(np.float64)).astype(np.float32)
    else:
        w_dense_f = w_dense_2d
        b_dense_f = b_dense if b_dense is not None else np.zeros((embed_dim,), dtype=np.float32)
    tensors.append(("dense.w", w_dense_f, QT_Q8_0_G32))
    tensors.append(("dense.b", b_dense_f, QT_F32))

    meta = {
        "schema": "harmony_av_campp_v1",
        "license": "Apache-2.0",
        "source": "3D-Speaker/speech_campplus_sv_en_voxceleb_16k",
        "sample_rate": sr,
        "n_mels": n_mels,
        "n_fft": n_fft,
        "win_length": win_len,
        "hop_length": hop_len,
        "preemphasis": 0.97,
        "low_freq": 20.0,
        "high_freq": 8000.0,
        "embed_dim": embed_dim,
        "fcm_channels": 32,
        "tdnn_kernel": tdnn_k,
        "tdnn_stride": tdnn_stride,
        "block1_depth": block_depths[0],
        "block2_depth": block_depths[1],
        "block3_depth": block_depths[2],
        "block1_dilation": block_dilations[0],
        "block2_dilation": block_dilations[1],
        "block3_dilation": block_dilations[2],
        "seg_pool_size": seg_pool_size,
        "growth_rate": 32,
    }
    return write_q4aud(
        out_path,
        model_kind=MODEL_KIND_AV_CAMPP,
        sample_rate=sr,
        n_mel_bins=n_mels,
        n_fft=n_fft,
        hop_length=hop_len,
        tensors=tensors,
        meta_dict=meta,
        flags=FLAG_HAS_SHA256 | FLAG_COMMERCIAL_OK | FLAG_BILINGUAL_AR_EN,
    )


# =============================================================================
# 5. Model 3: metrika-labs/FaceDetector-small Packer (Apache-2.0, Open Images)
# =============================================================================

def pack_facedet_metrika(facedet_onnx: Path, out_path: Path) -> Dict[str, Any]:
    nodes, inits = load_onnx_graph(facedet_onnx)
    conv_nodes = [n for n in nodes if n["op"] == "Conv"]
    if len(conv_nodes) != 53:
        raise ValueError(f"Expected 53 Conv nodes in metrika-labs/FaceDetector-small ONNX, got {len(conv_nodes)}")

    # Exact canonical topology for metrika-labs/FaceDetector-small (shared head sh.0..2, use_kps=0):
    #   [0]      m0.c0 (3x3 s2)
    #   [1..2]   m0.c2 (pw, dw)
    #   [3..6]   m1 (c1 pw/dw, c2 pw/dw)
    #   [7..10]  m2 (c1 pw/dw, c2 pw/dw)
    #   [11..14] m3 (c1 pw/dw, c2 pw/dw) -> C3 (stride 8)
    #   [15..18] m4 (c1 pw/dw, c2 pw/dw) -> C4 (stride 16)
    #   [19..22] m5 (c1 pw/dw, c2 pw/dw) -> C5 (stride 32)
    #   [23..24] n2 (lateral2 pw/dw on C5)
    #   [25..26] n1 (lateral1 pw/dw on C4 + up(n2))
    #   [27..28] n0 (lateral0 pw/dw on C3 + up(n1))
    #   [29..34] sh.{0,1,2}.{pw,dw} (shared head convs)
    #   [35..40] cls.{0,1,2}.{pw,dw}
    #   [41..46] bbox.{0,1,2}.{pw,dw}
    #   [47..52] obj.{0,1,2}.{pw,dw}
    canonical_names: List[str] = [
        "m0.c0", "m0.c2.pw", "m0.c2.dw",
        "m1.c1.pw", "m1.c1.dw", "m1.c2.pw", "m1.c2.dw",
        "m2.c1.pw", "m2.c1.dw", "m2.c2.pw", "m2.c2.dw",
        "m3.c1.pw", "m3.c1.dw", "m3.c2.pw", "m3.c2.dw",
        "m4.c1.pw", "m4.c1.dw", "m4.c2.pw", "m4.c2.dw",
        "m5.c1.pw", "m5.c1.dw", "m5.c2.pw", "m5.c2.dw",
        "n2.pw", "n2.dw", "n1.pw", "n1.dw", "n0.pw", "n0.dw",
        "sh.0.pw", "sh.0.dw", "sh.1.pw", "sh.1.dw", "sh.2.pw", "sh.2.dw",
        "cls.0.pw", "cls.0.dw", "cls.1.pw", "cls.1.dw", "cls.2.pw", "cls.2.dw",
        "bbox.0.pw", "bbox.0.dw", "bbox.1.pw", "bbox.1.dw", "bbox.2.pw", "bbox.2.dw",
        "obj.0.pw", "obj.0.dw", "obj.1.pw", "obj.1.dw", "obj.2.pw", "obj.2.dw",
    ]
    assert len(canonical_names) == 53

    tensors: List[Tuple[str, np.ndarray, int]] = []
    for cname, cn in zip(canonical_names, conv_nodes):
        w = inits[cn["in"][1]].astype(np.float32)
        b = inits[cn["in"][2]].astype(np.float32)
        co, ci, kh, kw = w.shape
        if kh == 1 and kw == 1:
            w_store = np.ascontiguousarray(w.reshape(co, ci))
            qt = QT_Q8_0_G32 if ci >= 32 else QT_F16
        else:
            w_store = np.ascontiguousarray(w.reshape(co, ci * kh * kw))
            qt = QT_F16
        tensors.append((f"{cname}.w", w_store, qt))
        tensors.append((f"{cname}.b", b, QT_F32))

    meta = {
        "schema": "harmony_av_facedet_v1",
        "architecture": "facedet_metrika_shared_head",
        "license": "Apache-2.0",
        "source": "metrika-labs/FaceDetector-small",
        "dataset": "Google Open Images (160K, zero WIDER FACE)",
        "use_kps": 0,
        "default_width": 320,
        "default_height": 180,
        "pad_multiple": 32,
        "score_threshold": 0.65,
        "nms_threshold": 0.45,
        "n_strides": 3,
        "stride0": 8,
        "stride1": 16,
        "stride2": 32,
        "input_bgr": 1,
    }
    return write_q4aud(
        out_path,
        model_kind=MODEL_KIND_AV_FACEDET,
        sample_rate=0,
        n_mel_bins=0,
        n_fft=0,
        hop_length=0,
        tensors=tensors,
        meta_dict=meta,
        flags=FLAG_HAS_SHA256 | FLAG_COMMERCIAL_OK | FLAG_BILINGUAL_AR_EN,
    )


# =============================================================================
# 6. Model 4: LR-ASD Packer (MIT, Junhua-Liao/LR-ASD pretrain_AVA.model)
# =============================================================================

def pack_lrasd(lrasd_ckpt: Path, out_path: Path) -> Dict[str, Any]:
    import torch

    ckpt = torch.load(str(lrasd_ckpt), map_location="cpu", weights_only=False)
    raw_sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in raw_sd.items() if hasattr(v, "detach")}

    fb, dct_m, lifter = build_psf_mfcc_tables(sr=16000, n_fft=512, n_filt=26, num_cep=13, cep_lifter=22)
    tensors: List[Tuple[str, np.ndarray, int]] = [
        ("mfcc.fb", fb, QT_F32),
        ("mfcc.dct", dct_m, QT_F32),
        ("mfcc.lifter", lifter, QT_F32),
    ]

    def add_folded(dst_prefix: str, w_key: str, bn_prefix: str, reshape_2d: bool = True) -> None:
        wf, bf = fold_conv_bn_np(
            sd[w_key],
            None,
            sd[f"{bn_prefix}.weight"],
            sd[f"{bn_prefix}.bias"],
            sd[f"{bn_prefix}.running_mean"],
            sd[f"{bn_prefix}.running_var"],
            eps=1e-3,
        )
        w2 = np.ascontiguousarray(wf.reshape(wf.shape[0], -1)) if reshape_2d else wf
        qt = QT_Q8_0_G32 if w2.shape[-1] >= 32 else QT_F16
        tensors.append((f"{dst_prefix}.w", w2, qt))
        tensors.append((f"{dst_prefix}.b", bf, QT_F32))

    # Audio encoder: 3 Audio_Blocks (m_1 5x1, m_2 3x1, t_1 1x5, t_2 1x3)
    for blk in (1, 2, 3):
        p = f"model.audioEncoder.block{blk}"
        for short_nm, src_nm, bn_nm in [
            ("m1", "m_1", "m_norm_1"),
            ("m2", "m_2", "m_norm_2"),
            ("t1", "t_1", "t_norm_1"),
            ("t2", "t_2", "t_norm_2"),
        ]:
            add_folded(f"ae.b{blk}.{short_nm}", f"{p}.{src_nm}.weight", f"{p}.{bn_nm}")

    # Visual encoder: 3 Visual_Blocks (s_1 1x5x5 [s=1,2,2 on b1], s_2 1x3x3, t_1 5x1x1, t_2 3x1x1)
    for blk in (1, 2, 3):
        p = f"model.visualEncoder.block{blk}"
        for short_nm, src_nm, bn_nm in [
            ("s1", "s_1", "s_norm_1"),
            ("s2", "s_2", "s_norm_2"),
            ("t1", "t_1", "t_norm_1"),
            ("t2", "t_2", "t_norm_2"),
        ]:
            add_folded(f"ve.b{blk}.{short_nm}", f"{p}.{src_nm}.weight", f"{p}.{bn_nm}")

    # Audio-Visual Fusion(256)
    add_folded("fus", "model.fusion.attention.weight", "model.fusion.bn")

    # BiGRU Detector (gru_forward + gru_backward + attention Fusion(128))
    for tag, src in [("fw", "gru_forward"), ("bw", "gru_backward")]:
        p = f"model.detector.{src}"
        tensors.extend([
            (f"det.{tag}.wih", np.ascontiguousarray(sd[f"{p}.weight_ih_l0"]), QT_Q8_0_G32),
            (f"det.{tag}.whh", np.ascontiguousarray(sd[f"{p}.weight_hh_l0"]), QT_Q8_0_G32),
            (f"det.{tag}.bih", np.ascontiguousarray(sd[f"{p}.bias_ih_l0"]), QT_F32),
            (f"det.{tag}.bhh", np.ascontiguousarray(sd[f"{p}.bias_hh_l0"]), QT_F32),
        ])
    add_folded("det.att", "model.detector.attention.attention.weight", "model.detector.attention.bn")

    # Classifier head (lossAV.FC: [2, 128])
    tensors.append(("fc.w", np.ascontiguousarray(sd["lossAV.FC.weight"]), QT_F32))
    tensors.append(("fc.b", np.ascontiguousarray(sd["lossAV.FC.bias"]), QT_F32))

    gru_hidden = int(sd["model.detector.gru_forward.weight_hh_l0"].shape[1])
    meta = {
        "schema": "harmony_av_lrasd_v1",
        "license": "MIT",
        "source": "Junhua-Liao/LR-ASD/pretrain_AVA",
        "fps": 25,
        "sample_rate": 16000,
        "mfcc_numcep": 13,
        "mfcc_nfilt": 26,
        "mfcc_winlen": 400,
        "mfcc_hop": 160,
        "mfcc_nfft": 512,
        "mfcc_preemph": 0.97,
        "mfcc_ceplifter": 22,
        "visual_size": 112,
        "visual_mean": 0.4161,
        "visual_std": 0.1688,
        "crop_scale": 0.40,
        "n_audio_blocks": 3,
        "n_visual_blocks": 3,
        "gru_hidden": gru_hidden,
        "margin_threshold": 0.35,
        "active_threshold": 0.0,
    }
    return write_q4aud(
        out_path,
        model_kind=MODEL_KIND_AV_LRASD,
        sample_rate=16000,
        n_mel_bins=26,
        n_fft=512,
        hop_length=160,
        tensors=tensors,
        meta_dict=meta,
        flags=FLAG_HAS_SHA256 | FLAG_COMMERCIAL_OK | FLAG_BILINGUAL_AR_EN,
    )


# =============================================================================
# 7. NOTICE & SHA256SUMS Staging
# =============================================================================

NOTICE_TEXT = """Harmony v4.1 Pure-C11 Audio-Visual Video Understanding Pack — Third-Party Licenses
===================================================================================

All models and runtime code in this pack are 100% Apache-2.0 or MIT licensed
(ZERO GPL / AGPL / LGPL / non-commercial code or weights).

1. ced_tiny_q8.q4aud
   - Upstream weights: mispeech/ced-tiny (Hugging Face)
   - License: Apache License 2.0 (Apache-2.0)
   - Runtime: Clean-room pure-C11 12-layer ViT implementation written from scratch
     for Harmony (zero GPL code copied from upstream training repositories).

2. campp_voxceleb_q8.q4aud
   - Upstream weights: 3D-Speaker CAM++ (speech_campplus_sv_en_voxceleb_16k)
   - License: Apache License 2.0 (Apache-2.0)
   - Runtime: Clean-room pure-C11 FCM + Dense-TDNN CAM++ implementation.

3. facedet_metrika_small_q8.q4aud
   - Upstream weights: metrika-labs/FaceDetector-small (Apache-2.0, Open Images 160K)
   - License: Apache License 2.0 (Apache-2.0)
   - Runtime: Clean-room pure-C11 FPN shared-head face detector (ZERO WIDER FACE data).

4. lrasd_q8.q4aud
   - Upstream weights: Junhua-Liao/LR-ASD (pretrain_AVA.model)
   - License: MIT License
   - Runtime: Clean-room pure-C11 split 2D/3D Conv + 13-MFCC + BiGRU active
     speaker detector.
"""


def write_stage_metadata(out_dir: Path, packed_files: Sequence[Path]) -> None:
    (out_dir / "NOTICE").write_text(NOTICE_TEXT, encoding="utf-8")
    lines: List[str] = []
    for p in sorted(packed_files, key=lambda x: x.name):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{digest}  {p.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# 8. Portable Self-Test (Zero external weights required — runs in CI!)
# =============================================================================

def run_selftest() -> int:
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory(prefix="harmony_av_pack_selftest_") as td:
        tdir = Path(td)
        # 1. Verify filterbank & BN-folding math
        fb_htk = build_htk_mel_fb(16000, 512, 64, 0.0, 8000.0, kaldi_scale=False)
        fb_kld = build_htk_mel_fb(16000, 512, 80, 20.0, 8000.0, kaldi_scale=True)
        fb_psf, dct_m, lifter = build_psf_mfcc_tables()
        assert fb_htk.shape == (64, 257) and np.all(np.isfinite(fb_htk)) and float(fb_htk.max()) <= 1.0 + 1e-6
        assert fb_kld.shape == (80, 257) and np.all(np.isfinite(fb_kld)) and float(fb_kld.max()) <= 1.0 + 1e-6
        assert fb_psf.shape == (26, 257) and dct_m.shape == (13, 26) and lifter.shape == (13,)

        # Exact BN folding check
        w = rng.standard_normal((8, 4, 3)).astype(np.float32)
        x = rng.standard_normal((4, 3)).astype(np.float32)
        g = rng.uniform(0.5, 2.0, size=(8,)).astype(np.float32)
        b = rng.standard_normal((8,)).astype(np.float32)
        rm = rng.standard_normal((8,)).astype(np.float32)
        rv = rng.uniform(0.2, 3.0, size=(8,)).astype(np.float32)
        wf, bf = fold_conv_bn_np(w, None, g, b, rm, rv, eps=1e-3)
        y_ref = g * ((np.tensordot(w, x, axes=([1, 2], [0, 1])) - rm) / np.sqrt(rv + 1e-3)) + b
        y_fold = np.tensordot(wf, x, axes=([1, 2], [0, 1])) + bf
        assert float(np.max(np.abs(y_ref - y_fold))) < 1e-5

        # 2. Verify all 4 new Q4AU v1 model kinds roundtrip + SHA-256 verification
        packed: List[Path] = []
        for fname, kind in [
            ("ced_tiny_q8.q4aud", MODEL_KIND_AV_CED_TINY),
            ("campp_voxceleb_q8.q4aud", MODEL_KIND_AV_CAMPP),
            ("facedet_metrika_small_q8.q4aud", MODEL_KIND_AV_FACEDET),
            ("lrasd_q8.q4aud", MODEL_KIND_AV_LRASD),
        ]:
            p = tdir / fname
            arr_q8 = rng.standard_normal((16, 64)).astype(np.float32)
            arr_f32 = rng.standard_normal((16,)).astype(np.float32)
            write_q4aud(
                p,
                model_kind=kind,
                sample_rate=16000 if kind != MODEL_KIND_AV_FACEDET else 0,
                n_mel_bins=64 if kind == MODEL_KIND_AV_CED_TINY else 0,
                n_fft=512 if kind != MODEL_KIND_AV_FACEDET else 0,
                hop_length=160 if kind != MODEL_KIND_AV_FACEDET else 0,
                tensors=[("w", arr_q8, QT_Q8_0_G32), ("b", arr_f32, QT_F32)],
                meta_dict={"schema": f"selftest_kind_{kind}", "license": "Apache-2.0"},
                vocab_bytes=b"Speech\nMusic\n" if kind == MODEL_KIND_AV_CED_TINY else b"",
            )
            hdr, meta, vocab, specs = read_and_verify_q4aud(p, verify_sha256=True)
            assert hdr.model_kind == kind
            assert meta is not None and meta["schema"] == f"selftest_kind_{kind}"
            dq = load_q4aud_tensor(p, specs["w"])
            cos = float(np.dot(arr_q8.ravel(), dq.ravel()) / (np.linalg.norm(arr_q8) * np.linalg.norm(dq)))
            assert cos > 0.9999, f"Q8_0_g32 roundtrip cos too low: {cos}"
            packed.append(p)
        write_stage_metadata(tdir, packed)
        assert (tdir / "SHA256SUMS.txt").is_file() and (tdir / "NOTICE").is_file()
    print("[pack_av_video_pack] selftest PASS (filterbanks, BN folding, Q4AU kinds 6/7/9/10, SHA256SUMS+NOTICE)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Clean-room Harmony v5.0 AV Video Pack Q4AU v1 packer")
    ap.add_argument("--selftest", action="store_true", help="Run self-contained packer & Q4AU roundtrip test")
    ap.add_argument("--ced-dir", type=Path, help="Directory with mispeech/ced-tiny config.json & model.safetensors")
    ap.add_argument("--campp-onnx", type=Path, help="Path to 3D-Speaker CAM++ ONNX (en_voxceleb)")
    ap.add_argument("--facedet-onnx", type=Path, help="Path to metrika-labs/FaceDetector-small ONNX (Apache-2.0, Open Images)")
    ap.add_argument("--lrasd-ckpt", type=Path, help="Path to LR-ASD checkpoint (pretrain_AVA.model)")
    ap.add_argument("--out-dir", type=Path, help="Output staging directory for packed .q4aud + SHA256SUMS + NOTICE")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()

    if not args.out_dir:
        ap.error("--out-dir is required unless --selftest is specified")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifests: Dict[str, Any] = {}
    packed_files: List[Path] = []

    if args.ced_dir:
        out_p = args.out_dir / "ced_tiny_q8.q4aud"
        manifests["ced_tiny"] = pack_ced_tiny(args.ced_dir, out_p)
        read_and_verify_q4aud(out_p, verify_sha256=True)
        packed_files.append(out_p)
        print(f"[pack] ced_tiny_q8.q4aud: {manifests['ced_tiny']['total_mib']:.3f} MiB ({manifests['ced_tiny']['n_tensors']} tensors)")

    if args.campp_onnx:
        out_p = args.out_dir / "campp_voxceleb_q8.q4aud"
        manifests["campp"] = pack_campp(args.campp_onnx, out_p)
        read_and_verify_q4aud(out_p, verify_sha256=True)
        packed_files.append(out_p)
        print(f"[pack] campp_voxceleb_q8.q4aud: {manifests['campp']['total_mib']:.3f} MiB ({manifests['campp']['n_tensors']} tensors)")

    if args.facedet_onnx:
        out_p = args.out_dir / "facedet_metrika_small_q8.q4aud"
        manifests["facedet"] = pack_facedet_metrika(args.facedet_onnx, out_p)
        read_and_verify_q4aud(out_p, verify_sha256=True)
        packed_files.append(out_p)
        print(f"[pack] facedet_metrika_small_q8.q4aud: {manifests['facedet']['total_mib']:.3f} MiB ({manifests['facedet']['n_tensors']} tensors)")

    if args.lrasd_ckpt:
        out_p = args.out_dir / "lrasd_q8.q4aud"
        manifests["lrasd"] = pack_lrasd(args.lrasd_ckpt, out_p)
        read_and_verify_q4aud(out_p, verify_sha256=True)
        packed_files.append(out_p)
        print(f"[pack] lrasd_q8.q4aud: {manifests['lrasd']['total_mib']:.3f} MiB ({manifests['lrasd']['n_tensors']} tensors)")

    if not packed_files:
        ap.error("Specify at least one model input (--ced-dir, --campp-onnx, --facedet-onnx, --lrasd-ckpt)")

    write_stage_metadata(args.out_dir, packed_files)
    total_bytes = sum(p.stat().st_size for p in packed_files)
    print(f"[pack] TOTAL PACK SIZE: {total_bytes:,} B ({total_bytes / (1024.0 ** 2):.3f} MiB)")
    (args.out_dir / "pack_manifest.json").write_text(
        json.dumps(
            {
                "schema": "harmony_av_video_pack_v41_manifest",
                "total_bytes": total_bytes,
                "total_mib": round(total_bytes / (1024.0 ** 2), 3),
                "models": manifests,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
