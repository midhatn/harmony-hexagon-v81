#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
r"""pack_cohere_fitq4.py — Cohere Transcribe 2.0 Q4_AUD_QT_FITQ4_FWHT64 Packer & Inspector.

Implements the exact binary Q4_AUD_QT_FITQ4_FWHT64 (qtype=7, 34 B / 64 elems = 4.25 bpw)
codec matching src_audio/q4_audio_loader.c byte-for-byte:
  - Block size: 64 elements (zero-padded on tail when inner dim K % 64 != 0)
  - Transform : Orthonormal 64-point Sylvester Walsh-Hadamard H_64 = H_2^{\otimes 6} / 8
  - Scale     : Per-64-element Hadamard-domain RMS stored as IEEE-754 FP16 (bytes [0..1])
  - Codes     : 16-level N(0,1) Gaussian Lloyd-Max centroids (Max 1960), split-half nibble
                packed into bytes [2..33]: qs[j] = (c[j] & 0xF) | ((c[j + 32] & 0xF) << 4).

Supports:
  1. --repack-q4aud <in.q4aud> --out <out.q4aud>
     Repacks an existing Q4AU v1 Cohere Transcribe 2.0 pack (e.g., Q4_0 enc + Q8_0 dec)
     into Q4_AUD_QT_FITQ4_FWHT64 for 2D encoder & decoder linear layers while preserving
     dec.embed as Q8_0_G32 by default (pass --quantize-embed to quantize dec.embed too),
     recomputes FIPS 180-4 SHA-256, and reports exact container byte delta + SQNR.
  2. --inspect-aux-ctc <in.q4aud>
     Inspects a Q4AU v1 container for aux_ctc tensors and documents the exact pack schema
     required for full-vocab final-layer self-speculative CTC decoding (arXiv:2603.11243).
  3. --selftest
     Runs deterministic codec + container roundtrip self-checks.

Note on IBM arXiv:2603.11243 aux_ctc Self-Speculative Decoding Pack Schema:
  Cohere Transcribe 2.0 shipping .q4aud packs omit aux_ctc tensors, and upstream
  aux_ctc.heads.8 is a forced-alignment-only early-layer head (layer 8, separate
  14,965-token lowercase alignment_tokenizer). To enable live self-speculative batched
  verification via coh2_decode_with_draft() in a future checkpoint, train/distill a
  final-encoder-layer CTC projection over the decoder BPE vocabulary and append:
    - "aux_ctc.proj.w" : 2D [vocab_size + 1, enc_dim] (Q8_0_G32 or FITQ4_FWHT64)
    - "aux_ctc.proj.b" : 1D [vocab_size + 1] (F32)
    - meta_json key    : "aux_ctc_blank_id": <vocab_size>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import struct
import sys
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # Pure stdlib fallback remains bit-identical

Q4_AUD_MAGIC = b"Q4AU"
Q4_AUD_VERSION = 1
Q4_AUD_HEADER_BYTES = 128
Q4_AUD_TENSOR_ENTRY_BYTES = 128
Q4_AUD_ALIGN = 64

Q4_AUD_HEADER_FMT = "<4s9I5Q32s16s"
Q4_AUD_TENSOR_FMT = "<64s6I2Q24s"

Q4_AUD_FLAG_HAS_SHA256 = 1 << 0

Q4_AUD_QT_F32 = 0
Q4_AUD_QT_F16 = 1
Q4_AUD_QT_Q8_0_G32 = 2
Q4_AUD_QT_Q4_0_G32 = 3
Q4_AUD_QT_BF16 = 4
Q4_AUD_QT_Q5_0_G32 = 5
Q4_AUD_QT_Q5_0_4X4 = 6
Q4_AUD_QT_FITQ4_FWHT64 = 7

QTYPE_NAMES = {
    Q4_AUD_QT_F32: "F32",
    Q4_AUD_QT_F16: "F16",
    Q4_AUD_QT_Q8_0_G32: "Q8_0_G32",
    Q4_AUD_QT_Q4_0_G32: "Q4_0_G32",
    Q4_AUD_QT_BF16: "BF16",
    Q4_AUD_QT_Q5_0_G32: "Q5_0_G32",
    Q4_AUD_QT_Q5_0_4X4: "Q5_0_4X4",
    Q4_AUD_QT_FITQ4_FWHT64: "FITQ4_FWHT64",
}

FITQ4_BLOCK_ELEMS = 64
FITQ4_BLOCK_BYTES = 34

# Canonical N(0, 1) Gaussian Lloyd-Max 4-bit centroids & positive thresholds
# Exact match to src_audio/q4_audio_loader.c and dsp/q4_turboquant_kv.c.
FITQ4_CENTROIDS: Tuple[float, ...] = (
    -2.73258957, -2.06901723, -1.61804639, -1.25623120,
    -0.94234046, -0.65675912, -0.38804830, -0.12839503,
     0.12839503,  0.38804830,  0.65675912,  0.94234046,
     1.25623120,  1.61804639,  2.06901723,  2.73258957,
)

FITQ4_POS_THRESH: Tuple[float, ...] = (
    0.25822166, 0.52240371, 0.79954979, 1.09928583,
    1.43713879, 1.84353181, 2.40080340,
)

AUX_CTC_WEIGHT_NAMES = (
    "aux_ctc.proj.w",
    "aux_ctc.w",
    "aux_ctc.weight",
    "aux_ctc.decoder.w",
    "enc.aux_ctc.w",
    "aux_ctc.linear.w",
)


def align64(val: int) -> int:
    return (val + (Q4_AUD_ALIGN - 1)) & ~(Q4_AUD_ALIGN - 1)


def f32_to_fp16_u16(val: float) -> int:
    if not math.isfinite(val):
        return 0
    if val > 65504.0:
        val = 65504.0
    elif val < -65504.0:
        val = -65504.0
    return struct.unpack("<H", struct.pack("<e", float(val)))[0]


def fp16_u16_to_f32(bits: int) -> float:
    val = struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]
    return float(val) if math.isfinite(val) else 0.0


def row_byte_stride(qtype: int, k: int) -> int:
    if k <= 0:
        return 0
    if qtype == Q4_AUD_QT_F32:
        return k * 4
    if qtype in (Q4_AUD_QT_F16, Q4_AUD_QT_BF16):
        return k * 2
    if qtype == Q4_AUD_QT_Q8_0_G32:
        return ((k + 31) // 32) * 34
    if qtype == Q4_AUD_QT_Q4_0_G32:
        return ((k + 31) // 32) * 18
    if qtype == Q4_AUD_QT_Q5_0_G32:
        return ((k + 31) // 32) * 22
    if qtype == Q4_AUD_QT_Q5_0_4X4:
        return ((k + 31) // 32) * 88
    if qtype == Q4_AUD_QT_FITQ4_FWHT64:
        return ((k + 63) // 64) * FITQ4_BLOCK_BYTES
    raise ValueError(f"Unsupported qtype={qtype}")


def expected_tensor_bytes(qtype: int, dims: Sequence[int]) -> int:
    if not dims or len(dims) > 4:
        raise ValueError(f"Invalid dims={dims}")
    outer = 1
    for d in dims[:-1]:
        outer *= int(d)
    inner = int(dims[-1])
    if qtype == Q4_AUD_QT_Q5_0_4X4:
        ngroups = (outer + 3) // 4
        return ngroups * row_byte_stride(qtype, inner)
    return outer * row_byte_stride(qtype, inner)


def fwht64_block_py(vec64: Sequence[float]) -> List[float]:
    """Orthonormal 64-point Sylvester Walsh-Hadamard transform (exact match to C11)."""
    b = [float(v) if math.isfinite(v) else 0.0 for v in vec64]
    if len(b) < 64:
        b.extend([0.0] * (64 - len(b)))
    length = 1
    while length < 64:
        step = length << 1
        for i in range(0, 64, step):
            for j in range(length):
                u = b[i + j]
                w = b[i + j + length]
                b[i + j] = u + w
                b[i + j + length] = u - w
        length <<= 1
    return [v * 0.125 for v in b]


def _build_h64_numpy():
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]]).astype(np.float32)
    return (h * np.float32(0.125)).astype(np.float32)


_H64_NP = _build_h64_numpy() if np is not None else None
_CENTROIDS_NP = np.array(FITQ4_CENTROIDS, dtype=np.float32) if np is not None else None
_POS_THRESH_NP = np.array(FITQ4_POS_THRESH, dtype=np.float32) if np is not None else None


def quantize_fitq4_fwht64_rows(rows_f32, n_rows: int, k_cols: int) -> bytes:
    """Quantize [n_rows, k_cols] FP32 matrix to Q4_AUD_QT_FITQ4_FWHT64 bytes."""
    nb64 = (k_cols + 63) // 64
    k_pad = nb64 * 64

    if np is not None:
        arr = np.asarray(rows_f32, dtype=np.float32).reshape(n_rows, k_cols)
        arr = np.where(np.isfinite(arr), arr, np.float32(0.0))
        if k_pad != k_cols:
            padded = np.zeros((n_rows, k_pad), dtype=np.float32)
            padded[:, :k_cols] = arr
        else:
            padded = arr
        blks = padded.reshape(n_rows, nb64, 64)
        h = np.matmul(blks, _H64_NP)  # [n_rows, nb64, 64] FP32
        rms = np.sqrt(np.mean(h.astype(np.float64) ** 2, axis=-1))
        rms = np.where(np.isfinite(rms) & (rms >= 1e-30), rms, 0.0)
        rms = np.clip(rms, 0.0, 65504.0)
        d_f16 = rms.astype(np.float16)
        d_eff = d_f16.astype(np.float32)
        inv_d = np.where(d_eff > np.float32(1e-30), np.float32(1.0) / np.where(d_eff > np.float32(1e-30), d_eff, np.float32(1.0)), np.float32(0.0))
        z = h * inv_d[:, :, None]
        az = np.abs(z)
        mag = np.zeros(z.shape, dtype=np.uint8)
        for t in _POS_THRESH_NP:
            mag += (az >= t).astype(np.uint8)
        codes = np.where(z >= np.float32(0.0), np.uint8(8) + mag, np.uint8(7) - mag).astype(np.uint8)
        packed = (codes[:, :, :32] & np.uint8(0x0F)) | ((codes[:, :, 32:] & np.uint8(0x0F)) << np.uint8(4))
        out = np.empty((n_rows, nb64, FITQ4_BLOCK_BYTES), dtype=np.uint8)
        out[:, :, :2] = d_f16.view(np.uint8).reshape(n_rows, nb64, 2)
        out[:, :, 2:] = packed
        return out.tobytes()

    # Pure-stdlib fallback (exact match to C11)
    out = bytearray(n_rows * nb64 * FITQ4_BLOCK_BYTES)
    off = 0
    for r in range(n_rows):
        row = rows_f32[r * k_cols : (r + 1) * k_cols]
        for b in range(nb64):
            base = b * 64
            blk_in = [row[base + i] if base + i < k_cols else 0.0 for i in range(64)]
            h = fwht64_block_py(blk_in)
            ss = sum(float(v) * float(v) for v in h)
            rms = math.sqrt(ss / 64.0)
            if not math.isfinite(rms) or rms < 1e-30:
                rms = 0.0
            elif rms > 65504.0:
                rms = 65504.0
            dh = f32_to_fp16_u16(rms)
            d_eff = fp16_u16_to_f32(dh)
            inv_d = (1.0 / d_eff) if (d_eff > 1e-30 and math.isfinite(d_eff)) else 0.0
            struct.pack_into("<H", out, off, dh)
            off += 2
            for j in range(32):
                z0 = h[j] * inv_d
                z1 = h[j + 32] * inv_d
                a0, a1 = abs(z0), abs(z1)
                m0 = sum(1 for t in FITQ4_POS_THRESH if a0 >= t)
                m1 = sum(1 for t in FITQ4_POS_THRESH if a1 >= t)
                c0 = (8 + m0) if z0 >= 0.0 else (7 - m0)
                c1 = (8 + m1) if z1 >= 0.0 else (7 - m1)
                out[off + j] = (c0 & 0x0F) | ((c1 & 0x0F) << 4)
            off += 32
    return bytes(out)


def dequantize_fitq4_fwht64_rows(raw: bytes, n_rows: int, k_cols: int):
    """Dequantize Q4_AUD_QT_FITQ4_FWHT64 bytes to [n_rows, k_cols] FP32."""
    nb64 = (k_cols + 63) // 64
    if np is not None:
        arr = np.frombuffer(raw, dtype=np.uint8, count=n_rows * nb64 * FITQ4_BLOCK_BYTES).reshape(
            n_rows, nb64, FITQ4_BLOCK_BYTES
        )
        d = np.ascontiguousarray(arr[:, :, :2]).view(np.float16).reshape(n_rows, nb64).astype(np.float32)
        d = np.where(np.isfinite(d), d, np.float32(0.0))
        qs = arr[:, :, 2:]
        lo = _CENTROIDS_NP[qs & np.uint8(0x0F)]
        hi = _CENTROIDS_NP[qs >> np.uint8(4)]
        h = np.concatenate([lo, hi], axis=-1) * d[:, :, None]
        w = np.matmul(h, _H64_NP).reshape(n_rows, nb64 * 64)
        return np.ascontiguousarray(w[:, :k_cols], dtype=np.float32)

    out: List[float] = []
    off = 0
    for _ in range(n_rows):
        row_out: List[float] = []
        for b in range(nb64):
            dh = struct.unpack_from("<H", raw, off)[0]
            d = fp16_u16_to_f32(dh)
            qs = raw[off + 2 : off + 34]
            off += FITQ4_BLOCK_BYTES
            h = [0.0] * 64
            for j in range(32):
                bv = qs[j]
                h[j] = d * FITQ4_CENTROIDS[bv & 0x0F]
                h[j + 32] = d * FITQ4_CENTROIDS[bv >> 4]
            w_blk = fwht64_block_py(h)
            lim = min(64, k_cols - b * 64)
            row_out.extend(w_blk[:lim])
        out.extend(row_out)
    return out


def dequantize_tensor_rows_f32(raw: bytes, qtype: int, n_rows: int, k_cols: int):
    """Dequantize any supported Q4AU tensor qtype [n_rows, k_cols] into FP32."""
    if qtype == Q4_AUD_QT_FITQ4_FWHT64:
        return dequantize_fitq4_fwht64_rows(raw, n_rows, k_cols)

    if np is not None:
        if qtype == Q4_AUD_QT_F32:
            return np.frombuffer(raw, dtype=np.float32, count=n_rows * k_cols).reshape(n_rows, k_cols).copy()
        if qtype == Q4_AUD_QT_F16:
            return np.frombuffer(raw, dtype=np.float16, count=n_rows * k_cols).astype(np.float32).reshape(n_rows, k_cols)
        if qtype == Q4_AUD_QT_BF16:
            u16 = np.frombuffer(raw, dtype=np.uint16, count=n_rows * k_cols)
            return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(n_rows, k_cols).copy()
        nb = (k_cols + 31) // 32
        if qtype == Q4_AUD_QT_Q8_0_G32:
            arr = np.frombuffer(raw, dtype=np.uint8, count=n_rows * nb * 34).reshape(n_rows, nb, 34)
            d = np.ascontiguousarray(arr[:, :, :2]).view(np.float16).reshape(n_rows, nb).astype(np.float32)
            q = arr[:, :, 2:].view(np.int8).astype(np.float32)
            return np.ascontiguousarray((q * d[:, :, None]).reshape(n_rows, nb * 32)[:, :k_cols])
        if qtype == Q4_AUD_QT_Q4_0_G32:
            arr = np.frombuffer(raw, dtype=np.uint8, count=n_rows * nb * 18).reshape(n_rows, nb, 18)
            d = np.ascontiguousarray(arr[:, :, :2]).view(np.float16).reshape(n_rows, nb).astype(np.float32)
            qs = arr[:, :, 2:]
            lo = (qs & np.uint8(0x0F)).astype(np.int16) - 8
            hi = (qs >> np.uint8(4)).astype(np.int16) - 8
            q = np.concatenate([lo, hi], axis=-1).astype(np.float32)
            return np.ascontiguousarray((q * d[:, :, None]).reshape(n_rows, nb * 32)[:, :k_cols])
        if qtype == Q4_AUD_QT_Q5_0_G32:
            arr = np.frombuffer(raw, dtype=np.uint8, count=n_rows * nb * 22).reshape(n_rows, nb, 22)
            d = np.ascontiguousarray(arr[:, :, :2]).view(np.float16).reshape(n_rows, nb).astype(np.float32)
            qh = np.ascontiguousarray(arr[:, :, 2:6]).view(np.uint32).reshape(n_rows, nb)
            qs = arr[:, :, 6:]
            shifts_lo = np.arange(16, dtype=np.uint32)[None, None, :]
            shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, None, :]
            hi0 = ((qh[:, :, None] >> shifts_lo) & np.uint32(1)) << np.uint32(4)
            hi1 = ((qh[:, :, None] >> shifts_hi) & np.uint32(1)) << np.uint32(4)
            q0 = ((qs & np.uint8(0x0F)).astype(np.int32) | hi0.astype(np.int32)) - 16
            q1 = ((qs >> np.uint8(4)).astype(np.int32) | hi1.astype(np.int32)) - 16
            q = np.concatenate([q0, q1], axis=-1).astype(np.float32)
            return np.ascontiguousarray((q * d[:, :, None]).reshape(n_rows, nb * 32)[:, :k_cols])
        if qtype == Q4_AUD_QT_Q5_0_4X4:
            ng = (n_rows + 3) // 4
            arr = np.frombuffer(raw, dtype=np.uint8, count=ng * nb * 88).reshape(ng, nb, 88)
            out = np.zeros((ng * 4, nb * 32), dtype=np.float32)
            shifts_lo = np.arange(16, dtype=np.uint32)[None, None, :]
            shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, None, :]
            for r in range(4):
                d = np.ascontiguousarray(arr[:, :, r * 2 : r * 2 + 2]).view(np.float16).reshape(ng, nb).astype(np.float32)
                qh = np.ascontiguousarray(arr[:, :, 8 + r * 4 : 12 + r * 4]).view(np.uint32).reshape(ng, nb)
                qs = arr[:, :, 24 + r * 16 : 40 + r * 16]
                hi0 = ((qh[:, :, None] >> shifts_lo) & np.uint32(1)) << np.uint32(4)
                hi1 = ((qh[:, :, None] >> shifts_hi) & np.uint32(1)) << np.uint32(4)
                q0 = ((qs & np.uint8(0x0F)).astype(np.int32) | hi0.astype(np.int32)) - 16
                q1 = ((qs >> np.uint8(4)).astype(np.int32) | hi1.astype(np.int32)) - 16
                out[r::4, :] = (np.concatenate([q0, q1], axis=-1).astype(np.float32) * d[:, :, None]).reshape(ng, nb * 32)
            return np.ascontiguousarray(out[:n_rows, :k_cols])
        raise ValueError(f"Unsupported qtype={qtype}")

    # Pure-stdlib fallback
    if qtype == Q4_AUD_QT_F32:
        return list(struct.unpack_from(f"<{n_rows * k_cols}f", raw, 0))
    if qtype == Q4_AUD_QT_F16:
        return list(struct.unpack_from(f"<{n_rows * k_cols}e", raw, 0))
    if qtype == Q4_AUD_QT_BF16:
        u16s = struct.unpack_from(f"<{n_rows * k_cols}H", raw, 0)
        return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]
    nb = (k_cols + 31) // 32
    out: List[float] = []
    if qtype == Q4_AUD_QT_Q8_0_G32:
        off = 0
        for _ in range(n_rows):
            row: List[float] = []
            for b in range(nb):
                d = fp16_u16_to_f32(struct.unpack_from("<H", raw, off)[0])
                qs = struct.unpack_from("<32b", raw, off + 2)
                off += 34
                lim = min(32, k_cols - b * 32)
                row.extend(d * float(qs[i]) for i in range(lim))
            out.extend(row)
        return out
    if qtype == Q4_AUD_QT_Q4_0_G32:
        off = 0
        for _ in range(n_rows):
            row = [0.0] * k_cols
            for b in range(nb):
                d = fp16_u16_to_f32(struct.unpack_from("<H", raw, off)[0])
                qs = raw[off + 2 : off + 18]
                off += 18
                base = b * 32
                for j in range(16):
                    if base + j < k_cols:
                        row[base + j] = d * float((qs[j] & 0x0F) - 8)
                    if base + j + 16 < k_cols:
                        row[base + j + 16] = d * float((qs[j] >> 4) - 8)
            out.extend(row)
        return out
    raise ValueError(f"Stdlib fallback does not decode qtype={qtype}; install numpy")


@dataclass
class Q4AudHeader:
    version: int
    model_kind: int
    flags: int
    n_tensors: int
    sample_rate: int
    n_mel_bins: int
    n_fft: int
    hop_length: int
    reserved0: int
    meta_json_off: int
    meta_json_len: int
    vocab_off: int
    vocab_len: int
    tensor_table_off: int
    sha256: bytes


@dataclass
class Q4AudTensor:
    name: str
    qtype: int
    n_dims: int
    dims: Tuple[int, int, int, int]
    data_off: int
    byte_size: int


def read_q4aud_index(path: str, verify_sha256: bool = False) -> Tuple[Q4AudHeader, bytes, bytes, List[Q4AudTensor]]:
    file_size = os.path.getsize(path)
    if file_size < Q4_AUD_HEADER_BYTES:
        raise ValueError("File smaller than 128 B Q4AU header")
    with open(path, "rb") as fp:
        hdr_raw = fp.read(Q4_AUD_HEADER_BYTES)
        fields = struct.unpack(Q4_AUD_HEADER_FMT, hdr_raw)
        magic = fields[0]
        if magic != Q4_AUD_MAGIC:
            raise ValueError(f"Bad Q4AU magic: {magic!r}")
        hdr = Q4AudHeader(
            version=fields[1],
            model_kind=fields[2],
            flags=fields[3],
            n_tensors=fields[4],
            sample_rate=fields[5],
            n_mel_bins=fields[6],
            n_fft=fields[7],
            hop_length=fields[8],
            reserved0=fields[9],
            meta_json_off=fields[10],
            meta_json_len=fields[11],
            vocab_off=fields[12],
            vocab_len=fields[13],
            tensor_table_off=fields[14],
            sha256=fields[15],
        )
        if verify_sha256:
            h = hashlib.sha256()
            fp.seek(Q4_AUD_HEADER_BYTES)
            while True:
                chunk = fp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
            if h.digest() != hdr.sha256:
                raise ValueError("SHA-256 payload digest mismatch")

        meta_bytes = b""
        if hdr.meta_json_len > 0:
            fp.seek(hdr.meta_json_off)
            meta_bytes = fp.read(hdr.meta_json_len)
        vocab_bytes = b""
        if hdr.vocab_len > 0:
            fp.seek(hdr.vocab_off)
            vocab_bytes = fp.read(hdr.vocab_len)

        tensors: List[Q4AudTensor] = []
        if hdr.n_tensors > 0:
            fp.seek(hdr.tensor_table_off)
            tbl = fp.read(hdr.n_tensors * Q4_AUD_TENSOR_ENTRY_BYTES)
            for i in range(hdr.n_tensors):
                tfields = struct.unpack_from(Q4_AUD_TENSOR_FMT, tbl, i * Q4_AUD_TENSOR_ENTRY_BYTES)
                tname = tfields[0].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                tensors.append(
                    Q4AudTensor(
                        name=tname,
                        qtype=tfields[1],
                        n_dims=tfields[2],
                        dims=(tfields[3], tfields[4], tfields[5], tfields[6]),
                        data_off=tfields[7],
                        byte_size=tfields[8],
                    )
                )
    return hdr, meta_bytes, vocab_bytes, tensors


def should_repack_to_fitq4(t: Q4AudTensor, quantize_embed: bool) -> bool:
    """Select 2D linears and 3D [N,K,1] pointwise convs for FITQ4_FWHT64 (keep 1D norms/biases, DW convs & embed)."""
    is_pw1x1_3d = (t.n_dims == 3 and t.dims[2] == 1)
    if t.n_dims != 2 and not is_pw1x1_3d:
        return False
    if t.name in ("featurizer.fb", "dec.embed", "dec.lm_head") and not quantize_embed:
        return False
    if t.name == "featurizer.fb":
        return False
    if "conv_dw" in t.name or "depthwise" in t.name:
        return False
    if t.dims[1] < 32:
        return False
    return t.qtype in (
        Q4_AUD_QT_F32,
        Q4_AUD_QT_F16,
        Q4_AUD_QT_BF16,
        Q4_AUD_QT_Q8_0_G32,
        Q4_AUD_QT_Q4_0_G32,
        Q4_AUD_QT_Q5_0_G32,
        Q4_AUD_QT_Q5_0_4X4,
    )


def repack_q4aud_to_fitq4(
    in_path: str,
    out_path: str,
    quantize_embed: bool = False,
    verify_input_sha256: bool = True,
) -> Dict[str, object]:
    """Repack a Cohere 2.0 Q4AU container into Q4_AUD_QT_FITQ4_FWHT64 with SHA-256 integrity."""
    if os.path.exists(out_path) and os.path.samefile(in_path, out_path):
        raise ValueError("out_path must not point to the same file as in_path")
    hdr, meta_bytes, vocab_bytes, tensors = read_q4aud_index(in_path, verify_sha256=verify_input_sha256)
    in_size = os.path.getsize(in_path)
    for t in tensors:
        exp_in = expected_tensor_bytes(t.qtype, t.dims[: t.n_dims])
        if t.byte_size < exp_in or t.data_off + t.byte_size > in_size:
            raise ValueError(
                f"Tensor {t.name!r} payload truncated/mismatched: "
                f"byte_size={t.byte_size}, expected>={exp_in}, file_size={in_size}"
            )

    # Update metadata JSON cleanly while preserving all existing keys
    meta_out = meta_bytes
    if meta_bytes:
        try:
            meta_obj = json.loads(meta_bytes.decode("utf-8"))
            if isinstance(meta_obj, dict):
                meta_obj["quant"] = "fitq4_fwht64" if quantize_embed else "fitq4_fwht64_embq8"
                meta_obj["fitq4_block_elems"] = FITQ4_BLOCK_ELEMS
                meta_out = json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass

    # Pre-calculate exact offsets so we can stream-write payloads without loading full 1.2 GiB in RAM
    off = Q4_AUD_HEADER_BYTES
    meta_off = off if len(meta_out) > 0 else 0
    if len(meta_out) > 0:
        off = align64(off + len(meta_out))
    vocab_off = off if len(vocab_bytes) > 0 else 0
    if len(vocab_bytes) > 0:
        off = align64(off + len(vocab_bytes))
    tbl_off = align64(off)
    off = align64(tbl_off + len(tensors) * Q4_AUD_TENSOR_ENTRY_BYTES)

    out_entries: List[Tuple[Q4AudTensor, int, int, Tuple[int, int, int, int], int, int, bool]] = []
    for t in tensors:
        do_fitq4 = should_repack_to_fitq4(t, quantize_embed=quantize_embed)
        new_qt = Q4_AUD_QT_FITQ4_FWHT64 if do_fitq4 else t.qtype
        # Squeeze 3D [N, K, 1] pointwise convs to canonical 2D [N, K] for 64-elem row quantization
        if do_fitq4 and t.n_dims == 3 and t.dims[2] == 1:
            new_ndims = 2
            new_dims = (t.dims[0], t.dims[1], 0, 0)
        else:
            new_ndims = t.n_dims
            new_dims = t.dims
        new_bsz = expected_tensor_bytes(new_qt, new_dims[:new_ndims]) if do_fitq4 else t.byte_size
        off = align64(off)
        out_entries.append((t, new_qt, new_ndims, new_dims, off, new_bsz, do_fitq4))
        off += new_bsz
    total_size = align64(off)

    tbl_buf = bytearray(len(tensors) * Q4_AUD_TENSOR_ENTRY_BYTES)
    for idx, (t, new_qt, new_ndims, new_dims, new_off, new_bsz, _) in enumerate(out_entries):
        name_b = t.name.encode("utf-8")[:63]
        struct.pack_into(
            Q4_AUD_TENSOR_FMT,
            tbl_buf,
            idx * Q4_AUD_TENSOR_ENTRY_BYTES,
            name_b,
            new_qt,
            new_ndims,
            new_dims[0],
            new_dims[1],
            new_dims[2],
            new_dims[3],
            new_off,
            new_bsz,
            b"\x00" * 24,
        )

    repacked_count = 0
    sqnr_min_db = 999.0
    sqnr_sum_db = 0.0
    sha = hashlib.sha256()

    def write_hashed(fp, data: bytes) -> None:
        fp.write(data)
        sha.update(data)

    def pad_to(fp, cur_pos: int, target_pos: int) -> int:
        if target_pos > cur_pos:
            pad = b"\x00" * (target_pos - cur_pos)
            write_hashed(fp, pad)
        return target_pos

    with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
        fout.write(b"\x00" * Q4_AUD_HEADER_BYTES)
        pos = Q4_AUD_HEADER_BYTES
        if len(meta_out) > 0:
            pos = pad_to(fout, pos, meta_off)
            write_hashed(fout, meta_out)
            pos += len(meta_out)
        if len(vocab_bytes) > 0:
            pos = pad_to(fout, pos, vocab_off)
            write_hashed(fout, vocab_bytes)
            pos += len(vocab_bytes)
        pos = pad_to(fout, pos, tbl_off)
        write_hashed(fout, bytes(tbl_buf))
        pos += len(tbl_buf)

        for t, new_qt, _, _, new_off, new_bsz, do_fitq4 in out_entries:
            pos = pad_to(fout, pos, new_off)
            fin.seek(t.data_off)
            src_raw = fin.read(t.byte_size)
            exp_src = expected_tensor_bytes(t.qtype, t.dims[: t.n_dims])
            if len(src_raw) != t.byte_size or len(src_raw) < exp_src:
                raise ValueError(f"Short read on tensor {t.name!r}: got {len(src_raw)} B, expected >= {exp_src} B")
            if do_fitq4:
                n_rows, k_cols = t.dims[0], t.dims[1]
                # Decode using true Q4AU storage shape (outer = prod(dims[:-1]), inner = dims[-1])
                # so 3D [N, K, 1] block-quantized tensors are unpacked block-accurately before reshaping to [N, K].
                src_outer = n_rows * k_cols if (t.n_dims == 3 and t.dims[2] == 1) else n_rows
                src_inner = 1 if (t.n_dims == 3 and t.dims[2] == 1) else k_cols
                wf = dequantize_tensor_rows_f32(src_raw, t.qtype, src_outer, src_inner)
                if np is not None:
                    wf = wf.reshape(n_rows, k_cols)
                dst_raw = quantize_fitq4_fwht64_rows(wf, n_rows, k_cols)
                if len(dst_raw) != new_bsz:
                    raise RuntimeError(f"Size mismatch on {t.name}: {len(dst_raw)} != {new_bsz}")
                # Track repack quantization SQNR vs source tensor
                dq = dequantize_fitq4_fwht64_rows(dst_raw, n_rows, k_cols)
                if np is not None:
                    sig_e = float(np.sum(wf.astype(np.float64) ** 2))
                    err_e = float(np.sum((wf.astype(np.float64) - dq.astype(np.float64)) ** 2))
                else:
                    sig_e = sum(float(a) * float(a) for a in wf)
                    err_e = sum((float(a) - float(b)) ** 2 for a, b in zip(wf, dq))
                if sig_e > 1e-20:
                    db = 10.0 * math.log10(sig_e / max(err_e, 1e-30))
                    sqnr_sum_db += db
                    if db < sqnr_min_db:
                        sqnr_min_db = db
                repacked_count += 1
                write_hashed(fout, dst_raw)
                pos += len(dst_raw)
            else:
                write_hashed(fout, src_raw)
                pos += len(src_raw)

        pos = pad_to(fout, pos, total_size)
        digest = sha.digest()
        hdr_out = struct.pack(
            Q4_AUD_HEADER_FMT,
            Q4_AUD_MAGIC,
            hdr.version,
            hdr.model_kind,
            hdr.flags | Q4_AUD_FLAG_HAS_SHA256,
            len(tensors),
            hdr.sample_rate,
            hdr.n_mel_bins,
            hdr.n_fft,
            hdr.hop_length,
            0,
            meta_off,
            len(meta_out),
            vocab_off,
            len(vocab_bytes),
            tbl_off,
            digest,
            b"\x00" * 16,
        )
        fout.seek(0)
        fout.write(hdr_out)

    return {
        "in_bytes": in_size,
        "out_bytes": total_size,
        "saved_bytes": in_size - total_size,
        "n_tensors": len(tensors),
        "repacked_tensors": repacked_count,
        "min_sqnr_db": round(sqnr_min_db, 2) if repacked_count > 0 else 0.0,
        "mean_sqnr_db": round(sqnr_sum_db / repacked_count, 2) if repacked_count > 0 else 0.0,
        "sha256": digest.hex(),
    }


def inspect_aux_ctc(path: str) -> Dict[str, object]:
    """Inspect a .q4aud container for qtypes and aux_ctc self-speculative readiness."""
    hdr, meta_bytes, _, tensors = read_q4aud_index(path, verify_sha256=False)
    qtype_counts: Dict[str, int] = {}
    qtype_bytes: Dict[str, int] = {}
    aux_tensors: List[Dict[str, object]] = []
    for t in tensors:
        qname = QTYPE_NAMES.get(t.qtype, f"UNKNOWN({t.qtype})")
        qtype_counts[qname] = qtype_counts.get(qname, 0) + 1
        qtype_bytes[qname] = qtype_bytes.get(qname, 0) + t.byte_size
        if t.name in AUX_CTC_WEIGHT_NAMES or "aux_ctc" in t.name or "align" in t.name:
            aux_tensors.append({"name": t.name, "qtype": qname, "dims": list(t.dims[: t.n_dims]), "bytes": t.byte_size})

    meta = {}
    if meta_bytes:
        try:
            meta = json.loads(meta_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            meta = {}

    vocab_size = int(meta.get("vocab_size", 16384))
    enc_dim = int(meta.get("enc_dim", meta.get("d_model", 768)))
    return {
        "file_bytes": os.path.getsize(path),
        "model_kind": hdr.model_kind,
        "n_tensors": hdr.n_tensors,
        "qtype_counts": qtype_counts,
        "qtype_bytes": qtype_bytes,
        "aux_ctc_present": len(aux_tensors) > 0,
        "aux_ctc_tensors": aux_tensors,
        "required_full_vocab_ctc_spec": {
            "weight_tensor": "aux_ctc.proj.w",
            "weight_shape": [vocab_size + 1, enc_dim],
            "weight_qtype": "Q8_0_G32 or FITQ4_FWHT64",
            "bias_tensor": "aux_ctc.proj.b",
            "bias_shape": [vocab_size + 1],
            "bias_qtype": "F32",
            "meta_json_key": {"aux_ctc_blank_id": vocab_size},
            "attachment_point": "Final encoder layer output (post enc.final_norm), decoder BPE vocab",
        },
    }


def run_selftest() -> None:
    """Deterministic self-test for FWHT-64, FITQ4 codec, and .q4aud repack."""
    # 1. FWHT-64 involution
    x = [math.sin(i * 0.37) * 1.5 + (7.0 if i == 11 else 0.0) for i in range(64)]
    h = fwht64_block_py(x)
    rec = fwht64_block_py(h)
    max_inv = max(abs(a - b) for a, b in zip(x, rec))
    assert max_inv < 1e-6, f"FWHT-64 involution failed: {max_inv}"

    # 2. Quantize/dequantize odd shape (3 x 97) on broadband Gaussian weights
    rng = random.Random(42)
    n_rows, k_cols = 3, 97
    mat = [rng.gauss(0.0, 0.25) for _ in range(n_rows * k_cols)]
    raw = quantize_fitq4_fwht64_rows(mat, n_rows, k_cols)
    assert len(raw) == n_rows * 2 * FITQ4_BLOCK_BYTES
    dq = dequantize_fitq4_fwht64_rows(raw, n_rows, k_cols)
    dq_flat = dq.reshape(-1).tolist() if np is not None else dq
    sig_e = sum(a * a for a in mat)
    err_e = sum((a - b) ** 2 for a, b in zip(mat, dq_flat))
    sqnr_db = 10.0 * math.log10(sig_e / max(err_e, 1e-20))
    assert sqnr_db > 19.0, f"FITQ4 SQNR too low: {sqnr_db:.2f} dB"

    # 3. Synthetic Q4AU repack + SHA-256 verification
    with tempfile.TemporaryDirectory() as td:
        p_in = os.path.join(td, "in.q4aud")
        p_out = os.path.join(td, "out.q4aud")
        meta = json.dumps({"arch": "cohere_asr_v2", "vocab_size": 16, "enc_dim": 64}).encode("utf-8")
        w_f32 = struct.pack(f"<{16 * 64}f", *[rng.gauss(0.0, 0.25) for _ in range(16 * 64)])
        meta_off = Q4_AUD_HEADER_BYTES
        tbl_off = align64(meta_off + len(meta))
        data_off = align64(tbl_off + Q4_AUD_TENSOR_ENTRY_BYTES)
        total = align64(data_off + len(w_f32))
        body = bytearray(total - Q4_AUD_HEADER_BYTES)
        body[meta_off - Q4_AUD_HEADER_BYTES : meta_off - Q4_AUD_HEADER_BYTES + len(meta)] = meta
        struct.pack_into(
            Q4_AUD_TENSOR_FMT,
            body,
            tbl_off - Q4_AUD_HEADER_BYTES,
            b"enc.L0.attn.q.w",
            Q4_AUD_QT_F32,
            2,
            16,
            64,
            0,
            0,
            data_off,
            len(w_f32),
            b"\x00" * 24,
        )
        body[data_off - Q4_AUD_HEADER_BYTES : data_off - Q4_AUD_HEADER_BYTES + len(w_f32)] = w_f32
        digest = hashlib.sha256(body).digest()
        hdr = struct.pack(
            Q4_AUD_HEADER_FMT,
            Q4_AUD_MAGIC,
            Q4_AUD_VERSION,
            3,
            Q4_AUD_FLAG_HAS_SHA256,
            1,
            16000,
            128,
            512,
            160,
            0,
            meta_off,
            len(meta),
            0,
            0,
            tbl_off,
            digest,
            b"\x00" * 16,
        )
        with open(p_in, "wb") as fp:
            fp.write(hdr)
            fp.write(body)

        stats = repack_q4aud_to_fitq4(p_in, p_out, quantize_embed=False, verify_input_sha256=True)
        assert stats["repacked_tensors"] == 1
        assert stats["saved_bytes"] > 0
        _, _, _, out_t = read_q4aud_index(p_out, verify_sha256=True)
        assert out_t[0].qtype == Q4_AUD_QT_FITQ4_FWHT64
        info = inspect_aux_ctc(p_out)
        assert info["aux_ctc_present"] is False
        assert info["qtype_counts"]["FITQ4_FWHT64"] == 1

    print(f"pack_cohere_fitq4 selftest OK (inv={max_inv:.2e}, sqnr={sqnr_db:.2f} dB)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cohere Transcribe 2.0 Q4_AUD_QT_FITQ4_FWHT64 packer & inspector")
    ap.add_argument("--repack-q4aud", metavar="IN_Q4AUD", help="Input Q4AU v1 file to repack into FITQ4_FWHT64")
    ap.add_argument("--out", metavar="OUT_Q4AUD", help="Output repacked Q4AU v1 path")
    ap.add_argument("--quantize-embed", action="store_true", help="Also quantize dec.embed/dec.lm_head to FITQ4_FWHT64")
    ap.add_argument("--no-verify-input", action="store_true", help="Skip SHA-256 verification on input pack")
    ap.add_argument("--inspect-aux-ctc", metavar="IN_Q4AUD", help="Inspect Q4AU qtypes & aux_ctc readiness")
    ap.add_argument("--selftest", action="store_true", help="Run built-in codec & container self-tests")
    args = ap.parse_args(argv)

    if args.selftest:
        run_selftest()
        return 0
    if args.inspect_aux_ctc:
        info = inspect_aux_ctc(args.inspect_aux_ctc)
        print(json.dumps(info, indent=2))
        return 0
    if args.repack_q4aud:
        if not args.out:
            ap.error("--out is required with --repack-q4aud")
        stats = repack_q4aud_to_fitq4(
            args.repack_q4aud,
            args.out,
            quantize_embed=args.quantize_embed,
            verify_input_sha256=not args.no_verify_input,
        )
        print(json.dumps(stats, indent=2))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
