#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
test_q4rm_int8row_adapter.py — Fast unit tests verifying exact 0-ULP 2-plane
`int8row` `embed_tokens` decode in `tools/hf_intelligence_eval/q4rm_q4e2_adapter.py`
matching V7 FITQ 2.0 `.q4rm` packing (`hw_quant/v7/pack_v7_fitq2_q4rm.py`) and
on-device runtime decoding (`src/engram_ufs.c`).
"""
from __future__ import annotations

import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import q4rm_q4e2_adapter as adapter  # noqa: E402

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

Q4_MAGIC_RM = 0x4D523451
Q4_FORMAT_VERSION = 0x00010000
Q4_HEADER_BYTES = 4096
Q4_ALIGN_VEC = 128
Q4_ALIGN_PAGE = 4096
Q4_LAYER_GLOBAL = 0xFFFF
Q4_TID_TOKEN_EMBD = 1
Q4_TFLAG_PAGE_ALIGNED = 1 << 4
Q4_TFLAG_ODIRECT_STREAM = 1 << 5
Q4_MHINT_EMBD_ODIRECT = 2


def _align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    # Round-to-nearest-even to BF16
    l_bit = (u32 >> np.uint32(16)) & np.uint32(1)
    return ((u32 + np.uint32(0x7FFF) + l_bit) >> np.uint32(16)).astype("<u2")


def _write_minimal_q4rm_with_tensor(
    path: Path,
    *,
    raw_blob: bytes,
    dims: tuple[int, int, int, int],
    plane_off: tuple[int, int, int, int, int, int],
    plane_size: tuple[int, int, int, int, int, int],
    qtype: int,
    layout_mode: int,
    n_planes: int,
    scale_dtype: int,
    scale_exp_bias: int = 0,
    lid: int = Q4_LAYER_GLOBAL,
    tid: int = Q4_TID_TOKEN_EMBD,
    flags: int = Q4_TFLAG_PAGE_ALIGNED | Q4_TFLAG_ODIRECT_STREAM,
    override_byte_size: int | None = None,
) -> Path:
    t_dir_off = Q4_HEADER_BYTES
    data_off = _align_up(t_dir_off + 128, Q4_ALIGN_PAGE)
    total_size = data_off + len(raw_blob)

    hdr = bytearray(Q4_HEADER_BYTES)
    struct.pack_into(
        "<4IQII",
        hdr,
        0,
        Q4_MAGIC_RM,
        Q4_FORMAT_VERSION,
        Q4_HEADER_BYTES,
        1 << 2,  # Q4_MODEL_FLAG_HAS_TOKEN_EMBD
        total_size,
        0,
        adapter.Q4_LAYOUT_ROW_MAJOR,
    )
    struct.pack_into("<5I", hdr, 32, 40, 0, dims[0], dims[1], 256)
    struct.pack_into("<4Q", hdr, 192, t_dir_off, 1, 0, 0)

    tdesc = struct.pack(
        adapter.TENSOR_DESC_FMT,
        data_off,
        len(raw_blob) if override_byte_size is None else override_byte_size,
        dims[0], dims[1], dims[2], dims[3],
        plane_off[0], plane_off[1], plane_off[2], plane_off[3], plane_off[4], plane_off[5],
        plane_size[0], plane_size[1], plane_size[2], plane_size[3], plane_size[4], plane_size[5],
        flags,
        0,  # fwht_seed
        0,  # crc32
        Q4_MHINT_EMBD_ODIRECT,
        tid,
        lid,
        qtype,
        0,  # fwht_block_size
        layout_mode,
        2,  # n_dims
        n_planes,
        scale_dtype,
        dims[0],  # group_size
        scale_exp_bias,
        0,  # swizzle_id
        b"\x00" * 14,
    )
    assert len(tdesc) == 128

    with path.open("wb") as f:
        f.write(hdr)
        f.write(tdesc)
        if data_off > Q4_HEADER_BYTES + 128:
            f.write(b"\x00" * (data_off - Q4_HEADER_BYTES - 128))
        f.write(raw_blob)
    return path


def _pack_two_plane_int8row(
    u8: np.ndarray,
    scales_f32: np.ndarray,
    *,
    scale_dtype: int = adapter.Q4_SCALE_FP16,
) -> tuple[bytes, tuple[int, int, int, int, int, int], tuple[int, int, int, int, int, int], np.ndarray]:
    """Pack uint8 [V, D] (representing u8 - 128) + per-row scales into Harmony 2-plane int8row bytes."""
    i8_bytes = np.ascontiguousarray(u8 ^ np.uint8(0x80), dtype=np.uint8).tobytes()
    if scale_dtype == adapter.Q4_SCALE_FP16:
        sc_f16 = np.ascontiguousarray(scales_f32, dtype="<f2")
        sc_bytes = sc_f16.tobytes()
        eff_scales = sc_f16.astype(np.float32)
    elif scale_dtype == adapter.Q4_SCALE_FP32:
        sc_f32 = np.ascontiguousarray(scales_f32, dtype="<f4")
        sc_bytes = sc_f32.tobytes()
        eff_scales = sc_f32.copy()
    elif scale_dtype == adapter.Q4_SCALE_BF16:
        sc_bf16 = _f32_to_bf16_u16(scales_f32)
        sc_bytes = sc_bf16.tobytes()
        eff_scales = (sc_bf16.astype(np.uint32) << np.uint32(16)).view("<f4")
    else:
        raise ValueError(f"Unsupported test scale_dtype={scale_dtype}")

    p0_sz = len(i8_bytes)
    p1_off = _align_up(p0_sz, Q4_ALIGN_VEC)
    p1_sz = len(sc_bytes)
    tot_b = _align_up(p1_off + p1_sz, Q4_ALIGN_PAGE)
    buf = bytearray(tot_b)
    buf[0:p0_sz] = i8_bytes
    buf[p1_off : p1_off + p1_sz] = sc_bytes
    plane_off = (0, p1_off, 0, 0, 0, 0)
    plane_size = (p0_sz, p1_sz, 0, 0, 0, 0)
    ref = ((u8.astype(np.int16) - 128).astype(np.float32) * eff_scales[:, None]).astype(np.float32)
    return bytes(buf), plane_off, plane_size, ref


class TestQ4RMTwoPlaneInt8RowAdapter(unittest.TestCase):
    """Exact 0-ULP round-trip and fail-closed tests for 2-plane int8row embed_tokens decode."""

    def test_01_fp16_exact_0ulp_all_256_codes_and_high_cosine(self) -> None:
        rng = np.random.default_rng(20261226)
        v_rows, d_cols = 64, 256
        # Include exact 0..255 sweep in row 0 to verify -128..+127 bit-flip parity
        u8 = rng.integers(0, 256, size=(v_rows, d_cols), dtype=np.uint8)
        u8[0, :] = np.arange(256, dtype=np.uint8)
        scales = rng.uniform(1e-3, 0.25, size=(v_rows,)).astype(np.float32)

        blob, poff, psize, ref = _pack_two_plane_int8row(u8, scales, scale_dtype=adapter.Q4_SCALE_FP16)
        with tempfile.TemporaryDirectory() as td:
            qpath = _write_minimal_q4rm_with_tensor(
                Path(td) / "v7_embed_fp16.q4rm",
                raw_blob=blob,
                dims=(d_cols, v_rows, 0, 0),
                plane_off=poff,
                plane_size=psize,
                qtype=adapter.Q4_QT_HVX_Q8_G64,
                layout_mode=adapter.Q4_LAYOUT_ROW_MAJOR,
                n_planes=2,
                scale_dtype=adapter.Q4_SCALE_FP16,
            )
            with adapter.Q4RMReader(qpath) as reader:
                got = reader.dequant_tensor(Q4_LAYER_GLOBAL, Q4_TID_TOKEN_EMBD)

            self.assertEqual(got.dtype, np.float32)
            self.assertEqual(got.shape, (v_rows, d_cols))
            np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
            self.assertEqual(float(np.max(np.abs(got - ref))), 0.0)

        # Quantize realistic Gaussian embeddings -> int8row -> decode -> verify cos > 0.9999
        w_fp32 = rng.standard_normal((128, 2048)).astype(np.float32) * 0.03
        amax = np.maximum(np.max(np.abs(w_fp32), axis=1), 1e-8)
        row_sc = (amax / 127.0).astype(np.float16).astype(np.float32)
        q_s8 = np.clip(np.rint(w_fp32 / row_sc[:, None]), -127, 127).astype(np.int8)
        u8_quant = (q_s8.view(np.uint8) ^ np.uint8(0x80))
        blob2, poff2, psize2, ref2 = _pack_two_plane_int8row(u8_quant, row_sc, scale_dtype=adapter.Q4_SCALE_FP16)
        with tempfile.TemporaryDirectory() as td:
            qpath = _write_minimal_q4rm_with_tensor(
                Path(td) / "v7_embed_gauss.q4rm",
                raw_blob=blob2,
                dims=(2048, 128, 0, 0),
                plane_off=poff2,
                plane_size=psize2,
                qtype=adapter.Q4_QT_HVX_Q8_G64,
                layout_mode=adapter.Q4_LAYOUT_ROW_MAJOR,
                n_planes=2,
                scale_dtype=adapter.Q4_SCALE_FP16,
            )
            with adapter.Q4RMReader(qpath) as reader:
                got2 = reader.dequant_tensor(Q4_LAYER_GLOBAL, Q4_TID_TOKEN_EMBD)

            np.testing.assert_array_equal(got2.view(np.uint32), ref2.view(np.uint32))
            cos = float(np.sum(got2 * w_fp32) / (np.linalg.norm(got2) * np.linalg.norm(w_fp32)))
            self.assertGreater(cos, 0.9999, f"Expected int8row cosine > 0.9999, got {cos:.6f}")

    def test_02_fp32_bf16_q8_0_and_scale_exp_bias(self) -> None:
        rng = np.random.default_rng(77)
        v_rows, d_cols = 32, 128
        u8 = rng.integers(0, 256, size=(v_rows, d_cols), dtype=np.uint8)
        scales = rng.uniform(0.01, 0.5, size=(v_rows,)).astype(np.float32)

        for qtype, sdtype, seb in (
            (adapter.Q4_QT_HVX_Q8_G64, adapter.Q4_SCALE_FP32, 0),
            (adapter.Q4_QT_HVX_Q8_G64, adapter.Q4_SCALE_BF16, 0),
            (adapter.Q4_QT_Q8_0, adapter.Q4_SCALE_FP16, 7),
            (adapter.Q4_QT_Q8_0, adapter.Q4_SCALE_FP32, -3),
        ):
            blob, poff, psize, ref = _pack_two_plane_int8row(u8, scales, scale_dtype=sdtype)
            if seb != 0:
                ref = (ref * np.float32(math.ldexp(1.0, -seb))).astype(np.float32)
            with tempfile.TemporaryDirectory() as td:
                qpath = _write_minimal_q4rm_with_tensor(
                    Path(td) / f"embed_{qtype}_{sdtype}_{seb}.q4rm",
                    raw_blob=blob,
                    dims=(d_cols, v_rows, 0, 0),
                    plane_off=poff,
                    plane_size=psize,
                    qtype=qtype,
                    layout_mode=adapter.Q4_LAYOUT_ROW_MAJOR,
                    n_planes=2,
                    scale_dtype=sdtype,
                    scale_exp_bias=seb,
                )
                with adapter.Q4RMReader(qpath) as reader:
                    got = reader.dequant_tensor(Q4_LAYER_GLOBAL, Q4_TID_TOKEN_EMBD)

                # Compare bit-exact for seb==0, and exact float32 mult order for seb!=0
                if seb == 0:
                    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
                else:
                    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7)

    def test_03_direct_pack_v7_fitq2_q4rm_case_b_parity(self) -> None:
        """Verify direct parity with hw_quant/v7/pack_v7_fitq2_q4rm.py Case B encoder."""
        v7_dir = REPO_ROOT / "hw_quant" / "v7"
        if str(v7_dir) not in sys.path:
            sys.path.insert(0, str(v7_dir))
        import pack_v7_fitq2_q4rm as p7  # noqa: E402

        rng = np.random.default_rng(42)
        v_rows, d_cols = 17, 256  # non-power-of-two vocab rows to test 128B plane1 alignment
        u8 = rng.integers(0, 256, size=(v_rows, d_cols), dtype=np.uint8)
        sc_f16 = rng.uniform(0.002, 0.1, size=(v_rows,)).astype("<f2")

        class _StubFitq2Reader:
            tensors = {"model.language_model.embed_tokens.weight": {"kind": "int8row", "shape": [v_rows, d_cols]}}

            def read_part_numpy(self, tname: str, part: str) -> np.ndarray:
                assert tname == "model.language_model.embed_tokens.weight"
                if part == "u8":
                    return u8
                if part == "scale":
                    return sc_f16
                raise KeyError(part)

        enc = p7._encode_dense_entry(
            _StubFitq2Reader(),  # type: ignore[arg-type]
            {
                "source": "fitq2",
                "tensor_name": "model.language_model.embed_tokens.weight",
                "layer_id": Q4_LAYER_GLOBAL,
                "tid": Q4_TID_TOKEN_EMBD,
                "transform": "embed",
            },
            source_lookup=None,
        )
        expected = ((u8.astype(np.int16) - 128).astype(np.float32) * sc_f16.astype(np.float32)[:, None]).astype(
            np.float32
        )

        with tempfile.TemporaryDirectory() as td:
            qpath = _write_minimal_q4rm_with_tensor(
                Path(td) / "v7_case_b.q4rm",
                raw_blob=enc["raw"],
                dims=enc["dims"],
                plane_off=tuple(enc["plane_off"]),
                plane_size=tuple(enc["plane_size"]),
                qtype=enc["qtype"],
                layout_mode=enc["layout_mode"],
                n_planes=enc["n_planes"],
                scale_dtype=enc["scale_dtype"],
                flags=enc["flags"],
            )
            with adapter.Q4RMReader(qpath) as reader:
                got = reader.dequant_tensor(Q4_LAYER_GLOBAL, Q4_TID_TOKEN_EMBD)
                if HAS_TORCH:
                    class _DummyBaseCk:
                        path = Path(td)
                        map = {}

                    ck = adapter.Q4RMCheckpoint(_DummyBaseCk(), reader)
                    got_t = ck.get("model.language_model.embed_tokens.weight")
                    self.assertEqual(tuple(got_t.shape), (v_rows, d_cols))
                    np.testing.assert_array_equal(got_t.numpy().view(np.uint32), expected.view(np.uint32))

            np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))

    def test_04_fail_closed_bounds_and_nonfinite_scales(self) -> None:
        v_rows, d_cols = 8, 64
        u8 = np.full((v_rows, d_cols), 129, dtype=np.uint8)
        scales = np.ones((v_rows,), dtype=np.float32)
        blob, poff, psize, _ = _pack_two_plane_int8row(u8, scales, scale_dtype=adapter.Q4_SCALE_FP16)

        bad_scales_nan = scales.copy()
        bad_scales_nan[3] = np.nan
        blob_nan, poff_nan, psize_nan, _ = _pack_two_plane_int8row(
            u8, bad_scales_nan, scale_dtype=adapter.Q4_SCALE_FP16
        )

        bad_scales_inf = scales.copy()
        bad_scales_inf[5] = np.inf
        blob_inf, poff_inf, psize_inf, _ = _pack_two_plane_int8row(
            u8, bad_scales_inf, scale_dtype=adapter.Q4_SCALE_FP32
        )

        cases = [
            ("trunc_p0", blob, poff, (psize[0] - 1, psize[1], 0, 0, 0, 0), adapter.Q4_SCALE_FP16),
            ("trunc_p1", blob, poff, (psize[0], psize[1] - 2, 0, 0, 0, 0), adapter.Q4_SCALE_FP16),
            ("oob_p1_off", blob, (0, len(blob) - 4, 0, 0, 0, 0), psize, adapter.Q4_SCALE_FP16),
            ("bad_sdtype", blob, poff, psize, 3),  # E8M0 unsupported for int8row
            ("nan_scale", blob_nan, poff_nan, psize_nan, adapter.Q4_SCALE_FP16),
            ("inf_scale", blob_inf, poff_inf, psize_inf, adapter.Q4_SCALE_FP32),
        ]
        with tempfile.TemporaryDirectory() as td:
            for tag, b, po, ps, sd in cases:
                qpath = _write_minimal_q4rm_with_tensor(
                    Path(td) / f"bad_{tag}.q4rm",
                    raw_blob=b,
                    dims=(d_cols, v_rows, 0, 0),
                    plane_off=po,
                    plane_size=ps,
                    qtype=adapter.Q4_QT_HVX_Q8_G64,
                    layout_mode=adapter.Q4_LAYOUT_ROW_MAJOR,
                    n_planes=2,
                    scale_dtype=sd,
                )
                with adapter.Q4RMReader(qpath) as reader:
                    with self.assertRaises(RuntimeError, msg=f"Expected fail-closed error for {tag}"):
                        reader.dequant_tensor(Q4_LAYER_GLOBAL, Q4_TID_TOKEN_EMBD)


if __name__ == "__main__":
    unittest.main()
