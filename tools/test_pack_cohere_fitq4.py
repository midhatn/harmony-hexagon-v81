#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/pack_cohere_fitq4.py (Q4_AUD_QT_FITQ4_FWHT64 codec & Q4AU repack)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack_cohere_fitq4 as pf


def _write_synthetic_q4aud(path: str, tensors_spec) -> None:
    meta = json.dumps({"arch": "cohere_asr_v2", "vocab_size": 16, "enc_dim": 64}).encode("utf-8")
    off = pf.Q4_AUD_HEADER_BYTES
    meta_off = off
    off = pf.align64(off + len(meta))
    tbl_off = off
    off = pf.align64(off + len(tensors_spec) * pf.Q4_AUD_TENSOR_ENTRY_BYTES)

    placed = []
    for name, qtype, dims, raw in tensors_spec:
        off = pf.align64(off)
        placed.append((name, qtype, dims, off, raw))
        off += len(raw)
    total = pf.align64(off)

    body = bytearray(total - pf.Q4_AUD_HEADER_BYTES)
    body[meta_off - pf.Q4_AUD_HEADER_BYTES : meta_off - pf.Q4_AUD_HEADER_BYTES + len(meta)] = meta
    for i, (name, qtype, dims, data_off, raw) in enumerate(placed):
        d4 = list(dims) + [0] * (4 - len(dims))
        struct.pack_into(
            pf.Q4_AUD_TENSOR_FMT,
            body,
            (tbl_off - pf.Q4_AUD_HEADER_BYTES) + i * pf.Q4_AUD_TENSOR_ENTRY_BYTES,
            name.encode("utf-8")[:63],
            qtype,
            len(dims),
            d4[0],
            d4[1],
            d4[2],
            d4[3],
            data_off,
            len(raw),
            b"\x00" * 24,
        )
        body[data_off - pf.Q4_AUD_HEADER_BYTES : data_off - pf.Q4_AUD_HEADER_BYTES + len(raw)] = raw

    digest = hashlib.sha256(body).digest()
    hdr = struct.pack(
        pf.Q4_AUD_HEADER_FMT,
        pf.Q4_AUD_MAGIC,
        pf.Q4_AUD_VERSION,
        3,
        pf.Q4_AUD_FLAG_HAS_SHA256,
        len(placed),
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
    with open(path, "wb") as fp:
        fp.write(hdr)
        fp.write(body)


class TestPackCohereFitq4(unittest.TestCase):
    def test_fwht64_involution_and_inner_product(self) -> None:
        x = [math.sin((i * 13 + 1) * 0.21) * 1.4 + (8.0 if i == 5 else 0.0) for i in range(64)]
        y = [math.cos((i * 7 + 3) * 0.19) * 1.1 for i in range(64)]
        hx = pf.fwht64_block_py(x)
        hy = pf.fwht64_block_py(y)
        rec = pf.fwht64_block_py(hx)
        self.assertLess(max(abs(a - b) for a, b in zip(x, rec)), 1e-6)
        dot_sp = sum(a * b for a, b in zip(x, y))
        dot_hd = sum(a * b for a, b in zip(hx, hy))
        self.assertLess(abs(dot_sp - dot_hd), 1e-5)

    def test_fitq4_numpy_stdlib_byte_exact_parity(self) -> None:
        n_rows, k_cols = 5, 97
        mat = [math.sin((i * 23 + 7) * 0.17) * 0.75 + (3.5 if i % 64 == 9 else 0.0) for i in range(n_rows * k_cols)]
        raw_fast = pf.quantize_fitq4_fwht64_rows(mat, n_rows, k_cols)
        dq_fast = pf.dequantize_fitq4_fwht64_rows(raw_fast, n_rows, k_cols)

        saved_np = pf.np
        try:
            pf.np = None
            raw_py = pf.quantize_fitq4_fwht64_rows(mat, n_rows, k_cols)
            dq_py = pf.dequantize_fitq4_fwht64_rows(raw_py, n_rows, k_cols)
        finally:
            pf.np = saved_np

        self.assertEqual(raw_fast, raw_py)
        dq_fast_flat = dq_fast.reshape(-1).tolist() if saved_np is not None else dq_fast
        self.assertLess(max(abs(a - b) for a, b in zip(dq_fast_flat, dq_py)), 1e-5)

    def test_nonfinite_and_zero_blocks_fail_closed(self) -> None:
        zeros = [0.0] * 64
        zraw = pf.quantize_fitq4_fwht64_rows(zeros, 1, 64)
        zdq = pf.dequantize_fitq4_fwht64_rows(zraw, 1, 64)
        zdq_flat = zdq.reshape(-1).tolist() if pf.np is not None else zdq
        self.assertTrue(all(v == 0.0 for v in zdq_flat))

        nans = [float("nan"), float("inf"), float("-inf")] + [0.25] * 61
        nraw = pf.quantize_fitq4_fwht64_rows(nans, 1, 64)
        ndq = pf.dequantize_fitq4_fwht64_rows(nraw, 1, 64)
        ndq_flat = ndq.reshape(-1).tolist() if pf.np is not None else ndq
        self.assertTrue(all(math.isfinite(v) for v in ndq_flat))

        # Corrupted FP16 NaN scale byte in block header must decode to exact 0.0
        bad_blk = struct.pack("<H", 0x7E00) + bytes([0xA5] * 32)
        bdq = pf.dequantize_fitq4_fwht64_rows(bad_blk, 1, 64)
        bdq_flat = bdq.reshape(-1).tolist() if pf.np is not None else bdq
        self.assertTrue(all(v == 0.0 for v in bdq_flat))

    def test_repack_q4aud_keeps_embed_and_verifies_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_in = os.path.join(td, "in.q4aud")
            p_out = os.path.join(td, "out.q4aud")
            rng = random.Random(1337)
            w_lin = struct.pack(f"<{32 * 64}f", *[rng.gauss(0.0, 0.25) for _ in range(32 * 64)])
            w_pw3d = struct.pack(f"<{32 * 64}f", *[rng.gauss(0.0, 0.25) for _ in range(32 * 64)])
            w_emb = struct.pack(f"<{16 * 64}f", *[rng.gauss(0.0, 0.25) for _ in range(16 * 64)])
            w_dw = struct.pack(f"<{64 * 9}f", *[0.1 for _ in range(64 * 9)])
            w_norm = struct.pack("<64f", *[1.0 for _ in range(64)])
            _write_synthetic_q4aud(
                p_in,
                [
                    ("enc.L0.attn.q.w", pf.Q4_AUD_QT_F32, (32, 64), w_lin),
                    ("enc.L0.conv_pw1.w", pf.Q4_AUD_QT_F32, (32, 64, 1), w_pw3d),
                    ("enc.L0.conv_dw.w", pf.Q4_AUD_QT_F32, (64, 9), w_dw),
                    ("enc.L0.norm_attn", pf.Q4_AUD_QT_F32, (64,), w_norm),
                    ("dec.embed", pf.Q4_AUD_QT_F32, (16, 64), w_emb),
                ],
            )
            stats = pf.repack_q4aud_to_fitq4(p_in, p_out, quantize_embed=False, verify_input_sha256=True)
            self.assertEqual(stats["repacked_tensors"], 2)
            self.assertGreater(stats["saved_bytes"], 0)
            self.assertGreater(stats["min_sqnr_db"], 18.0)

            _, meta_b, _, ts = pf.read_q4aud_index(p_out, verify_sha256=True)
            by_name = {t.name: t for t in ts}
            self.assertEqual(by_name["enc.L0.attn.q.w"].qtype, pf.Q4_AUD_QT_FITQ4_FWHT64)
            self.assertEqual(by_name["enc.L0.conv_pw1.w"].qtype, pf.Q4_AUD_QT_FITQ4_FWHT64)
            self.assertEqual(by_name["enc.L0.conv_pw1.w"].n_dims, 2)
            self.assertEqual(by_name["enc.L0.conv_pw1.w"].dims[:2], (32, 64))
            self.assertEqual(by_name["enc.L0.conv_dw.w"].qtype, pf.Q4_AUD_QT_F32)
            self.assertEqual(by_name["enc.L0.norm_attn"].qtype, pf.Q4_AUD_QT_F32)
            self.assertEqual(by_name["dec.embed"].qtype, pf.Q4_AUD_QT_F32)
            self.assertEqual(json.loads(meta_b.decode("utf-8"))["quant"], "fitq4_fwht64_embq8")

            # Tamper 1 payload byte -> fail-closed SHA-256 error
            with open(p_out, "rb") as fp:
                raw = bytearray(fp.read())
            raw[-17] ^= 0xFF
            p_bad = os.path.join(td, "tampered.q4aud")
            with open(p_bad, "wb") as fp:
                fp.write(raw)
            with self.assertRaises(ValueError):
                pf.read_q4aud_index(p_bad, verify_sha256=True)

            info = pf.inspect_aux_ctc(p_out)
            self.assertFalse(info["aux_ctc_present"])
            self.assertEqual(info["required_full_vocab_ctc_spec"]["weight_shape"], [17, 64])

    def test_selftest_entrypoint(self) -> None:
        self.assertEqual(pf.main(["--selftest"]), 0)


if __name__ == "__main__":
    unittest.main()
