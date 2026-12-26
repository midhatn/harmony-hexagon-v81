#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_flux2_klein_v8.py — Unit & ABI Parity Tests for Harmony V8
`Q4_HMX_CROTON_V2` (`pack_hmx_crouton_v2.py`) and `FLUX.2-klein-4B`
Universal 8 GB / 16 GB Packer (`pack_flux2_klein_v8.py`).

NOTE (Rule #1): Synthetic tensors here verify ABI layout, bit-exact croton
bijection, CRC32/SHA-256 tamper rejection, and budget accounting ONLY — never
silicon wall-clock speed or real checkpoint visual quality.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import pack_hmx_crouton_v2 as cv2  # noqa: E402

try:
    import pack_flux2_klein_v8 as f2v8  # noqa: E402
    _HAS_F2V8 = True
except ImportError:
    f2v8 = None  # type: ignore[assignment]
    _HAS_F2V8 = False


class TestCroutonV2ABIAndMath(unittest.TestCase):
    """Cross-verify Python Q4C2 constants against C header include/q4_hmx_crouton_v2.h."""

    def test_c_header_constants_match_python(self) -> None:
        hdr_path = REPO_ROOT / "include" / "q4_hmx_crouton_v2.h"
        self.assertTrue(hdr_path.is_file(), f"Missing {hdr_path}")
        txt = hdr_path.read_text(encoding="utf-8")

        def _macro_int(name: str) -> int:
            m = re.search(rf"#\s*define\s+{re.escape(name)}\s+(0x[0-9A-Fa-f]+|\d+)u?", txt)
            self.assertIsNotNone(m, f"Macro {name} not found in {hdr_path}")
            assert m is not None
            return int(m.group(1), 0)

        self.assertEqual(_macro_int("Q4_HMX_CV2_MAGIC"), cv2.Q4_HMX_CV2_MAGIC)
        self.assertEqual(_macro_int("Q4_HMX_CV2_VERSION"), cv2.Q4_HMX_CV2_VERSION)
        self.assertEqual(_macro_int("Q4_HMX_CV2_HDR_BYTES"), cv2.Q4_HMX_CV2_HDR_BYTES)
        self.assertEqual(_macro_int("Q4_LAYOUT_HMX_CROTON_V2"), cv2.Q4_LAYOUT_HMX_CROTON_V2)
        self.assertEqual(_macro_int("Q4_SWZ_HMX_CROTON_V2_S8"), cv2.Q4_SWZ_HMX_CROTON_V2_S8)
        self.assertEqual(_macro_int("Q4_SWZ_HMX_CROTON_V2_W4"), cv2.Q4_SWZ_HMX_CROTON_V2_W4)
        self.assertEqual(_macro_int("Q4_SWZ_HMX_CROTON_V2_S8_ETN2"), cv2.Q4_SWZ_HMX_CROTON_V2_S8_ETN2)
        self.assertEqual(_macro_int("Q4_SWZ_HMX_CROTON_V2_W4_ETN2"), cv2.Q4_SWZ_HMX_CROTON_V2_W4_ETN2)
        self.assertEqual(_macro_int("Q4_HMX_CV2_CROT_32X64_BYTES"), cv2.Q4_HMX_CV2_CROT_32X64_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_CROT_64X64_BYTES"), cv2.Q4_HMX_CV2_CROT_64X64_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_W4_64X64_BYTES"), cv2.Q4_HMX_CV2_W4_64X64_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_BIAS_HILO_BYTES"), cv2.Q4_HMX_CV2_BIAS_HILO_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_SCEFF_BYTES"), cv2.Q4_HMX_CV2_SCEFF_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_STATS_BYTES"), cv2.Q4_HMX_CV2_STATS_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_W4_META_BYTES"), cv2.Q4_HMX_CV2_W4_META_BYTES)

    def test_32x64_croton_bijection_and_exact_index(self) -> None:
        rng = np.random.default_rng(101)
        tile = rng.integers(-127, 128, size=(32, 64), dtype=np.int8)
        crot, sw, l1 = cv2.pack_wgt_32x64_s8_croton(tile)
        self.assertEqual(crot.shape, (2048,))
        # Verify exact scalar formula dst[(k>>2)*128 + c*4 + (k&3)] == src[c, k]
        for c in range(32):
            for k in range(64):
                idx = ((k >> 2) << 7) + (c << 2) + (k & 3)
                self.assertEqual(int(crot[idx]), int(tile[c, k]))
        back = cv2.unpack_wgt_32x64_s8_croton(crot)
        np.testing.assert_array_equal(back, tile)
        np.testing.assert_array_equal(sw, tile.astype(np.int32).sum(axis=1))
        np.testing.assert_array_equal(l1, np.abs(tile.astype(np.int32)).sum(axis=1).astype(np.uint32))

    def test_w4_compact_meta_full_range_roundtrip(self) -> None:
        p_vals = np.array([0, 1, 2, 0, 1, 2, 0, 2], dtype=np.uint32)
        sw_vals = np.array([-960, -959, -1, 0, 1, 511, 959, 960], dtype=np.int32)
        packed = cv2.pack_w4_meta_u16(p_vals, sw_vals)
        p_out, sw_out = cv2.unpack_w4_meta_u16(packed)
        np.testing.assert_array_equal(p_out, p_vals)
        np.testing.assert_array_equal(sw_out, sw_vals)

        # Verify p_shift stays within [0..2] for worst-case W4 G64 l1_w = 64 * 15 = 960
        max_l1 = np.array([0, 1, 255, 256, 512, 960], dtype=np.uint32)
        ps = cv2.calc_p_shift_vec(max_l1)
        self.assertLessEqual(int(np.max(ps)), 2)

    def test_bias_hilo_exact_bit_formula(self) -> None:
        rng = np.random.default_rng(202)
        sw = rng.integers(-4096, 4097, size=32, dtype=np.int32)
        l1 = rng.integers(0, 127 * 512, size=32, dtype=np.uint32)
        sr = rng.uniform(1e-4, 0.25, size=32).astype(np.float32)
        bias_128, sc_eff, p = cv2.compute_hmx_bias_hilo_half(sw, l1, sr, 1.0)
        self.assertEqual(bias_128.shape, (128,))
        for c in range(32):
            pc = int(p[c])
            self.assertEqual(int(bias_128[c]), (16 - pc) << 10)
            self.assertEqual(int(bias_128[64 + c]), (24 - pc) << 10)
            exp_ib = (((32768 << pc) + ((1 << pc) >> 1) - (int(sw[c]) << 7)) & 0xFFFFFFFF)
            self.assertEqual(int(bias_128[32 + c]), exp_ib)
            self.assertEqual(int(bias_128[96 + c]), exp_ib)
            self.assertAlmostEqual(float(sc_eff[c]), float(sr[c]) * math.ldexp(1.0, pc), places=6)

    def test_s8_chained_s8_g64_w4_svd_roundtrip_and_tamper(self) -> None:
        rng = np.random.default_rng(303)
        n, k = 128, 512
        w = rng.normal(0.0, 1.0 / math.sqrt(k), size=(n, k)).astype(np.float32)

        # 1. S8_CHAINED (direct + FWHT64 + offline FP8 conversion)
        b_s8, cos_s8, sqnr_s8 = cv2.pack_crouton_v2_s8_chained(w, k_tile=256, fwht64=True)
        h_s8 = cv2.verify_crouton_v2_blob(b_s8)
        self.assertEqual(h_s8["fmt"], cv2.Q4_HMX_CV2_FMT_S8_CHAINED)
        self.assertGreater(cos_s8, 0.9999)
        self.assertGreater(sqnr_s8, 40.0)

        # Offline FP8_E4M3 -> S8_CHAINED conversion
        fp8_u8 = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
        fp8_sc = rng.uniform(1e-4, 0.05, size=(n,)).astype(np.float32)
        b_fp8, _, _ = cv2.pack_crouton_v2_s8_chained(
            w, k_tile=512, from_fp8_u8=fp8_u8, fp8_row_scales=fp8_sc
        )
        h_fp8 = cv2.verify_crouton_v2_blob(b_fp8)
        self.assertTrue((h_fp8["flags"] & cv2.Q4_HMX_CV2_FLAG_FROM_FP8) != 0)
        dq_fp8 = cv2.dequant_crouton_v2_blob(b_fp8)
        expected_fp8 = cv2._FP8_TO_S8_LUT[fp8_u8].astype(np.float32) * (fp8_sc[:, None] * np.float32(448.0 / 127.0))
        np.testing.assert_allclose(dq_fp8, expected_fp8, rtol=1e-6, atol=1e-6)

        # 2. S8_G64
        b_g64, cos_g64, sqnr_g64 = cv2.pack_crouton_v2_s8_g64(w, fwht64=True)
        cv2.verify_crouton_v2_blob(b_g64)
        self.assertGreater(cos_g64, 0.9999)
        self.assertGreater(sqnr_g64, 42.0)

        # 3. W4_G64_CROT + SVD-r32 (both FP16 & BF16 SVD)
        u_lr = rng.normal(0.0, 0.3, size=(n, 16)).astype(np.float32)
        v_lr = rng.normal(0.0, 0.3, size=(16, k)).astype(np.float32)
        w_spiky = w + u_lr @ v_lr
        b_w4_no, cos_no, sqnr_no = cv2.pack_crouton_v2_w4_g64_svd(w_spiky, svd_rank=0)
        b_w4_r32, cos_r32, sqnr_r32 = cv2.pack_crouton_v2_w4_g64_svd(w_spiky, svd_rank=32, svd_qtype=cv2.Q4_QT_F16)
        b_w4_bf16, cos_bf, _ = cv2.pack_crouton_v2_w4_g64_svd(w_spiky, svd_rank=32, svd_qtype=cv2.Q4_QT_BF16, fwht64=True)
        cv2.verify_crouton_v2_blob(b_w4_no)
        cv2.verify_crouton_v2_blob(b_w4_r32)
        cv2.verify_crouton_v2_blob(b_w4_bf16)
        self.assertGreater(sqnr_r32, sqnr_no + 2.0)
        self.assertGreater(cos_r32, 0.995)
        self.assertGreater(cos_bf, 0.995)

        # Compact W4_G64_CROT (no SVD) must be <= 4.6 bpw including header & metadata!
        bpw = (len(b_w4_no) * 8.0) / float(n * k)
        self.assertLessEqual(bpw, 4.65)

        # 4. Fail-closed CRC32 tamper detection
        tampered = bytearray(b_w4_r32)
        tampered[256] ^= 0x01
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(tampered))

        # 5. Fail-closed bad magic / truncated buffer / overlapping sections
        bad_magic = bytearray(b_s8)
        bad_magic[0:4] = b"NOPE"
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(bad_magic))
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(b_s8[:-128])
        ovl = bytearray(b_s8)
        struct.pack_into("<I", ovl, 40, h_s8["wgt_off"])  # bias_off = wgt_off -> overlap!
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(ovl))

        # 6. Fail-closed corrupt exp_lo, blk_wgt_stride, wgt_bytes, sceff_bytes & SVD NaN
        bad_elo = bytearray(b_s8)
        struct.pack_into("<I", bad_elo, h_s8["bias_off"] + 256, 0x1234)
        crc_new = zlib.crc32(memoryview(bad_elo)[cv2.Q4_HMX_CV2_HDR_BYTES:]) & 0xFFFFFFFF
        struct.pack_into("<I", bad_elo, 88, crc_new)
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(bad_elo))

        bad_str = bytearray(b_s8)
        struct.pack_into("<I", bad_str, 92, 128)  # bad blk_wgt_stride
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(bad_str))

        bad_svd = bytearray(b_w4_r32)
        h_r32 = cv2.unpack_cv2_header(b_w4_r32)
        struct.pack_into("<H", bad_svd, h_r32["svd_a_off"], 0x7E00)  # FP16 NaN
        crc_svd = zlib.crc32(memoryview(bad_svd)[cv2.Q4_HMX_CV2_HDR_BYTES:]) & 0xFFFFFFFF
        struct.pack_into("<I", bad_svd, 88, crc_svd)
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(bad_svd))

    def test_etn2_swiglu_interleave_zero_bloat_lossless_repack_and_fail_closed(self) -> None:
        rng = np.random.default_rng(404)
        n_out, k = 256, 512
        w_cat = rng.normal(0.0, 1.0 / math.sqrt(k), size=(2 * n_out, k)).astype(np.float32)
        u_lr = rng.normal(0.0, 0.25, size=(2 * n_out, 8)).astype(np.float32)
        v_lr = rng.normal(0.0, 0.25, size=(8, k)).astype(np.float32)
        w_spiky = w_cat + u_lr @ v_lr

        # 1. Interleave / deinterleave bijection
        w_il = cv2.interleave_etn2_rows(w_cat)
        np.testing.assert_array_equal(cv2.deinterleave_etn2_rows(w_il), w_cat)
        # Verify tile 0 = [gate[0:32], up[0:32]], tile 1 = [gate[32:64], up[32:64]]
        np.testing.assert_array_equal(w_il[0:32], w_cat[0:32])
        np.testing.assert_array_equal(w_il[32:64], w_cat[n_out:n_out + 32])
        np.testing.assert_array_equal(w_il[64:96], w_cat[32:64])
        np.testing.assert_array_equal(w_il[96:128], w_cat[n_out + 32:n_out + 64])

        # 2. +0 B bloat & 0-ULP lossless repack across S8_CHAINED, S8_G64, W4_G64+SVD (FP16 & BF16)
        for name, pack_fn in (
            ("s8_chained", lambda m, **kw: cv2.pack_crouton_v2_s8_chained(m, k_tile=256, fwht64=True, **kw)),
            ("s8_g64", lambda m, **kw: cv2.pack_crouton_v2_s8_g64(m, fwht64=True, **kw)),
            ("w4_svd_f16", lambda m, **kw: cv2.pack_crouton_v2_w4_g64_svd(m, svd_rank=32, svd_qtype=cv2.Q4_QT_F16, **kw)),
            ("w4_svd_bf16", lambda m, **kw: cv2.pack_crouton_v2_w4_g64_svd(m, svd_rank=32, svd_qtype=cv2.Q4_QT_BF16, fwht64=True, **kw)),
        ):
            b_std, _, _ = pack_fn(w_spiky, etn2_swiglu=False)
            b_etn, _, _ = pack_fn(w_spiky, etn2_swiglu=True)
            self.assertEqual(len(b_etn), len(b_std), f"{name}: ETN2 must have +0 B weight bloat")

            b_rep = cv2.repack_crouton_v2_to_etn2(b_std)
            self.assertEqual(len(b_rep), len(b_std), f"{name}: lossless repack must have +0 B bloat")
            h_std = cv2.verify_crouton_v2_blob(b_std)
            h_rep = cv2.verify_crouton_v2_blob(b_rep)
            self.assertTrue((h_rep["flags"] & cv2.Q4_HMX_CV2_FLAG_ETN2_SWIGLU) != 0)
            has_svd = (h_rep["flags"] & cv2.Q4_HMX_CV2_FLAG_HAS_SVD) != 0 and h_rep["svd_rank"] > 0
            if has_svd:
                r = int(h_rep["svd_rank"])
                a_std = np.frombuffer(b_std, dtype=np.uint16, offset=h_std["svd_a_off"], count=2 * n_out * r).reshape(2 * n_out, r)
                a_rep = np.frombuffer(b_rep, dtype=np.uint16, offset=h_rep["svd_a_off"], count=2 * n_out * r).reshape(2 * n_out, r)
                b_std_svd = np.frombuffer(b_std, dtype=np.uint16, offset=h_std["svd_b_off"], count=r * k).reshape(r, k)
                b_rep_svd = np.frombuffer(b_rep, dtype=np.uint16, offset=h_rep["svd_b_off"], count=r * k).reshape(r, k)
                self.assertTrue(
                    np.array_equal(cv2.deinterleave_etn2_rows(a_rep), a_std),
                    f"{name}: deinterleaved SVD A must be bit-exact!",
                )
                self.assertTrue(
                    np.array_equal(b_rep_svd, b_std_svd),
                    f"{name}: SVD B must be bit-exact!",
                )
            # Reconstructed matrix parity: bit-exact for non-SVD; atol=1e-6 for SVD SGEMM so
            # Xeon AVX-512 OpenBLAS row-panel FMA rounding (~2.98e-7) never flakes (SVD A/B bit-exact above).
            dq_std = cv2.dequant_crouton_v2_blob(b_std)
            dq_rep = cv2.dequant_crouton_v2_blob(b_rep, deinterleave=True)
            if has_svd:
                np.testing.assert_allclose(
                    dq_rep, dq_std, atol=1e-6, rtol=0,
                    err_msg=f"{name}: lossless repack SVD reconstruction diverged!",
                )
            else:
                np.testing.assert_array_equal(dq_rep, dq_std, err_msg=f"{name}: lossless repack must be 0-ULP exact!")
            # Idempotent re-repack
            self.assertEqual(cv2.repack_crouton_v2_to_etn2(b_rep), b_rep)

        # 3. 0-ULP lossless pair merge (TE gate_proj + up_proj -> single ETN2 blob)
        w_g = w_cat[:n_out]
        w_u = w_cat[n_out:]
        for name, pack_fn in (
            ("pair_s8c", lambda m: cv2.pack_crouton_v2_s8_chained(m, k_tile=256)),
            ("pair_s8g", lambda m: cv2.pack_crouton_v2_s8_g64(m)),
            ("pair_w4", lambda m: cv2.pack_crouton_v2_w4_g64_svd(m, svd_rank=0)),
        ):
            bg, _, _ = pack_fn(w_g)
            bu, _, _ = pack_fn(w_u)
            b_pair = cv2.repack_crouton_v2_pair_to_etn2(bg, bu)
            dq_pair = cv2.dequant_crouton_v2_blob(b_pair, deinterleave=True)
            dq_cat = np.concatenate([cv2.dequant_crouton_v2_blob(bg), cv2.dequant_crouton_v2_blob(bu)], axis=0)
            np.testing.assert_array_equal(dq_pair, dq_cat, err_msg=f"{name}: pair merge must be 0-ULP exact!")

        # 4. Fail-closed validation: odd N/32, N%128!=0 (e.g., n_out=64 or 96 or 192), unknown flags
        for bad_n_rows in (64, 128, 192, 384):
            with self.assertRaises(ValueError):
                cv2.validate_etn2_dims(bad_n_rows)
        w_bad = rng.normal(0.0, 0.05, size=(128, 256)).astype(np.float32)  # n_out=64 (not %128!)
        b_small, _, _ = cv2.pack_crouton_v2_s8_chained(w_bad, k_tile=256)
        with self.assertRaises(ValueError):
            cv2.repack_crouton_v2_to_etn2(b_small)
        # Force ETN2 flag on invalid n_rows=128 (n_out=64) and verify fail-closed rejection!
        bad_flag_blob = bytearray(b_small)
        old_f = struct.unpack_from("<I", bad_flag_blob, 8)[0]
        struct.pack_into("<I", bad_flag_blob, 8, old_f | cv2.Q4_HMX_CV2_FLAG_ETN2_SWIGLU)
        crc_bf = zlib.crc32(memoryview(bad_flag_blob)[cv2.Q4_HMX_CV2_HDR_BYTES:]) & 0xFFFFFFFF
        struct.pack_into("<I", bad_flag_blob, 88, crc_bf)
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(bad_flag_blob))
        # Force unknown flag bit (1 << 15) and verify fail-closed rejection!
        unk_flag_blob = bytearray(b_small)
        struct.pack_into("<I", unk_flag_blob, 8, old_f | (1 << 15))
        crc_uf = zlib.crc32(memoryview(unk_flag_blob)[cv2.Q4_HMX_CV2_HDR_BYTES:]) & 0xFFFFFFFF
        struct.pack_into("<I", unk_flag_blob, 88, crc_uf)
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(unk_flag_blob))


@unittest.skipUnless(_HAS_F2V8, "pack_flux2_klein_v8 requires torch & safetensors")
class TestFlux2KleinV8Packer(unittest.TestCase):
    """Verify FLUX.2-klein-4B V8 universal 8GB/16GB packer, budget, pad-trim & fail-closed."""

    def test_analytical_8gb_and_16gb_budgets(self) -> None:
        b8 = f2v8.compute_v8_memory_budget("v8_universal_8gb", active_tok=96, img_tokens=1024)
        self.assertTrue(b8.fits_8gb_phone)
        self.assertLess(b8.peak_ram_8gb_gib, 2.5)
        self.assertGreater(b8.dit_gib, 1.9)
        self.assertLess(b8.dit_gib, 2.6)
        self.assertGreater(b8.te_27l_gib, 1.5)
        self.assertLess(b8.te_27l_gib, 2.0)
        self.assertGreater(b8.total_download_gib, 3.8)
        self.assertLess(b8.total_download_gib, 4.7)
        self.assertGreater(b8.size_reduction_x, 3.4)
        self.assertEqual(b8.n_txt_full, 512)
        self.assertEqual(b8.n_txt_trimmed, 96)
        self.assertGreater(b8.trim_flop_savings_pct, 25.0)

        b16 = f2v8.compute_v8_memory_budget("v8_pro_16gb", active_tok=64, img_tokens=1024)
        self.assertGreater(b16.dit_gib, b8.dit_gib)
        self.assertLess(b16.total_download_gib, 5.5)

    def test_ntxt_pad_trim_alignment_rules(self) -> None:
        self.assertEqual(f2v8.compute_trimmed_ntxt(0), 32)
        self.assertEqual(f2v8.compute_trimmed_ntxt(1), 32)
        self.assertEqual(f2v8.compute_trimmed_ntxt(32), 32)
        self.assertEqual(f2v8.compute_trimmed_ntxt(33), 64)
        self.assertEqual(f2v8.compute_trimmed_ntxt(96), 96)
        self.assertEqual(f2v8.compute_trimmed_ntxt(97), 128)
        self.assertEqual(f2v8.compute_trimmed_ntxt(512), 512)
        self.assertEqual(f2v8.compute_trimmed_ntxt(999), 512)

    def test_synthetic_3component_bundle_roundtrip_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="harmony_v8_ut_") as td:
            root = Path(td)
            dit_src, te_src, vae_src = f2v8._make_mock_flux2_v8_sources(root / "src")
            out_dir = root / "bundle"
            manifest = f2v8.pack_flux2_klein_v8_bundle(
                dit_src=dit_src,
                te_src=te_src,
                vae_src=vae_src,
                out_dir=out_dir,
                profile="v8_universal_8gb",
                te_max_layers=2,
                svd_rank_override=32,
            )
            self.assertEqual(manifest["license_spdx"], "Apache-2.0")
            self.assertTrue(manifest["commercial_ok"])
            self.assertEqual(manifest["components"]["te"]["truncated_upper_tensors"], 22)

            dit_path = Path(manifest["components"]["dit"]["path"])
            te_path = Path(manifest["components"]["te"]["path"])
            vae_path = Path(manifest["components"]["vae"]["path"])

            v_dit = f2v8.verify_q4im_v8_container(dit_path)
            v_te = f2v8.verify_q4im_v8_container(te_path)
            v_vae = f2v8.verify_q4im_v8_container(vae_path)
            self.assertGreater(v_dit["cv2_verified"], 0)
            self.assertGreater(v_te["cv2_verified"], 0)
            self.assertEqual(v_vae["cv2_verified"], 0)

            # Fail-closed #126 header-auth SHA-256 tamper check
            raw = bytearray(dit_path.read_bytes())
            raw[16] ^= 0x01  # mutate header field covered by HDR_AUTH_SHA256
            bad_path = out_dir / "tampered.q4img"
            bad_path.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                f2v8.verify_q4im_v8_container(bad_path)

            # Verify manifest JSON is well-formed (DiT default n_txt=512, TE-only lossless trim!)
            mf = json.loads((out_dir / "flux2_klein_v8_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(mf["pad_trim"]["dit_default_n_txt"], 512)
            self.assertFalse(mf["pad_trim"]["dit_trim_opt_in_lossy"])
            self.assertTrue(mf["pad_trim"]["te_trim_lossless"])
            self.assertEqual(mf["arabic_glyph_conditioning"]["ref_axis0_base"], 10)
            self.assertEqual(mf["arabic_glyph_conditioning"]["ref_axis0_stride"], 10)

            # Verify embed_tokens in v8_universal_8gb is packed Q8_G64 (1.03125 B/elem) matching budget!
            te_raw = te_path.read_bytes()
            te_hdr = f2v8.pk.unpack_img_header(te_raw[:f2v8.pk.Q4_IMG_HEADER_BYTES])
            embed_td = None
            for i in range(te_hdr["tensor_count"]):
                off = te_hdr["tensor_table_off"] + i * f2v8.pk.Q4_IMG_DESC_BYTES
                td = f2v8.pk.unpack_img_tensor_desc(te_raw[off:off + f2v8.pk.Q4_IMG_DESC_BYTES])
                if td["role_id"] == f2v8.pk.Q4_IMG_ROLE_TE_EMBED_TOKENS:
                    embed_td = td
            self.assertIsNotNone(embed_td)
            assert embed_td is not None
            self.assertEqual(embed_td["qtype"], f2v8.pk.Q4_QT_HVX_Q8_G64)
            self.assertEqual(embed_td["byte_size"], 128 * (256 + (256 // 64) * 2))

            # Verify v8_pro_16gb edge gating: single_transformer_blocks.0 stays W4_G64_SVD_R32 (swz=7),
            # while transformer_blocks.0 and last single block (1) are S8_CHAINED (swz=6), and TE embed is BF16!
            out_pro = root / "bundle_pro"
            mf_pro = f2v8.pack_flux2_klein_v8_bundle(
                dit_src=dit_src,
                te_src=te_src,
                vae_src=vae_src,
                out_dir=out_pro,
                profile="v8_pro_16gb",
                te_max_layers=2,
                svd_rank_override=32,
            )
            pro_dit_raw = Path(mf_pro["components"]["dit"]["path"]).read_bytes()
            pro_hdr = f2v8.pk.unpack_img_header(pro_dit_raw[:f2v8.pk.Q4_IMG_HEADER_BYTES])
            sgl0_swz = []
            sgl1_swz = []
            dbl0_swz = []
            for i in range(pro_hdr["tensor_count"]):
                off = pro_hdr["tensor_table_off"] + i * f2v8.pk.Q4_IMG_DESC_BYTES
                td = f2v8.pk.unpack_img_tensor_desc(pro_dit_raw[off:off + f2v8.pk.Q4_IMG_DESC_BYTES])
                if td["layout_mode"] != cv2.Q4_LAYOUT_HMX_CROTON_V2:
                    continue
                if td["role_id"] in (f2v8.pk.Q4_IMG_ROLE_SGL_LINEAR1, f2v8.pk.Q4_IMG_ROLE_SGL_LINEAR2):
                    if td["block_id"] == 0:
                        sgl0_swz.append(td["swizzle_id"])
                    elif td["block_id"] == 1:
                        sgl1_swz.append(td["swizzle_id"])
                elif td["block_id"] == 0:
                    dbl0_swz.append(td["swizzle_id"])
            self.assertEqual(sgl0_swz, [cv2.Q4_SWZ_HMX_CROTON_V2_W4, cv2.Q4_SWZ_HMX_CROTON_V2_W4])
            self.assertEqual(sgl1_swz, [cv2.Q4_SWZ_HMX_CROTON_V2_S8, cv2.Q4_SWZ_HMX_CROTON_V2_S8])
            self.assertTrue(len(dbl0_swz) > 0 and all(s == cv2.Q4_SWZ_HMX_CROTON_V2_S8 for s in dbl0_swz))

            pro_te_raw = Path(mf_pro["components"]["te"]["path"]).read_bytes()
            pro_te_hdr = f2v8.pk.unpack_img_header(pro_te_raw[:f2v8.pk.Q4_IMG_HEADER_BYTES])
            pro_embed_qt = None
            for i in range(pro_te_hdr["tensor_count"]):
                off = pro_te_hdr["tensor_table_off"] + i * f2v8.pk.Q4_IMG_DESC_BYTES
                td = f2v8.pk.unpack_img_tensor_desc(pro_te_raw[off:off + f2v8.pk.Q4_IMG_DESC_BYTES])
                if td["role_id"] == f2v8.pk.Q4_IMG_ROLE_TE_EMBED_TOKENS:
                    pro_embed_qt = td["qtype"]
            self.assertEqual(pro_embed_qt, f2v8.pk.Q4_QT_BF16)

            # Verify v4.1 ET_N/2=32 bundle round-trip + lossless container repack from v4.0.0!
            out_etn2 = root / "bundle_etn2"
            mf_etn2 = f2v8.pack_flux2_klein_v8_bundle(
                dit_src=dit_src,
                te_src=te_src,
                vae_src=vae_src,
                out_dir=out_etn2,
                profile="v8_universal_8gb",
                te_max_layers=2,
                svd_rank_override=32,
                etn2_swiglu=True,
            )
            v_dit_e = f2v8.verify_q4im_v8_container(Path(mf_etn2["components"]["dit"]["path"]))
            v_te_e = f2v8.verify_q4im_v8_container(Path(mf_etn2["components"]["te"]["path"]))
            self.assertTrue((v_dit_e["flags"] & f2v8.Q4_IMG_FLAG_ETN2_SWIGLU) != 0)
            self.assertTrue((v_te_e["flags"] & f2v8.Q4_IMG_FLAG_ETN2_SWIGLU) != 0)
            self.assertEqual(v_dit_e["etn2_verified"], 2)  # 1 double block x (img + txt mlp_up)
            self.assertEqual(v_te_e["etn2_verified"], 2)   # 2 TE layers x fused gate_up

            # Lossless repack of v4.0.0 DiT & TE containers -> ETN2 (exact +0 B weight bloat on DiT!)
            rep_dit = out_dir / "repacked_dit_etn2.q4img"
            rep_te = out_dir / "repacked_te_etn2.q4img"
            r_dit = f2v8.repack_q4im_v8_to_etn2(dit_path, rep_dit)
            r_te = f2v8.repack_q4im_v8_to_etn2(te_path, rep_te)
            self.assertEqual(r_dit["repacked_etn2_tensors"], 2)
            self.assertEqual(r_te["repacked_etn2_tensors"], 2)
            self.assertEqual(rep_dit.stat().st_size, dit_path.stat().st_size)
            self.assertLessEqual(rep_te.stat().st_size, te_path.stat().st_size)

    def test_dit_diffusers_qkv_fusion_and_canonical_block_sort(self) -> None:
        """Verify Diffusers split Q/K/V fusion (roles 20/30) and canonical block-contiguous sort."""
        import torch
        from safetensors.torch import save_file

        rng = np.random.default_rng(20261226)

        def _bf16(shape: tuple[int, ...], std: float = 0.04) -> torch.Tensor:
            return torch.from_numpy(rng.normal(0.0, std, size=shape).astype(np.float32)).to(torch.bfloat16)

        with tempfile.TemporaryDirectory(prefix="harmony_v8_diffusers_dit_") as td:
            root = Path(td)
            dit_dir = root / "dit"
            dit_dir.mkdir(parents=True, exist_ok=True)
            h, mlp, hd, in_ch, txt_d = 256, 512, 64, 128, 256
            n_dbl, n_sgl = 2, 3
            dit_t: dict[str, torch.Tensor] = {
                "x_embedder.weight": _bf16((h, in_ch)),
                "context_embedder.weight": _bf16((h, txt_d)),
                "time_guidance_embed.timestep_embedder.linear_1.weight": _bf16((h, 64)),
                "time_guidance_embed.timestep_embedder.linear_2.weight": _bf16((h, h)),
                "double_stream_modulation_img.linear.weight": _bf16((6 * h, h)),
                "double_stream_modulation_txt.linear.weight": _bf16((6 * h, h)),
                "single_stream_modulation.linear.weight": _bf16((3 * h, h)),
                "norm_out.linear.weight": _bf16((2 * h, h)),
                "proj_out.weight": _bf16((in_ch, h)),
            }
            for b in range(n_dbl):
                # Upstream Diffusers split Q/K/V naming (6 separate [H, H] weights per double block)
                dit_t[f"transformer_blocks.{b}.attn.to_q.weight"] = _bf16((h, h))
                dit_t[f"transformer_blocks.{b}.attn.to_k.weight"] = _bf16((h, h))
                dit_t[f"transformer_blocks.{b}.attn.to_v.weight"] = _bf16((h, h))
                dit_t[f"transformer_blocks.{b}.attn.to_out.0.weight"] = _bf16((h, h))
                dit_t[f"transformer_blocks.{b}.ff.linear_in.weight"] = _bf16((2 * mlp, h))
                dit_t[f"transformer_blocks.{b}.ff.linear_out.weight"] = _bf16((h, mlp))
                dit_t[f"transformer_blocks.{b}.attn.norm_q.weight"] = _bf16((hd,))
                dit_t[f"transformer_blocks.{b}.attn.norm_k.weight"] = _bf16((hd,))
                dit_t[f"transformer_blocks.{b}.attn.add_q_proj.weight"] = _bf16((h, h))
                dit_t[f"transformer_blocks.{b}.attn.add_k_proj.weight"] = _bf16((h, h))
                dit_t[f"transformer_blocks.{b}.attn.add_v_proj.weight"] = _bf16((h, h))
                dit_t[f"transformer_blocks.{b}.attn.to_add_out.weight"] = _bf16((h, h))
                dit_t[f"transformer_blocks.{b}.ff_context.linear_in.weight"] = _bf16((2 * mlp, h))
                dit_t[f"transformer_blocks.{b}.ff_context.linear_out.weight"] = _bf16((h, mlp))
                dit_t[f"transformer_blocks.{b}.attn.norm_added_q.weight"] = _bf16((hd,))
                dit_t[f"transformer_blocks.{b}.attn.norm_added_k.weight"] = _bf16((hd,))
            for s in range(n_sgl):
                dit_t[f"single_transformer_blocks.{s}.attn.to_qkv_mlp_proj.weight"] = _bf16((3 * h + 2 * mlp, h))
                dit_t[f"single_transformer_blocks.{s}.attn.to_out.weight"] = _bf16((h, h + mlp))
                dit_t[f"single_transformer_blocks.{s}.attn.norm_q.weight"] = _bf16((hd,))
                dit_t[f"single_transformer_blocks.{s}.attn.norm_k.weight"] = _bf16((hd,))

            save_file(dit_t, str(dit_dir / "model.safetensors"))
            (dit_dir / "config.json").write_text(json.dumps({
                "hidden_size": h, "mlp_dim": mlp, "num_layers": n_dbl, "num_single_layers": n_sgl,
                "num_attention_heads": h // hd, "attention_head_dim": hd,
                "in_channels": in_ch, "joint_attention_dim": txt_d,
            }), encoding="utf-8")

            out_path = root / "dit_diffusers.q4img"
            rec = f2v8.pack_flux2_klein_v8_dit(
                dit_dir, out_path, profile="v8_universal_8gb", svd_rank_override=32
            )
            self.assertEqual(rec["fused_qkv_count"], 2 * n_dbl)
            v = f2v8.verify_q4im_v8_container(out_path)
            self.assertEqual(v["tensor_count"], 9 + n_dbl * 12 + n_sgl * 4)

            raw = out_path.read_bytes()
            hdr = f2v8.pk.unpack_img_header(raw[:f2v8.pk.Q4_IMG_HEADER_BYTES])
            descs = [
                f2v8.pk.unpack_img_tensor_desc(
                    raw[hdr["tensor_table_off"] + i * f2v8.pk.Q4_IMG_DESC_BYTES:
                        hdr["tensor_table_off"] + (i + 1) * f2v8.pk.Q4_IMG_DESC_BYTES]
                )
                for i in range(hdr["tensor_count"])
            ]

            # Zero UNKNOWN roles; every fused QKV has shape (3*h, h) and matches [Q; K; V] concatenation
            for td in descs:
                self.assertNotEqual(td["role_id"], f2v8.pk.Q4_IMG_ROLE_UNKNOWN)

            img_qkv_0 = next(
                td for td in descs
                if td["role_id"] == f2v8.pk.Q4_IMG_ROLE_DBL_IMG_QKV and td["block_id"] == 0
            )
            txt_qkv_1 = next(
                td for td in descs
                if td["role_id"] == f2v8.pk.Q4_IMG_ROLE_DBL_TXT_QKV and td["block_id"] == 1
            )
            self.assertEqual(img_qkv_0["dims"], (3 * h, h, 0, 0))
            self.assertEqual(txt_qkv_1["dims"], (3 * h, h, 0, 0))

            dq_img0 = cv2.dequant_crouton_v2_blob(raw[img_qkv_0["file_offset"]:img_qkv_0["file_offset"] + img_qkv_0["byte_size"]])
            ref_img0 = np.concatenate([
                dit_t["transformer_blocks.0.attn.to_q.weight"].float().numpy(),
                dit_t["transformer_blocks.0.attn.to_k.weight"].float().numpy(),
                dit_t["transformer_blocks.0.attn.to_v.weight"].float().numpy(),
            ], axis=0)
            cos_img0, _ = cv2._compute_metrics_np(ref_img0, dq_img0)
            self.assertGreater(cos_img0, 0.99)

            # Verify strict canonical (block_group, block_id, role_id) sort & block-contiguous spans
            sort_keys = [
                (f2v8._dit_block_group(td["role_id"], td["block_id"]), td["block_id"], td["role_id"])
                for td in descs
            ]
            self.assertEqual(sort_keys, sorted(sort_keys))

            # Every double block (0..n_dbl-1) and single block (0..n_sgl-1) must be strictly contiguous
            # with zero foreign tensors inside [min_off, max_end)
            for grp, n_blks in ((1, n_dbl), (2, n_sgl)):
                for b in range(n_blks):
                    idxs = [
                        i for i, td in enumerate(descs)
                        if f2v8._dit_block_group(td["role_id"], td["block_id"]) == grp and td["block_id"] == b
                    ]
                    self.assertEqual(idxs, list(range(idxs[0], idxs[-1] + 1)))
                    min_off = min(descs[i]["file_offset"] for i in idxs)
                    max_end = max(descs[i]["file_offset"] + descs[i]["byte_size"] for i in idxs)
                    for j, td in enumerate(descs):
                        if j not in idxs:
                            self.assertTrue(
                                td["file_offset"] + td["byte_size"] <= min_off or td["file_offset"] >= max_end,
                                f"Foreign tensor {j} intrudes into group={grp} block={b} span!",
                            )

    def test_vae_v8_drops_num_batches_tracked_and_block_sorts(self) -> None:
        """Verify pack_vae_v8 drops int64 bn.num_batches_tracked and sorts by (blk<0, bid, role, key)."""
        import torch
        from safetensors.torch import save_file

        rng = np.random.default_rng(20261227)

        def _bf16(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.from_numpy(rng.normal(0.0, 0.05, size=shape).astype(np.float32)).to(torch.bfloat16)

        with tempfile.TemporaryDirectory(prefix="harmony_v8_vae_sort_") as td:
            root = Path(td)
            vae_dir = root / "vae"
            vae_dir.mkdir(parents=True, exist_ok=True)
            vae_t = {
                "bn.num_batches_tracked": torch.tensor(1234, dtype=torch.int64),
                "bn.running_mean": torch.zeros(128, dtype=torch.float32),
                "bn.running_var": torch.ones(128, dtype=torch.float32),
                "decoder.conv_in.bias": _bf16((64,)),
                "decoder.conv_in.weight": _bf16((64, 32, 3, 3)),
                "decoder.conv_norm_out.bias": _bf16((32,)),
                "decoder.conv_norm_out.weight": _bf16((32,)),
                "decoder.conv_out.bias": _bf16((3,)),
                "decoder.conv_out.weight": _bf16((3, 32, 3, 3)),
                "post_quant_conv.bias": _bf16((32,)),
                "post_quant_conv.weight": _bf16((32, 32, 1, 1)),
                "decoder.mid_block.attentions.0.group_norm.bias": _bf16((64,)),
                "decoder.mid_block.resnets.0.conv1.weight": _bf16((64, 64, 3, 3)),
                "decoder.mid_block.resnets.1.conv1.weight": _bf16((64, 64, 3, 3)),
                "decoder.up_blocks.0.resnets.0.conv1.weight": _bf16((64, 64, 3, 3)),
                "decoder.up_blocks.1.resnets.0.conv1.weight": _bf16((64, 64, 3, 3)),
                "decoder.up_blocks.2.resnets.0.conv1.weight": _bf16((32, 64, 3, 3)),
                "decoder.up_blocks.3.resnets.0.conv1.weight": _bf16((32, 32, 3, 3)),
                "encoder.conv_in.weight": _bf16((32, 3, 3, 3)),
                "encoder.down_blocks.0.resnets.0.conv1.weight": _bf16((32, 32, 3, 3)),
                "encoder.down_blocks.2.resnets.0.conv1.weight": _bf16((64, 64, 3, 3)),
            }
            save_file(vae_t, str(vae_dir / "model.safetensors"))
            (vae_dir / "config.json").write_text(json.dumps({"latent_channels": 32}), encoding="utf-8")

            out_path = root / "vae_v8.q4img"
            rec = f2v8.pack_vae_v8(vae_dir, out_path, arch_name="vae_flux2")
            self.assertEqual(rec["dropped_keys"], ["bn.num_batches_tracked"])
            v = f2v8.verify_q4im_v8_container(out_path)
            self.assertEqual(v["tensor_count"], len(vae_t) - 1)

            raw = out_path.read_bytes()
            hdr = f2v8.pk.unpack_img_header(raw[:f2v8.pk.Q4_IMG_HEADER_BYTES])
            self.assertTrue((hdr["flags"] & f2v8.pk.Q4_IMG_FLAG_HAS_VAE_BN) != 0)
            self.assertEqual(hdr["vae_bn_channels"], 128)
            descs = [
                f2v8.pk.unpack_img_tensor_desc(
                    raw[hdr["tensor_table_off"] + i * f2v8.pk.Q4_IMG_DESC_BYTES:
                        hdr["tensor_table_off"] + (i + 1) * f2v8.pk.Q4_IMG_DESC_BYTES]
                )
                for i in range(hdr["tensor_count"])
            ]

            # Zero scalar (0,0,0,0) descriptors left over from int64 num_batches_tracked
            for td in descs:
                self.assertNotEqual(td["dims"], (0, 0, 0, 0))

            # Canonical sort order (0 if block_id < 0 else 1, block_id, role_id)
            sort_keys = [(0 if td["block_id"] < 0 else 1, td["block_id"], td["role_id"]) for td in descs]
            self.assertEqual(sort_keys, sorted(sort_keys))

            # First block_id=-1 generic tensor must be decoder.conv_in.bias (dim 64), followed by conv_in.weight
            self.assertEqual(descs[0]["block_id"], -1)
            self.assertEqual(descs[0]["role_id"], f2v8.pk.Q4_IMG_ROLE_VAE_GENERIC)
            self.assertEqual(descs[0]["dims"], (64, 0, 0, 0))
            self.assertEqual(descs[1]["dims"], (64, 32, 3, 3))

            # Every block_id in (-1, 0, 1, 2, 3) has one strictly contiguous Q4_IMG_ROLE_VAE_GENERIC range
            # matching q4_img_vae.c:flux2_find_blk_range()!
            for bid in (-1, 0, 1, 2, 3):
                idxs = [
                    i for i, td in enumerate(descs)
                    if td["block_id"] == bid and td["role_id"] == f2v8.pk.Q4_IMG_ROLE_VAE_GENERIC
                ]
                self.assertTrue(len(idxs) > 0, f"Missing VAE block_id={bid}")
                self.assertEqual(idxs, list(range(idxs[0], idxs[-1] + 1)))


if __name__ == "__main__":
    unittest.main()
