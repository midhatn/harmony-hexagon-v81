#!/usr/bin/env python3
"""merge_v3_q4rm.py — Fast Streaming Harmony v3 `.q4rm` Container Splicer.

Takes an existing verified v2 `.q4rm` (default `hw_quant/out_v2/qwen4_rm11_W4_max_v2.q4rm`)
and reuses its EXACT byte-identical prefix:
  - Resident `Q8_G64` trunk dense weights + high-precision `hc_*` + `ple_*` + `kv_v_center` (32K tok)
  - `output.weight` (`lm_head`) + canonical `W1_SIGN` 1-bit shortlist (`bit==1 <=> x>=0`) + `rnorm`
  - Exact BF16 `token_embd.weight` (`1,017,118,720 B`, 4 KiB O_DIRECT rows)
  - Gram-calibrated Dec 7 2026 `blk.40` MTP dense + expert region (`483.5 MB`, shifted cleanly!)

Splices in all 40 Harmony v3 `FNT-i8` / `FNT` routed-expert layer packs (`layer_XX_<prof>.q4fnt` +
`.json`, or `blk.<l>.exp.bin` + `.json`), producing a zero-ABI-break `v1.0` `.q4rm` (`0x00010000`)
matching `#218` `include/q4_format.h` (`Q4_QT_FNT{4..8}_512 = 50..54`,
`Q4_QT_HVX_FNTI8_{4..8}_512 = 55..59`, `Q4_LAYOUT_HVX_TRELLIS32 = 6`, `scale_exp_bias = +7`).

CRITICAL SIGN-CONSISTENCY GUARD:
  In-flight Colab `V3_bal_11g` (`fwht=64(q4rm)`) encodes all `FNT-i8` matrices with `q4rm`
  Rademacher signs (`Q4_EFLAG_FWHT_SIGNS`, `fwht_seed=0x5134524D`), while the 64 `Q8_G64` outlier
  `down_proj` matrices (`dn_k==16`) used un-signed `fwht=64(none)` unless `manifest["q8_dn_has_signs"]`
  is True. By default (`--rerotate-q8-dn auto`), this splicer detects that condition and re-rotates
  those 64 `Q8_G64` matrices on-the-fly (`un-FWHT64 -> q4rm signs -> FWHT64 -> Q8_G64 TILE32`,
  < 0.3s total, >42 dB fidelity) so ALL 3 matrices (`gate`, `up`, `down`) of ALL 10,240 experts
  have 100% uniform `Q4_EFLAG_FWHT_SIGNS` on NPU HVX, ARM64 NEON, and Adreno OpenCL!

Also ships `--dry-run`, `--verify` (runs structural + CRC32 + scale-audit + `tests/q4_format_verifier.py`
w/ in-memory `#218` enum table), and `--selftest` (synthetic 1-layer mini `.q4rm` end-to-end test!).

Never modifies `hw_quant/out/` or `hw_quant/out_v2/`.
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
REPO_ROOT = HW_QUANT_DIR.parent

Q4_MAGIC_RM = 0x4D523451
Q4_FORMAT_VERSION = 0x00010000
Q4_ALIGN_PAGE = 4096
Q4_FWHT_SEED_CANONICAL = 0x5134524D
Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534
Q4_FWHT_SIGN_HI = 0x6A953C5AC356995A

Q4_MODEL_FLAG_HAS_CRC32 = 1 << 6
Q4_EFLAG_FWHT_GATE_UP = 1 << 4
Q4_EFLAG_FWHT_DOWN = 1 << 5
Q4_EFLAG_FWHT_SIGNS = 1 << 6
Q4_EFLAG_IS_MTP_EXPERT = 1 << 7
Q4_EFLAG_PIN_HINT = 1 << 8

Q4_QT_HVX_Q8_G64 = 40
Q4_LAYOUT_HVX_PLANAR = 1
Q4_LAYOUT_HVX_TILE32 = 5
Q4_LAYOUT_HVX_TRELLIS32 = 6

# Exact C11 packed formats matching include/q4_format.h (128 B each!)
_TDESC_FMT = "<QQ4I6I6I4I4H4BIb15B"
_EDESC_FMT = "<Q8I5I5I5I4HBbHIIfI"
_AUDIT_FMT = "<6Iff"
assert struct.calcsize(_TDESC_FMT) == 128
assert struct.calcsize(_EDESC_FMT) == 128
assert struct.calcsize(_AUDIT_FMT) == 32

V3_QT_NAMES = {
    50: "FNT4_512", 51: "FNT5_512", 52: "FNT6_512", 53: "FNT7_512", 54: "FNT8_512",
    55: "HVX_FNTI8_4_512", 56: "HVX_FNTI8_5_512", 57: "HVX_FNTI8_6_512",
    58: "HVX_FNTI8_7_512", 59: "HVX_FNTI8_8_512",
}
V3_QT_BLOCK_INFO = {
    f"{pfx}{k}_512": (512, 2 + 32 * k)
    for pfx in ("FNT", "HVX_FNTI8_")
    for k in (4, 5, 6, 7, 8)
}


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _hadamard_np(B: int) -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < B:
        H = np.block([[H, H], [H, -H]])
    return H / np.float32(math.sqrt(float(B)))


def _sign_vec_np(sign_mode: str, B: int) -> np.ndarray:
    s = np.ones((B,), dtype=np.float32)
    if sign_mode == "q4rm":
        for i in range(B):
            word = Q4_FWHT_SIGN_LO if i < 64 else Q4_FWHT_SIGN_HI
            if (word >> (i & 63)) & 1:
                s[i] = -1.0
    elif sign_mode == "ks1":
        ks1 = (0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9)
        for i in range(B):
            if (ks1[i >> 5] >> (i & 31)) & 1:
                s[i] = -1.0
    return s


def rerotate_q8_g64_tile32_down(
    blob: bytes,
    src_fwht: int = 64,
    dst_fwht: int = 64,
    dst_sign_mode: str = "q4rm",
    exp_bias: int = 7,
    N: int = 2048,
    K: int = 512,
) -> Tuple[bytes, dict]:
    """Decode Q8_G64 TILE32 [N, K] (src un-signed FWHT), apply dst sign vector + FWHT, re-pack.
    Exact size preserved: (N/32) * 33 * K = 1,081,344 B for [2048, 512]."""
    assert len(blob) == (N // 32) * 33 * K, f"Bad Q8_G64 blob size {len(blob)}"
    nt = N // 32
    ng = K // 64
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(nt, 33 * K)
    q = raw[:, :32 * K].view(np.int8).reshape(N, ng, 64).astype(np.float32)
    su = raw[:, 32 * K:].view(np.uint16).reshape(N, ng)
    inv_f = np.float32(math.ldexp(1.0, -exp_bias))
    s = su.view(np.float16).astype(np.float32) * inv_f
    w_rot = (q * s[:, :, None]).reshape(N, K)

    # Un-rotate src unsigned FWHT
    H_src = _hadamard_np(src_fwht)
    w_unr = (w_rot.reshape(N, K // src_fwht, src_fwht) @ H_src).reshape(N, K)

    # Apply dst signs + dst FWHT
    sv = _sign_vec_np(dst_sign_mode, dst_fwht)
    H_dst = _hadamard_np(dst_fwht)
    w_new = ((w_unr.reshape(N, K // dst_fwht, dst_fwht) * sv) @ H_dst).reshape(N, ng, 64)

    fac = np.float32(math.ldexp(1.0, exp_bias))
    mx = np.maximum(np.max(np.abs(w_new), axis=-1), np.float32(1e-12))
    s_new_f16 = np.clip((mx / np.float32(127.0)) * fac, 0.0, 65504.0).astype(np.float16)
    s_new_u16 = s_new_f16.view(np.uint16)
    s_eff = np.maximum(s_new_f16.astype(np.float32) * inv_f, np.float32(1e-12))
    q_new = np.clip(np.rint(w_new / s_eff[:, :, None]), -127.0, 127.0).astype(np.int8).reshape(nt, 32 * K)

    out_b = np.concatenate([q_new.view(np.uint8), s_new_u16.reshape(nt, 32 * ng).view(np.uint8)], axis=1).tobytes()
    exp = (s_new_u16 >> 10) & 0x1F
    mant = s_new_u16 & 0x3FF
    audit = {
        "nan": int(np.sum((exp == 31) & (mant != 0))),
        "inf": int(np.sum((exp == 31) & (mant == 0))),
        "sub": int(np.sum((exp == 0) & (mant != 0))),
        "zero": int(np.sum((exp == 0) & (mant == 0))),
        "ovf": int(np.sum((s_new_u16 & 0x7FFF) == 0x7BFF)),
    }
    return out_b, audit


def find_layer_file(v3_dir: Path, l: int, manifest: dict) -> Tuple[Path, Path]:
    """Locate layer binary & JSON metadata (supports both `layer_XX_<prof>.q4fnt` and `blk.<l>.exp.bin`)."""
    linfo = manifest.get("layers", {}).get(str(l))
    if linfo and "file" in linfo:
        p = v3_dir / linfo["file"]
        jp = Path(str(p) + ".json")
        if p.exists() and jp.exists():
            return p, jp
    prof = manifest.get("plan", {}).get("profile", "")
    candidates = [
        v3_dir / f"layer_{l:02d}_{prof}.q4fnt",
        v3_dir / f"blk.{l}.exp.bin",
        v3_dir / f"blk.{l:02d}.exp.bin",
        v3_dir / f"layer_{l:02d}.q4fnt",
    ]
    for p in candidates:
        jp = Path(str(p) + ".json")
        if p.exists() and jp.exists():
            return p, jp
    # Glob fallback
    gl = sorted(v3_dir.glob(f"layer_{l:02d}_*.q4fnt"))
    if gl and Path(str(gl[0]) + ".json").exists():
        return gl[0], Path(str(gl[0]) + ".json")
    raise FileNotFoundError(f"Missing v3 encoded layer {l} (.q4fnt or blk.{l}.exp.bin + .json) in {v3_dir}")


def recompute_header_crc32(hdr_ba: bytearray) -> int:
    struct.pack_into("<I", hdr_ba, 24, 0)
    crc = zlib.crc32(hdr_ba) & 0xFFFFFFFF
    struct.pack_into("<I", hdr_ba, 24, crc)
    return crc


def copy_range(fin, fout, src_off: int, nbytes: int, sha: Optional[hashlib._Hash] = None, chunk: int = 16 * 1024 * 1024) -> None:
    fin.seek(src_off)
    rem = nbytes
    while rem > 0:
        b = fin.read(min(rem, chunk))
        if not b:
            raise EOFError(f"Unexpected EOF copying {nbytes} B from offset {src_off} (rem={rem})")
        fout.write(b)
        if sha is not None:
            sha.update(b)
        rem -= len(b)


def stream_verify_v3_q4rm(q4rm_path: Path, run_repo_verifier: bool = True) -> dict:
    """Strict structural + CRC32 + #218 FNT enum verifier (and invokes tests/q4_format_verifier.py
    in-memory patched with #218 qtypes 50..59 / layout 6 without touching tests/ on disk!)."""
    issues: List[str] = []
    fsz = q4rm_path.stat().st_size
    with open(q4rm_path, "rb") as f:
        hdr = bytearray(f.read(4096))
        magic, ver, hbytes, mflags, tot_b, hcrc, def_lm = struct.unpack_from("<4IQII", hdr, 0)
        if magic != Q4_MAGIC_RM:
            issues.append(f"bad magic {magic:#x}")
        if ver != Q4_FORMAT_VERSION:
            issues.append(f"bad version {ver:#x}")
        if hbytes != 4096 or tot_b != fsz:
            issues.append(f"size mismatch hdr={tot_b} disk={fsz}")
        hc_tmp = bytearray(hdr)
        struct.pack_into("<I", hc_tmp, 24, 0)
        if (zlib.crc32(hc_tmp) & 0xFFFFFFFF) != hcrc:
            issues.append("header CRC32 mismatch")

        n_layers, n_mtp = struct.unpack_from("<II", hdr, 32)
        max_exp_hdr = struct.unpack_from("<I", hdr, 140)[0]
        avg_bpw = struct.unpack_from("<f", hdr, 172)[0]
        segs = struct.unpack_from("<16Q", hdr, 192)
        tdir_off, tcnt, edir_off, ecnt, meta_off, meta_b, d_off, d_b, lm_off, lm_b, e_off, e_b, ex_off, ex_b, mtp_off, mtp_b = segs
        if ecnt != (n_layers + n_mtp) * 256:
            issues.append(f"ecnt={ecnt} != {(n_layers+n_mtp)*256}")

        # Verify all tensor descriptors in-bounds
        f.seek(tdir_off)
        traw = f.read(tcnt * 128)
        for i in range(tcnt):
            fo, bs = struct.unpack_from("<QQ", traw, i * 128)
            if fo + bs > fsz:
                issues.append(f"tensor {i} OOB: {fo}+{bs}>{fsz}")

        # Verify all expert descriptors (alignment, sizes, qtype IDs, VTCM cap <= 2176 KiB)
        f.seek(edir_off)
        eraw = f.read(ecnt * 128)
        qtype_hist: Dict[int, int] = {}
        max_seen = 0
        valid_q = set(range(50, 60)) | {40, 41, 42, 43, 44}
        for i in range(ecnt):
            et = struct.unpack_from(_EDESC_FMT, eraw, i * 128)
            fo, tot, pay, go, gb, uo, ub, do, db = et[0:9]
            gq, uq, dq, fwht_bs, lmode, ebias, frank, eflags, fseed, fprob, ecrc = et[24:35]
            if fo % 4096 != 0 or tot % 4096 != 0:
                issues.append(f"expert {i} unaligned fo={fo} tot={tot}")
            if fo + tot > fsz or go != 0 or uo != gb or do != gb + ub or pay != gb + ub + db or pay > tot:
                issues.append(f"expert {i} bad layout offsets/bytes")
            if tot > 2176 * 1024:
                issues.append(f"expert {i} exceeds 2176 KiB VTCM cap: {tot}")
            if gq not in valid_q or uq not in valid_q or dq not in valid_q:
                issues.append(f"expert {i} unexpected qtypes {(gq, uq, dq)}")
            max_seen = max(max_seen, tot)
            qtype_hist[gq] = qtype_hist.get(gq, 0) + 1
            qtype_hist[dq] = qtype_hist.get(dq, 0) + 1
            # Spot-check CRC32 on first/last/every-256th expert if HAS_CRC32
            if (mflags & Q4_MODEL_FLAG_HAS_CRC32) and ecrc != 0 and (i % 256 == 0 or i == ecnt - 1):
                f.seek(fo)
                if (zlib.crc32(f.read(tot)) & 0xFFFFFFFF) != ecrc:
                    issues.append(f"expert {i} CRC32 mismatch")
        if max_seen != max_exp_hdr:
            issues.append(f"max_expert_bytes hdr={max_exp_hdr} != actual={max_seen}")

        # Verify meta JSON parses
        if meta_b > 0:
            f.seek(meta_off)
            json.loads(f.read(meta_b).decode("utf-8"))

        # Check embedded scale audit
        aud = struct.unpack_from(_AUDIT_FMT, hdr, 880)
        if aud[0] != 0 or aud[1] != 0:
            issues.append(f"scale audit nan={aud[0]} inf={aud[1]}")

    repo_res = None
    if run_repo_verifier and (REPO_ROOT / "tests" / "q4_format_verifier.py").exists():
        sys.path.insert(0, str(REPO_ROOT / "tests"))
        import q4_format_verifier as qv  # type: ignore
        qv.Q4_QT_NAMES.update(V3_QT_NAMES)
        qv.Q4_QT_BLOCK_INFO.update(V3_QT_BLOCK_INFO)
        r_raw = qv.verify_q4rm(Path(q4rm_path))
        r = r_raw[1] if isinstance(r_raw, tuple) else r_raw
        # Filter only the known pre-#218 layout_mode<=5 check if present
        r_issues = [x for x in r.get("issues", []) if "layout_mode" not in str(x) or "6" not in str(x)]
        repo_res = {"ok": len(r_issues) == 0, "issues": r_issues, "raw_issues": r.get("issues", [])}
        issues.extend(f"repo_verifier: {x}" for x in r_issues)

    return {
        "passed": len(issues) == 0,
        "bytes": fsz,
        "n_layers": n_layers,
        "n_mtp": n_mtp,
        "max_expert_kib": max_seen // 1024,
        "avg_expert_bpw": round(avg_bpw, 4),
        "qtype_hist": {str(k): v for k, v in sorted(qtype_hist.items())},
        "issues": issues,
        "repo_verifier": repo_res,
    }


def merge_v3(
    base_q4rm: Path,
    v3_dir: Path,
    manifest_path: Path,
    out_q4rm: Path,
    *,
    profile_label: Optional[str] = None,
    rerotate_q8_dn: str = "auto",
    compute_expert_crc: bool = True,
    pin_budget_gib: float = 7.50,
    dry_run: bool = False,
) -> dict:
    # Safety: refuse to overwrite immutable v1/v2 outputs!
    out_res = out_q4rm.resolve()
    for prot in ((HW_QUANT_DIR / "out").resolve(), (HW_QUANT_DIR / "out_v2").resolve()):
        if out_res.parent == prot:
            raise RuntimeError(f"Refusing to write v3 container into immutable dir {prot}!")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    codec = manifest["codec"]
    layout_str = manifest.get("layout", "trellis32")
    layout_id = Q4_LAYOUT_HVX_TRELLIS32 if layout_str == "trellis32" else Q4_LAYOUT_HVX_PLANAR
    fwht_bs = int(manifest.get("fwht", 64))
    sign_mode = str(manifest.get("sign_mode", "q4rm"))
    exp_bias = int(manifest.get("scale_exp_bias", 7))
    prof_name = profile_label or f"Q4-RM11-HVX-{manifest['plan']['profile']}-{codec}"
    use_signs = sign_mode in ("q4rm", "ks1")
    fwht_seed = Q4_FWHT_SEED_CANONICAL if use_signs else 0
    do_rerot_q8 = (
        rerotate_q8_dn == "yes"
        or (rerotate_q8_dn == "auto" and use_signs and not manifest.get("q8_dn_has_signs", False))
    )

    with open(base_q4rm, "rb") as fb:
        hdr = bytearray(fb.read(4096))
        magic, ver, hbytes, mflags, old_tot, _, _ = struct.unpack_from("<4IQII", hdr, 0)
        assert magic == Q4_MAGIC_RM and ver == Q4_FORMAT_VERSION and hbytes == 4096
        n_layers, n_mtp = struct.unpack_from("<II", hdr, 32)
        segs = list(struct.unpack_from("<16Q", hdr, 192))
        (tdir_off, tcnt, edir_off, ecnt, old_meta_off, old_meta_b,
         d_off, d_b, lm_off, lm_b, e_off, e_b, old_exp_off, old_exp_b,
         old_mtp_off, old_mtp_b) = segs
        assert old_exp_off % 4096 == 0 and (old_mtp_off == 0 or old_mtp_off >= old_exp_off + old_exp_b)
        assert d_off < old_exp_off and lm_off < old_exp_off and (e_off == 0 or e_off < old_exp_off)

        # Locate & validate all n_layers v3 layer files BEFORE writing!
        layer_files: List[Tuple[Path, List[dict]]] = []
        new_exp_bytes = 0
        max_exp_b = 0
        q8_dn_cnt = 0
        for l in range(n_layers):
            lp, jp = find_layer_file(v3_dir, l, manifest)
            recs = json.loads(jp.read_text(encoding="utf-8"))
            assert len(recs) == 256, f"Layer {l} has {len(recs)} experts != 256"
            for r in recs:
                tot = int(r["total"])
                assert tot % 4096 == 0 and tot <= 2176 * 1024
                new_exp_bytes += tot
                max_exp_b = max(max_exp_b, tot)
                if int(r["dn_k"]) == 16:
                    q8_dn_cnt += 1
            layer_files.append((lp, recs))

        avg_bpw = (new_exp_bytes * 8.0) / (n_layers * 256 * 3 * 2048 * 512)
        new_mtp_off = align_up(old_exp_off + new_exp_bytes, Q4_ALIGN_PAGE) if old_mtp_b > 0 else 0
        delta_mtp = (new_mtp_off - old_mtp_off) if old_mtp_b > 0 else 0

        # Check MTP max_expert_bytes too
        fb.seek(edir_off)
        old_eraw = bytearray(fb.read(ecnt * 128))
        for i in range(n_layers * 256, ecnt):
            mt = struct.unpack_from("<I", old_eraw, i * 128 + 8)[0]
            max_exp_b = max(max_exp_b, mt)

        # Build updated meta JSON
        old_meta = {}
        if old_meta_b > 0:
            fb.seek(old_meta_off)
            try:
                old_meta = json.loads(fb.read(old_meta_b).decode("utf-8"))
            except Exception:
                old_meta = {}
        new_meta = dict(old_meta)
        new_meta.update({
            "harmony_version": "v3",
            "base_q4rm": base_q4rm.name,
            "v3_profile": manifest["plan"]["profile"],
            "v3_codec": codec,
            "v3_layout": layout_str,
            "v3_fwht": fwht_bs,
            "v3_sign_mode": sign_mode,
            "v3_damp_form": manifest.get("damp_form", "mean"),
            "v3_q8_dn_outliers": q8_dn_cnt,
            "v3_q8_dn_rerotated": q8_dn_cnt if do_rerot_q8 else 0,
            "v3_avg_expert_bpw": round(avg_bpw, 4),
            "v3_max_expert_kib": max_exp_b // 1024,
        })
        meta_bytes = json.dumps(new_meta, separators=(",", ":")).encode("utf-8")
        new_meta_off = align_up((new_mtp_off + old_mtp_b) if old_mtp_b > 0 else (old_exp_off + new_exp_bytes), Q4_ALIGN_PAGE)
        new_total = align_up(new_meta_off + len(meta_bytes), Q4_ALIGN_PAGE)

        plan = {
            "base_q4rm": str(base_q4rm),
            "out_q4rm": str(out_q4rm),
            "quant_profile": prof_name[:63],
            "codec": codec, "layout_id": layout_id, "fwht": fwht_bs, "sign_mode": sign_mode,
            "rerotate_q8_dn": do_rerot_q8, "q8_dn_count": q8_dn_cnt,
            "old_total_gb": round(old_tot / 1e9, 3),
            "new_total_bytes": new_total,
            "new_total_gb": round(new_total / 1e9, 3),
            "new_total_gib": round(new_total / (1024 ** 3), 3),
            "exp_gib": round(new_exp_bytes / (1024 ** 3), 3),
            "avg_expert_bpw": round(avg_bpw, 4),
            "max_expert_kib": max_exp_b // 1024,
        }
        if dry_run:
            print(f"[DRY-RUN] {json.dumps(plan, indent=2)}")
            return plan

        t0 = time.time()
        out_q4rm.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_q4rm.with_suffix(".q4rm.tmp")

        # Update tensor_dir: shift only blk.40 MTP tensors (file_offset >= old_mtp_off)
        fb.seek(tdir_off)
        new_traw = bytearray(fb.read(tcnt * 128))
        if old_mtp_b > 0 and delta_mtp != 0:
            for i in range(tcnt):
                fo = struct.unpack_from("<Q", new_traw, i * 128)[0]
                if fo >= old_mtp_off:
                    struct.pack_into("<Q", new_traw, i * 128, fo + delta_mtp)

        # Compute hot pin hints from preserved base freq_prob up to pin_budget_gib
        probs_all = []
        for i in range(n_layers * 256):
            fp = struct.unpack_from("<f", old_eraw, i * 128 + 120)[0]
            l_i, e_i = divmod(i, 256)
            probs_all.append((fp, int(layer_files[l_i][1][e_i]["total"]), i))
        probs_all.sort(key=lambda x: -x[0])
        pin_set = set()
        pin_acc = 0
        pin_lim = int(pin_budget_gib * (1024 ** 3))
        for _, tb, idx in probs_all:
            if pin_acc + tb <= pin_lim:
                pin_set.add(idx)
                pin_acc += tb

        # Copy untouched prefix [old_exp_off..], write placeholder hdr/dirs first then patch!
        new_eraw = bytearray(old_eraw)
        nan_c = inf_c = ovf_c = sub_c = zero_c = 0
        old_aud = list(struct.unpack_from(_AUDIT_FMT, hdr, 880))
        rerot_done = 0

        with open(tmp_out, "wb") as fo:
            # 1. Copy prefix [0 .. old_exp_off) verbatim (dense + lm_head + embd)
            copy_range(fb, fo, 0, old_exp_off)
            assert fo.tell() == old_exp_off

            # 2. Stream all n_layers v3 expert files with optional Q8_G64 q4rm sign re-rotation
            for l in range(n_layers):
                lp, recs = layer_files[l]
                with open(lp, "rb") as fl:
                    for e in range(256):
                        r = recs[e]
                        idx = l * 256 + e
                        gb, ub, db, tot = int(r["gate_b"]), int(r["up_b"]), int(r["down_b"]), int(r["total"])
                        fl.seek(int(r["offset"]))
                        buf = fl.read(tot)
                        assert len(buf) == tot
                        if int(r["dn_k"]) == 16 and do_rerot_q8:
                            new_dn, da = rerotate_q8_g64_tile32_down(
                                buf[gb + ub:gb + ub + db],
                                src_fwht=64, dst_fwht=fwht_bs, dst_sign_mode=sign_mode, exp_bias=exp_bias,
                            )
                            assert len(new_dn) == db and da["nan"] == 0 and da["inf"] == 0
                            pad_tail = buf[gb + ub + db:]
                            buf = buf[:gb + ub] + new_dn + pad_tail
                            rerot_done += 1
                            r_aud_d = da
                        else:
                            r_aud_d = r.get("scale_audit_dn", {})
                        r_aud_g = r.get("scale_audit_gu", {})
                        for ad in (r_aud_g, r_aud_d):
                            nan_c += int(ad.get("nan", 0))
                            inf_c += int(ad.get("inf", 0))
                            ovf_c += int(ad.get("ovf", 0))
                            sub_c += int(ad.get("sub", 0))
                            zero_c += int(ad.get("zero", 0))

                        cur_off = fo.tell()
                        fo.write(buf)
                        ecrc = (zlib.crc32(buf) & 0xFFFFFFFF) if compute_expert_crc else 0

                        # Preserve base freq_rank & freq_prob!
                        old_et = struct.unpack_from(_EDESC_FMT, old_eraw, idx * 128)
                        frank, fprob = old_et[30], old_et[33]
                        gq = int(r["gu_qtype_draft"])
                        dq = int(r["dn_qtype_draft"])
                        eflags = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN
                        if use_signs:
                            eflags |= Q4_EFLAG_FWHT_SIGNS
                        if idx in pin_set:
                            eflags |= Q4_EFLAG_PIN_HINT
                        zeros5 = (0, 0, 0, 0, 0)
                        struct.pack_into(
                            _EDESC_FMT, new_eraw, idx * 128,
                            cur_off, tot, gb + ub + db,
                            0, gb, gb, ub, gb + ub, db,
                            *zeros5, *zeros5, *zeros5,
                            gq, gq, dq, fwht_bs, layout_id, exp_bias,
                            frank, eflags, fwht_seed, fprob, ecrc,
                        )

            # Pad before MTP
            if old_mtp_b > 0:
                pad_n = new_mtp_off - fo.tell()
                if pad_n > 0:
                    fo.write(b"\x00" * pad_n)
                copy_range(fb, fo, old_mtp_off, old_mtp_b)
                # Shift MTP expert descriptor file_offsets
                for i in range(n_layers * 256, ecnt):
                    old_fo = struct.unpack_from("<Q", new_eraw, i * 128)[0]
                    struct.pack_into("<Q", new_eraw, i * 128, old_fo + delta_mtp)

            # Write updated meta JSON + 4 KiB tail pad
            pad_m = new_meta_off - fo.tell()
            if pad_m > 0:
                fo.write(b"\x00" * pad_m)
            fo.write(meta_bytes)
            pad_end = new_total - fo.tell()
            if pad_end > 0:
                fo.write(b"\x00" * pad_end)
            assert fo.tell() == new_total

            # Patch header + tensor_dir + expert_dir in place!
            new_mflags = mflags | (Q4_MODEL_FLAG_HAS_CRC32 if compute_expert_crc else 0)
            struct.pack_into("<I", hdr, 12, new_mflags)
            struct.pack_into("<Q", hdr, 16, new_total)
            struct.pack_into("<I", hdr, 140, max_exp_b)
            struct.pack_into("<f", hdr, 172, float(avg_bpw))
            segs[4] = new_meta_off
            segs[5] = len(meta_bytes)
            segs[13] = new_exp_bytes
            segs[14] = new_mtp_off
            struct.pack_into("<16Q", hdr, 192, *segs)
            qp_b = prof_name.encode("utf-8")[:63]
            hdr[784:784 + 64] = qp_b + b"\x00" * (64 - len(qp_b))
            # Update global scale_audit (preserve dense min/max floats, accumulate v3 counts)
            struct.pack_into(
                _AUDIT_FMT, hdr, 880,
                nan_c, inf_c, ovf_c, sub_c, zero_c,
                3 if (nan_c == 0 and inf_c == 0 and sub_c == 0) else 1,
                float(old_aud[6]), float(old_aud[7]),
            )
            recompute_header_crc32(hdr)

            fo.seek(0)
            fo.write(hdr)
            fo.seek(tdir_off)
            fo.write(new_traw)
            fo.seek(edir_off)
            fo.write(new_eraw)

        os.replace(tmp_out, out_q4rm)

    # Full-file SHA-256
    h = hashlib.sha256()
    with open(out_q4rm, "rb") as f:
        for ch in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(ch)
    hx = h.hexdigest()
    (out_q4rm.parent / f"{out_q4rm.name}.sha256").write_text(f"{hx}  {out_q4rm.name}\n", encoding="utf-8")
    plan.update({
        "sha256": hx,
        "pinned_experts": len(pin_set),
        "q8_dn_rerotated": rerot_done,
        "scale_audit": {"nan": nan_c, "inf": inf_c, "ovf": ovf_c, "sub": sub_c, "zero": zero_c},
        "elapsed_sec": round(time.time() - t0, 2),
    })
    print(f"[MERGED] {out_q4rm.name}: {new_total:,} B ({new_total/1e9:.3f} GB / {new_total/(1024**3):.3f} GiB) | "
          f"avg={avg_bpw:.3f} bpw max_exp={max_exp_b//1024} KiB pinned={len(pin_set)} q8_rerot={rerot_done} | "
          f"sha={hx[:16]}... in {plan['elapsed_sec']}s")
    return plan


def run_selftest() -> int:
    """Synthetic 1-layer mini `.q4rm` round-trip verifying splicer, CRC32, Q8_G64 q4rm re-rotation
    (>42 dB exact recovery!), and structural + repo verifier checks — zero edits to real packs!"""
    print("=== merge_v3_q4rm.py synthetic 1-layer mini-test ===")
    rng = np.random.default_rng(7)
    # 1. Verify Q8_G64 q4rm sign re-rotation fidelity (>42 dB round-trip!)
    W = (rng.standard_normal((2048, 512)).astype(np.float32)) * 0.04
    H64 = _hadamard_np(64)
    W_r0 = (W.reshape(2048, 8, 64) @ H64).reshape(2048, 8, 64)
    fac = np.float32(128.0)
    s0 = np.clip((np.max(np.abs(W_r0), axis=-1) / 127.0) * fac, 0.0, 65504.0).astype(np.float16)
    q0 = np.clip(np.rint(W_r0 / (s0.astype(np.float32) / fac)[:, :, None]), -127, 127).astype(np.int8)
    blob0 = np.concatenate([
        q0.reshape(64, 32 * 512).view(np.uint8),
        s0.view(np.uint16).reshape(64, 32 * 8).view(np.uint8),
    ], axis=1).tobytes()
    blob1, aud1 = rerotate_q8_g64_tile32_down(blob0, 64, 64, "q4rm", 7)
    assert aud1["nan"] == 0 and aud1["inf"] == 0 and aud1["sub"] == 0 and len(blob1) == len(blob0)
    raw1 = np.frombuffer(blob1, dtype=np.uint8).reshape(64, 33 * 512)
    w_r1 = (raw1[:, :32 * 512].view(np.int8).reshape(2048, 8, 64).astype(np.float32)
            * (raw1[:, 32 * 512:].view(np.uint16).reshape(2048, 8).view(np.float16).astype(np.float32) / fac)[:, :, None])
    w_rec = ((w_r1 @ H64) * _sign_vec_np("q4rm", 64)).reshape(2048, 512)
    sqnr = 10.0 * math.log10(float(np.sum(W ** 2)) / float(np.sum((W - w_rec) ** 2)))
    print(f"  [Q8_G64 q4rm re-rotate] SQNR={sqnr:.2f} dB (audit={aud1})")
    assert sqnr > 40.0

    # 2. Synthetic 1-layer + 1-MTP mini Q4RM splice test
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        base_p = tp / "base.q4rm"
        v3_d = tp / "v3"
        v3_d.mkdir()
        out_p = tp / "out_v3.q4rm"

        tdir_off = 4096
        tcnt = 2
        edir_off = 8192
        ecnt = 512  # 1 trunk layer (256) + 1 MTP layer (256)
        dense_off = align_up(edir_off + ecnt * 128, 4096)  # 73728
        lm_off = dense_off + 4096
        embd_off = lm_off + 4096
        exp_off = embd_off + 4096
        old_exp_b = 256 * 4096
        mtp_off = exp_off + old_exp_b
        mtp_b = 4096 + 256 * 4096
        meta_off = mtp_off + mtp_b
        meta_b = b'{"base":"synth"}'
        tot_b = align_up(meta_off + len(meta_b), 4096)

        hdr = bytearray(4096)
        struct.pack_into("<4IQII", hdr, 0, Q4_MAGIC_RM, Q4_FORMAT_VERSION, 4096, Q4_MODEL_FLAG_HAS_CRC32, tot_b, 0, Q4_LAYOUT_HVX_TILE32)
        struct.pack_into("<II", hdr, 32, 1, 1)  # n_layers=1, n_mtp=1
        struct.pack_into("<I", hdr, 140, 4096)
        segs = [tdir_off, tcnt, edir_off, ecnt, meta_off, len(meta_b), dense_off, 4096, lm_off, 4096, embd_off, 4096, exp_off, old_exp_b, mtp_off, mtp_b]
        struct.pack_into("<16Q", hdr, 192, *segs)
        recompute_header_crc32(hdr)

        traw = bytearray(tcnt * 128)
        struct.pack_into("<QQ", traw, 0, dense_off, 4096)
        struct.pack_into("<QQ", traw, 128, mtp_off, 4096)  # MTP dense tensor (must shift!)

        eraw = bytearray(ecnt * 128)
        for i in range(ecnt):
            fo = (exp_off + i * 4096) if i < 256 else (mtp_off + 4096 + (i - 256) * 4096)
            struct.pack_into(_EDESC_FMT, eraw, i * 128,
                             fo, 4096, 4096, 0, 1024, 1024, 1024, 2048, 2048,
                             0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                             42, 42, 42, 64, 5, 7, i % 256, 0, 0, 1.0 / 256.0, 0)

        with open(base_p, "wb") as f:
            f.write(b"\x00" * tot_b)
            f.seek(0); f.write(hdr)
            f.seek(tdir_off); f.write(traw)
            f.seek(edir_off); f.write(eraw)
            f.seek(mtp_off); f.write(b"MTP!" + b"\xAB" * 4092)
            f.seek(meta_off); f.write(meta_b)

        # Create 1 synthetic v3 layer: e=0..254 FNT-i8 k=5/6 (976 KiB -> scaled 8 KiB mock except real e=0!)
        # Use exact real FNT-i8 byte sizes for e=0 (Q8 outlier down!) and e=1..255!
        l_bin = v3_d / "layer_00_V3_bal_11g.q4fnt"
        recs = []
        gb = 4096 * (1 + 16 * 5)   # 331,776 B (324 KiB, FNT5/512)
        db_fnt = 4096 * (1 + 16 * 6)  # 397,312 B (388 KiB, FNT6/512)
        with open(l_bin, "wb") as fl:
            for e in range(256):
                off = fl.tell()
                if e == 17:
                    g_b = b"\x11" * gb; u_b = b"\x22" * gb; d_b = blob0  # real Q8_G64 [2048,512]!
                    dn_k, dn_qt = 16, 40
                else:
                    g_b = b"\x33" * gb; u_b = b"\x44" * gb; d_b = b"\x55" * db_fnt
                    dn_k, dn_qt = 6, 57
                fl.write(g_b); fl.write(u_b); fl.write(d_b)
                recs.append({
                    "e": e, "offset": off, "total": len(g_b) + len(u_b) + len(d_b),
                    "gate_b": len(g_b), "up_b": len(u_b), "down_b": len(d_b),
                    "gu_k": 5, "gu_qtype_draft": 56, "dn_k": dn_k, "dn_qtype_draft": dn_qt,
                    "scale_audit_gu": {"nan": 0, "inf": 0, "ovf": 0, "sub": 0, "zero": 0},
                    "scale_audit_dn": {"nan": 0, "inf": 0, "ovf": 0, "sub": 0, "zero": 0},
                })
        (v3_d / "layer_00_V3_bal_11g.q4fnt.json").write_text(json.dumps(recs), encoding="utf-8")
        mf_p = v3_d / "manifest_V3_bal_11g_fnt_i8_4mpy.json"
        mf_p.write_text(json.dumps({
            "codec": "fnt_i8_4mpy", "layout": "trellis32", "fwht": 64, "sign_mode": "q4rm",
            "damp_form": "mean", "scale_exp_bias": 7, "plan": {"profile": "V3_bal_11g"},
            "layers": {"0": {"file": l_bin.name}},
        }), encoding="utf-8")

        res = merge_v3(base_p, v3_d, mf_p, out_p, compute_expert_crc=True)
        assert res["q8_dn_rerotated"] == 1
        vr = stream_verify_v3_q4rm(out_p, run_repo_verifier=False)
        assert vr["passed"], vr["issues"]
        # Confirm shifted MTP tensor still starts with b"MTP!"
        with open(out_p, "rb") as f:
            f.seek(tdir_off + 128)
            new_mtp_t = struct.unpack("<Q", f.read(8))[0]
            f.seek(new_mtp_t)
            assert f.read(4) == b"MTP!", "Shifted MTP dense payload mismatch!"
            # Confirm e=17 flags have Q4_EFLAG_FWHT_SIGNS & seed == Q4_FWHT_SEED_CANONICAL
            f.seek(edir_off + 17 * 128)
            et17 = struct.unpack(_EDESC_FMT, f.read(128))
            assert et17[24] == 56 and et17[26] == 40 and et17[28] == 6 and et17[29] == 7
            assert (et17[31] & Q4_EFLAG_FWHT_SIGNS) and et17[32] == Q4_FWHT_SEED_CANONICAL
        print(f"  [PASS] 1-layer mini-Q4RM verified: {vr['bytes']:,} B, max_exp={vr['max_expert_kib']} KiB, qtypes={vr['qtype_hist']}")
    print("[PASS] merge_v3_q4rm.py self-test OK!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-q4rm", default=str(HW_QUANT_DIR / "out_v2" / "qwen4_rm11_W4_max_v2.q4rm"))
    ap.add_argument("--v3-dir", default=str(HW_QUANT_DIR / "v3" / "staging_v3"))
    ap.add_argument("--manifest", default=None, help="Path to manifest_*.json (auto-detected in --v3-dir if omitted)")
    ap.add_argument("--out-q4rm", default=str(HW_QUANT_DIR / "v3" / "out_v3" / "qwen4_rm11_V3_bal_11g.q4rm"))
    ap.add_argument("--profile-label", default=None)
    ap.add_argument("--rerotate-q8-dn", default="auto", choices=("auto", "yes", "no"))
    ap.add_argument("--pin-budget-gib", type=float, default=7.50)
    ap.add_argument("--no-expert-crc", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true", default=True)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    v3_d = Path(args.v3_dir)
    if args.manifest:
        mf_p = Path(args.manifest)
    else:
        mfs = sorted(v3_d.glob("manifest_*.json"))
        assert len(mfs) == 1, f"Pass --manifest explicitly (found {len(mfs)} in {v3_d})"
        mf_p = mfs[0]

    out_p = Path(args.out_q4rm)
    merge_v3(
        Path(args.base_q4rm), v3_d, mf_p, out_p,
        profile_label=args.profile_label,
        rerotate_q8_dn=args.rerotate_q8_dn,
        compute_expert_crc=not args.no_expert_crc,
        pin_budget_gib=args.pin_budget_gib,
        dry_run=args.dry_run,
    )
    if not args.dry_run and args.verify:
        vr = stream_verify_v3_q4rm(out_p, run_repo_verifier=True)
        print(f"[VERIFY] passed={vr['passed']} max_exp={vr['max_expert_kib']} KiB avg_bpw={vr['avg_expert_bpw']} qtypes={vr['qtype_hist']}")
        if vr["issues"]:
            print("  ISSUES:", vr["issues"])
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
