#!/usr/bin/env python3
"""Assemble all calibrated Q4-RM11-HVX v1.0 .q4rm containers locally on D:,
copy sidecars/kv_v_center/eval_report, write SHA256SUMS.txt, and run BOTH:
  1. C11 ABI validator (`hw_quant/out/validate_q4_container.exe`)
  2. Official repo verifier (`tests/q4_format_verifier.py`)
  3. Exact C11 `hvx_quant_ref.h` vs Python TILE32 round-trip spot-check on real tiles.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HW_QUANT_DIR = REPO_ROOT / "hw_quant"
sys.path.insert(0, str(HW_QUANT_DIR))
import colab_quantize_qwen4_hvx as cq


def sha256_file_hex(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def verify_c11_tile_spotcheck(q4rm_paths: List[Path], gcc_exe: str) -> Dict[str, dict]:
    """Compile a tiny temporary C11 wrapper over hw_quant/hvx_quant_ref.h, decode real
    dense + routed-expert TILE32 tiles from each .q4rm, confirm 0.0 max_abs_diff vs Python
    decoder and zero NaN/Inf. Cleans up temp .c/.dll before returning."""
    tmp_c = HW_QUANT_DIR / "out" / "_tmp_tile_check.c"
    tmp_dll = HW_QUANT_DIR / "out" / "_tmp_tile_check.dll"
    code = r"""
#include <stdint.h>
#include "hvx_quant_ref.h"
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
API int decode_tile_c(int qtype, const uint8_t *tile, uint32_t K, int8_t exp_bias, float *out) {
    return q4_dequant_tile_hvx((uint8_t)qtype, tile, K, exp_bias, out);
}
"""
    tmp_c.write_text(code, encoding="utf-8")
    try:
        subprocess.run(
            [gcc_exe, "-std=c11", "-O3", "-shared", f"-I{HW_QUANT_DIR}", str(tmp_c), "-o", str(tmp_dll)],
            check=True, capture_output=True, text=True,
        )
        lib = ctypes.CDLL(str(tmp_dll))
        lib.decode_tile_c.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int8, ctypes.c_void_p
        ]
        lib.decode_tile_c.restype = ctypes.c_int

        fmt_by_id = {40: ("Q8", 33), 41: ("W6", 25), 42: ("W4", 17), 43: ("W3", 13), 44: ("W2", 9)}
        summary: Dict[str, dict] = {}
        for qp in q4rm_paths:
            checked = 0
            max_diff = 0.0
            u32_diffs = 0
            non_finite = 0
            seen_qtypes = set()
            with open(qp, "rb") as f:
                hdr = f.read(4096)
                segs = struct.unpack_from("<16Q", hdr, 192)
                tdir_off, tcount, edir_off, ecount = segs[0], segs[1], segs[2], segs[3]

                # Sample up to 24 dense TILE32 tensors spanning all qtypes
                f.seek(tdir_off)
                t_raw = f.read(tcount * 128)
                step = max(1, int(tcount) // 24)
                for idx in range(0, int(tcount), step):
                    tup = struct.unpack_from(cq._TDESC_FMT, t_raw, idx * 128)
                    foff, bsz = tup[0], tup[1]
                    k_dim, n_dim = tup[2], tup[3]
                    qtype = tup[24]
                    lmode = tup[26]
                    ebias = tup[31]
                    if lmode == cq.LAYOUT_HVX_TILE32 and qtype in fmt_by_id:
                        fname, mult = fmt_by_id[qtype]
                        tbytes = mult * k_dim
                        f.seek(foff)
                        buf = f.read(tbytes)
                        out_c = np.empty((32, k_dim), dtype=np.float32)
                        rc = lib.decode_tile_c(qtype, buf, k_dim, ebias, out_c.ctypes.data)
                        assert rc == 0, f"decode_tile_c rc={rc} on {qp.name} dense idx={idx}"
                        out_py = cq.dequant_matrix_py(fname, buf, 32, k_dim, exp_bias=ebias)
                        if not np.isfinite(out_c).all():
                            non_finite += 1
                        md = float(np.max(np.abs(out_c - out_py)))
                        max_diff = max(max_diff, md)
                        u32_diffs += int(np.sum(out_c.view(np.uint32) != out_py.view(np.uint32)))
                        seen_qtypes.add(fname)
                        checked += 1

                # Sample 16 routed experts across layers (incl. MTP blk.40 if present)
                f.seek(edir_off)
                e_raw = f.read(ecount * 128)
                estep = max(1, int(ecount) // 16)
                for eidx in range(0, int(ecount), estep):
                    et = struct.unpack_from(cq._EDESC_FMT, e_raw, eidx * 128)
                    foff = et[0]
                    gate_off, up_off, down_off = et[3], et[5], et[7]
                    gq, uq, dq = et[24], et[25], et[26]
                    ebias = et[29]
                    for rel_o, qt, k_dim in ((gate_off, gq, 2048), (down_off, dq, 512)):
                        if qt in fmt_by_id:
                            fname, mult = fmt_by_id[qt]
                            f.seek(foff + rel_o)
                            buf = f.read(mult * k_dim)
                            out_c = np.empty((32, k_dim), dtype=np.float32)
                            rc = lib.decode_tile_c(qt, buf, k_dim, ebias, out_c.ctypes.data)
                            assert rc == 0, f"decode_tile_c rc={rc} on {qp.name} exp={eidx}"
                            out_py = cq.dequant_matrix_py(fname, buf, 32, k_dim, exp_bias=ebias)
                            if not np.isfinite(out_c).all():
                                non_finite += 1
                            max_diff = max(max_diff, float(np.max(np.abs(out_c - out_py))))
                            u32_diffs += int(np.sum(out_c.view(np.uint32) != out_py.view(np.uint32)))
                            seen_qtypes.add(fname)
                            checked += 1
            summary[qp.name] = {
                "tiles_checked": checked,
                "qtypes_seen": sorted(seen_qtypes),
                "max_abs_diff": max_diff,
                "u32_bit_diffs": u32_diffs,
                "non_finite_tiles": non_finite,
                "passed": (max_diff == 0.0 and u32_diffs == 0 and non_finite == 0 and checked > 0),
            }
            print(
                f"  [C11 TILE32] {qp.name}: {checked} tiles {sorted(seen_qtypes)} | "
                f"max_diff={max_diff:.1e} u32_diff={u32_diffs} non_finite={non_finite}"
            )
        return summary
    finally:
        # Release handle before deleting on Windows (GC collects CDLL)
        try:
            if tmp_c.exists():
                tmp_c.unlink()
        except OSError:
            pass
        try:
            if tmp_dll.exists():
                tmp_dll.unlink()
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", default=str(HW_QUANT_DIR / "staging"))
    ap.add_argument("--out-dir", default=str(HW_QUANT_DIR / "out"))
    ap.add_argument("--profiles", default="W4_max,A_iq,B_safe")
    ap.add_argument("--splice-embed-from", default=str(REPO_ROOT / "models" / "packed" / "qwen4_iq3xxs.q4rm"))
    ap.add_argument("--index-json", default=str(HW_QUANT_DIR / "survey" / "qwen4_bf16_index.json"))
    ap.add_argument("--dflash-st", default=str(REPO_ROOT / "models" / "dflash2" / "model.safetensors"))
    ap.add_argument("--gcc", default=r"gcc")
    ap.add_argument("--skip-assemble-if-exists", action="store_true")
    ap.add_argument("--no-mtp", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    stg = Path(args.staging_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    profs = [p.strip() for p in args.profiles.split(",") if p.strip()]

    # 1. Completeness pre-flight
    missing = []
    for req in ("kv_v_center.f32", "expert_probs_40x256.npy", "eval_report.json"):
        if not (stg / req).exists():
            missing.append(req)
    for pn in profs:
        for fn in (f"dense_{pn}.q4part", f"dense_{pn}.q4part.json"):
            if not (stg / fn).exists():
                missing.append(fn)
        for l in range(40):
            for suf in (".q4exp", ".q4exp.json"):
                fn = f"layer_{l:02d}_{pn}{suf}"
                if not (stg / fn).exists():
                    missing.append(fn)
    if not args.no_mtp:
        for fn in ("mtp_blk40.q4part", "mtp_blk40.q4part.json", "layer_40_mtp.q4exp", "layer_40_mtp.q4exp.json"):
            if not (stg / fn).exists():
                missing.append(fn)
    if missing:
        print(f"[ERROR] Missing {len(missing)} staging files (first 15): {missing[:15]}")
        return 2

    # 2. Extract exact BF16 token_embd.weight once (1,017,118,720 B)
    emb_bin = stg / "token_embd_bf16.bin"
    if not emb_bin.exists() or emb_bin.stat().st_size != 248320 * 2048 * 2:
        print(f"[embed] Extracting exact BF16 token_embd.weight from {args.splice_embed_from}...")
        cq.extract_embed_from_q4rm(args.splice_embed_from, str(emb_bin))
    else:
        print(f"[embed] Reusing {emb_bin} ({emb_bin.stat().st_size:,} B)")

    probs = np.load(stg / "expert_probs_40x256.npy")
    idx_sha = cq.sha256_file(args.index_json) if os.path.exists(args.index_json) else (b"\x00" * 32)
    kvc_src = stg / "kv_v_center.f32"
    assert kvc_src.stat().st_size == 10 * 512 * 4, f"Bad kv_v_center size: {kvc_src.stat().st_size}"

    # 3. Copy standalone small artifacts & sidecars into hw_quant/out/
    deliverables: List[Path] = []
    for fn in (
        "eval_report.json",
        "kv_v_center.f32",
        "sidecar_lm_head_w6.q4sc",
        "sidecar_lm_head_w6.q4sc.json",
        "sidecar_lm_head_w4.q4sc",
        "sidecar_lm_head_w4.q4sc.json",
        "sidecar_hc_w4.q4sc",
        "sidecar_hc_w4.q4sc.json",
    ):
        src = stg / fn
        if src.exists():
            dst = out / fn
            shutil.copy2(src, dst)
            deliverables.append(dst)
            print(f"  [copy] {fn} ({dst.stat().st_size:,} B)")

    # 4. Assemble v1.0 .q4rm containers directly into hw_quant/out/
    q4rm_paths: List[Path] = []
    for pn in profs:
        dst_q = out / f"qwen4_rm11_{pn}.q4rm"
        if args.skip_assemble_if_exists and dst_q.exists():
            print(f"[assemble] Skipping existing {dst_q.name} ({dst_q.stat().st_size:,} B)")
        else:
            tp = time.time()
            print(f"\n[assemble] Building {dst_q.name} (1M ctx, BF16 embed, kv_v_center, MTP={not args.no_mtp})...")
            cq.assemble_q4rm_profile(
                str(stg), pn, probs,
                include_mtp=not args.no_mtp,
                embed_bin_path=str(emb_bin),
                kv_v_center_path=str(kvc_src),
                out_filename=str(dst_q),
                source_sha256=idx_sha,
            )
            print(f"  [built] {dst_q.name}: {dst_q.stat().st_size:,} B ({dst_q.stat().st_size/1e9:.3f} GB / {dst_q.stat().st_size/(1024**3):.3f} GiB) in {time.time()-tp:.1f}s")
        q4rm_paths.append(dst_q)
        deliverables.append(dst_q)

    # Also include already-built DFlash2 & profile packs in checksums
    for extra in ("dflash2_hvx_w4q8.q4d", "dflash2_hvx_w4q8.q4d.json", "expert_freq_40x256.q4p"):
        ep = out / extra
        if ep.exists():
            deliverables.append(ep)

    # 5. Compute SHA-256 digests
    print("\n[sha256] Computing SHA-256 digests...")
    sha_map: Dict[str, dict] = {}
    sums_lines: List[str] = []
    for dp in sorted(set(deliverables), key=lambda p: p.name):
        hx = sha256_file_hex(dp)
        sz = dp.stat().st_size
        sha_map[dp.name] = {"bytes": sz, "sha256": hx}
        sums_lines.append(f"{hx}  {dp.name}")
        if dp.suffix in (".q4rm", ".q4d", ".q4p", ".q4sc", ".f32"):
            (out / f"{dp.name}.sha256").write_text(f"{hx}  {dp.name}\n", encoding="utf-8")
        print(f"  {hx[:16]}...  {sz:14,d} B  {dp.name}")
    (out / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    # 6. Run C11 validate_q4_container.exe
    c_val = out / "validate_q4_container.exe"
    c_results: Dict[str, dict] = {}
    all_ok = True
    print("\n[verify] Running C11 validate_q4_container.exe...")
    for qp in q4rm_paths:
        cp = subprocess.run([str(c_val), "--q4rm", str(qp)], capture_output=True, text=True)
        ok = (cp.returncode == 0)
        all_ok &= ok
        c_results[qp.name] = {"rc": cp.returncode, "stdout": cp.stdout.strip(), "stderr": cp.stderr.strip(), "passed": ok}
        print(cp.stdout.strip())
        if cp.stderr.strip():
            print(f"  [stderr] {cp.stderr.strip()}")

    # 7. Run official tests/q4_format_verifier.py
    py_ver = REPO_ROOT / "tests" / "q4_format_verifier.py"
    py_results: Dict[str, dict] = {}
    print("\n[verify] Running tests/q4_format_verifier.py...")
    for qp in q4rm_paths:
        jout = out / f"_ver_{qp.stem}.json"
        cp = subprocess.run([sys.executable, str(py_ver), "--q4rm", str(qp), "--json", str(jout)], capture_output=True, text=True)
        ok = (cp.returncode == 0)
        all_ok &= ok
        rep = json.loads(jout.read_text(encoding="utf-8")) if jout.exists() else {}
        if jout.exists():
            jout.unlink()
        py_results[qp.name] = {"rc": cp.returncode, "passed": ok, "stdout": cp.stdout.strip(), "issues": rep.get("q4rm", {}).get("issues", []), "warnings": rep.get("q4rm", {}).get("warnings", [])}
        print(cp.stdout.strip())
        if cp.stderr.strip():
            print(f"  [stderr] {cp.stderr.strip()}")

    # Also verify dflash2_hvx_w4q8.q4d & expert_freq_40x256.q4p in one pass
    df_p = out / "dflash2_hvx_w4q8.q4d"
    pr_p = out / "expert_freq_40x256.q4p"
    if df_p.exists() and pr_p.exists():
        cmd = [sys.executable, str(py_ver), "--q4d", str(df_p), "--q4p", str(pr_p)]
        if os.path.exists(args.dflash_st):
            cmd += ["--dflash-st", args.dflash_st]
        cp = subprocess.run(cmd, capture_output=True, text=True)
        all_ok &= (cp.returncode == 0)
        py_results["dflash2_and_profile"] = {"rc": cp.returncode, "passed": cp.returncode == 0, "stdout": cp.stdout.strip()}
        print(cp.stdout.strip())

    # 8. Exact C11 hvx_quant_ref.h TILE32 spot-check
    print("\n[verify] Running C11 hvx_quant_ref.h TILE32 bit-exact decode spot-check...")
    tile_res = verify_c11_tile_spotcheck(q4rm_paths, args.gcc) if os.path.exists(args.gcc) else {}
    for v in tile_res.values():
        all_ok &= bool(v["passed"])

    vsum = {
        "all_passed": all_ok,
        "elapsed_sec": round(time.time() - t0, 1),
        "deliverables": sha_map,
        "c11_validator": c_results,
        "repo_verifier": py_results,
        "c11_tile_spotcheck": tile_res,
    }
    (out / "verify_summary.json").write_text(json.dumps(vsum, indent=2), encoding="utf-8")
    print(f"\n[DONE] all_passed={all_ok} in {vsum['elapsed_sec']}s -> {out / 'verify_summary.json'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
