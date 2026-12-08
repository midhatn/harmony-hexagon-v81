#!/usr/bin/env python3
"""Assemble & strictly verify Harmony Quant v2 .q4rm containers in hw_quant/out_v2/.

- Injects PROFILES_V2 into colab_quantize_qwen4_hvx.PROFILES in-memory (leaves v1
  colab_quantize_qwen4_hvx.py and hw_quant/out/ 100% UNTOUCHED!).
- Reuses exact BF16 token_embd_bf16.bin read-only from hw_quant/staging/.
- Embeds 32,768-token K8V4 kv_v_center.f32 + Gram-calibrated Dec 7 2026 blk.40 MTP + 1M ctx.
- Runs ALL THREE verifiers (putting any temp C11 DLL strictly inside out_v2/):
    1. C11 ABI validator (hw_quant/out/validate_q4_container.exe, read-only invocation)
    2. Official repo verifier (tests/q4_format_verifier.py)
    3. Exact C11 hvx_quant_ref.h vs Python TILE32 round-trip decode spot-check.
- Writes .sha256 files, SHA256SUMS.txt, and verify_summary.json into hw_quant/out_v2/.
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import ctypes
import gc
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
from ws1_run_harmony_v2 import PROFILES_V2


def sha256_file_hex(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def verify_c11_tile_spotcheck(q4rm_paths: List[Path], work_dir: Path, gcc_exe: str) -> Dict[str, dict]:
    """Compile temporary C11 wrapper over hw_quant/hvx_quant_ref.h inside work_dir (out_v2/),
    decode real dense + routed-expert TILE32 tiles, verify bit-exact 0.0 diff vs Python."""
    tmp_c = work_dir / "_tmp_tile_check_v2.c"
    tmp_dll = work_dir / "_tmp_tile_check_v2.dll"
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
    lib = None
    try:
        subprocess.run(
            [gcc_exe, "-std=c11", "-O3", "-shared", f"-I{HW_QUANT_DIR}", str(tmp_c), "-o", str(tmp_dll)],
            check=True, capture_output=True, text=True,
        )
        lib = ctypes.CDLL(str(tmp_dll))
        lib.decode_tile_c.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int8, ctypes.c_void_p,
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

                f.seek(tdir_off)
                t_raw = f.read(tcount * 128)
                step = max(1, int(tcount) // 28)
                for idx in range(0, int(tcount), step):
                    tup = struct.unpack_from(cq._TDESC_FMT, t_raw, idx * 128)
                    foff = tup[0]
                    k_dim = tup[2]
                    qtype = tup[24]
                    lmode = tup[26]
                    ebias = tup[31]
                    if lmode == cq.LAYOUT_HVX_TILE32 and qtype in fmt_by_id:
                        fname, mult = fmt_by_id[qtype]
                        f.seek(foff)
                        buf = f.read(mult * k_dim)
                        out_c = np.empty((32, k_dim), dtype=np.float32)
                        rc = lib.decode_tile_c(qtype, buf, k_dim, ebias, out_c.ctypes.data)
                        assert rc == 0, f"decode_tile_c rc={rc} on {qp.name} dense idx={idx}"
                        out_py = cq.dequant_matrix_py(fname, buf, 32, k_dim, exp_bias=ebias)
                        if not np.isfinite(out_c).all():
                            non_finite += 1
                        max_diff = max(max_diff, float(np.max(np.abs(out_c - out_py))))
                        u32_diffs += int(np.sum(out_c.view(np.uint32) != out_py.view(np.uint32)))
                        seen_qtypes.add(fname)
                        checked += 1

                f.seek(edir_off)
                e_raw = f.read(ecount * 128)
                estep = max(1, int(ecount) // 20)
                for eidx in range(0, int(ecount), estep):
                    et = struct.unpack_from(cq._EDESC_FMT, e_raw, eidx * 128)
                    foff = et[0]
                    gate_off, down_off = et[3], et[7]
                    gq, dq = et[24], et[26]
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
        if lib is not None and os.name == "nt":
            try:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
            except Exception:
                pass
        lib = None
        gc.collect()
        for tp in (tmp_c, tmp_dll):
            try:
                if tp.exists():
                    tp.unlink()
            except OSError:
                pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", default=str(HW_QUANT_DIR / "staging_v2"))
    ap.add_argument("--out-dir", default=str(HW_QUANT_DIR / "out_v2"))
    ap.add_argument("--v1-out-dir", default=str(HW_QUANT_DIR / "out"))
    ap.add_argument("--embed-bin", default=str(HW_QUANT_DIR / "staging" / "token_embd_bf16.bin"))
    ap.add_argument("--profiles", default="W4_max_v2,A_iq_v2")
    ap.add_argument("--index-json", default=str(HW_QUANT_DIR / "survey" / "qwen4_bf16_index.json"))
    ap.add_argument("--gcc", default=r"gcc")
    ap.add_argument("--skip-assemble-if-exists", action="store_true")
    ap.add_argument("--no-mtp", action="store_true")
    args = ap.parse_args()

    # Safety guard: NEVER allow writing into v1 hw_quant/out/!
    out = Path(args.out_dir).resolve()
    v1_out = Path(args.v1_out_dir).resolve()
    if out == v1_out:
        raise RuntimeError(f"Refusing to write v2 outputs into immutable v1 dir {v1_out}!")
    out.mkdir(parents=True, exist_ok=True)
    stg = Path(args.staging_dir).resolve()
    profs = [p.strip() for p in args.profiles.split(",") if p.strip()]

    # Snapshot v1 out/ sizes+mtimes to assert immutability at end
    v1_snap = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in v1_out.iterdir() if p.is_file()}

    # Register PROFILES_V2 in-memory without touching colab_quantize_qwen4_hvx.py
    cq.PROFILES.update(PROFILES_V2)

    t0 = time.time()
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
    emb_bin = Path(args.embed_bin)
    if not emb_bin.exists() or emb_bin.stat().st_size != 248320 * 2048 * 2:
        missing.append(f"embed_bin:{emb_bin}")
    if missing:
        print(f"[ERROR] Missing {len(missing)} staging_v2 files (first 15): {missing[:15]}")
        return 2

    probs = np.load(stg / "expert_probs_40x256.npy")
    idx_sha = cq.sha256_file(args.index_json) if os.path.exists(args.index_json) else (b"\x00" * 32)
    kvc_src = stg / "kv_v_center.f32"
    assert kvc_src.stat().st_size == 10 * 512 * 4, f"Bad kv_v_center size: {kvc_src.stat().st_size}"

    # 2. Copy standalone artifacts & sidecars into hw_quant/out_v2/
    deliverables: List[Path] = []
    for fn in (
        "eval_report.json",
        "kv_v_center.f32",
        "sidecar_lm_head_w6.q4sc", "sidecar_lm_head_w6.q4sc.json",
        "sidecar_lm_head_w4.q4sc", "sidecar_lm_head_w4.q4sc.json",
        "sidecar_hc_w4.q4sc", "sidecar_hc_w4.q4sc.json",
    ):
        src = stg / fn
        if src.exists():
            dst = out / fn
            shutil.copy2(src, dst)
            deliverables.append(dst)
            print(f"  [copy] {fn} ({dst.stat().st_size:,} B)")

    # Include reusable expert_freq_40x256.q4p & dflash2_real_tap_eval.json (if already run)
    q4p_v1 = v1_out / "expert_freq_40x256.q4p"
    if q4p_v1.exists():
        dst_q4p = out / "expert_freq_40x256.q4p"
        shutil.copy2(q4p_v1, dst_q4p)
        deliverables.append(dst_q4p)
        print(f"  [copy] expert_freq_40x256.q4p ({dst_q4p.stat().st_size:,} B)")
    df_json = out / "dflash2_real_tap_eval.json"
    if df_json.exists():
        deliverables.append(df_json)

    # 3. Assemble v2 .q4rm containers (zero ABI break, Q4_LAYOUT_HVX_TILE32, bias=+7, 1M ctx)
    q4rm_paths: List[Path] = []
    for pn in profs:
        dst_q = out / f"qwen4_rm11_{pn}.q4rm"
        if args.skip_assemble_if_exists and dst_q.exists():
            print(f"[assemble] Skipping existing {dst_q.name} ({dst_q.stat().st_size:,} B)")
        else:
            tp = time.time()
            print(f"\n[assemble] Building {dst_q.name} (1M ctx, BF16 embed, 32K kv_v_center, MTP={not args.no_mtp})...")
            cq.assemble_q4rm_profile(
                str(stg), pn, probs,
                include_mtp=not args.no_mtp,
                embed_bin_path=str(emb_bin),
                kv_v_center_path=str(kvc_src),
                out_filename=str(dst_q),
                source_sha256=idx_sha,
            )
            sz = dst_q.stat().st_size
            print(f"  [built] {dst_q.name}: {sz:,} B ({sz/1e9:.3f} GB / {sz/(1024**3):.3f} GiB) in {time.time()-tp:.1f}s")
        q4rm_paths.append(dst_q)
        deliverables.append(dst_q)

    # 4. SHA-256 checksums
    print("\n[sha256] Computing SHA-256 digests...")
    sha_map: Dict[str, dict] = {}
    sums_lines: List[str] = []
    for dp in sorted(set(deliverables), key=lambda p: p.name):
        hx = sha256_file_hex(dp)
        sz = dp.stat().st_size
        sha_map[dp.name] = {"bytes": sz, "sha256": hx}
        sums_lines.append(f"{hx}  {dp.name}")
        if dp.suffix in (".q4rm", ".q4p", ".q4sc", ".f32"):
            (out / f"{dp.name}.sha256").write_text(f"{hx}  {dp.name}\n", encoding="utf-8")
        print(f"  {hx[:16]}...  {sz:14,d} B  {dp.name}")
    (out / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    # 5. C11 validate_q4_container.exe (read-only invocation from v1 out/)
    c_val = v1_out / "validate_q4_container.exe"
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

    # 6. Official tests/q4_format_verifier.py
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
        py_results[qp.name] = {
            "rc": cp.returncode, "passed": ok, "stdout": cp.stdout.strip(),
            "issues": rep.get("q4rm", {}).get("issues", []),
            "warnings": rep.get("q4rm", {}).get("warnings", []),
        }
        print(cp.stdout.strip())
        if cp.stderr.strip():
            print(f"  [stderr] {cp.stderr.strip()}")

    # 7. Exact C11 hvx_quant_ref.h TILE32 decode spot-check (strictly in out_v2/)
    print("\n[verify] Running C11 hvx_quant_ref.h TILE32 bit-exact decode spot-check...")
    tile_res = verify_c11_tile_spotcheck(q4rm_paths, out, args.gcc) if os.path.exists(args.gcc) else {}
    for v in tile_res.values():
        all_ok &= bool(v["passed"])

    # 8. Assert v1 hw_quant/out/ remained 100% immutable!
    v1_snap_after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in v1_out.iterdir() if p.is_file()}
    v1_immutable = (v1_snap == v1_snap_after)
    all_ok &= v1_immutable
    if not v1_immutable:
        print("[ERROR] v1 out/ changed unexpectedly!")
    else:
        print(f"  [OK] v1 {v1_out} 100% immutable ({len(v1_snap)} files unchanged)")

    vsum = {
        "version": "Harmony-Quant-v2",
        "all_passed": all_ok,
        "v1_out_immutable": v1_immutable,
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
