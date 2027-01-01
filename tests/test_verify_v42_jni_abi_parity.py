#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Unit test suite for tools/verify_v42_jni_abi_parity.py.

Verifies every fail-closed check in isolation with synthetic Android/Engine
worktrees, ELF64 ARM64 .so libraries, ELF32 Hexagon DSP skeletons, check_asm
JSON receipts, and ENGINE_VERSION.json manifests (plus live engine-side C/.map
parity on the current checkout).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "tools"))

import verify_v42_jni_abi_parity as vabi  # noqa: E402


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _build_full_synthetic_repos(root: Path, stage_all_12: bool = True) -> tuple[Path, Path, dict]:
    """Create a complete synthetic Engine + Android 2-repo fixture passing all checks."""
    eng = root / "engine"
    andr = root / "android"
    eng.mkdir()
    andr.mkdir()

    artifacts: dict = {}

    # 6 JNI bridges (Kotlin + C + .map + optional ARM64 ELF64 .so)
    for spec in vabi.JNI_BRIDGE_SPECS:
        pkg, cls = spec.kotlin_class_fqn.rsplit(".", 1)
        kt_rel = Path("app/src/main/java") / Path(*pkg.split(".")) / f"{cls}.kt"
        _write(
            andr / kt_rel,
            f"// SPDX-License-Identifier: Apache-2.0\n"
            f"package {pkg}\n"
            f"object {cls} {{\n"
            f'    private const val LIB = "{spec.lib_name}"\n'
            f"    init {{ System.loadLibrary(LIB) }}\n"
            f"    @JvmStatic external fun nativePing(path: String?, count: Int, flag: Boolean): Long\n"
            f"    @JvmStatic external fun nativeClose(handle: Long)\n"
            f"}}\n",
        )

        sym_ping = f"{spec.jni_symbol_prefix}nativePing"
        sym_close = f"{spec.jni_symbol_prefix}nativeClose"
        onload_src = ""
        map_onload = ""
        if spec.require_onload_unload:
            onload_src = (
                "JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *r) { return 0x00010006; }\n"
                "JNIEXPORT void JNICALL JNI_OnUnload(JavaVM *vm, void *r) {}\n"
            )
            map_onload = "    JNI_OnLoad;\n    JNI_OnUnload;\n"

        _write(
            eng / spec.c_relpath,
            "/* SPDX-License-Identifier: Apache-2.0 */\n"
            f"{onload_src}"
            f"JNIEXPORT jlong JNICALL {sym_ping}(JNIEnv *env, jclass c, jstring path, jint count, jboolean flag) {{ return 0; }}\n"
            f"JNIEXPORT void JNICALL {sym_close}(JNIEnv *env, jclass c, jlong handle) {{}}\n",
        )
        _write(
            eng / spec.map_relpath,
            "{\n  global:\n"
            f"    {sym_ping};\n"
            f"    {sym_close};\n"
            f"{map_onload}"
            "  local:\n    *;\n};\n",
        )

        exp_syms = [sym_ping, sym_close]
        if spec.require_onload_unload:
            exp_syms.extend(["JNI_OnLoad", "JNI_OnUnload"])
        so_bytes = vabi.build_synthetic_elf64_arm64(
            soname=spec.so_filename,
            exported_syms=exp_syms,
        )
        _write_bytes(eng / spec.local_relpath, so_bytes)
        if stage_all_12:
            _write_bytes(andr / spec.stage_relpath, so_bytes)
        artifacts[spec.artifact_key] = {
            "filename": spec.so_filename,
            "local_relpath": spec.local_relpath,
            "stage_relpath": spec.stage_relpath,
            "size_bytes": len(so_bytes),
            "sha256": vabi.sha256_bytes(so_bytes),
            "required": spec.required_artifact,
        }

    # 6 Hexagon DSP skeletons + passing check_asm JSON receipts
    for dspec in vabi.DSP_SKEL_SPECS:
        dsp_bytes = vabi.build_synthetic_elf32_hexagon(
            e_flags=dspec.expected_eflags,
            needed=(),
            soname=dspec.filename,
        )
        _write_bytes(eng / dspec.local_relpath, dsp_bytes)
        if stage_all_12:
            _write_bytes(andr / dspec.stage_relpath, dsp_bytes)
        rec = {
            "target": dspec.local_relpath,
            "passed": True,
            "elf_arch_code": dspec.expected_arch_code,
            "elf_needed_libs": [],
            "src_errata_errors": [],
            "missing_asm_symbols": [],
            "total_functions": 300,
            "elf_sha256": vabi.sha256_bytes(dsp_bytes),
            "hazard_summary": {k: 0 for k in vabi.CHECK_ASM_HAZARD_KEYS},
            "failures": [],
        }
        _write(eng / dspec.receipt_relpath, json.dumps(rec, indent=2) + "\n")
        artifacts[dspec.artifact_key] = {
            "filename": dspec.filename,
            "local_relpath": dspec.local_relpath,
            "stage_relpath": dspec.stage_relpath,
            "size_bytes": len(dsp_bytes),
            "sha256": vabi.sha256_bytes(dsp_bytes),
            "required": dspec.required_artifact,
        }

    manifest = {
        "engine_release_tag": "v4.2.0",
        "engine_commit": "a" * 40,
        "engine_release_url": "https://github.com/midhatn/harmony-hexagon-v81/releases/tag/v4.2.0",
        "engine_repo": "https://github.com/midhatn/harmony-hexagon-v81",
        "android_repo": "https://github.com/midhatn/harmony-android",
        "model_hub": "https://huggingface.co/MidhatN/Harmony-v4",
        "artifacts": artifacts,
    }
    manifest_txt = json.dumps(manifest, indent=2) + "\n"
    _write(andr / "ENGINE_VERSION.json", manifest_txt)
    _write(andr / "app/src/main/assets/ENGINE_VERSION.json", manifest_txt)
    return eng, andr, manifest


class TestVerifyV42JniAbiParity(unittest.TestCase):
    def test_01_builtin_self_test_passes(self) -> None:
        self.assertEqual(vabi.run_self_test(), 0)

    def test_02_full_12_binary_synthetic_repos_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=True)
            rc = vabi.main([
                "--engine-root", str(eng),
                "--android-root", str(andr),
                "--verify-binaries",
                "--require-all-12",
                "--require-check-asm",
                "--expected-tag", "v4.2.0",
            ])
            self.assertEqual(rc, 0)

    def test_03_detects_kotlin_c_param_type_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=False)
            c_file = eng / "src_img/q4_img_jni.c"
            c_file.write_text(
                c_file.read_text(encoding="utf-8").replace("jint count", "jlong count"),
                encoding="utf-8",
            )
            results, _ = vabi.check_static_jni_3way_parity(eng, andr)
            img_res = [r for r in results if r.name == "jni_3way:harmony_image_engine"][0]
            self.assertFalse(img_res.passed)
            self.assertTrue(any("param[1] mismatch" in f for f in img_res.failures), img_res.failures)

    def test_04_detects_map_hiding_symbol_and_stale_map_entry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=False)
            map_file = eng / "src_ocr/harmony_ocr_jni.map"
            txt = map_file.read_text(encoding="utf-8")
            txt = txt.replace("nativeClose;", "nativeOldGhost;")
            map_file.write_text(txt, encoding="utf-8")
            results, _ = vabi.check_static_jni_3way_parity(eng, andr)
            ocr_res = [r for r in results if r.name == "jni_3way:harmony_ocr_engine"][0]
            self.assertFalse(ocr_res.passed)
            self.assertTrue(any("hides required Kotlin export" in f for f in ocr_res.failures), ocr_res.failures)
            self.assertTrue(any("Stale explicit export" in f for f in ocr_res.failures), ocr_res.failures)

    def test_05_detects_undocumented_7th_native_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=False)
            _write(
                andr / "app/src/main/java/com/harmony/qwen4/extra/RogueNative.kt",
                'package com.harmony.qwen4.extra\n'
                'object RogueNative {\n'
                '  init { System.loadLibrary("rogue_unpinned") }\n'
                '  external fun nativeBoom(): Int\n'
                '}\n',
            )
            results, _ = vabi.check_static_jni_3way_parity(eng, andr)
            disc = [r for r in results if r.name == "jni_discovery"]
            self.assertEqual(len(disc), 1)
            self.assertFalse(disc[0].passed)
            self.assertTrue(any("rogue_unpinned" in f for f in disc[0].failures), disc[0].failures)

    def test_06_detects_arm64_4kb_align_vendor_needed_and_missing_canary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=True)
            spec = vabi.JNI_BRIDGE_SPECS[-1]  # av_video_jni_arm64
            bad = vabi.build_synthetic_elf64_arm64(
                soname="libwrong_soname.so",
                exported_syms=[f"{spec.jni_symbol_prefix}nativePing", f"{spec.jni_symbol_prefix}nativeClose"],
                needed=("libc.so", "libOpenCL.so"),
                imported_syms=(),  # missing __stack_chk_fail
                pt_load_align=0x1000,
                runpath="/data/local/tmp",
            )
            p = andr / spec.stage_relpath
            p.write_bytes(bad)
            r = vabi.audit_arm64_jni_so(
                spec,
                p,
                {f"{spec.jni_symbol_prefix}nativePing", f"{spec.jni_symbol_prefix}nativeClose"},
            )
            self.assertFalse(r.passed)
            joined = "\n".join(r.failures)
            self.assertIn("Non-16KB PT_LOAD", joined)
            self.assertIn("libOpenCL.so", joined)
            self.assertIn("DT_RUNPATH", joined)
            self.assertIn("DT_SONAME mismatch", joined)
            self.assertIn("__stack_chk_fail", joined)

    def test_07_detects_manifest_tamper_stale_assets_and_unpinned_so(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=True)
            # 1) Stale assets/ENGINE_VERSION.json
            (andr / "app/src/main/assets/ENGINE_VERSION.json").write_text('{"stale":true}\n', encoding="utf-8")
            # 2) Unexpected unpinned .so
            _write_bytes(andr / "app/src/main/jniLibs/arm64-v8a/libunexpected.so", b"\x7fELF" + b"\x00" * 64)
            # 3) Tamper one staged binary relative to ENGINE_VERSION.json
            p_eng = andr / "app/src/main/jniLibs/arm64-v8a/libharmony_engine.so"
            p_eng.write_bytes(p_eng.read_bytes() + b"\x00")

            res = vabi.check_engine_version_parity(
                android_root=andr,
                engine_root=eng,
                verify_binaries=True,
                require_all_12=True,
                expected_tag="v4.2.0",
            )
            self.assertFalse(res.passed)
            joined = "\n".join(res.failures)
            self.assertIn("Stale app/src/main/assets/ENGINE_VERSION.json", joined)
            self.assertIn("Unexpected staged binary not pinned", joined)
            self.assertIn("SHA-256 mismatch", joined)
            self.assertIn("Engine-vs-staged drift", joined)

    def test_08_detects_check_asm_sha256_mismatch_and_missing_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=True)
            dspec = vabi.DSP_SKEL_SPECS[3]  # img_dsp_v81
            rec_path = eng / dspec.receipt_relpath
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            rec["elf_sha256"] = "0" * 64
            rec_path.write_text(json.dumps(rec), encoding="utf-8")
            r = vabi.audit_hexagon_dsp_so(
                dspec, andr / dspec.stage_relpath, receipt_path=rec_path, require_receipt=True
            )
            self.assertFalse(r.passed)
            self.assertTrue(any("sha256 mismatch" in f for f in r.failures), r.failures)

            rec_path.unlink()
            r2 = vabi.audit_hexagon_dsp_so(
                dspec, andr / dspec.stage_relpath, receipt_path=rec_path, require_receipt=True
            )
            self.assertFalse(r2.passed)
            self.assertTrue(any("Missing required check_asm" in f for f in r2.failures), r2.failures)

    def test_09_env_contract_flags_one_sided_android_env_var(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=False)
            _write(
                andr / "app/src/main/java/com/harmony/qwen4/service/EnvCaller.kt",
                'val k = "HARMONY_IMG_CANVAS_PATH"\n',
            )
            r_warn = vabi.check_env_contract(eng, andr, strict=False)
            self.assertTrue(r_warn.passed)
            self.assertTrue(any("HARMONY_IMG_CANVAS_PATH" in w for w in r_warn.warnings))
            r_strict = vabi.check_env_contract(eng, andr, strict=True)
            self.assertFalse(r_strict.passed)
            self.assertTrue(any("HARMONY_IMG_CANVAS_PATH" in f for f in r_strict.failures))

    def test_10_live_engine_checkout_c_and_map_parity(self) -> None:
        """Verify live current harmony-hexagon-v81 checkout passes engine-only C <-> .map audit."""
        rc = vabi.main(["--engine-root", str(_REPO_ROOT)])
        self.assertEqual(rc, 0)

    def test_11_emit_engine_version_and_json_markdown_reports(self) -> None:
        """Verify --emit-engine-version, --json, and --markdown emit valid 12-binary outputs."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng, andr, _ = _build_full_synthetic_repos(root, stage_all_12=True)
            emitted = root / "out" / "emitted_manifest.json"
            json_out = root / "out" / "parity.json"
            md_out = root / "out" / "parity.md"
            rc = vabi.main([
                "--engine-root", str(eng),
                "--android-root", str(andr),
                "--verify-binaries",
                "--require-all-12",
                "--require-check-asm",
                "--expected-tag", "v4.2.0",
                "--emit-engine-version", str(emitted),
                "--release-tag", "v4.2.0",
                "--engine-commit", "b" * 40,
                "--json", str(json_out),
                "--markdown", str(md_out),
            ])
            self.assertEqual(rc, 0)
            em = json.loads(emitted.read_text(encoding="utf-8"))
            self.assertEqual(em["engine_release_tag"], "v4.2.0")
            self.assertEqual(em["engine_commit"], "b" * 40)
            self.assertEqual(len(em["artifacts"]), len(vabi.JNI_BRIDGE_SPECS) + len(vabi.DSP_SKEL_SPECS))
            rep = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"])
            self.assertEqual(len(rep["checks"]), 17)
            self.assertIn("`PASS`", md_out.read_text(encoding="utf-8"))

    def test_12_engine_only_detects_stale_map_symbol(self) -> None:
        """Verify engine-only mode (CI without Android checkout) catches stale .map exports."""
        with tempfile.TemporaryDirectory() as td:
            eng, _, _ = _build_full_synthetic_repos(Path(td), stage_all_12=False)
            map_file = eng / "src/harmony_jni.map"
            map_file.write_text(
                map_file.read_text(encoding="utf-8").replace(
                    "JNI_OnUnload;",
                    "JNI_OnUnload;\n    Java_com_harmony_qwen4_engine_HarmonyNative_staleGhost;",
                ),
                encoding="utf-8",
            )
            rc = vabi.main(["--engine-root", str(eng)])
            self.assertEqual(rc, 1)

    def test_13_check_asm_dir_rejects_colliding_basename_and_wrong_target(self) -> None:
        """[P1-1] Verify --check-asm-dir cannot validate img_dsp_* using dsp_* receipts."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng, andr, _ = _build_full_synthetic_repos(root, stage_all_12=True)
            rec_dir = root / "receipts"
            rec_dir.mkdir()
            # Plant ONLY the 3 colliding LLM receipts (check_asm_{v81,v79,v85}.json) — 0 image receipts!
            for arch in ("v81", "v79", "v85"):
                src_r = eng / f"dsp/build/check_asm_{arch}.json"
                (rec_dir / f"check_asm_{arch}.json").write_text(src_r.read_text(encoding="utf-8"), encoding="utf-8")
            rc = vabi.main([
                "--engine-root", str(eng),
                "--android-root", str(andr),
                "--verify-binaries",
                "--require-all-12",
                "--require-check-asm",
                "--check-asm-dir", str(rec_dir),
            ])
            self.assertEqual(rc, 1)

            # Even if misnamed as img_dsp_v81.json, an LLM receipt ("target": "dsp/build/libq4_dsp_skel.so") MUST fail!
            llm_rec = json.loads((eng / "dsp/build/check_asm_v81.json").read_text(encoding="utf-8"))
            llm_rec.pop("elf_sha256", None)  # mimic real check_asm.py JSON output
            dspec_img = vabi.DSP_SKEL_SPECS[3]  # img_dsp_v81
            res = vabi.validate_check_asm_receipt(dspec_img, llm_rec)
            self.assertFalse(res.passed)
            self.assertTrue(any("target mismatch" in f for f in res.failures), res.failures)

    def test_14_deleted_main_assets_engine_version_fails_closed(self) -> None:
        """[P1-2] Deleting app/src/main/assets/ENGINE_VERSION.json MUST fail closed."""
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=True)
            (andr / "app/src/main/assets/ENGINE_VERSION.json").unlink()
            res = vabi.check_engine_version_parity(
                android_root=andr,
                engine_root=eng,
                verify_binaries=True,
                require_all_12=True,
                expected_tag="v4.2.0",
            )
            self.assertFalse(res.passed)
            self.assertTrue(
                any("Missing required dual-copy app/src/main/assets/ENGINE_VERSION.json" in f for f in res.failures),
                res.failures,
            )

    def test_15_p2_stv_protected_export_kotlin_chars_multiline_and_9_hazards(self) -> None:
        """[P2-1/2/3] Verify STV_PROTECTED export detection, Kotlin char literals/multiline return, 9 hazards & frame>4096."""
        # P2-1: STV_PROTECTED (st_other=3) leaked export detected by pure-Python ELF64 parser
        spec = vabi.JNI_BRIDGE_SPECS[0]
        raw_so = bytearray(
            vabi.build_synthetic_elf64_arm64(
                soname=spec.so_filename,
                exported_syms=[f"{spec.jni_symbol_prefix}nativePing", "leaked_protected_fn", "JNI_OnLoad", "JNI_OnUnload"],
            )
        )
        # Patch st_other = 3 (STV_PROTECTED) on exported dynsym entry #2 (leaked_protected_fn)
        # Section header 3 is .dynsym; read its sh_offset from ELF64 header
        import struct
        shoff = struct.unpack_from("<Q", raw_so, 40)[0]
        dynsym_off = struct.unpack_from("<Q", raw_so, shoff + 3 * 64 + 24)[0]
        # Entry 0=UNDEF, 1=nativePing, 2=leaked_protected_fn; st_other is at byte +5 of 24-byte entry
        raw_so[dynsym_off + 2 * 24 + 5] = 3
        with tempfile.TemporaryDirectory() as td:
            p_so = Path(td) / "prot.so"
            p_so.write_bytes(bytes(raw_so))
            r_so = vabi.audit_arm64_jni_so(spec, p_so, {f"{spec.jni_symbol_prefix}nativePing"}, nm_bin=None)
            self.assertFalse(r_so.passed)
            self.assertTrue(any("leaked_protected_fn" in f for f in r_so.failures), r_so.failures)

            # P2-2: Kotlin char literals ('"', '}') and multiline `: Long` return type
            kt = Path(td) / "CharTest.kt"
            _write(
                kt,
                'package com.harmony.qwen4.demo\n'
                'object CharTest {\n'
                '    private val q = \'"\'\n'
                '    private val b = \'}\'\n'
                '    init { System.loadLibrary("harmony_demo") }\n'
                '    @JvmStatic external fun nativeMultiline(\n'
                '        a: Int,\n'
                '    )\n'
                '        : Long\n'
                '}\n',
            )
            kp = vabi.parse_kotlin_external_funs(kt)
            self.assertEqual(len(kp["methods"]), 1)
            self.assertEqual(kp["methods"][0].symbol, "Java_com_harmony_qwen4_demo_CharTest_nativeMultiline")
            self.assertEqual(kp["methods"][0].return_jni_type, "jlong")
            self.assertEqual(kp["methods"][0].param_jni_types, ("jint",))

            # P2-3: Missing 9th hazard key & stack_frame_bytes > 4096 fail closed
            dspec = vabi.DSP_SKEL_SPECS[0]
            bad_hz = {k: 0 for k in vabi.CHECK_ASM_HAZARD_KEYS[:-1]}  # missing use_after_deallocframe
            rep = {
                "target": "dsp/build/libq4_dsp_skel.so",
                "passed": True,
                "elf_arch_code": "0x81",
                "elf_needed_libs": [],
                "src_errata_errors": [],
                "missing_asm_symbols": [],
                "total_functions": 100,
                "hazard_summary": bad_hz,
                "all_functions": [{"name": "huge_fn", "stack_frame_bytes": 4224}],
            }
            r_rec = vabi.validate_check_asm_receipt(dspec, rep)
            self.assertFalse(r_rec.passed)
            joined = "\n".join(r_rec.failures)
            self.assertIn("use_after_deallocframe", joined)
            self.assertIn("4096B", joined)

    def test_16_strict_env_contract_standalone_include_comments_and_missing_both(self) -> None:
        """[#326-5.1] --strict-env-contract runs standalone, strips comments, scans include/, fails on missing_both & engine-only."""
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=False)
            # Standalone --strict-env-contract WITHOUT --check-env-contract MUST run and fail on unwired vars!
            rc_missing = vabi.main([
                "--engine-root", str(eng),
                "--android-root", str(andr),
                "--strict-env-contract",
            ])
            self.assertEqual(rc_missing, 1)

            # Comments containing env-var names MUST be ignored; include/*.h MUST be scanned!
            all_vars = [v for vs in vabi.V42_ENV_CONTRACT.values() for v in vs]
            _write(
                eng / "include/v42_env_keys.h",
                "\n".join(f'static const char *k_{i} = "{v}";' for i, v in enumerate(all_vars)) + "\n",
            )
            # Comment out the last variable in Android -> MUST STILL FAIL strict check (engine-only)!
            _write(
                andr / "app/src/main/java/com/harmony/qwen4/service/AllEnvs.kt",
                "\n".join(
                    (f'// val k{i} = "{v}"' if i == len(all_vars) - 1 else f'val k{i} = "{v}"')
                    for i, v in enumerate(all_vars)
                ) + "\n",
            )
            r_commented = vabi.check_env_contract(eng, andr, strict=True)
            self.assertFalse(r_commented.passed)
            self.assertTrue(
                any(all_vars[-1] in f and "read in Engine, NOT set in Android" in f for f in r_commented.failures),
                r_commented.failures,
            )

            # Uncomment all vars -> strict passes 100% (proving include/ was scanned!).
            _write(
                andr / "app/src/main/java/com/harmony/qwen4/service/AllEnvs.kt",
                "\n".join(f'val k{i} = "{v}"' for i, v in enumerate(all_vars)) + "\n",
            )
            rc_ok = vabi.main([
                "--engine-root", str(eng),
                "--android-root", str(andr),
                "--strict-env-contract",
            ])
            self.assertEqual(rc_ok, 0)

            # Passing --strict-env-contract WITHOUT --android-root MUST fail closed!
            rc_no_andr = vabi.main([
                "--engine-root", str(eng),
                "--strict-env-contract",
            ])
            self.assertEqual(rc_no_andr, 1)

    def test_17_section_stripped_elf_uses_pt_dynamic_and_fails_closed_without_dynamic(self) -> None:
        """[#326-5.2] Stripped ELFs (e_shnum=0) parse PT_DYNAMIC cleanly and fail closed when PT_DYNAMIC is absent."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = vabi.JNI_BRIDGE_SPECS[0]
            exp_java = {f"{spec.jni_symbol_prefix}nativePing"}

            # 1) Valid section-stripped ELF64 with PT_DYNAMIC + DT_HASH passes!
            stripped_ok = tmp / "stripped_ok.so"
            stripped_ok.write_bytes(
                vabi.build_synthetic_elf64_arm64(
                    soname=spec.so_filename,
                    exported_syms=[f"{spec.jni_symbol_prefix}nativePing", "JNI_OnLoad", "JNI_OnUnload"],
                    strip_sections=True,
                )
            )
            r_ok = vabi.audit_arm64_jni_so(spec, stripped_ok, exp_java, nm_bin=None)
            self.assertTrue(r_ok.passed, r_ok.failures)

            # 2) Section-stripped ELF64 with vendor DT_NEEDED caught via PT_DYNAMIC!
            stripped_vendor = tmp / "stripped_vendor.so"
            stripped_vendor.write_bytes(
                vabi.build_synthetic_elf64_arm64(
                    soname=spec.so_filename,
                    exported_syms=[f"{spec.jni_symbol_prefix}nativePing", "JNI_OnLoad", "JNI_OnUnload"],
                    needed=("libc.so", "libcdsprpc.so"),
                    strip_sections=True,
                )
            )
            r_v = vabi.audit_arm64_jni_so(spec, stripped_vendor, exp_java, nm_bin=None)
            self.assertFalse(r_v.passed)
            self.assertTrue(any("libcdsprpc.so" in f for f in r_v.failures), r_v.failures)

            # 3) Section-stripped ELF64 with NO PT_DYNAMIC MUST fail closed!
            stripped_nodyn = tmp / "stripped_nodyn.so"
            stripped_nodyn.write_bytes(
                vabi.build_synthetic_elf64_arm64(
                    soname=spec.so_filename,
                    exported_syms=[f"{spec.jni_symbol_prefix}nativePing", "JNI_OnLoad", "JNI_OnUnload"],
                    strip_sections=True,
                    omit_pt_dynamic=True,
                )
            )
            r_nd = vabi.audit_arm64_jni_so(spec, stripped_nodyn, exp_java, nm_bin=None)
            self.assertFalse(r_nd.passed)
            self.assertTrue(any("missing dynamic table" in f for f in r_nd.failures), r_nd.failures)

            # 4) Section-stripped ELF32 Hexagon: PT_DYNAMIC catches DT_NEEDED; omitting PT_DYNAMIC fails closed!
            dspec = vabi.DSP_SKEL_SPECS[0]
            dsp_ok = tmp / "dsp_stripped_ok.so"
            dsp_ok.write_bytes(vabi.build_synthetic_elf32_hexagon(e_flags=0x81, needed=(), strip_sections=True))
            self.assertTrue(vabi.audit_hexagon_dsp_so(dspec, dsp_ok).passed)

            dsp_bad = tmp / "dsp_stripped_needed.so"
            dsp_bad.write_bytes(vabi.build_synthetic_elf32_hexagon(e_flags=0x81, needed=("libc.so",), strip_sections=True))
            r_db = vabi.audit_hexagon_dsp_so(dspec, dsp_bad)
            self.assertFalse(r_db.passed)
            self.assertTrue(any("0 DT_NEEDED" in f for f in r_db.failures), r_db.failures)

            dsp_nodyn = tmp / "dsp_stripped_nodyn.so"
            dsp_nodyn.write_bytes(
                vabi.build_synthetic_elf32_hexagon(e_flags=0x81, needed=(), strip_sections=True, omit_pt_dynamic=True)
            )
            r_dn = vabi.audit_hexagon_dsp_so(dspec, dsp_nodyn)
            self.assertFalse(r_dn.passed)
            self.assertTrue(any("missing dynamic table" in f for f in r_dn.failures), r_dn.failures)

    def test_18_forbids_bare_star_wildcard_in_map_global(self) -> None:
        """[#326-5.3] Bare '*' in version script global: MUST fail closed in both cross-repo and engine-only modes."""
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=False)
            _write(eng / "src/harmony_jni.map", "{\n  global:\n    *;\n  local:\n    *;\n};\n")
            results, _ = vabi.check_static_jni_3way_parity(eng, andr)
            eng_res = [r for r in results if r.name == "jni_3way:harmony_engine"][0]
            self.assertFalse(eng_res.passed)
            self.assertTrue(any("bare '*'" in f for f in eng_res.failures), eng_res.failures)
            self.assertEqual(vabi.main(["--engine-root", str(eng)]), 1)

    def test_19_16kb_pt_load_multiples_and_offset_vaddr_congruence(self) -> None:
        """[#326-5.4] Accept 0x10000 (64KB multiple of 16KB), reject non-multiples & p_offset % 16K != p_vaddr % 16K."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = vabi.JNI_BRIDGE_SPECS[0]
            exp_java = {f"{spec.jni_symbol_prefix}nativePing"}
            syms = [f"{spec.jni_symbol_prefix}nativePing", "JNI_OnLoad", "JNI_OnUnload"]

            # 0x10000 (64KB) with congruent offset/vaddr passes!
            so_64k = tmp / "ok_64k.so"
            so_64k.write_bytes(vabi.build_synthetic_elf64_arm64(spec.so_filename, syms, pt_load_align=0x10000))
            self.assertTrue(vabi.audit_arm64_jni_so(spec, so_64k, exp_java, nm_bin=None).passed)

            # 0x6000 (not a multiple of 0x4000) and 0xC000 (multiple of 0x4000 but NOT a power of 2!) fail!
            so_24k = tmp / "bad_24k.so"
            so_24k.write_bytes(vabi.build_synthetic_elf64_arm64(spec.so_filename, syms, pt_load_align=0x6000))
            r_24k = vabi.audit_arm64_jni_so(spec, so_24k, exp_java, nm_bin=None)
            self.assertFalse(r_24k.passed)
            self.assertTrue(any("Non-16KB PT_LOAD alignment" in f for f in r_24k.failures), r_24k.failures)

            so_48k = tmp / "bad_48k.so"
            so_48k.write_bytes(vabi.build_synthetic_elf64_arm64(spec.so_filename, syms, pt_load_align=0xC000))
            r_48k = vabi.audit_arm64_jni_so(spec, so_48k, exp_java, nm_bin=None)
            self.assertFalse(r_48k.passed)
            self.assertTrue(any("Non-16KB PT_LOAD alignment" in f for f in r_48k.failures), r_48k.failures)

            # p_align=0x4000 but p_offset=0, p_vaddr=0x1000 (non-congruent mod 16KB!) MUST fail!
            so_incong = tmp / "bad_congruence.so"
            so_incong.write_bytes(
                vabi.build_synthetic_elf64_arm64(
                    spec.so_filename, syms, pt_load_align=0x4000, pt_load_offset=0, pt_load_vaddr=0x1000
                )
            )
            r_ic = vabi.audit_arm64_jni_so(spec, so_incong, exp_java, nm_bin=None)
            self.assertFalse(r_ic.passed)
            self.assertTrue(any("congruence mismatch" in f for f in r_ic.failures), r_ic.failures)

    def test_20_kotlin_external_modifiers_and_braceless_class_pending_scope_reset(self) -> None:
        """[#326-5.5] Modifier-tolerant `external` parsing + brace-less class does not hijack following scope."""
        with tempfile.TemporaryDirectory() as td:
            andr = Path(td)
            kt = andr / "app/src/main/java/com/harmony/qwen4/demo/ModNative.kt"
            _write(
                kt,
                'package com.harmony.qwen4.demo\n'
                'data class PlainDto(val x: Int, val y: String)\n'
                'object ModNative {\n'
                '    private const val LIB = "harmony_mod"\n'
                '    init { System.loadLibrary(LIB) }\n'
                '    data class InnerDto(val id: Long)\n'
                '    @JvmStatic external synchronized fun nativeSync(a: Int): Long\n'
                '    external private fun nativePriv(s: String?): Boolean\n'
                '}\n',
            )
            by_lib, errs = vabi.discover_android_kotlin_bridges(andr)
            self.assertEqual(errs, [])
            self.assertIn("harmony_mod", by_lib)
            syms = {m.symbol: m for m in by_lib["harmony_mod"]["methods"]}
            self.assertIn("Java_com_harmony_qwen4_demo_ModNative_nativeSync", syms)
            self.assertIn("Java_com_harmony_qwen4_demo_ModNative_nativePriv", syms)
            self.assertEqual(syms["Java_com_harmony_qwen4_demo_ModNative_nativeSync"].return_jni_type, "jlong")
            self.assertEqual(syms["Java_com_harmony_qwen4_demo_ModNative_nativePriv"].param_jni_types, ("jstring",))

    def test_21_engine_only_scope_warning_and_require_android_root_409(self) -> None:
        """Issue #409: engine-only mode emits explicit scope warning; --require-android-root fails closed."""
        with tempfile.TemporaryDirectory() as td:
            eng, andr, _ = _build_full_synthetic_repos(Path(td), stage_all_12=False)
            out_j = Path(td) / "eng_only.json"
            rc = vabi.main(["--engine-root", str(eng), "--json", str(out_j)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_j.read_text(encoding="utf-8"))
            scope_checks = [c for c in rep["checks"] if c["name"] == "jni_3way:scope_notice"]
            self.assertEqual(len(scope_checks), 1)
            self.assertTrue(scope_checks[0]["warnings"], "expected explicit warning when --android-root omitted")
            # Fail closed when --require-android-root is passed without --android-root
            self.assertEqual(vabi.main(["--engine-root", str(eng), "--require-android-root"]), 1)
            # Pass cleanly when both --android-root and --require-android-root are provided
            self.assertEqual(
                vabi.main(["--engine-root", str(eng), "--android-root", str(andr), "--require-android-root"]),
                0,
            )


if __name__ == "__main__":
    unittest.main()
