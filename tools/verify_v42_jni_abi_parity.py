#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Harmony v4.2.0 Automated Engine <-> Android APK JNI ABI & 12-Binary Staging Verifier.

Fail-closed cross-repo verification gate locking `midhatn/harmony-hexagon-v81`
(Engine) and `midhatn/harmony-android` (APK) for 100% APK-only v4.2.0 delivery:

  1. Kotlin `external fun` <-> C `JNIEXPORT` <-> Linker `.map` 3-Way Parity:
       - Auto-discovers every non-test `external fun` declaration in the Android
         source tree (`HarmonyNative`, `HarmonyImageNative`, `WaraqaNativeBridge`,
         `ReflexNativeBridge`, `HarmonyAudioNative`, `HarmonyAvVideoNative`, plus
         any newly added native bridge).
       - Verifies exact 1:1 JNI symbol name parity, exact parameter count, exact
         JNI parameter & return C-type parity, and linker `.map` visibility
         coverage (`LEGACY_JNI_SIG_DIFF == 0`).
  2. All 6 ARM64 Android `.so` Binary Audits (Pure-Python ELF64 + optional `nm -D`):
       - `libharmony_engine.so`, `libharmony_image_engine.so`,
         `libharmony_ocr_engine.so`, `libharmony_reflex_engine.so`,
         `libharmony_audio_engine.so`, `libharmony_av_video_engine.so`.
       - Enforces `EM_AARCH64`, `ET_DYN`, 100% `PT_LOAD p_align == 0x4000` (16 KB),
         0 vendor `DT_NEEDED` (strict NDK allowlist), 0 `DT_RUNPATH`/`DT_RPATH`,
         exact `DT_SONAME`, `__stack_chk_fail` stack canary, 0 missing Kotlin
         exports, and 0 leaked non-JNI dynamic exports (cross-checked against
         `llvm-nm -D --defined-only` / `nm -D --defined-only` when available).
  3. All 6 Hexagon DSP Skeleton `.so` Audits + `check_asm.py` Receipt Gate:
       - `dsp_v81`/`dsp_v79`/`dsp_v85` (`libq4_dsp_skel*.so`) and
         `img_dsp_v81`/`img_dsp_v79`/`img_dsp_v85` (`libq4_img_skel*.so`).
       - Pure-Python ELF32 Hexagon check (`EM_HEXAGON=164`, `ET_DYN`, exact
         `e_flags` `0x79`/`0x81`/`0x85`, `0` `DT_NEEDED`) plus strict
         `check_asm.py` JSON receipt validation (all 9 `hazard_summary` fields
         == 0, `passed == True`, `elf_needed_libs == []`, `src_errata_errors == []`).
  4. `ENGINE_VERSION.json` Schema, Dual-Copy & Cryptographic SHA-256 Parity:
       - Matches `app/build.gradle.kts:verifyStagedEngineSha256` 1:1: schema
         validation for all 12 native binary pins + `waraqa_ocr_model`, root vs
         `app/src/main/assets/ENGINE_VERSION.json` byte parity, live SHA-256 &
         `size_bytes` verification of staged binaries, engine-vs-staged hash
         equality, and fail-closed rejection of unexpected/unpinned `.so`/`.q4ocr`.
  5. Cross-Repo Environment-Variable Contract Audit (`V42_ENGINE_APK_ABI_CONTRACT`):
       - Audits Domain 1 (`HARMONY_IMG_*`), Domain 2 (`Q4_HKV_*`, `Q4_KV_AEAD`,
         `HARMONY_STRICT_FASTPATH`), and Domain 3 (`HARMONY_VOICE_NPU_OFFLOAD`,
         `HARMONY_AUDIO_DSP_LIB_DIR`) presence across Android and Engine trees.

Usage:
  python3 -B tools/verify_v42_jni_abi_parity.py --self-test
  python3 -B tools/verify_v42_jni_abi_parity.py --engine-root . --android-root ../harmony-android
  python3 -B tools/verify_v42_jni_abi_parity.py --engine-root . --android-root ../harmony-android \\
      --verify-binaries --require-all-12 --expected-tag v4.2.0 --json out/abi_parity.json
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Constants: ELF, ABI, 12-Binary Staging Table & Contract Keys
# ---------------------------------------------------------------------------

ELF_MAGIC = b"\x7fELF"
ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1
ET_DYN = 3
EM_AARCH64 = 183
EM_HEXAGON = 164
PT_LOAD = 1
PT_DYNAMIC = 2
SHT_DYNAMIC = 6
SHT_DYNSYM = 11
DT_NULL = 0
DT_NEEDED = 1
DT_HASH = 4
DT_STRTAB = 5
DT_SYMTAB = 6
DT_STRSZ = 10
DT_SYMENT = 11
DT_SONAME = 14
DT_RPATH = 15
DT_RUNPATH = 29
DT_GNU_HASH = 0x6FFFFEF5
PAGE_ALIGN_16K = 0x4000

NDK_ALLOWED_NEEDED: Set[str] = {
    "libc.so",
    "libm.so",
    "libdl.so",
    "liblog.so",
    "libandroid.so",
}

CHECK_ASM_HAZARD_KEYS: Tuple[str, ...] = (
    "inner_hvx_spills",
    "hot_allocframe_ge_0xf80",
    "xqf32_untyped",
    "cur_qf32_lt_v81",
    "raw_qf16_5082",
    "dcache_stride_gt64",
    "dcache_missing_syncht",
    "hvx_stack_oob_load",
    "use_after_deallocframe",
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class JniBridgeSpec:
    artifact_key: str
    lib_name: str               # argument to System.loadLibrary(...)
    so_filename: str            # lib<lib_name>.so
    local_relpath: str          # in engine repo
    stage_relpath: str          # in android repo
    c_relpath: str              # C JNI source in engine repo
    map_relpath: str            # linker version script in engine repo
    kotlin_class_fqn: str       # e.g. com.harmony.qwen4.engine.HarmonyNative
    jni_symbol_prefix: str      # e.g. Java_com_harmony_qwen4_engine_HarmonyNative_
    require_onload_unload: bool
    required_artifact: bool = True


@dataclass(frozen=True)
class DspSkelSpec:
    artifact_key: str
    filename: str
    local_relpath: str
    stage_relpath: str
    arch: str                   # v79 | v81 | v85
    expected_eflags: int        # 0x79 | 0x81 | 0x85
    expected_arch_code: str     # "0x79" | "0x81" | "0x85"
    receipt_relpath: str        # default check_asm JSON path inside engine repo
    asm_dir: str
    src_dir: str
    required_artifact: bool


JNI_BRIDGE_SPECS: Tuple[JniBridgeSpec, ...] = (
    JniBridgeSpec(
        artifact_key="jni_arm64",
        lib_name="harmony_engine",
        so_filename="libharmony_engine.so",
        local_relpath="src/build/libharmony_engine.so",
        stage_relpath="app/src/main/jniLibs/arm64-v8a/libharmony_engine.so",
        c_relpath="src/android_jni.c",
        map_relpath="src/harmony_jni.map",
        kotlin_class_fqn="com.harmony.qwen4.engine.HarmonyNative",
        jni_symbol_prefix="Java_com_harmony_qwen4_engine_HarmonyNative_",
        require_onload_unload=True,
        required_artifact=True,
    ),
    JniBridgeSpec(
        artifact_key="img_jni_arm64",
        lib_name="harmony_image_engine",
        so_filename="libharmony_image_engine.so",
        local_relpath="src_img/build/libharmony_image_engine.so",
        stage_relpath="app/src/main/jniLibs/arm64-v8a/libharmony_image_engine.so",
        c_relpath="src_img/q4_img_jni.c",
        map_relpath="src_img/harmony_image_jni.map",
        kotlin_class_fqn="com.harmony.qwen4.service.HarmonyImageNative",
        jni_symbol_prefix="Java_com_harmony_qwen4_service_HarmonyImageNative_",
        require_onload_unload=True,
        required_artifact=True,
    ),
    JniBridgeSpec(
        artifact_key="ocr_jni_arm64",
        lib_name="harmony_ocr_engine",
        so_filename="libharmony_ocr_engine.so",
        local_relpath="src_ocr/build/libharmony_ocr_engine.so",
        stage_relpath="app/src/main/jniLibs/arm64-v8a/libharmony_ocr_engine.so",
        c_relpath="src_ocr/harmony_ocr_jni.c",
        map_relpath="src_ocr/harmony_ocr_jni.map",
        kotlin_class_fqn="com.harmony.qwen4.ocr.WaraqaNativeBridge",
        jni_symbol_prefix="Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_",
        require_onload_unload=True,
        required_artifact=True,
    ),
    JniBridgeSpec(
        artifact_key="reflex_jni_arm64",
        lib_name="harmony_reflex_engine",
        so_filename="libharmony_reflex_engine.so",
        local_relpath="src_reflex/build/libharmony_reflex_engine.so",
        stage_relpath="app/src/main/jniLibs/arm64-v8a/libharmony_reflex_engine.so",
        c_relpath="src_reflex/harmony_reflex_jni.c",
        map_relpath="src_reflex/harmony_reflex_jni.map",
        kotlin_class_fqn="com.harmony.qwen4.reflex.ReflexNativeBridge",
        jni_symbol_prefix="Java_com_harmony_qwen4_reflex_ReflexNativeBridge_",
        require_onload_unload=True,
        required_artifact=True,
    ),
    JniBridgeSpec(
        artifact_key="audio_jni_arm64",
        lib_name="harmony_audio_engine",
        so_filename="libharmony_audio_engine.so",
        local_relpath="src_audio/build/libharmony_audio_engine.so",
        stage_relpath="app/src/main/jniLibs/arm64-v8a/libharmony_audio_engine.so",
        c_relpath="src_audio/q4_audio_jni.c",
        map_relpath="src_audio/harmony_audio_jni.map",
        kotlin_class_fqn="com.harmony.qwen4.service.HarmonyAudioNative",
        jni_symbol_prefix="Java_com_harmony_qwen4_service_HarmonyAudioNative_",
        require_onload_unload=False,
        required_artifact=True,
    ),
    JniBridgeSpec(
        artifact_key="av_video_jni_arm64",
        lib_name="harmony_av_video_engine",
        so_filename="libharmony_av_video_engine.so",
        local_relpath="src_audio/build/libharmony_av_video_engine.so",
        stage_relpath="app/src/main/jniLibs/arm64-v8a/libharmony_av_video_engine.so",
        c_relpath="src_audio/q4_av_video_jni.c",
        map_relpath="src_audio/harmony_av_video_jni.map",
        kotlin_class_fqn="com.harmony.qwen4.service.HarmonyAvVideoNative",
        jni_symbol_prefix="Java_com_harmony_qwen4_service_HarmonyAvVideoNative_",
        require_onload_unload=False,
        required_artifact=True,
    ),
)

DSP_SKEL_SPECS: Tuple[DspSkelSpec, ...] = (
    DspSkelSpec(
        artifact_key="dsp_v81",
        filename="libq4_dsp_skel.so",
        local_relpath="dsp/build/libq4_dsp_skel.so",
        stage_relpath="app/src/main/assets/hexagon/v81/libq4_dsp_skel.so",
        arch="v81",
        expected_eflags=0x81,
        expected_arch_code="0x81",
        receipt_relpath="dsp/build/check_asm_v81.json",
        asm_dir="dsp/asm",
        src_dir="dsp",
        required_artifact=True,
    ),
    DspSkelSpec(
        artifact_key="dsp_v79",
        filename="libq4_dsp_skel_v79.so",
        local_relpath="dsp/build/libq4_dsp_skel_v79.so",
        stage_relpath="app/src/main/assets/hexagon/v79/libq4_dsp_skel.so",
        arch="v79",
        expected_eflags=0x79,
        expected_arch_code="0x79",
        receipt_relpath="dsp/build/check_asm_v79.json",
        asm_dir="dsp/asm",
        src_dir="dsp",
        required_artifact=False,
    ),
    DspSkelSpec(
        artifact_key="dsp_v85",
        filename="libq4_dsp_skel_v85.so",
        local_relpath="dsp/build/libq4_dsp_skel_v85.so",
        stage_relpath="app/src/main/assets/hexagon/v85/libq4_dsp_skel_v85.so",
        arch="v85",
        expected_eflags=0x85,
        expected_arch_code="0x85",
        receipt_relpath="dsp/build/check_asm_v85.json",
        asm_dir="dsp/asm",
        src_dir="dsp",
        required_artifact=False,
    ),
    DspSkelSpec(
        artifact_key="img_dsp_v81",
        filename="libq4_img_skel.so",
        local_relpath="dsp_img/build/libq4_img_skel.so",
        stage_relpath="app/src/main/assets/hexagon/v81/libq4_img_skel.so",
        arch="v81",
        expected_eflags=0x81,
        expected_arch_code="0x81",
        receipt_relpath="dsp_img/build/check_asm_v81.json",
        asm_dir="dsp_img/asm",
        src_dir="dsp_img",
        required_artifact=True,
    ),
    DspSkelSpec(
        artifact_key="img_dsp_v79",
        filename="libq4_img_skel_v79.so",
        local_relpath="dsp_img/build/libq4_img_skel_v79.so",
        stage_relpath="app/src/main/assets/hexagon/v79/libq4_img_skel.so",
        arch="v79",
        expected_eflags=0x79,
        expected_arch_code="0x79",
        receipt_relpath="dsp_img/build/check_asm_v79.json",
        asm_dir="dsp_img/asm",
        src_dir="dsp_img",
        required_artifact=False,
    ),
    DspSkelSpec(
        artifact_key="img_dsp_v85",
        filename="libq4_img_skel_v85.so",
        local_relpath="dsp_img/build/libq4_img_skel_v85.so",
        stage_relpath="app/src/main/assets/hexagon/v85/libq4_img_skel_v85.so",
        arch="v85",
        expected_eflags=0x85,
        expected_arch_code="0x85",
        receipt_relpath="dsp_img/build/check_asm_v85.json",
        asm_dir="dsp_img/asm",
        src_dir="dsp_img",
        required_artifact=False,
    ),
)

# Canonical v4.2.0 Engine <-> APK Environment-Variable Contract
V42_ENV_CONTRACT: Dict[str, Tuple[str, ...]] = {
    "domain1_flux2_image": (
        "HARMONY_IMG_DIT_CACHE_MB",
        "HARMONY_IMG_DISABLE_GPU_VAE",
        "HARMONY_IMG_CANVAS_PATH",
        "HARMONY_IMG_MASK_PATH",
        "HARMONY_IMG_SNAPBACK_LOCK",
        "HARMONY_IMG_DENOISE",
        "HARMONY_IMG_DIFF_DIFFUSION",
        "HARMONY_IMG_MASK_FEATHER_PX",
        "HARMONY_IMG_FACEFIX",
        "HARMONY_IMG_FACEFIX_DENOISE",
        "HARMONY_IMG_STREAM_2SLOT",
        "HARMONY_IMG_VAE_TILED_BPB",
        "HARMONY_IMG_VAE_TILE_PX",
    ),
    "domain2_hkv_aead_perf": (
        "Q4_HKV_REFRESH_INTERVAL",
        "Q4_HKV_STAGGER",
        "Q4_HKV_DRIFT_TAU",
        "Q4_HKV_ALLOW_RI16",
        "Q4_KV_AEAD",
        "HARMONY_STRICT_FASTPATH",
    ),
    "domain3_voice_npu": (
        "HARMONY_VOICE_NPU_OFFLOAD",
        "HARMONY_AUDIO_DSP_LIB_DIR",
    ),
}

# Kotlin type -> canonical JNI C type
KOTLIN_TO_JNI_TYPE: Dict[str, str] = {
    "Unit": "void",
    "Boolean": "jboolean",
    "Byte": "jbyte",
    "Char": "jchar",
    "Short": "jshort",
    "Int": "jint",
    "Long": "jlong",
    "Float": "jfloat",
    "Double": "jdouble",
    "String": "jstring",
    "BooleanArray": "jbooleanArray",
    "ByteArray": "jbyteArray",
    "CharArray": "jcharArray",
    "ShortArray": "jshortArray",
    "IntArray": "jintArray",
    "LongArray": "jlongArray",
    "FloatArray": "jfloatArray",
    "DoubleArray": "jdoubleArray",
}


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class JniMethodDecl:
    symbol: str
    method_name: str
    return_jni_type: str
    param_jni_types: Tuple[str, ...]
    source_file: str
    line_no: int


@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str
    failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Generic Helpers
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> Tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest()


def strip_c_like_comments(text: str) -> str:
    """Strip /* ... */ and // ... comments while preserving line count & string literals."""
    out: List[str] = []
    i = 0
    n = len(text)
    in_str: Optional[str] = None
    while i < n:
        ch = text[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def jni_escape_ident(ident: str) -> str:
    """Escape a Java/Kotlin identifier component according to the JNI specification."""
    out: List[str] = []
    for ch in ident:
        if ch == "_":
            out.append("_1")
        elif ch == ";":
            out.append("_2")
        elif ch == "[":
            out.append("_3")
        elif ch == "$":
            out.append("_00024")
        elif ch == ".":
            out.append("_")
        else:
            out.append(ch)
    return "".join(out)


def kotlin_type_to_jni(raw_type: str) -> str:
    """Normalize a Kotlin type annotation (nullable, generic, qualified) to its JNI C type."""
    t = raw_type.strip()
    if not t:
        return "void"
    # Strip trailing nullability '?' and generic arguments '<...>'
    t = re.sub(r"<[^>]*>", "", t).strip()
    t = t.rstrip("?").strip()
    # Handle Array<...>
    if t.startswith("Array"):
        return "jobjectArray"
    # Handle qualified types like kotlin.Int or java.lang.String
    base = t.split(".")[-1]
    return KOTLIN_TO_JNI_TYPE.get(base, "jobject")


def _split_top_level_commas(s: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in s:
        if ch in "([<":
            depth += 1
            cur.append(ch)
        elif ch in ")]>":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(cur).strip()
            if item:
                parts.append(item)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _normalize_c_jni_type(raw_param: str) -> str:
    """Extract canonical JNI C type from a C parameter or return type string."""
    s = re.sub(r"\b(?:const|volatile|restrict|unsigned|signed)\b", "", raw_param).strip()
    # Remove pointer/array parameter name if present; JNI typedefs are single tokens (jint, jstring, void, etc.)
    tokens = [tok for tok in re.split(r"[\s\*]+", s) if tok]
    if not tokens:
        return "void"
    for tok in tokens:
        if tok == "void" or tok == "JNIEnv" or tok.startswith("j"):
            return tok
    return tokens[0]


# ---------------------------------------------------------------------------
# Layer 1: Kotlin `external fun` <-> C `JNIEXPORT` <-> `.map` Parsers
# ---------------------------------------------------------------------------

RE_KT_PACKAGE = re.compile(r"^\s*package\s+([A-Za-z0-9_.]+)", re.MULTILINE)
RE_KT_CONST_STR = re.compile(
    r'\bconst\s+val\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*String)?\s*=\s*"([^"]+)"'
)
RE_KT_LOAD_LIB = re.compile(r"\bSystem\.loadLibrary\s*\(\s*([^)]+?)\s*\)")
RE_KT_DECL = re.compile(
    r"\b(?:(companion\s+object)|(object|class|interface)\s+([A-Za-z_][A-Za-z0-9_]*))\b"
)
RE_KT_EXT_FUN = re.compile(
    r"\bexternal\b"
    r"(?:\s+(?:(?:public|private|internal|protected|inline|tailrec|operator|infix|suspend|"
    r"actual|expect|override|final|open|synchronized)\b|"
    r"@[A-Za-z_][A-Za-z0-9_.]*(?:\s*\([^)]*\))?))*"
    r"\s+fun\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
RE_KT_NON_BODY_DECL = re.compile(
    r"\b(?:fun|val|var|typealias|import|package)\b"
)


def parse_kotlin_external_funs(kt_path: Path) -> Dict[str, Any]:
    """Parse package, loaded library, and every `external fun` declaration in a Kotlin file."""
    raw = kt_path.read_text(encoding="utf-8", errors="replace")
    text = strip_c_like_comments(raw)

    m_pkg = RE_KT_PACKAGE.search(text)
    pkg = m_pkg.group(1) if m_pkg else ""

    const_strs: Dict[str, str] = {m.group(1): m.group(2) for m in RE_KT_CONST_STR.finditer(text)}
    loaded_libs: List[str] = []
    for m_lib in RE_KT_LOAD_LIB.finditer(text):
        arg = m_lib.group(1).strip()
        if len(arg) >= 2 and arg[0] == '"' and arg[-1] == '"':
            loaded_libs.append(arg[1:-1])
        elif arg in const_strs:
            loaded_libs.append(const_strs[arg])
        else:
            loaded_libs.append(arg)

    # Track enclosing object/class scope via brace depth
    # Each entry in scope_stack is (brace_depth_entered, name_or_None_for_companion)
    scope_stack: List[Tuple[int, Optional[str]]] = []
    pending_scope: Optional[Tuple[bool, Optional[str]]] = None  # (is_companion, name)
    brace_depth = 0
    paren_depth = 0
    methods: List[JniMethodDecl] = []

    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "'":
            # Skip Kotlin character literal (e.g. '"', '}', '\'', '\u0022')
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == "'":
                    i += 1
                    break
                if text[i] == "\n":
                    break
                i += 1
            continue

        if ch == '"':
            # Skip string literal (handles triple-quoted strings too)
            if text[i : i + 3] == '"""':
                end = text.find('"""', i + 3)
                i = n if end < 0 else end + 3
            else:
                i += 1
                while i < n:
                    if text[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if text[i] == '"':
                        i += 1
                        break
                    i += 1
            continue

        if ch == "(":
            paren_depth += 1
            i += 1
            continue

        if ch == ")":
            paren_depth = max(0, paren_depth - 1)
            i += 1
            continue

        if ch in (";", "=") and paren_depth == 0:
            pending_scope = None
            i += 1
            continue

        if ch == "{":
            brace_depth += 1
            if pending_scope is not None:
                is_comp, sname = pending_scope
                scope_stack.append((brace_depth, None if is_comp else sname))
                pending_scope = None
            i += 1
            continue

        if ch == "}":
            while scope_stack and scope_stack[-1][0] >= brace_depth:
                scope_stack.pop()
            brace_depth = max(0, brace_depth - 1)
            pending_scope = None
            i += 1
            continue

        # Check for external fun (modifier-tolerant, e.g. `external synchronized fun`, `external private fun`)
        if (
            ch == "e"
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
            and text[i : i + 8] == "external"
        ):
            m_ef = RE_KT_EXT_FUN.match(text, i)
            if m_ef:
                # Any brace-less class/object header before `external ... fun` has ended.
                if paren_depth == 0:
                    pending_scope = None
                line_no = text.count("\n", 0, i) + 1
                fname = m_ef.group(1)
                p_start = m_ef.end()
                depth = 1
                j = p_start
                while j < n and depth > 0:
                    if text[j] == "(":
                        depth += 1
                    elif text[j] == ")":
                        depth -= 1
                    j += 1
                params_raw = text[p_start : j - 1]
                # Parse optional return type `: Type` (including multiline `)\n    : Type`)
                ret_jni = "void"
                k = j
                while k < n and text[k] in " \t\r\n":
                    k += 1
                if k < n and text[k] == ":":
                    k += 1
                    while k < n and text[k] in " \t\r\n":
                        k += 1
                    r_start = k
                    while k < n and (text[k].isalnum() or text[k] in "_?.<>"):
                        k += 1
                    ret_jni = kotlin_type_to_jni(text[r_start:k])
                else:
                    k = j

                param_types: List[str] = []
                for p in _split_top_level_commas(params_raw):
                    # Drop default values `= ...` and leading annotations `@Foo `
                    p_no_def = p.split("=", 1)[0].strip()
                    if ":" in p_no_def:
                        ptype_str = p_no_def.split(":", 1)[1].strip()
                        param_types.append(kotlin_type_to_jni(ptype_str))

                # Resolve enclosing class/object FQN (skip companion object markers)
                class_parts = [nm for (_d, nm) in scope_stack if nm is not None]
                cls_jni = "$".join(class_parts)
                fqn = f"{pkg}.{cls_jni}" if (pkg and cls_jni) else (cls_jni or pkg)
                sym = (
                    "Java_"
                    + jni_escape_ident(fqn)
                    + "_"
                    + jni_escape_ident(fname)
                )
                methods.append(
                    JniMethodDecl(
                        symbol=sym,
                        method_name=fname,
                        return_jni_type=ret_jni,
                        param_jni_types=tuple(param_types),
                        source_file=str(kt_path),
                        line_no=line_no,
                    )
                )
                i = k
                continue

        # Reset brace-less pending_scope if another declaration starts outside constructor parens
        if (
            pending_scope is not None
            and paren_depth == 0
            and ch in ("f", "v", "t", "i", "p")
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            m_nb = RE_KT_NON_BODY_DECL.match(text, i)
            if m_nb:
                pending_scope = None
                i = m_nb.end()
                continue

        # Check for class / object / companion object headers
        if ch in ("c", "o", "i") and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            m_decl = RE_KT_DECL.match(text, i)
            if m_decl:
                if m_decl.group(1):
                    pending_scope = (True, None)
                else:
                    pending_scope = (False, m_decl.group(3))
                i = m_decl.end()
                continue

        i += 1

    return {
        "file": str(kt_path),
        "package": pkg,
        "loaded_libs": loaded_libs,
        "methods": methods,
    }


RE_C_JNIEXPORT = re.compile(
    r"\bJNIEXPORT\s+([A-Za-z0-9_\s\*]+?)\s+JNICALL\s+(Java_[A-Za-z0-9_]+|JNI_OnLoad|JNI_OnUnload)\s*\(",
    re.MULTILINE,
)


def parse_c_jni_exports(c_path: Path) -> Dict[str, Any]:
    """Parse every `JNIEXPORT ... JNICALL Java_*` and `JNI_OnLoad`/`JNI_OnUnload` in a C file."""
    raw = c_path.read_text(encoding="utf-8", errors="replace")
    text = strip_c_like_comments(raw)

    methods: Dict[str, JniMethodDecl] = {}
    has_onload = False
    has_onunload = False
    duplicates: List[str] = []

    n = len(text)
    for m in RE_C_JNIEXPORT.finditer(text):
        ret_raw = m.group(1).strip()
        sym = m.group(2).strip()
        line_no = text.count("\n", 0, m.start()) + 1

        if sym == "JNI_OnLoad":
            has_onload = True
            continue
        if sym == "JNI_OnUnload":
            has_onunload = True
            continue

        # Find matching ')'
        p_start = m.end()
        depth = 1
        j = p_start
        while j < n and depth > 0:
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
            j += 1
        params_raw = text[p_start : j - 1]
        raw_params = _split_top_level_commas(params_raw)
        # Skip leading (JNIEnv *env, jclass|jobject clazz)
        user_params: List[str] = []
        if len(raw_params) >= 2:
            for rp in raw_params[2:]:
                user_params.append(_normalize_c_jni_type(rp))

        decl = JniMethodDecl(
            symbol=sym,
            method_name=sym.rsplit("_", 1)[-1],
            return_jni_type=_normalize_c_jni_type(ret_raw),
            param_jni_types=tuple(user_params),
            source_file=str(c_path),
            line_no=line_no,
        )
        if sym in methods:
            duplicates.append(sym)
        methods[sym] = decl

    return {
        "file": str(c_path),
        "methods": methods,
        "has_onload": has_onload,
        "has_onunload": has_onunload,
        "duplicates": duplicates,
    }


def parse_version_script_map(map_path: Path) -> Dict[str, Any]:
    """Parse a GNU ld / lld version script `.map` file extracting `global:` patterns."""
    raw = map_path.read_text(encoding="utf-8", errors="replace")
    text = strip_c_like_comments(raw)
    m_glob = re.search(r"\bglobal\s*:(.*?)(?:\blocal\s*:|\})", text, re.DOTALL)
    patterns: List[str] = []
    if m_glob:
        for item in m_glob.group(1).split(";"):
            tok = item.strip()
            if tok:
                patterns.append(tok)
    has_local_hide = bool(re.search(r"\blocal\s*:\s*\*\s*;", text))
    return {
        "file": str(map_path),
        "global_patterns": patterns,
        "hides_local_star": has_local_hide,
    }


def symbol_matched_by_map(sym: str, global_patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(sym, pat) for pat in global_patterns)


# ---------------------------------------------------------------------------
# Layer 2 & Layer 3: Pure-Python ELF64 (ARM64) & ELF32 (Hexagon) Auditors
# ---------------------------------------------------------------------------

def _vaddr_to_offset(vaddr: int, pt_loads: Sequence[Dict[str, int]]) -> Optional[int]:
    """Map an ELF virtual address to a file offset using PT_LOAD segments."""
    for seg in pt_loads:
        seg_va = seg["vaddr"]
        seg_fsz = seg["filesz"]
        if seg_va <= vaddr < seg_va + seg_fsz:
            return seg["offset"] + (vaddr - seg_va)
    return None


def parse_elf64_arm64(data: bytes) -> Dict[str, Any]:
    """Parse an ARM64 Android ELF64 little-endian shared library cleanly without external tools.

    Supports both section-headered and section-header-stripped (PT_DYNAMIC-only) ELFs,
    failing closed when neither SHT_DYNAMIC nor PT_DYNAMIC is present.
    """
    if len(data) < 64 or data[:4] != ELF_MAGIC:
        raise ValueError("Not an ELF file")
    if data[4] != ELFCLASS64 or data[5] != ELFDATA2LSB:
        raise ValueError(f"Expected ELF64 little-endian, got class={data[4]} data={data[5]}")

    (
        e_type,
        e_machine,
        _e_version,
        _e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        _e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        _e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)

    pt_loads: List[Dict[str, int]] = []
    pt_dynamics: List[Dict[str, int]] = []
    for idx in range(e_phnum):
        off = e_phoff + idx * e_phentsize
        if off + 56 > len(data):
            raise ValueError(f"Truncated ELF64 program header {idx}")
        p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_align = (
            struct.unpack_from("<IIQQQQQQ", data, off)
        )
        seg_info = {
            "flags": p_flags,
            "offset": p_offset,
            "vaddr": p_vaddr,
            "filesz": p_filesz,
            "memsz": p_memsz,
            "align": p_align,
        }
        if p_type == PT_LOAD:
            pt_loads.append(seg_info)
        elif p_type == PT_DYNAMIC:
            pt_dynamics.append(seg_info)

    sections: List[Tuple[int, ...]] = []
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        if off + 64 > len(data):
            raise ValueError(f"Truncated ELF64 section header {idx}")
        sections.append(struct.unpack_from("<IIQQQQIIQQ", data, off))

    def cstr(offset: int, limit: Optional[int] = None) -> str:
        if offset < 0 or offset >= len(data):
            return ""
        hi = len(data) if limit is None else min(len(data), limit)
        if offset >= hi:
            return ""
        end = data.find(b"\x00", offset, hi)
        if end < 0:
            end = hi
        return data[offset:end].decode("utf-8", "replace")

    needed: List[str] = []
    soname: Optional[str] = None
    runpath: List[str] = []
    exported_syms: List[str] = []
    imported_syms: List[str] = []
    has_dynamic = False
    has_dynsym = False

    for sh in sections:
        _nm, sh_type, _fl, _ad, sh_off, sh_sz, sh_link, _inf, _al, sh_ent = sh
        if sh_type == SHT_DYNAMIC and sh_ent >= 16 and 0 <= sh_link < len(sections):
            has_dynamic = True
            str_off = sections[sh_link][4]
            str_lim = str_off + sections[sh_link][5]
            for pos in range(sh_off, sh_off + sh_sz, sh_ent):
                if pos + 16 > len(data):
                    break
                d_tag, d_val = struct.unpack_from("<qQ", data, pos)
                if d_tag == DT_NULL:
                    break
                if d_tag == DT_NEEDED:
                    needed.append(cstr(str_off + d_val, str_lim))
                elif d_tag == DT_SONAME:
                    soname = cstr(str_off + d_val, str_lim)
                elif d_tag in (DT_RPATH, DT_RUNPATH):
                    runpath.append(cstr(str_off + d_val, str_lim))
        elif sh_type == SHT_DYNSYM and sh_ent >= 24 and 0 <= sh_link < len(sections):
            has_dynsym = True
            str_off = sections[sh_link][4]
            str_lim = str_off + sections[sh_link][5]
            for pos in range(sh_off, sh_off + sh_sz, sh_ent):
                if pos + 24 > len(data):
                    break
                st_name, st_info, st_other, st_shndx, _st_val, _st_sz = struct.unpack_from(
                    "<IBBHQQ", data, pos
                )
                bind = st_info >> 4
                vis = st_other & 0x3
                sym_name = cstr(str_off + st_name, str_lim)
                if not sym_name:
                    continue
                if st_shndx != 0 and bind in (1, 2) and vis in (0, 3):
                    exported_syms.append(sym_name)
                elif st_shndx == 0:
                    imported_syms.append(sym_name)

    # Fallback to PT_DYNAMIC when section headers are stripped (e_shnum == 0 or SHT_DYNAMIC absent)
    if (not has_dynamic or not has_dynsym) and pt_dynamics:
        dyn_seg = pt_dynamics[0]
        dyn_off = dyn_seg["offset"]
        dyn_end = min(len(data), dyn_off + dyn_seg["filesz"])
        raw_needed: List[int] = []
        raw_runpath: List[int] = []
        raw_soname: Optional[int] = None
        dt_strtab_va: Optional[int] = None
        dt_strsz: Optional[int] = None
        dt_symtab_va: Optional[int] = None
        dt_syment: int = 24
        dt_hash_va: Optional[int] = None
        dt_gnu_hash_va: Optional[int] = None

        for pos in range(dyn_off, dyn_end, 16):
            if pos + 16 > len(data):
                break
            d_tag, d_val = struct.unpack_from("<qQ", data, pos)
            if d_tag == DT_NULL:
                break
            if d_tag == DT_NEEDED:
                raw_needed.append(d_val)
            elif d_tag == DT_SONAME:
                raw_soname = d_val
            elif d_tag in (DT_RPATH, DT_RUNPATH):
                raw_runpath.append(d_val)
            elif d_tag == DT_STRTAB:
                dt_strtab_va = d_val
            elif d_tag == DT_STRSZ:
                dt_strsz = d_val
            elif d_tag == DT_SYMTAB:
                dt_symtab_va = d_val
            elif d_tag == DT_SYMENT and d_val >= 24:
                dt_syment = d_val
            elif d_tag == DT_HASH:
                dt_hash_va = d_val
            elif d_tag == DT_GNU_HASH:
                dt_gnu_hash_va = d_val

        if dt_strtab_va is None:
            raise ValueError("ELF64 PT_DYNAMIC missing DT_STRTAB")
        str_off = _vaddr_to_offset(dt_strtab_va, pt_loads)
        if str_off is None:
            raise ValueError(f"ELF64 PT_DYNAMIC DT_STRTAB VA 0x{dt_strtab_va:x} not mapped by PT_LOAD")
        str_lim = (str_off + dt_strsz) if dt_strsz is not None else len(data)

        if not has_dynamic:
            has_dynamic = True
            for off_v in raw_needed:
                needed.append(cstr(str_off + off_v, str_lim))
            if raw_soname is not None:
                soname = cstr(str_off + raw_soname, str_lim)
            for off_v in raw_runpath:
                runpath.append(cstr(str_off + off_v, str_lim))

        if not has_dynsym and dt_symtab_va is not None:
            sym_off = _vaddr_to_offset(dt_symtab_va, pt_loads)
            if sym_off is None:
                raise ValueError(f"ELF64 PT_DYNAMIC DT_SYMTAB VA 0x{dt_symtab_va:x} not mapped by PT_LOAD")
            sym_count: Optional[int] = None
            if dt_hash_va is not None:
                h_off = _vaddr_to_offset(dt_hash_va, pt_loads)
                if h_off is not None and h_off + 8 <= len(data):
                    _nbucket, nchain = struct.unpack_from("<II", data, h_off)
                    sym_count = nchain
            if sym_count is None and dt_gnu_hash_va is not None:
                gh_off = _vaddr_to_offset(dt_gnu_hash_va, pt_loads)
                if gh_off is not None and gh_off + 16 <= len(data):
                    nbuckets, symoffset, bloom_sz, _bloom_shift = struct.unpack_from("<IIII", data, gh_off)
                    buckets_off = gh_off + 16 + bloom_sz * 8
                    chains_off = buckets_off + nbuckets * 4
                    if buckets_off + nbuckets * 4 <= len(data):
                        max_sym = 0
                        for bi in range(nbuckets):
                            bv = struct.unpack_from("<I", data, buckets_off + bi * 4)[0]
                            if bv > max_sym:
                                max_sym = bv
                        if max_sym >= symoffset:
                            cur = max_sym
                            while True:
                                c_off = chains_off + (cur - symoffset) * 4
                                if c_off + 4 > len(data):
                                    break
                                cv = struct.unpack_from("<I", data, c_off)[0]
                                if (cv & 1) != 0:
                                    break
                                cur += 1
                            sym_count = cur + 1
                        else:
                            sym_count = symoffset
            if sym_count is None and dt_strtab_va > dt_symtab_va:
                sym_count = (dt_strtab_va - dt_symtab_va) // dt_syment

            if sym_count is not None:
                has_dynsym = True
                for si in range(sym_count):
                    pos = sym_off + si * dt_syment
                    if pos + 24 > len(data):
                        break
                    st_name, st_info, st_other, st_shndx, _st_val, _st_sz = struct.unpack_from(
                        "<IBBHQQ", data, pos
                    )
                    bind = st_info >> 4
                    vis = st_other & 0x3
                    sym_name = cstr(str_off + st_name, str_lim)
                    if not sym_name:
                        continue
                    if st_shndx != 0 and bind in (1, 2) and vis in (0, 3):
                        exported_syms.append(sym_name)
                    elif st_shndx == 0:
                        imported_syms.append(sym_name)

    if not has_dynamic:
        raise ValueError("ELF64 missing dynamic table (neither SHT_DYNAMIC nor PT_DYNAMIC present)")
    if not has_dynsym:
        raise ValueError("ELF64 missing dynamic symbol table (neither SHT_DYNSYM nor DT_SYMTAB present)")

    return {
        "e_type": e_type,
        "e_machine": e_machine,
        "e_flags": e_flags,
        "pt_loads": pt_loads,
        "needed": needed,
        "soname": soname,
        "runpath": runpath,
        "exported_syms": sorted(set(exported_syms)),
        "imported_syms": sorted(set(imported_syms)),
    }


def parse_elf32_hexagon(data: bytes) -> Dict[str, Any]:
    """Parse a Hexagon DSP ELF32 little-endian shared skeleton without external tools.

    Supports both section-headered and section-header-stripped (PT_DYNAMIC-only) ELFs,
    failing closed when neither SHT_DYNAMIC nor PT_DYNAMIC is present.
    """
    if len(data) < 52 or data[:4] != ELF_MAGIC:
        raise ValueError("Not an ELF file")
    if data[4] != ELFCLASS32 or data[5] != ELFDATA2LSB:
        raise ValueError(f"Expected ELF32 little-endian, got class={data[4]} data={data[5]}")

    (
        e_type,
        e_machine,
        _e_version,
        _e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        _e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        _e_shstrndx,
    ) = struct.unpack_from("<HHIIIIIHHHHHH", data, 16)

    pt_loads: List[Dict[str, int]] = []
    pt_dynamics: List[Dict[str, int]] = []
    for idx in range(e_phnum):
        off = e_phoff + idx * e_phentsize
        if off + 32 > len(data):
            raise ValueError(f"Truncated ELF32 program header {idx}")
        p_type, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_flags, p_align = (
            struct.unpack_from("<IIIIIIII", data, off)
        )
        seg_info = {
            "flags": p_flags,
            "offset": p_offset,
            "vaddr": p_vaddr,
            "filesz": p_filesz,
            "memsz": p_memsz,
            "align": p_align,
        }
        if p_type == PT_LOAD:
            pt_loads.append(seg_info)
        elif p_type == PT_DYNAMIC:
            pt_dynamics.append(seg_info)

    sections: List[Tuple[int, ...]] = []
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        if off + 40 > len(data):
            raise ValueError(f"Truncated ELF32 section header {idx}")
        sections.append(struct.unpack_from("<IIIIIIIIII", data, off))

    def cstr(offset: int, limit: Optional[int] = None) -> str:
        if offset < 0 or offset >= len(data):
            return ""
        hi = len(data) if limit is None else min(len(data), limit)
        if offset >= hi:
            return ""
        end = data.find(b"\x00", offset, hi)
        if end < 0:
            end = hi
        return data[offset:end].decode("utf-8", "replace")

    needed: List[str] = []
    soname: Optional[str] = None
    runpath: List[str] = []
    has_dynamic = False

    for sh in sections:
        _nm, sh_type, _fl, _ad, sh_off, sh_sz, sh_link, _inf, _al, sh_ent = sh
        if sh_type == SHT_DYNAMIC and sh_ent >= 8 and 0 <= sh_link < len(sections):
            has_dynamic = True
            str_off = sections[sh_link][4]
            str_lim = str_off + sections[sh_link][5]
            for pos in range(sh_off, sh_off + sh_sz, sh_ent):
                if pos + 8 > len(data):
                    break
                d_tag, d_val = struct.unpack_from("<iI", data, pos)
                if d_tag == DT_NULL:
                    break
                if d_tag == DT_NEEDED:
                    needed.append(cstr(str_off + d_val, str_lim))
                elif d_tag == DT_SONAME:
                    soname = cstr(str_off + d_val, str_lim)
                elif d_tag in (DT_RPATH, DT_RUNPATH):
                    runpath.append(cstr(str_off + d_val, str_lim))

    if not has_dynamic and pt_dynamics:
        dyn_seg = pt_dynamics[0]
        dyn_off = dyn_seg["offset"]
        dyn_end = min(len(data), dyn_off + dyn_seg["filesz"])
        raw_needed: List[int] = []
        raw_runpath: List[int] = []
        raw_soname: Optional[int] = None
        dt_strtab_va: Optional[int] = None
        dt_strsz: Optional[int] = None
        for pos in range(dyn_off, dyn_end, 8):
            if pos + 8 > len(data):
                break
            d_tag, d_val = struct.unpack_from("<iI", data, pos)
            if d_tag == DT_NULL:
                break
            if d_tag == DT_NEEDED:
                raw_needed.append(d_val)
            elif d_tag == DT_SONAME:
                raw_soname = d_val
            elif d_tag in (DT_RPATH, DT_RUNPATH):
                raw_runpath.append(d_val)
            elif d_tag == DT_STRTAB:
                dt_strtab_va = d_val
            elif d_tag == DT_STRSZ:
                dt_strsz = d_val
        if dt_strtab_va is None:
            raise ValueError("ELF32 PT_DYNAMIC missing DT_STRTAB")
        str_off = _vaddr_to_offset(dt_strtab_va, pt_loads)
        if str_off is None:
            raise ValueError(f"ELF32 PT_DYNAMIC DT_STRTAB VA 0x{dt_strtab_va:x} not mapped by PT_LOAD")
        str_lim = (str_off + dt_strsz) if dt_strsz is not None else len(data)
        has_dynamic = True
        for off_v in raw_needed:
            needed.append(cstr(str_off + off_v, str_lim))
        if raw_soname is not None:
            soname = cstr(str_off + raw_soname, str_lim)
        for off_v in raw_runpath:
            runpath.append(cstr(str_off + off_v, str_lim))

    if not has_dynamic:
        raise ValueError("ELF32 Hexagon missing dynamic table (neither SHT_DYNAMIC nor PT_DYNAMIC present)")

    return {
        "e_type": e_type,
        "e_machine": e_machine,
        "e_flags": e_flags,
        "needed": needed,
        "soname": soname,
        "runpath": runpath,
    }


def run_nm_defined_dynamic(nm_bin: str, so_path: Path) -> Tuple[Optional[Set[str]], Optional[str]]:
    """Optional cross-check using `llvm-nm -D --defined-only` or GNU `nm -D --defined-only`."""
    try:
        proc = subprocess.run(
            [nm_bin, "-D", "--defined-only", str(so_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as exc:
        return None, f"Failed invoking {nm_bin}: {exc}"
    if proc.returncode != 0:
        return None, f"{nm_bin} exited rc={proc.returncode}: {proc.stderr.strip()}"
    syms: Set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 3:
            # Strip optional ELF symbol version suffix (e.g. sym@@VER)
            syms.add(parts[2].split("@", 1)[0])
        elif len(parts) == 2:
            syms.add(parts[1].split("@", 1)[0])
    return syms, None


def audit_arm64_jni_so(
    spec: JniBridgeSpec,
    so_path: Path,
    expected_java_exports: Set[str],
    nm_bin: Optional[str] = None,
    require_stack_protector: bool = True,
) -> CheckResult:
    """Audit a single ARM64 Android JNI .so against Kotlin exports, 16 KB PT_LOAD & Play rules."""
    failures: List[str] = []
    warnings: List[str] = []
    if not so_path.is_file():
        return CheckResult(
            name=f"arm64_so:{spec.so_filename}",
            passed=False,
            summary=f"missing binary: {so_path}",
            failures=[f"Missing ARM64 JNI binary: {so_path}"],
        )

    data = so_path.read_bytes()
    sha = sha256_bytes(data)
    try:
        info = parse_elf64_arm64(data)
    except Exception as exc:
        return CheckResult(
            name=f"arm64_so:{spec.so_filename}",
            passed=False,
            summary=f"ELF64 parse error: {exc}",
            failures=[str(exc)],
        )

    if info["e_machine"] != EM_AARCH64:
        failures.append(f"Expected EM_AARCH64 ({EM_AARCH64}), got e_machine={info['e_machine']}")
    if info["e_type"] != ET_DYN:
        failures.append(f"Expected ET_DYN ({ET_DYN}), got e_type={info['e_type']}")

    loads = info["pt_loads"]
    if not loads:
        failures.append("No PT_LOAD segments found")
    bad_align = [
        hex(seg["align"])
        for seg in loads
        if seg["align"] < PAGE_ALIGN_16K
        or (seg["align"] % PAGE_ALIGN_16K) != 0
        or (seg["align"] & (seg["align"] - 1)) != 0
    ]
    if bad_align:
        failures.append(
            f"Non-16KB PT_LOAD alignment: {bad_align} (expected power-of-2 >= 0x4000 and multiple of 0x4000)"
        )
    bad_congruence = [
        f"off=0x{seg['offset']:x},va=0x{seg['vaddr']:x}"
        for seg in loads
        if (seg["offset"] % PAGE_ALIGN_16K) != (seg["vaddr"] % PAGE_ALIGN_16K)
    ]
    if bad_congruence:
        failures.append(
            f"Non-16KB PT_LOAD offset/vaddr congruence mismatch (offset % 0x4000 != vaddr % 0x4000): {bad_congruence}"
        )

    disallowed_needed = [lib for lib in info["needed"] if lib not in NDK_ALLOWED_NEEDED]
    if disallowed_needed:
        failures.append(
            f"Disallowed/vendor DT_NEEDED libs: {disallowed_needed} "
            f"(allowed NDK set: {sorted(NDK_ALLOWED_NEEDED)})"
        )

    if info["runpath"]:
        failures.append(f"Forbidden DT_RUNPATH/DT_RPATH: {info['runpath']}")

    if info["soname"] != spec.so_filename:
        failures.append(f"DT_SONAME mismatch: got {info['soname']!r}, expected {spec.so_filename!r}")

    if require_stack_protector and "__stack_chk_fail" not in set(info["imported_syms"]):
        failures.append("Missing '__stack_chk_fail' import (compile with -fstack-protector-strong)")

    elf_exports = set(info["exported_syms"])
    nm_checked = False
    if nm_bin:
        nm_syms, nm_err = run_nm_defined_dynamic(nm_bin, so_path)
        if nm_err:
            failures.append(nm_err)
        elif nm_syms is not None:
            nm_checked = True
            # Compare Java_* + JNI_On* view between pure-Python ELF64 parser and nm -D
            nm_jni = {
                s for s in nm_syms
                if s.startswith("Java_") or s in ("JNI_OnLoad", "JNI_OnUnload")
            }
            elf_jni = {
                s for s in elf_exports
                if s.startswith("Java_") or s in ("JNI_OnLoad", "JNI_OnUnload")
            }
            if nm_jni != elf_jni:
                failures.append(
                    f"ELF64 vs {Path(nm_bin).name} JNI export mismatch: "
                    f"only_elf={sorted(elf_jni - nm_jni)} only_nm={sorted(nm_jni - elf_jni)}"
                )
            # Also merge nm symbols so any leaked export visible to nm is caught
            elf_exports |= nm_syms

    # Filter out standard toolchain linker-synthesized symbols if present
    toolchain_benign = {"__bss_start", "__bss_start__", "_edata", "_end", "__end__", "_bss_end__"}
    effective_exports = elf_exports - toolchain_benign

    expected_all = set(expected_java_exports)
    if spec.require_onload_unload:
        expected_all |= {"JNI_OnLoad", "JNI_OnUnload"}

    missing_exports = sorted(expected_all - effective_exports)
    if missing_exports:
        failures.append(
            f"LEGACY_JNI_SIG_DIFF={len(missing_exports)}: missing exports {missing_exports}"
        )

    leaked_exports = sorted(
        sym
        for sym in effective_exports
        if sym not in ("JNI_OnLoad", "JNI_OnUnload")
        and not sym.startswith(spec.jni_symbol_prefix)
    )
    if leaked_exports:
        failures.append(f"Leaked non-JNI dynamic exports ({len(leaked_exports)}): {leaked_exports[:10]}")

    extra_java_exports = sorted(
        sym
        for sym in effective_exports
        if sym.startswith(spec.jni_symbol_prefix) and sym not in expected_java_exports
    )
    if extra_java_exports:
        failures.append(
            f"Unbound C Java_* exports not declared in Kotlin ({len(extra_java_exports)}): "
            f"{extra_java_exports}"
        )

    summary = (
        f"size={len(data)}B sha256={sha[:12]}.. pt_load={len(loads)}x16KB "
        f"needed={len(info['needed'])} java_exports={len(expected_java_exports) - len([m for m in missing_exports if m.startswith('Java_')])}/{len(expected_java_exports)} "
        f"nm_checked={nm_checked}"
    )
    return CheckResult(
        name=f"arm64_so:{spec.so_filename}",
        passed=(len(failures) == 0),
        summary=summary,
        failures=failures,
        warnings=warnings,
        details={
            "artifact_key": spec.artifact_key,
            "path": str(so_path),
            "size_bytes": len(data),
            "sha256": sha,
            "pt_load_aligns": [hex(seg["align"]) for seg in loads],
            "needed": info["needed"],
            "soname": info["soname"],
            "runpath": info["runpath"],
            "exported_count": len(effective_exports),
            "expected_java_count": len(expected_java_exports),
            "missing_exports": missing_exports,
            "leaked_exports": leaked_exports,
            "extra_java_exports": extra_java_exports,
            "nm_checked": nm_checked,
        },
    )


def audit_hexagon_dsp_so(
    spec: DspSkelSpec,
    so_path: Path,
    receipt_path: Optional[Path] = None,
    require_receipt: bool = False,
) -> CheckResult:
    """Audit a single Hexagon DSP skeleton ELF32 binary and its optional check_asm JSON receipt."""
    failures: List[str] = []
    warnings: List[str] = []
    if not so_path.is_file():
        return CheckResult(
            name=f"dsp_so:{spec.artifact_key}",
            passed=False,
            summary=f"missing DSP skeleton: {so_path}",
            failures=[f"Missing Hexagon DSP skeleton ({spec.arch}): {so_path}"],
        )

    data = so_path.read_bytes()
    sha = sha256_bytes(data)
    try:
        info = parse_elf32_hexagon(data)
    except Exception as exc:
        return CheckResult(
            name=f"dsp_so:{spec.artifact_key}",
            passed=False,
            summary=f"ELF32 parse error: {exc}",
            failures=[str(exc)],
        )

    if info["e_machine"] != EM_HEXAGON:
        failures.append(f"Expected EM_HEXAGON ({EM_HEXAGON}), got e_machine={info['e_machine']}")
    if info["e_type"] != ET_DYN:
        failures.append(f"Expected ET_DYN ({ET_DYN}), got e_type={info['e_type']}")
    if info["e_flags"] != spec.expected_eflags:
        failures.append(
            f"Hexagon e_flags mismatch: got 0x{info['e_flags']:x}, "
            f"expected 0x{spec.expected_eflags:x} ({spec.arch})"
        )
    if info["needed"]:
        failures.append(f"Android 16 unsigned PD requires 0 DT_NEEDED; found {info['needed']}")
    if info["runpath"]:
        failures.append(f"Forbidden DT_RUNPATH/DT_RPATH on DSP skel: {info['runpath']}")

    receipt_verified = False
    receipt_summary = "receipt=none"
    if receipt_path is not None and receipt_path.is_file():
        try:
            rep = json.loads(receipt_path.read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append(f"Invalid check_asm JSON receipt {receipt_path}: {exc}")
            rep = None
        if isinstance(rep, dict):
            rc_res = validate_check_asm_receipt(spec, rep, expected_sha256=sha)
            receipt_verified = rc_res.passed
            receipt_summary = rc_res.summary
            failures.extend(rc_res.failures)
            warnings.extend(rc_res.warnings)
    elif require_receipt:
        failures.append(
            f"Missing required check_asm JSON receipt for {spec.artifact_key}: "
            f"{receipt_path}"
        )
    else:
        warnings.append(f"check_asm JSON receipt not provided for {spec.artifact_key}")

    summary = (
        f"arch={spec.arch}(0x{info['e_flags']:x}) size={len(data)}B sha256={sha[:12]}.. "
        f"needed={len(info['needed'])} {receipt_summary}"
    )
    return CheckResult(
        name=f"dsp_so:{spec.artifact_key}",
        passed=(len(failures) == 0),
        summary=summary,
        failures=failures,
        warnings=warnings,
        details={
            "artifact_key": spec.artifact_key,
            "arch": spec.arch,
            "path": str(so_path),
            "size_bytes": len(data),
            "sha256": sha,
            "e_flags": f"0x{info['e_flags']:x}",
            "needed": info["needed"],
            "receipt_verified": receipt_verified,
        },
    )


def validate_check_asm_receipt(
    spec: DspSkelSpec,
    rep: Dict[str, Any],
    expected_sha256: Optional[str] = None,
) -> CheckResult:
    """Validate a `tests/check_asm.py --json` report dict strictly fail-closed."""
    failures: List[str] = []
    warnings: List[str] = []

    if rep.get("passed") is not True:
        rep_fails = rep.get("failures") or ["passed != True"]
        failures.append(f"check_asm receipt failed: {rep_fails[:5]}")

    arch_code = str(rep.get("elf_arch_code") or "").lower()
    if arch_code != spec.expected_arch_code.lower():
        failures.append(
            f"check_asm arch mismatch: got {arch_code!r}, expected {spec.expected_arch_code!r}"
        )

    needed = rep.get("elf_needed_libs")
    if needed is None or len(needed) != 0:
        failures.append(f"check_asm elf_needed_libs non-empty: {needed}")

    src_errs = rep.get("src_errata_errors") or []
    if src_errs:
        failures.append(f"check_asm src_errata_errors={len(src_errs)}: {src_errs[:5]}")

    missing_syms = rep.get("missing_asm_symbols") or []
    if missing_syms:
        failures.append(f"check_asm missing_asm_symbols={len(missing_syms)}: {missing_syms[:5]}")

    total_fns = int(rep.get("total_functions") or 0)
    if total_fns <= 0:
        failures.append(f"check_asm total_functions invalid: {total_fns}")

    hz = rep.get("hazard_summary")
    if not isinstance(hz, dict):
        failures.append("check_asm receipt missing hazard_summary dict")
    else:
        for k in CHECK_ASM_HAZARD_KEYS:
            if k not in hz:
                failures.append(f"check_asm receipt missing required hazard key '{k}'")
            elif int(hz[k]) != 0:
                failures.append(f"check_asm hazard {k}={hz[k]} != 0")

    # Enforce target filename binding so an LLM receipt cannot validate an Image skel (or vice versa)
    rec_target = rep.get("target")
    if isinstance(rec_target, str) and rec_target.strip():
        target_base = Path(rec_target.strip().replace("\\", "/")).name
        allowed_bases = {spec.filename, Path(spec.stage_relpath).name}
        if target_base not in allowed_bases:
            failures.append(
                f"check_asm receipt target mismatch: receipt={target_base!r}, "
                f"expected one of {sorted(allowed_bases)}"
            )

    # Enforce <= 4096 B max stack frame across all_functions when emitted by check_asm.py
    all_fns = rep.get("all_functions")
    if isinstance(all_fns, list):
        oversized = [
            f"{fn.get('name', '?')}({fn.get('stack_frame_bytes')}B)"
            for fn in all_fns
            if isinstance(fn, dict) and int(fn.get("stack_frame_bytes") or 0) > 4096
        ]
        if oversized:
            failures.append(
                f"check_asm max stack frame > 4096B ({len(oversized)} funcs): {oversized[:5]}"
            )

    # Optional cryptographic receipt binding if present
    rec_sha = rep.get("elf_sha256")
    if expected_sha256 and isinstance(rec_sha, str) and rec_sha.strip():
        if rec_sha.strip().lower() != expected_sha256.lower():
            failures.append(
                f"check_asm receipt sha256 mismatch: receipt={rec_sha[:12]}.. "
                f"binary={expected_sha256[:12]}.."
            )

    summary = f"receipt=PASS(fns={total_fns})" if not failures else f"receipt=FAIL({len(failures)})"
    return CheckResult(
        name=f"check_asm_receipt:{spec.artifact_key}",
        passed=(len(failures) == 0),
        summary=summary,
        failures=failures,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Layer 1 Orchestrator: Full Static 3-Way Parity Across All Bridges
# ---------------------------------------------------------------------------

def discover_android_kotlin_bridges(android_root: Path) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Auto-discover all non-test Kotlin files containing `external fun` in `android_root`."""
    java_root = android_root / "app" / "src" / "main" / "java"
    if not java_root.is_dir():
        return {}, [f"Android Kotlin source dir not found: {java_root}"]

    by_lib: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []
    for kt_file in sorted(java_root.rglob("*.kt")):
        raw = kt_file.read_text(encoding="utf-8", errors="replace")
        if "external" not in raw:
            continue
        parsed = parse_kotlin_external_funs(kt_file)
        if not parsed["methods"]:
            continue
        libs = parsed["loaded_libs"]
        if len(libs) != 1:
            errors.append(
                f"Expected exactly 1 System.loadLibrary(...) in {kt_file}, found {libs}"
            )
            lib_key = libs[0] if libs else kt_file.stem
        else:
            lib_key = libs[0]
        if lib_key in by_lib:
            by_lib[lib_key]["methods"].extend(parsed["methods"])
            by_lib[lib_key]["files"].append(str(kt_file))
        else:
            by_lib[lib_key] = {
                "lib_name": lib_key,
                "files": [str(kt_file)],
                "methods": list(parsed["methods"]),
            }
    return by_lib, errors


def check_static_jni_3way_parity(
    engine_root: Path,
    android_root: Path,
) -> Tuple[List[CheckResult], Dict[str, Set[str]]]:
    """Verify Kotlin external fun <-> C JNIEXPORT <-> .map across all 6 bridges (and detect unknown ones)."""
    results: List[CheckResult] = []
    expected_exports_by_key: Dict[str, Set[str]] = {}

    kt_by_lib, disc_errs = discover_android_kotlin_bridges(android_root)
    known_libs = {s.lib_name for s in JNI_BRIDGE_SPECS}
    unknown_libs = sorted(set(kt_by_lib.keys()) - known_libs)
    if disc_errs or unknown_libs:
        fails = list(disc_errs)
        if unknown_libs:
            fails.append(
                f"Undocumented native library with Kotlin external funs: {unknown_libs} "
                f"(add to JNI_BRIDGE_SPECS & ENGINE_VERSION.json)"
            )
        results.append(
            CheckResult(
                name="jni_discovery",
                passed=False,
                summary=f"discovery errors ({len(fails)})",
                failures=fails,
            )
        )

    for spec in JNI_BRIDGE_SPECS:
        failures: List[str] = []
        warnings: List[str] = []

        kt_info = kt_by_lib.get(spec.lib_name)
        if not kt_info:
            failures.append(
                f"No Kotlin external fun bridge found loading library '{spec.lib_name}'"
            )
            kt_methods: Dict[str, JniMethodDecl] = {}
        else:
            kt_methods = {}
            for m in kt_info["methods"]:
                if m.symbol in kt_methods:
                    failures.append(f"Duplicate Kotlin external fun symbol: {m.symbol}")
                kt_methods[m.symbol] = m

        expected_exports_by_key[spec.artifact_key] = set(kt_methods.keys())

        c_path = engine_root / spec.c_relpath
        if not c_path.is_file():
            failures.append(f"Missing C JNI source: {c_path}")
            c_methods: Dict[str, JniMethodDecl] = {}
            c_has_onload = False
            c_has_onunload = False
        else:
            c_info = parse_c_jni_exports(c_path)
            c_methods = c_info["methods"]
            c_has_onload = c_info["has_onload"]
            c_has_onunload = c_info["has_onunload"]
            for dup in c_info["duplicates"]:
                failures.append(f"Duplicate C JNIEXPORT symbol in {spec.c_relpath}: {dup}")

        # 1. Exact symbol set parity (Kotlin <-> C)
        missing_in_c = sorted(set(kt_methods.keys()) - set(c_methods.keys()))
        orphan_in_c = sorted(set(c_methods.keys()) - set(kt_methods.keys()))
        if missing_in_c:
            failures.append(f"Kotlin external fun missing in {spec.c_relpath}: {missing_in_c}")
        if orphan_in_c:
            failures.append(f"Orphan C JNIEXPORT not declared in Kotlin: {orphan_in_c}")

        # 2. Exact parameter count, parameter JNI type, and return JNI type parity
        sig_mismatches: List[str] = []
        for sym in sorted(set(kt_methods.keys()) & set(c_methods.keys())):
            km = kt_methods[sym]
            cm = c_methods[sym]
            if not sym.startswith(spec.jni_symbol_prefix):
                sig_mismatches.append(
                    f"{sym}: unexpected prefix (expected {spec.jni_symbol_prefix}*)"
                )
            if km.return_jni_type != cm.return_jni_type:
                sig_mismatches.append(
                    f"{sym}: return type mismatch Kotlin={km.return_jni_type} vs C={cm.return_jni_type}"
                )
            if len(km.param_jni_types) != len(cm.param_jni_types):
                sig_mismatches.append(
                    f"{sym}: arity mismatch Kotlin={len(km.param_jni_types)} "
                    f"{km.param_jni_types} vs C={len(cm.param_jni_types)} {cm.param_jni_types}"
                )
            else:
                for idx, (kp, cp) in enumerate(zip(km.param_jni_types, cm.param_jni_types)):
                    if kp != cp:
                        sig_mismatches.append(
                            f"{sym}: param[{idx}] mismatch Kotlin={kp} vs C={cp}"
                        )
        failures.extend(sig_mismatches)

        # 3. JNI_OnLoad / JNI_OnUnload lifecycle check
        if spec.require_onload_unload:
            if not c_has_onload:
                failures.append(f"Missing JNI_OnLoad in {spec.c_relpath}")
            if not c_has_onunload:
                failures.append(f"Missing JNI_OnUnload in {spec.c_relpath}")

        # 4. Linker version script `.map` coverage & hiding check
        map_path = engine_root / spec.map_relpath
        if not map_path.is_file():
            failures.append(f"Missing linker version script: {map_path}")
        else:
            minfo = parse_version_script_map(map_path)
            gpats = minfo["global_patterns"]
            if not minfo["hides_local_star"]:
                failures.append(f"{spec.map_relpath} missing 'local: *;' symbol-hiding rule")
            if any(pat == "*" for pat in gpats):
                failures.append(f"{spec.map_relpath} contains forbidden bare '*' global export wildcard")
            for sym in sorted(kt_methods.keys()):
                if not symbol_matched_by_map(sym, gpats):
                    failures.append(f"{spec.map_relpath} hides required Kotlin export: {sym}")
            if spec.require_onload_unload:
                for lc in ("JNI_OnLoad", "JNI_OnUnload"):
                    if not symbol_matched_by_map(lc, gpats):
                        failures.append(f"{spec.map_relpath} hides required lifecycle symbol: {lc}")
            # Check for stale explicit symbols in .map not present in C
            all_c_syms = set(c_methods.keys())
            if c_has_onload:
                all_c_syms.add("JNI_OnLoad")
            if c_has_onunload:
                all_c_syms.add("JNI_OnUnload")
            for pat in gpats:
                if "*" not in pat and "?" not in pat and pat not in all_c_syms:
                    failures.append(f"Stale explicit export in {spec.map_relpath}: {pat}")

        summary = (
            f"kt={len(kt_methods)} c={len(c_methods)} sig_mismatches={len(sig_mismatches)} "
            f"onload_unload={int(c_has_onload)}/{int(c_has_onunload)}"
        )
        results.append(
            CheckResult(
                name=f"jni_3way:{spec.lib_name}",
                passed=(len(failures) == 0),
                summary=summary,
                failures=failures,
                warnings=warnings,
                details={
                    "lib_name": spec.lib_name,
                    "kotlin_methods": sorted(kt_methods.keys()),
                    "c_methods": sorted(c_methods.keys()),
                    "sig_mismatches": sig_mismatches,
                },
            )
        )

    return results, expected_exports_by_key


# ---------------------------------------------------------------------------
# Layer 4: `ENGINE_VERSION.json` Schema, Dual-Copy & Staged SHA-256 Parity
# ---------------------------------------------------------------------------

def check_engine_version_parity(
    android_root: Path,
    engine_root: Optional[Path] = None,
    verify_binaries: bool = False,
    require_all_12: bool = False,
    expected_tag: Optional[str] = None,
) -> CheckResult:
    """Validate ENGINE_VERSION.json schema, dual-copy parity, and staged binary SHA-256s."""
    failures: List[str] = []
    warnings: List[str] = []

    root_manifest = android_root / "ENGINE_VERSION.json"
    if not root_manifest.is_file():
        return CheckResult(
            name="engine_version_manifest",
            passed=False,
            summary=f"missing {root_manifest}",
            failures=[f"Missing ENGINE_VERSION.json at {root_manifest}"],
        )

    try:
        parsed = json.loads(root_manifest.read_text(encoding="utf-8"))
    except Exception as exc:
        return CheckResult(
            name="engine_version_manifest",
            passed=False,
            summary=f"invalid JSON: {exc}",
            failures=[f"Malformed ENGINE_VERSION.json: {exc}"],
        )

    if not isinstance(parsed, dict):
        return CheckResult(
            name="engine_version_manifest",
            passed=False,
            summary="root is not a JSON object",
            failures=["Malformed ENGINE_VERSION.json: root must be a JSON object"],
        )

    tag = str(parsed.get("engine_release_tag") or "").strip()
    commit = str(parsed.get("engine_commit") or "").strip().lower()
    if not tag:
        failures.append("Missing or empty 'engine_release_tag'")
    if expected_tag and tag != expected_tag:
        failures.append(f"engine_release_tag mismatch: got {tag!r}, expected {expected_tag!r}")
    if not HEX40_RE.match(commit):
        failures.append(f"Malformed 'engine_commit' (expected 40-hex SHA): {commit!r}")

    artifacts = parsed.get("artifacts")
    if not isinstance(artifacts, dict):
        failures.append("Missing or non-object 'artifacts' field in ENGINE_VERSION.json")
        return CheckResult(
            name="engine_version_manifest",
            passed=False,
            summary="missing artifacts object",
            failures=failures,
        )

    # Check dual-copy assets/ENGINE_VERSION.json parity (main copy is strictly required)
    root_sha = sha256_bytes(root_manifest.read_bytes())
    variant_dirs = (
        "main", "play", "sideload", "debug", "release",
        "playDebug", "playRelease", "sideloadDebug", "sideloadRelease",
    )
    src_dir = android_root / "app" / "src"
    main_assets_manifest = src_dir / "main" / "assets" / "ENGINE_VERSION.json"
    if not main_assets_manifest.is_file():
        failures.append("Missing required dual-copy app/src/main/assets/ENGINE_VERSION.json")
    for vd in variant_dirs:
        am = src_dir / vd / "assets" / "ENGINE_VERSION.json"
        if am.is_file():
            asha = sha256_bytes(am.read_bytes())
            if asha != root_sha:
                failures.append(
                    f"Stale {am.relative_to(android_root).as_posix()} "
                    f"(sha256={asha[:12]}.. != root {root_sha[:12]}..)"
                )

    # Validate all 12 native binary entries exist with exact canonical paths and valid pins
    expected_native_specs: Dict[str, Tuple[str, str, str, bool]] = {}
    for s in JNI_BRIDGE_SPECS:
        expected_native_specs[s.artifact_key] = (
            s.so_filename, s.local_relpath, s.stage_relpath, s.required_artifact
        )
    for d in DSP_SKEL_SPECS:
        expected_native_specs[d.artifact_key] = (
            d.filename, d.local_relpath, d.stage_relpath, d.required_artifact
        )

    pinned_by_stage_rel: Dict[str, Dict[str, Any]] = {}
    for key, art in artifacts.items():
        if not isinstance(art, dict):
            failures.append(f"Artifact '{key}' is not a JSON object")
            continue
        stage_rel = str(art.get("stage_relpath") or "").strip().replace("\\", "/")
        sha = str(art.get("sha256") or "").strip().lower()
        size_val = art.get("size_bytes")
        if stage_rel.endswith(".so") or stage_rel.endswith(".q4ocr"):
            if not HEX64_RE.match(sha):
                failures.append(f"Malformed sha256 for artifact '{key}': {sha!r}")
            if not isinstance(size_val, int) or size_val <= 0:
                failures.append(f"Invalid size_bytes for artifact '{key}': {size_val!r}")
            pinned_by_stage_rel[stage_rel] = {
                "key": key,
                "sha256": sha,
                "size_bytes": size_val if isinstance(size_val, int) else -1,
                "required": bool(art.get("required", False)),
                "local_relpath": str(art.get("local_relpath") or "").strip().replace("\\", "/"),
            }

    for key, (exp_fn, exp_local, exp_stage, exp_req) in expected_native_specs.items():
        art = artifacts.get(key)
        if not isinstance(art, dict):
            failures.append(f"ENGINE_VERSION.json missing canonical 12-binary entry '{key}'")
            continue
        if str(art.get("filename") or "") != exp_fn:
            failures.append(
                f"Artifact '{key}' filename mismatch: got {art.get('filename')!r}, expected {exp_fn!r}"
            )
        if str(art.get("local_relpath") or "").replace("\\", "/") != exp_local:
            failures.append(
                f"Artifact '{key}' local_relpath mismatch: got {art.get('local_relpath')!r}, "
                f"expected {exp_local!r}"
            )
        if str(art.get("stage_relpath") or "").replace("\\", "/") != exp_stage:
            failures.append(
                f"Artifact '{key}' stage_relpath mismatch: got {art.get('stage_relpath')!r}, "
                f"expected {exp_stage!r}"
            )
        if exp_req and art.get("required") is not True:
            failures.append(f"Artifact '{key}' must have required=true")

    # Verify staged binaries on disk (1:1 parity with Gradle verifyStagedEngineSha256)
    staged_files: List[Path] = []
    if src_dir.is_dir():
        for vd in variant_dirs:
            for sub in ("jniLibs", "assets"):
                d = src_dir / vd / sub
                if not d.is_dir():
                    continue
                for f in sorted(d.rglob("*")):
                    if f.is_file() and f.suffix.lower() in (".so", ".q4ocr"):
                        staged_files.append(f)

    verified_count = 0
    if verify_binaries or require_all_12 or staged_files:
        present_rels: Set[str] = set()
        for sf in staged_files:
            rel = sf.relative_to(android_root).as_posix()
            present_rels.add(rel)
            pin = pinned_by_stage_rel.get(rel)
            if pin is None:
                failures.append(f"Unexpected staged binary not pinned in ENGINE_VERSION.json: {rel}")
                continue
            actual_sz, actual_sha = sha256_file(sf)
            if pin["size_bytes"] > 0 and actual_sz != pin["size_bytes"]:
                failures.append(
                    f"Size mismatch for {rel} ({pin['key']}): actual={actual_sz} expected={pin['size_bytes']}"
                )
            if actual_sha != pin["sha256"]:
                failures.append(
                    f"SHA-256 mismatch for {rel} ({pin['key']}): "
                    f"actual={actual_sha[:16]}.. expected={pin['sha256'][:16]}.."
                )
            # Cross-check against engine build output if present
            if engine_root is not None and pin["local_relpath"]:
                eng_bin = engine_root / pin["local_relpath"]
                if eng_bin.is_file():
                    eng_sz, eng_sha = sha256_file(eng_bin)
                    if eng_sz != actual_sz or eng_sha != actual_sha:
                        failures.append(
                            f"Engine-vs-staged drift for {pin['key']}: "
                            f"engine={eng_sha[:12]}.. ({eng_sz}B) != staged={actual_sha[:12]}.. ({actual_sz}B)"
                        )
            verified_count += 1

        if require_all_12:
            for key, (_fn, _loc, exp_stage, _req) in expected_native_specs.items():
                if exp_stage not in present_rels:
                    failures.append(f"Missing staged native binary for '{key}': {exp_stage}")
        elif verify_binaries:
            for rel, pin in pinned_by_stage_rel.items():
                if pin["required"] and rel not in present_rels:
                    failures.append(f"Missing required staged binary ({pin['key']}): {rel}")

    summary = (
        f"tag={tag or '?'} commit={commit[:10] or '?'} "
        f"12_binary_schema={'OK' if not [f for f in failures if 'canonical 12-binary' in f] else 'FAIL'} "
        f"staged_verified={verified_count}/{len(staged_files)}"
    )
    return CheckResult(
        name="engine_version_manifest",
        passed=(len(failures) == 0),
        summary=summary,
        failures=failures,
        warnings=warnings,
        details={
            "engine_release_tag": tag,
            "engine_commit": commit,
            "pinned_binary_count": len(pinned_by_stage_rel),
            "staged_files_verified": verified_count,
        },
    )


# ---------------------------------------------------------------------------
# Layer 5: Cross-Repo Env-Var Contract Audit
# ---------------------------------------------------------------------------

def check_env_contract(
    engine_root: Path,
    android_root: Path,
    strict: bool = False,
) -> CheckResult:
    """Audit v4.2 Engine <-> APK environment variables across C and Kotlin sources (comments stripped)."""
    engine_dirs = ("src", "include", "src_img", "src_ocr", "src_reflex", "src_audio")
    engine_corpus_parts: List[str] = []
    for d in engine_dirs:
        p = engine_root / d
        if p.is_dir():
            for f in p.rglob("*"):
                if f.is_file() and f.suffix in (".c", ".h"):
                    engine_corpus_parts.append(
                        strip_c_like_comments(f.read_text(encoding="utf-8", errors="replace"))
                    )
    engine_corpus = "\n".join(engine_corpus_parts)

    kt_root = android_root / "app" / "src" / "main" / "java"
    android_corpus_parts: List[str] = []
    if kt_root.is_dir():
        for f in kt_root.rglob("*.kt"):
            android_corpus_parts.append(
                strip_c_like_comments(f.read_text(encoding="utf-8", errors="replace"))
            )
    android_corpus = "\n".join(android_corpus_parts)

    matrix: Dict[str, Dict[str, Dict[str, bool]]] = {}
    missing_both: List[str] = []
    one_sided: List[str] = []

    for domain, env_vars in V42_ENV_CONTRACT.items():
        matrix[domain] = {}
        for var in env_vars:
            in_eng = (f'"{var}"' in engine_corpus)
            in_and = (f'"{var}"' in android_corpus)
            matrix[domain][var] = {"engine": in_eng, "android": in_and}
            if in_and and not in_eng:
                one_sided.append(f"{domain}:{var} (set in Android, NOT read in Engine)")
            elif in_eng and not in_and:
                one_sided.append(f"{domain}:{var} (read in Engine, NOT set in Android)")
            elif not in_and and not in_eng:
                missing_both.append(f"{domain}:{var} (unwired in both Android and Engine)")

    all_issues = list(one_sided) + list(missing_both)
    failures = all_issues if strict else []
    warnings = [] if strict else all_issues
    total_vars = sum(len(v) for v in V42_ENV_CONTRACT.values())
    both_ok = sum(
        1
        for d in matrix.values()
        for st in d.values()
        if st["engine"] and st["android"]
    )
    summary = (
        f"locked={both_ok}/{total_vars} one_sided={len(one_sided)} "
        f"not_yet_wired={len(missing_both)} strict={strict}"
    )
    return CheckResult(
        name="env_contract_parity",
        passed=(len(failures) == 0),
        summary=summary,
        failures=failures,
        warnings=warnings,
        details={"matrix": matrix, "one_sided": one_sided, "missing_both": missing_both},
    )


# ---------------------------------------------------------------------------
# Optional Manifest Emitter for Clean v4.2.0 12-Binary Staging
# ---------------------------------------------------------------------------

def build_staged_manifest_snippet(
    engine_root: Path,
    release_tag: str,
    engine_commit: str,
) -> Dict[str, Any]:
    """Compute exact size_bytes & sha256 for all present binaries in engine_root/build dirs."""
    artifacts: Dict[str, Any] = {}
    for s in JNI_BRIDGE_SPECS:
        p = engine_root / s.local_relpath
        if p.is_file():
            sz, sha = sha256_file(p)
            artifacts[s.artifact_key] = {
                "filename": s.so_filename,
                "local_relpath": s.local_relpath,
                "stage_relpath": s.stage_relpath,
                "size_bytes": sz,
                "sha256": sha,
                "required": s.required_artifact,
            }
    for d in DSP_SKEL_SPECS:
        p = engine_root / d.local_relpath
        if p.is_file():
            sz, sha = sha256_file(p)
            artifacts[d.artifact_key] = {
                "filename": d.filename,
                "local_relpath": d.local_relpath,
                "stage_relpath": d.stage_relpath,
                "size_bytes": sz,
                "sha256": sha,
                "required": d.required_artifact,
            }
    return {
        "engine_release_tag": release_tag,
        "engine_commit": engine_commit,
        "engine_release_url": f"https://github.com/midhatn/harmony-hexagon-v81/releases/tag/{release_tag}",
        "engine_repo": "https://github.com/midhatn/harmony-hexagon-v81",
        "android_repo": "https://github.com/midhatn/harmony-android",
        "model_hub": "https://huggingface.co/MidhatN/Harmony-v4",
        "artifacts": artifacts,
    }


# ---------------------------------------------------------------------------
# Synthetic ELF Builders (Used by --self-test and Unit Test Suite)
# ---------------------------------------------------------------------------

def build_synthetic_elf64_arm64(
    soname: str,
    exported_syms: Sequence[str],
    needed: Sequence[str] = ("libc.so", "libm.so", "libdl.so", "liblog.so"),
    imported_syms: Sequence[str] = ("__stack_chk_fail",),
    pt_load_align: int = PAGE_ALIGN_16K,
    runpath: Optional[str] = None,
    e_machine: int = EM_AARCH64,
    e_type: int = ET_DYN,
    strip_sections: bool = False,
    omit_pt_dynamic: bool = False,
    pt_load_offset: int = 0,
    pt_load_vaddr: int = 0,
) -> bytes:
    """Construct a valid minimal ELF64 little-endian shared library in memory for testing."""
    # Build .shstrtab section name table so GNU binutils nm -D & llvm-nm -D both parse cleanly
    shstrtab = bytearray(b"\x00")
    sh_name_offs: Dict[str, int] = {}
    for sname in (".text", ".dynstr", ".dynsym", ".dynamic", ".shstrtab"):
        sh_name_offs[sname] = len(shstrtab)
        shstrtab.extend(sname.encode("ascii") + b"\x00")

    # Build .dynstr table
    dynstr = bytearray(b"\x00")
    str_offsets: Dict[str, int] = {}

    def add_str(s: str) -> int:
        if s not in str_offsets:
            str_offsets[s] = len(dynstr)
            dynstr.extend(s.encode("utf-8") + b"\x00")
        return str_offsets[s]

    soname_off = add_str(soname) if soname else -1
    needed_offs = [add_str(lib) for lib in needed]
    runpath_off = add_str(runpath) if runpath else -1

    # Layout offsets before building .dynamic (so DT_STRTAB/DT_SYMTAB have exact addresses):
    # [0..64): ELF64 header
    # [64..176): up to 2 program headers (PT_LOAD + optional PT_DYNAMIC, 56 bytes each)
    # [192..208): .text (16 bytes of AArch64 RET instructions)
    # [208..): .dynstr, .dynsym, .hash, .dynamic, .shstrtab, 6 section headers
    phoff = 64
    phnum = 1 if omit_pt_dynamic else 2
    text_off = 192
    text_bytes = b"\xc0\x03\x5f\xd6" * 4  # 4x AArch64 `ret`
    dynstr_off = 208

    # Build .dynsym entries (24 bytes each): STN_UNDEF + exported (shndx=1=.text) + imported (shndx=0)
    dynsym = bytearray(24)  # STN_UNDEF
    for sym in exported_syms:
        nm_off = add_str(sym)
        # STB_GLOBAL (1) << 4 | STT_FUNC (2) = 0x12, STV_DEFAULT = 0, st_shndx = 1 (.text)
        dynsym.extend(struct.pack("<IBBHQQ", nm_off, 0x12, 0, 1, text_off, 4))
    for sym in imported_syms:
        nm_off = add_str(sym)
        # STB_GLOBAL (1) << 4 | STT_FUNC (2) = 0x12, st_shndx = 0 (SHN_UNDEF)
        dynsym.extend(struct.pack("<IBBHQQ", nm_off, 0x12, 0, 0, 0, 0))
    n_syms = len(dynsym) // 24

    dynsym_off = (dynstr_off + len(dynstr) + 7) & ~7
    hash_off = (dynsym_off + len(dynsym) + 7) & ~7
    # Minimal SysV DT_HASH table (nbucket=1, nchain=n_syms)
    sysv_hash = struct.pack("<II", 1, n_syms) + b"\x00" * ((1 + n_syms) * 4)

    va_bias = pt_load_vaddr - pt_load_offset
    # Build .dynamic entries (16 bytes each)
    dynamic = bytearray()
    for off in needed_offs:
        dynamic.extend(struct.pack("<qQ", DT_NEEDED, off))
    if soname_off >= 0:
        dynamic.extend(struct.pack("<qQ", DT_SONAME, soname_off))
    if runpath_off >= 0:
        dynamic.extend(struct.pack("<qQ", DT_RUNPATH, runpath_off))
    dynamic.extend(struct.pack("<qQ", DT_HASH, hash_off + va_bias))
    dynamic.extend(struct.pack("<qQ", DT_STRTAB, dynstr_off + va_bias))
    dynamic.extend(struct.pack("<qQ", DT_SYMTAB, dynsym_off + va_bias))
    dynamic.extend(struct.pack("<qQ", DT_STRSZ, len(dynstr)))
    dynamic.extend(struct.pack("<qQ", DT_SYMENT, 24))
    dynamic.extend(struct.pack("<qQ", DT_NULL, 0))

    dynamic_off = (hash_off + len(sysv_hash) + 7) & ~7
    shstrtab_off = (dynamic_off + len(dynamic) + 7) & ~7
    shoff = (shstrtab_off + len(shstrtab) + 7) & ~7

    total_len = shoff if strip_sections else (shoff + 6 * 64)
    buf = bytearray(total_len)
    # ELF header
    buf[0:16] = ELF_MAGIC + bytes([ELFCLASS64, ELFDATA2LSB, 1, 0]) + b"\x00" * 8
    struct.pack_into(
        "<HHIQQQIHHHHHH",
        buf,
        16,
        e_type,
        e_machine,
        1,          # e_version
        0,          # e_entry
        phoff,
        0 if strip_sections else shoff,
        0,          # e_flags
        64,         # e_ehsize
        56,         # e_phentsize
        phnum,      # e_phnum
        64,         # e_shentsize
        0 if strip_sections else 6,
        0 if strip_sections else 5,
    )
    # PT_LOAD
    load_filesz = max(shoff - pt_load_offset, 0)
    struct.pack_into(
        "<IIQQQQQQ",
        buf,
        phoff,
        PT_LOAD,
        5,          # PF_R | PF_X
        pt_load_offset,
        pt_load_vaddr,
        pt_load_vaddr,
        load_filesz,
        load_filesz,
        pt_load_align,
    )
    if not omit_pt_dynamic:
        struct.pack_into(
            "<IIQQQQQQ",
            buf,
            phoff + 56,
            PT_DYNAMIC,
            6,          # PF_R | PF_W
            dynamic_off,
            dynamic_off + va_bias,
            dynamic_off + va_bias,
            len(dynamic),
            len(dynamic),
            8,
        )
    buf[text_off : text_off + len(text_bytes)] = text_bytes
    buf[dynstr_off : dynstr_off + len(dynstr)] = dynstr
    buf[dynsym_off : dynsym_off + len(dynsym)] = dynsym
    buf[hash_off : hash_off + len(sysv_hash)] = sysv_hash
    buf[dynamic_off : dynamic_off + len(dynamic)] = dynamic
    buf[shstrtab_off : shstrtab_off + len(shstrtab)] = shstrtab

    if not strip_sections:
        # Section 0: SHT_NULL (already zeros)
        # Section 1: .text (SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=6)
        struct.pack_into("<IIQQQQIIQQ", buf, shoff + 64, sh_name_offs[".text"], 1, 6, text_off, text_off, len(text_bytes), 0, 0, 4, 0)
        # Section 2: .dynstr (SHT_STRTAB=3, SHF_ALLOC=2)
        struct.pack_into("<IIQQQQIIQQ", buf, shoff + 128, sh_name_offs[".dynstr"], 3, 2, dynstr_off, dynstr_off, len(dynstr), 0, 0, 1, 0)
        # Section 3: .dynsym (SHT_DYNSYM=11, SHF_ALLOC=2, link=2, info=1, entsize=24)
        struct.pack_into("<IIQQQQIIQQ", buf, shoff + 192, sh_name_offs[".dynsym"], SHT_DYNSYM, 2, dynsym_off, dynsym_off, len(dynsym), 2, 1, 8, 24)
        # Section 4: .dynamic (SHT_DYNAMIC=6, SHF_WRITE|SHF_ALLOC=3, link=2, entsize=16)
        struct.pack_into("<IIQQQQIIQQ", buf, shoff + 256, sh_name_offs[".dynamic"], SHT_DYNAMIC, 3, dynamic_off, dynamic_off, len(dynamic), 2, 0, 8, 16)
        # Section 5: .shstrtab (SHT_STRTAB=3, flags=0)
        struct.pack_into("<IIQQQQIIQQ", buf, shoff + 320, sh_name_offs[".shstrtab"], 3, 0, 0, shstrtab_off, len(shstrtab), 0, 0, 1, 0)
    return bytes(buf)


def build_synthetic_elf32_hexagon(
    e_flags: int = 0x81,
    needed: Sequence[str] = (),
    soname: str = "libq4_dsp_skel.so",
    e_machine: int = EM_HEXAGON,
    e_type: int = ET_DYN,
    strip_sections: bool = False,
    omit_pt_dynamic: bool = False,
) -> bytes:
    """Construct a valid minimal ELF32 little-endian Hexagon DSP skeleton in memory."""
    dynstr = bytearray(b"\x00")
    str_offsets: Dict[str, int] = {}

    def add_str(s: str) -> int:
        if s not in str_offsets:
            str_offsets[s] = len(dynstr)
            dynstr.extend(s.encode("utf-8") + b"\x00")
        return str_offsets[s]

    soname_off = add_str(soname) if soname else -1
    needed_offs = [add_str(lib) for lib in needed]

    phoff = 52
    phnum = 1 if omit_pt_dynamic else 2
    dynstr_off = 128

    dynamic = bytearray()
    for off in needed_offs:
        dynamic.extend(struct.pack("<iI", DT_NEEDED, off))
    if soname_off >= 0:
        dynamic.extend(struct.pack("<iI", DT_SONAME, soname_off))
    dynamic.extend(struct.pack("<iI", DT_STRTAB, dynstr_off))
    dynamic.extend(struct.pack("<iI", DT_STRSZ, len(dynstr)))
    dynamic.extend(struct.pack("<iI", DT_NULL, 0))

    dynamic_off = (dynstr_off + len(dynstr) + 3) & ~3
    shoff = (dynamic_off + len(dynamic) + 3) & ~3

    total_len = shoff if strip_sections else (shoff + 3 * 40)
    buf = bytearray(total_len)
    buf[0:16] = ELF_MAGIC + bytes([ELFCLASS32, ELFDATA2LSB, 1, 0]) + b"\x00" * 8
    struct.pack_into(
        "<HHIIIIIHHHHHH",
        buf,
        16,
        e_type,
        e_machine,
        1,          # e_version
        0,          # e_entry
        phoff,
        0 if strip_sections else shoff,
        e_flags,
        52,         # e_ehsize
        32,         # e_phentsize
        phnum,      # e_phnum
        40,         # e_shentsize
        0 if strip_sections else 3,
        0,          # e_shstrndx
    )
    # PT_LOAD
    struct.pack_into("<IIIIIIII", buf, phoff, PT_LOAD, 0, 0, 0, shoff, shoff, 5, 0x1000)
    if not omit_pt_dynamic:
        struct.pack_into("<IIIIIIII", buf, phoff + 32, PT_DYNAMIC, dynamic_off, dynamic_off, dynamic_off, len(dynamic), len(dynamic), 6, 4)

    buf[dynstr_off : dynstr_off + len(dynstr)] = dynstr
    buf[dynamic_off : dynamic_off + len(dynamic)] = dynamic

    if not strip_sections:
        # Section 1: SHT_STRTAB (3)
        struct.pack_into("<IIIIIIIIII", buf, shoff + 40, 0, 3, 2, dynstr_off, dynstr_off, len(dynstr), 0, 0, 1, 0)
        # Section 2: SHT_DYNAMIC (6), link=1, entsize=8
        struct.pack_into("<IIIIIIIIII", buf, shoff + 80, 0, SHT_DYNAMIC, 3, dynamic_off, dynamic_off, len(dynamic), 1, 0, 4, 8)
    return bytes(buf)


# ---------------------------------------------------------------------------
# Built-In Fail-Closed Self-Test (`--self-test`)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    """Exercise all 5 verification layers with synthetic positive & negative cases."""
    passed_cases = 0

    def expect(cond: bool, msg: str) -> None:
        nonlocal passed_cases
        if not cond:
            raise AssertionError(f"SELF-TEST FAILED: {msg}")
        passed_cases += 1

    with tempfile.TemporaryDirectory(prefix="harmony_v42_abi_st_") as td:
        tmp = Path(td)

        # 1. ARM64 ELF64 valid + all failure modes
        spec = JNI_BRIDGE_SPECS[0]
        exp_java = {
            f"{spec.jni_symbol_prefix}nativeStartServer",
            f"{spec.jni_symbol_prefix}nativeStopServer",
        }
        good_so = tmp / "good_engine.so"
        good_so.write_bytes(
            build_synthetic_elf64_arm64(
                soname=spec.so_filename,
                exported_syms=sorted(exp_java | {"JNI_OnLoad", "JNI_OnUnload"}),
            )
        )
        r = audit_arm64_jni_so(spec, good_so, exp_java)
        expect(r.passed, f"valid ARM64 ELF64 rejected: {r.failures}")

        # 1b. Non-16KB PT_LOAD (4 KB) MUST FAIL
        bad_4k = tmp / "bad_4k.so"
        bad_4k.write_bytes(
            build_synthetic_elf64_arm64(
                soname=spec.so_filename,
                exported_syms=sorted(exp_java | {"JNI_OnLoad", "JNI_OnUnload"}),
                pt_load_align=0x1000,
            )
        )
        r = audit_arm64_jni_so(spec, bad_4k, exp_java)
        expect((not r.passed) and any("Non-16KB PT_LOAD" in f for f in r.failures), "4KB align not caught")

        # 1c. Vendor DT_NEEDED (libcdsprpc.so) MUST FAIL
        bad_vendor = tmp / "bad_vendor.so"
        bad_vendor.write_bytes(
            build_synthetic_elf64_arm64(
                soname=spec.so_filename,
                exported_syms=sorted(exp_java | {"JNI_OnLoad", "JNI_OnUnload"}),
                needed=("libc.so", "libcdsprpc.so"),
            )
        )
        r = audit_arm64_jni_so(spec, bad_vendor, exp_java)
        expect((not r.passed) and any("libcdsprpc.so" in f for f in r.failures), "vendor DT_NEEDED not caught")

        # 1d. DT_RUNPATH MUST FAIL
        bad_rp = tmp / "bad_rp.so"
        bad_rp.write_bytes(
            build_synthetic_elf64_arm64(
                soname=spec.so_filename,
                exported_syms=sorted(exp_java | {"JNI_OnLoad", "JNI_OnUnload"}),
                runpath="/vendor/lib64",
            )
        )
        r = audit_arm64_jni_so(spec, bad_rp, exp_java)
        expect((not r.passed) and any("DT_RUNPATH" in f for f in r.failures), "RUNPATH not caught")

        # 1e. Missing Kotlin JNI export + leaked internal export MUST FAIL
        bad_sym = tmp / "bad_sym.so"
        bad_sym.write_bytes(
            build_synthetic_elf64_arm64(
                soname=spec.so_filename,
                exported_syms=[f"{spec.jni_symbol_prefix}nativeStartServer", "q4_internal_leak", "JNI_OnLoad", "JNI_OnUnload"],
            )
        )
        r = audit_arm64_jni_so(spec, bad_sym, exp_java)
        expect(
            (not r.passed)
            and any("LEGACY_JNI_SIG_DIFF=1" in f for f in r.failures)
            and any("q4_internal_leak" in f for f in r.failures),
            f"missing/leaked exports not caught: {r.failures}",
        )

        # 2. Hexagon ELF32 valid + wrong arch + DT_NEEDED + check_asm receipt failures
        dspec = DSP_SKEL_SPECS[0]  # dsp_v81
        good_dsp = tmp / "libq4_dsp_skel.so"
        good_dsp_bytes = build_synthetic_elf32_hexagon(e_flags=0x81, needed=())
        good_dsp.write_bytes(good_dsp_bytes)
        good_rec = tmp / "check_asm_v81.json"
        good_rec.write_text(
            json.dumps({
                "passed": True,
                "elf_arch_code": "0x81",
                "elf_needed_libs": [],
                "src_errata_errors": [],
                "missing_asm_symbols": [],
                "total_functions": 420,
                "elf_sha256": sha256_bytes(good_dsp_bytes),
                "hazard_summary": {k: 0 for k in CHECK_ASM_HAZARD_KEYS},
                "failures": [],
            }),
            encoding="utf-8",
        )
        r = audit_hexagon_dsp_so(dspec, good_dsp, receipt_path=good_rec, require_receipt=True)
        expect(r.passed, f"valid Hexagon v81 ELF32 rejected: {r.failures}")

        bad_dsp = tmp / "bad_dsp.so"
        bad_dsp.write_bytes(build_synthetic_elf32_hexagon(e_flags=0x79, needed=("libc.so",)))
        r = audit_hexagon_dsp_so(dspec, bad_dsp)
        expect(
            (not r.passed)
            and any("e_flags mismatch" in f for f in r.failures)
            and any("0 DT_NEEDED" in f for f in r.failures),
            f"bad DSP e_flags/needed not caught: {r.failures}",
        )

        bad_rec = tmp / "bad_check_asm.json"
        bad_rec.write_text(
            json.dumps({
                "passed": True,
                "elf_arch_code": "0x81",
                "elf_needed_libs": [],
                "src_errata_errors": [],
                "missing_asm_symbols": [],
                "total_functions": 420,
                "hazard_summary": {**{k: 0 for k in CHECK_ASM_HAZARD_KEYS}, "xqf32_untyped": 1},
                "failures": [],
            }),
            encoding="utf-8",
        )
        r = audit_hexagon_dsp_so(dspec, good_dsp, receipt_path=bad_rec, require_receipt=True)
        expect((not r.passed) and any("xqf32_untyped=1" in f for f in r.failures), "non-zero hazard not caught")

        # 3. Kotlin <-> C <-> .map parser & type mismatch detection
        kt_f = tmp / "DemoNative.kt"
        kt_f.write_text(
            'package com.harmony.qwen4.demo\n'
            'object DemoNative {\n'
            '  const val LIB = "harmony_demo"\n'
            '  init { System.loadLibrary(LIB) }\n'
            '  @JvmStatic external fun nativeRun(path: String?, count: Int, flag: Boolean): Long\n'
            '}\n',
            encoding="utf-8",
        )
        kp = parse_kotlin_external_funs(kt_f)
        expect(kp["loaded_libs"] == ["harmony_demo"] and len(kp["methods"]) == 1, f"Kotlin parse failed: {kp}")
        m0 = kp["methods"][0]
        expect(
            m0.symbol == "Java_com_harmony_qwen4_demo_DemoNative_nativeRun"
            and m0.return_jni_type == "jlong"
            and m0.param_jni_types == ("jstring", "jint", "jboolean"),
            f"Kotlin JNI mapping wrong: {m0}",
        )

        c_f = tmp / "demo_jni.c"
        c_f.write_text(
            "JNIEXPORT jlong JNICALL\n"
            "Java_com_harmony_qwen4_demo_DemoNative_nativeRun(\n"
            "    JNIEnv *env, jclass cls, jstring path, jint count, jboolean flag) { return 0; }\n",
            encoding="utf-8",
        )
        cp = parse_c_jni_exports(c_f)
        cm0 = cp["methods"][m0.symbol]
        expect(
            cm0.return_jni_type == m0.return_jni_type and cm0.param_jni_types == m0.param_jni_types,
            f"C JNI mapping mismatch: {cm0}",
        )

    print(f"[PASS] verify_v42_jni_abi_parity --self-test: {passed_cases}/{passed_cases} assertions passed")
    return 0


# ---------------------------------------------------------------------------
# Full End-to-End Orchestrator & CLI
# ---------------------------------------------------------------------------

def render_markdown(results: Sequence[CheckResult], overall_passed: bool) -> str:
    n_pass = sum(1 for r in results if r.passed)
    lines = [
        f"# Harmony v4.2.0 JNI ABI & 12-Binary Staging Parity Report — `{'PASS' if overall_passed else 'FAIL'}`",
        "",
        f"- **Checks:** `{n_pass}/{len(results)}` passed",
        "",
        "| Check | Status | Summary |",
        "|---|---|---|",
    ]
    for r in results:
        st = "**PASS**" if r.passed else "**FAIL**"
        lines.append(f"| `{r.name}` | {st} | {r.summary} |")
    all_fails = [(r.name, f) for r in results for f in r.failures]
    if all_fails:
        lines.extend(["", "## Failures", ""])
        for name, f in all_fails:
            lines.append(f"- `{name}`: {f}")
    all_warns = [(r.name, w) for r in results for w in r.warnings]
    if all_warns:
        lines.extend(["", "## Warnings", ""])
        for name, w in all_warns:
            lines.append(f"- `{name}`: {w}")
    return "\n".join(lines) + "\n"


def run_verification(args: argparse.Namespace) -> Tuple[bool, List[CheckResult]]:
    engine_root = Path(args.engine_root).resolve()
    android_root = Path(args.android_root).resolve() if args.android_root else None
    results: List[CheckResult] = []
    expected_exports_by_key: Dict[str, Set[str]] = {}

    # 1. Static 3-way Kotlin <-> C <-> .map parity
    if android_root is not None:
        static_res, expected_exports_by_key = check_static_jni_3way_parity(engine_root, android_root)
        results.extend(static_res)
    else:
        if getattr(args, "require_android_root", False):
            results.append(
                CheckResult(
                    name="jni_3way:android_root",
                    passed=False,
                    summary="--require-android-root set but --android-root was omitted (fail-closed)",
                    failures=[
                        "--require-android-root passed without --android-root; Kotlin external fun <-> C <-> .map "
                        "3-way parity cannot run without an Android checkout."
                    ],
                )
            )
            return False, results
        # Engine-only mode: parse C exports & verify against .map files
        # Issue #409: emit explicit warning so engine-only runs never look like full 3-way Kotlin<->C<->.map parity.
        results.append(
            CheckResult(
                name="jni_3way:scope_notice",
                passed=True,
                summary="ENGINE-ONLY (--android-root omitted; Kotlin external fun <-> .map leg skipped)",
                warnings=[
                    "--android-root was not provided: verified engine C JNIEXPORT <-> .map parity only; "
                    "Kotlin external fun <-> C <-> .map 3-way parity and ENGINE_VERSION.json checks were skipped. "
                    "Pass --android-root <path> (and --require-android-root in cross-repo CI) to verify all 3 legs."
                ],
            )
        )
        for spec in JNI_BRIDGE_SPECS:
            c_path = engine_root / spec.c_relpath
            map_path = engine_root / spec.map_relpath
            failures: List[str] = []
            c_methods: Dict[str, JniMethodDecl] = {}
            c_on = False
            c_un = False
            if not c_path.is_file():
                failures.append(f"Missing {spec.c_relpath}")
            else:
                ci = parse_c_jni_exports(c_path)
                c_methods = ci["methods"]
                c_on = ci["has_onload"]
                c_un = ci["has_onunload"]
                for dup in ci["duplicates"]:
                    failures.append(f"Duplicate C JNIEXPORT in {spec.c_relpath}: {dup}")
                if not c_methods:
                    failures.append(f"No Java_* JNIEXPORT found in {spec.c_relpath}")
                for sym in sorted(c_methods.keys()):
                    if not sym.startswith(spec.jni_symbol_prefix):
                        failures.append(
                            f"Unexpected C JNI prefix in {spec.c_relpath}: {sym} "
                            f"(expected {spec.jni_symbol_prefix}*)"
                        )
                if spec.require_onload_unload:
                    if not c_on:
                        failures.append(f"Missing JNI_OnLoad in {spec.c_relpath}")
                    if not c_un:
                        failures.append(f"Missing JNI_OnUnload in {spec.c_relpath}")
            expected_exports_by_key[spec.artifact_key] = set(c_methods.keys())
            if not map_path.is_file():
                failures.append(f"Missing {spec.map_relpath}")
            else:
                mi = parse_version_script_map(map_path)
                gpats = mi["global_patterns"]
                if not mi["hides_local_star"]:
                    failures.append(f"{spec.map_relpath} missing 'local: *;'")
                if any(pat == "*" for pat in gpats):
                    failures.append(f"{spec.map_relpath} contains forbidden bare '*' global export wildcard")
                for sym in sorted(c_methods.keys()):
                    if not symbol_matched_by_map(sym, gpats):
                        failures.append(f"{spec.map_relpath} hides C export: {sym}")
                if spec.require_onload_unload:
                    for lc in ("JNI_OnLoad", "JNI_OnUnload"):
                        if not symbol_matched_by_map(lc, gpats):
                            failures.append(f"{spec.map_relpath} hides required lifecycle symbol: {lc}")
                all_c_syms = set(c_methods.keys())
                if c_on:
                    all_c_syms.add("JNI_OnLoad")
                if c_un:
                    all_c_syms.add("JNI_OnUnload")
                for pat in gpats:
                    if "*" not in pat and "?" not in pat and pat not in all_c_syms:
                        failures.append(f"Stale explicit export in {spec.map_relpath}: {pat}")
            results.append(
                CheckResult(
                    name=f"jni_c_map:{spec.lib_name}",
                    passed=(len(failures) == 0),
                    summary=f"c={len(c_methods)} onload_unload={int(c_on)}/{int(c_un)}",
                    failures=failures,
                )
            )

    # 2. ENGINE_VERSION.json schema & cryptographic parity
    if android_root is not None:
        results.append(
            check_engine_version_parity(
                android_root=android_root,
                engine_root=engine_root,
                verify_binaries=args.verify_binaries,
                require_all_12=args.require_all_12,
                expected_tag=args.expected_tag,
            )
        )

    # 3. Actual ARM64 JNI .so & Hexagon DSP .so binary audits
    if args.verify_binaries or args.require_all_12:
        nm_bin = args.nm or shutil.which("llvm-nm") or shutil.which("nm")
        receipt_dir = Path(args.check_asm_dir).resolve() if args.check_asm_dir else None

        for spec in JNI_BRIDGE_SPECS:
            so_path: Optional[Path] = None
            if android_root is not None and (android_root / spec.stage_relpath).is_file():
                so_path = android_root / spec.stage_relpath
            elif (engine_root / spec.local_relpath).is_file():
                so_path = engine_root / spec.local_relpath
            elif android_root is not None:
                so_path = android_root / spec.stage_relpath
            else:
                so_path = engine_root / spec.local_relpath
            results.append(
                audit_arm64_jni_so(
                    spec=spec,
                    so_path=so_path,
                    expected_java_exports=expected_exports_by_key.get(spec.artifact_key, set()),
                    nm_bin=nm_bin,
                    require_stack_protector=(not args.no_stack_protector_check),
                )
            )

        used_receipt_paths: Dict[Path, str] = {}
        for dspec in DSP_SKEL_SPECS:
            so_path = None
            if android_root is not None and (android_root / dspec.stage_relpath).is_file():
                so_path = android_root / dspec.stage_relpath
            elif (engine_root / dspec.local_relpath).is_file():
                so_path = engine_root / dspec.local_relpath

            if so_path is None:
                if dspec.required_artifact or args.require_all_12:
                    missing_target = (
                        (android_root / dspec.stage_relpath)
                        if android_root is not None
                        else (engine_root / dspec.local_relpath)
                    )
                    results.append(
                        audit_hexagon_dsp_so(dspec, missing_target, require_receipt=args.require_check_asm)
                    )
                continue

            rec_path: Optional[Path] = None
            if receipt_dir is not None:
                # Strictly require unique per-artifact receipt names (never collide dsp vs img_dsp!)
                cand1 = receipt_dir / f"{dspec.artifact_key}.json"
                cand2 = receipt_dir / f"check_asm_{dspec.artifact_key}.json"
                rec_path = cand1 if cand1.is_file() else (cand2 if cand2.is_file() else cand1)
            else:
                cand = engine_root / dspec.receipt_relpath
                if cand.is_file() or args.require_check_asm:
                    rec_path = cand

            dup_owner: Optional[str] = None
            if rec_path is not None and rec_path.is_file():
                resolved_rec = rec_path.resolve()
                if resolved_rec in used_receipt_paths:
                    dup_owner = used_receipt_paths[resolved_rec]
                else:
                    used_receipt_paths[resolved_rec] = dspec.artifact_key

            dres = audit_hexagon_dsp_so(
                spec=dspec,
                so_path=so_path,
                receipt_path=rec_path,
                require_receipt=args.require_check_asm,
            )
            if dup_owner is not None:
                dres.passed = False
                dres.failures.append(
                    f"Duplicate check_asm receipt reused across {dup_owner} and {dspec.artifact_key}: {rec_path}"
                )
            results.append(dres)

    # 4. Cross-repo environment-variable contract audit
    if args.check_env_contract or args.strict_env_contract:
        if android_root is not None:
            results.append(
                check_env_contract(
                    engine_root=engine_root,
                    android_root=android_root,
                    strict=args.strict_env_contract,
                )
            )
        elif args.strict_env_contract:
            results.append(
                CheckResult(
                    name="env_contract",
                    passed=False,
                    summary="--strict-env-contract requires --android-root",
                    failures=["--strict-env-contract passed without --android-root (fail-closed)"],
                )
            )

    overall_passed = all(r.passed for r in results)
    return overall_passed, results


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Harmony v4.2.0 Engine <-> Android APK JNI ABI & 12-Binary Staging Verifier"
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in fail-closed synthetic self-test")
    ap.add_argument("--engine-root", default=".", help="Path to harmony-hexagon-v81 checkout")
    ap.add_argument("--android-root", default=None, help="Path to harmony-android checkout")
    ap.add_argument(
        "--require-android-root",
        action="store_true",
        help="Fail closed if --android-root is omitted (prevents silent engine-only degradation in cross-repo CI)",
    )
    ap.add_argument(
        "--verify-binaries",
        action="store_true",
        help="Audit built/staged ARM64 .so & Hexagon DSP .so binaries + SHA-256 parity",
    )
    ap.add_argument(
        "--require-all-12",
        action="store_true",
        help="Fail closed unless all 12 native binaries (6 ARM64 + 6 DSP v79/v81/v85) are present & valid",
    )
    ap.add_argument(
        "--require-check-asm",
        action="store_true",
        help="Fail closed if any audited Hexagon DSP skeleton lacks a passing check_asm JSON receipt",
    )
    ap.add_argument(
        "--check-asm-dir",
        default=None,
        help="Directory containing check_asm JSON receipts (<artifact_key>.json or check_asm_<arch>.json)",
    )
    ap.add_argument("--expected-tag", default=None, help="Require exact ENGINE_VERSION.json engine_release_tag")
    ap.add_argument("--nm", default=None, help="Path to llvm-nm / nm for secondary dynamic export cross-check")
    ap.add_argument(
        "--no-stack-protector-check",
        action="store_true",
        help="Skip __stack_chk_fail import check on ARM64 .so files",
    )
    ap.add_argument(
        "--check-env-contract",
        action="store_true",
        help="Audit v4.2 Engine <-> APK environment variables across C and Kotlin trees",
    )
    ap.add_argument(
        "--strict-env-contract",
        action="store_true",
        help="Fail closed on any Android-set contract env var missing in Engine C sources",
    )
    ap.add_argument("--json", dest="json_out", default=None, help="Write machine-readable JSON report")
    ap.add_argument("--markdown", dest="md_out", default=None, help="Write Markdown report")
    ap.add_argument(
        "--emit-engine-version",
        default=None,
        help="Emit ENGINE_VERSION.json snippet from built binaries in --engine-root",
    )
    ap.add_argument("--release-tag", default="v4.2.0", help="Release tag for --emit-engine-version")
    ap.add_argument("--engine-commit", default="", help="40-hex commit SHA for --emit-engine-version")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.emit_engine_version:
        eng_root = Path(args.engine_root).resolve()
        commit = args.engine_commit.strip()
        if not commit:
            try:
                commit = subprocess.check_output(
                    ["git", "-C", str(eng_root), "rev-parse", "HEAD"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            except Exception:
                commit = "0" * 40
        snippet = build_staged_manifest_snippet(eng_root, args.release_tag, commit)
        out_p = Path(args.emit_engine_version)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(snippet, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote manifest snippet ({len(snippet['artifacts'])} binaries) -> {out_p}")

    overall_passed, results = run_verification(args)
    md = render_markdown(results, overall_passed)
    print(md)

    if args.json_out:
        out_j = Path(args.json_out)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "passed": overall_passed,
            "checks": [asdict(r) for r in results],
        }
        out_j.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.md_out:
        out_m = Path(args.md_out)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8", newline="\n")

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
