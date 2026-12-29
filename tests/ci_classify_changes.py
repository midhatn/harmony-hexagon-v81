#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Fail-open stdlib PR path classifier for .github/workflows/ci-verify.yml.

Safety guarantees:
  - Non-PR events (push to main, workflow_dispatch, schedule, etc.) ALWAYS
    return all suites enabled (run_host=true, run_dsp=true, run_hw_quant=true,
    run_fuzz=true).
  - Empty or failed file lists ALWAYS fail open (all suites enabled).
  - Workflow/CI, shared header (include/), test harness (tests/), build/tool
    script (tools/, scripts/), and unknown paths ALWAYS fail open to all suites.
  - Cross-pillar dependencies are explicitly tracked:
      * src_reflex/** -> run_host + run_hw_quant + run_fuzz (hw_quant/reflex builds it)
      * hw_quant/v4/** and hw_quant/engram/** -> ALL suites (shared C headers)
      * Cross-language C ABI headers (src_audio/*.h, src_ocr/*.h, dsp/*.h, dsp_img/*.h)
        and dsp/{q4_dequant_ref,q4_iq_tables,q4_fitq_ops}.c -> also trigger run_hw_quant
      * dsp/** and dsp_img/** -> run_dsp + run_host + run_fuzz (host links DSP ref & analyzes dsp/)
      * src/**, src_img/**, src_ocr/**, src_audio/**, web/** -> run_host + run_fuzz
  - Explicit docs-only files (*.md, docs/** non-code, LICENSE*, NOTICE*,
    CITATION.cff, .gitignore, .gitattributes, image assets under docs/) skip
    heavy C/DSP/Python/Fuzz workers while hygiene-and-static ALWAYS runs.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Dict, Iterable, List

ALL_ON: Dict[str, bool] = {
    "run_host": True,
    "run_dsp": True,
    "run_hw_quant": True,
    "run_fuzz": True,
}

DOCS_EXACT = {
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "NOTICE",
    "NOTICE.md",
    "NOTICE.txt",
    "CITATION.cff",
    ".gitignore",
    ".gitattributes",
    ".editorconfig",
}

DOCS_EXTS = {
    ".md",
    ".txt",
    ".rst",
    ".png",
    ".svg",
    ".jpg",
    ".jpeg",
    ".webp",
    ".pdf",
}

CODE_EXTS = {
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".s",
    ".S",
    ".py",
    ".sh",
    ".idl",
    ".comp",
    ".glsl",
    ".spv",
    ".mk",
    ".cmake",
    ".yml",
    ".yaml",
    ".json",
    ".toml",
}


# DSP reference C sources compiled directly by hw_quant/v7/test_fitq2_conformance.py
HW_QUANT_DSP_C_DEPS = {
    "dsp/q4_dequant_ref.c",
    "dsp/q4_iq_tables.c",
    "dsp/q4_fitq_ops.c",
}


def _norm_path(raw: str) -> str:
    p = raw.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _is_docs_only_file(path: str) -> bool:
    if not path:
        return False
    p = pathlib.PurePosixPath(path)
    name = p.name
    ext = p.suffix.lower()
    if name in DOCS_EXACT:
        return True
    if ext == ".md":
        return True
    if path.startswith("docs/") and ext in DOCS_EXTS and ext not in CODE_EXTS:
        return True
    if len(p.parts) == 1 and ext in {".png", ".svg", ".jpg", ".jpeg", ".webp"}:
        return True
    return False


def classify_changes(event_name: str, changed_files: Iterable[str]) -> Dict[str, bool]:
    """Return {run_host, run_dsp, run_hw_quant, run_fuzz} fail-open booleans."""
    if event_name != "pull_request":
        return dict(ALL_ON)

    files: List[str] = [_norm_path(f) for f in changed_files if f and f.strip()]
    if not files:
        return dict(ALL_ON)

    flags: Dict[str, bool] = {
        "run_host": False,
        "run_dsp": False,
        "run_hw_quant": False,
        "run_fuzz": False,
    }

    for f in files:
        if _is_docs_only_file(f):
            continue

        # Shared headers, workflows, test harnesses, scripts, tools -> ALL ON.
        if (
            f.startswith(".github/")
            or f.startswith("include/")
            or f.startswith("tests/")
            or f.startswith("tools/")
            or f.startswith("scripts/")
        ):
            return dict(ALL_ON)

        # hw_quant/v4 and hw_quant/engram contain C headers included by dsp/ & formal contracts.
        if f.startswith("hw_quant/v4/") or f.startswith("hw_quant/engram/"):
            return dict(ALL_ON)

        # Pure hw_quant Python packs/tests
        if f.startswith("hw_quant/"):
            flags["run_hw_quant"] = True
            continue

        # DSP C/ASM/headers -> DSP golden + Host (links DSP ref + analyzes dsp/) + Fuzz;
        # DSP headers (e.g. dsp/q4_lmhead_w2.h) and FITQ2/dequant ref C files also trigger hw_quant.
        if f.startswith("dsp/") or f.startswith("dsp_img/"):
            flags["run_dsp"] = True
            flags["run_host"] = True
            flags["run_fuzz"] = True
            if f.endswith(".h") or f in HW_QUANT_DSP_C_DEPS:
                flags["run_hw_quant"] = True
            continue

        # src_reflex is compiled & tested by BOTH host C11 AND hw_quant/reflex
        if f.startswith("src_reflex/"):
            flags["run_host"] = True
            flags["run_hw_quant"] = True
            flags["run_fuzz"] = True
            continue

        # Host C11 pillars & embedded web UI; audio/ocr C ABI headers are parsed by hw_quant tests
        # (e.g. src_audio/q4_audio_format.h, src_audio/q4_eager_duplex.h, src_ocr/q4_vlocr.h).
        if (
            f.startswith("src/")
            or f.startswith("src_img/")
            or f.startswith("src_ocr/")
            or f.startswith("src_audio/")
            or f.startswith("web/")
        ):
            flags["run_host"] = True
            flags["run_fuzz"] = True
            if (f.startswith("src_audio/") or f.startswith("src_ocr/")) and f.endswith(".h"):
                flags["run_hw_quant"] = True
            continue

        # Unknown path -> fail open to ALL ON.
        return dict(ALL_ON)

    return flags


def run_self_test() -> int:
    cases = [
        ("push_main_always_all", "push", ["README.md"], ALL_ON),
        ("workflow_dispatch_always_all", "workflow_dispatch", ["docs/guide.md"], ALL_ON),
        ("empty_pr_fails_open", "pull_request", [], ALL_ON),
        (
            "docs_only_pr",
            "pull_request",
            ["README.md", "docs/ARCHITECTURE.md", "docs/diagram.svg", "LICENSE"],
            {"run_host": False, "run_dsp": False, "run_hw_quant": False, "run_fuzz": False},
        ),
        (
            "docs_with_script_fails_open",
            "pull_request",
            ["docs/helper.py"],
            ALL_ON,
        ),
        (
            "host_c_only_skips_dsp_and_hwquant",
            "pull_request",
            ["src/http_server.c", "src_audio/q4_asr_cohere2.c", "web/index.html"],
            {"run_host": True, "run_dsp": False, "run_hw_quant": False, "run_fuzz": True},
        ),
        (
            "reflex_triggers_hwquant_too",
            "pull_request",
            ["src_reflex/q4_reflex.c"],
            {"run_host": True, "run_dsp": False, "run_hw_quant": True, "run_fuzz": True},
        ),
        (
            "dsp_triggers_dsp_host_fuzz_not_hwquant",
            "pull_request",
            ["dsp/qsa_attn.c", "dsp_img/img_attn.c"],
            {"run_host": True, "run_dsp": True, "run_hw_quant": False, "run_fuzz": True},
        ),
        (
            "hwquant_python_only",
            "pull_request",
            ["hw_quant/audio/test_q4aud_converters.py", "hw_quant/v7/test_v7_prep.py"],
            {"run_host": False, "run_dsp": False, "run_hw_quant": True, "run_fuzz": False},
        ),
        (
            "hwquant_v4_header_fails_open_all",
            "pull_request",
            ["hw_quant/v4/q4_fitq_format.h"],
            ALL_ON,
        ),
        (
            "hwquant_engram_header_fails_open_all",
            "pull_request",
            ["hw_quant/engram/q4_engram_hash.h"],
            ALL_ON,
        ),
        (
            "include_header_triggers_all",
            "pull_request",
            ["include/q4_format.h"],
            ALL_ON,
        ),
        (
            "workflow_edit_triggers_all",
            "pull_request",
            [".github/workflows/ci-verify.yml"],
            ALL_ON,
        ),
        (
            "tests_edit_triggers_all",
            "pull_request",
            ["tests/run_static_analysis_gate.sh"],
            ALL_ON,
        ),
        (
            "unknown_top_level_fails_open_all",
            "pull_request",
            ["new_component/foo.c"],
            ALL_ON,
        ),
        (
            "mixed_dsp_and_hwquant",
            "pull_request",
            ["dsp/q4_engine.c", "hw_quant/v7/pack_v7.py", "README.md"],
            {"run_host": True, "run_dsp": True, "run_hw_quant": True, "run_fuzz": True},
        ),
        (
            "cross_lang_audio_header_triggers_hwquant",
            "pull_request",
            ["src_audio/q4_audio_format.h"],
            {"run_host": True, "run_dsp": False, "run_hw_quant": True, "run_fuzz": True},
        ),
        (
            "cross_lang_duplex_header_triggers_hwquant",
            "pull_request",
            ["src_audio/q4_eager_duplex.h"],
            {"run_host": True, "run_dsp": False, "run_hw_quant": True, "run_fuzz": True},
        ),
        (
            "cross_lang_ocr_header_triggers_hwquant",
            "pull_request",
            ["src_ocr/q4_vlocr.h"],
            {"run_host": True, "run_dsp": False, "run_hw_quant": True, "run_fuzz": True},
        ),
        (
            "cross_lang_dsp_lmhead_header_triggers_hwquant",
            "pull_request",
            ["dsp/q4_lmhead_w2.h"],
            {"run_host": True, "run_dsp": True, "run_hw_quant": True, "run_fuzz": True},
        ),
        (
            "cross_lang_dsp_dequant_ref_triggers_hwquant",
            "pull_request",
            ["dsp/q4_dequant_ref.c"],
            {"run_host": True, "run_dsp": True, "run_hw_quant": True, "run_fuzz": True},
        ),
    ]
    for name, ev, files, expected in cases:
        got = classify_changes(ev, files)
        if got != expected:
            print(f"[FAIL] {name}: got={got} expected={expected}", file=sys.stderr)
            return 1
    print(f"[PASS] ci_classify_changes --self-test: {len(cases)}/{len(cases)} cases passed")
    return 0


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-open PR path classifier for CI Verify")
    ap.add_argument("--event", default="push", help="GitHub event name (pull_request, push, etc.)")
    ap.add_argument("--files", nargs="*", default=None, help="Explicit changed file list (reads stdin if omitted)")
    ap.add_argument("--github-output", default="", help="Optional path to append key=value outputs")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.files is not None:
        changed = args.files
    else:
        changed = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]

    res = classify_changes(args.event, changed)
    lines = [f"{k}={'true' if v else 'false'}" for k, v in res.items()]
    for ln in lines:
        print(ln)
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8", newline="\n") as fh:
            for ln in lines:
                fh.write(ln + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
