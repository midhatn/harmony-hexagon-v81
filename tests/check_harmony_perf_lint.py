#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Sub-second clean-room static performance & safety linter for Harmony Engine C11/C++.

Zero external dependencies (Python 3 stdlib only, < 1 s full-repo scan).
Zero file-level exemptions: every justified exception MUST carry an inline
`// perf-lint-ok: <non-empty reason>` comment on the offending line (or the
immediately preceding line).

Enforced Rules:
  1. hot-getenv
       Uncached `getenv()` inside loops or hot per-token/per-step/DSP functions
       (excluding cold init/config/parse/print/test helpers and one-time static guards).
  2. hot-alloc-sync
       Dynamic allocation (`malloc`/`calloc`/`realloc`/`mmap`) or `DMA_BUF_IOCTL_SYNC`
       inside inner `for`/`while` loops of hot per-token/per-step/DSP kernel functions.
  3. silent-fastpath-bypass
       Negative capability dispatch (`if (!can_hmx)`, `if (!has_hvx)`, `if (!use_hmx)`,
       `if (!hmx_enabled)`) lacking a typed reason (`q4_perf_*`), fallback counter, or
       explicit diagnostic log in the branch body.
  4. silent-skip-test-loop
       Test loop skip (`if (!...supported...) continue;` / `if (!can_...) continue;`)
       inside `tests/` or `test_*.c` that silently skips broken shapes without logging,
       counting, or asserting.
  5. static-mutable-scratch
       Non-`const`, non-`_Atomic`, non-sync-primitive `static` array buffers (`>= 64`
       elements/bytes) inside runtime library code (`src/`, `dsp/`, `src_img/`,
       `src_audio/`, `src_ocr/`, `src_reflex/`, `src_av_video/`) that break thread
       and multi-agent reentrancy.
  6. unguarded-idx-gather
       Signed `int`/`int32_t` token/expert/block index used directly as an array
       subscript in a hot gather loop without a prior lower/upper bounds guard in the
       same block.
  7. layer-include-leak
       Architectural boundary violations:
         - `dsp/` and `dsp_img/` must NEVER `#include` host-only headers
           (`http_server.h`, `agent_pool.h`, `android/log.h`, `jni.h`,
           `<pthread.h>`, `<sys/socket.h>`).
         - Public ABI headers in `include/` must NEVER `#include` private `src/`
           server/runtime headers (`http_server.h`, `agent_pool.h`, `cli_file_attach.h`).

Usage:
  python3 -B tests/check_harmony_perf_lint.py --self-test
  python3 -B tests/check_harmony_perf_lint.py
  python3 -B tests/check_harmony_perf_lint.py --strict --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_SCAN_DIRS: Tuple[str, ...] = (
    "include",
    "src",
    "dsp",
    "dsp_img",
    "src_img",
    "src_ocr",
    "src_audio",
    "src_reflex",
    "src_av_video",
    "tests",
)

RUNTIME_LIB_DIRS: Set[str] = {
    "src",
    "dsp",
    "dsp_img",
    "src_img",
    "src_ocr",
    "src_audio",
    "src_reflex",
    "src_av_video",
}

DSP_DIRS: Set[str] = {"dsp", "dsp_img"}
SKIP_DIR_NAMES: Set[str] = {"build", ".git", "__pycache__", "third_party", "results"}
SOURCE_EXTS: Set[str] = {".c", ".h", ".cc", ".cpp", ".hpp"}

# Inline exemption requires a non-empty reason: `// perf-lint-ok: <reason>`
RE_LINT_OK = re.compile(r"//\s*perf-lint-ok\s*:\s*([A-Za-z0-9_][^\n]*)|/\*\s*perf-lint-ok\s*:\s*([A-Za-z0-9_][^*]*)\*/")
RE_LINT_OK_EMPTY = re.compile(r"(?://|/\*)\s*perf-lint-ok\s*:?\s*(?:\*/)?\s*$")

RE_INCLUDE = re.compile(r"^\s*#\s*include\s*([<\"])([^>\"]+)[>\"]")
DSP_FORBIDDEN_INCLUDES: Tuple[str, ...] = (
    "http_server.h",
    "agent_pool.h",
    "cli_file_attach.h",
    "android/log.h",
    "jni.h",
    "pthread.h",
    "sys/socket.h",
    "netinet/in.h",
    "arpa/inet.h",
)
INCLUDE_FORBIDDEN_INCLUDES: Tuple[str, ...] = (
    "http_server.h",
    "agent_pool.h",
    "cli_file_attach.h",
    "visual_cache.h",
    "adpf_hint.h",
)

# Function header heuristic for C/C11 definitions
RE_FUNC_DEF = re.compile(
    r"^\s*(?:(?:static|inline|extern|const|volatile|unsigned|signed|struct|enum|"
    r"__attribute__\s*\(\([^)]*\)\))\s+)*"
    r"[A-Za-z_][A-Za-z0-9_*\s]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{"
)

RE_HOT_FUNC_NAME = re.compile(
    r"(?:^|_)(?:step|forward|decode|prefill|attend|gemv|gemm|matmul|moe|hvx|hmx|"
    r"dequant|quant|sample|dispatch|kernel|rmsnorm|rope|softmax|silu|swiglu|"
    r"deltanet|gdn|qsa|conv1d|infer|run_layer|layer_fwd|draft_step|verify_step)(?:$|_)",
    re.IGNORECASE,
)
RE_COLD_FUNC_NAME = re.compile(
    r"(?:^|_)(?:init|open|create|destroy|close|free|reset|config|cfg|default|"
    r"parse|env|print|format|dump|log|stats|telemetry|info|bench|test|self_test|"
    r"usage|help|main|load|save|export|attach|resume|suspend|validate|check|"
    r"setup|alloc|reserve|grow|shrink|reclaim|ensure|resolve|discover|apply|"
    r"decode_(?:png|jpeg|jpg|bmp|ppm|pgm|webp|gif|wav|mp4|video|audio|base64|utf8|chunk|hdr|header|json|data_uri))(?:$|_)",
    re.IGNORECASE,
)

RE_LOOP_HEAD = re.compile(r"\b(?:for|while)\s*\(")
RE_GETENV_CALL = re.compile(r"\bgetenv\s*\(")
RE_ONCE_GUARD = re.compile(
    r"\b(?:pthread_once|atomic_exchange|__atomic_compare_exchange_n?|__atomic_load_n?|s_inited|inited|initialized|cached|once)\b"
)
RE_HOT_ALLOC_SYNC = re.compile(
    r"\b(?:malloc|calloc|realloc|mmap|posix_memalign)\s*\(|\bDMA_BUF_IOCTL_SYNC\b"
)
RE_DEBUG_ONLY_IF = re.compile(r"\bif\s*\([^\n]*\b(?:dbg|debug_emit|on_tensor)\b")
RE_NEG_CAP_IF = re.compile(
    r"\bif\s*\(\s*!\s*(?:[A-Za-z_][A-Za-z0-9_.]*(?:->|\.))?"
    r"(can_hmx|has_hmx|use_hmx|hmx_enabled|can_hvx|has_hvx|use_hvx|can_smmla|has_smmla|can_fastpath)\b"
)
RE_CAP_JUSTIFIED = re.compile(
    r"\b(?:q4_perf_[A-Za-z0-9_]*|Q4_PERF_[A-Za-z0-9_]*|fallback|scalar_fallback|warn|WARN|fprintf|LOGW|reason|err|return\s+-|return\s+false)\b"
)
RE_SILENT_TEST_SKIP = re.compile(
    r"\bif\s*\(\s*!\s*(?:\([^)\n]*\)|[^)\n])*(?:supported|support|can_|has_|avail|enabled)(?:\([^)\n]*\)|[^)\n])*\)\s*(?:\{\s*)?continue\s*;"
)
RE_TEST_SKIP_LOGGED = re.compile(
    r"\b(?:fprintf|printf|CHECK|assert|skipped|skip_cnt|n_skip|LOG|warn)\b",
    re.IGNORECASE,
)
RE_STATIC_MUTABLE_BUF = re.compile(
    r"^\s*static\s+(?!const\b)(?!_Atomic\b)(?!pthread_)"
    r"(?:unsigned\s+|signed\s+)?"
    r"(?:char|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|float|double|size_t)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(0x[0-9a-fA-F]+|\d+|[A-Z][A-Z0-9_]*)\s*\]"
)
RE_ONCE_LUT_OR_CFG_NAME = re.compile(
    r"(?:_(?:lut|tbl|tab|table|crc|crc32|dir|path|msg|err|error|env|applied)(?:_|\b)|^g_(?:error|err|dsp_env|dsp_path|ocr_dsp|crc))",
    re.IGNORECASE,
)
RE_SIGNED_IDX_DECL = re.compile(
    r"\b(?:int|int32_t)\s+([A-Za-z_]*(?:tok_id|token_id|expert_id|exp_id|blk_id|page_id|slot_id|kv_idx)[A-Za-z0-9_]*)\s*="
)
RE_GATHER_INDEX_USE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]"
)

_RE_STRIP_C = re.compile(
    r'(/\*[\s\S]*?\*/)'
    r'|//[^\n]*'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|'(?:\\.|[^'\\\n])*'"
)

ALL_RULES: Tuple[str, ...] = (
    "hot-getenv",
    "hot-alloc-sync",
    "silent-fastpath-bypass",
    "silent-skip-test-loop",
    "static-mutable-scratch",
    "unguarded-idx-gather",
    "layer-include-leak",
)

# Default hard-fail rules (100% high-precision, zero-false-positive on clean code)
DEFAULT_ERROR_RULES: Set[str] = {
    "hot-getenv",
    "hot-alloc-sync",
    "silent-fastpath-bypass",
    "silent-skip-test-loop",
    "static-mutable-scratch",
    "unguarded-idx-gather",
    "layer-include-leak",
}


@dataclass
class LintFinding:
    rule: str
    severity: str  # "error" or "warn"
    file: str
    line: int
    message: str
    snippet: str


def strip_comments_and_strings(text: str) -> str:
    """Strip C/C++ comments and string/char literals in single-pass C-speed regex while preserving newlines."""
    return _RE_STRIP_C.sub(lambda m: "\n" * m.group(1).count("\n") if m.group(1) else "", text)


def _has_valid_lint_ok(raw_lines: Sequence[str], line_idx_0: int) -> Tuple[bool, bool]:
    """Return (has_valid_ok, has_empty_ok_violation) for 0-based line index."""
    for idx in (line_idx_0, line_idx_0 - 1):
        if 0 <= idx < len(raw_lines):
            ln = raw_lines[idx]
            if "perf-lint-ok" in ln:
                if RE_LINT_OK.search(ln):
                    return True, False
                if RE_LINT_OK_EMPTY.search(ln):
                    return False, True
    return False, False


def _is_test_file(rel_posix: str) -> bool:
    parts = Path(rel_posix).parts
    name = Path(rel_posix).name.lower()
    if "tests" in parts or "tests_sim" in parts or "fuzz" in parts:
        return True
    return name.startswith("test_") or name.endswith("_test.c")


def _top_dir(rel_posix: str) -> str:
    parts = Path(rel_posix).parts
    return parts[0] if parts else ""


def _is_hot_function(func_name: str, top_dir: str) -> bool:
    if not func_name:
        return False
    if RE_COLD_FUNC_NAME.search(func_name):
        return False
    if top_dir in DSP_DIRS:
        return True
    return RE_HOT_FUNC_NAME.search(func_name) is not None


def _parse_const_dim(dim_tok: str) -> Optional[int]:
    try:
        return int(dim_tok, 0)
    except ValueError:
        return None


def scan_source_text(
    rel_posix: str,
    raw_text: str,
    enabled_rules: Set[str],
    error_rules: Set[str],
) -> List[LintFinding]:
    findings: List[LintFinding] = []
    top = _top_dir(rel_posix)
    is_test = _is_test_file(rel_posix)
    is_runtime_lib = (top in RUNTIME_LIB_DIRS) and not is_test

    # Fast-path: skip files that cannot possibly trigger any active rule
    has_any_getenv = ("getenv" in raw_text)
    has_any_alloc = any(
        tok in raw_text for tok in ("malloc", "calloc", "realloc", "mmap", "posix_memalign", "DMA_BUF_IOCTL_SYNC")
    )
    has_any_neg_cap = any(
        tok in raw_text for tok in ("can_hmx", "has_hmx", "use_hmx", "hmx_enabled", "can_hvx", "has_hvx", "use_hvx", "can_smmla", "has_smmla", "can_fastpath")
    )
    has_any_continue = ("continue" in raw_text)
    has_any_static = ("static" in raw_text)
    has_any_signed_idx = any(
        tok in raw_text for tok in ("tok_id", "token_id", "expert_id", "exp_id", "blk_id", "page_id", "slot_id", "kv_idx")
    )
    need_inc_check = (not is_test) and (top in DSP_DIRS or top == "include") and ("#include" in raw_text or "# include" in raw_text)
    need_body_scan = (
        has_any_getenv
        or (is_runtime_lib and (has_any_alloc or has_any_neg_cap or has_any_static or has_any_signed_idx))
        or (is_test and has_any_continue)
        or need_inc_check
    )
    if not need_body_scan:
        return findings

    raw_lines = raw_text.splitlines()
    code_text = strip_comments_and_strings(raw_text)
    code_lines = code_text.splitlines()
    if len(code_lines) < len(raw_lines):
        code_lines.extend([""] * (len(raw_lines) - len(code_lines)))

    def emit(rule: str, line_idx_0: int, msg: str) -> None:
        if rule not in enabled_rules:
            return
        ok, empty_ok = _has_valid_lint_ok(raw_lines, line_idx_0)
        if ok:
            return
        snip = raw_lines[line_idx_0].strip() if 0 <= line_idx_0 < len(raw_lines) else ""
        if empty_ok:
            msg = f"{msg} (invalid empty perf-lint-ok comment; must state a concrete reason)"
        sev = "error" if rule in error_rules else "warn"
        findings.append(LintFinding(rule=rule, severity=sev, file=rel_posix, line=line_idx_0 + 1, message=msg, snippet=snip))

    # Track brace depth, current function, preprocessor host-ref guards, and active loop brace depths
    brace_depth = 0
    cur_func = ""
    cur_func_start_depth = -1
    cur_func_hot = False
    loop_depths: List[int] = []
    debug_depths: List[int] = []
    pending_loop = False
    pending_loop_single_stmt = False
    pp_stack: List[Tuple[str, bool]] = []
    signed_idx_vars: Dict[str, Tuple[int, bool]] = {}
    need_loop_track = (
        has_any_getenv
        or (is_runtime_lib and (has_any_alloc or has_any_signed_idx))
        or (is_test and has_any_continue)
    )

    # Hoist rule enable flags out of the per-line hot loop
    r_hot_getenv = has_any_getenv and not is_test and ("hot-getenv" in enabled_rules)
    r_hot_alloc = has_any_alloc and is_runtime_lib and ("hot-alloc-sync" in enabled_rules)
    r_silent_fp = has_any_neg_cap and is_runtime_lib and ("silent-fastpath-bypass" in enabled_rules)
    r_silent_skip = has_any_continue and is_test and ("silent-skip-test-loop" in enabled_rules)
    r_static_buf = has_any_static and is_runtime_lib and ("static-mutable-scratch" in enabled_rules)
    r_unguarded_idx = has_any_signed_idx and is_runtime_lib and ("unguarded-idx-gather" in enabled_rules)

    for idx, cln in enumerate(code_lines):
        # Rule 7: layer-include-leak + #ifdef __hexagon__ preprocessor stack
        if need_inc_check:
            rln = raw_lines[idx]
            if "#" in rln:
                s_rln = rln.lstrip()
                if s_rln.startswith("#"):
                    if "include" in s_rln:
                        mi = RE_INCLUDE.match(rln)
                        if mi:
                            inc_target = mi.group(2).strip()
                            in_non_hexagon_guard = any(
                                (kind == "hex_pos" and in_else) or (kind == "hex_neg" and not in_else)
                                for kind, in_else in pp_stack
                            )
                            if top in DSP_DIRS:
                                for forb in DSP_FORBIDDEN_INCLUDES:
                                    if inc_target == forb or inc_target.endswith("/" + forb):
                                        if forb == "pthread.h" and in_non_hexagon_guard:
                                            break
                                        emit(
                                            "layer-include-leak",
                                            idx,
                                            f"DSP file in {top}/ must not include host/OS header '{inc_target}'",
                                        )
                                        break
                            elif top == "include":
                                for forb in INCLUDE_FORBIDDEN_INCLUDES:
                                    if inc_target == forb or inc_target.endswith("/" + forb):
                                        emit(
                                            "layer-include-leak",
                                            idx,
                                            f"Public ABI header in include/ must not include private runtime header '{inc_target}'",
                                        )
                                        break
                    elif "__hexagon__" in s_rln:
                        if re.match(r"^#\s*ifdef\s+__hexagon__\b|^#\s*if\s+defined\s*\(\s*__hexagon__\s*\)", s_rln):
                            pp_stack.append(("hex_pos", False))
                        elif re.match(r"^#\s*ifndef\s+__hexagon__\b|^#\s*if\s+!\s*defined\s*\(\s*__hexagon__\s*\)", s_rln):
                            pp_stack.append(("hex_neg", False))
                        else:
                            pp_stack.append(("other", False))
                    elif re.match(r"^#\s*if\b|^#\s*ifdef\b|^#\s*ifndef\b", s_rln):
                        pp_stack.append(("other", False))
                    elif re.match(r"^#\s*else\b", s_rln) and pp_stack:
                        kind, _ = pp_stack[-1]
                        pp_stack[-1] = (kind, True)
                    elif re.match(r"^#\s*endif\b", s_rln) and pp_stack:
                        pp_stack.pop()

        if not cln:
            continue

        has_open = "{" in cln
        has_close = "}" in cln

        # Detect top-level function definitions (fast substring precheck)
        if brace_depth == 0 and has_open and "(" in cln:
            mf = RE_FUNC_DEF.match(cln)
            if mf:
                cur_func = mf.group(1)
                cur_func_start_depth = 1
                cur_func_hot = _is_hot_function(cur_func, top) and not is_test
                loop_depths.clear()
                debug_depths.clear()
                signed_idx_vars.clear()

        in_loop = bool(loop_depths) or pending_loop_single_stmt

        # Rule 1: hot-getenv
        if r_hot_getenv and "getenv" in cln and (in_loop or cur_func_hot) and RE_GETENV_CALL.search(cln):
            win_lo = max(0, idx - 4)
            win_hi = min(len(code_lines), idx + 2)
            local_win = "\n".join(code_lines[win_lo:win_hi])
            if not RE_ONCE_GUARD.search(local_win):
                where = f"loop in {cur_func or '<file>'}" if in_loop else f"hot function '{cur_func}'"
                emit(
                    "hot-getenv",
                    idx,
                    f"uncached getenv() in {where}; cache once at cold init or justify with '// perf-lint-ok: <reason>'",
                )

        # Rule 2: hot-alloc-sync (inside loops of hot functions, excluding debug-capture branches)
        if r_hot_alloc and in_loop and cur_func_hot and not debug_depths:
            if "(" in cln or "DMA_BUF_IOCTL_SYNC" in cln:
                m_as = RE_HOT_ALLOC_SYNC.search(cln)
                if m_as:
                    emit(
                        "hot-alloc-sync",
                        idx,
                        f"'{m_as.group(0).strip()}' inside hot loop of '{cur_func}'; hoist out of per-token/per-step loop",
                    )

        # Rule 3: silent-fastpath-bypass
        if r_silent_fp and "!" in cln and "if" in cln:
            m_cap = RE_NEG_CAP_IF.search(cln)
            if m_cap:
                win_hi = min(len(raw_lines), idx + 6)
                branch_win = "\n".join(raw_lines[idx:win_hi])
                if not RE_CAP_JUSTIFIED.search(branch_win):
                    emit(
                        "silent-fastpath-bypass",
                        idx,
                        f"negative capability branch '!{m_cap.group(1)}' lacks typed q4_perf_* reason or fallback telemetry",
                    )

        # Rule 4: silent-skip-test-loop
        if r_silent_skip and in_loop and "continue" in cln:
            if RE_SILENT_TEST_SKIP.search(cln):
                win_lo = max(0, idx - 2)
                win_hi = min(len(raw_lines), idx + 3)
                ctx_win = "\n".join(raw_lines[win_lo:win_hi])
                if not RE_TEST_SKIP_LOGGED.search(ctx_win):
                    emit(
                        "silent-skip-test-loop",
                        idx,
                        "silent 'continue' on unsupported shape/capability inside test loop masks regressions; assert or log",
                    )

        # Rule 5: static-mutable-scratch (non-const static buffer >= 64 elements in runtime lib,
        # excluding one-time initialized immutable LUT/CRC/config tables guarded by once/atomic)
        if r_static_buf and "static" in cln and "[" in cln:
            m_st = RE_STATIC_MUTABLE_BUF.match(cln)
            if m_st:
                var_name = m_st.group(1)
                dim_val = _parse_const_dim(m_st.group(2))
                if dim_val is None or dim_val >= 64:
                    win_hi = min(len(code_lines), idx + 8)
                    near_win = "\n".join(code_lines[idx:win_hi])
                    is_once_lut = bool(RE_ONCE_LUT_OR_CFG_NAME.search(var_name)) or bool(RE_ONCE_GUARD.search(near_win))
                    if not is_once_lut:
                        emit(
                            "static-mutable-scratch",
                            idx,
                            f"mutable static scratch buffer '{var_name}[{m_st.group(2)}]' breaks thread/multi-agent reentrancy",
                        )

        # Rule 6: unguarded-idx-gather (signed token/expert/page/slot ID indexed without bounds check in hot loop)
        if r_unguarded_idx and in_loop and cur_func_hot:
            if "=" in cln and ("int " in cln or "int32_t " in cln):
                m_decl = RE_SIGNED_IDX_DECL.search(cln)
                if m_decl:
                    signed_idx_vars[m_decl.group(1)] = (brace_depth, False)
            if signed_idx_vars:
                for vname, (vdepth, guarded) in list(signed_idx_vars.items()):
                    if not guarded and vname in cln:
                        if re.search(
                            rf"\b{re.escape(vname)}\s*(?:<|<=|>|>=)\s*0\b|\(\s*(?:uint32_t|size_t)\s*\)\s*{re.escape(vname)}\s*<",
                            cln,
                        ):
                            signed_idx_vars[vname] = (vdepth, True)
                        elif "[" in cln:
                            for mg in RE_GATHER_INDEX_USE.finditer(cln):
                                if mg.group(1) == vname:
                                    emit(
                                        "unguarded-idx-gather",
                                        idx,
                                        f"signed gather index '{vname}' subscripted in hot loop of '{cur_func}' without prior bounds check",
                                    )
                                    signed_idx_vars[vname] = (vdepth, True)
                                    break

        # Update loop, debug-branch & brace tracking after evaluating line
        opens = cln.count("{") if has_open else 0
        closes = cln.count("}") if has_close else 0
        if opens or closes:
            next_depth = brace_depth + opens - closes
            if next_depth < 0:
                next_depth = 0
        else:
            next_depth = brace_depth

        if pending_loop_single_stmt and cln.strip():
            pending_loop_single_stmt = False

        if need_loop_track:
            if opens > 0 and ("dbg" in cln or "on_tensor" in cln or "debug_emit" in cln):
                if RE_DEBUG_ONLY_IF.search(cln) and cln.rstrip().endswith("{"):
                    debug_depths.append(next_depth)

            if ("for" in cln or "while" in cln) and "(" in cln and RE_LOOP_HEAD.search(cln):
                if cln.rstrip().endswith("{") or opens > closes:
                    loop_depths.append(next_depth)
                    pending_loop = False
                elif ";" not in cln.split(")", 1)[-1]:
                    pending_loop = True
            elif pending_loop and cln.strip():
                if opens > 0:
                    loop_depths.append(next_depth)
                    pending_loop = False
                else:
                    pending_loop = False
                    pending_loop_single_stmt = True

        if next_depth != brace_depth:
            brace_depth = next_depth
            while loop_depths and brace_depth < loop_depths[-1]:
                loop_depths.pop()
            while debug_depths and brace_depth < debug_depths[-1]:
                debug_depths.pop()
            if signed_idx_vars:
                for vname in [k for k, (d, _) in signed_idx_vars.items() if brace_depth < d]:
                    del signed_idx_vars[vname]
            if cur_func_start_depth >= 0 and brace_depth < cur_func_start_depth:
                cur_func = ""
                cur_func_start_depth = -1
                cur_func_hot = False
                loop_depths.clear()
                debug_depths.clear()
                signed_idx_vars.clear()

    return findings


def iter_repo_source_files(repo_root: Path, dirs: Sequence[str]) -> Iterable[Path]:
    for d in dirs:
        base = repo_root / d
        if not base.exists():
            continue
        if base.is_file():
            if base.suffix.lower() in SOURCE_EXTS:
                yield base
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in SOURCE_EXTS:
                continue
            rel_parts = p.relative_to(repo_root).parts
            if any(part in SKIP_DIR_NAMES for part in rel_parts):
                continue
            yield p


def scan_repo(
    repo_root: Path,
    dirs: Sequence[str] = DEFAULT_SCAN_DIRS,
    enabled_rules: Optional[Set[str]] = None,
    error_rules: Optional[Set[str]] = None,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    en = enabled_rules if enabled_rules is not None else set(ALL_RULES)
    er = error_rules if error_rules is not None else set(DEFAULT_ERROR_RULES)

    paths = list(iter_repo_source_files(repo_root, dirs))
    files_scanned = len(paths)
    findings: List[LintFinding] = []

    def _scan_one(p: Path) -> List[LintFinding]:
        rel = p.relative_to(repo_root).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        return scan_source_text(rel, text, en, er)

    n_workers = min(8, max(1, (os.cpu_count() or 4)))
    if files_scanned >= 16 and n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for res in pool.map(_scan_one, paths):
                if res:
                    findings.extend(res)
    else:
        for p in paths:
            res = _scan_one(p)
            if res:
                findings.extend(res)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n_errors = sum(1 for f in findings if f.severity == "error")
    n_warns = sum(1 for f in findings if f.severity == "warn")
    return {
        "passed": (n_errors == 0),
        "files_scanned": files_scanned,
        "elapsed_ms": round(elapsed_ms, 2),
        "errors": n_errors,
        "warnings": n_warns,
        "findings": [asdict(f) for f in findings],
    }


def run_self_test() -> int:
    passed = 0

    def expect(cond: bool, msg: str) -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"PERF_LINT SELF-TEST FAILED: {msg}")
        passed += 1

    all_set = set(ALL_RULES)

    # 1. hot-getenv: caught in hot function & loop, allowed in cold init or with perf-lint-ok reason
    f_ge_bad = scan_source_text(
        "src/hot.c",
        "void q4_decode_step(int n) {\n"
        "  for (int i = 0; i < n; i++) {\n"
        "    const char *e = getenv(\"FOO\");\n"
        "    (void)e;\n"
        "  }\n"
        "}\n",
        all_set,
        all_set,
    )
    expect(any(f.rule == "hot-getenv" for f in f_ge_bad), f"hot-getenv missed: {f_ge_bad}")

    f_ge_ok_init = scan_source_text(
        "src/init.c",
        "void q4_config_init(void) {\n"
        "  const char *e = getenv(\"FOO\");\n"
        "  (void)e;\n"
        "}\n",
        all_set,
        all_set,
    )
    expect(not f_ge_ok_init, f"cold init getenv falsely flagged: {f_ge_ok_init}")

    f_ge_ok_tag = scan_source_text(
        "src/hot.c",
        "void q4_decode_step(void) {\n"
        "  const char *e = getenv(\"FOO\"); // perf-lint-ok: one-shot diagnostic\n"
        "  (void)e;\n"
        "}\n",
        all_set,
        all_set,
    )
    expect(not f_ge_ok_tag, f"valid perf-lint-ok not honored: {f_ge_ok_tag}")

    f_ge_empty_tag = scan_source_text(
        "src/hot.c",
        "void q4_decode_step(void) {\n"
        "  const char *e = getenv(\"FOO\"); // perf-lint-ok:\n"
        "  (void)e;\n"
        "}\n",
        all_set,
        all_set,
    )
    expect(
        len(f_ge_empty_tag) == 1 and "empty perf-lint-ok" in f_ge_empty_tag[0].message,
        f"empty perf-lint-ok must fail: {f_ge_empty_tag}",
    )

    # 2. hot-alloc-sync
    f_as_bad = scan_source_text(
        "src/moe.c",
        "void q4_moe_forward(int n) {\n"
        "  for (int i = 0; i < n; i++) {\n"
        "    void *p = malloc(4096);\n"
        "    ioctl(fd, DMA_BUF_IOCTL_SYNC, p);\n"
        "  }\n"
        "}\n",
        all_set,
        all_set,
    )
    expect(sum(1 for f in f_as_bad if f.rule == "hot-alloc-sync") == 2, f"hot-alloc-sync missed: {f_as_bad}")

    # 3. silent-fastpath-bypass
    f_sb_bad = scan_source_text(
        "src/dispatch.c",
        "void run_op(int can_hmx) {\n"
        "  if (!can_hmx) {\n"
        "    run_cpu_slow();\n"
        "    return;\n"
        "  }\n"
        "}\n",
        all_set,
        all_set,
    )
    expect(any(f.rule == "silent-fastpath-bypass" for f in f_sb_bad), f"silent-fastpath-bypass missed: {f_sb_bad}")

    f_sb_ok = scan_source_text(
        "src/dispatch.c",
        "void run_op(int can_hmx, q4_perf_state_t *ps) {\n"
        "  if (!can_hmx) {\n"
        "    q4_perf_state_set(ps, Q4_PERF_HMX_MOE, Q4_PERF_OFF_HW_UNSUPPORTED);\n"
        "    run_cpu_slow();\n"
        "    return;\n"
        "  }\n"
        "}\n",
        all_set,
        all_set,
    )
    expect(not f_sb_ok, f"typed q4_perf_state_set branch falsely flagged: {f_sb_ok}")

    # 4. silent-skip-test-loop
    f_ts_bad = scan_source_text(
        "tests/test_shapes.c",
        "void test_all(void) {\n"
        "  for (int i = 0; i < 10; i++) {\n"
        "    if (!shape_supported(i)) continue;\n"
        "    run_case(i);\n"
        "  }\n"
        "}\n",
        all_set,
        all_set,
    )
    expect(any(f.rule == "silent-skip-test-loop" for f in f_ts_bad), f"silent-skip-test-loop missed: {f_ts_bad}")

    # 5. static-mutable-scratch
    f_sm_bad = scan_source_text(
        "src/scratch.c",
        "static float g_scratch_buf[1024];\n"
        "static const uint8_t k_lut[256] = {0};\n",
        all_set,
        all_set,
    )
    expect(
        len(f_sm_bad) == 1 and f_sm_bad[0].rule == "static-mutable-scratch",
        f"static-mutable-scratch wrong: {f_sm_bad}",
    )

    # 6. unguarded-idx-gather
    f_ug_bad = scan_source_text(
        "src/gather.c",
        "void q4_moe_dispatch(const int32_t *ids, float *table, int n) {\n"
        "  for (int i = 0; i < n; i++) {\n"
        "    int32_t expert_id = ids[i];\n"
        "    float x = table[expert_id];\n"
        "    (void)x;\n"
        "  }\n"
        "}\n",
        all_set,
        all_set,
    )
    expect(any(f.rule == "unguarded-idx-gather" for f in f_ug_bad), f"unguarded-idx-gather missed: {f_ug_bad}")

    f_ug_ok = scan_source_text(
        "src/gather.c",
        "void q4_moe_dispatch(const int32_t *ids, float *table, int n) {\n"
        "  for (int i = 0; i < n; i++) {\n"
        "    int32_t expert_id = ids[i];\n"
        "    if (expert_id < 0 || expert_id >= 256) continue;\n"
        "    float x = table[expert_id];\n"
        "    (void)x;\n"
        "  }\n"
        "}\n",
        all_set,
        all_set,
    )
    expect(not f_ug_ok, f"bounded gather index falsely flagged: {f_ug_ok}")

    # 7. layer-include-leak
    f_inc_bad = scan_source_text(
        "dsp/bad_kernel.c",
        "#include <pthread.h>\n"
        "#include \"http_server.h\"\n",
        all_set,
        all_set,
    )
    expect(sum(1 for f in f_inc_bad if f.rule == "layer-include-leak") == 2, f"layer-include-leak missed: {f_inc_bad}")

    f_inc_pub = scan_source_text(
        "include/public_abi.h",
        "#include \"http_server.h\"\n",
        all_set,
        all_set,
    )
    expect(len(f_inc_pub) == 1 and f_inc_pub[0].rule == "layer-include-leak", f"include/ leak missed: {f_inc_pub}")

    # 8. End-to-end directory scan in tempdir
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "src" / "clean.c").write_text(
            "// SPDX-License-Identifier: Apache-2.0\n"
            "static const uint8_t k_tbl[128] = {0};\n"
            "int q4_decode_step(int x) { return x + (int)k_tbl[x & 127]; }\n",
            encoding="utf-8",
            newline="\n",
        )
        rep = scan_repo(root, dirs=("src",))
        expect(rep["passed"] is True and rep["files_scanned"] == 1, f"clean tempdir scan failed: {rep}")

    # 9. Self-hygiene check (LF + SPDX)
    self_raw = Path(__file__).resolve().read_bytes()
    expect(b"\r\n" not in self_raw, "CRLF detected in check_harmony_perf_lint.py")
    expect(b"SPDX-License-Identifier: Apache-2.0" in self_raw[:512], "SPDX missing")

    print(f"CHECK_HARMONY_PERF_LINT SELF-TEST PASS: {passed}/{passed} checks passed.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    repo_default = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Sub-second clean-room static perf-lint CI gate for Harmony Engine.")
    ap.add_argument("--repo-root", default=str(repo_default), help="Repository root directory")
    ap.add_argument("--dirs", nargs="+", default=list(DEFAULT_SCAN_DIRS), help="Subdirectories/files to scan")
    ap.add_argument("--rules", help="Comma-separated rule subset (default: all 7 rules)")
    ap.add_argument("--warn-only", help="Comma-separated rules downgraded to warning unless --strict")
    ap.add_argument("--strict", action="store_true", help="Treat all warnings as hard errors")
    ap.add_argument("--json", dest="json_out", help="Optional path to write JSON report")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    enabled = set(ALL_RULES)
    if args.rules:
        enabled = {r.strip() for r in args.rules.split(",") if r.strip()}
        unknown = enabled - set(ALL_RULES)
        if unknown:
            print(f"[ERROR] Unknown perf-lint rule(s): {sorted(unknown)}", file=sys.stderr)
            return 2

    error_rules = set(enabled)
    if args.warn_only and not args.strict:
        warn_set = {r.strip() for r in args.warn_only.split(",") if r.strip()}
        error_rules -= warn_set

    rep = scan_repo(Path(args.repo_root).resolve(), dirs=args.dirs, enabled_rules=enabled, error_rules=error_rules)
    status = "PASS" if rep["passed"] else "FAIL"
    print(
        f"[{status}] harmony_perf_lint: files={rep['files_scanned']} "
        f"errors={rep['errors']} warnings={rep['warnings']} elapsed={rep['elapsed_ms']:.1f}ms"
    )
    for f in rep["findings"]:
        print(f"  [{f['severity'].upper()}] {f['file']}:{f['line']} ({f['rule']}): {f['message']}")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")

    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
