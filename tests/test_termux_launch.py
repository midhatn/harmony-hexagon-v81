#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Regression unit tests for scripts/termux_launch.sh (Issue #304)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "termux_launch.sh"


def _find_posix_sh() -> str | None:
    if os.name != "nt":
        return shutil.which("sh") or "/bin/sh"
    for cand in ("sh", "bash"):
        found = shutil.which(cand)
        if found and "System32" not in found:
            return found
    return None


def _run_posix_script(sh_exe: str, script_body: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sh_exe, "-c", script_body],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


class TestTermuxLaunch304(unittest.TestCase):
    def test_script_hygiene_and_static_invariants(self) -> None:
        raw = SCRIPT_PATH.read_bytes()
        self.assertNotIn(b"\r\n", raw, "termux_launch.sh must use LF line endings")
        self.assertIn(b"SPDX-License-Identifier: Apache-2.0", raw[:512])
        text = raw.decode("utf-8")

        # 1. V41 trunk priority ahead of V8/V7/V6B/V5A/V4
        idx_v41 = text.index("Qwen4-35B-A3B-Harmony-V41*.q4rm")
        idx_v8 = text.index("Qwen4-35B-A3B-Harmony-V8*.q4rm")
        idx_v7 = text.index("Qwen4-35B-A3B-Harmony-V7*.q4rm")
        idx_v6b = text.index("Qwen4-35B-A3B-Harmony-V6B*.q4rm")
        idx_v5a = text.index("Qwen4-35B-A3B-Harmony-V5A*.q4rm")
        self.assertLess(idx_v41, idx_v8)
        self.assertLess(idx_v8, idx_v7)
        self.assertLess(idx_v7, idx_v6b)
        self.assertLess(idx_v6b, idx_v5a)

        # 2. v4.1 DFlash2 prioritized ahead of legacy v6b drafter
        self.assertLess(
            text.index("dflash2_v41_oceanz_gu64*.q4d"),
            text.index("dflash2_harmony_v6b_ac_swift_w4q8.q4d"),
        )

        # 3. v4.1 core sidecars auto-detected & wired
        for token in (".q4ep", "q4ac_*.bin", "*.q4vp", "*.q4ws", "*.q4qr", "Q4_EXPERT_PERM", "Q4_ACE_GSP_PATH", "HARMONY_QURAN_DB", "--frspec-vocab", "--engram-warmseed"):
            self.assertIn(token, text, f"missing v4.1 sidecar support: {token}")

        # 4. /dev/fastrpc-cdsp-secure included in DEV_NODE resolution loop
        self.assertIn('for _dev in "/dev/adsprpc-smd" "/dev/fastrpc-cdsp" "/dev/fastrpc-cdsp-secure"', text)

        # 5. IPv6 URL host bracket-wrapping helper used in serve & status
        self.assertIn("format_url_host()", text)
        self.assertIn('URL="http://${URL_HOST}:${PORT}/api/stats"', text)
        self.assertIn('HURL="http://${URL_HOST}:${PORT}/v1/health"', text)

        # 6. Bearer API key never exposed in q4-npu / curl / python3 argv
        self.assertNotIn('--api-key "${API_KEY}"', text)
        self.assertNotIn('-H "Authorization: Bearer ${HARMONY_API_KEY}"', text)
        self.assertNotIn('"${HARMONY_API_KEY:-}" <<\'PYEOF\'', text)
        self.assertIn('export HARMONY_API_KEY="${API_KEY}"', text)
        self.assertIn("curl -fsS --max-time 3 -K -", text)
        self.assertIn('os.environ.get("HARMONY_API_KEY", "")', text)

    def test_live_posix_execution_asset_priority_ipv6_and_secret_redaction(self) -> None:
        sh_exe = _find_posix_sh()
        if not sh_exe:
            self.skipTest("No POSIX sh available in this Windows PATH")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models = root / "models"
            bin_dir = root / "bin"
            models.mkdir()
            bin_dir.mkdir()

            # Create BOTH legacy v3.0 (V6B/V5A) and v4.1 (V41) files + all 5 v4.1 sidecars
            for fname in (
                "Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm",
                "Qwen4-35B-A3B-Harmony-V5A_fitq_10g_ac.q4rm",
                "Qwen4-35B-A3B-Harmony-V41_202bpw.q4rm",
                "lm_head_2bit_fwht128_v6b.q4sc",
                "lm_head_2bit_fwht128_v6b.q4sc.json",
                "lm_head_2bit_fwht128_v41_canon.q4sc",
                "lm_head_2bit_fwht128_v41_canon.q4sc.json",
                "dflash2_harmony_v6b_ac_swift_w4q8.q4d",
                "dflash2_v41_oceanz_gu64.q4d",
                "expert_perm_v41.q4ep",
                "q4ac_v41_gsp.bin",
                "frspec_64k_v41.q4vp",
                "ple_warmseed_v41.q4ws",
                "quran_hafs_v1.q4qr",
                "tokenizer.q4t",
            ):
                (models / fname).write_text("{\"ok\":true}\n", encoding="utf-8", newline="\n")

            # Fake q4-npu recording argv & env cleanly
            argv_log = root / "argv.log"
            env_log = root / "env.log"
            fake_bin = bin_dir / "q4-npu"
            fake_bin.write_text(
                "#!/usr/bin/env sh\n"
                f'printf "%s\\n" "$@" > "{argv_log.as_posix()}"\n'
                f'printf "HARMONY_API_KEY=%s\\nQ4_EXPERT_PERM=%s\\nQ4_ACE_GSP_PATH=%s\\nHARMONY_QURAN_DB=%s\\n" '
                '"${HARMONY_API_KEY:-}" "${Q4_EXPERT_PERM:-}" "${Q4_ACE_GSP_PATH:-}" "${HARMONY_QURAN_DB:-}" '
                f'> "{env_log.as_posix()}"\n',
                encoding="utf-8",
                newline="\n",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

            env = dict(os.environ)
            env.pop("Q4_EXPERT_PERM", None)
            env.pop("Q4_ACE_GSP_PATH", None)
            env.pop("HARMONY_QURAN_DB", None)
            env.pop("HARMONY_API_KEY", None)
            env["HARMONY_BIN"] = fake_bin.as_posix()
            env["HARMONY_MODEL_DIR"] = models.as_posix()
            env["HARMONY_SKEL_DIR"] = bin_dir.as_posix()

            # Test serve with IPv6 ::1 + --api-key secret (must bracket URL & pass key ONLY via env!)
            proc = _run_posix_script(
                sh_exe,
                f'sh "{SCRIPT_PATH.as_posix()}" serve --host ::1 --port 8089 --api-key "super-secret-token-304"',
                env,
            )
            self.assertEqual(proc.returncode, 0, f"serve failed: {proc.stderr}\n{proc.stdout}")
            self.assertIn("http://[::1]:8089/", proc.stdout)
            self.assertIn("http://[::1]:8089/v1", proc.stdout)

            argv_lines = argv_log.read_text(encoding="utf-8").splitlines()
            argv_joined = "\n".join(argv_lines)
            self.assertIn("Qwen4-35B-A3B-Harmony-V41_202bpw.q4rm", argv_joined)
            self.assertNotIn("V6B", argv_joined)
            self.assertIn("lm_head_2bit_fwht128_v41_canon.q4sc", argv_joined)
            self.assertIn("dflash2_v41_oceanz_gu64.q4d", argv_joined)
            self.assertIn("--frspec-vocab", argv_lines)
            self.assertIn("--engram-warmseed", argv_lines)
            # CRITICAL #304.4: secret MUST NOT appear anywhere in q4-npu argv!
            self.assertNotIn("super-secret-token-304", argv_joined)
            self.assertNotIn("--api-key", argv_lines)

            env_txt = env_log.read_text(encoding="utf-8")
            self.assertIn("HARMONY_API_KEY=super-secret-token-304", env_txt)
            self.assertIn("expert_perm_v41.q4ep", env_txt)
            self.assertIn("q4ac_v41_gsp.bin", env_txt)
            self.assertIn("quran_hafs_v1.q4qr", env_txt)

            # Test cmd_status with fake curl capturing argv + stdin config (IPv6 bracket + -K - secret)
            fake_curl_dir = root / "fakecurl"
            fake_curl_dir.mkdir()
            curl_argv_log = root / "curl_argv.log"
            curl_stdin_log = root / "curl_stdin.log"
            fake_curl = fake_curl_dir / "curl"
            fake_curl.write_text(
                "#!/usr/bin/env sh\n"
                f'printf "%s\\n" "$@" >> "{curl_argv_log.as_posix()}"\n'
                f'printf -- "---\\n" >> "{curl_argv_log.as_posix()}"\n'
                'for _a in "$@"; do\n'
                f'  if [ "$_a" = "-" ]; then cat >> "{curl_stdin_log.as_posix()}"; fi\n'
                "done\n"
                'printf "{}\\n"\n',
                encoding="utf-8",
                newline="\n",
            )
            fake_curl.chmod(fake_curl.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            env_st = dict(env)
            env_st["HARMONY_API_KEY"] = "status-secret-304"
            env_st["PATH"] = f"{fake_curl_dir.as_posix()}{os.pathsep}{env.get('PATH', '')}"
            proc_st = _run_posix_script(
                sh_exe,
                f'sh "{SCRIPT_PATH.as_posix()}" status --host ::1 --port 8089',
                env_st,
            )
            self.assertEqual(proc_st.returncode, 0, f"status failed: {proc_st.stderr}\n{proc_st.stdout}")
            c_argv = curl_argv_log.read_text(encoding="utf-8")
            c_stdin = curl_stdin_log.read_text(encoding="utf-8")
            self.assertIn("http://[::1]:8089/v1/health", c_argv)
            self.assertIn("http://[::1]:8089/api/stats", c_argv)
            self.assertNotIn("status-secret-304", c_argv)
            self.assertIn('header = "Authorization: Bearer status-secret-304"', c_stdin)

    def test_pick_first_glob_version_sort_430(self) -> None:
        """Issue #430: pick_first_glob must pick newest version numerically (10g > 2g, V10 > V9)."""
        sh_exe = _find_posix_sh()
        if not sh_exe:
            self.skipTest("No POSIX sh available in this Windows PATH")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_v4 = root / "models_v4"
            models_v10 = root / "models_v10"
            bin_dir = root / "bin"
            models_v4.mkdir()
            models_v10.mkdir()
            bin_dir.mkdir()

            for fname in (
                "Qwen4-35B-A3B-Harmony-V4_fitq_2g.q4rm",
                "Qwen4-35B-A3B-Harmony-V4_fitq_10g.q4rm",
                "tokenizer.q4t",
            ):
                (models_v4 / fname).write_text("stub\n", encoding="utf-8", newline="\n")

            for fname in (
                "Qwen4-35B-A3B-Harmony-V9_fitq.q4rm",
                "Qwen4-35B-A3B-Harmony-V10_fitq.q4rm",
                "tokenizer.q4t",
            ):
                (models_v10 / fname).write_text("stub\n", encoding="utf-8", newline="\n")

            argv_log = root / "argv.log"
            fake_bin = bin_dir / "q4-npu"
            fake_bin.write_text(
                "#!/usr/bin/env sh\n"
                f'printf "%s\\n" "$@" > "{argv_log.as_posix()}"\n',
                encoding="utf-8",
                newline="\n",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

            for mdir, expected in (
                (models_v4, "Qwen4-35B-A3B-Harmony-V4_fitq_10g.q4rm"),
                (models_v10, "Qwen4-35B-A3B-Harmony-V10_fitq.q4rm"),
            ):
                env = dict(os.environ)
                env["LC_COLLATE"] = "en_US.UTF-8"
                env["HARMONY_BIN"] = fake_bin.as_posix()
                env["HARMONY_MODEL_DIR"] = mdir.as_posix()
                env["HARMONY_SKEL_DIR"] = bin_dir.as_posix()
                proc = _run_posix_script(
                    sh_exe,
                    f'sh "{SCRIPT_PATH.as_posix()}" serve --host 127.0.0.1 --port 8091',
                    env,
                )
                self.assertEqual(proc.returncode, 0, f"serve failed: {proc.stderr}\n{proc.stdout}")
                argv_joined = argv_log.read_text(encoding="utf-8")
                self.assertIn(expected, argv_joined, f"expected {expected} in {argv_joined}")


if __name__ == "__main__":
    unittest.main()
