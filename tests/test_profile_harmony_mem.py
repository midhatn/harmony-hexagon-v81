#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Unit tests for tools/profile_harmony_mem.py (Track 4.2-9D)."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import profile_harmony_mem as pm  # noqa: E402


def _make_mock_adb_output(
    *,
    exit_code: int = 0,
    stdout_body: str = "ok_run",
    stderr_body: str = "",
    vm_hwm_kb: int = 2048000,
    vm_rss_kb: int = 1950000,
    vm_swap_kb: int = 0,
    pre_mem_avail_kb: int = 5200000,
    mid_mem_avail_kb: int = 3100000,
    post_mem_avail_kb: int = 5180000,
    pre_swap_free_kb: int = 2097152,
    post_swap_free_kb: int = 2097152,
    pre_dmabuf_bytes: int = 67108864,
    post_dmabuf_bytes: int = 67108864,
    use_dumpsys_only: bool = False,
    pre_tmp_lines: str = "1024 /data/local/tmp/existing.txt",
    post_tmp_lines: str = "1024 /data/local/tmp/existing.txt",
    io_read_bytes: int = 134217728,
    io_write_bytes: int = 4096,
) -> str:
    pre_dma_sysfs = "" if use_dumpsys_only else f"DMABUF_SYSFS_ENTRY 42 {pre_dmabuf_bytes} qcom,system"
    post_dma_sysfs = "" if use_dumpsys_only else f"DMABUF_SYSFS_ENTRY 42 {post_dmabuf_bytes} qcom,system"
    pre_ds = (
        f"Total RAM: 8,192,000K\nFree RAM: 3,000,000K\n"
        f"DMA-BUF: {pre_dmabuf_bytes // 1024:,}K\n"
        f"ZRAM: 0K physical used for 0K in swap"
    )
    post_ds = (
        f"Total RAM: 8,192,000K\nFree RAM: 3,000,000K\n"
        f"DMA-BUF: {post_dmabuf_bytes // 1024:,}K\n"
        f"ZRAM: 0K physical used for 0K in swap"
    )
    return "\n".join([
        "===Q4MEM_PRE_MEMINFO===",
        "MemTotal:        8192000 kB",
        f"MemAvailable:    {pre_mem_avail_kb} kB",
        "SwapTotal:       2097152 kB",
        f"SwapFree:        {pre_swap_free_kb} kB",
        "===Q4MEM_PRE_DMABUF_SYSFS===",
        pre_dma_sysfs,
        "===Q4MEM_PRE_DUMPSYS===",
        pre_ds,
        "===Q4MEM_PRE_TMP===",
        pre_tmp_lines,
        f"===Q4MEM_META rc={exit_code} t0=1000000000 t1=1850000000===",
        "===Q4MEM_STDOUT_START===",
        stdout_body,
        "===Q4MEM_STDOUT_END===",
        "===Q4MEM_STDERR_START===",
        stderr_body,
        "===Q4MEM_STDERR_END===",
        "===Q4MEM_TICKS_START===",
        "===Q4MEM_TICK 1200===",
        "---MEMINFO---",
        f"MemAvailable:    {mid_mem_avail_kb} kB",
        "---PROC_STATUS 1234---",
        f"VmHWM:\t {vm_hwm_kb} kB",
        f"VmRSS:\t {vm_rss_kb} kB",
        f"VmSwap:\t {vm_swap_kb} kB",
        "RssAnon:\t 1500000 kB",
        "RssFile:\t 450000 kB",
        "Threads:\t 12",
        "---PROC_IO 1234---",
        f"read_bytes: {io_read_bytes}",
        f"write_bytes: {io_write_bytes}",
        "===Q4MEM_ENDTICK===",
        "===Q4MEM_TICKS_END===",
        "===Q4MEM_POST_MEMINFO===",
        "MemTotal:        8192000 kB",
        f"MemAvailable:    {post_mem_avail_kb} kB",
        "SwapTotal:       2097152 kB",
        f"SwapFree:        {post_swap_free_kb} kB",
        "===Q4MEM_POST_DMABUF_SYSFS===",
        post_dma_sysfs,
        "===Q4MEM_POST_DUMPSYS===",
        post_ds,
        "===Q4MEM_POST_TMP===",
        post_tmp_lines,
        "===Q4MEM_DONE===",
    ])


class TestParsers(unittest.TestCase):
    def test_proc_status_and_tree_merge(self) -> None:
        s1 = pm.parse_proc_status(
            "Name:\tq4-npu\nVmSize:\t 4096000 kB\nVmHWM:\t 1024000 kB\n"
            "VmRSS:\t 900000 kB\nRssAnon:\t 700000 kB\nRssFile:\t 200000 kB\n"
            "VmSwap:\t 0 kB\nThreads:\t 8\n"
        )
        s2 = pm.parse_proc_status("VmHWM:\t 102400 kB\nVmRSS:\t 51200 kB\nVmSwap:\t 512 kB\nThreads:\t 2\n")
        self.assertEqual(s1.vm_hwm_kb, 1024000)
        self.assertEqual(s1.vm_rss_kb, 900000)
        self.assertEqual(s1.vm_swap_kb, 0)
        self.assertEqual(s1.threads, 8)
        merged = pm.merge_proc_status_tree([s1, s2])
        self.assertEqual(merged.vm_hwm_kb, 1126400)
        self.assertEqual(merged.vm_rss_kb, 951200)
        self.assertEqual(merged.vm_swap_kb, 512)
        self.assertEqual(merged.threads, 10)

    def test_proc_meminfo_and_io(self) -> None:
        mi = pm.parse_proc_meminfo(
            "MemTotal:        8192000 kB\n"
            "MemFree:         1200000 kB\n"
            "MemAvailable:    4500000 kB\n"
            "SwapTotal:       2097152 kB\n"
            "SwapFree:        2000000 kB\n"
            "Dmabuf:            65536 kB\n"
        )
        self.assertEqual(mi.mem_total_kb, 8192000)
        self.assertEqual(mi.mem_avail_kb, 4500000)
        self.assertEqual(mi.swap_used_kb, 97152)
        self.assertEqual(mi.dmabuf_kb, 65536)

        io = pm.parse_proc_io("rchar: 999\nwchar: 111\nread_bytes: 67108864\nwrite_bytes: 8192\n")
        self.assertEqual(io.read_bytes, 67108864)
        self.assertEqual(io.write_bytes, 8192)

    def test_dmabuf_buffers_sysfs_and_table_and_dumpsys_fallback(self) -> None:
        # Format 1: sysfs per-inode collector lines
        snap1 = pm.parse_dmabuf_buffers(
            "DMABUF_SYSFS_ENTRY 1001 16777216 qcom,system\n"
            "DMABUF_SYSFS_ENTRY 1002 33554432 qcom,system\n"
        )
        self.assertTrue(snap1.observable)
        self.assertEqual(snap1.buffer_count, 2)
        self.assertEqual(snap1.total_bytes, 50331648)
        self.assertEqual(snap1.by_exporter["qcom,system"], 50331648)

        # Format 2: classic kernel debugfs table
        table = (
            "Dma-buf Objects:\n"
            "size    flags   mode    count   exp_name        ino     name\n"
            "00004096 00000002 00080007 00000002 qcom,system 00012345 fastrpc_a\n"
            "01048576 00000002 00080007 00000001 qcom,system 00012346 fastrpc_b\n"
            "Total 2 objects, 1052672 bytes\n"
        )
        snap2 = pm.parse_dmabuf_buffers(table)
        self.assertTrue(snap2.observable)
        self.assertEqual(snap2.buffer_count, 2)
        self.assertEqual(snap2.total_bytes, 1052672)

        # Format 3: empty sysfs dir vs SELinux unreadable sysfs dir (#3292 P0)
        snap_empty = pm.parse_dmabuf_buffers("DMABUF_SYSFS_EMPTY\n")
        self.assertTrue(snap_empty.observable)
        self.assertEqual(snap_empty.total_bytes, 0)

        snap_unreadable = pm.parse_dmabuf_buffers("DMABUF_SYSFS_UNREADABLE\n")
        self.assertFalse(snap_unreadable.observable)
        self.assertEqual(snap_unreadable.source, "unavailable")

        # Unreadable sysfs MUST fall through to dumpsys meminfo (plural 'DMA-BUF Heaps:', ignoring 'Heaps pool:')
        ds_android16 = (
            "Total RAM: 15,600,000K (status normal)\n"
            "  DMA-BUF: 966,388K (295,832K mapped + 670,556K unmapped)\n"
            "  DMA-BUF Heaps: 966,388K\n"
            "  DMA-BUF Heaps pool: 12,345K\n"
            "  ZRAM: 6,063,796K physical used for 18,000,000K in swap\n"
        )
        snap_fb1 = pm.dmabuf_from_sources(sysfs_text="DMABUF_SYSFS_UNREADABLE\n", dumpsys_text=ds_android16)
        self.assertTrue(snap_fb1.observable)
        self.assertEqual(snap_fb1.source, "dumpsys_meminfo_dmabuf")
        self.assertEqual(snap_fb1.total_bytes, 966388 * 1024)

        ds_heaps_only = "  DMA-BUF Heaps: 524,288K\n  DMA-BUF Heaps pool: 4,096K\n"
        snap_fb2 = pm.dmabuf_from_sources(sysfs_text="DMABUF_SYSFS_UNREADABLE\n", dumpsys_text=ds_heaps_only)
        self.assertTrue(snap_fb2.observable)
        self.assertEqual(snap_fb2.source, "dumpsys_meminfo_dmabuf_heap")
        self.assertEqual(snap_fb2.total_bytes, 524288 * 1024)

        # Format 4: dumpsys meminfo fallback (comma-separated K values)
        ds_txt = (
            "Total RAM: 16,384,000K (status normal)\n"
            " Free RAM:  9,200,000K\n"
            " Used RAM:  6,100,000K\n"
            " Lost RAM:  1,084,000K\n"
            "   DMA-BUF Heap: 262,144K\n"
            "   ZRAM: 0K physical used for 0K in swap\n"
        )
        snap_ds = pm.dmabuf_from_sources(sysfs_text="", dumpsys_text=ds_txt)
        self.assertTrue(snap_ds.observable)
        self.assertEqual(snap_ds.source, "dumpsys_meminfo_dmabuf_heap")
        self.assertEqual(snap_ds.total_bytes, 262144 * 1024)

        # Format 5: per-PID dumpsys meminfo PSS/RSS/SwapPSS
        pid_ds = "TOTAL PSS:   123,456            TOTAL RSS:   234,567      TOTAL SWAP PSS:      512\n"
        parsed_pid = pm.parse_dumpsys_meminfo(pid_ds)
        self.assertEqual(parsed_pid.total_pss_kb, 123456)
        self.assertEqual(parsed_pid.total_rss_kb, 234567)
        self.assertEqual(parsed_pid.total_swap_pss_kb, 512)

    def test_tmp_inventory_diff_catches_leak_despite_unrelated_delete(self) -> None:
        pre = pm.parse_tmp_inventory(
            "8192 /data/local/tmp/unrelated_old.log\n"
            "1024 /data/local/tmp/session.log\n"
            "9999 /data/local/tmp/_q4mem_internal.tel\n"
        )
        self.assertNotIn("/data/local/tmp/_q4mem_internal.tel", pre)
        post = pm.parse_tmp_inventory(
            "2048 /data/local/tmp/session.log\n"
            "4096 /data/local/tmp/leaked.q4ks\n"
        )
        diff = pm.compute_tmp_diff(pre, post)
        self.assertEqual(diff.added_files, {"/data/local/tmp/leaked.q4ks": 4096})
        self.assertEqual(diff.grown_files, {"/data/local/tmp/session.log": 1024})
        self.assertEqual(diff.leak_bytes, 5120)
        self.assertEqual(diff.reclaimed_bytes, 8192)

    def test_oom_detection(self) -> None:
        ok, reasons = pm.detect_oom(0, "ok", "")
        self.assertFalse(ok)
        self.assertEqual(reasons, [])

        oom1, r1 = pm.detect_oom(137, "", "")
        self.assertTrue(oom1)
        self.assertTrue(any("137" in r for r in r1))

        oom2, r2 = pm.detect_oom(1, "", "q4-img: Q4_IMG_ERR_OOM rpcmem_alloc failed")
        self.assertTrue(oom2)
        self.assertIn("marker=q4_err_oom", r2)
        self.assertIn("marker=rpcmem_oom", r2)


class TestPolicyAndScorecard(unittest.TestCase):
    def _clean_iter(self, idx: int, *, hwm: float = 2200.0, dmabuf_pre: float = 64.0, dmabuf_post: float = 64.0) -> pm.IterationResult:
        return pm.IterationResult(
            iteration=idx,
            exit_code=0,
            wall_ms=1200.0,
            peak_vm_hwm_mb=hwm,
            peak_vm_rss_mb=hwm - 100.0,
            peak_vm_swap_mb=0.0,
            pre_mem_avail_mb=5000.0,
            min_mem_avail_mb=2800.0,
            post_mem_avail_mb=4995.0,
            system_swap_delta_mb=0.0,
            pre_dmabuf_mb=dmabuf_pre,
            post_dmabuf_mb=dmabuf_post,
            dmabuf_leak_mb=round(dmabuf_post - dmabuf_pre, 4),
            dmabuf_source="sysfs_dmabuf_buffers",
            dmabuf_observable=True,
            tmp_leak_bytes=0,
            io_read_mb=128.0,
        )

    def test_five_pillar_8gb_and_12gb_caps(self) -> None:
        pol_8 = pm.PolicyThresholds(repeat=2, ram_profile="8gb")
        pol_12 = pm.PolicyThresholds(repeat=2, ram_profile="12gb")

        modalities = [
            ("llm", "qwen4_35b", 4100.0),
            ("image", "flux2_klein_4b", 2300.0),
            ("voice", "cohere_st3", 1200.0),
            ("ocr", "nuqta_08b", 1150.0),
            ("av_video", "q4_av_2spk", 620.0),
        ]
        reports = []
        for mod, lbl, hwm in modalities:
            spec = pm.WorkloadSpec(label=lbl, modality=mod, cmd=f"{lbl} --run")
            reports.append(pm.evaluate_workload(spec, [self._clean_iter(1, hwm=hwm), self._clean_iter(2, hwm=hwm)], pol_8))

        sc = pm.build_scorecard(reports, pol_8, {"mode": "adb", "device_model": "Test8GB"})
        self.assertTrue(sc["passed"])
        self.assertEqual(sc["summary"]["workloads_passed"], 5)
        self.assertEqual(sc["summary"]["max_dmabuf_leak_mb"], 0.0)
        self.assertEqual(sc["summary"]["max_peak_vm_swap_mb"], 0.0)
        self.assertEqual(sc["summary"]["max_tmp_leak_bytes"], 0)

        # 5200 MiB LLM fails 8 GB hard cap (4500 MiB) but passes 12 GB hard cap (7680 MiB)
        llm_spec = pm.WorkloadSpec(label="llm_heavy", modality="llm", cmd="q4-npu")
        heavy_iters = [self._clean_iter(1, hwm=5200.0), self._clean_iter(2, hwm=5200.0)]
        self.assertFalse(pm.evaluate_workload(llm_spec, heavy_iters, pol_8).passed)
        self.assertTrue(pm.evaluate_workload(llm_spec, heavy_iters, pol_12).passed)

    def test_all_violation_gates_fail_closed(self) -> None:
        pol = pm.PolicyThresholds(
            repeat=2,
            forbid_nonzero=True,
            forbid_oom=True,
            max_swap_mb=0.0,
            max_dmabuf_leak_mb=0.0,
            max_tmp_leak_bytes=0,
            ram_profile="8gb",
        )
        spec = pm.WorkloadSpec(label="voice_test", modality="voice", cmd="q4-audio")

        # Nonzero exit
        it_nz = dataclasses.replace(self._clean_iter(1, hwm=900.0), exit_code=2)
        self.assertFalse(pm.evaluate_workload(spec, [it_nz], pol).passed)
        pol_allow_nz = dataclasses.replace(pol, forbid_nonzero=False)
        self.assertTrue(pm.evaluate_workload(spec, [it_nz], pol_allow_nz).passed)

        # OOM
        it_oom = dataclasses.replace(self._clean_iter(1, hwm=900.0), oom_detected=True, oom_reasons=["exit_code=137"])
        self.assertFalse(pm.evaluate_workload(spec, [it_oom], pol).passed)

        # VmSwap > 0
        it_swap = dataclasses.replace(self._clean_iter(1, hwm=900.0), peak_vm_swap_mb=4.0)
        self.assertFalse(pm.evaluate_workload(spec, [it_swap], pol).passed)

        # System swap delta alone (e.g., unrelated Android background zram) is
        # informational by default when process VmSwap == 0, and fails ONLY when
        # --max-system-swap-mb / --forbid-system-swap is opted in (#3289).
        it_sysswap = dataclasses.replace(self._clean_iter(1, hwm=900.0), system_swap_delta_mb=18.75)
        self.assertTrue(pm.evaluate_workload(spec, [it_sysswap], pol).passed)
        pol_sys_swap = dataclasses.replace(pol, max_system_swap_mb=0.0)
        wr_sys = pm.evaluate_workload(spec, [it_sysswap], pol_sys_swap)
        self.assertFalse(wr_sys.passed)
        self.assertTrue(any("system swap delta 18.75 MiB" in v for v in wr_sys.violations))

        # Cumulative DMA-BUF drift across repeats (even if per-iter threshold were 1.0 MiB)
        pol_1mb = dataclasses.replace(pol, max_dmabuf_leak_mb=1.0)
        it1 = self._clean_iter(1, hwm=900.0, dmabuf_pre=64.0, dmabuf_post=64.8)
        it2 = self._clean_iter(2, hwm=900.0, dmabuf_pre=64.8, dmabuf_post=65.6)
        wr_drift = pm.evaluate_workload(spec, [it1, it2], pol_1mb)
        self.assertFalse(wr_drift.passed)
        self.assertTrue(any("cumulative repeat DMA-BUF drift" in v for v in wr_drift.violations))

        # Residual tmp leak > 0 B
        it_tmp = dataclasses.replace(
            self._clean_iter(1, hwm=900.0),
            tmp_leak_bytes=512,
            tmp_leaked_files={"/data/local/tmp/spill.q4ks": 512},
        )
        wr_tmp = pm.evaluate_workload(spec, [it_tmp], pol)
        self.assertFalse(wr_tmp.passed)
        self.assertTrue(any("residual tmp leak 512 B" in v for v in wr_tmp.violations))

        # Require DMA-BUF source fail-closed
        pol_req = dataclasses.replace(pol, require_dmabuf_source=True)
        it_nodma = dataclasses.replace(self._clean_iter(1, hwm=900.0), dmabuf_observable=False, dmabuf_source="unavailable")
        self.assertFalse(pm.evaluate_workload(spec, [it_nodma], pol_req).passed)


class TestAdbAndLocalEndToEnd(unittest.TestCase):
    def test_adb_mocked_repeat2_pass_and_leak_fail_and_no_serial_in_report(self) -> None:
        fake_serial = "MOCK_ADB_SERIAL_XYZ"
        clean_out = _make_mock_adb_output()
        leaky_out = _make_mock_adb_output(
            post_dmabuf_bytes=67108864 + 8 * 1024 * 1024,
            post_tmp_lines="1024 /data/local/tmp/existing.txt\n4096 /data/local/tmp/orphan.tmp",
            use_dumpsys_only=True,
        )

        called_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            called_cmds.append(list(cmd))
            if "push" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if "getprop ro.product.model" in " ".join(cmd):
                return subprocess.CompletedProcess(
                    cmd, 0, "MODEL=TestPhone\nRELEASE=16\nSOC=SM8850\nABI=arm64-v8a\nMemTotal: 8192000 kB\n", ""
                )
            # First 2 iterations clean, next 2 leaky
            shell_count = sum(1 for c in called_cmds if "shell" in c and "getprop" not in " ".join(c))
            out = clean_out if shell_count <= 2 else leaky_out
            return subprocess.CompletedProcess(cmd, 0, out, "")

        with tempfile.TemporaryDirectory() as td:
            j_pass = Path(td) / "pass.json"
            m_pass = Path(td) / "pass.md"
            j_fail = Path(td) / "fail.json"
            with mock.patch.object(subprocess, "run", side_effect=fake_run):
                rc_pass = pm.main([
                    "--adb-serial", fake_serial,
                    "--cmd", "q4-npu --bench",
                    "--modality", "llm",
                    "--label", "llm_8gb_smoke",
                    "--repeat", "2",
                    "--forbid-nonzero",
                    "--forbid-oom",
                    "--max-swap-mb", "0",
                    "--max-dmabuf-leak-mb", "0",
                    "--max-tmp-leak-bytes", "0",
                    "--ram-profile", "8gb",
                    "--cooldown-sec", "0",
                    "--dmabuf-reclaim-wait-sec", "0",
                    "--json-out", str(j_pass),
                    "--md-out", str(m_pass),
                ])
                rc_fail = pm.main([
                    "--adb-serial", fake_serial,
                    "--cmd", "q4-img --steps 4",
                    "--modality", "image",
                    "--label", "flux2_leaky",
                    "--repeat", "2",
                    "--forbid-nonzero",
                    "--forbid-oom",
                    "--max-swap-mb", "0",
                    "--max-dmabuf-leak-mb", "0",
                    "--max-tmp-leak-bytes", "0",
                    "--ram-profile", "8gb",
                    "--cooldown-sec", "0",
                    "--dmabuf-reclaim-wait-sec", "0",
                    "--json-out", str(j_fail),
                ])

            self.assertEqual(rc_pass, 0)
            self.assertEqual(rc_fail, 1)
            # Verify raw ADB serial is NEVER written into reports and adb kill-server is NEVER called
            pass_txt = j_pass.read_text(encoding="utf-8") + m_pass.read_text(encoding="utf-8")
            self.assertNotIn(fake_serial, pass_txt)
            self.assertFalse(any("kill-server" in " ".join(c) for c in called_cmds))

            fail_data = json.loads(j_fail.read_text(encoding="utf-8"))
            self.assertFalse(fail_data["passed"])
            self.assertEqual(fail_data["summary"]["max_tmp_leak_bytes"], 4096)
            self.assertAlmostEqual(fail_data["summary"]["max_dmabuf_leak_mb"], 8.0, places=2)

            # Re-evaluate offline with relaxed thresholds -> PASS
            rc_reeval = pm.main([
                "--from-json", str(j_fail),
                "--max-dmabuf-leak-mb", "16",
                "--max-tmp-leak-bytes", "8192",
            ])
            self.assertEqual(rc_reeval, 0)

    def test_real_local_execution_tmp_leak_and_clean_pass(self) -> None:
        py_exe = sys.executable
        with tempfile.TemporaryDirectory() as td:
            tmp_watch = Path(td) / "watched_tmp"
            tmp_watch.mkdir()
            json_ok = Path(td) / "local_ok.json"

            # Clean repeat=2 command
            rc_ok = pm.main([
                "--target", "local",
                "--cmd", f'"{py_exe}" -c "print(123)"',
                "--modality", "ocr",
                "--label", "local_clean",
                "--repeat", "2",
                "--tmp-dir", str(tmp_watch),
                "--forbid-nonzero",
                "--forbid-oom",
                "--max-swap-mb", "0",
                "--max-dmabuf-leak-mb", "0",
                "--max-tmp-leak-bytes", "0",
                "--cooldown-sec", "0",
                "--dmabuf-reclaim-wait-sec", "0",
                "--json-out", str(json_ok),
            ])
            self.assertEqual(rc_ok, 0)
            data_ok = json.loads(json_ok.read_text(encoding="utf-8"))
            self.assertTrue(data_ok["passed"])
            self.assertEqual(data_ok["summary"]["max_tmp_leak_bytes"], 0)

            # Command that leaks a 256-byte file into watched_tmp -> must FAIL
            leak_file = (tmp_watch / "leaked_spill.q4ks").as_posix()
            rc_leak = pm.main([
                "--target", "local",
                "--cmd", f'"{py_exe}" -c "open(\'{leak_file}\', \'wb\').write(b\'x\'*256)"',
                "--modality", "ocr",
                "--label", "local_leaky",
                "--repeat", "1",
                "--tmp-dir", str(tmp_watch),
                "--max-tmp-leak-bytes", "0",
                "--dmabuf-reclaim-wait-sec", "0",
            ])
            self.assertEqual(rc_leak, 1)

    def test_emit_preset_json_and_selftest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            preset_p = Path(td) / "presets.json"
            rc = pm.main(["--emit-preset-json", str(preset_p), "--ram-profile", "8gb"])
            self.assertEqual(rc, 0)
            specs = pm.load_suite_json(preset_p)
            mods = {s.modality for s in specs}
            self.assertEqual(mods, {"llm", "image", "voice", "ocr", "av_video"})

        # Verify ADB presets export CDSP_LIBRARY_PATH alongside ADSP_LIBRARY_PATH (#3292 P2)
        presets_adb = pm.build_modality_presets(
            bin_dir="/data/local/tmp/q4",
            model_dir="/data/local/tmp/q4/models",
            assets_dir="/data/local/tmp/q4/assets",
            out_dir="/data/local/tmp/q4/out",
            ram_profile="16gb",
            adb_target=True,
        )
        llm_env = presets_adb["llm"][0].env
        self.assertIn("CDSP_LIBRARY_PATH", llm_env)
        self.assertIn("ADSP_LIBRARY_PATH", llm_env)

    def test_adb_timeout_cleans_up_remote_scratch_files(self) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            calls.append(list(cmd))
            if "push" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if cmd[-1].startswith("rm -f "):
                return subprocess.CompletedProcess(cmd, 0, "", "")
            raise subprocess.TimeoutExpired(cmd, 1.0)

        spec = pm.WorkloadSpec(label="hang", modality="llm", cmd="sleep 999", timeout_sec=1.0)
        with mock.patch.object(subprocess, "run", side_effect=fake_run):
            it = pm.run_adb_iteration("adb", "MOCK_SER", spec, 1, dmabuf_reclaim_wait_sec=0.0)
        self.assertTrue(it.timed_out)
        self.assertEqual(it.exit_code, 124)
        cleanup_calls = [c for c in calls if "shell" in c and c[-1].startswith("rm -f ")]
        self.assertTrue(cleanup_calls, f"Expected remote scratch cleanup on TimeoutExpired; calls={calls}")
        self.assertIn("_q4mem_", cleanup_calls[0][-1])

    def test_adb_unreadable_sysfs_catches_real_dmabuf_leak_via_dumpsys(self) -> None:
        raw = _make_mock_adb_output(
            pre_dmabuf_bytes=966388 * 1024,
            post_dmabuf_bytes=(966388 + 16384) * 1024,
            use_dumpsys_only=False,
        )
        # Simulate unrooted Android 16 SELinux denying /sys/kernel/dmabuf/buffers listing
        raw = raw.replace(
            f"DMABUF_SYSFS_ENTRY 42 {966388 * 1024} qcom,system",
            "DMABUF_SYSFS_UNREADABLE",
        ).replace(
            f"DMABUF_SYSFS_ENTRY 42 {(966388 + 16384) * 1024} qcom,system",
            "DMABUF_SYSFS_UNREADABLE",
        )
        it = pm.parse_adb_iteration_output(raw, 1)
        self.assertTrue(it.dmabuf_observable)
        self.assertEqual(it.dmabuf_source, "dumpsys_meminfo_dmabuf")
        self.assertAlmostEqual(it.dmabuf_leak_mb, 16.0, places=2)
        pol = pm.PolicyThresholds(max_dmabuf_leak_mb=0.0, ram_profile="16gb")
        wr = pm.evaluate_workload(pm.WorkloadSpec("llm_leak", "llm", "q4-npu"), [it], pol)
        self.assertFalse(wr.passed)
        self.assertTrue(any("DMA-BUF leak 16.000 MiB" in v for v in wr.violations))

        self.assertEqual(pm.main(["--selftest"]), 0)

    def test_adb_parser_handles_non_numeric_nanosecond_timestamps(self) -> None:
        raw = _make_mock_adb_output(exit_code=0).replace(
            "t0=1000000000 t1=1850000000", "t0=1700000000N t1=1700000001N"
        )
        it = pm.parse_adb_iteration_output(raw, 1, fallback_wall_ms=432.5)
        self.assertEqual(it.exit_code, 0)
        self.assertAlmostEqual(it.wall_ms, 432.5, places=1)

    def test_adb_script_uses_single_ps_subtree_and_child_wall_ms(self) -> None:
        # Regression for #3289 [P1]: single ps+awk full-subtree scan (zero per-/proc/[0-9]* awk loop)
        # and exact CHILD_T0/CHILD_T1 timing inside the child wrapper.
        script = pm.build_adb_iteration_script("sh -c 'sleep 1;'")
        self.assertNotIn("for _p in /proc/[0-9]*", script)
        self.assertIn("ps -A -o pid,ppid", script)
        self.assertIn("while (changed)", script)
        self.assertIn("CHILD_RC=$_R CHILD_T0=$_CT0 CHILD_T1=$_CT1", script)

        # Verify parser prefers CHILD_T0/CHILD_T1 over inflated outer loop t0/t1
        raw = _make_mock_adb_output(exit_code=0).replace(
            "===Q4MEM_META rc=0 t0=1000000000 t1=1850000000===",
            "===Q4MEM_META rc=0 t0=1000000000 t1=8500000000===\n"
            "CHILD_RC=0 CHILD_T0=1000000000 CHILD_T1=2005000000",
        )
        it = pm.parse_adb_iteration_output(raw, 1, fallback_wall_ms=9999.0)
        self.assertEqual(it.exit_code, 0)
        self.assertAlmostEqual(it.wall_ms, 1005.0, places=1)

    def test_adb_multi_pid_grandchild_tick_aggregation(self) -> None:
        # Verify root + child + grandchild PROC_STATUS blocks in a single tick sum cleanly
        raw = _make_mock_adb_output(vm_hwm_kb=4096, vm_rss_kb=2048).replace(
            "---PROC_IO 1234---",
            "---PROC_STATUS 1235---\nVmHWM:\t 12288 kB\nVmRSS:\t 8192 kB\nVmSwap:\t 0 kB\nThreads:\t 1\n"
            "---PROC_STATUS 1236---\nVmHWM:\t 20480 kB\nVmRSS:\t 16384 kB\nVmSwap:\t 0 kB\nThreads:\t 4\n"
            "---PROC_IO 1234---",
        )
        it = pm.parse_adb_iteration_output(raw, 1)
        self.assertAlmostEqual(it.peak_vm_hwm_mb, (4096 + 12288 + 20480) / 1024.0, places=2)
        self.assertAlmostEqual(it.peak_vm_rss_mb, (2048 + 8192 + 16384) / 1024.0, places=2)
        self.assertEqual(it.peak_threads, 17)

    def test_remainder_argv_command(self) -> None:
        py_exe = sys.executable
        rc = pm.main([
            "--target", "local",
            "--modality", "av_video",
            "--repeat", "2",
            "--forbid-nonzero",
            "--forbid-oom",
            "--max-swap-mb", "0",
            "--max-dmabuf-leak-mb", "0",
            "--max-tmp-leak-bytes", "0",
            "--cooldown-sec", "0",
            "--dmabuf-reclaim-wait-sec", "0",
            "--", py_exe, "-c", "print('ok')",
        ])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
