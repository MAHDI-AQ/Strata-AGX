"""Offline unit tests for tools/agx_wizard.py."""
from __future__ import annotations

import http.server
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
WIZARD_PATH = REPO_ROOT / "tools" / "agx_wizard.py"


def _load_wizard():
    spec = importlib.util.spec_from_file_location("agx_wizard", WIZARD_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _MockVerifyHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._send_json(200, {"data": [{"id": "Qwen4-35B-A3B-IQ3_XXS"}]})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if self.path == "/v1/chat/completions":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Strata-Cache-Status", "MISS")
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": '{"city":"Berlin"}'},
                                    }
                                ],
                            }
                        }
                    ]
                }
            ).encode("utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send_json(404, {"error": "not found"})

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestAgxWizard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.wiz = _load_wizard()
        cls.profiles = cls.wiz.load_profiles()

    def test_parse_all_six_topologies(self) -> None:
        cases = [
            ("0, NVIDIA GeForce RTX 3090, 24576, 8.6, Disabled\n", "1x3090", "sm_86", False),
            ("0, NVIDIA GeForce RTX 3090, 24576, 8.6, Enabled\n1, NVIDIA GeForce RTX 3090, 24576, 8.6, Disabled\n", "2x3090", "sm_86", True),
            ("0, NVIDIA GeForce RTX 4090, 24576, 8.9, Disabled\n", "1x4090", "sm_89", False),
            ("\n".join(f"{i}, NVIDIA GeForce RTX 4090, 24576, 8.9, Disabled" for i in range(2)), "2x4090", "sm_89", False),
            ("\n".join(f"{i}, NVIDIA GeForce RTX 4090, 24576, 8.9, Disabled" for i in range(3)), "3x4090", "sm_89", False),
            ("\n".join(f"{i}, NVIDIA GeForce RTX 4090, 24576, 8.9, Disabled" for i in range(4)), "4x4090", "sm_89", False),
        ]
        for csv_text, exp_topo, exp_arch, exp_disp in cases:
            gpus = self.wiz.parse_nvidia_smi_gpus(csv_text)
            topo_id, matched, _notes = self.wiz.select_topology(gpus, self.profiles)
            self.assertEqual(topo_id, exp_topo)
            self.assertEqual(matched[0].arch, exp_arch)
            self.assertEqual(any(g.display_active for g in matched), exp_disp)

    def test_ram_tiers_and_proc_meminfo_parsing(self) -> None:
        self.assertAlmostEqual(self.wiz.parse_proc_meminfo("MemTotal:       33554432 kB\n"), 32.0)
        self.assertEqual(self.wiz.select_ram_tier(32.0, self.profiles), "low-ram-32g")
        self.assertEqual(self.wiz.select_ram_tier(64.0, self.profiles), "mid-ram-64g")
        self.assertEqual(self.wiz.select_ram_tier(96.0, self.profiles), "full-ram-96g")
        self.assertEqual(self.wiz.select_ram_tier(128.0, self.profiles), "full-ram-96g")

    def test_wsl2_cuda_gcc_and_display_app_detection(self) -> None:
        self.assertTrue(self.wiz.detect_wsl2("Linux version 6.6.0-microsoft-standard-WSL2", {}))
        self.assertTrue(self.wiz.detect_wsl2("Linux generic", {"WSL_DISTRO_NAME": "Ubuntu"}))
        self.assertFalse(self.wiz.detect_wsl2("Linux version 6.8.0-generic", {}))
        self.assertEqual(self.wiz.parse_cuda_version("Cuda compilation tools, release 12.4, V12.4.131"), "12.4")
        self.assertEqual(self.wiz.parse_gcc_version("g++-13 (Ubuntu 13.3.0-6ubuntu2) 13.3.0"), "13.3.0")
        apps = "0, /usr/lib/xorg/Xorg\n1, python3\n"
        self.assertEqual(self.wiz.detect_display_gpu_indices_from_apps(apps), {0})

    def test_heterogeneous_gpu_selection(self) -> None:
        csv_text = (
            "0, NVIDIA GeForce RTX 3090, 24576, 8.6, Enabled\n"
            "1, NVIDIA GeForce RTX 4090, 24576, 8.9, Disabled\n"
            "2, NVIDIA GeForce RTX 4090, 24576, 8.9, Disabled\n"
        )
        gpus = self.wiz.parse_nvidia_smi_gpus(csv_text)
        topo_id, matched, notes = self.wiz.select_topology(gpus, self.profiles)
        self.assertEqual(topo_id, "2x4090")
        self.assertEqual([g.index for g in matched], [1, 2])
        self.assertTrue(any("Heterogeneous" in n for n in notes))

    def test_arch_and_single_gpu_winning_flags(self) -> None:
        cfg_4x, warn_4x, err_4x = self.wiz.compose_config(self.profiles, "4x4090", "full-ram-96g", "iq3_xxs")
        self.assertEqual(err_4x, [])
        self.assertEqual(warn_4x, [])
        args_4x = cfg_4x["args"]
        self.assertEqual(args_4x[args_4x.index("--layer-split") + 1], "9,21,33")
        self.assertEqual(args_4x[args_4x.index("--batch") + 1], "24")
        self.assertEqual(cfg_4x["env"]["STRATA_PLE_POSTOPS_FAST"], "1")
        self.assertEqual(cfg_4x["env"]["STRATA_PF_DM16"], "1")
        self.assertEqual(cfg_4x["env"]["STRATA_PF_W8I8_KGRP"], "2")
        self.assertEqual(cfg_4x["env"]["STRATA_GDN_TC_NP"], "2")
        self.assertEqual(cfg_4x["env"]["STRATA_PF_GDN_BF16OUT"], "1")
        self.assertEqual(cfg_4x["env"]["STRATA_GROUP_DIST_MTP"], "0")
        self.assertNotIn("answer_room_reserve_frac", cfg_4x)

        cfg_2x3090, warn_3090, err_3090 = self.wiz.compose_config(self.profiles, "2x3090", "mid-ram-64g", "iq3_xxs")
        self.assertEqual(err_3090, [])
        self.assertEqual(warn_3090, [])
        self.assertEqual(cfg_2x3090["env"]["STRATA_PLE_POSTOPS_FAST"], "0")
        self.assertEqual(cfg_2x3090["env"]["STRATA_PF_DM16"], "0")
        self.assertEqual(cfg_2x3090["env"]["STRATA_SPLIT_HEAD_BM64_TOPK64"], "1")
        self.assertEqual(cfg_2x3090["env"]["STRATA_DEC_HANDOFF_BF16"], "1")

        for single in ("1x3090", "1x4090"):
            cfg_1x, _w, err_1x = self.wiz.compose_config(self.profiles, single, "low-ram-32g", "iq3_xxs")
            self.assertEqual(err_1x, [])
            self.assertNotIn("--layer-split", cfg_1x["args"])
            self.assertEqual(cfg_1x["args"][cfg_1x["args"].index("--prefill-pipe") + 1], "0")
            self.assertEqual(cfg_1x["args"][cfg_1x["args"].index("--ple-io") + 1], "direct")
            self.assertEqual(cfg_1x["env"]["STRATA_DEC_HANDOFF_BF16"], "0")
            self.assertEqual(cfg_1x["env"]["STRATA_SPLIT_HEAD_BM64_TOPK64"], "0")
            self.assertEqual(cfg_1x["env"]["STRATA_PIPED_MTP"], "0")
            self.assertEqual(cfg_1x["env"]["STRATA_PIPED_CONCURRENT"], "0")
            self.assertEqual(cfg_1x["env"]["STRATA_PIPED_LOOKUP"], "0")
            self.assertEqual(cfg_1x["env"]["STRATA_PIPED_SUFFIX"], "0")
            self.assertEqual(cfg_1x["env"]["STRATA_PLE_HUGEPAGE_RAM"], "0")

        # Low-RAM 4x4090 must clamp batch, context, and segpool cleanly.
        cfg_4x_32g, _w, err_4x_32g = self.wiz.compose_config(self.profiles, "4x4090", "low-ram-32g", "iq3_xxs")
        self.assertEqual(err_4x_32g, [])
        self.assertLessEqual(int(cfg_4x_32g["args"][cfg_4x_32g["args"].index("--batch") + 1]), 4)
        self.assertLessEqual(int(cfg_4x_32g["env"]["STRATA_PARK_SEGPOOL_MIB"]), 1024)
        self.assertNotIn("$schema", cfg_4x_32g)

        # Heterogeneous GPU indices must match cfg["gpu"] and CUDA_VISIBLE_DEVICES.
        cfg_h, _w, err_h = self.wiz.compose_config(
            self.profiles, "2x4090", "mid-ram-64g", "iq3_xxs", visible_gpu_indices=[1, 2]
        )
        self.assertEqual(err_h, [])
        self.assertEqual(cfg_h["gpu"], [1, 2])
        self.assertEqual(cfg_h["env"]["CUDA_VISIBLE_DEVICES"], "1,2")

    def test_unsafe_guards_reject_coerce_and_warn(self) -> None:
        guards = self.profiles["unsafe_guards"]
        # Reject: SPLIT_MTP_BATCH with --layer-split
        _env, _w, errs = self.wiz.validate_unsafe_guards(
            {"STRATA_SPLIT_MTP_BATCH": "1"}, ["--layer-split", "9,21,33"], "sm_89", guards
        )
        self.assertTrue(any("split-mtp-batch-with-layer-split" in e for e in errs))
        # Coerce: FP8 indexer supersedes FP16 indexer
        out, warns, errs = self.wiz.validate_unsafe_guards(
            {"STRATA_QSA_IDX_FP8": "1", "STRATA_QSA_IDX_FP16": "1"}, [], "sm_89", guards
        )
        self.assertEqual(errs, [])
        self.assertEqual(out["STRATA_QSA_IDX_FP16"], "0")
        self.assertTrue(any("qsa-idx-fp8-supersedes-fp16" in w for w in warns))
        # Reject: Ampere DM16 / PLE_POSTOPS_FAST warnings
        _out, warns, errs = self.wiz.validate_unsafe_guards(
            {"STRATA_PF_DM16": "1", "STRATA_QWEN4_PLE_POSTOPS_FAST": "1"}, [], "sm_86", guards
        )
        self.assertEqual(errs, [])
        self.assertTrue(any("pf-dm16-sm86" in w for w in warns))
        self.assertTrue(any("ple-postops-fast-sm86" in w for w in warns))
        # Reject: low-RAM OOM guards
        _out, _w, errs = self.wiz.validate_unsafe_guards(
            {"STRATA_PARK_SEGPOOL_MIB": "4608"}, ["--batch", "24"], "sm_89", guards,
            ram_tier="low-ram-32g", gpu_count=4, batch=24,
        )
        self.assertTrue(any("high-batch-on-low-ram" in e for e in errs))
        self.assertTrue(any("large-park-segpool-on-low-ram" in e for e in errs))
        # Reject: single-GPU piped concurrent
        _out, _w, errs = self.wiz.validate_unsafe_guards(
            {"STRATA_PIPED_CONCURRENT": "1"}, [], "sm_86", guards, gpu_count=1
        )
        self.assertTrue(any("single-gpu-piped-flags" in e for e in errs))
        # env_gt guards catch values > 1 (e.g. =2, =3) as well as =1
        _out, warns, errs = self.wiz.validate_unsafe_guards(
            {"STRATA_BATCH_SELF_COMMIT": "1", "STRATA_PIPED_MTP": "2", "STRATA_GROUP_DIST_MTP": "3"},
            [], "sm_89", guards, gpu_count=4,
        )
        self.assertTrue(any("batch-self-commit-with-piped-mtp" in e for e in errs))
        self.assertTrue(any("group-distributed-mtp-off" in w for w in warns))
        # vhead-bitplane-sm86 scoped to single/tight-VRAM 1x3090 (not 2x3090)
        _out, w1, _e1 = self.wiz.validate_unsafe_guards(
            {"STRATA_VHEAD_BITPLANE": "1"}, [], "sm_86", guards, gpu_count=1
        )
        _out, w2, _e2 = self.wiz.validate_unsafe_guards(
            {"STRATA_VHEAD_BITPLANE": "1"}, [], "sm_86", guards, gpu_count=2
        )
        self.assertTrue(any("vhead-bitplane-sm86" in w for w in w1))
        self.assertFalse(any("vhead-bitplane-sm86" in w for w in w2))

    def test_cli_json_and_write_config_and_mock_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_cfg = Path(tmp) / "strata-local.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(WIZARD_PATH),
                    "--topology", "2x3090",
                    "--ram-gb", "64",
                    "--display",
                    "--non-interactive",
                    "--write-config", str(out_cfg),
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["topology"], "2x3090")
            self.assertEqual(payload["ram_tier"], "mid-ram-64g")
            self.assertEqual(payload["display_mode"], "display")
            self.assertIn("cmake --build build-q4lite-sm86", payload["cmake_command"])
            self.assertIn("docker compose", payload["docker_command"])
            self.assertIn("--engine strata --port 8080", payload["serve_command"])
            self.assertTrue(out_cfg.is_file())
            disk = json.loads(out_cfg.read_text(encoding="utf-8"))
            self.assertEqual(disk["meta"]["topology"], "2x3090")
            self.assertEqual(disk["args"][disk["args"].index("--vram-reserve-mib") + 1], "2500")

        # --topology 2x3090 without --display/--headless must respect default_display=True
        proc_def = subprocess.run(
            [sys.executable, str(WIZARD_PATH), "--topology", "2x3090", "--ram-gb", "64", "--json"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(proc_def.returncode, 0, proc_def.stderr)
        pdef = json.loads(proc_def.stdout)
        self.assertEqual(pdef["display_mode"], "display")
        self.assertEqual(pdef["config"]["args"][pdef["config"]["args"].index("--layer-split") + 1], "14")
        self.assertIn("--engine strata --port 8080", pdef["serve_command"])

        # A/B verifier vanilla arm must use safe-minimal with zero leaked AGX flags
        ab_spec = importlib.util.spec_from_file_location("agx_ab_verify", REPO_ROOT / "tools" / "agx_ab_verify.py")
        ab_mod = importlib.util.module_from_spec(ab_spec)
        assert ab_spec.loader is not None
        ab_spec.loader.exec_module(ab_mod)
        venv = ab_mod.build_vanilla_env()
        self.assertEqual(venv["STRATA_Q4_OPT"], "0")
        self.assertEqual(venv["STRATA_RTX30_Q4"], "0")
        self.assertEqual(venv["STRATA_DEFAULTS"], "026")
        for leaked in ("STRATA_PF_DM16", "STRATA_QWEN4_DEC_HANDOFF_BF16", "STRATA_PIPED_MTP", "STRATA_PIPED_CONCURRENT", "STRATA_BATCH_ADMIT"):
            self.assertNotIn(leaked, venv)
        ab_dry = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "agx_ab_verify.py"), "--config", str(REPO_ROOT / "recipes" / "community" / "2x3090" / "config-64g.json"), "--dry-run", "--json"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(ab_dry.returncode, 0, ab_dry.stderr)
        ab_plan = json.loads(ab_dry.stdout)
        self.assertTrue(ab_plan["arms"][0]["replace_env"])
        self.assertNotIn("STRATA_PF_DM16", ab_plan["arms"][0]["env"])

        # Mock full auto-probe
        mock_gpus = [self.wiz.GpuInfo(0, "NVIDIA GeForce RTX 4090", "sm_89", 24576, "8.9", False)]
        with (
            mock.patch.object(self.wiz, "detect_gpus", return_value=mock_gpus),
            mock.patch.object(self.wiz, "detect_ram_gib", return_value=32.0),
            mock.patch.object(self.wiz, "detect_wsl2", return_value=True),
            mock.patch.object(self.wiz, "detect_cuda", return_value="12.4"),
            mock.patch.object(self.wiz, "detect_gcc", return_value=("13.3.0", "g++-13")),
        ):
            probe = self.wiz.probe_host()
            self.assertTrue(probe.is_wsl2)
            self.assertEqual(probe.cuda_version, "12.4")
            self.assertEqual(probe.ram_gib, 32.0)

    def test_render_community_recipes_into_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.wiz.render_community_recipes(self.profiles, Path(tmp))
            self.assertEqual(len(paths), 6 * 5)  # 3 configs + compose + README per topology

    def test_verify_server_against_mock_http(self) -> None:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockVerifyHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            res = self.wiz.verify_server(f"http://127.0.0.1:{port}", timeout_s=5.0)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["health"])
            self.assertTrue(res["tool_calling"])
            self.assertEqual(res["cache_header"], "MISS")
        finally:
            server.shutdown()
            server.server_close()

    def test_list_probe_blackwell_and_oom_guard(self) -> None:
        # --list and --list --json
        proc_list = subprocess.run(
            [sys.executable, str(WIZARD_PATH), "--list"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(proc_list.returncode, 0, proc_list.stderr)
        self.assertIn("4x4090", proc_list.stdout)
        self.assertIn("qwen4-35b-a3b-q4ks-4x4090.json", proc_list.stdout)

        proc_list_json = subprocess.run(
            [sys.executable, str(WIZARD_PATH), "--list", "--json"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(proc_list_json.returncode, 0, proc_list_json.stderr)
        listing = json.loads(proc_list_json.stdout)
        self.assertEqual(len(listing["topologies"]), 6)
        self.assertEqual(len(listing["q4ks_reference_configs"]), 2)

        # --probe --topology 2x3090 --ram-gb 64 --json (deterministic, rc=0)
        proc_probe = subprocess.run(
            [sys.executable, str(WIZARD_PATH), "--probe", "--topology", "2x3090", "--ram-gb", "64", "--json"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(proc_probe.returncode, 0, proc_probe.stderr)
        probe_out = json.loads(proc_probe.stdout)
        self.assertTrue(probe_out["supported_curated"])
        self.assertEqual(probe_out["recommended_topology"], "2x3090")

        # Blackwell sm_120 must never crash and must emit PTX-JIT pre-silicon guidance
        bw_gpus = self.wiz.parse_nvidia_smi_gpus("0, NVIDIA GeForce RTX 5090, 32607, 12.0, Disabled\n")
        self.assertEqual(bw_gpus[0].arch, "sm_120")
        bw_cls = self.wiz.classify_hardware_support(bw_gpus, self.profiles, ram_gib=96.0)
        self.assertEqual(bw_cls["status"], "unsupported_blackwell_presilicon")
        self.assertFalse(bw_cls["supported_curated"])
        self.assertEqual(bw_cls["evidence_tag"], "[PRE-SILICON: sm_120 PTX-JIT]")
        with self.assertRaises(self.wiz.UnsupportedHardwareError):
            self.wiz.select_topology(bw_gpus, self.profiles)
        with (
            mock.patch.object(self.wiz, "detect_gpus", return_value=bw_gpus),
            mock.patch.object(self.wiz, "detect_ram_gib", return_value=96.0),
        ):
            self.assertEqual(self.wiz.main(["--non-interactive", "--json"]), 0)

        # 12 GB and 16 GB cards must NEVER map to 24 GiB 1x3090/1x4090 configs (OOM guard)
        for row, label in (
            ("0, NVIDIA GeForce RTX 4070 Ti, 12282, 8.9, Disabled\n", "12 GB"),
            ("0, NVIDIA GeForce RTX 4080, 16376, 8.9, Disabled\n", "16 GB"),
        ):
            low_gpus = self.wiz.parse_nvidia_smi_gpus(row)
            cls = self.wiz.classify_hardware_support(low_gpus, self.profiles, ram_gib=64.0)
            self.assertEqual(cls["status"], "vram_below_24g_oom_guard", label)
            self.assertFalse(cls["supported_curated"], label)
            self.assertTrue(any("offload" in r.lower() for r in cls["recommendations"]), label)
            with self.assertRaises(self.wiz.UnsupportedHardwareError):
                self.wiz.select_topology(low_gpus, self.profiles)
            with (
                mock.patch.object(self.wiz, "detect_gpus", return_value=low_gpus),
                mock.patch.object(self.wiz, "detect_ram_gib", return_value=64.0),
            ):
                self.assertEqual(self.wiz.main(["--probe", "--json"]), 0)


if __name__ == "__main__":
    unittest.main()
