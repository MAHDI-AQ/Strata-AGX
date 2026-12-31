"""Tests for community GPU quick-start catalog, wizard --fit, drift gate, and static explorer."""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WIZARD_PATH = REPO_ROOT / "tools" / "agx_wizard.py"
BOUNDARY_PATH = REPO_ROOT / "tools" / "agx" / "check_public_boundary.py"
PROFILES_PATH = REPO_ROOT / "configs" / "agx-profiles.json"
COMMUNITY_DOC = REPO_ROOT / "docs" / "agx" / "COMMUNITY-RECIPES.md"
COMMUNITY_DIR = REPO_ROOT / "recipes" / "community"
EXPLORER_HTML = REPO_ROOT / "docs" / "explorer" / "index.html"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load_wizard():
    return _load_module("agx_wizard_profiles_test", WIZARD_PATH)


class TestCommunityGpuCatalogAndExplorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.wiz = _load_wizard()
        cls.profiles = cls.wiz.load_profiles(PROFILES_PATH)

    def test_catalog_covers_12_to_96gb_skips_8gb_and_honesty_tags(self) -> None:
        skipped = self.profiles.get("skipped_vram_tiers") or []
        self.assertTrue(any(int(t["vram_per_gpu_gib"]) == 8 for t in skipped), "8 GB tier must be explicitly skipped")

        catalog = self.profiles.get("community_gpu_catalog") or []
        vram_tiers = {int(c["vram_per_gpu_gib"]) for c in catalog}
        self.assertEqual(vram_tiers, {12, 16, 24, 32, 96})
        self.assertNotIn(8, vram_tiers)

        by_id = {c["id"]: c for c in catalog}
        hw_verified_ids = {k for k, v in by_id.items() if v["evidence_status"] == "hw_verified"}
        self.assertEqual(hw_verified_ids, {"rtx-3090-24g", "rtx-4090-24g"})
        for gid in hw_verified_ids:
            self.assertEqual(by_id[gid]["evidence_tag"], "[HW-VERIFIED]")

        for gid in ("rtx-3080-12g", "rtx-4070-ti-12g", "rtx-4080-16g"):
            self.assertIn(gid, by_id)
            self.assertEqual(by_id[gid]["evidence_status"], "pre_silicon")
            self.assertIn("[PRE-SILICON:", by_id[gid]["evidence_tag"])
            self.assertIn("ISA-Compat", by_id[gid]["evidence_tag"])

        for gid in ("rtx-5070-ti-16g", "rtx-5080-16g", "rtx-5090-32g", "rtx-pro-6000-96g"):
            self.assertIn(gid, by_id)
            self.assertEqual(by_id[gid]["evidence_status"], "pre_silicon")
            self.assertEqual(by_id[gid]["evidence_tag"], "[PRE-SILICON: sm_120 PTX-JIT]")

        for entry in catalog:
            self.assertEqual(int(entry["ple_ram_floors_gib"]["bf16_ram"]), 96)
            self.assertTrue(entry.get("caveats"), f"{entry['id']} missing caveats")

    def test_fit_cli_verified_presilicon_and_8gb_skip(self) -> None:
        cases = [
            ("RTX 4090", "4", "128", "[HW-VERIFIED]", "BF16", "4x4090", 0),
            ("RTX 3090", "2", "64", "[HW-VERIFIED]", "Q8", "2x3090", 0),
            ("RTX 3080 12G", "1", "32", "[PRE-SILICON: sm_86 ISA-Compat]", "Q8", None, 0),
            ("RTX 4070 Ti 12G", "1", "96", "[PRE-SILICON: sm_89 ISA-Compat]", "BF16", None, 0),
            ("RTX 4080 16G", "1", "64", "[PRE-SILICON: sm_89 ISA-Compat]", "Q8", None, 0),
            ("RTX 5070 Ti 16G", "1", "64", "[PRE-SILICON: sm_120 PTX-JIT]", "Q8", None, 0),
            ("RTX 5080 16G", "1", "64", "[PRE-SILICON: sm_120 PTX-JIT]", "Q8", None, 0),
            ("RTX 5090 32G", "1", "96", "[PRE-SILICON: sm_120 PTX-JIT]", "BF16", None, 0),
            ("RTX Pro 6000 96G", "1", "128", "[PRE-SILICON: sm_120 PTX-JIT]", "BF16", None, 0),
        ]
        for gpu, cnt, ram, exp_tag, exp_ple, exp_topo, exp_rc in cases:
            proc = subprocess.run(
                [sys.executable, str(WIZARD_PATH), "--fit", "--gpu", gpu, "--count", cnt, "--ram", ram, "--json"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, exp_rc, f"{gpu}: {proc.stderr}")
            data = json.loads(proc.stdout)
            self.assertEqual(data["status"], "ok")
            self.assertEqual(data["evidence_tag"], exp_tag)
            self.assertEqual(data["ple_mode"], exp_ple)
            self.assertEqual(data["topology_ref"], exp_topo)
            self.assertEqual(data["bf16_ple_ram_floor_gib"], 96)

        # Low-RAM 32 GiB must clamp batch <= 4 and use direct NVMe PLE.
        low = self.wiz.resolve_catalog_fit(self.profiles, gpu_query="RTX 4090", count=4, ram_gib=32)
        self.assertLessEqual(low["recommended_batch"], 4)
        self.assertEqual(low["ple_io"], "direct")

        # 8 GB GPUs must be explicitly skipped with exit code 2.
        for g8 in ("RTX 4060 8G", "RTX 3070 8G", "RTX 5060 8G"):
            proc = subprocess.run(
                [sys.executable, str(WIZARD_PATH), "--fit", "--gpu", g8, "--count", "1", "--ram", "32", "--json"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, 2, f"Expected exit 2 for skipped 8 GB card {g8}")
            data = json.loads(proc.stdout)
            self.assertEqual(data["status"], "unsupported_vram_tier")
            self.assertEqual(data["vram_per_gpu_gib"], 8)

    def test_check_rendered_gate_passes_and_catches_drift(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(WIZARD_PATH), "--check-rendered"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("CHECK_RENDERED: PASS", proc.stdout)

        # Verify drift detection fails closed when generated doc block or recipe file drifts.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp) / "community"
            self.wiz.render_community_recipes(self.profiles, tmp_dir)
            doc_copy = Path(tmp) / "COMMUNITY-RECIPES.md"
            doc_copy.write_text(
                COMMUNITY_DOC.read_text(encoding="utf-8").replace("RTX 5090 32 GB", "RTX 5090 99 GB", 1),
                encoding="utf-8",
            )
            ok, drifted, checked = self.wiz.check_rendered_outputs(self.profiles, tmp_dir, doc_copy)
            self.assertFalse(ok)
            self.assertEqual(checked, 31)
            self.assertTrue(any("COMMUNITY-RECIPES.md" in d for d in drifted))

            # Also fail closed on recipe JSON drift.
            doc_copy.write_text(COMMUNITY_DOC.read_text(encoding="utf-8"), encoding="utf-8")
            cfg_file = tmp_dir / "4x4090" / "config-96g.json"
            cfg_file.write_text(cfg_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
            ok2, drifted2, _checked2 = self.wiz.check_rendered_outputs(self.profiles, tmp_dir, doc_copy)
            self.assertFalse(ok2)
            self.assertTrue(any("4x4090/config-96g.json" in d for d in drifted2))

    def test_static_explorer_size_zero_deps_and_privacy(self) -> None:
        self.assertTrue(EXPLORER_HTML.is_file(), f"Missing {EXPLORER_HTML}")
        raw = EXPLORER_HTML.read_bytes().replace(b"\r\n", b"\n")
        self.assertLess(len(raw), 25600, f"docs/explorer/index.html is {len(raw)} bytes (must be < 25600)")
        html = raw.decode("utf-8")

        # Zero external CDN dependencies (allow only the W3C SVG DOM namespace literal).
        urls = [u for u in re.findall(r"https?://[^\s\"'<>)]+", html, re.IGNORECASE) if u != "http://www.w3.org/2000/svg"]
        self.assertEqual(urls, [], f"Explorer contains external URL(s): {urls}")
        self.assertNotRegex(html, re.compile(r"<script[^>]+src=", re.IGNORECASE))
        self.assertNotRegex(html, re.compile(r"<link[^>]+rel=[\"']stylesheet[\"']", re.IGNORECASE))

        # Required 3 tabs, honesty badges, 8 GB skip, graceful JSON fetch paths
        for token in (
            "1. Benchmarks &amp; Pareto",
            "2. GPU Fit Picker",
            "3. Rejected Levers",
            "../results/2026-12-30/community_scaling_summary.json",
            "../../configs/agx-profiles.json",
            "[HW-VERIFIED]",
            "[PRE-SILICON: sm_120 PTX-JIT]",
            "8 GB skipped (out of VRAM for <code>Q4_K_S</code> 35B):",
        ):
            self.assertIn(token, html, f"Explorer missing token: {token}")

        # Privacy boundary check across explorer + catalog + generated doc (reuse single-source patterns)
        boundary = _load_module("check_public_boundary_profiles_test", BOUNDARY_PATH)
        for path in (EXPLORER_HTML, PROFILES_PATH, COMMUNITY_DOC):
            txt = path.read_text(encoding="utf-8")
            for label, rx in boundary.GENERIC_LEAK_PATTERNS:
                m = rx.search(txt)
                self.assertIsNone(m, f"Generic leak ({label}) {m.group(0) if m else ''} in {path}")

    def test_wizard_regressions_uuid_blackwell_8g_mixed_arch_4060ti_and_lowram_print(self) -> None:
        # 1. nvidia-smi gpu_uuid parsing & display process mapping (never invalid gpu_index).
        gpus = self.wiz.parse_nvidia_smi_gpus(
            "0, NVIDIA GeForce RTX 3090, 24576, 8.6, Disabled, GPU-aaaa-0000\n"
            "1, NVIDIA GeForce RTX 3090, 24576, 8.6, Disabled, GPU-bbbb-1111\n"
        )
        self.assertEqual([g.uuid for g in gpus], ["GPU-aaaa-0000", "GPU-bbbb-1111"])
        apps_csv = "GPU-bbbb-1111, /usr/lib/xorg/Xorg\nGPU-aaaa-0000, python3\n"
        disp = self.wiz.detect_display_gpu_indices_from_apps(
            apps_csv, uuid_to_index={g.uuid: g.index for g in gpus}
        )
        self.assertEqual(disp, {1})
        wiz_src = WIZARD_PATH.read_text(encoding="utf-8")
        self.assertIn("--query-compute-apps=gpu_uuid,process_name", wiz_src)
        self.assertNotIn("--query-compute-apps=gpu_index", wiz_src)

        # 2. Blackwell 8 GB (RTX 5060 8G) must classify as unsupported_vram_tier (OOM skip), not viable Blackwell.
        bw8 = self.wiz.parse_nvidia_smi_gpus("0, NVIDIA GeForce RTX 5060, 8192, 12.0, Disabled\n")
        cls_bw8 = self.wiz.classify_hardware_support(bw8, self.profiles, ram_gib=32.0)
        self.assertEqual(cls_bw8["status"], "unsupported_vram_tier")

        # 3. Mixed-arch non-eligible hosts must not misclassify from GPU 0 alone.
        mixed_bw = self.wiz.parse_nvidia_smi_gpus(
            "0, NVIDIA GeForce RTX 3070, 8192, 8.6, Disabled\n"
            "1, NVIDIA GeForce RTX 5090, 32607, 12.0, Disabled\n"
        )
        cls_mixed_bw = self.wiz.classify_hardware_support(mixed_bw, self.profiles, ram_gib=96.0)
        self.assertEqual(cls_mixed_bw["status"], "unsupported_blackwell_presilicon")
        self.assertGreater(cls_mixed_bw["vram_per_gpu_gib"], 30.0)
        self.assertNotIn("STRATA_ENABLE_ADA_FP8", " ".join(cls_mixed_bw["recommendations"]))
        self.assertIn("-DSTRATA_WINDOW_MAX_T=32", " ".join(cls_mixed_bw["recommendations"]))

        mixed_mid = self.wiz.parse_nvidia_smi_gpus(
            "0, NVIDIA GeForce RTX 3070, 8192, 8.6, Disabled\n"
            "1, NVIDIA GeForce RTX 4080, 16384, 8.9, Disabled\n"
        )
        cls_mixed_mid = self.wiz.classify_hardware_support(mixed_mid, self.profiles, ram_gib=64.0)
        self.assertEqual(cls_mixed_mid["status"], "vram_below_24g_oom_guard")
        self.assertEqual(cls_mixed_mid["vram_per_gpu_gib"], 16.0)

        # 4. Bare "RTX 4060 Ti" (including nvidia-smi vendor prefix) must ask for disambiguation, not auto-skip as 8 GB.
        for ambiguous in ("RTX 4060 Ti", "NVIDIA GeForce RTX 4060 Ti"):
            with self.assertRaises(ValueError) as ctx:
                self.wiz.resolve_catalog_fit(self.profiles, gpu_query=ambiguous, count=1, ram_gib=64)
            self.assertIn("16 GB", str(ctx.exception))
            self.assertIn("RTX 4080 16G", str(ctx.exception))
        fit_4060ti_8g = self.wiz.resolve_catalog_fit(self.profiles, gpu_query="RTX 4060 Ti 8G", count=1, ram_gib=64)
        self.assertEqual(fit_4060ti_8g["status"], "unsupported_vram_tier")

        # 5. Low-RAM 32 GiB text summary must print clamped Batch=4 and MaxCtx=256K (not unclamped 24 / 512K).
        proc_low = subprocess.run(
            [sys.executable, str(WIZARD_PATH), "--topology", "4x4090", "--ram-gb", "32", "--non-interactive"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc_low.returncode, 0, proc_low.stderr)
        self.assertIn("Batch=4 | MaxCtx=256K", proc_low.stdout)
        self.assertNotIn("Batch=24 | MaxCtx=512K", proc_low.stdout)
        self.assertIn("-DSTRATA_WINDOW_MAX_T=32", proc_low.stdout)
        self.assertNotIn("STRATA_ENABLE_ADA_FP8", proc_low.stdout)

        # 6. verify_server succeeds cleanly on direct server (no x-strata-cache-status) and captures x-strata-routed-node.
        import http.server
        import threading

        class _DirectHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                payload = {"status": "ok"} if self.path == "/health" else {"data": [{"id": "Qwen4-35B-A3B-Q4_K_S"}]}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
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
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-Strata-Routed-Node", "node-0")
                self.send_header("X-Strata-Route-Reason", "sticky")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DirectHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            res = self.wiz.verify_server(f"http://127.0.0.1:{srv.server_address[1]}", timeout_s=5.0)
            self.assertTrue(res["ok"], res)
            self.assertIsNone(res["cache_header"])
            self.assertEqual(res["routed_node"], "node-0")
            self.assertEqual(res["route_reason"], "sticky")
        finally:
            srv.shutdown()
            srv.server_close()
        bad_res = self.wiz.verify_server("http://127.0.0.1:1", timeout_s=1.0)
        self.assertIs(bad_res["ok"], False)
        self.assertTrue(bad_res["errors"])


if __name__ == "__main__":
    unittest.main()
