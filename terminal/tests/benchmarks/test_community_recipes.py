"""Offline validation suite for community multi-GPU recipes, recommender CLI, and docs."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPES_DIR = REPO_ROOT / "recipes" / "community"
SCHEMA_PATH = RECIPES_DIR / "schema.json"
CLI_PATH = REPO_ROOT / "scripts" / "recommend_recipe.py"
DOC_PATH = REPO_ROOT / "docs" / "COMMUNITY-RECIPES.md"
SUMMARY_PATH = REPO_ROOT / "docs" / "results" / "2026-12-21" / "dual_rig_showcase_summary.json"

EXPECTED_RECIPES = [
    "1x3090-24gb-quality.json",
    "1x3090-24gb-concurrency.json",
    "2x3090-48gb-quality.json",
    "2x3090-48gb-concurrency.json",
    "1x4090-24gb-quality.json",
    "1x4090-24gb-concurrency.json",
    "2x4090-48gb-quality.json",
    "2x4090-48gb-concurrency.json",
    "3x4090-72gb-quality.json",
    "3x4090-72gb-concurrency.json",
    "4x4090-96gb-quality.json",
    "4x4090-96gb-concurrency.json",
]

SAFETY_BANS_ZERO = (
    "STRATA_SPLIT_MTP_BATCH",
    "STRATA_PREFILL_HELP",
    "STRATA_BATCH_SELF_COMMIT",
    "STRATA_HANDOFF_FP8",
    "STRATA_HANDOFF_FP8_ASYNC",
    "STRATA_LM_HEAD_FP8",
    "STRATA_LM_HEAD_FP8_FAST",
    "STRATA_QSA_TAU_PRUNE",
    "STRATA_QWEN4_GDN_STATE_BF16",
    "STRATA_READ_WIN_MAX_T",
)

OPT_IN_REQUIRED = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "STRATA_Q4_OPT": "1",
    "STRATA_LORA_STATIC_MERGE_Q8": "1",
    "STRATA_LORA_FAST_BF16": "1",
    "STRATA_CACHE_COMPAT_NS": "1",
    "STRATA_VISION_LAZY": "1",
}

WAVE_ID_RE = re.compile(r"\b(?:wave[-_\s]?\d+[a-z]?|w1[0-9][a-z]?)\b", re.IGNORECASE)


def _load_recommend_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("recommend_recipe", CLI_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_external_denylist() -> list[str]:
    deny_path = Path(os.path.expanduser("~/.config/privacy-guard/denylist.txt"))
    if not deny_path.is_file():
        return []
    patterns: list[str] = []
    for line in deny_path.read_text(encoding="utf-8", errors="replace").splitlines():
        item = line.strip()
        if item and not item.startswith("#"):
            patterns.append(item)
    return patterns


class TestCommunityRecipes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        cls.rec_mod = _load_recommend_module()
        cls.recipes: dict[str, dict] = {}
        for name in EXPECTED_RECIPES:
            path = RECIPES_DIR / name
            cls.recipes[name] = json.loads(path.read_text(encoding="utf-8"))

    def test_all_twelve_recipes_and_schema_exist(self) -> None:
        self.assertTrue(SCHEMA_PATH.is_file())
        for name in EXPECTED_RECIPES:
            self.assertTrue((RECIPES_DIR / name).is_file(), f"Missing recipe: {name}")

    def test_schema_required_fields_and_types(self) -> None:
        req_top = self.schema["required"]
        req_meta = self.schema["properties"]["recipe"]["required"]
        req_budget = self.schema["properties"]["recipe"]["properties"]["budget_math"]["required"]
        for name, data in self.recipes.items():
            for key in req_top:
                self.assertIn(key, data, f"{name}: missing top-level {key}")
            meta = data["recipe"]
            for key in req_meta:
                self.assertIn(key, meta, f"{name}: missing recipe.{key}")
            bm = meta["budget_math"]
            for key in req_budget:
                self.assertIn(key, bm, f"{name}: missing budget_math.{key}")
            self.assertEqual(meta["id"], name.removesuffix(".json"))
            self.assertEqual(data["gpu"], list(range(meta["gpu_count"])))
            self.assertEqual(meta["vram_total_gib"], meta["gpu_count"] * meta["vram_per_gpu_gib"])
            self.assertEqual(data["host"], "127.0.0.1")
            self.assertEqual(data["arch"], "qwen4exp")
            self.assertIn(meta["gpu_arch"], ("sm_86", "sm_89"))
            self.assertIn(meta["goal"], ("quality", "concurrency"))
            self.assertIn(meta["measurement_status"], ("measured", "tbd"))
            self.assertEqual(data["cwd"], ".", f"{name}: cwd must be repo root '.'")
            resolved_exe = os.path.normpath(os.path.join(data["cwd"], data["exe"])).replace("\\", "/")
            self.assertTrue(
                resolved_exe.startswith("build-"),
                f"{name}: cwd+exe resolved to {resolved_exe!r}, expected build-*",
            )
            self.assertFalse(
                resolved_exe.startswith("terminal/"),
                f"{name}: cwd+exe must not resolve under terminal/",
            )
            vis = data.get("vision") or {}
            if vis.get("exe"):
                resolved_vexe = os.path.normpath(os.path.join(data["cwd"], vis["exe"])).replace("\\", "/")
                self.assertTrue(resolved_vexe.startswith("build-"), f"{name}: vision.exe resolved to {resolved_vexe!r}")
            self.assertNotEqual(str(vis.get("cuda_device", "")).lower(), "auto", f"{name}: literal auto in vision.cuda_device")
            self.assertNotEqual(
                str((vis.get("env") or {}).get("CUDA_VISIBLE_DEVICES", "")).lower(),
                "auto",
                f"{name}: literal auto in vision.env.CUDA_VISIBLE_DEVICES",
            )
            self.assertIn("cmake --build", meta["recommended_build"], f"{name}: recommended_build missing cmake --build")
            self.assertLessEqual(meta["min_ram_gb"], meta["recommended_ram_gb"])
            self.assertLessEqual(
                meta["budget_math"]["ram_total_estimated_gib"],
                meta["min_ram_gb"],
                f"{name}: ram_total_estimated_gib exceeds min_ram_gb",
            )

    def test_safety_bans_opt_in_and_arch_flags(self) -> None:
        for name, data in self.recipes.items():
            meta = data["recipe"]
            env = data["env"]
            args = data["args"]
            n = meta["gpu_count"]

            for banned in SAFETY_BANS_ZERO:
                self.assertEqual(env.get(banned), "0", f"{name}: {banned} must be '0'")
            for k, v in OPT_IN_REQUIRED.items():
                self.assertEqual(env.get(k), v, f"{name}: {k} must be {v!r}")

            if n <= 2:
                self.assertEqual(env.get("STRATA_VISION_GPU_DEV"), "0", f"{name}: 1-2 GPU vision must pin GPU 0")
            else:
                self.assertEqual(env.get("STRATA_VISION_GPU_DEV"), "auto", f"{name}: 3-4 GPU vision should use auto")

            if n == 1:
                self.assertNotIn("--layer-split", args, f"{name}: 1-GPU must omit --layer-split")
                self.assertNotIn("--split-device", args, f"{name}: 1-GPU must omit --split-device")
                self.assertEqual(env.get("STRATA_QWEN4_PF_ASYNC_PP4"), "0")
                self.assertEqual(env.get("STRATA_QWEN4_PP4_GROUP_BALANCE"), "0")
                self.assertEqual(env.get("STRATA_QWEN4_SPLIT_HEAD_HOST"), "0")
                self.assertEqual(env.get("STRATA_SHARED_KV_TIER0_MAX_MIB"), "512")
                idx = args.index("--prefill-pipe") + 1
                self.assertEqual(args[idx], "0")
            else:
                self.assertIn("--layer-split", args, f"{name}: multi-GPU must set --layer-split")
                self.assertIn("--split-device", args, f"{name}: multi-GPU must set --split-device")

            if meta["gpu_arch"] == "sm_89":
                self.assertEqual(env.get("STRATA_QWEN4_W8_SAFE"), "3", f"{name}: Ada must set W8_SAFE=3")
                self.assertEqual(env.get("STRATA_RTX30_Q4"), "0", f"{name}: Ada must disable RTX30_Q4")
            else:
                self.assertEqual(env.get("STRATA_RTX30_Q4"), "1", f"{name}: Ampere must enable RTX30_Q4")
                self.assertEqual(env.get("STRATA_RTX30_Q4_PF_DENSE_MODE"), "i8")
                self.assertEqual(env.get("STRATA_AMPERE_SM86_STAGE"), "8")
                self.assertEqual(env.get("STRATA_PF_W8_CACHE"), "0")
                self.assertEqual(env.get("STRATA_QWEN4_QSA_IDX_Q32"), "0")
                self.assertEqual(env.get("STRATA_VHEAD_BITPLANE"), "0")
                self.assertEqual(meta.get("power_cap_w_per_gpu"), 300)

    def test_vram_and_ram_budget_math_consistency(self) -> None:
        for name, data in self.recipes.items():
            meta = data["recipe"]
            bm = meta["budget_math"]
            self.assertEqual(bm["vram_total_mib"], meta["gpu_count"] * 24576, name)
            total = (
                bm["vram_weights_and_runtime_mib"]
                + bm["vram_kv_pool_mib"]
                + bm["vram_display_and_safety_reserve_mib"]
                + bm["vram_expected_min_free_mib"]
            )
            self.assertEqual(total, bm["vram_total_mib"], f"{name}: VRAM budget does not sum exactly")
            self.assertGreaterEqual(bm["vram_expected_min_free_mib"], 600, name)
            ram_calc = round(
                (bm["ram_ple_mib"] + bm["ram_conv_cache_mib"] + bm["ram_runtime_overhead_mib"]) / 1024.0,
                1,
            )
            self.assertAlmostEqual(bm["ram_total_estimated_gib"], ram_calc, places=1, msg=name)
            self.assertLessEqual(bm["ram_total_estimated_gib"], meta["recommended_ram_gb"], name)

    def test_recommender_full_matrix(self) -> None:
        ram_tiers = (16, 32, 48, 64, 96, 128)
        goals = ("quality", "concurrency", "balanced")
        matrix = [
            ("RTX 3090", (1, 2, 3), 2),
            ("RTX 4090", (1, 2, 3, 4, 8), 4),
        ]
        for model, counts, max_supported in matrix:
            slug = "3090" if "3090" in model else "4090"
            for count in counts:
                eff = min(count, max_supported)
                for ram in ram_tiers:
                    for goal in goals:
                        rec = self.rec_mod.build_recommendation(
                            gpu_model=model,
                            gpu_count=count,
                            ram_gb=float(ram),
                            goal=goal,
                            display_gpu0=(count >= 2),
                            recipes_dir=RECIPES_DIR,
                        )
                        exp_profile = "quality" if goal == "quality" else "concurrency"
                        self.assertEqual(rec["recipe_id"], f"{eff}x{slug}-{eff * 24}gb-{exp_profile}")
                        self.assertTrue((REPO_ROOT / rec["recipe_path"]).is_file())
                        self.assertIn("terminal/serve/server.py --config", rec["server_command"])
                        self.assertIn("CUDA_DEVICE_ORDER=PCI_BUS_ID", rec["strata_serve_command"])
                        if ram < 24:
                            self.assertEqual(rec["headroom"]["ram_status"], "FAIL_INSUFFICIENT_RAM")
                        elif ram < 48:
                            self.assertEqual(rec["headroom"]["ram_status"], "WARN_DIRECT_PLE")
                            self.assertIn("--ple-io", rec["headroom"]["cli_overrides"])
                            self.assertEqual(rec["headroom"]["env_overrides"].get("STRATA_PLE_HUGEPAGE_RAM"), "0")
                            self.assertIn("--override-args", rec["server_command"])
                            self.assertIn("--ple-io direct", rec["server_command"])
                            self.assertIn("--conversation-cache-mib 2048", rec["server_command"])
                            self.assertEqual(rec["strata_serve_command"].count("--ple-io "), 1)
                            self.assertIn("--ple-io direct", rec["strata_serve_command"])
                            self.assertEqual(rec["strata_serve_command"].count("--conversation-cache-mib "), 1)
                        elif ram >= rec["headroom"]["ram_recommended_gb"]:
                            self.assertEqual(rec["headroom"]["ram_status"], "PASS")
                        if count > max_supported:
                            self.assertTrue(any("capping" in n for n in rec["notes"]))
                            self.assertEqual(rec["gpu_count"], max_supported)
                            self.assertEqual(rec["detected_gpu_count"], count)
                            self.assertIn("CUDA_VISIBLE_DEVICES=", rec["server_command"])

    def test_recommender_cli_json_and_mocked_nvidia_smi(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(CLI_PATH),
                "--gpu-model", "NVIDIA GeForce RTX 4090",
                "--gpu-count", "4",
                "--ram-gb", "96",
                "--goal", "concurrency",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["recipe_id"], "4x4090-96gb-concurrency")
        self.assertEqual(payload["headroom"]["vram_status"], "PASS")
        self.assertEqual(payload["headroom"]["ram_status"], "PASS")

        csv_sample = "0, NVIDIA GeForce RTX 3090, 24576, 8.6\n1, NVIDIA GeForce RTX 3090, 24576, 8.6\n"
        parsed = self.rec_mod.parse_nvidia_smi_csv(csv_sample)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0].memory_mib, 24576)

        with (
            mock.patch.object(self.rec_mod, "detect_gpus_via_nvidia_smi", return_value=parsed),
            mock.patch.object(self.rec_mod, "detect_system_ram_gb", return_value=64.0),
        ):
            rec = self.rec_mod.build_recommendation(
                gpu_model=None,
                gpu_count=None,
                ram_gb=None,
                goal="balanced",
                display_gpu0=False,
                recipes_dir=RECIPES_DIR,
            )
            self.assertEqual(rec["detection_source"], "nvidia-smi")
            self.assertEqual(rec["recipe_id"], "2x3090-48gb-concurrency")

        bad = subprocess.run(
            [sys.executable, str(CLI_PATH), "--gpu-model", "Unknown GPU 9999", "--gpu-count", "1", "--ram-gb", "64"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertNotEqual(bad.returncode, 0)

    def test_recommender_display_gpu0_single_gpu_quoting_and_heterogeneous(self) -> None:
        rec_1x = self.rec_mod.build_recommendation(
            gpu_model="RTX 3090",
            gpu_count=1,
            ram_gb=64.0,
            goal="concurrency",
            display_gpu0=True,
            recipes_dir=RECIPES_DIR,
        )
        self.assertIn("--vram-reserve-mib", rec_1x["headroom"]["cli_overrides"])
        self.assertIn("--vram-reserve-mib 2500", rec_1x["server_command"])
        self.assertIn("--vram-reserve-mib 2500", rec_1x["strata_serve_command"])
        self.assertIn("--vram-reserve-mib", rec_1x["server_command_powershell"])

        # Equals-form --flag=val replacement avoids duplicates.
        replaced = self.rec_mod.apply_cli_overrides(
            ["--vram-reserve-mib=1280", "--kv", "q4_0"],
            ["--vram-reserve-mib", "2500"],
        )
        self.assertEqual(replaced, ["--vram-reserve-mib", "2500", "--kv", "q4_0"])

        # Custom path with shell metacharacters is safely quoted.
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            weird_dir = Path(tmp) / "my recipes;echo"
            weird_dir.mkdir()
            src_recipe = RECIPES_DIR / "1x3090-24gb-concurrency.json"
            shutil.copy2(src_recipe, weird_dir / src_recipe.name)
            rec_q = self.rec_mod.build_recommendation(
                gpu_model="RTX 3090",
                gpu_count=1,
                ram_gb=32.0,
                goal="concurrency",
                display_gpu0=False,
                recipes_dir=weird_dir,
            )
            self.assertIn("'"+str((weird_dir / src_recipe.name).as_posix())+"'", rec_q["server_command"])
            self.assertIn("$env:STRATA_PLE_HUGEPAGE_RAM='0'", rec_q["server_command_powershell"])

        # Heterogeneous GPU detection warns and isolates matching devices.
        mixed = self.rec_mod.parse_nvidia_smi_csv(
            "0, NVIDIA GeForce RTX 3090, 24576, 8.6\n"
            "1, NVIDIA GeForce RTX 4090, 24576, 8.9\n"
            "2, NVIDIA GeForce RTX 4090, 24576, 8.9\n"
        )
        with (
            mock.patch.object(self.rec_mod, "detect_gpus_via_nvidia_smi", return_value=mixed),
            mock.patch.object(self.rec_mod, "detect_system_ram_gb", return_value=96.0),
        ):
            rec_h = self.rec_mod.build_recommendation(
                gpu_model=None,
                gpu_count=None,
                ram_gb=None,
                goal="balanced",
                display_gpu0=False,
                recipes_dir=RECIPES_DIR,
            )
            self.assertEqual(rec_h["recipe_id"], "2x4090-48gb-concurrency")
            self.assertEqual(rec_h["headroom"]["env_overrides"].get("CUDA_VISIBLE_DEVICES"), "1,2")
            self.assertTrue(any("Heterogeneous" in n for n in rec_h["notes"]))

    def test_docs_honesty_and_verified_numbers(self) -> None:
        text = DOC_PATH.read_text(encoding="utf-8")
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        scaling_path = REPO_ROOT / "docs" / "results" / "2026-12-22" / "community_scaling_summary.json"
        if scaling_path.is_file():
            scaling = json.loads(scaling_path.read_text(encoding="utf-8"))
            self.assertNotIn("TBD", text)
            for topo_lbl in ("1× RTX 3090", "2× RTX 3090", "1× RTX 4090", "2× RTX 4090", "3× RTX 4090", "4× RTX 4090"):
                self.assertIn(topo_lbl, text)
            for tk in ("1x3090", "1x4090", "2x4090", "3x4090"):
                cmax = scaling["topologies"][tk]["agx"]["decode_cmax"]["agg_tok_s"]
                self.assertIn(f"{cmax:.1f}", text)
        else:
            # Unmeasured tiers must be marked TBD honestly
            self.assertIn("TBD (pending multi-GPU sweep)", text)
            for unmeasured in ("1× RTX 3090", "1× RTX 4090", "2× RTX 4090", "3× RTX 4090"):
                self.assertIn(unmeasured, text)
        # Spot-check exact verified numbers against sealed summary JSON
        ada_i1 = summary["rigs"]["ada"]["phase1"]["A-I1"]
        amp_i3 = summary["rigs"]["ampere"]["phase1"]["M-I3"]
        self.assertIn(f"{ada_i1['b2_decode_512']['c=16']['agg_tok_s']:,.2f}", text)
        self.assertIn(f"{ada_i1['b1_cold_prefill']['rungs']['64K']['http_tok_s']:,.2f}", text)
        self.assertIn(f"{amp_i3['b2_decode_512']['c=4']['agg_tok_s']:.2f}", text)
        self.assertIn(f"{amp_i3['b1_cold_prefill']['rungs']['64K']['http_tok_s']:,.2f}", text)

    def test_zero_private_strings_and_zero_wave_ids(self) -> None:
        denylist = _load_external_denylist()
        files = [
            SCHEMA_PATH,
            RECIPES_DIR / "README.md",
            CLI_PATH,
            DOC_PATH,
            Path(__file__),
        ] + [RECIPES_DIR / name for name in EXPECTED_RECIPES]
        for path in files:
            content = path.read_text(encoding="utf-8")
            # Avoid matching regex literal inside this test file itself
            if path != Path(__file__):
                self.assertIsNone(WAVE_ID_RE.search(content), f"Found wave ID in {path}")
            for pat in denylist:
                if len(pat) >= 4:
                    self.assertNotIn(pat.lower(), content.lower(), f"Privacy denylist hit in {path}")


if __name__ == "__main__":
    unittest.main()
