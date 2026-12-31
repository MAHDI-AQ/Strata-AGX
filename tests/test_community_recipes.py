"""Offline validation tests for generated turnkey community recipe folders."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WIZARD_PATH = REPO_ROOT / "tools" / "agx_wizard.py"
PROFILES_PATH = REPO_ROOT / "configs" / "agx-profiles.json"
SETTINGS_REG_PATH = REPO_ROOT / "terminal" / "data" / "settings-register.json"
AGX_OVERLAY_PATH = REPO_ROOT / "tools" / "agx" / "settings_agx_metadata.json"
COMMUNITY_DIR = REPO_ROOT / "recipes" / "community"

TOPOLOGIES = ("1x3090", "2x3090", "1x4090", "2x4090", "3x4090", "4x4090")
CONFIG_FILES = ("config-32g.json", "config-64g.json", "config-96g.json")

# Known Python serving-plane flags consumed under terminal/ (outside engine C++ settings-register.json).
SERVING_PLANE_FLAGS = frozenset(
    {
        "STRATA_BASE_PREFIX_CLONE",
        "STRATA_BINARY_IPC",
        "STRATA_BIN_TOKEN_IPC",
        "STRATA_CACHE_TELEMETRY",
        "STRATA_CANONICAL_TOOLS",
        "STRATA_FAST_PROMPT_PREP",
        "STRATA_HTTP_TCP_NODELAY",
        "STRATA_IPC_DELTA",
        "STRATA_LOGPROBS_OPENAI_COMPAT",
        "STRATA_NVME_HIGH_GIB",
        "STRATA_NVME_LOW_GIB",
        "STRATA_NVME_MIN_FREE_GIB",
        "STRATA_NVME_REAPER",
        "STRATA_NVME_TTL_SEC",
        "STRATA_SSE_KEEPALIVE_S",
    }
)

WAVE_ID_RE = re.compile(r"\b(?:wave[-_\s]?\d+[a-z]?|w1[0-9][a-z]?)\b", re.IGNORECASE)
RAW_SHA_RE = re.compile(r"\b[0-9a-f]{9,40}\b")


def _load_wizard():
    spec = importlib.util.spec_from_file_location("agx_wizard_test_ref", WIZARD_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load_external_denylist() -> list[str]:
    deny_path = Path(os.path.expanduser("~/.config/privacy-guard/denylist.txt"))
    if not deny_path.is_file():
        return []
    return [
        line.strip()
        for line in deny_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


class TestGeneratedCommunityRecipes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.wiz = _load_wizard()
        cls.profiles = cls.wiz.load_profiles(PROFILES_PATH)
        reg = json.loads(SETTINGS_REG_PATH.read_text(encoding="utf-8"))
        cls.registered_flags = {r["name"] for r in reg["settings"]}
        if AGX_OVERLAY_PATH.is_file():
            agx_reg = json.loads(AGX_OVERLAY_PATH.read_text(encoding="utf-8"))
            cls.registered_flags.update(agx_reg.get("flags", {}).keys())
            cls.registered_flags.update(agx_reg.get("entries", {}).keys())

    def test_profiles_schema_v2_completeness(self) -> None:
        self.assertEqual(self.profiles["$schema"], "agx-profiles-v2")
        for topo_id in TOPOLOGIES:
            self.assertIn(topo_id, self.profiles["topologies"])
        for tier_id in ("low-ram-32g", "mid-ram-64g", "full-ram-96g"):
            self.assertIn(tier_id, self.profiles["ram_tiers"])
        for quant_id in ("iq3_xxs", "q3_k_xxs"):
            self.assertIn(quant_id, self.profiles["quants"])

    def test_turnkey_folders_match_deterministic_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            self.wiz.render_community_recipes(self.profiles, tmp_root)
            for topo_id in TOPOLOGIES:
                for fname in (*CONFIG_FILES, "docker-compose.yml", "README.md"):
                    expected_path = tmp_root / topo_id / fname
                    actual_path = COMMUNITY_DIR / topo_id / fname
                    self.assertTrue(actual_path.is_file(), f"Missing generated file: {actual_path}")
                    self.assertEqual(
                        actual_path.read_text(encoding="utf-8"),
                        expected_path.read_text(encoding="utf-8"),
                        f"Out-of-sync generated file: {actual_path} (re-run python3 tools/agx_wizard.py --render-community-recipes)",
                    )

    def test_all_generated_configs_pass_register_guards_and_invariants(self) -> None:
        guards = self.profiles["unsafe_guards"]
        for topo_id in TOPOLOGIES:
            topo = self.profiles["topologies"][topo_id]
            arch = topo["gpu_arch"]
            for fname in CONFIG_FILES:
                path = COMMUNITY_DIR / topo_id / fname
                cfg = json.loads(path.read_text(encoding="utf-8"))
                env = cfg["env"]
                args = cfg["args"]

                # Every STRATA_* env key must exist in settings-register.json or known serving-plane set.
                for k in env:
                    if k.startswith("STRATA_"):
                        self.assertTrue(
                            k in self.registered_flags or k in SERVING_PLANE_FLAGS,
                            f"{path}: unknown flag {k}",
                        )

                # Zero unsafe_guards errors (including low-RAM & 1-GPU invariants).
                _out, _warns, errs = self.wiz.validate_unsafe_guards(
                    env, args, arch, guards,
                    ram_tier=cfg["meta"]["ram_tier"],
                    gpu_count=topo["gpu_count"],
                    batch=cfg["meta"]["batch"],
                )
                self.assertEqual(errs, [], f"{path}: unsafe_guards failed: {errs}")
                self.assertNotIn("$schema", cfg, f"{path}: should not carry a broken relative $schema")

                # Enforce all 8 safety-ban flags documented in COMMUNITY-RECIPES.md.
                for ban_flag in (
                    "STRATA_Q8_PACKED",
                    "STRATA_BATCH_SELF_COMMIT",
                    "STRATA_PREFILL_HELP",
                    "STRATA_SPLIT_MTP_BATCH",
                    "STRATA_GDN_STATE_BF16",
                    "STRATA_QSA_IDX_FP16",
                    "STRATA_READ_WIN_MAX_T",
                ):
                    self.assertEqual(env.get(ban_flag, "0"), "0", f"{path}: safety ban violated for {ban_flag}")
                if arch == "sm_86":
                    self.assertEqual(env.get("STRATA_VHEAD_BITPLANE", "0"), "0", f"{path}: safety ban violated for STRATA_VHEAD_BITPLANE on sm_86")

                # Architecture and topology flag invariants.
                self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID", path)
                self.assertEqual(env["STRATA_GROUP_DIST_MTP"], "0", path)
                self.assertNotIn("answer_room_reserve_frac", cfg, path)
                self.assertEqual(env["STRATA_PF_W8I8_KGRP"], "2", path)
                self.assertEqual(env["STRATA_GDN_TC_NP"], "2", path)
                self.assertEqual(env["STRATA_PF_GDN_BF16OUT"], "1", path)
                self.assertEqual(env["STRATA_PF_SHEXP_IMMA"], "1", path)
                self.assertEqual(env["STRATA_RESIDENT_PLAN_FAST"], "1", path)
                self.assertEqual(env["STRATA_SHARED_KV_BATCH_PREP"], "1", path)
                self.assertEqual(env["STRATA_HC_SOA128"], "1", path)

                if arch == "sm_89":
                    self.assertEqual(env["STRATA_PLE_POSTOPS_FAST"], "1", path)
                    self.assertEqual(env["STRATA_PF_DM16"], "1", path)
                else:
                    self.assertEqual(env["STRATA_PLE_POSTOPS_FAST"], "0", path)
                    self.assertEqual(env["STRATA_PF_DM16"], "0", path)

                if topo["gpu_count"] == 1:
                    self.assertNotIn("--layer-split", args, path)
                    self.assertEqual(args[args.index("--prefill-pipe") + 1], "0", path)
                    self.assertEqual(env["STRATA_DEC_HANDOFF_BF16"], "0", path)
                    self.assertEqual(env["STRATA_SPLIT_HEAD_BM64_TOPK64"], "0", path)
                    self.assertEqual(env["STRATA_PIPED_MTP"], "0", path)
                    self.assertEqual(env["STRATA_PIPED_CONCURRENT"], "0", path)
                    self.assertEqual(env["STRATA_PIPED_LOOKUP"], "0", path)
                    self.assertEqual(env["STRATA_PIPED_SUFFIX"], "0", path)
                else:
                    self.assertIn("--layer-split", args, path)
                    self.assertEqual(env["STRATA_DEC_HANDOFF_BF16"], "1", path)
                    self.assertEqual(env["STRATA_SPLIT_HEAD_BM64_TOPK64"], "1", path)

                if topo_id == "4x4090":
                    self.assertEqual(args[args.index("--layer-split") + 1], "9,21,33", path)
                    if fname == "config-32g.json":
                        self.assertLessEqual(int(args[args.index("--batch") + 1]), 4, path)
                        self.assertLessEqual(int(env["STRATA_PARK_SEGPOOL_MIB"]), 1024, path)
                    else:
                        self.assertEqual(args[args.index("--batch") + 1], "24", path)
                        self.assertEqual(args[args.index("--max-context") + 1], "524288", path)

                if fname == "config-32g.json":
                    self.assertEqual(args[args.index("--ple-io") + 1], "direct", path)
                    self.assertEqual(env["STRATA_PLE_HUGEPAGE_RAM"], "0", path)
                elif fname == "config-96g.json":
                    self.assertIn("BF16.gguf", args[args.index("--ple-gguf") + 1], path)

            # Every generated README and docker-compose must use the real launch/build contract.
            readme_text = (COMMUNITY_DIR / topo_id / "README.md").read_text(encoding="utf-8")
            self.assertIn("--engine strata --port 8080", readme_text, topo_id)
            self.assertNotIn("STRATA_CONFIG", readme_text, topo_id)
            compose_text = (COMMUNITY_DIR / topo_id / "docker-compose.yml").read_text(encoding="utf-8")
            self.assertIn("tools/docker/Dockerfile.src", compose_text, topo_id)
            self.assertIn("strata-agx:local-", compose_text, topo_id)
            self.assertNotIn("ghcr.io/mahdi-aq/", compose_text, topo_id)
            self.assertNotIn("/app/models", compose_text, topo_id)
            self.assertNotIn("STRATA_COMMIT:-local", compose_text, topo_id)
            self.assertIn("${STRATA_COMMIT:?", compose_text, topo_id)
            self.assertIn("MODEL_PATH: /data/models/${STRATA_MODEL_SUBDIR:-", compose_text, topo_id)
            self.assertIn("strata-data:/data", compose_text, topo_id)
            self.assertIn("--engine strata --port 8080", compose_text, topo_id)

    def test_configs_recipes_zero_bad_cli_dead_flags_and_dockerfile_contract(self) -> None:
        gen_cpp = (REPO_ROOT / "engine" / "src" / "program" / "generate.cpp").read_text(encoding="utf-8", errors="replace")
        valid_cli = set(re.findall(r'"(--[a-z0-9-]+)"', gen_cpp))
        dead_flags = {"STRATA_GDN_PINGPONG", "STRATA_QSA_IDX_FP8", "STRATA_QSA_TOPK_GVR", "STRATA_READ_WIN_MAX_T"}
        phantom_guards = {
            "handoff-fp8-lossy",
            "handoff-fp8-async-lossy",
            "lm-head-fp8-lossy",
            "lm-head-fp8-fast-lossy",
            "qsa-tau-prune-nonzero",
        }

        guard_ids = {g["id"] for g in self.profiles["unsafe_guards"]}
        self.assertEqual(guard_ids & phantom_guards, set(), "Phantom unsafe_guards must stay removed")
        for topo_id, topo in self.profiles["topologies"].items():
            self.assertNotIn("cmake_ada_fp8", topo, topo_id)
            if topo["gpu_model"] == "RTX 3090":
                self.assertEqual(topo["power_cap_w_per_gpu"], 285, topo_id)
        self.assertEqual(self.profiles["topologies"]["4x4090"]["headless_later_reserve_mib"], 512)

        all_cfg_paths = (
            sorted((REPO_ROOT / "configs").glob("qwen4-35b-*.json"))
            + sorted(p for p in COMMUNITY_DIR.glob("*.json") if p.name != "schema.json")
            + [COMMUNITY_DIR / t / f for t in TOPOLOGIES for f in CONFIG_FILES]
        )
        self.assertEqual(len(all_cfg_paths), 6 + 12 + 18)
        for path in all_cfg_paths:
            cfg = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("answer_room_reserve_frac", cfg, str(path))
            bad_cli = [a for a in cfg.get("args", []) if isinstance(a, str) and a.startswith("--") and a not in valid_cli]
            self.assertEqual(bad_cli, [], f"{path}: invalid CLI flags {bad_cli}")
            env_keys = set((cfg.get("env") or {}).keys())
            self.assertEqual(env_keys & dead_flags, set(), f"{path}: dead flags present")
            meta_or_rec = cfg.get("meta") or cfg.get("recipe") or {}
            rb = meta_or_rec.get("recommended_build", "")
            self.assertNotIn("STRATA_ENABLE_ADA_FP8", rb, str(path))
            self.assertIn("-DSTRATA_WINDOW_MAX_T=32", rb, str(path))
            if meta_or_rec.get("gpu_model") == "RTX 3090":
                self.assertEqual(meta_or_rec.get("power_cap_w_per_gpu"), 285, str(path))

        q4_4090 = json.loads((REPO_ROOT / "configs" / "qwen4-35b-a3b-q4ks-4x4090.json").read_text(encoding="utf-8"))
        self.assertIn("power_cap_w_per_gpu", q4_4090["meta"])
        for p4 in (
            COMMUNITY_DIR / "4x4090" / "config-96g.json",
            COMMUNITY_DIR / "4x4090-96gb-concurrency.json",
            COMMUNITY_DIR / "4x4090-96gb-quality.json",
        ):
            args = json.loads(p4.read_text(encoding="utf-8"))["args"]
            self.assertEqual(args[args.index("--vram-reserve-later-mib") + 1], "512", str(p4))

        dockerfile = (REPO_ROOT / "tools" / "docker" / "Dockerfile.src").read_text(encoding="utf-8")
        for token in (
            "ARG STRATA_GEOMETRY=q4_lite",
            "ARG STRATA_BUILD_SPLIT=ON",
            "ARG STRATA_WINDOW_MAX_T=32",
            "-DSTRATA_GEOMETRY=$STRATA_GEOMETRY",
            "-DSTRATA_BUILD_SPLIT=$STRATA_BUILD_SPLIT",
            "-DSTRATA_WINDOW_MAX_T=$STRATA_WINDOW_MAX_T",
        ):
            self.assertIn(token, dockerfile, f"Dockerfile.src missing {token}")

    def test_public_boundary_cleanliness(self) -> None:
        denylist = _load_external_denylist()
        for topo_id in TOPOLOGIES:
            for fname in (*CONFIG_FILES, "docker-compose.yml", "README.md"):
                path = COMMUNITY_DIR / topo_id / fname
                text = path.read_text(encoding="utf-8")
                self.assertIsNone(WAVE_ID_RE.search(text), f"Wave ID found in {path}")
                # Avoid false positives on numeric config values like 16777216 or 2097152.
                for m in RAW_SHA_RE.finditer(text):
                    tok = m.group(0)
                    if not tok.isdigit():
                        self.fail(f"Possible raw hex SHA {tok!r} in {path}")
                for pat in denylist:
                    if len(pat) >= 4:
                        self.assertNotIn(pat.lower(), text.lower(), f"Denylist hit in {path}")


if __name__ == "__main__":
    unittest.main()
