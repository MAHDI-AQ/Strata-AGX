#!/usr/bin/env python3
"""Offline unit tests for Phase 4 eval_harness upgrades."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_BENCH_ROOT = Path(__file__).resolve().parents[2]
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from benchmarks.eval_harness.dataset_loader import MANIFEST_LOCK_PATH, load_aime2025_samples
from benchmarks.eval_harness.inspect_tasks import TRACK4_SUITE_SPECS


class TestEvalHarnessPhase4(unittest.TestCase):
    def test_manifest_lock_rungs_and_aime2025_pin(self) -> None:
        data = json.loads(MANIFEST_LOCK_PATH.read_text(encoding="utf-8"))
        ds = data["datasets"]
        for key in ("openai/mrcr", "nvidia/ruler", "rmt-team/babilong"):
            rungs = ds[key]["context_rungs"]
            self.assertIn(358400, rungs, f"{key} missing 358400")
            self.assertIn(512000, rungs, f"{key} missing 512000")
        self.assertIn("math-ai/aime25", ds)
        self.assertEqual(ds["math-ai/aime25"]["split"], "test")
        self.assertEqual(ds["math-ai/aime25"]["required_fields"], ["problem", "answer", "id"])

    def test_track4_suite_specs_phase4(self) -> None:
        self.assertIn("aime2025", TRACK4_SUITE_SPECS)
        self.assertIn("aime2025_e3", TRACK4_SUITE_SPECS)
        self.assertEqual(TRACK4_SUITE_SPECS["aime2025"]["max_tokens"], 16384)
        self.assertEqual(TRACK4_SUITE_SPECS["aime2025_e3"]["epochs"], 3)
        for key in ("mrcr_deep", "ruler", "babilong"):
            self.assertEqual(TRACK4_SUITE_SPECS[key]["context_tokens"], 524288)

    def test_load_aime2025_samples_offline_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            manifest = json.loads(MANIFEST_LOCK_PATH.read_text(encoding="utf-8"))
            entry = manifest["datasets"]["math-ai/aime25"]
            rev = entry["revision"]
            ds_dir = cache / "math-ai___aime25" / rev
            ds_dir.mkdir(parents=True, exist_ok=True)
            (ds_dir / "manifest_pin.json").write_text(
                json.dumps(
                    {
                        "repo_id": entry["repo_id"],
                        "revision": rev,
                        "source_type": entry["source_type"],
                    }
                ),
                encoding="utf-8",
            )
            (ds_dir / "test.jsonl").write_text(
                json.dumps({"id": "0", "problem": "What is 2+2?", "answer": 4}) + "\n",
                encoding="utf-8",
            )
            rows = load_aime2025_samples(cache_root=cache)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["task_id"], "aime2025_0")
            self.assertEqual(rows[0]["answer"], "4")
            self.assertIn("\\boxed{", rows[0]["prompt"])


if __name__ == "__main__":
    unittest.main()
