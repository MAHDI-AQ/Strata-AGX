"""Unit tests for tools/agx/check_results_consistency.py (pure unittest)."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools" / "agx") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "agx"))

import check_results_consistency as crc  # noqa: E402


class TestCheckResultsConsistency(unittest.TestCase):
    def test_repo_results_pass(self) -> None:
        errs = crc.validate_results_dir(ROOT / "docs" / "results" / "2026-12-30", check_sha=False)
        self.assertEqual(errs, [], f"Unexpected consistency violations: {errs}")

    def test_detects_cross_json_contradictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "2026-12-30"
            shutil.copytree(ROOT / "docs" / "results" / "2026-12-30", dst)

            # Inject 3 distinct contradictions and verify every one is caught.
            ab_path = dst / "ablation_nolora_mtp_summary.json"
            ab = json.loads(ab_path.read_text(encoding="utf-8"))
            ab["sampling_config"]["temperature"] = 0.7
            ab["rows"]["upstream_v0242_nolora"]["inspect10"]["verbosity_gate_verdict"] = "FAIL"
            ab_path.write_text(json.dumps(ab), encoding="utf-8")

            cs_path = dst / "community_scaling_summary.json"
            cs = json.loads(cs_path.read_text(encoding="utf-8"))
            cs["points"]["4x-rtx4090-sm89"]["strata_agx"]["prefill_ladder"]["8192"]["tok_per_j_med"] = 54.67
            cs_path.write_text(json.dumps(cs), encoding="utf-8")

            errs = crc.validate_results_dir(dst, check_sha=False)
            joined = "\n".join(errs)
            self.assertIn("sampling temperature mismatch", joined)
            self.assertIn("Row 1 vanilla verbosity_gate_verdict mismatch", joined)
            self.assertIn("8192 tok_per_j_med must be null", joined)

    def test_check_sha_verifies_showcase_manifest_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            dst = fake_root / "docs" / "results" / "2026-12-30"
            assets_dir = fake_root / "docs" / "assets"
            shutil.copytree(ROOT / "docs" / "results" / "2026-12-30", dst)
            assets_dir.mkdir(parents=True, exist_ok=True)
            manifest_src = ROOT / "docs" / "assets" / "showcase_manifest.json"
            manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
            key = "docs/results/2026-12-30/showcase_campaign_receipt.json"
            manifest["source_sha256s"][key] = "0" * 64
            (assets_dir / "showcase_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            errs = crc.validate_results_dir(dst, check_sha=True)
            self.assertTrue(
                any("showcase_manifest SHA256 mismatch" in e and "showcase_campaign_receipt.json" in e for e in errs),
                f"Expected showcase_manifest SHA256 mismatch, got: {errs}",
            )


if __name__ == "__main__":
    unittest.main()
