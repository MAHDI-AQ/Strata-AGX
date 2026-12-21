"""Unit tests for scripts/build_community_scaling_summary.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_community_scaling_summary as bcs  # noqa: E402


class TestBuildCommunityScalingSummary(unittest.TestCase):
    def setUp(self) -> None:
        self.prod_data = json.loads(
            (REPO_ROOT / "docs" / "results" / "2026-12-22" / "prod_verified_summary.json").read_text(encoding="utf-8")
        )
        self.dual_rig = json.loads(
            (REPO_ROOT / "docs" / "results" / "2026-12-21" / "dual_rig_showcase_summary.json").read_text(encoding="utf-8")
        )

    def test_combines_all_six_topologies_and_preserves_git_shas(self) -> None:
        ada_sweep = {
            "git_sha": "4be7c9604",
            "topologies": {
                "1x4090": {
                    "context_capacity": {"agx_slots": 2, "agx_max_ctx_per_slot": 131072, "vanilla_slots": 1, "vanilla_max_ctx_per_slot": 131072},
                    "agx": {"prefill_http_tok_s": {"64K": 15200.0}, "decode_c1": {"agg_tok_s": 145.0}, "decode_cmax": {"concurrency": 2, "agg_tok_s": 245.0, "tok_per_joule": 0.68}},
                    "vanilla": {"prefill_http_tok_s": {"64K": 6800.0}, "decode_c1": {"agg_tok_s": 78.0}, "decode_cmax": {"concurrency": 2, "agg_tok_s": 142.0}},
                },
                "2x4090": {
                    "context_capacity": {"agx_slots": 8, "agx_max_ctx_per_slot": 262144},
                    "agx": {"prefill_http_tok_s": {"64K": 29100.0}, "decode_c1": {"agg_tok_s": 215.0}, "decode_cmax": {"concurrency": 8, "agg_tok_s": 1180.0}},
                },
                "3x4090": {
                    "context_capacity": {"agx_slots": 12, "agx_max_ctx_per_slot": 524288},
                    "agx": {"prefill_http_tok_s": {"64K": 41800.0}, "decode_c1": {"agg_tok_s": 258.0}, "decode_cmax": {"concurrency": 12, "agg_tok_s": 1890.0}},
                },
            },
        }
        ampere_sweep = {
            "git_sha": "4be7c9604",
            "arms": {
                "1x3090_agx": {
                    "slots": 2,
                    "max_context": 131072,
                    "prefill_http_tok_s": {"32K": 6100.0, "64K": 6400.0},
                    "decode_c1": {"agg_tok_s": 118.0},
                    "decode_cmax": {"concurrency": 2, "agg_tok_s": 198.0},
                },
                "1x3090_vanilla": {
                    "slots": 1,
                    "max_context": 131072,
                    "prefill_http_tok_s": {"64K": 3200.0},
                    "decode_c1": {"agg_tok_s": 82.0},
                    "decode_cmax": {"concurrency": 2, "agg_tok_s": 136.0},
                },
            },
        }
        summary = bcs.build_summary(
            prod_data=self.prod_data,
            ada_sweep=ada_sweep,
            ampere_sweep=ampere_sweep,
            dual_rig_data=self.dual_rig,
        )
        self.assertEqual(summary["schema_version"], bcs.SCHEMA_VERSION)
        self.assertEqual(summary["topology_order"], list(bcs.TOPOLOGY_ORDER))
        self.assertEqual(bcs.validate_summary(summary, require_complete=True), [])
        self.assertEqual(summary["topologies"]["4x4090"]["agx"]["decode_cmax"]["agg_tok_s"], 2645.52)
        self.assertEqual(summary["topologies"]["2x3090"]["agx"]["decode_cmax"]["agg_tok_s"], 769.85)
        self.assertEqual(summary["topologies"]["1x3090"]["agx"]["engine_git_sha"], "4be7c9604")
        self.assertAlmostEqual(summary["topologies"]["2x4090"]["agx"]["decode_cmax"]["tok_s_per_gpu"], 590.0, places=2)

    def test_fails_closed_on_sweep_error_and_incomplete_matrix(self) -> None:
        bad_ada = {"git_sha": "4be7c9604", "solo_256k_check": {"err": "name 'fits_256' is not defined"}, "arms": {}}
        with self.assertRaisesRegex(ValueError, "solo_256k_check.err"):
            bcs.build_summary(
                prod_data=self.prod_data,
                ada_sweep=bad_ada,
                ampere_sweep=None,
                dual_rig_data=self.dual_rig,
                allow_partial=True,
            )

        with self.assertRaisesRegex(ValueError, "Incomplete topology matrix"):
            bcs.build_summary(
                prod_data=self.prod_data,
                ada_sweep=None,
                ampere_sweep=None,
                dual_rig_data=self.dual_rig,
                allow_partial=False,
            )

    def test_committed_community_scaling_summary_is_complete_and_valid(self) -> None:
        committed = REPO_ROOT / "docs" / "results" / "2026-12-22" / "community_scaling_summary.json"
        self.assertTrue(committed.is_file(), f"Missing {committed}")
        data = json.loads(committed.read_text(encoding="utf-8"))
        self.assertEqual(bcs.validate_summary(data, require_complete=True), [])
        self.assertEqual(data["topology_order"], list(bcs.TOPOLOGY_ORDER))
        for tk in bcs.TOPOLOGY_ORDER:
            self.assertEqual(data["topologies"][tk]["agx"]["engine_git_sha"], "4be7c9604")
            self.assertIsNotNone(data["topologies"][tk]["agx"]["prefill_http_tok_s"].get("64K"))
            self.assertIsNotNone(data["topologies"][tk]["vanilla"]["prefill_http_tok_s"].get("64K"))


if __name__ == "__main__":
    unittest.main()
