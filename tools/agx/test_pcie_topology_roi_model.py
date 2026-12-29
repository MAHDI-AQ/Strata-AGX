#!/usr/bin/env python3
"""Unit tests for tools/agx/pcie_topology_roi_model.py."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

AGX_TOOLS_DIR = Path(__file__).resolve().parent
if str(AGX_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(AGX_TOOLS_DIR))

import pcie_topology_roi_model as roi  # noqa: E402


class TestPcieTopologyRoiModel(unittest.TestCase):
    def test_pcie_bandwidth_physics_calibration(self) -> None:
        g4x8 = roi.pcie_effective_gbps(4, 8, via_chipset=False)
        g4x4_cpu = roi.pcie_effective_gbps(4, 4, via_chipset=False)
        g4x4_pch = roi.pcie_effective_gbps(4, 4, via_chipset=True)
        g3x4_cpu = roi.pcie_effective_gbps(3, 4, via_chipset=False)

        self.assertAlmostEqual(g4x8, 12.40, delta=0.15)
        self.assertAlmostEqual(g4x4_cpu, 6.20, delta=0.10)
        self.assertGreater(g4x4_cpu, g4x4_pch)
        self.assertGreater(g4x4_pch, 5.75)
        self.assertLess(g3x4_cpu, g4x4_pch * 0.60)

    def test_monotonicity_across_stock_and_mod_scenarios(self) -> None:
        study = roi.run_full_roi_study()
        sc = study["scenarios"]

        # Decode B=1: A0 (0x0) <= A1 (0x3) <= A2 (0x3+ovl) <= A3 (0x7) <= A4 (0xF) <= B1 (M.2_1 ideal)
        self.assertLessEqual(sc["A0"]["decode_b1"]["tok_s"], sc["A1"]["decode_b1"]["tok_s"])
        self.assertLessEqual(sc["A1"]["decode_b1"]["tok_s"], sc["A2"]["decode_b1"]["tok_s"])
        self.assertLessEqual(sc["A2"]["decode_b1"]["tok_s"], sc["A4"]["decode_b1"]["tok_s"])
        self.assertLessEqual(sc["A4"]["decode_b1"]["tok_s"], sc["B1"]["decode_b1"]["tok_s"])

        # Prefill 47K & 131K: overlapped software A2 strictly beats un-overlapped A1 and baseline A0!
        self.assertGreater(sc["A2"]["prefill_47k_live"]["tok_s"], sc["A1"]["prefill_47k_live"]["tok_s"])
        self.assertGreater(sc["A2"]["prefill_47k_live"]["tok_s"], sc["A0"]["prefill_47k_live"]["tok_s"])
        self.assertGreater(sc["A2"]["prefill_131k_live"]["tok_s"], sc["A0"]["prefill_131k_live"]["tok_s"])

        # Fast-65K sensitivity: A2 exposed total hop time drops >=55% and Hop 2->3 drops >=95% vs A0!
        self.assertLess(
            sc["A2"]["prefill_47k_fast65k"]["total_exposed_hop_ms"],
            sc["A0"]["prefill_47k_fast65k"]["total_exposed_hop_ms"] * 0.45,
        )
        self.assertLess(
            sc["A2"]["prefill_47k_fast65k"]["hop23_exposed_ms"],
            sc["A0"]["prefill_47k_fast65k"]["hop23_exposed_ms"] * 0.05,
        )
        # Fair matched ceiling: Ideal B1 >= A4 >= A2 >= A1 >= A0 across 47K & 131K prefill!
        self.assertGreaterEqual(sc["B1"]["prefill_47k_live"]["tok_s"], sc["A4"]["prefill_47k_live"]["tok_s"])
        self.assertGreaterEqual(sc["A4"]["prefill_47k_live"]["tok_s"], sc["A2"]["prefill_47k_live"]["tok_s"])

    def test_mixed_contention_arbiter_slashes_group_mtp_p99(self) -> None:
        study = roi.run_full_roi_study()
        sc = study["scenarios"]
        a0_p99 = sc["A0"]["mixed_contention"]["mtp_p99_total_ms"]
        a2_p99 = sc["A2"]["mixed_contention"]["mtp_p99_total_ms"]
        speedup = study["comparisons"]["software_a2_vs_baseline_a0"]["mixed_mtp_p99_speedup_x"]

        self.assertGreater(a0_p99, 8.0, "Un-arbitrated 64 MiB X570 burst must cause >8 ms MTP p99 spike")
        self.assertLess(a2_p99, 1.0, "4 MiB micro-sliced + priority-arbitrated MTP p99 must stay <1.0 ms")
        self.assertGreaterEqual(speedup, 10.0, "Priority arbiter + 4 MiB slicing must cut MTP p99 >=10x")

    def test_gen3_riser_downgrade_is_net_regression(self) -> None:
        study = roi.run_full_roi_study()
        sc = study["scenarios"]
        b2_vs_a2 = study["comparisons"]["hardware_b2_gen3_fallback_vs_software_a2"]
        self.assertGreater(b2_vs_a2["decode_b24_itl_delta_pct"], 0.5, "Gen3 riser fallback worsens B=24 ITL >0.5%")
        self.assertGreater(
            sc["B2"]["prefill_47k_live"]["total_raw_hop_ms"],
            sc["A2"]["prefill_47k_live"]["total_raw_hop_ms"],
            "Gen3 riser fallback increases raw prefill hop wire time vs Gen4 X570 overlap",
        )
        self.assertLess(sc["B2"]["prefill_47k_live"]["tok_s"], sc["A4"]["prefill_47k_live"]["tok_s"])
        self.assertLess(sc["B2"]["decode_b1"]["tok_s"], sc["A4"]["decode_b1"]["tok_s"])

    def test_nvme_x570_penalties_and_skip_verdict(self) -> None:
        study = roi.run_full_roi_study()
        nv = study["nvme_tradeoff"]["deltas_x570_vs_cpu"]
        self.assertLess(nv["seq_read_idle_pct"], -5.0)
        self.assertLess(nv["seq_read_10gbe_pct"], -20.0)
        self.assertGreater(nv["rand_4k_qd1_latency_pct"], 15.0)
        self.assertGreater(nv["session_262k_restore_delta_ms"], 20.0)

        self.assertEqual(study["verdict"]["recommendation"], "SKIP")
        self.assertLess(study["verdict"]["max_ideal_b1_over_a2_gain_pct"], 2.0)

    def test_cli_json_and_markdown_modes(self) -> None:
        script = AGX_TOOLS_DIR / "pcie_topology_roi_model.py"
        res_json = subprocess.run(
            [sys.executable, str(script), "--format", "json"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(res_json.stdout)
        self.assertEqual(parsed["verdict"]["recommendation"], "SKIP")
        self.assertIn("A2", parsed["scenarios"])
        self.assertIn("B1", parsed["scenarios"])

        res_md = subprocess.run(
            [sys.executable, str(script), "--format", "markdown"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("**SKIP**", res_md.stdout)
        self.assertIn("Mixed MTP p99", res_md.stdout)


if __name__ == "__main__":
    unittest.main()
