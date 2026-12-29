"""Offline unit & CLI tests for Strata-AGX Continuous Roofline, KL, Cold-Drop & Thermal Pareto Leaderboard."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys

import pytest

TOOLS_AGX_DIR = Path(__file__).resolve().parent
if str(TOOLS_AGX_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_AGX_DIR))

import cold_drop_determinism_gate as cold_drop  # noqa: E402
import kl_suite_extended as kl_ext  # noqa: E402
import pareto_leaderboard as pl  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic Fixtures (100% offline, zero private hostnames/IPs/BDFs)
# ---------------------------------------------------------------------------

SYNTH_BDF_0 = "0000:01:00.0"
SYNTH_BDF_1 = "0000:02:00.0"
SYNTH_BDF_2 = "0000:03:00.0"
SYNTH_BDF_3 = "0000:04:00.0"


def _make_clean_sweeps_ada() -> dict:
    return {
        "sweeps": {
            "C1_DECODE": {"tok_s": 295.2, "batch_size": 1, "context_tokens": 2048},
            "SUSTAINED_24_512": {"tok_s": 1719.41, "engine_tok_s": 2008.8, "batch_size": 24, "context_tokens": 2048},
            "FANOUT_24_256": {"tok_s": 1260.04, "batch_size": 24, "context_tokens": 1024},
            "PF_32000": {"tok_s": 26315.2, "context_tokens": 32768},
            "PF_47K": {"tok_s": 27400.0, "context_tokens": 47000},
            "PF_131000": {"tok_s": 29868.9, "context_tokens": 131072},
            "PF_194K": {"tok_s": 26800.0, "context_tokens": 194000},
            "DUAL_NODE_36": {"tok_s": 2353.49, "batch_size": 36, "context_tokens": 2048},
        }
    }


def _make_clean_sweeps_ampere() -> dict:
    return {
        "C1": 125.0,
        "SUSTAINED_12": 634.08,
        "BURST_12": 502.72,
        "PF_32K": 6658.9,
        "PF_64K": 8517.7,
    }


def _make_clean_vision_receipt() -> dict:
    return {
        "mode": "all",
        "canary_zero_downscale": {
            "zero_downscale": True,
            "cases": {
                "1080p": {"tokens": 2700, "grid": [60, 45], "wall_ms_runs": [210.5, 208.1, 209.4], "wall_ms_median": 209.4},
                "1440p": {"tokens": 4800, "grid": [80, 60], "wall_ms_runs": [381.2, 378.0, 379.5], "wall_ms_median": 379.5},
            },
        },
        "mixed_burst": {
            "coding_concurrency": 24,
            "vision_concurrency": 12,
            "coding_itl_p99_ms": 42.3,
            "coding_max_stall_gap_ms": 68.5,
            "vision_ttft_p50_ms": 312.4,
            "vision_ttft_p95_ms": 445.0,
        },
    }


def _make_native_kl_receipt(*, kl_drift: bool = False, short_only_bug: bool = False) -> dict:
    """Generate a genuine kl_suite_extended.compare_suite_a receipt."""
    base_lp = {k: math.log(v) for k, v in {"OK": 0.85, "YES": 0.10, "NO": 0.04}.items()}
    slight_drift_lp = {k: math.log(v) for k, v in {"OK": 0.83, "YES": 0.12, "NO": 0.04}.items()}
    heavy_drift_lp = {k: math.log(v) for k, v in {"NO": 0.60, "OK": 0.25, "YES": 0.14}.items()}
    ref = []
    cand = []
    for bucket in (48, 64, 128, 256, 512):
        for dom in ("code", "math", "ops"):
            pid = f"T{bucket}_{dom}"
            ref.append({"id": pid, "bucket": bucket, "prompt_tokens": bucket, "top1": "OK", "top_lp": base_lp})
            if short_only_bug and bucket == 48 and dom == "code":
                cand.append({"id": pid, "bucket": bucket, "prompt_tokens": bucket, "top1": "NO", "top_lp": heavy_drift_lp})
            elif kl_drift and bucket == 512 and dom == "ops":
                # Small drift (> 1e-4 but < 0.02 so kl_suite_extended passes yet strict leaderboard rejects!)
                cand.append({"id": pid, "bucket": bucket, "prompt_tokens": bucket, "top1": "OK", "top_lp": slight_drift_lp})
            else:
                cand.append({"id": pid, "bucket": bucket, "prompt_tokens": bucket, "top1": "OK", "top_lp": base_lp})
    return kl_ext.compare_suite_a(ref, cand)


def _make_native_cross_node_receipt(*, needle_fail: bool = False) -> dict:
    lp_a = {k: math.log(v) for k, v in {"ALPHA": 0.90, "BETA": 0.06, "GAMMA": 0.03}.items()}
    lp_b = {k: math.log(v) for k, v in {"ALPHA": 0.88, "BETA": 0.07, "GAMMA": 0.04}.items()}
    rows_a = [
        {"id": f"ctx_{c}", "target_context": c, "prompt_tokens": c, "expected_needle": f"N-{c}", "top1": "ALPHA", "top_lp": lp_a, "output_text": f"N-{c}", "needle_hit": True}
        for c in (32768, 131072, 262144)
    ]
    rows_b = [
        {
            "id": f"ctx_{c}",
            "target_context": c,
            "prompt_tokens": c,
            "expected_needle": f"N-{c}",
            "top1": "ALPHA",
            "top_lp": lp_b,
            "output_text": "MISS" if (needle_fail and c == 262144) else f"N-{c}",
            "needle_hit": not (needle_fail and c == 262144),
        }
        for c in (32768, 131072, 262144)
    ]
    return kl_ext.compare_cross_node(
        {"node_label": "node-ada", "rows": rows_a},
        {"node_label": "node-ampere", "rows": rows_b},
    )


def _make_native_cold_drop_receipt(*, bitflip_run: int | None = None, runs: int = 8) -> dict:
    records = []
    for i in range(runs):
        content = "1. Exact checksum.\nAUDIT-OK-42" if i != bitflip_run else "1. Exact checksum.\nAUDIT-OK-43"
        dig = cold_drop.canonical_response_digest(
            {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 512, "completion_tokens": 16}}
        )
        dig["run_index"] = i
        records.append(dig)
    return cold_drop.evaluate_runs(records, expected_runs=runs, node_label="node-ada", mem_offset_mhz=-250)


def _make_clean_prometheus_text(
    *,
    prot_vram_temp: float = 58.0,
    other_vram_temp: float = 54.0,
    power_w: float = 310.0,
    free_vram_mib: float = 1280.0,
    vm_swap_kb: float = 0.0,
    remap_prot: int = 28,
    remap_pending: int = 0,
    xids: int = 0,
    aer: int = 0,
) -> str:
    return "\n".join(
        [
            "# HELP vram_temp_celsius GPU VRAM Temperature in Celsius",
            "# TYPE vram_temp_celsius gauge",
            f'vram_temp_celsius{{gpu="0",pci_bdf="{SYNTH_BDF_0}",device="nvidia0",model="GPU-A"}} {other_vram_temp:.1f}',
            f'vram_temp_celsius{{gpu="1",pci_bdf="{SYNTH_BDF_1}",device="nvidia1",model="GPU-B"}} {prot_vram_temp:.1f} 1735140000000',
            f'vram_temp_celsius{{gpu="2",pci_bdf="{SYNTH_BDF_2}",device="nvidia2",model="GPU-C"}} {other_vram_temp:.1f}',
            f'vram_temp_celsius{{gpu="3",pci_bdf="{SYNTH_BDF_3}",device="nvidia3",model="GPU-D"}} {other_vram_temp:.1f}',
            "# TYPE gpu_core_temp_celsius gauge",
            f'gpu_core_temp_celsius{{gpu="0",pci_bdf="{SYNTH_BDF_0}"}} 49.0',
            f'gpu_core_temp_celsius{{gpu="1",pci_bdf="{SYNTH_BDF_1}"}} 47.0',
            f'gpu_core_temp_celsius{{gpu="2",pci_bdf="{SYNTH_BDF_2}"}} 48.0',
            f'gpu_core_temp_celsius{{gpu="3",pci_bdf="{SYNTH_BDF_3}"}} 46.0',
            "# TYPE gpu_power_watts gauge",
            f'gpu_power_watts{{gpu="0",pci_bdf="{SYNTH_BDF_0}"}} {power_w:.1f}',
            f'gpu_power_watts{{gpu="1",pci_bdf="{SYNTH_BDF_1}"}} 245.5',
            f'gpu_power_watts{{gpu="2",pci_bdf="{SYNTH_BDF_2}"}} 260.0',
            f'gpu_power_watts{{gpu="3",pci_bdf="{SYNTH_BDF_3}"}} 240.0',
            "# TYPE strata_engine_vram_free_mib gauge",
            f'strata_engine_vram_free_mib{{gpu="0"}} {free_vram_mib + 120.0:.1f}',
            f'strata_engine_vram_free_mib{{gpu="1"}} {free_vram_mib:.1f}',
            f'strata_engine_vram_free_mib{{gpu="2"}} {free_vram_mib + 80.0:.1f}',
            f'strata_engine_vram_free_mib{{gpu="3"}} {free_vram_mib + 95.0:.1f}',
            f"strata_engine_vram_free_min_mib {free_vram_mib:.1f}",
            f'sentinel_remap_uncorrectable{{gpu="1",pci_bdf="{SYNTH_BDF_1}"}} {remap_prot}',
            f'sentinel_remap_pending{{gpu="1",pci_bdf="{SYNTH_BDF_1}"}} {remap_pending}',
            f'sentinel_xid_count{{gpu="1",pci_bdf="{SYNTH_BDF_1}"}} {xids}',
            f'sentinel_aer_uncorrectable{{gpu="1",pci_bdf="{SYNTH_BDF_1}"}} {aer}',
            f"process_vm_swap_kib {vm_swap_kb:.0f}",
        ]
    )


def _make_clean_arm(arm_id: str = "arm_clean", **overrides) -> pl.ArmEvaluation:
    defaults = dict(
        profile="sm_89",
        sweeps_payload=_make_clean_sweeps_ada(),
        vision_payload=_make_clean_vision_receipt(),
        kl_payload=_make_native_kl_receipt(),
        cross_node_payload=_make_native_cross_node_receipt(),
        cold_drop_payload=_make_native_cold_drop_receipt(),
        prometheus_text=_make_clean_prometheus_text(),
        protected_gpus=[SYNTH_BDF_1],
        baseline_remaps={SYNTH_BDF_1: 28},
    )
    defaults.update(overrides)
    return pl.evaluate_arm(arm_id, **defaults)


# ---------------------------------------------------------------------------
# (a) Receipt Ingestion & Prometheus Text Metrics Parsing
# ---------------------------------------------------------------------------

def test_prometheus_text_parsing_and_gpu_merging():
    prom = _make_clean_prometheus_text(prot_vram_temp=62.5, power_w=315.7, free_vram_mib=1064.0, remap_prot=28)
    prom += '\n# ignored comment\nmalformed_line_without_value\nfoo_nan NaN\n'
    samples = pl.parse_prometheus_text(prom)
    assert any(s.name == "vram_temp_celsius" and s.labels["pci_bdf"] == SYNTH_BDF_1 and s.value == 62.5 and s.timestamp_ms == 1735140000000 for s in samples)
    assert not any(s.name == "foo_nan" for s in samples)

    sentinel = {
        "VmSwap": "0 kB",
        "gpus": [
            {"gpu": 1, "pci_bdf": SYNTH_BDF_1, "T_vram": 64.0, "remap_uncorrectable": 28, "baseline_remap_uncorrectable": 28, "xid_count": 0, "aer_uncorrectable": 0}
        ],
    }
    tel = pl.ingest_telemetry(
        prometheus_text=prom,
        sentinel_json=sentinel,
        protected_gpus=[SYNTH_BDF_1],
        baseline_remaps={SYNTH_BDF_1: 28},
        default_power_limit_watts=400.0,
    )
    assert tel.present is True
    # Engine vram_free_mib{gpu="1"} must merge into the exact same BDF GPU record (4 GPUs total, not 8).
    assert len(tel.gpus) == 4
    g1 = tel.gpus[SYNTH_BDF_1]
    assert g1.protected is True
    assert g1.t_vram_c == 64.0  # worst-case max across Prometheus (62.5) and Sentinel (64.0)
    assert g1.free_vram_mib == 1064.0
    assert g1.effective_new_remaps() == 0
    assert tel.min_free_vram_mib == 1064.0
    assert tel.max_protected_t_vram_c == 64.0
    assert tel.max_power_watts == 315.7
    assert tel.vm_swap_kb == 0.0


def test_full_receipt_ingestion_sweeps_vision_kl_cold_drop():
    arm = _make_clean_arm("arm_full")
    assert arm.status == "PASS"
    assert arm.violations == []
    # All expected sweep families normalized & ingested
    for key in ("C1", "SUSTAINED_24", "FANOUT_24", "PF_32K", "PF_47K", "PF_131K", "PF_194K", "DUAL_NODE_36"):
        assert key in arm.sweeps
        assert arm.sweeps[key].sol_pct > 0.0
    assert arm.vision.latency_1080p_ms == 209.4
    assert arm.vision.latency_1440p_ms == 379.5
    assert arm.vision.ttft_p50_ms == 312.4
    assert arm.vision.coding_itl_p99_ms == 42.3
    assert arm.kl.present is True
    assert arm.kl.overall_max_kl == 0.0
    assert arm.kl.short_prompt_pass is True
    assert arm.kl.cross_node_pass is True
    assert arm.cold_drop.present is True
    assert arm.cold_drop.determinism_ratio == "8/8"


# ---------------------------------------------------------------------------
# (b) Every Strict Hard Rejection Gate (Rejected Regardless of tok/s)
# ---------------------------------------------------------------------------

def test_gate_rejects_kl_above_1e4_even_with_extreme_tok_s():
    # kl_suite_extended.compare_suite_a passes with slight drift (< 0.02), yet strict leaderboard > 1e-4 MUST reject!
    kl_drifted = _make_native_kl_receipt(kl_drift=True)
    assert kl_drifted["pass"] is True
    assert kl_drifted["overall_max_kl"] > 1e-4

    arm = _make_clean_arm(
        "fast_bad_kl",
        sweeps_payload={"SUSTAINED_24": 9999.0},
        kl_payload=kl_drifted,
    )
    assert arm.status == "REJECTED"
    assert any("KL_EXCEEDED" in v for v in arm.violations)


def test_gate_rejects_short_prompt_t_lt_256_and_cross_node_failures():
    arm_short = _make_clean_arm("short_kl_fail", kl_payload=_make_native_kl_receipt(short_only_bug=True))
    assert arm_short.status == "REJECTED"
    assert any("SHORT_PROMPT_GATE_FAILED" in v for v in arm_short.violations)

    arm_cn = _make_clean_arm("cross_node_fail", cross_node_payload=_make_native_cross_node_receipt(needle_fail=True))
    assert arm_cn.status == "REJECTED"
    assert any("CROSS_NODE_FAILED" in v for v in arm_cn.violations)


def test_gate_rejects_cold_drop_below_8_of_8():
    arm_flip = _make_clean_arm("bitflip_arm", cold_drop_payload=_make_native_cold_drop_receipt(bitflip_run=5))
    assert arm_flip.status == "REJECTED"
    assert any("COLD_DROP_FAILED" in v for v in arm_flip.violations)

    arm_short_runs = _make_clean_arm("short_cold_drop", cold_drop_payload=_make_native_cold_drop_receipt(runs=7))
    assert arm_short_runs.status == "REJECTED"
    assert any("COLD_DROP_FAILED" in v for v in arm_short_runs.violations)


def test_gate_rejects_vmswap_nonzero():
    arm_prom = _make_clean_arm("swap_prom", prometheus_text=_make_clean_prometheus_text(vm_swap_kb=4.0))
    assert arm_prom.status == "REJECTED"
    assert any("VMSWAP_NONZERO" in v for v in arm_prom.violations)

    arm_json = _make_clean_arm("swap_json", sentinel_json={"VmSwap": "128 kB"})
    assert arm_json.status == "REJECTED"
    assert any("VMSWAP_NONZERO" in v for v in arm_json.violations)


def test_gate_rejects_vram_floor_below_600_mib():
    arm = _make_clean_arm("low_vram", prometheus_text=_make_clean_prometheus_text(free_vram_mib=599.0))
    assert arm.status == "REJECTED"
    assert any("VRAM_FLOOR_VIOLATED" in v for v in arm.violations)


def test_gate_rejects_power_limit_exceeded():
    # sm_89 default limit is 400 W
    arm_ada = _make_clean_arm("ada_overpower", prometheus_text=_make_clean_prometheus_text(power_w=401.5))
    assert arm_ada.status == "REJECTED"
    assert any("POWER_LIMIT_EXCEEDED" in v for v in arm_ada.violations)

    # sm_86 default limit is 300 W (PSU-locked!)
    arm_amp = _make_clean_arm(
        "ampere_overpower",
        profile="sm_86",
        sweeps_payload=_make_clean_sweeps_ampere(),
        prometheus_text=_make_clean_prometheus_text(power_w=302.0),
    )
    assert arm_amp.status == "REJECTED"
    assert any("POWER_LIMIT_EXCEEDED" in v for v in arm_amp.violations)


def test_gate_rejects_protected_gpu_vram_temp_above_76c():
    # Protected GPU at 76.5 C -> REJECTED
    arm_hot_prot = _make_clean_arm(
        "hot_protected",
        prometheus_text=_make_clean_prometheus_text(prot_vram_temp=76.5, other_vram_temp=60.0),
        protected_gpus=[SYNTH_BDF_1],
    )
    assert arm_hot_prot.status == "REJECTED"
    assert any("PROTECTED_VRAM_TEMP_EXCEEDED" in v for v in arm_hot_prot.violations)

    # Protected GPU cool (70.0 C), non-protected GPU warm (77.5 C <= 82 C global cap) -> PASS
    arm_cool_prot = _make_clean_arm(
        "cool_protected",
        prometheus_text=_make_clean_prometheus_text(prot_vram_temp=70.0, other_vram_temp=77.5),
        protected_gpus=[SYNTH_BDF_1],
    )
    assert arm_cool_prot.status == "PASS"

    # Without explicit protected_gpus, any GPU > 76 C still triggers strict 76 C cap
    arm_no_prot_hot = _make_clean_arm(
        "unmarked_hot",
        prometheus_text=_make_clean_prometheus_text(prot_vram_temp=76.2, other_vram_temp=60.0),
        protected_gpus=[],
    )
    assert arm_no_prot_hot.status == "REJECTED"
    assert any("PROTECTED_VRAM_TEMP_EXCEEDED" in v for v in arm_no_prot_hot.violations)


def test_gate_rejects_new_remaps_pending_remaps_xids_and_aer():
    # New uncorrectable remap (29 vs baseline 28 -> +1 new remap) -> REJECTED
    arm_remap = _make_clean_arm(
        "new_remap",
        prometheus_text=_make_clean_prometheus_text(remap_prot=29),
        baseline_remaps={SYNTH_BDF_1: 28},
    )
    assert arm_remap.status == "REJECTED"
    assert any("NEW_ROW_REMAPS" in v for v in arm_remap.violations)

    # Pending remap -> REJECTED
    arm_pend = _make_clean_arm("pending_remap", prometheus_text=_make_clean_prometheus_text(remap_pending=1))
    assert arm_pend.status == "REJECTED"
    assert any("REMAP_PENDING" in v for v in arm_pend.violations)

    # Xid error -> REJECTED
    arm_xid = _make_clean_arm("xid_arm", prometheus_text=_make_clean_prometheus_text(xids=1))
    assert arm_xid.status == "REJECTED"
    assert any("XID_ERRORS" in v for v in arm_xid.violations)

    # PCIe AER uncorrectable -> REJECTED
    arm_aer = _make_clean_arm("aer_arm", prometheus_text=_make_clean_prometheus_text(aer=1))
    assert arm_aer.status == "REJECTED"
    assert any("AER_UNCORRECTABLE" in v for v in arm_aer.violations)


def test_gate_require_all_gates_rejects_missing_receipts():
    arm = pl.evaluate_arm(
        "missing_proofs",
        sweeps_payload={"C1": 300.0},
        policy=pl.GatePolicy(require_all_gates=True),
    )
    assert arm.status == "REJECTED"
    assert any("MISSING_KL_RECEIPT" in v for v in arm.violations)
    assert any("MISSING_COLD_DROP_RECEIPT" in v for v in arm.violations)
    assert any("MISSING_TELEMETRY_RECEIPT" in v for v in arm.violations)


# ---------------------------------------------------------------------------
# (c) Exact Roofline % SOL Math & Multi-Objective Pareto Dominance Sorting
# ---------------------------------------------------------------------------

def test_roofline_hardware_profiles_and_sol_physics():
    sm89 = pl.BUILTIN_HARDWARE_PROFILES["sm_89"]
    sm86 = pl.BUILTIN_HARDWARE_PROFILES["sm_86"]
    dual = pl.BUILTIN_HARDWARE_PROFILES["dual_node"]

    assert sm89.int8_tops_per_gpu == pytest.approx(660.6)
    assert sm89.hmma_f32_tflops_per_gpu == pytest.approx(331.6)
    assert sm89.mem_bw_gbs_per_gpu == pytest.approx(912.0)
    assert sm89.mem_clock_mhz == 10001
    assert sm89.total_int8_tops == pytest.approx(2642.4)
    assert sm89.total_hmma_f32_tflops == pytest.approx(1326.4)
    assert sm89.total_mem_bw_gbs == pytest.approx(3648.0)
    assert sm89.ridge_ops_per_byte == pytest.approx(660600.0 / 912.0, rel=1e-4)

    assert sm86.int8_tops_per_gpu == pytest.approx(284.0)
    assert sm86.hmma_f32_tflops_per_gpu == pytest.approx(142.0)
    assert sm86.mem_bw_gbs_per_gpu == pytest.approx(864.0)
    assert sm86.mem_clock_mhz == 9251
    assert sm86.total_int8_tops == pytest.approx(568.0)
    assert sm86.total_hmma_f32_tflops == pytest.approx(284.0)
    assert sm86.total_mem_bw_gbs == pytest.approx(1728.0)
    assert sm86.ridge_ops_per_byte == pytest.approx(284000.0 / 864.0, rel=1e-4)

    assert dual.total_int8_tops == pytest.approx(2642.4 + 568.0, rel=1e-4)
    assert dual.total_hmma_f32_tflops == pytest.approx(1326.4 + 284.0, rel=1e-4)
    assert dual.total_mem_bw_gbs == pytest.approx(3648.0 + 1728.0, rel=1e-4)

    physics = pl.ModelPhysics()
    assert physics.kv_bytes_per_tok_kb == pytest.approx(5.76)
    assert physics.hc_gops_per_tok == pytest.approx(0.671)
    # Sparse QSA + pooled indexer at 131K must be ~0.501 GOp/tok (killing the 21.33x dense 10.74 GOp/tok overcount!)
    qsa_131k = physics.prefill_qsa_gops(131072)
    assert 0.49 <= qsa_131k <= 0.51

    # Decode C1 must be strictly memory-bound with exact BW ceiling = agg_bw / bytes_step
    c1 = pl.compute_sweep_roofline("C1", 295.2, sm89, physics)
    expected_c1_bytes = physics.decode_step_bytes_gb(1, 2048)
    expected_c1_ceil = sm89.total_mem_bw_gbs / expected_c1_bytes
    assert c1.bound_regime == "memory_bound"
    assert c1.ceiling_tok_s == pytest.approx(expected_c1_ceil, rel=1e-3)
    assert c1.sol_pct == pytest.approx(100.0 * 295.2 / expected_c1_ceil, rel=1e-3)

    # Long prefill PF_194K uses dual-pipe compute ceiling: i8_gops/int8_bw + hmma_gops/hmma_bw
    pf194 = pl.compute_sweep_roofline("PF_194K", 26800.0, sm89, physics)
    expected_i8 = physics.prefill_token_i8_gops()
    expected_hmma = physics.prefill_token_hmma_gops(194000)
    expected_t_cmp = (expected_i8 / (sm89.total_int8_tops * 1000.0)) + (
        expected_hmma / (sm89.total_hmma_f32_tflops * 1000.0)
    )
    expected_pf_ceil = 1.0 / expected_t_cmp
    assert pf194.bound_regime == "compute_bound"
    assert pf194.compute_ceiling_tok_s == pytest.approx(expected_pf_ceil, rel=1e-3)
    assert pf194.ceiling_tok_s == pytest.approx(expected_pf_ceil, rel=1e-3)
    assert pf194.sol_pct == pytest.approx(100.0 * 26800.0 / expected_pf_ceil, rel=1e-3)


def test_pareto_dominance_ranking_and_rejected_exclusion():
    # Front 1: three mutually non-dominated PASS arms trading off tok/s, thermal margin, and VRAM headroom
    arm_fast = _make_clean_arm(
        "fast_warm",
        sweeps_payload={"SUSTAINED_24": 1950.0},
        prometheus_text=_make_clean_prometheus_text(prot_vram_temp=68.0, free_vram_mib=900.0),
    )
    arm_cool = _make_clean_arm(
        "cool_balanced",
        sweeps_payload={"SUSTAINED_24": 1750.0},
        prometheus_text=_make_clean_prometheus_text(prot_vram_temp=54.0, free_vram_mib=1300.0),
    )
    arm_vram = _make_clean_arm(
        "vram_king",
        sweeps_payload={"SUSTAINED_24": 1620.0},
        prometheus_text=_make_clean_prometheus_text(prot_vram_temp=58.0, free_vram_mib=2200.0),
    )
    # Front 2: strictly dominated by arm_cool (slower, hotter, less free VRAM, same KL=0)
    arm_dom_f2 = _make_clean_arm(
        "dominated_f2",
        sweeps_payload={"SUSTAINED_24": 1600.0},
        prometheus_text=_make_clean_prometheus_text(prot_vram_temp=62.0, free_vram_mib=1100.0),
    )
    # Front 3: strictly dominated by both arm_cool and arm_dom_f2
    arm_dom_f3 = _make_clean_arm(
        "dominated_f3",
        sweeps_payload={"SUSTAINED_24": 1500.0},
        prometheus_text=_make_clean_prometheus_text(prot_vram_temp=66.0, free_vram_mib=850.0),
    )
    # Rejected rocket: 5000 tok/s, super cool, huge VRAM, BUT failed 8/8 Cold-Drop -> MUST be excluded from frontier!
    arm_rejected = _make_clean_arm(
        "rejected_rocket",
        sweeps_payload={"SUSTAINED_24": 5000.0},
        cold_drop_payload=_make_native_cold_drop_receipt(bitflip_run=2),
        prometheus_text=_make_clean_prometheus_text(prot_vram_temp=45.0, free_vram_mib=4000.0),
    )

    ranked = pl.rank_pareto_frontier([arm_dom_f3, arm_rejected, arm_dom_f2, arm_vram, arm_cool, arm_fast])
    by_id = {a.arm_id: a for a in ranked}

    assert by_id["fast_warm"].is_pareto_optimal is True
    assert by_id["cool_balanced"].is_pareto_optimal is True
    assert by_id["vram_king"].is_pareto_optimal is True
    assert {by_id[k].pareto_rank for k in ("fast_warm", "cool_balanced", "vram_king")} == {1}

    assert by_id["dominated_f2"].is_pareto_optimal is False
    assert by_id["dominated_f2"].pareto_rank == 2
    assert "cool_balanced" in by_id["dominated_f2"].dominated_by

    assert by_id["dominated_f3"].is_pareto_optimal is False
    assert by_id["dominated_f3"].pareto_rank == 3
    assert set(by_id["dominated_f3"].dominated_by) >= {"cool_balanced", "dominated_f2"}

    assert by_id["rejected_rocket"].status == "REJECTED"
    assert by_id["rejected_rocket"].is_pareto_optimal is False
    assert by_id["rejected_rocket"].pareto_rank is None
    # Rejected arm MUST appear strictly after all PASS arms
    assert ranked[-1].arm_id == "rejected_rocket"
    # Deterministic throughput tie-break within Front 1
    assert [a.arm_id for a in ranked[:3]] == ["fast_warm", "cool_balanced", "vram_king"]


# ---------------------------------------------------------------------------
# (d) Deterministic Markdown / Obsidian YAML Frontmatter & JSON Rendering
# ---------------------------------------------------------------------------

def test_deterministic_markdown_and_valid_obsidian_yaml_frontmatter():
    policy = pl.GatePolicy()
    arms_a = [
        _make_clean_arm("arm_alpha", sweeps_payload=_make_clean_sweeps_ada()),
        _make_clean_arm("arm_beta_bad", prometheus_text=_make_clean_prometheus_text(xids=2)),
    ]
    arms_b = [
        _make_clean_arm("arm_beta_bad", prometheus_text=_make_clean_prometheus_text(xids=2)),
        _make_clean_arm("arm_alpha", sweeps_payload=_make_clean_sweeps_ada()),
    ]
    rec1 = pl.build_leaderboard_receipt(arms_a, policy, title="Synthetic Leaderboard Receipt", date_str="2026-12-25")
    rec2 = pl.build_leaderboard_receipt(arms_b, policy, title="Synthetic Leaderboard Receipt", date_str="2026-12-25")

    assert rec1["receipt_sha256"] == rec2["receipt_sha256"]
    md1 = pl.render_obsidian_markdown(rec1)
    md2 = pl.render_obsidian_markdown(rec2)
    assert md1 == md2

    # Validate Obsidian brain-lint YAML frontmatter invariants
    assert md1.startswith("---\n")
    fm_end = md1.find("\n---", 3)
    assert fm_end > 0
    fm = md1[:fm_end]
    assert 'title: "Synthetic Leaderboard Receipt"' in fm
    assert "truth_class: evidence" in fm
    assert "status: sealed" in fm
    assert 'updated: "2026-12-25"' in fm
    assert "privacy: private" in fm
    # Ensure zero accidental broken wiki-links
    assert "[[" not in md1
    # Ensure key tables & rejected audit log are rendered directly from config
    assert "## 2. Pareto-Frontier Leaderboard" in md1
    assert "## 3. Roofline `% SOL` Breakdown by Sweep" in md1
    assert "## 4. GPU Vision Full-Resolution & Mixed-Burst Latency" in md1
    assert "Rejected Arms Audit Log" in md1
    assert "XID_ERRORS" in md1


# ---------------------------------------------------------------------------
# (e) CLI `--check-gates` Exit Codes (`0` pass / `1` rejected)
# ---------------------------------------------------------------------------

def test_cli_single_arm_check_gates_pass_and_reject(tmp_path: Path):
    sweeps_p = tmp_path / "sweeps.json"
    vision_p = tmp_path / "vision.json"
    kl_p = tmp_path / "kl.json"
    cd_p = tmp_path / "cold_drop.json"
    prom_ok_p = tmp_path / "prom_ok.txt"
    prom_bad_p = tmp_path / "prom_bad.txt"
    out_md = tmp_path / "leaderboard.md"
    out_json = tmp_path / "leaderboard.json"

    sweeps_p.write_text(json.dumps(_make_clean_sweeps_ada()), encoding="utf-8")
    vision_p.write_text(json.dumps(_make_clean_vision_receipt()), encoding="utf-8")
    kl_p.write_text(json.dumps(_make_native_kl_receipt()), encoding="utf-8")
    cd_p.write_text(json.dumps(_make_native_cold_drop_receipt()), encoding="utf-8")
    prom_ok_p.write_text(_make_clean_prometheus_text(), encoding="utf-8")
    prom_bad_p.write_text(_make_clean_prometheus_text(prot_vram_temp=78.5), encoding="utf-8")

    rc_pass = pl.main(
        [
            "--arm-id", "cand_ok",
            "--profile", "sm_89",
            "--sweeps-json", str(sweeps_p),
            "--vision-json", str(vision_p),
            "--kl-json", str(kl_p),
            "--cold-drop-json", str(cd_p),
            "--prometheus-file", str(prom_ok_p),
            "--protected-gpu", SYNTH_BDF_1,
            "--baseline-remap", f"{SYNTH_BDF_1}=28",
            "--date", "2026-12-25",
            "--out-md", str(out_md),
            "--out-json", str(out_json),
            "--check-gates",
        ]
    )
    assert rc_pass == 0
    assert out_md.is_file()
    assert out_json.is_file()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["summary"]["all_gates_passed"] is True
    assert saved["summary"]["pareto_frontier_ids"] == ["cand_ok"]

    rc_fail = pl.main(
        [
            "--arm-id", "cand_hot",
            "--profile", "sm_89",
            "--sweeps-json", str(sweeps_p),
            "--kl-json", str(kl_p),
            "--cold-drop-json", str(cd_p),
            "--prometheus-file", str(prom_bad_p),
            "--protected-gpu", SYNTH_BDF_1,
            "--baseline-remap", f"{SYNTH_BDF_1}=28",
            "--date", "2026-12-25",
            "--check-gates",
        ]
    )
    assert rc_fail == 1


def test_cli_manifest_mode_and_candidate_exit_codes(tmp_path: Path):
    manifest_p = tmp_path / "manifest.json"
    out_json = tmp_path / "multi.json"
    manifest = {
        "title": "Continuous Fleet Manifest",
        "date": "2026-12-25",
        "protected_gpus": [SYNTH_BDF_1],
        "baseline_remaps": {SYNTH_BDF_1: 28},
        "arms": [
            {
                "arm_id": "ada_pass",
                "profile": "sm_89",
                "sweeps": _make_clean_sweeps_ada(),
                "kl": _make_native_kl_receipt(),
                "cold_drop": _make_native_cold_drop_receipt(),
                "prometheus_text": _make_clean_prometheus_text(),
            },
            {
                "arm_id": "ampere_pass",
                "profile": "sm_86",
                "sweeps": _make_clean_sweeps_ampere(),
                "kl": _make_native_kl_receipt(),
                "cold_drop": _make_native_cold_drop_receipt(),
                "sentinel": {
                    "vm_swap_kb": 0,
                    "gpus": [
                        {"pci_bdf": SYNTH_BDF_0, "T_vram": 52.0, "T_core": 48.0, "power_watts": 286.0, "free_vram_mib": 2800.0, "xid_count": 0, "aer_uncorrectable": 0}
                    ],
                },
            },
            {
                "arm_id": "bad_xid",
                "profile": "sm_89",
                "sweeps": {"SUSTAINED_24": 3000.0},
                "kl": _make_native_kl_receipt(),
                "cold_drop": _make_native_cold_drop_receipt(),
                "prometheus_text": _make_clean_prometheus_text(xids=1),
            },
        ],
    }
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")

    # Strict all-arms gate fails because bad_xid is REJECTED
    assert pl.main(["--manifest", str(manifest_p), "--out-json", str(out_json), "--check-gates"]) == 1
    # Candidate-scoped gate passes for ada_pass and fails for bad_xid
    assert pl.main(["--manifest", str(manifest_p), "--check-gates", "--candidate", "ada_pass"]) == 0
    assert pl.main(["--manifest", str(manifest_p), "--check-gates", "--candidate", "ampere_pass"]) == 0
    assert pl.main(["--manifest", str(manifest_p), "--check-gates", "--candidate", "bad_xid"]) == 1
    assert pl.main(["--manifest", str(manifest_p), "--check-gates", "--candidate", "nonexistent"]) == 1
    # Allowing rejected peers passes when Pareto frontier is non-empty
    assert pl.main(["--manifest", str(manifest_p), "--check-gates", "--allow-rejected-peers"]) == 0

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["summary"]["passed_arms"] == 2
    assert data["summary"]["rejected_arms"] == 1
    assert "bad_xid" not in data["summary"]["pareto_frontier_ids"]


def test_public_boundary_purity_zero_leaks():
    """Verify zero hardcoded RFC1918 LAN IPs, OS user paths, or internal wave/lesson identifiers."""
    forbidden = re.compile(
        r"(192\.168\.|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.|"
        r"[A-Za-z]:\\Users\\|/home/[a-zA-Z0-9._-]+/|"
        r"\bWS-\d+\b|\bL\d{3}\b)",
        re.IGNORECASE,
    )
    for fname in ("pareto_leaderboard.py", "test_pareto_leaderboard.py"):
        src = (TOOLS_AGX_DIR / fname).read_text(encoding="utf-8")
        if fname == "test_pareto_leaderboard.py":
            src = src.split("def test_public_boundary_purity_zero_leaks")[0]
        assert forbidden.search(src) is None, f"Public boundary violation in {fname}"
