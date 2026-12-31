#!/usr/bin/env python3
"""Cross-JSON consistency validator for Strata-AGX public benchmark receipts.

Verifies that all committed JSON receipts under `docs/results/2026-12-30/`
are mutually consistent on sampling parameters, verbosity-gate verdicts,
Inspect9 vs Inspect10 arithmetic, BFCL saturation labeling, L2 host-RAM
resume provenance, NVML sub-1s tok/J nulling, KL scope separation,
Terminal-Bench timeout/selection disclosures, 2x3090 stock flags, and
optional SHA256SUMS integrity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = ROOT / "docs" / "results" / "2026-12-30"


def _round_half_up(v: float, ndigits: int = 2) -> float:
    scale = 10 ** ndigits
    return math.floor(v * scale + 0.5) / scale if v >= 0 else -math.floor(-v * scale + 0.5) / scale


def _lf_sha256(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _check_inspect9_block(label: str, tasks: dict[str, Any], i9: dict[str, Any] | None, errors: list[str]) -> None:
    if not isinstance(i9, dict):
        errors.append(f"{label}: missing inspect9_excl_saturated_bfcl block")
        return
    bfcl = tasks.get("inspect_bfcl_multiturn_fast") or {}
    if bfcl.get("display_label") != "BFCL Schema Check (1-turn, saturated)":
        errors.append(f"{label}: inspect_bfcl_multiturn_fast display_label must be 'BFCL Schema Check (1-turn, saturated)'")
    t9 = {k: v for k, v in tasks.items() if k != "inspect_bfcl_multiturn_fast"}
    if len(t9) != 9:
        errors.append(f"{label}: expected 9 non-BFCL tasks, found {len(t9)}")
        return
    n9 = sum(int(v["total_samples"]) for v in t9.values())
    c9 = sum(int(v["correct_samples"]) for v in t9.values())
    macro9_pct = _round_half_up(sum(float(v["accuracy"]) for v in t9.values()) / 9.0 * 100.0, 2)
    micro9_pct = _round_half_up(c9 / n9 * 100.0, 2)
    if i9.get("samples_total") != n9:
        errors.append(f"{label}: inspect9 samples_total={i9.get('samples_total')} != {n9}")
    if i9.get("micro_solved") != c9:
        errors.append(f"{label}: inspect9 micro_solved={i9.get('micro_solved')} != {c9}")
    if i9.get("micro_accuracy_pct") != micro9_pct:
        errors.append(f"{label}: inspect9 micro_accuracy_pct={i9.get('micro_accuracy_pct')} != {micro9_pct}")
    if i9.get("macro_accuracy_pct") != macro9_pct:
        errors.append(f"{label}: inspect9 macro_accuracy_pct={i9.get('macro_accuracy_pct')} != {macro9_pct}")


def validate_results_dir(results_dir: Path, *, check_sha: bool = False) -> list[str]:
    errors: list[str] = []
    required_files = (
        "ablation_nolora_mtp_summary.json",
        "agentic_ttft_scenarios.json",
        "community_scaling_summary.json",
        "dual_rig_showcase_summary.json",
        "inspect10_paired_summary.json",
        "showcase_campaign_receipt.json",
        "terminal_bench_summary.json",
    )
    loaded: dict[str, dict[str, Any]] = {}
    raw_texts: dict[str, str] = {}
    for fname in required_files:
        fp = results_dir / fname
        if not fp.is_file():
            errors.append(f"missing required result file: {fp}")
            continue
        txt = fp.read_text(encoding="utf-8")
        raw_texts[fname] = txt
        try:
            loaded[fname] = json.loads(txt)
        except json.JSONDecodeError as exc:
            errors.append(f"{fname}: invalid JSON: {exc}")
    if errors:
        return errors

    ab = loaded["ablation_nolora_mtp_summary.json"]
    at = loaded["agentic_ttft_scenarios.json"]
    cs = loaded["community_scaling_summary.json"]
    dr = loaded["dual_rig_showcase_summary.json"]
    i10 = loaded["inspect10_paired_summary.json"]
    rc = loaded["showcase_campaign_receipt.json"]
    tb = loaded["terminal_bench_summary.json"]

    # 1. Ablation <-> Inspect10 alignment
    if ab.get("sampling_config", {}).get("temperature") != i10.get("sampling_config", {}).get("temperature"):
        errors.append(
            f"sampling temperature mismatch: ablation={ab.get('sampling_config', {}).get('temperature')} "
            f"vs inspect10={i10.get('sampling_config', {}).get('temperature')}"
        )
    if ab.get("sampling_config", {}).get("temperature") != 0.0:
        errors.append(f"ablation sampling_config.temperature must be 0.0, got {ab.get('sampling_config', {}).get('temperature')}")
    if ab.get("sampling_config", {}).get("seed") != 42:
        errors.append(f"ablation sampling_config.seed must be 42, got {ab.get('sampling_config', {}).get('seed')}")
    if ab.get("ple_io") != "anon":
        errors.append(f"ablation ple_io must be 'anon', got {ab.get('ple_io')!r}")
    if "non-INT8/FP8" in raw_texts["ablation_nolora_mtp_summary.json"]:
        errors.append("ablation_nolora_mtp_summary.json still contains false 'non-INT8/FP8' claim")

    ab_r1_v = ab["rows"]["upstream_v0242_nolora"]["inspect10"].get("verbosity_gate_verdict")
    i10_v4_v = i10["arms"]["vanilla_4x4090"]["verbosity_gate"].get("verdict")
    if ab_r1_v != "NOT_APPLICABLE_NON_LORA_BASELINE" or ab_r1_v != i10_v4_v:
        errors.append(
            f"Row 1 vanilla verbosity_gate_verdict mismatch: ablation={ab_r1_v!r} vs inspect10={i10_v4_v!r}"
        )

    ab_r4_macro_pp = ab["factorized_deltas"]["row4_vs_row1_agx_prod_vs_upstream_nolora"].get("inspect10_macro_pp")
    i10_macro_pp = i10["paired_deltas_4x4090_agx_vs_vanilla"].get("mean_accuracy_delta_pp")
    if ab_r4_macro_pp != i10_macro_pp:
        errors.append(f"4x4090 Inspect10 macro delta mismatch: ablation={ab_r4_macro_pp} vs inspect10={i10_macro_pp}")

    # 2. BFCL saturation & Inspect9 verification across Inspect10 + Ablation
    for ak, arm in i10["arms"].items():
        _check_inspect9_block(f"inspect10.arms.{ak}", arm["tasks"], arm.get("inspect9_excl_saturated_bfcl"), errors)
    for rk in ("upstream_v0242_nolora", "agx_nolora_batch_mtp_1", "agx_prod_lora_l3_nvme_offload"):
        ins = ab["rows"][rk]["inspect10"]
        _check_inspect9_block(f"ablation.rows.{rk}", ins["tasks"], ins.get("inspect9_excl_saturated_bfcl"), errors)

    # 3. Inspect10 run_2_rerun & offline fixed-scorer audit addendum
    if "run_2_tiebreak" in raw_texts["inspect10_paired_summary.json"]:
        errors.append("inspect10_paired_summary.json still references 'run_2_tiebreak' (must be 'run_2_rerun')")
    run_labels = [r.get("run_label") for r in i10.get("agx_4x4090_sampling_runs", [])]
    if "run_2_rerun" not in run_labels:
        errors.append(f"inspect10_paired_summary.json missing 'run_2_rerun' in agx_4x4090_sampling_runs: {run_labels}")
    addendum = i10.get("offline_fixed_scorer_audit_addendum")
    if not isinstance(addendum, dict) or not addendum.get("raw_historical_scores_preserved"):
        errors.append("inspect10_paired_summary.json missing offline_fixed_scorer_audit_addendum with raw_historical_scores_preserved=true")

    # 4. Agentic TTFT scenarios: Parked L2 Host-RAM, Warm n=33, VIS12 audit, companion STRATA_Q8_PACKED=1 arm provenance
    sc_by_id = {s["id"]: s for s in at.get("scenarios", [])}
    park = sc_by_id.get("parked_l3_resume") or {}
    if "L2 Host-RAM" not in str(park.get("label", "")):
        errors.append(f"agentic_ttft parked_l3_resume label must indicate L2 Host-RAM, got {park.get('label')!r}")
    if park.get("n") != 2:
        errors.append(f"agentic_ttft parked_l3_resume n must be 2 (per tier), got {park.get('n')!r}")
    audit = park.get("storage_tier_audit") or {}
    if audit.get("spilled_to_ssd") != 0 or audit.get("restored_from_ssd") != 0:
        errors.append(f"agentic_ttft parked_l3_resume storage_tier_audit must record spilled_to_ssd=0 and restored_from_ssd=0")

    warm = sc_by_id.get("warm_prefix_multiturn") or {}
    if warm.get("n") != 33 or warm.get("sessions") != 9:
        errors.append(f"agentic_ttft warm_prefix_multiturn must record n=33, sessions=9; got n={warm.get('n')}, sessions={warm.get('sessions')}")

    for prov_id in ("cold_repo_ingest", "warm_prefix_multiturn", "concurrent_toolcall_mixed"):
        prov = str((sc_by_id.get(prov_id) or {}).get("arm_provenance", ""))
        if "STRATA_Q8_PACKED=1" not in prov:
            errors.append(f"agentic_ttft {prov_id} missing STRATA_Q8_PACKED=1 arm_provenance")

    vis = sc_by_id.get("vision_fhd_screenshot_agent") or {}
    if vis.get("tools_schema_passed") is not False or "max_tokens=128" not in str(vis.get("pass_audit_note", "")):
        errors.append("agentic_ttft vision_fhd_screenshot_agent missing tools_schema_passed=false or max_tokens=128 pass_audit_note")
    if "issuing structured action tool calls" in raw_texts["agentic_ttft_scenarios.json"]:
        errors.append("agentic_ttft_scenarios.json still contains false 'issuing structured action tool calls' claim")

    # 5. Community scaling vs Dual-rig NVML sub-1s tok/J nulling + mixed cohort disclosure
    if not cs.get("cohort_disclosure"):
        errors.append("community_scaling_summary.json missing cohort_disclosure")
    for arm_k in ("strata_agx", "vanilla_upstream"):
        cs_pf = cs["points"]["4x-rtx4090-sm89"][arm_k]["prefill_ladder"]
        for tier_k in ("8192", "16384"):
            if cs_pf[tier_k].get("tok_per_j_med") is not None:
                errors.append(f"community_scaling 4x4090 {arm_k} {tier_k} tok_per_j_med must be null (sub-1s NVML lag)")
    dr_pf = dr["rigs"]["4x-rtx4090-sm89"]["paired_prefill"]
    for tier_k in ("8192", "16384"):
        if dr_pf[tier_k].get("agx_tok_per_j_med") is not None or dr_pf[tier_k].get("vanilla_tok_per_j_med") is not None:
            errors.append(f"dual_rig_showcase 4x4090 {tier_k} tok_per_j_med must be null (sub-1s NVML lag)")

    # 6. Terminal-Bench caffe-cifar-10 2400s timeout + A-F selection disclosure
    if "1200s" in raw_texts["terminal_bench_summary.json"]:
        errors.append("terminal_bench_summary.json still contains stale '1200s' caffe-cifar-10 timeout")
    if not tb.get("task_selection_disclosure"):
        errors.append("terminal_bench_summary.json missing task_selection_disclosure")

    # 7. Dual-rig & Campaign Receipt: companion_summaries, 46 stock flags, mixed-commit, ladders_nvml, KL scope
    ab_rel = "docs/results/2026-12-30/ablation_nolora_mtp_summary.json"
    if ab_rel not in (rc.get("companion_summaries") or []):
        errors.append("showcase_campaign_receipt.json companion_summaries missing ablation_nolora_mtp_summary.json")
    if ab_rel not in (dr.get("companion_summaries") or []):
        errors.append("dual_rig_showcase_summary.json companion_summaries missing ablation_nolora_mtp_summary.json")
    if (results_dir / "swarm_token_census.json").exists():
        errors.append("swarm_token_census.json must remain excluded from public docs/results/2026-12-30/")
    for fn_chk, obj_chk in (("showcase_campaign_receipt.json", rc), ("dual_rig_showcase_summary.json", dr)):
        if any("swarm_token_census" in str(x) for x in (obj_chk.get("companion_summaries") or [])):
            errors.append(f"{fn_chk} companion_summaries must not reference swarm_token_census.json")

    ada_dr = dr["rigs"]["4x-rtx4090-sm89"]
    if "nvml_overall" in ada_dr or "ladders_nvml" not in ada_dr:
        errors.append("dual_rig_showcase 4x4090 must use 'ladders_nvml' instead of ambiguous 'nvml_overall'")
    if "kl_agx_nolora_vs_upstream_v0242" not in ada_dr:
        errors.append("dual_rig_showcase 4x4090 missing kl_agx_nolora_vs_upstream_v0242 disambiguation")
    if "kl_agx_nolora_vs_upstream_v0242" not in (rc.get("quality_gates") or {}):
        errors.append("showcase_campaign_receipt quality_gates missing kl_agx_nolora_vs_upstream_v0242 disambiguation")

    if not dr.get("builds", {}).get("mixed_commit_serving_disclosure"):
        errors.append("dual_rig_showcase_summary.json missing mixed_commit_serving_disclosure")
    if not rc.get("provenance", {}).get("mixed_commit_serving_disclosure"):
        errors.append("showcase_campaign_receipt.json missing mixed_commit_serving_disclosure")

    dr_flags46 = (dr["rigs"]["2x-rtx3090-sm86"].get("vanilla_stock_flags_46") or {}).get("flags_enabled") or {}
    rc_flags46 = (rc["arms"]["vanilla_upstream"].get("vanilla_2x3090_stock_flags_46") or {}).get("flags_enabled") or {}
    if len(dr_flags46) != 46 or dr_flags46 != rc_flags46:
        errors.append(
            f"vanilla_2x3090 46 stock flags mismatch: dual_rig={len(dr_flags46)} vs receipt={len(rc_flags46)}"
        )

    # Verify exported sanitized benchmarked configs exist & carry zero dead answer_room_reserve_frac
    cfg_dir = results_dir / "configs"
    for cfg_name in (
        "agx_4x4090_daily_prod.json",
        "vanilla_4x4090_baseline_high_bg4.json",
        "agx_2x3090_daily_prod.json",
        "vanilla_2x3090_bg2_pmtp0.json",
    ):
        cp = cfg_dir / cfg_name
        if not cp.is_file():
            errors.append(f"missing exported sanitized benchmarked config: {cp}")
        else:
            cobj = json.loads(cp.read_text(encoding="utf-8"))
            if "answer_room_reserve_frac" in cobj:
                errors.append(f"{cp}: must not contain dead key answer_room_reserve_frac")

    if check_sha:
        sha_path = results_dir / "SHA256SUMS"
        if not sha_path.is_file():
            errors.append(f"missing SHA256SUMS: {sha_path}")
        else:
            for line in sha_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 2:
                    errors.append(f"malformed SHA256SUMS line: {line!r}")
                    continue
                expected_hash, rel_name = parts
                target = results_dir / rel_name
                if not target.is_file():
                    errors.append(f"SHA256SUMS references missing file: {rel_name}")
                    continue
                actual_hash = _lf_sha256(target)
                if actual_hash != expected_hash:
                    errors.append(f"SHA256 mismatch for {rel_name}: expected {expected_hash}, got {actual_hash}")

        repo_root = results_dir.resolve().parents[2] if len(results_dir.resolve().parents) >= 3 else ROOT
        manifest_path = repo_root / "docs" / "assets" / "showcase_manifest.json"
        if not manifest_path.is_file():
            manifest_path = ROOT / "docs" / "assets" / "showcase_manifest.json"
        if not manifest_path.is_file():
            errors.append(f"missing showcase_manifest.json: {manifest_path}")
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            src_shas = manifest.get("source_sha256s") or {}
            if not isinstance(src_shas, dict) or not src_shas:
                errors.append(f"{manifest_path}: missing or empty source_sha256s")
            else:
                for rel_src, expected_hash in src_shas.items():
                    target = repo_root / rel_src
                    if not target.is_file():
                        target = results_dir / Path(rel_src).name
                    if not target.is_file():
                        errors.append(f"showcase_manifest source_sha256s references missing file: {rel_src}")
                        continue
                    actual_hash = _lf_sha256(target)
                    if actual_hash != expected_hash:
                        errors.append(
                            f"showcase_manifest SHA256 mismatch for {rel_src}: expected {expected_hash}, got {actual_hash}"
                        )

    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate cross-JSON consistency across Strata-AGX benchmark receipts.")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Path to results directory.")
    ap.add_argument("--check-sha", action="store_true", help="Also verify SHA256SUMS against LF-normalized file contents.")
    args = ap.parse_args(argv)

    errs = validate_results_dir(args.results_dir, check_sha=args.check_sha)
    if errs:
        for e in errs:
            print(f"[results-consistency] FAIL: {e}", file=sys.stderr)
        print(f"[results-consistency] FAIL ({len(errs)} violation(s))", file=sys.stderr)
        return 1
    print(f"[results-consistency] PASS (0 violations in {args.results_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
