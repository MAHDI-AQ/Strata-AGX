#!/usr/bin/env python3
"""Unified Strata-AGX Tier 0–4 Evaluation Orchestrator (`run_tier.py --tier {0,1,2,3,4}`).

Routes each qualification tier cleanly while enforcing:
- Gateway-Only Traffic Law (`:18443/v1` or `:10150/v1`; raw `:8096` permanently banned).
- PERMANENT MODEL BAN (zero Anthropic/Claude models).
- Offline Dataset Pin Law (`datasets/manifest.lock.json`, hard-fail on missing cache).
- Wires all 8 pinned datasets into Inspect AI `@task`s (`--track vision` appends `agx_vision_track_task`
  without dropping Tier 2/3 text suites) + Caddy internal CA TLS cert mounting.
- Standardized `agx-eval-receipt/v1` output across all tiers (`0, 1, 2, 3, 4`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.eval_harness.agx_endurance_soak import generate_endurance_schedule
from benchmarks.eval_harness.dataset_loader import (
    MANIFEST_LOCK_PATH,
    assert_no_banned_model_identifier,
    load_manifest_lock,
    resolve_pinned_dataset_dir,
)
from benchmarks.eval_harness.harbor_runner import build_harbor_docker_command
from benchmarks.eval_harness.inspect_tasks import build_inspect_docker_command
from benchmarks.serving_eval.agx_stateful_goodput_sweep import (
    WORKLOAD_PROFILES,
    build_receipt_v1,
    validate_gateway_base_url,
)

TIER_SPECIFICATIONS: dict[int, dict[str, Any]] = {
    0: {
        "name": "tier0_offline_cpu_cuda_gates",
        "description": "CTest -L tier0, sm_89 per-template spill guard, compute-sanitizer 4-tool matrix, Hypothesis state machine",
        "required_datasets": (),
        "requires_gateway": False,
    },
    1: {
        "name": "tier1_serving_contract_fairness_suite_a",
        "description": "Live gateway 3-endpoint contract gate, 8-slot scheduler fairness, Suite A++, W4 Goodput knee",
        "required_datasets": (),
        "requires_gateway": True,
    },
    2: {
        "name": "tier2_paired_agentic_and_mrcr_scorecard",
        "description": "5-metric zero-LLM-judge paired Inspect AI + Harbor scorecard (openai/mrcr, humanevalplus, bfcl, livebench)",
        "required_datasets": ("openai/mrcr", "evalplus/humanevalplus", "gorilla-llm/bfcl", "livebench/reasoning"),
        "requires_gateway": True,
    },
    3: {
        "name": "tier3_deep_480k_and_multimodal_audit",
        "description": "Deep 20k-480k openai/mrcr + NoLiMa + LoCoDiff-bench + RULER + optional --track vision (MMMU)",
        "required_datasets": ("openai/mrcr", "nvidia/ruler", "adobe-research/nolima", "abanteai/locodiff-bench"),
        "requires_gateway": True,
    },
    4: {
        "name": "tier4_endurance_6h_soak",
        "description": "6-hour (72 stationary 5-min bins) W4 30-session NVMe rotation endurance soak + 3x post-soak smokes",
        "required_datasets": (),
        "requires_gateway": True,
    },
}


def build_tier_execution_plan(
    *,
    tier: int,
    base_url: str,
    model: str,
    track: str = "text",
    cache_dir: Path | None = None,
    work_dir: Path = Path("artifacts/eval_tier"),
    ca_cert_path: Path | None = None,
    verify_cache: bool = True,
    soak_hours: float = 6.0,
    soak_qps: float = 0.35,
) -> dict[str, Any]:
    """Validate gateway, model ban, and offline dataset pins, returning exact execution plan."""
    if tier not in TIER_SPECIFICATIONS:
        raise ValueError(f"Unsupported tier {tier!r}; must be in {{0, 1, 2, 3, 4}}")
    if track not in ("text", "vision"):
        raise ValueError(f"Unsupported track {track!r}; must be 'text' or 'vision'")

    clean_model = assert_no_banned_model_identifier(model)
    spec = TIER_SPECIFICATIONS[tier]
    clean_url = validate_gateway_base_url(base_url) if spec["requires_gateway"] else base_url

    manifest = load_manifest_lock(MANIFEST_LOCK_PATH)
    req_datasets = list(spec["required_datasets"])
    if track == "vision" and tier in (2, 3):
        req_datasets.append("mmmu/vision")

    resolved_cache = cache_dir or Path(os.environ.get("AGX_DATASET_CACHE_DIR", "~/.cache/strata-eval")).expanduser()
    verified_pins: dict[str, str] = {}
    if verify_cache and req_datasets:
        for ds_key in req_datasets:
            ds_dir, entry = resolve_pinned_dataset_dir(ds_key, cache_root=resolved_cache)
            verified_pins[ds_key] = f"{entry['source_type']}:{entry['repo_id']}@{entry['revision']} ({ds_dir})"

    commands: list[list[str]] = []
    if tier == 2:
        tier2_tasks = [
            ("agx_tier2_mrcr_task", "inspect_mrcr"),
            ("agx_tier2_coding_and_schema_task", "inspect_coding"),
            ("agx_tier2_bfcl_schema_task", "inspect_bfcl"),
            ("agx_tier2_livebench_reasoning_task", "inspect_livebench"),
        ]
        if track == "vision":
            tier2_tasks.append(("agx_vision_track_task", "inspect_vision"))
        for task_fn, subdir in tier2_tasks:
            commands.append(
                build_inspect_docker_command(
                    task_target=f"terminal/benchmarks/eval_harness/inspect_tasks.py@{task_fn}",
                    base_url=clean_url,
                    model=clean_model,
                    cache_dir=resolved_cache,
                    log_dir=work_dir / subdir,
                    ca_cert_path=ca_cert_path,
                )
            )
        commands.append(
            build_harbor_docker_command(
                dataset_or_path="terminal-bench-core==0.1.1",
                base_url=clean_url,
                model=clean_model,
                jobs_dir=work_dir / "harbor_jobs",
                ca_cert_path=ca_cert_path,
            )
        )
    elif tier == 3:
        tier3_tasks = [
            ("agx_tier2_mrcr_task", "inspect_tier3_mrcr"),
            ("agx_tier3_deep_audit_task", "inspect_tier3_nolima"),
            ("agx_tier3_ruler_task", "inspect_tier3_ruler"),
            ("agx_tier3_locodiff_task", "inspect_tier3_locodiff"),
        ]
        if track == "vision":
            tier3_tasks.append(("agx_vision_track_task", "inspect_tier3_vision"))
        for task_fn, subdir in tier3_tasks:
            commands.append(
                build_inspect_docker_command(
                    task_target=f"terminal/benchmarks/eval_harness/inspect_tasks.py@{task_fn}",
                    base_url=clean_url,
                    model=clean_model,
                    cache_dir=resolved_cache,
                    log_dir=work_dir / subdir,
                    ca_cert_path=ca_cert_path,
                )
            )
    elif tier == 4:
        n_bins, sched = generate_endurance_schedule(soak_qps, hours=soak_hours)
        verified_pins["soak_schedule"] = f"{n_bins}_bins_{len(sched)}_requests"

    return {
        "tier": tier,
        "tier_name": spec["name"],
        "track": track,
        "gateway_base_url": clean_url,
        "model": clean_model,
        "manifest_schema": manifest["schema_version"],
        "required_datasets": req_datasets,
        "verified_pins": verified_pins,
        "commands": commands,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata-AGX Unified Tier 0-4 Evaluation Orchestrator")
    ap.add_argument("--tier", type=int, choices=(0, 1, 2, 3, 4), required=True)
    ap.add_argument("--track", choices=("text", "vision"), default="text")
    ap.add_argument("--mode", choices=("plan",), default="plan")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="default")
    ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--ca-cert", type=Path, help="Optional Caddy internal CA cert for :18443 TLS verification")
    ap.add_argument("--no-verify-cache", action="store_true", help="Allow dry planning before cache hydration")
    ap.add_argument("--work-dir", type=Path, default=Path("artifacts/eval_tier"))
    ap.add_argument("--soak-hours", type=float, default=6.0)
    ap.add_argument("--soak-qps", type=float, default=0.35)
    ap.add_argument("--git-sha", default="0000000")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)

    plan = build_tier_execution_plan(
        tier=args.tier,
        base_url=args.base_url,
        model=args.model,
        track=args.track,
        cache_dir=args.cache_dir,
        work_dir=args.work_dir,
        ca_cert_path=args.ca_cert,
        verify_cache=not args.no_verify_cache,
        soak_hours=args.soak_hours,
        soak_qps=args.soak_qps,
    )
    receipt = build_receipt_v1(
        git_sha=args.git_sha,
        binary_sha256="off_box_http",
        config_sha256="off_box_http",
        hardware_coord="4x_rtx4090_gpustack_gateway",
        regime={
            "concurrency": WORKLOAD_PROFILES["W4"].session_pool_size if args.tier == 4 else 8,
            "prompt_len": 480000 if args.tier == 3 else 400000,
            "ignore_eos": False,
            "temp": 0.0,
            "seed": 42,
            "flags_active": [f"tier={args.tier}", f"track={args.track}"],
        },
        metrics=plan,
        statistical_tests={},
        hardware_safety={"new_xids": 0, "min_vram_free_mib": 600, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0},
        verdict="CALIBRATION",
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
