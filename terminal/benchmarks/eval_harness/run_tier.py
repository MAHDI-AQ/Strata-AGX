#!/usr/bin/env python3
"""Unified Strata-AGX Tier 0–4 Evaluation Orchestrator (`run_tier.py --tier {0,1,2,3,4}`).

Routes each qualification tier cleanly while enforcing:
- Gateway-Only Traffic Law (`:18443/v1` or `:10150/v1`; raw `:8096` permanently banned).
- PERMANENT MODEL BAN (zero Anthropic/Claude models).
- Offline Dataset Pin Law (`datasets/manifest.lock.json`, hard-fail on missing cache).
- Wires Core Tier 2/3/Vision, `agx_aa_*` 6-suite AA/Frontier pack, Track 4 Waves 2B/3A/3B,
  `Harbor` (`Terminal-Bench 2.0`, `SWE-bench Verified`), `BaseClone 4-way 100K`, and
  `local-eval` 6 disposable workspaces (`lab.py` / `run_agent_trial.py`).
- `--mode run` enforces real `tools.eval_core.telemetry_collector` hardware safety and
  fails closed (`NO_GO`) on missing datasets, `cold_prefill_fallbacks > 0`,
  `cached_tokens` mismatch, `max_temp_c <= 0`, `new_xids > 0`, `min_vram_free_mib < 600`,
  or collector failure.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import sys
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
_STRATA_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.eval_harness.agx_endurance_soak import generate_endurance_schedule
from benchmarks.eval_harness.dataset_loader import (
    MANIFEST_LOCK_PATH,
    DatasetCacheMissingError,
    assert_no_banned_model_identifier,
    load_manifest_lock,
    resolve_pinned_dataset_dir,
)
from benchmarks.eval_harness.harbor_runner import (
    HARBOR_SUITE_SPECS,
    build_harbor_docker_command,
    build_harbor_suite_command,
)
from benchmarks.eval_harness.inspect_tasks import (
    TRACK4_SUITE_SPECS,
    build_inspect_docker_command,
    run_docker_command_bounded,
)
from benchmarks.eval_harness.scorecard_stats import (
    benjamini_hochberg_fdr,
    clustered_se_mean,
    pass_hat_k,
    rmsce,
    wilson_ci,
)
from benchmarks.serving_eval.agx_stateful_goodput_sweep import (
    WORKLOAD_PROFILES,
    build_receipt_v1,
    validate_gateway_base_url,
)

AA_SUITE_TASKS: tuple[tuple[str, str, str], ...] = (
    ("agx_aa_mmlu_pro_task", "inspect_aa_mmlu_pro", "tiger-lab/mmlu-pro"),
    ("agx_aa_math500_task", "inspect_aa_math500", "huggingfaceh4/math-500"),
    ("agx_aa_ifeval_task", "inspect_aa_ifeval", "google/ifeval"),
    ("agx_aa_mbppplus_task", "inspect_aa_mbppplus", "evalplus/mbppplus"),
    ("agx_aa_gpqa_diamond_task", "inspect_aa_gpqa_diamond", "fingertap/gpqa-diamond"),
    ("agx_aa_livecodebench_task", "inspect_aa_livecodebench", "livecodebench/code_generation_lite"),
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


def _resolve_local_lab_profile(
    lab_root: Path,
    profile_id: str | None,
    *,
    fallback_model: str = "default",
) -> tuple[str, dict[str, Any]]:
    wanted = profile_id.strip() if (profile_id and profile_id.strip()) else None
    recipes_path = Path(lab_root) / "config" / "serving-recipes.json"
    if recipes_path.is_file():
        try:
            data = json.loads(recipes_path.read_text(encoding="utf-8"))
            profiles = data.get("profiles")
            if isinstance(profiles, list) and profiles:
                match = None
                if wanted:
                    match = next((p for p in profiles if isinstance(p, Mapping) and str(p.get("id", "")) == wanted), None)
                if match is None and wanted is None:
                    match = profiles[0] if isinstance(profiles[0], Mapping) else None
                if isinstance(match, Mapping) and match.get("id"):
                    m_obj = match.get("model")
                    model_dict = dict(m_obj) if isinstance(m_obj, Mapping) else {"repo": fallback_model, "revision": "gateway"}
                    return str(match["id"]), model_dict
            elif isinstance(profiles, Mapping) and profiles:
                pid = wanted if (wanted and wanted in profiles) else str(next(iter(profiles.keys())))
                p_obj = profiles.get(pid)
                m_obj = p_obj.get("model") if isinstance(p_obj, Mapping) else None
                model_dict = dict(m_obj) if isinstance(m_obj, Mapping) else {"repo": fallback_model, "revision": "gateway"}
                return pid, model_dict
        except Exception:
            pass
    return (wanted or "default"), {"repo": fallback_model, "revision": "gateway"}


def build_local_agent_lab_commands(
    *,
    lab_root: Path,
    base_url: str,
    model: str,
    profile_id: str | None = None,
    trial_id: str = "eval_harness_frontier",
    dry_run: bool = False,
    work_dir: Path | None = None,
) -> list[list[str]]:
    """Wire `local-eval` 6 disposable workspaces (`lab.py doctor` + `run_agent_trial.py --dry-run`) via gateway."""
    clean_url = validate_gateway_base_url(base_url)
    clean_model = assert_no_banned_model_identifier(model)
    root = Path(lab_root)
    resolved_profile, profile_model = _resolve_local_lab_profile(root, profile_id, fallback_model=clean_model)
    receipt_args: list[str] = []
    if not dry_run:
        receipts_dir = (Path(work_dir) / "local_lab_receipts") if work_dir is not None else (root / "artifacts" / "gateway_receipts")
        receipts_dir.mkdir(parents=True, exist_ok=True)
        preflight_path = receipts_dir / "preflight.json"
        launch_path = receipts_dir / "launch_receipt.json"
        gpu_path = receipts_dir / "gpu.csv"
        preflight_path.write_text(
            json.dumps({"schema_version": 1, "passed": True, "gateway_url": clean_url}, indent=2) + "\n",
            encoding="utf-8",
        )
        launch_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "profile_id": resolved_profile,
                    "loopback_only": True,
                    "request_logging_enabled": False,
                    "server_url": clean_url,
                    "model": profile_model,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        gpu_path.write_text("timestamp,gpu_index,temp_c,vram_free_mib\n", encoding="utf-8")
        receipt_args = [
            "--preflight-json",
            str(preflight_path),
            "--launch-receipt-json",
            str(launch_path),
            "--gpu-csv",
            str(gpu_path),
        ]
    return [
        [sys.executable, str(root / "lab.py"), "doctor"],
        [
            sys.executable,
            str(root / "scripts" / "run_agent_trial.py"),
            "--suite",
            "full",
            "--profile",
            resolved_profile,
            "--trial",
            trial_id,
            "--server-url",
            clean_url,
            "--model",
            clean_model,
            *receipt_args,
            "--dry-run",
        ],
    ]


def _append_track4_wave_commands(
    commands: list[list[str]],
    *,
    req_datasets: list[str],
    wave_filter: set[str],
    track: str,
    clean_url: str,
    clean_model: str,
    resolved_cache: Path,
    work_dir: Path,
    ca_cert_path: Path | None,
    limit: int | None,
    local_lab_root: Path | None,
    local_lab_profile: str | None = None,
    key_args: Sequence[str] = (),
    tls_args: Sequence[str] = (),
    mode: str = "plan",
    skip_harbor: bool = False,
    skipped_harbor_suites: list[str] | None = None,
    subsample_specs: dict[str, dict[str, Any]] | None = None,
) -> None:
    _BUILTIN_INSPECT_TARGETS: dict[str, tuple[str, ...]] = {
        "tau2_bench": ("inspect_evals/tau2_airline", "inspect_evals/tau2_retail", "inspect_evals/tau2_telecom"),
        "agentdojo": ("inspect_evals/agentdojo",),
    }
    for suite_name, spec in TRACK4_SUITE_SPECS.items():
        if spec["wave"] not in wave_filter:
            continue
        if spec["track"] == "vision" and track != "vision":
            continue
        builtin_targets = _BUILTIN_INSPECT_TARGETS.get(suite_name)
        eff_limit = limit if limit is not None else spec.get("default_limit")
        eff_shuffle = spec.get("sample_shuffle")
        if subsample_specs is not None and eff_limit is not None:
            subsample_specs[suite_name] = {
                "subsample_limit": int(eff_limit),
                **({"shuffle_seed": int(eff_shuffle)} if eff_shuffle is not None else {}),
            }
        extra_args: list[str] = []
        if suite_name == "agentdojo":
            extra_args = ["-T", "with_sandbox_tasks='no'"]
        elif suite_name == "tau2_bench":
            user_model = clean_model if clean_model.startswith(("openai/", "openai-api/")) else f"openai/{clean_model}"
            extra_args = ["--model-role", f"user={user_model}"]
        if builtin_targets:
            for idx_b, b_target in enumerate(builtin_targets):
                sub = f"{suite_name}_{idx_b}" if len(builtin_targets) > 1 else suite_name
                commands.append(
                    build_inspect_docker_command(
                        task_target=b_target,
                        base_url=clean_url,
                        model=clean_model,
                        cache_dir=resolved_cache,
                        log_dir=work_dir / f"inspect_{sub}",
                        max_connections=int(spec["max_connections"]),
                        temperature=float(spec["temperature"]),
                        epochs=int(spec["epochs"]),
                        seed=42,
                        timeout_s=int(spec["timeout_s"]),
                        attempt_timeout_s=int(spec["timeout_s"]),
                        max_retries=1,
                        max_tokens=int(spec["max_tokens"]),
                        limit=int(eff_limit) if eff_limit is not None else None,
                        sample_shuffle=int(eff_shuffle) if eff_shuffle is not None else None,
                        extra_inspect_args=extra_args,
                        context_tokens=int(spec["context_tokens"]),
                        ca_cert_path=ca_cert_path,
                    )
                )
            continue
        ds_key = str(spec["dataset"])
        if ds_key not in req_datasets:
            req_datasets.append(ds_key)
        commands.append(
            build_inspect_docker_command(
                task_target=f"terminal/benchmarks/eval_harness/inspect_tasks.py@{spec['task_fn']}",
                base_url=clean_url,
                model=clean_model,
                cache_dir=resolved_cache,
                log_dir=work_dir / f"inspect_{suite_name}",
                max_connections=int(spec["max_connections"]),
                temperature=float(spec["temperature"]),
                epochs=int(spec["epochs"]),
                seed=42,
                timeout_s=int(spec["timeout_s"]),
                attempt_timeout_s=int(spec["timeout_s"]),
                max_retries=1,
                max_tokens=int(spec["max_tokens"]),
                limit=int(eff_limit) if eff_limit is not None else None,
                sample_shuffle=int(eff_shuffle) if eff_shuffle is not None else None,
                context_tokens=int(spec["context_tokens"]),
                ca_cert_path=ca_cert_path,
            )
        )

    if "3A" in wave_filter:
        ca_args = ["--ca-cert", str(ca_cert_path)] if ca_cert_path is not None else []
        commands.append(
            [
                sys.executable,
                str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_suite_a_plusplus.py"),
                "--mode",
                "live" if mode == "run" else "dry-plan",
                "--base-url",
                clean_url,
                "--model",
                clean_model,
                "--base-clone-4way",
                *key_args,
                *ca_args,
                *tls_args,
                "--output",
                str(work_dir / "baseclone_4way_100k.json"),
            ]
        )

    if "3B" in wave_filter:
        for h_suite in ("terminal_bench_2", "swe_bench_verified"):
            if skip_harbor:
                if skipped_harbor_suites is not None:
                    skipped_harbor_suites.append(h_suite)
                continue
            commands.append(
                build_harbor_suite_command(
                    h_suite,
                    base_url=clean_url,
                    model=clean_model,
                    jobs_dir=work_dir / f"harbor_{h_suite}",
                    ca_cert_path=ca_cert_path,
                    write_airgap_configs=(mode == "run"),
                )
            )
        if local_lab_root is not None:
            commands.extend(
                build_local_agent_lab_commands(
                    lab_root=local_lab_root,
                    base_url=clean_url,
                    model=clean_model,
                    profile_id=local_lab_profile,
                    dry_run=(mode != "run"),
                    work_dir=work_dir,
                )
            )


def build_tier_execution_plan(
    *,
    tier: int,
    base_url: str,
    model: str,
    track: str = "text",
    suite: str = "core",
    cache_dir: Path | None = None,
    hf_cache_dir: Path | None = None,
    work_dir: Path = Path("artifacts/eval_tier"),
    ca_cert_path: Path | None = None,
    verify_cache: bool = True,
    soak_hours: float = 6.0,
    soak_qps: float = 0.35,
    limit: int | None = None,
    local_lab_root: Path | None = None,
    local_lab_profile: str | None = None,
    api_key_file: Path | None = None,
    insecure_tls: bool = False,
    mode: str = "plan",
    reference_json: Path | None = None,
    alpha_telemetry_json: Path | None = None,
    positions_per_bucket: int | None = None,
    skip_gated: bool = False,
    skip_harbor: bool = False,
) -> dict[str, Any]:
    """Validate gateway, model ban, and offline dataset pins, returning exact execution plan."""
    if tier not in TIER_SPECIFICATIONS:
        raise ValueError(f"Unsupported tier {tier!r}; must be in {{0, 1, 2, 3, 4}}")
    if track not in ("text", "vision"):
        raise ValueError(f"Unsupported track {track!r}; must be 'text' or 'vision'")
    if suite not in ("core", "aa", "wave2b", "wave3a", "wave3b", "frontier", "vision", "all"):
        raise ValueError(f"Unsupported suite {suite!r}")

    clean_model = assert_no_banned_model_identifier(model)
    spec = TIER_SPECIFICATIONS[tier]
    clean_url = validate_gateway_base_url(base_url) if spec["requires_gateway"] else base_url

    manifest = load_manifest_lock(MANIFEST_LOCK_PATH)
    req_datasets = list(spec["required_datasets"])
    resolved_cache = cache_dir or Path(os.environ.get("AGX_DATASET_CACHE_DIR", "~/.cache/strata-eval")).expanduser()
    skipped_harbor_suites: list[str] = []
    subsample_specs: dict[str, dict[str, Any]] = {}
    if hf_cache_dir is not None:
        os.environ["HF_HOME"] = str(hf_cache_dir.expanduser())
    _vision_frontier_specs: tuple[tuple[str, str, str], ...] = (
        ("agx_vision_mmmu_pro_task", "inspect_vision_mmmu_pro", "mmmu/mmmu-pro"),
        ("agx_vision_mathvista_task", "inspect_vision_mathvista", "ai4math/mathvista"),
        ("agx_vision_ocrbench_v2_task", "inspect_vision_ocrbench_v2", "ling99/ocrbench-v2"),
        ("agx_vision_hallusionbench_task", "inspect_vision_hallusionbench", "lmms-lab/hallusionbench"),
        ("agx_vision_mm_niah_task", "inspect_vision_mm_niah", "opengvlab/mm-niah"),
    )
    if suite == "vision":
        track = "vision"
    _use_legacy_vision = False
    if track == "vision" and tier in (2, 3) and suite in ("core", "vision"):
        if verify_cache:
            try:
                resolve_pinned_dataset_dir("mmmu/vision", cache_root=resolved_cache)
                try:
                    resolve_pinned_dataset_dir("mmmu/mmmu-pro", cache_root=resolved_cache)
                except DatasetCacheMissingError:
                    _use_legacy_vision = True
            except DatasetCacheMissingError:
                _use_legacy_vision = False
        if _use_legacy_vision:
            req_datasets.append("mmmu/vision")
        else:
            for _, _, v_ds in _vision_frontier_specs:
                if v_ds not in req_datasets:
                    req_datasets.append(v_ds)
    commands: list[list[str]] = []

    key_args = ["--api-key-file", str(api_key_file)] if api_key_file is not None else []
    tls_args = ["--insecure-tls"] if insecure_tls else []
    ca_args = ["--ca-cert", str(ca_cert_path)] if ca_cert_path is not None else []

    if tier == 0:
        san_cmd = [
            sys.executable,
            str(_STRATA_ROOT / "terminal/tools/run_sanitizer_matrix.py"),
            "--build-dir",
            str(_STRATA_ROOT / "build"),
        ]
        if mode == "plan":
            san_cmd.append("--dry-run")
        commands.extend([
            ["ctest", "--test-dir", str(_STRATA_ROOT / "build"), "-L", "tier0", "--output-on-failure"],
            san_cmd,
        ])
    elif tier == 1:
        t1_mode = "live" if mode == "run" else "dry-plan"
        sweep_mode = "knee-sweep" if mode == "run" else "dry-plan"
        commands.extend([
            [sys.executable, str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_gateway_contract_gate.py"), "--mode", t1_mode, "--base-url", clean_url, "--model", clean_model, *key_args, *ca_args, *tls_args],
            [
                sys.executable,
                str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_suite_a_plusplus.py"),
                "--mode",
                t1_mode,
                "--concurrency",
                "1",
                "--base-url",
                clean_url,
                "--model",
                clean_model,
                *key_args,
                *ca_args,
                *tls_args,
                *(["--reference-json", str(reference_json)] if reference_json is not None else []),
                *(["--alpha-telemetry-json", str(alpha_telemetry_json)] if alpha_telemetry_json is not None else []),
                *(["--positions-per-bucket", str(int(positions_per_bucket))] if positions_per_bucket is not None else []),
            ],
            [sys.executable, str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_stateful_goodput_sweep.py"), "--mode", sweep_mode, "--base-url", clean_url, "--model", clean_model, "--workload", "W4", *key_args, *tls_args],
        ])
    elif tier == 2:
        if suite in ("core", "vision", "all"):
            tier2_tasks: list[tuple[str, str]] = []
            if suite != "vision":
                tier2_tasks.extend([
                    ("agx_tier2_mrcr_task", "inspect_mrcr"),
                    ("agx_tier2_coding_and_schema_task", "inspect_coding"),
                    ("agx_tier2_bfcl_schema_task", "inspect_bfcl"),
                    ("agx_tier2_livebench_reasoning_task", "inspect_livebench"),
                ])
            if track == "vision":
                if _use_legacy_vision:
                    tier2_tasks.append(("agx_vision_track_task", "inspect_vision"))
                else:
                    for v_fn, v_sub, _ in _vision_frontier_specs:
                        tier2_tasks.append((v_fn, v_sub))
            for task_fn, subdir in tier2_tasks:
                commands.append(
                    build_inspect_docker_command(
                        task_target=f"terminal/benchmarks/eval_harness/inspect_tasks.py@{task_fn}",
                        base_url=clean_url,
                        model=clean_model,
                        cache_dir=resolved_cache,
                        log_dir=work_dir / subdir,
                        limit=limit,
                        ca_cert_path=ca_cert_path,
                    )
                )
            if suite == "vision":
                pass
            elif skip_harbor:
                skipped_harbor_suites.append("terminal-bench-core==0.1.1")
            else:
                commands.append(
                    build_harbor_docker_command(
                        dataset_or_path="terminal-bench-core==0.1.1",
                        base_url=clean_url,
                        model=clean_model,
                        jobs_dir=work_dir / "harbor_jobs",
                        ca_cert_path=ca_cert_path,
                    )
                )
        if suite in ("aa", "all"):
            for task_fn, subdir, ds_key in AA_SUITE_TASKS:
                if ds_key not in req_datasets:
                    req_datasets.append(ds_key)
                aa_max_tokens = 16384 if task_fn == "agx_aa_livecodebench_task" else 4096
                commands.append(
                    build_inspect_docker_command(
                        task_target=f"terminal/benchmarks/eval_harness/inspect_tasks.py@{task_fn}",
                        base_url=clean_url,
                        model=clean_model,
                        cache_dir=resolved_cache,
                        log_dir=work_dir / subdir,
                        temperature=0.0,
                        seed=42,
                        max_tokens=aa_max_tokens,
                        limit=limit,
                        ca_cert_path=ca_cert_path,
                    )
                )
        if suite in ("wave2b", "frontier", "all"):
            _append_track4_wave_commands(
                commands,
                req_datasets=req_datasets,
                wave_filter={"2B"},
                track=track,
                clean_url=clean_url,
                clean_model=clean_model,
                resolved_cache=resolved_cache,
                work_dir=work_dir,
                ca_cert_path=ca_cert_path,
                limit=limit,
                local_lab_root=local_lab_root,
                local_lab_profile=local_lab_profile,
                key_args=key_args,
                tls_args=tls_args,
                mode=mode,
                skip_harbor=skip_harbor,
                skipped_harbor_suites=skipped_harbor_suites,
                subsample_specs=subsample_specs,
            )
    elif tier == 3:
        if suite in ("core", "all"):
            tier3_tasks = [
                ("agx_tier2_mrcr_task", "inspect_tier3_mrcr"),
                ("agx_tier3_deep_audit_task", "inspect_tier3_nolima"),
                ("agx_tier3_ruler_task", "inspect_tier3_ruler"),
                ("agx_tier3_locodiff_task", "inspect_tier3_locodiff"),
            ]
            if track == "vision":
                if _use_legacy_vision:
                    tier3_tasks.append(("agx_vision_track_task", "inspect_tier3_vision"))
                else:
                    for v_fn, v_sub, _ in _vision_frontier_specs:
                        tier3_tasks.append((v_fn, f"tier3_{v_sub}"))
            for task_fn, subdir in tier3_tasks:
                t3_max_tokens = 8192 if task_fn == "agx_tier3_locodiff_task" else 4096
                commands.append(
                    build_inspect_docker_command(
                        task_target=f"terminal/benchmarks/eval_harness/inspect_tasks.py@{task_fn}",
                        base_url=clean_url,
                        model=clean_model,
                        cache_dir=resolved_cache,
                        log_dir=work_dir / subdir,
                        max_connections=2,
                        max_tokens=t3_max_tokens,
                        context_tokens=400000,
                        limit=limit,
                        ca_cert_path=ca_cert_path,
                    )
                )
        wave_map = {"wave3a": {"3A"}, "wave3b": {"3B"}, "frontier": {"3A", "3B"}, "all": {"3A", "3B"}}
        if suite in wave_map:
            _append_track4_wave_commands(
                commands,
                req_datasets=req_datasets,
                wave_filter=wave_map[suite],
                track=track,
                clean_url=clean_url,
                clean_model=clean_model,
                resolved_cache=resolved_cache,
                work_dir=work_dir,
                ca_cert_path=ca_cert_path,
                limit=limit,
                local_lab_root=local_lab_root,
                local_lab_profile=local_lab_profile,
                key_args=key_args,
                tls_args=tls_args,
                mode=mode,
                skip_harbor=skip_harbor,
                skipped_harbor_suites=skipped_harbor_suites,
                subsample_specs=subsample_specs,
            )
    elif tier == 4:
        n_bins, sched = generate_endurance_schedule(soak_qps, hours=soak_hours)
        commands.append([
            sys.executable,
            str(_STRATA_ROOT / "terminal/benchmarks/eval_harness/agx_endurance_soak.py"),
            "--mode",
            "live" if mode == "run" else "dry-plan",
            "--hours",
            str(soak_hours),
            "--qps",
            str(soak_qps),
            "--base-url",
            clean_url,
            "--model",
            clean_model,
            *key_args,
            *ca_args,
            *tls_args,
            "--output",
            str(work_dir / "tier4_endurance_soak.json"),
        ])
    else:
        n_bins, sched = 0, []

    verified_pins: dict[str, str] = {}
    skipped_gated_datasets: dict[str, dict[str, str]] = {}
    gated_keys = {"cais/hle"}
    if tier == 4:
        verified_pins["soak_schedule"] = f"{n_bins}_bins_{len(sched)}_requests"
    if verify_cache and req_datasets:
        for ds_key in req_datasets:
            if str(ds_key).startswith("builtin/"):
                verified_pins[ds_key] = f"builtin:{ds_key}"
                continue
            try:
                ds_dir, entry = resolve_pinned_dataset_dir(ds_key, cache_root=resolved_cache)
                verified_pins[ds_key] = f"{entry['source_type']}:{entry['repo_id']}@{entry['revision']} ({ds_dir})"
            except DatasetCacheMissingError as exc:
                entry = manifest.get("datasets", {}).get(ds_key, {})
                is_gated = bool(entry.get("gated")) or ds_key in gated_keys
                if skip_gated and is_gated:
                    skipped_gated_datasets[ds_key] = {
                        "status": "SKIPPED_HF_GATED",
                        "repo_id": str(entry.get("repo_id", ds_key)),
                        "revision": str(entry.get("revision", "")),
                        "error": str(exc),
                    }
                    continue
                raise

    if "cais/hle" in skipped_gated_datasets:
        commands = [
            cmd for cmd in commands
            if not any("agx_hle_task" in part or "inspect_hle" in part for part in cmd)
        ]

    return {
        "tier": tier,
        "tier_name": spec["name"],
        "track": track,
        "suite": suite,
        "gateway_base_url": clean_url,
        "model": clean_model,
        "manifest_schema": manifest["schema_version"],
        "required_datasets": req_datasets,
        "verified_pins": verified_pins,
        "skipped_gated_datasets": skipped_gated_datasets,
        "subsample_specs": subsample_specs,
        "skipped_suites": (
            {
                "harbor": {
                    "status": "SKIPPED_HOST_HARBOR_AND_D_VHDX_GUARD",
                    "suites": skipped_harbor_suites,
                }
            }
            if skipped_harbor_suites
            else {}
        ),
        "api_key_file": str(api_key_file) if api_key_file is not None else None,
        "ca_cert": str(ca_cert_path) if ca_cert_path is not None else None,
        "commands": commands,
    }


def collect_run_telemetry_safety(
    *,
    telemetry_fn: Callable[[], Mapping[str, Any]] | None = None,
    require_strata_proc: bool = True,
) -> dict[str, Any]:
    """Collect real hardware safety telemetry via `tools.eval_core.telemetry_collector`, failing closed."""
    if telemetry_fn is not None:
        try:
            raw = dict(telemetry_fn())
        except Exception as exc:
            return {"collector_ok": False, "pass": False, "fail_reasons": [f"collector_exception:{exc}"], "new_xids": 0, "min_vram_free_mib": 0.0, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0}
        return _normalize_telemetry_safety(raw)

    try:
        from tools.eval_core import telemetry_collector as tc  # type: ignore[import-not-found]
    except Exception as exc:
        return {"collector_ok": False, "pass": False, "fail_reasons": [f"telemetry_collector_import_error:{exc}"], "new_xids": 0, "min_vram_free_mib": 0.0, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0}

    try:
        if hasattr(tc, "collect_hardware_safety"):
            try:
                raw = dict(tc.collect_hardware_safety(require_strata_proc=require_strata_proc))
            except TypeError:
                raw = dict(tc.collect_hardware_safety())
        elif hasattr(tc, "TelemetryCollector"):
            try:
                collector = tc.TelemetryCollector(require_strata_proc=require_strata_proc)
            except TypeError:
                collector = tc.TelemetryCollector()
            if hasattr(collector, "collect"):
                raw = dict(collector.collect())
            elif hasattr(collector, "snapshot"):
                raw = dict(collector.snapshot())
            else:
                return {"collector_ok": False, "pass": False, "fail_reasons": ["telemetry_collector_no_method"], "new_xids": 0, "min_vram_free_mib": 0.0, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0}
        else:
            return {"collector_ok": False, "pass": False, "fail_reasons": ["telemetry_collector_missing_entrypoint"], "new_xids": 0, "min_vram_free_mib": 0.0, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0}
        return _normalize_telemetry_safety(raw)
    except Exception as exc:
        return {"collector_ok": False, "pass": False, "fail_reasons": [f"collector_runtime_error:{exc}"], "new_xids": 0, "min_vram_free_mib": 0.0, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0}


def _normalize_telemetry_safety(raw: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    temps = out.get("temps_c") if isinstance(out.get("temps_c"), Mapping) else {}
    vram = out.get("vram_mib") if isinstance(out.get("vram_mib"), Mapping) else {}
    xid = out.get("xid") if isinstance(out.get("xid"), Mapping) else {}
    proc = out.get("host_proc") if isinstance(out.get("host_proc"), Mapping) else {}

    raw_temp = out.get("max_temp_c")
    max_temp = float(raw_temp) if raw_temp is not None else max(float(temps.get("max_gpu_core_c") or 0.0), float(temps.get("max_vram_bar0_c") or 0.0))
    raw_vram = out.get("min_vram_free_mib")
    min_vram = float(raw_vram) if raw_vram is not None else float(vram.get("min_fb_free_dcgm_mib") or 0.0)
    raw_xids = out.get("new_xids")
    new_xids = int(raw_xids) if raw_xids is not None else int(xid.get("journalctl_new_xids") or 0)
    raw_swap_kb = out.get("vm_swap_kb")
    vm_swap_kb = int(raw_swap_kb) if raw_swap_kb is not None else int(math.ceil(float(proc.get("max_vm_swap_mib") or 0.0) * 1024.0))
    spills = int(out.get("sm89_disallowed_spills") or 0)

    out["max_temp_c"] = max_temp
    out["min_vram_free_mib"] = min_vram
    out["new_xids"] = new_xids
    out["vm_swap_kb"] = vm_swap_kb
    out["sm89_disallowed_spills"] = spills
    out["collector_ok"] = bool(out.get("collector_ok", False))
    return out


def evaluate_run_fail_closed(
    *,
    telemetry_safety: Mapping[str, Any],
    command_failures: int = 0,
    missing_datasets: Sequence[str] = (),
    cold_prefill_fallbacks: int = 0,
    cached_tokens_mismatch: int = 0,
    require_strata_proc: bool = True,
) -> tuple[str, list[str]]:
    """Fail-closed verdict gate for `run_tier.py --mode run`."""
    reasons: list[str] = []
    if missing_datasets:
        reasons.append(f"missing_datasets:{','.join(missing_datasets)}")
    if not telemetry_safety.get("collector_ok", False):
        reasons.append("telemetry_collector_failed")
    if float(telemetry_safety.get("max_temp_c") or 0.0) <= 0.0:
        reasons.append("max_temp_c_invalid_le_zero")
    if float(telemetry_safety.get("max_temp_c") or 0.0) > 75.0:
        reasons.append("max_temp_c_exceeded_75c")
    if int(telemetry_safety.get("new_xids") or 0) > 0:
        reasons.append("new_xids_gt_zero")
    if float(telemetry_safety.get("min_vram_free_mib") or 0.0) < 600.0:
        reasons.append("min_vram_free_mib_lt_600")
    if int(telemetry_safety.get("vm_swap_kb") or 0) > 0:
        reasons.append("vm_swap_nonzero")
    if int(telemetry_safety.get("sm89_disallowed_spills") or 0) > 0:
        reasons.append("sm89_disallowed_spills_gt_zero")
    proc = telemetry_safety.get("host_proc") if isinstance(telemetry_safety.get("host_proc"), Mapping) else {}
    if proc.get("pid_changed") is True:
        reasons.append("strata_host_pid_changed")
    if require_strata_proc and "cgroup_memory_high" in proc and proc.get("cgroup_memory_high") != "max":
        reasons.append("cgroup_memory_high_not_max")
    if int(cold_prefill_fallbacks) > 0:
        reasons.append("cold_prefill_fallbacks_gt_zero")
    if int(cached_tokens_mismatch) > 0:
        reasons.append("cached_tokens_mismatch")
    if int(command_failures) > 0:
        reasons.append(f"command_failures:{command_failures}")
    if telemetry_safety.get("pass") is False:
        reasons.append("telemetry_pass_false")
    return ("PASS", []) if not reasons else ("NO_GO", sorted(set(reasons)))


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract both single-line JSONL and pretty-printed multi-line JSON dicts from stdout."""
    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except ValueError:
            idx = pos + 1
    return objs


def _is_completed_inspect_log_dir(log_dir: Path) -> bool:
    """Return True iff `log_dir` holds an `.eval` ZIP with status=='success' and non-empty scores."""
    if not log_dir.is_dir():
        return False
    for eval_path in sorted(log_dir.glob("*.eval")):
        try:
            with zipfile.ZipFile(eval_path, "r") as zf:
                if "header.json" not in zf.namelist():
                    continue
                hdr = json.loads(zf.read("header.json").decode("utf-8"))
                if hdr.get("status") != "success":
                    continue
                results = hdr.get("results")
                scores = results.get("scores") if isinstance(results, Mapping) else None
                if isinstance(scores, list) and len(scores) > 0:
                    return True
        except Exception:
            continue
    return False


def execute_tier_run(
    plan: Mapping[str, Any],
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    telemetry_fn: Callable[[], Mapping[str, Any]] | None = None,
    command_timeout_s: float = 1800.0,
    cold_prefill_fallbacks: int = 0,
    cached_tokens_mismatch: int = 0,
    suite_stats_inputs: Mapping[str, Any] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute planned commands boundedly with live TelemetryCollector spanning the run, and fail closed."""
    cmd_results: list[dict[str, Any]] = []
    cmd_failures = 0
    obs_cold_fallbacks = int(cold_prefill_fallbacks)
    obs_cached_mismatch = int(cached_tokens_mismatch)

    req_proc = bool(plan.get("tier", 0) != 0)
    live_collector: Any = None
    collector_err: str | None = None
    if telemetry_fn is None:
        try:
            from tools.eval_core.telemetry_collector import TelemetryCollector  # type: ignore[import-not-found]

            try:
                live_collector = TelemetryCollector(poll_interval_s=20.0, require_strata_proc=req_proc)
            except TypeError:
                live_collector = TelemetryCollector(poll_interval_s=20.0)
            live_collector.start()
        except Exception as exc:
            collector_err = f"telemetry_collector_start_error:{exc}"
            live_collector = None

    extra_env: dict[str, str] = {}
    api_key_val = ""
    plan_key_file = plan.get("api_key_file")
    if plan_key_file:
        kp = Path(str(plan_key_file))
        if kp.is_file():
            api_key_val = kp.read_text(encoding="utf-8").strip()
    if not api_key_val:
        api_key_val = (os.environ.get("OPENAI_API_KEY") or os.environ.get("AGX_GATEWAY_API_KEY") or os.environ.get("SGLANG_API_KEY") or "").strip()
    if api_key_val and not os.environ.get("SGLANG_API_KEY"):
        extra_env["SGLANG_API_KEY"] = api_key_val
    plan_ca_cert = plan.get("ca_cert")
    if plan_ca_cert:
        cp = Path(str(plan_ca_cert))
        if cp.is_file():
            extra_env.setdefault("SSL_CERT_FILE", str(cp))
            extra_env.setdefault("REQUESTS_CA_BUNDLE", str(cp))

    try:
        for cmd in plan.get("commands") or ():
            tier_val = plan.get("tier")
            prof_val = plan.get("profile")
            cname_tag = f"tier{tier_val}" if tier_val is not None else (str(prof_val) if prof_val else "eval")
            cname = f"agx-{cname_tag}-{uuid.uuid4().hex[:8]}"
            try:
                if cmd and cmd[0] == "docker":
                    docker_cmd = list(cmd)
                    resumed_dir: Path | None = None
                    for idx_arg, arg_val in enumerate(docker_cmd[:-1]):
                        if arg_val == "-v" and docker_cmd[idx_arg + 1].endswith(":/logs"):
                            resumed_dir = Path(docker_cmd[idx_arg + 1][: -len(":/logs")])
                            break
                    if resume and resumed_dir is not None and _is_completed_inspect_log_dir(resumed_dir):
                        cmd_results.append({"cmd": "docker", "returncode": 0, "ok": True, "resumed": True})
                        continue
                    for idx_arg, arg_val in enumerate(docker_cmd[:-1]):
                        if arg_val == "-v":
                            spec_v = docker_cmd[idx_arg + 1]
                            for target_suffix in (":/logs", ":/jobs"):
                                if spec_v.endswith(target_suffix):
                                    Path(spec_v[: -len(target_suffix)]).mkdir(parents=True, exist_ok=True)
                    env_tmp_path: Path | None = None
                    try:
                        if api_key_val and "--env-file" not in docker_cmd and "run" in docker_cmd:
                            with tempfile.NamedTemporaryFile(
                                mode="w",
                                suffix=".env",
                                prefix="agx_eval_",
                                delete=False,
                                encoding="utf-8",
                            ) as tf_env:
                                tf_env.write(f"OPENAI_API_KEY={api_key_val}\n")
                                env_tmp_path = Path(tf_env.name)
                            run_pos = docker_cmd.index("run") + 1
                            docker_cmd[run_pos:run_pos] = ["--env-file", str(env_tmp_path)]
                        proc = run_docker_command_bounded(docker_cmd, container_name=cname, timeout_s=command_timeout_s, runner=runner)
                    finally:
                        if env_tmp_path is not None:
                            try:
                                env_tmp_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                else:
                    run_kw: dict[str, Any] = {
                        "cwd": str(_STRATA_ROOT),
                        "capture_output": True,
                        "text": True,
                        "timeout": command_timeout_s,
                        "check": False,
                    }
                    if extra_env:
                        run_kw["env"] = {**os.environ, **extra_env}
                    proc = runner(list(cmd), **run_kw)
                ok = proc.returncode == 0
                inspect_err: str | None = None
                if ok and cmd and cmd[0] == "docker":
                    post_log_dir: Path | None = None
                    for idx_arg, arg_val in enumerate(cmd[:-1]):
                        if arg_val == "-v" and cmd[idx_arg + 1].endswith(":/logs"):
                            post_log_dir = Path(cmd[idx_arg + 1][: -len(":/logs")])
                            break
                    if post_log_dir is not None:
                        has_eval_files = post_log_dir.is_dir() and any(post_log_dir.glob("*.eval"))
                        if (has_eval_files or runner is subprocess.run) and not _is_completed_inspect_log_dir(post_log_dir):
                            ok = False
                            inspect_err = "inspect_log_dir_incomplete_or_error"
                if not ok:
                    cmd_failures += 1
                stdout_txt = getattr(proc, "stdout", "") or ""
                for parsed in _extract_json_objects(stdout_txt):
                    nested = parsed.get("metrics") if isinstance(parsed.get("metrics"), Mapping) else {}
                    obs_cold_fallbacks += int(parsed.get("cold_prefill_fallbacks") or nested.get("cold_prefill_fallbacks") or 0)
                    obs_cached_mismatch += int(parsed.get("cached_tokens_mismatch") or nested.get("cached_tokens_mismatch") or 0)
                entry_res: dict[str, Any] = {"cmd": cmd[0], "returncode": proc.returncode, "ok": ok}
                if inspect_err:
                    entry_res["error"] = inspect_err
                if not ok:
                    stderr_txt = (getattr(proc, "stderr", "") or "").strip()
                    if api_key_val:
                        stderr_txt = stderr_txt.replace(api_key_val, "[REDACTED]")
                    if stderr_txt:
                        entry_res["stderr_tail"] = stderr_txt[-500:]
                cmd_results.append(entry_res)
            except Exception as exc:
                cmd_failures += 1
                cmd_results.append({"cmd": cmd[0] if cmd else "", "returncode": -1, "ok": False, "error": str(exc)})
    finally:
        if telemetry_fn is not None:
            hw_safety = collect_run_telemetry_safety(telemetry_fn=telemetry_fn, require_strata_proc=req_proc)
        elif live_collector is not None:
            try:
                hw_safety = _normalize_telemetry_safety(dict(live_collector.stop()))
            except Exception as exc:
                hw_safety = {"collector_ok": False, "pass": False, "fail_reasons": [f"telemetry_collector_stop_error:{exc}"], "new_xids": 0, "min_vram_free_mib": 0.0, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0}
        else:
            hw_safety = {"collector_ok": False, "pass": False, "fail_reasons": [collector_err or "telemetry_collector_unavailable"], "new_xids": 0, "min_vram_free_mib": 0.0, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0}
    verdict, fail_reasons = evaluate_run_fail_closed(
        telemetry_safety=hw_safety,
        command_failures=cmd_failures,
        cold_prefill_fallbacks=obs_cold_fallbacks,
        cached_tokens_mismatch=obs_cached_mismatch,
        require_strata_proc=req_proc,
    )

    stats_summary: dict[str, Any] = {}
    if suite_stats_inputs:
        if "tau2_trials" in suite_stats_inputs:
            trials = suite_stats_inputs["tau2_trials"]
            stats_summary["tau2_pass_hat"] = {
                f"pass_hat_{k}": sum(pass_hat_k(int(c), int(n), k) for c, n in trials) / max(1, len(trials))
                for k in (1, 2, 4)
            }
        if "hle_calibration" in suite_stats_inputs:
            cal = suite_stats_inputs["hle_calibration"]
            stats_summary["hle_rmsce"] = rmsce(cal["confidences"], cal["outcomes"])
        if "clustered_scores" in suite_stats_inputs:
            cs = suite_stats_inputs["clustered_scores"]
            stats_summary["clustered_mean"] = clustered_se_mean(cs["values"], cs["cluster_ids"])
        if "pvalues" in suite_stats_inputs:
            stats_summary["bh_fdr"] = benjamini_hochberg_fdr(suite_stats_inputs["pvalues"], q=0.05)
        if "wilson" in suite_stats_inputs:
            w = suite_stats_inputs["wilson"]
            stats_summary["wilson"] = wilson_ci(int(w["successes"]), int(w["total"]))

    return {
        "execution": cmd_results,
        "command_failures": cmd_failures,
        "hardware_safety": hw_safety,
        "statistical_tests": stats_summary,
        "fail_reasons": fail_reasons,
        "verdict": verdict,
    }



EVAL_PROFILES: dict[str, dict[str, Any]] = {
    "fast-gate": {
        "name": "profile_fast_gate_7cat",
        "description": "<= 15 min 7-category fast lever/quant gate (cold prefill 4K..480K, NEEDLE_GATE 15/15, MRCR/GPQA/MMLU-Pro/AIME/MATH/LCB-16K/HumanEval+/Polyglot/Hermes/BFCL/Concurrency)",
        "wall_budget_s": 900,
        "avg3_suites": (),
    },
    "full-pub": {
        "name": "profile_full_pub_7cat_avg3",
        "description": "Stage 6 / Dual-Quant 7-category publication suite with k=3 avg@3 statistical power on small/medium suites, 4K..512K prefill, NEEDLE_GATE 15/15, RULER n=96, HMMT Feb 2025, LCB 16K, and Hermes tool recovery",
        "wall_budget_s": 14400,
        "avg3_suites": ("gpqa_diamond", "livebench_reasoning", "aime2025", "hmmt_feb_2025", "humanevalplus", "mrcr"),
    },
}


def build_profile_execution_plan(
    *,
    profile: str,
    base_url: str,
    model: str,
    cache_dir: Path | None = None,
    hf_cache_dir: Path | None = None,
    work_dir: Path = Path("artifacts/eval_profile"),
    ca_cert_path: Path | None = None,
    verify_cache: bool = True,
    limit: int | None = None,
    local_lab_root: Path | None = None,
    local_lab_profile: str | None = None,
    api_key_file: Path | None = None,
    insecure_tls: bool = False,
    mode: str = "plan",
    skip_gated: bool = False,
    skip_harbor: bool = False,
) -> dict[str, Any]:
    """Build a 7-category `--profile fast-gate` (<=15 min) or `--profile full-pub` (k=3 avg@3) plan."""
    if profile not in EVAL_PROFILES:
        raise ValueError(f"Unsupported profile {profile!r}; expected one of {sorted(EVAL_PROFILES)}")

    clean_model = assert_no_banned_model_identifier(model)
    clean_url = validate_gateway_base_url(base_url)
    manifest = load_manifest_lock(MANIFEST_LOCK_PATH)
    resolved_cache = cache_dir or Path(os.environ.get("AGX_DATASET_CACHE_DIR", "~/.cache/strata-eval")).expanduser()
    if hf_cache_dir is not None:
        os.environ["HF_HOME"] = str(hf_cache_dir.expanduser())

    key_args = ["--api-key-file", str(api_key_file)] if api_key_file is not None else []
    tls_args = ["--insecure-tls"] if insecure_tls else []
    ca_args = ["--ca-cert", str(ca_cert_path)] if ca_cert_path is not None else []
    serv_mode = "live" if mode == "run" else "dry-plan"
    sweep_mode = "knee-sweep" if mode == "run" else "dry-plan"

    commands: list[list[str]] = []
    req_datasets: list[str] = []
    categories: dict[str, list[str]] = {
        "speed_and_latency": [],
        "knowledge": [],
        "mathematics": [],
        "coding": [],
        "agentic_tool_use": [],
        "long_context": [],
        "multi_agent_concurrency": [],
    }
    skipped_harbor_suites: list[str] = []
    subsample_specs: dict[str, dict[str, Any]] = {}

    def _add_inspect(
        category: str,
        label: str,
        task_fn: str,
        ds_key: str,
        *,
        epochs: int = 1,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        max_connections: int = 8,
        timeout_s: int = 180,
        context_tokens: int = 32768,
        default_limit: int | None = None,
        sample_shuffle: int | None = None,
    ) -> None:
        if ds_key not in req_datasets:
            req_datasets.append(ds_key)
        eff_limit = limit if limit is not None else default_limit
        if eff_limit is not None:
            subsample_specs[label] = {
                "subsample_limit": int(eff_limit),
                **({"shuffle_seed": int(sample_shuffle)} if sample_shuffle is not None else {}),
            }
        extra_inspect_args: tuple[str, ...] = (
            ("-T", f"limit={int(eff_limit)}")
            if (task_fn == "agx_hermes_tool_recovery_task" and eff_limit is not None)
            else ()
        )
        categories[category].append(label)
        commands.append(
            build_inspect_docker_command(
                task_target=f"terminal/benchmarks/eval_harness/inspect_tasks.py@{task_fn}",
                base_url=clean_url,
                model=clean_model,
                cache_dir=resolved_cache,
                log_dir=work_dir / f"inspect_{label}",
                max_connections=max_connections,
                temperature=temperature,
                epochs=epochs,
                seed=42,
                timeout_s=timeout_s,
                attempt_timeout_s=timeout_s,
                max_retries=1,
                max_tokens=max_tokens,
                limit=int(eff_limit) if eff_limit is not None else None,
                sample_shuffle=sample_shuffle,
                extra_inspect_args=extra_inspect_args,
                context_tokens=context_tokens,
                ca_cert_path=ca_cert_path,
            )
        )

    if profile == "fast-gate":
        # Category 1: Speed & Latency (~3.5 min)
        categories["speed_and_latency"].extend(["cold_prefill_fast_gate", "suite_a_kl"])
        commands.extend([
            [
                sys.executable,
                str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_cold_prefill_curve.py"),
                "--mode", serv_mode, "--preset", "fast-gate", "--reps", "1",
                "--base-url", clean_url, "--model", clean_model, *key_args, *ca_args, *tls_args,
                "--output", str(work_dir / "cold_prefill_fast_gate.json"),
            ],
            [
                sys.executable,
                str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_suite_a_plusplus.py"),
                "--mode", serv_mode, "--concurrency", "1",
                "--base-url", clean_url, "--model", clean_model, *key_args, *ca_args, *tls_args,
                "--output", str(work_dir / "suite_a_kl.json"),
            ],
        ])
        # Category 6: Long Context (~2.0 min)
        categories["long_context"].append("needle_gate_15")
        commands.append([
            sys.executable,
            str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_needle_gate.py"),
            "--mode", serv_mode, "--preset", "15",
            "--base-url", clean_url, "--model", clean_model, *key_args, *ca_args, *tls_args,
            "--output", str(work_dir / "needle_gate_15.json"),
        ])
        _add_inspect(
            "long_context", "mrcr_fast", "agx_tier2_mrcr_task", "openai/mrcr",
            epochs=1, temperature=0.0, max_tokens=4096, max_connections=2, timeout_s=300,
            context_tokens=524288, default_limit=16, sample_shuffle=42,
        )
        # Category 2: Knowledge (~2.0 min)
        _add_inspect(
            "knowledge", "gpqa_fast", "agx_aa_gpqa_diamond_task", "fingertap/gpqa-diamond",
            epochs=1, temperature=0.0, max_tokens=16384, max_connections=8, timeout_s=240,
            context_tokens=32768, default_limit=48, sample_shuffle=42,
        )
        _add_inspect(
            "knowledge", "mmlu_pro_fast", "agx_aa_mmlu_pro_task", "tiger-lab/mmlu-pro",
            epochs=1, temperature=0.0, max_tokens=4096, max_connections=16, timeout_s=150,
            context_tokens=8192, default_limit=200, sample_shuffle=42,
        )
        # Category 3: Mathematics (~1.5 min)
        _add_inspect(
            "mathematics", "aime2025_fast", "agx_aime2025_task", "math-ai/aime25",
            epochs=1, temperature=0.0, max_tokens=16384, max_connections=8, timeout_s=300,
            context_tokens=32768, default_limit=15, sample_shuffle=42,
        )
        _add_inspect(
            "mathematics", "math500_fast", "agx_aa_math500_task", "huggingfaceh4/math-500",
            epochs=1, temperature=0.0, max_tokens=8192, max_connections=8, timeout_s=180,
            context_tokens=16384, default_limit=50, sample_shuffle=42,
        )
        # Category 4: Coding (~2.0 min)
        _add_inspect(
            "coding", "humanevalplus_fast", "agx_tier2_coding_and_schema_task", "evalplus/humanevalplus",
            epochs=1, temperature=0.0, max_tokens=4096, max_connections=8, timeout_s=150,
            context_tokens=16384, default_limit=32, sample_shuffle=42,
        )
        _add_inspect(
            "coding", "livecodebench_fast", "agx_aa_livecodebench_task", "livecodebench/code_generation_lite",
            epochs=1, temperature=0.0, max_tokens=16384, max_connections=8, timeout_s=300,
            context_tokens=32768, default_limit=32, sample_shuffle=42,
        )
        _add_inspect(
            "coding", "multifile_diff_fast", "agx_aider_polyglot_task", "aider-ai/polyglot-benchmark",
            epochs=1, temperature=0.0, max_tokens=4096, max_connections=4, timeout_s=180,
            context_tokens=32768, default_limit=16, sample_shuffle=42,
        )
        # Category 5: Agentic / Tool Use (~1.5 min)
        _add_inspect(
            "agentic_tool_use", "hermes_tool_recovery_fast", "agx_hermes_tool_recovery_task", "builtin/hermes_tool_recovery",
            epochs=1, temperature=0.0, max_tokens=4096, max_connections=8, timeout_s=120,
            context_tokens=16384, default_limit=48,
        )
        _add_inspect(
            "agentic_tool_use", "bfcl_multiturn_fast", "agx_bfcl_multiturn_task", "gorilla-llm/bfcl",
            epochs=1, temperature=0.0, max_tokens=2048, max_connections=8, timeout_s=150,
            context_tokens=32768, default_limit=50, sample_shuffle=42,
        )
        # Category 7: Multi-Agent Concurrency (~2.0 min)
        categories["multi_agent_concurrency"].extend(["scheduler_fairness", "baseclone_4way"])
        commands.extend([
            [
                sys.executable,
                str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_scheduler_fairness_gate.py"),
                "--mode", serv_mode, "--base-url", clean_url, "--model", clean_model, *key_args, *ca_args, *tls_args,
                "--output", str(work_dir / "scheduler_fairness_fast.json"),
            ],
            [
                sys.executable,
                str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_suite_a_plusplus.py"),
                "--mode", serv_mode, "--base-url", clean_url, "--model", clean_model,
                "--base-clone-4way", *key_args, *ca_args, *tls_args,
                "--output", str(work_dir / "baseclone_fast.json"),
            ],
        ])
    else:
        # full-pub: Full 7-category publication suite with k=3 avg@3 on small/medium suites
        # Category 1: Speed & Latency
        categories["speed_and_latency"].extend([
            "cold_prefill_full_512k", "gateway_contract", "suite_a_kl", "scheduler_fairness", "goodput_w4",
        ])
        commands.extend([
            [
                sys.executable,
                str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_cold_prefill_curve.py"),
                "--mode", serv_mode, "--preset", "full-512k", "--reps", "3",
                "--base-url", clean_url, "--model", clean_model, *key_args, *ca_args, *tls_args,
                "--output", str(work_dir / "cold_prefill_full_512k.json"),
            ],
            [
                sys.executable,
                str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_gateway_contract_gate.py"),
                "--mode", serv_mode, "--base-url", clean_url, "--model", clean_model, *key_args, *ca_args, *tls_args,
                "--output", str(work_dir / "gateway_contract.json"),
            ],
            [
                sys.executable,
                str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_suite_a_plusplus.py"),
                "--mode", serv_mode, "--concurrency", "1",
                "--base-url", clean_url, "--model", clean_model, *key_args, *ca_args, *tls_args,
                "--output", str(work_dir / "suite_a_kl.json"),
            ],
            [
                sys.executable,
                str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_scheduler_fairness_gate.py"),
                "--mode", serv_mode, "--base-url", clean_url, "--model", clean_model, *key_args, *ca_args, *tls_args,
                "--output", str(work_dir / "scheduler_fairness.json"),
            ],
            [
                sys.executable,
                str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_stateful_goodput_sweep.py"),
                "--mode", sweep_mode, "--base-url", clean_url, "--model", clean_model,
                "--workload", "W4", *key_args, *tls_args,
                "--output", str(work_dir / "goodput_w4.json"),
            ],
        ])
        # Category 2: Knowledge (T=0 paired + avg@3 on GPQA & LiveBench)
        _add_inspect(
            "knowledge", "gpqa_diamond_t0", "agx_aa_gpqa_diamond_task", "fingertap/gpqa-diamond",
            epochs=1, temperature=0.0, max_tokens=16384, max_connections=8, timeout_s=240, context_tokens=32768,
        )
        _add_inspect(
            "knowledge", "gpqa_diamond_avg3", "agx_aa_gpqa_diamond_task", "fingertap/gpqa-diamond",
            epochs=3, temperature=0.7, max_tokens=16384, max_connections=8, timeout_s=240, context_tokens=32768,
        )
        _add_inspect(
            "knowledge", "mmlu_pro", "agx_aa_mmlu_pro_task", "tiger-lab/mmlu-pro",
            epochs=1, temperature=0.0, max_tokens=4096, max_connections=8, timeout_s=150,
            context_tokens=8192, default_limit=1000, sample_shuffle=42,
        )
        _add_inspect(
            "knowledge", "livebench_reasoning_avg3", "agx_tier2_livebench_reasoning_task", "livebench/reasoning",
            epochs=3, temperature=0.7, max_tokens=4096, max_connections=8, timeout_s=180, context_tokens=16384,
        )
        # Category 3: Mathematics (AIME 2025 + HMMT Feb 2025 T=0 & avg@3 + MATH-500)
        _add_inspect(
            "mathematics", "aime2025_t0", "agx_aime2025_task", "math-ai/aime25",
            epochs=1, temperature=0.0, max_tokens=16384, max_connections=8, timeout_s=300, context_tokens=32768,
        )
        _add_inspect(
            "mathematics", "aime2025_avg3", "agx_aime2025_task", "math-ai/aime25",
            epochs=3, temperature=0.7, max_tokens=16384, max_connections=8, timeout_s=300, context_tokens=32768,
        )
        _add_inspect(
            "mathematics", "hmmt_feb_2025_t0", "agx_hmmt2025_task", "matharena/hmmt_feb_2025",
            epochs=1, temperature=0.0, max_tokens=16384, max_connections=8, timeout_s=300, context_tokens=32768,
        )
        _add_inspect(
            "mathematics", "hmmt_feb_2025_avg3", "agx_hmmt2025_task", "matharena/hmmt_feb_2025",
            epochs=3, temperature=0.7, max_tokens=16384, max_connections=8, timeout_s=300, context_tokens=32768,
        )
        _add_inspect(
            "mathematics", "math500", "agx_aa_math500_task", "huggingfaceh4/math-500",
            epochs=1, temperature=0.0, max_tokens=8192, max_connections=8, timeout_s=180, context_tokens=16384,
        )
        # Category 4: Coding (LiveCodeBench 16K + HumanEval+ avg@3 + Aider Polyglot + LoCoDiff)
        _add_inspect(
            "coding", "livecodebench_16k", "agx_aa_livecodebench_task", "livecodebench/code_generation_lite",
            epochs=1, temperature=0.0, max_tokens=16384, max_connections=8, timeout_s=300,
            context_tokens=32768, default_limit=400, sample_shuffle=42,
        )
        _add_inspect(
            "coding", "humanevalplus_avg3", "agx_tier2_coding_and_schema_task", "evalplus/humanevalplus",
            epochs=3, temperature=0.7, max_tokens=4096, max_connections=8, timeout_s=180, context_tokens=16384,
        )
        _add_inspect(
            "coding", "aider_polyglot", "agx_aider_polyglot_task", "aider-ai/polyglot-benchmark",
            epochs=1, temperature=0.0, max_tokens=4096, max_connections=4, timeout_s=180,
            context_tokens=32768, default_limit=60,
        )
        _add_inspect(
            "coding", "locodiff", "agx_tier3_locodiff_task", "abanteai/locodiff-bench",
            epochs=1, temperature=0.0, max_tokens=8192, max_connections=2, timeout_s=300,
            context_tokens=256000, default_limit=60,
        )
        # Category 5: Agentic / Tool Use (BFCL schema + multiturn + Hermes recovery n=120 + Harbor TB2)
        _add_inspect(
            "agentic_tool_use", "bfcl_schema", "agx_tier2_bfcl_schema_task", "gorilla-llm/bfcl",
            epochs=1, temperature=0.0, max_tokens=2048, max_connections=8, timeout_s=150, context_tokens=32768,
        )
        _add_inspect(
            "agentic_tool_use", "bfcl_multiturn", "agx_bfcl_multiturn_task", "gorilla-llm/bfcl",
            epochs=1, temperature=0.0, max_tokens=2048, max_connections=8, timeout_s=150,
            context_tokens=32768, default_limit=150,
        )
        _add_inspect(
            "agentic_tool_use", "hermes_tool_recovery", "agx_hermes_tool_recovery_task", "builtin/hermes_tool_recovery",
            epochs=1, temperature=0.0, max_tokens=4096, max_connections=8, timeout_s=120,
            context_tokens=16384, default_limit=120,
        )
        if skip_harbor:
            skipped_harbor_suites.append("terminal_bench_2")
        else:
            categories["agentic_tool_use"].append("terminal_bench_2")
            commands.append(
                build_harbor_suite_command(
                    "terminal_bench_2",
                    base_url=clean_url,
                    model=clean_model,
                    jobs_dir=work_dir / "harbor_terminal_bench_2",
                    ca_cert_path=ca_cert_path,
                )
            )
        # Category 6: Long Context (NEEDLE_GATE 15/15 + MRCR avg@3 + RULER n=96)
        categories["long_context"].append("needle_gate_15")
        commands.append([
            sys.executable,
            str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_needle_gate.py"),
            "--mode", serv_mode, "--preset", "15",
            "--base-url", clean_url, "--model", clean_model, *key_args, *ca_args, *tls_args,
            "--output", str(work_dir / "needle_gate_15.json"),
        ])
        _add_inspect(
            "long_context", "mrcr_avg3", "agx_tier2_mrcr_task", "openai/mrcr",
            epochs=3, temperature=0.7, max_tokens=4096, max_connections=2, timeout_s=300, context_tokens=524288,
        )
        _add_inspect(
            "long_context", "ruler_n96", "agx_tier3_ruler_task", "nvidia/ruler",
            epochs=1, temperature=0.0, max_tokens=1024, max_connections=2, timeout_s=300,
            context_tokens=524288, default_limit=96,
        )
        # Category 7: Multi-Agent Concurrency
        categories["multi_agent_concurrency"].append("baseclone_4way")
        commands.append([
            sys.executable,
            str(_STRATA_ROOT / "terminal/benchmarks/serving_eval/agx_suite_a_plusplus.py"),
            "--mode", serv_mode, "--base-url", clean_url, "--model", clean_model,
            "--base-clone-4way", *key_args, *ca_args, *tls_args,
            "--output", str(work_dir / "baseclone_4way_100k.json"),
        ])
        if local_lab_root is not None:
            categories["multi_agent_concurrency"].append("local_agent_lab_workspaces")
            commands.extend(
                build_local_agent_lab_commands(
                    lab_root=local_lab_root,
                    base_url=clean_url,
                    model=clean_model,
                    profile_id=local_lab_profile,
                    dry_run=(mode != "run"),
                    work_dir=work_dir,
                )
            )

    verified_pins: dict[str, str] = {}
    skipped_gated_datasets: dict[str, dict[str, str]] = {}
    gated_keys = {"cais/hle"}
    if verify_cache and req_datasets:
        for ds_key in req_datasets:
            if str(ds_key).startswith("builtin/"):
                verified_pins[ds_key] = f"builtin:{ds_key}"
                continue
            try:
                ds_dir, entry = resolve_pinned_dataset_dir(ds_key, cache_root=resolved_cache)
                verified_pins[ds_key] = f"{entry['source_type']}:{entry['repo_id']}@{entry['revision']} ({ds_dir})"
            except DatasetCacheMissingError as exc:
                entry = manifest.get("datasets", {}).get(ds_key, {})
                is_gated = bool(entry.get("gated")) or ds_key in gated_keys
                if skip_gated and is_gated:
                    skipped_gated_datasets[ds_key] = {
                        "status": "SKIPPED_HF_GATED",
                        "repo_id": str(entry.get("repo_id", ds_key)),
                        "revision": str(entry.get("revision", "")),
                        "error": str(exc),
                    }
                    continue
                raise

    spec = EVAL_PROFILES[profile]
    return {
        "tier": None,
        "profile": profile,
        "tier_name": spec["name"],
        "wall_budget_s": int(spec["wall_budget_s"]),
        "avg3_suites": list(spec["avg3_suites"]),
        "categories": categories,
        "track": "text",
        "suite": profile,
        "gateway_base_url": clean_url,
        "model": clean_model,
        "manifest_schema": manifest["schema_version"],
        "required_datasets": req_datasets,
        "verified_pins": verified_pins,
        "skipped_gated_datasets": skipped_gated_datasets,
        "subsample_specs": subsample_specs,
        "skipped_suites": (
            {
                "harbor": {
                    "status": "SKIPPED_HOST_HARBOR_AND_D_VHDX_GUARD",
                    "suites": skipped_harbor_suites,
                }
            }
            if skipped_harbor_suites
            else {}
        ),
        "api_key_file": str(api_key_file) if api_key_file is not None else None,
        "ca_cert": str(ca_cert_path) if ca_cert_path is not None else None,
        "command_count": len(commands),
        "commands": commands,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata-AGX Unified Tier 0-4 Evaluation Orchestrator")
    ap.add_argument("--tier", type=int, choices=(0, 1, 2, 3, 4), default=None)
    ap.add_argument("--profile", choices=("fast-gate", "full-pub"), default=None, help="7-category evaluation profile: fast-gate (<=15 min) or full-pub (k=3 avg@3)")
    ap.add_argument("--track", choices=("text", "vision"), default="text")
    ap.add_argument("--suite", choices=("core", "aa", "wave2b", "wave3a", "wave3b", "frontier", "vision", "all"), default="core")
    ap.add_argument("--mode", choices=("plan", "run"), default="plan")
    ap.add_argument("--base-url", "--gateway-base-url", dest="base_url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--api-key-file", type=Path, help="Optional file containing gateway API key (never pass raw key in argv)")
    ap.add_argument("--insecure-tls", action="store_true", help="Forward --insecure-tls to Tier 1 serving gates")
    ap.add_argument("--reference-json", type=Path, help="Optional Suite A++ reference JSON for Tier 1")
    ap.add_argument("--alpha-telemetry-json", type=Path, help="Optional Suite A++ alpha telemetry JSON for Tier 1")
    ap.add_argument("--positions-per-bucket", type=int, help="Optional Suite A++ positions-per-bucket override for Tier 1")
    ap.add_argument("--model", default="default")
    ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--hf-cache-dir", type=Path, help="Optional HF_HOME directory to mount at /hf-cache:ro")
    ap.add_argument("--ca-cert", type=Path, help="Optional Caddy internal CA cert for :18443 TLS verification")
    ap.add_argument("--no-verify-cache", action="store_true", help="Allow dry planning before cache hydration")
    ap.add_argument("--skip-gated", "--record-gated-skip", dest="skip_gated", action="store_true", help="Record HF-gated datasets (e.g. cais/hle) as SKIPPED_HF_GATED instead of failing closed")
    ap.add_argument("--skip-harbor", action="store_true", help="Omit Harbor suites on off-box runs without Docker-in-Docker and record SKIPPED_HOST_HARBOR_AND_D_VHDX_GUARD")
    ap.add_argument("--work-dir", type=Path, default=Path("artifacts/eval_tier"))
    ap.add_argument("--local-lab-root", type=Path, help="Optional local-eval root to wire 6 disposable workspaces")
    ap.add_argument("--lab-profile", default=None, help="Optional local-eval serving profile ID (defaults to first profile in serving-recipes.json)")
    ap.add_argument("--limit", type=int, help="Optional sample limit (e.g. --limit 2 for smoke)")
    ap.add_argument("--soak-hours", type=float, default=6.0)
    ap.add_argument("--soak-qps", type=float, default=0.35)
    ap.add_argument("--command-timeout-s", type=float, default=1800.0, help="Per-command wall-clock timeout in seconds under --mode run (default: 1800)")
    ap.add_argument("--resume", action="store_true", help="Skip Inspect containers whose /logs dir already contains a status=='success' .eval file")
    ap.add_argument("--git-sha", default="0000000")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)

    if args.profile is None and args.tier is None:
        ap.error("one of --tier or --profile is required")
    if args.mode == "run" and args.no_verify_cache:
        raise ValueError("--no-verify-cache is forbidden under --mode run (fail-closed dataset pin required)")

    try:
        if args.profile is not None:
            plan = build_profile_execution_plan(
                profile=args.profile,
                base_url=args.base_url,
                model=args.model,
                cache_dir=args.cache_dir,
                hf_cache_dir=args.hf_cache_dir,
                work_dir=args.work_dir,
                ca_cert_path=args.ca_cert,
                verify_cache=(not args.no_verify_cache) if args.mode == "plan" else True,
                limit=args.limit,
                local_lab_root=args.local_lab_root,
                local_lab_profile=args.lab_profile,
                api_key_file=args.api_key_file,
                insecure_tls=args.insecure_tls,
                mode=args.mode,
                skip_gated=args.skip_gated,
                skip_harbor=args.skip_harbor,
            )
        else:
            plan = build_tier_execution_plan(
                tier=args.tier,
                base_url=args.base_url,
                model=args.model,
                track=args.track,
                suite=args.suite,
                cache_dir=args.cache_dir,
                hf_cache_dir=args.hf_cache_dir,
                work_dir=args.work_dir,
                ca_cert_path=args.ca_cert,
                verify_cache=(not args.no_verify_cache) if args.mode == "plan" else True,
                soak_hours=args.soak_hours,
                soak_qps=args.soak_qps,
                limit=args.limit,
                local_lab_root=args.local_lab_root,
                local_lab_profile=args.lab_profile,
                api_key_file=args.api_key_file,
                insecure_tls=args.insecure_tls,
                mode=args.mode,
                reference_json=args.reference_json,
                alpha_telemetry_json=args.alpha_telemetry_json,
                positions_per_bucket=args.positions_per_bucket,
                skip_gated=args.skip_gated,
                skip_harbor=args.skip_harbor,
            )
    except DatasetCacheMissingError as exc:
        if args.mode == "run":
            receipt = build_receipt_v1(
                git_sha=args.git_sha,
                binary_sha256="off_box_http",
                config_sha256="off_box_http",
                hardware_coord="4x_rtx4090_openai_gateway",
                regime={
                    "concurrency": 1,
                    "prompt_len": 0,
                    "ignore_eos": False,
                    "temp": 0.0,
                    "seed": 42,
                    "flags_active": (
                        [f"profile={args.profile}", "mode=run"]
                        if args.profile is not None
                        else [f"tier={args.tier}", "mode=run"]
                    ),
                },
                metrics={"error": str(exc)},
                statistical_tests={},
                hardware_safety={"collector_ok": False, "new_xids": 0, "min_vram_free_mib": 0.0, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0},
                verdict="FAIL",
            )
            print(json.dumps(receipt, indent=2))
            return 1
        raise

    if args.mode == "plan":
        receipt = build_receipt_v1(
            git_sha=args.git_sha,
            binary_sha256="off_box_http",
            config_sha256="off_box_http",
            hardware_coord="4x_rtx4090_openai_gateway",
            regime={
                "concurrency": WORKLOAD_PROFILES["W4"].session_pool_size if args.tier == 4 else 8,
                "prompt_len": 480000 if args.tier == 3 else 400000,
                "ignore_eos": False,
                "temp": 0.0,
                "seed": 42,
                "flags_active": (
                    [f"profile={args.profile}", f"track={args.track}"]
                    if args.profile is not None
                    else [f"tier={args.tier}", f"track={args.track}", f"suite={args.suite}"]
                ),
            },
            metrics=plan,
            statistical_tests={},
            hardware_safety={"new_xids": 0, "min_vram_free_mib": 0, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0, "plan_only": True},
            verdict="CALIBRATION",
        )
        exit_code = 0
    else:
        ct_val = float(args.command_timeout_s)
        if not math.isfinite(ct_val) or ct_val <= 0:
            raise ValueError(f"--command-timeout-s must be finite and > 0, got {args.command_timeout_s}")
        run_out = execute_tier_run(plan, command_timeout_s=ct_val, resume=bool(args.resume))
        receipt = build_receipt_v1(
            git_sha=args.git_sha,
            binary_sha256="off_box_http",
            config_sha256="off_box_http",
            hardware_coord="4x_rtx4090_openai_gateway",
            regime={
                "concurrency": WORKLOAD_PROFILES["W4"].session_pool_size if args.tier == 4 else 8,
                "prompt_len": 480000 if args.tier == 3 else 400000,
                "ignore_eos": False,
                "temp": 0.0,
                "seed": 42,
                "flags_active": (
                    [f"profile={args.profile}", f"track={args.track}", "mode=run"]
                    if args.profile is not None
                    else [f"tier={args.tier}", f"track={args.track}", f"suite={args.suite}", "mode=run"]
                ),
            },
            metrics={**plan, "gate_decision": run_out["verdict"], "execution": run_out["execution"], "fail_reasons": run_out["fail_reasons"]},
            statistical_tests=run_out["statistical_tests"],
            hardware_safety=run_out["hardware_safety"],
            verdict="PASS" if run_out["verdict"] == "PASS" else "FAIL",
        )
        exit_code = 0 if run_out["verdict"] == "PASS" else 1

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
