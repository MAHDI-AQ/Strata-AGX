#!/usr/bin/env python3
"""Unified 2026 Hard Frontier & Agentic Evaluation Pack Orchestrator.

Wraps official upstream Inspect AI (`inspect eval`) and Harbor (`harbor run`) commands
for the 2026 contamination-resistant suite:
- Harbor Terminal-Bench 2.0 (full 89-task)
- Harbor SWE-bench Verified & SWE-bench Live
- Humanity's Last Exam (`HLE`, text-only subset)
- AIME 2026 (`math-ai/aime26` / `matharena/aime_2026`)
- tau2-bench (`inspect_evals/tau2_{airline,retail,telecom}`)
- LiveCodeBench fresh post-cutoff split
- Full Aider Polyglot (6 languages, up to 225 tasks)
- LoCoDiff (`max_tokens=8192`)

Collects canonical 9-field per-case token telemetry from Inspect `.eval` ZIPs and
Harbor trial logs, with optional `inspect-scout` transcript auditing and local-first
`trackio` SQLite logging.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.eval_harness.dataset_loader import (
    DatasetCacheMissingError,
    assert_no_banned_model_identifier,
    resolve_pinned_dataset_dir,
)
from benchmarks.eval_harness.harbor_runner import (
    STATIC_TMUX_ENV_VAR,
    audit_trajectories_for_wan_cheating,
    build_harbor_docker_command,
    build_harbor_host_command,
    default_airgap_for_dataset,
    parse_harbor_job_results_with_telemetry,
)
from benchmarks.eval_harness.inspect_tasks import (
    FRONTIER_2026_SUITE_SPECS,
    build_inspect_docker_command,
)
from benchmarks.eval_harness.scout_audit import audit_log_dir
from benchmarks.eval_harness.token_telemetry import (
    CaseTokenTelemetry,
    extract_from_inspect_eval_zip,
    summarize_suite_telemetry,
)
from benchmarks.eval_harness.trackio_logger import TrackioArmLogger
from benchmarks.serving_eval.agx_stateful_goodput_sweep import validate_gateway_base_url

DEFAULT_FRONTIER_SUITES: tuple[str, ...] = tuple(FRONTIER_2026_SUITE_SPECS.keys())


def build_frontier_2026_plan(
    *,
    base_url: str,
    model: str,
    work_dir: Path = Path("artifacts/frontier_eval"),
    cache_dir: Path | None = None,
    suites: Sequence[str] | None = None,
    harbor_execution_mode: str = "docker",
    ca_cert_path: Path | None = None,
    verify_cache: bool = False,
    skip_gated: bool = True,
    min_lcb_date: str = "2025-05-01",
    limit: int | None = None,
    airgap_agent_container: bool | None = None,
    static_tmux_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build hardened official Inspect AI & Harbor commands for the 2026 frontier suite."""
    clean_url = validate_gateway_base_url(base_url)
    clean_model = assert_no_banned_model_identifier(model)
    resolved_cache = cache_dir or Path(os.environ.get("AGX_DATASET_CACHE_DIR", "~/.cache/strata-eval")).expanduser()
    selected = tuple(suites) if suites else DEFAULT_FRONTIER_SUITES
    for name in selected:
        if name not in FRONTIER_2026_SUITE_SPECS:
            raise KeyError(f"Unknown frontier suite {name!r}; expected one of {sorted(FRONTIER_2026_SUITE_SPECS)}")

    if harbor_execution_mode not in ("docker", "host"):
        raise ValueError(f"harbor_execution_mode must be 'docker' or 'host', got {harbor_execution_mode!r}")

    commands: list[dict[str, Any]] = []
    skipped_gated: dict[str, str] = {}
    verified_pins: dict[str, str] = {}

    for name in selected:
        spec = FRONTIER_2026_SUITE_SPECS[name]
        ds_key = str(spec["dataset"])
        runner = str(spec["runner"])

        if runner == "harbor":
            n_tasks = int(limit) if limit is not None else int(spec["n_tasks"])
            jobs_dir = work_dir / f"harbor_{name}"
            eff_airgap = (
                bool(spec.get("airgap_agent_container", default_airgap_for_dataset(ds_key, suite_name=name)))
                if airgap_agent_container is None
                else bool(airgap_agent_container)
            )
            if harbor_execution_mode == "host":
                cmd = build_harbor_host_command(
                    dataset_or_path=ds_key,
                    base_url=clean_url,
                    model=clean_model,
                    jobs_dir=jobs_dir,
                    concurrency=int(spec["concurrency"]),
                    timeout_s=int(spec["timeout_s"]),
                    attempt_timeout_s=int(spec["attempt_timeout_s"]),
                    max_tokens=int(spec["max_tokens"]),
                    n_tasks=n_tasks,
                    airgap_agent_container=eff_airgap,
                    static_tmux_path=static_tmux_path,
                )
            else:
                cmd = build_harbor_docker_command(
                    dataset_or_path=ds_key,
                    base_url=clean_url,
                    model=clean_model,
                    jobs_dir=jobs_dir,
                    concurrency=int(spec["concurrency"]),
                    timeout_s=int(spec["timeout_s"]),
                    attempt_timeout_s=min(300, int(spec["attempt_timeout_s"])),
                    max_tokens=int(spec["max_tokens"]),
                    n_tasks=n_tasks,
                    ca_cert_path=ca_cert_path,
                    airgap_agent_container=eff_airgap,
                    static_tmux_path=static_tmux_path,
                )
            commands.append(
                {
                    "suite": name,
                    "runner": "harbor",
                    "dataset": ds_key,
                    "max_tokens": int(spec["max_tokens"]),
                    "n_tasks": n_tasks,
                    "airgap_agent_container": eff_airgap,
                    "log_dir": str(jobs_dir),
                    "cmd": cmd,
                }
            )
            continue

        if verify_cache:
            try:
                ds_dir, entry = resolve_pinned_dataset_dir(ds_key, cache_root=resolved_cache)
                verified_pins[ds_key] = f"{entry['source_type']}:{entry['repo_id']}@{entry['revision']} ({ds_dir})"
            except DatasetCacheMissingError as exc:
                if skip_gated and bool(spec.get("gated")):
                    skipped_gated[name] = f"SKIPPED_HF_GATED: {exc}"
                    continue
                raise

        eff_limit = int(limit) if limit is not None else int(spec["default_limit"])
        extra_args: list[str] = []
        if name == "tau2_bench":
            user_model = clean_model if clean_model.startswith(("openai/", "openai-api/")) else f"openai/{clean_model}"
            extra_args.extend(["--model-role", f"user={user_model}"])
        elif name == "livecodebench_fresh":
            extra_args.extend(["-T", f"min_contest_date={min_lcb_date}"])

        builtin_targets = spec.get("builtin_targets")
        targets = tuple(builtin_targets) if builtin_targets else (str(spec["task_target"]),)
        for idx, target in enumerate(targets):
            sub_label = f"{name}_{idx}" if len(targets) > 1 else name
            log_dir = work_dir / f"inspect_{sub_label}"
            cmd = build_inspect_docker_command(
                task_target=target,
                base_url=clean_url,
                model=clean_model,
                cache_dir=resolved_cache,
                log_dir=log_dir,
                max_connections=int(spec["max_connections"]),
                temperature=float(spec["temperature"]),
                epochs=int(spec["epochs"]),
                seed=42,
                timeout_s=int(spec["timeout_s"]),
                attempt_timeout_s=int(spec["timeout_s"]),
                max_retries=1,
                max_tokens=int(spec["max_tokens"]),
                limit=eff_limit,
                extra_inspect_args=extra_args,
                context_tokens=int(spec["context_tokens"]),
                ca_cert_path=ca_cert_path,
            )
            commands.append(
                {
                    "suite": sub_label,
                    "runner": "inspect",
                    "dataset": ds_key,
                    "max_tokens": int(spec["max_tokens"]),
                    "limit": eff_limit,
                    "log_dir": str(log_dir),
                    "cmd": cmd,
                }
            )

    return {
        "schema_version": "agx-frontier-2026-plan/v1",
        "gateway_base_url": clean_url,
        "model": clean_model,
        "suites": list(selected),
        "verified_pins": verified_pins,
        "skipped_gated": skipped_gated,
        "command_count": len(commands),
        "commands": commands,
    }


def collect_frontier_telemetry(work_dir: Path) -> dict[str, Any]:
    """Scan Inspect `.eval` ZIPs and Harbor trial dirs under `work_dir` into canonical telemetry."""
    if not work_dir.is_dir():
        raise FileNotFoundError(f"Work directory does not exist: {work_dir}")

    by_suite: dict[str, list[CaseTokenTelemetry]] = {}

    for eval_path in sorted(work_dir.rglob("*.eval")):
        recs = extract_from_inspect_eval_zip(eval_path)
        for r in recs:
            by_suite.setdefault(r.suite or eval_path.parent.name, []).append(r)

    work_root = work_dir.resolve()
    candidate_harbor_dirs: set[Path] = set()
    for rf in sorted(work_dir.rglob("result.json")):
        rf_resolved = rf.resolve()
        if rf_resolved.parent == work_root:
            continue
        try:
            payload = json.loads(rf_resolved.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, Mapping):
            continue
        # Skip Harbor job-level summary files (`stats` without trial_name/task_name).
        if not payload.get("trial_name") and not payload.get("task_name") and "stats" in payload:
            continue
        candidate_harbor_dirs.add(rf_resolved.parent.parent)

    # Deduplicate so no ancestor directory is parsed alongside a nested job directory.
    harbor_dirs = sorted(
        d
        for d in candidate_harbor_dirs
        if not any(other != d and other.is_relative_to(d) for other in candidate_harbor_dirs)
    )
    for jdir in harbor_dirs:
        try:
            results = parse_harbor_job_results_with_telemetry(jdir)
        except Exception:
            continue
        suite_name = jdir.name
        for row in results:
            by_suite.setdefault(suite_name, []).append(
                CaseTokenTelemetry(
                    task_id=str(row["task_id"]),
                    suite=suite_name,
                    prompt_tokens=int(row["prompt_tokens"]),
                    cached_tokens=int(row["cached_tokens"]),
                    completion_tokens=int(row["completion_tokens"]),
                    reasoning_tokens=int(row["reasoning_tokens"]),
                    visible_tokens=int(row["visible_tokens"]),
                    finish_reason=str(row["finish_reason"]),
                    truncated=bool(row["truncated"]),
                    wall_ms=float(row["wall_ms"]),
                    episodes=int(row["episodes"]),
                    passed=bool(row["passed"]),
                )
            )

    summaries = {suite: summarize_suite_telemetry(recs) for suite, recs in sorted(by_suite.items())}
    all_records = [r.to_dict() for recs in by_suite.values() for r in recs]
    return {
        "schema_version": "agx-frontier-telemetry/v1",
        "work_dir": str(work_dir),
        "n_suites": len(summaries),
        "n_cases": len(all_records),
        "suite_summaries": summaries,
        "cases": all_records,
    }


def collect_and_report(
    work_dir: Path,
    *,
    run_scout: bool = False,
    log_trackio: bool = False,
    trackio_project: str = "strata-frontier-eval",
    trackio_run_name: str | None = None,
    trackio_dir: Path | str | None = None,
    model: str = "default",
    audit_wan: bool = False,
) -> dict[str, Any]:
    """Collect telemetry and optionally run `inspect-scout` audit, WAN anti-cheat audit, + `trackio` SQLite logging."""
    telemetry = collect_frontier_telemetry(work_dir)
    out: dict[str, Any] = {"telemetry": telemetry}

    if audit_wan:
        out["wan_audit"] = audit_trajectories_for_wan_cheating(work_dir)

    if run_scout:
        out["scout_audit"] = audit_log_dir(work_dir, model=model if model != "default" else None)

    if log_trackio:
        flat_metrics: dict[str, Any] = {
            "n_suites": telemetry["n_suites"],
            "n_cases": telemetry["n_cases"],
        }
        for s_name, s_stats in telemetry["suite_summaries"].items():
            for k in ("cache_hit_rate", "reasoning_share", "truncated_rate", "completion_tokens_total", "solved_count"):
                flat_metrics[f"{s_name}/{k}"] = s_stats[k]
        with TrackioArmLogger(
            project=trackio_project,
            run_name=trackio_run_name or work_dir.name,
            config={"model": model, "work_dir": str(work_dir)},
            trackio_dir=trackio_dir,
        ) as logger:
            logged = logger.log(flat_metrics)
            out["trackio"] = {"db_path": str(logger.db_path), **logged}

    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="2026 Hard Frontier & Agentic Eval Pack Orchestrator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Emit hardened Inspect AI & Harbor commands as JSON")
    p_plan.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "https://127.0.0.1:18443/v1"))
    p_plan.add_argument("--model", required=True)
    p_plan.add_argument("--work-dir", type=Path, default=Path("artifacts/frontier_eval"))
    p_plan.add_argument("--cache-dir", type=Path, default=None)
    p_plan.add_argument("--suites", default="", help="Comma-separated suite subset (default: all)")
    p_plan.add_argument("--harbor-mode", choices=("docker", "host"), default="docker")
    p_plan.add_argument("--ca-cert", type=Path, default=None)
    p_plan.add_argument("--verify-cache", action="store_true")
    p_plan.add_argument("--limit", type=int, default=None)
    p_plan.add_argument(
        "--airgap-agent-container",
        dest="airgap_agent_container",
        action="store_true",
        default=None,
        help="Force `services.main.network_mode: none` air-gap on Harbor task containers.",
    )
    p_plan.add_argument(
        "--no-airgap-agent-container",
        dest="airgap_agent_container",
        action="store_false",
        help="Disable Harbor task container air-gap (default: enabled for SWE-bench, disabled for TB2).",
    )
    p_plan.add_argument(
        "--static-tmux-path",
        default=None,
        help=f"Optional host static tmux binary path bind-mounted read-only to /usr/local/bin/tmux (env: {STATIC_TMUX_ENV_VAR}).",
    )
    p_plan.add_argument("--output", type=Path, default=None)

    p_col = sub.add_parser("collect", help="Aggregate per-case token telemetry (+ optional scout/trackio)")
    p_col.add_argument("--work-dir", type=Path, required=True)
    p_col.add_argument("--model", default="default")
    p_col.add_argument("--scout", action="store_true")
    p_col.add_argument("--audit-wan", action="store_true")
    p_col.add_argument("--trackio", action="store_true")
    p_col.add_argument("--trackio-project", default="strata-frontier-eval")
    p_col.add_argument("--trackio-name", default=None)
    p_col.add_argument("--trackio-dir", default=None)
    p_col.add_argument("--output", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "plan":
        suites = [s.strip() for s in args.suites.split(",") if s.strip()] or None
        payload = build_frontier_2026_plan(
            base_url=args.base_url,
            model=args.model,
            work_dir=args.work_dir,
            cache_dir=args.cache_dir,
            suites=suites,
            harbor_execution_mode=args.harbor_mode,
            ca_cert_path=args.ca_cert,
            verify_cache=args.verify_cache,
            limit=args.limit,
            airgap_agent_container=args.airgap_agent_container,
            static_tmux_path=args.static_tmux_path,
        )
    else:
        payload = collect_and_report(
            args.work_dir,
            run_scout=args.scout,
            log_trackio=args.trackio,
            trackio_project=args.trackio_project,
            trackio_run_name=args.trackio_name,
            trackio_dir=args.trackio_dir,
            model=args.model,
            audit_wan=args.audit_wan,
        )

    text = json.dumps(payload, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
