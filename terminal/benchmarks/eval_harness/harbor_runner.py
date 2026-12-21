#!/usr/bin/env python3
"""Off-Box Harbor Agentic Benchmark Runner (`harbor==0.27.0`) for Strata-AGX Tier 2/3.

Wraps `harbor run` inside `mf-agx-eval-offbox:py312` for multi-step terminal/SWE coding
tasks (`Terminal-Bench 2.0`, `SWE-bench Verified`) routed strictly through the OpenAI-compatible
gateway (`:18443/v1` or `:10150/v1`), never `:8096` and never any banned model.
Enforces Docker capability/resource hardening, strict network isolation, bounded
per-request timeouts (`<=300s`), and `docker kill` cleanup on outer host timeout.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.eval_harness.dataset_loader import assert_no_banned_model_identifier
from benchmarks.eval_harness.inspect_tasks import (
    DOCKER_HARDENING_FLAGS,
    resolve_gateway_ca_cert,
    run_docker_command_bounded,
)
from benchmarks.eval_harness.token_telemetry import extract_from_harbor_trial
from benchmarks.serving_eval.agx_stateful_goodput_sweep import validate_gateway_base_url

DEFAULT_OFFBOX_IMAGE = "mf-agx-eval-offbox:py312"


def build_harbor_docker_command(
    *,
    dataset_or_path: str,
    base_url: str,
    model: str,
    jobs_dir: Path,
    concurrency: int = 4,
    timeout_s: int = 300,
    attempt_timeout_s: int = 300,
    max_retries: int = 1,
    max_tokens: int = 4096,
    n_tasks: int | None = None,
    network_none: bool = False,
    container_name: str | None = None,
    env_file: Path | None = None,
    ca_cert_path: Path | None = None,
    agent: str = "terminus-2",
    docker_image: str = DEFAULT_OFFBOX_IMAGE,
    allow_isolated_test_port: bool = False,
) -> list[str]:
    """Construct hardened off-box `docker run ... harbor run` command with zero secrets in argv."""
    clean_url = validate_gateway_base_url(
        base_url,
        allow_isolated_test_port=bool(allow_isolated_test_port),
    )
    clean_model = assert_no_banned_model_identifier(model)
    harbor_model = clean_model if clean_model.startswith(("openai/", "openai-api/")) else f"openai/{clean_model}"
    assert_no_banned_model_identifier(harbor_model)

    if not (1 <= int(timeout_s) <= 300):
        raise ValueError(f"Harbor per-request timeout_s must be in [1, 300], got {timeout_s}")
    if not (1 <= int(attempt_timeout_s) <= 300):
        raise ValueError(f"Harbor attempt_timeout_s must be in [1, 300], got {attempt_timeout_s}")
    if not (0 <= int(max_retries) <= 1):
        raise ValueError(f"Harbor max_retries must be in [0, 1], got {max_retries}")
    if int(max_tokens) < 1:
        raise ValueError(f"Harbor max_tokens must be >= 1, got {max_tokens}")

    cmd = [
        "docker",
        "run",
        "--rm",
        *DOCKER_HARDENING_FLAGS,
        "--network",
        "none" if network_none else "bridge",
        *(["--name", container_name] if container_name else []),
        "-e",
        f"OPENAI_BASE_URL={clean_url}",
        "-e",
        f"OPENAI_API_BASE={clean_url}",
        "-v",
        f"{jobs_dir.resolve()}:/jobs",
    ]
    resolved_ca = resolve_gateway_ca_cert(ca_cert_path)
    if resolved_ca is not None:
        cmd.extend([
            "-v",
            f"{resolved_ca.resolve()}:/etc/ssl/certs/gateway-ca.crt:ro",
        ])
    if env_file is not None:
        cmd.extend(["--env-file", str(env_file.resolve())])
    timeout_mult = round(min(1.0, float(timeout_s) / 300.0), 4)
    agent_mult = round(min(1.0, float(attempt_timeout_s) / 300.0), 4)
    harbor_argv = [
        "harbor",
        "run",
        "--dataset",
        dataset_or_path,
        "--agent",
        str(agent),
        "--model",
        harbor_model,
        "--base-url",
        clean_url,
        "--api-key-name",
        "OPENAI_API_KEY",
        "--n-concurrent",
        str(int(concurrency)),
        "--max-retries",
        str(int(max_retries)),
        "--timeout-multiplier",
        str(timeout_mult),
        "--agent-timeout-multiplier",
        str(agent_mult),
        *(["--ae", "SSL_CERT_FILE=/tmp/combined-ca.crt", "--ae", "REQUESTS_CA_BUNDLE=/tmp/combined-ca.crt"] if resolved_ca is not None else []),
        *(["--n-tasks", str(int(n_tasks))] if n_tasks is not None else []),
        "--jobs-dir",
        "/jobs",
    ]
    if resolved_ca is not None:
        cmd.extend([
            docker_image,
            "sh",
            "-c",
            "cat /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/gateway-ca.crt > /tmp/combined-ca.crt "
            "&& export SSL_CERT_FILE=/tmp/combined-ca.crt REQUESTS_CA_BUNDLE=/tmp/combined-ca.crt "
            'AGX_GATEWAY_CA_CERT=/tmp/combined-ca.crt && exec "$@"',
            "_",
            *harbor_argv,
        ])
    else:
        cmd.extend([docker_image, *harbor_argv])
    return cmd


def parse_harbor_job_results(
    job_dir: Path,
    *,
    include_telemetry: bool = False,
) -> list[dict[str, Any]]:
    """Parse Harbor trial `result.json` trajectories into paired deterministic `pass@1` & wall-time rows.

    When `include_telemetry=True`, includes the full 9-field canonical token telemetry contract
    (`prompt_tokens`, `cached_tokens`, `completion_tokens`, `reasoning_tokens`, `visible_tokens`,
    `finish_reason`, `truncated`, `wall_ms`, `episodes`).
    """
    result_files = sorted(job_dir.rglob("result.json"))
    if not result_files:
        raise FileNotFoundError(f"No Harbor trial result.json files found under {job_dir}")

    parsed: list[dict[str, Any]] = []
    for rf in result_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            continue
        if not data.get("trial_name") and not data.get("task_name") and "stats" in data:
            continue
        raw_tid = data.get("task_name")
        if not raw_tid:
            tid_obj = data.get("task_id")
            if isinstance(tid_obj, Mapping):
                raw_tid = tid_obj.get("path") or tid_obj.get("name")
            else:
                raw_tid = tid_obj
        task_id = str(raw_tid or data.get("trial_name") or rf.parent.name)
        reward = data.get("reward")
        vr = data.get("verifier_result")
        if reward is None and isinstance(vr, Mapping):
            rewards_map = vr.get("rewards")
            if isinstance(rewards_map, Mapping):
                reward = rewards_map.get("reward")
            if reward is None:
                reward = vr.get("reward")
        passed = bool(data.get("resolved") is True or (isinstance(reward, (int, float)) and float(reward) >= 1.0))
        wall_val = data.get("duration_sec") or data.get("wall_time_s")
        if wall_val is not None:
            wall_s = float(wall_val)
        elif data.get("started_at") and data.get("finished_at"):
            try:
                t0 = datetime.fromisoformat(str(data["started_at"]).replace("Z", "+00:00"))
                t1 = datetime.fromisoformat(str(data["finished_at"]).replace("Z", "+00:00"))
                wall_s = max(1e-3, (t1 - t0).total_seconds())
            except ValueError:
                wall_s = 1.0
        else:
            wall_s = 1.0
        eff_wall_s = max(1e-3, wall_s)
        row: dict[str, Any] = {
            "task_id": task_id,
            "passed": passed,
            "wall_s": eff_wall_s,
        }
        if include_telemetry:
            traj_data: Mapping[str, Any] | None = None
            traj_path = rf.parent / "agent" / "trajectory.json"
            if traj_path.is_file():
                try:
                    loaded_traj = json.loads(traj_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_traj, Mapping):
                        traj_data = loaded_traj
                except Exception:
                    traj_data = None
            tel = extract_from_harbor_trial(data, trajectory_data=traj_data, suite=job_dir.name)
            row.update(
                {
                    "prompt_tokens": tel.prompt_tokens,
                    "cached_tokens": tel.cached_tokens,
                    "completion_tokens": tel.completion_tokens,
                    "reasoning_tokens": tel.reasoning_tokens,
                    "visible_tokens": tel.visible_tokens,
                    "finish_reason": tel.finish_reason,
                    "truncated": tel.truncated,
                    "wall_ms": round(eff_wall_s * 1000.0, 3) if tel.wall_ms <= 0.0 else tel.wall_ms,
                    "episodes": tel.episodes,
                }
            )
        parsed.append(row)
    if not parsed:
        raise ValueError(f"Harbor job directory {job_dir} contained zero valid trial results")
    return parsed


def parse_harbor_job_results_with_telemetry(job_dir: Path) -> list[dict[str, Any]]:
    """Parse Harbor trial `result.json` (+ sibling `agent/trajectory.json`) with full token telemetry."""
    return parse_harbor_job_results(job_dir, include_telemetry=True)


def run_harbor_suite(
    *,
    dataset_or_path: str,
    base_url: str,
    model: str,
    jobs_dir: Path,
    concurrency: int = 4,
    request_timeout_s: int = 300,
    attempt_timeout_s: int = 300,
    max_retries: int = 1,
    max_tokens: int = 4096,
    n_tasks: int | None = None,
    network_none: bool = False,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    docker_image: str = DEFAULT_OFFBOX_IMAGE,
    timeout_s: float = 1800.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    """Execute Harbor benchmark job inside `mf-agx-eval-offbox:py312` with bounded wall timeout & docker kill."""
    jobs_dir.mkdir(parents=True, exist_ok=True)
    env_path: Path | None = None
    cname = f"agx-harbor-{uuid.uuid4().hex[:8]}"
    try:
        if api_key:
            fd, raw_tmp = tempfile.mkstemp(prefix="agx_harbor_env_", suffix=".env")
            os.close(fd)
            env_path = Path(raw_tmp)
            env_path.write_text(f"OPENAI_API_KEY={api_key}\n", encoding="utf-8")

        cmd = build_harbor_docker_command(
            dataset_or_path=dataset_or_path,
            base_url=base_url,
            model=model,
            jobs_dir=jobs_dir,
            concurrency=concurrency,
            timeout_s=request_timeout_s,
            attempt_timeout_s=attempt_timeout_s,
            max_retries=max_retries,
            max_tokens=max_tokens,
            n_tasks=n_tasks,
            network_none=network_none,
            container_name=cname,
            env_file=env_path,
            ca_cert_path=ca_cert_path,
            docker_image=docker_image,
        )
        proc = run_docker_command_bounded(
            cmd,
            container_name=cname,
            timeout_s=timeout_s,
            runner=runner,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"harbor container exited {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
    finally:
        if env_path is not None and env_path.exists():
            try:
                env_path.unlink()
            except OSError:
                pass

    return parse_harbor_job_results(jobs_dir)
HARBOR_SUITE_SPECS: dict[str, dict[str, Any]] = {
    "terminal_bench_2": {
        "dataset_or_path": "terminal-bench@2.0",
        "n_tasks": 30,
        "concurrency": 4,
        "timeout_s": 300,
        "attempt_timeout_s": 600,
        "max_tokens": 4096,
        "wave": "3B",
    },
    "terminal_bench_2_full": {
        "dataset_or_path": "terminal-bench@2.0",
        "n_tasks": 89,
        "concurrency": 4,
        "timeout_s": 300,
        "attempt_timeout_s": 600,
        "max_tokens": 4096,
        "wave": "3B",
    },
    "swe_bench_verified": {
        "dataset_or_path": "princeton-nlp/SWE-bench_Verified",
        "n_tasks": 50,
        "concurrency": 4,
        "timeout_s": 300,
        "attempt_timeout_s": 300,
        "max_tokens": 4096,
        "wave": "3B",
    },
    "swe_bench_verified_full": {
        "dataset_or_path": "princeton-nlp/SWE-bench_Verified",
        "n_tasks": 500,
        "concurrency": 4,
        "timeout_s": 300,
        "attempt_timeout_s": 600,
        "max_tokens": 8192,
    },
    "swe_bench_live": {
        "dataset_or_path": "SWE-bench-Live/SWE-bench-Live",
        "n_tasks": 50,
        "concurrency": 4,
        "timeout_s": 300,
        "attempt_timeout_s": 600,
        "max_tokens": 8192,
    },
    "swe_bench_live_full": {
        "dataset_or_path": "SWE-bench-Live/SWE-bench-Live",
        "n_tasks": 300,
        "concurrency": 4,
        "timeout_s": 300,
        "attempt_timeout_s": 600,
        "max_tokens": 8192,
    },
}


_GIB = 1024 ** 3


def enforce_harbor_disk_guard(
    *,
    jobs_dir: Path,
    d_drive: Path = Path("D:/"),
    c_drive: Path = Path("C:/"),
    d_soft_gib: float = 45.0,
    d_hard_gib: float = 30.0,
    c_soft_gib: float = 18.0,
    c_hard_gib: float = 12.0,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
    docker_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, float]:
    """Check `D:\\` & `C:\\` free space; soft-prune Harbor containers or abort (`ABORTED_DISK_GUARD`)."""
    checked: dict[str, float] = {}
    soft_triggered = False

    targets: list[tuple[str, Path, float, float]] = []
    if d_drive.exists():
        targets.append(("D", d_drive, d_soft_gib, d_hard_gib))
    if c_drive.exists():
        targets.append(("C", c_drive, c_soft_gib, c_hard_gib))
    if not targets:
        targets.append(("jobs", jobs_dir, d_soft_gib, d_hard_gib))

    for label, path, soft_gib, hard_gib in targets:
        usage = disk_usage_fn(path)
        free_gib = float(usage.free) / _GIB
        checked[label] = round(free_gib, 2)
        if free_gib < hard_gib:
            raise RuntimeError(
                f"ABORTED_DISK_GUARD: {label} free space {free_gib:.2f} GiB < {hard_gib:.1f} GiB hard limit"
            )
        if free_gib < soft_gib:
            soft_triggered = True

    if soft_triggered:
        for prune_cmd in (
            ["docker", "container", "prune", "-f", "--filter", "label=agx.runner=harbor"],
            ["docker", "image", "prune", "-f"],
        ):
            try:
                docker_runner(prune_cmd, capture_output=True, text=True, timeout=15.0, check=False)
            except Exception:
                pass
    return checked


def build_harbor_host_command(
    *,
    dataset_or_path: str,
    base_url: str,
    model: str,
    jobs_dir: Path,
    concurrency: int = 4,
    timeout_s: int = 300,
    attempt_timeout_s: int = 600,
    max_retries: int = 1,
    max_tokens: int = 4096,
    n_tasks: int | None = 30,
    agent: str = "terminus-2",
    harbor_bin: str = "harbor",
    dry_run: bool = False,
    allow_isolated_test_port: bool = False,
) -> list[str]:
    """Construct native Windows/host `harbor run` command (outside `--network none`, zero secrets in argv)."""
    clean_url = validate_gateway_base_url(
        base_url,
        allow_isolated_test_port=bool(allow_isolated_test_port),
    )
    clean_model = assert_no_banned_model_identifier(model)
    harbor_model = clean_model if clean_model.startswith(("openai/", "openai-api/")) else f"openai/{clean_model}"
    assert_no_banned_model_identifier(harbor_model)

    if not (1 <= int(timeout_s) <= 900):
        raise ValueError(f"Harbor per-request timeout_s must be in [1, 900], got {timeout_s}")
    if not (60 <= int(attempt_timeout_s) <= 900):
        raise ValueError(f"Harbor attempt_timeout_s must be in [60, 900], got {attempt_timeout_s}")
    if not (0 <= int(max_retries) <= 1):
        raise ValueError(f"Harbor max_retries must be in [0, 1], got {max_retries}")
    if int(max_tokens) < 1:
        raise ValueError(f"Harbor max_tokens must be >= 1, got {max_tokens}")

    timeout_mult = round(min(3.0, float(timeout_s) / 300.0), 4)
    agent_mult = round(min(3.0, float(attempt_timeout_s) / 300.0), 4)
    return [
        harbor_bin,
        "run",
        "--dataset",
        dataset_or_path,
        "--agent",
        str(agent),
        "--model",
        harbor_model,
        "--base-url",
        clean_url,
        "--api-key-name",
        "OPENAI_API_KEY",
        "--n-concurrent",
        str(int(concurrency)),
        "--max-retries",
        str(int(max_retries)),
        "--timeout-multiplier",
        str(timeout_mult),
        "--agent-timeout-multiplier",
        str(agent_mult),
        *(["--n-tasks", str(int(n_tasks))] if n_tasks is not None else []),
        *(["--dry-run"] if dry_run else []),
        "--jobs-dir",
        str(jobs_dir.resolve()),
    ]


def _kill_proc_tree_safe(proc: subprocess.Popen[str]) -> None:
    self_pid = os.getpid()
    parent_pid = os.getppid()
    if proc.pid in (self_pid, parent_pid) or proc.pid <= 1:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    else:
        try:
            pgid = os.getpgid(proc.pid)
            if pgid not in (os.getpgrp(), self_pid, parent_pid) and pgid > 1:
                os.killpg(pgid, signal.SIGTERM)
                time.sleep(0.15)
                os.killpg(pgid, signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, PermissionError):
            proc.kill()


_HARBOR_CONTAINER_TOKENS = ("harbor", "tb-", "tb2-", "terminal-bench", "terminal_bench", "__env-main", "alexgshaw/")


def _is_harbor_container(name: str, image: str, labels: str, run_id: str | None = None) -> bool:
    if run_id and f"agx.run_id={run_id}" in labels:
        return True
    if "agx.runner=harbor" in labels:
        return True
    combined = f"{name} {image}".lower()
    return any(tok in combined for tok in _HARBOR_CONTAINER_TOKENS)


def _is_harbor_network(name: str, labels: str, run_id: str | None = None) -> bool:
    if run_id and f"agx.run_id={run_id}" in labels:
        return True
    if "agx.runner=harbor" in labels:
        return True
    low = name.lower()
    return low.endswith("__env_default") or any(tok in low for tok in _HARBOR_CONTAINER_TOKENS)


def _list_docker_networks(
    docker_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[tuple[str, str, str]]:
    """Return `(id, name, labels)` for all Docker networks."""
    try:
        res = docker_runner(
            ["docker", "network", "ls", "--format", "{{.ID}}\t{{.Name}}\t{{.Labels}}"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            out: list[tuple[str, str, str]] = []
            for ln in res.stdout.splitlines():
                parts = ln.split("\t")
                if parts and parts[0].strip():
                    nid = parts[0].strip()
                    name = parts[1].strip() if len(parts) > 1 else ""
                    labels = parts[2].strip() if len(parts) > 2 else ""
                    out.append((nid, name, labels))
            return out
    except Exception:
        pass
    return []


def _list_docker_containers(
    docker_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[tuple[str, str, str, str]]:
    """Return `(id, name, image, labels)` for all Docker containers."""
    try:
        res = docker_runner(
            ["docker", "ps", "-a", "--format", "{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.Labels}}"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            out: list[tuple[str, str, str, str]] = []
            for ln in res.stdout.splitlines():
                parts = ln.split("\t")
                if parts and parts[0].strip():
                    cid = parts[0].strip()
                    name = parts[1].strip() if len(parts) > 1 else ""
                    image = parts[2].strip() if len(parts) > 2 else ""
                    labels = parts[3].strip() if len(parts) > 3 else ""
                    out.append((cid, name, image, labels))
            return out
    except Exception:
        pass
    return []


def run_harbor_host_suite(
    *,
    dataset_or_path: str = "terminal-bench@2.0",
    base_url: str | None = None,
    model: str,
    jobs_dir: Path,
    concurrency: int = 4,
    request_timeout_s: int = 300,
    attempt_timeout_s: int = 600,
    max_retries: int = 1,
    max_tokens: int = 4096,
    n_tasks: int | None = 30,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    timeout_s: float = 3600.0,
    harbor_bin: str = "harbor",
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
    docker_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    popen_fn: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
) -> list[dict[str, Any]]:
    """Run Harbor directly on the Windows host (outside `--network none`) with disk guard & container cleanup."""
    raw_url = base_url or os.environ.get("STRATA_BASE_URL", "https://127.0.0.1:18443/v1")
    clean_url = validate_gateway_base_url(raw_url)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    enforce_harbor_disk_guard(
        jobs_dir=jobs_dir,
        disk_usage_fn=disk_usage_fn,
        docker_runner=docker_runner,
    )
    run_id = uuid.uuid4().hex[:12]
    cmd = build_harbor_host_command(
        dataset_or_path=dataset_or_path,
        base_url=clean_url,
        model=model,
        jobs_dir=jobs_dir,
        concurrency=concurrency,
        timeout_s=request_timeout_s,
        attempt_timeout_s=attempt_timeout_s,
        max_retries=max_retries,
        max_tokens=max_tokens,
        n_tasks=n_tasks,
        harbor_bin=harbor_bin,
    )
    env = dict(os.environ)
    env["OPENAI_BASE_URL"] = clean_url
    env["OPENAI_API_BASE"] = clean_url
    env["AGX_HARBOR_RUN_ID"] = run_id
    if api_key:
        env["OPENAI_API_KEY"] = api_key
    resolved_ca = resolve_gateway_ca_cert(ca_cert_path)
    if resolved_ca is not None:
        ca_str = str(resolved_ca.resolve())
        env["SSL_CERT_FILE"] = ca_str
        env["REQUESTS_CA_BUNDLE"] = ca_str
        env["AGX_GATEWAY_CA_CERT"] = ca_str

    baseline_ids = {cid for cid, _, _, _ in _list_docker_containers(docker_runner)}
    baseline_net_ids = {nid for nid, _, _ in _list_docker_networks(docker_runner)}
    popen_kwargs: dict[str, Any] = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    else:
        popen_kwargs["start_new_session"] = True

    proc = popen_fn(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **popen_kwargs,
    )
    try:
        try:
            stdout, stderr = proc.communicate(timeout=float(timeout_s))
        except subprocess.TimeoutExpired as exc:
            _kill_proc_tree_safe(proc)
            try:
                proc.communicate(timeout=3.0)
            except Exception:
                pass
            raise TimeoutError(f"HARNESS_TIMEOUT: host harbor run exceeded {timeout_s}s and was terminated") from exc
        if proc.returncode != 0:
            tail = (stderr or stdout or "")[-400:]
            raise RuntimeError(f"host harbor exited {proc.returncode}: {tail}")
    finally:
        leaked = sorted(
            cid
            for cid, name, image, labels in _list_docker_containers(docker_runner)
            if cid not in baseline_ids and _is_harbor_container(name, image, labels, run_id=run_id)
        )
        if leaked:
            try:
                docker_runner(["docker", "rm", "-f", *leaked], capture_output=True, text=True, timeout=15.0, check=False)
            except Exception:
                pass
        leaked_nets = sorted(
            nid
            for nid, name, labels in _list_docker_networks(docker_runner)
            if nid not in baseline_net_ids and _is_harbor_network(name, labels, run_id=run_id)
        )
        if leaked_nets:
            try:
                docker_runner(["docker", "network", "rm", *leaked_nets], capture_output=True, text=True, timeout=15.0, check=False)
            except Exception:
                pass

    return parse_harbor_job_results(jobs_dir)


def build_harbor_suite_command(
    suite_name: str,
    *,
    base_url: str,
    model: str,
    jobs_dir: Path,
    ca_cert_path: Path | None = None,
    docker_image: str = DEFAULT_OFFBOX_IMAGE,
    execution_mode: str = "docker",
) -> list[str]:
    """Build hardened Harbor command from `HARBOR_SUITE_SPECS` (`docker` or `host` mode)."""
    if suite_name not in HARBOR_SUITE_SPECS:
        raise KeyError(f"Unknown Harbor suite {suite_name!r}; expected one of {sorted(HARBOR_SUITE_SPECS)}")
    spec = HARBOR_SUITE_SPECS[suite_name]
    if execution_mode == "host":
        return build_harbor_host_command(
            dataset_or_path=str(spec["dataset_or_path"]),
            base_url=base_url,
            model=model,
            jobs_dir=jobs_dir,
            concurrency=int(spec["concurrency"]),
            timeout_s=int(spec["timeout_s"]),
            attempt_timeout_s=int(spec["attempt_timeout_s"]),
            max_retries=1,
            max_tokens=int(spec["max_tokens"]),
            n_tasks=int(spec["n_tasks"]),
        )
    return build_harbor_docker_command(
        dataset_or_path=str(spec["dataset_or_path"]),
        base_url=base_url,
        model=model,
        jobs_dir=jobs_dir,
        concurrency=int(spec["concurrency"]),
        timeout_s=int(spec["timeout_s"]),
        attempt_timeout_s=min(300, int(spec["attempt_timeout_s"])),
        max_retries=1,
        max_tokens=int(spec["max_tokens"]),
        n_tasks=int(spec["n_tasks"]),
        ca_cert_path=ca_cert_path,
        docker_image=docker_image,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harbor Agentic Benchmark Runner (docker or Windows-host mode)")
    ap.add_argument("--execution-mode", choices=("host", "docker"), default="host")
    ap.add_argument("--suite", choices=tuple(sorted(HARBOR_SUITE_SPECS)), default="terminal_bench_2")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "https://127.0.0.1:18443/v1"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--jobs-dir", type=Path, required=True)
    ap.add_argument("--n-tasks", type=int, default=None)
    ap.add_argument("--attempt-timeout-s", type=int, default=600)
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    ap.add_argument("--ca-cert", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    spec = HARBOR_SUITE_SPECS[args.suite]
    n_tasks = int(args.n_tasks) if args.n_tasks is not None else int(spec["n_tasks"])
    if args.dry_run:
        cmd = (
            build_harbor_host_command(
                dataset_or_path=str(spec["dataset_or_path"]),
                base_url=args.base_url,
                model=args.model,
                jobs_dir=args.jobs_dir,
                concurrency=int(spec["concurrency"]),
                timeout_s=int(spec["timeout_s"]),
                attempt_timeout_s=int(args.attempt_timeout_s),
                max_tokens=int(spec["max_tokens"]),
                n_tasks=n_tasks,
            )
            if args.execution_mode == "host"
            else build_harbor_suite_command(
                args.suite,
                base_url=args.base_url,
                model=args.model,
                jobs_dir=args.jobs_dir,
                ca_cert_path=args.ca_cert,
                execution_mode="docker",
            )
        )
        print(json.dumps({"execution_mode": args.execution_mode, "suite": args.suite, "cmd": cmd}, indent=2))
        return 0

    if args.execution_mode == "host":
        res = run_harbor_host_suite(
            dataset_or_path=str(spec["dataset_or_path"]),
            base_url=args.base_url,
            model=args.model,
            jobs_dir=args.jobs_dir,
            concurrency=int(spec["concurrency"]),
            request_timeout_s=int(spec["timeout_s"]),
            attempt_timeout_s=int(args.attempt_timeout_s),
            max_tokens=int(spec["max_tokens"]),
            n_tasks=n_tasks,
            ca_cert_path=args.ca_cert,
            timeout_s=args.timeout_s,
        )
    else:
        res = run_harbor_suite(
            dataset_or_path=str(spec["dataset_or_path"]),
            base_url=args.base_url,
            model=args.model,
            jobs_dir=args.jobs_dir,
            concurrency=int(spec["concurrency"]),
            request_timeout_s=int(spec["timeout_s"]),
            attempt_timeout_s=min(300, int(args.attempt_timeout_s)),
            max_tokens=int(spec["max_tokens"]),
            n_tasks=n_tasks,
            ca_cert_path=args.ca_cert,
            timeout_s=args.timeout_s,
        )
    print(json.dumps({"suite": args.suite, "n_results": len(res), "passed": sum(1 for r in res if r["passed"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
