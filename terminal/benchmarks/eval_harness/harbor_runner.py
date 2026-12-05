#!/usr/bin/env python3
"""Off-Box Harbor Agentic Benchmark Runner (`harbor==0.27.0`) for Strata-AGX Tier 2/3.

Wraps `harbor run` inside `mf-agx-eval-offbox:py312` for multi-step terminal/SWE coding
tasks (`Terminal-Bench 2.0`, `SWE-bench Verified`) routed strictly through the GPUStack
gateway (`:18443/v1` or `:10150/v1`), never `:8096` and never any banned model.
Supports Caddy internal CA TLS mounting via `ca_cert_path` / `AGX_GATEWAY_CA_CERT`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.eval_harness.dataset_loader import assert_no_banned_model_identifier
from benchmarks.eval_harness.inspect_tasks import resolve_gateway_ca_cert
from benchmarks.serving_eval.agx_stateful_goodput_sweep import validate_gateway_base_url

DEFAULT_OFFBOX_IMAGE = "mf-agx-eval-offbox:py312"


def build_harbor_docker_command(
    *,
    dataset_or_path: str,
    base_url: str,
    model: str,
    jobs_dir: Path,
    concurrency: int = 4,
    env_file: Path | None = None,
    ca_cert_path: Path | None = None,
    docker_image: str = DEFAULT_OFFBOX_IMAGE,
) -> list[str]:
    """Construct bounded off-box `docker run ... harbor run` command with zero secrets in argv."""
    clean_url = validate_gateway_base_url(base_url)
    clean_model = assert_no_banned_model_identifier(model)
    harbor_model = clean_model if "/" in clean_model else f"openai/{clean_model}"
    assert_no_banned_model_identifier(harbor_model)

    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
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
    harbor_argv = [
        "harbor",
        "run",
        "--dataset",
        dataset_or_path,
        "--model",
        harbor_model,
        "--n-concurrent",
        str(int(concurrency)),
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


def parse_harbor_job_results(job_dir: Path) -> list[dict[str, Any]]:
    """Parse Harbor trial `result.json` trajectories into paired deterministic `pass@1` & wall-time rows."""
    result_files = sorted(job_dir.rglob("result.json"))
    if not result_files:
        raise FileNotFoundError(f"No Harbor trial result.json files found under {job_dir}")

    parsed: list[dict[str, Any]] = []
    for rf in result_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            continue
        task_id = str(data.get("task_id") or data.get("trial_name") or rf.parent.name)
        reward = data.get("reward")
        if reward is None and isinstance(data.get("verifier_result"), Mapping):
            reward = data["verifier_result"].get("reward")
        passed = bool(data.get("resolved") is True or (isinstance(reward, (int, float)) and float(reward) >= 1.0))
        wall_s = float(data.get("duration_sec") or data.get("wall_time_s") or 1.0)
        parsed.append({
            "task_id": task_id,
            "passed": passed,
            "wall_s": max(1e-3, wall_s),
        })
    if not parsed:
        raise ValueError(f"Harbor job directory {job_dir} contained zero valid trial results")
    return parsed


def run_harbor_suite(
    *,
    dataset_or_path: str,
    base_url: str,
    model: str,
    jobs_dir: Path,
    concurrency: int = 4,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    docker_image: str = DEFAULT_OFFBOX_IMAGE,
    timeout_s: float = 1800.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    """Execute Harbor benchmark job inside `mf-agx-eval-offbox:py312` with bounded wall timeout."""
    jobs_dir.mkdir(parents=True, exist_ok=True)
    env_path: Path | None = None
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
            env_file=env_path,
            ca_cert_path=ca_cert_path,
            docker_image=docker_image,
        )
        env = dict(os.environ)
        env["MSYS_NO_PATHCONV"] = "1"
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=env,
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
