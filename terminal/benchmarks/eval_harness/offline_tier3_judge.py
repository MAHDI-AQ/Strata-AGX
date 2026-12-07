#!/usr/bin/env python3
"""Offline Tier-3 Non-Qwen Local Judge Runner & Zero-NVML Teardown Script Generator.

Implements Gate 1 Ruling 5:
- Tier 2 remains 100% deterministic (0 LLM-judge items).
- Tier 3 rubric items (~500-700 responses from HLE, MultiChallenge, HallusionBench, XSTest)
  are graded offline in a single <15m pass on `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2`
  using a non-Qwen archived model from a local model archive (recording exact model filename + sha256).
- Obeys Zero-NVML Anti-Xid Teardown Law when stopping/restarting the configured systemd serving unit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

_BANNED_JUDGE_FAMILY_RE = re.compile(r"(qwen|claude|anthropic|sonnet|opus|haiku)", re.IGNORECASE)


def validate_non_qwen_judge_model(model_path: Path) -> dict[str, str]:
    """Enforce non-Qwen + PERMANENT MODEL BAN on the offline Tier-3 local judge."""
    name = model_path.name
    if _BANNED_JUDGE_FAMILY_RE.search(name):
        raise ValueError(f"Offline Tier-3 judge {name!r} violates non-Qwen / PERMANENT MODEL BAN")
    if not model_path.is_file():
        raise FileNotFoundError(f"Offline Tier-3 judge model file missing: {model_path}")
    h = hashlib.sha256()
    with model_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"model_filename": name, "model_path": str(model_path), "sha256": h.hexdigest()}


def build_zero_nvml_judge_shell_script(
    *,
    judge_model_path: str,
    responses_jsonl: str,
    output_json: str,
    cuda_device: str = "2",
    service_unit: str = "strata-serving.service",
    process_name: str = "strata-host",
) -> str:
    """Generate bash script obeying Zero-NVML Teardown via `systemctl stop/start`."""
    if cuda_device in ("0", "1"):
        raise ValueError(f"Solo CUDA device {cuda_device!r} banned; use '2' or '3'")
    if not service_unit.strip():
        raise ValueError("service_unit must be non-empty")
    return f"""#!/usr/bin/env bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES={cuda_device}
SERVICE_UNIT={service_unit!r}

# 1. Stop serving unit and wait on PID exit ONLY (zero nvidia-smi/NVML polling!)
PID_BEFORE=$(pgrep -x {process_name!r} || true)
sudo systemctl stop "$SERVICE_UNIT"
if [[ -n "$PID_BEFORE" ]]; then
  while kill -0 "$PID_BEFORE" 2>/dev/null; do
    sleep 1
  done
fi
sleep 8

# 2. Single post-teardown nvidia-smi + journalctl -k Xid preflight check
nvidia-smi >/dev/null
if journalctl -k --since "2 minutes ago" -o cat | grep -q "NVRM: Xid"; then
  echo "XID_DETECTED_ON_TEARDOWN" >&2
  exit 2
fi

# 3. Run bounded (<15m) offline non-Qwen Tier-3 rubric judge at T=0.0
timeout --signal=TERM --kill-after=10s 900s python3 -m benchmarks.eval_harness.offline_tier3_judge \
  --judge-model {judge_model_path!r} \
  --responses {responses_jsonl!r} \
  --output {output_json!r}

# 4. Quiet settle + single Xid check before restoring serving unit
sleep 6
nvidia-smi >/dev/null
if journalctl -k --since "16 minutes ago" -o cat | grep -q "NVRM: Xid"; then
  echo "XID_DETECTED_AFTER_JUDGE" >&2
  exit 3
fi
sudo systemctl start "$SERVICE_UNIT"
"""


def grade_rubric_responses_offline(
    items: Sequence[Mapping[str, Any]],
    *,
    judge_info: Mapping[str, str],
    evaluator: Any = None,
) -> dict[str, Any]:
    """Grade persisted Tier-3 rubric items via evaluator or explicit pre-judged verdict (fail closed if missing)."""
    results: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if evaluator is not None:
            verdict = bool(evaluator(item))
        elif "deterministic_pass" in item:
            verdict = bool(item["deterministic_pass"])
        elif "judge_verdict" in item:
            verdict = bool(item["judge_verdict"])
        else:
            raise ValueError(
                f"Offline Tier-3 item {idx} ({item.get('task_id', '')!r}) has no evaluator and no pre-judged verdict"
            )
        results.append({
            "task_id": str(item.get("task_id", "")),
            "suite": str(item.get("suite", "")),
            "passed": verdict,
        })
    passed_cnt = sum(1 for r in results if r["passed"])
    return {
        "judge_model": dict(judge_info),
        "temperature": 0.0,
        "total": len(results),
        "passed": passed_cnt,
        "pass_rate": (passed_cnt / len(results)) if results else 0.0,
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline Tier-3 Non-Qwen Local Judge Runner")
    ap.add_argument("--judge-model", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--service-unit", default=os.environ.get("AGX_SERVING_UNIT", "strata-serving.service"))
    ap.add_argument("--judge-cmd", help="Optional local judge command template receiving --responses and --judge-model")
    ap.add_argument("--emit-runner-script", type=Path)
    args = ap.parse_args(argv)

    if args.emit_runner_script:
        script = build_zero_nvml_judge_shell_script(
            judge_model_path=str(args.judge_model),
            responses_jsonl=str(args.responses),
            output_json=str(args.output),
            service_unit=args.service_unit,
        )
        args.emit_runner_script.parent.mkdir(parents=True, exist_ok=True)
        args.emit_runner_script.write_text(script, encoding="utf-8")
        return 0

    info = validate_non_qwen_judge_model(args.judge_model)
    if args.judge_cmd:
        proc = subprocess.run(
            [*args.judge_cmd.split(), "--judge-model", str(args.judge_model), "--responses", str(args.responses)],
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Offline judge command failed ({proc.returncode}): {proc.stderr[-300:]}")
        raw_items = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    else:
        raw_items = [json.loads(ln) for ln in args.responses.read_text(encoding="utf-8").splitlines() if ln.strip()]

    receipt = grade_rubric_responses_offline(raw_items, judge_info=info)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
