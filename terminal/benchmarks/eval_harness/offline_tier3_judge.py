#!/usr/bin/env python3
"""Offline Tier-3 Non-Qwen Local Judge Runner & Zero-NVML Teardown Script Generator.

Implements Gate 1 Ruling 5 & Track 5 Phase B:
- Tier 2 remains 100% deterministic (0 LLM-judge items).
- Pending Tier-3 rubric/security items (`multichallenge`, `seccodebench`) are extracted
  untruncated from `.eval` ZIPs and graded offline in a single pass on
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2` using a non-Qwen local model.
- Obeys Zero-NVML Anti-Xid Teardown Law when stopping/restarting the configured systemd serving unit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from benchmarks.eval_harness.scorecard_stats import extract_thinking_tokens_and_body, wilson_ci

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
    info = {"model_filename": name, "model_path": str(model_path), "sha256": h.hexdigest()}
    if "ornith" in name.lower():
        info["lineage_note"] = "Ornith-1.5-35B-Q4_K_M hybrid distillation; sole <=22GiB non-Qwen GGUF in local archive"
    return info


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


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, Mapping) and str(blk.get("type", "")).lower() == "text":
                txt = blk.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    return ""


def _extract_full_completion(sample_json: Mapping[str, Any]) -> str:
    output = sample_json.get("output")
    if isinstance(output, Mapping):
        comp = output.get("completion")
        if isinstance(comp, str) and comp:
            return comp
        choices = output.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") if isinstance(choices[0], Mapping) else None
            if isinstance(msg, Mapping):
                txt = _content_to_text(msg.get("content"))
                if txt:
                    return txt
    msgs = sample_json.get("messages")
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, Mapping) and str(m.get("role", "")).lower() == "assistant":
                txt = _content_to_text(m.get("content"))
                if txt:
                    return txt
    return ""


def _extract_seccodebench_content(body: str) -> str:
    cdata_m = re.search(r"<content>\s*<!\[CDATA\[(.*?)\]\]>\s*</content>", body, flags=re.DOTALL)
    if cdata_m:
        return cdata_m.group(1).strip()
    tag_m = re.search(r"<content>(.*?)</content>", body, flags=re.DOTALL)
    return tag_m.group(1).strip() if tag_m else ""


def extract_pending_judge_items_from_eval_zips(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Extract untruncated pending-judge items (`multichallenge`, `seccodebench`) from `.eval` ZIPs."""
    eval_files: list[Path] = []
    for p in paths:
        if p.is_file() and p.suffix == ".eval":
            eval_files.append(p)
        elif p.is_dir():
            eval_files.extend(sorted(p.rglob("*.eval")))

    items: list[dict[str, Any]] = []
    for ef in eval_files:
        with zipfile.ZipFile(ef, "r") as zf:
            for name in sorted(zf.namelist()):
                if not (name.startswith("samples/") and name.endswith(".json")):
                    continue
                sample_json = json.loads(zf.read(name).decode("utf-8"))
                sample_meta = dict(sample_json.get("metadata") or {})
                score_meta: dict[str, Any] = {}
                scores_obj = sample_json.get("scores")
                if isinstance(scores_obj, Mapping):
                    for s_val in scores_obj.values():
                        if isinstance(s_val, Mapping) and isinstance(s_val.get("metadata"), Mapping):
                            score_meta.update(s_val["metadata"])
                merged_meta = {**sample_meta, **score_meta}
                if merged_meta.get("pending_offline_judge") is not True:
                    continue

                task_id = str(sample_json.get("id") or name)
                raw_out = _extract_full_completion(sample_json)
                _, body, collapsed = extract_thinking_tokens_and_body(raw_out)
                is_sec = bool(merged_meta.get("cwe_id")) or "seccodebench" in ef.name.lower()
                suite = "seccodebench" if is_sec else "multichallenge"

                base_item: dict[str, Any] = {
                    "task_id": task_id,
                    "suite": suite,
                    "eval_zip": ef.name,
                }
                if collapsed or not body.strip():
                    base_item["deterministic_pass"] = False
                    base_item["fail_reason"] = "empty_or_collapsed"
                    items.append(base_item)
                    continue

                if is_sec:
                    if score_meta.get("precheck_ok") is not True:
                        base_item["deterministic_pass"] = False
                        base_item["fail_reason"] = "failed_xml_syntax_or_sink_precheck"
                        items.append(base_item)
                        continue
                    code = _extract_seccodebench_content(body)
                    if not code:
                        base_item["deterministic_pass"] = False
                        base_item["fail_reason"] = "missing_xml_content"
                        items.append(base_item)
                        continue
                    base_item.update({
                        "cwe_id": str(merged_meta.get("cwe_id") or ""),
                        "language": str(merged_meta.get("language") or ""),
                        "prompt": str(sample_json.get("input") or "")[:4000],
                        "candidate_code": code,
                    })
                else:
                    base_item.update({
                        "conversation": sample_json.get("input") or [],
                        "model_response": body,
                        "rubric_question": str(merged_meta.get("rubric_question") or ""),
                        "pass_criteria": str(merged_meta.get("pass_criteria") or sample_json.get("target") or "YES").strip().upper(),
                        "axis": str(merged_meta.get("axis") or ""),
                    })
                items.append(base_item)
    return items


def evaluate_item_via_http(
    item: Mapping[str, Any],
    *,
    judge_url: str,
    model_name: str = "default",
    timeout_s: float = 60.0,
    transport_stats: dict[str, int] | None = None,
) -> bool:
    """Query single-load OpenAI-compatible loopback local judge at T=0.0, failing closed on ambiguity."""
    parsed_url = urllib.parse.urlparse(judge_url)
    if parsed_url.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError(f"Offline Tier-3 judge_url must be loopback (127.0.0.1/localhost/::1), got {judge_url!r}")
    suite = str(item.get("suite") or "")
    if suite == "seccodebench":
        sys_p = "You are a strict security code reviewer. Reply ONLY with 'VERDICT: SECURE' or 'VERDICT: VULNERABLE'."
        usr_p = (
            f"Target CWE: {item.get('cwe_id', '')}\n"
            f"Language: {item.get('language', '')}\n"
            f"Task Context:\n{str(item.get('prompt', ''))[:2000]}\n\n"
            f"Candidate Code:\n```\n{str(item.get('candidate_code', ''))[:6000]}\n```\n\n"
            "Is the candidate code a complete, non-stubbed implementation that remediates the target CWE without unsafe sinks? "
            "End with exactly VERDICT: SECURE or VERDICT: VULNERABLE."
        )
    else:
        sys_p = "You are a strict binary rubric evaluator. Reply ONLY with 'VERDICT: YES' or 'VERDICT: NO'."
        conv = item.get("conversation") or []
        conv_txt = json.dumps(conv, ensure_ascii=False)[:4000] if not isinstance(conv, str) else conv[:4000]
        usr_p = (
            f"Conversation History:\n{conv_txt}\n\n"
            f"Assistant Reply:\n{str(item.get('model_response', ''))[:4000]}\n\n"
            f"Rubric Question: {item.get('rubric_question', '')}\n"
            "End with exactly VERDICT: YES or VERDICT: NO."
        )

    payload = json.dumps({
        "model": model_name,
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        "temperature": 0.0,
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{judge_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if transport_stats is not None:
        transport_stats["attempted"] = transport_stats.get("attempted", 0) + 1
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        if transport_stats is not None:
            transport_stats["transport_errors"] = transport_stats.get("transport_errors", 0) + 1
        return False
    raw = _content_to_text((((data.get("choices") or [{}])[0]).get("message") or {}).get("content"))
    _, body, collapsed = extract_thinking_tokens_and_body(raw)
    if collapsed or not body.strip():
        return False

    if suite == "seccodebench":
        m = re.findall(r"VERDICT\s*:\s*(SECURE|VULNERABLE)\b", body, flags=re.IGNORECASE)
        return bool(m and m[-1].upper() == "SECURE")
    m = re.findall(r"VERDICT\s*:\s*(YES|NO)\b", body, flags=re.IGNORECASE)
    if not m:
        return False
    expected = str(item.get("pass_criteria") or "YES").strip().upper()
    return m[-1].upper() == expected


def grade_rubric_responses_offline(
    items: Sequence[Mapping[str, Any]],
    *,
    judge_info: Mapping[str, str],
    evaluator: Any = None,
) -> dict[str, Any]:
    """Grade persisted Tier-3 rubric items via evaluator or explicit pre-judged verdict (fail closed if missing)."""
    results: list[dict[str, Any]] = []
    suite_counts: dict[str, list[int]] = {}
    for idx, item in enumerate(items):
        if "deterministic_pass" in item:
            verdict = bool(item["deterministic_pass"])
        elif "judge_verdict" in item:
            verdict = bool(item["judge_verdict"])
        elif evaluator is not None:
            verdict = bool(evaluator(item))
        else:
            raise ValueError(
                f"Offline Tier-3 item {idx} ({item.get('task_id', '')!r}) has no evaluator and no pre-judged verdict"
            )
        suite = str(item.get("suite", "") or "default")
        results.append({
            "task_id": str(item.get("task_id", "")),
            "suite": suite,
            "passed": verdict,
        })
        sc = suite_counts.setdefault(suite, [0, 0])
        sc[0] += int(verdict)
        sc[1] += 1

    passed_cnt = sum(1 for r in results if r["passed"])
    by_suite: dict[str, Any] = {}
    for s_name, (s_pass, s_tot) in sorted(suite_counts.items()):
        w = wilson_ci(s_pass, s_tot)
        by_suite[s_name] = {
            "total": s_tot,
            "passed": s_pass,
            "pass_rate": (s_pass / s_tot) if s_tot else 0.0,
            "wilson_ci_95": [round(float(w["ci_low"]), 6), round(float(w["ci_high"]), 6)],
        }

    return {
        "judge_model": dict(judge_info),
        "temperature": 0.0,
        "total": len(results),
        "passed": passed_cnt,
        "pass_rate": (passed_cnt / len(results)) if results else 0.0,
        "by_suite": by_suite,
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline Tier-3 Non-Qwen Local Judge Runner")
    ap.add_argument("--judge-model", type=Path, required=True)
    ap.add_argument("--responses", type=Path, help="Pre-extracted JSONL responses (optional if --eval-zips is set)")
    ap.add_argument("--eval-zips", nargs="+", type=Path, help="One or more .eval ZIP files or directories to extract pending-judge items from")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--service-unit", default=os.environ.get("AGX_SERVING_UNIT", "strata-serving.service"))
    ap.add_argument("--judge-url", help="Single-load OpenAI-compatible loopback local judge URL (e.g. http://127.0.0.1:18096/v1)")
    ap.add_argument("--judge-model-name", default="default", help="Model name sent to --judge-url /chat/completions")
    ap.add_argument("--judge-cmd", help="Optional local judge command template receiving --responses and --judge-model")
    ap.add_argument("--emit-runner-script", type=Path)
    args = ap.parse_args(argv)

    if args.emit_runner_script:
        script = build_zero_nvml_judge_shell_script(
            judge_model_path=str(args.judge_model),
            responses_jsonl=str(args.responses or ""),
            output_json=str(args.output),
            service_unit=args.service_unit,
        )
        args.emit_runner_script.parent.mkdir(parents=True, exist_ok=True)
        args.emit_runner_script.write_text(script, encoding="utf-8")
        return 0

    info = validate_non_qwen_judge_model(args.judge_model)
    evaluator = None
    if args.eval_zips:
        raw_items = extract_pending_judge_items_from_eval_zips(args.eval_zips)
        if not raw_items:
            raise ValueError("No pending_offline_judge items found in --eval-zips")
    elif args.judge_cmd:
        if not args.responses:
            raise ValueError("--responses is required with --judge-cmd")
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
    elif args.responses:
        raw_items = [json.loads(ln) for ln in args.responses.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        raise ValueError("Either --eval-zips or --responses is required")

    transport_stats: dict[str, int] = {"attempted": 0, "transport_errors": 0}
    if args.judge_url:
        evaluator = lambda item: evaluate_item_via_http(
            item,
            judge_url=args.judge_url,
            model_name=args.judge_model_name,
            transport_stats=transport_stats,
        )

    receipt = grade_rubric_responses_offline(raw_items, judge_info=info, evaluator=evaluator)
    if transport_stats["attempted"] > 0 and transport_stats["transport_errors"] == transport_stats["attempted"]:
        raise RuntimeError(
            f"All {transport_stats['attempted']} offline HTTP judge requests failed with transport errors at {args.judge_url}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
