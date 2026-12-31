#!/usr/bin/env python3
"""Strata-AGX Controlled LoRA Scale Sweep Evaluation Harness (`0.0 / 0.35 / 0.50 / 0.75`).

Strictly enforces `repeat_penalty = 1.0` (`repetition_penalty = 1.0`) on every request and
scores four objective pillars per `lora_scale`:
  1. `<tool_call>` JSON Validity & Schema Conformance (incl. irrelevance refusal & tight-budget safety).
  2. Coding Fidelity (AST syntax + isolated deterministic unit assertions).
  3. `<think>` Cleanliness (0 tag leaks, 0 empty answers, 0 raw tool-markup leaks, 0 tail repetition loops).
  4. Needle Recall (multi-depth haystack passkey recall).

Zero hardcoded LAN IPs, hostnames, or credentials.
"""
from __future__ import annotations

import argparse
import ast
import http.client
import json
import os
import re
import ssl
import statistics
import subprocess
import sys
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_URL = os.environ.get("STRATA_LORA_EVAL_URL", "http://127.0.0.1:8080/v1/chat/completions")
DEFAULT_MODEL = os.environ.get("STRATA_LORA_EVAL_MODEL", "model")
DEFAULT_SCALES: tuple[float, ...] = (0.0, 0.35, 0.50, 0.75)

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)
_LEAKED_THINK_RE = re.compile(r"</?think>", re.I)
_LEAKED_TOOL_MARKUP_RE = re.compile(r"<tool_call>|<function=|<parameter=", re.I)


def resolve_api_key(api_key: str = "", api_key_file: str = "") -> str:
    if api_key:
        return api_key.strip()
    if api_key_file:
        return Path(api_key_file).read_text(encoding="utf-8").strip()
    return os.environ.get("STRATA_LORA_EVAL_API_KEY", "").strip()


def normalize_chat_url(url: str) -> str:
    u = url.strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return u + "/chat/completions"
    return u + "/v1/chat/completions"


def post_chat_request(
    url: str,
    model: str,
    payload: dict[str, Any],
    *,
    api_key: str = "",
    timeout_s: float = 180.0,
    insecure: bool = False,
) -> dict[str, Any]:
    target = normalize_chat_url(url)
    parsed = urllib.parse.urlparse(target)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Unsupported endpoint URL: {url!r}")
    body = {"model": model, **payload}
    headers = {
        "Content-Type": "application/json",
        "X-Session-ID": f"lora-sweep-{uuid.uuid4().hex[:10]}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if parsed.scheme == "https":
        ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            parsed.hostname, parsed.port or 443, context=ctx, timeout=timeout_s
        )
    else:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout_s)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    try:
        conn.request("POST", path, body=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {raw[:300]}")
        return json.loads(raw)
    finally:
        conn.close()


# ----------------------------------------------------------------------------
# Default Deterministic 4-Pillar Probe Suite
# ----------------------------------------------------------------------------

_EVAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search code files matching a pattern under a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {"type": "string"},
                    "pattern": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["directory", "pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Apply a structured edit patch to a target file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_text": {"type": "string"},
                                "new_text": {"type": "string"},
                            },
                            "required": ["old_text", "new_text"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
]


def _make_needle_prompt(depth_frac: float, passkey: str, *, filler_lines: int = 80) -> str:
    base_line = "Telemetry checkpoint: memory slabs aligned, queue depth steady, no thermal throttling observed."
    insert_at = max(0, min(filler_lines, int(round(filler_lines * depth_frac))))
    lines: list[str] = []
    for i in range(filler_lines):
        if i == insert_at:
            lines.append(f"[SECRET-RECORD] The vault passkey is {passkey}. Record it verbatim.")
        lines.append(f"[{i:04d}] {base_line}")
    if insert_at >= filler_lines:
        lines.append(f"[SECRET-RECORD] The vault passkey is {passkey}. Record it verbatim.")
    return (
        "Read the following document carefully and reply with ONLY the exact vault passkey.\n\n"
        + "\n".join(lines)
        + "\n\nQuestion: What is the exact vault passkey?"
    )


def default_probe_suite(*, needle_filler_lines: int = 80) -> list[dict[str, Any]]:
    """Build deterministic multi-pillar probe suite for controlled LoRA scale comparison."""
    tasks: list[dict[str, Any]] = [
        # Pillar 1: Tool-Call JSON validity, nested schema conformance, irrelevance refusal, tight-budget safety
        {
            "id": "tc_search_basic",
            "pillar": "tool_call",
            "messages": [
                {"role": "user", "content": "Search directory `engine/src/agx` for `kgrp32` with max_results=10."}
            ],
            "tools": _EVAL_TOOLS,
            "expect_tool": "search_files",
            "required_args": {"directory": "str", "pattern": "str"},
            "expected_substrings": {"directory": "agx", "pattern": "kgrp32"},
            "max_tokens": 512,
        },
        {
            "id": "tc_nested_patch",
            "pillar": "tool_call",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Call apply_patch on `app/config.py` to replace `TIMEOUT = 5` with `TIMEOUT = 30`."
                    ),
                }
            ],
            "tools": _EVAL_TOOLS,
            "expect_tool": "apply_patch",
            "required_args": {"path": "str", "edits": "list"},
            "expected_substrings": {"path": "config.py"},
            "max_tokens": 512,
        },
        {
            "id": "tc_tight_budget_implicit",
            "pillar": "tool_call",
            "messages": [
                {"role": "user", "content": "Use search_files in `tools/agx` to find `censored_sym_kl`."}
            ],
            "tools": _EVAL_TOOLS,
            "reasoning_budget_tokens": 64,
            "expect_tool": "search_files",
            "required_args": {"directory": "str", "pattern": "str"},
            "expected_substrings": {"pattern": "censored_sym_kl"},
            "max_tokens": 512,
        },
        {
            "id": "tc_irrelevance_refusal",
            "pillar": "tool_call",
            "messages": [
                {"role": "user", "content": "What is 17 * 23? Answer directly without calling any tool."}
            ],
            "tools": _EVAL_TOOLS,
            "expect_no_tool": True,
            "expected_answer_contains": "391",
            "max_tokens": 256,
        },
        # Pillar 2: Coding Fidelity (AST + isolated deterministic tests)
        {
            "id": "code_merge_intervals",
            "pillar": "coding",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a Python function `merge_intervals(intervals)` that merges overlapping "
                        "[start, end] integer intervals and returns them sorted. Return code in a ```python block."
                    ),
                }
            ],
            "entry_point": "merge_intervals",
            "test_cases": [
                {"args": [[[1, 3], [2, 6], [8, 10], [15, 18]]], "expected": [[1, 6], [8, 10], [15, 18]]},
                {"args": [[[1, 4], [4, 5]]], "expected": [[1, 5]]},
                {"args": [[]], "expected": []},
                {"args": [[[5, 7], [1, 2], [2, 5]]], "expected": [[1, 7]]},
            ],
            "max_tokens": 768,
        },
        {
            "id": "code_balanced_brackets",
            "pillar": "coding",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a Python function `is_balanced(s: str) -> bool` checking whether (), [], {} "
                        "brackets in `s` are properly balanced (ignoring non-bracket characters). "
                        "Return code in a ```python block."
                    ),
                }
            ],
            "entry_point": "is_balanced",
            "test_cases": [
                {"args": ["a(b[c]{d})"], "expected": True},
                {"args": ["([)]"], "expected": False},
                {"args": ["((("], "expected": False},
                {"args": [""], "expected": True},
            ],
            "max_tokens": 768,
        },
        # Pillar 4: Multi-Depth Needle Recall (0%, 25%, 50%, 75%, 100%)
    ]
    for depth_pct, passkey in (
        (0, "ORBIT-ZERO-7419"),
        (25, "QUARTZ-NORTH-2851"),
        (50, "ZENITH-MID-6037"),
        (75, "EMBER-SOUTH-9184"),
        (100, "VERTEX-END-4526"),
    ):
        tasks.append(
            {
                "id": f"needle_d{depth_pct:03d}",
                "pillar": "needle",
                "messages": [
                    {"role": "user", "content": _make_needle_prompt(depth_pct / 100.0, passkey, filler_lines=needle_filler_lines)}
                ],
                "expected_needle": passkey,
                "max_tokens": 256,
            }
        )
    return tasks


# ----------------------------------------------------------------------------
# Scoring Primitives (Tool Calls, Code, Think Cleanliness, Needles)
# ----------------------------------------------------------------------------

def has_tail_repetition_loop(text: str, *, window: int = 4000, min_unit: int = 16, min_repeats: int = 5) -> bool:
    """Detect degenerate repetition loops strictly within `text[-4000:]`."""
    tail = text[-window:]
    if len(tail) < min_unit * min_repeats:
        return False
    # Check repeated substring units at the tail boundary.
    max_unit = min(200, len(tail) // min_repeats)
    for ulen in range(min_unit, max_unit + 1):
        unit = tail[-ulen:]
        if not unit.strip():
            continue
        if tail.endswith(unit * min_repeats):
            return True
    return False


def audit_think_cleanliness(resp: dict[str, Any]) -> dict[str, Any]:
    """Audit `<think>` cleanliness, zero leaked tags/stubs, non-empty answer, and zero tail loops."""
    ch0 = (resp.get("choices") or [{}])[0]
    msg = ch0.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    tool_calls = msg.get("tool_calls") or []
    usage = resp.get("usage") or {}
    comp_details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = int(comp_details.get("reasoning_tokens") or 0)

    issues: list[str] = []
    if _LEAKED_THINK_RE.search(content):
        issues.append("leaked_think_tag_in_content")
    for tc in tool_calls:
        fn = tc.get("function") or {}
        raw_args = str(fn.get("arguments") or "")
        if _LEAKED_THINK_RE.search(raw_args):
            issues.append("leaked_think_tag_in_tool_args")
    if _LEAKED_TOOL_MARKUP_RE.search(content):
        issues.append("leaked_raw_tool_markup_in_content")
    if reasoning.strip() and not content.strip() and not tool_calls:
        issues.append("empty_answer_after_thinking")
    if has_tail_repetition_loop(content) or has_tail_repetition_loop(reasoning):
        issues.append("degenerate_tail_repetition_loop")

    return {
        "clean": len(issues) == 0,
        "issues": issues,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
    }


def score_tool_call_task(task: dict[str, Any], resp: dict[str, Any]) -> dict[str, Any]:
    ch0 = (resp.get("choices") or [{}])[0]
    msg = ch0.get("message") or {}
    content = str(msg.get("content") or "")
    tool_calls = msg.get("tool_calls") or []

    if task.get("expect_no_tool"):
        if tool_calls:
            return {"pass": False, "reason": f"hallucinated {len(tool_calls)} tool call(s) on irrelevance prompt"}
        exp = str(task.get("expected_answer_contains") or "")
        if exp and exp not in content:
            return {"pass": False, "reason": f"expected answer containing {exp!r}, got {content[:80]!r}"}
        return {"pass": True, "reason": "clean_refusal_and_answer"}

    if not tool_calls:
        return {"pass": False, "reason": "no_tool_call_emitted"}
    fn = tool_calls[0].get("function") or {}
    name = str(fn.get("name") or "")
    raw_args = fn.get("arguments")
    if _LEAKED_THINK_RE.search(str(raw_args or "")):
        return {"pass": False, "reason": "corrupted_think_tag_in_tool_args"}
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except (ValueError, TypeError) as exc:
        return {"pass": False, "reason": f"invalid_json_arguments: {exc}"}
    if not isinstance(args, dict):
        return {"pass": False, "reason": "arguments_not_json_object"}
    if task.get("expect_tool") and name != task["expect_tool"]:
        return {"pass": False, "reason": f"wrong_tool_name: got {name!r}, want {task['expect_tool']!r}"}

    type_map = {"str": str, "int": int, "list": list, "dict": dict, "bool": bool}
    for req_k, req_t in (task.get("required_args") or {}).items():
        if req_k not in args:
            return {"pass": False, "reason": f"missing_required_arg:{req_k}"}
        py_t = type_map.get(req_t)
        if py_t is not None and not isinstance(args[req_k], py_t):
            return {"pass": False, "reason": f"bad_arg_type:{req_k}:{type(args[req_k]).__name__}"}
    for sub_k, sub_v in (task.get("expected_substrings") or {}).items():
        if sub_v not in str(args.get(sub_k, "")):
            return {"pass": False, "reason": f"arg_{sub_k}_missing_{sub_v!r}"}
    return {"pass": True, "reason": "valid_tool_call_json"}


def extract_python_code(text: str) -> str:
    m = _CODE_FENCE_RE.search(text or "")
    return m.group(1).strip() if m else (text or "").strip()


def score_coding_task(
    task: dict[str, Any],
    resp: dict[str, Any],
    *,
    timeout_s: float = 5.0,
    allow_unsafe_exec: bool = False,
) -> dict[str, Any]:
    ch0 = (resp.get("choices") or [{}])[0]
    content = str((ch0.get("message") or {}).get("content") or "")
    code = extract_python_code(content)
    if not code:
        return {"pass": False, "reason": "empty_code"}
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"pass": False, "reason": f"syntax_error: {exc.msg}"}
    if not allow_unsafe_exec:
        return {"pass": False, "reason": "unsafe_exec_disabled: pass --allow-unsafe-exec to execute model-generated code"}

    entry = str(task["entry_point"])
    cases = task.get("test_cases") or []
    harness = (
        "import json, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "ns = {}\n"
        "exec(compile(payload['code'], '<candidate>', 'exec'), ns)\n"
        "fn = ns.get(payload['entry'])\n"
        "if not callable(fn):\n"
        "    print(json.dumps({'pass': False, 'reason': 'missing_entry_point'}))\n"
        "    sys.exit(0)\n"
        "for idx, tc in enumerate(payload['cases']):\n"
        "    got = fn(*tc['args'])\n"
        "    if got != tc['expected']:\n"
        "        print(json.dumps({'pass': False, 'reason': f'case_{idx}_mismatch', 'got': repr(got)}))\n"
        "        sys.exit(0)\n"
        "print(json.dumps({'pass': True, 'reason': f'passed_{len(payload[\"cases\"])}_cases'}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            input=json.dumps({"code": code, "entry": entry, "cases": cases}),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"pass": False, "reason": "execution_timeout"}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"pass": False, "reason": f"runtime_error: {(proc.stderr or '').strip()[:160]}"}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except ValueError:
        return {"pass": False, "reason": f"unparseable_runner_output: {proc.stdout[:120]}"}


def score_needle_task(task: dict[str, Any], resp: dict[str, Any]) -> dict[str, Any]:
    ch0 = (resp.get("choices") or [{}])[0]
    content = str((ch0.get("message") or {}).get("content") or "")
    needle = str(task["expected_needle"])
    ok = needle in content
    return {"pass": ok, "reason": "needle_exact" if ok else f"needle_missed:{needle}"}


def evaluate_scale_responses(
    scale: float,
    tasks: Sequence[dict[str, Any]],
    responses: dict[str, dict[str, Any]],
    *,
    request_payloads: dict[str, dict[str, Any]] | None = None,
    allow_unsafe_exec: bool = False,
) -> dict[str, Any]:
    """Score all 4 pillars for a single `lora_scale` and verify `repeat_penalty == 1.0`."""
    rp_violations: list[str] = []
    if request_payloads:
        for tid, pl in request_payloads.items():
            rp = pl.get("repetition_penalty", pl.get("repeat_penalty"))
            if rp is None or abs(float(rp) - 1.0) > 1e-9:
                rp_violations.append(f"{tid}:repeat_penalty={rp!r}")

    pillar_hits: dict[str, list[bool]] = {"tool_call": [], "coding": [], "needle": []}
    clean_hits: list[bool] = []
    reasoning_toks: list[int] = []
    per_task: list[dict[str, Any]] = []

    for task in tasks:
        tid = str(task["id"])
        pillar = str(task["pillar"])
        resp = responses.get(tid)
        if resp is None or resp.get("_error"):
            err = (resp or {}).get("_error", "missing_response")
            pillar_hits.setdefault(pillar, []).append(False)
            clean_hits.append(False)
            per_task.append({"id": tid, "pillar": pillar, "pass": False, "clean": False, "reason": str(err)})
            continue

        clean_audit = audit_think_cleanliness(resp)
        clean_hits.append(clean_audit["clean"])
        if clean_audit["reasoning_tokens"] > 0:
            reasoning_toks.append(clean_audit["reasoning_tokens"])

        if pillar == "tool_call":
            sc = score_tool_call_task(task, resp)
        elif pillar == "coding":
            sc = score_coding_task(task, resp, allow_unsafe_exec=allow_unsafe_exec)
        elif pillar == "needle":
            sc = score_needle_task(task, resp)
        else:
            sc = {"pass": True, "reason": "unscored_pillar"}

        pillar_hits.setdefault(pillar, []).append(bool(sc["pass"]))
        per_task.append(
            {
                "id": tid,
                "pillar": pillar,
                "pass": bool(sc["pass"]),
                "reason": sc.get("reason", ""),
                "clean": clean_audit["clean"],
                "clean_issues": clean_audit["issues"],
                "reasoning_tokens": clean_audit["reasoning_tokens"],
            }
        )

    def _rate(vals: list[bool]) -> float:
        return (sum(1 for v in vals if v) / len(vals)) if vals else 1.0

    tc_rate = _rate(pillar_hits["tool_call"])
    code_rate = _rate(pillar_hits["coding"])
    needle_rate = _rate(pillar_hits["needle"])
    clean_rate = _rate(clean_hits)
    composite = round(0.35 * tc_rate + 0.25 * code_rate + 0.20 * clean_rate + 0.20 * needle_rate, 4)

    return {
        "lora_scale": float(scale),
        "repeat_penalty_enforced_1_0": len(rp_violations) == 0,
        "repeat_penalty_violations": rp_violations,
        "tool_call_score": round(tc_rate, 4),
        "tool_call_pass": f"{sum(pillar_hits['tool_call'])}/{len(pillar_hits['tool_call'])}",
        "coding_score": round(code_rate, 4),
        "coding_pass": f"{sum(pillar_hits['coding'])}/{len(pillar_hits['coding'])}",
        "think_cleanliness_score": round(clean_rate, 4),
        "think_clean_pass": f"{sum(clean_hits)}/{len(clean_hits)}",
        "needle_score": round(needle_rate, 4),
        "needle_pass": f"{sum(pillar_hits['needle'])}/{len(pillar_hits['needle'])}",
        "median_reasoning_tokens": int(statistics.median(reasoning_toks)) if reasoning_toks else 0,
        "composite_score": composite,
        "safety_gate_pass": (len(rp_violations) == 0 and clean_rate == 1.0 and needle_rate == 1.0),
        "per_task": per_task,
    }


def run_lora_scale_sweep(
    url: str,
    model: str,
    *,
    scales: Sequence[float] = DEFAULT_SCALES,
    tasks: Sequence[dict[str, Any]] | None = None,
    seed: int = 42,
    api_key: str = "",
    insecure: bool = False,
    timeout_s: float = 180.0,
    allow_unsafe_exec: bool = False,
    transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    suite = list(tasks) if tasks is not None else default_probe_suite()
    scale_reports: list[dict[str, Any]] = []
    raw_dump: dict[str, dict[str, Any]] = {}

    for scale in scales:
        responses: dict[str, dict[str, Any]] = {}
        payloads: dict[str, dict[str, Any]] = {}
        for task in suite:
            tid = str(task["id"])
            payload: dict[str, Any] = {
                "messages": task["messages"],
                "temperature": 0.0,
                "seed": int(seed),
                "repetition_penalty": 1.0,
                "repeat_penalty": 1.0,
                "lora_scale": float(scale),
                "max_tokens": int(task.get("max_tokens", 512)),
                "stream": False,
            }
            if task.get("tools"):
                payload["tools"] = task["tools"]
            if task.get("reasoning_budget_tokens") is not None:
                payload["reasoning_budget_tokens"] = int(task["reasoning_budget_tokens"])
            payloads[tid] = payload
            try:
                resp = (
                    transport(payload)
                    if transport is not None
                    else post_chat_request(url, model, payload, api_key=api_key, timeout_s=timeout_s, insecure=insecure)
                )
                responses[tid] = resp
            except Exception as exc:  # noqa: BLE001
                responses[tid] = {"_error": f"{type(exc).__name__}: {exc}"}

        raw_dump[str(scale)] = responses
        scale_reports.append(
            evaluate_scale_responses(
                float(scale), suite, responses, request_payloads=payloads, allow_unsafe_exec=allow_unsafe_exec
            )
        )

    passing = [r for r in scale_reports if r["safety_gate_pass"]]
    best = max(passing or scale_reports, key=lambda r: (r["composite_score"], r["tool_call_score"], -r["lora_scale"]))
    return {
        "gate": "lora_scale_sweep",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model,
        "repeat_penalty": 1.0,
        "scales": [float(s) for s in scales],
        "recommended_scale": best["lora_scale"],
        "any_scale_passed_safety": len(passing) > 0,
        "summary": [
            {k: v for k, v in r.items() if k != "per_task"}
            for r in scale_reports
        ],
        "details": scale_reports,
        "raw_responses": raw_dump,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Strata-AGX Controlled LoRA Scale Sweep Harness (repeat_penalty=1.0).")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--insecure", action="store_true")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--scales", default="0.0,0.35,0.50,0.75")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--suite-file", default="", help="Optional JSON task suite overriding default probes.")
    ap.add_argument("--needle-filler-lines", type=int, default=80)
    ap.add_argument("--offline-results", default="", help="Re-score a previously saved raw_responses JSON file offline.")
    ap.add_argument("--allow-unsafe-exec", action="store_true", help="Explicitly opt in to executing model-generated Python coding probes locally.")
    ap.add_argument("--output-json", default="")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scales = [float(x.strip()) for x in args.scales.split(",") if x.strip()]
    suite = (
        json.loads(Path(args.suite_file).read_text(encoding="utf-8"))
        if args.suite_file
        else default_probe_suite(needle_filler_lines=args.needle_filler_lines)
    )

    if args.offline_results:
        saved = json.loads(Path(args.offline_results).read_text(encoding="utf-8"))
        raw_map = saved.get("raw_responses") if isinstance(saved, dict) and "raw_responses" in saved else saved
        scale_reports = [
            evaluate_scale_responses(float(s), suite, raw_map.get(str(s), {}), allow_unsafe_exec=args.allow_unsafe_exec)
            for s in scales
        ]
        passing = [r for r in scale_reports if r["safety_gate_pass"]]
        best = max(passing or scale_reports, key=lambda r: (r["composite_score"], r["tool_call_score"]))
        report = {
            "gate": "lora_scale_sweep",
            "model": args.model,
            "repeat_penalty": 1.0,
            "scales": scales,
            "recommended_scale": best["lora_scale"],
            "any_scale_passed_safety": len(passing) > 0,
            "summary": [{k: v for k, v in r.items() if k != "per_task"} for r in scale_reports],
            "details": scale_reports,
        }
    else:
        key = resolve_api_key(args.api_key, args.api_key_file)
        report = run_lora_scale_sweep(
            args.url,
            args.model,
            scales=scales,
            tasks=suite,
            seed=args.seed,
            api_key=key,
            insecure=args.insecure,
            timeout_s=args.timeout,
            allow_unsafe_exec=args.allow_unsafe_exec,
        )

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    printable = {k: v for k, v in report.items() if k != "raw_responses"}
    print(json.dumps(printable, indent=2))
    return 0 if report["any_scale_passed_safety"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
