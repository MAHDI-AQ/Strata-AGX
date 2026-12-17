#!/usr/bin/env python3
"""S1 Cold Prefill Curve (4K..512K) Runner.

Measures c=1 cold prefill throughput (tok/s) and TTFT across configurable
context rungs using fresh unique sessions, asserting:
- HTTP 200 and zero request errors
- cached_tokens == 0 (strict cold prefill)
- empty_content_count == 0 (EMPTY-0229 regression guard)
- Hardware safety pass via TelemetryCollector

Emits an `agx-eval-receipt/v1` JSON with `metrics["prefill_curve"]` compatible
with `serving_summary.json["prefill_curve"]`.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_harness.dataset_loader import assert_no_banned_model_identifier as enforce_model_policy
from benchmarks.serving_eval.agx_stateful_goodput_sweep import (
    build_receipt_v1,
    validate_gateway_base_url,
)
from benchmarks.serving_eval.agx_suite_a_plusplus import (
    _send_base_clone_request,
    _synthesize_base_root,
)
from tools.eval_core.telemetry_collector import TelemetryCollector

FULL_4K_TO_512K_RUNGS: tuple[int, ...] = (
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    327680,
    409600,
    491520,
    512000,
)
FAST_GATE_PREFILL_RUNGS: tuple[int, ...] = (
    4096,
    32768,
    131072,
    262144,
    327680,
    491520,
)
DEFAULT_COLD_PREFILL_RUNGS: tuple[int, ...] = FULL_4K_TO_512K_RUNGS
PREFILL_RUNG_PRESETS: dict[str, tuple[int, ...]] = {
    "default": DEFAULT_COLD_PREFILL_RUNGS,
    "full-512k": FULL_4K_TO_512K_RUNGS,
    "fast-gate": FAST_GATE_PREFILL_RUNGS,
}


def parse_rung_spec(raw: str) -> tuple[int, ...]:
    """Parse comma-separated token rungs accepting both raw integers and k-shorthand (e.g. '4k,131k,480k,512k')."""
    out: list[int] = []
    for part in str(raw).split(","):
        tok = part.strip().lower()
        if not tok:
            continue
        if tok.endswith("k"):
            val = int(round(float(tok[:-1]) * 1024))
            # Clamp 512k (524288) to 512000 so system/user wrapper + output fits cleanly inside 524,288 context.
            if val >= 524288:
                val = 512000
            out.append(val)
        else:
            out.append(int(tok))
    if not out:
        raise ValueError("--rungs must contain at least one integer or K-shorthand token count")
    return tuple(out)


def _format_context_label(target_tokens: int) -> str:
    t = int(target_tokens)
    if t in (512000, 524288):
        return "512K"
    if t in (480000, 491520):
        return "480K"
    if t in (400000, 409600):
        return "400K"
    return f"{round(t / 1024)}K"


def run_cold_prefill_curve(
    *,
    base_url: str,
    model: str,
    rungs: Sequence[int] = DEFAULT_COLD_PREFILL_RUNGS,
    reps: int = 3,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    git_sha: str = "0000000",
    run_nonce: str = "",
    request_fn: Callable[[Sequence[Mapping[str, Any]], str], Mapping[str, Any]] | None = None,
    collector_factory: Callable[[], TelemetryCollector] | None = None,
) -> dict[str, Any]:
    """Run S1 c=1 cold prefill curve across `rungs` with `reps` fresh-session repeats."""
    if not rungs:
        raise ValueError("rungs must be non-empty")
    if reps < 1:
        raise ValueError("reps must be >= 1")
    clean_url = validate_gateway_base_url(base_url)
    enforce_model_policy(model)
    nonce = run_nonce or uuid.uuid4().hex[:8]

    req_callable = request_fn or (
        lambda msgs, sid: _send_base_clone_request(
            clean_url,
            model,
            msgs,
            session_id=sid,
            api_key=api_key,
            ca_cert_path=ca_cert_path,
            insecure_tls=insecure_tls,
            stall_timeout_s=300.0,
            total_timeout_s=600.0,
        )
    )

    col = collector_factory() if collector_factory is not None else TelemetryCollector(poll_interval_s=20.0, require_9407=False)
    col.start()
    rung_rows: list[dict[str, Any]] = []
    all_http_200 = True
    max_cached_tokens = 0
    empty_content_count = 0

    try:
        for target_tokens in rungs:
            rep_ttfts_ms: list[float] = []
            rep_tok_s: list[float] = []
            rep_prompt_toks: list[int] = []
            rung_cached_max = 0
            rung_empty = 0
            rung_errors = 0

            for rep_idx in range(reps):
                sid = f"cold_prefill_{nonce}_{target_tokens}_r{rep_idx}"
                body = _synthesize_base_root(f"{nonce}_{target_tokens}_r{rep_idx}", int(target_tokens))
                msgs = [
                    {"role": "system", "content": body},
                    {"role": "user", "content": f"Reply with OK_{target_tokens}_{rep_idx}."},
                ]
                res = dict(req_callable(msgs, sid))
                status = int(res.get("status_code", 0))
                err = res.get("error")
                c_txt = str(res.get("content_text", res.get("text", "")))
                is_empty = bool(res.get("empty_content")) or (
                    res.get("finish_reason") == "stop" and not c_txt.strip()
                )
                cached = int(res.get("cached_tokens", 0) or 0)
                prompt_toks = int(res.get("prompt_tokens", 0) or 0) or int(target_tokens)
                ttft_ms = float(res.get("ttft_ms") or 0.0)

                if status != 200 or err is not None:
                    all_http_200 = False
                    rung_errors += 1
                if is_empty:
                    empty_content_count += 1
                    rung_empty += 1
                if cached > max_cached_tokens:
                    max_cached_tokens = cached
                if cached > rung_cached_max:
                    rung_cached_max = cached

                if ttft_ms > 0.0:
                    rep_ttfts_ms.append(ttft_ms)
                    rep_tok_s.append(prompt_toks / (ttft_ms / 1000.0))
                rep_prompt_toks.append(prompt_toks)

            med_ttft_ms = float(statistics.median(rep_ttfts_ms)) if rep_ttfts_ms else 0.0
            med_tok_s = float(statistics.median(rep_tok_s)) if rep_tok_s else 0.0
            med_prompt = int(statistics.median(rep_prompt_toks)) if rep_prompt_toks else int(target_tokens)
            rung_rows.append({
                "target_tokens": int(target_tokens),
                "context_label": _format_context_label(int(target_tokens)),
                "prompt_tokens_median": med_prompt,
                "ttft_ms_median": round(med_ttft_ms, 2),
                "ttft_ms_reps": [round(x, 2) for x in rep_ttfts_ms],
                "agx_tok_s": round(med_tok_s, 2),
                "cached_tokens_max": rung_cached_max,
                "empty_content_count": rung_empty,
                "error_count": rung_errors,
            })

        hw_payload = col.stop()
    except Exception:
        col.stop()
        raise

    hw_ok = bool(
        hw_payload.get("collector_ok")
        and hw_payload.get("pass")
        and float(hw_payload.get("max_temp_c", 0.0)) > 0.0
    )
    checks = {
        "all_http_200": all_http_200,
        "zero_cached_tokens": max_cached_tokens == 0,
        "zero_empty_content": empty_content_count == 0,
        "hardware_safety_pass": hw_ok,
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    prefill_curve_payload = {
        "concurrency": 1,
        "reps_per_rung": reps,
        "rungs": rung_rows,
    }
    return build_receipt_v1(
        git_sha=git_sha,
        binary_sha256="off_box_http",
        config_sha256="off_box_http",
        hardware_coord="4x_rtx4090_gateway",
        regime={
            "suite": "cold_prefill_curve",
            "gateway_base_url": clean_url,
            "model": model,
            "rungs": [int(r) for r in rungs],
            "reps": reps,
            "concurrency": 1,
            "prompt_len": max(int(r) for r in rungs),
            "ignore_eos": False,
            "temp": 0.0,
            "seed": 42,
            "flags_active": ["s1_cold_prefill_curve"],
        },
        metrics={
            "checks": checks,
            "max_cached_tokens": max_cached_tokens,
            "empty_content_count": empty_content_count,
            "prefill_curve": prefill_curve_payload,
        },
        statistical_tests={},
        hardware_safety=hw_payload,
        verdict=verdict,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S1 Cold Prefill Curve (4K..512K) Runner")
    ap.add_argument("--mode", choices=("dry-plan", "live"), default="dry-plan")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="default")
    ap.add_argument(
        "--preset",
        choices=("default", "full-512k", "fast-gate"),
        default="default",
        help="Named rung preset: default/full-512k (11 rungs 4K..512K) or fast-gate (6 rungs 4K..480K)",
    )
    ap.add_argument(
        "--rungs",
        default=None,
        help="Optional comma-separated context token rungs (ints or shorthand like 4k,32k,128k,400k,480k,512k)",
    )
    ap.add_argument("--reps", type=int, default=3, help="Repeats per rung (default: 3)")
    ap.add_argument("--api-key-file", type=Path, default=None)
    ap.add_argument("--api-key-env", default="AGX_GATEWAY_API_KEY")
    ap.add_argument("--ca-cert", type=Path, default=None)
    ap.add_argument("--insecure-tls", action="store_true")
    ap.add_argument("--run-nonce", default="")
    ap.add_argument("--git-sha", default="0000000")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)

    clean_base = validate_gateway_base_url(args.base_url)
    enforce_model_policy(args.model)
    rungs = parse_rung_spec(args.rungs) if args.rungs is not None else PREFILL_RUNG_PRESETS[args.preset]

    if args.mode == "dry-plan":
        plan = {
            "mode": "dry-plan",
            "suite": "cold_prefill_curve",
            "gateway_base_url": clean_base,
            "model": args.model,
            "rungs": list(rungs),
            "reps": args.reps,
        }
        print(json.dumps(plan, indent=2))
        return 0

    api_key = ""
    if args.api_key_file and args.api_key_file.is_file():
        api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    elif args.api_key_env and os.environ.get(args.api_key_env):
        api_key = os.environ[args.api_key_env].strip()

    receipt = run_cold_prefill_curve(
        base_url=clean_base,
        model=args.model,
        rungs=rungs,
        reps=args.reps,
        api_key=api_key,
        ca_cert_path=args.ca_cert,
        insecure_tls=args.insecure_tls,
        git_sha=args.git_sha,
        run_nonce=args.run_nonce,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
