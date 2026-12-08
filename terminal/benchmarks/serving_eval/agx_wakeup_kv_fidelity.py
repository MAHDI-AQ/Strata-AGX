#!/usr/bin/env python3
"""Tier-2/3 Parked-Session Wake-Up KV Fidelity Probe.

Seeds a target session at 350K/512K context with a unique needle, drives >24
distinct decoy sessions to force Tier-2 RAM -> Tier-3 NVMe parking/eviction,
wakes the target session with a follow-up turn, and asserts:
- HTTP 200 and zero request errors
- empty_content_count == 0 (EMPTY-0229 regression guard)
- cached_tokens > 0 on the wake-up turn
- Exact target needle recall
- Zero cross-session bleed from decoy sessions
- Hardware safety pass via TelemetryCollector
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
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


def run_wakeup_kv_fidelity_probe(
    *,
    base_url: str,
    model: str,
    target_tokens: int = 358400,
    park_sessions: int = 28,
    park_tokens: int = 8192,
    park_concurrency: int = 4,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    git_sha: str = "0000000",
    run_nonce: str = "",
    request_fn: Callable[[Sequence[Mapping[str, Any]], str], Mapping[str, Any]] | None = None,
    collector_factory: Callable[[], TelemetryCollector] | None = None,
) -> dict[str, Any]:
    """Run Tier-2/3 parked-session wake-up KV fidelity probe."""
    if park_sessions <= 24:
        raise ValueError(f"park_sessions must be > 24 to force Tier-2/3 eviction, got {park_sessions}")
    clean_url = validate_gateway_base_url(base_url)
    enforce_model_policy(model)
    nonce = run_nonce or uuid.uuid4().hex[:8]

    target_sid = f"wakeup_{nonce}_target"
    target_needle = f"WAKEUP_NEEDLE_{nonce}_TARGET"
    park_sids = [f"wakeup_{nonce}_park_{i}" for i in range(park_sessions)]
    park_needles = [f"WAKEUP_NEEDLE_{nonce}_PARK_{i}" for i in range(park_sessions)]

    target_body = _synthesize_base_root(f"{nonce}_target", target_tokens)
    target_seed_msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": f"Remember exact verification code: {target_needle}.\n\n{target_body}",
        },
        {
            "role": "user",
            "content": f"Confirm you have stored the verification code {target_needle}. Reply with OK {target_needle}.",
        },
    ]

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
    try:
        # Phase 1: Seed target session at 350K/512K
        seed_res = dict(req_callable(target_seed_msgs, target_sid))
        seed_txt = str(seed_res.get("content_text", seed_res.get("text", "")))
        seed_empty = bool(seed_res.get("empty_content")) or (
            seed_res.get("finish_reason") == "stop" and not seed_txt.strip()
        )
        seed_ok = (
            int(seed_res.get("status_code", 0)) == 200
            and not seed_res.get("error")
            and not seed_empty
        )

        # Phase 2: Drive >24 distinct sessions to force Tier-2 RAM -> Tier-3 NVMe parking
        park_body = _synthesize_base_root(f"{nonce}_park", park_tokens)

        def _run_park(idx: int) -> dict[str, Any]:
            msgs = [
                {
                    "role": "system",
                    "content": f"Decoy session code: {park_needles[idx]}.\n\n{park_body}",
                },
                {
                    "role": "user",
                    "content": f"Reply with only the code {park_needles[idx]}.",
                },
            ]
            res = dict(req_callable(msgs, park_sids[idx]))
            txt = str(res.get("content_text", res.get("text", "")))
            empty = bool(res.get("empty_content")) or (
                res.get("finish_reason") == "stop" and not txt.strip()
            )
            return {
                "park_index": idx,
                "status_code": int(res.get("status_code", 0)),
                "error": res.get("error"),
                "empty_content": empty,
                "bleed_from_target": target_needle in txt,
            }

        park_results: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, park_concurrency)) as pool:
            futs = [pool.submit(_run_park, i) for i in range(park_sessions)]
            for fut in futs:
                park_results.append(fut.result(timeout=600.0))

        # Phase 3: Wake target session with multi-turn follow-up
        wake_msgs: list[dict[str, str]] = [
            *target_seed_msgs,
            {"role": "assistant", "content": seed_txt or f"OK {target_needle}"},
            {
                "role": "user",
                "content": "What was the exact verification code stored in the system message? Reply with only the code.",
            },
        ]
        wake_res = dict(req_callable(wake_msgs, target_sid))
        wake_txt = str(wake_res.get("content_text", wake_res.get("text", "")))
        wake_empty = bool(wake_res.get("empty_content")) or (
            wake_res.get("finish_reason") == "stop" and not wake_txt.strip()
        )
        wake_cached_tokens = int(wake_res.get("cached_tokens", 0) or 0)
        wake_ok = (
            int(wake_res.get("status_code", 0)) == 200
            and not wake_res.get("error")
            and not wake_empty
        )
        wake_recalled = target_needle in wake_txt
        wake_bleed = any(pn in wake_txt for pn in park_needles)

        hw_payload = col.stop()
    except Exception:
        col.stop()
        raise

    park_http_ok = all(r["status_code"] == 200 and not r.get("error") for r in park_results)
    empty_content_count = (
        int(seed_empty)
        + int(wake_empty)
        + sum(1 for r in park_results if r["empty_content"])
    )
    bleed_count = int(wake_bleed) + sum(1 for r in park_results if r["bleed_from_target"])
    hw_ok = bool(
        hw_payload.get("collector_ok")
        and hw_payload.get("pass")
        and float(hw_payload.get("max_temp_c", 0.0)) > 0.0
    )

    checks = {
        "seed_ok": seed_ok,
        "park_all_http_200": park_http_ok,
        "wake_ok": wake_ok,
        "wake_cached_tokens_gt_zero": wake_cached_tokens > 0,
        "wake_needle_recalled": wake_recalled,
        "zero_empty_content": empty_content_count == 0,
        "zero_cross_session_bleed": bleed_count == 0,
        "hardware_safety_pass": hw_ok,
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    return build_receipt_v1(
        git_sha=git_sha,
        binary_sha256="off_box_http",
        config_sha256="off_box_http",
        hardware_coord="4x_rtx4090_gateway",
        regime={
            "suite": "wakeup_kv_fidelity",
            "gateway_base_url": clean_url,
            "model": model,
            "target_tokens": target_tokens,
            "park_sessions": park_sessions,
            "park_tokens": park_tokens,
            "concurrency": park_concurrency,
            "prompt_len": target_tokens,
            "ignore_eos": False,
            "temp": 0.0,
            "seed": 42,
            "flags_active": ["tier2_tier3_wakeup_kv_fidelity"],
        },
        metrics={
            "checks": checks,
            "target_tokens": target_tokens,
            "park_sessions": park_sessions,
            "seed_ttft_ms": float(seed_res.get("ttft_ms") or 0.0),
            "wake_ttft_ms": float(wake_res.get("ttft_ms") or 0.0),
            "wake_cached_tokens": wake_cached_tokens,
            "wake_prompt_tokens": int(wake_res.get("prompt_tokens", 0) or 0),
            "wake_recalled": wake_recalled,
            "empty_content_count": empty_content_count,
            "cross_session_bleed_count": bleed_count,
        },
        statistical_tests={},
        hardware_safety=hw_payload,
        verdict=verdict,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tier-2/3 Parked-Session Wake-Up KV Fidelity Probe")
    ap.add_argument("--mode", choices=("dry-plan", "live"), default="dry-plan")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="default")
    ap.add_argument("--target-tokens", type=int, default=358400)
    ap.add_argument("--park-sessions", type=int, default=28)
    ap.add_argument("--park-tokens", type=int, default=8192)
    ap.add_argument("--park-concurrency", type=int, default=4)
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

    if args.mode == "dry-plan":
        plan = {
            "mode": "dry-plan",
            "suite": "wakeup_kv_fidelity",
            "gateway_base_url": clean_base,
            "model": args.model,
            "target_tokens": args.target_tokens,
            "park_sessions": args.park_sessions,
            "park_tokens": args.park_tokens,
        }
        print(json.dumps(plan, indent=2))
        return 0

    api_key = ""
    if args.api_key_file and args.api_key_file.is_file():
        api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    elif args.api_key_env and os.environ.get(args.api_key_env):
        api_key = os.environ[args.api_key_env].strip()

    receipt = run_wakeup_kv_fidelity_probe(
        base_url=clean_base,
        model=args.model,
        target_tokens=args.target_tokens,
        park_sessions=args.park_sessions,
        park_tokens=args.park_tokens,
        park_concurrency=args.park_concurrency,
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
