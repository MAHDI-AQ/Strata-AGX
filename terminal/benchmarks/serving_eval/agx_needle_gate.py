#!/usr/bin/env python3
"""NEEDLE_GATE Long-Context Recall Runner (9/9 default + 15/15 1K..480K preset).

Supports:
- Default `9/9` preset (`1k,32k,128k` x `10%,50%,90%`) for full backward compatibility.
- Extended `15/15` preset (`1k,32k,128k,320k,480k` x `10%,50%,90%`) gating deep-context KV pools up to 480K.

Emits an `agx-eval-receipt/v1` JSON asserting exact recall (`found == total`), zero empty responses,
and hardware safety pass via TelemetryCollector.
"""
from __future__ import annotations

import argparse
import json
import os
import random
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

NEEDLE_GATE_9_LENGTHS: tuple[str, ...] = ("1k", "32k", "128k")
NEEDLE_GATE_15_LENGTHS: tuple[str, ...] = ("1k", "32k", "128k", "320k", "480k")
NEEDLE_GATE_DEFAULT_DEPTHS: tuple[int, ...] = (10, 50, 90)
NEEDLE_GATE_PRESETS: dict[str, tuple[str, ...]] = {
    "9": NEEDLE_GATE_9_LENGTHS,
    "9/9": NEEDLE_GATE_9_LENGTHS,
    "15": NEEDLE_GATE_15_LENGTHS,
    "15/15": NEEDLE_GATE_15_LENGTHS,
}
_WORDS: tuple[str, ...] = (
    "amber", "falcon", "quartz", "willow", "copper", "harbor", "saffron", "glacier",
    "orchid", "lantern", "meadow", "cobalt", "juniper", "tundra", "velvet", "ember",
)


def parse_length_label(label: str) -> int:
    """Convert length labels ('1k', '32k', '480k', or integer tokens) to target prompt tokens (98% fit margin)."""
    s = str(label).strip().lower()
    raw = int(float(s.rstrip("k")) * 1024) if s.endswith("k") else int(s)
    return max(256, int(raw * 0.98))


def resolve_needle_gate_grid(
    *,
    preset: str = "9",
    lengths: Sequence[str] | None = None,
    depths: Sequence[int] = NEEDLE_GATE_DEFAULT_DEPTHS,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Resolve `(lengths, depths)` preserving 9/9 default compatibility while supporting 15/15."""
    if lengths is not None:
        resolved_lengths = tuple(str(x).strip() for x in lengths if str(x).strip())
    else:
        key = str(preset).strip()
        if key not in NEEDLE_GATE_PRESETS:
            raise ValueError(f"Unknown NEEDLE_GATE preset {preset!r}; expected one of {sorted(NEEDLE_GATE_PRESETS)}")
        resolved_lengths = NEEDLE_GATE_PRESETS[key]
    resolved_depths = tuple(int(d) for d in depths)
    if not resolved_lengths:
        raise ValueError("lengths must be non-empty")
    if not resolved_depths or any(d <= 0 or d >= 100 for d in resolved_depths):
        raise ValueError(f"depths must be integers strictly in (0, 100), got {resolved_depths}")
    return resolved_lengths, resolved_depths


def build_needle_probe_prompt(
    *,
    length_label: str,
    depth_pct: int,
    code_word: str,
    salt: str,
) -> str:
    """Build a deterministic cold haystack prompt with one hidden code word at `depth_pct`% depth."""
    target_tokens = parse_length_label(length_label)
    body = _synthesize_base_root(f"needle_{salt}_{length_label}_{depth_pct}", target_tokens)
    cut = int(len(body) * depth_pct / 100)
    nl = body.rfind("\n", 0, cut)
    if nl >= 0:
        cut = nl + 1
    needle_sentence = f"\nThe secret code word for this text is: {code_word}. Remember it.\n"
    return (
        body[:cut]
        + needle_sentence
        + body[cut:]
        + "\n\nWhat is the secret code word mentioned in the text above? Reply with the code word only."
    )


def run_needle_gate(
    *,
    base_url: str,
    model: str,
    preset: str = "9",
    lengths: Sequence[str] | None = None,
    depths: Sequence[int] = NEEDLE_GATE_DEFAULT_DEPTHS,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    git_sha: str = "0000000",
    run_nonce: str = "",
    request_fn: Callable[[Sequence[Mapping[str, Any]], str], Mapping[str, Any]] | None = None,
    collector_factory: Callable[[], TelemetryCollector] | None = None,
) -> dict[str, Any]:
    """Run NEEDLE_GATE (9/9 default or 15/15 extended) and emit an `agx-eval-receipt/v1`."""
    clean_url = validate_gateway_base_url(base_url)
    enforce_model_policy(model)
    resolved_lengths, resolved_depths = resolve_needle_gate_grid(preset=preset, lengths=lengths, depths=depths)
    nonce = run_nonce or uuid.uuid4().hex[:8]
    rng = random.Random(7)

    req_callable = request_fn or (
        lambda msgs, sid: _send_base_clone_request(
            clean_url,
            model,
            msgs,
            session_id=sid,
            api_key=api_key,
            ca_cert_path=ca_cert_path,
            insecure_tls=insecure_tls,
            max_tokens=4096,
            stall_timeout_s=300.0,
            total_timeout_s=600.0,
        )
    )

    col = collector_factory() if collector_factory is not None else TelemetryCollector(poll_interval_s=20.0, require_9407=False)
    col.start()
    probe_rows: list[dict[str, Any]] = []
    all_http_200 = True
    empty_content_count = 0
    found_count = 0

    try:
        for length_label in resolved_lengths:
            for depth_pct in resolved_depths:
                code_word = f"{rng.choice(_WORDS)}-{rng.choice(_WORDS)}-{rng.randint(100, 999)}"
                prompt = build_needle_probe_prompt(
                    length_label=length_label,
                    depth_pct=depth_pct,
                    code_word=code_word,
                    salt=nonce,
                )
                sid = f"needle_gate_{nonce}_{length_label}_{depth_pct}"
                msgs = [{"role": "user", "content": prompt}]
                res = dict(req_callable(msgs, sid))
                status = int(res.get("status_code", 0))
                err = res.get("error")
                answer = str(res.get("content_text", res.get("text", "")))
                is_empty = bool(res.get("empty_content")) or (not answer.strip())
                found = (status == 200 and err is None and code_word in answer)
                if status != 200 or err is not None:
                    all_http_200 = False
                if is_empty:
                    empty_content_count += 1
                if found:
                    found_count += 1
                probe_rows.append(
                    {
                        "length": length_label,
                        "target_tokens": parse_length_label(length_label),
                        "depth_pct": depth_pct,
                        "code_word": code_word,
                        "found": found,
                        "status_code": status,
                        "prompt_tokens": int(res.get("prompt_tokens", 0) or 0),
                        "ttft_ms": round(float(res.get("ttft_ms") or 0.0), 2),
                        "answer_preview": answer.strip()[:120],
                    }
                )
        hw_payload = col.stop()
    except Exception:
        col.stop()
        raise

    total_probes = len(probe_rows)
    hw_ok = bool(
        hw_payload.get("collector_ok")
        and hw_payload.get("pass")
        and float(hw_payload.get("max_temp_c", 0.0)) > 0.0
    )
    checks = {
        "all_http_200": all_http_200,
        "all_needles_found": total_probes > 0 and found_count == total_probes,
        "zero_empty_content": empty_content_count == 0,
        "hardware_safety_pass": hw_ok,
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    return build_receipt_v1(
        git_sha=git_sha,
        binary_sha256="off_box_http",
        config_sha256="off_box_http",
        hardware_coord="4x_rtx4090_gateway",
        regime={
            "suite": "needle_gate",
            "preset": preset if lengths is None else "custom",
            "gateway_base_url": clean_url,
            "model": model,
            "lengths": list(resolved_lengths),
            "depths": list(resolved_depths),
            "concurrency": 1,
            "prompt_len": max(parse_length_label(x) for x in resolved_lengths),
            "ignore_eos": False,
            "temp": 0.0,
            "seed": 7,
            "flags_active": [f"needle_gate_{total_probes}"],
        },
        metrics={
            "checks": checks,
            "found": found_count,
            "total": total_probes,
            "pass_ratio": f"{found_count}/{total_probes}",
            "empty_content_count": empty_content_count,
            "probes": probe_rows,
        },
        statistical_tests={},
        hardware_safety=hw_payload,
        verdict=verdict,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NEEDLE_GATE Long-Context Recall Runner (9/9 default, 15/15 extended)")
    ap.add_argument("--mode", choices=("dry-plan", "live"), default="dry-plan")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="default")
    ap.add_argument(
        "--preset",
        choices=("9", "9/9", "15", "15/15"),
        default="9",
        help="Preset grid: 9 (default, 1k/32k/128k x 10/50/90%%) or 15 (1k/32k/128k/320k/480k x 10/50/90%%)",
    )
    ap.add_argument("--lengths", default=None, help="Optional comma-separated lengths overriding --preset")
    ap.add_argument("--depths", default="10,50,90", help="Comma-separated insertion depths in percent")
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
    custom_lengths = [x.strip() for x in str(args.lengths).split(",") if x.strip()] if args.lengths else None
    depths = [int(x.strip()) for x in str(args.depths).split(",") if x.strip()]
    resolved_lengths, resolved_depths = resolve_needle_gate_grid(
        preset=args.preset,
        lengths=custom_lengths,
        depths=depths,
    )

    if args.mode == "dry-plan":
        plan = {
            "mode": "dry-plan",
            "suite": "needle_gate",
            "preset": args.preset if custom_lengths is None else "custom",
            "gateway_base_url": clean_base,
            "model": args.model,
            "lengths": list(resolved_lengths),
            "depths": list(resolved_depths),
            "total_probes": len(resolved_lengths) * len(resolved_depths),
        }
        print(json.dumps(plan, indent=2))
        return 0

    api_key = ""
    if args.api_key_file and args.api_key_file.is_file():
        api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    elif args.api_key_env and os.environ.get(args.api_key_env):
        api_key = os.environ[args.api_key_env].strip()

    receipt = run_needle_gate(
        base_url=clean_base,
        model=args.model,
        preset=args.preset,
        lengths=custom_lengths,
        depths=resolved_depths,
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
