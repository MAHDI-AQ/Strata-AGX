#!/usr/bin/env python3
"""Decode batch-row compute-knee profiling harness (`STRATA_SPEC_ROW_BUDGET`).

Sweeps total active speculative verification rows `N` (default: 24, 48, 72, 96, 128, 160)
against an OpenAI-compatible Strata-AGX server endpoint or emits ready-to-run shell matrices
with `--dry-run`, measuring aggregate tok/s, per-slot tok/s, ITL p50/p99, and locating the
Bole/TreeWY bandwidth-to-compute knee on Ada (sm_89) and Ampere (sm_86) topologies.

Usage examples:
  # Offline self-check & knee-math dry run (zero GPU touch)
  python3 tools/agx/sweep_spec_row_knee.py --dry-run --arch ada
  python3 tools/agx/sweep_spec_row_knee.py --dry-run --arch ampere

  # Live measurement against a running endpoint (one point per server restart
  # with STRATA_SPEC_ROW_BUDGET=$N, or single-point --budget N):
  python3 tools/agx/sweep_spec_row_knee.py --base-url http://127.0.0.1:8096/v1 \\
      --model swift-qwen4 --slots 24 --groups 4 --budget 96 --max-tokens 192
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_ROW_SWEEP = (24, 48, 72, 96, 128, 160)

ARCH_PROFILES: dict[str, dict[str, Any]] = {
    "ada": {
        "name": "4x RTX 4090 (sm_89)",
        "default_slots": 24,
        "default_groups": 4,
        "default_wt": 32,
        "expected_knee_range": (96, 128),
        "recommended_env": {
            "STRATA_GRAPH_KEY_COLLAPSE": "1",
            "STRATA_PIPED_MTP_ADAPTIVE_DEPTH": "1",
            "STRATA_PIPED_SUFFIX": "1",
            "STRATA_DEC_SHORT_BATCH_MMA": "0",
            "STRATA_SPLIT_HEAD_BM64_TOPK64": "1",
            "STRATA_PLE_POSTOPS_FAST": "1",
        },
    },
    "ampere": {
        "name": "2x RTX 3090 (sm_86)",
        "default_slots": 12,
        "default_groups": 2,
        "default_wt": 32,
        "expected_knee_range": (48, 64),
        "recommended_env": {
            "STRATA_GRAPH_KEY_COLLAPSE": "1",
            "STRATA_PIPED_MTP_ADAPTIVE_DEPTH": "1",
            "STRATA_PIPED_SUFFIX": "1",
            "STRATA_DEC_SHORT_BATCH_MMA": "0",
            "STRATA_SPLIT_HEAD_BM64_TOPK64": "1",
            "STRATA_QSA_SMEM_CARVEOUT": "1",
            "STRATA_PLE_POSTOPS_FAST": "0",
        },
    },
}

DEFAULT_PROMPTS = (
    "Write a concise Python implementation of a lock-free ring buffer with unit tests.",
    "Explain memory coalescing and bank conflicts in CUDA shared memory with a short example.",
    "Draft a minimal C++20 thread pool supporting futures and graceful shutdown.",
    "Summarize the trade-offs between paged KV caches and contiguous arena allocators.",
)


@dataclass
class KneePoint:
    budget_rows: int
    per_group_cap: int
    slots: int
    groups: int
    wall_s: float
    total_completion_tokens: int
    agg_tok_s: float
    per_slot_tok_s: float
    itl_p50_ms: float
    itl_p99_ms: float
    ttft_p50_ms: float
    ok_requests: int
    failed_requests: int


def compute_group_cap(budget_rows: int, active_groups: int, g_active: int, wt_cap: int) -> int:
    """Mirror `compute_knee_group_row_budget` in `piped_spec_cascade.hpp`."""
    if budget_rows <= 0 or active_groups <= 0:
        return wt_cap
    per_group = budget_rows // active_groups
    if per_group < g_active:
        per_group = g_active
    if per_group > wt_cap:
        per_group = wt_cap
    return per_group


def detect_knee(points: list[KneePoint], efficiency_floor: float = 0.55) -> dict[str, Any]:
    """Identify the Bole/TreeWY compute knee from measured or modeled points.

    Knee criterion: highest `budget_rows` whose marginal throughput gain per added row
    stays >= `efficiency_floor` of the initial slope (or peak aggregate tok/s if monotonic).
    """
    if not points:
        return {"knee_budget_rows": 0, "reason": "no points"}
    ordered = sorted(points, key=lambda p: p.budget_rows)
    if len(ordered) == 1:
        return {
            "knee_budget_rows": ordered[0].budget_rows,
            "peak_agg_tok_s": ordered[0].agg_tok_s,
            "reason": "single point",
        }
    peak = max(ordered, key=lambda p: p.agg_tok_s)
    base_slope = 0.0
    knee = ordered[0]
    for prev, cur in zip(ordered, ordered[1:]):
        d_rows = max(1, cur.budget_rows - prev.budget_rows)
        slope = (cur.agg_tok_s - prev.agg_tok_s) / d_rows
        if base_slope <= 0.0 and slope > 0.0:
            base_slope = slope
            knee = cur
            continue
        if base_slope > 0.0 and slope >= efficiency_floor * base_slope and cur.agg_tok_s >= knee.agg_tok_s:
            knee = cur
    return {
        "knee_budget_rows": knee.budget_rows,
        "knee_per_group_cap": knee.per_group_cap,
        "knee_agg_tok_s": round(knee.agg_tok_s, 1),
        "peak_budget_rows": peak.budget_rows,
        "peak_agg_tok_s": round(peak.agg_tok_s, 1),
        "itl_p50_at_knee_ms": round(knee.itl_p50_ms, 2),
        "reason": f"marginal slope >= {efficiency_floor:.0%} of initial bandwidth-regime slope",
    }


def _stream_one_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: str,
    timeout_s: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    itls_ms: list[float] = []
    chunks = 0
    completion_tokens = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    obj = json.loads(body)
                except json.JSONDecodeError:
                    continue
                usage = obj.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = max(completion_tokens, usage["completion_tokens"])
                choices = obj.get("choices") or []
                delta = (choices[0].get("delta") or {}) if choices else {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    elif last_tok_t is not None:
                        itls_ms.append((now - last_tok_t) * 1000.0)
                    last_tok_t = now
                    chunks += 1
        toks = completion_tokens if completion_tokens > 0 else chunks
        ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else 0.0
        return {"ok": True, "tokens": toks, "ttft_ms": ttft_ms, "itls_ms": itls_ms}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "error": str(exc), "tokens": 0, "ttft_ms": 0.0, "itls_ms": []}


def measure_budget_point(
    base_url: str,
    model: str,
    slots: int,
    groups: int,
    wt_cap: int,
    budget_rows: int,
    max_tokens: int,
    api_key: str,
    timeout_s: float,
) -> KneePoint:
    g_active = max(1, (slots + groups - 1) // groups)
    per_group = compute_group_cap(budget_rows, groups, g_active, wt_cap)
    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as pool:
        futs = [
            pool.submit(
                _stream_one_request,
                base_url,
                model,
                DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)] + f" [worker={i}]",
                max_tokens,
                api_key,
                timeout_s,
            )
            for i in range(slots)
        ]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    wall_s = max(1e-6, time.perf_counter() - t_start)

    ok_res = [r for r in results if r["ok"]]
    all_itls = [ms for r in ok_res for ms in r["itls_ms"]]
    all_ttfts = [r["ttft_ms"] for r in ok_res if r["ttft_ms"] > 0.0]
    total_toks = sum(r["tokens"] for r in ok_res)
    agg_tok_s = total_toks / wall_s
    per_slot = agg_tok_s / max(1, len(ok_res))

    all_itls.sort()
    p50_itl = statistics.median(all_itls) if all_itls else 0.0
    p99_itl = all_itls[min(len(all_itls) - 1, int(math.ceil(0.99 * len(all_itls))) - 1)] if all_itls else 0.0
    p50_ttft = statistics.median(all_ttfts) if all_ttfts else 0.0

    return KneePoint(
        budget_rows=budget_rows,
        per_group_cap=per_group,
        slots=slots,
        groups=groups,
        wall_s=round(wall_s, 3),
        total_completion_tokens=total_toks,
        agg_tok_s=round(agg_tok_s, 2),
        per_slot_tok_s=round(per_slot, 2),
        itl_p50_ms=round(p50_itl, 2),
        itl_p99_ms=round(p99_itl, 2),
        ttft_p50_ms=round(p50_ttft, 2),
        ok_requests=len(ok_res),
        failed_requests=len(results) - len(ok_res),
    )


def build_dry_run_plan(arch: str, rows: list[int], slots: int, groups: int, wt_cap: int) -> dict[str, Any]:
    prof = ARCH_PROFILES[arch]
    g_active = max(1, (slots + groups - 1) // groups)
    matrix = []
    synthetic_points: list[KneePoint] = []
    # Roofline-shaped analytical preview purely to validate knee-detection math offline
    knee_mid = sum(prof["expected_knee_range"]) / 2.0
    peak_scale = 2600.0 if arch == "ada" else 920.0
    for n in rows:
        cap_g = compute_group_cap(n, groups, g_active, wt_cap)
        eff_total = cap_g * groups
        # Bandwidth-bound linear ramp below knee_mid, saturating compute roofline above knee_mid
        util = eff_total / (eff_total + 0.35 * knee_mid)
        agg = peak_scale * util * (1.0 if n <= knee_mid else 1.0 - 0.04 * ((n - knee_mid) / knee_mid))
        env_line = " ".join(
            [f"{k}={v}" for k, v in prof["recommended_env"].items()]
            + [f"STRATA_SPEC_ROW_BUDGET={n}"]
        )
        matrix.append(
            {
                "budget_rows": n,
                "per_group_cap": cap_g,
                "max_active_rows": eff_total,
                "max_drafts_per_slot": max(0, (cap_g // g_active) - 1),
                "env_prefix": env_line,
            }
        )
        synthetic_points.append(
            KneePoint(
                budget_rows=n,
                per_group_cap=cap_g,
                slots=slots,
                groups=groups,
                wall_s=10.0,
                total_completion_tokens=int(agg * 10.0),
                agg_tok_s=round(agg, 2),
                per_slot_tok_s=round(agg / slots, 2),
                itl_p50_ms=round(1000.0 / max(1.0, agg / slots), 2),
                itl_p99_ms=round(1350.0 / max(1.0, agg / slots), 2),
                ttft_p50_ms=180.0,
                ok_requests=slots,
                failed_requests=0,
            )
        )
    return {
        "mode": "dry-run",
        "arch": arch,
        "profile": prof["name"],
        "slots": slots,
        "groups": groups,
        "wt_cap": wt_cap,
        "expected_knee_range": list(prof["expected_knee_range"]),
        "sweep_matrix": matrix,
        "synthetic_knee_check": detect_knee(synthetic_points),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sweep STRATA_SPEC_ROW_BUDGET to locate the decode compute knee.")
    ap.add_argument("--arch", choices=sorted(ARCH_PROFILES), default="ada", help="Hardware profile preset.")
    ap.add_argument(
        "--rows",
        default=",".join(str(x) for x in DEFAULT_ROW_SWEEP),
        help="Comma-separated total batch row budgets (default: 24,48,72,96,128,160).",
    )
    ap.add_argument("--budget", type=int, default=0, help="Measure a single STRATA_SPEC_ROW_BUDGET value live.")
    ap.add_argument("--slots", type=int, default=0, help="Concurrent decode slots (default from --arch).")
    ap.add_argument("--groups", type=int, default=0, help="Pipeline batch groups (default from --arch).")
    ap.add_argument("--wt", type=int, default=0, help="Compiled STRATA_WINDOW_MAX_T (default from --arch).")
    ap.add_argument("--base-url", default="", help="OpenAI-compatible /v1 base URL for live measurement.")
    ap.add_argument("--model", default="swift-qwen4", help="Served model name.")
    ap.add_argument("--api-key", default="", help="Optional bearer token (prefer env var in callers).")
    ap.add_argument("--max-tokens", type=int, default=192, help="Completion tokens per slot.")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds.")
    ap.add_argument("--dry-run", action="store_true", help="Emit sweep matrix & self-test knee math offline.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args(argv)

    prof = ARCH_PROFILES[args.arch]
    slots = args.slots or prof["default_slots"]
    groups = args.groups or prof["default_groups"]
    wt_cap = args.wt or prof["default_wt"]
    rows = [int(x.strip()) for x in args.rows.split(",") if x.strip()]

    if args.dry_run:
        report = build_dry_run_plan(args.arch, rows, slots, groups, wt_cap)
        text = json.dumps(report, indent=2)
        if args.out_json:
            args.out_json.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    if not args.base_url:
        ap.error("--base-url is required for live sweeps (or pass --dry-run explicitly).")

    budgets = [args.budget] if args.budget > 0 else rows
    points = [
        measure_budget_point(
            args.base_url, args.model, slots, groups, wt_cap, b, args.max_tokens, args.api_key, args.timeout
        )
        for b in budgets
    ]
    report = {
        "mode": "live",
        "arch": args.arch,
        "profile": prof["name"],
        "slots": slots,
        "groups": groups,
        "wt_cap": wt_cap,
        "points": [asdict(p) for p in points],
        "knee": detect_knee(points),
    }
    text = json.dumps(report, indent=2)
    if args.out_json:
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
