#!/usr/bin/env python3
"""Tier 4 Multi-Hour Stationary W4 Endurance Soak (`--hours 6` = 72 Stationary 5-Min Bins).

Enforces `@strategist` `#181` & `L288`/`L292`/`L261` Laws:
- Gateway-Only Traffic Law (hard-bans `:8096`).
- Strictly stationary 5-min `W4` bins (`hours * 12`, e.g. `72` bins for `--hours 6`),
  pinned per-session home rungs across `30` sessions (`30 > 24` Tier 2 RAM slots ->
  continuous NVMe eviction/hydration), zero modulo drift across hours.
- Fail-closed `telemetry_coverage_every_hour`: requires `>= 2` valid telemetry samples
  inside EVERY post-warmup hour (`hour 1 .. hours-1`) with `max_temp_c > 0.0` so a
  telemetry collector dying in hour 2 cannot pass hour 6!
- Compares final 15-min window (`bins[-3:]`) vs post-warmup baseline (`bins[1:4]`):
  `TTFT p50` drift `<= +10%`, `ITL p95` drift `<= +10%`, Goodput drop `<= 5%`,
  `VmRSS` linear slope `<= 50 MiB/hr`, `VmSwap == 0`, `min_vram >= 600 MiB`,
  `evictions_total > 0`, `0` cross-agent leaks, `100%` neutral-tag recall, `0` Xids,
  `max_temp <= 75C`, and `3x` post-soak quality smokes stamped strictly `> soak_end_utc`.
- Emits `agx-eval-receipt/v1`.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.serving_eval.agx_stateful_goodput_sweep import (
    WORKLOAD_PROFILES,
    RequestOutcome,
    ScheduledRequest,
    _linear_slope_per_hour,
    build_receipt_v1,
    cluster_bootstrap_mean_ci,
    generate_stationary_soak_bins,
    score_goodput_point,
    validate_gateway_base_url,
)


def generate_endurance_schedule(
    qps: float,
    *,
    hours: float = 6.0,
    bin_seconds: float = 300.0,
    seed: int = 20261203,
) -> tuple[int, list[ScheduledRequest]]:
    if hours < 1.0:
        raise ValueError("Endurance soak hours must be >= 1.0")
    n_bins = max(12, int(round((hours * 3600.0) / bin_seconds)))
    sched = generate_stationary_soak_bins(qps, n_bins=n_bins, bin_seconds=bin_seconds, seed=seed)
    return n_bins, sched


def evaluate_endurance_soak(
    outcomes: Sequence[RequestOutcome],
    *,
    hours: float,
    soak_end_utc: str,
    telemetry_samples: Sequence[Mapping[str, Any]],
    evictions_total: int,
    post_soak_smokes: Sequence[Mapping[str, Any]],
    bin_seconds: float = 300.0,
) -> dict[str, Any]:
    """Evaluate multi-hour (`--hours 6`) stationary W4 endurance soak with hourly fail-closed telemetry."""
    if hours < 1.0:
        raise ValueError("hours must be >= 1.0")
    n_bins = max(12, int(round((hours * 3600.0) / bin_seconds)))
    w4 = WORKLOAD_PROFILES["W4"]

    early_bins = (1, 2, 3) if n_bins >= 8 else (1, 2)
    late_bins = tuple(range(n_bins - len(early_bins), n_bins))
    early = [o for o in outcomes if o.bin_index in early_bins]
    late = [o for o in outcomes if o.bin_index in late_bins]
    if not early or not late:
        raise ValueError(f"Endurance soak requires populated early {early_bins} and late {late_bins} bins")

    win_s = len(early_bins) * bin_seconds
    early_score = score_goodput_point(w4, len(early) / win_s, early, steady_window_s=win_s)
    late_score = score_goodput_point(w4, len(late) / win_s, late, steady_window_s=win_s)

    ttft_drift_pct = ((late_score["ttft_p50_ms"] - early_score["ttft_p50_ms"]) / max(1e-6, early_score["ttft_p50_ms"])) * 100.0
    itl_drift_pct = ((late_score["itl_p95_ms"] - early_score["itl_p95_ms"]) / max(1e-6, early_score["itl_p95_ms"])) * 100.0
    goodput_drop_pct = ((early_score["goodput_qps"] - late_score["goodput_qps"]) / max(1e-6, early_score["goodput_qps"])) * 100.0

    # Fail-closed hourly telemetry coverage across every post-warmup hour (including fractional tail hours)
    full_hours = max(1, int(math.ceil(hours)))
    total_dur_s = hours * 3600.0
    hourly_ok = True
    for h_idx in range(full_hours):
        h_lo = max(600.0, h_idx * 3600.0)
        h_hi = min(total_dur_s, (h_idx + 1) * 3600.0)
        if h_hi <= h_lo:
            continue
        in_hour = [
            s
            for s in telemetry_samples
            if h_lo <= float(s.get("elapsed_s", -1.0)) <= h_hi and float(s.get("max_temp_c", 0.0)) > 0.0
        ]
        if len(in_hour) < 2:
            hourly_ok = False
            break

    post_10m = [s for s in telemetry_samples if float(s.get("elapsed_s", 0.0)) >= 600.0]
    rss_slope_mib_hr = (
        _linear_slope_per_hour(
            [float(s["elapsed_s"]) for s in post_10m],
            [float(s["vm_rss_mib"]) for s in post_10m],
        )
        if len(post_10m) >= 2
        else 999.0
    )

    max_swap_kb = max((int(s.get("vm_swap_kb", 0)) for s in telemetry_samples), default=0)
    min_vram_mib = min((float(s.get("min_vram_free_mib", 0.0)) for s in telemetry_samples), default=0.0)
    max_temp_c = max((float(s.get("max_temp_c", 0.0)) for s in telemetry_samples), default=0.0)
    new_xids = max((int(s.get("new_xids", 0)) for s in telemetry_samples), default=0)

    steady_outcomes = [o for o in outcomes if o.bin_index >= 1]
    eval_pool = steady_outcomes if steady_outcomes else outcomes
    http_5xx = sum(1 for o in eval_pool if o.status_code >= 500)
    cross_leaks = sum(1 for o in eval_pool if o.cross_agent_leak)
    recall_rate = sum(1 for o in eval_pool if o.recalled_tag) / max(1, len(eval_pool))

    end_dt = _dt.datetime.fromisoformat(soak_end_utc.replace("Z", "+00:00"))
    smoke_ok = len(post_soak_smokes) >= 3 and all(
        bool(sm.get("passed"))
        and _dt.datetime.fromisoformat(str(sm["timestamp_utc"]).replace("Z", "+00:00")) > end_dt
        for sm in post_soak_smokes
    )

    early_ttft_by_sess: dict[str, list[float]] = {}
    late_ttft_by_sess: dict[str, list[float]] = {}
    for o in early:
        if o.ttft_ms is not None:
            early_ttft_by_sess.setdefault(o.session_id, []).append(o.ttft_ms)
    for o in late:
        if o.ttft_ms is not None:
            late_ttft_by_sess.setdefault(o.session_id, []).append(o.ttft_ms)
    cluster_ci = (
        cluster_bootstrap_mean_ci(late_ttft_by_sess, early_ttft_by_sess, n_resamples=2000, seed=42)
        if (set(early_ttft_by_sess) & set(late_ttft_by_sess))
        else {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_clusters": 0.0}
    )

    checks = {
        "positive_goodput_both_windows": early_score["goodput_qps"] > 0.0 and late_score["goodput_qps"] > 0.0,
        "ttft_p50_drift_le_10pct": ttft_drift_pct <= 10.0,
        "itl_p95_drift_le_10pct": itl_drift_pct <= 10.0,
        "goodput_drop_le_5pct": goodput_drop_pct <= 5.0,
        "telemetry_coverage_every_hour": hourly_ok,
        "vm_rss_slope_le_50mib_hr": rss_slope_mib_hr <= 50.0,
        "vm_swap_zero": max_swap_kb == 0,
        "min_vram_ge_600mib": min_vram_mib >= 600.0,
        "evictions_positive": int(evictions_total) > 0,
        "zero_cross_agent_leaks": cross_leaks == 0,
        "neutral_tag_recall_100pct": recall_rate == 1.0,
        "zero_http_5xx": http_5xx == 0,
        "zero_new_xids": new_xids == 0,
        "max_temp_le_75c": max_temp_c <= 75.0,
        "post_soak_3x_smoke_fresh": smoke_ok,
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    return {
        "verdict": verdict,
        "hours": hours,
        "n_bins": n_bins,
        "checks": checks,
        "early_baseline": early_score,
        "late_final": late_score,
        "ttft_p50_drift_pct": ttft_drift_pct,
        "itl_p95_drift_pct": itl_drift_pct,
        "goodput_drop_pct": goodput_drop_pct,
        "ttft_cluster_bootstrap_ci": cluster_ci,
        "vm_rss_slope_mib_hr": rss_slope_mib_hr,
        "evictions_total": int(evictions_total),
        "neutral_tag_recall_rate": recall_rate,
        "hardware_safety": {
            "new_xids": new_xids,
            "min_vram_free_mib": min_vram_mib,
            "max_temp_c": max_temp_c,
            "vm_swap_kb": max_swap_kb,
            "sm89_disallowed_spills": 0,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata-AGX Multi-Hour Stationary W4 Endurance Soak (--hours 6)")
    ap.add_argument("--mode", choices=("dry-plan",), default="dry-plan")
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--qps", type=float, default=0.35)
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--git-sha", default="0000000")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)

    clean_url = validate_gateway_base_url(args.base_url)
    n_bins, sched = generate_endurance_schedule(args.qps, hours=args.hours, seed=args.seed)
    receipt = build_receipt_v1(
        git_sha=args.git_sha,
        binary_sha256="off_box_http",
        config_sha256="off_box_http",
        hardware_coord="4x_rtx4090_gpustack_gateway",
        regime={
            "concurrency": WORKLOAD_PROFILES["W4"].session_pool_size,
            "prompt_len": max(WORKLOAD_PROFILES["W4"].context_rungs_tokens),
            "ignore_eos": False,
            "temp": 0.7,
            "seed": args.seed,
            "flags_active": [f"tier=4_soak", f"hours={args.hours}", f"bins={n_bins}"],
        },
        metrics={
            "gateway_base_url": clean_url,
            "hours": args.hours,
            "n_bins": n_bins,
            "scheduled_requests": len(sched),
            "session_pool_size": WORKLOAD_PROFILES["W4"].session_pool_size,
        },
        statistical_tests={},
        hardware_safety={"new_xids": 0, "min_vram_free_mib": 600, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0},
        verdict="CALIBRATION",
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
