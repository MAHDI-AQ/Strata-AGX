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

import concurrent.futures
import time
import uuid
from tools.eval_core.telemetry_collector import TelemetryCollector, query_exporter_9407
from benchmarks.serving_eval.agx_stateful_goodput_sweep import (
    SessionPrefixStore,
    _send_live_sse_request,
    WORKLOAD_PROFILES,
    RequestOutcome,
    ScheduledRequest,
    _linear_slope_per_hour,
    build_receipt_v1,
    cluster_bootstrap_mean_ci,
    generate_stationary_soak_bins,
    score_goodput_point,
    validate_gateway_base_url,
    wait_for_9407_drain,
)


def generate_endurance_schedule(
    qps: float,
    *,
    hours: float = 6.0,
    bin_seconds: float = 300.0,
    seed: int = 20261203,
    run_nonce: str = "",
) -> tuple[int, list[ScheduledRequest]]:
    if hours < 1.0:
        raise ValueError("Endurance soak hours must be >= 1.0")
    n_bins = max(12, int(round((hours * 3600.0) / bin_seconds)))
    sched = generate_stationary_soak_bins(
        qps, n_bins=n_bins, bin_seconds=bin_seconds, seed=seed, run_nonce=run_nonce
    )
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


def _utc_iso_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def run_endurance_dry_validate(*, hours: float = 6.0, qps: float = 0.35, seed: int = 20261203) -> dict[str, Any]:
    """Offline `--hours 6` drift/rollover & hourly telemetry contract validation."""
    n_bins, sched = generate_endurance_schedule(qps, hours=hours, seed=seed)
    outcomes = [
        RequestOutcome(
            req_id=item.req_id,
            session_id=item.session_id,
            is_warm=(idx >= WORKLOAD_PROFILES["W4"].session_pool_size),
            status_code=200,
            ttft_ms=1200.0 if idx >= WORKLOAD_PROFILES["W4"].session_pool_size else 18000.0,
            itl_p95_ms=12.0,
            total_ms=2500.0,
            completion_tokens=item.max_tokens,
            recalled_tag=True,
            cross_agent_leak=False,
            bin_index=item.bin_index,
            prompt_tokens=item.context_tokens,
        )
        for idx, item in enumerate(sched)
    ]
    full_hours = max(1, int(math.ceil(hours)))
    telem_samples: list[dict[str, Any]] = []
    for h in range(full_hours):
        base_s = max(620.0, h * 3600.0 + 120.0)
        telem_samples.append({"elapsed_s": base_s, "vm_rss_mib": 48000.0 + h * 4.0, "vm_swap_kb": 0, "min_vram_free_mib": 2100.0, "max_temp_c": 65.0, "new_xids": 0})
        telem_samples.append({"elapsed_s": base_s + 600.0, "vm_rss_mib": 48000.0 + h * 4.0 + 1.0, "vm_swap_kb": 0, "min_vram_free_mib": 2100.0, "max_temp_c": 66.0, "new_xids": 0})
    soak_end = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0)
    smokes = [
        {"passed": True, "verdict": "PASS", "timestamp_utc": (soak_end + _dt.timedelta(seconds=5 + i)).isoformat().replace("+00:00", "Z")}
        for i in range(3)
    ]
    return evaluate_endurance_soak(
        outcomes,
        hours=hours,
        soak_end_utc=soak_end.isoformat().replace("+00:00", "Z"),
        telemetry_samples=telem_samples,
        evictions_total=max(1, len(sched) // 10),
        post_soak_smokes=smokes,
    )


def run_endurance_live(
    base_url: str,
    model: str,
    *,
    api_key: str = "",
    hours: float = 1.0,
    qps: float = 0.35,
    seed: int = 20261203,
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    bin_seconds: float = 300.0,
) -> dict[str, Any]:
    """Run live concurrent W4 mixed-fleet endurance soak (`12` x 5m bins for `--hours 1`) with 20s telemetry."""
    clean_url = validate_gateway_base_url(base_url)
    n_bins, sched = generate_endurance_schedule(qps, hours=hours, bin_seconds=bin_seconds, seed=seed, run_nonce=uuid.uuid4().hex[:6])
    session_store = SessionPrefixStore(prompt_scale=1.0)
    max_workers = max(1, min(32, WORKLOAD_PROFILES["W4"].session_pool_size))

    try:
        ev_start = int(query_exporter_9407(timeout=2.0).get("strata_conv_cache_evictions_total", 0.0))
    except Exception:
        ev_start = 0

    collector = TelemetryCollector(poll_interval_s=20.0, require_9407=True)
    collector.start()
    bin0_items = [item for item in sched if item.bin_index == 0]
    steady_items = [item for item in sched if item.bin_index >= 1]
    outcomes: list[RequestOutcome] = []
    t_steady_start_epoch = time.time()
    try:
        # Serial Bin 0 pre-soak warmup with 6s NVMe flush pauses + drain before steady t0
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as warm_pool:
            for idx, item in enumerate(bin0_items):
                fut = warm_pool.submit(
                    _send_live_sse_request,
                    clean_url,
                    model,
                    api_key,
                    item,
                    session_store=session_store,
                    stall_timeout_s=90.0,
                    total_timeout_s=240.0,
                    ca_cert_path=ca_cert_path,
                    insecure_tls=insecure_tls,
                )
                outcomes.append(fut.result(timeout=300.0))
                if ((idx + 1) % 8 == 0) or (idx + 1 == len(bin0_items)):
                    time.sleep(6.0)
        wait_for_9407_drain(timeout_s=120.0, settle_s=2.0)

        t_steady_start_epoch = time.time()
        t0_steady = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs: list[tuple[int, concurrent.futures.Future[RequestOutcome]]] = []
            for idx, item in enumerate(steady_items):
                rel_offset = max(0.0, item.arrival_offset_s - bin_seconds)
                while True:
                    rem_s = rel_offset - (time.monotonic() - t0_steady)
                    if rem_s <= 0.0:
                        break
                    time.sleep(min(rem_s, 1.0))
                futs.append((
                    idx,
                    pool.submit(
                        _send_live_sse_request,
                        clean_url,
                        model,
                        api_key,
                        item,
                        session_store=session_store,
                        stall_timeout_s=90.0,
                        total_timeout_s=240.0,
                        ca_cert_path=ca_cert_path,
                        insecure_tls=insecure_tls,
                    ),
                ))
            for _idx, fut in futs:
                outcomes.append(fut.result(timeout=300.0))

        soak_end_dt = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0)
        soak_end_utc = soak_end_dt.isoformat().replace("+00:00", "Z")
        time.sleep(1.5)

        smokes: list[dict[str, Any]] = []
        for s_idx in range(3):
            smoke_item = ScheduledRequest(
                req_id=f"post-soak-smoke-{s_idx}",
                arrival_offset_s=0.0,
                session_id=f"smoke-sess-{s_idx}",
                neutral_tag=f"SMOKE_{s_idx}",
                context_tokens=256,
                delta_tokens=64,
                is_warm=False,
                max_tokens=32,
                ignore_eos=False,
                bin_index=n_bins - 1,
            )
            sm_out = _send_live_sse_request(
                clean_url,
                model,
                api_key,
                smoke_item,
                session_store=session_store,
                ca_cert_path=ca_cert_path,
                insecure_tls=insecure_tls,
            )
            sm_ok = (sm_out.status_code == 200 and sm_out.error is None)
            smokes.append({
                "passed": sm_ok,
                "verdict": "PASS" if sm_ok else "FAIL",
                "timestamp_utc": _utc_iso_now(),
            })
        hw_safety = collector.stop()
    except Exception:
        collector.stop()
        raise

    try:
        ev_end = int(query_exporter_9407(timeout=2.0).get("strata_conv_cache_evictions_total", 0.0))
    except Exception:
        ev_end = ev_start
    evictions_total = max(0, ev_end - ev_start)

    telem_samples: list[dict[str, Any]] = []
    t0_virtual_epoch = float(t_steady_start_epoch) - float(bin_seconds)
    steady_samples = [
        s for s in collector.samples if float(s.get("timestamp_epoch", 0.0)) >= float(t_steady_start_epoch)
    ] or list(collector.samples)
    for s in steady_samples:
        c_max = max((s.get("core_temps") or {}).values(), default=0.0)
        v_max = max((s.get("vram_temps") or {}).values(), default=0.0)
        fb_min = min((s.get("fb_free") or {}).values(), default=0.0)
        telem_samples.append({
            "elapsed_s": max(0.0, float(s["timestamp_epoch"]) - t0_virtual_epoch),
            "vm_rss_mib": float(s.get("vm_rss_kb", 0)) / 1024.0,
            "vm_swap_kb": int(s.get("vm_swap_kb", 0)),
            "min_vram_free_mib": float(fb_min),
            "max_temp_c": max(float(c_max), float(v_max)),
            "new_xids": int(hw_safety.get("new_xids", 0)),
        })

    eval_res = evaluate_endurance_soak(
        outcomes,
        hours=hours,
        soak_end_utc=soak_end_utc,
        telemetry_samples=telem_samples,
        evictions_total=evictions_total,
        post_soak_smokes=smokes,
        bin_seconds=bin_seconds,
    )
    eval_res["hardware_safety"] = hw_safety
    if not (hw_safety.get("collector_ok") is True and hw_safety.get("pass") is True and float(hw_safety.get("max_temp_c", 0.0)) > 0.0):
        eval_res["verdict"] = "FAIL"
    return eval_res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata-AGX Multi-Hour Stationary W4 Endurance Soak")
    ap.add_argument("--mode", choices=("dry-plan", "dry-validate", "live"), default="dry-plan")
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--qps", type=float, default=0.35)
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="default")
    ap.add_argument("--api-key-file", type=Path, default=None)
    ap.add_argument("--ca-cert", type=Path, default=None)
    ap.add_argument("--insecure-tls", action="store_true")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--git-sha", default="0000000")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)

    clean_url = validate_gateway_base_url(args.base_url)
    n_bins, sched = generate_endurance_schedule(args.qps, hours=args.hours, seed=args.seed)

    if args.mode == "dry-validate":
        res = run_endurance_dry_validate(hours=args.hours, qps=args.qps, seed=args.seed)
        metrics_payload = res
        hw_safety = res["hardware_safety"]
        verdict = res["verdict"]
    elif args.mode == "live":
        api_key = ""
        if args.api_key_file and args.api_key_file.is_file():
            api_key = args.api_key_file.read_text(encoding="utf-8").strip()
        elif os.environ.get("AGX_GATEWAY_API_KEY"):
            api_key = os.environ["AGX_GATEWAY_API_KEY"].strip()
        elif os.environ.get("OPENAI_API_KEY"):
            api_key = os.environ["OPENAI_API_KEY"].strip()
        res = run_endurance_live(
            clean_url,
            args.model,
            api_key=api_key,
            hours=args.hours,
            qps=args.qps,
            seed=args.seed,
            ca_cert_path=args.ca_cert,
            insecure_tls=args.insecure_tls,
        )
        metrics_payload = res
        hw_safety = res["hardware_safety"]
        verdict = res["verdict"]
    else:
        metrics_payload = {
            "gateway_base_url": clean_url,
            "hours": args.hours,
            "n_bins": n_bins,
            "scheduled_requests": len(sched),
            "session_pool_size": WORKLOAD_PROFILES["W4"].session_pool_size,
        }
        hw_safety = {"new_xids": 0, "min_vram_free_mib": 1024, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0}
        verdict = "CALIBRATION"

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
            "flags_active": [f"tier=4_soak", f"mode={args.mode}", f"hours={args.hours}", f"bins={n_bins}"],
        },
        metrics=metrics_payload,
        statistical_tests={},
        hardware_safety=hw_safety,
        verdict=verdict,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if verdict in ("PASS", "CALIBRATION") else 1


if __name__ == "__main__":
    raise SystemExit(main())
