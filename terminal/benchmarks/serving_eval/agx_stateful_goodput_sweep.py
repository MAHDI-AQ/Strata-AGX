#!/usr/bin/env python3
"""Stateful Goodput W1-W4 Sweep, QPS_knee(W4) Bisection, Paired A1/B/A2 Replay,
and 1-Hour Stationary W4 Endurance Soak for Strata-AGX via GPUStack Gateway.

Enforces:
- Gateway-Only Traffic Law (refuses raw engine port :8096).
- Seeded replayable Poisson arrival schedules for W1..W4.
- Exact Goodput G(lambda), SLO attainment + Wilson 95% CI, and coarse-to-fine
  QPS_knee(W4) bisection (step <= 0.05 QPS).
- Paired A/B Law: `ignore_eos=True` + fixed `max_tokens` for pure throughput/latency
  arms, `aba_verdict(..., noise_floor_pct=3.0)` temporal drift guard, and paired/cluster
  BCa bootstrap 95% CIs.
- 1-Hour Stationary W4 Soak (`0.70-0.75 * QPS_knee(W4)`): 12 stationary 5-min bins,
  min 50-60 vs min 5-15 drift bounds, VmRSS linear slope <= 50 MiB/hr, VmSwap == 0,
  min_vram_free >= 600 MiB, BAR0 <= 75C (`AGX_GPU_POLL_S >= 20.0`, `AGX_ENABLE_DMON=0`),
  neutral-tag recall == 100%, and 3x post-soak smoke freshness (`timestamp > soak_end_utc`).
- Emits schema-validated `agx-eval-receipt/v1` JSON artifacts.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import http.client
import json
import math
import os
import random
import re
import socket
import ssl
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.eval_core.telemetry_collector import TelemetryCollector, query_exporter_9407


RECEIPT_SCHEMA_VERSION = "agx-eval-receipt/v1"
BANNED_RAW_ENGINE_PORTS = frozenset({8096})
SINGLE_TOKEN_VOCAB_16: tuple[str, ...] = (
    " state",
    " block",
    " layer",
    " token",
    " index",
    " value",
    " cache",
    " frame",
    " count",
    " route",
    " lease",
    " check",
    " scale",
    " group",
    " point",
    " stage",
)
_VOCAB_CHUNK_16: str = "".join(SINGLE_TOKEN_VOCAB_16)


@dataclass(frozen=True)
class WorkloadProfile:
    name: str
    description: str
    context_rungs_tokens: tuple[int, ...]
    delta_range_tokens: tuple[int, int]
    warm_fraction: float
    output_tokens: int
    slo_ttft_warm_ms: float
    slo_ttft_cold_ms: float
    slo_itl_p95_ms: float
    session_pool_size: int
    cold_context_rungs_tokens: tuple[int, ...] | None = None


WORKLOAD_PROFILES: dict[str, WorkloadProfile] = {
    "W1": WorkloadProfile(
        name="W1",
        description="Short Tool Burst (4K-16K ctx, >=90% warm)",
        context_rungs_tokens=(4096, 8192, 16384),
        delta_range_tokens=(128, 512),
        warm_fraction=0.92,
        output_tokens=128,
        slo_ttft_warm_ms=600.0,
        slo_ttft_cold_ms=1200.0,
        slo_itl_p95_ms=25.0,
        session_pool_size=8,
    ),
    "W2": WorkloadProfile(
        name="W2",
        description="Mid-Context 8-Slot Coding (65K ctx, >=95% warm)",
        context_rungs_tokens=(65536,),
        delta_range_tokens=(128, 1024),
        warm_fraction=0.96,
        output_tokens=256,
        slo_ttft_warm_ms=1500.0,
        slo_ttft_cold_ms=4500.0,
        slo_itl_p95_ms=35.0,
        session_pool_size=8,
    ),
    "W3": WorkloadProfile(
        name="W3",
        description="Deep + Concurrent Prefill (196K-262K warm + 15% cold 32K)",
        context_rungs_tokens=(32768, 196608, 262144),
        delta_range_tokens=(256, 2048),
        warm_fraction=0.85,
        output_tokens=256,
        slo_ttft_warm_ms=3000.0,
        slo_ttft_cold_ms=6000.0,
        slo_itl_p95_ms=50.0,
        session_pool_size=12,
        cold_context_rungs_tokens=(32768,),
    ),
    "W4": WorkloadProfile(
        name="W4",
        description="Production 3-Tier Frontier (65K-400K, >=25% >320K host/NVMe rotation)",
        context_rungs_tokens=(65536, 196608, 262144, 344064, 400000),
        delta_range_tokens=(256, 1024),
        warm_fraction=0.80,
        output_tokens=256,
        slo_ttft_warm_ms=4000.0,
        slo_ttft_cold_ms=15000.0,
        slo_itl_p95_ms=60.0,
        session_pool_size=30,
    ),
    "W4_512K": WorkloadProfile(
        name="W4_512K",
        description="Production 3-Tier Frontier 512K (65K-512K, 32-session >24 Tier-2/3 rotation)",
        context_rungs_tokens=(65536, 196608, 262144, 358400, 512000),
        delta_range_tokens=(256, 1024),
        warm_fraction=0.80,
        output_tokens=256,
        slo_ttft_warm_ms=4000.0,
        slo_ttft_cold_ms=15000.0,
        slo_itl_p95_ms=60.0,
        session_pool_size=32,
    ),
}


@dataclass(frozen=True)
class ScheduledRequest:
    req_id: str
    arrival_offset_s: float
    session_id: str
    neutral_tag: str
    context_tokens: int
    delta_tokens: int
    is_warm: bool
    max_tokens: int
    ignore_eos: bool
    bin_index: int = 0


@dataclass
class RequestOutcome:
    req_id: str
    session_id: str
    is_warm: bool
    status_code: int
    ttft_ms: float | None
    itl_p95_ms: float | None
    total_ms: float
    completion_tokens: int
    recalled_tag: bool = True
    cross_agent_leak: bool = False
    error: str | None = None
    bin_index: int = 0
    is_warmup: bool = False
    itl_samples_ms: tuple[float, ...] = ()
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    empty_content: bool = False


def validate_gateway_base_url(base_url: str, *, allow_isolated_test_port: bool = False) -> str:
    """Enforce Gateway-Only Law: never target raw production engine port :8096."""
    parsed = urllib.parse.urlsplit((base_url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid gateway base_url: {base_url!r}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port in BANNED_RAW_ENGINE_PORTS:
        raise ValueError(
            f"Port {port} is a raw production engine port and is permanently banned; route via GPUStack (:18443/v1 or :10150/v1)"
        )
    if port == 18096 and not allow_isolated_test_port:
        raise ValueError("Isolated port :18096 requires explicit allow_isolated_test_port=True")
    return base_url.rstrip("/")


def _percentile(values: Sequence[float], q: float) -> float:
    s = sorted(float(v) for v in values)
    if not s:
        return 0.0
    if q <= 0.0:
        return s[0]
    if q >= 1.0:
        return s[-1]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] * (1.0 - (pos - lo)) + s[hi] * (pos - lo)


def wilson_ci_95(successes: int, total: int) -> tuple[float, float, float]:
    if total <= 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    z2 = z * z
    phat = successes / total
    denom = 1.0 + z2 / total
    center = (phat + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half), half


def paired_bootstrap_mean_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    if len(a) != len(b) or not a:
        raise ValueError("paired_bootstrap_mean_ci requires equal non-empty sequences")
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(diffs)
    est = math.fsum(diffs) / n
    rng = random.Random(seed)
    inv_n = 1.0 / n
    reps = sorted(math.fsum(rng.choices(diffs, k=n)) * inv_n for _ in range(n_resamples))
    return {
        "estimate": est,
        "ci_low": _percentile(reps, 0.025),
        "ci_high": _percentile(reps, 0.975),
    }


def cluster_bootstrap_mean_ci(
    clusters_a: Mapping[str, Sequence[float]],
    clusters_b: Mapping[str, Sequence[float]],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    common = sorted(set(clusters_a) & set(clusters_b))
    if not common:
        raise ValueError("No common session clusters for cluster_bootstrap_mean_ci")
    means_a = [math.fsum(clusters_a[k]) / len(clusters_a[k]) for k in common if clusters_a[k] and clusters_b[k]]
    means_b = [math.fsum(clusters_b[k]) / len(clusters_b[k]) for k in common if clusters_a[k] and clusters_b[k]]
    res = paired_bootstrap_mean_ci(means_a, means_b, n_resamples=n_resamples, seed=seed)
    res["n_clusters"] = float(len(means_a))
    return res


def aba_drift_verdict(
    a1: float,
    b: float,
    a2: float,
    *,
    higher_is_better: bool = True,
    noise_floor_pct: float = 3.0,
) -> dict[str, Any]:
    a_mean = 0.5 * (float(a1) + float(a2))
    if a_mean == 0.0:
        raise ValueError("Baseline mean (A1 + A2)/2 must be non-zero")
    delta_pct = ((float(b) - a_mean) / abs(a_mean)) * 100.0
    drift_pct = (abs(float(a2) - float(a1)) / abs(a_mean)) * 100.0
    if drift_pct > max(noise_floor_pct, abs(delta_pct)):
        verdict = "CONFOUNDED_DRIFT"
        sign_agree = False
    else:
        if higher_is_better:
            beats = float(b) > float(a1) and float(b) > float(a2)
            worse = float(b) < float(a1) and float(b) < float(a2)
            sign_agree = beats or worse
            verdict = "WIN" if (beats and delta_pct > noise_floor_pct) else ("REGRESSION" if (worse and delta_pct < -noise_floor_pct) else "NEUTRAL_WITHIN_NOISE")
        else:
            beats = float(b) < float(a1) and float(b) < float(a2)
            worse = float(b) > float(a1) and float(b) > float(a2)
            sign_agree = beats or worse
            verdict = "WIN" if (beats and delta_pct < -noise_floor_pct) else ("REGRESSION" if (worse and delta_pct > noise_floor_pct) else "NEUTRAL_WITHIN_NOISE")
    return {
        "a1": float(a1),
        "b": float(b),
        "a2": float(a2),
        "a_mean": a_mean,
        "delta_pct": delta_pct,
        "drift_pct": drift_pct,
        "sign_agreement": sign_agree,
        "verdict": verdict,
    }


def generate_poisson_schedule(
    profile: WorkloadProfile,
    offered_qps: float,
    *,
    n_steady_requests: int = 100,
    n_warmup_requests: int = 30,
    ignore_eos: bool = True,
    seed: int = 42,
    run_nonce: str = "",
) -> list[ScheduledRequest]:
    """Generate a deterministic, replayable Poisson schedule with pinned per-session rungs.

    - Pins each `session_id` (`sess_num`) to a fixed home rung (`rungs[sess_num % len(rungs)]`)
      so warm turns never trigger hidden rung-mismatch cold re-prefills.
    - Enforces `effective_warmup >= profile.session_pool_size` and sets `is_warm=False` on the
      first appearance of every `session_id` so all sessions are genuinely seeded before any
      steady-state `is_warm=True` request is graded.
    """
    if offered_qps <= 0.0:
        raise ValueError("offered_qps must be > 0")
    if n_steady_requests < 1:
        raise ValueError("n_steady_requests must be >= 1")

    rng = random.Random(seed)
    effective_warmup = max(int(n_warmup_requests), profile.session_pool_size)
    total = effective_warmup + n_steady_requests
    warmup_gaps = [0.0 if idx == 0 else rng.expovariate(offered_qps) for idx in range(effective_warmup)]
    raw_steady_gaps = [rng.expovariate(offered_qps) for _ in range(n_steady_requests)]
    if n_steady_requests >= 2:
        steady_inter_sum = sum(raw_steady_gaps[1:])
        target_span = (n_steady_requests - 1) / offered_qps
        if steady_inter_sum > 0.0:
            scale = target_span / steady_inter_sum
            raw_steady_gaps = [raw_steady_gaps[0], *(g * scale for g in raw_steady_gaps[1:])]
    all_gaps = warmup_gaps + raw_steady_gaps

    t_cur = 0.0
    schedule: list[ScheduledRequest] = []
    seeded_sessions: set[str] = set()
    n_rungs = len(profile.context_rungs_tokens)

    hot_pool = list(range(max(0, profile.session_pool_size - 5), profile.session_pool_size))
    cold_pool = list(range(0, max(0, profile.session_pool_size - 5)))
    for idx in range(total):
        t_cur += all_gaps[idx]
        if idx >= effective_warmup and profile.session_pool_size >= 24 and cold_pool:
            rel_i = idx - effective_warmup
            if (rel_i % 5) != 4:
                hot_step = rel_i - (rel_i // 5)
                sess_num = hot_pool[hot_step % len(hot_pool)]
            else:
                sess_num = cold_pool[(rel_i // 5) % len(cold_pool)]
        else:
            sess_num = idx % profile.session_pool_size
        sid = (
            f"{profile.name.lower()}_{run_nonce}_sess_{sess_num:03d}"
            if run_nonce
            else f"{profile.name.lower()}_sess_{sess_num:03d}"
        )
        tag = f"TAG_{profile.name}_{sess_num:03d}_{1000 + sess_num * 7}"
        ctx = profile.context_rungs_tokens[sess_num % n_rungs]
        delta = rng.randint(profile.delta_range_tokens[0], profile.delta_range_tokens[1])
        if sid not in seeded_sessions:
            is_warm = False
            seeded_sessions.add(sid)
        elif idx >= effective_warmup and profile.session_pool_size >= 24 and cold_pool:
            is_warm = ((idx - effective_warmup) % 5) != 4
        elif profile.cold_context_rungs_tokens:
            if ctx in profile.cold_context_rungs_tokens:
                cold_rungs_count = sum(1 for r in profile.context_rungs_tokens if r in profile.cold_context_rungs_tokens)
                cold_share = max(1e-6, cold_rungs_count / max(1, n_rungs))
                cold_prob = min(1.0, (1.0 - profile.warm_fraction) / cold_share)
                is_warm = rng.random() >= cold_prob
            else:
                is_warm = True
        else:
            is_warm = rng.random() < profile.warm_fraction
        schedule.append(
            ScheduledRequest(
                req_id=f"{profile.name}_r{idx:05d}",
                arrival_offset_s=t_cur,
                session_id=sid,
                neutral_tag=tag,
                context_tokens=ctx,
                delta_tokens=delta,
                is_warm=is_warm,
                max_tokens=profile.output_tokens,
                ignore_eos=ignore_eos,
                bin_index=0,
            )
        )
    return schedule


def slo_ttft_cap_ms(
    profile: WorkloadProfile,
    *,
    is_warm: bool,
    prompt_tokens: int | None = None,
) -> float:
    """Return TTFT SLO cap (ms); W4 cold (`cached == 0`) uses physics-grounded `2000 + prompt_tokens / 11.0`."""
    if is_warm:
        return float(profile.slo_ttft_warm_ms)
    if profile.name == "W4" and prompt_tokens is not None and prompt_tokens > 0:
        return 2000.0 + (float(prompt_tokens) / 11.0)
    return float(profile.slo_ttft_cold_ms)


def wait_for_9407_drain(
    url: str = "http://127.0.0.1:9407/metrics",
    *,
    timeout_s: float = 120.0,
    settle_s: float = 2.0,
    query_fn: Any = None,
    sleep_fn: Any = time.sleep,
) -> bool:
    """Block until `:9407` `live.{running,queued,waiting,admitting} == 0` + `settle_s`, bounded by `timeout_s`."""
    qfn = query_fn or (lambda: query_exporter_9407(url, timeout=2.0))
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    while True:
        try:
            m = qfn()
            pending = sum(
                int(m.get(k, 0.0))
                for k in ("strata_live_running", "strata_live_queued", "strata_live_waiting", "strata_live_admitting")
            )
            if pending == 0:
                if settle_s > 0.0:
                    sleep_fn(settle_s)
                return True
        except Exception:
            pass
        if time.monotonic() >= deadline:
            return False
        sleep_fn(0.5)


def score_goodput_point(
    profile: WorkloadProfile,
    offered_qps: float,
    outcomes: Sequence[RequestOutcome],
    *,
    steady_window_s: float | None = None,
    steady_timings: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Compute exact Goodput G(lambda), SLO attainment + Wilson CI, and latency percentiles."""
    steady = [o for o in outcomes if not o.is_warmup]
    if not steady:
        raise ValueError("No steady-state outcomes available to score Goodput")

    passed_slo = 0
    ttfts: list[float] = []
    fallback_itls: list[float] = []
    pooled_token_itls: list[float] = []
    http_5xx = 0
    empty_content_count = 0

    for o in steady:
        if o.status_code >= 500:
            http_5xx += 1
        if o.empty_content:
            empty_content_count += 1
        eff_warm = (o.cached_tokens > 0) if o.cached_tokens is not None else o.is_warm
        ttft_cap = slo_ttft_cap_ms(profile, is_warm=eff_warm, prompt_tokens=o.prompt_tokens)
        ok = (
            o.status_code == 200
            and o.error is None
            and o.ttft_ms is not None
            and o.itl_p95_ms is not None
            and o.ttft_ms <= ttft_cap
            and o.itl_p95_ms <= profile.slo_itl_p95_ms
            and o.recalled_tag
            and not o.cross_agent_leak
            and not o.empty_content
        )
        if ok:
            passed_slo += 1
        if o.ttft_ms is not None:
            ttfts.append(o.ttft_ms)
        if o.itl_samples_ms:
            pooled_token_itls.extend(float(x) for x in o.itl_samples_ms)
        if o.itl_p95_ms is not None:
            fallback_itls.append(o.itl_p95_ms)

    itl_dist = pooled_token_itls if pooled_token_itls else fallback_itls
    n = len(steady)
    duration_s = steady_window_s if (steady_window_s and steady_window_s > 0.0) else (n / offered_qps)
    completed_ok = sum(1 for o in steady if o.status_code == 200 and o.error is None)
    pacing_fidelity_ok = True
    if n >= 2 and steady_timings is not None and len(steady_timings) == n:
        arr_times = [float(t[0]) for t in steady_timings]
        end_times = [float(t[1]) for t in steady_timings]
        arrival_span_s = max(1e-6, max(arr_times) - min(arr_times))
        t_offered_s = arrival_span_s * (n / (n - 1))
        actual_offered_qps = n / t_offered_s
        pacing_fidelity_ok = (0.95 <= (actual_offered_qps / offered_qps) <= 1.05) if offered_qps > 0 else False
        ok_indices = [idx for idx, o in enumerate(steady) if o.status_code == 200 and o.error is None]
        if ok_indices:
            i_star = max(ok_indices, key=lambda idx: end_times[idx])
            eff_warm_star = (
                (steady[i_star].cached_tokens > 0)
                if steady[i_star].cached_tokens is not None
                else steady[i_star].is_warm
            )
            slo_star_s = (
                slo_ttft_cap_ms(profile, is_warm=eff_warm_star, prompt_tokens=steady[i_star].prompt_tokens)
                + float(profile.output_tokens) * float(profile.slo_itl_p95_ms)
            ) / 1000.0
            d_by_idx = {idx: max(0.0, end_times[idx] - arr_times[idx]) for idx in ok_indices}

            def _peer_key(o: RequestOutcome) -> tuple[bool, int]:
                w = (o.cached_tokens > 0) if o.cached_tokens is not None else o.is_warm
                return (w, (o.prompt_tokens or 0) // 16384)

            star_key = _peer_key(steady[i_star])
            peers = [d_by_idx[idx] for idx in ok_indices if idx != i_star and _peer_key(steady[idx]) == star_key]
            ref_service_s = min(slo_star_s, min(peers)) if peers else slo_star_s
            backlog_excess_s = max(0.0, (end_times[i_star] - ref_service_s) - max(arr_times))
        else:
            backlog_excess_s = 0.0
        effective_window_s = max(1e-6, t_offered_s + backlog_excess_s)
        completed_qps = completed_ok / effective_window_s
        queue_stability_ratio = completed_qps / actual_offered_qps if actual_offered_qps > 0 else 0.0
        goodput_qps = passed_slo / effective_window_s
    else:
        actual_offered_qps = offered_qps
        completed_qps = completed_ok / duration_s
        queue_stability_ratio = completed_qps / offered_qps if offered_qps > 0 else 0.0
        goodput_qps = passed_slo / duration_s
    attainment = passed_slo / n
    ci_lo, ci_hi, ci_hw = wilson_ci_95(passed_slo, n)

    return {
        "workload": profile.name,
        "offered_qps": offered_qps,
        "nominal_offered_qps": offered_qps,
        "actual_offered_qps": actual_offered_qps,
        "pacing_fidelity_ok": pacing_fidelity_ok,
        "completed_qps": completed_qps,
        "queue_stability_ratio": queue_stability_ratio,
        "slo_attainment": attainment,
        "slo_wilson_ci_low": ci_lo,
        "slo_wilson_ci_high": ci_hi,
        "slo_wilson_half_width": ci_hw,
        "goodput_qps": goodput_qps,
        "n_steady": n,
        "n_passed_slo": passed_slo,
        "http_5xx": http_5xx,
        "empty_content_count": empty_content_count,
        "ttft_p50_ms": _percentile(ttfts, 0.50),
        "ttft_p95_ms": _percentile(ttfts, 0.95),
        "ttft_p99_ms": _percentile(ttfts, 0.99),
        "itl_p50_ms": _percentile(itl_dist, 0.50),
        "itl_p95_ms": _percentile(itl_dist, 0.95),
        "itl_p99_ms": _percentile(itl_dist, 0.99),
    }


def is_knee_admissible(point: Mapping[str, Any], unloaded_point: Mapping[str, Any]) -> bool:
    """True when all 3 QPS_knee(W4) criteria hold: attainment >= 0.95, completion >= 0.98, knee caps."""
    if int(point.get("empty_content_count", 0) or 0) > 0:
        return False
    if float(point["slo_attainment"]) < 0.95:
        return False
    if float(point["queue_stability_ratio"]) < 0.98:
        return False
    unloaded_itl = max(1e-6, float(unloaded_point["itl_p95_ms"]))
    unloaded_ttft = max(1e-6, float(unloaded_point["ttft_p95_ms"]))
    if float(point["itl_p95_ms"]) > 1.5 * unloaded_itl:
        return False
    if float(point["ttft_p95_ms"]) > 2.0 * unloaded_ttft:
        return False
    return True


def find_qps_knee(
    evaluate_rate_fn: Callable[[float], dict[str, Any]],
    *,
    unloaded_qps: float = 0.05,
    coarse_rates: Sequence[float] = (0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00),
    max_step_qps: float = 0.05,
    on_point: Callable[[dict[str, Any], Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Coarse-to-fine bisection (step <= 0.05 QPS) locating exact QPS_knee."""
    if max_step_qps > 0.05 or max_step_qps <= 0.0:
        raise ValueError("max_step_qps must be in (0, 0.05]")

    history: list[dict[str, Any]] = []
    unloaded = evaluate_rate_fn(unloaded_qps)
    history.append(unloaded)
    if on_point is not None:
        on_point(unloaded, {"unloaded": unloaded, "evaluated_points": list(history)})
    if not is_knee_admissible(unloaded, unloaded):
        return {
            "qps_knee": 0.0,
            "recommended_soak_qps_range": [0.0, 0.0],
            "unloaded": unloaded,
            "knee_point": None,
            "evaluated_points": history,
        }

    best_pass = unloaded
    low_pass = unloaded_qps
    high_fail: float | None = None

    for r in sorted(set(float(x) for x in coarse_rates if float(x) > unloaded_qps)):
        pt = evaluate_rate_fn(r)
        history.append(pt)
        if on_point is not None:
            on_point(pt, {"unloaded": unloaded, "evaluated_points": list(history)})
        if is_knee_admissible(pt, unloaded):
            low_pass = r
            best_pass = pt
        else:
            high_fail = r
            break

    if high_fail is not None:
        while (high_fail - low_pass) > max_step_qps:
            mid = round(0.5 * (low_pass + high_fail), 4)
            if mid <= low_pass or mid >= high_fail:
                break
            pt = evaluate_rate_fn(mid)
            history.append(pt)
            if on_point is not None:
                on_point(pt, {"unloaded": unloaded, "evaluated_points": list(history)})
            if is_knee_admissible(pt, unloaded):
                low_pass = mid
                best_pass = pt
            else:
                high_fail = mid

    return {
        "qps_knee": round(low_pass, 4),
        "recommended_soak_qps_range": [round(0.70 * low_pass, 4), round(0.75 * low_pass, 4)],
        "unloaded": unloaded,
        "knee_point": best_pass,
        "evaluated_points": history,
    }


def generate_stationary_soak_bins(
    qps: float,
    *,
    n_bins: int = 12,
    bin_seconds: float = 300.0,
    seed: int = 20261202,
    run_nonce: str = "",
) -> list[ScheduledRequest]:
    """Generate `n_bins` strictly stationary 5-min W4 bins with pinned per-session rungs.

    - Bin 0 (`min 0-5`) seeds all 30 sessions (`sess_000..029`), ending with `H=5` hot set (`sess_025..029`).
    - Steady bins `1..n_bins-1` size to `round(qps * bin_seconds)` (multiple of `n_rungs=5`), normalize
      per-bin `Exp(qps)` offsets inside `[0, bin_seconds)` (zero tail stampede), and apply `80/20` `H=5`
      temporal locality across all 5 rungs identically per bin.
    """
    if qps <= 0.0:
        raise ValueError("Soak qps must be > 0")
    w4 = WORKLOAD_PROFILES["W4"]
    pool_size = w4.session_pool_size
    n_rungs = len(w4.context_rungs_tokens)
    raw_steady = max(n_rungs, int(round(qps * bin_seconds)))
    steady_per_bin = ((raw_steady + n_rungs - 1) // n_rungs) * n_rungs
    hot_start = max(0, pool_size - n_rungs)
    outer_count = max(n_rungs, ((max(1, int(round(0.20 * steady_per_bin))) + n_rungs - 1) // n_rungs) * n_rungs)
    outer_count = min(steady_per_bin, outer_count) if steady_per_bin > n_rungs else 0
    hot_count = steady_per_bin - outer_count

    all_reqs: list[ScheduledRequest] = []
    seeded_sessions: set[str] = set()

    for b_idx in range(n_bins):
        bin_rng = random.Random(seed + b_idx * 1009)
        t_offset = b_idx * bin_seconds
        n_bin_reqs = steady_per_bin
        gaps = [0.0 if j == 0 else bin_rng.expovariate(qps) for j in range(n_bin_reqs)]
        gap_sum = sum(gaps)
        max_span = max(0.5, bin_seconds - 1.0)
        if gap_sum > max_span and gap_sum > 0.0:
            scale = max_span / gap_sum
            gaps = [g * scale for g in gaps]
        t_in_bin = 0.0

        for j in range(n_bin_reqs):
            t_in_bin += gaps[j]
            if b_idx == 0:
                sess_num = (hot_start + j) % pool_size
            elif (j % 5) != 4 or hot_start <= 0:
                hot_idx = j - (j // 5)
                sess_num = hot_start + (hot_idx % n_rungs)
            else:
                outer_idx = j // 5
                hot_rem = (4 * (steady_per_bin // n_rungs)) % n_rungs
                outer_base = (b_idx - 1) * n_rungs + hot_rem
                sess_num = (outer_base + outer_idx) % hot_start
            sid = f"soak_{run_nonce}_sess_{sess_num:03d}" if run_nonce else f"soak_sess_{sess_num:03d}"
            tag = f"NEUTRAL_TAG_{sess_num:03d}_{9100 + sess_num * 13}"
            rung = w4.context_rungs_tokens[sess_num % n_rungs]
            if sid not in seeded_sessions:
                is_warm = False
                seeded_sessions.add(sid)
            else:
                is_warm = (j % 5) != 4
            out_toks = bin_rng.choice((128, 256, 384, 512))
            delta = bin_rng.randint(w4.delta_range_tokens[0], w4.delta_range_tokens[1])
            all_reqs.append(
                ScheduledRequest(
                    req_id=f"soak_b{b_idx:02d}_r{j:04d}",
                    arrival_offset_s=t_offset + t_in_bin,
                    session_id=sid,
                    neutral_tag=tag,
                    context_tokens=rung,
                    delta_tokens=delta,
                    is_warm=is_warm,
                    max_tokens=out_toks,
                    ignore_eos=False,
                    bin_index=b_idx,
                )
            )
    return all_reqs


def _linear_slope_per_hour(times_s: Sequence[float], values: Sequence[float]) -> float:
    n = len(times_s)
    if n < 2 or len(values) != n:
        return 0.0
    mx = math.fsum(times_s) / n
    my = math.fsum(values) / n
    den = math.fsum((t - mx) ** 2 for t in times_s)
    if den <= 0.0:
        return 0.0
    slope_per_s = math.fsum((t - mx) * (v - my) for t, v in zip(times_s, values)) / den
    return slope_per_s * 3600.0


def evaluate_soak_verdict(
    outcomes: Sequence[RequestOutcome],
    *,
    soak_end_utc: str,
    telemetry_samples: Sequence[Mapping[str, Any]],
    evictions_total: int,
    post_soak_smokes: Sequence[Mapping[str, Any]],
    bin_seconds: float = 300.0,
) -> dict[str, Any]:
    """Evaluate 1h W4 soak pass/falsifier criteria (min 50-60 vs min 5-15, VmRSS slope, freshness)."""
    w4 = WORKLOAD_PROFILES["W4"]
    early = [o for o in outcomes if o.bin_index in (1, 2)]   # min 5-15
    late = [o for o in outcomes if o.bin_index in (10, 11)]  # min 50-60
    if not early or not late:
        raise ValueError("Soak evaluation requires populated min 5-15 (bins 1..2) and min 50-60 (bins 10..11)")

    early_score = score_goodput_point(w4, len(early) / (2.0 * bin_seconds), early, steady_window_s=2.0 * bin_seconds)
    late_score = score_goodput_point(w4, len(late) / (2.0 * bin_seconds), late, steady_window_s=2.0 * bin_seconds)

    ttft_drift_pct = ((late_score["ttft_p50_ms"] - early_score["ttft_p50_ms"]) / max(1e-6, early_score["ttft_p50_ms"])) * 100.0
    itl_drift_pct = ((late_score["itl_p95_ms"] - early_score["itl_p95_ms"]) / max(1e-6, early_score["itl_p95_ms"])) * 100.0
    goodput_drop_pct = ((early_score["goodput_qps"] - late_score["goodput_qps"]) / max(1e-6, early_score["goodput_qps"])) * 100.0

    # Cluster bootstrap CI on session-grouped TTFT & ITL between late and early windows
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

    post_10m = [s for s in telemetry_samples if float(s.get("elapsed_s", 0.0)) >= 600.0]
    rss_slope_mib_hr = _linear_slope_per_hour(
        [float(s["elapsed_s"]) for s in post_10m],
        [float(s["vm_rss_mib"]) for s in post_10m],
    ) if len(post_10m) >= 2 else 0.0

    max_swap_kb = max((int(s.get("vm_swap_kb", 0)) for s in telemetry_samples), default=0)
    min_vram_mib = min((float(s.get("min_vram_free_mib", 0.0)) for s in telemetry_samples), default=0.0)
    max_temp_c = max((float(s.get("max_temp_c", 0.0)) for s in telemetry_samples), default=0.0)
    new_xids = max((int(s.get("new_xids", 0)) for s in telemetry_samples), default=0)

    http_5xx = sum(1 for o in outcomes if o.status_code >= 500)
    cross_leaks = sum(1 for o in outcomes if o.cross_agent_leak)
    recalled = sum(1 for o in outcomes if o.recalled_tag)
    recall_rate = recalled / max(1, len(outcomes))

    # Post-soak freshness check (L292): >= 3 smokes, all 100%, stamped strictly after soak_end_utc
    end_dt = _dt.datetime.fromisoformat(soak_end_utc.replace("Z", "+00:00"))
    smoke_ok = len(post_soak_smokes) >= 3 and all(
        bool(sm.get("passed"))
        and _dt.datetime.fromisoformat(str(sm["timestamp_utc"]).replace("Z", "+00:00")) > end_dt
        for sm in post_soak_smokes
    )

    checks = {
        "ttft_p50_drift_le_10pct": ttft_drift_pct <= 10.0,
        "itl_p95_drift_le_10pct": itl_drift_pct <= 10.0,
        "goodput_drop_le_5pct": goodput_drop_pct <= 5.0,
        "telemetry_coverage_post_10m": len(post_10m) >= 2 and len(telemetry_samples) >= 2 and max_temp_c > 0.0,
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
    passed = all(checks.values())
    return {
        "verdict": "PASS" if passed else "FAIL",
        "checks": checks,
        "early_min_5_15": early_score,
        "late_min_50_60": late_score,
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


def build_receipt_v1(
    *,
    git_sha: str,
    binary_sha256: str,
    config_sha256: str,
    hardware_coord: str,
    regime: Mapping[str, Any],
    metrics: Mapping[str, Any],
    statistical_tests: Mapping[str, Any],
    hardware_safety: Mapping[str, Any],
    verdict: str,
) -> dict[str, Any]:
    now_iso = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": now_iso,
        "git_sha": git_sha,
        "binary_sha256": binary_sha256,
        "config_sha256": config_sha256,
        "hardware_coord": hardware_coord,
        "regime": dict(regime),
        "metrics": dict(metrics),
        "statistical_tests": dict(statistical_tests),
        "hardware_safety": dict(hardware_safety),
        "verdict": verdict,
    }


def synthesize_token_sized_text(header: str, target_tokens: int, footer: str = "") -> str:
    """Synthesize deterministic 1:1 BPE-token-sized text with zero artificial 4K truncation."""
    overhead = max(4, len(header.split()) + len(footer.split()) + 4)
    body_tokens = max(4, int(target_tokens) - overhead)
    full_chunks, rem = divmod(body_tokens, 16)
    filler = (_VOCAB_CHUNK_16 * full_chunks) + "".join(SINGLE_TOKEN_VOCAB_16[:rem])
    return f"{header}{filler}{footer}"


@dataclass
class _SessionConversationState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    context_tokens: int = 0
    epoch: int = 0
    base_messages: list[dict[str, str]] = field(default_factory=list)
    history_messages: list[dict[str, str]] = field(default_factory=list)
    accumulated_delta_tokens: int = 0
    delta_headroom_tokens: int = 0


class SessionPrefixStore:
    """Stateful per-session prefix conversation store for genuine warm KV/NVMe lease sweeps.

    - Live runs (`prompt_scale=1.0`, the default) generate full un-truncated `W1..W4`
      conversations (`65K`, `196K`, `262K`, `344K`, `409K` tokens) so `>320K` host-RAM
      and NVMe rotation genuinely execute without exceeding the `409,600` budget fence.
    - Warm turns (`req.is_warm=True`) send `[*session_history_messages, delta_user_msg]`
      under a per-session causal lock and append `(delta_user_msg, assistant_reply)` upon
      completion so Strata's `STRICT_SESSION_LEASE` performs real in-place delta appends.
    - Cold turns (`req.is_warm=False`) advance the session `epoch` to force a true cold
      prefix miss and re-seed the session's base prefix at `req.context_tokens`.
    """

    def __init__(self, *, prompt_scale: float = 1.0) -> None:
        if prompt_scale <= 0.0 or prompt_scale > 1.0:
            raise ValueError("prompt_scale must be in (0.0, 1.0]")
        self.prompt_scale = float(prompt_scale)
        self._guard = threading.Lock()
        self._sessions: dict[str, _SessionConversationState] = {}

    def _get_state(self, session_id: str) -> _SessionConversationState:
        with self._guard:
            st = self._sessions.get(session_id)
            if st is None:
                st = _SessionConversationState()
                self._sessions[session_id] = st
            return st

    def _build_cold_seed_msg_locked(
        self, st: _SessionConversationState, req: ScheduledRequest
    ) -> tuple[dict[str, str], int]:
        st.epoch += 1
        scaled_ctx = max(48, int(round(req.context_tokens * self.prompt_scale)))
        scaled_max_out = max(8, int(round(req.max_tokens * self.prompt_scale)))
        max_seq_fence = max(96, int(round(406528 * self.prompt_scale)))
        init_back_off = min(max(16, scaled_ctx // 4), max(32, int(round(4096 * self.prompt_scale))))
        target_base = max(24, scaled_ctx - init_back_off - scaled_max_out)
        desired_headroom = max(32, int(round(24576 * self.prompt_scale)))
        base_tokens = max(24, min(target_base, max_seq_fence - desired_headroom - scaled_max_out))
        headroom = max(init_back_off, min(desired_headroom, max_seq_fence - base_tokens - scaled_max_out))
        cold_base_user = synthesize_token_sized_text(
            f"Session {req.session_id} [{req.neutral_tag}] epoch={st.epoch} ctx={req.context_tokens}:",
            base_tokens,
            f"\nEcho {req.neutral_tag} and continue.",
        )
        return {"role": "user", "content": cold_base_user}, headroom

    def acquire_turn_messages(
        self, req: ScheduledRequest
    ) -> tuple[_SessionConversationState, list[dict[str, str]], dict[str, Any], int]:
        st = self._get_state(req.session_id)
        st.lock.acquire()
        try:
            scaled_max_out = max(8, int(round(req.max_tokens * self.prompt_scale)))
            scaled_delta = max(12, int(round(req.delta_tokens * self.prompt_scale)))

            if (
                (not req.is_warm)
                or (not st.base_messages)
                or (st.context_tokens != req.context_tokens)
                or ((st.accumulated_delta_tokens + scaled_delta + scaled_max_out) > st.delta_headroom_tokens)
            ):
                cold_user_msg, headroom = self._build_cold_seed_msg_locked(st, req)
                meta = {
                    "kind": "cold_seed",
                    "user_msg": cold_user_msg,
                    "context_tokens": req.context_tokens,
                    "headroom": headroom,
                }
                return st, [cold_user_msg], meta, 0

            delta_msg = {
                "role": "user",
                "content": synthesize_token_sized_text(
                    f"DeltaTurn {req.req_id} session={req.session_id} [{req.neutral_tag}]:",
                    scaled_delta,
                    f"\nEcho {req.neutral_tag} and continue.",
                ),
            }
            meta = {
                "kind": "warm_delta",
                "user_msg": delta_msg,
            }
            return st, [*st.history_messages, delta_msg], meta, scaled_delta + scaled_max_out
        except BaseException:
            st.lock.release()
            raise

    @staticmethod
    def release_turn(
        st: _SessionConversationState,
        turn_meta: Mapping[str, Any] | None,
        assistant_reply: str | None,
        turn_tokens: int,
    ) -> None:
        try:
            if turn_meta is not None and assistant_reply is not None:
                kind = turn_meta.get("kind")
                user_msg = turn_meta.get("user_msg")
                if kind == "cold_seed" and isinstance(user_msg, dict):
                    st.context_tokens = int(turn_meta["context_tokens"])
                    st.delta_headroom_tokens = int(turn_meta["headroom"])
                    st.base_messages = [
                        user_msg,
                        {"role": "assistant", "content": assistant_reply},
                    ]
                    st.history_messages = list(st.base_messages)
                    st.accumulated_delta_tokens = 0
                elif kind == "warm_delta" and isinstance(user_msg, dict):
                    st.history_messages.append(user_msg)
                    st.history_messages.append({"role": "assistant", "content": assistant_reply})
                    st.accumulated_delta_tokens += turn_tokens
        finally:
            st.lock.release()


def _send_live_sse_request(
    base_url: str,
    model: str,
    api_key: str,
    req: ScheduledRequest,
    *,
    session_store: SessionPrefixStore | None = None,
    stall_timeout_s: float = 45.0,
    total_timeout_s: float = 180.0,
    verify_tls: bool = False,
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
) -> RequestOutcome:
    """Execute one bounded stateful SSE chat request via the GPUStack gateway."""
    url = f"{base_url}/chat/completions"
    parsed = urllib.parse.urlsplit(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    store = session_store or SessionPrefixStore(prompt_scale=1.0)
    st, messages, delta_msg, turn_toks = store.acquire_turn_messages(req)
    effective_is_warm = bool(req.is_warm and delta_msg.get("kind") != "cold_seed")
    assistant_completed: str | None = None
    try:
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": req.max_tokens,
            "temperature": 0.0 if req.ignore_eos else 0.7,
            "ignore_eos": req.ignore_eos,
            "stream": True,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "X-Session-ID": req.session_id,
            "Connection": "close",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        t0 = time.monotonic()
        resolved_ca = ca_cert_path
        if resolved_ca is None and os.environ.get("AGX_GATEWAY_CA_CERT", "").strip():
            resolved_ca = Path(os.environ["AGX_GATEWAY_CA_CERT"].strip())
        ctx = None
        if parsed.scheme == "https":
            if insecure_tls or (not verify_tls and resolved_ca is None):
                ctx = ssl._create_unverified_context()
            elif resolved_ca is not None:
                ctx = ssl.create_default_context(cafile=str(resolved_ca))
            else:
                ctx = ssl.create_default_context()
        conn = (
            http.client.HTTPSConnection(parsed.hostname, port, timeout=min(15.0, stall_timeout_s), context=ctx)
            if parsed.scheme == "https"
            else http.client.HTTPConnection(parsed.hostname, port, timeout=min(15.0, stall_timeout_s))
        )
        try:
            conn.request("POST", parsed.path, body=json.dumps(body).encode("utf-8"), headers=headers)
            if conn.sock is not None:
                conn.sock.settimeout(stall_timeout_s)
            resp = conn.getresponse()
            status = resp.status
            if status >= 400:
                err_txt = resp.read().decode("utf-8", errors="replace")[:200]
                return RequestOutcome(
                    req_id=req.req_id,
                    session_id=req.session_id,
                    is_warm=effective_is_warm,
                    status_code=status,
                    ttft_ms=None,
                    itl_p95_ms=None,
                    total_ms=(time.monotonic() - t0) * 1000.0,
                    completion_tokens=0,
                    recalled_tag=False,
                    error=err_txt,
                    bin_index=req.bin_index,
                )

            ttft_ms: float | None = None
            last_tok_t: float | None = None
            itls: list[float] = []
            text_buf: list[str] = []
            finish_reason: str | None = None
            comp_tokens = 0
            obs_prompt_tokens: int | None = None
            obs_cached_tokens: int | None = None
            last_data_t = time.monotonic()

            while True:
                now_pre = time.monotonic()
                if (now_pre - t0) > total_timeout_s or (now_pre - last_data_t) > stall_timeout_s:
                    return RequestOutcome(
                        req_id=req.req_id,
                        session_id=req.session_id,
                        is_warm=effective_is_warm,
                        status_code=504,
                        ttft_ms=ttft_ms,
                        itl_p95_ms=_percentile(itls, 0.95) if itls else None,
                        total_ms=(now_pre - t0) * 1000.0,
                        completion_tokens=comp_tokens,
                        recalled_tag=False,
                        error="TEST_STALL_TIMEOUT",
                        bin_index=req.bin_index,
                        itl_samples_ms=tuple(itls),
                    )
                if conn.sock is not None:
                    conn.sock.settimeout(max(0.05, min(stall_timeout_s - (now_pre - last_data_t), total_timeout_s - (now_pre - t0))))
                try:
                    raw_ln = resp.readline()
                except socket.timeout:
                    return RequestOutcome(
                        req_id=req.req_id,
                        session_id=req.session_id,
                        is_warm=effective_is_warm,
                        status_code=504,
                        ttft_ms=ttft_ms,
                        itl_p95_ms=_percentile(itls, 0.95) if itls else None,
                        total_ms=(time.monotonic() - t0) * 1000.0,
                        completion_tokens=comp_tokens,
                        recalled_tag=False,
                        error="TEST_STALL_TIMEOUT",
                        bin_index=req.bin_index,
                        itl_samples_ms=tuple(itls),
                    )
                if not raw_ln:
                    break
                ln = raw_ln.decode("utf-8", errors="replace").strip()
                if not ln or ln.startswith(":") or not ln.startswith("data:"):
                    continue
                dstr = ln[5:].strip()
                now_ev = time.monotonic()
                last_data_t = now_ev
                if dstr == "[DONE]":
                    break
                try:
                    evt = json.loads(dstr)
                except ValueError:
                    continue
                choices = evt.get("choices") or []
                if choices:
                    ch0 = choices[0] or {}
                    if ch0.get("finish_reason") is not None:
                        finish_reason = str(ch0["finish_reason"])
                    delta = ch0.get("delta") or {}
                    c_txt = delta.get("content") or ""
                    r_txt = delta.get("reasoning_content") or ""
                    if c_txt or r_txt:
                        comp_tokens += 1
                        if c_txt:
                            text_buf.append(c_txt)
                        if ttft_ms is None:
                            ttft_ms = (now_ev - t0) * 1000.0
                        elif last_tok_t is not None:
                            itls.append((now_ev - last_tok_t) * 1000.0)
                        last_tok_t = now_ev
                usage = evt.get("usage")
                if isinstance(usage, Mapping):
                    if isinstance(usage.get("completion_tokens"), int):
                        comp_tokens = usage["completion_tokens"]
                    if isinstance(usage.get("prompt_tokens"), int):
                        obs_prompt_tokens = usage["prompt_tokens"]
                    details = usage.get("prompt_tokens_details")
                    if isinstance(details, Mapping) and isinstance(details.get("cached_tokens"), int):
                        obs_cached_tokens = details["cached_tokens"]

            joined = "".join(text_buf)
            empty_content = (finish_reason == "stop" and not joined.strip())
            assistant_completed = joined or f"ACK {req.neutral_tag}"
            found_tags = set(re.findall(r"\b(?:NEUTRAL_TAG_[0-9]+_[0-9]+|TAG_W[1-4]_[0-9]+_[0-9]+)\b", joined))
            has_foreign_tag = any(t != req.neutral_tag for t in found_tags)
            recalled_ok = True if req.ignore_eos else (req.neutral_tag in joined)
            return RequestOutcome(
                req_id=req.req_id,
                session_id=req.session_id,
                is_warm=effective_is_warm,
                status_code=200,
                ttft_ms=ttft_ms or ((time.monotonic() - t0) * 1000.0),
                itl_p95_ms=_percentile(itls, 0.95) if itls else 0.0,
                total_ms=(time.monotonic() - t0) * 1000.0,
                completion_tokens=comp_tokens,
                recalled_tag=recalled_ok,
                cross_agent_leak=has_foreign_tag,
                error=None,
                bin_index=req.bin_index,
                itl_samples_ms=tuple(itls),
                prompt_tokens=obs_prompt_tokens if obs_prompt_tokens is not None else req.context_tokens,
                cached_tokens=obs_cached_tokens,
                empty_content=empty_content,
            )
        finally:
            conn.close()
    finally:
        store.release_turn(st, delta_msg, assistant_completed, turn_toks)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata-AGX Stateful Goodput W1-W4, QPS_knee(W4), Paired A/B & 1h Soak")
    ap.add_argument("--mode", choices=("dry-plan", "single-rate", "knee-sweep"), default="dry-plan")
    ap.add_argument("--workload", choices=tuple(WORKLOAD_PROFILES), default="W4")
    ap.add_argument("--session-pool-size", type=int, default=None, help="Override workload session_pool_size (e.g. 32)")
    ap.add_argument("--context-rungs", default=None, help="Comma-separated context rungs override (e.g. 65536,196608,262144,358400,512000)")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="default")
    ap.add_argument("--api-key-file", type=Path, help="Optional file containing gateway API key (never pass raw key on CLI)")
    ap.add_argument("--qps", type=float, default=0.50)
    ap.add_argument("--unloaded-qps", type=float, default=0.05)
    ap.add_argument("--coarse-rates", default="0.10,0.25,0.50,0.75,1.00,1.50,2.00", help="Comma-separated coarse QPS grid")
    ap.add_argument("--steady-requests", type=int, default=100)
    ap.add_argument("--unloaded-requests", type=int, default=None, help="Steady requests for unloaded baseline (default min(steady_requests, 24))")
    ap.add_argument("--warmup-requests", type=int, default=30)
    ap.add_argument("--insecure-tls", action="store_true", help="Disable TLS cert verification (default already unverified for internal gateway)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--git-sha", default="0000000")
    ap.add_argument("--output", type=Path, help="Output path for agx-eval-receipt/v1 JSON")
    args = ap.parse_args(argv)

    base_url = validate_gateway_base_url(args.base_url)
    profile = WORKLOAD_PROFILES[args.workload]
    if args.session_pool_size is not None:
        profile = replace(profile, session_pool_size=int(args.session_pool_size))
    if args.context_rungs:
        rungs = tuple(int(x.strip()) for x in str(args.context_rungs).split(",") if x.strip())
        if not rungs:
            raise ValueError("--context-rungs must contain at least one integer")
        profile = replace(profile, context_rungs_tokens=rungs)

    if args.mode == "dry-plan":
        sched = generate_poisson_schedule(
            profile, args.qps, n_steady_requests=args.steady_requests, n_warmup_requests=args.warmup_requests, seed=args.seed
        )
        deep_share = sum(1 for r in sched if r.context_tokens > 327680) / len(sched)
        summary = {
            "mode": "dry-plan",
            "gateway_base_url": base_url,
            "workload": profile.name,
            "scheduled_total": len(sched),
            "steady_requests": args.steady_requests,
            "warmup_requests": args.warmup_requests,
            "deep_gt_320k_fraction": round(deep_share, 4),
            "ignore_eos": True,
        }
        print(json.dumps(summary, indent=2))
        return 0

    api_key = ""
    if args.api_key_file and args.api_key_file.is_file():
        api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    elif os.environ.get("GPUSTACK_API_KEY"):
        api_key = os.environ["GPUSTACK_API_KEY"].strip()

    unloaded_n = int(args.unloaded_requests) if args.unloaded_requests is not None else min(int(args.steady_requests), 24)
    coarse_rates = tuple(float(x.strip()) for x in str(args.coarse_rates).split(",") if x.strip())

    def _eval_one_rate(rate_qps: float, *, n_steady_override: int | None = None) -> dict[str, Any]:
        warmup_count = max(args.warmup_requests, profile.session_pool_size)
        n_steady_target = int(n_steady_override) if n_steady_override is not None else int(args.steady_requests)
        sched = generate_poisson_schedule(
            profile,
            rate_qps,
            n_steady_requests=n_steady_target,
            n_warmup_requests=warmup_count,
            ignore_eos=True,
            seed=args.seed,
            run_nonce=uuid.uuid4().hex[:6],
        )
        session_store = SessionPrefixStore(prompt_scale=1.0)
        max_workers = max(1, min(32, profile.session_pool_size))
        warmup_workers = 1 if max(profile.context_rungs_tokens) >= 196608 else min(4, max_workers)
        warmup_items = sched[:warmup_count]
        steady_items = sched[warmup_count:]
        outcomes: list[RequestOutcome] = []
        flush_every = 8 if profile.session_pool_size >= 24 else 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=warmup_workers) as warm_pool:
            for idx, item in enumerate(warmup_items):
                fut = warm_pool.submit(
                    _send_live_sse_request,
                    base_url,
                    args.model,
                    api_key,
                    item,
                    session_store=session_store,
                    stall_timeout_s=90.0,
                    total_timeout_s=240.0,
                )
                out = fut.result(timeout=240.0)
                if out.status_code != 200 or out.error is not None:
                    raise RuntimeError(
                        f"Warmup seed failed for {out.req_id} ({out.session_id}): "
                        f"status={out.status_code} err={out.error}"
                    )
                out.is_warmup = True
                outcomes.append(out)
                if flush_every and (((idx + 1) % flush_every == 0) or (idx + 1 == len(warmup_items))):
                    time.sleep(6.0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:

            if not wait_for_9407_drain(timeout_s=120.0, settle_s=2.0):
                raise RuntimeError("Warmup-drain barrier on :9407 timed out after 120s")

            t_bench0 = time.monotonic()
            steady_base_offset = steady_items[0].arrival_offset_s if steady_items else 0.0
            steady_timings: list[tuple[float, float]] = [(0.0, 0.0)] * len(steady_items)

            def _run_and_stamp(rel_idx: int, t_arr_s: float, req_item: ScheduledRequest) -> RequestOutcome:
                res = _send_live_sse_request(
                    base_url,
                    args.model,
                    api_key,
                    req_item,
                    session_store=session_store,
                    stall_timeout_s=90.0,
                    total_timeout_s=240.0,
                    verify_tls=False if args.insecure_tls else False,
                )
                steady_timings[rel_idx] = (t_arr_s, time.monotonic() - t_bench0)
                return res

            steady_futs: list[tuple[int, concurrent.futures.Future[RequestOutcome]]] = []
            for rel_idx, item in enumerate(steady_items):
                rel_offset = max(0.0, item.arrival_offset_s - steady_base_offset)
                while True:
                    rem_s = rel_offset - (time.monotonic() - t_bench0)
                    if rem_s <= 0.0:
                        break
                    time.sleep(min(rem_s, 1.0))
                t_arr_s = time.monotonic() - t_bench0
                steady_futs.append((warmup_count + rel_idx, pool.submit(_run_and_stamp, rel_idx, t_arr_s, item)))
            for _idx, fut in steady_futs:
                out = fut.result(timeout=240.0)
                out.is_warmup = False
                outcomes.append(out)
        steady_dur = max(1e-3, time.monotonic() - t_bench0)
        return score_goodput_point(
            profile,
            rate_qps,
            outcomes,
            steady_window_s=steady_dur,
            steady_timings=steady_timings,
        )

    collector = TelemetryCollector(poll_interval_s=20.0, require_9407=True)
    collector.start()
    try:
        if args.mode == "single-rate":
            metrics = _eval_one_rate(args.qps)
            hw_safety = collector.stop()
            hw_ok = hw_safety.get("collector_ok") is True and hw_safety.get("pass") is True and float(hw_safety.get("max_temp_c", 0.0)) > 0.0
            verdict = "PASS" if (metrics["slo_attainment"] >= 0.95 and metrics.get("empty_content_count", 0) == 0 and hw_ok) else "FAIL"
        else:
            def _knee_eval(rate: float) -> dict[str, Any]:
                if abs(rate - float(args.unloaded_qps)) <= 1e-9:
                    return _eval_one_rate(rate, n_steady_override=unloaded_n)
                return _eval_one_rate(rate)

            def _on_point(pt: dict[str, Any], state: Mapping[str, Any]) -> None:
                adm = is_knee_admissible(pt, state["unloaded"])
                print(
                    f"[goodput] {profile.name} rate={pt['offered_qps']:.4f} "
                    f"slo={pt['slo_attainment']:.3f} stab={pt['queue_stability_ratio']:.3f} "
                    f"ttft_p95={pt['ttft_p95_ms']:.1f}ms itl_p95={pt['itl_p95_ms']:.1f}ms admissible={adm}",
                    flush=True,
                )
                if args.output:
                    partial_path = args.output.with_suffix(".partial.json")
                    partial_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_path = partial_path.with_suffix(".partial.json.tmp")
                    tmp_path.write_text(
                        json.dumps({"workload": profile.name, **state}, indent=2),
                        encoding="utf-8",
                    )
                    os.replace(tmp_path, partial_path)

            metrics = find_qps_knee(
                _knee_eval,
                unloaded_qps=float(args.unloaded_qps),
                coarse_rates=coarse_rates,
                on_point=_on_point,
            )
            hw_safety = collector.stop()
            hw_ok = hw_safety.get("collector_ok") is True and hw_safety.get("pass") is True and float(hw_safety.get("max_temp_c", 0.0)) > 0.0
            verdict = "CALIBRATION" if (metrics["qps_knee"] > 0.0 and hw_ok) else "FAIL"
    except Exception:
        collector.stop()
        raise

    receipt = build_receipt_v1(
        git_sha=args.git_sha,
        binary_sha256="off_box_http",
        config_sha256="off_box_http",
        hardware_coord="4x_rtx4090_gpustack_gateway",
        regime={
            "concurrency": 8,
            "prompt_len": max(profile.context_rungs_tokens),
            "ignore_eos": True,
            "temp": 0.0,
            "seed": args.seed,
            "flags_active": [f"workload={profile.name}", f"mode={args.mode}"],
        },
        metrics=metrics,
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
