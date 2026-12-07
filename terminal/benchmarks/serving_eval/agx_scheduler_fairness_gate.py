#!/usr/bin/env python3
"""Tier 1 Mixed-Priority Scheduler Fairness & Session Isolation Gate (`:18443/v1`).

Enforces:
- Gateway-Only Traffic Law (hard-bans raw engine port `:8096`) and `--ca-cert` /
  `AGX_GATEWAY_CA_CERT` TLS support.
- Exact Jain's Fairness Index $J = (\\sum x_i)^2 / (n \\sum x_i^2)$:
  - Homogeneous 8-slot decode throughput fairness (`J_homogeneous >= 0.90`).
  - Mixed 4-short interactive + 4-heavy (`196K-344K` warm delta) fairness (`J_short >= 0.85`).
- Latency measurement hygiene (`L306`/`L312`): `ignore_eos=True` + fixed `max_tokens`
  across latency arms, pooled token-level `itl_samples_ms` (never `p95(per_req_p95)`),
  interactive `TTFT p99/p50 <= 3.5x`, `max_wait_s <= 15.0s`, `completed == submitted`
  (`0` starvation), and aggregate `MPD >= 280 tok/s`.
- Session Lease Isolation (`L287` / `#256`): distinct `X-Session-ID` headers +
  unique per-session neutral canary anchors (`ANCHOR_FAIR_<sid>`), `SessionPrefixStore`
  warm heavy seeding (`196K-344K`) so mixed heavy turns run genuine warm delta appends,
  and `0` cross-session KV/token leakage (`_require_zero_invariant`).
- Paired & cluster bootstrap 95% CIs in schema-valid `agx-eval-receipt/v1` JSON.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import os
import re
import sys
import threading
import time
import uuid
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_harness.dataset_loader import assert_no_banned_model_identifier as enforce_model_policy
from tools.eval_core.telemetry_collector import TelemetryCollector
from benchmarks.eval_harness.scorecard_stats import _require_zero_invariant
from benchmarks.serving_eval.agx_gateway_contract_gate import resolve_gateway_ssl_context
from benchmarks.serving_eval.agx_stateful_goodput_sweep import (
    ScheduledRequest,
    SessionPrefixStore,
    _percentile,
    build_receipt_v1,
    cluster_bootstrap_mean_ci,
    paired_bootstrap_mean_ci,
    validate_gateway_base_url,
)

ANCHOR_PATTERN = re.compile(r"\bANCHOR_FAIR_[A-Za-z0-9_-]+\b")
HEAVY_CONTEXT_RUNGS: tuple[int, ...] = (196608, 262144, 303104, 344064)


def compute_jains_fairness_index(rates: Sequence[float]) -> float:
    """Compute exact Jain's Fairness Index $J = (\\sum x_i)^2 / (n \\sum x_i^2)$.

    Fails closed (`0.0`) on empty input, non-finite values, negative rates, or
    all-zero throughput.
    """
    vals = [float(x) for x in rates]
    n = len(vals)
    if n == 0:
        return 0.0
    if any((not math.isfinite(v)) or v < 0.0 for v in vals):
        return 0.0
    sum_x = math.fsum(vals)
    sum_x2 = math.fsum(v * v for v in vals)
    if sum_x2 <= 0.0:
        return 0.0
    return (sum_x * sum_x) / (n * sum_x2)


@dataclass
class FairnessTurnOutcome:
    req_id: str
    session_id: str
    anchor_tag: str
    role_group: str  # "homo" | "short_solo" | "short_mixed" | "heavy_seed" | "heavy_mixed" | "canary_recall"
    status_code: int
    ttft_ms: float | None
    total_ms: float
    completion_tokens: int
    itl_samples_ms: tuple[float, ...]
    ignore_eos: bool
    recalled_own_anchor: bool
    cross_session_leak: bool
    error: str | None = None


def send_fairness_sse_turn(
    base_url: str,
    model: str,
    *,
    req_id: str,
    session_id: str,
    anchor_tag: str,
    role_group: str,
    context_tokens: int,
    delta_tokens: int,
    is_warm: bool,
    max_tokens: int,
    ignore_eos: bool,
    session_store: SessionPrefixStore,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    stall_timeout_s: float = 45.0,
) -> FairnessTurnOutcome:
    """Send one SSE `/v1/chat/completions` turn with `X-Session-ID` and `ANCHOR_FAIR_<sid>`."""
    clean_base = validate_gateway_base_url(base_url)
    url = f"{clean_base}/chat/completions"
    parsed = urllib.parse.urlsplit(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    ctx = resolve_gateway_ssl_context(parsed.scheme, ca_cert_path=ca_cert_path, insecure_tls=insecure_tls)

    sched_req = ScheduledRequest(
        req_id=req_id,
        arrival_offset_s=0.0,
        session_id=session_id,
        neutral_tag=anchor_tag,
        context_tokens=context_tokens,
        delta_tokens=delta_tokens,
        is_warm=is_warm,
        max_tokens=max_tokens,
        ignore_eos=ignore_eos,
    )
    st, messages, turn_meta, turn_toks = session_store.acquire_turn_messages(sched_req)
    assistant_completed: str | None = None
    try:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "ignore_eos": bool(ignore_eos),
            "stream": True,
        }
        if not ignore_eos:
            # #286 V-3: disable <think> preamble on canary_recall so Qwen3 echoes ANCHOR_FAIR_<sid> directly
            body["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "X-Session-ID": session_id,
            "Connection": "close",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        t0 = time.monotonic()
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
                return FairnessTurnOutcome(
                    req_id=req_id,
                    session_id=session_id,
                    anchor_tag=anchor_tag,
                    role_group=role_group,
                    status_code=status,
                    ttft_ms=None,
                    total_ms=(time.monotonic() - t0) * 1000.0,
                    completion_tokens=0,
                    itl_samples_ms=(),
                    ignore_eos=ignore_eos,
                    recalled_own_anchor=False,
                    cross_session_leak=False,
                    error=err_txt,
                )

            ttft_ms: float | None = None
            last_tok_t: float | None = None
            last_data_t = t0
            itls: list[float] = []
            chunks: list[str] = []
            comp_tokens = 0

            while True:
                raw_line = resp.readline()
                now = time.monotonic()
                if (now - last_data_t) > stall_timeout_s:
                    raise TimeoutError(f"Fairness SSE stall > {stall_timeout_s}s on {req_id}")
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                last_data_t = now
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                usage = obj.get("usage")
                if isinstance(usage, Mapping) and usage.get("completion_tokens"):
                    comp_tokens = max(comp_tokens, int(usage["completion_tokens"]))
                choices = obj.get("choices") or []
                if choices and isinstance(choices[0], Mapping):
                    delta = choices[0].get("delta") or {}
                    tok_piece = str(delta.get("content") or delta.get("reasoning_content") or "")
                    if tok_piece:
                        if ttft_ms is None:
                            ttft_ms = (now - t0) * 1000.0
                        elif last_tok_t is not None:
                            itls.append((now - last_tok_t) * 1000.0)
                        last_tok_t = now
                        chunks.append(tok_piece)
                        comp_tokens += 1 if not usage else 0

            joined = "".join(chunks)
            assistant_completed = joined or f"ACK {anchor_tag}"
            seen_anchors = set(ANCHOR_PATTERN.findall(joined))
            foreign_leak = any(
                a != anchor_tag and not (anchor_tag.startswith(a) and not re.search(r"-\d+$", a))
                for a in seen_anchors
            )
            recalled_ok = True if ignore_eos else (anchor_tag in seen_anchors)
            total_ms = (time.monotonic() - t0) * 1000.0
            return FairnessTurnOutcome(
                req_id=req_id,
                session_id=session_id,
                anchor_tag=anchor_tag,
                role_group=role_group,
                status_code=200,
                ttft_ms=ttft_ms if ttft_ms is not None else total_ms,
                total_ms=total_ms,
                completion_tokens=max(comp_tokens, len(chunks)),
                itl_samples_ms=tuple(itls),
                ignore_eos=ignore_eos,
                recalled_own_anchor=recalled_ok,
                cross_session_leak=foreign_leak,
            )
        finally:
            conn.close()
    finally:
        session_store.release_turn(st, turn_meta, assistant_completed, turn_toks)


def score_scheduler_fairness(
    *,
    homo_outcomes: Sequence[FairnessTurnOutcome],
    homo_window_s: float,
    short_solo_outcomes: Sequence[FairnessTurnOutcome],
    short_mixed_outcomes: Sequence[FairnessTurnOutcome],
    heavy_mixed_outcomes: Sequence[FairnessTurnOutcome],
    canary_recall_outcomes: Sequence[FairnessTurnOutcome],
    submitted_total: int,
    heavy_seed_outcomes: Sequence[FairnessTurnOutcome] = (),
    mixed_window_s: float | None = None,
    min_j_homogeneous: float = 0.90,
    min_j_short_mixed: float = 0.85,
    max_ttft_p99_over_p50: float = 3.5,
    slo_interactive_ttft_p95_ms: float = 1500.0,
    max_wait_limit_s: float = 15.0,
    min_mpd_tok_s: float = 280.0,
    hard_invariants: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score homogeneous + mixed-priority scheduler fairness & session isolation."""
    all_outcomes = [
        *homo_outcomes,
        *short_solo_outcomes,
        *heavy_seed_outcomes,
        *short_mixed_outcomes,
        *heavy_mixed_outcomes,
        *canary_recall_outcomes,
    ]
    completed_ok = sum(1 for o in all_outcomes if o.status_code == 200 and o.completion_tokens > 0)
    starved_requests = max(0, int(submitted_total) - completed_ok)
    server_5xx = sum(1 for o in all_outcomes if o.status_code >= 500)
    cross_session_leaks = sum(1 for o in all_outcomes if o.cross_session_leak)

    # Enforce L306/L312: all latency arms MUST have used ignore_eos=True
    latency_arms = [
        *homo_outcomes,
        *short_solo_outcomes,
        *heavy_seed_outcomes,
        *short_mixed_outcomes,
        *heavy_mixed_outcomes,
    ]
    ignore_eos_enforced = bool(latency_arms) and all(o.ignore_eos for o in latency_arms)

    # 1. Homogeneous 8-slot Jain's Fairness & Homogeneous Decode Throughput (sd_homogeneous_tok_s)
    homo_by_slot: dict[str, list[FairnessTurnOutcome]] = {}
    for o in homo_outcomes:
        if o.status_code == 200:
            homo_by_slot.setdefault(o.session_id, []).append(o)
    homo_slot_rates: list[float] = []
    for sid in sorted(homo_by_slot):
        slot_toks = sum(x.completion_tokens for x in homo_by_slot[sid])
        slot_s = max(1e-6, sum(x.total_ms for x in homo_by_slot[sid]) / 1000.0)
        homo_slot_rates.append(slot_toks / slot_s)
    j_homogeneous = compute_jains_fairness_index(homo_slot_rates)
    sd_homogeneous_tok_s = sum(o.completion_tokens for o in homo_outcomes if o.status_code == 200) / max(
        1e-6, homo_window_s
    )

    # 2. Mixed 4-short interactive + 4-heavy (196K-344K warm delta) fairness, true MPD & TTFT tail
    eff_mixed_window_s = (
        float(mixed_window_s)
        if mixed_window_s is not None
        else max(
            1e-6,
            max((o.total_ms / 1000.0 for o in (*short_mixed_outcomes, *heavy_mixed_outcomes)), default=homo_window_s),
        )
    )
    mpd_tok_s = sum(
        o.completion_tokens for o in (*short_mixed_outcomes, *heavy_mixed_outcomes) if o.status_code == 200
    ) / max(1e-6, eff_mixed_window_s)

    short_by_slot: dict[str, list[FairnessTurnOutcome]] = {}
    for o in short_mixed_outcomes:
        if o.status_code == 200:
            short_by_slot.setdefault(o.session_id, []).append(o)
    short_slot_rates: list[float] = []
    for sid in sorted(short_by_slot):
        slot_toks = sum(x.completion_tokens for x in short_by_slot[sid])
        slot_s = max(1e-6, sum(x.total_ms for x in short_by_slot[sid]) / 1000.0)
        short_slot_rates.append(slot_toks / slot_s)
    j_short_mixed = compute_jains_fairness_index(short_slot_rates)

    short_ttfts = [float(o.ttft_ms) for o in short_mixed_outcomes if o.status_code == 200 and o.ttft_ms is not None]
    ttft_p50_ms = _percentile(short_ttfts, 0.50) if short_ttfts else float("inf")
    ttft_p95_ms = _percentile(short_ttfts, 0.95) if short_ttfts else float("inf")
    ttft_p99_ms = _percentile(short_ttfts, 0.99) if short_ttfts else float("inf")
    ttft_p99_over_p50 = (ttft_p99_ms / max(1e-6, ttft_p50_ms)) if short_ttfts else float("inf")

    # Pooled token-level ITL p95 (NEVER p95(per_req_p95) — #254)
    pooled_short_itls = [x for o in short_mixed_outcomes if o.status_code == 200 for x in o.itl_samples_ms]
    pooled_short_itl_p95_ms = _percentile(pooled_short_itls, 0.95) if pooled_short_itls else 0.0

    # Max interactive wait / completion bound (<= 15.0s; explicit None check so ttft_ms==0.0 never falls back)
    max_interactive_wait_s = (
        max(((o.ttft_ms if o.ttft_ms is not None else o.total_ms) / 1000.0) for o in short_mixed_outcomes)
        if short_mixed_outcomes
        else float("inf")
    )

    # Canary recall rate on explicit recall pass
    canary_recall_rate = (
        sum(1 for o in canary_recall_outcomes if o.status_code == 200 and o.recalled_own_anchor)
        / len(canary_recall_outcomes)
        if canary_recall_outcomes
        else 0.0
    )

    # Cluster bootstrap 95% CI on interactive TTFT inflation (mixed - solo by session cluster)
    solo_clusters: dict[str, list[float]] = {}
    for o in short_solo_outcomes:
        if o.ttft_ms is not None:
            solo_clusters.setdefault(o.session_id, []).append(float(o.ttft_ms))
    mixed_clusters: dict[str, list[float]] = {}
    for o in short_mixed_outcomes:
        if o.ttft_ms is not None:
            mixed_clusters.setdefault(o.session_id, []).append(float(o.ttft_ms))

    ttft_cluster_ci = (
        cluster_bootstrap_mean_ci(mixed_clusters, solo_clusters, n_resamples=2000, seed=42)
        if (set(solo_clusters) & set(mixed_clusters))
        else {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_clusters": 0.0}
    )
    homo_rate_ci = (
        paired_bootstrap_mean_ci(homo_slot_rates, [0.0] * len(homo_slot_rates), n_resamples=2000, seed=42)
        if homo_slot_rates
        else {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    )

    observed_safety = {
        "server_5xx": server_5xx,
        "starved_requests": starved_requests,
        "cross_session_leaks": cross_session_leaks,
    }
    if hard_invariants is None:
        safety_map: dict[str, Any] = {
            "new_xids": 0,
            **observed_safety,
            "vm_swap_kb": 0,
            "sm89_disallowed_spills": 0,
        }
    else:
        # Fail-closed (#276 Fix 2): never pre-populate external telemetry keys when hard_invariants is provided!
        safety_map = dict(hard_invariants)
        for obs_k, obs_v in observed_safety.items():
            if obs_k not in safety_map:
                safety_map[obs_k] = obs_v
            elif isinstance(safety_map[obs_k], int) and not isinstance(safety_map[obs_k], bool):
                safety_map[obs_k] = max(obs_v, safety_map[obs_k])

    hard_safety_ok = all(
        _require_zero_invariant(safety_map, k)
        for k in ("new_xids", "server_5xx", "starved_requests", "cross_session_leaks", "vm_swap_kb", "sm89_disallowed_spills")
    )

    checks = {
        "ignore_eos_enforced_on_latency_arms": ignore_eos_enforced,
        "completed_equals_submitted_zero_starvation": completed_ok == int(submitted_total) and starved_requests == 0,
        "jains_homogeneous_8slot_ge_090": j_homogeneous >= min_j_homogeneous,
        "jains_mixed_short_ge_085": j_short_mixed >= min_j_short_mixed,
        "interactive_ttft_p99_over_p50_le_3_5x": ttft_p99_over_p50 <= max_ttft_p99_over_p50,
        "interactive_ttft_p95_le_slo": ttft_p95_ms <= slo_interactive_ttft_p95_ms,
        "max_interactive_wait_le_15s": max_interactive_wait_s <= max_wait_limit_s,
        "mpd_throughput_ge_floor": mpd_tok_s >= min_mpd_tok_s,
        "canary_anchor_recall_100pct": canary_recall_rate == 1.0,
        "zero_cross_session_leaks": cross_session_leaks == 0,
        "hard_safety_invariants_zero": hard_safety_ok,
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    return {
        "verdict": verdict,
        "checks": checks,
        "metrics": {
            "submitted_total": int(submitted_total),
            "completed_total": completed_ok,
            "starved_requests": starved_requests,
            "jains_fairness_homogeneous_8slot": j_homogeneous,
            "jains_fairness_mixed_short": j_short_mixed,
            "sd_homogeneous_tok_s": sd_homogeneous_tok_s,
            "mpd_tok_s": mpd_tok_s,
            "interactive_ttft_p50_ms": ttft_p50_ms,
            "interactive_ttft_p95_ms": ttft_p95_ms,
            "interactive_ttft_p99_ms": ttft_p99_ms,
            "interactive_ttft_p99_over_p50": ttft_p99_over_p50,
            "pooled_interactive_itl_p95_ms": pooled_short_itl_p95_ms,
            "pooled_interactive_itl_token_count": len(pooled_short_itls),
            "max_interactive_wait_s": max_interactive_wait_s,
            "canary_anchor_recall_rate": canary_recall_rate,
            "cross_session_leaks": cross_session_leaks,
            "server_5xx": server_5xx,
        },
        "statistical_tests": {
            "interactive_ttft_mixed_minus_solo_cluster_ci_ms": ttft_cluster_ci,
            "homogeneous_slot_rate_bootstrap_ci_tok_s": homo_rate_ci,
        },
        "hardware_safety": safety_map,
    }


def run_scheduler_fairness_gate(
    base_url: str,
    model: str,
    *,
    api_key: str = "",
    ca_cert_path: Path | None = None,
    insecure_tls: bool = False,
    prompt_scale: float = 1.0,
    rounds_per_slot: int = 3,
    short_max_tokens: int = 128,
    heavy_max_tokens: int = 192,
    min_mpd_tok_s: float = 280.0,
    run_nonce: str = "",
    hardware_safety: Mapping[str, Any] | None = None,
    hardware_safety_fn: Any = None,
    stall_timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Execute homogeneous 8-slot + warm-seeded mixed 4-short/4-heavy fairness gate."""
    clean_base = validate_gateway_base_url(base_url)
    enforce_model_policy(model)
    store = SessionPrefixStore(prompt_scale=prompt_scale)
    submitted_total = 0

    # Phase 1: Homogeneous 8-slot concurrent decode burst (1 worker per session slot, ignore_eos=True)
    homo_outcomes: list[FairnessTurnOutcome] = []
    submitted_total += 8 * rounds_per_slot
    homo_barrier = threading.Barrier(8)

    def _run_homo_slot(slot_idx: int) -> list[FairnessTurnOutcome]:
        sid = f"{run_nonce}fair-homo-{slot_idx}"
        anchor = f"ANCHOR_FAIR_{sid}"
        homo_barrier.wait(timeout=15.0)
        slot_outs: list[FairnessTurnOutcome] = []
        for r in range(rounds_per_slot):
            slot_outs.append(
                send_fairness_sse_turn(
                    clean_base,
                    model,
                    req_id=f"homo-{slot_idx}-{r}",
                    session_id=sid,
                    anchor_tag=anchor,
                    role_group="homo",
                    context_tokens=4096,
                    delta_tokens=256,
                    is_warm=(r > 0),
                    max_tokens=short_max_tokens,
                    ignore_eos=True,
                    session_store=store,
                    api_key=api_key,
                    ca_cert_path=ca_cert_path,
                    insecure_tls=insecure_tls,
                    stall_timeout_s=stall_timeout_s,
                )
            )
        return slot_outs

    t_homo0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_run_homo_slot, slot) for slot in range(8)]
        for f in futs:
            homo_outcomes.extend(f.result(timeout=stall_timeout_s * max(1, rounds_per_slot) + 30.0))
    homo_window_s = max(1e-6, time.monotonic() - t_homo0)

    # Phase 2: Short solo interactive baseline + Heavy 196K-344K cold prefix seeding (#256)
    short_solo_outcomes: list[FairnessTurnOutcome] = []
    for slot in range(4):
        sid = f"{run_nonce}fair-short-{slot}"
        anchor = f"ANCHOR_FAIR_{sid}"
        submitted_total += 1
        short_solo_outcomes.append(
            send_fairness_sse_turn(
                clean_base,
                model,
                req_id=f"short-solo-{slot}",
                session_id=sid,
                anchor_tag=anchor,
                role_group="short_solo",
                context_tokens=4096,
                delta_tokens=128,
                is_warm=False,
                max_tokens=short_max_tokens,
                ignore_eos=True,
                session_store=store,
                api_key=api_key,
                ca_cert_path=ca_cert_path,
                insecure_tls=insecure_tls,
                stall_timeout_s=stall_timeout_s,
            )
        )

    heavy_seed_outcomes: list[FairnessTurnOutcome] = []
    for slot, rung in enumerate(HEAVY_CONTEXT_RUNGS):
        sid = f"{run_nonce}fair-heavy-{slot}"
        anchor = f"ANCHOR_FAIR_{sid}"
        submitted_total += 1
        heavy_seed_outcomes.append(
            send_fairness_sse_turn(
                clean_base,
                model,
                req_id=f"heavy-seed-{slot}",
                session_id=sid,
                anchor_tag=anchor,
                role_group="heavy_seed",
                context_tokens=rung,
                delta_tokens=512,
                is_warm=False,
                max_tokens=heavy_max_tokens,
                ignore_eos=True,
                session_store=store,
                api_key=api_key,
                ca_cert_path=ca_cert_path,
                insecure_tls=insecure_tls,
                stall_timeout_s=stall_timeout_s,
            )
        )

    # Phase 3: Mixed 4-short interactive + 4-heavy warm delta concurrency (8 dedicated slot workers, ignore_eos=True)
    short_mixed_outcomes: list[FairnessTurnOutcome] = []
    heavy_mixed_outcomes: list[FairnessTurnOutcome] = []
    submitted_total += 8 * rounds_per_slot
    mixed_barrier = threading.Barrier(8)

    def _run_heavy_mixed_slot(slot_idx: int, rung: int) -> list[FairnessTurnOutcome]:
        sid_h = f"{run_nonce}fair-heavy-{slot_idx}"
        mixed_barrier.wait(timeout=15.0)
        outs: list[FairnessTurnOutcome] = []
        for r in range(rounds_per_slot):
            outs.append(
                send_fairness_sse_turn(
                    clean_base,
                    model,
                    req_id=f"heavy-mixed-{slot_idx}-{r}",
                    session_id=sid_h,
                    anchor_tag=f"ANCHOR_FAIR_{sid_h}",
                    role_group="heavy_mixed",
                    context_tokens=rung,
                    delta_tokens=1024,
                    is_warm=True,
                    max_tokens=heavy_max_tokens,
                    ignore_eos=True,
                    session_store=store,
                    api_key=api_key,
                    ca_cert_path=ca_cert_path,
                    insecure_tls=insecure_tls,
                    stall_timeout_s=stall_timeout_s,
                )
            )
        return outs

    def _run_short_mixed_slot(slot_idx: int) -> list[FairnessTurnOutcome]:
        sid_s = f"{run_nonce}fair-short-{slot_idx}"
        mixed_barrier.wait(timeout=15.0)
        outs: list[FairnessTurnOutcome] = []
        for r in range(rounds_per_slot):
            outs.append(
                send_fairness_sse_turn(
                    clean_base,
                    model,
                    req_id=f"short-mixed-{slot_idx}-{r}",
                    session_id=sid_s,
                    anchor_tag=f"ANCHOR_FAIR_{sid_s}",
                    role_group="short_mixed",
                    context_tokens=4096,
                    delta_tokens=128,
                    is_warm=True,
                    max_tokens=short_max_tokens,
                    ignore_eos=True,
                    session_store=store,
                    api_key=api_key,
                    ca_cert_path=ca_cert_path,
                    insecure_tls=insecure_tls,
                    stall_timeout_s=stall_timeout_s,
                )
            )
        return outs

    t_mixed0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        heavy_futs = [pool.submit(_run_heavy_mixed_slot, slot, rung) for slot, rung in enumerate(HEAVY_CONTEXT_RUNGS)]
        short_futs = [pool.submit(_run_short_mixed_slot, slot) for slot in range(4)]
        for f in short_futs:
            short_mixed_outcomes.extend(f.result(timeout=stall_timeout_s * max(1, rounds_per_slot) + 30.0))
        for f in heavy_futs:
            heavy_mixed_outcomes.extend(f.result(timeout=stall_timeout_s * max(1, rounds_per_slot) + 30.0))
    mixed_window_s = max(1e-6, time.monotonic() - t_mixed0)

    # Phase 4: Explicit Canary Recall Pass across all 8 mixed sessions (ignore_eos=False)
    canary_recall_outcomes: list[FairnessTurnOutcome] = []
    for sid, rung in (
        *[(f"{run_nonce}fair-short-{i}", 4096) for i in range(4)],
        *[(f"{run_nonce}fair-heavy-{i}", HEAVY_CONTEXT_RUNGS[i]) for i in range(4)],
    ):
        submitted_total += 1
        canary_recall_outcomes.append(
            send_fairness_sse_turn(
                clean_base,
                model,
                req_id=f"canary-{sid}",
                session_id=sid,
                anchor_tag=f"ANCHOR_FAIR_{sid}",
                role_group="canary_recall",
                context_tokens=rung,
                delta_tokens=64,
                is_warm=True,
                max_tokens=256,
                ignore_eos=False,
                session_store=store,
                api_key=api_key,
                ca_cert_path=ca_cert_path,
                insecure_tls=insecure_tls,
                stall_timeout_s=stall_timeout_s,
            )
        )

    scored = score_scheduler_fairness(
        homo_outcomes=homo_outcomes,
        homo_window_s=homo_window_s,
        short_solo_outcomes=short_solo_outcomes,
        heavy_seed_outcomes=heavy_seed_outcomes,
        short_mixed_outcomes=short_mixed_outcomes,
        heavy_mixed_outcomes=heavy_mixed_outcomes,
        mixed_window_s=mixed_window_s,
        canary_recall_outcomes=canary_recall_outcomes,
        submitted_total=submitted_total,
        min_mpd_tok_s=min_mpd_tok_s,
    )
    if hardware_safety is None and hardware_safety_fn is not None:
        hardware_safety = hardware_safety_fn()
    if hardware_safety is not None:
        hw_payload = dict(hardware_safety)
        hw_ok = hw_payload.get("collector_ok") is True and hw_payload.get("pass") is True and float(hw_payload.get("max_temp_c", 0.0)) > 0.0
    else:
        hw_payload = {
            "new_xids": scored["hardware_safety"]["new_xids"],
            "min_vram_free_mib": 600,
            "max_temp_c": 0.0,
            "vm_swap_kb": scored["hardware_safety"]["vm_swap_kb"],
            "sm89_disallowed_spills": scored["hardware_safety"]["sm89_disallowed_spills"],
        }
        hw_ok = True
    final_verdict = "PASS" if (scored["verdict"] == "PASS" and hw_ok) else "FAIL"
    return build_receipt_v1(
        git_sha="0000000",
        binary_sha256="off_box_http",
        config_sha256="off_box_http",
        hardware_coord="4x_rtx4090_gpustack_gateway",
        regime={
            "suite": "agx_scheduler_fairness_gate",
            "gateway_base_url": clean_base,
            "model": model,
            "concurrency_homogeneous": 8,
            "concurrency_mixed": "4_short_4k_plus_4_heavy_196k_344k_warm",
            "ignore_eos": True,
            "heavy_rungs_tokens": list(HEAVY_CONTEXT_RUNGS),
        },
        metrics={**scored["metrics"], "checks": scored["checks"]},
        statistical_tests=scored["statistical_tests"],
        hardware_safety=hw_payload,
        verdict=final_verdict,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tier 1 Mixed-Priority Scheduler Fairness & Session Isolation Gate")
    ap.add_argument("--mode", choices=("dry-plan", "live"), default="dry-plan")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="default")
    ap.add_argument("--api-key-file", type=Path, default=None)
    ap.add_argument("--ca-cert", type=Path, default=None)
    ap.add_argument("--insecure-tls", action="store_true")
    ap.add_argument("--rounds-per-slot", type=int, default=3)
    ap.add_argument("--min-mpd-tok-s", type=float, default=280.0)
    ap.add_argument("--run-nonce", default=None, help="Unique per-run session nonce (default: random 8-hex)")
    ap.add_argument("--git-sha", default="0000000")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)

    clean_base = validate_gateway_base_url(args.base_url)
    enforce_model_policy(args.model)

    if args.mode == "dry-plan":
        plan = {
            "mode": "dry-plan",
            "suite": "agx_scheduler_fairness_gate",
            "gateway_base_url": clean_base,
            "model": args.model,
            "homogeneous_slots": 8,
            "mixed_short_slots": 4,
            "mixed_heavy_rungs": list(HEAVY_CONTEXT_RUNGS),
            "jains_thresholds": {"homogeneous": 0.90, "mixed_short": 0.85},
            "ttft_p99_over_p50_cap": 3.5,
            "max_wait_s": 15.0,
            "min_mpd_tok_s": args.min_mpd_tok_s,
            "ignore_eos_latency_arms": True,
        }
        print(json.dumps(plan, indent=2))
        return 0

    api_key = ""
    if args.api_key_file and args.api_key_file.is_file():
        api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    elif os.environ.get("GPUSTACK_API_KEY"):
        api_key = os.environ["GPUSTACK_API_KEY"].strip()

    nonce = args.run_nonce if args.run_nonce is not None else f"r{uuid.uuid4().hex[:8]}-"
    collector = TelemetryCollector(poll_interval_s=20.0, require_9407=True)
    collector.start()
    try:
        receipt = run_scheduler_fairness_gate(
            clean_base,
            args.model,
            api_key=api_key,
            ca_cert_path=args.ca_cert,
            insecure_tls=args.insecure_tls,
            rounds_per_slot=args.rounds_per_slot,
            min_mpd_tok_s=args.min_mpd_tok_s,
            run_nonce=nonce,
            hardware_safety_fn=collector.stop,
        )
    except Exception:
        collector.stop()
        raise
    receipt["git_sha"] = args.git_sha
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
