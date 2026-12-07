#!/usr/bin/env python3
"""Unit tests for Tier 1 Serving Goodput W1-W4, QPS_knee(W4) Bisection,
Stationary 1-Hour W4 Soak, Off-Box AIPerf Runner.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from benchmarks.serving_eval.agx_stateful_goodput_sweep import (
    RECEIPT_SCHEMA_VERSION,
    WORKLOAD_PROFILES,
    RequestOutcome,
    ScheduledRequest,
    SessionPrefixStore,
    aba_drift_verdict,
    build_receipt_v1,
    cluster_bootstrap_mean_ci,
    evaluate_soak_verdict,
    find_qps_knee,
    generate_poisson_schedule,
    generate_stationary_soak_bins,
    paired_bootstrap_mean_ci,
    score_goodput_point,
    validate_gateway_base_url,
    wilson_ci_95,
)
from benchmarks.serving_eval.aiperf_w1_w4_runner import (
    build_aiperf_docker_command,
    parse_aiperf_export_json,
    run_aiperf_profile,
    write_aiperf_jsonl_dataset,
)


class TestGatewayEnforcement(unittest.TestCase):
    def test_rejects_raw_engine_port_8096(self) -> None:
        with self.assertRaisesRegex(ValueError, "8096"):
            validate_gateway_base_url("http://127.0.0.1:8096/v1")
        with self.assertRaisesRegex(ValueError, "8096"):
            validate_gateway_base_url("https://strata-host.example:8096/v1")

    def test_isolated_18096_requires_opt_in(self) -> None:
        with self.assertRaisesRegex(ValueError, "18096"):
            validate_gateway_base_url("http://127.0.0.1:18096/v1")
        self.assertEqual(
            validate_gateway_base_url("http://127.0.0.1:18096/v1/", allow_isolated_test_port=True),
            "http://127.0.0.1:18096/v1",
        )

    def test_accepts_gpustack_gateway_ports(self) -> None:
        self.assertEqual(
            validate_gateway_base_url("https://127.0.0.1:18443/v1/"),
            "https://127.0.0.1:18443/v1",
        )
        self.assertEqual(
            validate_gateway_base_url("http://127.0.0.1:10150/v1"),
            "http://127.0.0.1:10150/v1",
        )


class TestGoodputSchedulesAndScoring(unittest.TestCase):
    def test_w4_poisson_schedule_determinism_and_deep_share(self) -> None:
        w4 = WORKLOAD_PROFILES["W4"]
        # L261: session_pool_size == 30 > 24 Tier 2 RAM slots, top rung == 400000
        self.assertEqual(w4.session_pool_size, 30)
        self.assertEqual(w4.context_rungs_tokens[-1], 400000)
        s1 = generate_poisson_schedule(w4, 0.50, n_steady_requests=100, n_warmup_requests=24, seed=42)
        s2 = generate_poisson_schedule(w4, 0.50, n_steady_requests=100, n_warmup_requests=24, seed=42)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 130)  # max(24, 30) + 100
        deep_frac = sum(1 for r in s1 if r.context_tokens > 327680) / len(s1)
        self.assertGreaterEqual(deep_frac, 0.30)
        self.assertTrue(all(r.ignore_eos for r in s1))
        # Every session_id must stay pinned to one home rung and start with is_warm=False during warmup
        home_rung: dict[str, int] = {}
        first_seen: set[str] = set()
        for idx, req in enumerate(s1):
            if req.session_id not in first_seen:
                self.assertFalse(req.is_warm)
                self.assertLess(idx, 30)
                first_seen.add(req.session_id)
                home_rung[req.session_id] = req.context_tokens
            else:
                self.assertEqual(req.context_tokens, home_rung[req.session_id])

    def test_score_goodput_point_math_and_wilson_ci(self) -> None:
        w1 = WORKLOAD_PROFILES["W1"]
        outcomes: list[RequestOutcome] = []
        # 4 warmup requests that fail SLO should be excluded from steady-state Goodput
        for idx in range(4):
            outcomes.append(
                RequestOutcome(
                    req_id=f"wu_{idx}",
                    session_id="s0",
                    is_warm=True,
                    status_code=500,
                    ttft_ms=9999.0,
                    itl_p95_ms=999.0,
                    total_ms=9999.0,
                    completion_tokens=0,
                    recalled_tag=False,
                    is_warmup=True,
                )
            )
        # 100 steady requests: 96 pass SLO, 4 breach ITL SLO (still HTTP 200 completed)
        for idx in range(100):
            outcomes.append(
                RequestOutcome(
                    req_id=f"st_{idx}",
                    session_id=f"s_{idx % 8}",
                    is_warm=True,
                    status_code=200,
                    ttft_ms=250.0,
                    itl_p95_ms=18.0 if idx < 96 else 40.0,
                    total_ms=1500.0,
                    completion_tokens=128,
                    recalled_tag=True,
                    cross_agent_leak=False,
                    is_warmup=False,
                )
            )
        metrics = score_goodput_point(w1, offered_qps=2.0, outcomes=outcomes, steady_window_s=50.0)
        self.assertEqual(metrics["n_steady"], 100)
        self.assertEqual(metrics["n_passed_slo"], 96)
        self.assertAlmostEqual(metrics["completed_qps"], 2.0)
        self.assertAlmostEqual(metrics["slo_attainment"], 0.96)
        self.assertAlmostEqual(metrics["goodput_qps"], 1.92)
        lo, hi, _ = wilson_ci_95(96, 100)
        self.assertAlmostEqual(metrics["slo_wilson_ci_low"], lo)
        self.assertAlmostEqual(metrics["slo_wilson_ci_high"], hi)

    def test_cross_agent_leak_fails_slo_in_score_goodput(self) -> None:
        w2 = WORKLOAD_PROFILES["W2"]
        outcomes = [
            RequestOutcome(
                req_id="r0",
                session_id="s0",
                is_warm=True,
                status_code=200,
                ttft_ms=400.0,
                itl_p95_ms=20.0,
                total_ms=1200.0,
                completion_tokens=256,
                recalled_tag=True,
                cross_agent_leak=True,
            )
        ]
        m = score_goodput_point(w2, offered_qps=0.5, outcomes=outcomes, steady_window_s=2.0)
        self.assertEqual(m["n_passed_slo"], 0)
        self.assertEqual(m["goodput_qps"], 0.0)

    def test_goodput_qps_does_not_double_penalize_incomplete_requests(self) -> None:
        w1 = WORKLOAD_PROFILES["W1"]
        outcomes: list[RequestOutcome] = []
        # 100 steady requests over 100s: 70 pass SLO, 10 complete HTTP 200 but breach SLO, 20 fail HTTP 503
        for idx in range(100):
            if idx < 70:
                outcomes.append(
                    RequestOutcome(
                        req_id=f"ok_{idx}",
                        session_id="s0",
                        is_warm=True,
                        status_code=200,
                        ttft_ms=200.0,
                        itl_p95_ms=15.0,
                        total_ms=1000.0,
                        completion_tokens=128,
                    )
                )
            elif idx < 80:
                outcomes.append(
                    RequestOutcome(
                        req_id=f"slow_{idx}",
                        session_id="s0",
                        is_warm=True,
                        status_code=200,
                        ttft_ms=200.0,
                        itl_p95_ms=45.0,
                        total_ms=2000.0,
                        completion_tokens=128,
                    )
                )
            else:
                outcomes.append(
                    RequestOutcome(
                        req_id=f"err_{idx}",
                        session_id="s0",
                        is_warm=True,
                        status_code=503,
                        ttft_ms=None,
                        itl_p95_ms=None,
                        total_ms=50.0,
                        completion_tokens=0,
                        error="busy",
                    )
                )
        m = score_goodput_point(w1, offered_qps=1.0, outcomes=outcomes, steady_window_s=100.0)
        self.assertAlmostEqual(m["completed_qps"], 0.80)
        self.assertAlmostEqual(m["slo_attainment"], 0.70)
        # Exact goodput is passed_slo / duration_s == 70 / 100 == 0.70 (NOT 0.80 * 0.70 == 0.56)
        self.assertAlmostEqual(m["goodput_qps"], 0.70)

    def test_pooled_token_level_itl_percentiles_avoid_percentile_of_percentiles_bias(self) -> None:
        w1 = WORKLOAD_PROFILES["W1"]
        # 20 requests, each with 19 tokens at 10ms and 1 token at 20ms (so per-req p95 ~ 10.5ms,
        # except 1 outlier request with 1 token at 50ms -> per-req p95 ~ 12.0ms).
        # Pooled 400 tokens have 380 at 10ms, 19 at 20ms, 1 at 50ms -> true token p95 is 10.0ms!
        outcomes: list[RequestOutcome] = []
        for idx in range(20):
            tail_tok = 50.0 if idx == 19 else 20.0
            toks = tuple([10.0] * 19 + [tail_tok])
            per_req_p95 = 10.0 * 0.05 + tail_tok * 0.95
            outcomes.append(
                RequestOutcome(
                    req_id=f"r_{idx}",
                    session_id="s0",
                    is_warm=True,
                    status_code=200,
                    ttft_ms=150.0,
                    itl_p95_ms=per_req_p95,
                    total_ms=500.0,
                    completion_tokens=20,
                    itl_samples_ms=toks,
                )
            )
        m = score_goodput_point(w1, offered_qps=1.0, outcomes=outcomes, steady_window_s=20.0)
        # Pooled 400 tokens sorted: index 379 is 10.0, index 380 is 20.0 -> p95 (pos=379.05) ~ 10.5ms << per-req p95 (~48ms)
        self.assertLess(m["itl_p95_ms"], 12.0)
        # 19 of 20 requests pass per-request ITL p95 <= 25ms SLO (the 50ms tail request has per_req_p95 = 48.0ms > 25ms)
        self.assertEqual(m["n_passed_slo"], 19)


class TestQpsKneeAndAbaDrift(unittest.TestCase):

    def test_conditioned_poisson_schedule_exact_span_and_stability(self) -> None:
        for wname in ("W1", "W2", "W3", "W4"):
            prof = WORKLOAD_PROFILES[wname]
            sched = generate_poisson_schedule(prof, 0.05, n_steady_requests=100, n_warmup_requests=30, seed=42)
            steady = sched[max(30, prof.session_pool_size):]
            self.assertEqual(len(steady), 100)
            span = steady[-1].arrival_offset_s - steady[0].arrival_offset_s
            self.assertAlmostEqual(span, 99.0 / 0.05, places=6)

        w1 = WORKLOAD_PROFILES["W1"]
        ok_outcomes = [
            RequestOutcome(
                req_id=f"r{i}",
                session_id="s0",
                is_warm=True,
                status_code=200,
                ttft_ms=250.0,
                itl_p95_ms=13.0,
                total_ms=500.0,
                completion_tokens=64,
                recalled_tag=True,
            )
            for i in range(100)
        ]
        fast_timings = [(i * 20.0, i * 20.0 + 0.66) for i in range(100)]
        fast_pt = score_goodput_point(
            w1,
            offered_qps=0.05,
            outcomes=ok_outcomes,
            steady_window_s=1980.66,
            steady_timings=fast_timings,
        )
        self.assertTrue(fast_pt["pacing_fidelity_ok"])
        self.assertGreaterEqual(fast_pt["queue_stability_ratio"], 0.999)

        # Sub-SLO linear drift: 0.5s -> 15.0s over T_offered=125s -> fails < 0.98
        drift_timings = [(i * 1.25, i * 1.25 + (0.5 + 14.5 * (i / 99.0))) for i in range(100)]
        backlogged_pt = score_goodput_point(
            w1,
            offered_qps=0.80,
            outcomes=ok_outcomes,
            steady_window_s=140.0,
            steady_timings=drift_timings,
        )
        self.assertLess(backlogged_pt["queue_stability_ratio"], 0.98)

        # BADMIT warm overtaking cold: item[98] cold 30s finishes after item[99] warm 3s (zero queue)
        w4 = WORKLOAD_PROFILES["W4"]
        w4_outcomes = [
            RequestOutcome(
                req_id=f"r{i}",
                session_id="s0",
                is_warm=(i != 98 and i != 0),
                status_code=200,
                ttft_ms=250.0 if (i != 98 and i != 0) else 28000.0,
                itl_p95_ms=13.0,
                total_ms=3000.0 if (i != 98 and i != 0) else 30000.0,
                completion_tokens=64,
                recalled_tag=True,
                prompt_tokens=340000,
                cached_tokens=339000 if (i != 98 and i != 0) else 0,
            )
            for i in range(100)
        ]
        w4_timings = [
            (i * 2.0, i * 2.0 + (29.8 if i == 0 else (30.0 if i == 98 else 3.0)))
            for i in range(100)
        ]
        w4_overtake_pt = score_goodput_point(
            w4,
            offered_qps=0.50,
            outcomes=w4_outcomes,
            steady_window_s=226.0,
            steady_timings=w4_timings,
        )
        self.assertGreaterEqual(w4_overtake_pt["queue_stability_ratio"], 0.995)

        # Multi-rung W4 (65K cold 3.5s + 400K cold 28.0s + 65K warm 1.5s, 0 queue): no false fail
        w4_mixed_outcomes = []
        w4_mixed_timings = []
        for i in range(24):
            if i == 23 or i == 10:
                ptok, warm, lat = 400000, False, (28.0 if i == 23 else 27.8)
            elif i % 3 == 0:
                ptok, warm, lat = 65536, False, 3.5
            else:
                ptok, warm, lat = 65536, True, 1.5
            w4_mixed_outcomes.append(
                RequestOutcome(
                    req_id=f"m{i}",
                    session_id=f"s{i % 4}",
                    is_warm=warm,
                    status_code=200,
                    ttft_ms=(lat - 0.5) * 1000.0,
                    itl_p95_ms=13.0,
                    total_ms=lat * 1000.0,
                    completion_tokens=64,
                    recalled_tag=True,
                    prompt_tokens=ptok,
                    cached_tokens=ptok - 256 if warm else 0,
                )
            )
            w4_mixed_timings.append((i * 20.0, i * 20.0 + lat))
        w4_mixed_pt = score_goodput_point(
            w4,
            offered_qps=0.05,
            outcomes=w4_mixed_outcomes,
            steady_window_s=488.0,
            steady_timings=w4_mixed_timings,
        )
        self.assertGreaterEqual(w4_mixed_pt["queue_stability_ratio"], 0.995)

        dropped = list(ok_outcomes)
        for j in range(5):
            dropped[j] = RequestOutcome(
                req_id=f"r{j}",
                session_id="s0",
                is_warm=True,
                status_code=503,
                ttft_ms=None,
                itl_p95_ms=None,
                total_ms=100.0,
                completion_tokens=0,
                recalled_tag=False,
                error="503",
            )
        dropped_timings = [(i * 2.0, i * 2.0 + 0.5) for i in range(100)]
        dropped_pt = score_goodput_point(
            w1,
            offered_qps=0.50,
            outcomes=dropped,
            steady_window_s=198.5,
            steady_timings=dropped_timings,
        )
        self.assertLess(dropped_pt["queue_stability_ratio"], 0.98)

    def test_find_qps_knee_bisects_within_0_05_step(self) -> None:
        # True knee is at 0.62 QPS: above 0.62 QPS ITL exceeds 1.5x unloaded (20ms -> >30ms)
        def synth_eval(rate: float) -> dict[str, float | str | int]:
            itl = 20.0 if rate <= 0.62 else 33.0
            ttft = 1200.0 if rate <= 0.62 else 2600.0
            att = 0.97 if rate <= 0.62 else 0.88
            stab = 0.99 if rate <= 0.62 else 0.92
            return {
                "workload": "W4",
                "offered_qps": rate,
                "completed_qps": rate * stab,
                "queue_stability_ratio": stab,
                "slo_attainment": att,
                "goodput_qps": rate * stab * att,
                "ttft_p95_ms": ttft,
                "itl_p95_ms": itl,
            }

        seen_pts: list[float] = []
        res = find_qps_knee(
            synth_eval,
            unloaded_qps=0.05,
            coarse_rates=(0.10, 0.25, 0.50, 0.75, 1.00),
            max_step_qps=0.05,
            on_point=lambda pt, _st: seen_pts.append(float(pt["offered_qps"])),
        )
        self.assertEqual(len(seen_pts), len(res["evaluated_points"]))
        self.assertGreaterEqual(res["qps_knee"], 0.59)
        self.assertLessEqual(res["qps_knee"], 0.625)
        lo_soak, hi_soak = res["recommended_soak_qps_range"]
        self.assertAlmostEqual(lo_soak, round(0.70 * res["qps_knee"], 4))
        self.assertAlmostEqual(hi_soak, round(0.75 * res["qps_knee"], 4))

    def test_aba_drift_verdict_guards_temporal_drift(self) -> None:
        win = aba_drift_verdict(100.0, 108.0, 101.0, higher_is_better=True, noise_floor_pct=3.0)
        self.assertEqual(win["verdict"], "WIN")
        self.assertTrue(win["sign_agreement"])

        conf = aba_drift_verdict(100.0, 104.0, 112.0, higher_is_better=True, noise_floor_pct=3.0)
        self.assertEqual(conf["verdict"], "CONFOUNDED_DRIFT")
        self.assertFalse(conf["sign_agreement"])

        lat_reg = aba_drift_verdict(20.0, 23.0, 20.2, higher_is_better=False, noise_floor_pct=3.0)
        self.assertEqual(lat_reg["verdict"], "REGRESSION")

    def test_paired_and_cluster_bootstrap_ci(self) -> None:
        a = [12.0, 13.0, 12.5, 14.0, 13.5]
        b = [10.0, 11.0, 10.5, 11.5, 11.5]
        ci = paired_bootstrap_mean_ci(a, b, n_resamples=1000, seed=7)
        self.assertGreater(ci["ci_low"], 1.5)
        self.assertLess(ci["ci_high"], 2.6)

        cl = cluster_bootstrap_mean_ci(
            {"s1": [100.0, 104.0], "s2": [110.0, 112.0], "s3": [95.0, 97.0]},
            {"s1": [100.0, 102.0], "s2": [108.0, 110.0], "s3": [94.0, 96.0]},
            n_resamples=1000,
            seed=7,
        )
        self.assertEqual(cl["n_clusters"], 3.0)
        self.assertGreaterEqual(cl["estimate"], 1.0)


class TestStationarySoakAndVerdict(unittest.TestCase):
    def test_stationary_soak_bins_identical_rung_and_warm_distribution(self) -> None:
        reqs = generate_stationary_soak_bins(0.10, n_bins=12, bin_seconds=300.0, seed=99)
        by_bin: dict[int, list] = {b: [] for b in range(12)}
        home_rungs: dict[str, int] = {}
        for r in reqs:
            by_bin[r.bin_index].append(r)
            if r.session_id in home_rungs:
                self.assertEqual(r.context_tokens, home_rungs[r.session_id])
            else:
                home_rungs[r.session_id] = r.context_tokens
                self.assertEqual(r.bin_index, 0)
                self.assertFalse(r.is_warm)

        self.assertEqual(len(home_rungs), 30)
        base_rungs = sorted(x.context_tokens for x in by_bin[1])
        base_warm = sum(1 for x in by_bin[1] if x.is_warm)
        self.assertEqual(sorted(x.context_tokens for x in by_bin[0]), base_rungs)
        for b in range(2, 12):
            self.assertEqual(sorted(x.context_tokens for x in by_bin[b]), base_rungs)
            self.assertEqual(sum(1 for x in by_bin[b] if x.is_warm), base_warm)

    def test_evaluate_soak_verdict_pass_and_stale_smoke_falsifier(self) -> None:
        outcomes: list[RequestOutcome] = []
        for b in (1, 2, 10, 11):
            for j in range(20):
                outcomes.append(
                    RequestOutcome(
                        req_id=f"b{b}_{j}",
                        session_id=f"soak_sess_{j % 10:03d}",
                        is_warm=(j % 5 != 0),
                        status_code=200,
                        ttft_ms=1800.0 if b in (1, 2) else 1850.0,
                        itl_p95_ms=42.0 if b in (1, 2) else 43.5,
                        total_ms=6000.0,
                        completion_tokens=256,
                        recalled_tag=True,
                        cross_agent_leak=False,
                        bin_index=b,
                    )
                )
        telemetry = [
            {"elapsed_s": 600.0, "vm_rss_mib": 4200.0, "vm_swap_kb": 0, "min_vram_free_mib": 1024.0, "max_temp_c": 66.0, "new_xids": 0},
            {"elapsed_s": 2100.0, "vm_rss_mib": 4210.0, "vm_swap_kb": 0, "min_vram_free_mib": 980.0, "max_temp_c": 68.0, "new_xids": 0},
            {"elapsed_s": 3600.0, "vm_rss_mib": 4220.0, "vm_swap_kb": 0, "min_vram_free_mib": 950.0, "max_temp_c": 69.0, "new_xids": 0},
        ]
        soak_end = "2026-12-03T04:00:00Z"
        fresh_smokes = [
            {"passed": True, "timestamp_utc": "2026-12-03T04:01:00Z"},
            {"passed": True, "timestamp_utc": "2026-12-03T04:02:00Z"},
            {"passed": True, "timestamp_utc": "2026-12-03T04:03:00Z"},
        ]
        ok_res = evaluate_soak_verdict(
            outcomes,
            soak_end_utc=soak_end,
            telemetry_samples=telemetry,
            evictions_total=48,
            post_soak_smokes=fresh_smokes,
        )
        self.assertEqual(ok_res["verdict"], "PASS")
        self.assertTrue(all(ok_res["checks"].values()))

        # Stale pre-soak smoke timestamp MUST fail post_soak_3x_smoke_fresh
        stale_smokes = [
            {"passed": True, "timestamp_utc": "2026-12-03T03:59:59Z"},
            {"passed": True, "timestamp_utc": "2026-12-03T04:02:00Z"},
            {"passed": True, "timestamp_utc": "2026-12-03T04:03:00Z"},
        ]
        bad_res = evaluate_soak_verdict(
            outcomes,
            soak_end_utc=soak_end,
            telemetry_samples=telemetry,
            evictions_total=48,
            post_soak_smokes=stale_smokes,
        )
        self.assertEqual(bad_res["verdict"], "FAIL")
        self.assertFalse(bad_res["checks"]["post_soak_3x_smoke_fresh"])

        # Missing post-10m telemetry (daemon died at minute 8) MUST fail closed
        dead_telemetry = [
            {"elapsed_s": 120.0, "vm_rss_mib": 4200.0, "vm_swap_kb": 0, "min_vram_free_mib": 1024.0, "max_temp_c": 65.0, "new_xids": 0},
            {"elapsed_s": 480.0, "vm_rss_mib": 4205.0, "vm_swap_kb": 0, "min_vram_free_mib": 1020.0, "max_temp_c": 66.0, "new_xids": 0},
        ]
        dead_tel_res = evaluate_soak_verdict(
            outcomes,
            soak_end_utc=soak_end,
            telemetry_samples=dead_telemetry,
            evictions_total=48,
            post_soak_smokes=fresh_smokes,
        )
        self.assertEqual(dead_tel_res["verdict"], "FAIL")
        self.assertFalse(dead_tel_res["checks"]["telemetry_coverage_post_10m"])





    def test_w4_temporal_locality_h5_80_20_and_soak_bins(self) -> None:
        w4 = WORKLOAD_PROFILES["W4"]
        sched = generate_poisson_schedule(w4, 0.05, n_steady_requests=100, n_warmup_requests=30, seed=42, run_nonce="abc123")
        warm_seeds = sched[:30]
        steady = sched[30:]
        self.assertEqual(len({r.session_id for r in warm_seeds}), 30)
        self.assertTrue(all("w4_abc123_sess_" in r.session_id for r in sched))
        self.assertTrue(all(r.neutral_tag.startswith("TAG_W4_") and "abc123" not in r.neutral_tag for r in sched))
        hot_ids = {f"w4_abc123_sess_{k:03d}" for k in range(25, 30)}
        seen_hot = {r.session_id for r in steady if r.session_id in hot_ids}
        self.assertEqual(seen_hot, hot_ids)
        hot_frac = sum(1 for r in steady if r.session_id in hot_ids) / len(steady)
        self.assertAlmostEqual(hot_frac, 0.80, places=2)

        soak = generate_stationary_soak_bins(0.06, n_bins=4, bin_seconds=300.0, seed=99, run_nonce="rk1")
        b0 = [r for r in soak if r.bin_index == 0]
        b1 = [r for r in soak if r.bin_index == 1]
        self.assertEqual(len(b0), 20)
        self.assertEqual(len(b1), 20)
        self.assertTrue(all(300.0 <= r.arrival_offset_s < 600.0 for r in b1))
        self.assertTrue(all("soak_rk1_sess_" in r.session_id for r in soak))

    def test_w3_cold_turns_target_32k_and_warmup_seeds_all_rungs(self) -> None:
        w3 = WORKLOAD_PROFILES["W3"]
        sched = generate_poisson_schedule(w3, 0.10, n_steady_requests=60, n_warmup_requests=12, seed=42)
        warm_seeds = sched[:12]
        steady = sched[12:]
        self.assertEqual({r.context_tokens for r in warm_seeds}, {32768, 196608, 262144})
        self.assertTrue(all(not r.is_warm for r in warm_seeds))
        steady_cold = [r for r in steady if not r.is_warm]
        self.assertTrue(len(steady_cold) > 0)
        self.assertTrue(all(r.context_tokens == 32768 for r in steady_cold))

    def test_session_prefix_store_headroom_fence_and_epoch_rollover(self) -> None:
        store = SessionPrefixStore(prompt_scale=1.0)
        # W1 4K: headroom >= 24,576
        r_w1 = ScheduledRequest("w1_0", 0.0, "s_w1", "TAG_W1", 4096, 256, False, 128, True)
        st, _msgs, meta, _toks = store.acquire_turn_messages(r_w1)
        store.release_turn(st, meta, "ok", 0)
        self.assertGreaterEqual(st.delta_headroom_tokens, 24576)

        # W4 344K & 400K: base > 327,680 and base + headroom + max_out <= 406,528
        for idx, ctx in enumerate((344064, 400000)):
            r_w4 = ScheduledRequest(f"w4_{idx}", 0.0, f"s_w4_{idx}", "TAG_W4", ctx, 512, False, 256, True)
            st4, msgs4, meta4, _ = store.acquire_turn_messages(r_w4)
            store.release_turn(st4, meta4, "ok", 0)
            base_tok_est = len(msgs4[0]["content"].split())
            self.assertGreater(base_tok_est, 327680)
            self.assertLessEqual(base_tok_est + st4.delta_headroom_tokens + 256, 406528)

        # Exhaust headroom -> monotonic epoch rollover (kind == "cold_seed", epoch increments)
        st_roll = store._get_state("s_w1")
        epoch_before = st_roll.epoch
        st_roll.accumulated_delta_tokens = st_roll.delta_headroom_tokens - 10
        r_over = ScheduledRequest("w1_over", 1.0, "s_w1", "TAG_W1", 4096, 256, True, 128, True)
        st2, msgs2, meta2, toks2 = store.acquire_turn_messages(r_over)
        store.release_turn(st2, meta2, "rolled", toks2)
        self.assertEqual(meta2["kind"], "cold_seed")
        self.assertEqual(len(msgs2), 1)
        self.assertEqual(st2.epoch, epoch_before + 1)
        self.assertEqual(st2.accumulated_delta_tokens, 0)



    def test_run_endurance_live_end_to_end_http_mock(self) -> None:
        from unittest.mock import patch
        from benchmarks.eval_harness import agx_endurance_soak as soak_mod

        class _FakeSoakResp:
            status = 200

            def __init__(self, tag: str) -> None:
                self._lines = [
                    f'data: {{"choices":[{{"delta":{{"content":"{tag}"}}}}]}}\n'.encode("utf-8"),
                    b'data: {"choices":[{"delta":{"content":" ok"}}]}\n',
                    b'data: {"choices":[],"usage":{"prompt_tokens":1000,"prompt_tokens_details":{"cached_tokens":900}}}\n',
                    b'data: [DONE]\n',
                ]
                self._idx = 0

            def readline(self) -> bytes:
                if self._idx >= len(self._lines):
                    return b""
                out = self._lines[self._idx]
                self._idx += 1
                return out

        class _FakeSoakConn:
            sock = None

            def __init__(self, *_a, **_kw) -> None:
                self._tag = "SMOKE_0"

            def request(self, _method, _path, body=None, **_kw) -> None:
                import json as _json
                import re as _re
                payload = _json.loads(body.decode("utf-8"))
                last_txt = payload["messages"][-1]["content"]
                m = _re.search(r"\b(NEUTRAL_TAG_\d+_\d+|SMOKE_\d+)\b", last_txt)
                if m:
                    self._tag = m.group(1)

            def getresponse(self) -> _FakeSoakResp:
                return _FakeSoakResp(self._tag)

            def close(self) -> None:
                pass

        import time as _time
        base_ts = _time.time()

        class _FakeCollector:
            def __init__(self, **_kw) -> None:
                self.samples = [
                    {
                        "timestamp_epoch": base_ts + (i + 1) * 200.0,
                        "core_temps": {"0": 52.0},
                        "vram_temps": {"0": 48.0},
                        "fb_free": {"0": 1500.0},
                        "vm_rss_kb": 48000 * 1024,
                        "vm_swap_kb": 0,
                    }
                    for i in range(18)
                ]

            def start(self):
                return self

            def stop(self):
                return {
                    "collector_ok": True,
                    "pass": True,
                    "new_xids": 0,
                    "min_vram_free_mib": 1500.0,
                    "max_temp_c": 52.0,
                    "vm_swap_kb": 0,
                    "sm89_disallowed_spills": 0,
                }

        import sys as _sys
        orig_sleep = _time.sleep
        mono_state = {"t": 0.0}

        def _fast_sleep(_sec: float) -> None:
            if abs(_sec - 1.5) < 1e-6:
                orig_sleep(1.1)
            else:
                mono_state["t"] += 50.0

        def _fast_mono() -> float:
            fr = _sys._getframe(1)
            for _ in range(4):
                if fr is None:
                    break
                if fr.f_code.co_filename.endswith("agx_endurance_soak.py"):
                    return mono_state["t"]
                fr = fr.f_back
            return 0.0

        with (
            patch.object(soak_mod, "TelemetryCollector", _FakeCollector),
            patch.object(soak_mod, "wait_for_9407_drain", return_value=True),
            patch.object(
                soak_mod,
                "query_exporter_9407",
                side_effect=[
                    {"strata_conv_cache_evictions_total": 10.0},
                    {"strata_conv_cache_evictions_total": 25.0},
                ],
            ),
            patch.object(soak_mod.time, "sleep", side_effect=_fast_sleep),
            patch.object(soak_mod.time, "monotonic", side_effect=_fast_mono),
            patch("http.client.HTTPSConnection", _FakeSoakConn),
        ):
            rec = soak_mod.run_endurance_live(
                "https://127.0.0.1:18443/v1",
                "default",
                hours=1.0,
                qps=0.06,
                bin_seconds=300.0,
                insecure_tls=True,
            )
        self.assertEqual(rec["verdict"], "PASS", rec.get("checks"))


class TestAIPerfRunnerAndV79DryRun(unittest.TestCase):
    def test_session_prefix_store_untruncated_w4_and_stateful_warm_history(self) -> None:
        # Live default prompt_scale=1.0 MUST NOT truncate 344K/400K W4 prompts at 4K words,
        # and cold turn MUST seed the exact [cold_base_user, assistant_reply] prefix reused by warm turns.
        store = SessionPrefixStore(prompt_scale=1.0)
        cold_seed = ScheduledRequest(
            req_id="W4_r00000",
            arrival_offset_s=0.0,
            session_id="w4_sess_001",
            neutral_tag="TAG_W4_001_1007",
            context_tokens=344064,
            delta_tokens=512,
            is_warm=False,
            max_tokens=256,
            ignore_eos=True,
        )
        st0, msgs0, meta0, toks0 = store.acquire_turn_messages(cold_seed)
        try:
            self.assertEqual(len(msgs0), 1)
            self.assertGreater(len(msgs0[0]["content"].split()), 330000)
            seeded_user_content = msgs0[0]["content"]
        finally:
            store.release_turn(st0, meta0, "ACK seed TAG_W4_001_1007", toks0)

        warm_t1 = ScheduledRequest(
            req_id="W4_r00001",
            arrival_offset_s=1.0,
            session_id="w4_sess_001",
            neutral_tag="TAG_W4_001_1007",
            context_tokens=344064,
            delta_tokens=512,
            is_warm=True,
            max_tokens=256,
            ignore_eos=True,
        )
        st1, msgs1, meta1, toks1 = store.acquire_turn_messages(warm_t1)
        try:
            # Must carry exact [cold_seed_user, cold_seed_assistant, delta_user (~512 words)]
            self.assertEqual(len(msgs1), 3)
            self.assertEqual(msgs1[0]["content"], seeded_user_content)
            self.assertEqual(msgs1[1]["content"], "ACK seed TAG_W4_001_1007")
            self.assertLess(len(msgs1[2]["content"].split()), 600)
        finally:
            store.release_turn(st1, meta1, "ACK turn1 TAG_W4_001_1007", toks1)

        # Second warm turn on same session MUST cumulatively append onto identical prefix
        warm_t2 = ScheduledRequest(
            req_id="W4_r00002",
            arrival_offset_s=2.0,
            session_id="w4_sess_001",
            neutral_tag="TAG_W4_001_1007",
            context_tokens=344064,
            delta_tokens=384,
            is_warm=True,
            max_tokens=256,
            ignore_eos=True,
        )
        st2, msgs2, meta2, toks2 = store.acquire_turn_messages(warm_t2)
        try:
            self.assertEqual(len(msgs2), 5)
            self.assertEqual(msgs2[0]["content"], seeded_user_content)
            self.assertEqual(msgs2[3]["content"], "ACK turn1 TAG_W4_001_1007")
        finally:
            store.release_turn(st2, meta2, "ACK turn2 TAG_W4_001_1007", toks2)

        # Cold turn MUST advance epoch and re-seed a fresh >320K cold prefix
        cold_t3 = ScheduledRequest(
            req_id="W4_r00003",
            arrival_offset_s=4.0,
            session_id="w4_sess_001",
            neutral_tag="TAG_W4_001_1007",
            context_tokens=344064,
            delta_tokens=512,
            is_warm=False,
            max_tokens=256,
            ignore_eos=True,
        )
        st3, msgs3, meta3, toks3 = store.acquire_turn_messages(cold_t3)
        try:
            self.assertEqual(len(msgs3), 1)
            self.assertIn("epoch=2", msgs3[0]["content"])
            self.assertGreater(len(msgs3[0]["content"].split()), 330000)
        finally:
            store.release_turn(st3, meta3, "ACK cold2", toks3)

    def test_aiperf_parser_does_not_double_penalize_errors(self) -> None:
        w1 = WORKLOAD_PROFILES["W1"]
        # 100 requests over 100s: 80 non-error completions (completed_qps=0.80), 20 errors
        export_with_errors = {
            "records": {
                "time_to_first_token": {"unit": "ms", "p50": 150.0, "p95": 300.0, "p99": 400.0},
                "inter_token_latency": {"unit": "ms", "p50": 12.0, "p95": 18.0, "p99": 20.0},
                "request_throughput": {"avg": 0.80},
                "output_token_throughput": {"avg": 102.4},
                "request_count": {"avg": 100},
                "error_request_count": {"avg": 20},
            }
        }
        m = parse_aiperf_export_json(export_with_errors, w1, offered_qps=1.0)
        # passed = round(0.99 * 80) = 79 -> attainment = 0.79 -> goodput_qps = 0.80 * (79/80) = 0.79 (NOT 0.80 * 0.79 = 0.632)
        self.assertEqual(m["n_passed_slo"], 79)
        self.assertAlmostEqual(m["slo_attainment"], 0.79)
        self.assertAlmostEqual(m["goodput_qps"], 0.79)

    def test_aiperf_dataset_cmd_and_nanosecond_artifact_parser(self) -> None:
        w4 = WORKLOAD_PROFILES["W4"]
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            ds = write_aiperf_jsonl_dataset(
                w4,
                work / "dataset.jsonl",
                offered_qps=0.4,
                n_steady_requests=40,
                n_warmup_requests=10,
                seed=11,
                prompt_scale=0.002,
            )
            self.assertEqual(ds["total_records"], 70)  # max(10, 30) + 40
            self.assertGreaterEqual(ds["deep_gt_320k_fraction"], 0.30)
            first_conv = json.loads((work / "dataset.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("session_id", first_conv)
            self.assertIsInstance(first_conv.get("turns"), list)
            self.assertGreaterEqual(len(first_conv["turns"]), 1)

            cmd = build_aiperf_docker_command(
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                profile=w4,
                offered_qps=0.4,
                steady_requests=40,
                warmup_requests=10,
                mount_dir=work,
            )
            self.assertIn("ignore_eos:true", cmd)
            self.assertIn("--no-server-metrics", cmd)
            self.assertIn("--cap-drop", cmd)
            self.assertIn("no-new-privileges", cmd)
            self.assertIn("--pids-limit", cmd)
            insecure_cmd = build_aiperf_docker_command(
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                profile=w4,
                offered_qps=0.4,
                steady_requests=40,
                warmup_requests=10,
                mount_dir=work,
                insecure_tls=True,
            )
            self.assertIn("AIPERF_HTTP_SSL_VERIFY=false", insecure_cmd)
            self.assertIn('if [ -n "${OPENAI_API_KEY:-}" ]; then exec aiperf profile --api-key "$OPENAI_API_KEY" "$@";', " ".join(cmd))
            self.assertIn("/tmp/combined-ca.crt", " ".join(cmd))
            self.assertNotIn("8096", " ".join(cmd))
            self.assertEqual(cmd[cmd.index("--url") + 1], "https://127.0.0.1:18443")
            tok_idx = cmd.index("--tokenizer")
            self.assertEqual(cmd[tok_idx + 1], "Qwen/Qwen2.5-7B-Instruct")

            custom_cmd = build_aiperf_docker_command(
                base_url="https://127.0.0.1:18443/v1",
                model="strata/qwen",
                profile=w4,
                offered_qps=0.4,
                steady_requests=40,
                warmup_requests=10,
                mount_dir=work,
                tokenizer="Qwen/Qwen3-32B",
            )
            self.assertEqual(custom_cmd[custom_cmd.index("--tokenizer") + 1], "Qwen/Qwen3-32B")

            with self.assertRaisesRegex(ValueError, "8096"):
                build_aiperf_docker_command(
                    base_url="http://127.0.0.1:8096/v1",
                    model="default",
                    profile=w4,
                    offered_qps=0.4,
                    steady_requests=40,
                    warmup_requests=10,
                    mount_dir=work,
                )

            # Simulate AIPerf export in nanoseconds + run_aiperf_profile with stubbed subprocess runner
            art_dir = work / "artifacts"
            art_dir.mkdir(parents=True, exist_ok=True)
            fake_export = {
                "records": {
                    "time_to_first_token": {"unit": "ns", "p50": 1_200_000_000.0, "p95": 2_400_000_000.0, "p99": 3_100_000_000.0},
                    "inter_token_latency": {"unit": "ns", "p50": 32_000_000.0, "p95": 44_000_000.0, "p99": 52_000_000.0},
                    "request_throughput": {"avg": 0.398},
                    "output_token_throughput": {"avg": 101.8},
                    "request_count": {"avg": 100},
                    "error_request_count": {"avg": 0},
                }
            }
            (art_dir / "profile_export_aiperf.json").write_text(json.dumps(fake_export), encoding="utf-8")

            captured_argv: list[str] = []

            def fake_runner(argv: list[str], **kwargs):
                captured_argv.extend(argv)
                return subprocess.CompletedProcess(argv, 0, stdout="ok", stderr="")

            metrics = run_aiperf_profile(
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                profile=w4,
                offered_qps=0.40,
                work_dir=work,
                steady_requests=100,
                warmup_requests=20,
                prompt_scale=0.002,
                api_key="NEVER_IN_ARGV_TOKEN_XYZ",
                runner=fake_runner,
            )
            self.assertNotIn("NEVER_IN_ARGV_TOKEN_XYZ", " ".join(captured_argv))
            self.assertIn("--env-file", captured_argv)
            self.assertAlmostEqual(metrics["ttft_p95_ms"], 2400.0)
            self.assertAlmostEqual(metrics["itl_p95_ms"], 44.0)
            self.assertGreaterEqual(metrics["slo_attainment"], 0.95)

            receipt = build_receipt_v1(
                git_sha="abcdef123456",
                binary_sha256="off_box_http",
                config_sha256="off_box_http",
                hardware_coord="4x_rtx4090_gpustack_gateway",
                regime={"concurrency": 28, "prompt_len": 409600, "ignore_eos": True, "temp": 0.0, "seed": 42, "flags_active": ["workload=W4"]},
                metrics=metrics,
                statistical_tests={},
                hardware_safety={"new_xids": 0, "min_vram_free_mib": 600, "max_temp_c": 0.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0},
                verdict="PASS",
            )
            self.assertEqual(receipt["schema_version"], RECEIPT_SCHEMA_VERSION)
            _dt.datetime.fromisoformat(receipt["timestamp_utc"].replace("Z", "+00:00"))


    def test_parse_aiperf_real_nested_jsonl_filters_warmup_and_computes_stability(self) -> None:
        from benchmarks.serving_eval.aiperf_w1_w4_runner import parse_aiperf_export_jsonl
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            jsonl_path = work / "profile_export.jsonl"
            rows = [
                {
                    "metadata": {
                        "benchmark_phase": "warmup",
                        "request_start_ns": 1000_000_000_000,
                        "request_end_ns": 1001_000_000_000,
                    },
                    "metrics": {
                        "time_to_first_token": {"value": 99999.0, "unit": "ms"},
                        "inter_token_latency": {"value": 5.0, "unit": "ms"},
                        "usage_prompt_tokens": {"value": 3000, "unit": "tokens"},
                        "usage_prompt_cache_read_tokens": {"value": 0, "unit": "tokens"},
                    },
                },
                {
                    "metadata": {
                        "benchmark_phase": "profiling",
                        "request_start_ns": 2000_000_000_000,
                        "request_end_ns": 2000_500_000_000,
                    },
                    "metrics": {
                        "time_to_first_token": {"value": 320.0, "unit": "ms"},
                        "inter_token_latency": {"value": 7.5, "unit": "ms"},
                        "usage_prompt_tokens": {"value": 4000, "unit": "tokens"},
                        "usage_prompt_cache_read_tokens": {"value": 3800, "unit": "tokens"},
                    },
                },
                {
                    "metadata": {
                        "benchmark_phase": "profiling",
                        "request_start_ns": 2002_000_000_000,
                        "request_end_ns": 2002_400_000_000,
                    },
                    "metrics": {
                        "time_to_first_token": {"value": 950.0, "unit": "ms"},
                        "inter_token_latency": {"value": 8.0, "unit": "ms"},
                        "usage_prompt_tokens": {"value": 4000, "unit": "tokens"},
                        "usage_prompt_cache_read_tokens": {"value": 0, "unit": "tokens"},
                    },
                },
            ]
            jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            parsed = parse_aiperf_export_jsonl(jsonl_path)
            self.assertEqual(len(parsed), 2)
            self.assertTrue(parsed[0]["is_warm"])
            self.assertFalse(parsed[1]["is_warm"])
            self.assertAlmostEqual(parsed[0]["ttft_ms"], 320.0)
            self.assertAlmostEqual(parsed[1]["ttft_ms"], 950.0)

            res = parse_aiperf_export_json(
                {
                    "records": {
                        "time_to_first_token": {"unit": "ms", "p50": 320.0, "p95": 950.0, "p99": 950.0},
                        "inter_token_latency": {"unit": "ms", "p50": 7.5, "p95": 8.0, "p99": 8.0},
                        "request_throughput": {"avg": 0.44},
                        "request_count": {"avg": 2},
                        "error_request_count": {"avg": 0},
                    },
                    "per_request_outcomes": parsed,
                },
                WORKLOAD_PROFILES["W1"],
                offered_qps=0.50,
            )
            self.assertEqual(res["n_steady"], 2)
            self.assertEqual(res["n_passed_slo"], 2)
            self.assertGreaterEqual(res["queue_stability_ratio"], 0.99)
            self.assertIn("realized_offered_qps", res)
            self.assertIn("arr_span_s", res)
            self.assertIn("dep_span_s", res)

            # S-AP1: missing inter_token_latency fails closed to 1e9
            jsonl_missing_itl = work / "missing_itl.jsonl"
            bad_row = {
                "metadata": {"benchmark_phase": "profiling"},
                "metrics": {
                    "time_to_first_token": {"value": 200.0, "unit": "ms"},
                    "usage_prompt_tokens": {"value": 4000, "unit": "tokens"},
                    "usage_prompt_cache_read_tokens": {"value": 3800, "unit": "tokens"},
                },
            }
            jsonl_missing_itl.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
            parsed_bad = parse_aiperf_export_jsonl(jsonl_missing_itl)
            self.assertEqual(parsed_bad[0]["itl_p95_ms"], 1e9)


    def test_parse_artifact_preserves_live_hw_safety_and_enforces_stability_and_5xx(self) -> None:
        from benchmarks.serving_eval.aiperf_w1_w4_runner import main as aiperf_main
        from tools.eval_core.receipt_schema import validate_eval_receipt

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            export_json = work / "profile_export_aiperf.json"
            export_jsonl = work / "profile_export.jsonl"
            out_receipt = work / "aiperf_w2.json"

            export_json.write_text(
                json.dumps({
                    "records": {
                        "time_to_first_token": {"unit": "ms", "p50": 400.0, "p95": 900.0, "p99": 1000.0},
                        "inter_token_latency": {"unit": "ms", "p50": 8.0, "p95": 15.0, "p99": 18.0},
                        "request_throughput": {"avg": 0.38},
                        "request_count": {"avg": 2},
                    }
                }),
                encoding="utf-8",
            )
            jsonl_rows = [
                {
                    "metadata": {"benchmark_phase": "profiling", "request_start_ns": 1000_000_000_000, "request_end_ns": 1000_500_000_000},
                    "metrics": {
                        "time_to_first_token": {"value": 400.0, "unit": "ms"},
                        "inter_token_latency": {"value": 8.0, "unit": "ms"},
                        "usage_prompt_tokens": {"value": 64000, "unit": "tokens"},
                        "usage_prompt_cache_read_tokens": {"value": 63000, "unit": "tokens"},
                    },
                },
                {
                    "metadata": {"benchmark_phase": "profiling", "request_start_ns": 1002_000_000_000, "request_end_ns": 1002_500_000_000},
                    "metrics": {
                        "time_to_first_token": {"value": 500.0, "unit": "ms"},
                        "inter_token_latency": {"value": 9.0, "unit": "ms"},
                        "usage_prompt_tokens": {"value": 64000, "unit": "tokens"},
                        "usage_prompt_cache_read_tokens": {"value": 63000, "unit": "tokens"},
                    },
                },
            ]
            export_jsonl.write_text("\n".join(json.dumps(r) for r in jsonl_rows) + "\n", encoding="utf-8")
            out_receipt.write_text(
                json.dumps({
                    "schema_version": "agx-eval-receipt/v1",
                    "timestamp_utc": "2026-12-07T11:20:00Z",
                    "git_sha": "db1b967",
                    "hardware_safety": {
                        "collector_ok": True,
                        "pass": True,
                        "new_xids": 0,
                        "min_vram_free_mib": 855.0,
                        "max_temp_c": 48.0,
                        "vm_swap_kb": 0,
                        "sm89_disallowed_spills": 0,
                    },
                }),
                encoding="utf-8",
            )
            rc = aiperf_main([
                "--mode", "parse-artifact",
                "--workload", "W2",
                "--qps", "0.38",
                "--export-json", str(export_json),
                "--output", str(out_receipt),
            ])
            self.assertEqual(rc, 0)
            rescored = json.loads(out_receipt.read_text(encoding="utf-8"))
            self.assertEqual(rescored["verdict"], "PASS")
            self.assertEqual(rescored["timestamp_utc"], "2026-12-07T11:20:00Z")
            self.assertEqual(rescored["git_sha"], "db1b967")
            self.assertEqual(rescored["hardware_safety"]["max_temp_c"], 48.0)
            validate_eval_receipt(rescored, enforce_safety_pass=True)

            # V-AP3: cancelled JSONL row -> http_5xx == 1 and verdict == FAIL
            jsonl_rows[1]["metadata"]["was_cancelled"] = True
            export_jsonl.write_text("\n".join(json.dumps(r) for r in jsonl_rows) + "\n", encoding="utf-8")
            rc_fail = aiperf_main([
                "--mode", "parse-artifact",
                "--workload", "W2",
                "--qps", "0.38",
                "--export-json", str(export_json),
                "--output", str(out_receipt),
            ])
            self.assertEqual(rc_fail, 1)
            failed = json.loads(out_receipt.read_text(encoding="utf-8"))
            self.assertEqual(failed["verdict"], "FAIL")
            self.assertEqual(failed["metrics"]["http_5xx"], 1)

    def test_aiperf_ca_cert_mount_and_env_file(self) -> None:
        w4 = WORKLOAD_PROFILES["W4"]
        fake_export = {
            "records": {
                "time_to_first_token": {"unit": "ms", "p50": 100.0, "p95": 200.0, "p99": 300.0},
                "inter_token_latency": {"unit": "ms", "p50": 10.0, "p95": 20.0, "p99": 30.0},
                "request_throughput": {"avg": 0.4},
                "output_token_throughput": {"avg": 100.0},
                "request_count": {"avg": 10},
                "error_request_count": {"avg": 0},
            }
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ca_file = root / "caddy-root.crt"
            ca_file.write_text("-----BEGIN CERTIFICATE-----\nFAKECA\n-----END CERTIFICATE-----\n", encoding="utf-8")

            for mode in ("explicit", "env"):
                work = root / f"work_{mode}"
                art_dir = work / "artifacts"
                art_dir.mkdir(parents=True, exist_ok=True)
                (art_dir / "profile_export_aiperf.json").write_text(json.dumps(fake_export), encoding="utf-8")

                observed_env: list[str] = []
                observed_argv: list[str] = []

                def fake_runner(argv: list[str], **kwargs):
                    observed_argv.extend(argv)
                    env_idx = argv.index("--env-file")
                    observed_env.append(Path(argv[env_idx + 1]).read_text(encoding="utf-8"))
                    return subprocess.CompletedProcess(argv, 0, stdout="ok", stderr="")

                prev_env = os.environ.get("AGX_GATEWAY_CA_CERT")
                try:
                    if mode == "env":
                        os.environ["AGX_GATEWAY_CA_CERT"] = str(ca_file)
                        ca_arg = None
                    else:
                        os.environ.pop("AGX_GATEWAY_CA_CERT", None)
                        ca_arg = ca_file

                    run_aiperf_profile(
                        base_url="https://127.0.0.1:18443/v1",
                        model="default",
                        profile=w4,
                        offered_qps=0.40,
                        work_dir=work,
                        steady_requests=10,
                        warmup_requests=2,
                        prompt_scale=0.002,
                        ca_cert_path=ca_arg,
                        runner=fake_runner,
                    )
                finally:
                    if prev_env is None:
                        os.environ.pop("AGX_GATEWAY_CA_CERT", None)
                    else:
                        os.environ["AGX_GATEWAY_CA_CERT"] = prev_env

                copied_ca = work / "gateway-ca.crt"
                self.assertTrue(copied_ca.is_file())
                copied_text = copied_ca.read_text(encoding="utf-8")
                self.assertIn(ca_file.read_text(encoding="utf-8").strip(), copied_text)
                self.assertGreater(copied_text.count("-----BEGIN CERTIFICATE-----"), 1)
                self.assertIn("--env-file", observed_argv)
                self.assertIn("SSL_CERT_FILE=/work/gateway-ca.crt", observed_env[0])
                self.assertIn("REQUESTS_CA_BUNDLE=/work/gateway-ca.crt", observed_env[0])

            with self.assertRaises(FileNotFoundError):
                run_aiperf_profile(
                    base_url="https://127.0.0.1:18443/v1",
                    model="default",
                    profile=w4,
                    offered_qps=0.40,
                    work_dir=root / "work_missing",
                    steady_requests=10,
                    warmup_requests=2,
                    prompt_scale=0.002,
                    ca_cert_path=root / "does-not-exist.crt",
                    runner=lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, stdout="", stderr=""),
                )



if __name__ == "__main__":
    unittest.main()
