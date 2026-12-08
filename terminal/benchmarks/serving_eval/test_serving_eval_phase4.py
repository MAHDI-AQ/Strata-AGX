#!/usr/bin/env python3
"""Offline unit tests for Phase 4 serving_eval upgrades."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_BENCH_ROOT = Path(__file__).resolve().parents[2]
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from benchmarks.eval_harness.showcase_charts import _extract_prefill_curve
from benchmarks.serving_eval.agx_cold_prefill_curve import run_cold_prefill_curve
from benchmarks.serving_eval.agx_stateful_goodput_sweep import (
    WORKLOAD_PROFILES,
    RequestOutcome,
    is_knee_admissible,
    main as sweep_main,
    score_goodput_point,
)
from benchmarks.serving_eval.agx_suite_a_plusplus import (
    main as suite_a_main,
    run_base_clone_probe,
)
from benchmarks.serving_eval.agx_wakeup_kv_fidelity import run_wakeup_kv_fidelity_probe
from benchmarks.serving_eval.aiperf_w1_w4_runner import (
    build_aiperf_docker_command,
    parse_aiperf_export_json,
    parse_aiperf_export_jsonl,
    write_aiperf_jsonl_dataset,
)


class _DummyCollector:
    def start(self) -> None:
        return None

    def stop(self) -> dict[str, object]:
        return {
            "collector_ok": True,
            "pass": True,
            "max_temp_c": 62.0,
            "new_xids": 0,
            "min_vram_free_mib": 2048,
            "vm_swap_kb": 0,
        }


class TestServingEvalPhase4(unittest.TestCase):
    def test_base_clone_32way_pass_and_empty_content_fail_closed(self) -> None:
        def _ok_req(msgs, sid):
            last = msgs[-1]["content"]
            tag = last.split("exact tag ")[-1].rstrip(".")
            return {
                "status_code": 200,
                "text": tag,
                "content_text": tag,
                "finish_reason": "stop",
                "empty_content": False,
                "ttft_ms": 120.0,
                "cached_tokens": 1000 if "_w" in sid else 0,
                "error": None,
            }

        ok_receipt = run_base_clone_probe(
            base_url="http://127.0.0.1:8080/v1",
            model="default",
            ways=32,
            base_tokens=1024,
            run_nonce="t32",
            request_fn=_ok_req,
            collector_factory=_DummyCollector,
        )
        self.assertEqual(ok_receipt["verdict"], "PASS")
        self.assertEqual(ok_receipt["metrics"]["empty_content_count"], 0)
        self.assertTrue(ok_receipt["metrics"]["checks"]["zero_empty_content"])

        def _empty_req(msgs, sid):
            if "_w3" in sid:
                return {
                    "status_code": 200,
                    "text": "",
                    "content_text": "",
                    "finish_reason": "stop",
                    "empty_content": True,
                    "ttft_ms": 120.0,
                    "cached_tokens": 1000,
                    "error": None,
                }
            return _ok_req(msgs, sid)

        bad_receipt = run_base_clone_probe(
            base_url="http://127.0.0.1:8080/v1",
            model="default",
            ways=4,
            base_tokens=1024,
            run_nonce="te",
            request_fn=_empty_req,
            collector_factory=_DummyCollector,
        )
        self.assertEqual(bad_receipt["verdict"], "FAIL")
        self.assertEqual(bad_receipt["metrics"]["empty_content_count"], 1)
        self.assertFalse(bad_receipt["metrics"]["checks"]["zero_empty_content"])
        self.assertEqual(
            suite_a_main(["--mode", "dry-plan", "--base-clone-ways", "32", "--base-clone-tokens", "358400"]),
            0,
        )

    def test_wakeup_kv_fidelity_pass_and_fail_modes(self) -> None:
        def _ok_wake(msgs, sid):
            if sid.endswith("_target"):
                if len(msgs) == 2:
                    return {"status_code": 200, "content_text": "OK WAKEUP_NEEDLE_wk1_TARGET", "finish_reason": "stop", "ttft_ms": 500.0, "cached_tokens": 0, "prompt_tokens": 1024, "error": None}
                return {"status_code": 200, "content_text": "WAKEUP_NEEDLE_wk1_TARGET", "finish_reason": "stop", "ttft_ms": 150.0, "cached_tokens": 900, "prompt_tokens": 1050, "error": None}
            idx = sid.split("_park_")[-1]
            return {"status_code": 200, "content_text": f"WAKEUP_NEEDLE_wk1_PARK_{idx}", "finish_reason": "stop", "ttft_ms": 50.0, "cached_tokens": 0, "prompt_tokens": 512, "error": None}

        res_ok = run_wakeup_kv_fidelity_probe(
            base_url="http://127.0.0.1:8080/v1",
            model="default",
            target_tokens=1024,
            park_sessions=26,
            park_tokens=512,
            run_nonce="wk1",
            request_fn=_ok_wake,
            collector_factory=_DummyCollector,
        )
        self.assertEqual(res_ok["verdict"], "PASS")
        self.assertTrue(res_ok["metrics"]["checks"]["wake_cached_tokens_gt_zero"])

        def _cold_wake(msgs, sid):
            out = _ok_wake(msgs, sid)
            if sid.endswith("_target") and len(msgs) > 2:
                out["cached_tokens"] = 0
            return out

        res_cold = run_wakeup_kv_fidelity_probe(
            base_url="http://127.0.0.1:8080/v1",
            model="default",
            target_tokens=1024,
            park_sessions=26,
            park_tokens=512,
            run_nonce="wk1",
            request_fn=_cold_wake,
            collector_factory=_DummyCollector,
        )
        self.assertEqual(res_cold["verdict"], "FAIL")
        self.assertFalse(res_cold["metrics"]["checks"]["wake_cached_tokens_gt_zero"])

    def test_stateful_goodput_w4_512k_and_empty_content(self) -> None:
        w4_512k = WORKLOAD_PROFILES["W4_512K"]
        self.assertEqual(w4_512k.session_pool_size, 32)
        self.assertIn(512000, w4_512k.context_rungs_tokens)
        self.assertEqual(
            sweep_main([
                "--mode", "dry-plan",
                "--workload", "W4_512K",
                "--session-pool-size", "32",
                "--context-rungs", "65536,196608,262144,358400,512000",
            ]),
            0,
        )
        outcomes = [
            RequestOutcome("r0", "s0", True, 200, 100.0, 10.0, 500.0, 32, empty_content=False),
            RequestOutcome("r1", "s1", True, 200, 100.0, 10.0, 500.0, 0, empty_content=True),
        ]
        pt = score_goodput_point(w4_512k, 0.5, outcomes)
        self.assertEqual(pt["empty_content_count"], 1)
        self.assertEqual(pt["n_passed_slo"], 1)
        self.assertFalse(is_knee_admissible(pt, pt))

    def test_aiperf_w4_512k_concurrency_and_empty_content(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ds_path = tmp / "dataset.jsonl"
            meta = write_aiperf_jsonl_dataset(
                WORKLOAD_PROFILES["W4_512K"],
                ds_path,
                n_steady_requests=6,
                n_warmup_requests=4,
                prompt_scale=0.01,
            )
            self.assertEqual(meta["workload"], "W4_512K")
            cmd = build_aiperf_docker_command(
                base_url="http://127.0.0.1:8080/v1",
                model="default",
                profile=WORKLOAD_PROFILES["W4_512K"],
                offered_qps=0.5,
                steady_requests=6,
                warmup_requests=4,
                mount_dir=tmp,
                tokenizer="builtin",
                concurrency=32,
            )
            self.assertIn("--concurrency", cmd)
            self.assertIn("32", cmd)
            self.assertIn("--tokenizer", cmd)
            self.assertIn("builtin", cmd)

            jsonl_p = tmp / "profile_export.jsonl"
            jsonl_p.write_text(
                "\n".join([
                    json.dumps({
                        "status_code": 200,
                        "cached_tokens": 100,
                        "prompt_tokens": 200,
                        "ttft_ms": 100.0,
                        "itl_p95_ms": 10.0,
                        "finish_reason": "stop",
                        "content": "hello",
                    }),
                    json.dumps({
                        "status_code": 200,
                        "cached_tokens": 100,
                        "prompt_tokens": 200,
                        "ttft_ms": 100.0,
                        "itl_p95_ms": 10.0,
                        "finish_reason": "stop",
                        "content": "",
                    }),
                ]) + "\n",
                encoding="utf-8",
            )
            rows = parse_aiperf_export_jsonl(jsonl_p)
            self.assertEqual(len(rows), 2)
            self.assertFalse(rows[0]["empty_content"])
            self.assertTrue(rows[1]["empty_content"])
            parsed = parse_aiperf_export_json(
                {
                    "request_count": {"avg": 2},
                    "error_request_count": {"avg": 0},
                    "request_throughput": {"avg": 0.5},
                    "output_token_throughput": {"avg": 10.0},
                    "time_to_first_token": {"p50": 100.0, "p95": 100.0, "p99": 100.0},
                    "inter_token_latency": {"p50": 10.0, "p95": 10.0, "p99": 10.0},
                    "per_request_outcomes": rows,
                },
                WORKLOAD_PROFILES["W4_512K"],
                offered_qps=0.5,
            )
            self.assertEqual(parsed["empty_content_count"], 1)
            self.assertAlmostEqual(parsed["slo_attainment"], 0.5)

    def test_cold_prefill_curve_and_showcase_compat(self) -> None:
        def _cold_req(msgs, sid):
            return {
                "status_code": 200,
                "content_text": "OK",
                "finish_reason": "stop",
                "empty_content": False,
                "ttft_ms": 100.0,
                "cached_tokens": 0,
                "prompt_tokens": 4096,
                "error": None,
            }

        receipt = run_cold_prefill_curve(
            base_url="http://127.0.0.1:8080/v1",
            model="default",
            rungs=(4096, 16384),
            reps=2,
            run_nonce="cp1",
            request_fn=_cold_req,
            collector_factory=_DummyCollector,
        )
        self.assertEqual(receipt["verdict"], "PASS")
        rungs = receipt["metrics"]["prefill_curve"]["rungs"]
        self.assertEqual(len(rungs), 2)
        for r in rungs:
            r["vanilla_tok_s"] = 1000.0
        pts, _ = _extract_prefill_curve(receipt["metrics"])
        self.assertEqual(len(pts), 2)
        self.assertEqual(pts[0]["label"], "4K")


if __name__ == "__main__":
    unittest.main()
