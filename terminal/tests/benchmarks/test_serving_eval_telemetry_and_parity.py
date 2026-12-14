"""Offline unit tests for telemetry collector, :9407 exporter, logprobs compat, Tier-2 shadow admission, and goodput/soak."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.eval_core import receipt_schema, strata_metrics_exporter, telemetry_collector
from benchmarks.eval_harness import agx_endurance_soak, parity_native_vs_agx
from benchmarks.serving_eval import agx_stateful_goodput_sweep as goodput
from benchmarks.serving_eval import agx_suite_a_plusplus as suite_a
from benchmarks.serving_eval import aiperf_w1_w4_runner as aiperf
from serve import server as strata_server
from serve.server_parts.openai_api import openai_collect


_SAMPLE_9405 = """
vram_temp_celsius{gpu="0"} 52.0
vram_temp_celsius{gpu="1"} 54.0
gpu_core_temp_celsius{gpu="0"} 49.0
gpu_core_temp_celsius{gpu="1"} 51.0
"""

_SAMPLE_19400 = """
DCGM_FI_DEV_FB_FREE{gpu="0"} 2400
DCGM_FI_DEV_FB_FREE{gpu="1"} 833
DCGM_FI_DEV_XID_ERRORS{gpu="0"} 43
DCGM_FI_DEV_XID_ERRORS{gpu="1"} 31
"""

_SAMPLE_9406 = """
pcie_throughput_mb_s{gpu="0",direction="rx"} 12.5
"""

_SAMPLE_9407 = """
strata_live_queued 0
strata_live_waiting 0
strata_live_admitting 0
strata_live_running 0
strata_engine_vram_free_min_mib 2048.0
strata_conv_cache_evictions_total 3
"""


class TestTelemetryAndExporter(unittest.TestCase):
    def _healthy_fetch(self, url: str, timeout: float) -> str:
        if ":9405" in url:
            return _SAMPLE_9405
        if ":19400" in url:
            return _SAMPLE_19400
        if ":9406" in url:
            return _SAMPLE_9406
        if ":9407" in url:
            return _SAMPLE_9407
        raise RuntimeError(f"unexpected url {url}")

    def test_collector_passes_with_sticky_dcgm_xids_and_zero_journal_xids(self) -> None:
        hw = telemetry_collector.collect_hardware_safety(
            duration_s=0.0,
            fetch_fn=self._healthy_fetch,
            proc_reader=lambda: {"pid": 1234, "vm_rss_kb": 4096 * 1024, "vm_swap_kb": 0, "cgroup_memory_high": "max"},
            journalctl_fn=lambda _a, _b: (True, []),
        )
        self.assertTrue(hw["collector_ok"])
        self.assertTrue(hw["pass"])
        self.assertEqual(hw["xid"]["journalctl_new_xids"], 0)
        self.assertEqual(hw["xid"]["dcgm_sticky_snapshot"], [43, 31])
        self.assertEqual(hw["max_temp_c"], 54.0)
        self.assertEqual(hw["min_vram_free_mib"], 833.0)
        receipt_schema.validate_eval_receipt(
            receipt_schema.build_eval_receipt(
                git_sha="7a724cf",
                binary_sha256="off_box_http",
                config_sha256="off_box_http",
                hardware_coord="4x_rtx4090",
                regime={"concurrency": 8, "prompt_len": 1024, "ignore_eos": True, "temp": 0.0, "seed": 1, "flags_active": []},
                metrics={},
                statistical_tests={},
                hardware_safety=hw,
                verdict="PASS",
            ),
            enforce_safety_pass=True,
        )

    def test_collector_fails_closed_on_dead_scrape_zero_temp_xid_or_swap(self) -> None:
        bad_hw = telemetry_collector.collect_hardware_safety(
            duration_s=0.0,
            fetch_fn=lambda url, _t: "" if ":9405" in url else _SAMPLE_19400,
            proc_reader=lambda: {"pid": 1234, "vm_rss_kb": 1024, "vm_swap_kb": 512, "cgroup_memory_high": "68719476736"},
            journalctl_fn=lambda _a, _b: (True, ["NVRM: Xid (PCI:0000:04:00): 79"]),
        )
        self.assertFalse(bad_hw["collector_ok"])
        self.assertFalse(bad_hw["pass"])
        self.assertEqual(bad_hw["new_xids"], 1)
        self.assertEqual(bad_hw["max_temp_c"], 0.0)
        with self.assertRaises(receipt_schema.ReceiptValidationError):
            receipt_schema.validate_eval_receipt(
                receipt_schema.build_eval_receipt(
                    git_sha="7a724cf",
                    binary_sha256="off_box_http",
                    config_sha256="off_box_http",
                    hardware_coord="4x_rtx4090",
                    regime={"concurrency": 8, "prompt_len": 1024, "ignore_eos": True, "temp": 0.0, "seed": 1, "flags_active": []},
                    metrics={},
                    statistical_tests={},
                    hardware_safety=bad_hw,
                    verdict="PASS",
                ),
                enforce_safety_pass=True,
            )


    def test_collector_ssh_host_probe_and_journalctl(self) -> None:
        import json
        import subprocess

        seen_cmds: list[list[str]] = []

        def _fake_ssh_run(cmd, **_kwargs):
            seen_cmds.append(list(cmd))
            if "journalctl" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            payload = {
                "metrics": {
                    "http://127.0.0.1:9405/metrics": _SAMPLE_9405,
                    "http://127.0.0.1:19400/metrics": _SAMPLE_19400,
                    "http://127.0.0.1:9406/metrics": _SAMPLE_9406,
                    "http://127.0.0.1:9407/metrics": _SAMPLE_9407,
                },
                "metrics_errors": {},
                "proc": {"pid": 4321, "vm_rss_kb": 1024000, "vm_swap_kb": 0, "cgroup_memory_high": "max"},
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        hw = telemetry_collector.collect_hardware_safety(
            duration_s=0.0,
            ssh_host="lab-host",
            ssh_runner=_fake_ssh_run,
        )
        self.assertTrue(hw["collector_ok"])
        self.assertTrue(hw["pass"])
        self.assertEqual(hw["max_temp_c"], 54.0)
        self.assertEqual(hw["min_vram_free_mib"], 833.0)
        self.assertEqual(hw["xid"]["journalctl_new_xids"], 0)
        self.assertTrue(any("ssh" == c[0] and "lab-host" in c for c in seen_cmds))
        self.assertTrue(any("journalctl" in c for c in seen_cmds))

    def test_exporter_9407_renders_all_additive_gauges(self) -> None:
        payload = {
            "totals": {"requests": 42},
            "requests": [{"finish": "stop"}, {"finish": "error"}],
            "kv_pool": {"l1_active_tokens": 1000, "l1_total_tokens": 327680},
            "engine": {"vram_free_mib": 2101},
            "live": {"queued": 1, "waiting": 2, "admitting": 1, "running": 4},
            "conversation_cache": {"evictions": 7, "parks": 12, "restores": 9},
            "session_tiers": {"vram": 4, "ram": 10, "nvme": 20},
            "hardware": {"gpus": [{"index": 0, "mem_total": 25757220864, "mem_used": 23167303680}]},
        }
        prom = strata_metrics_exporter.render_prometheus_metrics(payload)
        for expected in (
            "strata_requests_total 42",
            "strata_requests_failed_total 1",
            "strata_exporter_scrape_ok 1",
            "strata_live_queued 1",
            "strata_live_waiting 2",
            "strata_live_admitting 1",
            "strata_live_running 4",
            "strata_engine_vram_free_min_mib 2101.0",
            'strata_engine_vram_free_mib{gpu="0"}',
            "strata_conv_cache_evictions_total 7",
            "strata_conv_cache_parks_total 12",
            "strata_conv_cache_restores_total 9",
            'strata_session_tier_count{tier="vram"} 4',
            'strata_session_tier_count{tier="ram"} 10',
            'strata_session_tier_count{tier="nvme"} 20',
        ):
            self.assertIn(expected, prom)


class TestLogprobsLayer1Parity(unittest.TestCase):
    def _run_openai_chunks(self, compat_flag: str) -> dict:
        class _FakeLP:
            def spell(self, _engine, text):
                return [{"token": text, "logprob": -0.1, "bytes": list(text.encode("utf-8")), "top_logprobs": [{"token": text, "logprob": -0.1}]}]

        events = [
            ("event", strata_server.Event("reasoning", "think")),
            ("event", strata_server.Event("content", "ans")),
            ("done", {"finish": "stop", "completion_tokens": 2, "prompt_tokens": 4, "reused": 0}),
        ]
        svc = SimpleNamespace(
            engine=SimpleNamespace(gen=1),
            model_for=lambda _req: "default",
            run=lambda *_a, **_kw: iter(events),
        )
        req = {"logprobs": True, "top_logprobs": 5}
        with patch.dict(os.environ, {"STRATA_LOGPROBS_OPENAI_COMPAT": compat_flag}):
            with patch.object(strata_server, "LogprobEntries", return_value=_FakeLP()):
                chunks = list(strata_server.openai_chunks(svc, req, [1, 2, 3, 4], True, None, 2, threading.Event(), run=iter(events)))
        return openai_collect([c for c in chunks if c is not None])

    def test_logprobs_compat_flag_0_and_1(self) -> None:
        off_res = self._run_openai_chunks("0")
        self.assertEqual(len(off_res["choices"][0]["logprobs"]["content"]), 1)
        self.assertEqual(off_res["choices"][0]["logprobs"]["content"][0]["token"], "ans")
        self.assertEqual(len(off_res["choices"][0]["logprobs"]["reasoning_content"]), 1)

        on_res = self._run_openai_chunks("1")
        self.assertEqual([x["token"] for x in on_res["choices"][0]["logprobs"]["content"]], ["think", "ans"])
        self.assertEqual([x["token"] for x in on_res["choices"][0]["logprobs"]["reasoning_content"]], ["think"])

    def test_parity_native_vs_agx_fallback_and_zero_tokens_fail(self) -> None:
        empty_rep = parity_native_vs_agx.compare_greedy_outputs(
            [{"text": "a", "logprobs": []}],
            [{"text": "a", "logprobs": [], "logprobs_source_field": "none"}],
        )
        self.assertEqual(empty_rep["total_aligned_tokens"], 0)
        self.assertEqual(empty_rep["verdict"], "FAIL")

        ok_rep = parity_native_vs_agx.compare_greedy_outputs(
            [{"text": "a", "logprobs": [{"token": "x", "logprob": -0.1, "top_logprobs": [{"token": "x", "logprob": -0.1}]}]}],
            [{"text": "a", "logprobs": [{"token": "x", "logprob": -0.1, "top_logprobs": [{"token": "x", "logprob": -0.1}]}], "logprobs_source_field": "reasoning_content"}],
        )
        self.assertEqual(ok_rep["verdict"], "PASS")
        self.assertEqual(ok_rep["logprobs_source_field"], "reasoning_content")


class TestTier2ShadowAdmission(unittest.TestCase):
    def _fake_engine(self) -> SimpleNamespace:
        return SimpleNamespace(
            batch=8,
            slot_cv=threading.RLock(),
            slot_held=[[] for _ in range(8)],
            slot_held_crc=[None for _ in range(8)],
            slot_held_meta=[None for _ in range(8)],
            slot_order=list(range(8)),
            wait_lens=[],
            gen=1,
            info={"conversation_cache_slots": 24, "conversation_cache_mib": 40960},
            _nvme_ipc=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("IPC must not be called")),
        )

    def _bind_methods(self, eng: SimpleNamespace) -> None:
        for name in (
            "_tier2_on_slot_overwrite",
            "_tier2_shadow_state",
            "_tier2_shadow_key",
            "_tier2_shadow_limits",
            "_tier2_shadow_park",
            "_tier2_shadow_delete",
            "_tier2_shadow_reconcile_evictions",
            "_tier2_shadow_lookup_lcp",
            "_estimate_uncached_len",
            "_adaptive_byield_enabled",
            "_shorter_waiting",
        ):
            setattr(eng, name, getattr(strata_server.StrataEngine, name).__get__(eng, SimpleNamespace))

    def test_tier2_shadow_flag0_parity_and_flag1_byield_and_guards(self) -> None:
        eng = self._fake_engine()
        self._bind_methods(eng)
        base_62k = [100 + (i % 500) for i in range(62000)]
        prompt_62k_delta = base_62k + [999] * 512

        # flag=0 byte-identical: returns full len
        with patch.dict(os.environ, {"STRATA_DELTA_ADMIT_TIER2": "0"}):
            eng._tier2_shadow_park("sess-62k", base_62k)
            self.assertEqual(eng._estimate_uncached_len(prompt_62k_delta, session_id="sess-62k"), len(prompt_62k_delta))

        # flag=1: parked 62K session with delta=512 yields eff_plen ~ 512..768 and triggers _shorter_waiting against 340K cold
        with patch.dict(os.environ, {"STRATA_DELTA_ADMIT_TIER2": "1", "STRATA_DELTA_ADMIT_TIER2_TTL_S": "1800"}):
            eng._tier2_shadow_park("sess-62k", base_62k)
            eff = eng._estimate_uncached_len(prompt_62k_delta, session_id="sess-62k")
            self.assertLessEqual(eff, 768)
            eng.wait_lens = [(eff, 0)]
            self.assertTrue(eng._shorter_waiting(340000))

            # Distinct session_key -> 0 cross-session bleed
            self.assertEqual(eng._estimate_uncached_len(prompt_62k_delta, session_id="other-session"), len(prompt_62k_delta))

            # Mutated first-64 token -> lcp=0
            mutated_p64 = list(prompt_62k_delta)
            mutated_p64[5] = 777777
            self.assertEqual(eng._estimate_uncached_len(mutated_p64, session_id="sess-62k"), len(mutated_p64))

            # Mutated mid-prefix boundary anchor (k >> 1 = 31000) -> drops LCP to 0
            mutated_mid = list(prompt_62k_delta)
            mutated_mid[62000 >> 1] = 888888
            eff_mid = eng._estimate_uncached_len(mutated_mid, session_id="sess-62k")
            self.assertEqual(eff_mid, len(mutated_mid))

            # Evictions reconciliation pops oldest LRU
            eng._tier2_shadow_park("sess-newer", base_62k)
            popped = eng._tier2_shadow_reconcile_evictions(1)
            self.assertEqual(popped, 1)
            self.assertEqual(eng._estimate_uncached_len(prompt_62k_delta, session_id="sess-62k"), len(prompt_62k_delta))
            self.assertLessEqual(eng._estimate_uncached_len(prompt_62k_delta, session_id="sess-newer"), 768)

            # Explicit delete on RESTORE_RAM / EVICT_RAM
            self.assertTrue(eng._tier2_shadow_delete("sess-newer"))
            self.assertEqual(eng._estimate_uncached_len(prompt_62k_delta, session_id="sess-newer"), len(prompt_62k_delta))



    def test_badmit_slot_overwrite_and_anonymous_cleanup(self) -> None:
        eng = self._fake_engine()
        self._bind_methods(eng)
        base_tokens = [200 + (i % 400) for i in range(4096)]
        prompt_delta = base_tokens + [888] * 256

        # flag=0 must not populate _slot_last_session_key or shadow
        with patch.dict(os.environ, {"STRATA_DELTA_ADMIT_TIER2": "0"}):
            eng._tier2_on_slot_overwrite(0, base_tokens, "sess-a")
            self.assertNotIn("_slot_last_session_key", eng.__dict__)
            self.assertNotIn("_tier2_ram_shadow", eng.__dict__)

        # flag=1: BADMIT displaces sess-a -> parks sess-a; anonymous overwrite pops slot owner
        with patch.dict(os.environ, {"STRATA_DELTA_ADMIT_TIER2": "1"}):
            eng._tier2_on_slot_overwrite(0, [], "sess-a")
            self.assertEqual(eng._slot_last_session_key[0], eng._tier2_shadow_key("sess-a"))
            # Displaced by sess-b via BADMIT
            eng._tier2_on_slot_overwrite(0, base_tokens, "sess-b")
            self.assertEqual(eng._slot_last_session_key[0], eng._tier2_shadow_key("sess-b"))
            self.assertLessEqual(eng._estimate_uncached_len(prompt_delta, session_id="sess-a"), 256)
            # Zero cross-session bleed to sess-b
            self.assertEqual(eng._estimate_uncached_len(prompt_delta, session_id="sess-b"), len(prompt_delta))
            # Anonymous overwrite clears slot 0 owner so next eviction doesn't corrupt sess-b
            eng._tier2_on_slot_overwrite(0, base_tokens, None)
            self.assertNotIn(0, eng._slot_last_session_key)


class TestGoodputAiPerfAndSoak(unittest.TestCase):
    def test_aiperf_jsonl_per_request_grading_w1_100pct(self) -> None:
        w1 = goodput.WORKLOAD_PROFILES["W1"]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "profile_export.jsonl"
            rows = []
            for i in range(4):
                rows.append(json.dumps({"status_code": 200, "cached_tokens": 0, "prompt_tokens": 4096, "ttft_ms": 900.0, "itl_p95_ms": 10.0}))
            for i in range(12):
                rows.append(json.dumps({"status_code": 200, "cached_tokens": 4000, "prompt_tokens": 4096, "ttft_ms": 450.0, "itl_p95_ms": 8.0}))
            p.write_text("\n".join(rows) + "\n", encoding="utf-8")
            parsed = aiperf.parse_aiperf_export_jsonl(p)
            metrics = aiperf.parse_aiperf_export_json(
                {
                    "records": {
                        "time_to_first_token": {"p50": 450.0, "p95": 900.0, "p99": 900.0},
                        "inter_token_latency": {"p50": 8.0, "p95": 10.0, "p99": 10.0},
                        "request_throughput": {"avg": 0.5},
                        "output_token_throughput": {"avg": 100.0},
                        "request_count": {"avg": 16},
                        "error_request_count": {"avg": 0},
                    },
                    "per_request_outcomes": parsed,
                },
                w1,
                offered_qps=0.5,
            )
            self.assertEqual(metrics["n_passed_slo"], 16)
            self.assertAlmostEqual(metrics["slo_attainment"], 1.0)

    def test_w4_cold_slo_physics_formula_and_9407_drain(self) -> None:
        w4 = goodput.WORKLOAD_PROFILES["W4"]
        w1 = goodput.WORKLOAD_PROFILES["W1"]
        self.assertAlmostEqual(goodput.slo_ttft_cap_ms(w4, is_warm=False, prompt_tokens=340000), 2000.0 + 340000.0 / 11.0)
        self.assertAlmostEqual(goodput.slo_ttft_cap_ms(w4, is_warm=True, prompt_tokens=340000), 4000.0)
        self.assertAlmostEqual(goodput.slo_ttft_cap_ms(w1, is_warm=False, prompt_tokens=4096), 1200.0)

        calls = {"n": 0}
        def _q() -> dict[str, float]:
            calls["n"] += 1
            return {"strata_live_running": 1.0 if calls["n"] == 1 else 0.0, "strata_live_queued": 0.0, "strata_live_waiting": 0.0, "strata_live_admitting": 0.0}

        drained = goodput.wait_for_9407_drain(timeout_s=5.0, settle_s=0.0, query_fn=_q, sleep_fn=lambda _s: None)
        self.assertTrue(drained)
        self.assertEqual(calls["n"], 2)

    def test_endurance_dry_validate_6h(self) -> None:
        res = agx_endurance_soak.run_endurance_dry_validate(hours=6.0, qps=0.35)
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual(res["n_bins"], 72)



    def test_suite_a_save_reference_and_reference_json_url_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ref_path = Path(td) / "ref.json"
            alpha_path = Path(td) / "alpha.json"
            alpha_path.write_text(
                json.dumps({"en_cand": [0.7, 0.72], "en_ref": [0.7, 0.7], "ar_cand": [0.65, 0.66], "ar_ref": [0.65, 0.65], "cjk_cand": [0.3]}),
                encoding="utf-8",
            )
            fake_lp = [{"token": "x", "logprob": -0.1, "bytes": [120], "top_logprobs": [{"token": "x", "logprob": -0.1}]}]
            fake_res = suite_a.MultiformatResult(dialect="chat", stream=False, status_code=200, text="Hello مرحبا こんにちは", thinking="", finish_reason="stop", logprobs_tokens=fake_lp)
            fake_hw = {"collector_ok": True, "pass": True, "new_xids": 0, "min_vram_free_mib": 1500.0, "max_temp_c": 50.0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0}
            fake_col = SimpleNamespace(start=lambda: None, stop=lambda: fake_hw)
            with patch.object(suite_a, "send_gateway_request", return_value=fake_res), patch.object(suite_a, "TelemetryCollector", return_value=fake_col):
                rc = suite_a.main([
                    "--mode", "live",
                    "--ref-base-url", "https://127.0.0.1:18443/v1",
                    "--model", "default",
                    "--save-reference", str(ref_path),
                    "--allow-small-n-mock",
                ])
                self.assertEqual(rc, 0)
                self.assertTrue(ref_path.is_file())
                rc2 = suite_a.main([
                    "--mode", "live",
                    "--base-url", "https://127.0.0.1:18443/v1",
                    "--model", "default",
                    "--reference-json", str(ref_path),
                    "--alpha-telemetry-json", str(alpha_path),
                    "--allow-small-n-mock",
                ])
                self.assertEqual(rc2, 0)


if __name__ == "__main__":
    unittest.main()


class TestBaseCloneProbe(unittest.TestCase):
    def _fake_hw(self):
        class _Col:
            def start(self):
                return self

            def stop(self):
                return {
                    "collector_ok": True,
                    "pass": True,
                    "max_temp_c": 51.0,
                    "min_vram_free_mib": 1400.0,
                    "new_xids": 0,
                    "vm_swap_kb": 0,
                    "sm89_disallowed_spills": 0,
                }
        return _Col()

    def test_base_clone_4way_and_8way_pass(self) -> None:
        for ways, base_tok in ((4, 100000), (8, 65536)):
            def _req(msgs, sid):
                user_msg = msgs[-1]["content"]
                tag = user_msg.split("Remember tag ")[1].split(".")[0]
                is_leader = "leader" in sid
                return {
                    "status_code": 200,
                    "text": tag,
                    "ttft_ms": 2200.0 if is_leader else 180.0,
                    "cached_tokens": 0 if is_leader else base_tok - 10,
                    "error": None,
                }

            rec = suite_a.run_base_clone_probe(
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                ways=ways,
                base_tokens=base_tok,
                run_nonce="abc123",
                request_fn=_req,
                collector_factory=self._fake_hw,
            )
            self.assertEqual(rec["verdict"], "PASS")
            self.assertEqual(rec["metrics"]["ways"], ways)
            self.assertEqual(rec["metrics"]["base_tokens"], base_tok)
            self.assertEqual(rec["metrics"]["cross_session_bleed_count"], 0)
            self.assertGreater(rec["metrics"]["follower_cached_tokens_mean"], 0.0)
            receipt_schema.validate_eval_receipt(rec, enforce_safety_pass=True)

    def test_base_clone_fails_closed_on_cross_session_bleed(self) -> None:
        def _bleed_req(msgs, sid):
            user_msg = msgs[-1]["content"]
            tag = user_msg.split("Remember tag ")[1].split(".")[0]
            txt = "TAG_CLONE_bleed_0" if sid.endswith("_w1") else tag
            return {
                "status_code": 200,
                "text": txt,
                "ttft_ms": 200.0,
                "cached_tokens": 99000,
                "error": None,
            }

        rec = suite_a.run_base_clone_probe(
            base_url="https://127.0.0.1:18443/v1",
            model="default",
            ways=4,
            base_tokens=100000,
            run_nonce="bleed",
            request_fn=_bleed_req,
            collector_factory=self._fake_hw,
        )
        self.assertEqual(rec["verdict"], "FAIL")
        self.assertGreaterEqual(rec["metrics"]["cross_session_bleed_count"], 1)

    def test_base_clone_cli_dry_plan(self) -> None:
        rc = suite_a.main(["--base-url", "https://127.0.0.1:18443/v1", "--model", "default", "--base-clone-4way", "--mode", "dry-plan"])
        self.assertEqual(rc, 0)
        rc8 = suite_a.main(["--base-url", "https://127.0.0.1:18443/v1", "--model", "default", "--base-clone-8way", "--mode", "dry-plan"])
        self.assertEqual(rc8, 0)

    def test_send_base_clone_request_direct_http_mock(self) -> None:
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"TAG_CLONE_xyz_0"}}]}',
            b'data: {"choices":[],"usage":{"prompt_tokens":100000,"prompt_tokens_details":{"cached_tokens":99950}}}',
            b'data: [DONE]',
        ]

        class _FakeResp:
            status = 200

            def __init__(self) -> None:
                self._idx = 0

            def readline(self) -> bytes:
                if self._idx >= len(sse_lines):
                    return b""
                out = sse_lines[self._idx]
                self._idx += 1
                return out

        class _FakeConn:
            sock = None

            def __init__(self, *_a, **_kw) -> None:
                pass

            def request(self, *_a, **_kw) -> None:
                pass

            def getresponse(self) -> _FakeResp:
                return _FakeResp()

            def close(self) -> None:
                pass

        with patch.object(suite_a.http.client, "HTTPSConnection", _FakeConn):
            res = suite_a._send_base_clone_request(
                "https://127.0.0.1:18443/v1",
                "default",
                [{"role": "user", "content": "hi"}],
                session_id="baseclone_xyz_w0",
                insecure_tls=True,
            )
        self.assertEqual(res["status_code"], 200)
        self.assertEqual(res["text"], "TAG_CLONE_xyz_0")
        self.assertEqual(res["cached_tokens"], 99950)
        self.assertGreaterEqual(res["ttft_ms"], 0.0)
