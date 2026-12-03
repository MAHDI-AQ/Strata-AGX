"""Unit tests for `terminal/tools/eval_core` modules (stats_bootstrap, thinking_parser,
http_sse_client, sandbox_exec, receipt_schema)."""
from __future__ import annotations

import datetime as _dt
import http.server
import json
import os
import socketserver
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from eval_core import (  # noqa: E402
    RECEIPT_SCHEMA_VERSION,
    ReceiptValidationError,
    StreamStallTimeoutError,
    aba_verdict,
    benjamini_hochberg,
    budget_band_verdict,
    build_eval_receipt,
    chi2_gof_and_tvd,
    cluster_bootstrap_ci,
    compile_and_run_cpp,
    detect_repetition_loop,
    mcnemar_exact,
    paired_bootstrap_ci,
    parse_thinking_output,
    post_json,
    run_python_snippet,
    stream_chat_sse,
    validate_eval_receipt,
    wilson_score_ci,
    write_eval_receipt,
)


class _MockSSEHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

        if self.path == "/v1/json_echo":
            reply = json.dumps({"ok": True, "echo": body}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)
            return

        if self.path == "/v1/stall":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.flush()
            time.sleep(0.6)
            return

        if self.path == "/v1/keepalive_stall":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for _ in range(12):
                try:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    time.sleep(0.04)
                except OSError:
                    break
            return

        # Standard OpenAI SSE stream
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        events = [
            {"id": "chatcmpl-1", "choices": [{"delta": {"reasoning_content": "Step 1. "}, "finish_reason": None}]},
            {"id": "chatcmpl-1", "choices": [{"delta": {"content": "Hello"}, "finish_reason": None}]},
            {"id": "chatcmpl-1", "choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 12, "completion_tokens": 5}},
        ]
        for ev in events:
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            self.wfile.flush()
            time.sleep(0.01)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class _ThreadedTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class TestStatsBootstrap(unittest.TestCase):
    def test_paired_and_cluster_bootstrap_ci_bca_and_zero_se_fallback(self) -> None:
        a = [10.0 + i * 0.5 for i in range(40)]
        b = [8.0 + i * 0.5 + (0.2 if i % 2 == 0 else -0.1) for i in range(40)]
        res = paired_bootstrap_ci(a, b, n_resamples=2000, seed=42, method="bca")
        self.assertEqual(res["method"], "bca")
        self.assertAlmostEqual(res["estimate"], 1.95, places=6)
        self.assertGreater(res["ci_low"], 1.88)
        self.assertLess(res["ci_high"], 2.02)
        self.assertLess(res["p_two_sided"], 0.005)

        # Identical differences -> zero jackknife SE -> automatic percentile fallback
        same_a = [5.0, 6.0, 7.0, 8.0]
        same_b = [3.0, 4.0, 5.0, 6.0]
        res_zero = paired_bootstrap_ci(same_a, same_b, n_resamples=500, seed=7, method="bca")
        self.assertEqual(res_zero["method"], "percentile")
        self.assertEqual((res_zero["ci_low"], res_zero["ci_high"]), (2.0, 2.0))

        # Cluster bootstrap
        ca = [[10.0, 11.0], [12.0, 13.0], [9.5, 10.5], [14.0, 15.0]]
        cb = [[8.0, 9.0], [10.0, 11.0], [7.5, 8.5], [11.5, 12.5]]
        cres = cluster_bootstrap_ci(ca, cb, n_resamples=1000, seed=42)
        self.assertEqual(cres["n_clusters"], 4)
        self.assertEqual(cres["n_items"], 8)
        self.assertGreater(cres["ci_low"], 1.8)

    def test_mcnemar_exact_and_large_discordant_stability(self) -> None:
        self.assertEqual(mcnemar_exact(0, 0, n11=50, n00=50)["p_two_sided"], 1.0)
        sig = mcnemar_exact(20, 2, n11=70, n00=8)
        # 2 * sum_{i=0..2} C(22, i) / 2^22 = 2 * (1 + 22 + 231) / 4194304 = 508 / 4194304
        self.assertAlmostEqual(sig["p_two_sided"], 508.0 / 4194304.0, places=12)
        # Large n_d must not overflow
        huge = mcnemar_exact(1200, 1200)
        self.assertAlmostEqual(huge["p_two_sided"], 1.0, places=9)

    def test_benjamini_hochberg_monotone_step_up(self) -> None:
        pvals = {"m1": 0.001, "m2": 0.012, "m3": 0.04, "m4": 0.20}
        bh = benjamini_hochberg(pvals, q=0.05)
        self.assertTrue(bh["m1"]["significant"])
        self.assertTrue(bh["m2"]["significant"])
        self.assertFalse(bh["m4"]["significant"])
        ordered_q = [bh[k]["q_bh"] for k in ("m1", "m2", "m3", "m4")]
        self.assertEqual(ordered_q, sorted(ordered_q))

    def test_chi2_gof_and_tvd_matches_scipy_within_1e9(self) -> None:
        obs = [25120, 24890, 25040, 24950, 25110, 24880, 25030, 24980]
        exp = [25000.0] * 8
        res = chi2_gof_and_tvd(obs, exp)
        self.assertLess(res["tvd"], 0.008)
        self.assertGreater(res["p_value"], 0.01)
        self.assertTrue(res["asymptotics_valid"])

        try:
            from scipy.stats import chi2 as sp_chi2  # type: ignore
        except ImportError:
            sp_chi2 = None

        if sp_chi2 is not None:
            for df, x in ((1, 0.45), (7, res["chi2"]), (15, 24.996), (15, 3.2), (31, 55.0)):
                ours = chi2_gof_and_tvd(
                    [100.0 + x] + [100.0] * df,
                    [100.0] * (df + 1),
                )
                ref_p = float(sp_chi2.sf(ours["chi2"], ours["df"]))
                self.assertLess(abs(ours["p_value"] - ref_p), 1e-9, (df, x, ours["p_value"], ref_p))

    def test_wilson_and_aba_verdict(self) -> None:
        w = wilson_score_ci(995, 1000)
        self.assertLessEqual(w["half_width"], 0.005)

        win = aba_verdict(100.0, 108.0, 101.0, higher_is_better=True, noise_floor_pct=3.0)
        self.assertEqual(win["verdict"], "WIN")

        drift = aba_verdict(100.0, 104.0, 112.0, higher_is_better=True, noise_floor_pct=3.0)
        self.assertEqual(drift["verdict"], "CONFOUNDED_DRIFT")

        reg_lat = aba_verdict(20.0, 22.5, 20.2, higher_is_better=False, noise_floor_pct=3.0)
        self.assertEqual(reg_lat["verdict"], "REGRESSION")


class TestThinkingParserHttpSandboxReceipt(unittest.TestCase):
    def test_thinking_parser_loop_detection_and_budget_band(self) -> None:
        parsed = parse_thinking_output("<think>Analyze step 1 and step 2.</think>\nFinal answer: 42")
        self.assertTrue(parsed.has_think_tags)
        self.assertTrue(parsed.think_closed)
        self.assertFalse(parsed.unclosed_think)
        self.assertEqual(parsed.answer_text, "Final answer: 42")
        self.assertFalse(parsed.loop_detected)

        unclosed = parse_thinking_output("<think>Never finished reasoning")
        self.assertTrue(unclosed.unclosed_think)
        self.assertEqual(unclosed.answer_text, "")

        loop_txt = " ".join(["let us check the matrix bounds carefully"] * 8)
        hit, snip = detect_repetition_loop(loop_txt, ngram_words=7, min_consecutive_repeats=6)
        self.assertTrue(hit)
        self.assertIsNotNone(snip)

        band = budget_band_verdict([100, 105, 110], [100, 100, 100])
        self.assertTrue(band["within_band"])
        bad_band = budget_band_verdict([200, 210, 220], [100, 100, 100])
        self.assertFalse(bad_band["within_band"])

    def test_http_sse_client_streaming_and_stall_watchdog(self) -> None:
        srv = _ThreadedTCPServer(("127.0.0.1", 0), _MockSSEHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            code, jresp, _ = post_json(f"{base}/v1/json_echo", {"ping": 1}, timeout_s=5.0)
            self.assertEqual(code, 200)
            self.assertEqual(jresp["echo"], {"ping": 1})

            sse = stream_chat_sse(
                f"{base}/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}]},
                stall_timeout_s=5.0,
                total_timeout_s=10.0,
            )
            self.assertEqual(sse.status_code, 200)
            self.assertEqual(sse.content, "Hello world")
            self.assertEqual(sse.reasoning_content, "Step 1. ")
            self.assertEqual(sse.finish_reason, "stop")
            self.assertIsNotNone(sse.ttft_ms)
            self.assertEqual(len(sse.itl_ms), 2)

            for stall_path in ("/v1/stall", "/v1/keepalive_stall"):
                with self.assertRaises(StreamStallTimeoutError, msg=stall_path):
                    stream_chat_sse(
                        f"{base}{stall_path}",
                        {"messages": [{"role": "user", "content": "stall"}]},
                        stall_timeout_s=0.15,
                        total_timeout_s=2.0,
                    )
        finally:
            srv.shutdown()
            srv.server_close()

    def test_sandbox_exec_python_cpp_and_timeout_isolation(self) -> None:
        os.environ["TEST_FAKE_SECRET_TOKEN"] = "SHOULD_NOT_LEAK"
        try:
            ok_res = run_python_snippet(
                "import os\ndef add(a, b): return a + b",
                "assert add(2, 3) == 5\nassert 'TEST_FAKE_SECRET_TOKEN' not in os.environ\nprint('PASS_PY')",
                timeout_s=10.0,
            )
            self.assertFalse(ok_res.timed_out)
            self.assertEqual(ok_res.exit_code, 0)
            self.assertIn("PASS_PY", ok_res.stdout)
        finally:
            os.environ.pop("TEST_FAKE_SECRET_TOKEN", None)

        hang_res = run_python_snippet("import time\ntime.sleep(5)", timeout_s=0.25)
        self.assertTrue(hang_res.timed_out)
        self.assertIsNone(hang_res.exit_code)

        # Sibling-prefix traversal (e.g. ../work_evil/x.py from .../work) must fail is_relative_to
        from eval_core import run_sandboxed_command
        with tempfile.TemporaryDirectory() as base_td:
            work = Path(base_td) / "work"
            work.mkdir()
            with self.assertRaises(ValueError):
                run_sandboxed_command(
                    [sys.executable, "-c", "pass"],
                    cwd=work,
                    files={"../work_evil/escape.txt": "nope"},
                    timeout_s=5.0,
                )

        cpp_res = compile_and_run_cpp(
            "#include <iostream>\nint main() { std::cout << 6 * 7 << '\\n'; return 0; }\n",
            compile_timeout_s=20.0,
            run_timeout_s=5.0,
        )
        if cpp_res.exit_code != 127:
            self.assertEqual(cpp_res.exit_code, 0, cpp_res.stderr)
            self.assertEqual(cpp_res.stdout.strip(), "42")

    def test_receipt_schema_v1_validation_and_safety_invariants(self) -> None:
        now = _dt.datetime(2026, 12, 3, 0, 0, 0, tzinfo=_dt.timezone.utc)
        rec = build_eval_receipt(
            git_sha="de602cee15d7",
            binary_sha256="9" * 64,
            config_sha256="c" * 64,
            hardware_coord="4x_sm89_pcie",
            regime={
                "concurrency": 8,
                "prompt_len": 65536,
                "ignore_eos": True,
                "temp": 0.0,
                "seed": 42,
                "flags_active": ["STRATA_QSA_IDX_FP16=1"],
            },
            metrics={"agg_decode_tok_s": 725.4},
            statistical_tests={"aba": {"verdict": "WIN"}},
            hardware_safety={
                "new_xids": 0,
                "min_vram_free_mib": 918,
                "max_temp_c": 68.0,
                "vm_swap_kb": 0,
                "sm89_disallowed_spills": 0,
            },
            verdict="PASS",
            timestamp_utc="2026-12-03T00:00:00Z",
        )
        self.assertEqual(rec["schema_version"], RECEIPT_SCHEMA_VERSION)
        validate_eval_receipt(rec, max_age_seconds=3600.0, now_utc=now)

        with tempfile.TemporaryDirectory() as td:
            out_file = write_eval_receipt(Path(td) / "receipt.json", rec)
            self.assertEqual(json.loads(out_file.read_text(encoding="utf-8"))["verdict"], "PASS")

        # Stale timestamp fails freshness check
        with self.assertRaises(ReceiptValidationError):
            validate_eval_receipt(rec, max_age_seconds=60.0, now_utc=now + _dt.timedelta(hours=2))

        # Non-zero Xid or spill on a PASS verdict must fail validation
        bad_xid = {**rec, "hardware_safety": {**rec["hardware_safety"], "new_xids": 1}}
        with self.assertRaises(ReceiptValidationError):
            validate_eval_receipt(bad_xid)


if __name__ == "__main__":
    unittest.main()
