"""Offline unit & mock-transport tests for Strata-AGX extended mathematical KL,
Cold-Drop bitwise determinism, and controlled LoRA scale sweep harnesses.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_AGX_DIR = Path(__file__).resolve().parent
if str(TOOLS_AGX_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_AGX_DIR))

import cold_drop_determinism_gate as cold_drop  # noqa: E402
import kl_suite_extended as kl_ext  # noqa: E402
import lora_scale_eval_harness as lora_eval  # noqa: E402


def _make_lp_map(probs: dict[str, float]) -> dict[str, float]:
    return {k: math.log(v) for k, v in probs.items()}


def _mock_chat_resp(content: str, *, reasoning: str = "", tool_calls: list | None = None, finish: str = "stop",
                    top_lp: dict[str, float] | None = None, prompt_tokens: int = 100, reasoning_tokens: int = 0) -> dict:
    msg: dict = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    choice: dict = {"index": 0, "message": msg, "finish_reason": finish}
    if top_lp is not None:
        ordered = sorted(top_lp.items(), key=lambda kv: -kv[1])
        choice["logprobs"] = {
            "content": [
                {
                    "token": ordered[0][0],
                    "logprob": ordered[0][1],
                    "top_logprobs": [{"token": t, "logprob": lp} for t, lp in ordered],
                }
            ]
        }
    return {
        "choices": [choice],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 16,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


class TestKlSuiteExtended(unittest.TestCase):
    def test_censored_sym_kl_zero_for_identical_and_avoids_rank20_artifact(self):
        p = _make_lp_map({"A": 0.70, "B": 0.20, "C": 0.08, "D": 0.015})
        same = kl_ext.censored_sym_kl(p, p)
        self.assertAlmostEqual(same["sym_kl"], 0.0, places=12)
        self.assertAlmostEqual(same["js_div"], 0.0, places=12)
        self.assertAlmostEqual(same["tv_dist"], 0.0, places=12)

        # Tiny tail token swaps out of top-K: censored KL stays tiny while legacy -30 floor explodes.
        q = _make_lp_map({"A": 0.70, "B": 0.20, "C": 0.08, "E": 0.015})
        diag = kl_ext.censored_sym_kl(p, q)
        self.assertLess(diag["sym_kl"], 1e-6)
        self.assertGreater(diag["legacy_union_kl"], 0.2)

    def test_suite_a_short_prompt_gate_catches_lt_256_regression(self):
        ref = []
        cand_clean = []
        cand_short_bug = []
        base_lp = _make_lp_map({"OK": 0.85, "YES": 0.10, "NO": 0.04})
        drift_lp = _make_lp_map({"NO": 0.60, "OK": 0.25, "YES": 0.14})
        for bucket in (48, 64, 128, 256, 512):
            for dom in ("code", "math", "ops"):
                pid = f"T{bucket}_{dom}"
                ref.append({"id": pid, "bucket": bucket, "prompt_tokens": bucket, "top1": "OK", "top_lp": base_lp})
                cand_clean.append({"id": pid, "bucket": bucket, "prompt_tokens": bucket, "top1": "OK", "top_lp": base_lp})
                # Simulate ungated FP8 leak strictly at T=48 (short-prompt regression)
                bad = (bucket == 48 and dom == "code")
                cand_short_bug.append(
                    {
                        "id": pid,
                        "bucket": bucket,
                        "prompt_tokens": bucket,
                        "top1": "NO" if bad else "OK",
                        "top_lp": drift_lp if bad else base_lp,
                    }
                )

        ok_res = kl_ext.compare_suite_a(ref, cand_clean)
        self.assertTrue(ok_res["pass"])
        self.assertTrue(ok_res["short_prompt_gate"]["pass"])
        self.assertEqual(ok_res["overall_max_kl"], 0.0)

        bad_res = kl_ext.compare_suite_a(ref, cand_short_bug)
        self.assertFalse(bad_res["pass"])
        self.assertFalse(bad_res["short_prompt_gate"]["pass"])
        self.assertTrue(any("short-prompt" in f for f in bad_res["failures"]))
        # Verify forward_kl, reverse_kl, and sym_kl are exposed everywhere.
        for key in (
            "overall_max_forward_kl",
            "overall_mean_forward_kl",
            "overall_max_reverse_kl",
            "overall_mean_reverse_kl",
            "overall_max_sym_kl",
            "overall_mean_sym_kl",
        ):
            self.assertIn(key, bad_res)
            self.assertGreater(bad_res[key], 0.0)
        short_gate = bad_res["short_prompt_gate"]
        for key in ("max_forward_kl", "mean_forward_kl", "max_reverse_kl", "mean_reverse_kl", "max_sym_kl", "mean_sym_kl"):
            self.assertIn(key, short_gate)
            self.assertGreater(short_gate[key], 0.0)
        self.assertIn("forward_kl", bad_res["per_prompt"][0])
        self.assertIn("reverse_kl", bad_res["per_prompt"][0])
        self.assertIn("sym_kl", bad_res["per_prompt"][0])
        self.assertIn("max_forward_kl", bad_res["per_bucket"]["48"])
        self.assertIn("max_reverse_kl", bad_res["per_bucket"]["48"])
        self.assertIn("max_sym_kl", bad_res["per_bucket"]["48"])

    def test_fp32_ground_truth_envelope_guard_and_split_eval_cli(self):
        base_lp = _make_lp_map({"OK": 0.85, "YES": 0.10, "NO": 0.04})
        near_lp = _make_lp_map({"OK": 0.84, "YES": 0.105, "NO": 0.045})
        drift_lp = _make_lp_map({"NO": 0.60, "OK": 0.25, "YES": 0.14})

        def _make_rows(lp_map, *, bad_short=False):
            out = []
            for bucket in (48, 64, 128, 256, 512):
                for dom in ("code", "math", "ops"):
                    bad = bad_short and bucket == 48 and dom == "code"
                    out.append(
                        {
                            "id": f"T{bucket}_{dom}",
                            "bucket": bucket,
                            "domain": dom,
                            "prompt_tokens": bucket,
                            "top1": "NO" if bad else "OK",
                            "top_lp": drift_lp if bad else lp_map,
                        }
                    )
            return out

        ref_rows = _make_rows(base_lp)
        # 1. FP32 ground-truth guard MUST reject pf_p2p_direct != 0 (FP32 P2P direct handoff mismatch)
        with self.assertRaises(ValueError):
            kl_ext.build_suite_a_envelope(ref_rows, ground_truth_fp32=True, pf_p2p_direct=1, layer_split="10,20,30")
        with self.assertRaises(ValueError):
            kl_ext.build_suite_a_envelope(ref_rows, ground_truth_fp32=True, pf_handoff_bf16=1, layer_split="10,20,30")
        with self.assertRaises(ValueError):
            kl_ext.build_suite_a_envelope(ref_rows, ground_truth_fp32=True, dec_handoff_bf16=1, layer_split="10,20,30")

        # 2. Valid FP32 ground-truth envelope + backward compatibility with bare list snapshots
        ref_env = kl_ext.build_suite_a_envelope(
            ref_rows,
            model="qwen4-test",
            ground_truth_fp32=True,
            pf_handoff_bf16=0,
            dec_handoff_bf16=0,
            pf_p2p_direct=0,
            layer_split="10,20,30",
            vram_snapshot={"gpus": [{"index": i, "free_mib": 1400.0} for i in range(4)]},
        )
        self.assertEqual(ref_env["schema"], "strata_kl_suite_a_v2")
        self.assertTrue(ref_env["ground_truth_fp32"])
        self.assertEqual(ref_env["pf_p2p_direct"], 0)
        self.assertEqual(len(ref_env["prompt_set_sha256"]), 64)
        # compare_suite_a accepts envelope vs bare list seamlessly!
        cmp_mixed = kl_ext.compare_suite_a(ref_env, ref_rows)
        self.assertTrue(cmp_mixed["pass"])
        self.assertEqual(cmp_mixed["overall_max_sym_kl"], 0.0)
        self.assertEqual(cmp_mixed["overall_max_forward_kl"], 0.0)
        self.assertEqual(cmp_mixed["overall_max_reverse_kl"], 0.0)

        # 3. Non-FP32 reference rejected unless --allow-non-fp32-ref
        non_fp32_ref = kl_ext.build_suite_a_envelope(ref_rows, ground_truth_fp32=False, pf_handoff_bf16=1, layer_split="10,20,30")
        with self.assertRaises(ValueError):
            kl_ext.evaluate_fp32_splits(non_fp32_ref, [("10,21,32", ref_env, None)])
        with self.assertRaises(ValueError):
            kl_ext.evaluate_fp32_splits(ref_rows, [("10,21,32", ref_env, None)])
        allowed = kl_ext.evaluate_fp32_splits(non_fp32_ref, [("10,21,32", ref_env, None)], allow_non_fp32_ref=True)
        self.assertTrue(allowed["pass"])

        # 4. Evaluate multiple candidate splits (10,20,30 / 11,21,30 / 9,21,33 / 10,21,31 / 10,21,32 / 10,20,32)
        cands_ok = [
            ("10,20,30", kl_ext.build_suite_a_envelope(_make_rows(near_lp), layer_split="10,20,30"), {"free_mib": [1100, 1250, 1300, 950]}),
            ("11,21,30", kl_ext.build_suite_a_envelope(_make_rows(near_lp), layer_split="11,21,30"), {"free_mib": [1210, 1320, 1350, 1240]}),
            ("9,21,33", kl_ext.build_suite_a_envelope(_make_rows(near_lp), layer_split="9,21,33"), {"free_mib": [1600, 1050, 1180, 1400]}),
            ("10,21,31", kl_ext.build_suite_a_envelope(_make_rows(near_lp), layer_split="10,21,31"), {"free_mib": [1280, 1290, 1310, 1250]}),
            ("10,21,32", kl_ext.build_suite_a_envelope(_make_rows(near_lp), layer_split="10,21,32"), {"free_mib": [1450, 1380, 1410, 1390]}),
            ("10,20,32", kl_ext.build_suite_a_envelope(_make_rows(near_lp), layer_split="10,20,32"), {"free_mib": [1320, 1270, 1220, 1290]}),
        ]
        rep = kl_ext.evaluate_fp32_splits(ref_env, cands_ok)
        self.assertTrue(rep["pass"])
        self.assertEqual(rep["evaluated_count"], 6)
        self.assertEqual(rep["passing_count"], 6)
        # Highest min_free_mib (1380 MiB) hitting 1200 MiB target ranks #1 deterministically: 10,21,32
        self.assertEqual(rep["leaderboard"][0]["layer_split"], "10,21,32")
        self.assertTrue(rep["leaderboard"][0]["vram_target_pass"])
        self.assertEqual(rep["leaderboard"][0]["short_prompt_top1_match"], "9/9")
        md = kl_ext.render_fp32_split_leaderboard_md(rep)
        self.assertIn("`10,21,32`", md)
        self.assertIn("Max Fwd KL", md)
        self.assertIn("Max Rev KL", md)

        # 5. Hard VRAM floor (< 600 MiB), prompt_set_sha256 mismatch, and short-prompt failure MUST fail!
        low_vram_rep = kl_ext.evaluate_fp32_splits(
            ref_env,
            [("10,20,30", kl_ext.build_suite_a_envelope(_make_rows(near_lp), layer_split="10,20,30"), {"free_mib": [1500, 1400, 580, 1300]})],
        )
        self.assertFalse(low_vram_rep["pass"])
        self.assertFalse(low_vram_rep["leaderboard"][0]["vram_floor_pass"])

        bad_sha_cand = kl_ext.build_suite_a_envelope(_make_rows(near_lp), layer_split="10,21,32", prompt_set_sha256="0" * 64)
        bad_sha_rep = kl_ext.evaluate_fp32_splits(ref_env, [("10,21,32", bad_sha_cand, None)])
        self.assertFalse(bad_sha_rep["pass"])
        self.assertFalse(bad_sha_rep["leaderboard"][0]["prompt_set_sha256_match"])

        bad_short_cand = kl_ext.build_suite_a_envelope(_make_rows(base_lp, bad_short=True), layer_split="10,21,32")
        bad_short_rep = kl_ext.evaluate_fp32_splits(ref_env, [("10,21,32", bad_short_cand, None)])
        self.assertFalse(bad_short_rep["pass"])
        self.assertFalse(bad_short_rep["leaderboard"][0]["short_prompt_pass"])

        # 6. CLI `fp32-split-eval` writes deterministic JSON + Markdown
        with tempfile.TemporaryDirectory() as td:
            p_ref = Path(td) / "ref.json"
            p_c1 = Path(td) / "c_10_21_32.json"
            p_vram = Path(td) / "vram.json"
            p_out_j = Path(td) / "eval.json"
            p_out_m = Path(td) / "eval.md"
            p_ref.write_text(json.dumps(ref_env), encoding="utf-8")
            p_c1.write_text(json.dumps(kl_ext.build_suite_a_envelope(_make_rows(near_lp), layer_split="10,21,32")), encoding="utf-8")
            p_vram.write_text(json.dumps({"10,21,32": {"free_mib": [1400, 1350, 1380, 1410]}}), encoding="utf-8")
            rc = kl_ext.main(
                [
                    "fp32-split-eval",
                    "--ref",
                    str(p_ref),
                    "--cand",
                    f"10,21,32={p_c1}",
                    "--vram-json",
                    str(p_vram),
                    "--output-json",
                    str(p_out_j),
                    "--output-md",
                    str(p_out_m),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(p_out_j.read_text(encoding="utf-8"))["pass"])
            self.assertIn("`10,21,32`", p_out_m.read_text(encoding="utf-8"))

    def test_row_invariant_reduction_live_mock_and_failure_detection(self):
        lp_clean = _make_lp_map({"A": 0.80, "B": 0.15, "C": 0.04})

        def clean_transport(payload):
            self.assertEqual(payload["repetition_penalty"], 1.0)
            self.assertEqual(payload["temperature"], 0.0)
            return _mock_chat_resp("A", top_lp=lp_clean, prompt_tokens=128)

        solo, batch = kl_ext.run_live_row_invariance(
            "http://127.0.0.1:8080/v1", "m", concurrency=4, transport=clean_transport
        )
        res_ok = kl_ext.check_row_invariance(solo, batch)
        self.assertTrue(res_ok["pass"])
        self.assertEqual(res_ok["exact_logprobs_match"], "4/4")

        # Inject batch-only logit perturbation -> must FAIL.
        batch_bad = [dict(r) for r in batch]
        batch_bad[1] = {**batch_bad[1], "top1": "B", "top_lp": _make_lp_map({"B": 0.65, "A": 0.30, "C": 0.04})}
        res_bad = kl_ext.check_row_invariance(solo, batch_bad)
        self.assertFalse(res_bad["pass"])
        self.assertEqual(res_bad["top1_match"], "3/4")

    def test_40_layer_moe_router_flip_analyzer_json_and_trace_text(self):
        # 40 clean layers -> 0 flips PASS
        base_layers = [
            {
                "layer": lyr,
                "tokens": [
                    {"token_idx": t, "topk_ids": [1, 2, 3, 4, 5, 6, 7, 8], "topk_weights": [0.25, 0.2, 0.15, 0.1, 0.1, 0.08, 0.07, 0.05], "logits": [2.0, 1.5, 1.0, 0.5]}
                    for t in range(4)
                ],
            }
            for lyr in range(40)
        ]
        res_zero = kl_ext.analyze_moe_router_flips({"layers": base_layers}, {"layers": base_layers})
        self.assertTrue(res_zero["pass"])
        self.assertTrue(res_zero["layer_coverage_complete"])
        self.assertEqual(res_zero["total_flips"], 0)
        self.assertIsNone(res_zero["first_divergence_layer"])

        # Simulate late-layer router cascade starting at layer 12
        cand_layers = json.loads(json.dumps(base_layers))
        for lyr in range(12, 40):
            cand_layers[lyr]["tokens"][0]["topk_ids"][-1] = 99
            cand_layers[lyr]["tokens"][0]["logits"][-1] = 1.25
        res_drift = kl_ext.analyze_moe_router_flips({"layers": base_layers}, {"layers": cand_layers})
        self.assertFalse(res_drift["pass"])
        self.assertEqual(res_drift["first_divergence_layer"], 12)
        self.assertEqual(res_drift["total_flips"], 28)
        self.assertGreater(res_drift["cum_rel_l2"], 0.05)

        # Trace-text parser compatibility
        trace = "ROUTER L=0 T=0 ids=1,2,3,4,5,6,7,8 w=0.2,0.2,0.1,0.1,0.1,0.1,0.1,0.1\n"
        parsed = kl_ext.parse_router_trace_text(trace)
        self.assertEqual(parsed["layers"][0]["layer"], 0)
        self.assertEqual(parsed["layers"][0]["tokens"][0]["topk_ids"], [1, 2, 3, 4, 5, 6, 7, 8])

    def test_cross_node_sm89_vs_sm86_agreement_pass_and_fail_cli(self):
        lp_a = _make_lp_map({"COBALT": 0.90, "SIGMA": 0.06, "OK": 0.03})
        lp_b = _make_lp_map({"COBALT": 0.87, "SIGMA": 0.08, "OK": 0.04})

        def _make_transport(lp_map, *, drop_needle=False):
            def _fn(payload):
                prompt = payload["messages"][0]["content"]
                # Extract needle from prompt
                m = next(ln for ln in prompt.splitlines() if "VERIFICATION_CODE=" in ln)
                needle = m.split("VERIFICATION_CODE=", 1)[1].split()[0]
                if payload.get("logprobs"):
                    return _mock_chat_resp("COBALT", top_lp=lp_map, prompt_tokens=1024)
                return _mock_chat_resp("WRONG-CODE" if drop_needle else needle, prompt_tokens=1024)
            return _fn

        na = kl_ext.capture_cross_node_endpoint(
            "http://127.0.0.1:8080/v1", "m", [512, 1024, 2048], node_label="sm89", transport=_make_transport(lp_a)
        )
        nb = kl_ext.capture_cross_node_endpoint(
            "http://127.0.0.1:8081/v1", "m", [512, 1024, 2048], node_label="sm86", transport=_make_transport(lp_b)
        )
        nb_miss = kl_ext.capture_cross_node_endpoint(
            "http://127.0.0.1:8081/v1", "m", [512, 1024, 2048], node_label="sm86", transport=_make_transport(lp_b, drop_needle=True)
        )

        with tempfile.TemporaryDirectory() as td:
            pa = Path(td) / "a.json"
            pb = Path(td) / "b.json"
            pbad = Path(td) / "b_bad.json"
            out_p = Path(td) / "out.json"
            pa.write_text(json.dumps(na), encoding="utf-8")
            pb.write_text(json.dumps(nb), encoding="utf-8")
            pbad.write_text(json.dumps(nb_miss), encoding="utf-8")

            rc_ok = kl_ext.main(["cross-node", "--node-a-json", str(pa), "--node-b-json", str(pb), "--output-json", str(out_p)])
            self.assertEqual(rc_ok, 0)
            saved = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertTrue(saved["pass"])
            self.assertEqual(saved["needle_agreement"], "3/3")

            rc_fail = kl_ext.main(["cross-node", "--node-a-json", str(pa), "--node-b-json", str(pbad)])
            self.assertEqual(rc_fail, 1)


class TestColdDropDeterminismGate(unittest.TestCase):
    def test_8_of_8_identical_passes_and_single_bitflip_fails_with_diff(self):
        seen_payloads: list[dict] = []

        def clean_transport(payload: dict, run_idx: int) -> dict:
            seen_payloads.append(payload)
            return _mock_chat_resp("1. Ring aligned.\n2. Zero spills.\nAUDIT-OK-42")

        ok = cold_drop.run_cold_drop_gate(
            "http://127.0.0.1:8080/v1",
            "m",
            runs=8,
            concurrency=4,
            prompt_tokens=128,
            node_label="ada-4x4090-m250",
            mem_offset_mhz=-250,
            transport=clean_transport,
        )
        self.assertTrue(ok["pass"])
        self.assertEqual(ok["determinism_ratio"], "8/8")
        self.assertEqual(ok["unique_hashes"], 1)
        self.assertEqual(len(seen_payloads), 8)
        for pl in seen_payloads:
            self.assertEqual(pl["temperature"], 0.0)
            self.assertEqual(pl["seed"], 42)
            self.assertEqual(pl["repetition_penalty"], 1.0)
            self.assertIs(pl["strata_checkpoint"], False)

        # Single silent GDDR6X bitflip on run #5 -> MUST FAIL loudly with exact char offset!
        def bitflip_transport(payload: dict, run_idx: int) -> dict:
            txt = "1. Ring aligned.\n2. Zero spills.\nAUDIT-OK-42"
            if run_idx == 5:
                txt = txt.replace("AUDIT-OK-42", "AUDIT-OK-43")
            return _mock_chat_resp(txt)

        bad = cold_drop.run_cold_drop_gate(
            "http://127.0.0.1:8080/v1",
            "m",
            runs=8,
            concurrency=2,
            prompt_tokens=128,
            node_label="ampere-2x3090-m250",
            mem_offset_mhz=-250,
            transport=bitflip_transport,
        )
        self.assertFalse(bad["pass"])
        self.assertEqual(bad["determinism_ratio"], "7/8")
        self.assertEqual(bad["unique_hashes"], 2)
        self.assertEqual(len(bad["divergences"]), 1)
        self.assertEqual(bad["divergences"][0]["run_index"], 5)
        self.assertIsNotNone(bad["divergences"][0]["diff"])

        # Offline CLI verification
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ok.json"
            p_ok.write_text(json.dumps(ok), encoding="utf-8")
            self.assertEqual(cold_drop.main(["--offline-json", str(p_ok), "--runs", "8"]), 0)

            p_bad = Path(td) / "bad.json"
            p_bad.write_text(json.dumps(bad), encoding="utf-8")
            self.assertEqual(cold_drop.main(["--offline-json", str(p_bad), "--runs", "8"]), 1)


class TestLoraScaleEvalHarness(unittest.TestCase):
    def test_controlled_lora_scale_sweep_scores_all_4_pillars_and_enforces_repeat_penalty_1_0(self):
        seen_rp: list[tuple[float, float]] = []

        def mock_transport(payload: dict) -> dict:
            seen_rp.append((float(payload["repetition_penalty"]), float(payload["repeat_penalty"])))
            scale = float(payload["lora_scale"])
            prompt = payload["messages"][0]["content"]

            if "Search directory" in prompt:
                args = {"directory": "engine/src/agx", "pattern": "kgrp32", "max_results": 10}
                return _mock_chat_resp(
                    "",
                    reasoning="Finding kgrp32 in agx.",
                    tool_calls=[{"id": "c1", "type": "function", "function": {"name": "search_files", "arguments": json.dumps(args)}}],
                    finish="tool_calls",
                    reasoning_tokens=12,
                )
            if "apply_patch" in prompt:
                # Scale 0.75 simulates degraded over-scaled LoRA leaking `</think>` into JSON args!
                if scale >= 0.75:
                    raw = '{"path": "app/config.py", "edits": [{"old_text": "TIMEOUT = 5</think>", "new_text": "TIMEOUT = 30"}]}'
                else:
                    raw = json.dumps({"path": "app/config.py", "edits": [{"old_text": "TIMEOUT = 5", "new_text": "TIMEOUT = 30"}]})
                return _mock_chat_resp(
                    "",
                    reasoning="Patching timeout.",
                    tool_calls=[{"id": "c2", "type": "function", "function": {"name": "apply_patch", "arguments": raw}}],
                    finish="tool_calls",
                    reasoning_tokens=18,
                )
            if "censored_sym_kl" in prompt:
                args = {"directory": "tools/agx", "pattern": "censored_sym_kl"}
                return _mock_chat_resp(
                    "",
                    reasoning="Locating censored_sym_kl.",
                    tool_calls=[{"id": "c3", "type": "function", "function": {"name": "search_files", "arguments": json.dumps(args)}}],
                    finish="tool_calls",
                    reasoning_tokens=15,
                )
            if "17 * 23" in prompt:
                # Scale 0.0 simulates mild irrelevance tool hallucination; 0.35 & 0.50 refuse cleanly!
                if scale == 0.0:
                    return _mock_chat_resp(
                        "",
                        tool_calls=[{"id": "c4", "type": "function", "function": {"name": "search_files", "arguments": '{"directory":".","pattern":"17"}'}}],
                        finish="tool_calls",
                    )
                return _mock_chat_resp("391", reasoning="17 * 23 = 391.", reasoning_tokens=10)
            if "merge_intervals" in prompt:
                code = (
                    "```python\n"
                    "def merge_intervals(intervals):\n"
                    "    if not intervals:\n"
                    "        return []\n"
                    "    intervals = sorted(intervals)\n"
                    "    out = [list(intervals[0])]\n"
                    "    for s, e in intervals[1:]:\n"
                    "        if s <= out[-1][1]:\n"
                    "            out[-1][1] = max(out[-1][1], e)\n"
                    "        else:\n"
                    "            out.append([s, e])\n"
                    "    return out\n"
                    "```"
                )
                return _mock_chat_resp(code, reasoning="Sort then merge.", reasoning_tokens=20)
            if "is_balanced" in prompt:
                code = (
                    "```python\n"
                    "def is_balanced(s: str) -> bool:\n"
                    "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                    "    st = []\n"
                    "    for ch in s:\n"
                    "        if ch in '([{':\n"
                    "            st.append(ch)\n"
                    "        elif ch in pairs:\n"
                    "            if not st or st.pop() != pairs[ch]:\n"
                    "                return False\n"
                    "    return not st\n"
                    "```"
                )
                return _mock_chat_resp(code, reasoning="Use a stack.", reasoning_tokens=16)
            if "vault passkey" in prompt:
                line = next(ln for ln in prompt.splitlines() if "The vault passkey is " in ln)
                key = line.split("The vault passkey is ", 1)[1].split(".")[0]
                return _mock_chat_resp(key, reasoning="Found secret.", reasoning_tokens=8)
            raise AssertionError(f"Unexpected prompt: {prompt[:80]}")

        suite = lora_eval.default_probe_suite(needle_filler_lines=12)
        # Default MUST refuse executing model-generated code unless allow_unsafe_exec=True is explicit.
        safe_res = lora_eval.score_coding_task(suite[4], _mock_chat_resp("```python\ndef merge_intervals(x): return x\n```"))
        self.assertFalse(safe_res["pass"])
        self.assertIn("unsafe_exec_disabled", safe_res["reason"])

        report = lora_eval.run_lora_scale_sweep(
            "http://127.0.0.1:8080/v1",
            "m",
            scales=(0.0, 0.35, 0.50, 0.75),
            tasks=suite,
            allow_unsafe_exec=True,
            transport=mock_transport,
        )
        self.assertTrue(all(rp == (1.0, 1.0) for rp in seen_rp))
        self.assertTrue(report["any_scale_passed_safety"])
        by_scale = {row["lora_scale"]: row for row in report["summary"]}
        self.assertEqual(by_scale[0.35]["tool_call_score"], 1.0)
        self.assertEqual(by_scale[0.35]["coding_score"], 1.0)
        self.assertEqual(by_scale[0.35]["needle_score"], 1.0)
        self.assertEqual(by_scale[0.35]["think_cleanliness_score"], 1.0)
        self.assertTrue(by_scale[0.35]["safety_gate_pass"])
        # Scale 0.75 failed safety gate due to leaked `</think>` in tool args!
        self.assertFalse(by_scale[0.75]["safety_gate_pass"])
        self.assertLess(by_scale[0.75]["tool_call_score"], 1.0)
        # Scale 0.35 wins tie-break (lowest scale with composite 1.0)
        self.assertEqual(report["recommended_scale"], 0.35)

    def test_tail_repetition_loop_and_think_cleanliness_audit(self):
        loop_text = "Normal intro. " + ("repeat this exact phrase! " * 10)
        self.assertTrue(lora_eval.has_tail_repetition_loop(loop_text))
        self.assertFalse(lora_eval.has_tail_repetition_loop("Normal non-repeating answer with code `x = 1`."))

        bad_empty = _mock_chat_resp("", reasoning="Long thought with no answer.")
        audit_empty = lora_eval.audit_think_cleanliness(bad_empty)
        self.assertFalse(audit_empty["clean"])
        self.assertIn("empty_answer_after_thinking", audit_empty["issues"])

        bad_leak = _mock_chat_resp("Answer </think> oops")
        audit_leak = lora_eval.audit_think_cleanliness(bad_leak)
        self.assertFalse(audit_leak["clean"])
        self.assertIn("leaked_think_tag_in_content", audit_leak["issues"])


if __name__ == "__main__":
    unittest.main()
