#!/usr/bin/env python3
"""Unit tests for Wave 3 Off-Box Evaluation Harness (`terminal/benchmarks/eval_harness/`).

Covers:
- `datasets/manifest.lock.json` verified 40-hex upstream SHAs + `source_type` (`huggingface` | `github`)
  and hard failure (`DatasetCacheMissingError`) on missing/mismatched `openai/mrcr` offline cache.
- PERMANENT MODEL BAN (`claude-*`, `anthropic/*`, `sonnet`, `opus`, `haiku`), `:8096` raw-port ban,
  fail-closed `--fail-on-error=0.05`, and Caddy internal CA TLS mount (`ca_cert_path`).
- 5-Metric Zero-LLM-Judge Deterministic Scorecard (`#181`, `#219`, `#224`):
  - Log-space `math.lgamma` exact two-sided McNemar (`discordant = 1200`, zero `OverflowError`),
  - Small-`N` exact-tie dual regression gate (`m1`, `m4`, `m5`),
  - Fail-closed `hard_invariants={}` (`NO_GO` on missing/`None` keys),
  - Unclosed `<think>` truncation guard (`r_toks > 0`, `stripped == ""`, MRCR `False`),
  - Inspect `state.output.message.tool_calls` normalization + `collapsed` rejection,
  - Process-group child-tree kill on sandboxed execution timeout + `entry_point.isidentifier()`.
- All 8 Inspect AI `@task`s (`Tier 2`, `Tier 3`, `--track vision`), Harbor parser, `run_tier.py`,
  and 6-hour (`72` stationary 5-min bins) `agx_endurance_soak.py` (including `goodput_qps > 0`
  and fractional-hour `math.ceil(hours)` coverage).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.eval_harness.agx_endurance_soak import (
    evaluate_endurance_soak,
    generate_endurance_schedule,
)
from benchmarks.eval_harness.dataset_loader import (
    DatasetCacheMissingError,
    assert_no_banned_model_identifier,
    load_manifest_lock,
    load_openai_mrcr_samples,
)
from benchmarks.eval_harness.harbor_runner import (
    build_harbor_docker_command,
    parse_harbor_job_results,
)
from benchmarks.eval_harness.inspect_tasks import (
    agx_tier2_bfcl_schema_task,
    agx_tier2_coding_and_schema_task,
    agx_tier2_livebench_reasoning_task,
    agx_tier2_mrcr_task,
    agx_tier3_deep_audit_task,
    agx_tier3_locodiff_task,
    agx_tier3_ruler_task,
    agx_vision_track_task,
    build_inspect_docker_command,
    deterministic_locodiff_scorer,
    deterministic_ruler_scorer,
    deterministic_schema_scorer,
    score_mrcr_completion_deterministic,
    score_python_code_pass_at_1,
)
from benchmarks.eval_harness.run_tier import build_tier_execution_plan
from benchmarks.eval_harness.scorecard_stats import (
    benjamini_hochberg_fdr,
    detect_thinking_collapse_or_loop,
    evaluate_tier2_five_metric_scorecard,
    exact_mcnemar_two_sided,
    extract_thinking_tokens_and_body,
    validate_strict_json_or_tool_call,
)
from benchmarks.serving_eval.agx_stateful_goodput_sweep import RequestOutcome

EXPECTED_UPSTREAM_REVISIONS = {
    "openai/mrcr": ("huggingface", "openai/mrcr", "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"),
    "nvidia/ruler": ("github", "NVIDIA/RULER", "db43f92ff634bbce1c33d1fb15858aec4bba509a"),
    "adobe-research/nolima": ("github", "adobe-research/NoLiMa", "cb14780b249fecf2851127b2101a062c1b2c6430"),
    "abanteai/locodiff-bench": ("github", "AbanteAI/LoCoDiff-bench", "f6fb4be4db4298616c4a20ec8bcc396b010b0d6d"),
    "evalplus/humanevalplus": ("huggingface", "evalplus/humanevalplus", "d32357cf319e50e9c8d8dab5ea876c72b0fd321b"),
    "gorilla-llm/bfcl": ("huggingface", "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"),
    "livebench/reasoning": ("huggingface", "livebench/reasoning", "6fc6498a5dfba553f69f4413feabade1f1a2d384"),
    "mmmu/vision": ("huggingface", "MMMU/MMMU", "876ce5cb130f7f7e290ce4d9984357737d4db5cf"),
}


def _populate_pinned_cache_fixture(cache_root: Path) -> None:
    manifest = load_manifest_lock()
    sample_patch = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2"
    sample_rows_by_key = {
        "openai/mrcr": [
            {
                "task_id": "mrcr_20k_4n_001",
                "prompt": "Disambiguate the 4th code block.",
                "answer": "ANCHOR_9921: exact target value",
                "random_string_to_prepend": "ANCHOR_9921:",
                "n_needles": 4,
                "context_tokens_rung": 20000,
            },
            {
                "task_id": "mrcr_400k_8n_002",
                "prompt": "Disambiguate the 8th needle at 400K.",
                "answer": "ANCHOR_4410: deep 400k value",
                "random_string_to_prepend": "ANCHOR_4410:",
                "n_needles": 8,
                "context_tokens_rung": 400000,
            },
        ],
        "evalplus/humanevalplus": [
            {
                "task_id": "HumanEval/0",
                "prompt": "def add_two(x: int, y: int) -> int:\n",
                "entry_point": "add_two",
                "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
            }
        ],
        "gorilla-llm/bfcl": [
            {
                "task_id": "bfcl_001",
                "messages": [{"role": "user", "content": "Query node"}],
                "tools": [{"name": "get_node"}],
                "json_schema": {"type": "object", "properties": {"node": {"type": "string"}}, "required": ["node"]},
            }
        ],
        "livebench/reasoning": [
            {
                "task_id": "lb_001",
                "prompt": "Compute 17 * 19.",
                "ground_truth": "323",
            }
        ],
        "nvidia/ruler": [
            {
                "task_id": "ruler_200k_001",
                "prompt": "Find needle key.",
                "expected_needles": ["NEEDLE_77", "NEEDLE_88"],
                "context_tokens_rung": 200000,
            }
        ],
        "adobe-research/nolima": [
            {
                "task_id": "nolima_150k_001",
                "prompt": "Infer latent location.",
                "answer": "Reykjavik",
                "context_tokens_rung": 150000,
            }
        ],
        "abanteai/locodiff-bench": [
            {
                "task_id": "locodiff_260k_001",
                "prompt": "Reconstruct file state.",
                "expected_patch_sha256": hashlib.sha256(sample_patch.encode("utf-8")).hexdigest(),
                "context_tokens_rung": 260000,
            }
        ],
        "mmmu/vision": [
            {
                "task_id": "mmmu_vis_001",
                "prompt": "Read chart peak value.",
                "image_sha256": "b" * 64,
                "image_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                "answer": "42",
            }
        ],
    }
    for ds_key, rows in sample_rows_by_key.items():
        entry = manifest["datasets"][ds_key]
        ds_dir = cache_root / ds_key.replace("/", "___") / entry["revision"]
        ds_dir.mkdir(parents=True, exist_ok=True)
        (ds_dir / "manifest_pin.json").write_text(
            json.dumps({
                "source_type": entry["source_type"],
                "repo_id": entry["repo_id"],
                "revision": entry["revision"],
            }),
            encoding="utf-8",
        )
        (ds_dir / "data.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
        )


class TestDatasetPinsAndBans(unittest.TestCase):
    def test_manifest_lock_contains_verified_upstream_shas_and_source_types(self) -> None:
        manifest = load_manifest_lock()
        for ds_key, (exp_src, exp_repo, exp_rev) in EXPECTED_UPSTREAM_REVISIONS.items():
            entry = manifest["datasets"][ds_key]
            self.assertEqual(entry["source_type"], exp_src)
            self.assertEqual(entry["repo_id"], exp_repo)
            self.assertEqual(entry["revision"], exp_rev)

    def test_mrcr_loader_fails_hard_when_offline_cache_missing_or_wrong_revision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty_cache = Path(td) / "missing_cache"
            with self.assertRaises(DatasetCacheMissingError):
                load_openai_mrcr_samples(cache_root=empty_cache)

            manifest = load_manifest_lock()
            entry = manifest["datasets"]["openai/mrcr"]
            ds_dir = empty_cache / "openai___mrcr" / entry["revision"]
            ds_dir.mkdir(parents=True, exist_ok=True)
            (ds_dir / "manifest_pin.json").write_text(
                json.dumps({"source_type": "huggingface", "repo_id": "openai/mrcr", "revision": "0" * 40}),
                encoding="utf-8",
            )
            with self.assertRaises(DatasetCacheMissingError):
                load_openai_mrcr_samples(cache_root=empty_cache)

    def test_permanent_model_ban_gateway_port_ban_fail_on_error_and_ca_cert_mount(self) -> None:
        for banned in ("claude-3-5-sonnet", "anthropic/claude-opus-4", "haiku-latest"):
            with self.assertRaisesRegex(ValueError, "PERMANENT MODEL BAN"):
                assert_no_banned_model_identifier(banned)
        self.assertEqual(assert_no_banned_model_identifier("default"), "default")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ca_file = p / "caddy-root-ca.crt"
            ca_file.write_text("-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n", encoding="utf-8")

            inspect_cmd = build_inspect_docker_command(
                task_target="terminal/benchmarks/eval_harness/inspect_tasks.py@agx_tier2_mrcr_task",
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                cache_dir=p,
                log_dir=p,
                ca_cert_path=ca_file,
            )
            self.assertIn("--fail-on-error=0.05", inspect_cmd)
            self.assertNotIn("--no-fail-on-error", inspect_cmd)
            self.assertTrue(any("/etc/ssl/certs/gateway-ca.crt:ro" in arg for arg in inspect_cmd))
            self.assertTrue(any("/tmp/combined-ca.crt" in arg for arg in inspect_cmd))

            harbor_cmd = build_harbor_docker_command(
                dataset_or_path="terminal-bench-core==0.1.1",
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                jobs_dir=p,
                ca_cert_path=ca_file,
            )
            self.assertTrue(any("/etc/ssl/certs/gateway-ca.crt:ro" in arg for arg in harbor_cmd))
            self.assertTrue(any("/tmp/combined-ca.crt" in arg for arg in harbor_cmd))

            with self.assertRaisesRegex(ValueError, "8096"):
                build_inspect_docker_command(
                    task_target="terminal/benchmarks/eval_harness/inspect_tasks.py@agx_tier2_mrcr_task",
                    base_url="http://127.0.0.1:8096/v1",
                    model="default",
                    cache_dir=p,
                    log_dir=p,
                )
            with self.assertRaisesRegex(ValueError, "PERMANENT MODEL BAN"):
                build_harbor_docker_command(
                    dataset_or_path="terminal-bench-core==0.1.1",
                    base_url="https://127.0.0.1:18443/v1",
                    model="anthropic/claude-sonnet",
                    jobs_dir=p,
                )


class TestDeterministicScorersAndFiveMetricScorecard(unittest.TestCase):
    def test_deterministic_mrcr_unclosed_think_code_injection_and_tool_calls(self) -> None:
        self.assertTrue(
            score_mrcr_completion_deterministic(
                "<think>Checking 4th block</think>\nANCHOR_9921: exact target value",
                "ANCHOR_9921: exact target value",
                "ANCHOR_9921:",
            )
        )
        # Unclosed <think> truncation (#224 item 3): must count reasoning words, strip tail, and fail MRCR!
        r_toks_trunc, stripped_trunc, _ = extract_thinking_tokens_and_body(
            "<think>ANCHOR_9921: exact target value still thinking"
        )
        self.assertGreater(r_toks_trunc, 0)
        self.assertEqual(stripped_trunc, "")
        self.assertFalse(
            score_mrcr_completion_deterministic(
                "<think>ANCHOR_9921: exact target value",
                "ANCHOR_9921: exact target value",
                "ANCHOR_9921:",
            )
        )

        # Sandboxed Python code execution pass@1 + entry_point identifier validation + timeout child-tree kill (#224 item 4)
        good_code = "<think>add</think>\n```python\ndef add_two(x: int, y: int) -> int:\n    return x + y\n```"
        test_harness = "def check(candidate):\n    assert candidate(4, 7) == 11\n"
        self.assertTrue(score_python_code_pass_at_1(good_code, test_harness, "add_two"))
        self.assertFalse(score_python_code_pass_at_1(good_code, test_harness, "__import__('os').system('echo bad')"))
        hung_code = "import time\ndef hang_fn(x):\n    time.sleep(30)\n    return x\n"
        self.assertFalse(
            score_python_code_pass_at_1(hung_code, "def check(c):\n    c(1)\n", "hang_fn", timeout_s=0.4)
        )

        # Strict JSON Schema & collapsed loop rejection (#224 item 2b)
        schema = {"type": "object", "properties": {"node": {"type": "string"}}, "required": ["node"], "additionalProperties": False}
        loop_prefix = "<think>" + (" ".join(["alpha beta gamma delta epsilon zeta eta theta"] * 8)) + "</think>"
        self.assertTrue(validate_strict_json_or_tool_call({"content": "<think>ok</think>{\"node\": \"n1\"}"}, expected_schema=schema))
        self.assertFalse(validate_strict_json_or_tool_call({"content": loop_prefix + "{\"node\": \"n1\"}"}, expected_schema=schema))

        # Inspect deterministic_schema_scorer extracting state.output.message.tool_calls (#224 item 2a)
        scorer_fn = deterministic_schema_scorer()
        fake_tc = SimpleNamespace(function="get_node", arguments={"node": "gpu0"})
        fake_state = SimpleNamespace(
            output=SimpleNamespace(completion="", message=SimpleNamespace(tool_calls=[fake_tc])),
            metadata={"json_schema": schema, "allowed_tools": ["get_node"]},
        )
        score_res = asyncio.run(scorer_fn(fake_state, SimpleNamespace(text="")))
        self.assertIn(str(score_res.value), ("C", "1", "1.0", "True"))

        # RULER & LoCoDiff deterministic scorers
        ruler_fn = deterministic_ruler_scorer()
        r_state = SimpleNamespace(
            output=SimpleNamespace(completion="<think>scan</think>Found NEEDLE_77 and NEEDLE_88."),
            metadata={"expected_needles": ["NEEDLE_77", "NEEDLE_88"]},
        )
        self.assertIn(str(asyncio.run(ruler_fn(r_state, SimpleNamespace(text=""))).value), ("C", "1", "1.0", "True"))

        patch_txt = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2"
        loco_fn = deterministic_locodiff_scorer()
        l_state = SimpleNamespace(output=SimpleNamespace(completion=f"```diff\n{patch_txt}\n```"), metadata={})
        l_target = SimpleNamespace(text=hashlib.sha256(patch_txt.encode("utf-8")).hexdigest())
        self.assertIn(str(asyncio.run(loco_fn(l_state, l_target)).value), ("C", "1", "1.0", "True"))

    def test_five_metric_scorecard_mcnemar_l330_fdr_and_fail_closed_empty_hard_invariants(self) -> None:
        exec_pairs = [{"cand_pass": True, "ref_pass": True} for _ in range(48)] + [
            {"cand_pass": True, "ref_pass": False},
            {"cand_pass": False, "ref_pass": False},
        ]
        schema_pairs = [{"cand_adherent": True, "ref_adherent": True} for _ in range(50)]
        thinking_pairs = [
            {"cand_reasoning_tokens": 210, "ref_reasoning_tokens": 200, "cand_finish_reason": "stop", "cand_collapsed": False}
            for _ in range(40)
        ]
        longctx_cand = [
            {"task_id": f"t_{i}", "rung": 200000 if i % 2 == 0 else 400000, "concurrency": 1, "passed": True}
            for i in range(40)
        ] + [{"task_id": "unmatched_480k", "rung": 480000, "concurrency": 8, "passed": False}]
        longctx_ref = [
            {"task_id": f"t_{i}", "rung": 200000 if i % 2 == 0 else 400000, "concurrency": 1, "passed": True}
            for i in range(40)
        ]
        wall_pairs = [{"cand_wall_s": 9.8, "ref_wall_s": 10.0} for _ in range(40)]
        clean_hard = {
            "new_xids": 0,
            "cross_agent_leaks": 0,
            "nonfinite": 0,
            "sm89_disallowed_spills": 0,
            "banned_tokens": 0,
            "dropped_usage_rows": 0,
            "missing_dataset_cache": 0,
        }

        card_ok = evaluate_tier2_five_metric_scorecard(
            exec_pairs=exec_pairs,
            schema_pairs=schema_pairs,
            thinking_pairs=thinking_pairs,
            longctx_cand=longctx_cand,
            longctx_ref=longctx_ref,
            walltime_pairs=wall_pairs,
            hard_invariants=clean_hard,
        )
        self.assertEqual(card_ok["verdict"], "PASS")
        self.assertEqual(card_ok["metrics"]["long_context_retrieval"]["common_intersection_count"], 40)

        # Fail-closed empty hard_invariants={} (#224 item 1) -> MUST return NO_GO!
        card_empty_hard = evaluate_tier2_five_metric_scorecard(
            exec_pairs=exec_pairs,
            schema_pairs=schema_pairs,
            thinking_pairs=thinking_pairs,
            longctx_cand=longctx_cand,
            longctx_ref=longctx_ref,
            walltime_pairs=wall_pairs,
            hard_invariants={},
        )
        self.assertEqual(card_empty_hard["verdict"], "NO_GO")
        self.assertFalse(any(v for k, v in card_empty_hard["hard_invariants_unadjusted"].items() if k != "zero_thinking_collapse_loops"))

        # True wall-time regression (cand 12.5s vs ref 10.0s) MUST yield small p_value_regression and NO_GO
        reg_wall_pairs = [{"cand_wall_s": 12.5, "ref_wall_s": 10.0} for _ in range(40)]
        card_wall_reg = evaluate_tier2_five_metric_scorecard(
            exec_pairs=exec_pairs,
            schema_pairs=schema_pairs,
            thinking_pairs=thinking_pairs,
            longctx_cand=longctx_cand,
            longctx_ref=longctx_ref,
            walltime_pairs=reg_wall_pairs,
            hard_invariants=clean_hard,
        )
        self.assertEqual(card_wall_reg["verdict"], "NO_GO")
        self.assertTrue(card_wall_reg["bh_fdr_q05"]["m5_walltime_efficiency"]["fdr_significant_regression"])

    def test_mcnemar_large_discordant_no_overflow_and_small_n_exact_tie_passes(self) -> None:
        cand_big = [True] * 600 + [False] * 600
        ref_big = [False] * 600 + [True] * 600
        mc_big = exact_mcnemar_two_sided(cand_big, ref_big)
        self.assertEqual(mc_big["n10_cand_only"], 600)
        self.assertAlmostEqual(mc_big["p_value_two_sided"], 1.0, places=6)

        tie_exec = (
            [{"cand_pass": True, "ref_pass": True} for _ in range(34)]
            + [{"cand_pass": True, "ref_pass": False} for _ in range(2)]
            + [{"cand_pass": False, "ref_pass": True} for _ in range(2)]
            + [{"cand_pass": False, "ref_pass": False} for _ in range(2)]
        )
        tie_lc_cand = (
            [{"task_id": f"lt_{i}", "rung": 200000, "concurrency": 1, "passed": True} for i in range(34)]
            + [{"task_id": f"lt_{34+i}", "rung": 200000, "concurrency": 1, "passed": True} for i in range(2)]
            + [{"task_id": f"lt_{36+i}", "rung": 200000, "concurrency": 1, "passed": False} for i in range(4)]
        )
        tie_lc_ref = (
            [{"task_id": f"lt_{i}", "rung": 200000, "concurrency": 1, "passed": True} for i in range(34)]
            + [{"task_id": f"lt_{34+i}", "rung": 200000, "concurrency": 1, "passed": False} for i in range(2)]
            + [{"task_id": f"lt_{36+i}", "rung": 200000, "concurrency": 1, "passed": True} for i in range(2)]
            + [{"task_id": f"lt_{38+i}", "rung": 200000, "concurrency": 1, "passed": False} for i in range(2)]
        )
        tie_wall = (
            [{"cand_wall_s": 10.4, "ref_wall_s": 10.0} for _ in range(20)]
            + [{"cand_wall_s": 9.6153846, "ref_wall_s": 10.0} for _ in range(20)]
        )
        tie_card = evaluate_tier2_five_metric_scorecard(
            exec_pairs=tie_exec,
            schema_pairs=[{"cand_adherent": True, "ref_adherent": True} for _ in range(40)],
            thinking_pairs=[
                {"cand_reasoning_tokens": 200, "ref_reasoning_tokens": 200, "cand_finish_reason": "stop", "cand_collapsed": False}
                for _ in range(40)
            ],
            longctx_cand=tie_lc_cand,
            longctx_ref=tie_lc_ref,
            walltime_pairs=tie_wall,
            hard_invariants={
                "new_xids": 0,
                "cross_agent_leaks": 0,
                "nonfinite": 0,
                "sm89_disallowed_spills": 0,
                "banned_tokens": 0,
                "dropped_usage_rows": 0,
                "missing_dataset_cache": 0,
            },
        )
        self.assertEqual(tie_card["verdict"], "PASS")
        self.assertFalse(tie_card["metrics"]["executed_pass_at_1"]["non_inferiority_proven"])
        self.assertTrue(tie_card["metrics"]["executed_pass_at_1"]["passed"])


class TestInspectTasksHarborTierRunnerAnd6hSoak(unittest.TestCase):
    def test_all_8_inspect_tasks_and_run_tier_plans_wire_every_pinned_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "cache"
            _populate_pinned_cache_fixture(cache_dir)

            self.assertEqual(len(agx_tier2_mrcr_task(cache_dir=str(cache_dir), rungs=(20000, 400000)).dataset), 2)
            self.assertEqual(len(agx_tier2_coding_and_schema_task(cache_dir=str(cache_dir)).dataset), 1)
            self.assertEqual(len(agx_tier2_bfcl_schema_task(cache_dir=str(cache_dir)).dataset), 1)
            self.assertEqual(len(agx_tier2_livebench_reasoning_task(cache_dir=str(cache_dir)).dataset), 1)
            self.assertEqual(len(agx_tier3_deep_audit_task(cache_dir=str(cache_dir)).dataset), 1)
            self.assertEqual(len(agx_tier3_ruler_task(cache_dir=str(cache_dir)).dataset), 1)
            self.assertEqual(len(agx_tier3_locodiff_task(cache_dir=str(cache_dir)).dataset), 1)
            self.assertEqual(len(agx_vision_track_task(cache_dir=str(cache_dir)).dataset), 1)

            # Tier 2 text plan must include all 4 Inspect tasks + 1 Harbor command == 5 commands
            p2 = build_tier_execution_plan(
                tier=2,
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                track="text",
                cache_dir=cache_dir,
                work_dir=Path(td) / "work",
                verify_cache=True,
            )
            self.assertEqual(len(p2["commands"]), 5)

            # Tier 3 --track vision must APPEND vision task onto the 4 Tier 3 text tasks == 5 commands
            p3_vis = build_tier_execution_plan(
                tier=3,
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                track="vision",
                cache_dir=cache_dir,
                work_dir=Path(td) / "work",
                verify_cache=True,
            )
            self.assertEqual(len(p3_vis["commands"]), 5)
            joined_t3 = " ".join(" ".join(c) for c in p3_vis["commands"])
            for req_fn in (
                "agx_tier2_mrcr_task",
                "agx_tier3_deep_audit_task",
                "agx_tier3_ruler_task",
                "agx_tier3_locodiff_task",
                "agx_vision_track_task",
            ):
                self.assertIn(req_fn, joined_t3)

            harbor_dir = Path(td) / "harbor_job" / "trial_001"
            harbor_dir.mkdir(parents=True, exist_ok=True)
            (harbor_dir / "result.json").write_text(
                json.dumps({"task_id": "tbench_001", "reward": 1.0, "duration_sec": 14.5}),
                encoding="utf-8",
            )
            self.assertEqual(
                parse_harbor_job_results(Path(td) / "harbor_job"),
                [{"task_id": "tbench_001", "passed": True, "wall_s": 14.5}],
            )

    def test_6h_endurance_soak_72_bins_hourly_telemetry_and_zero_goodput_guard(self) -> None:
        n_bins, sched = generate_endurance_schedule(0.10, hours=6.0, seed=101)
        self.assertEqual(n_bins, 72)

        outcomes: list[RequestOutcome] = []
        for b in (1, 2, 3, 69, 70, 71):
            for j in range(30):
                outcomes.append(
                    RequestOutcome(
                        req_id=f"b{b}_{j}",
                        session_id=f"soak_sess_{j:03d}",
                        is_warm=(j % 5 != 0),
                        status_code=200,
                        ttft_ms=1750.0 if b <= 3 else 1820.0,
                        itl_p95_ms=41.0 if b <= 3 else 42.5,
                        total_ms=5500.0,
                        completion_tokens=256,
                        recalled_tag=True,
                        cross_agent_leak=False,
                        bin_index=b,
                        itl_samples_ms=(40.0, 41.0, 42.0),
                    )
                )

        full_telemetry = [
            {
                "elapsed_s": h * 3600.0 + offset,
                "vm_rss_mib": 4100.0 + h * 12.0,
                "vm_swap_kb": 0,
                "min_vram_free_mib": 920.0,
                "max_temp_c": 67.0,
                "new_xids": 0,
            }
            for h in range(6)
            for offset in (900.0, 2400.0)
        ]
        soak_end = "2026-12-03T10:00:00Z"
        smokes = [
            {"passed": True, "timestamp_utc": "2026-12-03T10:01:00Z"},
            {"passed": True, "timestamp_utc": "2026-12-03T10:02:00Z"},
            {"passed": True, "timestamp_utc": "2026-12-03T10:03:00Z"},
        ]
        ok_soak = evaluate_endurance_soak(
            outcomes,
            hours=6.0,
            soak_end_utc=soak_end,
            telemetry_samples=full_telemetry,
            evictions_total=320,
            post_soak_smokes=smokes,
        )
        self.assertEqual(ok_soak["verdict"], "PASS")

        # Zero-goodput outcomes (e.g. HTTP 200 but 100% SLO breach) MUST fail positive_goodput_both_windows
        zero_gp_outcomes = [
            RequestOutcome(
                req_id=o.req_id,
                session_id=o.session_id,
                is_warm=o.is_warm,
                status_code=200,
                ttft_ms=99999.0,
                itl_p95_ms=999.0,
                total_ms=99999.0,
                completion_tokens=256,
                recalled_tag=True,
                bin_index=o.bin_index,
            )
            for o in outcomes
        ]
        bad_gp = evaluate_endurance_soak(
            zero_gp_outcomes,
            hours=6.0,
            soak_end_utc=soak_end,
            telemetry_samples=full_telemetry,
            evictions_total=320,
            post_soak_smokes=smokes,
        )
        self.assertEqual(bad_gp["verdict"], "FAIL")
        self.assertFalse(bad_gp["checks"]["positive_goodput_both_windows"])

    def test_redteam_parity_and_mmlu_hardening(self) -> None:
        from benchmarks.eval_harness.inspect_tasks import score_mmlu_pro_choice
        from benchmarks.eval_harness.parity_native_vs_agx import compare_greedy_outputs

        # NaN logprob must fail closed (never clamp to KL = 0.0 PASS)
        nan_rep = compare_greedy_outputs(
            [{"text": "4", "logprobs": [{"token": "4", "logprob": float("nan"), "top_logprobs": []}]}],
            [{"text": "4", "logprobs": [{"token": "4", "logprob": -0.1, "top_logprobs": []}]}],
        )
        self.assertEqual(nan_rep["verdict"], "FAIL")
        self.assertEqual(nan_rep["nonfinite_count"], 1)

        # Empty logprobs must fail closed (never vacuous PASS)
        empty_rep = compare_greedy_outputs(
            [{"text": "", "logprobs": []}],
            [{"text": "", "logprobs": []}],
        )
        self.assertEqual(empty_rep["verdict"], "FAIL")
        self.assertEqual(empty_rep["total_aligned_tokens"], 0)

        # MMLU-Pro: reject multi-char expected_letter, support \boxed{\text{B}}, ignore list item headers
        self.assertFalse(score_mmlu_pro_choice("Answer: A", "AB"))
        self.assertTrue(score_mmlu_pro_choice(r"\boxed{\text{B}}", "B"))
        self.assertTrue(score_mmlu_pro_choice("A) first\nD) last\nTherefore the answer is B.", "B"))

    def test_eval1_bfcl_irrelevance_refusal_polarity(self) -> None:
        tool_schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }
        # Irrelevance sample: refusing with plain text (no tool_calls) MUST pass
        self.assertTrue(
            validate_strict_json_or_tool_call(
                {"content": "<think>No matching tool.</think>\nI cannot help with that using the provided tools.", "tool_calls": []},
                expected_schema=tool_schema,
                allowed_tool_names=["get_weather"],
                tool_schemas={"get_weather": tool_schema},
                expect_irrelevance=True,
            )
        )
        # Irrelevance sample: emitting a tool_call MUST fail
        self.assertFalse(
            validate_strict_json_or_tool_call(
                {"content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}]},
                expected_schema=tool_schema,
                allowed_tool_names=["get_weather"],
                tool_schemas={"get_weather": tool_schema},
                expect_irrelevance=True,
            )
        )
        # Irrelevance sample: emitting a JSON tool-call object or list in content MUST fail
        self.assertFalse(
            validate_strict_json_or_tool_call(
                {"content": '{"name": "get_weather", "arguments": {"city": "Paris"}}', "tool_calls": []},
                allowed_tool_names=["get_weather"],
                expect_irrelevance=True,
            )
        )
        self.assertFalse(
            validate_strict_json_or_tool_call(
                {"content": '[{"name": "get_weather", "arguments": {"city": "Paris"}}]', "tool_calls": []},
                allowed_tool_names=["get_weather"],
                expect_irrelevance=True,
            )
        )
        # Irrelevance sample: unclosed <think> truncation fails (not collapsed=True? Check loop too)
        loop_text = "<think>" + (" ".join(["alpha beta gamma delta epsilon zeta eta theta"] * 8)) + "</think>Cannot do."
        self.assertFalse(
            validate_strict_json_or_tool_call(
                {"content": loop_text, "tool_calls": []},
                allowed_tool_names=["get_weather"],
                expect_irrelevance=True,
            )
        )
        # Non-irrelevance sample still requires a valid tool call
        self.assertFalse(
            validate_strict_json_or_tool_call(
                {"content": "I cannot help.", "tool_calls": []},
                expected_schema=tool_schema,
                allowed_tool_names=["get_weather"],
                tool_schemas={"get_weather": tool_schema},
                expect_irrelevance=False,
            )
        )

    def test_eval2_gpqa_markdown_heading_answer_regex(self) -> None:
        from benchmarks.eval_harness.inspect_tasks import score_mmlu_pro_choice

        # Markdown heading followed by blank line and bold choice + period (observed in GPQA Diamond)
        self.assertTrue(score_mmlu_pro_choice("Let's analyze.\n\n## Answer\n\n**C.** Because of symmetry.", "C"))
        self.assertFalse(score_mmlu_pro_choice("Let's analyze.\n\n## Answer\n\n**C.** Because of symmetry.", "B"))
        self.assertTrue(score_mmlu_pro_choice("### Final Answer\n(D) option text", "D"))
        self.assertTrue(score_mmlu_pro_choice("## Correct Answer\n\n**A**\nExtra note mentioning B.", "A"))
        self.assertTrue(score_mmlu_pro_choice("# Answer\n\nB.", "B"))


if __name__ == "__main__":
    unittest.main()
