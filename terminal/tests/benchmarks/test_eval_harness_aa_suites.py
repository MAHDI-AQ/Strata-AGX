#!/usr/bin/env python3
"""Unit tests for AA & Frontier Lab eval_harness expansion + 1-to-1 native parity comparator."""
from __future__ import annotations

import asyncio
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.eval_harness.dataset_loader import (
    DatasetCacheMissingError,
    load_gpqa_diamond_samples,
    load_ifeval_samples,
    load_livecodebench_samples,
    load_manifest_lock,
    load_math500_samples,
    load_mbppplus_samples,
    load_mmlu_pro_samples,
)
from benchmarks.eval_harness.inspect_tasks import (
    agx_aa_gpqa_diamond_task,
    agx_aa_ifeval_task,
    agx_aa_livecodebench_task,
    agx_aa_math500_task,
    agx_aa_mbppplus_task,
    agx_aa_mmlu_pro_task,
    deterministic_gpqa_diamond_scorer,
    deterministic_ifeval_scorer,
    deterministic_livecodebench_scorer,
    deterministic_math500_scorer,
    deterministic_mmlu_pro_scorer,
    score_gpqa_diamond_choice,
    score_ifeval_instructions,
    score_livecodebench_stdin_stdout,
    score_math500_exact,
    score_mmlu_pro_choice,
    score_python_code_pass_at_1,
)
from benchmarks.eval_harness.parity_native_vs_agx import (
    DEFAULT_PROMPTS,
    build_parity_dry_plan,
    compare_greedy_outputs,
    compute_token_kl_divergence,
    main as parity_main,
)

EXPECTED_AA_REVISIONS = {
    "tiger-lab/mmlu-pro": ("huggingface", "TIGER-Lab/MMLU-Pro", "527feea0afed1de15a8c115abf7be4c912123315"),
    "huggingfaceh4/math-500": ("huggingface", "HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "google/ifeval": ("huggingface", "google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84"),
    "evalplus/mbppplus": ("huggingface", "evalplus/mbppplus", "b2d74c91837c3f2a20c1299ae98133cbe7cfa077"),
    "fingertap/gpqa-diamond": ("huggingface", "fingertap/GPQA-Diamond", "68be7564497676e07a77a042fdb587deb88c51c3"),
    "livecodebench/code_generation_lite": ("huggingface", "livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"),
}


def _populate_aa_cache(cache_root: Path) -> None:
    manifest = load_manifest_lock()
    rows_by_key = {
        "tiger-lab/mmlu-pro": [
            {
                "question_id": 101,
                "question": "Which particle mediates the strong nuclear force?",
                "options": ["Photon", "Gluon", "W boson", "Graviton"],
                "answer": "B",
                "category": "physics",
            }
        ],
        "huggingfaceh4/math-500": [
            {
                "unique_id": "test/algebra/1.json",
                "problem": "Solve 2x + 3 = 11 for x.",
                "answer": "4",
                "subject": "Algebra",
                "level": 1,
            }
        ],
        "google/ifeval": [
            {
                "key": 42,
                "prompt": "Write a lowercase greeting with no commas and include hello.",
                "instruction_id_list": ["change_case:english_lowercase", "punctuation:no_comma", "keywords:existence"],
                "kwargs": [{}, {}, {"keywords": ["hello"]}],
            }
        ],
        "evalplus/mbppplus": [
            {
                "task_id": "Mbpp/2",
                "prompt": "Write a function `square(n)` returning `n * n`.",
                "code": "def square(n):\n    return n * n\n",
                "test": "def check(candidate):\n    assert candidate(4) == 16\n",
            }
        ],
        "fingertap/gpqa-diamond": [
            {
                "question": "What is the spin of a Higgs boson?\nA) 0\nB) 1/2\nC) 1\nD) 2",
                "answer": "A",
            }
        ],
        "livecodebench/code_generation_lite": [
            {
                "question_id": "lcb_1",
                "question_content": "Read an integer n from stdin and print n + 1.",
                "starter_code": "",
                "public_test_cases": json.dumps([{"input": "5\n", "output": "6"}]),
            }
        ],
    }
    for ds_key, rows in rows_by_key.items():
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


class TestAAAndFrontierManifestAndLoaders(unittest.TestCase):
    def test_aa_manifest_pins_and_gpqa_gated_documentation(self) -> None:
        manifest = load_manifest_lock()
        for ds_key, (src, repo, rev) in EXPECTED_AA_REVISIONS.items():
            entry = manifest["datasets"][ds_key]
            self.assertEqual(entry["source_type"], src)
            self.assertEqual(entry["repo_id"], repo)
            self.assertEqual(entry["revision"], rev)
            self.assertEqual(len(rev), 40)
        gpqa_entry = manifest["datasets"]["fingertap/gpqa-diamond"]
        self.assertEqual(gpqa_entry["upstream_gated_repo"], "Idavidrein/gpqa")
        self.assertEqual(gpqa_entry["upstream_gated_revision"], "83022cefff930aea54f654c0b282e74b9eeda5c6")

    def test_loaders_fail_hard_when_cache_missing_and_load_when_populated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty_root = Path(td) / "empty"
            for fn in (
                load_mmlu_pro_samples,
                load_math500_samples,
                load_ifeval_samples,
                load_mbppplus_samples,
                load_gpqa_diamond_samples,
                load_livecodebench_samples,
            ):
                with self.assertRaises(DatasetCacheMissingError):
                    fn(cache_root=empty_root)

            cache_root = Path(td) / "populated"
            _populate_aa_cache(cache_root)
            self.assertEqual(load_mmlu_pro_samples(cache_root=cache_root)[0]["answer"], "B")
            self.assertEqual(load_math500_samples(cache_root=cache_root)[0]["answer"], "4")
            self.assertEqual(len(load_ifeval_samples(cache_root=cache_root)[0]["instruction_id_list"]), 3)
            self.assertEqual(load_mbppplus_samples(cache_root=cache_root)[0]["entry_point"], "square")
            self.assertEqual(load_gpqa_diamond_samples(cache_root=cache_root)[0]["task_id"], "gpqa_diamond_0000")
            self.assertEqual(load_livecodebench_samples(cache_root=cache_root)[0]["test_cases"][0]["output"], "6")


class TestAAAndFrontierScorersAndTasks(unittest.TestCase):
    def test_deterministic_scorers(self) -> None:
        self.assertTrue(score_mmlu_pro_choice("<think>reason</think>Answer: (B)", "B"))
        self.assertFalse(score_mmlu_pro_choice("<think>unclosed", "B"))
        self.assertFalse(score_mmlu_pro_choice("Answer: A", "B"))

        self.assertTrue(score_math500_exact("Therefore \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"))
        self.assertTrue(score_math500_exact("Result: \\boxed{1,200}", "1200"))
        self.assertFalse(score_math500_exact("Result: \\boxed{5}", "4"))

        self.assertTrue(
            score_ifeval_instructions(
                "hello world without commas",
                ["change_case:english_lowercase", "punctuation:no_comma", "keywords:existence"],
                [{}, {}, {"keywords": ["hello"]}],
            )
        )
        self.assertTrue(
            score_ifeval_instructions(
                "HELLO WORLD",
                ["change_case:english_capital"],
                [{}],
            )
        )
        self.assertTrue(
            score_ifeval_instructions(
                "<<My Title>>\nPart 1\n***\nPart 2\n*highlight* [slot] P.S. hi",
                [
                    "detectable_format:title",
                    "length_constraints:number_paragraphs",
                    "detectable_format:number_highlighted_sections",
                    "detectable_content:number_placeholders",
                    "detectable_content:postscript",
                ],
                [{}, {"num_paragraphs": 2}, {"num_highlights": 1}, {"num_placeholders": 1}, {"postscript_marker": "P.S."}],
            )
        )
        self.assertTrue(
            score_ifeval_instructions(
                "Repeat me.\n\nFirst response\n******\nSecond response",
                ["combination:repeat_prompt", "combination:two_responses"],
                [{"prompt_to_repeat": "Repeat me."}, {}],
            )
        )
        self.assertTrue(
            score_ifeval_instructions(
                "Привет мир",
                ["language:response_language"],
                [{"language": "ru"}],
            )
        )
        self.assertFalse(
            score_ifeval_instructions(
                "Hello, world",
                ["change_case:english_lowercase", "punctuation:no_comma"],
                [{}, {}],
            )
        )

        self.assertTrue(score_gpqa_diamond_choice("Final answer is A", "A"))
        self.assertTrue(score_gpqa_diamond_choice("The spin is 0.", "0"))

        self.assertTrue(score_python_code_pass_at_1("```python\ndef square(n):\n    return n * n\n```", "def check(c):\n    assert c(4) == 16\n", "square"))
        multi_block_sol = (
            "## Solution\n\n```python\ndef square(n):\n    return n * n\n```\n\n"
            "Example:\n```\n>>> square(4)\n16\n```\n"
        )
        self.assertTrue(score_python_code_pass_at_1(multi_block_sol, "def check(c):\n    assert c(4) == 16\n", "square"))
        self.assertTrue(score_livecodebench_stdin_stdout("```python\nn = int(input())\nprint(n + 1)\n```", [{"input": "5\n", "output": "6"}]))
        self.assertFalse(score_livecodebench_stdin_stdout("```python\nn = int(input())\nprint(n + 2)\n```", [{"input": "5\n", "output": "6"}]))

    def test_all_6_aa_inspect_tasks_wire_datasets_and_scorers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache_root = Path(td)
            _populate_aa_cache(cache_root)
            self.assertEqual(len(agx_aa_mmlu_pro_task(cache_dir=str(cache_root)).dataset), 1)
            self.assertEqual(len(agx_aa_math500_task(cache_dir=str(cache_root)).dataset), 1)
            self.assertEqual(len(agx_aa_ifeval_task(cache_dir=str(cache_root)).dataset), 1)
            mbpp_ds = agx_aa_mbppplus_task(cache_dir=str(cache_root)).dataset
            self.assertEqual(len(mbpp_ds), 1)
            self.assertIn("You MUST name the Python function `square`.", mbpp_ds[0].input)
            self.assertEqual(len(agx_aa_gpqa_diamond_task(cache_dir=str(cache_root)).dataset), 1)
            lcb_ds = agx_aa_livecodebench_task(cache_dir=str(cache_root)).dataset
            self.assertEqual(len(lcb_ds), 1)
            self.assertIn("reading from sys.stdin (no prose).", lcb_ds[0].input)

            async def _run() -> None:
                s1 = await deterministic_mmlu_pro_scorer()(SimpleNamespace(output=SimpleNamespace(completion="Answer: B")), SimpleNamespace(text="B"))
                s2 = await deterministic_math500_scorer()(SimpleNamespace(output=SimpleNamespace(completion="\\boxed{4}")), SimpleNamespace(text="4"))
                s3 = await deterministic_ifeval_scorer()(
                    SimpleNamespace(
                        output=SimpleNamespace(completion="hello"),
                        metadata={"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
                    ),
                    SimpleNamespace(text="ifeval_strict"),
                )
                s4 = await deterministic_gpqa_diamond_scorer()(SimpleNamespace(output=SimpleNamespace(completion="Answer: A")), SimpleNamespace(text="A"))
                s5 = await deterministic_livecodebench_scorer()(
                    SimpleNamespace(
                        output=SimpleNamespace(completion="print(int(input()) + 1)"),
                        metadata={"test_cases": [{"input": "5\n", "output": "6"}]},
                    ),
                    SimpleNamespace(text="lcb_pass_all"),
                )
                self.assertEqual([s1.value, s2.value, s3.value, s4.value, s5.value], ["C", "C", "C", "C", "C"])

            asyncio.run(_run())


class TestParityNativeVsAgx(unittest.TestCase):
    def test_dry_plan_gateway_and_model_ban(self) -> None:
        plan = build_parity_dry_plan(
            ref_base_url="http://127.0.0.1:8000/v1",
            ref_model="qwen3-32b-native",
            agx_base_url="https://127.0.0.1:18443/v1",
            agx_model="qwen3-32b-agx",
        )
        self.assertEqual(plan["decoding_contract"]["temperature"], 0.0)
        self.assertEqual(plan["decoding_contract"]["seed"], 42)
        with self.assertRaises(ValueError):
            build_parity_dry_plan(
                ref_base_url="http://127.0.0.1:8000/v1",
                ref_model="qwen3-32b-native",
                agx_base_url="http://127.0.0.1:8096/v1",
                agx_model="qwen3-32b-agx",
            )
        with self.assertRaises(ValueError):
            build_parity_dry_plan(
                ref_base_url="http://127.0.0.1:8000/v1",
                ref_model="claude-3-7-sonnet",
                agx_base_url="https://127.0.0.1:18443/v1",
                agx_model="qwen3-32b-agx",
            )
        self.assertEqual(parity_main(["--mode", "dry-plan"]), 0)

    def test_compare_greedy_outputs_pass_and_fail_and_live_mode(self) -> None:
        self.assertAlmostEqual(compute_token_kl_divergence({"a": 0.9, "b": 0.1}, {"a": 0.9, "b": 0.1}), 0.0, places=9)
        ref = [{"text": "391", "logprobs": [{"token": "391", "logprob": -0.05, "top_logprobs": [{"token": "391", "logprob": -0.05}, {"token": "390", "logprob": -3.0}]}]}]
        agx_ok = [{"text": "391", "logprobs": [{"token": "391", "logprob": -0.06, "top_logprobs": [{"token": "391", "logprob": -0.06}, {"token": "390", "logprob": -2.9}]}]}]
        rep_ok = compare_greedy_outputs(ref, agx_ok)
        self.assertEqual(rep_ok["verdict"], "PASS")
        self.assertEqual(rep_ok["top1_token_agreement"], 1.0)

        agx_bad = [{"text": "390", "logprobs": [{"token": "390", "logprob": -0.05, "top_logprobs": [{"token": "390", "logprob": -0.05}, {"token": "391", "logprob": -3.0}]}]}]
        rep_bad = compare_greedy_outputs(ref, agx_bad)
        self.assertEqual(rep_bad["verdict"], "FAIL")
        self.assertEqual(rep_bad["top1_token_agreement"], 0.0)
        self.assertGreater(rep_bad["mean_kl_divergence"], 0.5)

        seen_payloads: list[dict] = []

        def _fake_urlopen(req, timeout=30.0):
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            resp_obj = {
                "choices": [{
                    "message": {"content": "ok"},
                    "logprobs": {"content": [{"token": "ok", "logprob": -0.01, "top_logprobs": [{"token": "ok", "logprob": -0.01}]}]},
                }]
            }
            cm = io.BytesIO(json.dumps(resp_obj).encode("utf-8"))
            cm.__enter__ = lambda s: s
            cm.__exit__ = lambda *a: False
            return cm

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            rc = parity_main(["--mode", "live"])
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(len(seen_payloads), 24)
        self.assertEqual(len(seen_payloads), 2 * len(DEFAULT_PROMPTS))
        self.assertTrue(all(p["temperature"] == 0.0 and p["seed"] == 42 and p["logprobs"] is True for p in seen_payloads))


if __name__ == "__main__":
    unittest.main()
