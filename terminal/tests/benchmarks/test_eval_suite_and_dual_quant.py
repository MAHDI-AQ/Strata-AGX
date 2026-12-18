#!/usr/bin/env python3
"""Unit tests for dual-quant production recipes and 7-category eval harness upgrades."""
from __future__ import annotations

import asyncio
import inspect
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_TERMINAL_ROOT = Path(__file__).resolve().parents[2]
_STRATA_ROOT = Path(__file__).resolve().parents[3]
if str(_TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_ROOT))

from benchmarks.eval_harness.dataset_loader import (
    DatasetCacheMissingError,
    MANIFEST_LOCK_PATH,
    RULER_STANDARD_RUNGS,
    RULER_STANDARD_SAMPLES,
    RULER_STANDARD_TASK_FAMILIES,
    hydrate_ruler_cache,
    load_hmmt_feb_2025_samples,
    load_manifest_lock,
    resolve_pinned_dataset_dir,
)
from benchmarks.eval_harness.inspect_tasks import (
    HERMES_TOOL_RECOVERY_CATEGORIES,
    TRACK4_SUITE_SPECS,
    agx_aa_livecodebench_task,
    agx_hermes_tool_recovery_task,
    agx_hmmt2025_task,
    agx_tier3_ruler_task,
    build_hermes_tool_recovery_samples,
    deterministic_hermes_tool_recovery_scorer,
    score_hermes_tool_recovery_output,
)
from benchmarks.eval_harness.run_tier import (
    EVAL_PROFILES,
    build_profile_execution_plan,
    build_tier_execution_plan,
    execute_tier_run,
    main as run_tier_main,
)
from benchmarks.serving_eval.agx_cold_prefill_curve import (
    DEFAULT_COLD_PREFILL_RUNGS,
    FAST_GATE_PREFILL_RUNGS,
    FULL_4K_TO_512K_RUNGS,
    _format_context_label,
    main as prefill_curve_main,
    parse_rung_spec,
)
from benchmarks.serving_eval import agx_suite_a_plusplus as suite_a_mod
from benchmarks.serving_eval.agx_needle_gate import (
    NEEDLE_GATE_15_LENGTHS,
    NEEDLE_GATE_9_LENGTHS,
    main as needle_gate_main,
    resolve_needle_gate_grid,
    run_needle_gate,
)
from tools import needle_bench


_PUBLIC_BOUNDARY_RE = re.compile(
    r"(192\.168\.|/srv/lab|/home/mhd67|ai-server|local-agent-lab|gpustack|strata-serve|\bt2_core\b|\bp3c\b|zero radix|wave2b)",
    re.IGNORECASE,
)


class _DummyCollector:
    def start(self) -> None:
        pass

    def stop(self) -> dict:
        return {
            "collector_ok": True,
            "pass": True,
            "max_temp_c": 58.0,
            "min_vram_free_mib": 2400.0,
            "vm_swap_kb": 0,
            "new_xids": 0,
            "sm89_disallowed_spills": 0,
        }


class TestDualQuantRecipesAndEvalSuite(unittest.TestCase):
    def test_dual_quant_recipes_valid_and_public_safe(self) -> None:
        iq3_path = _STRATA_ROOT / "configs" / "qwen4-35b-iq3xxs-4x4090.json"
        q3k_path = _STRATA_ROOT / "configs" / "qwen4-35b-q3kxxs-4x4090.json"
        for p, expected_model, expected_iq_flag in (
            (iq3_path, "Qwen4-35B-A3B-IQ3_XXS", "1"),
            (q3k_path, "Qwen4-35B-A3B-Q3_K_XXS", "0"),
        ):
            self.assertTrue(p.is_file(), f"Missing checked-in recipe: {p}")
            raw = p.read_text(encoding="utf-8")
            self.assertIsNone(_PUBLIC_BOUNDARY_RE.search(raw), f"Public boundary leak in {p.name}")
            cfg = json.loads(raw)
            self.assertEqual(cfg["model_name"], expected_model)
            self.assertEqual(cfg["gpu"], [0, 1, 2, 3])
            self.assertEqual(cfg["arch"], "qwen4exp")
            self.assertEqual(cfg["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
            self.assertEqual(cfg["env"]["STRATA_HC_SOA128"], "1")
            self.assertEqual(cfg["env"]["STRATA_SHARED_KV_POOL"], "1")
            self.assertEqual(cfg["env"]["STRATA_PREFIX_COW"], "1")
            self.assertEqual(cfg["env"]["STRATA_MERKLE_CACHE"], "1")
            self.assertEqual(cfg["env"]["STRATA_QWEN4_DECODE_MOE_FUSED_IQ"], expected_iq_flag)
            args = cfg["args"]
            self.assertIn("--batch", args)
            self.assertEqual(args[args.index("--batch") + 1], "16")
            self.assertIn("--max-context", args)
            self.assertEqual(args[args.index("--max-context") + 1], "524288")
            self.assertIn("--kv-resident", args)
            self.assertEqual(args[args.index("--kv-resident") + 1], "524288")

    def test_livecodebench_max_tokens_p0_fix_16384(self) -> None:
        self.assertEqual(TRACK4_SUITE_SPECS["aa_livecodebench"]["max_tokens"], 16384)
        self.assertGreaterEqual(TRACK4_SUITE_SPECS["aa_livecodebench"]["context_tokens"], 32768)

        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            manifest = load_manifest_lock()
            rev = manifest["datasets"]["livecodebench/code_generation_lite"]["revision"]
            ds_dir = cache / "livecodebench___code_generation_lite" / rev
            ds_dir.mkdir(parents=True, exist_ok=True)
            (ds_dir / "manifest_pin.json").write_text(
                json.dumps({"dataset": "livecodebench/code_generation_lite", "repo_id": "livecodebench/code_generation_lite", "revision": rev, "source_type": "huggingface"}),
                encoding="utf-8",
            )
            (ds_dir / "data.jsonl").write_text(
                json.dumps({
                    "question_id": "lcb_0",
                    "question_content": "Read n and print n+1.",
                    "public_test_cases": json.dumps([{"input": "1\n", "output": "2\n"}]),
                }) + "\n",
                encoding="utf-8",
            )
            t = agx_aa_livecodebench_task(cache_dir=str(cache))
            self.assertEqual(t.metadata["max_tokens"], 16384)

            p_aa = build_tier_execution_plan(
                tier=2,
                suite="aa",
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                cache_dir=cache,
                work_dir=cache / "out",
                verify_cache=False,
            )
            lcb_cmds = [" ".join(c) for c in p_aa["commands"] if "agx_aa_livecodebench_task" in " ".join(c)]
            self.assertEqual(len(lcb_cmds), 1)
            self.assertIn("--max-tokens 16384", lcb_cmds[0])

    def test_needle_gate_9_default_and_15_extended(self) -> None:
        # tools/needle_bench.py backward compatibility + presets
        self.assertEqual(needle_bench.resolve_needle_lengths(None, None), ["32k"])
        self.assertEqual(needle_bench.resolve_needle_lengths(None, "9"), ["1k", "32k", "128k"])
        self.assertEqual(needle_bench.resolve_needle_lengths(None, "15"), ["1k", "32k", "128k", "320k", "480k"])
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = needle_bench.main(["--preset", "15", "--dry-plan"])
        self.assertEqual(rc, 0)
        nb_plan = json.loads(buf.getvalue())
        self.assertEqual(nb_plan["total_probes"], 15)
        self.assertEqual(nb_plan["lengths"], ["1k", "32k", "128k", "320k", "480k"])

        # agx_needle_gate.py default 9/9 + extended 15/15
        l9, d9 = resolve_needle_gate_grid()
        self.assertEqual(l9, NEEDLE_GATE_9_LENGTHS)
        self.assertEqual(len(l9) * len(d9), 9)
        l15, d15 = resolve_needle_gate_grid(preset="15")
        self.assertEqual(l15, NEEDLE_GATE_15_LENGTHS)
        self.assertEqual(len(l15) * len(d15), 15)

        def _echo_needle_req(msgs, _sid):
            text = str(msgs[0]["content"])
            m = re.search(r"secret code word for this text is: ([a-z]+-[a-z]+-\d+)\.", text)
            word = m.group(1) if m else "MISSING"
            return {"status_code": 200, "content_text": word, "prompt_tokens": 1024, "ttft_ms": 12.5, "error": None}

        # Use small synthetic lengths via explicit override to exercise full 15-probe flow quickly offline
        rec_pass = run_needle_gate(
            base_url="https://127.0.0.1:18443/v1",
            model="default",
            lengths=("1k", "1k", "1k", "1k", "1k"),
            depths=(10, 50, 90),
            request_fn=_echo_needle_req,
            collector_factory=_DummyCollector,
        )
        self.assertEqual(rec_pass["verdict"], "PASS")
        self.assertEqual(rec_pass["metrics"]["found"], 15)
        self.assertEqual(rec_pass["metrics"]["total"], 15)

        # CLI dry-plan defaults to 9/9 and supports --preset 15
        buf9 = io.StringIO()
        with redirect_stdout(buf9):
            self.assertEqual(needle_gate_main(["--mode", "dry-plan", "--base-url", "https://127.0.0.1:18443/v1"]), 0)
        self.assertEqual(json.loads(buf9.getvalue())["total_probes"], 9)

        buf15 = io.StringIO()
        with redirect_stdout(buf15):
            self.assertEqual(needle_gate_main(["--mode", "dry-plan", "--preset", "15", "--base-url", "https://127.0.0.1:18443/v1"]), 0)
        p15 = json.loads(buf15.getvalue())
        self.assertEqual(p15["total_probes"], 15)
        self.assertEqual(p15["lengths"], ["1k", "32k", "128k", "320k", "480k"])

    def test_cold_prefill_curve_4k_to_512k_rungs_and_presets(self) -> None:
        self.assertEqual(DEFAULT_COLD_PREFILL_RUNGS, FULL_4K_TO_512K_RUNGS)
        self.assertEqual(len(FULL_4K_TO_512K_RUNGS), 11)
        self.assertIn(409600, FULL_4K_TO_512K_RUNGS)
        self.assertIn(491520, FULL_4K_TO_512K_RUNGS)
        self.assertIn(512000, FULL_4K_TO_512K_RUNGS)
        self.assertEqual(len(FAST_GATE_PREFILL_RUNGS), 6)
        self.assertEqual(_format_context_label(409600), "400K")
        self.assertEqual(_format_context_label(491520), "480K")
        self.assertEqual(_format_context_label(512000), "512K")
        self.assertEqual(_format_context_label(524288), "512K")
        self.assertEqual(parse_rung_spec("4k,32k,400k,480k,512k"), (4096, 32768, 409600, 491520, 512000))

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = prefill_curve_main(["--mode", "dry-plan", "--preset", "full-512k", "--base-url", "https://127.0.0.1:18443/v1"])
        self.assertEqual(rc, 0)
        plan = json.loads(buf.getvalue())
        self.assertEqual(plan["rungs"], list(FULL_4K_TO_512K_RUNGS))

    def test_hmmt_feb_2025_pin_loader_and_task(self) -> None:
        manifest = load_manifest_lock(MANIFEST_LOCK_PATH)
        self.assertIn("matharena/hmmt_feb_2025", manifest["datasets"])
        entry = manifest["datasets"]["matharena/hmmt_feb_2025"]
        self.assertEqual(entry["repo_id"], "MathArena/hmmt_feb_2025")
        self.assertEqual(entry["split"], "train")
        self.assertEqual(len(entry["revision"]), 40)
        self.assertIn("hmmt_feb_2025", TRACK4_SUITE_SPECS)
        self.assertIn("hmmt_feb_2025_e3", TRACK4_SUITE_SPECS)
        self.assertEqual(TRACK4_SUITE_SPECS["hmmt_feb_2025"]["max_tokens"], 16384)
        self.assertEqual(TRACK4_SUITE_SPECS["hmmt_feb_2025_e3"]["epochs"], 3)

        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            with self.assertRaises(DatasetCacheMissingError):
                load_hmmt_feb_2025_samples(cache_root=cache)

            ds_dir = cache / "matharena___hmmt_feb_2025" / entry["revision"]
            ds_dir.mkdir(parents=True, exist_ok=True)
            (ds_dir / "manifest_pin.json").write_text(
                json.dumps({
                    "dataset": "matharena/hmmt_feb_2025",
                    "repo_id": entry["repo_id"],
                    "revision": entry["revision"],
                    "source_type": "huggingface",
                }),
                encoding="utf-8",
            )
            (ds_dir / "train.jsonl").write_text(
                json.dumps({"problem_idx": 0, "problem": "Find 6*7.", "answer": "42", "problem_type": ["Algebra"]}) + "\n",
                encoding="utf-8",
            )
            # Case-insensitive alias check
            resolved_dir, _ = resolve_pinned_dataset_dir("MathArena/hmmt_feb_2025", cache_root=cache)
            self.assertEqual(resolved_dir, ds_dir)
            rows = load_hmmt_feb_2025_samples(cache_root=cache)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["task_id"], "hmmt_feb_2025_0")
            self.assertEqual(rows[0]["answer"], "42")
            t = agx_hmmt2025_task(cache_dir=str(cache))
            self.assertEqual(len(t.dataset), 1)
            self.assertEqual(t.metadata["dataset"], "matharena/hmmt_feb_2025")

    def test_hermes_tool_recovery_task_and_scorer(self) -> None:
        t_default = agx_hermes_tool_recovery_task()
        self.assertEqual(len(t_default.dataset), 120)
        t48 = agx_hermes_tool_recovery_task(limit=48)
        self.assertEqual(len(t48.dataset), 48)
        t120 = agx_hermes_tool_recovery_task(limit=120)
        self.assertEqual(len(t120.dataset), 120)
        samples = build_hermes_tool_recovery_samples(limit=48)
        cats = {s["metadata"]["category"] for s in samples}
        self.assertEqual(cats, set(HERMES_TOOL_RECOVERY_CATEGORIES))

        by_cat = {s["metadata"]["category"]: s["metadata"] for s in samples[: len(HERMES_TOOL_RECOVERY_CATEGORIES)]}

        # 1. Valid XML call passes, missing XML tag fails on hermes_xml_tool_call
        xml_meta = by_cat["hermes_xml_tool_call"]
        good_xml = (
            "<tool_call>"
            + json.dumps({"name": "search_symbol", "arguments": {"symbol": xml_meta["required_arg_values"]["symbol"], "language": xml_meta["required_arg_values"]["language"], "max_hits": 20}})
            + "</tool_call>"
        )
        ok, _ = score_hermes_tool_recovery_output(good_xml, None, xml_meta)
        self.assertTrue(ok)
        ok_no_xml, det = score_hermes_tool_recovery_output(
            json.dumps({"name": "search_symbol", "arguments": {"symbol": xml_meta["required_arg_values"]["symbol"], "language": xml_meta["required_arg_values"]["language"]}}),
            None,
            xml_meta,
        )
        self.assertFalse(ok_no_xml)
        self.assertEqual(det["reason"], "missing_hermes_xml_tool_call_tag")

        # 2. Malformed arg recovery: string fails, fixed int passes
        rec_meta = by_cat["malformed_arg_recovery"]
        bad_rec = json.dumps({"name": "run_pytest", "arguments": {"target": rec_meta["required_arg_values"]["target"], "timeout_s": "forty-five"}})
        self.assertFalse(score_hermes_tool_recovery_output(bad_rec, None, rec_meta)[0])
        good_rec = json.dumps({"name": "run_pytest", "arguments": {"target": rec_meta["required_arg_values"]["target"], "timeout_s": 45}})
        self.assertTrue(score_hermes_tool_recovery_output(good_rec, None, rec_meta)[0])

        # 3. Think separation: closed think passes, unclosed fails, think bleed in args fails
        th_meta = by_cat["think_before_tool_separation"]
        good_th = '<think>Need git diff stat.</think>\n<tool_call>{"name": "git_diff_stat", "arguments": {"base_ref": "main", "head_ref": "HEAD"}}</tool_call>'
        self.assertTrue(score_hermes_tool_recovery_output(good_th, None, th_meta)[0])
        unclosed_th = '<think>still thinking{"name": "git_diff_stat", "arguments": {"base_ref": "main", "head_ref": "HEAD"}}'
        self.assertFalse(score_hermes_tool_recovery_output(unclosed_th, None, th_meta)[0])
        bleed_th = '<tool_call>{"name": "git_diff_stat", "arguments": {"base_ref": "<think>main", "head_ref": "HEAD"}}</tool_call>'
        self.assertFalse(score_hermes_tool_recovery_output(bleed_th, None, th_meta)[0])

        # 4. Parallel burst requires >=2 distinct valid tool calls
        par_meta = by_cat["parallel_tool_burst"]
        two_calls = (
            '<tool_call>{"name": "read_file", "arguments": {"path": "src/router.py", "start_line": 1, "end_line": 20}}</tool_call>\n'
            '<tool_call>{"name": "search_symbol", "arguments": {"symbol": "KvPool", "language": "python"}}</tool_call>'
        )
        self.assertTrue(score_hermes_tool_recovery_output(two_calls, None, par_meta)[0])
        one_call = '<tool_call>{"name": "read_file", "arguments": {"path": "src/router.py", "start_line": 1, "end_line": 20}}</tool_call>'
        self.assertFalse(score_hermes_tool_recovery_output(one_call, None, par_meta)[0])

        # 5. Irrelevance abstention: text passes, tool call fails, empty fails
        abs_meta = by_cat["irrelevance_abstention"]
        self.assertTrue(score_hermes_tool_recovery_output("Holding a mutex across blocking I/O stalls all waiters.", None, abs_meta)[0])
        self.assertFalse(score_hermes_tool_recovery_output(one_call, None, abs_meta)[0])
        self.assertFalse(score_hermes_tool_recovery_output("", None, abs_meta)[0])

        # 6. Async Inspect scorer wrapper smoke
        scorer_fn = deterministic_hermes_tool_recovery_scorer()
        st = SimpleNamespace(output=SimpleNamespace(completion=good_rec, message=None), metadata=rec_meta)
        res = asyncio.run(scorer_fn(st, SimpleNamespace(text="hermes_tool_recovery_pass")))
        self.assertEqual(res.value, "C")

    def test_ruler_standardized_n96_hydration_and_task(self) -> None:
        self.assertEqual(RULER_STANDARD_SAMPLES, 96)
        self.assertEqual(RULER_STANDARD_RUNGS, (64000, 128000, 320000, 480000))
        self.assertEqual(RULER_STANDARD_TASK_FAMILIES, ("mk_niah", "mv_niah", "vt", "cwe_qa"))
        self.assertEqual(TRACK4_SUITE_SPECS["ruler"]["default_limit"], 96)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo_dir = root / "RULER"
            synth = repo_dir / "scripts" / "data" / "synthetic"
            (synth / "json").mkdir(parents=True, exist_ok=True)
            (synth / "constants.py").write_text(
                'TASKS = {"niah": {"template": "Find {type_needle_v} for {query}.\\n{context}\\nAnswer:"}}\n',
                encoding="utf-8",
            )
            (synth / "niah.py").write_text(
                'needle = "One of the special magic {type_needle_v} for {key} is: {value}."\n'
                'haystack = "The grass is green. The sky is blue."\n',
                encoding="utf-8",
            )
            (synth / "json" / "english_words.json").write_text(
                json.dumps(["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]),
                encoding="utf-8",
            )
            cache = root / "cache"
            # Use compact rungs to test full n=96 matrix quickly offline
            ds_dir = hydrate_ruler_cache(cache, repo_dir=repo_dir, n_samples=96, rungs=(256, 384, 512, 640))
            rows = [json.loads(ln) for ln in (ds_dir / "data.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 96)
            fam_counts: dict[str, int] = {}
            rung_counts: dict[int, int] = {}
            for r in rows:
                fam_counts[r["task_family"]] = fam_counts.get(r["task_family"], 0) + 1
                rung_counts[r["context_tokens_rung"]] = rung_counts.get(r["context_tokens_rung"], 0) + 1
                for needle in r["expected_needles"]:
                    self.assertIn(needle, r["prompt"])
            self.assertEqual(fam_counts, {"mk_niah": 24, "mv_niah": 24, "vt": 24, "cwe_qa": 24})
            self.assertEqual(rung_counts, {256: 24, 384: 24, 512: 24, 640: 24})

            task = agx_tier3_ruler_task(cache_dir=str(cache))
            self.assertEqual(len(task.dataset), 96)
            self.assertEqual(task.dataset[0].metadata["task_family"], "mk_niah")

    def test_run_tier_profiles_fast_gate_and_full_pub(self) -> None:
        self.assertIn("fast-gate", EVAL_PROFILES)
        self.assertIn("full-pub", EVAL_PROFILES)
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            p_fast = build_profile_execution_plan(
                profile="fast-gate",
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                cache_dir=work,
                work_dir=work / "fast",
                verify_cache=False,
            )
            self.assertEqual(p_fast["wall_budget_s"], 900)
            self.assertEqual(len(p_fast["categories"]), 7)
            for cat_name, items in p_fast["categories"].items():
                self.assertTrue(items, f"fast-gate missing category {cat_name}")
            joined_fast = "\n".join(" ".join(c) for c in p_fast["commands"])
            self.assertIn("agx_cold_prefill_curve.py", joined_fast)
            self.assertIn("--preset fast-gate", joined_fast)
            self.assertIn("agx_needle_gate.py", joined_fast)
            self.assertIn("--preset 15", joined_fast)
            self.assertIn("agx_hermes_tool_recovery_task", joined_fast)
            self.assertIn("agx_aa_livecodebench_task", joined_fast)
            self.assertIn("--max-tokens 16384", joined_fast)

            p_pub = build_profile_execution_plan(
                profile="full-pub",
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                cache_dir=work,
                work_dir=work / "pub",
                verify_cache=False,
                skip_harbor=True,
            )
            self.assertEqual(len(p_pub["categories"]), 7)
            joined_pub = "\n".join(" ".join(c) for c in p_pub["commands"])
            self.assertIn("--preset full-512k --reps 3", joined_pub)
            self.assertIn("agx_hmmt2025_task", joined_pub)
            self.assertIn("agx_hermes_tool_recovery_task", joined_pub)
            self.assertIn("agx_tier3_ruler_task", joined_pub)
            self.assertIn("--epochs 3", joined_pub)
            self.assertIn("--temperature 0.7", joined_pub)
            self.assertIn("--max-tokens 16384", joined_pub)
            self.assertIn("terminal_bench_2", p_pub["skipped_suites"]["harbor"]["suites"])

            # CLI dry-plan smoke for both profiles
            for prof in ("fast-gate", "full-pub"):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = run_tier_main([
                        "--profile", prof,
                        "--mode", "plan",
                        "--no-verify-cache",
                        "--skip-harbor",
                        "--base-url", "https://127.0.0.1:18443/v1",
                        "--work-dir", str(work / f"cli_{prof}"),
                    ])
                self.assertEqual(rc, 0)
                rec = json.loads(buf.getvalue())
                self.assertEqual(rec["metrics"]["profile"], prof)

    def test_needle_gate_binds_send_base_clone_request_and_forwards_max_tokens(self) -> None:
        sig = inspect.signature(suite_a_mod._send_base_clone_request)
        self.assertIn("max_tokens", sig.parameters)
        self.assertEqual(sig.parameters["max_tokens"].default, 32)
        bound = sig.bind(
            "https://127.0.0.1:18443/v1",
            "default",
            [{"role": "user", "content": "ping"}],
            session_id="needle_gate_sig_test",
            api_key="",
            ca_cert_path=None,
            insecure_tls=True,
            max_tokens=40,
            stall_timeout_s=300.0,
            total_timeout_s=600.0,
        )
        self.assertEqual(bound.arguments["max_tokens"], 40)

        captured_bodies: list[dict] = []

        class _FakeResp:
            status = 200

            def __init__(self, code_word: str) -> None:
                self._lines = [
                    f'data: {{"choices":[{{"delta":{{"content":"{code_word}"}}}}]}}'.encode("utf-8"),
                    b'data: {"choices":[],"usage":{"prompt_tokens":1024}}',
                    b"data: [DONE]",
                ]
                self._idx = 0

            def readline(self) -> bytes:
                if self._idx >= len(self._lines):
                    return b""
                out = self._lines[self._idx]
                self._idx += 1
                return out

        class _FakeConn:
            sock = None

            def __init__(self, *_a, **_kw) -> None:
                self._word = "MISSING"

            def request(self, _method, _path, body=b"", headers=None) -> None:
                payload = json.loads(body.decode("utf-8"))
                captured_bodies.append(payload)
                prompt_text = str(payload["messages"][0]["content"])
                m = re.search(r"secret code word for this text is: ([a-z]+-[a-z]+-\d+)\.", prompt_text)
                self._word = m.group(1) if m else "MISSING"

            def getresponse(self) -> _FakeResp:
                return _FakeResp(self._word)

            def close(self) -> None:
                pass

        with patch.object(suite_a_mod.http.client, "HTTPSConnection", _FakeConn):
            rec = run_needle_gate(
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                lengths=("1k",),
                depths=(50,),
                insecure_tls=True,
                collector_factory=_DummyCollector,
            )
        self.assertEqual(rec["verdict"], "PASS")
        self.assertEqual(len(captured_bodies), 1)
        self.assertEqual(captured_bodies[0]["max_tokens"], 4096)

    def test_profile_plan_propagates_api_key_file_and_ca_cert_into_execute_tier_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            key_file = root / "gateway.key"
            key_file.write_text("secret-gateway-token-xyz\n", encoding="utf-8")
            ca_file = root / "gateway-ca.crt"
            ca_file.write_text("-----BEGIN CERTIFICATE-----\nTEST\n-----END CERTIFICATE-----\n", encoding="utf-8")

            plan = build_profile_execution_plan(
                profile="fast-gate",
                base_url="https://127.0.0.1:18443/v1",
                model="default",
                cache_dir=root / "cache",
                work_dir=root / "work",
                api_key_file=key_file,
                ca_cert_path=ca_file,
                verify_cache=False,
            )
            self.assertEqual(plan["api_key_file"], str(key_file))
            self.assertEqual(plan["ca_cert"], str(ca_file))

            docker_calls: list[dict] = []
            subproc_calls: list[dict] = []

            def _fake_runner(cmd, **kwargs):
                if cmd and cmd[0] == "docker":
                    self.assertIn("--env-file", cmd)
                    env_file_path = Path(cmd[cmd.index("--env-file") + 1])
                    env_file_body = env_file_path.read_text(encoding="utf-8")
                    self.assertIn("OPENAI_API_KEY=secret-gateway-token-xyz", env_file_body)
                    self.assertIn("--name", cmd)
                    cname = cmd[cmd.index("--name") + 1]
                    self.assertNotIn("tierNone", cname)
                    self.assertTrue(cname.startswith("agx-fast-gate-"), f"unexpected container name: {cname}")
                    self.assertTrue(any(str(arg).endswith(":/etc/ssl/certs/gateway-ca.crt:ro") for arg in cmd))
                    docker_calls.append({"cmd": list(cmd), "cname": cname})
                else:
                    env = kwargs.get("env") or {}
                    self.assertEqual(env.get("SGLANG_API_KEY"), "secret-gateway-token-xyz")
                    self.assertEqual(env.get("SSL_CERT_FILE"), str(ca_file))
                    self.assertEqual(env.get("REQUESTS_CA_BUNDLE"), str(ca_file))
                    subproc_calls.append({"cmd": list(cmd), "env": dict(env)})
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with patch.dict("os.environ", {"OPENAI_API_KEY": "", "AGX_GATEWAY_API_KEY": "", "SGLANG_API_KEY": ""}, clear=False):
                out = execute_tier_run(
                    plan,
                    runner=_fake_runner,
                    telemetry_fn=lambda: {
                        "collector_ok": True,
                        "pass": True,
                        "max_temp_c": 56.0,
                        "min_vram_free_mib": 2500.0,
                        "vm_swap_kb": 0,
                        "new_xids": 0,
                        "sm89_disallowed_spills": 0,
                    },
                )
            self.assertEqual(out["verdict"], "PASS")
            self.assertGreater(len(docker_calls), 0)
            self.assertGreater(len(subproc_calls), 0)

    def test_hermes_tool_recovery_profile_limits_fast_gate_48_and_full_pub_120(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            for prof, expected_n in (("fast-gate", 48), ("full-pub", 120)):
                plan = build_profile_execution_plan(
                    profile=prof,
                    base_url="https://127.0.0.1:18443/v1",
                    model="default",
                    cache_dir=work / "cache",
                    work_dir=work / prof,
                    verify_cache=False,
                    skip_harbor=True,
                )
                hermes_cmds = [c for c in plan["commands"] if any("agx_hermes_tool_recovery_task" in tok for tok in c)]
                self.assertEqual(len(hermes_cmds), 1, f"{prof} should schedule exactly one hermes_tool_recovery command")
                cmd = hermes_cmds[0]
                self.assertIn("--limit", cmd)
                cli_limit = int(cmd[cmd.index("--limit") + 1])
                self.assertEqual(cli_limit, expected_n)
                self.assertIn("-T", cmd)
                t_val = cmd[cmd.index("-T") + 1]
                self.assertEqual(t_val, f"limit={expected_n}")
                # Both default task dataset (120) sliced by --limit and -T limit=N yield expected_n samples
                default_task = agx_hermes_tool_recovery_task()
                self.assertEqual(min(len(default_task.dataset), cli_limit), expected_n)
                param_task = agx_hermes_tool_recovery_task(limit=int(t_val.split("=", 1)[1]))
                self.assertEqual(len(param_task.dataset), expected_n)


if __name__ == "__main__":
    unittest.main()
