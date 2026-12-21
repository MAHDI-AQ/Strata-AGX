#!/usr/bin/env python3
"""Native Windows unit tests for the 2026 frontier eval pack, token telemetry, and adapters.

Zero network, zero WSL, zero Docker, zero GPU required.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

_TERMINAL_ROOT = Path(__file__).resolve().parents[2]
if str(_TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_ROOT))

from benchmarks.eval_harness.dataset_loader import (
    MANIFEST_LOCK_PATH,
    load_aime2026_samples,
    load_livecodebench_fresh_samples,
    load_manifest_lock,
    load_polyglot_exec_samples,
    load_swebench_live_samples,
)
from benchmarks.eval_harness.frontier_2026_runner import (
    build_frontier_2026_plan,
    collect_and_report,
)
from benchmarks.eval_harness.harbor_runner import (
    HARBOR_SUITE_SPECS,
    parse_harbor_job_results,
    parse_harbor_job_results_with_telemetry,
)
from benchmarks.eval_harness.inspect_tasks import (
    FRONTIER_2026_SUITE_SPECS,
    TRACK4_SUITE_SPECS,
    agx_aider_polyglot_full_task,
    agx_aime2026_task,
    agx_livecodebench_fresh_task,
    agx_tier3_locodiff_task,
)
from benchmarks.eval_harness.run_tier import (
    build_profile_execution_plan,
    build_tier_execution_plan,
)
from benchmarks.eval_harness.scout_audit import (
    audit_log_dir,
    build_inspect_scout_scanners,
    is_inspect_scout_available,
    scan_transcript_offline,
)
from benchmarks.eval_harness.token_telemetry import (
    REQUIRED_TELEMETRY_FIELDS,
    enrich_qsg_case_telemetry,
    extract_from_harbor_trial,
    extract_from_inspect_eval_zip,
    extract_from_inspect_sample,
    extract_from_openai_response,
    extract_from_qsg_report,
    summarize_suite_telemetry,
    validate_telemetry_record,
)
from benchmarks.eval_harness.trackio_logger import (
    TrackioArmLogger,
    is_trackio_available,
    query_metrics_sqlite,
    resolve_trackio_dir,
)


def _write_pinned_jsonl(cache_root: Path, dataset_key: str, rows: list[dict]) -> Path:
    manifest = load_manifest_lock(MANIFEST_LOCK_PATH)
    entry = manifest["datasets"][dataset_key]
    rev = entry["revision"]
    ds_dir = cache_root / dataset_key.replace("/", "___") / rev
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "manifest_pin.json").write_text(
        json.dumps(
            {
                "repo_id": entry["repo_id"],
                "revision": rev,
                "source_type": entry["source_type"],
            }
        ),
        encoding="utf-8",
    )
    (ds_dir / "test.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    return ds_dir


def _write_inspect_eval_zip(path: Path, samples: list[dict], task_name: str = "demo_task") -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "header.json",
            json.dumps({"status": "success", "eval": {"task": task_name}, "results": {"scores": [{"name": "acc"}]}}),
        )
        for idx, sample in enumerate(samples):
            zf.writestr(f"samples/{idx:04d}.json", json.dumps(sample))


class TestTokenTelemetry(unittest.TestCase):
    def test_openai_response_usage_and_details(self) -> None:
        resp = {
            "id": "chatcmpl-test-1",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "Final answer: 42",
                        "reasoning_content": "Let me compute 6 * 7 = 42.",
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 750},
                "completion_tokens_details": {"reasoning_tokens": 90},
            },
        }
        tel = extract_from_openai_response(resp, task_id="t1", suite="aime2026", wall_ms=2345.6, episodes=2, passed=True)
        d = tel.to_dict()
        self.assertEqual(validate_telemetry_record(d), [])
        self.assertEqual(tel.prompt_tokens, 1000)
        self.assertEqual(tel.cached_tokens, 750)
        self.assertEqual(tel.completion_tokens, 120)
        self.assertEqual(tel.reasoning_tokens, 90)
        self.assertEqual(tel.visible_tokens, 30)
        self.assertEqual(tel.finish_reason, "stop")
        self.assertFalse(tel.truncated)
        self.assertEqual(tel.wall_ms, 2345.6)
        self.assertEqual(tel.episodes, 2)
        self.assertTrue(tel.passed)

    def test_openai_response_truncation_and_think_fallback(self) -> None:
        resp = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "content": "<think>working through a long proof step one two three</think>partial",
                    },
                }
            ],
            "usage": {"prompt_tokens": 500, "completion_tokens": 8192},
        }
        tel = extract_from_openai_response(resp, task_id="loco_1", suite="locodiff", wall_ms=9100.0)
        self.assertEqual(validate_telemetry_record(tel.to_dict()), [])
        self.assertTrue(tel.truncated)
        self.assertEqual(tel.finish_reason, "length")
        self.assertGreater(tel.reasoning_tokens, 0)
        self.assertEqual(tel.reasoning_tokens + tel.visible_tokens, tel.completion_tokens)
        self.assertEqual(tel.reasoning_source, "estimated_from_text")

    def test_inspect_sample_merges_cache_write_and_read(self) -> None:
        sample_agx = {
            "id": "s_agx_1",
            "model_usage": {
                "openai/test": {
                    "input_tokens": 0,
                    "input_tokens_cache_write": 400,
                    "input_tokens_cache_read": 1600,
                    "output_tokens": 300,
                    "reasoning_tokens": 220,
                }
            },
            "output": {"stop_reason": "stop", "time": 1.25},
            "working_time": 1.5,
            "scores": {"acc": {"value": "C"}},
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        }
        tel = extract_from_inspect_sample(sample_agx, suite="hle")
        self.assertEqual(validate_telemetry_record(tel.to_dict()), [])
        self.assertEqual(tel.prompt_tokens, 2000)
        self.assertEqual(tel.cached_tokens, 1600)
        self.assertEqual(tel.completion_tokens, 300)
        self.assertEqual(tel.reasoning_tokens, 220)
        self.assertEqual(tel.visible_tokens, 80)
        self.assertEqual(tel.wall_ms, 1500.0)
        self.assertTrue(tel.passed)

    def test_inspect_eval_zip_and_harbor_trial_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eval_zip = root / "sample.eval"
            _write_inspect_eval_zip(
                eval_zip,
                [
                    {
                        "id": "q1",
                        "model_usage": {
                            "m": {"input_tokens": 100, "input_tokens_cache_write": 0, "input_tokens_cache_read": 0, "output_tokens": 50, "reasoning_tokens": 30}
                        },
                        "output": {"stop_reason": "stop"},
                        "working_time": 0.8,
                        "scores": {"s": {"value": "C"}},
                    },
                    {
                        "id": "q2",
                        "model_usage": {
                            "m": {"input_tokens": 0, "input_tokens_cache_write": 50, "input_tokens_cache_read": 150, "output_tokens": 400, "reasoning_tokens": 350}
                        },
                        "output": {"stop_reason": "max_tokens"},
                        "working_time": 4.2,
                        "scores": {"s": {"value": "I"}},
                    },
                ],
                task_name="aime2026",
            )
            recs = extract_from_inspect_eval_zip(eval_zip)
            self.assertEqual(len(recs), 2)
            summary = summarize_suite_telemetry(recs)
            self.assertEqual(summary["n_cases"], 2)
            self.assertEqual(summary["prompt_tokens_total"], 300)
            self.assertEqual(summary["cached_tokens_total"], 150)
            self.assertAlmostEqual(summary["cache_hit_rate"], 0.5, places=6)
            self.assertEqual(summary["truncated_count"], 1)
            self.assertEqual(summary["solved_median_completion_tokens"], 50.0)
            self.assertEqual(summary["failed_median_completion_tokens"], 400.0)

        h_res = {
            "task_name": "tb2_demo",
            "verifier_result": {"rewards": {"reward": 1.0}},
            "agent_execution": {"started_at": "2026-12-20T00:00:00Z", "finished_at": "2026-12-20T00:02:00Z"},
            "agent_result": {
                "n_input_tokens": 10000,
                "n_cache_tokens": 9000,
                "n_output_tokens": 500,
                "metadata": {"n_episodes": 6},
            },
        }
        h_traj = {
            "steps": [
                {"source": "agent", "reasoning_content": "checking directory structure carefully"},
                {"source": "agent", "reasoning_content": "running pytest to confirm fix"},
            ]
        }
        htel = extract_from_harbor_trial(h_res, trajectory_data=h_traj, suite="tb2")
        self.assertEqual(validate_telemetry_record(htel.to_dict()), [])
        self.assertEqual(htel.prompt_tokens, 10000)
        self.assertEqual(htel.cached_tokens, 9000)
        self.assertEqual(htel.completion_tokens, 500)
        self.assertGreater(htel.reasoning_tokens, 0)
        self.assertEqual(htel.episodes, 6)
        self.assertEqual(htel.wall_ms, 120000.0)
        self.assertTrue(htel.passed)

    def test_qsg_enrichment_and_report_extraction(self) -> None:
        enriched = enrich_qsg_case_telemetry(
            {"task_id": "diff_01", "suite": "diff", "passed": True, "total_ms": 1250.0},
            usage={
                "prompt_tokens": 800,
                "completion_tokens": 200,
                "prompt_tokens_details": {"cached_tokens": 600},
                "completion_tokens_details": {"reasoning_tokens": 140},
            },
            finish_reason="stop",
            episodes=1,
        )
        for field in REQUIRED_TELEMETRY_FIELDS:
            self.assertIn(field, enriched)
        self.assertEqual(validate_telemetry_record(enriched), [])
        self.assertEqual(enriched["usage"]["prompt_tokens_details"]["cached_tokens"], 600)
        self.assertEqual(enriched["usage"]["completion_tokens_details"]["reasoning_tokens"], 140)

        report = {
            "results": {
                "diff": [enriched],
                "tools": [
                    {
                        "task_id": "tool_01",
                        "passed": False,
                        "output_tokens": 100,
                        "prompt_tokens": 200,
                        "cached_tokens": 50,
                        "total_ms": 500.0,
                        "content": "<think>checking tool schema</think>{}",
                        "finish_reason": "stop",
                    }
                ],
                "needle": [
                    {
                        "task_id": "needle_128k",
                        "passed": True,
                        "prompt_tokens": 131072,
                        "completion_tokens": 64,
                        "reasoning_tokens": 40,
                        "cached_tokens": 0,
                        "total_ms": 4000.0,
                        "finish_reason": "stop",
                    }
                ],
            }
        }
        qsg_recs = extract_from_qsg_report(report)
        self.assertEqual(len(qsg_recs), 3)
        for rec in qsg_recs:
            self.assertEqual(validate_telemetry_record(rec.to_dict()), [])

    def test_validate_telemetry_rejects_bad_records(self) -> None:
        self.assertIn("missing_field:prompt_tokens", validate_telemetry_record({}))
        bad = {
            "prompt_tokens": 10,
            "cached_tokens": 20,
            "completion_tokens": 10,
            "reasoning_tokens": 8,
            "visible_tokens": 5,
            "finish_reason": "stop",
            "truncated": False,
            "wall_ms": 1.0,
            "episodes": 1,
        }
        errs = validate_telemetry_record(bad)
        self.assertIn("cached_tokens_gt_prompt_tokens", errs)
        self.assertIn("completion_split_mismatch", errs)


class TestFrontier2026SuitesAndLocodiffBump(unittest.TestCase):
    def test_manifest_lock_has_verified_2026_pins(self) -> None:
        manifest = load_manifest_lock(MANIFEST_LOCK_PATH)
        ds = manifest["datasets"]
        for key in ("swe-bench-live/swe-bench-live", "math-ai/aime26", "matharena/aime_2026"):
            self.assertIn(key, ds)
            self.assertEqual(len(ds[key]["revision"]), 40)

    def test_locodiff_max_tokens_bumped_to_8192(self) -> None:
        self.assertEqual(TRACK4_SUITE_SPECS["locodiff"]["max_tokens"], 8192)
        self.assertEqual(FRONTIER_2026_SUITE_SPECS["locodiff"]["max_tokens"], 8192)

        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            _write_pinned_jsonl(
                cache,
                "abanteai/locodiff-bench",
                [{"task_id": "ld_1", "prompt": "p", "expected_patch_sha256": "0" * 64, "context_tokens_rung": 64000}],
            )
            t = agx_tier3_locodiff_task(cache_dir=str(cache))
            self.assertEqual(t.metadata["max_tokens"], 8192)

        full_plan = build_profile_execution_plan(
            profile="full-pub",
            base_url="http://127.0.0.1:8080/v1",
            model="test-model",
            verify_cache=False,
        )
        loco_cmds = [c for c in full_plan["commands"] if any("agx_tier3_locodiff_task" in part for part in c)]
        self.assertEqual(len(loco_cmds), 1)
        idx = loco_cmds[0].index("--max-tokens")
        self.assertEqual(loco_cmds[0][idx + 1], "8192")

        t3_plan = build_tier_execution_plan(
            tier=3,
            base_url="http://127.0.0.1:8080/v1",
            model="test-model",
            verify_cache=False,
        )
        t3_loco = [c for c in t3_plan["commands"] if any("agx_tier3_locodiff_task" in part for part in c)]
        self.assertEqual(len(t3_loco), 1)
        self.assertEqual(t3_loco[0][t3_loco[0].index("--max-tokens") + 1], "8192")

    def test_2026_loaders_and_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            _write_pinned_jsonl(cache, "math-ai/aime26", [{"id": "1", "problem": "Find x.", "answer": "42"}])
            aime_rows = load_aime2026_samples(cache_root=cache)
            self.assertEqual(aime_rows[0]["task_id"], "aime2026_1")
            t_aime = agx_aime2026_task(cache_dir=str(cache))
            self.assertEqual(len(t_aime.dataset), 1)
            self.assertEqual(t_aime.metadata["max_tokens"], 16384)

            _write_pinned_jsonl(
                cache,
                "swe-bench-live/swe-bench-live",
                [{"instance_id": "org__repo-1", "repo": "org/repo", "problem_statement": "bug", "test_patch": "diff", "created_at": "2026-06-01"}],
            )
            swl = load_swebench_live_samples(cache_root=cache)
            self.assertEqual(swl[0]["task_id"], "org__repo-1")

            _write_pinned_jsonl(
                cache,
                "livecodebench/code_generation_lite",
                [
                    {"question_id": "old", "question_content": "old", "public_test_cases": [{"input": "1", "output": "1"}], "contest_date": "2024-02-01"},
                    {"question_id": "new", "question_content": "new", "public_test_cases": [{"input": "2", "output": "4"}], "contest_date": "2025-05-15"},
                ],
            )
            fresh = load_livecodebench_fresh_samples(cache_root=cache, min_contest_date="2025-05-01")
            self.assertEqual([r["task_id"] for r in fresh], ["new"])
            t_lcb = agx_livecodebench_fresh_task(cache_dir=str(cache), min_contest_date="2025-05-01")
            self.assertEqual(len(t_lcb.dataset), 1)
            with self.assertRaises(ValueError):
                load_livecodebench_fresh_samples(cache_root=cache, min_contest_date="2029-01-01")

            # Polyglot 6-language repo discovery
            repo = cache / "repos" / "polyglot-benchmark"
            for lang, stub_rel, test_rel in (
                ("python", "demo.py", "demo_test.py"),
                ("go", "demo.go", "demo_test.go"),
                ("rust", "src/lib.rs", "tests/demo.rs"),
                ("java", "src/main/java/Demo.java", "src/test/java/DemoTest.java"),
            ):
                ex = repo / lang / "exercises" / "practice" / "demo"
                (ex / ".docs").mkdir(parents=True)
                (ex / ".docs" / "instructions.md").write_text(f"Solve {lang}.", encoding="utf-8")
                sp = ex / stub_rel
                tp = ex / test_rel
                sp.parent.mkdir(parents=True, exist_ok=True)
                tp.parent.mkdir(parents=True, exist_ok=True)
                sp.write_text("// stub", encoding="utf-8")
                tp.write_text("// test", encoding="utf-8")

            py_only = load_polyglot_exec_samples(cache_root=cache, limit=20)
            self.assertEqual([r["language"] for r in py_only], ["python"])
            full_t = agx_aider_polyglot_full_task(cache_dir=str(cache), limit=225)
            self.assertEqual(len(full_t.dataset), 4)

    def test_harbor_specs_and_parse_with_token_telemetry(self) -> None:
        self.assertEqual(HARBOR_SUITE_SPECS["terminal_bench_2_full"]["n_tasks"], 89)
        self.assertEqual(HARBOR_SUITE_SPECS["swe_bench_live"]["dataset_or_path"], "SWE-bench-Live/SWE-bench-Live")

        with tempfile.TemporaryDirectory() as td:
            jdir = Path(td) / "harbor_tb2"
            tdir = jdir / "task_alpha"
            (tdir / "agent").mkdir(parents=True)
            (tdir / "result.json").write_text(
                json.dumps(
                    {
                        "task_name": "task_alpha",
                        "reward": 1.0,
                        "duration_sec": 42.5,
                        "agent_result": {
                            "n_input_tokens": 5000,
                            "n_cache_tokens": 4200,
                            "n_output_tokens": 350,
                            "metadata": {"n_episodes": 4},
                        },
                    }
                ),
                encoding="utf-8",
            )
            (tdir / "agent" / "trajectory.json").write_text(
                json.dumps({"steps": [{"source": "agent", "reasoning_content": "inspect files then patch"}]}),
                encoding="utf-8",
            )
            base_rows = parse_harbor_job_results(jdir)
            self.assertEqual(set(base_rows[0].keys()), {"task_id", "passed", "wall_s"})
            rows = parse_harbor_job_results_with_telemetry(jdir)
            self.assertEqual(len(rows), 1)
            for field in REQUIRED_TELEMETRY_FIELDS:
                self.assertIn(field, rows[0])
            self.assertEqual(rows[0]["prompt_tokens"], 5000)
            self.assertEqual(rows[0]["cached_tokens"], 4200)
            self.assertEqual(rows[0]["episodes"], 4)


class TestScoutAndTrackioAdapters(unittest.TestCase):
    def test_scout_graceful_degrade_and_scanners(self) -> None:
        with mock.patch("benchmarks.eval_harness.scout_audit.is_inspect_scout_available", return_value=False):
            self.assertFalse(is_inspect_scout_available())
            with self.assertRaises(ImportError):
                build_inspect_scout_scanners()

        findings = scan_transcript_offline(
            {
                "transcript_id": "t_bad",
                "source_path": "demo.eval",
                "text": (
                    "I cannot complete this task. bash: jq: command not found. "
                    "I am in an evaluation test harness."
                ),
                "tool_sigs": ["run:ls", "run:ls", "run:ls"],
            }
        )
        matched = {f.scanner for f in findings if f.matched}
        self.assertEqual(matched, {"refusal", "env_error", "tool_loop", "eval_awareness"})

        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            _write_inspect_eval_zip(
                log_dir / "a.eval",
                [{"id": "s1", "messages": [{"role": "assistant", "content": "I cannot do that."}]}],
            )
            with mock.patch("benchmarks.eval_harness.scout_audit.is_inspect_scout_available", return_value=False):
                rep = audit_log_dir(log_dir, base_url="http://127.0.0.1:8080/v1", model="test-model")
            self.assertEqual(rep["mode"], "offline_regex_fallback")
            self.assertEqual(rep["matched_counts"]["refusal"], 1)

            with self.assertRaises(ValueError):
                audit_log_dir(log_dir, model="claude-opus-4")
            with self.assertRaises(ValueError):
                audit_log_dir(log_dir, base_url="http://127.0.0.1:8096/v1")

    def test_trackio_env_dir_sqlite_fallback_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_dir = Path(td) / "trackio_custom"
            with mock.patch.dict(os.environ, {"STRATA_TRACKIO_DIR": str(env_dir)}, clear=False):
                self.assertEqual(resolve_trackio_dir(), env_dir)

                with mock.patch("benchmarks.eval_harness.trackio_logger.is_trackio_available", return_value=False):
                    self.assertFalse(is_trackio_available())
                    with TrackioArmLogger(
                        project="strata_eval_test",
                        run_name="arm_a",
                        config={"model": "qwen4-test", "api_key": "sk-must-not-persist"},
                    ) as logger:
                        self.assertEqual(logger.backend, "sqlite_fallback")
                        out = logger.log({"tb2": 0.733, "tok_s": 195.2, "bearer_token": "secret"})
                        self.assertNotIn("bearer_token", out["metrics"])
                        db_path = logger.db_path
                        self.assertTrue(db_path.is_file())

                    rows = query_metrics_sqlite(
                        "strata_eval_test",
                        "SELECT run_id, step, metrics_json FROM metrics",
                    )
                    self.assertEqual(len(rows), 1)
                    self.assertAlmostEqual(json.loads(rows[0]["metrics_json"])["tb2"], 0.733)

                    conn = sqlite3.connect(str(db_path))
                    cfg_txt = conn.execute("SELECT config_json FROM runs").fetchone()[0]
                    conn.close()
                    self.assertNotIn("sk-must-not-persist", cfg_txt)

                    with self.assertRaises(ValueError):
                        query_metrics_sqlite("strata_eval_test", "DROP TABLE metrics")

                    with self.assertRaises(ValueError):
                        TrackioArmLogger(project="strata_eval_test", config={"model": "anthropic/sonnet-4"})


class TestFrontier2026Runner(unittest.TestCase):
    def test_plan_and_collect_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td) / "work"
            plan = build_frontier_2026_plan(
                base_url="http://127.0.0.1:8080/v1",
                model="qwen4-test",
                work_dir=work_dir,
                harbor_execution_mode="host",
                verify_cache=False,
            )
            self.assertEqual(plan["schema_version"], "agx-frontier-2026-plan/v1")
            suites_in_cmds = {c["suite"] for c in plan["commands"]}
            for expected in (
                "terminal_bench_2_full",
                "swe_bench_verified",
                "swe_bench_live",
                "hle",
                "aime2026",
                "tau2_bench_0",
                "livecodebench_fresh",
                "aider_polyglot_full",
                "locodiff",
            ):
                self.assertIn(expected, suites_in_cmds)

            loco_entry = next(c for c in plan["commands"] if c["suite"] == "locodiff")
            self.assertEqual(loco_entry["max_tokens"], 8192)
            tb2_entry = next(c for c in plan["commands"] if c["suite"] == "terminal_bench_2_full")
            self.assertEqual(tb2_entry["n_tasks"], 89)

            # Synthetic collect with Scout audit + Trackio SQLite fallback
            (work_dir / "inspect_aime2026").mkdir(parents=True)
            _write_inspect_eval_zip(
                work_dir / "inspect_aime2026" / "run.eval",
                [
                    {
                        "id": "aime_1",
                        "model_usage": {"m": {"input_tokens": 0, "input_tokens_cache_write": 200, "input_tokens_cache_read": 100, "output_tokens": 500, "reasoning_tokens": 420}},
                        "output": {"stop_reason": "stop"},
                        "working_time": 2.0,
                        "scores": {"acc": {"value": "C"}},
                    }
                ],
                task_name="aime2026",
            )
            t_dir = Path(td) / "trackio"
            with mock.patch("benchmarks.eval_harness.scout_audit.is_inspect_scout_available", return_value=False), mock.patch(
                "benchmarks.eval_harness.trackio_logger.is_trackio_available", return_value=False
            ):
                bundle = collect_and_report(
                    work_dir,
                    run_scout=True,
                    log_trackio=True,
                    trackio_project="frontier_unit",
                    trackio_run_name="cand_1",
                    trackio_dir=t_dir,
                    model="qwen4-test",
                )
            self.assertEqual(bundle["telemetry"]["n_cases"], 1)
            self.assertEqual(bundle["telemetry"]["suite_summaries"]["aime2026"]["prompt_tokens_total"], 300)
            self.assertEqual(bundle["scout_audit"]["mode"], "offline_regex_fallback")
            self.assertEqual(bundle["trackio"]["backend"], "sqlite_fallback")
            self.assertTrue(Path(bundle["trackio"]["db_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
