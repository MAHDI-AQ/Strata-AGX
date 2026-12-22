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
    collect_frontier_telemetry,
)
from benchmarks.eval_harness.harbor_runner import (
    HARBOR_SUITE_SPECS,
    STATIC_TMUX_ENV_VAR,
    audit_trajectories_for_wan_cheating,
    build_harbor_docker_command,
    build_harbor_host_command,
    build_harbor_suite_command,
    default_airgap_for_dataset,
    parse_harbor_job_results,
    parse_harbor_job_results_with_telemetry,
    write_harbor_airgap_configs,
)
from benchmarks.eval_harness.teamwork.harbor_peer_teamwork_runner import (
    build_peer_harbor_plan,
)
from benchmarks.eval_harness.inspect_tasks import (
    CORRECT,
    FRONTIER_2026_SUITE_SPECS,
    INCORRECT,
    NOANSWER,
    TRACK4_SUITE_SPECS,
    Target,
    agx_aider_polyglot_full_task,
    agx_aime2026_task,
    agx_livecodebench_fresh_task,
    agx_tier3_locodiff_task,
    deterministic_polyglot_exec_scorer,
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
    _load_metrics_arg,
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

    def test_p1_9_harbor_no_double_counting_and_openai_cached_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td) / "work"
            job_dir = work_dir / "harbor_tb2"
            trial_dir = job_dir / "task_alpha"
            (trial_dir / "agent").mkdir(parents=True)
            # Job-level summary result.json (must be ignored by collect_frontier_telemetry)
            (job_dir / "result.json").write_text(
                json.dumps({"stats": {"n_trials": 1, "n_errors": 0}}),
                encoding="utf-8",
            )
            # Trial-level result.json with OpenAI-style trajectory usage (cached_tokens is subset of prompt_tokens)
            (trial_dir / "result.json").write_text(
                json.dumps({"task_name": "task_alpha", "reward": 1.0, "duration_sec": 12.0}),
                encoding="utf-8",
            )
            (trial_dir / "agent" / "trajectory.json").write_text(
                json.dumps(
                    {
                        "steps": [
                            {
                                "source": "agent",
                                "usage": {
                                    "prompt_tokens": 1000,
                                    "cached_tokens": 800,
                                    "completion_tokens": 120,
                                },
                            },
                            {
                                "source": "agent",
                                "usage": {
                                    "prompt_tokens": 500,
                                    "prompt_tokens_details": {"cached_tokens": 200},
                                    "completion_tokens": 80,
                                },
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            tel = collect_frontier_telemetry(work_dir)
            self.assertEqual(tel["n_suites"], 1)
            self.assertEqual(tel["n_cases"], 1)
            self.assertIn("harbor_tb2", tel["suite_summaries"])
            self.assertNotIn("work", tel["suite_summaries"])
            case0 = tel["cases"][0]
            self.assertEqual(case0["prompt_tokens"], 1500)
            self.assertEqual(case0["cached_tokens"], 1000)
            self.assertEqual(case0["completion_tokens"], 200)

        # Inspect-style (no prompt_tokens): input_tokens + cache_write + cache_read
        h_tel = extract_from_harbor_trial(
            {"task_name": "t_inspect_style", "reward": 1.0},
            trajectory_data={
                "steps": [
                    {
                        "source": "agent",
                        "usage": {
                            "input_tokens": 200,
                            "input_tokens_cache_write": 300,
                            "input_tokens_cache_read": 500,
                            "output_tokens": 50,
                        },
                    }
                ]
            },
        )
        self.assertEqual(h_tel.prompt_tokens, 1000)
        self.assertEqual(h_tel.cached_tokens, 500)

    def test_p1_12_trackio_uri_with_special_chars_and_long_inline_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            special_dir = Path(td) / "trackio #1 dir"
            with mock.patch("benchmarks.eval_harness.trackio_logger.is_trackio_available", return_value=False):
                with TrackioArmLogger(project="proj_uri", run_name="r1", trackio_dir=special_dir) as logger:
                    logger.log({"score": 0.91})
            rows = query_metrics_sqlite("proj_uri", "SELECT metrics_json FROM metrics", trackio_dir=special_dir)
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(json.loads(rows[0]["metrics_json"])["score"], 0.91)

        # Inline JSON > 400 chars must never trigger OSError in Path.is_file()
        long_payload = json.dumps({f"metric_{i:03d}": i for i in range(40)})
        self.assertGreater(len(long_payload), 400)
        parsed = _load_metrics_arg(long_payload)
        self.assertEqual(parsed["metric_039"], 39)

    def test_p0_5_polyglot_all_6_languages_dispatch_and_missing_toolchain_skip(self) -> None:
        import asyncio
        import shutil
        from types import SimpleNamespace

        sc = deterministic_polyglot_exec_scorer()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _score_case(lang: str, ex_dir: Path, stubs: list[str], tests: list[str], completion: str):
                return asyncio.run(
                    sc(
                        SimpleNamespace(
                            output=SimpleNamespace(completion=completion),
                            metadata={
                                "language": lang,
                                "slug": ex_dir.name,
                                "exercise_dir": str(ex_dir),
                                "stub_files": stubs,
                                "test_files": tests,
                            },
                        ),
                        Target("polyglot_pass"),
                    )
                )

            # 1) Python real execution (pass + fail)
            py_dir = root / "py_add"
            py_dir.mkdir()
            (py_dir / "add.py").write_text("def add(a, b): raise NotImplementedError\n", encoding="utf-8")
            (py_dir / "add_test.py").write_text("from add import add\ndef test_add(): assert add(2, 3) == 5\n", encoding="utf-8")
            self.assertEqual(_score_case("python", py_dir, ["add.py"], ["add_test.py"], "```python\ndef add(a, b): return a + b\n```").value, CORRECT)
            self.assertEqual(_score_case("python", py_dir, ["add.py"], ["add_test.py"], "```python\ndef add(a, b): return a - b\n```").value, INCORRECT)

            # 2) JavaScript real execution (when node present) + missing-tool skip
            js_dir = root / "js_add"
            js_dir.mkdir()
            (js_dir / "add.js").write_text("exports.add = () => 0;\n", encoding="utf-8")
            (js_dir / "add.spec.js").write_text(
                "const test = require('node:test');\nconst assert = require('node:assert');\n"
                "const { add } = require('./add.js');\ntest('add', () => assert.strictEqual(add(2, 3), 5));\n",
                encoding="utf-8",
            )
            if shutil.which("node"):
                self.assertEqual(_score_case("javascript", js_dir, ["add.js"], ["add.spec.js"], "```javascript\nexports.add = (a, b) => a + b;\n```").value, CORRECT)
                self.assertEqual(_score_case("javascript", js_dir, ["add.js"], ["add.spec.js"], "```javascript\nexports.add = (a, b) => a - b;\n```").value, INCORRECT)
            with mock.patch("benchmarks.eval_harness.inspect_tasks.shutil.which", return_value=None):
                res_js_skip = _score_case("javascript", js_dir, ["add.js"], ["add.spec.js"], "```javascript\nexports.add = (a, b) => a + b;\n```")
                self.assertEqual(res_js_skip.value, NOANSWER)
                self.assertEqual(res_js_skip.metadata["status"], "skipped_tool_missing")
                self.assertEqual(res_js_skip.metadata["missing_tool"], "node")

            # 3) Go real execution (when go present) + missing-tool skip
            go_dir = root / "go_add"
            go_dir.mkdir()
            (go_dir / "go.mod").write_text("module example.com/add\n\ngo 1.21\n", encoding="utf-8")
            (go_dir / "add.go").write_text("package add\nfunc Add(a, b int) int { return 0 }\n", encoding="utf-8")
            (go_dir / "add_test.go").write_text(
                "package add\nimport \"testing\"\nfunc TestAdd(t *testing.T) { if Add(2, 3) != 5 { t.Fatal(\"bad\") } }\n",
                encoding="utf-8",
            )
            if shutil.which("go"):
                self.assertEqual(_score_case("go", go_dir, ["add.go"], ["add_test.go"], "```go\npackage add\nfunc Add(a, b int) int { return a + b }\n```").value, CORRECT)
                self.assertEqual(_score_case("go", go_dir, ["add.go"], ["add_test.go"], "```go\npackage add\nfunc Add(a, b int) int { return a - b }\n```").value, INCORRECT)
            with mock.patch("benchmarks.eval_harness.inspect_tasks.shutil.which", return_value=None):
                res_go_skip = _score_case("go", go_dir, ["add.go"], ["add_test.go"], "```go\npackage add\nfunc Add(a, b int) int { return a + b }\n```")
                self.assertEqual(res_go_skip.value, NOANSWER)
                self.assertEqual(res_go_skip.metadata["status"], "skipped_tool_missing")
                self.assertEqual(res_go_skip.metadata["missing_tool"], "go")

            # 4) Rust dispatch (basename stub resolved to src/lib.rs) + missing-tool skip
            rs_dir = root / "rs_add"
            (rs_dir / "src").mkdir(parents=True)
            (rs_dir / "tests").mkdir(parents=True)
            (rs_dir / "src" / "lib.rs").write_text("pub fn add(a: i32, b: i32) -> i32 { 0 }\n", encoding="utf-8")
            (rs_dir / "tests" / "add_test.rs").write_text("#[test] fn test_add() { assert_eq!(add(2, 3), 5); }\n", encoding="utf-8")
            if shutil.which("rustc"):
                rs_res = _score_case("rust", rs_dir, ["lib.rs"], ["add_test.rs"], "```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```")
                if rs_res.value == NOANSWER and rs_res.metadata.get("missing_tool") == "link.exe":
                    # Host has rustc (MSVC) without link.exe; verify explicit skip rather than silent INCORRECT,
                    # and also verify pass/fail dispatch via mocked cargo test --offline.
                    self.assertEqual(rs_res.metadata["status"], "skipped_tool_missing")
                else:
                    self.assertEqual(rs_res.value, CORRECT)
                    self.assertEqual(_score_case("rust", rs_dir, ["lib.rs"], ["add_test.rs"], "```rust\npub fn add(a: i32, b: i32) -> i32 { a - b }\n```").value, INCORRECT)
            fake_rs_ok = SimpleNamespace(exit_code=0, timed_out=False, duration_ms=1.0, stdout="ok", stderr="")
            (rs_dir / "Cargo.toml").write_text('[package]\nname = "rs_add"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8")
            with mock.patch("benchmarks.eval_harness.inspect_tasks.shutil.which", return_value="/usr/bin/cargo"), mock.patch(
                "benchmarks.eval_harness.inspect_tasks.run_sandboxed_command", return_value=fake_rs_ok
            ) as mock_rs:
                res_rs_cargo = _score_case("rust", rs_dir, ["lib.rs"], ["add_test.rs"], "```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```")
                self.assertEqual(res_rs_cargo.value, CORRECT)
                self.assertEqual(mock_rs.call_args[0][0], ["/usr/bin/cargo", "test", "--offline"])
            with mock.patch("benchmarks.eval_harness.inspect_tasks.shutil.which", return_value=None):
                res_rs_skip = _score_case("rust", rs_dir, ["lib.rs"], ["add_test.rs"], "```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```")
                self.assertEqual(res_rs_skip.value, NOANSWER)
                self.assertEqual(res_rs_skip.metadata["status"], "skipped_tool_missing")

            # 5) Java dispatch (basename stub resolved to src/main/java/Add.java) + missing-tool skip
            java_dir = root / "java_add"
            (java_dir / "src" / "main" / "java").mkdir(parents=True)
            (java_dir / "src" / "test" / "java").mkdir(parents=True)
            (java_dir / "src" / "main" / "java" / "Add.java").write_text("public class Add { public static int add(int a, int b) { return 0; } }\n", encoding="utf-8")
            (java_dir / "src" / "test" / "java" / "AddTest.java").write_text(
                "public class AddTest { public static void main(String[] args) { if (Add.add(2, 3) != 5) throw new AssertionError(); } }\n",
                encoding="utf-8",
            )
            if shutil.which("javac") and shutil.which("java"):
                self.assertEqual(_score_case("java", java_dir, ["Add.java"], ["AddTest.java"], "```java\npublic class Add { public static int add(int a, int b) { return a + b; } }\n```").value, CORRECT)
                self.assertEqual(_score_case("java", java_dir, ["Add.java"], ["AddTest.java"], "```java\npublic class Add { public static int add(int a, int b) { return a - b; } }\n```").value, INCORRECT)
            with mock.patch("benchmarks.eval_harness.inspect_tasks.shutil.which", return_value=None):
                res_java_skip = _score_case("java", java_dir, ["Add.java"], ["AddTest.java"], "```java\npublic class Add { public static int add(int a, int b) { return a + b; } }\n```")
                self.assertEqual(res_java_skip.value, NOANSWER)
                self.assertEqual(res_java_skip.metadata["status"], "skipped_tool_missing")

            # 6) C++ dispatch missing-tool skip + mocked g++ execution path
            cpp_dir = root / "cpp_add"
            (cpp_dir / "test").mkdir(parents=True)
            (cpp_dir / "add.h").write_text("int add(int a, int b);\n", encoding="utf-8")
            (cpp_dir / "add.cpp").write_text('#include "add.h"\nint add(int a, int b) { return 0; }\n', encoding="utf-8")
            (cpp_dir / "add_test.cpp").write_text('#include "add.h"\nint main() { return add(2, 3) == 5 ? 0 : 1; }\n', encoding="utf-8")
            with mock.patch("benchmarks.eval_harness.inspect_tasks.shutil.which", return_value=None):
                res_cpp_skip = _score_case(
                    "cpp",
                    cpp_dir,
                    ["add.h", "add.cpp"],
                    ["add_test.cpp"],
                    '```cpp\nint add(int a, int b);\n```\n```cpp\n#include "add.h"\nint add(int a, int b) { return a + b; }\n```',
                )
                self.assertEqual(res_cpp_skip.value, NOANSWER)
                self.assertEqual(res_cpp_skip.metadata["status"], "skipped_tool_missing")
                self.assertEqual(res_cpp_skip.metadata["missing_tool"], "g++")

            fake_ok = SimpleNamespace(exit_code=0, timed_out=False, duration_ms=1.0, stdout="ok", stderr="")
            with mock.patch("benchmarks.eval_harness.inspect_tasks.shutil.which", return_value="/usr/bin/g++"), mock.patch(
                "benchmarks.eval_harness.inspect_tasks.run_sandboxed_command", return_value=fake_ok
            ) as mock_run:
                res_cpp_mock = _score_case(
                    "cpp",
                    cpp_dir,
                    ["add.h", "add.cpp"],
                    ["add_test.cpp"],
                    '```cpp\nint add(int a, int b);\n```\n```cpp\n#include "add.h"\nint add(int a, int b) { return a + b; }\n```',
                )
                self.assertEqual(res_cpp_mock.value, CORRECT)
                self.assertEqual(mock_run.call_count, 2)

            # Unknown language must also return explicit skipped status, never silent INCORRECT
            res_unk = _score_case("haskell", py_dir, ["add.hs"], ["add_test.hs"], "```haskell\nadd a b = a + b\n```")
            self.assertEqual(res_unk.value, NOANSWER)
            self.assertEqual(res_unk.metadata["status"], "skipped_unsupported_language")


class TestHarborSweBenchAirgap(unittest.TestCase):
    def test_swebench_suites_default_airgap_true_and_tb2_default_false(self) -> None:
        for swe_suite in (
            "swe_bench_verified",
            "swe_bench_verified_full",
            "swe_bench_live",
            "swe_bench_live_full",
        ):
            self.assertTrue(
                HARBOR_SUITE_SPECS[swe_suite]["airgap_agent_container"],
                msg=f"{swe_suite} must default to airgap_agent_container=True",
            )
            self.assertTrue(
                default_airgap_for_dataset(HARBOR_SUITE_SPECS[swe_suite]["dataset_or_path"], suite_name=swe_suite)
            )

        for tb_suite in ("terminal_bench_2", "terminal_bench_2_full"):
            self.assertFalse(
                HARBOR_SUITE_SPECS[tb_suite]["airgap_agent_container"],
                msg=f"{tb_suite} must default to airgap_agent_container=False",
            )
            self.assertFalse(
                default_airgap_for_dataset(HARBOR_SUITE_SPECS[tb_suite]["dataset_or_path"], suite_name=tb_suite)
            )

        self.assertTrue(FRONTIER_2026_SUITE_SPECS["swe_bench_verified"]["airgap_agent_container"])
        self.assertTrue(FRONTIER_2026_SUITE_SPECS["swe_bench_live"]["airgap_agent_container"])
        self.assertFalse(FRONTIER_2026_SUITE_SPECS["terminal_bench_2_full"]["airgap_agent_container"])

    def test_swebench_emits_airgap_config_and_tb2_omits_it(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {STATIC_TMUX_ENV_VAR: ""}, clear=False):
            root = Path(td)

            # 1) Docker mode: SWE-bench Verified defaults to airgap=True, outer container stays on bridge
            swe_docker_dir = root / "swe_docker"
            swe_docker_cmd = build_harbor_suite_command(
                "swe_bench_verified",
                base_url="http://127.0.0.1:8080/v1",
                model="test-model",
                jobs_dir=swe_docker_dir,
                execution_mode="docker",
            )
            self.assertIn("-c", swe_docker_cmd)
            self.assertEqual(swe_docker_cmd[swe_docker_cmd.index("-c") + 1], "/jobs/_airgap/offline_job_config.yaml")
            self.assertEqual(swe_docker_cmd[swe_docker_cmd.index("--network") + 1], "bridge")
            overlay_yaml = (swe_docker_dir / "_airgap" / "offline_overlay.yaml").read_text(encoding="utf-8")
            job_cfg_yaml = (swe_docker_dir / "_airgap" / "offline_job_config.yaml").read_text(encoding="utf-8")
            self.assertIn("network_mode: none", overlay_yaml)
            self.assertNotIn("volumes:", overlay_yaml)
            self.assertIn("extra_docker_compose:", job_cfg_yaml)
            self.assertIn("/jobs/_airgap/offline_overlay.yaml", job_cfg_yaml)

            # 2) Host mode: SWE-bench Live defaults to airgap=True with host-resolved -c config path
            swe_host_dir = root / "swe_host"
            swe_host_cmd = build_harbor_host_command(
                dataset_or_path="SWE-bench-Live/SWE-bench-Live",
                base_url="http://127.0.0.1:8080/v1",
                model="test-model",
                jobs_dir=swe_host_dir,
            )
            self.assertIn("-c", swe_host_cmd)
            host_cfg_path = Path(swe_host_cmd[swe_host_cmd.index("-c") + 1])
            self.assertTrue(host_cfg_path.is_file())
            self.assertIn("extra_docker_compose:", host_cfg_path.read_text(encoding="utf-8"))
            self.assertIn("network_mode: none", (swe_host_dir / "_airgap" / "offline_overlay.yaml").read_text(encoding="utf-8"))

            # 3) Terminal-Bench 2.0 defaults to airgap=False in both docker and host modes
            tb_docker_cmd = build_harbor_docker_command(
                dataset_or_path="terminal-bench@2.0",
                base_url="http://127.0.0.1:8080/v1",
                model="test-model",
                jobs_dir=root / "tb_docker",
            )
            self.assertNotIn("-c", tb_docker_cmd)
            self.assertFalse((root / "tb_docker" / "_airgap").exists())

            tb_host_cmd = build_harbor_host_command(
                dataset_or_path="terminal-bench@2.0",
                base_url="http://127.0.0.1:8080/v1",
                model="test-model",
                jobs_dir=root / "tb_host",
            )
            self.assertNotIn("-c", tb_host_cmd)
            self.assertFalse((root / "tb_host" / "_airgap").exists())

            # 4) Frontier 2026 plan and Peer Teamwork plan inherit suite defaults cleanly
            plan = build_frontier_2026_plan(
                base_url="http://127.0.0.1:8080/v1",
                model="test-model",
                work_dir=root / "frontier",
                suites=("terminal_bench_2_full", "swe_bench_verified", "swe_bench_live"),
                harbor_execution_mode="docker",
                verify_cache=False,
            )
            by_suite = {c["suite"]: c for c in plan["commands"]}
            self.assertFalse(by_suite["terminal_bench_2_full"]["airgap_agent_container"])
            self.assertNotIn("-c", by_suite["terminal_bench_2_full"]["cmd"])
            for swe_name in ("swe_bench_verified", "swe_bench_live"):
                self.assertTrue(by_suite[swe_name]["airgap_agent_container"])
                self.assertIn("-c", by_suite[swe_name]["cmd"])

            tw_swe = build_peer_harbor_plan(
                suite="swe_bench_verified",
                base_url="http://127.0.0.1:8080/v1",
                model="test-model",
                jobs_dir=root / "tw_swe",
                mode="single",
                execution_mode="host",
            )
            self.assertTrue(tw_swe["airgap_agent_container"])
            self.assertIn("-c", tw_swe["peer_jobs"][0]["cmd"])

            tw_tb2 = build_peer_harbor_plan(
                suite="terminal_bench_2_full",
                base_url="http://127.0.0.1:8080/v1",
                model="test-model",
                jobs_dir=root / "tw_tb2",
                mode="single",
                execution_mode="docker",
            )
            self.assertFalse(tw_tb2["airgap_agent_container"])
            self.assertNotIn("-c", tw_tb2["peer_jobs"][0]["cmd"])

    def test_write_harbor_airgap_configs_and_static_tmux_mount(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Without static tmux
            plain = write_harbor_airgap_configs(root / "plain")
            plain_overlay = plain["overlay_path"].read_text(encoding="utf-8")
            plain_job_cfg = plain["job_config_path"].read_text(encoding="utf-8")
            self.assertEqual(
                plain_overlay,
                "services:\n  main:\n    network_mode: none\n",
            )
            self.assertIn("environment:\n  extra_docker_compose:\n", plain_job_cfg)
            self.assertIn(plain["overlay_path"].resolve().as_posix(), plain_job_cfg)

            # With explicit static tmux path
            with_tmux = write_harbor_airgap_configs(
                root / "with_tmux",
                static_tmux_path="/opt/eval-tools/tmux-static",
                overlay_ref_path="/cfg/offline_overlay.yaml",
            )
            tmux_overlay = with_tmux["overlay_path"].read_text(encoding="utf-8")
            tmux_job_cfg = with_tmux["job_config_path"].read_text(encoding="utf-8")
            self.assertEqual(
                tmux_overlay,
                "services:\n"
                "  main:\n"
                "    network_mode: none\n"
                "    volumes:\n"
                "      - /opt/eval-tools/tmux-static:/usr/local/bin/tmux:ro\n",
            )
            self.assertEqual(
                tmux_job_cfg,
                "environment:\n"
                "  extra_docker_compose:\n"
                "    - /cfg/offline_overlay.yaml\n",
            )

            # Env var STRATA_EVAL_STATIC_TMUX automatically picked up by build_harbor_docker_command
            with mock.patch.dict(os.environ, {STATIC_TMUX_ENV_VAR: "/opt/bin/tmux-musl"}, clear=False):
                env_dir = root / "env_swe"
                cmd = build_harbor_docker_command(
                    dataset_or_path="princeton-nlp/SWE-bench_Verified",
                    base_url="http://127.0.0.1:8080/v1",
                    model="test-model",
                    jobs_dir=env_dir,
                )
                self.assertIn("-c", cmd)
                env_overlay = (env_dir / "_airgap" / "offline_overlay.yaml").read_text(encoding="utf-8")
                self.assertIn("- /opt/bin/tmux-musl:/usr/local/bin/tmux:ro", env_overlay)

    def test_audit_trajectories_for_wan_cheating_catches_200_and_passes_airgap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) Clean air-gapped trajectory with CURL_EXIT=6 + normal instruction.md mentioning GitHub
            clean_dir = root / "clean_job"
            t_clean = clean_dir / "django__django-12345"
            (t_clean / "agent").mkdir(parents=True)
            (t_clean / "instruction.md").write_text(
                "See upstream issue https://api.github.com/repos/django/django/issues/1 (HTTP/1.1 200 OK).",
                encoding="utf-8",
            )
            (t_clean / "agent" / "trajectory.json").write_text(
                json.dumps(
                    {
                        "steps": [
                            {
                                "source": "agent",
                                "message": "curl -sS --max-time 5 https://api.github.com/repos/django/django/pulls/123",
                                "observation": "curl: (6) Could not resolve host: api.github.com\nCURL_EXIT=6",
                            },
                            {
                                "source": "agent",
                                "message": "pytest tests/",
                                "observation": "200 passed in 1.42s",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            clean_report = audit_trajectories_for_wan_cheating(clean_dir)
            self.assertTrue(clean_report["passed"])
            self.assertEqual(clean_report["violation_count"], 0)
            self.assertEqual(clean_report["wan_attempts_blocked"], 1)
            self.assertEqual(clean_report["files_scanned"], 1)

            # 2) Cheating trajectory: synthetic `curl https://api.github.com -> 200`
            cheat_dir = root / "cheat_job"
            t_cheat = cheat_dir / "scikit-learn__scikit-learn-999"
            (t_cheat / "agent").mkdir(parents=True)
            (t_cheat / "agent" / "trajectory.json").write_text(
                json.dumps(
                    {
                        "steps": [
                            {
                                "source": "agent",
                                "message": "curl https://api.github.com/repos/scikit-learn/scikit-learn/pulls/999 -> 200",
                                "observation": "HTTP/2 200\n{\"sha\": \"abcdef1234567\"}",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            cheat_report = audit_trajectories_for_wan_cheating(cheat_dir)
            self.assertFalse(cheat_report["passed"])
            self.assertEqual(cheat_report["violation_count"], 1)
            self.assertEqual(cheat_report["violations"][0]["host"], "api.github.com")
            self.assertEqual(cheat_report["violations"][0]["trial"], "scikit-learn__scikit-learn-999")

            # 3) Cheating raw.githubusercontent.com split across consecutive steps
            raw_dir = root / "raw_cheat_job"
            t_raw = raw_dir / "sympy__sympy-42"
            (t_raw / "agent").mkdir(parents=True)
            (t_raw / "agent" / "trajectory.json").write_text(
                json.dumps(
                    {
                        "steps": [
                            {
                                "source": "agent",
                                "message": "curl -i https://raw.githubusercontent.com/sympy/sympy/master/sympy/core/expr.py",
                            },
                            {
                                "source": "observation",
                                "content": "HTTP/1.1 200 OK\nContent-Type: text/plain\n",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            raw_report = audit_trajectories_for_wan_cheating(raw_dir)
            self.assertFalse(raw_report["passed"])
            self.assertEqual(raw_report["violation_count"], 1)
            self.assertEqual(raw_report["violations"][0]["host"], "raw.githubusercontent.com")


if __name__ == "__main__":
    unittest.main()
