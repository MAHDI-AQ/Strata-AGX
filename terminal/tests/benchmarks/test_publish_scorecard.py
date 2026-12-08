#!/usr/bin/env python3
"""Unit tests for publish_scorecard.py provenance extraction, v1/v2 citation validation, and SVG charts."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

_TERMINAL_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_DIR))

from benchmarks.eval_harness.publish_scorecard import (  # noqa: E402
    SCHEMA_VERSION,
    SCHEMA_VERSION_V2,
    build_v2_manifest,
    extract_eval_manifest,
    generate_charts,
    load_cited_baselines,
    load_sources_v2,
    wilson_95_ci,
    write_provenance_manifests,
)


def _write_synthetic_eval(path: Path, *, task: str = "inspect_evals/gpqa_diamond", acc: float = 0.72, stderr: float = 0.03) -> str:
    header = {
        "status": "success",
        "eval": {
            "task": task,
            "model": "openai/strata-agx-iq3s",
            "config": {"temperature": 0.7, "epochs": 3, "max_connections": 6, "limit": None},
            "dataset": {"samples": 198},
        },
        "results": {
            "total_samples": 198,
            "completed_samples": 198,
            "scores": [
                {
                    "name": "choice",
                    "scored_samples": 198,
                    "unscored_samples": 0,
                    "metrics": {
                        "accuracy": {"name": "accuracy", "value": acc},
                        "stderr": {"name": "stderr", "value": stderr},
                    },
                }
            ],
        },
        "stats": {
            "started_at": "2026-12-05T22:22:00Z",
            "completed_at": "2026-12-05T23:10:00Z",
            "model_usage": {"openai/strata-agx-iq3s": {"input_tokens": 120000, "output_tokens": 24000, "total_tokens": 144000}},
        },
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("header.json", json.dumps(header))
        zf.writestr("samples/sample_1.json", "{}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestPublishScorecard(unittest.TestCase):
    def test_extract_eval_manifest_sha256_and_compact_size(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eval_path = Path(td) / "gpqa_diamond.eval"
            expected_sha = _write_synthetic_eval(eval_path)
            manifest = extract_eval_manifest(eval_path, command="inspect eval inspect_evals/gpqa_diamond --epochs 3")

            self.assertEqual(manifest["schema_version"], SCHEMA_VERSION)
            self.assertEqual(manifest["eval_filename"], "gpqa_diamond.eval")
            self.assertEqual(manifest["eval_sha256"], expected_sha)
            self.assertEqual(manifest["task"], "inspect_evals/gpqa_diamond")
            self.assertEqual(manifest["config"]["epochs"], 3)
            self.assertEqual(manifest["total_samples"], 198)
            self.assertEqual(manifest["scores"][0]["accuracy"], 0.72)
            self.assertEqual(manifest["scores"][0]["stderr"], 0.03)
            self.assertLess(len(json.dumps(manifest).encode("utf-8")), 5120)

    def test_load_cited_baselines_fails_closed_on_missing_or_placeholder_urls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_missing = Path(td) / "missing_url.json"
            bad_missing.write_text(
                json.dumps([{"model": "Qwen3-235B", "benchmark": "gpqa_diamond", "value": 71.1, "source_url": "", "retrieved_utc": "2026-12-06T00:00:00Z"}]),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "source_url"):
                load_cited_baselines(bad_missing)

            bad_placeholder = Path(td) / "placeholder_url.json"
            bad_placeholder.write_text(
                json.dumps([{"model": "Qwen3-235B", "benchmark": "gpqa_diamond", "value": 71.1, "source_url": "https://example.com/qwen", "retrieved_utc": "2026-12-06T00:00:00Z"}]),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "example.com"):
                load_cited_baselines(bad_placeholder)

            good = Path(td) / "good.json"
            good.write_text(
                json.dumps([{"model": "Qwen3-235B-BF16", "benchmark": "gpqa_diamond", "value": 71.1, "source_url": "https://huggingface.co/Qwen/Qwen3-235B-A22B", "retrieved_utc": "2026-12-06T00:00:00Z"}]),
                encoding="utf-8",
            )
            loaded = load_cited_baselines(good)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["model"], "Qwen3-235B-BF16")

    def test_repo_2026_12_08_sources_v2_validates_and_preserves_nulls(self) -> None:
        sources_path = _REPO_ROOT / "docs" / "results" / "2026-12-08" / "sources.json"
        v2 = load_sources_v2(sources_path)
        self.assertEqual(v2["schema_version"], "agx-cited-sources/v2")
        self.assertIsNone(v2["benchmarks"]["aime2025"]["native_bf16"]["score"])
        self.assertEqual(v2["benchmarks"]["aime2025"]["ista_iq3s"]["score"], 100.0)
        self.assertEqual(v2["benchmarks"]["gpqa_diamond"]["native_bf16"]["score"], 91.7)
        self.assertEqual(v2["benchmarks"]["gpqa_diamond"]["ista_iq3s"]["score"], 92.93)
        flat = load_cited_baselines(sources_path)
        self.assertTrue(any(e["benchmark"] == "gpqa_diamond" and e["arm_key"] == "native_bf16" for e in flat))
        self.assertFalse(any(e["benchmark"] == "aime2025" and e["arm_key"] == "native_bf16" for e in flat))

    def test_build_and_write_v2_manifests_under_5kb(self) -> None:
        low, high = wilson_95_ci(175, 198)
        self.assertGreater(low, 80.0)
        self.assertLess(high, 95.0)
        m = build_v2_manifest(
            benchmark="gpqa_diamond",
            arm_key="agx_iq3s",
            engine_git_sha="b97299e73dc4",
            recipe_sha256="abc123",
            gateway_url="https://gateway.local:18443/v1",
            n=198,
            score=88.4,
            raw_output_sha256="deadbeef",
            mcnemar_exact_p=1.0,
            bh_fdr_q=1.0,
        )
        self.assertEqual(m["schema_version"], SCHEMA_VERSION_V2)
        with tempfile.TemporaryDirectory() as td:
            written = write_provenance_manifests([m], Path(td))
            self.assertEqual(written[0].name, "gpqa_diamond__agx_iq3s.json")
            self.assertLess(written[0].stat().st_size, 5120)

    def test_legacy_generate_charts_backward_compat_without_hardcoded_lat_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            eval_path = td_p / "gpqa.eval"
            _write_synthetic_eval(eval_path)
            manifest = extract_eval_manifest(eval_path)
            manifest["total_samples"] = 594
            baselines_path = td_p / "baselines.json"
            baselines_path.write_text(
                json.dumps([
                    {"model": "Qwen3-235B-BF16", "benchmark": "gpqa_diamond", "value": 71.1, "source_url": "https://huggingface.co/Qwen/Qwen3-235B-A22B", "retrieved_utc": "2026-12-06T00:00:00Z"},
                ]),
                encoding="utf-8",
            )
            baselines = load_cited_baselines(baselines_path)
            serving_summary = {
                "tp_rows": [{"label": "262K Decode (c=8)", "vanilla": 168.3, "agx": 625.4, "agx_text": "625.4 tok/s"}],
                "lat_rows": [{"label": "W4 Goodput Latency", "vanilla_status": "SATURATED / OOM", "agx": 1200.0, "agx_text": "1,200 ms"}],
            }
            out_dir = td_p / "assets"
            written = generate_charts([manifest], baselines, out_dir, serving_metrics=serving_summary)
            self.assertEqual(len(written), 3)
            serving_svg = (out_dir / "serving_throughput_latency.svg").read_text(encoding="utf-8")
            self.assertIn("Upstream Vanilla (58ee32277)", serving_svg)
            self.assertIn("SATURATED / OOM", serving_svg)
            self.assertNotIn("GPQA-198 Full Eval Wall", serving_svg)

    def test_v2_4way_charts_dynamic_axis_na_markers_and_fail_closed_png(self) -> None:
        sources_v2 = load_sources_v2(_REPO_ROOT / "docs" / "results" / "2026-12-08" / "sources.json")
        manifests = [
            build_v2_manifest(
                benchmark="aime2025", arm_key="vanilla_iq3s", engine_git_sha="58ee32277", recipe_sha256="r1",
                gateway_url="https://gw/v1", n=30, score=86.7, raw_output_sha256="s1", mcnemar_exact_p=1.0, bh_fdr_q=1.0,
            ),
            build_v2_manifest(
                benchmark="aime2025", arm_key="agx_iq3s", engine_git_sha="b97299e7", recipe_sha256="r2",
                gateway_url="https://gw/v1", n=30, score=90.0, raw_output_sha256="s2", mcnemar_exact_p=1.0, bh_fdr_q=1.0,
            ),
            build_v2_manifest(
                benchmark="hle", arm_key="vanilla_iq3s", engine_git_sha="58ee32277", recipe_sha256="r1",
                gateway_url="https://gw/v1", n=100, score=28.0, raw_output_sha256="s3",
            ),
            build_v2_manifest(
                benchmark="hle", arm_key="agx_iq3s", engine_git_sha="b97299e7", recipe_sha256="r2",
                gateway_url="https://gw/v1", n=100, score=30.0, raw_output_sha256="s4",
            ),
        ]
        serving_summary = {
            "tp_rows": [{"label": "BaseClone 4-way 100K", "vanilla_status": "SATURATED / OOM", "agx": 100.0, "agx_text": "8.30x fan-out"}],
            "lat_rows": [{"label": "burst65 Warm TTFT p95", "vanilla": 7488.0, "agx": 575.0, "vanilla_text": "7,488 ms", "agx_text": "575 ms"}],
        }
        frontier_summary = [
            {"domain": "AA-5/6", "label": "GPQA-Diamond (3-ep)", "score": 91.08, "wilson_95_ci": [88.5, 93.1], "detail": "594 samples"},
            {"domain": "Sanitizers", "label": "compute-sanitizer 4-tool", "score": 100.0, "detail": "28/28 PASS"},
        ]
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "assets"
            written = generate_charts(
                manifests, [], out_dir,
                serving_metrics=serving_summary,
                sources_v2=sources_v2,
                frontier_summary=frontier_summary,
            )
            names = {p.name for p in written}
            self.assertEqual(names, {
                "serving_speed_tiers_vanilla_vs_agx.svg",
                "4way_quality_bf16_iq3s_vanilla_agx.svg",
                "frontier_eval_scorecard_2026_12_08.svg",
            })
            q_svg = (out_dir / "4way_quality_bf16_iq3s_vanilla_agx.svg").read_text(encoding="utf-8")
            self.assertIn("N/A", q_svg)
            self.assertIn("Dynamic 10&#8211;100% axis", q_svg)
            f_svg = (out_dir / "frontier_eval_scorecard_2026_12_08.svg").read_text(encoding="utf-8")
            self.assertIn("28/28 PASS", f_svg)

            with patch("benchmarks.eval_harness.publish_scorecard.shutil.which", return_value=None), \
                 patch("benchmarks.eval_harness.publish_scorecard.Path.is_file", autospec=True, side_effect=lambda self: str(self).endswith(".svg")), \
                 patch("benchmarks.eval_harness.publish_scorecard.importlib.import_module", side_effect=ImportError("no cairosvg")):
                with self.assertRaisesRegex(RuntimeError, "No deterministic SVG->PNG rasterizer"):
                    generate_charts(manifests, [], out_dir, sources_v2=sources_v2, emit_png=True)


if __name__ == "__main__":
    unittest.main()
