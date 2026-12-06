#!/usr/bin/env python3
"""Unit tests for publish_scorecard.py provenance extraction, citation validation, and SVG charts."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

_TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_DIR))

from benchmarks.eval_harness.publish_scorecard import (  # noqa: E402
    SCHEMA_VERSION,
    extract_eval_manifest,
    generate_charts,
    load_cited_baselines,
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

    def test_generate_charts_produces_nonempty_svgs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            eval_path = td_p / "gpqa.eval"
            _write_synthetic_eval(eval_path)
            manifest = extract_eval_manifest(eval_path)
            manifest["total_samples"] = 594  # 198 * 3 epochs as Inspect AI reports
            baselines_path = td_p / "baselines.json"
            baselines_path.write_text(
                json.dumps([
                    {"model": "Qwen3-235B-BF16", "benchmark": "gpqa_diamond", "value": 71.1, "source_url": "https://huggingface.co/Qwen/Qwen3-235B-A22B", "retrieved_utc": "2026-12-06T00:00:00Z"},
                    {"model": "Qwen3-235B-BF16", "benchmark": "livecodebench_v6", "value": 91.9, "source_url": "https://huggingface.co/Qwen/Qwen3-235B-A22B", "retrieved_utc": "2026-12-06T00:00:00Z"},
                ]),
                encoding="utf-8",
            )
            baselines = load_cited_baselines(baselines_path)
            out_dir = td_p / "assets"
            written = generate_charts([manifest], baselines, out_dir)

            expected_svgs = (
                "3way_parity_vanilla_vs_agx_vs_native.svg",
                "inspect_evals_3epoch_scorecard.svg",
                "serving_throughput_latency.svg",
            )
            for name in expected_svgs:
                svg_file = out_dir / name
                self.assertIn(svg_file, written)
                text = svg_file.read_text(encoding="utf-8")
                self.assertGreater(len(text), 200)
                self.assertIn("<svg", text)
                self.assertIn("</svg>", text)

            parity_svg = (out_dir / "3way_parity_vanilla_vs_agx_vs_native.svg").read_text(encoding="utf-8")
            self.assertNotIn("livecodebench_v6", parity_svg)
            self.assertNotIn('height="0.0"', parity_svg)

            scorecard_svg = (out_dir / "inspect_evals_3epoch_scorecard.svg").read_text(encoding="utf-8")
            self.assertIn("198×3 = 594", scorecard_svg)
            self.assertNotIn("594×3", scorecard_svg)

            serving_svg = (out_dir / "serving_throughput_latency.svg").read_text(encoding="utf-8")
            self.assertIn("Upstream Vanilla (58ee32277)", serving_svg)
            self.assertIn("GPQA-198 Full Eval Wall", serving_svg)


if __name__ == "__main__":
    unittest.main()
