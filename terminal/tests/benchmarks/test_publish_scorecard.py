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
    CANONICAL_WIDTH,
    SCHEMA_VERSION,
    SCHEMA_VERSION_V2,
    _parse_svg_dimensions,
    build_v2_manifest,
    extract_eval_manifest,
    generate_charts,
    load_cited_baselines,
    load_sources_v2,
    rasterize_svg_to_png,
    render_frontier_capability_bento_html,
    render_quality_anchor_and_paired_forest_html,
    render_serving_goodput_and_footprint_html,
    render_serving_prefill_and_latency_html,
    render_welcome_highlights_banner_html,
    wilson_95_ci,
    write_provenance_manifests,
)
from benchmarks.eval_harness.showcase_charts import generate_showcase_charts  # noqa: E402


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

    def test_svg_width_capped_at_canonical_1200_and_exact_dimensions_passed_to_rasterizer(self) -> None:
        res_dir = _REPO_ROOT / "docs" / "results" / "2026-12-08"
        manifests = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((res_dir / "manifests").glob("*.json"))]
        sources_v2 = load_sources_v2(res_dir / "sources.json")
        serving = json.loads((res_dir / "serving_summary.json").read_text(encoding="utf-8"))
        frontier = json.loads((res_dir / "frontier_summary.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "assets"
            written = generate_charts(
                manifests, [], out_dir,
                serving_metrics=serving,
                sources_v2=sources_v2,
                frontier_summary=frontier["rows"],
            )
            for svg_p in written:
                w, h = _parse_svg_dimensions(svg_p)
                self.assertLessEqual(w, CANONICAL_WIDTH, f"{svg_p.name} exceeded {CANONICAL_WIDTH}px: {w}")
                self.assertGreater(h, 200)

            svg_sample = out_dir / "4way_quality_bf16_iq3s_vanilla_agx.svg"
            w, h = _parse_svg_dimensions(svg_sample)
            png_out = out_dir / "4way.png"
            captured_cmds: list[list[str]] = []

            def _fake_run(cmd: list[str], **kwargs: object) -> None:
                captured_cmds.append(list(cmd))

            with patch("benchmarks.eval_harness.publish_scorecard.shutil.which", side_effect=lambda b: "/usr/bin/chrome" if b == "chrome" else None), \
                 patch("benchmarks.eval_harness.publish_scorecard.Path.is_file", return_value=True), \
                 patch("benchmarks.eval_harness.publish_scorecard.subprocess.run", side_effect=_fake_run), \
                 patch("benchmarks.eval_harness.publish_scorecard.importlib.import_module", side_effect=ImportError("no cairosvg")):
                rasterize_svg_to_png(svg_sample, png_out, scale=2)

            self.assertEqual(len(captured_cmds), 1)
            self.assertIn(f"--window-size={w},{h}", captured_cmds[0])
            self.assertIn("--force-device-scale-factor=2", captured_cmds[0])
            self.assertNotIn("--window-size=1280,720", captured_cmds[0])

    def test_2026_showcase_bento_dark_and_light_renderers(self) -> None:
        res_dir = _REPO_ROOT / "docs" / "results" / "2026-12-08"
        manifests = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((res_dir / "manifests").glob("*.json"))]
        sources_v2 = load_sources_v2(res_dir / "sources.json")
        serving = json.loads((res_dir / "serving_summary.json").read_text(encoding="utf-8"))
        frontier = json.loads((res_dir / "frontier_summary.json").read_text(encoding="utf-8"))

        for theme in ("dark", "light"):
            bg_hex = "#060B14" if theme == "dark" else "#FFFFFF"

            h1, w1, _ = render_serving_prefill_and_latency_html(serving, theme=theme)
            self.assertLessEqual(w1, CANONICAL_WIDTH)
            self.assertIn(bg_hex, h1)
            for rung in ("4K", "16K", "65K", "131K", "262K", "320K"):
                self.assertIn(f">{rung}<", h1)
            self.assertIn("18,252", h1)
            self.assertIn("+1.40%", h1)
            self.assertIn("9.78", h1)
            self.assertIn("1,040", h1)

            h2, w2, _ = render_serving_goodput_and_footprint_html(serving, theme=theme)
            self.assertLessEqual(w2, CANONICAL_WIDTH)
            self.assertIn(bg_hex, h2)
            self.assertIn("0.0033 QPS (1% SLO)", h2)
            self.assertNotIn("0.0033 QPS (100% SLO)", h2)
            self.assertIn("0.422 QPS", h2)
            self.assertIn("14.53 GiB", h2)
            self.assertIn("49.10 GiB", h2)
            self.assertIn("J = 0.996", h2)
            self.assertIn("11/11 PASS", h2)
            self.assertNotIn("TIMEOUT_SATURATED", h2)
            self.assertNotIn("SLO_SATURATED", h2)

            h3, w3, _ = render_quality_anchor_and_paired_forest_html(manifests, sources_v2, frontier_summary=frontier, theme=theme)
            self.assertLessEqual(w3, CANONICAL_WIDTH)
            self.assertIn(bg_hex, h3)
            self.assertNotIn(">N/A<", h3)
            self.assertIn("GPQA-Diamond", h3)
            self.assertIn("AIME 2025", h3)
            self.assertIn("LiveCodeBench", h3)
            self.assertIn("POOLED (9 Paired Suites)", h3)
            self.assertIn("90.17%", h3)
            self.assertIn("91.21%", h3)
            self.assertIn("0/9 BH-FDR reg.", h3)
            self.assertIn("120/200 = 60.0%", h3)
            self.assertNotIn("60/60 at 60.0%", h3)
            self.assertIn("-1.33 pp", h3)
            self.assertIn("+0.62 pp", h3)
            self.assertIn("+0.51 pp", h3)

            h4, w4, _ = render_frontier_capability_bento_html(frontier, manifests, theme=theme)
            self.assertLessEqual(w4, CANONICAL_WIDTH)
            self.assertIn(bg_hex, h4)
            for axis in ("Reasoning", "Vision", "Agentic", "Long-Context", "Code Exec"):
                self.assertIn(axis, h4)
            self.assertIn("Vision-5", h4)
            self.assertIn("Agentic &amp; Judge", h4)
            self.assertIn("Long-Context", h4)
            self.assertIn("Code Execution", h4)
            self.assertIn("28/28 &amp; 68/68 PASS", h4)
            self.assertIn("sm_89 spills: 0", h4)
            self.assertIn("HLE: HF-Gated (disclosed)", h4)
            self.assertIn("MM-NIAH (80 imgs)", h4)
            self.assertNotIn("MM-NIAH (80/80)", h4)
            self.assertIn("6 Suites (incl. HumanEval/C++)", h4)
            self.assertIn("5 standalone", h4)
            self.assertIn("88.4%", h4)

            hw, ww, hh = render_welcome_highlights_banner_html(serving, frontier, theme=theme)
            self.assertEqual((ww, hh), (CANONICAL_WIDTH, 600))
            self.assertIn(bg_hex, hw)
            if theme == "light":
                self.assertIn("#F8FAFC", hw)
            self.assertIn("ADA LOVELACE", hw)
            self.assertIn("Strata<span class=\"hero-agx-grad\">-AGX</span>", hw)
            self.assertIn("High-throughput multi-GPU inference engineered for Ada Lovelace", hw)
            for pill in (
                "CUDA 12.4 sm_89",
                "FP8 Tensor Cores",
                "72 MiB L2 Pin",
                "Zero-Radix NVMe",
                "68/68 Sanitizer",
            ):
                self.assertIn(pill, hw)
            for token in (
                "Qwen3.8-Flash-Next IQ3_S",
                "KL = 0.0012",
                "0 XIDS",
                "COLD PREFILL (131K)",
                "18,252",
                "6.48",
                "OFF-BOX W1 GOODPUT",
                "113.5",
                "-99.2% TTFT p95",
                "-94.5% ITL p95",
                "IDLE HOST RAM",
                "14.53",
                "-70.4% vs 49.10 GiB",
                "VmSwap=0",
                "PAIRED PARITY (n=1,160)",
                "91.21%",
                "vs 90.17% Vanilla",
                "0/9 reg.",
                "BaseClone 4&times;100K Fan-Out",
                "960.8 ms (8.30&times;)",
                "AIPerf W1 ITL p95",
                "9.78 ms (-94.5% vs 178.9 ms)",
                "Session Lease",
                "O_DIRECT",
            ):
                self.assertIn(token, hw)
            for forbidden in ("GSQ-RCO", "TIMEOUT_SATURATED", "SLO_SATURATED", ">N/A<"):
                self.assertNotIn(forbidden, hw)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "showcase_html"
            written = generate_showcase_charts(
                manifests,
                out_dir,
                serving_metrics=serving,
                sources_v2=sources_v2,
                frontier_summary=frontier,
                themes=("dark", "light"),
                emit_png=False,
                emit_html=True,
            )
            names = {p.name for p in written}
            self.assertIn("strata_agx_welcome_highlights_dark.html", names)
            self.assertIn("strata_agx_welcome_highlights_light.html", names)
            self.assertEqual(len(names), 10)

        import struct

        for th in ("dark", "light"):
            png_path = _REPO_ROOT / "docs" / "assets" / f"strata_agx_welcome_highlights_{th}.png"
            self.assertTrue(png_path.is_file(), f"Missing rendered welcome banner: {png_path}")
            raw = png_path.read_bytes()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", raw[16:24]), (2400, 1200))

    def test_phase5_dual_model_qwen4_showcase_renderers_and_pngs(self) -> None:
        res08 = _REPO_ROOT / "docs" / "results" / "2026-12-08"
        q4_path = _REPO_ROOT / "docs" / "results" / "2026-12-13" / "qwen4_summary.json"
        manifests = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((res08 / "manifests").glob("*.json"))]
        sources_v2 = load_sources_v2(res08 / "sources.json")
        serving = json.loads((res08 / "serving_summary.json").read_text(encoding="utf-8"))
        frontier = json.loads((res08 / "frontier_summary.json").read_text(encoding="utf-8"))
        q4 = json.loads(q4_path.read_text(encoding="utf-8"))

        for theme in ("dark", "light"):
            hw, ww, hh = render_welcome_highlights_banner_html(serving, frontier, qwen4_summary=q4, theme=theme)
            self.assertEqual((ww, hh), (CANONICAL_WIDTH, 600))
            for tok in ("3.91", "83.33%", "18,252", "91.21%", "9.18 ms", "36.2K tok/s", "2,340 tok/s"):
                self.assertIn(tok, hw)
            for banned in ("Zero-Radix", "decc11570", "t2_core", "wave2b"):
                self.assertNotIn(banned, hw)
            h1, w1, _ = render_serving_prefill_and_latency_html(serving, qwen4_summary=q4, theme=theme)
            self.assertEqual(w1, CANONICAL_WIDTH)
            self.assertIn(".legend-dot {", h1)
            self.assertIn("266.0 tok/s", h1)
            self.assertIn("3.91&times; vs Safe", h1)
            self.assertIn("9.18 ms", h1)
            self.assertIn("Vanilla 16.5K", h1)
            h2, w2, _ = render_serving_goodput_and_footprint_html(serving, qwen4_summary=q4, theme=theme)
            self.assertEqual(w2, CANONICAL_WIDTH)
            self.assertIn(".legend-dot {", h2)
            self.assertIn("2.456", h2)
            self.assertIn("320K Warm Session", h2)
            self.assertIn("131K Document", h2)
            self.assertIn("Mixed-Load Fairness (Qwen3.8)", h2)
            self.assertIn("Mixed-Load Fairness (Qwen4)", h2)
            self.assertIn("Qwen4 Idle RAM", h2)
            self.assertIn("14.53 vs 49.10 GiB", h2)
            self.assertNotIn("decc11570", h2)
            h3, w3, _ = render_quality_anchor_and_paired_forest_html(manifests, sources_v2, frontier_summary=frontier, qwen4_summary=q4, theme=theme)
            self.assertEqual(w3, CANONICAL_WIDTH)
            self.assertIn(".legend-dot {", h3)
            self.assertIn("87.5%", h3)
            self.assertIn("86.5%", h3)
            self.assertIn("79.3%", h3)
            self.assertIn("82.8%", h3)
            self.assertIn("81.3%", h3)
            self.assertIn("40&ndash;100% Zoomed Axis", h3)
            self.assertNotIn(">N/A<", h3)
            self.assertNotIn("t2_core", h3)
            h4, w4, _ = render_frontier_capability_bento_html(frontier, manifests, qwen4_summary=q4, theme=theme)
            self.assertEqual(w4, CANONICAL_WIDTH)
            self.assertIn(".legend-dot {", h4)
            self.assertIn("83.33%", h4)
            self.assertIn("83.97%", h4)
            self.assertIn("78.92%", h4)
            self.assertIn("LongBench v2", h4)
            self.assertIn("AgentDojo", h4)
            self.assertIn("6 code-exec suites", h4)
            self.assertIn("Matched BBH (n=500, T=0)", h4)
            self.assertNotIn("Zero-Radix", h4)

        import struct

        stems = (
            "strata_agx_welcome_highlights",
            "serving_prefill_and_latency",
            "serving_goodput_and_footprint",
            "quality_anchor_and_paired_forest",
            "frontier_capability_bento",
        )
        for stem in stems:
            for th in ("dark", "light"):
                png_path = _REPO_ROOT / "docs" / "assets" / f"{stem}_{th}.png"
                self.assertTrue(png_path.is_file(), f"Missing PNG: {png_path}")
                raw = png_path.read_bytes()
                self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
                w, h = struct.unpack(">II", raw[16:24])
                self.assertEqual(w, 2400, f"{png_path.name} width={w} != 2400")
                self.assertGreaterEqual(h, 1200)


if __name__ == "__main__":
    unittest.main()
