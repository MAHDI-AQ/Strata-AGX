#!/usr/bin/env python3
"""Unit tests for publish_scorecard.py provenance extraction, citation validation, SVG charts, and editorial showcase charts."""
from __future__ import annotations

import hashlib
import json
import struct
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
    render_serving_decode_and_footprint_html,
    render_serving_prefill_and_bursts_html,
    render_verified_quality_and_capability_html,
    validate_no_banned_strings,
    wilson_95_ci,
    write_provenance_manifests,
)
from benchmarks.eval_harness.render_social_preview import (  # noqa: E402
    SOCIAL_HEIGHT,
    SOCIAL_WIDTH,
    main as render_social_preview_main,
    rasterize_social_preview_png,
    render_social_preview_html,
    verify_png_dimensions,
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
        ]
        serving_summary = {
            "tp_rows": [{"label": "Shared Prefix 4x100K", "vanilla_status": "SATURATED / OOM", "agx": 100.0, "agx_text": "8.30x fan-out"}],
            "lat_rows": [{"label": "Warm TTFT p95", "vanilla": 7488.0, "agx": 575.0, "vanilla_text": "7,488 ms", "agx_text": "575 ms"}],
        }
        frontier_summary = [
            {"domain": "Reasoning", "label": "GPQA-Diamond (3-ep)", "score": 91.08, "wilson_95_ci": [88.5, 93.1], "detail": "594 samples"},
        ]
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "assets"
            written = generate_charts(
                manifests, [], out_dir,
                serving_metrics=serving_summary,
                sources_v2=sources_v2,
                frontier_summary=frontier_summary,
            )
            self.assertEqual(len(written), 3)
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

            svg_sample = written[0]
            w, h = _parse_svg_dimensions(svg_sample)
            png_out = out_dir / "sample.png"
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

    def test_banned_string_gate_rejects_internal_jargon_and_paths(self) -> None:
        for bad in (
            "<p>Source: docs/results/2026-12-17/summary.json</p>",
            "<p>Achieved 2.4 QPS under W1 SLO</p>",
            "<p>Zero Radix BaseClone AIPerf</p>",
            "<p>On-Box vs Off-Box Safe Vanilla</p>",
            "<p>TB2 Common 10 t2_core xhigh ISTA</p>",
            "<p>64 GIB RAM v0.2.29</p>",
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject banned string: {bad}"):
                validate_no_banned_strings(bad)
        validate_no_banned_strings("<p>Qwen4-35B-A3B achieves 44.55K tok/s with 2,478 MiB free VRAM and 35.5 GiB RAM.</p>")

    def test_editorial_3figure_showcase_renderers_and_6_pngs(self) -> None:
        res08 = _REPO_ROOT / "docs" / "results" / "2026-12-08"
        w3_path = _REPO_ROOT / "docs" / "results" / "2026-12-17" / "wave3_summary.json"
        self.assertTrue(w3_path.is_file(), f"Missing wave3 summary JSON: {w3_path}")
        serving = json.loads((res08 / "serving_summary.json").read_text(encoding="utf-8"))
        frontier = json.loads((res08 / "frontier_summary.json").read_text(encoding="utf-8"))
        w3 = json.loads(w3_path.read_text(encoding="utf-8"))

        for theme in ("dark", "light"):
            bg_hex = "#0F141A" if theme == "dark" else "#FAFBFD"
            h1, w1, _ = render_serving_prefill_and_bursts_html(w3, serving, theme=theme)
            self.assertEqual(w1, CANONICAL_WIDTH)
            self.assertIn(bg_hex, h1)
            self.assertIn("Cold Prompt Processing Curve (4K", h1)
            self.assertIn("16-Agent Shared Prefix", h1)
            self.assertIn("5.86 ms (8.3×)", h1)
            self.assertIn(">131K<", h1)

            h2, w2, _ = render_serving_decode_and_footprint_html(w3, serving, theme=theme)
            self.assertEqual(w2, CANONICAL_WIDTH)
            self.assertIn(bg_hex, h2)
            self.assertIn("Minimum Free VRAM Across 4 GPUs", h2)
            self.assertIn("600 MiB floor", h2)
            self.assertIn("132 MiB (Fail)", h2)
            self.assertIn("14.5 GiB (-70.4%)", h2)
            self.assertIn("82.8 s (-23.3%)", h2)
            self.assertIn("40.3 s (-52.5%)", h2)

            h3, w3_px, _ = render_verified_quality_and_capability_html(w3, frontier, theme=theme)
            self.assertEqual(w3_px, CANONICAL_WIDTH)
            self.assertIn(bg_hex, h3)
            self.assertIn("5,511 scored", h3)
            self.assertIn("Accuracy Delta: Strata-AGX", h3)
            self.assertIn("0 sanitizer faults", h3)
            self.assertNotIn("68/68", h3)
            self.assertNotIn("BH-FDR REG.", h3)
            for domain_hdr in (
                "Reasoning &amp; Knowledge (6)",
                "Coding (6)",
                "Agentic &amp; Safety (6)",
                "Multimodal / Vision (5)",
                "Long Context (4)",
            ):
                self.assertIn(domain_hdr, h3)
            self.assertIn("KL = 0.0", h3)
            self.assertIn("-4.00 pp", h3)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "showcase_html"
            written = generate_showcase_charts(
                [],
                out_dir,
                serving_metrics=serving,
                frontier_summary=frontier,
                wave3_summary=w3,
                themes=("dark", "light"),
                emit_png=False,
                emit_html=True,
            )
            names = {p.name for p in written}
            self.assertEqual(
                names,
                {
                    "serving_prefill_and_bursts_dark.html",
                    "serving_prefill_and_bursts_light.html",
                    "serving_decode_and_footprint_dark.html",
                    "serving_decode_and_footprint_light.html",
                    "verified_quality_and_capability_dark.html",
                    "verified_quality_and_capability_light.html",
                },
            )

        stems = [
            "fig1_ada_serving_scaling",
            "fig2_multi_agent_stability_and_latency",
            "fig3_ampere_workstation",
            "fig4_quality_pareto_and_honesty",
            "fig5_reasoning_failure_tax_and_energy",
            "fig6_terminal_bench_trajectories",
            "fig7_qwen4_vs_qwen38_head_to_head",
            "fig8_engine_pipeline_architecture",
            "fig9_local_vs_2026_western_frontier",
            "fig11_tokens_to_answer_pareto",
        ]
        has_fig10 = (_REPO_ROOT / "docs" / "results" / "2026-12-22" / "community_scaling_summary.json").is_file()
        if has_fig10:
            stems.append("fig10_community_gpu_scaling")
        has_fig12 = (_REPO_ROOT / "docs" / "results" / "2026-12-22" / "frontier_teamwork_summary.json").is_file()
        if has_fig12:
            stems.append("fig12_frontier_teamwork_scaling")
        expected_asset_count = 1 + 2 * len(stems)
        manifest_path = _REPO_ROOT / "docs" / "assets" / "showcase_manifest.json"
        self.assertTrue(manifest_path.is_file(), f"Missing showcase manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertTrue(manifest.get("all_verified"), "showcase_manifest.json all_verified must be True")
        self.assertEqual(manifest.get("asset_count"), expected_asset_count)
        manifest_by_name = {item["filename"]: item for item in manifest.get("assets", [])}
        for stem in stems:
            for th in ("dark", "light"):
                png_path = _REPO_ROOT / "docs" / "assets" / f"{stem}_{th}.png"
                self.assertTrue(png_path.is_file(), f"Missing rendered showcase PNG: {png_path}")
                raw = png_path.read_bytes()
                self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
                w, h = struct.unpack(">II", raw[16:24])
                self.assertEqual(w, 2400, f"{png_path.name} width={w} != 2400")
                self.assertGreaterEqual(h, 900)
                entry = manifest_by_name.get(png_path.name)
                self.assertIsNotNone(entry, f"Missing manifest entry for {png_path.name}")
                self.assertEqual((w, h), (entry["pixel_width"], entry["pixel_height"]))

        # Ensure redundant welcome banners and 3 orphaned legacy SVGs stay deleted
        for removed in (
            "strata_agx_welcome_highlights_dark.png",
            "strata_agx_welcome_highlights_light.png",
            "4way_quality_bf16_iq3s_vanilla_agx.svg",
            "frontier_eval_scorecard_2026_12_08.svg",
            "serving_speed_tiers_vanilla_vs_agx.svg",
        ):
            self.assertFalse((_REPO_ROOT / "docs" / "assets" / removed).exists(), f"Removed asset still present: {removed}")

    def test_render_social_preview_html_only_and_cli_contract(self) -> None:
        summary_path = _REPO_ROOT / "docs" / "results" / "2026-12-17" / "wave3_summary.json"
        self.assertTrue(summary_path.is_file(), f"Missing summary JSON: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as td:
            html_out = Path(td) / "social_preview.html"
            rc = render_social_preview_main(
                [
                    "--summary",
                    str(summary_path),
                    "--html-only",
                    "--html-out",
                    str(html_out),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(html_out.is_file())
            html_doc = html_out.read_text(encoding="utf-8")

        # Structure and flat 0-degree billboard guarantees
        self.assertIn("<!DOCTYPE html>", html_doc)
        self.assertIn(f"width: {SOCIAL_WIDTH}px;", html_doc)
        self.assertIn(f"height: {SOCIAL_HEIGHT}px;", html_doc)
        self.assertNotIn("rotate(", html_doc)
        self.assertNotIn("perspective(", html_doc)

        # Verified metrics derived from wave3_summary.json (legacy schema still supported)
        for expected in (
            "MULTI-GPU LLM INFERENCE ENGINE",
            "Strata-",
            "AGX",
            "4× RTX 4090 &amp; 2× RTX 3090 · Qwen4",
            "131K COLD PREFILL",
            "45.4K",
            "2.24×",
            "vs 20.3K Vanilla · 3.79 s TTFT",
            "16-AGENT SHARED PREFIX",
            "11.7×",
            "1.43 s",
            "52.4K eff tok/s · 2.17× cold bursts",
            "16-AGENT DECODE",
            "2,550",
            "1.84×",
            "2.71× at 128 tok · 8.3 ms ITL",
            "VERIFIED PARITY",
            "KL = 0.0",
            "9/9 Needle",
            "Coding 80.5% · LiveBench 87% · MRCR 86.5%",
        ):
            self.assertIn(expected, html_doc, f"Missing expected social preview content: {expected}")

        # Verify current dual-rig 2026-12-21 summary contract as well
        dual_rig_path = _REPO_ROOT / "docs" / "results" / "2026-12-21" / "dual_rig_showcase_summary.json"
        self.assertTrue(dual_rig_path.is_file(), f"Missing dual-rig summary JSON: {dual_rig_path}")
        dual_html = render_social_preview_html(json.loads(dual_rig_path.read_text(encoding="utf-8")))
        for expected in ("2,537", "52.4K", "73.3%", "398", "7.1 ms ITL p50"):
            self.assertIn(expected, dual_html, f"Missing expected dual-rig social preview content: {expected}")
        validate_no_banned_strings(dual_html, context="test_social_preview_dual_rig")

        # Zero banned strings or file-path leaks
        validate_no_banned_strings(html_doc, context="test_social_preview")
        lower_doc = html_doc.lower()
        for forbidden in ("docs/results/", ".json", "http://", "localhost"):
            self.assertNotIn(forbidden, lower_doc)

        # Fails closed when a banned string is injected via override
        with self.assertRaises(ValueError):
            render_social_preview_html(summary, subtitle="Internal BaseClone benchmark")

        # Committed social preview PNG matches exact 1280x640 dimensions
        committed_png = _REPO_ROOT / "docs" / "assets" / "strata-agx-social-preview.png"
        self.assertTrue(committed_png.is_file(), f"Missing committed social preview PNG: {committed_png}")
        self.assertEqual(verify_png_dimensions(committed_png), (1280, 640))

        # Mocked headless browser invocation verifies isolated profile and 1x 1280x640 flags
        captured_cmds: list[list[str]] = []
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8 + struct.pack(">II", 1280, 640) + b"\x00" * 16

        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "preview.png"

            def _fake_chrome(cmd: list[str], **kwargs: object) -> None:
                captured_cmds.append(list(cmd))
                out_png.write_bytes(fake_png)

            with patch("benchmarks.eval_harness.render_social_preview.subprocess.run", side_effect=_fake_chrome):
                dims = rasterize_social_preview_png(html_doc, out_png, browser="/usr/bin/chrome")

        self.assertEqual(dims, (1280, 640))
        self.assertEqual(len(captured_cmds), 1)
        self.assertIn("--window-size=1280,640", captured_cmds[0])
        self.assertIn("--force-device-scale-factor=1", captured_cmds[0])
        self.assertTrue(any(arg.startswith("--user-data-dir=") for arg in captured_cmds[0]))

    def test_frontier_teamwork_summary_receipt_schema_and_public_boundary(self) -> None:
        ft_path = _REPO_ROOT / "docs" / "results" / "2026-12-22" / "frontier_teamwork_summary.json"
        self.assertTrue(ft_path.is_file(), f"Missing frontier teamwork receipt: {ft_path}")
        raw_text = ft_path.read_text(encoding="utf-8")
        doc = json.loads(raw_text)

        self.assertEqual(doc["schema_version"], "frontier-teamwork-summary/1.0")
        self.assertEqual(doc["suites"]["aime_2026"]["peer_teamwork_3x"]["passed"], 29)
        self.assertEqual(doc["suites"]["aime_2026"]["peer_teamwork_3x"]["peer0_norm"], 25)
        self.assertEqual(doc["suites"]["aime_2026"]["majvote_3x"]["passed"], 26)
        self.assertEqual(doc["suites"]["aime_2026"]["single_1x"]["passed"], 24)
        self.assertEqual(doc["suites"]["aime_2026"]["single_1x"]["norm_passed"], 24)
        self.assertEqual(doc["suites"]["livecodebench_v6"]["single_1x"]["passed"], 101)
        self.assertEqual(doc["suites"]["livecodebench_v6"]["matched_atcoder_60"]["peer_teamwork_3x"]["passed"], 47)
        self.assertAlmostEqual(doc["suites"]["tau2_bench"]["macro_avg_pct"], 76.67, places=2)
        self.assertEqual(doc["suites"]["terminal_bench_2_0"]["single_1x"]["passed"], 17)
        self.assertEqual(doc["suites"]["locodiff"]["single_1x"]["passed"], 24)
        self.assertTrue(doc["suites"]["aider_polyglot_0shot_disclosed_only"]["excluded_from_frontier_charts"])
        self.assertIn("swebench_verified_50", doc)
        self.assertIn("tb2_30_3peer", doc)

        # Strict version-isolation & verified-peer assertions (no TB 2.1 contamination, no composite model slashes)
        refs = doc["matched_2026_references"]
        tb2_models = {e["model"] for e in refs["terminal_bench_2_0"]}
        self.assertNotIn("Gemini 3.5 Flash", tb2_models)
        self.assertIn("Gemini 3.1 Pro", tb2_models)
        self.assertIn("Claude Opus 4.6", tb2_models)
        self.assertIn("Claude Sonnet 4.6", tb2_models)
        tau2_by_model = {e["model"]: e["score_pct"] for e in refs["tau2_bench"]}
        self.assertAlmostEqual(tau2_by_model["Qwen3.5-35B-A3B"], 81.2, places=1)
        self.assertNotIn("GPT-5.5 / 6 Sol", raw_text)

        # Verify every matched 2026 reference carries a real non-placeholder specific HTTPS primary URL
        for bench_key in ("aime_2026", "tau2_bench", "terminal_bench_2_0", "livecodebench_v6"):
            entries = refs[bench_key]
            self.assertGreaterEqual(len(entries), 2)
            for item in entries:
                url = item.get("source_url", "")
                self.assertTrue(url.startswith("https://"), f"Bad URL in {bench_key}: {url}")
                self.assertNotIn("example.com", url)
                self.assertGreater(len(url.split("/", 3)[-1]), 0, f"Bare domain root URL in {bench_key}: {url}")

        # Zero private IPs, host paths, or banned internal jargon (strictly structural regexes, no self-leaking denylists)
        import re as _re
        self.assertIsNone(_re.search(r"\b192\.168\.\d+\.\d+\b", raw_text), "RFC1918 LAN IP leaked in receipt")
        self.assertIsNone(_re.search(r"/home/[a-zA-Z0-9._-]+/", raw_text), "Unix home path leaked in receipt")
        self.assertIsNone(_re.search(r"[A-Za-z]:\\Users\\", raw_text), "Windows user path leaked in receipt")
        self.assertIsNone(_re.search(r"/srv/", raw_text), "Server mount path leaked in receipt")
        validate_no_banned_strings(raw_text.replace("test6.jsonl", "test6"), context="frontier_teamwork_summary.json")


if __name__ == "__main__":
    unittest.main()
