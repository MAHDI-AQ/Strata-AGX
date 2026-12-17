#!/usr/bin/env python3
"""Provenance Manifest Extractor, Cited Baseline Validator, and Scorecard Chart Generator.

Extracts compact (<5 KB) JSON provenance manifests directly from Inspect AI `.eval` zip
archives (`header.json` + SHA-256) without committing multi-MB `.eval` artifacts to git,
validates external baseline citations (both v1 and `agx-cited-sources/v2`), and renders
self-contained SVG scorecard charts as the single source of visual truth (with optional
deterministic SVG->PNG rasterization via `resvg`, `cairosvg`, or headless Edge).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import importlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

try:
    from benchmarks.eval_harness.showcase_charts import (
        CANONICAL_WIDTH,
        THEMES as SHOWCASE_THEMES,
        generate_showcase_charts,
        rasterize_html_to_png,
        render_serving_decode_and_footprint_html,
        render_serving_prefill_and_bursts_html,
        render_verified_quality_and_capability_html,
        validate_no_banned_strings,
    )
except ImportError:
    from showcase_charts import (  # type: ignore[no-redef]
        CANONICAL_WIDTH,
        THEMES as SHOWCASE_THEMES,
        generate_showcase_charts,
        rasterize_html_to_png,
        render_serving_decode_and_footprint_html,
        render_serving_prefill_and_bursts_html,
        render_verified_quality_and_capability_html,
        validate_no_banned_strings,
    )

SCHEMA_VERSION = "agx-provenance-manifest/v1"
SCHEMA_VERSION_V2 = "agx-provenance-manifest/v2"
SOURCES_SCHEMA_V2 = "agx-cited-sources/v2"

FOUR_WAY_ARMS: tuple[str, ...] = ("native_bf16", "ista_iq3s", "vanilla_iq3s", "agx_iq3s")
FOUR_WAY_ARM_META: dict[str, tuple[str, str]] = {
    "native_bf16": ("#f59e0b", "Native BF16"),
    "ista_iq3s": ("#a78bfa", "ISTA-DASLab IQ3_S"),
    "vanilla_iq3s": ("#64748b", "Vanilla Strata 58ee32277 (IQ3_S)"),
    "agx_iq3s": ("#0ab887", "Strata-AGX (IQ3_S)"),
}

_BANNED_URL_FRAGMENTS = (
    "example.com",
    "example.org",
    "example.net",
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "placeholder",
    "grounding-api-redirect",
    "bit.ly",
    "tinyurl.com",
    "t.co/",
)

_DISPLAY_NAMES: dict[str, str] = {
    "aime2025": "AIME 2025",
    "arc_challenge": "ARC-Challenge",
    "arc_c": "ARC-C",
    "gsm8k": "GSM8K",
    "mbpp": "MBPP",
    "humaneval": "HumanEval",
    "gpqa_diamond": "GPQA-Diamond",
    "livecodebench_v6": "LiveCodeBench v6",
    "ifbench": "IFBench",
    "ifeval": "IFEval",
    "hle": "HLE",
    "bbh": "BBH",
    "mmlu_pro": "MMLU-Pro",
    "math_500": "MATH-500",
    "bfcl": "BFCL",
    "bfcl_multiturn": "BFCL MultiTurn",
    "tau2_bench": "tau2-bench",
    "longbench_v2": "LongBench v2",
    "graphwalks": "GraphWalks",
    "ruler": "RULER",
    "multipl_e": "MultiPL-E (C++)",
    "aider": "Aider",
    "terminal_bench_2": "Terminal-Bench 2.0",
    "agentdojo": "AgentDojo",
    "babilong": "BABILong",
    "mm_niah": "MM-NIAH",
    "mathvista": "MathVista",
    "cruxeval": "CRUXEval",
    "bigobench": "BigOBench",
    "vision_5": "Vision-5 Composite",
}

_PAIRED_META: dict[str, str] = {
    "aime2025": "n=30 · p=1.00",
    "humaneval": "n=164 · p=0.38",
    "gpqa_diamond": "n=198 · p=0.77, 23% faster",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def wilson_95_ci(successes: float, n: int) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval in percentage points [0.0, 100.0]."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = max(0.0, min(1.0, float(successes) / float(n)))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    low = max(0.0, (center - half) * 100.0)
    high = min(100.0, (center + half) * 100.0)
    return (round(low, 2), round(high, 2))


def _short_task_name(task: str) -> str:
    clean = str(task or "unknown").split("/")[-1].lower().replace("-", "_")
    return clean.replace("inspect_evals_", "")


def _primary_score(manifest: Mapping[str, Any]) -> tuple[float, float]:
    if manifest.get("score") is not None and not manifest.get("scores"):
        val = float(manifest["score"])
        if val <= 1.0:
            val *= 100.0
        ci = manifest.get("wilson_95_ci")
        err = 0.0
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            err = max(0.0, (float(ci[1]) - float(ci[0])) / 2.0)
        return val, err
    scores = manifest.get("scores") or []
    if not scores:
        return 0.0, 0.0
    s0 = scores[0]
    acc = float(s0.get("accuracy") or 0.0)
    err = float(s0.get("stderr") or 0.0)
    if acc <= 1.0:
        acc *= 100.0
        err *= 100.0
    return acc, err


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def extract_eval_manifest(eval_path: Path, *, command: str = "") -> dict[str, Any]:
    """Read `header.json` inside an Inspect AI `.eval` zip and emit a <5 KB provenance manifest."""
    if not eval_path.is_file():
        raise FileNotFoundError(f"Eval archive not found: {eval_path}")
    eval_sha256 = _sha256_file(eval_path)
    with zipfile.ZipFile(eval_path, "r") as zf:
        if "header.json" not in zf.namelist():
            raise ValueError(f"Missing header.json inside Inspect eval archive: {eval_path}")
        header = json.loads(zf.read("header.json").decode("utf-8"))

    eval_meta = header.get("eval") or {}
    cfg_raw = eval_meta.get("config") or {}
    results = header.get("results") or {}
    stats = header.get("stats") or {}

    scores_out: list[dict[str, Any]] = []
    for s in results.get("scores") or ():
        metrics = s.get("metrics") or {}
        acc_val = None
        stderr_val = None
        for m_name, m_obj in metrics.items():
            if not isinstance(m_obj, Mapping):
                continue
            lname = str(m_name).lower()
            if lname in ("accuracy", "mean", "pass@1", "score") or (acc_val is None and "stderr" not in lname):
                if "value" in m_obj and m_obj["value"] is not None:
                    acc_val = float(m_obj["value"])
            if "stderr" in lname and "value" in m_obj and m_obj["value"] is not None:
                stderr_val = float(m_obj["value"])
        scores_out.append({
            "name": str(s.get("name") or s.get("scorer") or "score"),
            "accuracy": acc_val,
            "stderr": stderr_val,
            "scored_samples": int(s.get("scored_samples") or results.get("completed_samples") or 0),
            "unscored_samples": int(s.get("unscored_samples") or 0),
        })

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "eval_filename": eval_path.name,
        "eval_sha256": eval_sha256,
        "task": str(eval_meta.get("task") or ""),
        "model": str(eval_meta.get("model") or ""),
        "config": {
            "temperature": cfg_raw.get("temperature"),
            "epochs": cfg_raw.get("epochs"),
            "max_connections": cfg_raw.get("max_connections"),
            "limit": cfg_raw.get("limit"),
        },
        "status": str(header.get("status") or ""),
        "total_samples": int(results.get("total_samples") or eval_meta.get("dataset", {}).get("samples") or 0),
        "scores": scores_out,
        "model_usage": stats.get("model_usage") or {},
        "started_at": str(stats.get("started_at") or eval_meta.get("created") or ""),
        "completed_at": str(stats.get("completed_at") or ""),
        "command": str(command or ""),
    }
    encoded = json.dumps(manifest, separators=(",", ":"))
    if len(encoded.encode("utf-8")) >= 5120:
        manifest["model_usage"] = {
            k: {
                mk: mv
                for mk, mv in (v.items() if isinstance(v, Mapping) else ())
                if mk in ("input_tokens", "output_tokens", "total_tokens")
            }
            for k, v in (manifest["model_usage"].items() if isinstance(manifest["model_usage"], Mapping) else ())
        }
    return manifest


def build_v2_manifest(
    *,
    benchmark: str,
    arm_key: str,
    engine_git_sha: str,
    recipe_sha256: str,
    gateway_url: str,
    n: int,
    score: float,
    raw_output_sha256: str,
    mcnemar_exact_p: float | None = None,
    bh_fdr_q: float | None = None,
    epochs: int = 1,
    temperature: float | None = None,
    domain: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Build a compact (<5 KB) `agx-provenance-manifest/v2` provenance manifest."""
    if arm_key not in ("vanilla_iq3s", "agx_iq3s"):
        raise ValueError(f"Measured manifest arm_key must be 'vanilla_iq3s' or 'agx_iq3s', got {arm_key!r}")
    score_pct = float(score) * 100.0 if float(score) <= 1.0 else float(score)
    successes = (score_pct / 100.0) * max(0, int(n))
    ci_low, ci_high = wilson_95_ci(successes, int(n))
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_V2,
        "benchmark": _short_task_name(benchmark),
        "arm_key": arm_key,
        "engine_git_sha": str(engine_git_sha),
        "recipe_sha256": str(recipe_sha256),
        "gateway_url": str(gateway_url),
        "n": int(n),
        "epochs": int(epochs),
        "temperature": temperature,
        "score": round(score_pct, 2),
        "wilson_95_ci": [ci_low, ci_high],
        "mcnemar_exact_p": mcnemar_exact_p,
        "bh_fdr_q": bh_fdr_q,
        "raw_output_sha256": str(raw_output_sha256),
        "domain": domain,
        "notes": notes,
    }
    encoded = json.dumps(manifest, separators=(",", ":"))
    if len(encoded.encode("utf-8")) >= 5120:
        raise ValueError(f"v2 manifest exceeds 5 KB limit ({len(encoded.encode('utf-8'))} bytes)")
    return manifest


def write_provenance_manifests(manifests: Sequence[Mapping[str, Any]], out_dir: Path) -> list[Path]:
    """Write `<benchmark>__<arm_key>.json` manifests (<5 KB each) to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for m in manifests:
        bench = _short_task_name(str(m.get("benchmark") or m.get("task") or "unknown"))
        arm = str(m.get("arm_key") or ("vanilla_iq3s" if "vanilla" in str(m.get("model") or "").lower() else "agx_iq3s"))
        dest = out_dir / f"{bench}__{arm}.json"
        payload = json.dumps(m, indent=2) + "\n"
        if len(payload.encode("utf-8")) >= 5120:
            payload = json.dumps(m, separators=(",", ":")) + "\n"
        if len(payload.encode("utf-8")) >= 5120:
            raise ValueError(f"Manifest {dest.name} exceeds 5 KB ({len(payload.encode('utf-8'))} bytes)")
        dest.write_text(payload, encoding="utf-8")
        written.append(dest)
    return written


def validate_source_url(url: str) -> str:
    """Validate that a cited baseline source URL is a concrete public HTTP(S) URL."""
    clean = (url or "").strip()
    if not clean:
        raise ValueError("Missing source_url in cited baseline")
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid source_url (must be http/https with host): {url!r}")
    lowered = clean.lower()
    for bad in _BANNED_URL_FRAGMENTS:
        if bad in lowered:
            raise ValueError(f"Rejected placeholder/redirect/local source_url ({bad}): {url!r}")
    return clean


def load_sources_v2(sources_path: Path) -> dict[str, Any]:
    """Load and fail-closed validate an `agx-cited-sources/v2` JSON document."""
    if not sources_path.is_file():
        raise FileNotFoundError(f"Cited sources file not found: {sources_path}")
    raw = json.loads(sources_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or raw.get("schema_version") != SOURCES_SCHEMA_V2:
        raise ValueError(f"Expected schema_version={SOURCES_SCHEMA_V2!r} in {sources_path}")

    arms = raw.get("arms")
    if not isinstance(arms, Mapping) or "native_bf16" not in arms or "ista_iq3s" not in arms:
        raise ValueError(f"v2 sources missing required arms ('native_bf16', 'ista_iq3s'): {sources_path}")
    for arm_key in ("native_bf16", "ista_iq3s"):
        arm_obj = arms[arm_key]
        if not isinstance(arm_obj, Mapping):
            raise ValueError(f"Arm {arm_key!r} must be an object")
        validate_source_url(str(arm_obj.get("url") or ""))
        if arm_obj.get("raw_readme_url"):
            validate_source_url(str(arm_obj["raw_readme_url"]))
        if arm_obj.get("tech_report_url"):
            validate_source_url(str(arm_obj["tech_report_url"]))

    benchmarks = raw.get("benchmarks")
    if not isinstance(benchmarks, Mapping) or not benchmarks:
        raise ValueError(f"v2 sources must include non-empty 'benchmarks' mapping: {sources_path}")
    for slug, b_obj in benchmarks.items():
        if not isinstance(b_obj, Mapping):
            raise ValueError(f"Benchmark {slug!r} must be an object")
        for arm_key in ("native_bf16", "ista_iq3s"):
            cell = b_obj.get(arm_key)
            if not isinstance(cell, Mapping):
                raise ValueError(f"Benchmark {slug!r} missing {arm_key!r} object")
            validate_source_url(str(cell.get("source_url") or ""))
            score = cell.get("score")
            if score is not None:
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                    raise ValueError(f"Benchmark {slug!r}.{arm_key} has invalid score: {score!r}")
    return dict(raw)


def load_cited_baselines(sources_path: Path) -> list[dict[str, Any]]:
    """Load and fail-closed validate external baseline citations (supports v1 and v2)."""
    if not sources_path.is_file():
        raise FileNotFoundError(f"Cited baselines file not found: {sources_path}")
    raw = json.loads(sources_path.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and raw.get("schema_version") == SOURCES_SCHEMA_V2:
        v2 = load_sources_v2(sources_path)
        out: list[dict[str, Any]] = []
        for slug, b_obj in v2["benchmarks"].items():
            for arm_key in ("native_bf16", "ista_iq3s"):
                cell = b_obj[arm_key]
                if cell.get("score") is None:
                    continue
                out.append({
                    "model": v2["arms"][arm_key].get("label", arm_key),
                    "arm_key": arm_key,
                    "benchmark": slug,
                    "value": float(cell["score"]),
                    "stderr": 0.0,
                    "source_url": str(cell["source_url"]),
                    "retrieved_utc": str(cell.get("retrieved_at") or v2.get("generated_at") or ""),
                    "notes": str((cell.get("protocol") or {}).get("notes") or ""),
                })
        return out

    entries = raw.get("baselines") if isinstance(raw, Mapping) else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Cited baselines must be a non-empty list: {sources_path}")

    validated: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Baseline entry {idx} must be an object")
        for req in ("model", "benchmark", "source_url", "retrieved_utc"):
            val = entry.get(req)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Baseline entry {idx} missing non-empty {req!r}")
        if entry.get("value") is None or isinstance(entry.get("value"), bool):
            raise ValueError(f"Baseline entry {idx} missing numeric 'value'")
        val_num = float(entry["value"])
        if not math.isfinite(val_num):
            raise ValueError(f"Baseline entry {idx} has non-finite 'value': {entry['value']!r}")
        clean_url = validate_source_url(str(entry["source_url"]))
        validated.append({
            "model": str(entry["model"]).strip(),
            "benchmark": str(entry["benchmark"]).strip(),
            "value": val_num,
            "stderr": float(entry["stderr"]) if entry.get("stderr") is not None else 0.0,
            "source_url": clean_url,
            "retrieved_utc": str(entry["retrieved_utc"]).strip(),
            "notes": str(entry.get("notes") or "").strip(),
        })
    return validated


def _compute_dynamic_y_range(values_and_lows: Sequence[float]) -> tuple[float, float]:
    if not values_and_lows:
        return 0.0, 100.0
    floor_raw = min(values_and_lows) - 8.0
    y_min = max(0.0, math.floor(floor_raw / 10.0) * 10.0)
    if y_min >= 100.0:
        y_min = 90.0
    return y_min, 100.0


def _draw_vertical_whisker(
    lines: list[str], cx: float, val: float, ci_low: float, ci_high: float, top: float, plot_h: float, y_min: float, y_max: float
) -> float:
    span = y_max - y_min
    ey1 = max(top, top + plot_h - ((max(y_min, min(y_max, ci_high)) - y_min) / span) * plot_h)
    ey2 = min(top + plot_h, top + plot_h - ((max(y_min, min(y_max, ci_low)) - y_min) / span) * plot_h)
    lines.append(f'<line x1="{cx:.1f}" y1="{ey1:.1f}" x2="{cx:.1f}" y2="{ey2:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
    lines.append(f'<line x1="{cx - 4:.1f}" y1="{ey1:.1f}" x2="{cx + 4:.1f}" y2="{ey1:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
    lines.append(f'<line x1="{cx - 4:.1f}" y1="{ey2:.1f}" x2="{cx + 4:.1f}" y2="{ey2:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
    return ey1


def _render_4way_quality_svg(
    manifests: Sequence[Mapping[str, Any]],
    sources_v2: Mapping[str, Any],
) -> str:
    """Render canonical 4-way quality SVG (`Native BF16`, `ISTA-DASLab IQ3_S`, `Vanilla`, `Strata-AGX`)."""
    by_bench: dict[str, dict[str, dict[str, Any]]] = {}
    bench_meta: dict[str, str] = {}

    benchmarks_v2 = sources_v2.get("benchmarks") or {}
    for slug, b_obj in benchmarks_v2.items():
        s_slug = _short_task_name(str(slug))
        for arm_key in ("native_bf16", "ista_iq3s"):
            cell = b_obj.get(arm_key) or {}
            sc = cell.get("score")
            if sc is not None:
                sc_val = float(sc) * 100.0 if float(sc) <= 1.0 else float(sc)
                by_bench.setdefault(s_slug, {})[arm_key] = {"val": sc_val, "ci": None}
            else:
                by_bench.setdefault(s_slug, {})[arm_key] = {"val": None, "ci": None}

    for m in manifests:
        if m.get("domain") and m.get("domain") != "Paired-Deterministic":
            continue
        s_slug = _short_task_name(str(m.get("benchmark") or m.get("task") or ""))
        if not s_slug:
            continue
        arm_key = str(m.get("arm_key") or "")
        if arm_key not in ("vanilla_iq3s", "agx_iq3s"):
            model_l = str(m.get("model") or "").lower()
            arm_key = "vanilla_iq3s" if ("vanilla" in model_l or "58ee32277" in model_l) else "agx_iq3s"
        acc, err = _primary_score(m)
        ci = m.get("wilson_95_ci")
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            ci_pair = (float(ci[0]), float(ci[1]))
        elif err > 0.0:
            ci_pair = (max(0.0, acc - err), min(100.0, acc + err))
        else:
            ci_pair = None
        by_bench.setdefault(s_slug, {})[arm_key] = {"val": acc, "ci": ci_pair}
        if m.get("n") and m.get("mcnemar_exact_p") is not None:
            p_str = f"p={float(m['mcnemar_exact_p']):.3f}"
            q_str = f" · q={float(m['bh_fdr_q']):.2f}" if m.get("bh_fdr_q") is not None else ""
            t_str = " (18/60*)" if "TIMEOUT_SATURATED" in str(m.get("notes") or "") else ""
            bench_meta[s_slug] = f"n={int(m['n'])}{t_str} · {p_str}{q_str}"
        elif m.get("n") and s_slug not in bench_meta:
            bench_meta[s_slug] = f"n={int(m['n'])}"

    # Keep only benchmarks that have at least one measured arm (or all if none measured yet)
    measured_benches = [
        b for b, arms in by_bench.items()
        if any(arms.get(k, {}).get("val") is not None for k in ("vanilla_iq3s", "agx_iq3s"))
    ]
    benches = measured_benches if measured_benches else [
        b for b, arms in by_bench.items()
        if any(arms.get(k, {}).get("val") is not None for k in FOUR_WAY_ARMS)
    ]
    if not benches:
        benches = ["gpqa_diamond"]

    vals_for_scale: list[float] = []
    for b in benches:
        for arm_key in FOUR_WAY_ARMS:
            cell = by_bench.get(b, {}).get(arm_key)
            if not cell or cell["val"] is None:
                continue
            vals_for_scale.append(float(cell["val"]))
            if cell["ci"] is not None:
                vals_for_scale.append(float(cell["ci"][0]))

    y_min, y_max = _compute_dynamic_y_range(vals_for_scale)
    width = min(CANONICAL_WIDTH, max(960, 140 + len(benches) * 124))
    height = 470
    left, top, plot_w, plot_h = 68, 92, width - 104, 275

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="17" font-weight="700" fill="#0f172a">'
        '4-Way Quality Proof: Native BF16 vs. ISTA-DASLab IQ3_S vs. Vanilla 58ee32277 vs. Strata-AGX</text>',
        f'<text x="{width / 2:.1f}" y="47" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11.5" fill="#475569">'
        f'Dynamic {int(y_min)}&#8211;100% axis &#183; Exact 4-arm provenance &#183; Wilson 95% CI whiskers on measured arms</text>',
    ]

    legend_step = (width - 120) / 4.0
    for l_idx, arm_key in enumerate(FOUR_WAY_ARMS):
        col, label = FOUR_WAY_ARM_META[arm_key]
        lx = 60 + l_idx * legend_step
        lines.append(f'<rect x="{lx:.1f}" y="62" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(
            f'<text x="{lx + 17:.1f}" y="72" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#334155">{_esc(label)}</text>'
        )

    for pct in range(int(y_min), 101, 10):
        y = top + plot_h - ((pct - y_min) / (y_max - y_min)) * plot_h
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#64748b">{pct}%</text>'
        )

    grp_w = plot_w / max(1, len(benches))
    gap = 4.0 if len(benches) > 6 else 6.0
    bar_w = min(28.0, max(16.0, (grp_w - 22.0) / 4.0))
    total_grp_w = 4 * bar_w + 3 * gap

    for idx, bench in enumerate(benches):
        entry = by_bench.get(bench, {})
        gx = left + idx * grp_w + (grp_w - total_grp_w) / 2.0
        for s_idx, arm_key in enumerate(FOUR_WAY_ARMS):
            bx = gx + s_idx * (bar_w + gap)
            cx = bx + bar_w / 2.0
            cell = entry.get(arm_key, {"val": None, "ci": None})
            val = cell.get("val")
            if val is None:
                # Explicit muted N/A marker with zero bar height
                lines.append(
                    f'<rect x="{bx:.1f}" y="{top + plot_h - 18:.1f}" width="{bar_w:.1f}" height="16" rx="2" fill="#f1f5f9" stroke="#cbd5e1" stroke-dasharray="2,2"/>'
                )
                lines.append(
                    f'<text x="{cx:.1f}" y="{top + plot_h - 6:.1f}" text-anchor="middle" '
                    f'font-family="Inter,Segoe UI,Arial,sans-serif" font-size="9" font-weight="600" fill="#94a3b8">N/A</text>'
                )
                continue

            val_clamped = max(y_min, min(y_max, float(val)))
            bh = ((val_clamped - y_min) / (y_max - y_min)) * plot_h
            by = top + plot_h - bh
            col, _ = FOUR_WAY_ARM_META[arm_key]
            if bh > 0.5:
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            ey1 = by
            ci = cell.get("ci")
            if ci is not None:
                ey1 = _draw_vertical_whisker(lines, cx, float(val), float(ci[0]), float(ci[1]), top, plot_h, y_min, y_max)
            lines.append(
                f'<text x="{cx:.1f}" y="{ey1 - 5:.1f}" text-anchor="middle" '
                f'font-family="Inter,Segoe UI,Arial,sans-serif" font-size="9.5" font-weight="600" fill="#0f172a">{float(val):.1f}%</text>'
            )

        cx_grp = left + idx * grp_w + grp_w / 2.0
        disp = _DISPLAY_NAMES.get(bench, bench)
        lines.append(
            f'<text x="{cx_grp:.1f}" y="{top + plot_h + 22}" text-anchor="middle" '
            f'font-family="Inter,Segoe UI,Arial,sans-serif" font-size="12" font-weight="600" fill="#0f172a">{_esc(disp)}</text>'
        )
        sub = bench_meta.get(bench) or _PAIRED_META.get(bench, "")
        if sub:
            lines.append(
                f'<text x="{cx_grp:.1f}" y="{top + plot_h + 38}" text-anchor="middle" '
                f'font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10" fill="#475569">{_esc(sub)}</text>'
            )

    lines.append(
        f'<text x="{width / 2:.1f}" y="{height - 16}" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" fill="#64748b">'
        'N/A: not published by upstream author &#183; Whiskers: 95% Wilson CI (measured arms) &#183; Primary sources: Qwen/Qwen3.8-Flash-Next &amp; ISTA-DASLab.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _render_3way_parity_svg(
    manifests: Sequence[Mapping[str, Any]],
    baselines: Sequence[Mapping[str, Any]],
) -> str:
    """Render grouped bar SVG comparing Upstream Vanilla vs Strata-AGX vs Cited Native BF16 (2026-12-06 legacy)."""
    by_bench: dict[str, dict[str, tuple[float, float]]] = {}
    for m in manifests:
        bench = _short_task_name(str(m.get("task") or ""))
        acc, err = _primary_score(m)
        model_l = str(m.get("model") or "").lower()
        slot = "vanilla" if ("vanilla" in model_l or "58ee32277" in model_l) else "agx"
        by_bench.setdefault(bench, {})[slot] = (acc, err)
    for b in baselines:
        bench = _short_task_name(str(b.get("benchmark") or ""))
        if bench not in by_bench:
            continue
        val = float(b["value"])
        err = float(b.get("stderr") or 0.0)
        if val <= 1.0:
            val *= 100.0
            err *= 100.0
        model_l = str(b.get("model") or "").lower()
        slot = "vanilla" if ("vanilla" in model_l or "58ee32277" in model_l) else "native"
        by_bench[bench].setdefault(slot, (val, err))

    preferred_order = ("aime2025", "humaneval", "gpqa_diamond")
    benches = [b for b in preferred_order if b in by_bench] + [b for b in by_bench if b not in preferred_order]
    if not benches:
        benches = ["gpqa_diamond"]

    vals_for_scale = [
        max(0.0, v - e)
        for b in benches
        for v, e in by_bench.get(b, {}).values()
    ]
    y_min, y_max = _compute_dynamic_y_range(vals_for_scale)
    width, height = 860, 440
    left, top, plot_w, plot_h = 68, 86, 756, 260
    colors = {
        "vanilla": ("#64748b", "Upstream Vanilla (58ee32277, IQ3_S)"),
        "agx": ("#0ea5e9", "Strata-AGX (IQ3_S)"),
        "native": ("#10b981", "Cited Native BF16"),
    }

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="17" font-weight="700" fill="#0f172a">'
        '3-Way Parity: Upstream Vanilla vs. Strata-AGX vs. Cited Native BF16</text>',
        f'<text x="{width / 2:.1f}" y="47" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11.5" fill="#475569">'
        f'Dynamic {int(y_min)}&#8211;100% axis &#183; Paired temp=0.0, epochs=1 &#183; &#177;1 stderr</text>',
    ]
    legend_x = (130, 405, 590)
    for lx, key in zip(legend_x, ("vanilla", "agx", "native")):
        col, label = colors[key]
        lines.append(f'<rect x="{lx}" y="60" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(
            f'<text x="{lx + 18}" y="70" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#334155">{_esc(label)}</text>'
        )

    for pct in range(int(y_min), 101, 10):
        y = top + plot_h - ((pct - y_min) / (y_max - y_min)) * plot_h
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#64748b">{pct}%</text>'
        )

    grp_w = plot_w / max(1, len(benches))
    bar_w, gap = 48.0, 10.0
    for idx, bench in enumerate(benches):
        entry = by_bench.get(bench, {})
        present = [k for k in ("vanilla", "agx", "native") if k in entry]
        if not present:
            continue
        total_grp_w = len(present) * bar_w + (len(present) - 1) * gap
        gx = left + idx * grp_w + (grp_w - total_grp_w) / 2.0
        for s_idx, key in enumerate(present):
            val, err = entry[key]
            val_clamped = max(y_min, min(y_max, val))
            bh = ((val_clamped - y_min) / (y_max - y_min)) * plot_h
            bx = gx + s_idx * (bar_w + gap)
            by = top + plot_h - bh
            col, _ = colors[key]
            if bh > 0.5:
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            ey1 = by
            if err > 0.0:
                ey1 = _draw_vertical_whisker(lines, bx + bar_w / 2.0, val, val - err, val + err, top, plot_h, y_min, y_max)
            lines.append(
                f'<text x="{bx + bar_w / 2.0:.1f}" y="{ey1 - 6:.1f}" text-anchor="middle" '
                f'font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" font-weight="600" fill="#0f172a">{val:.1f}%</text>'
            )

        cx_grp = left + idx * grp_w + grp_w / 2.0
        disp = _DISPLAY_NAMES.get(bench, bench)
        lines.append(
            f'<text x="{cx_grp:.1f}" y="{top + plot_h + 22}" text-anchor="middle" '
            f'font-family="Inter,Segoe UI,Arial,sans-serif" font-size="12.5" font-weight="600" fill="#0f172a">{_esc(disp)}</text>'
        )
        sub_meta = _PAIRED_META.get(bench, "")
        if sub_meta:
            lines.append(
                f'<text x="{cx_grp:.1f}" y="{top + plot_h + 38}" text-anchor="middle" '
                f'font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" fill="#475569">{_esc(sub_meta)}</text>'
            )

    cited_urls = sorted({str(b.get("source_url") or "") for b in baselines if b.get("source_url")})
    footer = (
        f"Sources: {', '.join(cited_urls[:2])} · Error bars show ±1 stderr."
        if cited_urls
        else "Sources: https://huggingface.co/Qwen/Qwen3.8-Flash-Next · Error bars show ±1 stderr."
    )
    lines.append(
        f'<text x="{width / 2:.1f}" y="{height - 16}" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" fill="#64748b">{_esc(footer)}</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _render_inspect_scorecard_svg(manifests: Sequence[Mapping[str, Any]]) -> str:
    """Render horizontal bar SVG of multi-epoch inspect_evals results with +-stderr whiskers and base_n*epochs."""
    rows: list[tuple[str, str, float, float, str]] = []
    for m in manifests:
        slug = _short_task_name(str(m.get("task") or ""))
        disp = _DISPLAY_NAMES.get(slug, slug)
        acc, err = _primary_score(m)
        cfg = m.get("config") or {}
        epochs = max(1, int(cfg.get("epochs") or 1))
        total_samples = int(m.get("total_samples") or 0)
        base_n = total_samples // epochs if total_samples >= epochs else total_samples
        n_lbl = f"{base_n}×{epochs} = {total_samples:,}" if epochs > 1 else f"n={total_samples:,}"
        rows.append((slug, disp, acc, err, n_lbl))
    if not rows:
        rows = [("none", "No Manifests", 0.0, 0.0, "0×1 = 0")]
    rows.sort(key=lambda r: r[2], reverse=True)

    width = 920
    row_h = 40
    top = 74
    height = max(430, top + len(rows) * row_h + 44)
    left, plot_w = 175, 480

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="28" y="30" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="17" font-weight="700" fill="#0f172a">'
        'Multi-Epoch Inspect Evals Scorecard (epochs=3, temp=0.7)</text>',
        '<text x="28" y="48" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#475569">'
        'Qwen3.8-Flash-Next IQ3_S &#183; &#177;1 stderr whiskers &#183; Sorted by accuracy</text>',
    ]
    for pct in (0, 25, 50, 75, 100):
        x = left + (pct / 100.0) * plot_w
        lines.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + len(rows) * row_h}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(
            f'<text x="{x:.1f}" y="{top - 12}" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" fill="#64748b">{pct}%</text>'
        )

    for idx, (slug, disp, acc, err, n_lbl) in enumerate(rows):
        y = top + idx * row_h + 7
        bw = (max(0.0, min(100.0, acc)) / 100.0) * plot_w
        lines.append(
            f'<text x="{left - 12}" y="{y + 16}" text-anchor="end" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="12.5" font-weight="600" fill="#1e293b">{_esc(disp)}</text>'
        )
        lines.append(f'<rect x="{left}" y="{y}" width="{plot_w}" height="22" rx="3" fill="#f1f5f9"/>')
        lines.append(f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="22" rx="3" fill="#0ea5e9"/>')
        x2 = left + bw
        if err > 0.0:
            ew = (err / 100.0) * plot_w
            x1 = max(left, left + bw - ew)
            x2 = min(left + plot_w, left + bw + ew)
            cy = y + 11.0
            lines.append(f'<line x1="{x1:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{cy:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
            lines.append(f'<line x1="{x1:.1f}" y1="{cy - 4:.1f}" x2="{x1:.1f}" y2="{cy + 4:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
            lines.append(f'<line x1="{x2:.1f}" y1="{cy - 4:.1f}" x2="{x2:.1f}" y2="{cy + 4:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
        if slug == "gpqa_diamond":
            mx = left + 0.917 * plot_w
            lines.append(
                f'<line x1="{mx:.1f}" y1="{y - 3:.1f}" x2="{mx:.1f}" y2="{y + 25:.1f}" stroke="#10b981" stroke-width="2" stroke-dasharray="3,2"/>'
            )
            lbl = f"{acc:.1f}% ± {err:.1f}%  ({n_lbl})  · Native BF16: 91.7%"
        else:
            lbl = f"{acc:.1f}% ± {err:.1f}%  ({n_lbl})"
        txt_x = max(left + bw, x2) + 12.0
        lines.append(
            f'<text x="{txt_x:.1f}" y="{y + 15}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11.5" fill="#334155">{_esc(lbl)}</text>'
        )

    lines.append(
        f'<text x="28" y="{height - 14}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" fill="#64748b">'
        'Dashed green marker on GPQA-Diamond indicates cited Native BF16 baseline (91.7%).</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _render_frontier_scorecard_svg(
    manifests: Sequence[Mapping[str, Any]],
    frontier_summary: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Render multi-domain Strata-AGX frontier scorecard SVG (2026-12-08)."""
    rows: list[dict[str, Any]] = []
    for item in frontier_summary or ():
        rows.append({
            "domain": str(item.get("domain") or "Frontier"),
            "label": str(item.get("label") or _DISPLAY_NAMES.get(_short_task_name(str(item.get("benchmark") or "")), "Benchmark")),
            "score": item.get("score"),
            "ci": item.get("wilson_95_ci"),
            "detail": str(item.get("detail") or (f"n={item['n']}" if item.get("n") else "")),
            "status": str(item.get("status") or ("N/A" if item.get("score") is None else "PASS")),
        })
    if not rows:
        for m in manifests:
            slug = _short_task_name(str(m.get("benchmark") or m.get("task") or ""))
            acc, err = _primary_score(m)
            ci = m.get("wilson_95_ci")
            if not ci and err > 0.0:
                ci = [max(0.0, acc - err), min(100.0, acc + err)]
            n_val = int(m.get("n") or m.get("total_samples") or 0)
            rows.append({
                "domain": str(m.get("domain") or "Inspect"),
                "label": _DISPLAY_NAMES.get(slug, slug),
                "score": acc,
                "ci": ci,
                "detail": f"n={n_val:,}" if n_val else "",
                "status": "PASS",
            })
    if not rows:
        rows = [{"domain": "Pending", "label": "No frontier manifests provided", "score": None, "ci": None, "detail": "Awaiting runs", "status": "PENDING"}]

    width = 1080
    row_h = 38
    top = 78
    height = max(440, top + len(rows) * row_h + 48)
    left, plot_w = 315, 420

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="28" y="30" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="17" font-weight="700" fill="#0f172a">'
        'Strata-AGX Multi-Domain Frontier &amp; Safety Scorecard (2026-12-08)</text>',
        '<text x="28" y="48" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#475569">'
        'AA-5/6 &#183; Vision-5 &#183; Long-Context 64K&#8211;400K &#183; tau2 / AgentDojo / Terminal-Bench 2.0 &#183; MultiPL-E / Aider &#183; Sanitizers</text>',
    ]
    for pct in (0, 25, 50, 75, 100):
        x = left + (pct / 100.0) * plot_w
        lines.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + len(rows) * row_h}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(
            f'<text x="{x:.1f}" y="{top - 12}" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" fill="#64748b">{pct}%</text>'
        )

    for idx, r in enumerate(rows):
        y = top + idx * row_h + 6
        lines.append(f'<rect x="24" y="{y + 2}" width="84" height="18" rx="3" fill="#e0f2fe"/>')
        lines.append(
            f'<text x="66" y="{y + 14}" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="9.5" font-weight="700" fill="#0369a1">{_esc(r["domain"][:12])}</text>'
        )
        lines.append(
            f'<text x="{left - 12}" y="{y + 15}" text-anchor="end" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11.5" font-weight="600" fill="#1e293b">{_esc(r["label"])}</text>'
        )
        lines.append(f'<rect x="{left}" y="{y}" width="{plot_w}" height="22" rx="3" fill="#f1f5f9"/>')
        sc = r["score"]
        if sc is None:
            lines.append(
                f'<text x="{left + 10}" y="{y + 15}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" font-weight="600" fill="#94a3b8">{_esc(r["status"])}</text>'
            )
            lbl = r["detail"]
            txt_x = left + plot_w + 12.0
        else:
            sc_f = max(0.0, min(100.0, float(sc)))
            bw = (sc_f / 100.0) * plot_w
            lines.append(f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="22" rx="3" fill="#0ea5e9"/>')
            x2 = left + bw
            ci = r.get("ci")
            if isinstance(ci, (list, tuple)) and len(ci) == 2:
                x1 = left + (max(0.0, float(ci[0])) / 100.0) * plot_w
                x2 = left + (min(100.0, float(ci[1])) / 100.0) * plot_w
                cy = y + 11.0
                lines.append(f'<line x1="{x1:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{cy:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
                lines.append(f'<line x1="{x1:.1f}" y1="{cy - 4:.1f}" x2="{x1:.1f}" y2="{cy + 4:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
                lines.append(f'<line x1="{x2:.1f}" y1="{cy - 4:.1f}" x2="{x2:.1f}" y2="{cy + 4:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
            lbl = f"{sc_f:.1f}%  ({r['detail']})" if r["detail"] else f"{sc_f:.1f}%"
            txt_x = max(left + bw, x2) + 12.0
        lines.append(
            f'<text x="{txt_x:.1f}" y="{y + 15}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#334155">{_esc(lbl)}</text>'
        )

    lines.append(
        f'<text x="28" y="{height - 14}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" fill="#64748b">'
        '4x RTX 4090 (sm_89) · Qwen3.8-Flash-Next IQ3_S · Whiskers indicate 95% Wilson CI where applicable.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _normalize_serving_rows(serving_summary: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if serving_summary is None:
        return [], []
    if isinstance(serving_summary, Mapping):
        tp_raw = list(serving_summary.get("tp_rows") or ())
        lat_raw = list(serving_summary.get("lat_rows") or ())
        return [dict(r) for r in tp_raw], [dict(r) for r in lat_raw]
    tp_out: list[dict[str, Any]] = []
    lat_out: list[dict[str, Any]] = []
    for item in serving_summary:
        kind = str(item.get("kind") or "throughput").lower()
        if kind == "latency":
            lat_out.append(dict(item))
        else:
            tp_out.append(dict(item))
    return tp_out, lat_out


def _render_serving_throughput_latency_svg(
    serving_summary: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Render two-panel horizontal paired-bar SVG comparing Upstream Vanilla (58ee32277) vs Strata-AGX."""
    tp_rows, lat_rows = _normalize_serving_rows(serving_summary)
    row_count = max(len(tp_rows), len(lat_rows), 1)
    width = 1160
    height = max(460, 128 + row_count * 58 + 38)
    panel_h = height - 114

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="17" font-weight="700" fill="#0f172a">'
        'Serving Speed, Goodput &amp; Latency: Upstream Vanilla (58ee32277) vs. Strata-AGX</text>',
        '<rect x="385" y="42" width="12" height="12" rx="2" fill="#64748b"/>',
        '<text x="403" y="52" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#334155">Upstream Vanilla (58ee32277)</text>',
        '<rect x="605" y="42" width="12" height="12" rx="2" fill="#0ea5e9"/>',
        '<text x="623" y="52" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#334155">Strata-AGX</text>',
        '<rect x="725" y="42" width="12" height="12" rx="2" fill="#059669"/>',
        '<text x="743" y="52" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#334155">Speedup / Saturation</text>',
    ]

    # Left panel: Throughput / Goodput
    lines.append(f'<rect x="20" y="68" width="550" height="{panel_h}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(
        '<text x="36" y="92" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="13" font-weight="700" fill="#0f172a">'
        'Throughput &amp; Goodput &#8212; Higher is Better</text>'
    )
    if not tp_rows:
        lines.append(
            '<text x="295" y="210" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="12" fill="#64748b">'
            'Awaiting serving_summary.json throughput rows</text>'
        )
    else:
        tp_left, tp_w = 165, 120
        for idx, r in enumerate(tp_rows):
            y = 112 + idx * 58
            lbl = str(r.get("label") or "")
            van_raw = r.get("vanilla") if r.get("vanilla") is not None else r.get("vanilla_tok_s")
            agx_raw = r.get("agx") if r.get("agx") is not None else r.get("tok_s")
            van_status = str(r.get("vanilla_status") or "").upper()
            van_v = 0.0 if (van_raw is None or van_status in ("OOM", "SATURATED", "SATURATED / OOM", "SLO_FAIL", "SLO_SATURATED", "TIMEOUT_SATURATED")) else float(van_raw)
            agx_v = float(agx_raw or 0.0)
            row_max = max(van_v, agx_v, 1e-9)
            lines.append(
                f'<text x="{tp_left - 8}" y="{y + 22}" text-anchor="end" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10" font-weight="600" fill="#1e293b">{_esc(lbl)}</text>'
            )
            if van_raw is None or van_status in ("OOM", "SATURATED", "SATURATED / OOM", "SLO_FAIL", "SLO_SATURATED", "TIMEOUT_SATURATED"):
                lines.append(f'<rect x="{tp_left}" y="{y}" width="{tp_w:.1f}" height="15" rx="2" fill="#fee2e2" stroke="#fca5a5" stroke-dasharray="3,2"/>')
                lines.append(
                    f'<text x="{tp_left + 5}" y="{y + 11}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="8.5" font-weight="700" fill="#b91c1c">{_esc(van_status or "SATURATED / OOM")}</text>'
                )
            else:
                vw = max(2.0, (van_v / row_max) * tp_w)
                lines.append(f'<rect x="{tp_left}" y="{y}" width="{vw:.1f}" height="15" rx="2" fill="#64748b"/>')
                van_txt = str(r.get("vanilla_text") or f"{van_v:.1f}")
                lines.append(
                    f'<text x="{tp_left + vw + 4:.1f}" y="{y + 11}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="9.5" fill="#475569">{_esc(van_txt)}</text>'
                )

            aw = max(2.0, (agx_v / row_max) * tp_w)
            agx_txt = str(r.get("agx_text") or f"{agx_v:.1f}")
            lines.append(f'<rect x="{tp_left}" y="{y + 19}" width="{aw:.1f}" height="15" rx="2" fill="#0ea5e9"/>')
            lines.append(
                f'<text x="{tp_left + aw + 4:.1f}" y="{y + 30}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="9.5" font-weight="600" fill="#0284c7">{_esc(agx_txt)}</text>'
            )
            badge = str(r.get("badge") or (van_status if van_status in ("OOM", "SATURATED", "SATURATED / OOM", "SLO_SATURATED", "TIMEOUT_SATURATED") else (f"{agx_v / van_v:.1f}×" if van_v > 0 else "—")))
            is_sat = "OOM" in badge or "SATURATED" in badge
            badge_bg = "#fee2e2" if is_sat else "#d1fae5"
            badge_fg = "#b91c1c" if is_sat else "#059669"
            lines.append(f'<rect x="450" y="{y + 7}" width="108" height="20" rx="4" fill="{badge_bg}"/>')
            lines.append(
                f'<text x="504" y="{y + 21}" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="8.5" font-weight="700" fill="{badge_fg}">{_esc(badge)}</text>'
            )

    # Right panel: Latency & Memory Footprint
    lines.append(f'<rect x="590" y="68" width="550" height="{panel_h}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(
        '<text x="606" y="92" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="13" font-weight="700" fill="#0f172a">'
        'Latency &amp; Memory &#8212; Lower is Better (% of Vanilla)</text>'
    )
    if not lat_rows:
        lines.append(
            '<text x="865" y="210" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="12" fill="#64748b">'
            'Awaiting serving_summary.json latency rows</text>'
        )
    else:
        lat_left, lat_w = 735, 120
        for idx, r in enumerate(lat_rows):
            y = 112 + idx * 58
            lbl = str(r.get("label") or "")
            van_raw = r.get("vanilla")
            agx_raw = r.get("agx")
            van_status = str(r.get("vanilla_status") or "").upper()
            lines.append(
                f'<text x="{lat_left - 8}" y="{y + 22}" text-anchor="end" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10" font-weight="600" fill="#1e293b">{_esc(lbl)}</text>'
            )
            agx_v = float(agx_raw or 0.0)
            agx_txt = str(r.get("agx_text") or f"{agx_v:.1f}")
            if van_raw is None or van_status in ("OOM", "SATURATED", "SATURATED / OOM", "SLO_FAIL", "SLO_SATURATED", "TIMEOUT_SATURATED"):
                lines.append(f'<rect x="{lat_left}" y="{y}" width="{lat_w:.1f}" height="15" rx="2" fill="#fee2e2" stroke="#fca5a5" stroke-dasharray="3,2"/>')
                lines.append(
                    f'<text x="{lat_left + 5}" y="{y + 11}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="8.5" font-weight="700" fill="#b91c1c">{_esc(van_status or "SATURATED / OOM")}</text>'
                )
                aw = lat_w * 0.25
                van_v = 0.0
            else:
                van_v = float(van_raw)
                van_txt = str(r.get("vanilla_text") or f"{van_v:.1f}")
                lines.append(f'<rect x="{lat_left}" y="{y}" width="{lat_w:.1f}" height="15" rx="2" fill="#64748b"/>')
                lines.append(
                    f'<text x="{lat_left + lat_w + 4:.1f}" y="{y + 11}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="9.5" fill="#475569">{_esc(van_txt)}</text>'
                )
                aw = max(4.0, min(lat_w, (agx_v / van_v) * lat_w)) if van_v > 0 else 4.0

            lines.append(f'<rect x="{lat_left}" y="{y + 19}" width="{aw:.1f}" height="15" rx="2" fill="#0ea5e9"/>')
            lines.append(
                f'<text x="{lat_left + aw + 4:.1f}" y="{y + 30}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="9.5" font-weight="600" fill="#0284c7">{_esc(agx_txt)}</text>'
            )
            default_badge = f"{((agx_v - van_v) / van_v) * 100.0:.0f}%" if van_v > 0 else "—"
            badge = str(r.get("badge") or (van_status if van_status in ("OOM", "SATURATED", "SATURATED / OOM", "SLO_SATURATED", "TIMEOUT_SATURATED") else default_badge))
            is_sat = "OOM" in badge or "SATURATED" in badge
            badge_bg = "#fee2e2" if is_sat else "#d1fae5"
            badge_fg = "#b91c1c" if is_sat else "#059669"
            lines.append(f'<rect x="1020" y="{y + 7}" width="108" height="20" rx="4" fill="{badge_bg}"/>')
            lines.append(
                f'<text x="1074" y="{y + 21}" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="8.5" font-weight="700" fill="{badge_fg}">{_esc(badge)}</text>'
            )

    lines.append(
        f'<text x="{width / 2:.1f}" y="{height - 16}" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" fill="#64748b">'
        '4&#215; RTX 4090 (sm_89, 96 GiB VRAM) &#183; Qwen3.8-Flash-Next IQ3_S &#183; Data-driven from serving_summary.json &#183; Explicit SATURATED / OOM disclosure.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _parse_svg_dimensions(svg_path: Path) -> tuple[int, int]:
    """Extract exact integer (width, height) from an SVG's root tag or viewBox."""
    text = svg_path.read_text(encoding="utf-8", errors="ignore")[:4096]
    svg_tag_m = re.search(r"<svg\b[^>]*>", text, re.IGNORECASE | re.DOTALL)
    tag = svg_tag_m.group(0) if svg_tag_m else text
    w_m = re.search(r'\bwidth\s*=\s*["\']([0-9]+(?:\.[0-9]+)?)', tag)
    h_m = re.search(r'\bheight\s*=\s*["\']([0-9]+(?:\.[0-9]+)?)', tag)
    if w_m and h_m:
        return max(1, int(round(float(w_m.group(1))))), max(1, int(round(float(h_m.group(1)))))
    vb_m = re.search(
        r'\bviewBox\s*=\s*["\']\s*[0-9.-]+[\s,]+[0-9.-]+[\s,]+([0-9]+(?:\.[0-9]+)?)[\s,]+([0-9]+(?:\.[0-9]+)?)',
        tag,
    )
    if vb_m:
        return max(1, int(round(float(vb_m.group(1))))), max(1, int(round(float(vb_m.group(2)))))
    return CANONICAL_WIDTH, 680


def rasterize_svg_to_png(svg_path: Path, png_path: Path, *, scale: int = 2) -> Path:
    """Deterministically rasterize an exact SVG to PNG using exact SVG dimensions; fails closed if unavailable."""
    if not svg_path.is_file():
        raise FileNotFoundError(f"SVG not found for rasterization: {svg_path}")

    svg_w, svg_h = _parse_svg_dimensions(svg_path)

    resvg_bin = shutil.which("resvg")
    if resvg_bin:
        subprocess.run([resvg_bin, "--zoom", str(scale), str(svg_path), str(png_path)], check=True)
        return png_path

    try:
        cairosvg = importlib.import_module("cairosvg")
        cairosvg.svg2png(url=str(svg_path), write_to=str(png_path), scale=scale)
        return png_path
    except ImportError:
        pass

    browser_candidates = [
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    browser_bin = next((c for c in browser_candidates if c and Path(c).is_file()), None)
    if browser_bin:
        uri = svg_path.resolve().as_uri()
        tmp_profile = Path(tempfile.mkdtemp(prefix="agx_svg_raster_"))
        try:
            subprocess.run(
                [
                    browser_bin,
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--hide-scrollbars",
                    f"--force-device-scale-factor={scale}",
                    f"--window-size={svg_w},{svg_h}",
                    f"--user-data-dir={tmp_profile}",
                    f"--screenshot={png_path.resolve()}",
                    uri,
                ],
                check=True,
                timeout=45,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        finally:
            shutil.rmtree(tmp_profile, ignore_errors=True)
        return png_path

    raise RuntimeError(
        "No deterministic SVG->PNG rasterizer found (tried resvg, cairosvg, chrome, msedge). "
        "Failing closed instead of emitting a divergent fallback plot."
    )


def generate_charts(
    manifests: Sequence[Mapping[str, Any]],
    baselines: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    serving_metrics: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    sources_v2: Mapping[str, Any] | None = None,
    frontier_summary: Sequence[Mapping[str, Any]] | None = None,
    emit_png: bool = False,
) -> list[Path]:
    """Generate SVG scorecard charts (v2 4-way when `sources_v2` is provided, else v1 2026-12-06)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if sources_v2 is not None:
        svg_specs = (
            ("serving_speed_tiers_vanilla_vs_agx.svg", _render_serving_throughput_latency_svg(serving_metrics)),
            ("4way_quality_bf16_iq3s_vanilla_agx.svg", _render_4way_quality_svg(manifests, sources_v2)),
            ("frontier_eval_scorecard_2026_12_08.svg", _render_frontier_scorecard_svg(manifests, frontier_summary)),
        )
    else:
        svg_specs = (
            ("3way_parity_vanilla_vs_agx_vs_native.svg", _render_3way_parity_svg(manifests, baselines)),
            ("inspect_evals_3epoch_scorecard.svg", _render_inspect_scorecard_svg(manifests)),
            ("serving_throughput_latency.svg", _render_serving_throughput_latency_svg(serving_metrics)),
        )

    for fname, content in svg_specs:
        p = out_dir / fname
        p.write_text(content, encoding="utf-8", newline="\n")
        written.append(p)
        if emit_png:
            png_path = out_dir / fname.replace(".svg", ".png")
            written.append(rasterize_svg_to_png(p, png_path))

    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract Inspect .eval provenance manifests and generate scorecard charts")
    parser.add_argument("--eval-dir", type=Path, default=None, help="Directory containing .eval zip archives")
    parser.add_argument("--manifests-in-dir", type=Path, default=None, help="Directory of pre-extracted JSON provenance manifests")
    parser.add_argument("--baselines", type=Path, default=None, help="JSON file of cited external baselines (v1 or v2)")
    parser.add_argument("--serving-summary", type=Path, default=None, help="JSON file of parameterized serving summary")
    parser.add_argument("--frontier-summary", type=Path, default=None, help="Optional JSON file of multi-domain frontier summary")
    parser.add_argument("--wave3-summary", type=Path, default=None, help="Optional JSON file of matched serving and paired-parity summary")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"), help="Output directory for SVG/PNG charts")
    parser.add_argument("--manifest-out", type=Path, default=None, help="Optional combined JSON output path for manifests")
    parser.add_argument("--manifests-out-dir", type=Path, default=None, help="Optional directory to emit per-run <5 KB manifests")
    parser.add_argument("--emit-png", action="store_true", help="Deterministically rasterize generated SVGs to PNG (fails closed if unavailable)")
    parser.add_argument("--showcase", action="store_true", help="Also generate dual-theme editorial showcase @2x PNG charts")
    parser.add_argument("--showcase-only", action="store_true", help="Skip legacy SVG generation and emit only the editorial showcase charts")
    parser.add_argument("--themes", default="dark,light", help="Comma-separated themes for --showcase (default: dark,light)")
    args = parser.parse_args(argv)

    manifests: list[dict[str, Any]] = []
    if args.manifests_in_dir is not None and args.manifests_in_dir.is_dir():
        for mf in sorted(args.manifests_in_dir.glob("*.json")):
            manifests.append(json.loads(mf.read_text(encoding="utf-8")))
    if args.eval_dir is not None and args.eval_dir.is_dir():
        for eval_file in sorted(args.eval_dir.rglob("*.eval")):
            manifests.append(extract_eval_manifest(eval_file))

    sources_v2: dict[str, Any] | None = None
    baselines: list[dict[str, Any]] = []
    if args.baselines is not None:
        raw_b = json.loads(args.baselines.read_text(encoding="utf-8"))
        if isinstance(raw_b, Mapping) and raw_b.get("schema_version") == SOURCES_SCHEMA_V2:
            sources_v2 = load_sources_v2(args.baselines)
        baselines = load_cited_baselines(args.baselines)

    serving_summary: Any = None
    if args.serving_summary is not None:
        serving_summary = json.loads(args.serving_summary.read_text(encoding="utf-8"))

    frontier_raw: Any = None
    frontier_rows: Any = None
    if args.frontier_summary is not None:
        frontier_raw = json.loads(args.frontier_summary.read_text(encoding="utf-8"))
        frontier_rows = frontier_raw.get("rows") if isinstance(frontier_raw, Mapping) else frontier_raw

    if args.manifest_out is not None:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps({"manifests": manifests}, indent=2) + "\n", encoding="utf-8", newline="\n")
    wave3_summary: Any = None
    if args.wave3_summary is not None:
        wave3_summary = json.loads(args.wave3_summary.read_text(encoding="utf-8"))

    if args.manifests_out_dir is not None and manifests:
        write_provenance_manifests(manifests, args.manifests_out_dir)

    written: list[Path] = []
    if not args.showcase_only:
        written.extend(
            generate_charts(
                manifests,
                baselines,
                args.out_dir,
                serving_metrics=serving_summary,
                sources_v2=sources_v2,
                frontier_summary=frontier_rows,
                emit_png=args.emit_png,
            )
        )
    if args.showcase or args.showcase_only:
        theme_list = [th.strip() for th in args.themes.split(",") if th.strip()]
        written.extend(
            generate_showcase_charts(
                manifests,
                args.out_dir,
                serving_metrics=serving_summary if isinstance(serving_summary, Mapping) else None,
                sources_v2=sources_v2,
                frontier_summary=frontier_raw,
                wave3_summary=wave3_summary if isinstance(wave3_summary, Mapping) else None,
                themes=theme_list,
                emit_png=True,
            )
        )
    print(json.dumps({"manifests": len(manifests), "baselines": len(baselines), "charts": [str(p) for p in written]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
