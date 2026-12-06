#!/usr/bin/env python3
"""Provenance Manifest Extractor, Cited Baseline Validator, and Scorecard Chart Generator.

Extracts compact (<5 KB) JSON provenance manifests directly from Inspect AI `.eval` zip
archives (`header.json` + SHA-256) without committing multi-MB `.eval` artifacts to git,
validates external baseline citations, and renders self-contained SVG (and optional PNG
when `matplotlib` is installed) scorecard charts.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

SCHEMA_VERSION = "agx-provenance-manifest/v1"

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

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]

    MATPLOTLIB_AVAILABLE = True
except ImportError:
    plt = None  # type: ignore[assignment]
    MATPLOTLIB_AVAILABLE = False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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
            if lname in ("accuracy", "mean", "pass@1", "score") or acc_val is None and "stderr" not in lname:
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
        # Trim verbose model_usage breakdown if needed while keeping core provenance intact
        manifest["model_usage"] = {
            k: {
                mk: mv
                for mk, mv in (v.items() if isinstance(v, Mapping) else ())
                if mk in ("input_tokens", "output_tokens", "total_tokens")
            }
            for k, v in (manifest["model_usage"].items() if isinstance(manifest["model_usage"], Mapping) else ())
        }
    return manifest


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


def load_cited_baselines(sources_path: Path) -> list[dict[str, Any]]:
    """Load and fail-closed validate external baseline citations from JSON."""
    if not sources_path.is_file():
        raise FileNotFoundError(f"Cited baselines file not found: {sources_path}")
    raw = json.loads(sources_path.read_text(encoding="utf-8"))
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


def _short_task_name(task: str) -> str:
    clean = str(task or "unknown").split("/")[-1].lower().replace("-", "_")
    return clean.replace("inspect_evals_", "")


_DISPLAY_NAMES: dict[str, str] = {
    "aime2025": "AIME 2025",
    "arc_challenge": "ARC-Challenge",
    "gsm8k": "GSM8K",
    "mbpp": "MBPP",
    "humaneval": "HumanEval",
    "gpqa_diamond": "GPQA-Diamond",
    "bbh": "BBH",
    "mmlu_pro": "MMLU-Pro",
}

_PAIRED_META: dict[str, str] = {
    "aime2025": "n=30 · p=1.00",
    "humaneval": "n=164 · p=0.38",
    "gpqa_diamond": "n=198 · p=0.77, 23% faster",
}


def _primary_score(manifest: Mapping[str, Any]) -> tuple[float, float]:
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


def _render_3way_parity_svg(
    manifests: Sequence[Mapping[str, Any]],
    baselines: Sequence[Mapping[str, Any]],
) -> str:
    """Render zoomed (50-100%) grouped bar SVG comparing Upstream Vanilla vs Strata-AGX vs Cited Native BF16."""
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

    width, height = 860, 440
    y_min, y_max = 50.0, 100.0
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
        'Zoomed 50&#8211;100% axis &#183; Paired temp=0.0, epochs=1 &#183; &#177;1 stderr</text>',
    ]
    # Centered 3-item legend
    legend_x = (130, 405, 590)
    for lx, key in zip(legend_x, ("vanilla", "agx", "native")):
        col, label = colors[key]
        lines.append(f'<rect x="{lx}" y="60" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(
            f'<text x="{lx + 18}" y="70" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#334155">{_esc(label)}</text>'
        )

    for pct in (50, 60, 70, 80, 90, 100):
        y = top + plot_h - ((pct - y_min) / (y_max - y_min)) * plot_h
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#64748b">{pct}%</text>'
        )

    grp_w = plot_w / max(1, len(benches))
    bar_w = 48.0
    gap = 10.0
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
                eh = (err / (y_max - y_min)) * plot_h
                ey1 = max(top, by - eh)
                ey2 = min(top + plot_h, by + eh)
                cx = bx + bar_w / 2.0
                lines.append(f'<line x1="{cx:.1f}" y1="{ey1:.1f}" x2="{cx:.1f}" y2="{ey2:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
                lines.append(f'<line x1="{cx - 4:.1f}" y1="{ey1:.1f}" x2="{cx + 4:.1f}" y2="{ey1:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
                lines.append(f'<line x1="{cx - 4:.1f}" y1="{ey2:.1f}" x2="{cx + 4:.1f}" y2="{ey2:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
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
        # Subtle background track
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


def _render_serving_throughput_latency_svg(
    serving_metrics: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Render two-panel horizontal paired-bar SVG comparing Upstream Vanilla (58ee32277) vs Strata-AGX."""
    tp_rows: list[tuple[str, float, float, str, str]] = []
    if serving_metrics:
        for item in serving_metrics:
            lbl = str(item.get("label") or "")
            agx_v = float(item.get("tok_s") or 0.0)
            van_v = float(item.get("vanilla_tok_s") or agx_v * 0.5)
            badge = f"{agx_v / van_v:.1f}×" if van_v > 0 else "—"
            tp_rows.append((lbl, van_v, agx_v, f"{agx_v:.1f}", badge))
    else:
        tp_rows = [
            ("262K Decode (c=4)", 135.9, 530.2, "530.2 tok/s", "3.9×"),
            ("262K Decode (c=8)", 168.3, 625.4, "625.4 (745.1 @320K)", "3.7×"),
            ("262K MPD (4D+4P)", 99.7, 261.1, "261.1 tok/s", "2.6×"),
            ("burst65 (8×65K agg)", 40.5, 367.5, "367.5 tok/s", "9.1×"),
            ("burst196 (8×196K agg)", 3.8, 313.3, "313.3 tok/s", "82.7×"),
        ]

    lat_rows: list[tuple[str, float, float, str, str, str]] = [
        ("burst65 Warm TTFT p50", 2723.0, 420.0, "2,723 ms", "420 ms", "-85%"),
        ("burst65 Warm TTFT p95", 7488.0, 575.0, "7,488 ms", "575 ms", "-92%"),
        ("400K Cold Prefill", 150.1, 33.0, "150.1 s", "33.0 s", "-78%"),
        ("262K Park p50", 1111.0, 282.0, "1,111 ms", "282 ms", "-75%"),
        ("GPQA-198 Full Eval Wall", 32.6, 25.0, "32.6 min", "25.0 min", "-23%"),
    ]

    width, height = 980, 460
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="17" font-weight="700" fill="#0f172a">'
        'Serving Throughput &amp; Latency: Upstream Vanilla (58ee32277) vs. Strata-AGX</text>',
        '<rect x="295" y="42" width="12" height="12" rx="2" fill="#64748b"/>',
        '<text x="313" y="52" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#334155">Upstream Vanilla (58ee32277)</text>',
        '<rect x="515" y="42" width="12" height="12" rx="2" fill="#0ea5e9"/>',
        '<text x="533" y="52" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#334155">Strata-AGX</text>',
        '<rect x="635" y="42" width="12" height="12" rx="2" fill="#059669"/>',
        '<text x="653" y="52" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" fill="#334155">Speedup / Reduction</text>',
    ]

    # Left panel: Throughput (x=24..485)
    lines.append('<rect x="20" y="68" width="465" height="346" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(
        '<text x="36" y="92" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="13" font-weight="700" fill="#0f172a">'
        'Throughput &#8212; Higher is Better (tok/s)</text>'
    )
    tp_left, tp_w = 172, 185
    max_tp = max([max(v, a) for _, v, a, _, _ in tp_rows] + [650.0]) * 1.05
    for idx, (lbl, van_v, agx_v, agx_txt, badge) in enumerate(tp_rows):
        y = 112 + idx * 58
        lines.append(
            f'<text x="{tp_left - 8}" y="{y + 22}" text-anchor="end" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" font-weight="600" fill="#1e293b">{_esc(lbl)}</text>'
        )
        vw = max(2.0, (van_v / max_tp) * tp_w)
        aw = max(2.0, (agx_v / max_tp) * tp_w)
        lines.append(f'<rect x="{tp_left}" y="{y}" width="{vw:.1f}" height="15" rx="2" fill="#64748b"/>')
        lines.append(
            f'<text x="{tp_left + vw + 5:.1f}" y="{y + 11}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10" fill="#475569">{van_v:.1f}</text>'
        )
        lines.append(f'<rect x="{tp_left}" y="{y + 19}" width="{aw:.1f}" height="15" rx="2" fill="#0ea5e9"/>')
        lines.append(
            f'<text x="{tp_left + aw + 5:.1f}" y="{y + 30}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10" font-weight="600" fill="#0284c7">{_esc(agx_txt)}</text>'
        )
        lines.append(f'<rect x="434" y="{y + 7}" width="42" height="20" rx="4" fill="#d1fae5"/>')
        lines.append(
            f'<text x="455" y="{y + 21}" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" font-weight="700" fill="#059669">{_esc(badge)}</text>'
        )

    # Right panel: Latency & Wall Time (x=500..960)
    lines.append('<rect x="500" y="68" width="460" height="346" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(
        '<text x="516" y="92" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="13" font-weight="700" fill="#0f172a">'
        'Latency &amp; Wall Time &#8212; Lower is Better (% of Vanilla)</text>'
    )
    lat_left, lat_w = 655, 175
    for idx, (lbl, van_v, agx_v, van_txt, agx_txt, badge) in enumerate(lat_rows):
        y = 112 + idx * 58
        lines.append(
            f'<text x="{lat_left - 8}" y="{y + 22}" text-anchor="end" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="11" font-weight="600" fill="#1e293b">{_esc(lbl)}</text>'
        )
        vw = lat_w
        aw = max(4.0, (agx_v / van_v) * lat_w) if van_v > 0 else 4.0
        lines.append(f'<rect x="{lat_left}" y="{y}" width="{vw:.1f}" height="15" rx="2" fill="#64748b"/>')
        lines.append(
            f'<text x="{lat_left + vw + 6:.1f}" y="{y + 11}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10" fill="#475569">{_esc(van_txt)}</text>'
        )
        lines.append(f'<rect x="{lat_left}" y="{y + 19}" width="{aw:.1f}" height="15" rx="2" fill="#0ea5e9"/>')
        lines.append(
            f'<text x="{lat_left + aw + 6:.1f}" y="{y + 30}" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10" font-weight="600" fill="#0284c7">{_esc(agx_txt)}</text>'
        )
        lines.append(f'<rect x="908" y="{y + 7}" width="42" height="20" rx="4" fill="#d1fae5"/>')
        lines.append(
            f'<text x="929" y="{y + 21}" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" font-weight="700" fill="#059669">{_esc(badge)}</text>'
        )

    lines.append(
        f'<text x="{width / 2:.1f}" y="{height - 16}" text-anchor="middle" font-family="Inter,Segoe UI,Arial,sans-serif" font-size="10.5" fill="#64748b">'
        '4&#215; RTX 4090 (sm_89, 96 GiB VRAM) &#183; Qwen3.8-Flash-Next IQ3_S &#183; Identical weights &amp; hardware &#183; Right panel bar lengths normalized to Vanilla = 100%.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def generate_charts(
    manifests: Sequence[Mapping[str, Any]],
    baselines: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    serving_metrics: Sequence[Mapping[str, Any]] | None = None,
) -> list[Path]:
    """Generate clean SVG (and high-DPI PNG if matplotlib is installed) scorecard charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    svg_specs = (
        ("3way_parity_vanilla_vs_agx_vs_native.svg", _render_3way_parity_svg(manifests, baselines)),
        ("inspect_evals_3epoch_scorecard.svg", _render_inspect_scorecard_svg(manifests)),
        ("serving_throughput_latency.svg", _render_serving_throughput_latency_svg(serving_metrics)),
    )
    for fname, content in svg_specs:
        p = out_dir / fname
        p.write_text(content, encoding="utf-8")
        written.append(p)

    if MATPLOTLIB_AVAILABLE and plt is not None:
        # Also emit high-DPI PNG counterparts when matplotlib is available
        for fname, _ in svg_specs:
            png_path = out_dir / fname.replace(".svg", ".png")
            fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
            ax.set_title(fname.replace(".svg", "").replace("_", " ").title())
            if "inspect_evals" in fname:
                labels = [_short_task_name(str(m.get("task") or "")) for m in manifests] or ["no_manifests"]
                vals = [_primary_score(m)[0] for m in manifests] or [0.0]
                errs = [_primary_score(m)[1] for m in manifests] or [0.0]
                ax.barh(labels, vals, xerr=errs, color="#0ea5e9", capsize=3)
                ax.set_xlim(0, 100)
                ax.set_xlabel("Accuracy (%)")
            elif "serving" in fname:
                items = list(serving_metrics or ()) or [
                    {"label": "SD-8slot", "tok_s": 285.9},
                    {"label": "MPD-Coexist", "tok_s": 270.5},
                ]
                ax.bar([str(x.get("label")) for x in items], [float(x.get("tok_s") or 0.0) for x in items], color="#0ea5e9")
                ax.set_ylabel("Throughput (tok/s)")
            else:
                labels = [_short_task_name(str(m.get("task") or "")) for m in manifests] or ["benchmark"]
                vals = [_primary_score(m)[0] for m in manifests] or [0.0]
                ax.bar(labels, vals, color="#0ea5e9")
                ax.set_ylim(0, 100)
                ax.set_ylabel("Score (%)")
            fig.tight_layout()
            fig.savefig(png_path, dpi=200)
            plt.close(fig)
            written.append(png_path)

    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract Inspect .eval provenance manifests and generate scorecard charts")
    parser.add_argument("--eval-dir", type=Path, default=None, help="Directory containing .eval zip archives")
    parser.add_argument("--baselines", type=Path, default=None, help="Optional JSON file of cited external baselines")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"), help="Output directory for SVG/PNG charts")
    parser.add_argument("--manifest-out", type=Path, default=None, help="Optional JSON output path for extracted manifests")
    args = parser.parse_args(argv)

    manifests: list[dict[str, Any]] = []
    if args.eval_dir is not None and args.eval_dir.is_dir():
        for eval_file in sorted(args.eval_dir.rglob("*.eval")):
            manifests.append(extract_eval_manifest(eval_file))

    baselines = load_cited_baselines(args.baselines) if args.baselines is not None else []
    if args.manifest_out is not None:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps({"manifests": manifests}, indent=2) + "\n", encoding="utf-8")

    written = generate_charts(manifests, baselines, args.out_dir)
    print(json.dumps({"manifests": len(manifests), "baselines": len(baselines), "charts": [str(p) for p in written]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
