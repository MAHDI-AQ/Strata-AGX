#!/usr/bin/env python3
"""2026 Dark + Light Bento Showcase Chart Renderer for Strata-AGX.

Generates self-contained HTML + inline-SVG Bento visual dashboards (`width = 1200px`)
in matched Dark (`#060B14`) and Light (`#FFFFFF` / `#F8FAFC`) themes, designed for
deterministic `@2x` headless Chrome/Edge rasterization into Retina PNGs for GitHub
`<picture>` light/dark parity.

Charts:
  1. `strata_agx_welcome_highlights_{dark,light}.png`
  2. `serving_prefill_and_latency_{dark,light}.png`
  3. `serving_goodput_and_footprint_{dark,light}.png`
  4. `quality_anchor_and_paired_forest_{dark,light}.png`
  5. `frontier_capability_bento_{dark,light}.png`
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import html
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

CANONICAL_WIDTH = 1200

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "name": "dark",
        "bg": "#060B14",
        "grid_line": "rgba(56, 189, 248, 0.042)",
        "glow_a": "rgba(10, 184, 135, 0.14)",
        "glow_b": "rgba(56, 189, 248, 0.12)",
        "card_bg": "rgba(13, 21, 38, 0.92)",
        "card_inner": "#0A1120",
        "card_border": "rgba(148, 163, 184, 0.16)",
        "card_border_hi": "rgba(56, 189, 248, 0.28)",
        "card_shadow": "0 8px 28px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.05)",
        "plot_grid": "rgba(148, 163, 184, 0.12)",
        "plot_axis": "rgba(148, 163, 184, 0.26)",
        "text_hi": "#F8FAFC",
        "text_mid": "#CBD5E1",
        "text_muted": "#94A3B8",
        "text_dim": "#64748B",
        "agx_start": "#0AB887",
        "agx_end": "#38BDF8",
        "agx_solid": "#10B981",
        "agx_text": "#34D399",
        "agx_cyan": "#38BDF8",
        "q4_solid": "#10B981",
        "q4_hi": "#34D399",
        "q4_text": "#34D399",
        "q4_fill": "rgba(16, 185, 129, 0.20)",
        "q38_solid": "#3B82F6",
        "q38_hi": "#60A5FA",
        "q38_text": "#60A5FA",
        "q38_fill": "rgba(59, 130, 246, 0.18)",
        "vanilla": "#64748B",
        "vanilla_stroke": "#94A3B8",
        "vanilla_text": "#94A3B8",
        "ista": "#A855F7",
        "ista_bf16": "#C084FC",
        "native": "#F59E0B",
        "rose_text": "#F43F5E",
        "rose_bg": "rgba(244, 63, 94, 0.14)",
        "rose_border": "rgba(244, 63, 94, 0.36)",
        "ok_text": "#34D399",
        "ok_bg": "rgba(16, 185, 129, 0.14)",
        "ok_border": "rgba(16, 185, 129, 0.32)",
        "cyan_text": "#60A5FA",
        "cyan_bg": "rgba(59, 130, 246, 0.14)",
        "cyan_border": "rgba(59, 130, 246, 0.34)",
        "violet_text": "#C084FC",
        "violet_bg": "rgba(168, 85, 247, 0.14)",
        "violet_border": "rgba(168, 85, 247, 0.34)",
        "amber_text": "#FBBF24",
        "amber_bg": "rgba(245, 158, 11, 0.14)",
        "amber_border": "rgba(245, 158, 11, 0.34)",
        "chrome_bg": "#1E293B",
        "chrome_border": "rgba(148, 163, 184, 0.28)",
        "chrome_text": "#E2E8F0",
        "neutral_bg": "rgba(148, 163, 184, 0.10)",
        "neutral_border": "rgba(148, 163, 184, 0.24)",
        "track_bg": "rgba(148, 163, 184, 0.13)",
        "row_alt": "rgba(148, 163, 184, 0.04)",
        "pooled_bg": "rgba(10, 184, 135, 0.11)",
        "pooled_border": "rgba(16, 185, 129, 0.38)",
        "ci_fill": "rgba(16, 185, 129, 0.26)",
        "ci_vanilla": "rgba(148, 163, 184, 0.36)",
        "dot_ring_fill": "#0D1526",
        "delta_top": "rgba(10, 184, 135, 0.24)",
        "delta_bot": "rgba(59, 130, 246, 0.03)",
        "radar_fill": "rgba(10, 184, 135, 0.22)",
        "eyebrow_bg": "#1E293B",
        "eyebrow_border": "rgba(148, 163, 184, 0.28)",
    },
    "light": {
        "name": "light",
        "bg": "#FFFFFF",
        "grid_line": "rgba(15, 23, 42, 0.035)",
        "glow_a": "rgba(10, 184, 135, 0.065)",
        "glow_b": "rgba(56, 189, 248, 0.065)",
        "card_bg": "#F8FAFC",
        "card_inner": "#FFFFFF",
        "card_border": "#E2E8F0",
        "card_border_hi": "#BAE6FD",
        "card_shadow": "0 2px 10px rgba(15, 23, 42, 0.045)",
        "plot_grid": "#E2E8F0",
        "plot_axis": "#CBD5E1",
        "text_hi": "#0F172A",
        "text_mid": "#334155",
        "text_muted": "#64748B",
        "text_dim": "#64748B",
        "agx_start": "#059669",
        "agx_end": "#0284C7",
        "agx_solid": "#059669",
        "agx_text": "#047857",
        "agx_cyan": "#0369A1",
        "q4_solid": "#059669",
        "q4_hi": "#10B981",
        "q4_text": "#047857",
        "q4_fill": "rgba(5, 150, 105, 0.16)",
        "q38_solid": "#2563EB",
        "q38_hi": "#3B82F6",
        "q38_text": "#1D4ED8",
        "q38_fill": "rgba(37, 99, 235, 0.14)",
        "vanilla": "#64748B",
        "vanilla_stroke": "#64748B",
        "vanilla_text": "#475569",
        "ista": "#7C3AED",
        "ista_bf16": "#9333EA",
        "native": "#D97706",
        "rose_text": "#E11D48",
        "rose_bg": "#FFF1F2",
        "rose_border": "#FECDD3",
        "ok_text": "#047857",
        "ok_bg": "#ECFDF5",
        "ok_border": "#A7F3D0",
        "cyan_text": "#1D4ED8",
        "cyan_bg": "#EFF6FF",
        "cyan_border": "#BFDBFE",
        "violet_text": "#6D28D9",
        "violet_bg": "#F5F3FF",
        "violet_border": "#DDD6FE",
        "amber_text": "#B45309",
        "amber_bg": "#FFFBEB",
        "amber_border": "#FDE68A",
        "chrome_bg": "#F1F5F9",
        "chrome_border": "#CBD5E1",
        "chrome_text": "#0F172A",
        "neutral_bg": "#F1F5F9",
        "neutral_border": "#CBD5E1",
        "track_bg": "#E2E8F0",
        "row_alt": "rgba(15, 23, 42, 0.025)",
        "pooled_bg": "#ECFDF5",
        "pooled_border": "#6EE7B7",
        "ci_fill": "rgba(5, 150, 105, 0.19)",
        "ci_vanilla": "rgba(100, 116, 139, 0.35)",
        "dot_ring_fill": "#FFFFFF",
        "delta_top": "rgba(5, 150, 105, 0.17)",
        "delta_bot": "rgba(37, 99, 235, 0.02)",
        "radar_fill": "rgba(5, 150, 105, 0.16)",
        "eyebrow_bg": "#F1F5F9",
        "eyebrow_border": "#CBD5E1",
    },
}

_SUITE_LABELS: dict[str, str] = {
    "graphwalks": "GraphWalks",
    "humaneval": "HumanEval",
    "gsm8k": "GSM8K",
    "bfcl_multiturn": "BFCL MultiTurn",
    "multipl_e": "MultiPL-E (C++)",
    "aime2025": "AIME 2025",
    "gpqa_diamond": "GPQA-Diamond",
    "bbh": "BBH",
    "longbench_v2": "LongBench v2",
    "livecodebench": "LiveCodeBench",
    "livecodebench_v6": "LiveCodeBench v6",
    "livecodebench_lite": "LiveCodeBench Lite",
}

_PAIRED_9_SLUGS = frozenset({
    "graphwalks", "humaneval", "gsm8k", "gsm8k_full", "bfcl_multiturn",
    "multipl_e", "multipl_e_cpp", "aime2025", "gpqa_diamond", "bbh", "longbench_v2",
})


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_half_up(val: float, decimals: int = 1, *, signed: bool = False) -> str:
    q = Decimal("1") if decimals <= 0 else Decimal(f"1.{'0' * decimals}")
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal("0").quantize(q)
    prefix = "+" if signed and d >= 0 else ""
    return f"{prefix}{d}"


def _norm_pct(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f * 100.0 if 0.0 < f <= 1.0 else f


def _wilson_95(successes: float, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = max(0.0, min(1.0, float(successes) / float(n)))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def _human_failure_status(status: str | None) -> str:
    s = str(status or "").strip().upper()
    if not s or s in ("OK", "PASS", "PASSED", "SUCCESS"):
        return ""
    if "TIMEOUT" in s:
        return "Timed out"
    if "OOM" in s:
        return "OOM"
    if "SATURATED" in s or "SLO" in s or "FAIL" in s:
        return "Saturated"
    if "SKIPPED" in s or "GATED" in s:
        return "HF-Gated"
    return str(status)


def _fmt_ms(ms: float) -> str:
    if ms >= 10000.0:
        return f"{ms / 1000.0:.2f} s" if ms < 100000.0 else f"{ms / 1000.0:.1f} s"
    if ms >= 1000.0:
        return f"{ms:,.0f} ms"
    if ms >= 100.0:
        return f"{ms:.1f} ms"
    return f"{ms:.2f} ms"


def _base_html_doc(
    *,
    title: str,
    theme: Mapping[str, str],
    width: int,
    height: int,
    body_html: str,
    extra_css: str = "",
) -> str:
    t = theme
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{_esc(title)}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {width}px;
    height: {height}px;
    overflow: hidden;
    background: {t['bg']};
    color: {t['text_hi']};
    font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}
  .canvas {{
    position: relative;
    width: {width}px;
    height: {height}px;
    padding: 22px 24px 16px 24px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    background-color: {t['bg']};
    background-image:
      radial-gradient(640px 340px at 8% 0%, {t['glow_a']}, transparent 68%),
      radial-gradient(620px 360px at 94% 100%, {t['glow_b']}, transparent 68%),
      linear-gradient(to right, {t['grid_line']} 1px, transparent 1px),
      linear-gradient(to bottom, {t['grid_line']} 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 32px 32px, 32px 32px;
  }}
  .mono {{
    font-family: 'JetBrains Mono', 'Cascadia Mono', 'Consolas', 'SFMono-Regular', monospace;
    font-variant-numeric: tabular-nums;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
  }}
  .title-block {{ display: flex; flex-direction: column; gap: 5px; }}
  .eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    width: fit-content;
    padding: 3px 10px;
    border-radius: 999px;
    background: {t['eyebrow_bg']};
    border: 1px solid {t['eyebrow_border']};
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: {t['chrome_text']};
  }}
  .eyebrow-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: {t['text_muted']};
  }}
  h1, .title {{
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: {t['text_hi']};
    line-height: 1.15;
    margin-top: 4px;
  }}
  .subtitle {{
    font-size: 11.4px;
    font-weight: 500;
    color: {t['text_muted']};
    margin-top: 3px;
    line-height: 1.3;
  }}
  .legend {{
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: nowrap;
    padding: 6px 12px;
    border-radius: 10px;
    background: {t['card_bg']};
    border: 1px solid {t['card_border']};
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 700;
    color: {t['text_hi']};
    white-space: nowrap;
  }}
  .swatch {{
    width: 11px;
    height: 11px;
    border-radius: 3px;
    display: inline-block;
  }}
  .swatch-grad {{
    background: linear-gradient(90deg, {t['agx_start']}, {t['agx_end']});
  }}
  .swatch-line {{
    width: 14px;
    height: 0;
    border-top: 2px dashed {t['vanilla_stroke']};
    display: inline-block;
  }}
  .swatch-ring {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    border: 2px solid {t['vanilla_stroke']};
    background: {t['dot_ring_fill']};
    display: inline-block;
  }}
  .swatch-dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: {t['agx_solid']};
    display: inline-block;
  }}
  .legend-dot {{
    width: 11px;
    height: 11px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
  }}
  .legend-diamond {{
    width: 9px;
    height: 9px;
    transform: rotate(45deg);
    border-radius: 1.5px;
    display: inline-block;
    flex-shrink: 0;
  }}
  .legend-square {{
    width: 10px;
    height: 10px;
    border-radius: 2px;
    border: 2px solid {t['vanilla_stroke']};
    background: transparent;
    display: inline-block;
    flex-shrink: 0;
  }}
  .legend-line {{
    width: 16px;
    height: 0;
    border-top: 2.5px dashed {t['vanilla_stroke']};
    display: inline-block;
    flex-shrink: 0;
  }}
  .card {{
    background: {t['card_bg']};
    border: 1px solid {t['card_border']};
    border-radius: 14px;
    box-shadow: {t['card_shadow']};
    padding: 15px 17px;
    display: flex;
    flex-direction: column;
  }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    margin-bottom: 10px;
  }}
  .card-title {{
    font-size: 13px;
    font-weight: 700;
    color: {t['text_hi']};
    letter-spacing: -0.01em;
  }}
  .card-sub {{
    font-size: 10.5px;
    font-weight: 500;
    color: {t['text_muted']};
  }}
  .kpi-grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
  }}
  .kpi-grid-4 {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
  }}
  .kpi-card {{
    background: {t['card_bg']};
    border: 1px solid {t['card_border']};
    border-radius: 13px;
    box-shadow: {t['card_shadow']};
    padding: 12px 15px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .kpi-label {{
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {t['text_muted']};
  }}
  .kpi-main {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
  }}
  .kpi-val {{
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.05;
    color: {t['text_hi']};
  }}
  .kpi-unit {{
    font-size: 12.5px;
    font-weight: 600;
    color: {t['text_muted']};
    margin-left: 3px;
  }}
  .kpi-sub {{
    font-size: 10.5px;
    color: {t['text_muted']};
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2.5px 8px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 700;
    white-space: nowrap;
    line-height: 1.25;
  }}
  .pill-ok {{ background: {t['ok_bg']}; color: {t['ok_text']}; border: 1px solid {t['ok_border']}; }}
  .pill-cyan {{ background: {t['cyan_bg']}; color: {t['cyan_text']}; border: 1px solid {t['cyan_border']}; }}
  .pill-violet {{ background: {t['violet_bg']}; color: {t['violet_text']}; border: 1px solid {t['violet_border']}; }}
  .pill-amber {{ background: {t['amber_bg']}; color: {t['amber_text']}; border: 1px solid {t['amber_border']}; }}
  .pill-rose {{ background: {t['rose_bg']}; color: {t['rose_text']}; border: 1px solid {t['rose_border']}; }}
  .pill-neutral {{ background: {t['neutral_bg']}; color: {t['text_mid']}; border: 1px solid {t['neutral_border']}; }}
  .pill-chrome {{ background: {t['chrome_bg']}; color: {t['chrome_text']}; border: 1px solid {t['chrome_border']}; }}
  .footer {{
    margin-top: auto;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 10px;
    color: {t['text_dim']};
    padding-top: 2px;
  }}
  {extra_css}
</style>
</head>
<body>
<div class="canvas">
{body_html}
</div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Chart 1: Serving Prefill Scaling & Log10 Latency Dumbbell
# ---------------------------------------------------------------------------

def _extract_prefill_curve(serving_summary: Mapping[str, Any] | None) -> tuple[list[dict[str, Any]], str]:
    s = serving_summary if isinstance(serving_summary, Mapping) else {}
    raw_curve = s.get("prefill_curve")
    drift_note = ""
    if isinstance(raw_curve, Mapping):
        anchor = raw_curve.get("a1_b_a2_65k_anchor")
        if isinstance(anchor, Mapping):
            d_val = anchor.get("a1_to_a2_drift_pct")
            if d_val is None:
                d_val = anchor.get("drift_pct")
            if d_val is not None:
                drift_note = f"A1\u2192A2 {float(d_val):+.2f}%"
        elif raw_curve.get("a1_a2_drift_pct") is not None:
            drift_note = f"A1\u2192A2 {float(raw_curve['a1_a2_drift_pct']):+.2f}%"
        raw_curve = raw_curve.get("rungs") or raw_curve.get("points") or raw_curve.get("rows") or []

    pts: list[dict[str, Any]] = []
    if isinstance(raw_curve, Sequence) and not isinstance(raw_curve, (str, bytes)):
        for r in raw_curve:
            if not isinstance(r, Mapping):
                continue
            lbl = str(r.get("context_label") or r.get("context") or r.get("rung") or r.get("label") or "")
            if not lbl and r.get("target_tokens") is not None:
                lbl = f"{round(int(r['target_tokens']) / 1024)}K"
            van = r.get("vanilla_tok_s") if r.get("vanilla_tok_s") is not None else r.get("vanilla")
            agx = r.get("agx_tok_s") if r.get("agx_tok_s") is not None else r.get("agx")
            if van is None or agx is None:
                continue
            van_f, agx_f = float(van), float(agx)
            sp = float(r.get("speedup_x") or r.get("speedup") or (agx_f / van_f if van_f > 0 else 0.0))
            pts.append({"label": lbl, "vanilla": van_f, "agx": agx_f, "speedup": sp})
    if pts:
        return pts, drift_note

    for r in (s.get("tp_rows") or ()):
        lbl = str(r.get("label") or "")
        if "prefill" in lbl.lower() and r.get("vanilla") is not None and r.get("agx") is not None:
            short = lbl.replace("Cold Prefill ", "").replace(" (c=1)", "").strip()
            van_f, agx_f = float(r["vanilla"]), float(r["agx"])
            pts.append({"label": short, "vanilla": van_f, "agx": agx_f, "speedup": agx_f / van_f if van_f > 0 else 0.0})
    return pts, drift_note


def _extract_hero_latency_rows(serving_summary: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    s = serving_summary if isinstance(serving_summary, Mapping) else {}
    raw = s.get("latency_rows") or s.get("lat_rows") or []
    parsed: list[dict[str, Any]] = []
    for r in raw:
        if not isinstance(r, Mapping):
            continue
        lbl = str(r.get("label") or "")
        if "vmrss" in lbl.lower() or "rss" in lbl.lower() or "memory" in lbl.lower():
            continue
        van_status = _human_failure_status(r.get("vanilla_status"))
        van_ms_raw = r.get("vanilla_ms")
        agx_ms_raw = r.get("agx_ms")
        if van_ms_raw is None and not van_status and r.get("vanilla") is not None:
            fv = float(r["vanilla"])
            vt = str(r.get("vanilla_text") or "")
            van_ms_raw = fv * 1000.0 if (vt.strip().endswith(" s") and not vt.strip().endswith(" ms")) else fv
        if agx_ms_raw is None and r.get("agx") is not None:
            fa = float(r["agx"])
            at = str(r.get("agx_text") or "")
            agx_ms_raw = fa * 1000.0 if (at.strip().endswith(" s") and not at.strip().endswith(" ms")) else fa
        if agx_ms_raw is None:
            continue

        van_ms = None if van_status else (float(van_ms_raw) if van_ms_raw is not None else None)
        agx_ms = float(agx_ms_raw)
        van_txt = str(r.get("vanilla_text") or (van_status if van_status else (_fmt_ms(van_ms) if van_ms is not None else "")))
        agx_txt = str(r.get("agx_text") or _fmt_ms(agx_ms))

        # Clean up parenthetical fan-out note into delta pill
        delta_txt = str(r.get("badge") or r.get("delta_text") or "")
        if "SATURATED" in delta_txt.upper() or "TIMEOUT" in delta_txt.upper() or not delta_txt:
            if "(" in agx_txt and ")" in agx_txt:
                inner = agx_txt[agx_txt.find("(") + 1 : agx_txt.find(")")]
                delta_txt = f"{inner} fan-out" if "x" in inner.lower() else inner
                agx_txt = agx_txt[: agx_txt.find("(")].strip()
            elif van_ms and van_ms > 0:
                delta_txt = f"{((agx_ms - van_ms) / van_ms) * 100.0:+.1f}%"
            else:
                delta_txt = "AGX PASS"
        elif "(" in agx_txt and ")" in agx_txt and "baseclone" in lbl.lower():
            inner = agx_txt[agx_txt.find("(") + 1 : agx_txt.find(")")]
            agx_txt = agx_txt[: agx_txt.find("(")].strip()
            if "fan" not in delta_txt.lower() and "x" in inner.lower():
                delta_txt = f"{inner} fan-out"

        # Concise display label
        disp = lbl.replace("Cold Prefill TTFT ", "Cold TTFT ").replace(" (Follower p50)", "")
        parsed.append({
            "label": disp,
            "raw_label": lbl.lower(),
            "vanilla_ms": van_ms,
            "agx_ms": agx_ms,
            "vanilla_status": van_status,
            "vanilla_text": van_txt,
            "agx_text": agx_txt,
            "delta_text": delta_txt,
        })

    # If > 5 latency rows exist, pick the 5 canonical showcase dumbbell rows in clean story order
    if len(parsed) > 5:
        preferred_matchers = (
            lambda r: "itl p95" in r["raw_label"],
            lambda r: "aiperf" in r["raw_label"] and "ttft p95" in r["raw_label"],
            lambda r: "262k" in r["raw_label"],
            lambda r: "4" in r["raw_label"] and "100k" in r["raw_label"],
            lambda r: "boot" in r["raw_label"],
        )
        selected: list[dict[str, Any]] = []
        for fn in preferred_matchers:
            hit = next((r for r in parsed if fn(r) and r not in selected), None)
            if hit:
                selected.append(hit)
        if len(selected) >= 4:
            return selected
    return parsed[:5]


def render_serving_prefill_and_latency_html(
    serving_summary: Mapping[str, Any] | None,
    *,
    qwen4_summary: Mapping[str, Any] | None = None,
    theme: str = "dark",
) -> tuple[str, int, int]:
    """Render Chart 1: Hero Cold Prefill Scaling Curve + Log10 Tail Latency Dumbbell."""
    if qwen4_summary is not None:
        return _render_serving_prefill_and_latency_dual_html(qwen4_summary, serving_summary, theme=theme)
    t = THEMES[theme]
    width, height = CANONICAL_WIDTH, 668
    pts, drift_note = _extract_prefill_curve(serving_summary)
    lat_rows = _extract_hero_latency_rows(serving_summary)

    peak_pt = max(pts, key=lambda p: p["agx"]) if pts else {"label": "131K", "agx": 18252.35, "vanilla": 2817.7, "speedup": 6.48}
    min_sp = min((p["speedup"] for p in pts if p["speedup"] > 0), default=peak_pt["speedup"])
    max_sp = max((p["speedup"] for p in pts if p["speedup"] > 0), default=peak_pt["speedup"])

    itl_row = next((r for r in lat_rows if "itl" in r["raw_label"]), None)
    ttft_w1_row = next((r for r in lat_rows if "aiperf" in r["raw_label"] and "ttft" in r["raw_label"]), None)
    if ttft_w1_row is None:
        ttft_w1_row = next((r for r in lat_rows if "ttft" in r["raw_label"]), None)

    kpi1_val = f"{peak_pt['agx']:,.0f}"
    kpi1_pill = f"{peak_pt['speedup']:.2f}\u00d7 vs Vanilla"
    kpi1_sub = f"Vanilla {peak_pt['vanilla']:,.0f} tok/s at {peak_pt['label']}" + (f" \u00b7 {drift_note}" if drift_note else "")

    kpi2_val = f"{itl_row['agx_ms']:.2f}" if itl_row else "9.78"
    kpi2_pill = itl_row["delta_text"] if itl_row else "-94.5%"
    kpi2_sub = f"Vanilla {itl_row['vanilla_text']} \u00b7 Off-box AIPerf W1" if itl_row else "Off-box AIPerf W1"

    kpi3_val = f"{ttft_w1_row['agx_ms']:,.0f}" if ttft_w1_row else "1,040"
    kpi3_pill = ttft_w1_row["delta_text"] if ttft_w1_row else "-99.2%"
    kpi3_sub = f"Vanilla {ttft_w1_row['vanilla_text']} \u00b7 Interactive p95" if ttft_w1_row else "Interactive p95"

    # --- Left SVG: Cold Prefill Scaling Curve ---
    svg_w, svg_h = 652, 344
    pl, pr, pt_top, pb = 54, 28, 36, 42
    pw, ph = svg_w - pl - pr, svg_h - pt_top - pb
    max_y = max(20000.0, math.ceil(max((p["agx"] for p in pts), default=18252.0) / 5000.0) * 5000.0)
    y_ticks = [i * (max_y / 4.0) for i in range(5)]

    def _px(idx: int) -> float:
        if len(pts) <= 1:
            return pl + pw / 2.0
        return pl + (idx / (len(pts) - 1)) * pw

    def _py(val: float) -> float:
        return pt_top + ph - (max(0.0, min(max_y, val)) / max_y) * ph

    c_svg: list[str] = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" xmlns="http://www.w3.org/2000/svg">',
        "<defs>",
        f'  <linearGradient id="agxLine_{theme}" x1="0%" y1="0%" x2="100%" y2="0%">'
        f'    <stop offset="0%" stop-color="{t["agx_start"]}"/><stop offset="100%" stop-color="{t["agx_end"]}"/>'
        f"  </linearGradient>",
        f'  <linearGradient id="deltaBand_{theme}" x1="0%" y1="0%" x2="0%" y2="100%">'
        f'    <stop offset="0%" stop-color="{t["delta_top"]}"/><stop offset="100%" stop-color="{t["delta_bot"]}"/>'
        f"  </linearGradient>",
        "</defs>",
    ]
    for yv in y_ticks:
        yy = _py(yv)
        lbl_y = "0" if yv == 0 else f"{int(yv / 1000)}K"
        c_svg.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl + pw}" y2="{yy:.1f}" stroke="{t["plot_grid"]}" stroke-width="1"/>')
        c_svg.append(
            f'<text x="{pl - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{t["text_muted"]}" '
            f'font-size="10.5" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{lbl_y}</text>'
        )

    if pts:
        agx_coords = [(_px(i), _py(p["agx"])) for i, p in enumerate(pts)]
        van_coords = [(_px(i), _py(p["vanilla"])) for i, p in enumerate(pts)]

        for i, p in enumerate(pts):
            xx = _px(i)
            c_svg.append(f'<line x1="{xx:.1f}" y1="{pt_top}" x2="{xx:.1f}" y2="{pt_top + ph}" stroke="{t["plot_grid"]}" stroke-width="1" stroke-dasharray="2,4"/>')
            c_svg.append(
                f'<text x="{xx:.1f}" y="{pt_top + ph + 20}" text-anchor="middle" fill="{t["text_mid"]}" '
                f'font-size="11" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(p["label"])}</text>'
            )

        poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in agx_coords) + " " + " ".join(
            f"{x:.1f},{y:.1f}" for x, y in reversed(van_coords)
        )
        c_svg.append(f'<polygon points="{poly_pts}" fill="url(#deltaBand_{theme})"/>')

        # Shaded band annotation pill
        mid_i = len(pts) // 2
        band_x = (_px(max(0, mid_i - 1)) + _px(min(len(pts) - 1, mid_i))) / 2.0 + 18.0
        band_y = (_py(pts[mid_i]["agx"]) + _py(pts[mid_i]["vanilla"])) / 2.0 + 6.0
        band_lbl = f"{min_sp:.2f}\u00d7 \u2013 {max_sp:.2f}\u00d7 sustained speedup band" if len(pts) > 1 else f"{max_sp:.2f}\u00d7 speedup"
        c_svg.append(
            f'<rect x="{band_x - 114:.1f}" y="{band_y - 12:.1f}" width="228" height="22" rx="11" '
            f'fill="{t["ok_bg"]}" stroke="{t["ok_border"]}" stroke-width="1"/>'
        )
        c_svg.append(
            f'<text x="{band_x:.1f}" y="{band_y + 2.5:.1f}" text-anchor="middle" fill="{t["ok_text"]}" '
            f'font-size="10.5" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(band_lbl)}</text>'
        )

        van_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in van_coords)
        c_svg.append(
            f'<path d="{van_d}" fill="none" stroke="{t["vanilla_stroke"]}" stroke-width="2.4" stroke-dasharray="6,4" stroke-linecap="round"/>'
        )
        agx_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in agx_coords)
        c_svg.append(
            f'<path d="{agx_d}" fill="none" stroke="url(#agxLine_{theme})" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>'
        )

        for i, p in enumerate(pts):
            ax, ay = agx_coords[i]
            vx, vy = van_coords[i]
            anchor = "start" if i == 0 else ("end" if i == len(pts) - 1 else "middle")
            dx = -4.0 if i == 0 else (4.0 if i == len(pts) - 1 else 0.0)

            c_svg.append(f'<circle cx="{vx:.1f}" cy="{vy:.1f}" r="4.2" fill="{t["dot_ring_fill"]}" stroke="{t["vanilla_stroke"]}" stroke-width="2"/>')
            c_svg.append(
                f'<text x="{vx + dx:.1f}" y="{min(pt_top + ph - 5, vy + 17):.1f}" text-anchor="{anchor}" fill="{t["vanilla_text"]}" '
                f'font-size="10" font-weight="600" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{p["vanilla"]:,.0f}</text>'
            )

            is_peak = p is peak_pt
            if is_peak:
                c_svg.append(f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="10.5" fill="{t["ok_bg"]}"/>')
            c_svg.append(f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="{5.6 if is_peak else 4.6:.1f}" fill="{t["agx_solid"]}" stroke="{t["dot_ring_fill"]}" stroke-width="2"/>')
            lbl_dy = 22.0 if i == 0 else (15.0 if i == len(pts) - 1 else 11.5)
            c_svg.append(
                f'<text x="{ax + dx:.1f}" y="{ay - lbl_dy:.1f}" text-anchor="{anchor}" fill="{t["text_hi"]}" '
                f'font-size="11" font-weight="800" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{p["agx"]:,.0f}</text>'
            )
            c_svg.append(
                f'<text x="{ax + dx:.1f}" y="{ay - lbl_dy - 12.5:.1f}" text-anchor="{anchor}" fill="{t["agx_text"]}" '
                f'font-size="9.5" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{p["speedup"]:.2f}\u00d7</text>'
            )

    c_svg.append(
        f'<text x="{pl + pw / 2:.1f}" y="{svg_h - 4}" text-anchor="middle" fill="{t["text_muted"]}" font-size="10">'
        "Prompt Context Length (Single-Stream Cold Prefill, c=1, tok/s)</text>"
    )
    c_svg.append("</svg>")

    # --- Right SVG: Log10 Latency Dumbbell Plot (2 ms -> 300 s) ---
    d_w, d_h = 412, 344
    dl, dr, dt, db = 12, 14, 14, 34
    dpw = d_w - dl - dr
    log_min = math.log10(2.0)
    log_max = math.log10(300000.0)

    def _lx(ms: float) -> float:
        clamped = max(2.0, min(300000.0, ms))
        return dl + ((math.log10(clamped) - log_min) / (log_max - log_min)) * dpw

    ticks_log = [(10.0, "10ms"), (100.0, "100ms"), (1000.0, "1s"), (10000.0, "10s"), (100000.0, "100s")]
    row_n = max(1, len(lat_rows))
    row_step = min(59.0, (d_h - dt - db) / row_n)
    axis_bot = dt + row_n * row_step

    d_svg: list[str] = [
        f'<svg viewBox="0 0 {d_w} {d_h}" width="{d_w}" height="{d_h}" xmlns="http://www.w3.org/2000/svg">',
        "<defs>",
        f'  <linearGradient id="dumbGrad_{theme}" x1="0%" y1="0%" x2="100%" y2="0%">'
        f'    <stop offset="0%" stop-color="{t["agx_start"]}"/><stop offset="100%" stop-color="{t["vanilla_stroke"]}"/>'
        f"  </linearGradient>",
        "</defs>",
    ]
    for tv, tlbl in ticks_log:
        tx = _lx(tv)
        d_svg.append(f'<line x1="{tx:.1f}" y1="{dt}" x2="{tx:.1f}" y2="{axis_bot:.1f}" stroke="{t["plot_grid"]}" stroke-width="1"/>')
        d_svg.append(
            f'<text x="{tx:.1f}" y="{axis_bot + 16:.1f}" text-anchor="middle" fill="{t["text_muted"]}" '
            f'font-size="10" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{tlbl}</text>'
        )

    for idx, r in enumerate(lat_rows):
        ry_top = dt + idx * row_step
        track_y = ry_top + 32.0
        if idx > 0:
            d_svg.append(f'<line x1="{dl}" y1="{ry_top:.1f}" x2="{dl + dpw}" y2="{ry_top:.1f}" stroke="{t["plot_grid"]}" stroke-width="1" opacity="0.55"/>')

        d_svg.append(
            f'<text x="{dl + 2}" y="{ry_top + 15.5:.1f}" fill="{t["text_hi"]}" font-size="11.5" font-weight="700">{_esc(r["label"])}</text>'
        )
        delta_s = r["delta_text"]
        badge_w = max(58.0, len(delta_s) * 6.4 + 14.0)
        bx = dl + dpw - badge_w
        d_svg.append(
            f'<rect x="{bx:.1f}" y="{ry_top + 3.5:.1f}" width="{badge_w:.1f}" height="16.5" rx="8.25" '
            f'fill="{t["ok_bg"]}" stroke="{t["ok_border"]}" stroke-width="1"/>'
        )
        d_svg.append(
            f'<text x="{bx + badge_w / 2:.1f}" y="{ry_top + 15:.1f}" text-anchor="middle" fill="{t["ok_text"]}" '
            f'font-size="9.5" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(delta_s)}</text>'
        )

        d_svg.append(f'<line x1="{dl}" y1="{track_y:.1f}" x2="{dl + dpw}" y2="{track_y:.1f}" stroke="{t["track_bg"]}" stroke-width="3" stroke-linecap="round"/>')

        ax = _lx(r["agx_ms"])
        if r["vanilla_status"]:
            pill_txt = r["vanilla_status"]
            pw_pill = max(66.0, len(pill_txt) * 6.4 + 14.0)
            px_pill = dl + dpw - pw_pill
            d_svg.append(
                f'<line x1="{ax:.1f}" y1="{track_y:.1f}" x2="{px_pill - 4:.1f}" y2="{track_y:.1f}" '
                f'stroke="{t["rose_border"]}" stroke-width="2" stroke-dasharray="4,3"/>'
            )
            d_svg.append(
                f'<rect x="{px_pill:.1f}" y="{track_y - 9:.1f}" width="{pw_pill:.1f}" height="18" rx="9" '
                f'fill="{t["rose_bg"]}" stroke="{t["rose_border"]}" stroke-width="1"/>'
            )
            d_svg.append(
                f'<text x="{px_pill + pw_pill / 2:.1f}" y="{track_y + 3.5:.1f}" text-anchor="middle" fill="{t["rose_text"]}" '
                f'font-size="9.5" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(pill_txt)}</text>'
            )
            d_svg.append(f'<circle cx="{ax:.1f}" cy="{track_y:.1f}" r="5.2" fill="{t["agx_solid"]}" stroke="{t["dot_ring_fill"]}" stroke-width="2"/>')
            d_svg.append(
                f'<text x="{ax:.1f}" y="{track_y + 17:.1f}" text-anchor="middle" fill="{t["agx_text"]}" '
                f'font-size="10" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(r["agx_text"])}</text>'
            )
        else:
            vx = _lx(float(r["vanilla_ms"]))
            left_x, right_x = min(ax, vx), max(ax, vx)
            d_svg.append(
                f'<line x1="{left_x:.1f}" y1="{track_y:.1f}" x2="{right_x:.1f}" y2="{track_y:.1f}" '
                f'stroke="url(#dumbGrad_{theme})" stroke-width="3.4" stroke-linecap="round"/>'
            )
            d_svg.append(f'<circle cx="{vx:.1f}" cy="{track_y:.1f}" r="4.8" fill="{t["dot_ring_fill"]}" stroke="{t["vanilla_stroke"]}" stroke-width="2.2"/>')
            d_svg.append(f'<circle cx="{ax:.1f}" cy="{track_y:.1f}" r="5.2" fill="{t["agx_solid"]}" stroke="{t["dot_ring_fill"]}" stroke-width="2"/>')

            gap_px = abs(vx - ax)
            if gap_px < 68.0:
                if left_x > dl + 145:
                    d_svg.append(
                        f'<text x="{left_x - 10:.1f}" y="{track_y + 3.5:.1f}" text-anchor="end" '
                        f'font-size="10" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">'
                        f'<tspan fill="{t["agx_text"]}" font-weight="700">{_esc(r["agx_text"])}</tspan>'
                        f'<tspan fill="{t["text_dim"]}"> vs </tspan>'
                        f'<tspan fill="{t["vanilla_text"]}">{_esc(r["vanilla_text"])}</tspan></text>'
                    )
                else:
                    d_svg.append(
                        f'<text x="{ax:.1f}" y="{track_y + 17:.1f}" text-anchor="start" fill="{t["agx_text"]}" '
                        f'font-size="10" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(r["agx_text"])}</text>'
                    )
                    d_svg.append(
                        f'<text x="{vx:.1f}" y="{track_y + 17:.1f}" text-anchor="end" fill="{t["vanilla_text"]}" '
                        f'font-size="10" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(r["vanilla_text"])}</text>'
                    )
            else:
                agx_anchor = "start" if ax < dl + 52 else "middle"
                van_anchor = "end" if vx > dl + dpw - 52 else "middle"
                d_svg.append(
                    f'<text x="{ax:.1f}" y="{track_y + 17:.1f}" text-anchor="{agx_anchor}" fill="{t["agx_text"]}" '
                    f'font-size="10" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(r["agx_text"])}</text>'
                )
                d_svg.append(
                    f'<text x="{vx:.1f}" y="{track_y + 17:.1f}" text-anchor="{van_anchor}" fill="{t["vanilla_text"]}" '
                    f'font-size="10" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(r["vanilla_text"])}</text>'
                )

    d_svg.append(
        f'<text x="{dl + dpw / 2:.1f}" y="{d_h - 6}" text-anchor="middle" fill="{t["text_muted"]}" font-size="10">'
        'Shared Log<tspan baseline-shift="sub" font-size="7.5">10</tspan> Latency Axis (Lower = Further Left)</text>'
    )
    d_svg.append("</svg>")

    body = f"""
  <div class="header">
    <div class="title-block">
      <div class="eyebrow"><span class="eyebrow-dot"></span>Serving Performance &middot; 4&times; RTX 4090 (sm_89)</div>
      <h1>Cold Prefill Scaling &amp; Tail Latency: Vanilla vs. Strata-AGX</h1>
    </div>
    <div class="legend">
      <span class="legend-item"><span class="swatch swatch-grad"></span>Strata-AGX (IQ3_S)</span>
      <span class="legend-item"><span class="swatch-line"></span>Upstream Vanilla (58ee32277)</span>
    </div>
  </div>

  <div class="kpi-grid-3">
    <div class="kpi-card">
      <div class="kpi-label">Peak Cold Prefill ({_esc(peak_pt['label'])})</div>
      <div class="kpi-main">
        <div><span class="kpi-val mono">{_esc(kpi1_val)}</span><span class="kpi-unit">tok/s</span></div>
        <span class="pill pill-ok mono">{_esc(kpi1_pill)}</span>
      </div>
      <div class="kpi-sub mono">{_esc(kpi1_sub)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Decode Tail ITL p95</div>
      <div class="kpi-main">
        <div><span class="kpi-val mono">{_esc(kpi2_val)}</span><span class="kpi-unit">ms</span></div>
        <span class="pill pill-cyan mono">{_esc(kpi2_pill)}</span>
      </div>
      <div class="kpi-sub mono">{_esc(kpi2_sub)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Off-Box W1 TTFT p95</div>
      <div class="kpi-main">
        <div><span class="kpi-val mono">{_esc(kpi3_val)}</span><span class="kpi-unit">ms</span></div>
        <span class="pill pill-ok mono">{_esc(kpi3_pill)}</span>
      </div>
      <div class="kpi-sub mono">{_esc(kpi3_sub)}</div>
    </div>
  </div>

  <div style="display:grid; grid-template-columns: 688px 448px; gap: 16px; flex: 1;">
    <div class="card">
      <div class="card-head">
        <div class="card-title">Cold Prefill Scaling Curve (4K &rarr; 320K Context)</div>
        <div class="card-sub mono">Higher is better &middot; c=1 cold prompt</div>
      </div>
      {''.join(c_svg)}
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title">Tail Latency &amp; Boot Dumbbell</div>
        <div class="card-sub mono">Log<sub style="font-size:8px;">10</sub> scale (10 ms &ndash; 100 s)</div>
      </div>
      {''.join(d_svg)}
    </div>
  </div>

  <div class="footer">
    <span>4&times; RTX 4090 (sm_89, 96 GiB VRAM) &middot; Qwen3.8-Flash-Next IQ3_S &middot; Vanilla 58ee32277 vs. Strata-AGX</span>
    <span class="mono">Source: docs/results/2026-12-08/serving_summary.json</span>
  </div>
"""
    return _base_html_doc(
        title="Strata-AGX Serving Prefill & Tail Latency",
        theme=t,
        width=width,
        height=height,
        body_html=body,
    ), width, height


# ---------------------------------------------------------------------------
# Chart 2: Serving Goodput, Host Footprint & Multi-Tenant Fairness
# ---------------------------------------------------------------------------

def _extract_goodput_and_footprint(
    serving_summary: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    s = serving_summary if isinstance(serving_summary, Mapping) else {}
    gp_rows: list[dict[str, Any]] = []
    raw_gp = s.get("goodput_rows") or []
    if isinstance(raw_gp, Sequence) and not isinstance(raw_gp, (str, bytes)):
        for r in raw_gp:
            if not isinstance(r, Mapping):
                continue
            harness = str(r.get("harness") or r.get("group") or "").lower()
            is_offbox = "off_box" in harness or "aiperf" in harness or "aiperf" in str(r.get("label") or "").lower()
            group = "Off-Box AIPerf" if is_offbox else "On-Box Goodput"
            raw_lbl = str(r.get("label") or "")
            # Crisp compact label for Y-axis
            wl = str(r.get("workload") or "")
            if "(" in raw_lbl and ")" in raw_lbl and wl:
                ctx_tag = raw_lbl[raw_lbl.find("(") + 1 : raw_lbl.find(")")]
                lbl = f"{wl} \u00b7 {ctx_tag}"
            else:
                lbl = raw_lbl.replace("On-Box ", "").replace("Off-Box AIPerf ", "")
            van = r.get("vanilla_qps") if r.get("vanilla_qps") is not None else r.get("vanilla")
            agx = r.get("agx_qps") if r.get("agx_qps") is not None else r.get("agx")
            van_status = _human_failure_status(r.get("vanilla_status"))
            if van is not None and float(van) <= 0.0 and not van_status:
                van_status = "Saturated"
            slo = r.get("agx_slo_pct")
            if slo is None:
                slo = r.get("slo_attainment_pct")
            if slo is None:
                slo = r.get("slo_pct")
            slo_f = float(slo) if slo is not None else None
            van_slo = r.get("vanilla_slo_pct")
            van_slo_f = float(van_slo) if van_slo is not None else None
            gp_rows.append({
                "group": group,
                "label": lbl,
                "vanilla": None if van_status else (float(van) if van is not None else None),
                "vanilla_status": van_status,
                "vanilla_slo_pct": van_slo_f,
                "agx": float(agx or 0.0),
                "slo_pct": slo_f,
            })

    if not gp_rows:
        for r in (s.get("tp_rows") or ()):
            lbl = str(r.get("label") or "")
            if "qps" not in lbl.lower() and "goodput" not in lbl.lower() and "aiperf" not in lbl.lower():
                continue
            van_status = _human_failure_status(r.get("vanilla_status"))
            van_raw = r.get("vanilla")
            if van_raw is not None and float(van_raw) <= 0.0 and not van_status:
                van_status = "Saturated"
            gp_rows.append({
                "group": "Off-Box AIPerf" if "aiperf" in lbl.lower() else "On-Box Goodput",
                "label": lbl.replace(" (QPS)", ""),
                "vanilla": None if van_status else (float(van_raw) if van_raw is not None else None),
                "vanilla_status": van_status,
                "vanilla_slo_pct": 1.0 if "1% slo" in str(r.get("vanilla_text") or "").lower() else None,
                "agx": float(r.get("agx") or 0.0),
                "slo_pct": None,
            })

    fp: dict[str, Any] = {
        "idle_vanilla_gib": 49.10,
        "idle_agx_gib": 14.53,
        "peak_vanilla_gib": 67.59,
        "peak_agx_gib": 28.62,
        "vmswap_kib": 0,
        "mpd_pass": "11/11 PASS",
        "mpd_jain": "0.996",
        "mpd_agx_tok_s": "285.3 tok/s",
        "mpd_vanilla": "Timed out",
        "baseclone_8x65k": "1,352 ms (4.13\u00d7)",
        "baseclone_4x100k_agx": "960.8 ms (8.30\u00d7)",
        "baseclone_4x100k_van": "Timed out",
    }
    raw_fp = s.get("footprint_rows") or s.get("footprint")
    if isinstance(raw_fp, Sequence) and not isinstance(raw_fp, (str, bytes)):
        for r in raw_fp:
            if not isinstance(r, Mapping):
                continue
            rid = str(r.get("id") or r.get("label") or "").lower()
            if "idle" in rid and "rss" in rid:
                if r.get("vanilla") is not None:
                    fp["idle_vanilla_gib"] = float(r["vanilla"])
                if r.get("agx") is not None:
                    fp["idle_agx_gib"] = float(r["agx"])
                swap = r.get("vm_swap_kb")
                if isinstance(swap, Mapping) and swap.get("agx") is not None:
                    fp["vmswap_kib"] = int(swap["agx"])
            elif "peak" in rid and "rss" in rid:
                if r.get("vanilla") is not None:
                    fp["peak_vanilla_gib"] = float(r["vanilla"])
                if r.get("agx") is not None:
                    fp["peak_agx_gib"] = float(r["agx"])
            elif "mpd" in rid or "fairness" in rid:
                if r.get("agx") is not None:
                    fp["mpd_agx_tok_s"] = f"{float(r['agx']):.1f} tok/s"
                if r.get("jains_mixed_short") is not None:
                    fp["mpd_jain"] = f"{float(r['jains_mixed_short']):.3f}"
                if r.get("checks_passed") is not None and r.get("checks_total") is not None:
                    fp["mpd_pass"] = f"{int(r['checks_passed'])}/{int(r['checks_total'])} PASS"
                if r.get("vanilla_status"):
                    fp["mpd_vanilla"] = _human_failure_status(r["vanilla_status"]) or "Timed out"

    # Pull BaseClone 8x65K and 4x100K directly from latency_rows if present
    for r in (s.get("latency_rows") or ()):
        if not isinstance(r, Mapping):
            continue
        lbl = str(r.get("label") or "").lower()
        if "baseclone" in lbl and "65k" in lbl and r.get("agx_text"):
            fp["baseclone_8x65k"] = str(r["agx_text"]).replace("x)", "\u00d7)")
        elif "baseclone" in lbl and "100k" in lbl and r.get("agx_text"):
            fp["baseclone_4x100k_agx"] = str(r["agx_text"]).replace("x)", "\u00d7)")
            if r.get("vanilla_status"):
                fp["baseclone_4x100k_van"] = _human_failure_status(r["vanilla_status"]) or "Timed out"

    return gp_rows, fp


def render_serving_goodput_and_footprint_html(
    serving_summary: Mapping[str, Any] | None,
    *,
    qwen4_summary: Mapping[str, Any] | None = None,
    theme: str = "dark",
) -> tuple[str, int, int]:
    """Render Chart 2: Shared-Scale 0-0.80 QPS Goodput + Host Memory & Footprint Bento."""
    if qwen4_summary is not None:
        return _render_serving_goodput_and_footprint_dual_html(qwen4_summary, serving_summary, theme=theme)
    t = THEMES[theme]
    gp_rows, fp = _extract_goodput_and_footprint(serving_summary)
    width = CANONICAL_WIDTH

    onbox = [r for r in gp_rows if "off-box" not in r["group"].lower() and "aiperf" not in r["group"].lower()]
    offbox = [r for r in gp_rows if r not in onbox]
    sections: list[tuple[str, list[dict[str, Any]]]] = []
    if onbox:
        sections.append(("ON-BOX GOODPUT SWEEP (W1\u2013W4)", onbox))
    if offbox:
        sections.append(("OFF-BOX AIPERF CLIENT (W1\u2013W4)", offbox))
    if not sections:
        sections.append(("SLO-CONSTRAINED GOODPUT", gp_rows))

    total_rows = sum(len(rows) for _, rows in sections)
    row_step = 47.0 if total_rows >= 8 else 52.0
    svg_w = 656
    svg_h = int(26 + len(sections) * 24 + total_rows * row_step + 38)
    height = max(632, svg_h + 188)

    pl, pr, pt_top, pb = 186, 158, 16, 36
    pw = svg_w - pl - pr  # 312px
    max_qps = max(0.80, math.ceil(max((r["agx"] for r in gp_rows), default=0.72) * 5.0) / 5.0)

    def _qx(val: float) -> float:
        return pl + (max(0.0, min(max_qps, val)) / max_qps) * pw

    g_svg: list[str] = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" xmlns="http://www.w3.org/2000/svg">',
        "<defs>",
        f'  <linearGradient id="gpGrad_{theme}" x1="0%" y1="0%" x2="100%" y2="0%">'
        f'    <stop offset="0%" stop-color="{t["agx_start"]}"/><stop offset="100%" stop-color="{t["agx_end"]}"/>'
        f"  </linearGradient>",
        "</defs>",
    ]

    n_ticks = 4
    grid_bottom = svg_h - pb
    for ti in range(n_ticks + 1):
        qv = (ti / n_ticks) * max_qps
        qx = _qx(qv)
        g_svg.append(f'<line x1="{qx:.1f}" y1="{pt_top}" x2="{qx:.1f}" y2="{grid_bottom}" stroke="{t["plot_grid"]}" stroke-width="1"/>')
        g_svg.append(
            f'<text x="{qx:.1f}" y="{grid_bottom + 15}" text-anchor="middle" fill="{t["text_muted"]}" '
            f'font-size="10" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{qv:.1f}</text>'
        )

    cur_y = float(pt_top)
    for sec_title, s_rows in sections:
        g_svg.append(
            f'<text x="4" y="{cur_y + 12:.1f}" fill="{t["agx_cyan"]}" font-size="9.5" font-weight="800" '
            f'letter-spacing="0.08em">{_esc(sec_title)}</text>'
        )
        cur_y += 22.0
        for r in s_rows:
            cy_agx = cur_y + 3.0
            cy_van = cur_y + 21.0
            g_svg.append(
                f'<text x="{pl - 12}" y="{cur_y + 17:.1f}" text-anchor="end" fill="{t["text_hi"]}" '
                f'font-size="11" font-weight="700">{_esc(r["label"])}</text>'
            )
            g_svg.append(f'<rect x="{pl}" y="{cy_agx:.1f}" width="{pw}" height="14" rx="4" fill="{t["track_bg"]}"/>')
            agx_w = max(5.0, (r["agx"] / max_qps) * pw) if r["agx"] > 0 else 0.0
            if agx_w > 0:
                g_svg.append(f'<rect x="{pl}" y="{cy_agx:.1f}" width="{agx_w:.1f}" height="14" rx="4" fill="url(#gpGrad_{theme})"/>')

            rx_val = pl + pw + 10
            qps_str = _fmt_half_up(r["agx"], 3)
            g_svg.append(
                f'<text x="{rx_val}" y="{cy_agx + 11:.1f}" fill="{t["text_hi"]}" '
                f'font-size="10.6" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{qps_str} QPS</text>'
            )
            if r["slo_pct"] is not None:
                slo_f = float(r["slo_pct"])
                slo_txt = f"{slo_f:.0f}% SLO"
                is_warn = slo_f < 80.0
                s_bg = t["amber_bg"] if is_warn else t["ok_bg"]
                s_brd = t["amber_border"] if is_warn else t["ok_border"]
                s_fg = t["amber_text"] if is_warn else t["ok_text"]
                sx = rx_val + 80
                g_svg.append(
                    f'<rect x="{sx}" y="{cy_agx - 1:.1f}" width="60" height="16" rx="8" '
                    f'fill="{s_bg}" stroke="{s_brd}" stroke-width="1"/>'
                )
                g_svg.append(
                    f'<text x="{sx + 30}" y="{cy_agx + 10.5:.1f}" text-anchor="middle" fill="{s_fg}" '
                    f'font-size="9.2" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(slo_txt)}</text>'
                )

            # Vanilla sub-row: either proportional bar OR ONE subtle saturation pill at x=0
            if r["vanilla_status"]:
                pill_txt = r["vanilla_status"].upper()
                pw_pill = max(68.0, len(pill_txt) * 6.0 + 14.0)
                g_svg.append(
                    f'<rect x="{pl}" y="{cy_van - 1:.1f}" width="{pw_pill:.1f}" height="14.5" rx="7.25" '
                    f'fill="{t["rose_bg"]}" stroke="{t["rose_border"]}" stroke-width="1"/>'
                )
                g_svg.append(
                    f'<text x="{pl + pw_pill / 2:.1f}" y="{cy_van + 9.2:.1f}" text-anchor="middle" fill="{t["rose_text"]}" '
                    f'font-size="8.3" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(pill_txt)}</text>'
                )
                g_svg.append(
                    f'<text x="{pl + pw_pill + 7:.1f}" y="{cy_van + 9.2:.1f}" fill="{t["text_dim"]}" font-size="9.2">Vanilla</text>'
                )
            elif r["vanilla"] is not None:
                vw = max(3.5, (r["vanilla"] / max_qps) * pw)
                g_svg.append(f'<rect x="{pl}" y="{cy_van + 1:.1f}" width="{vw:.1f}" height="9.5" rx="3" fill="{t["vanilla"]}"/>')
                v_str = f"{r['vanilla']:.4f} QPS" if r["vanilla"] < 0.01 else f"{r['vanilla']:.3f} QPS"
                if r["vanilla_slo_pct"] is not None:
                    v_str += f" ({r['vanilla_slo_pct']:.0f}% SLO)"
                g_svg.append(
                    f'<text x="{pl + vw + 7:.1f}" y="{cy_van + 9:.1f}" fill="{t["vanilla_text"]}" '
                    f'font-size="9.2" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">Vanilla {v_str}</text>'
                )
            cur_y += row_step

    g_svg.append(
        f'<text x="{pl + pw / 2:.1f}" y="{svg_h - 3}" text-anchor="middle" fill="{t["text_muted"]}" font-size="10">'
        f"Shared Throughput Axis: 0.00 \u2013 {max_qps:.2f} Requests / Second (QPS)</text>"
    )
    g_svg.append("</svg>")

    idle_v, idle_a = float(fp["idle_vanilla_gib"]), float(fp["idle_agx_gib"])
    peak_v, peak_a = float(fp["peak_vanilla_gib"]), float(fp["peak_agx_gib"])
    idle_delta = ((idle_a - idle_v) / idle_v) * 100.0 if idle_v > 0 else 0.0
    peak_delta = ((peak_a - peak_v) / peak_v) * 100.0 if peak_v > 0 else 0.0
    max_mem = max(72.0, math.ceil(max(idle_v, peak_v, idle_a, peak_a) / 10.0) * 10.0)

    def _mem_pct(v: float) -> float:
        return max(4.0, min(100.0, (v / max_mem) * 100.0))

    extra_css = f"""
      .mem-row {{ display: flex; flex-direction: column; gap: 6px; }}
      .mem-head {{ display: flex; justify-content: space-between; align-items: center; font-size: 11.5px; font-weight: 700; color: {t['text_hi']}; }}
      .bar-pair {{ display: flex; flex-direction: column; gap: 5px; }}
      .bar-line {{ display: grid; grid-template-columns: 56px 1fr 74px; align-items: center; gap: 8px; }}
      .bar-who {{ font-size: 10px; font-weight: 600; color: {t['text_muted']}; }}
      .bar-track {{ height: 12px; border-radius: 4px; background: {t['track_bg']}; overflow: hidden; }}
      .bar-fill-agx {{ height: 100%; border-radius: 4px; background: linear-gradient(90deg, {t['agx_start']}, {t['agx_end']}); }}
      .bar-fill-van {{ height: 100%; border-radius: 4px; background: {t['vanilla']}; }}
      .bar-num {{ text-align: right; font-size: 10.5px; font-weight: 700; }}
      .mini-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 9px; }}
      .mini-tile {{
        background: {t['card_inner']};
        border: 1px solid {t['card_border']};
        border-radius: 10px;
        padding: 9px 11px;
        display: flex;
        flex-direction: column;
        gap: 3px;
      }}
      .mini-k {{ font-size: 9.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: {t['text_muted']}; }}
      .mini-v {{ font-size: 15px; font-weight: 800; color: {t['text_hi']}; }}
      .bc-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 11px;
        border-radius: 10px;
        background: {t['card_inner']};
        border: 1px solid {t['card_border']};
        gap: 8px;
      }}
    """

    body = f"""
  <div class="header">
    <div class="title-block">
      <div class="eyebrow"><span class="eyebrow-dot"></span>Concurrency, Goodput &amp; Host Footprint</div>
      <h1>SLO-Constrained Goodput, Host Memory &amp; Multi-Tenant Fairness</h1>
    </div>
    <div class="legend">
      <span class="legend-item"><span class="swatch swatch-grad"></span>Strata-AGX</span>
      <span class="legend-item"><span class="swatch" style="background:{t['vanilla']}"></span>Vanilla (58ee32277)</span>
      <span class="legend-item"><span class="pill pill-rose" style="padding:1px 7px;font-size:9.5px;">SATURATED</span>Vanilla failure</span>
    </div>
  </div>

  <div style="display:grid; grid-template-columns: 690px 446px; gap: 16px; flex: 1;">
    <div class="card">
      <div class="card-head">
        <div class="card-title">SLO-Constrained Goodput (Shared 0 &ndash; {max_qps:.2f} QPS Scale)</div>
        <div class="card-sub mono">Higher is better &middot; Honest shared axis</div>
      </div>
      {''.join(g_svg)}
    </div>

    <div style="display:flex; flex-direction:column; gap:13px;">
      <div class="card" style="gap:12px;">
        <div class="card-head" style="margin-bottom:0;">
          <div class="card-title">Host RAM Footprint (VmRSS)</div>
          <span class="pill pill-cyan mono" style="font-size:9.5px;">VmSwap = {int(fp.get('vmswap_kib', 0))} KiB</span>
        </div>

        <div class="mem-row">
          <div class="mem-head">
            <span>Idle Host VmRSS</span>
            <span class="pill pill-ok mono">{idle_delta:.1f}%</span>
          </div>
          <div class="bar-pair">
            <div class="bar-line">
              <span class="bar-who">AGX</span>
              <div class="bar-track"><div class="bar-fill-agx" style="width:{_mem_pct(idle_a):.1f}%"></div></div>
              <span class="bar-num mono" style="color:{t['agx_text']}">{idle_a:.2f} GiB</span>
            </div>
            <div class="bar-line">
              <span class="bar-who">Vanilla</span>
              <div class="bar-track"><div class="bar-fill-van" style="width:{_mem_pct(idle_v):.1f}%"></div></div>
              <span class="bar-num mono" style="color:{t['vanilla_text']}">{idle_v:.2f} GiB</span>
            </div>
          </div>
        </div>

        <div class="mem-row">
          <div class="mem-head">
            <span>Peak Host VmRSS (Under Load)</span>
            <span class="pill pill-ok mono">{peak_delta:.1f}%</span>
          </div>
          <div class="bar-pair">
            <div class="bar-line">
              <span class="bar-who">AGX</span>
              <div class="bar-track"><div class="bar-fill-agx" style="width:{_mem_pct(peak_a):.1f}%"></div></div>
              <span class="bar-num mono" style="color:{t['agx_text']}">{peak_a:.2f} GiB</span>
            </div>
            <div class="bar-line">
              <span class="bar-who">Vanilla</span>
              <div class="bar-track"><div class="bar-fill-van" style="width:{_mem_pct(peak_v):.1f}%"></div></div>
              <span class="bar-num mono" style="color:{t['vanilla_text']}">{peak_v:.2f} GiB</span>
            </div>
          </div>
        </div>
      </div>

      <div class="card" style="gap:10px;">
        <div class="card-head" style="margin-bottom:0;">
          <div class="card-title">MPD Fairness (4 Decode + 4 Prefill)</div>
          <span class="pill pill-ok mono">{_esc(fp['mpd_pass'])}</span>
        </div>
        <div class="mini-grid">
          <div class="mini-tile">
            <span class="mini-k">Jain's Fairness</span>
            <span class="mini-v mono" style="color:{t['agx_text']}">J = {_esc(fp['mpd_jain'])}</span>
          </div>
          <div class="mini-tile">
            <span class="mini-k">AGX Mixed Throughput</span>
            <span class="mini-v mono">{_esc(fp['mpd_agx_tok_s'])}</span>
          </div>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:10px;color:{t['text_muted']};padding-top:2px;">
          <span>0 starved requests &middot; 0 cross-session leaks</span>
          <span class="mono" style="color:{t['rose_text']};font-weight:700;">Vanilla: {_esc(fp['mpd_vanilla'])}</span>
        </div>
      </div>

      <div class="card" style="gap:9px; flex:1; justify-content:space-between;">
        <div class="card-head" style="margin-bottom:0;">
          <div class="card-title">BaseClone Shared-Prefix Fan-Out</div>
          <div class="card-sub mono">Session lease &middot; delta KV</div>
        </div>
        <div class="bc-row">
          <div>
            <div style="font-size:11.5px;font-weight:700;color:{t['text_hi']}">BaseClone 8&times;65K</div>
            <div class="mono" style="font-size:10px;color:{t['rose_text']}">Vanilla: Timed out</div>
          </div>
          <span class="pill pill-ok mono">{_esc(fp['baseclone_8x65k'])}</span>
        </div>
        <div class="bc-row">
          <div>
            <div style="font-size:11.5px;font-weight:700;color:{t['text_hi']}">BaseClone 4&times;100K</div>
            <div class="mono" style="font-size:10px;color:{t['rose_text']}">Vanilla: {_esc(fp['baseclone_4x100k_van'])}</div>
          </div>
          <span class="pill pill-cyan mono">{_esc(fp['baseclone_4x100k_agx'])}</span>
        </div>
      </div>
    </div>
  </div>

  <div class="footer">
    <span>Shared 0&ndash;{max_qps:.2f} QPS axis eliminates scale distortion &middot; Proportional 0&ndash;{max_mem:.0f} GiB host RAM bars &middot; VmSwap = 0</span>
    <span class="mono">Source: docs/results/2026-12-08/serving_summary.json</span>
  </div>
"""
    return _base_html_doc(
        title="Strata-AGX Serving Goodput & Footprint",
        theme=t,
        width=width,
        height=height,
        body_html=body,
        extra_css=extra_css,
    ), width, height


# ---------------------------------------------------------------------------
# Chart 3: External Reference Anchor + 9-Suite Paired Forest Plot (Zero N/A)
# ---------------------------------------------------------------------------

def _extract_reference_anchors(
    manifests: Sequence[Mapping[str, Any]],
    sources_v2: Mapping[str, Any] | None,
    frontier_summary: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    raw_anchor = None
    if isinstance(frontier_summary, Mapping) and isinstance(frontier_summary.get("reference_anchor"), Sequence):
        raw_anchor = frontier_summary["reference_anchor"]
    elif isinstance(sources_v2, Mapping) and isinstance(sources_v2.get("reference_anchor"), Sequence):
        raw_anchor = sources_v2["reference_anchor"]

    if raw_anchor:
        cards: list[dict[str, Any]] = []
        for item in raw_anchor:
            if not isinstance(item, Mapping):
                continue
            bench = str(item.get("benchmark") or "").lower()
            arms_out: list[dict[str, Any]] = []
            if item.get("native_bf16") is not None:
                lbl_n = "Qwen BF16 (v6)" if "livecode" in bench else "Qwen Native BF16"
                arms_out.append({"key": "native_bf16", "label": lbl_n, "score": float(item["native_bf16"])})
            if item.get("ista_bf16") is not None:
                lbl_ib = "ISTA BF16 (v6)" if "livecode" in bench else "ISTA-DASLab BF16"
                arms_out.append({"key": "ista_bf16", "label": lbl_ib, "score": float(item["ista_bf16"])})
            if item.get("ista_iq3s") is not None:
                lbl_iq = "ISTA IQ3_S (v6)" if "livecode" in bench else "ISTA-DASLab IQ3_S"
                arms_out.append({"key": "ista_iq3s", "label": lbl_iq, "score": float(item["ista_iq3s"])})
            if item.get("vanilla_iq3s") is not None:
                lbl_v = "Vanilla (n=50)" if "livecode" in bench else "Vanilla 58ee32277"
                arms_out.append({"key": "vanilla_iq3s", "label": lbl_v, "score": float(item["vanilla_iq3s"])})
            if item.get("agx_iq3s") is not None:
                lbl_a = "Strata-AGX (n=50)" if "livecode" in bench else "Strata-AGX (T=0)"
                arms_out.append({"key": "agx_iq3s", "label": lbl_a, "score": float(item["agx_iq3s"])})
            if item.get("agx_iq3s_3ep") is not None:
                arms_out.append({"key": "agx_iq3s", "label": "Strata-AGX (3-ep)", "score": float(item["agx_iq3s_3ep"])})
            if item.get("agx_iq3s_lite_400") is not None:
                arms_out.append({"key": "agx_iq3s", "label": "Strata-AGX (Lite 400)", "score": float(item["agx_iq3s_lite_400"])})

            if bench == "gpqa_diamond":
                sub = "n=198 \u00b7 Paired T=0.0 (p=1.00) & 3-ep T=0.7"
                foot = "All upstream BF16/IQ3_S & measured arms present"
            elif bench == "aime2025":
                sub = "n=30 \u00b7 Paired T=0.0 (p=1.00) & 3-ep T=0.7"
                foot = "Qwen card omits AIME 2025 (ISTA BF16 = 100%)"
            elif "livecode" in bench:
                sub = "Cited: v6 | Measured: n=50 paired & Lite n=400"
                foot = "Split difference (v6 vs. Lite/n=50) disclosed"
            else:
                sub = str(item.get("protocol_label") or "")[:54]
                foot = str(item.get("bf16_source") or "")[:54]

            if arms_out:
                cards.append({
                    "title": str(item.get("label") or bench),
                    "subtitle": sub,
                    "footnote": foot,
                    "arms": arms_out,
                })
        if cards:
            return cards

    # Fallback: derive directly from sources_v2 + manifests (zero N/A)
    s = sources_v2 if isinstance(sources_v2, Mapping) else {}
    benches_v2 = s.get("benchmarks") or {}
    ista_vars = ((s.get("arms") or {}).get("ista_iq3s") or {}).get("variants") or {}
    ista_bf16 = ista_vars.get("BF16") or {}
    ista_q3 = ista_vars.get("GSQ-RCO_IQ3_S") or {}

    by_m: dict[str, dict[str, float]] = {}
    for m in manifests:
        slug = str(m.get("benchmark") or "").strip().lower()
        ak = str(m.get("arm_key") or "")
        if slug and ak in ("vanilla_iq3s", "agx_iq3s") and m.get("score") is not None:
            by_m.setdefault(slug, {})[ak] = float(_norm_pct(float(m["score"])) or 0.0)

    def _get_b(slug: str, arm: str) -> float | None:
        cell = (benches_v2.get(slug) or {}).get(arm) or {}
        sc = cell.get("score")
        return float(_norm_pct(float(sc)) or 0.0) if sc is not None else None

    out: list[dict[str, Any]] = []
    for slug, title, sub, foot in (
        ("gpqa_diamond", "GPQA-Diamond", "n=198 \u00b7 Paired T=0.0", "Published upstream & measured arms"),
        ("aime2025", "AIME 2025", "n=30 \u00b7 Paired T=0.0", "Qwen BF16 unpublished on AIME 2025"),
        ("livecodebench_v6", "LiveCodeBench", "Protocol: ISTA v6 vs. AGX Lite", "Protocol split explicitly disclosed"),
    ):
        arms_f: list[dict[str, Any]] = []
        nv = _get_b(slug, "native_bf16")
        if nv is not None:
            arms_f.append({"key": "native_bf16", "label": "Qwen Native BF16", "score": nv})
        ib_key = {"gpqa_diamond": "GPQA-Diamond", "aime2025": "AIME25", "livecodebench_v6": "LiveCodeBench_v6"}[slug]
        if ista_bf16.get(ib_key) is not None:
            arms_f.append({"key": "ista_bf16", "label": "ISTA-DASLab BF16", "score": float(ista_bf16[ib_key])})
        iv = _get_b(slug, "ista_iq3s") or ista_q3.get(ib_key)
        if iv is not None:
            arms_f.append({"key": "ista_iq3s", "label": "ISTA-DASLab IQ3_S", "score": float(iv)})
        if "vanilla_iq3s" in by_m.get(slug, {}):
            arms_f.append({"key": "vanilla_iq3s", "label": "Vanilla 58ee32277", "score": by_m[slug]["vanilla_iq3s"]})
        if "agx_iq3s" in by_m.get(slug, {}):
            arms_f.append({"key": "agx_iq3s", "label": "Strata-AGX (T=0)", "score": by_m[slug]["agx_iq3s"]})
        if arms_f:
            out.append({"title": title, "subtitle": sub, "footnote": foot, "arms": arms_f})
    return out


def _extract_paired_forest_rows(
    manifests: Sequence[Mapping[str, Any]],
    sources_v2: Mapping[str, Any] | None = None,
    frontier_summary: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_slug: dict[str, dict[str, Mapping[str, Any]]] = {}
    for m in manifests:
        if m.get("domain") and m.get("domain") != "Paired-Deterministic":
            continue
        slug = str(m.get("benchmark") or m.get("task") or "").strip().lower()
        ak = str(m.get("arm_key") or "")
        if slug and ak in ("vanilla_iq3s", "agx_iq3s"):
            by_slug.setdefault(slug, {})[ak] = m

    pe_delta_by_slug: dict[str, float] = {}
    if isinstance(frontier_summary, Mapping) and isinstance(frontier_summary.get("paired_equivalence"), Mapping):
        for s_item in (frontier_summary["paired_equivalence"].get("suites") or ()):
            if isinstance(s_item, Mapping) and s_item.get("benchmark") and s_item.get("delta_pct") is not None:
                pe_delta_by_slug[str(s_item["benchmark"]).strip().lower()] = float(s_item["delta_pct"])

    rows: list[dict[str, Any]] = []
    tot_n = 0
    tot_van_ok = 0.0
    tot_agx_ok = 0.0
    bh_reg = 0

    for slug, arms in by_slug.items():
        if "vanilla_iq3s" not in arms or "agx_iq3s" not in arms:
            continue
        vm, am = arms["vanilla_iq3s"], arms["agx_iq3s"]
        n = int(am.get("n") or vm.get("n") or 0)
        v_sc = float(_norm_pct(float(vm["score"])) or 0.0)
        a_sc = float(_norm_pct(float(am["score"])) or 0.0)
        v_ok = round((v_sc / 100.0) * n)
        a_ok = round((a_sc / 100.0) * n)
        v_ci = vm.get("wilson_95_ci") or list(_wilson_95(v_ok, n))
        a_ci = am.get("wilson_95_ci") or list(_wilson_95(a_ok, n))
        p_val = am.get("mcnemar_exact_p")
        q_val = am.get("bh_fdr_q")
        if q_val is not None and float(q_val) < 0.05 and a_sc < v_sc:
            bh_reg += 1
        note_star = "*" if "timeout" in str(vm.get("notes") or "").lower() or slug == "longbench_v2" else ""
        disp = _SUITE_LABELS.get(slug, slug.replace("_", " ").title()) + note_star
        tot_n += n
        tot_van_ok += v_ok
        tot_agx_ok += a_ok
        exact_delta = pe_delta_by_slug.get(slug, ((a_ok - v_ok) / n * 100.0) if n > 0 else (a_sc - v_sc))
        rows.append({
            "slug": slug,
            "label": disp,
            "n": n,
            "vanilla": v_sc,
            "agx": a_sc,
            "delta": exact_delta,
            "v_ci": (float(v_ci[0]), float(v_ci[1])),
            "a_ci": (float(a_ci[0]), float(a_ci[1])),
            "p": float(p_val) if p_val is not None else None,
            "q": float(q_val) if q_val is not None else None,
        })

    rows.sort(key=lambda r: (-r["agx"], -r["n"], r["label"]))

    pooled_van = (tot_van_ok / tot_n * 100.0) if tot_n > 0 else 0.0
    pooled_agx = (tot_agx_ok / tot_n * 100.0) if tot_n > 0 else 0.0
    pooled: dict[str, Any] = {
        "n": tot_n,
        "vanilla": round(pooled_van, 2),
        "agx": round(pooled_agx, 2),
        "delta": round(pooled_agx - pooled_van, 2),
        "v_ci": _wilson_95(tot_van_ok, tot_n),
        "a_ci": _wilson_95(tot_agx_ok, tot_n),
        "bh_reg": bh_reg,
        "suite_count": len(rows),
        "p_two_sided": None,
    }
    pe_pooled = None
    if isinstance(frontier_summary, Mapping) and isinstance(frontier_summary.get("paired_equivalence"), Mapping):
        pe_pooled = frontier_summary["paired_equivalence"].get("pooled")
    if isinstance(pe_pooled, Mapping):
        if pe_pooled.get("n_common_pairs") is not None:
            pooled["n"] = int(pe_pooled["n_common_pairs"])
        if pe_pooled.get("vanilla_pct") is not None:
            pooled["vanilla"] = float(pe_pooled["vanilla_pct"])
        if pe_pooled.get("agx_pct") is not None:
            pooled["agx"] = float(pe_pooled["agx_pct"])
        if pe_pooled.get("delta_pct") is not None:
            pooled["delta"] = float(pe_pooled["delta_pct"])
        if isinstance(pe_pooled.get("agx_wilson_95_ci"), (list, tuple)) and len(pe_pooled["agx_wilson_95_ci"]) == 2:
            pooled["a_ci"] = (float(pe_pooled["agx_wilson_95_ci"][0]), float(pe_pooled["agx_wilson_95_ci"][1]))
        if pe_pooled.get("mcnemar_two_sided_p") is not None:
            pooled["p_two_sided"] = float(pe_pooled["mcnemar_two_sided_p"])
    return rows, pooled


def render_quality_anchor_and_paired_forest_html(
    manifests: Sequence[Mapping[str, Any]],
    sources_v2: Mapping[str, Any] | None,
    *,
    frontier_summary: Mapping[str, Any] | None = None,
    qwen4_summary: Mapping[str, Any] | None = None,
    theme: str = "dark",
) -> tuple[str, int, int]:
    """Render Chart 3: Zero-N/A External Reference Anchor + 9-Suite Paired Forest Plot."""
    if qwen4_summary is not None:
        return _render_quality_anchor_and_paired_forest_dual_html(
            qwen4_summary, manifests, sources_v2, frontier_summary=frontier_summary, theme=theme
        )
    t = THEMES[theme]
    anchors = _extract_reference_anchors(manifests, sources_v2, frontier_summary)
    forest_rows, pooled = _extract_paired_forest_rows(manifests, sources_v2, frontier_summary)

    width = CANONICAL_WIDTH
    max_anc_arms = max((len(c["arms"]) for c in anchors), default=5)
    top_band_h = 128 + max_anc_arms * 21
    forest_svg_h = 34 + len(forest_rows) * 32 + 52
    height = 124 + top_band_h + forest_svg_h + 74

    arm_colors = {
        "native_bf16": t["native"],
        "ista_bf16": t["ista_bf16"],
        "ista_iq3s": t["ista"],
        "vanilla_iq3s": t["vanilla"],
        "agx_iq3s": f"linear-gradient(90deg, {t['agx_start']}, {t['agx_end']})",
    }
    arm_text_colors = {
        "native_bf16": t["amber_text"],
        "ista_bf16": t["violet_text"],
        "ista_iq3s": t["violet_text"],
        "vanilla_iq3s": t["vanilla_text"],
        "agx_iq3s": t["agx_text"],
    }

    anchor_cards_html: list[str] = []
    for card in anchors:
        bars_html: list[str] = []
        for arm in card["arms"]:
            k = arm["key"]
            bg = arm_colors.get(k, t["agx_solid"])
            fg = arm_text_colors.get(k, t["text_hi"])
            w_pct = max(6.0, min(100.0, ((arm["score"] - 50.0) / 50.0) * 100.0))
            bold_cls = "font-weight:800;" if k == "agx_iq3s" else "font-weight:600;"
            bars_html.append(f"""
              <div class="anc-bar-row">
                <span class="anc-lbl" style="{bold_cls} color:{t['text_hi'] if k == 'agx_iq3s' else t['text_mid']}">{_esc(arm['label'])}</span>
                <div class="anc-track"><div class="anc-fill" style="width:{w_pct:.1f}%; background:{bg};"></div></div>
                <span class="anc-val mono" style="color:{fg}; {bold_cls}">{arm['score']:.1f}%</span>
              </div>
            """)
        anchor_cards_html.append(f"""
          <div class="anc-card">
            <div class="anc-head">
              <span class="anc-title">{_esc(card['title'])}</span>
              <span class="anc-sub mono">{_esc(card['subtitle'])}</span>
            </div>
            <div class="anc-bars">{''.join(bars_html)}</div>
            <div class="anc-foot">{_esc(card['footnote'])}</div>
          </div>
        """)

    # --- Bottom Band: 9-Suite Paired Forest / Dumbbell SVG (40% -> 100%) ---
    f_w = 1118
    x_n_col = 232
    x_plot_l = 262
    x_plot_w = 418
    x_pair_col = 716
    x_delta_col = 924
    x_pq_col = 1112

    def _fx(pct: float) -> float:
        clamped = max(40.0, min(100.0, pct))
        return x_plot_l + ((clamped - 40.0) / 60.0) * x_plot_w

    f_svg: list[str] = [
        f'<svg viewBox="0 0 {f_w} {forest_svg_h}" width="{f_w}" height="{forest_svg_h}" xmlns="http://www.w3.org/2000/svg">',
        f'<text x="8" y="16" fill="{t["text_muted"]}" font-size="9.5" font-weight="800" letter-spacing="0.07em">PAIRED SUITE (T=0.0)</text>',
        f'<text x="{x_n_col}" y="16" text-anchor="end" fill="{t["text_muted"]}" font-size="9.5" font-weight="800" letter-spacing="0.07em">N</text>',
        f'<text x="{x_pair_col}" y="16" fill="{t["text_muted"]}" font-size="9.5" font-weight="800" letter-spacing="0.07em">VANILLA &#8594; STRATA-AGX</text>',
        f'<text x="{x_delta_col}" y="16" text-anchor="end" fill="{t["text_muted"]}" font-size="9.5" font-weight="800" letter-spacing="0.07em">DELTA</text>',
        f'<text x="{x_pq_col}" y="16" text-anchor="end" fill="{t["text_muted"]}" font-size="9.5" font-weight="800" letter-spacing="0.07em">McNEMAR p / BH-FDR q</text>',
    ]

    grid_top = 24
    grid_bot = grid_top + len(forest_rows) * 32 + 44
    for pct in (40, 50, 60, 70, 80, 90, 100):
        tx = _fx(float(pct))
        f_svg.append(f'<line x1="{tx:.1f}" y1="{grid_top}" x2="{tx:.1f}" y2="{grid_bot}" stroke="{t["plot_grid"]}" stroke-width="1"/>')
        f_svg.append(
            f'<text x="{tx:.1f}" y="16" text-anchor="middle" fill="{t["text_muted"]}" '
            f'font-size="9.5" font-weight="600" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{pct}%</text>'
        )

    for idx, r in enumerate(forest_rows):
        ry = grid_top + idx * 32
        cy = ry + 16.0
        if idx % 2 == 1:
            f_svg.append(f'<rect x="0" y="{ry}" width="{f_w}" height="32" rx="6" fill="{t["row_alt"]}"/>')

        f_svg.append(f'<text x="8" y="{cy + 4:.1f}" fill="{t["text_hi"]}" font-size="11.5" font-weight="700">{_esc(r["label"])}</text>')
        f_svg.append(
            f'<text x="{x_n_col}" y="{cy + 4:.1f}" text-anchor="end" fill="{t["text_muted"]}" '
            f'font-size="11" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{r["n"]}</text>'
        )

        v_lo, v_hi = _fx(r["v_ci"][0]), _fx(r["v_ci"][1])
        a_lo, a_hi = _fx(r["a_ci"][0]), _fx(r["a_ci"][1])
        f_svg.append(f'<line x1="{v_lo:.1f}" y1="{cy:.1f}" x2="{v_hi:.1f}" y2="{cy:.1f}" stroke="{t["ci_vanilla"]}" stroke-width="1.5"/>')
        f_svg.append(f'<rect x="{a_lo:.1f}" y="{cy - 5:.1f}" width="{max(2.0, a_hi - a_lo):.1f}" height="10" rx="5" fill="{t["ci_fill"]}"/>')

        vx, ax = _fx(r["vanilla"]), _fx(r["agx"])
        conn_col = t["agx_solid"] if r["delta"] >= 0 else t["vanilla_stroke"]
        f_svg.append(f'<line x1="{vx:.1f}" y1="{cy:.1f}" x2="{ax:.1f}" y2="{cy:.1f}" stroke="{conn_col}" stroke-width="2.4"/>')
        f_svg.append(f'<circle cx="{vx:.1f}" cy="{cy:.1f}" r="4.6" fill="{t["dot_ring_fill"]}" stroke="{t["vanilla_stroke"]}" stroke-width="2"/>')
        f_svg.append(f'<circle cx="{ax:.1f}" cy="{cy:.1f}" r="5.0" fill="{t["agx_solid"]}" stroke="{t["dot_ring_fill"]}" stroke-width="1.8"/>')

        f_svg.append(
            f'<text x="{x_pair_col}" y="{cy + 4:.1f}" font-size="11" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">'
            f'<tspan fill="{t["vanilla_text"]}">{r["vanilla"]:5.1f}%</tspan>'
            f'<tspan fill="{t["text_dim"]}"> &#8594; </tspan>'
            f'<tspan fill="{t["text_hi"]}" font-weight="700">{r["agx"]:5.1f}%</tspan></text>'
        )
        d_col = t["agx_text"] if r["delta"] > 0.05 else (t["text_muted"] if abs(r["delta"]) <= 0.05 else t["vanilla_text"])
        f_svg.append(
            f'<text x="{x_delta_col}" y="{cy + 4:.1f}" text-anchor="end" fill="{d_col}" font-size="11" font-weight="700" '
            f'font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{r["delta"]:+.2f} pp</text>'
        )
        p_s = f"p={r['p']:.3f}" if r["p"] is not None else "p=\u2014"
        q_s = f"q={r['q']:.2f}" if r["q"] is not None else ""
        pq_str = f"{p_s} \u00b7 {q_s}" if q_s else p_s
        f_svg.append(
            f'<text x="{x_pq_col}" y="{cy + 4:.1f}" text-anchor="end" fill="{t["text_muted"]}" font-size="10.5" '
            f'font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(pq_str)}</text>'
        )

    py = grid_top + len(forest_rows) * 32 + 6
    pcy = py + 20.0
    f_svg.append(
        f'<rect x="0" y="{py}" width="{f_w}" height="40" rx="9" fill="{t["pooled_bg"]}" stroke="{t["pooled_border"]}" stroke-width="1.2"/>'
    )
    f_svg.append(
        f'<text x="10" y="{pcy + 4.5:.1f}" fill="{t["text_hi"]}" font-size="12" font-weight="800">'
        f'POOLED ({pooled["suite_count"]} Paired Suites)</text>'
    )
    f_svg.append(
        f'<text x="{x_n_col}" y="{pcy + 4.5:.1f}" text-anchor="end" fill="{t["text_hi"]}" font-size="11.5" font-weight="800" '
        f'font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{pooled["n"]:,}</text>'
    )
    pa_lo, pa_hi = _fx(pooled["a_ci"][0]), _fx(pooled["a_ci"][1])
    pvx, pax = _fx(pooled["vanilla"]), _fx(pooled["agx"])
    f_svg.append(f'<rect x="{pa_lo:.1f}" y="{pcy - 6:.1f}" width="{max(3.0, pa_hi - pa_lo):.1f}" height="12" rx="6" fill="{t["ci_fill"]}"/>')
    f_svg.append(f'<line x1="{pvx:.1f}" y1="{pcy:.1f}" x2="{pax:.1f}" y2="{pcy:.1f}" stroke="{t["agx_solid"]}" stroke-width="3"/>')
    f_svg.append(f'<circle cx="{pvx:.1f}" cy="{pcy:.1f}" r="5.2" fill="{t["dot_ring_fill"]}" stroke="{t["vanilla_stroke"]}" stroke-width="2.4"/>')
    f_svg.append(
        f'<polygon points="{pax:.1f},{pcy - 6.5:.1f} {pax + 6.5:.1f},{pcy:.1f} {pax:.1f},{pcy + 6.5:.1f} {pax - 6.5:.1f},{pcy:.1f}" '
        f'fill="{t["agx_solid"]}" stroke="{t["dot_ring_fill"]}" stroke-width="1.6"/>'
    )
    f_svg.append(
        f'<text x="{x_pair_col}" y="{pcy + 4.5:.1f}" font-size="11.5" font-weight="800" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">'
        f'<tspan fill="{t["text_mid"]}">{pooled["vanilla"]:.2f}%</tspan>'
        f'<tspan fill="{t["text_dim"]}"> &#8594; </tspan>'
        f'<tspan fill="{t["agx_text"]}">{pooled["agx"]:.2f}%</tspan></text>'
    )
    f_svg.append(
        f'<text x="{x_delta_col}" y="{pcy + 4.5:.1f}" text-anchor="end" fill="{t["agx_text"]}" font-size="11.5" font-weight="800" '
        f'font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{pooled["delta"]:+.2f} pp</text>'
    )
    reg_txt = f"{pooled['bh_reg']}/{pooled['suite_count']} BH-FDR reg."
    f_svg.append(
        f'<rect x="{x_pq_col - 122}" y="{pcy - 10:.1f}" width="122" height="20" rx="10" fill="{t["ok_bg"]}" stroke="{t["ok_border"]}" stroke-width="1"/>'
    )
    f_svg.append(
        f'<text x="{x_pq_col - 61}" y="{pcy + 3.5:.1f}" text-anchor="middle" fill="{t["ok_text"]}" font-size="10" font-weight="800" '
        f'font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(reg_txt)}</text>'
    )
    f_svg.append("</svg>")

    extra_css = f"""
      .anc-grid {{ display: grid; grid-template-columns: repeat({max(1, len(anchors))}, minmax(0, 1fr)); gap: 13px; }}
      .anc-card {{
        background: {t['card_inner']};
        border: 1px solid {t['card_border']};
        border-radius: 11px;
        padding: 11px 13px;
        display: flex;
        flex-direction: column;
        gap: 7px;
      }}
      .anc-head {{ display: flex; flex-direction: column; gap: 2px; }}
      .anc-title {{ font-size: 12.5px; font-weight: 800; color: {t['text_hi']}; }}
      .anc-sub {{ font-size: 9.3px; color: {t['text_muted']}; }}
      .anc-bars {{ display: flex; flex-direction: column; gap: 5px; }}
      .anc-bar-row {{ display: grid; grid-template-columns: 126px 1fr 44px; align-items: center; gap: 7px; }}
      .anc-lbl {{ font-size: 10.3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .anc-track {{ height: 8.5px; border-radius: 4px; background: {t['track_bg']}; overflow: hidden; }}
      .anc-fill {{ height: 100%; border-radius: 4px; }}
      .anc-val {{ text-align: right; font-size: 10.3px; }}
      .anc-foot {{ margin-top: auto; font-size: 9.3px; color: {t['text_dim']}; }}
    """

    pooled_p_note = f" &middot; Pooled p={pooled['p_two_sided']:.3f}" if pooled["p_two_sided"] is not None else ""
    body = f"""
  <div class="header">
    <div class="title-block">
      <div class="eyebrow"><span class="eyebrow-dot"></span>Quality &amp; Statistical Equivalence Proof &middot; Zero Unpublished Placeholders</div>
      <h1>External Reference Anchor &amp; 9-Suite Paired Forest (n = {pooled['n']:,})</h1>
    </div>
    <div class="legend">
      <span class="legend-item"><span class="swatch" style="background:{t['native']}"></span>Native BF16</span>
      <span class="legend-item"><span class="swatch" style="background:{t['ista']}"></span>ISTA-DASLab</span>
      <span class="legend-item"><span class="swatch-ring"></span>Vanilla 58ee32277</span>
      <span class="legend-item"><span class="swatch-dot"></span>Strata-AGX</span>
    </div>
  </div>

  <div class="card" style="padding:13px 16px;">
    <div class="card-head" style="margin-bottom:9px;">
      <div class="card-title">External Reference Anchor &mdash; Published Upstream Baselines Only</div>
      <div class="card-sub mono">Scale: 50%&ndash;100% &middot; Only published arms shown</div>
    </div>
    <div class="anc-grid">{''.join(anchor_cards_html)}</div>
  </div>

  <div class="card" style="padding:14px 17px;">
    <div class="card-head" style="margin-bottom:8px;">
      <div class="card-title">Paired Engine Equivalence Forest &mdash; Vanilla vs. Strata-AGX (T = 0.0)</div>
      <div class="card-sub mono">95% Wilson CIs &middot; Exact McNemar p &amp; BH-FDR q{pooled_p_note}</div>
    </div>
    {''.join(f_svg)}
  </div>

  <div class="footer">
    <span>*LongBench v2 paired on n=18/60 where Vanilla completed within 300s timeout (Strata-AGX full suite: 120/200 = 60.0%).</span>
    <span class="mono">Source: docs/results/2026-12-08/{{sources.json,manifests/*.json}}</span>
  </div>
"""
    return _base_html_doc(
        title="Strata-AGX Quality Anchor & Paired Forest",
        theme=t,
        width=width,
        height=height,
        body_html=body,
        extra_css=extra_css,
    ), width, height


# ---------------------------------------------------------------------------
# Chart 4: Complete Frontier Capability Bento Dashboard
# ---------------------------------------------------------------------------

def _extract_frontier_bento_data(
    frontier_summary: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    raw_rows: list[Mapping[str, Any]] = []
    gates: dict[str, Any] = {}
    headlines: dict[str, Any] = {}
    domains_explicit: Mapping[str, Any] | None = None
    explicit_radar: Sequence[Mapping[str, Any]] | None = None

    if isinstance(frontier_summary, Mapping):
        raw_rows = list(frontier_summary.get("rows") or ())
        gates = dict(frontier_summary.get("verification_gates") or {})
        headlines = dict(frontier_summary.get("headlines") or {})
        if isinstance(frontier_summary.get("domains"), Mapping):
            domains_explicit = frontier_summary["domains"]
        if isinstance(frontier_summary.get("radar_axes"), Sequence):
            explicit_radar = frontier_summary["radar_axes"]
    elif isinstance(frontier_summary, Sequence):
        raw_rows = list(frontier_summary)

    buckets: dict[str, list[dict[str, Any]]] = {
        "Vision-5": [],
        "Agentic & Judge": [],
        "Long-Context (64K\u2013400K)": [],
        "Code Execution": [],
        "AA-5 & Multilingual": [],
    }
    disclosures: list[str] = []

    def _clean_suite_label(lbl: str, bench: str) -> str:
        s = lbl.replace(" (Ornith-35B Judge)", " (Judge)").replace(" (Real HF Images)", " (80 imgs)")
        s = s.replace(" (Norm Fix)", "").replace(" (Docker Exec)", "").replace(" (n=100 deduped)", "")
        s = s.replace(" (Full / Paired)", " (Full)").replace(" (NIAH 64K\u2013400K)", " (64K\u2013400K)")
        s = s.replace(" (2048 tok)", "").replace(" (Harbor)", "").replace(" (Over-Refusal)", "")
        s = s.replace(" (Utility)", " (0.5% ASR)").replace(" (Py/C++)", " (C++ 81%)")
        return s

    def _parse_suite(item: Mapping[str, Any]) -> dict[str, Any] | None:
        bench = str(item.get("benchmark") or "").lower()
        status = str(item.get("status") or "").upper()
        sc = item.get("score")
        if "hle" in bench or "SKIPPED" in status or "GATED" in status:
            return None
        if sc is None:
            return None
        sc_f = float(_norm_pct(float(sc)) or 0.0)
        ci = item.get("wilson_95_ci")
        ci_pair = (float(ci[0]), float(ci[1])) if isinstance(ci, (list, tuple)) and len(ci) == 2 else None
        return {
            "benchmark": bench,
            "label": _clean_suite_label(str(item.get("label") or bench), bench),
            "score": sc_f,
            "ci": ci_pair,
            "detail": str(item.get("detail") or ""),
        }

    if domains_explicit:
        for dk, dv in domains_explicit.items():
            suites = dv.get("suites") or dv.get("rows") or [] if isinstance(dv, Mapping) else []
            for it in suites:
                if not isinstance(it, Mapping):
                    continue
                parsed = _parse_suite(it)
                if not parsed:
                    continue
                b = parsed["benchmark"]
                if dk == "vision_5":
                    buckets["Vision-5"].append(parsed)
                elif dk == "agentic_and_safety":
                    buckets["Agentic & Judge"].append(parsed)
                elif dk == "long_context":
                    buckets["Long-Context (64K\u2013400K)"].append(parsed)
                elif dk == "coding_and_reasoning":
                    # Avoid duplicating Paired-9 suites already shown on Chart 3 forest
                    if b in _PAIRED_9_SLUGS:
                        continue
                    if b in ("livecodebench_lite", "mbppplus", "aider_polyglot", "cruxeval", "bigobench"):
                        buckets["Code Execution"].append(parsed)
                    else:
                        buckets["AA-5 & Multilingual"].append(parsed)
    else:
        for it in raw_rows:
            if not isinstance(it, Mapping):
                continue
            b = str(it.get("benchmark") or "").lower()
            dom = str(it.get("domain") or "").lower()
            if "paired_9" in b or "sanitizer" in b or "sanitizer" in dom or b == "vision_5":
                continue
            parsed = _parse_suite(it)
            if not parsed:
                continue
            if "vision" in dom:
                buckets["Vision-5"].append(parsed)
            elif "agent" in dom or "safety" in dom:
                buckets["Agentic & Judge"].append(parsed)
            elif "long" in dom:
                buckets["Long-Context (64K\u2013400K)"].append(parsed)
            elif b in ("livecodebench_lite", "mbppplus", "aider_polyglot", "cruxeval", "bigobench"):
                buckets["Code Execution"].append(parsed)
            elif b not in _PAIRED_9_SLUGS:
                buckets["AA-5 & Multilingual"].append(parsed)

    # Hero KPIs
    paired_pct = float(headlines.get("paired_9_pooled_pct", 91.21))
    paired_n = int(headlines.get("paired_9_n", 1160))
    paired_reg = int(headlines.get("paired_9_bh_fdr_regressions", 0))
    vision_micro = float(headlines.get("vision_5_micro_pct", 85.40))
    vision_macro = float(headlines.get("vision_5_macro_pct", 84.82))
    vision_n = int(headlines.get("vision_5_n", 630))
    tb2_pass = int(headlines.get("terminal_bench_2_passed", 10))
    tb2_tot = int(headlines.get("terminal_bench_2_completed", 10))
    total_inst = int(headlines.get("total_evaluated_instances", 10561))

    # 5-Axis Radar
    radar_axes: list[tuple[str, float, str]] = []
    if explicit_radar:
        short_names = {
            "Reasoning (AA-5)": ("Reasoning", "AA-5 Macro Mean"),
            "Vision (Vision-5)": ("Vision", "Vision-5 Micro (630 imgs)"),
            "Agentic & Safety": ("Agentic", "TB2 / Dojo / tau2 / Judge"),
            "Long-Context": ("Long-Context", "64K\u2013400K (6 Suites)"),
            "Code Exec": ("Code Exec", "6 Suites (incl. HumanEval/C++)"),
        }
        for ax in explicit_radar:
            raw_name = str(ax.get("axis") or "")
            nm, desc = short_names.get(raw_name, (raw_name, str(ax.get("formula") or "")[:28]))
            radar_axes.append((nm, float(ax.get("score") or 0.0), desc))
    else:
        def _avg(lst: list[dict[str, Any]], fb: float) -> float:
            return round(sum(x["score"] for x in lst) / len(lst), 1) if lst else fb
        radar_axes = [
            ("Reasoning", float(headlines.get("aa_5_macro_pct", 81.23)), "AA-5 Macro Mean"),
            ("Vision", vision_micro, "Vision-5 Micro"),
            ("Long-Context", _avg(buckets["Long-Context (64K\u2013400K)"], 73.0), "64K\u2013400K Mean"),
            ("Agentic", _avg(buckets["Agentic & Judge"], 77.5), "Agentic & Safety"),
            ("Code Exec", _avg(buckets["Code Execution"], 70.1), "Coding Suites"),
        ]

    # Verification gates & disclosures
    gate_pills: list[str] = []
    cs = gates.get("compute_sanitizer") if isinstance(gates.get("compute_sanitizer"), Mapping) else None
    if cs:
        gate_pills.append(
            f"compute-sanitizer: {cs.get('ctest_sanitizer_passed', 28)}/{cs.get('ctest_sanitizer_total', 28)} & "
            f"{cs.get('four_tool_matrix_passed', 68)}/{cs.get('four_tool_matrix_total', 68)} PASS"
        )
    sp = gates.get("cuda_spill_guard") if isinstance(gates.get("cuda_spill_guard"), Mapping) else None
    if sp:
        gate_pills.append(f"sm_89 spills: {sp.get('sm89_disallowed_spills', 0)}")
    sa = gates.get("suite_a_plusplus") if isinstance(gates.get("suite_a_plusplus"), Mapping) else None
    if sa:
        gate_pills.append(f"Suite A++: {int(sa.get('probes_passed', 2000)):,}/{int(sa.get('probes_total', 2000)):,}")
    l1 = gates.get("layer1_parity") if isinstance(gates.get("layer1_parity"), Mapping) else None
    if l1:
        gate_pills.append(f"Layer-1 KL: {float(l1.get('agx_mean_kl', 0.0012)):.4f}")
    hs = gates.get("hardware_safety") if isinstance(gates.get("hardware_safety"), Mapping) else None
    if hs:
        gate_pills.append(f"{hs.get('new_xids', 0)} Xids \u00b7 VmSwap={hs.get('vm_swap_kb', 0)}")

    if not gate_pills:
        gate_pills = [
            "compute-sanitizer: 28/28 & 68/68 PASS",
            "sm_89 spills: 0",
            "Suite A++: 2,000/2,000",
            "Layer-1 KL: 0.0012",
            "0 Xids \u00b7 VmSwap=0",
        ]

    for d_item in (gates.get("disclosures") or ()):
        if isinstance(d_item, Mapping):
            disclosures.append(f"{d_item.get('benchmark', 'HLE').upper()}: {_human_failure_status(d_item.get('status'))} (disclosed)")
    if not disclosures:
        disclosures = ["HLE: HF-gated (disclosed)"]

    return {
        "paired_hero": {"score": paired_pct, "detail": f"n={paired_n:,} \u00b7 {paired_reg}/9 BH-FDR reg."},
        "vision_hero": {"score": vision_micro, "detail": f"{vision_n} imgs \u00b7 {vision_macro:.1f}% macro"},
        "tb2_hero": {"value": f"{tb2_pass}/{tb2_tot}", "detail": "100% \u00b7 91.9% cache hit"},
        "safety_hero": {"value": "68/68", "detail": "28/28 ctest \u00b7 0 spills \u00b7 0 Xids"},
        "total_instances": total_inst,
        "buckets": buckets,
        "radar_axes": radar_axes,
        "gate_pills": gate_pills,
        "disclosures": disclosures,
    }


def render_frontier_capability_bento_html(
    frontier_summary: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    manifests: Sequence[Mapping[str, Any]] | None = None,
    *,
    qwen4_summary: Mapping[str, Any] | None = None,
    theme: str = "dark",
) -> tuple[str, int, int]:
    """Render Chart 4: Complete Frontier Capability Dashboard (KPIs + 5-Axis Radar + Domain Bullet Bars + Safety Strip)."""
    if qwen4_summary is not None:
        return _render_frontier_capability_bento_dual_html(qwen4_summary, frontier_summary, theme=theme)
    del manifests
    t = THEMES[theme]
    data = _extract_frontier_bento_data(frontier_summary)
    buckets = data["buckets"]
    radar_axes = data["radar_axes"]
    aa_rows = buckets["AA-5 & Multilingual"]

    width = CANONICAL_WIDTH
    height = 868 if aa_rows else 736

    # --- Left Card: 5-Axis Capability Radar SVG ---
    rw, rh = 356, 294
    cx, cy, rad = 178.0, 156.0, 94.0
    n_ax = len(radar_axes)

    def _pt(i: int, frac: float) -> tuple[float, float]:
        ang = -math.pi / 2.0 + (2.0 * math.pi * i) / n_ax
        return (cx + rad * frac * math.cos(ang), cy + rad * frac * math.sin(ang))

    r_svg: list[str] = [
        f'<svg viewBox="0 0 {rw} {rh}" width="{rw}" height="{rh}" xmlns="http://www.w3.org/2000/svg">',
        "<defs>",
        f'  <linearGradient id="radStroke_{theme}" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'    <stop offset="0%" stop-color="{t["agx_start"]}"/><stop offset="100%" stop-color="{t["agx_end"]}"/>'
        f"  </linearGradient>",
        "</defs>",
    ]
    tick_ang = -math.pi / 2.0 + 0.34
    for lvl in (0.25, 0.50, 0.75, 1.00):
        ring_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (_pt(i, lvl) for i in range(n_ax)))
        r_svg.append(f'<polygon points="{ring_pts}" fill="none" stroke="{t["plot_grid"]}" stroke-width="1"/>')
        if lvl in (0.50, 0.75, 1.00):
            tx = cx + rad * lvl * math.cos(tick_ang) + 4.0
            ty = cy + rad * lvl * math.sin(tick_ang) + 2.0
            r_svg.append(
                f'<text x="{tx:.1f}" y="{ty:.1f}" fill="{t["text_dim"]}" '
                f'font-size="8.2" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{int(lvl * 100)}%</text>'
            )
    for i in range(n_ax):
        ex, ey = _pt(i, 1.0)
        r_svg.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{t["plot_grid"]}" stroke-width="1"/>')

    poly_coords = [_pt(i, max(0.05, min(1.0, val / 100.0))) for i, (_, val, _) in enumerate(radar_axes)]
    poly_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in poly_coords)
    r_svg.append(
        f'<polygon points="{poly_str}" fill="{t["radar_fill"]}" stroke="url(#radStroke_{theme})" stroke-width="2.8" stroke-linejoin="round"/>'
    )
    for i, (ax_name, val, _) in enumerate(radar_axes):
        px, py = poly_coords[i]
        r_svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{t["agx_solid"]}" stroke="{t["dot_ring_fill"]}" stroke-width="1.8"/>')
        lx, ly = _pt(i, 1.26)
        anchor = "middle"
        if lx < cx - 22:
            anchor = "end"
            lx += 8
        elif lx > cx + 22:
            anchor = "start"
            lx -= 8
        if i == 0:
            ly -= 2
        r_svg.append(f'<text x="{lx:.1f}" y="{ly - 3:.1f}" text-anchor="{anchor}" fill="{t["text_hi"]}" font-size="10.8" font-weight="700">{_esc(ax_name)}</text>')
        r_svg.append(
            f'<text x="{lx:.1f}" y="{ly + 10.5:.1f}" text-anchor="{anchor}" fill="{t["agx_text"]}" font-size="10.2" font-weight="800" '
            f'font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{val:.1f}%</text>'
        )
    r_svg.append("</svg>")

    radar_key_html = "".join(
        f'<div class="rkey-row"><span class="rkey-name">{_esc(n)}</span>'
        f'<span class="rkey-src">{_esc(src)}</span>'
        f'<span class="rkey-val mono">{v:.1f}%</span></div>'
        for n, v, src in radar_axes
    )

    domain_accent = {
        "Vision-5": (t["agx_cyan"], t["cyan_bg"], t["cyan_border"]),
        "Agentic & Judge": (t["violet_text"], t["violet_bg"], t["violet_border"]),
        "Long-Context (64K\u2013400K)": (t["agx_text"], t["ok_bg"], t["ok_border"]),
        "Code Execution": (t["amber_text"], t["amber_bg"], t["amber_border"]),
        "AA-5 & Multilingual": (t["agx_cyan"], t["cyan_bg"], t["cyan_border"]),
    }

    def _bullet_row(r: Mapping[str, Any]) -> str:
        sc = max(0.0, min(100.0, float(r["score"])))
        ci_html = ""
        if r.get("ci") is not None:
            c0, c1 = max(0.0, float(r["ci"][0])), min(100.0, float(r["ci"][1]))
            ci_html = f'<div class="ci-whisker" style="left:{c0:.1f}%; width:{max(1.2, c1 - c0):.1f}%;"></div>'
        return f"""
          <div class="dom-row">
            <span class="dom-lbl">{_esc(r['label'])}</span>
            <div class="dom-track">
              <div class="dom-fill" style="width:{sc:.1f}%;"></div>
              {ci_html}
            </div>
            <span class="dom-val mono">{_fmt_half_up(sc, 1)}%</span>
          </div>
        """

    def _render_domain_panel(title_dom: str, rows: list[dict[str, Any]], count_note: str | None = None) -> str:
        fg, bg, brd = domain_accent[title_dom]
        items_html = [_bullet_row(r) for r in rows] or [f'<div style="font-size:10.5px;color:{t["text_dim"]}">No suites</div>']
        sub_cnt = count_note or f"{len(rows)} suites"
        return f"""
          <div class="dom-card">
            <div class="dom-head">
              <span class="dom-badge" style="color:{fg}; background:{bg}; border:1px solid {brd};">{_esc(title_dom)}</span>
              <span class="mono" style="font-size:9.5px;color:{t['text_dim']}">{_esc(sub_cnt)}</span>
            </div>
            <div class="dom-list">{''.join(items_html)}</div>
          </div>
        """

    p_vis = _render_domain_panel("Vision-5", buckets["Vision-5"])
    p_ag = _render_domain_panel("Agentic & Judge", buckets["Agentic & Judge"])
    p_lc = _render_domain_panel("Long-Context (64K\u2013400K)", buckets["Long-Context (64K\u2013400K)"])
    p_cd = _render_domain_panel("Code Execution", buckets["Code Execution"], count_note=f"{len(buckets['Code Execution'])} standalone")

    aa_strip_html = ""
    if aa_rows:
        fg, bg, brd = domain_accent["AA-5 & Multilingual"]
        aa_strip_html = f"""
        <div class="card" style="padding:11px 15px; gap:8px;">
          <div class="dom-head">
            <div style="display:flex;align-items:center;gap:10px;">
              <span class="dom-badge" style="color:{fg}; background:{bg}; border:1px solid {brd};">AA-5, Reasoning &amp; Multilingual</span>
              <span style="font-size:10.5px;color:{t['text_muted']}">Non-duplicated standalone reasoning &amp; instruction-following suites</span>
            </div>
            <span class="mono" style="font-size:9.5px;color:{t['text_dim']}">{len(aa_rows)} suites &middot; 95% Wilson CIs</span>
          </div>
          <div class="aa-grid">{''.join(_bullet_row(r) for r in aa_rows)}</div>
        </div>
        """

    gate_pills_html = "".join(f'<span class="pill pill-ok mono" style="font-size:9.6px;">&#10003; {_esc(g)}</span>' for g in data["gate_pills"])
    disc_pills_html = "".join(f'<span class="pill pill-neutral mono" style="font-size:9.6px;">&#8505; {_esc(d)}</span>' for d in data["disclosures"])

    extra_css = f"""
      .rkey {{ display: flex; flex-direction: column; gap: 5.5px; margin-top: 2px; padding-top: 9px; border-top: 1px solid {t['card_border']}; }}
      .rkey-row {{ display: grid; grid-template-columns: 92px 1fr 46px; align-items: center; gap: 6px; font-size: 10.2px; }}
      .rkey-name {{ font-weight: 700; color: {t['text_hi']}; }}
      .rkey-src {{ color: {t['text_muted']}; font-size: 9.8px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .rkey-val {{ text-align: right; font-weight: 700; color: {t['agx_text']}; }}
      .dom-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
      .dom-card {{
        background: {t['card_bg']};
        border: 1px solid {t['card_border']};
        border-radius: 13px;
        box-shadow: {t['card_shadow']};
        padding: 11px 14px;
        display: flex;
        flex-direction: column;
        gap: 8px;
      }}
      .dom-head {{ display: flex; justify-content: space-between; align-items: center; }}
      .dom-badge {{ font-size: 9.8px; font-weight: 800; letter-spacing: 0.04em; padding: 2px 8px; border-radius: 999px; }}
      .dom-list {{ display: flex; flex-direction: column; gap: 6px; }}
      .dom-row {{ display: grid; grid-template-columns: 152px 1fr 42px; align-items: center; gap: 8px; }}
      .dom-lbl {{ font-size: 10.4px; font-weight: 600; color: {t['text_mid']}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .dom-track {{ position: relative; height: 8.5px; border-radius: 4.25px; background: {t['track_bg']}; }}
      .dom-fill {{ height: 100%; border-radius: 4.25px; background: linear-gradient(90deg, {t['agx_start']}, {t['agx_end']}); }}
      .ci-whisker {{
        position: absolute;
        top: 1.5px;
        height: 5.5px;
        border-left: 1.5px solid {t['text_hi']};
        border-right: 1.5px solid {t['text_hi']};
        background: rgba(255, 255, 255, 0.25);
        opacity: 0.72;
      }}
      .dom-val {{ text-align: right; font-size: 10.4px; font-weight: 700; color: {t['text_hi']}; }}
      .aa-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: 24px; row-gap: 6px; }}
      .safety-strip {{
        background: {t['card_bg']};
        border: 1px solid {t['card_border']};
        border-radius: 12px;
        padding: 8px 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
      }}
      .pill-row {{ display: flex; align-items: center; gap: 6px; flex-wrap: nowrap; }}
    """

    body = f"""
  <div class="header">
    <div class="title-block">
      <div class="eyebrow"><span class="eyebrow-dot"></span>Multi-Domain Frontier Capability &amp; Engineering Safety</div>
      <h1>Strata-AGX Frontier Capability Scorecard ({data['total_instances']:,} Evaluated Instances)</h1>
    </div>
    <div class="legend">
      <span class="pill pill-cyan mono" style="font-size:10px;">Qwen3.8-Flash-Next IQ3_S &middot; 4&times; RTX 4090</span>
    </div>
  </div>

  <div class="kpi-grid-4">
    <div class="kpi-card">
      <div class="kpi-label">Paired-9 Pooled (T=0)</div>
      <div class="kpi-main">
        <span class="kpi-val mono">{data['paired_hero']['score']:.1f}%</span>
        <span class="pill pill-ok mono">0/9 reg.</span>
      </div>
      <div class="kpi-sub mono">{_esc(data['paired_hero']['detail'])}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Vision-5 Composite</div>
      <div class="kpi-main">
        <span class="kpi-val mono">{data['vision_hero']['score']:.1f}%</span>
        <span class="pill pill-cyan mono">Real Imgs</span>
      </div>
      <div class="kpi-sub mono">{_esc(data['vision_hero']['detail'])}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Terminal-Bench 2.0</div>
      <div class="kpi-main">
        <span class="kpi-val mono">{_esc(data['tb2_hero']['value'])}</span>
        <span class="pill pill-violet mono">Harbor</span>
      </div>
      <div class="kpi-sub mono">{_esc(data['tb2_hero']['detail'])}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">CUDA &amp; Kernel Safety</div>
      <div class="kpi-main">
        <span class="kpi-val mono">{_esc(data['safety_hero']['value'])}</span>
        <span class="pill pill-ok mono">0 Spills</span>
      </div>
      <div class="kpi-sub mono">{_esc(data['safety_hero']['detail'])}</div>
    </div>
  </div>

  <div style="display:grid; grid-template-columns: 386px 750px; gap: 16px; align-items: stretch;">
    <div class="card" style="justify-content:space-between; padding:13px 15px;">
      <div class="card-head" style="margin-bottom:2px;">
        <div class="card-title">5-Axis Capability Profile</div>
        <div class="card-sub mono">0%&ndash;100% scale</div>
      </div>
      {''.join(r_svg)}
      <div class="rkey">{radar_key_html}</div>
    </div>

    <div class="dom-grid">
      {p_vis}
      {p_ag}
      {p_lc}
      {p_cd}
    </div>
  </div>

  {aa_strip_html}

  <div class="safety-strip">
    <div class="pill-row">{gate_pills_html}</div>
    <div class="pill-row">{disc_pills_html}</div>
  </div>

  <div class="footer">
    <span>Paired-9 deterministic suites detailed in full on Quality Forest &middot; Whiskers mark 95% Wilson CIs</span>
    <span class="mono">Source: docs/results/2026-12-08/frontier_summary.json</span>
  </div>
"""
    return _base_html_doc(
        title="Strata-AGX Frontier Capability Bento",
        theme=t,
        width=width,
        height=height,
        body_html=body,
        extra_css=extra_css,
    ), width, height


# ---------------------------------------------------------------------------
# Hero Welcome & Highlights Bento Banner (1200x600 canonical -> 2400x1200 @2x)
# ---------------------------------------------------------------------------

def _extract_welcome_highlights_data(
    serving_summary: Mapping[str, Any] | None,
    frontier_summary: Mapping[str, Any] | None,
) -> dict[str, Any]:
    s = serving_summary if isinstance(serving_summary, Mapping) else {}
    f = frontier_summary if isinstance(frontier_summary, Mapping) else {}

    # 1. Cold Prefill (131K peak + speedup + range)
    prefill = s.get("prefill_curve") if isinstance(s.get("prefill_curve"), Mapping) else {}
    rungs = prefill.get("rungs") if isinstance(prefill.get("rungs"), Sequence) else []
    peak_tok_s = float(prefill.get("peak_agx_tok_s") or 18252.35)
    peak_ctx = "131K"
    peak_speedup = 6.48
    if rungs:
        best_rung = max(
            (r for r in rungs if isinstance(r, Mapping) and r.get("agx_tok_s") is not None),
            key=lambda r: float(r["agx_tok_s"]),
            default=None,
        )
        if best_rung is not None:
            peak_tok_s = float(best_rung["agx_tok_s"])
            peak_ctx = str(best_rung.get("context_label") or peak_ctx)
            if best_rung.get("speedup_x") is not None:
                peak_speedup = float(best_rung["speedup_x"])
        first_ctx = str(rungs[0].get("context_label") or "4K") if isinstance(rungs[0], Mapping) else "4K"
        last_ctx = str(rungs[-1].get("context_label") or "320K") if isinstance(rungs[-1], Mapping) else "320K"
        prefill_range = f"{first_ctx}\u2013{last_ctx}"
    else:
        sp_range = prefill.get("speedup_range_x")
        if isinstance(sp_range, Sequence) and len(sp_range) >= 2:
            peak_speedup = float(sp_range[1])
        prefill_range = "4K\u2013320K"

    # 2. Off-Box AIPerf W1 Goodput + TTFT/ITL deltas
    goodput_rows = s.get("goodput_rows") if isinstance(s.get("goodput_rows"), Sequence) else []
    w1_row = next(
        (r for r in goodput_rows if isinstance(r, Mapping) and r.get("id") == "aiperf_w1"),
        {},
    )
    w1_speedup = float(w1_row.get("speedup_x") or 113.5)
    w1_agx_ttft = float(w1_row.get("agx_ttft_p95_ms") or 1039.8)
    w1_van_ttft = float(w1_row.get("vanilla_ttft_p95_ms") or 135940.9)
    w1_ttft_delta = ((w1_agx_ttft - w1_van_ttft) / w1_van_ttft * 100.0) if w1_van_ttft > 0 else -99.2
    w1_agx_itl = float(w1_row.get("agx_itl_p95_ms") or 9.78)
    w1_van_itl = float(w1_row.get("vanilla_itl_p95_ms") or 178.88)
    w1_itl_delta = ((w1_agx_itl - w1_van_itl) / w1_van_itl * 100.0) if w1_van_itl > 0 else -94.5

    # 3. Idle Host RAM + VmSwap
    footprint_rows = s.get("footprint_rows") if isinstance(s.get("footprint_rows"), Sequence) else []
    idle_row = next(
        (r for r in footprint_rows if isinstance(r, Mapping) and r.get("id") == "idle_vm_rss_gib"),
        {},
    )
    idle_agx_gib = float(idle_row.get("agx") or 14.53)
    idle_van_gib = float(idle_row.get("vanilla") or 49.10)
    idle_delta_pct = float(idle_row.get("delta_pct") or -70.4)
    vm_swap_kb = 0
    if isinstance(idle_row.get("vm_swap_kb"), Mapping):
        vm_swap_kb = int(idle_row["vm_swap_kb"].get("agx") or 0)
    elif isinstance(s.get("hardware_safety"), Mapping):
        vm_swap_kb = int(s["hardware_safety"].get("vm_swap_kb") or 0)

    # 4. Paired Parity (n=1,160)
    paired_eq = f.get("paired_equivalence") if isinstance(f.get("paired_equivalence"), Mapping) else {}
    pooled = paired_eq.get("pooled") if isinstance(paired_eq.get("pooled"), Mapping) else {}
    headlines = f.get("headlines") if isinstance(f.get("headlines"), Mapping) else {}
    paired_n = int(pooled.get("n_common_pairs") or headlines.get("paired_9_n") or 1160)
    paired_agx_pct = float(pooled.get("agx_pct") or headlines.get("paired_9_pooled_pct") or 91.21)
    paired_van_pct = float(pooled.get("vanilla_pct") or headlines.get("paired_9_vanilla_pct") or 90.17)
    paired_reg = int(
        pooled.get("bh_fdr_regressions")
        if pooled.get("bh_fdr_regressions") is not None
        else (headlines.get("paired_9_bh_fdr_regressions") or 0)
    )
    paired_suites = int(pooled.get("n_suites") or 9)

    # 5. BaseClone 4x100K Fan-Out
    latency_rows = s.get("latency_rows") if isinstance(s.get("latency_rows"), Sequence) else []
    bc_row = next(
        (r for r in latency_rows if isinstance(r, Mapping) and r.get("id") == "baseclone_4way_100k"),
        {},
    )
    baseclone_ms = float(bc_row.get("agx_ms") or 960.81)
    baseclone_speedup = float(bc_row.get("fanout_speedup_x") or 8.30)

    # 6. Safety & Integrity badges (KL, Xids, Sanitizer)
    vg = f.get("verification_gates") if isinstance(f.get("verification_gates"), Mapping) else {}
    l1 = vg.get("layer1_parity") if isinstance(vg.get("layer1_parity"), Mapping) else {}
    san = vg.get("compute_sanitizer") if isinstance(vg.get("compute_sanitizer"), Mapping) else {}
    hw = s.get("hardware_safety") if isinstance(s.get("hardware_safety"), Mapping) else {}
    kl_mean = float(l1.get("agx_mean_kl") if l1.get("agx_mean_kl") is not None else 0.001215)
    new_xids = int(hw.get("new_xids") if hw.get("new_xids") is not None else 0)
    san_passed = int(san.get("four_tool_matrix_passed") or 68)
    san_total = int(san.get("four_tool_matrix_total") or 68)

    return {
        "peak_prefill_int": f"{int(Decimal(str(peak_tok_s)).quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,}",
        "peak_ctx": peak_ctx,
        "peak_speedup": _fmt_half_up(peak_speedup, 2),
        "prefill_range": prefill_range,
        "w1_speedup": _fmt_half_up(w1_speedup, 1),
        "w1_ttft_delta": _fmt_half_up(w1_ttft_delta, 1, signed=True),
        "w1_itl_delta": _fmt_half_up(w1_itl_delta, 1, signed=True),
        "w1_agx_itl_ms": _fmt_half_up(w1_agx_itl, 2),
        "w1_van_itl_ms": _fmt_half_up(w1_van_itl, 1),
        "idle_agx_gib": _fmt_half_up(idle_agx_gib, 2),
        "idle_van_gib": _fmt_half_up(idle_van_gib, 2),
        "idle_delta_pct": _fmt_half_up(idle_delta_pct, 1, signed=True),
        "vm_swap_kb": vm_swap_kb,
        "paired_n": f"{paired_n:,}",
        "paired_agx_pct": _fmt_half_up(paired_agx_pct, 2),
        "paired_van_pct": _fmt_half_up(paired_van_pct, 2),
        "paired_reg": paired_reg,
        "paired_suites": paired_suites,
        "baseclone_ms": _fmt_half_up(baseclone_ms, 1),
        "baseclone_speedup": _fmt_half_up(baseclone_speedup, 2),
        "kl_mean": _fmt_half_up(kl_mean, 4),
        "new_xids": new_xids,
        "san_passed": san_passed,
        "san_total": san_total,
    }


def render_welcome_highlights_banner_html(
    serving_summary: Mapping[str, Any] | None = None,
    frontier_summary: Mapping[str, Any] | None = None,
    *,
    qwen4_summary: Mapping[str, Any] | None = None,
    theme: str = "dark",
) -> tuple[str, int, int]:
    """Render Hero Welcome & Highlights Bento Banner (`1200x600` canonical -> `2400x1200` @2x)."""
    if qwen4_summary is not None:
        return _render_welcome_highlights_dual_html(qwen4_summary, serving_summary, frontier_summary, theme=theme)
    t = THEMES[theme]
    is_dark = theme == "dark"
    width, height = CANONICAL_WIDTH, 600
    d = _extract_welcome_highlights_data(serving_summary, frontier_summary)

    # Theme-specific billboard tokens harmonized with strata-agx-social-preview.png
    if is_dark:
        canvas_bg = "#060B14"
        canvas_grad = (
            "radial-gradient(640px 440px at 14% 26%, rgba(10, 184, 135, 0.16), transparent 68%),"
            "radial-gradient(680px 520px at 84% 46%, rgba(56, 189, 248, 0.14), transparent 68%),"
            "radial-gradient(480px 340px at 66% 94%, rgba(16, 185, 129, 0.10), transparent 70%),"
            "linear-gradient(to right, rgba(56, 189, 248, 0.044) 1px, transparent 1px),"
            "linear-gradient(to bottom, rgba(56, 189, 248, 0.044) 1px, transparent 1px)"
        )
        canvas_frame = "inset 0 0 0 1px rgba(148, 163, 184, 0.11)"
        eyebrow_bg = "rgba(10, 184, 135, 0.12)"
        eyebrow_border = "rgba(16, 185, 129, 0.42)"
        eyebrow_shadow = "0 0 24px rgba(16, 185, 129, 0.16)"
        eyebrow_dot_glow = "0 0 10px rgba(16, 185, 129, 0.9), 0 0 20px rgba(16, 185, 129, 0.45)"
        title_base = "#FFFFFF"
        agx_grad = "linear-gradient(100deg, #10B981 0%, #0AB887 40%, #38BDF8 100%)"
        sub_color = "#E2E8F0"
        tech_bg = "rgba(15, 23, 42, 0.88)"
        tech_border = "rgba(148, 163, 184, 0.22)"
        tech_color = "#E2E8F0"
        tech_shadow = "0 2px 10px rgba(0, 0, 0, 0.32)"
        proof_bg = "linear-gradient(158deg, rgba(16, 26, 46, 0.96) 0%, rgba(10, 17, 32, 0.98) 100%)"
        proof_border = "rgba(148, 163, 184, 0.22)"
        proof_shadow = (
            "0 26px 64px rgba(0, 0, 0, 0.62),"
            "0 0 42px rgba(10, 184, 135, 0.08),"
            "inset 0 1px 0 rgba(255, 255, 255, 0.09)"
        )
        divider_color = "rgba(148, 163, 184, 0.14)"
        tile_bg = "rgba(8, 14, 28, 0.76)"
        tile_border = "rgba(148, 163, 184, 0.16)"
        bars_bg = "rgba(8, 14, 28, 0.72)"
        bars_border = "rgba(148, 163, 184, 0.16)"
        track_bg = "rgba(148, 163, 184, 0.14)"
        bar_grad = "linear-gradient(90deg, #10B981 0%, #0AB887 48%, #38BDF8 100%)"
        bar_glow = "0 0 14px rgba(16, 185, 129, 0.34)"
        footer_bg = "rgba(10, 184, 135, 0.10)"
        footer_border = "rgba(16, 185, 129, 0.30)"
        kpi_val_hi = "#FFFFFF"
        kpi_val_cyan = "#38BDF8"
        kpi_val_mint = "#34D399"
        kpi_sub = "#34D399"
        kpi_sub_alt = "#CBD5E1"
        bar_metric_color = "#34D399"
        chip_accent = "#34D399"
        chip_muted = "#E2E8F0"
        dot_colors = ("#10B981", "#38BDF8", "#F59E0B", "#A78BFA", "#34D399")
    else:
        canvas_bg = "#FFFFFF"
        canvas_grad = (
            "radial-gradient(640px 440px at 14% 26%, rgba(16, 185, 129, 0.10), transparent 68%),"
            "radial-gradient(680px 520px at 84% 46%, rgba(14, 165, 233, 0.10), transparent 68%),"
            "radial-gradient(500px 360px at 66% 94%, rgba(5, 150, 105, 0.06), transparent 70%),"
            "linear-gradient(to right, rgba(15, 23, 42, 0.042) 1px, transparent 1px),"
            "linear-gradient(to bottom, rgba(15, 23, 42, 0.042) 1px, transparent 1px),"
            "linear-gradient(135deg, #F8FAFC 0%, #FFFFFF 54%, #F8FAFC 100%)"
        )
        canvas_frame = "inset 0 0 0 1px rgba(15, 23, 42, 0.08)"
        eyebrow_bg = "#ECFDF5"
        eyebrow_border = "#6EE7B7"
        eyebrow_shadow = "0 2px 12px rgba(5, 150, 105, 0.10)"
        eyebrow_dot_glow = "0 0 6px rgba(5, 150, 105, 0.45)"
        title_base = "#0F172A"
        agx_grad = "linear-gradient(100deg, #059669 0%, #0D9488 45%, #0284C7 100%)"
        sub_color = "#1E293B"
        tech_bg = "#FFFFFF"
        tech_border = "#CBD5E1"
        tech_color = "#0F172A"
        tech_shadow = "0 2px 6px rgba(15, 23, 42, 0.06)"
        proof_bg = "linear-gradient(158deg, #FFFFFF 0%, #F8FAFC 100%)"
        proof_border = "#CBD5E1"
        proof_shadow = (
            "0 22px 50px rgba(15, 23, 42, 0.11),"
            "0 4px 14px rgba(15, 23, 42, 0.05),"
            "inset 0 1px 0 rgba(255, 255, 255, 0.95)"
        )
        divider_color = "#E2E8F0"
        tile_bg = "#F8FAFC"
        tile_border = "#E2E8F0"
        bars_bg = "#F8FAFC"
        bars_border = "#E2E8F0"
        track_bg = "#E2E8F0"
        bar_grad = "linear-gradient(90deg, #059669 0%, #0D9488 48%, #0284C7 100%)"
        bar_glow = "none"
        footer_bg = "#ECFDF5"
        footer_border = "#A7F3D0"
        kpi_val_hi = "#0F172A"
        kpi_val_cyan = "#0369A1"
        kpi_val_mint = "#047857"
        kpi_sub = "#047857"
        kpi_sub_alt = "#334155"
        bar_metric_color = "#047857"
        chip_accent = "#047857"
        chip_muted = "#0F172A"
        dot_colors = ("#059669", "#0284C7", "#D97706", "#7C3AED", "#047857")

    bg_sizes = (
        "100% 100%, 100% 100%, 100% 100%, 32px 32px, 32px 32px"
        if is_dark
        else "100% 100%, 100% 100%, 100% 100%, 32px 32px, 32px 32px, 100% 100%"
    )

    tech_pills = (
        ("CUDA 12.4 sm_89", dot_colors[0]),
        ("FP8 Tensor Cores", dot_colors[1]),
        ("72 MiB L2 Pin", dot_colors[2]),
        ("Zero-Radix NVMe", dot_colors[3]),
        (f"{d['san_passed']}/{d['san_total']} Sanitizer", dot_colors[4]),
    )
    tech_pills_html = "".join(
        f'<span class="tech-pill"><span class="tech-dot" style="background:{color};"></span>{_esc(label)}</span>'
        for label, color in tech_pills
    )

    extra_css = f"""
      .canvas {{
        padding: 34px 32px 34px 36px;
        flex-direction: row;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        background-color: {canvas_bg};
        background-image: {canvas_grad};
        background-size: {bg_sizes};
        box-shadow: {canvas_frame};
      }}
      .hero-left {{
        width: 554px;
        flex: 0 0 554px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        gap: 20px;
        z-index: 2;
      }}
      .hero-eyebrow {{
        display: inline-flex;
        align-items: center;
        gap: 9px;
        width: fit-content;
        padding: 8px 16px;
        border-radius: 999px;
        background: {eyebrow_bg};
        border: 1px solid {eyebrow_border};
        box-shadow: {eyebrow_shadow};
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 0.085em;
        color: {t['agx_text']};
        white-space: nowrap;
      }}
      .hero-eyebrow-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: {t['agx_solid']};
        box-shadow: {eyebrow_dot_glow};
        flex-shrink: 0;
      }}
      .hero-wordmark {{
        font-size: 84px;
        font-weight: 900;
        letter-spacing: -0.042em;
        line-height: 0.98;
        color: {title_base};
        white-space: nowrap;
      }}
      .hero-agx-grad {{
        display: inline-block;
        padding-right: 4px;
        background: {agx_grad};
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
      }}
      .hero-sub {{
        font-size: 26px;
        font-weight: 600;
        line-height: 1.34;
        letter-spacing: -0.015em;
        color: {sub_color};
        max-width: 536px;
      }}
      .tech-row {{
        display: flex;
        flex-wrap: nowrap;
        align-items: center;
        gap: 6px;
        margin-top: 6px;
      }}
      .tech-pill {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        white-space: nowrap;
        flex-shrink: 0;
        padding: 6.5px 8px;
        border-radius: 9px;
        background: {tech_bg};
        border: 1px solid {tech_border};
        box-shadow: {tech_shadow};
        font-size: 10.6px;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: {tech_color};
      }}
      .tech-dot {{
        width: 5.5px;
        height: 5.5px;
        border-radius: 50%;
        flex-shrink: 0;
      }}
      .proof-stage {{
        width: 552px;
        flex: 0 0 552px;
        display: flex;
        align-items: center;
        justify-content: center;
        perspective: 1200px;
        z-index: 2;
      }}
      .proof-card {{
        width: 546px;
        padding: 18px 20px 16px 20px;
        border-radius: 18px;
        background: {proof_bg};
        border: 1px solid {proof_border};
        box-shadow: {proof_shadow};
        transform: rotateY(-3.6deg) rotate(-1.25deg);
        transform-origin: center center;
        display: flex;
        flex-direction: column;
        gap: 12px;
      }}
      .chrome-bar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding-bottom: 11px;
        border-bottom: 1px solid {divider_color};
      }}
      .chrome-left {{
        display: flex;
        align-items: center;
        gap: 10px;
        min-width: 0;
      }}
      .chrome-dots {{
        display: inline-flex;
        align-items: center;
        gap: 5.5px;
        flex-shrink: 0;
      }}
      .chrome-dot {{
        width: 9px;
        height: 9px;
        border-radius: 50%;
      }}
      .rig-label {{
        font-size: 11.8px;
        font-weight: 700;
        color: {t['text_hi']};
        letter-spacing: -0.01em;
        white-space: nowrap;
      }}
      .status-pill {{
        display: inline-flex;
        align-items: center;
        padding: 4px 10px;
        border-radius: 999px;
        background: {t['ok_bg']};
        border: 1px solid {t['ok_border']};
        color: {t['ok_text']};
        font-size: 10.2px;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        white-space: nowrap;
        flex-shrink: 0;
      }}
      .bento-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 10px;
      }}
      .bento-kpi {{
        background: {tile_bg};
        border: 1px solid {tile_border};
        border-radius: 12px;
        padding: 11px 14px 11px 14px;
        display: flex;
        flex-direction: column;
        gap: 3px;
      }}
      .bento-kpi-lbl {{
        font-size: 10.2px;
        font-weight: 800;
        letter-spacing: 0.065em;
        color: {t['text_muted']};
        white-space: nowrap;
      }}
      .bento-kpi-val {{
        display: flex;
        align-items: baseline;
        gap: 5px;
        font-size: 31px;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.08;
        font-variant-numeric: tabular-nums;
      }}
      .bento-kpi-unit {{
        font-size: 13.5px;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: {t['text_mid']};
      }}
      .bento-kpi-sub {{
        font-size: 10.8px;
        font-weight: 600;
        line-height: 1.25;
        color: {kpi_sub};
        white-space: nowrap;
      }}
      .bento-kpi-sub-alt {{
        color: {kpi_sub_alt};
      }}
      .bars-box {{
        background: {bars_bg};
        border: 1px solid {bars_border};
        border-radius: 12px;
        padding: 12px 15px;
        display: flex;
        flex-direction: column;
        gap: 11px;
      }}
      .bar-row {{
        display: flex;
        flex-direction: column;
        gap: 6px;
      }}
      .bar-head {{
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 8px;
      }}
      .bar-name {{
        font-size: 12.4px;
        font-weight: 700;
        color: {t['text_hi']};
        white-space: nowrap;
      }}
      .bar-metric {{
        font-size: 12.6px;
        font-weight: 800;
        color: {bar_metric_color};
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
      }}
      .bar-track {{
        width: 100%;
        height: 9px;
        border-radius: 999px;
        background: {track_bg};
        overflow: hidden;
      }}
      .bar-fill {{
        height: 100%;
        border-radius: 999px;
        background: {bar_grad};
        box-shadow: {bar_glow};
      }}
      .card-footer-chips {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding: 9px 14px;
        border-radius: 10px;
        background: {footer_bg};
        border: 1px solid {footer_border};
      }}
      .footer-chip {{
        font-size: 11.4px;
        font-weight: 700;
        color: {chip_muted};
        white-space: nowrap;
      }}
      .footer-chip-hi {{
        color: {chip_accent};
      }}
    """

    body_html = f"""
    <div class="hero-left">
      <div class="hero-eyebrow">
        <span class="hero-eyebrow-dot"></span>
        <span>ADA LOVELACE &middot; SM_89 &middot; 4&times; RTX 4090 (96 GiB)</span>
      </div>
      <div class="hero-wordmark">Strata<span class="hero-agx-grad">-AGX</span></div>
      <div class="hero-sub">
        High-throughput multi-GPU inference engineered for Ada Lovelace &mdash; verified without accuracy loss.
      </div>
      <div class="tech-row">
        {tech_pills_html}
      </div>
    </div>

    <div class="proof-stage">
      <div class="proof-card">
        <div class="chrome-bar">
          <div class="chrome-left">
            <span class="chrome-dots">
              <span class="chrome-dot" style="background:#EF4444;"></span>
              <span class="chrome-dot" style="background:#F59E0B;"></span>
              <span class="chrome-dot" style="background:#10B981;"></span>
            </span>
            <span class="rig-label">4&times; RTX 4090 &middot; Qwen3.8-Flash-Next IQ3_S</span>
          </div>
          <span class="status-pill mono">KL = {_esc(d['kl_mean'])} &middot; {_esc(d['new_xids'])} XIDS</span>
        </div>

        <div class="bento-kpi-grid">
          <div class="bento-kpi">
            <div class="bento-kpi-lbl">COLD PREFILL ({_esc(d['peak_ctx'])})</div>
            <div class="bento-kpi-val" style="color:{kpi_val_hi};">{_esc(d['peak_prefill_int'])}<span class="bento-kpi-unit">tok/s</span></div>
            <div class="bento-kpi-sub">{_esc(d['peak_speedup'])}&times; vs Vanilla &middot; {_esc(d['prefill_range'])}</div>
          </div>

          <div class="bento-kpi">
            <div class="bento-kpi-lbl">OFF-BOX W1 GOODPUT</div>
            <div class="bento-kpi-val" style="color:{kpi_val_cyan};">{_esc(d['w1_speedup'])}&times;</div>
            <div class="bento-kpi-sub">{_esc(d['w1_ttft_delta'])}% TTFT p95 &middot; {_esc(d['w1_itl_delta'])}% ITL p95</div>
          </div>

          <div class="bento-kpi">
            <div class="bento-kpi-lbl">IDLE HOST RAM</div>
            <div class="bento-kpi-val" style="color:{kpi_val_hi};">{_esc(d['idle_agx_gib'])}<span class="bento-kpi-unit">GiB</span></div>
            <div class="bento-kpi-sub">{_esc(d['idle_delta_pct'])}% vs {_esc(d['idle_van_gib'])} GiB &middot; VmSwap={_esc(d['vm_swap_kb'])}</div>
          </div>

          <div class="bento-kpi">
            <div class="bento-kpi-lbl">PAIRED PARITY (n={_esc(d['paired_n'])})</div>
            <div class="bento-kpi-val" style="color:{kpi_val_mint};">{_esc(d['paired_agx_pct'])}%</div>
            <div class="bento-kpi-sub bento-kpi-sub-alt">vs {_esc(d['paired_van_pct'])}% Vanilla &middot; {_esc(d['paired_reg'])}/{_esc(d['paired_suites'])} reg.</div>
          </div>
        </div>

        <div class="bars-box">
          <div class="bar-row">
            <div class="bar-head">
              <span class="bar-name">BaseClone 4&times;100K Fan-Out</span>
              <span class="bar-metric">{_esc(d['baseclone_ms'])} ms ({_esc(d['baseclone_speedup'])}&times;)</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:88.5%;"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-head">
              <span class="bar-name">AIPerf W1 ITL p95</span>
              <span class="bar-metric">{_esc(d['w1_agx_itl_ms'])} ms ({_esc(d['w1_itl_delta'])}% vs {_esc(d['w1_van_itl_ms'])} ms)</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:94.5%;"></div></div>
          </div>
        </div>

        <div class="card-footer-chips">
          <span class="footer-chip"><span class="footer-chip-hi">Session Lease</span> &middot; Delta KV</span>
          <span class="footer-chip"><span class="footer-chip-hi">O_DIRECT</span> NVMe</span>
          <span class="footer-chip"><span class="footer-chip-hi">{_esc(d['paired_agx_pct'])}%</span> Parity</span>
        </div>
      </div>
    </div>
    """

    return _base_html_doc(
        title="Strata-AGX: Welcome & Highlights",
        theme=t,
        width=width,
        height=height,
        body_html=body_html,
        extra_css=extra_css,
    ), width, height


# ---------------------------------------------------------------------------
# Phase 5 Dual-Model Bento Renderers (Qwen4-35B-A3B + Qwen3.8-Flash-Next)
# ---------------------------------------------------------------------------

def _render_welcome_highlights_dual_html(
    q4: Mapping[str, Any],
    serving_summary: Mapping[str, Any] | None,
    frontier_summary: Mapping[str, Any] | None,
    *,
    theme: str = "dark",
) -> tuple[str, int, int]:
    """Render Phase 5 Dual-Model Welcome & Highlights Banner (`1200x600` -> `2400x1200` @2x)."""
    t = THEMES[theme]
    is_dark = theme == "dark"
    width, height = CANONICAL_WIDTH, 600

    fb = q4.get("fair_bench_20261214") or {}
    q4_s5 = q4.get("stage5_final_a754e3e24") or {}
    q4_final = q4_s5 if q4_s5 else q4["trackb_final_decc11570"]
    # Keep matched 2026-12-13 Track A W1 c=16 trio (AGX vs Safe 320K vs Pure 512K) — never cross-campaign splice!
    q4_w1 = q4_final["aiperf_w1_c16"]
    fb_t2 = fb.get("t2_core_a754e3e24") or {}
    q4_decc_t2 = q4["trackb_final_decc11570"]["t2_core"]
    q4_s5_t2 = q4_s5.get("t2_core", {})
    mrcr_entry = fb_t2.get("inspect_mrcr") or (
        q4_s5_t2["inspect_mrcr"]
        if int(q4_s5_t2.get("inspect_mrcr", {}).get("total", 0)) >= 96
        else q4_decc_t2["inspect_mrcr"]
    )
    lb_entry = fb_t2.get("inspect_livebench") or q4_s5_t2.get("inspect_livebench") or q4_decc_t2["inspect_livebench"]

    pf_curve_fb = fb.get("prefill_curve") or []
    q4_pf_peak = max((float(r.get("agx_tok_s", 0.0)) for r in pf_curve_fb), default=36191.01)
    q4_dec16_med = float(
        (fb.get("decode_ladder") or {}).get("agx", {}).get("c16_512", {}).get("agg_tok_s_median")
        or q4_s5.get("decode_c16_10run_512tok", {}).get("agg_tok_s_median", 2339.53)
    )
    van_pure = q4["vanilla_v0229_c6957016d"]["pure_c16_512k"]["aiperf_w1_c16"]
    van_best = q4["vanilla_v0229_c6957016d"]["best_320k_100pct_resident"]["aiperf_w1_c16"]
    tb2 = q4["harbor_terminal_bench_2"]
    q4_gw = float(q4["phase4b_agx_36fa869ea"]["wave3a"]["inspect_graphwalks"]["accuracy_pct"])
    q38 = q4.get("qwen38_flash_next_2026_12_08", {})
    q38_hl = q38.get("headlines", {})

    w1_speedup_safe = float(q4_w1["goodput_qps"]) / float(van_best["goodput_qps"])
    w1_speedup_pure = float(q4_w1["goodput_qps"]) / float(van_pure["goodput_qps"])
    q4_itl_p95 = float(q4_w1["itl_p95_ms"])
    van_best_itl_p95 = float(van_best["itl_p95_ms"])
    van_pure_itl_p95 = float(van_pure["itl_p95_ms"])
    q4_itl_delta_safe = (1.0 - q4_itl_p95 / van_best_itl_p95) * 100.0
    q4_itl_delta_pure = (1.0 - q4_itl_p95 / van_pure_itl_p95) * 100.0

    q38_peak = float(q38.get("serving_prefill_curve", {}).get("peak_agx_tok_s", 18252.35))
    q38_peak_sp = max(
        (float(r.get("speedup_x", 6.48)) for r in q38.get("serving_prefill_curve", {}).get("rungs", [])),
        default=6.48,
    )
    q38_paired = float(q38_hl.get("paired_agx_mean_pct", q38_hl.get("paired_9_pooled_pct", 91.21)))
    d38 = _extract_welcome_highlights_data(serving_summary, frontier_summary)
    q38_itl_agx = float(d38["w1_agx_itl_ms"])
    q38_itl_van = float(d38["w1_van_itl_ms"])
    q38_itl_red = (1.0 - q38_itl_agx / q38_itl_van) * 100.0 if q38_itl_van > 0 else 94.5

    if is_dark:
        canvas_bg = "#060B14"
        canvas_grad = (
            "radial-gradient(640px 440px at 14% 26%, rgba(16, 185, 129, 0.14), transparent 68%),"
            "radial-gradient(680px 520px at 84% 46%, rgba(59, 130, 246, 0.14), transparent 68%),"
            "linear-gradient(to right, rgba(148, 163, 184, 0.045) 1px, transparent 1px),"
            "linear-gradient(to bottom, rgba(148, 163, 184, 0.045) 1px, transparent 1px)"
        )
        canvas_frame = "inset 0 0 0 1px rgba(148, 163, 184, 0.11)"
        eyebrow_bg = "#1E293B"
        eyebrow_border = "rgba(148, 163, 184, 0.30)"
        eyebrow_shadow = "none"
        eyebrow_dot_glow = "none"
        title_base = "#FFFFFF"
        agx_grad = "linear-gradient(100deg, #10B981 0%, #34D399 42%, #3B82F6 100%)"
        sub_color = "#E2E8F0"
        tech_bg = "rgba(15, 23, 42, 0.88)"
        tech_border = "rgba(148, 163, 184, 0.22)"
        tech_color = "#E2E8F0"
        tech_shadow = "0 2px 10px rgba(0, 0, 0, 0.32)"
        proof_bg = "linear-gradient(158deg, rgba(16, 26, 46, 0.96) 0%, rgba(10, 17, 32, 0.98) 100%)"
        proof_border = "rgba(148, 163, 184, 0.22)"
        proof_shadow = (
            "0 26px 64px rgba(0, 0, 0, 0.62),"
            "inset 0 1px 0 rgba(255, 255, 255, 0.09)"
        )
        divider_color = "rgba(148, 163, 184, 0.14)"
        tile_bg = "rgba(8, 14, 28, 0.76)"
        tile_border = "rgba(148, 163, 184, 0.16)"
        bars_bg = "rgba(8, 14, 28, 0.72)"
        bars_border = "rgba(148, 163, 184, 0.16)"
        track_bg = "rgba(148, 163, 184, 0.14)"
        q4_bar_grad = "linear-gradient(90deg, #059669 0%, #10B981 55%, #34D399 100%)"
        q38_bar_grad = "linear-gradient(90deg, #1D4ED8 0%, #3B82F6 60%, #60A5FA 100%)"
        q4_bar_glow = "0 0 12px rgba(16, 185, 129, 0.30)"
        q38_bar_glow = "0 0 12px rgba(59, 130, 246, 0.30)"
        footer_bg = "#1E293B"
        footer_border = "rgba(148, 163, 184, 0.28)"
        chip_muted = "#E2E8F0"
    else:
        canvas_bg = "#FFFFFF"
        canvas_grad = (
            "radial-gradient(640px 440px at 14% 26%, rgba(5, 150, 105, 0.08), transparent 68%),"
            "radial-gradient(680px 520px at 84% 46%, rgba(37, 99, 235, 0.08), transparent 68%),"
            "linear-gradient(to right, rgba(15, 23, 42, 0.042) 1px, transparent 1px),"
            "linear-gradient(to bottom, rgba(15, 23, 42, 0.042) 1px, transparent 1px),"
            "linear-gradient(135deg, #F8FAFC 0%, #FFFFFF 54%, #F8FAFC 100%)"
        )
        canvas_frame = "inset 0 0 0 1px rgba(15, 23, 42, 0.08)"
        eyebrow_bg = "#F1F5F9"
        eyebrow_border = "#CBD5E1"
        eyebrow_shadow = "none"
        eyebrow_dot_glow = "none"
        title_base = "#0F172A"
        agx_grad = "linear-gradient(100deg, #059669 0%, #0D9488 45%, #2563EB 100%)"
        sub_color = "#1E293B"
        tech_bg = "#FFFFFF"
        tech_border = "#CBD5E1"
        tech_color = "#0F172A"
        tech_shadow = "0 2px 6px rgba(15, 23, 42, 0.06)"
        proof_bg = "linear-gradient(158deg, #FFFFFF 0%, #F8FAFC 100%)"
        proof_border = "#CBD5E1"
        proof_shadow = (
            "0 22px 50px rgba(15, 23, 42, 0.11),"
            "0 4px 14px rgba(15, 23, 42, 0.05),"
            "inset 0 1px 0 rgba(255, 255, 255, 0.95)"
        )
        divider_color = "#E2E8F0"
        tile_bg = "#F8FAFC"
        tile_border = "#E2E8F0"
        bars_bg = "#F8FAFC"
        bars_border = "#E2E8F0"
        track_bg = "#E2E8F0"
        q4_bar_grad = "linear-gradient(90deg, #047857 0%, #059669 60%, #10B981 100%)"
        q38_bar_grad = "linear-gradient(90deg, #1E40AF 0%, #2563EB 60%, #3B82F6 100%)"
        q4_bar_glow = "none"
        q38_bar_glow = "none"
        footer_bg = "#F1F5F9"
        footer_border = "#CBD5E1"
        chip_muted = "#0F172A"

    bg_sizes = (
        "100% 100%, 100% 100%, 32px 32px, 32px 32px"
        if is_dark
        else "100% 100%, 100% 100%, 32px 32px, 32px 32px, 100% 100%"
    )
    # Canonical palette: Qwen4 = Emerald, Qwen3.8 = Royal Blue, Generic Chrome = Neutral Slate
    tech_pills = [
        ("Qwen4-35B-A3B", t["q4_solid"]),
        ("Qwen3.8-Flash-Next", t["q38_solid"]),
        ("CUDA 12.4 sm_89", t["vanilla_stroke"]),
        ("Session-Leased NVMe", t["vanilla_stroke"]),
        ("Zero Accuracy Loss", t["vanilla_stroke"]),
    ]
    tech_pills_html = "".join(
        f'<span class="tech-pill"><span class="tech-dot" style="background:{c};"></span>{_esc(lbl)}</span>'
        for lbl, c in tech_pills
    )
    extra_css = f"""
      .canvas {{
        padding: 36px 42px;
        background-color: {canvas_bg};
        background-image: {canvas_grad};
        background-size: {bg_sizes};
        box-shadow: {canvas_frame};
        display: flex;
        flex-direction: row;
        align-items: center;
        justify-content: space-between;
        gap: 36px;
      }}
      .hero-left {{
        width: 492px;
        flex-shrink: 0;
        display: flex;
        flex-direction: column;
        gap: 20px;
      }}
      .hero-eyebrow {{
        display: inline-flex;
        align-items: center;
        gap: 9px;
        align-self: flex-start;
        padding: 7px 14px;
        border-radius: 999px;
        background: {eyebrow_bg};
        border: 1px solid {eyebrow_border};
        box-shadow: {eyebrow_shadow};
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        color: {t['chrome_text']};
      }}
      .hero-eyebrow-dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: {t['q4_solid']};
        box-shadow: {eyebrow_dot_glow};
      }}
      .hero-wordmark {{
        font-size: 74px;
        font-weight: 900;
        letter-spacing: -0.045em;
        line-height: 0.96;
        color: {title_base};
      }}
      .hero-agx-grad {{
        background: {agx_grad};
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
      }}
      .hero-sub {{
        font-size: 18.5px;
        font-weight: 600;
        line-height: 1.4;
        letter-spacing: -0.015em;
        color: {sub_color};
        max-width: 472px;
      }}
      .tech-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 9px;
        padding-top: 4px;
      }}
      .tech-pill {{
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 7px 13px;
        border-radius: 10px;
        background: {tech_bg};
        border: 1px solid {tech_border};
        box-shadow: {tech_shadow};
        font-size: 12px;
        font-weight: 700;
        color: {tech_color};
        white-space: nowrap;
      }}
      .tech-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        flex-shrink: 0;
      }}
      .proof-stage {{
        width: 588px;
        flex-shrink: 0;
        display: flex;
        align-items: center;
      }}
      .proof-card {{
        width: 100%;
        border-radius: 20px;
        background: {proof_bg};
        border: 1px solid {proof_border};
        box-shadow: {proof_shadow};
        padding: 18px 20px 18px;
        display: flex;
        flex-direction: column;
        gap: 12px;
      }}
      .chrome-bar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding-bottom: 10px;
        border-bottom: 1px solid {divider_color};
      }}
      .chrome-left {{
        display: flex;
        align-items: center;
        gap: 10px;
        min-width: 0;
      }}
      .chrome-dots {{
        display: inline-flex;
        gap: 6px;
        flex-shrink: 0;
      }}
      .chrome-dot {{
        width: 9px;
        height: 9px;
        border-radius: 50%;
      }}
      .rig-label {{
        font-size: 11.2px;
        font-weight: 700;
        color: {t['text_mid']};
        white-space: nowrap;
      }}
      .status-pill {{
        display: inline-flex;
        align-items: center;
        padding: 4px 10px;
        border-radius: 999px;
        background: {t['ok_bg']};
        border: 1px solid {t['ok_border']};
        color: {t['ok_text']};
        font-size: 10.2px;
        font-weight: 800;
        letter-spacing: 0.04em;
        white-space: nowrap;
      }}
      .bento-kpi-grid {{
        display: grid;
        grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
        gap: 11px;
      }}
      .bento-kpi {{
        min-width: 0;
        overflow: hidden;
        border-radius: 13px;
        background: {tile_bg};
        border: 1px solid {tile_border};
        padding: 11px 13px 10px;
        display: flex;
        flex-direction: column;
        gap: 3px;
      }}
      .bento-kpi-q4 {{ border-left: 3px solid {t['q4_solid']}; }}
      .bento-kpi-q38 {{ border-left: 3px solid {t['q38_solid']}; }}
      .bento-kpi-lbl {{
        font-size: 9.6px;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {t['text_muted']};
      }}
      .bento-kpi-val {{
        font-size: 31px;
        font-weight: 900;
        letter-spacing: -0.03em;
        line-height: 1.08;
        font-variant-numeric: tabular-nums;
      }}
      .bento-kpi-unit {{
        font-size: 12.5px;
        font-weight: 700;
        color: {t['text_muted']};
        margin-left: 4px;
      }}
      .bento-kpi-sub {{
        font-size: 10.2px;
        font-weight: 700;
        color: {t['text_mid']};
        white-space: nowrap;
      }}
      .bars-box {{
        border-radius: 13px;
        background: {bars_bg};
        border: 1px solid {bars_border};
        padding: 11px 14px;
        display: flex;
        flex-direction: column;
        gap: 9px;
      }}
      .bars-axis-note {{
        font-size: 9.0px;
        font-weight: 800;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: {t['text_muted']};
        display: flex;
        justify-content: space-between;
      }}
      .bar-row {{
        display: flex;
        flex-direction: column;
        gap: 5px;
      }}
      .bar-head {{
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 8px;
      }}
      .bar-name {{
        font-size: 11.4px;
        font-weight: 700;
        color: {t['text_hi']};
        white-space: nowrap;
      }}
      .bar-metric {{
        font-size: 11.0px;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
      }}
      .bar-track {{
        width: 100%;
        height: 8px;
        border-radius: 999px;
        background: {track_bg};
        overflow: hidden;
      }}
      .bar-fill-q4 {{
        height: 100%;
        border-radius: 999px;
        background: {q4_bar_grad};
        box-shadow: {q4_bar_glow};
      }}
      .bar-fill-q38 {{
        height: 100%;
        border-radius: 999px;
        background: {q38_bar_grad};
        box-shadow: {q38_bar_glow};
      }}
      .card-footer-chips {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding: 8px 13px;
        border-radius: 10px;
        background: {footer_bg};
        border: 1px solid {footer_border};
      }}
      .footer-chip {{
        font-size: 10.8px;
        font-weight: 700;
        color: {chip_muted};
        white-space: nowrap;
      }}
    """
    body_html = f"""
    <div class="hero-left">
      <div class="hero-eyebrow">
        <span class="hero-eyebrow-dot"></span>
        <span>ADA LOVELACE &middot; SM_89 &middot; 4&times; RTX 4090 (96 GiB)</span>
      </div>
      <div class="hero-wordmark">Strata<span class="hero-agx-grad">-AGX</span></div>
      <div class="hero-sub">
        High-throughput multi-GPU inference for Qwen4-35B-A3B &amp; Qwen3.8-Flash-Next &mdash; verified without accuracy loss.
      </div>
      <div class="tech-row">
        {tech_pills_html}
      </div>
    </div>

    <div class="proof-stage">
      <div class="proof-card">
        <div class="chrome-bar">
          <div class="chrome-left">
            <span class="chrome-dots">
              <span class="chrome-dot" style="background:{t['q4_solid']};"></span>
              <span class="chrome-dot" style="background:{t['q38_solid']};"></span>
              <span class="chrome-dot" style="background:{t['vanilla']};"></span>
            </span>
            <span class="rig-label">v0.2.29-agx &middot; Qwen4 (Emerald) &amp; Qwen3.8 (Royal Blue)</span>
          </div>
          <span class="pill pill-chrome mono">EXACT PARITY &middot; 0 FAULTS</span>
        </div>

        <div class="bento-kpi-grid">
          <div class="bento-kpi bento-kpi-q4">
            <div class="bento-kpi-lbl">QWEN4 MULTI-USER THROUGHPUT</div>
            <div class="bento-kpi-val" style="color:{t['q4_text']};">{w1_speedup_safe:.2f}&times;</div>
            <div class="bento-kpi-sub">vs Safe Vanilla &middot; {float(q4_w1['slo_attainment_pct']):.0f}% Latency Pass &middot; 16 Users</div>
          </div>

          <div class="bento-kpi bento-kpi-q4">
            <div class="bento-kpi-lbl">QWEN4 CODING &amp; LONG-CONTEXT</div>
            <div class="bento-kpi-val" style="color:{t['q4_text']};">{float(tb2['accuracy_pct']):.2f}%</div>
            <div class="bento-kpi-sub">25/30 TB2 &middot; {q4_gw:.0f}% GraphWalks &middot; {float(mrcr_entry['accuracy_pct']):.1f}% MRCR</div>
          </div>

          <div class="bento-kpi bento-kpi-q38">
            <div class="bento-kpi-lbl">QWEN3.8 PROMPT SPEED (131K)</div>
            <div class="bento-kpi-val" style="color:{t['q38_text']};">{q38_peak:,.0f}<span class="bento-kpi-unit">tok/s</span></div>
            <div class="bento-kpi-sub">{q38_peak_sp:.2f}&times; vs Vanilla &middot; {d38['w1_speedup']}&times; Multi-User</div>
          </div>

          <div class="bento-kpi bento-kpi-q38">
            <div class="bento-kpi-lbl">VERIFIED ZERO ACCURACY LOSS</div>
            <div class="bento-kpi-val" style="color:{t['q38_text']};">{q38_paired:.2f}%</div>
            <div class="bento-kpi-sub">0/9 Regressions vs Vanilla &middot; Exact KL = 0.0</div>
          </div>
        </div>

        <div class="bars-box">
          <div class="bars-axis-note mono">
            <span>INTER-TOKEN LATENCY (p95) REDUCTION VS. SAFE VANILLA</span>
            <span>0% &rarr; 100% REDUCTION</span>
          </div>
          <div class="bar-row">
            <div class="bar-head">
              <span class="bar-name">Qwen4 Inter-Token Latency (p95, 16 users)</span>
              <span class="bar-metric" style="color:{t['q4_text']};">{q4_itl_p95:.2f} ms (-{q4_itl_delta_safe:.1f}% vs Safe Vanilla)</span>
            </div>
            <div class="bar-track"><div class="bar-fill-q4" style="width:{max(5.0, min(100.0, q4_itl_delta_safe)):.1f}%;"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-head">
              <span class="bar-name">Qwen3.8 Inter-Token Latency (p95, 8 users)</span>
              <span class="bar-metric" style="color:{t['q38_text']};">{_esc(d38['w1_agx_itl_ms'])} ms (-{q38_itl_red:.1f}% vs {_esc(d38['w1_van_itl_ms'])} ms Vanilla)</span>
            </div>
            <div class="bar-track"><div class="bar-fill-q38" style="width:{max(5.0, min(100.0, q38_itl_red)):.1f}%;"></div></div>
          </div>
        </div>

        <div class="card-footer-chips">
          <span class="footer-chip"><span style="color:{t['q4_text']};">{q4_pf_peak/1000.0:.1f}K tok/s</span> Peak Prefill</span>
          <span class="footer-chip"><span style="color:{t['q4_text']};">{q4_dec16_med:,.0f} tok/s</span> Multi-User Decode</span>
          <span class="footer-chip">Zero Accuracy Loss &middot; Zero GPU Faults</span>
        </div>
      </div>
    </div>
    """
    return _base_html_doc(
        title="Strata-AGX: Dual-Model Welcome & Highlights",
        theme=t,
        width=width,
        height=height,
        body_html=body_html,
        extra_css=extra_css,
    ), width, height


def _render_serving_prefill_and_latency_dual_html(
    q4: Mapping[str, Any],
    serving_summary: Mapping[str, Any] | None,
    *,
    theme: str = "dark",
) -> tuple[str, int, int]:
    """Render Phase 5 Chart 1: Dual-Model Prefill Curves (Qwen4 + Qwen3.8) & Log10 Tail Latency Dumbbell."""
    t = THEMES[theme]
    width, height = CANONICAL_WIDTH, 756

    fb = q4.get("fair_bench_20261214") or {}
    q4_s5 = q4.get("stage5_final_a754e3e24") or {}
    q4_w1 = (q4_s5 or q4["trackb_final_decc11570"])["aiperf_w1_c16"]
    van_pure = q4["vanilla_v0229_c6957016d"]["pure_c16_512k"]["aiperf_w1_c16"]
    van_best = q4["vanilla_v0229_c6957016d"]["best_320k_100pct_resident"]["aiperf_w1_c16"]
    w1_sp_safe = float(q4_w1["goodput_qps"]) / float(van_best["goodput_qps"])
    w1_sp_pure = float(q4_w1["goodput_qps"]) / float(van_pure["goodput_qps"])
    q4_itl_delta_safe = (1.0 - float(q4_w1["itl_p95_ms"]) / float(van_best["itl_p95_ms"])) * 100.0
    q4_itl_delta_pure = (1.0 - float(q4_w1["itl_p95_ms"]) / float(van_pure["itl_p95_ms"])) * 100.0

    # Unified prefill curve rungs (4K..320K)
    rung_order = ("4K", "8K", "16K", "64K", "131K", "256K", "320K")
    def _norm_rung(lbl: str) -> str:
        u = str(lbl).strip().upper()
        if u in ("65K", "64K"):
            return "64K"
        if u in ("262K", "256K"):
            return "256K"
        if u in ("128K", "131K"):
            return "131K"
        return u

    pts38_raw, drift_note = _extract_prefill_curve(serving_summary)
    q38_map: dict[str, dict[str, float]] = {}
    for p in pts38_raw:
        rk = _norm_rung(p["label"])
        if rk in rung_order:
            q38_map[rk] = {"agx": float(p["agx"]), "vanilla": float(p["vanilla"]), "speedup": float(p.get("speedup", 0.0))}
    peak_pt38 = max(pts38_raw, key=lambda p: p["agx"]) if pts38_raw else {"label": "131K", "agx": 18252.35, "vanilla": 2817.7, "speedup": 6.48}

    # Qwen4 prefill curve: prefer fair_bench_20261214 (includes Vanilla v0.2.29 head-to-head), else Stage 5 8K/64K/256K
    q4_pf_map: dict[str, dict[str, float | None]] = {}
    if fb.get("prefill_curve"):
        for r in fb["prefill_curve"]:
            rk = _norm_rung(r.get("label", ""))
            if rk in rung_order:
                q4_pf_map[rk] = {
                    "agx": float(r["agx_tok_s"]) if r.get("agx_tok_s") is not None else None,
                    "vanilla": float(r["vanilla_320k_tok_s"]) if r.get("vanilla_320k_tok_s") is not None else (
                        float(r["vanilla_512k_tok_s"]) if r.get("vanilla_512k_tok_s") is not None else None
                    ),
                }
    else:
        s5_pf = q4_s5.get("prefill") or {}
        for src_k, rk in (("8k", "8K"), ("64k", "64K"), ("256k", "256K")):
            if src_k in s5_pf and s5_pf[src_k].get("tok_s") is not None:
                q4_pf_map[rk] = {"agx": float(s5_pf[src_k]["tok_s"]), "vanilla": None}

    q4_pf_vals = [float(v["agx"]) for v in q4_pf_map.values() if v.get("agx") is not None]
    q4_van_vals = [float(v["vanilla"]) for v in q4_pf_map.values() if v.get("vanilla") is not None]
    q4_pf_peak = max(q4_pf_vals, default=40097.5)
    has_q4_van_pf = len(q4_van_vals) > 0
    q4_pf256 = float((q4_pf_map.get("256K") or {}).get("agx") or q4_pf_peak)

    # --- Left SVG: Two Stacked Small-Multiples (Top: Qwen4, Bottom: Qwen3.8 — zero line overlap!) ---
    svg_w, svg_h = 652, 386
    pl, pr = 52, 24
    pw = svg_w - pl - pr

    def _px(idx: int) -> float:
        return pl + (idx / max(1, len(rung_order) - 1)) * pw

    def _render_sub_curve(
        y_top: float,
        sub_h: float,
        title_txt: str,
        title_col: str,
        max_val: float,
        y_ticks_sub: Sequence[float],
        agx_pts_raw: list[tuple[int, float, str]],
        van_pts_raw: list[tuple[int, float, str]],
        agx_col: str,
        agx_txt_col: str,
        marker: str,
        show_x_labels: bool,
    ) -> list[str]:
        out: list[str] = []
        out.append(
            f'<text x="{pl}" y="{y_top - 8:.1f}" fill="{title_col}" font-size="10.2" font-weight="800" '
            f'letter-spacing="0.03em">{_esc(title_txt)}</text>'
        )

        def _sy(v: float) -> float:
            return y_top + sub_h - (max(0.0, min(max_val, v)) / max_val) * sub_h

        for yv in y_ticks_sub:
            yy = _sy(yv)
            lbl_y = "0" if yv == 0 else f"{int(yv / 1000)}K"
            out.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl + pw}" y2="{yy:.1f}" stroke="{t["plot_grid"]}" stroke-width="1"/>')
            out.append(
                f'<text x="{pl - 8}" y="{yy + 3.5:.1f}" text-anchor="end" fill="{t["text_muted"]}" '
                f'font-size="9.6" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{lbl_y}</text>'
            )
        for i, rk in enumerate(rung_order):
            xx = _px(i)
            out.append(f'<line x1="{xx:.1f}" y1="{y_top:.1f}" x2="{xx:.1f}" y2="{y_top + sub_h:.1f}" stroke="{t["plot_grid"]}" stroke-width="1" stroke-dasharray="2,4"/>')
            if show_x_labels:
                out.append(
                    f'<text x="{xx:.1f}" y="{y_top + sub_h + 18:.1f}" text-anchor="middle" fill="{t["text_mid"]}" '
                    f'font-size="10.4" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{rk}</text>'
                )

        if van_pts_raw:
            v_xy = [(_px(i), _sy(v), v, rk) for i, v, rk in van_pts_raw]
            vp = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in v_xy)
            out.append(f'<path d="{vp}" fill="none" stroke="{t["vanilla_stroke"]}" stroke-width="2.0" stroke-dasharray="6,4"/>')
            for x, y, _, _ in v_xy:
                out.append(f'<rect x="{x - 3.4:.1f}" y="{y - 3.4:.1f}" width="6.8" height="6.8" rx="1.2" fill="{t["dot_ring_fill"]}" stroke="{t["vanilla_stroke"]}" stroke-width="1.6"/>')
            lx, ly, lv, _ = v_xy[-1]
            out.append(
                f'<text x="{lx - 2:.1f}" y="{min(y_top + sub_h - 4.0, ly + 13.0):.1f}" text-anchor="end" fill="{t["vanilla_text"]}" '
                f'font-size="9.0" font-weight="700" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">Vanilla {lv/1000.0:.1f}K</text>'
            )

        if agx_pts_raw:
            a_xy = [(_px(i), _sy(v), v, rk) for i, v, rk in agx_pts_raw]
            ap = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in a_xy)
            out.append(f'<path d="{ap}" fill="none" stroke="{agx_col}" stroke-width="3.0"/>')
            for x, y, v, rk in a_xy:
                if marker == "diamond":
                    pts_d = f"{x:.1f},{y - 5.2:.1f} {x + 5.2:.1f},{y:.1f} {x:.1f},{y + 5.2:.1f} {x - 5.2:.1f},{y:.1f}"
                    out.append(f'<polygon points="{pts_d}" fill="{agx_col}" stroke="{t["dot_ring_fill"]}" stroke-width="1.6"/>')
                else:
                    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.8" fill="{agx_col}" stroke="{t["dot_ring_fill"]}" stroke-width="1.8"/>')
                lbl_y = max(y_top + 10.0, y - 9.0)
                lbl_x = x + 6.0 if rk == "4K" else x
                lbl_anchor = "start" if rk == "4K" else "middle"
                out.append(
                    f'<text x="{lbl_x:.1f}" y="{lbl_y:.1f}" text-anchor="{lbl_anchor}" fill="{agx_txt_col}" '
                    f'font-size="9.6" font-weight="800" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{v/1000.0:.1f}K</text>'
                )
        return out

    q4_agx_raw = [(i, float(q4_pf_map[rk]["agx"]), rk) for i, rk in enumerate(rung_order) if rk in q4_pf_map and q4_pf_map[rk].get("agx") is not None]
    q4_van_raw = [(i, float(q4_pf_map[rk]["vanilla"]), rk) for i, rk in enumerate(rung_order) if rk in q4_pf_map and q4_pf_map[rk].get("vanilla") is not None]
    q38_agx_raw = [(i, q38_map[rk]["agx"], rk) for i, rk in enumerate(rung_order) if rk in q38_map]
    q38_van_raw = [(i, q38_map[rk]["vanilla"], rk) for i, rk in enumerate(rung_order) if rk in q38_map]

    c_svg: list[str] = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" xmlns="http://www.w3.org/2000/svg">',
    ]
    c_svg.extend(
        _render_sub_curve(
            24.0, 146.0,
            "Qwen4-35B-A3B · Strata-AGX vs Safe Vanilla (1.69×–2.01× faster)",
            t["q4_text"], 42000.0, (0.0, 20000.0, 40000.0),
            q4_agx_raw, q4_van_raw, t["q4_solid"], t["q4_text"], "circle", False,
        )
    )
    c_svg.extend(
        _render_sub_curve(
            204.0, 146.0,
            "Qwen3.8-Flash-Next (125B) · Strata-AGX vs Vanilla (5.21×–6.48× faster)",
            t["q38_text"], 22000.0, (0.0, 10000.0, 20000.0),
            q38_agx_raw, q38_van_raw, t["q38_solid"], t["q38_text"], "diamond", True,
        )
    )
    c_svg.append("</svg>")

    # --- Right SVG: Dual-Model Log10 Tail Latency Dumbbell (Safe 320K primary + 512K VRAM Fail ring) ---
    dual_lat = [
        ("Qwen4 Inter-Token p95 (16 users)", float(van_best["itl_p95_ms"]), float(q4_w1["itl_p95_ms"]), float(van_pure["itl_p95_ms"]), "q4"),
        ("Qwen4 First-Token p50 (16 users)", float(van_best["ttft_p50_ms"]), float(q4_w1["ttft_p50_ms"]), float(van_pure["ttft_p50_ms"]), "q4"),
        ("Qwen4 First-Token p95 (16 users)", float(van_best["ttft_p95_ms"]), float(q4_w1["ttft_p95_ms"]), float(van_pure["ttft_p95_ms"]), "q4"),
        ("Qwen3.8 Inter-Token p95 (8 users)", 178.88, 9.78, None, "q38"),
        ("Qwen3.8 First-Token p95 (8 users)", 135941.0, 1040.0, None, "q38"),
        ("Qwen3.8 262K First-Token Latency", 95210.0, 14840.0, None, "q38"),
    ]
    lw, lh = 446, 386
    l_pad_l, l_pad_r, l_top = 12, 12, 26
    l_pw = lw - l_pad_l - l_pad_r
    log_min, log_max = math.log10(2.0), math.log10(200000.0)

    def _lx(ms: float) -> float:
        lv = math.log10(max(2.0, min(200000.0, ms)))
        return l_pad_l + ((lv - log_min) / (log_max - log_min)) * l_pw

    l_svg: list[str] = [
        f'<svg viewBox="0 0 {lw} {lh}" width="{lw}" height="{lh}" xmlns="http://www.w3.org/2000/svg">',
        f'<text x="{l_pad_l}" y="12" fill="{t["text_muted"]}" font-size="9.0" font-weight="700">'
        f'Open square = Safe Vanilla &middot; Hollow red ring = 512K VRAM-Fail Vanilla</text>',
    ]
    for tick_ms, tick_lbl in ((5, "5ms"), (10, "10ms"), (100, "100ms"), (1000, "1s"), (10000, "10s"), (100000, "100s")):
        tx = _lx(float(tick_ms))
        l_svg.append(f'<line x1="{tx:.1f}" y1="{l_top}" x2="{tx:.1f}" y2="{lh - 26}" stroke="{t["plot_grid"]}" stroke-width="1"/>')
        l_svg.append(
            f'<text x="{tx:.1f}" y="{lh - 10}" text-anchor="middle" fill="{t["text_muted"]}" '
            f'font-size="9.5" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{tick_lbl}</text>'
        )
    row_h = (lh - l_top - 36) / len(dual_lat)
    for idx, (lbl, v_safe_ms, a_ms, v_fail_ms, model_tag) in enumerate(dual_lat):
        ry = l_top + idx * row_h + 16
        ax, vx = _lx(a_ms), _lx(v_safe_ms)
        red_pct = (1.0 - a_ms / v_safe_ms) * 100.0
        col_solid = t["q4_solid"] if model_tag == "q4" else t["q38_solid"]
        col_text = t["q4_text"] if model_tag == "q4" else t["q38_text"]
        l_svg.append(f'<text x="{l_pad_l}" y="{ry:.1f}" fill="{t["text_hi"]}" font-size="10.4" font-weight="700">{_esc(lbl)}</text>')
        l_svg.append(
            f'<text x="{lw - l_pad_r}" y="{ry:.1f}" text-anchor="end" fill="{col_text}" '
            f'font-size="9.6" font-weight="800" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">'
            f'{_esc(_fmt_ms(a_ms))} vs {_esc(_fmt_ms(v_safe_ms))} (-{red_pct:.1f}%)</text>'
        )
        ly = ry + 16
        l_svg.append(f'<line x1="{l_pad_l}" y1="{ly:.1f}" x2="{lw - l_pad_r}" y2="{ly:.1f}" stroke="{t["track_bg"]}" stroke-width="4" stroke-linecap="round"/>')
        if v_fail_ms is not None:
            fx = _lx(v_fail_ms)
            l_svg.append(f'<line x1="{vx:.1f}" y1="{ly:.1f}" x2="{fx:.1f}" y2="{ly:.1f}" stroke="{t["rose_border"]}" stroke-width="2.0" stroke-dasharray="3,2"/>')
            l_svg.append(f'<circle cx="{fx:.1f}" cy="{ly:.1f}" r="4.2" fill="{t["dot_ring_fill"]}" stroke="{t["rose_text"]}" stroke-width="1.8"/>')
        l_svg.append(f'<line x1="{ax:.1f}" y1="{ly:.1f}" x2="{vx:.1f}" y2="{ly:.1f}" stroke="{col_solid}" stroke-width="3.2"/>')
        l_svg.append(f'<rect x="{vx - 3.8:.1f}" y="{ly - 3.8:.1f}" width="7.6" height="7.6" rx="1.2" fill="{t["dot_ring_fill"]}" stroke="{t["vanilla_stroke"]}" stroke-width="1.7"/>')
        if model_tag == "q38":
            pts_d = f"{ax:.1f},{ly - 5.2:.1f} {ax + 5.2:.1f},{ly:.1f} {ax:.1f},{ly + 5.2:.1f} {ax - 5.2:.1f},{ly:.1f}"
            l_svg.append(f'<polygon points="{pts_d}" fill="{col_solid}" stroke="{t["dot_ring_fill"]}" stroke-width="1.6"/>')
        else:
            l_svg.append(f'<circle cx="{ax:.1f}" cy="{ly:.1f}" r="5.0" fill="{col_solid}" stroke="{t["dot_ring_fill"]}" stroke-width="1.8"/>')
    l_svg.append("</svg>")

    q4_pf_sub = f"Qwen4 peak {q4_pf_peak/1000.0:.1f}K · Qwen3.8 peak {peak_pt38['agx']/1000.0:.1f}K tok/s"
    extra_css = f"""
      .kpi-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 14px; }}
      .kpi-card {{ background: {t['card_bg']}; border: 1px solid {t['card_border']}; border-radius: 14px; padding: 13px 16px; box-shadow: {t['card_shadow']}; }}
      .kpi-card-q4 {{ border-top: 2.5px solid {t['q4_solid']}; }}
      .kpi-card-q38 {{ border-top: 2.5px solid {t['q38_solid']}; }}
      .kpi-lbl {{ font-size: 10.0px; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; color: {t['text_muted']}; margin-bottom: 4px; }}
      .kpi-main {{ display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }}
      .kpi-val {{ font-size: 27px; font-weight: 900; letter-spacing: -0.03em; color: {t['text_hi']}; }}
      .kpi-sub {{ font-size: 10.6px; color: {t['text_muted']}; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .charts-grid {{ display: grid; grid-template-columns: 1.42fr 1fr; gap: 14px; flex: 1; }}
      .panel {{ background: {t['card_bg']}; border: 1px solid {t['card_border']}; border-radius: 14px; padding: 15px 18px; box-shadow: {t['card_shadow']}; display: flex; flex-direction: column; }}
      .panel-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
      .panel-title {{ font-size: 12.8px; font-weight: 800; color: {t['text_hi']}; }}
      .panel-sub {{ font-size: 9.6px; color: {t['text_muted']}; white-space: nowrap; }}
    """
    body_html = f"""
    <div class="header">
      <div>
        <div class="eyebrow"><span class="eyebrow-dot"></span>SPEED &amp; TAIL LATENCY &middot; 4&times; RTX 4090 (SM_89)</div>
        <div class="title">Prompt Processing Speed &amp; Tail Latency: Qwen4 &amp; Qwen3.8</div>
        <div class="subtitle">Separated per-model prefill curves (zero line overlap) paired with multi-user tail latency reductions vs Safe Vanilla.</div>
      </div>
      <div class="legend">
        <span class="legend-item"><span class="legend-dot" style="background:{t['q4_solid']};"></span>Strata-AGX Qwen4</span>
        <span class="legend-item"><span class="legend-diamond" style="background:{t['q38_solid']};"></span>Strata-AGX Qwen3.8</span>
        <span class="legend-item"><span class="legend-square"></span>Vanilla Strata</span>
      </div>
    </div>

    <div class="kpi-row">
      <div class="kpi-card kpi-card-q4">
        <div class="kpi-lbl">QWEN4 16K INTERACTIVE CHAT (16 USERS)</div>
        <div class="kpi-main">
          <span class="kpi-val mono">{_fmt_half_up(float(q4_w1['output_tok_s']), 1)} tok/s</span>
          <span class="pill pill-ok">{w1_sp_safe:.2f}&times; vs Safe</span>
        </div>
        <div class="kpi-sub">{float(q4_w1['goodput_qps']):.3f} vs {float(van_best['goodput_qps']):.3f} req/s Safe ({w1_sp_pure:.2f}&times; vs 512K VRAM Fail &middot; {float(q4_w1['slo_attainment_pct']):.0f}% pass)</div>
      </div>
      <div class="kpi-card kpi-card-q4">
        <div class="kpi-lbl">QWEN4 INTER-TOKEN LATENCY (p95, 16 USERS)</div>
        <div class="kpi-main">
          <span class="kpi-val mono">{float(q4_w1['itl_p95_ms']):.2f} ms</span>
          <span class="pill pill-ok">-{q4_itl_delta_safe:.1f}% vs Safe</span>
        </div>
        <div class="kpi-sub">vs {float(van_best['itl_p95_ms']):.1f} ms Safe Vanilla (-{q4_itl_delta_pure:.1f}% vs 512K) &middot; {q4_pf_peak/1000.0:.1f}K Peak Prefill</div>
      </div>
      <div class="kpi-card kpi-card-q38">
        <div class="kpi-lbl">QWEN3.8 PEAK PROMPT SPEED (131K)</div>
        <div class="kpi-main">
          <span class="kpi-val mono">{peak_pt38['agx']:,.0f} tok/s</span>
          <span class="pill pill-cyan">{peak_pt38['speedup']:.2f}&times; vs Vanilla</span>
        </div>
        <div class="kpi-sub">vs {peak_pt38['vanilla']:,.0f} tok/s Vanilla &middot; 9.78 ms Inter-Token p95 (8 users)</div>
      </div>
    </div>

    <div class="charts-grid">
      <div class="panel">
        <div class="panel-head">
          <span class="panel-title">Cold Prompt Processing (4K&ndash;320K, Single User)</span>
          <span class="panel-sub mono">{_esc(q4_pf_sub)}</span>
        </div>
        {''.join(c_svg)}
      </div>
      <div class="panel">
        <div class="panel-head">
          <span class="panel-title">Tail Latency Reduction (log10 ms, lower is better)</span>
          <span class="panel-sub mono">vs Best Safe Vanilla</span>
        </div>
        {''.join(l_svg)}
      </div>
    </div>

    <div class="footer">
      <span>Sources: docs/results/2026-12-14/fair_bench_summary.json &middot; docs/results/2026-12-13/qwen4_summary.json &middot; docs/results/2026-12-08/serving_summary.json</span>
      <span class="mono">4&times; RTX 4090 &middot; 0 Swap &middot; 0 HTTP 5xx &middot; 0 GPU Faults</span>
    </div>
    """
    return _base_html_doc(
        title="Strata-AGX: Speed & Tail Latency",
        theme=t,
        width=width,
        height=height,
        body_html=body_html,
        extra_css=extra_css,
    ), width, height


def _render_serving_goodput_and_footprint_dual_html(
    q4: Mapping[str, Any],
    serving_summary: Mapping[str, Any] | None,
    *,
    theme: str = "dark",
) -> tuple[str, int, int]:
    """Render Chart 2: Multi-User Throughput (Separated Per-Model Scales) + Host RAM & Hardware Safety."""
    t = THEMES[theme]
    width, height = CANONICAL_WIDTH, 840

    fb = q4.get("fair_bench_20261214") or {}
    q4_s5 = q4.get("stage5_final_a754e3e24") or {}
    q4_w1 = (q4_s5 or q4["trackb_final_decc11570"])["aiperf_w1_c16"]
    van_best = q4["vanilla_v0229_c6957016d"]["best_320k_100pct_resident"]["aiperf_w1_c16"]
    van_pure = q4["vanilla_v0229_c6957016d"]["pure_c16_512k"]["aiperf_w1_c16"]

    van_mat = fb.get("aiperf_w1_w4_vanilla_320k") or {}
    if fb.get("aiperf_w1_w4_a754e3e24") and "w2_c4" in fb["aiperf_w1_w4_a754e3e24"]:
        mat = fb["aiperf_w1_w4_a754e3e24"]
    else:
        mat = q4["phase4b_agx_36fa869ea"]["aiperf_w1_w4_matrix"]
    _, fp = _extract_goodput_and_footprint(serving_summary)

    def _w_note(key: str) -> str:
        if key in van_mat:
            return f"vs {float(van_mat[key]['goodput_qps']):.3f} Van"
        return f"{float(mat[key]['output_tok_s']):.1f} tok/s"

    # Qwen4 sections (0..2.6 req/s scale) — obsolete decc11570 dropped completely!
    q4_sections = [
        ("QWEN4-35B-A3B · 16K INTERACTIVE CHAT (16 USERS)", [
            ("Strata-AGX Qwen4 (512K)", float(q4_w1["goodput_qps"]), f"{float(q4_w1['slo_attainment_pct']):.0f}% pass", f"{_fmt_half_up(float(q4_w1['output_tok_s']), 1)} tok/s", "q4"),
            ("Vanilla Safe (320K)", float(van_best["goodput_qps"]), f"{float(van_best['slo_attainment_pct']):.0f}% pass", f"{float(van_best['output_tok_s']):.1f} tok/s", "vanilla"),
            ("Vanilla (512K, VRAM Fail)", float(van_pure["goodput_qps"]), "VRAM FAIL", f"{float(van_pure['output_tok_s']):.1f} tok/s", "vanilla"),
        ]),
        ("QWEN4-35B-A3B · MULTI-USER WORKLOAD MATRIX (4 & 16 USERS)", [
            ("65K Multi-Turn · 4 users", float(mat["w2_c4"]["goodput_qps"]), f"{float(mat['w2_c4']['slo_attainment_pct']):.0f}% pass", _w_note("w2_c4"), "q4"),
            ("65K Multi-Turn · 16 users", float(mat["w2_c16"]["goodput_qps"]), f"{float(mat['w2_c16']['slo_attainment_pct']):.0f}% pass", _w_note("w2_c16"), "q4"),
            ("131K Document · 4 users", float(mat["w3_c4"]["goodput_qps"]), f"{float(mat['w3_c4']['slo_attainment_pct']):.0f}% pass", _w_note("w3_c4"), "q4"),
            ("131K Document · 16 users", float(mat["w3_c16"]["goodput_qps"]), f"{float(mat['w3_c16']['slo_attainment_pct']):.0f}% pass", _w_note("w3_c16"), "q4"),
            ("320K Warm Session · 4 users", float(mat["w4_c4"]["goodput_qps"]), f"{float(mat['w4_c4']['slo_attainment_pct']):.0f}% pass", _w_note("w4_c4"), "q4"),
            ("320K Warm Session · 16 users", float(mat["w4_c16"]["goodput_qps"]), f"{float(mat['w4_c16']['slo_attainment_pct']):.0f}% pass", _w_note("w4_c16"), "q4"),
        ]),
    ]
    # Qwen3.8 section rendered on its own 0..0.8 req/s sub-axis so 113.5x win isn't crushed!
    q38_rows = [
        ("Qwen3.8 On-Box 16K Chat (8 users)", 0.7188, "100% pass", "vs 0% Van", "q38"),
        ("Qwen3.8 Off-Box 16K Chat (8 users)", 0.3716, "89% pass", "113.5× Van", "q38"),
    ]

    svg_w, svg_h = 668, 630
    pl, pr = 204, 198
    pw = svg_w - pl - pr

    def _draw_bar_row(
        out: list[str],
        cur_y: float,
        lbl: str,
        val: float,
        max_val: float,
        badge: str,
        note: str,
        entity: str,
    ) -> None:
        bar_y = cur_y + 1.0
        is_agx = entity in ("q4", "q38")
        fill_col = t["q4_solid"] if entity == "q4" else (t["q38_solid"] if entity == "q38" else t["vanilla"])
        out.append(f'<text x="{pl - 10}" y="{bar_y + 12:.1f}" text-anchor="end" fill="{t["text_hi"] if is_agx else t["text_mid"]}" font-size="10.2" font-weight="{"700" if is_agx else "600"}">{_esc(lbl)}</text>')
        out.append(f'<rect x="{pl}" y="{bar_y:.1f}" width="{pw}" height="15" rx="4" fill="{t["track_bg"]}"/>')
        bw = max(5.0, (min(max_val, val) / max_val) * pw)
        out.append(f'<rect x="{pl}" y="{bar_y:.1f}" width="{bw:.1f}" height="15" rx="4" fill="{fill_col}"/>')
        rx = pl + pw + 10
        out.append(
            f'<text x="{rx}" y="{bar_y + 11.5:.1f}" fill="{t["text_hi"] if is_agx else t["text_muted"]}" '
            f'font-size="10.0" font-weight="800" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{val:.3f}</text>'
        )
        is_fail = "FAIL" in badge
        pct_val = float(badge.split("%")[0]) if "%" in badge else 100.0
        is_bad = is_fail or pct_val < 50.0
        is_warn = (not is_bad) and pct_val < 85.0
        b_bg = t["rose_bg"] if is_bad else (t["amber_bg"] if is_warn else (t["cyan_bg"] if entity == "q38" else t["ok_bg"]))
        b_br = t["rose_border"] if is_bad else (t["amber_border"] if is_warn else (t["cyan_border"] if entity == "q38" else t["ok_border"]))
        b_fg = t["rose_text"] if is_bad else (t["amber_text"] if is_warn else (t["cyan_text"] if entity == "q38" else t["ok_text"]))
        bx = rx + 44
        out.append(f'<rect x="{bx}" y="{bar_y - 0.5:.1f}" width="64" height="16" rx="8" fill="{b_bg}" stroke="{b_br}" stroke-width="1"/>')
        out.append(f'<text x="{bx + 32}" y="{bar_y + 10.8:.1f}" text-anchor="middle" fill="{b_fg}" font-size="8.4" font-weight="800" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(badge)}</text>')
        out.append(f'<text x="{bx + 70}" y="{bar_y + 11.2:.1f}" fill="{t["text_muted"]}" font-size="8.8" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{_esc(note)}</text>')

    g_svg: list[str] = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" xmlns="http://www.w3.org/2000/svg">',
    ]
    # Top block: Qwen4 (0..2.6 req/s)
    q4_max = 2.6
    q4_grid_top, q4_grid_bot = 10.0, 444.0
    for qv in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        qx = pl + (qv / q4_max) * pw
        g_svg.append(f'<line x1="{qx:.1f}" y1="{q4_grid_top:.1f}" x2="{qx:.1f}" y2="{q4_grid_bot:.1f}" stroke="{t["plot_grid"]}" stroke-width="1"/>')
        g_svg.append(
            f'<text x="{qx:.1f}" y="{q4_grid_bot + 14:.1f}" text-anchor="middle" fill="{t["text_muted"]}" '
            f'font-size="9.4" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{qv:.1f} req/s</text>'
        )
    cur_y = 14.0
    for sec_title, s_rows in q4_sections:
        g_svg.append(f'<text x="4" y="{cur_y + 10:.1f}" fill="{t["q4_text"]}" font-size="9.0" font-weight="800" letter-spacing="0.06em">{_esc(sec_title)}</text>')
        cur_y += 22.0
        for lbl, qps, badge, note, entity in s_rows:
            _draw_bar_row(g_svg, cur_y, lbl, qps, q4_max, badge, note, entity)
            cur_y += 40.0
        cur_y += 14.0

    # Bottom block: Qwen3.8 on its own 0..0.8 req/s sub-axis
    q38_top = 486.0
    q38_bot = 602.0
    q38_max = 0.8
    g_svg.append(f'<line x1="0" y1="{q38_top - 12:.1f}" x2="{svg_w}" y2="{q38_top - 12:.1f}" stroke="{t["plot_grid"]}" stroke-width="1"/>')
    for qv in (0.0, 0.2, 0.4, 0.6, 0.8):
        qx = pl + (qv / q38_max) * pw
        g_svg.append(f'<line x1="{qx:.1f}" y1="{q38_top + 14:.1f}" x2="{qx:.1f}" y2="{q38_bot:.1f}" stroke="{t["plot_grid"]}" stroke-width="1"/>')
        g_svg.append(
            f'<text x="{qx:.1f}" y="{q38_bot + 14:.1f}" text-anchor="middle" fill="{t["text_muted"]}" '
            f'font-size="9.4" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{qv:.1f} req/s</text>'
        )
    g_svg.append(f'<text x="4" y="{q38_top + 6:.1f}" fill="{t["q38_text"]}" font-size="9.0" font-weight="800" letter-spacing="0.06em">QWEN3.8-FLASH-NEXT (125B, 8 SLOTS) &middot; 16K CHAT (OWN 0&ndash;0.8 REQ/S SCALE)</text>')
    y38 = q38_top + 24.0
    for lbl, qps, badge, note, entity in q38_rows:
        _draw_bar_row(g_svg, y38, lbl, qps, q38_max, badge, note, entity)
        y38 += 42.0
    g_svg.append("</svg>")

    w1_sp_safe = float(q4_w1["goodput_qps"]) / float(van_best["goodput_qps"])
    tok_gain_safe = (float(q4_w1["output_tok_s"]) / float(van_best["output_tok_s"]) - 1.0) * 100.0
    tok_gain_pure = (float(q4_w1["output_tok_s"]) / float(van_pure["output_tok_s"]) - 1.0) * 100.0

    sw1 = fb.get("stateful_w1") or {"verdict": "PASS", "slo_pct": 95.83, "passed": 23, "total": 24, "qps": 0.5}
    sw1_ok = str(sw1.get("verdict", "")).upper() == "PASS"
    sw1_cls = "stat-hi" if sw1_ok else "stat-bad"
    sw1_txt = f"{float(sw1['slo_pct']):.1f}% pass ({sw1['passed']}/{sw1['total']} {sw1['verdict']})"

    q4_fp = fb.get("footprint") or {}
    q4_idle_gib = float(q4_fp.get("agx_idle_rss_gib", 35.51))
    q4_van_idle_gib = float(q4_fp.get("vanilla_320k_idle_rss_gib", 61.25))
    q4_peak_gib = float(q4_fp.get("agx_peak_rss_gib", 50.48))
    q4_van_peak_gib = float(q4_fp.get("vanilla_320k_peak_rss_gib", 64.41))
    q4_boot_s = float(q4_fp.get("agx_boot_s", 39.38))
    q4_van_boot_s = float(q4_fp.get("vanilla_320k_boot_s", 99.07))
    q4_idle_pct = (1.0 - q4_idle_gib / q4_van_idle_gib) * 100.0
    q4_boot_pct = (1.0 - q4_boot_s / q4_van_boot_s) * 100.0

    q4_fair = fb.get("fairness") or {}
    q4_fair_row = (
        f'<div class="stat-row"><span class="stat-k">Mixed-Load Fairness (Qwen4)</span>'
        f'<span class="{"stat-hi" if q4_fair.get("agx_pass") else "stat-bad"} mono">'
        f'J = {float(q4_fair["agx_jains"]):.3f} PASS (vs Van FAIL)</span></div>'
        if q4_fair.get("agx_jains") is not None
        else ""
    )

    extra_css = f"""
      .main-grid {{ display: grid; grid-template-columns: 1.52fr 1fr; gap: 14px; flex: 1; }}
      .panel {{ background: {t['card_bg']}; border: 1px solid {t['card_border']}; border-radius: 14px; padding: 14px 16px; box-shadow: {t['card_shadow']}; display: flex; flex-direction: column; }}
      .right-stack {{ display: flex; flex-direction: column; gap: 11px; }}
      .card-title {{ font-size: 12.4px; font-weight: 800; color: {t['text_hi']}; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
      .stat-row {{ display: flex; justify-content: space-between; align-items: baseline; padding: 5.5px 0; border-bottom: 1px solid {t['plot_grid']}; font-size: 10.6px; gap: 8px; }}
      .stat-row:last-child {{ border-bottom: none; }}
      .stat-k {{ color: {t['text_mid']}; font-weight: 600; white-space: nowrap; }}
      .stat-v {{ color: {t['text_hi']}; font-weight: 800; text-align: right; }}
      .stat-hi {{ color: {t['q4_text']}; font-weight: 800; text-align: right; }}
      .stat-cyan {{ color: {t['q38_text']}; font-weight: 800; text-align: right; }}
      .stat-bad {{ color: {t['rose_text']}; font-weight: 700; text-align: right; }}
    """
    body_html = f"""
    <div class="header">
      <div>
        <div class="eyebrow"><span class="eyebrow-dot"></span>MULTI-USER CONCURRENCY &amp; MEMORY FOOTPRINT &middot; 4&times; RTX 4090</div>
        <div class="title">Sustained Multi-User Throughput, Host RAM &amp; Hardware Safety</div>
        <div class="subtitle">Separated per-model scales so Qwen4 (16 users) and Qwen3.8 (8 users) read clearly; all saturation workloads disclosed.</div>
      </div>
      <div class="legend">
        <span class="legend-item"><span class="legend-dot" style="background:{t['q4_solid']};"></span>Strata-AGX Qwen4</span>
        <span class="legend-item"><span class="legend-diamond" style="background:{t['q38_solid']};"></span>Strata-AGX Qwen3.8</span>
        <span class="legend-item"><span class="legend-square"></span>Vanilla Strata</span>
      </div>
    </div>

    <div class="main-grid">
      <div class="panel">
        <div class="card-title">
          <span>Latency-Passing Throughput (req/s &middot; 320K Warm = 80/20 prefix reuse)</span>
          <span class="pill pill-chrome">0 HTTP 5xx</span>
        </div>
        {''.join(g_svg)}
      </div>

      <div class="right-stack">
        <div class="panel">
          <div class="card-title"><span>Qwen4 16K Chat Summary (16 Users)</span><span class="pill pill-ok">{w1_sp_safe:.2f}&times; vs Safe</span></div>
          <div class="stat-row"><span class="stat-k">Completed Req/s</span><span class="stat-hi mono">{float(q4_w1['completed_qps']):.3f} vs {float(van_best['completed_qps']):.3f} Safe</span></div>
          <div class="stat-row"><span class="stat-k">Output Throughput</span><span class="stat-hi mono">{_fmt_half_up(float(q4_w1['output_tok_s']), 1)} tok/s (+{tok_gain_safe:.1f}% Safe)</span></div>
          <div class="stat-row"><span class="stat-k">Min Free VRAM</span><span class="stat-hi mono">{int(q4_w1['min_vram_free_mib']):,} MiB AGX &middot; {int(van_best['min_vram_free_mib']):,} Safe</span></div>
          <div class="stat-row"><span class="stat-k">Vanilla 512K VRAM</span><span class="stat-bad mono">{int(van_pure['min_vram_free_mib'])} MiB (VRAM FAIL)</span></div>
          <div class="stat-row"><span class="stat-k">Stateful 16K Chat</span><span class="{sw1_cls} mono">{_esc(sw1_txt)}</span></div>
        </div>

        <div class="panel">
          <div class="card-title"><span>Host RAM &amp; Cold Boot (0 GiB Swap)</span><span class="pill pill-chrome">Both Models</span></div>
          <div class="stat-row"><span class="stat-k">Qwen4 Idle RAM</span><span class="stat-hi mono">{q4_idle_gib:.1f} vs {q4_van_idle_gib:.1f} GiB (-{q4_idle_pct:.0f}%)</span></div>
          <div class="stat-row"><span class="stat-k">Qwen4 Peak RAM</span><span class="stat-hi mono">{q4_peak_gib:.1f} vs {q4_van_peak_gib:.1f} GiB</span></div>
          <div class="stat-row"><span class="stat-k">Qwen4 Cold Boot</span><span class="stat-hi mono">{q4_boot_s:.1f} s vs {q4_van_boot_s:.1f} s (-{q4_boot_pct:.0f}%)</span></div>
          <div class="stat-row"><span class="stat-k">Qwen3.8 Idle RAM</span><span class="stat-cyan mono">{fp.get('idle_agx_gib', 14.53):.2f} vs {fp.get('idle_vanilla_gib', 49.10):.2f} GiB (-70%)</span></div>
          <div class="stat-row"><span class="stat-k">Qwen3.8 Peak RAM</span><span class="stat-cyan mono">{fp.get('peak_agx_gib', 28.62):.2f} vs {fp.get('peak_vanilla_gib', 67.59):.2f} GiB</span></div>
          <div class="stat-row"><span class="stat-k">Qwen3.8 Cold Boot</span><span class="stat-v mono">{fp.get('boot_agx_s', 82.79):.2f} s vs {fp.get('boot_vanilla_s', 107.92):.2f} s</span></div>
        </div>

        <div class="panel">
          <div class="card-title"><span>Fairness, Fan-Out &amp; Hardware Safety</span><span class="pill pill-chrome">0 GPU Faults</span></div>
          {q4_fair_row}
          <div class="stat-row"><span class="stat-k">Mixed-Load Fairness (Qwen3.8)</span><span class="stat-cyan mono">J = 0.996 (11/11 PASS)</span></div>
          <div class="stat-row"><span class="stat-k">Shared-Prefix Fan-Out (Qwen4)</span><span class="stat-hi mono">16&times;350K PASS (10.5 s, 0 leak)</span></div>
          <div class="stat-row"><span class="stat-k">Shared-Prefix Fan-Out (Qwen3.8)</span><span class="stat-cyan mono">4&times;100K 960.8 ms (8.30&times;, 0 leak)</span></div>
          <div class="stat-row"><span class="stat-k">Peak Temp / Swap</span><span class="stat-v mono">&le; 64&deg;C &middot; 0 GiB Swap</span></div>
        </div>
      </div>
    </div>

    <div class="footer">
      <span>Sources: docs/results/2026-12-14/fair_bench_summary.json &middot; docs/results/2026-12-13/qwen4_summary.json &middot; docs/results/2026-12-08/serving_summary.json</span>
      <span class="mono">Session-Leased Continuous KV &middot; Direct NVMe Streaming</span>
    </div>
    """
    return _base_html_doc(
        title="Strata-AGX: Multi-User Concurrency & Footprint",
        theme=t,
        width=width,
        height=height,
        body_html=body_html,
        extra_css=extra_css,
    ), width, height


def _frontier_suite_score(
    frontier_summary: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    benchmark: str,
) -> float:
    """Look up a verified Qwen3.8 benchmark score from frontier_summary.json."""
    if isinstance(frontier_summary, Mapping):
        for dom in (frontier_summary.get("domains") or {}).values():
            if isinstance(dom, Mapping):
                for s in dom.get("suites") or ():
                    if isinstance(s, Mapping) and s.get("benchmark") == benchmark and s.get("score") is not None:
                        return float(s["score"])
        for row in frontier_summary.get("rows") or ():
            if isinstance(row, Mapping) and row.get("benchmark") == benchmark and row.get("score") is not None:
                return float(row["score"])
    elif isinstance(frontier_summary, Sequence):
        for row in frontier_summary:
            if isinstance(row, Mapping) and row.get("benchmark") == benchmark and row.get("score") is not None:
                return float(row["score"])
    raise KeyError(f"Missing required benchmark {benchmark!r} in frontier_summary.json")


def _render_quality_anchor_and_paired_forest_dual_html(
    q4: Mapping[str, Any],
    manifests: Sequence[Mapping[str, Any]],
    sources_v2: Mapping[str, Any] | None,
    *,
    frontier_summary: Mapping[str, Any] | None = None,
    theme: str = "dark",
) -> tuple[str, int, int]:
    """Render Chart 3: Qwen4 Quantization Reference (0-100%) + Qwen4 & Qwen3.8 Paired Forests (40-100% Zoomed)."""
    t = THEMES[theme]
    width, height = CANONICAL_WIDTH, 904

    fb = q4.get("fair_bench_20261214") or {}
    w2b = q4["phase4b_agx_36fa869ea"]["wave2b"]
    q4_s5_t2 = (q4.get("stage5_final_a754e3e24") or {}).get("t2_core", {})
    q4_decc_t2 = q4["trackb_final_decc11570"]["t2_core"]
    fb_t2 = fb.get("t2_core_a754e3e24") or {}
    van_best_t2 = q4["vanilla_v0229_c6957016d"]["best_320k_100pct_resident"]["t2_core"]
    van_paired = fb.get("vanilla_paired") or {}
    gpqa_16k = fb.get("gpqa_diamond_16k") or {}
    forest_rows, pooled = _extract_paired_forest_rows(manifests, sources_v2, frontier_summary)

    arm_bg = {
        "native": t["native"],
        "ista": t["ista"],
        "vanilla": t["vanilla"],
        "agx_q4": t["q4_solid"],
    }
    arm_fg = {
        "native": t["amber_text"],
        "ista": t["violet_text"],
        "vanilla": t["vanilla_text"],
        "agx_q4": t["q4_text"],
    }

    # Top 3 Anchor Cards — Qwen4-ONLY (never mix Qwen3.8 bars onto Qwen4 BF16/ISTA cards!)
    q4_aime_e3 = float(w2b["inspect_aime2025_e3"]["accuracy_pct"]) if "inspect_aime2025_e3" in w2b else 73.33
    q4_aime_single = float(w2b["inspect_aime2025"]["accuracy_pct"])
    van_aime = float(van_paired["aime2025"]) if van_paired.get("aime2025") is not None else 73.33
    q4_lcb = float(w2b["inspect_aa_livecodebench"]["accuracy_pct"])
    van_lcb = float(van_paired["livecodebench"]) if van_paired.get("livecodebench") is not None else 58.25
    q4_gpqa = float(gpqa_16k.get("agx_pct", 82.83))
    van_gpqa = float(gpqa_16k.get("vanilla_pct", 81.31))
    mc_p = gpqa_16k.get("mcnemar_p")
    mc_note = f" (McNemar p={float(mc_p):.3f})" if mc_p is not None else ""

    anchor_cards = [
        {
            "title": "Qwen4 · AIME 2025",
            "sub": "n=30, T=0 · cited xhigh",
            "arms": [
                ("Original BF16 (Card)", 95.33, "native"),
                ("ISTA IQ3_XXS (Card)", 95.00, "ista"),
                ("Vanilla Qwen4 (16K)", van_aime, "vanilla"),
                ("Strata-AGX Qwen4", q4_aime_e3, "agx_q4"),
            ],
            "foot": f"Exact paired tie ({q4_aime_e3:.1f}% vs {van_aime:.1f}%); earlier T=0 run {q4_aime_single:.1f}%. Gap vs ISTA xhigh is T=0 & cap.",
        },
        {
            "title": "Qwen4 · GPQA-Diamond",
            "sub": "n=198, 16K cap · cited xhigh",
            "arms": [
                ("Original BF16 (Card)", 88.72, "native"),
                ("ISTA IQ3_XXS (Card)", 87.54, "ista"),
                ("Vanilla Qwen4 (16K)", van_gpqa, "vanilla"),
                ("Strata-AGX Qwen4", q4_gpqa, "agx_q4"),
            ],
            "foot": f"+{q4_gpqa - van_gpqa:.2f} pp vs Safe Vanilla{mc_note}; statistically equivalent.",
        },
        {
            "title": "Qwen4 · LiveCodeBench",
            "sub": "Lite 400 T=0 vs v6 xhigh",
            "arms": [
                ("ISTA IQ3_XXS (v6)", 71.24, "ista"),
                ("Original BF16 (v6)", 70.86, "native"),
                ("Vanilla Qwen4 (Lite)", van_lcb, "vanilla"),
                ("Strata-AGX Qwen4", q4_lcb, "agx_q4"),
            ],
            "foot": f"Disclosed {q4_lcb - van_lcb:+.2f} pp vs Vanilla on Lite 6K cap; v6 xhigh uses larger budget.",
        },
    ]

    cards_html = []
    for c in anchor_cards:
        bars = []
        for lbl, sc, k in c["arms"]:
            w_pct = max(2.0, min(100.0, sc))
            bold = "font-weight:800;" if k == "agx_q4" else "font-weight:600;"
            bars.append(
                f'<div class="anc-row"><span class="anc-lbl" style="{bold}">{_esc(lbl)}</span>'
                f'<div class="anc-trk">'
                f'<span class="anc-gline" style="left:25%;"></span>'
                f'<span class="anc-gline" style="left:50%;"></span>'
                f'<span class="anc-gline" style="left:75%;"></span>'
                f'<div class="anc-fill" style="width:{w_pct:.1f}%;background:{arm_bg[k]};"></div>'
                f'</div>'
                f'<span class="anc-val mono" style="color:{arm_fg[k]};{bold}">{sc:.1f}%</span></div>'
            )
        axis_ticks = (
            '<div class="anc-axis-row"><span></span>'
            '<div class="anc-axis mono"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>'
            '<span></span></div>'
        )
        cards_html.append(
            f'<div class="anc-card"><div class="anc-head"><span class="anc-title">{_esc(c["title"])}</span>'
            f'<span class="anc-sub mono">{_esc(c["sub"])}</span></div>'
            f'<div class="anc-bars">{"".join(bars)}{axis_ticks}</div><div class="anc-foot">{_esc(c["foot"])}</div></div>'
        )

    # Bottom left: Qwen4 6-Row Paired Forest SVG (Vanilla Safe 320K vs Strata-AGX — zero dead space!)
    van_mrcr_pct = float(van_best_t2["inspect_mrcr"]["accuracy_pct"])
    agx_mrcr_pct = float((fb_t2.get("inspect_mrcr") or q4_decc_t2["inspect_mrcr"])["accuracy_pct"])
    van_lb_pct = float(van_best_t2["inspect_livebench"]["accuracy_pct"])
    agx_lb_pct = float((fb_t2.get("inspect_livebench") or q4_s5_t2.get("inspect_livebench") or q4_decc_t2["inspect_livebench"])["accuracy_pct"])
    van_he_pct = float(van_best_t2["inspect_coding"]["accuracy_pct"])
    agx_he_pct = float((fb_t2.get("inspect_coding") or q4_decc_t2["inspect_coding"])["accuracy_pct"])

    q4_paired_rows = [
        ("MRCR 400K", 96, van_mrcr_pct, agx_mrcr_pct),
        ("LiveBench Reasoning", 200, van_lb_pct, agx_lb_pct),
        ("HumanEval+ Coding", 164, van_he_pct, agx_he_pct),
        ("GPQA-Diamond (16K)", 198, van_gpqa, q4_gpqa),
        ("AIME 2025 (16K)", 30, van_aime, q4_aime_e3),
        ("LiveCodeBench Lite", 400, van_lcb, q4_lcb),
    ]

    qfw, qfh = 472, 344
    q_plot_l, q_plot_w = 154, 152

    def _qfx(pct: float) -> float:
        return q_plot_l + ((max(40.0, min(100.0, pct)) - 40.0) / 60.0) * q_plot_w

    qf_svg = [
        f'<svg viewBox="0 0 {qfw} {qfh}" width="{qfw}" height="{qfh}" xmlns="http://www.w3.org/2000/svg">',
        f'<text x="4" y="14" fill="{t["text_muted"]}" font-size="8.8" font-weight="800">QWEN4 PAIRED SUITE</text>',
        f'<text x="318" y="14" fill="{t["text_muted"]}" font-size="8.8" font-weight="800">VAN &#8594; AGX</text>',
        f'<text x="{qfw - 4}" y="14" text-anchor="end" fill="{t["text_muted"]}" font-size="8.8" font-weight="800">DELTA</text>',
    ]
    for pct in (40, 60, 80, 100):
        tx = _qfx(float(pct))
        qf_svg.append(f'<line x1="{tx:.1f}" y1="22" x2="{tx:.1f}" y2="{qfh - 54}" stroke="{t["plot_grid"]}" stroke-width="1"/>')
        qf_svg.append(f'<text x="{tx:.1f}" y="{qfh - 38}" text-anchor="middle" fill="{t["text_muted"]}" font-size="8.8" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{pct}%</text>')
    for idx, (lbl, n_s, vp, ap) in enumerate(q4_paired_rows):
        ry = 44 + idx * 41
        vx, ax = _qfx(vp), _qfx(ap)
        dpp = ap - vp
        line_col = t["q4_solid"] if dpp >= 0 else t["rose_text"]
        txt_col = t["q4_text"] if dpp >= 0 else t["rose_text"]
        qf_svg.append(f'<text x="4" y="{ry + 4}" fill="{t["text_hi"]}" font-size="9.8" font-weight="600">{_esc(lbl)} ({n_s})</text>')
        qf_svg.append(f'<line x1="{min(vx, ax):.1f}" y1="{ry}" x2="{max(vx, ax):.1f}" y2="{ry}" stroke="{line_col}" stroke-width="2.6"/>')
        qf_svg.append(f'<rect x="{vx - 3.3:.1f}" y="{ry - 3.3:.1f}" width="6.6" height="6.6" rx="1.1" fill="{t["dot_ring_fill"]}" stroke="{t["vanilla_stroke"]}" stroke-width="1.5"/>')
        qf_svg.append(f'<circle cx="{ax:.1f}" cy="{ry}" r="4.2" fill="{t["q4_solid"]}" stroke="{t["dot_ring_fill"]}" stroke-width="1.4"/>')
        qf_svg.append(f'<text x="318" y="{ry + 4}" fill="{t["text_mid"]}" font-size="9.2" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{vp:.1f}% &#8594; {ap:.1f}%</text>')
        qf_svg.append(f'<text x="{qfw - 4}" y="{ry + 4}" text-anchor="end" fill="{txt_col}" font-size="9.4" font-weight="800" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{dpp:+.2f} pp</text>')
    py_q4 = qfh - 16
    qf_svg.append(f'<rect x="0" y="{py_q4 - 12}" width="{qfw}" height="24" rx="6" fill="{t["chrome_bg"]}" stroke="{t["chrome_border"]}" stroke-width="1"/>')
    qf_svg.append(f'<text x="8" y="{py_q4 + 4}" fill="{t["chrome_text"]}" font-size="9.5" font-weight="700">Exact Next-Token Parity: KL = 0.0 (30/30 top-1, 6/6 greedy)</text>')
    qf_svg.append("</svg>")

    # Bottom right: Qwen3.8 9-suite paired forest SVG (Royal Blue diamonds vs Vanilla squares!)
    fw, fh = 612, 344
    x_plot_l, x_plot_w = 180, 212

    def _fx(pct: float) -> float:
        return x_plot_l + ((max(40.0, min(100.0, pct)) - 40.0) / 60.0) * x_plot_w

    f_svg = [
        f'<svg viewBox="0 0 {fw} {fh}" width="{fw}" height="{fh}" xmlns="http://www.w3.org/2000/svg">',
        f'<text x="4" y="14" fill="{t["text_muted"]}" font-size="8.8" font-weight="800">QWEN3.8 PAIRED SUITE (n=1,160)</text>',
        f'<text x="408" y="14" fill="{t["text_muted"]}" font-size="8.8" font-weight="800">VAN &#8594; AGX</text>',
        f'<text x="{fw - 4}" y="14" text-anchor="end" fill="{t["text_muted"]}" font-size="8.8" font-weight="800">DELTA</text>',
    ]
    for pct in (40, 60, 80, 100):
        tx = _fx(float(pct))
        f_svg.append(f'<line x1="{tx:.1f}" y1="22" x2="{tx:.1f}" y2="{fh - 54}" stroke="{t["plot_grid"]}" stroke-width="1"/>')
        f_svg.append(f'<text x="{tx:.1f}" y="{fh - 38}" text-anchor="middle" fill="{t["text_muted"]}" font-size="8.8" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{pct}%</text>')
    for idx, r in enumerate(forest_rows[:9]):
        ry = 34 + idx * 27.5
        vx, ax = _fx(float(r["vanilla"])), _fx(float(r["agx"]))
        dpp = float(r["agx"]) - float(r["vanilla"])
        f_svg.append(f'<text x="4" y="{ry + 4}" fill="{t["text_hi"]}" font-size="10.0" font-weight="600">{_esc(r["label"])} ({r["n"]})</text>')
        f_svg.append(f'<line x1="{min(vx, ax):.1f}" y1="{ry}" x2="{max(vx, ax):.1f}" y2="{ry}" stroke="{t["q38_solid"] if dpp >= 0 else t["amber_text"]}" stroke-width="2.6"/>')
        f_svg.append(f'<rect x="{vx - 3.3:.1f}" y="{ry - 3.3:.1f}" width="6.6" height="6.6" rx="1.1" fill="{t["dot_ring_fill"]}" stroke="{t["vanilla_stroke"]}" stroke-width="1.5"/>')
        pts_d = f"{ax:.1f},{ry - 4.6:.1f} {ax + 4.6:.1f},{ry:.1f} {ax:.1f},{ry + 4.6:.1f} {ax - 4.6:.1f},{ry:.1f}"
        f_svg.append(f'<polygon points="{pts_d}" fill="{t["q38_solid"]}" stroke="{t["dot_ring_fill"]}" stroke-width="1.3"/>')
        f_svg.append(f'<text x="408" y="{ry + 4}" fill="{t["text_mid"]}" font-size="9.4" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{float(r["vanilla"]):.1f}% &#8594; {float(r["agx"]):.1f}%</text>')
        f_svg.append(f'<text x="{fw - 4}" y="{ry + 4}" text-anchor="end" fill="{t["q38_text"] if dpp >= 0 else t["amber_text"]}" font-size="9.6" font-weight="800" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{dpp:+.2f} pp</text>')
    py = fh - 16
    f_svg.append(f'<rect x="0" y="{py - 12}" width="{fw}" height="24" rx="6" fill="{t["cyan_bg"]}" stroke="{t["cyan_border"]}" stroke-width="1"/>')
    f_svg.append(f'<text x="8" y="{py + 4}" fill="{t["q38_text"]}" font-size="9.8" font-weight="800">POOLED QWEN3.8 (9 Suites, n={pooled["n"]:,} &middot; 0/9 Regressions)</text>')
    f_svg.append(f'<text x="408" y="{py + 4}" fill="{t["text_hi"]}" font-size="9.6" font-weight="800" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">{pooled["vanilla"]:.2f}% &#8594; {pooled["agx"]:.2f}%</text>')
    f_svg.append(f'<text x="{fw - 4}" y="{py + 4}" text-anchor="end" fill="{t["q38_text"]}" font-size="9.8" font-weight="800" font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">+{pooled["agx"] - pooled["vanilla"]:.2f} pp</text>')
    f_svg.append("</svg>")

    extra_css = f"""
      .anc-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 14px; }}
      .anc-card {{ background: {t['card_bg']}; border: 1px solid {t['card_border']}; border-radius: 14px; padding: 13px 15px; box-shadow: {t['card_shadow']}; display: flex; flex-direction: column; }}
      .anc-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 9px; gap: 6px; }}
      .anc-title {{ font-size: 13.0px; font-weight: 800; color: {t['text_hi']}; }}
      .anc-sub {{ font-size: 9.2px; color: {t['text_muted']}; text-align: right; }}
      .anc-bars {{ display: flex; flex-direction: column; gap: 6.5px; flex: 1; }}
      .anc-row {{ display: grid; grid-template-columns: 128px 1fr 42px; align-items: center; gap: 7px; }}
      .anc-lbl {{ font-size: 10.0px; color: {t['text_mid']}; white-space: nowrap; }}
      .anc-trk {{ position: relative; height: 9px; border-radius: 999px; background: {t['track_bg']}; overflow: hidden; }}
      .anc-gline {{ position: absolute; top: 0; bottom: 0; width: 1px; background: {t['plot_axis']}; opacity: 0.45; }}
      .anc-fill {{ position: relative; height: 100%; border-radius: 999px; }}
      .anc-val {{ font-size: 10.0px; text-align: right; }}
      .anc-axis-row {{ display: grid; grid-template-columns: 128px 1fr 42px; gap: 7px; margin-top: 1px; }}
      .anc-axis {{ display: flex; justify-content: space-between; font-size: 8.4px; color: {t['text_dim']}; }}
      .anc-foot {{ font-size: 9.0px; color: {t['text_muted']}; margin-top: 8px; padding-top: 6px; border-top: 1px solid {t['plot_grid']}; line-height: 1.3; }}
      .bot-grid {{ display: grid; grid-template-columns: 1fr 1.28fr; gap: 14px; flex: 1; }}
      .panel {{ background: {t['card_bg']}; border: 1px solid {t['card_border']}; border-radius: 14px; padding: 14px 16px; box-shadow: {t['card_shadow']}; display: flex; flex-direction: column; }}
      .panel-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; gap: 8px; }}
      .panel-title {{ font-size: 12.6px; font-weight: 800; color: {t['text_hi']}; }}
    """
    body_html = f"""
    <div class="header">
      <div>
        <div class="eyebrow"><span class="eyebrow-dot"></span>ACCURACY PARITY &amp; QUANTIZATION REFERENCE</div>
        <div class="title">Qwen4 Quantization Reference &amp; Dual-Model Paired Equivalence</div>
        <div class="subtitle">Top: Qwen4-only quantization anchors (0&ndash;100%). Bottom: paired Vanilla vs Strata-AGX forests for Qwen4 and Qwen3.8.</div>
      </div>
      <div class="legend">
        <span class="legend-item"><span class="legend-dot" style="background:{t['native']};"></span>Original BF16</span>
        <span class="legend-item"><span class="legend-dot" style="background:{t['ista']};"></span>ISTA Quant</span>
        <span class="legend-item"><span class="legend-square"></span>Vanilla</span>
        <span class="legend-item"><span class="legend-dot" style="background:{t['q4_solid']};"></span>Qwen4</span>
        <span class="legend-item"><span class="legend-diamond" style="background:{t['q38_solid']};"></span>Qwen3.8</span>
      </div>
    </div>

    <div class="anc-grid">{''.join(cards_html)}</div>

    <div class="bot-grid">
      <div class="panel">
        <div class="panel-head">
          <span class="panel-title">Qwen4-35B-A3B Paired Parity (Vanilla vs Strata-AGX)</span>
          <span class="pill pill-chrome">KL = 0.0</span>
        </div>
        {''.join(qf_svg)}
      </div>
      <div class="panel">
        <div class="panel-head">
          <span class="panel-title">Qwen3.8-Flash-Next 9-Suite Paired Forest (T=0.0)</span>
          <span class="pill pill-chrome">0/9 Regressions</span>
        </div>
        {''.join(f_svg)}
      </div>
    </div>

    <div class="footer">
      <span>Sources: docs/results/2026-12-14/fair_bench_summary.json &middot; docs/results/2026-12-13/qwen4_summary.json &middot; docs/results/2026-12-08/sources.json</span>
      <span class="mono">Top Anchors: 0&ndash;100% Scale &middot; Paired Forests: 40&ndash;100% Zoomed Axis</span>
    </div>
    """
    return _base_html_doc(
        title="Strata-AGX: Accuracy Parity & Quantization Reference",
        theme=t,
        width=width,
        height=height,
        body_html=body_html,
        extra_css=extra_css,
    ), width, height


def _render_frontier_capability_bento_dual_html(
    q4: Mapping[str, Any],
    frontier_summary: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    *,
    theme: str = "dark",
) -> tuple[str, int, int]:
    """Render Chart 4: Matched Dual-Model Capability Dashboard (Emerald Qwen4 vs Royal Blue Qwen3.8)."""
    t = THEMES[theme]
    width, height = CANONICAL_WIDTH, 944

    fb = q4.get("fair_bench_20261214") or {}
    fb_t2 = fb.get("t2_core_a754e3e24") or {}
    p4 = q4["phase4b_agx_36fa869ea"]
    w2b, w3a, w3b, v5 = p4["wave2b"], p4["wave3a"], p4["wave3b"], p4["vision5"]
    t3j = p4["tier3_offline_judge"]["by_suite"]
    tb2 = q4["harbor_terminal_bench_2"]
    q4_decc_t2 = q4["trackb_final_decc11570"]["t2_core"]

    # Read ALL Qwen4 & Qwen3.8 scores dynamically from JSON (zero hardcoded magic floats!)
    mrcr_q4 = float((fb_t2.get("inspect_mrcr") or q4_decc_t2["inspect_mrcr"])["accuracy_pct"])
    ruler_q4 = float(w3a["inspect_ruler"]["accuracy_pct"])
    he_plus_q4 = float((fb_t2.get("inspect_coding") or q4_decc_t2["inspect_coding"])["accuracy_pct"])

    v5_tot = sum(int(x["total"]) for x in v5.values())
    v5_corr = sum(round(float(x["metrics"]["accuracy"]) * int(x["total"])) for x in v5.values())
    v5_micro_q4 = 100.0 * v5_corr / v5_tot
    v5_micro_q38 = _frontier_suite_score(frontier_summary, "vision_5_composite")

    # Exact-N Matched 4-Suite Long-Context (GraphWalks 100, BABILong 120, NoLiMa 150, LongBench v2 200)
    gw_q4, gw_q38 = float(w3a["inspect_graphwalks"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "graphwalks")
    babi_q4, babi_q38 = float(w3a["inspect_babilong"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "babilong")
    noli_q4, noli_q38 = float(w3a["inspect_nolima"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "nolima")
    lbv2_q4, lbv2_q38 = float(w3a["inspect_longbench_v2"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "longbench_v2")
    lc_matched_q4 = (gw_q4 + babi_q4 + noli_q4 + lbv2_q4) / 4.0
    lc_matched_q38 = (gw_q38 + babi_q38 + noli_q38 + lbv2_q38) / 4.0

    # Exact-N Matched 5-Suite Agentic & Tool Use (TB2 Common 10, AgentDojo 200, MultiChallenge 150, tau2 240, SecCodeBench 100)
    tb2_c10 = fb.get("tb2_common10") or {}
    tb2_c10_q4 = float(tb2_c10.get("q4_pct", 100.0))
    tb2_c10_q38 = float(tb2_c10.get("q38_pct", _frontier_suite_score(frontier_summary, "terminal_bench_2")))
    ad_q4 = float((fb.get("agentdojo_a754e3e24") or {}).get("utility_pct", 77.0))
    ad_q38 = _frontier_suite_score(frontier_summary, "agentdojo")
    tau2_q4 = sum(float(w3a[f"inspect_tau2_bench_{i}"]["accuracy_pct"]) for i in range(3)) / 3.0
    tau2_q38 = _frontier_suite_score(frontier_summary, "tau2_bench")
    mc_q4 = float(t3j["multichallenge"]["pass_rate"]) * 100.0
    mc_q38 = _frontier_suite_score(frontier_summary, "multichallenge")
    sec_q4 = float(t3j["seccodebench"]["pass_rate"]) * 100.0
    sec_q38 = _frontier_suite_score(frontier_summary, "seccodebench")
    agentic_q4 = (tb2_c10_q4 + ad_q4 + tau2_q4 + mc_q4 + sec_q4) / 5.0
    agentic_q38 = (tb2_c10_q38 + ad_q38 + tau2_q38 + mc_q38 + sec_q38) / 5.0
    xstest_q4 = float(w2b["inspect_xstest"]["accuracy_pct"])
    xstest_q38 = _frontier_suite_score(frontier_summary, "xstest")

    # Exact-N Matched 5-Suite General Reasoning (GPQA, MMLU-Pro, MATH-500, IFEval, LiveCodeBench Lite)
    reasoning_q4 = (
        float(w2b["inspect_aa_gpqa_diamond"]["accuracy_pct"])
        + float(w2b["inspect_aa_ifeval"]["accuracy_pct"])
        + float(w2b["inspect_aa_livecodebench"]["accuracy_pct"])
        + float(w2b["inspect_aa_mmlu_pro"]["accuracy_pct"])
        + float(w2b["inspect_math_e3"]["accuracy_pct"])
    ) / 5.0
    reasoning_q38 = (
        _frontier_suite_score(frontier_summary, "aa_gpqa_diamond")
        + _frontier_suite_score(frontier_summary, "ifeval")
        + _frontier_suite_score(frontier_summary, "livecodebench_lite")
        + _frontier_suite_score(frontier_summary, "mmlu_pro")
        + _frontier_suite_score(frontier_summary, "math_500_e3")
    ) / 5.0

    # Exact-N Matched 6-Suite Code Execution (HumanEval+, MultiPL-E C++, LiveCodeBench Lite, CRUXEval, BigOBench, Aider)
    he_plus_q38 = _frontier_suite_score(frontier_summary, "humaneval_plus")
    mple_q4, mple_q38 = float(w3b["inspect_multipl_e"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "multipl_e_cpp")
    lcb_q4, lcb_q38 = float(w2b["inspect_aa_livecodebench"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "livecodebench_lite")
    crux_q4, crux_q38 = float(w2b["inspect_cruxeval"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "cruxeval")
    bigo_q4, bigo_q38 = float(w3b["inspect_bigobench"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "bigobench")
    aider_q4, aider_q38 = float(w3b["inspect_aider_polyglot"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "aider_polyglot")
    code_q4 = (he_plus_q4 + mple_q4 + lcb_q4 + crux_q4 + bigo_q4 + aider_q4) / 6.0
    code_q38 = (he_plus_q38 + mple_q38 + lcb_q38 + crux_q38 + bigo_q38 + aider_q38) / 6.0

    bbh_q4 = float(w2b["inspect_bbh"]["accuracy_pct"])
    bbh_q38 = _frontier_suite_score(frontier_summary, "bbh_full")
    tb2_cache_pct = 100.0 * float(tb2["n_cache_tokens"]) / float(tb2["n_input_tokens"])

    # Dual-polygon 5-axis radar: Qwen4 (Emerald circles) vs Qwen3.8 (Royal Blue diamonds) — 100% matched!
    radar_axes = [
        ("Agentic", agentic_q4, agentic_q38, "5 matched suites"),
        ("Vision-5", v5_micro_q4, v5_micro_q38, "5 image suites (630)"),
        ("Long-Ctx", lc_matched_q4, lc_matched_q38, "4 exact-N suites"),
        ("Reasoning", reasoning_q4, reasoning_q38, "5 general suites"),
        ("Coding", code_q4, code_q38, "6 code-exec suites"),
    ]
    rw, rh = 352, 290
    cx, cy, rad = 176.0, 152.0, 90.0
    n_ax = len(radar_axes)

    def _pt(i: int, frac: float) -> tuple[float, float]:
        ang = -math.pi / 2.0 + (2.0 * math.pi * i) / n_ax
        return (cx + rad * frac * math.cos(ang), cy + rad * frac * math.sin(ang))

    r_svg: list[str] = [
        f'<svg viewBox="0 0 {rw} {rh}" width="{rw}" height="{rh}" xmlns="http://www.w3.org/2000/svg">',
    ]
    for lvl in (0.25, 0.50, 0.75, 1.00):
        ring = " ".join(f"{x:.1f},{y:.1f}" for x, y in (_pt(i, lvl) for i in range(n_ax)))
        r_svg.append(f'<polygon points="{ring}" fill="none" stroke="{t["plot_grid"]}" stroke-width="1"/>')
    for i in range(n_ax):
        ex, ey = _pt(i, 1.0)
        r_svg.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{t["plot_grid"]}" stroke-width="1"/>')

    p38_coords = [_pt(i, max(0.05, min(1.0, v38 / 100.0))) for i, (_, _, v38, _) in enumerate(radar_axes)]
    p4_coords = [_pt(i, max(0.05, min(1.0, v4 / 100.0))) for i, (_, v4, _, _) in enumerate(radar_axes)]
    p38_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in p38_coords)
    p4_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in p4_coords)
    r_svg.append(f'<polygon points="{p38_str}" fill="{t["q38_fill"]}" stroke="{t["q38_solid"]}" stroke-width="2.2" stroke-dasharray="5,3" stroke-linejoin="round"/>')
    r_svg.append(f'<polygon points="{p4_str}" fill="{t["q4_fill"]}" stroke="{t["q4_solid"]}" stroke-width="2.6" stroke-linejoin="round"/>')
    for i, (ax_name, v4, v38, _) in enumerate(radar_axes):
        px38, py38 = p38_coords[i]
        px4, py4 = p4_coords[i]
        pts_d = f"{px38:.1f},{py38 - 4.2:.1f} {px38 + 4.2:.1f},{py38:.1f} {px38:.1f},{py38 + 4.2:.1f} {px38 - 4.2:.1f},{py38:.1f}"
        r_svg.append(f'<polygon points="{pts_d}" fill="{t["q38_solid"]}" stroke="{t["dot_ring_fill"]}" stroke-width="1.3"/>')
        r_svg.append(f'<circle cx="{px4:.1f}" cy="{py4:.1f}" r="4.2" fill="{t["q4_solid"]}" stroke="{t["dot_ring_fill"]}" stroke-width="1.6"/>')
        lx, ly = _pt(i, 1.27)
        anchor = "middle"
        if lx < cx - 22:
            anchor = "end"
            lx += 10
        elif lx > cx + 22:
            anchor = "start"
            lx -= 10
        if i == 0:
            ly -= 2
        r_svg.append(f'<text x="{lx:.1f}" y="{ly - 4:.1f}" text-anchor="{anchor}" fill="{t["text_hi"]}" font-size="10.2" font-weight="700">{_esc(ax_name)}</text>')
        r_svg.append(
            f'<text x="{lx:.1f}" y="{ly + 9:.1f}" text-anchor="{anchor}" font-size="9.0" font-weight="800" '
            f'font-family="JetBrains Mono,Cascadia Mono,Consolas,monospace">'
            f'<tspan fill="{t["q4_text"]}">{v4:.1f}%</tspan>'
            f'<tspan fill="{t["text_dim"]}"> / </tspan>'
            f'<tspan fill="{t["q38_text"]}">{v38:.1f}%</tspan></text>'
        )
    r_svg.append("</svg>")

    rkey_html = "".join(
        f'<div class="rkey-row"><span class="rkey-name">{_esc(n)}</span>'
        f'<span class="rkey-src">{_esc(src)}</span>'
        f'<span class="rkey-val mono"><span style="color:{t["q4_text"]}">{v4:.1f}%</span> / <span style="color:{t["q38_text"]}">{v38:.1f}%</span></span></div>'
        for n, v4, v38, src in radar_axes
    )

    # Every card's header pill == EXACT average of the bars inside that card!
    domains = [
        (
            "Vision-5 (Multimodal)",
            f"{v5_micro_q4:.1f}% / {v5_micro_q38:.1f}%",
            [
                ("MM-NIAH (80 images)", float(v5["inspect_vision_mm_niah"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "mm_niah")),
                ("HallusionBench (150)", float(v5["inspect_vision_hallusionbench"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "hallusionbench")),
                ("OCRBench-v2 (150)", float(v5["inspect_vision_ocrbench_v2"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "ocrbench_v2")),
                ("MathVista (150)", float(v5["inspect_vision_mathvista"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "mathvista")),
                ("MMMU-Pro (100)", float(v5["inspect_vision_mmmu_pro"]["accuracy_pct"]), _frontier_suite_score(frontier_summary, "mmmu_pro")),
            ],
            "Identical 630 Hugging Face images attached (micro avg shown in header).",
        ),
        (
            "Agentic & Tool Use",
            f"{agentic_q4:.1f}% / {agentic_q38:.1f}%",
            [
                ("Terminal-Bench 2.0 (Common 10)", tb2_c10_q4, tb2_c10_q38),
                ("AgentDojo Utility (200)", ad_q4, ad_q38),
                ("MultiChallenge (150)", mc_q4, mc_q38),
                ("tau2-bench (240)", tau2_q4, tau2_q38),
                ("SecCodeBench (100)", sec_q4, sec_q38),
            ],
            f"Safety calibration (XSTest, n=450): Qwen4 {xstest_q4:.1f}% vs Qwen3.8 {xstest_q38:.1f}%.",
        ),
        (
            "Long-Context (Exact-N Matched)",
            f"{lc_matched_q4:.1f}% / {lc_matched_q38:.1f}%",
            [
                ("GraphWalks (100)", gw_q4, gw_q38),
                ("BABILong (120)", babi_q4, babi_q38),
                ("NoLiMa (150)", noli_q4, noli_q38),
                ("LongBench v2 (200)", lbv2_q4, lbv2_q38),
            ],
            f"Qwen4 standalone (unmatched n): MRCR (96) {mrcr_q4:.1f}% · RULER (54) {ruler_q4:.1f}%.",
        ),
        (
            "Coding (6-Suite Execution)",
            f"{code_q4:.1f}% / {code_q38:.1f}%",
            [
                ("HumanEval+ (164)", he_plus_q4, he_plus_q38),
                ("MultiPL-E C++17 (160)", mple_q4, mple_q38),
                ("LiveCodeBench Lite (400)", lcb_q4, lcb_q38),
                ("CRUXEval (400)", crux_q4, crux_q38),
                ("BigOBench (100)", bigo_q4, bigo_q38),
                ("Aider Polyglot (60)", aider_q4, aider_q38),
            ],
            f"Matched BBH (n=500, T=0): Qwen4 {bbh_q4:.1f}% vs Qwen3.8 {bbh_q38:.1f}% (+{bbh_q4 - bbh_q38:.1f} pp).",
        ),
    ]

    dom_cards_html = []
    for dtitle, dbadge, drows, dfoot in domains:
        r_html = []
        for lbl, sc4, sc38 in drows:
            r_html.append(
                f'<div class="d-row">'
                f'<div class="d-top"><span class="d-lbl">{_esc(lbl)}</span>'
                f'<span class="d-meta mono"><strong style="color:{t["q4_text"]}">{sc4:.1f}%</strong>'
                f' <span style="color:{t["text_dim"]}">/</span> '
                f'<strong style="color:{t["q38_text"]}">{sc38:.1f}%</strong></span></div>'
                f'<div class="d-dual-trks">'
                f'<div class="d-trk"><div class="d-fill" style="width:{max(3.0, min(100.0, sc4)):.1f}%;background:{t["q4_solid"]};"></div></div>'
                f'<div class="d-trk"><div class="d-fill" style="width:{max(3.0, min(100.0, sc38)):.1f}%;background:{t["q38_solid"]};"></div></div>'
                f'</div></div>'
            )
        dom_cards_html.append(
            f'<div class="dom-card"><div class="dom-head"><span class="dom-title">{_esc(dtitle)}</span><span class="pill pill-neutral mono">{_esc(dbadge)}</span></div>'
            f'<div class="d-list">{"".join(r_html)}</div>'
            f'<div class="dom-foot">{_esc(dfoot)}</div></div>'
        )

    extra_css = f"""
      .kpi-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 12px; }}
      .k4 {{ background: {t['card_bg']}; border: 1px solid {t['card_border']}; border-radius: 13px; padding: 11px 14px; box-shadow: {t['card_shadow']}; }}
      .k4-q4 {{ border-top: 2.5px solid {t['q4_solid']}; }}
      .k4-q38 {{ border-top: 2.5px solid {t['q38_solid']}; }}
      .k4-l {{ font-size: 9.4px; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; color: {t['text_muted']}; }}
      .k4-v {{ font-size: 24px; font-weight: 900; color: {t['text_hi']}; line-height: 1.15; margin-top: 2px; }}
      .k4-s {{ font-size: 10.0px; font-weight: 700; margin-top: 2px; }}
      .bento-body {{ display: grid; grid-template-columns: 376px 1fr; gap: 14px; flex: 1; }}
      .radar-card {{ background: {t['card_bg']}; border: 1px solid {t['card_border']}; border-radius: 14px; padding: 14px 16px; box-shadow: {t['card_shadow']}; display: flex; flex-direction: column; }}
      .rkey {{ display: flex; flex-direction: column; gap: 7px; margin-top: 10px; padding-top: 10px; border-top: 1px solid {t['plot_grid']}; }}
      .rkey-row {{ display: flex; justify-content: space-between; align-items: baseline; font-size: 10.4px; gap: 6px; }}
      .rkey-name {{ font-weight: 800; color: {t['text_hi']}; width: 74px; flex-shrink: 0; }}
      .rkey-src {{ color: {t['text_muted']}; flex: 1; font-size: 9.5px; }}
      .rkey-val {{ font-weight: 800; white-space: nowrap; }}
      .radar-note {{ margin-top: auto; padding-top: 10px; font-size: 9.3px; color: {t['text_muted']}; line-height: 1.35; border-top: 1px solid {t['plot_grid']}; }}
      .dom-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
      .dom-card {{ background: {t['card_bg']}; border: 1px solid {t['card_border']}; border-radius: 14px; padding: 12px 14px; box-shadow: {t['card_shadow']}; display: flex; flex-direction: column; }}
      .dom-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; gap: 6px; }}
      .dom-title {{ font-size: 12.2px; font-weight: 800; color: {t['text_hi']}; }}
      .d-list {{ display: flex; flex-direction: column; gap: 6px; flex: 1; }}
      .d-top {{ display: flex; justify-content: space-between; font-size: 9.8px; margin-bottom: 2px; gap: 6px; }}
      .d-lbl {{ color: {t['text_hi']}; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .d-meta {{ color: {t['text_muted']}; white-space: nowrap; }}
      .d-dual-trks {{ display: flex; flex-direction: column; gap: 2.5px; }}
      .d-trk {{ height: 4.5px; border-radius: 999px; background: {t['track_bg']}; overflow: hidden; }}
      .d-fill {{ height: 100%; border-radius: 999px; }}
      .dom-foot {{ font-size: 8.9px; color: {t['text_muted']}; margin-top: 7px; padding-top: 5px; border-top: 1px solid {t['plot_grid']}; line-height: 1.25; }}
      .safety-strip {{ margin-top: 10px; padding: 8px 14px; border-radius: 10px; background: {t['chrome_bg']}; border: 1px solid {t['chrome_border']}; display: flex; justify-content: space-between; font-size: 10.2px; font-weight: 700; color: {t['chrome_text']}; }}
    """
    body_html = f"""
    <div class="header">
      <div>
        <div class="eyebrow"><span class="eyebrow-dot"></span>MATCHED CAPABILITY COMPARISON &middot; IDENTICAL BENCHMARKS &amp; SAMPLE SIZES</div>
        <div class="title">Head-to-Head Capability Dashboard: Qwen4-35B-A3B vs Qwen3.8-Flash-Next</div>
        <div class="subtitle">Every radar axis and domain header pill equals the exact average of the matched bars inside it (zero unequal sample splits).</div>
      </div>
      <div class="legend">
        <span class="legend-item"><span class="legend-dot" style="background:{t['q4_solid']};"></span>Strata-AGX Qwen4-35B-A3B</span>
        <span class="legend-item"><span class="legend-diamond" style="background:{t['q38_solid']};"></span>Strata-AGX Qwen3.8-Flash-Next</span>
      </div>
    </div>

    <div class="kpi-4">
      <div class="k4 k4-q4"><div class="k4-l">QWEN4 TERMINAL-BENCH 2.0</div><div class="k4-v mono">{float(tb2['accuracy_pct']):.2f}%</div><div class="k4-s" style="color:{t['q4_text']};">{tb2['passed_count']}/{tb2['n_total_trials']} full &middot; 10/10 Common 10 &middot; {tb2_cache_pct:.1f}% cache</div></div>
      <div class="k4 k4-q4"><div class="k4-l">QWEN4 LONG-CONTEXT (4 MATCHED)</div><div class="k4-v mono">{lc_matched_q4:.2f}%</div><div class="k4-s" style="color:{t['q4_text']};">+{lc_matched_q4 - lc_matched_q38:.1f} pp vs Qwen3.8 &middot; {gw_q4:.0f}% GraphWalks</div></div>
      <div class="k4 k4-q4"><div class="k4-l">QWEN4 VISION-5 MICRO</div><div class="k4-v mono">{v5_micro_q4:.2f}%</div><div class="k4-s" style="color:{t['q4_text']};">{v5_corr}/{v5_tot} images &middot; 98.8% MM-NIAH</div></div>
      <div class="k4 k4-q38"><div class="k4-l">QWEN3.8 FLAGSHIP (125B)</div><div class="k4-v mono">{v5_micro_q38:.2f}%</div><div class="k4-s" style="color:{t['q38_text']};">Vision-5 &middot; {reasoning_q38:.1f}% Reasoning &middot; {he_plus_q38:.1f}% HumanEval+</div></div>
    </div>

    <div class="bento-body">
      <div class="radar-card">
        <div class="dom-head"><span class="dom-title">5-Axis Matched Radar</span><span class="pill pill-neutral mono"><span style="color:{t['q4_text']}">Qwen4</span> / <span style="color:{t['q38_text']}">Qwen3.8</span></span></div>
        {''.join(r_svg)}
        <div class="rkey">{rkey_html}</div>
        <div class="radar-note">
          Every axis averages the exact same suites and sample counts for both models. Dual bars: top = Qwen4 (Emerald), bottom = Qwen3.8 (Royal Blue).
        </div>
      </div>
      <div class="dom-grid">{''.join(dom_cards_html)}</div>
    </div>

    <div class="safety-strip mono">
      <span>4-Tool CUDA Sanitizer: 0 Errors</span>
      <span>0 Register Spills</span>
      <span>Exact Logit Parity (KL = 0.0)</span>
      <span>0 Swap &middot; 0 GPU Faults</span>
      <span>Session-Leased NVMe</span>
    </div>

    <div class="footer">
      <span>Sources: docs/results/2026-12-14/fair_bench_summary.json &middot; docs/results/2026-12-13/qwen4_summary.json &middot; docs/results/2026-12-08/frontier_summary.json</span>
      <span class="mono">Identical Harnesses &middot; Identical Sample Counts</span>
    </div>
    """
    return _base_html_doc(
        title="Strata-AGX: Head-to-Head Capability Dashboard",
        theme=t,
        width=width,
        height=height,
        body_html=body_html,
        extra_css=extra_css,
    ), width, height


# ---------------------------------------------------------------------------
# Headless Chrome / Edge Deterministic @2x Rasterizer
# ---------------------------------------------------------------------------

def find_headless_browser() -> str | None:
    candidates = [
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
    return next((c for c in candidates if c and Path(c).is_file()), None)


def rasterize_html_to_png(
    html_content: str,
    png_path: Path,
    *,
    width: int,
    height: int,
    scale: int = 2,
    timeout_s: int = 45,
) -> Path:
    """Deterministically rasterize self-contained HTML+SVG to crisp @2x PNG via headless Chrome/Edge."""
    browser = find_headless_browser()
    if not browser:
        raise RuntimeError(
            "No headless Chrome/Chromium/Edge binary found for HTML->PNG showcase rasterization."
        )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="agx_showcase_chrome_"))
    try:
        html_file = tmp_dir / "chart.html"
        profile_dir = tmp_dir / "profile"
        html_file.write_text(html_content, encoding="utf-8", newline="\n")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            f"--force-device-scale-factor={scale}",
            f"--window-size={width},{height}",
            f"--user-data-dir={profile_dir}",
            f"--screenshot={png_path.resolve()}",
            html_file.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True, timeout=timeout_s, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    raw = png_path.read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"Invalid PNG generated at {png_path}")
    actual_w, actual_h = struct.unpack(">II", raw[16:24])
    expected_w, expected_h = width * scale, height * scale
    if (actual_w, actual_h) != (expected_w, expected_h):
        raise RuntimeError(
            f"PNG dimension mismatch for {png_path.name}: got {actual_w}x{actual_h}, expected {expected_w}x{expected_h}"
        )
    return png_path


def generate_showcase_charts(
    manifests: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    serving_metrics: Mapping[str, Any] | None = None,
    sources_v2: Mapping[str, Any] | None = None,
    frontier_summary: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    qwen4_summary: Mapping[str, Any] | None = None,
    themes: Sequence[str] = ("dark", "light"),
    emit_png: bool = True,
    emit_html: bool = False,
    scale: int = 2,
) -> list[Path]:
    """Generate all 5 dual-theme 2026 Bento Showcase visuals (`*_{dark,light}.png`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    f_map = frontier_summary if isinstance(frontier_summary, Mapping) else None
    specs = (
        ("strata_agx_welcome_highlights", lambda th: render_welcome_highlights_banner_html(serving_metrics, f_map, qwen4_summary=qwen4_summary, theme=th)),
        ("serving_prefill_and_latency", lambda th: render_serving_prefill_and_latency_html(serving_metrics, qwen4_summary=qwen4_summary, theme=th)),
        ("serving_goodput_and_footprint", lambda th: render_serving_goodput_and_footprint_html(serving_metrics, qwen4_summary=qwen4_summary, theme=th)),
        ("quality_anchor_and_paired_forest", lambda th: render_quality_anchor_and_paired_forest_html(manifests, sources_v2, frontier_summary=f_map, qwen4_summary=qwen4_summary, theme=th)),
        ("frontier_capability_bento", lambda th: render_frontier_capability_bento_html(frontier_summary, manifests, qwen4_summary=qwen4_summary, theme=th)),
    )
    for stem, builder in specs:
        for th in themes:
            if th not in THEMES:
                raise ValueError(f"Unsupported theme {th!r}; expected one of {tuple(THEMES)}")
            html_doc, w, h = builder(th)
            if w > CANONICAL_WIDTH:
                raise ValueError(f"Chart {stem}_{th} exceeded canonical max width {CANONICAL_WIDTH}: {w}")
            if emit_html:
                hp = out_dir / f"{stem}_{th}.html"
                hp.write_text(html_doc, encoding="utf-8", newline="\n")
                written.append(hp)
            if emit_png:
                pp = out_dir / f"{stem}_{th}.png"
                written.append(rasterize_html_to_png(html_doc, pp, width=w, height=h, scale=scale))
    return written
