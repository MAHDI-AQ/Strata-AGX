#!/usr/bin/env python3
"""Editorial publication-grade dual-theme (dark/light) showcase chart generators for Strata-AGX.

Generates 3 flagship dual-theme PNG figures (6 PNGs total) styled for technical AI-lab
publications (flat hairline borders, tabular numerals, locked per-model palette, explicit axes,
zero decorative chrome, and an automated pre-render banned-string integrity gate).
"""
from __future__ import annotations

import html as _html
import math
import os
import re
import shutil
import subprocess
import tempfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Mapping, Sequence

CANONICAL_WIDTH = 1200
THEMES: tuple[str, str] = ("dark", "light")

# Locked per-model palette across all figures
PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0F141A",
        "surface": "#161D26",
        "surface_alt": "#121820",
        "border": "#263140",
        "grid": "#212B38",
        "text": "#E6EDF3",
        "muted": "#8B98A9",
        "subtle": "#64748B",
        "qwen4": "#10B981",
        "qwen4_soft": "rgba(16,185,129,0.16)",
        "qwen38": "#3B82F6",
        "qwen38_soft": "rgba(59,130,246,0.16)",
        "vanilla": "#64748B",
        "vanilla_line": "#7C8BA1",
        "danger": "#F43F5E",
        "warn": "#F59E0B",
        "zero_line": "#475569",
    },
    "light": {
        "bg": "#FAFBFD",
        "surface": "#FFFFFF",
        "surface_alt": "#F3F6FA",
        "border": "#D8E0EA",
        "grid": "#E5EAF1",
        "text": "#0F172A",
        "muted": "#475569",
        "subtle": "#64748B",
        "qwen4": "#059669",
        "qwen4_soft": "rgba(5,150,105,0.12)",
        "qwen38": "#2563EB",
        "qwen38_soft": "rgba(37,99,235,0.12)",
        "vanilla": "#94A3B8",
        "vanilla_line": "#64748B",
        "danger": "#E11D48",
        "warn": "#D97706",
        "zero_line": "#94A3B8",
    },
}

# Pre-render banned strings (checked against visible text of every rendered figure)
BANNED_LITERAL_SUBSTRINGS: tuple[str, ...] = (
    "docs/results/",
    ".json",
    "Van ",
    "On-Box",
    "Off-Box",
    "Safe Vanilla",
    "OWN 0",
    "zero line overlap",
    "Exact-N",
    "xhigh",
    "ISTA",
    "Common 10",
    "94.4% cache",
    "v0.2.29",
    "GIB",
    "Zero Radix",
    "Zero-Radix",
    "t2_core",
    "BaseClone",
    "AIPerf",
    "4D+4P",
    "wave2b",
    "Pre-PF9",
)

BANNED_WORD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("TB2", re.compile(r"\bTB2\b")),
    ("W1", re.compile(r"\bW1\b")),
    ("W2", re.compile(r"\bW2\b")),
    ("W3", re.compile(r"\bW3\b")),
    ("QPS", re.compile(r"\bQPS\b")),
    ("SLO", re.compile(r"\bSLO\b")),
    ("p3c", re.compile(r"\bp3c\b")),
    ("c10", re.compile(r"\bc10\b")),
    ("mpd", re.compile(r"\bmpd\b", re.IGNORECASE)),
)


def _strip_html_visible_text(html_doc: str) -> str:
    """Strip <style> and <script> blocks and HTML tags to inspect visible rendered text."""
    s = re.sub(r"<style\b[^>]*>.*?</style>", " ", html_doc, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"<script\b[^>]*>.*?</script>", " ", s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"<[^>]+>", " ", s)
    return _html.unescape(s)


def validate_no_banned_strings(html_doc: str, *, context: str = "figure") -> None:
    """Fail closed if any internal jargon, path leak, or banned token appears in visible text."""
    visible = _strip_html_visible_text(html_doc)
    hits: list[str] = []
    for tok in BANNED_LITERAL_SUBSTRINGS:
        if tok in visible:
            hits.append(tok)
    for name, pat in BANNED_WORD_PATTERNS:
        if pat.search(visible):
            hits.append(name)
    if hits:
        raise ValueError(f"Banned publication strings in {context}: {', '.join(sorted(set(hits)))}")


def _esc(val: Any) -> str:
    return _html.escape(str(val), quote=True)


def _fmt_half_up(val: float, decimals: int = 1, *, signed: bool = False) -> str:
    q = Decimal("1") if decimals <= 0 else Decimal("1." + "0" * decimals)
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    if signed and d > 0:
        return f"+{d}"
    return str(d)


def _wilson_95(successes: float, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, successes / float(n)))
    z = 1.959963984540054
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def _diff_95_ci_pp(p1_pct: float, n1: int, p2_pct: float, n2: int) -> tuple[float, float]:
    """Newcombe-Wilson 95% confidence interval for paired/two-proportion difference (p1 - p2) in pp."""
    l1, u1 = _wilson_95((p1_pct / 100.0) * n1, n1)
    l2, u2 = _wilson_95((p2_pct / 100.0) * n2, n2)
    delta = p1_pct - p2_pct
    lo = delta - math.sqrt((p1_pct - l1) ** 2 + (u2 - p2_pct) ** 2)
    hi = delta + math.sqrt((u1 - p1_pct) ** 2 + (p2_pct - l2) ** 2)
    return (lo, hi)


def _fmt_ms_human(ms: float) -> str:
    if ms >= 1000.0:
        sec = ms / 1000.0
        return f"{_fmt_half_up(sec, 1 if sec >= 10 else 2)} s"
    if ms >= 100.0:
        return f"{_fmt_half_up(ms, 0)} ms"
    if ms < 10.0:
        return f"{_fmt_half_up(ms, 2)} ms"
    return f"{_fmt_half_up(ms, 1)} ms"


def _extract_prefill_curve(serving_summary: Mapping[str, Any] | None) -> tuple[list[dict[str, Any]], str]:
    """Extract ordered cold-prefill rungs from serving_summary (retained for test compatibility)."""
    if not isinstance(serving_summary, Mapping):
        return ([], "")
    pc = serving_summary.get("prefill_curve")
    if not isinstance(pc, Mapping):
        return ([], "")
    raw_rungs = pc.get("rungs")
    if not isinstance(raw_rungs, Sequence):
        return ([], "")
    rungs: list[dict[str, Any]] = []
    for r in raw_rungs:
        if not isinstance(r, Mapping):
            continue
        rungs.append(
            {
                "label": str(r.get("context_label") or r.get("label") or ""),
                "target_tokens": int(r.get("target_tokens") or 0),
                "vanilla_tok_s": float(r.get("vanilla_tok_s") or 0.0),
                "agx_tok_s": float(r.get("agx_tok_s") or 0.0),
                "speedup_x": float(r.get("speedup_x") or 0.0),
                "vanilla_ttft_ms": float(r.get("vanilla_ttft_ms") or 0.0),
                "agx_ttft_ms": float(r.get("agx_ttft_ms") or 0.0),
            }
        )
    rungs.sort(key=lambda x: x["target_tokens"])
    anchor = pc.get("a1_b_a2_65k_anchor") if isinstance(pc.get("a1_b_a2_65k_anchor"), Mapping) else {}
    drift = anchor.get("a1_to_a2_drift_pct")
    note = f"Interleaved drift {_fmt_half_up(float(drift), 2, signed=True)}%" if drift is not None else ""
    return (rungs, note)


def _editorial_doc(
    *,
    theme: str,
    width: int,
    height: int,
    fig_num: str,
    title: str,
    subtitle: str,
    legend_items: Sequence[tuple[str, str, str]],  # (color, style: solid|dashed|dotted|square, label)
    body_html: str,
    footer_left: str,
    footer_right: str,
) -> str:
    p = PALETTES[theme]
    legend_html_parts: list[str] = []
    for color, style, label in legend_items:
        if style == "solid":
            swatch = (
                f'<span class="legend-swatch">'
                f'<svg width="18" height="10" viewBox="0 0 18 10"><line x1="0" y1="5" x2="18" y2="5" stroke="{color}" stroke-width="2.5"/>'
                f'<circle cx="9" cy="5" r="2.8" fill="{color}"/></svg></span>'
            )
        elif style == "dashed":
            swatch = (
                f'<span class="legend-swatch">'
                f'<svg width="18" height="10" viewBox="0 0 18 10"><line x1="0" y1="5" x2="18" y2="5" stroke="{color}" stroke-width="2" stroke-dasharray="4 2.5"/></svg></span>'
            )
        elif style == "dotted":
            swatch = (
                f'<span class="legend-swatch">'
                f'<svg width="18" height="10" viewBox="0 0 18 10"><line x1="0" y1="5" x2="18" y2="5" stroke="{color}" stroke-width="2" stroke-dasharray="2 2.5"/></svg></span>'
            )
        else:
            swatch = f'<span class="legend-dot" style="background:{color};"></span>'
        legend_html_parts.append(f'<span class="legend-item">{swatch}<span>{_esc(label)}</span></span>')

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: {width}px;
  height: {height}px;
  background: {p["bg"]};
  color: {p["text"]};
  font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
  overflow: hidden;
}}
.canvas {{
  width: {width}px;
  height: {height}px;
  padding: 20px 24px 16px 24px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.header {{
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  padding-bottom: 12px;
  border-bottom: 1px solid {p["border"]};
  gap: 16px;
}}
.header-left {{
  display: flex;
  flex-direction: column;
  gap: 3px;
}}
.fig-kicker {{
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: {p["qwen4"]};
  font-family: 'JetBrains Mono', 'Cascadia Code', ui-monospace, monospace;
}}
.fig-title {{
  font-size: 19px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: {p["text"]};
  line-height: 1.2;
}}
.fig-subtitle {{
  font-size: 12px;
  color: {p["muted"]};
  line-height: 1.3;
}}
.legend {{
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  align-items: center;
  gap: 14px;
  padding-bottom: 2px;
}}
.legend-item {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  font-weight: 500;
  color: {p["text"]};
  white-space: nowrap;
}}
.legend-dot {{
  width: 9px;
  height: 9px;
  border-radius: 2px;
  display: inline-block;
  flex-shrink: 0;
}}
.legend-swatch {{
  display: inline-flex;
  align-items: center;
  flex-shrink: 0;
}}
.main-grid {{
  flex: 1;
  display: flex;
  gap: 16px;
  padding: 14px 0 10px 0;
  min-height: 0;
}}
.panel {{
  background: {p["surface"]};
  border: 1px solid {p["border"]};
  border-radius: 6px;
  padding: 14px 16px 12px 16px;
  display: flex;
  flex-direction: column;
  min-height: 0;
}}
.panel-head {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 8px;
  gap: 8px;
}}
.panel-title {{
  font-size: 13.5px;
  font-weight: 650;
  color: {p["text"]};
  letter-spacing: -0.01em;
}}
.panel-meta {{
  font-size: 11px;
  color: {p["muted"]};
  font-family: 'JetBrains Mono', 'Cascadia Code', ui-monospace, monospace;
}}
.mono {{
  font-family: 'JetBrains Mono', 'Cascadia Code', ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
}}
.footer {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-top: 8px;
  border-top: 1px solid {p["border"]};
  font-size: 10.5px;
  color: {p["muted"]};
}}
.sm-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  grid-template-rows: 1fr 1fr 1fr;
  gap: 10px;
  flex: 1;
  min-height: 0;
}}
.sm-card {{
  background: {p["surface_alt"]};
  border: 1px solid {p["border"]};
  border-radius: 5px;
  padding: 8px 10px 6px 10px;
  display: flex;
  flex-direction: column;
  min-height: 0;
}}
.sm-head {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 4px;
}}
.sm-title {{
  font-size: 11.5px;
  font-weight: 650;
  color: {p["text"]};
}}
.sm-macro {{
  font-size: 10px;
  font-family: 'JetBrains Mono', 'Cascadia Code', ui-monospace, monospace;
  color: {p["muted"]};
}}
.verify-strip {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid {p["border"]};
  font-size: 10.5px;
  color: {p["muted"]};
  font-family: 'JetBrains Mono', 'Cascadia Code', ui-monospace, monospace;
}}
.verify-strip strong {{
  color: {p["text"]};
  font-weight: 600;
}}
</style>
</head>
<body>
<div class="canvas">
  <div class="header">
    <div class="header-left">
      <div class="fig-kicker">{_esc(fig_num)}</div>
      <div class="fig-title">{_esc(title)}</div>
      <div class="fig-subtitle">{_esc(subtitle)}</div>
    </div>
    <div class="legend">{''.join(legend_html_parts)}</div>
  </div>
  <div class="main-grid">
    {body_html}
  </div>
  <div class="footer">
    <span>{_esc(footer_left)}</span>
    <span class="mono">{_esc(footer_right)}</span>
  </div>
</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Figure 1: Cold Prefill Curve (true log2) + 16-Agent Bursts & Tail Latency
# ---------------------------------------------------------------------------

def _get_qwen4_prefill_rungs(wave3: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    raw = (wave3 or {}).get("prefill_curve_qwen4") or (wave3 or {}).get("prefill_curve") or []
    rungs: list[dict[str, Any]] = []
    for r in raw:
        if not isinstance(r, Mapping):
            continue
        v_raw = r.get("vanilla_320k_tok_s")
        if v_raw is None:
            v_raw = r.get("vanilla_tok_s")
        rungs.append(
            {
                "label": str(r.get("label") or r.get("context_label") or ""),
                "target_tokens": int(r.get("target_tokens") or 0),
                "agx_tok_s": float(r.get("agx_tok_s") or 0.0),
                "vanilla_tok_s": float(v_raw) if v_raw is not None else None,
            }
        )
    rungs.sort(key=lambda x: x["target_tokens"])
    return rungs


def render_serving_prefill_and_bursts_html(
    wave3_summary: Mapping[str, Any] | None,
    serving_summary: Mapping[str, Any] | None = None,
    *,
    theme: str = "dark",
) -> tuple[str, int, int]:
    p = PALETTES[theme]
    width, height = CANONICAL_WIDTH, 660

    q4_rungs = _get_qwen4_prefill_rungs(wave3_summary)
    q38_rungs, _ = _extract_prefill_curve(serving_summary)

    # --- Left SVG: True log2 Cold Prefill Curve (4K - 320K) ---
    svg_w, svg_h = 620, 455
    ml, mr, mt, mb = 54, 72, 24, 44
    pw = svg_w - ml - mr
    ph = svg_h - mt - mb

    log_min = math.log2(4096)
    log_max = math.log2(327680)
    y_max = 50000.0

    def x_pos(toks: int) -> float:
        return ml + ((math.log2(max(4096, toks)) - log_min) / (log_max - log_min)) * pw

    def y_pos(val: float) -> float:
        return mt + (1.0 - max(0.0, min(y_max, val)) / y_max) * ph

    svg_parts: list[str] = [f'<svg width="100%" height="100%" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg">']

    # Horizontal gridlines & Y ticks
    for yv in (0, 10000, 20000, 30000, 40000, 50000):
        yy = y_pos(yv)
        lbl = "0" if yv == 0 else f"{yv // 1000}K"
        svg_parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{svg_w - mr}" y2="{yy:.1f}" stroke="{p["grid"]}" stroke-width="1"/>')
        svg_parts.append(
            f'<text x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="{p["muted"]}" font-size="11" '
            f'font-family="JetBrains Mono, monospace">{lbl}</text>'
        )

    # Vertical log2 ticks
    x_ticks = [(4096, "4K", 0), (8192, "8K", 0), (16384, "16K", 0), (32768, "32K", 0), (65536, "64K", 0), (131072, "131K", 0), (262144, "256K", -5), (327680, "320K", 7)]
    for toks, lbl, dx in x_ticks:
        xx = x_pos(toks)
        svg_parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="{p["grid"]}" stroke-width="1" stroke-dasharray="2 3"/>')
        svg_parts.append(
            f'<text x="{xx + dx:.1f}" y="{mt + ph + 18}" text-anchor="middle" fill="{p["muted"]}" font-size="10.5" '
            f'font-family="JetBrains Mono, monospace">{lbl}</text>'
        )

    # Axes
    svg_parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{svg_w - mr}" y2="{mt + ph}" stroke="{p["border"]}" stroke-width="1.2"/>')
    svg_parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="{p["border"]}" stroke-width="1.2"/>')
    svg_parts.append(
        f'<text x="{ml + pw / 2:.1f}" y="{svg_h - 6}" text-anchor="middle" fill="{p["muted"]}" font-size="11">'
        f'Prompt Length (tokens, log₂ scale)</text>'
    )
    svg_parts.append(
        f'<text x="14" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="{p["muted"]}" font-size="11" '
        f'transform="rotate(-90 14 {mt + ph / 2:.1f})">Cold Prefill Throughput (tok/s)</text>'
    )

    def draw_series(
        pts: list[tuple[int, float]],
        color: str,
        *,
        dash: str = "",
        stroke_w: float = 2.4,
        dot_r: float = 3.5,
        end_label: str = "",
        end_dy: float = 0.0,
        peak_callout: bool = False,
    ) -> None:
        if not pts:
            return
        coords = [(x_pos(t), y_pos(v)) for t, v in pts]
        d_str = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(coords))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg_parts.append(f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="{stroke_w}"{dash_attr}/>')
        for x, y in coords:
            svg_parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{dot_r}" fill="{color}" stroke="{p["surface"]}" stroke-width="1.2"/>')
        if peak_callout:
            best_i = max(range(len(pts)), key=lambda i: pts[i][1])
            bx, by = coords[best_i]
            bv = pts[best_i][1]
            svg_parts.append(
                f'<text x="{bx:.1f}" y="{by - 10:.1f}" text-anchor="middle" fill="{color}" font-size="11" font-weight="700" '
                f'font-family="JetBrains Mono, monospace">Peak {_fmt_half_up(bv / 1000.0, 2)}K</text>'
            )
        if end_label:
            ex, ey = coords[-1]
            svg_parts.append(
                f'<text x="{ex + 8:.1f}" y="{ey + 4 + end_dy:.1f}" text-anchor="start" fill="{color}" font-size="10.5" font-weight="600" '
                f'font-family="JetBrains Mono, monospace">{_esc(end_label)}</text>'
            )

    if q4_rungs:
        q4_agx = [(r["target_tokens"], r["agx_tok_s"]) for r in q4_rungs]
        q4_van = [(r["target_tokens"], float(r["vanilla_tok_s"])) for r in q4_rungs if r["vanilla_tok_s"] is not None and float(r["vanilla_tok_s"]) > 0]
        if q4_van:
            draw_series(q4_van, p["vanilla_line"], dash="5 3", stroke_w=1.8, dot_r=2.8, end_label=f"{_fmt_half_up(q4_van[-1][1]/1000, 1)}K", end_dy=-2)
        draw_series(q4_agx, p["qwen4"], stroke_w=2.6, dot_r=3.6, end_label=f"{_fmt_half_up(q4_agx[-1][1]/1000, 1)}K", peak_callout=True)

    if q38_rungs:
        q38_agx = [(r["target_tokens"], r["agx_tok_s"]) for r in q38_rungs]
        q38_van = [(r["target_tokens"], r["vanilla_tok_s"]) for r in q38_rungs]
        draw_series(q38_van, p["vanilla"], dash="2 3", stroke_w=1.7, dot_r=2.5, end_label=f"{_fmt_half_up(q38_van[-1][1]/1000, 1)}K")
        draw_series(q38_agx, p["qwen38"], stroke_w=2.3, dot_r=3.3, end_label=f"{_fmt_half_up(q38_agx[-1][1]/1000, 1)}K", end_dy=10)

    svg_parts.append("</svg>")
    left_svg = "\n".join(svg_parts)

    # --- Right SVG: 16-Agent Bursts, Shared-Prefix Fan-Out & Tail Latency (log10: 10ms - 200s) ---
    bl = (wave3_summary or {}).get("bursts_and_latency") or {}
    q4_itl = float(bl.get("qwen4_chat_c16_itl_p95_ms", 5.86))
    q4_van_itl = float(bl.get("qwen4_vanilla_itl_p95_c16_ms", 48.44))
    rows = [
        {
            "label": "16-User Chat ITL p95",
            "sub": "Qwen4-35B-A3B vs. Vanilla",
            "agx_ms": q4_itl,
            "ref_ms": q4_van_itl,
            "color": p["qwen4"],
        },
        {
            "label": "8-User Chat ITL p95",
            "sub": "Qwen3.8-Flash-Next vs. Vanilla",
            "agx_ms": float(bl.get("qwen38_itl_p95_c8_ms", 9.78)),
            "ref_ms": float(bl.get("qwen38_vanilla_itl_p95_c8_ms", 178.88)),
            "color": p["qwen38"],
        },
        {
            "label": "16-User Chat TTFT p95",
            "sub": "Qwen4 · 16K chat vs. Vanilla",
            "agx_ms": float(bl.get("qwen4_chat_c16_ttft_p95_ms", 351.0)),
            "ref_ms": float(bl.get("qwen4_vanilla_chat_c16_ttft_p95_ms", 2738.95)),
            "color": p["qwen4"],
        },
        {
            "label": "16-Agent Shared Prefix",
            "sub": "Qwen4 · 0 bleed vs. Vanilla",
            "agx_ms": float(bl.get("qwen4_shared_prefix_c16_s", 1.433)) * 1000.0,
            "ref_ms": float(bl.get("qwen4_vanilla_shared_prefix_s", 16.704)) * 1000.0,
            "color": p["qwen4"],
        },
        {
            "label": "16-Agent Burst (2K+128)",
            "sub": "Qwen4 · cold wall vs. Vanilla",
            "agx_ms": float(bl.get("qwen4_burst_c16_2k_s", 3.424)) * 1000.0,
            "ref_ms": float(bl.get("qwen4_vanilla_burst_c16_2k_s", 7.447)) * 1000.0,
            "color": p["qwen4"],
        },
        {
            "label": "16-Agent Burst (8K+128)",
            "sub": "Qwen4 · cold wall vs. Vanilla",
            "agx_ms": float(bl.get("qwen4_burst_c16_8k_s", 7.027)) * 1000.0,
            "ref_ms": float(bl.get("qwen4_vanilla_burst_c16_8k_s", 15.248)) * 1000.0,
            "color": p["qwen4"],
        },
    ]

    r_w, r_h = 476, 455
    rml, rmr, rmt, rmb = 144, 82, 18, 44
    rpw = r_w - rml - rmr
    rph = r_h - rmt - rmb
    lmin, lmax = math.log10(3.0), math.log10(200000.0)  # 3ms .. 200s (gives 5.86ms a clear visible bar)

    def rx(ms: float) -> float:
        clamped = max(3.0, min(200000.0, ms))
        return rml + ((math.log10(clamped) - lmin) / (lmax - lmin)) * rpw

    r_parts: list[str] = [f'<svg width="100%" height="100%" viewBox="0 0 {r_w} {r_h}" xmlns="http://www.w3.org/2000/svg">']
    r_ticks = [(10.0, "10ms"), (100.0, "100ms"), (1000.0, "1s"), (10000.0, "10s"), (100000.0, "100s")]
    for tv, tl in r_ticks:
        xx = rx(tv)
        r_parts.append(f'<line x1="{xx:.1f}" y1="{rmt}" x2="{xx:.1f}" y2="{rmt + rph}" stroke="{p["grid"]}" stroke-width="1" stroke-dasharray="2 3"/>')
        r_parts.append(
            f'<text x="{xx:.1f}" y="{rmt + rph + 18}" text-anchor="middle" fill="{p["muted"]}" font-size="10.5" '
            f'font-family="JetBrains Mono, monospace">{tl}</text>'
        )
    r_parts.append(f'<line x1="{rml}" y1="{rmt + rph}" x2="{r_w - rmr}" y2="{rmt + rph}" stroke="{p["border"]}" stroke-width="1.2"/>')
    r_parts.append(f'<line x1="{rml}" y1="{rmt}" x2="{rml}" y2="{rmt + rph}" stroke="{p["border"]}" stroke-width="1.2"/>')
    r_parts.append(
        f'<text x="{rml + rpw / 2:.1f}" y="{r_h - 6}" text-anchor="middle" fill="{p["muted"]}" font-size="11">'
        f'Latency / Wall Time (log₁₀ scale — shorter is faster)</text>'
    )

    row_step = rph / len(rows)
    for idx, row in enumerate(rows):
        yc = rmt + idx * row_step + row_step * 0.5
        if idx > 0:
            ysep = rmt + idx * row_step
            r_parts.append(f'<line x1="0" y1="{ysep:.1f}" x2="{r_w}" y2="{ysep:.1f}" stroke="{p["grid"]}" stroke-width="0.8"/>')

        r_parts.append(
            f'<text x="{rml - 10}" y="{yc - 3:.1f}" text-anchor="end" fill="{p["text"]}" font-size="11" font-weight="600">{_esc(row["label"])}</text>'
        )
        r_parts.append(
            f'<text x="{rml - 10}" y="{yc + 11:.1f}" text-anchor="end" fill="{p["muted"]}" font-size="9.5">{_esc(row["sub"])}</text>'
        )

        # Reference bar (top thin bar)
        ref_x = rx(row["ref_ms"])
        agx_x = rx(row["agx_ms"])
        bar_h = 11
        y_ref = yc - bar_h - 2
        y_agx = yc + 2

        r_parts.append(
            f'<rect x="{rml}" y="{y_ref:.1f}" width="{max(2.0, ref_x - rml):.1f}" height="{bar_h}" rx="2" fill="{p["vanilla"]}" opacity="0.65"/>'
        )
        r_parts.append(
            f'<text x="{ref_x + 6:.1f}" y="{y_ref + 9.2:.1f}" text-anchor="start" fill="{p["muted"]}" font-size="10" '
            f'font-family="JetBrains Mono, monospace">{_fmt_ms_human(row["ref_ms"])}</text>'
        )

        r_parts.append(
            f'<rect x="{rml}" y="{y_agx:.1f}" width="{max(2.0, agx_x - rml):.1f}" height="{bar_h}" rx="2" fill="{row["color"]}"/>'
        )
        ratio = row["ref_ms"] / row["agx_ms"] if row["agx_ms"] > 0 else 1.0
        tag = f'{_fmt_ms_human(row["agx_ms"])} ({_fmt_half_up(ratio, 1)}×)' if ratio >= 1.15 else _fmt_ms_human(row["agx_ms"])
        r_parts.append(
            f'<text x="{agx_x + 6:.1f}" y="{y_agx + 9.2:.1f}" text-anchor="start" fill="{row["color"]}" font-size="10.5" font-weight="700" '
            f'font-family="JetBrains Mono, monospace">{_esc(tag)}</text>'
        )

    r_parts.append("</svg>")
    right_svg = "\n".join(r_parts)

    body_html = f"""
    <div class="panel" style="flex: 1.28;">
      <div class="panel-head">
        <span class="panel-title">Cold Prompt Processing Curve (4K–320K)</span>
        <span class="panel-meta">Single user · 0 cached tokens · true log₂ axis</span>
      </div>
      <div style="flex:1; min-height:0;">{left_svg}</div>
    </div>
    <div class="panel" style="flex: 1.0;">
      <div class="panel-head">
        <span class="panel-title">16-Agent Bursts, Shared Prefix &amp; Tail Latency</span>
        <span class="panel-meta">Shorter bar = lower latency</span>
      </div>
      <div style="flex:1; min-height:0;">{right_svg}</div>
    </div>
    """

    legend = [
        (p["qwen4"], "solid", "Qwen4 AGX"),
        (p["vanilla_line"], "dashed", "Qwen4 Vanilla (320K)"),
        (p["qwen38"], "solid", "Qwen3.8 AGX"),
        (p["vanilla"], "dotted", "Qwen3.8 Vanilla"),
    ]
    doc = _editorial_doc(
        theme=theme,
        width=width,
        height=height,
        fig_num="FIGURE 1 · PROMPT PROCESSING & BURST LATENCY",
        title="Cold Prompt Processing & Multi-Agent Burst Latency",
        subtitle="4× RTX 4090 (96 GiB VRAM, sm_89) · OpenAI TLS gateway · Uniform clocks",
        legend_items=legend,
        body_html=body_html,
        footer_left="Primary Qwen4 comparator is Upstream Vanilla 320K (Vanilla 512K drops to 132 MiB free VRAM and fails hardware safety).",
        footer_right="0 GiB swap · 0 GPU driver faults · <= 65 °C",
    )
    validate_no_banned_strings(doc, context="serving_prefill_and_bursts")
    return (doc, width, height)


# ---------------------------------------------------------------------------
# Figure 2: Multi-User Decode Scaling & Footprint / Free VRAM Safety Headroom
# ---------------------------------------------------------------------------

def render_serving_decode_and_footprint_html(
    wave3_summary: Mapping[str, Any] | None,
    serving_summary: Mapping[str, Any] | None = None,
    *,
    theme: str = "dark",
) -> tuple[str, int, int]:
    p = PALETTES[theme]
    width, height = CANONICAL_WIDTH, 660

    dec = (wave3_summary or {}).get("decode_ladder_qwen4") or {}
    agx_d = dec.get("agx") or {}
    van_d = dec.get("vanilla_320k") or {}
    fp = (wave3_summary or {}).get("footprint") or {}

    def _decode_group_svg(
        title_txt: str,
        keys: list[tuple[str, str]],
        y_max: float,
        y_ticks: list[int],
    ) -> str:
        w, h = 610, 212
        ml, mr, mt, mb = 52, 16, 26, 30
        pw = w - ml - mr
        ph = h - mt - mb

        def yp(v: float) -> float:
            return mt + (1.0 - max(0.0, min(y_max, v)) / y_max) * ph

        out = [f'<svg width="100%" height="100%" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
        out.append(f'<text x="{ml}" y="14" fill="{p["text"]}" font-size="11.5" font-weight="650">{_esc(title_txt)}</text>')
        for yv in y_ticks:
            yy = yp(yv)
            lbl = "0" if yv == 0 else f"{yv:,}"
            out.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" stroke="{p["grid"]}" stroke-width="1"/>')
            out.append(
                f'<text x="{ml - 7}" y="{yy + 3.5:.1f}" text-anchor="end" fill="{p["muted"]}" font-size="10" '
                f'font-family="JetBrains Mono, monospace">{lbl}</text>'
            )
        out.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{w - mr}" y2="{mt + ph}" stroke="{p["border"]}" stroke-width="1.2"/>')

        n = len(keys)
        slot_w = pw / n
        bar_w = 34
        gap = 8
        for i, (k, lbl) in enumerate(keys):
            cx = ml + i * slot_w + slot_w * 0.5
            v_val = float(van_d.get(k, 0.0))
            a_val = float(agx_d.get(k, 0.0))
            x_v = cx - bar_w - gap / 2.0
            x_a = cx + gap / 2.0
            y_v = yp(v_val)
            y_a = yp(a_val)

            out.append(f'<rect x="{x_v:.1f}" y="{y_v:.1f}" width="{bar_w}" height="{max(1.0, mt + ph - y_v):.1f}" rx="2" fill="{p["vanilla"]}" opacity="0.78"/>')
            out.append(f'<rect x="{x_a:.1f}" y="{y_a:.1f}" width="{bar_w}" height="{max(1.0, mt + ph - y_a):.1f}" rx="2" fill="{p["qwen4"]}"/>')
            out.append(
                f'<text x="{x_v + bar_w / 2:.1f}" y="{y_v - 5:.1f}" text-anchor="middle" fill="{p["muted"]}" font-size="9.5" '
                f'font-family="JetBrains Mono, monospace">{int(round(v_val)):,}</text>'
            )
            ratio = a_val / v_val if v_val > 0 else 0.0
            out.append(
                f'<text x="{x_a + bar_w / 2:.1f}" y="{y_a - 5:.1f}" text-anchor="middle" fill="{p["qwen4"]}" font-size="10" font-weight="700" '
                f'font-family="JetBrains Mono, monospace">{int(round(a_val)):,} ({_fmt_half_up(ratio, 1)}×)</text>'
            )
            out.append(
                f'<text x="{cx:.1f}" y="{mt + ph + 16}" text-anchor="middle" fill="{p["text"]}" font-size="11" font-weight="500">{_esc(lbl)}</text>'
            )
        out.append("</svg>")
        return "\n".join(out)

    top_dec_svg = _decode_group_svg(
        "Long-Reply Decode (512 tokens · aggregate tok/s)",
        [("c1_512", "1 user"), ("c4_512", "4 users"), ("c8_512", "8 users"), ("c16_512", "16 users")],
        3000.0,
        [0, 1000, 2000, 3000],
    )
    bot_dec_svg = _decode_group_svg(
        "Short-Reply Decode (128 tokens · aggregate tok/s)",
        [("c1_128", "1 user"), ("c4_128", "4 users"), ("c8_128", "8 users"), ("c16_128", "16 users")],
        2200.0,
        [0, 500, 1000, 1500, 2000],
    )

    # --- Right panel: 3 visual horizontal bar sub-sections (Free VRAM, Idle RAM, Cold Boot) ---
    def _hbar_section_svg(
        sec_title: str,
        sec_hint: str,
        bars: list[tuple[str, float, str, str]],  # (label, value, value_text, color)
        vmax: float,
        *,
        ref_line: tuple[float, str, str] | None = None,
    ) -> str:
        w, h = 475, 142
        ml, mr, mt, mb = 175, 88, 32, 6
        pw = w - ml - mr
        ph = h - mt - mb
        out = [f'<svg width="100%" height="100%" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
        out.append(f'<text x="0" y="13" fill="{p["text"]}" font-size="11.5" font-weight="650">{_esc(sec_title)}</text>')
        out.append(f'<text x="{w}" y="13" text-anchor="end" fill="{p["muted"]}" font-size="10">{_esc(sec_hint)}</text>')
        out.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="{p["border"]}" stroke-width="1"/>')

        step = ph / max(1, len(bars))
        if ref_line is not None:
            rv, rlbl, rcol = ref_line
            rx_pos = ml + (rv / vmax) * pw
            # Stop dashed line cleanly above any short fail bar at the bottom so zero pixels cross its label
            y_end = mt + ph - step * 0.95 if (bars and bars[-1][1] < rv) else (mt + ph)
            out.append(f'<line x1="{rx_pos:.1f}" y1="{mt - 2}" x2="{rx_pos:.1f}" y2="{y_end:.1f}" stroke="{rcol}" stroke-width="1.4" stroke-dasharray="3 2.5"/>')
            out.append(
                f'<text x="{rx_pos:.1f}" y="{mt - 5}" text-anchor="middle" fill="{rcol}" font-size="9" font-weight="600" '
                f'font-family="JetBrains Mono, monospace">{_esc(rlbl)}</text>'
            )

        bh = min(15.5, step * 0.56)
        for i, (lbl, val, vtxt, col) in enumerate(bars):
            yc = mt + i * step + step * 0.5
            bw = max(2.0, (min(val, vmax) / vmax) * pw)
            out.append(f'<text x="{ml - 8}" y="{yc + 3.5:.1f}" text-anchor="end" fill="{p["text"]}" font-size="10.5">{_esc(lbl)}</text>')
            out.append(f'<rect x="{ml}" y="{yc - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            tx = ml + bw + 6
            if ref_line is not None and val < ref_line[0]:
                est_w = max(84.0, len(vtxt) * 6.8 + 10.0)
                out.append(f'<rect x="{tx - 4:.1f}" y="{yc - 8.5:.1f}" width="{est_w:.1f}" height="17" rx="2" fill="{p["surface"]}"/>')
            out.append(
                f'<text x="{tx:.1f}" y="{yc + 3.5:.1f}" text-anchor="start" fill="{col}" font-size="10.5" font-weight="700" '
                f'font-family="JetBrains Mono, monospace">{_esc(vtxt)}</text>'
            )
        out.append("</svg>")
        return "\n".join(out)

    vram_q4 = float(fp.get("qwen4_agx_min_vram_free_mib", 2478))
    vram_van320 = float(fp.get("qwen4_vanilla_320k_min_vram_free_mib", 2194))
    vram_q38 = float(fp.get("qwen38_agx_min_vram_free_mib", 1008))
    vram_van512 = float(fp.get("qwen4_vanilla_512k_min_vram_free_mib", 132))
    vram_svg = _hbar_section_svg(
        "Minimum Free VRAM Across 4 GPUs",
        "Higher = safer (600 MiB floor)",
        [
            ("Qwen4 · Strata-AGX (512K)", vram_q4, f"{int(round(vram_q4)):,} MiB", p["qwen4"]),
            ("Qwen4 · Vanilla (320K)", vram_van320, f"{int(round(vram_van320)):,} MiB", p["vanilla"]),
            ("Qwen3.8 · Strata-AGX (512K)", vram_q38, f"{int(round(vram_q38)):,} MiB", p["qwen38"]),
            ("Qwen4 · Vanilla (512K)", vram_van512, f"{int(round(vram_van512))} MiB (Fail)", p["danger"]),
        ],
        2800.0,
        ref_line=(600.0, "600 MiB floor", p["warn"]),
    )

    # Use matched 2026-12-08 Showdown pair for Qwen3.8 (zero cross-campaign splicing)
    srv_fp = (serving_summary or {}).get("footprint") if isinstance(serving_summary, Mapping) else {}
    ram_q4_a = float(fp.get("qwen4_agx_idle_ram_gib", 36.15))
    ram_q4_v = float(fp.get("qwen4_vanilla_320k_idle_ram_gib", 61.35))
    ram_q38_a = float((srv_fp or {}).get("agx_idle_vm_rss_gib", 14.53))
    ram_q38_v = float((srv_fp or {}).get("vanilla_idle_vm_rss_gib", 49.10))
    ram_q4_pct = _fmt_half_up((ram_q4_a / ram_q4_v - 1.0) * 100.0, 1) if ram_q4_v > 0 else "0.0"
    ram_q38_pct = _fmt_half_up((ram_q38_a / ram_q38_v - 1.0) * 100.0, 1) if ram_q38_v > 0 else "0.0"
    ram_svg = _hbar_section_svg(
        "Idle Host RAM Footprint (0 GiB Swap)",
        "Lower is better",
        [
            ("Qwen4 · Strata-AGX", ram_q4_a, f"{_fmt_half_up(ram_q4_a, 1)} GiB ({ram_q4_pct}%)", p["qwen4"]),
            ("Qwen4 · Vanilla 320K", ram_q4_v, f"{_fmt_half_up(ram_q4_v, 1)} GiB", p["vanilla"]),
            ("Qwen3.8 · Strata-AGX", ram_q38_a, f"{_fmt_half_up(ram_q38_a, 1)} GiB ({ram_q38_pct}%)", p["qwen38"]),
            ("Qwen3.8 · Vanilla", ram_q38_v, f"{_fmt_half_up(ram_q38_v, 1)} GiB", p["vanilla"]),
        ],
        70.0,
    )

    boot_q4_a = float(fp.get("qwen4_agx_boot_s", 40.28))
    boot_q4_v = float(fp.get("qwen4_vanilla_320k_boot_s", 84.79))
    boot_q38_a = float((srv_fp or {}).get("agx_cold_boot_s", 82.79))
    boot_q38_v = float((srv_fp or {}).get("vanilla_cold_boot_s", 107.92))
    boot_q4_pct = _fmt_half_up((boot_q4_a / boot_q4_v - 1.0) * 100.0, 1) if boot_q4_v > 0 else "0.0"
    boot_q38_pct = _fmt_half_up((boot_q38_a / boot_q38_v - 1.0) * 100.0, 1) if boot_q38_v > 0 else "0.0"
    boot_svg = _hbar_section_svg(
        "Cold Server Boot Time (Load to Ready)",
        "Lower is better",
        [
            ("Qwen4 · Strata-AGX", boot_q4_a, f"{_fmt_half_up(boot_q4_a, 1)} s ({boot_q4_pct}%)", p["qwen4"]),
            ("Qwen4 · Vanilla 320K", boot_q4_v, f"{_fmt_half_up(boot_q4_v, 1)} s", p["vanilla"]),
            ("Qwen3.8 · Strata-AGX", boot_q38_a, f"{_fmt_half_up(boot_q38_a, 1)} s ({boot_q38_pct}%)", p["qwen38"]),
            ("Qwen3.8 · Vanilla", boot_q38_v, f"{_fmt_half_up(boot_q38_v, 1)} s", p["vanilla"]),
        ],
        120.0,
    )

    body_html = f"""
    <div class="panel" style="flex: 1.24; justify-content: space-between;">
      <div class="panel-head" style="margin-bottom:4px;">
        <span class="panel-title">Decode Throughput Scaling (Qwen4-35B-A3B)</span>
        <span class="panel-meta">Strata-AGX 512K vs. Vanilla 320K</span>
      </div>
      <div style="flex:1; display:flex; flex-direction:column; gap:8px; min-height:0;">
        <div style="flex:1; min-height:0;">{top_dec_svg}</div>
        <div style="border-top:1px solid {p["grid"]}; padding-top:6px; flex:1; min-height:0;">{bot_dec_svg}</div>
      </div>
    </div>
    <div class="panel" style="flex: 1.0; justify-content: space-between; gap: 8px;">
      <div class="panel-head" style="margin-bottom:0;">
        <span class="panel-title">VRAM Headroom, Host RAM &amp; Cold Boot</span>
        <span class="panel-meta">91.9 GiB host · 4× 24 GiB</span>
      </div>
      <div style="flex:1; min-height:0;">{vram_svg}</div>
      <div style="border-top:1px solid {p["grid"]}; padding-top:6px; flex:1; min-height:0;">{ram_svg}</div>
      <div style="border-top:1px solid {p["grid"]}; padding-top:6px; flex:1; min-height:0;">{boot_svg}</div>
    </div>
    """

    legend = [
        (p["qwen4"], "square", "Qwen4 AGX"),
        (p["qwen38"], "square", "Qwen3.8 AGX"),
        (p["vanilla"], "square", "Upstream Vanilla"),
        (p["danger"], "square", "VRAM Safety Fail (<600 MiB)"),
    ]
    doc = _editorial_doc(
        theme=theme,
        width=width,
        height=height,
        fig_num="FIGURE 2 · DECODE SCALING & SYSTEM FOOTPRINT",
        title="Multi-User Decode Scaling & System Footprint",
        subtitle="Aggregate token generation (1–16 users), minimum free VRAM headroom, idle RAM, and cold boot",
        legend_items=legend,
        body_html=body_html,
        footer_left="Boot free VRAM on Qwen4-35B-A3B 16×512K: [8,030 / 6,459 / 2,550 / 2,478] MiB per GPU with Merkle cache and shared KV pool active.",
        footer_right="VmSwap = 0 kB · Resident experts · 0 spills",
    )
    validate_no_banned_strings(doc, context="serving_decode_and_footprint")
    return (doc, width, height)


# ---------------------------------------------------------------------------
# Figure 3: Paired-Delta Forest Plot + Complete 5-Domain Matched Small-Multiples
# ---------------------------------------------------------------------------

def render_verified_quality_and_capability_html(
    wave3_summary: Mapping[str, Any] | None,
    frontier_summary: Mapping[str, Any] | None = None,
    qwen4_summary: Mapping[str, Any] | None = None,
    manifests: Sequence[Mapping[str, Any]] | None = None,
    *,
    theme: str = "dark",
) -> tuple[str, int, int]:
    p = PALETTES[theme]
    width, height = CANONICAL_WIDTH, 740
    q4q = (wave3_summary or {}).get("quality_qwen4") or {}

    def _q4_pair(key: str, label: str, d_agx: float, d_van: float, d_n: int) -> dict[str, Any]:
        e = q4q.get(key) if isinstance(q4q.get(key), Mapping) else {}
        a = float(e.get("agx_pct", d_agx))
        v = float(e.get("vanilla_pct", d_van))
        n = int(e.get("n", d_n))
        vn = int(e.get("vanilla_n", n))
        lo, hi = _diff_95_ci_pp(a, n, v, vn)
        return {"label": label, "n": n, "agx": a, "van": v, "delta": a - v, "lo": lo, "hi": hi, "model": "qwen4"}

    forest_rows = [
        # Qwen4 paired (Strata-AGX minus Upstream Vanilla)
        _q4_pair("gpqa_diamond", "GPQA-Diamond", 82.83, 81.31, 198),
        _q4_pair("humaneval_plus", "HumanEval+", 80.49, 79.27, 164),
        _q4_pair("livebench_reasoning", "LiveBench Reasoning", 87.00, 86.50, 200),
        _q4_pair("mrcr_400k", "MRCR Long-Context", 86.46, 86.32, 96),
        _q4_pair("aime2025", "AIME 2025 (T=0)", 73.33, 73.33, 30),
        _q4_pair("livecodebench_lite", "LiveCodeBench Lite", 54.25, 58.25, 400),
        # Qwen3.8 paired (from verified 2026-12-08 9-suite paired evaluation)
        {"label": "Pooled 9 Suites", "n": 1160, "agx": 91.21, "van": 90.17, "delta": 1.03, "lo": -0.64, "hi": 2.71, "model": "qwen38", "bold": True},
        {"label": "AIME 2025 (T=0)", "n": 30, "agx": 90.00, "van": 86.67, "delta": 3.33, "lo": -13.9, "hi": 20.6, "model": "qwen38"},
        {"label": "HumanEval", "n": 164, "agx": 98.17, "van": 96.34, "delta": 1.83, "lo": -2.06, "hi": 6.13, "model": "qwen38"},
        {"label": "GSM8K", "n": 200, "agx": 98.00, "van": 96.50, "delta": 1.50, "lo": -1.96, "hi": 5.31, "model": "qwen38"},
        {"label": "GPQA-Diamond", "n": 198, "agx": 88.38, "van": 87.88, "delta": 0.51, "lo": -5.97, "hi": 7.01, "model": "qwen38"},
        {"label": "MultiPL-E C++17", "n": 160, "agx": 93.75, "van": 93.12, "delta": 0.62, "lo": -5.19, "hi": 6.53, "model": "qwen38"},
        {"label": "BFCL Multi-Turn", "n": 150, "agx": 97.33, "van": 98.67, "delta": -1.33, "lo": -5.58, "hi": 2.43, "model": "qwen38"},
    ]
    # Recompute exact Newcombe CIs for Qwen3.8 rows
    for r in forest_rows:
        if r["model"] == "qwen38":
            lo, hi = _diff_95_ci_pp(r["agx"], r["n"], r["van"], r["n"])
            r["lo"], r["hi"] = lo, hi

    # --- Left SVG: True Paired-Delta Forest Plot centered at Δ = 0.0 pp ---
    fw, fh = 505, 495
    fml, fmr, fmt, fmb = 160, 74, 24, 38
    fpw = fw - fml - fmr
    fph = fh - fmt - fmb
    d_min, d_max = -12.0, 14.0

    def fx(val: float) -> float:
        clamped = max(d_min, min(d_max, val))
        return fml + ((clamped - d_min) / (d_max - d_min)) * fpw

    f_parts = [f'<svg width="100%" height="100%" viewBox="0 0 {fw} {fh}" xmlns="http://www.w3.org/2000/svg">']
    for tv in (-10, -5, 0, 5, 10):
        xx = fx(tv)
        is_zero = tv == 0
        col = p["zero_line"] if is_zero else p["grid"]
        sw = "1.5" if is_zero else "1"
        dash = ' stroke-dasharray="4 3"' if is_zero else ""
        f_parts.append(f'<line x1="{xx:.1f}" y1="{fmt}" x2="{xx:.1f}" y2="{fmt + fph}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        tl = "0" if is_zero else f"{tv:+d}"
        f_parts.append(
            f'<text x="{xx:.1f}" y="{fmt + fph + 16}" text-anchor="middle" fill="{p["text"] if is_zero else p["muted"]}" '
            f'font-size="10.5" font-weight="{"700" if is_zero else "400"}" font-family="JetBrains Mono, monospace">{tl}</text>'
        )
    f_parts.append(f'<line x1="{fml}" y1="{fmt + fph}" x2="{fw - fmr}" y2="{fmt + fph}" stroke="{p["border"]}" stroke-width="1.2"/>')
    f_parts.append(
        f'<text x="{fml + fpw / 2:.1f}" y="{fh - 4}" text-anchor="middle" fill="{p["muted"]}" font-size="10.5">'
        f'Accuracy Delta: Strata-AGX − Vanilla (pp, 95% CI)</text>'
    )

    # Group headers + rows (13 rows + 2 group header slots = 15 visual slots)
    slots: list[tuple[str, Any]] = [("hdr", "Qwen4-35B-A3B Paired (T=0)")]
    slots.extend(("row", r) for r in forest_rows if r["model"] == "qwen4")
    slots.append(("hdr", "Qwen3.8-Flash-Next Paired (T=0, 0/9 sig. regressions)"))
    slots.extend(("row", r) for r in forest_rows if r["model"] == "qwen38")

    slot_h = fph / len(slots)
    for idx, (kind, item) in enumerate(slots):
        yc = fmt + idx * slot_h + slot_h * 0.5
        if kind == "hdr":
            if idx > 0:
                ysep = fmt + idx * slot_h
                f_parts.append(f'<line x1="0" y1="{ysep:.1f}" x2="{fw}" y2="{ysep:.1f}" stroke="{p["border"]}" stroke-width="1"/>')
            hdr_txt = item.upper()
            f_parts.append(f'<rect x="0" y="{yc - 7:.1f}" width="{min(fw, len(hdr_txt) * 6.5 + 10):.1f}" height="14" fill="{p["surface"]}"/>')
            f_parts.append(
                f'<text x="2" y="{yc + 4:.1f}" fill="{p["muted"]}" font-size="10" font-weight="700" letter-spacing="0.03em">{_esc(hdr_txt)}</text>'
            )
            continue

        r = item
        is_neg = r["delta"] < 0.0
        col = p["danger"] if is_neg else (p["qwen4"] if r["model"] == "qwen4" else p["qwen38"])
        fw_txt = "700" if r.get("bold") else "500"
        f_parts.append(
            f'<text x="{fml - 8}" y="{yc + 3.5:.1f}" text-anchor="end" fill="{p["text"]}" font-size="10.5" font-weight="{fw_txt}">'
            f'{_esc(r["label"])} <tspan fill="{p["muted"]}" font-size="9.5">(n={r["n"]})</tspan></text>'
        )

        x_lo = fx(r["lo"])
        x_hi = fx(r["hi"])
        x_pt = fx(r["delta"])
        f_parts.append(f'<line x1="{x_lo:.1f}" y1="{yc:.1f}" x2="{x_hi:.1f}" y2="{yc:.1f}" stroke="{col}" stroke-width="1.6" opacity="0.75"/>')
        if r["lo"] >= d_min:
            f_parts.append(f'<line x1="{x_lo:.1f}" y1="{yc - 3.5:.1f}" x2="{x_lo:.1f}" y2="{yc + 3.5:.1f}" stroke="{col}" stroke-width="1.4"/>')
        else:
            f_parts.append(f'<polygon points="{x_lo:.1f},{yc:.1f} {x_lo + 5:.1f},{yc - 3:.1f} {x_lo + 5:.1f},{yc + 3:.1f}" fill="{col}"/>')
        if r["hi"] <= d_max:
            f_parts.append(f'<line x1="{x_hi:.1f}" y1="{yc - 3.5:.1f}" x2="{x_hi:.1f}" y2="{yc + 3.5:.1f}" stroke="{col}" stroke-width="1.4"/>')
        else:
            f_parts.append(f'<polygon points="{x_hi:.1f},{yc:.1f} {x_hi - 5:.1f},{yc - 3:.1f} {x_hi - 5:.1f},{yc + 3:.1f}" fill="{col}"/>')

        if r.get("bold"):
            # Diamond marker for pooled estimate
            f_parts.append(
                f'<polygon points="{x_pt:.1f},{yc - 5:.1f} {x_pt + 5:.1f},{yc:.1f} {x_pt:.1f},{yc + 5:.1f} {x_pt - 5:.1f},{yc:.1f}" '
                f'fill="{col}" stroke="{p["surface"]}" stroke-width="1"/>'
            )
        else:
            f_parts.append(f'<circle cx="{x_pt:.1f}" cy="{yc:.1f}" r="3.8" fill="{col}" stroke="{p["surface"]}" stroke-width="1.2"/>')

        d_lbl = f'{_fmt_half_up(r["delta"], 2, signed=True)} pp'
        f_parts.append(
            f'<text x="{fw - fmr + 8}" y="{yc + 3.5:.1f}" text-anchor="start" fill="{col}" font-size="10.2" font-weight="700" '
            f'font-family="JetBrains Mono, monospace">{d_lbl}</text>'
        )

    f_parts.append("</svg>")
    forest_svg = "\n".join(f_parts)

    # --- Right panel: Complete 5-Domain Matched Capability Small-Multiples ---
    q4_he = float((q4q.get("humaneval_plus") or {}).get("agx_pct", 80.49))
    q4_lb = float((q4q.get("livebench_reasoning") or {}).get("agx_pct", 87.00))
    q4_bfcl = float((q4q.get("bfcl_full") or {}).get("agx_pct", 83.51))

    domains: list[tuple[str, list[tuple[str, float, float]]]] = [
        (
            "Reasoning & Knowledge (6)",
            [
                ("BIG-Bench Hard", 91.60, 78.20),
                ("LiveBench", q4_lb, 94.50),
                ("GPQA-Diamond", 82.83, 88.38),
                ("IFEval", 77.63, 88.35),
                ("MATH-500", 72.80, 87.07),
                ("MMLU-Pro", 72.30, 87.00),
            ],
        ),
        (
            "Coding (6)",
            [
                ("MultiPL-E C++17", 86.88, 93.75),
                ("HumanEval+", q4_he, 93.29),
                ("CRUXEval", 54.75, 52.75),
                ("LiveCodeBench", 54.25, 71.50),
                ("BigOBench", 45.00, 43.00),
                ("Aider Polyglot", 33.33, 61.67),
            ],
        ),
        (
            "Agentic & Safety (6)",
            [
                ("BFCL Multi-Turn", 98.67, 97.33),
                ("XSTest", 81.33, 85.33),
                ("AgentDojo", 77.00, 83.00),
                ("MultiChallenge", 72.67, 71.33),
                ("tau2-bench", 65.00, 72.92),
                ("SecCodeBench", 37.00, 60.00),
            ],
        ),
        (
            "Multimodal / Vision (5)",
            [
                ("MM-NIAH", 98.75, 83.75),
                ("HallusionBench", 94.00, 96.00),
                ("OCRBench-v2", 81.33, 84.67),
                ("MathVista", 76.00, 80.67),
                ("MMMU-Pro", 73.00, 79.00),
            ],
        ),
        (
            "Long Context (4)",
            [
                ("GraphWalks", 99.00, 82.00),
                ("BABILong", 86.67, 74.17),
                ("NoLiMa", 80.00, 59.33),
                ("LongBench v2", 50.00, 60.00),
            ],
        ),
    ]

    def _sm_domain_card(title_d: str, suites: list[tuple[str, float, float]]) -> str:
        m_q4 = sum(x[1] for x in suites) / len(suites)
        m_q38 = sum(x[2] for x in suites) / len(suites)
        sw, sh = 278, 134
        sml, smr, smt, smb = 92, 34, 4, 18
        spw = sw - sml - smr
        sph = sh - smt - smb
        parts = [f'<svg width="100%" height="100%" viewBox="0 0 {sw} {sh}" xmlns="http://www.w3.org/2000/svg">']
        for pct in (0, 50, 100):
            xx = sml + (pct / 100.0) * spw
            parts.append(f'<line x1="{xx:.1f}" y1="{smt}" x2="{xx:.1f}" y2="{smt + sph}" stroke="{p["grid"]}" stroke-width="1"/>')
            parts.append(
                f'<text x="{xx:.1f}" y="{smt + sph + 12}" text-anchor="middle" fill="{p["muted"]}" font-size="8.5" '
                f'font-family="JetBrains Mono, monospace">{pct}%</text>'
            )
        step = sph / len(suites)
        bh = min(6.2, step * 0.34)
        for i, (sname, s4, s38) in enumerate(suites):
            yc = smt + i * step + step * 0.5
            parts.append(f'<text x="{sml - 6}" y="{yc + 3:.1f}" text-anchor="end" fill="{p["text"]}" font-size="9.2">{_esc(sname)}</text>')
            w4 = max(1.5, (s4 / 100.0) * spw)
            w38 = max(1.5, (s38 / 100.0) * spw)
            parts.append(f'<rect x="{sml}" y="{yc - bh - 0.8:.1f}" width="{w4:.1f}" height="{bh:.1f}" rx="1.2" fill="{p["qwen4"]}"/>')
            parts.append(f'<rect x="{sml}" y="{yc + 0.8:.1f}" width="{w38:.1f}" height="{bh:.1f}" rx="1.2" fill="{p["qwen38"]}"/>')
            # Show concise score pair on right
            lead_col = p["qwen4"] if s4 >= s38 else p["qwen38"]
            parts.append(
                f'<text x="{sml + spw + 4}" y="{yc + 3:.1f}" text-anchor="start" fill="{lead_col}" font-size="8.5" font-weight="600" '
                f'font-family="JetBrains Mono, monospace">{_fmt_half_up(s4, 0)}/{_fmt_half_up(s38, 0)}</text>'
            )
        parts.append("</svg>")
        return f"""
        <div class="sm-card">
          <div class="sm-head">
            <span class="sm-title">{_esc(title_d)}</span>
            <span class="sm-macro"><span style="color:{p["qwen4"]};font-weight:700;">{_fmt_half_up(m_q4, 1)}%</span> vs <span style="color:{p["qwen38"]};font-weight:700;">{_fmt_half_up(m_q38, 1)}%</span></span>
          </div>
          <div style="flex:1; min-height:0;">{''.join(parts)}</div>
        </div>
        """

    sm_cards_html = "".join(_sm_domain_card(t, s) for t, s in domains)
    # 6th slot: concise matched-methodology + standalone summary card (editorial hairline, zero SaaS badges)
    sm_cards_html += f"""
    <div class="sm-card" style="justify-content: space-between;">
      <div class="sm-head">
        <span class="sm-title">Matched Protocol &amp; Standalone Notes</span>
      </div>
      <div style="font-size:10px; line-height:1.45; color:{p["muted"]}; display:flex; flex-direction:column; gap:5px;">
        <div><strong style="color:{p["text"]};">All 27 plotted suites</strong> use identical harnesses and sample sizes on both models. Header values are unweighted macro means of the suites shown (right labels: <span class="mono" style="color:{p["qwen4"]};">Qwen4</span>/<span class="mono" style="color:{p["qwen38"]};">Qwen3.8</span> %).</div>
        <div><strong style="color:{p["text"]};">Terminal-Bench 2.0:</strong> <span class="mono" style="color:{p["text"]};">10/10</span> tie on shared Docker tasks; Qwen4 full 30-task suite = <span class="mono" style="color:{p["qwen4"]};">83.3% (25/30)</span>.</div>
        <div><strong style="color:{p["text"]};">Qwen4 Standalone:</strong> BFCL full schema <span class="mono" style="color:{p["qwen4"]};">{_fmt_half_up(q4_bfcl, 1)}%</span> (5,051) · RULER <span class="mono" style="color:{p["qwen4"]};">88.9%</span> (54).</div>
      </div>
    </div>
    """

    kl_top1 = str(q4q.get("kl_top1", "30/30"))
    needle = str(q4q.get("needle_gate", "9/9"))
    core_pass = str(q4q.get("core_eval_pass", "4/4"))
    raw_samp = str(q4q.get("core_eval_samples", "5,511/5,511"))
    core_scored = raw_samp.split("/")[0]

    body_html = f"""
    <div class="panel" style="flex: 0.96;">
      <div class="panel-head">
        <span class="panel-title">Paired Accuracy Parity (Strata-AGX vs. Vanilla)</span>
        <span class="panel-meta">Centered at Δ = 0.0 pp</span>
      </div>
      <div style="font-size:10.5px; color:{p["muted"]}; margin-bottom:6px; line-height:1.35;">
        Single-step teacher-forced logit parity is exact (<span class="mono" style="color:{p["text"]};">KL = 0.0</span>); full-sequence greedy deltas below reflect generation-length variance with <span class="mono" style="color:{p["text"]};">0</span> statistically significant regressions (LiveCodeBench <span class="mono" style="color:{p["danger"]};">-4.00 pp</span> disclosed).
      </div>
      <div style="flex:1; min-height:0;">{forest_svg}</div>
      <div class="verify-strip">
        <span>Logit KL: <strong>0.0 ({_esc(kl_top1)})</strong></span>
        <span>Needle 1K–128K: <strong>{_esc(needle)}</strong></span>
        <span>Core Evals: <strong>{_esc(core_pass)} ({_esc(core_scored)} scored)</strong></span>
      </div>
    </div>
    <div class="panel" style="flex: 1.18;">
      <div class="panel-head">
        <span class="panel-title">5-Domain Matched Capability</span>
        <span class="panel-meta">Macro mean · 0 / 50 / 100% grid</span>
      </div>
      <div class="sm-grid">
        {sm_cards_html}
      </div>
    </div>
    """

    legend = [
        (p["qwen4"], "square", "Qwen4 AGX"),
        (p["qwen38"], "square", "Qwen3.8 AGX"),
        (p["danger"], "square", "Disclosed Negative Delta"),
    ]
    doc = _editorial_doc(
        theme=theme,
        width=width,
        height=height,
        fig_num="FIGURE 3 · VERIFIED QUALITY PARITY & 5-DOMAIN CAPABILITY",
        title="Paired Evaluation Parity & 5-Domain Matched Capability",
        subtitle="Teacher-forced logit parity (KL = 0.0), paired full-sequence deltas (95% CIs), and 27 matched evals",
        legend_items=legend,
        body_html=body_html,
        footer_left="Error bars show 95% Newcombe-Wilson intervals; paired Qwen3.8 tests show 0/9 Benjamini-Hochberg FDR regressions.",
        footer_right="0 sanitizer faults · 0 register spills · 0 swap",
    )
    validate_no_banned_strings(doc, context="verified_quality_and_capability")
    return (doc, width, height)


# ---------------------------------------------------------------------------
# Headless browser discovery & @2x PNG rasterization
# ---------------------------------------------------------------------------

def find_headless_browser() -> str | None:
    """Locate a Chromium/Chrome/Edge executable for deterministic @2x PNG screenshots."""
    env_bin = os.environ.get("STRATA_HEADLESS_BROWSER")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


def rasterize_html_to_png(
    html_doc: str,
    out_png: Path,
    *,
    width: int = CANONICAL_WIDTH,
    height: int = 660,
    scale: int = 2,
    browser: str | None = None,
) -> Path:
    exe = browser or find_headless_browser()
    if not exe:
        raise RuntimeError("No deterministic Chromium/Chrome/Edge headless browser found for PNG rasterization")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        html_path = td_path / "chart.html"
        html_path.write_text(html_doc, encoding="utf-8")
        cmd = [
            exe,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--no-sandbox",
            f"--window-size={width},{height}",
            f"--force-device-scale-factor={scale}",
            f"--screenshot={out_png}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, timeout=45, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_png


def generate_showcase_charts(
    manifests: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    serving_metrics: Mapping[str, Any] | None = None,
    sources_v2: Mapping[str, Any] | None = None,
    frontier_summary: Mapping[str, Any] | None = None,
    qwen4_summary: Mapping[str, Any] | None = None,
    wave3_summary: Mapping[str, Any] | None = None,
    themes: Sequence[str] = THEMES,
    emit_png: bool = True,
    emit_html: bool = False,
    scale: int = 2,
) -> list[Path]:
    """Generate the 3 flagship dual-theme showcase figures (6 PNGs total)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w3 = wave3_summary if isinstance(wave3_summary, Mapping) else {}
    specs = [
        (
            "serving_prefill_and_bursts",
            lambda th: render_serving_prefill_and_bursts_html(w3, serving_metrics, theme=th),
        ),
        (
            "serving_decode_and_footprint",
            lambda th: render_serving_decode_and_footprint_html(w3, serving_metrics, theme=th),
        ),
        (
            "verified_quality_and_capability",
            lambda th: render_verified_quality_and_capability_html(
                w3, frontier_summary, qwen4_summary=qwen4_summary, manifests=manifests, theme=th
            ),
        ),
    ]
    written: list[Path] = []
    for stem, fn in specs:
        for th in themes:
            if th not in PALETTES:
                raise ValueError(f"Unsupported theme: {th!r}")
            doc, w, h = fn(th)
            if emit_html:
                hp = out_dir / f"{stem}_{th}.html"
                hp.write_text(doc, encoding="utf-8")
                written.append(hp)
            if emit_png:
                pp = out_dir / f"{stem}_{th}.png"
                rasterize_html_to_png(doc, pp, width=w, height=h, scale=scale)
                written.append(pp)
    return written
