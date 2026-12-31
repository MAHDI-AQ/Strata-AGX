#!/usr/bin/env python3
"""Strata-AGX v3 "Silicon Monograph" Visual Showcase Renderer (Q4_K_S + BF16 PLE).

Generates 17 publication-grade Option-B PNG assets (1 Social Preview + 8 dual-theme
editorial plates) directly from sealed 2026-12-30 Q4_K_S + BF16 PLE JSON
receipts using parametric HTML5 + precision inline SVG rendered via headless
Chromium (Playwright) at 2x Retina.

Usage:
    python scripts/render_showcase_v3.py
    python scripts/render_showcase_v3.py --out-dir /path/to/staging
    python scripts/render_showcase_v3.py --only social,fig1,fig4
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import math
import os
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image
from playwright.sync_api import sync_playwright

# ---------------------------------------------------------------------------
# Paths (strictly relative to __file__ — zero hardcoded host paths)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
FONTS_DIR = SCRIPT_DIR / "showcase_fonts"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "assets"

# ---------------------------------------------------------------------------
# Audited Dual-Theme Color System (WCAG AA >= 4.5:1 & Machado CVD Verified)
# ---------------------------------------------------------------------------
PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "ground": "#FDFDFE",
        "surface": "#F4F6FA",
        "grid": "#E2E8F0",
        "rule_strong": "#CBD5E1",
        "ink_primary": "#0B1324",
        "ink_secondary": "#334155",
        "ink_muted": "#475569",
        "strata_primary": "#2563EB",
        "strata_cobalt": "#0D9488",
        "signal_vermilion": "#E11D48",
        "ampere_ochre": "#B45309",
        "vanilla_neutral": "#64748B",
    },
    "dark": {
        "ground": "#0E1117",
        "surface": "#151B26",
        "grid": "#222B3B",
        "rule_strong": "#334155",
        "ink_primary": "#FFFFFF",
        "ink_secondary": "#D1D9E6",
        "ink_muted": "#9BA8BD",
        "strata_primary": "#38BDF8",
        "strata_cobalt": "#2DD4BF",
        "signal_vermilion": "#FB7185",
        "ampere_ochre": "#FBBF24",
        "vanilla_neutral": "#9BA8BD",
    },
}

# Primary sealed Q4_K_S + BF16 PLE receipts (2026-12-30)
SOURCE_FILES = {
    "official_oss": "docs/results/2026-12-30/official_oss_eval_summary.json",
    "dual_rig_q4ks": "docs/results/2026-12-30/dual_rig_showcase_summary.json",
    "ablation_q4ks": "docs/results/2026-12-30/ablation_nolora_mtp_summary.json",
    "community_scaling_q4ks": "docs/results/2026-12-30/community_scaling_summary.json",
    "inspect10_q4ks": "docs/results/2026-12-30/inspect10_paired_summary.json",
    "aime26_q4ks": "docs/results/2026-12-30/aime26_teamwork_summary.json",
    "tb2_q4ks": "docs/results/2026-12-30/terminal_bench_summary.json",
    "agentic_ttft": "docs/results/2026-12-30/agentic_ttft_scenarios.json",
    "campaign_q4ks": "docs/results/2026-12-30/showcase_campaign_receipt.json",
}

# Generic copy-hygiene patterns disallowed in headlines, subtitles & panel titles
BANNED_HEADLINE_PATTERNS = [
    r"zero\s*synthetic",
    r"zero\s*empty\s*cells",
    r"zero\s*missing\s*cells",
    r"zero\s*cross-rig",
    r"fixed\s*rescored",
    r"no\s*engine-induced\s*overthinking",
    r"\bW[1-9]\b",
    r"\bunlocks?\b",
    r"\bSLO\b",
]

# Generic structural privacy & boundary patterns forbidden anywhere in rendered output
BANNED_GLOBAL_PATTERNS = [
    r"[A-Za-z]:\\Users\\",
    r"/home/[a-zA-Z0-9._-]+/",
    r"/srv/[a-zA-Z0-9._-]+/",
    r"/mnt/[a-z]/Users/",
    r"\b192\.168\.\d+\.\d+\b",
    r"\b10\.\d+\.\d+\.\d+\b",
    r"\b172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+\b",
    r"\b127\.0\.0\.1\b",
    r"\bphase-[123]\b",
    r"\bU\d{3}\b",
    r"\bQPS\b",
    r"\bL3\s+spill\b",
    r"\byapping\b",
]

# Publicly disclosed release commit SHAs allowed in footers only (banned in headlines/subtitles)
PUBLIC_COMMIT_ALLOWLIST = frozenset({"0c68f9dc7", "cdd77eb1f"})


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = hex_to_rgb(hex_color)
    return f"rgba({r},{g},{b},{alpha:.3f})"


# ---------------------------------------------------------------------------
# Font Embedding (SIL OFL 1.1 vendored fonts)
# ---------------------------------------------------------------------------
def build_font_css() -> str:
    specs = [
        ("Inter", "100 900", "normal", "Inter-Regular.ttf"),
        ("JetBrains Mono", "100 800", "normal", "JetBrainsMono-Var.ttf"),
    ]
    blocks: list[str] = []
    for family, weight, style, filename in specs:
        fp = FONTS_DIR / filename
        if not fp.exists():
            raise FileNotFoundError(f"Missing vendored SIL-OFL font: {fp}")
        b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
        blocks.append(
            f"@font-face {{\n"
            f"  font-family: '{family}';\n"
            f"  font-weight: {weight};\n"
            f"  font-style: {style};\n"
            f"  font-display: block;\n"
            f"  src: url('data:font/ttf;base64,{b64}') format('truetype');\n"
            f"}}"
        )
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# Statistical Helpers (Wilson CI & Unpaired Newcombe-Wilson Difference CI)
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    den = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / den
    half = (z / den) * math.sqrt(p * (1.0 - p) / n + (z * z) / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def newcombe_paired_ci_pp(
    n11: int, n10: int, n01: int, n00: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Newcombe (1998) Method 10 paired difference 95% CI in percentage points."""
    n = n11 + n10 + n01 + n00
    if n <= 0:
        return 0.0, 0.0
    k1 = n11 + n10
    k2 = n11 + n01
    p1 = k1 / n
    p2 = k2 / n
    l1, u1 = wilson_ci(k1, n, z)
    l2, u2 = wilson_ci(k2, n, z)
    denom = math.sqrt(float((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)))
    if denom <= 0.0:
        phi = 0.0
    else:
        cross = n11 * n00 - n10 * n01
        num = max(abs(cross) - 0.5 * n, 0.0)
        phi = math.copysign(num / denom, cross) if cross != 0 else 0.0
    theta = p1 - p2
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    dh = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return max(-1.0, theta - dl) * 100.0, min(1.0, theta + dh) * 100.0


def fmt_half_up(val: float, decimals: int = 1) -> str:
    factor = 10 ** decimals
    neg = val < 0.0
    rounded = math.floor(abs(val) * factor + 0.5 + 1e-9) / factor
    if rounded == 0.0:
        neg = False
    prefix = "-" if neg else ""
    return f"{prefix}{rounded:.{decimals}f}"


def fmt_k(val: float, decimals: int = 1) -> str:
    if val >= 1000.0:
        return f"{fmt_half_up(val / 1000.0, decimals)}K"
    return f"{int(math.floor(val + 0.5))}"


def fmt_int(val: float) -> str:
    return f"{int(round(val)):,}"


def fmt_ms_human(ms: float) -> str:
    if ms >= 10000.0:
        return f"{ms / 1000.0:.1f}s"
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    return f"{ms:.0f} ms"


def _fmt_month_yr(iso_date: str) -> str:
    months = {
        "01": "Jan", "02": "Feb", "03": "Mar", "04": "Apr",
        "05": "May", "06": "Jun", "07": "Jul", "08": "Aug",
        "09": "Sep", "10": "Oct", "11": "Nov", "12": "Dec",
    }
    yr, mo = iso_date.split("-")[0], iso_date.split("-")[1]
    return f"{months[mo]} '{yr[2:]}"


def _fmt_price_short(val: float) -> str:
    if val >= 10.0:
        return f"${val:.0f}"
    if abs(val - round(val)) < 1e-6:
        return f"${val:.0f}"
    return f"${val:.2f}"


# ---------------------------------------------------------------------------
# SVG Primitive Helpers
# ---------------------------------------------------------------------------
def svg_text(
    x: float,
    y: float,
    text: str,
    *,
    fill: str,
    size: float = 12.5,
    weight: int = 500,
    family: str = "Inter",
    anchor: str = "start",
    baseline: str = "alphabetic",
    italic: bool = False,
    tracking: str | None = None,
    word_spacing: str | None = None,
    halo_bg: str | None = None,
    halo_width: float = 5.0,
    rotate: float | None = None,
    role: str | None = None,
    inside: str | None = None,
) -> str:
    eff_size = max(float(size), 11.2)
    eff_weight = max(int(weight), 500)
    style_parts = [
        f"font-family:'{family}',sans-serif"
        if family != "JetBrains Mono"
        else "font-family:'JetBrains Mono',monospace",
        f"font-size:{eff_size:.2f}px",
        f"font-weight:{eff_weight}",
    ]
    if italic:
        style_parts.append("font-style:italic")
    if family == "JetBrains Mono":
        style_parts.append("font-variant-numeric:tabular-nums;font-feature-settings:'zero' 0")
    if tracking:
        style_parts.append(f"letter-spacing:{tracking}")
    if word_spacing:
        style_parts.append(f"word-spacing:{word_spacing}")
    if halo_bg:
        style_parts.append(
            f"paint-order:stroke;stroke:{halo_bg};stroke-width:{halo_width:.1f}px;stroke-linejoin:round"
        )
    attrs = [
        f'x="{x:.2f}"',
        f'y="{y:.2f}"',
        f'fill="{fill}"',
        f'text-anchor="{anchor}"',
        f'dominant-baseline="{baseline}"',
        f'style="{";".join(style_parts)}"',
    ]
    if rotate is not None:
        attrs.append(f'transform="rotate({rotate:.1f} {x:.2f} {y:.2f})"')
    if role:
        attrs.append(f'data-role="{role}"')
    if inside:
        attrs.append(f'data-inside="{inside}"')
    return f"<text {' '.join(attrs)}>{esc(text)}</text>"


def svg_mixed_text(
    x: float,
    y: float,
    spans: list[tuple[str, dict[str, Any]]],
    *,
    anchor: str = "start",
    baseline: str = "alphabetic",
    role: str | None = None,
    halo_bg: str | None = None,
    word_spacing: str | None = None,
    inside: str | None = None,
) -> str:
    """Single <text> element with multiple styled <tspan> runs."""
    parts = []
    for txt, st in spans:
        fam = st.get("family", "Inter")
        sz = max(float(st.get("size", 13.0)), 11.2)
        wt = max(int(st.get("weight", 500)), 500)
        fl = st.get("fill", "#000000")
        dx = st.get("dx")
        dy = st.get("dy")
        css = [
            f"font-family:'{fam}',monospace"
            if fam == "JetBrains Mono"
            else f"font-family:'{fam}',sans-serif",
            f"font-size:{sz:.2f}px",
            f"font-weight:{wt}",
        ]
        if fam == "JetBrains Mono":
            css.append("font-variant-numeric:tabular-nums;font-feature-settings:'zero' 0")
        if st.get("italic"):
            css.append("font-style:italic")
        a = [f'fill="{fl}"', f'style="{";".join(css)}"']
        if dx is not None:
            a.append(f'dx="{dx}"')
        if dy is not None:
            a.append(f'dy="{dy}"')
        parts.append(f"<tspan {' '.join(a)}>{esc(txt)}</tspan>")
    extra = ['xml:space="preserve"']
    text_css = ["white-space:pre"]
    if word_spacing:
        text_css.append(f"word-spacing:{word_spacing}")
    if halo_bg:
        text_css.append(
            f"paint-order:stroke;stroke:{halo_bg};stroke-width:6px;stroke-linejoin:round"
        )
    extra.append(f'style="{";".join(text_css)}"')
    if role:
        extra.append(f'data-role="{role}"')
    if inside:
        extra.append(f'data-inside="{inside}"')
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
        f'dominant-baseline="{baseline}" {" ".join(extra)}>{"".join(parts)}</text>'
    )


def marker_circle(
    cx: float, cy: float, r: float, fill: str, stroke: str, sw: float = 1.5
) -> str:
    return (
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" />'
    )


def marker_square(
    cx: float, cy: float, size: float, fill: str, stroke: str, sw: float = 1.4
) -> str:
    h = size / 2.0
    return (
        f'<rect x="{cx - h:.2f}" y="{cy - h:.2f}" width="{size:.2f}" '
        f'height="{size:.2f}" rx="1.0" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" />'
    )


def marker_diamond(
    cx: float, cy: float, r: float, fill: str, stroke: str, sw: float = 1.4
) -> str:
    pts = (
        f"{cx:.2f},{cy - r:.2f} {cx + r:.2f},{cy:.2f} "
        f"{cx:.2f},{cy + r:.2f} {cx - r:.2f},{cy:.2f}"
    )
    return (
        f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" />'
    )


def marker_triangle(
    cx: float, cy: float, r: float, fill: str, stroke: str, sw: float = 1.4
) -> str:
    pts = (
        f"{cx:.2f},{cy - r * 1.05:.2f} {cx + r * 0.98:.2f},{cy + r * 0.85:.2f} "
        f"{cx - r * 0.98:.2f},{cy + r * 0.85:.2f}"
    )
    return (
        f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" />'
    )


def marker_cross(cx: float, cy: float, r: float, stroke: str, sw: float = 2.0) -> str:
    return (
        f'<g stroke="{stroke}" stroke-width="{sw:.2f}" stroke-linecap="round">'
        f'<line x1="{cx - r:.2f}" y1="{cy - r:.2f}" x2="{cx + r:.2f}" y2="{cy + r:.2f}" />'
        f'<line x1="{cx + r:.2f}" y1="{cy - r:.2f}" x2="{cx - r:.2f}" y2="{cy + r:.2f}" />'
        f"</g>"
    )


# ---------------------------------------------------------------------------
# Editorial Plate HTML Shell
# ---------------------------------------------------------------------------
def build_plate_html(
    *,
    font_css: str,
    theme: str,
    width: int,
    height: int,
    headline: str,
    subtitle: str,
    footer: str,
    svg_body: str,
    svg_height: int,
    register_token: str = "strata_primary",
) -> str:
    p = PALETTES[theme]
    reg_color = p[register_token]
    hl_lh = "1.20" if theme == "dark" else "1.18"
    sub_ls = "0.004em" if theme == "dark" else "0"
    body_wt = 500 if theme == "dark" else 450
    content_w = width - 88
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
{font_css}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: {width}px;
  height: {height}px;
  background: {p["ground"]};
  color: {p["ink_primary"]};
  overflow: hidden;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
  font-optical-sizing: auto;
  font-feature-settings: 'cv02', 'cv03', 'cv04', 'cv11';
}}
#canvas {{
  width: {width}px;
  height: {height}px;
  background: {p["ground"]};
  padding: 26px 44px 20px 44px;
  display: flex;
  flex-direction: column;
}}
.top-rule {{
  position: relative;
  width: 100%;
  height: 1.5px;
  background: {p["rule_strong"]};
  margin-bottom: 14px;
  flex-shrink: 0;
}}
.top-rule::before {{
  content: "";
  position: absolute;
  left: 0;
  top: -0.75px;
  width: 48px;
  height: 3px;
  background: {reg_color};
}}
.headline {{
  font-family: 'Inter', sans-serif;
  font-weight: 700;
  font-size: 22.5px;
  line-height: {hl_lh};
  letter-spacing: -0.014em;
  color: {p["ink_primary"]};
  text-wrap: balance;
  margin-bottom: 6px;
  flex-shrink: 0;
}}
.subtitle {{
  font-family: 'Inter', sans-serif;
  font-weight: {body_wt};
  font-size: 14.4px;
  line-height: 1.38;
  letter-spacing: {sub_ls};
  color: {p["ink_secondary"]};
  margin-bottom: 14px;
  flex-shrink: 0;
}}
.chart-wrap {{
  flex: 1 1 auto;
  display: flex;
  align-items: stretch;
}}
.chart-wrap svg {{
  display: block;
  width: {content_w}px;
  height: {svg_height}px;
  overflow: visible;
}}
.footer {{
  margin-top: auto;
  padding-top: 10px;
  border-top: 1px solid {p["grid"]};
  font-family: 'Inter', sans-serif;
  font-weight: {body_wt};
  font-size: 11.4px;
  line-height: 1.36;
  color: {p["ink_muted"]};
  flex-shrink: 0;
}}
</style>
</head>
<body>
  <div id="canvas">
    <div class="top-rule"></div>
    <h1 class="headline" data-copy-scope="headline">{esc(headline)}</h1>
    <p class="subtitle" data-copy-scope="subtitle">{esc(subtitle)}</p>
    <div class="chart-wrap">
      <svg xmlns="http://www.w3.org/2000/svg" width="{content_w}" height="{svg_height}" viewBox="0 0 {content_w} {svg_height}">
        {svg_body}
      </svg>
    </div>
    <footer class="footer" data-copy-scope="footer">{esc(footer)}</footer>
  </div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Load All Sealed Data Sources
# ---------------------------------------------------------------------------
def load_all_data(
    community_scaling_path: Path | None = None,
    frontier_teamwork_path: Path | None = None,
    agentic_ttft_path: Path | None = None,
) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for key, rel in SOURCE_FILES.items():
        fp = REPO_ROOT / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing sealed JSON source: {fp}")
        data[key] = json.loads(fp.read_text(encoding="utf-8"))
    if community_scaling_path is not None:
        data["community_scaling_q4ks"] = json.loads(
            community_scaling_path.read_text(encoding="utf-8")
        )
    if frontier_teamwork_path is not None:
        data["aime26_q4ks"] = json.loads(
            frontier_teamwork_path.read_text(encoding="utf-8")
        )
    if agentic_ttft_path is not None:
        data["agentic_ttft"] = json.loads(
            agentic_ttft_path.read_text(encoding="utf-8")
        )
    return data


# ===========================================================================
# ARTIFACT SP: GitHub Social Preview (1280 x 640 Dark Flat 0-deg Billboard)
# ===========================================================================
def render_social_preview(
    font_css: str, data: dict[str, Any]
) -> tuple[str, int, int, int]:
    theme = "dark"
    p = PALETTES[theme]
    W, H = 1280, 640

    dr = data["dual_rig_q4ks"]["rigs"]
    ada = dr["4x-rtx4090-sm89"]
    oss = data["official_oss"]["rigs"]
    oss_4090 = oss["4x-rtx4090-sm89"]["arms"]
    oss_3090 = oss["2x-rtx3090-sm86"]["arms"]
    tb2 = data["tb2_q4ks"]

    rungs = ["8192", "16384", "32768", "65536", "131072"]
    pf = ada["paired_prefill"]
    xs_tok = [int(k) for k in rungs]
    agx_vals = [pf[k]["agx_tps_p50"] / 1000.0 for k in rungs]
    van_vals = [pf[k]["vanilla_tps_p50"] / 1000.0 for k in rungs]

    peak_agx_k = max(agx_vals)
    peak_idx = agx_vals.index(peak_agx_k)
    peak_lbl = ["8K", "16K", "32K", "64K", "131K"][peak_idx]
    peak_mult = pf[rungs[peak_idx]]["speedup_p50_x"]
    agx_64_k = agx_vals[3]
    van_131_k = van_vals[-1]

    ada_c24_ap = oss_4090["R3_agx_lora05_bmtp1"]["aiperf"]["dec_128_512_c24"]["output_token_throughput"]
    van_c24_ap = oss_4090["R0_vanilla"]["aiperf"]["dec_128_512_c24"]["output_token_throughput"]
    ada_c24_pct = (ada_c24_ap / van_c24_ap - 1.0) * 100.0
    amp_c12_ap = oss_3090["agx_lora05_bmtp1"]["aiperf"]["dec_128_512_c12"]["output_token_throughput"]
    van_c12_ap = oss_3090["vanilla_0l"]["aiperf"]["dec_128_512_c12"]["output_token_throughput"]
    amp_c12_pct = (amp_c12_ap / van_c12_ap - 1.0) * 100.0
    es_r3 = oss_4090["R3_agx_lora05_bmtp1"]["evalscope_summary"]["macro_12_pct"]
    es_r0 = oss_4090["R0_vanilla"]["evalscope_summary"]["macro_12_pct"]

    # Right-panel pure vector curve coordinates (inside >=48px safe zone: x <= 1224)
    px0, px1 = 744.0, 1210.0
    py0, py1 = 158.0, 500.0
    log_min = math.log2(8192.0)
    log_max = math.log2(131072.0)
    y_max = 58.0

    def sx(tok: float) -> float:
        return px0 + (math.log2(tok) - log_min) / (log_max - log_min) * (px1 - px0)

    def sy(kval: float) -> float:
        return py1 - (kval / y_max) * (py1 - py0)

    agx_xy = [(sx(t), sy(v)) for t, v in zip(xs_tok, agx_vals)]
    van_xy = [(sx(t), sy(v)) for t, v in zip(xs_tok, van_vals)]

    agx_path = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in agx_xy)
    area_path = (
        agx_path
        + f" L {agx_xy[-1][0]:.2f} {py1:.2f} L {agx_xy[0][0]:.2f} {py1:.2f} Z"
    )
    van_path = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in van_xy)

    svg_parts: list[str] = [
        f"<defs>"
        f'<linearGradient id="spWash" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{p["strata_primary"]}" stop-opacity="0.22" />'
        f'<stop offset="100%" stop-color="{p["strata_primary"]}" stop-opacity="0.00" />'
        f"</linearGradient>"
        f"</defs>",
        # Top editorial rule + 64px Viridian register bar (>=48px safe zone)
        f'<line x1="56" y1="52" x2="1224" y2="52" stroke="{p["rule_strong"]}" stroke-width="1.5" />',
        f'<rect x="56" y="50.5" width="64" height="3.5" fill="{p["strata_primary"]}" />',
        # Official Strata 3-bar SVG mark
        f'<g transform="translate(56, 84)">'
        f'<rect x="9" y="0" width="34" height="9" rx="4.5" fill="{p["ink_primary"]}" />'
        f'<rect x="0" y="15" width="52" height="9" rx="4.5" fill="{p["strata_primary"]}" />'
        f'<rect x="9" y="30" width="34" height="9" rx="4.5" fill="{p["ink_primary"]}" />'
        f"</g>",
        # Solid wordmark
        svg_text(
            54,
            212,
            "Strata-AGX",
            fill=p["ink_primary"],
            size=74,
            weight=700,
            tracking="-0.03em",
            role="headline",
        ),
        # Thesis statement
        svg_text(
            56,
            262,
            "Multi-GPU CUDA serving · Swift-Qwen4-35B Q4_K_S",
            fill=p["ink_secondary"],
            size=22.5,
            weight=400,
            role="subtitle",
        ),
        svg_text(
            56,
            298,
            "4× RTX 4090* (sm_89) & 2× RTX 3090 (sm_86) · BF16 PLE",
            fill=p["ink_muted"],
            size=15.5,
            weight=400,
            family="JetBrains Mono",
        ),
        # Hairline divider above 3 unboxed dual-rig KPI proof columns
        f'<line x1="56" y1="348" x2="672" y2="348" stroke="{p["grid"]}" stroke-width="1.5" />',
        # Col 1: 4x4090 Cold Prefill
        svg_text(
            56,
            426,
            f"{peak_agx_k:.1f}K",
            fill=p["strata_primary"],
            size=44,
            weight=700,
            family="JetBrains Mono",
        ),
        svg_text(56, 462, "4× 4090 prefill", fill=p["ink_primary"], size=17, weight=700),
        svg_text(
            56,
            488,
            f"{peak_mult:.2f}× vs. Vanilla @{peak_lbl}",
            fill=p["ink_muted"],
            size=15.5,
            weight=400,
        ),
        # Col 2: 4x4090 aiperf c=24 decode
        svg_text(
            280,
            426,
            fmt_int(ada_c24_ap),
            fill=p["ink_primary"],
            size=44,
            weight=700,
            family="JetBrains Mono",
        ),
        svg_text(280, 462, "aiperf c=24 decode", fill=p["ink_primary"], size=17, weight=700),
        svg_text(
            280,
            488,
            f"+{ada_c24_pct:.0f}% vs. Vanilla ({fmt_int(van_c24_ap)})",
            fill=p["ink_muted"],
            size=15.5,
            weight=400,
        ),
        # Col 3: 2x3090 aiperf c=12 decode
        svg_text(
            502,
            426,
            fmt_int(amp_c12_ap),
            fill=p["ampere_ochre"],
            size=44,
            weight=700,
            family="JetBrains Mono",
        ),
        svg_text(502, 462, "2× 3090 aiperf c=12", fill=p["ink_primary"], size=17, weight=700),
        svg_text(
            502,
            488,
            f"+{amp_c12_pct:.0f}% vs. Vanilla ({fmt_int(van_c12_ap)})",
            fill=p["ink_muted"],
            size=15.5,
            weight=400,
        ),
        # Quiet footer anchor on left (inside 48px bottom safe zone: y=576 <= 592)
        svg_text(
            56,
            566,
            f"evalscope 12-bench {es_r3:.1f}% vs {es_r0:.1f}% · TB 2.0 {tb2['passed']}/{tb2['completed_tasks']} ({tb2['passed']}/{tb2.get('scored_tasks', tb2['completed_tasks'])} scored) · *BAR1-P2P, >=64G RAM",
            fill=p["ink_muted"],
            size=13.2,
            weight=400,
        ),
        # Vertical separator between editorial spine and right curve
        f'<line x1="704" y1="84" x2="704" y2="578" stroke="{p["grid"]}" stroke-width="1.5" />',
        # Right data panel title
        svg_text(
            px0,
            106,
            "Q4_K_S cold prefill on 4× RTX 4090*",
            fill=p["ink_secondary"],
            size=19,
            weight=700,
        ),
        # Horizontal gridlines (20K, 40K) + baseline
        f'<line x1="{px0:.2f}" y1="{sy(20):.2f}" x2="{px1:.2f}" y2="{sy(20):.2f}" stroke="{p["grid"]}" stroke-width="1" />',
        f'<line x1="{px0:.2f}" y1="{sy(40):.2f}" x2="{px1:.2f}" y2="{sy(40):.2f}" stroke="{p["grid"]}" stroke-width="1" />',
        f'<line x1="{px0:.2f}" y1="{py1:.2f}" x2="{px1:.2f}" y2="{py1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.5" />',
        # Area wash & solid data curves
        f'<path d="{area_path}" fill="url(#spWash)" />',
        f'<path d="{van_path}" fill="none" stroke="{p["vanilla_neutral"]}" stroke-width="2.6" data-role="data-curve" />',
        f'<path d="{agx_path}" fill="none" stroke="{p["strata_primary"]}" stroke-width="4.4" data-role="data-curve" />',
    ]

    for x, y in van_xy:
        svg_parts.append(marker_circle(x, y, 5.0, p["ground"], p["vanilla_neutral"], 2.3))
    for x, y in agx_xy:
        svg_parts.append(marker_circle(x, y, 5.8, p["strata_primary"], p["ground"], 2.0))

    # Crisp large direct labels (legible at 300px thumbnail!)
    x_64, y_64 = agx_xy[3]
    x_131, y_131 = agx_xy[-1]
    x_131_v, y_131_v = van_xy[-1]

    svg_parts.append(
        svg_mixed_text(
            x_131 - 2,
            y_131 - 24,
            [
                (
                    f"{peak_agx_k:.1f}K ",
                    {
                        "family": "JetBrains Mono",
                        "size": 24,
                        "weight": 700,
                        "fill": p["strata_primary"],
                    },
                ),
                (
                    "Strata-AGX",
                    {
                        "family": "Inter",
                        "size": 17,
                        "weight": 700,
                        "fill": p["strata_primary"],
                    },
                ),
            ],
            anchor="end",
        )
    )
    svg_parts.append(
        f'<line x1="{x_131:.2f}" y1="{y_131 - 8:.2f}" x2="{x_131:.2f}" y2="{y_131 - 18:.2f}" stroke="{p["strata_primary"]}" stroke-width="1.6" />'
    )

    svg_parts.append(
        svg_text(
            x_64,
            y_64 + 30,
            f"{agx_64_k:.1f}K @64K",
            fill=p["strata_primary"],
            size=16.0,
            weight=700,
            family="JetBrains Mono",
            anchor="middle",
        )
    )

    svg_parts.append(
        svg_mixed_text(
            x_131_v - 4,
            y_131_v - 18,
            [
                (
                    f"{van_131_k:.1f}K ",
                    {
                        "family": "JetBrains Mono",
                        "size": 19,
                        "weight": 700,
                        "fill": p["vanilla_neutral"],
                    },
                ),
                (
                    "Vanilla v0.2.42",
                    {
                        "family": "Inter",
                        "size": 15.5,
                        "weight": 400,
                        "fill": p["vanilla_neutral"],
                    },
                ),
            ],
            anchor="end",
        )
    )

    for lbl, tok in [("8K", 8192), ("16K", 16384), ("32K", 32768), ("64K", 65536), ("131K", 131072)]:
        xx = sx(tok)
        svg_parts.append(
            f'<line x1="{xx:.2f}" y1="{py1:.2f}" x2="{xx:.2f}" y2="{py1 + 6:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.5" />'
        )
        anc = "end" if lbl == "131K" else ("start" if lbl == "8K" else "middle")
        svg_parts.append(
            svg_text(
                xx,
                py1 + 28,
                lbl,
                fill=p["ink_muted"],
                size=15,
                weight=400,
                family="JetBrains Mono",
                anchor=anc,
            )
        )
    svg_parts.append(
        svg_text(
            (px0 + px1) / 2.0,
            py1 + 62,
            "Cold prompt length (tokens, log2 · 0% prefix cache)",
            fill=p["ink_muted"],
            size=15,
            weight=400,
            anchor="middle",
        )
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
{font_css}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: {W}px;
  height: {H}px;
  background: {p["ground"]};
  overflow: hidden;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
  font-optical-sizing: auto;
  font-feature-settings: 'cv02', 'cv03', 'cv04', 'cv11';
}}
#canvas {{
  width: {W}px;
  height: {H}px;
  background: {p["ground"]};
}}
</style>
</head>
<body>
  <div id="canvas">
    <svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
      {"".join(svg_parts)}
    </svg>
  </div>
</body>
</html>
"""
    return html_doc, W, H, 1


# ===========================================================================
# FIGURE 1: Ada 4x RTX 4090 Official NVIDIA aiperf Serving Scaling (1200 x 548)
# ===========================================================================
def render_fig1(
    font_css: str, theme: str, data: dict[str, Any]
) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 568
    svg_h = 376

    oss4 = data["official_oss"]["rigs"]["4x-rtx4090-sm89"]["arms"]
    ada = data["dual_rig_q4ks"]["rigs"]["4x-rtx4090-sm89"]
    r0 = oss4["R0_vanilla"]["aiperf"]
    r1 = oss4["R1_agx_0l_bmtp0"]["aiperf"]
    r2 = oss4["R2_agx_0l_bmtp1"]["aiperf"]
    r3 = oss4["R3_agx_lora05_bmtp1"]["aiperf"]

    concs = [1, 4, 8, 16, 24]
    s_r0 = [r0[f"dec_128_512_c{c}"]["output_token_throughput"] for c in concs]
    s_r1 = [r1[f"dec_128_512_c{c}"]["output_token_throughput"] for c in concs]
    s_r2 = [r2[f"dec_128_512_c{c}"]["output_token_throughput"] for c in concs]
    s_r3 = [r3[f"dec_128_512_c{c}"]["output_token_throughput"] for c in concs]

    p_r0 = [r0[f"dec_2k256_c{c}"]["output_token_throughput"] for c in concs]
    p_r1 = [r1[f"dec_2k256_c{c}"]["output_token_throughput"] for c in concs]
    p_r2 = [r2[f"dec_2k256_c{c}"]["output_token_throughput"] for c in concs]
    p_r3 = [r3[f"dec_2k256_c{c}"]["output_token_throughput"] for c in concs]

    c24_r3_x = s_r3[-1] / s_r0[-1]
    c24_r1_x = s_r1[-1] / s_r0[-1]
    c24_r3_pct = (c24_r3_x - 1.0) * 100.0
    c24_p_r3_pct = (p_r3[-1] / p_r0[-1] - 1.0) * 100.0
    c24_p_r1_pct = (p_r1[-1] / p_r0[-1] - 1.0) * 100.0
    c4_mtp_pct = (s_r2[1] / s_r0[1] - 1.0) * 100.0
    pf131_r2_k = r2["pf_131k"]["prefill_throughput_per_user_avg"] / 1000.0
    pf131_r0_k = r0["pf_131k"]["prefill_throughput_per_user_avg"] / 1000.0
    cold131_k = ada["paired_prefill"]["131072"]["agx_tps_p50"] / 1000.0
    r3_itl95 = r3["dec_128_512_c24"]["itl_ms"]["p95"]
    r0_itl95 = r0["dec_128_512_c24"]["itl_ms"]["p95"]
    r1_tpj = r1["dec_128_512_c24"]["nvidia_output_tokens_per_joule"]
    r3_tpj = r3["dec_128_512_c24"]["nvidia_output_tokens_per_joule"]
    r0_tpj = r0["dec_128_512_c24"]["nvidia_output_tokens_per_joule"]
    r3_2k_tpj = r3["dec_2k256_c24"]["nvidia_output_tokens_per_joule"]
    r0_2k_tpj = r0["dec_2k256_c24"]["nvidia_output_tokens_per_joule"]
    r0_2k_itl95 = r0["dec_2k256_c24"]["itl_ms"]["p95"]
    pois_u_r3 = r3["poisson_20rps"]["output_token_throughput_per_user"]
    pois_u_r0 = r0["poisson_20rps"]["output_token_throughput_per_user"]
    vis_r2_ms = r2["vis_1080p_c1"]["ttft_ms"]["p50"]
    vis_r0_ms = r0["vis_1080p_c1"]["ttft_ms"]["p50"]

    headline = (
        f"Official NVIDIA aiperf (4× RTX 4090*): {fmt_int(s_r3[-1])}–{fmt_int(s_r1[-1])} tok/s c=24 "
        f"(+{c24_r3_pct:.0f}%–+{(c24_r1_x - 1) * 100:.0f}%) and {r3_itl95:.1f} ms ITL p95"
    )
    subtitle = (
        "NVIDIA aiperf==0.14.0 (--streaming --gpu-telemetry pynvml, seed=42) on ukisai/Swift-Qwen4-35B-A3B Q4_K_S + BF16 PLE: "
        "4-arm ablation (R0 Vanilla, R1 bmtp=0, R2 bmtp=1, R3 +LoRA :0.5)."
    )
    footer = (
        f"Source: official_oss_eval_summary.json (NVIDIA aiperf==0.14.0, 2026-12-30; *4×4090 BAR1-P2P, --ple-io anon, 0 Xids). "
        f"128→512 c=24: R3 {fmt_int(s_r3[-1])} ({r3_tpj:.2f} tok/J, {r3_itl95:.2f}ms ITL p95) vs R0 {fmt_int(s_r0[-1])} ({r0_tpj:.2f} tok/J, {r0_itl95:.2f}ms); "
        f"bmtp=0 ({fmt_int(s_r1[-1])}) edges bmtp=1 ({fmt_int(s_r2[-1])}) on synthetic random-text aiperf while real-text A3 hits 72.4% MTP accept (2,870 e2e / 3,166 pure). "
        f"aiperf pf_131k {pf131_r2_k:.1f}K vs {pf131_r0_k:.1f}K (2.23×, 50% shared prefix; 0%-cache cold {cold131_k:.1f}K); Poisson 2/s {pois_u_r3:.0f} vs {pois_u_r0:.0f} tok/s/u; 1080p ViT {vis_r2_ms:.0f} vs {vis_r0_ms:.0f} ms."
    )

    svg: list[str] = [
        f"<defs>"
        f'<linearGradient id="f1Wash" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{p["strata_primary"]}" stop-opacity="0.12" />'
        f'<stop offset="100%" stop-color="{p["strata_primary"]}" stop-opacity="0.00" />'
        f"</linearGradient>"
        f"</defs>"
    ]

    # ---- LEFT PANEL: aiperf 128->512 Decode (0..550; plot 54..382; gutter 394..548) ----
    lx0, lx1 = 54.0, 382.0
    py0, py1 = 46.0, 322.0
    l_xs = [lx0 + 12.0 + i * (lx1 - lx0 - 18.0) / (len(concs) - 1) for i in range(len(concs))]

    def lsy(val: float) -> float:
        return py1 - (val / 2800.0) * (py1 - py0)

    svg.append(
        svg_text(
            0,
            18,
            "aiperf decode 128→512 (aggregate tok/s, 0% cache)",
            fill=p["ink_primary"],
            size=14.4,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )

    for yv in [0, 700, 1400, 2100, 2800]:
        yy = lsy(yv)
        sw = 1.5 if yv == 0 else 1.0
        col = p["rule_strong"] if yv == 0 else p["grid"]
        svg.append(f'<line x1="{lx0:.2f}" y1="{yy:.2f}" x2="{lx1 + 8:.2f}" y2="{yy:.2f}" stroke="{col}" stroke-width="{sw}" />')
        svg.append(svg_text(lx0 - 10, yy, f"{yv:,}", fill=p["ink_muted"], size=11.4, family="JetBrains Mono", anchor="end", baseline="central"))

    for xx, c in zip(l_xs, concs):
        svg.append(f'<line x1="{xx:.2f}" y1="{py1:.2f}" x2="{xx:.2f}" y2="{py1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
        svg.append(svg_text(xx, py1 + 21, f"c={c}", fill=p["ink_muted"], size=11.6, family="JetBrains Mono", anchor="middle"))
    svg.append(svg_text((lx0 + lx1) / 2.0, py1 + 44, "Concurrent aiperf streams (ignore_eos=true)", fill=p["ink_secondary"], size=12.0, anchor="middle"))

    xy_r0 = [(x, lsy(v)) for x, v in zip(l_xs, s_r0)]
    xy_r1 = [(x, lsy(v)) for x, v in zip(l_xs, s_r1)]
    xy_r3 = [(x, lsy(v)) for x, v in zip(l_xs, s_r3)]

    p_r0_d = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in xy_r0)
    p_r1_d = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in xy_r1)
    p_r3_d = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in xy_r3)
    p_wash = p_r3_d + f" L {xy_r3[-1][0]:.2f} {py1:.2f} L {xy_r3[0][0]:.2f} {py1:.2f} Z"

    svg.append(f'<path d="{p_wash}" fill="url(#f1Wash)" />')
    svg.append(f'<path d="{p_r0_d}" fill="none" stroke="{p["vanilla_neutral"]}" stroke-width="2.0" data-role="data-curve" />')
    svg.append(f'<path d="{p_r1_d}" fill="none" stroke="{p["strata_cobalt"]}" stroke-width="2.2" data-role="data-curve" />')
    svg.append(f'<path d="{p_r3_d}" fill="none" stroke="{p["strata_primary"]}" stroke-width="3.0" data-role="data-curve" />')

    for x, y in xy_r0:
        svg.append(marker_circle(x, y, 4.0, p["ground"], p["vanilla_neutral"], 1.8))
    for x, y in xy_r1:
        svg.append(marker_square(x, y, 6.6, p["strata_cobalt"], p["ground"], 1.3))
    for x, y in xy_r3:
        svg.append(marker_circle(x, y, 4.7, p["strata_primary"], p["ground"], 1.6))

    # c=4 MTP callout cleanly above ascending curve
    x4, y4 = xy_r3[1]
    svg.append(f'<line x1="{x4:.2f}" y1="{y4 - 7:.2f}" x2="{x4:.2f}" y2="{y4 - 44:.2f}" stroke="{p["strata_primary"]}" stroke-width="1.2" />')
    svg.append(svg_text(x4 - 8, y4 - 69, f"c=4 MTP: {fmt_int(s_r3[1])}", fill=p["strata_primary"], size=11.4, weight=700, family="JetBrains Mono", anchor="start"))
    svg.append(svg_text(x4 - 8, y4 - 49, f"(+{c4_mtp_pct:.0f}% vs R0)", fill=p["ink_secondary"], size=11.2, family="JetBrains Mono", anchor="start"))

    lx_lbl = lx1 + 14
    svg.append(svg_text(lx_lbl, xy_r1[-1][1] - 8, f"{fmt_int(s_r1[-1])} R1 bmtp=0", fill=p["strata_cobalt"], size=11.6, weight=700, family="JetBrains Mono", baseline="central"))
    svg.append(svg_text(lx_lbl, xy_r1[-1][1] + 10, f"({c24_r1_x:.2f}× · {r1_tpj:.2f} tok/J)", fill=p["ink_secondary"], size=11.2, family="JetBrains Mono", baseline="central"))

    y_r3_lbl = max(xy_r3[-1][1] + 18, xy_r1[-1][1] + 40)
    svg.append(svg_text(lx_lbl, y_r3_lbl, f"{fmt_int(s_r3[-1])} R3 +LoRA", fill=p["strata_primary"], size=11.8, weight=700, family="JetBrains Mono", baseline="central"))
    svg.append(svg_text(lx_lbl, y_r3_lbl + 18, f"(+{c24_r3_pct:.0f}% · {r3_tpj:.2f} tok/J)", fill=p["ink_secondary"], size=11.2, family="JetBrains Mono", baseline="central"))

    svg.append(svg_text(lx_lbl, xy_r0[-1][1] - 6, f"{fmt_int(s_r0[-1])} R0 Vanilla", fill=p["vanilla_neutral"], size=11.6, weight=700, family="JetBrains Mono", baseline="central"))
    svg.append(svg_text(lx_lbl, xy_r0[-1][1] + 12, f"({r0_tpj:.2f} tok/J · {r0_itl95:.1f}ms)", fill=p["ink_muted"], size=11.2, family="JetBrains Mono", baseline="central"))

    # ---- RIGHT PANEL: aiperf 2K->256 Prompt-Heavy Decode (576..1112; plot 632..940; gutter 954..1112) ----
    rx0, rx1 = 632.0, 940.0
    svg.append(
        svg_text(
            576,
            18,
            "aiperf prompt-heavy decode 2K→256 (tok/s)",
            fill=p["ink_primary"],
            size=14.4,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )

    def rsy(val: float) -> float:
        return py1 - (val / 1300.0) * (py1 - py0)

    r_xs = [rx0 + 12.0 + i * (rx1 - rx0 - 18.0) / (len(concs) - 1) for i in range(len(concs))]

    for yv in [0, 300, 600, 900, 1200]:
        yy = rsy(yv)
        sw = 1.5 if yv == 0 else 1.0
        col = p["rule_strong"] if yv == 0 else p["grid"]
        svg.append(f'<line x1="{rx0:.2f}" y1="{yy:.2f}" x2="{rx1 + 8:.2f}" y2="{yy:.2f}" stroke="{col}" stroke-width="{sw}" />')
        svg.append(svg_text(rx0 - 10, yy, f"{yv:,}", fill=p["ink_muted"], size=11.4, family="JetBrains Mono", anchor="end", baseline="central"))

    for xx, c in zip(r_xs, concs):
        svg.append(f'<line x1="{xx:.2f}" y1="{py1:.2f}" x2="{xx:.2f}" y2="{py1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
        svg.append(svg_text(xx, py1 + 21, f"c={c}", fill=p["ink_muted"], size=11.6, family="JetBrains Mono", anchor="middle"))
    svg.append(svg_text((rx0 + rx1) / 2.0, py1 + 44, "Concurrent streams (2,048 in → 256 out)", fill=p["ink_secondary"], size=12.0, anchor="middle"))

    d_r0 = [(x, rsy(v)) for x, v in zip(r_xs, p_r0)]
    d_r1 = [(x, rsy(v)) for x, v in zip(r_xs, p_r1)]
    d_r3 = [(x, rsy(v)) for x, v in zip(r_xs, p_r3)]

    dp_r0 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in d_r0)
    dp_r1 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in d_r1)
    dp_r3 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in d_r3)
    dp_wash = dp_r3 + f" L {d_r3[-1][0]:.2f} {py1:.2f} L {d_r3[0][0]:.2f} {py1:.2f} Z"

    svg.append(f'<path d="{dp_wash}" fill="url(#f1Wash)" />')
    svg.append(f'<path d="{dp_r0}" fill="none" stroke="{p["vanilla_neutral"]}" stroke-width="2.0" data-role="data-curve" />')
    svg.append(f'<path d="{dp_r1}" fill="none" stroke="{p["strata_cobalt"]}" stroke-width="2.2" data-role="data-curve" />')
    svg.append(f'<path d="{dp_r3}" fill="none" stroke="{p["strata_primary"]}" stroke-width="3.0" data-role="data-curve" />')

    for x, y in d_r0:
        svg.append(marker_circle(x, y, 4.0, p["ground"], p["vanilla_neutral"], 1.8))
    for x, y in d_r1:
        svg.append(marker_square(x, y, 6.6, p["strata_cobalt"], p["ground"], 1.3))
    for x, y in d_r3:
        svg.append(marker_circle(x, y, 4.7, p["strata_primary"], p["ground"], 1.6))

    svg.append(svg_text(rx0 + 8, rsy(1165.0), "2K→256 c=24 TTFT p50:", fill=p["ink_secondary"], size=11.2, anchor="start"))
    svg.append(svg_text(rx0 + 8, rsy(1070.0), "1.27s vs 2.26s (−44%)", fill=p["strata_primary"], size=11.4, weight=700, family="JetBrains Mono", anchor="start"))

    rx_lbl = rx1 + 14
    svg.append(svg_text(rx_lbl, d_r1[-1][1] - 8, f"{fmt_int(p_r1[-1])} R1 bmtp=0", fill=p["strata_cobalt"], size=11.6, weight=700, family="JetBrains Mono", baseline="central"))
    svg.append(svg_text(rx_lbl, d_r1[-1][1] + 10, f"(+{c24_p_r1_pct:.0f}% vs R0)", fill=p["ink_secondary"], size=11.2, family="JetBrains Mono", baseline="central"))

    yr3_r = max(d_r3[-1][1] + 14, d_r1[-1][1] + 40)
    svg.append(svg_text(rx_lbl, yr3_r, f"{fmt_int(p_r3[-1])} R3 +LoRA", fill=p["strata_primary"], size=11.8, weight=700, family="JetBrains Mono", baseline="central"))
    svg.append(svg_text(rx_lbl, yr3_r + 18, f"(+{c24_p_r3_pct:.0f}% · {r3_2k_tpj:.2f} tok/J)", fill=p["ink_secondary"], size=11.2, family="JetBrains Mono", baseline="central"))

    svg.append(svg_text(rx_lbl, d_r0[-1][1] - 6, f"{fmt_int(p_r0[-1])} R0 Vanilla", fill=p["vanilla_neutral"], size=11.6, weight=700, family="JetBrains Mono", baseline="central"))
    svg.append(svg_text(rx_lbl, d_r0[-1][1] + 12, f"({r0_2k_tpj:.2f} tok/J · {r0_2k_itl95:.1f}ms)", fill=p["ink_muted"], size=11.2, family="JetBrains Mono", baseline="central"))

    html_doc = build_plate_html(
        font_css=font_css,
        theme=theme,
        width=W,
        height=H,
        headline=headline,
        subtitle=subtitle,
        footer=footer,
        svg_body="".join(svg),
        svg_height=svg_h,
    )
    return html_doc, W, H, 2


# ===========================================================================
# FIGURE 2: Multi-Agent Stability, Fairness & Tail Latency (1200 x 584)
# ===========================================================================
def render_fig2(
    font_css: str, theme: str, data: dict[str, Any]
) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 704
    svg_h = 478

    ada = data["dual_rig_q4ks"]["rigs"]["4x-rtx4090-sm89"]
    ttft = data["agentic_ttft"]
    sc_by_id = {s["id"]: s for s in ttft["scenarios"]}

    cold = sc_by_id["cold_repo_ingest"]
    warm = sc_by_id["warm_prefix_multiturn"]
    park = sc_by_id["parked_l3_resume"]
    tc = sc_by_id["concurrent_toolcall_mixed"]
    chaos = sc_by_id["chaos_110_burst_storm"]
    vis = sc_by_id["vision_fhd_screenshot_agent"]

    ch_a = ada["chaos_110"]["strata_agx"]
    ch_v = ada["chaos_110"]["vanilla_upstream"]
    mpd_blk = ada["mixed_prefill_decode_64req"]
    sc_a = mpd_blk["strata_agx"]["metrics"]
    sc_v = mpd_blk["vanilla_upstream"]["metrics"]
    mpd_va = mpd_blk["strata_agx"]["verdict"]
    mpd_vv = mpd_blk["vanilla_upstream"]["verdict"]
    mpd_th = mpd_blk["thresholds"]
    dec = ada["paired_decode"]
    ch36 = ada["chaos_36agent_60s"]

    stalls_a = ch_a["failures"]["stall_events_gt_2s"]
    stalls_v = ch_v["failures"]["stall_events_gt_2s"]
    ov_a_s = ch_a["fairness"]["hol_blocking"]["short_overlapping_p95_ms"] / 1000.0
    ov_v_s = ch_v["fairness"]["hol_blocking"]["short_overlapping_p95_ms"] / 1000.0
    iso_a_ms = ch_a["fairness"]["hol_blocking"]["short_isolated_p50_ms"]
    iso_v_ms = ch_v["fairness"]["hol_blocking"]["short_isolated_p50_ms"]
    ov_delta_pct = (ov_a_s / ov_v_s - 1.0) * 100.0
    ch_j_a = ch_a["fairness"]["jains_fairness_proj"]
    ch_j_v = ch_v["fairness"]["jains_fairness_proj"]
    mpd_a = sc_a["mpd_tok_s"]
    mpd_v = sc_v["mpd_tok_s"]
    mpd_mult = mpd_a / mpd_v

    vis_a_pass = vis["metrics_strata_agx"]["pass_count"]
    vis_v_pass = vis["metrics_vanilla_upstream"]["pass_count"]
    vis_n = vis["metrics_strata_agx"]["sample_count"]
    tc_a = tc["by_concurrency"]["strata_agx"]
    tc_v = tc["by_concurrency"]["vanilla_upstream"]
    tc_exp = tc.get("tool_calls_expected", tc["n"])
    tc_a_calls = tc.get("tool_calls_completed_strata_agx", tc_exp)
    tc_v_calls = tc.get("tool_calls_completed_vanilla_upstream", sum(v["tool_calls_total"] for v in tc_v.values()))

    oss_sg = data["official_oss"]["silicon_gates"]
    oss4_arms = data["official_oss"]["rigs"]["4x-rtx4090-sm89"]["arms"]
    kv150 = oss_sg["kv_150k_l2_host_ram_4x4090"]
    pk150_a = park["by_ctx"]["strata_agx"]["150000"]
    pk150_v = park["by_ctx"]["vanilla_upstream"]["150000"]
    park_150 = {
        "id": park["id"],
        "baseline_median": pk150_v["ttft_p50_ms"],
        "baseline_p95_ms": pk150_v["ttft_p95_ms"],
        "agx_median": kv150["l2_ttft_ms"],
        "agx_p95_ms": kv150["l2_ttft_ms"],
        "speedup_p50_x": pk150_v["ttft_p50_ms"] / kv150["l2_ttft_ms"],
    }
    ap_vis_r3 = oss4_arms["R3_agx_lora05_bmtp1"]["aiperf"]["vis_1080p_c1"]["ttft_ms"]
    ap_vis_r0 = oss4_arms["R0_vanilla"]["aiperf"]["vis_1080p_c1"]["ttft_ms"]
    ap_pois_r3 = oss4_arms["R3_agx_lora05_bmtp1"]["aiperf"]["poisson_20rps"]
    ap_pois_r0 = oss4_arms["R0_vanilla"]["aiperf"]["poisson_20rps"]

    sp_vals = [warm["speedup_p50_x"], park_150["speedup_p50_x"], vis["speedup_p50_x"], cold["speedup_p50_x"], tc["speedup_p50_x"]]
    headline = (
        f"Zero burst stalls ({stalls_a} vs. {stalls_v}) and {min(sp_vals):.2f}×–{max(sp_vals):.2f}× faster "
        f"agentic TTFT across six 4× RTX 4090* workloads"
    )
    subtitle = (
        "Merged multi-agent stability, 150K L2 Host-RAM (110 ms, 0 SSD), and official aiperf Poisson/1080p Vision "
        "(ukisai/Swift-Qwen4-35B-A3B Q4_K_S + BF16 PLE, --lora :0.5 vs. Vanilla v0.2.42)."
    )
    footer = (
        f"Source: official_oss_eval_summary.json, agentic_ttft_scenarios.json & dual_rig_showcase_summary.json (2026-12-30; *4×4090 BAR1-P2P). "
        f"Burst-110 PASS (92.6s rerun, 0 stalls>2s, max gap 858 ms; paired overlap p95 {ov_a_s:.2f}s vs {ov_v_s:.2f}s, Jain {ch_j_a:.3f} vs {ch_j_v:.3f}). "
        f"150K L2 Host-RAM: {kv150['l2_ttft_ms']:.2f} ms ({kv150['l2_hit_pct']:.2f}% hit; L3 NVMe blocked by force_ram_only TBW guard, from SSD=0). "
        f"aiperf Poisson 2 req/s: {ap_pois_r3['output_token_throughput_per_user']:.0f} vs {ap_pois_r0['output_token_throughput_per_user']:.0f} tok/s/u (ITL p95 {ap_pois_r3['itl_ms']['p95']:.1f} vs {ap_pois_r0['itl_ms']['p95']:.1f} ms); "
        f"aiperf 1080p ViT c=1: {ap_vis_r3['p50']:.0f} vs {ap_vis_r0['p50']:.0f} ms. †Mixed P/D: both {mpd_va}/{mpd_vv}."
    )

    svg: list[str] = []

    # ---- LEFT PANEL (0..668): Six Heavy Agentic Scenarios p50 -> p95 (log10 ms) ----
    svg.append(
        svg_text(
            0,
            16,
            "Six heavy agentic scenarios: p50 median & p95 tail TTFT (log10 ms)",
            fill=p["ink_primary"],
            size=14.4,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_mixed_text(
            0,
            36,
            [
                ("●—| ", {"family": "JetBrains Mono", "size": 11.4, "weight": 700, "fill": p["strata_primary"]}),
                ("Strata-AGX p50 → p95     ", {"size": 11.4, "weight": 700, "fill": p["strata_primary"]}),
                ("○—| ", {"family": "JetBrains Mono", "size": 11.4, "fill": p["vanilla_neutral"]}),
                ("Upstream v0.2.42 p50 → p95", {"size": 11.4, "fill": p["ink_muted"]}),
            ],
        )
    )

    lx0, lx1 = 186.0, 502.0
    l_min, l_max = math.log10(50.0), math.log10(60000.0)

    def lsx(ms: float) -> float:
        cl = max(50.0, min(60000.0, ms))
        return lx0 + (math.log10(cl) - l_min) / (l_max - l_min) * (lx1 - lx0)

    warm_hit_pct = warm["metrics_strata_agx"]["prefix_hit_ratio"] * 100.0
    pk150_hit_pct = pk150_a["resume_hit_ratio_med"] * 100.0
    ordered_scenarios = [
        (warm, "Warm L1/L2 (32K)", f"{warm['n']}t · {fmt_half_up(warm_hit_pct, 1)}% hit", f"{warm['speedup_p50_x']:.2f}× p50"),
        (park_150, "Parked L2 (150K)", f"{pk150_hit_pct:.1f}% · 0 SSD", f"{park_150['speedup_p50_x']:.2f}× p50"),
        (vis, "FHD 1080p Vision", f"{vis_a_pass}/{vis_n} vs {vis_v_pass}/{vis_n}", f"{vis['speedup_p50_x']:.2f}× p50"),
        (cold, "Cold Ingest (64K)", f"n={cold['n']} · 0% cache", f"{cold['speedup_p50_x']:.2f}× p50"),
        (chaos, "Chaos 110 Burst", f"{stalls_a} vs {stalls_v} stalls", f"{chaos['speedup_p95_x']:.2f}× p95"),
        (tc, "Tool-Calls c12..36", f"{tc_a_calls} vs {tc_v_calls} ok", f"{tc['speedup_p50_x']:.2f}× p50"),
    ]

    ly_top = 70.0
    row_step = 60.0
    ly_bot = ly_top + (len(ordered_scenarios) - 1) * row_step + 24.0

    for mv, mlbl in [(50, "50ms"), (200, "200ms"), (1000, "1s"), (3000, "3s"), (10000, "10s"), (50000, "50s")]:
        xx = lsx(mv)
        svg.append(
            f'<line x1="{xx:.2f}" y1="{ly_top - 16:.2f}" x2="{xx:.2f}" y2="{ly_bot:.2f}" stroke="{p["rule_strong"] if mv == 50 else p["grid"]}" stroke-width="{1.3 if mv == 50 else 1.0}" />'
        )
        svg.append(svg_text(xx, ly_bot + 18, mlbl, fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="middle"))
    svg.append(f'<line x1="{lx0:.2f}" y1="{ly_bot:.2f}" x2="{lx1:.2f}" y2="{ly_bot:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.3" />')
    svg.append(svg_text((lx0 + lx1) / 2.0, ly_bot + 40, "Time to first token (log10 dot+whisker, lower is faster)", fill=p["ink_secondary"], size=11.6, anchor="middle"))

    for idx, (sc, lbl, sub, badge) in enumerate(ordered_scenarios):
        cy = ly_top + idx * row_step
        if idx > 0:
            svg.append(f'<line x1="0" y1="{cy - row_step / 2.0:.2f}" x2="664" y2="{cy - row_step / 2.0:.2f}" stroke="{p["grid"]}" stroke-opacity="0.55" stroke-width="0.9" />')

        svg.append(svg_text(lx0 - 12, cy - 8, lbl, fill=p["ink_primary"], size=11.8, weight=700, anchor="end", baseline="central"))
        svg.append(svg_text(lx0 - 12, cy + 12, sub, fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="end", baseline="central"))

        b50, b95 = float(sc["baseline_median"]), float(sc["baseline_p95_ms"])
        a50, a95 = float(sc["agx_median"]), float(sc["agx_p95_ms"])
        yv, ya = cy - 9.0, cy + 9.0
        xb50, xb95 = lsx(b50), lsx(b95)
        xa50, xa95 = lsx(a50), lsx(a95)

        svg.append(f'<line x1="{lx0:.2f}" y1="{yv:.2f}" x2="{lx1:.2f}" y2="{yv:.2f}" stroke="{p["grid"]}" stroke-opacity="0.45" stroke-width="1.0" />')
        svg.append(f'<line x1="{lx0:.2f}" y1="{ya:.2f}" x2="{lx1:.2f}" y2="{ya:.2f}" stroke="{p["grid"]}" stroke-opacity="0.45" stroke-width="1.0" />')
        svg.append(f'<line x1="{xa50:.2f}" y1="{ya:.2f}" x2="{xb50:.2f}" y2="{yv:.2f}" stroke="{p["strata_primary"]}" stroke-opacity="0.32" stroke-width="1.4" />')

        svg.append(f'<line x1="{xb50:.2f}" y1="{yv:.2f}" x2="{xb95:.2f}" y2="{yv:.2f}" stroke="{p["vanilla_neutral"]}" stroke-width="2.4" />')
        svg.append(f'<line x1="{xb95:.2f}" y1="{yv - 5.0:.2f}" x2="{xb95:.2f}" y2="{yv + 5.0:.2f}" stroke="{p["vanilla_neutral"]}" stroke-width="2.0" />')
        svg.append(marker_circle(xb50, yv, 4.8, p["ground"], p["vanilla_neutral"], 2.1))

        svg.append(f'<line x1="{xa50:.2f}" y1="{ya:.2f}" x2="{xa95:.2f}" y2="{ya:.2f}" stroke="{p["strata_primary"]}" stroke-width="2.8" />')
        svg.append(f'<line x1="{xa95:.2f}" y1="{ya - 5.0:.2f}" x2="{xa95:.2f}" y2="{ya + 5.0:.2f}" stroke="{p["strata_primary"]}" stroke-width="2.2" />')
        svg.append(marker_circle(xa50, ya, 5.2, p["strata_primary"], p["ground"], 1.6))

        is_chaos = sc["id"] == "chaos_110_burst_storm"
        svg.append(
            svg_text(
                lx1 + 12,
                cy - 8,
                badge,
                fill=p["strata_cobalt"] if is_chaos else p["strata_primary"],
                size=11.6,
                weight=700,
                family="JetBrains Mono",
                baseline="central",
            )
        )
        detail_s = f"{fmt_ms_human(a95)} vs {fmt_ms_human(b95)}" if is_chaos else f"{fmt_ms_human(a50)} vs {fmt_ms_human(b50)}"
        svg.append(
            svg_text(
                lx1 + 12,
                cy + 12,
                detail_s,
                fill=p["ink_secondary"],
                size=11.2,
                family="JetBrains Mono",
                baseline="central",
            )
        )

    # Vertical panel divider
    svg.append(f'<line x1="680" y1="6" x2="680" y2="466" stroke="{p["grid"]}" stroke-width="1.2" />')

    # ---- RIGHT PANEL TOP (698..1112, y=0..226): Burst-110 Stalls & Raw Overlap p95 (no ratio trap!) ----
    svg.append(
        svg_text(
            698,
            16,
            "Burst-110 stalls & raw overlap p95 (lower is better)",
            fill=p["ink_primary"],
            size=13.8,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    rx0, rx1 = 824.0, 998.0

    # Row 1: Stalls >2s (0..200)
    def sx_st(v: float) -> float:
        return rx0 + (v / 200.0) * (rx1 - rx0)

    svg.append(svg_text(698, 54, "Stalls > 2 s", fill=p["ink_primary"], size=11.8, weight=700, baseline="central"))
    svg.append(svg_text(698, 74, f"Jain {ch_j_a:.2f}/{ch_j_v:.2f}", fill=p["signal_vermilion"], size=11.2, family="JetBrains Mono", baseline="central"))
    for xv in [0, 50, 100, 150, 200]:
        xx = sx_st(xv)
        svg.append(f'<line x1="{xx:.2f}" y1="40" x2="{xx:.2f}" y2="88" stroke="{p["rule_strong"] if xv == 0 else p["grid"]}" stroke-width="{1.3 if xv == 0 else 1.0}" />')
        svg.append(svg_text(xx, 103, str(xv), fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="middle"))
    w_sv = sx_st(stalls_v) - rx0
    svg.append(f'<rect x="{rx0:.2f}" y="46" width="{w_sv:.2f}" height="15" rx="2" fill="{p["signal_vermilion"]}" fill-opacity="0.86" />')
    svg.append(svg_text(rx1 + 10, 53.5, f"{stalls_v} Vanilla", fill=p["signal_vermilion"], size=11.4, weight=700, family="JetBrains Mono", baseline="central"))
    svg.append(f'<line x1="{rx0 + 0.8:.2f}" y1="67" x2="{rx0 + 0.8:.2f}" y2="82" stroke="{p["strata_primary"]}" stroke-width="2.4" />')
    svg.append(svg_text(rx0 + 10, 74.5, f"{stalls_a} AGX (0 stalls)", fill=p["strata_primary"], size=11.4, weight=700, family="JetBrains Mono", baseline="central"))

    # Row 2: Raw Overlapping Short-Request p95 (0..10 s) + Isolated p50 baseline disclosure
    def sx_ov(sec: float) -> float:
        return rx0 + (sec / 10.0) * (rx1 - rx0)

    svg.append(svg_text(698, 140, "Overlap p95", fill=p["ink_primary"], size=11.8, weight=700, baseline="central"))
    svg.append(svg_text(698, 160, "raw short reqs", fill=p["ink_muted"], size=11.2, baseline="central"))
    for xv in [0, 2, 4, 6, 8, 10]:
        xx = sx_ov(xv)
        svg.append(f'<line x1="{xx:.2f}" y1="126" x2="{xx:.2f}" y2="174" stroke="{p["rule_strong"] if xv == 0 else p["grid"]}" stroke-width="{1.3 if xv == 0 else 1.0}" />')
        svg.append(svg_text(xx, 189, f"{xv}s", fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="middle"))
    w_ov = sx_ov(ov_v_s) - rx0
    w_oa = sx_ov(ov_a_s) - rx0
    svg.append(f'<rect x="{rx0:.2f}" y="132" width="{w_ov:.2f}" height="15" rx="2" fill="{p["vanilla_neutral"]}" fill-opacity="0.80" />')
    svg.append(svg_text(rx1 + 10, 139.5, f"{ov_v_s:.2f}s Van", fill=p["vanilla_neutral"], size=11.4, family="JetBrains Mono", baseline="central"))
    svg.append(f'<rect x="{rx0:.2f}" y="153" width="{w_oa:.2f}" height="15" rx="2" fill="{p["strata_primary"]}" />')
    svg.append(svg_text(rx1 + 10, 160.5, f"{ov_a_s:.2f}s ({ov_delta_pct:+.0f}%)".replace("-", "−"), fill=p["strata_primary"], size=11.4, weight=700, family="JetBrains Mono", baseline="central"))
    svg.append(
        svg_text(
            698,
            212,
            f"Iso short p50 baseline: AGX {iso_a_ms:,.0f} ms vs. Vanilla {iso_v_ms:,.0f} ms",
            fill=p["ink_secondary"],
            size=11.2,
            family="JetBrains Mono",
        )
    )

    # Horizontal divider on Right Panel
    svg.append(f'<line x1="698" y1="230" x2="1112" y2="230" stroke="{p["grid"]}" stroke-width="1.2" />')

    # ---- RIGHT PANEL BOTTOM (698..1112, y=244..472): Mixed P/D & Tail ITL p95 ----
    svg.append(
        svg_text(
            698,
            252,
            "Mixed P/D (n=64) & inter-token tail ITL p95",
            fill=p["ink_primary"],
            size=13.8,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_text(
            698,
            274,
            f"Mixed P/D (both FAIL†): {fmt_half_up(mpd_a, 0)} vs {fmt_half_up(mpd_v, 0)} tok/s ({mpd_mult:.2f}×) · TTFT −53%",
            fill=p["strata_primary"],
            size=11.2,
            weight=700,
            family="JetBrains Mono",
        )
    )

    # Horizontal paired ITL p95 bars (0..120 ms)
    ix0, ix1 = 804.0, 998.0
    iy0, istep = 308.0, 44.0
    itl_rows = [
        ("Chaos 110", ch_v["itl_ms"]["p95"], ch_a["itl_ms"]["p95"], p["ampere_ochre"]),
        ("Mixed P/D†", sc_v["pooled_interactive_itl_p95_ms"], sc_a["pooled_interactive_itl_p95_ms"], p["signal_vermilion"]),
        ("c=24 dec", dec["24"]["vanilla_itl_p95_ms"], dec["24"]["agx_itl_p95_ms"], p["strata_primary"]),
    ]
    iy_bot = iy0 + (len(itl_rows) - 1) * istep + 20.0

    def sx_itl(ms: float) -> float:
        return ix0 + (ms / 120.0) * (ix1 - ix0)

    for mv in [0, 30, 60, 90, 120]:
        xx = sx_itl(mv)
        svg.append(f'<line x1="{xx:.2f}" y1="{iy0 - 16:.2f}" x2="{xx:.2f}" y2="{iy_bot:.2f}" stroke="{p["rule_strong"] if mv == 0 else p["grid"]}" stroke-width="{1.3 if mv == 0 else 1.0}" />')
        svg.append(svg_text(xx, iy_bot + 18, f"{mv}ms" if mv in (0, 120) else str(mv), fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="middle"))
    svg.append(svg_text((ix0 + ix1) / 2.0, iy_bot + 40, "ITL p95 (ms, lower is better)", fill=p["ink_secondary"], size=11.4, anchor="middle"))

    for idx, (lbl, vv, av, col) in enumerate(itl_rows):
        cy = iy0 + idx * istep
        pct = (av - vv) / vv * 100.0
        svg.append(svg_text(ix0 - 10, cy, lbl, fill=p["ink_primary"], size=11.6, weight=700, anchor="end", baseline="central"))
        svg.append(f'<rect x="{ix0:.2f}" y="{cy - 12:.2f}" width="{max(2.0, sx_itl(vv) - ix0):.2f}" height="10" rx="1.6" fill="{p["vanilla_neutral"]}" fill-opacity="0.76" />')
        svg.append(f'<rect x="{ix0:.2f}" y="{cy + 2:.2f}" width="{max(2.0, sx_itl(av) - ix0):.2f}" height="11" rx="1.6" fill="{col}" />')
        pct_s = f"{pct:+.0f}%".replace("-", "−")
        svg.append(svg_text(ix1 + 10, cy - 7, f"{av:.1f} vs {vv:.1f}", fill=col, size=11.2, weight=700, family="JetBrains Mono", baseline="central"))
        svg.append(svg_text(ix1 + 10, cy + 10, f"({pct_s})", fill=col if pct > 0 else p["ink_secondary"], size=11.2, weight=700 if pct > 0 else 400, family="JetBrains Mono", baseline="central"))

    html_doc = build_plate_html(
        font_css=font_css,
        theme=theme,
        width=W,
        height=H,
        headline=headline,
        subtitle=subtitle,
        footer=footer,
        svg_body="".join(svg),
        svg_height=svg_h,
    )
    return html_doc, W, H, 2


# ===========================================================================
# FIGURE 3: Ampere Workstation 2x RTX 3090 (sm_86) Q4_K_S Triptych (1200 x 516)
# ===========================================================================
def render_fig3(
    font_css: str, theme: str, data: dict[str, Any]
) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 574
    svg_h = 358

    amp = data["dual_rig_q4ks"]["rigs"]["2x-rtx3090-sm86"]
    pf = amp["paired_cold_prefill"]
    warm = amp["warm_prefix_multiturn_32k"]
    oss3 = data["official_oss"]["rigs"]["2x-rtx3090-sm86"]["arms"]
    ap_a3 = oss3["agx_lora05_bmtp1"]["aiperf"]
    ap_a0 = oss3["agx_0l_bmtp1"]["aiperf"]
    ap_v3 = oss3["vanilla_0l"]["aiperf"]
    es_a3 = oss3["agx_lora05_bmtp1"]["evalscope"]
    es_a0 = oss3["agx_0l_bmtp1"]["evalscope"]
    es_v3 = oss3["vanilla_0l"]["evalscope"]
    es_sum_a3 = oss3["agx_lora05_bmtp1"]["evalscope_summary"]
    es_sum_a0 = oss3["agx_0l_bmtp1"]["evalscope_summary"]
    es_sum_v3 = oss3["vanilla_0l"]["evalscope_summary"]

    rungs = [("8K", 8192), ("16K", 16384), ("32K", 32768), ("64K", 65536), ("128K", 131072)]
    agx_pf = [(t, pf[k]["agx_wall_tps_p50"] / 1000.0) for k, t in rungs]
    van_pf = [(t, pf[k]["van_wall_tps_p50"] / 1000.0) for k, t in rungs]

    pk_agx = pf["128K"]["agx_wall_tps_p50"] / 1000.0
    pk_delta = pf["128K"]["delta_wall_p50_pct"]
    p64_agx = pf["64K"]["agx_wall_tps_p50"] / 1000.0
    p64_delta = pf["64K"]["delta_wall_p50_pct"]
    c12_agx = ap_a3["dec_128_512_c12"]["output_token_throughput"]
    c12_van = ap_v3["dec_128_512_c12"]["output_token_throughput"]
    c12_pct = (c12_agx / c12_van - 1.0) * 100.0
    c12_itl_a = ap_a3["dec_128_512_c12"]["itl_ms"]["p95"]
    c12_itl_v = ap_v3["dec_128_512_c12"]["itl_ms"]["p95"]
    c12_itl_pct = (c12_itl_a / c12_itl_v - 1.0) * 100.0
    pois_u_a = ap_a3["poisson_10rps"]["output_token_throughput_per_user"]
    pois_u_v = ap_v3["poisson_10rps"]["output_token_throughput_per_user"]
    vis_3090_ms = ap_a0["vis_1080p_c1"]["ttft_ms"]["p50"]

    headline = (
        f"2× RTX 3090 (sm_86): {fmt_half_up(pk_agx, 1)}K cold PF (+{fmt_half_up(pk_delta, 0)}%), "
        f"{fmt_int(c12_agx)} tok/s aiperf c=12 (+{c12_pct:.0f}%), & {es_sum_a0['macro_12_pct']:.1f}% evalscope"
    )
    subtitle = (
        "Standalone 2× RTX 3090 (48 GiB, WSL2, 285W/GPU) Q4_K_S + BF16 PLE: 0%-cache cold prefill (left), "
        "official NVIDIA aiperf decode (center), and official evalscope[bfcl,sandbox] 12-bench (right)."
    )
    footer = (
        f"Source: official_oss_eval_summary.json & dual_rig_showcase_summary.json (2026-12-30; 2×3090 WSL2, --ple-io ram, 0 Xids, max 44°C, VRAM Tj: N/A). "
        f"aiperf 128→512 c=12: AGX +LoRA {c12_agx:.1f} / 0-LoRA {ap_a0['dec_128_512_c12']['output_token_throughput']:.1f} vs Vanilla {c12_van:.1f} tok/s (ITL p95 {c12_itl_a:.1f} vs {c12_itl_v:.1f} ms, {c12_itl_pct:+.0f}%). "
        f"Disclosures: Vanilla 2×3090 bfcl_v4 timed out (APITimeoutError @ 1,690.5s; AGX 55.3%/54.6%) and lacked strata-vision (OCR/DocVQA/RWQA AGX-only); "
        f"common 8-bench evalscope: Vanilla {es_sum_v3['common_8_pct']:.2f}% vs AGX 0L {es_sum_a0['common_8_pct']:.2f}% / +LoRA {es_sum_a3['common_8_pct']:.2f}%."
    )

    svg: list[str] = [
        f"<defs>"
        f'<linearGradient id="f3Wash" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{p["ampere_ochre"]}" stop-opacity="0.14" />'
        f'<stop offset="100%" stop-color="{p["ampere_ochre"]}" stop-opacity="0.00" />'
        f"</linearGradient>"
        f"</defs>"
    ]

    # ---- COL 1: Cold Prefill Curve (0..374; plot 34..304) ----
    c1x0, c1x1 = 34.0, 304.0
    cy0, cy1 = 44.0, 286.0
    lmin, lmax = math.log2(8192.0), math.log2(131072.0)

    def sx1(tok: float) -> float:
        return (c1x0 + 10.0) + (math.log2(tok) - lmin) / (lmax - lmin) * (c1x1 - c1x0 - 16.0)

    def sy1(kv: float) -> float:
        return cy1 - (kv / 14.0) * (cy1 - cy0)

    svg.append(
        svg_text(
            0,
            18,
            "Cold prefill wall p50 (K tok/s)",
            fill=p["ink_primary"],
            size=14.6,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )

    for yv in [0, 2, 4, 6, 8, 10, 12, 14]:
        yy = sy1(yv)
        svg.append(
            f'<line x1="{c1x0:.2f}" y1="{yy:.2f}" x2="{c1x1 + 6:.2f}" y2="{yy:.2f}" stroke="{p["rule_strong"] if yv == 0 else p["grid"]}" stroke-width="{1.4 if yv == 0 else 1.0}" />'
        )
        svg.append(
            svg_text(
                c1x0 - 8,
                yy,
                str(yv),
                fill=p["ink_muted"],
                size=11.4,
                family="JetBrains Mono",
                anchor="end",
                baseline="central",
            )
        )

    for lbl, tok in rungs:
        xx = sx1(tok)
        svg.append(
            f'<line x1="{xx:.2f}" y1="{cy1:.2f}" x2="{xx:.2f}" y2="{cy1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />'
        )
        svg.append(
            svg_text(
                xx,
                cy1 + 19,
                lbl,
                fill=p["ink_muted"],
                size=11.2,
                family="JetBrains Mono",
                anchor="middle",
            )
        )
    svg.append(
        svg_text(
            (c1x0 + c1x1) / 2.0,
            cy1 + 40,
            "Prompt length (tokens, log2)",
            fill=p["ink_secondary"],
            size=11.8,
            anchor="middle",
        )
    )

    p_agx = [(sx1(t), sy1(v)) for t, v in agx_pf]
    p_van = [(sx1(t), sy1(v)) for t, v in van_pf]
    d_agx = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in p_agx)
    d_van = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in p_van)

    svg.append(
        f'<path d="{d_agx} L {p_agx[-1][0]:.2f} {cy1:.2f} L {p_agx[0][0]:.2f} {cy1:.2f} Z" fill="url(#f3Wash)" />'
    )
    svg.append(
        f'<path d="{d_van}" fill="none" stroke="{p["vanilla_neutral"]}" stroke-width="1.8" data-role="data-curve" />'
    )
    svg.append(
        f'<path d="{d_agx}" fill="none" stroke="{p["ampere_ochre"]}" stroke-width="2.8" data-role="data-curve" />'
    )

    for x, y in p_van:
        svg.append(marker_circle(x, y, 3.8, p["ground"], p["vanilla_neutral"], 1.7))
    for x, y in p_agx:
        svg.append(marker_triangle(x, y, 4.9, p["ampere_ochre"], p["ground"], 1.3))

    pk_x, pk_y = p_agx[3]
    svg.append(
        f'<line x1="{pk_x:.2f}" y1="{pk_y - 7:.2f}" x2="{pk_x:.2f}" y2="{pk_y - 16:.2f}" stroke="{p["ampere_ochre"]}" stroke-width="1.2" />'
    )
    svg.append(
        svg_text(
            pk_x,
            pk_y - 21,
            f"{p64_agx:.1f}K (+{p64_delta:.0f}%)",
            fill=p["ampere_ochre"],
            size=11.4,
            weight=700,
            family="JetBrains Mono",
            anchor="middle",
        )
    )
    svg.append(
        svg_text(
            p_agx[-1][0] + 8,
            p_agx[-1][1],
            f"{agx_pf[-1][1]:.1f}K AGX",
            fill=p["ampere_ochre"],
            size=11.2,
            weight=700,
            family="JetBrains Mono",
            baseline="central",
        )
    )
    svg.append(
        svg_text(
            p_van[-1][0] + 8,
            p_van[-1][1],
            f"{van_pf[-1][1]:.1f}K Vanilla",
            fill=p["vanilla_neutral"],
            size=10.6,
            family="JetBrains Mono",
            baseline="central",
        )
    )

    # ---- COL 2: Official aiperf Decode & Telemetry (x=392..730) ----
    c2_left = 392.0
    c2x0, c2x1 = 468.0, 616.0
    svg.append(
        svg_text(
            c2_left,
            18,
            "aiperf decode scaling (tok/s)",
            fill=p["ink_primary"],
            size=14.6,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_mixed_text(
            c2_left,
            37,
            [
                ("○ ", {"size": 11.4, "fill": p["vanilla_neutral"]}),
                ("Vanilla v0.2.42   ", {"size": 11.4, "fill": p["ink_muted"]}),
                ("▲ ", {"size": 11.4, "fill": p["ampere_ochre"]}),
                ("AGX +LoRA", {"size": 11.4, "weight": 700, "fill": p["ampere_ochre"]}),
            ],
        )
    )

    def sx_dec(v: float) -> float:
        return c2x0 + (v / 850.0) * (c2x1 - c2x0)

    def _ap_row(lbl: str, key: str) -> tuple[str, float, float, float, bool]:
        vv = ap_v3[key]["output_token_throughput"]
        av = ap_a3[key]["output_token_throughput"]
        dp = (av / vv - 1.0) * 100.0
        return (lbl, vv, av, dp, dp < 0)

    dec_rows = [
        _ap_row("c=12 (512)", "dec_128_512_c12"),
        _ap_row("c=8 (512)", "dec_128_512_c8"),
        _ap_row("c=4 (512)", "dec_128_512_c4"),
        _ap_row("c=12 (2K)", "dec_2k256_c12"),
        _ap_row("c=1 (512)", "dec_128_512_c1"),
    ]
    d_y0, d_step = 62.0, 26.0
    d_ybot = d_y0 + (len(dec_rows) - 1) * d_step + 14.0
    for dv in [0, 200, 400, 600, 800]:
        xx = sx_dec(dv)
        svg.append(
            f'<line x1="{xx:.2f}" y1="{d_y0 - 10:.2f}" x2="{xx:.2f}" y2="{d_ybot:.2f}" stroke="{p["rule_strong"] if dv == 0 else p["grid"]}" stroke-width="{1.3 if dv == 0 else 1.0}" />'
        )
        svg.append(
            svg_text(
                xx,
                d_ybot + 14,
                str(dv),
                fill=p["ink_muted"],
                size=11.2,
                family="JetBrains Mono",
                anchor="middle",
            )
        )

    for idx, (lbl, vv, av, dpct, is_neg) in enumerate(dec_rows):
        cy = d_y0 + idx * d_step
        xv, xa = sx_dec(vv), sx_dec(av)
        col = p["signal_vermilion"] if is_neg else p["ampere_ochre"]
        svg.append(
            svg_text(
                c2x0 - 8,
                cy,
                lbl,
                fill=p["ink_primary"],
                size=11.2,
                weight=700 if idx in (0, 2) else 400,
                anchor="end",
                baseline="central",
            )
        )
        svg.append(f'<line x1="{xv:.2f}" y1="{cy:.2f}" x2="{xa:.2f}" y2="{cy:.2f}" stroke="{col}" stroke-width="2.4" />')
        svg.append(marker_circle(xv, cy, 4.0, p["ground"], p["vanilla_neutral"], 1.7))
        svg.append(marker_triangle(xa, cy, 4.9, col, p["ground"], 1.2))
        sign_s = f"+{dpct:.0f}%" if dpct >= 0 else f"−{abs(dpct):.0f}%"
        svg.append(
            svg_mixed_text(
                c2x1 + 8,
                cy,
                [
                    (f"{av:.0f} ", {"family": "JetBrains Mono", "size": 11.4, "weight": 700, "fill": col}),
                    (f"({sign_s})", {"family": "JetBrains Mono", "size": 11.2, "fill": col if is_neg else p["ink_secondary"]}),
                ],
                baseline="central",
            )
        )

    # Compact Ampere aiperf & Thermal Telemetry Card below decode ladder
    e_box_y = 216.0
    svg.append(
        f'<rect x="{c2_left:.2f}" y="{e_box_y:.2f}" width="332" height="124" rx="3" fill="{p["surface"]}" stroke="{p["grid"]}" stroke-width="1.1" data-box-id="amp-stats" />'
    )
    svg.append(
        svg_text(
            c2_left + 12,
            e_box_y + 18,
            "AMPERE AIPERF LATENCY, VISION & THERMAL",
            fill=p["ink_muted"],
            size=11.2,
            weight=700,
            inside="amp-stats",
        )
    )
    svg.append(
        svg_text(
            c2_left + 12,
            e_box_y + 40,
            f"c=12 ITL p95: {c12_itl_a:.1f} vs {c12_itl_v:.1f} ms ({c12_itl_pct:+.0f}%)".replace("-", "−"),
            fill=p["ampere_ochre"],
            size=11.2,
            weight=700,
            family="JetBrains Mono",
            inside="amp-stats",
        )
    )
    svg.append(
        svg_text(
            c2_left + 12,
            e_box_y + 59,
            f"Poisson 1 req/s: {pois_u_a:.0f} vs {pois_u_v:.0f} tok/s/u",
            fill=p["ink_primary"],
            size=11.2,
            family="JetBrains Mono",
            inside="amp-stats",
        )
    )
    svg.append(
        svg_text(
            c2_left + 12,
            e_box_y + 78,
            f"1080p ViT c=1: {vis_3090_ms:.0f} ms (AGX-only)",
            fill=p["ink_secondary"],
            size=11.2,
            family="JetBrains Mono",
            inside="amp-stats",
        )
    )
    svg.append(
        svg_text(
            c2_left + 12,
            e_box_y + 97,
            f"Warm 32K TTFT: {fmt_half_up(warm['depth_4']['agx_ttft_p50_ms'], 0)} vs {fmt_half_up(warm['depth_4']['van_ttft_p50_ms'], 0)} ms (−23%)",
            fill=p["ink_secondary"],
            size=11.2,
            family="JetBrains Mono",
            inside="amp-stats",
        )
    )
    svg.append(
        svg_text(
            c2_left + 12,
            e_box_y + 115,
            f"Max {fmt_half_up(amp['max_core_temp_c'], 0)}°C · VRAM Tj: N/A (WSL2) · 0 Xids",
            fill=p["ink_muted"],
            size=11.2,
            family="JetBrains Mono",
            inside="amp-stats",
        )
    )

    # ---- COL 3: 2x3090 Official evalscope[bfcl,sandbox] 12-Benchmark Paired Chart (x=742..1112) ----
    c3_left = 742.0
    c3x0, c3x1 = 856.0, 1006.0
    svg.append(
        svg_text(
            c3_left,
            18,
            f"2×3090 evalscope (AGX {es_sum_a0['macro_12_pct']:.1f}% / +L {es_sum_a3['macro_12_pct']:.1f}%)",
            fill=p["ink_primary"],
            size=12.4,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_mixed_text(
            c3_left,
            37,
            [
                ("▲ ", {"size": 11.2, "fill": p["ampere_ochre"]}),
                ("AGX +LoRA   ", {"size": 11.2, "weight": 700, "fill": p["ampere_ochre"]}),
                ("○ ", {"size": 11.2, "fill": p["vanilla_neutral"]}),
                (f"Van (8c {es_sum_v3['common_8_pct']:.1f}%)", {"size": 11.2, "fill": p["ink_muted"]}),
            ],
        )
    )

    es_specs = [
        ("openai_mrcr", "MRCR 4-ndl"),
        ("math_500", "MATH-500"),
        ("docvqa", "DocVQA*"),
        ("live_code_bench", "LiveCodeB"),
        ("gpqa_diamond", "GPQA-D"),
        ("humaneval_plus", "HumanEval+"),
        ("real_world_qa", "RealWQA*"),
        ("mmlu_pro", "MMLU-Pro"),
        ("ocr_bench", "OCRBench*"),
        ("ifeval", "IFEval"),
        ("aime25", "AIME 2025"),
        ("bfcl_v4", "BFCL-v4*"),
    ]

    def sx_acc(pct: float) -> float:
        return c3x0 + (pct / 100.0) * (c3x1 - c3x0)

    y_acc0 = 56.0
    acc_step = 21.6
    y_acc_bot = y_acc0 + (len(es_specs) - 1) * acc_step + 11.0
    for av in [0, 25, 50, 75, 100]:
        xx = sx_acc(av)
        svg.append(
            f'<line x1="{xx:.2f}" y1="{y_acc0 - 9:.2f}" x2="{xx:.2f}" y2="{y_acc_bot:.2f}" stroke="{p["rule_strong"] if av == 0 else p["grid"]}" stroke-width="{1.3 if av == 0 else 1.0}" />'
        )
        svg.append(
            svg_text(
                xx,
                y_acc_bot + 16,
                f"{av}%",
                fill=p["ink_muted"],
                size=11.2,
                family="JetBrains Mono",
                anchor="middle",
            )
        )

    for idx, (dk, lbl) in enumerate(es_specs):
        cy = y_acc0 + idx * acc_step
        pct_a = float(es_a3[dk]["score_pct"])
        v_obj = es_v3.get(dk)
        has_v = bool(v_obj and v_obj.get("ok"))
        xa = sx_acc(pct_a)
        svg.append(
            svg_text(
                c3x0 - 8,
                cy,
                lbl,
                fill=p["ink_primary"],
                size=11.2,
                weight=700 if dk in ("bfcl_v4", "gpqa_diamond", "aime25") else 400,
                anchor="end",
                baseline="central",
            )
        )
        if has_v:
            pct_v = float(v_obj["score_pct"])
            xv = sx_acc(pct_v)
            dpp = pct_a - pct_v
            col = p["signal_vermilion"] if dpp < -1.5 else p["ampere_ochre"]
            svg.append(f'<line x1="{c3x0:.2f}" y1="{cy:.2f}" x2="{max(xa, xv):.2f}" y2="{cy:.2f}" stroke="{p["grid"]}" stroke-width="1.1" />')
            svg.append(f'<line x1="{xv:.2f}" y1="{cy:.2f}" x2="{xa:.2f}" y2="{cy:.2f}" stroke="{col}" stroke-width="2.2" />')
            svg.append(marker_circle(xv, cy, 3.8, p["ground"], p["vanilla_neutral"], 1.7))
            svg.append(marker_triangle(xa, cy, 4.4, col, p["ground"], 1.1))
            rtxt = f"{pct_a:.0f}/{pct_v:.0f}%"
        else:
            col = p["strata_cobalt"] if dk != "bfcl_v4" else p["ampere_ochre"]
            svg.append(f'<line x1="{c3x0:.2f}" y1="{cy:.2f}" x2="{xa:.2f}" y2="{cy:.2f}" stroke="{p["grid"]}" stroke-width="1.1" />')
            svg.append(marker_triangle(xa, cy, 4.4, col, p["ground"], 1.1))
            rtxt = f"{pct_a:.0f}% (TO)" if dk == "bfcl_v4" else f"{pct_a:.0f}% (AGX)"
        svg.append(
            svg_text(
                c3x1 + 8,
                cy,
                rtxt,
                fill=col if (not has_v or abs(pct_a - float(v_obj["score_pct"])) >= 3.0) else p["ink_secondary"],
                size=11.2,
                weight=700 if not has_v else 400,
                family="JetBrains Mono",
                baseline="central",
            )
        )

    html_doc = build_plate_html(
        font_css=font_css,
        theme=theme,
        width=W,
        height=H,
        headline=headline,
        subtitle=subtitle,
        footer=footer,
        svg_body="".join(svg),
        svg_height=svg_h,
        register_token="ampere_ochre",
    )
    return html_doc, W, H, 2


# ===========================================================================
# FIGURE 4: Official 4-Row Factorized Ablation & 12-Suite evalscope Parity (1200 x 696)
# ===========================================================================
def render_fig4(
    font_css: str, theme: str, data: dict[str, Any]
) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 696
    svg_h = 446

    oss4 = data["official_oss"]["rigs"]["4x-rtx4090-sm89"]["arms"]
    kl4 = data["official_oss"]["silicon_gates"]["kl_parity_4x4090"]

    r0_ap = oss4["R0_vanilla"]["aiperf"]
    r1_ap = oss4["R1_agx_0l_bmtp0"]["aiperf"]
    r2_ap = oss4["R2_agx_0l_bmtp1"]["aiperf"]
    r3_ap = oss4["R3_agx_lora05_bmtp1"]["aiperf"]

    r0_es = oss4["R0_vanilla"]["evalscope"]
    r2_es = oss4["R2_agx_0l_bmtp1"]["evalscope"]
    r3_es = oss4["R3_agx_lora05_bmtp1"]["evalscope"]

    m12_r0 = oss4["R0_vanilla"]["evalscope_summary"]["macro_12_pct"]
    m12_r2 = oss4["R2_agx_0l_bmtp1"]["evalscope_summary"]["macro_12_pct"]
    m12_r3 = oss4["R3_agx_lora05_bmtp1"]["evalscope_summary"]["macro_12_pct"]

    c24_r1_pct = (r1_ap["dec_128_512_c24"]["output_token_throughput"] / r0_ap["dec_128_512_c24"]["output_token_throughput"] - 1.0) * 100.0
    c4_r2_pct = (r2_ap["dec_128_512_c4"]["output_token_throughput"] / r0_ap["dec_128_512_c4"]["output_token_throughput"] - 1.0) * 100.0
    c24_r3_pct = (r3_ap["dec_128_512_c24"]["output_token_throughput"] / r0_ap["dec_128_512_c24"]["output_token_throughput"] - 1.0) * 100.0
    tpj_r3 = r3_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"]
    tpj_r0 = r0_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"]
    tpj_gain = (tpj_r3 / tpj_r0 - 1.0) * 100.0

    kl_mean_4090 = kl4["agx_0l_bmtp1_vs_vanilla_64056e7d7_c24"]["mean_kl"]
    kl_max_4090 = kl4["agx_0l_bmtp1_vs_vanilla_64056e7d7_c24"]["max_kl"]
    kl_top1_4090 = kl4["agx_0l_bmtp1_vs_vanilla_64056e7d7_c24"]["top1_match"]
    kl_n_4090 = kl4["agx_0l_bmtp1_vs_vanilla_64056e7d7_c24"]["prompts"]
    kl_mean_2x3090 = data["official_oss"]["silicon_gates"]["kl_parity_2x3090"]["agx_0l_bmtp1_vs_vanilla_64056e7d7_c12"]["mean_kl"]
    kl_max_2x3090 = data["official_oss"]["silicon_gates"]["kl_parity_2x3090"]["agx_0l_bmtp1_vs_vanilla_64056e7d7_c12"]["max_kl"]
    aime_r0_c = int(r0_es["aime25"]["num_correct"])
    aime_r2_c = int(r2_es["aime25"]["num_correct"])
    aime_r3_c = int(r3_es["aime25"]["num_correct"])
    aime_n = int(r0_es["aime25"]["num"])

    headline = (
        f"Official 4-row ablation: +{c24_r1_pct:.0f}% c=24 CUDA, +{c4_r2_pct:.0f}% c=4 MTP (KL=0), "
        f"& {m12_r3:.1f}% vs {m12_r0:.1f}% evalscope"
    )
    subtitle = (
        "NVIDIA aiperf==0.14.0 (--streaming --gpu-telemetry pynvml) & evalscope[bfcl,sandbox] (T=0.0, seed=42, </think> stripped) "
        "on 4× RTX 4090*: factorized speed & pynvml tok/J (left) and 12-benchmark paired deltas (right)."
    )
    footer = (
        f"KL=0.000000 internal (78/78 bmtp=1 vs 0 & 72/72 24-slot >2K M-RoPE); vs Vanilla v0.2.42 BF16/IMMA mean KL={kl_mean_4090:.2f} "
        f"(max {kl_max_4090:.2f}, {kl_top1_4090}/{kl_n_4090} top-1; 2×3090 mean {kl_mean_2x3090:.2f}, max {kl_max_2x3090:.2f}; "
        f"AIME25 R2=R0 {aime_r2_c}/{aime_n} tie, McNemar\u00a0p=1.0). "
        f"Source: official_oss_eval_summary.json (2026-12-30; *4×4090 BAR1-P2P, --ple-io anon, 0 Xids; R3 Pi-Agent-LoRA v5.0 :0.5; "
        f"OCRBench R2 79%, R3 81%; c=24 tok/J +{tpj_gain:.1f}%)."
    )
    teal_txt = "#0F766E" if theme == "light" else p["strata_cobalt"]

    svg: list[str] = []

    # ---- LEFT PANEL TOP (0..456, y=0..248): 4-Row Factorized aiperf Ablation ----
    svg.append(
        svg_text(
            0,
            16,
            "4-row factorized aiperf ablation (4×4090* · c=4 & c=24)",
            fill=p["ink_primary"],
            size=13.4,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_mixed_text(
            0,
            35,
            [
                ("■ ", {"size": 11.2, "fill": p["strata_primary"]}),
                ("c=24 Decode (tok/s, top)    ", {"size": 11.2, "weight": 700, "fill": p["strata_primary"]}),
                ("■ ", {"size": 11.2, "fill": p["strata_cobalt"]}),
                ("c=4 Decode (tok/s, bot)", {"size": 11.2, "weight": 700, "fill": teal_txt}),
            ],
        )
    )

    ab_rows = [
        ("R0 Vanilla 0-LoRA", r0_ap),
        ("R1 AGX 0L bmtp=0", r1_ap),
        ("R2 AGX 0L bmtp=1", r2_ap),
        ("R3 AGX +LoRA :0.5", r3_ap),
    ]
    bx0, bx1 = 148.0, 344.0
    by0, bstep = 64.0, 44.0
    by_bot = by0 + (len(ab_rows) - 1) * bstep + 18.0

    def sx_c24(val: float) -> float:
        return bx0 + (val / 2800.0) * (bx1 - bx0)

    def sx_c4(val: float) -> float:
        return bx0 + (val / 1000.0) * (bx1 - bx0)

    svg.append(f'<line x1="{bx0:.2f}" y1="{by0 - 16:.2f}" x2="{bx0:.2f}" y2="{by_bot:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.3" />')
    for frac in (0.25, 0.5, 0.75, 1.0):
        xx = bx0 + frac * (bx1 - bx0)
        svg.append(f'<line x1="{xx:.2f}" y1="{by0 - 16:.2f}" x2="{xx:.2f}" y2="{by_bot:.2f}" stroke="{p["grid"]}" stroke-width="1.0" />')

    for idx, (lbl, apd) in enumerate(ab_rows):
        cy = by0 + idx * bstep
        v24 = apd["dec_128_512_c24"]["output_token_throughput"]
        v4 = apd["dec_128_512_c4"]["output_token_throughput"]
        is_van = idx == 0
        c24_col = p["vanilla_neutral"] if is_van else p["strata_primary"]
        c4_col = p["vanilla_neutral"] if is_van else p["strata_cobalt"]
        c4_txt_col = p["vanilla_neutral"] if is_van else teal_txt
        svg.append(svg_text(bx0 - 10, cy, lbl, fill=p["ink_primary"] if not is_van else p["ink_muted"], size=11.2, weight=700 if not is_van else 400, anchor="end", baseline="central"))
        svg.append(f'<rect x="{bx0:.2f}" y="{cy - 12:.2f}" width="{max(2.0, sx_c24(v24) - bx0):.2f}" height="10.5" rx="1.6" fill="{c24_col}" fill-opacity="{0.74 if is_van else 0.92}" />')
        svg.append(f'<rect x="{bx0:.2f}" y="{cy + 1.5:.2f}" width="{max(2.0, sx_c4(v4) - bx0):.2f}" height="10.5" rx="1.6" fill="{c4_col}" fill-opacity="{0.56 if is_van else 0.92}" />')
        svg.append(svg_text(bx1 + 8, cy - 9.0, f"{fmt_int(v24)} c24", fill=c24_col, size=11.2, weight=700 if not is_van else 400, family="JetBrains Mono", baseline="central"))
        svg.append(svg_text(bx1 + 8, cy + 9.0, f"{fmt_int(v4)} c4", fill=c4_txt_col, size=11.2, weight=700 if not is_van else 400, family="JetBrains Mono", baseline="central"))

    svg.append(svg_text(bx0, by_bot + 16, "0", fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="middle"))
    svg.append(svg_text((bx0 + bx1) / 2.0, by_bot + 16, "1.4K/500", fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="middle"))
    svg.append(svg_text(bx1, by_bot + 16, "2.8K/1K", fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="end"))

    # ---- LEFT PANEL BOTTOM (0..456, y=262..438): Factorized Attribution Table Card ----
    c_y = 262.0
    svg.append(
        f'<rect x="0" y="{c_y:.2f}" width="458" height="176" rx="3" fill="{p["surface"]}" stroke="{p["grid"]}" stroke-width="1.1" data-box-id="ablation-card" />'
    )
    svg.append(
        svg_text(
            12,
            c_y + 20,
            "FACTORIZED SUMMARY (4×4090* · c=24 tok/J · KL: BMTP / MEAN)",
            fill=p["ink_muted"],
            size=11.2,
            weight=700,
            inside="ablation-card",
        )
    )
    svg.append(f'<line x1="12" y1="{c_y + 30:.2f}" x2="448" y2="{c_y + 30:.2f}" stroke="{p["grid"]}" stroke-width="1.0" />')
    svg.append(svg_text(12, c_y + 48, "Arm", fill=p["ink_muted"], size=11.2, weight=700, inside="ablation-card"))
    svg.append(svg_text(174, c_y + 48, "tok/J", fill=p["ink_muted"], size=11.2, weight=700, family="JetBrains Mono", anchor="end", inside="ablation-card"))
    svg.append(svg_text(234, c_y + 48, "Eval12", fill=p["ink_muted"], size=11.2, weight=700, family="JetBrains Mono", anchor="end", inside="ablation-card"))
    svg.append(svg_text(292, c_y + 48, "AIME25", fill=p["ink_muted"], size=11.2, weight=700, family="JetBrains Mono", anchor="end", inside="ablation-card"))
    svg.append(svg_text(352, c_y + 48, "BFCL4", fill=p["ink_muted"], size=11.2, weight=700, family="JetBrains Mono", anchor="end", inside="ablation-card"))
    svg.append(svg_text(448, c_y + 48, "MTP/R0 KL", fill=p["ink_muted"], size=11.2, weight=700, family="JetBrains Mono", anchor="end", inside="ablation-card"))

    kl_mean_short = f"{kl_mean_4090:.2f}".lstrip("0")
    card_rows = [
        ("R0 Vanilla 0-LoRA", fmt_half_up(r0_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"], 2), f"{m12_r0:.1f}%", f"{aime_r0_c}/{aime_n}", f"{r0_es['bfcl_v4']['score_pct']:.1f}%", "ref (base)", p["vanilla_neutral"]),
        ("R1 AGX 0L bmtp=0", fmt_half_up(r1_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"], 2), "eq R2", "eq R2", "eq R2", f"0.0 / {kl_mean_short}", teal_txt),
        ("R2 AGX 0L bmtp=1", fmt_half_up(r2_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"], 2), f"{m12_r2:.1f}%", f"{aime_r2_c}/{aime_n}", f"{r2_es['bfcl_v4']['score_pct']:.1f}%", f"0.0 / {kl_mean_short}", teal_txt),
        ("R3 AGX +LoRA :0.5", fmt_half_up(r3_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"], 2), f"{m12_r3:.1f}%", f"{aime_r3_c}/{aime_n}", f"{r3_es['bfcl_v4']['score_pct']:.1f}%", "+LoRA :0.5", p["strata_primary"]),
    ]
    for idx, (albl, tpjs, evs, ams, bfs, kls, col) in enumerate(card_rows):
        ry = c_y + 74 + idx * 26.0
        svg.append(svg_text(12, ry, albl, fill=col, size=11.2, weight=700, inside="ablation-card"))
        svg.append(svg_text(174, ry, tpjs, fill=col if idx == 3 else p["ink_primary"], size=11.2, weight=700 if idx == 3 else 400, family="JetBrains Mono", anchor="end", inside="ablation-card"))
        svg.append(svg_text(234, ry, evs, fill=col if idx == 3 else p["ink_primary"], size=11.2, weight=700 if idx == 3 else 400, family="JetBrains Mono", anchor="end", inside="ablation-card"))
        svg.append(svg_text(292, ry, ams, fill=teal_txt if idx == 2 else p["ink_primary"], size=11.2, weight=700 if idx == 2 else 400, family="JetBrains Mono", anchor="end", inside="ablation-card"))
        svg.append(svg_text(352, ry, bfs, fill=p["strata_primary"] if idx == 2 else p["ink_primary"], size=11.2, weight=700 if idx == 2 else 400, family="JetBrains Mono", anchor="end", inside="ablation-card"))
        svg.append(svg_text(448, ry, kls, fill=p["strata_primary"] if idx == 2 else p["ink_muted"], size=11.2, weight=700 if idx == 2 else 400, family="JetBrains Mono", anchor="end", inside="ablation-card"))

    # ---- RIGHT PANEL (478..1112): Official 12-Suite evalscope Paired Delta Chart (R2 & R3 vs R0) ----
    fx0, fx1 = 636.0, 922.0
    f_xmin, f_xmax = -10.0, 10.0

    def fsx(pp: float) -> float:
        return fx0 + (max(f_xmin, min(f_xmax, pp)) - f_xmin) / (f_xmax - f_xmin) * (fx1 - fx0)

    svg.append(
        svg_text(
            478,
            16,
            "Official evalscope 12-bench delta vs. R0 Vanilla (pp, R3 abs %)",
            fill=p["ink_primary"],
            size=13.4,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_mixed_text(
            478,
            35,
            [
                ("◆ ", {"size": 11.4, "fill": p["strata_cobalt"]}),
                ("R2 ≥0 (0-LoRA)  ", {"size": 11.2, "weight": 700, "fill": teal_txt}),
                ("◆ ", {"size": 11.4, "fill": p["ampere_ochre"]}),
                ("R2 <0  ", {"size": 11.2, "weight": 700, "fill": p["ampere_ochre"]}),
                ("● ", {"size": 11.4, "fill": p["strata_primary"]}),
                ("R3 >0 (+LoRA)  ", {"size": 11.2, "weight": 700, "fill": p["strata_primary"]}),
                ("● ", {"size": 11.4, "fill": p["vanilla_neutral"]}),
                ("R3 =0  ", {"size": 11.2, "weight": 700, "fill": p["vanilla_neutral"]}),
                ("● ", {"size": 11.4, "fill": p["signal_vermilion"]}),
                ("R3 <0 (LoRA)", {"size": 11.2, "weight": 700, "fill": p["signal_vermilion"]}),
            ],
        )
    )

    suite_specs = [
        ("live_code_bench", "LiveCodeBench (40)"),
        ("humaneval_plus", "HumanEval+ (164)"),
        ("gpqa_diamond", "GPQA-Diamond (50)"),
        ("real_world_qa", "RealWorldQA (50)"),
        ("bfcl_v4", "BFCL-v4 (141)"),
        ("ifeval", "IFEval strict (99)"),
        ("math_500", "MATH-500 (60)"),
        ("openai_mrcr", "OpenAI MRCR (16)"),
        ("ocr_bench", "OCRBench (100)"),
        ("docvqa", "DocVQA ANLS (50)"),
        ("mmlu_pro", "MMLU-Pro (98)"),
        ("aime25", "AIME 2025 (30)"),
    ]

    fy_top = 60.0
    frow_h = 28.4
    fy_bot = fy_top + (len(suite_specs) - 1) * frow_h + 14.0

    for xv in [-10, -5, 0, 5, 10]:
        xx = fsx(xv)
        is_zero = xv == 0
        svg.append(
            f'<line x1="{xx:.2f}" y1="{fy_top - 10:.2f}" x2="{xx:.2f}" y2="{fy_bot:.2f}" stroke="{p["rule_strong"] if is_zero else p["grid"]}" stroke-width="{1.6 if is_zero else 1.0}" />'
        )
        lbl_x = f"−{abs(xv)}" if xv < 0 else (f"+{xv}" if xv > 0 else "0")
        svg.append(
            svg_text(
                xx,
                fy_bot + 16,
                lbl_x,
                fill=p["ink_primary"] if is_zero else p["ink_muted"],
                size=11.2,
                weight=700 if is_zero else 400,
                family="JetBrains Mono",
                anchor="middle",
            )
        )
    svg.append(
        svg_text(
            (fx0 + fx1) / 2.0,
            fy_bot + 36,
            "Delta vs. R0 Vanilla v0.2.42 (percentage points · T=0.0, seed=42)",
            fill=p["ink_secondary"],
            size=11.2,
            anchor="middle",
        )
    )

    x0_line = fsx(0.0)
    for idx, (dk, rlabel) in enumerate(suite_specs):
        cy = fy_top + idx * frow_h
        s0 = float(r0_es[dk]["score_pct"])
        s2 = float(r2_es[dk]["score_pct"])
        s3 = float(r3_es[dk]["score_pct"])
        d2 = s2 - s0
        d3 = s3 - s0

        col2 = p["strata_cobalt"] if d2 >= -0.5 else p["ampere_ochre"]
        col2_txt = teal_txt if d2 >= -0.5 else p["ampere_ochre"]
        if d3 > 0.05:
            col3 = p["strata_primary"]
        elif d3 < -0.5:
            col3 = p["signal_vermilion"]
        else:
            col3 = p["vanilla_neutral"]

        if idx > 0:
            svg.append(
                f'<line x1="{fx0:.2f}" y1="{cy - frow_h / 2.0:.2f}" x2="{fx1:.2f}" y2="{cy - frow_h / 2.0:.2f}" stroke="{p["grid"]}" stroke-opacity="0.55" stroke-width="0.8" />'
            )
        svg.append(
            svg_text(
                fx0 - 10,
                cy,
                rlabel,
                fill=p["ink_primary"],
                size=11.2,
                weight=700 if (abs(d3) >= 2.0 or abs(d2) >= 3.0) else 400,
                anchor="end",
                baseline="central",
            )
        )

        y2 = cy - 4.8
        y3 = cy + 4.8
        x2 = fsx(d2)
        x3 = fsx(d3)
        svg.append(f'<line x1="{x0_line:.2f}" y1="{y2:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{col2}" stroke-width="2.2" />')
        svg.append(marker_diamond(x2, y2, 4.1, col2, p["ground"], 1.2))
        svg.append(f'<line x1="{x0_line:.2f}" y1="{y3:.2f}" x2="{x3:.2f}" y2="{y3:.2f}" stroke="{col3}" stroke-width="2.2" />')
        svg.append(marker_circle(x3, y3, 4.1, col3, p["ground"], 1.2))

        s3_txt = f"{fmt_half_up(s3, 1)}%"
        d3_s = f"+{fmt_half_up(d3, 1)}" if d3 > 0.05 else (f"−{fmt_half_up(abs(d3), 1)}" if d3 < -0.05 else "\u00a00.0")
        d2_s = f"+{fmt_half_up(d2, 1)}" if d2 > 0.05 else (f"−{fmt_half_up(abs(d2), 1)}" if d2 < -0.05 else "\u00a00.0")
        svg.append(
            svg_mixed_text(
                fx1 + 8,
                cy,
                [
                    ("R2 ", {"size": 11.2, "family": "JetBrains Mono", "fill": p["ink_muted"]}),
                    (d2_s, {"size": 11.2, "family": "JetBrains Mono", "weight": 700, "fill": col2_txt}),
                    (" · R3 ", {"size": 11.2, "family": "JetBrains Mono", "fill": p["ink_muted"]}),
                    (d3_s, {"size": 11.2, "family": "JetBrains Mono", "weight": 700, "fill": col3}),
                    (f" ({s3_txt})", {"size": 11.2, "family": "JetBrains Mono", "fill": p["ink_secondary"]}),
                ],
                baseline="central",
            )
        )

    html_doc = build_plate_html(
        font_css=font_css,
        theme=theme,
        width=W,
        height=H,
        headline=headline,
        subtitle=subtitle,
        footer=footer,
        svg_body="".join(svg),
        svg_height=svg_h,
    )
    return html_doc, W, H, 2


# ===========================================================================
# FIGURE 5: Live pynvml & NVML Energy Efficiency (1200 x 728)
# ===========================================================================
def render_fig5(
    font_css: str, theme: str, data: dict[str, Any]
) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 728
    svg_h = 500

    oss4 = data["official_oss"]["rigs"]["4x-rtx4090-sm89"]["arms"]
    r0_ap = oss4["R0_vanilla"]["aiperf"]
    r1_ap = oss4["R1_agx_0l_bmtp0"]["aiperf"]
    r2_ap = oss4["R2_agx_0l_bmtp1"]["aiperf"]
    r3_ap = oss4["R3_agx_lora05_bmtp1"]["aiperf"]

    dr = data["dual_rig_q4ks"]["rigs"]
    ada = dr["4x-rtx4090-sm89"]
    amp = dr["2x-rtx3090-sm86"]

    tpj_r0 = r0_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"]
    tpj_r1 = r1_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"]
    tpj_r2 = r2_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"]
    tpj_r3 = r3_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"]
    c24_gain = (tpj_r3 / tpj_r0 - 1.0) * 100.0
    amp_b12_gain = amp["paired_decode"]["c12_b128"]["delta_tok_per_j_pct"]

    headline = (
        f"Live pynvml energy: +{c24_gain:.1f}% aiperf decode tok/J on 4×4090* "
        f"and +{fmt_half_up(amp_b12_gain, 0)}% burst tok/J on 2×3090"
    )
    subtitle = (
        "NVIDIA aiperf --gpu-telemetry pynvml on 4× RTX 4090* (top) plus live NVML >=32K cold prefill "
        "and 2× RTX 3090 decode efficiency (bottom)."
    )
    footer = (
        f"Source: official_oss_eval_summary.json (aiperf==0.14.0 --gpu-telemetry pynvml) & dual_rig_showcase_summary.json (2026-12-30; *4×4090 BAR1-P2P). "
        f"4×4090* aiperf 128→512 c=24: R0 {tpj_r0:.3f} ({r0_ap['dec_128_512_c24']['nvidia_total_gpu_power_w']:.0f}W) → R1 {tpj_r1:.3f} ({r1_ap['dec_128_512_c24']['nvidia_total_gpu_power_w']:.0f}W) → "
        f"R2 {tpj_r2:.3f} ({r2_ap['dec_128_512_c24']['nvidia_total_gpu_power_w']:.0f}W) → R3 {tpj_r3:.3f} tok/J ({r3_ap['dec_128_512_c24']['nvidia_total_gpu_power_w']:.0f}W, +{c24_gain:.1f}%). "
        f"Sub-1s 8K/16K cold prefill omits NVML-lagged tok/J; 2×3090 c=1 parity ({amp['paired_decode']['c1']['agx_tok_per_j']:.3f} tok/J), VRAM Tj: N/A."
    )

    svg: list[str] = []

    # ---- TOP-LEFT (0..536, y=0..226): 4-Arm Factorized aiperf pynvml tok/J (c=24) ----
    svg.append(
        svg_text(
            0,
            16,
            "4×4090* aiperf c=24 pynvml efficiency (tok/J, higher is better)",
            fill=p["ink_primary"],
            size=13.2,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_text(
            0,
            35,
            "128→512 c=24: batched MTP trims power −13.5% vs bmtp=0 while lifting tok/J +10.7%",
            fill=p["ink_muted"],
            size=11.2,
        )
    )

    tlx0, tlx1 = 148.0, 376.0
    tl_y0, tl_step = 66.0, 35.0
    arm_rows = [
        ("R0 Vanilla 0L", tpj_r0, "ref", p["vanilla_neutral"]),
        ("R1 AGX bmtp=0", tpj_r1, f"+{(tpj_r1 / tpj_r0 - 1) * 100:.0f}%", p["strata_primary"]),
        ("R2 AGX bmtp=1", tpj_r2, f"+{(tpj_r2 / tpj_r0 - 1) * 100:.0f}%", p["strata_primary"]),
        ("R3 AGX +LoRA", tpj_r3, f"+{c24_gain:.0f}%", p["strata_cobalt"]),
    ]
    tl_ybot = tl_y0 + (len(arm_rows) - 1) * tl_step + 16.0

    def sx_t1(v: float) -> float:
        return tlx0 + (v / 2.6) * (tlx1 - tlx0)

    for xv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        xx = sx_t1(xv)
        svg.append(f'<line x1="{xx:.2f}" y1="{tl_y0 - 12:.2f}" x2="{xx:.2f}" y2="{tl_ybot:.2f}" stroke="{p["rule_strong"] if xv == 0 else p["grid"]}" stroke-width="{1.3 if xv == 0 else 1.0}" />')
        svg.append(svg_text(xx, tl_ybot + 16, f"{xv:.1f}", fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="middle"))

    for idx, (lbl, kv, tag, col) in enumerate(arm_rows):
        cy = tl_y0 + idx * tl_step
        svg.append(svg_text(tlx0 - 10, cy, lbl, fill=p["ink_primary"] if idx > 0 else p["ink_muted"], size=11.2, weight=700 if idx > 0 else 400, anchor="end", baseline="central"))
        svg.append(f'<rect x="{tlx0:.2f}" y="{cy - 8.5:.2f}" width="{max(2.0, sx_t1(kv) - tlx0):.2f}" height="17.0" rx="2.0" fill="{col}" fill-opacity="{0.76 if idx == 0 else 0.92}" />')
        svg.append(svg_text(tlx1 + 10, cy, f"{kv:.2f} tok/J ({tag})", fill=col, size=11.2, weight=700 if idx > 0 else 400, family="JetBrains Mono", baseline="central"))

    svg.append(f'<line x1="556" y1="6" x2="556" y2="234" stroke="{p["grid"]}" stroke-width="1.2" />')

    # ---- TOP-RIGHT (576..1112, y=0..226): Official aiperf Multi-Workload pynvml tok/J ----
    svg.append(
        svg_text(
            576,
            16,
            "4×4090* aiperf workload efficiency: R3 vs R0 (tok/J)",
            fill=p["ink_primary"],
            size=13.2,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_text(
            576,
            35,
            "Live pynvml across decode, Poisson open-loop, and 1080p vision · top R0, bot R3",
            fill=p["ink_muted"],
            size=11.2,
        )
    )

    trx0, trx1 = 696.0, 946.0
    tr_y0, tr_step = 66.0, 32.0
    ap_e_rows = [
        ("128→512 c24", r0_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"], r3_ap["dec_128_512_c24"]["nvidia_output_tokens_per_joule"]),
        ("128→512 c16", r0_ap["dec_128_512_c16"]["nvidia_output_tokens_per_joule"], r3_ap["dec_128_512_c16"]["nvidia_output_tokens_per_joule"]),
        ("2K→256 c24", r0_ap["dec_2k256_c24"]["nvidia_output_tokens_per_joule"], r3_ap["dec_2k256_c24"]["nvidia_output_tokens_per_joule"]),
        ("Poisson 2/s", r0_ap["poisson_20rps"]["nvidia_output_tokens_per_joule"], r3_ap["poisson_20rps"]["nvidia_output_tokens_per_joule"]),
        ("1080p ViT c4", r0_ap["vis_1080p_c4"]["nvidia_output_tokens_per_joule"], r3_ap["vis_1080p_c4"]["nvidia_output_tokens_per_joule"]),
    ]
    tr_ybot = tr_y0 + (len(ap_e_rows) - 1) * tr_step + 16.0

    def sx_ape(v: float) -> float:
        return trx0 + (v / 2.6) * (trx1 - trx0)

    for xv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        xx = sx_ape(xv)
        svg.append(f'<line x1="{xx:.2f}" y1="{tr_y0 - 12:.2f}" x2="{xx:.2f}" y2="{tr_ybot:.2f}" stroke="{p["rule_strong"] if xv == 0 else p["grid"]}" stroke-width="{1.3 if xv == 0 else 1.0}" />')
        svg.append(svg_text(xx, tr_ybot + 16, f"{xv:.1f}", fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="middle"))

    for idx, (lbl, vv, av) in enumerate(ap_e_rows):
        cy = tr_y0 + idx * tr_step
        pct = (av / vv - 1.0) * 100.0
        svg.append(svg_text(trx0 - 10, cy, lbl, fill=p["ink_primary"], size=11.2, weight=700, family="JetBrains Mono", anchor="end", baseline="central"))
        svg.append(f'<rect x="{trx0:.2f}" y="{cy - 9.0:.2f}" width="{max(2.0, sx_ape(vv) - trx0):.2f}" height="7.8" rx="1.4" fill="{p["vanilla_neutral"]}" fill-opacity="0.72" />')
        svg.append(f'<rect x="{trx0:.2f}" y="{cy + 1.0:.2f}" width="{max(2.0, sx_ape(av) - trx0):.2f}" height="8.8" rx="1.4" fill="{p["strata_primary"]}" />')
        svg.append(svg_text(trx1 + 10, cy, f"{av:.2f} vs {vv:.2f} (+{pct:.0f}%)", fill=p["strata_primary"], size=11.2, weight=700, family="JetBrains Mono", baseline="central"))

    # Horizontal divider
    svg.append(f'<line x1="0" y1="246" x2="1112" y2="246" stroke="{p["grid"]}" stroke-width="1.2" />')

    # ---- BOTTOM-LEFT (0..544): Cold Prefill >=32K Live NVML Efficiency (tok/J) ----
    svg.append(
        svg_text(
            0,
            268,
            "Cold prefill energy efficiency: >=32K bursts (tok/J)",
            fill=p["ink_primary"],
            size=13.4,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_mixed_text(
            0,
            288,
            [
                ("■ ", {"size": 11.2, "fill": p["strata_primary"]}),
                ("4090* AGX   ", {"size": 11.2, "weight": 700, "fill": p["strata_primary"]}),
                ("■ ", {"size": 11.2, "fill": p["ampere_ochre"]}),
                ("3090 AGX   ", {"size": 11.2, "weight": 700, "fill": p["ampere_ochre"]}),
                ("■ ", {"size": 11.2, "fill": p["vanilla_neutral"]}),
                ("Vanilla (top)", {"size": 11.2, "fill": p["ink_muted"]}),
            ],
        )
    )
    blx0, blx1 = 108.0, 368.0
    bl_y0, bl_step = 318.0, 31.0
    pf_e_rows = [
        ("4090* 131K", ada["paired_prefill"]["131072"]["vanilla_tok_per_j_med"], ada["paired_prefill"]["131072"]["agx_tok_per_j_med"], p["strata_primary"]),
        ("4090* 64K", ada["paired_prefill"]["65536"]["vanilla_tok_per_j_med"], ada["paired_prefill"]["65536"]["agx_tok_per_j_med"], p["strata_primary"]),
        ("4090* 32K", ada["paired_prefill"]["32768"]["vanilla_tok_per_j_med"], ada["paired_prefill"]["32768"]["agx_tok_per_j_med"], p["strata_primary"]),
        ("3090 128K", amp["paired_cold_prefill"]["128K"]["van_tok_per_j"], amp["paired_cold_prefill"]["128K"]["agx_tok_per_j"], p["ampere_ochre"]),
        ("3090 64K", amp["paired_cold_prefill"]["64K"]["van_tok_per_j"], amp["paired_cold_prefill"]["64K"]["agx_tok_per_j"], p["ampere_ochre"]),
    ]
    bl_ybot = bl_y0 + (len(pf_e_rows) - 1) * bl_step + 16.0

    def sx_pfe(v: float) -> float:
        return blx0 + (v / 48.0) * (blx1 - blx0)

    for xv in [0, 12, 24, 36, 48]:
        xx = sx_pfe(xv)
        svg.append(f'<line x1="{xx:.2f}" y1="{bl_y0 - 12:.2f}" x2="{xx:.2f}" y2="{bl_ybot:.2f}" stroke="{p["rule_strong"] if xv == 0 else p["grid"]}" stroke-width="{1.3 if xv == 0 else 1.0}" />')
        svg.append(svg_text(xx, bl_ybot + 16, str(xv), fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="middle"))

    for idx, (lbl, vv, av, col) in enumerate(pf_e_rows):
        cy = bl_y0 + idx * bl_step
        pct = (av / vv - 1.0) * 100.0
        svg.append(svg_text(blx0 - 10, cy, lbl, fill=p["ink_primary"], size=11.2, weight=700, family="JetBrains Mono", anchor="end", baseline="central"))
        svg.append(f'<rect x="{blx0:.2f}" y="{cy - 9.0:.2f}" width="{max(2.0, sx_pfe(vv) - blx0):.2f}" height="7.8" rx="1.4" fill="{p["vanilla_neutral"]}" fill-opacity="0.72" />')
        svg.append(f'<rect x="{blx0:.2f}" y="{cy + 1.0:.2f}" width="{max(2.0, sx_pfe(av) - blx0):.2f}" height="8.8" rx="1.4" fill="{col}" />')
        svg.append(svg_text(blx1 + 10, cy, f"{av:.1f} vs {vv:.1f} (+{pct:.0f}%)", fill=col, size=11.2, weight=700, family="JetBrains Mono", baseline="central"))

    svg.append(f'<line x1="556" y1="258" x2="556" y2="492" stroke="{p["grid"]}" stroke-width="1.2" />')

    # ---- BOTTOM-RIGHT (576..1112): 2x RTX 3090 Decode tok/J ----
    svg.append(
        svg_text(
            576,
            268,
            "2× RTX 3090 live NVML decode efficiency (tok/J)",
            fill=p["ink_primary"],
            size=13.4,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_mixed_text(
            576,
            288,
            [
                ("■ ", {"size": 11.2, "fill": p["ampere_ochre"]}),
                ("Ampere AGX (bottom bar)   ", {"size": 11.2, "weight": 700, "fill": p["ampere_ochre"]}),
                ("■ ", {"size": 11.2, "fill": p["vanilla_neutral"]}),
                ("Vanilla v0.2.42 (top bar)", {"size": 11.2, "fill": p["ink_muted"]}),
            ],
        )
    )
    brx0, brx1 = 684.0, 944.0
    br_y0, br_step = 318.0, 31.0
    amp_e_rows = [
        ("c=12 burst", amp["paired_decode"]["c12_b128"]["van_tok_per_j"], amp["paired_decode"]["c12_b128"]["agx_tok_per_j"]),
        ("c=8 burst", amp["paired_decode"]["c8_b128"]["van_tok_per_j"], amp["paired_decode"]["c8_b128"]["agx_tok_per_j"]),
        ("c=12 sust", amp["paired_decode"]["s12_mt512"]["van_tok_per_j"], amp["paired_decode"]["s12_mt512"]["agx_tok_per_j"]),
        ("c=4 burst", amp["paired_decode"]["c4_b128"]["van_tok_per_j"], amp["paired_decode"]["c4_b128"]["agx_tok_per_j"]),
        ("c=1†", amp["paired_decode"]["c1"]["van_tok_per_j"], amp["paired_decode"]["c1"]["agx_tok_per_j"]),
    ]
    br_ybot = br_y0 + (len(amp_e_rows) - 1) * br_step + 16.0

    def sx_e3(v: float) -> float:
        return brx0 + (v / 2.5) * (brx1 - brx0)

    for xv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        xx = sx_e3(xv)
        svg.append(f'<line x1="{xx:.2f}" y1="{br_y0 - 12:.2f}" x2="{xx:.2f}" y2="{br_ybot:.2f}" stroke="{p["rule_strong"] if xv == 0 else p["grid"]}" stroke-width="{1.3 if xv == 0 else 1.0}" />')
        svg.append(svg_text(xx, br_ybot + 16, f"{xv:.1f}", fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="middle"))

    for idx, (lbl, vv, av) in enumerate(amp_e_rows):
        cy = br_y0 + idx * br_step
        pct = (av / vv - 1.0) * 100.0
        is_neg = pct < 0
        col = p["signal_vermilion"] if is_neg else p["ampere_ochre"]
        svg.append(svg_text(brx0 - 10, cy, lbl, fill=p["ink_primary"], size=11.2, weight=700, family="JetBrains Mono", anchor="end", baseline="central"))
        svg.append(f'<rect x="{brx0:.2f}" y="{cy - 9.0:.2f}" width="{sx_e3(vv) - brx0:.2f}" height="7.8" rx="1.4" fill="{p["vanilla_neutral"]}" fill-opacity="0.72" />')
        svg.append(f'<rect x="{brx0:.2f}" y="{cy + 1.0:.2f}" width="{sx_e3(av) - brx0:.2f}" height="8.8" rx="1.4" fill="{col}" />')
        sign_s = f"+{fmt_half_up(pct, 0)}%" if pct >= 0 else f"−{fmt_half_up(abs(pct), 0)}%"
        svg.append(svg_text(brx1 + 10, cy, f"{av:.2f} vs {vv:.2f} ({sign_s})", fill=col, size=11.2, weight=700, family="JetBrains Mono", baseline="central"))

    html_doc = build_plate_html(
        font_css=font_css,
        theme=theme,
        width=W,
        height=H,
        headline=headline,
        subtitle=subtitle,
        footer=footer,
        svg_body="".join(svg),
        svg_height=svg_h,
    )
    return html_doc, W, H, 2


# ===========================================================================
# FIGURE 6: Live Multi-Turn Docker Agent Trajectories (TB 2.0 Q4_K_S) (1200 x 540)
# ===========================================================================
def render_fig6(
    font_css: str, theme: str, data: dict[str, Any]
) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 558
    svg_h = 374

    tb = data["tb2_q4ks"]
    agg = tb["aggregate_agent_stats"]
    raw_tasks = tb["tasks"]

    parsed: list[dict[str, Any]] = []
    for t in raw_tasks:
        t0 = datetime.fromisoformat(t["started_at"].replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(t["finished_at"].replace("Z", "+00:00"))
        wall_m = max(0.1, (t1 - t0).total_seconds() / 60.0)
        rew = t.get("reward")
        passed = (rew is not None) and (rew >= 1.0)
        unscored = rew is None
        in_tok = int(t["n_input_tokens"])
        c_tok = int(t["n_cache_tokens"])
        out_tok = int(t["n_output_tokens"])
        hit_pct = (c_tok / in_tok * 100.0) if in_tok > 0 else 0.0
        parsed.append(
            {
                "name": t["task"],
                "passed": passed,
                "unscored": unscored,
                "timeout": t.get("exception") == "AgentTimeoutError",
                "wall_m": wall_m,
                "in_tok": in_tok,
                "c_tok": c_tok,
                "out_tok": out_tok,
                "hit_pct": hit_pct,
            }
        )

    solved = [x for x in parsed if x["passed"]]
    failed = [x for x in parsed if not x["passed"]]
    unscored_tasks = [x for x in parsed if x["unscored"]]
    s_out_med = statistics.median(x["out_tok"] for x in solved)
    f_out_med = statistics.median(x["out_tok"] for x in failed)
    s_wall_med = statistics.median(x["wall_m"] for x in solved)
    f_wall_med = statistics.median(x["wall_m"] for x in failed)
    burn_ratio = f_out_med / s_out_med
    agg_hit_pct = agg["kv_cache_hit_ratio"] * 100.0
    min_in_tok = min(x["in_tok"] for x in parsed)
    max_in_tok = max(x["in_tok"] for x in parsed)

    n_pass_clean = sum(1 for x in solved if not x["timeout"])
    n_pass_to = sum(1 for x in solved if x["timeout"])
    n_fail_to_scored = sum(1 for x in failed if x["timeout"] and not x["unscored"])
    n_fail_to_unscored = len(unscored_tasks)
    n_fail_wrong = sum(1 for x in failed if not x["timeout"] and not x["unscored"])
    n_to_tot = n_fail_to_scored + n_fail_to_unscored + n_pass_to
    pass_to_names = ", ".join(x["name"] for x in solved if x["timeout"]) or "none"
    unscored_names = ", ".join(x["name"] for x in unscored_tasks) or "none"
    scored_n = int(tb.get("scored_tasks", tb["completed_tasks"] - n_fail_to_unscored))
    scored_pct = float(tb.get("pass_rate_scored_only_pct", tb["passed"] / max(1, scored_n) * 100.0))

    headline = (
        f"Qwen4-35B Q4_K_S solves {tb['passed']}/{tb['completed_tasks']} Terminal-Bench 2.0 tasks "
        f"({tb['passed']}/{scored_n} scored) at {fmt_half_up(agg_hit_pct, 1)}% KV cache hit"
    )
    subtitle = (
        f"Standalone ukisai/Swift-Qwen4-35B-A3B Q4_K_S + BF16 PLE Harbor TB 2.0 on 4× RTX 4090* (A..F 30/89, c={tb['concurrency']}, {agg['n_episodes']} ep): "
        f"solved runs finish in {fmt_half_up(s_out_med / 1000, 1)}K out / {fmt_half_up(s_wall_med, 1)}m median vs. {fmt_half_up(f_out_med / 1000, 1)}K / {fmt_half_up(f_wall_med, 1)}m non-passing."
    )
    footer = (
        f"Source: 4× RTX 4090* Q4_K_S Harbor Terminal-Bench 2.0 (2026-12-30, commit 0c68f9dc7, n={tb['completed_tasks']}, {tb['wall_s']:,}s cap, rc={tb['harbor_rc']}; *BAR1-P2P, >=64G RAM). "
        f"All-task {tb['passed']}/{tb['completed_tasks']} ({fmt_half_up(tb['pass_rate_pct'], 1)}%) vs. scored-only {tb['passed']}/{scored_n} ({fmt_half_up(scored_pct, 1)}%; {unscored_names} reward=null unscored timeout). "
        f"Tokens: {agg['n_input_tokens'] / 1e6:.2f}M in ({agg['n_cache_tokens'] / 1e6:.2f}M cached = {agg_hit_pct:.2f}%), {agg['n_output_tokens'] / 1e6:.2f}M out. "
        f"Area encodes input ({fmt_k(min_in_tok, 0)}–{max_in_tok / 1e6:.2f}M); {n_to_tot} timeouts ({n_fail_to_scored} scored fail, {n_fail_to_unscored} unscored, {n_pass_to} pass: {pass_to_names})."
    )

    svg: list[str] = []

    # ---- LEFT PANEL: 30-Task Bubble Log-Scatter (0..646; plot 50..628) ----
    lx0, lx1 = 50.0, 628.0
    py0, py1 = 42.0, 316.0
    lmin, lmax = math.log10(1800.0), math.log10(180000.0)
    ymax = 46.0

    def sx(tok: float) -> float:
        return lx0 + (math.log10(max(1800.0, tok)) - lmin) / (lmax - lmin) * (lx1 - lx0)

    def sy(mins: float) -> float:
        return py1 - (min(ymax, mins) / ymax) * (py1 - py0)

    svg.append(
        svg_text(
            0,
            18,
            "30 Docker trajectories (Qwen4-35B Q4_K_S, c=6)",
            fill=p["ink_primary"],
            size=14.8,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )

    for mv in [0, 10, 20, 30, 40]:
        yy = sy(mv)
        svg.append(
            f'<line x1="{lx0:.2f}" y1="{yy:.2f}" x2="{lx1:.2f}" y2="{yy:.2f}" stroke="{p["rule_strong"] if mv == 0 else p["grid"]}" stroke-width="{1.5 if mv == 0 else 1.0}" />'
        )
        svg.append(
            svg_text(
                lx0 - 10,
                yy,
                f"{mv}m",
                fill=p["ink_muted"],
                size=11.4,
                family="JetBrains Mono",
                anchor="end",
                baseline="central",
            )
        )

    for tv, tlbl in [(2000, "2K"), (5000, "5K"), (10000, "10K"), (25000, "25K"), (50000, "50K"), (100000, "100K")]:
        xx = sx(tv)
        svg.append(f'<line x1="{xx:.2f}" y1="{py0:.2f}" x2="{xx:.2f}" y2="{py1:.2f}" stroke="{p["grid"]}" stroke-opacity="0.55" stroke-width="0.9" />')
        svg.append(f'<line x1="{xx:.2f}" y1="{py1:.2f}" x2="{xx:.2f}" y2="{py1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
        svg.append(svg_text(xx, py1 + 20, tlbl, fill=p["ink_muted"], size=11.4, family="JetBrains Mono", anchor="middle"))
    svg.append(
        svg_text(
            (lx0 + lx1) / 2.0,
            py1 + 42,
            "Total output tokens per task (log10)",
            fill=p["ink_secondary"],
            size=12.2,
            anchor="middle",
        )
    )

    xm_s, ym_s = sx(s_out_med), sy(s_wall_med)
    xm_f, ym_f = sx(f_out_med), sy(f_wall_med)
    svg.append(f'<line x1="{xm_s:.2f}" y1="{py0:.2f}" x2="{xm_s:.2f}" y2="{py1:.2f}" stroke="{p["strata_primary"]}" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="3 3" data-role="ref-line" />')
    svg.append(f'<line x1="{lx0:.2f}" y1="{ym_s:.2f}" x2="{lx1:.2f}" y2="{ym_s:.2f}" stroke="{p["strata_primary"]}" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="3 3" data-role="ref-line" />')
    svg.append(f'<line x1="{xm_f:.2f}" y1="{py0:.2f}" x2="{xm_f:.2f}" y2="{py1:.2f}" stroke="{p["signal_vermilion"]}" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="3 3" data-role="ref-line" />')
    svg.append(f'<line x1="{lx0:.2f}" y1="{ym_f:.2f}" x2="{lx1:.2f}" y2="{ym_f:.2f}" stroke="{p["signal_vermilion"]}" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="3 3" data-role="ref-line" />')

    # Bubble area strictly proportional to total input tokens (2.0px min visibility floor for 15K)
    def rad_in(in_tok: int) -> float:
        return max(2.0, math.sqrt(in_tok / float(max_in_tok)) * 14.2)

    # Draw solved bubbles first (largest->smallest), then failed/unscored on top with ground halo
    # to de-occlude cobol-modernization (pass) vs. adaptive-rejection-sampler (fail) sitting 1.9px apart!
    for x in sorted(solved, key=lambda d: d["in_tok"], reverse=True):
        cx, cy = sx(x["out_tok"]), sy(x["wall_m"])
        r = rad_in(x["in_tok"])
        svg.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r + 0.9:.2f}" fill="none" stroke="{p["ground"]}" stroke-width="1.2" />')
        svg.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{rgba(p["strata_primary"], 0.42)}" stroke="{p["strata_primary"]}" stroke-width="1.5" />')

    for x in sorted(failed, key=lambda d: d["in_tok"], reverse=True):
        cx, cy = sx(x["out_tok"]), sy(x["wall_m"])
        r = rad_in(x["in_tok"])
        col_f = p["ampere_ochre"] if x["unscored"] else p["signal_vermilion"]
        # Slight visual separation + ground halo for the coincident adaptive-rejection-sampler / cobol pair
        # Offset up-left into open whitespace (clear of circuit-fibsqrt at 85K/17.5m) with leader to true (cx, cy)
        draw_cx, draw_cy = cx, cy
        if x["name"] == "adaptive-rejection-sampler":
            draw_cx = cx - 14.0
            draw_cy = cy - 16.0
            svg.append(f'<line x1="{cx:.2f}" y1="{cy:.2f}" x2="{draw_cx:.2f}" y2="{draw_cy:.2f}" stroke="{col_f}" stroke-width="1.3" />')
        svg.append(f'<circle cx="{draw_cx:.2f}" cy="{draw_cy:.2f}" r="{r + 1.2:.2f}" fill="none" stroke="{p["ground"]}" stroke-width="2.2" />')
        svg.append(f'<circle cx="{draw_cx:.2f}" cy="{draw_cy:.2f}" r="{r:.2f}" fill="{rgba(col_f, 0.22)}" stroke="{col_f}" stroke-width="1.6" />')
        cr = max(3.2, min(5.0, r * 0.50))
        svg.append(marker_cross(draw_cx, draw_cy, cr, p["ground"], 3.6))
        svg.append(marker_cross(draw_cx, draw_cy, cr, col_f, 2.0))

    # Crisp annotation for the coincident cobol-modernization / adaptive-rejection-sampler pair
    co_pair = next((x for x in solved if x["name"] == "cobol-modernization"), None)
    if co_pair is not None:
        pcx, pcy = sx(co_pair["out_tok"]), sy(co_pair["wall_m"])
        svg.append(f'<line x1="{pcx - 19:.2f}" y1="{pcy - 22:.2f}" x2="{pcx - 42:.2f}" y2="{pcy - 44:.2f}" stroke="{p["ink_muted"]}" stroke-width="1.0" />')
        svg.append(
            svg_text(
                pcx - 44,
                pcy - 48,
                "cobol (pass) + adaptive-rej (fail)",
                fill=p["ink_secondary"],
                size=9.5,
                family="JetBrains Mono",
                anchor="end",
                halo_bg=p["ground"],
            )
        )

    svg.append(
        svg_text(
            lx0 + 8,
            ym_s - 8,
            f"Solved med: {fmt_half_up(s_out_med / 1000, 1)}K · {fmt_half_up(s_wall_med, 1)}m",
            fill=p["strata_primary"],
            size=10.8,
            weight=700,
            family="JetBrains Mono",
            halo_bg=p["ground"],
        )
    )
    svg.append(
        svg_text(
            lx0 + 8,
            ym_f - 8,
            f"Non-pass med: {fmt_half_up(f_out_med / 1000, 1)}K · {fmt_half_up(f_wall_med, 1)}m",
            fill=p["signal_vermilion"],
            size=10.8,
            weight=700,
            family="JetBrains Mono",
            halo_bg=p["ground"],
        )
    )

    # Key in clean top-left pocket
    kx = lx0 + 10
    svg.append(
        svg_mixed_text(
            kx,
            py0 + 16,
            [
                ("● ", {"size": 12, "fill": p["strata_primary"]}),
                (f"Solved ({len(solved)})  ", {"size": 11.2, "weight": 700, "fill": p["strata_primary"]}),
                ("× ", {"size": 12.6, "weight": 700, "fill": p["signal_vermilion"]}),
                (f"Failed ({len(failed) - len(unscored_tasks)})  ", {"size": 11.2, "weight": 700, "fill": p["signal_vermilion"]}),
                ("× ", {"size": 12.6, "weight": 700, "fill": p["ampere_ochre"]}),
                (f"Unscored ({len(unscored_tasks)})", {"size": 11.0, "weight": 700, "fill": p["ampere_ochre"]}),
            ],
        )
    )
    by_ref = py0 + 44
    svg.append(svg_text(kx, by_ref, "Input:", fill=p["ink_muted"], size=11.2, baseline="central"))
    cur_x = kx + 46
    for tok_v, tlbl in [(100_000, "100K"), (500_000, "500K"), (2_000_000, "2M")]:
        rr = rad_in(tok_v)
        svg.append(f'<circle cx="{cur_x + rr:.2f}" cy="{by_ref:.2f}" r="{rr:.2f}" fill="none" stroke="{p["ink_muted"]}" stroke-width="1.2" />')
        svg.append(svg_text(cur_x + 2 * rr + 5, by_ref, tlbl, fill=p["ink_muted"], size=11.2, family="JetBrains Mono", baseline="central"))
        cur_x += 2 * rr + 44

    # ---- RIGHT PANEL: Prefix Cache Reuse & Outcome Breakdown (660..1112) ----
    rx_left = 660.0
    bx0, bx1 = 804.0, 1002.0
    bar_w = bx1 - bx0

    svg.append(
        svg_text(
            rx_left,
            18,
            "KV prefix cache hit rate by workload depth",
            fill=p["ink_primary"],
            size=14.6,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )

    # Bucket tasks by input token volume dynamically (never hardcode counts!)
    grp_gt1m = [x for x in parsed if x["in_tok"] >= 1_000_000]
    grp_mid = [x for x in parsed if 200_000 <= x["in_tok"] < 1_000_000]
    grp_lt200k = [x for x in parsed if x["in_tok"] < 200_000]
    buckets = [
        (f"All {len(parsed)} tasks", parsed, p["strata_primary"]),
        (f"> 1M input (n={len(grp_gt1m)})", grp_gt1m, p["strata_cobalt"]),
        (f"200K–1M (n={len(grp_mid)})", grp_mid, p["strata_cobalt"]),
        (f"< 200K (n={len(grp_lt200k)})", grp_lt200k, p["ampere_ochre"]),
        (f"Solved (n={len(solved)})", solved, p["strata_primary"]),
        (f"Non-pass (n={len(failed)})", failed, p["signal_vermilion"]),
    ]

    by0 = 54.0
    brow_h = 31.0
    bar_h = 14.5
    by_bot = by0 + (len(buckets) - 1) * brow_h + 16.0

    for pv in [0, 50, 100]:
        xx = bx0 + (pv / 100.0) * bar_w
        svg.append(f'<line x1="{xx:.2f}" y1="{by0 - 11:.2f}" x2="{xx:.2f}" y2="{by_bot:.2f}" stroke="{p["rule_strong"] if pv == 0 else p["grid"]}" stroke-width="{1.3 if pv == 0 else 1.0}" />')
        svg.append(svg_text(xx, by_bot + 14, f"{pv}%", fill=p["ink_muted"], size=10.8, family="JetBrains Mono", anchor="middle"))

    for idx, (lbl, grp, col) in enumerate(buckets):
        cy = by0 + idx * brow_h
        tot_i = sum(x["in_tok"] for x in grp)
        tot_c = sum(x["c_tok"] for x in grp)
        pct = (tot_c / tot_i * 100.0) if tot_i > 0 else 0.0
        w_c = (pct / 100.0) * bar_w
        w_f = bar_w - w_c
        svg.append(
            svg_text(
                bx0 - 10,
                cy,
                lbl,
                fill=p["ink_primary"] if idx == 0 else p["ink_secondary"],
                size=11.4,
                weight=700 if idx in (0, 4) else 400,
                anchor="end",
                baseline="central",
            )
        )
        svg.append(f'<rect x="{bx0:.2f}" y="{cy - bar_h / 2:.2f}" width="{w_c:.2f}" height="{bar_h:.2f}" rx="1.5" fill="{col}" fill-opacity="{0.92 if idx in (0, 4) else 0.78}" />')
        svg.append(f'<rect x="{bx0 + w_c:.2f}" y="{cy - bar_h / 2:.2f}" width="{w_f:.2f}" height="{bar_h:.2f}" fill="{p["surface"]}" stroke="{p["rule_strong"]}" stroke-width="0.9" />')
        svg.append(
            svg_text(
                bx1 + 10,
                cy,
                f"{pct:.1f}% ({tot_i / 1e6:.1f}M)",
                fill=col if idx in (0, 4, 5) else p["ink_secondary"],
                size=10.8,
                weight=700 if idx == 0 else 400,
                family="JetBrains Mono",
                baseline="central",
            )
        )

    # Outcome & median summary below divider (strictly inside x <= 1112!)
    y_sum = by_bot + 28
    svg.append(f'<line x1="{rx_left:.2f}" y1="{y_sum:.2f}" x2="1112" y2="{y_sum:.2f}" stroke="{p["grid"]}" stroke-width="1.0" />')
    svg.append(
        svg_mixed_text(
            rx_left,
            y_sum + 21,
            [
                ("Outcomes: ", {"size": 10.6, "weight": 700, "fill": p["ink_primary"]}),
                (f"{n_pass_clean} pass · {n_pass_to} TO-pass · {n_fail_to_scored} TO-fail · {n_fail_to_unscored} unscored · {n_fail_wrong} wrong", {"family": "JetBrains Mono", "size": 9.2, "fill": p["ink_secondary"]}),
            ],
        )
    )
    svg.append(
        svg_mixed_text(
            rx_left,
            y_sum + 43,
            [
                ("● Solved med:  ", {"size": 11.2, "weight": 700, "fill": p["strata_primary"]}),
                (f"{fmt_half_up(s_out_med / 1000, 1)}K out · {fmt_half_up(s_wall_med, 1)} min", {"family": "JetBrains Mono", "size": 11.0, "fill": p["ink_primary"]}),
            ],
        )
    )
    svg.append(
        svg_mixed_text(
            rx_left,
            y_sum + 65,
            [
                ("× Non-pass:    ", {"size": 11.2, "weight": 700, "fill": p["signal_vermilion"]}),
                (f"{fmt_half_up(f_out_med / 1000, 1)}K out · {fmt_half_up(f_wall_med, 1)} min ({burn_ratio:.1f}× tokens)", {"family": "JetBrains Mono", "size": 11.0, "fill": p["ink_secondary"]}),
            ],
        )
    )

    html_doc = build_plate_html(
        font_css=font_css,
        theme=theme,
        width=W,
        height=H,
        headline=headline,
        subtitle=subtitle,
        footer=footer,
        svg_body="".join(svg),
        svg_height=svg_h,
    )
    return html_doc, W, H, 2


# ===========================================================================
# FIGURE 8: v0.2.43-agx Dual-Silicon Engine Pipeline Monograph (1200 x 536)
# ===========================================================================
def render_fig8(
    font_css: str, theme: str, data: dict[str, Any]
) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 536
    svg_h = 344

    body_ink = p["ink_secondary"]
    sub_ink = p["ink_muted"]

    ada = data["dual_rig_q4ks"]["rigs"]["4x-rtx4090-sm89"]
    amp = data["dual_rig_q4ks"]["rigs"]["2x-rtx3090-sm86"]
    tb = data["tb2_q4ks"]
    oss4 = data["official_oss"]["rigs"]["4x-rtx4090-sm89"]["arms"]
    oss3 = data["official_oss"]["rigs"]["2x-rtx3090-sm86"]["arms"]
    kv150 = data["official_oss"]["silicon_gates"]["kv_150k_l2_host_ram_4x4090"]

    ada_pf_p50 = ada["paired_prefill"]["131072"]["agx_tps_p50"] / 1000.0
    ada_pf_ap = oss4["R2_agx_0l_bmtp1"]["aiperf"]["pf_131k"]["prefill_throughput_per_user_avg"] / 1000.0
    amp_pf_wall = amp["paired_cold_prefill"]["128K"]["agx_wall_tps_p50"] / 1000.0
    amp_pf_pct = amp["paired_cold_prefill"]["128K"]["delta_wall_p50_pct"]

    ada_ap_c24 = oss4["R3_agx_lora05_bmtp1"]["aiperf"]["dec_128_512_c24"]["output_token_throughput"]
    ada_ap_b0 = oss4["R1_agx_0l_bmtp0"]["aiperf"]["dec_128_512_c24"]["output_token_throughput"]
    ada_ap_itl = oss4["R3_agx_lora05_bmtp1"]["aiperf"]["dec_128_512_c24"]["itl_ms"]["p95"]
    amp_ap_c12 = oss3["agx_lora05_bmtp1"]["aiperf"]["dec_128_512_c12"]["output_token_throughput"]
    amp_ap_van = oss3["vanilla_0l"]["aiperf"]["dec_128_512_c12"]["output_token_throughput"]
    amp_ap_pct = (amp_ap_c12 / amp_ap_van - 1.0) * 100.0
    amp_ap_itl = oss3["agx_lora05_bmtp1"]["aiperf"]["dec_128_512_c12"]["itl_ms"]["p95"]
    amp_ap_itl_v = oss3["vanilla_0l"]["aiperf"]["dec_128_512_c12"]["itl_ms"]["p95"]

    vis_ttft = oss4["R2_agx_0l_bmtp1"]["aiperf"]["vis_1080p_c1"]["ttft_ms"]["p50"]
    vis_van = oss4["R0_vanilla"]["aiperf"]["vis_1080p_c1"]["ttft_ms"]["p50"]
    warm_ttft = ada["warm_prefix_multiturn_32k"]["strata_agx"]["ttft_p50_ms"]
    warm_hit = ada["warm_prefix_multiturn_32k"]["strata_agx"]["prefix_hit_ratio"] * 100.0
    park_ttft = kv150["l2_ttft_ms"]
    park_hit = kv150["l2_hit_pct"]
    tb_hit = tb["aggregate_agent_stats"]["kv_cache_hit_ratio"] * 100.0
    tb_in_m = tb["aggregate_agent_stats"]["n_input_tokens"] / 1e6

    headline = "Strata-AGX v0.2.43-agx: dual-silicon pipeline with PP4/PP2 graphs and 3-tier KV cache"
    subtitle = (
        "ukisai/Swift-Qwen4-35B-A3B Q4_K_S + BF16 PLE (-DSTRATA_WINDOW_MAX_T=32): "
        "Ada W8A8 INT8 TC (text) / FP8 (ViT), GROUP_DIST_MTP=3 / PIPED_MTP=2, and L2 Host-RAM resume."
    )
    footer = (
        f"Source: official_oss_eval_summary.json & dual_rig_showcase_summary.json (2026-12-30; >=64 GiB RAM min, 96 GiB+ rec). "
        f"*2×–4× RTX 4090 use BAR1-P2P; 2× RTX 3090 runs under WSL2 (aiperf c=12 ITL p95 {amp_ap_itl:.1f} vs {amp_ap_itl_v:.1f} ms; VRAM Tj: N/A). "
        f"150K L2 Host-RAM: {park_ttft:.2f} ms ({park_hit:.2f}% hit; L3 NVMe blocked by force_ram_only TBW guard, from SSD=0). Strict clean baselines run separate Upstream v0.2.42 binary."
    )

    def chevron_right(x: float, y: float, col: str) -> str:
        return f'<polygon points="{x - 6:.2f},{y - 4.2:.2f} {x:.2f},{y:.2f} {x - 6:.2f},{y + 4.2:.2f}" fill="{col}" />'

    def chevron_left(x: float, y: float, col: str) -> str:
        return f'<polygon points="{x + 6:.2f},{y - 4.2:.2f} {x:.2f},{y:.2f} {x + 6:.2f},{y + 4.2:.2f}" fill="{col}" />'

    def chevron_up(x: float, y: float, col: str) -> str:
        return f'<polygon points="{x - 4.2:.2f},{y + 6:.2f} {x:.2f},{y:.2f} {x + 4.2:.2f},{y + 6:.2f}" fill="{col}" />'

    def chevron_down(x: float, y: float, col: str) -> str:
        return f'<polygon points="{x - 4.2:.2f},{y - 6:.2f} {x:.2f},{y:.2f} {x + 4.2:.2f},{y - 6:.2f}" fill="{col}" />'

    svg: list[str] = []

    top_y, top_h = 4.0, 184.0
    mid_y = top_y + top_h / 2.0

    # Block 0: Gateway & Vision API (0..240)
    g_x, g_w = 0.0, 240.0
    svg.append(f'<rect x="{g_x}" y="{top_y}" width="{g_w}" height="{top_h}" rx="3" fill="{p["surface"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" data-box-id="blk_gw" />')
    svg.append(f'<rect x="{g_x}" y="{top_y}" width="3.5" height="{top_h}" rx="1.5" fill="{p["vanilla_neutral"]}" />')
    svg.append(svg_text(g_x + 14, top_y + 21, "GATEWAY  —  API & TOKENIZER", fill=p["ink_primary"], size=11.8, weight=700, tracking="0.01em", inside="blk_gw"))
    svg.append(svg_text(g_x + 14, top_y + 43, "Fast BPE tokenizer proxy", fill=body_ink, size=11.6, weight=700, inside="blk_gw"))
    svg.append(svg_text(g_x + 14, top_y + 61, "(optional C++ BPE codec)", fill=sub_ink, size=10.4, inside="blk_gw"))
    svg.append(svg_text(g_x + 14, top_y + 80, "Low-overhead HTTP/SSE + tools", fill=body_ink, size=11.0, inside="blk_gw"))
    svg.append(svg_text(g_x + 14, top_y + 98, f"1080p ViT: {vis_ttft:.0f} ms ({vis_van / vis_ttft:.2f}×)", fill=p["strata_cobalt"], size=11.2, weight=700, family="JetBrains Mono", inside="blk_gw"))
    svg.append(f'<line x1="{g_x + 14}" y1="{top_y + 111}" x2="{g_x + g_w - 14}" y2="{top_y + 111}" stroke="{p["grid"]}" stroke-width="1" />')
    svg.append(svg_text(g_x + 14, top_y + 129, "Static Q4_0 KV capacities", fill=p["ink_primary"], size=11.4, weight=700, inside="blk_gw"))
    svg.append(svg_text(g_x + 14, top_y + 149, "4× 4090*: 24×262K (6.3M)", fill=p["strata_primary"], size=10.8, weight=700, family="JetBrains Mono", inside="blk_gw"))
    svg.append(svg_text(g_x + 14, top_y + 169, "2× 3090:  12×262K (3.1M)", fill=p["ampere_ochre"], size=10.8, weight=700, family="JetBrains Mono", inside="blk_gw"))

    # Arrow Gateway -> Stage 1
    s1_x, s1_w = 268.0, 404.0
    svg.append(f'<line x1="{g_x + g_w}" y1="{mid_y}" x2="{s1_x - 4}" y2="{mid_y}" stroke="{p["rule_strong"]}" stroke-width="1.6" />')
    svg.append(chevron_right(s1_x - 1, mid_y, body_ink))

    # Block 1: Stage 1 Dual-Silicon Prefill
    svg.append(f'<rect x="{s1_x}" y="{top_y}" width="{s1_w}" height="{top_h}" rx="3" fill="{p["surface"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" data-box-id="blk_s1" />')
    svg.append(svg_text(s1_x + 15, top_y + 21, "STAGE 1  —  DUAL-SILICON TENSOR CORE PREFILL", fill=p["ink_primary"], size=12.4, weight=700, tracking="0.01em", inside="blk_s1"))

    t1a_y, t1_h = top_y + 36, 65.0
    svg.append(f'<rect x="{s1_x + 14}" y="{t1a_y}" width="{s1_w - 28}" height="{t1_h}" rx="2" fill="{p["ground"]}" stroke="{p["grid"]}" stroke-width="1" data-box-id="blk_ada" />')
    svg.append(f'<rect x="{s1_x + 14}" y="{t1a_y}" width="3.5" height="{t1_h}" fill="{p["strata_primary"]}" />')
    svg.append(
        svg_mixed_text(
            s1_x + 25,
            t1a_y + 22,
            [
                ("Ada sm_89 · 4090*  ", {"size": 11.4, "weight": 700, "fill": p["strata_primary"]}),
                ("W8A8 INT8 TC (text) / FP8 (ViT)", {"size": 11.2, "fill": body_ink}),
            ],
            inside="blk_ada",
        )
    )
    svg.append(
        svg_mixed_text(
            s1_x + 25,
            t1a_y + 47,
            [
                (f"{fmt_half_up(ada_pf_p50, 1)}K cold / {ada_pf_ap:.1f}K aiperf", {"family": "JetBrains Mono", "size": 11.2, "weight": 700, "fill": p["strata_primary"]}),
                ("  @131K (2.23×)", {"family": "JetBrains Mono", "size": 11.2, "fill": sub_ink}),
            ],
            inside="blk_ada",
        )
    )

    t1b_y = t1a_y + t1_h + 9
    svg.append(f'<rect x="{s1_x + 14}" y="{t1b_y}" width="{s1_w - 28}" height="{t1_h}" rx="2" fill="{p["ground"]}" stroke="{p["grid"]}" stroke-width="1" data-box-id="blk_amp" />')
    svg.append(f'<rect x="{s1_x + 14}" y="{t1b_y}" width="3.5" height="{t1_h}" fill="{p["ampere_ochre"]}" />')
    svg.append(
        svg_mixed_text(
            s1_x + 25,
            t1b_y + 22,
            [
                ("Ampere sm_86 · 1×–2× 3090  ", {"size": 11.6, "weight": 700, "fill": p["ampere_ochre"]}),
                ("INT8 TC Dense & MoE", {"size": 11.2, "fill": body_ink}),
            ],
            inside="blk_amp",
        )
    )
    svg.append(
        svg_mixed_text(
            s1_x + 25,
            t1b_y + 47,
            [
                (f"{fmt_half_up(amp_pf_wall, 1)}K cold @128K", {"family": "JetBrains Mono", "size": 11.2, "weight": 700, "fill": p["ampere_ochre"]}),
                (f"  (+{fmt_half_up(amp_pf_pct, 0)}% · aiperf 32K +31%)", {"family": "JetBrains Mono", "size": 11.2, "fill": sub_ink}),
            ],
            inside="blk_amp",
        )
    )

    # Arrow Stage 1 -> Stage 2
    s2_x, s2_w = 700.0, 412.0
    svg.append(f'<line x1="{s1_x + s1_w}" y1="{mid_y}" x2="{s2_x - 4}" y2="{mid_y}" stroke="{p["rule_strong"]}" stroke-width="1.6" />')
    svg.append(chevron_right(s2_x - 1, mid_y, body_ink))

    # Block 2: Stage 2 Pipelined Speculative Decode (PP4/PP2)
    svg.append(f'<rect x="{s2_x}" y="{top_y}" width="{s2_w}" height="{top_h}" rx="3" fill="{p["surface"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" data-box-id="blk_s2" />')
    svg.append(f'<rect x="{s2_x}" y="{top_y}" width="3.5" height="{top_h}" rx="1.5" fill="{p["strata_primary"]}" />')
    svg.append(svg_text(s2_x + 15, top_y + 21, "STAGE 2  —  PP4/PP2 SPECULATIVE DECODE", fill=p["ink_primary"], size=12.4, weight=700, tracking="0.01em", inside="blk_s2"))

    mtp_rates = [v["agx_draft_accept_rate_med"] * 100.0 for v in ada["paired_decode"].values()]
    svg.append(svg_text(s2_x + 15, top_y + 45, f"GROUP_DIST_MTP=3 / PIPED_MTP=2 ({fmt_half_up(min(mtp_rates), 0)}–{fmt_half_up(max(mtp_rates), 0)}% acc)", fill=body_ink, size=11.4, inside="blk_s2"))
    svg.append(svg_text(s2_x + 15, top_y + 65, "MTP_STAGE0=0 · CUDA Graph + per-device DMA ring", fill=body_ink, size=11.4, inside="blk_s2"))
    svg.append(svg_text(s2_x + 15, top_y + 85, "Fused Q4_K_S MoE + CoW prefix checkpoints", fill=body_ink, size=11.4, inside="blk_s2"))
    svg.append(f'<line x1="{s2_x + 15}" y1="{top_y + 100}" x2="{s2_x + s2_w - 15}" y2="{top_y + 100}" stroke="{p["grid"]}" stroke-width="1" />')
    svg.append(
        svg_mixed_text(
            s2_x + 15,
            top_y + 123,
            [
                (f"aiperf c=24: {fmt_int(ada_ap_c24)} / {fmt_int(ada_ap_b0)}", {"family": "JetBrains Mono", "size": 11.2, "weight": 700, "fill": p["strata_primary"]}),
                (f" ({ada_ap_itl:.1f}ms p95)", {"family": "JetBrains Mono", "size": 11.2, "fill": body_ink}),
            ],
            inside="blk_s2",
        )
    )
    svg.append(
        svg_mixed_text(
            s2_x + 15,
            top_y + 146,
            [
                (f"2×3090 c=12: {fmt_int(amp_ap_c12)} tok/s", {"family": "JetBrains Mono", "size": 11.2, "weight": 700, "fill": p["ampere_ochre"]}),
                (f" (+{amp_ap_pct:.0f}% · {amp_ap_itl:.1f}ms)", {"family": "JetBrains Mono", "size": 11.2, "fill": body_ink}),
            ],
            inside="blk_s2",
        )
    )
    svg.append(
        svg_text(
            s2_x + 15,
            top_y + 168,
            "KL=0.0 internal (78/78 4090, 42/42 3090) · 0 Xids",
            fill=p["strata_cobalt"],
            size=11.2,
            weight=700,
            family="JetBrains Mono",
            inside="blk_s2",
        )
    )

    # Bidirectional Orthogonal Bus Connectors
    s3_y, s3_h = 222.0, 118.0
    gx_bus = g_x + g_w / 2.0
    svg.append(f'<line x1="{gx_bus}" y1="{top_y + top_h + 5}" x2="{gx_bus}" y2="{s3_y - 5}" stroke="{p["rule_strong"]}" stroke-width="1.5" />')
    svg.append(chevron_up(gx_bus, top_y + top_h + 1, body_ink))
    svg.append(chevron_down(gx_bus, s3_y - 1, body_ink))

    s1_bus = s1_x + s1_w / 2.0
    s2_bus = s2_x + s2_w / 2.0
    bus_mid_y = (top_y + top_h + s3_y) / 2.0
    bus_trunk_x = (s1_bus + s2_bus) / 2.0
    svg.append(f'<line x1="{bus_trunk_x}" y1="{s3_y - 5}" x2="{bus_trunk_x}" y2="{bus_mid_y}" stroke="{p["rule_strong"]}" stroke-width="1.5" />')
    svg.append(chevron_down(bus_trunk_x, s3_y - 1, body_ink))
    svg.append(f'<line x1="{s1_bus}" y1="{bus_mid_y}" x2="{s2_bus}" y2="{bus_mid_y}" stroke="{p["rule_strong"]}" stroke-width="1.5" />')
    svg.append(f'<line x1="{s1_bus}" y1="{bus_mid_y}" x2="{s1_bus}" y2="{top_y + top_h + 6}" stroke="{p["rule_strong"]}" stroke-width="1.5" />')
    svg.append(f'<line x1="{s2_bus}" y1="{bus_mid_y}" x2="{s2_bus}" y2="{top_y + top_h + 6}" stroke="{p["rule_strong"]}" stroke-width="1.5" />')
    svg.append(chevron_up(s1_bus, top_y + top_h + 1, body_ink))
    svg.append(chevron_up(s2_bus, top_y + top_h + 1, body_ink))

    # Bottom Row: Stage 3 Merkle Prefix Cache & 3-Tier Memory Hierarchy
    svg.append(f'<rect x="0" y="{s3_y}" width="1112" height="{s3_h}" rx="3" fill="{p["surface"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" data-box-id="blk_s3" />')
    svg.append(f'<rect x="0" y="{s3_y}" width="3.5" height="{s3_h}" rx="1.5" fill="{p["strata_cobalt"]}" />')
    svg.append(svg_text(18, s3_y + 22, "STAGE 3  —  MERKLE PREFIX CACHE & 3-TIER MEMORY HIERARCHY", fill=p["ink_primary"], size=12.4, weight=700, tracking="0.01em", inside="blk_s3"))
    svg.append(
        svg_text(
            1094,
            s3_y + 22,
            f"Combined 3-tier TB 2.0 hit: {fmt_half_up(tb_hit, 1)}% ({fmt_half_up(tb_in_m, 1)}M tok)",
            fill=p["strata_primary"],
            size=10.8,
            weight=700,
            family="JetBrains Mono",
            anchor="end",
            inside="blk_s3",
        )
    )

    tier_w = 340.0
    tier_gap = 28.0
    tier_y = s3_y + 35
    tier_h = 72.0
    tiers = [
        ("tier0", "L1: Shared VRAM Pool", "Paged Q4_0 KV + Q4_K_S active weights", f"L1+L2 warm 32K: {fmt_half_up(warm_ttft, 1)} ms ({fmt_half_up(warm_hit, 1)}% hit)", p["strata_primary"]),
        ("tier1", "L2: Host RAM (>=64 GiB)", "BF16 PLE (anon 4090 / ram 3090) + KV", f"150K L2 Host-RAM: {park_ttft:.1f} ms (99.98%)", p["strata_cobalt"]),
        ("tier2", "L3: O_DIRECT NVMe Store", "TBW governor (force_ram_only active)", "from SSD = 0 in 150K test (zero fake SSD)", body_ink),
    ]
    for i, (tid, t_title, t_sub, t_metric, m_col) in enumerate(tiers):
        tx = 18.0 + i * (tier_w + tier_gap)
        svg.append(f'<rect x="{tx:.2f}" y="{tier_y:.2f}" width="{tier_w:.2f}" height="{tier_h:.2f}" rx="2" fill="{p["ground"]}" stroke="{p["grid"]}" stroke-width="1" data-box-id="{tid}" />')
        svg.append(svg_text(tx + 12, tier_y + 20, t_title, fill=p["ink_primary"], size=12.4, weight=700, inside=tid))
        svg.append(svg_text(tx + 12, tier_y + 41, t_sub, fill=sub_ink, size=11.6, inside=tid))
        svg.append(svg_text(tx + 12, tier_y + 61, t_metric, fill=m_col, size=11.2, weight=700 if i < 2 else 400, family="JetBrains Mono", inside=tid))
        if i < 2:
            ax0 = tx + tier_w
            ax1 = ax0 + tier_gap
            ay = tier_y + tier_h / 2.0
            svg.append(f'<line x1="{ax0 + 5:.2f}" y1="{ay:.2f}" x2="{ax1 - 5:.2f}" y2="{ay:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.5" />')
            svg.append(chevron_left(ax0 + 1, ay, body_ink))
            svg.append(chevron_right(ax1 - 1, ay, body_ink))

    html_doc = build_plate_html(
        font_css=font_css,
        theme=theme,
        width=W,
        height=H,
        headline=headline,
        subtitle=subtitle,
        footer=footer,
        svg_body="".join(svg),
        svg_height=svg_h,
    )
    return html_doc, W, H, 2


# ===========================================================================
# FIGURE 10: 1x to 4x Consumer GPU Scaling Q4_K_S (RTX 3090 & 4090) (1200 x 724)
# ===========================================================================
def render_fig10(
    font_css: str, theme: str, data: dict[str, Any]
) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 724
    svg_h = 490

    cs = data["community_scaling_q4ks"]["points"]

    # Normalize the 6 topologies into clean unified records
    topo_defs = [
        ("1x-rtx3090-sm86", "1×3090", "1× 3090", "1× 3090 (24G)", "ampere", 1, "64K", "c1", "c2_b128", 2),
        ("2x-rtx3090-sm86", "2×3090", "2× 3090", "2× 3090 (48G)", "ampere", 2, "64K", "c1", "s12_mt512", 12),
        ("1x-rtx4090-sm89", "1×4090", "1× 4090", "1× 4090 (24G)", "ada", 1, "65536", "1", "2", 2),
        ("2x-rtx4090-sm89", "2×4090*", "2× 4090*", "2× 4090* (48G)", "ada", 2, "65536", "1", "12", 12),
        ("3x-rtx4090-sm89", "3×4090*", "3× 4090*", "3× 4090* (72G)", "ada", 3, "65536", "1", "18", 18),
        ("4x-rtx4090-sm89", "4×4090*", "4× 4090*", "4× 4090* (96G)", "ada", 4, "65536", "1", "24", 24),
    ]

    recs: dict[str, dict[str, Any]] = {}
    for key, short_l, short_sp, row_l, fam, ngpu, pf_k, c1_k, cm_k, cm_n in topo_defs:
        a = cs[key]["strata_agx"]
        v = cs[key]["vanilla_upstream"]
        if fam == "ampere":
            agx_pf = a["prefill_ladder"][pf_k]["wall_pf_tok_s_p50"] / 1000.0
            van_pf = v["prefill_ladder"][pf_k]["wall_pf_tok_s_p50"] / 1000.0
            agx_c1 = a["decode_ladder"][c1_k]["decode_tok_s_med"]
            van_c1 = v["decode_ladder"][c1_k]["decode_tok_s_med"]
            agx_cm = a["decode_ladder"][cm_k]["agg_tok_s_med"]
            van_cm = v["decode_ladder"][cm_k]["agg_tok_s_med"]
            agx_ttft = a["decode_ladder"][cm_k]["ttft_p50_ms"]
            van_ttft = v["decode_ladder"][cm_k]["ttft_p50_ms"]
            tok_j = a["decode_ladder"][cm_k].get("tok_per_j_med")
        else:
            apf = a["prefill_ladder"][pf_k]
            vpf = v["prefill_ladder"][pf_k]
            # Standardize Ada prefill strictly on HTTP wall tok/s (prompt_tokens_med / ttft_p50_s) to match Ampere!
            agx_pf = (apf["prompt_tokens_med"] / (apf["ttft_p50_ms"] / 1000.0)) / 1000.0
            van_pf = (vpf["prompt_tokens_med"] / (vpf["ttft_p50_ms"] / 1000.0)) / 1000.0
            agx_c1 = a["decode_ladder"][c1_k]["e2e_tok_s_med"]
            van_c1 = v["decode_ladder"][c1_k]["e2e_tok_s_med"]
            agx_cm = a["decode_ladder"][cm_k]["e2e_tok_s_med"]
            van_cm = v["decode_ladder"][cm_k]["e2e_tok_s_med"]
            agx_ttft = a["decode_ladder"][cm_k]["ttft_p50_ms_med"]
            van_ttft = v["decode_ladder"][cm_k]["ttft_p50_ms_med"]
            # Omit stale short-sweep NVML power on 1x/2x/3x 4090! Only 4x4090 has valid live tok/J.
            tok_j = a["decode_ladder"][cm_k].get("e2e_tok_per_j_med")
        recs[key] = {
            "short": short_l,
            "short_sp": short_sp,
            "row": row_l,
            "fam": fam,
            "ngpu": ngpu,
            "cmax_n": cm_n,
            "agx_pf": agx_pf,
            "van_pf": van_pf,
            "agx_c1": agx_c1,
            "van_c1": van_c1,
            "agx_cm": agx_cm,
            "van_cm": van_cm,
            "agx_pgpu": agx_cm / ngpu,
            "van_pgpu": van_cm / ngpu,
            "agx_ttft": agx_ttft,
            "van_ttft": van_ttft,
            "tok_j": tok_j,
        }

    order = [t[0] for t in topo_defs]
    amp_keys = [k for k in order if recs[k]["fam"] == "ampere"]
    ada_keys = [k for k in order if recs[k]["fam"] == "ada"]
    bot_order = [
        "4x-rtx4090-sm89",
        "3x-rtx4090-sm89",
        "2x-rtx4090-sm89",
        "1x-rtx4090-sm89",
        "2x-rtx3090-sm86",
        "1x-rtx3090-sm86",
    ]

    max_agg = recs["4x-rtx4090-sm89"]["agx_cm"]
    max_pf = recs["4x-rtx4090-sm89"]["agx_pf"]
    r2_3090 = recs["2x-rtx3090-sm86"]
    r2_c1_pct = (r2_3090["agx_c1"] - r2_3090["van_c1"]) / r2_3090["van_c1"] * 100.0
    r2_s12_pct = (r2_3090["agx_cm"] - r2_3090["van_cm"]) / r2_3090["van_cm"] * 100.0

    headline = (
        f"Q4_K_S scaling from 1× RTX 3090 to 4× RTX 4090* reaches "
        f"{fmt_int(max_agg)} tok/s decode and {fmt_half_up(max_pf, 1)}K HTTP wall prefill"
    )
    subtitle = (
        "Matched ukisai/Swift-Qwen4-35B-A3B Q4_K_S + BF16 PLE in RAM (>=64 GiB): uniform HTTP wall tok/s for 64K cold prefill "
        "and solo/max-slot decode across Ampere & Ada, plus peak-concurrency TTFT and per-GPU scaling."
    )
    footer = (
        "Source: Verified 1×–4× RTX 4090 & 1×–2× RTX 3090 Q4_K_S scaling suite (2026-12-30; kv=q4_0). "
        "All panels use uniform HTTP wall tok/s (Ada prefill = prompt_tokens / ttft_p50; internal engine rates: 4×4090 49.2K, 2×3090 10.6K). "
        "*2×–4× 4090 use BAR1-P2P; 1×/2×/3× 4090 ran 0-LoRA without --vision; 4×4090 & 2×3090 AGX run daily prod (+LoRA :0.5) vs. Vanilla v0.2.42. "
        "‡1×/2×/3× 4090 omit tok/J (NVML lag). "
        f"†2×3090: c=1 {fmt_half_up(r2_3090['agx_c1'], 0)} vs. {fmt_half_up(r2_3090['van_c1'], 0)} ({r2_c1_pct:+.1f}%), "
        f"s12 {fmt_half_up(r2_3090['agx_cm'], 0)} (+{fmt_half_up(r2_s12_pct, 0)}%); VRAM Tj: N/A."
    )

    svg: list[str] = [
        f"<defs>"
        f'<linearGradient id="f10AdaWash" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{p["strata_primary"]}" stop-opacity="0.15" />'
        f'<stop offset="100%" stop-color="{p["strata_primary"]}" stop-opacity="0.00" />'
        f"</linearGradient>"
        f"</defs>"
    ]

    def build_col_xs(x0: float, x1: float) -> tuple[dict[str, float], float]:
        usable = x1 - x0 - 44.0
        gap_arch = 34.0
        span = usable - gap_arch
        step = span / (len(order) - 1)
        xs: dict[str, float] = {}
        cur = x0 + 22.0
        for idx, k in enumerate(amp_keys):
            xs[k] = cur + idx * step
        div_x = xs[amp_keys[-1]] + (step + gap_arch) / 2.0
        ada_start = xs[amp_keys[-1]] + step + gap_arch
        for idx, k in enumerate(ada_keys):
            xs[k] = ada_start + idx * step
        return xs, div_x

    # PANEL A (Top-Left): 64K Cold Prefill
    ax0, ax1 = 46.0, 536.0
    ay0, ay1 = 50.0, 184.0
    pf_ymax = 60.0

    def asy(kval: float) -> float:
        return ay1 - (kval / pf_ymax) * (ay1 - ay0)

    svg.append(svg_text(0, 15, "64K cold prefill: uniform HTTP wall (K tok/s)", fill=p["ink_primary"], size=13.4, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(
        svg_mixed_text(
            536,
            15,
            [
                ("● ", {"size": 10.8, "fill": p["strata_primary"]}),
                ("Ada  ", {"size": 10.6, "fill": p["ink_secondary"]}),
                ("▲ ", {"size": 10.8, "fill": p["ampere_ochre"]}),
                ("Ampere  ", {"size": 10.6, "fill": p["ink_secondary"]}),
                ("○ ", {"size": 10.8, "fill": p["vanilla_neutral"]}),
                ("Vanilla", {"size": 10.6, "fill": p["ink_muted"]}),
            ],
            anchor="end",
        )
    )

    for yv in [0, 15, 30, 45, 60]:
        yy = asy(yv)
        svg.append(f'<line x1="{ax0:.2f}" y1="{yy:.2f}" x2="{ax1:.2f}" y2="{yy:.2f}" stroke="{p["rule_strong"] if yv == 0 else p["grid"]}" stroke-width="{1.4 if yv == 0 else 1.0}" />')
        svg.append(svg_text(ax0 - 8, yy, f"{yv}K" if yv > 0 else "0", fill=p["ink_muted"], size=10.8, family="JetBrains Mono", anchor="end", baseline="central"))

    a_xs, a_div = build_col_xs(ax0, ax1)
    svg.append(f'<line x1="{a_div:.2f}" y1="{ay0 - 4:.2f}" x2="{a_div:.2f}" y2="{ay1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.1" stroke-dasharray="4 3" data-role="ref-line" />')

    for fam_keys, col, shp, is_ada in ((amp_keys, p["ampere_ochre"], "triangle", False), (ada_keys, p["strata_primary"], "circle", True)):
        apts = [(k, a_xs[k], asy(recs[k]["agx_pf"]), recs[k]["agx_pf"]) for k in fam_keys]
        vpts = [(k, a_xs[k], asy(recs[k]["van_pf"]), recs[k]["van_pf"]) for k in fam_keys]
        vpath = "M " + " L ".join(f"{x:.2f} {y:.2f}" for _, x, y, _ in vpts)
        apath = "M " + " L ".join(f"{x:.2f} {y:.2f}" for _, x, y, _ in apts)
        svg.append(f'<path d="{vpath}" fill="none" stroke="{p["vanilla_neutral"]}" stroke-width="1.8" data-role="data-curve" />')
        if is_ada:
            area = apath + f" L {apts[-1][1]:.2f} {ay1:.2f} L {apts[0][1]:.2f} {ay1:.2f} Z"
            svg.append(f'<path d="{area}" fill="url(#f10AdaWash)" />')
        svg.append(f'<path d="{apath}" fill="none" stroke="{col}" stroke-width="2.6" data-role="data-curve" />')
        for _, x, y, _ in vpts:
            svg.append(marker_circle(x, y, 4.0, p["ground"], p["vanilla_neutral"], 1.7))
        for k, x, y, av in apts:
            if shp == "triangle":
                svg.append(marker_triangle(x, y, 5.2, col, p["ground"], 1.4))
            else:
                svg.append(marker_circle(x, y, 4.8, col, p["ground"], 1.5))
            svg.append(svg_text(x, y - 12, f"{av:.1f}K", fill=col, size=10.6, weight=700, family="JetBrains Mono", anchor="middle", halo_bg=p["ground"]))
        # Vanilla endpoint label (offset Ampere right of dot to clear y=0 baseline & 2x3090 tick!)
        _, vx, vy, vv = vpts[-1]
        if not is_ada:
            svg.append(svg_text(vx + 12.0, vy + 2.0, f"{vv:.1f}K", fill=p["vanilla_neutral"], size=10.0, family="JetBrains Mono", anchor="start", baseline="central", halo_bg=p["ground"]))
        else:
            svg.append(svg_text(vx, vy + 16.0, f"{vv:.1f}K", fill=p["vanilla_neutral"], size=10.0, family="JetBrains Mono", anchor="middle", halo_bg=p["ground"]))

    for k in order:
        svg.append(svg_text(a_xs[k], ay1 + 17, recs[k]["short"], fill=p["ink_primary"], size=10.8, weight=700, family="JetBrains Mono", anchor="middle"))
    svg.append(svg_text((a_xs[amp_keys[0]] + a_xs[amp_keys[-1]]) / 2.0, ay1 + 35, "Ampere (sm_86)", fill=p["ampere_ochre"], size=10.8, weight=700, anchor="middle"))
    svg.append(svg_text((a_xs[ada_keys[0]] + a_xs[ada_keys[-1]]) / 2.0, ay1 + 35, "Ada Lovelace (sm_89)", fill=p["strata_primary"], size=10.8, weight=700, anchor="middle"))

    # PANEL B (Top-Right): Solo c=1 vs. Max-Slot Decode (e2e tok/s)
    bx0, bx1 = 630.0, 1098.0
    by0, by1 = 58.0, 184.0
    dec_ymax = 3600.0

    def bsy(val: float) -> float:
        return by1 - (val / dec_ymax) * (by1 - by0)

    svg.append(svg_text(578, 15, "Decode throughput: solo vs. max agents (e2e tok/s)", fill=p["ink_primary"], size=14.4, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(
        svg_mixed_text(
            1112,
            34,
            [
                ("● ", {"size": 11.2, "fill": p["strata_primary"]}),
                ("c=max   ", {"size": 11.0, "fill": p["ink_secondary"]}),
                ("◆ ", {"size": 11.0, "fill": p["strata_cobalt"]}),
                ("c=1 solo   ", {"size": 11.0, "fill": p["ink_secondary"]}),
                ("○ ", {"size": 11.2, "fill": p["vanilla_neutral"]}),
                ("Vanilla c=max", {"size": 11.0, "fill": p["ink_muted"]}),
            ],
            anchor="end",
        )
    )

    for yv in [0, 900, 1800, 2700, 3600]:
        yy = bsy(yv)
        svg.append(f'<line x1="{bx0:.2f}" y1="{yy:.2f}" x2="{bx1:.2f}" y2="{yy:.2f}" stroke="{p["rule_strong"] if yv == 0 else p["grid"]}" stroke-width="{1.4 if yv == 0 else 1.0}" />')
        lbl = f"{yv / 1000.0:.1f}K" if yv >= 1000 else str(yv)
        svg.append(svg_text(bx0 - 8, yy, lbl, fill=p["ink_muted"], size=10.8, family="JetBrains Mono", anchor="end", baseline="central"))

    b_xs, b_div = build_col_xs(bx0, bx1)
    svg.append(f'<line x1="{b_div:.2f}" y1="{by0 - 4:.2f}" x2="{b_div:.2f}" y2="{by1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.1" stroke-dasharray="4 3" data-role="ref-line" />')

    for k in order:
        r = recs[k]
        col = p["ampere_ochre"] if r["fam"] == "ampere" else p["strata_primary"]
        cx = b_xs[k]
        y_c1, y_cm, y_vm = bsy(r["agx_c1"]), bsy(r["agx_cm"]), bsy(r["van_cm"])
        c1_x = (cx - 10.0) if abs(y_c1 - y_cm) < 8.0 else cx
        svg.append(f'<line x1="{c1_x:.2f}" y1="{y_c1:.2f}" x2="{cx:.2f}" y2="{y_cm:.2f}" stroke="{col}" stroke-width="2.4" stroke-opacity="0.72" />')
        svg.append(marker_circle(cx + 10.0, y_vm, 4.0, p["ground"], p["vanilla_neutral"], 1.7))
        svg.append(marker_diamond(c1_x, y_c1, 4.0, p["strata_cobalt"], p["ground"], 1.2))
        if r["fam"] == "ampere":
            svg.append(marker_triangle(cx, y_cm, 5.4, col, p["ground"], 1.4))
        else:
            svg.append(marker_circle(cx, y_cm, 5.0, col, p["ground"], 1.5))

        top_lbl = f"{fmt_int(r['agx_cm'])}" if r["agx_cm"] >= 1000 else f"{r['agx_cm']:.0f}"
        svg.append(svg_text(cx, y_cm - 30, top_lbl, fill=col, size=11.2, weight=700, family="JetBrains Mono", anchor="middle", halo_bg=p["ground"]))
        svg.append(svg_text(cx, y_cm - 11, f"c={r['cmax_n']}", fill=p["ink_muted"], size=11.2, family="JetBrains Mono", anchor="middle", halo_bg=p["ground"]))
        svg.append(svg_text(cx, by1 + 17, r["short"], fill=p["ink_primary"], size=10.8, weight=700, family="JetBrains Mono", anchor="middle"))
        c1_tag = f"c1:{r['agx_c1']:.0f}" + ("†" if k == "2x-rtx3090-sm86" else "")
        svg.append(svg_text(cx, by1 + 35, c1_tag, fill=p["strata_cobalt"], size=10.0, family="JetBrains Mono", anchor="middle"))

    svg.append(f'<line x1="0" y1="238" x2="1112" y2="238" stroke="{p["grid"]}" stroke-width="1.2" />')

    # PANEL C (Bottom-Left): Peak-Concurrency TTFT p50 Compression (ms, 0..1400)
    row_y0, row_step = 290.0, 27.0
    row_ybot = row_y0 + (len(bot_order) - 1) * row_step + 14.0
    cx0, cx1 = 122.0, 396.0
    ttft_xmax = 1400.0

    def csx(ms: float) -> float:
        return cx0 + (min(ttft_xmax, ms) / ttft_xmax) * (cx1 - cx0)

    svg.append(svg_text(0, 262, "Peak-concurrency TTFT p50 compression (ms, lower is better)", fill=p["ink_primary"], size=14.0, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(svg_text(548, 262, "●/▲ AGX  ←  ○ Vanilla", fill=p["ink_muted"], size=10.4, anchor="end"))

    for mv in [0, 350, 700, 1050, 1400]:
        xx = csx(mv)
        svg.append(f'<line x1="{xx:.2f}" y1="{row_y0 - 11:.2f}" x2="{xx:.2f}" y2="{row_ybot:.2f}" stroke="{p["rule_strong"] if mv == 0 else p["grid"]}" stroke-width="{1.3 if mv == 0 else 1.0}" />')
        svg.append(svg_text(xx, row_ybot + 16, str(mv), fill=p["ink_muted"], size=10.6, family="JetBrains Mono", anchor="middle"))
    svg.append(f'<line x1="{cx0:.2f}" y1="{row_ybot:.2f}" x2="{cx1:.2f}" y2="{row_ybot:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.3" />')
    svg.append(svg_text((cx0 + cx1) / 2.0, row_ybot + 34, "Median TTFT at each topology's c=max decode load (ms)", fill=p["ink_secondary"], size=11.0, anchor="middle"))

    for idx, k in enumerate(bot_order):
        cy = row_y0 + idx * row_step
        r = recs[k]
        col = p["ampere_ochre"] if r["fam"] == "ampere" else p["strata_primary"]
        xa, xv = csx(r["agx_ttft"]), csx(r["van_ttft"])
        pct = (r["agx_ttft"] - r["van_ttft"]) / r["van_ttft"] * 100.0
        svg.append(svg_text(cx0 - 10, cy, r["row"], fill=p["ink_primary"], size=10.8, weight=700, family="JetBrains Mono", anchor="end", baseline="central"))
        svg.append(f'<line x1="{cx0:.2f}" y1="{cy:.2f}" x2="{xv:.2f}" y2="{cy:.2f}" stroke="{p["grid"]}" stroke-width="1.2" />')
        svg.append(f'<line x1="{xa:.2f}" y1="{cy:.2f}" x2="{xv:.2f}" y2="{cy:.2f}" stroke="{col}" stroke-width="2.5" />')
        svg.append(marker_circle(xv, cy, 4.0, p["ground"], p["vanilla_neutral"], 1.7))
        if r["fam"] == "ampere":
            svg.append(marker_triangle(xa, cy, 4.8, col, p["ground"], 1.3))
        else:
            svg.append(marker_circle(xa, cy, 4.6, col, p["ground"], 1.4))
        svg.append(
            svg_text(
                cx1 + 10,
                cy,
                f"{fmt_int(r['agx_ttft'])} vs {fmt_int(r['van_ttft'])} ms ({pct:+.0f}%)".replace("-", "−"),
                fill=col,
                size=10.2,
                weight=700,
                family="JetBrains Mono",
                baseline="central",
            )
        )

    # PANEL D (Bottom-Right): Per-GPU Decode & Live NVML tok/J (strictly omitting stale sweeps!)
    dx0, dx1 = 682.0, 932.0
    pgpu_xmax = 800.0

    def dsx(val: float) -> float:
        return dx0 + (val / pgpu_xmax) * (dx1 - dx0)

    svg.append(svg_text(578, 262, "Per-GPU decode (e2e) & live NVML tok/J", fill=p["ink_primary"], size=14.0, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(svg_text(1112, 262, "| Vanilla ref · ‡Short-sweep omitted", fill=p["ink_muted"], size=10.2, anchor="end"))

    for xv in [0, 200, 400, 600, 800]:
        xx = dsx(xv)
        svg.append(f'<line x1="{xx:.2f}" y1="{row_y0 - 11:.2f}" x2="{xx:.2f}" y2="{row_ybot:.2f}" stroke="{p["rule_strong"] if xv == 0 else p["grid"]}" stroke-width="{1.3 if xv == 0 else 1.0}" />')
        svg.append(svg_text(xx, row_ybot + 16, str(xv), fill=p["ink_muted"], size=10.6, family="JetBrains Mono", anchor="middle"))
    svg.append(f'<line x1="{dx0:.2f}" y1="{row_ybot:.2f}" x2="{dx1:.2f}" y2="{row_ybot:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.3" />')
    svg.append(svg_text((dx0 + dx1) / 2.0, row_ybot + 34, "Aggregate e2e decode tok/s per GPU (zero-origin)", fill=p["ink_secondary"], size=11.0, anchor="middle"))

    for idx, k in enumerate(bot_order):
        cy = row_y0 + idx * row_step
        r = recs[k]
        col = p["ampere_ochre"] if r["fam"] == "ampere" else p["strata_primary"]
        svg.append(svg_text(dx0 - 10, cy, r["short_sp"], fill=p["ink_primary"], size=10.8, weight=700, family="JetBrains Mono", anchor="end", baseline="central"))
        bar_w = max(2.0, dsx(r["agx_pgpu"]) - dx0)
        svg.append(f'<rect x="{dx0:.2f}" y="{cy - 6.0:.2f}" width="{bar_w:.2f}" height="12.0" rx="1.6" fill="{col}" fill-opacity="0.88" />')
        xv_ref = dsx(r["van_pgpu"])
        svg.append(f'<line x1="{xv_ref:.2f}" y1="{cy - 8.0:.2f}" x2="{xv_ref:.2f}" y2="{cy + 8.0:.2f}" stroke="{p["ink_primary"]}" stroke-width="2.0" />')
        if r["tok_j"] is not None:
            readout = f"{r['agx_pgpu']:.0f} /GPU · {r['tok_j']:.2f} tok/J"
        else:
            readout = f"{r['agx_pgpu']:.0f} /GPU · tok/J N/A‡"
        svg.append(svg_text(dx1 + 10, cy, readout, fill=col, size=10.4, weight=700, family="JetBrains Mono", baseline="central"))

    html_doc = build_plate_html(
        font_css=font_css,
        theme=theme,
        width=W,
        height=H,
        headline=headline,
        subtitle=subtitle,
        footer=footer,
        svg_body="".join(svg),
        svg_height=svg_h,
    )
    return html_doc, W, H, 2


# ---------------------------------------------------------------------------
# Pre-Snapshot DOM & Privacy Verifier
# ---------------------------------------------------------------------------
def load_privacy_denylist() -> list[str]:
    env_p = os.environ.get("PRIVACY_DENYLIST_PATH", "").strip()
    p = Path(env_p) if env_p else (Path.home() / ".config" / "privacy-guard" / "denylist.txt")
    if not p.exists():
        return []
    terms: list[str] = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        terms.append(s)
    return terms


DOM_VERIFY_JS = """
() => {
  const fontsOk = (
    document.fonts.check('700 24px "Inter"') &&
    document.fonts.check('500 14px "Inter"') &&
    document.fonts.check('700 14px "JetBrains Mono"') &&
    document.fonts.check('500 12px "JetBrains Mono"')
  );

  const canvas = document.getElementById('canvas');
  const cRect = canvas.getBoundingClientRect();
  const svgEl = document.querySelector('#canvas svg');
  const sRect = svgEl ? svgEl.getBoundingClientRect() : cRect;

  // Check zero hatch <pattern> elements
  const patternCount = document.querySelectorAll('svg pattern').length;

  // Check zero dashed data curves
  const dashedDataCurves = [];
  document.querySelectorAll('svg [data-role="data-curve"]').forEach((el, idx) => {
    const da = el.getAttribute('stroke-dasharray') || getComputedStyle(el).strokeDasharray;
    if (da && da !== 'none') dashedDataCurves.push(idx);
  });

  // Collect all visible SVG <text> bounding rects
  const texts = [];
  document.querySelectorAll('svg text').forEach((el) => {
    const txt = (el.textContent || '').trim();
    if (!txt) return;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return;
    texts.push({
      text: txt,
      left: r.left,
      right: r.right,
      top: r.top,
      bottom: r.bottom,
      role: el.getAttribute('data-role') || ''
    });
  });

  // Pairwise text overlap check with >= 2.5px clearance margin
  const pad = 1.25;
  const overlaps = [];
  for (let i = 0; i < texts.length; i++) {
    const a = texts[i];
    for (let j = i + 1; j < texts.length; j++) {
      const b = texts[j];
      if (
        (a.left - pad) < (b.right + pad) &&
        (b.left - pad) < (a.right + pad) &&
        (a.top - pad) < (b.bottom + pad) &&
        (b.top - pad) < (a.bottom + pad)
      ) {
        const dx = Math.max(0, Math.max(a.left - b.right, b.left - a.right));
        const dy = Math.max(0, Math.max(a.top - b.bottom, b.top - a.bottom));
        overlaps.push({ a: a.text, b: b.text, gap_x: +dx.toFixed(2), gap_y: +dy.toFixed(2) });
      }
    }
  }

  // Strict <svg viewBox> containment check for all SVG <text> & non-bleed shapes (NOT #canvas 1200px!)
  const clips = [];
  const tol = 0.75;
  for (const t of texts) {
    if (t.left < sRect.left - tol || t.right > sRect.right + tol || t.top < sRect.top - tol || t.bottom > sRect.bottom + tol) {
      clips.push({ text: t.text, rect: [+t.left.toFixed(1), +t.top.toFixed(1), +t.right.toFixed(1), +t.bottom.toFixed(1)], svgBox: [+sRect.left.toFixed(1), +sRect.top.toFixed(1), +sRect.right.toFixed(1), +sRect.bottom.toFixed(1)] });
    }
  }
  const shapeTol = 1.0;
  document.querySelectorAll('svg rect, svg circle, svg polygon, svg polyline, svg path, svg line').forEach((el) => {
    if (el.getAttribute('data-allow-bleed') === 'true') return;
    if (el.closest('defs')) return;
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return;
    if (r.left < sRect.left - shapeTol || r.right > sRect.right + shapeTol || r.top < sRect.top - shapeTol || r.bottom > sRect.bottom + shapeTol) {
      clips.push({ shape: el.tagName, rect: [+r.left.toFixed(1), +r.top.toFixed(1), +r.right.toFixed(1), +r.bottom.toFixed(1)], svgBox: [+sRect.left.toFixed(1), +sRect.top.toFixed(1), +sRect.right.toFixed(1), +sRect.bottom.toFixed(1)] });
    }
  });
  const boxes = {};
  document.querySelectorAll('svg [data-box-id]').forEach((el) => {
    boxes[el.getAttribute('data-box-id')] = el.getBoundingClientRect();
  });
  document.querySelectorAll('svg text[data-inside]').forEach((el) => {
    const bid = el.getAttribute('data-inside');
    const br = boxes[bid];
    if (!br) return;
    const tr = el.getBoundingClientRect();
    if (tr.left < br.left + 4 || tr.right > br.right - 4 || tr.top < br.top + 2 || tr.bottom > br.bottom - 2) {
      clips.push({ text: (el.textContent || '').trim(), box: bid, tr: [+tr.left.toFixed(1), +tr.right.toFixed(1)], br: [+br.left.toFixed(1), +br.right.toFixed(1)] });
    }
  });
  const footerEl = document.querySelector('.footer');
  if (footerEl) {
    const fr = footerEl.getBoundingClientRect();
    if (fr.bottom > cRect.bottom + 1.0) {
      clips.push({ text: 'FOOTER_BOTTOM_OVERFLOW', bottom: +fr.bottom.toFixed(1), canvasBottom: +cRect.bottom.toFixed(1) });
    }
  }

  const headlineText = Array.from(document.querySelectorAll('[data-copy-scope="headline"], [data-copy-scope="subtitle"], [data-role="panel-title"], [data-role="headline"], [data-role="subtitle"]'))
    .map(el => el.textContent || '')
    .join(' | ');
  const fullText = canvas.innerText + ' ' + texts.map(t => t.text).join(' ');

  return {
    fontsOk,
    patternCount,
    dashedDataCurves,
    textCount: texts.length,
    overlaps,
    clips,
    headlineText,
    fullText
  };
}
"""


def check_text_policy(headline_text: str, full_text: str, denylist: list[str]) -> list[str]:
    hits: list[str] = []
    for pat in BANNED_HEADLINE_PATTERNS:
        if re.search(pat, headline_text, flags=re.IGNORECASE):
            hits.append(f"banned_headline:{pat}")
    for pat in BANNED_GLOBAL_PATTERNS:
        if re.search(pat, full_text, flags=re.IGNORECASE):
            hits.append(f"banned_global:{pat}")
    for m in re.finditer(r"\b([0-9a-f]{8,40})\b", headline_text):
        tok = m.group(1)
        if any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok):
            hits.append(f"raw_sha_headline:{tok}")
    for m in re.finditer(r"\b([0-9a-f]{8,40})\b", full_text):
        tok = m.group(1)
        if tok in PUBLIC_COMMIT_ALLOWLIST:
            continue
        if any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok):
            hits.append(f"raw_sha_like:{tok}")
    low_full = full_text.lower()
    for term in denylist:
        if len(term) >= 3 and term.lower() in low_full:
            hits.append("denylist_hit")
            break
    return hits


def _sha256_file(path: Path) -> str:
    raw = path.read_bytes()
    if path.suffix.lower() in (".json", ".txt", ".md", ".html", ".py"):
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _png_meta_chunks(png_path: Path) -> list[str]:
    raw = png_path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return ["INVALID_PNG"]
    pos = 8
    found: list[str] = []
    while pos + 8 <= len(raw):
        ln = int.from_bytes(raw[pos : pos + 4], "big")
        ctype = raw[pos + 4 : pos + 8].decode("ascii", "replace")
        if ctype in ("tEXt", "iTXt", "zTXt", "eXIf", "tIME"):
            found.append(ctype)
        pos += 12 + ln
    return found


def verify_png_pixels(
    png_path: Path, expected_w: int, expected_h: int, ground_hex: str
) -> dict[str, Any]:
    with Image.open(png_path) as im:
        w, h = im.size
        mode = im.mode
        rgb_im = im.convert("RGBA")
        corners = [
            rgb_im.getpixel((0, 0)),
            rgb_im.getpixel((w - 1, 0)),
            rgb_im.getpixel((0, h - 1)),
            rgb_im.getpixel((w - 1, h - 1)),
        ]
    exp_rgb = hex_to_rgb(ground_hex)
    opaque_ok = all(c[3] == 255 for c in corners)
    ground_ok = all(c[:3] == exp_rgb for c in corners)
    meta_chunks = _png_meta_chunks(png_path)
    return {
        "width": w,
        "height": h,
        "mode": mode,
        "dim_ok": (w == expected_w and h == expected_h),
        "opaque_ok": opaque_ok,
        "ground_ok": ground_ok,
        "meta_chunk_count": len(meta_chunks),
        "sha256": _sha256_file(png_path),
    }


# ---------------------------------------------------------------------------
# Main Render Pipeline (17 Option-B Assets: Social Preview + 8 Dual-Theme Plates)
# ---------------------------------------------------------------------------
def build_specs() -> list[dict[str, Any]]:
    return [
        {"slug": "social", "filename": "strata-agx-social-preview.png", "theme": "dark", "fn": "social"},
        {"slug": "fig1", "filename": "fig1_ada_serving_scaling_dark.png", "theme": "dark", "fn": render_fig1},
        {"slug": "fig1", "filename": "fig1_ada_serving_scaling_light.png", "theme": "light", "fn": render_fig1},
        {"slug": "fig2", "filename": "fig2_multi_agent_stability_and_latency_dark.png", "theme": "dark", "fn": render_fig2},
        {"slug": "fig2", "filename": "fig2_multi_agent_stability_and_latency_light.png", "theme": "light", "fn": render_fig2},
        {"slug": "fig3", "filename": "fig3_ampere_workstation_dark.png", "theme": "dark", "fn": render_fig3},
        {"slug": "fig3", "filename": "fig3_ampere_workstation_light.png", "theme": "light", "fn": render_fig3},
        {"slug": "fig4", "filename": "fig4_quality_pareto_and_honesty_dark.png", "theme": "dark", "fn": render_fig4},
        {"slug": "fig4", "filename": "fig4_quality_pareto_and_honesty_light.png", "theme": "light", "fn": render_fig4},
        {"slug": "fig5", "filename": "fig5_reasoning_failure_tax_and_energy_dark.png", "theme": "dark", "fn": render_fig5},
        {"slug": "fig5", "filename": "fig5_reasoning_failure_tax_and_energy_light.png", "theme": "light", "fn": render_fig5},
        {"slug": "fig6", "filename": "fig6_terminal_bench_trajectories_dark.png", "theme": "dark", "fn": render_fig6},
        {"slug": "fig6", "filename": "fig6_terminal_bench_trajectories_light.png", "theme": "light", "fn": render_fig6},
        {"slug": "fig8", "filename": "fig8_engine_pipeline_architecture_dark.png", "theme": "dark", "fn": render_fig8},
        {"slug": "fig8", "filename": "fig8_engine_pipeline_architecture_light.png", "theme": "light", "fn": render_fig8},
        {"slug": "fig10", "filename": "fig10_community_gpu_scaling_dark.png", "theme": "dark", "fn": render_fig10},
        {"slug": "fig10", "filename": "fig10_community_gpu_scaling_light.png", "theme": "light", "fn": render_fig10},
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render Strata-AGX v3 Option-B Silicon Monograph showcase (17 PNGs, Q4_K_S + BF16 PLE)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for PNGs & manifest.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Optional comma-separated slugs (e.g. social,fig1,fig13).",
    )
    parser.add_argument("--community-scaling-json", type=Path, default=None)
    parser.add_argument("--frontier-teamwork-json", type=Path, default=None)
    parser.add_argument("--agentic-ttft-json", type=Path, default=None)
    args = parser.parse_args()

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    only_set = {s.strip() for s in args.only.split(",") if s.strip()}

    font_css = build_font_css()
    data = load_all_data(
        community_scaling_path=args.community_scaling_json,
        frontier_teamwork_path=args.frontier_teamwork_json,
        agentic_ttft_path=args.agentic_ttft_json,
    )
    denylist = load_privacy_denylist()
    all_specs = build_specs()
    specs = [s for s in all_specs if s["slug"] in only_set] if only_set else all_specs

    source_sha256s: dict[str, str] = {}
    override_paths = {
        "community_scaling_q4ks": args.community_scaling_json,
        "aime26_q4ks": args.frontier_teamwork_json,
        "agentic_ttft": args.agentic_ttft_json,
    }
    for key, rel in SOURCE_FILES.items():
        fp = override_paths.get(key) or (REPO_ROOT / rel)
        source_sha256s[rel] = _sha256_file(fp)

    manifest_items: list[dict[str, Any]] = []
    failures: list[str] = []
    ver_checks = {
        "fonts_verified_all": True,
        "opaque_ground_verified_all": True,
        "total_overlaps": 0,
        "total_clips": 0,
        "total_patterns": 0,
        "total_dashed_data_curves": 0,
        "total_policy_hits": 0,
        "total_meta_chunks": 0,
    }

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--font-render-hinting=none",
                "--disable-lcd-text",
                "--force-color-profile=srgb",
            ],
        )
        contexts: dict[int, Any] = {}
        pages: dict[int, Any] = {}

        try:
            for item in specs:
                theme = item["theme"]
                is_social = item["fn"] == "social"
                if is_social:
                    html_doc, css_w, css_h, dsf = render_social_preview(font_css, data)
                    render_dsf = 2
                else:
                    html_doc, css_w, css_h, dsf = item["fn"](font_css, theme, data)
                    render_dsf = dsf

                if render_dsf not in contexts:
                    ctx = browser.new_context(
                        viewport={"width": css_w, "height": css_h},
                        device_scale_factor=render_dsf,
                    )
                    contexts[render_dsf] = ctx
                    pages[render_dsf] = ctx.new_page()

                page = pages[render_dsf]
                page.set_viewport_size({"width": css_w, "height": css_h})
                page.set_content(html_doc, wait_until="load")
                page.evaluate("() => document.fonts.ready")

                dom = page.evaluate(DOM_VERIFY_JS)
                policy_hits = check_text_policy(dom["headlineText"], dom["fullText"], denylist)

                out_png = out_dir / item["filename"]
                if is_social:
                    tmp_2x = out_dir / f"._{item['filename']}.2x.tmp.png"
                    try:
                        page.locator("#canvas").screenshot(path=str(tmp_2x), omit_background=False)
                        with Image.open(tmp_2x) as im_2x:
                            im_1x = im_2x.convert("RGB").resize((css_w, css_h), Image.Resampling.LANCZOS)
                            im_1x.save(out_png, optimize=True)
                    finally:
                        if tmp_2x.exists():
                            tmp_2x.unlink()
                else:
                    page.locator("#canvas").screenshot(path=str(out_png), omit_background=False)

                exp_w, exp_h = css_w * dsf, css_h * dsf
                pix = verify_png_pixels(out_png, exp_w, exp_h, PALETTES[theme]["ground"])

                ok = (
                    dom["fontsOk"]
                    and dom["patternCount"] == 0
                    and len(dom["dashedDataCurves"]) == 0
                    and len(dom["overlaps"]) == 0
                    and len(dom["clips"]) == 0
                    and len(policy_hits) == 0
                    and pix["dim_ok"]
                    and pix["opaque_ok"]
                    and pix["ground_ok"]
                    and pix["meta_chunk_count"] == 0
                )

                status = "PASS" if ok else "FAIL"
                print(
                    f"[{status}] {item['filename']:50s} {pix['width']}x{pix['height']} "
                    f"fonts={dom['fontsOk']} overlaps={len(dom['overlaps'])} clips={len(dom['clips'])} "
                    f"policy={len(policy_hits)} meta={pix['meta_chunk_count']}"
                )
                if not ok:
                    failures.append(item["filename"])
                    if dom["overlaps"]:
                        for ov in dom["overlaps"][:8]:
                            print(f"       OVERLAP: {ov}")
                    if dom["clips"]:
                        for cl in dom["clips"][:8]:
                            print(f"       CLIP: {cl}")
                    if policy_hits:
                        print(f"       POLICY: {policy_hits}")
                    if not dom["fontsOk"]:
                        print("       FONT CHECK FAILED")
                    if not (pix["dim_ok"] and pix["opaque_ok"] and pix["ground_ok"] and pix["meta_chunk_count"] == 0):
                        print(f"       PIXEL CHECK FAILED: {pix}")

                ver_checks["fonts_verified_all"] = ver_checks["fonts_verified_all"] and bool(dom["fontsOk"])
                ver_checks["opaque_ground_verified_all"] = ver_checks["opaque_ground_verified_all"] and bool(pix["opaque_ok"] and pix["ground_ok"])
                ver_checks["total_overlaps"] += len(dom["overlaps"])
                ver_checks["total_clips"] += len(dom["clips"])
                ver_checks["total_patterns"] += int(dom["patternCount"])
                ver_checks["total_dashed_data_curves"] += len(dom["dashedDataCurves"])
                ver_checks["total_policy_hits"] += len(policy_hits)
                ver_checks["total_meta_chunks"] += int(pix["meta_chunk_count"])

                manifest_items.append(
                    {
                        "filename": item["filename"],
                        "slug": item["slug"],
                        "theme": theme,
                        "css_width": css_w,
                        "css_height": css_h,
                        "device_scale_factor": dsf,
                        "pixel_width": pix["width"],
                        "pixel_height": pix["height"],
                        "svg_text_count": dom["textCount"],
                        "sha256": pix["sha256"],
                    }
                )
        finally:
            for ctx in contexts.values():
                ctx.close()
            browser.close()

    manifest_path = out_dir / "showcase_manifest.json"
    final_assets = manifest_items
    existing_all_verified = True
    if only_set and manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_all_verified = bool(existing.get("all_verified", False))
            by_fn = {a["filename"]: a for a in existing.get("assets", []) if isinstance(a, dict) and "filename" in a}
            for a in manifest_items:
                by_fn[a["filename"]] = a
            canon_order = [s["filename"] for s in all_specs]
            final_assets = [by_fn[fn] for fn in canon_order if fn in by_fn]
            for fn, a in by_fn.items():
                if fn not in canon_order:
                    final_assets.append(a)
        except Exception:
            final_assets = manifest_items
            existing_all_verified = False

    all_ok = (
        len(failures) == 0
        and ver_checks["fonts_verified_all"]
        and ver_checks["opaque_ground_verified_all"]
        and ver_checks["total_overlaps"] == 0
        and ver_checks["total_clips"] == 0
        and ver_checks["total_patterns"] == 0
        and ver_checks["total_dashed_data_curves"] == 0
        and ver_checks["total_policy_hits"] == 0
        and ver_checks["total_meta_chunks"] == 0
        and (existing_all_verified if (only_set and len(final_assets) > len(manifest_items)) else True)
    )

    manifest = {
        "schema_version": "strata-agx-showcase-manifest/v3",
        "design_system": "Silicon Monograph",
        "fonts": ["Inter (SIL OFL 1.1)", "JetBrains Mono (SIL OFL 1.1)"],
        "palettes": PALETTES,
        "sources": list(SOURCE_FILES.values()),
        "source_sha256s": source_sha256s,
        "asset_count": len(final_assets),
        "all_verified": all_ok,
        "verification": ver_checks,
        "assets": final_assets,
    }
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as mf:
        mf.write(json.dumps(manifest, indent=2) + "\n")
    print(f"\nWrote {len(manifest_items)} rendered assets ({len(final_assets)} in manifest) to {out_dir.name} (failures={len(failures)})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
