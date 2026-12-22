#!/usr/bin/env python3
"""Strata-AGX Clean-Slate v3 "Silicon Monograph" Visual Showcase Renderer.

Generates 19 publication-grade PNG assets (1 Social Preview + 9 dual-theme
editorial plates) directly from sealed JSON receipts using parametric HTML5 +
precision inline SVG rendered via headless Chromium (Playwright) at 2x Retina.

Usage:
    python scripts/render_showcase_v3.py
    python scripts/render_showcase_v3.py --out-dir /path/to/staging
    python scripts/render_showcase_v3.py --only social,fig1,fig5
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
import random
import re
import sys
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
RESULTS_DIR = REPO_ROOT / "docs" / "results"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "assets"

# ---------------------------------------------------------------------------
# Audited Dual-Theme Color System (WCAG AA >= 4.5:1 & Machado CVD Verified)
# ---------------------------------------------------------------------------
PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "ground": "#FFFFFF",
        "surface": "#F6F8FA",
        "grid": "#E5E7EB",
        "rule_strong": "#CBD5E1",
        "ink_primary": "#111827",
        "ink_secondary": "#4B5563",
        "ink_muted": "#57606A",
        "strata_primary": "#047857",
        "strata_cobalt": "#1D4ED8",
        "signal_vermilion": "#C2410C",
        "ampere_ochre": "#9A5B00",
        "vanilla_neutral": "#526071",
    },
    "dark": {
        "ground": "#0D1117",
        "surface": "#161B22",
        "grid": "#21262D",
        "rule_strong": "#30363D",
        "ink_primary": "#F0F6FC",
        "ink_secondary": "#B1BAC4",
        "ink_muted": "#8B949E",
        "strata_primary": "#34D399",
        "strata_cobalt": "#60A5FA",
        "signal_vermilion": "#FB923C",
        "ampere_ochre": "#FBBF24",
        "vanilla_neutral": "#8B949E",
    },
}

SOURCE_FILES = {
    "prod_verified": "docs/results/2026-12-22/prod_verified_summary.json",
    "dual_rig": "docs/results/2026-12-21/dual_rig_showcase_summary.json",
    "token_eff": "docs/results/2026-12-21/token_efficiency_summary.json",
    "frontier_2026": "docs/results/2026-12-21/frontier_2026_reference.json",
    "wave3": "docs/results/2026-12-17/wave3_summary.json",
    "fair_bench": "docs/results/2026-12-14/fair_bench_summary.json",
    "qwen4": "docs/results/2026-12-13/qwen4_summary.json",
    "serving": "docs/results/2026-12-08/serving_summary.json",
    "frontier": "docs/results/2026-12-08/frontier_summary.json",
}
OPTIONAL_COMMUNITY_SCALING_REL = "docs/results/2026-12-22/community_scaling_summary.json"
OPTIONAL_FRONTIER_TEAMWORK_REL = "docs/results/2026-12-22/frontier_teamwork_summary.json"

# Banned hygiene / internal jargon strings in headlines, subtitles & panel titles
BANNED_HEADLINE_PATTERNS = [
    r"0\s*MiB\s*swap",
    r"VmSwap",
    r"600\s*MiB\s*floor",
    r"9\.8K\s*guardrail",
    r"reasoning-loop\s*guardrail",
    r"2\.5\s*GiB\s*display\s*reserve",
    r"300\s*W/GPU",
    r"0\.011\s*KL",
    r"zero\s*synthetic",
    r"zero\s*empty\s*cells",
    r"zero\s*missing\s*cells",
    r"zero\s*cross-rig",
    r"fixed\s*rescored",
    r"no\s*engine-induced\s*overthinking",
    r"\bAIPerf\b",
    r"\bBaseClone\b",
    r"\bW1\b",
    r"\bW2\b",
    r"\bW3\b",
    r"\bW4\b",
    r"\bt2_core\b",
    r"\bp3c\b",
    r"\b4D\+4P\b",
    r"\bunlocks?\b",
]

# Universal patterns forbidden anywhere in rendered output (including footers)
BANNED_GLOBAL_PATTERNS = [
    r"[A-Za-z]:\\Users\\",
    r"/home/[a-zA-Z0-9._-]+/",
    r"/mnt/c/Users/",
    r"\b192\.168\.\d+\.\d+\b",
    r"300\s*W/GPU",
    r"display\s*reserve",
    r"build-q4lite",
    r"\bphase-[123]\b",
    r"canary\s*error",
    r"Delta\s*V2",
    r"\bSLO\b",
    r"\bQPS\b",
]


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
        ("Instrument Sans", 400, "normal", "InstrumentSans-Regular.ttf"),
        ("Instrument Sans", 700, "normal", "InstrumentSans-Bold.ttf"),
        ("Instrument Sans", 400, "italic", "InstrumentSans-Italic.ttf"),
        ("IBM Plex Mono", 400, "normal", "IBMPlexMono-Regular.ttf"),
        ("IBM Plex Mono", 700, "normal", "IBMPlexMono-Bold.ttf"),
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
            f"  src: url('data:font/ttf;base64,{b64}') format('truetype');\n"
            f"}}"
        )
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# Statistical Helpers (Exact Paired Newcombe-Wilson Method 10)
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    den = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / den
    half = (z / den) * math.sqrt(p * (1.0 - p) / n + (z * z) / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def newcombe_paired_ci_pp(
    n11: int, n10: int, n01: int, n00: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Newcombe (1998) Method 10 paired difference 95% CI in percentage points."""
    total = n11 + n10 + n01 + n00
    m1, m0 = n11 + n10, n01 + n00
    r1, r0 = n11 + n01, n10 + n00
    p1, p2 = m1 / total, r1 / total
    theta = p1 - p2
    l1, u1 = wilson_ci(m1, total, z)
    l2, u2 = wilson_ci(r1, total, z)
    denom = m1 * m0 * r1 * r0
    if denom > 0:
        num = n11 * n00 - n10 * n01
        phi = (max(num - total / 2.0, 0.0) if num > 0 else num) / math.sqrt(denom)
    else:
        phi = 0.0
    dl = math.sqrt(
        max(0.0, (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    )
    dh = math.sqrt(
        max(0.0, (u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    )
    return max(-1.0, theta - dl) * 100.0, min(1.0, theta + dh) * 100.0


def fmt_half_up(val: float, decimals: int = 1) -> str:
    factor = 10 ** decimals
    rounded = math.floor(val * factor + 0.5 + 1e-9) / factor
    return f"{rounded:.{decimals}f}"


def fmt_k(val: float, decimals: int = 1) -> str:
    if val >= 1000.0:
        return f"{fmt_half_up(val / 1000.0, decimals)}K"
    return f"{int(math.floor(val + 0.5))}"


def fmt_int(val: float) -> str:
    return f"{int(round(val)):,}"


def parse_stall_count(reasons: list[str] | None) -> int:
    if not reasons:
        return 0
    for r in reasons:
        m = re.search(r"stall_events_gt_2s=(\d+)", r)
        if m:
            return int(m.group(1))
    return 0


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
    weight: int = 400,
    family: str = "Instrument Sans",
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
    style_parts = [
        f"font-family:'{family}',sans-serif" if family != "IBM Plex Mono" else "font-family:'IBM Plex Mono',monospace",
        f"font-size:{size:.2f}px",
        f"font-weight:{weight}",
    ]
    if italic:
        style_parts.append("font-style:italic")
    if family == "IBM Plex Mono":
        style_parts.append("font-variant-numeric:tabular-nums")
    if tracking:
        style_parts.append(f"letter-spacing:{tracking}")
    if word_spacing:
        style_parts.append(f"word-spacing:{word_spacing}")
    if halo_bg:
        style_parts.append(f"paint-order:stroke;stroke:{halo_bg};stroke-width:{halo_width:.1f}px;stroke-linejoin:round")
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
    """Single <text> element with multiple styled <tspan> runs (preserves exact spacing)."""
    parts = []
    for txt, st in spans:
        fam = st.get("family", "Instrument Sans")
        sz = st.get("size", 13.0)
        wt = st.get("weight", 400)
        fl = st.get("fill", "#000000")
        dx = st.get("dx")
        dy = st.get("dy")
        css = [
            f"font-family:'{fam}',monospace" if fam == "IBM Plex Mono" else f"font-family:'{fam}',sans-serif",
            f"font-size:{sz:.2f}px",
            f"font-weight:{wt}",
        ]
        if fam == "IBM Plex Mono":
            css.append("font-variant-numeric:tabular-nums")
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
        text_css.append(f"paint-order:stroke;stroke:{halo_bg};stroke-width:6px;stroke-linejoin:round")
    extra.append(f'style="{";".join(text_css)}"')
    if role:
        extra.append(f'data-role="{role}"')
    if inside:
        extra.append(f'data-inside="{inside}"')
    return f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" dominant-baseline="{baseline}" {" ".join(extra)}>{"".join(parts)}</text>'


def marker_circle(cx: float, cy: float, r: float, fill: str, stroke: str, sw: float = 1.5) -> str:
    return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" />'


def marker_square(cx: float, cy: float, size: float, fill: str, stroke: str, sw: float = 1.4) -> str:
    h = size / 2.0
    return f'<rect x="{cx - h:.2f}" y="{cy - h:.2f}" width="{size:.2f}" height="{size:.2f}" rx="1.0" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" />'


def marker_diamond(cx: float, cy: float, r: float, fill: str, stroke: str, sw: float = 1.4) -> str:
    pts = f"{cx:.2f},{cy - r:.2f} {cx + r:.2f},{cy:.2f} {cx:.2f},{cy + r:.2f} {cx - r:.2f},{cy:.2f}"
    return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" />'


def marker_triangle(cx: float, cy: float, r: float, fill: str, stroke: str, sw: float = 1.4) -> str:
    pts = f"{cx:.2f},{cy - r * 1.05:.2f} {cx + r * 0.98:.2f},{cy + r * 0.85:.2f} {cx - r * 0.98:.2f},{cy + r * 0.85:.2f}"
    return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" />'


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
    sub_ls = "0.005em" if theme == "dark" else "0"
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
  text-rendering: geometricPrecision;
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
  font-family: 'Instrument Sans', sans-serif;
  font-weight: 700;
  font-size: 25.5px;
  line-height: {hl_lh};
  letter-spacing: -0.02em;
  color: {p["ink_primary"]};
  text-wrap: balance;
  margin-bottom: 6px;
  flex-shrink: 0;
}}
.subtitle {{
  font-family: 'Instrument Sans', sans-serif;
  font-weight: 400;
  font-size: 14.5px;
  line-height: 1.40;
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
  font-family: 'Instrument Sans', sans-serif;
  font-weight: 400;
  font-size: 11.5px;
  line-height: 1.38;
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
) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for key, rel in SOURCE_FILES.items():
        fp = REPO_ROOT / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing sealed JSON source: {fp}")
        data[key] = json.loads(fp.read_text(encoding="utf-8"))
    cs_path = community_scaling_path if community_scaling_path is not None else (REPO_ROOT / OPTIONAL_COMMUNITY_SCALING_REL)
    if cs_path.exists():
        data["community_scaling"] = json.loads(cs_path.read_text(encoding="utf-8"))
    elif community_scaling_path is not None:
        raise FileNotFoundError(f"Missing community scaling JSON: {community_scaling_path}")
    ft_path = frontier_teamwork_path if frontier_teamwork_path is not None else (REPO_ROOT / OPTIONAL_FRONTIER_TEAMWORK_REL)
    if ft_path.exists():
        data["frontier_teamwork"] = json.loads(ft_path.read_text(encoding="utf-8"))
    elif frontier_teamwork_path is not None:
        raise FileNotFoundError(f"Missing frontier teamwork JSON: {frontier_teamwork_path}")
    return data


# ===========================================================================
# ARTIFACT SP: GitHub Social Preview (1280 x 640 Dark Monograph Cover)
# ===========================================================================
def render_social_preview(font_css: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    theme = "dark"
    p = PALETTES[theme]
    W, H = 1280, 640

    ada_p1 = data["dual_rig"]["rigs"]["ada"]["phase1"]
    ai1_rungs = ada_p1["A-I1"]["b1_cold_prefill"]["rungs"]
    av1_rungs = ada_p1["A-V1"]["b1_cold_prefill"]["rungs"]

    rung_order = ["4K", "8K", "16K", "32K", "64K", "128K", "256K", "320K"]
    xs_tok = [ai1_rungs[k]["target_tokens"] for k in rung_order]
    agx_vals = [ai1_rungs[k]["http_tok_s"] / 1000.0 for k in rung_order]
    van_pts = [
        (av1_rungs[k]["target_tokens"], av1_rungs[k]["http_tok_s"] / 1000.0)
        for k in rung_order
        if av1_rungs[k]["ok"] and av1_rungs[k]["http_tok_s"] is not None
    ]

    peak_agx_k = max(agx_vals)
    peak_agx_rung = rung_order[agx_vals.index(peak_agx_k)]
    van_at_peak_k = av1_rungs[peak_agx_rung]["http_tok_s"] / 1000.0
    prefill_mult = peak_agx_k / van_at_peak_k
    agx_320_k = ai1_rungs["320K"]["http_tok_s"] / 1000.0
    van_peak_k = max(v for _, v in van_pts)

    decode_16 = ada_p1["A-I1"]["b2_decode_512"]["c=16"]["agg_tok_s"]
    tb2 = data["token_eff"]["arms"]["A-I1"]["harbor_tb2"]
    tb2_pct = tb2["pass_rate"] * 100.0
    tb2_passed = tb2["n_solved"]
    tb2_total = tb2["n_total"]

    # Right-panel pure vector curve coordinates (in SVG 1280x640)
    px0, px1 = 744.0, 1196.0
    py0, py1 = 154.0, 514.0
    log_min = math.log2(4096.0)
    log_max = math.log2(327680.0)
    y_max = 60.0

    def sx(tok: float) -> float:
        return px0 + (math.log2(tok) - log_min) / (log_max - log_min) * (px1 - px0)

    def sy(kval: float) -> float:
        return py1 - (kval / y_max) * (py1 - py0)

    agx_xy = [(sx(t), sy(v)) for t, v in zip(xs_tok, agx_vals)]
    van_xy = [(sx(t), sy(v)) for t, v in van_pts]

    agx_path = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in agx_xy)
    area_path = (
        agx_path
        + f" L {agx_xy[-1][0]:.2f} {py1:.2f} L {agx_xy[0][0]:.2f} {py1:.2f} Z"
    )
    van_path = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in van_xy)

    x_128 = sx(131072.0)
    x_cliff = x_128 + 12.0
    x_band_right = 1230.0

    svg_parts: list[str] = [
        f"<defs>"
        f'<linearGradient id="spWash" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{p["strata_primary"]}" stop-opacity="0.22" />'
        f'<stop offset="100%" stop-color="{p["strata_primary"]}" stop-opacity="0.00" />'
        f"</linearGradient>"
        f"</defs>",
        # Top editorial rule + 64px Viridian register bar
        f'<line x1="56" y1="44" x2="1224" y2="44" stroke="{p["rule_strong"]}" stroke-width="1.5" />',
        f'<rect x="56" y="42.5" width="64" height="3.5" fill="{p["strata_primary"]}" />',
        # Official Strata 3-bar SVG mark (exact 26:38:26 proportions from strata-lockup-dark.svg)
        f'<g transform="translate(56, 78)">'
        f'<rect x="9" y="0" width="34" height="9" rx="4.5" fill="{p["ink_primary"]}" />'
        f'<rect x="0" y="15" width="52" height="9" rx="4.5" fill="{p["strata_primary"]}" />'
        f'<rect x="9" y="30" width="34" height="9" rx="4.5" fill="{p["ink_primary"]}" />'
        f"</g>",
        # Solid wordmark (ZERO gradient text)
        svg_text(
            54,
            214,
            "Strata-AGX",
            fill=p["ink_primary"],
            size=76,
            weight=700,
            tracking="-0.03em",
            role="headline",
        ),
        # Thesis statement
        svg_text(
            56,
            268,
            "Multi-GPU CUDA serving for Ada & Ampere",
            fill=p["ink_secondary"],
            size=25,
            weight=400,
            role="subtitle",
        ),
        svg_text(
            56,
            306,
            "4× RTX 4090 (sm_89)  and  2× RTX 3090 (sm_86)",
            fill=p["ink_muted"],
            size=17,
            weight=400,
            family="IBM Plex Mono",
        ),
        # Hairline horizontal divider above unboxed proof columns
        f'<line x1="56" y1="364" x2="664" y2="364" stroke="{p["grid"]}" stroke-width="1.5" />',
        # 3 Unboxed typographic proof columns
        svg_text(56, 444, f"{peak_agx_k:.1f}K", fill=p["strata_primary"], size=44, weight=700, family="IBM Plex Mono"),
        svg_text(56, 480, "cold prefill tok/s", fill=p["ink_primary"], size=17, weight=700),
        svg_text(56, 506, f"{prefill_mult:.2f}× vs. Vanilla at 64K", fill=p["ink_muted"], size=16, weight=400),

        svg_text(274, 444, fmt_int(decode_16), fill=p["ink_primary"], size=44, weight=700, family="IBM Plex Mono"),
        svg_text(274, 480, "16-agent decode", fill=p["ink_primary"], size=17, weight=700),
        svg_text(274, 506, "tok/s on 4× 4090", fill=p["ink_muted"], size=16, weight=400),

        svg_text(486, 444, f"{tb2_pct:.1f}%", fill=p["ink_primary"], size=44, weight=700, family="IBM Plex Mono"),
        svg_text(486, 480, "Terminal-Bench 2.0", fill=p["ink_primary"], size=17, weight=700),
        svg_text(486, 506, f"{tb2_passed}/{tb2_total} Docker tasks", fill=p["ink_muted"], size=16, weight=400),

        # Quiet footer anchor on left
        svg_text(
            56,
            586,
            "Open-source C++/CUDA engine  —  Qwen4-35B-A3B & Qwen3.8-125B",
            fill=p["ink_muted"],
            size=15,
            weight=400,
        ),
        # Vertical separator between editorial spine and right data silhouette
        f'<line x1="706" y1="84" x2="706" y2="582" stroke="{p["grid"]}" stroke-width="1.5" />',
        # Right data panel title
        svg_text(
            px0,
            106,
            "Cold prefill scaling on 4× RTX 4090",
            fill=p["ink_secondary"],
            size=19,
            weight=700,
        ),
        # Shaded cliff zone right of 128K
        f'<rect x="{x_cliff:.2f}" y="{py0:.2f}" width="{x_band_right - x_cliff:.2f}" height="{py1 - py0:.2f}" fill="{p["surface"]}" />',
        f'<line x1="{x_cliff:.2f}" y1="{py0:.2f}" x2="{x_cliff:.2f}" y2="{py1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.5" stroke-dasharray="5 4" data-role="ref-line" />',
        # Minimal horizontal gridlines (20K, 40K) + baseline
        f'<line x1="{px0:.2f}" y1="{sy(20):.2f}" x2="{x_band_right:.2f}" y2="{sy(20):.2f}" stroke="{p["grid"]}" stroke-width="1" />',
        f'<line x1="{px0:.2f}" y1="{sy(40):.2f}" x2="{x_band_right:.2f}" y2="{sy(40):.2f}" stroke="{p["grid"]}" stroke-width="1" />',
        f'<line x1="{px0:.2f}" y1="{py1:.2f}" x2="{x_band_right:.2f}" y2="{py1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.5" />',
        # Area wash & data curves (NO stroke-dasharray on data curves!)
        f'<path d="{area_path}" fill="url(#spWash)" />',
        f'<path d="{van_path}" fill="none" stroke="{p["vanilla_neutral"]}" stroke-width="2.4" data-role="data-curve" />',
        f'<path d="{agx_path}" fill="none" stroke="{p["strata_primary"]}" stroke-width="4.2" data-role="data-curve" />',
    ]

    # Markers
    for x, y in van_xy:
        svg_parts.append(marker_circle(x, y, 4.8, p["ground"], p["vanilla_neutral"], 2.2))
    for x, y in agx_xy:
        svg_parts.append(marker_circle(x, y, 5.6, p["strata_primary"], p["ground"], 2.0))

    # Crisp large direct labels (readable at thumbnail width!)
    x_64, y_64 = sx(65536.0), sy(peak_agx_k)
    x_320, y_320 = sx(327680.0), sy(agx_320_k)
    x_128_v, y_128_v = van_xy[-1]

    # Peak 52.4K label above 64K
    svg_parts.append(
        svg_mixed_text(
            x_64 - 16,
            y_64 - 24,
            [
                (f"{peak_agx_k:.1f}K ", {"family": "IBM Plex Mono", "size": 24, "weight": 700, "fill": p["strata_primary"]}),
                ("Strata-AGX", {"family": "Instrument Sans", "size": 17, "weight": 700, "fill": p["strata_primary"]}),
            ],
            anchor="middle",
        )
    )
    svg_parts.append(
        f'<line x1="{x_64:.2f}" y1="{y_64 - 8:.2f}" x2="{x_64:.2f}" y2="{y_64 - 18:.2f}" stroke="{p["strata_primary"]}" stroke-width="1.5" />'
    )

    # 320K endpoint label centered cleanly INSIDE the cliff band below 320K dot (never crosses dashed border!)
    cx_cliff = (x_cliff + x_band_right) / 2.0
    svg_parts.append(
        svg_text(
            cx_cliff,
            y_320 + 30,
            f"{agx_320_k:.1f}K",
            fill=p["strata_primary"],
            size=19,
            weight=700,
            family="IBM Plex Mono",
            anchor="middle",
        )
    )
    svg_parts.append(
        svg_text(
            cx_cliff,
            y_320 + 54,
            "@ 320K",
            fill=p["strata_primary"],
            size=15.5,
            weight=400,
            family="IBM Plex Mono",
            anchor="middle",
        )
    )

    # Vanilla 21.0K label above 128K Vanilla endpoint
    svg_parts.append(
        svg_mixed_text(
            x_128_v - 4,
            y_128_v - 18,
            [
                (f"{van_peak_k:.1f}K ", {"family": "IBM Plex Mono", "size": 19, "weight": 700, "fill": p["vanilla_neutral"]}),
                ("Vanilla", {"family": "Instrument Sans", "size": 16, "weight": 400, "fill": p["vanilla_neutral"]}),
            ],
            anchor="end",
        )
    )

    # Quiet cliff annotation strictly inside shaded band (y ~ 16K -> empty whitespace)
    svg_parts.append(
        svg_text(cx_cliff, sy(16.8), "Vanilla fails", fill=p["ink_secondary"], size=15.5, weight=700, anchor="middle")
    )
    svg_parts.append(
        svg_text(cx_cliff, sy(11.4), "past 128K", fill=p["ink_muted"], size=14.8, weight=400, anchor="middle")
    )

    # Crisp x-axis labels (4K, 64K, 128K, 256K, 320K — 256K & 320K offset cleanly from exact log2 ticks)
    for lbl, tok in [("4K", 4096), ("64K", 65536), ("128K", 131072), ("256K", 262144), ("320K", 327680)]:
        xx = sx(tok)
        svg_parts.append(
            f'<line x1="{xx:.2f}" y1="{py1:.2f}" x2="{xx:.2f}" y2="{py1 + 6:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.5" />'
        )
        if lbl == "256K":
            svg_parts.append(
                svg_text(xx - 4, py1 + 26, lbl, fill=p["ink_muted"], size=14.5, weight=400, family="IBM Plex Mono", anchor="end")
            )
        elif lbl == "320K":
            svg_parts.append(
                svg_text(xx + 2, py1 + 26, lbl, fill=p["ink_muted"], size=14.5, weight=400, family="IBM Plex Mono", anchor="middle")
            )
        else:
            svg_parts.append(
                svg_text(xx, py1 + 26, lbl, fill=p["ink_muted"], size=15, weight=400, family="IBM Plex Mono", anchor="middle")
            )
    svg_parts.append(
        svg_text((px0 + px1) / 2.0, py1 + 54, "Prompt length (tokens, log2)", fill=p["ink_muted"], size=15, weight=400, anchor="middle")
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
  text-rendering: geometricPrecision;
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
# FIGURE 1: Ada 4x RTX 4090 Serving Scaling & Context Cliff (1200 x 540)
# ===========================================================================
def render_fig1(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 540
    svg_h = 376

    ada_p1 = data["dual_rig"]["rigs"]["ada"]["phase1"]
    rung_order = ["4K", "8K", "16K", "32K", "64K", "128K", "256K", "320K"]
    ai1_r = ada_p1["A-I1"]["b1_cold_prefill"]["rungs"]
    aq1_r = ada_p1["A-Q1"]["b1_cold_prefill"]["rungs"]
    av1_r = ada_p1["A-V1"]["b1_cold_prefill"]["rungs"]

    ai1_pref = [(ai1_r[k]["target_tokens"], ai1_r[k]["http_tok_s"] / 1000.0) for k in rung_order]
    aq1_pref = [(aq1_r[k]["target_tokens"], aq1_r[k]["http_tok_s"] / 1000.0) for k in rung_order]
    av1_pref = [
        (av1_r[k]["target_tokens"], av1_r[k]["http_tok_s"] / 1000.0)
        for k in rung_order
        if av1_r[k]["ok"] and av1_r[k]["http_tok_s"] is not None
    ]

    peak_ai1 = max(v for _, v in ai1_pref)
    peak_mult = (ai1_r["64K"]["http_tok_s"]) / (av1_r["64K"]["http_tok_s"])

    concs = ["c=1", "c=4", "c=8", "c=16"]
    ai1_dec = [ada_p1["A-I1"]["b2_decode_512"][c]["agg_tok_s"] for c in concs]
    aq1_dec = [ada_p1["A-Q1"]["b2_decode_512"][c]["agg_tok_s"] for c in concs]
    av1_dec = [ada_p1["A-V1"]["b2_decode_512"][c]["agg_tok_s"] for c in concs]
    av2_dec_16 = ada_p1["A-V2"]["b2_decode_512"]["c=16"]["agg_tok_s"]

    solo_mult = ai1_dec[0] / av1_dec[0]
    c16_ai1_mult = ai1_dec[-1] / av1_dec[-1]
    c16_aq1_mult = aq1_dec[-1] / av1_dec[-1]
    c16_aq1_same_quant = aq1_dec[-1] / av2_dec_16
    per_agent = ada_p1["A-I1"]["b2_decode_512"]["c=16"]["per_user_tok_s"]
    ptok_256k = ai1_r["256K"]["prompt_tokens_median"]

    headline = (
        f"Strata-AGX hits {peak_ai1:.1f}K tok/s cold prefill and scales to "
        f"{fmt_int(ai1_dec[-1])} tok/s across 16 agents"
    )
    subtitle = (
        "Matched Qwen4-35B-A3B 3-bit weights on 4× RTX 4090 (96 GiB): 512K resident context "
        "on Strata-AGX versus Upstream Vanilla's 320K safe ceiling."
    )
    footer = (
        f"Source: Verified 4× RTX 4090 gateway suite (2026-12-21). Cold prefill runs with 0% prefix cache; "
        f"the 256K synthetic target expands to ~{ptok_256k / 1000.0:.0f}K tokens (past Vanilla's 320K cap). "
        f"Decode: 512 output tokens/stream (same-quant Q3_K_XXS vs. Vanilla Q3_K = {c16_aq1_same_quant:.2f}×)."
    )

    svg: list[str] = [
        f"<defs>"
        f'<linearGradient id="f1Wash" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{p["strata_primary"]}" stop-opacity="0.11" />'
        f'<stop offset="100%" stop-color="{p["strata_primary"]}" stop-opacity="0.00" />'
        f"</linearGradient>"
        f"</defs>"
    ]

    # ---- LEFT PANEL: Cold Prefill (0..626; plot 42..486; label gutter 502..626) ----
    lx0, lx1 = 42.0, 486.0
    py0, py1 = 44.0, 322.0
    log_min, log_max = math.log2(4096.0), math.log2(327680.0)

    def lsx(tok: float) -> float:
        return lx0 + (math.log2(tok) - log_min) / (log_max - log_min) * (lx1 - lx0)

    def lsy(kval: float) -> float:
        return py1 - (kval / 60.0) * (py1 - py0)

    svg.append(
        svg_text(0, 18, "Cold prompt processing (K tok/s, 0% prefix cache)", fill=p["ink_primary"], size=15.5, weight=700, tracking="-0.01em", role="panel-title")
    )

    # Shaded Vanilla failure cliff zone (right of 128K with generous inner margin for 3-line cliff note)
    x_cliff = lsx(131072.0) + 14.0
    x_band_r = lx1 + 16.0
    svg.append(
        f'<rect x="{x_cliff:.2f}" y="{py0:.2f}" width="{x_band_r - x_cliff:.2f}" height="{py1 - py0:.2f}" fill="{p["surface"]}" />'
    )
    svg.append(
        f'<line x1="{x_cliff:.2f}" y1="{py0:.2f}" x2="{x_cliff:.2f}" y2="{py1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" stroke-dasharray="4 3" data-role="ref-line" />'
    )

    # Horizontal gridlines & y ticks
    for yv in [0, 10, 20, 30, 40, 50, 60]:
        yy = lsy(yv)
        sw = 1.5 if yv == 0 else 1.0
        col = p["rule_strong"] if yv == 0 else p["grid"]
        svg.append(f'<line x1="{lx0:.2f}" y1="{yy:.2f}" x2="{x_band_r:.2f}" y2="{yy:.2f}" stroke="{col}" stroke-width="{sw}" />')
        svg.append(svg_text(lx0 - 10, yy, f"{yv}", fill=p["ink_muted"], size=12, family="IBM Plex Mono", anchor="end", baseline="central"))

    # X ticks (all real log2 rungs labeled cleanly; 256K & 320K gently offset to prevent collision)
    for k in rung_order:
        xx = lsx(ai1_r[k]["target_tokens"])
        svg.append(f'<line x1="{xx:.2f}" y1="{py1:.2f}" x2="{xx:.2f}" y2="{py1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
        if k == "256K":
            svg.append(svg_text(xx - 4, py1 + 21, k, fill=p["ink_muted"], size=11.5, family="IBM Plex Mono", anchor="end"))
        elif k == "320K":
            svg.append(svg_text(xx + 4, py1 + 21, k, fill=p["ink_muted"], size=11.5, family="IBM Plex Mono", anchor="start"))
        else:
            svg.append(svg_text(xx, py1 + 21, k, fill=p["ink_muted"], size=12, family="IBM Plex Mono", anchor="middle"))
    svg.append(svg_text((lx0 + lx1) / 2.0, py1 + 44, "Target prompt length (tokens, log2 scale)", fill=p["ink_secondary"], size=12.5, anchor="middle"))

    # Curves
    ai1_xy = [(lsx(t), lsy(v)) for t, v in ai1_pref]
    aq1_xy = [(lsx(t), lsy(v)) for t, v in aq1_pref]
    av1_xy = [(lsx(t), lsy(v)) for t, v in av1_pref]

    p_ai1 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in ai1_xy)
    p_aq1 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in aq1_xy)
    p_av1 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in av1_xy)
    p_wash = p_ai1 + f" L {ai1_xy[-1][0]:.2f} {py1:.2f} L {ai1_xy[0][0]:.2f} {py1:.2f} Z"

    svg.append(f'<path d="{p_wash}" fill="url(#f1Wash)" />')
    svg.append(f'<path d="{p_av1}" fill="none" stroke="{p["vanilla_neutral"]}" stroke-width="1.7" data-role="data-curve" />')
    svg.append(f'<path d="{p_aq1}" fill="none" stroke="{p["strata_cobalt"]}" stroke-width="2.1" data-role="data-curve" />')
    svg.append(f'<path d="{p_ai1}" fill="none" stroke="{p["strata_primary"]}" stroke-width="2.8" data-role="data-curve" />')

    for x, y in av1_xy:
        svg.append(marker_circle(x, y, 4.0, p["ground"], p["vanilla_neutral"], 1.8))
    for x, y in aq1_xy:
        svg.append(marker_square(x, y, 7.0, p["strata_cobalt"], p["ground"], 1.3))
    for x, y in ai1_xy:
        svg.append(marker_circle(x, y, 4.5, p["strata_primary"], p["ground"], 1.6))

    # Open peak tag above 64K (no box, 10px vertical hairline)
    x64, y64 = ai1_xy[4]
    svg.append(f'<line x1="{x64:.2f}" y1="{y64 - 7:.2f}" x2="{x64:.2f}" y2="{y64 - 17:.2f}" stroke="{p["strata_primary"]}" stroke-width="1.2" />')
    svg.append(
        svg_mixed_text(
            x64,
            y64 - 22,
            [
                (f"{peak_ai1:.1f}K ", {"family": "IBM Plex Mono", "size": 13, "weight": 700, "fill": p["strata_primary"]}),
                (f"({peak_mult:.2f}×)", {"family": "IBM Plex Mono", "size": 12, "weight": 400, "fill": p["strata_primary"]}),
            ],
            anchor="middle",
        )
    )

    # Direct right-edge series labels (spaced apart cleanly to avoid overlap)
    lx_lbl = x_band_r + 10
    y_ai1_end = ai1_xy[-1][1] - 6
    y_aq1_end = aq1_xy[-1][1] + 10
    svg.append(
        svg_mixed_text(
            lx_lbl,
            y_ai1_end,
            [
                (f"{ai1_pref[-1][1]:.1f}K ", {"family": "IBM Plex Mono", "size": 13, "weight": 700, "fill": p["strata_primary"]}),
                ("IQ3_XXS", {"family": "Instrument Sans", "size": 12.5, "weight": 700, "fill": p["strata_primary"]}),
            ],
            baseline="central",
        )
    )
    svg.append(
        svg_mixed_text(
            lx_lbl,
            y_aq1_end,
            [
                (f"{aq1_pref[-1][1]:.1f}K ", {"family": "IBM Plex Mono", "size": 13, "weight": 700, "fill": p["strata_cobalt"]}),
                ("Q3_K_XXS", {"family": "Instrument Sans", "size": 12.5, "weight": 700, "fill": p["strata_cobalt"]}),
            ],
            baseline="central",
        )
    )

    # Vanilla direct label at 128K (clean whitespace between 21K and 45K!)
    vx_end, vy_end = av1_xy[-1]
    svg.append(
        svg_mixed_text(
            vx_end - 4,
            vy_end - 16,
            [
                (f"{av1_pref[-1][1]:.1f}K ", {"family": "IBM Plex Mono", "size": 12.5, "weight": 700, "fill": p["vanilla_neutral"]}),
                ("Vanilla IQ3", {"family": "Instrument Sans", "size": 12, "weight": 400, "fill": p["vanilla_neutral"]}),
            ],
            anchor="end",
        )
    )

    # Cliff text strictly inside empty lower region of shaded band
    cx_cliff = (x_cliff + x_band_r) / 2.0
    svg.append(svg_text(cx_cliff, lsy(20.5), "Vanilla fails", fill=p["ink_muted"], size=11.0, weight=700, anchor="middle"))
    svg.append(svg_text(cx_cliff, lsy(16.0), "256K & 320K", fill=p["ink_muted"], size=10.8, family="IBM Plex Mono", anchor="middle"))
    svg.append(svg_text(cx_cliff, lsy(11.8), "(320K cap)", fill=p["ink_muted"], size=10.8, anchor="middle"))

    # ---- RIGHT PANEL: Multi-Agent Decode (654..1112; plot 704..920; label gutter 934..1112) ----
    rx0, rx1 = 704.0, 920.0
    svg.append(
        svg_text(654, 18, "Multi-agent decode (tok/s, 512 out)", fill=p["ink_primary"], size=15.5, weight=700, tracking="-0.01em", role="panel-title")
    )

    def rsy(val: float) -> float:
        return py1 - (val / 3000.0) * (py1 - py0)

    r_xs = [rx0 + 16.0 + i * (rx1 - rx0 - 18.0) / 3.0 for i in range(4)]

    for yv in [0, 500, 1000, 1500, 2000, 2500, 3000]:
        yy = rsy(yv)
        sw = 1.5 if yv == 0 else 1.0
        col = p["rule_strong"] if yv == 0 else p["grid"]
        svg.append(f'<line x1="{rx0:.2f}" y1="{yy:.2f}" x2="{rx1 + 8:.2f}" y2="{yy:.2f}" stroke="{col}" stroke-width="{sw}" />')
        svg.append(svg_text(rx0 - 12, yy, f"{yv:,}", fill=p["ink_muted"], size=12, family="IBM Plex Mono", anchor="end", baseline="central"))

    for xx, clbl in zip(r_xs, concs):
        svg.append(f'<line x1="{xx:.2f}" y1="{py1:.2f}" x2="{xx:.2f}" y2="{py1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
        svg.append(svg_text(xx, py1 + 21, clbl, fill=p["ink_muted"], size=12, family="IBM Plex Mono", anchor="middle"))
    svg.append(svg_text((rx0 + rx1) / 2.0, py1 + 44, "Concurrent agent streams", fill=p["ink_secondary"], size=12.5, anchor="middle"))

    d_ai1 = [(x, rsy(v)) for x, v in zip(r_xs, ai1_dec)]
    d_aq1 = [(x, rsy(v)) for x, v in zip(r_xs, aq1_dec)]
    d_av1 = [(x, rsy(v)) for x, v in zip(r_xs, av1_dec)]

    dp_ai1 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in d_ai1)
    dp_aq1 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in d_aq1)
    dp_av1 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in d_av1)
    dp_wash = dp_ai1 + f" L {d_ai1[-1][0]:.2f} {py1:.2f} L {d_ai1[0][0]:.2f} {py1:.2f} Z"

    svg.append(f'<path d="{dp_wash}" fill="url(#f1Wash)" />')
    svg.append(f'<path d="{dp_av1}" fill="none" stroke="{p["vanilla_neutral"]}" stroke-width="1.7" data-role="data-curve" />')
    svg.append(f'<path d="{dp_aq1}" fill="none" stroke="{p["strata_cobalt"]}" stroke-width="2.1" data-role="data-curve" />')
    svg.append(f'<path d="{dp_ai1}" fill="none" stroke="{p["strata_primary"]}" stroke-width="2.8" data-role="data-curve" />')

    for x, y in d_av1:
        svg.append(marker_circle(x, y, 4.0, p["ground"], p["vanilla_neutral"], 1.8))
    for x, y in d_aq1:
        svg.append(marker_square(x, y, 7.0, p["strata_cobalt"], p["ground"], 1.3))
    for x, y in d_ai1:
        svg.append(marker_circle(x, y, 4.5, p["strata_primary"], p["ground"], 1.6))

    # Open solo note placed high in clean whitespace around y=1,550 with vertical leader down to c=1 (zero touch with curves!)
    sx1, sy1 = d_ai1[0]
    y_solo_bot = rsy(1480.0)
    svg.append(f'<line x1="{sx1:.2f}" y1="{sy1 - 8:.2f}" x2="{sx1:.2f}" y2="{y_solo_bot + 10:.2f}" stroke="{p["strata_primary"]}" stroke-opacity="0.72" stroke-width="1.2" />')
    svg.append(svg_text(sx1 - 6, y_solo_bot - 14, f"{ai1_dec[0]:.0f} tok/s", fill=p["strata_primary"], size=12.5, weight=700, family="IBM Plex Mono", anchor="start"))
    svg.append(svg_text(sx1 - 6, y_solo_bot + 4, f"({solo_mult:.2f}× solo)", fill=p["strata_primary"], size=11.5, weight=400, anchor="start"))

    # Direct right-edge series endpoints (spread cleanly with >= 4px vertical clearance)
    rx_lbl = rx1 + 14
    y_d1 = d_ai1[-1][1] - 14
    y_d2 = d_aq1[-1][1] + 12
    y_d3 = d_av1[-1][1] - 2

    svg.append(
        svg_mixed_text(
            rx_lbl,
            y_d1,
            [
                (f"{fmt_int(ai1_dec[-1])} ", {"family": "IBM Plex Mono", "size": 13.5, "weight": 700, "fill": p["strata_primary"]}),
                (f"({c16_ai1_mult:.2f}×)", {"family": "IBM Plex Mono", "size": 12, "weight": 400, "fill": p["strata_primary"]}),
            ],
            baseline="central",
        )
    )
    svg.append(
        svg_mixed_text(
            rx_lbl,
            y_d1 + 20,
            [
                ("IQ3_XXS", {"size": 11.5, "fill": p["ink_secondary"]}),
                ("·", {"size": 11.5, "fill": p["ink_muted"], "dx": "4"}),
                (f"{per_agent:.0f} tok/s per agent", {"size": 11.5, "fill": p["ink_secondary"], "dx": "4"}),
            ],
            baseline="central",
        )
    )

    svg.append(
        svg_mixed_text(
            rx_lbl,
            y_d2 + 8,
            [
                (f"{fmt_int(aq1_dec[-1])} ", {"family": "IBM Plex Mono", "size": 13, "weight": 700, "fill": p["strata_cobalt"]}),
                (f"({c16_aq1_mult:.2f}×)", {"family": "IBM Plex Mono", "size": 12, "weight": 400, "fill": p["strata_cobalt"]}),
            ],
            baseline="central",
        )
    )
    svg.append(
        svg_mixed_text(
            rx_lbl,
            y_d2 + 28,
            [
                ("Q3_K_XXS", {"size": 11.5, "fill": p["ink_secondary"]}),
                ("·", {"size": 11.5, "fill": p["ink_muted"], "dx": "4"}),
                ("vs. Vanilla IQ3", {"size": 11.5, "fill": p["ink_secondary"], "dx": "4"}),
            ],
            baseline="central",
        )
    )

    svg.append(
        svg_mixed_text(
            rx_lbl,
            y_d3,
            [
                (f"{fmt_int(av1_dec[-1])} ", {"family": "IBM Plex Mono", "size": 13, "weight": 700, "fill": p["vanilla_neutral"]}),
                ("Vanilla", {"family": "Instrument Sans", "size": 12, "weight": 400, "fill": p["vanilla_neutral"]}),
            ],
            baseline="central",
        )
    )
    svg.append(svg_text(rx_lbl, y_d3 + 20, "IQ3_XXS baseline", fill=p["ink_muted"], size=11.5, baseline="central"))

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
# FIGURE 2: 16-Agent Async Chaos Stability & Tail-Latency Compression (1200 x 560)
# ===========================================================================
def render_fig2(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 566
    svg_h = 406

    ada_p1 = data["dual_rig"]["rigs"]["ada"]["phase1"]
    arms_chaos = [
        ("Strata-AGX (IQ3_XXS)", "A-I1", p["strata_primary"], "pass", "0 stalls — Async PASS*"),
        ("Strata-AGX (IQ3 + BF16 PLE + LoRA)", "A-I4", p["strata_cobalt"], "pass", "0 stalls — Async & Burst PASS"),
        ("Strata-AGX (Q3_K_XXS)", "A-Q1", p["strata_cobalt"], "pass", "0 stalls — Async & Burst PASS"),
        ("Upstream Vanilla (IQ3_XXS)", "A-V1", p["signal_vermilion"], "vanilla", ""),
        ("Upstream Vanilla (Q3_K_XXS)", "A-V2", p["signal_vermilion"], "vanilla", ""),
    ]

    # Exact latency values at c=16 from sealed JSON
    ttft_v1 = ada_p1["A-V1"]["b2_decode_512"]["c=16"]["ttft_p95_ms"]
    ttft_i1 = ada_p1["A-I1"]["b2_decode_512"]["c=16"]["ttft_p95_ms"]
    ttft_v2 = ada_p1["A-V2"]["b2_decode_512"]["c=16"]["ttft_p95_ms"]
    ttft_q1 = ada_p1["A-Q1"]["b2_decode_512"]["c=16"]["ttft_p95_ms"]
    ttft_i4 = ada_p1["A-I4"]["b2_decode_512"]["c=16"]["ttft_p95_ms"]

    itl_v1 = ada_p1["A-V1"]["b2_decode_512"]["c=16"]["itl_p95_ms"]
    itl_i1 = ada_p1["A-I1"]["b2_decode_512"]["c=16"]["itl_p95_ms"]
    itl_v2 = ada_p1["A-V2"]["b2_decode_512"]["c=16"]["itl_p95_ms"]
    itl_q1 = ada_p1["A-Q1"]["b2_decode_512"]["c=16"]["itl_p95_ms"]
    itl_i4 = ada_p1["A-I4"]["b2_decode_512"]["c=16"]["itl_p95_ms"]

    ttft_i1_pct = (ttft_i1 - ttft_v1) / ttft_v1 * 100.0
    ttft_q1_pct = (ttft_q1 - ttft_v2) / ttft_v2 * 100.0
    itl_i1_pct = (itl_i1 - itl_v1) / itl_v1 * 100.0
    itl_q1_pct = (itl_q1 - itl_v2) / itl_v2 * 100.0

    headline = "Zero multi-agent stalls and sub-10 ms inter-token tail latency at 16 concurrent streams"
    subtitle = (
        f"16-agent async chaos (top) and 512-token p95 tail latency for non-LoRA arms "
        f"(bottom; unfused LoRA: {fmt_int(ttft_i4)} ms TTFT, {itl_i4:.1f} ms ITL)."
    )
    footer = (
        "Source: 4× RTX 4090 async chaos & steady-state decode suites (2026-12-21). "
        "Stall = pause > 2 s. *IQ3_XXS passed async chaos (0 stalls); 1 corrupted burst response."
    )

    svg: list[str] = []

    # ---- TOP TIER: Horizontal Zero-Origin Lollipop Chart (y=0..196) ----
    svg.append(
        svg_text(0, 16, "16-agent chaos stress: stall events > 2 seconds (lower is better; 0 = PASS)", fill=p["ink_primary"], size=15.0, weight=700, tracking="-0.01em", role="panel-title")
    )
    # Understated inline marker key top-right
    svg.append(
        svg_mixed_text(
            1112,
            16,
            [
                ("● ", {"size": 12, "fill": p["signal_vermilion"]}),
                ("Realistic async chaos    ", {"size": 12, "fill": p["ink_secondary"]}),
                ("◆ ", {"size": 12, "fill": p["signal_vermilion"]}),
                ("Burst chaos", {"size": 12, "fill": p["ink_secondary"]}),
            ],
            anchor="end",
        )
    )

    tx0, tx1 = 276.0, 968.0
    ty_top = 40.0
    row_h = 31.0

    def csx(val: float) -> float:
        return tx0 + (val / 260.0) * (tx1 - tx0)

    # Vertical gridlines for lollipop x-axis (0..250)
    y_axis_bot = ty_top + len(arms_chaos) * row_h - 6
    for xv in [0, 50, 100, 150, 200, 250]:
        xx = csx(xv)
        sw = 1.5 if xv == 0 else 1.0
        col = p["rule_strong"] if xv == 0 else p["grid"]
        svg.append(f'<line x1="{xx:.2f}" y1="{ty_top - 10:.2f}" x2="{xx:.2f}" y2="{y_axis_bot:.2f}" stroke="{col}" stroke-width="{sw}" />')
        svg.append(svg_text(xx, y_axis_bot + 16, str(xv), fill=p["ink_muted"], size=11.5, family="IBM Plex Mono", anchor="middle"))

    for i, (label, arm_id, col, shape, pass_note) in enumerate(arms_chaos):
        cy = ty_top + i * row_h + 6
        ch = ada_p1[arm_id]["b5_chaos"]
        async_stalls = parse_stall_count(ch.get("realistic_async_fail_reasons"))
        burst_stalls = parse_stall_count(ch.get("quick_fail_reasons"))
        is_strata = shape != "vanilla"
        svg.append(
            svg_text(
                tx0 - 14,
                cy,
                label,
                fill=p["ink_primary"] if is_strata else p["ink_secondary"],
                size=12.5,
                weight=700 if arm_id == "A-I1" else 400,
                anchor="end",
                baseline="central",
            )
        )
        if is_strata:
            # Consistent solid circle pass markers at 0 stalls (never overload ◆ burst marker!)
            svg.append(marker_circle(tx0, cy, 5.0, col, p["ground"], 1.5))
            svg.append(
                svg_text(
                    tx0 + 14,
                    cy,
                    pass_note,
                    fill=col,
                    size=12.5,
                    weight=700 if arm_id == "A-I1" else 400,
                    baseline="central",
                )
            )
        else:
            x_a = csx(async_stalls)
            x_b = csx(burst_stalls)
            # Bold stem 0 -> async, lighter continuation async -> burst (unbroken underneath!)
            svg.append(f'<line x1="{tx0:.2f}" y1="{cy:.2f}" x2="{x_a:.2f}" y2="{cy:.2f}" stroke="{col}" stroke-width="2.8" />')
            svg.append(f'<line x1="{x_a:.2f}" y1="{cy:.2f}" x2="{x_b:.2f}" y2="{cy:.2f}" stroke="{rgba(col, 0.55)}" stroke-width="1.8" />')
            svg.append(marker_circle(x_a, cy, 5.0, col, p["ground"], 1.4))
            svg.append(marker_diamond(x_b, cy, 6.0, col, p["ground"], 1.4))
            # Async label cleanly offset ABOVE the horizontal connector stem (baseline=alphabetic -> va=bottom)
            svg.append(
                svg_mixed_text(
                    x_a + 10,
                    cy - 7,
                    [
                        (f"{async_stalls} ", {"family": "IBM Plex Mono", "size": 12.0, "weight": 700, "fill": col}),
                        ("async", {"size": 11.5, "fill": p["ink_secondary"]}),
                    ],
                    baseline="alphabetic",
                )
            )
            svg.append(
                svg_mixed_text(
                    x_b + 12,
                    cy,
                    [
                        (f"{burst_stalls} ", {"family": "IBM Plex Mono", "size": 12.5, "weight": 700, "fill": col}),
                        ("burst (FAIL)", {"size": 12, "weight": 700, "fill": col}),
                    ],
                    baseline="central",
                )
            )

    # Tier divider
    y_div = 216.0
    svg.append(f'<line x1="0" y1="{y_div:.2f}" x2="1112" y2="{y_div:.2f}" stroke="{p["grid"]}" stroke-width="1.2" />')

    # ---- BOTTOM TIER: Twin Side-by-Side Connected Slopegraphs (y=230..406) ----
    sy_top, sy_bot = 264.0, 378.0

    # Bottom-Left: 16-agent TTFT p95 (0..800 ms)
    svg.append(
        svg_text(0, 238, "16-agent TTFT p95 (ms, lower is better)", fill=p["ink_primary"], size=15.0, weight=700, tracking="-0.01em", role="panel-title")
    )
    lxL, lxR = 166.0, 358.0

    def tsy(ms: float) -> float:
        return sy_bot - (ms / 800.0) * (sy_bot - sy_top)

    for mv in [0, 200, 400, 600, 800]:
        yy = tsy(mv)
        svg.append(f'<line x1="{lxL - 22:.2f}" y1="{yy:.2f}" x2="{lxR + 22:.2f}" y2="{yy:.2f}" stroke="{p["rule_strong"] if mv == 0 else p["grid"]}" stroke-width="{1.5 if mv == 0 else 1.0}" />')
    # Column vertical spines
    svg.append(f'<line x1="{lxL:.2f}" y1="{sy_top - 4:.2f}" x2="{lxL:.2f}" y2="{sy_bot:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
    svg.append(f'<line x1="{lxR:.2f}" y1="{sy_top - 4:.2f}" x2="{lxR:.2f}" y2="{sy_bot:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
    svg.append(svg_text(lxL, sy_bot + 20, "Upstream Vanilla", fill=p["ink_secondary"], size=12.5, weight=700, anchor="middle"))
    svg.append(svg_text(lxR, sy_bot + 20, "Strata-AGX", fill=p["ink_primary"], size=12.5, weight=700, anchor="middle"))

    # Lines: Q3_K_XXS (Cobalt) and IQ3_XXS (Viridian)
    yt_v2, yt_q1 = tsy(ttft_v2), tsy(ttft_q1)
    yt_v1, yt_i1 = tsy(ttft_v1), tsy(ttft_i1)
    svg.append(f'<line x1="{lxL:.2f}" y1="{yt_v2:.2f}" x2="{lxR:.2f}" y2="{yt_q1:.2f}" stroke="{p["strata_cobalt"]}" stroke-width="2.2" data-role="data-curve" />')
    svg.append(f'<line x1="{lxL:.2f}" y1="{yt_v1:.2f}" x2="{lxR:.2f}" y2="{yt_i1:.2f}" stroke="{p["strata_primary"]}" stroke-width="2.9" data-role="data-curve" />')

    svg.append(marker_circle(lxL, yt_v2, 4.4, p["ground"], p["vanilla_neutral"], 1.9))
    svg.append(marker_circle(lxL, yt_v1, 4.4, p["ground"], p["vanilla_neutral"], 1.9))
    svg.append(marker_square(lxR, yt_q1, 8.0, p["strata_cobalt"], p["ground"], 1.4))
    svg.append(marker_circle(lxR, yt_i1, 5.0, p["strata_primary"], p["ground"], 1.6))

    # Separated left labels with tiny clean orthogonal ticks
    yl_top = yt_v2 - 8
    yl_bot = yt_v1 + 10
    svg.append(f'<line x1="{lxL - 6:.2f}" y1="{yt_v2:.2f}" x2="{lxL - 14:.2f}" y2="{yl_top:.2f}" stroke="{p["vanilla_neutral"]}" stroke-width="1" />')
    svg.append(f'<line x1="{lxL - 6:.2f}" y1="{yt_v1:.2f}" x2="{lxL - 14:.2f}" y2="{yl_bot:.2f}" stroke="{p["vanilla_neutral"]}" stroke-width="1" />')
    svg.append(
        svg_mixed_text(
            lxL - 18,
            yl_top,
            [
                (f"{ttft_v2:.0f} ms ", {"family": "IBM Plex Mono", "size": 12.5, "weight": 700, "fill": p["vanilla_neutral"]}),
                ("Q3_K", {"size": 12, "fill": p["ink_muted"]}),
            ],
            anchor="end",
            baseline="central",
        )
    )
    svg.append(
        svg_mixed_text(
            lxL - 18,
            yl_bot,
            [
                (f"{ttft_v1:.0f} ms ", {"family": "IBM Plex Mono", "size": 12.5, "weight": 700, "fill": p["vanilla_neutral"]}),
                ("IQ3", {"size": 12, "fill": p["ink_muted"]}),
            ],
            anchor="end",
            baseline="central",
        )
    )

    # Right labels (naturally far apart: 639 vs 373 ms!)
    svg.append(
        svg_mixed_text(
            lxR + 14,
            yt_q1,
            [
                (f"{ttft_q1:.0f} ms ", {"family": "IBM Plex Mono", "size": 13, "weight": 700, "fill": p["strata_cobalt"]}),
                (f"Q3_K ({ttft_q1_pct:+.0f}%)".replace("-", "−"), {"size": 12, "fill": p["ink_secondary"]}),
            ],
            baseline="central",
        )
    )
    svg.append(
        svg_mixed_text(
            lxR + 14,
            yt_i1,
            [
                (f"{ttft_i1:.0f} ms ", {"family": "IBM Plex Mono", "size": 13.5, "weight": 700, "fill": p["strata_primary"]}),
                (f"IQ3_XXS ({ttft_i1_pct:+.0f}%)".replace("-", "−"), {"size": 12.5, "weight": 700, "fill": p["strata_primary"]}),
            ],
            baseline="central",
        )
    )

    # Bottom-Right: 16-agent ITL p95 (0..20 ms)
    svg.append(
        svg_text(580, 238, "16-agent ITL p95 (ms, lower is better)", fill=p["ink_primary"], size=15.0, weight=700, tracking="-0.01em", role="panel-title")
    )
    rxL, rxR = 738.0, 930.0

    def isy(ms: float) -> float:
        return sy_bot - (ms / 20.0) * (sy_bot - sy_top)

    for mv in [0, 5, 10, 15, 20]:
        yy = isy(mv)
        if mv == 10:
            svg.append(
                f'<line x1="{rxL - 22:.2f}" y1="{yy:.2f}" x2="{rxR + 22:.2f}" y2="{yy:.2f}" stroke="{p["strata_primary"]}" stroke-opacity="0.55" stroke-width="1.2" stroke-dasharray="4 3" data-role="ref-line" />'
            )
        else:
            svg.append(f'<line x1="{rxL - 22:.2f}" y1="{yy:.2f}" x2="{rxR + 22:.2f}" y2="{yy:.2f}" stroke="{p["rule_strong"] if mv == 0 else p["grid"]}" stroke-width="{1.5 if mv == 0 else 1.0}" />')

    # Quiet 10 ms reference tag centered in open lower-left pocket under the 10ms line
    svg.append(
        svg_text(rxL - 26, isy(10.0), "10 ms (100 tok/s)", fill=p["ink_muted"], size=11, family="IBM Plex Mono", anchor="end", baseline="central")
    )

    svg.append(f'<line x1="{rxL:.2f}" y1="{sy_top - 4:.2f}" x2="{rxL:.2f}" y2="{sy_bot:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
    svg.append(f'<line x1="{rxR:.2f}" y1="{sy_top - 4:.2f}" x2="{rxR:.2f}" y2="{sy_bot:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
    svg.append(svg_text(rxL, sy_bot + 20, "Upstream Vanilla", fill=p["ink_secondary"], size=12.5, weight=700, anchor="middle"))
    svg.append(svg_text(rxR, sy_bot + 20, "Strata-AGX", fill=p["ink_primary"], size=12.5, weight=700, anchor="middle"))

    yi_v2, yi_q1 = isy(itl_v2), isy(itl_q1)
    yi_v1, yi_i1 = isy(itl_v1), isy(itl_i1)
    svg.append(f'<line x1="{rxL:.2f}" y1="{yi_v2:.2f}" x2="{rxR:.2f}" y2="{yi_q1:.2f}" stroke="{p["strata_cobalt"]}" stroke-width="2.2" data-role="data-curve" />')
    svg.append(f'<line x1="{rxL:.2f}" y1="{yi_v1:.2f}" x2="{rxR:.2f}" y2="{yi_i1:.2f}" stroke="{p["strata_primary"]}" stroke-width="2.9" data-role="data-curve" />')

    svg.append(marker_circle(rxL, yi_v2, 4.4, p["ground"], p["vanilla_neutral"], 1.9))
    svg.append(marker_circle(rxL, yi_v1, 4.4, p["ground"], p["vanilla_neutral"], 1.9))
    svg.append(marker_square(rxR, yi_q1, 8.0, p["strata_cobalt"], p["ground"], 1.4))
    svg.append(marker_circle(rxR, yi_i1, 5.0, p["strata_primary"], p["ground"], 1.6))

    # Separated left labels
    yil_top = yi_v2 - 9
    yil_bot = yi_v1 + 11
    svg.append(f'<line x1="{rxL - 6:.2f}" y1="{yi_v2:.2f}" x2="{rxL - 14:.2f}" y2="{yil_top:.2f}" stroke="{p["vanilla_neutral"]}" stroke-width="1" />')
    svg.append(f'<line x1="{rxL - 6:.2f}" y1="{yi_v1:.2f}" x2="{rxL - 14:.2f}" y2="{yil_bot:.2f}" stroke="{p["vanilla_neutral"]}" stroke-width="1" />')
    svg.append(
        svg_mixed_text(
            rxL - 18,
            yil_top,
            [
                (f"{itl_v2:.1f} ms ", {"family": "IBM Plex Mono", "size": 12.5, "weight": 700, "fill": p["vanilla_neutral"]}),
                ("Q3_K", {"size": 12, "fill": p["ink_muted"]}),
            ],
            anchor="end",
            baseline="central",
        )
    )
    svg.append(
        svg_mixed_text(
            rxL - 18,
            yil_bot,
            [
                (f"{itl_v1:.1f} ms ", {"family": "IBM Plex Mono", "size": 12.5, "weight": 700, "fill": p["vanilla_neutral"]}),
                ("IQ3", {"size": 12, "fill": p["ink_muted"]}),
            ],
            anchor="end",
            baseline="central",
        )
    )

    # Separated right labels (10.4 ms nudged up, 9.9 ms nudged down cleanly)
    yir_top = yi_q1 - 11
    yir_bot = yi_i1 + 11
    svg.append(f'<line x1="{rxR + 6:.2f}" y1="{yi_q1:.2f}" x2="{rxR + 14:.2f}" y2="{yir_top:.2f}" stroke="{p["strata_cobalt"]}" stroke-width="1" />')
    svg.append(f'<line x1="{rxR + 6:.2f}" y1="{yi_i1:.2f}" x2="{rxR + 14:.2f}" y2="{yir_bot:.2f}" stroke="{p["strata_primary"]}" stroke-width="1" />')
    svg.append(
        svg_mixed_text(
            rxR + 18,
            yir_top,
            [
                (f"{itl_q1:.1f} ms ", {"family": "IBM Plex Mono", "size": 13, "weight": 700, "fill": p["strata_cobalt"]}),
                (f"Q3_K ({itl_q1_pct:+.0f}%)".replace("-", "−"), {"size": 12, "fill": p["ink_secondary"]}),
            ],
            baseline="central",
        )
    )
    svg.append(
        svg_mixed_text(
            rxR + 18,
            yir_bot,
            [
                (f"{itl_i1:.1f} ms ", {"family": "IBM Plex Mono", "size": 13.5, "weight": 700, "fill": p["strata_primary"]}),
                (f"IQ3_XXS ({itl_i1_pct:+.0f}%)".replace("-", "−"), {"size": 12.5, "weight": 700, "fill": p["strata_primary"]}),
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
# FIGURE 3: Consumer Workstation 2x RTX 3090 (sm_86) Triptych (1200 x 490)
# ===========================================================================
def render_fig3(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 490
    svg_h = 326

    amp = data["dual_rig"]["rigs"]["ampere"]
    p1 = amp["phase1"]
    p3 = amp["phase3"]
    mc = amp["paired_mcnemar_same_quant"]

    rungs = ["4K", "8K", "16K", "32K", "64K", "131K", "256K", "320K", "480K"]
    mi3_r = p1["M-I3"]["b1_cold_prefill"]["rungs"]
    mi1_r = p1["M-I1"]["b1_cold_prefill"]["rungs"]
    mv2_r = p1["M-V2"]["b1_cold_prefill"]["rungs"]

    mi3_pts = [(mi3_r[k]["target_tokens"], mi3_r[k]["http_tok_s"] / 1000.0) for k in rungs]
    mi1_pts = [(mi1_r[k]["target_tokens"], mi1_r[k]["http_tok_s"] / 1000.0) for k in rungs]
    mv2_pts = [
        (mv2_r[k]["target_tokens"], mv2_r[k]["http_tok_s"] / 1000.0)
        for k in rungs
        if mv2_r[k]["ok"] and mv2_r[k]["http_tok_s"] is not None
    ]

    # Async chaos turns/min (all 3 certified Strata Ampere arms vs same-quant Vanilla)
    tpm_q1 = p1["M-Q1"]["b5_chaos"]["realistic_async_turns_per_min"]
    tpm_v1 = p1["M-V1"]["b5_chaos"]["realistic_async_turns_per_min"]
    tpm_i1 = p1["M-I1"]["b5_chaos"]["realistic_async_turns_per_min"]
    tpm_i3 = p1["M-I3"]["b5_chaos"]["realistic_async_turns_per_min"]
    tpm_v2 = p1["M-V2"]["b5_chaos"]["realistic_async_turns_per_min"]

    # 4-user decode tok/s (same 3 certified Strata Ampere arms vs same-quant Vanilla)
    dec_i3 = p1["M-I3"]["b2_decode_512"]["c=4"]["agg_tok_s"]
    dec_i1 = p1["M-I1"]["b2_decode_512"]["c=4"]["agg_tok_s"]
    dec_q1 = p1["M-Q1"]["b2_decode_512"]["c=4"]["agg_tok_s"]
    dec_v2 = p1["M-V2"]["b2_decode_512"]["c=4"]["agg_tok_s"]
    dec_v1 = p1["M-V1"]["b2_decode_512"]["c=4"]["agg_tok_s"]

    # Matched Ampere accuracy (0-100%) — ONE consistent primary arm (M-I3 = IQ3_XXS + BF16 PLE) on ALL 7 rows!
    # +LoRA (M-I2) overlay restricted strictly to BFCL Irrelevance where BH-FDR q < 1e-22.
    s_v2 = p3["M-V2"]["suites"]
    s_i3 = p3["M-I3"]["suites"]
    s_i2 = p3["M-I2"]["suites"]
    mc_i3 = mc["M-I3_vs_M-V2"]["suites"]
    mc_i2 = mc["M-I2_vs_M-V2"]["suites"]

    def sig_badge(entry: dict[str, Any]) -> str:
        if entry.get("bh_significant_q05"):
            dpp = entry["delta_pp"]
            sign = "+" if dpp >= 0 else "−"
            return f"{sign}{int(round(abs(dpp)))} pp*"
        return ""

    irrel_i2_pct = s_i2["bfcl_schema"]["irrelevance_refusal_acc"] * 100.0
    irrel_i2_badge = sig_badge(mc_i2["bfcl_irrelevance"])
    irrel_i2_dpp = mc_i2["bfcl_irrelevance"]["delta_pp"]
    ruler_ceil_i3_n = s_i3["ruler_n96"]["valid_512k_n"]
    ruler_ceil_v2_n = s_v2["ruler_n96"]["valid_512k_n"]

    # (label, vanilla_pct, mi3_pct, mi3_badge, lora_overlay_pct, lora_badge)
    acc_rows = [
        ("BFCL Multi-Turn", s_v2["bfcl_multiturn"]["acc"] * 100.0, s_i3["bfcl_multiturn"]["acc"] * 100.0, sig_badge(mc_i3["bfcl_multiturn"]), None, ""),
        ("RULER (all 54)", s_v2["ruler_n96"]["raw_54_acc"] * 100.0, s_i3["ruler_n96"]["raw_54_acc"] * 100.0, sig_badge(mc_i3["ruler_n96"]), None, ""),
        ("MRCR (avg@3)", s_v2["mrcr_avg3"]["acc"] * 100.0, s_i3["mrcr_avg3"]["acc"] * 100.0, sig_badge(mc_i3["mrcr_avg3"]), None, ""),
        ("GPQA-Diamond", s_v2["gpqa_diamond_avg3"]["acc"] * 100.0, s_i3["gpqa_diamond_avg3"]["acc"] * 100.0, sig_badge(mc_i3["gpqa_diamond_avg3"]), None, ""),
        ("MMLU-Pro", s_v2["mmlu_pro"]["acc"] * 100.0, s_i3["mmlu_pro"]["acc"] * 100.0, sig_badge(mc_i3["mmlu_pro"]), None, ""),
        ("LiveCodeBench", s_v2["livecodebench_16k"]["acc"] * 100.0, s_i3["livecodebench_16k"]["acc"] * 100.0, sig_badge(mc_i3["livecodebench_16k"]), None, ""),
        ("BFCL Irrelevance", s_v2["bfcl_schema"]["irrelevance_refusal_acc"] * 100.0, s_i3["bfcl_schema"]["irrelevance_refusal_acc"] * 100.0, "", irrel_i2_pct, irrel_i2_badge),
    ]

    headline = "Dedicated INT8 kernels deliver 480K prefill and 3× faster multi-agent turns on 2× RTX 3090"
    subtitle = "Standalone Ampere sm_86 workstation benchmarks for Qwen4-35B-A3B (48 GiB VRAM) without FP8 Tensor Core hardware."
    footer = (
        f"Source: Standalone 2× RTX 3090 suite (2026-12-21; 48 GiB VRAM, 4 × 512K slots). Accuracy plots IQ3_XXS + BF16 PLE on all 7 suites; "
        f"IQ3_XXS + Q8_0 PLE + LoRA overlay shown only on BFCL Irrelevance ({irrel_i2_pct:.1f}% vs. {s_i3['bfcl_schema']['irrelevance_refusal_acc'] * 100.0:.1f}% without LoRA; +{fmt_half_up(irrel_i2_dpp, 1)} pp* vs. Vanilla, q < 1e−22; *BH-FDR q < 0.05). "
        f"RULER within each arm's ceiling: 100% ({ruler_ceil_i3_n}/{ruler_ceil_i3_n} at 512K vs. {ruler_ceil_v2_n}/{ruler_ceil_v2_n} at 320K)."
    )

    svg: list[str] = [
        f"<defs>"
        f'<linearGradient id="f3Wash" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{p["ampere_ochre"]}" stop-opacity="0.12" />'
        f'<stop offset="100%" stop-color="{p["ampere_ochre"]}" stop-opacity="0.00" />'
        f"</linearGradient>"
        f"</defs>"
    ]

    # ---- COL 1: Cold Prefill Curve (x=0..404; plot 32..308; widened cliff band 274..332 for >=10px inner clearance) ----
    c1x0, c1x1 = 32.0, 308.0
    cy0, cy1 = 44.0, 276.0
    lmin, lmax = math.log2(4096.0), math.log2(491520.0)

    def sx1(tok: float) -> float:
        return (c1x0 + 14.0) + (math.log2(tok) - lmin) / (lmax - lmin) * (c1x1 - c1x0 - 14.0)

    def sy1(kv: float) -> float:
        return cy1 - (kv / 11.0) * (cy1 - cy0)

    svg.append(svg_text(0, 18, "INT8 cold prefill (K tok/s)", fill=p["ink_primary"], size=15.0, weight=700, tracking="-0.01em", role="panel-title"))

    x_cliff = sx1(262144.0) + 6.0
    x_band_r = c1x1 + 24.0
    svg.append(f'<rect x="{x_cliff:.2f}" y="{cy0:.2f}" width="{x_band_r - x_cliff:.2f}" height="{cy1 - cy0:.2f}" fill="{p["surface"]}" />')
    svg.append(f'<line x1="{x_cliff:.2f}" y1="{cy0:.2f}" x2="{x_cliff:.2f}" y2="{cy1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" stroke-dasharray="4 3" data-role="ref-line" />')

    for yv in [0, 2, 4, 6, 8, 10]:
        yy = sy1(yv)
        svg.append(f'<line x1="{c1x0:.2f}" y1="{yy:.2f}" x2="{x_band_r:.2f}" y2="{yy:.2f}" stroke="{p["rule_strong"] if yv == 0 else p["grid"]}" stroke-width="{1.5 if yv == 0 else 1.0}" />')
        svg.append(svg_text(c1x0 - 8, yy, str(yv), fill=p["ink_muted"], size=11.5, family="IBM Plex Mono", anchor="end", baseline="central"))

    for lbl, tok in [("4K", 4096), ("16K", 16384), ("64K", 65536), ("256K", 262144), ("480K", 491520)]:
        xx = sx1(tok)
        svg.append(f'<line x1="{xx:.2f}" y1="{cy1:.2f}" x2="{xx:.2f}" y2="{cy1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
        if lbl == "256K":
            svg.append(svg_text(xx - 3, cy1 + 19, lbl, fill=p["ink_muted"], size=11.2, family="IBM Plex Mono", anchor="end"))
        elif lbl == "480K":
            svg.append(svg_text(xx + 3, cy1 + 19, lbl, fill=p["ink_muted"], size=11.2, family="IBM Plex Mono", anchor="start"))
        else:
            svg.append(svg_text(xx, cy1 + 19, lbl, fill=p["ink_muted"], size=11.5, family="IBM Plex Mono", anchor="middle"))
    svg.append(svg_text((c1x0 + c1x1) / 2.0, cy1 + 40, "Prompt length (log2)", fill=p["ink_secondary"], size=12, anchor="middle"))

    p_i3 = [(sx1(t), sy1(v)) for t, v in mi3_pts]
    p_i1 = [(sx1(t), sy1(v)) for t, v in mi1_pts]
    p_v2 = [(sx1(t), sy1(v)) for t, v in mv2_pts]

    d_i3 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in p_i3)
    d_i1 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in p_i1)
    d_v2 = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in p_v2)
    svg.append(f'<path d="{d_i3} L {p_i3[-1][0]:.2f} {cy1:.2f} L {p_i3[0][0]:.2f} {cy1:.2f} Z" fill="url(#f3Wash)" />')
    svg.append(f'<path d="{d_v2}" fill="none" stroke="{p["vanilla_neutral"]}" stroke-width="1.6" data-role="data-curve" />')
    svg.append(f'<path d="{d_i1}" fill="none" stroke="{p["strata_primary"]}" stroke-width="2.1" data-role="data-curve" />')
    svg.append(f'<path d="{d_i3}" fill="none" stroke="{p["ampere_ochre"]}" stroke-width="2.7" data-role="data-curve" />')

    for x, y in p_v2:
        svg.append(marker_circle(x, y, 3.6, p["ground"], p["vanilla_neutral"], 1.7))
    for x, y in p_i1:
        svg.append(marker_circle(x, y, 3.8, p["strata_primary"], p["ground"], 1.4))
    for x, y in p_i3:
        svg.append(marker_triangle(x, y, 4.8, p["ampere_ochre"], p["ground"], 1.3))

    # Peak 9.8K tag above 64K
    pk_x, pk_y = p_i3[4]
    svg.append(f'<line x1="{pk_x:.2f}" y1="{pk_y - 7:.2f}" x2="{pk_x:.2f}" y2="{pk_y - 16:.2f}" stroke="{p["ampere_ochre"]}" stroke-width="1.2" />')
    svg.append(svg_text(pk_x, pk_y - 20, f"{mi3_pts[4][1]:.1f}K peak", fill=p["ampere_ochre"], size=12, weight=700, family="IBM Plex Mono", anchor="middle"))

    # Direct right labels
    svg.append(
        svg_mixed_text(
            x_band_r + 6,
            p_i3[-1][1] - 4,
            [
                (f"{mi3_pts[-1][1]:.1f}K ", {"family": "IBM Plex Mono", "size": 11.8, "weight": 700, "fill": p["ampere_ochre"]}),
                ("BF16", {"size": 11.2, "weight": 700, "fill": p["ampere_ochre"]}),
            ],
            baseline="central",
        )
    )
    svg.append(
        svg_mixed_text(
            x_band_r + 6,
            p_i1[-1][1] + 5,
            [
                (f"{mi1_pts[-1][1]:.1f}K ", {"family": "IBM Plex Mono", "size": 11.8, "weight": 700, "fill": p["strata_primary"]}),
                ("IQ3", {"size": 11.2, "weight": 700, "fill": p["strata_primary"]}),
            ],
            baseline="central",
        )
    )
    svg.append(
        svg_mixed_text(
            p_v2[-2][0],
            p_v2[-2][1] + 18,
            [
                (f"{mv2_pts[-2][1]:.1f}K ", {"family": "IBM Plex Mono", "size": 11.5, "weight": 700, "fill": p["vanilla_neutral"]}),
                ("Vanilla", {"size": 11.5, "fill": p["vanilla_neutral"]}),
            ],
            anchor="middle",
        )
    )
    cx_cl = (x_cliff + x_band_r) / 2.0
    svg.append(svg_text(cx_cl, sy1(2.8), "Vanilla", fill=p["ink_muted"], size=9.8, weight=700, anchor="middle"))
    svg.append(svg_text(cx_cl, sy1(1.6), "fails", fill=p["ink_muted"], size=9.8, anchor="middle"))

    # ---- COL 2: Multi-Agent Throughput Dumbbells (x=422..724; ALL 3 certified Ampere arms in BOTH sub-panels!) ----
    c2_left = 422.0
    c2x0, c2x1 = 498.0, 638.0
    svg.append(svg_text(c2_left, 18, "Multi-agent throughput", fill=p["ink_primary"], size=15.0, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(
        svg_mixed_text(
            c2_left,
            37,
            [
                ("○ ", {"size": 11.5, "fill": p["vanilla_neutral"]}),
                ("Vanilla   ", {"size": 11.5, "fill": p["ink_muted"]}),
                ("● ", {"size": 11.5, "fill": p["strata_primary"]}),
                ("▲ ", {"size": 11.5, "fill": p["ampere_ochre"]}),
                ("■", {"size": 11.5, "fill": p["strata_cobalt"]}),
                ("Strata-AGX", {"size": 11.5, "fill": p["ink_secondary"], "dx": "4"}),
            ],
        )
    )

    # Sub-block A: Async chaos (turns/min, 0..90)
    svg.append(svg_text(c2_left, 58, "Async agent chaos (turns/min)", fill=p["ink_secondary"], size=12.5, weight=700))

    def sx_tpm(v: float) -> float:
        return c2x0 + (v / 90.0) * (c2x1 - c2x0)

    for tv in [0, 30, 60, 90]:
        xx = sx_tpm(tv)
        svg.append(f'<line x1="{xx:.2f}" y1="68" x2="{xx:.2f}" y2="142" stroke="{p["rule_strong"] if tv == 0 else p["grid"]}" stroke-width="{1.3 if tv == 0 else 1.0}" />')
        svg.append(svg_text(xx, 156, str(tv), fill=p["ink_muted"], size=11, family="IBM Plex Mono", anchor="middle"))

    tpm_rows = [
        ("Q3_K_XXS", tpm_v1, tpm_q1, p["strata_cobalt"], "square"),
        ("IQ3_XXS", tpm_v2, tpm_i1, p["strata_primary"], "circle"),
        ("IQ3+BF16", tpm_v2, tpm_i3, p["ampere_ochre"], "triangle"),
    ]
    for idx, (lbl, vv, sv, col, shp) in enumerate(tpm_rows):
        cy = 81.0 + idx * 23.5
        xv, xs = sx_tpm(vv), sx_tpm(sv)
        mult = sv / vv
        svg.append(svg_text(c2x0 - 10, cy, lbl, fill=p["ink_primary"], size=11.8, weight=700 if idx == 0 else 400, anchor="end", baseline="central"))
        svg.append(f'<line x1="{xv:.2f}" y1="{cy:.2f}" x2="{xs:.2f}" y2="{cy:.2f}" stroke="{col}" stroke-width="2.4" />')
        svg.append(marker_circle(xv, cy, 4.0, p["ground"], p["vanilla_neutral"], 1.7))
        if shp == "square":
            svg.append(marker_square(xs, cy, 7.8, col, p["ground"], 1.3))
        elif shp == "triangle":
            svg.append(marker_triangle(xs, cy, 4.9, col, p["ground"], 1.2))
        else:
            svg.append(marker_circle(xs, cy, 4.5, col, p["ground"], 1.3))
        svg.append(
            svg_mixed_text(
                c2x1 + 10,
                cy,
                [
                    (f"{sv:.1f} ", {"family": "IBM Plex Mono", "size": 12.0, "weight": 700, "fill": col}),
                    (f"({mult:.2f}×)", {"family": "IBM Plex Mono", "size": 11.2, "fill": p["ink_secondary"]}),
                ],
                baseline="central",
            )
        )

    # Sub-block B: 4-user decode (tok/s, 0..450)
    svg.append(svg_text(c2_left, 184, "4-user decode (tok/s, 512 out)", fill=p["ink_secondary"], size=12.5, weight=700))

    def sx_dec(v: float) -> float:
        return c2x0 + (v / 450.0) * (c2x1 - c2x0)

    for dv in [0, 150, 300, 450]:
        xx = sx_dec(dv)
        svg.append(f'<line x1="{xx:.2f}" y1="194" x2="{xx:.2f}" y2="268" stroke="{p["rule_strong"] if dv == 0 else p["grid"]}" stroke-width="{1.3 if dv == 0 else 1.0}" />')
        svg.append(svg_text(xx, 282, str(dv), fill=p["ink_muted"], size=11, family="IBM Plex Mono", anchor="middle"))

    dec_rows = [
        ("IQ3+BF16", dec_v2, dec_i3, p["ampere_ochre"], "triangle"),
        ("IQ3_XXS", dec_v2, dec_i1, p["strata_primary"], "circle"),
        ("Q3_K_XXS", dec_v1, dec_q1, p["strata_cobalt"], "square"),
    ]
    for idx, (lbl, vv, sv, col, shp) in enumerate(dec_rows):
        cy = 207.0 + idx * 23.5
        xv, xs = sx_dec(vv), sx_dec(sv)
        mult = sv / vv
        svg.append(svg_text(c2x0 - 10, cy, lbl, fill=p["ink_primary"], size=11.8, weight=700 if idx == 0 else 400, anchor="end", baseline="central"))
        svg.append(f'<line x1="{xv:.2f}" y1="{cy:.2f}" x2="{xs:.2f}" y2="{cy:.2f}" stroke="{col}" stroke-width="2.4" />')
        svg.append(marker_circle(xv, cy, 4.0, p["ground"], p["vanilla_neutral"], 1.7))
        if shp == "triangle":
            svg.append(marker_triangle(xs, cy, 4.9, col, p["ground"], 1.2))
        elif shp == "square":
            svg.append(marker_square(xs, cy, 7.8, col, p["ground"], 1.3))
        else:
            svg.append(marker_circle(xs, cy, 4.5, col, p["ground"], 1.3))
        svg.append(
            svg_mixed_text(
                c2x1 + 10,
                cy,
                [
                    (f"{sv:.0f} ", {"family": "IBM Plex Mono", "size": 12.0, "weight": 700, "fill": col}),
                    (f"({mult:.2f}×)", {"family": "IBM Plex Mono", "size": 11.2, "fill": p["ink_secondary"]}),
                ],
                baseline="central",
            )
        )

    # ---- COL 3: Honest 0-100% Cleveland Dot Strip (x=754..1112) ----
    c3_left = 754.0
    c3x0, c3x1 = 872.0, 996.0
    svg.append(svg_text(c3_left, 18, "Matched accuracy (0–100%)", fill=p["ink_primary"], size=15.0, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(
        svg_mixed_text(
            c3_left,
            37,
            [
                ("○ ", {"size": 11.5, "fill": p["vanilla_neutral"]}),
                ("Vanilla   ", {"size": 11.5, "fill": p["ink_muted"]}),
                ("▲ ", {"size": 11.5, "fill": p["ampere_ochre"]}),
                ("IQ3+BF16   ", {"size": 11.5, "fill": p["ink_secondary"]}),
                ("◆ ", {"size": 11.5, "fill": p["strata_cobalt"]}),
                ("IQ3+LoRA", {"size": 11.5, "fill": p["ink_secondary"]}),
            ],
        )
    )

    def sx_acc(pct: float) -> float:
        return c3x0 + (pct / 100.0) * (c3x1 - c3x0)

    y_acc0 = 64.0
    acc_step = 32.0
    y_acc_bot = y_acc0 + (len(acc_rows) - 1) * acc_step + 16
    for av in [0, 25, 50, 75, 100]:
        xx = sx_acc(av)
        svg.append(f'<line x1="{xx:.2f}" y1="{y_acc0 - 12:.2f}" x2="{xx:.2f}" y2="{y_acc_bot:.2f}" stroke="{p["rule_strong"] if av == 0 else p["grid"]}" stroke-width="{1.3 if av == 0 else 1.0}" />')
        svg.append(svg_text(xx, y_acc_bot + 16, f"{av}%", fill=p["ink_muted"], size=11, family="IBM Plex Mono", anchor="middle"))

    for idx, (lbl, vv, sv, badge, lora_v, lora_badge) in enumerate(acc_rows):
        cy = y_acc0 + idx * acc_step
        xv, xs = sx_acc(vv), sx_acc(sv)
        has_sig = bool(badge or lora_badge)
        svg.append(f'<line x1="{c3x0:.2f}" y1="{cy:.2f}" x2="{c3x1:.2f}" y2="{cy:.2f}" stroke="{p["grid"]}" stroke-width="1" stroke-dasharray="2 3" />')
        svg.append(svg_text(c3x0 - 10, cy, lbl, fill=p["ink_primary"], size=12, weight=700 if has_sig else 400, anchor="end", baseline="central"))
        # Always plot consistent primary arm M-I3 (IQ3+BF16) on ALL 7 rows
        if lora_v is not None:
            xl = sx_acc(lora_v)
            svg.append(f'<line x1="{xv:.2f}" y1="{cy:.2f}" x2="{xl:.2f}" y2="{cy:.2f}" stroke="{p["strata_cobalt"]}" stroke-width="2.4" />')
        svg.append(f'<line x1="{xv:.2f}" y1="{cy:.2f}" x2="{xs:.2f}" y2="{cy:.2f}" stroke="{p["ampere_ochre"]}" stroke-width="2.4" />')
        svg.append(marker_circle(xv, cy, 4.0, p["ground"], p["vanilla_neutral"], 1.7))
        svg.append(marker_triangle(xs, cy, 4.9, p["ampere_ochre"], p["ground"], 1.2))
        if lora_v is not None:
            xl = sx_acc(lora_v)
            svg.append(marker_diamond(xl, cy, 5.2, p["strata_cobalt"], p["ground"], 1.2))
            spans = [
                (f"{fmt_half_up(lora_v, 1)}%", {"family": "IBM Plex Mono", "size": 11.8, "weight": 700, "fill": p["strata_cobalt"]}),
                (f" {lora_badge}", {"family": "IBM Plex Mono", "size": 10.8, "weight": 700, "fill": p["strata_cobalt"]}),
            ]
        else:
            spans = [(f"{fmt_half_up(sv, 1)}%", {"family": "IBM Plex Mono", "size": 11.8, "weight": 700 if badge else 400, "fill": p["ampere_ochre"] if badge else p["ink_primary"]})]
            if badge:
                spans.append((f" {badge}", {"family": "IBM Plex Mono", "size": 10.8, "weight": 700, "fill": p["ampere_ochre"]}))
        svg.append(svg_mixed_text(c3x1 + 10, cy, spans, baseline="central"))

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
# FIGURE 4: Quality-Lift Pareto & Paired Statistical Forest Plot (1200 x 560)
# ===========================================================================
def render_fig4(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 560
    svg_h = 360

    ada = data["dual_rig"]["rigs"]["ada"]
    pareto_cells = ada["phase2_pareto"]["cells"]
    mcnemar = ada["paired_mcnemar_same_quant"]

    headline = "Full-context gains up to +21.5 pp on MRCR and +17.7 pp on tool refusal, with one disclosed coding regression"
    subtitle = "Left: 2×4 quantization, PLE, and LoRA Pareto frontier (n=549 screen). Right: same-quant paired deltas versus Upstream Vanilla across 7,500+ items (95% CIs)."
    footer = (
        "Source: Verified 4× RTX 4090 Pareto screen and full-suite evaluations (2026-12-21; paired Newcombe-Wilson 95% CIs; BH-FDR q < 0.05 marked *). "
        "Sole significant regression: Q3_K_XXS HumanEval+ (−5.69 pp, q = 0.0126). RULER within ceiling: 100% on all arms (48/48 vs. 30/30)."
    )

    svg: list[str] = []

    # ---- LEFT PANEL: Pareto Frontier Scatter (0..448; plot 46..428) ----
    px0, px1 = 48.0, 424.0
    py0, py1 = 52.0, 310.0
    x_min, x_max = 1100.0, 2760.0
    y_min, y_max = 70.0, 77.2

    def psx(tok_s: float) -> float:
        return px0 + (tok_s - x_min) / (x_max - x_min) * (px1 - px0)

    def psy(acc_pct: float) -> float:
        return py1 - (acc_pct - y_min) / (y_max - y_min) * (py1 - py0)

    svg.append(svg_text(0, 16, "Speed–quality Pareto (n=549 screen)", fill=p["ink_primary"], size=15.0, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(svg_text(0, 34, "Position encodes accuracy (70–77% zoomed scale)", fill=p["ink_muted"], size=11.5, italic=True))

    for yv in [70, 72, 74, 76]:
        yy = psy(yv)
        svg.append(f'<line x1="{px0:.2f}" y1="{yy:.2f}" x2="{px1:.2f}" y2="{yy:.2f}" stroke="{p["rule_strong"] if yv == 70 else p["grid"]}" stroke-width="{1.4 if yv == 70 else 1.0}" />')
        svg.append(svg_text(px0 - 10, yy, f"{yv}%", fill=p["ink_muted"], size=11.5, family="IBM Plex Mono", anchor="end", baseline="central"))

    for xv in [1200, 1600, 2000, 2400]:
        xx = psx(xv)
        svg.append(f'<line x1="{xx:.2f}" y1="{py1:.2f}" x2="{xx:.2f}" y2="{py1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
        svg.append(svg_text(xx, py1 + 20, f"{xv:,}", fill=p["ink_muted"], size=11.5, family="IBM Plex Mono", anchor="middle"))
    svg.append(svg_text((px0 + px1) / 2.0, py1 + 40, "16-agent decode throughput (tok/s)", fill=p["ink_secondary"], size=12.5, anchor="middle"))

    # Pareto envelope connecting A-I4 -> A-Q1 -> A-I1
    frontier_ids = ["A-I4", "A-Q1", "A-I1"]
    f_pts = [
        (psx(pareto_cells[aid]["c16_decode_512_tok_s"]), psy(pareto_cells[aid]["pooled_accuracy"] * 100.0))
        for aid in frontier_ids
    ]
    svg.append(
        f'<polyline points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in f_pts)}" fill="none" stroke="{p["strata_cobalt"]}" stroke-opacity="0.55" stroke-width="1.5" stroke-dasharray="4 3" data-role="frontier" />'
    )

    # Dominated points (receded hollow markers + quiet non-overlapping tags; IQ3+BF16 nudged left/up for clear ownership)
    dom_specs = [
        ("A-I2", "IQ3+LoRA", "circle", -8, 17, "middle"),
        ("A-I3", "IQ3+BF16", "circle", -10, -2, "end"),
        ("A-Q2", "Q3_K+LoRA", "square", 10, 4, "start"),
        ("A-Q4", "Q3_K+BF16+LoRA", "square", 10, 4, "start"),
        ("A-Q3", "Q3_K+BF16", "square", 10, 3, "start"),
    ]
    for aid, lbl, shp, dx, dy, anc in dom_specs:
        c = pareto_cells[aid]
        cx, cy = psx(c["c16_decode_512_tok_s"]), psy(c["pooled_accuracy"] * 100.0)
        if shp == "circle":
            svg.append(marker_circle(cx, cy, 4.3, p["ground"], p["ink_muted"], 1.6))
        else:
            svg.append(marker_square(cx, cy, 7.6, p["ground"], p["ink_muted"], 1.5))
        svg.append(svg_text(cx + dx, cy + dy, lbl, fill=p["ink_muted"], size=10.8, anchor=anc))

    # Pareto-optimal 3 heroes (single clean stacked lines with >= 4px gap)
    hero_specs = [
        ("A-I4", "IQ3 + BF16 + LoRA", p["strata_cobalt"], "diamond", 10, -20, "start"),
        ("A-Q1", "Q3_K_XXS", p["strata_cobalt"], "square", 10, -22, "start"),
        ("A-I1", "IQ3_XXS", p["strata_primary"], "circle", 8, 22, "end"),
    ]
    for aid, lbl, col, shp, dx, dy, anc in hero_specs:
        c = pareto_cells[aid]
        tok_s = c["c16_decode_512_tok_s"]
        acc = c["pooled_accuracy"] * 100.0
        cx, cy = psx(tok_s), psy(acc)
        if shp == "diamond":
            svg.append(marker_diamond(cx, cy, 6.4, col, p["ground"], 1.6))
        elif shp == "square":
            svg.append(marker_square(cx, cy, 9.5, col, p["ground"], 1.6))
        else:
            svg.append(marker_circle(cx, cy, 5.8, col, p["ground"], 1.7))
        svg.append(svg_text(cx + dx, cy + dy, lbl, fill=col, size=12, weight=700, anchor=anc))
        svg.append(svg_text(cx + dx, cy + dy + 18, f"{acc:.1f}% · {fmt_int(tok_s)}", fill=p["ink_secondary"], size=11, family="IBM Plex Mono", anchor=anc))

    # ---- RIGHT PANEL: Paired Statistical Forest Plot (472..1112) ----
    fx0, fx1 = 610.0, 958.0
    f_xmin, f_xmax = -22.0, 50.0

    def fsx(pp: float) -> float:
        return fx0 + (pp - f_xmin) / (f_xmax - f_xmin) * (fx1 - fx0)

    svg.append(svg_text(472, 16, "Paired delta vs. same-quant Vanilla (pp, 95% CI)", fill=p["ink_primary"], size=15.0, weight=700, tracking="-0.01em", role="panel-title"))
    # Understated unboxed inline key strip (arm shapes | outcome colors separated cleanly)
    svg.append(
        svg_mixed_text(
            472,
            34,
            [
                ("● ", {"size": 11.5, "fill": p["ink_secondary"]}),
                ("IQ3_XXS   ", {"size": 11.5, "fill": p["ink_secondary"]}),
                ("◆ ", {"size": 11.5, "fill": p["ink_secondary"]}),
                ("IQ3+BF16+LoRA   ", {"size": 11.5, "fill": p["ink_secondary"]}),
                ("■ ", {"size": 11.5, "fill": p["ink_secondary"]}),
                ("Q3_K_XXS   ", {"size": 11.5, "fill": p["ink_secondary"]}),
                ("|   ", {"size": 11.5, "fill": p["rule_strong"]}),
                ("■ ", {"size": 11, "fill": p["strata_primary"]}),
                ("Gain*  ", {"size": 11.5, "fill": p["strata_primary"], "weight": 700}),
                ("■ ", {"size": 11, "fill": p["vanilla_neutral"]}),
                ("Parity  ", {"size": 11.5, "fill": p["ink_muted"]}),
                ("■ ", {"size": 11, "fill": p["signal_vermilion"]}),
                ("Reg.*", {"size": 11.5, "fill": p["signal_vermilion"], "weight": 700}),
            ],
        )
    )

    forest_rows = [
        ("ruler_n96", "RULER (all 54)"),
        ("mrcr_avg3", "MRCR Long-Context"),
        ("bfcl_irrelevance", "BFCL Irrelevance"),
        ("harbor_tb2", "Terminal-Bench 2.0"),
        ("humanevalplus_avg3", "HumanEval+ Coding"),
        ("gpqa_diamond_avg3", "GPQA-Diamond"),
        ("mmlu_pro", "MMLU-Pro"),
        ("livecodebench_16k", "LiveCodeBench 16K"),
        ("aime2025_avg3", "AIME 2025"),
    ]
    fy_top = 60.0
    frow_h = 29.2
    fy_bot = fy_top + (len(forest_rows) - 1) * frow_h + 15

    for xv in [-20, -10, 0, 10, 20, 30, 40, 50]:
        xx = fsx(xv)
        is_zero = xv == 0
        svg.append(f'<line x1="{xx:.2f}" y1="{fy_top - 11:.2f}" x2="{xx:.2f}" y2="{fy_bot:.2f}" stroke="{p["rule_strong"] if is_zero else p["grid"]}" stroke-width="{1.6 if is_zero else 1.0}" />')
        if xv < 0:
            lbl_x = f"−{abs(xv)}"
        elif xv > 0:
            lbl_x = f"+{xv}"
        else:
            lbl_x = "0"
        svg.append(svg_text(xx, fy_bot + 16, lbl_x, fill=p["ink_primary"] if is_zero else p["ink_muted"], size=11.5, weight=700 if is_zero else 400, family="IBM Plex Mono", anchor="middle"))
    svg.append(svg_text((fx0 + fx1) / 2.0, fy_bot + 36, "Paired accuracy delta vs. Vanilla (percentage points)", fill=p["ink_secondary"], size=12, anchor="middle"))

    pairs = [
        ("A-I1_vs_A-V1", -7.0, "circle"),
        ("A-I4_vs_A-V1", 0.0, "diamond"),
        ("A-Q1_vs_A-V2", 7.0, "square"),
    ]

    for r_idx, (sk, rlabel) in enumerate(forest_rows):
        cy = fy_top + r_idx * frow_h
        if r_idx > 0:
            svg.append(f'<line x1="{fx0:.2f}" y1="{cy - frow_h / 2.0:.2f}" x2="{fx1:.2f}" y2="{cy - frow_h / 2.0:.2f}" stroke="{p["grid"]}" stroke-opacity="0.55" stroke-width="0.8" />')

        # Determine if row has any significant gain or regression for row emphasis
        row_entries = [mcnemar[pk]["suites"][sk] for pk, _, _ in pairs]
        has_reg = any(e["bh_significant_q05"] and e["delta_pp"] < 0 for e in row_entries)
        has_gain = any(e["bh_significant_q05"] and e["delta_pp"] > 0 for e in row_entries)

        svg.append(
            svg_text(
                fx0 - 12,
                cy,
                rlabel,
                fill=p["signal_vermilion"] if has_reg else (p["ink_primary"] if has_gain else p["ink_secondary"]),
                size=12.0,
                weight=700 if (has_reg or has_gain) else 400,
                anchor="end",
                baseline="central",
            )
        )

        for pk, dy, shp in pairs:
            e = mcnemar[pk]["suites"][sk]
            dpp = e["delta_pp"]
            lo, hi = newcombe_paired_ci_pp(e["n11"], e["n10_cand_only"], e["n01_ref_only"], e["n00"])
            sig = e["bh_significant_q05"]
            if sig and dpp > 0:
                col = p["strata_primary"]
            elif sig and dpp < 0:
                col = p["signal_vermilion"]
            else:
                col = p["vanilla_neutral"]

            yy = cy + dy
            x_lo, x_hi, x_pt = fsx(lo), fsx(hi), fsx(dpp)
            sw = 2.1 if sig else 1.4
            svg.append(f'<line x1="{x_lo:.2f}" y1="{yy:.2f}" x2="{x_hi:.2f}" y2="{yy:.2f}" stroke="{col}" stroke-width="{sw}" />')
            # End caps
            svg.append(f'<line x1="{x_lo:.2f}" y1="{yy - 2.5:.2f}" x2="{x_lo:.2f}" y2="{yy + 2.5:.2f}" stroke="{col}" stroke-width="{sw}" />')
            svg.append(f'<line x1="{x_hi:.2f}" y1="{yy - 2.5:.2f}" x2="{x_hi:.2f}" y2="{yy + 2.5:.2f}" stroke="{col}" stroke-width="{sw}" />')

            if shp == "circle":
                svg.append(marker_circle(x_pt, yy, 3.6 if sig else 3.1, col, p["ground"], 1.0))
            elif shp == "diamond":
                svg.append(marker_diamond(x_pt, yy, 4.3 if sig else 3.6, col, p["ground"], 1.0))
            else:
                svg.append(marker_square(x_pt, yy, 6.8 if sig else 5.8, col, p["ground"], 1.0))

        # Concise right-column statistical readout (data-driven!)
        rx_note = fx1 + 10
        if sk == "ruler_n96":
            d0 = row_entries[0]["delta_pp"]
            svg.append(svg_text(rx_note, cy, f"+{d0:.1f} pp*", fill=p["strata_primary"], size=11.2, weight=700, family="IBM Plex Mono", baseline="central"))
        elif sk == "mrcr_avg3":
            dmin = min(e["delta_pp"] for e in row_entries)
            dmax = max(e["delta_pp"] for e in row_entries)
            svg.append(svg_text(rx_note, cy, f"+{dmin:.1f}–{dmax:.1f} pp*", fill=p["strata_primary"], size=10.8, weight=700, family="IBM Plex Mono", baseline="central"))
        elif sk == "bfcl_irrelevance":
            d_lora = row_entries[1]["delta_pp"]
            d_q1_irr = row_entries[2]["delta_pp"]
            svg.append(svg_text(rx_note, cy, f"+{d_lora:.1f}* LoRA, +{d_q1_irr:.1f}* Q3_K", fill=p["strata_primary"], size=10.0, weight=700, family="IBM Plex Mono", baseline="central"))
        elif sk == "harbor_tb2":
            dmin_tb = min(e["delta_pp"] for e in row_entries)
            dmax_tb = max(e["delta_pp"] for e in row_entries)
            svg.append(svg_text(rx_note, cy, f"Parity (+{dmin_tb:.0f} to +{dmax_tb:.0f})", fill=p["ink_muted"], size=10.6, family="IBM Plex Mono", baseline="central"))
        elif sk == "humanevalplus_avg3":
            d_q1 = row_entries[2]["delta_pp"]
            svg.append(svg_text(rx_note, cy, f"−{abs(d_q1):.1f}* Q3_K", fill=p["signal_vermilion"], size=11.0, weight=700, family="IBM Plex Mono", baseline="central"))
        else:
            svg.append(svg_text(rx_note, cy, "Parity", fill=p["ink_muted"], size=11.0, baseline="central"))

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
# FIGURE 5: Reasoning Failure Tax & Wall-Socket Energy per Solve (1200 x 680)
# ===========================================================================
def render_fig5(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 692
    svg_h = 490

    te = data["token_eff"]
    ai1_s = te["arms"]["A-I1"]["suites"]
    av1_s = te["arms"]["A-V1"]["suites"]

    top_suites = [
        ("bfcl_schema", "BFCL Schema", 350),
        ("mmlu_pro", "MMLU-Pro", None),
        ("humanevalplus_avg3", "HumanEval+", None),
        ("gpqa_diamond_avg3", "GPQA-Diamond", None),
        ("livecodebench_16k", "LiveCodeBench", None),
        ("aime2025_avg3", "AIME 2025", None),
    ]

    energy_suites = [
        ("aime2025_avg3", "AIME 2025"),
        ("livecodebench_16k", "LiveCodeBench 16K"),
        ("gpqa_diamond_avg3", "GPQA-Diamond"),
        ("humanevalplus_avg3", "HumanEval+"),
        ("bfcl_schema", "BFCL Schema"),
    ]

    max_burn_ratio = max(ai1_s[sk]["failed_output_median"] / ai1_s[sk]["solved_output_median"] for sk, _, _ in top_suites)
    c16_gains = [av1_s[sk]["kj_per_solve_conc"] / ai1_s[sk]["kj_per_solve_conc"] for sk, _ in energy_suites]
    c16_lo, c16_hi = min(c16_gains), max(c16_gains)
    gpqa_kj = ai1_s["gpqa_diamond_avg3"]["kj_per_solve_conc"]
    gpqa_usd = (gpqa_kj / 3600.0) * 0.092

    headline = (
        f"Failed traces burn up to {max_burn_ratio:.1f}× more tokens; "
        f"faster decode & 16-stream batching cut energy per solve 8×–10×"
    )
    subtitle = (
        f"Per-case output tokens on Strata-AGX IQ3_XXS (4× RTX 4090) and wall-socket energy per solve "
        f"across c=1 and c=16 ({c16_lo:.1f}×–{c16_hi:.1f}× engine gain at matched c=16)."
    )
    footer = (
        f"Source: 2026-12-21 token-efficiency traces (7,000+ cases). BFCL plots 350 stratified dots (medians/IQRs on full n=5,051); "
        f"all other suites plot 100% of cases unclamped. Energy = effective output tokens/solve × measured wall J/tok ((GPU+CPU) × 1.10 PSU/wall overhead); "
        f"e.g. {gpqa_kj:.2f} kJ ≈ ${gpqa_usd:.5f} at $0.092/kWh."
    )

    svg: list[str] = []

    # ---- TOP PANEL: Paired Log10 Dot-Cloud Strip Distributions (y=0..278) ----
    svg.append(svg_text(0, 15, "Output tokens per case (log10 scale)", fill=p["ink_primary"], size=15.0, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(
        svg_mixed_text(
            1112,
            15,
            [
                ("● ", {"size": 12, "fill": p["strata_primary"]}),
                ("Solved (left)    ", {"size": 12, "fill": p["ink_secondary"]}),
                ("● ", {"size": 12, "fill": p["signal_vermilion"]}),
                ("Failed (right)    ", {"size": 12, "fill": p["ink_secondary"]}),
                ("◆ ", {"size": 12, "fill": p["ink_primary"]}),
                ("Median & 25–75% IQR", {"size": 12, "fill": p["ink_secondary"]}),
            ],
            anchor="end",
        )
    )

    tx0, tx1 = 56.0, 1084.0
    ty0, ty1 = 50.0, 232.0
    ly_min, ly_max = math.log10(5.0), math.log10(26000.0)

    def tsy(tok: float) -> float:
        clamped = max(5.0, min(25000.0, tok))
        return ty1 - (math.log10(clamped) - ly_min) / (ly_max - ly_min) * (ty1 - ty0)

    y_ticks = [(10, "10"), (30, "30"), (100, "100"), (300, "300"), (1000, "1K"), (3000, "3K"), (10000, "10K")]
    for tv, tlbl in y_ticks:
        yy = tsy(tv)
        if tv == 10000:
            svg.append(
                f'<line x1="{tx0:.2f}" y1="{yy:.2f}" x2="{tx1:.2f}" y2="{yy:.2f}" stroke="{p["signal_vermilion"]}" stroke-opacity="0.50" stroke-width="1.2" stroke-dasharray="4 3" data-role="ref-line" />'
            )
            svg.append(svg_text(tx0 + 8, yy - 7, "~10K reasoning cap", fill=p["ink_muted"], size=11, italic=True))
        else:
            svg.append(f'<line x1="{tx0:.2f}" y1="{yy:.2f}" x2="{tx1:.2f}" y2="{yy:.2f}" stroke="{p["grid"]}" stroke-width="1.0" />')
        svg.append(svg_text(tx0 - 10, yy, tlbl, fill=p["ink_muted"], size=11.5, family="IBM Plex Mono", anchor="end", baseline="central"))

    svg.append(f'<line x1="{tx0:.2f}" y1="{ty1:.2f}" x2="{tx1:.2f}" y2="{ty1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.5" />')

    rng = random.Random(42)
    col_step = (tx1 - tx0) / len(top_suites)

    for idx, (sk, label, sample_cap) in enumerate(top_suites):
        s = ai1_s[sk]
        cx = tx0 + (idx + 0.5) * col_step
        cx_s = cx - 28.0
        cx_f = cx + 28.0

        solved_cases = [c[0] for c in s["cases"] if c[3] == 1 and c[0] is not None and c[0] > 0]
        failed_cases = [c[0] for c in s["cases"] if c[3] == 0 and c[0] is not None and c[0] > 0]

        if sample_cap is not None and (len(solved_cases) + len(failed_cases)) > sample_cap:
            tot = len(solved_cases) + len(failed_cases)
            n_s = max(1, int(round(sample_cap * len(solved_cases) / tot)))
            n_f = max(1, sample_cap - n_s)
            plot_s = rng.sample(solved_cases, min(n_s, len(solved_cases)))
            plot_f = rng.sample(failed_cases, min(n_f, len(failed_cases)))
        else:
            plot_s = solved_cases
            plot_f = failed_cases

        dot_r = 1.55 if len(plot_s) + len(plot_f) > 700 else (1.95 if len(plot_s) + len(plot_f) > 250 else 2.4)
        op_s = 0.28 if len(plot_s) > 600 else 0.42
        op_f = 0.34 if len(plot_f) > 250 else 0.48

        # Dot clouds
        dots_svg = [f'<g fill="{p["strata_primary"]}" fill-opacity="{op_s:.2f}">']
        for val in plot_s:
            jx = cx_s + rng.uniform(-16.0, 16.0)
            dots_svg.append(f'<circle cx="{jx:.1f}" cy="{tsy(val):.1f}" r="{dot_r:.2f}" />')
        dots_svg.append("</g>")
        dots_svg.append(f'<g fill="{p["signal_vermilion"]}" fill-opacity="{op_f:.2f}">')
        for val in plot_f:
            jx = cx_f + rng.uniform(-16.0, 16.0)
            dots_svg.append(f'<circle cx="{jx:.1f}" cy="{tsy(val):.1f}" r="{dot_r:.2f}" />')
        dots_svg.append("</g>")
        svg.append("".join(dots_svg))

        # Exact IQR vertical bars + high-contrast median diamonds (computed on 100% of cases!)
        s_med = s["solved_output_median"]
        f_med = s["failed_output_median"]
        s_q25, s_q75 = s["solved_output_iqr"]
        f_q25, f_q75 = s["failed_output_iqr"]

        # Haloed IQR bars
        for x_bar, q25, q75, med, col in [
            (cx_s, s_q25, s_q75, s_med, p["strata_primary"]),
            (cx_f, f_q25, f_q75, f_med, p["signal_vermilion"]),
        ]:
            y_lo, y_hi, y_m = tsy(q25), tsy(q75), tsy(med)
            svg.append(f'<line x1="{x_bar:.2f}" y1="{y_lo:.2f}" x2="{x_bar:.2f}" y2="{y_hi:.2f}" stroke="{p["ground"]}" stroke-width="4.4" stroke-linecap="round" />')
            svg.append(f'<line x1="{x_bar:.2f}" y1="{y_lo:.2f}" x2="{x_bar:.2f}" y2="{y_hi:.2f}" stroke="{p["ink_primary"]}" stroke-width="2.2" stroke-linecap="round" />')
            svg.append(marker_diamond(x_bar, y_m, 5.6, col, p["ground"], 1.6))

        # Clean unboxed ratio header directly above suite column at consistent top rail (y=41)
        ratio = f_med / s_med
        is_big = ratio >= 2.5
        svg.append(
            svg_text(
                cx,
                41,
                f"{ratio:.1f}×",
                fill=p["signal_vermilion"] if is_big else p["ink_muted"],
                size=14.0 if is_big else 12.5,
                weight=700,
                family="IBM Plex Mono",
                anchor="middle",
            )
        )

        # Suite label + exact medians below x-axis (clean 4px+ gap)
        svg.append(svg_text(cx, ty1 + 19, label, fill=p["ink_primary"], size=12.5, weight=700, anchor="middle"))
        svg.append(
            svg_text(
                cx,
                ty1 + 38,
                f"{fmt_k(s_med)} vs {fmt_k(f_med)}",
                fill=p["ink_muted"],
                size=11.0,
                family="IBM Plex Mono",
                anchor="middle",
            )
        )

    # Divider between Top and Bottom panels
    y_div = 286.0
    svg.append(f'<line x1="0" y1="{y_div:.2f}" x2="1112" y2="{y_div:.2f}" stroke="{p["grid"]}" stroke-width="1.2" />')

    # ---- BOTTOM PANEL: Shared Log10 4-Point Energy-per-Solve Rail (y=300..490) ----
    svg.append(
        svg_text(0, 310, "Wall-socket energy per solved problem (kJ, log10 — includes wasted tokens from failures)", fill=p["ink_primary"], size=14.6, weight=700, tracking="-0.01em", role="panel-title")
    )
    svg.append(
        svg_mixed_text(
            1112,
            310,
            [
                ("■ ", {"size": 11.5, "fill": p["strata_primary"]}),
                ("Strata c=16   ", {"size": 11.2, "fill": p["strata_primary"], "weight": 700}),
                ("□ ", {"size": 11.5, "fill": p["vanilla_neutral"]}),
                ("Vanilla c=16   ", {"size": 11.2, "fill": p["ink_muted"]}),
                ("● ", {"size": 11.5, "fill": p["strata_cobalt"]}),
                ("Strata c=1   ", {"size": 11.2, "fill": p["ink_secondary"]}),
                ("○ ", {"size": 11.5, "fill": p["vanilla_neutral"]}),
                ("Vanilla c=1", {"size": 11.2, "fill": p["ink_muted"]}),
            ],
            anchor="end",
        )
    )

    ex0, ex1 = 166.0, 886.0
    el_min, el_max = math.log10(0.08), math.log10(70.0)

    def esx(kj: float) -> float:
        return ex0 + (math.log10(kj) - el_min) / (el_max - el_min) * (ex1 - ex0)

    ey_top = 340.0
    erow_h = 26.5
    ey_bot = ey_top + (len(energy_suites) - 1) * erow_h + 15

    for ev, elbl in [(0.1, "0.1"), (0.2, "0.2"), (0.5, "0.5"), (1, "1"), (2, "2"), (5, "5"), (10, "10"), (30, "30"), (50, "50 kJ")]:
        xx = esx(ev)
        svg.append(f'<line x1="{xx:.2f}" y1="{ey_top - 10:.2f}" x2="{xx:.2f}" y2="{ey_bot:.2f}" stroke="{p["grid"]}" stroke-width="1.0" />')
        svg.append(svg_text(xx, ey_bot + 16, elbl, fill=p["ink_muted"], size=11.5, family="IBM Plex Mono", anchor="middle"))
    svg.append(f'<line x1="{ex0:.2f}" y1="{ey_bot:.2f}" x2="{ex1:.2f}" y2="{ey_bot:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.4" />')

    for idx, (sk, lbl) in enumerate(energy_suites):
        cy = ey_top + idx * erow_h
        kj_v1 = av1_s[sk]["kj_per_solve_c1"]
        kj_v16 = av1_s[sk]["kj_per_solve_conc"]
        kj_i1_c1 = ai1_s[sk]["kj_per_solve_c1"]
        kj_i1_c16 = ai1_s[sk]["kj_per_solve_conc"]
        reduction = kj_v1 / kj_i1_c16
        c16_ratio = kj_v16 / kj_i1_c16

        x16, xv16, x1, xv = esx(kj_i1_c16), esx(kj_v16), esx(kj_i1_c1), esx(kj_v1)

        svg.append(svg_text(ex0 - 14, cy, lbl, fill=p["ink_primary"], size=12.5, weight=700, anchor="end", baseline="central"))
        # Subtle baseline guide to left axis
        svg.append(f'<line x1="{ex0:.2f}" y1="{cy:.2f}" x2="{x16:.2f}" y2="{cy:.2f}" stroke="{p["grid"]}" stroke-width="1.2" />')
        # Compression rail segments: c=16 <-- c=1 (bold Viridian), c=1 <-- Vanilla c=1 (muted Cobalt)
        svg.append(f'<line x1="{x16:.2f}" y1="{cy:.2f}" x2="{x1:.2f}" y2="{cy:.2f}" stroke="{p["strata_primary"]}" stroke-width="2.6" />')
        svg.append(f'<line x1="{x1:.2f}" y1="{cy:.2f}" x2="{xv:.2f}" y2="{cy:.2f}" stroke="{p["strata_cobalt"]}" stroke-width="1.8" />')

        svg.append(marker_circle(xv, cy, 4.4, p["ground"], p["vanilla_neutral"], 1.9))
        svg.append(marker_circle(x1, cy, 4.4, p["strata_cobalt"], p["ground"], 1.4))
        svg.append(marker_square(xv16, cy, 7.6, p["ground"], p["vanilla_neutral"], 1.8))
        svg.append(marker_square(x16, cy, 8.6, p["strata_primary"], p["ground"], 1.4))

        # Collision-free inline values: c=16 left of square, c=1 above cobalt dot, Vanilla c=1 right of open circle
        svg.append(
            svg_text(x16 - 10, cy, f"{kj_i1_c16:.2f} kJ", fill=p["strata_primary"], size=11.8, weight=700, family="IBM Plex Mono", anchor="end", baseline="central")
        )
        svg.append(
            svg_text(x1 - 9, cy - 8, f"{kj_i1_c1:.1f}" if kj_i1_c1 >= 10 else f"{kj_i1_c1:.2f}", fill=p["strata_cobalt"], size=10.6, family="IBM Plex Mono", anchor="end", baseline="central")
        )
        svg.append(
            svg_text(xv + 10, cy, f"{kj_v1:.1f} kJ" if kj_v1 >= 10 else f"{kj_v1:.2f} kJ", fill=p["vanilla_neutral"], size=11.3, family="IBM Plex Mono", anchor="start", baseline="central")
        )

        # Dedicated right-aligned compression multiplier column (shows both vs. Vanilla c=1 and matched c=16!)
        svg.append(
            svg_mixed_text(
                1110,
                cy,
                [
                    (f"{reduction:.1f}× less  ", {"family": "IBM Plex Mono", "size": 12.0, "weight": 700, "fill": p["strata_primary"]}),
                    (f"({c16_ratio:.1f}× @c=16)", {"family": "IBM Plex Mono", "size": 10.6, "fill": p["ink_muted"]}),
                ],
                anchor="end",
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
# FIGURE 6: Live Multi-Turn Docker Agent Trajectories (TB2) (1200 x 520)
# ===========================================================================
def render_fig6(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 520
    svg_h = 356

    te = data["token_eff"]["arms"]
    tb_i1 = te["A-I1"]["harbor_tb2"]
    tasks = tb_i1["tasks"]  # [output_tokens, input_tokens, cache_tokens, n_episodes, wall_s, passed]

    s_out_med = tb_i1["solved_output_median"]
    f_out_med = tb_i1["failed_output_median"]
    s_wall_med = tb_i1["solved_wall_s_median"] / 60.0
    f_wall_med = tb_i1["failed_wall_s_median"] / 60.0
    s_turns_med = tb_i1["solved_turns_median"]
    burn_ratio = f_out_med / s_out_med

    headline = (
        f"{tb_i1['prefix_cache_hit_pct']:.0f}% KV prefix reuse solves "
        f"{tb_i1['n_solved']} of {tb_i1['n_total']} Docker engineering tasks in {s_wall_med:.1f} minutes median"
    )
    subtitle = (
        f"Harbor Terminal-Bench 2.0 multi-turn trajectories on 4× RTX 4090: solved runs finish in "
        f"{s_out_med / 1000.0:.0f}K tokens versus {f_out_med / 1000.0:.0f}K on failed runs."
    )
    footer = (
        "Source: 4× RTX 4090 Harbor Terminal-Bench 2.0 (2026-12-21, n=30 Docker tasks). "
        "Bubble area = agent turns (4–76); prefix reuse = cached ÷ total input."
    )

    svg: list[str] = []

    # ---- LEFT PANEL: 30-Task Bubble Log-Scatter (0..646; plot 48..630) ----
    lx0, lx1 = 50.0, 628.0
    py0, py1 = 42.0, 304.0
    lmin, lmax = math.log10(2500.0), math.log10(900000.0)
    ymax = 66.0

    def sx(tok: float) -> float:
        return lx0 + (math.log10(tok) - lmin) / (lmax - lmin) * (lx1 - lx0)

    def sy(mins: float) -> float:
        return py1 - (mins / ymax) * (py1 - py0)

    svg.append(svg_text(0, 18, "30 Docker task trajectories (Strata-AGX IQ3_XXS)", fill=p["ink_primary"], size=15.0, weight=700, tracking="-0.01em", role="panel-title"))

    for mv in [0, 10, 20, 30, 40, 50, 60]:
        yy = sy(mv)
        svg.append(f'<line x1="{lx0:.2f}" y1="{yy:.2f}" x2="{lx1:.2f}" y2="{yy:.2f}" stroke="{p["rule_strong"] if mv == 0 else p["grid"]}" stroke-width="{1.5 if mv == 0 else 1.0}" />')
        svg.append(svg_text(lx0 - 10, yy, f"{mv}m", fill=p["ink_muted"], size=11.5, family="IBM Plex Mono", anchor="end", baseline="central"))

    for tv, tlbl in [(5000, "5K"), (10000, "10K"), (25000, "25K"), (50000, "50K"), (100000, "100K"), (250000, "250K"), (600000, "600K")]:
        xx = sx(tv)
        svg.append(f'<line x1="{xx:.2f}" y1="{py0:.2f}" x2="{xx:.2f}" y2="{py1:.2f}" stroke="{p["grid"]}" stroke-opacity="0.55" stroke-width="0.9" />')
        svg.append(f'<line x1="{xx:.2f}" y1="{py1:.2f}" x2="{xx:.2f}" y2="{py1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
        svg.append(svg_text(xx, py1 + 20, tlbl, fill=p["ink_muted"], size=11.5, family="IBM Plex Mono", anchor="middle"))
    svg.append(svg_text((lx0 + lx1) / 2.0, py1 + 42, "Total output tokens per task (log10)", fill=p["ink_secondary"], size=12.5, anchor="middle"))

    # Subtle dotted median crosshairs (no colored quadrant boxes!)
    xm_s, ym_s = sx(s_out_med), sy(s_wall_med)
    xm_f, ym_f = sx(f_out_med), sy(f_wall_med)
    svg.append(f'<line x1="{xm_s:.2f}" y1="{py0:.2f}" x2="{xm_s:.2f}" y2="{py1:.2f}" stroke="{p["strata_primary"]}" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="3 3" data-role="ref-line" />')
    svg.append(f'<line x1="{lx0:.2f}" y1="{ym_s:.2f}" x2="{lx1:.2f}" y2="{ym_s:.2f}" stroke="{p["strata_primary"]}" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="3 3" data-role="ref-line" />')
    svg.append(f'<line x1="{xm_f:.2f}" y1="{py0:.2f}" x2="{xm_f:.2f}" y2="{py1:.2f}" stroke="{p["signal_vermilion"]}" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="3 3" data-role="ref-line" />')
    svg.append(f'<line x1="{lx0:.2f}" y1="{ym_f:.2f}" x2="{lx1:.2f}" y2="{ym_f:.2f}" stroke="{p["signal_vermilion"]}" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="3 3" data-role="ref-line" />')

    # Draw largest bubbles first so smaller ones stay visible on top
    k_rad = 1.60
    sorted_tasks = sorted(tasks, key=lambda t: t[3], reverse=True)
    for out_tok, _in_tok, _c_tok, n_ep, wall_s, passed in sorted_tasks:
        cx = sx(out_tok)
        cy = sy(wall_s / 60.0)
        r = math.sqrt(max(1, n_ep)) * k_rad
        if passed:
            svg.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r + 0.9:.2f}" fill="none" stroke="{p["ground"]}" stroke-width="1.3" />')
            svg.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{rgba(p["strata_primary"], 0.42)}" stroke="{p["strata_primary"]}" stroke-width="1.5" />')
        else:
            svg.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{rgba(p["signal_vermilion"], 0.12)}" stroke="{p["signal_vermilion"]}" stroke-width="1.5" />')
            cr = max(3.6, min(5.5, r * 0.52))
            svg.append(marker_cross(cx, cy, cr, p["signal_vermilion"], 2.1))

    # Clean unboxed median notes placed in empty whitespace pockets
    svg.append(
        svg_text(lx0 + 8, ym_s - 7, f"Solved med: {s_out_med / 1000:.0f}K · {s_wall_med:.1f}m", fill=p["strata_primary"], size=11.0, weight=700, family="IBM Plex Mono")
    )
    svg.append(
        svg_text(lx0 + 8, ym_f - 7, f"Failed med: {f_out_med / 1000:.0f}K · {f_wall_med:.1f}m", fill=p["signal_vermilion"], size=11.0, weight=700, family="IBM Plex Mono")
    )

    # Unboxed bubble-size & status key cleanly placed in top-left whitespace (empty above 45m, <25K tok!)
    kx = lx0 + 12
    svg.append(
        svg_mixed_text(
            kx,
            py0 + 16,
            [
                ("● ", {"size": 12, "fill": p["strata_primary"]}),
                (f"Solved ({tb_i1['n_solved']})    ", {"size": 11.5, "weight": 700, "fill": p["strata_primary"]}),
                ("× ", {"size": 13, "weight": 700, "fill": p["signal_vermilion"]}),
                (f"Failed ({tb_i1['n_failed']})", {"size": 11.5, "weight": 700, "fill": p["signal_vermilion"]}),
            ],
        )
    )
    # 3 nested/adjacent area-reference bubbles (10 / 30 / 60 turns)
    by_ref = py0 + 44
    svg.append(svg_text(kx, by_ref, "Turns:", fill=p["ink_muted"], size=11, baseline="central"))
    cur_x = kx + 50
    for turns in [10, 30, 60]:
        rr = math.sqrt(turns) * k_rad
        svg.append(f'<circle cx="{cur_x + rr:.2f}" cy="{by_ref:.2f}" r="{rr:.2f}" fill="none" stroke="{p["ink_muted"]}" stroke-width="1.2" />')
        svg.append(svg_text(cur_x + 2 * rr + 4, by_ref, str(turns), fill=p["ink_muted"], size=10.5, family="IBM Plex Mono", baseline="central"))
        cur_x += 2 * rr + 24

    # ---- RIGHT PANEL: Horizontal 0-100% Stacked Prefix Reuse Bars (664..1112) ----
    rx_left = 664.0
    bx0, bx1 = 816.0, 998.0
    bar_w = bx1 - bx0

    svg.append(svg_text(rx_left, 18, "Prefix cache hit & pass rate (5 Ada arms)", fill=p["ink_primary"], size=15.0, weight=700, tracking="-0.01em", role="panel-title"))

    bar_arms = [
        ("A-Q1", "Strata Q3_K_XXS", p["strata_cobalt"]),
        ("A-I1", "Strata IQ3_XXS", p["strata_primary"]),
        ("A-I4", "Strata IQ3+BF16+LoRA", p["strata_cobalt"]),
        ("A-V1", "Vanilla IQ3_XXS", p["vanilla_neutral"]),
        ("A-V2", "Vanilla Q3_K_XXS", p["vanilla_neutral"]),
    ]

    by0 = 56.0
    brow_h = 34.0
    bar_h = 16.0
    by_bot = by0 + (len(bar_arms) - 1) * brow_h + 18

    for pv in [0, 50, 100]:
        xx = bx0 + (pv / 100.0) * bar_w
        svg.append(f'<line x1="{xx:.2f}" y1="{by0 - 12:.2f}" x2="{xx:.2f}" y2="{by_bot:.2f}" stroke="{p["rule_strong"] if pv == 0 else p["grid"]}" stroke-width="{1.4 if pv == 0 else 1.0}" />')
        svg.append(svg_text(xx, by_bot + 15, f"{pv}%", fill=p["ink_muted"], size=11, family="IBM Plex Mono", anchor="middle"))

    for idx, (aid, lbl, col) in enumerate(bar_arms):
        h = te[aid]["harbor_tb2"]
        pct = h["prefix_cache_hit_pct"]
        passed = h["n_solved"]
        tot = h["n_total"]
        cy = by0 + idx * brow_h
        w_cached = (pct / 100.0) * bar_w
        w_fresh = bar_w - w_cached

        svg.append(
            svg_text(
                bx0 - 12,
                cy,
                lbl,
                fill=p["ink_primary"] if aid in ("A-I1", "A-Q1") else p["ink_secondary"],
                size=11.8,
                weight=700 if aid in ("A-I1", "A-Q1") else 400,
                anchor="end",
                baseline="central",
            )
        )
        # Cached fill + subtle fresh remainder
        svg.append(f'<rect x="{bx0:.2f}" y="{cy - bar_h / 2:.2f}" width="{w_cached:.2f}" height="{bar_h:.2f}" rx="1.5" fill="{col}" />')
        svg.append(
            f'<rect x="{bx0 + w_cached:.2f}" y="{cy - bar_h / 2:.2f}" width="{w_fresh:.2f}" height="{bar_h:.2f}" fill="{p["surface"]}" stroke="{p["rule_strong"]}" stroke-width="0.9" />'
        )
        svg.append(
            svg_mixed_text(
                bx1 + 10,
                cy,
                [
                    (f"{pct:.1f}% ", {"family": "IBM Plex Mono", "size": 12.0, "weight": 700, "fill": col if aid in ("A-I1", "A-Q1") else p["ink_secondary"]}),
                    (f"{passed}/{tot}", {"family": "IBM Plex Mono", "size": 11.5, "weight": 700 if passed >= 22 else 400, "fill": p["ink_primary"] if passed >= 22 else p["ink_muted"]}),
                ],
                baseline="central",
            )
        )

    # Inline stacked-bar key (neutral swatch for Cached input across all arm colors)
    svg.append(
        svg_mixed_text(
            bx0,
            by_bot + 36,
            [
                ("■ ", {"size": 11.5, "fill": p["ink_secondary"]}),
                ("Cached input   ", {"size": 11.5, "fill": p["ink_secondary"]}),
                ("□ ", {"size": 11.5, "fill": p["ink_muted"]}),
                ("Fresh input", {"size": 11.5, "fill": p["ink_muted"]}),
            ],
        )
    )

    # Clean unboxed 2-line typographic comparison summary below divider
    y_sum = by_bot + 54
    svg.append(f'<line x1="{rx_left:.2f}" y1="{y_sum:.2f}" x2="1112" y2="{y_sum:.2f}" stroke="{p["grid"]}" stroke-width="1.0" />')
    svg.append(
        svg_mixed_text(
            rx_left,
            y_sum + 22,
            [
                ("● Solved med:  ", {"size": 12.0, "weight": 700, "fill": p["strata_primary"]}),
                (f"{s_out_med / 1000:.0f}K out · {s_turns_med:.1f} turns · {s_wall_med:.1f} min", {"family": "IBM Plex Mono", "size": 11.8, "fill": p["ink_primary"]}),
            ],
        )
    )
    svg.append(
        svg_mixed_text(
            rx_left,
            y_sum + 44,
            [
                ("× Failed med:  ", {"size": 12.0, "weight": 700, "fill": p["signal_vermilion"]}),
                (f"{f_out_med / 1000:.0f}K out · {f_wall_med:.1f} min ({burn_ratio:.1f}× tokens)", {"family": "IBM Plex Mono", "size": 11.8, "fill": p["ink_secondary"]}),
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
# FIGURE 7: Qwen4-35B-A3B vs. Qwen3.8-Flash-Next (125B) Butterfly (1200 x 620)
# ===========================================================================
def render_fig7(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 620
    svg_h = 424

    w3 = data["wave3"]
    fb = data["fair_bench"]
    q4 = data["qwen4"]["phase4b_agx_36fa869ea"]
    sv = data["serving"]
    fr = data["frontier"]

    # Helper to pull Qwen3.8 scores directly from frontier_summary.json
    fr_map: dict[str, float] = {}
    for dv in fr["domains"].values():
        for s in dv["suites"]:
            fr_map[s["benchmark"]] = s["score"]
    ref_map = {r["benchmark"]: r["agx_iq3s"] for r in fr["reference_anchor"]}

    # Pull matched-commit (2026-12-14) Qwen4 & Qwen3.8 speed benchmarks directly from fair_bench_summary.json
    fb_pref = {r["label"]: r["agx_tok_s"] for r in fb["prefill_curve"]}
    q38_w1_qps = next(r["agx_goodput_qps"] for r in sv["goodput_rows"] if r["id"] == "aiperf_w1")
    q4_w1_qps = fb["aiperf_w1_w4_a754e3e24"]["w1_c8"]["goodput_qps"]

    q4_pref_64 = fb_pref["64K"]
    q38_pref_64 = fb["qwen38_block_c"]["prefill"]["64K"]["tok_s"]
    q4_pref_256 = fb_pref["256K"]
    q38_pref_256 = fb["qwen38_block_c"]["prefill"]["256K"]["tok_s"]
    q4_boot = fb["footprint"]["agx_boot_s"]
    q38_boot = fb["qwen38_block_c"]["cold_boot_s"]
    q4_dec4 = fb["decode_ladder"]["agx"]["c4_512"]["agg_tok_s_median"]
    q38_dec4 = fb["qwen38_block_c"]["decode"]["c4_512"]["agg_tok_s_median"]

    speed_rows = [
        ("16K Chat (8 users)*", q4_w1_qps / q38_w1_qps, f"{q4_w1_qps:.2f} vs {q38_w1_qps:.2f} req/s"),
        ("256K Cold Prefill", q4_pref_256 / q38_pref_256, f"{q4_pref_256 / 1000:.1f}K vs {q38_pref_256 / 1000:.1f}K tok/s"),
        ("Cold Server Boot", q38_boot / q4_boot, f"{q4_boot:.1f} s vs {q38_boot:.1f} s"),
        ("64K Cold Prefill", q4_pref_64 / q38_pref_64, f"{q4_pref_64 / 1000:.1f}K vs {q38_pref_64 / 1000:.1f}K tok/s"),
        ("4-User Decode", q4_dec4 / q38_dec4, f"{fmt_int(q4_dec4)} vs {fmt_int(q38_dec4)} tok/s"),
    ]

    acc_rows = [
        ("NoLiMa (n=150)", q4["wave3a"]["inspect_nolima"]["accuracy_pct"], fr_map["nolima"]),
        ("GraphWalks (n=100)", q4["wave3a"]["inspect_graphwalks"]["accuracy_pct"], fr_map["graphwalks"]),
        ("BIG-Bench Hard (n=500)", q4["wave2b"]["inspect_bbh"]["accuracy_pct"], fr_map["bbh_full"]),
        ("BABILong (n=120)", q4["wave3a"]["inspect_babilong"]["accuracy_pct"], fr_map["babilong"]),
        ("BFCL Multi-Turn (n=150)", q4["wave2b"]["inspect_bfcl_multiturn"]["accuracy_pct"], fr_map["bfcl_multiturn"]),
        ("GPQA-Diamond (n=198)", w3["quality_qwen4"]["gpqa_diamond"]["agx_pct"], ref_map["gpqa_diamond"]),
        ("MultiPL-E C++17 (n=160)", q4["wave3b"]["inspect_multipl_e"]["accuracy_pct"], fr_map["multipl_e_cpp"]),
        ("HumanEval+ (n=164)", w3["quality_qwen4"]["humaneval_plus"]["agx_pct"], fr_map["humaneval_plus"]),
        ("MMLU-Pro (n=1,000)", q4["wave2b"]["inspect_aa_mmlu_pro"]["accuracy_pct"], fr_map["mmlu_pro"]),
        ("AIME 2025 (n=30)", w3["quality_qwen4"]["aime2025"]["agx_pct"], ref_map["aime2025"]),
        ("Aider Polyglot (n=60)", q4["wave3b"]["inspect_aider_polyglot"]["accuracy_pct"], fr_map["aider_polyglot"]),
    ]

    sv_pk_agx = sv["prefill_curve"]["peak_agx_tok_s"] / 1000.0
    sv_pk_van = sv["prefill_curve"]["peak_vanilla_tok_s"] / 1000.0
    sv_pk_x = sv["prefill_curve"]["speedup_range_x"][1]

    headline = "Qwen4-35B leads speed and long-context tracking; Qwen3.8-125B holds the deep STEM and coding edge"
    subtitle = "Matched benchmarks on 4× RTX 4090 under Strata-AGX: Qwen4-35B-A3B (IQ3_XXS) vs. Qwen3.8-Flash-Next 125B (IQ3_S)."
    footer = (
        f"Source: 4× RTX 4090 receipts (2026-12-08, 2026-12-13, 2026-12-14 matched-commit speeds, 2026-12-17); deltas computed from unrounded scores. "
        f"*16K Chat compares 2026-12-14 Qwen4 vs. 2026-12-08 Qwen3.8 (closed-loop c=8 vs. 0.5 req/s offered, 89% pass); Qwen3.8 gains {sv_pk_x:.2f}× prefill ({sv_pk_agx:.1f}K vs. {sv_pk_van:.1f}K) over Vanilla."
    )

    svg: list[str] = []
    x_zero = 640.0

    # Directional column banner above spine
    svg.append(
        svg_text(x_zero - 14, 16, "◄  Qwen4-35B-A3B (IQ3_XXS) leads", fill=p["strata_primary"], size=13.5, weight=700, anchor="end")
    )
    svg.append(
        svg_text(x_zero + 14, 16, "Qwen3.8-125B (IQ3_S) leads  ►", fill=p["strata_cobalt"], size=13.5, weight=700, anchor="start")
    )

    # ---- TOP TIER: Speed & Concurrency Multipliers (y=32..162) ----
    svg.append(svg_text(0, 36, "Speed & concurrency (matched speedup ratio, 1× = parity)", fill=p["ink_primary"], size=13.5, weight=700, role="panel-title"))
    sp_top = 52.0
    sp_step = 19.5
    sp_bar_h = 12.0
    sp_max_x = 5.0  # 1x at x_zero, 5x at x_zero - 290
    sp_span = 290.0

    def sx_sp(mult: float) -> float:
        return x_zero - ((mult - 1.0) / (sp_max_x - 1.0)) * sp_span

    sp_bot = sp_top + (len(speed_rows) - 1) * sp_step + 10
    for mv in [1, 2, 3, 4, 5]:
        xx = sx_sp(mv)
        svg.append(f'<line x1="{xx:.2f}" y1="{sp_top - 8:.2f}" x2="{xx:.2f}" y2="{sp_bot:.2f}" stroke="{p["rule_strong"] if mv == 1 else p["grid"]}" stroke-width="{1.5 if mv == 1 else 1.0}" />')
        svg.append(svg_text(xx, sp_bot + 13, f"{mv}×", fill=p["ink_muted"], size=10.5, family="IBM Plex Mono", anchor="middle"))

    for idx, (lbl, mult, detail) in enumerate(speed_rows):
        cy = sp_top + idx * sp_step
        x_tip = sx_sp(mult)
        bw = x_zero - x_tip
        svg.append(svg_text(0, cy, lbl, fill=p["ink_primary"], size=12.0, weight=700 if idx == 0 else 400, baseline="central"))
        svg.append(f'<rect x="{x_tip:.2f}" y="{cy - sp_bar_h / 2:.2f}" width="{bw:.2f}" height="{sp_bar_h:.2f}" rx="1.5" fill="{p["strata_primary"]}" />')
        svg.append(svg_text(x_tip - 8, cy, f"{mult:.2f}×", fill=p["strata_primary"], size=12.0, weight=700, family="IBM Plex Mono", anchor="end", baseline="central"))
        svg.append(svg_text(x_zero + 12, cy, detail, fill=p["ink_secondary"], size=11.5, family="IBM Plex Mono", baseline="central"))

    # Divider between tiers
    y_div = 162.0
    svg.append(f'<line x1="0" y1="{y_div:.2f}" x2="1112" y2="{y_div:.2f}" stroke="{p["grid"]}" stroke-width="1.2" />')

    # ---- BOTTOM TIER: Diverging Accuracy Delta (-32 to +32 pp, y=174..424) ----
    svg.append(svg_text(0, 182, "Matched accuracy delta (percentage points, identical harness & sample count)", fill=p["ink_primary"], size=13.5, weight=700, role="panel-title"))

    ac_top = 200.0
    ac_step = 18.8
    ac_bar_h = 12.0
    pp_px = 9.2  # 30 pp = 276 px -> left edge 364, right edge 916
    ac_bot = ac_top + (len(acc_rows) - 1) * ac_step + 11

    for pv in [-30, -20, -10, 0, 10, 20, 30]:
        # Note: left = Qwen4 advantage (+pp left of spine), right = Qwen3.8 advantage (+pp right of spine)
        xx = x_zero + pv * pp_px
        is_z = pv == 0
        svg.append(f'<line x1="{xx:.2f}" y1="{ac_top - 8:.2f}" x2="{xx:.2f}" y2="{ac_bot:.2f}" stroke="{p["rule_strong"] if is_z else p["grid"]}" stroke-width="{1.6 if is_z else 1.0}" />')
        lbl_p = "0" if is_z else f"+{abs(pv)} pp"
        svg.append(svg_text(xx, ac_bot + 14, lbl_p, fill=p["ink_primary"] if is_z else p["ink_muted"], size=10.8, weight=700 if is_z else 400, family="IBM Plex Mono", anchor="middle"))

    for idx, (lbl, q4_pct, q38_pct) in enumerate(acc_rows):
        cy = ac_top + idx * ac_step
        diff = q4_pct - q38_pct  # >0 means Qwen4 wins (goes LEFT), <0 means Qwen3.8 wins (goes RIGHT)
        # Ultra-faint row tracking hairline connecting label to butterfly bar
        svg.append(f'<line x1="196" y1="{cy:.2f}" x2="{x_zero + 30 * pp_px:.2f}" y2="{cy:.2f}" stroke="{p["grid"]}" stroke-opacity="0.45" stroke-width="0.75" />')
        svg.append(svg_text(0, cy, lbl, fill=p["ink_primary"], size=11.8, weight=700 if abs(diff) >= 12.0 else 400, baseline="central"))

        if diff >= 0:
            bw = diff * pp_px
            x_tip = x_zero - bw
            svg.append(f'<rect x="{x_tip:.2f}" y="{cy - ac_bar_h / 2:.2f}" width="{max(2.0, bw):.2f}" height="{ac_bar_h:.2f}" rx="1.5" fill="{p["strata_primary"]}" />')
            svg.append(
                svg_mixed_text(
                    x_tip - 8,
                    cy,
                    [
                        (f"{fmt_half_up(q4_pct, 1)}%  ", {"family": "IBM Plex Mono", "size": 11.0, "fill": p["ink_muted"]}),
                        (f"+{fmt_half_up(diff, 1)}", {"family": "IBM Plex Mono", "size": 11.8, "weight": 700, "fill": p["strata_primary"]}),
                    ],
                    anchor="end",
                    baseline="central",
                )
            )
            svg.append(svg_text(x_zero + 8, cy, f"{fmt_half_up(q38_pct, 1)}%", fill=p["ink_muted"], size=11.0, family="IBM Plex Mono", anchor="start", baseline="central"))
        else:
            adv = -diff
            bw = adv * pp_px
            svg.append(f'<rect x="{x_zero:.2f}" y="{cy - ac_bar_h / 2:.2f}" width="{max(2.0, bw):.2f}" height="{ac_bar_h:.2f}" rx="1.5" fill="{p["strata_cobalt"]}" />')
            svg.append(svg_text(x_zero - 8, cy, f"{fmt_half_up(q4_pct, 1)}%", fill=p["ink_muted"], size=11.0, family="IBM Plex Mono", anchor="end", baseline="central"))
            svg.append(
                svg_mixed_text(
                    x_zero + bw + 8,
                    cy,
                    [
                        (f"+{fmt_half_up(adv, 1)}  ", {"family": "IBM Plex Mono", "size": 11.8, "weight": 700, "fill": p["strata_cobalt"]}),
                        (f"{fmt_half_up(q38_pct, 1)}%", {"family": "IBM Plex Mono", "size": 11.0, "fill": p["ink_muted"]}),
                    ],
                    anchor="start",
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
# FIGURE 8: 3-Tier Dual-Silicon Engine Pipeline Schematic (1200 x 504)
# ===========================================================================
def render_fig8(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 524
    svg_h = 334

    # Darker, sharper inner-card body ink in light mode so 830px GitHub rendering stays razor sharp
    body_ink = "#1F2937" if theme == "light" else p["ink_secondary"]
    sub_ink = "#374151" if theme == "light" else p["ink_muted"]

    # Bind ALL measured silicon outputs dynamically from sealed verified JSONs
    pv = data["prod_verified"]["topologies"]
    ada_v = pv["4x4090"]
    amp_v = pv["2x3090"]
    te_arms = data["token_eff"]["arms"]

    ada_http_pk = ada_v["agx"]["prefill_http_tok_s"]["64K"] / 1000.0
    ada_eng_pk = ada_v["agx"]["prefill_engine_tok_s"]["64K"] / 1000.0
    amp_http_pk = amp_v["agx"]["prefill_http_tok_s"]["64K"] / 1000.0
    amp_eng_pk = amp_v["agx"]["prefill_engine_tok_s"]["64K"] / 1000.0
    ada_slots = ada_v["context_capacity"]["agx_slots"]
    ada_pool_m = ada_v["context_capacity"]["agx_total_pool_tokens"] / 1e6
    amp_slots = amp_v["context_capacity"]["agx_slots"]
    amp_pool_m = amp_v["context_capacity"]["agx_total_pool_tokens"] / 1e6
    ada_dec = ada_v["agx"]["decode_cmax"]["agg_tok_s"]
    ada_itl = ada_v["agx"]["decode_cmax"]["itl_p95_ms"]
    amp_dec_e2e = amp_v["agx"]["decode_cmax"]["agg_tok_s"]
    amp_dec_win = amp_v["agx"]["decode_cmax"]["dec_win_tok_s"]
    hot_ple_gib = int(round(ada_v["hot_vram_ple_mib"] / 1024.0))
    lora_merged = ada_v["lora_static_merged_count"]
    tb_hits = [te_arms[k]["harbor_tb2"]["prefix_cache_hit_pct"] for k in ("A-I1", "A-I4", "A-Q1")]
    tb_lo, tb_hi = min(tb_hits), max(tb_hits)

    headline = "One unified C++/CUDA tree scaling 1×–4× Ada and Ampere GPUs with tiered KV persistence"
    subtitle = (
        "Opt-in Qwen4-35B-A3B (3B active, IQ3_XXS) pipeline: HTTP gateway, dual-silicon prefill, graph decode, and 3-tier cache."
    )
    footer = (
        "Source: Strata-AGX unified Ada/Ampere source tree for Qwen4-35B-A3B (3B active, IQ3_XXS; 2026-12-22 verified 1×–4× RTX 4090 "
        "& 1×–2× RTX 3090 receipts; full 1×–4× scaling in Fig 10). Terminal-Bench 2.0 prefix-cache hit rate measured over n=30 Docker tasks "
        "(4× 4090). Every optimization is opt-in; STRATA_Q4_OPT=0 restores upstream defaults cleanly."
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

    # ---- TOP ROW BLOCKS (y=4..180, height=176) ----
    top_y, top_h = 4.0, 176.0
    mid_y = top_y + top_h / 2.0

    # Block 0: Gateway (x=0..232) — strictly HTTP, vision routing, and scoped topology capacities
    g_x, g_w = 0.0, 232.0
    svg.append(f'<rect x="{g_x}" y="{top_y}" width="{g_w}" height="{top_h}" rx="3" fill="{p["surface"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" data-box-id="blk_gw" />')
    svg.append(f'<rect x="{g_x}" y="{top_y}" width="3.5" height="{top_h}" rx="1.5" fill="{p["vanilla_neutral"]}" />')
    svg.append(svg_text(g_x + 15, top_y + 22, "GATEWAY  —  API", fill=p["ink_primary"], size=13.0, weight=700, tracking="0.01em", word_spacing="0.06em", inside="blk_gw"))
    svg.append(svg_text(g_x + 15, top_y + 46, "Zero-copy HTTP + vision", fill=body_ink, size=12.6, weight=700, word_spacing="0.04em", inside="blk_gw"))
    svg.append(svg_text(g_x + 15, top_y + 67, "OpenAI & tool recovery", fill=body_ink, size=12.2, word_spacing="0.04em", inside="blk_gw"))
    svg.append(svg_text(g_x + 15, top_y + 88, "1×–4× consumer GPU rigs", fill=sub_ink, size=11.8, family="IBM Plex Mono", inside="blk_gw"))
    svg.append(f'<line x1="{g_x + 15}" y1="{top_y + 103}" x2="{g_x + g_w - 15}" y2="{top_y + 103}" stroke="{p["grid"]}" stroke-width="1" />')
    svg.append(svg_text(g_x + 15, top_y + 122, "Verified pool capacities", fill=p["ink_primary"], size=12.0, weight=700, word_spacing="0.04em", inside="blk_gw"))
    svg.append(svg_text(g_x + 15, top_y + 143, f"4× 4090: {ada_slots}×512K ({ada_pool_m:.1f}M)", fill=p["strata_primary"], size=11.6, weight=700, family="IBM Plex Mono", inside="blk_gw"))
    svg.append(svg_text(g_x + 15, top_y + 163, f"2× 3090: {amp_slots}×256K ({amp_pool_m:.1f}M)", fill=p["ampere_ochre"], size=11.6, weight=700, family="IBM Plex Mono", inside="blk_gw"))

    # Arrow Gateway -> Stage 1
    s1_x, s1_w = 260.0, 412.0
    svg.append(f'<line x1="{g_x + g_w}" y1="{mid_y}" x2="{s1_x - 4}" y2="{mid_y}" stroke="{p["rule_strong"]}" stroke-width="1.6" />')
    svg.append(chevron_right(s1_x - 1, mid_y, body_ink))

    # Block 1: Stage 1 Dual-Silicon Tensor Core Prefill (x=260..672)
    svg.append(f'<rect x="{s1_x}" y="{top_y}" width="{s1_w}" height="{top_h}" rx="3" fill="{p["surface"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" data-box-id="blk_s1" />')
    svg.append(svg_text(s1_x + 16, top_y + 22, "STAGE 1  —  DUAL-SILICON TENSOR CORE PREFILL", fill=p["ink_primary"], size=13.0, weight=700, tracking="0.01em", word_spacing="0.06em", inside="blk_s1"))

    # Sub-track 1A: Ada sm_89
    t1a_y, t1_h = top_y + 35, 62.0
    svg.append(f'<rect x="{s1_x + 14}" y="{t1a_y}" width="{s1_w - 28}" height="{t1_h}" rx="2" fill="{p["ground"]}" stroke="{p["grid"]}" stroke-width="1" data-box-id="blk_ada" />')
    svg.append(f'<rect x="{s1_x + 14}" y="{t1a_y}" width="3.5" height="{t1_h}" fill="{p["strata_primary"]}" />')
    svg.append(
        svg_mixed_text(
            s1_x + 25,
            t1a_y + 22,
            [
                ("Ada", {"size": 12.2, "weight": 700, "fill": p["strata_primary"]}),
                ("sm_89", {"size": 12.2, "weight": 700, "fill": p["strata_primary"], "dx": "5"}),
                ("·", {"size": 12.2, "weight": 700, "fill": p["strata_primary"], "dx": "4"}),
                ("1×–4× 4090", {"size": 12.0, "weight": 700, "fill": p["strata_primary"], "dx": "4"}),
                ("FP8 E4M3 TC + Gated DeltaNet", {"size": 11.6, "fill": body_ink, "dx": "10"}),
            ],
            word_spacing="0.04em",
            inside="blk_ada",
        )
    )
    svg.append(
        svg_mixed_text(
            s1_x + 25,
            t1a_y + 46,
            [
                (f"{ada_http_pk:.1f}K HTTP / {ada_eng_pk:.1f}K eng", {"family": "IBM Plex Mono", "size": 12.2, "weight": 700, "fill": p["strata_primary"]}),
                ("(64K cold, 4× 4090)", {"family": "IBM Plex Mono", "size": 11.2, "fill": sub_ink, "dx": "10"}),
            ],
            inside="blk_ada",
        )
    )

    # Sub-track 1B: Ampere sm_86
    t1b_y = t1a_y + t1_h + 8
    svg.append(f'<rect x="{s1_x + 14}" y="{t1b_y}" width="{s1_w - 28}" height="{t1_h}" rx="2" fill="{p["ground"]}" stroke="{p["grid"]}" stroke-width="1" data-box-id="blk_amp" />')
    svg.append(f'<rect x="{s1_x + 14}" y="{t1b_y}" width="3.5" height="{t1_h}" fill="{p["ampere_ochre"]}" />')
    svg.append(
        svg_mixed_text(
            s1_x + 25,
            t1b_y + 22,
            [
                ("Ampere", {"size": 12.2, "weight": 700, "fill": p["ampere_ochre"]}),
                ("sm_86", {"size": 12.2, "weight": 700, "fill": p["ampere_ochre"], "dx": "5"}),
                ("·", {"size": 12.2, "weight": 700, "fill": p["ampere_ochre"], "dx": "4"}),
                ("1×–2× 3090", {"size": 12.0, "weight": 700, "fill": p["ampere_ochre"], "dx": "4"}),
                ("INT8 Tensor Core dense & MoE", {"size": 11.6, "fill": body_ink, "dx": "10"}),
            ],
            word_spacing="0.04em",
            inside="blk_amp",
        )
    )
    svg.append(
        svg_mixed_text(
            s1_x + 25,
            t1b_y + 46,
            [
                (f"{amp_http_pk:.1f}K HTTP / {amp_eng_pk:.1f}K eng", {"family": "IBM Plex Mono", "size": 12.2, "weight": 700, "fill": p["ampere_ochre"]}),
                ("(64K cold, 2× 3090)", {"family": "IBM Plex Mono", "size": 11.2, "fill": sub_ink, "dx": "10"}),
            ],
            inside="blk_amp",
        )
    )

    # Arrow Stage 1 -> Stage 2
    s2_x, s2_w = 700.0, 412.0
    svg.append(f'<line x1="{s1_x + s1_w}" y1="{mid_y}" x2="{s2_x - 4}" y2="{mid_y}" stroke="{p["rule_strong"]}" stroke-width="1.6" />')
    svg.append(chevron_right(s2_x - 1, mid_y, body_ink))

    # Block 2: Stage 2 Wide Speculative Decode (x=700..1112)
    svg.append(f'<rect x="{s2_x}" y="{top_y}" width="{s2_w}" height="{top_h}" rx="3" fill="{p["surface"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" data-box-id="blk_s2" />')
    svg.append(f'<rect x="{s2_x}" y="{top_y}" width="3.5" height="{top_h}" rx="1.5" fill="{p["strata_primary"]}" />')
    svg.append(svg_text(s2_x + 16, top_y + 22, "STAGE 2  —  WIDE SPECULATIVE DECODE", fill=p["ink_primary"], size=13.0, weight=700, tracking="0.01em", word_spacing="0.06em", inside="blk_s2"))

    svg.append(svg_text(s2_x + 16, top_y + 47, f"Fused IQ3/Q3_K MoE · {lora_merged}/{lora_merged} LoRA tensors fused (4× 4090)", fill=body_ink, size=12.2, word_spacing="0.03em", inside="blk_s2"))
    svg.append(svg_text(s2_x + 16, top_y + 68, "Coalesced CUDA graphs & shared 4-bit MTP drafting", fill=body_ink, size=12.4, word_spacing="0.03em", inside="blk_s2"))
    svg.append(svg_text(s2_x + 16, top_y + 89, "72 MiB Ada L2 pinning  /  8-stage cp.async (Ampere)", fill=body_ink, size=12.4, word_spacing="0.03em", inside="blk_s2"))

    svg.append(f'<line x1="{s2_x + 16}" y1="{top_y + 105}" x2="{s2_x + s2_w - 16}" y2="{top_y + 105}" stroke="{p["grid"]}" stroke-width="1" />')
    svg.append(
        svg_mixed_text(
            s2_x + 16,
            top_y + 130,
            [
                (f"{fmt_int(ada_dec)} tok/s", {"family": "IBM Plex Mono", "size": 12.4, "weight": 700, "fill": p["strata_primary"]}),
                (f"4× 4090 · {ada_slots}×512K ({ada_itl:.1f} ms p95 ITL)", {"family": "IBM Plex Mono", "size": 11.2, "fill": body_ink, "dx": "8"}),
            ],
            inside="blk_s2",
        )
    )
    svg.append(
        svg_mixed_text(
            s2_x + 16,
            top_y + 155,
            [
                (f"{amp_dec_e2e:.0f} tok/s", {"family": "IBM Plex Mono", "size": 12.4, "weight": 700, "fill": p["ampere_ochre"]}),
                (f"2× 3090 · {amp_slots}×256K (HTTP; {amp_dec_win:.0f} dec-win)", {"family": "IBM Plex Mono", "size": 11.0, "fill": body_ink, "dx": "8"}),
            ],
            inside="blk_s2",
        )
    )

    # ---- BIDIRECTIONAL ORTHOGONAL BUS CONNECTORS TO STAGE 3 (y=180..216) ----
    s3_y, s3_h = 216.0, 114.0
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

    # ---- BOTTOM ROW: Stage 3 Merkle Prefix Cache & 3-Tier Memory Hierarchy ----
    svg.append(f'<rect x="0" y="{s3_y}" width="1112" height="{s3_h}" rx="3" fill="{p["surface"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" data-box-id="blk_s3" />')
    svg.append(f'<rect x="0" y="{s3_y}" width="3.5" height="{s3_h}" rx="1.5" fill="{p["strata_cobalt"]}" />')
    svg.append(svg_text(18, s3_y + 22, "STAGE 3  —  MERKLE PREFIX CACHE & 3-TIER MEMORY HIERARCHY", fill=p["ink_primary"], size=13.0, weight=700, tracking="0.01em", word_spacing="0.06em", inside="blk_s3"))

    tier_w = 340.0
    tier_gap = 28.0
    tier_y = s3_y + 34
    tier_h = 69.0
    tiers = [
        ("tier0", "Tier 0: Shared VRAM Pool", f"Paged Q4_0 KV + {hot_ple_gib} GiB hot PLE (4× 4090)", None, p["strata_primary"]),
        ("tier1", "Tier 1: 2 MiB THP Host RAM", "Locked Q8_0 / BF16 PLE tables", "mlock'd prefix & PLE spillover", p["strata_cobalt"]),
        ("tier2", "Tier 2: O_DIRECT NVMe Store", "Incremental prefix persistence", "Async Gated DeltaNet checkpoints", body_ink),
    ]
    for i, (tid, t_title, t_sub, t_metric, m_col) in enumerate(tiers):
        tx = 18.0 + i * (tier_w + tier_gap)
        svg.append(f'<rect x="{tx:.2f}" y="{tier_y:.2f}" width="{tier_w:.2f}" height="{tier_h:.2f}" rx="2" fill="{p["ground"]}" stroke="{p["grid"]}" stroke-width="1" data-box-id="{tid}" />')
        svg.append(svg_text(tx + 12, tier_y + 19, t_title, fill=p["ink_primary"], size=12.8, weight=700, word_spacing="0.06em", inside=tid))
        svg.append(svg_text(tx + 12, tier_y + 39, t_sub, fill=sub_ink, size=12.0, word_spacing="0.03em", inside=tid))
        if i == 0:
            svg.append(
                svg_mixed_text(
                    tx + 12,
                    tier_y + 59,
                    [
                        (f"{tb_lo:.1f}%–{tb_hi:.1f}% ", {"family": "IBM Plex Mono", "size": 11.6, "weight": 700, "fill": m_col}),
                        ("TB 2.0 prefix-cache hit (n=30)", {"size": 11.2, "weight": 700, "fill": m_col}),
                    ],
                    word_spacing="0.03em",
                    inside=tid,
                )
            )
        else:
            svg.append(svg_text(tx + 12, tier_y + 59, t_metric, fill=m_col, size=11.8, weight=400, family="IBM Plex Mono", inside=tid))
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
# FIGURE 9: Local Strata-AGX vs. December 2026 Western Frontier (1200 x 640)
# ===========================================================================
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


def render_fig9(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 716
    svg_h = 508

    f26 = data["frontier_2026"]
    by_id = {m["id"]: m for m in f26["models"]}
    arms = {a["arm_id"]: a for a in f26["local_strata_agx_qwen4_35b_a3b"]["arms"]}
    ada_p1 = data["dual_rig"]["rigs"]["ada"]["phase1"]

    # Local Strata-AGX same-arm A-I1 (IQ3_XXS) sealed measurements — zero cross-arm or cross-regime splicing!
    ai1_f26 = arms["A-I1"]
    aq1_f26 = arms["A-Q1"]
    ai1_p1 = ada_p1["A-I1"]

    local_c1 = ai1_p1["b2_decode_512"]["c=1"]["per_user_tok_s"]
    local_c16_agg = ai1_p1["b2_decode_512"]["c=16"]["agg_tok_s"]
    local_c16_dec_cost = ai1_f26["serving"]["electricity_usd_per_1m_tok_at_0_092_kwh"]
    local_c16_q3k_cost = aq1_f26["serving"]["electricity_usd_per_1m_tok_at_0_092_kwh"]

    # Exact same-regime c=1 3:1 blended electricity (75% 64K prefill + 25% c=1 decode @ $0.092/kWh)
    wh_pref_64k = (ai1_p1["b1_cold_prefill"]["avg_total_w"] / ai1_p1["b1_cold_prefill"]["rungs"]["64K"]["http_tok_s"]) * 1e6 / 3600.0
    wh_dec_c1 = ai1_p1["b2_decode_512"]["c=1"]["wh_per_1m_tok"]
    local_c1_blend_cost = ((0.75 * wh_pref_64k + 0.25 * wh_dec_c1) / 1000.0) * 0.092

    # Same-arm A-I1 GPQA (and A-Q1 disclosed separately)
    ai1_gpqa_avg3 = ai1_f26["benchmarks"]["gpqa_diamond_avg3_pct"]
    ai1_gpqa_t0 = ai1_f26["benchmarks"]["gpqa_diamond_t0_pct"]
    aq1_gpqa_avg3 = aq1_f26["benchmarks"]["gpqa_diamond_avg3_pct"]
    aq1_gpqa_t0 = aq1_f26["benchmarks"]["gpqa_diamond_t0_pct"]
    bf16_gpqa = by_id["qwen4-35b-a3b-official"]["benchmarks"]["gpqa_diamond_official_pct"]

    qwen4_api = by_id["qwen4-35b-a3b-official"]
    qwen4_api_spd = qwen4_api["output_speed_tok_s"]
    qwen4_api_cost = qwen4_api["pricing_usd_per_1m"]["blended_3to1"]
    spd_mult = local_c1 / qwen4_api_spd
    cost_mult_c1 = qwen4_api_cost / local_c1_blend_cost

    headline = "Where local Qwen4-35B stands among Dec 2026 open rivals, Western workhorses, and frontier clouds"
    subtitle = (
        "Live Dec 2026 Artificial Analysis Terminal-Bench 4.1 (same harness) & single-user speed vs. "
        "3:1 blended price, incl. higher-scoring Dec 17–18 open rivals."
    )
    footer = (
        f"Source: Artificial Analysis (2026-12-21) & Strata-AGX 4× 4090 receipts. "
        f"†TB 4.1 scored on BF16; local IQ3_XXS: {ai1_gpqa_avg3:.1f}% avg@3 / {ai1_gpqa_t0:.1f}% T=0 GPQA "
        f"(Q3_K: {aq1_gpqa_avg3:.1f}% / {aq1_gpqa_t0:.1f}%) vs. {bf16_gpqa:.1f}% BF16; Opus 4.6 unscored on AA TB 4.1; "
        f"Glimmer 1.5 & Mistral 5 Nano use 2.2×–10× active params. "
        f"*Local ${local_c1_blend_cost:.3f}/1M @ c=1 is 3:1 blended electricity (75% prefill + 25% decode @ $0.092/kWh; "
        f"@ c=16 decode-only: ${local_c16_dec_cost:.4f} IQ3_XXS, ${local_c16_q3k_cost:.4f} Q3_K; excl. CapEx)."
    )

    svg: list[str] = []

    # Distinct open-weight slate in dark mode so open-weight labels separate crisply from muted axis text
    open_col = "#A2B0C0" if theme == "dark" else p["vanilla_neutral"]
    hero_band_fill = "#112827" if theme == "dark" else "#EBF7F2"
    vec_opacity = "0.78" if theme == "light" else "0.72"
    leader_opacity = "0.72" if theme == "light" else "0.65"

    # Shared tier color & marker shape map across BOTH panels (WCAG AA >= 4.5:1, Machado CVD dE >= 19)
    tier_style = {
        "local": (p["strata_primary"], "circle"),
        "late": (p["strata_cobalt"], "square"),
        "early": (p["ampere_ochre"], "diamond"),
        "open": (open_col, "triangle"),
    }

    def draw_tier_marker(cx: float, cy: float, tier: str, size_scale: float = 1.0) -> str:
        col, shp = tier_style[tier]
        if shp == "circle":
            return marker_circle(cx, cy, 4.7 * size_scale, col, p["ground"], 1.4)
        if shp == "square":
            return marker_square(cx, cy, 7.6 * size_scale, col, p["ground"], 1.2)
        if shp == "diamond":
            return marker_diamond(cx, cy, 4.9 * size_scale, col, p["ground"], 1.2)
        return marker_triangle(cx, cy, 5.0 * size_scale, col, p["ground"], 1.2)

    # =======================================================================
    # LEFT PANEL (x = 0 .. 604, ~55% width): 3-Tier Same-Harness TB 4.1
    # =======================================================================
    svg.append(
        svg_text(
            0,
            14,
            "Same-harness agentic coding (Terminal-Bench 4.1, % solved)",
            fill=p["ink_primary"],
            size=15.0,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_mixed_text(
            0,
            34,
            [
                ("■ ", {"size": 11.4, "fill": p["strata_cobalt"]}),
                ("Late-2026 cloud   ", {"size": 11.4, "fill": p["ink_secondary"]}),
                ("▲ ", {"size": 11.4, "fill": open_col}),
                ("Open-weight   ", {"size": 11.4, "fill": p["ink_secondary"]}),
                ("● ", {"size": 11.8, "fill": p["strata_primary"]}),
                ("Qwen4-35B (local)   ", {"size": 11.4, "weight": 700, "fill": p["strata_primary"]}),
                ("◆ ", {"size": 11.8, "fill": p["ampere_ochre"]}),
                ("Prior-gen 2026 Western", {"size": 11.4, "fill": p["ink_secondary"]}),
            ],
        )
    )

    # Tier 1: Late-2026 Frontier Cloud Ceiling (6 rows)
    tier1_specs = [
        ("gpt-6-3-astra", "GPT-6.3 Astra", "late"),
        ("gemini-4-neon", "Gemini 4 Neon", "late"),
        ("claude-fable-5-2", "Claude Fable 5.2", "late"),
        ("gemini-helium", "Gemini Helium", "late"),
        ("claude-opus-5-5", "Claude Opus 5.5", "late"),
        ("deepseek-v4-1-flash-1214", "DeepSeek V4.1 Flash", "open"),
    ]
    # Tier 2: Open-Weight Rivals (24–96 GB class — 5 rows, ZERO omissions!)
    tier2_specs = [
        ("muse-glimmer-1-5", "Muse Glimmer 1.5", "open"),
        ("mistral-5-0-nano", "Mistral 5 Nano", "open"),
        ("qwen4-35b-a3b-official", "Qwen4-35B-A3B", "local"),
        ("inkling-2-mini", "Inkling 2 Mini", "open"),
        ("nemotron-3-5-super-vl", "Nemotron 3.5 Super", "open"),
    ]
    # Tier 3: 2026 Western Workhorses & Budget APIs (7 rows — includes Muse Ember 1.1!)
    tier3_specs = [
        ("muse-ember-1-1", "Muse Ember 1.1", "late"),
        ("claude-haiku-5-5", "Claude Haiku 5.5", "late"),
        ("claude-opus-4-8", "Claude Opus 4.8", "early"),
        ("gemini-3-8-flash", "Gemini 3.8 Flash", "early"),
        ("claude-sonnet-5", "Claude Sonnet 5", "early"),
        ("gpt-6-luna", "GPT-6 Luna", "late"),
        ("claude-sonnet-4-6", "Claude Sonnet 4.6", "early"),
    ]

    for grp in (tier1_specs, tier2_specs, tier3_specs):
        grp.sort(key=lambda t: by_id[t[0]]["benchmarks"]["terminal_bench_4_1_aa_pct"], reverse=True)

    lx0, lx1 = 250.0, 560.0
    l_xmax = 70.0

    def lsx(pct: float) -> float:
        return lx0 + (pct / l_xmax) * (lx1 - lx0)

    # Vertical tier layout (3 crisp micro-headers + 18 rows inside y = 50 .. 464)
    t1_hdr = 54.0
    t1_y0, t1_step = 72.0, 19.2
    t1_last = t1_y0 + (len(tier1_specs) - 1) * t1_step

    div1_y = t1_last + 12.0
    t2_hdr = div1_y + 14.5
    t2_y0, t2_step = t2_hdr + 18.0, 19.8
    t2_last = t2_y0 + (len(tier2_specs) - 1) * t2_step

    div2_y = t2_last + 12.0
    t3_hdr = div2_y + 14.5
    t3_y0, t3_step = t3_hdr + 18.0, 19.2
    t3_last = t3_y0 + (len(tier3_specs) - 1) * t3_step

    y_axis = t3_last + 14.5

    # Segmented vertical gridlines per tier band so NO vertical axis line ever slices a section header!
    tier_bands = [
        (t1_y0 - 9.5, t1_last + 9.5),
        (t2_y0 - 9.5, t2_last + 9.5),
        (t3_y0 - 9.5, y_axis),
    ]
    for tv in [0, 20, 40, 60]:
        xx = lsx(tv)
        stroke_col = p["rule_strong"] if tv == 0 else p["grid"]
        sw = 1.3 if tv == 0 else 1.0
        for by0, by1 in tier_bands:
            svg.append(
                f'<line x1="{xx:.2f}" y1="{by0:.2f}" x2="{xx:.2f}" y2="{by1:.2f}" '
                f'stroke="{stroke_col}" stroke-width="{sw}" />'
            )
        svg.append(
            svg_text(xx, y_axis + 16, f"{tv}%", fill=p["ink_muted"], size=11.4, family="IBM Plex Mono", anchor="middle")
        )
    svg.append(f'<line x1="{lx0:.2f}" y1="{y_axis:.2f}" x2="{lx1:.2f}" y2="{y_axis:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.3" />')
    svg.append(
        svg_text(
            (lx0 + lx1) / 2.0,
            y_axis + 35,
            "Artificial Analysis Terminal-Bench 4.1 (% solved, identical harness)",
            fill=p["ink_secondary"],
            size=12.0,
            anchor="middle",
        )
    )

    # Section micro-headers (>= 10.5px readable at 830px GitHub width; zero vertical line crossing!)
    svg.append(
        svg_text(0, t1_hdr, "LATE-2026 FRONTIER CEILING", fill=p["ink_muted"], size=10.5, weight=700, tracking="0.05em")
    )
    svg.append(
        f'<line x1="0" y1="{div1_y:.2f}" x2="{lx1 + 42:.2f}" y2="{div1_y:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.0" stroke-dasharray="4 3" data-role="ref-line" />'
    )
    svg.append(
        svg_text(0, t2_hdr, "OPEN-WEIGHT RIVALS (24–96 GB)", fill=p["ink_muted"], size=10.5, weight=700, tracking="0.05em")
    )
    svg.append(
        f'<line x1="0" y1="{div2_y:.2f}" x2="{lx1 + 42:.2f}" y2="{div2_y:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.0" stroke-dasharray="4 3" data-role="ref-line" />'
    )
    svg.append(
        svg_text(0, t3_hdr, "2026 WESTERN WORKHORSES & BUDGET APIS", fill=p["ink_muted"], size=10.5, weight=700, tracking="0.05em")
    )

    # Compact parameter metadata map for open-weight local rivals
    local_meta_map = {
        "muse-glimmer-1-5": "Dec '26 · 30B dense",
        "mistral-5-0-nano": "Dec '26 · 95B/7B",
        "qwen4-35b-a3b-official": "Dec '26 · 35B/3B",
        "inkling-2-mini": "Nov '26 · 26B/5B",
        "nemotron-3-5-super-vl": "Oct '26 · 120B/12B",
    }

    def render_tb_row(mid: str, label: str, tier: str, cy: float) -> None:
        m = by_id[mid]
        pct = m["benchmarks"]["terminal_bench_4_1_aa_pct"]
        price = m["pricing_usd_per_1m"].get("blended_3to1")
        mo_yr = _fmt_month_yr(m["release_date"])
        is_hero = tier == "local"
        col, _ = tier_style[tier]

        if is_hero:
            # Opaque tinted band drawn ABOVE vertical gridlines so gridlines never bleed through hero text!
            svg.append(
                f'<rect x="-6" y="{cy - 9.8:.2f}" width="{lx1 + 52:.2f}" height="19.6" rx="2" '
                f'fill="{hero_band_fill}" />'
            )

        if mid in local_meta_map:
            meta = local_meta_map[mid]
        else:
            meta = f"{mo_yr} · {_fmt_price_short(price)}"

        svg.append(
            svg_text(
                0,
                cy,
                label,
                fill=p["strata_primary"] if is_hero else p["ink_primary"],
                size=12.0 if is_hero else 11.6,
                weight=700 if is_hero else 400,
                baseline="central",
            )
        )
        svg.append(
            svg_text(
                lx0 - 10,
                cy,
                meta,
                fill=p["strata_primary"] if is_hero else p["ink_muted"],
                size=10.3,
                weight=700 if is_hero else 400,
                family="IBM Plex Mono",
                anchor="end",
                baseline="central",
            )
        )

        x_tip = lsx(pct)
        bar_h = 8.6 if is_hero else 5.4
        bar_op = 0.94 if is_hero else (0.76 if tier == "late" else 0.82)
        if pct > 0.0:
            svg.append(
                f'<rect x="{lx0:.2f}" y="{cy - bar_h / 2.0:.2f}" width="{max(2.0, x_tip - lx0):.2f}" '
                f'height="{bar_h:.2f}" rx="1.4" fill="{col}" fill-opacity="{bar_op:.2f}" />'
            )
        svg.append(draw_tier_marker(x_tip, cy, tier, size_scale=1.08 if is_hero else 0.86))

        val_txt = f"{pct:.1f}%†" if is_hero else f"{pct:.1f}%"
        svg.append(
            svg_text(
                x_tip + 9.0,
                cy,
                val_txt,
                fill=p["strata_primary"] if is_hero else p["ink_secondary"],
                size=11.6 if is_hero else 11.2,
                weight=700 if is_hero else 400,
                family="IBM Plex Mono",
                baseline="central",
            )
        )

        if is_hero:
            svg.append(
                svg_text(
                    x_tip + 62.0,
                    cy,
                    f"3B active · {local_c1:.0f} tok/s (IQ3)",
                    fill=p["strata_primary"],
                    size=11.0,
                    weight=700,
                    baseline="central",
                )
            )
        elif mid == "deepseek-v4-1-flash-1214":
            svg.append(
                svg_text(
                    x_tip + 52.0,
                    cy,
                    "open 552B",
                    fill=p["ink_muted"],
                    size=10.4,
                    italic=True,
                    baseline="central",
                )
            )
        elif mid == "muse-glimmer-1-5":
            svg.append(
                svg_text(
                    x_tip + 52.0,
                    cy,
                    "10× active",
                    fill=p["ink_muted"],
                    size=10.4,
                    italic=True,
                    baseline="central",
                )
            )

    for idx, (mid, label, tier) in enumerate(tier1_specs):
        render_tb_row(mid, label, tier, t1_y0 + idx * t1_step)
    for idx, (mid, label, tier) in enumerate(tier2_specs):
        render_tb_row(mid, label, tier, t2_y0 + idx * t2_step)
    for idx, (mid, label, tier) in enumerate(tier3_specs):
        render_tb_row(mid, label, tier, t3_y0 + idx * t3_step)

    # Subtle vertical panel separator
    svg.append(f'<line x1="618" y1="6" x2="618" y2="{y_axis + 32:.2f}" stroke="{p["grid"]}" stroke-width="1.2" />')

    # =======================================================================
    # RIGHT PANEL (x = 636 .. 1112, ~43% width): Speed vs. Blended 3:1 Cost
    # =======================================================================
    rx0, rx1 = 684.0, 1096.0
    ry0, ry1 = 58.0, y_axis
    lx_min, lx_max = math.log10(0.0075), math.log10(32.0)
    y_max = 395.0

    def rsx(price: float) -> float:
        return rx0 + (math.log10(price) - lx_min) / (lx_max - lx_min) * (rx1 - rx0)

    def rsy(spd: float) -> float:
        return ry1 - (spd / y_max) * (ry1 - ry0)

    svg.append(
        svg_text(
            636,
            14,
            "Single-user speed vs. blended 3:1 price",
            fill=p["ink_primary"],
            size=15.0,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_text(
            636,
            34,
            "log10 $/1M blended price vs. output tok/s (c=1)",
            fill=p["ink_muted"],
            size=11.4,
            italic=True,
        )
    )
    svg.append(
        svg_text(
            rx1,
            34,
            "◄ Cheaper · Faster ▲",
            fill=p["strata_primary"],
            size=11.2,
            weight=700,
            anchor="end",
        )
    )

    # Horizontal gridlines (tok/s)
    for yv in [0, 100, 200, 300]:
        yy = rsy(yv)
        svg.append(
            f'<line x1="{rx0:.2f}" y1="{yy:.2f}" x2="{rx1:.2f}" y2="{yy:.2f}" '
            f'stroke="{p["rule_strong"] if yv == 0 else p["grid"]}" stroke-width="{1.3 if yv == 0 else 1.0}" />'
        )
        svg.append(
            svg_text(rx0 - 9, yy, str(yv), fill=p["ink_muted"], size=11.4, family="IBM Plex Mono", anchor="end", baseline="central")
        )
    svg.append(svg_text(rx0 - 9, ry0 - 3, "tok/s", fill=p["ink_muted"], size=10.6, family="IBM Plex Mono", anchor="end"))

    # Vertical log10 gridlines ($0.01, $0.10, $1, $10)
    for pv, plbl in [(0.01, "$0.01"), (0.10, "$0.10"), (1.0, "$1"), (10.0, "$10")]:
        xx = rsx(pv)
        svg.append(f'<line x1="{xx:.2f}" y1="{ry0:.2f}" x2="{xx:.2f}" y2="{ry1:.2f}" stroke="{p["grid"]}" stroke-width="1.0" />')
        svg.append(f'<line x1="{xx:.2f}" y1="{ry1:.2f}" x2="{xx:.2f}" y2="{ry1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
        svg.append(svg_text(xx, ry1 + 16, plbl, fill=p["ink_muted"], size=11.4, family="IBM Plex Mono", anchor="middle"))
    svg.append(
        svg_text(
            (rx0 + rx1) / 2.0,
            ry1 + 35,
            "Blended 3:1 cost ($/1M tokens, log10 scale)",
            fill=p["ink_secondary"],
            size=12.0,
            anchor="middle",
        )
    )

    # Local Strata-AGX TRUE same-regime c=1 anchor coordinates & subtle guide hairlines
    x_loc, y_loc = rsx(local_c1_blend_cost), rsy(local_c1)
    x_qapi, y_qapi = rsx(qwen4_api_cost), rsy(qwen4_api_spd)
    svg.append(
        f'<line x1="{x_loc:.2f}" y1="{y_loc:.2f}" x2="{x_loc:.2f}" y2="{ry1:.2f}" '
        f'stroke="{p["strata_primary"]}" stroke-opacity="0.30" stroke-width="1.0" stroke-dasharray="3 3" data-role="ref-line" />'
    )
    svg.append(
        f'<line x1="{rx0:.2f}" y1="{y_loc:.2f}" x2="{x_loc:.2f}" y2="{y_loc:.2f}" '
        f'stroke="{p["strata_primary"]}" stroke-opacity="0.30" stroke-width="1.0" stroke-dasharray="3 3" data-role="ref-line" />'
    )

    # Clean solid engine-gain vector: Qwen4-35B (API) -> Strata-AGX 4x4090 (local, c=1) (SC 1.4.11 >= 3.4:1!)
    vx, vy = x_loc - x_qapi, y_loc - y_qapi
    vlen = math.hypot(vx, vy)
    ux, uy = vx / vlen, vy / vlen
    x_v0, y_v0 = x_qapi + ux * 9.5, y_qapi + uy * 9.5
    x_v1, y_v1 = x_loc - ux * 13.5, y_loc - uy * 13.5
    svg.append(
        f'<line x1="{x_v0:.2f}" y1="{y_v0:.2f}" x2="{x_v1:.2f}" y2="{y_v1:.2f}" '
        f'stroke="{p["strata_primary"]}" stroke-opacity="{vec_opacity}" stroke-width="1.7" />'
    )
    px_perp, py_perp = -uy, ux
    ax_b, ay_b = x_v1 - ux * 7.5, y_v1 - uy * 7.5
    svg.append(
        f'<polygon points="{x_v1:.2f},{y_v1:.2f} '
        f'{ax_b + px_perp * 3.6:.2f},{ay_b + py_perp * 3.6:.2f} '
        f'{ax_b - px_perp * 3.6:.2f},{ay_b - py_perp * 3.6:.2f}" '
        f'fill="{p["strata_primary"]}" fill-opacity="0.90" />'
    )
    # Mid-vector honest engine-gain callout in wide-open whitespace
    mid_vx = 798.0
    mid_vy = 264.0
    svg.append(
        svg_text(
            mid_vx,
            mid_vy - 17,
            f"{spd_mult:.2f}× faster",
            fill=p["strata_primary"],
            size=11.2,
            weight=700,
            family="IBM Plex Mono",
            baseline="central",
        )
    )
    svg.append(
        svg_text(
            mid_vx,
            mid_vy,
            f"{cost_mult_c1:.1f}× cheaper (c=1)",
            fill=p["strata_primary"],
            size=10.8,
            weight=700,
            family="IBM Plex Mono",
            baseline="central",
        )
    )
    svg.append(
        svg_text(
            mid_vx,
            mid_vy + 17,
            "(same model, IQ3_XXS)",
            fill=p["ink_muted"],
            size=10.4,
            italic=True,
            baseline="central",
        )
    )

    # 100% Labeled Cloud & Open-Weight API Peers — ZERO unlabeled mystery dots, 1:1 parity with Left Panel (+ Opus 4.6)!
    # Format: (model_id, display_label, tier, dx, dy, anchor, use_vertical_leader)
    scatter_peers = [
        ("mistral-5-0-nano", "Mistral 5 Nano (API)", "open", 10, 0, "start", False),
        ("muse-ember-1-1", "Muse Ember 1.1", "late", 10, 0, "start", False),
        ("claude-haiku-5-5", "Haiku 5.5", "late", -10, -2, "end", False),
        ("deepseek-v4-1-flash-1214", "DeepSeek V4.1 Flash", "open", 6, 17, "start", False),
        ("gemini-helium", "Gemini Helium", "late", 10, 0, "start", False),
        ("gpt-6-luna", "GPT-6 Luna", "late", 6, -14, "start", False),
        ("gemini-3-8-flash", "Gemini 3.8 Flash", "early", -10, 4, "end", False),
        ("gemini-4-neon", "Gemini 4 Neon", "late", -4, -22, "end", True),
        ("claude-opus-5-5", "Opus 5.5", "late", 6, -28, "start", True),
        ("claude-fable-5-2", "Fable 5.2", "late", 32, -18, "end", True),
        ("claude-sonnet-5", "Sonnet 5", "early", -10, 2, "end", False),
        ("qwen4-35b-a3b-official", "Qwen4-35B (API)", "open", -10, 1, "end", False),
        ("claude-opus-4-8", "Opus 4.8", "early", -10, 2, "end", False),
        ("claude-sonnet-4-6", "Sonnet 4.6", "early", -10, 0, "end", False),
        ("claude-opus-4-6", "Opus 4.6", "early", -4, 21, "end", True),
        ("gpt-6-3-astra", "GPT-6.3 Astra", "late", 34, 39, "end", True),
    ]

    for mid, lbl, tier, dx, dy, anc, use_leader in scatter_peers:
        m = by_id[mid]
        cx, cy = rsx(m["pricing_usd_per_1m"]["blended_3to1"]), rsy(m["output_speed_tok_s"])
        col, _ = tier_style[tier]
        if use_leader:
            y_end = cy + dy - (7.0 if dy > 0 else -7.0)
            y_st = cy + (5.5 if dy > 0 else -5.5)
            svg.append(
                f'<line x1="{cx:.2f}" y1="{y_st:.2f}" x2="{cx:.2f}" y2="{y_end:.2f}" '
                f'stroke="{col}" stroke-opacity="{leader_opacity}" stroke-width="1.2" />'
            )
        svg.append(draw_tier_marker(cx, cy, tier, size_scale=0.96))
        is_qwen_cloud = mid == "qwen4-35b-a3b-official"
        svg.append(
            svg_text(
                cx + dx,
                cy + dy,
                lbl,
                fill=p["ink_primary"] if is_qwen_cloud else col,
                size=11.2 if is_qwen_cloud else 11.0,
                weight=700 if is_qwen_cloud else 400,
                anchor=anc,
                baseline="central",
            )
        )

    # Local Strata-AGX Hero Point & clean upper-airspace readout (true c=1 blended + c=16 disclosed!)
    svg.append(
        f'<circle cx="{x_loc:.2f}" cy="{y_loc:.2f}" r="10.5" fill="{rgba(p["strata_primary"], 0.18 if theme == "dark" else 0.14)}" />'
    )
    svg.append(marker_circle(x_loc, y_loc, 6.2, p["strata_primary"], p["ground"], 1.8))

    svg.append(
        svg_text(
            x_loc - 6,
            63.0,
            "Strata-AGX 4× 4090 (local)",
            fill=p["strata_primary"],
            size=12.4,
            weight=700,
            baseline="central",
        )
    )
    svg.append(
        svg_text(
            x_loc - 6,
            81.0,
            f"{local_c1:.1f} tok/s · ${local_c1_blend_cost:.3f}/1M* (c=1)",
            fill=p["ink_primary"],
            size=11.2,
            weight=700,
            family="IBM Plex Mono",
            baseline="central",
        )
    )
    svg.append(
        svg_text(
            x_loc - 6,
            98.0,
            f"{fmt_int(local_c16_agg)} tok/s @ c=16 (${local_c16_dec_cost:.4f}/1M dec)",
            fill=p["ink_secondary"],
            size=10.6,
            family="IBM Plex Mono",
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


# ---------------------------------------------------------------------------
# FIGURE 10: 1x to 4x Consumer GPU Scaling (RTX 3090 Ampere & RTX 4090 Ada)
# ---------------------------------------------------------------------------
def _fmt_ctx_tokens(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1e6:.1f}M"
    return f"{int(round(tokens / 1024.0))}K"


def render_fig10(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 712
    svg_h = 478

    cs = data.get("community_scaling")
    if not isinstance(cs, dict) or not cs.get("topologies"):
        raise ValueError("render_fig10 requires community_scaling_summary.json (--community-scaling-json or committed file).")

    topos = cs["topologies"]
    order = [k for k in ("1x3090", "2x3090", "1x4090", "2x4090", "3x4090", "4x4090") if k in topos]
    amp_keys = [k for k in order if topos[k]["family"] == "ampere"]
    ada_keys = [k for k in order if topos[k]["family"] == "ada"]

    def _prefill_val(arm: dict[str, Any] | None) -> tuple[float | None, str]:
        if not isinstance(arm, dict):
            return None, ""
        pf = arm.get("prefill_http_tok_s") or {}
        if pf.get("64K") is not None:
            return float(pf["64K"]) / 1000.0, "64K"
        if pf.get("32K") is not None:
            return float(pf["32K"]) / 1000.0, "32K"
        return None, ""

    max_agg = max(topos[k]["agx"]["decode_cmax"]["agg_tok_s"] for k in order)
    max_pool_tok = max(topos[k]["context_capacity"]["agx_total_pool_tokens"] for k in order)
    max_pf_k = max((_prefill_val(topos[k]["agx"])[0] or 0.0) for k in order)
    max_pgpu = max(topos[k]["agx"]["decode_cmax"]["tok_s_per_gpu"] for k in order)

    headline = (
        f"Consumer GPU scaling from 1× RTX 3090 to 4× RTX 4090 reaches "
        f"{fmt_int(max_agg)} tok/s and {_fmt_ctx_tokens(max_pool_tok)} context"
    )
    subtitle = (
        "Matched Qwen4-35B-A3B (3B active, IQ3_XXS): 64K cold HTTP prefill, solo vs. max-agent decode, context pool, and per-GPU efficiency."
    )
    footer = (
        "Source: Verified 1×–4× RTX 4090 & 1×–2× RTX 3090 scaling suite (2026-12-22; 64K cold HTTP prefill, 512-tok HTTP decode, BF16 PLE). "
        "1×3090/1×4090 benchmarked at 2×128K (1×256K solo also verified; 1×4090 top rung 90K* in 131K ctx). "
        "2×4090 verified 4×512K; 3×4090 verified 8×512K; 4×4090 (24×512K, 4 GiB hot PLE, static LoRA) & 2×3090 (12×256K) Vanilla refs from 2026-12-21 320K ceiling. "
        "Panel D tok/J uses active NVML GPU power."
    )

    svg: list[str] = [
        f"<defs>"
        f'<linearGradient id="f10AdaWash" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{p["strata_primary"]}" stop-opacity="0.16" />'
        f'<stop offset="100%" stop-color="{p["strata_primary"]}" stop-opacity="0.00" />'
        f"</linearGradient>"
        f"</defs>"
    ]

    short_labels = {
        "1x3090": "1×3090",
        "2x3090": "2×3090",
        "1x4090": "1×4090",
        "2x4090": "2×4090",
        "3x4090": "3×4090",
        "4x4090": "4×4090",
    }
    row_labels = {
        "4x4090": "4× 4090 (96G)",
        "3x4090": "3× 4090 (72G)",
        "2x4090": "2× 4090 (48G)",
        "1x4090": "1× 4090 (24G)",
        "2x3090": "2× 3090 (48G)",
        "1x3090": "1× 3090 (24G)",
    }

    def build_col_xs(x0: float, x1: float) -> tuple[dict[str, float], float | None]:
        n_amp = len(amp_keys)
        n_ada = len(ada_keys)
        if n_amp > 0 and n_ada > 0:
            usable = x1 - x0 - 44.0
            gap_arch = 36.0
            span = usable - gap_arch
            step = span / max(1, (n_amp + n_ada - 1))
            xs: dict[str, float] = {}
            cur = x0 + 22.0
            for idx, k in enumerate(amp_keys):
                xs[k] = cur + idx * step
            div_x = xs[amp_keys[-1]] + (step + gap_arch) / 2.0
            ada_start = xs[amp_keys[-1]] + step + gap_arch
            for idx, k in enumerate(ada_keys):
                xs[k] = ada_start + idx * step
            return xs, div_x
        xs = {}
        n_all = len(order)
        step = (x1 - x0 - 44.0) / max(1, n_all - 1)
        for idx, k in enumerate(order):
            xs[k] = x0 + 22.0 + idx * step
        return xs, None

    # PANEL A (Top-Left, x=0..548): Cold Prompt Processing (64K cold HTTP, K tok/s)
    ax0, ax1 = 48.0, 538.0
    ay0, ay1 = 48.0, 180.0
    pf_ymax = max(60.0, math.ceil((max_pf_k * 1.18) / 10.0) * 10.0)

    def asy(kval: float) -> float:
        return ay1 - (kval / pf_ymax) * (ay1 - ay0)

    svg.append(svg_text(0, 15, "Cold prompt processing (64K HTTP, K tok/s)", fill=p["ink_primary"], size=14.6, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(
        svg_mixed_text(
            538,
            15,
            [
                ("● ", {"size": 11.2, "fill": p["strata_primary"]}),
                ("Ada AGX   ", {"size": 11.2, "fill": p["ink_secondary"]}),
                ("▲ ", {"size": 11.2, "fill": p["ampere_ochre"]}),
                ("Ampere AGX   ", {"size": 11.2, "fill": p["ink_secondary"]}),
                ("○ ", {"size": 11.2, "fill": p["vanilla_neutral"]}),
                ("Vanilla", {"size": 11.2, "fill": p["ink_muted"]}),
            ],
            anchor="end",
        )
    )

    pf_step = 15 if pf_ymax <= 60 else 20
    for yv in range(0, int(pf_ymax) + 1, pf_step):
        yy = asy(yv)
        svg.append(
            f'<line x1="{ax0:.2f}" y1="{yy:.2f}" x2="{ax1:.2f}" y2="{yy:.2f}" '
            f'stroke="{p["rule_strong"] if yv == 0 else p["grid"]}" stroke-width="{1.4 if yv == 0 else 1.0}" />'
        )
        svg.append(svg_text(ax0 - 9, yy, f"{yv}K" if yv > 0 else "0", fill=p["ink_muted"], size=11.0, family="IBM Plex Mono", anchor="end", baseline="central"))

    a_xs, a_div = build_col_xs(ax0, ax1)
    if a_div is not None:
        svg.append(f'<line x1="{a_div:.2f}" y1="{ay0 - 4:.2f}" x2="{a_div:.2f}" y2="{ay1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.1" stroke-dasharray="4 3" data-role="ref-line" />')

    for fam_keys, col, shp, is_ada in ((amp_keys, p["ampere_ochre"], "triangle", False), (ada_keys, p["strata_primary"], "circle", True)):
        agx_pts = []
        van_pts = []
        for k in fam_keys:
            av, arung = _prefill_val(topos[k]["agx"])
            vv, _ = _prefill_val(topos[k].get("vanilla"))
            if av is not None:
                agx_pts.append((k, a_xs[k], asy(av), av, arung))
            if vv is not None:
                van_pts.append((k, a_xs[k], asy(vv), vv))
        if len(van_pts) >= 2:
            vpath = "M " + " L ".join(f"{x:.2f} {y:.2f}" for _, x, y, _ in van_pts)
            svg.append(f'<path d="{vpath}" fill="none" stroke="{p["vanilla_neutral"]}" stroke-width="1.7" data-role="data-curve" />')
        if len(agx_pts) >= 2:
            apath = "M " + " L ".join(f"{x:.2f} {y:.2f}" for _, x, y, _, _ in agx_pts)
            if is_ada:
                area = apath + f" L {agx_pts[-1][1]:.2f} {ay1:.2f} L {agx_pts[0][1]:.2f} {ay1:.2f} Z"
                svg.append(f'<path d="{area}" fill="url(#f10AdaWash)" />')
            svg.append(f'<path d="{apath}" fill="none" stroke="{col}" stroke-width="2.6" data-role="data-curve" />')
        for k, x, y, vv in van_pts:
            svg.append(marker_circle(x, y, 4.0, p["ground"], p["vanilla_neutral"], 1.7))
        for k, x, y, av, arung in agx_pts:
            if shp == "triangle":
                svg.append(marker_triangle(x, y, 5.2, col, p["ground"], 1.5))
            else:
                svg.append(marker_circle(x, y, 4.8, col, p["ground"], 1.6))
            tag = f"{av:.1f}K" + ("*" if arung == "32K" else "")
            svg.append(svg_text(x, y - 12, tag, fill=col, size=10.8, weight=700, family="IBM Plex Mono", anchor="middle", halo_bg=p["ground"]))
        if van_pts:
            _, vx, vy, vv = van_pts[-1]
            if vy > ay1 - 24.0:
                svg.append(svg_text(vx + 9.0, vy, f"{vv:.1f}K", fill=p["vanilla_neutral"], size=10.2, family="IBM Plex Mono", anchor="start", baseline="central", halo_bg=p["ground"]))
            else:
                svg.append(svg_text(vx, vy + 16.0, f"{vv:.1f}K", fill=p["vanilla_neutral"], size=10.2, family="IBM Plex Mono", anchor="middle", halo_bg=p["ground"]))

    for k in order:
        svg.append(svg_text(a_xs[k], ay1 + 17, short_labels[k], fill=p["ink_primary"], size=11.2, weight=700, family="IBM Plex Mono", anchor="middle"))
    if amp_keys:
        svg.append(svg_text((a_xs[amp_keys[0]] + a_xs[amp_keys[-1]]) / 2.0, ay1 + 35, "Ampere (sm_86)", fill=p["ampere_ochre"], size=11.0, weight=700, anchor="middle"))
    if ada_keys:
        svg.append(svg_text((a_xs[ada_keys[0]] + a_xs[ada_keys[-1]]) / 2.0, ay1 + 35, "Ada Lovelace (sm_89)", fill=p["strata_primary"], size=11.0, weight=700, anchor="middle"))

    # PANEL B (Top-Right, x=578..1112): Solo c=1 vs. Peak c=max Decode
    bx0, bx1 = 632.0, 1098.0
    by0, by1 = 58.0, 180.0
    dec_ymax = max(2800.0, math.ceil((max_agg * 1.22) / 400.0) * 400.0)

    def bsy(val: float) -> float:
        return by1 - (val / dec_ymax) * (by1 - by0)

    svg.append(svg_text(578, 15, "Decode throughput: solo vs. max agents (tok/s)", fill=p["ink_primary"], size=14.6, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(
        svg_mixed_text(
            1112,
            15,
            [
                ("● ", {"size": 11.2, "fill": p["strata_primary"]}),
                ("c=max   ", {"size": 11.2, "fill": p["ink_secondary"]}),
                ("◆ ", {"size": 11.0, "fill": p["strata_cobalt"]}),
                ("c=1 solo   ", {"size": 11.2, "fill": p["ink_secondary"]}),
                ("○ ", {"size": 11.2, "fill": p["vanilla_neutral"]}),
                ("Vanilla", {"size": 11.2, "fill": p["ink_muted"]}),
            ],
            anchor="end",
            word_spacing="0.06em",
        )
    )

    dec_step = 700 if dec_ymax <= 2800 else 800
    for yv in range(0, int(dec_ymax) + 1, dec_step):
        yy = bsy(yv)
        svg.append(
            f'<line x1="{bx0:.2f}" y1="{yy:.2f}" x2="{bx1:.2f}" y2="{yy:.2f}" '
            f'stroke="{p["rule_strong"] if yv == 0 else p["grid"]}" stroke-width="{1.4 if yv == 0 else 1.0}" />'
        )
        lbl = f"{yv / 1000.0:.1f}K" if yv >= 1000 else str(yv)
        svg.append(svg_text(bx0 - 9, yy, lbl, fill=p["ink_muted"], size=11.0, family="IBM Plex Mono", anchor="end", baseline="central"))

    b_xs, b_div = build_col_xs(bx0, bx1)
    if b_div is not None:
        svg.append(f'<line x1="{b_div:.2f}" y1="{by0 - 4:.2f}" x2="{b_div:.2f}" y2="{by1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.1" stroke-dasharray="4 3" data-role="ref-line" />')

    for k in order:
        t = topos[k]
        col = p["ampere_ochre"] if t["family"] == "ampere" else p["strata_primary"]
        cx = b_xs[k]
        c1_v = t["agx"]["decode_c1"]["agg_tok_s"]
        cmax_v = t["agx"]["decode_cmax"]["agg_tok_s"]
        cmax_n = t["agx"]["decode_cmax"].get("concurrency")
        y_c1, y_cm = bsy(c1_v), bsy(cmax_v)

        svg.append(f'<line x1="{cx:.2f}" y1="{y_c1:.2f}" x2="{cx:.2f}" y2="{y_cm:.2f}" stroke="{col}" stroke-width="2.4" stroke-opacity="0.72" />')
        van = t.get("vanilla")
        if isinstance(van, dict) and isinstance(van.get("decode_cmax"), dict) and van["decode_cmax"].get("agg_tok_s") is not None:
            v_cm = van["decode_cmax"]["agg_tok_s"]
            svg.append(marker_circle(cx + 10.0, bsy(v_cm), 4.0, p["ground"], p["vanilla_neutral"], 1.7))

        svg.append(marker_diamond(cx, y_c1, 4.0, p["strata_cobalt"], p["ground"], 1.2))
        if t["family"] == "ampere":
            svg.append(marker_triangle(cx, y_cm, 5.4, col, p["ground"], 1.5))
        else:
            svg.append(marker_circle(cx, y_cm, 5.0, col, p["ground"], 1.6))

        top_lbl = f"{fmt_int(cmax_v)}" if cmax_v >= 1000 else f"{cmax_v:.0f}"
        svg.append(svg_text(cx, y_cm - 28, top_lbl, fill=col, size=11.0, weight=700, family="IBM Plex Mono", anchor="middle", halo_bg=p["ground"]))
        if cmax_n:
            svg.append(svg_text(cx, y_cm - 11, f"c={cmax_n}", fill=p["ink_muted"], size=10.0, family="IBM Plex Mono", anchor="middle", halo_bg=p["ground"]))

        svg.append(svg_text(cx, by1 + 17, short_labels[k], fill=p["ink_primary"], size=11.2, weight=700, family="IBM Plex Mono", anchor="middle"))
        svg.append(svg_text(cx, by1 + 35, f"c1:{c1_v:.0f}", fill=p["strata_cobalt"], size=10.2, family="IBM Plex Mono", anchor="middle"))

    svg.append(f'<line x1="0" y1="234" x2="1112" y2="234" stroke="{p["grid"]}" stroke-width="1.2" />')

    # PANEL C (Bottom-Left, x=0..548): Context Pool Capacity (log10 lollipop rail)
    bot_order = [k for k in ("4x4090", "3x4090", "2x4090", "1x4090", "2x3090", "1x3090") if k in topos]
    row_y0, row_step = 286.0, 26.5
    row_ybot = row_y0 + (len(bot_order) - 1) * row_step + 14.0

    cx0, cx1 = 112.0, 398.0
    cl_min, cl_max = math.log10(100_000.0), math.log10(20_000_000.0)

    def csx(tok: float) -> float:
        clamped = max(100_000.0, min(20_000_000.0, tok))
        return cx0 + (math.log10(clamped) - cl_min) / (cl_max - cl_min) * (cx1 - cx0)

    svg.append(svg_text(0, 258, "Resident context pool (tokens, log10 scale)", fill=p["ink_primary"], size=14.4, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(svg_text(548, 258, "○ Vanilla ceiling  →  ●/▲ AGX pool", fill=p["ink_muted"], size=10.6, anchor="end", word_spacing="0.04em"))

    for tv, tlbl in [(100_000, "100K"), (300_000, "300K"), (1_000_000, "1M"), (3_000_000, "3M"), (10_000_000, "10M")]:
        xx = csx(tv)
        svg.append(f'<line x1="{xx:.2f}" y1="{row_y0 - 11:.2f}" x2="{xx:.2f}" y2="{row_ybot:.2f}" stroke="{p["grid"]}" stroke-width="1.0" />')
        svg.append(svg_text(xx, row_ybot + 16, tlbl, fill=p["ink_muted"], size=11.0, family="IBM Plex Mono", anchor="middle"))
    svg.append(f'<line x1="{cx0:.2f}" y1="{row_ybot:.2f}" x2="{cx1:.2f}" y2="{row_ybot:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.3" />')
    svg.append(svg_text((cx0 + cx1) / 2.0, row_ybot + 34, "Total resident KV slots × context (log10 tokens)", fill=p["ink_secondary"], size=11.2, anchor="middle"))

    for idx, k in enumerate(bot_order):
        cy = row_y0 + idx * row_step
        t = topos[k]
        col = p["ampere_ochre"] if t["family"] == "ampere" else p["strata_primary"]
        cc = t["context_capacity"]
        agx_pool = cc["agx_total_pool_tokens"]
        van_pool = cc.get("vanilla_total_pool_tokens")
        slots = cc.get("agx_slots")
        slot_ctx = cc.get("agx_max_ctx_per_slot")

        svg.append(svg_text(cx0 - 10, cy, row_labels[k], fill=p["ink_primary"], size=11.2, weight=700, family="IBM Plex Mono", anchor="end", baseline="central"))
        x_agx = csx(agx_pool)
        svg.append(f'<line x1="{cx0:.2f}" y1="{cy:.2f}" x2="{x_agx:.2f}" y2="{cy:.2f}" stroke="{p["grid"]}" stroke-width="1.4" />')
        if van_pool and van_pool > 0 and agx_pool > van_pool:
            x_van = csx(van_pool)
            svg.append(f'<line x1="{x_van:.2f}" y1="{cy:.2f}" x2="{x_agx:.2f}" y2="{cy:.2f}" stroke="{col}" stroke-width="2.6" />')
            svg.append(marker_circle(x_van, cy, 3.8, p["ground"], p["vanilla_neutral"], 1.7))
        else:
            svg.append(f'<line x1="{cx0:.2f}" y1="{cy:.2f}" x2="{x_agx:.2f}" y2="{cy:.2f}" stroke="{col}" stroke-width="2.6" />')

        if t["family"] == "ampere":
            svg.append(marker_triangle(x_agx, cy, 4.8, col, p["ground"], 1.4))
        else:
            svg.append(marker_circle(x_agx, cy, 4.5, col, p["ground"], 1.4))

        detail = f"{_fmt_ctx_tokens(agx_pool)}"
        if slots and slot_ctx:
            detail += f" ({slots}×{_fmt_ctx_tokens(slot_ctx)})"
        if van_pool and agx_pool > van_pool:
            detail += f" vs {_fmt_ctx_tokens(van_pool)}"
        svg.append(svg_text(cx1 + 10, cy, detail, fill=col, size=10.6, weight=700, family="IBM Plex Mono", baseline="central"))

    # PANEL D (Bottom-Right, x=578..1112): Per-GPU Scaling & GPU Energy (linear 0-origin)
    dx0, dx1 = 682.0, 944.0
    pgpu_xmax = max(700.0, math.ceil((max_pgpu * 1.15) / 100.0) * 100.0)

    def dsx(val: float) -> float:
        return dx0 + (val / pgpu_xmax) * (dx1 - dx0)

    svg.append(svg_text(578, 258, "Per-GPU decode & GPU energy (c=max)", fill=p["ink_primary"], size=14.4, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(svg_text(1112, 258, "| Vanilla ref · NVML GPU tok/J", fill=p["ink_muted"], size=10.6, anchor="end"))

    pgpu_step = 200
    for xv in range(0, int(pgpu_xmax) + 1, pgpu_step):
        xx = dsx(xv)
        svg.append(
            f'<line x1="{xx:.2f}" y1="{row_y0 - 11:.2f}" x2="{xx:.2f}" y2="{row_ybot:.2f}" '
            f'stroke="{p["rule_strong"] if xv == 0 else p["grid"]}" stroke-width="{1.3 if xv == 0 else 1.0}" />'
        )
        svg.append(svg_text(xx, row_ybot + 16, str(xv), fill=p["ink_muted"], size=11.0, family="IBM Plex Mono", anchor="middle"))
    svg.append(f'<line x1="{dx0:.2f}" y1="{row_ybot:.2f}" x2="{dx1:.2f}" y2="{row_ybot:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.3" />')
    svg.append(svg_text((dx0 + dx1) / 2.0, row_ybot + 34, "Aggregate decode tok/s per GPU (zero-origin)", fill=p["ink_secondary"], size=11.2, anchor="middle"))

    for idx, k in enumerate(bot_order):
        cy = row_y0 + idx * row_step
        t = topos[k]
        col = p["ampere_ochre"] if t["family"] == "ampere" else p["strata_primary"]
        cm = t["agx"]["decode_cmax"]
        pgpu = cm["tok_s_per_gpu"]
        tok_j_gpu = cm.get("tok_per_j_gpu")
        cmax_n = cm.get("concurrency")

        svg.append(svg_text(dx0 - 10, cy, short_labels[k], fill=p["ink_primary"], size=11.2, weight=700, family="IBM Plex Mono", anchor="end", baseline="central"))
        bar_w = max(2.0, dsx(pgpu) - dx0)
        svg.append(f'<rect x="{dx0:.2f}" y="{cy - 6.0:.2f}" width="{bar_w:.2f}" height="12.0" rx="1.6" fill="{col}" fill-opacity="0.88" />')

        van = t.get("vanilla")
        if isinstance(van, dict) and isinstance(van.get("decode_cmax"), dict) and van["decode_cmax"].get("tok_s_per_gpu") is not None:
            v_pgpu = van["decode_cmax"]["tok_s_per_gpu"]
            xv = dsx(v_pgpu)
            svg.append(f'<line x1="{xv:.2f}" y1="{cy - 8.0:.2f}" x2="{xv:.2f}" y2="{cy + 8.0:.2f}" stroke="{p["ink_primary"]}" stroke-width="2.0" />')

        if tok_j_gpu is not None:
            readout = f"{pgpu:.0f} /GPU · {tok_j_gpu:.2f} tok/J"
        else:
            readout = f"{pgpu:.0f} /GPU (c={cmax_n})"
        svg.append(svg_text(dx1 + 10, cy, readout, fill=col, size=10.6, weight=700, family="IBM Plex Mono", baseline="central"))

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
# FIGURE 11: Tokens-to-Answer & Quality-Throughput Pareto (1200 x 752)
# ---------------------------------------------------------------------------
def render_fig11(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    W, H = 1200, 756
    svg_h = 532

    te = data["token_eff"]["arms"]
    f26 = data["frontier_2026"]
    by_id = {m["id"]: m for m in f26["models"]}
    # Matched single-config 2026-12-22 4x4090 prod build (BF16 PLE + 4 GiB hot VRAM + 310/310 Static LoRA)
    ada_prod = data["prod_verified"]["topologies"]["4x4090"]["agx"]
    ada_c1 = ada_prod["decode_c1"]["agg_tok_s"]
    ada_c24 = ada_prod["decode_cmax"]["agg_tok_s"]

    core6 = [
        "gpqa_diamond_avg3",
        "aime2025_avg3",
        "hmmt_feb_2025_avg3",
        "livecodebench_16k",
        "humanevalplus_avg3",
        "mmlu_pro",
    ]

    def _summarize_core6(arm_key: str) -> dict[str, float]:
        suites = te[arm_key]["suites"]
        macro_acc = sum(suites[s]["accuracy"] * 100.0 for s in core6) / len(core6)
        macro_wall = sum(suites[s]["solved_wall_s_median"] for s in core6) / len(core6)
        sol_reas = sol_ans = fail_tot = n_sol = 0
        for s in core6:
            for out_t, reas_t, _wt, passed in suites[s]["cases"]:
                if out_t is None:
                    continue
                rt = reas_t or 0
                if passed == 1:
                    n_sol += 1
                    sol_reas += rt
                    sol_ans += max(0, out_t - rt)
                else:
                    fail_tot += out_t
        tot_out = sol_reas + sol_ans + fail_tot
        tot_reas = sum(suites[s]["total_reasoning_tokens"] for s in core6)
        return {
            "macro_acc": macro_acc,
            "macro_wall": macro_wall,
            "eff_tok": tot_out / n_sol,
            "sol_reas_per_sol": sol_reas / n_sol,
            "sol_ans_per_sol": sol_ans / n_sol,
            "fail_per_sol": fail_tot / n_sol,
            "fail_pct": (fail_tot / tot_out) * 100.0,
            "think_pct": (tot_reas / tot_out) * 100.0,
        }

    def _summarize_bfcl(arm_key: str) -> dict[str, float]:
        sd = te[arm_key]["suites"]["bfcl_schema"]
        sol_reas = sol_ans = fail_tot = n_sol = 0
        for out_t, reas_t, _wt, passed in sd["cases"]:
            if out_t is None:
                continue
            rt = reas_t or 0
            if passed == 1:
                n_sol += 1
                sol_reas += rt
                sol_ans += max(0, out_t - rt)
            else:
                fail_tot += out_t
        return {
            "acc": sd["accuracy"] * 100.0,
            "eff_tok": (sol_reas + sol_ans + fail_tot) / n_sol,
            "sol_reas_per_sol": sol_reas / n_sol,
            "sol_ans_per_sol": sol_ans / n_sol,
            "fail_per_sol": fail_tot / n_sol,
            "wall": sd["solved_wall_s_median"],
        }

    c6 = {aid: _summarize_core6(aid) for aid in ("A-I1", "A-I4", "A-Q1", "A-V1", "A-V2")}
    bf = {aid: _summarize_bfcl(aid) for aid in ("A-I4", "A-I1", "A-V1")}

    bfcl_cut_van = (1.0 - bf["A-I4"]["eff_tok"] / bf["A-V1"]["eff_tok"]) * 100.0
    bfcl_cut_agx = (1.0 - bf["A-I4"]["eff_tok"] / bf["A-I1"]["eff_tok"]) * 100.0
    lat_speedup = c6["A-V1"]["macro_wall"] / c6["A-I1"]["macro_wall"]

    headline = (
        f"Strata-AGX cuts time-to-answer up to {lat_speedup:.1f}×; "
        f"BF16 + LoRA trims tool-calling tokens {bfcl_cut_van:.0f}–{bfcl_cut_agx:.0f}%"
    )
    subtitle = (
        "Left: local Qwen4-35B-A3B Core-6 accuracy, latency & effective tokens/solve (n=2,666 Core-6, n=5,051 BFCL). "
        "Right: Dec 2026 open peers (AA v5.1)."
    )
    footer = (
        f"Source: 4× RTX 4090 traces (2026-12-21; 28,483 plotted cases across Core-6 & BFCL; 45,725 total 4× 4090 tuples), "
        f"2026-12-22 4× 4090 prod receipt ({ada_c1:.0f} c=1 / {fmt_int(ada_c24)} c=24 tok/s, BF16 PLE + 310/310 static LoRA), "
        f"& Artificial Analysis v5.1 (2026-12-21). Pooled effective tokens/solve = total output tokens ÷ solved count (incl. failures; "
        f"*total <think> share includes 86%–89% <think> inside failures). Local Inspect-AI and AA v5.1 use separate harnesses."
    )

    svg: list[str] = []
    open_col = "#A2B0C0" if theme == "dark" else p["vanilla_neutral"]

    # LEFT PANEL TOP (x=0..612, y=0..226): Local Quality vs. Solved Latency
    lx0, lx1 = 52.0, 598.0
    ly0, ly1 = 44.0, 184.0
    x_min, x_max = 6.0, 18.0
    y_min, y_max = 67.5, 73.6

    def lsx(sec: float) -> float:
        return lx0 + (sec - x_min) / (x_max - x_min) * (lx1 - lx0)

    def lsy(acc: float) -> float:
        return ly1 - (acc - y_min) / (y_max - y_min) * (ly1 - ly0)

    svg.append(svg_text(0, 14, "Local arms: Core-6 accuracy vs. solved latency", fill=p["ink_primary"], size=14.6, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(svg_text(0, 31, "67.5–73.6% zoomed scale · position encodes accuracy", fill=p["ink_muted"], size=10.8))
    svg.append(svg_text(lx1, 31, "◄ Faster answer · Higher accuracy ▲", fill=p["strata_primary"], size=10.8, weight=700, anchor="end"))

    for yv in [68, 69, 70, 71, 72, 73]:
        yy = lsy(yv)
        svg.append(f'<line x1="{lx0:.2f}" y1="{yy:.2f}" x2="{lx1:.2f}" y2="{yy:.2f}" stroke="{p["grid"]}" stroke-width="1.0" />')
        svg.append(svg_text(lx0 - 9, yy, f"{yv}%", fill=p["ink_muted"], size=10.8, family="IBM Plex Mono", anchor="end", baseline="central"))
    svg.append(f'<line x1="{lx0:.2f}" y1="{ly1:.2f}" x2="{lx1:.2f}" y2="{ly1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.3" />')

    for xv in [6, 8, 10, 12, 14, 16, 18]:
        xx = lsx(xv)
        svg.append(f'<line x1="{xx:.2f}" y1="{ly1:.2f}" x2="{xx:.2f}" y2="{ly1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
        svg.append(svg_text(xx, ly1 + 16, f"{xv}s", fill=p["ink_muted"], size=10.8, family="IBM Plex Mono", anchor="middle"))
    svg.append(svg_text((lx0 + lx1) / 2.0, ly1 + 33, "Macro median solved latency (s, solved cases)", fill=p["ink_secondary"], size=11.4, anchor="middle"))

    pf_pts = [(lsx(c6[k]["macro_wall"]), lsy(c6[k]["macro_acc"])) for k in ("A-I1", "A-I4")]
    svg.append(
        f'<polyline points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in pf_pts)}" '
        f'fill="none" stroke="{p["strata_cobalt"]}" stroke-opacity="0.62" stroke-width="1.6" stroke-dasharray="4 3" data-role="frontier" />'
    )
    svg.append(
        svg_text(
            pf_pts[0][0] - 12.0,
            pf_pts[0][1] - 6.0,
            "Local Pareto",
            fill=p["strata_cobalt"],
            size=9.8,
            weight=700,
            anchor="end",
            halo_bg=p["ground"],
        )
    )

    arm_plot_specs = [
        ("A-I1", "IQ3_XXS", p["strata_primary"], "circle", 12, 16, "start", True),
        ("A-I4", "IQ3 + BF16 + LoRA", p["strata_cobalt"], "diamond", -12, -24, "end", True),
        ("A-Q1", "Q3_K_XXS", p["strata_cobalt"], "square", 12, -1, "start", True),
        ("A-V2", "Vanilla Q3_K", p["vanilla_neutral"], "hollow", -16, 20, "start", False),
        ("A-V1", "Vanilla IQ3", p["vanilla_neutral"], "hollow", 116, -32, "end", False),
    ]
    # Subtle leader line connecting A-V1 dot to its upper-right label so A-V1 vs A-V2 dots are unmistakable
    v1_cx, v1_cy = lsx(c6["A-V1"]["macro_wall"]), lsy(c6["A-V1"]["macro_acc"])
    svg.append(
        f'<line x1="{v1_cx + 3.5:.2f}" y1="{v1_cy - 4.5:.2f}" x2="{v1_cx + 22.0:.2f}" y2="{v1_cy - 13.0:.2f}" '
        f'stroke="{p["vanilla_neutral"]}" stroke-opacity="0.65" stroke-width="1.1" />'
    )
    for aid, lbl, col, shp, dx, dy, anc, bold in arm_plot_specs:
        d = c6[aid]
        cx, cy = lsx(d["macro_wall"]), lsy(d["macro_acc"])
        if shp == "circle":
            svg.append(marker_circle(cx, cy, 5.4, col, p["ground"], 1.7))
        elif shp == "diamond":
            svg.append(marker_diamond(cx, cy, 6.0, col, p["ground"], 1.6))
        elif shp == "square":
            svg.append(marker_square(cx, cy, 8.8, col, p["ground"], 1.5))
        else:
            svg.append(marker_circle(cx, cy, 4.5, p["ground"], col, 1.9))
        svg.append(svg_text(cx + dx, cy + dy, lbl, fill=col, size=11.0, weight=700 if bold else 400, anchor=anc, halo_bg=p["ground"]))
        sub_txt = f"{d['macro_acc']:.2f}% · {fmt_int(d['eff_tok'])} tok · {d['macro_wall']:.1f}s"
        svg.append(svg_text(cx + dx, cy + dy + 16, sub_txt, fill=p["ink_secondary"] if bold else p["ink_muted"], size=9.8, family="IBM Plex Mono", anchor=anc, halo_bg=p["ground"]))

    # LEFT PANEL BOTTOM (x=0..612, y=230..530): Stacked Token Budget with TWO Independent Zero-Origin X-Axes
    svg.append(f'<line x1="0" y1="229" x2="612" y2="229" stroke="{p["grid"]}" stroke-width="1.1" />')
    svg.append(svg_text(0, 248, "Pooled effective tokens / solve (incl. failures)", fill=p["ink_primary"], size=14.2, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(svg_text(612, 248, "Independent zero-origin scales", fill=p["ink_muted"], size=10.4, anchor="end"))
    svg.append(
        svg_mixed_text(
            0,
            266,
            [
                ("■ ", {"size": 10.8, "fill": p["strata_primary"]}),
                ("Solved <think>   ", {"size": 10.8, "fill": p["ink_secondary"]}),
                ("■ ", {"size": 10.8, "fill": p["strata_cobalt"]}),
                ("Solved answer   ", {"size": 10.8, "fill": p["ink_secondary"]}),
                ("■ ", {"size": 10.8, "fill": p["signal_vermilion"]}),
                ("Wasted on failures   ", {"size": 10.8, "fill": p["ink_secondary"]}),
                ("(muted = Vanilla)", {"size": 10.4, "fill": p["ink_muted"]}),
            ],
        )
    )

    bx0, bx1 = 132.0, 408.0
    bar_h = 9.5

    # Sub-chart 1: CORE-6 (0..3,500 independent zero-origin axis)
    c6_xmax = 3500.0
    svg.append(svg_text(0, 286, "CORE-6 REASONING & CODING (n=2,666 · 0–3.5K token scale)", fill=p["ink_muted"], size=10.0, weight=700, tracking="0.03em"))
    c6_y0, c6_step = 301.0, 18.0
    c6_bar_rows = [
        ("A-I1", "IQ3_XXS"),
        ("A-I4", "IQ3 + BF16 + LoRA"),
        ("A-Q1", "Q3_K_XXS"),
        ("A-V1", "Vanilla IQ3"),
        ("A-V2", "Vanilla Q3_K"),
    ]
    c6_axis_y = c6_y0 + (len(c6_bar_rows) - 1) * c6_step + 11.0
    for tv, tlbl in [(0, "0"), (1000, "1K"), (2000, "2K"), (3000, "3K")]:
        xx = bx0 + (tv / c6_xmax) * (bx1 - bx0)
        svg.append(f'<line x1="{xx:.2f}" y1="{c6_y0 - 8:.2f}" x2="{xx:.2f}" y2="{c6_axis_y:.2f}" stroke="{p["rule_strong"] if tv == 0 else p["grid"]}" stroke-width="{1.2 if tv == 0 else 0.9}" />')
        svg.append(svg_text(xx, c6_axis_y + 13, tlbl, fill=p["ink_muted"], size=9.8, family="IBM Plex Mono", anchor="middle"))
    svg.append(f'<line x1="{bx0:.2f}" y1="{c6_axis_y:.2f}" x2="{bx1:.2f}" y2="{c6_axis_y:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')

    for idx, (aid, lbl) in enumerate(c6_bar_rows):
        cy = c6_y0 + idx * c6_step
        d = c6[aid]
        is_van = aid.startswith("A-V")
        op = "0.52" if is_van else "0.90"
        w_tr = (d["sol_reas_per_sol"] / c6_xmax) * (bx1 - bx0)
        w_an = (d["sol_ans_per_sol"] / c6_xmax) * (bx1 - bx0)
        w_fl = (d["fail_per_sol"] / c6_xmax) * (bx1 - bx0)
        svg.append(svg_text(bx0 - 9, cy, lbl, fill=p["ink_muted"] if is_van else p["ink_primary"], size=10.6, weight=400 if is_van else 700, anchor="end", baseline="central"))
        svg.append(f'<rect x="{bx0:.2f}" y="{cy - bar_h / 2:.2f}" width="{w_tr:.2f}" height="{bar_h:.2f}" fill="{p["strata_primary"]}" fill-opacity="{op}" />')
        svg.append(f'<rect x="{bx0 + w_tr:.2f}" y="{cy - bar_h / 2:.2f}" width="{w_an:.2f}" height="{bar_h:.2f}" fill="{p["strata_cobalt"]}" fill-opacity="{op}" />')
        svg.append(f'<rect x="{bx0 + w_tr + w_an:.2f}" y="{cy - bar_h / 2:.2f}" width="{w_fl:.2f}" height="{bar_h:.2f}" fill="{p["signal_vermilion"]}" fill-opacity="{op}" />')
        svg.append(
            svg_text(
                bx1 + 9,
                cy,
                f"{fmt_int(d['eff_tok'])} ({d['fail_pct']:.0f}% fail; {d['think_pct']:.0f}% think*)",
                fill=p["ink_muted"] if is_van else p["ink_secondary"],
                size=9.8,
                weight=700 if aid == "A-I1" else 400,
                family="IBM Plex Mono",
                baseline="central",
            )
        )

    # Explicit scale-change divider between CORE-6 (0–3.5K) and BFCL (0–500)
    div_y = c6_axis_y + 24.0
    svg.append(f'<line x1="0" y1="{div_y:.2f}" x2="612" y2="{div_y:.2f}" stroke="{p["grid"]}" stroke-width="1.0" stroke-dasharray="4 3" data-role="ref-line" />')

    # Sub-chart 2: BFCL (0..500 independent zero-origin axis)
    bf_xmax = 500.0
    bf_hdr_y = div_y + 16.0
    svg.append(
        svg_text(
            0,
            bf_hdr_y,
            f"BFCL TOOL-CALLING (n=5,051 · 0–500 token scale) — LoRA −{bfcl_cut_van:.1f}% vs. Vanilla",
            fill=p["strata_primary"],
            size=10.0,
            weight=700,
            tracking="0.03em",
        )
    )
    bf_y0, bf_step = bf_hdr_y + 16.0, 18.0
    bf_bar_rows = [
        ("A-I4", "IQ3 + BF16 + LoRA"),
        ("A-I1", "IQ3_XXS"),
        ("A-V1", "Vanilla IQ3"),
    ]
    bf_axis_y = bf_y0 + (len(bf_bar_rows) - 1) * bf_step + 11.0
    for tv in [0, 100, 200, 300, 400, 500]:
        xx = bx0 + (tv / bf_xmax) * (bx1 - bx0)
        svg.append(f'<line x1="{xx:.2f}" y1="{bf_y0 - 8:.2f}" x2="{xx:.2f}" y2="{bf_axis_y:.2f}" stroke="{p["rule_strong"] if tv == 0 else p["grid"]}" stroke-width="{1.2 if tv == 0 else 0.9}" />')
        svg.append(svg_text(xx, bf_axis_y + 13, str(tv), fill=p["ink_muted"], size=9.8, family="IBM Plex Mono", anchor="middle"))
    svg.append(f'<line x1="{bx0:.2f}" y1="{bf_axis_y:.2f}" x2="{bx1:.2f}" y2="{bf_axis_y:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')

    for idx, (aid, lbl) in enumerate(bf_bar_rows):
        cy = bf_y0 + idx * bf_step
        d = bf[aid]
        is_van = aid.startswith("A-V")
        is_hero = aid == "A-I4"
        op = "0.52" if is_van else "0.90"
        w_tr = (d["sol_reas_per_sol"] / bf_xmax) * (bx1 - bx0)
        w_an = (d["sol_ans_per_sol"] / bf_xmax) * (bx1 - bx0)
        w_fl = (d["fail_per_sol"] / bf_xmax) * (bx1 - bx0)
        svg.append(svg_text(bx0 - 9, cy, lbl, fill=p["strata_primary"] if is_hero else (p["ink_muted"] if is_van else p["ink_primary"]), size=10.6, weight=700 if not is_van else 400, anchor="end", baseline="central"))
        svg.append(f'<rect x="{bx0:.2f}" y="{cy - bar_h / 2:.2f}" width="{w_tr:.2f}" height="{bar_h:.2f}" fill="{p["strata_primary"]}" fill-opacity="{op}" />')
        svg.append(f'<rect x="{bx0 + w_tr:.2f}" y="{cy - bar_h / 2:.2f}" width="{w_an:.2f}" height="{bar_h:.2f}" fill="{p["strata_cobalt"]}" fill-opacity="{op}" />')
        svg.append(f'<rect x="{bx0 + w_tr + w_an:.2f}" y="{cy - bar_h / 2:.2f}" width="{w_fl:.2f}" height="{bar_h:.2f}" fill="{p["signal_vermilion"]}" fill-opacity="{op}" />')
        svg.append(
            svg_text(
                bx1 + 9,
                cy,
                f"{d['eff_tok']:.0f} tok · {d['acc']:.1f}% acc",
                fill=p["strata_primary"] if is_hero else (p["ink_muted"] if is_van else p["ink_secondary"]),
                size=10.2,
                weight=700 if is_hero else 400,
                family="IBM Plex Mono",
                baseline="central",
            )
        )

    svg.append(f'<line x1="628" y1="6" x2="628" y2="520" stroke="{p["grid"]}" stroke-width="1.2" />')

    # RIGHT PANEL (x=644..1112, y=0..526): Grounded Dec 2026 Peers (AA v5.1, TRUE 0M X-origin!)
    rx0, rx1 = 696.0, 1098.0
    ry0, ry1 = 56.0, 412.0

    peer_records = []
    for m in f26["models"]:
        bm = m.get("benchmarks", {})
        if bm.get("aa_output_tokens_m") is not None and bm.get("aa_intelligence_index_v5_1") is not None:
            peer_records.append(m)

    max_aa = max(m["benchmarks"]["aa_intelligence_index_v5_1"] for m in peer_records)
    max_tok_m = max(m["benchmarks"]["aa_output_tokens_m"] for m in peer_records)
    ry_min = 8.0
    ry_max = max(38.0, math.ceil((max_aa + 4.0) / 5.0) * 5.0)
    rx_min = 0.0
    rx_max = max(240.0, math.ceil((max_tok_m + 20.0) / 20.0) * 20.0)

    def rsx(tok_m: float) -> float:
        return rx0 + (tok_m - rx_min) / (rx_max - rx_min) * (rx1 - rx0)

    def rsy(aa_idx: float) -> float:
        return ry1 - (aa_idx - ry_min) / (ry_max - ry_min) * (ry1 - ry0)

    svg.append(svg_text(644, 14, "Dec 2026 open peers: AA v5.1 vs. output tokens", fill=p["ink_primary"], size=14.6, weight=700, tracking="-0.01em", role="panel-title"))
    svg.append(svg_text(644, 32, "Separate Artificial Analysis v5.1 harness (native precision)", fill=p["ink_muted"], size=10.6))
    svg.append(svg_text(rx1, 32, "◄ Concise · Smarter ▲", fill=p["strata_primary"], size=10.6, weight=700, anchor="end"))

    aa_step = 5 if ry_max <= 40 else 10
    for yv in range(10, int(ry_max) + 1, aa_step):
        yy = rsy(yv)
        svg.append(f'<line x1="{rx0:.2f}" y1="{yy:.2f}" x2="{rx1:.2f}" y2="{yy:.2f}" stroke="{p["grid"]}" stroke-width="1.0" />')
        svg.append(svg_text(rx0 - 9, yy, str(yv), fill=p["ink_muted"], size=10.8, family="IBM Plex Mono", anchor="end", baseline="central"))
    svg.append(f'<line x1="{rx0:.2f}" y1="{ry1:.2f}" x2="{rx1:.2f}" y2="{ry1:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.3" />')
    svg.append(svg_text(650.0, (ry0 + ry1) / 2.0, "AA Intelligence Index v5.1", fill=p["ink_secondary"], size=11.0, anchor="middle", rotate=-90.0))

    for xv in [0, 50, 100, 150, 200]:
        xx = rsx(xv)
        svg.append(f'<line x1="{xx:.2f}" y1="{ry0:.2f}" x2="{xx:.2f}" y2="{ry1:.2f}" stroke="{p["rule_strong"] if xv == 0 else p["grid"]}" stroke-width="{1.2 if xv == 0 else 1.0}" />')
        svg.append(f'<line x1="{xx:.2f}" y1="{ry1:.2f}" x2="{xx:.2f}" y2="{ry1 + 5:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.2" />')
        svg.append(svg_text(xx, ry1 + 17, f"{xv}M" if xv > 0 else "0", fill=p["ink_muted"], size=10.8, family="IBM Plex Mono", anchor="middle"))
    svg.append(svg_text((rx0 + rx1) / 2.0, ry1 + 35, "Total output tokens across AA v5.1 suite (millions, 0-origin)", fill=p["ink_secondary"], size=11.2, anchor="middle"))

    if "muse-glimmer-1-5" in by_id and "mistral-5-0-nano" in by_id:
        g_m, n_m = by_id["muse-glimmer-1-5"]["benchmarks"], by_id["mistral-5-0-nano"]["benchmarks"]
        ef_pts = [
            (rsx(g_m["aa_output_tokens_m"]), rsy(g_m["aa_intelligence_index_v5_1"])),
            (rsx(n_m["aa_output_tokens_m"]), rsy(n_m["aa_intelligence_index_v5_1"])),
        ]
        svg.append(
            f'<polyline points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in ef_pts)}" '
            f'fill="none" stroke="{open_col}" stroke-opacity="0.65" stroke-width="1.5" stroke-dasharray="4 3" data-role="frontier" />'
        )
        svg.append(
            svg_text(
                (ef_pts[0][0] + ef_pts[1][0]) / 2.0 - 4.0,
                (ef_pts[0][1] + ef_pts[1][1]) / 2.0 - 15.0,
                "Open-peer frontier",
                fill=p["ink_muted"],
                size=9.8,
                anchor="middle",
                halo_bg=p["ground"],
            )
        )

    peer_layout = {
        "mistral-5-0-nano": ("Mistral 5 Nano (95B/7B)", 11, -3, "start"),
        "muse-glimmer-1-5": ("Muse Glimmer 1.5 (30B)", -6, 22, "start"),
        "qwen4-35b-a3b-official": ("Qwen4-35B-A3B (35B/3B)", -12, -8, "end"),
        "inkling-2-mini": ("Inkling 2 Mini (26B/5B)", -11, 2, "end"),
        "nemotron-3-5-super-vl": ("Nemotron 3.5 Super (120B/12B)", 11, -4, "start"),
    }

    qwen_m = by_id["qwen4-35b-a3b-official"]["benchmarks"]["aa_output_tokens_m"]
    glim_m = by_id["muse-glimmer-1-5"]["benchmarks"]["aa_output_tokens_m"]
    verb_ratio = qwen_m / glim_m

    for m in peer_records:
        mid = m["id"]
        bm = m["benchmarks"]
        tok_m = bm["aa_output_tokens_m"]
        aa = bm["aa_intelligence_index_v5_1"]
        cx, cy = rsx(tok_m), rsy(aa)
        is_hero = mid == "qwen4-35b-a3b-official"
        lbl, dx, dy, anc = peer_layout.get(mid, (m["name"], 10, 0, "start"))
        if is_hero:
            svg.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="10.0" fill="{rgba(p["strata_primary"], 0.18 if theme == "dark" else 0.14)}" />')
            svg.append(marker_circle(cx, cy, 5.6, p["strata_primary"], p["ground"], 1.7))
        else:
            svg.append(marker_triangle(cx, cy, 5.2, open_col, p["ground"], 1.3))
        col = p["strata_primary"] if is_hero else p["ink_primary"]
        svg.append(svg_text(cx + dx, cy + dy, lbl, fill=col, size=11.0 if is_hero else 10.6, weight=700 if is_hero else 400, anchor=anc, halo_bg=p["ground"]))
        extra = f"{aa:.1f} · {tok_m:.0f}M" + (f" ({verb_ratio:.1f}× leaner)" if mid == "muse-glimmer-1-5" else " tok")
        svg.append(svg_text(cx + dx, cy + dy + 17, extra, fill=p["strata_primary"] if is_hero else p["ink_muted"], size=10.0, weight=700 if is_hero else 400, family="IBM Plex Mono", anchor=anc, halo_bg=p["ground"]))

    svg.append(
        svg_mixed_text(
            644,
            482,
            [
                ("Engine-speed takeaway: ", {"size": 11.4, "weight": 700, "fill": p["ink_primary"]}),
                (f"Qwen4-35B emits {verb_ratio:.1f}× more tokens than Glimmer 1.5,", {"size": 11.4, "fill": p["ink_secondary"]}),
            ],
            word_spacing="0.04em",
        )
    )
    svg.append(
        svg_text(
            644,
            501,
            f"making 3B-active decode ({ada_c1:.0f} c=1 / {fmt_int(ada_c24)} c=24 tok/s on 4× 4090) decisive.",
            fill=p["ink_secondary"],
            size=11.4,
            word_spacing="0.04em",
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


# ---------------------------------------------------------------------------
# FIGURE 12: 2026 Frontier Benchmarks & 3-Peer Equal-Teamwork Scaling (1200 x 804)
# ---------------------------------------------------------------------------
def render_fig12(font_css: str, theme: str, data: dict[str, Any]) -> tuple[str, int, int, int]:
    p = PALETTES[theme]
    ft = data["frontier_teamwork"]
    suites = ft["suites"]
    refs = ft["matched_2026_references"]

    aime = suites["aime_2026"]
    lcb = suites["livecodebench_v6"]
    lcb_ac = lcb["matched_atcoder_60"]
    lcb_cap = lcb["single_1x"]["reasoning_cap_9848_audit"]
    tau2 = suites["tau2_bench"]
    tb2 = suites["terminal_bench_2_0"]["single_1x"]
    loco = suites["locodiff"]["single_1x"]
    has_swe = isinstance(ft.get("swebench_verified_50"), dict)
    has_tb2_3p = isinstance(ft.get("tb2_30_3peer"), dict)

    W = 1200
    svg_h = 568 if not has_swe else 644
    H = 812 if not has_swe else 888

    aime_1x = aime["single_1x"]["pct"]
    aime_1x_n = aime["single_1x"]["passed"]
    aime_p0_norm_pct = aime["peer_teamwork_3x"]["peer0_norm_pct"]
    aime_p0_norm_n = aime["peer_teamwork_3x"]["peer0_norm"]
    aime_mv = aime["majvote_3x"]["pct"]
    aime_mv_n = aime["majvote_3x"]["passed"]
    aime_3p = aime["peer_teamwork_3x"]["pct"]
    aime_3p_n = aime["peer_teamwork_3x"]["passed"]
    aime_d_raw = aime["peer_teamwork_3x"]["delta_vs_1x_raw_pp"]
    aime_d_norm = aime["peer_teamwork_3x"]["delta_vs_peer0_norm_pp"]
    aime_d_mv = aime["peer_teamwork_3x"]["delta_vs_majvote_pp"]
    aime_rescues = aime["peer_teamwork_3x"]["pure_teamwork_rescues"]
    aime_rw, aime_wr = aime["peer_teamwork_3x"]["flips_norm_rw_wr"]
    aime_tok_m = aime["peer_teamwork_3x"]["output_tok_mult"]
    aime_tot_m = aime["peer_teamwork_3x"]["total_tok_mult"]
    aime_agg_tok_m = aime["peer_teamwork_3x"]["aggregate_comp_tok_mult"]
    aime_agg_wall_m = aime["peer_teamwork_3x"]["aggregate_wall_mult"]
    aime_wall_med = aime["peer_teamwork_3x"]["wall_mult_median"]
    aime_wall_mean = aime["peer_teamwork_3x"]["wall_mult_mean"]

    lcb_full_pct = lcb["single_1x"]["pct"]
    lcb_full_n = lcb["single_1x"]["n"]
    lcb_ac_1x = lcb_ac["single_1x"]["pct"]
    lcb_ac_1x_n = lcb_ac["single_1x"]["passed"]
    lcb_ac_3p = lcb_ac["peer_teamwork_3x"]["pct"]
    lcb_ac_3p_n = lcb_ac["peer_teamwork_3x"]["passed"]
    lcb_ac_d = lcb_ac["peer_teamwork_3x"]["delta_vs_1x_pp"]
    lcb_tok_m = lcb_ac["peer_teamwork_3x"]["output_tok_mult"]
    lcb_wall_med = lcb_ac["peer_teamwork_3x"]["wall_mult_median"]
    lcb_wall_mean = lcb_ac["peer_teamwork_3x"]["wall_mult_mean"]
    lcb_checks = lcb_ac["peer_teamwork_3x"]["sandbox_verifications_run"]
    lcb_mcn = lcb_ac["peer_teamwork_3x"]["mcnemar_n11_n10_n01_n00"]
    lcb_p = lcb_ac["peer_teamwork_3x"]["mcnemar_p_two_sided"]

    tau_macro = tau2["macro_avg_pct"]
    tau_tel = tau2["domains"]["telecom"]["pct"]
    tau_ret = tau2["domains"]["retail"]["pct"]
    tau_air = tau2["domains"]["airline"]["pct"]
    tau_cache = tau2["kv_cache_hit_pct"]
    tb2_ci_lo, tb2_ci_hi = tb2["wilson_95_ci_pct"]

    headline = (
        f"3-Peer Teamwork lifts Qwen4-35B to {aime_3p:.1f}% on AIME 2026 "
        f"& {lcb_ac_3p:.1f}% on LCB v6 AtCoder (n=60)"
    )
    subtitle = (
        f"Strict paired 1× vs. 3× MajVote@3 vs. 3× Equal-Peer Teamwork (disclosed ~7–8× output-token budget) "
        f"and matched 2026 suites on 4× RTX 4090."
    )
    footer = (
        f"Sources: Strata-AGX 4× RTX 4090 (2026-12-22; Qwen4-35B-A3B IQ3_XXS + BF16 PLE + static LoRA); "
        f"primary 2026 cards & leaderboards: matharena.ai/aime2026, tbench.ai (TB 2.0 only — excludes TB 2.1 & TB 4.1), "
        f"DeepMind Gemini 3.1 Pro PDF, HuggingFace Qwen3.5-35B/397B cards, artificialanalysis.ai. "
        f"*3× Team uses {aime_tok_m:.2f}×–{lcb_tok_m:.2f}× output tok ({aime_tot_m:.1f}× total AIME; {aime_wall_med:.2f}×–{lcb_wall_med:.2f}× med wall). "
        f"†Local τ²-bench uses self-hosted Qwen4 user sim (20 tasks/dom × 2 ep; distinct from official GPT-4.1 sim). "
        f"‡TB 2.0 local n=30 (1.0× default limit; Dec 21 2400s cap scored 63.3–73.3%) vs. n=89 full. "
        f"§LCB test6 (2025-01..04) vs. full v6 (2024-08..2025-05); {lcb_cap['capped'][1]}/{lcb_full_n} hit 9,848-tok cap ({lcb_cap['capped_pct']:.1f}% vs. {lcb_cap['uncapped_pct']:.1f}% uncapped). "
        f"LoCoDiff (8K cap): {loco['pct']:.1f}% ({loco['passed']}/{loco['n']}, vs. Dec 21 4K cap 26.7%)."
    )

    svg: list[str] = []

    # Unified 1-to-1 Figure-Wide Color Map (WCAG AA >= 5.59:1 across BOTH themes!)
    col_3p = "#34D399" if theme == "dark" else "#046C4E"        # Emerald: 3x Equal-Peer Teamwork (A + B)
    col_1x = "#FBBF24" if theme == "dark" else "#854D0E"        # Amber/Gold: 1x Qwen4-35B (A + B)
    col_mv = "#A78BFA" if theme == "dark" else "#6D28D9"        # Violet: 3x MajVote@3 (A only)
    col_cloud = p["strata_cobalt"]                               # Cobalt Blue: 2026 Cloud (B only)
    col_open = "#A2B0C0" if theme == "dark" else p["vanilla_neutral"]  # Slate Grey: 2026 Open (B only)
    col_warn = "#FB923C" if theme == "dark" else "#B43B0B"      # Vermilion: Disclosure banner accent

    banner_bg = "#1E1713" if theme == "dark" else "#FFF8F3"
    hero_band_3p = "#112827" if theme == "dark" else "#EEF9F4"
    hero_band_1x = "#241E12" if theme == "dark" else "#FEF9EE"

    # =======================================================================
    # PANEL A (Left, x = 0 .. 522): Paired Test-Time Scaling Lift
    # =======================================================================
    svg.append(
        svg_text(
            0,
            14,
            "Paired test-time scaling: 1× vs. 3× Equal-Peer Teamwork",
            fill=p["ink_primary"],
            size=14.6,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )

    # Prominent Compute-Budget Disclosure Banner (dominant 12.2px metric line, WCAG >= 5.59:1)
    svg.append(
        f'<rect x="0" y="24" width="520" height="72" rx="3" fill="{banner_bg}" '
        f'stroke="{col_warn}" stroke-opacity="0.55" stroke-width="1.2" data-box-id="compute-banner" />'
    )
    svg.append(f'<rect x="0" y="24" width="4.5" height="72" rx="1.5" fill="{col_warn}" />')
    svg.append(
        svg_text(
            14,
            40,
            "TEST-TIME COMPUTE DISCLOSURE · 3 EQUAL PEERS · ZERO BOSS MODEL",
            fill=col_warn,
            size=10.4,
            weight=700,
            tracking="0.03em",
            inside="compute-banner",
        )
    )
    svg.append(
        svg_text(
            14,
            63,
            f"{aime_tok_m:.1f}×–{lcb_tok_m:.1f}× out tok · {aime_tot_m:.1f}× total (AIME) · 2.5× med wall",
            fill=p["ink_primary"],
            size=12.1,
            weight=700,
            family="IBM Plex Mono",
            inside="compute-banner",
        )
    )
    svg.append(
        svg_text(
            14,
            84,
            f"Mean per-case wall: {aime_wall_mean:.1f}× (AIME) / {lcb_wall_mean:.1f}× (LCB) · Suite totals: {aime_agg_tok_m:.1f}× tok / {aime_agg_wall_m:.1f}× wall (AIME)",
            fill=p["ink_secondary"],
            size=9.7,
            inside="compute-banner",
        )
    )

    # Legend for Panel A (strict 1-to-1 figure-wide colors!)
    svg.append(
        svg_mixed_text(
            0,
            114,
            [
                ("◆ ", {"size": 11.4, "fill": col_1x}),
                ("1× Qwen4-35B", {"size": 11.2, "weight": 700, "fill": col_1x}),
                ("■ ", {"size": 11.2, "fill": col_mv, "dx": "16"}),
                ("3× MajVote@3", {"size": 11.2, "weight": 700, "fill": col_mv}),
                ("● ", {"size": 11.4, "fill": col_3p, "dx": "16"}),
                ("3× Equal-Peer Teamwork", {"size": 11.2, "weight": 700, "fill": col_3p}),
            ],
        )
    )

    # Zero-origin vertical grouped bar chart (0% .. 100%)
    ax0, ax1 = 44.0, 514.0
    ay0, ay1 = 166.0, 356.0

    def asy(pct: float) -> float:
        return ay1 - (pct / 100.0) * (ay1 - ay0)

    for yv in (0, 20, 40, 60, 80, 100):
        yy = asy(yv)
        svg.append(
            f'<line x1="{ax0:.2f}" y1="{yy:.2f}" x2="{ax1:.2f}" y2="{yy:.2f}" '
            f'stroke="{p["rule_strong"] if yv == 0 else p["grid"]}" stroke-width="{1.3 if yv == 0 else 1.0}" />'
        )
        svg.append(
            svg_text(
                ax0 - 8,
                yy,
                f"{yv}%",
                fill=p["ink_muted"],
                size=10.6,
                family="IBM Plex Mono",
                anchor="end",
                baseline="central",
            )
        )

    # Assemble Panel A bar groups (auto-expands if tb2_30_3peer is populated)
    a_groups: list[dict[str, Any]] = [
        {
            "title": f"AIME 2026 (n={aime['n']})",
            "lift_tag": f"+{aime_d_raw:.1f} pp (+{aime_d_mv:.1f} pp vs MajVote)",
            "bars": [
                ("1× Single", aime_1x, f"{aime_1x_n}/{aime['n']}", col_1x, False),
                ("MajVote@3", aime_mv, f"{aime_mv_n}/{aime['n']}", col_mv, False),
                ("3× Team", aime_3p, f"{aime_3p_n}/{aime['n']}", col_3p, True),
            ],
        },
        {
            "title": f"LCB v6 AtCoder (n={lcb_ac['n']})",
            "lift_tag": f"+{lcb_ac_d:.1f} pp (paired, p={lcb_p:.2f})",
            "bars": [
                ("1× Single", lcb_ac_1x, f"{lcb_ac_1x_n}/{lcb_ac['n']}", col_1x, False),
                ("3× Team", lcb_ac_3p, f"{lcb_ac_3p_n}/{lcb_ac['n']}", col_3p, True),
            ],
        },
    ]
    if has_tb2_3p:
        tb2_3p = ft["tb2_30_3peer"]
        tb2_3p_pct = tb2_3p["pct"]
        tb2_3p_n = tb2_3p["passed"]
        tb2_d = tb2_3p_pct - tb2["pct"]
        a_groups.append(
            {
                "title": f"TB 2.0 (n={tb2['n']})",
                "lift_tag": f"{tb2_d:+.1f} pp",
                "bars": [
                    ("1× Single", tb2["pct"], f"{tb2['passed']}/{tb2['n']}", col_1x, False),
                    ("3× Team", tb2_3p_pct, f"{tb2_3p_n}/{tb2['n']}", col_3p, True),
                ],
            }
        )

    if len(a_groups) == 2:
        grp_centers = [[98.0, 168.0, 238.0], [362.0, 444.0]]
        bar_ws = [46.0, 50.0]
        div_xs = [298.0]
    else:
        grp_centers = [[76.0, 124.0, 172.0], [250.0, 306.0], [388.0, 444.0]]
        bar_ws = [34.0, 38.0, 38.0]
        div_xs = [208.0, 348.0]

    for dx in div_xs:
        svg.append(
            f'<line x1="{dx:.2f}" y1="{ay0 - 8:.2f}" x2="{dx:.2f}" y2="{ay1:.2f}" '
            f'stroke="{p["rule_strong"]}" stroke-width="1.0" stroke-dasharray="4 3" data-role="ref-line" />'
        )

    for g_idx, grp in enumerate(a_groups):
        xs = grp_centers[g_idx]
        bw = bar_ws[g_idx]
        g_mid = (xs[0] + xs[-1]) / 2.0
        # Lift summary cleanly positioned well above the 100% line and bar labels
        svg.append(
            svg_text(
                g_mid,
                138,
                grp["lift_tag"],
                fill=col_3p,
                size=10.5,
                weight=700,
                family="IBM Plex Mono",
                anchor="middle",
            )
        )
        for b_idx, (blbl, val, frac, col, is_hero) in enumerate(grp["bars"]):
            cx = xs[b_idx]
            y_top = asy(val)
            bh = max(2.0, ay1 - y_top)
            op = "0.94" if is_hero else "0.86"
            svg.append(
                f'<rect x="{cx - bw / 2.0:.2f}" y="{y_top:.2f}" width="{bw:.2f}" height="{bh:.2f}" '
                f'rx="2.0" fill="{col}" fill-opacity="{op}" />'
            )
            if is_hero:
                svg.append(
                    f'<rect x="{cx - bw / 2.0:.2f}" y="{y_top:.2f}" width="{bw:.2f}" height="3.0" '
                    f'rx="1.0" fill="{col}" />'
                )
            # Keep 96.7% cleanly ABOVE the 100% gridline (zero gridline break/strike!)
            val_y = (ay0 - 8.0) if (y_top - ay0) < 14.0 else (y_top - 8.0)
            svg.append(
                svg_text(
                    cx,
                    val_y,
                    f"{val:.1f}%",
                    fill=col if is_hero else p["ink_primary"],
                    size=11.4 if is_hero else 10.8,
                    weight=700 if is_hero else 400,
                    family="IBM Plex Mono",
                    anchor="middle",
                    halo_bg=p["ground"],
                )
            )
            svg.append(
                svg_text(
                    cx,
                    ay1 + 16.0,
                    frac,
                    fill=col if is_hero else p["ink_muted"],
                    size=10.2,
                    weight=700 if is_hero else 400,
                    family="IBM Plex Mono",
                    anchor="middle",
                )
            )
            svg.append(
                svg_text(
                    cx,
                    ay1 + 32.0,
                    blbl,
                    fill=col if is_hero else p["ink_secondary"],
                    size=10.4,
                    weight=700 if is_hero else 400,
                    anchor="middle",
                )
            )
        svg.append(
            svg_text(
                g_mid,
                ay1 + 51.0,
                grp["title"],
                fill=p["ink_primary"],
                size=11.5,
                weight=700,
                anchor="middle",
            )
        )

    # Anti-sycophancy & Compute Accounting Card (flat hairline surface, aligned to y=558)
    ledger_y = 426.0
    ledger_h = 132.0
    svg.append(
        f'<rect x="0" y="{ledger_y:.2f}" width="520" height="{ledger_h:.2f}" rx="3" '
        f'fill="{p["surface"]}" stroke="{p["grid"]}" stroke-width="1.1" data-box-id="teamwork-ledger" />'
    )
    svg.append(
        svg_text(
            14,
            ledger_y + 19,
            "PAIRED FLIP, RESCUE & COMPUTE ACCOUNTING (ZERO SYCOPHANCY COLLAPSE)",
            fill=p["ink_muted"],
            size=9.9,
            weight=700,
            tracking="0.03em",
            inside="teamwork-ledger",
        )
    )
    svg.append(
        f'<line x1="14" y1="{ledger_y + 28:.2f}" x2="506" y2="{ledger_y + 28:.2f}" stroke="{p["grid"]}" stroke-width="1.0" />'
    )
    svg.append(
        svg_mixed_text(
            14,
            ledger_y + 49,
            [
                ("AIME 2026: ", {"size": 10.0, "weight": 700, "family": "IBM Plex Mono", "fill": col_3p}),
                (
                    f"{aime_rescues} rescues · Per-peer (/90 slots) R→W={aime_rw} / W→R={aime_wr}",
                    {"size": 10.0, "family": "IBM Plex Mono", "fill": p["ink_primary"]},
                ),
            ],
            inside="teamwork-ledger",
        )
    )
    ac_e = lcb_ac["peer_teamwork_3x"]["by_difficulty"]["easy"]
    ac_m = lcb_ac["peer_teamwork_3x"]["by_difficulty"]["medium"]
    ac_h = lcb_ac["peer_teamwork_3x"]["by_difficulty"]["hard"]
    svg.append(
        svg_mixed_text(
            14,
            ledger_y + 72,
            [
                ("LCB AC60:  ", {"size": 10.0, "weight": 700, "family": "IBM Plex Mono", "fill": col_3p}),
                (
                    f"E {ac_e[0]}/{ac_e[1]} · M {ac_m[0]}/{ac_m[1]} · H {ac_h[0]}/{ac_h[1]} · {fmt_int(lcb_checks)} checks · {lcb_tok_m:.2f}× tok",
                    {"size": 10.0, "family": "IBM Plex Mono", "fill": p["ink_primary"]},
                ),
            ],
            inside="teamwork-ledger",
        )
    )
    svg.append(
        svg_text(
            14,
            ledger_y + 96,
            f"AIME Peer-0 norm = {aime_p0_norm_pct:.1f}% ({aime_p0_norm_n}/30, +{aime_d_norm:.1f} pp); LCB paired flips n10={lcb_mcn[1]} / n01={lcb_mcn[2]} (n.s.).",
            fill=p["ink_secondary"],
            size=10.3,
            inside="teamwork-ledger",
        )
    )
    svg.append(
        svg_text(
            14,
            ledger_y + 117,
            "Protocol: Blind Round 1 (3 lenses) → Anonymized Round 2 → Sandbox Round 3 arbiter.",
            fill=p["ink_secondary"],
            size=10.3,
            inside="teamwork-ledger",
        )
    )

    # Vertical panel separator
    svg.append(f'<line x1="536" y1="6" x2="536" y2="558" stroke="{p["grid"]}" stroke-width="1.2" />')

    # =======================================================================
    # PANEL B (Right, x = 552 .. 1112): Matched 2026 Suites vs. Grounded Peers
    # =======================================================================
    svg.append(
        svg_text(
            552,
            14,
            "Matched 2026 suites vs. frontier & open-weight peers (%)",
            fill=p["ink_primary"],
            size=14.6,
            weight=700,
            tracking="-0.01em",
            role="panel-title",
        )
    )
    svg.append(
        svg_mixed_text(
            552,
            34,
            [
                ("● ", {"size": 11.2, "fill": col_3p}),
                ("3× Team*", {"size": 11.0, "weight": 700, "fill": col_3p}),
                ("◆ ", {"size": 11.0, "fill": col_1x, "dx": "14"}),
                ("1× Qwen4-35B", {"size": 11.0, "weight": 700, "fill": col_1x}),
                ("■ ", {"size": 10.8, "fill": col_cloud, "dx": "14"}),
                ("2026 Cloud", {"size": 11.0, "fill": p["ink_secondary"]}),
                ("▲ ", {"size": 10.8, "fill": col_open, "dx": "14"}),
                ("2026 Open", {"size": 11.0, "fill": p["ink_secondary"]}),
            ],
        )
    )

    def _ref_rows(key: str) -> list[tuple[str, float, str]]:
        out: list[tuple[str, float, str]] = []
        for entry in refs.get(key, []):
            kind = "cloud" if entry["tier"] == "frontier_cloud" else "open"
            out.append((entry["model"], float(entry["score_pct"]), kind))
        return out

    b_groups: list[dict[str, Any]] = [
        {
            "header": f"AIME 2026 (n={aime['n']} · MATHARENA)",
            "rows": sorted(
                _ref_rows("aime_2026")
                + [
                    ("Qwen4-35B (3× Team*)", aime_3p, "local_3p"),
                    ("Qwen4-35B (1× Single)", aime_1x, "local_1x"),
                ],
                key=lambda r: r[1],
                reverse=True,
            ),
        },
        {
            "header": f"TAU2-BENCH MACRO (LOCAL† = SELF-HOSTED SIM · 20×2/DOM · {tau_cache:.1f}% KV)",
            "rows": sorted(
                _ref_rows("tau2_bench")
                + [
                    ("Qwen4-35B (1× macro†)", tau_macro, "local_1x"),
                ],
                key=lambda r: r[1],
                reverse=True,
            ),
        },
        {
            "header": f"TERMINAL-BENCH 2.0 (LOCAL n={tb2['n']} [CI {tb2_ci_lo:.0f}–{tb2_ci_hi:.0f}%] VS. n=89 · 1.0× LIMIT)",
            "rows": sorted(
                _ref_rows("terminal_bench_2_0")
                + [
                    ("Qwen4-35B (1× n=30‡)", tb2["pct"], "local_1x"),
                ]
                + (
                    [("Qwen4-35B (3× Team*)", float(ft["tb2_30_3peer"]["pct"]), "local_3p")]
                    if has_tb2_3p
                    else []
                ),
                key=lambda r: r[1],
                reverse=True,
            ),
        },
        {
            "header": f"LIVECODEBENCH v6 FULL (LOCAL = test6 n={lcb_full_n}§ · 9,848-TOK CAP)",
            "rows": sorted(
                _ref_rows("livecodebench_v6")
                + [
                    ("Qwen4-35B (1× test6§)", lcb_full_pct, "local_1x"),
                ],
                key=lambda r: r[1],
                reverse=True,
            ),
        },
    ]
    if has_swe:
        swe = ft["swebench_verified_50"]
        b_groups.append(
            {
                "header": f"SWE-BENCH VERIFIED (n={swe.get('n', 50)})",
                "rows": sorted(
                    _ref_rows("swebench_verified")
                    + [("Qwen4-35B (1× Single)", float(swe["pct"]), "local_1x")],
                    key=lambda r: r[1],
                    reverse=True,
                ),
            }
        )

    rx0, rx1 = 758.0, 1044.0

    def rsx(pct: float) -> float:
        return rx0 + (pct / 100.0) * (rx1 - rx0)

    row_step = 18.2
    cur_y = 54.0
    group_layouts: list[dict[str, Any]] = []
    for gi, grp in enumerate(b_groups):
        if gi > 0:
            div_y = cur_y + 1.5
            cur_y += 15.0
        else:
            div_y = None
        hdr_y = cur_y
        first_row_y = hdr_y + 15.5
        row_ys = [first_row_y + r_i * row_step for r_i in range(len(grp["rows"]))]
        last_row_y = row_ys[-1]
        group_layouts.append(
            {
                "div_y": div_y,
                "hdr_y": hdr_y,
                "row_ys": row_ys,
                "band_top": first_row_y - 8.5,
                "band_bot": last_row_y + 9.0,
                "group": grp,
            }
        )
        cur_y = last_row_y + 12.0

    y_axis_r = group_layouts[-1]["band_bot"] + 3.0

    # Segmented vertical gridlines per group (zero lines slicing micro-headers)
    for tv in (0, 25, 50, 75, 100):
        xx = rsx(tv)
        sc = p["rule_strong"] if tv == 0 else p["grid"]
        sw = 1.3 if tv == 0 else 1.0
        for gl in group_layouts:
            b_bot = y_axis_r if gl is group_layouts[-1] else gl["band_bot"]
            svg.append(f'<line x1="{xx:.2f}" y1="{gl["band_top"]:.2f}" x2="{xx:.2f}" y2="{b_bot:.2f}" stroke="{sc}" stroke-width="{sw}" />')
        svg.append(
            svg_text(
                xx,
                y_axis_r + 15.0,
                f"{tv}%",
                fill=p["ink_muted"],
                size=10.6,
                family="IBM Plex Mono",
                anchor="middle",
            )
        )
    svg.append(f'<line x1="{rx0:.2f}" y1="{y_axis_r:.2f}" x2="{rx1:.2f}" y2="{y_axis_r:.2f}" stroke="{p["rule_strong"]}" stroke-width="1.3" />')
    svg.append(
        svg_text(
            (rx0 + rx1) / 2.0,
            y_axis_r + 31.0,
            "Matched-version pass rate (% solved, zero-origin; TB 2.0 excludes TB 2.1 & 4.1)",
            fill=p["ink_secondary"],
            size=10.5,
            anchor="middle",
        )
    )

    kind_style = {
        "local_3p": (col_3p, "circle", True),
        "local_1x": (col_1x, "diamond", True),
        "cloud": (col_cloud, "square", False),
        "open": (col_open, "triangle", False),
    }

    for gl in group_layouts:
        if gl["div_y"] is not None:
            svg.append(
                f'<line x1="552" y1="{gl["div_y"]:.2f}" x2="1112" y2="{gl["div_y"]:.2f}" '
                f'stroke="{p["rule_strong"]}" stroke-width="1.0" stroke-dasharray="4 3" data-role="ref-line" />'
            )
        svg.append(
            svg_text(
                552,
                gl["hdr_y"],
                gl["group"]["header"],
                fill=p["ink_muted"],
                size=9.9,
                weight=700,
                tracking="0.025em",
            )
        )
        for (lbl, pct, kind), cy in zip(gl["group"]["rows"], gl["row_ys"]):
            col, shp, is_local = kind_style[kind]
            if is_local:
                band_fill = hero_band_3p if kind == "local_3p" else hero_band_1x
                svg.append(
                    f'<rect x="548" y="{cy - 8.8:.2f}" width="564" height="17.6" rx="2" fill="{band_fill}" />'
                )
            svg.append(
                svg_text(
                    552,
                    cy,
                    lbl,
                    fill=col if is_local else p["ink_primary"],
                    size=10.9 if is_local else 10.6,
                    weight=700 if is_local else 400,
                    baseline="central",
                )
            )
            x_tip = rsx(pct)
            bar_h = 7.4 if is_local else 5.2
            bar_op = 0.92 if is_local else (0.78 if kind == "cloud" else 0.82)
            svg.append(
                f'<rect x="{rx0:.2f}" y="{cy - bar_h / 2.0:.2f}" width="{max(2.0, x_tip - rx0):.2f}" '
                f'height="{bar_h:.2f}" rx="1.4" fill="{col}" fill-opacity="{bar_op:.2f}" />'
            )
            if shp == "circle":
                svg.append(marker_circle(x_tip, cy, 4.3, col, p["ground"], 1.3))
            elif shp == "diamond":
                svg.append(marker_diamond(x_tip, cy, 4.5, col, p["ground"], 1.2))
            elif shp == "square":
                svg.append(marker_square(x_tip, cy, 6.8, col, p["ground"], 1.1))
            else:
                svg.append(marker_triangle(x_tip, cy, 4.5, col, p["ground"], 1.1))
            svg.append(
                svg_text(
                    rx1 + 10.0,
                    cy,
                    f"{pct:.1f}%",
                    fill=col if is_local else p["ink_secondary"],
                    size=10.7 if is_local else 10.3,
                    weight=700 if is_local else 400,
                    family="IBM Plex Mono",
                    baseline="central",
                )
            )

    # Bottom Right Honesty Strip aligned flush with Left Panel bottom (y = 558.0)
    note_y = y_axis_r + 41.0
    note_h = max(62.0, 558.0 - note_y) if not has_swe else 64.0
    svg.append(
        f'<rect x="552" y="{note_y:.2f}" width="560" height="{note_h:.2f}" rx="3" '
        f'fill="{p["surface"]}" stroke="{p["grid"]}" stroke-width="1.1" data-box-id="right-honesty" />'
    )
    svg.append(
        svg_text(
            564,
            note_y + 18,
            f"TB 2.0 (1.0× limit): {tb2['non_timeout_passed']}/{tb2['non_timeout_total']} non-timeout; {tb2['timeout_passed']}/{tb2['timeout_errors']} timed-out ({tb2['cache_hit_pct']:.1f}% KV hit; Dec 21 2400s cap = 63.3–73.3%).",
            fill=p["ink_primary"],
            size=10.1,
            weight=700,
            inside="right-honesty",
        )
    )
    svg.append(
        svg_text(
            564,
            note_y + 37,
            f"LCB v6 test6: {lcb_cap['capped'][1]}/{lcb_full_n} hit 9,848-tok cap ({lcb_cap['capped_pct']:.1f}% capped vs. {lcb_cap['uncapped_pct']:.1f}% uncapped); τ² Tel {tau_tel:.0f}/Ret {tau_ret:.0f}/Air {tau_air:.0f}%.",
            fill=p["ink_secondary"],
            size=10.1,
            inside="right-honesty",
        )
    )
    svg.append(
        svg_text(
            564,
            note_y + 55,
            f"Also verified (1×): LoCoDiff 8K cap {loco['pct']:.1f}% ({loco['passed']}/{loco['n']}, ~33K ctx, 0 err); Aider 0-shot omitted.",
            fill=p["ink_secondary"],
            size=10.1,
            inside="right-honesty",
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


# ---------------------------------------------------------------------------
# Pre-Snapshot DOM & Privacy Verifier
# ---------------------------------------------------------------------------
def load_privacy_denylist() -> list[str]:
    p = Path.home() / ".config" / "privacy-guard" / "denylist.txt"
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
    document.fonts.check('700 24px "Instrument Sans"') &&
    document.fonts.check('400 14px "Instrument Sans"') &&
    document.fonts.check('700 14px "IBM Plex Mono"') &&
    document.fonts.check('400 12px "IBM Plex Mono"')
  );

  const canvas = document.getElementById('canvas');
  const cRect = canvas.getBoundingClientRect();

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
  // Use 2.5px clearance horizontally/vertically: overlap if boxes expanded by 1.25px intersect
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

  // Edge clip check for all SVG text, schematic inner-box containment & HTML footer
  const clips = [];
  const tol = 0.75;
  for (const t of texts) {
    if (t.left < cRect.left - tol || t.right > cRect.right + tol || t.top < cRect.top - tol || t.bottom > cRect.bottom + tol) {
      clips.push({ text: t.text, rect: [t.left, t.top, t.right, t.bottom], canvas: [cRect.left, cRect.top, cRect.right, cRect.bottom] });
    }
  }
  // Verify every <text data-inside="boxId"> fits cleanly inside its owning <rect data-box-id="boxId">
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
      clips.push({ text: (el.textContent || '').trim(), box: bid, tr: [tr.left, tr.right], br: [br.left, br.right] });
    }
  });
  const footerEl = document.querySelector('.footer');
  if (footerEl) {
    const fr = footerEl.getBoundingClientRect();
    if (fr.bottom > cRect.bottom + 1.0) {
      clips.push({ text: 'FOOTER_BOTTOM_OVERFLOW', bottom: fr.bottom, canvasBottom: cRect.bottom });
    }
  }

  // Extract scoped text for privacy & banned-copy auditing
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
    # Check git-SHA-like 8+ hex tokens that contain both digits and hex letters (avoid plain English words)
    for m in re.finditer(r"\b([0-9a-f]{8,40})\b", full_text):
        tok = m.group(1)
        if any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok):
            hits.append(f"raw_sha_like:{tok}")
    low_full = full_text.lower()
    for term in denylist:
        if len(term) >= 3 and term.lower() in low_full:
            hits.append("denylist_hit")
            break
    return hits


def verify_png_pixels(png_path: Path, expected_w: int, expected_h: int, ground_hex: str) -> dict[str, Any]:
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
    return {
        "width": w,
        "height": h,
        "mode": mode,
        "dim_ok": (w == expected_w and h == expected_h),
        "opaque_ok": opaque_ok,
        "ground_ok": ground_ok,
    }


# ---------------------------------------------------------------------------
# Main Render Pipeline
# ---------------------------------------------------------------------------
def build_specs(*, include_fig10: bool = False, include_fig12: bool = False) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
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
        {"slug": "fig7", "filename": "fig7_qwen4_vs_qwen38_head_to_head_dark.png", "theme": "dark", "fn": render_fig7},
        {"slug": "fig7", "filename": "fig7_qwen4_vs_qwen38_head_to_head_light.png", "theme": "light", "fn": render_fig7},
        {"slug": "fig8", "filename": "fig8_engine_pipeline_architecture_dark.png", "theme": "dark", "fn": render_fig8},
        {"slug": "fig8", "filename": "fig8_engine_pipeline_architecture_light.png", "theme": "light", "fn": render_fig8},
        {"slug": "fig9", "filename": "fig9_local_vs_2026_western_frontier_dark.png", "theme": "dark", "fn": render_fig9},
        {"slug": "fig9", "filename": "fig9_local_vs_2026_western_frontier_light.png", "theme": "light", "fn": render_fig9},
    ]
    if include_fig10:
        specs.extend(
            [
                {"slug": "fig10", "filename": "fig10_community_gpu_scaling_dark.png", "theme": "dark", "fn": render_fig10},
                {"slug": "fig10", "filename": "fig10_community_gpu_scaling_light.png", "theme": "light", "fn": render_fig10},
            ]
        )
    specs.extend(
        [
            {"slug": "fig11", "filename": "fig11_tokens_to_answer_pareto_dark.png", "theme": "dark", "fn": render_fig11},
            {"slug": "fig11", "filename": "fig11_tokens_to_answer_pareto_light.png", "theme": "light", "fn": render_fig11},
        ]
    )
    if include_fig12:
        specs.extend(
            [
                {"slug": "fig12", "filename": "fig12_frontier_teamwork_scaling_dark.png", "theme": "dark", "fn": render_fig12},
                {"slug": "fig12", "filename": "fig12_frontier_teamwork_scaling_light.png", "theme": "light", "fn": render_fig12},
            ]
        )
    return specs


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Strata-AGX v3 Silicon Monograph showcase.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PNGs & manifest.")
    parser.add_argument("--only", type=str, default="", help="Optional comma-separated slugs (e.g. social,fig1,fig5,fig10,fig11,fig12).")
    parser.add_argument(
        "--community-scaling-json",
        type=Path,
        default=None,
        help="Optional path to community_scaling_summary.json for Figure 10 (defaults to docs/results/2026-12-22/community_scaling_summary.json when present).",
    )
    parser.add_argument(
        "--frontier-teamwork-json",
        type=Path,
        default=None,
        help="Optional path to frontier_teamwork_summary.json for Figure 12 (defaults to docs/results/2026-12-22/frontier_teamwork_summary.json when present).",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    only_set = {s.strip() for s in args.only.split(",") if s.strip()}

    font_css = build_font_css()
    data = load_all_data(
        community_scaling_path=args.community_scaling_json,
        frontier_teamwork_path=args.frontier_teamwork_json,
    )
    denylist = load_privacy_denylist()
    has_fig10_data = "community_scaling" in data
    has_fig12_data = "frontier_teamwork" in data
    specs = build_specs(
        include_fig10=has_fig10_data or ("fig10" in only_set),
        include_fig12=has_fig12_data or ("fig12" in only_set),
    )
    if only_set:
        specs = [s for s in specs if s["slug"] in only_set]

    manifest_items: list[dict[str, Any]] = []
    failures: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        contexts: dict[int, Any] = {}
        pages: dict[int, Any] = {}

        try:
            for item in specs:
                theme = item["theme"]
                if item["fn"] == "social":
                    html_doc, css_w, css_h, dsf = render_social_preview(font_css, data)
                else:
                    html_doc, css_w, css_h, dsf = item["fn"](font_css, theme, data)

                if dsf not in contexts:
                    ctx = browser.new_context(
                        viewport={"width": css_w, "height": css_h},
                        device_scale_factor=dsf,
                    )
                    contexts[dsf] = ctx
                    pages[dsf] = ctx.new_page()

                page = pages[dsf]
                page.set_viewport_size({"width": css_w, "height": css_h})
                page.set_content(html_doc, wait_until="load")
                page.evaluate("() => document.fonts.ready")

                dom = page.evaluate(DOM_VERIFY_JS)
                policy_hits = check_text_policy(dom["headlineText"], dom["fullText"], denylist)

                out_png = out_dir / item["filename"]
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
                )

                status = "PASS" if ok else "FAIL"
                print(
                    f"[{status}] {item['filename']:50s} {pix['width']}x{pix['height']} "
                    f"fonts={dom['fontsOk']} overlaps={len(dom['overlaps'])} clips={len(dom['clips'])} "
                    f"policy={len(policy_hits)}"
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
                    if not (pix["dim_ok"] and pix["opaque_ok"] and pix["ground_ok"]):
                        print(f"       PIXEL CHECK FAILED: {pix}")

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
                        "fonts_verified": dom["fontsOk"],
                        "svg_text_count": dom["textCount"],
                        "overlap_count": len(dom["overlaps"]),
                        "clip_count": len(dom["clips"]),
                        "pattern_count": dom["patternCount"],
                        "dashed_data_curve_count": len(dom["dashedDataCurves"]),
                        "policy_hit_count": len(policy_hits),
                        "opaque_ground_verified": pix["opaque_ok"] and pix["ground_ok"],
                    }
                )
        finally:
            for ctx in contexts.values():
                ctx.close()
            browser.close()

    manifest_sources = list(SOURCE_FILES.values())
    if has_fig10_data and args.community_scaling_json is None:
        manifest_sources.append(OPTIONAL_COMMUNITY_SCALING_REL)
    if has_fig12_data and args.frontier_teamwork_json is None:
        manifest_sources.append(OPTIONAL_FRONTIER_TEAMWORK_REL)
    manifest = {
        "schema_version": "strata-agx-showcase-manifest/v3",
        "design_system": "Silicon Monograph",
        "fonts": ["Instrument Sans (SIL OFL 1.1)", "IBM Plex Mono (SIL OFL 1.1)"],
        "palettes": PALETTES,
        "sources": manifest_sources,
        "asset_count": len(manifest_items),
        "all_verified": len(failures) == 0,
        "assets": manifest_items,
    }
    manifest_path = out_dir / "showcase_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {len(manifest_items)} assets + manifest to {out_dir.name} (failures={len(failures)})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
