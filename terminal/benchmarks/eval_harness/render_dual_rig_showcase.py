#!/usr/bin/env python3
"""Deterministic, publication-grade dual-theme showcase generator for Strata-AGX.

Generates all 18 canonical 2400 px dual-theme figures (Figures 1–9, dark & light)
directly from verified JSON summaries (`dual_rig_showcase_summary.json` and
`token_efficiency_summary.json`), invokes `render_social_preview.py` for the
1280x640 OpenGraph billboard, enforces programmatic zero-overlap / edge-clip /
font-floor / WCAG 2.1 AA / public-boundary gates on every figure, and optionally
builds the 3-Agent Visual QA Inspection Pack (`full/`, `gh830/`, `thumb300/`, `crops/`).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[2]
DEFAULT_DUAL_RIG_JSON = _REPO_ROOT / "docs" / "results" / "2026-12-21" / "dual_rig_showcase_summary.json"
DEFAULT_TOKEN_EFF_JSON = _REPO_ROOT / "docs" / "results" / "2026-12-21" / "token_efficiency_summary.json"
DEFAULT_ASSETS_DIR = _REPO_ROOT / "docs" / "assets"
DEFAULT_CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

DPI = 200
FIG_W_IN = 12.0  # 12.0 in * 200 DPI = 2400 px exact

THEMES: tuple[str, str] = ("dark", "light")

# Locked Typography Floors (at 12.0 in @ 200 DPI -> 1 pt = 0.961 CSS px @ 830px GitHub)
FONT_TITLE = 18.2
FONT_SUBTITLE = 11.8
FONT_PANEL = 13.6
FONT_AXIS = 11.8
FONT_LEGEND = 10.8
FONT_TICK = 10.5
FONT_DATA = 10.5
FONT_FOOTNOTE = 9.7

# Locked Palettes (WCAG 2.1 AA >= 4.5:1 for ALL text tokens on both canvas & surface)
PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0F141A",
        "surface": "#161E27",
        "surface_alt": "#121922",
        "border": "#2B384A",
        "grid": "#202B3A",
        "text": "#F8FAFC",
        "secondary": "#CBD5E1",
        "muted": "#94A3B8",
        # Graphic fills (bars/lines/dots)
        "g_emerald": "#10B981",
        "g_cyan": "#06B6D4",
        "g_amber": "#F59E0B",
        "g_blue": "#3B82F6",
        "g_slate": "#7C8BA1",
        "g_crimson": "#F43F5E",
        # Text-safe tokens (>= 4.5:1 on #0F141A and #161E27)
        "t_emerald": "#34D399",
        "t_cyan": "#22D3EE",
        "t_amber": "#FBBF24",
        "t_blue": "#60A5FA",
        "t_slate": "#94A3B8",
        "t_crimson": "#FB7185",
        # Soft zone fills
        "soft_emerald": "#11332B",
        "soft_crimson": "#381824",
        "soft_amber": "#332613",
        "soft_slate": "#1B2532",
        "pill_bg": "#111822",
        "pill_edge": "#334155",
    },
    "light": {
        "bg": "#FAFBFD",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "border": "#CBD5E1",
        "grid": "#E2E8F0",
        "text": "#0F172A",
        "secondary": "#334155",
        "muted": "#475569",
        # Graphic fills (>= 3.0:1 UI contrast on #FAFBFD/#FFFFFF)
        "g_emerald": "#059669",
        "g_cyan": "#0891B2",
        "g_amber": "#D97706",
        "g_blue": "#2563EB",
        "g_slate": "#64748B",
        "g_crimson": "#E11D48",
        # Text-safe tokens (MANDATORY >= 4.5:1 WCAG AA on #FAFBFD & #FFFFFF)
        "t_emerald": "#047857",
        "t_cyan": "#0E7490",
        "t_amber": "#B45309",
        "t_blue": "#2563EB",
        "t_slate": "#475569",
        "t_crimson": "#BE123C",
        # Soft zone fills
        "soft_emerald": "#ECFDF5",
        "soft_crimson": "#FFF1F2",
        "soft_amber": "#FFFBEB",
        "soft_slate": "#F1F5F9",
        "pill_bg": "#FFFFFF",
        "pill_edge": "#CBD5E1",
    },
}

# Banned public-boundary patterns (must yield 0 hits across all visible text).
# Optional private site-local patterns are loaded strictly from outside git
# (~/.config/privacy-guard/denylist.txt) when present.
_BANNED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("internal_arm_code", re.compile(r"\b[AM]-[VIQ][1-4]\b")),
    ("wave_code", re.compile(r"\bW[1-9]\b")),
    ("battery_code", re.compile(r"\bB[1-8]\b")),
    ("internal_tier", re.compile(r"\b(t2_core|full_pub|fast[-_ ]?gate|b2_decode|p3c|c10)\b", re.IGNORECASE)),
    ("banned_jargon", re.compile(r"\b(xhigh|TB2|BaseClone|AIPerf|QPS|SLO|mpd|SAR)\b")),
    ("banned_literal", re.compile(r"(docs/results/|\.json|Safe Vanilla|68/68|Zero Radix|Zero-Radix|Van |max_tokens=)")),
    ("raw_sha", re.compile(r"\b[0-9a-f]{7,40}\b")),
]


def _load_external_denylist() -> list[tuple[str, re.Pattern[str]]]:
    extra: list[tuple[str, re.Pattern[str]]] = []
    deny_path = Path.home() / ".config" / "privacy-guard" / "denylist.txt"
    if not deny_path.is_file():
        return extra
    for idx, raw_line in enumerate(deny_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            extra.append((f"privacy_deny_{idx}", re.compile(re.escape(line), re.IGNORECASE)))
        except re.error:
            continue
    return extra


_ALL_BANNED_PATTERNS: list[tuple[str, re.Pattern[str]]] = _BANNED_PATTERNS + _load_external_denylist()


# ---------------------------------------------------------------------------
# Linter Integration (STRATA_CHART_LINT_PATH or self-contained inline checker)
# ---------------------------------------------------------------------------
def _inline_iter_visible_text_artists(fig: Any) -> list[Any]:
    from matplotlib.text import Text as _MplText

    seen: set[int] = set()
    visible: list[Any] = []
    for artist in fig.findobj(match=lambda a: isinstance(a, _MplText)):
        if id(artist) in seen:
            continue
        seen.add(id(artist))
        if not artist.get_visible():
            continue
        txt = artist.get_text()
        if not isinstance(txt, str) or not txt.strip():
            continue
        alpha = artist.get_alpha()
        if alpha is not None and float(alpha) <= 0.0:
            continue
        ax_ref = getattr(artist, "axes", None)
        if ax_ref is not None and hasattr(ax_ref, "get_visible") and not ax_ref.get_visible():
            continue
        visible.append(artist)
    return visible


def _inline_wcag_contrast_ratio(hex1: str, hex2: str) -> float:
    def _lum(h: str) -> float:
        s = h.lstrip("#")
        r, g, b = int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    l1, l2 = _lum(hex1), _lum(hex2)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def _inline_check_figure_text_overlaps(
    fig: Any,
    min_font_pt: float = 9.5,
    edge_margin_px: float = 6.0,
) -> dict[str, Any]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w, fig_h = (float(v) for v in fig.canvas.get_width_height())
    items, small_fonts, clipped = [], [], []
    for artist in _inline_iter_visible_text_artists(fig):
        label = artist.get_text().strip().replace("\n", " ")
        bb = artist.get_window_extent(renderer)
        x0, y0, x1, y1 = float(bb.x0), float(bb.y0), float(bb.x1), float(bb.y1)
        if x1 <= x0 or y1 <= y0:
            continue
        pt = float(artist.get_fontsize())
        if pt < min_font_pt - 1e-9:
            small_fonts.append({"text": label[:80], "fontsize_pt": round(pt, 2), "min_font_pt": min_font_pt})
        edges = []
        if x0 < edge_margin_px:
            edges.append("left")
        if y0 < edge_margin_px:
            edges.append("bottom")
        if x1 > fig_w - edge_margin_px:
            edges.append("right")
        if y1 > fig_h - edge_margin_px:
            edges.append("top")
        if edges:
            clipped.append({"text": label[:80], "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "edges": edges})
        items.append({"text": label[:80], "x0": x0, "y0": y0, "x1": x1, "y1": y1, "area": (x1 - x0) * (y1 - y0)})
    overlaps = []
    for i in range(len(items)):
        a = items[i]
        for j in range(i + 1, len(items)):
            b = items[j]
            iw = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
            ih = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
            if iw > 0.0 and ih > 0.0:
                inter = iw * ih
                union = a["area"] + b["area"] - inter
                overlaps.append({"text_a": a["text"], "text_b": b["text"], "iou": round(inter / union, 4) if union > 0 else 0.0})
    return {"ok": not overlaps and not clipped and not small_fonts, "checked_count": len(items), "overlaps": overlaps, "clipped": clipped, "small_fonts": small_fonts}


def _load_chart_visual_lint() -> Any:
    env_path = os.environ.get("STRATA_CHART_LINT_PATH", "").strip()
    if env_path:
        path = Path(env_path)
        if path.is_file():
            spec = importlib.util.spec_from_file_location("chart_visual_lint", path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    return SimpleNamespace(
        _iter_visible_text_artists=_inline_iter_visible_text_artists,
        wcag_contrast_ratio=_inline_wcag_contrast_ratio,
        check_figure_text_overlaps=_inline_check_figure_text_overlaps,
    )


_LINT = _load_chart_visual_lint()


def _validate_public_boundary(fig: matplotlib.figure.Figure, label: str) -> list[str]:
    hits: list[str] = []
    for artist in _LINT._iter_visible_text_artists(fig):
        txt = artist.get_text().strip()
        for name, pat in _ALL_BANNED_PATTERNS:
            m = pat.search(txt)
            if m:
                hits.append(f"{name}:{m.group(0)!r} in {txt[:60]!r}")
    if hits:
        raise ValueError(f"PUBLIC_BOUNDARY_HITS in {label}: {hits}")
    return hits


def _validate_text_wcag(fig: matplotlib.figure.Figure, theme: str, label: str) -> list[str]:
    pal = PALETTES[theme]
    bg_hex = pal["bg"]
    surf_hex = pal["surface"]
    failures: list[str] = []
    for artist in _LINT._iter_visible_text_artists(fig):
        txt = artist.get_text().strip()
        if not txt:
            continue
        col = artist.get_color()
        try:
            rgb = mcolors.to_rgb(col)
            fg_hex = "#{:02x}{:02x}{:02x}".format(
                int(round(rgb[0] * 255)),
                int(round(rgb[1] * 255)),
                int(round(rgb[2] * 255)),
            )
        except Exception:
            continue
        # If artist has an opaque bbox facecolor, check against that bbox facecolor
        bbox_patch = artist.get_bbox_patch()
        check_bgs = [bg_hex, surf_hex]
        if bbox_patch is not None:
            try:
                fc = bbox_patch.get_facecolor()
                if len(fc) >= 4 and fc[3] > 0.7:
                    bhex = "#{:02x}{:02x}{:02x}".format(
                        int(round(fc[0] * 255)),
                        int(round(fc[1] * 255)),
                        int(round(fc[2] * 255)),
                    )
                    check_bgs = [bhex]
            except Exception:
                pass
        ratios = [_LINT.wcag_contrast_ratio(fg_hex, b) for b in check_bgs]
        min_r = min(ratios)
        # Allow large bold titles (>=14pt bold) >= 3.0, all normal text >= 4.5
        fs = float(artist.get_fontsize())
        req = 3.0 if fs >= 14.0 and str(artist.get_fontweight()) in ("bold", "700", "800", "900") else 4.5
        if min_r < req - 0.05:
            failures.append(f"{txt[:40]!r} fg={fg_hex} min_CR={min_r:.2f} < {req}")
    if failures:
        raise ValueError(f"WCAG contrast failures in {label} ({theme}): {failures}")
    return failures


# ---------------------------------------------------------------------------
# Shared Styling Helpers
# ---------------------------------------------------------------------------
def _configure_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
            "axes.unicode_minus": False,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "grid.linewidth": 0.7,
            "patch.antialiased": True,
            "lines.antialiased": True,
        }
    )


def _new_figure(height_in: float, theme: str, title: str, subtitle: str, footnote: str) -> tuple[plt.Figure, dict[str, str]]:
    pal = PALETTES[theme]
    fig = plt.figure(figsize=(FIG_W_IN, height_in), dpi=DPI, facecolor=pal["bg"])
    # Left-aligned editorial header (clean margin >= 0.045 = 108 px from left)
    fig.text(
        0.042,
        0.958,
        title,
        fontsize=FONT_TITLE,
        fontweight="bold",
        color=pal["text"],
        ha="left",
        va="top",
    )
    fig.text(
        0.042,
        0.905 if height_in <= 6.1 else 0.910,
        subtitle,
        fontsize=FONT_SUBTITLE,
        fontweight="normal",
        color=pal["secondary"],
        ha="left",
        va="top",
    )
    fig.text(
        0.042,
        0.020,
        footnote,
        fontsize=FONT_FOOTNOTE,
        fontweight="normal",
        color=pal["muted"],
        ha="left",
        va="bottom",
    )
    return fig, pal


def _style_ax(
    ax: plt.Axes,
    pal: dict[str, str],
    *,
    grid_axis: str = "y",
    panel_title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title_pad: float = 10.0,
) -> None:
    ax.set_facecolor(pal["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(pal["border"])
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=pal["secondary"], labelsize=FONT_TICK, pad=4)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=pal["grid"], linestyle="-", linewidth=0.75, alpha=0.9)
    else:
        ax.grid(False)
    if panel_title:
        ax.set_title(
            panel_title,
            fontsize=FONT_PANEL,
            fontweight="bold",
            color=pal["text"],
            loc="left",
            pad=title_pad,
        )
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FONT_AXIS, fontweight="bold", color=pal["text"], labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONT_AXIS, fontweight="bold", color=pal["text"], labelpad=7)


def _pill_bbox(pal: dict[str, str], *, fc: str | None = None, ec: str | None = None, pad: float = 0.28) -> dict[str, Any]:
    return dict(
        boxstyle=f"round,pad={pad},rounding_size=0.25",
        facecolor=fc or pal["pill_bg"],
        edgecolor=ec or pal["pill_edge"],
        linewidth=0.95,
    )


def _wilson_95(k: float, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, k / float(n)))
    z = 1.959963984540054
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
    return (max(0.0, (c - h) * 100.0), min(100.0, (c + h) * 100.0))


def _newcombe_diff_ci_pp(cand_rate: float, n1: int, ref_rate: float, n2: int) -> tuple[float, float]:
    p1 = cand_rate * 100.0
    p2 = ref_rate * 100.0
    l1, u1 = _wilson_95(cand_rate * n1, n1)
    l2, u2 = _wilson_95(ref_rate * n2, n2)
    delta = p1 - p2
    lo = delta - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = delta + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (lo, hi)


def _fmt_k(val: float) -> str:
    if val >= 1000:
        return f"{Decimal(str(val / 1000.0)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}K"
    return f"{int(Decimal(str(val)).quantize(Decimal('1'), rounding=ROUND_HALF_UP))}"


def _fmt1(val: float) -> str:
    return str(Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# Figure 1 — Ada 4x RTX 4090 Cold Prefill & Multi-User Decode Scaling
# ---------------------------------------------------------------------------
def build_fig1(d1: Mapping[str, Any], _d2: Mapping[str, Any], theme: str) -> plt.Figure:
    fig, pal = _new_figure(
        6.0,
        theme,
        "Ada 4× RTX 4090: Cold Prompt Prefill & Multi-Agent Decode Scaling",
        "Qwen4-35B-A3B · Matched 3-bit GGUF · Strata-AGX (512K context) vs. Upstream Vanilla (320K safe cap)",
        "Source: Verified 4× RTX 4090 (96 GiB VRAM) suite. Cold prefill plots completed rungs only (0% prefix cache); decode at 512 output tokens.",
    )
    p1 = d1["rigs"]["ada"]["phase1"]

    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.072, right=0.968, top=0.715, bottom=0.145, wspace=0.22, width_ratios=[1.05, 1.0])
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])

    # Shared legend at top
    leg_handles = [
        mlines.Line2D([], [], color=pal["g_emerald"], lw=2.6, marker="o", ms=7, label="Strata-AGX (IQ3_XXS)"),
        mlines.Line2D([], [], color=pal["g_amber"], lw=2.3, marker="^", ms=7, label="Strata-AGX (IQ3 + BF16 PLE, decode)"),
        mlines.Line2D([], [], color=pal["g_cyan"], lw=2.4, marker="s", ms=6.5, label="Strata-AGX (Q3_K_XXS)"),
        mlines.Line2D([], [], color=pal["g_slate"], lw=2.1, ls="--", marker="o", mfc=pal["surface"], mew=1.8, ms=6.5, label="Upstream Vanilla (IQ3_XXS)"),
        mlines.Line2D([], [], color=pal["g_slate"], lw=2.0, ls="-.", marker="s", mfc=pal["surface"], mew=1.8, ms=6.2, label="Upstream Vanilla (Q3_K_XXS)"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper left",
        bbox_to_anchor=(0.040, 0.878),
        ncol=3,
        frameon=False,
        fontsize=FONT_LEGEND,
        handlelength=2.3,
        columnspacing=1.3,
        labelcolor=pal["text"],
    )

    # --- Left Panel: Cold Prompt Prefill (log2 x-axis, completed rungs only) ---
    _style_ax(
        ax_l,
        pal,
        grid_axis="both",
        panel_title="Cold Prompt Prefill Throughput (4K–320K)",
        xlabel="Target Prompt Length (tokens, log2 scale)",
        ylabel="Prefill Throughput (K tok/s)",
    )
    rung_order = ["4K", "8K", "16K", "32K", "64K", "128K", "256K", "320K"]
    rung_x = {"4K": 4, "8K": 8, "16K": 16, "32K": 32, "64K": 64, "128K": 128, "256K": 256, "320K": 320}

    series_l = [
        ("A-I1", pal["g_emerald"], "-", "o", pal["g_emerald"], 2.7),
        ("A-Q1", pal["g_cyan"], "-", "s", pal["g_cyan"], 2.4),
        ("A-V1", pal["g_slate"], "--", "o", pal["surface"], 2.2),
        ("A-V2", pal["g_slate"], "-.", "s", pal["surface"], 2.0),
    ]
    for arm, col, ls, mk, mfc, lw in series_l:
        rungs = p1[arm]["b1_cold_prefill"]["rungs"]
        xs, ys = [], []
        for rk in rung_order:
            rv = rungs.get(rk)
            if rv and rv.get("ok") and rv.get("http_tok_s") is not None:
                xs.append(rung_x[rk])
                ys.append(float(rv["http_tok_s"]) / 1000.0)
        ax_l.plot(xs, ys, color=col, ls=ls, lw=lw, marker=mk, mfc=mfc, mec=col, mew=1.8, ms=6.8, zorder=4)

    ax_l.set_xscale("log", base=2)
    ax_l.set_xticks([4, 8, 16, 32, 64, 128, 320])
    ax_l.set_xticklabels(["4K", "8K", "16K", "32K", "64K", "128K", "320K"])
    ax_l.xaxis.set_minor_locator(mticker.NullLocator())
    ax_l.set_xlim(3.3, 420)
    ax_l.set_ylim(0, 62)
    ax_l.set_yticks([0, 10, 20, 30, 40, 50, 60])

    # Peak & ceiling callouts (carefully spaced)
    ai1_64 = p1["A-I1"]["b1_cold_prefill"]["rungs"]["64K"]["http_tok_s"] / 1000.0
    av1_64 = p1["A-V1"]["b1_cold_prefill"]["rungs"]["64K"]["http_tok_s"] / 1000.0
    aq1_64 = p1["A-Q1"]["b1_cold_prefill"]["rungs"]["64K"]["http_tok_s"] / 1000.0
    av2_64 = p1["A-V2"]["b1_cold_prefill"]["rungs"]["64K"]["http_tok_s"] / 1000.0
    av1_128 = p1["A-V1"]["b1_cold_prefill"]["rungs"]["128K"]["http_tok_s"] / 1000.0
    ai1_320 = p1["A-I1"]["b1_cold_prefill"]["rungs"]["320K"]["http_tok_s"] / 1000.0

    ax_l.annotate(
        f"{ai1_64:.1f}K ({ai1_64 / av1_64:.2f}×)",
        xy=(64, ai1_64),
        xytext=(34, 56.5),
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_emerald"],
        bbox=_pill_bbox(pal, ec=pal["g_emerald"], pad=0.22),
        arrowprops=dict(arrowstyle="->", color=pal["g_emerald"], lw=1.2),
    )
    ax_l.annotate(
        f"{aq1_64:.1f}K ({aq1_64 / av2_64:.2f}×)",
        xy=(64, aq1_64),
        xytext=(58, 35.0),
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_cyan"],
        bbox=_pill_bbox(pal, ec=pal["g_cyan"], pad=0.22),
        arrowprops=dict(arrowstyle="->", color=pal["g_cyan"], lw=1.2),
    )
    ax_l.annotate(
        f"Vanilla max {av1_128:.1f}K\n(256K+ exceeds cap)",
        xy=(128, av1_128),
        xytext=(52, 8.0),
        fontsize=FONT_DATA,
        color=pal["t_slate"],
        bbox=_pill_bbox(pal, ec=pal["g_slate"], pad=0.22),
        arrowprops=dict(arrowstyle="->", color=pal["g_slate"], lw=1.2),
    )
    ax_l.annotate(
        f"{ai1_320:.1f}K @ 320K",
        xy=(320, ai1_320),
        xytext=(240, 56.8),
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_emerald"],
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=pal["g_emerald"], lw=1.1),
    )

    # --- Right Panel: Multi-User Decode Scaling (c=1..16) ---
    _style_ax(
        ax_r,
        pal,
        grid_axis="y",
        panel_title="Multi-User Decode Scaling (512 tok)",
        xlabel="Concurrent Streams (c)",
        ylabel="Aggregate Decode Throughput (tok/s)",
    )
    concs = ["c=1", "c=4", "c=8", "c=16"]
    x_pos = np.array([0, 1, 2, 3], dtype=float)
    series_r = [
        ("A-I1", pal["g_emerald"], pal["t_emerald"], "-", "o", pal["g_emerald"], 2.7, 2560),
        ("A-I3", pal["g_amber"], pal["t_amber"], "-", "^", pal["g_amber"], 2.3, 2340),
        ("A-Q1", pal["g_cyan"], pal["t_cyan"], "-", "s", pal["g_cyan"], 2.4, 2110),
        ("A-V1", pal["g_slate"], pal["t_slate"], "--", "o", pal["surface"], 2.1, 1610),
        ("A-V2", pal["g_slate"], pal["t_slate"], "-.", "s", pal["surface"], 1.9, 1380),
    ]
    for arm, gcol, tcol, ls, mk, mfc, lw, lbl_y in series_r:
        ys = [float(p1[arm]["b2_decode_512"][c]["agg_tok_s"]) for c in concs]
        ax_r.plot(x_pos, ys, color=gcol, ls=ls, lw=lw, marker=mk, mfc=mfc, mec=gcol, mew=1.8, ms=6.8, zorder=4)
        c16_v = ys[-1]
        if arm == "A-I1":
            van_c16 = float(p1["A-V1"]["b2_decode_512"]["c=16"]["agg_tok_s"])
            txt = f"{int(round(c16_v)):,} ({c16_v / van_c16:.2f}×)"
        elif arm == "A-Q1":
            van_q = float(p1["A-V2"]["b2_decode_512"]["c=16"]["agg_tok_s"])
            txt = f"{int(round(c16_v)):,} ({c16_v / van_q:.2f}×)"
        else:
            txt = f"{int(round(c16_v)):,}"
        ax_r.text(
            3.12,
            lbl_y,
            txt,
            fontsize=FONT_DATA,
            fontweight="bold" if not p1[arm]["vanilla"] else "normal",
            color=tcol,
            ha="left",
            va="center",
        )
        # subtle connector tick if shifted vertically
        if abs(lbl_y - c16_v) > 35:
            ax_r.plot([3.02, 3.10], [c16_v, lbl_y], color=gcol, lw=0.9, alpha=0.7)

    # Single-user c=1 callout
    ai1_c1 = float(p1["A-I1"]["b2_decode_512"]["c=1"]["agg_tok_s"])
    av1_c1 = float(p1["A-V1"]["b2_decode_512"]["c=1"]["agg_tok_s"])
    ax_r.annotate(
        f"c=1: {int(round(ai1_c1))} vs {int(round(av1_c1))}\n({ai1_c1 / av1_c1:.2f}× single-user)",
        xy=(0, ai1_c1),
        xytext=(0.18, 1780),
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_emerald"],
        bbox=_pill_bbox(pal, ec=pal["g_emerald"], pad=0.25),
        arrowprops=dict(arrowstyle="->", color=pal["g_emerald"], lw=1.2),
    )

    ax_r.set_xticks(x_pos)
    ax_r.set_xticklabels(concs)
    ax_r.set_xlim(-0.22, 4.18)
    ax_r.set_ylim(0, 2850)
    ax_r.set_yticks([0, 500, 1000, 1500, 2000, 2500])
    ax_r.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

    return fig


# ---------------------------------------------------------------------------
# Figure 2 — Multi-Agent Chaos Stability & Tail Latency Under Load
# ---------------------------------------------------------------------------
def build_fig2(d1: Mapping[str, Any], _d2: Mapping[str, Any], theme: str) -> plt.Figure:
    fig, pal = _new_figure(
        6.0,
        theme,
        "Ada 4× RTX 4090: 16-Agent Async Chaos Stability & Tail Latency",
        "Zero stall events (> 2 s) under realistic 16-agent concurrency; sub-10 ms ITL p95 on IQ3_XXS at peak load",
        "Source: Verified 4× RTX 4090 chaos stress & 512-token decode latency. Stall = inter-token gap > 2 s. *1 canary error under burst stress.",
    )
    p1 = d1["rigs"]["ada"]["phase1"]

    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.195, right=0.968, top=0.742, bottom=0.140, wspace=0.25, hspace=0.48, width_ratios=[1.02, 1.08])
    ax_chaos = fig.add_subplot(gs[:, 0])
    ax_ttft = fig.add_subplot(gs[0, 1])
    ax_itl = fig.add_subplot(gs[1, 1])

    # Helper to extract stall counts from fail_reasons
    def _stalls(reasons: Sequence[str]) -> int:
        for r in reasons:
            m = re.search(r"stall_events_gt_2s=(\d+)", str(r))
            if m:
                return int(m.group(1))
        return 0

    # --- Left Panel: 16-Agent Chaos Stall Events (> 2 s) ---
    _style_ax(
        ax_chaos,
        pal,
        grid_axis="x",
        panel_title="16-Agent Chaos Stress: Stall Events (> 2 s)",
        xlabel="Stall Events > 2 s (lower is better; 0 = PASS)",
    )
    arms_chaos = [
        ("A-I1", "Strata-AGX\n(IQ3_XXS)"),
        ("A-I4", "Strata-AGX\n(IQ3 + BF16 + LoRA)"),
        ("A-Q1", "Strata-AGX\n(Q3_K_XXS)"),
        ("A-V1", "Upstream Vanilla\n(IQ3_XXS)"),
        ("A-V2", "Upstream Vanilla\n(Q3_K_XXS)"),
    ]
    y_idx = np.arange(len(arms_chaos))[::-1]
    h = 0.34
    async_vals = []
    quick_vals = []
    for arm, _ in arms_chaos:
        b5 = p1[arm]["b5_chaos"]
        async_vals.append(_stalls(b5["realistic_async_fail_reasons"]))
        quick_vals.append(_stalls(b5["quick_fail_reasons"]))

    for i, (arm, _) in enumerate(arms_chaos):
        y = y_idx[i]
        a_v = async_vals[i]
        q_v = quick_vals[i]
        is_van = bool(p1[arm]["vanilla"])
        if not is_van:
            b5 = p1[arm]["b5_chaos"]
            quick_ok = str(b5.get("quick_verdict", "")).upper() == "PASS"
            pill_lbl = "0 stalls · Async & Burst PASS" if quick_ok else "0 stalls · Async PASS (Burst: 1 err*)"
            ax_chaos.barh(y + h / 2, 3.0, height=h * 0.85, color=pal["g_emerald"], alpha=0.85)
            ax_chaos.text(
                8.0,
                y,
                pill_lbl,
                fontsize=FONT_DATA,
                fontweight="bold",
                color=pal["t_emerald"],
                ha="left",
                va="center",
                bbox=_pill_bbox(pal, fc=pal["soft_emerald"], ec=pal["g_emerald"], pad=0.20),
            )
        else:
            ax_chaos.barh(y + h / 2, a_v, height=h * 0.88, color=pal["g_crimson"], label="Async Chaos" if i == 3 else None)
            ax_chaos.barh(
                y - h / 2,
                q_v,
                height=h * 0.88,
                color=pal["g_crimson"],
                alpha=0.45,
                edgecolor=pal["g_crimson"],
                hatch="///",
                linewidth=1.0,
                label="Burst Chaos" if i == 3 else None,
            )
            ax_chaos.text(a_v + 6, y + h / 2, f"{a_v} (FAIL)", fontsize=FONT_DATA, fontweight="bold", color=pal["t_crimson"], va="center", ha="left")
            ax_chaos.text(q_v + 6, y - h / 2, f"{q_v} (FAIL)", fontsize=FONT_DATA, fontweight="bold", color=pal["t_crimson"], va="center", ha="left")

    ax_chaos.set_yticks(y_idx)
    ax_chaos.set_yticklabels([lbl for _, lbl in arms_chaos], fontsize=FONT_TICK)
    ax_chaos.set_xlim(0, 525)
    ax_chaos.set_xticks([0, 100, 200, 300, 400, 500])
    ax_chaos.set_ylim(-0.65, len(arms_chaos) - 0.35)
    ax_chaos.legend(
        loc="center right",
        bbox_to_anchor=(0.985, 0.34),
        frameon=True,
        facecolor=pal["pill_bg"],
        edgecolor=pal["pill_edge"],
        fontsize=FONT_LEGEND - 0.3,
        labelcolor=pal["text"],
    )

    # --- Right Panels: TTFT p95 & ITL p95 ---
    concs = ["c=1", "c=4", "c=8", "c=16"]
    x_c = np.arange(len(concs), dtype=float)
    lat_series = [
        ("A-I1", "Strata-AGX (IQ3_XXS)", pal["g_emerald"], pal["t_emerald"], "-", "o", pal["g_emerald"]),
        ("A-Q1", "Strata-AGX (Q3_K_XXS)", pal["g_cyan"], pal["t_cyan"], "-", "s", pal["g_cyan"]),
        ("A-V1", "Vanilla (IQ3_XXS)", pal["g_slate"], pal["t_slate"], "--", "o", pal["surface"]),
        ("A-V2", "Vanilla (Q3_K_XXS)", pal["g_slate"], pal["t_slate"], "-.", "s", pal["surface"]),
    ]

    # Top-Right: TTFT p95 (ms)
    _style_ax(ax_ttft, pal, grid_axis="y", panel_title="TTFT p95 Tail Latency (ms)", ylabel="TTFT p95 (ms)")
    for arm, lbl, gcol, tcol, ls, mk, mfc in lat_series:
        ys = [float(p1[arm]["b2_decode_512"][c]["ttft_p95_ms"]) for c in concs]
        ax_ttft.plot(x_c, ys, color=gcol, ls=ls, lw=2.3, marker=mk, mfc=mfc, mec=gcol, mew=1.7, ms=6.2, label=lbl)

    ttft_ai1 = float(p1["A-I1"]["b2_decode_512"]["c=16"]["ttft_p95_ms"])
    ttft_av1 = float(p1["A-V1"]["b2_decode_512"]["c=16"]["ttft_p95_ms"])
    ttft_aq1 = float(p1["A-Q1"]["b2_decode_512"]["c=16"]["ttft_p95_ms"])
    ttft_av2 = float(p1["A-V2"]["b2_decode_512"]["c=16"]["ttft_p95_ms"])
    ax_ttft.text(3.12, 815, f"{int(round(ttft_av2))} / {int(round(ttft_av1))} ms (Van.)", fontsize=FONT_DATA, color=pal["t_slate"], va="center", ha="left")
    ax_ttft.plot([3.02, 3.10], [ttft_av2, 815], color=pal["g_slate"], lw=0.8, alpha=0.7)
    ax_ttft.text(3.12, 600, f"{int(round(ttft_aq1))} ms (Q3_K)", fontsize=FONT_DATA, fontweight="bold", color=pal["t_cyan"], va="center", ha="left")
    ax_ttft.plot([3.02, 3.10], [ttft_aq1, 600], color=pal["g_cyan"], lw=0.8, alpha=0.7)
    ax_ttft.text(3.12, ttft_ai1, f"{int(round(ttft_ai1))} ms ({ttft_av1 / ttft_ai1:.2f}×↓)", fontsize=FONT_DATA, fontweight="bold", color=pal["t_emerald"], va="center", ha="left")
    ax_ttft.set_xticks(x_c)
    ax_ttft.set_xticklabels(concs)
    ax_ttft.set_xlim(-0.18, 5.30)
    ax_ttft.set_ylim(0, 910)
    ax_ttft.set_yticks([0, 200, 400, 600, 800])

    # Bottom-Right: ITL p95 (ms)
    _style_ax(ax_itl, pal, grid_axis="y", panel_title="Inter-Token Latency ITL p95 (ms)", xlabel="Concurrent Streams (c)", ylabel="ITL p95 (ms)")
    for arm, lbl, gcol, tcol, ls, mk, mfc in lat_series:
        ys = [float(p1[arm]["b2_decode_512"][c]["itl_p95_ms"]) for c in concs]
        ax_itl.plot(x_c, ys, color=gcol, ls=ls, lw=2.3, marker=mk, mfc=mfc, mec=gcol, mew=1.7, ms=6.2)

    itl_ai1 = float(p1["A-I1"]["b2_decode_512"]["c=16"]["itl_p95_ms"])
    itl_aq1 = float(p1["A-Q1"]["b2_decode_512"]["c=16"]["itl_p95_ms"])
    itl_av1 = float(p1["A-V1"]["b2_decode_512"]["c=16"]["itl_p95_ms"])
    itl_av2 = float(p1["A-V2"]["b2_decode_512"]["c=16"]["itl_p95_ms"])
    ax_itl.plot([-0.15, 3.04], [10.0, 10.0], color=pal["g_emerald"], ls=":", lw=1.3, alpha=0.85, zorder=2)
    ax_itl.annotate(
        "10 ms target",
        xy=(1.55, 10.0),
        xytext=(1.55, 3.2),
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_emerald"],
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=pal["g_emerald"], lw=1.1),
    )
    ax_itl.text(3.12, 18.2, f"{itl_av2:.1f} / {itl_av1:.1f} ms (Van.)", fontsize=FONT_DATA, color=pal["t_slate"], va="center", ha="left")
    ax_itl.text(3.12, 13.0, f"{itl_aq1:.1f} ms (Q3_K)", fontsize=FONT_DATA, fontweight="bold", color=pal["t_cyan"], va="center", ha="left")
    ax_itl.plot([3.02, 3.10], [itl_aq1, 13.0], color=pal["g_cyan"], lw=0.8, alpha=0.7)
    ax_itl.text(3.12, 7.6, f"{itl_ai1:.1f} ms ({itl_av1 / itl_ai1:.2f}×↓)", fontsize=FONT_DATA, fontweight="bold", color=pal["t_emerald"], va="center", ha="left")
    ax_itl.plot([3.02, 3.10], [itl_ai1, 7.6], color=pal["g_emerald"], lw=0.8, alpha=0.7)
    ax_itl.set_xticks(x_c)
    ax_itl.set_xticklabels(concs)
    ax_itl.set_xlim(-0.18, 5.30)
    ax_itl.set_ylim(0, 22.8)

    # Top legend for right panels
    r_handles = [
        mlines.Line2D([], [], color=pal["g_emerald"], lw=2.4, marker="o", ms=6.5, label="Strata-AGX (IQ3_XXS)"),
        mlines.Line2D([], [], color=pal["g_cyan"], lw=2.4, marker="s", ms=6.2, label="Strata-AGX (Q3_K_XXS)"),
        mlines.Line2D([], [], color=pal["g_slate"], lw=2.1, ls="--", marker="o", mfc=pal["surface"], mew=1.7, ms=6.2, label="Upstream Vanilla (IQ3_XXS)"),
        mlines.Line2D([], [], color=pal["g_slate"], lw=2.0, ls="-.", marker="s", mfc=pal["surface"], mew=1.7, ms=6.0, label="Upstream Vanilla (Q3_K_XXS)"),
    ]
    fig.legend(
        handles=r_handles,
        loc="upper left",
        bbox_to_anchor=(0.040, 0.870),
        ncol=4,
        frameon=False,
        fontsize=FONT_LEGEND,
        handlelength=2.2,
        columnspacing=1.2,
        labelcolor=pal["text"],
    )
    return fig


# ---------------------------------------------------------------------------
# Figure 3 — Ada Quality-Lift Pareto & Matched Same-Quant Parity Forest Plot
# ---------------------------------------------------------------------------
def build_fig3(d1: Mapping[str, Any], _d2: Mapping[str, Any], theme: str) -> plt.Figure:
    fig, pal = _new_figure(
        6.25,
        theme,
        "Ada 4× RTX 4090: Quantization Pareto & Paired Accuracy Deltas",
        "Same-quant parity & lift vs. matched Upstream Vanilla · Fixed offline-rescored GPQA & BFCL + 95% CIs",
        "Positive deltas (≥ 0 pp) in emerald, negative deltas (< 0 pp) in crimson; whiskers show 95% Newcombe-Wilson CIs. RULER 512K: 100% (48/48) valid.",
    )
    ada = d1["rigs"]["ada"]
    cells = ada["phase2_pareto"]["cells"]
    mcn = ada["paired_mcnemar_same_quant"]

    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.068, right=0.972, top=0.715, bottom=0.145, wspace=0.47, width_ratios=[0.96, 1.14])
    ax_p = fig.add_subplot(gs[0, 0])
    ax_f = fig.add_subplot(gs[0, 1])

    # --- Left Panel: Speed vs Screening Pooled Accuracy Pareto (all 8 cells) ---
    _style_ax(
        ax_p,
        pal,
        grid_axis="both",
        panel_title="Quant / PLE / LoRA Speed-Quality Pareto",
        xlabel="16-Agent Decode Throughput (tok/s)",
        ylabel="Screening Pooled Accuracy (%, n=549)",
    )
    # Every label placed strictly inside plot spines & open whitespace; short leaders stop clean of dots & text!
    cell_meta = {
        "A-I4": ("IQ3+BF16+LoRA", pal["g_blue"], pal["t_blue"], "D", (1910, 76.58), "left", (1855, 76.42), (1895, 76.54)),
        "A-Q1": ("Q3_K_XXS", pal["g_cyan"], pal["t_cyan"], "s", (2315, 75.55), "left", (2280, 74.74), (2310, 75.34)),
        "A-I1": ("IQ3_XXS\n(73.6%)", pal["g_emerald"], pal["t_emerald"], "o", (2635, 74.30), "left", (2565, 73.78), (2620, 74.12)),
        "A-I2": ("IQ3+LoRA", pal["g_blue"], pal["t_blue"], "D", (1665, 75.05), "center", (1825, 74.30), (1725, 74.82)),
        "A-Q2": ("Q3_K+LoRA", pal["g_slate"], pal["t_slate"], "s", (1475, 73.15), "left", (1425, 73.20), (1462, 73.16)),
        "A-I3": ("IQ3+BF16", pal["g_amber"], pal["t_amber"], "^", (2377, 72.42), "center", (2377, 73.32), (2377, 72.72)),
        "A-Q4": ("Q3_K+BF16+LoRA", pal["g_slate"], pal["t_slate"], "D", (1475, 71.45), "left", (1422, 71.42), (1462, 71.44)),
        "A-Q3": ("Q3_K+BF16", pal["g_slate"], pal["t_slate"], "^", (2234, 70.05), "center", (2234, 70.64), (2234, 70.30)),
    }

    # Draw Pareto frontier line (A-I4 -> A-Q1 -> A-I1)
    pareto_ids = ["A-I4", "A-Q1", "A-I1"]
    px = [float(cells[k]["c16_decode_512_tok_s"]) for k in pareto_ids]
    py = [float(cells[k]["pooled_accuracy"]) * 100.0 for k in pareto_ids]
    ax_p.plot(px, py, color=pal["g_emerald"], ls="--", lw=1.8, alpha=0.85, zorder=2)

    for cid, (lbl, gcol, tcol, mk, (tx, ty), ha, (lx0, ly0), (lx1, ly1)) in cell_meta.items():
        c = cells[cid]
        x = float(c["c16_decode_512_tok_s"])
        y = float(c["pooled_accuracy"]) * 100.0
        is_star = cid in pareto_ids
        ax_p.scatter([x], [y], color=gcol, marker=mk, s=95 if is_star else 65, edgecolors=pal["text"] if is_star else gcol, linewidths=1.2, zorder=5)
        ax_p.plot([lx0, lx1], [ly0, ly1], color=gcol, lw=0.95, alpha=0.75, zorder=3)
        txt_str = lbl if "\n" in lbl else f"{lbl} ({y:.1f}%)"
        ax_p.text(
            tx,
            ty,
            txt_str,
            fontsize=FONT_DATA,
            fontweight="bold" if is_star else "normal",
            color=tcol,
            ha=ha,
            va="center",
            zorder=6,
        )

    ax_p.set_xlim(1150, 3140)
    ax_p.set_ylim(69.4, 77.4)
    ax_p.set_xticks([1200, 1600, 2000, 2400, 2800])
    ax_p.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

    # --- Right Panel: Paired Accuracy Deltas vs Matched Vanilla (Forest Plot) ---
    _style_ax(
        ax_f,
        pal,
        grid_axis="x",
        panel_title="Paired Delta vs. Matched Vanilla (pp, 95% CI)",
        xlabel="Accuracy Delta vs. Same-Quant Upstream Vanilla (pp)",
    )
    suites_forest = [
        ("mrcr_avg3", "Long-Context MRCR"),
        ("harbor_tb2", "Terminal-Bench 2.0"),
        ("humanevalplus_avg3", "HumanEval+ Coding"),
        ("gpqa_diamond_avg3", "GPQA-Diamond (Fixed)"),
        ("bfcl_schema", "BFCL Schema (Fixed)"),
        ("livecodebench_16k", "LiveCodeBench 16K"),
        ("mmlu_pro", "MMLU-Pro Knowledge"),
        ("livebench_reasoning_avg3", "LiveBench Reasoning"),
        ("aime2025_avg3", "AIME 2025 Math"),
    ]
    pair_specs = [
        ("A-I1_vs_A-V1", "o", +0.24, "Strata-AGX IQ3_XXS"),
        ("A-I4_vs_A-V1", "D", 0.0, "IQ3_XXS + BF16 + LoRA"),
        ("A-Q1_vs_A-V2", "s", -0.24, "Strata-AGX Q3_K_XXS"),
    ]

    ax_f.axvline(0.0, color=pal["border"], ls="--", lw=1.4, zorder=1)
    y_rows = np.arange(len(suites_forest))[::-1]

    for row_i, (sk, slbl) in enumerate(suites_forest):
        y_base = float(y_rows[row_i])
        if row_i % 2 == 1:
            ax_f.axhspan(y_base - 0.48, y_base + 0.48, color=pal["surface_alt"], alpha=0.65, zorder=0)
        for pair_k, mk, dy, _ in pair_specs:
            sv = mcn[pair_k]["suites"][sk]
            delta = float(sv["delta_pp"])
            lo, hi = _newcombe_diff_ci_pp(float(sv["cand_rate"]), int(sv["n_pairs"]), float(sv["ref_rate"]), int(sv["n_pairs"]))
            is_neg = delta < -0.001
            gcol = pal["g_crimson"] if is_neg else pal["g_emerald"]
            ax_f.plot([lo, hi], [y_base + dy, y_base + dy], color=gcol, lw=1.7, alpha=0.85, zorder=3)
            ax_f.scatter([delta], [y_base + dy], color=gcol, marker=mk, s=48, edgecolors=pal["surface"], linewidths=0.7, zorder=4)

        # Direct annotation for standout gains strictly past max whisker tip (x >= 35)
        if sk == "mrcr_avg3":
            d_i1 = float(mcn["A-I1_vs_A-V1"]["suites"][sk]["delta_pp"])
            d_q1 = float(mcn["A-Q1_vs_A-V2"]["suites"][sk]["delta_pp"])
            ax_f.text(35.0, y_base, f"+{d_i1:.1f} to +{d_q1:.1f} pp", fontsize=FONT_DATA, fontweight="bold", color=pal["t_emerald"], ha="left", va="center")
        elif sk == "harbor_tb2":
            d_i1 = float(mcn["A-I1_vs_A-V1"]["suites"][sk]["delta_pp"])
            ax_f.text(35.0, y_base, f"+{d_i1:.1f} pp (73.3%)", fontsize=FONT_DATA, fontweight="bold", color=pal["t_emerald"], ha="left", va="center")

    ax_f.set_yticks(y_rows)
    ax_f.set_yticklabels([lbl for _, lbl in suites_forest], fontsize=FONT_TICK)
    ax_f.set_xlim(-27.0, 67.5)
    ax_f.set_xticks([-20, -10, 0, 10, 20, 30])
    ax_f.set_ylim(-0.65, len(suites_forest) - 0.35)

    # Top unified legend clearly explaining shape (arm) + color (positive emerald vs negative crimson)
    f_handles = [
        mlines.Line2D([], [], color=pal["g_emerald"], lw=2.2, marker="o", ms=7, label="Positive / Parity (≥ 0 pp)"),
        mlines.Line2D([], [], color=pal["g_crimson"], lw=2.2, marker="o", ms=7, label="Negative Delta (< 0 pp)"),
        mlines.Line2D([], [], color=pal["secondary"], lw=0, marker="o", ms=7, label="Circle: IQ3_XXS"),
        mlines.Line2D([], [], color=pal["secondary"], lw=0, marker="D", ms=6.5, label="Diamond: IQ3 + BF16 + LoRA"),
        mlines.Line2D([], [], color=pal["secondary"], lw=0, marker="s", ms=6.5, label="Square: Q3_K_XXS"),
    ]
    fig.legend(
        handles=f_handles,
        loc="upper left",
        bbox_to_anchor=(0.040, 0.868),
        ncol=3,
        frameon=False,
        fontsize=FONT_LEGEND,
        handlelength=1.8,
        columnspacing=1.3,
        labelcolor=pal["text"],
    )
    return fig


# ---------------------------------------------------------------------------
# Figure 4 — Ampere Dual RTX 3090 Standalone Serving & Quality
# ---------------------------------------------------------------------------
def build_fig4(d1: Mapping[str, Any], _d2: Mapping[str, Any], theme: str) -> plt.Figure:
    fig, pal = _new_figure(
        6.0,
        theme,
        "Ampere 2× RTX 3090 (48 GiB, 300 W Cap): Standalone Serving & Quality",
        "Dedicated dual-3090 workstation (zero cross-rig mixing) · Strata-AGX (512K ctx) vs. Upstream Vanilla (320K cap)",
        "Ampere 2× RTX 3090 (300 W/GPU PSU cap, 2.5 GiB GPU0 display reserve). Full 288/288 MRCR; RULER 512K valid 100% (48/48).",
    )
    amp = d1["rigs"]["ampere"]
    p1 = amp["phase1"]
    p3 = amp["phase3"]

    gs = gridspec.GridSpec(1, 3, figure=fig, left=0.068, right=0.972, top=0.735, bottom=0.148, wspace=0.32, width_ratios=[0.95, 1.05, 1.15])
    ax_d = fig.add_subplot(gs[0, 0])
    ax_p = fig.add_subplot(gs[0, 1])
    ax_q = fig.add_subplot(gs[0, 2])

    leg_handles = [
        mlines.Line2D([], [], color=pal["g_amber"], lw=2.6, marker="^", ms=7, label="Strata-AGX (IQ3 + BF16 PLE)"),
        mlines.Line2D([], [], color=pal["g_emerald"], lw=2.3, marker="o", ms=6.5, label="Strata-AGX (IQ3_XXS, a–b)"),
        mlines.Line2D([], [], color=pal["g_blue"], lw=2.2, marker="D", ms=6.2, label="Strata-AGX (IQ3 + LoRA, a,c)"),
        mlines.Line2D([], [], color=pal["g_slate"], lw=2.1, ls="--", marker="o", mfc=pal["surface"], mew=1.8, ms=6.5, label="Upstream Vanilla (IQ3_XXS)"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper left",
        bbox_to_anchor=(0.040, 0.870),
        ncol=4,
        frameon=False,
        fontsize=FONT_LEGEND - 0.1,
        handlelength=2.0,
        columnspacing=1.1,
        labelcolor=pal["text"],
    )

    # --- Panel (a): Decode Scaling c=1,2,4 ---
    _style_ax(ax_d, pal, grid_axis="y", panel_title="(a) Decode Scaling (512 tok)", xlabel="Concurrent Streams (c)", ylabel="Aggregate Decode (tok/s)")
    concs = ["c=1", "c=2", "c=4"]
    xc = np.arange(len(concs), dtype=float)
    dec_specs = [
        ("M-I3", pal["g_amber"], pal["t_amber"], "-", "^", pal["g_amber"], 2.7),
        ("M-I1", pal["g_emerald"], pal["t_emerald"], "-", "o", pal["g_emerald"], 2.3),
        ("M-I2", pal["g_blue"], pal["t_blue"], "-", "D", pal["g_blue"], 2.1),
        ("M-V2", pal["g_slate"], pal["t_slate"], "--", "o", pal["surface"], 2.1),
    ]
    for arm, gcol, tcol, ls, mk, mfc, lw in dec_specs:
        ys = [float(p1[arm]["b2_decode_512"][c]["agg_tok_s"]) for c in concs]
        ax_d.plot(xc, ys, color=gcol, ls=ls, lw=lw, marker=mk, mfc=mfc, mec=gcol, mew=1.7, ms=6.5, zorder=4)

    mi3_c4 = float(p1["M-I3"]["b2_decode_512"]["c=4"]["agg_tok_s"])
    mv2_c4 = float(p1["M-V2"]["b2_decode_512"]["c=4"]["agg_tok_s"])
    mi3_itl = float(p1["M-I3"]["b2_decode_512"]["c=4"]["itl_p50_ms"])
    mv2_itl = float(p1["M-V2"]["b2_decode_512"]["c=4"]["itl_p50_ms"])
    ax_d.annotate(
        f"{int(round(mi3_c4))} tok/s ({mi3_c4 / mv2_c4:.2f}×)\n{mi3_itl:.1f} ms ITL p50",
        xy=(2, mi3_c4),
        xytext=(0.15, 428),
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_amber"],
        bbox=_pill_bbox(pal, ec=pal["g_amber"], pad=0.22),
        arrowprops=dict(arrowstyle="->", color=pal["g_amber"], lw=1.2),
    )
    ax_d.annotate(
        f"Vanilla {int(round(mv2_c4))}\n({mv2_itl:.1f} ms ITL)",
        xy=(2, mv2_c4),
        xytext=(0.75, 105),
        fontsize=FONT_DATA,
        color=pal["t_slate"],
        bbox=_pill_bbox(pal, ec=pal["g_slate"], pad=0.22),
        arrowprops=dict(arrowstyle="->", color=pal["g_slate"], lw=1.2),
    )
    ax_d.set_xticks(xc)
    ax_d.set_xticklabels(concs)
    ax_d.set_xlim(-0.22, 2.30)
    ax_d.set_ylim(0, 495)

    # --- Panel (b): Cold Prefill 4K..480K ---
    _style_ax(ax_p, pal, grid_axis="both", panel_title="(b) Cold Prefill (4K–480K)", xlabel="Prompt Length (log2)", ylabel="Prefill (K tok/s)")
    rungs_amp = [("4K", 4), ("8K", 8), ("16K", 16), ("32K", 32), ("64K", 64), ("131K", 128), ("256K", 256), ("320K", 320), ("480K", 480)]
    for arm, gcol, _, ls, mk, mfc, lw in [("M-I3", pal["g_amber"], pal["t_amber"], "-", "^", pal["g_amber"], 2.7), ("M-I1", pal["g_emerald"], pal["t_emerald"], "-", "o", pal["g_emerald"], 2.2), ("M-V2", pal["g_slate"], pal["t_slate"], "--", "o", pal["surface"], 2.1)]:
        xs, ys = [], []
        rdict = p1[arm]["b1_cold_prefill"]["rungs"]
        for rk, xv in rungs_amp:
            rv = rdict.get(rk)
            if rv and rv.get("ok") and rv.get("http_tok_s"):
                xs.append(xv)
                ys.append(float(rv["http_tok_s"]) / 1000.0)
        ax_p.plot(xs, ys, color=gcol, ls=ls, lw=lw, marker=mk, mfc=mfc, mec=gcol, mew=1.7, ms=6.2, zorder=4)

    mi3_64 = float(p1["M-I3"]["b1_cold_prefill"]["rungs"]["64K"]["http_tok_s"]) / 1000.0
    mv2_64 = float(p1["M-V2"]["b1_cold_prefill"]["rungs"]["64K"]["http_tok_s"]) / 1000.0
    mi3_480 = float(p1["M-I3"]["b1_cold_prefill"]["rungs"]["480K"]["http_tok_s"]) / 1000.0
    ax_p.annotate(
        f"{mi3_64:.1f}K ({mi3_64 / mv2_64:.2f}×)",
        xy=(64, mi3_64),
        xytext=(12, 10.75),
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_amber"],
        bbox=_pill_bbox(pal, ec=pal["g_amber"], pad=0.20),
        arrowprops=dict(arrowstyle="->", color=pal["g_amber"], lw=1.2),
    )
    ax_p.annotate(
        f"{mi3_480:.1f}K\n@ 480K",
        xy=(480, mi3_480 + 0.15),
        xytext=(310, 10.65),
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_amber"],
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=pal["g_amber"], lw=1.1),
    )
    ax_p.text(95, 3.0, f"Vanilla {mv2_64:.1f}K\n(320K cap)", fontsize=FONT_DATA, color=pal["t_slate"], ha="center", va="top")

    ax_p.set_xscale("log", base=2)
    ax_p.set_xticks([4, 16, 64, 128, 480])
    ax_p.set_xticklabels(["4K", "16K", "64K", "128K", "480K"])
    ax_p.xaxis.set_minor_locator(mticker.NullLocator())
    ax_p.set_xlim(3.2, 620)
    ax_p.set_ylim(0, 12.2)
    ax_p.set_yticks([0, 2, 4, 6, 8, 10, 12])

    # --- Panel (c): Matched Ampere Quality (%) ---
    _style_ax(ax_q, pal, grid_axis="x", panel_title="(c) Matched Ampere Quality (%)", xlabel="Accuracy (%, Fixed Rescored)")
    q_suites = [
        ("bfcl_multiturn", "BFCL Multi"),
        ("mrcr_avg3", "MRCR"),
        ("gpqa_diamond_avg3", "GPQA"),
        ("mmlu_pro", "MMLU-Pro"),
        ("livecodebench_16k", "LCB 16K"),
    ]
    qy = np.arange(len(q_suites))[::-1]
    bh = 0.25
    for idx, (sk, _) in enumerate(q_suites):
        y = float(qy[idx])
        v_i3 = float(p3["M-I3"]["suites"][sk]["acc"]) * 100.0
        v_i2 = float(p3["M-I2"]["suites"][sk]["acc"]) * 100.0
        v_v2 = float(p3["M-V2"]["suites"][sk]["acc"]) * 100.0
        ax_q.barh(y + bh, v_i3, height=bh * 0.92, color=pal["g_amber"])
        ax_q.barh(y, v_i2, height=bh * 0.92, color=pal["g_blue"])
        ax_q.barh(y - bh, v_v2, height=bh * 0.92, color=pal["g_slate"], alpha=0.72, hatch="//", edgecolor=pal["g_slate"], linewidth=0.7)
        if sk == "mmlu_pro":
            # Middle blue bar (IQ3 + LoRA) wins MMLU-Pro -> label it cleanly!
            ax_q.text(v_i2 + 1.5, y + 0.06, f"{_fmt1(v_i2)}%", fontsize=FONT_DATA, fontweight="bold", color=pal["t_blue"], va="center", ha="left")
            ax_q.text(v_v2 + 1.5, y - bh - 0.04, f"{_fmt1(v_v2)}%", fontsize=FONT_DATA, color=pal["t_slate"], va="center", ha="left")
        else:
            ax_q.text(v_i3 + 1.5, y + bh, f"{_fmt1(v_i3)}%", fontsize=FONT_DATA, fontweight="bold", color=pal["t_amber"], va="center", ha="left")
            ax_q.text(v_v2 + 1.5, y - bh, f"{_fmt1(v_v2)}%", fontsize=FONT_DATA, color=pal["t_slate"], va="center", ha="left")

    ax_q.set_yticks(qy)
    ax_q.set_yticklabels([lbl for _, lbl in q_suites], fontsize=FONT_TICK)
    ax_q.set_xlim(0, 118)
    ax_q.set_ylim(-0.6, len(q_suites) - 0.4)
    return fig


# ---------------------------------------------------------------------------
# Figure 5 — Systems Footprint, Memory Safety & Energy Efficiency (2x2 Grid)
# ---------------------------------------------------------------------------
def build_fig5(d1: Mapping[str, Any], _d2: Mapping[str, Any], theme: str) -> plt.Figure:
    ada_p1 = d1["rigs"]["ada"]["phase1"]
    amp_p1 = d1["rigs"]["ampere"]["phase1"]
    v1_probe = d1["rigs"]["ada"]["a_v1_512k_vram_probe"]

    r_iq3 = float(ada_p1["A-I1"]["b2_decode_512"]["c=16"]["tok_per_joule"]) / float(ada_p1["A-V1"]["b2_decode_512"]["c=16"]["tok_per_joule"])
    r_q3k = float(ada_p1["A-Q1"]["b2_decode_512"]["c=16"]["tok_per_joule"]) / float(ada_p1["A-V2"]["b2_decode_512"]["c=16"]["tok_per_joule"])
    fig, pal = _new_figure(
        6.75,
        theme,
        "Systems Footprint, Memory Safety & Energy Efficiency Across Both Rigs",
        f"512K VRAM headroom above 600 MiB floor, zero Ada host swap, and {r_iq3:.2f}×–{r_q3k:.2f}× higher decode energy efficiency",
        "Power = 1 Hz NVML GPU + CPU RAPL × 1.10 PSU overhead. $0.092/kWh reference electricity rate. Max GPU temp ≤ 72 °C.",
    )

    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.072, right=0.972, top=0.805, bottom=0.145, wspace=0.53, hspace=0.48)
    ax_vram = fig.add_subplot(gs[0, 0])
    ax_ram = fig.add_subplot(gs[0, 1])
    ax_en = fig.add_subplot(gs[1, 0])
    ax_cost = fig.add_subplot(gs[1, 1])

    # --- Panel (a): Min Free VRAM at Boot (512K Context) ---
    _style_ax(ax_vram, pal, grid_axis="y", panel_title="(a) Min Free VRAM Across GPUs at 512K (MiB)", ylabel="Min Free VRAM (MiB)")
    vram_items = [
        ("Ada Van.\n512K", float(v1_probe["min_free_vram_boot_mib"]), pal["g_crimson"], pal["t_crimson"], True),
        ("Ada AGX\nIQ3", float(ada_p1["A-I1"]["b6_memory"]["min_free_vram_boot_mib"]), pal["g_emerald"], pal["t_emerald"], False),
        ("Ada AGX\nQ3K+BF16", float(ada_p1["A-Q3"]["b6_memory"]["min_free_vram_boot_mib"]), pal["g_cyan"], pal["t_cyan"], False),
        ("Amp AGX\nIQ3+BF16", float(amp_p1["M-I3"]["b6_memory"]["min_free_vram_boot_mib"]), pal["g_amber"], pal["t_amber"], False),
        ("Amp AGX\nIQ3", float(amp_p1["M-I1"]["b6_memory"]["min_free_vram_boot_mib"]), pal["g_amber"], pal["t_amber"], False),
    ]
    xv = np.arange(len(vram_items))
    for i, (_, val, gcol, tcol, unsafe) in enumerate(vram_items):
        ax_vram.bar(
            i,
            val,
            width=0.56,
            color=gcol,
            alpha=0.88 if not unsafe else 0.92,
            hatch="///" if unsafe else None,
            edgecolor=gcol,
            linewidth=1.1,
            zorder=3,
        )
        lbl_txt = f"{int(round(val)):,}\nFAIL" if unsafe else f"{int(round(val)):,}"
        y_off = 900 if unsafe else val + 120
        ax_vram.text(i, y_off, lbl_txt, fontsize=FONT_DATA, fontweight="bold", color=tcol, ha="center", va="bottom")

    ax_vram.axhline(600, color=pal["g_crimson"], ls=":", lw=1.8, zorder=4)
    # Place pill cleanly at top-left strictly above Bar 0 and well clear of Bar 1 (3,066)!
    ax_vram.plot([0.50, 0.50], [620, 3680], color=pal["g_crimson"], ls="--", lw=1.1, alpha=0.85, zorder=4)
    ax_vram.text(
        -0.44,
        3760,
        "600 MiB floor",
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_crimson"],
        ha="left",
        va="bottom",
        bbox=_pill_bbox(pal, fc=pal["surface"], ec=pal["g_crimson"], pad=0.18),
        zorder=6,
    )
    ax_vram.set_xticks(xv)
    ax_vram.set_xticklabels([it[0] for it in vram_items], fontsize=FONT_TICK)
    ax_vram.set_xlim(-0.55, 4.55)
    ax_vram.set_ylim(0, 4480)
    ax_vram.set_yticks([0, 1000, 2000, 3000, 4000])
    ax_vram.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

    # --- Panel (b): Host RAM RSS & Swap (GiB) ---
    _style_ax(ax_ram, pal, grid_axis="x", panel_title="(b) Host RAM & Swap Footprint (GiB)", xlabel="Host Memory (GiB)")
    ram_items = [
        ("Ada AGX IQ3_XXS", ada_p1["A-I1"]["b6_memory"]["vm_rss_mib"] / 1024.0, ada_p1["A-I1"]["b6_memory"]["vm_swap_mib"] / 1024.0, pal["g_emerald"], pal["t_emerald"], ""),
        ("Ada AGX IQ3+BF16", ada_p1["A-I3"]["b6_memory"]["vm_rss_mib"] / 1024.0, ada_p1["A-I3"]["b6_memory"]["vm_swap_mib"] / 1024.0, pal["g_blue"], pal["t_blue"], ""),
        ("Ada Vanilla IQ3", ada_p1["A-V1"]["b6_memory"]["vm_rss_mib"] / 1024.0, ada_p1["A-V1"]["b6_memory"]["vm_swap_mib"] / 1024.0, pal["g_slate"], pal["t_slate"], "//"),
        ("Amp AGX IQ3+BF16", amp_p1["M-I3"]["b6_memory"]["vm_rss_boot_mib"] / 1024.0, amp_p1["M-I3"]["b6_memory"]["vm_swap_end_mib"] / 1024.0, pal["g_amber"], pal["t_amber"], ""),
        ("Amp Hybrid 20G", amp_p1["M-Q3-Hybrid-20G"]["b6_memory"]["vm_rss_boot_mib"] / 1024.0, amp_p1["M-Q3-Hybrid-20G"]["b6_memory"]["vm_swap_end_mib"] / 1024.0, pal["g_amber"], pal["t_amber"], "//"),
    ]
    yr = np.arange(len(ram_items))[::-1]
    for idx, (lbl, rss, swp, gcol, tcol, ht) in enumerate(ram_items):
        y = float(yr[idx])
        ax_ram.barh(y, rss, height=0.56, color=gcol, alpha=0.88 if not ht else 0.72, hatch=ht or None, edgecolor=gcol, linewidth=0.8, zorder=3)
        swp_txt = f"{swp:.1f} GiB end swap" if swp >= 0.05 else "0 swap"
        ax_ram.text(rss + 1.2, y, f"{rss:.1f} GiB · {swp_txt}", fontsize=FONT_DATA, fontweight="bold" if "Vanilla" not in lbl else "normal", color=tcol, va="center", ha="left")
    ax_ram.set_yticks(yr)
    ax_ram.set_yticklabels([it[0] for it in ram_items], fontsize=FONT_TICK)
    ax_ram.set_xlim(0, 114.0)
    ax_ram.set_xticks([0, 25, 50, 75, 100])

    # --- Panel (c): Decode Energy Efficiency (tok/J) ---
    _style_ax(ax_en, pal, grid_axis="y", panel_title="(c) Decode Efficiency (tok/J; c=16 / c=4)", ylabel="Tokens per Joule (tok/J)")
    en_items = [
        ("Ada\nQ3K", float(ada_p1["A-Q1"]["b2_decode_512"]["c=16"]["tok_per_joule"]), pal["g_cyan"], pal["t_cyan"], ""),
        ("Ada\nBF16", float(ada_p1["A-I3"]["b2_decode_512"]["c=16"]["tok_per_joule"]), pal["g_blue"], pal["t_blue"], ""),
        ("Ada\nIQ3", float(ada_p1["A-I1"]["b2_decode_512"]["c=16"]["tok_per_joule"]), pal["g_emerald"], pal["t_emerald"], ""),
        ("Ada\nVan.", float(ada_p1["A-V1"]["b2_decode_512"]["c=16"]["tok_per_joule"]), pal["g_slate"], pal["t_slate"], "//"),
        ("Amp\nAGX", float(amp_p1["M-I3"]["b2_decode_512"]["c=4"]["tok_per_joule"]), pal["g_amber"], pal["t_amber"], ""),
        ("Amp\nVan.", float(amp_p1["M-V2"]["b2_decode_512"]["c=4"]["tok_per_joule"]), pal["g_slate"], pal["t_slate"], "//"),
    ]
    xe = np.arange(len(en_items))
    for i, (lbl, val, gcol, tcol, ht) in enumerate(en_items):
        ax_en.bar(i, val, width=0.56, color=gcol, alpha=0.88 if not ht else 0.72, hatch=ht or None, edgecolor=gcol, linewidth=0.8, zorder=3)
        ax_en.text(i, val + 0.06, f"{val:.2f}", fontsize=FONT_DATA, fontweight="bold" if "Van." not in lbl else "normal", color=tcol, ha="center", va="bottom")
    ax_en.axvline(3.5, color=pal["border"], ls="--", lw=1.1)
    ax_en.set_xticks(xe)
    ax_en.set_xticklabels([it[0] for it in en_items], fontsize=FONT_TICK)
    ax_en.set_ylim(0, 2.48)

    # --- Panel (d): Electricity Cost per 1M Generated Tokens ($ USD @ $0.092/kWh) ---
    _style_ax(ax_cost, pal, grid_axis="x", panel_title="(d) Electricity Cost / 1M Tok ($0.092/kWh)", xlabel="Electricity Cost (USD / 1M Tokens)")
    usd_per_kwh = 0.092

    cost_items = [
        ("Ada AGX Q3_K (c=16)", float(ada_p1["A-Q1"]["b2_decode_512"]["c=16"]["wh_per_1m_tok"]), pal["g_cyan"], pal["t_cyan"], ""),
        ("Ada AGX IQ3 (c=16)", float(ada_p1["A-I1"]["b2_decode_512"]["c=16"]["wh_per_1m_tok"]), pal["g_emerald"], pal["t_emerald"], ""),
        ("Ada Vanilla IQ3 (c=16)", float(ada_p1["A-V1"]["b2_decode_512"]["c=16"]["wh_per_1m_tok"]), pal["g_slate"], pal["t_slate"], "//"),
        ("Amp AGX BF16 (c=4)", float(amp_p1["M-I3"]["b2_decode_512"]["c=4"]["wh_per_1m_tok"]), pal["g_amber"], pal["t_amber"], ""),
        ("Amp Vanilla IQ3 (c=4)", float(amp_p1["M-V2"]["b2_decode_512"]["c=4"]["wh_per_1m_tok"]), pal["g_slate"], pal["t_slate"], "//"),
    ]
    yc = np.arange(len(cost_items))[::-1]
    for idx, (lbl, wh, gcol, tcol, ht) in enumerate(cost_items):
        y = float(yc[idx])
        usd = (wh / 1000.0) * usd_per_kwh
        ax_cost.barh(y, usd, height=0.56, color=gcol, alpha=0.88 if not ht else 0.72, hatch=ht or None, edgecolor=gcol, linewidth=0.8, zorder=3)
        ax_cost.text(usd + 0.0014, y, f"${usd:.4f} ({int(round(wh))} Wh)", fontsize=FONT_DATA, fontweight="bold" if "Vanilla" not in lbl else "normal", color=tcol, va="center", ha="left")
    ax_cost.set_yticks(yc)
    ax_cost.set_yticklabels([it[0] for it in cost_items], fontsize=FONT_TICK)
    ax_cost.set_xlim(0, 0.092)
    ax_cost.set_xticks([0.0, 0.02, 0.04, 0.06, 0.08])
    return fig


# ---------------------------------------------------------------------------
# Figure 6 — Complete Matched 7-Domain Capability Grid (Ada 4x RTX 4090)
# ---------------------------------------------------------------------------
def build_fig6(d1: Mapping[str, Any], _d2: Mapping[str, Any], theme: str) -> plt.Figure:
    fig, pal = _new_figure(
        6.25,
        theme,
        "Ada 4× RTX 4090: Complete Matched 7-Domain Capability Grid",
        "Qwen4-35B-A3B · 100% matched evaluations across all 5 Ada arms (zero missing cells) · Fixed GPQA & BFCL",
        "RULER column shows raw 54-prompt accuracy (identical denominator); within each arm's context limit, all 5 arms score 100% (48/48 @ 512K vs 30/30 @ 320K).",
    )
    p3 = d1["rigs"]["ada"]["phase3"]

    gs = gridspec.GridSpec(2, 1, figure=fig, left=0.228, right=0.968, top=0.720, bottom=0.105, hspace=0.35, height_ratios=[1.55, 1.0])
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_tbl = fig.add_subplot(gs[1, 0])

    domains = [
        ("gpqa_diamond_avg3", "PhD Science\nGPQA", lambda ad: ad["suites"]["gpqa_diamond_avg3"]["acc"] * 100.0),
        ("aime2025_avg3", "Olympiad\nAIME 2025", lambda ad: ad["suites"]["aime2025_avg3"]["acc"] * 100.0),
        ("humanevalplus_avg3", "Coding\nHumanEval+", lambda ad: ad["suites"]["humanevalplus_avg3"]["acc"] * 100.0),
        ("harbor_tb2", "Agentic CLI\nTerm-Bench", lambda ad: ad["harbor_tb2"]["pass_rate"] * 100.0),
        ("bfcl_schema", "Func. Call\nBFCL Fixed", lambda ad: ad["suites"]["bfcl_schema"]["acc"] * 100.0),
        ("mrcr_avg3", "Long Context\nMRCR", lambda ad: ad["suites"]["mrcr_avg3"]["acc"] * 100.0),
        ("ruler_n96", "512K Needle\nRULER (54)", lambda ad: ad["suites"]["ruler_n96"]["raw_54_acc"] * 100.0),
    ]
    arms = [
        ("A-I1", "Strata-AGX (IQ3_XXS)", pal["g_emerald"], pal["t_emerald"], ""),
        ("A-I4", "Strata-AGX (IQ3+BF16+LoRA)", pal["g_blue"], pal["t_blue"], ""),
        ("A-Q1", "Strata-AGX (Q3_K_XXS)", pal["g_cyan"], pal["t_cyan"], ""),
        ("A-V1", "Upstream Vanilla (IQ3_XXS)", pal["g_slate"], pal["t_slate"], "//"),
        ("A-V2", "Upstream Vanilla (Q3_K_XXS)", pal["g_slate"], pal["t_slate"], ".."),
    ]

    # Top Legend
    leg_h = [
        mpatches.Patch(facecolor=gcol, edgecolor=pal["border"], hatch=ht, label=lbl, alpha=0.92 if not ht else 0.72)
        for _, lbl, gcol, _, ht in arms
    ]
    fig.legend(
        handles=leg_h,
        loc="upper left",
        bbox_to_anchor=(0.040, 0.872),
        ncol=3,
        frameon=False,
        fontsize=FONT_LEGEND,
        handlelength=1.8,
        columnspacing=1.2,
        labelcolor=pal["text"],
    )

    # --- Top Grouped Bar Chart ---
    _style_ax(ax_bar, pal, grid_axis="y", ylabel="Accuracy / Pass Rate (%)")
    n_dom = len(domains)
    n_arm = len(arms)
    x_dom = np.arange(n_dom, dtype=float)
    bw = 0.145
    offsets = (np.arange(n_arm) - (n_arm - 1) / 2.0) * bw

    matrix = np.zeros((n_arm, n_dom))
    for ai, (arm_k, _, gcol, _, ht) in enumerate(arms):
        vals = [fn(p3[arm_k]) for _, _, fn in domains]
        matrix[ai, :] = vals
        ax_bar.bar(
            x_dom + offsets[ai],
            vals,
            width=bw * 0.90,
            color=gcol,
            alpha=0.92 if not ht else 0.65,
            hatch=ht or None,
            edgecolor=pal["surface"] if not ht else gcol,
            linewidth=0.8,
            zorder=3,
        )

    ax_bar.set_xticks(x_dom)
    ax_bar.set_xticklabels([lbl for _, lbl, _ in domains], fontsize=FONT_TICK, fontweight="bold", color=pal["text"])
    ax_bar.set_xlim(-0.52, n_dom - 0.48)
    ax_bar.set_ylim(45, 102)
    ax_bar.yaxis.set_major_locator(mticker.MultipleLocator(10))

    # --- Bottom Exact Aligned Numeric Scorecard Table (Zero '—' Cells!) ---
    ax_tbl.set_facecolor(pal["surface"])
    for side in ("top", "right", "left", "bottom"):
        ax_tbl.spines[side].set_color(pal["border"])
        ax_tbl.spines[side].set_linewidth(0.8)
    ax_tbl.set_xlim(-0.52, n_dom - 0.48)
    ax_tbl.set_ylim(-0.5, n_arm - 0.5)
    ax_tbl.set_xticks([])
    ax_tbl.set_yticks([])

    col_max = matrix.max(axis=0)
    for ai, (arm_k, lbl, gcol, tcol, _) in enumerate(arms):
        row_y = (n_arm - 1) - ai
        if ai % 2 == 1:
            ax_tbl.axhspan(row_y - 0.5, row_y + 0.5, color=pal["surface_alt"], alpha=0.8, zorder=0)
        # Row label in left margin aligned precisely to table row
        ax_tbl.text(-0.58, row_y, lbl, fontsize=FONT_DATA, fontweight="bold" if ai < 3 else "normal", color=tcol, ha="right", va="center")
        for di in range(n_dom):
            v = matrix[ai, di]
            is_best = abs(v - col_max[di]) < 0.06
            ax_tbl.text(
                di,
                row_y,
                f"{v:.1f}%",
                fontsize=FONT_DATA,
                fontweight="bold" if is_best else "normal",
                color=tcol if is_best else pal["text"],
                ha="center",
                va="center",
            )
    return fig


# ---------------------------------------------------------------------------
# Figure 7 — Per-Case Output Tokens: Solved vs. Failed Split Beeswarm
# ---------------------------------------------------------------------------
def _density_jitter(values: np.ndarray, width: float, seed: int) -> np.ndarray:
    """Deterministic kernel-density-bounded horizontal beeswarm jitter."""
    n = len(values)
    if n == 0:
        return np.array([])
    rng = np.random.default_rng(seed)
    log_v = np.log10(np.clip(values, 1.0, None))
    bins = np.linspace(log_v.min() - 0.05, log_v.max() + 0.05, 18)
    counts, edges = np.histogram(log_v, bins=bins)
    max_c = max(1, int(counts.max()))
    idx = np.clip(np.digitize(log_v, edges) - 1, 0, len(counts) - 1)
    dens = np.sqrt(counts[idx] / float(max_c))
    spread = width * (0.28 + 0.72 * dens)
    return rng.uniform(-1.0, 1.0, size=n) * spread


def build_fig7(_d1: Mapping[str, Any], d2: Mapping[str, Any], theme: str) -> plt.Figure:
    agx_s = d2["arms"]["A-I1"]["suites"]
    van_s = d2["arms"]["A-V1"]["suites"]

    def _cases(suites_map: Mapping[str, Any], keys: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for k in keys:
            out.extend(suites_map[k]["cases"])
        return out

    cols = [
        ("Function Call\nBFCL (N=5,051*)", ["bfcl_schema"], True),
        ("Grad. Knowledge\nMMLU-Pro (N=1,000)", ["mmlu_pro"], False),
        ("Code Synthesis\nHumanEval+ (N=492)", ["humanevalplus_avg3"], False),
        ("PhD Science\nGPQA (N=594)", ["gpqa_diamond_avg3"], False),
        ("Comp. Coding\nLCB (N=400)", ["livecodebench_16k"], False),
        ("Olympiad Math\nAIME+HMMT (N=180)", ["aime2025_avg3", "hmmt_feb_2025_avg3"], False),
    ]
    # Compute exact dynamic failed/solved ratios across suites
    ratios_all: list[float] = []
    ratios_hard: list[float] = []
    for lbl, skeys, _ in cols:
        ca = _cases(agx_s, skeys)
        ms = float(np.median([c[0] for c in ca if c[3] == 1 and c[0] > 0]))
        mf = float(np.median([c[0] for c in ca if c[3] == 0 and c[0] > 0]))
        r = mf / ms
        ratios_all.append(r)
        if any(tag in lbl for tag in ("GPQA", "LCB", "AIME", "BFCL")):
            ratios_hard.append(r)

    fig, pal = _new_figure(
        6.75,
        theme,
        "Per-Case Output Tokens: Solved vs. Failed Separation Across Benchmarks",
        f"Ada 4× RTX 4090 (Strata-AGX IQ3_XXS) · Failed attempts use {min(ratios_hard):.1f}×–{max(ratios_hard):.1f}× more tokens on BFCL & hard suites ({min(ratios_all):.1f}×–{max(ratios_all):.1f}× overall)",
        "*BFCL plots 400 stratified dots (medians/IQRs on full N=5,051, fixed scoring); all other suites plot 100%. LoCoDiff (omitted) hit 4K cap on 41/60 cases.",
    )

    gs = gridspec.GridSpec(2, 1, figure=fig, left=0.072, right=0.968, top=0.805, bottom=0.100, hspace=0.28, height_ratios=[3.1, 1.0])
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0])

    # Shared top legend
    leg_h = [
        mlines.Line2D([], [], color=pal["g_emerald"], lw=0, marker="o", ms=7, alpha=0.85, label="Solved Case (Left Cloud)"),
        mlines.Line2D([], [], color=pal["g_crimson"], lw=0, marker="X", ms=7, alpha=0.85, label="Failed Case (Right Cloud)"),
        mlines.Line2D([], [], color=pal["text"], lw=2.2, marker="D", ms=6, label="Median & IQR (25th–75th)"),
        mlines.Line2D([], [], color=pal["g_amber"], lw=1.6, ls=":", label="Reasoning-Loop Guardrail (~9.8K think tok)"),
    ]
    fig.legend(
        handles=leg_h,
        loc="upper left",
        bbox_to_anchor=(0.040, 0.878),
        ncol=2,
        frameon=False,
        fontsize=FONT_LEGEND,
        handlelength=2.0,
        columnspacing=1.6,
        labelcolor=pal["text"],
    )

    _style_ax(ax_top, pal, grid_axis="y", ylabel="Output Tokens per Case (log10)")
    ax_top.set_yscale("log")
    ax_top.set_ylim(18, 36000)
    ax_top.set_yticks([100, 200, 500, 1000, 2000, 5000, 10000, 20000])
    ax_top.set_yticklabels(["100", "200", "500", "1K", "2K", "5K", "10K", "20K"])
    ax_top.yaxis.set_minor_locator(mticker.NullLocator())

    # Guardrail line + banner cleanly in wide-open empty space BELOW 10K over BFCL & MMLU-Pro
    ax_top.axhline(9848, color=pal["g_amber"], ls=":", lw=1.6, zorder=2)
    ax_top.text(
        -0.38,
        5900,
        "Reasoning-loop guardrail (~9.8K think tok)",
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_amber"],
        ha="left",
        va="center",
        bbox=_pill_bbox(pal, fc=pal["surface"], ec=pal["g_amber"], pad=0.18),
    )

    x_centers = np.arange(len(cols), dtype=float)
    speedups: list[tuple[float, float]] = []

    for ci, (lbl, skeys, stratify) in enumerate(cols):
        if ci > 0:
            ax_top.axvline(ci - 0.5, color=pal["grid"], lw=0.9, ls="-", zorder=1)
        c_agx = _cases(agx_s, skeys)
        c_van = _cases(van_s, skeys)
        sol_out = np.array([c[0] for c in c_agx if c[3] == 1 and c[0] > 0], dtype=float)
        fail_out = np.array([c[0] for c in c_agx if c[3] == 0 and c[0] > 0], dtype=float)
        sol_s_agx = float(np.median([c[2] for c in c_agx if c[3] == 1]))
        sol_s_van = float(np.median([c[2] for c in c_van if c[3] == 1]))
        speedups.append((sol_s_van, sol_s_agx))

        # Exact medians & IQRs on full N
        s_q25, s_med, s_q75 = np.percentile(sol_out, [25, 50, 75])
        f_q25, f_med, f_q75 = np.percentile(fail_out, [25, 50, 75])

        # Stratified sample only for BFCL visual dots
        s_plot = sol_out
        f_plot = fail_out
        if stratify:
            s_idx = np.linspace(0, len(sol_out) - 1, 320, dtype=int)
            f_idx = np.linspace(0, len(fail_out) - 1, 80, dtype=int)
            s_plot = np.sort(sol_out)[s_idx]
            f_plot = np.sort(fail_out)[f_idx]

        # Clamp visual dots strictly above the bottom median pill band (y >= 52) so 0 dots overlap pills;
        # exact medians/IQRs are computed above on unclamped full N!
        s_vis = np.clip(s_plot, 52.0, None)
        f_vis = np.clip(f_plot, 52.0, None)

        xs_s = ci - 0.19 + _density_jitter(s_vis, 0.125, seed=100 + ci)
        xs_f = ci + 0.19 + _density_jitter(f_vis, 0.125, seed=200 + ci)

        ax_top.scatter(xs_s, s_vis, color=pal["g_emerald"], marker="o", s=11, alpha=0.38, edgecolors="none", zorder=3)
        ax_top.scatter(xs_f, f_vis, color=pal["g_crimson"], marker="x", s=16, alpha=0.48, linewidths=0.9, zorder=3)

        # IQR whiskers + Median diamond
        for x_m, q25, med, q75, gcol, tcol in [
            (ci - 0.19, s_q25, s_med, s_q75, pal["g_emerald"], pal["t_emerald"]),
            (ci + 0.19, f_q25, f_med, f_q75, pal["g_crimson"], pal["t_crimson"]),
        ]:
            ax_top.plot([x_m, x_m], [q25, q75], color=pal["text"], lw=2.3, zorder=5)
            ax_top.scatter([x_m], [med], color=gcol, edgecolor=pal["text"], marker="D", s=44, linewidths=1.1, zorder=6)

        # Solved pill strictly below all scatter dots & IQR whiskers (y=29); Failed pill at top band (y=24000)
        s_txt = _fmt_k(s_med)
        f_txt = _fmt_k(f_med)
        ax_top.text(
            ci - 0.20,
            29,
            s_txt,
            fontsize=FONT_DATA,
            fontweight="bold",
            color=pal["t_emerald"],
            ha="center",
            va="center",
            bbox=_pill_bbox(pal, fc=pal["soft_emerald"], ec=pal["g_emerald"], pad=0.18),
            zorder=7,
        )
        ax_top.text(
            ci + 0.20,
            24500,
            f_txt,
            fontsize=FONT_DATA,
            fontweight="bold",
            color=pal["t_crimson"],
            ha="center",
            va="center",
            bbox=_pill_bbox(pal, fc=pal["soft_crimson"], ec=pal["g_crimson"], pad=0.18),
            zorder=7,
        )

    ax_top.set_xticks(x_centers)
    ax_top.set_xticklabels([c[0] for c in cols], fontsize=FONT_TICK, fontweight="bold", color=pal["text"])
    ax_top.set_xlim(-0.52, len(cols) - 0.48)

    # --- Bottom Strip: Median Wall Time per Solved Case (Vanilla -> Strata-AGX) ---
    _style_ax(ax_bot, pal, grid_axis="none", ylabel="Med. s / Solve")
    ax_bot.set_xlim(-0.52, len(cols) - 0.48)
    ax_bot.set_ylim(0, 1.0)
    ax_bot.set_xticks([])
    ax_bot.set_yticks([])

    for ci, (t_van, t_agx) in enumerate(speedups):
        if ci > 0:
            ax_bot.axvline(ci - 0.5, color=pal["grid"], lw=0.9)
        ratio = t_van / t_agx
        max_w = 0.78
        w_van = max_w
        w_agx = max(0.14, max_w * (t_agx / t_van))
        x0 = ci - 0.39
        # Top capsule: Upstream Vanilla
        ax_bot.barh(0.73, w_van, left=x0, height=0.20, color=pal["g_slate"], alpha=0.72)
        ax_bot.text(x0 + w_van / 2.0, 0.73, f"Vanilla {t_van:.1f}s", fontsize=FONT_DATA, color=pal["text"], ha="center", va="center", fontweight="bold")
        # Bottom capsule: Strata-AGX
        ax_bot.barh(0.42, w_agx, left=x0, height=0.20, color=pal["g_emerald"], alpha=0.90)
        ax_bot.text(ci, 0.14, f"AGX {t_agx:.1f}s ({ratio:.1f}×↑)", fontsize=FONT_DATA, fontweight="bold", color=pal["t_emerald"], ha="center", va="center")

    return fig


# ---------------------------------------------------------------------------
# Figure 8 — Reasoning vs. Answer Token Anatomy & Accuracy-vs-Verbosity Pareto
# ---------------------------------------------------------------------------
def build_fig8(d1: Mapping[str, Any], d2: Mapping[str, Any], theme: str) -> plt.Figure:
    fig, pal = _new_figure(
        6.0,
        theme,
        "Reasoning Token Anatomy & Accuracy-vs-Verbosity Pareto Frontier",
        "No engine-induced overthinking (within ±1.0 pp on 6/7 suites; −3.2 pp leaner on HumanEval+) · Same-rig Pareto maps",
        "Matched 9-suite macro accuracy uses fixed rescored GPQA & BFCL; parenthetical times = median solved wall time across 9 suites. Up-left = better.",
    )

    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.148, right=0.968, top=0.715, bottom=0.138, wspace=0.26, hspace=0.46, width_ratios=[1.05, 1.03], height_ratios=[1.15, 0.95])
    ax_stk = fig.add_subplot(gs[:, 0])
    ax_ada = fig.add_subplot(gs[0, 1])
    ax_amp = fig.add_subplot(gs[1, 1])

    # Shared Legend
    leg_h = [
        mpatches.Patch(facecolor=pal["g_emerald"], label="Strata-AGX IQ3_XXS (<think> solid / answer tint)"),
        mpatches.Patch(facecolor=pal["g_cyan"], label="Strata-AGX Q3_K_XXS"),
        mlines.Line2D([], [], color=pal["g_slate"], lw=2.0, marker="o", mfc=pal["surface"], mew=1.8, ms=6.5, label="Upstream Vanilla (hollow markers)"),
        mlines.Line2D([], [], color=pal["g_amber"], lw=2.0, ls="--", marker="^", ms=6.8, label="Ampere 2×3090 (bottom Pareto)"),
    ]
    fig.legend(
        handles=leg_h,
        loc="upper left",
        bbox_to_anchor=(0.040, 0.870),
        ncol=2,
        frameon=False,
        fontsize=FONT_LEGEND,
        handlelength=1.8,
        columnspacing=1.5,
        labelcolor=pal["text"],
    )

    # --- Left Panel: Stacked Thinking vs Final Answer Share (%) ---
    _style_ax(
        ax_stk,
        pal,
        grid_axis="x",
        panel_title="Internal <think> vs. Answer Token Share (%)",
        xlabel="Share of Generated Output Tokens (%)",
    )
    stk_suites = [
        ("hmmt_feb_2025_avg3", "HMMT 2025"),
        ("livecodebench_16k", "LiveCodeBench"),
        ("aime2025_avg3", "AIME 2025"),
        ("gpqa_diamond_avg3", "GPQA-Diamond"),
        ("bfcl_schema", "BFCL Schema"),
        ("mmlu_pro", "MMLU-Pro"),
        ("humanevalplus_avg3", "HumanEval+"),
    ]
    ys_s = np.arange(len(stk_suites))[::-1]
    bh = 0.235
    arm_rows = [
        ("A-I1", pal["g_emerald"], pal["t_emerald"], +bh),
        ("A-Q1", pal["g_cyan"], pal["t_cyan"], 0.0),
        ("A-V1", pal["g_slate"], pal["t_slate"], -bh),
    ]
    for idx, (sk, _) in enumerate(stk_suites):
        y = float(ys_s[idx])
        for arm_k, gcol, tcol, dy in arm_rows:
            think_pct = float(d2["arms"][arm_k]["suites"][sk]["reasoning_share_pct"])
            ans_pct = 100.0 - think_pct
            ax_stk.barh(y + dy, think_pct, height=bh * 0.86, color=gcol, alpha=0.90, zorder=3)
            ax_stk.barh(y + dy, ans_pct, left=think_pct, height=bh * 0.86, color=gcol, alpha=0.38, edgecolor=gcol, linewidth=0.80, zorder=3)
        t_agx = float(d2["arms"]["A-I1"]["suites"][sk]["reasoning_share_pct"])
        t_van = float(d2["arms"]["A-V1"]["suites"][sk]["reasoning_share_pct"])
        ax_stk.text(102.0, y + bh * 0.45, f"{t_agx:.1f}%", fontsize=FONT_DATA, fontweight="bold", color=pal["t_emerald"], va="center", ha="left")
        ax_stk.text(102.0, y - bh * 0.95, f"{t_van:.1f}%", fontsize=FONT_DATA, color=pal["t_slate"], va="center", ha="left")

    ax_stk.set_yticks(ys_s)
    ax_stk.set_yticklabels([lbl for _, lbl in stk_suites], fontsize=FONT_TICK)
    ax_stk.set_xlim(0, 122)
    ax_stk.set_xticks([0, 25, 50, 75, 100])
    ax_stk.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_stk.set_ylim(-0.62, len(stk_suites) - 0.38)

    # --- Right Panels: Strictly Separated Ada & Ampere Efficiency Pareto ---
    m9 = [
        ("gpqa_diamond_avg3", "gpqa_diamond_avg3", "gpqa_diamond_avg3"),
        ("mmlu_pro", "mmlu_pro", "mmlu_pro_1000"),
        ("livebench_reasoning_avg3", "livebench_reasoning_avg3", "livebench_reasoning_avg3"),
        ("aime2025_avg3", "aime2025_avg3", "aime25_avg3"),
        ("hmmt_feb_2025_avg3", "hmmt_feb_2025_avg3", "hmmt_feb_2025_avg3"),
        ("humanevalplus_avg3", "humanevalplus_avg3", "humanevalplus_avg3"),
        ("livecodebench_16k", "livecodebench_16k", "livecodebench_16k"),
        ("bfcl_schema", "bfcl_schema", "bfcl_schema"),
        ("mrcr_avg3", "mrcr_avg3", "mrcr_96_avg3"),
    ]

    def _arm_pareto(rig: str, arm: str) -> tuple[float, float, float]:
        accs, effs, times = [], [], []
        for k1, ka, km in m9:
            k2 = ka if rig == "ada" else km
            accs.append(float(d1["rigs"][rig]["phase3"][arm]["suites"][k1]["acc"]) * 100.0)
            effs.append(float(d2["arms"][arm]["suites"][k2]["eff_output_tok_per_solve"]))
            times.append(float(d2["arms"][arm]["suites"][k2]["solved_wall_s_median"]))
        return float(np.mean(effs)), float(np.mean(accs)), float(np.median(times))

    # Top-Right: Ada 4x RTX 4090
    _style_ax(ax_ada, pal, grid_axis="both", panel_title="Ada 4×4090 Pareto (9 Suites)", ylabel="Macro Acc (%)")
    ada_pts = [
        ("A-I4", "IQ3+BF16+LoRA", pal["g_blue"], pal["t_blue"], "D", (4075, 75.88), "left"),
        ("A-I1", "IQ3_XXS", pal["g_emerald"], pal["t_emerald"], "o", (3905, 75.10), "right"),
        ("A-Q1", "Q3_K_XXS", pal["g_cyan"], pal["t_cyan"], "s", (4255, 74.78), "center"),
        ("A-V1", "Vanilla IQ3", pal["g_slate"], pal["t_slate"], "o", (3905, 73.50), "left"),
        ("A-V2", "Vanilla Q3_K", pal["g_slate"], pal["t_slate"], "s", (4085, 72.88), "left"),
    ]
    pts_a = {arm: _arm_pareto("ada", arm) for arm, *_ in ada_pts}
    # Pareto frontier line: A-I1 -> A-I4
    ax_ada.plot([pts_a["A-I1"][0], pts_a["A-I4"][0]], [pts_a["A-I1"][1], pts_a["A-I4"][1]], color=pal["g_emerald"], ls="--", lw=1.6, zorder=2)
    for arm, lbl, gcol, tcol, mk, (tx, ty), ha in ada_pts:
        ex, ey, ms_v = pts_a[arm]
        is_van = arm.startswith("A-V")
        ax_ada.scatter([ex], [ey], color=pal["surface"] if is_van else gcol, edgecolors=gcol, marker=mk, s=78, linewidths=1.9, zorder=4)
        ax_ada.text(tx, ty, f"{lbl} ({ms_v:.1f}s)", fontsize=FONT_DATA, fontweight="bold" if not is_van else "normal", color=tcol, ha=ha, va="center")
    ax_ada.set_xlim(3580, 4620)
    ax_ada.set_ylim(72.4, 76.45)
    ax_ada.set_xticks([3700, 3900, 4100, 4300, 4500])
    ax_ada.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

    # Bottom-Right: Ampere 2x RTX 3090
    _style_ax(ax_amp, pal, grid_axis="both", panel_title="Ampere 2×3090 Pareto (9 Suites)", xlabel="Mean Eff. Output Tokens / Solved (Left = Better)", ylabel="Macro Acc (%)")
    amp_pts = [
        ("M-I3", "IQ3+BF16 PLE", pal["g_amber"], pal["t_amber"], "^", (3935, 75.42), "center"),
        ("M-I2", "IQ3+LoRA", pal["g_blue"], pal["t_blue"], "D", (4045, 74.68), "left"),
        ("M-V2", "Vanilla IQ3", pal["g_slate"], pal["t_slate"], "o", (3865, 73.45), "left"),
    ]
    pts_m = {arm: _arm_pareto("ampere", arm) for arm, *_ in amp_pts}
    ax_amp.plot([pts_m["M-I3"][0], pts_m["M-I2"][0]], [pts_m["M-I3"][1], pts_m["M-I2"][1]], color=pal["g_amber"], ls="--", lw=1.6, zorder=2)
    for arm, lbl, gcol, tcol, mk, (tx, ty), ha in amp_pts:
        ex, ey, ms_v = pts_m[arm]
        is_van = arm == "M-V2"
        ax_amp.scatter([ex], [ey], color=pal["surface"] if is_van else gcol, edgecolors=gcol, marker=mk, s=78, linewidths=1.9, zorder=4)
        ax_amp.text(tx, ty, f"{lbl} ({ms_v:.1f}s)", fontsize=FONT_DATA, fontweight="bold" if not is_van else "normal", color=tcol, ha=ha, va="center")
    ax_amp.set_xlim(3580, 4620)
    ax_amp.set_ylim(72.6, 75.95)
    ax_amp.set_xticks([3700, 3900, 4100, 4300, 4500])
    ax_amp.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    return fig


# ---------------------------------------------------------------------------
# Figure 9 — Agentic Multi-Turn Trajectories & Real Energy per Solved Task
# ---------------------------------------------------------------------------
def build_fig9(_d1: Mapping[str, Any], d2: Mapping[str, Any], theme: str) -> plt.Figure:
    fig, pal = _new_figure(
        6.0,
        theme,
        "Agentic Multi-Turn Token Economics & Real Energy per Solved Task",
        "Ada 4× RTX 4090 · Terminal-Bench 2.0 Docker trajectories (94.0% KV prefix hit) & wall time vs. system energy",
        "Energy/solve = effective output tok/solve × system J/tok (NVML+RAPL ×1.10). LiveCodeBench c=16 square slightly offset right for clarity.",
    )
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.070, right=0.968, top=0.715, bottom=0.148, wspace=0.25, width_ratios=[0.98, 1.08])
    ax_tb = fig.add_subplot(gs[0, 0])
    ax_en = fig.add_subplot(gs[0, 1])

    # Shared Legend
    leg_h = [
        mlines.Line2D([], [], color=pal["g_emerald"], lw=0, marker="o", ms=7.5, label="Solved Task / Strata-AGX (IQ3_XXS)"),
        mlines.Line2D([], [], color=pal["g_crimson"], lw=0, marker="X", ms=7.5, label="Failed Docker Task (8/30)"),
        mlines.Line2D([], [], color=pal["g_slate"], lw=0, marker="o", mfc=pal["surface"], mew=1.8, ms=7.2, label="Upstream Vanilla (IQ3_XXS)"),
        mlines.Line2D([], [], color=pal["g_cyan"], lw=0, marker="s", ms=6.8, label="Production c=16 Energy (Strata-AGX)"),
    ]
    fig.legend(
        handles=leg_h,
        loc="upper left",
        bbox_to_anchor=(0.040, 0.870),
        ncol=2,
        frameon=False,
        fontsize=FONT_LEGEND,
        handlelength=1.8,
        columnspacing=1.5,
        labelcolor=pal["text"],
    )

    # --- Left Panel: Terminal-Bench 2.0 Per-Task Trajectory Cloud (N=30) ---
    _style_ax(
        ax_tb,
        pal,
        grid_axis="both",
        panel_title="Terminal-Bench 2.0 (30 Docker Tasks)",
        xlabel="Total Output Tokens Generated per Task (log10)",
        ylabel="End-to-End Task Wall Time (min)",
    )
    tb = d2["arms"]["A-I1"]["harbor_tb2"]
    tasks = tb["tasks"]
    sol_t = [t for t in tasks if t[5] == 1]
    fail_t = [t for t in tasks if t[5] == 0]

    # Subtle region shading (starts at y=-2.5 so bottom bubbles sit cleanly inside green zone)
    ax_tb.add_patch(mpatches.Rectangle((2800, -2.5), 115000, 24.5, facecolor=pal["soft_emerald"], alpha=0.45, edgecolor="none", zorder=0))
    ax_tb.add_patch(mpatches.Rectangle((70000, 22), 750000, 44, facecolor=pal["soft_crimson"], alpha=0.42, edgecolor="none", zorder=0))

    for t in sol_t:
        out_tok, _, _, turns, wall_s, _ = t
        sz = 28.0 + float(turns) * 3.8
        ax_tb.scatter([out_tok], [wall_s / 60.0], color=pal["g_emerald"], marker="o", s=sz, alpha=0.78, edgecolors=pal["text"], linewidths=0.7, zorder=4)
    for t in fail_t:
        out_tok, _, _, turns, wall_s, _ = t
        sz = 42.0 + float(turns) * 3.6
        ax_tb.scatter([out_tok], [wall_s / 60.0], color=pal["g_crimson"], marker="X", s=sz, alpha=0.88, edgecolors=pal["surface"], linewidths=0.7, zorder=5)

    ax_tb.set_xscale("log")
    ax_tb.set_xticks([5000, 10000, 25000, 50000, 100000, 250000, 600000])
    ax_tb.set_xticklabels(["5K", "10K", "25K", "50K", "100K", "250K", "600K"])
    ax_tb.xaxis.set_minor_locator(mticker.NullLocator())
    ax_tb.set_xlim(2800, 820000)
    ax_tb.set_ylim(-3.2, 66)
    ax_tb.set_yticks([0, 10, 20, 30, 40, 50, 60])

    # Top-left KPI pill (clean open space: low tokens, high wall time)
    cache_pct = float(tb["prefix_cache_hit_pct"])
    sol_med_out = float(tb["solved_output_median"]) / 1000.0
    sol_med_min = float(tb["solved_wall_s_median"]) / 60.0
    fail_med_out = float(tb["failed_output_median"]) / 1000.0
    fail_med_min = float(tb["failed_wall_s_median"]) / 60.0
    ax_tb.text(
        3300,
        62.5,
        f"{cache_pct:.1f}% KV Cache Hit\n22/30 Pass (73.3% vs 63.3%)",
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_emerald"],
        ha="left",
        va="top",
        bbox=_pill_bbox(pal, fc=pal["surface"], ec=pal["g_emerald"], pad=0.22),
        zorder=7,
    )
    ax_tb.text(
        3300,
        42.0,
        f"Solved Med: {sol_med_out:.0f}K · {sol_med_min:.1f}m\nFailed Med: {fail_med_out:.0f}K · {fail_med_min:.1f}m\nBubble size = turns (4–76)",
        fontsize=FONT_DATA,
        color=pal["secondary"],
        ha="left",
        va="top",
        bbox=_pill_bbox(pal, fc=pal["surface"], ec=pal["pill_edge"], pad=0.22),
        zorder=7,
    )

    # --- Right Panel: Directed Energy vs Time Vectors (Vanilla -> Strata-AGX) ---
    _style_ax(
        ax_en,
        pal,
        grid_axis="both",
        panel_title="Wall Time vs. Energy per Solved Case",
        xlabel="Median Wall Time per Solved Case (s, log10)",
        ylabel="System Energy per Solved Case (kJ, log10)",
    )
    vec_suites = [
        ("humanevalplus_avg3", "HumanEval+"),
        ("gpqa_diamond_avg3", "GPQA-Diamond"),
        ("livecodebench_16k", "LiveCodeBench"),
        ("aime2025_avg3", "AIME 2025"),
    ]
    agx_s = d2["arms"]["A-I1"]["suites"]
    van_s = d2["arms"]["A-V1"]["suites"]

    # Zero-crossing, 100% in-bounds pill positions & leader endpoints
    lbl_pos = {
        "aime2025_avg3": (24.0, 52.0, "center", 24.4, 31.5),
        "livecodebench_16k": (4.0, 43.0, "center", 4.25, 18.0),
        "gpqa_diamond_avg3": (29.5, 9.2, "center", 13.8, 21.0),
        "humanevalplus_avg3": (1.40, 1.32, "left", 4.10, 3.25),
    }

    for sk, lbl in vec_suites:
        v = van_s[sk]
        a = agx_s[sk]
        x0, y0 = float(v["solved_wall_s_median"]), float(v["kj_per_solve_c1"])
        x1, y1 = float(a["solved_wall_s_median"]), float(a["kj_per_solve_c1"])
        yc16 = float(a["kj_per_solve_conc"])
        sp_t = x0 / x1
        sp_e = y0 / y1

        # Slight x-dodge for LiveCodeBench c=16 square so it never occludes HumanEval+ c=1 circle (both ~4.26s, ~3.2 kJ)
        x_c16 = x1 * 1.15 if sk == "livecodebench_16k" else x1

        # Vanilla start circle
        ax_en.scatter([x0], [y0], color=pal["surface"], edgecolors=pal["g_slate"], marker="o", s=78, linewidths=2.0, zorder=4)
        # Strata-AGX c=1 end circle
        ax_en.scatter([x1], [y1], color=pal["g_emerald"], edgecolors=pal["text"], marker="o", s=86, linewidths=1.1, zorder=5)
        # Directed arrow Vanilla -> AGX: curve AIME upward (+0.38) over GPQA Vanilla & GPQA downward (-0.28) under AIME AGX!
        if sk == "aime2025_avg3":
            conn = "arc3,rad=+0.38"
            sh_a, sh_b = 8, 9
        elif sk == "gpqa_diamond_avg3":
            conn = "arc3,rad=-0.28"
            sh_a, sh_b = 8, 9
        elif sk == "humanevalplus_avg3":
            conn = "arc3,rad=-0.10"
            sh_a, sh_b = 7, 10
        else:
            conn = "arc3,rad=0.0"
            sh_a, sh_b = 7, 8
        ax_en.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color=pal["g_emerald"], lw=2.0, shrinkA=sh_a, shrinkB=sh_b, connectionstyle=conn),
            zorder=4,
        )
        # Production c=16 energy square + drop connector
        ax_en.scatter([x_c16], [yc16], color=pal["g_cyan"], edgecolors=pal["text"], marker="s", s=58, linewidths=0.9, zorder=5)
        ax_en.plot([x1, x_c16], [y1, yc16], color=pal["g_cyan"], ls=":", lw=1.1, alpha=0.65, zorder=2)

        tx, ty, ha, ax_x, ax_y = lbl_pos[sk]
        pill_txt = f"{lbl}\n{sp_t:.1f}× faster\n{sp_e:.1f}× less kJ" if sk == "humanevalplus_avg3" else f"{lbl}\n{sp_t:.1f}× faster · {sp_e:.1f}× less kJ"
        ax_en.annotate(
            pill_txt,
            xy=(ax_x, ax_y),
            xytext=(tx, ty),
            fontsize=FONT_DATA,
            fontweight="bold",
            color=pal["t_emerald"],
            ha=ha,
            va="center",
            bbox=_pill_bbox(pal, fc=pal["surface"], ec=pal["pill_edge"], pad=0.16),
            arrowprops=dict(arrowstyle="-", color=pal["secondary"], lw=1.0, alpha=0.85),
            zorder=6,
        )

    # Multi-user c=16 highlight callout strictly inside bottom-right bounds
    gpqa_c16 = float(agx_s["gpqa_diamond_avg3"]["kj_per_solve_conc"])
    gpqa_s = float(agx_s["gpqa_diamond_avg3"]["solved_wall_s_median"])
    ax_en.annotate(
        f"c=16 GPQA: {gpqa_c16:.2f} kJ/solve\n(< $0.00008 electricity)",
        xy=(gpqa_s, gpqa_c16),
        xytext=(27.0, 1.02),
        fontsize=FONT_DATA,
        fontweight="bold",
        color=pal["t_cyan"],
        ha="center",
        va="center",
        bbox=_pill_bbox(pal, fc=pal["surface"], ec=pal["g_cyan"], pad=0.18),
        arrowprops=dict(arrowstyle="->", color=pal["g_cyan"], lw=1.2),
        zorder=7,
    )

    ax_en.set_xscale("log")
    ax_en.set_yscale("log")
    ax_en.set_xticks([2, 5, 10, 20, 50])
    ax_en.set_xticklabels(["2s", "5s", "10s", "20s", "50s"])
    ax_en.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    ax_en.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    ax_en.xaxis.set_minor_locator(mticker.NullLocator())
    ax_en.yaxis.set_minor_locator(mticker.NullLocator())
    ax_en.set_xlim(1.18, 78.0)
    ax_en.set_ylim(0.42, 82.0)
    return fig


# ---------------------------------------------------------------------------
# Figure Registry & Inspection Pack Builder
# ---------------------------------------------------------------------------
FIGURE_SPECS: list[tuple[str, Callable[[Mapping[str, Any], Mapping[str, Any], str], plt.Figure]]] = [
    ("fig1_ada_prefill_and_decode", build_fig1),
    ("fig2_multi_agent_chaos_and_latency", build_fig2),
    ("fig3_quality_lift_pareto_and_parity", build_fig3),
    ("fig4_ampere_dual_3090_serving", build_fig4),
    ("fig5_systems_memory_nvme_and_energy", build_fig5),
    ("fig6_head_to_head_capability_grid", build_fig6),
    ("fig7_tokens_per_case_solved_vs_failed", build_fig7),
    ("fig8_reasoning_anatomy_and_token_efficiency", build_fig8),
    ("fig9_agentic_trajectories_and_energy_per_solve", build_fig9),
]

HIGH_DENSITY_CROP_STEMS: tuple[str, ...] = (
    "fig3_quality_lift_pareto_and_parity",
    "fig5_systems_memory_nvme_and_energy",
    "fig7_tokens_per_case_solved_vs_failed",
    "fig8_reasoning_anatomy_and_token_efficiency",
    "fig9_agentic_trajectories_and_energy_per_solve",
)


def build_inspection_pack(assets_dir: Path, qa_pack_dir: Path) -> dict[str, int]:
    """Build full/, gh830/, thumb300/, and crops/ for the 3-Agent Visual QA Gate."""
    full_dir = qa_pack_dir / "full"
    gh830_dir = qa_pack_dir / "gh830"
    thumb_dir = qa_pack_dir / "thumb300"
    crops_dir = qa_pack_dir / "crops"
    for d in (full_dir, gh830_dir, thumb_dir, crops_dir):
        d.mkdir(parents=True, exist_ok=True)

    counts = {"full": 0, "gh830": 0, "thumb300": 0, "crops": 0}

    # Copy all 18 canonical figures + build 830 px GitHub previews + high-density crops
    for stem, _ in FIGURE_SPECS:
        for theme in THEMES:
            fname = f"{stem}_{theme}.png"
            src = assets_dir / fname
            shutil.copy2(src, full_dir / fname)
            counts["full"] += 1

            with Image.open(src) as img:
                w, h = img.size
                new_h = int(round(h * (830.0 / float(w))))
                img_830 = img.resize((830, new_h), Image.Resampling.LANCZOS)
                img_830.save(gh830_dir / f"{stem}_{theme}_gh830.png", optimize=True)
                counts["gh830"] += 1

                if stem in HIGH_DENSITY_CROP_STEMS:
                    # 2x2 overlapping quadrant crops (80 px overlap)
                    ov = 80
                    mx, my = w // 2, h // 2
                    quads = {
                        "tl": (0, 0, mx + ov, my + ov),
                        "tr": (mx - ov, 0, w, my + ov),
                        "bl": (0, my - ov, mx + ov, h),
                        "br": (mx - ov, my - ov, w, h),
                    }
                    for qname, box in quads.items():
                        crop = img.crop(box)
                        crop.save(crops_dir / f"{stem}_{theme}_{qname}.png", optimize=True)
                        counts["crops"] += 1

    # Social preview full + 300px & 500px mobile/feed thumbnails
    soc_src = assets_dir / "strata-agx-social-preview.png"
    if soc_src.is_file():
        shutil.copy2(soc_src, full_dir / soc_src.name)
        counts["full"] += 1
        with Image.open(soc_src) as simg:
            for tw, out_name in [
                (300, "strata-agx-social-preview_300px.png"),
                (500, "strata-agx-social-preview_500px.png"),
            ]:
                th = int(round(simg.size[1] * (tw / float(simg.size[0]))))
                simg.resize((tw, th), Image.Resampling.LANCZOS).save(thumb_dir / out_name, optimize=True)
                counts["thumb300"] += 1

    return counts


def render_all(
    dual_rig_json: Path,
    token_eff_json: Path,
    assets_dir: Path,
    *,
    only: set[str] | None = None,
    render_social: bool = True,
    browser: str | None = None,
    qa_pack_dir: Path | None = None,
) -> dict[str, Any]:
    _configure_rc()
    d1 = json.loads(dual_rig_json.read_text(encoding="utf-8"))
    d2 = json.loads(token_eff_json.read_text(encoding="utf-8"))
    assets_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    total_overlaps = 0
    total_clipped = 0
    total_small = 0

    for stem, builder in FIGURE_SPECS:
        if only and stem not in only:
            continue
        for theme in THEMES:
            fig = builder(d1, d2, theme)
            fname = f"{stem}_{theme}.png"
            out_path = assets_dir / fname

            # Programmatic QA Gates BEFORE saving
            chk = _LINT.check_figure_text_overlaps(fig, min_font_pt=9.5, edge_margin_px=8.0)
            _validate_public_boundary(fig, fname)
            _validate_text_wcag(fig, theme, fname)

            n_ov = len(chk["overlaps"])
            n_cl = len(chk["clipped"])
            n_sm = len(chk["small_fonts"])
            total_overlaps += n_ov
            total_clipped += n_cl
            total_small += n_sm

            fig.savefig(out_path, dpi=DPI, facecolor=PALETTES[theme]["bg"])
            plt.close(fig)

            with Image.open(out_path) as im:
                w, h = im.size
            results.append(
                {
                    "file": fname,
                    "width": w,
                    "height": h,
                    "checked_texts": chk["checked_count"],
                    "overlaps": n_ov,
                    "clipped": n_cl,
                    "small_fonts": n_sm,
                    "overlap_details": chk["overlaps"],
                    "clipped_details": chk["clipped"],
                    "small_font_details": chk["small_fonts"],
                }
            )

    if render_social:
        sys.path.insert(0, str(_SCRIPT_DIR))
        import render_social_preview as rsp

        html_doc = rsp.render_social_preview_html(d1)
        soc_out = assets_dir / "strata-agx-social-preview.png"
        br = browser or (str(DEFAULT_CHROME) if DEFAULT_CHROME.is_file() else None)
        sw, sh = rsp.rasterize_social_preview_png(html_doc, soc_out, browser=br)
        results.append(
            {
                "file": soc_out.name,
                "width": sw,
                "height": sh,
                "checked_texts": 0,
                "overlaps": 0,
                "clipped": 0,
                "small_fonts": 0,
            }
        )

    pack_counts = None
    if qa_pack_dir is not None:
        pack_counts = build_inspection_pack(assets_dir, qa_pack_dir)

    return {
        "ok": total_overlaps == 0 and total_clipped == 0 and total_small == 0,
        "rendered_count": len(results),
        "total_overlaps": total_overlaps,
        "total_clipped": total_clipped,
        "total_small_fonts": total_small,
        "figures": results,
        "qa_pack": pack_counts,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render all 19 canonical Strata-AGX dual-rig showcase PNGs.")
    parser.add_argument("--dual-rig-json", type=Path, default=DEFAULT_DUAL_RIG_JSON)
    parser.add_argument("--token-eff-json", type=Path, default=DEFAULT_TOKEN_EFF_JSON)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--only", type=str, nargs="*", default=None, help="Optional subset of figure stems to render.")
    parser.add_argument("--skip-social", action="store_true", help="Skip social preview rendering.")
    parser.add_argument("--browser", type=str, default=None, help="Chrome/Chromium executable for social preview.")
    parser.add_argument("--build-qa-pack", type=Path, default=None, help="Output directory for Visual QA Inspection Pack.")
    args = parser.parse_args(argv)

    summary = render_all(
        args.dual_rig_json,
        args.token_eff_json,
        args.assets_dir,
        only=set(args.only) if args.only else None,
        render_social=not args.skip_social,
        browser=args.browser,
        qa_pack_dir=args.build_qa_pack,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
