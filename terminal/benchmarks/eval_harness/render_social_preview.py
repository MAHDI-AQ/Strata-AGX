#!/usr/bin/env python3
"""Reproducible flat 0-degree 1280x640 OpenGraph social preview generator for Strata-AGX.

Reads verified public benchmark metrics from `docs/results/2026-12-21/dual_rig_showcase_summary.json`
(or a user-supplied JSON file), enforces the pre-render banned-string integrity gate,
and renders a crisp 1280x640 billboard PNG via headless Chromium/Chrome/Edge with an
isolated `--user-data-dir` (or emits HTML via `--html-only` for browser-free checks).
"""
from __future__ import annotations

import argparse
import html as _html
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from benchmarks.eval_harness.showcase_charts import (
        find_headless_browser,
        validate_no_banned_strings,
    )
except ImportError:
    from showcase_charts import (  # type: ignore[no-redef]
        find_headless_browser,
        validate_no_banned_strings,
    )

SOCIAL_WIDTH = 1280
SOCIAL_HEIGHT = 640
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SUMMARY_PATH = _REPO_ROOT / "docs" / "results" / "2026-12-21" / "dual_rig_showcase_summary.json"
DEFAULT_OUT_PATH = _REPO_ROOT / "docs" / "assets" / "strata-agx-social-preview.png"

DEFAULT_EYEBROW = "MULTI-GPU LLM INFERENCE ENGINE"
DEFAULT_TITLE_PREFIX = "Strata-"
DEFAULT_TITLE_ACCENT = "AGX"
DEFAULT_SUBTITLE = "Ada & Ampere multi-agent serving · 512K context · Verified parity"
DEFAULT_HARDWARE_BADGE = "4× RTX 4090 & 2× RTX 3090 · Qwen4"


def _round_dec(val: float | int, places: int = 1) -> Decimal:
    q = Decimal("1") if places <= 0 else Decimal("1." + "0" * places)
    return Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)


def _fmt_num(val: float | int, places: int = 1) -> str:
    return f"{_round_dec(val, places)}"


def _fmt_pct(val: float | int, places: int = 1) -> str:
    d = _round_dec(val, places)
    s = f"{d}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return f"{s}%"


def _find_prefill_rung(summary: Mapping[str, Any], label: str = "131K") -> Mapping[str, Any]:
    curve = summary.get("prefill_curve_qwen4")
    if not isinstance(curve, Sequence):
        raise ValueError("Missing 'prefill_curve_qwen4' array in summary JSON")
    for row in curve:
        if isinstance(row, Mapping) and str(row.get("label", "")).upper() == label.upper():
            return row
    raise ValueError(f"Missing {label!r} entry in 'prefill_curve_qwen4'")


def _extract_dual_rig_metrics(summary: Mapping[str, Any]) -> dict[str, str]:
    """Derive 4 dual-rig billboard card metrics strictly from dual_rig_showcase_summary.json."""
    rigs = summary["rigs"]
    ada_p1 = rigs["ada"]["phase1"]
    ada_p3 = rigs["ada"]["phase3"]
    amp_p1 = rigs["ampere"]["phase1"]

    # Card 1: 16-Agent Decode (Ada IQ3_XXS vs Vanilla IQ3_XXS)
    agx_c16 = float(ada_p1["A-I1"]["b2_decode_512"]["c=16"]["agg_tok_s"])
    van_c16 = float(ada_p1["A-V1"]["b2_decode_512"]["c=16"]["agg_tok_s"])
    agx_itl_p95 = float(ada_p1["A-I1"]["b2_decode_512"]["c=16"]["itl_p95_ms"])
    dec_ratio = agx_c16 / van_c16

    # Card 2: 64K Cold Prefill / 512K Context (Ada IQ3_XXS vs Vanilla IQ3_XXS)
    agx_64k = float(ada_p1["A-I1"]["b1_cold_prefill"]["rungs"]["64K"]["http_tok_s"])
    van_64k = float(ada_p1["A-V1"]["b1_cold_prefill"]["rungs"]["64K"]["http_tok_s"])
    prefill_ratio = agx_64k / van_64k

    # Card 3: Terminal-Bench 2.0 (Ada IQ3_XXS vs Vanilla IQ3_XXS)
    tb_agx = ada_p3["A-I1"]["harbor_tb2"]
    tb_van = ada_p3["A-V1"]["harbor_tb2"]
    tb_agx_pct = float(tb_agx["pass_rate"]) * 100.0
    tb_van_pct = float(tb_van["pass_rate"]) * 100.0
    tb_delta_pp = tb_agx_pct - tb_van_pct
    tb_passed = int(tb_agx["passed"])
    tb_n = int(tb_agx["n"])

    # Card 4: Dual RTX 3090 (Ampere M-I3 vs Vanilla M-V2)
    amp_c4 = float(amp_p1["M-I3"]["b2_decode_512"]["c=4"]["agg_tok_s"])
    amp_van_c4 = float(amp_p1["M-V2"]["b2_decode_512"]["c=4"]["agg_tok_s"])
    amp_itl = float(amp_p1["M-I3"]["b2_decode_512"]["c=4"]["itl_p50_ms"])
    amp_480k = float(amp_p1["M-I3"]["b1_cold_prefill"]["rungs"]["480K"]["http_tok_s"])
    amp_ratio = amp_c4 / amp_van_c4

    return {
        "decode_label": "16-AGENT DECODE (4×4090)",
        "decode_value": f"{int(_round_dec(agx_c16, 0)):,}",
        "decode_unit": "tok/s",
        "decode_callout": f"{_fmt_num(dec_ratio, 2)}×",
        "decode_footer": f"vs {int(_round_dec(van_c16, 0)):,} Vanilla · {_fmt_num(agx_itl_p95, 1)} ms ITL p95",
        "prefill_label": "64K PREFILL · 512K CTX",
        "prefill_value": f"{_fmt_num(agx_64k / 1000.0, 1)}K",
        "prefill_unit": "tok/s",
        "prefill_callout": f"{_fmt_num(prefill_ratio, 2)}×",
        "prefill_footer": f"vs {_fmt_num(van_64k / 1000.0, 1)}K Vanilla · 0% cache · 512K safe",
        "tb_label": "TERMINAL-BENCH 2.0",
        "tb_value": f"{_fmt_num(tb_agx_pct, 1)}%",
        "tb_unit": "",
        "tb_callout": f"+{int(_round_dec(tb_delta_pp, 0))} pp",
        "tb_footer": f"{tb_passed}/{tb_n} Docker tasks vs {int(tb_van['passed'])}/{int(tb_van['n'])} Vanilla",
        "ampere_label": "DUAL RTX 3090 (2×3090)",
        "ampere_value": f"{int(_round_dec(amp_c4, 0)):,}",
        "ampere_unit": "tok/s",
        "ampere_callout": f"{_fmt_num(amp_ratio, 2)}×",
        "ampere_footer": f"vs {int(_round_dec(amp_van_c4, 0)):,} Vanilla · {_fmt_num(amp_itl, 1)} ms ITL p50 · {_fmt_num(amp_480k / 1000.0, 1)}K @ 480K",
    }


def extract_social_preview_metrics(summary: Mapping[str, Any]) -> dict[str, str]:
    """Derive all 4 billboard card metrics strictly from verified summary JSON fields."""
    if str(summary.get("schema_version", "")).startswith("dual-rig-showcase-summary"):
        return _extract_dual_rig_metrics(summary)

    p131 = _find_prefill_rung(summary, "131K")
    agx_131k = float(p131["agx_tok_s"])
    van_131k = float(p131["vanilla_320k_tok_s"])
    ttft_131k_s = float(p131["agx_ttft_ms"]) / 1000.0
    speedup_131k = float(p131.get("speedup_vs_vanilla_320k") or (agx_131k / van_131k))

    bl = summary.get("bursts_and_latency")
    bs = summary.get("burst_speedups_vs_vanilla_320k")
    if not isinstance(bl, Mapping) or not isinstance(bs, Mapping):
        raise ValueError("Missing 'bursts_and_latency' or 'burst_speedups_vs_vanilla_320k' in summary JSON")
    shared_wall_s = float(bl["qwen4_shared_prefix_c16_s"])
    shared_eff_k = float(bl["qwen4_shared_prefix_eff_tok_s"]) / 1000.0
    shared_speedup = float(bs["shared_prefix_c16_wall_speedup"])
    cold_burst_speedup = float(bs["burst_c16_8k_wall_speedup"])

    dec = summary.get("decode_ladder_qwen4")
    if not isinstance(dec, Mapping):
        raise ValueError("Missing 'decode_ladder_qwen4' in summary JSON")
    dec_agx = dec["agx"]
    dec_van = dec["vanilla_320k"]
    dec_full = dec["agx_full"]
    c16_512_agx = float(dec_agx["c16_512"])
    c16_512_van = float(dec_van["c16_512"])
    c16_128_agx = float(dec_agx["c16_128"])
    c16_128_van = float(dec_van["c16_128"])
    c16_512_ratio = c16_512_agx / c16_512_van
    c16_128_ratio = c16_128_agx / c16_128_van
    c16_itl_ms = float(dec_full["c16_128"]["itl_p50_ms"])

    qual = summary.get("quality_qwen4")
    if not isinstance(qual, Mapping):
        raise ValueError("Missing 'quality_qwen4' in summary JSON")
    kl_mean = float(qual["kl_mean"])
    needle = str(qual["needle_gate"])
    he_pct = _fmt_pct(float(qual["humaneval_plus"]["agx_pct"]))
    lb_pct = _fmt_pct(float(qual["livebench_reasoning"]["agx_pct"]))
    mrcr_pct = _fmt_pct(float(qual["mrcr_400k"]["agx_pct"]))

    return {
        "prefill_label": "131K COLD PREFILL",
        "prefill_value": f"{_fmt_num(agx_131k / 1000.0, 1)}K",
        "prefill_unit": "tok/s",
        "prefill_callout": f"{_fmt_num(speedup_131k, 2)}×",
        "prefill_footer": f"vs {_fmt_num(van_131k / 1000.0, 1)}K Vanilla · {_fmt_num(ttft_131k_s, 2)} s TTFT",
        "shared_label": "16-AGENT SHARED PREFIX",
        "shared_value": f"{_fmt_num(shared_speedup, 1)}×",
        "shared_unit": "faster",
        "shared_callout": f"{_fmt_num(shared_wall_s, 2)} s",
        "shared_footer": f"{_fmt_num(shared_eff_k, 1)}K eff tok/s · {_fmt_num(cold_burst_speedup, 2)}× cold bursts",
        "decode_label": "16-AGENT DECODE",
        "decode_value": f"{int(_round_dec(c16_512_agx, 0)):,}",
        "decode_unit": "tok/s",
        "decode_callout": f"{_fmt_num(c16_512_ratio, 2)}×",
        "decode_footer": f"{_fmt_num(c16_128_ratio, 2)}× at 128 tok · {_fmt_num(c16_itl_ms, 1)} ms ITL",
        "parity_label": "VERIFIED PARITY",
        "parity_value": f"KL = {kl_mean:.1f}",
        "parity_unit": "",
        "parity_callout": f"{needle} Needle",
        "parity_footer": f"Coding {he_pct} · LiveBench {lb_pct} · MRCR {mrcr_pct}",
    }


def render_social_preview_html(
    summary: Mapping[str, Any],
    *,
    eyebrow: str = DEFAULT_EYEBROW,
    title_prefix: str = DEFAULT_TITLE_PREFIX,
    title_accent: str = DEFAULT_TITLE_ACCENT,
    subtitle: str = DEFAULT_SUBTITLE,
    hardware_badge: str = DEFAULT_HARDWARE_BADGE,
) -> str:
    """Build the flat 0-degree 1280x640 HTML document and enforce the banned-string gate."""
    m = extract_social_preview_metrics(summary)
    e = _html.escape

    if "ampere_label" in m:
        cards = [
            ("emerald", m["decode_label"], m["decode_value"], m["decode_unit"], m["decode_callout"], m["decode_footer"]),
            ("sky", m["prefill_label"], m["prefill_value"], m["prefill_unit"], m["prefill_callout"], m["prefill_footer"]),
            ("emerald", m["tb_label"], m["tb_value"], m["tb_unit"], m["tb_callout"], m["tb_footer"]),
            ("amber", m["ampere_label"], m["ampere_value"], m["ampere_unit"], m["ampere_callout"], m["ampere_footer"]),
        ]
    else:
        cards = [
            ("emerald", m["prefill_label"], m["prefill_value"], m["prefill_unit"], m["prefill_callout"], m["prefill_footer"]),
            ("sky", m["shared_label"], m["shared_value"], m["shared_unit"], m["shared_callout"], m["shared_footer"]),
            ("sky", m["decode_label"], m["decode_value"], m["decode_unit"], m["decode_callout"], m["decode_footer"]),
            ("emerald", m["parity_label"], m["parity_value"], m["parity_unit"], m["parity_callout"], m["parity_footer"]),
        ]

    card_html_parts: list[str] = []
    for accent, label, value, unit, callout, footer in cards:
        unit_span = f'<span class="unit">{e(unit)}</span>' if unit else ""
        callout_cls = f"callout {accent}"
        card_html_parts.append(
            f"""      <section class="card accent-{accent}">
        <div class="card-label">{e(label)}</div>
        <div class="card-main">
          <div class="hero-group"><span class="hero">{e(value)}</span>{unit_span}</div>
          <div class="{callout_cls}">{e(callout)}</div>
        </div>
        <div class="card-footer">{e(footer)}</div>
      </section>"""
        )

    cards_markup = "\n".join(card_html_parts)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width={SOCIAL_WIDTH}, initial-scale=1" />
<title>{e(title_prefix + title_accent)} Social Preview</title>
<style>
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  html, body {{
    width: {SOCIAL_WIDTH}px;
    height: {SOCIAL_HEIGHT}px;
    overflow: hidden;
    background: #070D14;
    color: #E6EDF3;
    font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}
  .canvas {{
    position: relative;
    width: {SOCIAL_WIDTH}px;
    height: {SOCIAL_HEIGHT}px;
    padding: 48px 56px 48px 56px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background:
      radial-gradient(640px 420px at 8% 10%, rgba(16, 185, 129, 0.20), transparent 72%),
      radial-gradient(680px 440px at 94% 88%, rgba(14, 165, 233, 0.20), transparent 74%),
      linear-gradient(135deg, #081018 0%, #0A131E 54%, #0A1624 100%);
  }}
  .canvas::before {{
    content: "";
    position: absolute;
    inset: 0;
    background-image:
      linear-gradient(to right, rgba(148, 163, 184, 0.055) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(148, 163, 184, 0.055) 1px, transparent 1px);
    background-size: 46px 46px;
    pointer-events: none;
  }}
  .header {{
    position: relative;
    z-index: 1;
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 24px;
  }}
  .brand-col {{
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .eyebrow {{
    font-size: 19px;
    font-weight: 700;
    letter-spacing: 0.16em;
    color: #22C58B;
    text-transform: uppercase;
    line-height: 1.2;
  }}
  .title {{
    font-size: 84px;
    font-weight: 900;
    letter-spacing: -0.028em;
    line-height: 1.02;
    color: #FFFFFF;
  }}
  .title-accent {{
    background: linear-gradient(90deg, #10B981 0%, #1CC7B2 45%, #38BDF8 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
  }}
  .subtitle {{
    margin-top: 4px;
    font-size: 24px;
    font-weight: 500;
    color: #CBD5E1;
    letter-spacing: -0.005em;
    line-height: 1.25;
    white-space: nowrap;
  }}
  .hw-pill {{
    margin-top: 4px;
    padding: 14px 24px;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.28);
    background: rgba(15, 23, 36, 0.78);
    font-size: 22px;
    font-weight: 600;
    color: #E6EDF3;
    white-space: nowrap;
    letter-spacing: -0.005em;
  }}
  .grid {{
    position: relative;
    z-index: 1;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px 24px;
  }}
  .card {{
    position: relative;
    overflow: hidden;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(14, 22, 35, 0.90);
    padding: 22px 28px 20px 28px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 174px;
  }}
  .card::before {{
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3.5px;
  }}
  .card.accent-emerald::before {{
    background: linear-gradient(90deg, #10B981 0%, #34D399 100%);
  }}
  .card.accent-sky::before {{
    background: linear-gradient(90deg, #0EA5E9 0%, #38BDF8 100%);
  }}
  .card.accent-amber::before {{
    background: linear-gradient(90deg, #F59E0B 0%, #FBBF24 100%);
  }}
  .card-label {{
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #94A3B8;
    line-height: 1.2;
  }}
  .card-main {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 14px;
    margin: 8px 0 6px 0;
  }}
  .hero-group {{
    display: flex;
    align-items: baseline;
    gap: 8px;
    white-space: nowrap;
  }}
  .hero {{
    font-size: 58px;
    font-weight: 900;
    line-height: 1.0;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    font-variant-numeric: tabular-nums;
  }}
  .unit {{
    font-size: 27px;
    font-weight: 600;
    color: #CBD5E1;
    letter-spacing: -0.01em;
  }}
  .callout {{
    font-size: 36px;
    font-weight: 800;
    line-height: 1.05;
    letter-spacing: -0.015em;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }}
  .callout.emerald {{
    color: #22C58B;
  }}
  .callout.sky {{
    color: #38BDF8;
  }}
  .callout.amber {{
    color: #FBBF24;
  }}
  .card-footer {{
    font-size: 20px;
    font-weight: 500;
    color: #CBD5E1;
    line-height: 1.25;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }}
</style>
</head>
<body>
  <main class="canvas">
    <header class="header">
      <div class="brand-col">
        <div class="eyebrow">{e(eyebrow)}</div>
        <h1 class="title">{e(title_prefix)}<span class="title-accent">{e(title_accent)}</span></h1>
        <p class="subtitle">{e(subtitle)}</p>
      </div>
      <div class="hw-pill">{e(hardware_badge)}</div>
    </header>
    <div class="grid">
{cards_markup}
    </div>
  </main>
</body>
</html>
"""
    validate_no_banned_strings(doc, context="social_preview")
    return doc


def verify_png_dimensions(png_path: Path, expected: tuple[int, int] = (SOCIAL_WIDTH, SOCIAL_HEIGHT)) -> tuple[int, int]:
    """Validate PNG magic signature and exact (width, height) pixel dimensions."""
    raw = png_path.read_bytes()
    if len(raw) < 24 or raw[:8] != PNG_MAGIC:
        raise ValueError(f"Invalid PNG header in {png_path}")
    dims = struct.unpack(">II", raw[16:24])
    if dims != expected:
        raise ValueError(f"Unexpected PNG dimensions in {png_path}: {dims} != {expected}")
    return dims


def rasterize_social_preview_png(
    html_doc: str,
    out_png: Path,
    *,
    browser: str | None = None,
) -> tuple[int, int]:
    """Render social preview HTML to a 1280x640 PNG using an isolated browser profile."""
    validate_no_banned_strings(html_doc, context="social_preview")
    exe = browser or find_headless_browser()
    if not exe:
        raise RuntimeError(
            "No Chromium/Chrome/Edge headless browser found. "
            "Pass --browser PATH or use --html-only in browser-free environments."
        )
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="strata_social_preview_"))
    try:
        profile_dir = tmp_dir / "profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        html_path = tmp_dir / "social_preview.html"
        html_path.write_text(html_doc, encoding="utf-8", newline="\n")
        cmd = [
            exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            f"--window-size={SOCIAL_WIDTH},{SOCIAL_HEIGHT}",
            f"--user-data-dir={profile_dir}",
            f"--screenshot={out_png}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, timeout=45, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return verify_png_dimensions(out_png, (SOCIAL_WIDTH, SOCIAL_HEIGHT))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render the flat 0-degree 1280x640 Strata-AGX social preview banner from verified JSON metrics."
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="Verified benchmark summary JSON (default: docs/results/2026-12-21/dual_rig_showcase_summary.json)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output PNG path (default: docs/assets/strata-agx-social-preview.png)",
    )
    parser.add_argument(
        "--html-only",
        action="store_true",
        help="Emit validated HTML without launching a headless browser.",
    )
    parser.add_argument(
        "--html-out",
        type=Path,
        default=None,
        help="Optional HTML output path (defaults to --out with .html suffix when --html-only is set; '-' for stdout).",
    )
    parser.add_argument("--browser", type=str, default=None, help="Explicit Chrome/Chromium/Edge binary path.")
    parser.add_argument("--eyebrow", type=str, default=DEFAULT_EYEBROW, help="Header eyebrow text.")
    parser.add_argument("--title-prefix", type=str, default=DEFAULT_TITLE_PREFIX, help="Title prefix text.")
    parser.add_argument("--title-accent", type=str, default=DEFAULT_TITLE_ACCENT, help="Gradient title suffix.")
    parser.add_argument("--subtitle", type=str, default=DEFAULT_SUBTITLE, help="Header subtitle text.")
    parser.add_argument("--hardware-badge", type=str, default=DEFAULT_HARDWARE_BADGE, help="Top-right hardware badge.")
    args = parser.parse_args(argv)

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    html_doc = render_social_preview_html(
        summary,
        eyebrow=args.eyebrow,
        title_prefix=args.title_prefix,
        title_accent=args.title_accent,
        subtitle=args.subtitle,
        hardware_badge=args.hardware_badge,
    )

    if args.html_only or args.html_out is not None:
        html_target = args.html_out
        if html_target is None:
            html_target = args.out.with_suffix(".html")
        if str(html_target) == "-":
            sys.stdout.write(html_doc)
        else:
            html_target.parent.mkdir(parents=True, exist_ok=True)
            html_target.write_text(html_doc, encoding="utf-8", newline="\n")
        if args.html_only:
            if str(html_target) != "-":
                print(json.dumps({"html": str(html_target), "size": [SOCIAL_WIDTH, SOCIAL_HEIGHT]}, indent=2))
            return 0

    dims = rasterize_social_preview_png(html_doc, args.out, browser=args.browser)
    print(json.dumps({"png": str(args.out), "width": dims[0], "height": dims[1]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
