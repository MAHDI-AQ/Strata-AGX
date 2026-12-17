---
name: strata-showcase
description: "Editorial AI-lab showcase charts, README/BENCHMARKS figures, and flat 1280x640 social preview generation and audit playbook for Strata-AGX."
version: 1.0.0
---

# Strata-AGX Public Showcase & Social Preview Playbook

Self-contained engineering playbook for regenerating, verifying, and auditing the public Strata-AGX benchmark figures (`6` editorial PNGs across `3` dual-theme figures) and the flat `1280×640` repository social preview banner.

---

## 1. Single Source of Truth (Data-Driven Only)

Every metric published in `README.md`, `docs/BENCHMARKS.md`, the showcase charts, and the social preview banner MUST flow from committed JSON result files under `docs/results/<date>/`:

- Primary serving & paired-parity summary: `docs/results/2026-12-17/wave3_summary.json`
- Multi-model serving & 5-domain frontier summaries: `docs/results/2026-12-08/serving_summary.json`, `docs/results/2026-12-08/frontier_summary.json`, `docs/results/2026-12-08/sources.json`
- Showcase chart renderer: `terminal/benchmarks/eval_harness/showcase_charts.py` (orchestrated via `terminal/benchmarks/eval_harness/publish_scorecard.py`)
- Social preview renderer: `terminal/benchmarks/eval_harness/render_social_preview.py`
- Automated regression suite: `terminal/tests/benchmarks/test_publish_scorecard.py`

Never hand-edit rendered PNGs or paste unverified numbers directly into prose or chart templates. Update the JSON source files first, regenerate deterministically, and audit the outputs.

---

## 2. Editorial AI-Lab Design System

All showcase charts share one locked visual system defined in `PALETTES` inside `terminal/benchmarks/eval_harness/showcase_charts.py`:

### Canvas & Surface Tokens

| Token | Dark Theme (`#gh-dark-mode-only`) | Light Theme (`#gh-light-mode-only`) | Usage |
| --- | --- | --- | --- |
| `bg` | `#0F141A` | `#FAFBFD` | Outer figure canvas |
| `surface` | `#161D26` | `#FFFFFF` | Panel background |
| `surface_alt` | `#121820` | `#F3F6FA` | Secondary band / header strip |
| `border` | `#263140` | `#D8E0EA` | `1px` crisp hairline borders |
| `grid` | `#212B38` | `#E5EAF1` | Subtle chart gridlines |
| `text` | `#E6EDF3` | `#0F172A` | Primary headings & figures |
| `muted` | `#8B98A9` | `#475569` | Axis labels, subtitles, footnotes |

### Locked Per-Model Semantic Palette

One color means one thing across every figure — never reassign colors between charts:

| Series / Meaning | Dark Hex | Light Hex |
| --- | --- | --- |
| `Qwen4-35B-A3B` (`Strata-AGX`) | `#10B981` (Emerald) | `#059669` |
| `Qwen3.8-Flash-Next` (`Strata-AGX`) | `#3B82F6` (Royal Blue) | `#2563EB` |
| `Upstream Vanilla` comparator | `#64748B` (Slate, line `#7C8BA1`) | `#94A3B8` (line `#64748B`) |
| Disclosed negative delta / VRAM safety-floor fail | `#F43F5E` (Crimson) | `#E11D48` |
| Caution / secondary threshold | `#F59E0B` (Amber) | `#D97706` |

### Layout, Typography & Axis Discipline

- **Resolution:** Logical canvas width `1200 px` rendered at `@2x` (`--force-device-scale-factor=2`) -> exact **`2400 px` width** PNGs (`height >= 1200 px`).
- **Chrome:** Flat `1px` hairline borders, `font-variant-numeric: tabular-nums`, clean sans/mono typography, zero decorative glassmorphism, zero drop-shadow clutter.
- **True Mathematical Axes:**
  - Prompt-length curves use a true `log2` X-axis (`4K` through `320K`) with explicit tick marks.
  - Throughput, latency, and delta charts use explicit axis bounds, visible zero/reference lines, and true `log10` or linear scaling labeled clearly on the axis.
  - Hardware safety thresholds (e.g., `600 MiB` minimum free VRAM floor) are drawn explicitly and labeled.
- **Zero Overlapping Labels & Visible Legend Swatches:** Every plotted series must have a visible legend swatch in both dark and light PNGs, and no bar value, tick label, callout, or legend item may collide or clip at any edge.

---

## 3. Three-Figure README & BENCHMARKS Architecture (`6` PNGs)

The public documentation uses exactly **3 dual-theme editorial figures** (`6` PNGs total under `docs/assets/`):

| # | Stem (`docs/assets/<stem>_{dark,light}.png`) | Contents |
| --- | --- | --- |
| 1 | `serving_prefill_and_bursts` | True `log2` cold prompt-processing curve (`4K–320K`) + `16`-agent shared-prefix & concurrent burst latency/speedup bars. |
| 2 | `serving_decode_and_footprint` | Multi-user decode throughput ladder (`c=1..16`, `128`-tok & `512`-tok) + system footprint (minimum free VRAM across `4` GPUs with `600 MiB` floor, host RAM, boot time). |
| 3 | `verified_quality_and_capability` | Paired accuracy parity deltas (`Strata-AGX` vs. `Upstream Vanilla`, including disclosed negative deltas) + `5`-domain matched capability scorecard + `KL = 0.0` / `0` sanitizer faults strip. |

### GitHub Dark/Light Embedding Pattern

Embed each pair consecutively using GitHub's native theme fragments so visitors automatically see the right canvas:

```markdown
![Figure Title](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_bursts_dark.png#gh-dark-mode-only)![Figure Title](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_bursts_light.png#gh-light-mode-only)
```

Keep superseded legacy SVGs and redundant welcome banners removed; `terminal/tests/benchmarks/test_publish_scorecard.py` asserts they stay deleted.

---

## 4. Flat `0°` Huge-Text `1280×640` Social Preview Spec

The repository OpenGraph / link-preview card lives at `docs/assets/strata-agx-social-preview.png` and is generated reproducibly by `terminal/benchmarks/eval_harness/render_social_preview.py`.

### Design Contract (Billboard Legibility at `300 px` Mobile Width)

Because GitHub, LinkedIn, X, Slack, Discord, and WhatsApp shrink social cards down to `300–500 px` wide, every element follows strict billboard rules:

- **Dimensions:** Exact `1280 × 640 px` (`2:1` aspect ratio, `--force-device-scale-factor=1`).
- **Flat `0°` Geometry Only:** Zero tilted/rotated cards (`rotate(...)` and `perspective(...)` are forbidden), zero stacked SaaS badge rows, zero tiny multi-column micro-tables.
- **Safe-Zone Margins:** Keep all typography and the `2×2` metric card grid cleanly inside outer margins (`>= 44 px` top/bottom, `>= 64 px` left/right) so rounded or edge-cropped link containers never clip text or card accents.
- **Header Band:**
  - Left: uppercase Emerald eyebrow (`MULTI-GPU ADA INFERENCE ENGINE`), massive `Strata-AGX` wordmark (`~86 px`, bold `900`, `AGX` in Emerald -> Sky gradient), and a crisp one-line subtitle (`Multi-agent LLM serving with exact logit parity`).
  - Right: single dark hardware pill (`4× RTX 4090 · Qwen4 & Qwen3.8`, `white-space: nowrap`).
- **`2×2` Flat Metric Grid (`4` Cards):**
  - Each card carries a crisp `3px` top accent bar (Emerald on top-left & bottom-right; Sky/Blue on top-right & bottom-left), an uppercase muted label, a massive tabular-numeral hero value (`~58–62 px`) paired with a bold accent callout (`~36–38 px`), and a single plain-English footer line (`~20 px`):
    1. **131K COLD PREFILL:** cold prefill `tok/s` + safe-comparator speedup (`vs Vanilla · TTFT`).
    2. **16-AGENT SHARED PREFIX:** wall speedup + wall time (`eff tok/s · cold burst speedup`).
    3. **16-AGENT DECODE:** aggregate `512`-tok decode `tok/s` + safe-comparator speedup (`128`-tok speedup · median ITL).
    4. **VERIFIED PARITY:** `KL = 0.0` + Needle gate (`Coding · LiveBench · MRCR`).
- **Honest Safe-Comparator Ratios Only:** Every speedup multiplier MUST compare against a safe, passing Vanilla configuration (e.g., `2.24×` vs. Vanilla `320K` at `131K` cold prefill — never headline ratios against an out-of-VRAM failing run).
- **Deterministic Headless Render:** Always pass an isolated temporary `--user-data-dir` to Chromium/Chrome/Edge so active desktop browser sessions never hijack `--screenshot`, and assert both the PNG magic bytes and exact `(1280, 640)` pixel dimensions after rendering.

---

## 5. Benchmark Integrity & Anti-Slop Checklist

Run every item below before committing any showcase update:

1. **Zero Commit Splicing or Sample-Split Mismatch:** Never mix metrics from different engine commits or unequal sample sizes into one column or delta without explicit disclosure.
2. **Zero Metric Substitution:** Never fill a missing cell with an unrelated metric (`KL = 0.0`, VRAM, temperature, or a subset score). Benchmark the missing arm honestly or mark it unmeasured.
3. **Exact `correct/total` vs. `scored` Labeling:** Always label exact `correct/total` fractions for individual accuracy benchmarks and use `scored` for aggregate multi-suite sample totals (e.g., `5,511 scored`).
4. **Disclose Regressions & Failing Gates:** Negative paired accuracy deltas (e.g., `-4.00 pp` on LiveCodeBench Lite) and hardware safety-floor failures (`132 MiB < 600 MiB` floor) must remain explicitly disclosed in Crimson — never hidden behind green indicators.
5. **Matched Harness, Context & Concurrency:** Vanilla vs. Strata-AGX and cross-model rows must use identical eval harnesses, token caps, prompt lengths (`128` vs. `512` tok), and concurrency (`c=4` vs. `c=16`).
6. **Separate-Table Rule in Prose Docs:** Give each served model its own standalone `Upstream Vanilla` vs. `Strata-AGX` table, followed by a Head-to-Head table containing **only** benchmarks measured identically on both models (zero empty `—` cells).
7. **Visitor Clarity & Automated Banned-String Gate:** Every visible label must make sense to a first-time external reader with zero internal context. Remove internal campaign/tier labels, private hostnames or paths, raw `.json` file paths, and unexplained abbreviations. `validate_no_banned_strings()` in `terminal/benchmarks/eval_harness/showcase_charts.py` fails closed on both the showcase charts and the social preview.
8. **Canonical Model Naming:** Always write `Qwen4` and `Qwen3.8` in full (never shorten `Qwen4` to a two-character label that collides with 4-bit quantization).

---

## 6. Mandatory Visual Inspection & Adversarial Critic Gate

Automated tests alone cannot catch clipped text, subtle contrast faults, or misaligned axes. Before opening a PR or merging to `main`:

1. **Visually inspect ALL `7` PNGs:**
   - `docs/assets/serving_prefill_and_bursts_dark.png` & `_light.png`
   - `docs/assets/serving_decode_and_footprint_dark.png` & `_light.png`
   - `docs/assets/verified_quality_and_capability_dark.png` & `_light.png`
   - `docs/assets/strata-agx-social-preview.png`
   Check contrast, legend swatch colors, zero label collisions, clean axis ticks, and verify the social preview remains legible when scaled down to `300 px` wide.
2. **Adversarial Critic Check:**
   - Recompute every headline speedup (`agx / safe_vanilla`) directly from the source JSON.
   - Cross-check every number across `README.md`, `docs/BENCHMARKS.md`, the `6` chart PNGs, and the social preview for zero drift.
   - Verify `python3 -m pytest terminal/tests/benchmarks/test_publish_scorecard.py`, `python3 tools/settings_register.py --check`, and `python3 tools/check --only docs` all exit `0`.

---

## 7. Publishing GitHub OpenGraph (`og:image`) — Required 2-Click Step

GitHub ignores PNG files inside repository directories when building OpenGraph link cards for LinkedIn, X, Slack, Discord, and WhatsApp, and provides **no API** to update the repository social preview.

After merging the updated `docs/assets/strata-agx-social-preview.png` to `main`:

1. Open the repository **Settings -> General -> Social preview -> Edit -> Upload an image...**
2. Upload the committed `docs/assets/strata-agx-social-preview.png` (`1280×640`).
3. *(Optional)* Refresh cached external link cards via LinkedIn Post Inspector or X Card Validator.
