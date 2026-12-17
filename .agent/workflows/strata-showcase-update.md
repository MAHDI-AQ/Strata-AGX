---
description: Regenerate, verify, visually inspect, and publish Strata-AGX editorial showcase charts and the 1280x640 social preview banner.
---

# Strata-AGX Showcase Update Workflow

Follow this end-to-end procedure whenever benchmark results, serving figures, or public showcase visuals change. Read `.agents/skills/strata-showcase/SKILL.md` for the full design system, color palette, and benchmark integrity rules.

## 1. Update Verified Source JSONs

1. Commit or update the verified result JSONs under `docs/results/<YYYY-MM-DD>/` (for example `docs/results/2026-12-17/wave3_summary.json`, `docs/results/2026-12-08/serving_summary.json`, and `docs/results/2026-12-08/frontier_summary.json`).
2. Confirm every entry records matched hardware, clocks, prompt lengths, concurrency, sample sizes, and exact engine commit SHAs (zero commit splicing, zero metric substitution).

## 2. Regenerate the 3 Dual-Theme Showcase Figures (`6` PNGs)

Run `publish_scorecard.py` in `--showcase --showcase-only` mode so only the `6` editorial `@2x` (`2400 px` wide) PNGs are written and legacy SVGs stay removed:

```bash
python3 terminal/benchmarks/eval_harness/publish_scorecard.py \
  --wave3-summary docs/results/2026-12-17/wave3_summary.json \
  --serving-summary docs/results/2026-12-08/serving_summary.json \
  --frontier-summary docs/results/2026-12-08/frontier_summary.json \
  --out-dir docs/assets \
  --showcase --showcase-only
```

Outputs updated in `docs/assets/`:
- `serving_prefill_and_bursts_dark.png` & `serving_prefill_and_bursts_light.png`
- `serving_decode_and_footprint_dark.png` & `serving_decode_and_footprint_light.png`
- `verified_quality_and_capability_dark.png` & `verified_quality_and_capability_light.png`

## 3. Regenerate the Flat `1280×640` Social Preview Banner

Run `render_social_preview.py` against the same summary JSON:

```bash
python3 terminal/benchmarks/eval_harness/render_social_preview.py \
  --summary docs/results/2026-12-17/wave3_summary.json \
  --out docs/assets/strata-agx-social-preview.png
```

In environments without a headless Chromium/Chrome/Edge binary, validate the generated HTML and banned-string gate with:

```bash
python3 terminal/benchmarks/eval_harness/render_social_preview.py \
  --summary docs/results/2026-12-17/wave3_summary.json \
  --html-only --html-out /tmp/strata_social_preview.html
```

## 4. Sync `README.md`, `docs/BENCHMARKS.md`, and `docs/SETTINGS.md`

1. Update standalone per-model tables and the matched Head-to-Head comparison table in `README.md` and `docs/BENCHMARKS.md` so every number, `correct/total` count, `scored` total, and disclosed negative delta matches the source JSON exactly.
2. If any `STRATA_*` flag changed, regenerate and verify `docs/SETTINGS.md` via `python3 tools/settings_register.py --docs`.

## 5. Run Automated Verification Gates

All three commands must exit `0`:

```bash
python3 -m pytest terminal/tests/benchmarks/test_publish_scorecard.py
python3 tools/settings_register.py --check
python3 tools/check --only docs
```

## 6. Mandatory Visual Inspection of Every Rendered PNG

Visually inspect **all `7` PNGs** (`6` dark/light chart PNGs + `docs/assets/strata-agx-social-preview.png`) before committing:

- Confirm dimensions (`2400×H` for charts, `1280×640` for the social preview).
- Confirm crisp dark (`#0F141A`) and light (`#FAFBFD`) contrast and visible legend swatches.
- Confirm zero overlapping labels, zero clipped margins, and explicit axis ticks/thresholds.
- Confirm `strata-agx-social-preview.png` uses flat `0°` geometry and stays readable at `300 px` thumbnail width.

## 7. Adversarial Copy, Math & Public-Boundary Audit

1. Independently recompute every headline speedup (`agx / safe_vanilla`) from the source JSON; reject any ratio computed against a VRAM-failing arm.
2. Check that every negative delta and safety failure is honestly disclosed.
3. Audit all added/modified files to confirm zero private hostnames, IPs, local paths, or internal jargon leaked into the public repository.

## 8. CI-Gated Promotion & GitHub Social Preview Upload

1. Commit cleanly on a dedicated branch (`git status` clean) and push.
2. Wait for all GitHub Actions CI checks to pass green, then merge/fast-forward `main`.
3. Complete the manual 2-click OpenGraph upload in GitHub **Settings -> General -> Social preview -> Edit -> Upload an image...** using `docs/assets/strata-agx-social-preview.png`.
