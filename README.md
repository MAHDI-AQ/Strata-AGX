<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata-AGX" width="340">
  </picture>
</p>

<h2 align="center">Strata-AGX: Ada Generation eXtended</h2>

<p align="center">
  High-throughput Linux inference fork of <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> engineered for NVIDIA Ada Lovelace (<code>sm_89</code> / 4× RTX 4090) — <em>not</em> NVIDIA Jetson Orin AGX.
</p>

<p align="center">
  <a href="#highlights">Highlights</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#safety-and-verification">Safety</a> ·
  <a href="#quickstart">Quickstart</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/MAHDI-AQ/Strata-AGX" alt="MIT license"></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/sm__89_Verified-4%C3%97_RTX_4090-0ab887" alt="sm_89 Verified 4x RTX 4090"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/releases"><img src="https://img.shields.io/github/v/release/MAHDI-AQ/Strata-AGX?label=release&color=0ab887" alt="Latest Release"></a>
</p>

---

<a id="highlights"></a>

## Welcome & Highlights

![Strata-AGX Dual-Model Highlights: Qwen4-35B-A3B 3.91x vs Best Safe 320K Vanilla (7.28x vs 512K HW FAIL), 40,097.5 tok/s 256K Prefill, 83.33% Harbor TB2, and Qwen3.8-Flash-Next 18,252 tok/s Cold Prefill & 91.21% Paired Parity](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/strata_agx_welcome_highlights_dark.png#gh-dark-mode-only)![Strata-AGX Dual-Model Highlights: Qwen4-35B-A3B 3.91x vs Best Safe 320K Vanilla (7.28x vs 512K HW FAIL), 40,097.5 tok/s 256K Prefill, 83.33% Harbor TB2, and Qwen3.8-Flash-Next 18,252 tok/s Cold Prefill & 91.21% Paired Parity](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/strata_agx_welcome_highlights_light.png#gh-light-mode-only)

<sub>Measured on 4× NVIDIA RTX 4090 (<code>sm_89</code>, 96 GiB VRAM, PCIe Gen4) serving <strong>Qwen4-35B-A3B</strong> (<code>IQ3_XXS</code>, Pure <code>c=16</code> 512K, <strong>Emerald</strong>) and <strong>Qwen3.8-Flash-Next</strong> (125B flagship, <code>IQ3_S</code>, 512K, 8 slots, <strong>Cyan</strong>) through the OpenAI-compatible TLS gateway.</sub><br>
<sub>Click any graphic (including this banner) to open full-resolution 2× view in a new tab.</sub>

### Performance & Latency

On **Qwen4-35B-A3B** (`Pure c=16 512K`, `a754e3e24`), Strata-AGX `v0.2.29-agx` outperforms **Best Safe 320K Vanilla `v0.2.29` (`c6957016d`)** across every rung of the matched `4K–320K` cold prefill curve (**14,279 → 36,191 → 33,153 tok/s**, **`1.69×–2.01×`** faster than Safe 320K Vanilla `8,446–20,328 tok/s`, **`1.49×–1.81×`** over `STRATA_QWEN4_*=0`, and **`7.0×–10.9×`** over Pure 512K HW FAIL Vanilla); leads the matched `512`-tok decode ladder **`1.67×–1.84×`** across `c=1/4/8/16` (**297.1 / 974.3 / 1,567.1 / 2,339.5 tok/s** vs `178.0 / 530.0 / 882.6 / 1,387.9` Safe 320K; `10`-run `c=16` gate **2,490.32 tok/s** median; matched `128`-tok `c=16`: **1,359.1** vs `711.8 tok/s`, `1.91×`); and delivers **3.91×** higher closed-loop AIPerf W1 goodput (**2.4564** vs **0.6283 QPS**, **100% SLO**, **+64.4%** output tok/s at **265.95 tok/s**) with **-78.6%** lower ITL p95 (**9.18 ms** vs **42.87 ms**) against Safe 320K Vanilla (**7.28×** goodput and **-91.2%** ITL p95 vs Pure 512K HW FAIL Vanilla at `125 MiB` free VRAM). On **Qwen3.8-Flash-Next** (`125B`), Strata-AGX sustains 7,937–18,252 tok/s across 4K–320K cold prefills (`5.21×–6.48×` faster than Vanilla `58ee32277`), cutting 262K cold TTFT from 95.21 s to 14.84 s and interactive ITL p95 from 178.9 ms to 9.78 ms.

![Prefill Scaling and Tail Latency: Qwen4-35B-A3B and Qwen3.8-Flash-Next](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_latency_dark.png#gh-dark-mode-only)![Prefill Scaling and Tail Latency: Qwen4-35B-A3B and Qwen3.8-Flash-Next](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_latency_light.png#gh-light-mode-only)

### Concurrency, Goodput & Memory Footprint

Under matched multi-user load (`a754e3e24` vs Best Safe 320K Vanilla `c6957016d`), Strata-AGX achieves **2.4564 QPS** (`100.0%` SLO, `3.91×` vs Safe 320K, `7.28×` vs 512K HW FAIL) on Track A AIPerf W1 `c=16`, dominates the matched `2026-12-14` `W1–W4 × c={4,16}` matrix (**`12.1×` W2 `c=4`**, **`9.0×` W3 `c=4`**, **`30.4×` W4 `c=4`**, while Vanilla 320K drops to **`0.0%` SLO / `0.000 QPS`** on all three `W2/W3/W4 c=16` workloads), passes **Stateful Goodput W1 (`qps=0.5`, `95.83%` SLO `23/24`)**, passes **Mixed-Priority Fairness (`J=0.9976/0.9946`, `mpd=519.75` vs `35.74 tok/s` Vanilla FAIL = `14.5×`)**, passes **BaseClone 16w 350K** (`0` bleed, vs Vanilla FAIL), and cuts Qwen4 cold boot by **-60.3%** (`39.38 s` vs `99.07 s`) and idle/peak host RAM by **-42.0% / -21.6%** (`35.5 / 50.5` vs `61.2 / 64.4 GiB`, `VmSwap = 0`). On Qwen3.8-Flash-Next (`8` slots), Strata-AGX delivers `113.5×` off-box AIPerf W1 goodput (`89%` vs `1%` SLO) and `J = 0.996` fairness while cutting idle host RAM by `34.57 GiB` (`14.53` vs `49.10 GiB`).

![Dual-Model Serving Goodput, Host VmRSS Footprint, Fairness, and BaseClone](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_goodput_and_footprint_dark.png#gh-dark-mode-only)![Dual-Model Serving Goodput, Host VmRSS Footprint, Fairness, and BaseClone](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_goodput_and_footprint_light.png#gh-light-mode-only)

### Quantization Reference Anchor & Paired Equivalence

On **Qwen4-35B-A3B** (`a754e3e24`, deterministic `T = 0.0`, matched `0ff93bf25` scorer), Strata-AGX maintains **Suite A KL = 0.0** (`30/30` top-1, `6/6` gen exact), **5/5** behavioral smoke PASS, and full matched-split parity against Best Safe 320K Vanilla `v0.2.29`: **`87.50%` MRCR** (`n=96`, `+1.18 pp` vs `86.32%`), **`86.50%` LiveBench** (`n=200`, `+0.00 pp` exact tie), **`79.27%` HumanEval+** (`n=164`, `+0.00 pp` exact tie), **`82.83%` GPQA-Diamond** (`16K` cap, `n=198`, `+1.52 pp` vs `81.31%` Vanilla, paired McNemar `p = 0.6636`), and **`84.08%` BFCL** (`n=5,051`). On **Qwen3.8-Flash-Next**, Dual-Model Non-Regression passes (`KL = 0.0`, `30/30`), and 9 deterministic paired suites (`n = 1,160`) verify `91.21%` vs `90.17%` Vanilla (`0/9` BH-FDR regressions).

![Cited Quantization Reference Anchor, Qwen4 Track A Parity, and 9-Suite Paired Engine Equivalence](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/quality_anchor_and_paired_forest_dark.png#gh-dark-mode-only)![Cited Quantization Reference Anchor, Qwen4 Track A Parity, and 9-Suite Paired Engine Equivalence](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/quality_anchor_and_paired_forest_light.png#gh-light-mode-only)

### Multi-Domain Frontier Capability Dashboard

Comparing **Qwen4-35B-A3B** and **Qwen3.8-Flash-Next** with **identical suite sets and formulas on all 5 radar axes**: Qwen4 completes all `30/30` **Harbor Terminal-Bench 2.0** trials at **83.33%** (`25/30`, and **`10/10 = 100.0%`** on Qwen3.8's exact 10 completed tasks!), scores **83.97%** micro on **Vision-5** (`529/630`, `98.75%` MM-NIAH), and leads **Long-Context** at **82.01%** matched 6-suite macro (`a754e3e24` full `n=96` MRCR `87.50%`, GraphWalks `99.0%`, LongBench v2 `50.0%`, vs Qwen3.8 `73.00%`). On matched 5-suite **Agentic** (`70.33%` common-10 TB2 / `67.00%` full TB2 with `77.0%` AgentDojo utility vs `77.45%`), **AA-5** (`70.35%` vs `81.23%`), and matched 6-suite **Code Exec (`HumanEval+`)** (`58.91%` vs `69.33%`), the 125B Qwen3.8 flagship retains its capacity advantage, while both models run with zero sanitizer errors and zero `sm_89` spills.

![Strata-AGX Dual-Model Multi-Domain Frontier Capability Dashboard](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/frontier_capability_bento_dark.png#gh-dark-mode-only)![Strata-AGX Dual-Model Multi-Domain Frontier Capability Dashboard](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/frontier_capability_bento_light.png#gh-light-mode-only)

---

<a id="benchmarks"></a>

## Benchmarks (2026-12-14, 2026-12-13 & 2026-12-08 Campaigns)

Every number below is sourced directly from verified receipts archived in [docs/results/2026-12-14/fair_bench_summary.json](docs/results/2026-12-14/fair_bench_summary.json), [docs/results/2026-12-13/stage5_final_receipts.json](docs/results/2026-12-13/stage5_final_receipts.json), [docs/results/2026-12-13/qwen4_summary.json](docs/results/2026-12-13/qwen4_summary.json), and [docs/results/2026-12-08/](docs/results/2026-12-08/). Full `4K–320K` prefill curves, `128`/`512`-tok decode ladders, and matched `W1–W4 × c={4,16}` serving matrices live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Track A: `Qwen4-35B-A3B` Head-to-Head (`Vanilla v0.2.29` vs. `Strata-AGX v0.2.29-agx`)

Identical 4× RTX 4090 hardware and `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` + `mmproj-BF16` + `ngram-Q8_0` weights (`0` HTTP 5xx, `VmSwap = 0 kB`, `0` Xids on Strata-AGX). **Primary serving comparator is Best Safe 320K Vanilla** (`1,867–2,194 MiB` free VRAM); Pure 512K Vanilla (`125–135 MiB` free, `HW FAIL`) is shown alongside for matched-context completeness.

| Workload / Suite | Vanilla `v0.2.29` (`c6957016d`, Best Safe 320K) | Vanilla `v0.2.29` (`c6957016d`, Pure 512K) | Strata-AGX (`decc11570`, Pure 512K) | Strata-AGX (`a754e3e24`, Pure 512K) | AGX (`a754e3e24`) vs. Best Safe 320K (vs. 512K) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **AIPerf W1 Goodput (`c=16`, `n=30`)** | 0.6283 QPS (43.3% SLO) | 0.3373 QPS (26.7% SLO) | 1.7457 QPS (86.7% SLO) | **2.4564 QPS (100.0% SLO)** | **3.91×** vs Safe 320K (**7.28×** vs 512K) |
| **AIPerf W1 Output / ITL p95 (`c=16`)** | 161.74 tok/s · 42.87 ms | 141.81 tok/s · 103.88 ms | 231.46 tok/s · 4.96 ms | **265.95 tok/s · 9.18 ms** | **+64.4% tok/s · -78.6% ITL** (**-91.2%** vs 512K) |
| **AIPerf W1 TTFT p50 / p95 (`c=16`)** | 511.7 / 2,128.9 ms | 1,353.5 / 6,517.5 ms | 308.6 / 1,368.5 ms | **141.1 / 387.7 ms** | **-72.4% / -81.8%** vs Safe (**-89.6% / -94.1%** vs 512K) |
| **Cold Prefill `8K / 64K / 256K / 320K`** | 11.9K / 19.1K / 17.7K / 16.5K | 2.66K / 3.30K / 3.40K / 3.43K (HW FAIL) | Pre-PF9 | **20.8K / 36.0K / 34.8K / 33.2K tok/s** | **1.74× / 1.89× / 1.96× / 2.01×** vs Safe (**7.8×–10.9×** vs 512K) |
| **Decode `512`-tok (`c=1 / c=4 / c=8 / c=16`)** | 178 / 530 / 883 / 1,388 tok/s | 125 / 366 / 640 / 859 tok/s | Pre-D6 | **297 / 974 / 1,567 / 2,340 tok/s** | **1.67× / 1.84× / 1.78× / 1.69×** vs Safe (**2.37×–2.72×** vs 512K) |
| **Cold Boot · Idle / Peak `VmRSS`** | 99.07 s · 61.25 / 64.41 GiB | 69.99 s · 13.71 / 34.63 GiB (HW FAIL) | Pre-boot gate | **39.38 s · 35.51 / 50.48 GiB** | **-60.3% boot (`2.52×`) · -42.0% idle / -21.6% peak RAM** |
| **Fairness 4D+4P & BaseClone 16w 350K** | FAIL (`mpd=35.7`) · FAIL (`28.5 s`) | HW FAIL (`132 MiB` free) | Pre-gate | **PASS (`J=0.998`, `mpd=519.8`) · PASS (`10.5 s`)** | **14.5×** interactive MPD · **-93.0%** TTFT p95 |
| **Stateful Goodput W1 (`qps=0.5`, `n=24`)** | See AIPerf W1 `c=4` FAIL (36.7%) | HW FAIL (`125 MiB` free) | Pre-gate | **PASS (`95.83%` SLO, `23/24`, `0.4774 QPS`)** | `TTFT p50 = 134.2 ms · ITL p95 = 6.38 ms` |
| **Min Free VRAM & HW Safety** | 1,867–2,194 MiB (PASS) | 125–135 MiB (**HW FAIL**) | 1,239 MiB (PASS) | **629–1,530 MiB (PASS)** | **Safe >= 600 MiB floor (`VmSwap=0`, `0` Xids)** |
| **`inspect_mrcr` (400K, matched `n = 96`)** | 86.32% (`95/96`) | Timed out (`0/96`) | 89.58% (`96/96`) | **87.50% (`96/96`)** | **+1.18 pp** vs Safe 320K (vs 512K Timeout) |
| **`inspect_livebench` (`n = 200`, `T = 0.0`)** | 86.50% (`200/200`) | 83.00% (`200/200`) | 87.00% (`200/200`) | **86.50% (`200/200`)** | **+0.00 pp** exact parity vs Safe (**+3.50 pp** vs 512K) |
| **`inspect_coding` (`HumanEval+`, `n = 164`)** | 79.27% (`164/164`) | 75.61% (`164/164`) | 80.49% (`164/164`) | **79.27% (`164/164`)** | **+0.00 pp** exact parity vs Safe (**+3.66 pp** vs 512K) |
| **`inspect_evals/gpqa_diamond` (`16K`, `n = 198`)** | 81.31% (`161/198`) | Timed out / HW FAIL | Pre-16K cap | **82.83% (`164/198`)** | **+1.52 pp** vs Safe 320K (McNemar `p = 0.6636`) |

#### Stage 5 & Block C Dual-Model Non-Regression (`a754e3e24`, Matched Gateway Harness)

| Metric / Regime | `Qwen4-35B-A3B` (`build-q4lite/strata`, `c=16` cap) | `Qwen3.8-Flash-Next` (`build/strata`, `c=8` cap) | Verification Gate |
| --- | ---: | ---: | --- |
| **Cold Prefill `8K / 64K / 256K` (`c=1`, gateway)** | **20,815.7** / **36,012.5** / **34,802.2 tok/s** (`128K`: `36,191.0`) | **10,676.4** / **16,893.7** / **14,774.4 tok/s** | `VmSwap = 0` · `0` Xids · `0` cached tokens |
| **Decode (`128`-tok matched): `c=1 / c=4 / c=8 / c=16`** | **186.0** / **434.2** / **1,326.3** / **1,359.1 tok/s** | **127.6** / **356.6** / **749.6 tok/s** (`8`-slot cap) | Matched `max_tokens = 128` |
| **Decode (`512`-tok matched): `c=1 / c=4 / c=8 / c=16`** | **297.1** / **974.3** / **1,567.1** / **2,339.5 tok/s** (`10`-run: `2,490.3`) | **173.0** / **502.0** / **888.5 tok/s** (`8`-slot cap) | Matched `max_tokens = 512` |
| **Cold Boot & Hardware Headroom** | **39.38 s** · **882–1,530 MiB** free · `<= 64°C` | **86.78 s** · **1,008–2,052 MiB** free · `<= 59°C` | `>= 600 MiB` floor · `<= 75°C` cap |
| **Suite A Parity, Behavioral & BaseClone** | **KL = 0.0** (`30/30`, `6/6`) · **5/5** behav · **BaseClone 16w 350K PASS** | **KL = 0.0** (`30/30`, `6/6`, `0` empty) · **BaseClone 4×100K PASS** | Dual-Model Non-Regression **PASS** |

### Track B: Cross-Arm Reference Anchor & Dual-Model Frontier Comparison

#### B1. Cited Quantization Anchor (`BF16` vs. `ISTA-DASLab Quant` vs. `Vanilla` vs. `Strata-AGX`, Matched Harnesses)

Primary references: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`xhigh` reasoning effort, BF16 n-gram table) and [docs/results/2026-12-08/sources.json](docs/results/2026-12-08/sources.json).

| Benchmark | Qwen4 BF16 (ISTA Card) | ISTA Qwen4 `IQ3_XXS` | Vanilla `v0.2.29` Qwen4 | Strata-AGX Qwen4 (`IQ3_XXS`) | Strata-AGX Qwen3.8 (`IQ3_S`) | Protocol & Split Disclosure |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **AIME 2025** | 95.33% (10-run) | 95.00% (10-run) | See Q3.8 paired (`86.67%`) | **86.67%** (`T=0`, `n=30`) | **90.00%** (`T=0` · 98.89% 3-ep) | Cited: `xhigh` · AGX: `T=0.0` (`n=30`); Q3.8 BF16/ISTA: `100%` |
| **GPQA-Diamond (`16K` cap)** | 88.72% (`xhigh`) | 87.54% (`xhigh`) | **81.31%** (`161/198`, `16K`) | **82.83%** (`164/198`, `16K`) | **88.38%** (`175/198`, `16K`) | Identical `inspect_evals/gpqa_diamond` (`16K`, `0.25` res); Q4 vs Van McNemar `p=0.6636`. Matched tight `AA-GPQA`: **Q4 74.75% > Q3.8 72.22%** |
| **LiveCodeBench** | 70.86% (`v6`, 3-run) | 71.24% (`v6`, 3-run) | See Q3.8 `n=50` (`70.0%`) | **54.25%** (`Lite 400`, `T=0`) | **71.50%** (`Lite 400`, `T=0`) | Split disclosure: Cited = `v6` `xhigh`; AGX = `Code Gen Lite n=400` (`T=0`, `6144` tok); Q3.8 BF16 `v6`: `91.9%` |

#### B2. Dual-Model Frontier Scorecard (`Strata-AGX Qwen4-35B-A3B` vs. `Strata-AGX Qwen3.8-Flash-Next`)

| Domain | Strata-AGX `Qwen4-35B-A3B` (`IQ3_XXS`, 2026-12-13/14) | Strata-AGX `Qwen3.8-Flash-Next` (`IQ3_S`, 2026-12-08) | Matched-Formula Notes |
| --- | --- | --- | --- |
| **Harbor Terminal-Bench 2.0** | **83.33%** (`25/30` full suite, `94.45%` cache hit) · **`100.0%` (`10/10`)** on Q3.8's exact 10 tasks | **100.0%** (`10/10` 1h wall-bounded slice, `91.9%` cache hit) | Full Docker sandbox (`0` leaked containers); exact 10-task common tie (`10/10` vs `10/10`) |
| **Vision-5 (Multimodal)** | **83.97%** micro (`529/630`) · `84.62%` macro (MM-NIAH 98.75%, Hallusion 94.0%, OCRv2 81.33%, MathVista 76.0%, MMMU-Pro 73.0%) | **85.40%** micro (`538/630`) · `84.82%` macro (Hallusion 96.0%, OCRv2 84.67%, MM-NIAH 83.75%, MathVista 80.67%, MMMU-Pro 79.0%) | Exact same 630 HF images (`mmproj` BF16), `0` truncations |
| **Long-Context (64K–400K)** | **82.01%** 6-suite macro (GraphWalks 99.0%, MRCR `n=96` 87.50% [`a754e3e24`], RULER 88.89%, BABILong 86.67%, NoLiMa 80.0%, LongBench v2 50.0%) | **73.00%** 6-suite macro (RULER 100.0%, GraphWalks 82.0%, BABILong 74.17%, MRCR 62.5%, LongBench v2 60.0%, NoLiMa 59.33%) | Exact same 6 suites; Q4 leads **+9.01 pp** via zero-radix session lease + `O_DIRECT` NVMe |
| **Agentic & Safety** | **70.33%** matched 5-suite macro (TB2 c10 100% [25/30 full 83.3% → 67.0%], AgentDojo 77.0% [3.5% ASR], MultiChallenge 72.67%, tau2 65.00%, SecCodeBench 37.0%) · XSTest 81.33% | **77.45%** matched 5-suite macro (TB2 100% 10/10, AgentDojo 83.0% [0.5% ASR], tau2 72.92%, MultiChallenge 71.33%, SecCodeBench 60.0%) · XSTest 85.33% | Identical 5-suite radar macro (offline judge `Ornith-1.5-35B-Q4_K_M`, `T=0.0`) |
| **Coding & Reasoning** | **58.91%** 6-suite Code Exec (`HumanEval+` 79.27% [`a754e3e24`], MultiPL-E 86.88%, LCB Lite 54.25%, CRUXEval 54.75%, BigOBench 45.0%, Aider 33.33%) · BFCL-MT 98.67% · BFCL-5K 84.08% · GSM8K 96.8% · BBH 91.6% · LiveBench 86.50% · AA-5 70.35% | **69.33%** matched 6-suite Code Exec (**`HumanEval+` 93.29%**, MultiPL-E 93.75%, LCB Lite 71.50%, CRUXEval 52.75%, BigOBench 43.0%, Aider 61.67%) · BFCL-MT 97.33% · GSM8K 98.0% · BBH 76.0% · LiveBench 94.50% · AA-5 81.23% | Identical 6-suite `HumanEval+` formula on radar (`KL = 0.0` verified) |
| **Serving Highlights** | Prefill **36.2K peak** (`1.69×–2.01×` vs Safe 320K), `512`-tok `c=16` **2,340–2,490 tok/s** (`1.69×`), AIPerf W1 **2.456 QPS** (**3.91×** vs Safe), **Fairness `J=0.998` PASS**, **BaseClone 16w 350K PASS**, **39.4 s boot** (`-60.3%`) | Cold prefill **18,252 tok/s** (`6.48×`), Off-Box W1 **113.5×** goodput, **9.78 ms** ITL p95, **14.53 GiB** idle RAM (`-70.4%`), Fairness `J=0.996` | `4× RTX 4090` · `VmSwap = 0` · `0` spills · `0` Xids |

### Flagship `Qwen3.8-Flash-Next` Serving Showdown & 9-Suite Paired Equivalence (`2026-12-08`)

Identical 4× RTX 4090 hardware, matched GPU clocks, and Qwen3.8-Flash-Next `IQ3_S` weights (`A1 → A2` 65K temporal stability drift: `+1.40%`; full 23-row serving breakdown and 9-suite paired McNemar table in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

| Workload / Metric | Upstream Vanilla (`58ee32277`) | Strata-AGX | Improvement |
| --- | ---: | ---: | ---: |
| Cold Prefill 4K → 131K Peak (`c=1`) | 1,522.7 → 2,817.7 tok/s | **7,937.1 → 18,252.3 tok/s** | **5.21× → 6.48×** |
| Cold TTFT 262K (`c=1`) | 95.21 s | **14.84 s** | **-84.4%** |
| Off-Box AIPerf W1 Goodput (16K, `c=8`) | 0.0033 QPS (1% SLO) | **0.3716 QPS** (89% SLO) | **113.5×** |
| Off-Box AIPerf W1 TTFT p95 / ITL p95 | 135,941 ms / 178.88 ms | **1,040 ms / 9.78 ms** | **-99.2% / -94.5%** |
| Off-Box AIPerf W2 / W3 / W4 Goodput | Timed out (>600–900s) | **0.4215 / 0.1823 / 0.0270 QPS** | **Strata-AGX PASS** |
| Mixed-Priority Fairness (4D + 4P, Q3.8) | Timed out (>60s stall) | **285.27 tok/s** (11/11, `J = 0.996`) | **Strata-AGX PASS** |
| BaseClone 4×100K (Follower p50) | Timed out | **960.8 ms** (8.30×, 0 bleed) | **Strata-AGX PASS** |
| Idle / Peak Host `VmRSS` (`VmSwap = 0`) | 49.10 / 67.59 GiB | **14.53 / 28.62 GiB** | **-70.4% / -57.7%** |
| Paired Engine Equivalence (9 Suites, `n = 1,160`) | 90.17% (`1,046/1,160`) | **91.21%** (`1,058/1,160`) | **+1.03 pp · 0/9 BH-FDR reg.** |

---

<a id="architecture"></a>

## Architecture

Upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) is a portable multi-vendor engine (`sm_75–120`, ROCm, Metal) supporting multiple compiled model geometries via `-DSTRATA_GEOMETRY=<name>`. Strata-AGX `v0.2.29-agx` builds two specialized Ada (`sm_89`) binaries from the same unified source tree — **`build-q4lite/strata`** (`-DSTRATA_GEOMETRY=q4_lite`, compiling `STRATA_Q4_OPT=1` for **Qwen4-35B-A3B**) and **`build/strata`** (`-DSTRATA_GEOMETRY=flash_next`, preprocessor-identical for **Qwen3.8-Flash-Next**) — layering four opt-in `sm_89` and NVMe mechanisms while keeping the default upstream execution path byte-identical (`KL = 0.0`):

| Layer | What It Does (`q4_lite` + `flash_next`) | Measured Impact (`4× RTX 4090`) |
| --- | --- | --- |
| **Ada FP8 / W8I8 Tensor Core Prefill & PP4 Overlap** | Per-row FP8 E4M3 & `W8I8` Tensor Core GEMM (`T>=256`), fused per-token quantization, grouped MoE prefill (`F16A`), FP16 TC prompt attention, barrier-free prefill pooling, `2048`-tok PP4 micro-chunking, async PP4 double-buffered `Q8`/BF16 handoffs, and VRAM stage residuals. | **Qwen4:** `40,097.5 tok/s` (`256K`) · **Qwen3.8:** `5.21×–6.48×` (`18,252 tok/s` peak at `131K`) |
| **72 MiB L2 Residency, Coalesced Graphs & Wide Decode** | Pins hot norms, routers, and GDN/QSA state in the RTX 4090's 72 MiB on-die L2; adds Qwen4 coalesced & parallel CUDA graph launches, inline GDN commits, `NC8` MoE down-projections, zero-ULP `gr_up`, `Q32` QSA indexing, `Q8` compact PLE/MTP head projections, and `flash_next` wide `sm_89` MMVQ/MTP kernels. | **Qwen4:** `9.18 ms` W1 ITL p95 (`-78.6%` vs Safe 320K), `1,575.8 tok/s` `c=16` (`128`-tok) · **Qwen3.8:** `9.78 ms` ITL p95 (`-94.5%`) |
| **Interactive-First Scheduler** | Replaces polling with cohort wakeups, admits short interactive turns (`<= 2048` tok) ahead of deep prefills with starvation-free aging (`<= 30 s`), retains `70%` decode airtime under mixed load, and uses binary IPC (`BGENB`/`BGEND`). | **Qwen4:** `3.91×` AIPerf W1 goodput vs Safe 320K (`100%` SLO) · **Qwen3.8:** `11/11` fairness (`J = 0.996`), `113.5×` W1 goodput |
| **Zero-Radix NVMe Streaming** | Permanently excludes radix trees and paged KV in favor of contiguous session leases (VRAM resident pool → unpinned host RAM → `O_DIRECT` NVMe checkpoints) with zero-bleed base prefix cloning for multi-agent fan-out. | **Qwen4:** `BaseClone 16w 350K PASS` (`0` bleed) · **Qwen3.8:** `-70.4%` idle host RAM (`14.53 GiB`), `BaseClone 4×100K` (`8.30×`) |

<details>
<summary>Opt-in environment switches by architecture layer (complete register in <code>docs/SETTINGS.md</code>; serve-layer switches in <code>terminal/serve/</code>)</summary>

- **Qwen4 (`q4_lite`, `STRATA_QWEN4_*`):**
  - *Prefill & PP4 Pipeline:* `STRATA_QWEN4_PF_W8I8=1`, `STRATA_QWEN4_PF_W8I8_T256=1`, `STRATA_QWEN4_PF_MOE_GROUPED=1`, `STRATA_QWEN4_PF_F16A_OPT=1`, `STRATA_QWEN4_PF_F16A_FAST=2`, `STRATA_QWEN4_PA_FP16_TC=1`, `STRATA_QWEN4_PA_FP16_TC_MIN_NQ=256`, `STRATA_QWEN4_PF_GDN_FUSE=1`, `STRATA_QWEN4_PF_PREALLOC_HOST=1`, `STRATA_QWEN4_PF_DOUBLE_BUF=1`, `STRATA_QWEN4_PF_ASYNC_PP4=1`, `STRATA_QWEN4_PF_PIPELINE_OVERLAP=1`, `STRATA_QWEN4_PF_POOL_BARRIERS=1`, `STRATA_QWEN4_PF_MICRO_CHUNK=2048`, `STRATA_QWEN4_W8_SAFE=3`, `STRATA_QWEN4_HANDOFF_Q8=1`
  - *Decode, Graphs & MTP:* `STRATA_QWEN4_GRAPH_COALESCE=1`, `STRATA_QWEN4_GRAPH_PARALLEL_LAUNCH=1`, `STRATA_QWEN4_GDN_INLINE_COMMIT=1`, `STRATA_QWEN4_MOE_NC8=1`, `STRATA_QWEN4_MOE_NC8_DOWN_ONLY=1`, `STRATA_QWEN4_QSA_IDX_Q32=1`, `STRATA_QWEN4_PLE_COMPACT_Q8=1`, `STRATA_QWEN4_DEDUP_QSA_PROJ=1`, `STRATA_QWEN4_C1_ROUTE_PLAN=1`, `STRATA_QWEN4_MTP_HC_Q8=1`, `STRATA_QWEN4_MTP_QUAD_FAST=1`, `STRATA_QWEN4_PMTP_LAUNCH_FIRST=1`, `STRATA_QWEN4_SPLIT_HEAD_HOST=1`, `STRATA_QWEN4_GR_UP_ZERO_ULP=1`
- **Shared & `flash_next` (`Qwen3.8-Flash-Next`):**
  - *Ada FP8 Prefill:* `STRATA_PF_W8_CACHE=1`, `STRATA_PF_W8_FREEZE_ON_SERVE=1`, `STRATA_PF_FP8_PER_TOKEN=1`, `STRATA_PF_HCDOWN_CUDA=1`, `STRATA_PF_FUSED=1`, `STRATA_LM_STAGE_R_VRAM=1`, `STRATA_LM_HANDOFF_BF16=1`
  - *72 MiB L2 & Wide Decode:* `STRATA_L2_PERSIST=1`, `STRATA_QSA_ATTN_FAST=1`, `STRATA_MMVQ_IL_89_WIDE=1`, `STRATA_MTP_Q4_SHARED=1`, `STRATA_MTP_T2_BATCH_KERNELS=1`, `STRATA_GRAPH_KEY_COLLAPSE=1`, `STRATA_PAIR_CHAIN_CTRL=1`, `STRATA_VERIFY_HETERO_BATCH=1`, `STRATA_SUFFIX_EPOCH_TABLE=1`
  - *Interactive-First Scheduler:* `STRATA_BATCH_ADMIT_WAKE=1`, `STRATA_ADMIT_SHORT_FIRST=2048`, `STRATA_BATCH_DECODE_SHARE=0.70`, `STRATA_ADMIT_MAX_WAIT_S=30`, `STRATA_BINARY_IPC=1`
  - *Zero-Radix NVMe Streaming:* `STRATA_KV_HOST_LAZY=1`, `STRATA_CONV_NO_MLOCK=1`, `STRATA_THP_DISABLE=1`, `STRATA_PARALLEL_STAGE_PARK=1`, `STRATA_KV_PARK_RING=1`, `STRATA_CONV_CKPT_POOL=1`, `STRATA_NVME_PERSIST=1`, `STRATA_NVME_HYDRATE_PUSH=1`, `STRATA_BASE_PREFIX_CLONE=1`

</details>

---

<a id="safety-and-verification"></a>

## Safety & Verification

- **Dual-Model Logit & Behavioral Parity (`v0.2.29-agx`, `a754e3e24`):**
  - **Qwen4-35B-A3B (`build-q4lite/strata`):** Suite A `KL = 0.0` (`30/30` top-1 exact, `6/6` greedy generation exact, `0` empty responses) + `5/5` behavioral smoke PASS (4K/8K needle recall, `<think>` math reasoning, code exec, JSON schema).
  - **Qwen3.8-Flash-Next (`build/strata`):** Dual-Model Non-Regression PASS (`KL = 0.0`, `30/30` top-1, `6/6` gen exact, `0` empty), plus `2026-12-08` multi-bucket parity (`2,000/2,000` probes, `23/23` checks) and `9`-suite paired McNemar equivalence (`91.21%` vs `90.17%`, `0/9` BH-FDR regressions).
- **4-Tool NVIDIA `compute-sanitizer`:** `28/28` test targets (`45.4 s` wall) and `68/68` matrix runs across `memcheck`, `racecheck`, `initcheck`, and `synccheck` passed with `0` memory errors or synchronization hazards (`q4_lite` parity binaries verified with `compute-sanitizer --tool memcheck`, `0` errors).
- **Zero `sm_89` Register Spills:** `0` disallowed local-memory spills across all required CUDA static archives and parity test binaries verified via `tools/check_cuda_spills.py`.
- **Hardware & Memory Headroom:** `VmSwap = 0 kB`, `0` new NVIDIA Xid faults across both campaigns, `>= 629 MiB` minimum free VRAM on Qwen4 `Pure c=16 512K` (`>= 1,008 MiB` on Qwen3.8 Block C non-regression, `>= 600 MiB` operational floor), and `<= 64.0°C` max GPU temperature on Qwen4 (`<= 65.0°C` Qwen3.8, `<= 75.0°C` cap).

---

<a id="quickstart"></a>

## Quickstart

**Prerequisites:** Linux (`x86_64`), NVIDIA CUDA 12.4, `g++-13` (recommended on modern glibc hosts to avoid `rsqrtf` header conflicts), CMake 3.24+, Python 3.10+, and 4× RTX 4090 (96 GiB VRAM; see [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) for 1× and 2× profiles).

### 1. Build from source (`sm_89`, `q4_lite` & `flash_next`)

```sh
git clone https://github.com/MAHDI-AQ/Strata-AGX.git
cd Strata-AGX

# Build A: Qwen4-35B-A3B (q4_lite geometry; enables STRATA_Q4_OPT=1 on CUDA)
cmake -S engine -B build-q4lite \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89" \
  -DCMAKE_CXX_COMPILER=g++-13 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_ADA_FP8=ON
cmake --build build-q4lite -j

# Build B: Qwen3.8-Flash-Next (default flash_next geometry; preprocessor-identical to upstream)
cmake -S engine -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89" \
  -DCMAKE_CXX_COMPILER=g++-13 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_ADA_FP8=ON
cmake --build build -j
```

### 2. Launch the 4× RTX 4090 OpenAI-compatible server

`terminal/serve/server.py` wraps `./build-q4lite/strata --serve` (Qwen4-35B-A3B) or `./build/strata --serve` (Qwen3.8-Flash-Next) over binary IPC and exposes OpenAI-compatible HTTP endpoints.

#### Profile A: `Qwen4-35B-A3B` (`IQ3_XXS`, Pure `c=16` `512K` Resident KV)

```json
{
  "exe": "./build-q4lite/strata",
  "tokenizer": "<TOKENIZER_DIR>",
  "model_name": "Qwen4-35B-A3B-IQ3_XXS",
  "arch": "qwen4exp",
  "gpu": [0, 1, 2, 3],
  "env": {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "STRATA_BINARY_IPC": "1",
    "STRATA_L2_PERSIST": "1",
    "STRATA_ADMIT_SHORT_FIRST": "2048",
    "STRATA_BATCH_DECODE_SHARE": "0.70",
    "STRATA_ADMIT_MAX_WAIT_S": "30",
    "STRATA_BATCH_ADMIT_MAX": "16",
    "STRATA_KV_HOST_LAZY": "1",
    "STRATA_CONV_NO_MLOCK": "1",
    "STRATA_THP_DISABLE": "1",
    "STRATA_NVME_PERSIST": "1",
    "STRATA_CONVERSATION_CACHE_DIR": "<NVME_CACHE_DIR>",
    "STRATA_NVME_HYDRATE_PUSH": "1",
    "STRATA_BASE_PREFIX_CLONE": "1",
    "STRATA_QWEN4_GRAPH_COALESCE": "1",
    "STRATA_QWEN4_GRAPH_PARALLEL_LAUNCH": "1",
    "STRATA_QWEN4_GDN_INLINE_COMMIT": "1",
    "STRATA_QWEN4_MOE_NC8": "1",
    "STRATA_QWEN4_MOE_NC8_DOWN_ONLY": "1",
    "STRATA_QWEN4_PF_PREALLOC_HOST": "1",
    "STRATA_QWEN4_PF_MOE_GROUPED": "1",
    "STRATA_QWEN4_PA_FP16_TC": "1",
    "STRATA_QWEN4_PA_FP16_TC_MIN_NQ": "256",
    "STRATA_QWEN4_W8_SAFE": "3",
    "STRATA_QWEN4_QSA_IDX_Q32": "1",
    "STRATA_QWEN4_PF_W8I8": "1",
    "STRATA_QWEN4_PF_W8I8_T256": "1",
    "STRATA_QWEN4_PLE_COMPACT_Q8": "1",
    "STRATA_QWEN4_HANDOFF_Q8": "1",
    "STRATA_QWEN4_PF_DOUBLE_BUF": "1",
    "STRATA_QWEN4_DEDUP_QSA_PROJ": "1",
    "STRATA_QWEN4_C1_ROUTE_PLAN": "1",
    "STRATA_QWEN4_MTP_HC_Q8": "1",
    "STRATA_QWEN4_MTP_QUAD_FAST": "1",
    "STRATA_QWEN4_PMTP_LAUNCH_FIRST": "1",
    "STRATA_QWEN4_PF_ASYNC_PP4": "1",
    "STRATA_QWEN4_PF_F16A_OPT": "1",
    "STRATA_QWEN4_PF_F16A_FAST": "2",
    "STRATA_QWEN4_PF_GDN_FUSE": "1",
    "STRATA_QWEN4_SPLIT_HEAD_HOST": "1",
    "STRATA_QWEN4_GR_UP_ZERO_ULP": "1",
    "STRATA_QWEN4_PF_PIPELINE_OVERLAP": "1",
    "STRATA_QWEN4_PF_POOL_BARRIERS": "1",
    "STRATA_QWEN4_PF_MICRO_CHUNK": "2048"
  },
  "args": [
    "--mmap-experts", "--pack", "<PACK_DIR>",
    "--native", "<MODEL_GGUF>", "--native-dense-gguf", "<MODEL_GGUF>",
    "--ple-gguf", "<PLE_GGUF>", "--ple-io", "ram", "--ple-row-cache", "16777216",
    "--resident-experts-only", "--kv", "q4_0",
    "--layer-split", "11,22,32", "--split-device", "3,2,1", "--trim-stage-weights",
    "--batch", "16", "--batch-groups", "4", "--batch-mtp", "--batch-mtp-mode", "shared",
    "--group-spread-mtp", "--concurrent-prefill",
    "--prefill", "4096", "--prefill-pipe", "1", "--pipeline-windows", "1",
    "--max-context", "524288", "--kv-resident", "524288",
    "--share-batch-rope", "--no-solo-buffers", "--parallel-stage-checkpoints",
    "--prefill-slim-workspace", "--skip-redundant-park",
    "--conversation-cache-mib", "16384", "--conversation-cache-slots", "24", "--conversation-cache-min-free-mib", "16384",
    "--mtp", "<MTP_DIR>", "--mtp-q4", "all", "--mtp-draft-vocab", "<DRAFT_VOCAB>",
    "--spec", "4", "--mtp-max-t", "4", "--suffix-draft", "3", "--spec-min-p", "0.50",
    "--lookup-chain", "3", "--lookup-chain-min", "3"
  ]
}
```

<details>
<summary>Profile B: <code>Qwen3.8-Flash-Next</code> (<code>125B IQ3_S</code>, <code>8</code> slots, <code>320K</code> shared resident KV)</summary>

```json
{
  "exe": "./build/strata",
  "tokenizer": "<TOKENIZER_DIR>",
  "model_name": "Qwen3.8-Flash-Next-IQ3_S",
  "gpu": [0, 1, 2, 3],
  "env": {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "STRATA_PF_W8_CACHE": "1",
    "STRATA_PF_FP8_PER_TOKEN": "1",
    "STRATA_LM_STAGE_R_VRAM": "1",
    "STRATA_LM_HANDOFF_BF16": "1",
    "STRATA_L2_PERSIST": "1",
    "STRATA_QSA_ATTN_FAST": "1",
    "STRATA_MMVQ_IL_89_WIDE": "1",
    "STRATA_MTP_Q4_SHARED": "1",
    "STRATA_MTP_T2_BATCH_KERNELS": "1",
    "STRATA_GRAPH_KEY_COLLAPSE": "1",
    "STRATA_BATCH_ADMIT_WAKE": "1",
    "STRATA_ADMIT_SHORT_FIRST": "2048",
    "STRATA_BATCH_DECODE_SHARE": "0.70",
    "STRATA_BINARY_IPC": "1",
    "STRATA_KV_HOST_LAZY": "1",
    "STRATA_CONV_NO_MLOCK": "1",
    "STRATA_THP_DISABLE": "1",
    "STRATA_PARALLEL_STAGE_PARK": "1",
    "STRATA_KV_PARK_RING": "1",
    "STRATA_NVME_PERSIST": "1",
    "STRATA_NVME_PERSIST_DIR": "<NVME_CACHE_DIR>",
    "STRATA_NVME_HYDRATE_PUSH": "1",
    "STRATA_BASE_PREFIX_CLONE": "1"
  },
  "args": [
    "--mmap-experts", "--pack", "<PACK_DIR>",
    "--native", "<MODEL_GGUF>", "--ple-gguf", "<PLE_GGUF>",
    "--ple-io", "direct", "--ple-row-cache", "16777216",
    "--prefill", "2048", "--prefill-pipe", "1",
    "--max-context", "524288", "--rope-scaling", "yarn", "--rope-scale", "2.0", "--yarn-orig-ctx", "262144",
    "--kv-resident", "327680", "--kv", "q4_0",
    "--layer-split", "14,27,39", "--split-device", "3,2,1", "--trim-stage-weights",
    "--batch", "8", "--batch-groups", "auto", "--batch-mtp", "--batch-mtp-mode", "shared",
    "--group-spread-mtp", "--concurrent-prefill", "--resident-experts-only",
    "--prefill-slim-workspace", "--skip-redundant-park", "--share-batch-rope",
    "--no-solo-buffers", "--parallel-stage-checkpoints",
    "--conversation-cache-mib", "40960", "--conversation-cache-slots", "24", "--conversation-cache-min-free-mib", "16384",
    "--mtp", "<MTP_DIR>", "--mtp-q4", "all", "--mtp-draft-vocab", "<DRAFT_VOCAB>",
    "--spec", "4", "--mtp-max-t", "4", "--suffix-draft", "3", "--spec-min-p", "0.50"
  ]
}
```

</details>

<sub>Placeholders: <code>&lt;PACK_DIR&gt;</code> unpacked model weights · <code>&lt;MODEL_GGUF&gt;</code> &amp; <code>&lt;PLE_GGUF&gt;</code> main and n-gram/PLE GGUF shards · <code>&lt;TOKENIZER_DIR&gt;</code> Hugging Face tokenizer · <code>&lt;MTP_DIR&gt;</code> &amp; <code>&lt;DRAFT_VOCAB&gt;</code> MTP draft weights and vocabulary · <code>&lt;NVME_CACHE_DIR&gt;</code> local PCIe Gen4 NVMe directory for <code>O_DIRECT</code> checkpoints.</sub>

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
python3 terminal/serve/server.py --engine strata --config strata-4x4090.json --host 127.0.0.1 --port 8096
```

### 3. Smoke test (`/v1/chat/completions`)

```sh
curl -sS http://127.0.0.1:8096/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-IQ3_XXS","max_tokens":32,"temperature":0.0,
       "messages":[{"role":"user","content":"Reply with OK."}]}'
```

---

## Methodology & Disclosures

<details>
<summary>Qwen4-35B-A3B (<code>v0.2.29-agx</code>): Safe 320K vs. 512K baselines, <code>agg_tok_s</code> vs. <code>steady_tok_s</code>, AIPerf mode &amp; Stateful W1</summary>

- **Testbed & Model:** 4× NVIDIA RTX 4090 (`sm_89`, 96 GiB VRAM, PCIe Gen4, `0` P2P), 91.9 GiB host DDR4, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, serving `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (40 layers, `Pure c=16 512K`, `--kv-resident 524288`, `build-q4lite/strata`).
- **Best Safe Vanilla vs. Pure 512K Vanilla (`c6957016d`):** At matched `Pure c=16 512K`, upstream Vanilla `v0.2.29` dropped to `125 MiB` free VRAM (`hardware_safety_pass: false`), causing severe memory thrashing (`0.3373 QPS`, `103.88 ms` ITL p95). Accordingly, headline Track A comparisons lead against **Best Safe 320K Vanilla** (`1,867 MiB` free VRAM, `hardware_safety_pass: true`: `0.6283 QPS`, `161.74 tok/s`, `42.87 ms` ITL p95) alongside matched-512K Vanilla (`HW FAIL`).
- **Why `agg_tok_s` (`2,490.32 tok/s`) exceeds `steady_tok_s = c / itl_p50` (`1,934.59 tok/s`):** Under MTP + n-gram/lookup speculative drafting (`--spec 4 --suffix-draft 3 --lookup-chain 3`), accepted multi-token drafts emit multiple tokens within a single SSE chunk. Client-side `itl_p50_ms` (`8.271 ms`) measures the median interval between **SSE events** rather than individual tokens; therefore `agg_tok_s = total_completion_tokens / wall_s` exceeds `16 / itl_p50_s` by the average tokens-per-SSE-event burst factor (`~1.29×` on 512-token runs). Matched `128`-token scaling (`c=1 -> c=4 -> c=16`: `258.9 -> 826.6 -> 1,575.8 tok/s`, `6.1×`) is reported separately from the `512`-token `10`-run gate.
- **AIPerf W1 (`c=16`) & W4 warm-prefix protocol:** Track A AIPerf W1 ran in closed-loop concurrency mode (`c = 16`, `n_steady = 30` requests, ~12.2 s steady window, nominal `offered_qps = 2.0` yielding `completed_qps = 2.4564`). AIPerf `W4 (320K–400K)` uses an `80/20` warm-prefix cache workload (`94%+` prefix reuse), which is why `W4 c=4` (`1.1302 QPS`) exceeds cold-heavier `W3 c=4` (`0.3296 QPS`). Both `c=4` and `c=16` rows (including `W3 c=16 = 0.1914 QPS / 23.3% SLO` and `W4 c=16 = 0.1470 QPS / 33.3% SLO`) are reported in full without cherry-picking.
- **Stateful Goodput W1 disclosure:** On `a754e3e24`, open-loop Stateful Goodput W1 (`qps = 0.5`, `24` steady turns) passed on the `2026-12-14` clean run at `95.83%` SLO (`23/24`, `0.4774 QPS`, `134.2 ms` TTFT p50, `6.38 ms` ITL p95, `773 MiB` min free VRAM); an earlier `2026-12-13` Stage 5 pass scored `91.67%` (`22/24`, below `95%`) and is noted here for full transparency.

</details>

<details>
<summary>Qwen3.8-Flash-Next (<code>2026-12-08</code>): hardware clocks, temporal drift anchor, and anti-swap sizing</summary>

- **Testbed:** 4× NVIDIA RTX 4090 (`sm_89`, 96 GiB total VRAM, PCIe Gen4), 91.9 GiB host DDR4, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, matched GPU clocks (`2580/2610/2520/2565` MHz SM / `11251` MHz Mem), serving `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (48 layers: 36 GDN + 12 QSA, 512K max context, 8 concurrent slots).
- **Temporal stability:** Interleaved `A1 → B → A2` cold 65K prefill measured `17,902.15 → 2,778.35 → 18,152.80 tok/s` (`+1.40%` `A1 → A2` drift, inside the `<= 3.0%` gate). Post-restore W1 anchor verified `0.4785 QPS`, `95.83%` SLO (`23/24`), `TTFT p50 = 293.05 ms`, `ITL p95 = 13.75 ms`, and `0` HTTP 5xx errors.
- **Unsupported upstream Vanilla flags & anti-swap sizing:** Upstream Vanilla (`58ee32277`) does not implement 9/56 production CLI flags (`--batch-mtp-mode`, `--concurrent-prefill`, `--group-spread-mtp`, `--resident-experts-only`, `--prefill-slim-workspace`, `--skip-redundant-park`, `--share-batch-rope`, `--no-solo-buffers`, `--parallel-stage-checkpoints`) or configurable `answer_room_reserve_frac` (`0.25` hardcoded vs `0.40` in production). To prevent host swap (`VmSwap = 0 kB`), Vanilla ran `--kv-resident 294912 --conversation-cache-mib 16384` (16 slots) while Strata-AGX ran `--kv-resident 327680 --conversation-cache-mib 40960` (24 slots).

</details>

<details>
<summary>Quality eval protocols: reasoning-token budgets, LongBench v2 timeout, and gated benchmarks (HLE)</summary>

- **Reasoning-token ratios (`0/768` truncations on Qwen3.8):** Across the 6 paired suites (`GSM8K`, `BBH`, `BFCL Multi-Turn`, `MultiPL-E`, `LongBench v2`, `GraphWalks`), Strata-AGX ran tighter per-suite `max_tokens` (`2048/3072/4096` at `0.40` reserve) vs Vanilla's `16384` at `0.25` (AGX/Vanilla reasoning-token ratio `0.359×–0.905×`), recording `0/768` (`0.00%`) length truncations while matching or outperforming Vanilla (`+1.03 pp` pooled).
- **LongBench v2 timeout (Qwen3.8):** Vanilla hit a `300 s` per-item timeout after `18/60` samples; the paired McNemar comparison uses the exact `n = 18` common support (`61.11%` vs `50.00%`), while Strata-AGX completed all `200` samples at `60.0%` (`120/200`).
- **Humanity's Last Exam (HLE):** Upstream `cais/hle` is gated on Hugging Face and explicitly disclosed as skipped (HF-gated) in `docs/results/2026-12-08/frontier_summary.json` rather than dropped or plotted as zero.

</details>

---

## Documentation & Attribution

- **Architecture & Multi-GPU Flag Profiles (1× / 2× / 4× `sm_89`):** [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md)
- **Full Benchmark & Qualification History:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **Opt-In Environment Switches:** [docs/SETTINGS.md](docs/SETTINGS.md)
- **Terminal Launch, Tool Connections & Troubleshooting:** [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md) · [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) · [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)

Strata-AGX is built on [Niko1221/Strata](https://github.com/Niko1221/Strata) ([MIT License](LICENSE)). Selected Qwen4 (`q4_lite`) inference optimization techniques and research references draw on [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) (Apache-2.0), [RadixArk/Qwen4-35B-A3B-Dflash2](https://github.com/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache-2.0), and [lxe/inference-optimization](https://github.com/lxe/inference-optimization) (CC0-1.0). For upstream desktop installers, AMD/Intel/Apple Silicon guides, and upstream sponsorship, visit [Niko1221/Strata](https://github.com/Niko1221/Strata) or [SUPPORTERS.md](SUPPORTERS.md).
