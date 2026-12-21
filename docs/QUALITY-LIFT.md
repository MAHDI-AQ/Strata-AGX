# Strata-AGX Quality-Lift Study (`PLE` Precision × `LoRA` × Quantization)

Empirical Pareto analysis of **`IQ3_XXS` vs. `Q3_K_XXS`** crossed with **`Q8_0` vs. `BF16` Per-Layer Embeddings (`PLE`)** and **`jamesarslan` Apache-2.0 Pi-Agent LoRA** — plus transparent scorer disclosures, token-efficiency anatomy, and external `BF16` / Western historical peer context.

---

## 1. Community LoRA Pre-Screen (`549` Items, Same Rig)

Three Apache-2.0 community LoRAs targeting only dense projections (`QSA`, `GDN`, `shared_expert` — zero routed MoE experts modified) were screened identically on `4× RTX 4090`:

| LoRA Adapter (Apache-2.0) | Pooled Accuracy (`n=549`) | Macro Accuracy | Selection |
| --- | ---: | ---: | --- |
| **`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA`** | **74.32% (`408/549`)** | **74.33%** | **Winner (used in all `+ LoRA` arms)** |
| `wolfiesch/Qwen4-35B-A3B-omp-v3-lora` | 73.59% (`404/549`) | 73.59% | Runner-up |
| `dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA` | 73.59% (`404/549`) | 72.64% | Runner-up |

---

## 2. Ada `4× RTX 4090` `2 × 4` Pareto Matrix

All 8 Strata-AGX configurations were evaluated identically on `4× RTX 4090` (`96 GiB`, `512K` resident KV, `VmSwap = 0 MiB`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig3_quality_lift_pareto_and_parity_dark.png">
  <img src="assets/fig3_quality_lift_pareto_and_parity_light.png" alt="Quality-Lift Pareto Frontier and Paired Accuracy Forest Plot">
</picture>

| Configuration (`4× RTX 4090`) | Quant | PLE | LoRA | Pooled Acc. | Macro Acc. | `16`-User `512`-tok Decode | Host RSS (GiB) | Boot Min Free VRAM (MiB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Strata-AGX (`IQ3_XXS`, `Q8_0 PLE`)** | `IQ3_XXS` | `Q8_0` | None | 73.59% | 72.39% | **2,537.4 tok/s** | **34.53** | 3,066 |
| Strata-AGX (`IQ3_XXS`, `Q8_0 PLE` + LoRA) | `IQ3_XXS` | `Q8_0` | `jamesarslan` | 74.13% | 72.73% | 1,852.6 tok/s | 34.57 | 3,048 |
| Strata-AGX (`IQ3_XXS`, `BF16 PLE`) | `IQ3_XXS` | `BF16` | None | 73.59% | 72.43% | 2,376.8 tok/s | 52.32 | 3,066 |
| **Strata-AGX (`IQ3_XXS`, `BF16 PLE` + LoRA)** | `IQ3_XXS` | `BF16` | `jamesarslan` | **76.32%** | **73.91%** | 1,824.2 tok/s | 52.45 | 3,048 |
| **Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE`)** | `Q3_K_XXS` | `Q8_0` | None | **74.50%** | **72.73%** | **2,262.0 tok/s** | 42.43 | 2,308 |
| Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE` + LoRA) | `Q3_K_XXS` | `Q8_0` | `jamesarslan` | 73.22% | 71.33% | 1,392.8 tok/s | 34.52 | 3,366 |
| Strata-AGX (`Q3_K_XXS`, `BF16 PLE`) | `Q3_K_XXS` | `BF16` | None | 70.86% | 69.42% | 2,234.4 tok/s | 52.39 | 3,376 |
| Strata-AGX (`Q3_K_XXS`, `BF16 PLE` + LoRA) | `Q3_K_XXS` | `BF16` | `jamesarslan` | 71.40% | 69.38% | 1,387.8 tok/s | 52.43 | 3,366 |

### Key Tradeoff Findings
1. **Unfused LoRA Throughput Tax:** Adding `jamesarslan` LoRA reduces `16`-user decode throughput by **`-28.1%`** on `IQ3_XXS` (`2,537 → 1,824 tok/s`) and **`-38.4%`** on `Q3_K_XXS` (`2,262 → 1,393 tok/s`), because dynamic LoRA adapters are applied outside the fused MoE/attention paths.
2. **`BF16 PLE` Host RAM Cost:** Switching `PLE` from `Q8_0` to `BF16` adds **`+17.9 GiB`** resident host RAM (`34.5 → 52.5 GiB`, `91.2%` `2 MiB` THP on Ada), leaving zero swap on `91.9 GiB` RAM servers while tightening budgets on `64 GiB` workstations.
3. **Why `Q3_K_XXS` (`Q8_0 PLE`) Won Its Quant Track:** Adding `BF16 PLE` and/or LoRA on `Q3_K_XXS` did not improve Pareto screen macro accuracy (`72.73% → 69.38%–71.33%`), making base `Q3_K_XXS + Q8_0 PLE` both fastest and highest-scoring in that quant family (`2.057 tok/J` at `16` users).

---

## 3. Full Certification Results (`4× RTX 4090`, Same-Quant Paired McNemar)

Every delta compares **exact matching quantizations** (`IQ3_XXS` vs. Vanilla `IQ3_XXS`; `Q3_K_XXS` vs. Vanilla `Q3_K_XXS`) with committed `EVAL-1` (BFCL irrelevance polarity) and `EVAL-2` (GPQA markdown heading regex) scorer fixes:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig6_head_to_head_capability_grid_dark.png">
  <img src="assets/fig6_head_to_head_capability_grid_light.png" alt="Ada 4x RTX 4090: Complete Matched 7-Domain Capability Grid across all 5 Qwen4-35B-A3B arms">
</picture>

| Benchmark | Vanilla `IQ3_XXS` | Strata-AGX `IQ3_XXS` | Strata-AGX `IQ3_XXS + BF16 PLE + LoRA` | Vanilla `Q3_K_XXS` | Strata-AGX `Q3_K_XXS` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **GPQA-Diamond (`t=0`, `n=198`)** | 78.79% (`156/198`) | 81.31% (`161/198`) | 79.80% (`158/198`) | 81.31% (`161/198`) | **82.83% (`164/198`)** |
| **GPQA-Diamond (`avg@3`, `n=594`)** | 78.96% (`469/594`) | 80.98% (`481/594`) | 81.14% (`482/594`) | **82.83% (`492/594`)** | 79.97% (`475/594`) |
| **MMLU-Pro (`n=1,000`)** | 71.30% (`713/1,000`) | 71.80% (`718/1,000`) | **73.40% (`734/1,000`)** | 71.90% (`719/1,000`) | 70.60% (`706/1,000`) |
| **LiveBench Reasoning (`avg@3`, `n=600`)** | **87.67% (`526/600`)** | 86.00% (`516/600`) | 84.67% (`508/600`) | 85.00% (`510/600`) | 87.33% (`524/600`) |
| **AIME 2025 (`t=0`, `n=30`)** | 80.00% (`24/30`) | 80.00% (`24/30`) | 80.00% (`24/30`) | **83.33% (`25/30`)** | 63.33% (`19/30`) |
| **AIME 2025 (`avg@3`, `n=90`)** | **86.67% (`78/90`)** | 77.78% (`70/90`) | 81.11% (`73/90`) | 81.11% (`73/90`) | 76.67% (`69/90`) |
| **HMMT Feb 2025 (`t=0`, `n=30`)** | 46.67% (`14/30`) | **60.00% (`18/30`)** | 46.67% (`14/30`) | 46.67% (`14/30`) | 50.00% (`15/30`) |
| **HMMT Feb 2025 (`avg@3`, `n=90`)** | 47.78% (`43/90`) | 48.89% (`44/90`) | **53.33% (`48/90`)** | 47.78% (`43/90`) | 47.78% (`43/90`) |
| **HumanEval+ (`avg@3`, `n=492`)** | 78.05% (`384/492`) | **82.52% (`406/492`)** | 79.88% (`393/492`) | 80.89% (`398/492`) | **75.20% (`370/492`)*** |
| **LiveCodeBench (`16K`, `n=400`)** | 64.75% (`259/400`) | **66.00% (`264/400`)** | 62.50% (`250/400`) | 63.00% (`252/400`) | 61.75% (`247/400`) |
| **Aider Polyglot (`n=60`)** | **36.67% (`22/60`)** | 30.00% (`18/60`) | 31.67% (`19/60`) | 33.33% (`20/60`) | 31.67% (`19/60`) |
| **LoCoDiff (`n=60`, `4K` cap†)** | 20.00% (`12/60`) | **26.67% (`16/60`)** | 23.33% (`14/60`) | 23.33% (`14/60`) | 18.33% (`11/60`) |
| **BFCL Schema (`n=5,051`, corrected)** | 76.38% (`3,858/5,051`) | 76.88% (`3,883/5,051`) | **80.12% (`4,047/5,051`)*** | 77.65% (`3,922/5,051`) | **78.92% (`3,986/5,051`)*** |
| — *Valid Tool Calls (`n=3,929`)* | 95.24% | 95.09% | 94.99% | 95.24% | **95.93%*** |
| — *Irrelevance Refusal (`n=1,122`)* | 10.34% | 13.10% | **28.07%*** | 16.04% | **19.34%*** |
| **BFCL Multi-Turn (`n=150`)** | **98.00% (`147/150`)** | 97.33% (`146/150`) | 96.00% (`144/150`) | **98.00% (`147/150`)** | 96.67% (`145/150`) |
| **MRCR (`avg@3`, `n=288`)** | 69.44% (`200/288`) | **83.33% (`240/288`)*** | **84.72% (`244/288`)*** | 67.71% (`195/288`) | **89.24% (`257/288`)*** |
| **RULER (Within-Ceiling / Raw `54`)** | 100.0% / 55.6% | **100.0% / 88.9%*** | **100.0% / 88.9%*** | 100.0% / 55.6% | **100.0% / 88.9%*** |
| **Terminal-Bench 2.0 (`n=30`)** | 63.33% (`19/30`) | **73.33% (`22/30`)** | 63.33% (`19/30`) | 70.00% (`21/30`) | **73.33% (`22/30`)** |

<sub>`*` Statistically significant vs. same-quant Upstream Vanilla (`BH-FDR q < 0.05`). Only ONE regression reached significance: `Q3_K_XXS` `HumanEval+` (`-5.69 pp`, `p = 0.0026, q = 0.0126`). †`LoCoDiff` `4,096`-token completion cap hit on `68.3%` (`41/60`) of prompts across all Ada arms.</sub>

---

## 4. Published External Reference Context (Different Harnesses — Do Not Splice)

To situate local 3-bit `Qwen4-35B-A3B` performance honestly in history and against full-precision weights, the table below lists **independently published upstream scores** (clearly labeled as separate harnesses/sampling protocols — never directly compared in paired tests):

| Model / Reference | Release Era | Precision / Type | GPQA-Diamond | AIME 2025 | MMLU-Pro | Terminal-Bench 2.0 | Source |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Alibaba `Qwen4-35B-A3B`** | Late 2026 | Full `BF16` (35B / 3B active) | ~86.9%–87.1% | — *(94.0% AIME 26)* | ~84.9% | — | Official model card / repro logs |
| **ISTA-DASLab `IQ3_XXS`** | Late 2026 | GSQ-RCO `3.25 bpw` | ~100.2% task-avg retention vs. `BF16` | — | — | — | Hugging Face model card |
| **ISTA-DASLab `Q3_K_XXS`** | Late 2026 | GSQ-RCO `3.00 bpw` | ~96.9% task-avg retention vs. `BF16` | — | — | — | Hugging Face model card |
| **`Claude Sonnet 4`** (Ext. Thinking) | Mid-2025 | Closed API | 75.5%–78% | ~74% | — | — | Anthropic / Artificial Analysis |
| **`Claude Opus 4`** | Mid-2025 | Closed API | 74.9% | — | — | — | Anthropic launch disclosure |
| **`OpenAI o3` / `Gemini 2.5 Pro`** | Mid-2025 | Closed API | ~84%–86.4% | ~84%–88.0% | — | — | Published model reports |
| **`Claude Opus 4.6`** *(6–9 mo prior)* | Feb 2026 | Closed API | ~91.3% | — | — | ~65.4% | Anthropic / Terminal-Bench leaderboard |
| **`Claude Opus 4.8`** *(6–9 mo prior)* | May 2026 | Closed API | ~92.0%–93.6% | — | — | ~74.6% *(Terminal-Bench 2.1)* | Published leaderboard reports |

**Honest Positioning:** On a single `4× RTX 4090` box running 3-bit weights, `Strata-AGX (Qwen4-35B-A3B)` matches or exceeds **mid-2025 Western frontier APIs** (`Sonnet 4` / `Opus 4`) on graduate science (`81.0%–82.8%` GPQA), competition math (`80.0%` AIME 2025 `t=0`), and agentic terminal tasks (`73.3%` Terminal-Bench 2.0), while trailing **6–9 month old Western flagships** (`Opus 4.6` / `Opus 4.8`) by roughly `~9–11 pp` on graduate science (`GPQA-Diamond`) — at a fraction of the operating cost (see [docs/BENCHMARKS.md#5-energy-efficiency-and-dec-2026-roi](BENCHMARKS.md#5-energy-efficiency-and-dec-2026-roi)).

---

## 5. Which Configuration Should You Run? (4-Profile Guide)

| Goal | Recommended Config | Hardware | Key Strength |
| --- | --- | --- | --- |
| **Max Multi-Agent Throughput** | `configs/qwen4-35b-iq3xxs-4x4090.json` (`Q8_0 PLE`, no LoRA) | `4× RTX 4090` | **52.4K tok/s** prefill, **2,537 tok/s** `16`-user decode, `34.5 GiB` RAM |
| **Best Tool-Refusal / Strict Agentic** | `IQ3_XXS + BF16 PLE + jamesarslan LoRA` | `4× RTX 4090` (`>= 96 GiB` RAM) | **76.32%** Pareto screen pooled, **`+17.7 pp`** BFCL irrelevance refusal |
| **Best Energy / High-Precision Dense** | `configs/qwen4-35b-q3kxxs-4x4090.json` (`Q8_0 PLE`, no LoRA) | `4× RTX 4090` | **2.057 tok/J** (`135 Wh/1M`), **89.24%** MRCR, **73.33%** Terminal-Bench 2.0 |
| **Consumer Desktop Workstation** | `configs/qwen4-35b-q3kxxs-2x3090-asym.json` (or `iq3xxs`) | `2× RTX 3090` (`300 W`/GPU cap) | **`4 × 512K`**, `2.5 GiB` display reserve, **`79.8 tpm`** async chaos |
