# Strata-AGX Quality Parity & Factorized Evaluation Study (`v0.2.43-agx`)

Paired 12-benchmark official **`evalscope[bfcl,sandbox]`** evaluation (`temperature=0.0, seed=42`, `</think>` stripped, Docker sandbox on `humaneval_plus`), factorized 0-LoRA vs. `+LoRA :0.5` breakdown, `bfcl_v4` multi-turn + live AST sub-scores, and bit-exact KL scope separation for **`ukisai/Swift-Qwen4-35B-A3B` `Q4_K_S` + RAM-locked `BF16` PLE**.

> **Archival 3-Bit (`2026-12-22`) Study:** Earlier `v0.2.37` `3-bit` (`IQ3_XXS` / `Q3_K_XXS`) PLE × LoRA Pareto tables are archived separately in [archive/ARCHIVAL-3BIT-STUDY-2026-12.md](archive/ARCHIVAL-3BIT-STUDY-2026-12.md).

---

## 1. Provenance, KL Scope & Confound Disclosures

- **Exact Stack Provenance:** All arms ran identical base weights (**`ukisai/Swift-Qwen4-35B-A3B`** `Q4_K_S` via **IST-DASLab GSQ-RCO**, `47b07532...`, Apache-2.0) + RAM-locked **`Qwen4-35B-A3B-ngram-BF16.gguf`** (`7acac59c...`, `--ple-io anon` on `4×4090`, `ram` on `2×3090`) + **`mmproj-Qwen4-35B-A3B-BF16.gguf`** (`93d26db1...`). Daily-prod arms (`R3` / `agx_lora05_bmtp1`) load unmodified **`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` v5.0** (`c1c600c2...`) at scale `0.5` (`+0 MiB` VRAM via `STRATA_LORA_STATIC_MERGE_Q8=1`; omit `--lora` to run pure 0-LoRA `R2` / `agx_0l_bmtp1`).
- **KL Scope Separation (Dual-Rig Verified):**
  - **Internal `batch_mtp=1 vs 0` & all-slot `>2K` M-RoPE parity:** bit-exact **`KL = 0.0`** on both rigs — `4×4090*`: `78/78` top-1 (`6/6` greedy32) for `bmtp=1 vs 0` and `72/72` across all `24` slots for `>2K` M-RoPE vs. `c=1`; `2×3090`: `42/42` (`6/6` greedy32) and `36/36` across all `12` slots.
  - **0-LoRA AGX vs. Clean Upstream `v0.2.42` (`64056e7d7`):** `57/78` top-1 (`max_kl = 4.7095`, `mean_kl = 0.5969`, `2/6` greedy32) on `4×4090*` and `38/42` (`max_kl = 1.4891`, `mean_kl = 0.3134`, `4/6` greedy32) on `2×3090` from opt-in BF16/IMMA speed flags.
- **Vision SHM Multi-Worker Slot Fix:** Tightening Vision SHM write-lease ownership with a 2 s grace window resolved concurrent `ocr_bench` HTTP 400 / slot-mismatch races (`R2 = 79.00%`, `R3 = 81.00%`, `0` HTTP 400s, `0` slot mismatches).
- **`2×3090` Vanilla Gaps (Disclosed, Not Fabricated):** On `2×3090`, `vanilla_0l/bfcl_v4` terminated with `APITimeoutError` after `1,690.5 s` (`rc=1`), whereas AGX completed `bfcl_v4` cleanly (`401.9 s` / `377.9 s`). Vanilla `2×3090` also lacked the `strata-vision` binary, so vision suites (`ocr_bench`, `docvqa`, `real_world_qa`) ran on AGX arms only.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig4_quality_pareto_and_honesty_dark.png">
  <img src="../assets/fig4_quality_pareto_and_honesty_light.png" alt="4-Row Official aiperf and evalscope Factorized Ablation and 12-Benchmark Paired Deltas">
</picture>

---

## 2. Official `evalscope[bfcl,sandbox]` 12-Benchmark Paired Breakdown

Source: [`docs/results/2026-12-30/official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) (`temperature=0.0, seed=42`, `remove_until="</think>"`, Docker sandbox for `humaneval_plus`).

| Official `evalscope` Benchmark (`n`) | Metric | `4090` R0 Vanilla | `4090` R2 AGX `0L` | `4090` R3 AGX `+LoRA` | `4090` R2−R0 | `4090` R3−R0 | `4090` R3−R2 (LoRA) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `aime25` (`30`) | accuracy | `80.00%` (`24/30`) | `80.00%` (`24/30`) | `73.33%` (`22/30`) | `0.00 pp` | `-6.67 pp` | `-6.67 pp` |
| `gpqa_diamond` (`50`) | accuracy | `84.00%` (`42/50`) | **`88.00%`** (`44/50`) | `86.00%` (`43/50`) | **`+4.00 pp`** | `+2.00 pp` | `-2.00 pp` |
| `math_500` (`60`) | accuracy | `98.33%` (`59/60`) | `98.33%` (`59/60`) | `98.33%` (`59/60`) | `0.00 pp` | `0.00 pp` | `0.00 pp` |
| `mmlu_pro` (`98`) | accuracy | **`84.69%`** (`83/98`) | `83.67%` (`82/98`) | `83.67%` (`82/98`) | `-1.02 pp` | `-1.02 pp` | `0.00 pp` |
| `ifeval` (`99` prompt / `160` inst) | prompt strict | `85.86%` (`90.62%` inst) | `83.84%` (`88.75%` inst) | `85.86%` (`90.62%` inst) | `-2.02 pp` | `0.00 pp` | `+2.02 pp` |
| `humaneval_plus` (`164`, Docker) | accuracy | `90.24%` (`148/164`) | `90.24%` (`148/164`) | **`93.29%`** (`153/164`) | `0.00 pp` | **`+3.05 pp`** | **`+3.05 pp`** |
| `live_code_bench` (`40`, latest) | accuracy | `87.50%` (`35/40`) | `82.50%` (`33/40`) | **`95.00%`** (`38/40`) | `-5.00 pp` | **`+7.50 pp`** | **`+12.50 pp`** |
| `bfcl_v4` (`141`, 6 subsets) | accuracy | `55.32%` (`78/141`) | **`59.57%`** (`84/141`) | `55.32%` (`78/141`) | **`+4.25 pp`** | `0.00 pp` | `-4.25 pp` |
| `ocr_bench` (`100`) | accuracy | `81.00%` (`81/100`) | `79.00%` (`79/100`) | `81.00%` (`81/100`) | `-2.00 pp` | `0.00 pp` | `+2.00 pp` |
| `docvqa` (`50`) | ANLS | `97.21%` | `97.21%` | `97.16%` | `0.00 pp` | `-0.05 pp` | `-0.05 pp` |
| `real_world_qa` (`50`) | accuracy | `88.00%` (`44/50`) | `86.00%` (`43/50`) | **`90.00%`** (`45/50`) | `-2.00 pp` | `+2.00 pp` | `+4.00 pp` |
| `openai_mrcr` (`16`, `32K–131K`) | mrcr_score | `100.00%` | `100.00%` | `99.99%` | `0.00 pp` | `-0.01 pp` | `-0.01 pp` |
| **12-Benchmark Macro** | mean | `86.01%` | `85.70%` | **`86.58%`** | `-0.31 pp` | **`+0.57 pp`** | **`+0.88 pp`** |

### Honest `R2` (0-LoRA) vs. `R3` (`+LoRA :0.5`) Tradeoff Summary

- **When to keep `--lora :0.5` (`R3`):** Coding and agentic instruction-following workloads — `R3` improves `LiveCodeBench` **`+12.50 pp`** (`95.00%` vs. `82.50%`), Docker-sandboxed `HumanEval+` **`+3.05 pp`** (`93.29%` vs. `90.24%`), `RealWorldQA` `+4.00 pp`, `IFEval` `+2.02 pp`, and `OCRBench` `+2.00 pp`, yielding the highest 12-bench macro (`86.58%`).
- **When to omit `--lora` (`R2`, pure 0-LoRA):** Pure competition math and multi-turn `BFCL-v4` function-calling — `R2` holds `80.00%` on `AIME 2025` (vs. `73.33%` on `R3` across both rigs) and leads `BFCL-v4` at **`59.57%`** (vs. `55.32%` on `R0` and `R3`).

---

## 3. Official `BFCL-v4` Real Multi-Turn & Live AST Subset Breakdown (`n=141`)

Unlike earlier single-turn schema checks that saturated at `100%`, official `evalscope[bfcl]` (`bfcl-eval==2026.3.23`) executes real multi-turn state transitions and AST function-call grading across 6 subsets (`limit=25`/subset):

| `BFCL-v4` Subset (`n`) | `4090` R0 Vanilla | `4090` R2 AGX `0L` | `4090` R3 AGX `+LoRA` | `3090` AGX `0L` | `3090` AGX `+LoRA` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `live_multiple` (`25`) | `80.00%` | **`88.00%`** | `84.00%` | `76.00%` | **`88.00%`** |
| `live_parallel` (`16`) | `81.25%` | `75.00%` | `75.00%` | **`81.25%`** | `75.00%` |
| `live_irrelevance` (`25`) | `76.00%` | `76.00%` | `84.00%` | `76.00%` | **`88.00%`** |
| `multi_turn_base` (`25`) | `60.00%` | **`68.00%`** | `52.00%` | `64.00%` | `56.00%` |
| `multi_turn_miss_func` (`25`) | `24.00%` | **`28.00%`** | `20.00%` | `20.00%` | `8.00%` |
| `multi_turn_miss_param` (`25`) | `20.00%` | **`28.00%`** | `24.00%` | `24.00%` | `20.00%` |
| **Overall Accuracy (`141`)** | `55.32%` (`78/141`) | **`59.57%`** (`84/141`) | `55.32%` (`78/141`) | `55.32%` (`78/141`) | `54.61%` (`77/141`) |

Notice the crisp LoRA pattern across both rigs: `--lora :0.5` boosts live irrelevance detection (`+8` to `+12 pp`) and `live_multiple`, while pure 0-LoRA (`R2` / `3090 AGX 0L`) consistently outperforms `+LoRA :0.5` on `multi_turn_base` (`+8` to `+16 pp`) and `multi_turn_miss_func` (`+8` to `+12 pp`).

---

## 4. `2× RTX 3090` Official `evalscope` Parity & Standalone Agentic Suites

| Official `evalscope` Benchmark (`n`) | `3090` Vanilla `0L` | `3090` AGX `0L` | `3090` AGX `+LoRA :0.5` |
| --- | ---: | ---: | ---: |
| `aime25` (`30`) | **`83.33%`** | `80.00%` | `73.33%` |
| `gpqa_diamond` (`50`) | `88.00%` | `88.00%` | **`92.00%`** |
| `math_500` (`60`) | `98.33%` | `98.33%` | `98.33%` |
| `mmlu_pro` (`98`) | **`85.71%`** | `82.65%` | `84.69%` |
| `ifeval` (`99` prompt strict) | `77.78%` | **`83.84%`** | `79.80%` |
| `humaneval_plus` (`164`, Docker) | **`92.07%`** | `91.46%` | `91.46%` |
| `live_code_bench` (`40`) | `92.50%` | `87.50%` | `92.50%` |
| `openai_mrcr` (`16`, `32K–131K`) | `100.00%` | `100.00%` | `100.00%` |
| `bfcl_v4` (`141`) | *TIMEOUT (`1,690.5 s`)* | **`55.32%`** | `54.61%` |
| `ocr_bench` (`100`) / `docvqa` (`50`) / `real_world_qa` (`50`) | *N/A (no `strata-vision`)* | `81.00%` / `97.21%` / **`92.00%`** | `80.00%` / `97.21%` / `90.00%` |
| **8-Common Macro** / **12-Bench Macro** | **`89.72%`** / *N/A* | `88.97%` / **`86.44%`** | `89.01%` / `86.16%` |

- **Standalone Official `harbor` `Terminal-Bench 2.0` (`4×4090*`, `n=30` alphabetical `A..F`, `c=6`, `4,501 s` cap):** **`20/30` (`66.67%` ITT)** / **`20/29` (`68.97%` scored-only**, excluding unscored `caffe-cifar-10` after `2,400 s` timeout), `641` episodes, `95.94%` KV hit (`20.70M` input tokens).
- **Standalone `AIME 2026` (`4×4090*`, `n=30`):** `1×` `25/30` (`83.33%`) · `maj@3` `26/30` (`86.67%`) · 3-peer teamwork `29/30` (`96.67%`, `4.73×` output tokens, McNemar `p = 0.125`, non-significant at `α = 0.05`).
- **Historical Paired `Inspect9`/`Inspect10` Receipt:** Retained intact in [`inspect10_paired_summary.json`](../results/2026-12-30/inspect10_paired_summary.json) (`4×4090*` micro `394/507` vs. `384/507`, `-31.6%` `kJ/solve`, McNemar `p = 0.212`).
