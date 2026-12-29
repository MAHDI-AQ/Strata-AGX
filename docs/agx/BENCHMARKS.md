# Strata-AGX Benchmark & Qualification Reference

Comprehensive standalone serving, energy, token-efficiency, quality-lift, paired statistical parity, and matched cross-model benchmarks for `Strata-AGX` across **Ada Lovelace (`4× RTX 4090`, `96 GiB`)** and **Ampere (`2× RTX 3090`, `48 GiB`, `300 W`/GPU cap)**.

---

## Hardware, OS, Driver & Power Disclosure

Every Upstream Vanilla and Strata-AGX comparison runs on identical hardware, OS, PCIe topology, and uniform clock settings within each rig. **Ada and Ampere results are reported strictly in separate standalone tables — never spliced across rigs.**

| Component | Flagship Server (`4× RTX 4090`, Ada `sm_89`) | Consumer Workstation (`2× RTX 3090`, Ampere `sm_86`) |
| --- | --- | --- |
| **GPUs** | `4× NVIDIA RTX 4090` (`24 GiB` each, `96 GiB` total, `72 MiB` L2/GPU) | `2× NVIDIA RTX 3090` (`24 GiB` each, `48 GiB` total, `6 MiB` L2/GPU) |
| **Power Cap & PSU** | Stock/uniform clocks (`<= 75°C` cap) | **Locked `300 W`/GPU cap** (`1000 W` PSU, `<= 75°C` cap) |
| **Host CPU & RAM** | `AMD Ryzen 9 5950X`, `91.9 GiB` DDR4 (`VmSwap = 0 MiB`) | Consumer desktop CPU, `64 GiB` DDR5 (`CUDA_DEVICE_ORDER=PCI_BUS_ID`) |
| **PCIe & Storage** | PCIe Gen4 `x8/x4`, `0` GPU P2P, `MRRS 4096 B`, Gen4 NVMe (`O_DIRECT`) | Desktop PCIe, Gen4 NVMe (read-only `mmap` for hybrid PLE tests) |
| **OS & Toolchain** | Ubuntu 24.04 LTS (`x86_64`), CUDA 12.4, `g++-13` | Linux/WSL2 (`x86_64`), CUDA 12.4, `g++-13` |

---

## Methodology and Scorer Disclosures

All metrics trace directly to [docs/results/2026-12-21/dual_rig_showcase_summary.json](../results/2026-12-21/dual_rig_showcase_summary.json) and [docs/results/2026-12-21/token_efficiency_summary.json](../results/2026-12-21/token_efficiency_summary.json). Three scoring/reporting corrections committed in this repository apply across all `Qwen4-35B-A3B` tables:

1. **`EVAL-1` — BFCL Schema Irrelevance Polarity Fix:** Fixed inverted `expect_irrelevance=True` polarity in `scorecard_stats.validate_strict_json_or_tool_call`. The previous scorer rewarded hallucinated tool calls on irrelevance prompts and failed proper refusals. We report corrected overall (`n=5,051`), valid tool calls (`n=3,929`), and irrelevance refusal (`n=1,122`) side-by-side.
2. **`EVAL-2` — GPQA Markdown Heading Regex Fix:** Added markdown heading + bold choice pattern (`## Answer\n\n**C.`) to `inspect_tasks._MMLU_CHOICE_PATTERNS`, recovering answers previously mis-parsed by fallback letter matching.
3. **`RULER` Normalization:** Reports both **within-ceiling accuracy** (`48/48 = 100.0%` on `512K` Strata-AGX arms vs. `30/30 = 100.0%` on `320K` Upstream Vanilla) and **raw 54-prompt accuracy** (`48/54 = 88.89%` vs. `30/54 = 55.56%`, where tokenizer-expanded prompts exceed `320K`/`512K`).
4. **`LoCoDiff` `4,096`-Token Completion Cap:** `68.3%` (`41/60`) of `LoCoDiff` cases hit `max_tokens=4096` across all Ada arms (`66.7%–68.3%` on Ampere).
5. **Known Engine Audit Finding (Ada `W8_SAFE` Bypass):** In this 2026-12-21 snapshot, `STRATA_QWEN4_W8_SAFE=3` was bypassed under `STRATA_SHARED_KV_POOL=1` on Ada (`mean KL = 1.725`, `max KL = 4.411` on `IQ3_XXS`; `mean KL = 1.327`, `max KL = 2.662` on `Q3_K_XXS`). Ampere INT8 TC remained clean (`mean KL = 0.011–0.079`, `30/30` top-1). Surgical fixes are queued for the next precision release.

---

## 1. `Qwen4-35B-A3B` on `4× RTX 4090` (`96 GiB`, Ada `sm_89`)

<sub>Best Safe Upstream Vanilla caps at `320K` (`4,930 MiB` boot min free VRAM); at matched `512K`, Upstream Vanilla drops to `268 MiB` boot min free VRAM and fails the `600 MiB` hardware safety floor.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig1_ada_serving_scaling_dark.png">
  <img src="../assets/fig1_ada_serving_scaling_light.png" alt="Ada 4x RTX 4090 Cold Prompt Processing, Multi-User Decode Scaling, and 16x512K Pool">
</picture>

### 1A. Cold Prompt Processing Curve (`4K–320K`, Single User, `0` Cached Tokens)

| Arm (`4× RTX 4090`, `96 GiB`) | Max Ctx | `4K` | `8K` | `16K` | `32K` | `64K` | `128K` | `256K` | `320K` | Avg Power (GPU / Total W) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Upstream Vanilla (`IQ3_XXS`)** | `320K` | 8,832 | 11,954 | 15,428 | 18,423 | 20,344 | 21,040 | Fail | Fail | 782 / 958 |
| **Upstream Vanilla (`Q3_K_XXS`)** | `320K` | 7,247 | 10,312 | 13,596 | 16,660 | 18,447 | 19,214 | Fail | Fail | 938 / 1,131 |
| **Strata-AGX (`IQ3_XXS`, `Q8_0 PLE`)** | `512K` | **19,499** | **30,216** | 40,884 | **48,225** | **52,352** | **50,980** | **50,652** | **47,166** | 1,215 / 1,445 |
| Strata-AGX (`IQ3_XXS`, `Q8_0 PLE` + LoRA) | `512K` | 16,793 | 25,409 | 33,596 | 39,404 | 42,542 | 42,240 | 42,331 | 40,024 | 1,244 / 1,473 |
| Strata-AGX (`IQ3_XXS`, `BF16 PLE`) | `512K` | 19,296 | 30,274 | **41,122** | 48,212 | 52,190 | 50,902 | 50,310 | 47,023 | 1,285 / 1,521 |
| Strata-AGX (`IQ3_XXS`, `BF16 PLE` + LoRA) | `512K` | 17,150 | 25,758 | 33,893 | 39,517 | 42,706 | 42,333 | 42,316 | 40,118 | 1,292 / 1,525 |
| **Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE`)** | `512K` | 18,212 | 27,729 | 36,866 | 42,780 | 46,026 | 45,441 | 45,324 | 42,653 | 1,256 / 1,489 |
| Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE` + LoRA) | `512K` | 17,485 | 26,529 | 34,959 | 40,306 | 43,521 | 43,181 | 42,967 | 40,587 | 1,323 / 1,559 |
| Strata-AGX (`Q3_K_XXS`, `BF16 PLE`) | `512K` | 18,277 | 27,632 | 36,857 | 42,767 | 45,959 | 45,371 | 45,231 | 42,527 | 1,338 / 1,578 |
| Strata-AGX (`Q3_K_XXS`, `BF16 PLE` + LoRA) | `512K` | 17,274 | 26,482 | 35,074 | 40,542 | 43,636 | 43,193 | 43,171 | 40,784 | 1,321 / 1,557 |

<sub>Units: `tok/s` (HTTP gateway). The `480K` rung is not yet recorded in the Ada summary JSON.</sub>

### 1B. Multi-User Decode Scaling (`512`-tok Steady & `128`-tok Short), Latency & Energy

| Arm (`4× RTX 4090`) | `512`-tok `c=1 / c=4 / c=8 / c=16` (tok/s) | `128`-tok `c=1 / c=4 / c=8 / c=16` (tok/s) | `c=16` `TTFT p50` / `ITL p95` (ms) | `c=16` `tok/J` (`Wh/1M`) |
| --- | ---: | ---: | ---: | ---: |
| **Upstream Vanilla (`IQ3_XXS`, `320K`)** | 126.9 / 451.8 / 867.1 / 1,548.6 | 142.3 / 449.5 / 681.6 / 1,082.2 | 459.4 / 17.66 | 1.384 (200.8) |
| **Upstream Vanilla (`Q3_K_XXS`, `320K`)** | 124.0 / 442.3 / 830.3 / 1,496.4 | 91.7 / 436.2 / 669.1 / 1,046.8 | 481.9 / 18.20 | 1.340 (207.3) |
| **Strata-AGX (`IQ3_XXS`, `Q8_0 PLE`)** | **337.2 / 1,023.4 / 1,788.7 / 2,537.4** | **256.9** / 408.7 / **1,276.5 / 1,689.9** | **323.6 / 9.88** | 1.763 (157.6) |
| Strata-AGX (`IQ3_XXS`, `Q8_0 PLE` + LoRA) | 280.1 / 936.4 / 1,380.0 / 1,852.6 | 242.8 / 333.1 / 872.1 / 1,074.5 | 728.8 / 11.76 | 1.337 (207.8) |
| Strata-AGX (`IQ3_XXS`, `BF16 PLE`) | **344.9** / 822.5 / 1,519.6 / 2,376.8 | 242.6 / 362.6 / 1,083.5 / **1,752.3** | 357.9 / 10.16 | 2.020 (137.5) |
| Strata-AGX (`IQ3_XXS`, `BF16 PLE` + LoRA) | 286.4 / 942.3 / 1,372.7 / 1,824.2 | 223.4 / 342.6 / 872.7 / 1,059.5 | 764.4 / 11.74 | 1.312 (211.8) |
| **Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE`)** | 278.1 / 903.5 / 1,450.6 / 2,262.0 | 199.9 / 403.3 / 950.2 / 1,515.7 | 344.8 / 10.37 | **2.057 (135.0)** |
| Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE` + LoRA) | 285.0 / 828.4 / 1,117.1 / 1,392.8 | 194.2 / 278.0 / 552.1 / 612.8 | 1,809.0 / 10.85 | 1.065 (260.8) |
| Strata-AGX (`Q3_K_XXS`, `BF16 PLE`) | 313.1 / **1,033.4** / 1,640.4 / 2,234.4 | 212.7 / **482.9** / 987.2 / 1,471.1 | 386.5 / 10.48 | 1.706 (162.8) |
| Strata-AGX (`Q3_K_XXS`, `BF16 PLE` + LoRA) | 282.5 / 830.6 / 1,122.1 / 1,387.8 | 198.9 / 277.4 / 550.0 / 614.3 | 1,803.6 / 10.78 | 1.018 (272.8) |

### 1C. Chaos Stability, Memory Footprint & NVMe Endurance (`4× RTX 4090`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig2_multi_agent_stability_and_latency_dark.png">
  <img src="../assets/fig2_multi_agent_stability_and_latency_light.png" alt="16-Agent Stability and Sub-10 ms Inter-Token Tail Latency">
</picture>

| Arm (`4× RTX 4090`) | Realistic Async Chaos | Quick Chaos | Host RSS / Peak (GiB) | `2 MiB` THP | Boot / Post Free VRAM (MiB) | `VmSwap` (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Upstream Vanilla (`IQ3_XXS`)** | FAIL (`30` stalls > 2s) | FAIL (`190` stalls > 2s) | 40.3 / 40.3 | 0.0% | 4,930 / 4,060 | 0.0 |
| **Upstream Vanilla (`Q3_K_XXS`)** | FAIL (`167` stalls > 2s) | FAIL (`235` stalls > 2s) | 31.8 / 31.8 | 0.0% | 5,238 / 4,368 | 0.0 |
| **Strata-AGX (`IQ3_XXS`, `Q8_0 PLE`)** | **PASS** (`0` stalls) | FAIL (`canary_corruption=1`†) | 34.5 / 44.9 | 85.7% | 3,066 / 1,700 | 0.0 |
| **Strata-AGX (`IQ3_XXS`, `BF16 PLE` + LoRA)** | **PASS** (`0` stalls) | **PASS** | 52.4 / 52.8 | **91.2%** | 3,048 / 1,664 | 0.0 |
| **Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE`)** | **PASS** (`0` stalls) | **PASS** | 42.4 / 42.5 | 64.6% | 2,308 / 2,098 | 0.0 |
| Strata-AGX (`Q3_K_XXS`, `BF16 PLE`) | **PASS** (`0` stalls) | **PASS** | 52.4 / 52.7 | **91.3%** | 3,376 / 1,614 | 0.0 |

<sub>†Disclosed openly: `Strata-AGX (IQ3_XXS)` recorded `canary_corruption_count=1` on the quick chaos probe while passing realistic async chaos cleanly (`0` stalls). `NVMe temp max = 34.9°C` across all runs (`0` bytes written on Strata-AGX `IQ3_XXS` and `Q3_K_XXS` base arms).</sub>

### 1D. Full Accuracy & Paired McNemar Tests (`4× RTX 4090`, Same-Quant)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig4_quality_pareto_and_honesty_dark.png">
  <img src="../assets/fig4_quality_pareto_and_honesty_light.png" alt="Quality-Lift Pareto Frontier and Matched Same-Quant Paired Deltas">
</picture>

Full 19-metric accuracy tables (including `EVAL-1`/`EVAL-2` raw vs. corrected flips, `BFCL` valid vs. irrelevance splits, `RULER` normalized vs. raw, and Wilson 95% CIs) live in [QUALITY-LIFT.md](QUALITY-LIFT.md#3-full-certification-results-4-rtx-4090-same-quant-paired-mcnemar). Key paired McNemar highlights (`BH-FDR q < 0.05` marked `*`):

- **`Strata-AGX (IQ3_XXS)` vs. `Upstream Vanilla (IQ3_XXS)`:** `MRCR avg@3` **`+13.89 pp`** (`q = 1.7e-6*`), `RULER raw` **`+33.33 pp`** (`q = 7.2e-5*`), `HumanEval+ avg@3` `+4.47 pp` (`p = 0.0298`), `Terminal-Bench 2.0` `+10.00 pp` (`22/30` vs. `19/30`), **`0` significant regressions**.
- **`Strata-AGX (IQ3_XXS + BF16 PLE + LoRA)` vs. `Upstream Vanilla (IQ3_XXS)`:** `BFCL Schema` **`+3.74 pp`** (`q = 8.9e-18*`), `BFCL irrelevance refusal` **`+17.74 pp`** (`q = 1.9e-30*`), `MRCR avg@3` **`+15.28 pp`** (`q = 6.7e-8*`), `RULER raw` **`+33.33 pp`** (`q = 3.6e-5*`), **`0` significant regressions**.
- **`Strata-AGX (Q3_K_XXS)` vs. `Upstream Vanilla (Q3_K_XXS)`:** `MRCR avg@3` **`+21.53 pp`** (`q = 3.1e-14*`), `RULER raw` **`+33.33 pp`** (`q = 7.2e-5*`), `BFCL Schema` **`+1.27 pp`** (`q = 0.0030*`), `BFCL valid` **`+0.69 pp`** (`q = 0.044*`), `BFCL irrelevance` **`+3.30 pp`** (`q = 0.044*`), **DISCLOSED regression:** `HumanEval+ avg@3` **`-5.69 pp`** (`75.20%` vs. `80.89%`, `p = 0.0026, q = 0.0126*`).

---

## 2. `Qwen4-35B-A3B` on `2× RTX 3090` (`48 GiB`, Ampere `sm_86`, `300 W`/GPU Cap)

Full standalone Ampere tables, Hybrid `BF16 PLE` NVMe-backed RAM-cap comparison, and paired McNemar certification live in [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig3_ampere_workstation_dark.png">
  <img src="../assets/fig3_ampere_workstation_light.png" alt="Standalone 2x RTX 3090 Ampere Workstation Benchmarks">
</picture>

- **Peak Cold Prefill (`480K` verified):** `9,766 tok/s` (`IQ3_XXS + BF16 PLE`, `480K`: `7,684 tok/s`) and `9,346 tok/s` (`IQ3_XXS`, `Q8_0 PLE`) vs. `5,728 tok/s` Upstream Vanilla (`320K`/`480K` Fail).
- **4-User `512`-tok Decode & Energy:** `398.0 tok/s` (`0.642 tok/J`, `432.7 Wh/1M`) on `IQ3_XXS + BF16 PLE` vs. `306.0 tok/s` (`0.460 tok/J`, `603.4 Wh/1M`) Upstream Vanilla.
- **Realistic Async Chaos:** **`79.8 turns/min`** (`18.1 s`) on `Q3_K_XXS (Q8_0 PLE)` vs. `26.3 tpm` (`54.7 s`) Vanilla (`3.03×`).
- **Scope Note:** All 13 Inspect suites completed `100%` (`288/288` on `MRCR`, `48/48` valid on `RULER`) across all 3 certified Ampere arms. `Terminal-Bench 2.0` was not run on Ampere (Harbor Docker runtime unavailable).

---

## 3. Token Efficiency, Reasoning Anatomy & Energy per Solve (`4× RTX 4090`)

Extracted directly from `docs/results/2026-12-21/token_efficiency_summary.json` (using measured steady-state decode-ladder `J/tok` at `c=1` and `c=16`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig5_reasoning_failure_tax_and_energy_dark.png">
  <img src="../assets/fig5_reasoning_failure_tax_and_energy_light.png" alt="Reasoning Failure Tax, Output Token Budget, and Wall-Socket Energy per Solve">
</picture>

| Suite (`Strata-AGX IQ3_XXS`, `4× RTX 4090`) | Solved / Total | Solved Med. Out (Reason) | Failed Med. Out (Reason) | Reasoning Share | Eff. Out Tok / Solve | `kJ/Solve` (`c=1` → `c=16`) | Vanilla `kJ/Solve` (`c=1` → `c=16`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AIME 2025 (`avg@3`)** | 70/90 (77.8%) | 2,180 (1,479) | 10,566 (9,848) | 86.6% | 6,705 | 20.50 → **3.80** | 30.40 → 4.41 |
| **GPQA-Diamond (`avg@3`)** | 481/594 (80.98%) | 1,197 (697) | 9,248 (8,576) | 85.1% | 4,296 | 13.14 → **2.44** | 22.36 → 3.25 |
| **LiveCodeBench (`16K`)** | 264/400 (66.0%) | 803 (513) | 10,161 (9,848) | 87.5% | 5,463 | 16.71 → **3.10** | 26.98 → 3.92 |
| **HumanEval+ (`avg@3`)** | 406/492 (82.5%) | 749 (189) | 789 (226) | 37.5% | 1,089 | 3.33 → **0.62** | 6.26 → 0.91 |
| **LiveBench Reasoning (`avg@3`)** | 516/600 (86.0%) | 1,172 (790) | 3,126 (2,475) | 74.3% | 1,996 | 6.11 → **1.13** | 9.83 → 1.43 |
| **BFCL Schema (corrected)** | 3,883/5,051 (76.88%) | 158 (113) | 462 (391) | 82.7% | 413 | 1.26 → **0.23** | 2.03 → 0.29 |
| **MRCR (`avg@3`)** | 240/288 (83.3%) | 642 (214) | 1,128 (733) | 57.3% | 1,075 | 3.29 → **0.61** | 4.16 → 0.60 |
| **LoCoDiff (`4K` cap†)** | 16/60 (26.7%) | 3,424 (2,475) | 4,096 (2,475) | 63.2% | 14,355 | 43.90 → **8.14** | 95.94 → 13.93 |

<sub>†`LoCoDiff` hit the `4,096`-token completion cap on `68.3%` (`41/60`) of prompts across all Ada arms (`2,475` reasoning + `1,621` answer tokens).</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig6_terminal_bench_trajectories_dark.png">
  <img src="../assets/fig6_terminal_bench_trajectories_light.png" alt="Terminal-Bench 2.0 Docker Agent Trajectories and Prefix Cache Hit Rate">
</picture>

**Harbor Terminal-Bench 2.0 Agentic Trajectories (`n=30` Live Docker Tasks, `4× RTX 4090`):**

| Arm | Pass Rate | Solved Med. Output / Input / Cached | Solved Turns / Wall (s) | Failed Med. Output / Wall (s) | Overall Prefix Cache Hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Upstream Vanilla (`IQ3_XXS`)** | 19/30 (63.33%) | 39,820 / 147,198 / 130,510 | 16.0 / 603.6 s | 161,624 / 2,400.0 s | 94.07% |
| **Upstream Vanilla (`Q3_K_XXS`)** | 21/30 (70.00%) | 45,290 / 151,018 / 124,813 | 16.0 / 661.9 s | 103,204 / 2,400.1 s | 81.14% |
| **Strata-AGX (`IQ3_XXS`)** | **22/30 (73.33%)** | 46,000 / 214,721 / 187,415 | 18.5 / 648.0 s | 122,701 / 1,656.2 s | **94.02%** |
| **Strata-AGX (`IQ3_XXS + BF16 PLE + LoRA`)** | 19/30 (63.33%) | 61,601 / 221,602 / 194,795 | 18.0 / 905.8 s | 152,102 / 2,400.1 s | 93.16% |
| **Strata-AGX (`Q3_K_XXS`)** | **22/30 (73.33%)** | 40,928 / 331,462 / 295,698 | 19.5 / 856.6 s | 145,303 / 2,100.1 s | **94.50%** |

---

## 4. `Qwen3.8-Flash-Next` (`125B`) Standalone & Matched Head-to-Head (`4× RTX 4090`)

### 4A. `Qwen3.8-Flash-Next` (`125B IQ3_S`) Standalone (`Upstream Vanilla` vs. `Strata-AGX`)

| Workload / Metric (`8` slots, `512K` max ctx) | Upstream Vanilla | Strata-AGX | Improvement |
| --- | ---: | ---: | ---: |
| **Cold Prompt Processing (`4K → 131K Peak`)** | 1,522.7 → 2,817.7 tok/s | **7,937.1 → 18,252.3 tok/s** | **5.21× → 6.48×** |
| **262K / 320K Cold Prefill** | 2,754.8 / 2,691.6 tok/s | **17,669.5 / 14,892.9 tok/s** | **6.41× / 5.53×** |
| **16K Interactive Chat (`8` users)** | 0.0033 req/s (1% pass) | **0.3716 req/s (89% pass)** | **113.5×** |
| **16K Chat Latency (`TTFT p95` / `ITL p95`)** | 135,941 ms / 178.88 ms | **1,040 ms / 9.78 ms** | **-99.2% / -94.5%** |
| **Mixed-Load Fairness (`4` Chat + `4` Long)** | Timed out | **285.27 tok/s (`J = 0.9964`)** | **Pass vs. Timeout** |
| **Idle / Peak Host RAM (`0` Swap) · Cold Boot** | 49.10 / 67.59 GiB · 107.92 s | **14.53 / 28.62 GiB · 82.79 s** | **-70.4% RAM · -23.3% boot** |
| **9-Suite Paired Accuracy (`n=1,160`, `T=0`)** | 90.17% (`1,046/1,160`) | **91.21% (`1,058/1,160`)** | **+1.03 pp · `0` sig. regressions** |

### 4B. Head-to-Head: `Qwen4-35B-A3B` vs. `Qwen3.8-Flash-Next` (Matched Benchmarks Only)

Every row below runs the **exact same benchmark, harness, and sample count** on both models on `4× RTX 4090` (zero empty cells):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig7_qwen4_vs_qwen38_head_to_head_dark.png">
  <img src="../assets/fig7_qwen4_vs_qwen38_head_to_head_light.png" alt="Matched Head-to-Head: Qwen4-35B-A3B vs Qwen3.8-Flash-Next 125B on 4x RTX 4090">
</picture>

| Category | Benchmark | Sample Size / Regime | Strata-AGX `Qwen4` (`35B`) | Strata-AGX `Qwen3.8` (`125B`) | Comparison |
| --- | --- | --- | ---: | ---: | ---: |
| **Speed** | **Cold Prefill (`8K / 64K / 256K`)** | Matched gateway | **22.2K / 42.9K / 41.0K** | 10.7K / 16.9K / 14.8K tok/s | **2.08× / 2.54× / 2.78×** |
| **Speed** | **512-tok Decode (`1 / 4 / 8` users)** | Matched gateway | **308 / 1,010 / 1,523 tok/s** | 173 / 502 / 888 tok/s | **1.78× / 2.01× / 1.71×** |
| **Speed** | **Cold Server Boot Time** | Matched gateway | **40.3 s** | 86.8 s | **2.15× faster** |
| **Knowledge** | **GPQA-Diamond** | `n=198`, `16K` cap | 82.83% (`164/198`) | **88.38% (`175/198`)** | -5.55 pp |
| **Knowledge** | **MMLU-Pro** | `n=1,000` | 72.30% (`723/1,000`) | **87.00% (`870/1,000`)** | -14.70 pp |
| **Knowledge** | **SuperGPQA** | `n=500` | 59.40% (`297/500`) | **65.40% (`327/500`)** | -6.00 pp |
| **Knowledge** | **BIG-Bench Hard** | `n=500` | **91.60% (`458/500`)** | 78.20% (`391/500`) | **+13.40 pp** |
| **Knowledge** | **LiveBench Reasoning** | `n=200` | 87.00% (`174/200`) | **94.50% (`189/200`)** | -7.50 pp |
| **Math** | **AIME 2025** | `n=30`, `16K` cap | 73.33% (`22/30`) | **90.00% (`27/30`)** | -16.67 pp |
| **Math** | **MATH-500** (`3` epochs) | `n=1,500`, `T=0.7` | 72.80% (`1,092/1,500`) | **87.07% (`1,306/1,500`)** | -14.27 pp |
| **Math** | **GSM8K** | `n=500` | 96.80% (`484/500`) | **98.00% (`490/500`)** | -1.20 pp |
| **Coding** | **HumanEval+** | `n=164` | 80.49% (`132/164`) | **93.29% (`153/164`)** | -12.80 pp |
| **Coding** | **MultiPL-E C++17** | `n=160` | 86.88% (`139/160`) | **93.75% (`150/160`)** | -6.87 pp |
| **Coding** | **MBPP+** | `n=378` | 54.50% (`206/378`) | **69.31% (`262/378`)** | -14.81 pp |
| **Coding** | **CRUXEval** | `n=400` | **54.75% (`219/400`)** | 52.75% (`211/400`) | **+2.00 pp** |
| **Coding** | **Aider Polyglot** | `n=60` | 33.33% (`20/60`) | **61.67% (`37/60`)** | -28.34 pp |
| **Agentic** | **BFCL Multi-Turn** | `n=150` | **98.67% (`148/150`)** | 97.33% (`146/150`) | **+1.34 pp** |
| **Agentic** | **AgentDojo** | `n=200` | 77.00% (`3.5%` ASR) | **83.00% (`0.5%` ASR)** | -6.00 pp |
| **Multimodal** | **Vision-5 Micro Avg** | `n=630` images | 83.97% (`529/630`) | **85.40% (`538/630`)** | -1.43 pp |
| **Long Context** | **GraphWalks** | `n=100` | **99.00% (`99/100`)** | 82.00% (`82/100`) | **+17.00 pp** |
| **Long Context** | **BABILong** | `n=120` | **86.67% (`104/120`)** | 74.17% (`89/120`) | **+12.50 pp** |
| **Long Context** | **NoLiMa** | `n=150` | **80.00% (`120/150`)** | 59.33% (`89/150`) | **+20.67 pp** |
| **Long Context** | **LongBench v2** | `n=200` | 50.00% (`100/200`) | **60.00% (`120/200`)** | -10.00 pp |
| **Concurrency** | **16K Interactive Chat (`8` users)** | Matched load test | **1.640 req/s** (`5.56 ms` ITL) | 0.372 req/s (`9.78 ms` ITL) | **4.41×** |
| **Concurrency** | **Mixed-Load Fairness (`4` + `4`)** | Matched fairness | **519.8 tok/s (`J=0.998`)** | 285.3 tok/s (`J=0.996`) | **1.82×** |

---

## 5. Dec 2026 Open Rivals, Western Frontier Context & Energy ROI

Live December 21, 2026 [Artificial Analysis](https://artificialanalysis.ai/) & official model-card context ([docs/results/2026-12-21/frontier_2026_reference.json](../results/2026-12-21/frontier_2026_reference.json)). **Never mix `Terminal-Bench` versions** (`2.0` vs. `2.1` vs. `Hard` vs. `4.1`) or **`AA Intelligence Index` versions** (`v4.x` vs. `v5.1`). Early-2026 Western models (`Claude Opus 4.6`, `Gemini 3.1 Pro`, `GPT-5.4`) predate `AA v5.1` and carry `—` in that column; `Qwen4-35B-A3B`'s `AA v5.1` (`23.92`) and `TB 4.1` (`21.21%`) scores reflect full **`BF16` weights**, not local quantized `IQ3_XXS` / `Q3_K_XXS`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig9_local_vs_2026_western_frontier_dark.png">
  <img src="../assets/fig9_local_vs_2026_western_frontier_light.png" alt="Where Local Qwen4-35B Stands Among Dec 2026 Open Rivals, Western Workhorses, and Frontier Clouds">
</picture>

### 5A. Three-Tier Live Peer Table (Artificial Analysis Snapshot `2026-12-21`)

| Tier | Model | Release | Weights / Params | AA v5.1 | TB 4.1 | FrontierCode 2.0 | GPQA-D (AA / Off.) | `3:1` Blended `$/1M` | Speed (`tok/s`) | Source |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Late-2026 Frontier Cloud** | **`GPT-6.3 Astra`** | Dec '26 | Closed | 61.46 | **66.16%** | 48.36% | — | $16.00 | 55.6 | [AA](https://artificialanalysis.ai/models/gpt-6-3-astra) |
| **Late-2026 Frontier Cloud** | **`Gemini 4 Neon`** | Nov '26 | Closed | 59.10 | 65.15% | 44.41% | — | $6.00 | 132.4 | [AA](https://artificialanalysis.ai/models/gemini-4-neon) |
| **Late-2026 Frontier Cloud** | **`Claude Sonnet 5.5`** | Sep '26 | Closed | 51.96 | 65.15% | 41.94% | — | $4.00 | 153.6 | [AA](https://artificialanalysis.ai/models/claude-sonnet-5-5) |
| **Late-2026 Frontier Cloud** | **`Claude Fable 5.2`** | Nov '26 | Closed | **61.62** | 61.62% | **48.76%** | — | $16.00 | 110.2 | [AA](https://artificialanalysis.ai/models/claude-fable-5-2) |
| **Late-2026 Frontier Cloud** | **`Gemini Helium`** | Dec '26 | Closed | 54.76 | 61.62% | 40.16% | — | $3.00 | 246.2 | [AA](https://artificialanalysis.ai/models/gemini-helium) |
| **Late-2026 Frontier Cloud** | **`Claude Opus 5.5`** | Sep '26 | Closed | 55.13 | 59.09% | 46.90% | — | $8.00 | 119.0 | [AA](https://artificialanalysis.ai/models/claude-opus-5-5) |
| **Late-2026 Frontier Cloud** | **`DeepSeek V4.1 Flash`** | Dec '26 | Open `~552B/16B` | 37.67 | 53.03% | 28.40% | — | $0.525 | 246.2 | [AA](https://artificialanalysis.ai/models/deepseek-v4-1-flash) |
| **Local Open-Weight Rival** | **`Muse Glimmer 1.5`** | Dec 18 '26 | Open `30B` dense | 30.96 | **34.85%** | 26.22% | — | — *(self-host)* | — | [AA](https://artificialanalysis.ai/models/muse-glimmer-1-5) |
| **Local Open-Weight Rival** | **`Mistral 5 Nano`** | Dec 17 '26 | Open `95B/7B` MoE | **33.28** | 32.83% | **28.16%** | — | $0.154 | **320.7** | [AA](https://artificialanalysis.ai/models/mistral-5-0-nano) |
| **Local Target (`BF16` ref)** | **`Qwen4-35B-A3B`** | Dec 4 '26 | Open `35B/3B` MoE | 23.92 | 21.21%† | 16.06% | — / 86.9% | $0.135 | 101.8 | [AA](https://artificialanalysis.ai/models/qwen4-35b-a3b) |
| **Local Target (quantized)** | **`Strata-AGX` `IQ3_XXS` (`4× 4090`)** | Dec '26 | `3`-bit `35B/3B` | — | —† | — | 81.0% `avg@3` / 81.3% `T=0` | **$0.0201**\* (`$0.0145` `c=16` dec) | **337.2** (`2,537` `c=16`) | Receipt |
| **Local Target (quantized)** | **`Strata-AGX` `Q3_K_XXS` (`4× 4090`)** | Dec '26 | `3`-bit `35B/3B` | — | —† | — | 80.0% `avg@3` / 82.8% `T=0` | **$0.0171**\* (`$0.0124` `c=16` dec) | **278.1** (`2,262` `c=16`) | Receipt |
| **Local Open-Weight Rival** | **`Inkling 2 Mini`** | Nov '26 | Open `26B/5B` | 19.01 | 5.56% | 15.10% | — | $0.238 | 105.1 | [AA](https://artificialanalysis.ai/models/inkling-2-mini) |
| **Local Open-Weight Rival** | **`Nemotron 3.5 Super VL`** | Oct '26 | Open `120B/12B` | 12.51 | 0.00% | 6.11% | — | $0.238 | 387.4 | [AA](https://artificialanalysis.ai/models/nemotron-3-5-super-vl) |
| **Workhorse & Budget API** | **`Muse Ember 1.1`** | Dec '26 | Closed API | **37.09** | **54.04%** | 29.73% | — | **$0.140** | 289.6 | [AA](https://artificialanalysis.ai/models/muse-ember-1-1) |
| **Workhorse & Budget API** | **`Claude Haiku 5.5`** | Oct '26 | Closed | 34.05 | 33.33% | **34.93%** | — | $0.200 | 260.2 | [AA](https://artificialanalysis.ai/models/claude-haiku-5-5) |
| **Workhorse & Budget API** | **`Claude Opus 4.8`** | May '26 | Closed | — | 21.72% | — | 92.0% / — | $10.00 | 88.2 | [AA](https://artificialanalysis.ai/models/claude-opus-4-8) |
| **Workhorse & Budget API** | **`Gemini 3.8 Flash`** | Sep '26 | Closed | — | 18.18% | 18.74% | **95.3%** / — | $1.50 | 132.6 | [AA](https://artificialanalysis.ai/models/gemini-3-8-flash) |
| **Workhorse & Budget API** | **`Claude Sonnet 5`** | Jun '26 | Closed | — | 14.65% | 17.62% | 91.1% / — | $4.00 | 107.3 | [AA](https://artificialanalysis.ai/models/claude-sonnet-5) |
| **Workhorse & Budget API** | **`GPT-6 Luna`** | Sep '26 | Closed | 24.39 | 12.63% | — | — | $0.200 | 143.3 | [AA](https://artificialanalysis.ai/models/gpt-6-luna) |
| **Workhorse & Budget API** | **`Gemini 3.1 Pro Preview`** | Feb '26 | Closed | — | 4.04% | — | 94.1% / 94.3% | $4.50 | 125.4 | [AA](https://artificialanalysis.ai/models/gemini-3-1-pro-preview) |
| **Workhorse & Budget API** | **`Claude Sonnet 4.6`** | Feb '26 | Closed | — | 2.53% | — | 87.5% / 89.9% | $6.00 | 61.1 | [AA](https://artificialanalysis.ai/models/claude-sonnet-4-6) |
| **Workhorse & Budget API** | **`Claude Opus 4.6`** | Feb '26 | Closed | — | — *(TB 2.0: 65.4%)* | — | 89.6% / 91.3% | $10.00 | 55.0 | [AA](https://artificialanalysis.ai/models/claude-opus-4-6) |
| **Workhorse & Budget API** | **`GPT-5.4` / `GPT-5.4 mini`** | Mar '26 | Closed | — | — / 2.02% | — | 92.0% / 87.5% (AA) | $5.625 / $1.688 | 86.5 / 192.4 | [AA](https://artificialanalysis.ai/models/gpt-5-4) |

<sub>\*Local electricity-only marginal cost at `$0.092/kWh` (`excl. CapEx`): `c=1` `3:1` blended uses `75%` cold prefill (`64K`) + `25%` `c=1` decode (`IQ3_XXS`: `7.67` / `849.36 Wh/1M` → `$0.0201/1M`; `Q3_K_XXS`: `8.98` / `715.79 Wh/1M` → `$0.0171/1M`). `c=16` decode-only is `$0.0145/1M` (`IQ3_XXS`, `157.6 Wh/1M`) and `$0.0124/1M` (`Q3_K_XXS`, `135.0 Wh/1M`). †AA `TB 4.1` (`21.21%`) and `AA v5.1` (`23.92`) were measured on `BF16` weights; local `Strata-AGX` arms run quantized `IQ3_XXS` / `Q3_K_XXS` weights and were not scored on AA `TB 4.1`. Note: `BFCL v4` raw CSV rows for `Opus 4.5`, `Sonnet 4.5`, and `Gemini 3 Pro` are frequently mislabeled as 2026 models by aggregators; `aider.chat` froze in Oct 2025.</sub>

### 5B. Honest `Qwen4-35B-A3B` Trade-Offs & Known Community Disclosures

1. **Thinking-Token Verbosity & Long-Context Loops:** On Artificial Analysis `v5.1`, `Qwen4-35B-A3B` burns **`213.03M` output tokens** (`205.1K/task`) — `2.5×–3.1×` more than `Muse Glimmer 1.5` (`84.59M` / `66.2K/task`). Community reports ([HF Discussion #179](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/179)) document `25K–51K`-character reasoning loops during `112K–165K` agentic tool-history replay even on official `Q8_0` shards, and repetition loops past `240K` context. This matches our own measured `2.7×–12.7×` failed-to-solved output-token tax in Section 3.
2. **Hybrid Trunk & `20B` `PLE` Quantization Sensitivity:** Because the `56.8B` on-disk footprint mixes a `20B` layer-2 n-gram `PLE` table with `30` Gated DeltaNet + `10` QSA trunk layers, community quant audits warn of sharp quality degradation and runaway thinking when the attention trunk or `PLE` table is aggressively quantized. Keeping `PLE` in `Q8_0` or `BF16` RAM (and protecting trunk precision) is essential — directly motivating `Strata-AGX`'s `2 MiB` THP `PLE` lock and optional `BF16 PLE` mode (`+17.9 GiB` RAM).
3. **Outpaced on Coding Depth Two Weeks After Launch:** `Mistral 5 Nano` (`95B/7B`, Dec 17: `33.28` AA `v5.1`, `32.8%` `TB 4.1`, `17.6%` hallucination) and `Muse Glimmer 1.5` (`30B` dense, Dec 18: `30.96` AA `v5.1`, `34.9%` `TB 4.1`, `74.1%` `DeepSWE`, `2.5×` leaner outputs, though `33.9%` hallucination vs. `Qwen4`'s `20.4%`) beat `Qwen4-35B-A3B` on coding depth. Meanwhile, Meta's closed **`Muse Ember 1.1`** API (`$0.14/1M` blended, `37.09` AA `v5.1`, `54.0%` `TB 4.1`) shows why local `35B-A3B` makes sense for **privacy, offline sovereignty, zero rate limits, custom fine-tunes, and `3B`-active MoE multi-agent throughput (`2,537 tok/s` at `c=16` with `16 × 512K` KV)** — not for pretending to beat cloud APIs on raw intelligence.
4. **Instruction-Following & Tool-Parser Quirks:** Independent benchmarks ([HF Discussion #141](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/141)) report lower non-thinking/instruction-following scores versus `Qwen3.8-27B` (`IFBench` `46.2%` vs. `69.8%`, `IFEval` `84.3%` vs. `92.8%`) alongside wins on agentic tool benchmarks (`MCP Atlas` `69.0%` vs. `62.0%`). Omitting the exact `qwen4` tool/reasoning parser flags causes raw tool-text leaks or repeated identical tool invocations.

### 5C. Energy Efficiency & High-Volume Hardware Break-Even (`$0.092/kWh`)

All wall-power measurements apply **`(GPU_W + CPU_Package_W) × 1.10`** (`+10%` motherboard, RAM, NVMe, fans, and PSU overhead). Electricity is priced at **`$0.092/kWh`** (international USD reference rate):

| Workload Mix (`90%` in [`80%` cached] + `10%` out, `1B` tokens) | Rate / 1B Tokens (USD) | Local Wall Power Cost (`$0.092/kWh` + NVMe) | Local Net Margin | Break-Even at `30B tok/mo` (`$12,000` estate) |
| --- | ---: | ---: | ---: | ---: |
| **`DeepSeek-V4.1-Flash`** (24/7 Blended API) | $107.73 | $4.24 | **96.1%** | **3.87 mo (`118 d`)** |
| **`Alibaba Qwen4-35B-A3B`** (Exact-Model Floor) | $48.96 | $4.24 | **91.3%** | **8.94 mo (`272 d`)** |
| **`Gemini 3 Flash`** (prior-gen Western workhorse) | $426.00 | $4.24 | **99.0%** | **0.95 mo (`29 d`)** |
| **`GPT-5.4 mini`** (prior-gen Western workhorse) | $639.00 | $4.24 | **99.3%** | **0.63 mo (`19 d`)** |
| **Dedicated Cloud `4× 4090 + 2× 3090`** (24/7 rental) | ~$1,577/mo | ~$72/mo | — | **8.0 mo** |

<sub>At light usage (`1.5B tok/mo`), owning hardware loses money due to idle standby power (`~398 W` wall on `4× RTX 4090`). Self-hosting wins decisively above `~12–15B tok/mo` or `>= 6–8 hr/day` of multi-agent workloads. Avoided API spend is an economic comparison, not cash revenue.</sub>

---

## 6. 2026 Frontier Suites & 3-Peer Equal-Teamwork Test-Time Scaling (`4× RTX 4090`)

Evaluated on `4× RTX 4090` (`96 GiB`, `Qwen4-35B-A3B IQ3_XXS` + `BF16 PLE` with `100%` `2 MiB` THP + `4 GiB` Hot VRAM PLE + `310/310` static load-time merged LoRA + `24 × 512K` context pool + Vision, `VmSwap = 0 kB`, `0` Xid errors, `0` HTTP/TLS errors) via the OpenAI-compatible HTTPS gateway. Full machine-readable receipt: [docs/results/2026-12-22/frontier_teamwork_summary.json](../results/2026-12-22/frontier_teamwork_summary.json).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig12_frontier_teamwork_scaling_dark.png">
  <img src="../assets/fig12_frontier_teamwork_scaling_light.png" alt="2026 Frontier Benchmarks and 3-Peer Equal-Teamwork Test-Time Scaling on 4x RTX 4090">
</picture>

### 6A. Paired 3-Peer Equal-Teamwork Ablation (Zero Boss Model · Disclosed `~7–8×` Token Budget)

Three identical `Qwen4-35B-A3B` peers run blind Round-1 generation across orthogonal cognitive lenses (byte-identical root KV prefix), anonymized permuted Round-2 cross-critique with anti-sycophancy flip constraints, and deterministic Round-3 sandbox-verified arbitration (zero boss/leader LLM judge):

| Suite (Strict Paired) | `n` | `1×` Single | `3× MajVote@3` | `3×` Equal-Peer Teamwork | Lift &amp; Flip Telemetry | Output / Total Token Mult. | Wall Mult. (Med / Mean / Suite) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **`AIME 2026`** (`math-ai/aime26`) | `30` | 80.0% (`24/30` standalone raw &amp; norm; Round-1 Peer-0 norm 83.3% `25/30`) | 86.7% (`26/30`) | **96.7% (`29/30`)** | **+16.7 pp** vs. `1×` / **+13.3 pp** vs. Peer-0 norm / **+10.0 pp** vs. `MajVote@3`; `3` pure rescues (`#28,#29,#30`); per-peer R1→R2 (`/90` peer slots) norm flips `R→W=1 / W→R=10` (raw `6 / 13` before markdown `**` strip) | **`7.03×` out / `9.39×` total** per-case (`7.27×` agg `1.43M / 197K`) | **`2.45×`** / `3.46×` / `6.32×` (`109 s → 11m29s`) |
| **`LiveCodeBench v6`** (Matched AtCoder) | `60` | 71.7% (`43/60`; `E 20/20, M 10/14, H 13/26`, identical entry-fallback grader) | Not scored (same grader†) | **78.3% (`47/60`)** (`E 20/20, M 12/14, H 15/26`) | **+6.7 pp**; McNemar `n11=39, n10=8, n01=4, n00=9` (`p=0.3877`, not sig. at `α=0.05`); `1,200` sandbox checks; subset is `+14.0 pp` easier than full `test6` (`57.7%`) | **`7.78×` out** (`3.22M` comp) | **`2.52×`** / `6.34×` / — |

<sub>†A preliminary public-oracle-only `MajVote@3` pass (`32/60 = 53.3%`) ran prior to the `main()/solve()` entry-point fallback fix (`18` solutions rescued on hidden tests) and is excluded as an invalid baseline; both `1× Single (43/60)` and `3× Teamwork (47/60)` above were scored with the identical entry-fallback hidden-test grader.</sub>

### 6B. Completed `1×` Single-Agent 2026 Frontier &amp; Agentic Suites (`4× RTX 4090`)

| Suite | `n` / Episodes | `1×` Score | Breakdown, Regime &amp; Telemetry | Wall Time |
| --- | ---: | ---: | --- | ---: |
| **`AIME 2026`** (`math-ai/aime26`) | `30` | **80.0% (`24/30`)** | Standalone raw &amp; norm `24/30` (Teamwork Round-1 Peer-0 norm `25/30 = 83.3%`); `196,777` comp tok (`167,300` reasoning) | `1m49s` |
| **`LiveCodeBench v6`** (`test6.jsonl`, `2025-01-04..2025-04-06`) | `175` | **57.7% (`101/175`)** | Easy `42/43 (97.7%)`, Med `33/52 (63.5%)`, Hard `26/80 (32.5%)`; LC `66.7%`, AC `52.7%`; `9,848`-tok server reasoning cap hit on `99/175 (56.6%)` (`31/99 = 31.3%` capped vs. `70/76 = 92.1%` uncapped); narrower window than full LCB v6 (`2024-08..2025-05`) | `11m06s` |
| **`τ²-bench` Telecom** (`20×2`, self-hosted user sim) | `40` | **90.0% ± 5.8%** | `10.62M` tok, **`78.7%` KV prefix cache hit** (self-hosted `Qwen4-35B` user sim, distinct from official `GPT-4.1` user sim) | `4m13s` |
| **`τ²-bench` Retail** (`20×2`, self-hosted user sim) | `40` | **75.0% ± 8.5%** | `4.02M` tok, **`86.8%` KV prefix cache hit** | `3m21s` |
| **`τ²-bench` Airline** (`20×2`, self-hosted user sim) | `40` | **65.0% ± 10.3%** | `3.60M` tok, **`87.3%` KV prefix cache hit** (**macro-avg `76.7%`, `82.2%` KV hit**) | `5m28s` |
| **`Terminal-Bench 2.0`** (Harbor `terminus-2`, `1.0×` default limit) | `30` | **56.7% (`17/30`)** | 95% Wilson CI `39.2%–72.6%` (`n=30` subset vs. `n=89` full); `13/14` non-timeout passed, `4/16` timed-out passed (`16` `AgentTimeoutError`); **`92.6%` KV hit** (`11.15M / 12.04M` tok); `2.21M` comp (`92.0%` reasoning). *Reconciliation vs. Section 3:* Dec 21 runs used an extended `2,400 s` cap (`73.3%` base `IQ3_XXS`, `63.3%` `+BF16+LoRA`) vs. Harbor's strict `1.0×` default limit here. | `1h22m59s` |
| **`LoCoDiff`** (`~33K` avg ctx, `8K` cap) | `60` | **40.0% (`24/60`)** | `2.39M` tok (`1.98M` prompt + `410K` out), `0` errors. *Reconciliation vs. Section 3:* raised `max_tokens` from `4,096` (Dec 21 `26.7%`, `41/60` capped) to `8,192`. | `5m28s` |

### 6C. Strictly Matched 2026 Frontier &amp; Open-Weight Peer References

Every external reference below matches the exact benchmark revision (`Terminal-Bench 2.0` excludes `Terminal-Bench 2.1` — e.g. `Gemini 3.5 Flash 76.2%` — and `Terminal-Bench 4.1`; `τ²-bench` excludes single-domain Retail-only scores from macro comparisons):

| Benchmark | Model | Tier | Matched Score | Regime / Notes | Primary Source |
| --- | --- | --- | ---: | --- | --- |
| **`AIME 2026`** | **`GPT-5.5`** | Frontier Cloud | **100.0%** | Max reasoning effort (MathArena AIME 2026) | [matharena.ai/aime2026](https://matharena.ai/aime2026/) |
| **`AIME 2026`** | **`Gemini 3.1 Pro`** | Frontier Cloud | **98.33%** | MathArena AIME 2026 | [matharena.ai/aime2026](https://matharena.ai/aime2026/) |
| **`τ²-bench` Macro** | **`Qwen3.5-397B-A17B`** | Open-Weight | **87.9%** | Official macro (`GPT-4.1` user sim; `Ret 84.4 / Air 81.5 / Tel 97.8`) | [HF Qwen3.5-397B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) |
| **`τ²-bench` Macro** | **`Qwen3.5-35B-A3B`** | Open-Weight | **81.2%** | Official macro (`GPT-4.1` user sim) | [HF Qwen3.5-35B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) |
| **`Terminal-Bench 2.0`** | **`GPT-5.5 (Codex)`** | Frontier Cloud | **82.7%** | `n=89`, Codex / NexAU harness (TB 2.0) | [tbench.ai TB 2.0](https://tbench.ai/leaderboard/terminal-bench/2.0) |
| **`Terminal-Bench 2.0`** | **`Gemini 3.1 Pro`** | Frontier Cloud | **68.5%** | `n=89`, Terminus-2 (TB 2.0) | [DeepMind PDF](https://storage.googleapis.com/deepmind-media/gemini/gemini_3-1_pro_model_evaluation.pdf) |
| **`Terminal-Bench 2.0`** | **`DeepSeek V4 Pro`** | Open-Weight | **67.9%** | `n=89`, TB 2.0 | [tbench.ai TB 2.0](https://tbench.ai/leaderboard/terminal-bench/2.0) |
| **`Terminal-Bench 2.0`** | **`Claude Opus 4.6`** | Frontier Cloud | **65.4%** | `n=89`, Terminus-2 (TB 2.0) | [DeepMind PDF](https://storage.googleapis.com/deepmind-media/gemini/gemini_3-1_pro_model_evaluation.pdf) |
| **`Terminal-Bench 2.0`** | **`Claude Sonnet 4.6`** | Frontier Cloud | **59.1%** | `n=89`, Terminus-2 (TB 2.0) | [DeepMind PDF](https://storage.googleapis.com/deepmind-media/gemini/gemini_3-1_pro_model_evaluation.pdf) |
| **`Terminal-Bench 2.0`** | **`Qwen3.5-35B-A3B`** | Open-Weight | **40.5%** | `n=89`, TB 2.0 | [HF Qwen3.5-35B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) |
| **`LiveCodeBench v6`** | **`Gemini 3.5 Flash`** | Frontier Cloud | **93.0%** | LiveCodeBench v6 full (`2024-08..2025-05`) | [AA Gemini 3.5 Flash](https://artificialanalysis.ai/models/gemini-3-5-flash) |
| **`LiveCodeBench v6`** | **`Qwen3.5-35B-A3B`** | Open-Weight | **74.6%** | LiveCodeBench v6 full (`2024-08..2025-05`) | [HF Qwen3.5-35B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) |

### 6D. Honest Omission Disclosure (`Aider Polyglot` 0-Shot Single-Turn)

We also ran `Aider Polyglot` (`n=60`, `3m51s`) in **single-turn 0-shot Inspect mode** (without Aider's 2-turn compiler/test-failure retry loop): `C++ 20/26 (76.9%)`, `Python 2/34 (5.9%)`. Because single-turn 0-shot execution without test feedback is **not comparable** to the official Aider 2-turn leaderboard, this suite is intentionally **omitted from all head-to-head frontier charts** and recorded here solely for transparency.

---

## 7. Provenance & Reproducibility

Reproduce parity and kernel verification checks locally with [`tools/agx/verify_active_kernels.py`](../../tools/agx/verify_active_kernels.py) and [`tools/agx/kl_suite_extended.py`](../../tools/agx/kl_suite_extended.py). Commit hashes are recorded strictly in this provenance table:

| Campaign Date | Scope | Commit Reference | Primary Receipts |
| --- | --- | --- | --- |
| **2026-12-22** | `1×–4×` consumer GPU scaling, `4× 4090` `24×512K` BF16 PLE + static LoRA prod serving, 2026 frontier suites (`AIME 2026`, `LCB v6`, `τ²-bench`, `TB 2.0`, `LoCoDiff`) & 3-Peer Equal-Teamwork scaling | `Strata-AGX` `4be7c9604` (engine) · `c33e838f0` (harness fixes) | [frontier_teamwork_summary.json](../results/2026-12-22/frontier_teamwork_summary.json), [community_scaling_summary.json](../results/2026-12-22/community_scaling_summary.json), [prod_verified_summary.json](../results/2026-12-22/prod_verified_summary.json) |
| **2026-12-21** | Dual-rig (`4× RTX 4090` + `2× RTX 3090`) serving, energy, chaos, `2×4` quality-lift, `EVAL-1`/`EVAL-2` rescored full certification, token efficiency, Terminal-Bench 2.0 trajectories & Dec 2026 peer reference | `Strata-AGX` `61cb995f5` | [dual_rig_showcase_summary.json](../results/2026-12-21/dual_rig_showcase_summary.json), [token_efficiency_summary.json](../results/2026-12-21/token_efficiency_summary.json), [frontier_2026_reference.json](../results/2026-12-21/frontier_2026_reference.json) |
| **2026-12-17** | Matched-gateway `Qwen4` vs. `Qwen3.8` serving & parity baseline (Section 4B reference rows) | `Strata-AGX` `494641132` | [wave3_summary.json](../results/2026-12-17/wave3_summary.json) |
| **2026-12-14** | Matched `Qwen4` vs. `Qwen3.8` cross-model gateway run | `Strata-AGX` `a754e3e24` vs. Vanilla `c6957016d` | [fair_bench_summary.json](../results/2026-12-14/fair_bench_summary.json) |
| **2026-12-13** | `Qwen4-35B-A3B` 27-suite capability & Vision-5 | `Strata-AGX` `36fa869ea` / `a754e3e24` | [qwen4_summary.json](../results/2026-12-13/qwen4_summary.json) |
| **2026-12-08** | `Qwen3.8-Flash-Next` (`125B`) standalone & 9-suite paired McNemar (`n=1,160`) | `Strata-AGX` `b97299e73` vs. Vanilla `58ee32277` | [serving_summary.json](../results/2026-12-08/serving_summary.json), [frontier_summary.json](../results/2026-12-08/frontier_summary.json) |
