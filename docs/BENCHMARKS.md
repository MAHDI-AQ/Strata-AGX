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

All metrics trace directly to [docs/results/2026-12-21/dual_rig_showcase_summary.json](results/2026-12-21/dual_rig_showcase_summary.json) and [docs/results/2026-12-21/token_efficiency_summary.json](results/2026-12-21/token_efficiency_summary.json). Three scoring/reporting corrections committed in this repository apply across all `Qwen4-35B-A3B` tables:

1. **`EVAL-1` — BFCL Schema Irrelevance Polarity Fix:** Fixed inverted `expect_irrelevance=True` polarity in `scorecard_stats.validate_strict_json_or_tool_call`. The previous scorer rewarded hallucinated tool calls on irrelevance prompts and failed proper refusals. We report corrected overall (`n=5,051`), valid tool calls (`n=3,929`), and irrelevance refusal (`n=1,122`) side-by-side.
2. **`EVAL-2` — GPQA Markdown Heading Regex Fix:** Added markdown heading + bold choice pattern (`## Answer\n\n**C.`) to `inspect_tasks._MMLU_CHOICE_PATTERNS`, recovering answers previously mis-parsed by fallback letter matching.
3. **`RULER` Normalization:** Reports both **within-ceiling accuracy** (`48/48 = 100.0%` on `512K` Strata-AGX arms vs. `30/30 = 100.0%` on `320K` Upstream Vanilla) and **raw 54-prompt accuracy** (`48/54 = 88.89%` vs. `30/54 = 55.56%`, where tokenizer-expanded prompts exceed `320K`/`512K`).
4. **`LoCoDiff` `4,096`-Token Completion Cap:** `68.3%` (`41/60`) of `LoCoDiff` cases hit `max_tokens=4096` across all Ada arms (`66.7%–68.3%` on Ampere).
5. **Known Engine Audit Finding (Ada `W8_SAFE` Bypass):** In this 2026-12-21 snapshot, `STRATA_QWEN4_W8_SAFE=3` was bypassed under `STRATA_SHARED_KV_POOL=1` on Ada (`mean KL = 1.725`, `max KL = 4.411` on `IQ3_XXS`; `mean KL = 1.327`, `max KL = 2.662` on `Q3_K_XXS`). Ampere INT8 TC remained clean (`mean KL = 0.011–0.079`, `30/30` top-1). Surgical fixes are queued for the next precision release.

---

## 1. `Qwen4-35B-A3B` on `4× RTX 4090` (`96 GiB`, Ada `sm_89`)

<sub>Best Safe Upstream Vanilla caps at `320K` (`4,930 MiB` boot min free VRAM); at matched `512K`, Upstream Vanilla drops to `268 MiB` boot min free VRAM and fails the `600 MiB` hardware safety floor.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig1_ada_prefill_and_decode_dark.png">
  <img src="assets/fig1_ada_prefill_and_decode_light.png" alt="Ada 4x RTX 4090 Cold Prompt Processing and Multi-User Decode Scaling">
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
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig2_multi_agent_chaos_and_latency_dark.png">
  <img src="assets/fig2_multi_agent_chaos_and_latency_light.png" alt="Multi-Agent Chaos Stress and Tail Latency Smoothness">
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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig5_systems_memory_nvme_and_energy_dark.png">
  <img src="assets/fig5_systems_memory_nvme_and_energy_light.png" alt="Systems Memory, Free VRAM, NVMe Endurance, and Energy Efficiency">
</picture>

### 1D. Full Accuracy & Paired McNemar Tests (`4× RTX 4090`, Same-Quant)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig3_quality_lift_pareto_and_parity_dark.png">
  <img src="assets/fig3_quality_lift_pareto_and_parity_light.png" alt="Quality-Lift Pareto Frontier and Paired Accuracy Forest Plot">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig6_head_to_head_capability_grid_dark.png">
  <img src="assets/fig6_head_to_head_capability_grid_light.png" alt="Ada 4x RTX 4090: Complete Matched 7-Domain Capability Grid across all 5 Qwen4-35B-A3B arms">
</picture>

Full 19-metric accuracy tables (including `EVAL-1`/`EVAL-2` raw vs. corrected flips, `BFCL` valid vs. irrelevance splits, `RULER` normalized vs. raw, and Wilson 95% CIs) live in [QUALITY-LIFT.md](QUALITY-LIFT.md#3-full-certification-results-4-rtx-4090-same-quant-paired-mcnemar). Key paired McNemar highlights (`BH-FDR q < 0.05` marked `*`):

- **`Strata-AGX (IQ3_XXS)` vs. `Upstream Vanilla (IQ3_XXS)`:** `MRCR avg@3` **`+13.89 pp`** (`q = 1.7e-6*`), `RULER raw` **`+33.33 pp`** (`q = 7.2e-5*`), `HumanEval+ avg@3` `+4.47 pp` (`p = 0.0298`), `Terminal-Bench 2.0` `+10.00 pp` (`22/30` vs. `19/30`), **`0` significant regressions**.
- **`Strata-AGX (IQ3_XXS + BF16 PLE + LoRA)` vs. `Upstream Vanilla (IQ3_XXS)`:** `BFCL Schema` **`+3.74 pp`** (`q = 8.9e-18*`), `BFCL irrelevance refusal` **`+17.74 pp`** (`q = 1.9e-30*`), `MRCR avg@3` **`+15.28 pp`** (`q = 6.7e-8*`), `RULER raw` **`+33.33 pp`** (`q = 3.6e-5*`), **`0` significant regressions**.
- **`Strata-AGX (Q3_K_XXS)` vs. `Upstream Vanilla (Q3_K_XXS)`:** `MRCR avg@3` **`+21.53 pp`** (`q = 3.1e-14*`), `RULER raw` **`+33.33 pp`** (`q = 7.2e-5*`), `BFCL Schema` **`+1.27 pp`** (`q = 0.0030*`), `BFCL valid` **`+0.69 pp`** (`q = 0.044*`), `BFCL irrelevance` **`+3.30 pp`** (`q = 0.044*`), **DISCLOSED regression:** `HumanEval+ avg@3` **`-5.69 pp`** (`75.20%` vs. `80.89%`, `p = 0.0026, q = 0.0126*`).

---

## 2. `Qwen4-35B-A3B` on `2× RTX 3090` (`48 GiB`, Ampere `sm_86`, `300 W`/GPU Cap)

Full standalone Ampere tables, Hybrid `BF16 PLE` NVMe-backed RAM-cap comparison, and paired McNemar certification live in [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig4_ampere_dual_3090_serving_dark.png">
  <img src="assets/fig4_ampere_dual_3090_serving_light.png" alt="Ampere 2x RTX 3090 Serving Throughput and Context Scaling">
</picture>

- **Peak Cold Prefill (`480K` verified):** `9,766 tok/s` (`IQ3_XXS + BF16 PLE`, `480K`: `7,684 tok/s`) and `9,346 tok/s` (`IQ3_XXS`, `Q8_0 PLE`) vs. `5,728 tok/s` Upstream Vanilla (`320K`/`480K` Fail).
- **4-User `512`-tok Decode & Energy:** `398.0 tok/s` (`0.642 tok/J`, `432.7 Wh/1M`) on `IQ3_XXS + BF16 PLE` vs. `306.0 tok/s` (`0.460 tok/J`, `603.4 Wh/1M`) Upstream Vanilla.
- **Realistic Async Chaos:** **`79.8 turns/min`** (`18.1 s`) on `Q3_K_XXS (Q8_0 PLE)` vs. `26.3 tpm` (`54.7 s`) Vanilla (`3.03×`).
- **Scope Note:** All 13 Inspect suites completed `100%` (`288/288` on `MRCR`, `48/48` valid on `RULER`) across all 3 certified Ampere arms. `Terminal-Bench 2.0` was not run on Ampere (Harbor Docker runtime unavailable).

---

## 3. Token Efficiency, Reasoning Anatomy & Energy per Solve (`4× RTX 4090`)

Extracted directly from `docs/results/2026-12-21/token_efficiency_summary.json` (using measured steady-state decode-ladder `J/tok` at `c=1` and `c=16`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig7_tokens_per_case_solved_vs_failed_dark.png">
  <img src="assets/fig7_tokens_per_case_solved_vs_failed_light.png" alt="Output Tokens per Case: Solved vs Failed">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig8_reasoning_anatomy_and_token_efficiency_dark.png">
  <img src="assets/fig8_reasoning_anatomy_and_token_efficiency_light.png" alt="Reasoning Share Anatomy and Effective Tokens per Solve">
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
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig9_agentic_trajectories_and_energy_per_solve_dark.png">
  <img src="assets/fig9_agentic_trajectories_and_energy_per_solve_light.png" alt="Agentic Terminal-Bench 2.0 Trajectories and Energy per Solve">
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

## 5. Energy Efficiency and Dec 2026 ROI

All wall-power measurements apply **`(GPU_W + CPU_Package_W) × 1.10`** (`+10%` motherboard, RAM, NVMe, fans, and PSU overhead). Electricity is priced at **`$0.092/kWh`** (international USD reference rate), compared strictly against **fair December 2026 open-weight serverless APIs and 6–9 month old Western workhorse peers** — never current-month Western flagship pricing:

| Workload Mix (`90%` in [`80%` cached] + `10%` out, `1B` tokens) | Rate / 1B Tokens (USD) | Local Wall Power Cost (`$0.092/kWh` + NVMe) | Local Net Margin | Break-Even at `30B tok/mo` (`$12,000` estate) |
| --- | ---: | ---: | ---: | ---: |
| **`DeepSeek-V4.1-Flash`** (24/7 Blended API) | $107.73 | $4.24 | **96.1%** | **3.87 mo (`118 d`)** |
| **`Alibaba Qwen4-35B-A3B`** (Exact-Model Floor) | $48.96 | $4.24 | **91.3%** | **8.94 mo (`272 d`)** |
| **`Gemini 3 Flash`** (6–8 mo Western workhorse) | $426.00 | $4.24 | **99.0%** | **0.95 mo (`29 d`)** |
| **`GPT-5.4 mini`** (6–8 mo Western workhorse) | $639.00 | $4.24 | **99.3%** | **0.63 mo (`19 d`)** |
| **Dedicated Cloud `4× 4090 + 2× 3090`** (24/7 rental) | ~$1,577/mo | ~$72/mo | — | **8.0 mo** |

<sub>At light usage (`1.5B tok/mo`), owning hardware loses money due to idle standby power (`~398 W` wall on `4× RTX 4090`). Self-hosting wins decisively above `~12–15B tok/mo` or `>= 6–8 hr/day` of multi-agent workloads. Avoided API spend is an economic comparison, not cash revenue.</sub>

---

## 6. Provenance & Reproducibility

Reproduce smoke and benchmark checks locally with [`scripts/reproduce_showcase.sh`](../scripts/reproduce_showcase.sh). Commit hashes are recorded strictly in this provenance table:

| Campaign Date | Scope | Commit Reference | Primary Receipts |
| --- | --- | --- | --- |
| **2026-12-21** | Dual-rig (`4× RTX 4090` + `2× RTX 3090`) serving, energy, chaos, `2×4` quality-lift, `EVAL-1`/`EVAL-2` rescored full certification, token efficiency & Terminal-Bench 2.0 trajectories | `Strata-AGX` `61cb995f5` | [dual_rig_showcase_summary.json](results/2026-12-21/dual_rig_showcase_summary.json), [token_efficiency_summary.json](results/2026-12-21/token_efficiency_summary.json) |
| **2026-12-17** | Matched-gateway `Qwen4` vs. `Qwen3.8` serving & parity baseline (Section 4B reference rows) | `Strata-AGX` `494641132` | [wave3_summary.json](results/2026-12-17/wave3_summary.json) |
| **2026-12-14** | Matched `Qwen4` vs. `Qwen3.8` cross-model gateway run | `Strata-AGX` `a754e3e24` vs. Vanilla `c6957016d` | [fair_bench_summary.json](results/2026-12-14/fair_bench_summary.json) |
| **2026-12-13** | `Qwen4-35B-A3B` 27-suite capability & Vision-5 | `Strata-AGX` `36fa869ea` / `a754e3e24` | [qwen4_summary.json](results/2026-12-13/qwen4_summary.json) |
| **2026-12-08** | `Qwen3.8-Flash-Next` (`125B`) standalone & 9-suite paired McNemar (`n=1,160`) | `Strata-AGX` `b97299e73` vs. Vanilla `58ee32277` | [serving_summary.json](results/2026-12-08/serving_summary.json), [frontier_summary.json](results/2026-12-08/frontier_summary.json) |
