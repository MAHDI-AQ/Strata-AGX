<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata-AGX" width="320">
  </picture>
</p>

<h2 align="center">Strata-AGX</h2>

<p align="center">
  Opt-in multi-GPU CUDA serving engine forked from <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> scaling across <strong>1× to 4× consumer RTX 4090 (Ada <code>sm_89</code>)</strong> and <strong>1× to 2× RTX 3090 (Ampere <code>sm_86</code>)</strong> Linux servers and workstations. Delivers Tensor Core prefill, wide speculative decode with CUDA graphs, Merkle prefix caching, bounded direct-NVMe session persistence, 4 GiB hot VRAM BF16 PLE, static zero-tax LoRA fusion, and full-reasoning benchmark certification.
</p>

<p align="center">
  <a href="#consumer-scaling">1×–4× GPU Scaling</a> ·
  <a href="#ada-benchmarks">4× RTX 4090</a> ·
  <a href="#ampere-benchmarks">2× RTX 3090</a> ·
  <a href="#quality-and-efficiency">Quality &amp; Tokens-to-Answer</a> ·
  <a href="#head-to-head">Head-to-Head</a> ·
  <a href="#dec-2026-peers">Dec 2026 Peers</a> ·
  <a href="#teamwork-scaling">3-Peer Teamwork</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quickstart">Quickstart</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/MAHDI-AQ/Strata-AGX" alt="MIT license"></a>
  <a href="docs/COMMUNITY-RECIPES.md"><img src="https://img.shields.io/badge/Verified-1%C3%97%E2%80%934%C3%97_RTX_4090_%26_1%C3%97%E2%80%932%C3%97_RTX_3090-059669" alt="Verified on 1x to 4x RTX 4090 and 1x to 2x RTX 3090"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/releases"><img src="https://img.shields.io/github/v/release/MAHDI-AQ/Strata-AGX?label=release&color=2563eb" alt="Latest Release"></a>
</p>

---

<a id="consumer-scaling"></a>

## Consumer GPU Scaling: `1×` to `4×` `RTX 3090` & `RTX 4090` (`Qwen4-35B-A3B`)

One unified C++/CUDA binary scales `Qwen4-35B-A3B` (`3B` active, `IQ3_XXS`) from a single `24 GiB` `RTX 3090` (`8.91 GiB` host RAM on `32 GiB` PCs via `--ple-io direct`) up to `4× RTX 4090` (`24 × 512K = 12.6M` context, `2,646 tok/s` decode, `51.8K HTTP / 60.8K engine` cold prefill). Auto-detect your rig and generate a turnkey config in one command with [`tools/agx_wizard.py`](tools/agx_wizard.py) — full recipes and per-GPU disclosures live in [docs/COMMUNITY-RECIPES.md](docs/COMMUNITY-RECIPES.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig10_community_gpu_scaling_dark.png">
  <img src="docs/assets/fig10_community_gpu_scaling_light.png" alt="Consumer GPU Scaling from 1x RTX 3090 to 4x RTX 4090: Cold Prefill, Decode, Context Pool, and Per-GPU Efficiency">
</picture>

<sub>Figure 10 — Verified `1×–2× RTX 3090` (`sm_86`) and `1×–4× RTX 4090` (`sm_89`) scaling on matched `Qwen4-35B-A3B` (`IQ3_XXS`, `BF16 PLE`): `64K` cold HTTP prefill reaches `51.8K tok/s` (`2.55×` Vanilla), concurrent decode scales from `263 tok/s` (`1× 3090`, `c=2`) to `2,646 tok/s` (`4× 4090`, `c=24`), and resident context spans `256K` (`1×256K` solo verified) to `12.6M` tokens. Full raw JSON: [docs/results/2026-12-22/community_scaling_summary.json](docs/results/2026-12-22/community_scaling_summary.json).</sub>

| Topology | Verified Pool | `64K` Cold PF (AGX / Vanilla) | `c=1` Decode (AGX / Vanilla) | `c=max` Decode (AGX / Vanilla) | Per-GPU (`c=max`) | Turnkey Recipes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`1× RTX 3090`** (`24G`) | `2 × 128K` (`1×256K` solo ok) | **6.9K** / 4.1K (`1.70×`) | **155** / 150 tok/s | **`c=2`: 263** / 172 (`+53%`) | **263 /GPU** (`0.89 tok/J_gpu`) | [`recipes/community/1x3090/`](recipes/community/1x3090/) |
| **`2× RTX 3090`** (`48G`) | `12 × 256K` (`3.1M` vs `1.3M`) | **12.4K** / 5.7K (`2.19×`) | **206** / 133 tok/s | **`c=12`: 770** (`900` win) / 306 (`c=4`) | **385 /GPU** | [`recipes/community/2x3090/`](recipes/community/2x3090/) |
| **`1× RTX 4090`** (`24G`) | `2 × 128K` (`1×256K` solo ok) | **11.9K** / 9.0K (`1.32×`) | **304** / 247 tok/s | **`c=2`: 377** / 326 (`+16%`) | **377 /GPU** (`1.39 tok/J_gpu`) | [`recipes/community/1x4090/`](recipes/community/1x4090/) |
| **`2× RTX 4090`** (`48G`) | `4 × 512K` (`2.1M`) | **31.5K** / 15.3K (`2.06×`) | **267** / 175 tok/s | **`c=4`: 642** / 545 (`+18%`) | **321 /GPU** (`1.41 tok/J_gpu`) | [`recipes/community/2x4090/`](recipes/community/2x4090/) |
| **`3× RTX 4090`** (`72G`) | `8 × 512K` (`4.2M`) | **41.4K** / 19.5K (`2.13×`) | **244** / 147 tok/s | **`c=8`: 946** / 744 (`+27%`) | **315 /GPU** (`1.51 tok/J_gpu`) | [`recipes/community/3x4090/`](recipes/community/3x4090/) |
| **`4× RTX 4090`** (`96G`) | `24 × 512K` (`12.6M` vs `5.2M`) | **51.8K** / 20.3K (`2.55×`) | **285** / 127 tok/s | **`c=24`: 2,646** / 1,549 (`c=16`) | **661 /GPU** | [`recipes/community/4x4090/`](recipes/community/4x4090/) |

---

<a id="ada-benchmarks"></a>

## Flagship: `Qwen4-35B-A3B` on `4× RTX 4090` (`96 GiB`, Ada `sm_89`)

All Ada measurements run on `4× NVIDIA RTX 4090` (`96 GiB` VRAM, `AMD Ryzen 9 5950X`, `91.9 GiB` RAM, PCIe Gen4 `0` P2P, uniform clocks, `VmSwap = 0 MiB`) through the OpenAI-compatible gateway. Full tables, confidence intervals, and provenance live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig1_ada_serving_scaling_dark.png">
  <img src="docs/assets/fig1_ada_serving_scaling_light.png" alt="Ada 4x RTX 4090 Cold Prompt Processing, Multi-User Decode Scaling, and 16x512K Pool">
</picture>

<sub>Figure 1 — Matched `Qwen4-35B-A3B` 3-bit weights on `4× RTX 4090` (`96 GiB`): cold prompt processing peaks at `52.4K tok/s` with `0%` prefix cache, decode scales to `2,537 tok/s` across `16` concurrent agents, and Strata-AGX keeps `16 × 512K` resident versus Upstream Vanilla's `320K` safe ceiling. All accuracy figures include the committed offline scorer fixes documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#methodology-and-scorer-disclosures).</sub>

| Metric (`4× RTX 4090`, `96 GiB`) | Upstream Vanilla (`IQ3_XXS`, `320K`) | Strata-AGX (`IQ3_XXS`, `512K`) | Strata-AGX (`Q3_K_XXS`, `512K`) | Gain vs. Vanilla `IQ3_XXS` |
| --- | ---: | ---: | ---: | ---: |
| **Peak Cold Prompt Processing** | 21,040 tok/s (`128K`) | **52,352 tok/s** (`64K`) | **46,026 tok/s** (`64K`) | **2.49×** (peak vs. `128K` · **2.57×** matched `64K` · `256K`/`320K` pass) |
| **128K / 256K / 320K Cold Prefill** | 21,040 / Fail / Fail | **50,980 / 50,652 / 47,166 tok/s** | **45,441 / 45,324 / 42,653 tok/s** | **2.42×** at `128K` · full `320K` |
| **512-tok Decode (`1 / 4 / 8 / 16` users)** | 126.9 / 451.8 / 867.1 / 1,548.6 tok/s | **337.2 / 1,023.4 / 1,788.7 / 2,537.4 tok/s** | **278.1 / 903.5 / 1,450.6 / 2,262.0 tok/s** | **2.66× / 2.27× / 2.06× / 1.64×** |
| **128-tok Decode (`1 / 16` users)** | 142.3 / 1,082.2 tok/s | **256.9 / 1,689.9 tok/s** | **199.9 / 1,515.7 tok/s** | **1.81× / 1.56×** |
| **Decode Latency (`16` users, `TTFT p50` / `ITL p95`)** | 459.4 ms / 17.66 ms | **323.6 ms / 9.88 ms** | **344.8 ms / 10.37 ms** | **-29.6% TTFT / -44.1% ITL** |
| **Energy Efficiency (`16` users, `512`-tok)** | 1.384 tok/J (`200.8 Wh/1M`) | **1.763 tok/J** (`157.6 Wh/1M`) | **2.057 tok/J** (`135.0 Wh/1M`) | **1.27×** (`1.49×` on `Q3_K_XXS`) |
| **Realistic Async Multi-Agent Chaos** | FAIL (`30` stalls > 2s) | **PASS** (`0` stalls) | **PASS** (`0` stalls) | **Pass vs. Stall Fail** |
| **Host RAM (`VmSwap = 0`) · THP · Min Free VRAM** | 40.3 GiB · 0.0% · 4,930 MiB | **34.5 GiB · 85.7% · 3,066 MiB** | **42.4 GiB · 64.6% · 2,308 MiB** | **2 MiB THP · `512K` safe** |
| **Terminal-Bench 2.0 (`n=30` Docker tasks)** | 63.33% (`19/30`) | **73.33% (`22/30`)** | **73.33% (`22/30`)** | **+10.00 pp** (`94.0%–94.5%` cache hit) |
| **MRCR Long-Context (`avg@3`, `n=288`)** | 69.44% (`200/288`) | **83.33% (`240/288`)** | **89.24% (`257/288`)** | **+13.89 pp** (`q = 1.7e-6`) |
| **RULER Long-Context (Within-Ceiling / Raw 54)** | 100.0% (`30/30`) / 55.6% (`30/54`) | **100.0% (`48/48`) / 88.9% (`48/54`)** | **100.0% (`48/48`) / 88.9% (`48/54`)** | **+33.33 pp raw** (`q = 7.2e-5`) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig2_multi_agent_stability_and_latency_dark.png">
  <img src="docs/assets/fig2_multi_agent_stability_and_latency_light.png" alt="16-Agent Stability and Sub-10 ms Inter-Token Tail Latency">
</picture>

<sub>Figure 2 — Zero stalls across realistic asynchronous multi-agent chaos and sub-10 ms inter-token tail latency (`ITL p95 = 9.88 ms`) at `16` concurrent streams on `4× RTX 4090`.</sub>

---

<a id="ampere-benchmarks"></a>

## Consumer Workstation: `Qwen4-35B-A3B` on `2× RTX 3090` (`48 GiB`, Ampere `sm_86`)

Dedicated Ampere support with INT8 Tensor Core prefill, `cp.async` stage-8 decode, and asymmetric desktop display headroom (`2.5 GiB` reserved on GPU 0). Runs on a `1000 W` PSU with both GPUs **power-capped at `300 W`/GPU**. See [docs/AMPERE-DUAL-3090.md](docs/AMPERE-DUAL-3090.md) for the complete matrix, hybrid RAM/NVMe study, and desktop setup.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig3_ampere_workstation_dark.png">
  <img src="docs/assets/fig3_ampere_workstation_light.png" alt="Standalone 2x RTX 3090 Ampere Workstation Benchmarks">
</picture>

<sub>Figure 3 — Standalone Ampere (`sm_86`) `2× RTX 3090` (`48 GiB`, `300 W`/GPU cap): dedicated INT8 Tensor Core kernels deliver `480K` cold prefill and up to `3×` faster multi-agent turns without FP8 hardware.</sub>

| Metric (`2× RTX 3090`, `48 GiB`, `300 W`/GPU cap) | Upstream Vanilla (`IQ3_XXS`, `320K`) | Strata-AGX (`IQ3_XXS`, `512K`) | Strata-AGX (`IQ3_XXS + BF16 PLE`, `512K`) | Strata-AGX (`Q3_K_XXS`, `512K`) |
| --- | ---: | ---: | ---: | ---: |
| **Peak Cold Prefill (`480K` support)** | 5,728 tok/s (`320K`/`480K` Fail) | **9,346 tok/s** (`480K`: 6,640) | **9,766 tok/s** (`480K`: 7,684) | **8,876 tok/s** (`480K`: 6,630) |
| **512-tok Decode (`1 / 2 / 4` users)** | 132.5 / 205.9 / 306.0 tok/s | **184.6 / 288.2 / 392.5 tok/s** | **168.7 / 233.1 / 398.0 tok/s** | **138.7 / 239.6 / 309.1 tok/s** |
| **Energy Efficiency (`4` users, `512`-tok)** | 0.460 tok/J (`603.4 Wh/1M`) | **0.626 tok/J** (`444.0 Wh/1M`) | **0.642 tok/J** (`432.7 Wh/1M`) | **0.512 tok/J** (`542.4 Wh/1M`) |
| **Realistic Async Chaos (`turns/min`)** | 22.4 tpm (`64.3 s`, PASS) | 47.5 tpm (`30.4 s`, PASS) | 38.3 tpm (`37.7 s`, PASS) | **79.8 tpm (`18.1 s`, PASS)** |
| **Teacher-Forced Parity (`30` prompts)** | Reference | `mean KL 0.062`, `30/30` top-1 | `mean KL 0.079`, `30/30` top-1 | **`mean KL 0.011`, `30/30` top-1 (`6/6` gen)** |

---

<a id="quality-and-efficiency"></a>

## Quality-Lift, Token Efficiency & Energy per Solve

We evaluate `2` quantizations × `4` treatments (`Q8_0 PLE`, `BF16 PLE`, `jamesarslan` Apache-2.0 LoRA, and both) in full reasoning mode across ~`7,500` items per certified arm. Explore the complete Pareto matrix, McNemar tests, and published `BF16` / Western historical peer context in [docs/QUALITY-LIFT.md](docs/QUALITY-LIFT.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig4_quality_pareto_and_honesty_dark.png">
  <img src="docs/assets/fig4_quality_pareto_and_honesty_light.png" alt="Quality-Lift Pareto Frontier and Matched Same-Quant Paired Deltas">
</picture>

<sub>Figure 4 — `2×4` quantization, PLE, and LoRA Pareto frontier (`n=549` screen) alongside same-quant paired deltas versus Upstream Vanilla across `7,500+` items (`95%` CIs), including the one disclosed `Q3_K_XXS` `HumanEval+` regression.</sub>

- **Best Quality-Lift Combo on Ada (`IQ3_XXS + BF16 PLE + LoRA`):** Leads the Pareto screen (`76.32%` pooled) and lifts **BFCL Schema irrelevance refusal by `+17.74 pp`** (`28.07%` vs. `10.34%`, `q = 1.94e-30`) and **MRCR by `+15.28 pp`** (`84.72%` vs. `69.44%`, `q = 6.66e-8`), with a disclosed LoRA decode tax (`1,824.2` vs. `2,537.4 tok/s` at `16` users).
- **Failed Attempts Burn `2.7×–12.7×` More Tokens on Hard Reasoning & Coding (`1.1×–12.7×` overall):** On `Strata-AGX (IQ3_XXS)`, solved `AIME 2025` traces have a median of `2,180` output tokens (`11.6 s`) versus `10,566` tokens (`54.3 s`) for failed attempts (`4.85×`, `86.6%` reasoning share); `GPQA-Diamond` median failed-to-solved ratio is `7.73×` (`1,197` vs. `9,248`) and `LiveCodeBench` is `12.66×` (`803` vs. `10,161`). Cutting wasted generation and serving at `16`-user concurrency drops energy per solved problem from **`30.40 kJ` (`c=1` Vanilla) → `3.80 kJ` (`c=16` Strata-AGX)** on `AIME 2025`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig5_reasoning_failure_tax_and_energy_dark.png">
  <img src="docs/assets/fig5_reasoning_failure_tax_and_energy_light.png" alt="Reasoning Failure Tax, Output Token Budget, and Wall-Socket Energy per Solve">
</picture>

<sub>Figure 5 — Per-case output tokens for solved versus failed traces (`7,000+` cases on `4× RTX 4090`) and wall-socket energy per solve (`(GPU + CPU) × 1.10` overhead): faster decode plus `16`-stream batching lowers energy per solve by `8×–10×`.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig6_terminal_bench_trajectories_dark.png">
  <img src="docs/assets/fig6_terminal_bench_trajectories_light.png" alt="Terminal-Bench 2.0 Docker Agent Trajectories and Prefix Cache Hit Rate">
</picture>

<sub>Figure 6 — Harbor Terminal-Bench 2.0 (`n=30` live Docker engineering tasks, `4× RTX 4090`): `94%` KV prefix reuse solves `22/30` tasks in `10.8` minutes median (`46K` output tokens) versus `123K` median output tokens on failed runs.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig11_tokens_to_answer_pareto_dark.png">
  <img src="docs/assets/fig11_tokens_to_answer_pareto_light.png" alt="Tokens-to-Answer and Quality-Throughput Pareto across Local Qwen4-35B Arms and Dec 2026 Open Peers">
</picture>

<sub>Figure 11 — Tokens-to-answer &amp; quality-latency Pareto across `28,483` plotted `4× RTX 4090` traces (`Core-6` `n=2,666` &amp; `BFCL` `n=5,051`) alongside separate Artificial Analysis v5.1 Dec 2026 open-peer token budgets. Strata-AGX cuts time-to-answer up to `1.8×` (`8.5 s` vs `15.3 s` median solved latency) without token bloat, `BF16 PLE + LoRA` trims tool-calling token burn by `14–15%` (`351` vs `407–413` tok/solve while lifting accuracy to `80.1%`), and `Qwen4-35B`'s higher native verbosity (`213M` vs `85M` on `Muse Glimmer 1.5`) makes `3B`-active decode speed (`285 c=1 / 2,646 c=24 tok/s` on `4× 4090`) decisive.</sub>

---

## `Qwen3.8-Flash-Next` (`125B IQ3_S`) on `4× RTX 4090`

Standing standalone reference on identical `125B IQ3_S` weights (`8` slots, `512K` max context). Full 9-suite paired McNemar table in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#4a-qwen38-flash-next-125b-iq3_s-standalone-upstream-vanilla-vs-strata-agx).

| Metric (`4× RTX 4090`, `96 GiB`) | Upstream Vanilla | Strata-AGX | Improvement |
| --- | ---: | ---: | ---: |
| **Cold Prompt Processing (`4K → 131K Peak`)** | 1,523 → 2,818 tok/s | **7,937 → 18,252 tok/s** | **5.21× → 6.48×** |
| **262K Cold First-Token Latency** | 95.21 s | **14.84 s** | **-84.4%** |
| **16K Interactive Chat (`8` users)** | 0.003 req/s (1% pass) | **0.372 req/s (89% pass)** | **113.5×** |
| **16K Chat Latency (`TTFT p95` / `ITL p95`)** | 135,941 ms / 178.9 ms | **1,040 ms / 9.78 ms** | **-99.2% / -94.5%** |
| **Idle / Peak Host RAM (`0` Swap) · Cold Boot** | 49.1 / 67.6 GiB · 107.9 s | **14.5 / 28.6 GiB · 82.8 s** | **-70.4% RAM · -23.3% boot** |
| **9-Suite Paired Accuracy (`n=1,160`, `T=0`)** | 90.17% (`1,046/1,160`) | **91.21% (`1,058/1,160`)** | **+1.03 pp · `0` sig. regressions** |

---

<a id="head-to-head"></a>

## Head-to-Head: `Qwen4-35B-A3B` vs. `Qwen3.8-Flash-Next` (Matched Only)

Every row below runs the **exact same benchmark, harness, and sample count** on both models on `4× RTX 4090` (zero empty cells). See the complete matched comparison in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#4b-head-to-head-qwen4-35b-a3b-vs-qwen38-flash-next-matched-benchmarks-only).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig7_qwen4_vs_qwen38_head_to_head_dark.png">
  <img src="docs/assets/fig7_qwen4_vs_qwen38_head_to_head_light.png" alt="Matched Head-to-Head: Qwen4-35B-A3B vs Qwen3.8-Flash-Next 125B on 4x RTX 4090">
</picture>

<sub>Figure 7 — Matched `4× RTX 4090` comparison under Strata-AGX: `Qwen4-35B-A3B` (`IQ3_XXS`) leads serving speed, multi-agent concurrency, and long-context tracking while `Qwen3.8-Flash-Next` (`125B IQ3_S`) holds the edge on PhD science, olympiad math, and coding benchmarks.</sub>

| Category | Benchmark | Sample Size / Regime | Strata-AGX `Qwen4` (`35B`) | Strata-AGX `Qwen3.8` (`125B`) | Delta / Ratio |
| --- | --- | --- | ---: | ---: | ---: |
| **Speed** | **Cold Prefill (`8K / 64K / 256K`)** | Matched gateway | **22.2K / 42.9K / 41.0K tok/s** | 10.7K / 16.9K / 14.8K tok/s | **2.08×–2.78×** |
| **Speed** | **512-tok Decode (`1 / 4 / 8` users)** | Matched gateway | **308 / 1,010 / 1,523 tok/s** | 173 / 502 / 888 tok/s | **1.71×–2.01×** |
| **Knowledge** | **GPQA-Diamond** (PhD science) | `n=198`, `16K` cap | 82.83% (`164/198`) | **88.38% (`175/198`)** | -5.55 pp |
| **Knowledge** | **MMLU-Pro** (Professional exams) | `n=1,000` | 72.30% (`723/1,000`) | **87.00% (`870/1,000`)** | -14.70 pp |
| **Knowledge** | **BIG-Bench Hard** (Logic) | `n=500` | **91.60% (`458/500`)** | 78.20% (`391/500`) | **+13.40 pp** |
| **Math** | **AIME 2025** (Olympiad math) | `n=30`, `16K` cap | 73.33% (`22/30`) | **90.00% (`27/30`)** | -16.67 pp |
| **Coding** | **HumanEval+** (Python edge tests) | `n=164` | 80.49% (`132/164`) | **93.29% (`153/164`)** | -12.80 pp |
| **Coding** | **MultiPL-E C++17** (Compiled) | `n=160` | 86.88% (`139/160`) | **93.75% (`150/160`)** | -6.87 pp |
| **Agentic** | **BFCL Multi-Turn** (API trajectories) | `n=150` | **98.67% (`148/150`)** | 97.33% (`146/150`) | **+1.34 pp** |
| **Long Context** | **GraphWalks** (Graph traversal) | `n=100` | **99.00% (`99/100`)** | 82.00% (`82/100`) | **+17.00 pp** |
| **Long Context** | **BABILong** (Multi-hop tracking) | `n=120` | **86.67% (`104/120`)** | 74.17% (`89/120`) | **+12.50 pp** |
| **Concurrency** | **16K Interactive Chat (`8` users)** | Matched load test | **1.640 req/s** (`5.56 ms` ITL p95) | 0.372 req/s (`9.78 ms` ITL p95) | **4.41×** |

---

<a id="dec-2026-peers"></a>

## Where Local `Qwen4-35B` Stands Among Dec 2026 Open Rivals & Western Frontier Clouds

Live December 21, 2026 [Artificial Analysis](https://artificialanalysis.ai/) & official model-card comparison — **un-cherry-picked** across late-2026 frontier clouds, newer Dec 17–18 local open-weight rivals, and 2026 Western workhorses/budget APIs. Complete 3-tier table, methodology version walls, and community trade-off disclosures live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#5-dec-2026-open-rivals-western-frontier-context--energy-roi).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig9_local_vs_2026_western_frontier_dark.png">
  <img src="docs/assets/fig9_local_vs_2026_western_frontier_light.png" alt="Where Local Qwen4-35B Stands Among Dec 2026 Open Rivals, Western Workhorses, and Frontier Clouds">
</picture>

<sub>Figure 9 — Identical-harness Artificial Analysis Terminal-Bench 4.1 (`%` solved) and single-user decode speed vs. `3:1` blended price (`log10 $/1M`). Local `Strata-AGX` `4× RTX 4090` `IQ3_XXS` runs at `337.2 tok/s` and `$0.0201/1M` (`c=1` `3:1` blended electricity, `excl. CapEx`) — `3.31×` faster and `6.7×` cheaper than the `Qwen4-35B` API (`$0.135/1M`, `101.8 tok/s`). At `c=16` decode-only: `$0.0145/1M` (`IQ3_XXS`), `$0.0124/1M` (`Q3_K_XXS`). Quantized local `IQ3_XXS` (`81.0%` `avg@3` / `81.3%` `T=0` `GPQA-Diamond`) and `Q3_K_XXS` (`80.0%` / `82.8%`) are distinct from the `BF16` weights (`86.9%` official `GPQA-Diamond`) scored on AA Terminal-Bench 4.1 (`21.2%`).</sub>

| Tier | Model (Release) | Weights / Size | AA Index v5.1 | Terminal-Bench 4.1 | `3:1` Blended `$/1M` | Speed (`tok/s`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Frontier Ceiling** | **`GPT-6.3 Astra`** (Dec '26) | Closed | 61.5 | **66.2%** | $16.00 | 55.6 |
| **Frontier Ceiling** | **`Gemini 4 Neon`** (Nov '26) | Closed | 59.1 | **65.2%** | $6.00 | 132.4 |
| **Frontier Ceiling** | **`Claude Fable 5.2`** (Nov '26) | Closed | **61.6** | 61.6% | $16.00 | 110.2 |
| **Frontier Ceiling** | **`Gemini Helium`** (Dec '26) | Closed | 54.8 | 61.6% | $3.00 | 246.2 |
| **Frontier Ceiling** | **`Claude Opus 5.5`** (Sep '26) | Closed | 55.1 | 59.1% | $8.00 | 119.0 |
| **Frontier Ceiling** | **`DeepSeek V4.1 Flash`** (Dec '26) | Open `~552B/16B` | 37.7 | 53.0% | $0.53 | 246.2 |
| **Open Local Rival** | **`Muse Glimmer 1.5`** (Dec 18 '26) | Open `30B` dense | 31.0 | **34.9%** | — *(self-host)* | — |
| **Open Local Rival** | **`Mistral 5 Nano`** (Dec 17 '26) | Open `95B/7B` MoE | **33.3** | 32.8% | $0.15 | **320.7** |
| **Local Target** | **`Qwen4-35B-A3B`** (`BF16` API ref, Dec '26) | Open `35B/3B` MoE | 23.9 | 21.2%† | $0.135 | 101.8 |
| **Local Target** | **`Strata-AGX Qwen4-35B` (`IQ3_XXS`, local)** | `3`-bit `4× 4090` | — *(quantized)* | — *(not run on AA 4.1)* | **$0.0201**\* (`$0.0145` `c=16` dec) | **337.2** (`2,537` `c=16`) |
| **Open Local Rival** | **`Inkling 2 Mini`** (Nov '26) | Open `26B/5B` | 19.0 | 5.6% | $0.24 | 105.1 |
| **Open Local Rival** | **`Nemotron 3.5 Super VL`** (Oct '26) | Open `120B/12B` | 12.5 | 0.0% | $0.24 | 387.4 |
| **Budget / Workhorse** | **`Muse Ember 1.1`** (Dec '26) | Closed API | **37.1** | **54.0%** | **$0.14** | 289.6 |
| **Budget / Workhorse** | **`Claude Haiku 5.5`** (Oct '26) | Closed | 34.1 | 33.3% | $0.20 | 260.2 |
| **Prior-Gen Western** | **`Claude Opus 4.8`** (May '26) | Closed | — *(pre-v5.1)* | 21.7% | $10.00 | 88.2 |
| **Prior-Gen Western** | **`Gemini 3.8 Flash`** (Sep '26) | Closed | — *(pre-v5.1)* | 18.2% | $1.50 | 132.6 |
| **Prior-Gen Western** | **`Claude Sonnet 5`** (Jun '26) | Closed | — *(pre-v5.1)* | 14.7% | $4.00 | 107.3 |
| **Prior-Gen Western** | **`GPT-6 Luna`** (Sep '26) | Closed | 24.4 | 12.6% | $0.20 | 143.3 |
| **Prior-Gen Western** | **`Claude Sonnet 4.6`** (Feb '26) | Closed | — *(pre-v5.1)* | 2.5% | $6.00 | 61.1 |
| **Prior-Gen Western** | **`Claude Opus 4.6` / `Gemini 3.1 Pro`** (Feb '26) | Closed | — *(pre-v5.1)* | — / 4.0% | $10.00 / $4.50 | 55.0 / 125.4 |

<sub>Source: [Artificial Analysis](https://artificialanalysis.ai/) (snapshot `2026-12-21`) and local `4× RTX 4090` receipts. \*Local `$0.0201/1M` is `c=1` `3:1` blended electricity (`75%` prefill at `7.67 Wh/1M` + `25%` decode at `849.36 Wh/1M` at `$0.092/kWh`, `excl. CapEx`); `c=16` decode-only is `$0.0145/1M` (`IQ3_XXS`) and `$0.0124/1M` (`Q3_K_XXS`). †`TB 4.1` (`21.2%`) and `AA v5.1` (`23.9`) are scored on `BF16` weights — local `IQ3_XXS` / `Q3_K_XXS` are quantized. **Honest bottom line:** Newer open rivals `Muse Glimmer 1.5` (`30B` dense) and `Mistral 5 Nano` (`95B/7B`) surpass `Qwen4-35B-A3B` on coding depth, and Meta's closed `$0.14/1M` `Muse Ember 1.1` cloud API undercuts local CapEx on raw intelligence. Local `Qwen4-35B-A3B` on `Strata-AGX` earns its keep via **`3B`-active MoE concurrency (`2,537 tok/s` at `c=16`)**, room for **`16 × 512K` KV**, offline privacy, zero rate limits, and custom adapters.</sub>

---

<a id="teamwork-scaling"></a>

## **3-Peer Equal-Teamwork Test-Time Scaling (Disclosed 3× Peer / ~7–8× Token Budget)**

Running **3 equal `Qwen4-35B-A3B` peers** (`IQ3_XXS` + `BF16 PLE` + `310/310` static LoRA on `4× RTX 4090`, `24 × 512K` pool, **zero boss/leader model**) through blind Round-1 orthogonal lenses → anonymized Round-2 cross-critique → deterministic sandbox-verified Round-3 arbitration beats both single-pass `1×` and `3× MajVote@3` on **`AIME 2026` (`+10.0 pp` over `MajVote@3`)** and lifts matched **`LiveCodeBench v6` AtCoder (`n=60`)** by **`+6.7 pp`** (`43/60 → 47/60`, McNemar `p=0.39`, both scored with the identical `main()/solve()` entry-fallback hidden-test grader) — at an openly disclosed **`7.0×–7.8×` output-token** (`9.4×` total tokens on AIME) and **`2.5×` median wall-time** (`3.5×–6.3×` mean per-case; `6.3×` aggregate suite wall on AIME) compute budget. Full telemetry, confidence intervals, and primary citations live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-2026-frontier-suites--3-peer-equal-teamwork-test-time-scaling-4-rtx-4090).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig12_frontier_teamwork_scaling_dark.png">
  <img src="docs/assets/fig12_frontier_teamwork_scaling_light.png" alt="2026 Frontier Benchmarks and 3-Peer Equal-Teamwork Test-Time Scaling on 4x RTX 4090">
</picture>

<sub>Figure 12 — Left: strict paired test-time scaling (`1×` vs. `3× MajVote@3` vs. `3× Equal-Peer Teamwork`, `7.0×–7.8×` output tokens, `9.4×` total tokens on AIME, `2.5×` median wall time, zero boss model) on `AIME 2026` (`n=30`) and `LiveCodeBench v6` matched AtCoder (`n=60`). Right: strictly same-version 2026 suites (`AIME 2026`, `τ²-bench` macro, `Terminal-Bench 2.0` excluding `TB 2.1`/`4.1`, and `LiveCodeBench v6` full) against live-cited 2026 peers. Raw receipt: [docs/results/2026-12-22/frontier_teamwork_summary.json](docs/results/2026-12-22/frontier_teamwork_summary.json).</sub>

### Paired Test-Time Scaling (`1×` Single vs. `3×` Equal-Peer Teamwork)

| Suite (Strict Paired, `4× RTX 4090`) | `n` | `1×` Single | `3×` Equal-Peer Teamwork | Lift &amp; Anti-Sycophancy Proof | Disclosed Compute Budget |
| --- | ---: | ---: | ---: | --- | --- |
| **`AIME 2026`** (`math-ai/aime26`) | `30` | 80.0% (`24/30`; Peer-0 norm 83.3%) | **96.7% (`29/30`)** | **+16.7 pp** vs. `1×` / **+13.3 pp** vs. Peer-0 norm / **+10.0 pp** vs. `MajVote@3` (`86.7%`, `26/30`); `3` pure rescues; per-peer R1→R2 (`/90` slots) norm flips `R→W=1 / W→R=10` | **`7.03×` out / `9.39×` total tok** (`7.27×` agg) · **`2.45×` med** (`3.46×` mean / `6.32×` suite) wall |
| **`LiveCodeBench v6`** (Matched AtCoder) | `60` | 71.7% (`43/60`, identical grader) | **78.3% (`47/60`)** | **+6.7 pp** (`E 20/20`, `M 12/14`, `H 15/26`; `1,200` sandbox checks; McNemar `n10=8 / n01=4, p=0.39` n.s.; AtCoder `n=60` is `+14.0 pp` easier than full `test6`) | **`7.78×` out tok** · **`2.52×` med** (`6.34×` mean) wall |

### Matched 2026 Agentic, Coding &amp; Reasoning Suites (Same-Version References)

| Suite (Exact Matched Version) | Local `Qwen4-35B-A3B` (`4× RTX 4090`) | Matched 2026 Frontier &amp; Open-Weight Peers | Primary Source |
| --- | --- | --- | --- |
| **`AIME 2026`** (`n=30`, MathArena) | **96.7%** (`3× Team*`) · 86.7% (`MajVote@3`) · 80.0% (`1×`) | `GPT-5.5` **100.0%** · `Gemini 3.1 Pro` **98.3%** | [MathArena](https://matharena.ai/aime2026/) |
| **`τ²-bench` Macro** (self-hosted sim†) | **76.7% macro** (`Tel 90.0%` · `Ret 75.0%` · `Air 65.0%`; `20×2/dom`, `82.2%` KV hit) | `Qwen3.5-397B-A17B` **87.9%** · `Qwen3.5-35B-A3B` **81.2%** *(official `GPT-4.1` user sim)* | [HF Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) |
| **`Terminal-Bench 2.0`** (`n=30`, `1.0×` limit‡) | **56.7%** (`17/30`, 95% CI `39–73%`; `13/14` non-timeout, `4/16` timed-out; `92.6%` KV hit) | `GPT-5.5 (Codex)` **82.7%** · `Gemini 3.1 Pro` **68.5%** · `DeepSeek V4 Pro` **67.9%** · `Claude Opus 4.6` **65.4%** · `Claude Sonnet 4.6` **59.1%** · `Qwen3.5-35B-A3B` **40.5%** *(all `n=89` full)* | [tbench.ai](https://tbench.ai/leaderboard/terminal-bench/2.0) |
| **`LiveCodeBench v6`** (`test6.jsonl`, `n=175`§) | **57.7%** (`1×` full `101/175`: `E 97.7% / M 63.5% / H 32.5%`; `99/175` hit `9,848`-tok cap: `31.3%` capped vs. `92.1%` uncapped) | `Gemini 3.5 Flash` **93.0%** · `Qwen3.5-35B-A3B` **74.6%** *(Full v6 `2024-08..2025-05`)* | [LiveCodeBench](https://livecodebench.github.io/leaderboard.html) |

<sub>\*`3×` Equal-Peer Teamwork uses `7.03×–7.78×` output tokens (`9.39×` total on AIME; `2.45×–2.52×` median wall time) across 3 equal `Qwen4-35B-A3B` peers with zero boss model. †Local `τ²-bench` runs `20` tasks × `2` epochs/domain using a self-hosted `Qwen4-35B` user simulator (distinct from official `GPT-4.1`-sim leaderboard). ‡Reconciling `TB 2.0 (n=30)`: Dec 21 runs above used an extended `2,400 s` per-task cap (`73.3%` base `IQ3_XXS`, `63.3%` `+BF16+LoRA`), whereas Dec 22 ran Harbor's strict `1.0×` default per-task timeout (`56.7%`, `16/30` timed out). §`test6.jsonl` (`2025-01-04..2025-04-06`) is narrower than full LCB v6 (`2024-08..2025-05`); `AtCoder n=60` (`1× 71.7% → 3× 78.3%`) is isolated in the paired table above and never ranked against Full-v6 peers. Also verified (`1×` standalone, `8K` cap): **`LoCoDiff` `40.0%` (`24/60`, `~33K` avg ctx, `0` errors)** vs. Dec 21 `4K`-capped `26.7%`. `Aider Polyglot` single-turn 0-shot Inspect is omitted from frontier charts and disclosed in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6d-honest-omission-disclosure-aider-polyglot-0-shot-single-turn).</sub>

---

<a id="architecture"></a>

## Architecture & Honest Tradeoffs

Strata-AGX builds `build-q4lite/strata` (`Qwen4-35B-A3B`) and `build/strata` (`Qwen3.8-Flash-Next`) from one unified C++/CUDA tree. Every optimization is opt-in (`STRATA_Q4_OPT=0` restores upstream defaults).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig8_engine_pipeline_architecture_dark.png">
  <img src="docs/assets/fig8_engine_pipeline_architecture_light.png" alt="Unified Ada FP8 and Ampere INT8 3-Tier Engine Pipeline Architecture">
</picture>

<sub>Figure 8 — Opt-in `Qwen4-35B-A3B` (`3B` active, `IQ3_XXS`) execution pipeline from zero-copy HTTP gateway through dual-silicon Tensor Core prefill (Ada `sm_89` FP8 E4M3 / Ampere `sm_86` INT8), coalesced CUDA-graph decode with static LoRA fusion, and bidirectional 3-tier Merkle KV &amp; PLE persistence.</sub>

| Subsystem | Key Mechanisms | Target Hardware |
| --- | --- | --- |
| **Tensor Core Prefill** | FP8 E4M3 (`sm_89`) and INT8 Tensor Core (`sm_86`) dense &amp; grouped MoE prefill, Gated DeltaNet fusion, 4-stage async ring overlap. | Ada `sm_89` (`51.8K HTTP / 60.8K eng`, `4× 4090`) &amp; Ampere `sm_86` (`12.4K HTTP / 12.7K eng`, `2× 3090`) |
| **Wide Decode & Graphs** | Fused IQ3/Q3_K MoE decode, `310/310` static LoRA fusion (`4× 4090`), `8`-stage `cp.async` MMVQ (`sm_86`), coalesced CUDA graphs, `72 MiB` Ada L2 pinning, shared 4-bit MTP drafting. | `2,646 tok/s` (`4× 4090`, `24×512K`, `14.6 ms` p95 ITL) · `770 tok/s` (`2× 3090`, `12×256K` HTTP; `900` dec-win) |
| **Prefix Cache & NVMe** | Bidirectional Merkle prefix caching, paged `Q4_0` KV + `4 GiB` hot VRAM PLE (`4× 4090`), `mlock`'d `2 MiB` THP RAM spillover, `O_DIRECT` incremental NVMe checkpoints. | `93.2%–94.5%` Terminal-Bench 2.0 cache hit (`n=30`) |
| **Quality-Lift Stack** | `Q8_0` / `BF16` PLE tables, static load-time `--lora` merge (`310/310` tensors), `tool_call_recovery` (`+5.4 pp` valid tool parse rate). | `76.32%` pooled Pareto screen · `+17.7 pp` BFCL irrelevance · `-14–15%` BFCL token burn |

### Honest Tradeoffs & Known Limits

1. **Known `Q3_K_XXS` `HumanEval+` Regression:** On `4× RTX 4090`, `Strata-AGX (Q3_K_XXS)` scored `75.20%` vs. `80.89%` on Vanilla `Q3_K_XXS` (`-5.69 pp`, `q = 0.0126`). `IQ3_XXS` showed `+4.47 pp` (`82.52%` vs. `78.05%`).
2. **LoRA Decode Tax:** Unfused single-pass LoRA lowers `16`-user decode by `~28%–38%` on Ada (`2,537 → 1,824 tok/s` on `IQ3_XXS`; `2,262 → 1,388 tok/s` on `Q3_K_XXS`) and `~8%` on Ampere (`392 → 360 tok/s`).
3. **Ada Precision-Gate Bypass Found in Audit:** In this snapshot, `STRATA_QWEN4_W8_SAFE=3` was bypassed under `STRATA_SHARED_KV_POOL=1` on Ada (`mean KL = 1.725`, `max KL = 4.411` at `T = 80..545`). Ampere INT8 TC remained clean (`mean KL = 0.011–0.079`, `30/30` top-1). Surgical fixes are queued for the next precision release.
4. **`LoCoDiff` Completion Cap:** In the Dec 21 baseline sweep (`max_tokens=4096`), `68.3%` (`41/60`) of `LoCoDiff` prompts hit the `4,096`-token completion cap across all arms (`26.7%` on `IQ3_XXS`). Raising the cap to `8,192` tokens in the Dec 22 frontier sweep lifted `LoCoDiff` to **`40.0%` (`24/60`)** (`~33K` avg ctx, `0` errors).
5. **Ampere `BF16 PLE` & Host RAM:** `BF16 PLE` adds `+17.9 GiB` locked PLE RAM over `Q8_0 PLE` (`38.8 GiB` vs. `20.9 GiB` locked `VmLck`; `47.4 GiB` vs. `26.9–27.0 GiB` boot RSS). On the `64 GiB` dual-3090 host, post-stress swap rose (`1.6–10.9 GiB`, `1,631–11,180 MiB`); all 13 Ampere quality suites completed `100%` cleanly (including full `288/288` `MRCR` at `84.38%`).
6. **Non-P2P PCIe & Model Scale:** Consumer `4× RTX 4090` (`0` P2P) uses pipeline parallelism (`PP4`), and `Qwen3.8-Flash-Next (125B)` retains the edge on PhD science and olympiad math while `Qwen4-35B-A3B` leads throughput and long-context multi-agent density.

---

<a id="quickstart"></a>

## Quickstart & Reproduction

**Prerequisites:** Linux (`x86_64`), CUDA 12.4, `g++-13`, CMake 3.24+, Python 3.10+. See [docs/STRATA-AGX-GUIDE.md](docs/STRATA-AGX-GUIDE.md) for all curated profiles and [docs/AMPERE-DUAL-3090.md](docs/AMPERE-DUAL-3090.md) for `sm_86` builds.

```sh
git clone https://github.com/MAHDI-AQ/Strata-AGX.git && cd Strata-AGX

# Build Qwen4-35B-A3B (Ada sm_89 + Ampere sm_86)
cmake -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89" \
  -DCMAKE_CXX_COMPILER=g++-13 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_ADA_FP8=ON
cmake --build build-q4lite -j

# Launch with a curated turnkey config (STRATA_THP_DISABLE=0, 2 MiB THP enabled)
python3 terminal/serve/server.py --config configs/qwen4-35b-iq3xxs-4x4090.json
# Or dual RTX 3090 desktop-safe config:
python3 terminal/serve/server.py --config configs/qwen4-35b-q3kxxs-2x3090-asym.json

# Run reproducible smoke/benchmark checks
./scripts/reproduce_showcase.sh --rig 4x4090 --config configs/qwen4-35b-iq3xxs-4x4090.json --tier smoke
```

---

## Documentation & Attribution

- [docs/COMMUNITY-RECIPES.md](docs/COMMUNITY-RECIPES.md) — Verified `1×` to `4×` consumer `RTX 3090` / `RTX 4090` scaling matrix, hardware auto-detection wizard (`tools/agx_wizard.py`), `32G/64G/96G+` RAM tiers, and drop-in coding-agent configs.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Dual-rig disclosures, full serving/energy curves, paired McNemar tables, scorer fixes, live Dec 2026 peer comparison & ROI, and provenance.
- [docs/AMPERE-DUAL-3090.md](docs/AMPERE-DUAL-3090.md) — Consumer `2× RTX 3090` (`sm_86`, `300 W`/GPU cap) architecture, benchmarks, and hybrid RAM/NVMe study.
- [docs/QUALITY-LIFT.md](docs/QUALITY-LIFT.md) — `IQ3_XXS` / `Q3_K_XXS` × `PLE` × `LoRA` Pareto study, `BF16` & historical peer anchors, and 4-profile operator guide.
- [docs/STRATA-AGX-GUIDE.md](docs/STRATA-AGX-GUIDE.md) — Curated configs, architecture flags, safety bans, and prompt-cache HTTP headers.
- [docs/SETTINGS.md](docs/SETTINGS.md) — Complete auto-generated engine and server flag register.
- [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md) & [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md) — Upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT), model, quantization, LoRA, and benchmark attributions.
