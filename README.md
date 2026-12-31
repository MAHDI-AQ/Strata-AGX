<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata-AGX" width="320">
  </picture>
</p>

<h2 align="center">Strata-AGX — Multi-GPU CUDA & Serving Sidecar for Ada (<code>sm_89</code>) & Ampere (<code>sm_86</code>)</h2>

<p align="center">
  C++/CUDA multi-GPU LLM inference sidecar pinned to <a href="https://github.com/Niko1221/Strata"><code>Niko1221/Strata</code></a> <code>v0.2.42 @ 64056e7d7</code> (release binary links zero GGML — MIT; fork tags <code>v0.2.43-agx</code>/<code>v0.2.44-agx</code> stay on the <code>v0.2.42</code> base, upstream latest <code>v0.2.47</code> as of Dec 30, 2026) targeting <b>NVIDIA RTX 4090 (<code>sm_89</code>)</b> and <b>RTX 3090 (<code>sm_86</code>)</b>.<br>
  <b><code>0 B</code> disallowed <code>ptxas</code> register spills · Bit-exact lossless speculative &amp; multi-slot M-RoPE batching (<code>KL = 0.000000</code>, <code>78/78</code> &amp; <code>72/72</code> on <code>4×4090*</code>, <code>42/42</code> &amp; <code>36/36</code> on <code>2×3090</code>) · Official 12-suite <code>evalscope</code> parity (<a href="#numerical-parity">BF16/IMMA FMA physics</a>) · <code>0</code> Xids · <code>2×–4× RTX 4090*</code> requires community <code>BAR1-P2P</code> driver patches.</b>
</p>

<p align="center">
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/agx-ci.yml"><img src="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/agx-ci.yml/badge.svg?branch=main" alt="AGX Sidecar Gates"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/docs.yml"><img src="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/docs.yml/badge.svg?branch=main" alt="Docs CI"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/releases"><img src="https://img.shields.io/badge/release-v0.2.44--agx-0ab887" alt="Release v0.2.44-agx"></a>
  <a href="https://github.com/Niko1221/Strata/releases/tag/v0.2.42"><img src="https://img.shields.io/badge/upstream%20base-v0.2.42-2563eb" alt="Upstream Base v0.2.42"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/CUDA-sm__89%20%7C%20sm__86-76B900?logo=nvidia&logoColor=white" alt="CUDA sm_89 and sm_86">
</p>

<p align="center">
  <a href="#factorized-ablation"><b>1. Ablation</b></a> ·
  <a href="#dual-rig-results"><b>2. Dual-Rig &amp; Parity</b></a> ·
  <a href="#showcase-gallery"><b>8-Plate Gallery</b></a> ·
  <a href="#consumer-gpu-scaling"><b>3. 1×–4× Scaling</b></a> ·
  <a href="#architecture"><b>4. Architecture</b></a> ·
  <a href="#quickstart"><b>5. Quickstart</b></a> ·
  <a href="https://mahdi-aq.github.io/Strata-AGX/"><b>Full-Screen Gallery ↗</b></a> ·
  <a href="https://mahdi-aq.github.io/Strata-AGX/explorer/"><b>Interactive Explorer ↗</b></a> ·
  <a href="docs/agx/README.md"><b>AGX Docs</b></a>
</p>

---

<a id="factorized-ablation"></a>

## 1. 4-Row Factorized Ablation (`4× RTX 4090*`, Official `NVIDIA aiperf` + `evalscope`)

> Every `v0.2.43-agx` / `v0.2.44-agx` (`0-ULP` naming-alias release) benchmark serves `ukisai/Swift-Qwen4-35B-A3B` (`Q4_K_S`) + RAM-locked `Qwen4-35B-A3B-ngram-BF16.gguf` + `mmproj-Qwen4-35B-A3B-BF16.gguf` (`R3` adds optional `Pi-Agent-LoRA v5.0` at `:0.5`, `+0 MiB` VRAM), measured via `NVIDIA aiperf 0.14.0` and `evalscope[bfcl,sandbox]` (`T=0.0, seed=42`, `</think>` stripped) against a clean upstream `v0.2.42 @ 64056e7d7` checkout (`docs/results/2026-12-30/official_oss_eval_summary.json`).

### 1A. Serving Throughput, Tail Latency &amp; Energy (`NVIDIA aiperf 0.14.0`)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Arm (<code>4×4090*</code>, <code>24 × 262K</code>)</th>
      <th colspan="2" align="center">131K Prefill<sup>†</sup></th>
      <th colspan="2" align="center">128→512 (<code>c=4</code>)</th>
      <th colspan="4" align="center">128→512 Fleet (<code>c=24</code>)</th>
    </tr>
    <tr>
      <th align="right">tok/s</th>
      <th align="right">TTFT (s)</th>
      <th align="right">tok/s</th>
      <th align="right">ITL p50 (ms)</th>
      <th align="right">tok/s</th>
      <th align="right">vs. R0</th>
      <th align="right">ITL p95 (ms)</th>
      <th align="right">tok/J</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>R0. Upstream <code>v0.2.42</code></b> (0-LoRA)</td>
      <td align="right">37,218</td>
      <td align="right">3.52</td>
      <td align="right">463.6</td>
      <td align="right">8.25</td>
      <td align="right">1,300.9</td>
      <td align="right">—</td>
      <td align="right">18.14</td>
      <td align="right">1.670</td>
    </tr>
    <tr>
      <td><b>R1. Strata-AGX</b> (0-LoRA, <code>bmtp=0</code>)</td>
      <td align="right">80,447</td>
      <td align="right">1.63</td>
      <td align="right">530.8</td>
      <td align="right">7.33</td>
      <td align="right"><b>2,563.7</b></td>
      <td align="right"><b>+97.1%</b></td>
      <td align="right"><b>8.87</b></td>
      <td align="right">2.155</td>
    </tr>
    <tr>
      <td><b>R2. Strata-AGX</b> (0-LoRA, <code>bmtp=1</code>)</td>
      <td align="right"><b>82,899</b></td>
      <td align="right"><b>1.58</b></td>
      <td align="right"><b>831.9</b></td>
      <td align="right">4.25</td>
      <td align="right">2,365.4</td>
      <td align="right">+81.8%</td>
      <td align="right">9.72</td>
      <td align="right">2.336</td>
    </tr>
    <tr>
      <td><b>R3. Strata-AGX Prod</b> (<code>+LoRA :0.5</code>)</td>
      <td align="right">82,130</td>
      <td align="right">1.60</td>
      <td align="right">830.2</td>
      <td align="right"><b>4.22</b></td>
      <td align="right">2,402.1</td>
      <td align="right">+84.6%</td>
      <td align="right">9.55</td>
      <td align="right"><b>2.385</b></td>
    </tr>
  </tbody>
</table>

<sub><sup>†</sup><code>aiperf pf_131k</code> uses English prose with <code>49.99%</code> sequential prefix reuse across all 4 arms (<code>65,536</code> new + <code>65,536</code> cached tokens). Strict <code>0%</code>-cache uniform-vocab cold stress scales both engines <code>~1.6×</code> slower (<code>51.5K</code> vs. <code>23.0K tok/s</code>) with the same <b><code>2.24×</code></b> speedup. On synthetic <code>ignore_eos:true</code> prompts at <code>c=24</code>, <code>bmtp=0</code> leads raw rate while <code>bmtp=1</code> adds <b><code>+56.7%</code></b> at <code>c=4</code>, cuts power <code>-13.5%</code> (<code>961 W</code> vs. <code>1,110 W</code>), and reaches <b><code>72.3%</code></b> MTP acceptance (<code>2,848.8</code> e2e / <code>3,120.8</code> pure <code>tok/s</code>) on real-text multi-agent runs.</sub>

### 1B. Factorized 12-Benchmark Quality (`evalscope[bfcl,sandbox]`)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Arm (<code>4×4090*</code>, <code>T=0.0, seed=42</code>)</th>
      <th align="center">Overall</th>
      <th colspan="2" align="center">Coding (%)</th>
      <th colspan="2" align="center">Tools &amp; Math (%)</th>
      <th colspan="2" align="center">Science &amp; Vision (%)</th>
    </tr>
    <tr>
      <th align="right">12-Bench Macro (%)</th>
      <th align="right">HumanEval+</th>
      <th align="right">LiveCodeBench</th>
      <th align="right">BFCL-v4</th>
      <th align="right">AIME 2025</th>
      <th align="right">GPQA-D</th>
      <th align="right">OCRBench</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>R0. Upstream <code>v0.2.42</code></b> (0-LoRA)</td>
      <td align="right">86.01</td>
      <td align="right">90.24</td>
      <td align="right">87.50</td>
      <td align="right">55.32</td>
      <td align="right"><b>80.00</b></td>
      <td align="right">84.00</td>
      <td align="right"><b>81.00</b></td>
    </tr>
    <tr>
      <td><b>R1. Strata-AGX</b> (0-LoRA, <code>bmtp=0</code>)</td>
      <td align="right"><i>eq. R2</i></td>
      <td align="right">—</td>
      <td align="right">—</td>
      <td align="right">—</td>
      <td align="right">—</td>
      <td align="right">—</td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td><b>R2. Strata-AGX</b> (0-LoRA, <code>bmtp=1</code>)</td>
      <td align="right">85.70</td>
      <td align="right">90.24</td>
      <td align="right">82.50</td>
      <td align="right"><b>59.57</b></td>
      <td align="right"><b>80.00</b></td>
      <td align="right"><b>88.00</b></td>
      <td align="right">79.00</td>
    </tr>
    <tr>
      <td><b>R3. Strata-AGX Prod</b> (<code>+LoRA :0.5</code>)</td>
      <td align="right"><b>86.58</b></td>
      <td align="right"><b>93.29</b></td>
      <td align="right"><b>95.00</b></td>
      <td align="right">55.32</td>
      <td align="right">73.33</td>
      <td align="right">86.00</td>
      <td align="right"><b>81.00</b></td>
    </tr>
  </tbody>
</table>

- **Pure engine (`R2`, 0-LoRA) preserves math and leads tool-calling:** `R2` ties `R0` on **`AIME 2025`** (`24/30 = 80.00%`, `0.00 pp`, McNemar `p = 1.0`), leads **`BFCL-v4`** (`59.57%` vs. `55.32%`), and matches `R1` bit-for-bit (`KL = 0.000000`, `78/78` &amp; `6/6` greedy32).
- **Optional `Pi-Agent-LoRA v5.0` (`:0.5`, `R3`) trades math for code:** Adds **`+12.50 pp`** on `LiveCodeBench` (`95.00%` vs. `R2`) and **`+3.05 pp`** on Docker-sandboxed `HumanEval+` (`93.29%`) for an **`86.58%`** macro, while trading `-2/30` olympiad math items (`22/30 = 73.33%`, exact same `idx=6, 11` on both rigs) — omit `--lora` for pure math or multi-turn `BFCL-v4`.

<details>
<summary><b>Artifact SHA-256 provenance &amp; disclosed TTFT tradeoffs</b></summary>

- **5-Row Stack Provenance ([docs/agx/ATTRIBUTION.md](docs/agx/ATTRIBUTION.md)):**
  - Base weights: `ukisai/Swift-Qwen4-35B-A3B` (`Q4_K_S` via IST-DASLab GSQ-RCO, SHA-256 `47b07532...`, Apache-2.0)
  - PLE shard: `Qwen4-35B-A3B-ngram-BF16.gguf` (`7acac59c...`, `--ple-io anon` on `4×4090*`, `ram` on `2×3090`)
  - Vision projector: `mmproj-Qwen4-35B-A3B-BF16.gguf` (`93d26db1...`)
  - Optional LoRA: `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` v5.0 (`c1c600c2...`, scale `0.5`, `+0 MiB` VRAM via static merge; omit `--lora` for `R2`)
  - Multi-GPU P2P: `tinygrad/open-gpu-kernel-modules` `BAR1-P2P` + `gpu_unlock` (`2×–4× RTX 4090*`)
- **Disclosed `aiperf` TTFT regressions ([docs/agx/BENCHMARKS.md](docs/agx/BENCHMARKS.md)):**
  - `4×4090*` `dec_128_512_c24` TTFT p50 rises `230.4 -> 345.8` (`R2`) / `412.2 ms` (`R3`) while aggregate throughput rises `+81.8%`–`+97.1%` and ITL p95 drops `-46.4%`–`-51.1%`.
  - `2×3090` `poisson_05rps` TTFT p50 rises `305.8 -> 671.7` (`0L`) / `764.7 ms` (`+LoRA`), `poisson_10rps` rises `316.9 -> 862.6` (`0L`) / `715.8 ms` (`+LoRA`), and `vis_1080p_c4` `+LoRA` rises `2.96 -> 6.07 s` (`-35.0%` tok/s vs. `0L`).

</details>

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig4">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig4_quality_pareto_and_honesty_dark.png">
    <img src="docs/assets/fig4_quality_pareto_and_honesty_light.png" alt="Plate 4 — 4-Row Official aiperf and evalscope Factorized Ablation and 12-Benchmark Paired Deltas">
  </picture>
</a>

<sub>Plate 4 — 4-row factorized <code>NVIDIA aiperf</code> + <code>evalscope[bfcl,sandbox]</code> ablation (<code>4×4090*</code>) and 12-benchmark paired deltas. 🔍 <a href="https://mahdi-aq.github.io/Strata-AGX/#fig4"><b>1-Click Full-Screen Zoom</b></a> · Raw 2400px PNG: <a href="docs/assets/fig4_quality_pareto_and_honesty_dark.png">Dark</a> / <a href="docs/assets/fig4_quality_pareto_and_honesty_light.png">Light</a> · Breakdown: <a href="docs/agx/QUALITY-LIFT.md">QUALITY-LIFT.md</a></sub>

---

<a id="dual-rig-results"></a>

## 2. Verified Dual-Rig Headlines (`4× RTX 4090*` &amp; `2× RTX 3090`)

### 2A. Paired `NVIDIA aiperf` Workloads (`4×4090*` &amp; `2×3090`)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Rig</th>
      <th rowspan="2" align="left">Workload</th>
      <th colspan="2" align="center">Upstream <code>v0.2.42</code></th>
      <th colspan="2" align="center">AGX 0-LoRA</th>
      <th colspan="2" align="center">AGX +LoRA 0.5</th>
      <th rowspan="2" align="right">Prod Gain</th>
    </tr>
    <tr>
      <th align="right">Rate</th>
      <th align="right">Lat (ms)</th>
      <th align="right">Rate</th>
      <th align="right">Lat (ms)</th>
      <th align="right">Rate</th>
      <th align="right">Lat (ms)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><code>4×4090*</code></b></td>
      <td><code>128→512 c=24</code> (tok/s, ITL p95)</td>
      <td align="right">1,300.9</td>
      <td align="right">18.14</td>
      <td align="right">2,365.4</td>
      <td align="right">9.72</td>
      <td align="right"><b>2,402.1</b></td>
      <td align="right"><b>9.55</b></td>
      <td align="right"><b>+84.6%</b></td>
    </tr>
    <tr>
      <td><b><code>4×4090*</code></b></td>
      <td><code>2K→256 c=24</code> (tok/s, TTFT p50)</td>
      <td align="right">647.8</td>
      <td align="right">2,257</td>
      <td align="right">1,043.9</td>
      <td align="right"><b>1,262</b></td>
      <td align="right"><b>1,057.9</b></td>
      <td align="right">1,270</td>
      <td align="right"><b>+63.3%</b></td>
    </tr>
    <tr>
      <td><b><code>4×4090*</code></b></td>
      <td><code>Poisson 2.0/s</code> (tok/s/u, ITL p95)</td>
      <td align="right">92.6</td>
      <td align="right">13.95</td>
      <td align="right"><b>210.5</b></td>
      <td align="right"><b>6.36</b></td>
      <td align="right">208.9</td>
      <td align="right">6.50</td>
      <td align="right"><b>2.25×</b></td>
    </tr>
    <tr>
      <td><b><code>4×4090*</code></b></td>
      <td><code>1080p Vision c=1</code> (tok/s, TTFT p50)</td>
      <td align="right">102.1</td>
      <td align="right">827.8</td>
      <td align="right">156.0</td>
      <td align="right"><b>368.8</b></td>
      <td align="right"><b>160.1</b></td>
      <td align="right">375.6</td>
      <td align="right"><b>2.20× TTFT</b></td>
    </tr>
    <tr>
      <td><b><code>4×4090*</code></b></td>
      <td><code>1080p Vision c=4</code> (tok/s, TTFT p50)</td>
      <td align="right">183.1</td>
      <td align="right">1,202.4</td>
      <td align="right"><b>306.7</b></td>
      <td align="right"><b>748.9</b></td>
      <td align="right">278.8</td>
      <td align="right">963.3</td>
      <td align="right"><b>+52.2%</b></td>
    </tr>
    <tr>
      <td><b><code>2×3090</code></b></td>
      <td><code>128→512 c=12</code> (tok/s, ITL p95)</td>
      <td align="right">584.5</td>
      <td align="right">19.49</td>
      <td align="right">766.0</td>
      <td align="right"><b>14.89</b></td>
      <td align="right"><b>771.7</b></td>
      <td align="right">15.53</td>
      <td align="right"><b>+32.0%</b></td>
    </tr>
    <tr>
      <td><b><code>2×3090</code></b></td>
      <td><code>2K→256 c=12</code> (tok/s, TTFT p50)</td>
      <td align="right">317.3</td>
      <td align="right">3,243</td>
      <td align="right"><b>376.8</b></td>
      <td align="right">1,976</td>
      <td align="right">373.8</td>
      <td align="right"><b>1,697</b></td>
      <td align="right"><b>+17.8%</b></td>
    </tr>
    <tr>
      <td><b><code>2×3090</code></b></td>
      <td><code>Poisson 1.0/s</code> (tok/s/u, ITL p50)</td>
      <td align="right">83.3</td>
      <td align="right">13.14</td>
      <td align="right">137.9</td>
      <td align="right"><b>7.30</b></td>
      <td align="right"><b>139.8</b></td>
      <td align="right">7.40</td>
      <td align="right"><b>1.68×</b></td>
    </tr>
    <tr>
      <td><b><code>2×3090</code></b></td>
      <td><code>1080p Vision c=1</code> (tok/s, TTFT p50)</td>
      <td align="right">—<sup>†</sup></td>
      <td align="right">—<sup>†</sup></td>
      <td align="right"><b>79.5</b></td>
      <td align="right"><b>847.1</b></td>
      <td align="right">66.3</td>
      <td align="right">1,154.5</td>
      <td align="right">AGX-only<sup>†</sup></td>
    </tr>
  </tbody>
</table>

<sub><sup>†</sup>Vanilla <code>2×3090</code> lacked <code>strata-vision</code> (so <code>1080p</code> and vision evals ran on AGX arms only) and timed out on <code>evalscope bfcl_v4</code> (<code>APITimeoutError</code> @ <code>1,690.5 s</code>; 8 common benchmarks: Vanilla <code>89.72%</code> vs. AGX <code>88.97%</code>/<code>89.01%</code>, 12-bench macro: AGX <code>0L 86.44%</code> / <code>+LoRA 86.16%</code>).</sub>

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig1">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig1_ada_serving_scaling_dark.png">
    <img src="docs/assets/fig1_ada_serving_scaling_light.png" alt="Plate 1 — 4x RTX 4090 Official NVIDIA aiperf Multi-User Decode Scaling">
  </picture>
</a>

<sub>Plate 1 — <code>4× RTX 4090*</code> multi-user decode scaling (<code>NVIDIA aiperf 0.14.0</code>). 🔍 <a href="https://mahdi-aq.github.io/Strata-AGX/#fig1"><b>1-Click Full-Screen Zoom</b></a> · Raw 2400px PNG: <a href="docs/assets/fig1_ada_serving_scaling_dark.png">Dark</a> / <a href="docs/assets/fig1_ada_serving_scaling_light.png">Light</a></sub>

<a id="numerical-parity"></a>

### 2B. Numerical Parity (`KL` Physics), Resilience &amp; Agentic Gates

> 1. **Lossless internal batching (`KL = 0.000000`):** `batch_mtp=1 vs 0` and all-slot `>2K` M-RoPE vs. `c=1` are bit-identical (`78/78` &amp; `72/72` on `4×4090*`; `42/42` &amp; `36/36` on `2×3090`, `6/6` greedy32).
> 2. **Cross-engine BF16/IMMA FMA re-association vs. `64056e7d7`:** `mean KL = 0.60` / `p50 = 0.31` on `4×4090*` (`57/78` top-1) and `mean KL = 0.31` on `2×3090` (`38/42` top-1); the `4.71` max outlier is 1 single `3,865`-token bimodal boundary (`T4096_ops_s11`) tipping `</think>` (`91.0%`) vs. `"6"` (`92.3%`), flipping the *exact opposite* way on sibling `T4096_ops_s14`; greedy math differs only in whitespace (`"37*43"` vs. `"37 * 43"`).
> 3. **Downstream 12-suite equivalence:** Official `evalscope` macro confirms parity (`85.70%` 0-LoRA / `86.58%` `+LoRA` vs. `86.01%` Vanilla, with `R2 = R0` on `AIME 2025` at `24/30`).

| Gate | Rig | Result | Key Detail |
| --- | --- | --- | --- |
| **`batch_mtp` (`1 vs 0`)** | `4×4090*` / `2×3090` | **`KL = 0.000000`** | `78/78` (`6/6` g32) · `42/42` (`6/6` g32) |
| **All-slot `>2K` M-RoPE** | `4×4090*` / `2×3090` | **`KL = 0.000000`** | `72/72` (`24` slots) · `36/36` (`12` slots) |
| **0-LoRA vs. `64056e7d7`** | `4×4090*` / `2×3090` | `mean 0.60 / 0.31` | `4×4090*` `p50 0.31` (`57/78`, `max 4.71`) · `2×3090` (`38/42`, `max 1.49`) |
| **`Chaos 110`** | `4×4090*` | **`PASS (110/110)`** | `92.56 s`, `0` stalls `> 2 s`, `max_gap = 858.4 ms`, `0` bleed |
| **`150K` L2 Host-RAM** | `4×4090*` | **`110.16 ms`** | `99.98%` hit, `28.38×` vs. cold (`from SSD = 0`<sup>‡</sup>) |
| **`Terminal-Bench 2.0`** | `4×4090*` (`n=30`) | **`20/30` (`66.67%`)** | `20/29` (`68.97%` scored), `95.94%` KV hit (`641` ep., `8` TO) |
| **`AIME 2026`** | `4×4090*` (`n=30`) | **`29/30` (`96.7%`)** | `1× 25/30` → `maj@3 26/30` → 3-peer `29/30` (`p = 0.125`) |

<sub><sup>‡</sup>L3 NVMe <code>O_DIRECT</code> spill was blocked by the active TBW governor (<code>force_ram_only</code>); <code>150K</code> resume restored 100% from L2 Host-RAM (<code>from SSD = 0</code>, zero SSD claims). <code>STRATA_Q4_OPT=1</code> + 5 <code>env.cpp</code> flags default ON, so upstream baselines always run a separate clean <code>64056e7d7</code> checkout. Full matrix: <a href="docs/agx/BENCHMARKS.md">BENCHMARKS.md</a> · <a href="docs/agx/HARDWARE-AND-REPRODUCIBILITY.md">HARDWARE-AND-REPRODUCIBILITY.md</a>.</sub>

<a id="showcase-gallery"></a>

### 2C. Deep-Dive 8-Plate Monograph (`2×2` Aspect-Matched Bento Grid)

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://mahdi-aq.github.io/Strata-AGX/#fig2">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig2_multi_agent_stability_and_latency_dark.png">
          <img src="docs/assets/fig2_multi_agent_stability_and_latency_light.png" alt="Plate 2 — Multi-Agent Stability, 150K L2 Host-RAM Resume, and Agentic TTFT">
        </picture>
      </a><br>
      <sub><b>Plate 2</b> — Multi-agent stability &amp; 150K L2 Host-RAM resume · 🔍 <a href="https://mahdi-aq.github.io/Strata-AGX/#fig2">Zoom</a> · <a href="docs/assets/fig2_multi_agent_stability_and_latency_dark.png">Dark</a> / <a href="docs/assets/fig2_multi_agent_stability_and_latency_light.png">Light</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://mahdi-aq.github.io/Strata-AGX/#fig5">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig5_reasoning_failure_tax_and_energy_dark.png">
          <img src="docs/assets/fig5_reasoning_failure_tax_and_energy_light.png" alt="Plate 5 — Live NVML Energy Efficiency across 4x4090 and 2x3090">
        </picture>
      </a><br>
      <sub><b>Plate 5</b> — Live <code>pynvml</code> energy (<code>tok/J</code> &amp; <code>kJ/solve</code>) · 🔍 <a href="https://mahdi-aq.github.io/Strata-AGX/#fig5">Zoom</a> · <a href="docs/assets/fig5_reasoning_failure_tax_and_energy_dark.png">Dark</a> / <a href="docs/assets/fig5_reasoning_failure_tax_and_energy_light.png">Light</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://mahdi-aq.github.io/Strata-AGX/#fig3">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig3_ampere_workstation_dark.png">
          <img src="docs/assets/fig3_ampere_workstation_light.png" alt="Plate 3 — 2x RTX 3090 Official aiperf and evalscope Ampere Workstation Benchmarks">
        </picture>
      </a><br>
      <sub><b>Plate 3</b> — <code>2× RTX 3090</code> workstation &amp; paired parity · 🔍 <a href="https://mahdi-aq.github.io/Strata-AGX/#fig3">Zoom</a> · <a href="docs/assets/fig3_ampere_workstation_dark.png">Dark</a> / <a href="docs/assets/fig3_ampere_workstation_light.png">Light</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://mahdi-aq.github.io/Strata-AGX/#fig6">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig6_terminal_bench_trajectories_dark.png">
          <img src="docs/assets/fig6_terminal_bench_trajectories_light.png" alt="Plate 6 — Terminal-Bench 2.0 Harbor Agent Trajectories">
        </picture>
      </a><br>
      <sub><b>Plate 6</b> — <code>Terminal-Bench 2.0</code> trajectories (<code>n=30</code>) · 🔍 <a href="https://mahdi-aq.github.io/Strata-AGX/#fig6">Zoom</a> · <a href="docs/assets/fig6_terminal_bench_trajectories_dark.png">Dark</a> / <a href="docs/assets/fig6_terminal_bench_trajectories_light.png">Light</a></sub>
    </td>
  </tr>
</table>

---

<a id="consumer-gpu-scaling"></a>

## 3. Consumer GPU Scaling (`1×` to `4×` `RTX 3090` &amp; `RTX 4090`)

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig10">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig10_community_gpu_scaling_dark.png">
    <img src="docs/assets/fig10_community_gpu_scaling_light.png" alt="Plate 10 — Consumer GPU Scaling 1x to 4x RTX 3090 and RTX 4090 in Uniform HTTP Wall tok/s">
  </picture>
</a>

<sub>Plate 10 — Uniform <b>HTTP wall <code>tok/s</code></b> across <code>1×3090..4×4090*</code> (<code>Q4_K_S</code> + RAM-locked <code>BF16</code> PLE, <code>0%</code>-cache cold prefill &amp; decode ladders). Source: <a href="docs/results/2026-12-30/community_scaling_summary.json"><code>community_scaling_summary.json</code></a> · 🔍 <a href="https://mahdi-aq.github.io/Strata-AGX/#fig10"><b>1-Click Full-Screen Zoom</b></a> · Raw 2400px PNG: <a href="docs/assets/fig10_community_gpu_scaling_dark.png">Dark</a> / <a href="docs/assets/fig10_community_gpu_scaling_light.png">Light</a> · <a href="https://mahdi-aq.github.io/Strata-AGX/explorer/">Interactive Explorer ↗</a></sub>

---

<a id="architecture"></a>

## 4. Sidecar Architecture &amp; Active Kernels

Core AGX code lives in explicit `agx/` sidecars (`engine/src/agx/`, `engine/include/strata/agx/`, `terminal/serve/agx/`, `tools/agx/`), with `0` new CUDA entry-point kernels outside `agx/` and upstream diffs hunk-capped by `tools/agx/check_agx_hooks.py`. `tools/check_cuda_spills.py` enforces **`0 B` stack / `0 B` local** across all 3 static archives (`sm_86;sm_89`). Start code review at the **24-file Active Kernels Guide** in [docs/agx/ARCHITECTURE.md](docs/agx/ARCHITECTURE.md).

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig8">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig8_engine_pipeline_architecture_dark.png">
    <img src="docs/assets/fig8_engine_pipeline_architecture_light.png" alt="Plate 8 — Strata-AGX Multi-GPU Engine Pipeline Architecture">
  </picture>
</a>

<sub>Plate 8 — Dual-silicon pipeline: Ada <code>W8A8 INT8 TC</code> (text) / <code>FP8</code> (ViT), <code>GROUP_DIST_MTP=3</code> / <code>PIPED_MTP=2</code>, RAM-locked <code>BF16</code> PLE (<code>--ple-io anon</code> / <code>ram</code>), and <code>150K</code> L2 Host-RAM resume (<code>110.2 ms</code>, <code>99.98%</code> hit, <code>from SSD = 0</code>). 🔍 <a href="https://mahdi-aq.github.io/Strata-AGX/#fig8"><b>1-Click Full-Screen Zoom</b></a> · Raw 2400px PNG: <a href="docs/assets/fig8_engine_pipeline_architecture_dark.png">Dark</a> / <a href="docs/assets/fig8_engine_pipeline_architecture_light.png">Light</a></sub>

---

<a id="quickstart"></a>

## 5. Quickstart &amp; Official OSS Reproduction (`aiperf` + `evalscope`)

> **Required build flag (`-DSTRATA_WINDOW_MAX_T=32`):** Always pass `-DSTRATA_WINDOW_MAX_T=32` on Ada (`sm_89`) and Ampere (`sm_86`). Upstream CMake `auto` defaults non-Blackwell CUDA builds to `8` rows, which silently disables `STRATA_PIPED_MTP` at high concurrency (`c >= 12`).

```bash
# 1. Build text engine (sm_86 + sm_89, q4_lite, REQUIRED -DSTRATA_WINDOW_MAX_T=32 for piped MTP)
cmake -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89" -DCMAKE_CXX_COMPILER=g++-13 \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=32 && cmake --build build-q4lite -j

# 2. Build strata-vision separately (required for --vision) & prepare pack-trunk40/ (see OPERATOR-GUIDE.md)
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89;86" -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j

# 3. Launch 4x4090 or 2x3090 reference config (always pass --engine strata --port 8080)
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py \
  --engine strata --port 8080 --config configs/qwen4-35b-a3b-q4ks-4x4090.json

# 4. Reproduce official serving & quality benchmarks (NVIDIA aiperf==0.14.0 + evalscope[bfcl,sandbox])
export STRATA_URL="http://127.0.0.1:8080" API_KEY="local" MODEL_ID="Swift-Qwen4-35B-A3B-Q4_K_S"
aiperf profile --endpoint-type chat --streaming --url "$STRATA_URL" --model "$MODEL_ID" --api-key "$API_KEY" \
  --extra-inputs ignore_eos:true --gpu-telemetry pynvml --random-seed 42 --concurrency 24 --request-count 48 \
  --synthetic-input-tokens-mean 128 --synthetic-input-tokens-stddev 0 --output-tokens-mean 512 --output-tokens-stddev 0

evalscope eval --model "$MODEL_ID" --api-url "$STRATA_URL/v1" --api-key "$API_KEY" --eval-type openai_api \
  --datasets bfcl_v4 --dataset-args '{"bfcl_v4":{"subset_list":["live_multiple","live_parallel","live_irrelevance","multi_turn_base","multi_turn_miss_func","multi_turn_miss_param"],"extra_params":{"is_fc_model":true,"underscore_to_dot":true},"filters":{"remove_until":"</think>"}}}' \
  --generation-config '{"temperature":0.0,"max_tokens":4096,"timeout":300}' --seed 42 --eval-batch-size 8 --limit 25
```

### Documentation Index (`17` Showcase PNGs in `docs/assets/`)

- **Live Web Views:** [Full-Screen 8-Plate Gallery (Live)](https://mahdi-aq.github.io/Strata-AGX/) · [Interactive Explorer (Live)](https://mahdi-aq.github.io/Strata-AGX/explorer/) · [Static Explorer (Local)](docs/explorer/index.html)
- **Benchmarks &amp; Dual-Rig Plates (`fig1, fig2, fig3, fig5, fig6, fig10`):** [BENCHMARKS.md](docs/agx/BENCHMARKS.md) · [AMPERE-DUAL-3090.md](docs/agx/AMPERE-DUAL-3090.md) · [ARCHIVAL-3BIT-STUDY-2026-12.md](docs/agx/archive/ARCHIVAL-3BIT-STUDY-2026-12.md)
- **Quality Parity &amp; Factorized Ablation (`fig4`):** [QUALITY-LIFT.md](docs/agx/QUALITY-LIFT.md)
- **Active Kernels Guide &amp; Naming Migration (`fig8`):** [ARCHITECTURE.md](docs/agx/ARCHITECTURE.md) · [NAMING-MIGRATION.md](docs/agx/NAMING-MIGRATION.md)
- **Hardware, Provenance &amp; Operator Guide:** [HARDWARE-AND-REPRODUCIBILITY.md](docs/agx/HARDWARE-AND-REPRODUCIBILITY.md) · [OPERATOR-GUIDE.md](docs/agx/OPERATOR-GUIDE.md)
- **Releases &amp; Negative Results (`51` Total):** [RELEASE-NOTES-v0.2.44-agx.md](docs/agx/RELEASE-NOTES-v0.2.44-agx.md) · [RELEASE-NOTES-v0.2.43-agx.md](docs/agx/RELEASE-NOTES-v0.2.43-agx.md) · [CHANGELOG.md](CHANGELOG.md) · [NEGATIVE-RESULTS.md](docs/agx/NEGATIVE-RESULTS.md)
- **Recipes, Engineering &amp; Attribution:** [COMMUNITY-RECIPES.md](docs/agx/COMMUNITY-RECIPES.md) · [AGENTIC-ENGINEERING.md](docs/agx/AGENTIC-ENGINEERING.md) · [ATTRIBUTION.md](docs/agx/ATTRIBUTION.md) · [SUPPORTERS.md](SUPPORTERS.md) · [LICENSE](LICENSE)
