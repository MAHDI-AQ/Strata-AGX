# Strata-AGX on Dual NVIDIA RTX 3090 (`48 GiB`, Ampere `sm_86`)

Dedicated guide and official **`NVIDIA aiperf==0.14.0` + `evalscope[bfcl,sandbox]`** benchmark reference for serving `ukisai/Swift-Qwen4-35B-A3B` (`Q4_K_S` + RAM-locked `BF16` PLE) on consumer `2× RTX 3090` (`sm_86`, `48 GiB` total VRAM) under Windows + WSL2 (`WDDM`) with desktop display headroom on GPU 0 and strict `285 W`/GPU PSU caps.

> **Archival 3-Bit Study Moved:** Earlier `2026-12-21` / `2026-12-22` `3-bit` (`IQ3_XXS` / `Q3_K_XXS`, `300 W`/GPU) tables are archived cleanly in [archive/ARCHIVAL-3BIT-STUDY-2026-12.md](archive/ARCHIVAL-3BIT-STUDY-2026-12.md).

---

## 1. Hardware, Config & Ampere Kernel Profile (`v0.2.42-agx` `Q4_K_S`)

| Component | Production Specification (`2× RTX 3090`) |
| --- | --- |
| **GPUs & Power Cap** | `2× RTX 3090` (`24 GiB` GDDR6X each, `sm_86`, `6 MiB` L2/GPU, `10,001 MHz` P2 mem), **`285 W`/GPU** (`570 W` on `1000 W` PSU) |
| **OS & Host RAM** | Windows + WSL2 (`WDDM`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`), `>= 64 GiB` RAM min (`96 GiB+` recommended for `BF16` PLE + `2 MiB` THP) |
| **Stack Provenance** | `ukisai/Swift-Qwen4-35B-A3B` (`Q4_K_S`) + RAM-locked `BF16` PLE (`--ple-io ram`) + `mmproj` `BF16`; SHA-256s in [ATTRIBUTION.md](ATTRIBUTION.md) |

### Starter vs. Benchmarked Config

| Parameter | Starter (`configs/qwen4-35b-a3b-q4ks-2x3090.json`) | Benchmarked `2026-12-30` (`agx_2x3090_daily_prod.json`) |
| --- | --- | --- |
| **Layer Split** | `--layer-split 20 --split-device 1` | `--layer-split 21 --split-device 1` |
| **VRAM Reserve (MiB)** | `2500` (GPU 0) / `250` (GPU 1) | `900` (GPU 0) / `900` (GPU 1) |
| **Context / Resident KV** | `262144` / `262144` (`12 × 262K`) | `262144` / `163840` (`160K` resident) |
| **Optional LoRA** | Omit `--lora` (0-LoRA default) | `Pi-Agent-LoRA` v5.0 (`:0.5`, `+0 MiB` static merge) |

### Ampere (`sm_86`) Kernel Flag Profile

| Category | Enabled Flags | Disabled (`=0`) |
| --- | --- | --- |
| **Quant & Dense** | `STRATA_RTX30_Q4=1`, `STRATA_RTX30_Q4_PF_DENSE_MODE=i8`, `STRATA_SELECT_F16=1` | `STRATA_Q8_PACKED=0`, `STRATA_PF_DM16=0` |
| **MoE & Attention** | `STRATA_MOE_W64_TC=10`, `STRATA_SM86_W64_EXACT_4CTA=2`, `STRATA_MOE_W64_TRIPLE_PIPE=1` | `STRATA_MOE_DEC_MLP_V2=0` |
| **LM Head & Graph** | `STRATA_VHEAD_BITPLANE=1` (`+277.6 MiB`), `STRATA_BATCH_FIXED_GRAPH=1`, `STRATA_BGEN_INPLACE_STREAMED=1` | `STRATA_GROUP_DIST_MTP=0`† |
| **Prefill & Memory** | `STRATA_PF_ASYNC_CKPT=2` (WSL2 sync fix), `STRATA_DEC_HANDOFF_FP32_FUSED=1`, `-DSTRATA_WINDOW_MAX_T=32` | `STRATA_L2_HOT_ARENA=0`, `STRATA_DEC_HANDOFF_BF16=0`‡ |

<sub>†<code>STRATA_GROUP_DIST_MTP=1</code> was set in archived <code>agx_2x3090_daily_prod.json</code> (which also carried upstream fault-injection <code>STRATA_TEST_PAGEABLE=1</code>, removed from starter config). ‡Historical <code>IQ3_XXS</code> presets in <code>configs/agx-profiles.json</code> keep <code>STRATA_DEC_HANDOFF_BF16=1</code>; keep <code>STRATA_VHEAD_BITPLANE=0</code> on <code>1×3090</code> or tight-VRAM display profiles.</sub>

---

## 2. Official `NVIDIA aiperf==0.14.0` Serving Benchmarks (`2× RTX 3090`)

Sources: [`official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) (`--streaming`, `ignore_eos:true`, `seed=42`) & [`dual_rig_showcase_summary.json`](../results/2026-12-30/dual_rig_showcase_summary.json) (strict `0%`-cache cold prefill + live NVML `tok/J`).

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig3">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig3_ampere_workstation_dark.png">
  <img src="../assets/fig3_ampere_workstation_light.png" alt="2x RTX 3090 Official aiperf and evalscope Ampere Workstation Benchmarks">
</picture>
</a>
<sub>🔍 Full-Screen Zoom · Raw 2400px PNG: <a href="../assets/fig3_ampere_workstation_dark.png">Dark</a> / <a href="../assets/fig3_ampere_workstation_light.png">Light</a></sub>

### 2A. Prefill (`aiperf` Sequential + Strict `0%`-Cache Cold Stress)

Units: prefill throughput in `tok/s`, `TTFT p50` in `ms`, cache hit in `%`, energy efficiency in `tok/J` (NVML on cold ladders).

<table>
<thead>
<tr>
<th rowspan="2">Workload</th>
<th colspan="2">Cache Hit (%)</th>
<th colspan="3">Prefill (tok/s)</th>
<th rowspan="2">+LoRA vs. Van</th>
<th colspan="3">TTFT p50 (ms)</th>
<th colspan="2">NVML tok/J</th>
</tr>
<tr>
<th>Van</th><th>AGX</th>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Van 0L</th><th>AGX +LoRA</th>
</tr>
</thead>
<tbody>
<tr><td><code>aiperf</code> <code>pf_8k</code></td><td>0.00</td><td>0.00</td><td>4,537</td><td>5,231</td><td><b>5,466</b></td><td>+20.5%</td><td>1,890</td><td>1,755</td><td><b>1,646</b></td><td> - ‡</td><td> - ‡</td></tr>
<tr><td><code>aiperf</code> <code>pf_32k</code></td><td>0.00</td><td>0.00</td><td>6,232</td><td><b>8,164</b></td><td>8,124</td><td>+30.4%</td><td>5,268</td><td><b>4,016</b></td><td>4,035</td><td> - ‡</td><td> - ‡</td></tr>
<tr><td><code>aiperf</code> <code>pf_64k</code>†</td><td>24.99</td><td>41.00</td><td>9,612</td><td>13,776</td><td>13,949</td><td>+45.1%</td><td>7,049</td><td>4,759</td><td>4,699</td><td> - ‡</td><td> - ‡</td></tr>
<tr><td><code>cold_64k</code></td><td>0.00</td><td>0.00</td><td>7,858</td><td> - §</td><td><b>10,341</b></td><td>1.32×</td><td>8,291</td><td> - §</td><td><b>6,320</b></td><td>17.88</td><td><b>23.55</b></td></tr>
<tr><td><code>cold_128k</code></td><td>0.00</td><td>0.00</td><td>8,005</td><td> - §</td><td><b>11,551</b></td><td>1.44×</td><td>16,268</td><td> - §</td><td><b>11,289</b></td><td>16.84</td><td><b>24.01</b></td></tr>
</tbody>
</table>

<sub>†<code>aiperf pf_64k</code> reused sequential prefixes unevenly (<code>41.00%</code> AGX vs. <code>24.99%</code> Vanilla); rely on <code>pf_32k</code> and <code>cold_64k</code>/<code>cold_128k</code> for strict cold comparisons. ‡<code>aiperf</code> on <code>2×3090</code> did not poll <code>pynvml</code>. §Cold ladder ran paired Vanilla vs. AGX <code>+LoRA</code> only.</sub>

### 2B. Multi-User Decode, Open-Loop Poisson & `1080p` Vision

**Fixed-Concurrency Decode (`128→512` & `2K→256`, throughput in `tok/s`, latencies in `ms`):**

<table>
<thead>
<tr>
<th rowspan="2">Workload</th>
<th colspan="3">Output (tok/s)</th>
<th rowspan="2">+LoRA vs. Van</th>
<th colspan="3">TTFT p50 (ms)</th>
<th colspan="3">ITL p95 (ms)</th>
</tr>
<tr>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
</tr>
</thead>
<tbody>
<tr><td><code>dec_128_512</code> <code>c=1</code></td><td><b>212.4</b></td><td>186.1</td><td>192.5</td><td>-9.4%</td><td>147.9</td><td>132.2</td><td><b>129.2</b></td><td><b>4.47</b></td><td>5.37</td><td>5.03</td></tr>
<tr><td><code>dec_128_512</code> <code>c=4</code></td><td>359.6</td><td>476.7</td><td><b>510.4</b></td><td>+42.0%</td><td>612.8</td><td>495.1</td><td><b>441.2</b></td><td>10.40</td><td>7.83</td><td><b>7.39</b></td></tr>
<tr><td><code>dec_128_512</code> <code>c=8</code></td><td>531.9</td><td><b>684.1</b></td><td>657.0</td><td>+23.5%</td><td>869.8</td><td><b>581.8</b></td><td>745.7</td><td>14.31</td><td><b>11.69</b></td><td>11.80</td></tr>
<tr><td><code>dec_128_512</code> <code>c=12</code></td><td>584.5</td><td>766.0</td><td><b>771.7</b></td><td>+32.0%</td><td>1,324.8</td><td><b>679.5</b></td><td>696.9</td><td>19.49</td><td><b>14.89</b></td><td>15.53</td></tr>
<tr><td><code>dec_2k256</code> <code>c=1</code></td><td><b>145.9</b></td><td>137.9</td><td>137.3</td><td>-5.9%</td><td>469.5</td><td><b>417.1</b></td><td>427.1</td><td><b>4.59</b></td><td>4.98</td><td>5.08</td></tr>
<tr><td><code>dec_2k256</code> <code>c=4</code></td><td>229.0</td><td>282.1</td><td><b>284.7</b></td><td>+24.3%</td><td><b>1,397.7</b></td><td>1,748.5</td><td>1,754.8</td><td>14.84</td><td>10.51</td><td><b>10.04</b></td></tr>
<tr><td><code>dec_2k256</code> <code>c=8</code></td><td>290.4</td><td>335.5</td><td><b>336.7</b></td><td>+15.9%</td><td>2,406.9</td><td>2,543.1</td><td><b>2,384.6</b></td><td>24.62</td><td>21.90</td><td><b>19.57</b></td></tr>
<tr><td><code>dec_2k256</code> <code>c=12</code></td><td>317.3</td><td><b>376.8</b></td><td>373.8</td><td>+17.8%</td><td>3,243.4</td><td>1,975.6</td><td><b>1,697.2</b></td><td>34.93</td><td><b>28.26</b></td><td>28.31</td></tr>
</tbody>
</table>

**Open-Loop Poisson (`1K→256`, per-user `tok/s/u`, latencies in `ms`):**

<table>
<thead>
<tr>
<th rowspan="2">Arrival Rate (req/s)</th>
<th colspan="3">Per-User Output (tok/s/u)</th>
<th rowspan="2">+LoRA / Van</th>
<th colspan="3">TTFT p50 (ms)</th>
<th colspan="3">ITL p50 (ms)</th>
<th colspan="3">ITL p95 (ms)</th>
</tr>
<tr>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
</tr>
</thead>
<tbody>
<tr><td>0.5</td><td>126.7</td><td>178.0</td><td><b>178.0</b></td><td>1.40×</td><td><b>305.8</b></td><td>671.7</td><td>764.7</td><td>8.97</td><td>5.32</td><td><b>5.21</b></td><td>12.61</td><td>8.58</td><td><b>8.57</b></td></tr>
<tr><td>1.0</td><td>83.3</td><td>137.9</td><td><b>139.8</b></td><td>1.68×</td><td><b>316.9</b></td><td>862.6</td><td>715.8</td><td>13.14</td><td><b>7.30</b></td><td>7.40</td><td>16.24</td><td><b>12.64</b></td><td>12.99</td></tr>
</tbody>
</table>

**Full-HD (`1080p`) Multimodal Vision (`c=1`, `c=4`):**

<table>
<thead>
<tr>
<th rowspan="2">Workload</th>
<th colspan="3">TTFT p50 (ms)</th>
<th colspan="3">Decode (tok/s)</th>
<th colspan="3">ITL p95 (ms)</th>
</tr>
<tr>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Van 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
</tr>
</thead>
<tbody>
<tr><td><code>vis_1080p</code> <code>c=1</code></td><td> - †</td><td><b>847.1</b></td><td>1,154.5</td><td> - †</td><td><b>79.5</b></td><td>66.3</td><td> - †</td><td><b>4.83</b></td><td>5.11</td></tr>
<tr><td><code>vis_1080p</code> <code>c=4</code></td><td> - †</td><td><b>2,962.8</b></td><td>6,070.4</td><td> - †</td><td><b>114.5</b></td><td>74.5</td><td> - †</td><td>12.88</td><td><b>5.20</b></td></tr>
</tbody>
</table>

<sub>†Vanilla <code>2×3090</code> did not ship <code>strata-vision</code>. <b>Disclosed regressions:</b> <code>poisson_05rps</code> / <code>poisson_10rps</code> TTFT p50 rose from <code>305.8</code> / <code>316.9 ms</code> to <code>671.7-862.6 ms</code> under batching, and <code>vis_1080p c=4 +LoRA</code> TTFT p50 rose <code>2,962.8 → 6,070.4 ms</code> (<code>-35.0%</code> throughput vs. <code>0L</code>). Live NVML <code>c=12</code> efficiency: burst <code>2.180</code> vs. <code>1.263 tok/J</code> (<code>+72.6%</code>), sustained <code>1.926</code> vs. <code>1.449 tok/J</code> (<code>+32.9%</code>); <code>0</code> Xids, max core <code>44.0 °C</code>, <code>VRAM Tj: N/A</code> under WSL2 (monitor via Windows NVAPI).</sub>

---

## 3. Official `evalscope[bfcl,sandbox]` & KL Parity (`2× RTX 3090`)

- **KL parity:** Internal `batch_mtp=1 vs 0` (`42/42`, `6/6` greedy32) and all-slot `>2K` M-RoPE (`36/36` across `12` slots) are bit-exact **`KL = 0.000000`**. Against clean upstream `v0.2.42` (`64056e7d7`), 0-LoRA AGX records `38/42` top-1 (`mean KL = 0.3134`, `max KL = 1.4891`, `4/6` greedy32).
- **`AIME 2025` note:** Pure 0-LoRA AGX scores `24/30` (`80.00%`) vs. Vanilla `25/30` (`83.33%`). The `-2/30` drop to `22/30` (`73.33%`) occurs on `idx=6, 11` (identical items on `4×4090*`) strictly from optional `Pi-Agent-LoRA :0.5`.

Metrics (`%`): `accuracy` except `ifeval` (`prompt_level_strict`), `docvqa` (`ANLS`), and `openai_mrcr` (`mrcr_score`).

<table>
<thead>
<tr>
<th>Benchmark</th>
<th>n</th>
<th>Vanilla 0L (%)</th>
<th>AGX 0L (%)</th>
<th>AGX +LoRA (%)</th>
</tr>
</thead>
<tbody>
<tr><td><code>aime25</code></td><td>30</td><td><b>83.33</b></td><td>80.00</td><td>73.33</td></tr>
<tr><td><code>math_500</code></td><td>60</td><td>98.33</td><td>98.33</td><td>98.33</td></tr>
<tr><td><code>gpqa_diamond</code></td><td>50</td><td>88.00</td><td>88.00</td><td><b>92.00</b></td></tr>
<tr><td><code>mmlu_pro</code></td><td>98</td><td><b>85.71</b></td><td>82.65</td><td>84.69</td></tr>
<tr><td><code>ifeval</code></td><td>99</td><td>77.78</td><td><b>83.84</b></td><td>79.80</td></tr>
<tr><td><code>openai_mrcr</code></td><td>16</td><td>100.00</td><td>100.00</td><td>100.00</td></tr>
<tr><td><code>humaneval_plus</code></td><td>164</td><td><b>92.07</b></td><td>91.46</td><td>91.46</td></tr>
<tr><td><code>live_code_bench</code></td><td>40</td><td>92.50</td><td>87.50</td><td>92.50</td></tr>
<tr><td><code>bfcl_v4</code></td><td>141</td><td> - †</td><td><b>55.32</b></td><td>54.61</td></tr>
<tr><td><code>ocr_bench</code></td><td>100</td><td> - ‡</td><td><b>81.00</b></td><td>80.00</td></tr>
<tr><td><code>docvqa</code></td><td>50</td><td> - ‡</td><td>97.21</td><td>97.21</td></tr>
<tr><td><code>real_world_qa</code></td><td>50</td><td> - ‡</td><td><b>92.00</b></td><td>90.00</td></tr>
<tr><td><b>8-Common Macro</b></td><td> - </td><td><b>89.72</b></td><td>88.97</td><td>89.01</td></tr>
<tr><td><b>12-Bench Macro</b></td><td> - </td><td> - †</td><td><b>86.44</b></td><td>86.16</td></tr>
</tbody>
</table>

<sub>†<code>vanilla_0l/bfcl_v4</code> exited with <code>APITimeoutError</code> after <code>1,690.5 s</code> (<code>rc=1</code>; AGX completed in <code>401.9 s</code> / <code>377.9 s</code>). ‡Vanilla <code>2×3090</code> did not ship <code>strata-vision</code>.</sub>

---

## 4. Build & Launch on `2× RTX 3090`

```sh
# Build sm_86 engine with q4_lite geometry and REQUIRED -DSTRATA_WINDOW_MAX_T=32
cmake -S engine -B build-q4lite-sm86 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86" \
  -DCMAKE_CXX_COMPILER=g++-13 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=32
cmake --build build-q4lite-sm86 -j

# Prepare pack-trunk40 (and optional strata-vision) per docs/agx/OPERATOR-GUIDE.md, then launch:
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py \
  --engine strata --port 8080 --config configs/qwen4-35b-a3b-q4ks-2x3090.json
```
