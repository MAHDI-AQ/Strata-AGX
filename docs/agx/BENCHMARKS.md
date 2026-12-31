# Strata-AGX Benchmark & Qualification Reference (`v0.2.42-agx` `Q4_K_S`)

Paired serving, tail-latency, energy, consumer GPU scaling, and 12-benchmark quality evaluations for **`Strata-AGX v0.2.42-agx`** on **Ada Lovelace (`4× RTX 4090*`, `96 GiB`)** and **Ampere (`2× RTX 3090`, `48 GiB`)** using **`ukisai/Swift-Qwen4-35B-A3B` `Q4_K_S`** + RAM-locked **`BF16` PLE**.

> **Archival 3-Bit (`2026-12-21` / `2026-12-22`) & `Qwen3.8` Note:** Earlier `v0.2.37` `3-bit` (`IQ3_XXS` / `Q3_K_XXS`) and `Qwen3.8-Flash-Next` (`125B`) studies are separated in [archive/ARCHIVAL-3BIT-STUDY-2026-12.md](archive/ARCHIVAL-3BIT-STUDY-2026-12.md) to prevent cross-era metric mixing.

---

## 0. Official OSS Tooling & Methodology Summary

All primary serving, power, and quality metrics come from **`NVIDIA aiperf==0.14.0`** (`--endpoint-type chat --streaming --extra-inputs ignore_eos:true --random-seed 42`), **`evalscope[bfcl,sandbox]`** (`temperature=0.0, seed=42`, `remove_until="</think>"`, Docker sandbox on `humaneval_plus`), and **`harbor`** (`Terminal-Bench 2.0`, `n=30`).
Source JSON: [`docs/results/2026-12-30/official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) (SHA-256 verified in [`SHA256SUMS`](../results/2026-12-30/SHA256SUMS); `0` Xids across all runs).
Identical weights across all arms: **`ukisai/Swift-Qwen4-35B-A3B`** `Q4_K_S` + RAM-locked `BF16` PLE (`--ple-io anon` on `4×4090*`, `ram` on `2×3090`) + `mmproj` `BF16`; optional **`Pi-Agent-LoRA` v5.0** (`:0.5`, `+0 MiB` static merge; omit `--lora` for `R2`).
Full artifact SHA-256 hashes and driver attribution: [ATTRIBUTION.md](ATTRIBUTION.md) & [HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md).

<details>
<summary><b>Protocol, prefix-reuse, MTP &amp; BF16/IMMA KL physics disclosures</b></summary>

- **Prefill prefix reuse (`aiperf` vs. strict `0%`-cache cold stress):** `aiperf` draws synthetic English prose prompts and reuses `--random-seed 42` prefixes sequentially across `pf_8k -> pf_32k -> pf_64k -> pf_131k` (`4×4090*` `cache_read_pct`: `0.0%`, `24.98%`, `49.98%`, `49.99%`, identical across `R0..R3`; `2×3090`: `0.0%` at `8K`/`32K`, `41.00%` AGX vs. `24.99%` Vanilla at `64K`). Under strict `0%`-cache uniform-vocab cold stress (`dual_rig_showcase_summary.json`), both engines scale `~1.6×` slower (`49.2K`-`51.5K` vs. `22.3K`-`23.0K`) with the same `~2.24×` speedup ratio.
- **MTP trade-off (`bmtp=0` vs. `bmtp=1`):** On synthetic random-text `aiperf` prompts (`ignore_eos:true`), `R1` (`bmtp=0`: `2,563.7 tok/s`) edges `R2`/`R3` (`bmtp=1`: `2,365.4` / `2,402.1 tok/s`) at `c=24`, whereas `bmtp=1` gains `+56.7%` over `bmtp=0` at `c=4` (`+79.4%` over Vanilla), cuts `c=24` power `-13.5%` (`+10.7%` `tok/J` to `2.385 tok/J`), and reaches `72.3%` draft acceptance (`2,848.8` e2e / `3,120.8` pure `tok/s`) on real-text multi-agent workloads.
- **KL physics (internal vs. cross-engine):** Internal `batch_mtp=1 vs 0` and all-slot `>2K` M-RoPE parity are bit-exact **`KL = 0.000000`** (`78/78` & `72/72` on `4×4090*`; `42/42` & `36/36` on `2×3090`). Against clean upstream `v0.2.42` (`64056e7d7`), 0-LoRA AGX records `57/78` top-1 (`p50 KL = 0.31`, `mean KL = 0.5969`, `max KL = 4.7095`) on `4×4090*` from opt-in BF16/IMMA rounding - dominated by a single `3.8K`-token `</think>`-vs-`"6"` boundary flip (`T4096_ops_s11`) that flips the opposite way on `T4096_ops_s14` - and `38/42` (`mean KL = 0.3134`, `max KL = 1.4891`) on `2×3090`.
- **L2 Host-RAM vs. L3 NVMe KV restore:** In the `150K` KV resume gate (`110.16 ms`, `99.98%` hit, `28.38×` vs. `3,126.27 ms` cold), 100% of restored tokens came from **L2 Host-RAM** (`from SSD = 0`; L3 NVMe `O_DIRECT` spill was blocked by `global_tbw_governor(): force_ram_only`).
- **`2×3090` Vanilla gaps:** `vanilla_0l/bfcl_v4` exited with `APITimeoutError` after `1,690.5 s` (`rc=1`; AGX finished in `401.9 s` / `377.9 s`), and Vanilla `2×3090` did not ship `strata-vision`.
- **Hardware note:** `*` marks `2×-4× RTX 4090` running `tinygrad` `BAR1-P2P` + `gpu_unlock`.

</details>

---

## 1. 4-Row Factorized Ablation (`4× RTX 4090*`, Official `aiperf` + `evalscope`)

Config: `--batch 24 --batch-groups 4 --ple-io anon --kv q4_0`, `-DSTRATA_WINDOW_MAX_T=32`, `STRATA_Q8_PACKED=0`. Units: prefill throughput in `tok/s`, TTFT and ITL in `ms`, energy efficiency in `tok/J` (`pynvml`), power in `W`, `evalscope` scores in `%`. Source: [`official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json).

<table>
<thead>
<tr>
<th rowspan="2">Arm</th>
<th colspan="2">Prefill (tok/s)</th>
<th colspan="2">Prefill TTFT (ms)</th>
<th colspan="3">Decode 128→512 (tok/s)</th>
<th colspan="3">c=24 Tail &amp; Power</th>
<th colspan="4">evalscope Score (%)</th>
</tr>
<tr>
<th>64K</th><th>131K</th>
<th>64K</th><th>131K</th>
<th>c=4</th><th>c=8</th><th>c=24</th>
<th>ITL p95 (ms)</th><th>tok/J</th><th>W</th>
<th>12-Bench</th><th>BFCL-v4</th><th>LCB</th><th>HE+</th>
</tr>
</thead>
<tbody>
<tr><td><b>R0. Upstream <code>v0.2.42</code></b> (0L)</td><td>32,671</td><td>37,218</td><td>2,008</td><td>3,523</td><td>463.6</td><td>754.0</td><td>1,300.9</td><td>18.14</td><td>1.670</td><td>763</td><td>86.01</td><td>55.32</td><td>87.50</td><td>90.24</td></tr>
<tr><td><b>R1. Strata-AGX</b> (0L, <code>bmtp=0</code>)</td><td>71,288</td><td>80,447</td><td>920</td><td>1,629</td><td>530.8</td><td>994.4</td><td><b>2,563.7</b></td><td><b>8.87</b></td><td>2.155</td><td>1,110</td><td> - †</td><td> - †</td><td> - †</td><td> - †</td></tr>
<tr><td><b>R2. Strata-AGX</b> (0L, <code>bmtp=1</code>)</td><td><b>73,015</b></td><td><b>82,899</b></td><td><b>898</b></td><td><b>1,581</b></td><td><b>831.9</b></td><td><b>1,337.1</b></td><td>2,365.4</td><td>9.72</td><td>2.336</td><td>975</td><td>85.70</td><td><b>59.57</b></td><td>82.50</td><td>90.24</td></tr>
<tr><td><b>R3. Strata-AGX Prod</b> (<code>+LoRA :0.5</code>)</td><td>71,356</td><td>82,130</td><td>919</td><td>1,596</td><td>830.2</td><td>1,271.2</td><td>2,402.1</td><td>9.55</td><td><b>2.385</b></td><td>961</td><td><b>86.58</b></td><td>55.32</td><td><b>95.00</b></td><td><b>93.29</b></td></tr>
</tbody>
</table>

<sub>†<code>R1</code> (<code>bmtp=0</code>) matches <code>R2</code> (<code>bmtp=1</code>) bit-exactly at <code>KL = 0.000000</code> (<code>78/78</code> top-1, <code>6/6</code> greedy32) and shares its <code>evalscope</code> baseline.</sub>

---

## 2. `4× RTX 4090*` (`96 GiB`, Ada `sm_89`) - Official `NVIDIA aiperf` & Silicon Gates

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig1">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig1_ada_serving_scaling_dark.png">
  <img src="../assets/fig1_ada_serving_scaling_light.png" alt="4x RTX 4090 Official NVIDIA aiperf Multi-User Decode Scaling">
</picture>
</a>
<sub>🔍 Full-Screen Zoom · Raw 2400px PNG: <a href="../assets/fig1_ada_serving_scaling_dark.png">Dark</a> / <a href="../assets/fig1_ada_serving_scaling_light.png">Light</a></sub>

### 2A. Prefill Scaling (`aiperf` Sequential + Strict `0%`-Cache Cold Stress)

Prefill throughput (`prefill_throughput_per_user_p50`, `tok/s`) and `TTFT p50` (`ms`) across `R0..R3`. `aiperf` rows share prefixes sequentially across lengths; `cold_64k` / `cold_131k` are strict `0%`-cache uniform-vocab stress measurements from [`dual_rig_showcase_summary.json`](../results/2026-12-30/dual_rig_showcase_summary.json).

<table>
<thead>
<tr>
<th rowspan="2">Workload</th>
<th rowspan="2">Cache (%)</th>
<th colspan="2">R0 Upstream</th>
<th colspan="2">R1 AGX 0L bmtp=0</th>
<th colspan="2">R2 AGX 0L bmtp=1</th>
<th colspan="2">R3 AGX +LoRA</th>
<th rowspan="2">R3/R0</th>
</tr>
<tr>
<th>tok/s</th><th>TTFT (ms)</th>
<th>tok/s</th><th>TTFT (ms)</th>
<th>tok/s</th><th>TTFT (ms)</th>
<th>tok/s</th><th>TTFT (ms)</th>
</tr>
</thead>
<tbody>
<tr><td><code>pf_8k</code></td><td>0.00</td><td>9,052</td><td>946</td><td>19,337</td><td>481</td><td><b>19,388</b></td><td><b>479</b></td><td>18,594</td><td>509</td><td>2.05×</td></tr>
<tr><td><code>pf_32k</code></td><td>24.98</td><td>22,132</td><td>1,483</td><td>46,170</td><td>710</td><td>46,782</td><td>701</td><td><b>47,140</b></td><td><b>695</b></td><td>2.13×</td></tr>
<tr><td><code>pf_64k</code></td><td>49.98</td><td>32,671</td><td>2,008</td><td>71,288</td><td>920</td><td><b>73,015</b></td><td><b>898</b></td><td>71,356</td><td>919</td><td>2.18×</td></tr>
<tr><td><code>pf_131k</code></td><td>49.99</td><td>37,218</td><td>3,523</td><td>80,447</td><td>1,629</td><td><b>82,899</b></td><td><b>1,581</b></td><td>82,130</td><td>1,596</td><td>2.21×</td></tr>
<tr><td><code>cold_64k</code></td><td>0.00</td><td>22,330</td><td>2,980</td><td> - †</td><td> - †</td><td> - †</td><td> - †</td><td><b>49,199</b></td><td><b>1,382</b></td><td>2.20×</td></tr>
<tr><td><code>cold_131k</code></td><td>0.00</td><td>23,023</td><td>5,785</td><td> - †</td><td> - †</td><td> - †</td><td> - †</td><td><b>51,513</b></td><td><b>2,626</b></td><td>2.24×</td></tr>
</tbody>
</table>

<sub>†Strict <code>0%</code>-cache cold ladder ran paired <code>R0</code> vs. <code>R3</code> only (<code>dual_rig_showcase_summary.json</code>).</sub>

### 2B. Multi-User Decode (`128→512`, `2K→256`) & Open-Loop Poisson (`1K→256`)

**Fixed-Concurrency Throughput (`tok/s`) & Energy Efficiency (`tok/J` via `pynvml`):**

<table>
<thead>
<tr>
<th rowspan="2">Workload</th>
<th colspan="4">Output Throughput (tok/s)</th>
<th rowspan="2">R3 vs. R0</th>
<th colspan="4">Energy Efficiency (tok/J)</th>
</tr>
<tr>
<th>R0</th><th>R1</th><th>R2</th><th>R3</th>
<th>R0</th><th>R1</th><th>R2</th><th>R3</th>
</tr>
</thead>
<tbody>
<tr><td><code>dec_128_512</code> <code>c=1</code></td><td>319.4</td><td>304.9</td><td><b>326.6</b></td><td>282.9</td><td>-11.4%</td><td>0.585</td><td>0.780</td><td><b>0.828</b></td><td>0.734</td></tr>
<tr><td><code>dec_128_512</code> <code>c=4</code></td><td>463.6</td><td>530.8</td><td><b>831.9</b></td><td>830.2</td><td>+79.1%</td><td>0.610</td><td>0.514</td><td>0.956</td><td><b>0.957</b></td></tr>
<tr><td><code>dec_128_512</code> <code>c=8</code></td><td>754.0</td><td>994.4</td><td><b>1,337.1</b></td><td>1,271.2</td><td>+68.6%</td><td>0.989</td><td>0.904</td><td>1.384</td><td><b>1.419</b></td></tr>
<tr><td><code>dec_128_512</code> <code>c=16</code></td><td>1,112.6</td><td>1,754.5</td><td>1,752.1</td><td><b>1,802.5</b></td><td>+62.0%</td><td>1.417</td><td>1.577</td><td>1.905</td><td><b>1.974</b></td></tr>
<tr><td><code>dec_128_512</code> <code>c=24</code></td><td>1,300.9</td><td><b>2,563.7</b></td><td>2,365.4</td><td>2,402.1</td><td>+84.6%</td><td>1.670</td><td>2.155</td><td>2.336</td><td><b>2.385</b></td></tr>
<tr><td><code>dec_2k256</code> <code>c=1</code></td><td>212.9</td><td><b>249.0</b></td><td>237.9</td><td>238.7</td><td>+12.1%</td><td>0.465</td><td><b>0.633</b></td><td>0.590</td><td>0.605</td></tr>
<tr><td><code>dec_2k256</code> <code>c=4</code></td><td>337.4</td><td>485.6</td><td>537.4</td><td><b>564.3</b></td><td>+67.2%</td><td>0.502</td><td>0.474</td><td>0.713</td><td><b>0.723</b></td></tr>
<tr><td><code>dec_2k256</code> <code>c=8</code></td><td>465.7</td><td>696.7</td><td>731.7</td><td><b>776.1</b></td><td>+66.7%</td><td>0.733</td><td>0.758</td><td>0.972</td><td><b>0.993</b></td></tr>
<tr><td><code>dec_2k256</code> <code>c=16</code></td><td>572.8</td><td><b>1,024.2</b></td><td>973.1</td><td>954.6</td><td>+66.7%</td><td>0.948</td><td>1.104</td><td><b>1.238</b></td><td>1.210</td></tr>
<tr><td><code>dec_2k256</code> <code>c=24</code></td><td>647.8</td><td><b>1,172.7</b></td><td>1,043.9</td><td>1,057.9</td><td>+63.3%</td><td>1.076</td><td>1.306</td><td>1.314</td><td><b>1.352</b></td></tr>
</tbody>
</table>

**Fixed-Concurrency Latency - `TTFT p50 (ms)` & `ITL p95 (ms)`:**

<table>
<thead>
<tr>
<th rowspan="2">Workload</th>
<th colspan="4">TTFT p50 (ms)</th>
<th colspan="4">ITL p95 (ms)</th>
</tr>
<tr>
<th>R0</th><th>R1</th><th>R2</th><th>R3</th>
<th>R0</th><th>R1</th><th>R2</th><th>R3</th>
</tr>
</thead>
<tbody>
<tr><td><code>dec_128_512</code> <code>c=1</code></td><td>72.9</td><td><b>50.6</b></td><td>53.7</td><td>54.0</td><td>3.30</td><td>3.35</td><td><b>3.16</b></td><td>3.66</td></tr>
<tr><td><code>dec_128_512</code> <code>c=4</code></td><td>194.1</td><td><b>105.5</b></td><td>116.0</td><td>111.5</td><td>8.51</td><td>7.63</td><td><b>4.60</b></td><td>4.70</td></tr>
<tr><td><code>dec_128_512</code> <code>c=8</code></td><td>285.6</td><td><b>162.3</b></td><td>169.4</td><td>173.7</td><td>10.41</td><td>7.78</td><td><b>5.95</b></td><td>6.04</td></tr>
<tr><td><code>dec_128_512</code> <code>c=16</code></td><td>308.5</td><td>424.8</td><td>243.3</td><td><b>172.0</b></td><td>14.33</td><td><b>8.55</b></td><td>8.90</td><td>8.75</td></tr>
<tr><td><code>dec_128_512</code> <code>c=24</code></td><td><b>230.4</b></td><td>413.3</td><td>345.8</td><td>412.2</td><td>18.14</td><td><b>8.87</b></td><td>9.72</td><td>9.55</td></tr>
<tr><td><code>dec_2k256</code> <code>c=1</code></td><td>260.1</td><td><b>174.0</b></td><td>176.2</td><td>175.8</td><td><b>3.06</b></td><td>3.32</td><td>3.61</td><td>3.61</td></tr>
<tr><td><code>dec_2k256</code> <code>c=4</code></td><td>677.7</td><td>393.7</td><td><b>391.1</b></td><td>480.9</td><td>10.77</td><td>6.98</td><td>6.40</td><td><b>5.95</b></td></tr>
<tr><td><code>dec_2k256</code> <code>c=8</code></td><td>963.4</td><td>1,035.5</td><td>849.6</td><td><b>794.9</b></td><td>16.24</td><td>10.10</td><td><b>8.89</b></td><td>9.80</td></tr>
<tr><td><code>dec_2k256</code> <code>c=16</code></td><td>2,090.7</td><td>1,180.4</td><td>1,316.7</td><td><b>699.0</b></td><td>26.18</td><td><b>13.81</b></td><td>14.44</td><td>16.39</td></tr>
<tr><td><code>dec_2k256</code> <code>c=24</code></td><td>2,256.8</td><td>1,552.3</td><td><b>1,262.4</b></td><td>1,270.0</td><td>34.86</td><td><b>18.03</b></td><td>19.93</td><td>20.00</td></tr>
</tbody>
</table>

**Open-Loop Poisson (`1K→256`, per-user `tok/s/u`, latency in `ms`, energy in `tok/J`):**

<table>
<thead>
<tr>
<th rowspan="2">Arrival Rate (req/s)</th>
<th colspan="4">Per-User Output (tok/s/u)</th>
<th rowspan="2">R3/R0</th>
<th colspan="4">TTFT p50 (ms)</th>
<th colspan="4">ITL p95 (ms)</th>
<th colspan="4">Energy (tok/J)</th>
</tr>
<tr>
<th>R0</th><th>R1</th><th>R2</th><th>R3</th>
<th>R0</th><th>R1</th><th>R2</th><th>R3</th>
<th>R0</th><th>R1</th><th>R2</th><th>R3</th>
<th>R0</th><th>R1</th><th>R2</th><th>R3</th>
</tr>
</thead>
<tbody>
<tr><td>0.5</td><td>262.8</td><td>278.2</td><td><b>296.8</b></td><td>289.8</td><td>1.10×</td><td>157.4</td><td>124.7</td><td>124.5</td><td><b>123.6</b></td><td>5.37</td><td>8.09</td><td><b>3.94</b></td><td>3.97</td><td>0.332</td><td>0.387</td><td><b>0.409</b></td><td>0.406</td></tr>
<tr><td>1.0</td><td>171.0</td><td>184.7</td><td>255.8</td><td><b>258.6</b></td><td>1.51×</td><td>159.1</td><td><b>124.4</b></td><td>152.0</td><td>164.9</td><td>8.95</td><td>8.41</td><td><b>5.06</b></td><td>5.45</td><td>0.441</td><td>0.431</td><td>0.556</td><td><b>0.561</b></td></tr>
<tr><td>2.0</td><td>92.6</td><td>140.0</td><td><b>210.5</b></td><td>208.9</td><td>2.25×</td><td>158.2</td><td><b>147.6</b></td><td>162.4</td><td>160.4</td><td>13.95</td><td>10.45</td><td><b>6.36</b></td><td>6.50</td><td>0.630</td><td>0.581</td><td>0.781</td><td><b>0.791</b></td></tr>
</tbody>
</table>

### 2C. Full-HD (`1080p`) Multimodal Vision (`c=1`, `c=4`)

Image + 128-token prompt to 128 output tokens (`mmproj-Qwen4-35B-A3B-BF16.gguf`).

<table>
<thead>
<tr>
<th>Workload</th>
<th>Arm</th>
<th>TTFT p50 (ms)</th>
<th>Decode (tok/s)</th>
<th>ITL p95 (ms)</th>
<th>tok/J</th>
<th>Power (W)</th>
</tr>
</thead>
<tbody>
<tr><td><code>vis_1080p</code> <code>c=1</code></td><td>R0 Upstream</td><td>827.8</td><td>102.1</td><td><b>3.20</b></td><td>0.227</td><td>397.3</td></tr>
<tr><td><code>vis_1080p</code> <code>c=1</code></td><td>R1 AGX 0L <code>bmtp=0</code></td><td>371.6</td><td><b>162.1</b></td><td>3.28</td><td><b>0.399</b></td><td>338.2</td></tr>
<tr><td><code>vis_1080p</code> <code>c=1</code></td><td>R2 AGX 0L <code>bmtp=1</code></td><td><b>368.8</b></td><td>156.0</td><td>3.57</td><td>0.380</td><td>346.8</td></tr>
<tr><td><code>vis_1080p</code> <code>c=1</code></td><td>R3 AGX <code>+LoRA :0.5</code></td><td>375.6</td><td>160.1</td><td>3.29</td><td><b>0.399</b></td><td>347.2</td></tr>
<tr><td><code>vis_1080p</code> <code>c=4</code></td><td>R0 Upstream</td><td>1,202.4</td><td>183.1</td><td>13.59</td><td>0.318</td><td>509.9</td></tr>
<tr><td><code>vis_1080p</code> <code>c=4</code></td><td>R1 AGX 0L <code>bmtp=0</code></td><td>1,111.2</td><td>236.5</td><td>9.16</td><td>0.370</td><td>554.9</td></tr>
<tr><td><code>vis_1080p</code> <code>c=4</code></td><td>R2 AGX 0L <code>bmtp=1</code></td><td><b>748.9</b></td><td><b>306.7</b></td><td><b>4.92</b></td><td><b>0.479</b></td><td>519.2</td></tr>
<tr><td><code>vis_1080p</code> <code>c=4</code></td><td>R3 AGX <code>+LoRA :0.5</code></td><td>963.3</td><td>278.8</td><td>5.43</td><td>0.467</td><td>490.5</td></tr>
</tbody>
</table>

- **Real-text & silicon gates:** `c=24` real-text `2,848.8` e2e / `3,120.8` pure (`72.3%` DAR, `dual_rig_showcase_summary.json`); `Chaos 110 PASS` (`110/110` in `92.56 s`, `0` stalls `>2 s`, `max_gap = 858.4 ms`, `0` bleed/canary/unclosed `<think>`); `150K` **L2 Host-RAM** restore `110.16 ms` (`99.98%` hit, `28.38×` vs. `3,126.3 ms` cold, `from SSD = 0`).
- **Disclosed TTFT regression:** At `dec_128_512` `c=24`, TTFT p50 rises `230.4 -> 345.8 ms` (`R2`) / `412.2 ms` (`R3`, `R1 413.3 ms`) while aggregate throughput rises `+81.8%`-`+97.1%` and ITL p95 drops `-46.4%`-`-51.1%`.

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig2">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig2_multi_agent_stability_and_latency_dark.png">
  <img src="../assets/fig2_multi_agent_stability_and_latency_light.png" alt="Multi-Agent Stability, 150K L2 Host-RAM Resume, and Agentic TTFT">
</picture>
</a>
<sub>🔍 Full-Screen Zoom · Raw 2400px PNG: <a href="../assets/fig2_multi_agent_stability_and_latency_dark.png">Dark</a> / <a href="../assets/fig2_multi_agent_stability_and_latency_light.png">Light</a></sub>

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig5">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig5_reasoning_failure_tax_and_energy_dark.png">
  <img src="../assets/fig5_reasoning_failure_tax_and_energy_light.png" alt="Live pynvml and NVML Energy Efficiency across 4x4090 and 2x3090">
</picture>
</a>
<sub>🔍 Full-Screen Zoom · Raw 2400px PNG: <a href="../assets/fig5_reasoning_failure_tax_and_energy_dark.png">Dark</a> / <a href="../assets/fig5_reasoning_failure_tax_and_energy_light.png">Light</a></sub>

---

## 3. Official `evalscope[bfcl,sandbox]` 12-Benchmark Suite (Dual-Rig)

Metrics (`%`): `accuracy` on `aime25`, `gpqa_diamond`, `math_500`, `mmlu_pro`, `humaneval_plus` (Docker sandbox), `live_code_bench`, `bfcl_v4` (6 subsets), `ocr_bench`, and `real_world_qa`; `prompt_level_strict` on `ifeval`; `ANLS` on `docvqa`; `mrcr_score` on `openai_mrcr`. Decoding: `temperature=0.0, seed=42`, `remove_until="</think>"`. On **`AIME 2025`**, `R0` and `R2` tie exactly at `80.00` (`24/30`); the `-6.67` drop to `73.33` (`-2/30`) on `R3` comes from optional `Pi-Agent-LoRA :0.5`. Full factorized breakdown: [QUALITY-LIFT.md](QUALITY-LIFT.md).

<table>
<thead>
<tr>
<th rowspan="2">Benchmark</th>
<th rowspan="2">n</th>
<th colspan="3">4× RTX 4090* (%)</th>
<th colspan="3">2× RTX 3090 (%)</th>
</tr>
<tr>
<th>R0 Vanilla</th><th>R2 AGX 0L</th><th>R3 AGX +LoRA</th>
<th>Vanilla 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
</tr>
</thead>
<tbody>
<tr><td><code>aime25</code></td><td>30</td><td>80.00</td><td>80.00</td><td>73.33</td><td><b>83.33</b></td><td>80.00</td><td>73.33</td></tr>
<tr><td><code>gpqa_diamond</code></td><td>50</td><td>84.00</td><td><b>88.00</b></td><td>86.00</td><td>88.00</td><td>88.00</td><td><b>92.00</b></td></tr>
<tr><td><code>math_500</code></td><td>60</td><td>98.33</td><td>98.33</td><td>98.33</td><td>98.33</td><td>98.33</td><td>98.33</td></tr>
<tr><td><code>mmlu_pro</code></td><td>98</td><td><b>84.69</b></td><td>83.67</td><td>83.67</td><td><b>85.71</b></td><td>82.65</td><td>84.69</td></tr>
<tr><td><code>ifeval</code></td><td>99</td><td>85.86</td><td>83.84</td><td>85.86</td><td>77.78</td><td><b>83.84</b></td><td>79.80</td></tr>
<tr><td><code>humaneval_plus</code></td><td>164</td><td>90.24</td><td>90.24</td><td><b>93.29</b></td><td><b>92.07</b></td><td>91.46</td><td>91.46</td></tr>
<tr><td><code>live_code_bench</code></td><td>40</td><td>87.50</td><td>82.50</td><td><b>95.00</b></td><td>92.50</td><td>87.50</td><td>92.50</td></tr>
<tr><td><code>bfcl_v4</code></td><td>141</td><td>55.32</td><td><b>59.57</b></td><td>55.32</td><td> - †</td><td><b>55.32</b></td><td>54.61</td></tr>
<tr><td><code>ocr_bench</code></td><td>100</td><td>81.00</td><td>79.00</td><td>81.00</td><td> - ‡</td><td><b>81.00</b></td><td>80.00</td></tr>
<tr><td><code>docvqa</code></td><td>50</td><td>97.21</td><td>97.21</td><td>97.16</td><td> - ‡</td><td>97.21</td><td>97.21</td></tr>
<tr><td><code>real_world_qa</code></td><td>50</td><td>88.00</td><td>86.00</td><td><b>90.00</b></td><td> - ‡</td><td><b>92.00</b></td><td>90.00</td></tr>
<tr><td><code>openai_mrcr</code></td><td>16</td><td>100.00</td><td>100.00</td><td>99.99</td><td>100.00</td><td>100.00</td><td>100.00</td></tr>
<tr><td><b>12-Bench Macro</b></td><td> - </td><td>86.01</td><td>85.70</td><td><b>86.58</b></td><td> - †</td><td><b>86.44</b></td><td>86.16</td></tr>
<tr><td><b>8-Common Macro</b></td><td> - </td><td>88.83</td><td>88.32</td><td><b>89.43</b></td><td><b>89.72</b></td><td>88.97</td><td>89.01</td></tr>
</tbody>
</table>

<sub>†<code>2×3090</code> <code>vanilla_0l/bfcl_v4</code> terminated with <code>APITimeoutError</code> after <code>1,690.5 s</code> (<code>rc=1</code>; AGX arms completed in <code>401.9 s</code> / <code>377.9 s</code>). ‡Vanilla <code>2×3090</code> did not ship <code>strata-vision</code>.</sub>

---

## 4. `2× RTX 3090` (`48 GiB`, Ampere `sm_86`, WSL2/WDDM, `285 W`/GPU)

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig3">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig3_ampere_workstation_dark.png">
  <img src="../assets/fig3_ampere_workstation_light.png" alt="2x RTX 3090 Official aiperf and evalscope Ampere Workstation Benchmarks">
</picture>
</a>
<sub>🔍 Full-Screen Zoom · Raw 2400px PNG: <a href="../assets/fig3_ampere_workstation_dark.png">Dark</a> / <a href="../assets/fig3_ampere_workstation_light.png">Light</a></sub>

**Prefill (`tok/s` & `TTFT p50` in `ms`):**

<table>
<thead>
<tr>
<th rowspan="2">Workload</th>
<th colspan="3">Prefill (tok/s)</th>
<th colspan="3">TTFT p50 (ms)</th>
<th rowspan="2">+LoRA vs. Van</th>
</tr>
<tr>
<th>Vanilla 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Vanilla 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
</tr>
</thead>
<tbody>
<tr><td><code>aiperf</code> <code>pf_8k</code></td><td>4,537</td><td>5,231</td><td><b>5,466</b></td><td>1,890</td><td>1,755</td><td><b>1,646</b></td><td>+20.5%</td></tr>
<tr><td><code>aiperf</code> <code>pf_32k</code></td><td>6,232</td><td><b>8,164</b></td><td>8,124</td><td>5,268</td><td><b>4,016</b></td><td>4,035</td><td>+30.4%</td></tr>
<tr><td><code>aiperf</code> <code>pf_64k</code>†</td><td>9,612</td><td>13,776</td><td>13,949</td><td>7,049</td><td>4,759</td><td>4,699</td><td>+45.1%</td></tr>
<tr><td><code>cold_64k</code> (<code>0%</code> cache)</td><td>7,858</td><td> - ‡</td><td><b>10,341</b></td><td>8,291</td><td> - ‡</td><td><b>6,320</b></td><td>1.32×</td></tr>
<tr><td><code>cold_128k</code> (<code>0%</code> cache)</td><td>8,005</td><td> - ‡</td><td><b>11,551</b></td><td>16,268</td><td> - ‡</td><td><b>11,289</b></td><td>1.44×</td></tr>
</tbody>
</table>

**Multi-User Decode (`tok/s`), `TTFT p50 (ms)` & `ITL p95 (ms)`:**

<table>
<thead>
<tr>
<th rowspan="2">Workload</th>
<th colspan="3">Output (tok/s)</th>
<th colspan="3">TTFT p50 (ms)</th>
<th colspan="3">ITL p95 (ms)</th>
<th rowspan="2">+LoRA vs. Van</th>
</tr>
<tr>
<th>Vanilla 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Vanilla 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
<th>Vanilla 0L</th><th>AGX 0L</th><th>AGX +LoRA</th>
</tr>
</thead>
<tbody>
<tr><td><code>dec_128_512</code> <code>c=1</code></td><td><b>212.4</b></td><td>186.1</td><td>192.5</td><td>147.9</td><td>132.2</td><td><b>129.2</b></td><td><b>4.47</b></td><td>5.37</td><td>5.03</td><td>-9.4%</td></tr>
<tr><td><code>dec_128_512</code> <code>c=4</code></td><td>359.6</td><td>476.7</td><td><b>510.4</b></td><td>612.8</td><td>495.1</td><td><b>441.2</b></td><td>10.40</td><td>7.83</td><td><b>7.39</b></td><td>+42.0%</td></tr>
<tr><td><code>dec_128_512</code> <code>c=8</code></td><td>531.9</td><td><b>684.1</b></td><td>657.0</td><td>869.8</td><td><b>581.8</b></td><td>745.7</td><td>14.31</td><td><b>11.69</b></td><td>11.80</td><td>+23.5%</td></tr>
<tr><td><code>dec_128_512</code> <code>c=12</code></td><td>584.5</td><td>766.0</td><td><b>771.7</b></td><td>1,324.8</td><td><b>679.5</b></td><td>696.9</td><td>19.49</td><td><b>14.89</b></td><td>15.53</td><td>+32.0%</td></tr>
<tr><td><code>dec_2k256</code> <code>c=12</code></td><td>317.3</td><td><b>376.8</b></td><td>373.8</td><td>3,243.4</td><td>1,975.6</td><td><b>1,697.2</b></td><td>34.93</td><td><b>28.26</b></td><td>28.31</td><td>+17.8%</td></tr>
<tr><td><code>vis_1080p</code> <code>c=1</code></td><td> - §</td><td><b>79.5</b></td><td>66.3</td><td> - §</td><td><b>847.1</b></td><td>1,154.5</td><td> - §</td><td><b>4.83</b></td><td>5.11</td><td> - §</td></tr>
<tr><td><code>vis_1080p</code> <code>c=4</code></td><td> - §</td><td><b>114.5</b></td><td>74.5</td><td> - §</td><td><b>2,962.8</b></td><td>6,070.4</td><td> - §</td><td>12.88</td><td><b>5.20</b></td><td> - §</td></tr>
</tbody>
</table>

<sub>†<code>aiperf pf_64k</code> had asymmetric prefix reuse (<code>41.00%</code> AGX vs. <code>24.99%</code> Vanilla); use <code>pf_32k</code> or <code>cold_64k</code>/<code>cold_128k</code> for strict cold comparisons. ‡Cold ladder ran paired Vanilla vs. AGX <code>+LoRA</code>. §Vanilla <code>2×3090</code> did not ship <code>strata-vision</code>. Full <code>2×3090</code> Poisson, WDDM, and NVML energy tables: <a href="AMPERE-DUAL-3090.md">AMPERE-DUAL-3090.md</a>.</sub>

---

## 5. Consumer GPU Scaling (`1×3090`-`4×4090*`) & `Terminal-Bench 2.0` (`harbor`)

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig10">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig10_community_gpu_scaling_dark.png">
  <img src="../assets/fig10_community_gpu_scaling_light.png" alt="Consumer GPU Scaling 1x to 4x RTX 3090 and RTX 4090 in Uniform HTTP Wall tok/s">
</picture>
</a>
<sub>🔍 Full-Screen Zoom · Raw 2400px PNG: <a href="../assets/fig10_community_gpu_scaling_dark.png">Dark</a> / <a href="../assets/fig10_community_gpu_scaling_light.png">Light</a></sub>

Strict `0%`-cache ladders (`Q4_K_S` + RAM-locked `BF16` PLE). Source: [`community_scaling_summary.json`](../results/2026-12-30/community_scaling_summary.json).

<table>
<thead>
<tr>
<th rowspan="2">Hardware Tier</th>
<th rowspan="2">VRAM (GiB)</th>
<th colspan="3">64K Cold Prefill (tok/s)</th>
<th colspan="3">Solo c=1 Decode (tok/s)</th>
<th colspan="4">Fleet Decode (tok/s)</th>
<th rowspan="2">NVML tok/J</th>
</tr>
<tr>
<th>AGX</th><th>Upst.</th><th>Ratio</th>
<th>AGX</th><th>Upst.</th><th>Gain</th>
<th>c</th><th>AGX</th><th>Upst.</th><th>Gain</th>
</tr>
</thead>
<tbody>
<tr><td><code>1× RTX 3090</code> (0L)</td><td>24</td><td>6,634</td><td>5,323</td><td>1.25×</td><td>236.0</td><td>213.6</td><td>+10.5%</td><td>2</td><td>249.1</td><td>211.7</td><td>+17.7%</td><td>1.282</td></tr>
<tr><td><code>2× RTX 3090</code> (<code>+LoRA</code>)</td><td>48</td><td>10,341</td><td>7,858</td><td>1.32×</td><td>231.6</td><td>234.0</td><td>-1.0%</td><td>12</td><td>925.3</td><td>664.6</td><td>+39.2%</td><td>2.180†</td></tr>
<tr><td><code>1× RTX 4090</code> (0L, no ViT)</td><td>24</td><td>10,124</td><td>8,629</td><td>1.17×</td><td>292.3</td><td>236.7</td><td>+23.5%</td><td>2</td><td>383.0</td><td>298.1</td><td>+28.5%</td><td> - ‡</td></tr>
<tr><td><code>2× RTX 4090*</code> (0L, no ViT)</td><td>48</td><td>27,300</td><td>14,695</td><td>1.86×</td><td>322.1</td><td>311.8</td><td>+3.3%</td><td>12</td><td>1,485.1</td><td>878.5</td><td>+69.0%</td><td> - ‡</td></tr>
<tr><td><code>3× RTX 4090*</code> (0L, no ViT)</td><td>72</td><td>36,472</td><td>17,896</td><td>2.04×</td><td>367.6</td><td>295.3</td><td>+24.5%</td><td>18</td><td>2,228.7</td><td>874.0</td><td>+155.0%</td><td> - ‡</td></tr>
<tr><td><code>4× RTX 4090*</code> (<code>+LoRA</code>, ViT)</td><td>96</td><td>49,199</td><td>22,330</td><td>2.20×</td><td>371.2</td><td>376.6</td><td>-1.4%</td><td>24</td><td>2,848.8</td><td>1,764.3</td><td>+61.5%</td><td>2.385§</td></tr>
</tbody>
</table>

<sub><code>*</code> Patched <code>BAR1-P2P</code> + <code>gpu_unlock</code>. †<code>2×3090</code> <code>c=12</code> burst NVML efficiency (<code>s12_mt512</code> sustained: <code>1.926 tok/J</code>). ‡Short <code>16-30 s</code> <code>1×-3× 4090</code> sweeps hit NVML average-power refresh lag, so <code>tok/J</code> is omitted. §<code>4×4090*</code> <code>aiperf</code> <code>pynvml</code> efficiency at <code>c=24</code> (<code>2,402.1 tok/s</code> synthetic; <code>2,848.8 tok/s</code> real-text).</sub>

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig6">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig6_terminal_bench_trajectories_dark.png">
  <img src="../assets/fig6_terminal_bench_trajectories_light.png" alt="Terminal-Bench 2.0 Docker Agent Trajectories and Prefix Cache Hit Rate">
</picture>
</a>
<sub>🔍 Full-Screen Zoom · Raw 2400px PNG: <a href="../assets/fig6_terminal_bench_trajectories_dark.png">Dark</a> / <a href="../assets/fig6_terminal_bench_trajectories_light.png">Light</a></sub>

- **`harbor` `Terminal-Bench 2.0` (`n=30` alphabetical `A..F`, `c=6`, `4,501 s` cap, unpaired):** **`20/30` (`66.67%` ITT)** / **`20/29` (`68.97%` scored-only**, excluding unscored `caffe-cifar-10` after `2,400 s` timeout), **`641`** episodes, **`95.94%`** KV hit (`20.70M` input tokens), `8` timeouts.
- **`AIME 2026` (`n=30`, unpaired):** `1×` `25/30` (`83.3%`) · `maj@3` `26/30` (`86.7%`) · 3-peer teamwork `29/30` (`96.7%`, `4.73×` output tokens, McNemar `p = 0.125`, not significant at `α = 0.05`).

---

## 6. Receipt Index (`SHA256SUMS` Verified)

- **Primary Official OSS Receipt:** [`docs/results/2026-12-30/official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) (`NVIDIA aiperf==0.14.0` + `evalscope[bfcl,sandbox]` dual-rig + silicon gates + sanitized repro commands).
- **Companion Sealed Receipts (`SHA256SUMS`):** [`dual_rig_showcase_summary.json`](../results/2026-12-30/dual_rig_showcase_summary.json), [`ablation_nolora_mtp_summary.json`](../results/2026-12-30/ablation_nolora_mtp_summary.json), [`community_scaling_summary.json`](../results/2026-12-30/community_scaling_summary.json), [`terminal_bench_summary.json`](../results/2026-12-30/terminal_bench_summary.json), [`aime26_teamwork_summary.json`](../results/2026-12-30/aime26_teamwork_summary.json), [`agentic_ttft_scenarios.json`](../results/2026-12-30/agentic_ttft_scenarios.json), [`inspect10_paired_summary.json`](../results/2026-12-30/inspect10_paired_summary.json), [`showcase_campaign_receipt.json`](../results/2026-12-30/showcase_campaign_receipt.json).
