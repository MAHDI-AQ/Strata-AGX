# Strata-AGX Quality Parity & Factorized Evaluation Study (`v0.2.42-agx`)

Paired 12-benchmark official **`evalscope[bfcl,sandbox]`** evaluation (`temperature=0.0, seed=42`, `</think>` stripped, Docker sandbox on `humaneval_plus`), factorized 0-LoRA vs. `+LoRA :0.5` breakdown, `bfcl_v4` multi-turn + live AST sub-scores, and bit-exact KL scope separation for **`ukisai/Swift-Qwen4-35B-A3B` `Q4_K_S` + RAM-locked `BF16` PLE**.

> **Archival 3-Bit (`2026-12-22`) Study:** Earlier `v0.2.37` `3-bit` (`IQ3_XXS` / `Q3_K_XXS`) PLE × LoRA Pareto tables are archived separately in [archive/ARCHIVAL-3BIT-STUDY-2026-12.md](archive/ARCHIVAL-3BIT-STUDY-2026-12.md).

---

<a id="kl-scope-separation"></a>
## 1. Provenance, KL Scope & Confound Disclosures

All arms ran identical base weights (**`ukisai/Swift-Qwen4-35B-A3B`** `Q4_K_S`), RAM-locked **`BF16` PLE** (`--ple-io anon` on `4×4090*`, `ram` on `2×3090`), and **`mmproj` `BF16`**. Production arms (`R3` / `agx_lora05_bmtp1`) load optional **`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` v5.0** at scale `0.5` (`+0 MiB` VRAM via `STRATA_LORA_STATIC_MERGE_Q8=1`; omit `--lora` for pure 0-LoRA `R2`). Full artifact SHA-256 hashes: [ATTRIBUTION.md](ATTRIBUTION.md).

<table>
<thead>
<tr>
<th rowspan="2">KL Comparison</th>
<th colspan="5">4× RTX 4090* (c=24)</th>
<th colspan="5">2× RTX 3090 (c=12)</th>
</tr>
<tr>
<th>n</th><th>Top-1</th><th>mean KL</th><th>max KL</th><th>Greedy32</th>
<th>n</th><th>Top-1</th><th>mean KL</th><th>max KL</th><th>Greedy32</th>
</tr>
</thead>
<tbody>
<tr><td>Internal <code>bmtp=1</code> vs. <code>bmtp=0</code></td><td>78</td><td>78/78</td><td>0.000000</td><td>0.000000</td><td>6/6</td><td>42</td><td>42/42</td><td>0.000000</td><td>0.000000</td><td>6/6</td></tr>
<tr><td>Internal <code>&gt;2K</code> M-RoPE vs. <code>c=1</code></td><td>72</td><td>72/72</td><td>0.000000</td><td>0.000000</td><td> - †</td><td>36</td><td>36/36</td><td>0.000000</td><td>0.000000</td><td> - †</td></tr>
<tr><td>0-LoRA AGX vs. <code>64056e7d7</code></td><td>78</td><td>57/78</td><td>0.5969</td><td>4.7095</td><td>2/6</td><td>42</td><td>38/42</td><td>0.3134</td><td>1.4891</td><td>4/6</td></tr>
</tbody>
</table>

<sub>†<code>&gt;2K</code> M-RoPE parity checks single-step logits across all active batch slots (<code>24</code> on <code>4×4090*</code>, <code>12</code> on <code>2×3090</code>) rather than 32-step greedy rollouts.</sub>

**BF16/Tensor-Core physics:** Internal batch-MTP and long-context M-RoPE paths are bit-exact (`KL = 0.000000`) with zero routing or RoPE drift.
Against clean upstream `v0.2.42` (`64056e7d7`), opt-in BF16/IMMA speed kernels shift near-tie rounding logits (`p50 KL = 0.31` on `4×4090*`, `max 4.71`).
The worst divergence is a single `3.8K`-token `</think>`-vs-`"6"` boundary flip (`T4096_ops_s11`) that flips the opposite way on `T4096_ops_s14`, with zero systematic quality loss on 0-LoRA benchmarks below.

- **Vision SHM multi-worker slot fix:** Tightening Vision SHM write-lease ownership with a 2 s grace window eliminated concurrent `ocr_bench` HTTP 400 / slot-mismatch races (`R2 = 79.00%`, `R3 = 81.00%`, `0` HTTP 400s).
- **`2×3090` Vanilla gaps:** `vanilla_0l/bfcl_v4` hit `APITimeoutError` after `1,690.5 s` (`rc=1`; AGX finished in `401.9 s` / `377.9 s`), and Vanilla `2×3090` lacked `strata-vision` (`ocr_bench`, `docvqa`, `real_world_qa` ran on AGX only).

<a href="https://mahdi-aq.github.io/Strata-AGX/#fig4">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig4_quality_pareto_and_honesty_dark.png">
  <img src="../assets/fig4_quality_pareto_and_honesty_light.png" alt="4-Row Official aiperf and evalscope Factorized Ablation and 12-Benchmark Paired Deltas">
</picture>
</a>
<sub>🔍 Full-Screen Zoom · Raw 2400px PNG: <a href="../assets/fig4_quality_pareto_and_honesty_dark.png">Dark</a> / <a href="../assets/fig4_quality_pareto_and_honesty_light.png">Light</a></sub>

---

## 2. `4× RTX 4090*` Official `evalscope[bfcl,sandbox]` 12-Benchmark Paired Table

Source: [`official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) (`temperature=0.0, seed=42`, `remove_until="</think>"`, Docker sandbox on `humaneval_plus`). Metrics (`%`): `accuracy` except `ifeval` (`prompt_level_strict`), `docvqa` (`ANLS`), and `openai_mrcr` (`mrcr_score`); deltas in percentage points (`pp`).

<table>
<thead>
<tr>
<th rowspan="2">Benchmark</th>
<th rowspan="2">n</th>
<th colspan="3">4× RTX 4090* Score (%)</th>
<th rowspan="2">Engine Δ<br>(R2−R0, 0-LoRA)</th>
<th rowspan="2">Adapter Δ<br>(R3−R2, +LoRA)</th>
<th rowspan="2">Prod Δ<br>(R3−R0)</th>
</tr>
<tr>
<th>R0 Vanilla</th><th>R2 AGX 0L</th><th>R3 AGX +LoRA</th>
</tr>
</thead>
<tbody>
<tr><td><code>aime25</code></td><td>30</td><td>80.00</td><td>80.00</td><td>73.33</td><td>0.00</td><td>-6.67</td><td>-6.67</td></tr>
<tr><td><code>gpqa_diamond</code></td><td>50</td><td>84.00</td><td><b>88.00</b></td><td>86.00</td><td><b>+4.00</b></td><td>-2.00</td><td>+2.00</td></tr>
<tr><td><code>math_500</code></td><td>60</td><td>98.33</td><td>98.33</td><td>98.33</td><td>0.00</td><td>0.00</td><td>0.00</td></tr>
<tr><td><code>mmlu_pro</code></td><td>98</td><td><b>84.69</b></td><td>83.67</td><td>83.67</td><td>-1.02</td><td>0.00</td><td>-1.02</td></tr>
<tr><td><code>ifeval</code></td><td>99</td><td>85.86</td><td>83.84</td><td>85.86</td><td>-2.02</td><td>+2.02</td><td>0.00</td></tr>
<tr><td><code>humaneval_plus</code></td><td>164</td><td>90.24</td><td>90.24</td><td><b>93.29</b></td><td>0.00</td><td><b>+3.05</b></td><td><b>+3.05</b></td></tr>
<tr><td><code>live_code_bench</code></td><td>40</td><td>87.50</td><td>82.50</td><td><b>95.00</b></td><td>-5.00</td><td><b>+12.50</b></td><td><b>+7.50</b></td></tr>
<tr><td><code>bfcl_v4</code></td><td>141</td><td>55.32</td><td><b>59.57</b></td><td>55.32</td><td><b>+4.25</b></td><td>-4.25</td><td>0.00</td></tr>
<tr><td><code>ocr_bench</code></td><td>100</td><td>81.00</td><td>79.00</td><td>81.00</td><td>-2.00</td><td>+2.00</td><td>0.00</td></tr>
<tr><td><code>docvqa</code></td><td>50</td><td>97.21</td><td>97.21</td><td>97.16</td><td>0.00</td><td>-0.05</td><td>-0.05</td></tr>
<tr><td><code>real_world_qa</code></td><td>50</td><td>88.00</td><td>86.00</td><td><b>90.00</b></td><td>-2.00</td><td>+4.00</td><td>+2.00</td></tr>
<tr><td><code>openai_mrcr</code></td><td>16</td><td>100.00</td><td>100.00</td><td>99.99</td><td>0.00</td><td>-0.01</td><td>-0.01</td></tr>
<tr><td><b>12-Bench Macro</b></td><td> - </td><td>86.01</td><td>85.70</td><td><b>86.58</b></td><td>-0.32</td><td><b>+0.88</b></td><td><b>+0.57</b></td></tr>
</tbody>
</table>

- **`AIME 2025` engine vs. adapter attribution:** `Engine Δ = 0.00` (`24/30 = 24/30`, McNemar `p = 1.0`). The `Adapter Δ = -6.67` (`-2/30`) drop occurs on the exact same two items (`idx=6, 11`) on both `4×4090*` and `2×3090`, caused solely by optional `Pi-Agent-LoRA :0.5`.
- **When to keep `--lora :0.5` (`R3`):** Coding & instruction-following workloads (`LiveCodeBench` `+12.50 pp` to `95.00%`, Docker `HumanEval+` `+3.05 pp` to `93.29%`, `RealWorldQA` `+4.00 pp`, `IFEval` `+2.02 pp`, `OCRBench` `+2.00 pp`, highest 12-bench macro `86.58%`).
- **When to omit `--lora` (`R2`, pure 0-LoRA):** Competition math & multi-turn `BFCL-v4` function-calling (`AIME 2025` holds `80.00%`, `BFCL-v4` leads at `59.57%`).

---

## 3. Official `BFCL-v4` Multi-Turn & Live AST Subset Breakdown

Official `evalscope[bfcl]` (`bfcl-eval==2026.3.23`, `n=141` total, `limit=25`/subset) executes real multi-turn state transitions and AST function-call grading. Scores in `%`.

<table>
<thead>
<tr>
<th rowspan="2">BFCL-v4 Subset</th>
<th rowspan="2">n</th>
<th colspan="3">4× RTX 4090* (%)</th>
<th colspan="2">2× RTX 3090 (%)</th>
</tr>
<tr>
<th>R0 Vanilla</th><th>R2 AGX 0L</th><th>R3 AGX +LoRA</th>
<th>AGX 0L</th><th>AGX +LoRA</th>
</tr>
</thead>
<tbody>
<tr><td><code>live_multiple</code></td><td>25</td><td>80.00</td><td><b>88.00</b></td><td>84.00</td><td>76.00</td><td><b>88.00</b></td></tr>
<tr><td><code>live_parallel</code></td><td>16</td><td><b>81.25</b></td><td>75.00</td><td>75.00</td><td><b>81.25</b></td><td>75.00</td></tr>
<tr><td><code>live_irrelevance</code></td><td>25</td><td>76.00</td><td>76.00</td><td>84.00</td><td>76.00</td><td><b>88.00</b></td></tr>
<tr><td><code>multi_turn_base</code></td><td>25</td><td>60.00</td><td><b>68.00</b></td><td>52.00</td><td>64.00</td><td>56.00</td></tr>
<tr><td><code>multi_turn_miss_func</code></td><td>25</td><td>24.00</td><td><b>28.00</b></td><td>20.00</td><td>20.00</td><td>8.00</td></tr>
<tr><td><code>multi_turn_miss_param</code></td><td>25</td><td>20.00</td><td><b>28.00</b></td><td>24.00</td><td>24.00</td><td>20.00</td></tr>
<tr><td><b>Overall Accuracy</b></td><td>141</td><td>55.32</td><td><b>59.57</b></td><td>55.32</td><td>55.32</td><td>54.61</td></tr>
</tbody>
</table>

Across both rigs, `--lora :0.5` boosts `live_irrelevance` (`+8` to `+12 pp`), while pure 0-LoRA (`R2` / `3090 AGX 0L`) leads `multi_turn_base` (`+8` to `+16 pp`) and `multi_turn_miss_func` (`+8` to `+12 pp`).

---

## 4. `2× RTX 3090` Official `evalscope` Parity & Standalone Agentic Suites

Atomic 12-benchmark + macro table (`%`; `accuracy` except `ifeval` `prompt_level_strict`, `docvqa` `ANLS`, `openai_mrcr` `mrcr_score`).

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
<tr><td><code>gpqa_diamond</code></td><td>50</td><td>88.00</td><td>88.00</td><td><b>92.00</b></td></tr>
<tr><td><code>math_500</code></td><td>60</td><td>98.33</td><td>98.33</td><td>98.33</td></tr>
<tr><td><code>mmlu_pro</code></td><td>98</td><td><b>85.71</b></td><td>82.65</td><td>84.69</td></tr>
<tr><td><code>ifeval</code></td><td>99</td><td>77.78</td><td><b>83.84</b></td><td>79.80</td></tr>
<tr><td><code>humaneval_plus</code></td><td>164</td><td><b>92.07</b></td><td>91.46</td><td>91.46</td></tr>
<tr><td><code>live_code_bench</code></td><td>40</td><td>92.50</td><td>87.50</td><td>92.50</td></tr>
<tr><td><code>openai_mrcr</code></td><td>16</td><td>100.00</td><td>100.00</td><td>100.00</td></tr>
<tr><td><code>bfcl_v4</code></td><td>141</td><td> - †</td><td><b>55.32</b></td><td>54.61</td></tr>
<tr><td><code>ocr_bench</code></td><td>100</td><td> - ‡</td><td><b>81.00</b></td><td>80.00</td></tr>
<tr><td><code>docvqa</code></td><td>50</td><td> - ‡</td><td>97.21</td><td>97.21</td></tr>
<tr><td><code>real_world_qa</code></td><td>50</td><td> - ‡</td><td><b>92.00</b></td><td>90.00</td></tr>
<tr><td><b>8-Common Macro</b></td><td> - </td><td><b>89.72</b></td><td>88.97</td><td>89.01</td></tr>
<tr><td><b>12-Bench Macro</b></td><td> - </td><td> - †</td><td><b>86.44</b></td><td>86.16</td></tr>
</tbody>
</table>

<sub>†<code>vanilla_0l/bfcl_v4</code> exited with <code>APITimeoutError</code> after <code>1,690.5 s</code> (<code>rc=1</code>; AGX completed in <code>401.9 s</code> / <code>377.9 s</code>). ‡Vanilla <code>2×3090</code> did not ship <code>strata-vision</code>.</sub>

- **Standalone `harbor` `Terminal-Bench 2.0` (`4×4090*`, `n=30` alphabetical `A..F`, `c=6`, `4,501 s` cap):** **`20/30` (`66.67%` ITT)** / **`20/29` (`68.97%` scored-only**, excluding unscored `caffe-cifar-10` after `2,400 s` timeout), `641` episodes, `95.94%` KV hit (`20.70M` input tokens).
- **Standalone `AIME 2026` (`4×4090*`, `n=30`):** `1×` `25/30` (`83.33%`) · `maj@3` `26/30` (`86.67%`) · 3-peer teamwork `29/30` (`96.67%`, `4.73×` output tokens, McNemar `p = 0.125`, non-significant at `α = 0.05`).
- **Historical paired `Inspect9`/`Inspect10` receipt:** [`inspect10_paired_summary.json`](../results/2026-12-30/inspect10_paired_summary.json) (`4×4090*` micro `394/507` vs. `384/507`, `-31.6%` `kJ/solve`, McNemar `p = 0.212`).
