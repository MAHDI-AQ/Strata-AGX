# Strata-AGX Benchmark & Qualification History

All runs below were measured on `4× RTX 4090` (`96 GiB` VRAM, Ada `sm_89`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`) serving `Qwen4-35B-A3B IQ3_XXS` (`512K` max context, `Pure c=16`) or `Qwen3.8-Flash-Next IQ3_S` (`125B` flagship, `512K` max context, `8` concurrent slots) as labeled per campaign.

---

## Serving & Evaluation Benchmark Suite (`terminal/benchmarks/`)

Public, CI-safe serving gates and quality evaluation harnesses live under [`terminal/benchmarks/`](../terminal/benchmarks/), with unit tests in [`terminal/tests/benchmarks/`](../terminal/tests/benchmarks/).

- **Configuration & Defaults:** All runners default to `STRATA_BASE_URL` (`http://127.0.0.1:8080/v1`), `--model default`, and `AGX_DATASET_CACHE_DIR` (`~/.cache/strata-eval`), and accept `--base-url`, `--model`, `--ca-cert`, and `--api-key-file`.
- **Serving Gates (`terminal/benchmarks/serving_eval/`):**
  - `agx_gateway_contract_gate.py` — OpenAI-compatible gateway contract, SSE streaming, and usage accounting gate.
  - `agx_scheduler_fairness_gate.py` — Multi-slot scheduler fairness (Jain's index) and pooled ITL isolation gate.
  - `agx_suite_a_plusplus.py` — `Suite A++` logit and perplexity parity gate.
  - `agx_stateful_goodput_sweep.py` — Stateful W1–W4 goodput sweep, `QPS_knee` bisection, and stationary soak scorer.
  - `aiperf_w1_w4_runner.py` — Off-box AIPerf W1–W4 workload runner and artifact parser.
- **Evaluation Harness (`terminal/benchmarks/eval_harness/`):**
  - `run_tier.py` — Tiered evaluation planner and runner (`inspect_tasks.py`, `harbor_runner.py`, `agx_endurance_soak.py`, `scorecard_stats.py`).
  - `dataset_loader.py` & `datasets/manifest.lock.json` — Offline loader and 14 pinned dataset revisions (`openai/mrcr`, `nvidia/ruler`, `adobe-research/nolima`, `abanteai/locodiff-bench`, `evalplus/humanevalplus`, `evalplus/mbppplus`, `gorilla-llm/bfcl`, `livebench/reasoning`, `mmmu/vision`, `tiger-lab/mmlu-pro`, `huggingfaceh4/math-500`, `google/ifeval`, `fingertap/gpqa-diamond`, `livecodebench/code_generation_lite`).
  - `parity_native_vs_agx.py` — Native reference vs. Strata-AGX quality/logit parity comparator (`--agx-base-url`, `--ref-base-url`).

```bash
# Run the benchmark unit test suite
PYTHONPATH=terminal python3 -m unittest discover -s terminal/tests/benchmarks -v
PYTHONPATH=terminal pytest terminal/tests/benchmarks/ -v

# Example: run gateway contract gate against a local server
PYTHONPATH=terminal python3 terminal/benchmarks/serving_eval/agx_gateway_contract_gate.py \
  --base-url http://127.0.0.1:8080/v1 --model default
```

---

## 2026-12-14 &amp; 2026-12-13: `Qwen4-35B-A3B` (`v0.2.29-agx`) Fair Apples-to-Apples Showcase &amp; Track A/B Verification

Compiled JSON receipts (complete, zero missing cells): [results/2026-12-14/fair_bench_summary.json](results/2026-12-14/fair_bench_summary.json), [results/2026-12-13/stage5_final_receipts.json](results/2026-12-13/stage5_final_receipts.json), and [results/2026-12-13/qwen4_summary.json](results/2026-12-13/qwen4_summary.json). All 5 dual-theme `@2x` Bento visuals below combine the `2026-12-13/14` `Qwen4-35B-A3B` (`Pure c=16 512K`, `a754e3e24`, **Emerald**) campaign with the `2026-12-08/14` `Qwen3.8-Flash-Next` (`125B`, **Cyan**) flagship receipt using one locked 5-entity color palette (`AGX Qwen4 = Emerald`, `AGX Qwen3.8 = Cyan`, `Vanilla = Slate Gray`, `Cited BF16 = Amber`, `Cited ISTA = Violet`).

![Strata-AGX Dual-Model Welcome & Highlights Banner](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/strata_agx_welcome_highlights_dark.png#gh-dark-mode-only)![Strata-AGX Dual-Model Welcome & Highlights Banner](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/strata_agx_welcome_highlights_light.png#gh-light-mode-only)

![Prefill Scaling and Tail Latency: Qwen4-35B-A3B and Qwen3.8-Flash-Next](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_latency_dark.png#gh-dark-mode-only)![Prefill Scaling and Tail Latency: Qwen4-35B-A3B and Qwen3.8-Flash-Next](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_latency_light.png#gh-light-mode-only)

![Dual-Model Serving Goodput, Host VmRSS Footprint, Fairness, and BaseClone](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_goodput_and_footprint_dark.png#gh-dark-mode-only)![Dual-Model Serving Goodput, Host VmRSS Footprint, Fairness, and BaseClone](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_goodput_and_footprint_light.png#gh-light-mode-only)

![Cited Quantization Reference Anchor, Qwen4 Track A Parity, and Qwen3.8 Paired Equivalence](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/quality_anchor_and_paired_forest_dark.png#gh-dark-mode-only)![Cited Quantization Reference Anchor, Qwen4 Track A Parity, and Qwen3.8 Paired Equivalence](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/quality_anchor_and_paired_forest_light.png#gh-light-mode-only)

![Strata-AGX Dual-Model Frontier Capability Dashboard](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/frontier_capability_bento_dark.png#gh-dark-mode-only)![Strata-AGX Dual-Model Frontier Capability Dashboard](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/frontier_capability_bento_light.png#gh-light-mode-only)

### Track A: `Qwen4-35B-A3B` Head-to-Head (`Vanilla v0.2.29` vs. `Strata-AGX v0.2.29-agx`)

Measured on `4× NVIDIA RTX 4090` (`sm_89`, PCIe Gen4, `0` P2P) serving `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` + `mmproj-BF16` + `ngram-Q8_0`. **Primary serving comparator is Best Safe 320K Vanilla** (`1,867–2,194 MiB` free VRAM); matched Pure 512K Vanilla (`125–135 MiB` free, `HW FAIL`) is shown alongside for completeness.

| Workload / Suite | Vanilla `v0.2.29` (`c6957016d`, Best Safe 320K) | Vanilla `v0.2.29` (`c6957016d`, Pure 512K) | Strata-AGX (`decc11570`, Pure 512K) | Strata-AGX (`a754e3e24`, Pure 512K) | AGX (`a754e3e24`) vs. Best Safe 320K (vs. 512K) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **AIPerf W1 Goodput (`c=16`, `n=30`)** | 0.6283 QPS (43.33% SLO) | 0.3373 QPS (26.67% SLO) | 1.7457 QPS (86.67% SLO) | **2.4564 QPS (100.00% SLO)** | **3.91×** vs Safe 320K (**7.28×** vs 512K) |
| **AIPerf W1 Completed QPS (`c=16`)** | 1.4499 QPS | 1.2648 QPS | 2.0143 QPS | **2.4564 QPS** | **+69.4%** vs Safe 320K (**+94.2%** vs 512K) |
| **AIPerf W1 Output Throughput (`c=16`)** | 161.74 tok/s | 141.81 tok/s | 231.46 tok/s | **265.95 tok/s** | **+64.4%** vs Safe 320K (**+87.5%** vs 512K) |
| **AIPerf W1 TTFT p50 / p95 (`c=16`)** | 511.73 / 2,128.88 ms | 1,353.49 / 6,517.47 ms | 308.64 / 1,368.48 ms | **141.07 / 387.72 ms** | **-72.4% / -81.8%** vs Safe (**-89.6% / -94.1%** vs 512K) |
| **AIPerf W1 ITL p50 / p95 (`c=16`)** | 14.19 / 42.87 ms | 28.75 / 103.88 ms | 3.89 / 4.96 ms | **3.95 / 9.18 ms** | **-72.2% / -78.6%** vs Safe (**-86.3% / -91.2%** vs 512K) |
| **Cold Boot · Idle / Peak `VmRSS`** | 99.07 s · 61.25 / 64.41 GiB | 69.99 s · 13.71 / 34.63 GiB (HW FAIL) | Pre-boot gate | **39.38 s · 35.51 / 50.48 GiB** | **-60.3% boot (`2.52×`) · -42.0% idle / -21.6% peak RAM** |
| **Fairness 4D+4P &amp; BaseClone 16w 350K** | FAIL (`mpd=35.74`) · FAIL (`28.45 s`) | HW FAIL (`132 MiB` free) | Pre-gate | **PASS (`J=0.9976/0.9946`, `mpd=519.75`) · PASS (`10.54 s`)** | **14.5×** interactive MPD · **-93.0%** TTFT p95 |
| **Stateful Goodput W1 (`qps=0.5`, `n=24`)** | See AIPerf W1 `c=4` FAIL (`36.7%`) | HW FAIL (`125 MiB` free) | Pre-gate | **PASS (`95.83%` SLO, `23/24`, `0.4774 QPS`)** | `TTFT p50 = 134.25 ms · ITL p95 = 6.38 ms` |
| **Min Free VRAM &amp; HW Safety** | 1,867–2,194 MiB (PASS) | 125–135 MiB (**HW FAIL**) | 1,239 MiB (PASS) | **629–1,530 MiB (PASS)** | **Safe &ge; 600 MiB floor (`VmSwap=0`, `0` Xids)** |
| **`inspect_mrcr` (400K, matched `n = 96`)** | 86.32% (`95/96`) | Timed out (`0/96`) | 89.58% (`96/96`) | **87.50% (`96/96`)** | **+1.18 pp** vs Safe 320K (vs 512K Timeout) |
| **`inspect_livebench` (`n = 200`, `T = 0.0`)** | 86.50% (`200/200`) | 83.00% (`200/200`) | 87.00% (`200/200`) | **86.50% (`200/200`)** | **+0.00 pp** exact parity vs Safe (**+3.50 pp** vs 512K) |
| **`inspect_coding` (`HumanEval+`, `n = 164`)** | 79.27% (`164/164`) | 75.61% (`164/164`) | 80.49% (`164/164`) | **79.27% (`164/164`)** | **+0.00 pp** exact parity vs Safe (**+3.66 pp** vs 512K) |
| **`inspect_evals/gpqa_diamond` (`16K`, `n = 198`)** | 81.31% (`161/198`) | HW FAIL | Pre-16K cap | **82.83% (`164/198`)** | **+1.52 pp** vs Safe 320K (McNemar `p = 0.6636`) |
| **`inspect_bfcl` (`n = 5,051`)** | Not run on Vanilla | Not run on Vanilla | Pre-gate | **84.08% (`5,051/5,051`)** | Deterministic schema scorer |

### Matched 4-Arm `Qwen4-35B-A3B` Cold Prefill Curve (`4K–320K`, `c=1`, 3 reps, `0` cached tokens)

All four arms ran identically through the TLS gateway on `2026-12-14` (`fair_bench_summary.json`):

| Rung | Vanilla `v0.2.29` Safe 320K (`c6957016d`) | Vanilla `v0.2.29` Pure 512K (`HW FAIL`, 135 MiB) | Strata-AGX `a754e3e24` (`STRATA_QWEN4_*=0`) | Strata-AGX `a754e3e24` (`flags=1`, Prod) | AGX vs Safe 320K (vs `flags=0` / vs 512K) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`4K`** | 8,445.9 tok/s (`642.1 ms`) | 2,028.6 tok/s (`2.67 s`) | 8,143.8 tok/s (`666.1 ms`) | **14,278.7 tok/s** (`379.9 ms`) | **1.69×** (`1.75×` / `7.04×`) |
| **`8K`** | 11,935.7 tok/s (`904.8 ms`) | 2,664.8 tok/s (`4.05 s`) | 11,485.8 tok/s (`940.4 ms`) | **20,815.7 tok/s** (`518.8 ms`) | **1.74×** (`1.81×` / `7.81×`) |
| **`16K`** | 15,256.9 tok/s (`1,412.7 ms`) | 2,925.2 tok/s (`7.37 s`) | 15,560.1 tok/s (`1,385.3 ms`) | **26,943.6 tok/s** (`800.0 ms`) | **1.77×** (`1.73×` / `9.21×`) |
| **`64K`** | 19,099.0 tok/s (`4,506.3 ms`) | 3,295.7 tok/s (`26.11 s`) | 22,028.1 tok/s (`3,907.1 ms`) | **36,012.5 tok/s** (`2,389.9 ms`) | **1.89×** (`1.64×` / `10.93×`) |
| **`128K`** | 20,328.0 tok/s (`8,465.3 ms`) | 3,350.2 tok/s (`51.37 s`) | 22,903.4 tok/s (`7,513.5 ms`) | **36,191.0 tok/s** (`4,754.9 ms`) | **1.78×** (`1.58×` / `10.80×`) |
| **`256K`** | 17,721.3 tok/s (`19,418.1 ms`) | 3,397.9 tok/s (`101.27 s`) | 22,787.2 tok/s (`15,101.4 ms`) | **34,802.2 tok/s** (`9,887.8 ms`) | **1.96×** (`1.53×` / `10.24×`) |
| **`320K`** | 16,504.2 tok/s (`26,061.9 ms`) | 3,434.0 tok/s (`125.26 s`) | 22,193.2 tok/s (`19,381.3 ms`) | **33,153.2 tok/s** (`12,974.1 ms`) | **2.01×** (`1.49×` / `9.65×`) |

### Matched Decode Concurrency Ladder (`128`-tok &amp; `512`-tok) &amp; Block C Dual-Model Non-Regression (`a754e3e24`)

| Regime | Vanilla Safe 320K (`Qwen4`) | Vanilla Pure 512K (`Qwen4`, HW FAIL) | Strata-AGX `Qwen4` (`a754e3e24`) | AGX Q4 vs Safe 320K | Strata-AGX `Qwen3.8` (`build/strata`, Block C) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`128`-tok · `c=1`** | 147.67 tok/s | 87.73 tok/s | **186.04 tok/s** | **1.26×** | **127.59 tok/s** (`min_vram=1,008 MiB`) |
| **`128`-tok · `c=4`** | 338.19 tok/s | 202.27 tok/s | **434.16 tok/s** | **1.28×** | **356.55 tok/s** |
| **`128`-tok · `c=8`** | 514.19 tok/s | 409.64 tok/s | **1,326.34 tok/s** | **2.58×** | **749.58 tok/s** (`8`-slot cap) |
| **`128`-tok · `c=16`** | 711.77 tok/s | 518.46 tok/s | **1,359.07 tok/s** | **1.91×** | `8`-slot model (see `c=8` above) |
| **`512`-tok · `c=1`** | 177.96 tok/s | 125.11 tok/s | **297.05 tok/s** | **1.67×** | **173.01 tok/s** |
| **`512`-tok · `c=4`** | 530.00 tok/s | 366.18 tok/s | **974.28 tok/s** | **1.84×** | **502.04 tok/s** |
| **`512`-tok · `c=8`** | 882.57 tok/s | 640.28 tok/s | **1,567.08 tok/s** | **1.78×** | **888.47 tok/s** (`8`-slot cap) |
| **`512`-tok · `c=16`** | 1,387.91 tok/s | 858.72 tok/s | **2,339.53 tok/s** (`10`-run: `2,490.32`) | **1.69×** | `8`-slot model (see `c=8` above) |
| **Block C Prefill `8K / 64K / 256K`** | `11.9K / 19.1K / 17.7K` | `2.66K / 3.30K / 3.40K` | **`20.8K / 36.0K / 34.8K`** | **`1.74×–1.96×`** | **`10.68K / 16.89K / 14.77K tok/s`** (`58°C`, `1,021 MiB`) |
| **Suite A Parity &amp; BaseClone** | BaseClone FAIL (`28.5 s`) | HW FAIL (`132 MiB`) | **KL = 0.0 (`30/30`, `6/6`) · 5/5 behav · BaseClone PASS** | **PASS vs FAIL** | **KL = 0.0 (`30/30`, `6/6`) · BaseClone 4×100K PASS** |

> **Note on `agg_tok_s` vs. `steady_tok_s` (`itl_p50`):** Under MTP + n-gram/lookup speculative drafting (`--spec 4 --suffix-draft 3 --lookup-chain 3`), accepted multi-token drafts emit multiple tokens per SSE event; client `itl_p50` measures inter-SSE-event interval rather than single-token step time, so `agg_tok_s = total_completion_tokens / wall_s` can exceed `steady_tok_s = c / itl_p50` (e.g., `2,339.5` vs `1,927.5 tok/s` at `c=16` `512`-tok; `2,490.32` vs `1,934.59 tok/s` on the `10`-run gate).

### `Qwen4-35B-A3B` Matched Head-to-Head AIPerf `W1–W4 × c={4, 16}` Matrix (`2026-12-14`, `a754e3e24` vs. `Vanilla Safe 320K`)

Every row below compares **Strata-AGX `a754e3e24` (`Pure c=16 512K`)** directly against **Vanilla `v0.2.29` (`c6957016d`, Best Safe 320K)** on the exact same `2026-12-14` off-box AIPerf container (`0` HTTP 5xx, `VmSwap = 0`, `0` Xids). Note that `W4 (320K–400K)` uses an `80/20` warm-prefix cache profile (`94%+` reuse), and all `c=16` saturation regimes (`W3 c=16 = 16.7%` SLO, `W4 c=16 = 20.0%` SLO on AGX vs **`0.0%` SLO / `0.0000 QPS`** on Vanilla 320K) are disclosed transparently.

| Workload × Concurrency | AGX Goodput QPS (SLO) | Vanilla 320K Goodput QPS (SLO) | AGX vs. Vanilla Goodput | AGX Output tok/s (vs. Van) | AGX TTFT p50 / p95 (vs. Van p95) | AGX ITL p50 / p95 (vs. Van p95) | AGX Temp / Min VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `W1 × c=4` (16K) | **0.9697** (**100.0%**, 30/30) | 0.2354 (36.7%, 11/30) | **4.12×** | **116.97** (vs 73.63) | **134.6 / 465.4 ms** (vs 1,784.7) | **3.58 / 4.42 ms** (vs 22.95) | 42°C / 773 MiB |
| `W1 × c=16` (16K) | **1.6883** (**100.0%**, 30/30) | 0.8191 (43.3%, 13/30) | **2.06×** (`2026-12-13`: **3.91×**) | **207.19** (vs 208.86) | **134.9 / 351.0 ms** (vs 2,738.9) | **3.40 / 5.86 ms** (vs 48.44) | 52°C / 773 MiB |
| `W2 × c=4` (65K) | **0.8096** (**93.3%**, 28/30) | 0.0671 (20.0%, 6/30) | **12.06×** | **160.04** (vs 63.62) | **238.2 / 4,210.5 ms** (vs 11,100.8) | **4.31 / 8.14 ms** (vs 59.51) | 54°C / 773 MiB |
| `W2 × c=16` (65K) | **1.2877** (56.7%, 17/30) | 0.0000 (**0.0%**, 0/30) | **AGX PASS vs 0% Van** | **395.61** (vs 134.66) | **1,400.6 / 5,605.5 ms** (vs 20,459.1) | **8.18 / 21.66 ms** (vs 90.43) | 58°C / 773 MiB |
| `W3 × c=4` (131K) | **0.4138** (76.7%, 23/30) | 0.0462 (23.3%, 7/30) | **8.97×** | **111.18** (vs 36.30) | **648.0 / 16,187.2 ms** (vs 28,517.5) | **4.31 / 8.88 ms** (vs 123.66) | 59°C / 773 MiB |
| `W3 × c=16` (131K) | **0.1356** (16.7%, 5/30) | 0.0000 (**0.0%**, 0/30) | **AGX > 0% Van** | **188.77** (vs 44.57) | **12,281.9 / 29,978.8 ms** (vs 66,595.0) | **11.16 / 13.05 ms** (vs 341.77) | 62°C / 773 MiB |
| `W4 × c=4` (320K–400K warm) | **0.9205** (83.3%, 25/30) | 0.0303 (20.0%, 6/30) | **30.41×** | **130.59** (vs 25.95) | **550.9 / 14,518.5 ms** (vs 34,722.5) | **5.24 / 9.33 ms** (vs 310.59) | 63°C / 773 MiB |
| `W4 × c=16` (320K–400K warm) | **0.2152** (20.0%, 6/30) | 0.0000 (**0.0%**, 0/30) | **AGX > 0% Van** | **251.27** (vs 32.48) | **7,974.7 / 18,613.4 ms** (vs 105,726.1) | **11.47 / 18.77 ms** (vs 432.20) | 64°C / 771 MiB |

### Track B: Cross-Arm Reference Anchor &amp; Dual-Model Frontier Comparison

#### B1. Cited Quantization Anchor (`BF16` vs. `ISTA-DASLab Quant` vs. `Vanilla` vs. `Strata-AGX`, Matched Harnesses)

| Benchmark | Qwen4 BF16 (ISTA Card) | ISTA Qwen4 `IQ3_XXS` | Vanilla `v0.2.29` Qwen4 | Strata-AGX Qwen4 (`IQ3_XXS`) | Strata-AGX Qwen3.8 (`IQ3_S`) | Protocol &amp; Split Disclosure |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **AIME 2025** | 95.33% (10-run) | 95.00% (10-run) | See Q3.8 paired (`86.67%`) | **86.67%** (`T=0`, `n=30`) | **90.00%** (`T=0` · 98.89% 3-ep) | Cited: `xhigh` · AGX: `T=0.0` (`n=30`); Q3.8 BF16/ISTA: `100%` |
| **GPQA-Diamond (`16K` cap)** | 88.72% (`xhigh`) | 87.54% (`xhigh`) | **81.31%** (`161/198`, `16K`) | **82.83%** (`164/198`, `16K`) | **88.38%** (`175/198`, `16K`) | Identical `inspect_evals/gpqa_diamond` (`16K`, `0.25` res); Q4 vs Van McNemar `p=0.6636`. Matched tight `AA-GPQA`: **Q4 74.75% > Q3.8 72.22%** |
| **LiveCodeBench** | 70.86% (`v6`, 3-run) | 71.24% (`v6`, 3-run) | See Q3.8 `n=50` (`70.0%`) | **54.25%** (`Lite 400`, `T=0`) | **71.50%** (`Lite 400`, `T=0`) | Split disclosure: Cited = `v6` `xhigh`; AGX = `Code Gen Lite n=400` (`T=0`, `6144` tok); Q3.8 BF16 `v6`: `91.9%` |

#### B2. Dual-Model Frontier Scorecard (`Strata-AGX Qwen4-35B-A3B` vs. `Strata-AGX Qwen3.8-Flash-Next`)

| Domain | Strata-AGX `Qwen4-35B-A3B` (`IQ3_XXS`, 2026-12-13/14) | Strata-AGX `Qwen3.8-Flash-Next` (`IQ3_S`, 2026-12-08) | Matched-Formula Notes |
| --- | --- | --- | --- |
| **Harbor Terminal-Bench 2.0** | **83.33%** (`25/30` full suite, `94.45%` cache hit) · **`100.0%` (`10/10`)** on Q3.8's exact 10 tasks | **100.0%** (`10/10` 1h wall-bounded slice, `91.9%` cache hit) | Full Docker sandbox (`0` leaked containers); exact 10-task common tie (`10/10` vs `10/10`) |
| **Vision-5 (Multimodal)** | **83.97%** micro (`529/630`) · `84.62%` macro (MM-NIAH 98.75%, Hallusion 94.0%, OCRv2 81.33%, MathVista 76.0%, MMMU-Pro 73.0%) | **85.40%** micro (`538/630`) · `84.82%` macro (Hallusion 96.0%, OCRv2 84.67%, MM-NIAH 83.75%, MathVista 80.67%, MMMU-Pro 79.0%) | Real HF images attached (`mmproj` BF16), `0` truncations |
| **Long-Context (64K–400K)** | **82.01%** 6-suite macro (GraphWalks 99.0%, MRCR `n=96` 87.50% [`a754e3e24`], RULER 88.89%, BABILong 86.67%, NoLiMa 80.0%, LongBench v2 50.0%) | **73.00%** 6-suite macro (RULER 100.0%, GraphWalks 82.0%, BABILong 74.17%, MRCR 62.5%, LongBench v2 60.0%, NoLiMa 59.33%) | Identical 6-suite macro (+9.01 pp Q4 lead); zero-radix session lease + `O_DIRECT` NVMe |
| **Agentic &amp; Safety** | **70.33%** matched 5-suite macro (TB2 c10 100% [25/30 full 83.3% → 67.0%], AgentDojo 77.0% [3.5% ASR], MultiChallenge 72.67%, tau2 65.00%, SecCodeBench 37.0%) · XSTest 81.33% | **77.45%** matched 5-suite macro (TB2 100% 10/10, AgentDojo 83.0% [0.5% ASR], tau2 72.92%, MultiChallenge 71.33%, SecCodeBench 60.0%) · XSTest 85.33% | Identical 5-suite radar macro (offline judge `Ornith-1.5-35B-Q4_K_M`, `T=0.0`) |
| **Coding &amp; Reasoning** | **58.91%** 6-suite Code Exec (`HumanEval+` 79.27% [`a754e3e24`], MultiPL-E 86.88%, LCB Lite 54.25%, CRUXEval 54.75%, BigOBench 45.0%, Aider 33.33%) · BFCL-MT 98.67% · BFCL-5K 84.08% · GSM8K 96.8% · BBH 91.6% · LiveBench 86.50% · AA-5 70.35% | **69.33%** matched 6-suite Code Exec (**`HumanEval+` 93.29%**, MultiPL-E 93.75%, LCB Lite 71.50%, CRUXEval 52.75%, BigOBench 43.0%, Aider 61.67%) · BFCL-MT 97.33% · GSM8K 98.0% · BBH 76.0% · LiveBench 94.50% · AA-5 81.23% | Identical 6-suite `HumanEval+` formula on radar (`KL = 0.0` verified) |

---

## 2026-12-08: `Qwen3.8-Flash-Next` Serving Showdown, Quantization Anchor, Paired Equivalence &amp; Frontier Scorecard

Provenance manifests (`<5 KB` JSON `agx-provenance-manifest/v2`), `serving_summary.json`, `frontier_summary.json`, and primary cited sources (`agx-cited-sources/v2`) live in [results/2026-12-08/manifests/](results/2026-12-08/manifests/), [results/2026-12-08/serving_summary.json](results/2026-12-08/serving_summary.json), [results/2026-12-08/frontier_summary.json](results/2026-12-08/frontier_summary.json), and [results/2026-12-08/sources.json](results/2026-12-08/sources.json).

### 1. Serving Showdown (`Upstream Vanilla 58ee32277` vs. `Strata-AGX`)

Measured on `4× NVIDIA RTX 4090` (`sm_89`, `96 GiB` VRAM, PCIe Gen4, matched clocks `2580/2610/2520/2565` MHz SM / `11251` MHz Mem, `A1 → A2` `65K` temporal drift `+1.40%`).

| Workload / Metric | Upstream Vanilla (`58ee32277`) | Strata-AGX | Improvement |
| --- | ---: | ---: | ---: |
| Cold Prefill 4K (c=1) | 1,522.7 tok/s (2.77 s TTFT) | **7,937.1 tok/s** (0.53 s TTFT) | **5.21×** (-80.8% TTFT) |
| Cold Prefill 16K (c=1) | 2,381.6 tok/s (6.94 s TTFT) | **14,628.2 tok/s** (1.13 s TTFT) | **6.14×** (-83.7% TTFT) |
| Cold Prefill 65K (c=1) | 2,778.4 tok/s (23.64 s TTFT) | **17,902.2 tok/s** (3.67 s TTFT) | **6.44×** (-84.5% TTFT) |
| Cold Prefill 131K Peak (c=1) | 2,817.7 tok/s (46.56 s TTFT) | **18,252.3 tok/s** (7.19 s TTFT) | **6.48×** (-84.6% TTFT) |
| Cold Prefill 262K (c=1) | 2,754.8 tok/s (95.21 s TTFT) | **17,669.5 tok/s** (14.84 s TTFT) | **6.41×** (-84.4% TTFT) |
| Cold Prefill 320K (c=1) | 2,691.6 tok/s (121.79 s TTFT) | **14,892.9 tok/s** (22.03 s TTFT) | **5.53×** (-81.9% TTFT) |
| Off-Box AIPerf W1 Goodput (16K) | 0.0033 QPS (1% SLO) | **0.3716 QPS** (89% SLO) | **113.5×** |
| Off-Box AIPerf W1 TTFT p50 / p95 | 7,581 ms / 135,941 ms | **430 ms / 1,040 ms** | **17.6× / 130.7×** lower |
| Off-Box AIPerf W1 ITL p50 / p95 | 87.85 ms / 178.88 ms | **6.21 ms / 9.78 ms** | **14.2× / 18.3×** lower |
| Off-Box AIPerf W2 Goodput (65K) | Timed out (>600s) | **0.4215 QPS** (88% SLO) | **Strata-AGX PASS** |
| Off-Box AIPerf W3 Goodput (131K) | Timed out (>900s) | **0.1823 QPS** (41% SLO, 0 5xx) | **Strata-AGX PASS** |
| Off-Box AIPerf W4 Goodput (320K–400K) | Timed out (>900s) | **0.0270 QPS** (92% SLO) | **Strata-AGX PASS** |
| On-Box Goodput W1 (16K) | Saturated (0% SLO @ 0.05 QPS) | **0.7188 QPS** (100% SLO) | **Strata-AGX PASS** |
| On-Box Goodput W2 (65K) | Saturated (4.2% SLO @ 0.05 QPS) | **0.5312 QPS** (100% SLO) | **Strata-AGX PASS** |
| On-Box Goodput W3 / W4 (131K / 400K) | Timed out | **0.2500 / 0.0300 QPS** (95% SLO) | **Strata-AGX PASS** |
| Mixed-Priority Fairness (4D + 4P) | Timed out (>60s stall) | **285.27 tok/s** (11/11, J = 0.9964) | **Strata-AGX PASS** |
| BaseClone 8×65K / 4×100K (Follower p50) | Timed out (both) | **1,352.0 ms** (4.13×) / **960.8 ms** (8.30×) | **0 bleed · 1.0 recall** |
| Idle / Peak Host `VmRSS` (`VmSwap=0`) | 49.10 / 67.59 GiB | **14.53 / 28.62 GiB** | **-70.4% / -57.7%** |
| Cold Boot Time | 107.92 s | **82.79 s** | **-23.3% (1.30×)** |

### 2. Cited Quantization &amp; Reference Anchor

| Benchmark | Cited BF16 Reference | Cited ISTA `IQ3_S` | Vanilla (`IQ3_S`) | Strata-AGX (`IQ3_S`) | Protocol &amp; Split Disclosure |
| --- | ---: | ---: | ---: | ---: | --- |
| **GPQA-Diamond** | 91.7% (Qwen) · 91.92% (ISTA) | 92.93% | 87.88% [82.6, 91.7] | **88.38%** [83.2, 92.1] (91.08% 3-ep) | Aligned T=0.0 (n=198, 0.25 reserve) &amp; 3-ep T=0.7 |
| **AIME 2025** | 100.0% (ISTA BF16)† | 100.0% | 86.67% [70.3, 94.7] | **90.00%** [74.4, 96.5] (98.89% 3-ep) | Aligned T=0.0 (n=30) &amp; 3-ep T=0.7 |
| **LiveCodeBench** | 91.9% (Qwen v6) · 87.43% (ISTA v6) | 86.86% (v6) | 70.00% (n=50) | **80.00%** (n=50) · 71.50% (Lite 400) | Cited: v6 · Paired 12-05: n=50 · Full 12-07: Lite n=400 |

<sub>†Qwen's HF model card omits AIME 2025; ISTA-DASLab publishes matched BF16 (100.0%) and <code>IQ3_S</code> (100.0%) scores.</sub>

### 3. Paired Engine Intelligence Equivalence (9 Suites, n = 1,160)

Measured arms report 95% Wilson CIs, exact two-sided McNemar p, and Benjamini-Hochberg FDR q (0/768 length truncations across both arms on the 6 new paired suites despite 0.359×–0.905× AGX/Vanilla reasoning-token ratio).

| Suite | Common N | Vanilla (`58ee32277`, `IQ3_S`) | Strata-AGX (`IQ3_S`) | Delta | McNemar p / BH-FDR q |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPQA-Diamond (12-06, 0.25) | 198 | 87.88% [82.6, 91.7] | **88.38%** [83.2, 92.1] | +0.51 pp | p = 1.000 / q = 1.000 |
| AIME 2025 (12-06) | 30 | 86.67% [70.3, 94.7] | **90.00%** [74.4, 96.5] | +3.33 pp | p = 1.000 / q = 1.000 |
| HumanEval (12-06) | 164 | 96.34% [92.3, 98.3] | **98.17%** [94.8, 99.4] | +1.83 pp | p = 0.375 / q = 1.000 |
| GSM8K (12-08) | 200 | 96.50% [93.0, 98.3] | **98.00%** [95.0, 99.2] | +1.50 pp | p = 0.250 / q = 1.000 |
| BBH (12-08) | 200 | 74.50% [68.0, 80.0] | **76.00%** [69.6, 81.4] | +1.50 pp | p = 0.453 / q = 1.000 |
| BFCL Multi-Turn (12-08) | 150 | **98.67%** [95.3, 99.6] | 97.33% [93.3, 99.0] | -1.33 pp | p = 0.500 / q = 1.000 |
| MultiPL-E C++17 (12-08) | 160 | 93.12% [88.1, 96.1] | **93.75%** [88.9, 96.6] | +0.62 pp | p = 1.000 / q = 1.000 |
| LongBench v2 (12-08)† | 18 | 50.00% [29.0, 71.0] | **61.11%** [38.6, 79.7] | +11.11 pp | p = 0.625 / q = 1.000 |
| GraphWalks (12-08) | 40 | **100.00%** [91.2, 100.0] | **100.00%** [91.2, 100.0] | 0.00 pp | p = 1.000 / q = 1.000 |
| **Pooled (9 Suites)** | **1,160** | **90.17%** (1,046/1,160) | **91.21%** (1,058/1,160) | **+1.03 pp** | **p = 0.073 · 0/9 reg.** |

<sub>†Vanilla hit a 300s per-item timeout after 18/60 LongBench v2 samples; paired comparison uses exact n = 18 common support (Strata-AGX scored 60.0%, 120/200, on the full suite).</sub>

### 4. Multi-Domain Frontier &amp; Agentic Scorecard (Strata-AGX)

| Domain | Suites Covered | Score (95% Wilson CI) | Notes |
| --- | --- | --- | --- |
| **Vision-5** | HallusionBench 96.0%, OCRBench-v2 84.67%, MM-NIAH 83.75%, MathVista 80.67%, MMMU-Pro 79.0% | **85.40%** micro (538/630, [82.42%, 87.94%]) · 84.82% macro | Real HF images attached (`mmproj` BF16) |
| **Agentic &amp; Safety** | Terminal-Bench 2.0 10/10 (100%, 1h slice, CI [72.3%, 100%]), XSTest 85.33%, AgentDojo 83.0% (0.5% ASR), tau2-bench 72.92% Pass^1 (83.33% Pass@4), MultiChallenge 71.33%, SecCodeBench 60.0% | **77.45%** core macro (99.5% injection resistance) | 1h wall-bounded Harbor slice (10/30 tasks, 91.9% cache hit) · Ornith-35B offline judge |
| **Long-Context (64K–400K)** | RULER 100.0% (42/42), GraphWalks 82.0% full (100% paired), BABILong 74.17% (89/120), MRCR 62.5%, LongBench v2 60.0% full, NoLiMa 59.33% | **73.00%** domain macro (74.17% BABILong [65.67%, 81.16%]) | 0 truncations on BABILong |
| **Coding &amp; Reasoning (AA-5)** | AA-5 81.23%, HumanEval 98.17%, MultiPL-E C++ 93.75%, IFEval 88.35%, MATH-500 87.07% (e=3), MMLU-Pro 87.0%, LiveCodeBench Lite 71.5%, Aider Polyglot 61.67% (80.8% C++), CRUXEval 52.75%, BigOBench 43.0% | **81.23%** AA-5 macro · **70.14%** code-exec macro | Sandboxed Docker/g++ exec · 29/33 tracks BH-FDR >50% |
| **Sanitizers &amp; Parity** | 4-tool `compute-sanitizer`, `check_cuda_spills.py`, Suite A++, `layer1_parity` | **28/28 &amp; 68/68 PASS** · 0 spills · 2,000/2,000 (KL=0.0) · KL=0.0012 | 0 errors/hazards · 0 Xids · `VmSwap=0` |

<details>
<summary>Disclosures: unsupported Vanilla flags and gated benchmarks (HLE)</summary>

- **Unsupported Vanilla flags:** Upstream Vanilla (`58ee32277`) does not implement `9/56` production CLI flags, `162/225` `STRATA_*` env switches, or configurable `answer_room_reserve_frac` (`0.25` hardcoded vs `0.40` prod), and ran with `--kv-resident 294912 --conversation-cache-mib 16384` (`16` slots) vs `Strata-AGX` `--kv-resident 327680 --conversation-cache-mib 40960` (`24` slots; `18432 MiB` for `BaseClone 8×65K`) so neither arm swapped.
- **Humanity's Last Exam (`HLE`):** The upstream `cais/hle` dataset is gated on Hugging Face and is explicitly disclosed as skipped (`HF-gated`) in `results/2026-12-08/frontier_summary.json` rather than omitted silently or plotted on accuracy axes.

</details>

---

## Prior Verified Snapshots

### 2026-12-06: Paired Full-Split Parity & Multi-Epoch `inspect_evals` Scorecard

Provenance manifests (`<5 KB` JSON extracted via `publish_scorecard.py`) and cited external baselines are archived at [results/2026-12-06/manifests/](results/2026-12-06/manifests/) and [results/2026-12-06/sources.json](results/2026-12-06/sources.json).

### Paired Deterministic (`temp=0.0`, `epochs=1`, `seed=42`, `max_tokens=16384`) Full-Split McNemar Table

| Suite | Samples | Upstream Vanilla (`58ee32277`, `IQ3_S`) | `Strata-AGX` (`IQ3_S`) | Cited Native (`BF16`) | McNemar `p` / Notes |
| --- | --- | --- | --- | --- | --- |
| `aime2025` | `30` | `86.7%` | **`90.0%`** | — | `p=1.0000` (`+3.3` pts) |
| `humaneval` | `164` | `96.3%` | **`98.2%`** | — | `p=0.3750` (`+1.9` pts) |
| `gpqa_diamond` | `198` | `87.9%` (`32m34s`) | **`88.4%`** (`32m45s`) | **`91.7%`** | `p=1.0000` (**`+0.5` pts**, `0.25` reserve) |

*Note on `gpqa_diamond` (`answer_room_reserve_frac=0.25` vs `0.4`): With identical `0.25` `answer_room_reserve_frac` (`75%` think budget) and `--max-tokens 16384`, `Strata-AGX` scores `175/198` (`88.4%`, `n10=5, n01=4, p=1.0000`) vs. Vanilla's `174/198` (`87.9%`). Under the live serving recipe's `"answer_room_reserve_frac": 0.4` (`60%` think budget), `Strata-AGX` closed `</think>` at `~9,830` tokens and scored `172/198` (`86.9%`) `23%` faster (`25m01s`). Without the `16384` cap (`epochs=3, temp=0.7`), `Strata-AGX` scores `91.08%`.*

### 8-Suite `inspect_evals` (`epochs=3`, `temp=0.7`) & Track Gates

| Suite | Samples (`N×epochs`) | Accuracy | Stderr |
| --- | --- | --- | --- |
| `inspect_evals/gpqa_diamond` | `594` (`198×3`) | **`91.08%`** | `±1.84%` |
| `inspect_evals/aime2025` | `90` (`30×3`) | **`98.89%`** | `±1.11%` |
| `inspect_evals/humaneval` | `492` (`164×3`) | **`97.76%`** | `±0.92%` |
| `inspect_evals/mbpp` | `771` (`257×3`) | **`97.80%`** | `±0.71%` |
| `inspect_evals/gsm8k` | `1,500` (`500×3`) | **`98.00%`** | `±0.56%` |
| `inspect_evals/arc_challenge` | `1,500` (`500×3`) | **`98.20%`** | `±0.58%` |
| `inspect_evals/mmlu_pro` | `1,500` (`500×3`) | **`87.13%`** | `±1.36%` |
| `inspect_evals/bbh` | `1,500` (`500×3`) | **`90.40%`** | `±1.18%` |
| `agx_vision_track_task` | `10` (`10×1`) | **`90.0%`** | — |
| `agx_tier3_locodiff_task` | `20` (`20×1`) | **`80.0%`** | — |

![3-Way Parity: Upstream Vanilla vs Strata-AGX vs Cited Native BF16](assets/3way_parity_vanilla_vs_agx_vs_native.svg)

![Multi-Epoch Inspect Evals Scorecard](assets/inspect_evals_3epoch_scorecard.svg)

![Serving Throughput and TTFT p95 Latency](assets/serving_throughput_latency.svg)

---

## 2026-12-05: Frontier QA & Serving Hardening Scorecard

Verified end-to-end through the OpenAI-compatible gateway against `Qwen3.8-Flash-Next IQ3_S` (`4× RTX 4090`, `320K` resident KV pool, `512K` context):

### Quality & Reasoning Benchmarks (Inspect AI, Offline Pinned Datasets)

| Suite | Scope | Samples | Accuracy | Notes |
| --- | --- | --- | --- | --- |
| `agx_tier2_coding_and_schema_task` (`HumanEval+`) | Full split | `164 / 164` | **`93.29%`** | Deterministic execution scorer |
| `agx_tier2_livebench_reasoning_task` (`LiveBench/reasoning`) | Full split | `200 / 200` | **`94.50%`** | Deterministic exact-answer scorer |
| `agx_aa_gpqa_diamond_task` (`GPQA-Diamond`) | Full split | `198 / 198` | **`85.35%`** | Deterministic GPQA scorer (`169/198`; updated extractor) |
| `agx_tier2_bfcl_schema_task` (`BFCL`) | Bounded (`limit=50`) | `50 / 50` | **`100.0%`** | Strict tool-call JSON schema validation |
| `agx_aa_ifeval_task` (`IFEval`) | Bounded (`limit=100`) | `100 / 100` | **`96.0%`** | Deterministic instruction-following checks |
| `agx_tier2_mrcr_task` (`openai/mrcr`) | Bounded (`limit=20`) | `20 / 20` | **`95.0%`** | Multi-round coreference recall |
| `agx_aa_math500_task` (`MATH-500`) | Bounded (`limit=100`) | `100 / 100` | **`91.0%`** | Mathematical reasoning |
| `agx_aa_mmlu_pro_task` (`MMLU-Pro`) | Bounded (`limit=100`) | `100 / 100` | **`88.0%`** | 10-way multiple-choice reasoning |
| `agx_aa_livecodebench_task` (`LiveCodeBench`) | Bounded (`limit=50`) | `50 / 50` | **`80.0%`** | Code generation |
| `agx_aa_mbppplus_task` (`MBPP+`) | Bounded (`limit=100`) | `100 / 100` | **`78.0%`** | Deterministic execution scorer |

### 3-Way Parity: Upstream Vanilla (`58ee32277`) vs. `Strata-AGX` (`IQ3_S`) vs. Published Native

Apples-to-apples `--limit 50` comparison on identical `Qwen3.8-Flash-Next IQ3_S` + PLE weights through the OpenAI-compatible gateway:

| Suite (`limit=50`) | Upstream Vanilla (`58ee32277`, `IQ3_S`) | `Strata-AGX` (`IQ3_S`) | `Strata-AGX` vs. Vanilla | Published Native (BF16) |
| --- | --- | --- | --- | --- |
| `GPQA-Diamond` | `86.0%` (`43/50`) | **`88.0%`** (`44/50`, `85.35%` full `198`) | **`+2.0` pts** | `91.7%` |
| `LiveCodeBench` | `70.0%` (`35/50`) | **`80.0%`** (`40/50`) | **`+10.0` pts** | `91.9%` (v6) |
| `IFEval` | `98.0%` (`49/50`) | **`98.0%`** (`49/50`, `96.0%` at `100`) | **`0.0` pts (tie)** | — |

- **1-to-1 Greedy Logprob Parity (`parity_native_vs_agx.py --mode live --max-tokens 1`, `15` prompts vs. Vanilla `58ee32277`):** `top1_token_agreement = 1.0`, `mean_kl_divergence = 0.0`, `max_kl_divergence = 0.0`, `exact_text_match_rate = 1.0`, **`verdict = PASS`**.
- **Conclusion:** `Strata-AGX` does **not** regress model intelligence relative to upstream Vanilla `Strata` (`KL = 0.0` on greedy next-token distributions, `88.0%` vs. `86.0%` on `GPQA-50`, `98.0%` vs. `98.0%` on `IFEval-50`, and `80.0%` vs. `70.0%` on `LiveCodeBench-50`); the ~6–12 pt gap vs. published BF16 on `GPQA-Diamond` / `LiveCodeBench` is the **`IQ3_S` weight quantization tax**, not an engine regression.
- **Standard Off-the-Shelf Suite (`inspect-evals`):** `mf-agx-eval-offbox:py312` also supports `inspect eval inspect_evals/{gpqa_diamond,ifeval,mmlu_pro,math,humaneval,mbpp}` directly against the gateway (`--temperature 0.0 --seed 42`).

### Serving & Gateway Contract Gates

- **`agx_gateway_contract_gate.py --mode live`:** `8/8 PASS` (`server_5xx_count = 0`).
- **`agx_scheduler_fairness_gate.py --mode live` (`9c65862ca`, `STRATA_WARM_DELTA_CKPT_MIN=1024`):** **`11/11 PASS`** (`0` starvation, `0` leaks, `interactive_ttft_p95_ms = 940.66 ms` vs `<= 1500 ms` SLO, `pooled_interactive_itl_p95_ms = 34.69 ms`, `sd_homogeneous_tok_s = 314.20 tok/s`, `mpd_tok_s = 285.60 tok/s` vs `280.0` floor).
- **`aiperf_w1_w4_runner.py --mode live-docker --workload W1` (`n_steady=16`):** `0` HTTP 5xx, `completed_qps = 0.683`, `ttft_p50 = 261.6 ms`, `ttft_p95 = 925.6 ms`, `itl_p50 = 5.65 ms`, `itl_p95 = 9.30 ms`, `slo_attainment = 0.50`.

---

## 2026-12-02: Multi-Track Release (`v0.2.17-agx`, `320K` Shared Resident KV Pool)

Verified on `4× RTX 4090` (`sm_89`, `8×512K` max context with `320K` shared resident KV pool `--kv-resident 327680 --kv q4_0`, `Qwen3.8-Flash-Next IQ3_S`) with pure CUDA `12.4.131` (`0` disallowed `sm_89` register spills across engine/kernel static libs):

- **`SD_r262144` Concurrent Decode:** Clean-binary `745.07 tok/s` (`c=8` greedy) / `664.21 tok/s` (`c=8` sampled), and `209.39 tok/s` (`c=1`), `604.55 tok/s` (`c=4`), `723.84 tok/s` (`c=8`), `MPD` `263.21 / 11,431.9 tok/s` in the `320K` resident gate (`8/8` needles, `0` leaks, `0.0 MB` expert reads, min free VRAM `>= 918 MiB` across all 4 GPUs).
- **Interleaved `A1/B/A2` & Latency:** Optimized build beat both `A1` and `A2` baseline runs across all 6 `SD_r262144` cells (sampled: `+8.16% / +8.60% / +2.70%`; greedy: `+1.85% / +8.72% / +5.80%`), cut `burst65` `itl_p95` by `-50.8%` (`23.87 ms`) and `burst196` `itl_p95` by `-66.7%` (`6.95 ms`).
- **`BaseClone` & `400K` NVMe-Warm:** `BaseClone` ~`3×` faster (`16K` `3.03×` / `3.15×` `warm_c1`, `65K` `2.91×` / `2.69×` `warm_c1`); `400K` NVMe-warm TTFT `2,877–2,998 ms` interleaved A/B (`384.61 ms` RAM-warm TTFT).
- **Quality & Open Items:** Default-path `Suite A 16/16 PASS` (`KL_mean=0.00000`, `ΔPPL=+0.000%`), `QA-2 3,996/3,996` (`zh/ja/es/fr`, `top1=100.00%`, `KL_mean=0.000000`, `nonfinite=0`), `Challenge-20 20/20` (`100%`), `EvalPlus` 12-task subset `12/12` (`100%`), `Suite B` `think_greedy 24/24`, `think_sampled 72/72`, `Suite C 8/8`, `Suite D 8/8`, `Pillar 3 32/32`, `Pillar 6 8/8` (`256/256` deltas), `Pillar 7 24/24`, `QA-1 4/4` (`68` turns), `QA-3 3/3`. Open items tracked for follow-up: `Pillar 2` `104/120` and `nothink` `23/24`.

---

## 2026-12-02: NVMe Pre-Hydration, Base-Clone Cache & QA Verification

Verified on `4× RTX 4090` (`sm_89`, `8×512K` with `288K` shared resident KV pool, `Qwen3.8-Flash-Next IQ3_S`) with opt-in flags `STRATA_NVME_HYDRATE_PUSH=1`, `STRATA_NVME_PREHYDRATE_OVERLAP=1`, `STRATA_NVME_HYDRATE_THREADS=2`, and `STRATA_BASE_CLONE_CACHE=1`:

- **`Suite A` (NVMe/clone flags ON):** `16/16 PASS` vs. both `Strata-AGX` baseline and upstream Vanilla (`4,995` positions: `top1 = 100.00%`, `KL_mean = 0.00000`, `PPL = 4.069 +0.00%`).
- **`400K` NVMe-Warm TTFT (empty RAM post-restart):** `3,153.34 ms` (`-10.46%` / `1.12×` faster than `3,521.65 ms` baseline), `needle_ok = true`.
- **`<think>`-Stripped Turn-2 NVMe Survival (multi-stage checkpoint verification):** `65K` `3,929 -> 1,001.6 ms` (`3.92×`), `196K` `11,959 -> 638.7 ms` (`18.72×`), `400K` `30,264 -> 2,778.1 ms` (`10.89×`), `3/3` needles, `0` leaks.
- **`SD_r262144` (`c=1/4/8`):** `c=1` `156.17 tok/s`, `c=4` `511.59 tok/s` (`+3.15%`), `c=8` `672.84 tok/s` (`+2.07%`, `wall = 3.58 s`, `ttft_p50 = 842.29 ms`, `0` cold `262K` re-prefills).
- **`burst196`:** `338.55 turns/min` (`+5.6%` vs. `320.56`), `32/32`, `8/8` needles.
- **QA Level-Up (`QA-1` / `QA-2` / `QA-3`):**
  - `QA-1` (long-horizon tool-calling, `--max-tokens 2048`): `4/4` hidden tests PASS, `63/63` (`100.0%`) valid finishes, `0` HTTP/markup errors.
  - `QA-2` (multilingual `zh/ja/es/fr`): `3,996/3,996` offline `top1 = 100.00%`, `KL_mean = 0.000000`; `4/4` online PASS (`0` mojibake/loops).
  - `QA-3` (isolated NVMe crash recovery): `3/3` PASS (`<think>`-Turn-2 recall `797/797`, `SIGKILL` orphan sweep, corrupt-file cold fallback).

---

## 2026-12-01 — Upstream Vanilla (`58ee32277`) vs. `Strata-AGX` (`d18a4209d`) Full Showdown

### Tested Tuples & Build Configuration

| Field | Best-Configured Vanilla (`Niko1221/Strata`) | Best-Configured `Strata-AGX` |
| --- | --- | --- |
| **Commit SHA** | `58ee3227720629ff2e41d640165ebe89c880dfef` | `d18a4209d2480356e15067d0ff32003d0028f7cb` |
| **Binary SHA-256** | `0dd664dd8ba927421e969a3d219dca0caf02d2d2b4753fd11b564d59884cdc78` | `68eb38a355ca09f1d8e99b3653142a5052b1ac4903fac44387166137dfbeba0d` |
| **Config SHA-256** | `d70384c1e1b575981009fb2d747405f2eb6e2fd6ad74468359ae4f9faaff76dd` | `c3e15d090386cbce9136b5937403aa417bfcb96a41272eb6a8c95576b38ec249` |
| **Compiler / CUDA** | `g++-13` / CUDA `12.4.131` (`sm_86;sm_89`) | `g++-13` / CUDA `12.4.131` (`sm_86;sm_89`) |
| **Boot `VmRSS` / `MemAvail`** | `55,119,408 kB` (`52.57 GiB`) / `40,012,464 kB` (`38.16 GiB`) | `13,139,040 kB` (`12.53 GiB`) / `75,276,896 kB` (`71.79 GiB`) |
| **Boot `VmSwap` / `min_vram`** | `0 kB` / `1,340 MiB` (`CUDA3`) | `0 kB` / `2,590 MiB` (`CUDA3`) |
| **Resident Experts** | `24,576 / 24,576` (`7168 + 6656 + 6144 + 4608`) | `24,576 / 24,576` (`7168 + 6656 + 6144 + 4608`) |

**CMake Build Commands:**

```sh
# Arm 1: Upstream Vanilla (Niko1221/Strata @ 58ee32277)
cmake -S engine -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89" \
  -DCMAKE_CXX_COMPILER=g++-13 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=flash_next
cmake --build build -j

# Arm 2: Strata-AGX (@ d18a4209d)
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
  -DSTRATA_ENABLE_ADA_FP8=ON \
  -DSTRATA_ENABLE_FP8_EXPERIMENTAL=ON \
  -DSTRATA_MMQ_KQUANTS=ON \
  -DSTRATA_MMQ_TQ_OVERLAY=ON
cmake --build build -j
```

**Sanitized Launch Config — Arm 1 (Best Upstream Vanilla `58ee32277`, `64` upstream env vars + `48` config CLI flags / `51` total with `--serve --host --port`):**

```sh
STRATA_SPLIT_OWN=0 STRATA_QSA_ROWS=1 STRATA_GDN_TC=1 STRATA_GDN_TC_FUSE=0 \
STRATA_PF_FUSED_NT=256 STRATA_PF_BATCH=256 STRATA_PLE_COMPACT=1 STRATA_PLE_COPY_STREAM=1 \
STRATA_DEQUANT_SIDE=0 STRATA_SPEC_COUPLED=1 STRATA_SPEC_GUMBEL=1 STRATA_SPEC_WATCH=60 \
STRATA_SPLIT_MTP_BATCH=0 STRATA_KV_PREFETCH=1 STRATA_PREFILL_HELP=0 STRATA_ADMIT_SHORT_FIRST=2048 \
STRATA_ATTN_DAILY=0 STRATA_HC_UPMIX=1 STRATA_PROMPT_ATTN_IMMA=1 STRATA_BATCH_MTP=1 \
STRATA_PARK_ASYNC=1 STRATA_PIPED_MTP=3 STRATA_BATCH_SELF_COMMIT=0 STRATA_PIPED_READ_PIECE=4096 \
STRATA_BATCH_DECODE_SHARE=0.70 STRATA_PIPED_DECODE_MIN_MS=10 STRATA_PIPED_DECODE_MAX_MS=500 \
STRATA_CKPT_POOL=1 STRATA_CKPT_POOL_READY=8 STRATA_SLOT_CKPT_MOVE=1 STRATA_SLOT_COPY_DIRECT=1 \
STRATA_SLOT_COPY_BATCHSYNC=1 STRATA_PARALLEL_SOLO=0 STRATA_ADMIT_MERGE_FIRST=1 \
STRATA_PIPE_BYIELD_NODRAIN=1 STRATA_PIPED_CONCURRENT=1 STRATA_PF_FUSED=1 STRATA_QFUSE=1 \
STRATA_SELECT_TWO_PASS=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 \
STRATA_CKPT_ASYNC=0 STRATA_CKPT_VRAM_SLOTS=0 STRATA_CKPT_GATHER=0 STRATA_EMBED_VRAM=0 \
STRATA_PARK_SEGPOOL_MIB=2560 STRATA_COMMIT_BATCH=1 STRATA_GRAPH_PRIO=1 STRATA_LFUSE=1 \
STRATA_TOPK_SPLIT=0 STRATA_GU_SWIGLU=0 STRATA_ROPE_TABLE=0 STRATA_BATCH_SLOT_RUNS=1 \
STRATA_SLOT_CKPT_KV_DIRECT=1 STRATA_PIPED_LOOKUP=1 STRATA_SSD_KEEPALIVE=100 \
STRATA_ATTN_MERGE_V2=1 STRATA_GR_V3=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
STRATA_TOOL_MARKUP_RETRY=0 STRATA_HANDOFF_PIPE=4 STRATA_SMALL_UNR=3 STRATA_QIL=1 \
STRATA_MMVQ_IL_PF=1 STRATA_SELECT_LONG=1 \
./build/strata --serve --host 127.0.0.1 --port 8096 \
  --mmap-experts --pack <PACK_DIR> --native <MODEL_GGUF> --ple-gguf <PLE_GGUF> \
  --ple-io direct --ple-row-cache 16777216 --expert-cache auto --expert-profile <EXPERT_PROFILE> \
  --prefill 2048 --prefill-pipe 1 --spec 4 --mtp-max-t 4 --suffix-draft 3 --spec-min-p 0.50 \
  --mtp <MTP_DIR> --mtp-window 32768 --max-context 524288 --rope-scaling yarn --rope-scale 2.0 \
  --yarn-orig-ctx 262144 --kv-resident 294912 --kv q4_0 --layer-split 14,27,39 --split-device 3,2,1 \
  --trim-stage-weights --prompt-cache 12 --prompt-cache-spread --prompt-cache-root 2048 \
  --prompt-cache-every 8192 --conversation-cache-mib 16384 --conversation-cache-slots 16 \
  --conversation-cache-min-tokens 512 --conversation-cache-park-gain 128 \
  --conversation-cache-min-free-mib 16384 --vram-reserve-mib 200 --pcie-frac 0.85 \
  --short-read 2048 --pipeline-windows 1 --lookup-chain 3 --lookup-chain-min 3 --vision \
  --batch 8 --batch-groups auto --batch-mtp --vram-reserve-later-mib 0 --aux-cpus 1-7,17-23 \
  --mtp-q4 all --mtp-draft-vocab <DRAFT_VOCAB>
```

**Sanitized Launch Config — Arm 2 (Best `Strata-AGX` `d18a4209d`, `187` env vars + `56` config CLI flags / `59` total with `--serve --host --port`):**

```sh
STRATA_SPLIT_OWN=0 STRATA_QSA_ROWS=1 STRATA_GDN_TC=1 STRATA_GDN_TC_FUSE=0 \
STRATA_PF_FUSED_NT=256 STRATA_PF_BATCH=256 STRATA_PLE_COMPACT=1 STRATA_PLE_COPY_STREAM=1 \
STRATA_DEQUANT_SIDE=0 STRATA_SPEC_COUPLED=1 STRATA_SPEC_GUMBEL=1 STRATA_SPEC_WATCH=60 \
STRATA_SPLIT_MTP_BATCH=0 STRATA_KV_PREFETCH=1 STRATA_PREFILL_HELP=0 STRATA_ADMIT_SHORT_FIRST=2048 \
STRATA_ATTN_DAILY=0 STRATA_HC_UPMIX=1 STRATA_PROMPT_ATTN_IMMA=1 STRATA_BATCH_MTP=1 \
STRATA_PARK_ASYNC=1 STRATA_PIPED_MTP=3 STRATA_BATCH_SELF_COMMIT=0 STRATA_PIPED_READ_PIECE=4096 \
STRATA_BATCH_DECODE_SHARE=0.70 STRATA_PIPED_DECODE_MIN_MS=10 STRATA_PIPED_DECODE_MAX_MS=500 \
STRATA_CKPT_POOL=1 STRATA_CKPT_POOL_READY=8 STRATA_SLOT_CKPT_MOVE=1 STRATA_SLOT_COPY_DIRECT=1 \
STRATA_SLOT_COPY_BATCHSYNC=1 STRATA_PARALLEL_SOLO=0 STRATA_DISTRIBUTED_MTP=0 \
STRATA_ADMIT_MERGE_FIRST=1 STRATA_PIPE_BYIELD_NODRAIN=1 STRATA_PIPED_CONCURRENT=1 \
STRATA_DYNAMIC_PREFILL=1 STRATA_HANDOFF_FP8=0 STRATA_LM_HEAD_FP8=0 STRATA_QSA_TAU_PRUNE=0 \
STRATA_ZERO_DRAM_SAMPLER=0 STRATA_PF_FP8_FUSED_AMAX=0 STRATA_PF_FUSED=1 \
STRATA_HANDOFF_FP8_ASYNC=0 STRATA_PF_FP8_PER_TOKEN=1 STRATA_BATCH_DOORBELL=1 STRATA_QFUSE=1 \
STRATA_SELECT_TWO_PASS=1 STRATA_SHORT_READ_MAX=32 STRATA_SKIP_REDUNDANT_MAIN_PARK=1 \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 STRATA_SKIP_REDUNDANT_SLOT_PARK=1 \
STRATA_BATCH_MTP_MODE=shared STRATA_GROUP_SPREAD_MTP=1 STRATA_QSA_SLOT_RESOLVE=1 \
STRATA_MTP_KEPT_ROUND=1 STRATA_MTP_P2P_STREAM=1 STRATA_DELTA_ADMIT=1 \
STRATA_KV_PARTIAL_INVALIDATE=1 STRATA_READ_WIN_MAX_T=0 STRATA_MTP_FUSED_CHAIN=1 \
STRATA_CKPT_ASYNC=0 STRATA_CKPT_VRAM_SLOTS=0 STRATA_CKPT_GATHER=0 STRATA_PF_FP8_PAIR_TICKET=1 \
STRATA_WARM_DELTA_CKPT_MIN=2048 STRATA_MTP_FUSED_CHAIN_COUPLED=1 STRATA_BATCH_GRAPH_CAP=64 \
STRATA_SKIP_SMALL_GAIN_PARK=1 STRATA_CONV_MADV_DONTNEED=1 STRATA_CONV_NO_MLOCK=1 \
STRATA_QSA_HALVE_SM89=1 STRATA_L2_PERSIST=1 STRATA_SKIP_SHORT_PARK_MAX=2048 \
STRATA_BYIELD_SUBCHUNK=1024 STRATA_PREFILL_SMALL_T_RESIDENT=1 STRATA_BINARY_IPC=1 \
STRATA_EMBED_VRAM=0 STRATA_CONVERSATION_CACHE_DIR=<CONV_CACHE_DIR> STRATA_SAMPLER_BATCH_ROWS=1 \
STRATA_PARK_STAGE_THREADS=1 STRATA_TOPK_ACTIVE_SM89=1 STRATA_KV_STREAM_WIDE=1 \
STRATA_PARK_SEGPOOL_MIB=2560 STRATA_KV_STAGE_SEL_GPU=1 STRATA_SAMPLER_ASYNC=1 \
STRATA_GDN_NORM_QFUSE=1 STRATA_GDN_CONV_GROUPS=1 STRATA_CONC_SUBCHUNK=512 \
STRATA_PREFILL_LOW_PRIO=1 STRATA_PARK_STAGE_POOL=1 STRATA_MLOCK_CODE=1 \
STRATA_DROP_STARTUP_MMAP=1 STRATA_COMMIT_BATCH=1 STRATA_GRAPH_PRIO=1 STRATA_LFUSE=1 \
STRATA_PF_FP8_MIN_T=128 STRATA_PF_FUSED_PER_FORMAT_OCC=1 STRATA_QSA_PROMPT_ATTN_SHARED_KV=1 \
STRATA_PIPED_READ_LEAD_IN_MIN_TOKENS=512 STRATA_CONV_JEMALLOC_PURGE=1 STRATA_CONV_NOHUGEPAGE=1 \
STRATA_MSG_PREFIX_CACHE=2 STRATA_PF_FP8_PAD_SMALL_T=1 STRATA_PF_SMALL_T_RUN=1 \
STRATA_SLOT_COPY_STREAM_SYNC=1 STRATA_ASYNC_STAGE_WAIT=1 STRATA_PF_SMALL_T_RESIDENT_STAGED=1 \
STRATA_PF_RESIDENT_SMALL_T=1 STRATA_PF_FP8_SMALL_T_REUSE=0 STRATA_READ_WIN_NO_HEAD=0 \
STRATA_SLOT_PROMPT_CACHE=4 STRATA_CONV_CACHE_MEM_FLOOR=1 STRATA_STRICT_SESSION_LEASE=1 \
STRATA_TOPK_SPLIT=0 STRATA_PIPED_SUFFIX=0 STRATA_GDN_QKVZ=0 STRATA_GU_SWIGLU=0 \
STRATA_SESSION_HASH=1 STRATA_ROPE_TABLE=0 STRATA_QSA_IDX_FP16=1 STRATA_KV_HOST_LAZY=1 \
STRATA_KV_RESOLVE_BATCH=1 STRATA_IPC_DELTA=1 STRATA_KV_STAGE_LAZY=1 \
STRATA_PROMPT_ATTN_SPLIT_KV=1 STRATA_PICK_SLOT_GROUP_SPREAD=1 STRATA_DROP_GGUF_PAGECACHE=1 \
STRATA_TOK_OFFLOAD_WORKERS=2 STRATA_BATCH_SLOT_RUNS=1 STRATA_SLOT_CKPT_KV_DIRECT=1 \
STRATA_ADMIT_FIFO=0 STRATA_THP_DISABLE=1 STRATA_PIPED_LOOKUP=1 STRATA_SSD_KEEPALIVE=100 \
STRATA_VISION_LAZY=1 STRATA_VISION_IDLE_S=300 STRATA_KV_HOST_TRIM_IDLE=0 \
STRATA_KV_HOST_TRIM_MAIN=0 STRATA_ATTN_MERGE_V2=1 STRATA_LM_HEAD_FP8_FAST=0 \
STRATA_MTP_Q4_SHARED=1 STRATA_QSA_ROWS_RUNS=1 STRATA_ATTN_NOSPLIT_MIN_CHUNKS=64 \
STRATA_MTP_PAIR_T2=1 STRATA_QSA_ATTN_FAST=1 STRATA_GR_V3=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
STRATA_PF_W8_CACHE=1 STRATA_TOOL_MARKUP_RETRY=0 STRATA_BOOT_WEIGHT_CRC=1 \
STRATA_HANDOFF_PIPE=4 STRATA_SMALL_UNR=3 STRATA_PF_W8_CACHE_MIB=768 STRATA_PF_W8_PER_ROW=1 \
STRATA_PF_W8_SIZE_PRIORITY=1 STRATA_PF_W8_MIN_WEIGHT_MIB=8 STRATA_HANDOFF_BF16=1 \
STRATA_HANDOFF_PACK_ASYNC=1 STRATA_QIL=1 STRATA_MMVQ_IL_89_WIDE=1 STRATA_MMVQ_IL_PF=1 \
STRATA_SELECT_LONG=1 STRATA_BATCH_HANDOFF=0 STRATA_MTP_PAIR_T2_COUPLED=1 \
STRATA_PF_HCDOWN_CUDA=1 STRATA_BATCH_ADMIT=1 STRATA_BATCH_ADMIT_WAKE=1 \
STRATA_PF_FP8_PAD_ALIGN16=1 STRATA_LM_STAGE_R_VRAM=1 STRATA_LM_RESIDENT_GPU_GROUP=1 \
STRATA_PARALLEL_STAGE_PARK=1 STRATA_LM_BATCH_DENSE_PROJS=1 STRATA_GRAPH_KEY_COLLAPSE=1 \
STRATA_GRAPH_S_TIERS=0 STRATA_PAIR_CHAIN_CTRL=1 STRATA_CONV_CKPT_POOL=1 \
STRATA_SUFFIX_EPOCH_TABLE=1 STRATA_NVME_BIN_TOKENS=1 STRATA_LM_HANDOFF_BF16=1 \
STRATA_MTP_T2_BATCH_KERNELS=1 STRATA_VERIFY_HETERO_BATCH=1 STRATA_GR_SMEM_SWIZZLE=1 \
STRATA_PF_FUSE_GATE_ATTN=1 STRATA_KV_PARK_RING=1 STRATA_HTTP_KEEPALIVE=1 \
./build/strata --serve --host 127.0.0.1 --port 8096 \
  --mmap-experts --pack <PACK_DIR> --native <MODEL_GGUF> --ple-gguf <PLE_GGUF> \
  --ple-io direct --ple-row-cache 16777216 --expert-cache auto --expert-profile <EXPERT_PROFILE> \
  --prefill 2048 --prefill-pipe 1 --spec 4 --mtp-max-t 4 --suffix-draft 3 --spec-min-p 0.50 \
  --mtp <MTP_DIR> --max-context 524288 --rope-scaling yarn --rope-scale 2.0 \
  --yarn-orig-ctx 262144 --kv-resident 294912 --kv q4_0 --layer-split 14,27,39 --split-device 3,2,1 \
  --trim-stage-weights --prompt-cache 12 --prompt-cache-spread --prompt-cache-root 2048 \
  --prompt-cache-every 8192 --conversation-cache-mib 40960 --conversation-cache-slots 24 \
  --conversation-cache-min-tokens 512 --conversation-cache-park-gain 128 \
  --conversation-cache-min-free-mib 16384 --vram-reserve-mib 200 --pcie-frac 0.85 \
  --short-read 2048 --pipeline-windows 1 --lookup-chain 3 --lookup-chain-min 3 --vision \
  --batch 8 --batch-groups auto --batch-mtp --vram-reserve-later-mib 0 \
  --resident-experts-only --prefill-slim-workspace --skip-redundant-park --aux-cpus 1-7,17-23 \
  --share-batch-rope --no-solo-buffers --parallel-stage-checkpoints --batch-mtp-mode shared \
  --concurrent-prefill --group-spread-mtp --mtp-q4 all --mtp-draft-vocab <DRAFT_VOCAB>
```

*(Note: `STRATA_GRAPH_KEY_COLLAPSE=1`, `STRATA_PAIR_CHAIN_CTRL=1`, `STRATA_CONV_CKPT_POOL=1`, `STRATA_SUFFIX_EPOCH_TABLE=1`, `STRATA_NVME_BIN_TOKENS=1`, `STRATA_LM_HANDOFF_BF16=1`, `STRATA_MTP_T2_BATCH_KERNELS=1`, `STRATA_VERIFY_HETERO_BATCH=1`, `STRATA_GR_SMEM_SWIZZLE=1`, `STRATA_PF_FUSE_GATE_ATTN=1`, and `STRATA_KV_PARK_RING=1` capture the opt-in scheduler, kernel, and NVMe streaming additions over `8b162d96c1`.)*

### Raw Showdown Metrics (`2026-12-01`)

| Benchmark | Metric | Best Vanilla (`58ee32277`) | Best `Strata-AGX` (`d18a4209d`) | Delta / Speedup |
| --- | --- | --- | --- | --- |
| **`burst65` (`8×65K`, 6 turns)** | `turns_per_min` (`total_burst_wall_s`) | `39.81` (`72.352 s`) | **`396.26`** (`7.268 s`) | **`9.95×`** faster |
| `burst65` (`8×65K`, 6 turns) | Warm TTFT `p50` / `p95` / `mean` / `max` | `2,723.11` / `7,488.07` / `3,199.58` / `12,789.93 ms` | **`420.08` / `575.12` / `398.97` / `597.68 ms`** | **`-84.6%`** p50 / **`-92.3%`** p95 |
| `burst65` (`8×65K`, 6 turns) | Cold TTFT `p50` (`cold_prefill_tok_s_mean`) | `23,404.99 ms` (`2,801.20 tok/s`) | **`3,820.88 ms`** (`16,949.57 tok/s`) | **`6.13×`** faster (`6.05×` prefill) |
| `burst65` (`8×65K`, 6 turns) | `agg_decode_tok_s` (`per_turn p50 / mean`) | `40.54 tok/s` (`9.15 / 22.78`) | **`367.50 tok/s`** (`116.26 / 125.59`) | **`9.07×`** faster |
| `burst65` (`8×65K`, 6 turns) | `delta_read_tok_s p50` / `eff_prompt_tok_s p50` | `77.29` / `24,481.71 tok/s` | **`558.47`** / **`158,513.82 tok/s`** | **`7.23×`** / **`6.47×`** |
| `burst65` (`8×65K`, 6 turns) | `park_65k p50` (`from slot` log) | `380.60 ms` (`n=11`) | **`92.85 ms`** (`n=6`) | **`4.10×`** faster (`-75.6%`) |
| `burst65` (`8×65K`, 6 turns) | Needles / Leaks / `min_vram_free_mib` / Xids | `8/8` / `0` / `1,048 MiB` / `0` | **`8/8` / `0` / `1,640 MiB` / `0`** | Parity (`+592 MiB` VRAM) |
| **`burst196` (`8×196K`, 4 turns)** | `turns_per_min` (`total_burst_wall_s`) | `3.4` (`564.949 s`) | **`379.94`** (`5.053 s`) | **`111.7×`** faster |
| `burst196` (`8×196K`, 4 turns) | Warm TTFT `p50` / `p95` / `mean` / `max` | `115,927.10` / `400,700.75` / `126,704.23` / `450,295.63 ms` | **`521.74` / `556.19` / `445.16` / `564.51 ms`** | **`222.2×`** p50 / **`720.4×`** p95 |
| `burst196` (`8×196K`, 4 turns) | Cold TTFT `p50` (`cold_prefill_tok_s_mean`) | `69,729.21 ms` (`2,823.85 tok/s`) | **`11,105.58 ms`** (`17,683.74 tok/s`) | **`6.28×`** faster (`6.26×` prefill) |
| `burst196` (`8×196K`, 4 turns) | `agg_decode_tok_s` (`per_turn p50 / mean`) | `3.79 tok/s` (`9.37 / 14.97`) | **`313.25 tok/s`** (`109.33 / 128.25`) | **`82.7×`** faster |
| `burst196` (`8×196K`, 4 turns) | `delta_read_tok_s p50` / `eff_prompt_tok_s p50` | `2.79` / `1,821.17 tok/s` | **`471.77`** / **`378,149.61 tok/s`** | **`169.1×`** / **`207.6×`** |
| `burst196` (`8×196K`, 4 turns) | Needles / Leaks / `min_vram_free_mib` / Xids | `8/8` / `0` / `958 MiB` / `0` | **`8/8` / `0` / `1,636 MiB` / `0`** | Parity (`+678 MiB` VRAM) |
| **`fg262` (`8×262K`)** | `hydration_agg_tok_s` | `2,741.97 tok/s` | **`17,553.94 tok/s`** | **`6.40×`** faster |
| `fg262` (`SD_r262144_c1`) | `agg_decode` (`wall_tok_s`) / `ttft_p50` / `itl_p95` | `153.75` (`1.98`) / `95,063.6 ms` / `16.01 ms` | **`152.53`** (`133.89`) / **`171.89 ms`** / **`15.76 ms`** | **`67.6×`** wall tok/s / **`553.0×`** TTFT |
| `fg262` (`SD_r262144_c4`) | `agg_decode` (`wall_tok_s`) / `ttft_p50` / `itl_p95` | `135.89` (`2.58`) / `195,765.9 ms` / `19.76 ms` | **`530.18`** (`413.16`) / **`290.95 ms`** / **`18.72 ms`** | **`3.90×`** decode / **`672.9×`** TTFT |
| `fg262` (`SD_r262144_c8`) | `agg_decode` (`wall_tok_s`) / `ttft_p50` / `itl_p95` | `168.25` (`2.55`) / `249,336.7 ms` / `23.96 ms` | **`625.41`** (`432.82`) / **`622.43 ms`** / **`45.59 ms`** | **`3.72×`** decode / **`400.6×`** TTFT |
| `fg262` (`MPD_a65536_4D_4P`) | `decode_during_pf` / `p_prefill` / `p_ttft_p50` / `itl_p95` | `99.74` / `1,763.65 tok/s` / `23,680.37 ms` / `31.45 ms` | **`261.13` / `11,127.68 tok/s` / `3,749.65 ms` / `46.17 ms`** | **`2.62×`** decode / **`6.31×`** prefill |
| `fg262` (`park_262k p50`) | `conversation_kv_save` (`from slot` log) | `1,110.80 ms` (`n=27`) | **`282.45 ms`** (`n=8`) | **`3.93×`** faster (`-74.6%`) |
| `fg262` (`NEEDLE_GATE`) | Needles / Leaks / `min_vram_free_mib` / Xids | `8/8` / `0` / `1,076 MiB` / `0` | **`8/8` / `0` / `1,630 MiB` / `0`** | Parity (`+554 MiB` VRAM) |
| **`400K` Needle (isolated)** | Cold `401,600` tok (`elapsed_s` / `prompt_tok_s` / `min_vram`) | `150.10 s` / `2,682.1 tok/s` / `1,222 MiB` (`Exact`) | **`33.00 s` / `13,320.4 tok/s` / `1,418 MiB`** (`Exact`) | **`4.55×`** faster (`4.97×` prefill) |
| `400K` Needle (isolated) | Warm (`elapsed_s` / `min_vram`) + `post400k_smoke900` | `0.37 s` / `1,218 MiB` + `100%/0%/100%` (`21.58 s`) | **`0.46 s` / `1,418 MiB`** + `100%/0%/100%` (`7.66 s`) | **`2.82×`** faster post-400K smoke |
| **`Challenge-20` (`c=4`)** | Pass rate (`curated_12` / `new_8` / `trunc` / `syntax_err`) | `19/20` (`95.0%`, `11/12`, `8/8`, `0`, `0`; failed `py_11`) | **`20/20`** (`100.0%`, `12/12`, `8/8`, `0`, `0`) | Parity (`20/20` vs `19/20`) |
| **`EvalPlus` 12-task subset (`Pillar 4`)** | `evalplus` (`12`) / `trajectories` (`4`) / `schema_errors` | `12/12` / `4/4` / `0` (`strict_schema=PASS`) | **`12/12` / `4/4` / `0`** (`strict_schema=PASS`) | `100%` parity |

**Hardware & Telemetry Floor (`2026-12-01`):** `0` new NVIDIA Xids during benchmark sweeps on both arms; `max_gpu_temp_c <= 58°C` (board sensor `<= 48.0°C`); `0` cross-session leaks; `463` total allowlisted `sm_89` spills reported on `Strata-AGX` binary vs `504` on Vanilla (`0` disallowed in `tools/check_cuda_spills.py` across `libstrata_kernels.a`, `libstrata_core.a`, `libstrata_engine.a`). Note: Because lazy host KV staging frees `40.04 GiB` of idle boot RSS on this `91 GiB` host, Arm 2 configures `--conversation-cache-mib 40960` (`24` slots) while Arm 1 is capped at `16384` (`16` slots) to stay within physical RAM without swapping.

---

## 2026-11-30 — `8b162d96c1` (`Track 1 + 2A + 2B + 2D + P0 Stability + 2C-v3`)

Active opt-in flags on top of `68a82a3d6` (`STRATA_BATCH_ADMIT_WAKE=1` + `49,281`-token draft vocab):
- `STRATA_PF_FP8_PAD_ALIGN16=1` (16-aligned `Gemm::fp8` `T_pad` + tail/lifecycle guards)
- `STRATA_LM_STAGE_R_VRAM=1` (interior stage residuals in VRAM)
- `STRATA_LM_RESIDENT_GPU_GROUP=1` (GPU-grouped MoE in `layer-major`)
- `STRATA_PARALLEL_STAGE_PARK=1` + `STRATA_GRAPH_PRIO=1` (4-GPU parallel park/restore + mixed-priority-gated graph prio)
- `STRATA_LM_BATCH_DENSE_PROJS=1` (batched LM dense projs, ragged GDN `864 -> 144` launches, pair-scheduled `run_batch_slots` `max_super`)

**Measured Performance & Quality:**
- **`burst65` (2 runs/arm):** `423.15` turns/min (`+3.3%` vs `A1/A2`), warm TTFT `427.28 ms` p50 / `560.07 ms` p95, `agg_dec` `318.83 tok/s`, `16/16` needles, `0` leaks.
- **`burst196` (2 runs/arm):** `386.62` turns/min (`+14.9%` vs `A1/A2`), warm TTFT `390.54 ms` p50 / `585.71 ms` p95 (`-14.4%` p95 vs `A1/A2`), `16/16` needles, `0` leaks.
- **Barrier-synchronized `cohort_65k` (`A1 / B / A2`):** `BADMIT batch_p50` `-6.9%` to `-25.3%` (`n=7 d=64`: `190.4/191.9 -> 142.8 ms`; `n=7 d=128`: `233.4/233.0 -> 192.8 ms`; `n=8 d=64`: `197.2/196.9 -> 148.4 ms`), `ttft_p50` `-6.6%` to `-24.1%`, `lm_supers` `7->4` / `8->4`, `100%` `R` in VRAM.
- **`fast_gate_262k`:** `SD_r262144_c4` `536.95`–`559.11 tok/s`, `SD_r262144_c8` `482.47 tok/s`, `MPD_a65536_4D_4P` `266.78 tok/s` decode during prefill, `NEEDLE 4/4` (`c=4`) & `8/8` (`c=8`), `min_vram_free >= 1304 MiB`, `0` leaks, `0` new Xids.
- **Quality & Safety:** `Suite A 16/16 PASS` (`top1=100.00%`, `KL_mean=0.00000`, `KL_max=0.00000`, `delta_ppl=+0.000%`), `Challenge-20 c=4` `19/20 (95.0%)` (`new_8=8/8`, `0` compile errors), `lm_kernels_parity 5/5` (`max_abs=0.00e+00`), `compute-sanitizer memcheck` `0` errors, `check_cuda_spills.py` `0` disallowed.

---

## 2026-11-29 — `68a82a3d6` / `f062f6ca` (`STRATA_BATCH_ADMIT_WAKE=1` + EN+AR Draft Vocab)

`--mtp-draft-vocab` (`49,281` tokens), `answer_room_reserve_frac=0.40`, `--conversation-cache-mib 40960 --conversation-cache-slots 24`, plus `STRATA_BATCH_ADMIT_WAKE=1`:
- **`burst65`:** `439.41 ms` warm TTFT p50, `8/8` needles, `0` leaks, `0` Xids.
- **`burst196`:** `492.09 ms` warm TTFT p50, `8/8` needles, `0` leaks, `0` Xids.
- **`SD_r262144_c4`:** `350.47 ms` (`522.76 tok/s` agg_dec in Gate 0).
- **400K Deep Context Needle:** Exact match `26.97 s` cold / `0.42 s` warm (`401,600` tokens, `988 MiB` min free VRAM).
- **Quality & Parity:** `Suite A 5/5` (`KL_mean 0.00000`, `dPPL +0.000%`, `0` nonfinite) · `Suite B 100%` think-greedy / `98.61%` sampled / `95.83%` nothink · `Suite C 16/16` coding, `12/12` tools, `23/23` repo, `36/36` long-ctx · `Suite D 8/8` · `Challenge-20 20/20` · `EvalPlus 12/12` · `native_expert_parity 0/4,915,200` bits differ · `0` Xids.

---

## 2026-11-27 — `4573e5df` (Protocol Batch Admission & SM89 Kernels)

`STRATA_BATCH_ADMIT=1`, `STRATA_MTP_PAIR_T2_COUPLED=1`, `STRATA_PF_HCDOWN_CUDA=1`:
- **`burst65` (`c=8`):** warm TTFT p50 `565.63 ms` (`320.76` TPM, `297.15` agg_dec, `8/8` needles; post-drain-fix `371.82` TPM, `575.14 ms` warm mean / `686.83 ms` p50 / `833.01 ms` p95, `8/8` needles vs `947.61`–`1196.11 ms` `A1`/`A2`), cold p50 `3598.93`–`3608.32 ms`.
- **`burst196` (`c=8`):** warm TTFT p50 `815.32 ms` (`310.20` TPM, `1157.24 ms` p95, `8/8` needles vs `1240.45`–`1423.32 ms` `A1`/`A2`).
- **`c=1` overhead:** `-3.48 ms` (`197.13`–`198.06 ms` vs `200.32`–`202.76 ms` baseline, `10/10` exact greedy parity).
- **`400K`:** exact match `32.22 s` (`31.34 s` request) cold / `0.45 s` warm + `smoke900` `100.0%` (`0%` leaks); `I-7` (`2×20×45K`) `40/40` (`ttft_p50` `531.9` / `532.9 ms`, `0` leaks).
- **Quality & isolation (`BGEND_MISMATCH=0`, `0` Xids):** `Suite A 5/5` byte-identical logits (`0` nonfinite) · `Suite B 100.0%` greedy / `98.61%` sampled / `95.83%` nothink · `Suite C` `16/16` coding, `12/12` tools, `23/23` repo, `36/36` long-ctx · `Suite D 8/8` (`MTP alpha 0.5894–0.6708`) · `Challenge-20 18/20` (`90.0%`, `curated12 12/12`) · `EvalPlus 11/12` (`91.67%`) · `7-Pillar` `P2 120/120 (20K–491K c=1/c=8), P3 32/32 (100%), P4 4/4, P6 8/8 (256/256), P7 32/32`. Opt-out (`STRATA_BATCH_ADMIT` unset): `10/10` greedy parity with `0` `BADMIT` commands.

---

## 2026-11-26 — Piped-Read / Prompt-Attention Profile

Opt-in `STRATA_PIPED_READ_LEAD_IN_MIN_TOKENS`, `STRATA_QSA_PROMPT_ATTN_SHARED_KV`, `STRATA_PF_FUSED_PER_FORMAT_OCC`, `STRATA_PF_FP8_PAD_SMALL_T=1`:
- **`burst65` (`c=8`):** warm p50 `913.19 ms` (vs `1352.58 ms` unflagged baseline / `1230.99 ms` pre-lever `2026-11-26` profile, `-25.8%` to `-32.5%`), cold p50 `3645.04 ms`, warm p95 `1329.71 ms`, `280.31` TPM, `8/8` needles, `1724 MiB` min free VRAM.
- **`burst196` (`c=8`):** cold p50 `10558.74 ms`, warm p50 `1274.78 ms`, `237.48` TPM (`+6.3%` vs `223.38`), `8/8` needles. `400K` exact match `31.32 s` cold / `0.45 s` warm.
- **Quality:** `Suite A 5/5` · `Suite B 100% / 0.9583` · `Suite C1..C4 all pass` · `Suite D 8/8` · `Challenge-20 14/20` · `7-Pillar P2 119/120, P3 100/93.8/100, P4 4/4, P6 8/8 (256/256), P7 32/32`.

## 2026-11-26 — Prefill Profile (`a1156dd97`)

- `burst65` cold prefill p50 `3779.64 ms` (`-5.97%`); `burst196` cold prefill p50 `10947.96 ms` (`-4.89%`) and warm TTFT p50 `1375.16 ms` (`-13.28%`); `8/8` needles and `0` Xids across `burst65`, `burst196`, and `agx_fast_gate`.

---

## Quality Parity Summary (`2026-11-18` `challenge-first` Baseline vs. Vanilla)

- **Suite B (`13/13 PASS`):** `100.0%` self-determinism · `24/24` (`100.0%`) think-greedy · `98.6%` think-sampled (vs `97.2%` Vanilla) · `0` empty answers & `0` repetition loops (vs `2` & `2` Vanilla).
- **Suite C (`8/8 PASS`):** `13/16` executed coding with `0` compile/syntax errors (vs `12/16`) · `12/12` (`100.0%`) OpenAI tool calls · `23/23` (`100.0%`) multi-turn repo adherence · `36/36` (`100.0%`) long-context accuracy.
- **Isolation:** `8/8` needles passed across all `agx_fast_gate`, `burst65`, and `burst196` runs with `0` cross-session leaks.
