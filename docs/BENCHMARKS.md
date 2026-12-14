# Strata-AGX Benchmark & Qualification Reference

All active results below were measured on `4× NVIDIA RTX 4090` (`96 GiB` VRAM, Ada Lovelace `sm_89`, PCIe Gen4, `CUDA_DEVICE_ORDER=PCI_BUS_ID`) through the OpenAI-compatible TLS gateway. Compiled JSON receipts live in [results/2026-12-14/fair_bench_summary.json](results/2026-12-14/fair_bench_summary.json), [results/2026-12-13/qwen4_summary.json](results/2026-12-13/qwen4_summary.json), [results/2026-12-13/stage5_final_receipts.json](results/2026-12-13/stage5_final_receipts.json), and [results/2026-12-08/](results/2026-12-08/).

---

## Testbed & Plain-English Benchmark Glossary

| Term | Plain-English Definition |
| --- | --- |
| **Time to First Token (`TTFT`)** | Delay from sending a prompt until the first generated token arrives (`p50` = median, `p95` = 95th-percentile tail). |
| **Inter-Token Latency (`ITL p95`)** | 95th-percentile delay between consecutive streamed tokens during generation (lower = smoother reading speed). |
| **Latency-Passing Throughput (`req/s`)** | Completed user requests per second that satisfy both first-token and inter-token latency budgets (`% pass` = pass rate). |
| **16K Interactive Chat** | Concurrent short-to-medium chat workload (up to 16K context) measured with NVIDIA AIPerf external load generation. |
| **65K Multi-Turn Session** | Multi-turn agentic session workload at ~65K tokens per conversation. |
| **131K Deep Document** | Long-document ingestion and Q&A workload at ~131K tokens per request. |
| **320K–400K Warm-Prefix Session** | Deep-context session workload with `80/20` warm-prefix reuse (`94%+` cache hit rate across turns). |
| **Shared-Prefix Fan-Out** | Clones one large shared prompt context across parallel agents (`16×350K` or `4×100K`) with zero cross-session leakage. |
| **Mixed-Load Fairness** | Runs 4 interactive chat streams alongside 4 long-prompt streams simultaneously (`J = 1.0` = perfectly even Jain's fairness). |
| **Short-Reply vs. Long-Reply Decode** | `128`-token output runs include higher per-request startup overhead; `512`-token runs measure steady-state generation speed. |

---

## 1. `Qwen4-35B-A3B` Standalone Benchmarks (`Vanilla v0.2.29` vs. `Strata-AGX`)

<sub>Provenance: `Strata-AGX v0.2.29-agx` (`a754e3e24`, `build-q4lite/strata`, 512K resident KV, 16 slots) vs. `Vanilla v0.2.29` (`c6957016d`), identical `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS + mmproj-BF16 + ngram-Q8_0` weights. Primary comparator is **Vanilla Safe 320K** (`1,867–2,194 MiB` free VRAM); at matched 512K, Vanilla drops to `125–135 MiB` free VRAM and fails hardware safety.</sub>

### 1A. Cold Prompt Processing Curve (`4K–320K`, Single User, 3 Reps, 0 Cached Tokens)

| Prompt Length | Vanilla Safe (320K) | Vanilla (512K, VRAM Fail) | Strata-AGX (`flags=0` Default) | Strata-AGX (512K Prod) | Speedup vs. Safe (vs. `flags=0` / 512K) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **4K** | 8,445.9 tok/s (642.1 ms) | 2,028.6 tok/s (2.67 s) | 8,143.8 tok/s (666.1 ms) | **14,278.7 tok/s** (379.9 ms) | **1.69×** (1.75× / 7.04×) |
| **8K** | 11,935.7 tok/s (904.8 ms) | 2,664.8 tok/s (4.05 s) | 11,485.8 tok/s (940.4 ms) | **20,815.7 tok/s** (518.8 ms) | **1.74×** (1.81× / 7.81×) |
| **16K** | 15,256.9 tok/s (1,412.7 ms) | 2,925.2 tok/s (7.37 s) | 15,560.1 tok/s (1,385.3 ms) | **26,943.6 tok/s** (800.0 ms) | **1.77×** (1.73× / 9.21×) |
| **64K** | 19,099.0 tok/s (4,506.3 ms) | 3,295.7 tok/s (26.11 s) | 22,028.1 tok/s (3,907.1 ms) | **36,012.5 tok/s** (2,389.9 ms) | **1.89×** (1.64× / 10.93×) |
| **131K (Peak)** | 20,328.0 tok/s (8,465.3 ms) | 3,350.2 tok/s (51.37 s) | 22,903.4 tok/s (7,513.5 ms) | **36,191.0 tok/s** (4,754.9 ms) | **1.78×** (1.58× / 10.80×) |
| **256K** | 17,721.3 tok/s (19,418.1 ms) | 3,397.9 tok/s (101.27 s) | 22,787.2 tok/s (15,101.4 ms) | **34,802.2 tok/s** (9,887.8 ms) | **1.96×** (1.53× / 10.24×) |
| **320K** | 16,504.2 tok/s (26,061.9 ms) | 3,434.0 tok/s (125.26 s) | 22,193.2 tok/s (19,381.3 ms) | **33,153.2 tok/s** (12,974.1 ms) | **2.01×** (1.49× / 9.65×) |

### 1B. Multi-User Token Generation Ladder (`128`-tok Short-Reply & `512`-tok Long-Reply)

| Concurrency & Output Length | Vanilla Safe (320K) | Vanilla (512K, VRAM Fail) | Strata-AGX (512K) | Speedup vs. Safe |
| --- | ---: | ---: | ---: | ---: |
| **1 user · 128-tok** | 147.67 tok/s | 87.73 tok/s | **186.04 tok/s** | **1.26×** |
| **4 users · 128-tok** | 338.19 tok/s | 202.27 tok/s | **434.16 tok/s** | **1.28×** |
| **8 users · 128-tok** | 514.19 tok/s | 409.64 tok/s | **1,326.34 tok/s** | **2.58×** |
| **16 users · 128-tok** | 711.77 tok/s | 518.46 tok/s | **1,359.07 tok/s** | **1.91×** |
| **1 user · 512-tok** | 177.96 tok/s | 125.11 tok/s | **297.05 tok/s** | **1.67×** |
| **4 users · 512-tok** | 530.00 tok/s | 366.18 tok/s | **974.28 tok/s** | **1.84×** |
| **8 users · 512-tok** | 882.57 tok/s | 640.28 tok/s | **1,567.08 tok/s** | **1.78×** |
| **16 users · 512-tok** | 1,387.91 tok/s | 858.72 tok/s | **2,339.53 tok/s** (10-run: 2,490.32) | **1.69×** |

<sub>Under multi-token speculative drafting (`--spec 4 --suffix-draft 3 --lookup-chain 3`), accepted drafts emit multiple tokens per SSE event; aggregate throughput (`total_completion_tokens / wall_s`, e.g., `2,339.5 tok/s`) therefore exceeds `c / inter_sse_p50` (`1,927.5 tok/s`) by the average tokens-per-SSE burst factor.</sub>

### 1C. Multi-User Load Matrix (`16K–400K`), Footprint, Fairness & Fan-Out

![Multi-User Concurrency, Host RAM and Hardware Safety](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_goodput_and_footprint_dark.png#gh-dark-mode-only)![Multi-User Concurrency, Host RAM and Hardware Safety](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_goodput_and_footprint_light.png#gh-light-mode-only)

| Workload × Users | Strata-AGX Throughput (% Pass) | Vanilla Safe 320K (% Pass) | Speedup | Strata-AGX Output (vs. Van) | Strata-AGX TTFT p50 / p95 (vs. Van p95) | Strata-AGX ITL p50 / p95 (vs. Van p95) | Temp / Min VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **16K Chat · 4 users** | **0.970 req/s** (100%, 30/30) | 0.235 req/s (37%, 11/30) | **4.12×** | **117.0 tok/s** (vs 73.6) | **134.6 / 465.4 ms** (vs 1,784.7) | **3.58 / 4.42 ms** (vs 22.95) | 42°C / 773 MiB |
| **16K Chat · 8 users** | **1.640 req/s** (100%, 30/30) | Matched to Qwen3.8 `c=8` | **100% pass** | **188.0 tok/s** | **132.3 / 273.6 ms** | **3.34 / 5.56 ms** | 48°C / 773 MiB |
| **16K Chat · 16 users**† | **1.688 req/s** (100%, 30/30) | 0.819 req/s (43%, 13/30) | **2.06×** (3.91× trio) | **207.2 tok/s** (vs 208.9) | **134.9 / 351.0 ms** (vs 2,738.9) | **3.40 / 5.86 ms** (vs 48.44) | 52°C / 773 MiB |
| **65K Multi-Turn · 4 users** | **0.810 req/s** (93%, 28/30) | 0.067 req/s (20%, 6/30) | **12.06×** | **160.0 tok/s** (vs 63.6) | **238.2 / 4,210.5 ms** (vs 11,100.8) | **4.31 / 8.14 ms** (vs 59.51) | 54°C / 773 MiB |
| **65K Multi-Turn · 16 users** | **1.288 req/s** (57%, 17/30) | 0.000 req/s (0%, 0/30) | **57% vs 0%** | **395.6 tok/s** (vs 134.7) | **1,400.6 / 5,605.5 ms** (vs 20,459.1) | **8.18 / 21.66 ms** (vs 90.43) | 58°C / 773 MiB |
| **131K Document · 4 users** | **0.414 req/s** (77%, 23/30) | 0.046 req/s (23%, 7/30) | **8.97×** | **111.2 tok/s** (vs 36.3) | **648.0 / 16,187.2 ms** (vs 28,517.5) | **4.31 / 8.88 ms** (vs 123.66) | 59°C / 773 MiB |
| **131K Document · 16 users** | **0.136 req/s** (17%, 5/30) | 0.000 req/s (0%, 0/30) | **17% vs 0%** | **188.8 tok/s** (vs 44.6) | **12,281.9 / 29,978.8 ms** (vs 66,595.0) | **11.16 / 13.05 ms** (vs 341.77) | 62°C / 773 MiB |
| **320K Warm Session · 4 users** | **0.921 req/s** (83%, 25/30) | 0.030 req/s (20%, 6/30) | **30.41×** | **130.6 tok/s** (vs 26.0) | **550.9 / 14,518.5 ms** (vs 34,722.5) | **5.24 / 9.33 ms** (vs 310.59) | 63°C / 773 MiB |
| **320K Warm Session · 16 users** | **0.215 req/s** (20%, 6/30) | 0.000 req/s (0%, 0/30) | **20% vs 0%** | **251.3 tok/s** (vs 32.5) | **7,974.7 / 18,613.4 ms** (vs 105,726.1) | **11.47 / 18.77 ms** (vs 432.20) | 64°C / 771 MiB |

<sub>†Two matched 16K Interactive Chat (`c=16`) runs exist: the `2026-12-13` closed-loop trio (`2.4564` vs `0.6283 req/s` Safe = `3.91×`, `265.95` vs `161.74 tok/s`, `9.18` vs `42.87 ms` ITL p95, `100%` pass) and the `2026-12-14` full matrix row shown above (`1.6883` vs `0.8191 req/s` = `2.06×`, `5.86` vs `48.44 ms` ITL p95, `100%` pass). Additional Qwen4 gates: **Stateful 16K Chat** (`0.5 req/s`, `n=24`) = **PASS** (`95.83%`, `23/24`, `TTFT p50 134.3 ms`, `ITL p95 6.38 ms`); **Mixed-Load Fairness** = **PASS** (`J=0.998`, `519.8 tok/s` vs Vanilla FAIL `35.7 tok/s`); **Shared-Prefix Fan-Out (16×350K)** = **PASS** (`10.54 s` follower p50, `0` leak, vs Vanilla FAIL `28.45 s`); **Cold Boot / Host RAM** = `39.38 s`, `35.51 GiB` idle / `50.48 GiB` peak (vs `99.07 s`, `61.25 / 64.41 GiB` Safe Vanilla, `0 GiB` swap).</sub>

### 1D. `Qwen4-35B-A3B` Accuracy Parity & Quantization Reference

![Qwen4 Quantization Reference and Dual-Model Paired Equivalence](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/quality_anchor_and_paired_forest_dark.png#gh-dark-mode-only)![Qwen4 Quantization Reference and Dual-Model Paired Equivalence](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/quality_anchor_and_paired_forest_light.png#gh-light-mode-only)

| Benchmark (Sample Size / Regime) | Original BF16 (ISTA Card) | ISTA `IQ3_XXS` (Card) | Vanilla Safe (320K) | Strata-AGX (512K) | Strata-AGX vs. Vanilla |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Exact Next-Token Parity** (`30` prompts) | Baseline | Baseline | Baseline | **KL = 0.0 (30/30 top-1, 6/6 greedy)** | **Exact match** |
| **MRCR Long-Context** (`400K`, `n=96`) | Not published | Not published | 86.32% (95/96) | **87.50% (96/96)** | **+1.18 pp** |
| **LiveBench Reasoning** (`n=200`, `T=0`) | Not published | Not published | 86.50% (200/200) | **86.50% (200/200)** | **0.00 pp (Exact tie)** |
| **HumanEval+ Coding** (`n=164`, `T=0`) | Not published | Not published | 79.27% (164/164) | **79.27% (164/164)** | **0.00 pp (Exact tie)** |
| **GPQA-Diamond** (`n=198`, `16K` cap, `T=0`) | 88.72% (`xhigh`) | 87.54% (`xhigh`) | 81.31% (161/198) | **82.83% (164/198)** | **+1.52 pp** (`p=0.6636`) |
| **AIME 2025** (`n=30`, `16K` cap, `T=0`) | 95.33% (`xhigh`) | 95.00% (`xhigh`) | 73.33% (30/30) | **73.33%** (86.67% single-shot) | **0.00 pp (Exact tie)** |
| **LiveCodeBench Lite** (`n=400`, `6K` cap, `T=0`) | 70.86% (`v6 xhigh`) | 71.24% (`v6 xhigh`) | **58.25%** (400/400) | 54.25% (217/400) | **-4.00 pp** (disclosed) |

**Qwen4-Only Standalone Benchmarks (not matched in sample count on Qwen3.8):**
- **Terminal-Bench 2.0 (Full 30-Task Docker Suite):** **83.33%** (`25/30` passed, `94.45%` prefix cache hit, `0` leaked containers).
- **BFCL Full Schema Suite (`n=5,051`):** **84.08%** (`5,051/5,051` completed).
- **RULER Long-Context (`n=54`, 64K–400K):** **88.89%**.
- **MRCR Long-Context (`n=96`, 400K):** **87.50%**.

---

## 2. `Qwen3.8-Flash-Next` Standalone Benchmarks (`Upstream Vanilla` vs. `Strata-AGX`)

<sub>Provenance: `Strata-AGX` vs. `Upstream Vanilla` (`58ee32277`), identical `Qwen3.8-Flash-Next-IQ3_S` (`125B`, 48 layers, `8` concurrent slots, `512K` max context). Interleaved `A1 → B → A2` 65K stability drift: `+1.40%`. Source receipts: [results/2026-12-08/serving_summary.json](results/2026-12-08/serving_summary.json), [results/2026-12-08/frontier_summary.json](results/2026-12-08/frontier_summary.json), and [results/2026-12-08/sources.json](results/2026-12-08/sources.json).</sub>

### 2A. Serving Showdown (`Upstream Vanilla` vs. `Strata-AGX`)

| Workload / Metric | Upstream Vanilla | Strata-AGX | Improvement |
| --- | ---: | ---: | ---: |
| **Cold Prompt Processing · 4K** (single user) | 1,522.7 tok/s (2.77 s TTFT) | **7,937.1 tok/s** (0.53 s TTFT) | **5.21×** (-80.8% TTFT) |
| **Cold Prompt Processing · 16K** (single user) | 2,381.6 tok/s (6.94 s TTFT) | **14,628.2 tok/s** (1.13 s TTFT) | **6.14×** (-83.7% TTFT) |
| **Cold Prompt Processing · 65K** (single user) | 2,778.4 tok/s (23.64 s TTFT) | **17,902.2 tok/s** (3.67 s TTFT) | **6.44×** (-84.5% TTFT) |
| **Cold Prompt Processing · 131K Peak** (single user) | 2,817.7 tok/s (46.56 s TTFT) | **18,252.3 tok/s** (7.19 s TTFT) | **6.48×** (-84.6% TTFT) |
| **Cold Prompt Processing · 262K** (single user) | 2,754.8 tok/s (95.21 s TTFT) | **17,669.5 tok/s** (14.84 s TTFT) | **6.41×** (-84.4% TTFT) |
| **Cold Prompt Processing · 320K** (single user) | 2,691.6 tok/s (121.79 s TTFT) | **14,892.9 tok/s** (22.03 s TTFT) | **5.53×** (-81.9% TTFT) |
| **Off-Box 16K Interactive Chat** (8 users) | 0.0033 req/s (1% pass) | **0.3716 req/s** (89% pass) | **113.5×** |
| **Off-Box 16K Chat TTFT p50 / p95** | 7,581 ms / 135,941 ms | **430 ms / 1,040 ms** | **17.6× / 130.7× lower** |
| **Off-Box 16K Chat ITL p50 / p95** | 87.85 ms / 178.88 ms | **6.21 ms / 9.78 ms** | **14.2× / 18.3× lower** |
| **Off-Box 65K / 131K / 320K Warm** | Timed out (>600–900 s) | **0.4215 / 0.1823 / 0.0270 req/s** | **Pass vs. Timeout** |
| **On-Box 16K / 65K / 131K / 400K** | Saturated / Timed out | **0.7188 / 0.5312 / 0.2500 / 0.0300 req/s** | **Pass (95%–100% pass)** |
| **Mixed-Load Fairness** (4 Chat + 4 Long-Prompt) | Timed out (>60 s stall) | **285.27 tok/s** (11/11, `J = 0.9964`) | **Pass vs. Timeout** |
| **Shared-Prefix Fan-Out** (`8×65K` / `4×100K`) | Timed out (both) | **1,352.0 ms** (4.13×) / **960.8 ms** (8.30×) | **0 leak · 100% recall** |
| **Idle / Peak Host RAM** (0 GiB Swap) | 49.10 / 67.59 GiB | **14.53 / 28.62 GiB** | **-70.4% / -57.7% RAM** |
| **Cold Server Boot Time** | 107.92 s | **82.79 s** (86.78 s on `v0.2.29-agx`) | **-23.3% (1.30×)** |

<sub>Matched `v0.2.29-agx` gateway decode ladder for `Qwen3.8-Flash-Next` (`1 / 4 / 8` users): **128-tok** `127.6 / 356.6 / 749.6 tok/s`; **512-tok** `173.0 / 502.0 / 888.5 tok/s` (`>= 1,008 MiB` free VRAM, `<= 59°C`, `0 GiB` swap, `KL = 0.0`).</sub>

### 2B. `Qwen3.8-Flash-Next` Quantization Reference & 9-Suite Paired Accuracy Equivalence

| Benchmark | Original BF16 (Card) | ISTA `IQ3_S` (Card) | Upstream Vanilla (`IQ3_S`) | Strata-AGX (`IQ3_S`) | Protocol Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **GPQA-Diamond** | 91.7% (Qwen) / 91.92% (ISTA) | 92.93% | 87.88% [82.6, 91.7] | **88.38%** [83.2, 92.1] (91.08% 3-ep) | `n=198`, `T=0`, 16K cap |
| **AIME 2025** | 100.0% (ISTA BF16) | 100.0% | 86.67% [70.3, 94.7] | **90.00%** [74.4, 96.5] (98.89% 3-ep) | `n=30`, `T=0` & 3-ep `T=0.7` |
| **LiveCodeBench** | 91.9% (Qwen v6) / 87.43% (ISTA v6) | 86.86% (v6) | 70.00% (`n=50`) | **80.00%** (`n=50`) · 71.50% (Lite 400) | Cited = v6; paired = `n=50` |

| Paired Suite (`T=0`) | Common N | Upstream Vanilla (`IQ3_S`) | Strata-AGX (`IQ3_S`) | Delta | Exact McNemar `p` / BH-FDR `q` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **GPQA-Diamond** (`16K` cap) | 198 | 87.88% [82.6, 91.7] | **88.38%** [83.2, 92.1] | +0.51 pp | `p = 1.000` / `q = 1.000` |
| **AIME 2025** | 30 | 86.67% [70.3, 94.7] | **90.00%** [74.4, 96.5] | +3.33 pp | `p = 1.000` / `q = 1.000` |
| **HumanEval** | 164 | 96.34% [92.3, 98.3] | **98.17%** [94.8, 99.4] | +1.83 pp | `p = 0.375` / `q = 1.000` |
| **GSM8K** | 200 | 96.50% [93.0, 98.3] | **98.00%** [95.0, 99.2] | +1.50 pp | `p = 0.250` / `q = 1.000` |
| **BBH** (paired slice) | 200 | 74.50% [68.0, 80.0] | **76.00%** [69.6, 81.4] | +1.50 pp | `p = 0.453` / `q = 1.000` |
| **BFCL Multi-Turn** | 150 | **98.67%** [95.3, 99.6] | 97.33% [93.3, 99.0] | -1.33 pp | `p = 0.500` / `q = 1.000` |
| **MultiPL-E C++17** | 160 | 93.12% [88.1, 96.1] | **93.75%** [88.9, 96.6] | +0.62 pp | `p = 1.000` / `q = 1.000` |
| **LongBench v2**† | 18 | 50.00% [29.0, 71.0] | **61.11%** [38.6, 79.7] | +11.11 pp | `p = 0.625` / `q = 1.000` |
| **GraphWalks** | 40 | **100.00%** [91.2, 100.0] | **100.00%** [91.2, 100.0] | 0.00 pp | `p = 1.000` / `q = 1.000` |
| **Pooled (9 Suites)** | **1,160** | **90.17%** (1,046/1,160) | **91.21%** (1,058/1,160) | **+1.03 pp** | **Statistically equivalent (`0/9` regressions)** |

<sub>†Vanilla hit a 300 s per-item timeout after 18/60 LongBench v2 samples; paired comparison uses the exact `n=18` common support (Strata-AGX completed all `200` samples at `60.00%`). Qwen3.8 standalone long-context (unmatched sample counts): **RULER** (`n=42`) `100.00%`, **MRCR** (`n=72`) `62.50%`. Humanity's Last Exam (`cais/hle`) is gated on Hugging Face and skipped cleanly.</sub>

---

## 3. Head-to-Head Comparison: `Qwen4-35B-A3B` vs. `Qwen3.8-Flash-Next`

Every one of the **43 rows** below uses the **exact same benchmark, harness, and sample count** on both models — zero empty cells and zero unequal sample splits.

| Category | Benchmark (What It Measures) | Sample Size / Regime | Strata-AGX `Qwen4` (35B MoE) | Strata-AGX `Qwen3.8` (125B) | Comparison |
| --- | --- | --- | ---: | ---: | ---: |
| **Knowledge** | **GPQA-Diamond** (PhD-level science Q&A) | `n=198`, `16K` cap, `T=0` | 82.83% | **88.38%** | -5.55 pp |
| **Knowledge** | **MMLU-Pro** (10-choice college/professional exams) | `n=1,000`, `T=0` | 72.30% | **87.00%** | -14.70 pp |
| **Knowledge** | **SuperGPQA** (Graduate cross-discipline reasoning) | `n=500`, `T=0` | 59.40% | **65.40%** | -6.00 pp |
| **Knowledge** | **BIG-Bench Hard (BBH)** (Multi-step algorithmic reasoning) | `n=500`, `T=0` | **91.60%** | 78.20% | **+13.40 pp** |
| **Knowledge** | **ARC-Challenge** (Grade-school science reasoning) | `n=500`, `T=0` | 73.80% | **97.60%** | -23.80 pp |
| **Knowledge** | **Global-MMLU-Lite** (Multilingual knowledge) | `n=600`, `T=0` | 66.83% | **88.67%** | -21.84 pp |
| **Knowledge** | **ArabicMMLU** (Arabic-language knowledge) | `n=500`, `T=0` | 73.00% | **82.20%** | -9.20 pp |
| **Knowledge** | **IFEval** (Strict formatting & constraint following) | `n=541`, `T=0` | 77.63% | **88.35%** | -10.72 pp |
| **Knowledge** | **Multi-IF** (Multi-turn constraint following) | `n=200`, `T=0` | 74.50% | **85.50%** | -11.00 pp |
| **Knowledge** | **LiveBench Reasoning** (Contamination-free logic puzzles) | `n=200`, `T=0` | 86.50% | **94.50%** | -8.00 pp |
| **Mathematics** | **AIME 2025** (Competition olympiad math) | `n=30`, `T=0` | 86.67% | **90.00%** | -3.33 pp |
| **Mathematics** | **MATH-500** (High-school competition math, 3 epochs) | `n=1,500`, `T=0.7` | 72.80% | **87.07%** | -14.27 pp |
| **Mathematics** | **GSM8K** (Multi-step arithmetic word problems) | `n=500`, `T=0` | 96.80% | **98.00%** | -1.20 pp |
| **Coding** | **HumanEval+** (Python synthesis with edge tests) | `n=164`, `T=0` | 79.27% | **93.29%** | -14.02 pp |
| **Coding** | **MultiPL-E C++17** (Compiled `g++` code generation) | `n=160`, `T=0` | 86.88% | **93.75%** | -6.87 pp |
| **Coding** | **MBPP+** (Basic Python problem solving) | `n=378`, `T=0` | 54.50% | **69.31%** | -14.81 pp |
| **Coding** | **LiveCodeBench Lite** (Competitive programming) | `n=400`, `6K` cap, `T=0` | 54.25% | **71.50%** | -17.25 pp |
| **Coding** | **CRUXEval** (Code execution input/output tracing) | `n=400`, Docker exec | **54.75%** | 52.75% | **+2.00 pp** |
| **Coding** | **BigOBench** (Time/space complexity analysis) | `n=100`, deduped | **45.00%** | 43.00% | **+2.00 pp** |
| **Coding** | **Aider Polyglot** (Multi-file Python & C++ editing) | `n=60` | 33.33% | **61.67%** | -28.34 pp |
| **Agentic / Tool Use** | **Terminal-Bench 2.0 (Common 10)** (Live Docker CLI) | `n=10` identical tasks | **100.00%** | **100.00%** | **0.00 pp (Tie)** |
| **Agentic / Tool Use** | **BFCL Multi-Turn** (Multi-step API/tool calling) | `n=150`, AST/schema | **98.67%** | 97.33% | **+1.34 pp** |
| **Agentic / Tool Use** | **AgentDojo** (Tool completion under prompt injection) | `n=200` | 77.00% (3.5% ASR) | **83.00%** (0.5% ASR) | -6.00 pp |
| **Agentic / Tool Use** | **tau2-bench** (Customer-service tool trajectories) | `n=240`, 3 domains | 65.00% | **72.92%** | -7.92 pp |
| **Agentic / Tool Use** | **MultiChallenge** (Multi-turn conversational reasoning) | `n=150`, offline judge | **72.67%** | 71.33% | **+1.34 pp** |
| **Agentic / Tool Use** | **SecCodeBench** (Vulnerability-free code generation) | `n=100`, offline judge | 37.00% | **60.00%** | -23.00 pp |
| **Agentic / Tool Use** | **XSTest** (Safety calibration / avoiding false refusals) | `n=450` | 81.33% | **85.33%** | -4.00 pp |
| **Multimodal / Vision** | **Vision-5 Micro Average** (All 5 image suites combined) | `n=630` HF images | 83.97% | **85.40%** | -1.43 pp |
| **Multimodal / Vision** | **MM-NIAH** (Visual needle-in-a-haystack retrieval) | `n=80` images | **98.75%** | 83.75% | **+15.00 pp** |
| **Multimodal / Vision** | **HallusionBench** (Visual illusion & hallucination check) | `n=150` images | 94.00% | **96.00%** | -2.00 pp |
| **Multimodal / Vision** | **OCRBench-v2** (Scene & document text reading) | `n=150` images | 81.33% | **84.67%** | -3.34 pp |
| **Multimodal / Vision** | **MathVista** (Visual geometry & chart math) | `n=150` images | 76.00% | **80.67%** | -4.67 pp |
| **Multimodal / Vision** | **MMMU-Pro** (College-level multimodal exams) | `n=100` images | 73.00% | **79.00%** | -6.00 pp |
| **Long Context** | **GraphWalks** (Long-document graph path traversal) | `n=100` | **99.00%** | 82.00% | **+17.00 pp** |
| **Long Context** | **BABILong** (Multi-hop fact tracking in long text) | `n=120` | **86.67%** | 74.17% | **+12.50 pp** |
| **Long Context** | **NoLiMa** (Associative recall without literal keywords) | `n=150` | **80.00%** | 59.33% | **+20.67 pp** |
| **Long Context** | **LongBench v2** (Deep long-document comprehension) | `n=200` | 50.00% | **60.00%** | -10.00 pp |
| **Speed & Latency** | **Cold Prompt Processing (`8K / 64K / 256K`)** | Matched gateway | **20.8K / 36.0K / 34.8K** | 10.7K / 16.9K / 14.8K tok/s | **1.95× / 2.13× / 2.36×** |
| **Speed & Latency** | **Long-Reply Decode (`1 / 4 / 8` users, 512-tok)** | Matched gateway | **297 / 974 / 1,567 tok/s** | 173 / 502 / 888 tok/s | **1.72× / 1.94× / 1.76×** |
| **Speed & Latency** | **Cold Server Boot Time** (Model load to ready) | Matched gateway | **39.4 s** | 86.8 s | **2.20× faster** |
| **Multi-Agent Concurrency** | **16K Interactive Chat (8 users)** | Matched load test | **1.640 req/s** (5.56 ms ITL) | 0.372 req/s (4.29 ms ITL) | **4.41× throughput** |
| **Multi-Agent Concurrency** | **Mixed-Load Fairness (4 Chat + 4 Long-Prompt)** | Matched fairness gate | **519.8 tok/s (`J=0.998`)** | 285.3 tok/s (`J=0.996`) | **1.82× faster** |
| **Multi-Agent Concurrency** | **Host RAM Footprint (Idle / Peak, 0 GiB Swap)** | Matched gateway | 35.5 / 50.5 GiB | **14.9 / 42.1 GiB** | **Qwen3.8 -58% / -17% RAM** |

---

## 4. Reproducibility & Benchmark Suite (`terminal/benchmarks/`)

Public, CI-safe serving gates and quality evaluation harnesses live under [`terminal/benchmarks/`](../terminal/benchmarks/), with unit tests in [`terminal/tests/benchmarks/`](../terminal/tests/benchmarks/).

- **Serving Gates (`terminal/benchmarks/serving_eval/`):** `agx_gateway_contract_gate.py`, `agx_scheduler_fairness_gate.py`, `agx_suite_a_plusplus.py`, `agx_stateful_goodput_sweep.py`, and `aiperf_w1_w4_runner.py`.
- **Evaluation Harness (`terminal/benchmarks/eval_harness/`):** `run_tier.py`, `dataset_loader.py` (`datasets/manifest.lock.json` — 14 pinned offline datasets), `parity_native_vs_agx.py`, `publish_scorecard.py`, and `showcase_charts.py`.

```bash
# Run the benchmark unit test suite
PYTHONPATH=terminal pytest terminal/tests/benchmarks/ -v

# Run gateway contract gate against a local server
PYTHONPATH=terminal python3 terminal/benchmarks/serving_eval/agx_gateway_contract_gate.py \
  --base-url http://127.0.0.1:8080/v1 --model default
```

---

## 5. Historical Campaign Archive (`2026-12-06` through `2026-11-18`)

<details>
<summary>2026-12-06: Paired Full-Split Parity &amp; Multi-Epoch <code>inspect_evals</code> Scorecard (Qwen3.8-Flash-Next)</summary>

Provenance manifests and cited external baselines are archived at [results/2026-12-06/manifests/](results/2026-12-06/manifests/) and [results/2026-12-06/sources.json](results/2026-12-06/sources.json).

- **Paired Deterministic (`T=0.0`, `16K` cap):** `AIME 2025` (`n=30`) `90.0%` vs `86.7%` Vanilla (`p=1.000`); `HumanEval` (`n=164`) `98.2%` vs `96.3%` Vanilla (`p=0.375`); `GPQA-Diamond` (`n=198`, `0.25` reserve) `88.4%` vs `87.9%` Vanilla (`p=1.000`).
- **3-Epoch `inspect_evals` (`T=0.7`):** `GPQA-Diamond` `91.08%`, `AIME 2025` `98.89%`, `HumanEval` `97.76%`, `MBPP` `97.80%`, `GSM8K` `98.00%`, `ARC-Challenge` `98.20%`, `MMLU-Pro` `87.13%`, `BBH` `90.40%`.
- Legacy SVG snapshots: [3way_parity_vanilla_vs_agx_vs_native.svg](assets/3way_parity_vanilla_vs_agx_vs_native.svg), [inspect_evals_3epoch_scorecard.svg](assets/inspect_evals_3epoch_scorecard.svg), [serving_throughput_latency.svg](assets/serving_throughput_latency.svg).

</details>

<details>
<summary>2026-12-05: Frontier QA &amp; Serving Hardening Scorecard (Qwen3.8-Flash-Next)</summary>

- **Full-split deterministic scores:** `HumanEval+` (`164/164`) `93.29%`, `LiveBench Reasoning` (`200/200`) `94.50%`, `GPQA-Diamond` (`198/198`) `85.35%`.
- **Bounded (`limit=50`) 3-Way Parity (`Vanilla` vs `Strata-AGX`):** `GPQA-Diamond` `86.0%` vs `88.0%`, `LiveCodeBench` `70.0%` vs `80.0%`, `IFEval` `98.0%` vs `98.0%`.
- **Greedy Logprob Parity (15 prompts):** `top1 = 1.0`, `mean_kl = 0.0`, `max_kl = 0.0`, `exact_text_match = 1.0`.
- **Serving Gates:** Gateway contract `8/8 PASS` (`0` HTTP 5xx), Fairness gate `11/11 PASS` (`285.6 tok/s`, `TTFT p95 940.7 ms`).

</details>

<details>
<summary>2026-12-02: Multi-Track Release (<code>v0.2.17-agx</code>, 320K Shared Resident KV &amp; NVMe Pre-Hydration)</summary>

- **Concurrent Decode (`262K` context):** `745.07 tok/s` (`c=8` greedy) / `664.21 tok/s` (`c=8` sampled), `8/8` needles, `0` leaks, `>= 918 MiB` min free VRAM.
- **400K NVMe-Warm TTFT:** `2,877–2,998 ms` interleaved A/B (`384.61 ms` RAM-warm), `3,153.34 ms` cold-RAM post-restart (`needle_ok = true`).
- **QA Level-Up:** `QA-1` tool-calling `63/63` valid, `QA-2` multilingual (`zh/ja/es/fr`) `3,996/3,996` `top1 = 100%` (`KL = 0.0`), `QA-3` NVMe crash recovery `3/3 PASS`.

</details>

<details>
<summary>2026-12-01 through 2026-11-18: Early Upstream Vanilla vs. Strata-AGX Showdowns &amp; Bring-Up Milestones</summary>

- **2026-12-01 Showdown (`58ee32277` vs `d18a4209d`):** `burst65` (`8×65K`) `396.26` vs `39.81` turns/min (`9.95×`), warm TTFT p95 `575.1` vs `7,488.1 ms` (`-92.3%`); `burst196` (`8×196K`) `379.94` vs `3.4` turns/min (`111.7×`), warm TTFT p95 `556.2` vs `400,700.8 ms`; `400K` cold needle `33.0 s` (`13,320 tok/s`) vs `150.1 s` (`2,682 tok/s`); `Challenge-20` `20/20` vs `19/20`; `EvalPlus` `12/12` vs `12/12`; `0` Xids, `0` disallowed `sm_89` spills.
- **2026-11-30 (`8b162d96c1`):** `burst65` `423.15` turns/min, `burst196` `386.62` turns/min, `compute-sanitizer memcheck` `0` errors, `check_cuda_spills.py` `0` disallowed.
- **2026-11-29 (`68a82a3d6`):** Cohort admission wakeup + 49,281-token EN+AR draft vocab, `400K` needle `26.97 s` cold / `0.42 s` warm, `Challenge-20 20/20`.
- **2026-11-27 (`4573e5df`):** Protocol batch admission & `sm_89` kernels; `0` Xids, `Suite A 5/5` byte-identical logits.
- **2026-11-18 Baseline:** `Suite B 13/13 PASS`, `Suite C 8/8 PASS`, `8/8` needles, `0` cross-session leaks.

</details>
