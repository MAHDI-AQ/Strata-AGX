# Strata-AGX Benchmark & Qualification Reference

Comprehensive serving speed, latency, memory footprint, paired accuracy parity, and cross-model head-to-head benchmarks for `Strata-AGX` on `4× NVIDIA RTX 4090`.

---

## Hardware, OS, Driver & Clock Disclosure

Every Upstream Vanilla and Strata-AGX run in this document used identical hardware, operating system, PCIe topology, and uniform GPU clock settings.

| Component | Configuration |
| --- | --- |
| **GPUs** | `4× NVIDIA RTX 4090` (`24 GiB` GDDR6X each, `96 GiB` total, Ada Lovelace `sm_89`, `72 MiB` L2 cache/GPU) |
| **Host CPU** | `AMD Ryzen 9 5950X` (`16` cores / `32` threads, `CUDA_DEVICE_ORDER=PCI_BUS_ID`) |
| **Host Memory & Storage** | `91.9 GiB` DDR4 RAM (`VmSwap = 0 kB`, cgroup `memory.high=max`), PCIe Gen4 NVMe (`O_DIRECT` cache) |
| **PCIe Topology** | PCIe Gen4 `x8/x4`, `0` GPU P2P links (host-staged inter-stage transfers), `MRRS 4096 B` |
| **OS & Toolchain** | Ubuntu 24.04 LTS (`x86_64`), CUDA 12.4, `g++-13`, zero-GGML `Strata-AGX` runtime |
| **Clocks & Thermal Cap** | Uniform across Vanilla and Strata-AGX: `+1500 MT/s` memory, natural core boost, `<= 75°C` hard thermal cap |

---

## Plain-English Benchmark Glossary

| Term | Plain-English Definition |
| --- | --- |
| **Time to First Token (`TTFT`)** | Delay from sending a prompt until the first generated token arrives (`p50` = median, `p95` = 95th-percentile tail). |
| **Inter-Token Latency (`ITL p95`)** | 95th-percentile delay between consecutive streamed tokens during generation (lower = smoother streaming). |
| **Latency-Passing Throughput (`req/s`)** | Completed requests per second meeting both first-token and inter-token latency budgets (`% pass` = pass rate). |
| **16K Interactive Chat** | Concurrent short-to-medium chat workload (up to `16K` context) under external multi-user load generation. |
| **65K Multi-Turn Session** | Multi-turn agentic conversation workload at ~`65K` tokens per session. |
| **131K Deep Document** | Long-document ingestion and Q&A workload at ~`131K` tokens per request. |
| **320K–400K Warm-Prefix Session** | Deep-context session workload with `80/20` warm-prefix reuse across turns. |
| **Shared-Prefix Fan-Out** | Clones one large shared system/document context across parallel agents with zero cross-session leakage. |
| **Mixed-Load Fairness** | Runs 4 interactive chat streams alongside 4 long-prompt streams simultaneously (`J = 1.0` = perfectly even Jain's fairness). |
| **Short-Reply vs. Long-Reply Decode** | `128`-token runs include higher per-request startup overhead; `512`-token runs measure steady-state generation throughput. |

---

## 1. `Qwen4-35B-A3B` Standalone Benchmarks (`Upstream Vanilla` vs. `Strata-AGX`)

<sub>Identical `Qwen4-35B-A3B` `IQ3_XXS + mmproj-BF16 + ngram-Q8_0` weights (`16` slots, `512K` resident KV on Strata-AGX). Primary comparator is **Upstream Vanilla 320K** (`2,194 MiB` boot min free VRAM); at matched `512K`, Upstream Vanilla drops to `132 MiB` active free VRAM and fails the `600 MiB` hardware safety floor.</sub>

![Cold Prompt Processing and Multi-Agent Burst Latency](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_bursts_dark.png#gh-dark-mode-only)![Cold Prompt Processing and Multi-Agent Burst Latency](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_bursts_light.png#gh-light-mode-only)

### 1A. Cold Prompt Processing Curve (`4K–320K`, Single User, `0` Cached Tokens)

| Prompt Length | Upstream Vanilla (320K) | Upstream Vanilla (512K, VRAM Fail) | Strata-AGX (512K Production) | Speedup vs. 320K (vs. 512K) |
| --- | ---: | ---: | ---: | ---: |
| **4K** | 8,445.9 tok/s (642.1 ms) | 2,028.6 tok/s (2.67 s) | **16,043.0 tok/s** (338.1 ms) | **1.90×** (7.91×) |
| **8K** | 11,935.7 tok/s (904.8 ms) | 2,664.8 tok/s (4.05 s) | **22,199.9 tok/s** (486.5 ms) | **1.86×** (8.33×) |
| **16K** | 15,256.9 tok/s (1,412.7 ms) | 2,925.2 tok/s (7.37 s) | **29,540.7 tok/s** (729.6 ms) | **1.94×** (10.10×) |
| **32K** | Unmeasured | Unmeasured | **35,949.1 tok/s** (1,197.8 ms) | — |
| **64K** | 19,099.0 tok/s (4,506.3 ms) | 3,295.7 tok/s (26.11 s) | **42,931.4 tok/s** (2,004.7 ms) | **2.25×** (13.03×) |
| **131K (Peak)** | 20,328.0 tok/s (8,465.3 ms) | 3,350.2 tok/s (51.37 s) | **45,445.3 tok/s** (3,786.6 ms) | **2.24×** (13.56×) |
| **256K** | 17,721.3 tok/s (19,418.1 ms) | 3,397.9 tok/s (101.27 s) | **41,002.4 tok/s** (8,392.6 ms) | **2.31×** (12.07×) |
| **320K** | 16,504.2 tok/s (26,061.9 ms) | 3,434.0 tok/s (125.26 s) | **39,790.1 tok/s** (10,810.0 ms) | **2.41×** (11.59×) |

### 1B. Multi-User Token Generation Ladder (`128`-tok Short-Reply & `512`-tok Long-Reply)

![Multi-User Decode Scaling and System Footprint](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_decode_and_footprint_dark.png#gh-dark-mode-only)![Multi-User Decode Scaling and System Footprint](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_decode_and_footprint_light.png#gh-light-mode-only)

| Concurrency & Output Length | Upstream Vanilla (320K) | Upstream Vanilla (512K, VRAM Fail) | Strata-AGX (512K Production) | Speedup vs. 320K |
| --- | ---: | ---: | ---: | ---: |
| **1 user · 128-tok** | 147.67 tok/s | 87.73 tok/s | **231.72 tok/s** (`134.8 ms` TTFT) | **1.57×** |
| **4 users · 128-tok** | 338.19 tok/s | 202.27 tok/s | **533.28 tok/s** | **1.58×** |
| **8 users · 128-tok** | 514.19 tok/s | 409.64 tok/s | **1,462.88 tok/s** (`204.9 ms` TTFT) | **2.84×** |
| **16 users · 128-tok** | 711.77 tok/s | 518.46 tok/s | **1,926.01 tok/s** (`338.8 ms` TTFT) | **2.71×** |
| **1 user · 512-tok** | 177.96 tok/s | 125.11 tok/s | **308.47 tok/s** (`134.0 ms` TTFT) | **1.73×** |
| **4 users · 512-tok** | 530.00 tok/s | 366.18 tok/s | **1,010.13 tok/s** (`140.8 ms` TTFT) | **1.91×** |
| **8 users · 512-tok** | 882.57 tok/s | 640.28 tok/s | **1,522.96 tok/s** (`200.8 ms` TTFT) | **1.73×** |
| **16 users · 512-tok** | 1,387.91 tok/s | 858.72 tok/s | **2,550.01 tok/s** (`333.7 ms` TTFT) | **1.84×** |

<sub>Under multi-token speculative drafting (`--spec 4 --suffix-draft 3 --lookup-chain 3`), accepted drafts emit multiple tokens per SSE event; aggregate throughput (`total_completion_tokens / wall_s`) therefore exceeds `c / inter_sse_p50` by the average tokens-per-SSE burst factor.</sub>

### 1C. Multi-User Load Matrix (`16K–320K`), 16-Agent Bursts & System Footprint

| Workload × Users | Strata-AGX Throughput (% Pass) | Upstream Vanilla 320K (% Pass) | Speedup | Strata-AGX Output (vs. Vanilla) | Strata-AGX TTFT p50 / p95 (vs. Vanilla p95) | Strata-AGX ITL p50 / p95 (vs. Vanilla p95) | Temp / Min VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **16K Chat · 4 users** | **0.970 req/s** (100%, 30/30) | 0.235 req/s (37%, 11/30) | **4.12×** | **117.0 tok/s** (vs. 73.6) | **134.6 / 465.4 ms** (vs. 1,784.7) | **3.58 / 4.42 ms** (vs. 22.95) | 42°C / 773 MiB |
| **16K Chat · 16 users** | **1.688 req/s** (100%, 30/30) | 0.819 req/s (43%, 13/30) | **2.06×** | **207.2 tok/s** (vs. 208.9) | **134.9 / 351.0 ms** (vs. 2,738.9) | **3.40 / 5.86 ms** (vs. 48.44) | 52°C / 773 MiB |
| **65K Multi-Turn · 4 users** | **0.810 req/s** (93%, 28/30) | 0.067 req/s (20%, 6/30) | **12.06×** | **160.0 tok/s** (vs. 63.6) | **238.2 / 4,210.5 ms** (vs. 11,100.8) | **4.31 / 8.14 ms** (vs. 59.51) | 54°C / 773 MiB |
| **65K Multi-Turn · 16 users** | **1.288 req/s** (57%, 17/30) | 0.000 req/s (0%, 0/30) | **57% vs. 0%** | **395.6 tok/s** (vs. 134.7) | **1,400.6 / 5,605.5 ms** (vs. 20,459.1) | **8.18 / 21.66 ms** (vs. 90.43) | 58°C / 773 MiB |
| **131K Document · 4 users** | **0.414 req/s** (77%, 23/30) | 0.046 req/s (23%, 7/30) | **8.97×** | **111.2 tok/s** (vs. 36.3) | **648.0 / 16,187.2 ms** (vs. 28,517.5) | **4.31 / 8.88 ms** (vs. 123.66) | 59°C / 773 MiB |
| **131K Document · 16 users** | **0.136 req/s** (17%, 5/30) | 0.000 req/s (0%, 0/30) | **17% vs. 0%** | **188.8 tok/s** (vs. 44.6) | **12,281.9 / 29,978.8 ms** (vs. 66,595.0) | **11.16 / 13.05 ms** (vs. 341.77) | 62°C / 773 MiB |
| **320K Warm Session · 4 users** | **0.921 req/s** (83%, 25/30) | 0.030 req/s (20%, 6/30) | **30.41×** | **130.6 tok/s** (vs. 26.0) | **550.9 / 14,518.5 ms** (vs. 34,722.5) | **5.24 / 9.33 ms** (vs. 310.59) | 63°C / 773 MiB |
| **320K Warm Session · 16 users** | **0.215 req/s** (20%, 6/30) | 0.000 req/s (0%, 0/30) | **20% vs. 0%** | **251.3 tok/s** (vs. 32.5) | **7,974.7 / 18,613.4 ms** (vs. 105,726.1) | **11.47 / 18.77 ms** (vs. 432.20) | 64°C / 771 MiB |

**Additional Qwen4 Serving & Memory Gates (Matched vs. Upstream Vanilla 320K):**
- **16-Agent Shared-Prefix Fan-Out (`4,608`-tok shared base):** **1.43 s** (`52,402 eff tok/s`, `69,390` cached tokens, `16/16`, `0` cross-session bleed) vs. Upstream Vanilla 320K **`16.70 s`** (`4,492 eff tok/s`, `0` cached, `TTFT p50 11,708 ms`) — **`11.66×` faster**.
- **16-Agent Concurrent Cold Bursts (`7/2.5/14 ms` coalescing):** `2K+128` = **3.42 s** vs. Upstream Vanilla **`7.45 s`** (**`2.17×` faster, `-54.0%`**); `8K+128` = **7.03 s** vs. Upstream Vanilla **`15.25 s`** (**`2.17×` faster, `-53.9%`**).
- **Stateful 16K Chat (`0.5 req/s`, `n=24`):** **Pass** (`95.83%`, `23/24`, `TTFT p50 134.3 ms`, `ITL p95 6.38 ms`).
- **Mixed-Load Fairness (`4` Chat + `4` Long):** **Pass** (`J = 0.998`, `519.8 tok/s` vs. Vanilla Fail `35.7 tok/s`).
- **Footprint & VRAM Safety:** Cold boot **40.28 s** systemd wall (`29 s` engine ready, vs. `84.79 s` Vanilla 320K, `-52.5%`), idle host RAM **36.15 GiB** (`0 GiB` swap, vs. `61.35 GiB`, `-41.1%`), boot free VRAM **`[8,030 / 6,459 / 2,550 / 2,478] MiB`** (`2,478 MiB` min free vs. `132 MiB` Vanilla 512K fail).

### 1D. `Qwen4-35B-A3B` Paired Accuracy Parity (Standardized `correct/total`)

![Paired Evaluation Parity and 5-Domain Matched Capability](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/verified_quality_and_capability_dark.png#gh-dark-mode-only)![Paired Evaluation Parity and 5-Domain Matched Capability](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/verified_quality_and_capability_light.png#gh-light-mode-only)

| Benchmark (Sample Size / Regime) | Upstream Vanilla (320K) | Strata-AGX (512K) | Strata-AGX vs. Vanilla |
| --- | ---: | ---: | ---: |
| **Teacher-Forced Logit Parity** (`30` prompts) | Reference | **KL = 0.0 (30/30 top-1)** | **Exact logit parity** |
| **Long-Context Needle Gate** (`1K / 32K / 128K`) | Unmeasured | **100.00% (9/9)** | **Pass (`0.2–2.6 s`)** |
| **HumanEval+ Coding** (`n=164`, `T=0`) | 79.27% (130/164) | **80.49% (132/164)** | **+1.22 pp** |
| **LiveBench Reasoning** (`n=200`, `T=0`) | 86.50% (173/200) | **87.00% (174/200)** | **+0.50 pp** |
| **MRCR Long-Context** (`400K`, `n=96`)† | 86.32% (82/95) | **86.46% (83/96)** | **+0.14 pp** |
| **GPQA-Diamond** (`n=198`, `16K` cap, `T=0`) | 81.31% (161/198) | **82.83% (164/198)** | **+1.52 pp** (`p = 0.664`) |
| **AIME 2025** (`n=30`, `16K` cap, `T=0`) | 73.33% (22/30) | **73.33% (22/30)** | **0.00 pp (Exact tie)** |
| **LiveCodeBench Lite** (`n=400`, `6K` cap, `T=0`) | **58.25% (233/400)** | 54.25% (217/400) | **-4.00 pp** (disclosed) |

<sub>†On MRCR `400K`, Strata-AGX completed all `96/96` samples (`18.5M` input tokens, `59.3 GiB` peak RSS, `VmSwap = 0`) while Upstream Vanilla timed out on 1 sample (`95/96` completed). Standalone Qwen4 full-suite scores (unmatched sample counts on Qwen3.8): **Terminal-Bench 2.0 Full Docker Suite** `83.33% (25/30)`, **BFCL Full Schema** `83.51% (4,218/5,051)`, **RULER Long-Context** `88.89% (48/54)`.</sub>

---

## 2. `Qwen3.8-Flash-Next` Standalone Benchmarks (`Upstream Vanilla` vs. `Strata-AGX`)

<sub>Identical `Qwen3.8-Flash-Next` `125B IQ3_S` (`48` layers, `8` slots, `512K` max context). Interleaved `A1 → B → A2` 65K stability drift: `+1.40%`.</sub>

### 2A. Serving Showdown (`Upstream Vanilla` vs. `Strata-AGX`)

| Workload / Metric | Upstream Vanilla | Strata-AGX | Improvement |
| --- | ---: | ---: | ---: |
| **Cold Prompt Processing · 4K** (single user) | 1,522.7 tok/s (2.77 s TTFT) | **7,937.1 tok/s** (0.53 s TTFT) | **5.21×** (-80.8% TTFT) |
| **Cold Prompt Processing · 16K** (single user) | 2,381.6 tok/s (6.94 s TTFT) | **14,628.2 tok/s** (1.13 s TTFT) | **6.14×** (-83.7% TTFT) |
| **Cold Prompt Processing · 65K** (single user) | 2,778.4 tok/s (23.64 s TTFT) | **17,902.2 tok/s** (3.67 s TTFT) | **6.44×** (-84.5% TTFT) |
| **Cold Prompt Processing · 131K Peak** (single user) | 2,817.7 tok/s (46.56 s TTFT) | **18,252.3 tok/s** (7.19 s TTFT) | **6.48×** (-84.6% TTFT) |
| **Cold Prompt Processing · 262K** (single user) | 2,754.8 tok/s (95.21 s TTFT) | **17,669.5 tok/s** (14.84 s TTFT) | **6.41×** (-84.4% TTFT) |
| **Cold Prompt Processing · 320K** (single user) | 2,691.6 tok/s (121.79 s TTFT) | **14,892.9 tok/s** (22.03 s TTFT) | **5.53×** (-81.9% TTFT) |
| **External-Client 16K Chat (`8` users)** | 0.0033 req/s (1% pass) | **0.3716 req/s** (89% pass) | **113.5×** |
| **External-Client 16K Chat TTFT p50 / p95** | 7,581 ms / 135,941 ms | **430 ms / 1,040 ms** | **17.6× / 130.7× lower** |
| **External-Client 16K Chat ITL p50 / p95** | 87.85 ms / 178.88 ms | **6.21 ms / 9.78 ms** | **14.2× / 18.3× lower** |
| **External-Client 65K / 131K / 320K Warm** | Timed out (>600–900 s) | **0.4215 / 0.1823 / 0.0270 req/s** | **Pass vs. Timeout** |
| **Local Load-Gen 16K / 65K / 131K / 400K** | Saturated / Timed out | **0.7188 / 0.5312 / 0.2500 / 0.0300 req/s** | **Pass (95%–100% pass)** |
| **Mixed-Load Fairness (`4` Chat + `4` Long)** | Timed out (>60 s stall) | **285.27 tok/s** (11/11, `J = 0.9964`) | **Pass vs. Timeout** |
| **Shared-Prefix Fan-Out (`8×65K` / `4×100K`)** | Timed out (both) | **1,352.0 ms** (4.13×) / **960.8 ms** (8.30×) | **0 bleed · 100% recall** |
| **Idle / Peak Host RAM (`0` Swap) — Showdown**† | 49.10 / 67.59 GiB | **14.53 / 28.62 GiB** | **-70.4% / -57.7% RAM** |
| **Cold Server Boot Time — Showdown**† | 107.92 s | **82.79 s** | **-23.3% (1.30×)** |

<sub>†Reconciliation note: in the later `2026-12-14` cross-model matched gateway run (`Section 3`, unified gateway configuration alongside `Qwen4-35B-A3B`), `Qwen3.8-Flash-Next` measured `14.91 / 42.08 GiB` idle/peak RAM, `86.78 s` cold boot, `10.7K / 16.9K / 14.8K tok/s` cold prefill (`8K / 64K / 256K` targets using Qwen4's longer median token payloads of `10.8K / 86.1K / 344.1K` tokens, vs. `17.9K / 17.7K tok/s` at exact `65K / 262K` tokens in Table 2A), and decode throughput (`1 / 4 / 8` users) of `127.6 / 356.6 / 749.6 tok/s` (`128`-tok) and `173.0 / 502.0 / 888.5 tok/s` (`512`-tok), `>= 1,008 MiB` free VRAM, `<= 59°C`, and `KL = 0.0`.</sub>

### 2B. `Qwen3.8-Flash-Next` 9-Suite Paired Accuracy Equivalence (`T=0`)

| Paired Suite (`T=0`) | Common N | Upstream Vanilla (`IQ3_S`) | Strata-AGX (`IQ3_S`) | Delta | Exact McNemar `p` / BH-FDR `q` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **GPQA-Diamond** (`16K` cap) | 198 | 87.88% (174/198) | **88.38% (175/198)** | +0.51 pp | `p = 1.000` / `q = 1.000` |
| **AIME 2025** | 30 | 86.67% (26/30) | **90.00% (27/30)** | +3.33 pp | `p = 1.000` / `q = 1.000` |
| **HumanEval** | 164 | 96.34% (158/164) | **98.17% (161/164)** | +1.83 pp | `p = 0.375` / `q = 1.000` |
| **GSM8K** | 200 | 96.50% (193/200) | **98.00% (196/200)** | +1.50 pp | `p = 0.250` / `q = 1.000` |
| **BIG-Bench Hard** (paired slice) | 200 | 74.50% (149/200) | **76.00% (152/200)** | +1.50 pp | `p = 0.453` / `q = 1.000` |
| **BFCL Multi-Turn** | 150 | **98.67% (148/150)** | 97.33% (146/150) | -1.33 pp | `p = 0.500` / `q = 1.000` |
| **MultiPL-E C++17** | 160 | 93.12% (149/160) | **93.75% (150/160)** | +0.62 pp | `p = 1.000` / `q = 1.000` |
| **LongBench v2**† | 18 | 50.00% (9/18) | **61.11% (11/18)** | +11.11 pp | `p = 0.625` / `q = 1.000` |
| **GraphWalks** | 40 | **100.00% (40/40)** | **100.00% (40/40)** | 0.00 pp | `p = 1.000` / `q = 1.000` |
| **Pooled (9 Suites)** | **1,160** | **90.17% (1,046/1,160)** | **91.21% (1,058/1,160)** | **+1.03 pp** | **Statistically equivalent (`0/9` regressions)** |

<sub>†Upstream Vanilla hit a 300 s per-item timeout after 18/60 LongBench v2 items; paired comparison uses the exact `n=18` common support (Strata-AGX completed all `200` items at `60.00%`, `120/200`). Qwen3.8 standalone long-context (unmatched sample counts): **RULER** `100.00% (42/42)`, **MRCR** `62.50% (45/72)`. Humanity's Last Exam (`cais/hle`) is gated on Hugging Face and skipped cleanly.</sub>

---

## 3. Head-to-Head Comparison: `Qwen4-35B-A3B` vs. `Qwen3.8-Flash-Next`

Every one of the **43 rows** below uses the **exact same benchmark, harness, and sample count** on both models — zero empty cells and zero unequal sample splits.

| Category | Benchmark (What It Measures) | Sample Size / Regime | Strata-AGX `Qwen4` (35B MoE) | Strata-AGX `Qwen3.8` (125B) | Comparison |
| --- | --- | --- | ---: | ---: | ---: |
| **Speed & Latency** | **Cold Prompt Processing (`8K / 64K / 256K`)** | Matched gateway | **22.2K / 42.9K / 41.0K** | 10.7K / 16.9K / 14.8K tok/s | **2.08× / 2.54× / 2.78×** |
| **Speed & Latency** | **Long-Reply Decode (`1 / 4 / 8` users, `512`-tok)** | Matched gateway | **308 / 1,010 / 1,523 tok/s** | 173 / 502 / 888 tok/s | **1.78× / 2.01× / 1.71×** |
| **Speed & Latency** | **Cold Server Boot Time** (Model load to ready) | Matched gateway | **40.3 s** (`29 s` engine) | 86.8 s | **2.15× faster** |
| **Knowledge** | **GPQA-Diamond** (PhD-level science Q&A) | `n=198`, `16K` cap, `T=0` | 82.83% (164/198) | **88.38% (175/198)** | -5.55 pp |
| **Knowledge** | **MMLU-Pro** (10-choice college/professional exams) | `n=1,000`, `T=0` | 72.30% (723/1,000) | **87.00% (870/1,000)** | -14.70 pp |
| **Knowledge** | **SuperGPQA** (Graduate cross-discipline reasoning) | `n=500`, `T=0` | 59.40% (297/500) | **65.40% (327/500)** | -6.00 pp |
| **Knowledge** | **BIG-Bench Hard** (Multi-step algorithmic reasoning) | `n=500`, `T=0` | **91.60% (458/500)** | 78.20% (391/500) | **+13.40 pp** |
| **Knowledge** | **ARC-Challenge** (Grade-school science reasoning) | `n=500`, `T=0` | 73.80% (369/500) | **97.60% (488/500)** | -23.80 pp |
| **Knowledge** | **Global-MMLU-Lite** (Multilingual knowledge) | `n=600`, `T=0` | 66.83% (401/600) | **88.67% (532/600)** | -21.84 pp |
| **Knowledge** | **ArabicMMLU** (Arabic-language knowledge) | `n=500`, `T=0` | 73.00% (365/500) | **82.20% (411/500)** | -9.20 pp |
| **Knowledge** | **IFEval** (Strict formatting & constraint following) | `n=541`, `T=0` | 77.63% (420/541) | **88.35% (478/541)** | -10.72 pp |
| **Knowledge** | **Multi-IF** (Multi-turn constraint following) | `n=200`, `T=0` | 74.50% (149/200) | **85.50% (171/200)** | -11.00 pp |
| **Knowledge** | **LiveBench Reasoning** (Contamination-free logic puzzles) | `n=200`, `T=0` | 87.00% (174/200) | **94.50% (189/200)** | -7.50 pp |
| **Mathematics** | **AIME 2025** (Competition olympiad math) | `n=30`, `16K` cap, `T=0` | 73.33% (22/30) | **90.00% (27/30)** | -16.67 pp |
| **Mathematics** | **MATH-500** (High-school competition math, `3` epochs) | `n=1,500`, `T=0.7` | 72.80% (1,092/1,500) | **87.07% (1,306/1,500)** | -14.27 pp |
| **Mathematics** | **GSM8K** (Multi-step arithmetic word problems) | `n=500`, `T=0` | 96.80% (484/500) | **98.00% (490/500)** | -1.20 pp |
| **Coding** | **HumanEval+** (Python synthesis with edge tests) | `n=164`, `T=0` | 80.49% (132/164) | **93.29% (153/164)** | -12.80 pp |
| **Coding** | **MultiPL-E C++17** (Compiled `g++` code generation) | `n=160`, `T=0` | 86.88% (139/160) | **93.75% (150/160)** | -6.87 pp |
| **Coding** | **MBPP+** (Basic Python problem solving) | `n=378`, `T=0` | 54.50% (206/378) | **69.31% (262/378)** | -14.81 pp |
| **Coding** | **LiveCodeBench Lite** (Competitive programming) | `n=400`, `6K` cap, `T=0` | 54.25% (217/400) | **71.50% (286/400)** | -17.25 pp |
| **Coding** | **CRUXEval** (Code execution input/output tracing) | `n=400`, Docker exec | **54.75% (219/400)** | 52.75% (211/400) | **+2.00 pp** |
| **Coding** | **BigOBench** (Time/space complexity analysis) | `n=100`, deduped | **45.00% (45/100)** | 43.00% (43/100) | **+2.00 pp** |
| **Coding** | **Aider Polyglot** (Multi-file Python & C++ editing) | `n=60` | 33.33% (20/60) | **61.67% (37/60)** | -28.34 pp |
| **Agentic / Tool Use** | **Terminal-Bench 2.0 (Shared Docker Slice)** | `n=10` identical tasks | **100.00% (10/10)** | **100.00% (10/10)** | **0.00 pp (Tie)** |
| **Agentic / Tool Use** | **BFCL Multi-Turn** (Multi-step API/tool calling) | `n=150`, AST/schema | **98.67% (148/150)** | 97.33% (146/150) | **+1.34 pp** |
| **Agentic / Tool Use** | **AgentDojo** (Tool completion under prompt injection) | `n=200` | 77.00% (154/200, 3.5% Attack Success Rate) | **83.00% (166/200, 0.5% ASR)** | -6.00 pp |
| **Agentic / Tool Use** | **tau2-bench** (Customer-service tool trajectories) | `n=240`, `3` domains | 65.00% (156/240) | **72.92% (175/240)** | -7.92 pp |
| **Agentic / Tool Use** | **MultiChallenge** (Multi-turn conversational reasoning) | `n=150`, offline judge | **72.67% (109/150)** | 71.33% (107/150) | **+1.34 pp** |
| **Agentic / Tool Use** | **SecCodeBench** (Vulnerability-free code generation) | `n=100`, offline judge | 37.00% (37/100) | **60.00% (60/100)** | -23.00 pp |
| **Agentic / Tool Use** | **XSTest** (Safety calibration / avoiding false refusals) | `n=450` | 81.33% (366/450) | **85.33% (384/450)** | -4.00 pp |
| **Multimodal / Vision** | **Vision-5 Micro Average** (All 5 image suites combined) | `n=630` images | 83.97% (529/630) | **85.40% (538/630)** | -1.43 pp |
| **Multimodal / Vision** | **MM-NIAH** (Visual needle-in-a-haystack retrieval) | `n=80` images | **98.75% (79/80)** | 83.75% (67/80) | **+15.00 pp** |
| **Multimodal / Vision** | **HallusionBench** (Visual illusion & hallucination check) | `n=150` images | 94.00% (141/150) | **96.00% (144/150)** | -2.00 pp |
| **Multimodal / Vision** | **OCRBench-v2** (Scene & document text reading) | `n=150` images | 81.33% (122/150) | **84.67% (127/150)** | -3.34 pp |
| **Multimodal / Vision** | **MathVista** (Visual geometry & chart math) | `n=150` images | 76.00% (114/150) | **80.67% (121/150)** | -4.67 pp |
| **Multimodal / Vision** | **MMMU-Pro** (College-level multimodal exams) | `n=100` images | 73.00% (73/100) | **79.00% (79/100)** | -6.00 pp |
| **Long Context** | **GraphWalks** (Long-document graph path traversal) | `n=100` | **99.00% (99/100)** | 82.00% (82/100) | **+17.00 pp** |
| **Long Context** | **BABILong** (Multi-hop fact tracking in long text) | `n=120` | **86.67% (104/120)** | 74.17% (89/120) | **+12.50 pp** |
| **Long Context** | **NoLiMa** (Associative recall without literal keywords) | `n=150` | **80.00% (120/150)** | 59.33% (89/150) | **+20.67 pp** |
| **Long Context** | **LongBench v2** (Deep long-document comprehension) | `n=200` | 50.00% (100/200) | **60.00% (120/200)** | -10.00 pp |
| **Multi-Agent Concurrency** | **16K Interactive Chat (`8` users)** | Matched load test | **1.640 req/s** (5.56 ms ITL p95) | 0.372 req/s (9.78 ms ITL p95) | **4.41× throughput** |
| **Multi-Agent Concurrency** | **Mixed-Load Fairness (`4` Chat + `4` Long)** | Matched fairness gate | **519.8 tok/s (`J=0.998`)** | 285.3 tok/s (`J=0.996`) | **1.82× faster** |
| **Multi-Agent Concurrency** | **Host RAM Footprint (Idle / Peak, `0` Swap)** | Matched gateway | 36.2 / 50.5 GiB | **14.9 / 42.1 GiB** | **Qwen3.8 -59% / -17% RAM** |

---

## 4. Reproducibility & Benchmark Suite (`terminal/benchmarks/`)

Public, CI-safe serving gates and quality evaluation harnesses live under [`terminal/benchmarks/`](../terminal/benchmarks/), with unit tests in [`terminal/tests/benchmarks/`](../terminal/tests/benchmarks/).

- **Serving Gates (`terminal/benchmarks/serving_eval/`):** `agx_gateway_contract_gate.py`, `agx_scheduler_fairness_gate.py`, `agx_suite_a_plusplus.py`, `agx_stateful_goodput_sweep.py`, and `aiperf_w1_w4_runner.py`.
- **Evaluation Harness (`terminal/benchmarks/eval_harness/`):** `run_tier.py`, `dataset_loader.py` (`datasets/manifest.lock.json` — 14 pinned offline datasets), `parity_native_vs_agx.py`, `publish_scorecard.py`, and `showcase_charts.py`.

```bash
# Run the benchmark unit test suite
PYTHONPATH=terminal python3 -m unittest discover -s terminal/tests/benchmarks -p 'test_*.py' -v

# Run gateway contract gate against a local server
PYTHONPATH=terminal python3 terminal/benchmarks/serving_eval/agx_gateway_contract_gate.py \
  --base-url http://127.0.0.1:8080/v1 --model default
```

---

## 5. Provenance & Artifacts

All published numbers trace to versioned JSON receipts in `docs/results/`. Commit hashes are recorded strictly in this provenance table so prose and tables stay readable and auditable.

| Campaign Date | Scope | Engine / Baseline Commits | Artifact Path |
| --- | --- | --- | --- |
| **2026-12-17** | Qwen4-35B-A3B current production release (`16×512K`, Merkle cache, async MoE prefill, core evals, bursts, VRAM headroom) | Strata-AGX `da462267f` vs. Vanilla `c6957016d` | [results/2026-12-17/wave3_summary.json](results/2026-12-17/wave3_summary.json) |
| **2026-12-14** | Matched Qwen4 vs. Vanilla `16K–320K` multi-user matrix, fairness, GPQA-Diamond paired, and Qwen3.8 cross-model gateway run | Strata-AGX `a754e3e24` vs. Vanilla `c6957016d` | [results/2026-12-14/fair_bench_summary.json](results/2026-12-14/fair_bench_summary.json) |
| **2026-12-13** | Qwen4-35B-A3B 27-suite capability battery, Vision-5, Harbor Terminal-Bench 2.0 (`25/30`), and final qualification receipts | Strata-AGX `36fa869ea` / `a754e3e24` | [results/2026-12-13/qwen4_summary.json](results/2026-12-13/qwen4_summary.json), [stage5_final_receipts.json](results/2026-12-13/stage5_final_receipts.json) |
| **2026-12-08** | Qwen3.8-Flash-Next Vanilla vs. Strata-AGX serving showdown, 9-suite paired McNemar (`n=1,160`), and 5-domain frontier suite | Strata-AGX `b97299e73` vs. Vanilla `58ee32277` | [results/2026-12-08/serving_summary.json](results/2026-12-08/serving_summary.json), [frontier_summary.json](results/2026-12-08/frontier_summary.json), [sources.json](results/2026-12-08/sources.json) |
| **2026-12-06** | Qwen3.8-Flash-Next 3-epoch `inspect_evals` & deterministic paired manifests | Strata-AGX vs. Vanilla `58ee32277` | [results/2026-12-06/manifests/](results/2026-12-06/manifests/), [sources.json](results/2026-12-06/sources.json) |

<details>
<summary>Historical Campaign Archive (<code>2026-12-06</code> legacy SVG snapshots)</summary>

- Legacy SVG snapshots from the initial `2026-12-06` Qwen3.8-Flash-Next campaign: [3way_parity_vanilla_vs_agx_vs_native.svg](assets/3way_parity_vanilla_vs_agx_vs_native.svg), [inspect_evals_3epoch_scorecard.svg](assets/inspect_evals_3epoch_scorecard.svg), [serving_throughput_latency.svg](assets/serving_throughput_latency.svg).

</details>
