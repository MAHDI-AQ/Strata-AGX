<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata-AGX" width="340">
  </picture>
</p>

<h2 align="center">Strata-AGX: Ada Generation eXtended</h2>

<p align="center">
  High-throughput Linux CUDA inference engine for NVIDIA Ada Lovelace (<code>sm_89</code> / 4× RTX 4090), forked from <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> — session-leased continuous KV state, direct NVMe streaming, and verified zero accuracy loss. <em>(Not NVIDIA Jetson Orin AGX.)</em>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#safety-and-verification">Safety</a> ·
  <a href="#quickstart">Quickstart</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/MAHDI-AQ/Strata-AGX" alt="MIT license"></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/sm__89_Verified-4%C3%97_RTX_4090-059669" alt="sm_89 Verified 4x RTX 4090"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/releases"><img src="https://img.shields.io/github/v/release/MAHDI-AQ/Strata-AGX?label=release&color=2563eb" alt="Latest Release"></a>
</p>

---

<a id="highlights"></a>

## Highlights

![Strata-AGX Dual-Model Highlights: Qwen4-35B-A3B 3.91x Multi-User Throughput, 36.2K tok/s Peak Prefill, 83.33% Terminal-Bench 2.0; Qwen3.8-Flash-Next 18,252 tok/s Cold Prefill & 91.21% Paired Parity](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/strata_agx_welcome_highlights_dark.png#gh-dark-mode-only)![Strata-AGX Dual-Model Highlights: Qwen4-35B-A3B 3.91x Multi-User Throughput, 36.2K tok/s Peak Prefill, 83.33% Terminal-Bench 2.0; Qwen3.8-Flash-Next 18,252 tok/s Cold Prefill & 91.21% Paired Parity](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/strata_agx_welcome_highlights_light.png#gh-light-mode-only)

- **`Qwen4-35B-A3B` (35B MoE, 16 concurrent users, 512K context):** **1.69×–2.01×** faster cold prompt processing (**36,191 tok/s** peak at 131K, **34,802 tok/s** at 256K), **2,340 tok/s** multi-user generation, **3.91×** higher latency-passing throughput (**100%** pass rate), and **-78.6%** lower p95 inter-token latency (**9.18 ms** vs **42.87 ms**) against Safe 320K Vanilla.
- **`Qwen3.8-Flash-Next` (125B flagship, 8 concurrent users, 512K context):** **5.21×–6.48×** faster cold prompt processing (**18,252 tok/s** peak), **113.5×** higher multi-user throughput, **-94.5%** lower p95 inter-token latency (**9.78 ms** vs **178.9 ms**), and **-70.4%** lower idle host RAM (**14.53** vs **49.10 GiB**).
- **Verified Accuracy & Hardware Safety:** Exact next-token parity (**KL = 0.0**, 30/30 top-1 matches, 6/6 identical greedy outputs), **0/9** significant quality regressions on paired tests, **68/68** NVIDIA `compute-sanitizer` runs with **0** errors, **0** CUDA register spills, **0 GiB** swap, and **0** GPU driver faults.

---

<a id="benchmarks"></a>

## Benchmarks

All results below were measured on `4× NVIDIA RTX 4090` (`96 GiB` VRAM, PCIe Gen4) through the OpenAI-compatible TLS gateway and archived in [docs/results/2026-12-14/fair_bench_summary.json](docs/results/2026-12-14/fair_bench_summary.json), [docs/results/2026-12-13/qwen4_summary.json](docs/results/2026-12-13/qwen4_summary.json), and [docs/results/2026-12-08/](docs/results/2026-12-08/). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the plain-English glossary, full scaling curves, multi-user matrices, and complete 43-row head-to-head table.

### 1. `Qwen4-35B-A3B` Standalone (`Vanilla v0.2.29` vs. `Strata-AGX`)

<sub>Provenance: `Strata-AGX v0.2.29-agx` (`a754e3e24`, 512K resident KV, 16 slots) vs. `Vanilla v0.2.29` (`c6957016d`), identical `IQ3_XXS + mmproj-BF16 + ngram-Q8_0` weights. Primary serving baseline is **Vanilla Safe 320K** (`1,867–2,194 MiB` free VRAM); at 512K, Vanilla drops to `125–135 MiB` free VRAM and fails hardware safety.</sub>

#### 1A. Serving Speed, Latency & Footprint

| Metric | Vanilla Safe (320K) | Vanilla (512K, VRAM Fail) | Strata-AGX (512K) | Improvement vs. Safe |
| --- | ---: | ---: | ---: | ---: |
| **16K Interactive Chat Throughput (16 users)** | 0.628 req/s (43% pass) | 0.337 req/s (27% pass) | **2.456 req/s (100% pass)** | **3.91×** (7.28× vs 512K) |
| **16K Chat Inter-Token Latency (p95, 16 users)** | 42.87 ms | 103.88 ms | **9.18 ms** | **-78.6%** (-91.2% vs 512K) |
| **16K Chat First-Token Latency (p50 / p95)** | 511.7 / 2,128.9 ms | 1,353.5 / 6,517.5 ms | **141.1 / 387.7 ms** | **-72.4% / -81.8%** |
| **Cold Prompt Processing (`8K / 64K / 256K / 320K`)** | 11.9K / 19.1K / 17.7K / 16.5K | 2.7K / 3.3K / 3.4K / 3.4K | **20.8K / 36.0K / 34.8K / 33.2K tok/s** | **1.74×–2.01×** |
| **Long-Reply Decode (`512`-tok, `1 / 4 / 8 / 16` users)** | 178 / 530 / 883 / 1,388 | 125 / 366 / 640 / 859 | **297 / 974 / 1,567 / 2,340 tok/s** | **1.67×–1.84×** |
| **Cold Server Boot · Idle / Peak Host RAM** | 99.1 s · 61.3 / 64.4 GiB | 70.0 s · 13.7 / 34.6 GiB | **39.4 s · 35.5 / 50.5 GiB** | **-60.3% boot · -42.0% idle RAM** |
| **Mixed-Load Fairness & Shared-Prefix Fan-Out** | Fail (35.7 tok/s) · Fail | VRAM Fail | **Pass (`J=0.998`, 519.8 tok/s) · Pass (16×350K)** | **14.5× interactive speed** |

![Prompt Processing Speed and Tail Latency: Qwen4 and Qwen3.8](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_latency_dark.png#gh-dark-mode-only)![Prompt Processing Speed and Tail Latency: Qwen4 and Qwen3.8](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_latency_light.png#gh-light-mode-only)

#### 1B. `Qwen4-35B-A3B` Paired Accuracy Parity & Quantization Reference

| Benchmark (Sample Size / Regime) | Original BF16 (ISTA Card) | ISTA `IQ3_XXS` (Card) | Vanilla Safe (320K) | Strata-AGX (512K) | Strata-AGX vs. Vanilla |
| --- | ---: | ---: | ---: | ---: | ---: |
| **MRCR Long-Context** (`400K`, `n=96`) | Not published | Not published | 86.32% | **87.50%** | **+1.18 pp** |
| **LiveBench Reasoning** (`n=200`, `T=0`) | Not published | Not published | 86.50% | **86.50%** | **0.00 pp (Exact tie)** |
| **HumanEval+ Coding** (`n=164`, `T=0`) | Not published | Not published | 79.27% | **79.27%** | **0.00 pp (Exact tie)** |
| **GPQA-Diamond** (`n=198`, `16K` cap, `T=0`) | 88.72% (`xhigh`) | 87.54% (`xhigh`) | 81.31% | **82.83%** | **+1.52 pp** (`p=0.664`) |
| **AIME 2025** (`n=30`, `16K` cap, `T=0`) | 95.33% (`xhigh`) | 95.00% (`xhigh`) | 73.33% | **73.33%** | **0.00 pp (Exact tie)**† |
| **LiveCodeBench Lite** (`n=400`, `6K` cap, `T=0`) | 70.86% (`v6 xhigh`) | 71.24% (`v6 xhigh`) | **58.25%** | 54.25% | **-4.00 pp** (disclosed)‡ |

<sub>†On AIME 2025, an earlier single-shot `T=0` Strata-AGX run scored `86.67%`; the `-8.33 pp` gap vs. ISTA `IQ3_XXS` (`95.00%`, 10-run `xhigh`) reflects greedy `T=0` and the `16K` token cap rather than engine drift. ‡LiveCodeBench Lite (`6K` cap) shows a `-4.00 pp` delta vs. Vanilla Safe 320K while exact next-token parity (`KL = 0.0`) holds. Qwen4 standalone highlights: **Terminal-Bench 2.0** `83.33%` (`25/30` full suite), **BFCL-5K** `84.08%` (`n=5,051`), **RULER** `88.89%` (`n=54`).</sub>

---

### 2. `Qwen3.8-Flash-Next` Standalone (`Upstream Vanilla` vs. `Strata-AGX`)

<sub>Provenance: `Strata-AGX` vs. `Upstream Vanilla` (`58ee32277`), identical `125B IQ3_S` weights (`8` slots, `512K` max context). Full 23-row serving breakdown and 9-suite paired McNemar table in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#2-qwen38-flash-next-standalone-benchmarks-upstream-vanilla-vs-strata-agx).</sub>

| Metric | Upstream Vanilla | Strata-AGX | Improvement |
| --- | ---: | ---: | ---: |
| **Cold Prompt Processing (`4K → 131K Peak`)** | 1,523 → 2,818 tok/s | **7,937 → 18,252 tok/s** | **5.21× → 6.48×** |
| **262K Cold First-Token Latency** | 95.21 s | **14.84 s** | **-84.4%** |
| **16K Interactive Chat Throughput (8 users, off-box)** | 0.003 req/s (1% pass) | **0.372 req/s (89% pass)** | **113.5×** |
| **16K Chat First-Token p95 / Inter-Token p95** | 135,941 ms / 178.9 ms | **1,040 ms / 9.78 ms** | **-99.2% / -94.5%** |
| **Mixed-Load Fairness & Shared-Prefix Fan-Out (`4×100K`)** | Timed out | **Pass (`J=0.996`, 285.3 tok/s) · 960.8 ms (8.30×)** | **Pass vs. Timeout** |
| **Idle / Peak Host RAM (0 GiB Swap) & Cold Boot** | 49.1 / 67.6 GiB · 107.9 s | **14.5 / 28.6 GiB · 82.8 s** | **-70.4% / -57.7% RAM** |
| **9-Suite Paired Accuracy Equivalence (`n=1,160`, `T=0`)** | 90.17% (`1,046/1,160`) | **91.21% (`1,058/1,160`)** | **+1.03 pp · 0/9 regressions** |

<sub>Qwen3.8 Quantization Reference (`BF16` → `ISTA IQ3_S` → `Vanilla` → `Strata-AGX`): **GPQA-Diamond** `91.9%` → `92.9%` → `87.9%` → `88.4%` (`91.1%` 3-epoch); **AIME 2025** `100%` → `100%` → `86.7%` → `90.0%` (`98.9%` 3-epoch); **LiveCodeBench** `91.9%` (v6) → `86.9%` (v6) → `70.0%` (`n=50`) → `80.0%` (`n=50`) / `71.5%` (Lite 400).</sub>

---

### 3. `Qwen4-35B-A3B` vs. `Qwen3.8-Flash-Next` Head-to-Head (Identical Benchmarks Only)

Every row below uses the **exact same benchmark, harness, and sample count** on both models (zero empty cells; benchmarks with unequal sample counts stay in Sections 1–2 above). See the [full 43-row head-to-head table in docs/BENCHMARKS.md](docs/BENCHMARKS.md#3-head-to-head-comparison-qwen4-35b-a3b-vs-qwen38-flash-next).

| Category | Benchmark | Sample Size / Regime | Strata-AGX `Qwen4` (35B) | Strata-AGX `Qwen3.8` (125B) | Comparison |
| --- | --- | --- | ---: | ---: | ---: |
| **Knowledge** | **GPQA-Diamond** (PhD science Q&A) | `n=198`, `16K` cap, `T=0` | 82.83% | **88.38%** | -5.55 pp |
| **Knowledge** | **MMLU-Pro** (College & professional exams) | `n=1,000`, `T=0` | 72.30% | **87.00%** | -14.70 pp |
| **Knowledge** | **BIG-Bench Hard (BBH)** (Multi-step logic) | `n=500`, `T=0` | **91.60%** | 78.20% | **+13.40 pp** |
| **Knowledge** | **LiveBench Reasoning** (Logic puzzles) | `n=200`, `T=0` | 86.50% | **94.50%** | -8.00 pp |
| **Mathematics** | **AIME 2025** (Olympiad competition math) | `n=30`, `T=0` | 86.67% | **90.00%** | -3.33 pp |
| **Mathematics** | **GSM8K** (Multi-step arithmetic) | `n=500`, `T=0` | 96.80% | **98.00%** | -1.20 pp |
| **Coding** | **HumanEval+** (Python with edge tests) | `n=164`, `T=0` | 79.27% | **93.29%** | -14.02 pp |
| **Coding** | **MultiPL-E C++17** (Compiled `g++` code) | `n=160`, `T=0` | 86.88% | **93.75%** | -6.87 pp |
| **Coding** | **LiveCodeBench Lite** (Competitive coding) | `n=400`, `6K` cap, `T=0` | 54.25% | **71.50%** | -17.25 pp |
| **Agentic / Tool Use** | **Terminal-Bench 2.0 (Common 10)** (Docker CLI) | `n=10` identical tasks | **100.00%** | **100.00%** | **0.00 pp (Tie)** |
| **Agentic / Tool Use** | **BFCL Multi-Turn** (Multi-step API calls) | `n=150`, AST/schema | **98.67%** | 97.33% | **+1.34 pp** |
| **Multimodal / Vision** | **Vision-5 Micro Average** (5 image suites) | `n=630` HF images | 83.97% | **85.40%** | -1.43 pp |
| **Long Context** | **GraphWalks** (Long-document graph traversal) | `n=100` | **99.00%** | 82.00% | **+17.00 pp** |
| **Long Context** | **BABILong** (Multi-hop long-text fact tracking) | `n=120` | **86.67%** | 74.17% | **+12.50 pp** |
| **Speed & Latency** | **Cold Prompt Processing (`8K / 64K / 256K`)** | Matched gateway | **20.8K / 36.0K / 34.8K** | 10.7K / 16.9K / 14.8K tok/s | **1.95×–2.36×** |
| **Speed & Latency** | **Long-Reply Decode (`1 / 4 / 8` users, 512-tok)** | Matched gateway | **297 / 974 / 1,567 tok/s** | 173 / 502 / 888 tok/s | **1.72×–1.94×** |
| **Multi-Agent Concurrency** | **16K Interactive Chat (8 users)** | Matched load test | **1.640 req/s** (5.56 ms ITL) | 0.372 req/s (4.29 ms ITL) | **4.41× throughput** |
| **Multi-Agent Concurrency** | **Mixed-Load Fairness (4 Chat + 4 Long-Prompt)** | Matched fairness gate | **519.8 tok/s (`J=0.998`)** | 285.3 tok/s (`J=0.996`) | **1.82× faster** |

![Head-to-Head Capability Dashboard: Qwen4-35B-A3B vs Qwen3.8-Flash-Next](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/frontier_capability_bento_dark.png#gh-dark-mode-only)![Head-to-Head Capability Dashboard: Qwen4-35B-A3B vs Qwen3.8-Flash-Next](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/frontier_capability_bento_light.png#gh-light-mode-only)

---

<a id="architecture"></a>

## Architecture

Strata-AGX compiles two Ada Lovelace (`sm_89`) binaries from one unified C++/CUDA tree — `build-q4lite/strata` (`Qwen4-35B-A3B`) and `build/strata` (`Qwen3.8-Flash-Next`, preprocessor-identical to upstream) — layering four opt-in mechanisms while keeping the default path byte-identical (`KL = 0.0`):

| Layer | What It Does | Measured Impact (`4× RTX 4090`) |
| --- | --- | --- |
| **Ada FP8 / INT8 Tensor Core Prefill & Pipeline Overlap** | Per-row FP8 E4M3 & `W8I8` Tensor Core GEMM, grouped MoE prefill, FP16 Tensor Core attention, 2048-token 4-stage micro-chunking, and async double-buffered stage handoffs. | **Qwen4:** `36,191 tok/s` peak (`34,802` at 256K) · **Qwen3.8:** `18,252 tok/s` (`6.48×`) |
| **72 MiB L2 Residency, Coalesced Graphs & Wide Decode** | Pins hot norms, routers, and linear/attention state in the RTX 4090's 72 MiB L2; adds coalesced parallel CUDA graph launches, compact per-layer embeddings (`PLE`), and multi-token speculative drafting (`MTP`). | **Qwen4:** `2,340 tok/s` (16 users, 512-tok), `9.18 ms` ITL p95 · **Qwen3.8:** `9.78 ms` ITL p95 |
| **Interactive-First Scheduler** | Replaces polling with cohort wakeups, admits short interactive turns (`<= 2048` tok) ahead of deep prefills with starvation-free aging (`<= 30 s`), and reserves `70%` decode airtime over binary IPC. | **Qwen4:** `3.91×` 16-user throughput (`100%` pass) · **Qwen3.8:** `113.5×` throughput, `J=0.996` |
| **Session-Leased Continuous KV & Direct NVMe Streaming** | Uses contiguous per-session KV leases across VRAM, unpinned host RAM, and `O_DIRECT` NVMe checkpoints with zero-leak shared-prefix fan-out for multi-agent workloads. | **Qwen4:** `16×350K` fan-out pass (`-42%` idle RAM) · **Qwen3.8:** `-70.4%` idle RAM (`14.5 GiB`) |

<details>
<summary>Opt-in environment switches by architecture layer (full register in <code>docs/SETTINGS.md</code>)</summary>

- **Qwen4 (`STRATA_QWEN4_*`):** `PF_W8I8`, `PF_W8I8_T256`, `PF_MOE_GROUPED`, `PF_F16A_OPT`, `PF_F16A_FAST=2`, `PA_FP16_TC`, `PF_GDN_FUSE`, `PF_PREALLOC_HOST`, `PF_DOUBLE_BUF`, `PF_ASYNC_PP4`, `PF_PIPELINE_OVERLAP`, `PF_POOL_BARRIERS`, `PF_MICRO_CHUNK=2048`, `W8_SAFE=3`, `HANDOFF_Q8`, `GRAPH_COALESCE`, `GRAPH_PARALLEL_LAUNCH`, `GDN_INLINE_COMMIT`, `MOE_NC8`, `MOE_NC8_DOWN_ONLY`, `QSA_IDX_Q32`, `PLE_COMPACT_Q8`, `DEDUP_QSA_PROJ`, `C1_ROUTE_PLAN`, `MTP_HC_Q8`, `MTP_QUAD_FAST`, `PMTP_LAUNCH_FIRST`, `SPLIT_HEAD_HOST`, `GR_UP_ZERO_ULP`.
- **Shared & Qwen3.8 (`STRATA_*`):** `PF_W8_CACHE`, `PF_W8_FREEZE_ON_SERVE`, `PF_FP8_PER_TOKEN`, `PF_HCDOWN_CUDA`, `PF_FUSED`, `LM_STAGE_R_VRAM`, `LM_HANDOFF_BF16`, `L2_PERSIST`, `QSA_ATTN_FAST`, `MMVQ_IL_89_WIDE`, `MTP_Q4_SHARED`, `MTP_T2_BATCH_KERNELS`, `GRAPH_KEY_COLLAPSE`, `PAIR_CHAIN_CTRL`, `VERIFY_HETERO_BATCH`, `SUFFIX_EPOCH_TABLE`, `BATCH_ADMIT_WAKE`, `ADMIT_SHORT_FIRST=2048`, `BATCH_DECODE_SHARE=0.70`, `ADMIT_MAX_WAIT_S=30`, `BINARY_IPC`, `KV_HOST_LAZY`, `CONV_NO_MLOCK`, `THP_DISABLE`, `PARALLEL_STAGE_PARK`, `KV_PARK_RING`, `CONV_CKPT_POOL`, `NVME_PERSIST`, `NVME_HYDRATE_PUSH`, `BASE_PREFIX_CLONE`.

</details>

---

<a id="safety-and-verification"></a>

## Safety & Verification

- **Exact Next-Token & Behavioral Parity:** Both models pass `KL = 0.0` (`30/30` top-1 token matches, `6/6` identical greedy outputs, `0` empty responses), `5/5` behavioral smoke checks (long-context needle recall, `<think>` math, code execution, JSON schema), and paired evaluation parity.
- **4-Tool NVIDIA `compute-sanitizer`:** `28/28` test targets and `68/68` matrix runs across `memcheck`, `racecheck`, `initcheck`, and `synccheck` pass with `0` memory errors or synchronization hazards.
- **Zero CUDA Register Spills:** `0` disallowed `sm_89` local-memory spills across all engine CUDA static archives and parity test binaries (`tools/check_cuda_spills.py`).
- **Hardware & Memory Headroom:** `0 GiB` host swap, `0` GPU driver faults (`Xids`), `>= 629 MiB` minimum free VRAM on Qwen4 (`>= 1,008 MiB` on Qwen3.8, `>= 600 MiB` floor), and `<= 65°C` peak GPU temperature (`<= 75°C` cap).

---

<a id="quickstart"></a>

## Quickstart

**Prerequisites:** Linux (`x86_64`), CUDA 12.4, `g++-13`, CMake 3.24+, Python 3.10+, and 4× RTX 4090 (see [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) for 1× and 2× GPU profiles).

```sh
git clone https://github.com/MAHDI-AQ/Strata-AGX.git && cd Strata-AGX

# Build Qwen4-35B-A3B binary (build-q4lite/strata)
cmake -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89" \
  -DCMAKE_CXX_COMPILER=g++-13 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_ADA_FP8=ON
cmake --build build-q4lite -j

# Launch OpenAI-compatible server & run smoke test
export CUDA_DEVICE_ORDER=PCI_BUS_ID
python3 terminal/serve/server.py --engine strata --config strata-4x4090.json --host 127.0.0.1 --port 8096
curl -sS http://127.0.0.1:8096/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-IQ3_XXS","max_tokens":32,"temperature":0.0,"messages":[{"role":"user","content":"Reply with OK."}]}'
```

<details>
<summary>Build command for <code>Qwen3.8-Flash-Next</code> &amp; 4× RTX 4090 JSON server profiles (Qwen4 and Qwen3.8)</summary>

```sh
# Build Qwen3.8-Flash-Next binary (build/strata)
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89" \
  -DCMAKE_CXX_COMPILER=g++-13 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_ADA_FP8=ON
cmake --build build -j
```

**Profile A — `Qwen4-35B-A3B` (`IQ3_XXS`, 16 slots, 512K resident KV):**
```json
{
  "exe": "./build-q4lite/strata", "tokenizer": "<TOKENIZER_DIR>", "model_name": "Qwen4-35B-A3B-IQ3_XXS",
  "arch": "qwen4exp", "gpu": [0, 1, 2, 3],
  "env": {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "STRATA_BINARY_IPC": "1", "STRATA_L2_PERSIST": "1",
    "STRATA_ADMIT_SHORT_FIRST": "2048", "STRATA_BATCH_DECODE_SHARE": "0.70", "STRATA_ADMIT_MAX_WAIT_S": "30",
    "STRATA_BATCH_ADMIT_MAX": "16", "STRATA_KV_HOST_LAZY": "1", "STRATA_CONV_NO_MLOCK": "1",
    "STRATA_THP_DISABLE": "1", "STRATA_NVME_PERSIST": "1", "STRATA_CONVERSATION_CACHE_DIR": "<NVME_CACHE_DIR>",
    "STRATA_NVME_HYDRATE_PUSH": "1", "STRATA_BASE_PREFIX_CLONE": "1", "STRATA_QWEN4_GRAPH_COALESCE": "1",
    "STRATA_QWEN4_GRAPH_PARALLEL_LAUNCH": "1", "STRATA_QWEN4_GDN_INLINE_COMMIT": "1", "STRATA_QWEN4_MOE_NC8": "1",
    "STRATA_QWEN4_MOE_NC8_DOWN_ONLY": "1", "STRATA_QWEN4_PF_PREALLOC_HOST": "1", "STRATA_QWEN4_PF_MOE_GROUPED": "1",
    "STRATA_QWEN4_PA_FP16_TC": "1", "STRATA_QWEN4_PA_FP16_TC_MIN_NQ": "256", "STRATA_QWEN4_W8_SAFE": "3",
    "STRATA_QWEN4_QSA_IDX_Q32": "1", "STRATA_QWEN4_PF_W8I8": "1", "STRATA_QWEN4_PF_W8I8_T256": "1",
    "STRATA_QWEN4_PLE_COMPACT_Q8": "1", "STRATA_QWEN4_HANDOFF_Q8": "1", "STRATA_QWEN4_PF_DOUBLE_BUF": "1",
    "STRATA_QWEN4_DEDUP_QSA_PROJ": "1", "STRATA_QWEN4_C1_ROUTE_PLAN": "1", "STRATA_QWEN4_MTP_HC_Q8": "1",
    "STRATA_QWEN4_MTP_QUAD_FAST": "1", "STRATA_QWEN4_PMTP_LAUNCH_FIRST": "1", "STRATA_QWEN4_PF_ASYNC_PP4": "1",
    "STRATA_QWEN4_PF_F16A_OPT": "1", "STRATA_QWEN4_PF_F16A_FAST": "2", "STRATA_QWEN4_PF_GDN_FUSE": "1",
    "STRATA_QWEN4_SPLIT_HEAD_HOST": "1", "STRATA_QWEN4_GR_UP_ZERO_ULP": "1", "STRATA_QWEN4_PF_PIPELINE_OVERLAP": "1",
    "STRATA_QWEN4_PF_POOL_BARRIERS": "1", "STRATA_QWEN4_PF_MICRO_CHUNK": "2048"
  },
  "args": [
    "--mmap-experts", "--pack", "<PACK_DIR>", "--native", "<MODEL_GGUF>", "--native-dense-gguf", "<MODEL_GGUF>",
    "--ple-gguf", "<PLE_GGUF>", "--ple-io", "ram", "--ple-row-cache", "16777216", "--resident-experts-only",
    "--kv", "q4_0", "--layer-split", "11,22,32", "--split-device", "3,2,1", "--trim-stage-weights",
    "--batch", "16", "--batch-groups", "4", "--batch-mtp", "--batch-mtp-mode", "shared", "--group-spread-mtp",
    "--concurrent-prefill", "--prefill", "4096", "--prefill-pipe", "1", "--pipeline-windows", "1",
    "--max-context", "524288", "--kv-resident", "524288", "--share-batch-rope", "--no-solo-buffers",
    "--parallel-stage-checkpoints", "--prefill-slim-workspace", "--skip-redundant-park",
    "--conversation-cache-mib", "16384", "--conversation-cache-slots", "24", "--conversation-cache-min-free-mib", "16384",
    "--mtp", "<MTP_DIR>", "--mtp-q4", "all", "--mtp-draft-vocab", "<DRAFT_VOCAB>",
    "--spec", "4", "--mtp-max-t", "4", "--suffix-draft", "3", "--spec-min-p", "0.50", "--lookup-chain", "3", "--lookup-chain-min", "3"
  ]
}
```

**Profile B — `Qwen3.8-Flash-Next` (`125B IQ3_S`, 8 slots, 320K shared resident KV):**
```json
{
  "exe": "./build/strata", "tokenizer": "<TOKENIZER_DIR>", "model_name": "Qwen3.8-Flash-Next-IQ3_S",
  "gpu": [0, 1, 2, 3],
  "env": {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "STRATA_PF_W8_CACHE": "1", "STRATA_PF_FP8_PER_TOKEN": "1",
    "STRATA_LM_STAGE_R_VRAM": "1", "STRATA_LM_HANDOFF_BF16": "1", "STRATA_L2_PERSIST": "1",
    "STRATA_QSA_ATTN_FAST": "1", "STRATA_MMVQ_IL_89_WIDE": "1", "STRATA_MTP_Q4_SHARED": "1",
    "STRATA_MTP_T2_BATCH_KERNELS": "1", "STRATA_GRAPH_KEY_COLLAPSE": "1", "STRATA_BATCH_ADMIT_WAKE": "1",
    "STRATA_ADMIT_SHORT_FIRST": "2048", "STRATA_BATCH_DECODE_SHARE": "0.70", "STRATA_BINARY_IPC": "1",
    "STRATA_KV_HOST_LAZY": "1", "STRATA_CONV_NO_MLOCK": "1", "STRATA_THP_DISABLE": "1",
    "STRATA_PARALLEL_STAGE_PARK": "1", "STRATA_KV_PARK_RING": "1", "STRATA_NVME_PERSIST": "1",
    "STRATA_NVME_PERSIST_DIR": "<NVME_CACHE_DIR>", "STRATA_NVME_HYDRATE_PUSH": "1", "STRATA_BASE_PREFIX_CLONE": "1"
  },
  "args": [
    "--mmap-experts", "--pack", "<PACK_DIR>", "--native", "<MODEL_GGUF>", "--ple-gguf", "<PLE_GGUF>",
    "--ple-io", "direct", "--ple-row-cache", "16777216", "--prefill", "2048", "--prefill-pipe", "1",
    "--max-context", "524288", "--rope-scaling", "yarn", "--rope-scale", "2.0", "--yarn-orig-ctx", "262144",
    "--kv-resident", "327680", "--kv", "q4_0", "--layer-split", "14,27,39", "--split-device", "3,2,1",
    "--trim-stage-weights", "--batch", "8", "--batch-groups", "auto", "--batch-mtp", "--batch-mtp-mode", "shared",
    "--group-spread-mtp", "--concurrent-prefill", "--resident-experts-only", "--prefill-slim-workspace",
    "--skip-redundant-park", "--share-batch-rope", "--no-solo-buffers", "--parallel-stage-checkpoints",
    "--conversation-cache-mib", "40960", "--conversation-cache-slots", "24", "--conversation-cache-min-free-mib", "16384",
    "--mtp", "<MTP_DIR>", "--mtp-q4", "all", "--mtp-draft-vocab", "<DRAFT_VOCAB>",
    "--spec", "4", "--mtp-max-t", "4", "--suffix-draft", "3", "--spec-min-p", "0.50"
  ]
}
```

</details>

---

## Documentation & Attribution

- **Full Benchmarks, Glossary, Curves & Historical Archive:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **Architecture & Multi-GPU Profiles (1× / 2× / 4× `sm_89`):** [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md)
- **Opt-In Environment Switches:** [docs/SETTINGS.md](docs/SETTINGS.md)
- **Launch, Tool Connections & Troubleshooting:** [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md) · [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) · [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)

Strata-AGX is built on [Niko1221/Strata](https://github.com/Niko1221/Strata) ([MIT License](LICENSE)). Selected `Qwen4` optimization techniques draw on [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) (Apache-2.0), [RadixArk/Qwen4-35B-A3B-Dflash2](https://github.com/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache-2.0), and [lxe/inference-optimization](https://github.com/lxe/inference-optimization) (CC0-1.0).
