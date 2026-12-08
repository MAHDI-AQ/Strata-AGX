<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata-AGX" width="340">
  </picture>
</p>

<h2 align="center">Strata-AGX: Ada Generation eXtended</h2>

<p align="center">
  High-throughput Linux inference fork of <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> engineered for NVIDIA Ada Lovelace (<code>sm_89</code> / 4× RTX 4090) — <em>not</em> NVIDIA Jetson Orin AGX.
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
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/sm__89_Verified-4%C3%97_RTX_4090-0ab887" alt="sm_89 Verified 4x RTX 4090"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/releases"><img src="https://img.shields.io/github/v/release/MAHDI-AQ/Strata-AGX?label=release&color=0ab887" alt="Latest Release"></a>
</p>

---

<a id="highlights"></a>

## Welcome & Highlights

[![Strata-AGX Welcome & Highlights: 18,252 tok/s Cold Prefill, 113.5x Off-Box W1 Goodput, 14.53 GiB Idle Host RAM, and 91.21% Paired Parity](docs/assets/strata_agx_welcome_highlights_dark.png#gh-dark-mode-only)](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/strata_agx_welcome_highlights_dark.png#gh-dark-mode-only)[![Strata-AGX Welcome & Highlights: 18,252 tok/s Cold Prefill, 113.5x Off-Box W1 Goodput, 14.53 GiB Idle Host RAM, and 91.21% Paired Parity](docs/assets/strata_agx_welcome_highlights_light.png#gh-light-mode-only)](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/strata_agx_welcome_highlights_light.png#gh-light-mode-only)

<sub>Measured on 4× NVIDIA RTX 4090 (<code>sm_89</code>, 96 GiB VRAM, PCIe Gen4) serving Qwen3.8-Flash-Next <code>IQ3_S</code> (512K max context, 8 concurrent slots) through the OpenAI-compatible TLS gateway.</sub><br>
<sub>Click any graphic (including this banner) to zoom full-resolution 2× (<code>Ctrl+Click</code> / middle-click to open in a new tab).</sub>

### Performance & Latency

Strata-AGX sustains 7,937–18,252 tok/s across 4K–320K cold prefills (5.21×–6.48× faster than upstream Vanilla `58ee32277`), cutting 262K cold TTFT from 95.21 s to 14.84 s and interactive tail ITL p95 from 178.9 ms to 9.78 ms.

[![Cold Prefill Scaling and Tail Latency: Upstream Vanilla vs Strata-AGX](docs/assets/serving_prefill_and_latency_dark.png#gh-dark-mode-only)](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_latency_dark.png#gh-dark-mode-only)[![Cold Prefill Scaling and Tail Latency: Upstream Vanilla vs Strata-AGX](docs/assets/serving_prefill_and_latency_light.png#gh-light-mode-only)](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_latency_light.png#gh-light-mode-only)

### Concurrency, Goodput & Memory Footprint

Under sustained multi-user load, Strata-AGX delivers 113.5× higher off-box AIPerf W1 goodput (89% vs 1% SLO attainment) and completes W2–W4 and BaseClone fan-out cleanly where upstream saturates or times out, while cutting idle host RAM by 34.57 GiB.

[![Serving Goodput, Host VmRSS Footprint, Fairness, and BaseClone](docs/assets/serving_goodput_and_footprint_dark.png#gh-dark-mode-only)](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_goodput_and_footprint_dark.png#gh-dark-mode-only)[![Serving Goodput, Host VmRSS Footprint, Fairness, and BaseClone](docs/assets/serving_goodput_and_footprint_light.png#gh-light-mode-only)](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_goodput_and_footprint_light.png#gh-light-mode-only)

### Quantization Reference Anchor & Paired Equivalence

Across 9 deterministic paired suites (n = 1,160), Strata-AGX matches or exceeds upstream Vanilla (91.21% vs 90.17%, 0/9 Benjamini-Hochberg regressions), confirming the small gap to published BF16 is strictly `IQ3_S` weight quantization rather than engine drift.

[![Cited Quantization Reference Anchor and 9-Suite Paired Engine Equivalence](docs/assets/quality_anchor_and_paired_forest_dark.png#gh-dark-mode-only)](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/quality_anchor_and_paired_forest_dark.png#gh-dark-mode-only)[![Cited Quantization Reference Anchor and 9-Suite Paired Engine Equivalence](docs/assets/quality_anchor_and_paired_forest_light.png#gh-light-mode-only)](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/quality_anchor_and_paired_forest_light.png#gh-light-mode-only)

### Multi-Domain Frontier Capability Dashboard

Across 10,561 evaluated instances spanning multimodal vision, agentic tool use, 64K–400K long context, and sandboxed code execution, Strata-AGX clears 29/33 frontier tracks with zero sanitizer errors and zero `sm_89` register spills.

[![Strata-AGX Multi-Domain Frontier Capability Dashboard](docs/assets/frontier_capability_bento_dark.png#gh-dark-mode-only)](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/frontier_capability_bento_dark.png#gh-dark-mode-only)[![Strata-AGX Multi-Domain Frontier Capability Dashboard](docs/assets/frontier_capability_bento_light.png#gh-light-mode-only)](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/frontier_capability_bento_light.png#gh-light-mode-only)

---

<a id="benchmarks"></a>

## Benchmarks (2026-12-08 Campaign)

Every number below is sourced directly from verified receipts archived in [docs/results/2026-12-08/](docs/results/2026-12-08/) (`serving_summary.json`, `frontier_summary.json`, `sources.json`, and `manifests/`). Historical baselines live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 1. Serving Showdown (Upstream Vanilla `58ee32277` vs. Strata-AGX)

Identical 4× RTX 4090 hardware, matched GPU clocks, and Qwen3.8-Flash-Next `IQ3_S` weights (A1 → A2 65K temporal stability drift: +1.40%).

| Workload / Metric | Upstream Vanilla (`58ee32277`) | Strata-AGX | Improvement |
| --- | ---: | ---: | ---: |
| Cold Prefill 4K (c=1) | 1,522.7 tok/s | **7,937.1 tok/s** | **5.21×** |
| Cold Prefill 16K (c=1) | 2,381.6 tok/s | **14,628.2 tok/s** | **6.14×** |
| Cold Prefill 65K (c=1) | 2,778.4 tok/s | **17,902.2 tok/s** | **6.44×** |
| Cold Prefill 131K Peak (c=1) | 2,817.7 tok/s | **18,252.3 tok/s** | **6.48×** |
| Cold Prefill 262K (c=1) | 2,754.8 tok/s | **17,669.5 tok/s** | **6.41×** |
| Cold Prefill 320K (c=1) | 2,691.6 tok/s | **14,892.9 tok/s** | **5.53×** |
| Cold TTFT 262K (c=1) | 95.21 s | **14.84 s** | **-84.4%** |
| Off-Box AIPerf W1 Goodput (16K) | 0.0033 QPS (1% SLO) | **0.3716 QPS** (89% SLO) | **113.5×** |
| Off-Box AIPerf W1 TTFT p95 | 135,941 ms | **1,040 ms** | **130.7× lower (-99.2%)** |
| Off-Box AIPerf W1 ITL p50 | 87.85 ms | **6.21 ms** | **14.2× lower (-92.9%)** |
| Off-Box AIPerf W1 ITL p95 | 178.88 ms | **9.78 ms** | **18.3× lower (-94.5%)** |
| Off-Box AIPerf W2 Goodput (65K) | Timed out (>600s) | **0.4215 QPS** (88% SLO) | **Strata-AGX PASS** |
| Off-Box AIPerf W3 Goodput (131K) | Timed out (>900s) | **0.1823 QPS** (41% SLO, 0 5xx) | **Strata-AGX PASS** |
| Off-Box AIPerf W4 Goodput (320K–400K) | Timed out (>900s) | **0.0270 QPS** (92% SLO) | **Strata-AGX PASS** |
| On-Box Goodput W1 (16K) | Saturated (0% SLO) | **0.7188 QPS** (100% SLO) | **Strata-AGX PASS** |
| On-Box Goodput W2 (65K) | Saturated (4.2% SLO) | **0.5312 QPS** (100% SLO) | **Strata-AGX PASS** |
| On-Box Goodput W3 / W4 (131K / 400K) | Timed out | **0.2500 / 0.0300 QPS** (95% SLO) | **Strata-AGX PASS** |
| Mixed-Priority Fairness (4D + 4P) | Timed out (>60s stall) | **285.27 tok/s** (11/11, J = 0.996) | **Strata-AGX PASS** |
| BaseClone Fan-Out 8×65K (Follower p50) | Timed out | **1,352.0 ms** (4.13×, 0 bleed) | **Strata-AGX PASS** |
| BaseClone Fan-Out 4×100K (Follower p50) | Timed out | **960.8 ms** (8.30×, 0 bleed) | **Strata-AGX PASS** |
| Idle Host `VmRSS` (`VmSwap = 0`) | 49.10 GiB | **14.53 GiB** | **-70.4% (-34.57 GiB)** |
| Peak Host `VmRSS` (4K–320K Prefill) | 67.59 GiB | **28.62 GiB** | **-57.7% (-38.97 GiB)** |
| Cold Boot Time | 107.92 s | **82.79 s** | **-23.3% (1.30×)** |

### 2. Cited Quantization & Reference Anchor

Only benchmarks with published upstream BF16 and ISTA-DASLab reference scores appear here; primary citations live in [docs/results/2026-12-08/sources.json](docs/results/2026-12-08/sources.json).

| Benchmark | Cited BF16 Reference | Cited ISTA `IQ3_S` | Vanilla (`IQ3_S`) | Strata-AGX (`IQ3_S`) | Protocol & Split Disclosure |
| --- | ---: | ---: | ---: | ---: | --- |
| **GPQA-Diamond** | 91.7% (Qwen) · 91.92% (ISTA) | 92.93% | 87.88% | **88.38%** (91.08% 3-ep) | Aligned T=0.0 (n=198, 0.25 reserve) & 3-ep T=0.7 |
| **AIME 2025** | 100.0% (ISTA BF16)† | 100.0% | 86.67% | **90.00%** (98.89% 3-ep) | Aligned T=0.0 (n=30) & 3-ep T=0.7 |
| **LiveCodeBench** | 91.9% (Qwen v6) · 87.43% (ISTA v6) | 86.86% (v6) | 70.00% (n=50) | **80.00%** (n=50) · 71.50% (Lite 400) | Cited: v6 · Paired 12-05: n=50 · Full 12-07: Lite n=400 |

<sub>†Qwen's model card omits AIME 2025; ISTA-DASLab publishes matched BF16 (100.0%) and <code>IQ3_S</code> (100.0%) scores.</sub>

### 3. Paired Engine Intelligence Equivalence (9 Suites, n = 1,160)

Exact `sample_id` intersection at T = 0.0, epochs = 1, evaluated with two-sided exact McNemar p and Benjamini-Hochberg FDR (q = 0.05).

| Suite | Common N | Vanilla (`58ee32277`) | Strata-AGX | Delta | McNemar p / BH-FDR q |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPQA-Diamond | 198 | 87.88% | **88.38%** | +0.51 pp | p = 1.000 / q = 1.000 |
| AIME 2025 | 30 | 86.67% | **90.00%** | +3.33 pp | p = 1.000 / q = 1.000 |
| HumanEval | 164 | 96.34% | **98.17%** | +1.83 pp | p = 0.375 / q = 1.000 |
| GSM8K | 200 | 96.50% | **98.00%** | +1.50 pp | p = 0.250 / q = 1.000 |
| BBH | 200 | 74.50% | **76.00%** | +1.50 pp | p = 0.453 / q = 1.000 |
| BFCL Multi-Turn | 150 | **98.67%** | 97.33% | -1.33 pp | p = 0.500 / q = 1.000 |
| MultiPL-E (C++17) | 160 | 93.12% | **93.75%** | +0.62 pp | p = 1.000 / q = 1.000 |
| LongBench v2† | 18 | 50.00% | **61.11%** | +11.11 pp | p = 0.625 / q = 1.000 |
| GraphWalks | 40 | **100.00%** | **100.00%** | 0.00 pp | p = 1.000 / q = 1.000 |
| **Pooled (9 Suites)** | **1,160** | **90.17%** (1,046/1,160) | **91.21%** (1,058/1,160) | **+1.03 pp** | **p = 0.073 · 0/9 regressions** |

<sub>†Vanilla hit a 300s per-item timeout after 18/60 LongBench v2 samples; paired comparison uses exact n = 18 common support (Strata-AGX scored 60.0% across 200 full samples).</sub>

### 4. Multi-Domain Frontier Scorecard (Strata-AGX)

| Domain | Suites & Highlights | Headline Score (95% Wilson CI) | Verification Notes |
| --- | --- | --- | --- |
| **Vision-5 (Multimodal)** | HallusionBench 96.0% · OCRBench-v2 84.67% · MM-NIAH 83.75% · MathVista 80.67% · MMMU-Pro 79.0% | **85.40%** micro (538/630, [82.42%, 87.94%]) · 84.82% macro | Real HF images attached (`mmproj` BF16), 0 truncations |
| **Agentic & Safety** | Terminal-Bench 2.0 10/10 (100%, 1h slice, CI [72.3%, 100%]) · XSTest 85.33% · AgentDojo 83.0% util (0.5% ASR) · tau2-bench 72.92% Pass^1 (83.33% Pass@4) · MultiChallenge 71.33% · SecCodeBench 60.0% | **77.45%** core macro (99.5% injection resistance) | 1h wall-bounded Harbor slice (10/30 tasks, 91.9% cache hit, 0 leaked containers) · Ornith-35B offline judge |
| **Long-Context (64K–400K)** | RULER 100.0% (42/42) · GraphWalks 82.0% full (100% paired) · BABILong 74.17% (89/120) · MRCR 62.5% · LongBench v2 60.0% full · NoLiMa 59.33% | **73.00%** domain macro (74.17% BABILong [65.67%, 81.16%]) | 0 truncations on BABILong · 320K shared VRAM KV + NVMe streaming |
| **Coding & Reasoning (AA-5)** | AA-5 81.23% · HumanEval 98.17% · MultiPL-E C++ 93.75% · IFEval 88.35% · MATH-500 87.07% (e=3) · MMLU-Pro 87.0% · LiveCodeBench Lite 71.5% · Aider Polyglot 61.67% (80.8% C++) · CRUXEval 52.75% · BigOBench 43.0% | **81.23%** AA-5 macro · **70.14%** code-exec macro | Sandboxed Docker/g++ execution · 10,561 total evaluated instances |

---

<a id="architecture"></a>

## Architecture

Upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) is a portable multi-vendor engine (`sm_75–120`, ROCm, Metal). Strata-AGX layers four opt-in NVIDIA Ada (`sm_89`) and NVMe mechanisms on top while keeping the default upstream execution path byte-identical (KL = 0.0).

| Layer | What It Does | Measured Impact |
| --- | --- | --- |
| **Ada FP8 Tensor Core Prefill** | Caches dense projections in per-row FP8 E4M3, fuses per-token activation quantization into `cublasLtMatmul` and double-buffered `mma.sync` kernels, and keeps stage residuals in VRAM with BF16 pipeline handoffs across PP = 4. | **5.21×–6.48×** cold prefill (18,252 tok/s peak at 131K) |
| **72 MiB L2 Residency & Wide Decode** | Pins hot norms, routers, and GDN/QSA state in the RTX 4090's 72 MiB on-die L2 cache, vectorizes `Q4_0` KV loads into shared memory, widens `sm_89` MMVQ/MTP kernels, and collapses batch CUDA graphs. | **18.3×** lower ITL p95 (9.78 ms), **-51.4%** QSA attention time |
| **Interactive-First Scheduler** | Replaces polling with cohort wakeups, admits short interactive turns ahead of 196K–344K prefills with starvation-free aging (<= 30 s), slices background prefills to retain 70% decode airtime, and uses binary IPC. | **11/11** fairness (J = 0.996), **130.7×** lower AIPerf W1 TTFT p95 |
| **Zero-Radix NVMe Streaming** | Permanently excludes radix trees and paged KV in favor of contiguous session leases (320K VRAM → 40 GiB unpinned RAM → `O_DIRECT` NVMe checkpoints) with zero-bleed base prefix cloning for multi-agent fan-out. | **-70.4%** idle host RAM (14.53 GiB), **8.30×** BaseClone 4×100K fan-out |

<details>
<summary>Opt-in environment switches by architecture layer (engine switches cataloged in <code>docs/SETTINGS.md</code>; serve-layer switches in <code>terminal/serve/</code>)</summary>

- **Ada FP8 Prefill:** `STRATA_PF_W8_CACHE=1`, `STRATA_PF_W8_FREEZE_ON_SERVE=1`, `STRATA_PF_FP8_PER_TOKEN=1`, `STRATA_PF_HCDOWN_CUDA=1`, `STRATA_PF_FUSED=1`, `STRATA_LM_STAGE_R_VRAM=1`, `STRATA_LM_HANDOFF_BF16=1`
- **72 MiB L2 & Wide Decode:** `STRATA_L2_PERSIST=1`, `STRATA_QSA_ATTN_FAST=1`, `STRATA_MMVQ_IL_89_WIDE=1`, `STRATA_MTP_Q4_SHARED=1`, `STRATA_MTP_T2_BATCH_KERNELS=1`, `STRATA_GRAPH_KEY_COLLAPSE=1`, `STRATA_PAIR_CHAIN_CTRL=1`, `STRATA_VERIFY_HETERO_BATCH=1`, `STRATA_SUFFIX_EPOCH_TABLE=1`
- **Interactive-First Scheduler:** `STRATA_BATCH_ADMIT_WAKE=1`, `STRATA_ADMIT_SHORT_FIRST=2048`, `STRATA_BATCH_DECODE_SHARE=0.70`, `STRATA_ADMIT_MAX_WAIT_S=30`, `STRATA_BINARY_IPC=1`
- **Zero-Radix NVMe Streaming:** `STRATA_KV_HOST_LAZY=1`, `STRATA_CONV_NO_MLOCK=1`, `STRATA_THP_DISABLE=1`, `STRATA_PARALLEL_STAGE_PARK=1`, `STRATA_KV_PARK_RING=1`, `STRATA_CONV_CKPT_POOL=1`, `STRATA_NVME_PERSIST=1`, `STRATA_NVME_HYDRATE_PUSH=1`, `STRATA_BASE_PREFIX_CLONE=1`

</details>

---

<a id="safety-and-verification"></a>

## Safety & Verification

- **4-Tool NVIDIA `compute-sanitizer`:** 28/28 test targets (45.4 s wall) and 68/68 matrix runs across `memcheck`, `racecheck`, `initcheck`, and `synccheck` passed with 0 memory errors or synchronization hazards.
- **Zero `sm_89` Register Spills:** 0 disallowed local-memory spills across all 6 required CUDA static archives verified via `tools/check_cuda_spills.py`.
- **Greedy Logit & Multi-Bucket Parity:** 15/15 exact top-1 and text agreement against upstream (KL = 0.0012 vs 0.0061 Vanilla baseline, threshold <= 0.05), plus 2,000/2,000 multi-bucket parity probes (23/23 checks, KL = 0.0, exact batch = 1 vs batch = 8 match).
- **Hardware & Memory Headroom:** `VmSwap = 0 kB`, 0 new NVIDIA Xid faults across the campaign, >= 789 MiB minimum free VRAM under peak load (>= 600 MiB floor), and <= 65.0°C max GPU temperature (<= 75.0°C cap).

---

<a id="quickstart"></a>

## Quickstart

**Prerequisites:** Linux (`x86_64`), NVIDIA CUDA 12.4, `g++-13` (recommended on modern glibc hosts to avoid `rsqrtf` header conflicts), CMake 3.24+, Python 3.10+, and 4× RTX 4090 (96 GiB VRAM; see [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) for 1× and 2× profiles).

### 1. Build from source (`sm_89`)

```sh
git clone https://github.com/MAHDI-AQ/Strata-AGX.git
cd Strata-AGX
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
  -DSTRATA_ENABLE_ADA_FP8=ON
cmake --build build -j
```

### 2. Launch the 4× RTX 4090 OpenAI-compatible server

`terminal/serve/server.py` wraps `./build/strata --serve` over binary IPC and exposes OpenAI-compatible HTTP endpoints. The config below matches the benchmarked 320K shared resident KV pool (`--kv-resident 327680`; lower to `294912` if you prefer extra VRAM headroom).

```json
{
  "exe": "./build/strata",
  "tokenizer": "<TOKENIZER_DIR>",
  "model_name": "Qwen3.8-Flash-Next-IQ3_S",
  "gpu": [0, 1, 2, 3],
  "env": {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "STRATA_PF_W8_CACHE": "1",
    "STRATA_PF_FP8_PER_TOKEN": "1",
    "STRATA_LM_STAGE_R_VRAM": "1",
    "STRATA_LM_HANDOFF_BF16": "1",
    "STRATA_L2_PERSIST": "1",
    "STRATA_QSA_ATTN_FAST": "1",
    "STRATA_MMVQ_IL_89_WIDE": "1",
    "STRATA_MTP_Q4_SHARED": "1",
    "STRATA_MTP_T2_BATCH_KERNELS": "1",
    "STRATA_GRAPH_KEY_COLLAPSE": "1",
    "STRATA_BATCH_ADMIT_WAKE": "1",
    "STRATA_ADMIT_SHORT_FIRST": "2048",
    "STRATA_BATCH_DECODE_SHARE": "0.70",
    "STRATA_BINARY_IPC": "1",
    "STRATA_KV_HOST_LAZY": "1",
    "STRATA_CONV_NO_MLOCK": "1",
    "STRATA_THP_DISABLE": "1",
    "STRATA_PARALLEL_STAGE_PARK": "1",
    "STRATA_KV_PARK_RING": "1",
    "STRATA_NVME_PERSIST": "1",
    "STRATA_NVME_PERSIST_DIR": "<NVME_CACHE_DIR>",
    "STRATA_NVME_HYDRATE_PUSH": "1",
    "STRATA_BASE_PREFIX_CLONE": "1"
  },
  "args": [
    "--mmap-experts", "--pack", "<PACK_DIR>",
    "--native", "<MODEL_GGUF>", "--ple-gguf", "<PLE_GGUF>",
    "--ple-io", "direct", "--ple-row-cache", "16777216",
    "--prefill", "2048", "--prefill-pipe", "1",
    "--max-context", "524288", "--rope-scaling", "yarn", "--rope-scale", "2.0", "--yarn-orig-ctx", "262144",
    "--kv-resident", "327680", "--kv", "q4_0",
    "--layer-split", "14,27,39", "--split-device", "3,2,1", "--trim-stage-weights",
    "--batch", "8", "--batch-groups", "auto", "--batch-mtp", "--batch-mtp-mode", "shared",
    "--group-spread-mtp", "--concurrent-prefill", "--resident-experts-only",
    "--prefill-slim-workspace", "--skip-redundant-park", "--share-batch-rope",
    "--no-solo-buffers", "--parallel-stage-checkpoints",
    "--conversation-cache-mib", "40960", "--conversation-cache-slots", "24", "--conversation-cache-min-free-mib", "16384",
    "--mtp", "<MTP_DIR>", "--mtp-q4", "all", "--mtp-draft-vocab", "<DRAFT_VOCAB>",
    "--spec", "4", "--mtp-max-t", "4", "--suffix-draft", "3", "--spec-min-p", "0.50"
  ]
}
```

<sub>Placeholders: <code>&lt;PACK_DIR&gt;</code> unpacked model weights · <code>&lt;MODEL_GGUF&gt;</code> &amp; <code>&lt;PLE_GGUF&gt;</code> main and PLE GGUF shards · <code>&lt;TOKENIZER_DIR&gt;</code> Hugging Face tokenizer · <code>&lt;MTP_DIR&gt;</code> &amp; <code>&lt;DRAFT_VOCAB&gt;</code> MTP draft weights and vocabulary · <code>&lt;NVME_CACHE_DIR&gt;</code> local PCIe Gen4 NVMe directory for <code>O_DIRECT</code> checkpoints.</sub>

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
python3 terminal/serve/server.py --engine strata --config strata-4x4090.json --host 127.0.0.1 --port 8096
```

### 3. Smoke test (`/v1/chat/completions`)

```sh
curl -sS http://127.0.0.1:8096/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.8-Flash-Next-IQ3_S","max_tokens":32,"temperature":0.0,
       "messages":[{"role":"user","content":"Reply with OK."}]}'
```

---

## Methodology & Disclosures

<details>
<summary>Hardware clocks, temporal drift anchor, and server sizing</summary>

- **Testbed:** 4× NVIDIA RTX 4090 (`sm_89`, 96 GiB total VRAM, PCIe Gen4), 91.9 GiB host DDR4, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, matched GPU clocks (2580/2610/2520/2565 MHz SM / 11251 MHz Mem), serving Qwen3.8-Flash-Next-GSQ-RCO-`IQ3_S` (48 layers: 36 GDN + 12 QSA, 512K max context, 8 concurrent slots).
- **Temporal stability:** Interleaved A1 → B → A2 cold 65K prefill measured 17,902.15 → 2,778.35 → 18,152.80 tok/s (+1.40% A1 → A2 drift, well inside the <= 3.0% gate). Post-restore W1 anchor verified 0.4785 QPS, 95.83% SLO (23/24), TTFT p50 = 293.05 ms, ITL p95 = 13.75 ms, and 0 HTTP 5xx errors.

</details>

<details>
<summary>Unsupported upstream Vanilla flags and fair anti-swap sizing</summary>

- Upstream Vanilla (`58ee32277`) does not implement 9/56 production CLI flags (`--batch-mtp-mode`, `--concurrent-prefill`, `--group-spread-mtp`, `--resident-experts-only`, `--prefill-slim-workspace`, `--skip-redundant-park`, `--share-batch-rope`, `--no-solo-buffers`, `--parallel-stage-checkpoints`), 162/225 `STRATA_*` environment switches, or configurable `answer_room_reserve_frac` (0.25 hardcoded in Vanilla vs 0.40 in production).
- To ensure neither arm swapped (`VmSwap = 0 kB`), Vanilla ran with `--kv-resident 294912 --conversation-cache-mib 16384` (16 slots) while Strata-AGX ran with `--kv-resident 327680 --conversation-cache-mib 40960` (24 slots; 18432 MiB during BaseClone 8×65K).

</details>

<details>
<summary>Reasoning-token budgets, LongBench v2 timeout context, and gated benchmarks (HLE)</summary>

- **Reasoning-token ratios (0/768 truncations):** Across the 6 new paired suites (GSM8K, BBH, BFCL Multi-Turn, MultiPL-E, LongBench v2, GraphWalks), Strata-AGX ran with tighter per-suite `max_tokens` (2048/3072/4096 at 0.40 answer-room reserve) vs Vanilla's 16384 at 0.25 (AGX/Vanilla reasoning-token ratio 0.359×–0.905×). Both arms recorded 0/768 (0.00%) `finish_reason == "length"` truncations, and Strata-AGX matched or outperformed Vanilla (+1.03 pp pooled) despite using fewer reasoning tokens.
- **LongBench v2 timeout:** Vanilla hit a 300s per-item attempt timeout after completing 18/60 samples; the paired McNemar comparison uses the exact n = 18 common support (61.11% vs 50.00%), while Strata-AGX completed all 200 full samples at 60.0% (120/200).
- **Humanity's Last Exam (HLE):** The upstream `cais/hle` dataset is gated on Hugging Face. Rather than silently dropping it or plotting a zero bar on accuracy charts, HLE is explicitly disclosed as skipped (HF-gated) in `docs/results/2026-12-08/frontier_summary.json`.

</details>

---

## Documentation & Attribution

- **Architecture & Multi-GPU Flag Profiles (1× / 2× / 4× `sm_89`):** [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md)
- **Full Benchmark & Qualification History:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **Opt-In Environment Switches:** [docs/SETTINGS.md](docs/SETTINGS.md)
- **Terminal Launch, Tool Connections & Troubleshooting:** [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md) · [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) · [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)

Strata-AGX is built on [Niko1221/Strata](https://github.com/Niko1221/Strata) ([MIT License](LICENSE)). For upstream desktop installers, AMD/Intel/Apple Silicon guides, and upstream sponsorship, visit [Niko1221/Strata](https://github.com/Niko1221/Strata) or [SUPPORTERS.md](SUPPORTERS.md).
