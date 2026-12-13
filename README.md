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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/strata_agx_welcome_highlights_dark.png">
  <img src="docs/assets/strata_agx_welcome_highlights_light.png" alt="Strata-AGX Dual-Model Highlights: Qwen4-35B-A3B 7.28x AIPerf W1 Goodput (100% SLO), 40,097.5 tok/s 256K Prefill, 2,490.32 tok/s c=16 10-Run Median, 83.33% Harbor TB2, 94.4% MRCR, 82.5% LiveBench, and Qwen3.8-Flash-Next 18,252 tok/s Cold Prefill & 91.21% Paired Parity" width="100%">
</picture>

<sub>Measured on 4× NVIDIA RTX 4090 (<code>sm_89</code>, 96 GiB VRAM, PCIe Gen4) serving <strong>Qwen4-35B-A3B</strong> (<code>IQ3_XXS</code>, Pure <code>c=16</code> 512K) and <strong>Qwen3.8-Flash-Next</strong> (125B flagship, <code>IQ3_S</code>, 512K, 8 slots) through the OpenAI-compatible TLS gateway.</sub><br>
<sub>Click any graphic below to expand it full-screen in GitHub's image viewer.</sub>

### Performance & Latency

On **Qwen4-35B-A3B** (`Pure c=16 512K`), Strata-AGX `v0.2.29-agx` (`a754e3e24`) reaches **19,535.7 tok/s** (`2.23×`) at 8K, **38,711.9 tok/s** (`+93.2%`) at 64K, and **40,097.5 tok/s** (`+79.3%`) at 256K cold prefill; decodes at **258.9 tok/s** (`c=1`, `4.72 ms` ITL), **826.6 tok/s** (`c=4`, `5.55 ms` ITL), and **2,490.32 tok/s** 10-run median / **2,452.90 tok/s** mean at `c=16` (`512`-tok, `itl_p50 = 8.271 ms`); and delivers **265.95 tok/s** and **7.28×** higher AIPerf W1 goodput (`2.4564` vs `0.3373 QPS`, **100% SLO**) while cutting tail ITL p95 by **-91.2%** (`9.18 ms` vs `103.88 ms` Vanilla `v0.2.29`). On **Qwen3.8-Flash-Next** (`125B`), Strata-AGX sustains 7,937–18,252 tok/s across 4K–320K cold prefills (5.21×–6.48× faster than upstream Vanilla `58ee32277`), cutting 262K cold TTFT from 95.21 s to 14.84 s and interactive tail ITL p95 from 178.9 ms to 9.78 ms.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/serving_prefill_and_latency_dark.png">
  <img src="docs/assets/serving_prefill_and_latency_light.png" alt="Prefill Scaling and Tail Latency: Qwen4-35B-A3B and Qwen3.8-Flash-Next" width="100%">
</picture>

### Concurrency, Goodput & Memory Footprint

Under sustained multi-user load, Strata-AGX achieves **2.4564 QPS** (`100.0%` SLO `30/30`, `265.95 tok/s`, `629 MiB` min free VRAM, `0` HTTP 5xx) on Qwen4 `Pure c=16 512K` where Vanilla `v0.2.29` fails VRAM safety (`125 MiB` free, `26.7%` SLO), delivers **3.91×** higher goodput even against best-configured 320K Vanilla (`0.6283 QPS`), and passes **BaseClone 16w 350K** (`10,543.3 ms` follower p50, `0` bleed, `1.0` recall). On Qwen3.8-Flash-Next, Strata-AGX delivers 113.5× higher off-box AIPerf W1 goodput (89% vs 1% SLO) while cutting idle host RAM by 34.57 GiB (`14.53 GiB` vs `49.10 GiB`, `VmSwap = 0`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/serving_goodput_and_footprint_dark.png">
  <img src="docs/assets/serving_goodput_and_footprint_light.png" alt="Dual-Model Serving Goodput, Host VmRSS Footprint, Fairness, and BaseClone" width="100%">
</picture>

### Quantization Reference Anchor & Paired Equivalence

On **Qwen4-35B-A3B** (`a754e3e24`), Strata-AGX maintains **Suite A KL = 0.0** (`30/30` top-1, `6/6` gen exact), **5/5** behavioral smoke PASS, **94.4% MRCR** (`n=72`), **82.5% LiveBench** (`n=200`), and **80.49% HumanEval+** (`decc11570`, `KL = 0.0` invariant), while **Qwen3.8-Flash-Next** passes Dual-Model Non-Regression (`build/strata`, `KL = 0.0`, `30/30`). On **Qwen3.8-Flash-Next**, across 9 deterministic paired suites (n = 1,160), Strata-AGX matches or exceeds upstream Vanilla (91.21% vs 90.17%, 0/9 Benjamini-Hochberg regressions).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/quality_anchor_and_paired_forest_dark.png">
  <img src="docs/assets/quality_anchor_and_paired_forest_light.png" alt="Cited Quantization Reference Anchor, Qwen4 Track A Parity, and 9-Suite Paired Engine Equivalence" width="100%">
</picture>

### Multi-Domain Frontier Capability Dashboard

On **Qwen4-35B-A3B**, Strata-AGX completes all 30/30 **Harbor Terminal-Bench 2.0** trials at **83.33% (`25/30`, 94.45% cache hit)** alongside **83.97% Vision-5** (`529/630`, `98.75%` MM-NIAH) and **83.16% Long-Context** (`99.0%` GraphWalks, `94.4%` MRCR). On **Qwen3.8-Flash-Next**, Strata-AGX clears 29/33 frontier tracks across 10,561 instances (**85.40% Vision-5**, **81.23% AA-5**, **100% RULER**), with zero sanitizer errors and zero `sm_89` register spills.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/frontier_capability_bento_dark.png">
  <img src="docs/assets/frontier_capability_bento_light.png" alt="Strata-AGX Dual-Model Multi-Domain Frontier Capability Dashboard" width="100%">
</picture>

---

<a id="benchmarks"></a>

## Benchmarks (2026-12-13 & 2026-12-08 Campaigns)

Every number below is sourced directly from verified receipts archived in [docs/results/2026-12-13/stage5_final_receipts.json](docs/results/2026-12-13/stage5_final_receipts.json), [docs/results/2026-12-13/qwen4_summary.json](docs/results/2026-12-13/qwen4_summary.json), and [docs/results/2026-12-08/](docs/results/2026-12-08/) (`serving_summary.json`, `frontier_summary.json`, `sources.json`, and `manifests/`). Full serving matrices and historical baselines live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Track A: `Qwen4-35B-A3B` Head-to-Head (`Vanilla v0.2.29` vs. `Strata-AGX v0.2.29-agx`)

Identical 4× RTX 4090 hardware and `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` + `mmproj-BF16` + `ngram-BF16` weights (`0` HTTP 5xx, `VmSwap = 0 kB`, `0` Xids on Strata-AGX).

| Workload / Suite | Vanilla `v0.2.29` (`c6957016d`, Pure 512K) | Vanilla `v0.2.29` (`c6957016d`, Best 320K) | Strata-AGX (`decc11570`, Pure 512K) | Strata-AGX (`a754e3e24`, Pure 512K) | AGX (`a754e3e24`) vs. Vanilla |
| --- | ---: | ---: | ---: | ---: | ---: |
| **AIPerf W1 Goodput (`c=16`)** | 0.3373 QPS (26.7% SLO) | 0.6283 QPS (43.3% SLO) | 1.7457 QPS (86.7% SLO) | **2.4564 QPS (100.0% SLO)** | **7.28×** vs 512K · **3.91×** vs 320K |
| **AIPerf W1 Completed QPS (`c=16`)** | 1.2648 QPS | 1.4499 QPS | 2.0143 QPS | **2.4564 QPS** | **+94.2%** vs 512K · **+69.4%** vs 320K |
| **AIPerf W1 Output Throughput (`c=16`)** | 141.81 tok/s | 161.74 tok/s | 231.46 tok/s | **265.95 tok/s** | **+87.5%** vs 512K · **+64.4%** vs 320K |
| **AIPerf W1 TTFT p50 / p95 (`c=16`)** | 1,353.5 / 6,517.5 ms | 511.7 / 2,128.9 ms | 308.6 / 1,368.5 ms | **141.1 / 387.7 ms** | **-89.6% / -94.1%** vs 512K |
| **AIPerf W1 ITL p50 / p95 (`c=16`)** | 28.75 / 103.88 ms | 14.19 / 42.87 ms | 3.89 / 4.96 ms | **3.95 / 9.18 ms** | **-86.3% / -91.2%** vs 512K |
| **Min Free VRAM & HW Safety** | 125 MiB (HW FAIL) | 1,867 MiB (PASS) | 1,239 MiB (PASS) | **629 MiB (PASS)** | **Safe >= 600 MiB floor** |
| **`inspect_mrcr` (400K)** | Timed out (0/96) | 86.32% (95/96) | 89.58% (96/96) | **94.40% (72/72)** | **+8.08 pp** vs best Vanilla |
| **`inspect_livebench` (n = 200)** | 83.00% (200/200) | 86.50% (200/200) | 87.00% (200/200) | **82.50% (200/200)** | **KL = 0.0** (`30/30`, `6/6`) |
| **`inspect_coding` (`HumanEval+`, n = 164)** | 75.61% (164/164) | 79.27% (164/164) | **80.49% (164/164)** | **KL = 0.0** (`5/5` behav) | **+4.88 pp** vs 512K · **+1.22 pp** vs 320K |

#### Stage 5 Engine Throughput & Dual-Model Non-Regression (`perf/qwen4-final`, `a754e3e24`)

| Metric | `Qwen4-35B-A3B` (`build-q4lite/strata`) | `Qwen3.8-Flash-Next` (`build/strata`) | Verification Gate |
| --- | ---: | ---: | --- |
| **Cold Prefill `8K / 64K / 256K`** | **19,535.7** (`2.23×`) / **38,711.9** (`+93.2%`) / **40,097.5 tok/s** (`+79.3%`) | **15,735.9 tok/s** (`64K` check) | `VmSwap = 0` · `0` Xids |
| **Decode `c=1 / c=4`** | **258.9 tok/s** (`4.72 ms` ITL) / **826.6 tok/s** (`5.55 ms` ITL) | **150.2 tok/s** (`c=1`) | `min_vram >= 629 MiB` |
| **Decode `c=16` (10-Run `512`-tok Gate)** | **2,490.32 tok/s** median · **2,452.90 tok/s** mean (`itl_p50 = 8.271 ms`) | `1,286 MiB` free · `41°C` | `16/16` × 10 reps · `54°C` |
| **Parity, Behavioral & BaseClone** | **Suite A KL = 0.0** (`30/30`, `6/6`) · **5/5** behav · **BaseClone 16w 350K PASS** | **KL = 0.0** (`30/30`, `6/6`, `0` empty) | Dual-Model Non-Regression **PASS** |

### Track B: Cross-Arm Reference Anchor & Dual-Model Frontier Comparison

#### B1. Cited Quantization Anchor (`Qwen4 BF16` vs. `ISTA-DASLab IQ3_XXS` vs. `Vanilla` vs. `Strata-AGX`)

Primary references: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`xhigh` reasoning effort, BF16 n-gram table) and [docs/results/2026-12-08/sources.json](docs/results/2026-12-08/sources.json).

| Benchmark | Qwen4 BF16 (ISTA Card) | ISTA-DASLab `IQ3_XXS` | Vanilla (`58ee32277`, Qwen3.8) | Strata-AGX Qwen4 (`IQ3_XXS`) | Strata-AGX Qwen3.8-Flash-Next (`IQ3_S`) | Protocol & Split Disclosure |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **AIME 2025** | 95.33% (10-run) | 95.00% (10-run) | 86.67% (n=30) | **86.67%** (T=0, n=30 · 73.33% e=3) | **90.00%** (T=0 · 98.89% 3-ep) | Cited: `xhigh` 10-run · AGX: `T=0.0` & 3-ep `T=0.7` |
| **GPQA-Diamond** | 88.72% (3-run) | 87.54% (3-run) | 87.88% (n=198) | **74.75%** (n=198) | **88.38%** (T=0 · 91.08% 3-ep) | Cited: `xhigh` 3-run · AGX: `n=198` |
| **LiveCodeBench** | 70.86% (v6, 3-run) | 71.24% (v6, 3-run) | 70.00% (n=50) | **54.25%** (Lite 400) | **71.50%** (Lite 400 · 80.00% n=50) | Cited: v6 · AGX: Code Generation Lite `n=400` |

#### B2. Dual-Model Frontier Scorecard (`Strata-AGX Qwen4-35B-A3B` vs. `Strata-AGX Qwen3.8-Flash-Next`)

| Domain | Strata-AGX `Qwen4-35B-A3B` (`IQ3_XXS`, 2026-12-13) | Strata-AGX `Qwen3.8-Flash-Next` (`IQ3_S`, 2026-12-08) | Verification Notes |
| --- | --- | --- | --- |
| **Harbor Terminal-Bench 2.0** | **83.33%** (25/30 full suite, 94.45% cache hit, 21.58M in / 3.42M out) | **100.0%** (10/10 1h wall-bounded slice, 91.9% cache hit) | Full Docker sandboxed agentic benchmark (`0` leaked containers) |
| **Vision-5 (Multimodal)** | **83.97%** micro (529/630) · 84.62% macro (MM-NIAH 98.75%, Hallusion 94.0%, OCRv2 81.33%, MathVista 76.0%, MMMU-Pro 73.0%) | **85.40%** micro (538/630) · 84.82% macro (Hallusion 96.0%, OCRv2 84.67%, MM-NIAH 83.75%, MathVista 80.67%, MMMU-Pro 79.0%) | Real HF images attached (`mmproj` BF16), `0` truncations |
| **Long-Context (64K–400K)** | **83.16%** 6-suite macro (GraphWalks 99.0%, MRCR 94.40%, RULER 88.89%, BABILong 86.67%, NoLiMa 80.0%, LongBench v2 50.0%) | **73.00%** 6-suite macro (RULER 100.0%, GraphWalks 82.0%, BABILong 74.17%, MRCR 62.5%, LongBench v2 60.0%, NoLiMa 59.33%) | Zero-radix session lease + `O_DIRECT` NVMe streaming |
| **Agentic & Safety** | XSTest 81.33% · MultiChallenge 72.67% (109/150) · tau2-bench 65.00% macro (Telecom 77.5%, Airline 66.25%, Retail 51.25%) · SecCodeBench 37.0% | XSTest 85.33% · AgentDojo 83.0% (0.5% ASR) · tau2-bench 72.92% Pass^1 · MultiChallenge 71.33% · SecCodeBench 60.0% | Independent offline judge (`Ornith-1.5-35B-Q4_K_M`, `T=0.0`) |
| **Coding & Reasoning** | BFCL Multi-Turn 98.67% · GSM8K 96.8% · BBH 91.6% · LiveBench 82.5% (Stage 5) / 87.0% (decc11570) · MultiPL-E C++ 86.88% · HumanEval+ 80.49% · IFEval 77.63% · AA-5 70.35% | HumanEval 98.17% · GSM8K 98.0% · ARC-C 97.6% · BFCL 97.33% · MultiPL-E C++ 93.75% · IFEval 88.35% · MATH-500 87.07% · AA-5 81.23% | Sandboxed Docker/g++ exec · `KL = 0.0` verified |
| **Serving Highlights** | Prefill **40,097.5 tok/s** (`256K`), `c=16` 10-run **2,490.32 tok/s** med / **2,452.90** mean, AIPerf W1 **2.4564 QPS** (**7.28×**, 100% SLO), **265.95 tok/s**, **BaseClone 16w 350K PASS** | Cold prefill **18,252 tok/s** (**6.48×**), Off-Box W1 **113.5×** goodput, **9.78 ms** ITL p95, **14.53 GiB** idle RAM (-70.4%) | `4× RTX 4090` · `VmSwap = 0` · `0` spills · `0` Xids |

### Flagship `Qwen3.8-Flash-Next` Serving Showdown & 9-Suite Paired Equivalence (`2026-12-08`)

Identical 4× RTX 4090 hardware, matched GPU clocks, and Qwen3.8-Flash-Next `IQ3_S` weights (A1 → A2 65K temporal stability drift: +1.40%; full 23-row serving breakdown and 9-suite paired McNemar table in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

| Workload / Metric | Upstream Vanilla (`58ee32277`) | Strata-AGX | Improvement |
| --- | ---: | ---: | ---: |
| Cold Prefill 4K → 131K Peak (c=1) | 1,522.7 → 2,817.7 tok/s | **7,937.1 → 18,252.3 tok/s** | **5.21× → 6.48×** |
| Cold TTFT 262K (c=1) | 95.21 s | **14.84 s** | **-84.4%** |
| Off-Box AIPerf W1 Goodput (16K) | 0.0033 QPS (1% SLO) | **0.3716 QPS** (89% SLO) | **113.5×** |
| Off-Box AIPerf W1 TTFT p95 / ITL p95 | 135,941 ms / 178.88 ms | **1,040 ms / 9.78 ms** | **-99.2% / -94.5%** |
| Off-Box AIPerf W2 / W3 / W4 Goodput | Timed out (>600–900s) | **0.4215 / 0.1823 / 0.0270 QPS** | **Strata-AGX PASS** |
| Mixed-Priority Fairness (4D + 4P) | Timed out (>60s stall) | **285.27 tok/s** (11/11, J = 0.996) | **Strata-AGX PASS** |
| BaseClone 4×100K (Follower p50) | Timed out | **960.8 ms** (8.30×, 0 bleed) | **Strata-AGX PASS** |
| Idle / Peak Host `VmRSS` (`VmSwap = 0`) | 49.10 / 67.59 GiB | **14.53 / 28.62 GiB** | **-70.4% / -57.7%** |
| Paired Engine Equivalence (9 Suites, n = 1,160) | 90.17% (1,046/1,160) | **91.21%** (1,058/1,160) | **+1.03 pp · 0/9 BH-FDR reg.** |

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

Strata-AGX is built on [Niko1221/Strata](https://github.com/Niko1221/Strata) ([MIT License](LICENSE)). Selected Qwen4 (`q4_lite`) inference optimization techniques and research references draw on [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) (Apache-2.0), [RadixArk/Qwen4-35B-A3B-Dflash2](https://github.com/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache-2.0), and [lxe/inference-optimization](https://github.com/lxe/inference-optimization) (CC0-1.0). For upstream desktop installers, AMD/Intel/Apple Silicon guides, and upstream sponsorship, visit [Niko1221/Strata](https://github.com/Niko1221/Strata) or [SUPPORTERS.md](SUPPORTERS.md).
