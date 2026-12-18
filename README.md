<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata-AGX" width="320">
  </picture>
</p>

<h2 align="center">Strata-AGX</h2>

<p align="center">
  Opt-in Ada Lovelace (<code>sm_89</code>) multi-GPU CUDA serving engine forked from <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a>. Built for 4× NVIDIA RTX 4090 Linux servers with FP8/INT8 Tensor Core prefill, opt-in Merkle prefix caching, bounded direct-NVMe session persistence, exact teacher-forced logit parity (<code>KL = 0.0</code>), and verified evaluation parity.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#head-to-head">Head-to-Head</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#verification">Verification</a> ·
  <a href="#quickstart">Quickstart</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/MAHDI-AQ/Strata-AGX" alt="MIT license"></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/sm__89_Verified-4%C3%97_RTX_4090-059669" alt="sm_89 Verified 4x RTX 4090"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/releases"><img src="https://img.shields.io/github/v/release/MAHDI-AQ/Strata-AGX?label=release&color=2563eb" alt="Latest Release"></a>
</p>

---

<a id="benchmarks"></a>

## Benchmarks

All results below were measured on `4× NVIDIA RTX 4090` (`96 GiB` VRAM, Ada Lovelace `sm_89`, `AMD Ryzen 9 5950X`, `91.9 GiB` RAM, PCIe Gen4 `0` P2P / MRRS `4096 B`, uniform GPU clocks across Upstream Vanilla and Strata-AGX) through the OpenAI-compatible TLS gateway. Full hardware disclosures, scaling tables, and provenance artifacts live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

![Cold Prompt Processing and Multi-Agent Burst Latency](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_bursts_dark.png#gh-dark-mode-only)![Cold Prompt Processing and Multi-Agent Burst Latency](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_prefill_and_bursts_light.png#gh-light-mode-only)

### 1. `Qwen4-35B-A3B` Standalone (`Upstream Vanilla` vs. `Strata-AGX`)

<sub>Identical `IQ3_XXS + mmproj-BF16 + ngram-Q8_0` weights (`16` slots, `512K` resident KV on Strata-AGX). Primary comparator is Upstream Vanilla `320K` (`2,194 MiB` boot min free VRAM); at matched `512K`, Upstream Vanilla drops to `132 MiB` active free VRAM and fails the `600 MiB` hardware safety floor.</sub>

| Metric | Upstream Vanilla (320K) | Upstream Vanilla (512K, VRAM Fail) | Strata-AGX (512K) | Improvement vs. 320K |
| --- | ---: | ---: | ---: | ---: |
| **Peak Cold Prompt Processing (`131K`)** | 20,328 tok/s | 3,350 tok/s | **45,445 tok/s** | **2.24×** (13.6× vs. 512K) |
| **Short-Reply Decode (`128`-tok, `1 / 16` users)** | 148 / 712 tok/s | 88 / 518 tok/s | **232 / 1,926 tok/s** | **1.57× / 2.71×** |
| **Long-Reply Decode (`512`-tok, `1 / 16` users)** | 178 / 1,388 tok/s | 125 / 859 tok/s | **308 / 2,550 tok/s** | **1.73× / 1.84×** |
| **16-Agent Shared-Prefix Fan-Out (`0` bleed)** | 16.70 s (4.5K eff) | VRAM Fail | **1.43 s (52.4K eff tok/s)** | **11.7× faster** |
| **16-Agent Cold Bursts (`2K+128` / `8K+128`)** | 7.45 s / 15.25 s | VRAM Fail | **3.42 s / 7.03 s** | **2.17× / 2.17× faster** |
| **16-User Interactive Chat (`16K` context)** | 0.819 req/s (43% pass) | VRAM Fail | **1.688 req/s (100% pass)** | **2.06× · 5.86 vs. 48.4 ms ITL p95** |
| **Cold Boot · Idle Host RAM · Min Free VRAM** | 84.8 s · 61.4 GiB · 2,194 MiB | 70.0 s · 13.7 GiB · 132 MiB | **40.3 s · 36.2 GiB · 2,478 MiB** | **-52.5% boot · -41.1% RAM · 18.8× VRAM vs. 512K** |
| **Paired Accuracy (`HumanEval+` / `LiveBench` / `GPQA` / `AIME`)** | 79.3 / 86.5 / 81.3 / 73.3% | VRAM Fail | **80.5 / 87.0 / 82.8 / 73.3%** | **KL = 0.0 · 9/9 Needle · 0 sig. regressions**† |

<sub>†LiveCodeBench Lite (`n=400`, `6K` cap, `T=0`) shows `54.25% (217/400)` vs. `58.25% (233/400)` (`-4.00 pp`, disclosed) while teacher-forced logit parity holds (`KL = 0.0`, `30/30` top-1). Standalone Qwen4 full-suite scores: **Terminal-Bench 2.0** `83.33% (25/30)`, **BFCL Full Schema** `83.51% (4,218/5,051)`, **RULER** `88.89% (48/54)`.</sub>

![Multi-User Decode Scaling and System Footprint](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_decode_and_footprint_dark.png#gh-dark-mode-only)![Multi-User Decode Scaling and System Footprint](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/serving_decode_and_footprint_light.png#gh-light-mode-only)

### 2. `Qwen3.8-Flash-Next` Standalone (`Upstream Vanilla` vs. `Strata-AGX`)

<sub>Identical `125B IQ3_S` weights (`8` slots, `512K` max context). Full serving matrix and 9-suite paired McNemar table in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#2-qwen38-flash-next-standalone-benchmarks-upstream-vanilla-vs-strata-agx).</sub>

| Metric | Upstream Vanilla | Strata-AGX | Improvement |
| --- | ---: | ---: | ---: |
| **Cold Prompt Processing (`4K → 131K Peak`)** | 1,523 → 2,818 tok/s | **7,937 → 18,252 tok/s** | **5.21× → 6.48×** |
| **262K Cold First-Token Latency** | 95.21 s | **14.84 s** | **-84.4%** |
| **16K Interactive Chat (`8` users)** | 0.003 req/s (1% pass) | **0.372 req/s (89% pass)** | **113.5×** |
| **16K Chat Latency (`TTFT p95` / `ITL p95`)** | 135,941 ms / 178.9 ms | **1,040 ms / 9.78 ms** | **-99.2% / -94.5%** |
| **Shared-Prefix Fan-Out (`4×100K`) & Mixed Fairness** | Timed out | **960.8 ms (8.30×) · Pass (`J=0.996`)** | **Pass vs. Timeout** |
| **Idle / Peak Host RAM (`0` Swap) & Cold Boot** | 49.1 / 67.6 GiB · 107.9 s | **14.5 / 28.6 GiB · 82.8 s** | **-70.4% RAM · -23.3% boot** |
| **9-Suite Paired Accuracy (`n=1,160`, `T=0`)** | 90.17% (1,046/1,160) | **91.21% (1,058/1,160)** | **+1.03 pp · 0/9 sig. regressions** |

---

<a id="head-to-head"></a>

### 3. `Qwen4-35B-A3B` vs. `Qwen3.8-Flash-Next` Head-to-Head (Identical Benchmarks Only)

Every row below uses the **exact same benchmark, harness, and sample count** on both models (zero empty cells). See the [complete 43-row head-to-head table in docs/BENCHMARKS.md](docs/BENCHMARKS.md#3-head-to-head-comparison-qwen4-35b-a3b-vs-qwen38-flash-next).

| Category | Benchmark | Regime | Strata-AGX `Qwen4` (35B) | Strata-AGX `Qwen3.8` (125B) | Comparison |
| --- | --- | --- | ---: | ---: | ---: |
| **Speed & Latency** | **Cold Prompt Processing (`8K / 64K / 256K`)** | Matched gateway | **22.2K / 42.9K / 41.0K tok/s** | 10.7K / 16.9K / 14.8K tok/s | **2.08×–2.78×** |
| **Speed & Latency** | **Long-Reply Decode (`1 / 4 / 8` users, `512`-tok)** | Matched gateway | **308 / 1,010 / 1,523 tok/s** | 173 / 502 / 888 tok/s | **1.71×–2.01×** |
| **Knowledge** | **GPQA-Diamond** (PhD science Q&A) | `n=198`, `16K` cap, `T=0` | 82.83% (164/198) | **88.38% (175/198)** | -5.55 pp |
| **Knowledge** | **MMLU-Pro** (College & professional exams) | `n=1,000`, `T=0` | 72.30% (723/1,000) | **87.00% (870/1,000)** | -14.70 pp |
| **Knowledge** | **BIG-Bench Hard** (Multi-step logic) | `n=500`, `T=0` | **91.60% (458/500)** | 78.20% (391/500) | **+13.40 pp** |
| **Knowledge** | **LiveBench Reasoning** (Logic puzzles) | `n=200`, `T=0` | 87.00% (174/200) | **94.50% (189/200)** | -7.50 pp |
| **Mathematics** | **AIME 2025** (Competition olympiad math) | `n=30`, `16K` cap, `T=0` | 73.33% (22/30) | **90.00% (27/30)** | -16.67 pp |
| **Mathematics** | **GSM8K** (Multi-step arithmetic) | `n=500`, `T=0` | 96.80% (484/500) | **98.00% (490/500)** | -1.20 pp |
| **Coding** | **HumanEval+** (Python with edge tests) | `n=164`, `T=0` | 80.49% (132/164) | **93.29% (153/164)** | -12.80 pp |
| **Coding** | **MultiPL-E C++17** (Compiled `g++` code) | `n=160`, `T=0` | 86.88% (139/160) | **93.75% (150/160)** | -6.87 pp |
| **Coding** | **LiveCodeBench Lite** (Competitive coding) | `n=400`, `6K` cap, `T=0` | 54.25% (217/400) | **71.50% (286/400)** | -17.25 pp |
| **Agentic / Tool Use** | **Terminal-Bench 2.0 (Shared Docker Slice)** | `n=10` identical tasks | **100.00% (10/10)** | **100.00% (10/10)** | **Tie** |
| **Agentic / Tool Use** | **BFCL Multi-Turn** (Multi-step API calls) | `n=150`, AST/schema | **98.67% (148/150)** | 97.33% (146/150) | **+1.34 pp** |
| **Multimodal / Vision** | **Vision-5 Micro Average** (`5` image suites) | `n=630` images | 83.97% (529/630) | **85.40% (538/630)** | -1.43 pp |
| **Long Context** | **GraphWalks** (Long-document graph traversal) | `n=100` | **99.00% (99/100)** | 82.00% (82/100) | **+17.00 pp** |
| **Long Context** | **BABILong** (Multi-hop long-text fact tracking) | `n=120` | **86.67% (104/120)** | 74.17% (89/120) | **+12.50 pp** |
| **Multi-Agent Concurrency** | **16K Interactive Chat (`8` users)** | Matched load test | **1.640 req/s (5.56 ms ITL p95)** | 0.372 req/s (9.78 ms ITL p95) | **4.41× throughput** |
| **Multi-Agent Concurrency** | **Mixed-Load Fairness (`4` Chat + `4` Long)** | Matched fairness gate | **519.8 tok/s (`J=0.998`)** | 285.3 tok/s (`J=0.996`) | **1.82× faster** |

![Paired Evaluation Parity and 5-Domain Matched Capability](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/verified_quality_and_capability_dark.png#gh-dark-mode-only)![Paired Evaluation Parity and 5-Domain Matched Capability](https://raw.githubusercontent.com/MAHDI-AQ/Strata-AGX/main/docs/assets/verified_quality_and_capability_light.png#gh-light-mode-only)

---

<a id="architecture"></a>

## Architecture

Strata-AGX builds `build-q4lite/strata` (`Qwen4-35B-A3B`) and `build/strata` (`Qwen3.8-Flash-Next`) from one unified C++/CUDA tree. Every optimization is opt-in (default path stays byte-identical to upstream); full details live in [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) and [docs/SETTINGS.md](docs/SETTINGS.md).

| Subsystem | Key Ada Lovelace (`sm_89`) Mechanisms | Impact (`4× RTX 4090`) |
| --- | --- | --- |
| **Tensor Core Prefill & MoE Async Pipeline** | `W8I8` / FP8 Tensor Core GEMM, grouped MoE `TR=128` split-64 async pipeline, swizzled `gr_upmix_xn16` high-capacity LM upmix, FP16 Tensor Core prompt attention & Pass-1 QSA scorer, and 4-stage async ring overlap. | **Qwen4:** `45,445 tok/s` peak (`131K`) · **Qwen3.8:** `18,252 tok/s` (`6.48×`) |
| **Wide Decode, Paged QSA & CUDA Graphs** | Fused IQ grouped MoE decode, paged QSA Tensor Core attention, per-batch-group coalesced CUDA graphs, `72 MiB` L2 residency pinning, shared 4-bit MTP drafting, and compact Q8 PLE rows. | **Qwen4:** `2,550 tok/s` (`512`-tok, `16` users), `308 tok/s` solo (`512`-tok) |
| **Interactive-First Cohort Scheduler** | Adaptive prefill yield (`1024`-tok active micro-chunks), cold-burst cohort admission (`7/2.5/14 ms` coalescing), Highest Response Ratio Next (HRRN) priority, short-first admission (`<= 2048` tok), and `70%` decode airtime over binary delta IPC. | **Qwen4:** `3.42 s` vs. `7.45 s` Vanilla 16-agent `2K+128` burst (`2.17×`) |
| **Opt-In Merkle Prefix Cache & Bounded NVMe** | Gated DeltaNet (GDN)-safe Merkle prefix caching with read-only resume lookups and `O(1)` base captures, `1024 MiB` bounded Tier-0 shared KV index, hard-capped NVMe write queue (`2048/4096 MiB`), and `K=2` async GDN checkpoints. | **Qwen4:** `1.43 s` vs. `16.70 s` Vanilla 16-agent fan-out (`11.7×`, `0` bleed) |

---

<a id="verification"></a>

## Verification & Hardware Safety

- **Logit & Behavioral Parity:** Teacher-forced logit parity `KL = 0.0` (`30/30` top-1), `9/9` long-context needle recall (`1K / 32K / 128K`), `5/5` thinking/coding/tool smoke checks, and `4/4` core frontier evaluations (`HumanEval+`, `LiveBench Reasoning`, `BFCL`, and `MRCR 400K` — `5,511/5,511` samples scored, `0` errors).
- **CUDA Correctness & Zero Spills:** `68/68` NVIDIA `compute-sanitizer` matrix runs (`memcheck`, `racecheck`, `initcheck`, `synccheck`) with `0` errors and `0` disallowed `sm_89` CUDA register spills (`tools/check_cuda_spills.py`).
- **Memory & Thermal Envelope:** `0 GiB` host swap (`VmSwap = 0`), `0` GPU driver faults (`Xids`), `2,478 MiB` minimum free VRAM on Qwen4 (`1,008 MiB` on Qwen3.8, `>= 600 MiB` floor), and `<= 65°C` peak GPU temperature (`<= 75°C` cap).

---

<a id="quickstart"></a>

## Quickstart

**Prerequisites:** Linux (`x86_64`), CUDA 12.4, `g++-13`, CMake 3.24+, Python 3.10+, and `4× RTX 4090` (see [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) for `1×` and `2×` GPU profiles).

```sh
git clone https://github.com/MAHDI-AQ/Strata-AGX.git && cd Strata-AGX

# Build Qwen4-35B-A3B binary (build-q4lite/strata)
cmake -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89" \
  -DCMAKE_CXX_COMPILER=g++-13 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_ADA_FP8=ON
cmake --build build-q4lite -j

# Launch OpenAI-compatible server & run smoke check
export CUDA_DEVICE_ORDER=PCI_BUS_ID
python3 terminal/serve/server.py --engine strata --config strata-4x4090.json --host 127.0.0.1 --port 8096
curl -sS http://127.0.0.1:8096/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-IQ3_XXS","max_tokens":32,"temperature":0.0,"messages":[{"role":"user","content":"Reply with OK."}]}'
```

<details>
<summary>Reproducible 4× RTX 4090 Server Profiles (<code>Qwen4-35B-A3B</code> &amp; <code>Qwen3.8-Flash-Next</code>)</summary>

**Profile A — `Qwen4-35B-A3B` (`IQ3_XXS`, `16×512K` production profile with Merkle prefix cache & async MoE prefill):**
```json
{
  "exe": "./build-q4lite/strata", "tokenizer": "<TOKENIZER_DIR>", "model_name": "Qwen4-35B-A3B-IQ3_XXS",
  "arch": "qwen4exp", "gpu": [0, 1, 2, 3],
  "env": {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "STRATA_BINARY_IPC": "1", "STRATA_IPC_DELTA": "1",
    "STRATA_L2_PERSIST": "1", "STRATA_ADMIT_SHORT_FIRST": "2048", "STRATA_BATCH_DECODE_SHARE": "0.70",
    "STRATA_ADMIT_MAX_WAIT_S": "30", "STRATA_BATCH_ADMIT_MAX": "16", "STRATA_KV_HOST_LAZY": "1",
    "STRATA_CONV_NO_MLOCK": "1", "STRATA_CONV_MADV_DONTNEED": "1", "STRATA_THP_DISABLE": "1",
    "STRATA_NVME_PERSIST": "1", "STRATA_CONVERSATION_CACHE_DIR": "<NVME_CACHE_DIR>",
    "STRATA_NVME_PERSIST_DIR": "<NVME_CACHE_DIR>/v2", "STRATA_NVME_HYDRATE_PUSH": "1",
    "STRATA_NVME_REAPER": "1", "STRATA_BASE_PREFIX_CLONE": "1", "STRATA_MERKLE_CACHE": "1",
    "STRATA_SHARED_KV_POOL": "1", "STRATA_PREFIX_COW": "1", "STRATA_SHARED_KV_TIER0_MAX_MIB": "1024",
    "STRATA_GDN_TC_TILES4": "1", "STRATA_VISION_LAZY": "1", "STRATA_VISION_IDLE_S": "300",
    "STRATA_QWEN4_GRAPH_COALESCE": "1", "STRATA_QWEN4_GRAPH_PARALLEL_LAUNCH": "1",
    "STRATA_QWEN4_BATCH_GROUP_GRAPHS": "1", "STRATA_QWEN4_GDN_INLINE_COMMIT": "1",
    "STRATA_QWEN4_MOE_NC8": "1", "STRATA_QWEN4_MOE_NC8_DOWN_ONLY": "1",
    "STRATA_QWEN4_DECODE_MOE_FUSED_IQ": "1", "STRATA_QWEN4_FRONTIER_ZERO": "1",
    "STRATA_QWEN4_PP4_GROUP_BALANCE": "1", "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
    "STRATA_QWEN4_PF_PREALLOC_HOST": "1", "STRATA_QWEN4_PF_MOE_GROUPED": "1",
    "STRATA_QWEN4_PF_MOE_ASYNC_PIPE": "1", "STRATA_QWEN4_PF_LM_HC_UPMIX": "2",
    "STRATA_QWEN4_PA_FP16_TC": "1", "STRATA_QWEN4_PA_FP16_TC_MIN_NQ": "256",
    "STRATA_QWEN4_PA_F16TC_FAST": "1", "STRATA_QWEN4_QSA_TPSCORE_FP16_TC": "1",
    "STRATA_QWEN4_QSA_PAGED_TC": "1", "STRATA_QWEN4_W8_SAFE": "3",
    "STRATA_QWEN4_QSA_IDX_Q32": "1", "STRATA_QWEN4_PF_W8I8": "1", "STRATA_QWEN4_PF_W8I8_T256": "1",
    "STRATA_QWEN4_PLE_COMPACT_Q8": "1", "STRATA_QWEN4_HANDOFF_Q8": "1", "STRATA_QWEN4_PF_DOUBLE_BUF": "1",
    "STRATA_QWEN4_DEDUP_QSA_PROJ": "1", "STRATA_QWEN4_C1_ROUTE_PLAN": "1", "STRATA_QWEN4_MTP_HC_Q8": "1",
    "STRATA_QWEN4_MTP_QUAD_FAST": "1", "STRATA_QWEN4_PMTP_LAUNCH_FIRST": "1",
    "STRATA_QWEN4_PF_ASYNC_PP4": "1", "STRATA_QWEN4_PF_ASYNC_RING_WINS": "2",
    "STRATA_QWEN4_PF_COMBINE_GR_FUSE": "1", "STRATA_QWEN4_PF_NOBLOCK_SYNC": "1",
    "STRATA_QWEN4_PF_F16A_OPT": "1", "STRATA_QWEN4_PF_F16A_FAST": "2", "STRATA_QWEN4_PF_GDN_FUSE": "1",
    "STRATA_QWEN4_SPLIT_HEAD_HOST": "1", "STRATA_QWEN4_GR_UP_ZERO_ULP": "1",
    "STRATA_QWEN4_PF_PIPELINE_OVERLAP": "1", "STRATA_QWEN4_PF_POOL_BARRIERS": "1",
    "STRATA_QWEN4_PF_MICRO_CHUNK": "2048", "STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE": "1024",
    "STRATA_QWEN4_ADAPTIVE_BYIELD": "1", "STRATA_QWEN4_PF_CKPT_ASYNC_D2H": "1",
    "STRATA_QWEN4_SHORT_CKPT_GATE": "1", "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
    "STRATA_QWEN4_BADMIT_COLD_CAP": "16", "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA": "8704",
    "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "34816"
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

**Profile B — `Qwen3.8-Flash-Next` (`125B IQ3_S`, `8×512K`, `build/strata` built with `-DSTRATA_GEOMETRY=flash_next`):**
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
    "--kv", "q4_0", "--kv-resident", "327680", "--layer-split", "14,27,39", "--split-device", "3,2,1",
    "--batch", "8", "--batch-groups", "auto", "--batch-mtp", "--batch-mtp-mode", "shared", "--group-spread-mtp",
    "--concurrent-prefill", "--mtp-q4", "all", "--spec", "4", "--mtp-max-t", "4", "--suffix-draft", "3",
    "--spec-min-p", "0.50", "--mtp-window", "32768", "--conversation-cache-mib", "24576", "--conversation-cache-slots", "16",
    "--share-batch-rope", "--no-solo-buffers", "--parallel-stage-checkpoints", "--resident-experts-only"
  ]
}
```

</details>

---

## Documentation & Attribution

- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Hardware disclosure, full serving curves, paired accuracy tables, 43-row head-to-head comparison, and provenance receipts.
- [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) — `sm_89` architecture, topology profiles (`1×`/`2×`/`4×` GPU), verification gates, and upstream sync protocol.
- [docs/STRATA-AGX-GUIDE.md](docs/STRATA-AGX-GUIDE.md) — Operator & AI agent guide: curated Ada (`sm_89`) and Ampere (`sm_86`) profiles ([configs/agx-profiles.json](configs/agx-profiles.json)), architecture-specific flags, safety bans, and prompt-cache telemetry.
- [docs/SETTINGS.md](docs/SETTINGS.md) — Complete opt-in engine and server switch reference.
- Built on [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT) — see [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md#7-upstream--community-attribution](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md#7-upstream--community-attribution) for full upstream and community attributions.
