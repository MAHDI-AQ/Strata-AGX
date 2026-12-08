<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h2 align="center">Strata-AGX: Ada Generation eXtended</h2>
<p align="center"><sub>High-throughput multi-GPU Linux inference fork of <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> tuned for NVIDIA Ada Lovelace (<code>sm_89</code> / RTX 4090), <em>not</em> NVIDIA Jetson Orin AGX.</sub></p>

<p align="center">
  <a href="#at-a-glance">At a Glance</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#where-the-speedups-come-from">Where Speedups Come From</a> ·
  <a href="#quality-sanitizer--hardware-safety">Quality &amp; Safety</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/BENCHMARKS.md">Full Benchmark Log</a> ·
  <a href="docs/SETTINGS.md">Settings</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/MAHDI-AQ/Strata-AGX" alt="MIT license"></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/sm__89_Verified-4%C3%97_RTX_4090-0ab887" alt="sm_89 Verified 4x RTX 4090"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/releases"><img src="https://img.shields.io/github/v/release/MAHDI-AQ/Strata-AGX?label=release&color=0ab887" alt="Latest Strata-AGX Release"></a>
</p>

---

<a id="at-a-glance"></a>

## At a Glance (`4× RTX 4090`, `96 GiB` VRAM, `Qwen3.8-Flash-Next IQ3_S`)

| Serving Speed &amp; Memory (`Vanilla 58ee32277` vs. `Strata-AGX`) | 4-Way Quality Proof (`BF16` / `ISTA IQ3_S` / `Vanilla` / `AGX`) | Frontier &amp; Agentic Coverage | Safety &amp; Sanitizers |
| --- | --- | --- | --- |
| **`5.21×–6.48×`** Cold Prefill (`4K–320K`, peak `18,252.3 tok/s`) · **`113.5×`** off-box `AIPerf W1` goodput (`130.7×` lower TTFT `p95`, `18.3×` lower ITL `p95`) · **`8.30×`** `BaseClone 4×100K` · **`-34.57 GiB`** idle `VmRSS` (`14.53` vs `49.10 GiB`) | **`91.21%`** vs **`90.17%`** pooled across `9` paired deterministic suites (`n=1,160`, `Δ=+1.03%`, `0/9` BH-FDR `q=0.05` regressions) · **`KL = 0.0012`** (`top-1 = 100.0%`) · `A1/B/A2` drift **`+1.40%`** | **`85.40%`** `Vision-5` micro (`538/630` imgs) · **`74.17%`** `BABILong` · **`52.75%`** `CRUXEval` (Docker exec) · **`10/10`** (`100%`) `Terminal-Bench 2.0` · **`43.0%`** (`43/100`) `BigOBench` | **`28/28`** &amp; **`68/68`** 4-tool `compute-sanitizer` (`0` errors/hazards) · **`0`** disallowed `sm_89` spills · **`0`** Xids / **`0`** leaks / `VmSwap = 0` |

### Visual Proof Gallery (`2026-12-08`)

![Serving Speed Tiers: Upstream Vanilla vs Strata-AGX](docs/assets/serving_speed_tiers_vanilla_vs_agx.svg)

![4-Way Quality Proof: Native BF16 vs ISTA-DASLab IQ3_S vs Vanilla vs Strata-AGX](docs/assets/4way_quality_bf16_iq3s_vanilla_agx.svg)

![Strata-AGX Multi-Domain Frontier Scorecard](docs/assets/frontier_eval_scorecard_2026_12_08.svg)

---

<a id="benchmarks"></a>

## Benchmarks &amp; Reproducibility (`2026-12-08` Campaign)

### 1. Fair Serving Showdown (`Upstream Vanilla 58ee32277` vs. `Strata-AGX`, `4× RTX 4090`)

Measured through the OpenAI-compatible TLS gateway on identical `4× NVIDIA RTX 4090` (`sm_89`, PCIe Gen4, `96 GiB` total VRAM, `91.9 GiB` host DDR4, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, matched GPU clocks `2580/2610/2520/2565` SM / `11251` Mem MHz) running `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (`48` layers: `36` GDN + `12` QSA, `512K` max context, `8` concurrent slots).

*Fairness &amp; unsupported-flag disclosure: Upstream Vanilla (`58ee32277`) does not implement `9/56` production CLI flags (`--batch-mtp-mode`, `--concurrent-prefill`, `--group-spread-mtp`, `--resident-experts-only`, `--prefill-slim-workspace`, `--skip-redundant-park`, `--share-batch-rope`, `--no-solo-buffers`, `--parallel-stage-checkpoints`), `162/225` `STRATA_*` environment levers, or configurable `answer_room_reserve_frac` (`0.25` hardcoded in Vanilla vs. `0.40` in production). Vanilla was run with `--kv-resident 294912 --conversation-cache-mib 16384` (`16` slots) vs. `Strata-AGX` `--kv-resident 327680 --conversation-cache-mib 40960` (`24` slots; `18432` for `BaseClone 8×65K`) so neither arm swapped. Where Vanilla hits VRAM/latency/SLO limits, exact failing rungs are reported verbatim as `SLO_SATURATED` or `TIMEOUT_SATURATED`.*

| Regime | Workload / Metric | Upstream Vanilla (`58ee32277`) | `Strata-AGX` | Delta / Status |
| --- | --- | --- | --- | --- |
| **R1** | Cold Prefill Scaling (`4K–320K`, `cached=0`) | `1,522.7–2,817.7 tok/s` (`679.0 s` wall) | **`7,937.1–18,252.3 tok/s`** (`118.7 s` wall) | **`5.21×–6.48×`** (`5.72×` wall) |
| **R2** | `AIPerf W1` Decode Tail (`ITL p50 / p95`) | `87.85 ms / 178.88 ms` (`34.48 tok/s`) | **`6.21 ms / 9.78 ms`** (`44.97 tok/s`) | **`14.15× / 18.29×`** lower ITL |
| **R3** | Scheduler Fairness (`MPD`, `TTFT p95`, `Jain's`) | `TIMEOUT_SATURATED` (`>60s` stall on `196K`) | **`11/11 PASS`** (`MPD 285.27`, `p95 1,053ms`, `J=0.996`) | AGX `PASS` / Vanilla `TIMEOUT_SATURATED` |
| **R4** | On-Box Goodput Knees (`W1 / W2 / W3 / W4`) | `0.0 / 0.0 / TIMEOUT / TIMEOUT` | **`0.7188 / 0.5312 / 0.2500 / 0.0300 QPS`** | **`251.5×`** `W2` goodput; `W3/W4` AGX-only |
| **R5** | Off-Box `AIPerf W1–W4` (`80/20` W4 fix) | `W1: 0.0033 QPS (1%)`; `W2–W4: TIMEOUT` | **`W1: 0.3716 (89%)`** · **`W2: 0.422 (88%)`** · **`W4: 0.027 (92%)`** | **`113.5×`** `W1` goodput; **`130.7×`** `TTFT p95` |
| **R6** | `BaseClone` Fan-Out (`8×65K` &amp; `4×100K`) | `TIMEOUT_SATURATED` (both, `~1×` no clone) | **`4.13×`** (`8×65K`) &amp; **`8.30×`** (`4×100K`, `0` bleed) | `PASS` (`1.0` recall) vs `TIMEOUT_SATURATED` |
| **R7** | Cold Boot / Idle `VmRSS` / `VmSwap` / Xids | `107.92 s` / `49.10 GiB` / `0` / `0` | **`82.79 s`** / **`14.53 GiB`** / `0` / `0` | **`1.30×`** boot / **`-34.57 GiB`** RSS (`-70.4%`) |

### 2. 4-Way Quality Proof (`Native BF16` vs. `ISTA-DASLab IQ3_S` vs. `Vanilla 58ee32277` vs. `Strata-AGX`)

Primary cited sources live in [docs/results/2026-12-08/sources.json](docs/results/2026-12-08/sources.json) (`agx-cited-sources/v2`) and `<5 KB` per-run manifests in [docs/results/2026-12-08/manifests/](docs/results/2026-12-08/manifests/). Unpublished upstream scores are marked `N/A` (never interpolated).

*Conservative `max_tokens` &amp; truncation disclosure: On the 6 new paired suites (`gsm8k`, `bbh`, `bfcl_multiturn`, `multipl_e`, `longbench_v2`, `graphwalks`), `Strata-AGX` ran with tighter `TRACK4_SUITE_SPECS` `max_tokens` (`2048/3072/4096` @ `0.40` reserve) vs. Vanilla `16384` @ `0.25` (AGX/Vanilla reasoning-token ratio `0.359×–0.905×`), with **`0/768` (`0.00%`) `finish_reason == "length"` truncations on both arms** (`Rule A PASS`). `Strata-AGX` matched/exceeded Vanilla (`+1.03%` pooled) despite fewer reasoning tokens.*

| Suite | Common `N` | `Native BF16` (Cited) | `ISTA-DASLab IQ3_S` (Cited) | `Vanilla 58ee32277` (`IQ3_S`) | `Strata-AGX` (`IQ3_S`) | McNemar `p` / BH-FDR `q` |
| --- | ---: | --- | --- | --- | --- | --- |
| `GPQA-Diamond` (`12-06`, `0.25`) | `198` | `91.7%` | `92.93%` | `87.88%` | **`88.38%`** (`91.08%` `3-ep`) | `p=1.000` / `q=1.000` |
| `AIME 2025` (`12-06`) | `30` | `N/A` | `100.0%` | `86.67%` | **`90.00%`** (`98.89%` `3-ep`) | `p=1.000` / `q=1.000` |
| `HumanEval` (`12-06`) | `164` | `N/A` | `N/A` | `96.34%` | **`98.17%`** | `p=0.375` / `q=1.000` |
| `GSM8K` (`12-08`) | `200` | `N/A` | `N/A` | `96.50%` | **`98.00%`** | `p=0.250` / `q=1.000` |
| `BBH` (`12-08`) | `200` | `N/A` | `N/A` | `74.50%` | **`76.00%`** | `p=0.453` / `q=1.000` |
| `BFCL MultiTurn` (`12-08`) | `150` | `N/A` | `N/A` | **`98.67%`** | `97.33%` | `p=0.500` / `q=1.000` |
| `MultiPL-E C++17` (`12-08`) | `160` | `N/A` | `N/A` | `93.12%` | **`93.75%`** | `p=1.000` / `q=1.000` |
| `LongBench v2` (`12-08`) | `18`* | `N/A` | `N/A` | `50.00%` (`18/60` timeout) | **`61.11%`** | `p=0.625` / `q=1.000` |
| `GraphWalks` (`12-08`) | `40` | `N/A` | `N/A` | **`100.00%`** | **`100.00%`** | `p=1.000` / `q=1.000` |
| **POOLED (All `9` Suites)** | **`1,160`** | — | — | **`90.17%`** (`1,046/1,160`) | **`91.21%`** (`1,058/1,160`) | **`p=0.073` · `0/9` reg.** |

*\*On `LongBench v2`, Vanilla hit `AttemptTimeoutError` (`300s`) after completing `18/60` samples (`TIMEOUT_SATURATED`); paired comparison uses exact `n=18` common support.*

### 3. Multi-Domain Frontier &amp; Agentic Scorecard (`Strata-AGX`)

| Domain | Suites Covered | Measured Score (95% Wilson CI) | Notes |
| --- | --- | --- | --- |
| **Vision-5** | `HallusionBench` (`96.0%`), `OCRBench-v2` (`84.67%`), `MM-NIAH` (`83.75%`), `MathVista` (`80.67%`), `MMMU-Pro` (`79.0%`) | **`85.40%`** micro (`538/630`, `[82.43%, 87.94%]`) · `84.82%` macro | Real HF images attached (`mmproj` BF16) |
| **Long-Context (`64K–400K`)** | `BABILong` (`2048` tok, `89/120`), `GraphWalks` (`40/40`), `LongBench v2` (`18/18` common) | **`74.17%`** (`[65.67%, 81.16%]`) · **`100.0%`** · **`61.11%`** | `0` truncations on `BABILong` (`+46.67 pp` recovery) |
| **Agentic &amp; Coding** | `Terminal-Bench 2.0` (`Harbor`), `CRUXEval` (`Docker exec`), `BigOBench` (`deduped`) | **`10/10` (`100%`)** · **`52.75%`** (`211/400`) · **`43.0%`** (`43/100`, `[33.73%, 52.78%]`) | `91.9%` Harbor prefix cache hit; `0` leaked containers |
| **AA-5/6 &amp; Gated** | `HLE` (Humanity's Last Exam) | `SKIPPED_HF_GATED` | Explicitly disclosed; `0` silent drops |

*Prior verified snapshots remain archived intact at [docs/results/2026-12-06/](docs/results/2026-12-06/) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).*

---

<a id="where-the-speedups-come-from"></a>

## Where the Speedups Come From (`sm_89` vs. Multi-Arch Vanilla)

Upstream Vanilla Strata (`58ee32277`) is a **portable multi-architecture inference engine** spanning NVIDIA Turing/Ampere/Ada/Blackwell (`sm_75;86;89;120`), AMD ROCm, and Apple Metal. `Strata-AGX` adds **four opt-in `sm_89` (RTX 4090) + NVMe mechanisms** (`+57,135 / -2,875` lines across `197` files, `0` disallowed `sm_89` register spills, default path kept byte-identical at `KL = 0.0`):

1. **Ada `sm_89` FP8 Tensor Core Prefill &amp; Fused MMA Kernels (`STRATA_PF_W8_CACHE=1`, `STRATA_PF_FP8_PER_TOKEN=1`, `STRATA_PF_HCDOWN_CUDA=1`):** Caches large dense prefill projections (`>= 8 MiB`) directly in per-row FP8 E4M3 (`768 MiB/GPU` with a `1,400 MiB` free-VRAM safety floor), quantizes activations in a single pass for `cublasLtMatmul` FP8 Tensor Cores, replaces portable WMMA with hand-scheduled `mma.sync` double-buffered `cp.async` kernels, and keeps layer-major stage residuals in VRAM with BF16 pipeline handoffs (`PP=4`).
2. **`72 MiB` Ada L2 Residency, Coalesced `Q4_0` Split-K Decode &amp; Wide `sm_89` MMVQ/MTP (`STRATA_L2_PERSIST=1`, `STRATA_QSA_ATTN_FAST=1`, `STRATA_MMVQ_IL_89_WIDE=1`, `STRATA_MTP_Q4_SHARED=1`):** Pins up to `44 MiB` of hot decode tensors (norms, routers, GDN state, QSA index projections) in the RTX 4090's `72 MiB` on-die L2 cache (`cudaLimitPersistingL2CacheSize`), vectorizes `Q4_0` KV loads into shared memory (`-51.4%` raw GPU 1 QSA attention time at `262K c=8`), adds `sm_89`-specific wide-MMVQ tables, and pairs a pruned `49,281`-token `Q4_0` MTP draft head (`98.7 -> 67.7 MiB/step`) with collapsed batch CUDA graphs.
3. **Tail-TTFT-Protected Admission, Cohort Batching &amp; Prefill-Decode Interleaving (`STRATA_BATCH_ADMIT_WAKE=1`, `STRATA_ADMIT_SHORT_FIRST=2048`, `STRATA_BATCH_DECODE_SHARE=0.70`, `STRATA_BINARY_IPC=1`):** Replaces `250 ms` polling with zero-sleep `BADMIT` cohort wakes, isolates heavy `196K–344K` prefills from interactive `4K` turns with starvation-free aging (`<= 30 s`), slices background prefill into `512–1024`-token low-priority subchunks so decode CUDA graphs retain `70%` airtime, and removes Python GIL/IPC bottlenecks.
4. **Zero-Radix In-Place Delta-Append Session Leases &amp; Direct `O_DIRECT` NVMe Streaming (`STRATA_PARALLEL_STAGE_PARK=1`, `STRATA_NVME_HYDRATE_PUSH=1`, `STRATA_BASE_PREFIX_CLONE=1`):** Hybrid GDN (recurrent SSM) + QSA (sparse indexed KV) models cannot be cleanly slice-shared in a paged radix tree. `Strata-AGX` permanently bans radix trees and paged KV in favor of a 3-tier contiguous lease hierarchy (`320K` VRAM -> `40 GiB` Host RAM `NO_MLOCK` -> `16 MiB` `O_DIRECT | O_NOATIME` NVMe checkpoints) plus `NVME_CLONE_BASE` for zero-bleed multi-agent `BaseClone` fan-out (`8.30×` follower TTFT speedup at `4×100K`).

---

<a id="quality-sanitizer--hardware-safety"></a>

## Quality, Sanitizer &amp; Hardware Safety

- **4-Tool NVIDIA `compute-sanitizer` (`28/28` &amp; `68/68` PASS):** Verified `0` errors and `0` hazards across `memcheck`, `racecheck`, `initcheck`, and `synccheck`.
- **Parity &amp; Temporal Stability:** `Q0a` `layer1_parity` `top1 = 1.0`, `exact_text = 1.0`, `mean_kl = 0.001215`; `Q0b` `Suite A++` `2,000/2,000 PASS` (`kl_mean = 0.0`, `b=1 vs b=8 = 1.0`, `0/16` BH-FDR bucket regressions; Vanilla timed out at `1,500/2,000`). `A1 -> A2` `65K` prefill drift **`+1.40%`** (`17,902.15 -> 18,152.80 tok/s`).
- **Zero-Spill &amp; Hardware Headroom:** `0` disallowed `sm_89` register spills (`tools/check_cuda_spills.py`), `VmSwap = 0 kB`, `0` new NVIDIA `Xid` faults across the entire campaign, `>= 789 MiB` min free VRAM under peak load (`>= 600 MiB` floor), and `<= 65°C` core / `<= 58°C` BAR0 (`<= 75°C` cap).

---

<a id="quickstart"></a>

## Quickstart

### 1. Build from source (`sm_89` / RTX 40-series on Linux)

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
  -DSTRATA_ENABLE_ADA_FP8=ON \
  -DSTRATA_ENABLE_FP8_EXPERIMENTAL=ON \
  -DSTRATA_MMQ_KQUANTS=ON \
  -DSTRATA_MMQ_TQ_OVERLAY=ON
cmake --build build -j
```

*(On Linux hosts with modern glibc, pair CUDA 12.4 with `g++-13` to avoid glibc `rsqrtf` header conflicts. Always export `CUDA_DEVICE_ORDER=PCI_BUS_ID` on multi-GPU systems.)*

### 2. Core `4× RTX 4090 (sm_89)` launch

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export STRATA_KV_HOST_LAZY=1 STRATA_BATCH_ADMIT_WAKE=1 STRATA_GRAPH_KEY_COLLAPSE=1
export STRATA_PAIR_CHAIN_CTRL=1 STRATA_LM_STAGE_R_VRAM=1 STRATA_LM_HANDOFF_BF16=1
export STRATA_PARALLEL_STAGE_PARK=1 STRATA_KV_PARK_RING=1 STRATA_CONV_CKPT_POOL=1
export STRATA_MTP_T2_BATCH_KERNELS=1 STRATA_VERIFY_HETERO_BATCH=1 STRATA_SUFFIX_EPOCH_TABLE=1

./build/strata --serve --host 127.0.0.1 --port 8096 \
  --mmap-experts --pack <PACK_DIR> --native <MODEL_GGUF> --ple-gguf <PLE_GGUF> \
  --max-context 524288 --rope-scaling yarn --rope-scale 2.0 --yarn-orig-ctx 262144 \
  --kv-resident 294912 --kv q4_0 --layer-split 14,27,39 --split-device 3,2,1 \
  --batch 8 --batch-groups auto --batch-mtp --resident-experts-only --concurrent-prefill \
  --mtp <MTP_DIR> --mtp-q4 all --mtp-draft-vocab <DRAFT_VOCAB>
```

*(See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full benchmark history, and [docs/SETTINGS.md](docs/SETTINGS.md) for all opt-in switches.)*

### 3. Key Documentation

- **Architecture &amp; Multi-GPU Flag Profiles (`1×` / `2×` / `4× sm_89`):** [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md)
- **All Opt-In Environment Switches:** [docs/SETTINGS.md](docs/SETTINGS.md)
- **Full Benchmark &amp; Qualification History:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **OpenAI / Anthropic Tool Connections &amp; APIs:** [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md) · [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)

---

## Upstream Attribution

`Strata-AGX` is built on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT License). For upstream desktop installers, non-NVIDIA hardware guides (AMD, Intel Arc, Apple Silicon), and upstream sponsorship, visit the [upstream repository](https://github.com/Niko1221/Strata) or [SUPPORTERS.md](SUPPORTERS.md).

[MIT License](LICENSE) · [Architecture &amp; Sync Guide](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)
