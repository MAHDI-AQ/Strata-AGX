<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h2 align="center">Strata-AGX: Ada Generation eXtended</h2>
<p align="center"><sub>High-throughput multi-GPU Linux inference fork of <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> tuned for NVIDIA Ada Lovelace (<code>sm_89</code> / RTX 4090), <em>not</em> NVIDIA Jetson Orin AGX.</sub></p>

<p align="center">
  <a href="#why-strata-agx">Why Strata-AGX</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#how-quality--safety-are-verified">Quality &amp; Safety</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/BENCHMARKS.md">Full Benchmark Log</a> ·
  <a href="docs/SETTINGS.md">Settings</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/MAHDI-AQ/Strata-AGX" alt="MIT license"></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/sm__89-Showdown_d18a4209d-0ab887" alt="Strata-AGX sm_89 showdown"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/releases"><img src="https://img.shields.io/github/v/release/MAHDI-AQ/Strata-AGX?label=release&color=0ab887" alt="Latest Strata-AGX Release"></a>
</p>

---

## Why Strata-AGX?

`MAHDI-AQ/Strata-AGX` tracks upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.16`, engine `0.1.62`, zero-GGML) and adds **opt-in** CUDA, memory, graph, and scheduler optimizations specifically for **NVIDIA Ada Lovelace (`sm_89`) multi-GPU Linux workstations** (tested on `4× RTX 4090` with `96 GiB` total VRAM):

- **Zero-sleep cohort batch admission & collapsed CUDA graphs (`STRATA_BATCH_ADMIT_WAKE=1`, `STRATA_GRAPH_KEY_COLLAPSE=1`, `STRATA_PAIR_CHAIN_CTRL=1`):** Groups concurrent agent turns into batched prefills and collapses batch graph keys with async `cudaEventQuery` retire, avoiding per-turn serialization and `cudaGraphInstantiate` stalls.
- **VRAM-resident layer-major prefill & BF16 cross-stage handoff (`STRATA_LM_STAGE_R_VRAM=1`, `STRATA_LM_HANDOFF_BF16=1`, `STRATA_LM_BATCH_DENSE_PROJS=1`, `STRATA_GR_SMEM_SWIZZLE=1`, `STRATA_PF_FUSE_GATE_ATTN=1`):** Keeps interior stage residuals in VRAM, overlaps double-buffered BF16 pipeline handoffs, uses XOR-swizzled shared memory in gated-residual kernels, and fuses `sm_89` prompt attention epilogues.
- **4-GPU parallel session park/restore with lazy host KV (`STRATA_PARALLEL_STAGE_PARK=1`, `STRATA_KV_PARK_RING=1`, `STRATA_CONV_CKPT_POOL=1`, `STRATA_NVME_BIN_TOKENS=1`, `STRATA_KV_HOST_LAZY=1`):** Streams multi-hundred-thousand-token conversation states across all 4 GPUs through a host-pinned `2×32 MiB/GPU` DMA staging ring (`0 MiB` extra VRAM) and slab pool (`4.10×` faster `65K` park, `3.93×` faster `262K` park, `-40.04 GiB` idle boot host RSS) without radix-tree prefix sharing.
- **English + Arabic pruned MTP speculative decoding (`STRATA_MTP_T2_BATCH_KERNELS=1`, `STRATA_VERIFY_HETERO_BATCH=1`, `STRATA_SUFFIX_EPOCH_TABLE=1`):** Pairs a pruned `49,281`-token Q4_0 draft head (`98.7 MiB -> 67.7 MiB` per step, covering English and Arabic vocabulary) with fused `T>=2` draft kernels and epoch-stamped suffix drafting while keeping the main model's full `248,320`-token output distribution intact (lower draft acceptance is expected on languages outside the pruned draft vocab, with zero logit drift verified on `zh/ja/es/fr`).
- **Byte-identical default behavior:** When all `STRATA_*` opt-in switches are unset, execution matches unmodified upstream `Strata` (`KL_mean = 0.00000`, `top-1 = 100.00%`, with lossy FP8 handoff/head and tau-pruning switches explicitly disabled).

---

<a id="benchmarks"></a>

## Benchmarks (`4× RTX 4090`, `96 GiB` VRAM)

### Latest Verified Build on `main` (`2026-12-03`, `320K` Shared Resident KV Pool & Soundness Hardening)

Measured on `4× RTX 4090` (`sm_89`, `8×512K` max context with `320K` shared resident KV pool `--kv-resident 327680 --kv q4_0`, `Qwen3.8-Flash-Next IQ3_S`):

- **262K Concurrent Decode (`SD_r262144`):** `745.07 tok/s` (`c=8` greedy) / `664.21 tok/s` (`c=8` sampled), `723.84 tok/s` (`c=8`) and `209.39 tok/s` (`c=1`) in the `320K` resident gate.
- **320K Resident KV Headroom & Session Clone:** `>= 854–918 MiB` minimum free VRAM floor across all 4 GPUs, `0` cross-session leaks, `0.0 MB` runtime expert reads; `BaseClone` ~`3×` faster (`16K` `3.03×`, `65K` `2.91×`); `400K` NVMe-warm TTFT `2.88–3.00 s` (`384.61 ms` RAM-warm TTFT).
- **Soundness & Verification Hardening (`cf117475` / `82f2116d`):** `28/28` + `6/6` C++ / CUDA parity CTests passing, **`68/68` 4-tool NVIDIA `compute-sanitizer` PASS (`0` errors, `0` hazards)** across `memcheck`/`racecheck`/`initcheck`/`synccheck`, `16/16` default-path logit parity (`KL=0.00000`, `top-1 = 100.00%`), multilingual zero-drift check (`3,996/3,996` across `zh/ja/es/fr`), `8/8` concurrent slot isolation (`0` snapshot copy errors on `burst196 -> 400K`), and all GitHub Actions CI workflows green.

> **Hybrid GDN+QSA KV Note:** Benchmarks target `Qwen3.8-Flash-Next (IQ3_S)`, a hybrid linear-attention (fixed-size GDN recurrent state) + sparse QSA-attention MoE model. Because only the sparse QSA layers consume token-proportional KV cache and inactive turns park into lazy host RAM / NVMe session leases, 8 concurrent `196K`-`262K` multi-turn sessions multiplex within the `288K`-`320K` shared resident VRAM pool.

### Full Showdown (`2026-12-01`, `288K` Shared Resident KV Pool)

**Test setup (`2026-12-01`):** `4× NVIDIA RTX 4090` (`sm_89`, PCIe Gen4, `96 GiB` total VRAM, `91 GiB` host RAM) · `Qwen3.8-Flash-Next IQ3_S` · `512K` max context (`288K` shared resident KV pool across `8` concurrent slots) · Upstream Vanilla [`Niko1221/Strata` `58ee32277`](https://github.com/Niko1221/Strata/commit/58ee3227720629ff2e41d640165ebe89c880dfef) vs. `Strata-AGX` `d18a4209d`.

*Config transparency note: Because lazy host KV staging (`STRATA_KV_HOST_LAZY=1`) cuts idle boot `VmRSS` by `40.04 GiB` (`52.57 -> 12.53 GiB`) on this `91 GiB` host, the `Strata-AGX` arm fits `--conversation-cache-mib 40960` (`24` parked slots) without swapping, whereas Vanilla is capped at `--conversation-cache-mib 16384` (`16` parked slots) to stay inside physical RAM (`38.16 GiB` free at boot). Both capacity and kernel/scheduler gains contribute to the multi-turn burst deltas below.*

| Workload / Metric | Upstream Vanilla (`58ee32277`) | `Strata-AGX` (`d18a4209d`) | Delta / Speedup |
| --- | --- | --- | --- |
| **Idle Boot Footprint (`VmRSS` / `MemAvail` / `min_vram`)** | `52.57 GiB` / `38.16 GiB` / `1,340 MiB` | **`12.53 GiB`** / **`71.79 GiB`** / **`2,590 MiB`** | **`-40.04 GiB`** boot RSS (`-76.2%`), **`+1,250 MiB`** VRAM |
| **`burst65` (`8×65K`, 6 turns): Throughput** | `39.81 turns/min` (`72.35 s` wall) | **`396.26 turns/min`** (`7.27 s` wall) | **`9.95×`** faster |
| **`burst65` (`8×65K`): Warm TTFT (`p50` / `p95`)** | `2,723.11 ms` / `7,488.07 ms` | **`420.08 ms`** / **`575.12 ms`** | **`-84.6%`** p50 / **`-92.3%`** p95 |
| **`burst65` (`8×65K`): Cold TTFT `p50`** | `23,404.99 ms` | **`3,820.88 ms`** | **`6.13×`** faster cold prefill |
| **`burst65` (`8×65K`): Aggregate Decode (`agg_dec`)** | `40.54 tok/s` | **`367.50 tok/s`** | **`9.07×`** faster |
| **`burst65` (`8×65K`): `park_65k p50` / Needles** | `380.60 ms` (`n=11`) / `8/8` (`0` leaks) | **`92.85 ms`** (`n=6`) / **`8/8`** (`0` leaks) | **`4.10×`** faster park (`-75.6%`), parity |
| **`burst196` (`8×196K`, 4 turns): Throughput** | `3.4 turns/min` (`564.95 s` wall) | **`379.94 turns/min`** (`5.05 s` wall) | **`111.7×`** faster |
| **`burst196` (`8×196K`): Warm TTFT (`p50` / `p95`)** | `115,927.10 ms` / `400,700.75 ms` | **`521.74 ms`** / **`556.19 ms`** | **`222.2×`** lower p50 / **`720.4×`** lower p95 |
| **`burst196` (`8×196K`): Cold TTFT `p50`** | `69,729.21 ms` | **`11,105.58 ms`** | **`6.28×`** faster cold prefill |
| **`burst196` (`8×196K`): `agg_dec` / Needles** | `3.79 tok/s` / `8/8` (`0` leaks) | **`313.25 tok/s`** / **`8/8`** (`0` leaks) | **`82.7×`** faster, parity |
| **`262K` Hydration (`8×262K` prefill)** | `2,741.97 tok/s` | **`17,553.94 tok/s`** | **`6.40×`** faster |
| **`262K` Concurrent Decode (`SD_r262144_c1`)** | `153.75 tok/s` (`itl_p95 16.01 ms`) | `152.53 tok/s` (`itl_p95 15.76 ms`) | Parity (`-0.8%`, `553.0×` lower TTFT) |
| **`262K` Concurrent Decode (`SD_r262144_c4`)** | `135.89 tok/s` (`itl_p95 19.76 ms`) | **`530.18 tok/s`** (`itl_p95 18.72 ms`) | **`3.90×`** faster |
| **`262K` Concurrent Decode (`SD_r262144_c8`)** | `168.25 tok/s` (`itl_p95 23.96 ms`) | **`625.41 tok/s`** (`itl_p95 45.59 ms`) | **`3.72×`** faster (higher `c=8` tail ITL) |
| **`262K` Mixed Prefill+Decode (`MPD_a65536_4D_4P`)** | `99.74 tok/s` (`p_prefill 1,763.65 tok/s`) | **`261.13 tok/s`** (`p_prefill 11,127.68 tok/s`) | **`2.62×`** decode / **`6.31×`** prefill |
| **`262K` `park_262k p50` / Needles** | `1,110.80 ms` (`n=27`) / `8/8` (`0` leaks) | **`282.45 ms`** (`n=8`) / **`8/8`** (`0` leaks) | **`3.93×`** faster park (`-74.6%`), parity |
| **`400K` Deep Context Needle (cold / warm / min VRAM)** | `150.10 s` / `0.37 s` / `1,222 MiB` (`Exact`) | **`33.00 s`** / `0.46 s` / **`1,418 MiB`** (`Exact`) | **`4.55×`** faster cold prefill (`+196 MiB` VRAM) |
| **`Challenge-20` (`c=4`, `max_tokens=16384`)** | `19/20` (`95.0%`) | **`20/20`** (`100.0%`) | Parity (`20/20` vs `19/20`) |
| **`EvalPlus` 12-task subset (`12` tasks + `4` trajectories)** | `12/12` (`4/4` traj, `0` schema errors) | **`12/12`** (`4/4` traj, `0` schema errors) | `100%` parity |

*Note: Full build commands, sanitized CLI/env configs, and per-run artifacts are recorded in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).*

---

## Benchmarks & Reproducibility

### Paired Deterministic Full-Split Parity (`temp=0.0`, `epochs=1`, `seed=42`, `max_tokens=16384`)

| Suite | Samples | Upstream Vanilla (`58ee32277`, `IQ3_S`) | `Strata-AGX` (`IQ3_S`) | Cited Native (`BF16`) | McNemar `p` / Speedup |
| --- | --- | --- | --- | --- | --- |
| `aime2025` | `30` | `86.7%` | **`90.0%`** | — | `p=1.0000` (`+3.3` pts) |
| `humaneval` | `164` | `96.3%` | **`98.2%`** | — | `p=0.3750` (`+1.9` pts) |
| `gpqa_diamond` | `198` | `87.9%` (`32m34s`) | **`86.9%`** (`25m01s`) | **`91.7%`** | `p=0.7744` (**`23%` faster**) |

### Multi-Epoch `inspect_evals` (`epochs=3`, `temp=0.7`) & Track Gates

- **8-Suite `inspect_evals` (`epochs=3, temp=0.7`):** `gpqa-diamond` **`91.08%`** (`594` samples), `aime2025` **`98.89%`** (`90`), `humaneval` **`97.76%`** (`492`), `mbpp` **`97.80%`** (`771`), `gsm8k` **`98.00%`** (`1,500`), `arc-challenge` **`98.20%`** (`1,500`), `mmlu-pro` **`87.13%`** (`1,500`), `bbh` **`90.40%`** (`1,500`).
- **Multimodal & Long-Context Diff Gates:** `agx_vision_track_task` **`90.0%`** (`10` samples), `agx_tier3_locodiff_task` **`80.0%`** (`20` samples).
- **Provenance & Cited Baselines:** [docs/results/2026-12-06/manifests/](docs/results/2026-12-06/manifests/) and [docs/results/2026-12-06/sources.json](docs/results/2026-12-06/sources.json).

![3-Way Parity: Upstream Vanilla vs Strata-AGX vs Cited Native BF16](docs/assets/3way_parity_vanilla_vs_agx_vs_native.svg)

![Multi-Epoch Inspect Evals Scorecard](docs/assets/inspect_evals_3epoch_scorecard.svg)

![Serving Throughput and TTFT p95 Latency](docs/assets/serving_throughput_latency.svg)

---

## How Quality & Safety Are Verified

Speedups are only accepted if they pass offline and live correctness gates:

- **Default-Path Logit & Perplexity Equivalence:** Unflagged default path matches unmodified upstream `58ee32277` (`16/16 PASS`, `100.00%` top-1 token agreement, `KL_mean = 0.00000`, `ΔPPL = +0.000%`, `0` non-finite values); `lm_kernels_parity 5/5` (`max_abs = 0.00e+00`) with lossy FP8 handoff/head and tau-pruning disabled (`STRATA_HANDOFF_FP8=0`, `STRATA_LM_HEAD_FP8=0`, `STRATA_QSA_TAU_PRUNE=0`).
- **Coding & Tool-Calling Verification:** `Challenge-20` `20/20` (`0` truncations, `0` compile/syntax errors) on `d18a4209d`, plus `EvalPlus` 12-task subset (`12/12`), `4/4` multi-turn repo repair trajectories, and `0` strict OpenAI tool-schema errors.
- **Multi-Tenant Context Isolation (`8/8` concurrent retrieval):** Every concurrent `65K`, `196K`, and `262K` benchmark plus post-`400K` smoke (`100%` accuracy / `0%` contamination / `100%` reasoning) verifies unique per-session secret tokens ("needles") with `0` cross-session leaks.
- **Long-Horizon Tool-Calling & Crash Recovery:** Multi-turn tool-calling (`63/63` valid finishes at `max_tokens=2048` on `d18a4209d`, `68` turns on `v0.2.17-agx`, `0` HTTP/markup errors) and isolated NVMe crash-recovery (`3/3`: `<think>`-stripped Turn-2 recall, `SIGKILL` orphan sweep, corrupt-file cold fallback).
- **CUDA Memory & Hardware Safety:** `0` disallowed `sm_89` register spills (`tools/check_cuda_spills.py`), `0` memory errors under `compute-sanitizer --tool memcheck`, verified minimum free VRAM headroom across all `4` GPUs (`>= 1,418 MiB` at `288K` resident KV; `>= 918 MiB` at `320K` resident KV), `0` new NVIDIA `Xid` faults across benchmark sweeps, and `<= 58°C` peak GPU core temperature under benchmark load.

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

### 2. Core `4× RTX 4090 (sm_89)` opt-in environment & server launch

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export STRATA_KV_HOST_LAZY=1            # Lazy host KV staging (-76% idle boot RSS)
export STRATA_BATCH_ADMIT_WAKE=1        # Zero-sleep cohort batch admission
export STRATA_GRAPH_KEY_COLLAPSE=1      # Collapsed BatchKey + async cudaEventQuery retire
export STRATA_PAIR_CHAIN_CTRL=1         # Collapsed PairChainCtrl graph capture
export STRATA_PF_FP8_PAD_ALIGN16=1      # 16-aligned Gemm::fp8 T_pad + tail guards
export STRATA_PF_FUSE_GATE_ATTN=1       # Fused sm_89 QSA prompt-attention gate epilogue
export STRATA_GR_SMEM_SWIZZLE=1         # XOR shared-memory swizzle in gated-residual upmix
export STRATA_LM_STAGE_R_VRAM=1         # Keep interior stage residuals in VRAM
export STRATA_LM_HANDOFF_BF16=1         # Double-buffered BF16 pipeline handoff
export STRATA_LM_RESIDENT_GPU_GROUP=1   # GPU-grouped MoE routing in layer-major
export STRATA_LM_BATCH_DENSE_PROJS=1    # Batched LM dense projs + ragged GDN
export STRATA_PARALLEL_STAGE_PARK=1     # 4-GPU parallel conversation park/restore
export STRATA_KV_PARK_RING=1            # Host-pinned 2x32MiB/GPU DMA staging ring
export STRATA_CONV_CKPT_POOL=1          # ConvCheckpoint slab + DMA pool
export STRATA_PARK_SEGPOOL_MIB=2560     # Conversation park segment pool (MiB)
export STRATA_SUFFIX_EPOCH_TABLE=1      # Epoch-stamped SuffixDrafter lookup table
export STRATA_NVME_BIN_TOKENS=1         # Binary int32 NVMe token trailer
export STRATA_MTP_T2_BATCH_KERNELS=1    # Fused T>=2 MTP draft kernels
export STRATA_VERIFY_HETERO_BATCH=1     # Batched heterogeneous verify sampling
export STRATA_GRAPH_PRIO=1              # Mixed-priority-gated CUDA graph priorities
export STRATA_HTTP_KEEPALIVE=1          # HTTP/1.1 persistent keep-alive connections
export STRATA_NVME_HYDRATE_PUSH=1       # Push-based NVMe hydrate completion (0 polling)
export STRATA_NVME_PREHYDRATE_OVERLAP=1 # Overlap NVMe hydrate with CPU tokenize/prepare
export STRATA_NVME_HYDRATE_THREADS=2    # Parallel NVMe hydrate reader threads
export STRATA_BASE_CLONE_CACHE=1        # In-memory base-prefix clone cache

./build/strata --serve --host 127.0.0.1 --port 8096 \
  --mmap-experts --pack <PACK_DIR> --native <MODEL_GGUF> --ple-gguf <PLE_GGUF> \
  --max-context 524288 --rope-scaling yarn --rope-scale 2.0 --yarn-orig-ctx 262144 \
  --kv-resident 294912 --kv q4_0 --layer-split 14,27,39 --split-device 3,2,1 \
  --batch 8 --batch-groups auto --batch-mtp --resident-experts-only --concurrent-prefill \
  --mtp <MTP_DIR> --mtp-q4 all --mtp-draft-vocab <DRAFT_VOCAB>
```

*(See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete sanitized production env and CLI flag list used in the `2026-12-01` showdown.)*

### 3. Key Documentation

- **Architecture & Multi-GPU Flag Profiles (`1×` / `2×` / `4× sm_89`):** [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md)
- **All Opt-In Environment Switches:** [docs/SETTINGS.md](docs/SETTINGS.md)
- **Full Benchmark & Qualification History:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **OpenAI / Anthropic Tool Connections & APIs:** [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md) · [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)

---

## Upstream Attribution

`Strata-AGX` is built on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT License). For upstream desktop installers, non-NVIDIA hardware guides (AMD, Intel Arc, Apple Silicon), and upstream sponsorship, visit the [upstream repository](https://github.com/Niko1221/Strata) or [SUPPORTERS.md](SUPPORTERS.md).

[MIT License](LICENSE) · [Architecture & Sync Guide](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)
