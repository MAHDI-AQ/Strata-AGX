<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h2 align="center">Strata-AGX — Ada Generation eXtended</h2>
<p align="center"><sub>High-throughput multi-GPU inference fork of <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> tuned for NVIDIA Ada Lovelace (<code>sm_89</code> / RTX 4090) — <em>not</em> NVIDIA Jetson Orin AGX.</sub></p>

<p align="center">
  <a href="#why-strata-agx">Why Strata-AGX</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#how-quality--safety-are-verified">Quality &amp; Safety</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/BENCHMARKS.md">Full Benchmark Log</a> ·
  <a href="docs/SETTINGS.md">Settings</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/sm__89-Verified_8b162d96c1-0ab887" alt="Strata-AGX sm_89 verified"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/releases"><img src="https://img.shields.io/github/v/release/MAHDI-AQ/Strata-AGX?label=release&color=0ab887" alt="Latest Strata-AGX Release"></a>
</p>

---

## Why Strata-AGX?

`MAHDI-AQ/Strata-AGX` tracks upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.16`, engine `0.1.62`, zero-GGML) and adds **opt-in** CUDA, memory, and scheduler optimizations specifically for **NVIDIA Ada Lovelace (`sm_89`) multi-GPU workstations** (such as `4× RTX 4090` with `96 GiB` total VRAM):

- **Zero-sleep cohort batch admission (`STRATA_BATCH_ADMIT_WAKE=1`):** Groups concurrent agent turns arriving together into batched GPU prefills instead of serializing them one by one.
- **VRAM-resident layer-major prefill (`STRATA_LM_STAGE_R_VRAM=1`, `STRATA_LM_RESIDENT_GPU_GROUP=1`, `STRATA_LM_BATCH_DENSE_PROJS=1`):** Eliminates redundant PCIe host-device bounces between pipeline stages, groups MoE routing on GPU, and fuses multi-slot Gated DeltaNet (GDN) launches (`864 → 144` kernels).
- **4-GPU parallel session park/restore (`STRATA_PARALLEL_STAGE_PARK=1`) + `O_DIRECT` NVMe streaming:** Saves and restores multi-hundred-thousand-token conversation states across all 4 GPUs concurrently without radix-tree prefix sharing.
- **Bilingual (English + Arabic) MTP speculative decoding:** Uses a pruned `49,281`-token draft head (`98.7 MiB → 67.7 MiB` per step) to accelerate decode without changing the main model's `248,320`-token output distribution.
- **Byte-identical default behavior:** When all `STRATA_*` opt-in switches are unset, execution matches unmodified upstream `Strata` (`KL_mean = 0.00000`, `top-1 = 100.00%`).

---

<a id="benchmarks"></a>

## Benchmarks (`4× RTX 4090`, `96 GiB` VRAM)

**Test setup:** `4× NVIDIA RTX 4090` (`sm_89`, PCIe Gen4) · `Qwen3.8-Flash-Next IQ3_S` · `512K` max context (`8×512k @ 288k` resident KV) · `8` concurrent agent slots · verified commit `8b162d96c1` (`2026-11-30`).

| Workload | What it measures | Vanilla `Strata` (Nov-25 ref) | `Strata-AGX` (`8b162d96c1`) | Improvement |
| --- | --- | --- | --- | --- |
| **8-slot Agentic Coding (`65K` context)** | Sustained turns/min across 8 concurrent agents | `11.74 turns/min` | **`423.15 turns/min`** | **`36.0×` faster** (`+3,504%`) |
| **8-slot Agentic Coding (`196K` context)** | Sustained turns/min across 8 concurrent agents | `3.88 turns/min` | **`386.62 turns/min`** | **`99.6×` faster** (`+9,864%`) |
| **Warm Turn Latency (`65K` context)** | Time-to-First-Token (TTFT p50 / p95) on cached turns | — | **`427.28 ms` / `560.07 ms`** | `-27.9%` p95 vs. prior release |
| **Warm Turn Latency (`196K` context)** | Time-to-First-Token (TTFT p50 / p95) on cached turns | — | **`390.54 ms` / `585.71 ms`** | `-25.1%` p50 / `-41.3%` p95 vs. prior release |
| **4-slot Long-Context Decode (`262K`)** | Aggregate decode speed across 4 concurrent `262K` streams | — | **`536.95` – `559.11 tok/s`** | Zero decode regression |
| **400K Long-Context Retrieval** | Exact fact lookup buried in `401,600` tokens (cold / warm) | Not supported (`270K` cap) | **`Exact`** (`26.97 s` / `0.42 s`)* | `988 MiB` min free VRAM |

*\*400K retrieval timing was measured on `68a82a3d6` (`2026-11-29`). Full chronological run history is in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).*

---

## How Quality & Safety Are Verified

Speedups are only accepted if they pass every offline and live correctness gate:

- **Logit & Perplexity Equivalence (`Suite A`):** `16/16 PASS` against unmodified upstream — `100.00%` top-1 token agreement, `KL_mean = 0.00000`, `ΔPPL = +0.000%`, and `0` non-finite values.
- **Coding & Tool-Calling Accuracy (`Challenge-20` & `EvalPlus`):** `19/20` (`95.0%`, `0` compile errors) on `8b162d96c1` across multi-turn coding and OpenAI tool-calling tasks; `20/20` and `12/12` (`HumanEval+` / `MBPP+`) verified on `68a82a3d6`.
- **Multi-Tenant Context Isolation (`8/8` concurrent retrieval):** Every concurrent `65K`, `196K`, and `262K` benchmark injects unique secret tokens ("needles") per session and verifies `100%` exact recall with `0` cross-session leaks.
- **CUDA Memory & Hardware Safety:** `0` disallowed register spills (`check_cuda_spills.py`), `0` memory errors under `compute-sanitizer --tool memcheck`, `>= 1,304 MiB` free VRAM floor across all 4 GPUs, and `0` NVIDIA `Xid` GPU faults.

---

<a id="quickstart"></a>

## Quickstart

### 1. Build from source (`sm_89` / RTX 40-series)

```sh
git clone https://github.com/MAHDI-AQ/Strata-AGX.git
cd Strata-AGX
cmake -S engine -B build -DCMAKE_CUDA_ARCHITECTURES="86;89"
cmake --build build -j
```

*(On Linux hosts with modern glibc, configure with CUDA 12.4 + `g++-13` to avoid glibc `rsqrtf` header conflicts. Always export `CUDA_DEVICE_ORDER=PCI_BUS_ID` on multi-GPU systems.)*

### 2. Recommended `4× RTX 4090 (sm_89)` opt-in environment

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export STRATA_BATCH_ADMIT_WAKE=1        # Zero-sleep cohort batch admission
export STRATA_PF_FP8_PAD_ALIGN16=1      # 16-aligned Gemm::fp8 T_pad + tail guards
export STRATA_LM_STAGE_R_VRAM=1         # Keep interior stage residuals in VRAM
export STRATA_LM_RESIDENT_GPU_GROUP=1   # GPU-grouped MoE routing in layer-major
export STRATA_PARALLEL_STAGE_PARK=1     # 4-GPU parallel conversation park/restore
export STRATA_GRAPH_PRIO=1              # Mixed-priority-gated CUDA graph priorities
export STRATA_LM_BATCH_DENSE_PROJS=1    # Batched LM dense projs + ragged GDN
```

### 3. Key Documentation

- **Architecture & Multi-GPU Flag Profiles (`1×` / `2×` / `4× sm_89`):** [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md)
- **All Opt-In Environment Switches:** [docs/SETTINGS.md](docs/SETTINGS.md)
- **Full Benchmark & Qualification History:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **OpenAI / Anthropic Tool Connections & APIs:** [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md) · [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)

---

## Upstream Attribution

`Strata-AGX` is built on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT License). For upstream desktop installers, non-NVIDIA hardware guides (AMD, Intel Arc, Apple Silicon), and upstream sponsorship, visit the [upstream repository](https://github.com/Niko1221/Strata) or [SUPPORTERS.md](SUPPORTERS.md).

[MIT License](LICENSE) · [Technical Reference](AGENTS.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)
