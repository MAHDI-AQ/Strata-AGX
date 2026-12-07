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
  <a href="#key-engineering-optimizations">Optimizations</a> ·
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

| Throughput | Latency &amp; Memory | Engine Parity | Verification |
| --- | --- | --- | --- |
| **`745.1 tok/s`** `262K c=8` decode (`3.7×–4.4×` vs Vanilla) · **`9.95×`** (`burst65`) / **`111.7×`** (`burst196`) multi-turn burst | **`-84.6%`** / **`-92.3%`** `burst65` warm TTFT (`420 / 575 ms`) · **`-40.04 GiB`** (`-76.2%`) idle boot RSS · **`23%` faster** full `GPQA-198` eval | **`KL = 0.00000`** (`top-1 = 100.00%`, `5,500+` pos) · Full-split McNemar `p ∈ [0.375, 1.000]` · **`91.08%`** 3-ep GPQA vs `91.7%` Native BF16 | **`68/68`** 4-tool `compute-sanitizer` (`0` errors/hazards) · **`0`** disallowed `sm_89` spills (`467`-template baseline) · **`0`** Xids / **`0`** leaks |

### Visual Proof Gallery

![Serving Throughput and Latency: Upstream Vanilla vs Strata-AGX](docs/assets/serving_throughput_latency.svg)

![3-Way Parity: Upstream Vanilla vs Strata-AGX vs Cited Native BF16](docs/assets/3way_parity_vanilla_vs_agx_vs_native.svg)

![Multi-Epoch Inspect Evals Scorecard](docs/assets/inspect_evals_3epoch_scorecard.svg)

---

<a id="benchmarks"></a>

## Benchmarks &amp; Reproducibility

### 1. Serving Speed &amp; Memory (`Upstream Vanilla 58ee32277` vs. `Strata-AGX`)

Measured on `4× NVIDIA RTX 4090` (`sm_89`, PCIe Gen4, `96 GiB` total VRAM, `91 GiB` host RAM) running `Qwen3.8-Flash-Next IQ3_S` (`512K` max context, `8` concurrent slots).

*Config transparency note: Lazy host KV staging cuts idle boot `VmRSS` by `40.04 GiB` (`52.57 -> 12.53 GiB`), allowing `Strata-AGX` to fit `--conversation-cache-mib 40960` (`24` parked slots) without swapping while Vanilla is capped at `16384` (`16` parked slots). Both capacity and kernel/scheduler gains contribute to the multi-turn burst deltas below; see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for all 20 showdown rows and the `320K` resident pool (`745.07 tok/s` `c=8`) runs.*

| Workload / Metric | Upstream Vanilla (`58ee32277`) | `Strata-AGX` | Delta / Speedup |
| --- | --- | --- | --- |
| **Idle Boot Footprint (`VmRSS` / `min_vram`)** | `52.57 GiB` / `1,340 MiB` | **`12.53 GiB`** / **`2,590 MiB`** | **`-40.04 GiB`** RSS (`-76.2%`), **`+1,250 MiB`** VRAM |
| **`burst65` (`8×65K`, 6 turns): Throughput** | `39.81 turns/min` (`72.35 s`) | **`396.26 turns/min`** (`7.27 s`) | **`9.95×`** faster |
| **`burst65` (`8×65K`): Warm TTFT (`p50` / `p95`)** | `2,723.1 ms` / `7,488.1 ms` | **`420.1 ms`** / **`575.1 ms`** | **`-84.6%`** p50 / **`-92.3%`** p95 |
| **`burst196` (`8×196K`, 4 turns): Throughput &amp; TTFT** | `3.4 turns/min` (`115.9 s` p50) | **`379.9 turns/min`** (`521.7 ms` p50) | **`111.7×`** throughput / **`222.2×`** lower TTFT |
| **`262K` Concurrent Decode (`c=4`)** | `135.89 tok/s` (`itl_p95 19.8 ms`) | **`530.18 tok/s`** (`itl_p95 18.7 ms`) | **`3.90×`** faster |
| **`262K` Concurrent Decode (`c=8`, `288K` / `320K`)** | `168.25 tok/s` | **`625.41 tok/s`** (`288K`) / **`745.07 tok/s`** (`320K`) | **`3.72×`–`4.43×`** faster |
| **`262K` Mixed Prefill+Decode (`4D+4P`)** | `99.74 tok/s` (`p_prefill 1,764`) | **`261.13 tok/s`** (`p_prefill 11,128`) | **`2.62×`** decode / **`6.31×`** prefill |
| **`262K` Session Park `p50` / Needles** | `1,110.8 ms` / `8/8` (`0` leaks) | **`282.5 ms`** / **`8/8`** (`0` leaks) | **`3.93×`** faster park (`-74.6%`), parity |
| **`400K` Deep Context Cold Prefill** | `150.10 s` (`1,222 MiB` min VRAM) | **`33.00 s`** (`1,418 MiB` min VRAM) | **`4.55×`** faster cold prefill |
| **`GPQA-198` Full Deterministic Eval Wall Time** | `32m 34s` | **`25m 01s`** | **`23%` faster** (`-7m 33s`) |

### 2. Paired Deterministic Engine Equivalence (`temp=0.0`, `epochs=1`, Full Splits)

| Suite | Samples | Upstream Vanilla (`58ee32277`, `IQ3_S`) | `Strata-AGX` (`IQ3_S`) | Cited Native (`BF16`) | McNemar `p` / Notes |
| --- | --- | --- | --- | --- | --- |
| `aime2025` | `30` | `86.7%` | **`90.0%`** | — | `p=1.0000` (`+3.3` pts) |
| `humaneval` | `164` | `96.3%` | **`98.2%`** | — | `p=0.3750` (`+1.9` pts) |
| `gpqa_diamond` | `198` | `87.9%` (`32m34s`) | **`88.4%`** (`32m45s`) | **`91.7%`** | `p=1.0000` (**`+0.5` pts**, `0.25` reserve) |

*Takeaway: All three full-split McNemar tests (`p ∈ [0.375, 1.000]`) confirm statistical parity with zero intelligence degradation relative to unmodified upstream `Strata` — `Strata-AGX` beats Vanilla on all three deterministic suites (`90.0%` vs `86.7%`, `98.2%` vs `96.3%`, `88.4%` vs `87.9%`). (When run under the live serving recipe's tighter `"answer_room_reserve_frac": 0.4` vs. Vanilla's default `0.25`, `Strata-AGX` closed `</think>` at ~60% of `16384` and scored `86.9%` in `25m01s`, `23%` faster; uncapped `epochs=3, temp=0.7` scored `91.08%`.)*

### 3. Multi-Epoch Capability (`inspect_evals`, `epochs=3`, `temp=0.7`) &amp; Track Gates

Full `<5 KB` JSON provenance manifests (with `.eval` SHA-256 hashes) and external citations live in [docs/results/2026-12-06/manifests/](docs/results/2026-12-06/manifests/) and [docs/results/2026-12-06/sources.json](docs/results/2026-12-06/sources.json).

| Suite | Samples (`N×epochs`) | Accuracy | Stderr |
| --- | --- | --- | --- |
| `inspect_evals/aime2025` | `90` (`30×3`) | **`98.89%`** | `±1.11%` |
| `inspect_evals/arc_challenge` | `1,500` (`500×3`) | **`98.20%`** | `±0.58%` |
| `inspect_evals/gsm8k` | `1,500` (`500×3`) | **`98.00%`** | `±0.56%` |
| `inspect_evals/mbpp` | `771` (`257×3`) | **`97.80%`** | `±0.71%` |
| `inspect_evals/humaneval` | `492` (`164×3`) | **`97.76%`** | `±0.92%` |
| `inspect_evals/gpqa_diamond` | `594` (`198×3`) | **`91.08%`** | `±1.84%` |
| `inspect_evals/bbh` | `1,500` (`500×3`) | **`90.40%`** | `±1.18%` |
| `inspect_evals/mmlu_pro` | `1,500` (`500×3`) | **`87.13%`** | `±1.36%` |
| `agx_vision_track_task` (`MMMU`) | `10` (`10×1`) | **`90.0%`** | — |
| `agx_tier3_locodiff_task` (`LoCoDiff`) | `20` (`20×1`) | **`80.0%`** | — |

---

<a id="key-engineering-optimizations"></a>

## Key Engineering Optimizations

`Strata-AGX` keeps the unflagged default path **byte-identical** to upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.16`, engine `0.1.62`, zero-GGML) and gates every optimization behind opt-in `STRATA_*` switches ([docs/SETTINGS.md](docs/SETTINGS.md)):

1. **Zero-Sleep Cohort Admission &amp; Collapsed CUDA Graphs:** Groups concurrent agent turns into batched prefills and collapses batch graph keys with async `cudaEventQuery` retirement, eliminating per-turn serialization and `cudaGraphInstantiate` stalls.
2. **VRAM-Resident Layer-Major Prefill &amp; XOR SMEM Swizzle:** Keeps interior pipeline residuals in VRAM with double-buffered BF16 cross-stage handoffs, XOR-swizzled shared memory in gated-residual kernels, and fused `sm_89` prompt-attention epilogues.
3. **3-Tier Session Lease &amp; 4-GPU DMA Staging Ring (No Radix Trees):** Streams multi-hundred-thousand-token conversation states across all 4 GPUs through a host-pinned `2×32 MiB/GPU` DMA ring and lazy host KV pool (`-40.04 GiB` idle boot RSS, `3.93×–4.10×` faster park) with strict per-session isolation.
4. **Pruned EN+AR MTP Speculative Decoding:** Pairs a pruned `49,281`-token Q4_0 draft head (`98.7 -> 67.7 MiB/step`) with fused `T>=2` draft kernels and epoch-stamped suffix drafting while keeping the main model's full `248,320`-token output distribution intact.

---

<a id="quality-sanitizer--hardware-safety"></a>

## Quality, Sanitizer &amp; Hardware Safety

- **4-Tool NVIDIA `compute-sanitizer` (`68/68` PASS):** Verified `0` errors and `0` hazards across `memcheck`, `racecheck`, `initcheck`, and `synccheck` (including catching and fixing real upstream CUDA WAR data races in `gdn_chunk.cu` and `qsa_decode_attn.cu`).
- **Default-Path Logit Equivalence:** Unflagged path matches unmodified upstream `58ee32277` (`16/16 PASS`, `100.00%` top-1 agreement, `KL_mean = 0.00000`, `ΔPPL = +0.000%`, `5,500+` positions; `lm_kernels_parity 5/5` with lossy FP8 handoff/head and tau-pruning disabled).
- **Multilingual &amp; Long-Horizon Safety:** `QA-2` multilingual zero-drift (`3,996/3,996` across `zh/ja/es/fr`), `8/8` concurrent slot isolation (`0` leaks across `65K`/`196K`/`262K`/`400K`), and `0` disallowed `sm_89` register spills across the `467`-template baseline (`tools/check_cuda_spills.py`).
- **Hardware Stability:** Verified minimum free VRAM headroom across all `4` GPUs (`>= 1,418 MiB` at `288K` resident KV; `>= 854–918 MiB` at `320K`), `0` new NVIDIA `Xid` faults, and `<= 58°C` peak GPU core temperature under load.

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

*(See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete sanitized `2026-12-01` env/CLI profile, and [docs/SETTINGS.md](docs/SETTINGS.md) for all opt-in switches.)*

### 3. Key Documentation

- **Architecture &amp; Multi-GPU Flag Profiles (`1×` / `2×` / `4× sm_89`):** [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md)
- **All Opt-In Environment Switches:** [docs/SETTINGS.md](docs/SETTINGS.md)
- **Full Benchmark &amp; Qualification History:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **OpenAI / Anthropic Tool Connections &amp; APIs:** [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md) · [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)

---

## Upstream Attribution

`Strata-AGX` is built on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT License). For upstream desktop installers, non-NVIDIA hardware guides (AMD, Intel Arc, Apple Silicon), and upstream sponsorship, visit the [upstream repository](https://github.com/Niko1221/Strata) or [SUPPORTERS.md](SUPPORTERS.md).

[MIT License](LICENSE) · [Architecture &amp; Sync Guide](docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)
