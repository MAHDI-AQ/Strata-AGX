# Strata-AGX: Ada Lovelace (`sm_89`) Architecture & Upstream Sync Protocol

Technical architecture, multi-GPU topology profiles, subsystem optimizations, verification gates, and upstream sync rules for `MAHDI-AQ/Strata-AGX` (`v0.2.29-agx`, zero-GGML runtime) targeting NVIDIA Ada Lovelace (`sm_89`) multi-GPU Linux servers.

---

## 1. Fork Identity & Upstream Relationship

- **Fork Repository:** `MAHDI-AQ/Strata-AGX`
- **Upstream Base:** Selective port onto [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.29`, zero-GGML modular layout: `engine/`, `terminal/`, `app/`).
- **Unified Dual-Model Tree:** Compiles two Ada Lovelace (`sm_89`) binaries from the same source tree:
  - `build-q4lite/strata` (`-DSTRATA_GEOMETRY=q4_lite`) for **`Qwen4-35B-A3B`** (`40`-layer hybrid linear-attention + sparse-attention MoE, `16×512K` serving profile).
  - `build/strata` (`-DSTRATA_GEOMETRY=flash_next`) for **`Qwen3.8-Flash-Next`** (`48`-layer `125B` hybrid MoE, `8×512K` serving profile, preprocessor-identical to upstream).
- **Opt-In Parity Invariant:** Every `sm_89` engine and serving optimization is gated behind opt-in switches documented in [SETTINGS.md](../SETTINGS.md) (`terminal/data/settings-register.json`). When opt-in switches are unset or `0`, execution stays byte-identical to upstream (`KL = 0.0`).
- **Release Branch Discipline:** `main` and `green` remain synchronized at the latest verified commit. Every optimization develops on its own branch and promotes only after passing zero-spill checks, CUDA sanitizer and parity suites, interleaved live A/B benchmarks, behavioral and frontier evaluations, and CI checks.

---

## 2. Target Hardware, Toolchain & Memory Architecture

- **Target Hardware:** `1×`, `2×`, or `4×` NVIDIA Ada Lovelace (`sm_89`) GPUs — e.g., RTX 4090 (`24 GiB` GDDR6X, `72 MiB` L2 cache per GPU) or L40S (`48 GiB` GDDR6) on Linux `x86_64` with PCIe Gen4 NVMe `O_DIRECT` session storage.
- **Device Ordering & Build Toolchain:**
  - Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID` on multi-GPU hosts so CUDA device indices match physical PCI slots and thermal telemetry.
  - Configure from repository root with `-DCMAKE_CUDA_ARCHITECTURES="86;89" -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_ENABLE_ADA_FP8=ON`. On modern Linux glibc hosts, pin CUDA 12.4 with `g++-13` to avoid header incompatibilities.
- **Session, Prefix-Cache & Memory Architecture:**
  - **Session-Leased Continuous KV & `O_DIRECT` NVMe Persistence:** Active conversations hold contiguous VRAM slot leases across pipeline stages, spill idle state into unpinned host RAM (`STRATA_KV_HOST_LAZY=1`, `STRATA_CONV_NO_MLOCK=1`, `STRATA_CONV_MADV_DONTNEED=1`, `STRATA_THP_DISABLE=1`), and stream cold checkpoints directly to NVMe (`STRATA_NVME_PERSIST=1`, `STRATA_NVME_REAPER=1`).
  - **Opt-In Merkle Prefix Caching & Shared KV Pool:** Enabled via `STRATA_MERKLE_CACHE=1`, `STRATA_SHARED_KV_POOL=1`, and `STRATA_PREFIX_COW=1` while strictly respecting non-reversible gated-delta-network (`GDN`) recurrent state boundaries. Resumed prefix reads use read-only ring lookups (`merkle_ring->lookup()`) with `O(1)` (`<= 2`) speculative base captures per request, preventing quadratic snapshot storms on `400K`-token sessions.
  - **Bounded Host & NVMe Write Backpressure:** The NVMe checkpoint writer enforces hard queue caps (`2048 MiB` base / `4096 MiB` session) plus a host RAM free-space floor and TBW governor, while the Tier-0 shared KV index stays strictly bounded (`STRATA_SHARED_KV_TIER0_MAX_MIB=1024`) with floor-triggered eviction (`conv_floor_evict()`).
  - **KV Precision Policy:** Production profiles use `--kv q4_0` (or `q8_0`) rather than 2-bit KV quantization, paired with surgical Ada FP8 / INT8 Tensor Core prefill, FP16 Tensor Core attention, and Q8 stage handoffs.
- **Thermal, VRAM & Swap Ceilings (`4× 24 GiB` Production):**
  - Keep `--resident-experts-only` (`0.0 MB` runtime expert spills), `--prefill 4096`, `VmSwap = 0 kB`, cgroup `memory.high=max`, GPU temperatures `<= 75°C`, and `>= 600 MiB` free VRAM headroom on every GPU (current `Qwen4-35B-A3B` `16×512K` boot free VRAM is `[8030, 6459, 2550, 2478] MiB`, i.e., `2,478 MiB` minimum free across all four GPUs).

---

## 3. Multi-GPU Ada Lovelace (`sm_89`) Topology Profiles

| Model | Topology | Profile | Slots | Max Context | Resident KV / Slot | Pipeline Split Flags | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`Qwen4-35B-A3B`** (`IQ3_XXS`) | **4× 24 GiB** (`96 GiB`) | **`16×512K` Production** | `--batch 16` (`4` groups) | `524,288` | `524,288` | `--layer-split 11,22,32 --split-device 3,2,1` | `2,478 MiB` min boot free VRAM, `0 GiB` swap, `16 GiB` / `24`-slot conv cache |
| **`Qwen4-35B-A3B`** (`IQ3_XXS`) | **2× 24 GiB** (`48 GiB`) | `8×256K` | `--batch 8` | `262,144` | `131,072` | `--layer-split 20 --split-device 1,0` | Balanced 2-GPU 40-layer split |
| **`Qwen4-35B-A3B`** (`IQ3_XXS`) | **1× 24 GiB** (`24 GiB`) | `4×128K` | `--batch 4` | `131,072` | `65,536` | *(single GPU)* | Single-card 4-slot deployment |
| **`Qwen3.8-Flash-Next`** (`IQ3_S`) | **4× 24 GiB** (`96 GiB`) | **`8×512K` Production** | `--batch 8` (`auto` groups) | `524,288` | `327,680` (or `294,912`) | `--layer-split 14,27,39 --split-device 3,2,1` | `>= 1,008 MiB` free VRAM, `14.5 GiB` idle RAM, YaRN `2.0` (`262K` base) |
| **`Qwen3.8-Flash-Next`** (`IQ3_S`) | **4× 24 GiB** (`96 GiB`) | `4×1M` High-Context | `--batch 4` | `1,048,576` | `131,072` | `--layer-split 14,27,39 --split-device 3,2,1` | `--rope-scale 4.0 --yarn-orig-ctx 262144` |
| **`Qwen3.8-Flash-Next`** (`IQ3_S`) | **2× 24 GiB** (`48 GiB`) | `4×256K` | `--batch 4` | `262,144` | `65,536` | `--layer-split 24 --split-device 1,0` | Balanced 2-GPU 48-layer split |

---

## 4. Subsystem Optimization Map (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`)

| Subsystem | Key Mechanism | Primary Opt-In Switches |
| --- | --- | --- |
| **Prefill Tensor Cores & MoE Async Pipeline** | `W8I8` / FP8 per-token Tensor Core GEMM (`T>=256`), grouped MoE prefill with `TR=128` split-64 async stage overlap, FP16 Tensor Core prompt attention and fused combine+GR epilogue, and 32 KiB swizzled `gr_upmix_xn16` high-capacity LM upmix with dead-FP32 skip. | `STRATA_QWEN4_PF_W8I8=1`, `STRATA_QWEN4_PF_W8I8_T256=1`, `STRATA_QWEN4_GEMM_BOOT_INVARIANCE=1`, `STRATA_QWEN4_PF_MOE_GROUPED=1`, `STRATA_QWEN4_PF_MOE_ASYNC_PIPE=1`, `STRATA_QWEN4_PF_LM_HC_UPMIX=2`, `STRATA_QWEN4_PA_FP16_TC=1`, `STRATA_QWEN4_PA_F16TC_FAST=1`, `STRATA_QWEN4_PF_F16A_OPT=1`, `STRATA_QWEN4_PF_F16A_FAST=2`, `STRATA_QWEN4_PF_COMBINE_GR_FUSE=1`, `STRATA_PF_FP8_PER_TOKEN=1` |
| **QSA Sparse Indexer & Paged Attention** | FP16 Tensor Core Pass-1 block scoring, paged QSA Tensor Core decode kernel, FP16/Q32 quantized indexer keys, shared prompt-attention KV staging, and non-split deep chunk attention (`>= 64` chunks). | `STRATA_QWEN4_QSA_TPSCORE_FP16_TC=1`, `STRATA_QWEN4_QSA_PAGED_TC=1`, `STRATA_QWEN4_QSA_IDX_Q32=1`, `STRATA_QSA_IDX_FP16=1`, `STRATA_QSA_ATTN_FAST=1`, `STRATA_ATTN_MERGE_V2=1`, `STRATA_ATTN_NOSPLIT_MIN_CHUNKS=64` |
| **4-GPU Async Pipeline Ring & Checkpoints** | Double-buffered 4-stage pipeline ring (`2` windows) with non-blocking drain synchronization, Q8/BF16 inter-stage handoffs, `PP4` group balancing, and bounded `K=2` async GDN D2H checkpoint pool with token-ID and pending-flush guards. | `STRATA_QWEN4_PF_ASYNC_PP4=1`, `STRATA_QWEN4_PF_ASYNC_RING_WINS=2`, `STRATA_QWEN4_PF_NOBLOCK_SYNC=1`, `STRATA_QWEN4_PF_PIPELINE_OVERLAP=1`, `STRATA_QWEN4_PF_MICRO_CHUNK=2048`, `STRATA_QWEN4_HANDOFF_Q8=1`, `STRATA_QWEN4_PP4_GROUP_BALANCE=1`, `STRATA_QWEN4_PF_CKPT_ASYNC_D2H=1`, `STRATA_QWEN4_SHORT_CKPT_GATE=1` |
| **Decode Kernels, 72 MiB L2 & CUDA Graphs** | Fused IQ grouped MoE decode, `NC8` down-projection, per-batch-group CUDA graphs with coalesced parallel launches, `72 MiB` L2 residency pinning, wide `sm_89` MMVQ, shared 4-bit MTP sidecar with `T=2` batched projections, and compact Q8 PLE rows. | `STRATA_QWEN4_DECODE_MOE_FUSED_IQ=1`, `STRATA_QWEN4_MOE_NC8=1`, `STRATA_QWEN4_MOE_NC8_DOWN_ONLY=1`, `STRATA_QWEN4_BATCH_GROUP_GRAPHS=1`, `STRATA_QWEN4_GRAPH_COALESCE=1`, `STRATA_QWEN4_GRAPH_PARALLEL_LAUNCH=1`, `STRATA_QWEN4_PLE_COMPACT_Q8=1`, `STRATA_QWEN4_MTP_HC_Q8=1`, `STRATA_QWEN4_MTP_QUAD_FAST=1`, `STRATA_L2_PERSIST=1`, `STRATA_MMVQ_IL_89_WIDE=1`, `STRATA_MTP_Q4_SHARED=1`, `STRATA_MTP_PAIR_T2=1` |
| **Interactive-First Scheduler & Cohort Admission** | Adaptive prefill-yield (`1024`-tok active micro-chunks), concurrent cold-burst cohort admission (`cap=16`, `budget=34,816`, `7/2.5/14 ms` coalescing), HRRN remaining-length priority, short-first interactive admission (`<= 2048` tok, `30 s` aging cap), and `70%` decode airtime over binary delta IPC. | `STRATA_QWEN4_ADAPTIVE_BYIELD=1`, `STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE=1024`, `STRATA_QWEN4_BADMIT_CONC_PREFILL=1`, `STRATA_QWEN4_BADMIT_COLD_CAP=16`, `STRATA_QWEN4_BADMIT_COLD_MAX_DELTA=8704`, `STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET=34816`, `STRATA_QWEN4_SCHED_HRRN_LREM=1`, `STRATA_ADMIT_SHORT_FIRST=2048`, `STRATA_BATCH_DECODE_SHARE=0.70`, `STRATA_ADMIT_MAX_WAIT_S=30`, `STRATA_BINARY_IPC=1`, `STRATA_IPC_DELTA=1` |
| **Merkle Prefix Cache, Shared KV Pool & NVMe** | Opt-in Merkle prefix caching with read-only resume lookups and `O(1)` base captures, copy-on-write shared prefix cloning, bounded `1024 MiB` Tier-0 index, hard-capped NVMe write queue (`2048/4096 MiB`), lazy host KV, background NVMe reaper, and on-demand lazy vision encoder loading. | `STRATA_MERKLE_CACHE=1`, `STRATA_SHARED_KV_POOL=1`, `STRATA_PREFIX_COW=1`, `STRATA_SHARED_KV_TIER0_MAX_MIB=1024`, `STRATA_BASE_PREFIX_CLONE=1`, `STRATA_NVME_PERSIST=1`, `STRATA_NVME_HYDRATE_PUSH=1`, `STRATA_NVME_REAPER=1`, `STRATA_KV_HOST_LAZY=1`, `STRATA_CONV_NO_MLOCK=1`, `STRATA_THP_DISABLE=1`, `STRATA_VISION_LAZY=1`, `STRATA_VISION_IDLE_S=300` |

### Evaluated & Permanently Disabled Switches (`KEEP OFF`)

To prevent regressions, the following explored mechanisms are explicitly kept disabled or removed:
- **Multi-stage / speculative pitfalls:** `STRATA_READ_WIN_MAX_T=1` (misaligns `turn_at` across multi-stage splits), `STRATA_EMBED_VRAM=1` (stale cached needle recall), `STRATA_SLOT_READ=1` (burst regression and stale recall), `STRATA_KV_COPY_RESIDENT=1` (long-context repetition collapse with lazy host KV).
- **Flat or regressive kernels:** `STRATA_TOPK_SPLIT=1` (4-user regression), `STRATA_PREFILL_HELP=1` (mixed-load regression), `STRATA_GU_SWIGLU=1`, `STRATA_PIPED_SUFFIX=1`, `STRATA_QWEN4_PF_W8I8_AUTOTUNE=1` (within noise), `STRATA_QWEN4_PF_GDN_AB_FUSE=1` (logit divergence `KL > 0`), `STRATA_QWEN4_PF_LM_SLICE_PIPE=1` (within noise), `STRATA_QWEN4_PF_NO_ROUTER_D2H=1` (`+10%` burst wall-time regression), and `STRATA_QWEN4_PP4_DECODE_SPIN_SYNC=1` (flat steady decode).
- **Aggressive burst coalescing (`20/8/40 ms`):** Although wider coalescing accelerates 16-user cold bursts further, it adds `+60 ms` solo TTFT and `+453 ms` 16-user decode TTFT; production keeps the default `7/2.5/14 ms` window.

---

## 5. Verification Gates & Benchmarking Discipline

Every optimization must pass all four offline and live qualification layers before promotion to `main` and `green`:

1. **Zero CUDA Register Spills (`sm_89`):**
   ```sh
   python3 tools/check_cuda_spills.py build-q4lite/libstrata_kernels.a build-q4lite/libstrata_core.a build-q4lite/libstrata_engine.a
   python3 -m unittest tools.test_check_cuda_spills
   ```
   All production `sm_89` archives and parity binaries must report `0 not allowed`.
2. **Offline Unit, Registry & Docs Gates:**
   ```sh
   python3 tools/check --only docs
   python3 tools/settings_register.py --check
   python3 -m unittest tools.test_settings_register
   PYTHONPATH=terminal python3 -m unittest terminal/tests/benchmarks/test_publish_scorecard.py
   ```
   After regenerating `docs/SETTINGS.md` with `python3 tools/settings_register.py --docs`, confirm the Terminal serve-side switch section (`STRATA_VISION_LAZY`, `STRATA_NVME_REAPER`, `STRATA_BINARY_IPC`, etc.) renders cleanly at the bottom of [SETTINGS.md](../SETTINGS.md).
3. **Idle-GPU Parity & 4-Tool NVIDIA `compute-sanitizer`:**
   Run affected `*_parity` and `*_test` binaries under `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`) with `0` errors and `0` bit/token mismatches.
4. **Live Interleaved `A1 / B / A2` & Behavioral / Frontier Qualification:**
   - Gate serving speedups with interleaved `A1 / B / A2` measurements on quiet CPUs using fresh session IDs, uniform GPU clocks, and matched prompt/output lengths.
   - Next-token logit parity (`KL = 0.0`, `30/30` top-1) is necessary but never sufficient on its own: every candidate stack must also pass long-context needle retrieval (`9/9` across `1K/32K/128K`), thinking/coding/tool smoke checks, and full multi-domain evaluation suites (`HumanEval+`, `LiveBench Reasoning`, `BFCL`, `MRCR 400K`) with `VmSwap = 0` and `0` GPU driver faults (`Xids`).

---

## 6. Upstream Sync Protocol (`Niko1221/Strata`)

1. Inspect upstream divergence before rebasing or cherry-picking:
   ```sh
   git fetch upstream && git log HEAD..upstream/main --oneline
   python3 terminal/tools/upstream_sync_audit.py --repo . --upstream-ref upstream/main --fetch
   ```
2. Stage integration on a dedicated branch off `main`, preserving `engine/include/strata/core/nv_defaults.hpp`, `--vanilla-defaults`, opt-in defaults (`default=0`), and the `STRATA_READ_WIN_MAX_T=0` multi-stage invariant.
3. Keep the public repository free of host-specific IPs, private filesystem paths, or external lab infrastructure names, and verify `tools/check --only docs`, `check_cuda_spills.py`, sanitizer parity suites, live qualification, and all GitHub Actions CI workflows before advancing `main` and `green`.

---

## 7. Upstream & Community Attribution

| Project | License | Role in Strata-AGX |
| --- | --- | --- |
| [Niko1221/Strata](https://github.com/Niko1221/Strata) | MIT | Upstream inference engine core, `q4_lite` / `flash_next` runtime, and CUDA kernel foundation |
| [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) | Apache-2.0 | Qwen4 prefill/decode optimization and QSA sparse indexer technique references |
| [RadixArk/Qwen4-35B-A3B-Dflash2](https://github.com/RadixArk/Qwen4-35B-A3B-Dflash2) | Apache-2.0 | Qwen4 speculative drafting and MoE serving technique references |
| [lxe/inference-optimization](https://github.com/lxe/inference-optimization) | CC0-1.0 | Public-domain LLM inference optimization technique corpus |
