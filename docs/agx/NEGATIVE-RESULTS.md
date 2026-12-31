# Negative Results & Rejected Optimization Levers (`42` Numbered + `9` Related = `51` Total)

Most CUDA and serving optimizations that look promising on paper fail on real silicon. `Strata-AGX` enforces a strict rule: **an optimization is rejected if it spills registers, regresses tail latency or mixed-workload concurrency, violates VRAM/RAM safety floors, drifts numerically (`KL > 0`), or fails to beat the existing baseline cleanly on clock-matched interleaved A/B runs.** Even parity-clean kernels (`0-ULP` FP parity / bit-identical logits, `KL = 0.0`) are retired immediately if real-hardware end-to-end throughput stays flat or regresses.

This ledger documents **`42` numbered rejected optimization campaigns plus `9` related single-knob scheduler and speculative-depth rejections (`51` total)** evaluated during `Strata-AGX` development across `4× RTX 4090 (sm_89)` and `2× RTX 3090 (sm_86)`, bucketed by physical root cause so engineers can avoid repeating the same dead ends.

---

## Summary by Physical Root Cause (`42` Numbered + `9` Related = `51` Total)

| # | Physical Root-Cause Bucket | Numbered (+ Related) | Primary Hardware / Systems Mechanism |
| --- | --- | ---: | --- |
| 1 | **[Register-Spill Wall & Occupancy Collapse](#1-register-spill-wall--occupancy-collapse-6-levers)** | `6` | Extra SMEM/GPR staging drops CTAs/SM or adds net ALU instructions (`IADD3+FADD` vs. `I2FP`) |
| 2 | **[`>= 88%` SOL Bandwidth Ceiling & Physical Floor Limits](#2--88-sol-bandwidth-ceiling--physical-floor-limits-8-levers)** | `8` | Hot kernels already saturate practical GDDR6X bandwidth or hit `O(K)` screening / packed-swap overhead |
| 3 | **[L2 / Shared-Memory Contention & PCIe / VRAM Topology Walls](#3-l2--shared-memory-contention--pcie--vram-topology-walls-9-levers)** | `9` | `6 MiB`/`72 MiB` L2 thrash, `x4` chipset PCIe bottlenecks (`4.5–6.0 GB/s`), WDDM / VRAM pigeonhole OOM |
| 4 | **[`KL > 0` Numerical Drift & Precision-Sensitivity Failures](#4-kl--0-numerical-drift--precision-sensitivity-failures-7-levers)** | `7` | `40`-layer MoE router amplification of `1`-ULP / low-bit / FP8 rounding (`KL > 0.001`) |
| 5 | **[Launch, Synchronization & Scheduling Tax Exceeding Compute Savings](#5-launch-synchronization--scheduling-tax-exceeding-compute-savings-8--5-related-levers)** | `8` (`+5`) | Stream-priority starvation, serial `PP4` tap RTT (`9.5 ms`), or redundant host sync overhead |
| 6 | **[Batched / Mixed-Workload & `Temp=0.7` Speculative Regressions](#6-batched--mixed-workload--temp07-speculative-regressions-4--4-related-levers)** | `4` (`+4`) | Higher draft depth or heuristic pruning inflates step latency faster than accepted-token yield |
| | **Total Rejected Engine Levers** | **`42` (`+9` = `51`)** | **Rejected configurations kept OFF (`=0`) or reverted (`#7` & `#34` have narrowed Ada-only rescues noted inline; see §4 for rejected LoRA `vis-orth-k32`)** |

### Shorthand Legend

- **Hardware / PTX:** `SOL` = Speed-of-Light theoretical roofline; `GPR` = general-purpose register; `SMEM` = shared memory; `CTA` = cooperative thread array (thread block); `WDDM` = Windows Display Driver Model (WSL2 GPU driver path); `UVA` = Unified Virtual Addressing; `THP` = `2 MiB` Transparent Huge Pages; `TBW` = NVMe terabytes written.
- **Model / Runtime:** `GDN` = Gated DeltaNet linear-attention layer; `QSA` = Qwen Sparse Attention layer; `PLE` = Per-Layer Embedding table; `MTP` = Multi-Token Prediction speculative draft head; `PP4` / `DP2×PP2` / `SP2` = 4-stage pipeline / 2-replica×2-stage / 2-way sequence parallelism; `TTFT` / `ITL` = time-to-first-token / inter-token latency.
- **Verification:** `ULP` = unit in the last place; `KL` = Kullback-Leibler divergence vs. baseline logits; `ABBA` = interleaved baseline/candidate/candidate/baseline measurement protocol.

---

## 1. Register-Spill Wall & Occupancy Collapse (`6` Levers)

| # | Lever / Flag | Rig / Regime | Measured Outcome | Root-Cause Limit |
| ---: | :--- | :--- | :--- | :--- |
| 1 | `STRATA_DEC_SHORT_BATCH_MMA=1` | `4×4090` `c=24` | `-9.7%` decode | `75–85%` wasted TC lanes (`KL 0.633`) |
| 2 | Dense `Q8_0` `sw[4]` `cp.async` + `i2f_small` | `sm_89` / `sm_86` | `+7.6%..+26.4%` latency | `+64` ALU ops + `26.1 KiB` SMEM |
| 3 | Wide `HC_BF16TC` (`T > 8`) | `4×4090` `c=24` | `-80 tok/s` decode | Per-CTA reg/SMEM pressure |
| 4 | `sm_86` 1-buf GDN + `HC T_strip=256` + lock-free | `2×3090` `c=12` | `-11.09%` (`HC`) | `KL 0.259` + spin wrap bug |
| 5 | GDN `128`-SM / `82`-SM 1-wave re-tiling | `sm_89` / `sm_86` | Slower than 2-pass | High reg/SMEM vs. deferred FP32 |
| 6 | `STRATA_GDN_STATE_TRANSPOSED=1` | `4×4090` `c=24` | `0.88×` (`-12%`) | Failed `0-ULP` + aliasing hazard |

<details><summary><b>Forensic &amp; SASS details (#1–#6)</b></summary>

1. **Short-Batch `mma.m16n8k32` MoE Decode (`STRATA_DEC_SHORT_BATCH_MMA=1`):** Even after three iterations achieving `0 B` stack spills (`56/56` kernels, `max_reg=128`, `memcheck=0`), `256`-expert top-8 routing at `T=12` leaves `>90%` of active experts with only `1–2` tokens, wasting `75–85%` of `N=8` Tensor Core lanes (`43.6–62.1%` DRAM SOL vs. `~88%` MMVQ). Reduced `4×4090` `c=24` decode by `9.7%` (`2,674 -> 2,414 tok/s`), `c=1` by `36.5 tok/s`, and failed `KL` (`13/15`, `max 0.633`).
2. **Dense `Q8_0` `sw[4]` Double-Buffered `cp.async` + Standalone `i2f_small`:** Passed `0-ULP` FP parity and all sanitizers (`STACK: 0`, `REG: 94`), yet slowed `16/16` cold-L2 shapes on both `sm_89` (`+7.6%..+12.9%` latency) and `sm_86` (`+2.2%..+26.4%`). SASS forensics showed both halves regressed independently: standalone `dq_i2f_small` replaced `64×` native single-op `I2FP.F32.S32` with `64× IADD3 + 64× FADD` (`+64` net ALU ops/iter), and the 4-stage double-buffered SMEM schedule (`sw[4]`, `26.1 KiB` vs. `17.4 KiB` SMEM, `+4 LDGSTS/+1 DEPBAR/+4 BRA`) hurt occupancy and scheduling.
3. **Wide `HC_BF16TC` (`T > 8`) Launch Expansion:** Widening `HC_BF16TC` tiles past `T=8` increased per-CTA register/SMEM pressure and reduced `4×4090` `c=24` sustained decode by `80 tok/s`; reverted to default off (`0`).
4. **Ampere Single-Buffer 2-CTA/SM GDN + `HC T_strip=256` + WDDM Lock-Free Decode Bundle:** Passed offline `0`-register-spill checks, but live `2×3090` A/B lowered `128K` prefill by `2.85%` and `c=12` decode by `3.0%` on single-buffer 2-CTA GDN, `HC T_strip=256` lowered throughput by `11.09%` and failed `KL` (`0.259`), and WDDM lock-free decode (`STRATA_SM86_WDDM_LOCKFREE_DEC=1`) suffered a `UINT32_MAX` spin-wait wrap defect and `0%` reachability under pipelined batching.
5. **GDN `128`-SM / `82`-SM 1-Wave Re-Tiling:** Enlarging per-CTA register/SMEM footprint to force single-wave SM saturation underperformed lower-pressure `2`-pass deferred FP32 DeltaLog designs and was retired before shipping.
6. **Transposed Zero-Barrier FP32 GDN State Layout (`STRATA_GDN_STATE_TRANSPOSED=1`):** Compiled at `0` register spills (`40/40` kernels), but ran `0.88×` (`12%` slower) on `c=24` cold-L2 decode (`34.8` vs. `30.7 us`), failed `0-ULP` FP parity, and introduced state-aliasing and CUDA-Graph lifetime hazards.

</details>

---

## 2. `>= 88%` SOL Bandwidth Ceiling & Physical Floor Limits (`8` Levers)

| # | Lever / Flag | Rig / Regime | Measured Outcome | Root-Cause Limit |
| ---: | :--- | :--- | :--- | :--- |
| 7 | `STRATA_MOE_DEC_MLP_V2=1` (ungated `v2.0`)* | `2×3090` `c=1` / `4×4090` | `-3.6%..-7.4%` (`c=1`) | Baseline already `~88–89.6%` SOL |
| 8 | Zero-roundtrip direct-`BF16` PLE GEMM | Dual-rig `131K` PF | `+0.03%` / `-0.36%` | `<= 0.2%` physical floor (`3–6 ms`) |
| 9 | `STRATA_SPLIT_HEAD_PLANAR_Q6K=1` / `V2` | `4×4090` `c=24` | `-15.13%` decode | `99.6%` TopK64 overflow (`O(K)` bound) |
| 10 | `qsa_prompt_attn_q4_mq8` (8-query union) | `4×4090` / `2×3090` | `0.54–0.77×` / `0.48–0.70×` | L2 already hits + sync/FMA wall |
| 11 | `cc < 90` multi-CTA greedy sampler | Dual-rig live | `0%` live hit rate | Upstream argmax owns hot path |
| 12 | CPU AVX2 `BF16` PLE dequant / flags | Dual-rig live | `~0%` E2E ceiling | GPU `PLE_COMPACT=1` already active |
| 13 | Early MTP / `T=1` bitplane Top-64 pack | Dual-rig live | Retired | Same `O(K)` `L1` overflow as `#9` |
| 14 | `STRATA_Q8_PACKED=1` (w/ static LoRA) | `4×4090` `c=8` / `2×3090` | `-5.07%` / `-1,310 MiB` | Packed swap overhead (kept `=0`) |

<details><summary><b>Forensic &amp; SASS details (#7–#14)</b></summary>

7. **Ungated Cross-Rig `Q4_K_S` `T=12` MoE Decode `V2` Kernel (`STRATA_MOE_DEC_MLP_V2=1` on `sm_86` / Low-Group Decode):** After eliminating register spills (`0/0` on `Q4_K`), `0-ULP` FP parity and bit-identical logits (`KL = 0.0`, `15/15`) passed cleanly on both rigs. However, live baseline MoE decode kernels already achieved `~88–89.6%` of practical GDDR6X bandwidth SOL (`712 GB/s` on `285 W` Ampere), leaving ungated `v2.0` on `4×4090` (`+0.73%`) and `2×3090` (`+0.59%`) within noise while lowering `2×3090` `c=1` by `3.6%..7.4%`. **Live-Config Reconciliation (`v2.1` Narrowed Ada High-Batch Rescue):** In `engine/src/kernels/cuda/iq_kernels.cu`, `STRATA_MOE_DEC_MLP_V2=1` (`v2.1`, `0 B` spills, `KL = 0.0`) was subsequently gated strictly to Ada `sm_89` (`dev_cc >= 890`) and high-concurrency batches (`cap_groups >= 32`), leaving `c=1` and all Ampere `sm_86` runs on the baseline kernel; under that narrowed gate, live `4×4090` configs enable `STRATA_MOE_DEC_MLP_V2=1` (`+2.42%..+4.36%` concurrent decode), while `sm_86` and ungated/low-group decode remain permanently OFF (`=0`).
8. **Zero-Roundtrip Direct-`BF16` PLE Prefill GEMM:** Skipping `ple_bf16_dequant` + `to_bf16` over `131K × 2560` passed `KL = 0.0` on both rigs, but the physical memory ceiling was only `3–6 ms` (`<= 0.2%` of `2,500 ms` on `4×4090`, `<= 0.06%` of `9,218 ms` on `2×3090`), matching measured `+0.03%` / `-0.36%` noise; `390` LOC of churn was cleanly reverted.
9. **2-Pass Planar `Q6_K` `lm_head` Screening (`STRATA_SPLIT_HEAD_PLANAR_Q6K=1` / `V2=1`):** Passed bit-identical logit parity (`KL = 0.0`, exact top-k match, `0` sanitizer errors), yet slowed `4×4090` `c=24` by `15.13%` (`+2.46 ms` p50) and `2×3090` `c=12` by `12.28%` (`+2.98 ms`). Root cause: the `hi4/lo2` `L1` remainder bound scales `O(K)` while true logits scale `O(sqrt(K))` (`2·m_safe = 7.16σ` at `K = 2,048`), causing `~99.6%` TopK64 overflow and a silent second `417 MiB` full-vocabulary read at `1 CTA/SM`.
10. **CTA-Shared 8-Query Sorted-Union `QSA` `Q4_0` Attention (`qsa_prompt_attn_q4_mq8`):** Ran `0.54–0.77×` slower on `4×4090` (Ada's `72 MiB` L2 already absorbs the `75.5 MiB` sparse KV set in hardware while sorted-union synchronization added overhead) and `0.48–0.70×` slower on `2×3090` (FP32 FMA wall + warp divergence), plus `racecheck` hazards.
11. **`cc < 90` Multi-CTA Greedy Sampler Rewrite:** Microbenchmarked `10×` faster (`28` regs, `0` register spills, exact integer argmax match), but recorded `0%` live hit rate on both rigs because upstream `argmax_rows_kernel` and bitplane argmax already owned the hot path; also exposed a single-core CPU pinning slowdown (`1.1%` lower sustained decode).
12. **CPU AVX2 `BF16` PLE Dequant & Build Flag Revival:** GPU-side `STRATA_PLE_COMPACT=1` already moved `BF16` PLE dequantization off the CPU hot path (`~0%` end-to-end ceiling), and native target flags (`-march=znver3`, `89-real;86-real`) were already wired in CMake presets.
13. **Early Speculative & Screening Kernel Pack (experimental MTP draft pack, `T=1` Bitplane Top-64, Unread-Layer Skips):** Validated components migrated to dedicated designs, while `T=1` bitplane head screening hit the same `L1` remainder overflow wall (`#9`) and was permanently retired.
14. **Packed `Q8_0` Decode Swap Buffers (`STRATA_Q8_PACKED=1` with Static LoRA):** Passed bit-identical logit parity (`KL = 0.0`) with `110` packed swaps across stages, but reduced live decode throughput and VRAM headroom on both rigs (`docs/results/2026-12-30/dual_rig_showcase_summary.json`): on `4×4090`, it cost `1,310 MiB` of free VRAM, lowered mixed prefill-decode by `54.9 tok/s`, lowered `c=1` by `2.64%` (`361.4` vs. `371.2` e2e), and lowered `c=8` by `5.07%` (`1,547.1` vs. `1,629.7` e2e); on `2×3090`, it cost `748 MiB` on GPU0 and `672 MiB` on GPU1 and lowered `c=1` by `7.65%` (`213.87` vs. `231.58 tok/s`). Permanently kept **`=0`** in production (`STRATA_Q8_PACKED=0`), while its two winning companion changes shipped enabled: lazy GPU LoRA delta allocation (`delta_pairs=0` on all `6/6` GPUs) and Ada `L2HotArena` (`120/120` shared-expert tensors pinned inside `<= 48 MiB`/GPU at `+0 MiB` net VRAM on `4×4090`).

</details>

---

## 3. L2 / Shared-Memory Contention & PCIe / VRAM Topology Walls (`9` Levers)

| # | Lever / Flag | Rig / Regime | Measured Outcome | Root-Cause Limit |
| ---: | :--- | :--- | :--- | :--- |
| 15 | Elastic `DP2×PP2` + `SP2` 4-GPU prefill | `4×4090` `24×262K` | `1.80 GiB` OOM | RAM/VRAM pigeonhole + `x4` PCIe |
| 16 | `STRATA_PREFILL_LM_TOKENS=8192` + `COW_FORK` | `4×4090` `PP4` | `-37%..-55%` PF | Breaks `PP4` pipelining |
| 17 | `STRATA_PF_HANDOFF_MODE=3\|4` | `4×4090` `131K` PF | `-16.0%` PF (Mode 3) | `65` vs. `32 MiB` wire; Mode 4 `KL` |
| 18 | `STRATA_GDN_STATE_L2_EF=1`, `E12_DECODE` | `4×4090` `c=24` | `-2.59%..-4.52%` | Evicts warm state; `E12` OOM |
| 19 | Device `32 MiB` persisting L2 + Streaming | `4×4090` `c=24` | Starved decode | `72 -> 40 MiB` active L2 pool |
| 20 | `72 MiB` L2 lock + PLE VRAM UVA cache | `4×4090` `c=1` / `c=24` | `-12%..-29%` (`c=1`) | Uncached UVA beats hidden H2D |
| 21 | Early snapshot clone + NVMe double-TBW | `2×3090` WDDM | Superseded | Streamed-KV residency conflict |
| 22 | `kv_mode==1` batch append / knapsack / D2H | `2×3090` `s12` / `c=1` | `-2.2%` (`c=1` D2H) | Unmirrored pages caused IMA |
| 23 | Dual vision worker / `kRows=8160` ViT | `2×3090` / `4×4090` | `-12.5%` (`c=1`) | `6 MiB` L2 thrash / `201 MiB` ViT |

<details><summary><b>Forensic &amp; SASS details (#15–#23)</b></summary>

15. **Elastic `DP2×PP2` Dual-Replica (`24×262K`) + `SP2` Cooperative 4-GPU Prefill:** Physics-killed by memory and PCIe pigeonhole limits: two `MAP_PRIVATE` `BF16` PLE mappings (`76.3 GiB`) exceed host cgroup RAM (`84 GiB`), two `12×262K` KV pools + resident experts exceed `47.2 GiB` usable VRAM per GPU pair (`1.80 GiB` OOM deficit), `PP2` runs `4.8%..5.6%` slower than `PP4` on `c=1`, and `SP2` bidirectional wire (`5.41 GiB` total across `131K` tokens = `2.705 GiB` / `2.905 GB` per direction) stalls `~0.65 s` per direction full-duplex over `4.5 GB/s` chipset PCIe lanes (`~1.29 s` if half-duplex).
16. **8K Layer-Major Resident Prefill Super-Chunk (`STRATA_PREFILL_LM_TOKENS=8192`) + `GDN_COW_FORK`:** Layer-major execution destroys 4-stage `PP4` pipelining on 100%-resident multi-GPU rigs (`37%` to `55%` slower than chunked `PP4`), while `STRATA_GDN_COW_FORK=1` had `0` live callers and disabled fast contiguous snapshot cloning.
17. **Mode-3 / Mode-4 Inter-Stage Handoff Codecs (`STRATA_PF_HANDOFF_MODE=3|4`):** *(Note: PCIe `BAR1-P2P` transport itself is a core shipped multi-GPU enabler — only the Mode-3/Mode-4 handoff codec variants were rejected.)* Mode 3 achieved `KL = 0.0` vs. FP32 (`18.95%` less wire than FP32), but pushing `65 MiB` vs. `32 MiB` `BF16` over `x4` PCIe lowered `131K` prefill by `16.0%`, `32K` prefill by `13.9%`, and `c=24` decode by `6.3%`; Mode 4 failed `KL` (`0.893–0.938`).
18. **GDN State `L2::evict_first` + Dormant Flag Sweep (`STRATA_GDN_STATE_L2_EF=1`, `E12_DECODE`):** `GDN_STATE_L2_EF=1` (`0` register spills, `KL = 0.0`) evicted still-warm recurrent state from L2 and lowered `4×4090` `c=24` decode by `2.59%..4.52%` (`+0.49%` noise on `2×3090`); `E12_DECODE` OOMed at `24×262K`, while `HC_UPMIX_Q8` (`KL 1.189`) and `PF_HC_IMMA` (`KL 1.267`) failed numerical parity.
19. **Device-Scope `32 MiB` Persisting L2 Window + `cudaAccessPropertyStreaming` in Prefill:** Globally locking `32 MiB` of Ada's `72 MiB` L2 starved concurrent `c=24` decode under `STRATA_PIPED_CONCURRENT=1` (`72 -> 40 MiB` active pool), while `missProp=Streaming` evicted hot recurrent metadata and broke CUDA Graph capture rules.
20. **Unbounded `72 MiB` L2 Persistence + Distributed PLE VRAM UVA Cache:** Locking L2 globally or caching `BF16` PLE shards in VRAM over PCIe UVA (`STRATA_PLE_VRAM_CACHE_MIB > 0` with `STRATA_PLE_VRAM_DISTRIBUTED=1` — the distributed flag defaults `true` in `env.cpp` but is an inert no-op while `STRATA_PLE_VRAM_CACHE_MIB=0` in production) replaced `3–11 us` hidden RAM H2D transfers with uncached UVA misses, lowering `c=1` by `12%..29%` and `c=24` by `4.1%..6.9%`.
21. **Contiguous Snapshot Clone & NVMe Double-TBW Draft on `sm_86` WDDM:** Early combined draft conflicted with `sm_86` WDDM streamed-KV residency limits (`kv_resident < max_context`) and was superseded by separate bounded snapshot-pool and TBW-governor implementations.
22. **`kv_mode==1` WDDM Batch Append + Indirect Knapsack + MTP Direct D2H:** Lifting the `kv_mode==1` guard for `INDIRECT_KNAPSACK` caused illegal memory accesses at `S=6` (unmirrored host-streamed KV pages), `BATCH_APPEND` landed flat (`+0.2` `s12`, `-1.15` `b12`), and MTP direct D2H lowered `2×3090` `s12` by `1.3%` and `c=1` by `2.2%`.
23. **Early Monolithic Vision HW Pipeline (Dual Vision Worker / `kRows=8160` ViT Chunking):** Placing a second vision worker on the `2×3090` Stage-0 GPU collided on `6 MiB` L2 and WDDM `/dev/dxg`, lowering `c=1` by `12.5%` and spiking swap to `1.2 GiB`; likewise, `kRows=8160` single-shot FHD ViT chunking blew FP32 activations to `201 MiB` (`2.8×` Ada L2) and overflowed the `20 MiB` FP8 workspace cap. Replaced by single-worker low-priority streams and `kRows=2048` Mode-3 FP8 TC (`PROTECT_ENDS=2`).

> **Hardware PTX Trap & Memory Policy Notes:** Two additional low-level hardware laws emerged during these audits: (a) on `sm_89` / `sm_86`, never attach `.L2::cache_hint` to `cp.async.cg.shared.global` (triggers `CUDA 715` illegal instruction / silent corruption; reserve `L2::evict_first` strictly for regular `ld.global.nc`); and (b) RAM-locked `BF16` PLE (`~38.8 GiB` locked `VmLck`, `~52 GiB` total RSS, `--ple-io ram` / `anon`) is used on daily-production serving rigs with `>= 64 GiB` minimum (`96 GiB+` recommended) host RAM to protect quality, whereas `Q8_0` PLE (`~20 GiB` PLE footprint, `~34–42 GiB` RSS) is reserved strictly as a RAM-constrained community fallback for `32–64 GiB` desktop hosts in `configs/agx-profiles.json`.

</details>

---

## 4. `KL > 0` Numerical Drift & Precision-Sensitivity Failures (`7` Levers)

| # | Lever / Flag | Rig / Regime | Measured Outcome | Root-Cause Limit |
| ---: | :--- | :--- | :--- | :--- |
| 24 | `HC_K256_PREQUANT` / `KGRP128_OUT_SM89` | `4×4090` Suite A | `max KL 1.013` / `0.847` | Near-zero PF delta (`+128`/`-336`) |
| 25 | `FP16+FP8` Ozaki-2 GDN + `HMMA Q4_0` QSA | `sm_89` | `KL 0.08..0.91` | `40`-layer router ampl.; half-rate FP8 |
| 26 | Relaxed `1`-ULP prefill bundle (4 vars) | `4×4090` PF | `-27.36%` (`NP=2`) | `0/4` passed (`KL 0.810` / router) |
| 27 | `QSA_ZS_PF_FUSED_TOPK` / `Q4_I8` | Dual-rig `>32K` PF | `-84.6%` (`4090` PF) | Quadratic collapse / `KL 0.910` |
| 28 | `STRATA_GDN_SKIP_SIDEM` + 6-CTA split | `2×3090` | `max KL 0.464` | Flipped tool validity; flat/slower |
| 29 | `PEARL` adaptive `SPLIT_W` `DFlash2` | `4×4090` `c=1` | `-10.3%` decode | `0/16` exact parity vs. MTP |
| 30 | `GDN_TC_FP16_CROSS=1` / `ZEROSHADOW=4` | `2×3090` | `KL 1.032` | Hard-banned; out-of-range flag |

<details><summary><b>Forensic &amp; SASS details (#24–#30 &amp; rejected LoRA)</b></summary>

24. **Prefill `HC_K256` Pre-Quantization & `KGRP128` Output Fusion (`STRATA_PF_HC_K256_PREQUANT`, `STRATA_PF_KGRP128_OUT_SM89`):** Isolated `1`-by-`1` on constant prompts, both failed Suite A `KL` (`0/15`, `max 1.013` and `5/15`, `max 0.847`) with near-zero or negative `131K` prefill delta (`+128` / `-336 tok/s`). Only `STRATA_PF_GDN_QKVZ_BF16=1` (`KL = 0.0`) survived.
25. **Hybrid `FP16 + FP8-E4M3` Ozaki-2 GDN Scan & `HMMA Q4_0` QSA Decode:** `QSA` decode proved bandwidth-bound (`28.4 FLOP/B`), while `sm_89`-only FP8 Ozaki-2 GDN (`rel_L2 ~ 1.2–1.5e-5`) crossed the `40`-layer MoE router `1`-ULP amplification floor (`KL = 0.08..0.91`), offered `< 1.5%` headroom after `0-ULP` FP GDN wins, and lacked `sm_86` support. (Separately, AD102 `QMMA.16832.F32.E4M3` is half-rate `330.3 TF/s` vs. `660.6 TOPS` exact INT32 `IMMA.16832.S8`, so FP8 GEMM is restricted to ViT.)
26. **Controlled `1`-ULP Relaxed-Precision Prefill (`HC-Strip-Reorder` + `GDN NP=2` + `FUSE_INJECT` + `T=4096`):** `0/4` variants passed on live `4×4090`: `T=4096` chunking dropped `1.26%`, `HC-Strip-Reorder` dropped `2.03%` and failed router-parity checks (`94.36%`), `GDN NP=2` dropped `27.36%`, and `FUSE_INJECT` was noise (`+0.04%`) while failing `KL` (`9/15`, `max 0.810`).
27. **`QSA` Fused Top-K (`>32K`) & `Q4_I8` Quantized Prompt Attention (`STRATA_QSA_ZS_PF_FUSED_TOPK`, `Q4_I8`):** `FUSED_TOPK=1` collapsed quadratically on both rigs (`84.6%` lower `131K` prefill on `4×4090`, `79.5%` lower `128K` prefill on `2×3090`, plus `>32K` OOB on `sm_86`); `Q4_I8=1` gained only `+0.6%..+0.9%` prefill while lowering `c=24` decode by `7.5%` and failing PPL/KL (`8/15`, `max 0.910`).
28. **GDN Single-Stream `gdn_sidem` Bypass + 6-CTA Split-4 + 3D Conv Commit (`STRATA_GDN_SKIP_SIDEM`):** Bypassing `gdn_sidem` triggered a hard `KL` failure (`13/15`, `max 0.464`, flipping tool-call validity) by exposing a latent single-stream prep bug; the `0-ULP` FP 6-CTA and 3D conv-commit sub-parts were flat-to-slower on `2×3090` (`s12 -0.8`, `b12 -7.2`, `c1 -3.5`).
29. **`PEARL` Adaptive `SPLIT_W` `DFlash2` (`4+4` / `6+6` / `8+6`):** Failed exact decode parity (`0/16` vs. same-binary MTP baseline) and lowered `c=1` throughput by `10.3%` (`329.6` vs. `367.4 tok/s`, `8.393 ms/round`, `pool_acc = 2.936`).
30. **Legacy Infra Rescue Bundle (`STRATA_GDN_TC_FP16_CROSS=1` & Out-of-Range `ZEROSHADOW=4`):** Contained `sm_86` `GDN_TC_FP16_CROSS=1` (hard-banned after failing `KL = 1.032` on `2×3090`, alongside `SM86_PF_HANDOFF_WC=2` at `KL = 1.405` and `PF_MHC_RMSNORM_REORDER=1` at `KL = 1.731`) and an invalid `ZEROSHADOW=4` setting (`env.cpp` clamps `[0, 2]`).

> **Rejected External Adapter Variant (NOT Loaded in Production) — SVD-Projected LoRA (`vis-orth-k32`):** A vision-orthogonal SVD-projected variant (`k=32`, layers `L00..L07`) of `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` failed text logit parity with **`KL = 1.398`** (`6/15` top-1 agreement) and was permanently rejected and **NOT loaded** in any production or benchmark run. Daily-production `v0.2.43-agx` runs unmodified `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` v5.0 at scale `0.5` (`+0 MiB` static merge via `STRATA_LORA_STATIC_MERGE_Q8=1`), or no LoRA when `--lora` is omitted (see [ATTRIBUTION.md](ATTRIBUTION.md)).

</details>

---

## 5. Launch, Synchronization & Scheduling Tax Exceeding Compute Savings (`8` + `5` Related Levers)

| # | Lever / Flag | Rig / Regime | Measured Outcome | Root-Cause Limit |
| ---: | :--- | :--- | :--- | :--- |
| 31 | `STRATA_PIPE_STREAM_PRIO=1` (`phi = -5`)* | `4×4090` mixed PD | `+125.4%` TTFT p95 | Starved MTP draft/PF (`=2` rescues) |
| 32 | `STRATA_BADMIT_CONC_PRIO=1` | `4×4090` mixed PD | `+535%` ITL p95 | Dominated by cohort caps |
| 33 | Serial `PP4` `DFlash2` hybrid auto-draft | `4×4090` `c=1` | `361.5` vs `383.4` | `9.52 ms` tap RTT + `574 MiB` VRAM |
| 34 | `BATCH_PLE_OVERLAP` / ungated `PMTP_FIRST`* | Dual-rig mixed/chaos | `+31.1%` TTFT p50 | `0` fires / WDDM `-9.40%` `b12` |
| 35 | Solo `PMTP_MTP_FIRST` + QSA / `HC V8` | Pre-coding audit | Killed / absorbed | Unreachable / scratch data races |
| 36 | Host fast-poll & pinned-history dedup | Dual-rig audit | `0%` E2E ROI | Fixes already live in runtime |
| 37 | Monolithic gateway SSE/NUMA draft | Serving plane | Replaced | Split into clean isolated commits |
| 38 | GPU bicubic ViT / `PIPED_LAUNCH_FIRST=1` | `4×4090` `c=24` | `-49..-168 tok/s` | Draft stalled behind verify graph |

<details><summary><b>Forensic &amp; SASS details (#31–#38 + 5 related scheduler rejections)</b></summary>

31. **Hardware Stream-Priority Elevation (`pl_stream` `phi = -5`, `STRATA_PIPE_STREAM_PRIO=1`):** Confirmed bit-identical logits (`KL = 0.0`, `4/4` decode streams elevated to `phi = -5`), but starving priority-`0` concurrent MTP draft and prefill streams lowered `4×4090` `c=24` pure decode by `4.49%` (`140.3 tok/s`), inflated mixed prefill-decode `TTFT p95` by `+125.4%` (`+2,060 ms`), and inflated Chaos Phase B `ITL p95` by `+31.0%`. **Live-Config Reconciliation (`=2` Strict 3-Tier Hierarchy):** In `engine/src/program/generate.cpp:17860-17865`, `STRATA_PIPE_STREAM_PRIO=1` is explicitly rejected (`phi` ties Tier 0 MTP); live `4×4090` configs enable `STRATA_PIPE_STREAM_PRIO=2` (`mid` priority), enforcing a strict 3-tier hierarchy below Tier 0 MTP.
32. **Primary-Context Prioritized Concurrent `BADMIT` (`STRATA_BADMIT_CONC_PRIO=1`):** Live-reachable with bit-identical logits (`KL = 0.0`), but clock-matched ABBA inflated mixed prefill-decode `TTFT p50` by `+63.8%` (`922 -> 1,510 ms`) and `ITL p95` by `+535%` (`40.17 -> 254.97 ms`), worsened Chaos wall by `+0.39%`, and was mathematically dominated by shipped sub-cohort/mixed-swarm caps.
33. **Serial `PP4` `DFlash2` Hybrid Auto-Draft:** Engineering fixes completely resolved `PP4` capture-commit + `pw=2` coexistence (`0` crashes, `0` register spills, `KL = 0.0`, `pool_acc = 3.454`), but serial `PP4` tap-gather round-trip latency (`9.52 ms/round`) made `c=1` decode strictly slower (`361.5` overall / `453.5` JSON) than live `pw=2` MTP (`383.4` / `592.6 tok/s`) while costing `574 MiB` Stage-3 VRAM.
34. **Stage-0 Launch-Before-PLE-Gather Overlap + Ungated `PMTP_MTP_FIRST` (`STRATA_BATCH_PLE_OVERLAP`, `STRATA_PMTP_MTP_FIRST`):** Bit-identical logits (`KL = 0.0`) on both rigs, but `STRATA_BATCH_PLE_OVERLAP=1` was structurally gated off (`0` fires) whenever `PLE_EARLY=1` + `PARK_RING=1` were active, and **ungated** `STRATA_PMTP_MTP_FIRST=1` degraded mixed/chaos and WDDM workloads (mixed prefill-decode `TTFT p50 +31.1%`, `ITL p95 +35.0%`, Chaos wall `+11.4%`, `2×3090` `b12` `-9.40%`). **Live-Config Reconciliation (Narrowed Non-WDDM Gate):** In `engine/src/program/generate.cpp`, `STRATA_PMTP_MTP_FIRST=1` was subsequently gated strictly off on WDDM/WSL2 (`!under_wddm_host`), non-finite flushes, and any concurrent prompt-read or KV-drain phase (`!(in_prompt_read || in_conc_prompt_read || pipe_skv_drain || pipe_skv_uploads)`). Live `4×4090` Linux configs enable that gated `STRATA_PMTP_MTP_FIRST=1`, whereas `STRATA_BATCH_PLE_OVERLAP` remains permanently rejected (`=0`) and `STRATA_PMTP_MTP_FIRST` stays OFF (`=0`) on WDDM/Ampere (`2×3090`).
35. **Redundant Solo `PMTP_MTP_FIRST` + Multi-Slice QSA / `HC V8` Draft:** Sub-levers were killed pre-coding (legacy `BN=64` unreachable; `HC V8` tripped the `>= 88%` SOL ceiling + router `KL` risk; parallel QSA slice streams introduced `4×` shared-scratch data races), and the surviving solo-only skip was absorbed cleanly into the standalone SHM batch-push commit.
36. **Host Hot-Path Fast-Poll & Pinned-History Dedup Bundle:** Audited and closed after confirming both genuine decode fixes (`slot_hist_h_` pinned allocation and fast-poll watchdog) were already integrated into the live runtime, leaving zero remaining E2E ROI.
37. **Monolithic Gateway SSE / NUMA / Sticky-Router Consolidation Draft:** Replaced by focused, independently verified Python/serving commits (`orjson`, cache-aware routing, and direct LAN forwarding) to avoid confounded multi-layer regressions.
38. **GPU Bicubic Vision Prep & `PIPED_LAUNCH_FIRST` Under Piped MTP (`STRATA_PIPED_LAUNCH_FIRST=1`):** `TEX_HW` + `ZERO_DOWNSCALE` + `libspng` already brought `12×` FHD vision encoding under `2.2 s`, while `PIPED_LAUNCH_FIRST=1` under piped MTP inverted draft launches behind 100%-SM verify graphs (`c=24` lower by `49..168 tok/s`, vision slower by `+0.37..+1.67 s`) for `< 5 us` theoretical upside.

> **Related Single-Knob Scheduler Rejections (`5` additional levers, kept `=0`):** Static CUDA Green Context SM carving (`GC_96_32`/`GC_80_48` inflated Chaos wall by `+31..+40.5%` and `TTFT p95` by `3.58×`), `STRATA_PP4_GROUP_TOTAL_BUSY=1` (starved Sarathi yields `21.5 -> 2`, Chaos stalls `4 -> 14`), `STRATA_SARATHI_PP4_ADAPTIVE_Q=1` (`Q=8192` exploded Chaos stalls `0 -> 22`), `STRATA_SLOT_READ_AHEAD=1` (`TTFT p95 +44.8%`, `c=1` lower by `23%`), and `STRATA_MTP_BOUNCE_KICK=1` on WDDM (`b12` lower by `16.0%`).

</details>

---

## 6. Batched / Mixed-Workload & `Temp=0.7` Speculative Regressions (`4` + `4` Related Levers)

| # | Lever / Flag | Rig / Regime | Measured Outcome | Root-Cause Limit |
| ---: | :--- | :--- | :--- | :--- |
| 39 | `STRATA_KNAPSACK_RING_ARBITER=1` | `2×3090` `s12_mix` | `-3.26%` / `-732 MiB` | `+25.8%` MoE expert wall |
| 40 | `RING=1 + MAX_D=2` / `BF16_HMMA_WIDE=1` | `4×4090` `s24_mix` | `-2.84%` / `-680 MiB` | Dominated by cost-aware knapsack |
| 41 | `W64_TC` dead-gate sweep (`EXACT_4CTA=2`)* | `2×3090` `s12` / `4×4090` | `-1.5%..-8.3%` | Mostly `cnt=1..2` (`TRIPLE_PIPE` rescues) |
| 42 | Early `LORA_Q8_PACK` / `Q8_INPLACE=1` | `4×4090` w/ LoRA | Demoted `310/310` hooks | Disabled prefill CUDA Graphs |

<details><summary><b>Forensic &amp; SASS details (#39–#42 + 4 related speculative-depth rejections)</b></summary>

39. **Ring-Coherent `T_ring ∈ {12, 16}` Adaptive Knapsack Arbiter (`STRATA_KNAPSACK_RING_ARBITER=1`):** True isolated ABBA (`KNAP=1`, `RING=0 -> 1`, `KL = 0.0`) proved zero throughput gain on `4×4090` (Prose `+0.16%` pure; Mixed Agentic `-1.85%` pure, `132 MiB` VRAM cost) and lowered `2×3090` `s12` by `2.15%`, `s12_mix` by `3.26%`, costing `732 MiB` VRAM (`+25.8%` MoE expert wall).
40. **Confounder-Free `RING=1 + MAX_D=2` & `sm_86` `BF16_HMMA_WIDE=1` Rescue Pair:** Isolated `KL = 0.0` ABBA with verified boot banners showed `4×4090` `RING=1 + MAX_D=2` lowered `s24_mix` by `2.84%` pure / inflated `ITL p50` by `+17.86%` (`680 MiB` VRAM cost) — strictly dominated by cost-aware knapsack (`+3.86%`, `+0 B` VRAM) — while `2×3090` `BF16_HMMA_WIDE=1` landed noise-flat (`b12 -1.44%`, `pf128 -0.18%`).
41. **Dual-Rig `W64_TC` Dead-Gate Sweep (`STRATA_MOE_SH9=0`, `MIN_ENT=64|96`, `EXACT_4CTA=2`, `SH9_W32=2`):** Passed `KL = 0.0` on both rigs, but forcing `W64_TC` 4-CTA/SM at `T=12` (`96` entries / `256` experts -> mostly `cnt=1..2`) lowered `4×4090` `c=24` by `2.0%..3.9%` (mixed prefill-decode `ITL p95 +37.8%`) and `2×3090` `s12` by `1.5%..8.3%` (`b12` by `7.7%`). **Live-Config Reconciliation (`sm_86` Triple-Pipe Pairing):** `STRATA_SM86_W64_EXACT_4CTA` stays `=0` on `4×4090`; `2×3090` configs enable `STRATA_SM86_W64_EXACT_4CTA=2` strictly paired with `STRATA_MOE_W64_TRIPLE_PIPE=1` and `STRATA_MOE_W64_TC=10`.
42. **Early Chaos Fairness / `LORA_Q8_PACK` / `MTP QSA` Reuse & `Shadow-SAM T=32` Bundle:** Superseded after starvation fixes landed independently (`10/64 -> 0/64`), while `STRATA_Q8_INPLACE=1` with static LoRA was permanently banned because it silently demoted `310/310` ~0% measured-overhead static LoRA hooks to slow FP32 runtime deltas and disabled prefill CUDA Graphs.

> **Related Batched `Temp=0.7` / Speculative-Depth Rejections (`4` additional levers, kept `=0`):**
> - `STRATA_ENTROPY_DRAFT_BUDGET=1`: Lowered `2×3090` `s12` by `27.7%` and `4×4090` `c=24` by `29.6%..32.2%` (`p99 +84.3%`).
> - `STRATA_SPEC_ROW_BUDGET=72 + ADAPTIVE_EMA=2` on `c=24`: Pushing 6-slot groups from `T=12` (`d=1`) to `T=18` (`d=2`) reduced steps by only `4.6%` while inflating per-step latency by `+23.0%` (`3.41 -> 4.19 ms`), reducing `c=24` throughput by `13.6%`.
> - `STRATA_MTP_TOP_K=3`: Pruning the draft head MoE from top-8 to top-3 lowered speculative acceptance (`69.9% -> 64.5%` on `c=1`, `68.6% -> 65.2%` on `c=24`), reducing `c=1` by `16.9 tok/s` and `c=24` by `96 tok/s`.
> - `--batch-groups 6` / `8` at equal `T=12`: Trading fixed `1.00`-token anchor rows for `0.31–0.46`-token draft-2 rows cut accepted yield by `19.5%` (`G=6`) and `35.3%` (`G=8`).

</details>
