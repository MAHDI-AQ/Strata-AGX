# Strata-AGX: Dual-Rig Ada (`sm_89`) & Ampere (`sm_86`) Sidecar Architecture

Technical architecture, sidecar code layout, multi-GPU topology profiles, verification gates, and upstream sync rules for `MAHDI-AQ/Strata-AGX` (`v0.2.43-agx`, pinned to [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.42 @ 64056e7d7`; release binary links zero GGML, MIT; note upstream `Strata v0.2.45` shipped December 29, 2026) targeting NVIDIA Ada Lovelace (`sm_89` / RTX 4090) and Ampere (`sm_86` / RTX 3090).

---

## 0. Active `v0.2.43-agx` Kernels Guide

`engine/src/agx/` holds both the active `v0.2.43-agx` production stack and archived/opt-in experiments (`=0` by default; see [NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md)). Reviewers auditing the live `v0.2.43-agx` fast path should start with these **24 active production files** (every path verified on disk):

| Subsystem | Active Production Files | Key Active Flags (`4×4090` / `2×3090`) |
| --- | --- | --- |
| **QSA Sparse Attention & Indexer** | [`engine/src/agx/cuda/qsa_prompt_attn_q4_v3_agx.cu`](../../engine/src/agx/cuda/qsa_prompt_attn_q4_v3_agx.cu) · [`engine/src/agx/cuda/qsa_indexer_tc_zeroshadow_agx.cu`](../../engine/src/agx/cuda/qsa_indexer_tc_zeroshadow_agx.cu) · [`engine/src/agx/cuda/qsa_decode_vec128_agx.cu`](../../engine/src/agx/cuda/qsa_decode_vec128_agx.cu) | `STRATA_PF_QSA_Q4_V3=1`, `STRATA_QSA_INDEXER_TC_ZEROSHADOW=1`, `STRATA_QSA_ZS_PF_TILED=1`, `STRATA_QSA_DEC_Q4_VEC128=1` (`0 B` reg-spill) |
| **Gated DeltaNet (`GDN`) & Hyper-Connections (`HC=4`)** | [`engine/src/agx/cuda/gdn_tc_agx.cu`](../../engine/src/agx/cuda/gdn_tc_agx.cu) · [`engine/src/agx/cuda/gdn_inproj_cat2_agx.cu`](../../engine/src/agx/cuda/gdn_inproj_cat2_agx.cu) · [`engine/src/agx/cuda/gdn_decode_prep_fused_agx.cu`](../../engine/src/agx/cuda/gdn_decode_prep_fused_agx.cu) · [`engine/src/agx/cuda/hc_soa128_wide_agx.cu`](../../engine/src/agx/cuda/hc_soa128_wide_agx.cu) · [`engine/src/agx/cuda/hc_upmix_v2_agx.cu`](../../engine/src/agx/cuda/hc_upmix_v2_agx.cu) | `STRATA_GDN_TC=1`, `STRATA_GDN_TC_NP=2`, `STRATA_PF_GDN_QKVZ_CAT2=1`, `STRATA_GDN_DEC_FUSE_PREP=1`, `STRATA_HC_SOA128_WIDE=1`, `STRATA_PF_HC_UPMIX_V2=1` |
| **MoE Prefill & Decode (`W64` / `SH9` / `K-Scalar`)** | [`engine/src/agx/cuda/moe_w64_tc_sm86_agx.cu`](../../engine/src/agx/cuda/moe_w64_tc_sm86_agx.cu) · [`engine/src/agx/cuda/moe_prefill_i8_2cta_agx.cu`](../../engine/src/agx/cuda/moe_prefill_i8_2cta_agx.cu) · [`engine/src/agx/cuda/moe_prefill_kscalar_v3_agx.cu`](../../engine/src/agx/cuda/moe_prefill_kscalar_v3_agx.cu) · [`engine/src/agx/cuda/moe_sh9_w32_agx.cu`](../../engine/src/agx/cuda/moe_sh9_w32_agx.cu) | `STRATA_MOE_W64_TC=10`, `STRATA_SM86_W64_EXACT_4CTA=2` (`sm_86`), `STRATA_PF_MOE_I8_2CTA=1`, `STRATA_PF_MOE_KSCALAR_V3=1`, `STRATA_MOE_SH9_W32=1` (`0 B` reg-spill) |
| **Dense `Q6_K`/`Q8_0` & Split LM Head** | [`engine/src/agx/cuda/t32_dense_2cta_agx.cu`](../../engine/src/agx/cuda/t32_dense_2cta_agx.cu) · [`engine/src/agx/cuda/dense_q6k_exact_agx.cu`](../../engine/src/agx/cuda/dense_q6k_exact_agx.cu) · [`engine/src/agx/cuda/split_head_bm64_agx.cu`](../../engine/src/agx/cuda/split_head_bm64_agx.cu) · [`engine/src/agx/cuda/router_fused_wide_agx.cu`](../../engine/src/agx/cuda/router_fused_wide_agx.cu) | `STRATA_T32_DENSE_2CTA=1`, `STRATA_DENSE_Q6K_NOSPILL=1`, `STRATA_SPLIT_HEAD_BM64_TOPK64=1`, `STRATA_ROUTER_FUSED_WIDE=1` (`0-ULP` FP parity, `0 B` reg-spill) |
| **Multi-GPU Pipeline, Speculative MTP, L2 & Async Park** | [`engine/src/agx/core/mtp_agx.cpp`](../../engine/src/agx/core/mtp_agx.cpp) · [`engine/src/agx/core/l2_hot_arena_agx.cpp`](../../engine/src/agx/core/l2_hot_arena_agx.cpp) · [`engine/src/agx/core/async_park_pipeline_agx.cpp`](../../engine/src/agx/core/async_park_pipeline_agx.cpp) · [`engine/src/agx/core/park_per_device_ring_agx.cpp`](../../engine/src/agx/core/park_per_device_ring_agx.cpp) | `STRATA_GROUP_DIST_MTP=3` (`4×4090`), `STRATA_PIPED_MTP=2`, `STRATA_L2_HOT_ARENA=1` (`sm_89`), `STRATA_PARK_ASYNC_PIPELINE=1`, `STRATA_PARK_PER_DEVICE_RING=1` |
| **Static LoRA Merge & Native `FP8` ViT (`sm_89`)** | [`engine/src/agx/core/lora_agx.cpp`](../../engine/src/agx/core/lora_agx.cpp) · [`engine/src/agx/cuda/lora_static_agx.cu`](../../engine/src/agx/cuda/lora_static_agx.cu) · [`engine/src/agx/cuda/vit_fp8_kgrp128_vit.cu`](../../engine/src/agx/cuda/vit_fp8_kgrp128_vit.cu) · [`engine/src/agx/cuda/vit_fa2_hd72_agx.cu`](../../engine/src/agx/cuda/vit_fa2_hd72_agx.cu) | `STRATA_LORA_STATIC_MERGE_Q8=1`, `STRATA_VIT_FP8_TC=3`, `STRATA_VIT_FA2_HD72=1`, `STRATA_VIT_FP8_KGRP128_3STAGE=1` |

---

## 1. Sidecar File Map, Hook Scope & Default-Flag Boundary (`v0.2.43-agx`)

Core Strata-AGX implementations live inside explicit `agx/` sidecar directories:

- **`engine/src/agx/` (`254` files total = `137` runtime + `117` tests):**
  - `87` runtime `.cu` files under `engine/src/agx/cuda/` (plus `39` co-located `*_test.cu` unit tests = `126` files in `cuda/`),
  - `45` runtime `.cpp` files under `engine/src/agx/core/`,
  - `4` runtime files under `engine/src/agx/program/`,
  - `1` flag-registry module (`engine/src/agx/env.cpp`),
  - `78` standalone unit tests under `engine/src/agx/tests/` (`78 + 39 = 117` total AGX C++/CUDA tests).
- **`engine/include/strata/agx/`:** `123` C++/CUDA headers.
- **`terminal/serve/agx/`:** `25` Python serving sidecar modules (cohort batch admission, prefix/NVMe tiers, CHBL routing, zero-copy SHM IPC, fast SSE streaming, tool/LoRA/vision helpers).
- **`tools/agx/`:** `36` verification, parity, hook-budget, and local CI mirror scripts/tests/manifests.

### Upstream Hook Scope & Source-Origin Boundaries

- **Upstream Hook Scope:** Wiring the sidecar into upstream `engine/` and `terminal/` touches `130+` non-AGX files. Every upstream file diff is audited and capped via [`tools/agx/check_agx_hooks.py`](../../tools/agx/check_agx_hooks.py) and [`tools/agx/hook_budget_baseline.json`](../../tools/agx/hook_budget_baseline.json), with **zero new CUDA entry-point kernels** permitted outside `engine/src/agx/`.
- **Zero-GGML Release Binary Qualification:** The compiled release `strata` binary links zero GGML code. The repository preserves upstream's `64`-file vendored `engine/third_party/strata-ggml` test/layout oracle and `76` allowlist entries in [`tools/no_ggml_allowlist.txt`](../../tools/no_ggml_allowlist.txt) (gated in CI by `tools/check_no_ggml.py --sources`).
- **Default-Flag Behavior:** Most AGX runtime switches default to off (`0`), with three explicit exceptions documented upfront:
  1. Five flags in `engine/src/agx/env.cpp` default to `true`: `STRATA_CONTIG_SNAPSHOT_STREAM_ST`, `STRATA_PLE_VRAM_DISTRIBUTED`, `STRATA_LORA_STATIC_MERGE_Q8`, `STRATA_LORA_FAST_BF16`, and `STRATA_LORA_PROMOTE_Q8`.
  2. `STRATA_VIT_FP8_FAST_ACCUM` defaults to `1` when `STRATA_VIT_FP8_TC=1` is active.
  3. `STRATA_Q4_OPT` defaults to `1` on CUDA `q4_lite` builds (`engine/include/strata/core/q4_opt.hpp`); pass `STRATA_Q4_OPT=0` to disable `q4_lite` fast paths on the same binary, or build a **separate clean `v0.2.42 @ 64056e7d7` checkout binary** for strict clean-upstream A/B comparisons.

---

## 2. Dual-Rig Production Profiles (`v0.2.43-agx`, `Q4_K_S` + `BF16` PLE)

| Production Node | Architecture & VRAM | Active Model & Quant | Static KV Pool (`--kv q4_0`) | Host PLE Policy | Key Hardware & Driver Notes |
| --- | --- | --- | --- | --- | --- |
| **`4× RTX 4090*`** | Ada `sm_89` (`96 GiB`, `72 MiB` L2/GPU) | `Qwen4-35B-A3B` `Q4_K_S` + `Pi-Agent-LoRA` (`0.5`) + Native `FP8` ViT | `24 × 262,144` (`6.3M` tok) + L2 Host-RAM Park (`park_per_device_ring`; spill configured, `from SSD = 0` on `150K` resume) | RAM-locked `BF16` PLE (`>= 64 GiB` min / `96 GiB+` rec, `2 MiB` THP) | Community-patched `BAR1-P2P` (`0xF`, `34.93 GB/s`) + `gpu_unlock`; `L2HotArena` (`120/120` shexp, `+0 MiB` VRAM); lazy LoRA (`delta_pairs=0`); `STRATA_Q8_PACKED=0`; `-DSTRATA_WINDOW_MAX_T=32`; stock `10,501 MHz` P2 clock |
| **`2× RTX 3090`** | Ampere `sm_86` (`48 GiB`, `6 MiB` L2/GPU) | `Qwen4-35B-A3B` `Q4_K_S` + `Pi-Agent-LoRA` (`0.5`) | `12 × 262,144` max-ctx (`160K` res. benchmarked) + L2 Host-RAM Park (`park_per_device_ring`; spill configured) | RAM-locked `BF16` PLE (`>= 64 GiB` min / `96 GiB+` rec) | Windows + WSL2 (`WDDM`), PSU-safe `285 W`/GPU V/F curve, WDDM async ckpt stream fix (`0` errors), lazy LoRA (`delta_pairs=0`), `STRATA_Q8_PACKED=0`, `STRATA_L2_HOT_ARENA=0`, stock `10,001 MHz` P2 clock, `VRAM Tj: N/A` in WSL2 |

Streamlined starter reference configs live at [`configs/qwen4-35b-a3b-q4ks-4x4090.json`](../../configs/qwen4-35b-a3b-q4ks-4x4090.json) and [`configs/qwen4-35b-a3b-q4ks-2x3090.json`](../../configs/qwen4-35b-a3b-q4ks-2x3090.json); the exact sanitized runtime configs benchmarked in `v0.2.43-agx` live under [`docs/results/2026-12-30/configs/`](../results/2026-12-30/configs/). Full hardware/stock-vs-modded details live in [HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md), flag lists in [OPERATOR-GUIDE.md](OPERATOR-GUIDE.md) and [SETTINGS.md](../SETTINGS.md) (`3,091` tracked entries), rejected levers in [NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md) (`42` numbered + `9` related), and planned Wave-2/3 renames in [NAMING-MIGRATION.md](NAMING-MIGRATION.md).

---

## 3. Build Toolchain, Memory & Pipeline Architecture

- **Device Ordering & Build Command:** Always export `CUDA_DEVICE_ORDER=PCI_BUS_ID` on multi-GPU hosts so CUDA indices match physical PCI slots and thermal sensors. Build production `q4_lite` binaries with:
  ```bash
  cmake -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="86;89" -DCMAKE_CXX_COMPILER=g++-13 \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_NATIVE_EXPERTS=ON \
    -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON \
    -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=32
  cmake --build build-q4lite -j
  ```
- **Multi-GPU Pipeline & Canonical CUDA Graphs:** `4×4090*` splits the 40-layer hybrid GDN+QSA MoE trunk across 4 pipeline stages (`--layer-split 10,21,32 --split-device 3,2,1`); `2×3090` starter config uses an asymmetric 2-stage split (`--layer-split 20 --split-device 1`, `--vram-reserve-mib 2500` on the display GPU), whereas archived `agx_2x3090_daily_prod.json` ran `--layer-split 21` with `STRATA_PF_P2P_PIECED_DMA_CE=1`. Inter-stage handoffs use BF16 (`STRATA_DEC_HANDOFF_BF16=1`), with BAR1-P2P direct DMA enabled only on patched multi-GPU Ada hosts (`STRATA_PF_P2P_DIRECT=0` and `STRATA_PF_P2P_PIECED_DMA_CE=0` on stock drivers).
- **3-Tier Prefix Cache & Async NVMe KV Offload:** Active slots hold static `--kv q4_0` KV pools (L1), park idle conversations asynchronously via `STRATA_PARK_ASYNC_PIPELINE=1` and per-device VRAM bounce rings (`park_per_device_ring`) into L2 host RAM (which served `100%` of the `150K` parked resume benchmark with `spilled=0, from SSD=0` on both arms), and offload cold checkpoints incrementally to L3 NVMe (`STRATA_NVME_PERSIST=1`, `STRATA_NVME_DELTA_V2=1`, `STRATA_NVME_REAPER=1`) under hard TBW and free-space governors when L2 capacity overflows.
- **Thermal & Memory Safety Ceilings:** Target GPU core `<= 75 °C`, `0` new Xids, `VmSwap < 512 MiB` (cold host swap under `512 MiB` is benign; active swap thrashing invalidates latency), and `>= 600 MiB` free VRAM headroom per GPU in production.

---

## 4. Verification Gates & Branch Discipline

Every change develops on a clean `feat/*`, `fix/*`, `perf/*`, `docs/*`, `chore/*`, or `release/*` branch against `main` (release tags use semantic `vX.Y.Z-agx` pointing only to merged `main` commits) and passes four verification layers before promotion:

1. **Zero CUDA Register Spills (`sm_86;sm_89`):**
   ```bash
   python3 tools/check_cuda_spills.py build-q4lite/libstrata_kernels.a build-q4lite/libstrata_core.a build-q4lite/libstrata_engine.a
   python3 -m unittest tools.test_check_cuda_spills
   ```
2. **Offline Docs, Registry, Hooks & Public-Boundary Gates:**
   ```bash
   python3 tools/check --only docs --strict
   python3 tools/settings_register.py --check
   python3 tools/agx/check_agx_hooks.py
   python3 tools/agx/check_public_boundary.py --mode repo --strict
   python3 tools/agx/local_ci_mirror.py --pre-push --linux-mirror --pr-title "[Engine] short summary"
   ```
3. **Idle-GPU Parity & 4-Tool NVIDIA `compute-sanitizer`:** Run `ctest --test-dir build-q4lite -R agx_` and targeted `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`) with `0` errors and exact reference parity (`0-ULP` FP / exact integer match).
4. **Live Paired A/B & 3-Tier Quality/Verbosity Gates:** Gate serving changes on clock-matched interleaved A/B runs (internal regression and `batch_mtp` parity `KL = 0.0`, `78/78` & `72/72` on `4×4090*`, `42/42` & `36/36` on `2×3090`; AGX no-LoRA vs. Upstream `v0.2.42` records `max_kl = 4.7095` / `1.4891` from opt-in BF16/IMMA speed flags), official `evalscope[bfcl,sandbox]` 12-benchmark dual-rig evaluations (`QUALITY-LIFT.md`, historical `Inspect9`/`Inspect10` retained in `inspect10_paired_summary.json`), and `0` Xids.

---

## 5. Audited Upstream Sync Protocol (`Niko1221/Strata`)

1. Inspect the pinned upstream base commit in [`tools/agx/upstream_base.json`](../../tools/agx/upstream_base.json) and fetch upstream commits:
   ```bash
   git fetch upstream
   git log "$(python3 -c 'import json; print(json.load(open("tools/agx/upstream_base.json"))["upstream_base_commit"])')..upstream/main" --oneline
   ```
2. Stage integration on a dedicated branch off `main`, verify hook budgets (`python3 tools/agx/check_agx_hooks.py`), zero-GGML source checks (`python3 tools/check_no_ggml.py --sources`), and clean-snapshot Linux CI (`tools/agx/local_ci_mirror.py --pre-push --linux-mirror`), then update `tools/agx/upstream_base.json` in the same PR.

---

## 6. Historical Note (`v0.2.29-agx`, `2026-12-14`)

Earlier `v0.2.29-agx` releases targeted `Qwen4-35B-A3B` (`IQ3_XXS`, `16×512K`) and `Qwen3.8-Flash-Next` (`125B IQ3_S`, `8×512K`, `-DSTRATA_GEOMETRY=flash_next`) using legacy `STRATA_QWEN4_*` environment switches. Those historical benchmark snapshots are preserved under `docs/results/2026-12-08/` through `docs/results/2026-12-22/` and summarized in the archival sections of [BENCHMARKS.md](BENCHMARKS.md), [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md), and [QUALITY-LIFT.md](QUALITY-LIFT.md); deprecated/removed early flags are no longer part of `v0.2.43-agx` production configs.

---

## 7. Upstream & Community Attribution

| Project | License | Role in Strata-AGX |
| --- | --- | --- |
| [Niko1221/Strata](https://github.com/Niko1221/Strata) | MIT | Upstream inference engine core, `q4_lite` / `flash_next` runtime, and CUDA kernel foundation |
| [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) | Apache-2.0 | Qwen4 prefill/decode optimization and QSA sparse indexer technique references |
| [RadixArk/Qwen4-35B-A3B-Dflash2](https://github.com/RadixArk/Qwen4-35B-A3B-Dflash2) | Apache-2.0 | Qwen4 speculative drafting and MoE serving technique references |
| [lxe/inference-optimization](https://github.com/lxe/inference-optimization) | CC0-1.0 | Public-domain LLM inference optimization technique corpus |
