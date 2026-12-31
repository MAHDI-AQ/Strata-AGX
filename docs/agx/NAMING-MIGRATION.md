# Flag & Kernel Naming Migration Plan (`v0.2.43-agx` → `v0.2.44+`)

> **Zero Breaking Changes in `v0.2.43-agx`:** The compiled C++/CUDA binary in `v0.2.43-agx` is **100% frozen** against all published benchmark receipts. **No existing `STRATA_*` environment flags, CLI switches, or config JSON keys are renamed or removed in `v0.2.43-agx`.** This document publishes the **Wave-1** transparent migration map across `terminal/data/settings-register.json` (`3,091` tracked register entries; `docs/SETTINGS.md` lists human-facing switches) so operators and contributors know which legacy flags will adopt industry-standard names in `v0.2.44+` under a strict **1-release dual-read backward-compatibility guarantee**.

---

## 1. Why We Are Standardizing Names (Waves 1–3)

During rapid multi-GPU kernel iteration, several internal names drifted away from what the compiled PTX/SASS actually executes on silicon — for example, a `2`-stage double-buffered SMEM pipeline named `TRIPLE_PIPE`, a `Q4_K`/`IQ4_XS` INT8 Tensor Core kernel named `E4M3_DM16` or `KSCALAR`, dual-arch `sm_86 + sm_89` flags carrying an `SM86_` prefix, or model/codename/version tags (`QWEN4_`, `VULCAN_`, `SH9_`, `_V2`/`_V3`/`_V4`, `_FAST`).

Following conventions used by `NVIDIA CUTLASS`, `FlashInfer`, `vLLM`, `SGLang`, and `llama.cpp`, Strata-AGX executes naming hygiene in **three zero-breakage waves**:

1. **Wave 1 (`v0.2.43-agx` — Docs Only, Zero Binary Diff):** Publish this complete migration table, clarify exact silicon behavior in documentation and PTX comments, and enforce public-boundary CI hygiene (`tools/agx/check_public_boundary.py --mode repo --strict`).
2. **Wave 2 (`v0.2.44-agx` — Internal Symbols & Filenames):** Rename internal C++/CUDA entry-point kernels, helper functions, and `.cu`/`.cuh` files to match actual silicon behavior (`0` config breakage, verified via PTX/SASS equivalence, `0` register spills, and `KL = 0.0` on both rigs).
3. **Wave 3 (`v0.2.44-agx` → `v0.2.45-agx` — 1-Release Dual-Read `STRATA_*` Aliases):** Introduce canonical `STRATA_<SUBSYSTEM>_<MECHANISM>` flags as the primary env readers while continuing to honor every legacy flag as a fallback for **at least one full release**, emitting a single `[strata-agx] deprecated env: STRATA_OLD -> use STRATA_NEW` notice on first use.

---

## 2. Deployed `STRATA_*` Flag Migration Map (`v0.2.44+`)

### 2A. Core Engine & CUDA Kernel Flags (Dual-Read in `v0.2.44-agx`)

| Legacy Deployed Flag (`v0.2.43-agx`) | Planned Canonical Flag (`v0.2.44+`) | Actual Silicon / Runtime Behavior | Compatibility Guarantee |
| --- | --- | --- | --- |
| `STRATA_MOE_W64_TRIPLE_PIPE` | `STRATA_MOE_W64_PIPE_OVERLAP` | Uses a **2-stage** SMEM double buffer (`sw[2]`) overlapping `IMMA` + split `cp.async` + INT32 ALU unpack (not a 3-stage SMEM buffer). | 1-release dual-read alias |
| `STRATA_PF_E4M3_DM16` | `STRATA_PF_MOE_FP16_OUT` | Delegates `100%` to `INT8` Tensor Core (`s8.s8`) MoE prefill with FP16 output staging (`0` FP8 `e4m3` MMA instructions). | 1-release dual-read alias |
| `STRATA_PF_DM16_MIN_T` | `STRATA_PF_MOE_FP16_OUT_MIN_T` | Minimum prompt token count `T` (default `256`) for opt-in FP16 Down MoE prefill output. | 1-release dual-read alias |
| `STRATA_SM86_W64_EXACT_4CTA` | `STRATA_MOE_W64_EXACT_4CTA` | Dual-arch (`__CUDA_ARCH__ >= 800`: runs on both `sm_86` and `sm_89`) 4-CTA/SM exact `W64_TC` MoE kernel. | 1-release dual-read alias |
| `STRATA_SM86_L2_EVICT_FIRST` | `STRATA_L2_EVICT_FIRST` | Dual-arch (`sm_80+`) `ld.global.nc` L2 evict-first policy + `cp.async.cg` `L2::128B` prefetch (never attaches `.L2::cache_hint` to `cp.async.cg`). | 1-release dual-read alias |
| `STRATA_MOE_RO_EVICT_FIRST` | `STRATA_L2_EVICT_FIRST` | Legacy secondary alias merged into the dual-arch `STRATA_L2_EVICT_FIRST` control. | 1-release dual-read alias |
| `STRATA_MOE_DEC_RO_EF` | `STRATA_MOE_DEC_L2_PREFETCH_128B` | Decode read-only `L2::128B` prefetch helper (emits `cp.async.cg.L2::128B`, not `.L2::evict_first`). | 1-release dual-read alias |
| `STRATA_SM86_L2_PERSIST_MIB` | `STRATA_L2_PERSIST_GUARD_MIB` | General `sm_80+` small-L2 persistence guard budget in MiB (clamped per device L2 capacity). | 1-release dual-read alias |
| `STRATA_SM86_GREEN_CTX` | `STRATA_CUDA_GREEN_CTX` | Architecture-neutral CUDA Green Context SM partition specification. | 1-release dual-read alias |
| `STRATA_SM86_PF_HANDOFF_WC` | `STRATA_PF_HANDOFF_WC` | Dual-arch double-buffered streaming prefill stage handoff (`1` = lossless FP32 transfer). | 1-release dual-read alias |
| `STRATA_SM86_ROUTER_BATCHED` | `STRATA_ROUTER_BATCHED_256X8` | Dual-arch batched `256×8` MoE router kernel (`0-ULP` FP logits / exact top-k match). | 1-release dual-read alias |
| `STRATA_SM86_TILE_SPEC` | `STRATA_AMPERE_TILE_SPEC` | Ampere `sm_86` MoE tile specialization gate. | 1-release dual-read alias |
| `STRATA_SM86_WDDM_LOCKFREE_DEC` | `STRATA_WDDM_LOCKFREE_DEC_HANDOFF` *(Keep `0`)* | Retired in production due to WDDM spin-wait wrap defect (see [NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md)). | Deprecated / default `0` |
| `STRATA_GDN_DELTALOG_FUSED_SM86` | `STRATA_GDN_DELTALOG_FUSED_REPLAY` | Dual-arch (`sm_86` + `sm_89`) fused GDN DeltaLog replay kernel. | 1-release dual-read alias |
| `STRATA_PF_KGRP128_OUT_SM89` | `STRATA_PF_KGRP128_OUT_FUSED` *(Keep `0`)* | Retired prefill `KGRP128` output fusion flag (`KL > 0`, see [NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md) #24). | Deprecated / default `0` |
| `STRATA_PF_W8I8_KGRP_FORCE_SM89` | `STRATA_PF_W8I8_KGRP_FORCE_ADA` | Force W8I8 `kgrp` path on Ada (`sm_89`) prefill dense projections. | 1-release dual-read alias |
| `STRATA_PF_MOE_KSCALAR_V3` | `STRATA_PF_MOE_I8TC_MODE` | Block-scaled `INT8` Tensor Core MoE prefill selector (not scalar arithmetic; mode `3` dispatches `v4`). | 1-release dual-read alias |
| `STRATA_PF_MOE_KSCALAR_V4` | `STRATA_PF_MOE_I8TC_MODE` | Legacy mode-`4` alias folded into `STRATA_PF_MOE_I8TC_MODE`. | 1-release dual-read alias |
| `STRATA_PF_MOE_KSCALAR_V3_BN128` | `STRATA_PF_MOE_I8TC_BN128` | `BN=128` block-scaled `INT8` Tensor Core MoE prefill tiling toggle. | 1-release dual-read alias |
| `STRATA_PF_MOE_KSCALAR_V3_BN128_DYN` | `STRATA_PF_MOE_I8TC_BN128_DYN` | Dynamic `BN=128` tile selection for block-scaled `INT8` Tensor Core MoE prefill. | 1-release dual-read alias |
| `STRATA_MOE_DEC_MLP_V2` | `STRATA_MOE_DEC_MLP_TILED` | `v2.0` ungated/`sm_86` path rejected (`>= 88%` SOL ceiling); narrowed `v2.1` is arch/batch-gated to `sm_89` `cap_groups >= 32` (see [NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md) #7). | 1-release dual-read alias |
| `STRATA_PF_HC_UPMIX_V2` | `STRATA_PF_HC_UPMIX_COALESCED` | Coalesced Hyper-Connections (`HC=4`) upmix prefill kernel (`hc_upmix_v2_agx.cu`). | 1-release dual-read alias |
| `STRATA_EXPERT_V2` | `STRATA_EXPERT_PACK_LAYOUT` | Marlin/repacked expert weight layout selector (`marlin_runtime_agx.cpp`). | 1-release dual-read alias |
| `STRATA_PF_QSA_Q4_V3` | `STRATA_PF_QSA_Q4_TC_MODE` | Transposed gated `QSA` `Q4_0` Tensor Core prompt attention mode selector. | 1-release dual-read alias |
| `STRATA_PF_QSA_Q4_V4` | `STRATA_PF_QSA_Q4_TC_MODE` | Mode-`4` variant folded into `STRATA_PF_QSA_Q4_TC_MODE`. | 1-release dual-read alias |
| `STRATA_QSA_INDEXER_TC_ZEROSHADOW` | `STRATA_QSA_INDEXER_TC_INPLACE` | In-place `idx_pooled` sparse indexer (zero shadow-key VRAM, retains small aux scratch). | 1-release dual-read alias |
| `STRATA_QSA_ZS_PF_TILED` | `STRATA_QSA_INPLACE_PF_TILED` | `QM=32` tiled in-place INT8/FP16 prefill block scorer for QSA sparse attention. | 1-release dual-read alias |
| `STRATA_QSA_ZS_PF_FUSED_TOPK` | `STRATA_QSA_INPLACE_PF_FUSED_TOPK` *(Keep `0`)* | Retired fused top-K prefill path (see [NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md) #27). | Deprecated / default `0` |
| `STRATA_QSA_ZS_PF_U16` | `STRATA_QSA_INPLACE_PF_U16` | `uint16_t` index-buffer packing for in-place QSA sparse prefill. | 1-release dual-read alias |
| `STRATA_QSA_ZS_PF_U16_LDMATRIX` | `STRATA_QSA_INPLACE_PF_U16_LDMATRIX` | `ldmatrix`-accelerated `uint16_t` in-place QSA sparse prefill scorer. | 1-release dual-read alias |
| `STRATA_QSA_ZS_PF_U16_V2` | `STRATA_QSA_INPLACE_PF_U16_TILED` | Tiled `uint16_t` variant of in-place QSA sparse prefill scorer. | 1-release dual-read alias |
| `STRATA_QSA_ZS_DECODE_MQ4` | `STRATA_QSA_INPLACE_DECODE_MQ4` | Multi-query (`4`-query) in-place QSA sparse decode scorer. | 1-release dual-read alias |
| `STRATA_VULCAN_DMA_CE` | `STRATA_VISION_DMA_CE` | Asynchronous Copy Engine (`CE`) DMA transfer router for vision pipelines. | 1-release dual-read alias |
| `STRATA_VULCAN_DMA_CE_MIN_KIB` | `STRATA_VISION_DMA_CE_MIN_KIB` | Minimum transfer size in KiB before routing to async Copy Engine (`16..4096`, default `64`). | 1-release dual-read alias |
| `STRATA_VULCAN_L2_PERSIST` | `STRATA_L2_PERSIST_SPLIT` | Scoped split-window L2 persistence policy (`GA102 <= 2.8 MiB`, `AD102 48–54 MiB`). | 1-release dual-read alias |
| `STRATA_VULCAN_L2_PERSIST_MIB` | `STRATA_L2_PERSIST_SPLIT_MIB` | Scoped split-window L2 persistence budget in MiB (`0` = arch auto ceiling). | 1-release dual-read alias |
| `STRATA_VULCAN_TRIPLE_PIPE` | `STRATA_MOE_SHORT_MMA_OVLP_MODE` | Short-MMA pipeline overlap selector (`1` = 2-stage 4-CTA, `2` = 3-stage 3-CTA). | 1-release dual-read alias |
| `STRATA_BGENI_BINARY_IPC` | `STRATA_VISION_IPC_BINARY` | Binary `int32` little-endian framing for multimodal vision token IPC (fail-closed fallback). | 1-release dual-read alias |
| `STRATA_AGX_RULING4` | `STRATA_AGX_ARCH_DEFAULTS_FILTER` | Opt-in GPU-architecture default-switch filter keeping upstream default tests invariant when unset. | 1-release dual-read alias |
| `STRATA_MOE_SH9_W32` | `STRATA_SHARED_EXPERT_Q8TC_W32` | Exact `Q8_0` INT8 Tensor Core fused shared-expert decode (`T <= 32`, `BN=16`). | 1-release dual-read alias |
| `STRATA_SH9_ADA_ALL` | `STRATA_SHARED_EXPERT_ADA_ALL` | 9th-route fused shared-expert decode across eligible `IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` layers. | 1-release dual-read alias |
| `STRATA_SH9_MAX_N` | `STRATA_SHARED_EXPERT_MAX_N` | Maximum verify window width (`1..16`, default `0`) for 9th-route fused shared-expert decode. | 1-release dual-read alias |
| `STRATA_PLE_POSTOPS_FAST` | `STRATA_PLE_POSTOPS_COALESCED_24CTA` | `24`-CTA coalesced PLE postops kernel (`sm_89+`; regresses `sm_86`). | 1-release dual-read alias |
| `STRATA_BADMIT_COLD_MAX_DELTA` | `STRATA_BATCH_ADMIT_MAX_DELTA` | Cold-cohort admission max uncached token delta bound. | 1-release dual-read alias |

### 2B. Model-Scoped (`STRATA_QWEN4_*`), Upstream-Inherited (`RTX30`), Version-Suffixed (`_V2`/`_V3`), and Informal (`_FAST`/`TURBO`/`OPT`) Flags

| Legacy Deployed Flag (`v0.2.43-agx`) | Planned Canonical Flag (`v0.2.44+`) | Actual Silicon / Runtime Behavior | Compatibility Guarantee |
| --- | --- | --- | --- |
| `STRATA_QWEN4_DEC_HANDOFF_BF16` | `STRATA_DEC_HANDOFF_BF16` | BF16 cross-stage decode activation handoff (model-agnostic). | Already dual-read |
| `STRATA_QWEN4_GRAPH_COALESCE` | `STRATA_GRAPH_COALESCE` | Coalesced CUDA Graph replay across multi-stage decode launches. | Already dual-read |
| `STRATA_QWEN4_BADMIT_CONC_PREFILL` | `STRATA_BADMIT_CONC_PREFILL` | Concurrent cold-prefill batch admission gate. | Already dual-read |
| `STRATA_QWEN4_BADMIT_COLD_CAP` | `STRATA_BADMIT_COLD_CAP` | Maximum concurrent cold slots admitted per cohort. | Already dual-read |
| `STRATA_QWEN4_BADMIT_COLD_MAX_DELTA` | `STRATA_BATCH_ADMIT_MAX_DELTA` | Cold-cohort max uncached token delta (triple-read with `STRATA_BADMIT_COLD_MAX_DELTA`). | Already dual-read |
| `STRATA_QWEN4_PP4_GROUP_BALANCE` | `STRATA_PP4_GROUP_BALANCE` | 4-stage pipeline batch-group balancing across slots. | Already dual-read |
| `STRATA_QWEN4_PLE_POSTOPS_FAST` | `STRATA_PLE_POSTOPS_COALESCED_24CTA` | Legacy model-scoped alias for `24`-CTA coalesced PLE postops (`sm_89+`). | Already dual-read |
| `STRATA_QWEN4_PF_IQ_INT8_2CTA` | `STRATA_PF_MOE_IQ_INT8_2CTA` | Ada `sm_89` 2-CTA/SM INT8 Tensor Core IQ prefill MoE kernel. | 1-release dual-read alias |
| `STRATA_GDN_FLASHQLA_V2` | `STRATA_GDN_CHUNK_TC_PINGPONG` | Warp-specialized `64×128` ping-pong Tensor Core chunkwise GDN prefill (`1`=FP16-split, `2`=BF16-split). | 1-release dual-read alias |
| `STRATA_KV_TURBOQUANT` | `STRATA_KV_RHT256_QUANT_MODE` | Opt-in RHT-256 rotated KV compression selector (`0`=off, `1`=TQ4_prod, `2`=TQ4_mse, `3`=TQ35). | 1-release dual-read alias |
| `STRATA_LORA_FAST_BF16` | `STRATA_LORA_BF16_FUSED` | Fused BF16 LoRA runtime path (**default `=1`** in `env.cpp`; set `=0` for baseline LoRA path). | 1-release dual-read alias |
| `STRATA_NVME_DELTA_V2` | `STRATA_NVME_DELTA_INCREMENTAL` | Incremental NVMe delta KV checkpoint persistence. | 1-release dual-read alias |
| `STRATA_NVME_DELTA_V3` | `STRATA_NVME_DELTA_PIPELINED` | Pipelined async NVMe delta KV checkpoint persistence. | 1-release dual-read alias |
| `STRATA_SEGPOOL_V2` | `STRATA_SEGPOOL_PINNED_RING` | Pinned host bounce ring for non-P2P conversation segment transfers. | 1-release dual-read alias |
| `STRATA_SEGPOOL_V2_MIB` | `STRATA_SEGPOOL_PINNED_RING_MIB` | Per-ring MiB budget for the pinned host segment bounce ring. | 1-release dual-read alias |
| `STRATA_FAST_PROMPT_PREP` | `STRATA_PROMPT_PREP_COALESCED` | Coalesced Python serving prompt preparation & tokenization path (deployed in both `Q4_K_S` configs). | 1-release dual-read alias |
| `STRATA_RESIDENT_PLAN_FAST` | `STRATA_RESIDENT_PLAN_CACHED` | Cached resident expert/KV placement planner (deployed in both `Q4_K_S` configs). | 1-release dual-read alias |
| `STRATA_MTP_FAST_PROB_SAMPLE` | `STRATA_MTP_PROB_SAMPLE_FUSED` | Fused MTP draft probability sampling path (`mtp_merged_pass_agx.cpp`). | 1-release dual-read alias |
| `STRATA_MTP_FAST_STAGE` | `STRATA_MTP_STAGE_MERGED` | Merged MTP staging path (`mtp_merged_pass.hpp`). | 1-release dual-read alias |
| `STRATA_FAST_MARKED_TOK` | `STRATA_MARKED_TOK_ACCEL` | Bit-identical `PromptEncoder.encode_marked` regex GIL-shield + preforked chunk accelerator. | 1-release dual-read alias |
| `STRATA_FAST_MARKED_TOK_CACHE_MAX` | `STRATA_MARKED_TOK_ACCEL_CACHE_MAX` | Segment LRU entry cap (default `4096`, active only when `STRATA_FAST_MARKED_TOK=1`). | 1-release dual-read alias |
| `STRATA_FAST_MARKED_TOK_CACHE_MIB` | `STRATA_MARKED_TOK_ACCEL_CACHE_MIB` | Segment LRU memory cap in MiB (default `64`, active only when `STRATA_FAST_MARKED_TOK=1`). | 1-release dual-read alias |
| `STRATA_FAST_MARKED_TOK_SPLIT_CHARS` | `STRATA_MARKED_TOK_ACCEL_SPLIT_CHARS` | Minimum cold plain-segment length before parallel newline-barrier chunking. | 1-release dual-read alias |
| `STRATA_FAST_MARKED_TOK_WORKERS` | `STRATA_MARKED_TOK_ACCEL_WORKERS` | Preforked worker count for `PromptEncoder.encode_marked` offload. | 1-release dual-read alias |
| `STRATA_SSE_FAST_BATCH` | `STRATA_SSE_COALESCED_BATCH` | Pre-compiled SSE framing and micro-batched burst socket writes. | 1-release dual-read alias |
| `STRATA_CHBL_VISION_FAST_TIER` | `STRATA_CHBL_VISION_PREFILL_TIER` | CHBL steering of cold multimodal vision requests toward the fastest prefill tier. | 1-release dual-read alias |
| `STRATA_DEC_ASYNC_BARRIER_OPT` | `STRATA_DEC_DEFERRED_GRAPH_COLLAPSE` | Grouped `dcommit_bm_` decode kernels and deferred-graph step barrier collapse. | 1-release dual-read alias |
| `STRATA_VIT_FP8_FAST_ACCUM` | `STRATA_VIT_FP8_CUBLASLT_FAST_ACCUM` | Maps directly to cuBLASLt `CUBLASLT_MATMUL_DESC_FAST_ACCUM` for `STRATA_VIT_FP8_TC=1` (**default `=1`** when ViT FP8 is active; `0` = full FP32 accumulation). | 1-release dual-read alias |
| `STRATA_QSA_ATTN_FAST` | `STRATA_QSA_DECODE_ATTN_TILED` | Opt-in tiled QSA decode attention path in `qsa_decode_attn_agx.cu`. | 1-release dual-read alias |
| `STRATA_KV_HOST_FAST_INIT` | `STRATA_KV_HOST_LAZY_ZERO_INIT` | Opt-in lazy zero-initialization for host-side KV conversation slabs. | 1-release dual-read alias |
| `STRATA_Q4_OPT`, `STRATA_RTX30_Q4`, `STRATA_RTX30_Q4_PF_DENSE_MODE` | *(Upstream `Niko1221/Strata` flags — retained unchanged)* | Upstream-defined `q4_lite` (`STRATA_Q4_OPT` default-ON on CUDA `q4_lite` builds) and Ampere `sm_86` INT8 prefill switches; never renamed unilaterally by the sidecar. | Upstream-owned |

---

## 3. Planned Internal Kernel & Helper Clarifications (Wave 2 — Zero Config Impact)

In `v0.2.44+`, internal non-ABI symbols will also be brought into 1:1 silicon truthfulness without altering generated PTX/SASS math:

- **L2 Prefetch Helpers (`*_ef` → `*_l2_128b`):** Helpers such as `sm86_cp_async_cg_16_ef`, `dq_cp16_ef`, and `planar_cp_async_16_ef` emit `cp.async.cg.shared.global.L2::128B` (prefetch) rather than `.L2::evict_first` after stripping `.L2::cache_hint` for `sm_8x` safety; Wave 2 drops dead `policy` arguments and renames them to `cp_async_cg_16_l2_128b*`.
- **Dual-Arch Symbols (`sm86_*` / `ad102_*` / `*_sm89` → arch-neutral):** Files and kernels compiled for `__CUDA_ARCH__ >= 800` (both `sm_86` and `sm_89`) drop misleading single-arch suffixes (`l2_evict_policy.cuh`, `l2_persist_policy.{hpp,cpp}`, `ple_postops_24cta_kernel`).
- **Codename Removal (`vulcan*` → domain primitives):** Remaining internal `vulcan_*` filenames and symbols map directly to their functional primitives (`mtp_sparse24`, `qsa_coarse_s4`, `vit_fp8_tc`, `sfu_base2_ldc`, `dma_ce_router`, `vision_tex_prep`).
- **Test Layout Hygiene:** Unit test `.cu` files currently co-located inside `engine/src/agx/cuda/` (`39` `*_test.cu` files) move under `engine/src/agx/tests/cuda/`.

---

## 4. Operator Migration Checklist (When Upgrading to `v0.2.44+`)

1. **On `v0.2.43-agx`:** Change nothing. All existing configs and `recipes/community/` profiles continue to run unchanged.
2. **On `v0.2.44-agx`:** Existing configs continue working via dual-read fallback. Inspect startup stderr for any `[strata-agx] deprecated env: ...` line and update your JSON/systemd environment block to the canonical name in Section 2.
3. **Verification:** Run `python3 tools/agx/sync_settings_register.py --check-only` and `python3 tools/settings_register.py --check` to confirm `terminal/data/settings-register.json` (`3,091` tracked register entries) and `docs/SETTINGS.md` (human-facing switches) stay synchronized.
