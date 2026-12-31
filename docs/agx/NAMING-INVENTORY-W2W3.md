# Strata-AGX Naming Cleanup Inventory (Waves 2-3)

This document catalogs the codebase naming audit across `engine/` and `terminal/`, the Wave 2 internal symbol/file/comment renames, the Wave 3 zero-breakage 1-release dual-read `STRATA_*` environment aliases, and the planned CUDA test relocation inventory.

All renames follow the 5-slot ML-systems naming grammar (`<domain>_<op>_<quant>_<tile_or_schedule>[_<arch>]_kernel` and `STRATA_<SUBSYSTEM>_<MECHANISM>_<PROPERTY>`) with **zero behavioral or mathematical changes** and **zero hard breakage** for deployed environment variables.

## 1. Audit Summary (Baseline `0c68f9dc7`)

| Category | Audited Scope | Findings | Wave 2-3 Action |
|---|---|---:|---|
| Opaque codename files & symbols (`vulcan*`) | `engine/` + `terminal/` | 30 files, 2,240 hits | **Executed (Wave 2):** 30 `vulcan*` files (+2 test files) renamed to functional domain names; 0 residual non-alias `vulcan` identifiers |
| Misleading pipeline depth (`triple_pipe`) | `moe_w64_tc_sm86_agx.cu`, `short_mma_overlap_gemv.cuh`, `env_prefill.hpp` | 102 hits across 12 files | **Executed (Wave 2+3):** 4 W64 kernels renamed to `*_2stage_ovlp_4cta_kernel`; comments/banners corrected to 2-stage SMEM (`sw[2]`) + MMA/DMA/ALU overlap; dual-read alias `STRATA_MOE_W64_PIPE_OVERLAP` |
| L2 cache-hint misnomers (`*_ef` on `cp.async`) | `l2_cache_hints.cuh` (`sm86_l2_evict.cuh`), `dense_q6k_exact_agx.cu`, `split_head_planar_q6k_agx.cu`, `split_head_bm64_agx.cu`, `moe_prefill_kscalar_v3_agx.cu` | 414 hits across 42 files | **Executed (Wave 2):** Added arch-neutral `l2_cache_hints.cuh` with truthful `cp_async_cg_16_l2_128b*` (no `.L2::cache_hint` on `cp.async`), dropped dead `dq_l2_w_pol` / `planar_l2_evict_first_policy`, renamed `dq_cp16_ef` -> `dense_cp_async_cg_16_z` & `planar_cp_async_16_ef` -> `planar_cp_async_cg_16` |
| Dual-arch `sm86_*` / `_sm89` / `ad102_*` | `engine/include/strata/agx/`, `engine/src/agx/cuda/` | 13 AGX files + 2 PLE kernels | **Executed (Wave 2+3):** Renamed `ple_postops_{24cta,slot_batch_24cta}_sm89_kernel` -> arch-neutral `*_kernel`; added arch-neutral canonical headers (`l2_cache_hints.cuh`, `l2_policy.hpp`, `l2_persist_policy.hpp`, `nvme_delta_store.hpp`, `prefill_stage_schedule.hpp`) with compatibility forwarding shims; dual-read aliases for all 8 `STRATA_SM86_*` flags |
| FP8 vs INT8 misnomer (`dm16` / `E4M3_DM16`) | `moe_prefill_dm16_agx.cu`, `moe_prefill_types.hpp`, `env.cpp` | 5 files | **Executed (Wave 2+3):** Fixed comments to truthfully document INT8 TC (`s8.s8`) with FP16 output; added `try_moe_prefill_fp16_out_native` alias; dual-read aliases `STRATA_PF_MOE_FP16_OUT` & `STRATA_PF_MOE_FP16_OUT_MIN_T` |
| Internal ticket / lab phrasing in comments | Touched `engine/` & `terminal/serve/agx/` files | 133 hits across 48 files | **Executed (Wave 2):** Scrubbed internal ticket tags, campaign phrasing, and internal trap numbers from all touched files (`0` leaks in `0c68f9dc7..HEAD`) |
| Deployed `STRATA_*` env flags (Wave 3 aliases) | `env.cpp`, `env_prefill.hpp`, `moe_kqp_marlin_env.hpp`, `vision_tex_dma.py`, `badmit.py` | 35 canonical flags (39 alias pairs) | **Executed (Wave 3):** Centralized `engine/include/strata/agx/env_alias.hpp` (canonical-first precedence + 1-shot stderr deprecation notice) verified by `agx_env_alias_test.cpp` (39/39 pairs) and `test_agx_vision_tex_dma.py` |
| Un-grouped CUDA tests in `engine/src/agx/cuda/` | `engine/src/agx/cuda/*test*.cu` | 39 files | **Cataloged below (§4):** Deferred to dedicated CMake test-layout PR to preserve zero CMake churn during active engine promotion |

## 2. Wave 2 File & Internal Symbol Renames

### 2.1 Renamed Files (32 Total)

| Legacy Path | Canonical Path |
|---|---|
| `engine/src/agx/tests/agx_gdn_ws08_state_bf16_test.cpp` | `engine/src/agx/tests/agx_gdn_state_bf16_test.cpp` |
| `tools/agx/test_agx_wave3_harnesses.py` | `tools/agx/test_agx_eval_harnesses.py` |
| `engine/cmake/agx_vulcan_sparsity.cmake` | `engine/cmake/agx_sparse_fp8_tc.cmake` |
| `engine/cmake/agx_vulcan_sfu_ldc.cmake` | `engine/cmake/agx_sfu_ldc_l2.cmake` |
| `engine/cmake/agx_vulcan_vision_dma.cmake` | `engine/cmake/agx_vision_tex_dma.cmake` |
| `engine/include/strata/agx/vulcan_sparsity_mtp24.hpp` | `engine/include/strata/agx/mtp_sparse24.hpp` |
| `engine/include/strata/agx/vulcan_sparsity_qsa_s4.hpp` | `engine/include/strata/agx/qsa_coarse_s4.hpp` |
| `engine/include/strata/agx/vulcan_sparsity_vit_fp8.hpp` | `engine/include/strata/agx/vit_fp8_tc.hpp` |
| `engine/include/strata/agx/vulcan_sfu_ldc_const_lut.cuh` | `engine/include/strata/agx/const_ldc_lut.cuh` |
| `engine/include/strata/agx/vulcan_sfu_ldc_l2_policy.hpp` | `engine/include/strata/agx/split_l2_policy.hpp` |
| `engine/include/strata/agx/vulcan_sfu_ldc_math.cuh` | `engine/include/strata/agx/sfu_base2_math.cuh` |
| `engine/include/strata/agx/vulcan_sfu_ldc_triple_pipe.cuh` | `engine/include/strata/agx/short_mma_overlap_gemv.cuh` |
| `engine/include/strata/agx/vulcan_vision_tex_dma_ce.hpp` | `engine/include/strata/agx/dma_ce_router.hpp` |
| `engine/include/strata/agx/vulcan_vision_tex_dma_prep.hpp` | `engine/include/strata/agx/vision_tex_prep.hpp` |
| `engine/include/strata/agx/vulcan_vision_tex_dma_vit_hook.hpp` | `engine/include/strata/agx/vision_tex_vit_hook.hpp` |
| `engine/src/agx/core/vulcan_sparsity_mtp24_agx.cpp` | `engine/src/agx/core/mtp_sparse24_agx.cpp` |
| `engine/src/agx/core/vulcan_sfu_ldc_l2_policy_agx.cpp` | `engine/src/agx/core/split_l2_policy_agx.cpp` |
| `engine/src/agx/core/vulcan_vision_tex_dma_ce_agx.cpp` | `engine/src/agx/core/dma_ce_router_agx.cpp` |
| `engine/src/agx/cuda/vulcan_sparsity_mtp24_agx.cu` | `engine/src/agx/cuda/mtp_sparse24_agx.cu` |
| `engine/src/agx/cuda/vulcan_sparsity_qsa_s4_agx.cu` | `engine/src/agx/cuda/qsa_coarse_s4_agx.cu` |
| `engine/src/agx/cuda/vulcan_sparsity_vit_fp8_vit.cu` | `engine/src/agx/cuda/vit_fp8_tc_vit.cu` |
| `engine/src/agx/cuda/vulcan_sfu_ldc_agx.cu` | `engine/src/agx/cuda/sfu_base2_ldc_agx.cu` |
| `engine/src/agx/cuda/vulcan_vision_tex_dma_agx.cu` | `engine/src/agx/cuda/vision_tex_dma_agx.cu` |
| `engine/src/agx/cuda/vulcan_vision_tex_dma_vit.cu` | `engine/src/agx/cuda/vision_tex_prep_vit.cu` |
| `engine/src/agx/tests/agx_vulcan_sparsity_test.cpp` | `engine/src/agx/tests/agx_sparse_fp8_tc_test.cpp` |
| `engine/src/agx/tests/agx_vulcan_sparsity_gpu_test.cu` | `engine/src/agx/tests/agx_sparse_fp8_tc_gpu_test.cu` |
| `engine/src/agx/tests/agx_vulcan_sfu_ldc_test.cpp` | `engine/src/agx/tests/agx_sfu_ldc_l2_test.cpp` |
| `engine/src/agx/tests/agx_vulcan_sfu_ldc_gpu_test.cu` | `engine/src/agx/tests/agx_sfu_ldc_l2_gpu_test.cu` |
| `engine/src/agx/tests/agx_vulcan_vision_tex_dma_cpu_test.cpp` | `engine/src/agx/tests/agx_vision_tex_dma_cpu_test.cpp` |
| `engine/src/agx/tests/agx_vulcan_vision_tex_dma_test.cu` | `engine/src/agx/tests/agx_vision_tex_dma_gpu_test.cu` |
| `terminal/serve/agx/vulcan_vision_tex.py` | `terminal/serve/agx/vision_tex_dma.py` |
| `terminal/serve/test_agx_vulcan_vision_tex.py` | `terminal/serve/test_agx_vision_tex_dma.py` |

### 2.2 Canonical Arch-Neutral Headers & Compatibility Shims

| Canonical Header | Compatibility Forwarding Header | Notes |
|---|---|---|
| `engine/include/strata/agx/l2_cache_hints.cuh` | `engine/include/strata/agx/sm86_l2_evict.cuh` | Canonical `cp_async_cg_16_l2_128b*` + inline `sm86_*` aliases for zero upstream edits |
| `engine/include/strata/agx/l2_policy.hpp` | `engine/include/strata/agx/sm86_l2_policy.hpp` | Dual-arch `sm_86`/`sm_89` small-L2 policy |
| `engine/include/strata/agx/l2_persist_policy.hpp` | `engine/include/strata/agx/ad102_l2_persist.hpp` | Generic `sm_80+` `cudaDeviceProp` persistence |
| `engine/include/strata/agx/nvme_delta_store.hpp` | `engine/include/strata/agx/nvme_delta_v2.hpp` | Houses both V2 and V3 NVMe delta store protocols |
| `engine/include/strata/agx/prefill_stage_schedule.hpp` | `engine/include/strata/agx/prefill_s28_agx.hpp` | Dense & GDN prefill fusion declarations |

### 2.3 Key CUDA Kernel & Device Helper Renames (Zero Math / Instruction Change)

| File | Legacy Symbol | Canonical Symbol |
|---|---|---|
| `moe_w64_tc_sm86_agx.cu` | `moe_w64_gu_exact_iq4xs_triple_pipe_4cta_agx_kernel` | `moe_gemm_gu_iq4xs_w64_2stage_ovlp_4cta_kernel` |
| `moe_w64_tc_sm86_agx.cu` | `moe_w64_down_exact_iq4xs_triple_pipe_4cta_agx_kernel` | `moe_gemm_down_iq4xs_w64_2stage_ovlp_4cta_kernel` |
| `moe_w64_tc_sm86_agx.cu` | `moe_w64_gu_exact_q4k_triple_pipe_4cta_agx_kernel` | `moe_gemm_gu_q4k_w64_2stage_ovlp_4cta_kernel` |
| `moe_w64_tc_sm86_agx.cu` | `moe_w64_down_exact_q4k_triple_pipe_4cta_agx_kernel` | `moe_gemm_down_q4k_w64_2stage_ovlp_4cta_kernel` |
| `moe_w64_tc_sm86_agx.cu` | `sm86_iq4xs_mma_sb_triple_pipe`, `eval_4sb_triple_pipe` | `w64_iq4xs_mma_sb_2stage_ovlp`, `eval_4sb_2stage_ovlp` |
| `moe_w64_tc_sm86_agx.cu` | `sm86_cpasync_q4k_*_ef*` (4 helpers) | `w64_cpasync_q4k_*_l2_128b*` |
| `dense_q6k_exact_agx.cu` | `dq_cp16_ef` (and dead `dq_l2_w_pol`) | `dense_cp_async_cg_16_z` |
| `dense_q6k_exact_agx.cu` | `dense_q6k_exact_k2048_nospill_kernel` | `dense_mmvq_q6k_k2048_0ulp_kernel` |
| `split_head_planar_q6k_agx.cu` | `planar_cp_async_16_ef` (and dead `planar_l2_evict_first_policy`) | `planar_cp_async_cg_16` |
| `verify_kernels_agx.cu` | `ple_postops_24cta_sm89_kernel` | `ple_postops_24cta_kernel` |
| `ple_postops_fast_agx.cu` | `ple_postops_slot_batch_24cta_sm89_kernel` | `ple_postops_slot_batch_24cta_kernel` |
| `moe_prefill_dm16_agx.cu` | `try_moe_prefill_dm16_native` | `try_moe_prefill_fp16_out_native` (legacy wrapper retained) |

## 3. Wave 3 Deployed `STRATA_*` Env Flags (1-Release Dual-Read Aliases)

Centralized in `engine/include/strata/agx/env_alias.hpp`. Canonical names take strict precedence when set and non-empty (including `"0"`/`"false"`/`"off"`). Legacy aliases remain active for one full release and emit a one-shot `[strata-agx] deprecated env: <LEGACY> -> use <CANONICAL>` notice on first fallback use.

| # | Canonical `STRATA_*` Flag | 1-Release Legacy Alias(es) | Registry Location |
|---:|---|---|---|
| 1 | `STRATA_MOE_W64_PIPE_OVERLAP` | `STRATA_MOE_W64_TRIPLE_PIPE` | `env_prefill.hpp` |
| 2 | `STRATA_PF_MOE_FP16_OUT` | `STRATA_PF_E4M3_DM16` | `env.cpp` |
| 3 | `STRATA_PF_MOE_FP16_OUT_MIN_T` | `STRATA_PF_DM16_MIN_T` | `env_prefill.hpp` |
| 4 | `STRATA_MOE_W64_EXACT_4CTA` | `STRATA_SM86_W64_EXACT_4CTA` | `env_prefill.hpp` |
| 5 | `STRATA_L2_EVICT_FIRST` | `STRATA_SM86_L2_EVICT_FIRST`, `STRATA_MOE_RO_EVICT_FIRST` | `env_prefill.hpp` |
| 6 | `STRATA_L2_PERSIST_GUARD_MIB` | `STRATA_SM86_L2_PERSIST_MIB` | `env_prefill.hpp`, `moe_kqp_marlin_env.hpp` |
| 7 | `STRATA_CUDA_GREEN_CTX` | `STRATA_SM86_GREEN_CTX` | `env_prefill.hpp` |
| 8 | `STRATA_PF_HANDOFF_WC` | `STRATA_SM86_PF_HANDOFF_WC` | `env_prefill.hpp` |
| 9 | `STRATA_ROUTER_BATCHED_256X8` | `STRATA_SM86_ROUTER_BATCHED` | `env_prefill.hpp` |
| 10 | `STRATA_AMPERE_TILE_SPEC` | `STRATA_SM86_TILE_SPEC` | `env_prefill.hpp` |
| 11 | `STRATA_WDDM_LOCKFREE_DEC_HANDOFF` | `STRATA_SM86_WDDM_LOCKFREE_DEC` | `env_prefill.hpp` |
| 12 | `STRATA_MOE_SHORT_MMA_OVLP_MODE` | `STRATA_VULCAN_TRIPLE_PIPE` | `env.cpp` |
| 13 | `STRATA_L2_PERSIST_SPLIT` | `STRATA_VULCAN_L2_PERSIST` | `env.cpp`, `moe_kqp_marlin_env.hpp` |
| 14 | `STRATA_L2_PERSIST_SPLIT_MIB` | `STRATA_VULCAN_L2_PERSIST_MIB` | `env.cpp` |
| 15 | `STRATA_VISION_DMA_CE` | `STRATA_VULCAN_DMA_CE` | `env.cpp`, `vision_tex_dma.py` |
| 16 | `STRATA_VISION_DMA_CE_MIN_KIB` | `STRATA_VULCAN_DMA_CE_MIN_KIB` | `env.cpp`, `vision_tex_dma.py` |
| 17 | `STRATA_PF_MOE_I8TC_MODE` | `STRATA_PF_MOE_KSCALAR_V3`, `STRATA_PF_MOE_KSCALAR_V4` | `moe_kqp_marlin_env.hpp` |
| 18 | `STRATA_PF_MOE_I8TC_BN128` | `STRATA_PF_MOE_KSCALAR_V3_BN128` | `moe_kqp_marlin_env.hpp` |
| 19 | `STRATA_PF_QSA_Q4_TC_MODE` | `STRATA_PF_QSA_Q4_V3` | `env_prefill.hpp` |
| 20 | `STRATA_QSA_INDEXER_TC_INPLACE` | `STRATA_QSA_INDEXER_TC_ZEROSHADOW` | `env.cpp` |
| 21 | `STRATA_QSA_INPLACE_PF_TILED` | `STRATA_QSA_ZS_PF_TILED` | `env.cpp` |
| 22 | `STRATA_QSA_INPLACE_PF_FUSED_TOPK` | `STRATA_QSA_ZS_PF_FUSED_TOPK` | `env_prefill.hpp` |
| 23 | `STRATA_QSA_INPLACE_PF_U16` | `STRATA_QSA_ZS_PF_U16` | `env_prefill.hpp` |
| 24 | `STRATA_VISION_IPC_BINARY` | `STRATA_BGENI_BINARY_IPC` | `env.cpp`, `badmit.py` |
| 25 | `STRATA_AGX_ARCH_DEFAULTS_FILTER` | `STRATA_AGX_RULING4` | `env.cpp` |
| 26 | `STRATA_SHARED_EXPERT_Q8TC_W32` | `STRATA_MOE_SH9_W32` | `moe_kqp_marlin_env.hpp` |
| 27 | `STRATA_SHARED_EXPERT_MAX_N` | `STRATA_SH9_MAX_N` | `moe_kqp_marlin_env.hpp` |
| 28 | `STRATA_SHARED_EXPERT_ADA_ALL` | `STRATA_SH9_ADA_ALL` | `moe_kqp_marlin_env.hpp` |
| 29 | `STRATA_PLE_POSTOPS_COALESCED_24CTA` | `STRATA_PLE_POSTOPS_FAST`, `STRATA_QWEN4_PLE_POSTOPS_FAST` | `env.cpp` |
| 30 | `STRATA_DEC_HANDOFF_BF16` | `STRATA_QWEN4_DEC_HANDOFF_BF16` | `env.cpp` |
| 31 | `STRATA_GRAPH_COALESCE` | `STRATA_QWEN4_GRAPH_COALESCE` | `env.cpp` |
| 32 | `STRATA_BADMIT_CONC_PREFILL` | `STRATA_QWEN4_BADMIT_CONC_PREFILL` | `env.cpp` |
| 33 | `STRATA_BADMIT_COLD_CAP` | `STRATA_QWEN4_BADMIT_COLD_CAP` | `env.cpp` |
| 34 | `STRATA_BATCH_ADMIT_MAX_DELTA` | `STRATA_BADMIT_COLD_MAX_DELTA`, `STRATA_QWEN4_BADMIT_COLD_MAX_DELTA` | `env.cpp` |
| 35 | `STRATA_PP4_GROUP_BALANCE` | `STRATA_QWEN4_PP4_GROUP_BALANCE` | `env.cpp` |

## 4. Un-Grouped CUDA Test Relocation Inventory (`engine/src/agx/cuda/` -> `engine/src/agx/tests/cuda/`)

The following **39** CUDA test sources currently live alongside production kernels in `engine/src/agx/cuda/`. They are explicitly inventoried for relocation into `engine/src/agx/tests/cuda/` in a dedicated CMake-only follow-up PR so zero CMake path churn collides with active GPU release builds:

- `agx_bar1_p2p_sem_cuda_test.cu`
- `agx_bf16_hmma_wide_test.cu`
- `agx_contig_snapshot_clone_cuda_test.cu`
- `agx_cow_radix_cuda_test.cu`
- `agx_cuda_parity_test.cu`
- `agx_decode_epilogue_cuda_test.cu`
- `agx_decode_w32_parity_test.cu`
- `agx_fused_w8a8_cat3_gpu_test.cu`
- `agx_gdn_30layer_exact_test.cu`
- `agx_gdn_inproj_cat2_gpu_test.cu`
- `agx_gdn_track_a4_cuda_test.cu`
- `agx_gdn_transposed_zbarrier_gpu_test.cu`
- `agx_hc_bf16tc_wide_gpu_test.cu`
- `agx_hc_wide_commit_gpu_test.cu`
- `agx_indirect_knapsack_gpu_test.cu`
- `agx_iso_tree_cascade_gpu_test.cu`
- `agx_kscalar_v3_test.cu`
- `agx_l2_hot_0ulp_test.cu`
- `agx_marlin_tc_cuda_test.cu`
- `agx_moe_ksv3_bn128_v2_gpu_test.cu`
- `agx_p2p_epilogue_0ulp_test.cu`
- `agx_packed_conveyor_64gc_gpu_test.cu`
- `agx_pf_hc_bn128_sync_test.cu`
- `agx_piped_cascade_gpu_test.cu`
- `agx_ple_history_rewind_0ulp_test.cu`
- `agx_ple_postops_0ulp_test.cu`
- `agx_prefill_graph_cuda_test.cu`
- `agx_prefill_reorder_i8_gpu_test.cu`
- `agx_qsa_dec_gate_epilogue_test.cu`
- `agx_qsa_gdn_decode_vec_gpu_test.cu`
- `agx_qsa_gdn_hc_gpu_test.cu`
- `agx_qsa_indexer_tc_zs_gpu_test.cu`
- `agx_sm86_ampere_gpu_test.cu`
- `agx_split_head_bm64_gpu_test.cu`
- `agx_split_head_planar_q6k_gpu_test.cu`
- `agx_split_head_tp_0ulp_gpu_test.cu`
- `agx_token_tree_cuda_test.cu`
- `agx_tp4_head_p2p_0ulp_test.cu`
- `agx_ws_moe_l2arena_test.cu`
