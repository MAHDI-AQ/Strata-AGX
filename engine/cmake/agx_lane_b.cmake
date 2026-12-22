# engine/cmake/agx_lane_b.cmake - Lane B sidecar TUs & test manifest for Strata-AGX (Phase 3 / q4_lite only).
#
# Phase 6 integration: include from engine/cmake/agx_extensions.cmake under `if(STRATA_AGX_EXT_ENABLED)`.
# All Lane B sidecars compile as standalone -rdc=false TUs strictly under STRATA_AGX_EXT=1 (flash_next gets
# 0-byte / 0-symbol diff). Deduplicates safely if agx_extensions.cmake globs src/agx/cuda/*.cu.

if(NOT STRATA_AGX_EXT_ENABLED)
  return()
endif()

set(STRATA_AGX_LANE_B_CORE_SOURCES
  src/agx/core/verify_agx.cpp
  src/agx/core/layer_agx.cpp
  src/agx/core/native_head_ple_agx.cpp
)

set(STRATA_AGX_LANE_B_CUDA_SOURCES
  src/agx/cuda/qsa_select_agx.cu
  src/agx/cuda/qsa_prompt_attn_agx.cu
  src/agx/cuda/qsa_decode_attn_agx.cu
  src/agx/cuda/verify_kernels_agx.cu
  src/agx/cuda/batch_meta_kernels_agx.cu
  src/agx/cuda/moe_w64_tc_agx.cu
  src/agx/cuda/lora_static_agx.cu
  src/agx/cuda/sampler_zero_dram_agx.cu
  src/agx/cuda/iq_dense_agx.cu
)

if(TARGET strata_engine AND NOT DEFINED _STRATA_AGX_LANE_B_CORE_WIRED)
  set(_STRATA_AGX_LANE_B_CORE_WIRED ON)
  get_target_property(_eng_srcs strata_engine SOURCES)
  foreach(_src ${STRATA_AGX_LANE_B_CORE_SOURCES})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
      if(NOT _eng_srcs OR NOT "${_src}" IN_LIST _eng_srcs)
        target_sources(strata_engine PRIVATE "${_src}")
      endif()
    endif()
  endforeach()
endif()

if(TARGET strata_kernels AND STRATA_ENABLE_CUDA AND NOT DEFINED _STRATA_AGX_LANE_B_CUDA_WIRED)
  set(_STRATA_AGX_LANE_B_CUDA_WIRED ON)
  get_target_property(_kern_srcs strata_kernels SOURCES)
  foreach(_src ${STRATA_AGX_LANE_B_CUDA_SOURCES})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
      if(NOT _kern_srcs OR NOT "${_src}" IN_LIST _kern_srcs)
        target_sources(strata_kernels PRIVATE "${_src}")
      endif()
    endif()
  endforeach()
endif()

# Lane B copied/adapted unit & parity tests (wired during Phase 6/7 CUDA 12.4 verification).
set(STRATA_AGX_LANE_B_CPU_TESTS
  src/core/boot_weight_crc_cpu_test.cpp
  tests/core/batch_rows_test.cpp
  tests/core/lora_zero_tax_cpu_test.cpp
  tests/core/ple_vram_cache_cpu_test.cpp
  tests/core/qsa_frontier_zero_test.cpp
  tests/core/split_head_dist_topk_parity.cpp
  tests/core/split_head_host_parity_test.cpp
  tests/cuda/dense_i8_tc_test.cpp
  tests/cuda/lora_single_pass_cuda_test.cpp
  tests/cuda/q4_decode_moe_fused_test.cpp
  tests/ple/ple_hugepage_pool_test.cpp
  tests/ple/ple_odirect_page_straddle_and_eos_test.cpp
)

set(STRATA_AGX_LANE_B_CUDA_TESTS
  src/core/boot_weight_crc_test.cu
  tests/cuda/ampere_sm86_ports_test.cu
  tests/cuda/decode_kscalar_moe_parity.cu
  tests/cuda/decode_vec128_occ16_parity.cu
  tests/cuda/decode_xray_kernels_parity.cu
  tests/cuda/gdn_pingpong_parity.cu
  tests/cuda/handoff_bf16_parity.cu
  tests/cuda/lora_zero_tax_parity.cu
  tests/cuda/ple_vram_cache_parity.cu
  tests/cuda/qwen4_ckpt_async_pa_fast_parity.cu
  tests/cuda/r4_qsa_sh9_sm86_parity.cu
  tests/cuda/r4_t16_handoff_parity.cu
  tests/cuda/r5_dec_hc_ple_sh9_parity.cu
  tests/cuda/r5_zero_dram_top64_parity.cu
  tests/cuda/r7_dec_kv_ple_parity.cu
  tests/moe/moe_tie_and_denorm_combine_test.cu
  tests/qsa/qsa_idx_fp8_parity.cu
  tests/qsa/qsa_idx_fp8_snapshot_helper.cpp
  tests/qsa/qsa_tier0_oracle_and_split_test.cu
  tests/quant/quant_adversarial_and_cublaslt_align_test.cu
  tests/sampler/sampler_batch_invariance_and_adversarial_test.cu
  tests/test_qsa_sm89_attention_audit.cu
  tests/test_zero_dram_gumbel_sampler_adversarial.cu
)
