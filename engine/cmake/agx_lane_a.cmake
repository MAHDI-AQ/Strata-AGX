# engine/cmake/agx_lane_a.cmake - Strata-AGX Lane A (Prefill / GDN / MoE / FP8) sidecar wiring.
#
# Phase 6 integration note:
#   Include this file from engine/cmake/agx_extensions.cmake under `if(STRATA_AGX_EXT_ENABLED)`
#   and exclude Lane A's 5 CUDA sidecar files from the generic `strata_kernels` glob so they
#   link into their owning archives (`strata_pf_own` and `strata_prefill`) with zero duplicates:
#     - strata_pf_own:  moe_prefill_dm16_agx.cu, moe_prefill_i8_2cta_agx.cu
#     - strata_prefill: gemm_fp8_e4m3_agx.cu, gdn_kgrp128_agx.cu, hc_wide_fused_agx.cu,
#                       src/agx/core/prefill_agx.cpp

if(STRATA_AGX_EXT_ENABLED)
  # ---- 1. MoE Prefill Sidecars -> strata_pf_own (sm_89+ E4M3_ASYNC DM16 + sm_80+ IQ3/KSCALAR I8TC) ----
  if(TARGET strata_pf_own AND STRATA_ENABLE_CUDA AND NOT DEFINED _STRATA_AGX_LANE_A_PF_OWN_WIRED)
    set(_STRATA_AGX_LANE_A_PF_OWN_WIRED ON)
    target_sources(strata_pf_own PRIVATE
      src/agx/cuda/moe_prefill_dm16_agx.cu
      src/agx/cuda/moe_prefill_i8_2cta_agx.cu
    )
  endif()

  # ---- 2. Dense GEMM / GDN / HC / Staged Prefill Sidecars -> strata_prefill ----
  if(TARGET strata_prefill AND NOT DEFINED _STRATA_AGX_LANE_A_PREFILL_WIRED)
    set(_STRATA_AGX_LANE_A_PREFILL_WIRED ON)
    target_sources(strata_prefill PRIVATE
      src/agx/core/prefill_agx.cpp
    )
    if(STRATA_ENABLE_CUDA)
      target_sources(strata_prefill PRIVATE
        src/agx/cuda/gemm_fp8_e4m3_agx.cu
        src/agx/cuda/gdn_kgrp128_agx.cu
        src/agx/cuda/hc_wide_fused_agx.cu
        src/agx/cuda/handoff_bf16_agx.cu
      )
      if(TARGET CUDA::cublasLt)
        target_link_libraries(strata_prefill PUBLIC CUDA::cublasLt)
        target_compile_definitions(strata_prefill PRIVATE STRATA_AGX_HAVE_CUBLASLT=1)
      endif()
    endif()
  endif()

  # ---- 3. Lane A Unit & CUDA2 Parity Tests ----
  if(STRATA_BUILD_TESTS)
    # Pure CPU host test: boot-order-invariant W8/W16 budget & W8_SAFE guards
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/gemm_boot_invariance_test.cpp")
      add_executable(gemm_boot_invariance_test tests/core/gemm_boot_invariance_test.cpp)
      target_include_directories(gemm_boot_invariance_test PRIVATE include)
      add_test(NAME gemm_boot_invariance_test COMMAND gemm_boot_invariance_test)
      set_tests_properties(gemm_boot_invariance_test PROPERTIES TIMEOUT 60)
    endif()

    if(STRATA_ENABLE_CUDA)
      # GDN K_GRP=128 + BF16OUT + T<256 clamp + FP16 outlier clamp parity
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/gdn_kgrp128_bf16out_parity.cu")
        add_executable(gdn_kgrp128_bf16out_parity tests/cuda/gdn_kgrp128_bf16out_parity.cu)
        target_link_libraries(gdn_kgrp128_bf16out_parity PRIVATE strata_prefill strata_kernels CUDA::cudart)
        add_test(NAME gdn_kgrp128_bf16out_parity COMMAND gdn_kgrp128_bf16out_parity)
        set_tests_properties(gdn_kgrp128_bf16out_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      endif()

      # K-scalar / E4M3_ASYNC DM16 / IQ3_I8TC-v4 MoE prefill parity (CUDA2)
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/prefill_kscalar_fp8_moe_parity.cu")
        add_executable(prefill_kscalar_fp8_moe_parity tests/cuda/prefill_kscalar_fp8_moe_parity.cu)
        target_link_libraries(prefill_kscalar_fp8_moe_parity PRIVATE strata_pf_own strata_quant CUDA::cudart)
        add_test(NAME prefill_kscalar_fp8_moe_parity COMMAND prefill_kscalar_fp8_moe_parity)
        set_tests_properties(prefill_kscalar_fp8_moe_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
      endif()

      # Decoupled vec128 HC write + combine parity
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/prefill_fuse_vec128_parity.cu")
        add_executable(prefill_fuse_vec128_parity tests/cuda/prefill_fuse_vec128_parity.cu)
        target_link_libraries(prefill_fuse_vec128_parity PRIVATE strata_prefill CUDA::cudart)
        add_test(NAME prefill_fuse_vec128_parity COMMAND prefill_fuse_vec128_parity)
        set_tests_properties(prefill_fuse_vec128_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      endif()

      # FUSED_SCALE_EPILOGUE + combine + HC down parity
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/prefill_combine_w8i8_hcdown_parity.cu")
        add_executable(prefill_combine_w8i8_hcdown_parity tests/cuda/prefill_combine_w8i8_hcdown_parity.cu)
        target_include_directories(prefill_combine_w8i8_hcdown_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
        target_link_libraries(prefill_combine_w8i8_hcdown_parity PRIVATE strata_prefill CUDA::cudart)
        if(TARGET CUDA::cublasLt)
          target_link_libraries(prefill_combine_w8i8_hcdown_parity PRIVATE CUDA::cublasLt)
        endif()
        add_test(NAME prefill_combine_w8i8_hcdown_parity COMMAND prefill_combine_w8i8_hcdown_parity)
        set_tests_properties(prefill_combine_w8i8_hcdown_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      endif()

      # GDN Tier-0 parity & decay test
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gdn/gdn_tier0_parity_and_decay_test.cu")
        add_executable(gdn_tier0_parity_and_decay_test tests/gdn/gdn_tier0_parity_and_decay_test.cu)
        target_link_libraries(gdn_tier0_parity_and_decay_test PRIVATE strata_prefill strata_kernels CUDA::cudart)
        add_test(NAME gdn_tier0_parity_and_decay_test COMMAND gdn_tier0_parity_and_decay_test)
        set_tests_properties(gdn_tier0_parity_and_decay_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      endif()

      # MoE tie-break & denorm combine test
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/moe/moe_tie_and_denorm_combine_test.cu")
        add_executable(moe_tie_and_denorm_combine_test tests/moe/moe_tie_and_denorm_combine_test.cu)
        target_link_libraries(moe_tie_and_denorm_combine_test PRIVATE strata_prefill strata_pf_own strata_kernels CUDA::cudart)
        add_test(NAME moe_tie_and_denorm_combine_test COMMAND moe_tie_and_denorm_combine_test)
        set_tests_properties(moe_tie_and_denorm_combine_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      endif()

      # Dense FP8 E4M3 & W8I8 parity tests (copied under engine/tests/cuda/)
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/gemm_fp8_parity_agx.cu" AND TARGET CUDA::cublasLt)
        add_executable(gemm_fp8_parity_agx tests/cuda/gemm_fp8_parity_agx.cu)
        target_link_libraries(gemm_fp8_parity_agx PRIVATE strata_prefill CUDA::cublasLt CUDA::cudart)
        add_test(NAME gemm_fp8_parity_agx COMMAND gemm_fp8_parity_agx)
        set_tests_properties(gemm_fp8_parity_agx PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      endif()

      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/gemm_w8i8_parity_agx.cu")
        add_executable(gemm_w8i8_parity_agx tests/cuda/gemm_w8i8_parity_agx.cu)
        target_link_libraries(gemm_w8i8_parity_agx PRIVATE strata_prefill CUDA::cudart)
        if(TARGET CUDA::cublasLt)
          target_link_libraries(gemm_w8i8_parity_agx PRIVATE CUDA::cublasLt)
        endif()
        add_test(NAME gemm_w8i8_parity_agx COMMAND gemm_w8i8_parity_agx)
        set_tests_properties(gemm_w8i8_parity_agx PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      endif()
    endif()
  endif()
endif()
