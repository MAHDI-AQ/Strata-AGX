# cmake/agx_arch_perf_tests.cmake - Optional unit & GPU parity tests for prefill GDN/P2P,
# unified L2 policy arbiter, ViT FP8 K_GRP=128 block-scaled QMMA, and vision graph pipeline.

if(DEFINED _STRATA_AGX_ARCH_PERF_TESTS_DONE)
  return()
endif()
set(_STRATA_AGX_ARCH_PERF_TESTS_DONE ON)

if(STRATA_BUILD_TESTS AND STRATA_AGX_EXT_ACTIVE)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_gdn_tc_fp16_cross_test.cpp")
    add_executable(agx_gdn_tc_fp16_cross_test
      src/agx/tests/agx_gdn_tc_fp16_cross_test.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_gdn_tc_fp16_cross_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_gdn_tc_fp16_cross_test PRIVATE cxx_std_20)
    target_link_libraries(agx_gdn_tc_fp16_cross_test PRIVATE Threads::Threads)
    add_test(NAME agx_gdn_tc_fp16_cross_test COMMAND agx_gdn_tc_fp16_cross_test)
    set_tests_properties(agx_gdn_tc_fp16_cross_test PROPERTIES TIMEOUT 120)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_gdn_tc_fp16_cross_gpu_test.cu")
    add_executable(agx_gdn_tc_fp16_cross_gpu_test
      src/agx/tests/agx_gdn_tc_fp16_cross_gpu_test.cu
    )
    target_include_directories(agx_gdn_tc_fp16_cross_gpu_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${_strata_gpu_include_directories}
    )
    target_link_libraries(agx_gdn_tc_fp16_cross_gpu_test PRIVATE
      strata_kernels strata_core ${_strata_gpu_runtime_target} Threads::Threads
    )
    add_test(NAME agx_gdn_tc_fp16_cross_gpu_test COMMAND agx_gdn_tc_fp16_cross_gpu_test)
    set_tests_properties(agx_gdn_tc_fp16_cross_gpu_test PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_l2_policy_arbiter_test.cpp")
    add_executable(agx_l2_policy_arbiter_test
      src/agx/tests/agx_l2_policy_arbiter_test.cpp
      src/agx/core/l2_policy_arbiter_agx.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_l2_policy_arbiter_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${_strata_gpu_include_directories}
    )
    target_compile_features(agx_l2_policy_arbiter_test PRIVATE cxx_std_20)
    target_link_libraries(agx_l2_policy_arbiter_test PRIVATE
      strata_core ${_strata_gpu_runtime_target} Threads::Threads
    )
    add_test(NAME agx_l2_policy_arbiter_test COMMAND agx_l2_policy_arbiter_test)
    set_tests_properties(agx_l2_policy_arbiter_test PROPERTIES TIMEOUT 120)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_pf_p2p_pieced_dma_ce_test.cpp")
    add_executable(agx_pf_p2p_pieced_dma_ce_test
      src/agx/tests/agx_pf_p2p_pieced_dma_ce_test.cpp
      src/agx/core/pf_p2p_pieced_dma_ce_agx.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_pf_p2p_pieced_dma_ce_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${_strata_gpu_include_directories}
    )
    target_compile_features(agx_pf_p2p_pieced_dma_ce_test PRIVATE cxx_std_20)
    target_link_libraries(agx_pf_p2p_pieced_dma_ce_test PRIVATE
      strata_core ${_strata_gpu_runtime_target} Threads::Threads
    )
    add_test(NAME agx_pf_p2p_pieced_dma_ce_test COMMAND agx_pf_p2p_pieced_dma_ce_test)
    set_tests_properties(agx_pf_p2p_pieced_dma_ce_test PROPERTIES TIMEOUT 120)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_vit_fp8_kgrp128_test.cpp")
    add_executable(agx_vit_fp8_kgrp128_test
      src/agx/tests/agx_vit_fp8_kgrp128_test.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_vit_fp8_kgrp128_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_vit_fp8_kgrp128_test PRIVATE cxx_std_20)
    target_link_libraries(agx_vit_fp8_kgrp128_test PRIVATE Threads::Threads)
    add_test(NAME agx_vit_fp8_kgrp128_test COMMAND agx_vit_fp8_kgrp128_test)
    set_tests_properties(agx_vit_fp8_kgrp128_test PROPERTIES TIMEOUT 120)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_vit_fp8_kgrp128_gpu_test.cu")
    add_executable(agx_vit_fp8_kgrp128_gpu_test
      src/agx/tests/agx_vit_fp8_kgrp128_gpu_test.cu
      src/agx/cuda/vit_fp8_kgrp128_vit.cu
      src/agx/cuda/vulcan_sparsity_vit_fp8_vit.cu
    )
    target_compile_definitions(agx_vit_fp8_kgrp128_gpu_test PRIVATE STRATA_AGX_VIT_FP8_KGRP128=1)
    target_include_directories(agx_vit_fp8_kgrp128_gpu_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${_strata_gpu_include_directories}
    )
    target_link_libraries(agx_vit_fp8_kgrp128_gpu_test PRIVATE
      strata_core ${_strata_gpu_runtime_target} CUDA::cublas CUDA::cublasLt Threads::Threads
    )
    add_test(NAME agx_vit_fp8_kgrp128_gpu_test COMMAND agx_vit_fp8_kgrp128_gpu_test)
    set_tests_properties(agx_vit_fp8_kgrp128_gpu_test PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_vision_graph_pipeline_test.cpp")
    add_executable(agx_vision_graph_pipeline_test
      src/agx/tests/agx_vision_graph_pipeline_test.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_vision_graph_pipeline_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_vision_graph_pipeline_test PRIVATE cxx_std_20)
    target_link_libraries(agx_vision_graph_pipeline_test PRIVATE Threads::Threads ${_strata_gpu_runtime_target})
    add_test(NAME agx_vision_graph_pipeline_test COMMAND agx_vision_graph_pipeline_test)
    set_tests_properties(agx_vision_graph_pipeline_test PROPERTIES TIMEOUT 120)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_vit_int8_imma_sm86_test.cpp")
    add_executable(agx_vit_int8_imma_sm86_test
      src/agx/tests/agx_vit_int8_imma_sm86_test.cpp
    )
    target_include_directories(agx_vit_int8_imma_sm86_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_vit_int8_imma_sm86_test PRIVATE cxx_std_20)
    target_link_libraries(agx_vit_int8_imma_sm86_test PRIVATE Threads::Threads)
    add_test(NAME agx_vit_int8_imma_sm86_test COMMAND agx_vit_int8_imma_sm86_test)
    set_tests_properties(agx_vit_int8_imma_sm86_test PROPERTIES TIMEOUT 120)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_vit_fa2_fp8_gpu_test.cu")
    add_executable(agx_vit_fa2_fp8_gpu_test
      src/agx/tests/agx_vit_fa2_fp8_gpu_test.cu
      src/agx/cuda/vit_fa2_hd72_agx.cu
      src/agx/cuda/vit_int8_imma_sm86_vit.cu
    )
    target_compile_definitions(agx_vit_fa2_fp8_gpu_test PRIVATE
      STRATA_AGX_VIT_FA2_HD72=1
      STRATA_AGX_VIT_INT8_IMMA_SM86=1
    )
    target_include_directories(agx_vit_fa2_fp8_gpu_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${_strata_gpu_include_directories}
    )
    target_link_libraries(agx_vit_fa2_fp8_gpu_test PRIVATE
      strata_core ${_strata_gpu_runtime_target} CUDA::cublas Threads::Threads
    )
    add_test(NAME agx_vit_fa2_fp8_gpu_test COMMAND agx_vit_fa2_fp8_gpu_test)
    set_tests_properties(agx_vit_fa2_fp8_gpu_test PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_device_profile_test.cpp")
    add_executable(agx_device_profile_test
      src/agx/tests/agx_device_profile_test.cpp
    )
    target_include_directories(agx_device_profile_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_device_profile_test PRIVATE cxx_std_17)
    target_link_libraries(agx_device_profile_test PRIVATE
      strata_core ${_strata_gpu_runtime_target} Threads::Threads
    )
    add_test(NAME agx_device_profile_test COMMAND agx_device_profile_test)
    set_tests_properties(agx_device_profile_test PROPERTIES TIMEOUT 120)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_s52_prefill_cpu_test.cpp")
    add_executable(agx_s52_prefill_cpu_test
      src/agx/tests/agx_s52_prefill_cpu_test.cpp
      src/agx/core/prefill_chunk_plan_agx.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_s52_prefill_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_s52_prefill_cpu_test PRIVATE cxx_std_20)
    target_link_libraries(agx_s52_prefill_cpu_test PRIVATE Threads::Threads)
    add_test(NAME agx_s52_prefill_cpu_test COMMAND agx_s52_prefill_cpu_test)
    set_tests_properties(agx_s52_prefill_cpu_test PROPERTIES TIMEOUT 120)
  endif()
endif()
