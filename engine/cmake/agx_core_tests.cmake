# cmake/agx_core_tests.cmake - Unit & Multi-GPU FP32 KL Gate tests for Strata-AGX core sidecar.
if(STRATA_BUILD_TESTS AND STRATA_AGX_EXT_ACTIVE)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_core_unit_test.cpp")
    add_executable(agx_core_unit_test src/agx/tests/agx_core_unit_test.cpp src/agx/program/generate_park_agx.cpp)
    target_include_directories(agx_core_unit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_core_unit_test PRIVATE strata_engine strata_prefill ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME agx_core_unit_test COMMAND agx_core_unit_test)
    set_tests_properties(agx_core_unit_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_vision_zero_downscale_test.cpp")
    set(_vis_own "${CMAKE_CURRENT_SOURCE_DIR}/../terminal/tools/vision/own")
    if(EXISTS "${_vis_own}/image_prep.cpp")
      add_executable(agx_vision_zero_downscale_test
        src/agx/tests/agx_vision_zero_downscale_test.cpp
        ${_vis_own}/image_prep.cpp
        ${_vis_own}/image_resize.cpp
      )
      target_include_directories(agx_vision_zero_downscale_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${_vis_own}
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
      )
      target_compile_features(agx_vision_zero_downscale_test PRIVATE cxx_std_17)
      add_test(NAME agx_vision_zero_downscale_test COMMAND agx_vision_zero_downscale_test)
      set_tests_properties(agx_vision_zero_downscale_test PROPERTIES TIMEOUT 120)
    endif()
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_vision_patch_delta_test.cpp")
    set(_vis_own "${CMAKE_CURRENT_SOURCE_DIR}/../terminal/tools/vision/own")
    if(EXISTS "${_vis_own}/image_prep.cpp")
      add_executable(agx_vision_patch_delta_test
        src/agx/tests/agx_vision_patch_delta_test.cpp
        ${_vis_own}/image_prep.cpp
        ${_vis_own}/image_resize.cpp
      )
      target_include_directories(agx_vision_patch_delta_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${_vis_own}
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
      )
      target_compile_features(agx_vision_patch_delta_test PRIVATE cxx_std_17)
      add_test(NAME agx_vision_patch_delta_test COMMAND agx_vision_patch_delta_test)
      set_tests_properties(agx_vision_patch_delta_test PROPERTIES TIMEOUT 120)
    endif()
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_vit_fa2_hd72_test.cpp")
    add_executable(agx_vit_fa2_hd72_test src/agx/tests/agx_vit_fa2_hd72_test.cpp)
    target_include_directories(agx_vit_fa2_hd72_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_vit_fa2_hd72_test PRIVATE cxx_std_17)
    add_test(NAME agx_vit_fa2_hd72_test COMMAND agx_vit_fa2_hd72_test)
    set_tests_properties(agx_vit_fa2_hd72_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_p2p_torture_test.cpp")
    add_executable(agx_p2p_torture_test src/agx/tests/agx_p2p_torture_test.cpp)
    target_include_directories(agx_p2p_torture_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_p2p_torture_test PRIVATE strata_core ${_strata_gpu_runtime_target} Threads::Threads)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_gdn_track_a4_cpu_test.cpp")
    add_executable(agx_gdn_track_a4_cpu_test src/agx/tests/agx_gdn_track_a4_cpu_test.cpp)
    target_include_directories(agx_gdn_track_a4_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_gdn_track_a4_cpu_test PRIVATE strata_engine ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME agx_gdn_track_a4_cpu_test COMMAND agx_gdn_track_a4_cpu_test)
    set_tests_properties(agx_gdn_track_a4_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_shm_token_ring_test.cpp")
    add_executable(agx_shm_token_ring_test
      src/agx/tests/agx_shm_token_ring_test.cpp
      src/agx/core/shm_token_ring_agx.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_shm_token_ring_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_shm_token_ring_test PRIVATE cxx_std_20)
    target_link_libraries(agx_shm_token_ring_test PRIVATE Threads::Threads $<$<PLATFORM_ID:Linux>:rt>)
    add_test(NAME agx_shm_token_ring_test COMMAND agx_shm_token_ring_test)
    set_tests_properties(agx_shm_token_ring_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_nvme_lz4_test.cpp")
    add_executable(agx_nvme_lz4_test
      src/agx/tests/agx_nvme_lz4_test.cpp
      src/agx/core/conv_cache_agx.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_nvme_lz4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_nvme_lz4_test PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(agx_nvme_lz4_test PRIVATE -O3 -Wall -Wextra -Werror)
      if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        target_compile_options(agx_nvme_lz4_test PRIVATE -mavx2 -msse4.2)
      endif()
    endif()
    target_link_libraries(agx_nvme_lz4_test PRIVATE Threads::Threads)
    add_test(NAME agx_nvme_lz4_test COMMAND agx_nvme_lz4_test)
    set_tests_properties(agx_nvme_lz4_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_3tier_cache_ple_pool_test.cpp")
    add_executable(agx_3tier_cache_ple_pool_test
      src/agx/tests/agx_3tier_cache_ple_pool_test.cpp
      src/agx/core/conv_cache_agx.cpp
      src/agx/env.cpp
      src/core/conversation_file.cpp
    )
    target_include_directories(agx_3tier_cache_ple_pool_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_3tier_cache_ple_pool_test PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(agx_3tier_cache_ple_pool_test PRIVATE -O3 -Wall -Wextra -Werror)
      if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        target_compile_options(agx_3tier_cache_ple_pool_test PRIVATE -mavx2 -msse4.2)
      endif()
    endif()
    target_link_libraries(agx_3tier_cache_ple_pool_test PRIVATE Threads::Threads)
    add_test(NAME agx_3tier_cache_ple_pool_test COMMAND agx_3tier_cache_ple_pool_test)
    set_tests_properties(agx_3tier_cache_ple_pool_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_x570_asymmetric_hop_test.cpp")
    add_executable(agx_x570_asymmetric_hop_test
      src/agx/tests/agx_x570_asymmetric_hop_test.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_x570_asymmetric_hop_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(agx_x570_asymmetric_hop_test PRIVATE STRATA_P2P_SAFE_NO_GPU=1)
    target_compile_features(agx_x570_asymmetric_hop_test PRIVATE cxx_std_17)
    target_link_libraries(agx_x570_asymmetric_hop_test PRIVATE Threads::Threads)
    add_test(NAME agx_x570_asymmetric_hop_test COMMAND agx_x570_asymmetric_hop_test)
    set_tests_properties(agx_x570_asymmetric_hop_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_vram_integrity_unit_test.cpp")
    add_executable(agx_vram_integrity_unit_test src/agx/tests/agx_vram_integrity_unit_test.cpp)
    target_include_directories(agx_vram_integrity_unit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_vram_integrity_unit_test PRIVATE strata_engine ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME agx_vram_integrity_unit_test COMMAND agx_vram_integrity_unit_test)
    set_tests_properties(agx_vram_integrity_unit_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_prefill_graph_capture_test.cpp")
    add_executable(agx_prefill_graph_capture_test
      src/agx/tests/agx_prefill_graph_capture_test.cpp
      src/agx/core/prefill_graph_capture_agx.cpp
      src/agx/cuda/prefill_graph_desc_agx.cu)
    target_include_directories(agx_prefill_graph_capture_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${_strata_gpu_include_directories})
    target_link_libraries(agx_prefill_graph_capture_test PRIVATE
      ${_strata_gpu_runtime_target}
      Threads::Threads)
    target_compile_features(agx_prefill_graph_capture_test PRIVATE cxx_std_17)
    add_test(NAME agx_prefill_graph_capture_test COMMAND agx_prefill_graph_capture_test)
    set_tests_properties(agx_prefill_graph_capture_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_gdn_cow_fork_test.cpp")
    add_executable(agx_gdn_cow_fork_test
      src/agx/tests/agx_gdn_cow_fork_test.cpp
      src/agx/core/gdn_cow_fork_agx.cpp
      src/agx/core/radix_cow_kv_pool_agx.cpp
      src/agx/core/shared_kv_agx.cpp
      src/agx/core/hybrid_cow_coordinator_agx.cpp
      src/agx/env.cpp)
    target_compile_definitions(agx_gdn_cow_fork_test PRIVATE
      STRATA_GDN_COW_CPU_STANDALONE=1
      STRATA_RADIX_COW_CPU_STANDALONE=1)
    target_include_directories(agx_gdn_cow_fork_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(agx_gdn_cow_fork_test PRIVATE Threads::Threads)
    add_test(NAME agx_gdn_cow_fork_test COMMAND agx_gdn_cow_fork_test)
    set_tests_properties(agx_gdn_cow_fork_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_radix_cow_kv_test.cpp")
    add_executable(agx_radix_cow_kv_test
      src/agx/tests/agx_radix_cow_kv_test.cpp
      src/agx/core/radix_cow_kv_pool_agx.cpp
      src/agx/core/shared_kv_agx.cpp
      src/agx/core/kv_lookahead_prefetch_agx.cpp
      src/agx/env.cpp
    )
    target_compile_definitions(agx_radix_cow_kv_test PRIVATE STRATA_RADIX_COW_CPU_STANDALONE=1)
    target_include_directories(agx_radix_cow_kv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_radix_cow_kv_test PRIVATE ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME agx_radix_cow_kv_test COMMAND agx_radix_cow_kv_test)
    set_tests_properties(agx_radix_cow_kv_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_cow_radix_cuda_test.cu"
     AND TARGET strata_engine AND TARGET strata_kernels AND TARGET strata_core)
    add_executable(agx_cow_radix_cuda_test src/agx/cuda/agx_cow_radix_cuda_test.cu)
    target_include_directories(agx_cow_radix_cuda_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml
      ${_strata_gpu_include_directories})
    target_link_libraries(agx_cow_radix_cuda_test PRIVATE
      strata_engine strata_kernels strata_core ${_strata_gpu_runtime_target} Threads::Threads)
    set_source_files_properties(src/agx/cuda/agx_cow_radix_cuda_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
    add_test(NAME agx_cow_radix_cuda_test COMMAND agx_cow_radix_cuda_test)
    set_tests_properties(agx_cow_radix_cuda_test PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_kv_lookahead_prefetch_test.cpp")
    add_executable(agx_kv_lookahead_prefetch_test
      src/agx/tests/agx_kv_lookahead_prefetch_test.cpp
      src/agx/core/kv_lookahead_prefetch_agx.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_kv_lookahead_prefetch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_kv_lookahead_prefetch_test PRIVATE ${_strata_gpu_runtime_target} Threads::Threads)
    target_compile_features(agx_kv_lookahead_prefetch_test PRIVATE cxx_std_17)
    add_test(NAME agx_kv_lookahead_prefetch_test COMMAND agx_kv_lookahead_prefetch_test)
    set_tests_properties(agx_kv_lookahead_prefetch_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_mtp_4pool_test.cpp")
    add_executable(agx_mtp_4pool_test src/agx/tests/agx_mtp_4pool_test.cpp src/agx/env.cpp)
    target_include_directories(agx_mtp_4pool_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_mtp_4pool_test PRIVATE ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME agx_mtp_4pool_test COMMAND agx_mtp_4pool_test)
    set_tests_properties(agx_mtp_4pool_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_pp2_stage0_mtp_test.cpp")
    add_executable(agx_pp2_stage0_mtp_test src/agx/tests/agx_pp2_stage0_mtp_test.cpp src/agx/env.cpp)
    target_include_directories(agx_pp2_stage0_mtp_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_compile_features(agx_pp2_stage0_mtp_test PRIVATE cxx_std_20)
    target_link_libraries(agx_pp2_stage0_mtp_test PRIVATE ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME agx_pp2_stage0_mtp_test COMMAND agx_pp2_stage0_mtp_test)
    set_tests_properties(agx_pp2_stage0_mtp_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_canonical_cascade_unit_test.cpp")
    add_executable(agx_canonical_cascade_unit_test
      src/agx/tests/agx_canonical_cascade_unit_test.cpp
      src/agx/core/canonical_graph_collapse_agx.cpp
      src/agx/core/entropy_draft_budget_agx.cpp
      src/agx/env.cpp)
    target_include_directories(agx_canonical_cascade_unit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_compile_features(agx_canonical_cascade_unit_test PRIVATE cxx_std_20)
    target_link_libraries(agx_canonical_cascade_unit_test PRIVATE ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME agx_canonical_cascade_unit_test COMMAND agx_canonical_cascade_unit_test)
    set_tests_properties(agx_canonical_cascade_unit_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_ple_sharded_compressed_test.cpp")
    add_executable(agx_ple_sharded_compressed_test
      src/agx/tests/agx_ple_sharded_compressed_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_ple_sharded_compressed_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(agx_ple_sharded_compressed_test PRIVATE STRATA_P2P_SAFE_NO_GPU=1)
    target_link_libraries(agx_ple_sharded_compressed_test PRIVATE Threads::Threads)
    add_test(NAME agx_ple_sharded_compressed_test COMMAND agx_ple_sharded_compressed_test)
    set_tests_properties(agx_ple_sharded_compressed_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_moe_iq_2cta_cpu_test.cpp")
    add_executable(agx_moe_iq_2cta_cpu_test src/agx/tests/agx_moe_iq_2cta_cpu_test.cpp)
    target_include_directories(agx_moe_iq_2cta_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
    target_link_libraries(agx_moe_iq_2cta_cpu_test PRIVATE strata_core strata_quant Threads::Threads)
    add_test(NAME agx_moe_iq_2cta_cpu_test COMMAND agx_moe_iq_2cta_cpu_test)
    set_tests_properties(agx_moe_iq_2cta_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_short_mma_cpu_test.cpp")
    add_executable(agx_short_mma_cpu_test src/agx/tests/agx_short_mma_cpu_test.cpp)
    target_include_directories(agx_short_mma_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(agx_short_mma_cpu_test PRIVATE strata_core Threads::Threads)
    target_compile_features(agx_short_mma_cpu_test PRIVATE cxx_std_17)
    add_test(NAME agx_short_mma_cpu_test COMMAND agx_short_mma_cpu_test)
    set_tests_properties(agx_short_mma_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_marlin_repack_test.cpp")
    add_executable(agx_marlin_repack_test
      src/agx/tests/agx_marlin_repack_test.cpp
      src/agx/core/marlin_repack_agx.cpp
      src/agx/env.cpp)
    target_include_directories(agx_marlin_repack_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
    target_compile_features(agx_marlin_repack_test PRIVATE cxx_std_20)
    add_test(NAME agx_marlin_repack_test COMMAND agx_marlin_repack_test)
    set_tests_properties(agx_marlin_repack_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_decode_epilogue_cpu_test.cpp")
    add_executable(agx_decode_epilogue_cpu_test
      src/agx/tests/agx_decode_epilogue_cpu_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_decode_epilogue_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_decode_epilogue_cpu_test PRIVATE cxx_std_17)
    target_link_libraries(agx_decode_epilogue_cpu_test PRIVATE Threads::Threads)
    add_test(NAME agx_decode_epilogue_cpu_test COMMAND agx_decode_epilogue_cpu_test)
    set_tests_properties(agx_decode_epilogue_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_gdn_decode_prep_cpu_test.cpp")
    add_executable(agx_gdn_decode_prep_cpu_test src/agx/tests/agx_gdn_decode_prep_cpu_test.cpp)
    target_include_directories(agx_gdn_decode_prep_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_gdn_decode_prep_cpu_test PRIVATE strata_core Threads::Threads)
    add_test(NAME agx_gdn_decode_prep_cpu_test COMMAND agx_gdn_decode_prep_cpu_test)
    set_tests_properties(agx_gdn_decode_prep_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_gdn_state_bf16_test.cpp")
    add_executable(agx_gdn_state_bf16_test src/agx/tests/agx_gdn_state_bf16_test.cpp)
    target_include_directories(agx_gdn_state_bf16_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_gdn_state_bf16_test PRIVATE strata_engine ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME agx_gdn_state_bf16_test COMMAND agx_gdn_state_bf16_test)
    set_tests_properties(agx_gdn_state_bf16_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_gdn_flashqla_v2_cpu_test.cpp")
    add_executable(agx_gdn_flashqla_v2_cpu_test src/agx/tests/agx_gdn_flashqla_v2_cpu_test.cpp)
    target_include_directories(agx_gdn_flashqla_v2_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_gdn_flashqla_v2_cpu_test PRIVATE cxx_std_17)
    add_test(NAME agx_gdn_flashqla_v2_cpu_test COMMAND agx_gdn_flashqla_v2_cpu_test)
    set_tests_properties(agx_gdn_flashqla_v2_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_qsa_indexer_tc_cpu_test.cpp")
    add_executable(agx_qsa_indexer_tc_cpu_test src/agx/tests/agx_qsa_indexer_tc_cpu_test.cpp)
    target_include_directories(agx_qsa_indexer_tc_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_qsa_indexer_tc_cpu_test PRIVATE strata_engine ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME agx_qsa_indexer_tc_cpu_test COMMAND agx_qsa_indexer_tc_cpu_test)
    set_tests_properties(agx_qsa_indexer_tc_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_kv_turboquant_test.cpp")
    add_executable(agx_kv_turboquant_test
      src/agx/tests/agx_kv_turboquant_test.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_kv_turboquant_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_kv_turboquant_test PRIVATE cxx_std_20)
    target_link_libraries(agx_kv_turboquant_test PRIVATE Threads::Threads)
    add_test(NAME agx_kv_turboquant_test COMMAND agx_kv_turboquant_test)
    set_tests_properties(agx_kv_turboquant_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_qsa_flashdec_worksteal_test.cpp")
    add_executable(agx_qsa_flashdec_worksteal_test
      src/agx/tests/agx_qsa_flashdec_worksteal_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_qsa_flashdec_worksteal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_qsa_flashdec_worksteal_test PRIVATE cxx_std_17)
    add_test(NAME agx_qsa_flashdec_worksteal_test COMMAND agx_qsa_flashdec_worksteal_test)
    set_tests_properties(agx_qsa_flashdec_worksteal_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_mtp_merged_cpu_test.cpp")
    add_executable(agx_mtp_merged_cpu_test src/agx/tests/agx_mtp_merged_cpu_test.cpp)
    target_include_directories(agx_mtp_merged_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_mtp_merged_cpu_test PRIVATE strata_engine ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME agx_mtp_merged_cpu_test COMMAND agx_mtp_merged_cpu_test)
    set_tests_properties(agx_mtp_merged_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_entropy_draft_budget_test.cpp")
    add_executable(agx_entropy_draft_budget_test
      src/agx/tests/agx_entropy_draft_budget_test.cpp
      src/agx/core/entropy_draft_budget_agx.cpp
      src/agx/env.cpp
    )
    target_include_directories(agx_entropy_draft_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(agx_entropy_draft_budget_test PRIVATE Threads::Threads)
    add_test(NAME agx_entropy_draft_budget_test COMMAND agx_entropy_draft_budget_test)
    set_tests_properties(agx_entropy_draft_budget_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_gpu_sam_trie_test.cpp")
    add_executable(agx_gpu_sam_trie_test
      src/agx/tests/agx_gpu_sam_trie_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_gpu_sam_trie_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(agx_gpu_sam_trie_test PRIVATE Threads::Threads)
    add_test(NAME agx_gpu_sam_trie_test COMMAND agx_gpu_sam_trie_test)
    set_tests_properties(agx_gpu_sam_trie_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_token_tree_cpu_test.cpp")
    add_executable(agx_token_tree_cpu_test
      src/agx/tests/agx_token_tree_cpu_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_token_tree_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(agx_token_tree_cpu_test PRIVATE Threads::Threads)
    add_test(NAME agx_token_tree_cpu_test COMMAND agx_token_tree_cpu_test)
    set_tests_properties(agx_token_tree_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_split_head_bm64_mask_test.cpp")
    add_executable(agx_split_head_bm64_mask_test
      src/agx/tests/agx_split_head_bm64_mask_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_split_head_bm64_mask_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(agx_split_head_bm64_mask_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_split_head_bm64_mask_test COMMAND agx_split_head_bm64_mask_test)
    set_tests_properties(agx_split_head_bm64_mask_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_split_head_planar_unit_test.cpp")
    add_executable(agx_split_head_planar_unit_test
      src/agx/tests/agx_split_head_planar_unit_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_split_head_planar_unit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_split_head_planar_unit_test PRIVATE cxx_std_20)
    target_link_libraries(agx_split_head_planar_unit_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_split_head_planar_unit_test COMMAND agx_split_head_planar_unit_test)
    set_tests_properties(agx_split_head_planar_unit_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_sm86_ampere_test.cpp")
    add_executable(agx_sm86_ampere_test
      src/agx/tests/agx_sm86_ampere_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_sm86_ampere_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(agx_sm86_ampere_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_sm86_ampere_test COMMAND agx_sm86_ampere_test)
    set_tests_properties(agx_sm86_ampere_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_bar1_p2p_sem_cpu_test.cpp")
    add_executable(agx_bar1_p2p_sem_cpu_test
      src/agx/tests/agx_bar1_p2p_sem_cpu_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_bar1_p2p_sem_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_bar1_p2p_sem_cpu_test PRIVATE cxx_std_17)
    target_link_libraries(agx_bar1_p2p_sem_cpu_test PRIVATE Threads::Threads)
    add_test(NAME agx_bar1_p2p_sem_cpu_test COMMAND agx_bar1_p2p_sem_cpu_test)
    set_tests_properties(agx_bar1_p2p_sem_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_warm_piggyback_barrier_test.cpp")
    add_executable(agx_warm_piggyback_barrier_test
      src/agx/tests/agx_warm_piggyback_barrier_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_warm_piggyback_barrier_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(agx_warm_piggyback_barrier_test PRIVATE strata_warnings Threads::Threads)
    target_compile_features(agx_warm_piggyback_barrier_test PRIVATE cxx_std_17)
    add_test(NAME agx_warm_piggyback_barrier_test COMMAND agx_warm_piggyback_barrier_test)
    set_tests_properties(agx_warm_piggyback_barrier_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_ple_uva_unit_test.cpp")
    add_executable(agx_ple_uva_unit_test
      src/agx/tests/agx_ple_uva_unit_test.cpp)
    target_include_directories(agx_ple_uva_unit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(agx_ple_uva_unit_test PRIVATE strata_engine ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME agx_ple_uva_unit_test COMMAND agx_ple_uva_unit_test)
    set_tests_properties(agx_ple_uva_unit_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_contig_snapshot_clone_test.cpp")
    add_executable(agx_contig_snapshot_clone_test
      src/agx/tests/agx_contig_snapshot_clone_test.cpp
      src/agx/core/contig_snapshot_clone_agx.cpp
      src/agx/core/mrope_decoupled_agx.cpp
      src/agx/env.cpp)
    target_compile_definitions(agx_contig_snapshot_clone_test PRIVATE
      STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE=1
      STRATA_MROPE_DECOUPLED_CPU_STANDALONE=1)
    target_include_directories(agx_contig_snapshot_clone_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(agx_contig_snapshot_clone_test PRIVATE strata_warnings Threads::Threads)
    target_compile_features(agx_contig_snapshot_clone_test PRIVATE cxx_std_17)
    add_test(NAME agx_contig_snapshot_clone_test COMMAND agx_contig_snapshot_clone_test)
    set_tests_properties(agx_contig_snapshot_clone_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_shm_grammar_mask_test.cpp")
    add_executable(agx_shm_grammar_mask_test
      src/agx/tests/agx_shm_grammar_mask_test.cpp
      src/agx/core/shm_grammar_mask_agx.cpp
      src/agx/env.cpp)
    target_include_directories(agx_shm_grammar_mask_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_shm_grammar_mask_test PRIVATE cxx_std_20)
    target_link_libraries(agx_shm_grammar_mask_test PRIVATE strata_warnings Threads::Threads $<$<PLATFORM_ID:Linux>:rt>)
    add_test(NAME agx_shm_grammar_mask_test COMMAND agx_shm_grammar_mask_test)
    set_tests_properties(agx_shm_grammar_mask_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_prefill_chunk_plan_test.cpp")
    add_executable(agx_prefill_chunk_plan_test
      src/agx/tests/agx_prefill_chunk_plan_test.cpp
      src/agx/core/prefill_chunk_plan_agx.cpp)
    target_include_directories(agx_prefill_chunk_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_prefill_chunk_plan_test PRIVATE cxx_std_17)
    target_link_libraries(agx_prefill_chunk_plan_test PRIVATE Threads::Threads)
    add_test(NAME agx_prefill_chunk_plan_test COMMAND agx_prefill_chunk_plan_test)
    set_tests_properties(agx_prefill_chunk_plan_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_ple_rewind_and_tp4_bcast_cpu_test.cpp")
    add_executable(agx_ple_rewind_and_tp4_bcast_cpu_test
      src/agx/tests/agx_ple_rewind_and_tp4_bcast_cpu_test.cpp
      src/agx/core/tp4_head_epilogue_bcast_agx.cpp
      src/agx/env.cpp)
    target_include_directories(agx_ple_rewind_and_tp4_bcast_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(agx_ple_rewind_and_tp4_bcast_cpu_test PRIVATE strata_warnings Threads::Threads)
    target_compile_features(agx_ple_rewind_and_tp4_bcast_cpu_test PRIVATE cxx_std_17)
    add_test(NAME agx_ple_rewind_and_tp4_bcast_cpu_test COMMAND agx_ple_rewind_and_tp4_bcast_cpu_test)
    set_tests_properties(agx_ple_rewind_and_tp4_bcast_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_trunk_opt_guards_cpu_test.cpp")
    add_executable(agx_trunk_opt_guards_cpu_test
      src/agx/tests/agx_trunk_opt_guards_cpu_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_trunk_opt_guards_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(agx_trunk_opt_guards_cpu_test PRIVATE strata_warnings Threads::Threads)
    target_compile_features(agx_trunk_opt_guards_cpu_test PRIVATE cxx_std_17)
    add_test(NAME agx_trunk_opt_guards_cpu_test COMMAND agx_trunk_opt_guards_cpu_test)
    set_tests_properties(agx_trunk_opt_guards_cpu_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_fleet_admission_test.cpp")
    add_executable(agx_fleet_admission_test
      src/agx/tests/agx_fleet_admission_test.cpp
      src/agx/core/contig_snapshot_clone_agx.cpp
      src/agx/core/mrope_decoupled_agx.cpp
      src/agx/env.cpp)
    target_compile_definitions(agx_fleet_admission_test PRIVATE
      STRATA_BADMIT_CPU_STANDALONE=1
      STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE=1
      STRATA_MROPE_DECOUPLED_CPU_STANDALONE=1)
    target_include_directories(agx_fleet_admission_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_fleet_admission_test PRIVATE cxx_std_20)
    target_link_libraries(agx_fleet_admission_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_fleet_admission_test COMMAND agx_fleet_admission_test)
    set_tests_properties(agx_fleet_admission_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_pipeline_windows_cuda_test.cpp")
    add_executable(agx_pipeline_windows_cuda_test
      src/agx/tests/agx_pipeline_windows_cuda_test.cpp
      src/agx/env.cpp)
    target_compile_definitions(agx_pipeline_windows_cuda_test PRIVATE
      STRATA_PIPELINE_WINDOWS_CPU_STANDALONE=1
      STRATA_P2P_SAFE_NO_GPU=1)
    target_include_directories(agx_pipeline_windows_cuda_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_pipeline_windows_cuda_test PRIVATE cxx_std_17)
    target_link_libraries(agx_pipeline_windows_cuda_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_pipeline_windows_cuda_test COMMAND agx_pipeline_windows_cuda_test)
    set_tests_properties(agx_pipeline_windows_cuda_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_mtp_topk_l2tpf_conveyor_test.cpp")
    add_executable(agx_mtp_topk_l2tpf_conveyor_test
      src/agx/tests/agx_mtp_topk_l2tpf_conveyor_test.cpp)
    target_compile_definitions(agx_mtp_topk_l2tpf_conveyor_test PRIVATE
      STRATA_L2_TPF_CPU_STANDALONE=1
      STRATA_PF_CONVEYOR_CPU_STANDALONE=1)
    target_include_directories(agx_mtp_topk_l2tpf_conveyor_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_mtp_topk_l2tpf_conveyor_test PRIVATE cxx_std_17)
    target_link_libraries(agx_mtp_topk_l2tpf_conveyor_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_mtp_topk_l2tpf_conveyor_test COMMAND agx_mtp_topk_l2tpf_conveyor_test)
    set_tests_properties(agx_mtp_topk_l2tpf_conveyor_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_mtp_conf_tau_piped_test.cpp")
    add_executable(agx_mtp_conf_tau_piped_test
      src/agx/tests/agx_mtp_conf_tau_piped_test.cpp)
    target_include_directories(agx_mtp_conf_tau_piped_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_mtp_conf_tau_piped_test PRIVATE cxx_std_20)
    target_link_libraries(agx_mtp_conf_tau_piped_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_mtp_conf_tau_piped_test COMMAND agx_mtp_conf_tau_piped_test)
    set_tests_properties(agx_mtp_conf_tau_piped_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_decode_ttft_unit_test.cpp")
    add_executable(agx_decode_ttft_unit_test
      src/agx/tests/agx_decode_ttft_unit_test.cpp
      src/agx/core/lm_prefill_agx.cpp
      src/agx/env.cpp)
    target_compile_definitions(agx_decode_ttft_unit_test PRIVATE
      STRATA_BADMIT_CPU_STANDALONE=1
      STRATA_LM_PREFILL_CPU_STANDALONE=1)
    target_include_directories(agx_decode_ttft_unit_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${_strata_gpu_include_directories})
    target_compile_features(agx_decode_ttft_unit_test PRIVATE cxx_std_20)
    target_link_libraries(agx_decode_ttft_unit_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_decode_ttft_unit_test COMMAND agx_decode_ttft_unit_test)
    set_tests_properties(agx_decode_ttft_unit_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_l2_hot_arena_test.cpp")
    add_executable(agx_l2_hot_arena_test
      src/agx/tests/agx_l2_hot_arena_test.cpp)
    target_include_directories(agx_l2_hot_arena_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_l2_hot_arena_test PRIVATE cxx_std_17)
    target_link_libraries(agx_l2_hot_arena_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_l2_hot_arena_test COMMAND agx_l2_hot_arena_test)
    set_tests_properties(agx_l2_hot_arena_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_lora_static_merge_test.cpp")
    add_executable(agx_lora_static_merge_test
      src/agx/tests/agx_lora_static_merge_test.cpp)
    target_include_directories(agx_lora_static_merge_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_lora_static_merge_test PRIVATE cxx_std_17)
    target_link_libraries(agx_lora_static_merge_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_lora_static_merge_test COMMAND agx_lora_static_merge_test)
    set_tests_properties(agx_lora_static_merge_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_packed_conveyor_64gc_test.cpp")
    add_executable(agx_packed_conveyor_64gc_test
      src/agx/tests/agx_packed_conveyor_64gc_test.cpp
      src/agx/core/contig_snapshot_clone_agx.cpp
      src/agx/env.cpp)
    target_compile_definitions(agx_packed_conveyor_64gc_test PRIVATE
      STRATA_BADMIT_CPU_STANDALONE=1
      STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE=1
      STRATA_PF_CONVEYOR_CPU_STANDALONE=1
      STRATA_GREEN_CTX_FORCE_STUB=1)
    target_include_directories(agx_packed_conveyor_64gc_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_packed_conveyor_64gc_test PRIVATE cxx_std_20)
    target_link_libraries(agx_packed_conveyor_64gc_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_packed_conveyor_64gc_test COMMAND agx_packed_conveyor_64gc_test)
    set_tests_properties(agx_packed_conveyor_64gc_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_sparse_gdn_anchors_test.cpp")
    add_executable(agx_sparse_gdn_anchors_test
      src/agx/tests/agx_sparse_gdn_anchors_test.cpp
      src/agx/core/conv_cache_agx.cpp
      src/agx/env.cpp)
    target_include_directories(agx_sparse_gdn_anchors_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_sparse_gdn_anchors_test PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(agx_sparse_gdn_anchors_test PRIVATE -O3 -Wall -Wextra -Werror)
      if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        target_compile_options(agx_sparse_gdn_anchors_test PRIVATE -mavx2 -msse4.2)
      endif()
    endif()
    target_link_libraries(agx_sparse_gdn_anchors_test PRIVATE Threads::Threads)
    add_test(NAME agx_sparse_gdn_anchors_test COMMAND agx_sparse_gdn_anchors_test)
    set_tests_properties(agx_sparse_gdn_anchors_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_async_park_pipeline_test.cpp")
    add_executable(agx_async_park_pipeline_test
      src/agx/tests/agx_async_park_pipeline_test.cpp
      src/agx/core/async_park_pipeline_agx.cpp
      src/agx/core/park_per_device_ring_agx.cpp
      src/agx/env.cpp)
    target_compile_definitions(agx_async_park_pipeline_test PRIVATE
      STRATA_ASYNC_PARK_PIPELINE_CPU_STANDALONE=1
      STRATA_PARK_RING_CPU_STANDALONE=1)
    target_include_directories(agx_async_park_pipeline_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_async_park_pipeline_test PRIVATE cxx_std_20)
    target_link_libraries(agx_async_park_pipeline_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_async_park_pipeline_test COMMAND agx_async_park_pipeline_test)
    set_tests_properties(agx_async_park_pipeline_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_badmit_primary_prio_conc_test.cpp")
    add_executable(agx_badmit_primary_prio_conc_test
      src/agx/tests/agx_badmit_primary_prio_conc_test.cpp
      src/agx/env.cpp)
    target_compile_definitions(agx_badmit_primary_prio_conc_test PRIVATE STRATA_BADMIT_CPU_STANDALONE=1)
    target_include_directories(agx_badmit_primary_prio_conc_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_badmit_primary_prio_conc_test PRIVATE cxx_std_20)
    target_link_libraries(agx_badmit_primary_prio_conc_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_badmit_primary_prio_conc_test COMMAND agx_badmit_primary_prio_conc_test)
    set_tests_properties(agx_badmit_primary_prio_conc_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_badmit_vision_concurrency_test.cpp")
    add_executable(agx_badmit_vision_concurrency_test
      src/agx/tests/agx_badmit_vision_concurrency_test.cpp
      src/agx/core/contig_snapshot_clone_agx.cpp
      src/agx/core/mrope_decoupled_agx.cpp
      src/agx/env.cpp)
    target_compile_definitions(agx_badmit_vision_concurrency_test PRIVATE
      STRATA_BADMIT_CPU_STANDALONE=1
      STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE=1
      STRATA_MROPE_DECOUPLED_CPU_STANDALONE=1)
    target_include_directories(agx_badmit_vision_concurrency_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_badmit_vision_concurrency_test PRIVATE cxx_std_20)
    target_link_libraries(agx_badmit_vision_concurrency_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_badmit_vision_concurrency_test COMMAND agx_badmit_vision_concurrency_test)
    set_tests_properties(agx_badmit_vision_concurrency_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_parallel_restore_codec_test.cpp")
    add_executable(agx_parallel_restore_codec_test
      src/agx/tests/agx_parallel_restore_codec_test.cpp)
    target_include_directories(agx_parallel_restore_codec_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_parallel_restore_codec_test PRIVATE cxx_std_20)
    target_link_libraries(agx_parallel_restore_codec_test PRIVATE Threads::Threads)
    add_test(NAME agx_parallel_restore_codec_test COMMAND agx_parallel_restore_codec_test)
    set_tests_properties(agx_parallel_restore_codec_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_pmtp_zeroalloc_atomic_pump_test.cpp")
    add_executable(agx_pmtp_zeroalloc_atomic_pump_test
      src/agx/tests/agx_pmtp_zeroalloc_atomic_pump_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_pmtp_zeroalloc_atomic_pump_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_pmtp_zeroalloc_atomic_pump_test PRIVATE cxx_std_20)
    target_link_libraries(agx_pmtp_zeroalloc_atomic_pump_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_pmtp_zeroalloc_atomic_pump_test COMMAND agx_pmtp_zeroalloc_atomic_pump_test)
    set_tests_properties(agx_pmtp_zeroalloc_atomic_pump_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_qsa_worksteal_min_ctx_gate_unit_test.cpp")
    add_executable(agx_qsa_worksteal_min_ctx_gate_unit_test
      src/agx/tests/agx_qsa_worksteal_min_ctx_gate_unit_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_qsa_worksteal_min_ctx_gate_unit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_qsa_worksteal_min_ctx_gate_unit_test PRIVATE cxx_std_20)
    target_link_libraries(agx_qsa_worksteal_min_ctx_gate_unit_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_qsa_worksteal_min_ctx_gate_unit_test COMMAND agx_qsa_worksteal_min_ctx_gate_unit_test)
    set_tests_properties(agx_qsa_worksteal_min_ctx_gate_unit_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_split_head_dynamic_flash_unit_test.cpp")
    add_executable(agx_split_head_dynamic_flash_unit_test
      src/agx/tests/agx_split_head_dynamic_flash_unit_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_split_head_dynamic_flash_unit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_split_head_dynamic_flash_unit_test PRIVATE cxx_std_20)
    target_link_libraries(agx_split_head_dynamic_flash_unit_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME agx_split_head_dynamic_flash_unit_test COMMAND agx_split_head_dynamic_flash_unit_test)
    set_tests_properties(agx_split_head_dynamic_flash_unit_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/agx/prefill_async_handoff_agx_test.cpp")
    add_executable(prefill_async_handoff_agx_test
      tests/agx/prefill_async_handoff_agx_test.cpp
      src/agx/env.cpp)
    target_include_directories(prefill_async_handoff_agx_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(prefill_async_handoff_agx_test PRIVATE cxx_std_20)
    target_link_libraries(prefill_async_handoff_agx_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME prefill_async_handoff_agx_test COMMAND prefill_async_handoff_agx_test)
    set_tests_properties(prefill_async_handoff_agx_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/agx/prefill_chunk_plan_agx_test.cpp")
    add_executable(prefill_chunk_plan_agx_test
      tests/agx/prefill_chunk_plan_agx_test.cpp
      src/agx/core/prefill_chunk_plan_agx.cpp
      src/agx/env.cpp)
    target_compile_definitions(prefill_chunk_plan_agx_test PRIVATE STRATA_PF_CONVEYOR_CPU_STANDALONE=1)
    target_include_directories(prefill_chunk_plan_agx_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(prefill_chunk_plan_agx_test PRIVATE cxx_std_20)
    target_link_libraries(prefill_chunk_plan_agx_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME prefill_chunk_plan_agx_test COMMAND prefill_chunk_plan_agx_test)
    set_tests_properties(prefill_chunk_plan_agx_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/program/badmit_mixed_swarm_cap_test.cpp")
    add_executable(badmit_mixed_swarm_cap_test
      tests/program/badmit_mixed_swarm_cap_test.cpp
      src/agx/env.cpp)
    target_compile_definitions(badmit_mixed_swarm_cap_test PRIVATE STRATA_BADMIT_CPU_STANDALONE=1)
    target_include_directories(badmit_mixed_swarm_cap_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(badmit_mixed_swarm_cap_test PRIVATE cxx_std_20)
    target_link_libraries(badmit_mixed_swarm_cap_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME badmit_mixed_swarm_cap_test COMMAND badmit_mixed_swarm_cap_test)
    set_tests_properties(badmit_mixed_swarm_cap_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/program/mtp_zero_thrash_test.cpp")
    add_executable(mtp_zero_thrash_test
      tests/program/mtp_zero_thrash_test.cpp)
    target_include_directories(mtp_zero_thrash_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${_strata_gpu_include_directories})
    target_compile_features(mtp_zero_thrash_test PRIVATE cxx_std_20)
    target_link_libraries(mtp_zero_thrash_test PRIVATE
      strata_kernels strata_core strata_engine ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME mtp_zero_thrash_test COMMAND mtp_zero_thrash_test)
    set_tests_properties(mtp_zero_thrash_test PROPERTIES TIMEOUT 120)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/program/sarathi_drr_test.cpp")
    add_executable(sarathi_drr_test
      tests/program/sarathi_drr_test.cpp
      src/agx/env.cpp)
    target_compile_definitions(sarathi_drr_test PRIVATE
      STRATA_PF_CONVEYOR_CPU_STANDALONE=1
      STRATA_BADMIT_CPU_STANDALONE=1)
    target_include_directories(sarathi_drr_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/program)
    target_compile_features(sarathi_drr_test PRIVATE cxx_std_20)
    target_link_libraries(sarathi_drr_test PRIVATE strata_warnings Threads::Threads)
    add_test(NAME sarathi_drr_test COMMAND sarathi_drr_test)
    set_tests_properties(sarathi_drr_test PROPERTIES TIMEOUT 120)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_env_alias_test.cpp")
    add_executable(agx_env_alias_test
      src/agx/tests/agx_env_alias_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_env_alias_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(agx_env_alias_test PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(agx_env_alias_test PRIVATE -O2 -Wall -Wextra -Werror)
    endif()
    target_link_libraries(agx_env_alias_test PRIVATE Threads::Threads)
    add_test(NAME agx_env_alias_test COMMAND agx_env_alias_test)
    set_tests_properties(agx_env_alias_test PROPERTIES TIMEOUT 120)
  endif()
endif()
