# cmake/agx_cuda_tests.cmake - Standalone CUDA parity & sanitizer targets for Strata-AGX sidecars.
# Included optionally from engine/cmake/agx_extensions.cmake when STRATA_AGX_EXT_ACTIVE is ON.

if(STRATA_BUILD_TESTS AND STRATA_AGX_EXT_ACTIVE AND TARGET strata_kernels AND TARGET strata_core)
  # moe_prefill_{i8_2cta,iq_i8_2cta,dm16}_agx.cu are already compiled into strata_kernels;
  # only gemm_fp8_e4m3_agx.cu (owned by strata_prefill) is compiled directly here.
  add_executable(agx_cuda_parity_test
    src/agx/cuda/agx_cuda_parity_test.cu
    src/agx/cuda/gemm_fp8_e4m3_agx.cu)
  target_include_directories(agx_cuda_parity_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
  target_link_libraries(agx_cuda_parity_test PRIVATE
    strata_kernels strata_core strata_quant CUDA::cudart)
  set_source_files_properties(
    src/agx/cuda/agx_cuda_parity_test.cu
    src/agx/cuda/gemm_fp8_e4m3_agx.cu PROPERTIES
    COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;-use_fast_math>")

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_gdn_track_a4_cuda_test.cu")
    add_executable(agx_gdn_track_a4_cuda_test src/agx/cuda/agx_gdn_track_a4_cuda_test.cu)
    target_include_directories(agx_gdn_track_a4_cuda_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_gdn_track_a4_cuda_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_gdn_track_a4_cuda_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_decode_epilogue_cuda_test.cu")
    add_executable(agx_decode_epilogue_cuda_test
      src/agx/cuda/agx_decode_epilogue_cuda_test.cu)
    target_include_directories(agx_decode_epilogue_cuda_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_decode_epilogue_cuda_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(
      src/agx/cuda/agx_decode_epilogue_cuda_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_bar1_p2p_sem_cuda_test.cu")
    add_executable(agx_bar1_p2p_sem_cuda_test
      src/agx/cuda/agx_bar1_p2p_sem_cuda_test.cu
      src/agx/cuda/handoff_bf16_agx.cu)
    target_include_directories(agx_bar1_p2p_sem_cuda_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_bar1_p2p_sem_cuda_test PRIVATE CUDA::cudart Threads::Threads)
    set_source_files_properties(
      src/agx/cuda/agx_bar1_p2p_sem_cuda_test.cu
      src/agx/cuda/handoff_bf16_agx.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_split_head_bm64_gpu_test.cu")
    add_executable(agx_split_head_bm64_gpu_test src/agx/cuda/agx_split_head_bm64_gpu_test.cu)
    target_include_directories(agx_split_head_bm64_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_split_head_bm64_gpu_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_split_head_bm64_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_split_head_tp_0ulp_gpu_test.cu")
    add_executable(agx_split_head_tp_0ulp_gpu_test src/agx/cuda/agx_split_head_tp_0ulp_gpu_test.cu)
    target_include_directories(agx_split_head_tp_0ulp_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_split_head_tp_0ulp_gpu_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_split_head_tp_0ulp_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_split_head_planar_q6k_gpu_test.cu")
    add_executable(agx_split_head_planar_q6k_gpu_test src/agx/cuda/agx_split_head_planar_q6k_gpu_test.cu)
    target_include_directories(agx_split_head_planar_q6k_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_split_head_planar_q6k_gpu_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_split_head_planar_q6k_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_marlin_tc_cuda_test.cu")
    add_executable(agx_marlin_tc_cuda_test
      src/agx/cuda/agx_marlin_tc_cuda_test.cu
      src/agx/core/marlin_repack_agx.cpp)
    target_include_directories(agx_marlin_tc_cuda_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_marlin_tc_cuda_test PRIVATE
      strata_kernels strata_core strata_quant CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_marlin_tc_cuda_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;-use_fast_math>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_token_tree_cuda_test.cu")
    add_executable(agx_token_tree_cuda_test src/agx/cuda/agx_token_tree_cuda_test.cu)
    target_include_directories(agx_token_tree_cuda_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_token_tree_cuda_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_token_tree_cuda_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_prefill_graph_cuda_test.cu")
    add_executable(agx_prefill_graph_cuda_test
      src/agx/cuda/agx_prefill_graph_cuda_test.cu
      src/agx/core/prefill_graph_capture_agx.cpp
      src/agx/cuda/prefill_graph_desc_agx.cu
      src/agx/cuda/dec_async_barrier_agx.cu)
    target_include_directories(agx_prefill_graph_cuda_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_prefill_graph_cuda_test PRIVATE
      strata_core CUDA::cudart Threads::Threads)
    set_source_files_properties(
      src/agx/cuda/agx_prefill_graph_cuda_test.cu
      src/agx/cuda/prefill_graph_desc_agx.cu
      src/agx/cuda/dec_async_barrier_agx.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_gdn_30layer_exact_test.cu")
    add_executable(agx_gdn_30layer_exact_test src/agx/cuda/agx_gdn_30layer_exact_test.cu)
    target_include_directories(agx_gdn_30layer_exact_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_gdn_30layer_exact_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_gdn_30layer_exact_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_qsa_indexer_tc_zs_gpu_test.cu")
    add_executable(agx_qsa_indexer_tc_zs_gpu_test src/agx/cuda/agx_qsa_indexer_tc_zs_gpu_test.cu)
    target_include_directories(agx_qsa_indexer_tc_zs_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_qsa_indexer_tc_zs_gpu_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_qsa_indexer_tc_zs_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_ple_postops_0ulp_test.cu")
    add_executable(agx_ple_postops_0ulp_test src/agx/cuda/agx_ple_postops_0ulp_test.cu)
    target_include_directories(agx_ple_postops_0ulp_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_ple_postops_0ulp_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_ple_postops_0ulp_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_ple_history_rewind_0ulp_test.cu")
    add_executable(agx_ple_history_rewind_0ulp_test src/agx/cuda/agx_ple_history_rewind_0ulp_test.cu)
    target_include_directories(agx_ple_history_rewind_0ulp_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_ple_history_rewind_0ulp_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_ple_history_rewind_0ulp_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_p2p_epilogue_0ulp_test.cu")
    add_executable(agx_p2p_epilogue_0ulp_test src/agx/cuda/agx_p2p_epilogue_0ulp_test.cu)
    target_include_directories(agx_p2p_epilogue_0ulp_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_p2p_epilogue_0ulp_test PRIVATE
      strata_engine strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_p2p_epilogue_0ulp_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_l2_hot_0ulp_test.cu")
    add_executable(agx_l2_hot_0ulp_test src/agx/cuda/agx_l2_hot_0ulp_test.cu)
    target_include_directories(agx_l2_hot_0ulp_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_l2_hot_0ulp_test PRIVATE
      strata_engine strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_l2_hot_0ulp_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_tp4_head_p2p_0ulp_test.cu")
    add_executable(agx_tp4_head_p2p_0ulp_test src/agx/cuda/agx_tp4_head_p2p_0ulp_test.cu)
    target_include_directories(agx_tp4_head_p2p_0ulp_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_tp4_head_p2p_0ulp_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_tp4_head_p2p_0ulp_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_sm86_ampere_gpu_test.cu" AND TARGET strata_engine)
    add_executable(agx_sm86_ampere_gpu_test src/agx/cuda/agx_sm86_ampere_gpu_test.cu)
    target_include_directories(agx_sm86_ampere_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_sm86_ampere_gpu_test PRIVATE
      strata_engine strata_kernels strata_core CUDA::cudart Threads::Threads)
    set_source_files_properties(src/agx/cuda/agx_sm86_ampere_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_contig_snapshot_clone_cuda_test.cu")
    add_executable(agx_contig_snapshot_clone_cuda_test src/agx/cuda/agx_contig_snapshot_clone_cuda_test.cu)
    target_include_directories(agx_contig_snapshot_clone_cuda_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_contig_snapshot_clone_cuda_test PRIVATE
      strata_engine strata_kernels strata_core CUDA::cudart Threads::Threads)
    set_source_files_properties(src/agx/cuda/agx_contig_snapshot_clone_cuda_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_piped_cascade_gpu_test.cu")
    add_executable(agx_piped_cascade_gpu_test src/agx/cuda/agx_piped_cascade_gpu_test.cu)
    target_include_directories(agx_piped_cascade_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_piped_cascade_gpu_test PRIVATE
      strata_engine strata_kernels strata_core CUDA::cudart Threads::Threads)
    set_source_files_properties(src/agx/cuda/agx_piped_cascade_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_qsa_dec_gate_epilogue_test.cu")
    add_executable(agx_qsa_dec_gate_epilogue_test src/agx/cuda/agx_qsa_dec_gate_epilogue_test.cu)
    target_include_directories(agx_qsa_dec_gate_epilogue_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_qsa_dec_gate_epilogue_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_qsa_dec_gate_epilogue_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_qsa_gdn_hc_gpu_test.cu" AND TARGET strata_prefill AND TARGET strata_engine)
    add_executable(agx_qsa_gdn_hc_gpu_test src/agx/cuda/agx_qsa_gdn_hc_gpu_test.cu)
    target_include_directories(agx_qsa_gdn_hc_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_qsa_gdn_hc_gpu_test PRIVATE
      strata_prefill strata_engine strata_kernels strata_core strata_quant CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_qsa_gdn_hc_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_kscalar_v3_test.cu")
    add_executable(agx_kscalar_v3_test
      src/agx/cuda/agx_kscalar_v3_test.cu
      src/agx/core/marlin_repack_agx.cpp)
    target_include_directories(agx_kscalar_v3_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_kscalar_v3_test PRIVATE
      strata_kernels strata_core strata_quant CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_kscalar_v3_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;-use_fast_math>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_decode_w32_parity_test.cu")
    add_executable(agx_decode_w32_parity_test
      src/agx/cuda/agx_decode_w32_parity_test.cu)
    target_include_directories(agx_decode_w32_parity_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_decode_w32_parity_test PRIVATE
      strata_kernels strata_core strata_quant CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_decode_w32_parity_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_qsa_gdn_decode_vec_gpu_test.cu")
    add_executable(agx_qsa_gdn_decode_vec_gpu_test src/agx/cuda/agx_qsa_gdn_decode_vec_gpu_test.cu)
    target_include_directories(agx_qsa_gdn_decode_vec_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_qsa_gdn_decode_vec_gpu_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_qsa_gdn_decode_vec_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_hc_wide_commit_gpu_test.cu")
    add_executable(agx_hc_wide_commit_gpu_test src/agx/cuda/agx_hc_wide_commit_gpu_test.cu)
    target_include_directories(agx_hc_wide_commit_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_hc_wide_commit_gpu_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_hc_wide_commit_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_prefill_reorder_i8_gpu_test.cu" AND TARGET strata_prefill AND TARGET strata_engine)
    add_executable(agx_prefill_reorder_i8_gpu_test src/agx/cuda/agx_prefill_reorder_i8_gpu_test.cu)
    target_include_directories(agx_prefill_reorder_i8_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_prefill_reorder_i8_gpu_test PRIVATE
      strata_prefill strata_engine strata_kernels strata_core strata_quant CUDA::cudart CUDA::cublas)
    set_source_files_properties(src/agx/cuda/agx_prefill_reorder_i8_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_gdn_inproj_cat2_gpu_test.cu" AND TARGET strata_prefill AND TARGET strata_engine)
    add_executable(agx_gdn_inproj_cat2_gpu_test src/agx/cuda/agx_gdn_inproj_cat2_gpu_test.cu)
    target_include_directories(agx_gdn_inproj_cat2_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_gdn_inproj_cat2_gpu_test PRIVATE
      strata_prefill strata_engine strata_kernels strata_core strata_quant CUDA::cudart CUDA::cublas)
    set_source_files_properties(src/agx/cuda/agx_gdn_inproj_cat2_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_fused_w8a8_cat3_gpu_test.cu" AND TARGET strata_prefill AND TARGET strata_engine)
    add_executable(agx_fused_w8a8_cat3_gpu_test src/agx/cuda/agx_fused_w8a8_cat3_gpu_test.cu)
    target_include_directories(agx_fused_w8a8_cat3_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_fused_w8a8_cat3_gpu_test PRIVATE
      strata_prefill strata_engine strata_kernels strata_core strata_quant CUDA::cudart CUDA::cublas)
    set_source_files_properties(src/agx/cuda/agx_fused_w8a8_cat3_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_park_per_device_ring_test.cpp")
    add_executable(agx_park_per_device_ring_test src/agx/tests/agx_park_per_device_ring_test.cpp)
    target_include_directories(agx_park_per_device_ring_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_park_per_device_ring_test PRIVATE
      strata_engine strata_kernels strata_core CUDA::cudart Threads::Threads)
    target_compile_features(agx_park_per_device_ring_test PRIVATE cxx_std_17)
    add_test(NAME agx_park_per_device_ring_test COMMAND agx_park_per_device_ring_test)
    set_tests_properties(agx_park_per_device_ring_test PROPERTIES TIMEOUT 120)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_iso_tree_cascade_gpu_test.cu")
    add_executable(agx_iso_tree_cascade_gpu_test src/agx/cuda/agx_iso_tree_cascade_gpu_test.cu)
    target_include_directories(agx_iso_tree_cascade_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_iso_tree_cascade_gpu_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_iso_tree_cascade_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_bf16_hmma_wide_test.cu")
    add_executable(agx_bf16_hmma_wide_test src/agx/cuda/agx_bf16_hmma_wide_test.cu)
    target_include_directories(agx_bf16_hmma_wide_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_bf16_hmma_wide_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_bf16_hmma_wide_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_hc_bf16tc_wide_gpu_test.cu")
    add_executable(agx_hc_bf16tc_wide_gpu_test src/agx/cuda/agx_hc_bf16tc_wide_gpu_test.cu)
    target_include_directories(agx_hc_bf16tc_wide_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_hc_bf16tc_wide_gpu_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_hc_bf16tc_wide_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_gdn_transposed_zbarrier_gpu_test.cu")
    add_executable(agx_gdn_transposed_zbarrier_gpu_test src/agx/cuda/agx_gdn_transposed_zbarrier_gpu_test.cu)
    target_include_directories(agx_gdn_transposed_zbarrier_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_gdn_transposed_zbarrier_gpu_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_gdn_transposed_zbarrier_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_indirect_knapsack_gpu_test.cu")
    add_executable(agx_indirect_knapsack_gpu_test src/agx/cuda/agx_indirect_knapsack_gpu_test.cu)
    target_include_directories(agx_indirect_knapsack_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_indirect_knapsack_gpu_test PRIVATE
      strata_kernels strata_core CUDA::cudart)
    set_source_files_properties(src/agx/cuda/agx_indirect_knapsack_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_ws_moe_l2arena_test.cu" AND TARGET strata_engine)
    add_executable(agx_ws_moe_l2arena_test
      src/agx/cuda/agx_ws_moe_l2arena_test.cu)
    target_include_directories(agx_ws_moe_l2arena_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_ws_moe_l2arena_test PRIVATE
      strata_engine strata_kernels strata_core strata_quant CUDA::cudart Threads::Threads)
    set_source_files_properties(src/agx/cuda/agx_ws_moe_l2arena_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;-use_fast_math>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_pf_hc_bn128_sync_test.cu" AND TARGET strata_prefill AND TARGET strata_engine)
    add_executable(agx_pf_hc_bn128_sync_test src/agx/cuda/agx_pf_hc_bn128_sync_test.cu)
    target_include_directories(agx_pf_hc_bn128_sync_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_pf_hc_bn128_sync_test PRIVATE
      strata_prefill strata_engine strata_kernels strata_core strata_quant CUDA::cudart CUDA::cublas Threads::Threads)
    set_source_files_properties(src/agx/cuda/agx_pf_hc_bn128_sync_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_packed_conveyor_64gc_gpu_test.cu" AND TARGET strata_engine)
    add_executable(agx_packed_conveyor_64gc_gpu_test src/agx/cuda/agx_packed_conveyor_64gc_gpu_test.cu)
    target_include_directories(agx_packed_conveyor_64gc_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_packed_conveyor_64gc_gpu_test PRIVATE
      strata_engine strata_kernels strata_core CUDA::cudart Threads::Threads)
    set_source_files_properties(src/agx/cuda/agx_packed_conveyor_64gc_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/agx_moe_ksv3_bn128_v2_gpu_test.cu" AND TARGET strata_engine)
    add_executable(agx_moe_ksv3_bn128_v2_gpu_test src/agx/cuda/agx_moe_ksv3_bn128_v2_gpu_test.cu)
    target_include_directories(agx_moe_ksv3_bn128_v2_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_moe_ksv3_bn128_v2_gpu_test PRIVATE
      strata_engine strata_kernels strata_core strata_quant CUDA::cudart Threads::Threads)
    set_source_files_properties(src/agx/cuda/agx_moe_ksv3_bn128_v2_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()
endif()
