# cmake/agx_vulcan_sparsity.cmake - Dormant Tensor-Core Silicon Modes
# (STRATA_MTP_24_SPARSE, STRATA_QSA_COARSE_S4, STRATA_VIT_FP8_TC).
#
# Included optionally from BOTH:
#   1. engine/cmake/agx_vit_fa2.cmake (inside standalone `strata_vit_own` CUDA builds)
#   2. engine/cmake/agx_extensions.cmake (inside main `q4_lite` CUDA engine builds)

set(_vulcan_sp_engine_root "${CMAKE_CURRENT_LIST_DIR}/..")

option(STRATA_AGX_EXT "Enable Strata-AGX sidecar extensions" ON)

# ---- 1. Vision Tower (`strata_vit_own`) AD102 FP8 E4M3 Sidecar (`*_vit.cu`) ----
if(STRATA_AGX_EXT AND TARGET strata_vit_own AND NOT DEFINED _AGX_VULCAN_SPARSITY_VIT_ADDED)
  set(_AGX_VULCAN_SPARSITY_VIT_ADDED TRUE)
  set(_vulcan_vit_fp8_src "${_vulcan_sp_engine_root}/src/agx/cuda/vulcan_sparsity_vit_fp8_vit.cu")
  if(EXISTS "${_vulcan_vit_fp8_src}")
    target_sources(strata_vit_own PRIVATE "${_vulcan_vit_fp8_src}")
    target_include_directories(strata_vit_own PRIVATE "${_vulcan_sp_engine_root}/include")
    target_compile_definitions(strata_vit_own PUBLIC STRATA_AGX_VULCAN_VIT_FP8=1)
    if(TARGET CUDA::cublasLt)
      target_link_libraries(strata_vit_own PUBLIC CUDA::cublasLt)
    endif()
    message(STATUS "strata-agx: linked AD102 ViT FP8 E4M3 TC sidecar (opt-in STRATA_VIT_FP8_TC=1|2|3)")
  endif()
endif()

# ---- 2. Main Engine Sparsity Unit & Real-Silicon GPU Test Targets ----
if(STRATA_BUILD_TESTS AND STRATA_AGX_EXT_ACTIVE AND TARGET strata_kernels AND TARGET strata_core AND NOT DEFINED _AGX_VULCAN_SPARSITY_TESTS_ADDED)
  set(_AGX_VULCAN_SPARSITY_TESTS_ADDED TRUE)
  if(EXISTS "${_vulcan_sp_engine_root}/src/agx/tests/agx_vulcan_sparsity_test.cpp")
    add_executable(agx_vulcan_sparsity_test
      "${_vulcan_sp_engine_root}/src/agx/tests/agx_vulcan_sparsity_test.cpp"
      "${_vulcan_sp_engine_root}/src/agx/core/vulcan_sparsity_mtp24_agx.cpp"
    )
    target_include_directories(agx_vulcan_sparsity_test PRIVATE
      "${_vulcan_sp_engine_root}/include"
      "${_vulcan_sp_engine_root}/third_party/ggml")
    target_compile_features(agx_vulcan_sparsity_test PRIVATE cxx_std_20)
    target_link_libraries(agx_vulcan_sparsity_test PRIVATE strata_core Threads::Threads)
    if(STRATA_BUILD_TESTS)
      add_test(NAME agx_vulcan_sparsity_test COMMAND agx_vulcan_sparsity_test)
      set_tests_properties(agx_vulcan_sparsity_test PROPERTIES TIMEOUT 120)
    endif()
  endif()

  if(EXISTS "${_vulcan_sp_engine_root}/src/agx/tests/agx_vulcan_sparsity_gpu_test.cu")
    add_executable(agx_vulcan_sparsity_gpu_test
      "${_vulcan_sp_engine_root}/src/agx/tests/agx_vulcan_sparsity_gpu_test.cu"
      "${_vulcan_sp_engine_root}/src/agx/cuda/vulcan_sparsity_vit_fp8_vit.cu"
    )
    target_include_directories(agx_vulcan_sparsity_gpu_test PRIVATE
      "${_vulcan_sp_engine_root}/include"
      "${_vulcan_sp_engine_root}/third_party/ggml")
    target_compile_definitions(agx_vulcan_sparsity_gpu_test PRIVATE STRATA_AGX_VULCAN_VIT_FP8=1)
    target_link_libraries(agx_vulcan_sparsity_gpu_test PRIVATE
      strata_kernels strata_core strata_quant CUDA::cudart CUDA::cublas CUDA::cublasLt Threads::Threads)
    set_source_files_properties(
      "${_vulcan_sp_engine_root}/src/agx/tests/agx_vulcan_sparsity_gpu_test.cu"
      "${_vulcan_sp_engine_root}/src/agx/cuda/vulcan_sparsity_vit_fp8_vit.cu" PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()
endif()
