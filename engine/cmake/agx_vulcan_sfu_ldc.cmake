# cmake/agx_vulcan_sfu_ldc.cmake - SM datapath (Triple-Pipe SASS / SFU / LDC / Split-L2) test targets.
# Included optionally from engine/cmake/agx_extensions.cmake when STRATA_AGX_EXT_ACTIVE is ON.

if(STRATA_AGX_EXT_ACTIVE)
  # 1. Offline CPU unit test (zero GPU dependency, runs under CUDA_VISIBLE_DEVICES="")
  if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_vulcan_sfu_ldc_test.cpp")
    add_executable(agx_vulcan_sfu_ldc_test
      src/agx/tests/agx_vulcan_sfu_ldc_test.cpp
      src/agx/env.cpp)
    target_include_directories(agx_vulcan_sfu_ldc_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(agx_vulcan_sfu_ldc_test PRIVATE cxx_std_17)
    target_link_libraries(agx_vulcan_sfu_ldc_test PRIVATE Threads::Threads)
    add_test(NAME agx_vulcan_sfu_ldc_test COMMAND agx_vulcan_sfu_ldc_test)
    set_tests_properties(agx_vulcan_sfu_ldc_test PROPERTIES TIMEOUT 120)
  endif()

  # 2. Live CUDA GPU parity, odd-tail dual-canary, 128K GDN drift, & Cold-L2 ABBA benchmark test
  if(STRATA_BUILD_TESTS AND TARGET strata_kernels AND TARGET strata_core AND
     EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/tests/agx_vulcan_sfu_ldc_gpu_test.cu")
    add_executable(agx_vulcan_sfu_ldc_gpu_test
      src/agx/tests/agx_vulcan_sfu_ldc_gpu_test.cu
      src/agx/core/vulcan_sfu_ldc_l2_policy_agx.cpp)
    target_include_directories(agx_vulcan_sfu_ldc_gpu_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
    target_link_libraries(agx_vulcan_sfu_ldc_gpu_test PRIVATE
      strata_kernels strata_core CUDA::cudart Threads::Threads)
    # Compiled strictly WITHOUT -use_fast_math (explicit inline PTX MUFU.EX2/TANH only).
    set_source_files_properties(src/agx/tests/agx_vulcan_sfu_ldc_gpu_test.cu PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
  endif()
endif()
