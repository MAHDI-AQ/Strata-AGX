# cmake/agx_vulcan_vision_dma.cmake - Strata-AGX Fixed-Function TEX/nvJPEG Vision
# Pre-Processor (`STRATA_VISION_TEX_HW=1`) and Dedicated DMA Copy Engine (`STRATA_VULCAN_DMA_CE=1`).
#
# Included optionally from BOTH:
#   1. `engine/cmake/agx_vit_fa2.cmake` (under `strata_vit_own` CUDA builds)
#   2. `engine/cmake/agx_extensions.cmake` (under `STRATA_AGX_EXT_ACTIVE` engine builds)
# Strictly guarded for idempotent inclusion across both build graphs.

set(_agx_vulcan_vd_root "${CMAKE_CURRENT_LIST_DIR}/..")

option(STRATA_AGX_EXT "Enable Strata-AGX sidecar extensions" ON)

# 1. Attach vision-only TEX + dlopen nvJPEG sidecar (`*_vit.cu`) ONLY to `strata_vit_own`.
if(STRATA_AGX_EXT AND TARGET strata_vit_own AND NOT DEFINED _AGX_VULCAN_VISION_TEX_VIT_ADDED)
  set(_AGX_VULCAN_VISION_TEX_VIT_ADDED ON)
  set(_agx_vulcan_vit_src "${_agx_vulcan_vd_root}/src/agx/cuda/vulcan_vision_tex_dma_vit.cu")
  if(EXISTS "${_agx_vulcan_vit_src}")
    target_sources(strata_vit_own PRIVATE "${_agx_vulcan_vit_src}")
    target_include_directories(strata_vit_own PRIVATE "${_agx_vulcan_vd_root}/include")
    target_compile_definitions(strata_vit_own PUBLIC STRATA_AGX_VULCAN_VISION_TEX=1)
    if(UNIX AND NOT APPLE)
      target_link_libraries(strata_vit_own PUBLIC ${CMAKE_DL_LIBS})
    endif()
    message(STATUS "strata-agx: linked Vulcan TEX + dlopen nvJPEG vision sidecar (opt-in STRATA_VISION_TEX_HW=1)")
  endif()
endif()

# 2. Register standalone CPU & CUDA parity/overlap tests inside engine builds.
if(STRATA_BUILD_TESTS AND STRATA_AGX_EXT_ACTIVE AND TARGET strata_kernels AND TARGET strata_core AND NOT DEFINED _AGX_VULCAN_VISION_DMA_TESTS_ADDED)
  set(_AGX_VULCAN_VISION_DMA_TESTS_ADDED ON)

  if(STRATA_BUILD_TESTS AND EXISTS "${_agx_vulcan_vd_root}/src/agx/tests/agx_vulcan_vision_tex_dma_cpu_test.cpp")
    add_executable(agx_vulcan_vision_tex_dma_cpu_test
      "${_agx_vulcan_vd_root}/src/agx/tests/agx_vulcan_vision_tex_dma_cpu_test.cpp"
      "${_agx_vulcan_vd_root}/src/agx/env.cpp")
    target_include_directories(agx_vulcan_vision_tex_dma_cpu_test PRIVATE
      "${_agx_vulcan_vd_root}/include")
    target_compile_features(agx_vulcan_vision_tex_dma_cpu_test PRIVATE cxx_std_17)
    target_link_libraries(agx_vulcan_vision_tex_dma_cpu_test PRIVATE Threads::Threads)
    add_test(NAME agx_vulcan_vision_tex_dma_cpu_test COMMAND agx_vulcan_vision_tex_dma_cpu_test)
    set_tests_properties(agx_vulcan_vision_tex_dma_cpu_test PROPERTIES TIMEOUT 120)
  endif()

  if(EXISTS "${_agx_vulcan_vd_root}/src/agx/tests/agx_vulcan_vision_tex_dma_test.cu")
    set(_vis_own "${_agx_vulcan_vd_root}/../terminal/tools/vision/own")
    set(_vulcan_gpu_test_srcs
      "${_agx_vulcan_vd_root}/src/agx/tests/agx_vulcan_vision_tex_dma_test.cu"
      "${_agx_vulcan_vd_root}/src/agx/cuda/vulcan_vision_tex_dma_vit.cu"
      "${_agx_vulcan_vd_root}/src/agx/cuda/vulcan_vision_tex_dma_agx.cu"
      "${_agx_vulcan_vd_root}/src/agx/core/vulcan_vision_tex_dma_ce_agx.cpp"
      "${_agx_vulcan_vd_root}/src/agx/env.cpp")
    if(EXISTS "${_vis_own}/image_prep.cpp")
      list(APPEND _vulcan_gpu_test_srcs "${_vis_own}/image_prep.cpp" "${_vis_own}/image_resize.cpp")
    endif()
    add_executable(agx_vulcan_vision_tex_dma_test ${_vulcan_gpu_test_srcs})
    target_include_directories(agx_vulcan_vision_tex_dma_test PRIVATE
      "${_agx_vulcan_vd_root}/include"
      "${_vis_own}"
      "${_agx_vulcan_vd_root}/third_party/stb")
    target_compile_definitions(agx_vulcan_vision_tex_dma_test PRIVATE
      STRATA_AGX_VULCAN_VISION_TEX=1)
    target_compile_features(agx_vulcan_vision_tex_dma_test PRIVATE cxx_std_17)
    # Explicitly NO -use_fast_math on TEX prep TU so __fdiv_rn & TEX normalization stay <= 1e-6 exact.
    set_source_files_properties(
      "${_agx_vulcan_vd_root}/src/agx/tests/agx_vulcan_vision_tex_dma_test.cu"
      "${_agx_vulcan_vd_root}/src/agx/cuda/vulcan_vision_tex_dma_vit.cu"
      "${_agx_vulcan_vd_root}/src/agx/cuda/vulcan_vision_tex_dma_agx.cu" PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
    target_link_libraries(agx_vulcan_vision_tex_dma_test PRIVATE
      CUDA::cudart Threads::Threads $<$<PLATFORM_ID:Linux>:${CMAKE_DL_LIBS}>)
  endif()
endif()
