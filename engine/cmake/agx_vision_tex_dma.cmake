# cmake/agx_vision_tex_dma.cmake - Strata-AGX Fixed-Function TEX/nvJPEG Vision
# Pre-Processor (`STRATA_VISION_TEX_HW=1`) and Dedicated DMA Copy Engine (`STRATA_VISION_DMA_CE=1`).
#
# Included optionally from BOTH:
#   1. `engine/cmake/agx_vit_fa2.cmake` (under `strata_vit_own` CUDA builds)
#   2. `engine/cmake/agx_extensions.cmake` (under `STRATA_AGX_EXT_ACTIVE` engine builds)
# Strictly guarded for idempotent inclusion across both build graphs.

set(_agx_vision_dma_root "${CMAKE_CURRENT_LIST_DIR}/..")

# 1. Attach vision-only TEX + dlopen nvJPEG sidecar (`*_vit.cu`) ONLY to `strata_vit_own`.
if(TARGET strata_vit_own AND NOT DEFINED _AGX_VISION_TEX_VIT_ADDED)
  set(_AGX_VISION_TEX_VIT_ADDED ON)
  set(_agx_vision_tex_vit_src "${_agx_vision_dma_root}/src/agx/cuda/vision_tex_prep_vit.cu")
  if(EXISTS "${_agx_vision_tex_vit_src}")
    target_sources(strata_vit_own PRIVATE "${_agx_vision_tex_vit_src}")
    target_include_directories(strata_vit_own PRIVATE "${_agx_vision_dma_root}/include")
    target_compile_definitions(strata_vit_own PUBLIC STRATA_AGX_VISION_TEX_HW=1)
    if(UNIX AND NOT APPLE)
      target_link_libraries(strata_vit_own PUBLIC ${CMAKE_DL_LIBS})
    endif()
    message(STATUS "strata-agx: linked Hardware TEX + dlopen nvJPEG vision sidecar (opt-in STRATA_VISION_TEX_HW=1)")
  endif()
endif()

# 2. Register standalone CPU & CUDA parity/overlap tests inside engine builds.
if(STRATA_AGX_EXT_ACTIVE AND TARGET strata_kernels AND TARGET strata_core AND NOT DEFINED _AGX_VISION_TEX_DMA_TESTS_ADDED)
  set(_AGX_VISION_TEX_DMA_TESTS_ADDED ON)

  if(STRATA_BUILD_TESTS AND EXISTS "${_agx_vision_dma_root}/src/agx/tests/agx_vision_tex_dma_cpu_test.cpp")
    add_executable(agx_vision_tex_dma_cpu_test
      "${_agx_vision_dma_root}/src/agx/tests/agx_vision_tex_dma_cpu_test.cpp"
      "${_agx_vision_dma_root}/src/agx/env.cpp")
    target_include_directories(agx_vision_tex_dma_cpu_test PRIVATE
      "${_agx_vision_dma_root}/include")
    target_compile_features(agx_vision_tex_dma_cpu_test PRIVATE cxx_std_17)
    target_link_libraries(agx_vision_tex_dma_cpu_test PRIVATE Threads::Threads)
    add_test(NAME agx_vision_tex_dma_cpu_test COMMAND agx_vision_tex_dma_cpu_test)
    set_tests_properties(agx_vision_tex_dma_cpu_test PROPERTIES TIMEOUT 120)
  endif()

  if(EXISTS "${_agx_vision_dma_root}/src/agx/tests/agx_vision_tex_dma_gpu_test.cu")
    set(_vis_own "${_agx_vision_dma_root}/../terminal/tools/vision/own")
    set(_agx_vision_dma_gpu_test_srcs
      "${_agx_vision_dma_root}/src/agx/tests/agx_vision_tex_dma_gpu_test.cu"
      "${_agx_vision_dma_root}/src/agx/cuda/vision_tex_prep_vit.cu"
      "${_agx_vision_dma_root}/src/agx/cuda/vision_tex_dma_agx.cu"
      "${_agx_vision_dma_root}/src/agx/core/dma_ce_router_agx.cpp"
      "${_agx_vision_dma_root}/src/agx/env.cpp")
    if(EXISTS "${_vis_own}/image_prep.cpp")
      list(APPEND _agx_vision_dma_gpu_test_srcs "${_vis_own}/image_prep.cpp" "${_vis_own}/image_resize.cpp")
    endif()
    add_executable(agx_vision_tex_dma_gpu_test ${_agx_vision_dma_gpu_test_srcs})
    target_include_directories(agx_vision_tex_dma_gpu_test PRIVATE
      "${_agx_vision_dma_root}/include"
      "${_vis_own}"
      "${_agx_vision_dma_root}/third_party/stb")
    target_compile_definitions(agx_vision_tex_dma_gpu_test PRIVATE
      STRATA_AGX_VISION_TEX_HW=1)
    target_compile_features(agx_vision_tex_dma_gpu_test PRIVATE cxx_std_17)
    # Explicitly NO -use_fast_math on TEX prep TU so __fdiv_rn & TEX normalization stay <= 1e-6 exact.
    set_source_files_properties(
      "${_agx_vision_dma_root}/src/agx/tests/agx_vision_tex_dma_gpu_test.cu"
      "${_agx_vision_dma_root}/src/agx/cuda/vision_tex_prep_vit.cu"
      "${_agx_vision_dma_root}/src/agx/cuda/vision_tex_dma_agx.cu" PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
    target_link_libraries(agx_vision_tex_dma_gpu_test PRIVATE
      CUDA::cudart Threads::Threads $<$<PLATFORM_ID:Linux>:${CMAKE_DL_LIBS}>)
  endif()
endif()
