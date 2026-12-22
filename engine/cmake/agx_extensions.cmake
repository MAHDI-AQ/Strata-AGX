# engine/cmake/agx_extensions.cmake - Zero-conflict Strata-AGX sidecar build registration.
#
# Included twice via 1-line OPTIONAL includes:
#   1) engine/CMakeLists.txt (right after strata_geometry.cmake): sets STRATA_AGX_EXT_ENABLED and
#      defines STRATA_AGX_EXT=1 strictly under the exact STRATA_Q4_OPT condition so flash_next has
#      0-byte / 0-symbol diff.
#   2) engine/cmake/strata_gpu_engine.cmake (after strata targets are declared): registers sidecar
#      sources from engine/src/agx/ onto the engine libraries without editing upstream source lists.

if(NOT DEFINED _STRATA_AGX_EXT_CONFIGURED)
  set(_STRATA_AGX_EXT_CONFIGURED ON)
  set(STRATA_AGX_EXT_ENABLED OFF)
  if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite" AND (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP))
    set(STRATA_AGX_EXT_ENABLED ON)
    add_compile_definitions(STRATA_AGX_EXT=1)
    message(STATUS "strata-agx: sidecar extensions enabled (STRATA_AGX_EXT=1; q4_lite only)")
  endif()
endif()

if(STRATA_AGX_EXT_ENABLED AND NOT DEFINED _STRATA_AGX_TARGETS_WIRED AND TARGET strata_engine)
  set(_STRATA_AGX_TARGETS_WIRED ON)
  # Core host-side AGX environment / Ruling 4 defaults filter.
  target_sources(strata_engine PRIVATE src/agx/env.cpp)

  # Per-lane sidecar registrations (each deduplicates safely and guards on STRATA_AGX_EXT_ENABLED).
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/agx_lane_a.cmake OPTIONAL)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/agx_lane_b.cmake OPTIONAL)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/agx_lane_c.cmake OPTIONAL)
  # Ensure strata_pf_own receives Lane A MoE sidecars even when declared after strata_gpu_engine.cmake.
  if(NOT DEFINED _STRATA_AGX_LANE_A_PF_OWN_WIRED)
    cmake_language(DEFER DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" CALL include "${CMAKE_CURRENT_SOURCE_DIR}/cmake/agx_lane_a.cmake" OPTIONAL)
  endif()

  # Fallback registration for any extra sidecars not explicitly claimed by a lane cmake file.
  set(_agx_core_sources
    src/agx/core/verify_agx.cpp
    src/agx/core/mtp_agx.cpp
    src/agx/core/layer_agx.cpp
    src/agx/core/conv_cache_agx.cpp
    src/agx/core/shared_kv_agx.cpp
    src/agx/core/native_head_ple_agx.cpp
  )
  get_target_property(_agx_eng_existing strata_engine SOURCES)
  foreach(_src ${_agx_core_sources})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
      if(NOT _agx_eng_existing OR NOT "${_src}" IN_LIST _agx_eng_existing)
        target_sources(strata_engine PRIVATE "${_src}")
      endif()
    endif()
  endforeach()

  # Lane A owns src/agx/core/prefill_agx.cpp and its 5 CUDA sidecar TUs
  # (linked strictly into strata_pf_own / strata_prefill, NEVER strata_kernels).
  if(TARGET strata_prefill AND NOT DEFINED _STRATA_AGX_LANE_A_PREFILL_WIRED AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/core/prefill_agx.cpp")
    target_sources(strata_prefill PRIVATE src/agx/core/prefill_agx.cpp)
  endif()

  if(TARGET strata_kernels AND STRATA_ENABLE_CUDA)
    set(_agx_lane_a_cuda_exclude
      "src/agx/cuda/moe_prefill_dm16_agx.cu"
      "src/agx/cuda/moe_prefill_i8_2cta_agx.cu"
      "src/agx/cuda/gemm_fp8_e4m3_agx.cu"
      "src/agx/cuda/gdn_kgrp128_agx.cu"
      "src/agx/cuda/hc_wide_fused_agx.cu"
      "src/agx/cuda/handoff_bf16_agx.cu"
    )
    file(GLOB _agx_cuda_sources RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/*.cu")
    list(REMOVE_ITEM _agx_cuda_sources ${_agx_lane_a_cuda_exclude})
    list(SORT _agx_cuda_sources)
    get_target_property(_agx_kern_existing strata_kernels SOURCES)
    foreach(_src ${_agx_cuda_sources})
      if(NOT _agx_kern_existing OR NOT "${_src}" IN_LIST _agx_kern_existing)
        target_sources(strata_kernels PRIVATE "${_src}")
      endif()
    endforeach()
  endif()

  if(TARGET strata)
    file(GLOB _agx_prog_sources RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/program/*.cpp")
    list(SORT _agx_prog_sources)
    get_target_property(_agx_prog_existing strata SOURCES)
    foreach(_src ${_agx_prog_sources})
      if(NOT _agx_prog_existing OR NOT "${_src}" IN_LIST _agx_prog_existing)
        target_sources(strata PRIVATE "${_src}")
      endif()
    endforeach()
  endif()
endif()
