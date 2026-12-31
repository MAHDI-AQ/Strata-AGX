# cmake/agx_extensions.cmake - Strata-AGX self-contained sidecar build registration.
#
# Included twice (1-line OPTIONAL hooks):
#   1. From engine/CMakeLists.txt (before strata_gpu_engine()): sets STRATA_AGX_EXT option and
#      compile definition strictly fenced to STRATA_GEOMETRY == "q4_lite" + native NVIDIA CUDA.
#   2. From engine/cmake/strata_gpu_engine.cmake (end of strata_gpu_engine()): attaches
#      src/agx/{env.cpp,core/*_agx.cpp,program/*_agx.cpp,cuda/*_agx.cu} to the GPU engine targets.
#
# Zero-symbol diff invariant: flash_next, glimmer, dsv41, nemochonk, HIP, Metal, SYCL, and CPU-only
# presets never define STRATA_AGX_EXT and never compile any src/agx/* translation units.

if(NOT DEFINED _STRATA_AGX_STAGE1_DONE)
  set(_STRATA_AGX_STAGE1_DONE ON)
  option(STRATA_AGX_EXT "Enable Strata-AGX sidecar extensions (q4_lite native CUDA only)" ON)
  option(STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS
    "Build 0-caller experimental CUDA sidecar TUs (kv_turboquant, batch_meta_kernels, qsa_select)" OFF)
  set(STRATA_AGX_EXT_ACTIVE OFF)
  if(STRATA_AGX_EXT
     AND NOT STRATA_GEOMETRY_FILE
     AND STRATA_GEOMETRY STREQUAL "q4_lite"
     AND STRATA_ENABLE_CUDA
     AND NOT STRATA_ENABLE_HIP
     AND NOT STRATA_HIP_GFX906)
    set(STRATA_AGX_EXT_ACTIVE ON)
    add_compile_definitions(STRATA_AGX_EXT=1)
    if(STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS)
      add_compile_definitions(STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS=1)
    endif()
    message(STATUS "strata-agx: sidecar extensions enabled (STRATA_AGX_EXT=1, geometry=q4_lite, CUDA, experimental=${STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS})")
  else()
    message(STATUS "strata-agx: sidecar extensions inactive (geometry=${STRATA_GEOMETRY}, CUDA=${STRATA_ENABLE_CUDA}, AGX_EXT=${STRATA_AGX_EXT})")
  endif()
  return()
endif()

if(NOT STRATA_AGX_EXT_ACTIVE)
  return()
endif()

if(DEFINED _STRATA_AGX_STAGE2_DONE)
  return()
endif()
set(_STRATA_AGX_STAGE2_DONE ON)

# ---- Host C++ sidecar sources (owned by sidecar-core) ----
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/env.cpp" AND TARGET strata_core)
  target_sources(strata_core PRIVATE src/agx/env.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/core/mrope_decoupled_agx.cpp" AND TARGET strata_core)
  target_sources(strata_core PRIVATE src/agx/core/mrope_decoupled_agx.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/core/tp4_head_epilogue_bcast_agx.cpp" AND TARGET strata_core)
  target_sources(strata_core PRIVATE src/agx/core/tp4_head_epilogue_bcast_agx.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/core/l2_hot_arena_agx.cpp" AND TARGET strata_core)
  target_sources(strata_core PRIVATE src/agx/core/l2_hot_arena_agx.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/core/device_profile_agx.cpp" AND TARGET strata_core)
  target_sources(strata_core PRIVATE src/agx/core/device_profile_agx.cpp)
endif()

file(GLOB _strata_agx_core_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/core/*_agx.cpp")
list(SORT _strata_agx_core_sources)

set(_strata_agx_engine_sources)
set(_strata_agx_prefill_cpp_sources)
set(_strata_agx_kernels_cpp_sources)
foreach(_src IN LISTS _strata_agx_core_sources)
  get_filename_component(_fname "${_src}" NAME)
  if(_fname STREQUAL "mrope_decoupled_agx.cpp" OR _fname STREQUAL "tp4_head_epilogue_bcast_agx.cpp" OR _fname STREQUAL "l2_hot_arena_agx.cpp" OR _fname STREQUAL "device_profile_agx.cpp")
    # Already linked into strata_core so strata_kernels & standalone CUDA tests resolve it cleanly.
  elseif(_fname MATCHES "^(prefill|lm_prefill|pf_p2p_pieced_dma_ce).*_agx\\.cpp$")
    list(APPEND _strata_agx_prefill_cpp_sources "${_src}")
  elseif(_fname STREQUAL "vulcan_sparsity_mtp24_agx.cpp")
    list(APPEND _strata_agx_kernels_cpp_sources "${_src}")
  else()
    list(APPEND _strata_agx_engine_sources "${_src}")
  endif()
endforeach()

if(_strata_agx_kernels_cpp_sources AND TARGET strata_kernels)
  target_sources(strata_kernels PRIVATE ${_strata_agx_kernels_cpp_sources})
endif()
if(_strata_agx_engine_sources AND TARGET strata_engine)
  target_sources(strata_engine PRIVATE ${_strata_agx_engine_sources})
endif()
if(_strata_agx_prefill_cpp_sources AND TARGET strata_prefill)
  target_sources(strata_prefill PRIVATE ${_strata_agx_prefill_cpp_sources})
endif()

file(GLOB _strata_agx_program_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/program/*_agx.cpp")
list(SORT _strata_agx_program_sources)
if(_strata_agx_program_sources AND TARGET strata)
  target_sources(strata PRIVATE ${_strata_agx_program_sources})
endif()

# ---- Standalone -rdc=false CUDA sidecar TUs (owned by sidecar-kernels) ----
file(GLOB _strata_agx_cuda_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/agx/cuda/*_agx.cu")
list(SORT _strata_agx_cuda_sources)

set(_strata_agx_cuda_kernels)
set(_strata_agx_cuda_kernels_fastmath)
set(_strata_agx_cuda_prefill)
set(_strata_agx_cuda_excluded 0)
foreach(_cu IN LISTS _strata_agx_cuda_sources)
  get_filename_component(_fname "${_cu}" NAME)
  # vit_fa2_hd72_agx.cu is built exclusively by engine/cmake/agx_vit_fa2.cmake for strata_vit_own
  # (eliminates duplicate compilation in strata_kernels while preserving strata-vision).
  if(_fname STREQUAL "vit_fa2_hd72_agx.cu")
    math(EXPR _strata_agx_cuda_excluded "${_strata_agx_cuda_excluded} + 1")
    continue()
  endif()
  # Gate the 3 verified 0-caller experimental CUDA TUs behind STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS=OFF.
  if(NOT STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS AND
     (_fname STREQUAL "kv_turboquant_agx.cu" OR
      _fname STREQUAL "batch_meta_kernels_agx.cu" OR
      _fname STREQUAL "qsa_select_agx.cu"))
    math(EXPR _strata_agx_cuda_excluded "${_strata_agx_cuda_excluded} + 1")
    continue()
  endif()
  if(_fname MATCHES "^(moe_prefill_.*|qsa_indexer_tc_zeroshadow|ple_postops_fast|dec_p2p_direct)_agx\\.cu$")
    list(APPEND _strata_agx_cuda_kernels_fastmath "${_cu}")
  elseif(_fname MATCHES "^(gemm_fp8_|prefill_).*_agx\\.cu$")
    list(APPEND _strata_agx_cuda_prefill "${_cu}")
  else()
    list(APPEND _strata_agx_cuda_kernels "${_cu}")
  endif()
endforeach()

if(_strata_agx_cuda_kernels AND TARGET strata_kernels)
  target_sources(strata_kernels PRIVATE ${_strata_agx_cuda_kernels})
  target_include_directories(strata_kernels PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
  set_source_files_properties(${_strata_agx_cuda_kernels} PROPERTIES
    COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
endif()

if(_strata_agx_cuda_kernels_fastmath AND TARGET strata_kernels)
  target_sources(strata_kernels PRIVATE ${_strata_agx_cuda_kernels_fastmath})
  target_include_directories(strata_kernels PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
  set_source_files_properties(${_strata_agx_cuda_kernels_fastmath} PROPERTIES
    COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;-use_fast_math>")
endif()

if(_strata_agx_cuda_prefill AND TARGET strata_prefill)
  target_sources(strata_prefill PRIVATE ${_strata_agx_cuda_prefill})
  target_include_directories(strata_prefill PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
  set_source_files_properties(${_strata_agx_cuda_prefill} PROPERTIES
    COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;-use_fast_math>")
endif()

# Link CUDA::cublasLt into AGX sidecar targets on CUDA 12.x+ so 0-ULP cuBLASLt BF16 GEMMs
# (hc_strip_lt_agx.cu, gdn_inproj_cat2_agx.cu) are available on sm_86/sm_89 even below CUDA 12.8 MXFP8.
if(TARGET CUDA::cublasLt)
  if(TARGET strata_kernels)
    target_link_libraries(strata_kernels PUBLIC CUDA::cublasLt)
    target_compile_definitions(strata_kernels PUBLIC STRATA_AGX_CUBLASLT=1)
  endif()
  if(TARGET strata_prefill)
    target_link_libraries(strata_prefill PUBLIC CUDA::cublasLt)
    target_compile_definitions(strata_prefill PUBLIC STRATA_AGX_CUBLASLT=1)
  endif()
endif()

# Ensure strata_pf_own resolves AGX kernel symbols from strata_kernels in production builds too
# (must stay outside STRATA_BUILD_TESTS so -DSTRATA_BUILD_TESTS=OFF links cleanly).
function(_strata_agx_link_pf_own_to_kernels)
  if(TARGET strata_pf_own AND TARGET strata_kernels)
    target_link_libraries(strata_pf_own PUBLIC strata_kernels)
  endif()
endfunction()
cmake_language(DEFER CALL _strata_agx_link_pf_own_to_kernels)

# Optional per-lane / kernel test extensions (owned by sidecar-kernels / sidecar-core)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/agx_cuda_tests.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/agx_core_tests.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/agx_vulcan_sparsity.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/agx_vulcan_sfu_ldc.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/agx_vulcan_vision_dma.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/agx_arch_perf_tests.cmake OPTIONAL)

list(LENGTH _strata_agx_core_sources _n_core)
list(LENGTH _strata_agx_program_sources _n_prog)
list(LENGTH _strata_agx_cuda_sources _n_cuda)
message(STATUS "strata-agx: registered ${_n_core} core, ${_n_prog} program, ${_n_cuda} CUDA sidecar TUs")
