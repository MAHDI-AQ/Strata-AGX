# engine/cmake/agx_lane_c.cmake - Strata-AGX Lane C sidecar & test registration.
#
# Phase 6 integration: add a single line inside engine/cmake/agx_extensions.cmake:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/agx_lane_c.cmake OPTIONAL)
#
# Strictly disjoint from Lanes A/B/D; all targets guarded by STRATA_AGX_EXT_ENABLED
# so non-q4_lite (e.g. flash_next) builds receive 0 bytes / 0 symbols diff.

if(NOT STRATA_AGX_EXT_ENABLED)
  return()
endif()

if(DEFINED _STRATA_AGX_LANE_C_WIRED)
  return()
endif()
set(_STRATA_AGX_LANE_C_WIRED ON)

# Core sidecar translation units (engine/src/agx/core/).
# Guarded with EXISTS and deduplicated against agx_extensions.cmake via list checks
# so Phase 6 cannot accidentally double-compile any TU.
if(TARGET strata_engine)
  get_target_property(_agx_lc_existing strata_engine SOURCES)
  foreach(_src
    src/agx/core/mtp_agx.cpp
    src/agx/core/conv_cache_agx.cpp
    src/agx/core/shared_kv_agx.cpp
  )
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
      if(NOT "${_src}" IN_LIST _agx_lc_existing)
        target_sources(strata_engine PRIVATE "${_src}")
      endif()
    endif()
  endforeach()
endif()

# Program sidecar translation units (engine/src/agx/program/).
if(TARGET strata)
  get_target_property(_agx_lc_prog_existing strata SOURCES)
  foreach(_src
    src/agx/program/generate_badmit_agx.cpp
    src/agx/program/generate_mtp_dist_agx.cpp
    src/agx/program/generate_park_agx.cpp
    src/agx/program/generate_cli_agx.cpp
  )
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
      if(NOT "${_src}" IN_LIST _agx_lc_prog_existing)
        target_sources(strata PRIVATE "${_src}")
      endif()
    endif()
  endforeach()
endif()

# Pure-C++ Lane C sidecar regression test (compiles standalone without CUDA hardware).
if(STRATA_ENABLE_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/agx_lane_c_sidecar_test.cpp")
  add_executable(agx_lane_c_sidecar_test
    tests/core/agx_lane_c_sidecar_test.cpp
    src/agx/core/shared_kv_agx.cpp
    src/agx/core/conv_cache_agx.cpp
    src/agx/core/mtp_agx.cpp
    src/agx/program/generate_badmit_agx.cpp
    src/agx/program/generate_mtp_dist_agx.cpp
    src/agx/program/generate_park_agx.cpp
    src/agx/program/generate_cli_agx.cpp
  )
  target_compile_definitions(agx_lane_c_sidecar_test PRIVATE STRATA_AGX_EXT=1 STRATA_AGX_CPU_ONLY=1)
  target_include_directories(agx_lane_c_sidecar_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  find_package(Threads REQUIRED)
  target_link_libraries(agx_lane_c_sidecar_test PRIVATE Threads::Threads)
  add_test(NAME agx_lane_c_sidecar_test COMMAND agx_lane_c_sidecar_test)
endif()

# Inventory of copied Lane C tests from 977aa8f6c (wired in Phase 6 once Lanes A/B/C
# merge ext_state / shared CUDA dispatch headers).
set(STRATA_AGX_LANE_C_COPIED_TESTS
  tests/core/mtp_group_dist_test.cpp
  tests/core/mtp_t2_batch_parity.cpp
  tests/core/mtp_quad_opt_parity.cpp
  tests/core/shared_kv_prefix_epoch_test.cpp
  tests/core/test_shared_kv_base_pin.cpp
  tests/core/host_alias_kv_restore_test.cpp
  tests/core/kv_host_trim_test.cpp
  tests/core/stream_hydrate_hot_cache_test.cpp
  tests/core/zero_copy_async_park_test.cpp
  tests/core/conversation_snapshot_stage_park_test.cpp
  tests/core/tiered_cache_core_test.cpp
  tests/program/merkle_cursor_and_tail_fuse_test.cpp
  tests/core/batch_group_graphs_ckpt_test.cpp
  tests/core/test_tier0_pinned_async_and_bulk_d2d.cpp
  tests/program/batch_admit_test.cpp
  tests/core/kv_host_fast_init_test.cpp
  tests/core/mtp_pair_t2_test.cpp
  tests/core/mtp_ring_sink_test.cpp
  CACHE INTERNAL "Lane C AGX test files staged from 977aa8f6c"
)
