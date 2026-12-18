# C++ / Host Tier 0 white-box tests and sanitizer-labeled CTest entries.
if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA AND TARGET strata_engine)
  set(_strata_cpp_tier0_inc "${CMAKE_CURRENT_LIST_DIR}/../include")

  # 1. P0-1: Parallel stage park & kv_mode=0 -> kv_mode=1 host/extent/device fallback reproducer
  add_executable(conversation_snapshot_stage_park_test
    "${CMAKE_CURRENT_LIST_DIR}/core/conversation_snapshot_stage_park_test.cpp")
  target_include_directories(conversation_snapshot_stage_park_test PRIVATE "${_strata_cpp_tier0_inc}")
  target_link_libraries(conversation_snapshot_stage_park_test PRIVATE strata_engine ${_strata_gpu_runtime_target})
  add_test(NAME conversation_snapshot_stage_park_test COMMAND conversation_snapshot_stage_park_test)
  set_tests_properties(conversation_snapshot_stage_park_test PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 90
    LABELS "tier0;sanitizer"
    ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID;STRATA_PARK_ASYNC=0;STRATA_KV_RESIDENT_MIN=256")
  add_test(NAME conversation_snapshot_stage_park_test_stock_q3s
    COMMAND conversation_snapshot_stage_park_test --stock-q3s)
  set_tests_properties(conversation_snapshot_stage_park_test_stock_q3s PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 90
    LABELS "tier0;sanitizer"
    ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID;STRATA_PARK_ASYNC=1;STRATA_PARALLEL_STAGE_PARK=1;STRATA_PARK_STAGE_POOL=1;STRATA_KV_HOST_LAZY=1;STRATA_KV_STAGE_LAZY=1;STRATA_QSA_IDX_FP16=1;STRATA_KV_RESIDENT_MIN=256")

  # 2. P0-3: CUDA graph upload/sync error propagation vs OOM eviction recovery
  add_executable(verify_graph_upload_error_test
    "${CMAKE_CURRENT_LIST_DIR}/graph/verify_graph_upload_error_test.cpp")
  target_include_directories(verify_graph_upload_error_test PRIVATE "${_strata_cpp_tier0_inc}")
  target_link_libraries(verify_graph_upload_error_test PRIVATE strata_engine ${_strata_gpu_runtime_target})
  add_test(NAME verify_graph_upload_error_test COMMAND verify_graph_upload_error_test)
  set_tests_properties(verify_graph_upload_error_test PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 90
    LABELS "tier0;sanitizer"
    ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID;STRATA_GRAPH_KEY_COLLAPSE=0")
  add_test(NAME verify_graph_upload_error_test_stock_q3s
    COMMAND verify_graph_upload_error_test --stock-q3s)
  set_tests_properties(verify_graph_upload_error_test_stock_q3s PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 90
    LABELS "tier0;sanitizer"
    ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID;STRATA_GRAPH_KEY_COLLAPSE=1;STRATA_GRAPH_S_TIERS=1")

  # 3. MTP alpha stability, stochastic rejection TVD/chi2 & rollback trace
  add_executable(mtp_alpha_stability_trace_test
    "${CMAKE_CURRENT_LIST_DIR}/mtp/mtp_alpha_stability_trace_test.cpp")
  target_include_directories(mtp_alpha_stability_trace_test PRIVATE "${_strata_cpp_tier0_inc}")
  target_link_libraries(mtp_alpha_stability_trace_test PRIVATE strata_engine ${_strata_gpu_runtime_target})
  add_test(NAME mtp_alpha_stability_trace_test COMMAND mtp_alpha_stability_trace_test)
  set_tests_properties(mtp_alpha_stability_trace_test PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 90
    LABELS "tier0;sanitizer"
    ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID;STRATA_MTP_Q4_SHARED=0;STRATA_MTP_PAIR_T2=0;STRATA_MTP_PAIR_T2_COUPLED=0")
  add_test(NAME mtp_alpha_stability_trace_test_stock_q3s
    COMMAND mtp_alpha_stability_trace_test --stock-q3s)
  set_tests_properties(mtp_alpha_stability_trace_test_stock_q3s PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 90
    LABELS "tier0;sanitizer"
    ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID;STRATA_MTP_Q4_SHARED=1;STRATA_MTP_PAIR_T2=1;STRATA_MTP_PAIR_T2_COUPLED=1;STRATA_MTP_FUSED_CHAIN=1;STRATA_SPEC_GUMBEL=1;STRATA_SPEC_COUPLED=1;STRATA_SPEC_PROB=1")

  # 4. PLE O_DIRECT 4 KiB page-straddle, coalescing & EOS/OOB sentinel test
  add_executable(ple_odirect_page_straddle_and_eos_test
    "${CMAKE_CURRENT_LIST_DIR}/ple/ple_odirect_page_straddle_and_eos_test.cpp")
  target_include_directories(ple_odirect_page_straddle_and_eos_test PRIVATE "${_strata_cpp_tier0_inc}" ${_strata_gpu_include_directories})
  target_link_libraries(ple_odirect_page_straddle_and_eos_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME ple_odirect_page_straddle_and_eos_test COMMAND ple_odirect_page_straddle_and_eos_test)
  set_tests_properties(ple_odirect_page_straddle_and_eos_test PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 90
    LABELS "tier0;sanitizer"
    ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID")
  add_test(NAME ple_odirect_page_straddle_and_eos_test_stock_q3s
    COMMAND ple_odirect_page_straddle_and_eos_test --stock-q3s)
  set_tests_properties(ple_odirect_page_straddle_and_eos_test_stock_q3s PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 90
    LABELS "tier0;sanitizer"
    ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID;STRATA_SSD_KEEPALIVE=100")

  # 5. PLE anonymous hugepage RAM backing & persistent gather worker pool parity test
  add_executable(ple_hugepage_pool_test
    "${CMAKE_CURRENT_LIST_DIR}/ple/ple_hugepage_pool_test.cpp")
  target_include_directories(ple_hugepage_pool_test PRIVATE "${_strata_cpp_tier0_inc}" ${_strata_gpu_include_directories})
  target_link_libraries(ple_hugepage_pool_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME ple_hugepage_pool_test COMMAND ple_hugepage_pool_test)
  set_tests_properties(ple_hugepage_pool_test PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 90
    LABELS "tier0;sanitizer"
    ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID")
endif()
