# engine/tests/cuda_tier0.cmake - Orphaned CUDA audits & Tier 0 CUDA white-box verification suites.
# Included via engine/tests/CMakeLists.txt when STRATA_BUILD_TESTS=ON.

if(STRATA_ENABLE_CUDA AND STRATA_BUILD_TESTS)
  set(_strata_tier0_inc
    "${CMAKE_CURRENT_LIST_DIR}/../include"
    ${_strata_gpu_include_directories}
  )

  set(_strata_stock_env
    "CUDA_DEVICE_ORDER=PCI_BUS_ID"
    "STRATA_KV_RESIDENT_MIN=256"
    "STRATA_GDN_TC=1"
    "STRATA_GDN_CONVL2=2"
    "STRATA_QSA_IDX_FP16=1"
    "STRATA_ATTN_NOSPLIT_MIN_CHUNKS=64"
    "STRATA_QSA_ATTN_FAST=1"
    "STRATA_ATTN_MERGE_V2=1"
    "STRATA_QSA_ROWS=1"
    "STRATA_QSA_ROWS_RUNS=1"
    "STRATA_QSA_HALVE_SM89=1"
    "STRATA_MTP_Q4_SHARED=1"
    "STRATA_MTP_PAIR_T2=1"
    "STRATA_MTP_PAIR_T2_COUPLED=1"
    "STRATA_MTP_FUSED_CHAIN=1"
    "STRATA_SAMPLER_BATCH_ROWS=1"
    "STRATA_SPEC_GUMBEL=1"
    "STRATA_ZERO_DRAM_SAMPLER=0"
    "STRATA_LM_HEAD_FP8_FAST=1"
    "STRATA_PF_FUSED=1"
    "STRATA_PF_FUSED_NT=256"
    "STRATA_PF_FUSED_PER_FORMAT_OCC=1"
    "STRATA_GRAPH_KEY_COLLAPSE=1"
  )

  set(_strata_base_env
    "CUDA_DEVICE_ORDER=PCI_BUS_ID"
    "STRATA_KV_RESIDENT_MIN=256"
    "STRATA_GDN_TC=0"
    "STRATA_QSA_IDX_FP16=0"
    "STRATA_QSA_ATTN_FAST=0"
    "STRATA_ATTN_MERGE_V2=0"
    "STRATA_QSA_ROWS=0"
    "STRATA_QSA_HALVE_SM89=0"
    "STRATA_MTP_Q4_SHARED=0"
    "STRATA_MTP_PAIR_T2=0"
    "STRATA_MTP_PAIR_T2_COUPLED=0"
    "STRATA_SAMPLER_BATCH_ROWS=0"
    "STRATA_SPEC_GUMBEL=0"
    "STRATA_ZERO_DRAM_SAMPLER=0"
    "STRATA_LM_HEAD_FP8_FAST=0"
    "STRATA_PF_FUSED_NT=0"
    "STRATA_PF_FUSED_PER_FORMAT_OCC=0"
    "STRATA_GRAPH_KEY_COLLAPSE=0"
  )

  function(strata_add_cuda_tier0_exe target src)
    add_executable(${target} "${CMAKE_CURRENT_LIST_DIR}/${src}")
    target_include_directories(${target} PRIVATE ${_strata_tier0_inc})
    target_link_libraries(${target} PRIVATE ${ARGN} ${_strata_gpu_runtime_target})
    set_target_properties(${target} PROPERTIES
      CUDA_ARCHITECTURES "86;89"
      CUDA_STANDARD 17
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endfunction()

  function(strata_register_cuda_tier0_pair target)
    add_test(NAME ${target}_baseline COMMAND ${target} --mode=baseline)
    set_tests_properties(${target}_baseline PROPERTIES
      ENVIRONMENT "${_strata_base_env}"
      LABELS "tier0;sanitizer"
      SKIP_RETURN_CODE 77
      TIMEOUT 90
    )
    add_test(NAME ${target}_stock_flags COMMAND ${target} --mode=stock)
    set_tests_properties(${target}_stock_flags PROPERTIES
      ENVIRONMENT "${_strata_stock_env}"
      LABELS "tier0;sanitizer"
      SKIP_RETURN_CODE 77
      TIMEOUT 90
    )
  endfunction()

  # 1. Orphaned CUDA adversarial & attention audit suites
  strata_add_cuda_tier0_exe(test_qsa_sm89_attention_audit
    test_qsa_sm89_attention_audit.cu
    strata_kernels
  )
  add_test(NAME test_qsa_sm89_attention_audit COMMAND test_qsa_sm89_attention_audit --no-bench)
  set_tests_properties(test_qsa_sm89_attention_audit PROPERTIES
    ENVIRONMENT "${_strata_stock_env}"
    LABELS "tier0;sanitizer"
    SKIP_RETURN_CODE 77
    TIMEOUT 90
  )

  if(STRATA_ENABLE_ADA_FP8)
    strata_add_cuda_tier0_exe(test_zero_dram_gumbel_sampler_adversarial
      test_zero_dram_gumbel_sampler_adversarial.cu
    )
    add_test(NAME test_zero_dram_gumbel_sampler_adversarial COMMAND test_zero_dram_gumbel_sampler_adversarial 0)
    set_tests_properties(test_zero_dram_gumbel_sampler_adversarial PROPERTIES
      ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID"
      LABELS "tier0;sanitizer"
      SKIP_RETURN_CODE 77
      TIMEOUT 90
    )
  endif()

  # 2. Seven CUDA Tier 0 subsystem white-box test suites (baseline flag=0 + stock-q3-s flags)
  strata_add_cuda_tier0_exe(gdn_tier0_parity_and_decay_test
    gdn/gdn_tier0_parity_and_decay_test.cu
    strata_prefill strata_kernels
  )
  strata_register_cuda_tier0_pair(gdn_tier0_parity_and_decay_test)

  strata_add_cuda_tier0_exe(qsa_tier0_oracle_and_split_test
    qsa/qsa_tier0_oracle_and_split_test.cu
    strata_kernels
  )
  strata_register_cuda_tier0_pair(qsa_tier0_oracle_and_split_test)

  strata_add_cuda_tier0_exe(qsa_idx_fp8_parity
    qsa/qsa_idx_fp8_parity.cu
    strata_engine strata_core strata_kernels strata_kernels_cpu strata_artifact
  )
  target_sources(qsa_idx_fp8_parity PRIVATE "${CMAKE_CURRENT_LIST_DIR}/qsa/qsa_idx_fp8_snapshot_helper.cpp")
  add_test(NAME qsa_idx_fp8_parity COMMAND qsa_idx_fp8_parity)
  set_tests_properties(qsa_idx_fp8_parity PROPERTIES
    ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID"
    LABELS "tier0;sanitizer"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
  )
  add_test(NAME qsa_idx_fp8_parity_q32_tp COMMAND qsa_idx_fp8_parity)
  set_tests_properties(qsa_idx_fp8_parity_q32_tp PROPERTIES
    ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID;STRATA_QSA_IDX_FP8=1;STRATA_QWEN4_QSA_IDX_Q32=1;STRATA_SELECT_TWO_PASS=1;STRATA_QWEN4_QSA_TPSCORE_FP16_TC=1"
    LABELS "tier0;sanitizer"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
  )

  strata_add_cuda_tier0_exe(mtp_stochastic_tvd_and_rollback_test
    mtp/mtp_stochastic_tvd_and_rollback_test.cu
    strata_spec strata_engine strata_core strata_kernels strata_kernels_cpu strata_artifact
  )
  strata_register_cuda_tier0_pair(mtp_stochastic_tvd_and_rollback_test)

  strata_add_cuda_tier0_exe(sampler_batch_invariance_and_adversarial_test
    sampler/sampler_batch_invariance_and_adversarial_test.cu
    strata_engine strata_core strata_kernels strata_kernels_cpu strata_artifact
  )
  strata_register_cuda_tier0_pair(sampler_batch_invariance_and_adversarial_test)

  strata_add_cuda_tier0_exe(moe_tie_and_denorm_combine_test
    moe/moe_tie_and_denorm_combine_test.cu
    strata_prefill strata_kernels
  )
  if(TARGET ggml-base)
    target_link_libraries(moe_tie_and_denorm_combine_test PRIVATE ggml-base)
  endif()
  strata_register_cuda_tier0_pair(moe_tie_and_denorm_combine_test)

  strata_add_cuda_tier0_exe(quant_adversarial_and_cublaslt_align_test
    quant/quant_adversarial_and_cublaslt_align_test.cu
    strata_prefill strata_kernels CUDA::cublasLt
  )
  if(TARGET strata_quant)
    target_link_libraries(quant_adversarial_and_cublaslt_align_test PRIVATE strata_quant)
  endif()
  strata_register_cuda_tier0_pair(quant_adversarial_and_cublaslt_align_test)

  strata_add_cuda_tier0_exe(cuda_graph_shape_switch_and_eviction_test
    graph/cuda_graph_shape_switch_and_eviction_test.cu
    strata_engine strata_core strata_kernels strata_kernels_cpu strata_artifact
  )
  strata_register_cuda_tier0_pair(cuda_graph_shape_switch_and_eviction_test)
endif()
