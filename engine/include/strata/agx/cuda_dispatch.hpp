// include/strata/agx/cuda_dispatch.hpp - Clean C++ dispatch declarations for AGX CUDA sidecars.
//
// Each dispatcher returns `true` when an AGX sidecar kernel handled the call, or `false` so the
// upstream callsite falls through seamlessly to its stock path. All dispatchers stub to `false`
// in Phase 1; Lanes A/B wire real implementations under engine/src/agx/cuda/.
#pragma once

#include <cstdint>

namespace strata::agx::cuda {

inline bool try_prefill_e4m3_dm16(void* /*stream*/) { return false; }
inline bool try_gdn_kgrp128_scan(void* /*stream*/) { return false; }
inline bool try_shexp_imma(void* /*stream*/) { return false; }
inline bool try_dense_bm64_topk64(void* /*stream*/) { return false; }
inline bool try_qsa_select_agx(void* /*stream*/) { return false; }
inline bool try_qsa_prompt_attn_agx(void* /*stream*/) { return false; }
inline bool try_qsa_decode_attn_agx(void* /*stream*/) { return false; }
inline bool try_verify_kernels_agx(void* /*stream*/) { return false; }
inline bool try_lora_static_agx(void* /*stream*/) { return false; }
inline bool try_hc_wide_fused_agx(void* /*stream*/) { return false; }

}  // namespace strata::agx::cuda
