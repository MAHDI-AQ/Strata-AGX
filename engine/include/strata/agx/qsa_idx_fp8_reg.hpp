// include/strata/agx/qsa_idx_fp8_reg.hpp - Host-side registry for co-paged FP8 E4M3 idx_pooled arenas.
//
// Strictly opt-in (STRATA_QSA_IDX_FP8=1 + STRATA_AGX_EXT). Zero overhead when inactive (1 relaxed atomic load).
// Mirrors e12_decode_register_pooled: registered on SharedKvArena creation, unregistered in ~SharedKvArena().
#pragma once

#ifdef STRATA_AGX_EXT
namespace strata::agx {

void qsa_idx_fp8_register_pooled(const float* pooled);
void qsa_idx_fp8_unregister_pooled(const float* pooled);
bool qsa_idx_fp8_is_pooled(const float* pooled);

}  // namespace strata::agx
#endif
