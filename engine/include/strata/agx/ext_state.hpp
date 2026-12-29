#pragma once
// include/strata/agx/ext_state.hpp - Opaque per-class sidecar extension handles.
//
// Each upstream core class holds at most ONE 1-line opaque pointer:
//   STRATA_AGX_FIELD(strata::agx::ExtPtr<strata::agx::VerifierExt> agx_;)
// keeping upstream headers completely decoupled from AGX implementation details.

#include <cstdint>
#include <memory>

namespace strata::agx {

/// Stage-local arena sizing & index base offsets for Verifier's per-layer commit buffers
/// (`qkv_L_`, `h_L_`, `gate_L_`, `beta_L_`, `idx_raw_L_`, `tail_snap_`, `tail_snap_b_`).
struct VerifierStageArenaPlan {
    uint64_t nG_alloc = 0;
    uint64_t nQ_alloc = 0;
    int64_t g0 = 0;
    int64_t q0 = 0;
};

struct VerifierExt;
struct PrefillExt;
struct MtpDrafterExt;
struct MtpMergedPassFriend;
struct ConvCacheExt;
struct SharedKvExt;
struct SharedKvArenaExt;
struct SessionExt;
struct QsaStateExt;
struct NativeHeadExt;

template <typename T>
struct ExtDeleter {
    void operator()(T* p) const noexcept;
};

template <typename T>
using ExtPtr = std::unique_ptr<T, ExtDeleter<T>>;

// Explicit deleter specializations implemented in src/agx/core/*_agx.cpp.
template <> void ExtDeleter<VerifierExt>::operator()(VerifierExt* p) const noexcept;
template <> void ExtDeleter<PrefillExt>::operator()(PrefillExt* p) const noexcept;
template <> void ExtDeleter<MtpDrafterExt>::operator()(MtpDrafterExt* p) const noexcept;
template <> void ExtDeleter<ConvCacheExt>::operator()(ConvCacheExt* p) const noexcept;
template <> void ExtDeleter<SharedKvExt>::operator()(SharedKvExt* p) const noexcept;
template <> void ExtDeleter<SharedKvArenaExt>::operator()(SharedKvArenaExt* p) const noexcept;
template <> void ExtDeleter<SessionExt>::operator()(SessionExt* p) const noexcept;
template <> void ExtDeleter<QsaStateExt>::operator()(QsaStateExt* p) const noexcept;
template <> void ExtDeleter<NativeHeadExt>::operator()(NativeHeadExt* p) const noexcept;

}  // namespace strata::agx
