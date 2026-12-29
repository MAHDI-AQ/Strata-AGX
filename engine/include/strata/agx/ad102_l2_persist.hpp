#pragma once
// include/strata/agx/ad102_l2_persist.hpp - AD102 (72 MiB) & General sm_80+ L2 Cache Persistence
// Policy and CUDA-Graph-Safe AccessPolicyWindow Guard (`STRATA_L2_PERSIST_MIB`, default 0).
//
// Hardware-verified ceilings on Ada AD102 (RTX 4090, 16 x 4.5 MiB slices = 72.0 MiB):
//   - persistingL2CacheMaxSize  = 51,904,512 B (49.500 MiB = 11/16 slices)
//   - accessPolicyMaxWindowSize = 134,213,632 B (127.996 MiB = 128 MiB - 4 KiB)
// On Ampere GA102 (RTX 3090, 6.0 MiB L2):
//   - persistingL2CacheMaxSize  = 4,325,376 B (4.125 MiB = 11/16 slices)
// Always queries cudaGetDeviceProperties and strictly clamps BOTH set-aside and window size so
// `cudaDeviceSetLimit` / `cudaStreamSetAttribute` can never fail with `cudaErrorInvalidValue`.
// Always sets `missProp = cudaAccessPropertyNormal` (NEVER `Streaming`) so hot activations and GDN
// states outside the pinned slab stay L2-resident, and always clears `num_bytes = 0` on scope exit
// to prevent sticky-stream CUDA Graph capture leaks.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::agx {

struct Ad102L2Plan {
    size_t set_aside_bytes = 0;  ///< Clamped <= persistingL2CacheMaxSize
    size_t window_bytes    = 0;  ///< Clamped <= accessPolicyMaxWindowSize
    float  hit_ratio       = 0.0f;
    bool   active          = false;
};

/// Pure host-testable clamp & hitRatio planner for AD102/GA102/sm_80+ L2 persistence.
inline constexpr Ad102L2Plan plan_ad102_l2_persistence(
    uint64_t req_mib,
    size_t   l2_cache_bytes,
    size_t   persisting_max_bytes,
    size_t   max_window_bytes,
    size_t   requested_window_bytes) noexcept {
    Ad102L2Plan p{};
    if (req_mib == 0ull || l2_cache_bytes == 0u || persisting_max_bytes == 0u) {
        return p;
    }
    const uint64_t req_bytes_u64 = (req_mib > (static_cast<uint64_t>(1ull) << 40))
                                       ? static_cast<uint64_t>(persisting_max_bytes)
                                       : (req_mib << 20);
    const size_t cap = std::min(persisting_max_bytes, l2_cache_bytes);
    p.set_aside_bytes = (req_bytes_u64 > static_cast<uint64_t>(cap))
                            ? cap
                            : static_cast<size_t>(req_bytes_u64);
    if (p.set_aside_bytes == 0u) return p;

    if (requested_window_bytes > 0u && max_window_bytes > 0u) {
        p.window_bytes = std::min(requested_window_bytes, max_window_bytes);
        const float ratio = static_cast<float>(p.set_aside_bytes) / static_cast<float>(p.window_bytes);
        p.hit_ratio = (ratio >= 1.0f) ? 1.0f : ((ratio > 0.0f) ? ratio : 0.0f);
    }
    p.active = true;
    return p;
}

/// Initialize per-device `cudaLimitPersistingL2CacheSize` from `STRATA_L2_PERSIST_MIB` (default 0 = no-op).
/// Clamps strictly to `prop.persistingL2CacheMaxSize` and caches device properties for capture-safe window guards.
/// Returns the applied set-aside size in bytes (0 when disabled or unsupported).
size_t ad102_l2_init_device_agx(int dev) noexcept;

/// Explicit-budget variant (useful for tests or programmatic stage config); clamps strictly to HW cap.
size_t ad102_l2_init_device_with_mib_agx(int dev, uint64_t req_mib) noexcept;

/// Cached active set-aside bytes on `dev` (0 if inactive/uninitialized).
size_t ad102_l2_active_set_aside_agx(int dev) noexcept;

/// Cached `prop.accessPolicyMaxWindowSize` on `dev` (0 if uninitialized/unsupported).
size_t ad102_l2_max_window_agx(int dev) noexcept;

/// Cached `prop.persistingL2CacheMaxSize` on `dev` (0 if uninitialized/unsupported).
size_t ad102_l2_persisting_max_agx(int dev) noexcept;

/// Reset set-aside limit to 0 and clear cached state on `dev` (unit tests / teardown).
bool ad102_l2_reset_device_for_tests_agx(int dev) noexcept;

/// CUDA-Graph-safe RAII access-policy window guard:
///   - Applies `cudaAccessPropertyPersisting` (`missProp = cudaAccessPropertyNormal`, NEVER Streaming!)
///     with `num_bytes <= accessPolicyMaxWindowSize` and `hitRatio = min(1.0f, set_aside / num_bytes)`.
///   - Clears `num_bytes = 0` on scope exit so subsequent captures/launches never inherit a sticky window.
class Ad102L2AccessWindowGuard {
public:
    Ad102L2AccessWindowGuard(void* stream, int dev, void* base_ptr, size_t num_bytes,
                             size_t override_set_aside_bytes = 0u) noexcept;
    ~Ad102L2AccessWindowGuard() noexcept;

    Ad102L2AccessWindowGuard(const Ad102L2AccessWindowGuard&) = delete;
    Ad102L2AccessWindowGuard& operator=(const Ad102L2AccessWindowGuard&) = delete;

    bool   active() const noexcept { return active_; }
    size_t applied_window_bytes() const noexcept { return window_bytes_; }
    float  applied_hit_ratio() const noexcept { return hit_ratio_; }

private:
    void*  stream_       = nullptr;
    size_t window_bytes_ = 0u;
    float  hit_ratio_    = 0.0f;
    bool   active_       = false;
};

}  // namespace strata::agx
