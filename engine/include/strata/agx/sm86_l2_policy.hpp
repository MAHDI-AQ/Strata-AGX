#pragma once
// include/strata/agx/sm86_l2_policy.hpp - Ampere sm_86 6 MiB L2 persistence safety guard & planner.
//
// Provides a pure, deterministic policy calculator (`plan_sm86_l2_persistence`) and WDDM-safe
// CUDA runtime wrapper (`sm86_l2_apply_window_agx` / `sm86_l2_reset_window_agx`) for opt-in
// `STRATA_SM86_L2_PERSIST_MIB` (default 0 = OFF).
//
// Hardware invariants enforced:
//   - On small-L2 GPUs (L2 <= 8 MiB, e.g. GA102 RTX 3090/3080/A6000 with 6 MiB L2), the persisting
//     set-aside is strictly clamped to <= min(3.5 MiB, floor(0.75 * L2), persistingL2CacheMaxSize)
//     so streaming GEMM/MoE/KV working sets never thrash L2 (empirical GA102 cliff at >= 4.0 MiB).
//   - On virtualized / WSL2 WDDM drivers where persistingL2CacheMaxSize == 0 or cudaDeviceSetLimit
//     returns an error, the policy degrades gracefully to a zero-error no-op.
//   - When target_bytes > set_aside_bytes, hitRatio is scaled down to set_aside / target_bytes
//     with missProp = cudaAccessPropertyNormal (NEVER cudaAccessPropertyStreaming) so hot
//     activations, GDN states, and KV cache lines outside the persisting fraction stay warm in L2.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::agx {

inline constexpr size_t kSm86SmallL2ThresholdBytes = size_t(8) << 20;      // 8 MiB
inline constexpr size_t kSm86SmallL2HardCapBytes   = (size_t(7) << 19);    // 3.5 MiB (3,670,016 B)
inline constexpr size_t kSm86L2LineBytes           = 128u;

struct Sm86L2PolicyInput {
    int64_t req_mib = 0;               // Requested MiB from STRATA_SM86_L2_PERSIST_MIB (0 = disabled)
    int64_t l2_cache_bytes = 0;        // cudaDevAttrL2CacheSize
    int64_t max_persist_bytes = 0;     // cudaDevAttrMaxPersistingL2CacheSize (0 on unsupported WDDM)
    int64_t max_window_bytes = 0;      // cudaDevAttrMaxAccessPolicyWindowSize
    size_t  target_bytes = 0;          // Target tensor/buffer byte span to cover with policy window
    int     cc_major = 0;
    int     cc_minor = 0;
    int64_t req_kib = 0;               // Optional requested KiB (fractional MiB e.g. "3.5" -> 3584 KiB; overrides req_mib when > 0)
};

enum class Sm86L2AccessProp : uint8_t {
    kNormal     = 0,
    kStreaming  = 1,
    kPersisting = 2,
};

struct Sm86L2PolicyPlan {
    size_t set_aside_bytes = 0;        // Argument to cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)
    size_t window_bytes = 0;           // Argument to cudaAccessPolicyWindow::num_bytes (128B-aligned)
    float  hit_ratio = 0.0f;           // Argument to cudaAccessPolicyWindow::hitRatio in [0, 1]
    Sm86L2AccessProp hit_prop = Sm86L2AccessProp::kPersisting;
    Sm86L2AccessProp miss_prop = Sm86L2AccessProp::kNormal;  // Always Normal (never Streaming)
    bool   enabled = false;
    bool   clamped_small_l2 = false;   // True when L2 <= 8 MiB anti-thrash ceiling clamped the request
    bool   wddm_or_unsupported = false;
};

inline Sm86L2PolicyPlan plan_sm86_l2_persistence(const Sm86L2PolicyInput& in) noexcept {
    Sm86L2PolicyPlan out{};
    if (in.req_kib <= 0 && in.req_mib <= 0) {
        return out;
    }
    if (in.l2_cache_bytes <= 0 || in.max_persist_bytes <= 0 || in.max_window_bytes <= 0) {
        out.wddm_or_unsupported = true;
        return out;
    }
    // L2 persisting cache policies require Compute Capability >= 8.0 (Ampere+).
    if (in.cc_major > 0 && in.cc_major < 8) {
        out.wddm_or_unsupported = true;
        return out;
    }

    const size_t l2_b = static_cast<size_t>(in.l2_cache_bytes);
    const size_t max_p = static_cast<size_t>(in.max_persist_bytes);
    const size_t max_w = static_cast<size_t>(in.max_window_bytes);
    // Clamp request to <= 1 TiB before bit-shift to prevent 64-bit wraparound on huge env values.
    size_t req_b = 0u;
    if (in.req_kib > 0) {
        constexpr int64_t kMaxReqKib = int64_t(1) << 30;
        req_b = static_cast<size_t>(std::min<int64_t>(in.req_kib, kMaxReqKib)) << 10;
    } else {
        constexpr int64_t kMaxReqMib = int64_t(1) << 20;
        req_b = static_cast<size_t>(std::min<int64_t>(in.req_mib, kMaxReqMib)) << 20;
    }

    // Never allocate more than 75% of physical L2 to persisting lines.
    const size_t three_quarters_l2 = (l2_b * 3u) / 4u;
    size_t effective_cap = std::min(max_p, three_quarters_l2);

    const bool is_small_l2 = (l2_b <= kSm86SmallL2ThresholdBytes);
    if (is_small_l2) {
        const size_t small_cap = std::min(effective_cap, kSm86SmallL2HardCapBytes);
        if (req_b > small_cap) {
            out.clamped_small_l2 = true;
        }
        effective_cap = small_cap;
    }

    const size_t set_aside = std::min(req_b, effective_cap) & ~(kSm86L2LineBytes - 1u);
    if (set_aside == 0u) {
        out.wddm_or_unsupported = true;
        return out;
    }

    out.set_aside_bytes = set_aside;
    out.hit_prop = Sm86L2AccessProp::kPersisting;
    out.miss_prop = Sm86L2AccessProp::kNormal;
    out.enabled = true;

    const size_t raw_win = (in.target_bytes > 0u) ? std::min(in.target_bytes, max_w) : 0u;
    out.window_bytes = raw_win & ~(kSm86L2LineBytes - 1u);
    if (out.window_bytes == 0u) {
        out.hit_ratio = 0.0f;
    } else if (out.window_bytes <= set_aside) {
        out.hit_ratio = 1.0f;
    } else {
        const float ratio = static_cast<float>(set_aside) / static_cast<float>(out.window_bytes);
        out.hit_ratio = std::clamp(ratio, 0.05f, 1.0f);
    }
    return out;
}

/// Probe and optionally configure persisting L2 set-aside for `device` from `STRATA_SM86_L2_PERSIST_MIB`.
/// Returns true if an active persisting L2 set-aside is armed; always safe / non-fatal on WDDM.
bool sm86_l2_init_device_agx(int device) noexcept;

/// Return currently armed persisting L2 set-aside bytes on `device` (0 when inactive/unsupported).
size_t sm86_l2_active_set_aside_agx(int device) noexcept;

/// Populate a `cudaStreamAttrValue` (passed opaquely to keep this header CUDA-free) from a validated plan.
/// Enforces `hitProp = cudaAccessPropertyPersisting` and `missProp = cudaAccessPropertyNormal`.
void sm86_l2_fill_window_attr_agx(const Sm86L2PolicyPlan& plan,
                                  const void* base_ptr,
                                  void* cuda_stream_attr_out) noexcept;

/// Apply a clamped, anti-thrash `cudaAccessPolicyWindow` on `stream` for `[base_ptr, base_ptr + target_bytes)`.
/// Graceful no-op returning false when `STRATA_SM86_L2_PERSIST_MIB == 0` or unsupported on WDDM.
bool sm86_l2_apply_window_agx(int device, void* stream, const void* base_ptr, size_t target_bytes) noexcept;

/// Explicitly clear stream access policy window (if stream != nullptr) and call `cudaCtxResetPersistingL2Cache()`.
void sm86_l2_reset_window_agx(int device, void* stream) noexcept;

/// RAII scope guard that applies a clamped persisting L2 window for a single hot operation and
/// unconditionally clears `num_bytes = 0` on scope exit so downstream GEMM/MoE/QSA kernels are never starved.
class Sm86L2ScopedWindow {
public:
    Sm86L2ScopedWindow(int device, void* stream, const void* base_ptr, size_t target_bytes) noexcept
        : device_(device), stream_(stream),
          active_(sm86_l2_apply_window_agx(device, stream, base_ptr, target_bytes)) {}
    ~Sm86L2ScopedWindow() {
        if (active_) {
            sm86_l2_reset_window_agx(device_, stream_);
        }
    }
    Sm86L2ScopedWindow(const Sm86L2ScopedWindow&) = delete;
    Sm86L2ScopedWindow& operator=(const Sm86L2ScopedWindow&) = delete;
    bool active() const noexcept { return active_; }

private:
    int device_ = -1;
    void* stream_ = nullptr;
    bool active_ = false;
};

}  // namespace strata::agx
