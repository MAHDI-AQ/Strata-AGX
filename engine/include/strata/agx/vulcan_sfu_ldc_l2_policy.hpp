#pragma once
// include/strata/agx/vulcan_sfu_ldc_l2_policy.hpp - Partition-Aware GA102 (<= 2.8 MiB) /
// AD102 (48-54 MiB) Split-L2 Persistence Planner & Zero-Conflict Runtime Helper
// (`STRATA_VULCAN_L2_PERSIST=1`, `STRATA_VULCAN_L2_PERSIST_MIB`, default=0).
//
// Hardware geometry invariants:
//   - GA102 (RTX 3090 / sm_86, 6 MiB L2): physically split into 2 x 3 MiB L2 partitions across
//     an internal crossbar. Exceeding ~3 MiB spans both partitions and triggers cross-partition
//     thrashing. Vulcan strictly caps GA102 (cc==8.6 or L2 <= 8 MiB) at <= 2.8 MiB
//     (2,935,936 B, 128B-aligned), reserving >= 3.2 MiB dynamic L2 for streaming weights/KV.
//   - AD102 (RTX 4090 / sm_89, 72 MiB unified L2): auto-defaults to 48 MiB (50,331,648 B),
//     hard-capped at 54 MiB (56,623,104 B = 75% of 72 MiB), leaving 18-24 MiB dynamic L2.
//   - Zero cudaDeviceSetLimit wars: reconciles cleanly with existing `sm86_l2_policy_agx.cpp`
//     and Ada L2 persistence helpers. If a non-zero `cudaLimitPersistingL2CacheSize` is already
//     armed on the device, Vulcan adopts `min(plan.set_aside_bytes, existing_limit_bytes)`
//     without stomping it.
//   - Capture & teardown safety: `cudaDeviceSetLimit` ONLY outside CUDA Graph capture; stream
//     windows clear via `num_bytes=0`; `cudaCtxResetPersistingL2Cache()` ONLY on quiescent
//     teardown (`stream == nullptr` && not capturing).

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::agx {

inline constexpr size_t kVulcanL2LineBytes            = 128u;
inline constexpr size_t kVulcanSmallL2ThresholdBytes  = size_t(8) << 20;    // 8 MiB
inline constexpr size_t kVulcanGa102SplitL2HardCap    = 2935936u;           // floor(2.8 MiB / 128) * 128 = 2.7999 MiB < 3.0 MiB partition
inline constexpr size_t kVulcanAd102MinL2Bytes        = size_t(48) << 20;   // 48 MiB threshold for AD102 unified L2
inline constexpr size_t kVulcanAd102AutoDefaultBytes  = size_t(48) << 20;   // 48 MiB default set-aside on AD102
inline constexpr size_t kVulcanAd102HardCapBytes      = size_t(54) << 20;   // 54 MiB hard cap (75% of 72 MiB L2)

enum class VulcanL2ArchKind : int {
    kUnsupported       = 0,
    kGa102SplitL2      = 1,  // sm_86 or L2 <= 8 MiB (2 x 3 MiB split-L2 crossbar -> <= 2.8 MiB)
    kAd102UnifiedL2    = 2,  // sm_89 with L2 >= 48 MiB (72 MiB unified L2 -> 48..54 MiB)
    kGenericAmperePlus = 3,  // Other sm_80+ GPUs (clamped to <= 75% L2)
};

struct VulcanL2PolicyInput {
    bool    enabled              = false;  // STRATA_VULCAN_L2_PERSIST
    int64_t req_mib              = 0;      // STRATA_VULCAN_L2_PERSIST_MIB (0 = arch auto)
    int64_t l2_cache_bytes       = 0;      // cudaDevAttrL2CacheSize
    int64_t max_persist_bytes    = 0;      // cudaDevAttrMaxPersistingL2CacheSize (0 on WDDM)
    int64_t max_window_bytes     = 0;      // cudaDevAttrMaxAccessPolicyWindowSize
    size_t  existing_limit_bytes = 0;      // Current cudaDeviceGetLimit(PersistingL2) before Vulcan
    size_t  target_bytes         = 0;      // Target buffer byte span to pin
    int     cc_major             = 0;
    int     cc_minor             = 0;
};

struct VulcanL2PolicyPlan {
    VulcanL2ArchKind arch                 = VulcanL2ArchKind::kUnsupported;
    size_t           set_aside_bytes      = 0;
    size_t           window_bytes         = 0;
    float            hit_ratio            = 0.0f;
    bool             enabled              = false;
    bool             clamped_ga102_split  = false;  // True when GA102 2.8 MiB split-L2 cap clamped request
    bool             clamped_ad102_cap    = false;  // True when AD102 54 MiB cap clamped request
    bool             adopted_existing     = false;  // True when honoring pre-armed cudaDeviceSetLimit
    bool             wddm_or_unsupported  = false;
};

inline size_t vulcan_l2_align_down_128(size_t b) noexcept {
    return b & ~(kVulcanL2LineBytes - 1u);
}

inline VulcanL2PolicyPlan plan_vulcan_l2_persistence(const VulcanL2PolicyInput& in) noexcept {
    VulcanL2PolicyPlan out{};
    if (!in.enabled) {
        return out;
    }
    if (in.l2_cache_bytes <= 0 || in.max_persist_bytes <= 0 || in.max_window_bytes <= 0 ||
        (in.cc_major > 0 && in.cc_major < 8)) {
        out.wddm_or_unsupported = true;
        return out;
    }

    const size_t l2_b  = static_cast<size_t>(in.l2_cache_bytes);
    const size_t max_p = static_cast<size_t>(in.max_persist_bytes);
    const size_t max_w = static_cast<size_t>(in.max_window_bytes);
    const size_t hw_cap = std::min(max_p, (l2_b * 3u) / 4u);

    constexpr int64_t kMaxReqMib = int64_t(1) << 20;
    const size_t req_b = (in.req_mib > 0)
        ? (static_cast<size_t>(std::min<int64_t>(in.req_mib, kMaxReqMib)) << 20)
        : 0u;

    const bool is_ga102_split =
        (in.cc_major == 8 && in.cc_minor == 6) || (l2_b <= kVulcanSmallL2ThresholdBytes);
    const bool is_ad102_unified =
        !is_ga102_split && (in.cc_major == 8 && in.cc_minor == 9) && (l2_b >= kVulcanAd102MinL2Bytes);

    size_t desired = 0u;
    size_t arch_cap = hw_cap;

    if (is_ga102_split) {
        out.arch = VulcanL2ArchKind::kGa102SplitL2;
        arch_cap = std::min(hw_cap, kVulcanGa102SplitL2HardCap);
        desired = (req_b == 0u) ? arch_cap : req_b;
        if (req_b > arch_cap) {
            out.clamped_ga102_split = true;
        }
    } else if (is_ad102_unified) {
        out.arch = VulcanL2ArchKind::kAd102UnifiedL2;
        arch_cap = std::min(hw_cap, kVulcanAd102HardCapBytes);
        desired = (req_b == 0u) ? std::min(arch_cap, kVulcanAd102AutoDefaultBytes) : req_b;
        if (req_b > arch_cap) {
            out.clamped_ad102_cap = true;
        }
    } else {
        out.arch = VulcanL2ArchKind::kGenericAmperePlus;
        const size_t auto_b = std::min(hw_cap, (l2_b * 2u) / 3u);
        desired = (req_b == 0u) ? auto_b : req_b;
    }

    size_t set_aside = std::min(desired, arch_cap);
    if (in.existing_limit_bytes > 0u) {
        // Zero cudaDeviceSetLimit wars: honor already-armed persisting limit without stomping it,
        // while still capping Vulcan's window budget to <= arch_cap (<= 2.8 MiB on GA102).
        out.adopted_existing = true;
        set_aside = std::min(set_aside, in.existing_limit_bytes);
    }
    set_aside = vulcan_l2_align_down_128(set_aside);
    if (set_aside == 0u) {
        out.wddm_or_unsupported = true;
        return out;
    }

    out.set_aside_bytes = set_aside;
    out.enabled = true;

    const size_t raw_win = (in.target_bytes > 0u) ? std::min(in.target_bytes, max_w) : 0u;
    out.window_bytes = vulcan_l2_align_down_128(raw_win);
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

/// Probe and arm partition-aware persisting L2 on `device` (outside CUDA Graph capture).
/// When `force_enable` is false, honors `env().vulcan_l2_persist`; `override_mib < 0` uses env().
bool vulcan_l2_init_device_agx(int device, bool force_enable = false, int64_t override_mib = -1) noexcept;

/// Apply a partition-aware `cudaAccessPolicyWindow` on `stream` for `[base_ptr, base_ptr + target_bytes)`.
bool vulcan_l2_apply_window_agx(int device, void* stream, const void* base_ptr, size_t target_bytes,
                                bool force_enable = false, int64_t override_mib = -1) noexcept;

/// Stream-ordered window clear (`num_bytes=0`) when `stream != nullptr`; quiescent
/// `cudaCtxResetPersistingL2Cache()` ONLY when `stream == nullptr` and not capturing.
void vulcan_l2_reset_window_agx(int device, void* stream) noexcept;

/// Quiescent benchmark teardown: resets persisting L2 lines AND restores `cudaLimitPersistingL2CacheSize=0`
/// (ONLY if Vulcan set the limit on `device`, never stomping externally owned limits).
void vulcan_l2_teardown_device_agx(int device) noexcept;

/// Query active set-aside bytes armed on `device` (0 if inactive or unsupported).
size_t vulcan_l2_active_set_aside_agx(int device) noexcept;

/// RAII scope guard applying a partition-aware persisting L2 window for a single hot phase
/// and unconditionally clearing `num_bytes = 0` on scope exit.
class VulcanL2ScopedWindow {
public:
    VulcanL2ScopedWindow(int device, void* stream, const void* base_ptr, size_t target_bytes,
                         bool force_enable = false, int64_t override_mib = -1) noexcept
        : device_(device), stream_(stream),
          active_(vulcan_l2_apply_window_agx(device, stream, base_ptr, target_bytes, force_enable, override_mib)) {}
    ~VulcanL2ScopedWindow() {
        if (active_) {
            vulcan_l2_reset_window_agx(device_, stream_);
        }
    }
    VulcanL2ScopedWindow(const VulcanL2ScopedWindow&) = delete;
    VulcanL2ScopedWindow& operator=(const VulcanL2ScopedWindow&) = delete;
    bool active() const noexcept { return active_; }

private:
    int   device_ = -1;
    void* stream_ = nullptr;
    bool  active_ = false;
};

namespace cuda {

/// Cold-L2 ABBA benchmark primitives (Murmur3 fill, >2x L2 scrub, hot-buffer read + eviction flood).
bool vulcan_l2_murmur_fill_agx(uint32_t* buf, size_t n_u32, uint32_t seed, void* stream) noexcept;
bool vulcan_l2_scrub_agx(uint32_t* scrub_buf, size_t n_u32, uint64_t* sink, void* stream) noexcept;
bool vulcan_l2_hot_read_interleaved_agx(const uint32_t* hot_buf, size_t hot_u32,
                                        const uint32_t* flood_buf, size_t flood_u32,
                                        int hot_passes, uint64_t* checksum_out, void* stream) noexcept;

}  // namespace cuda
}  // namespace strata::agx
