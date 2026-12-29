#pragma once
// include/strata/agx/l2_policy_arbiter.hpp - Process-wide Unified L2 Cache Persistence Arbiter
// and Contiguous MTP Dense Weight L2 Pinning (`STRATA_L2_MTP_DENSE_PIN=1`, default=0).
//
// Hardware invariants enforced across sm_80+ devices:
//   - Single `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)` owner per device: eliminates
//     cross-subsystem set-limit conflicts between explicit `STRATA_L2_PERSIST_MIB`, contiguous MTP
//     dense pinning (`STRATA_L2_MTP_DENSE_PIN`), small-L2 policy (`STRATA_SM86_L2_PERSIST_MIB`), and
//     partition-aware split-L2 persistence.
//   - Architecture-aware hard ceilings:
//       * Ada AD102 (sm_89, 72 MiB unified L2): <= min(persistingL2CacheMaxSize, 49.5 MiB = 51,904,512 B).
//       * Ampere GA102 (sm_86 or L2 <= 8 MiB, 2 x 3 MiB split L2): <= min(persistingL2CacheMaxSize,
//         2.80 MiB = 2,935,936 B) to avoid cross-partition crossbar thrashing.
//       * WDDM / unsupported (`persistingL2CacheMaxSize == 0` or `cc < 8.0`): clean zero-error no-op.
//   - Stream-ordered window discipline:
//       * ALWAYS sets `hitProp = cudaAccessPropertyPersisting` and
//         `missProp = cudaAccessPropertyNormal` (NEVER `cudaAccessPropertyStreaming`, so hot
//         activations, KV cache, and GDN states outside the pinned range stay L2-resident).
//       * Window teardown ALWAYS uses stream-ordered `num_bytes = 0` via `cudaStreamSetAttribute`,
//         and NEVER invokes context-global `cudaCtxResetPersistingL2Cache()` mid-flight.
//       * `cudaDeviceSetLimit` is strictly forbidden while a stream is under CUDA Graph capture.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::agx {

inline constexpr size_t kL2ArbiterLineBytes           = 128u;
inline constexpr size_t kL2ArbiterSmallL2Threshold    = size_t(8) << 20;     // 8 MiB
inline constexpr size_t kL2ArbiterGa102CapBytes       = 2935936u;            // floor(2.8 MiB / 128) * 128 (< 3 MiB partition)
inline constexpr size_t kL2ArbiterAd102MinL2Bytes     = size_t(48) << 20;    // 48 MiB unified L2 threshold
inline constexpr size_t kL2ArbiterAd102CapBytes       = 51904512u;           // 49.5 MiB = 11/16 * 72 MiB exact AD102 HW max
inline constexpr size_t kL2ArbiterAd102DefaultBytes   = size_t(48) << 20;    // 48 MiB split-L2 auto default on AD102

enum class L2ArbiterArch : int {
    kUnsupported       = 0,
    kGa102SplitL2      = 1,  // sm_86 or L2 <= 8 MiB (<= 2.80 MiB)
    kAd102UnifiedL2    = 2,  // sm_89 with L2 >= 48 MiB (<= 49.5 MiB)
    kGenericAmperePlus = 3,  // Other sm_80+ GPUs (<= 75% L2)
};

enum class L2ArbiterOwner : int {
    kNone               = 0,
    kExplicitPersistMib = 1,  // Priority 1: STRATA_L2_PERSIST_MIB
    kMtpDensePin        = 2,  // Priority 2: STRATA_L2_MTP_DENSE_PIN
    kSmallL2Policy      = 3,  // Priority 3: STRATA_SM86_L2_PERSIST_MIB
    kSplitL2Policy      = 4,  // Priority 4: Partition-aware split-L2 policy
};

struct L2ArbiterInput {
    uint64_t persist_mib          = 0;      // STRATA_L2_PERSIST_MIB
    bool     mtp_dense_pin        = false;  // STRATA_L2_MTP_DENSE_PIN
    int64_t  small_l2_kib         = 0;      // STRATA_SM86_L2_PERSIST_MIB (in KiB)
    bool     split_l2_persist     = false;  // Partition-aware split-L2 opt-in
    int64_t  split_l2_req_mib     = 0;      // Explicit split-L2 MiB (0 = arch default)
    int64_t  l2_cache_bytes       = 0;      // cudaDevAttrL2CacheSize
    int64_t  max_persist_bytes    = 0;      // cudaDevAttrMaxPersistingL2CacheSize (0 on WDDM)
    int64_t  max_window_bytes     = 0;      // cudaDevAttrMaxAccessPolicyWindowSize
    size_t   existing_limit_bytes = 0;      // Existing cudaLimitPersistingL2CacheSize if already armed externally
    size_t   target_bytes         = 0;      // Optional target buffer span for window planning
    int      cc_major             = 0;
    int      cc_minor             = 0;
    bool     allow_raise_existing = false;  // When true, raise undersized existing/driver-default limit up to min(desired, arch_cap)
};

struct L2ArbiterWindowPlan {
    size_t window_bytes     = 0;
    float  hit_ratio        = 0.0f;
    bool   active           = false;
    bool   miss_prop_normal = true;  // Contract invariant: ALWAYS cudaAccessPropertyNormal
};

struct L2ArbiterPlan {
    L2ArbiterArch  arch                = L2ArbiterArch::kUnsupported;
    L2ArbiterOwner owner               = L2ArbiterOwner::kNone;
    size_t         set_aside_bytes     = 0;
    size_t         arch_cap_bytes      = 0;
    size_t         window_bytes        = 0;
    float          hit_ratio           = 0.0f;
    bool           enabled             = false;
    bool           clamped_ga102       = false;
    bool           clamped_ad102       = false;
    bool           adopted_existing    = false;
    bool           wddm_or_unsupported = false;
    bool           miss_prop_normal    = true;
};

inline constexpr size_t l2_arbiter_align_down_128(size_t b) noexcept {
    return b & ~(kL2ArbiterLineBytes - 1u);
}

inline L2ArbiterWindowPlan plan_l2_arbiter_window(
    size_t set_aside_bytes, size_t max_window_bytes, size_t target_bytes) noexcept {
    L2ArbiterWindowPlan w{};
    w.miss_prop_normal = true;
    if (set_aside_bytes == 0u || max_window_bytes == 0u || target_bytes < kL2ArbiterLineBytes) {
        return w;
    }
    const size_t raw_win = std::min(target_bytes, max_window_bytes);
    w.window_bytes = l2_arbiter_align_down_128(raw_win);
    if (w.window_bytes == 0u) {
        return w;
    }
    if (w.window_bytes <= set_aside_bytes) {
        w.hit_ratio = 1.0f;
    } else {
        const float ratio = static_cast<float>(set_aside_bytes) / static_cast<float>(w.window_bytes);
        w.hit_ratio = std::clamp(ratio, 0.05f, 1.0f);
    }
    w.active = true;
    return w;
}

inline L2ArbiterPlan plan_l2_arbiter(const L2ArbiterInput& in) noexcept {
    L2ArbiterPlan out{};
    out.miss_prop_normal = true;

    const bool any_requested =
        (in.persist_mib > 0ull) || in.mtp_dense_pin || (in.small_l2_kib > 0) || in.split_l2_persist;
    if (!any_requested) {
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

    const bool is_ga102 =
        (in.cc_major == 8 && in.cc_minor == 6) || (l2_b <= kL2ArbiterSmallL2Threshold);
    const bool is_ad102 =
        !is_ga102 && (in.cc_major == 8 && in.cc_minor == 9) && (l2_b >= kL2ArbiterAd102MinL2Bytes);

    size_t arch_cap = hw_cap;
    if (is_ga102) {
        out.arch = L2ArbiterArch::kGa102SplitL2;
        arch_cap = std::min(hw_cap, kL2ArbiterGa102CapBytes);
    } else if (is_ad102) {
        out.arch = L2ArbiterArch::kAd102UnifiedL2;
        arch_cap = std::min(hw_cap, kL2ArbiterAd102CapBytes);
    } else {
        out.arch = L2ArbiterArch::kGenericAmperePlus;
        arch_cap = hw_cap;
    }
    out.arch_cap_bytes = l2_arbiter_align_down_128(arch_cap);

    // Deterministic priority arbitration: ExplicitPersistMib > MtpDensePin > SmallL2Policy > SplitL2Policy.
    size_t desired = 0u;
    constexpr uint64_t kMaxReqMib = uint64_t(1) << 20;
    constexpr int64_t  kMaxReqKib = int64_t(1) << 30;

    if (in.persist_mib > 0ull) {
        out.owner = L2ArbiterOwner::kExplicitPersistMib;
        desired = static_cast<size_t>(std::min<uint64_t>(in.persist_mib, kMaxReqMib)) << 20;
    } else if (in.mtp_dense_pin) {
        out.owner = L2ArbiterOwner::kMtpDensePin;
        if (is_ga102) {
            desired = arch_cap;
        } else if (is_ad102) {
            desired = std::min(arch_cap, kL2ArbiterAd102CapBytes);
        } else {
            desired = std::min(arch_cap, (l2_b * 2u) / 3u);
        }
    } else if (in.small_l2_kib > 0) {
        out.owner = L2ArbiterOwner::kSmallL2Policy;
        desired = static_cast<size_t>(std::min<int64_t>(in.small_l2_kib, kMaxReqKib)) << 10;
    } else {
        out.owner = L2ArbiterOwner::kSplitL2Policy;
        if (in.split_l2_req_mib > 0) {
            desired = static_cast<size_t>(std::min<int64_t>(in.split_l2_req_mib, static_cast<int64_t>(kMaxReqMib))) << 20;
        } else if (is_ga102) {
            desired = arch_cap;
        } else if (is_ad102) {
            desired = std::min(arch_cap, kL2ArbiterAd102DefaultBytes);
        } else {
            desired = std::min(arch_cap, (l2_b * 2u) / 3u);
        }
    }

    if (is_ga102 && desired > arch_cap) {
        out.clamped_ga102 = true;
    } else if (is_ad102 && desired > arch_cap) {
        out.clamped_ad102 = true;
    }

    size_t set_aside = std::min(desired, arch_cap);
    if (in.existing_limit_bytes > 0u) {
        if (in.allow_raise_existing && set_aside > in.existing_limit_bytes) {
            // Raise an undersized existing or driver-default limit (e.g. AD102 13.5 MiB default)
            // up to max(existing, desired) clamped strictly <= arch_cap (never shrinking).
            out.adopted_existing = false;
        } else {
            out.adopted_existing = true;
            set_aside = std::min(set_aside, in.existing_limit_bytes);
        }
    }
    set_aside = l2_arbiter_align_down_128(set_aside);
    if (set_aside == 0u) {
        out.wddm_or_unsupported = true;
        out.owner = L2ArbiterOwner::kNone;
        return out;
    }

    out.set_aside_bytes = set_aside;
    out.enabled = true;

    const L2ArbiterWindowPlan wp = plan_l2_arbiter_window(set_aside, max_w, in.target_bytes);
    out.window_bytes = wp.window_bytes;
    out.hit_ratio    = wp.hit_ratio;
    return out;
}

/// Probe and arm the single per-device persisting L2 limit strictly outside CUDA Graph capture.
/// Returns the active set-aside bytes on `device` (0 if disabled or unsupported).
size_t l2_arbiter_init_device_agx(int device,
                                  bool split_l2_enable = false,
                                  int64_t split_l2_req_mib = 0) noexcept;

/// Apply a stream-ordered persisting L2 access window (`missProp = cudaAccessPropertyNormal`)
/// covering `[base_ptr, base_ptr + target_bytes)`. Fails closed if `stream` is capturing and
/// `device` was not pre-armed outside capture.
bool l2_arbiter_apply_window_agx(int device,
                                 void* stream,
                                 const void* base_ptr,
                                 size_t target_bytes,
                                 bool split_l2_enable = false,
                                 int64_t split_l2_req_mib = 0) noexcept;

/// Stream-ordered window reset (`num_bytes = 0`). NEVER calls `cudaCtxResetPersistingL2Cache()`.
void l2_arbiter_reset_window_agx(int device, void* stream) noexcept;

/// Quiescent teardown called on engine/verifier destroy: clears persisting L2 cache lines and
/// restores `cudaLimitPersistingL2CacheSize = 0` ONLY if the arbiter owns the limit on `device`.
void l2_arbiter_teardown_device_agx(int device) noexcept;

/// Query active persisting L2 set-aside bytes armed on `device` (0 if inactive/unsupported).
size_t l2_arbiter_active_set_aside_agx(int device) noexcept;

/// Query active owner on `device`.
L2ArbiterOwner l2_arbiter_active_owner_agx(int device) noexcept;

/// Register/unregister the contiguous MTP `dense_` weight blob for `STRATA_L2_MTP_DENSE_PIN=1`.
/// Registration pre-arms the device persisting L2 limit outside CUDA Graph capture when enabled.
void l2_arbiter_register_mtp_dense_agx(int device, const void* dense_ptr, size_t dense_bytes) noexcept;
void l2_arbiter_unregister_mtp_dense_agx(int device, const void* dense_ptr) noexcept;
size_t l2_arbiter_lookup_mtp_dense_bytes_agx(int device, const void* dense_ptr) noexcept;

/// Apply/reset the contiguous MTP `dense_` L2 pin on `stream` when `STRATA_L2_MTP_DENSE_PIN=1`.
bool l2_arbiter_apply_mtp_dense_pin_agx(int device, void* stream, const void* dense_ptr) noexcept;

/// Reset in-memory arbiter tables for deterministic unit tests (does not touch live GPUs).
void l2_arbiter_reset_for_tests_agx() noexcept;

/// RAII scope guard pinning the contiguous MTP `dense_` slab across a draft call on `stream`
/// and issuing a stream-ordered `num_bytes = 0` reset on scope exit. Safe under nested calls
/// (e.g., `draft_long()` -> `draft()`): only the outermost active scope resets the stream window.
class ScopedL2MtpDensePin {
public:
    ScopedL2MtpDensePin(int device, void* stream, const void* dense_ptr) noexcept;
    ~ScopedL2MtpDensePin() noexcept;

    ScopedL2MtpDensePin(const ScopedL2MtpDensePin&) = delete;
    ScopedL2MtpDensePin& operator=(const ScopedL2MtpDensePin&) = delete;

    bool active() const noexcept { return active_; }

private:
    int   device_ = -1;
    void* stream_ = nullptr;
    bool  active_ = false;
    bool  nested_ = false;
};

}  // namespace strata::agx
