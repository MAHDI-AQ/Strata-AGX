#pragma once
// include/strata/agx/partial_p2p.hpp - Per-hop & per-pair safe partial direct GPU BAR1-P2P matrix.
//
// Cooperates cleanly with upstream v0.2.42 p2p_safe.hpp (strict-IOMMU topology guard) while
// adding fine-grained per-hop selection via `STRATA_P2P_HOP_MASK`:
//   - bit 0 (0x1): Pipeline stage 0 -> 1
//   - bit 1 (0x2): Pipeline stage 1 -> 2
//   - bit 2 (0x4): Pipeline stage 2 -> 3 (e.g. across chipset uplink)
//   - bit 3 (0x8): GroupMtp cross-stage residual transfer (e.g. last_dev <-> peer_dev)
//   - unset: upstream-safe default (honors `p2p_topology_safe` only when caller opts in)
//   - explicit 0: forces ALL hops to Lean BF16/Pow2-FP16 host-bounce regardless of driver P2P
//   - explicit bit k=1: opts hop k into direct BAR1-P2P (including iommu=pt PHB links), while
//     STILL failing closed under strict Linux IOMMU translation or `STRATA_PEER_NO_P2P=1`.

#include "strata/agx/env.hpp"
#include "strata/core/p2p_safe.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if !defined(STRATA_P2P_SAFE_NO_GPU) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    __has_include(<cuda_runtime.h>)
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/core/on_device.hpp"
#define STRATA_AGX_PARTIAL_P2P_CUDA 1
#else
#define STRATA_AGX_PARTIAL_P2P_CUDA 0
#endif

namespace strata::agx {

inline constexpr int kP2pHopStage01 = 0;   // bit 0 (0x1): stage 0 -> 1
inline constexpr int kP2pHopStage12 = 1;   // bit 1 (0x2): stage 1 -> 2
inline constexpr int kP2pHopStage23 = 2;   // bit 2 (0x4): stage 2 -> 3
inline constexpr int kP2pHopGroupMtp = 3;  // bit 3 (0x8): GroupMtp last_dev <-> peer_dev

/// Pure policy check (host-testable without GPUs): returns true iff `hop_bit` is permitted by
/// `STRATA_PEER_NO_P2P` and `STRATA_P2P_HOP_MASK` (or `legacy_allow_when_unset` when mask is unset).
/// Also writes `used_explicit_mask` so CUDA probes know whether an explicit hop bit opted into
/// `iommu=pt` PHB BAR1-P2P (still fail-closed on strict Linux IOMMU translation).
inline bool p2p_hop_policy_allows(int hop_bit, bool legacy_allow_when_unset = false,
                                  bool* used_explicit_mask = nullptr) noexcept {
    if (used_explicit_mask) *used_explicit_mask = false;
    if (const char* np = std::getenv("STRATA_PEER_NO_P2P"); np != nullptr && np[0] != '\0') {
        if (std::atoi(np) != 0) return false;
    }
    const EnvFlags& e = env();
    if (e.p2p_hop_mask_set) {
        if (used_explicit_mask) *used_explicit_mask = true;
        if (hop_bit < 0 || hop_bit >= 32) return false;
        return (e.p2p_hop_mask & (uint32_t(1u) << static_cast<uint32_t>(hop_bit))) != 0u;
    }
    return legacy_allow_when_unset;
}

/// Pure ordered stage-to-device map so sidecar hooks (`verify_agx`, `native_head_ple_agx`) can
/// resolve `(src_dev, dst_dev)` -> hop bit without touching upstream headers.
class StageHopRegistry {
public:
    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
    }

    void register_stage(int64_t lb, int device) {
        if (device < 0 || lb < 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : entries_) {
            if (e.first == lb) {
                e.second = device;
                return;
            }
        }
        entries_.emplace_back(lb, device);
        std::sort(entries_.begin(), entries_.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    int stage_index_for_lb(int64_t lb) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].first == lb) return static_cast<int>(i);
        }
        return -1;
    }

    /// Resolve a pipeline hop bit for `(src_dev, dst_dev)`:
    /// - Adjacent stage `k -> k+1` (or `k+1 -> k`): returns `k` (bits 0, 1, 2...).
    /// - Last stage <-> Stage 0 (`n_stages >= 3`): returns `kP2pHopGroupMtp` (bit 3).
    /// - Unknown pair: returns `-1`.
    int hop_for_pair(int src_dev, int dst_dev) const {
        if (src_dev < 0 || dst_dev < 0 || src_dev == dst_dev) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = entries_.size();
        for (size_t i = 0; i + 1 < n; ++i) {
            if ((entries_[i].second == src_dev && entries_[i + 1].second == dst_dev) ||
                (entries_[i].second == dst_dev && entries_[i + 1].second == src_dev)) {
                return static_cast<int>(i);
            }
        }
        if (n >= 3) {
            const int first = entries_.front().second;
            const int last = entries_.back().second;
            if ((src_dev == last && dst_dev == first) || (src_dev == first && dst_dev == last)) {
                return kP2pHopGroupMtp;
            }
        }
        return -1;
    }

    /// Check whether a direct peer pair `(src_dev, dst_dev)` (e.g. distributed PLE shard) is
    /// permitted under an explicit `STRATA_P2P_HOP_MASK`:
    /// - Adjacent hop `k`: requires bit `k`.
    /// - Last <-> Stage 0: requires bit 3 (`kP2pHopGroupMtp`).
    /// - Non-adjacent interior pair `i <-> j` (e.g. Stage 0 <-> Stage 2): requires every hop bit
    ///   along `[min(i,j), max(i,j))` so CPU-only mask `0x3` allows `{0,1,2}` and blocks chipset GPU3.
    bool pair_allowed_by_mask(int src_dev, int dst_dev, uint32_t mask) const {
        if (mask == 0u || src_dev < 0 || dst_dev < 0 || src_dev == dst_dev) return false;
        std::lock_guard<std::mutex> lk(mu_);
        int i_src = -1, i_dst = -1;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].second == src_dev && i_src < 0) i_src = static_cast<int>(i);
            if (entries_[i].second == dst_dev && i_dst < 0) i_dst = static_cast<int>(i);
        }
        if (i_src < 0 || i_dst < 0 || i_src == i_dst) {
            return false;
        }
        const int lo = std::min(i_src, i_dst);
        const int hi = std::max(i_src, i_dst);
        if (entries_.size() >= 3 && lo == 0 && hi == static_cast<int>(entries_.size()) - 1) {
            return (mask & (uint32_t(1u) << kP2pHopGroupMtp)) != 0u;
        }
        for (int h = lo; h < hi; ++h) {
            if (h >= 32 || (mask & (uint32_t(1u) << static_cast<uint32_t>(h))) == 0u) return false;
        }
        return true;
    }

private:
    mutable std::mutex mu_;
    std::vector<std::pair<int64_t, int>> entries_;
};

inline StageHopRegistry& global_stage_hop_registry() {
    static StageHopRegistry reg;
    return reg;
}

/// Pure per-pair P2P decision table (host-testable without real GPUs).
/// States: 0 = untested, 1 = P2P enabled, -1 = host-bounce fallback.
/// Separates strict-topology probes (`strict_topo = true`) from explicit-hop PHB probes
/// (`strict_topo = false`, still guarded against strict Linux IOMMU) so one mode never poisons
/// the other's cached verdict.
class PartialP2pMatrix {
public:
    static constexpr int kMaxDevices = 16;

    PartialP2pMatrix() { reset(); }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& row : state_) row.fill(0);
    }

    int cached_state(int dev_from, int dev_to) const {
        if (!valid_pair(dev_from, dev_to)) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        return state_[static_cast<size_t>(dev_from)][static_cast<size_t>(dev_to)];
    }

    template <typename CanPeerFn, typename EnablePeerFn>
    bool ensure_pair(int dev_from, int dev_to, CanPeerFn&& can_peer_fn, EnablePeerFn&& enable_peer_fn,
                     bool* newly_probed = nullptr) {
        if (newly_probed) *newly_probed = false;
        if (!valid_pair(dev_from, dev_to)) return false;
        std::lock_guard<std::mutex> lk(mu_);
        int8_t& slot = state_[static_cast<size_t>(dev_from)][static_cast<size_t>(dev_to)];
        if (slot != 0) return slot > 0;
        if (newly_probed) *newly_probed = true;
        const bool can01 = can_peer_fn(dev_from, dev_to);
        const bool can10 = can01 && can_peer_fn(dev_to, dev_from);
        if (!can01 || !can10) {
            slot = -1;
            state_[static_cast<size_t>(dev_to)][static_cast<size_t>(dev_from)] = -1;
            return false;
        }
        const bool en01 = enable_peer_fn(dev_from, dev_to);
        const bool en10 = en01 && enable_peer_fn(dev_to, dev_from);
        const int8_t res = (en01 && en10) ? 1 : -1;
        slot = res;
        state_[static_cast<size_t>(dev_to)][static_cast<size_t>(dev_from)] = res;
        return res > 0;
    }

    int enabled_pair_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        int n = 0;
        for (int i = 0; i < kMaxDevices; ++i) {
            for (int j = i + 1; j < kMaxDevices; ++j) {
                if (state_[static_cast<size_t>(i)][static_cast<size_t>(j)] > 0) ++n;
            }
        }
        return n;
    }

    static bool valid_pair(int dev_from, int dev_to) noexcept {
        return dev_from >= 0 && dev_to >= 0 && dev_from != dev_to &&
               dev_from < kMaxDevices && dev_to < kMaxDevices;
    }

private:
    mutable std::mutex mu_;
    std::array<std::array<int8_t, kMaxDevices>, kMaxDevices> state_{};
};

inline PartialP2pMatrix& global_partial_p2p_matrix() {
    static PartialP2pMatrix m;
    return m;
}

inline PartialP2pMatrix& global_explicit_hop_p2p_matrix() {
    static PartialP2pMatrix m;
    return m;
}

#if STRATA_AGX_PARTIAL_P2P_CUDA
namespace detail {

inline bool cuda_pair_under_strict_linux_iommu(int dev_a, int dev_b) noexcept {
#if defined(__linux__)
    auto bdf_of = [](int d) -> std::string {
        char bdf[64] = {};
        if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), d) != cudaSuccess) {
            (void) cudaGetLastError();
            return {};
        }
        for (char* p = bdf; *p; ++p) *p = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
        return std::string(bdf);
    };
    const std::string b0 = bdf_of(dev_a);
    const std::string b1 = bdf_of(dev_b);
    if (b0.empty() || b1.empty()) return true;
    return strata::core::detail::linux_bdf_strict_iommu(b0) ||
           strata::core::detail::linux_bdf_strict_iommu(b1);
#else
    (void) dev_a;
    (void) dev_b;
    return false;
#endif
}

inline bool probe_and_enable_pair_cuda(PartialP2pMatrix& matrix, int dev_from, int dev_to,
                                       bool allow_phb_with_iommu_pt, bool* newly_probed) {
    return matrix.ensure_pair(
        dev_from, dev_to,
        [allow_phb_with_iommu_pt](int a, int b) -> bool {
            if (allow_phb_with_iommu_pt) {
                if (cuda_pair_under_strict_linux_iommu(a, b)) return false;
            } else {
                if (!strata::core::p2p_topology_safe(a, b)) return false;
            }
            ScopedCaptureRelaxed relax;
            int can = 0;
            const cudaError_t e = cudaDeviceCanAccessPeer(&can, a, b);
            if (e != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            return can != 0;
        },
        [](int a, int b) -> bool {
            ScopedCaptureRelaxed relax;
            const strata::core::OnDevice on_a(a);
            const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
            if (e == cudaSuccess) return true;
            if (e == cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
                return true;
            }
            (void) cudaGetLastError();
            return false;
        },
        newly_probed);
}

}  // namespace detail

/// Probe and enable bidirectional CUDA BAR1-P2P for a specific pipeline/MTP `hop_bit`
/// (`0: 0->1, 1: 1->2, 2: 2->3, 3: GroupMtp 3<->0`), governed by `STRATA_P2P_HOP_MASK`.
/// - When `STRATA_P2P_HOP_MASK` is explicitly set and bit `hop_bit` == 0 -> returns false immediately
///   (host-bounce fallback, zero peer-access enablement).
/// - When `STRATA_P2P_HOP_MASK` is explicitly set and bit `hop_bit` == 1 -> permits `iommu=pt`
///   PHB BAR1-P2P while STILL failing closed on strict Linux IOMMU translation or `STRATA_PEER_NO_P2P=1`.
/// - When `STRATA_P2P_HOP_MASK` is unset -> preserves upstream-safe `p2p_topology_safe` behavior
///   gated on `legacy_allow_when_unset`.
inline bool partial_p2p_try_enable_hop(int hop_bit, int dev_from, int dev_to,
                                       const char* context_tag = nullptr,
                                       bool legacy_allow_when_unset = false) {
    if (!PartialP2pMatrix::valid_pair(dev_from, dev_to)) return false;
    bool used_explicit_mask = false;
    if (!p2p_hop_policy_allows(hop_bit, legacy_allow_when_unset, &used_explicit_mask)) {
        return false;
    }
    bool newly_probed = false;
    PartialP2pMatrix& mat = used_explicit_mask ? global_explicit_hop_p2p_matrix() : global_partial_p2p_matrix();
    const bool ok = detail::probe_and_enable_pair_cuda(mat, dev_from, dev_to, used_explicit_mask, &newly_probed);
    if (newly_probed) {
        std::fprintf(stderr, "strata-agx p2p%s%s [hop=%d mask=%s0x%x]: GPU%d <-> GPU%d: %s\n",
                     context_tag ? " (" : "", context_tag ? context_tag : "",
                     hop_bit, used_explicit_mask ? "" : "unset/",
                     env().p2p_hop_mask, dev_from, dev_to,
                     ok ? "direct BAR1-P2P enabled" : "host-bounce fallback (no peer access)");
    }
    return ok;
}

/// Probe and enable bidirectional CUDA P2P for `(dev_from, dev_to)` (auto-resolving hop policy
/// when `STRATA_P2P_HOP_MASK` is explicitly set; preserving `p2p_topology_safe` otherwise).
inline bool partial_p2p_try_enable(int dev_from, int dev_to, const char* context_tag = nullptr) {
    if (!PartialP2pMatrix::valid_pair(dev_from, dev_to)) return false;
    if (const char* np = std::getenv("STRATA_PEER_NO_P2P"); np != nullptr && np[0] != '\0') {
        if (std::atoi(np) != 0) return false;
    }
    const EnvFlags& e = env();
    bool allow_phb = false;
    if (e.p2p_hop_mask_set) {
        if (!global_stage_hop_registry().pair_allowed_by_mask(dev_from, dev_to, e.p2p_hop_mask)) {
            return false;
        }
        allow_phb = true;
    }
    bool newly_probed = false;
    PartialP2pMatrix& mat = allow_phb ? global_explicit_hop_p2p_matrix() : global_partial_p2p_matrix();
    const bool ok = detail::probe_and_enable_pair_cuda(mat, dev_from, dev_to, allow_phb, &newly_probed);
    if (newly_probed) {
        std::fprintf(stderr, "strata-agx p2p%s%s: GPU%d <-> GPU%d: %s\n",
                     context_tag ? " (" : "", context_tag ? context_tag : "",
                     dev_from, dev_to,
                     ok ? "direct P2P enabled" : "host-bounce fallback (no peer access)");
    }
    return ok;
}
#endif

}  // namespace strata::agx
