// include/strata/core/partial_p2p.hpp - Per-pair safe partial direct GPU P2P probe and cache.
//
// Consumer multi-GPU boards frequently place some GPUs on direct CPU root ports (supporting
// bidirectional PCIe P2P) while routing another GPU through a PCH/chipset bridge (no P2P).
// An all-or-nothing P2P check either faults or forces every hop back through host RAM.
//
// PartialP2pMatrix probes and caches peer access per ordered pair (dev_from, dev_to):
//   - Peer-capable pairs enable bidirectional peer access once and return true.
//   - Non-peer pairs clear any CUDA error, mark that pair host-fallback (-1), and never
//     disable or disturb peer-capable pairs.
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <mutex>

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    (defined(__CUDACC__) || defined(CUDART_VERSION) || defined(CUDA_VERSION))
#include "strata/core/cuda_capture_guard.hpp"
#include "strata/core/on_device.hpp"
#define STRATA_PARTIAL_P2P_CUDA 1
#else
#define STRATA_PARTIAL_P2P_CUDA 0
#endif

namespace strata::core {

/// Pure per-pair P2P decision table (host-testable without real GPUs).
/// States: 0 = untested, 1 = P2P enabled, -1 = host-bounce fallback.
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

    /// Probes (dev_from, dev_to) at most once via `can_peer_fn(a, b)` and `enable_peer_fn(a, b)`.
    /// Requires bidirectional capability (`can_peer(from, to) && can_peer(to, from)`) and
    /// bidirectional enablement; failures mark ONLY that pair as host-fallback (-1).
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

    /// Count of distinct unordered pairs currently marked enabled.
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

#if STRATA_PARTIAL_P2P_CUDA
/// Probe and enable bidirectional CUDA P2P for a single (dev_from, dev_to) pair.
/// Safe on partial-P2P topologies (e.g. CPU-root hops enabled, chipset-routed GPU skipped cleanly).
inline bool partial_p2p_try_enable(int dev_from, int dev_to, const char* context_tag = nullptr) {
    if (!PartialP2pMatrix::valid_pair(dev_from, dev_to)) return false;
    bool newly_probed = false;
    const bool ok = global_partial_p2p_matrix().ensure_pair(
        dev_from, dev_to,
        [](int a, int b) -> bool {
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
            const OnDevice on_a(a);
            const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
            if (e == cudaSuccess) return true;
            if (e == cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
                return true;
            }
            (void) cudaGetLastError();
            return false;
        },
        &newly_probed);
    if (newly_probed) {
        std::fprintf(stderr, "strata p2p%s%s: GPU%d <-> GPU%d: %s\n",
                     context_tag ? " (" : "", context_tag ? context_tag : "",
                     dev_from, dev_to,
                     ok ? "direct P2P enabled" : "host-bounce fallback (no peer access)");
    }
    return ok;
}
#endif

}  // namespace strata::core
