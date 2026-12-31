#pragma once
// include/strata/agx/vulcan_vision_tex_dma_ce.hpp - Dedicated Hardware DMA Copy Engine (CE)
// Asynchronous Stream Router (`STRATA_VULCAN_DMA_CE=1`, `STRATA_VULCAN_DMA_CE_MIN_KIB`, default OFF).
//
// Design guarantees:
//   - Strict payload crossover law:
//       * bytes < 32 KiB: ALWAYS stays on SM push / inline stream (avoids ~6-17 us CE floor).
//       * bytes >= max(32 KiB, min_kib * 1024), contiguous, non-capturing: routed onto per-device
//         `cudaStreamNonBlocking` dedicated DMA Copy Engine streams (`ce_h2d`, `ce_d2h`, `ce_p2p`,
//         `ce_d2d`) so bulk transfers overlap with active SM decode/prefill compute at 0% SM cost.
//   - Zero silent pageable synchronization trap: NEVER issues raw `cudaMemcpyAsync` on unregistered
//     pageable host buffers. Queries `cudaPointerGetAttributes` and stages pageable host memory
//     through a bounded portable pinned bounce ring (2 x 4 MiB = 8 MiB/device, <= 16 MiB WSL2-safe).
//   - Dynamic `cudaDevAttrAsyncEngineCount` awareness (`2` on AD102 bare-metal -> full bidirectional
//     H2D || D2H/P2P || compute; `1` on WSL2 GA102 -> shared single CE stream avoiding stream bloat).
//   - Cross-device ordering discipline: every `cudaEvent_t` is created on the device whose stream
//     records it; only `cudaStreamWaitEvent` crosses devices.
//   - Anti-Xid teardown: `shutdown()` synchronizes every active CE stream before freeing handles.
//   - Pure C++17 header: routing planner compiles & tests cleanly on host-only builds.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

namespace strata::agx {

constexpr size_t kVulcanDmaCeHardFloorBytes = 32u * 1024u;
constexpr size_t kVulcanDmaCeDefaultMinBytes = 64u * 1024u;
constexpr size_t kVulcanDmaCeMaxMinBytes = 4096u * 1024u;
constexpr size_t kVulcanDmaCeBounceSliceBytes = 4u * 1024u * 1024u;       // 4 MiB double-buffered slice
constexpr size_t kVulcanDmaCeMaxPinnedBounceBytes = 16u * 1024u * 1024u;  // <= 16 MiB WSL2 /dev/dxg safe cap
constexpr size_t kVulcanDmaCeMaxGpus = 8u;

enum class VulcanDmaTransferKind : int32_t {
    kD2D = 0,
    kH2D = 1,
    kD2H = 2,
    kP2P = 3,
};

enum class VulcanHostMemClass : int32_t {
    kDeviceOrPeer = 0,
    kPinnedHost = 1,
    kPageableHost = 2,
    kUnknown = 3,
};

struct VulcanDmaRouteRequest {
    VulcanDmaTransferKind kind = VulcanDmaTransferKind::kD2D;
    size_t bytes = 0;
    bool contiguous = true;
    bool is_capturing = false;
    VulcanHostMemClass host_mem = VulcanHostMemClass::kDeviceOrPeer;
    int async_engine_count = 2;
    size_t min_ce_bytes = kVulcanDmaCeDefaultMinBytes;
    bool enabled = false;
    // Empirically verified on both sm_89 (2 async engines) and sm_86 (1 async engine):
    // cross-bus H2D/D2H/P2P transfers run purely on hardware DMA Copy Engines (<1.1% compute
    // overhead vs +13-15% SM-copy), whereas same-device cudaMemcpyAsync(D2D) can contend/stall
    // concurrent compute by ~40%. Keep same-device D2D on SM kernels unless caller opts in for
    // idle-SM background offload with >= 2 async engines.
    bool allow_same_dev_d2d = false;
};

struct VulcanDmaRouteDecision {
    bool use_ce = false;
    bool use_pinned_bounce = false;
    bool use_dedicated_direction_stream = false;
    size_t effective_min_bytes = kVulcanDmaCeDefaultMinBytes;
    const char* reason = "disabled";
};

struct VulcanDmaCeStats {
    uint64_t d2d_ce_calls = 0;
    uint64_t h2d_ce_calls = 0;
    uint64_t d2h_ce_calls = 0;
    uint64_t p2p_ce_calls = 0;
    uint64_t pinned_bounce_calls = 0;
    uint64_t sm_fallback_calls = 0;
    uint64_t capture_bypass_calls = 0;
    uint64_t ce_bytes_total = 0;
};

inline size_t vulcan_dma_ce_clamp_min_bytes(size_t requested_bytes) noexcept {
    if (requested_bytes < kVulcanDmaCeHardFloorBytes) return kVulcanDmaCeHardFloorBytes;
    if (requested_bytes > kVulcanDmaCeMaxMinBytes) return kVulcanDmaCeMaxMinBytes;
    return requested_bytes;
}

/// Pure host-testable DMA Copy Engine routing decision engine.
inline VulcanDmaRouteDecision vulcan_dma_ce_decide(const VulcanDmaRouteRequest& req) noexcept {
    VulcanDmaRouteDecision d{};
    d.effective_min_bytes = vulcan_dma_ce_clamp_min_bytes(req.min_ce_bytes);

    if (!req.enabled) {
        d.reason = "disabled";
        return d;
    }
    if (req.bytes == 0u) {
        d.reason = "empty";
        return d;
    }
    if (!req.contiguous) {
        d.reason = "non-contiguous-keep-sm";
        return d;
    }
    if (req.is_capturing) {
        d.reason = "stream-capturing-bypass";
        return d;
    }
    if (req.bytes < d.effective_min_bytes) {
        d.reason = "below-crossover-stay-sm";
        return d;
    }
    if (req.async_engine_count <= 0) {
        d.reason = "no-async-copy-engine";
        return d;
    }
    if (req.kind == VulcanDmaTransferKind::kD2D) {
        if (!req.allow_same_dev_d2d) {
            d.reason = "same-dev-d2d-keep-sm-for-compute-isolation";
            return d;
        }
        if (req.async_engine_count < 2) {
            d.reason = "single-ce-keep-sm-d2d";
            return d;
        }
    }

    d.use_ce = true;
    d.use_dedicated_direction_stream = (req.async_engine_count >= 2);

    if (req.kind == VulcanDmaTransferKind::kH2D || req.kind == VulcanDmaTransferKind::kD2H) {
        if (req.host_mem == VulcanHostMemClass::kPinnedHost) {
            d.use_pinned_bounce = false;
            d.reason = "ce-direct-pinned";
        } else {
            // Never issue raw cudaMemcpyAsync on pageable/unknown host memory (silently synchronizes).
            d.use_pinned_bounce = true;
            d.reason = "ce-staged-pinned-bounce";
        }
    } else if (req.kind == VulcanDmaTransferKind::kP2P) {
        d.use_pinned_bounce = false;
        d.reason = "ce-p2p-peer-async";
    } else {
        d.use_pinned_bounce = false;
        d.reason = "ce-d2d-async";
    }
    return d;
}

namespace cuda {

/// 1-thread system-scope semaphore release kernel (0 B ptxas reg-spills, REG <= 8) queued on a DMA CE stream
/// immediately after cudaMemcpyPeerAsync / cudaMemcpyAsync so BAR1-P2P semaphore protocols run
/// without 128-CTA SM copy kernels.
bool vulcan_dma_ce_signal_sem_agx(uint32_t* d_sem, uint32_t gen, void* stream) noexcept;

}  // namespace cuda

/// Per-device dedicated DMA Copy Engine stream & bounded pinned-bounce router.
class VulcanDmaCeRouter {
public:
    VulcanDmaCeRouter() = default;
    ~VulcanDmaCeRouter();

    VulcanDmaCeRouter(const VulcanDmaCeRouter&) = delete;
    VulcanDmaCeRouter& operator=(const VulcanDmaCeRouter&) = delete;

    /// Returns true if enabled via STRATA_VULCAN_DMA_CE=1 or explicit test override.
    bool enabled() const noexcept;
    size_t min_bytes() const noexcept;

    /// Explicit override for unit/GPU benchmarks without mutating process env.
    void set_override_for_tests(int enabled_override, size_t min_bytes_override = 0u) noexcept;

    /// Query cached `cudaDevAttrAsyncEngineCount` for `device` (safe under capture via Relaxed guard).
    int query_async_engine_count(int device) noexcept;

    /// Ensure per-device non-blocking CE streams & events are initialized outside graph capture.
    bool ensure_device(int device, std::string& err) noexcept;

    /// Query a dedicated CE stream handle (nullptr if unavailable/capturing).
    void* get_ce_stream(int device, VulcanDmaTransferKind kind) noexcept;

    /// Bulk contiguous D2D transfer routed onto dedicated CE stream with GPU event fencing.
    /// Returns true if handled by DMA CE; returns false with empty `err` if policy chose SM fallback,
    /// or false with non-empty `err` on a hard CUDA error.
    /// `allow_same_dev_d2d` defaults to false so active-compute concurrent callers keep SM D2D
    /// (avoiding driver D2D compute preemption); pass true only for explicit background offload.
    bool try_copy_d2d_async(int device, void* dst, const void* src, size_t bytes,
                            void* caller_stream, bool fence_back_to_caller,
                            std::string& err, bool allow_same_dev_d2d = false) noexcept;

    /// Bulk contiguous D2D transfer + 1-thread release semaphore write.
    bool try_copy_d2d_and_signal_async(int device, void* dst, const void* src, size_t bytes,
                                       void* caller_stream, uint32_t* d_signal_sem, uint32_t gen,
                                       std::string& err, bool allow_same_dev_d2d = false) noexcept;

    /// Batched contiguous multi-layer D2D clone on dedicated CE stream.
    bool try_copy_batch_d2d_async(int device, const void* const* srcs, void* const* dsts,
                                  const uint64_t* bytes_arr, int n, void* caller_stream,
                                  bool fence_back_to_caller, std::string& err,
                                  bool allow_same_dev_d2d = false) noexcept;

    /// Bulk contiguous P2P transfer on src_dev's dedicated CE stream with strict cross-device event
    /// ordering (`ready_ev` created/recorded on `src_dev`, waited by `dst_caller_stream` on `dst_dev`).
    /// Optional `peer_ready_sem` + `sem_gen` releases consumer semaphore via 1-thread release kernel.
    bool try_copy_p2p_async(int dst_dev, void* dst, int src_dev, const void* src, size_t bytes,
                            void* src_caller_stream, void* dst_caller_stream,
                            uint32_t* peer_ready_sem, uint32_t sem_gen,
                            std::string& err) noexcept;

    /// Bulk contiguous H2D transfer on dedicated CE stream. Uses direct async DMA for pinned host
    /// buffers, or double-buffered portable pinned bounce slabs for pageable buffers (never silent sync).
    bool try_copy_h2d_async(int device, void* dst_dev, const void* src_host, size_t bytes,
                            void* caller_stream, bool fence_back_to_caller,
                            std::string& err) noexcept;

    /// Bulk contiguous D2H transfer on dedicated CE stream (direct async for pinned, staged bounce
    /// for pageable). If `sync_before_return` is true, waits on CE completion event before returning.
    bool try_copy_d2h_async(int device, void* dst_host, const void* src_dev, size_t bytes,
                            void* caller_stream, bool sync_before_return,
                            std::string& err) noexcept;

    /// Order `target_stream` on `device` after the last recorded CE completion event (`ev_ce_done`)
    /// so producer streams never overwrite `d_bf16_out` or live GDN/QSA slabs before CE reads finish.
    bool wait_last_done_on_stream(int device, void* target_stream, std::string& err) noexcept;

    /// Synchronize all CE streams active on `device`.
    bool sync_device(int device) noexcept;

    /// Anti-Xid clean teardown: syncs all active CE streams before destroying events/streams/slabs.
    void shutdown() noexcept;

    VulcanDmaCeStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct DevState {
        std::mutex mu;
        bool initialized = false;
        int async_engine_count = 0;
        void* ce_h2d = nullptr;
        void* ce_d2h = nullptr;
        void* ce_p2p = nullptr;
        void* ce_d2d = nullptr;
        // Per-CE-stream event pairs (0=h2d, 1=d2h, 2=p2p, 3=d2d) prevent WAW/WAR races across concurrent CE transfers.
        std::array<void*, 4> ev_src_ready = {nullptr, nullptr, nullptr, nullptr};
        std::array<void*, 4> ev_ce_done   = {nullptr, nullptr, nullptr, nullptr};
        std::array<bool, 4>  ev_ce_recorded = {false, false, false, false};
        std::array<void*, 2> pinned_slabs = {nullptr, nullptr};
        std::array<void*, 2> slab_done_ev = {nullptr, nullptr};
        size_t slab_bytes = 0;
    };

    std::array<DevState, kVulcanDmaCeMaxGpus> devs_{};
    std::atomic<int> override_enabled_{-1};        // -1 = read env(), 0 = force off, 1 = force on
    std::atomic<size_t> override_min_bytes_{0u};   // 0 = read env()

    std::atomic<uint64_t> stat_d2d_{0};
    std::atomic<uint64_t> stat_h2d_{0};
    std::atomic<uint64_t> stat_d2h_{0};
    std::atomic<uint64_t> stat_p2p_{0};
    std::atomic<uint64_t> stat_bounce_{0};
    std::atomic<uint64_t> stat_sm_fallback_{0};
    std::atomic<uint64_t> stat_capture_bypass_{0};
    std::atomic<uint64_t> stat_bytes_{0};

    bool ensure_device_locked(int device, DevState& ds, std::string& err) noexcept;
    bool ensure_bounce_locked(int device, DevState& ds, std::string& err) noexcept;
};

/// Process-lifetime global DMA CE router instance (used by prefill/verify/COW call-site hooks).
VulcanDmaCeRouter& global_vulcan_dma_ce_router() noexcept;

}  // namespace strata::agx
