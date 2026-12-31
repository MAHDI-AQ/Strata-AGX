#pragma once
// include/strata/agx/pf_p2p_pieced_dma_ce.hpp - Early-Queued Pieced Hardware DMA Copy Engine
// P2P Prefill Stage Handoff (`STRATA_PF_P2P_PIECED_DMA_CE=1`, default 0).
//
// Design guarantees:
//   - Zero blocking `cudaEventSynchronize(pack_done)` stalls in stage handoff begin path.
//   - Dedicated per-device `cudaStreamNonBlocking` P2P DMA Copy Engine streams (zero SM steal).
//   - Early-queued `N`-piece (`default 4`) `cudaMemcpyPeerAsync` into double-buffered consumer
//     `d_bf16_in[slot]` BEFORE `next_run_.get()`, strictly fenced by:
//       1. `cudaStreamWaitEvent(ce_p2p, pack_done_ev)` (producer compute -> P2P DMA CE),
//       2. `cudaStreamWaitEvent(ce_p2p, dst_unpack_done_ev)` (consumer prior unpack on `slot` -> P2P DMA CE),
//       3. per-piece `cudaEventRecord(piece_ev[i], ce_p2p)` + final `cudaEventRecord(p2p_ev, ce_p2p)`,
//       4. consumer `cudaStreamWaitEvent(dst_cs, piece_ev[i])` -> pipelined unpack of piece `i` while
//          pieces `i+1..N-1` remain in flight over PCIe/P2P.
//   - Exact 0-ULP byte identity (pure DMA peer copy, zero arithmetic modification).
//   - CUDA Graph capture safe (fails closed when stream is capturing) and Anti-Xid teardown safe
//     (`cudaErrorCudartUnloading` guard + stream sync before destroy).

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

namespace strata::agx {

constexpr int    kPfP2pPiecedMaxPieces      = 8;
constexpr int    kPfP2pPiecedDefaultPieces  = 4;
constexpr size_t kPfP2pPiecedMinSliceBytes  = 64u * 1024u;
constexpr int64_t kPfP2pPiecedMinTokens     = 256;
constexpr size_t kPfP2pPiecedMaxGpus        = 16u;

struct PfP2pPieceRange {
    int64_t row_begin   = 0;
    int64_t num_rows    = 0;
    size_t  byte_offset = 0;
    size_t  byte_len    = 0;
};

struct PfP2pPiecedPlan {
    bool   active            = false;
    bool   can_early_enqueue = false;
    int    num_pieces        = 0;
    size_t total_bytes       = 0;
    std::array<PfP2pPieceRange, kPfP2pPiecedMaxPieces> pieces{};
    const char* reason       = "disabled";
};

struct PfP2pPiecedDmaCeStats {
    uint64_t early_enqueues    = 0;
    uint64_t deferred_enqueues = 0;
    uint64_t total_pieces      = 0;
    uint64_t total_bytes       = 0;
    uint64_t capture_bypasses  = 0;
    uint64_t fallbacks         = 0;
};

/// Pure host-testable pieced P2P DMA Copy Engine planner.
/// Partitions `T` contiguous rows (`row_bytes` each) into `1..kPfP2pPiecedMaxPieces` contiguous
/// byte ranges so every issued piece is `>= kPfP2pPiecedMinSliceBytes` (64 KiB) while preserving
/// exact row coverage `sum(num_rows) == T` and `sum(byte_len) == T * row_bytes`.
inline PfP2pPiecedPlan pf_p2p_compute_pieced_plan(
    bool enabled,
    bool p2p_available,
    bool is_capturing,
    int64_t num_tokens,
    size_t row_bytes,
    int requested_pieces,
    bool dst_slot_preallocated) noexcept {
    PfP2pPiecedPlan plan{};
    if (!enabled) {
        plan.reason = "disabled";
        return plan;
    }
    if (!p2p_available) {
        plan.reason = "p2p-unavailable";
        return plan;
    }
    if (is_capturing) {
        plan.reason = "stream-capturing-bypass";
        return plan;
    }
    if (num_tokens <= 0 || row_bytes == 0u) {
        plan.reason = "empty-payload";
        return plan;
    }

    const size_t total = static_cast<size_t>(num_tokens) * row_bytes;
    plan.total_bytes = total;
    if (total < kPfP2pPiecedMinSliceBytes) {
        plan.reason = "below-min-dma-ce-bytes";
        return plan;
    }

    int target = (requested_pieces > 0) ? requested_pieces : kPfP2pPiecedDefaultPieces;
    target = std::clamp(target, 1, kPfP2pPiecedMaxPieces);

    if (num_tokens < kPfP2pPiecedMinTokens) {
        target = 1;
    } else {
        while (target > 1) {
            const int64_t min_rows = num_tokens / target;
            if (min_rows > 0 && static_cast<size_t>(min_rows) * row_bytes >= kPfP2pPiecedMinSliceBytes) {
                break;
            }
            target /= 2;
        }
        if (target < 1) target = 1;
    }

    int64_t cur = 0;
    int actual = 0;
    for (int i = 0; i < target && cur < num_tokens; ++i) {
        const int64_t rem_rows = num_tokens - cur;
        const int     rem_pcs  = target - i;
        const int64_t nr       = (rem_rows + rem_pcs - 1) / rem_pcs;
        if (nr <= 0) continue;
        PfP2pPieceRange r{};
        r.row_begin   = cur;
        r.num_rows    = nr;
        r.byte_offset = static_cast<size_t>(cur) * row_bytes;
        r.byte_len    = static_cast<size_t>(nr) * row_bytes;
        plan.pieces[static_cast<size_t>(actual)] = r;
        cur += nr;
        ++actual;
    }

    plan.active            = (actual > 0);
    plan.can_early_enqueue = plan.active && dst_slot_preallocated;
    plan.num_pieces        = actual;
    plan.reason            = plan.can_early_enqueue ? "early-pieced-p2p-dma-ce" : "deferred-pieced-p2p-dma-ce";
    return plan;
}

/// Self-contained per-device dedicated Hardware DMA Copy Engine P2P router for prefill handoffs.
class PfP2pPiecedDmaCeRouter {
public:
    PfP2pPiecedDmaCeRouter() = default;
    ~PfP2pPiecedDmaCeRouter();
    PfP2pPiecedDmaCeRouter(const PfP2pPiecedDmaCeRouter&) = delete;
    PfP2pPiecedDmaCeRouter& operator=(const PfP2pPiecedDmaCeRouter&) = delete;

    bool enabled() const noexcept;
    void set_override_for_tests(int enabled_override) noexcept;

    /// Ensure dedicated non-blocking P2P DMA CE stream exists for `src_dev`.
    bool ensure_device(int src_dev, std::string& err) noexcept;

    /// Return the dedicated `cudaStream_t` (`void*`) for `src_dev`, or `nullptr` if uninitialized.
    void* get_p2p_stream(int src_dev) noexcept;

    /// Enqueue `1..kPfP2pPiecedMaxPieces` contiguous `cudaMemcpyPeerAsync` slices on `src_dev`'s
    /// dedicated DMA CE stream, waiting GPU-side on `pack_done_ev` (producer compute) and optional
    /// `dst_unpack_done_ev` (prior consumer read of target slot), recording per-piece events into
    /// `out_piece_evs[0..out_pieces_issued-1]` and final completion into `out_done_ev`.
    /// Never calls host `cudaEventSynchronize`!
    bool enqueue_pieced_p2p_async(
        int src_dev,
        int dst_dev,
        const void* src_ptr,
        void* dst_ptr,
        int64_t num_tokens,
        size_t row_bytes,
        int requested_pieces,
        void* pack_done_ev,
        void* dst_unpack_done_ev,
        void* const* out_piece_evs,
        int max_piece_evs,
        void* out_done_ev,
        bool is_early_enqueue,
        int& out_pieces_issued,
        std::string& err) noexcept;

    bool sync_device(int src_dev) noexcept;
    void shutdown() noexcept;

    PfP2pPiecedDmaCeStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct DevState {
        std::mutex mu;
        bool  initialized = false;
        void* ce_p2p_stream = nullptr;
    };

    bool ensure_device_locked(int src_dev, DevState& ds, std::string& err) noexcept;

    std::array<DevState, kPfP2pPiecedMaxGpus> devs_{};
    std::atomic<int>      override_enabled_{-1};
    std::atomic<uint64_t> stat_early_{0};
    std::atomic<uint64_t> stat_deferred_{0};
    std::atomic<uint64_t> stat_pieces_{0};
    std::atomic<uint64_t> stat_bytes_{0};
    std::atomic<uint64_t> stat_capture_bypass_{0};
    std::atomic<uint64_t> stat_fallbacks_{0};
};

PfP2pPiecedDmaCeRouter& global_pf_p2p_pieced_dma_ce_router() noexcept;

}  // namespace strata::agx
