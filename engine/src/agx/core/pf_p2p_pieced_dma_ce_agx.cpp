// src/agx/core/pf_p2p_pieced_dma_ce_agx.cpp - Dedicated Pieced Hardware DMA Copy Engine P2P
// Stage Handoff Router (`STRATA_PF_P2P_PIECED_DMA_CE=1`, default 0).
//
// Self-contained host C++ sidecar TU auto-globbed into `strata_engine`. Zero `__global__` kernels.
// Enqueues 4x-pieced `cudaMemcpyPeerAsync` on a per-device `cudaStreamNonBlocking` P2P DMA CE
// stream with GPU-side event fences (`pack_done_ev`, optional cross-device `dst_unpack_done_ev`,
// per-piece `piece_ev[i]`, final `p2p_ev`) and zero host `cudaEventSynchronize` stalls.

#include "strata/agx/pf_p2p_pieced_dma_ce.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/env.hpp"

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define STRATA_PF_P2P_PIECED_HAS_CUDA 1
#else
#define STRATA_PF_P2P_PIECED_HAS_CUDA 0
#endif

#include <algorithm>
#include <cstdint>

namespace strata::agx {
namespace {

#if STRATA_PF_P2P_PIECED_HAS_CUDA

struct ScopedDevSwitch {
    int  prev    = -1;
    bool restore = false;
    bool ok      = false;

    explicit ScopedDevSwitch(int dev) noexcept {
        const cudaError_t ge = cudaGetDevice(&prev);
        if (ge == cudaErrorCudartUnloading) return;
        if (ge == cudaSuccess && prev == dev) {
            ok = true;
            return;
        }
        if (cudaSetDevice(dev) == cudaSuccess) {
            ok      = true;
            restore = (ge == cudaSuccess && prev != dev);
        } else {
            (void) cudaGetLastError();
        }
    }

    ~ScopedDevSwitch() noexcept {
        if (restore && prev >= 0) {
            if (cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
        }
    }
};

inline bool is_stream_capturing_safe(cudaStream_t st) noexcept {
    ScopedCaptureRelaxed relaxed;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing(st, &cap);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed
    }
    return cap != cudaStreamCaptureStatusNone;
}

#endif  // STRATA_PF_P2P_PIECED_HAS_CUDA

}  // namespace

PfP2pPiecedDmaCeRouter::~PfP2pPiecedDmaCeRouter() {
    shutdown();
}

bool PfP2pPiecedDmaCeRouter::enabled() const noexcept {
    const int ov = override_enabled_.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return env().pf_p2p_pieced_dma_ce;
}

void PfP2pPiecedDmaCeRouter::set_override_for_tests(int enabled_override) noexcept {
    override_enabled_.store(enabled_override, std::memory_order_release);
}

bool PfP2pPiecedDmaCeRouter::ensure_device_locked(int src_dev, DevState& ds, std::string& err) noexcept {
#if STRATA_PF_P2P_PIECED_HAS_CUDA
    if (ds.initialized && ds.ce_p2p_stream != nullptr) return true;
    ScopedDevSwitch sw(src_dev);
    if (!sw.ok) {
        err = "pf_p2p_pieced_dma_ce: cudaSetDevice failed";
        return false;
    }
    cudaStream_t st = nullptr;
    const cudaError_t ce = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    if (ce != cudaSuccess || st == nullptr) {
        err = std::string("pf_p2p_pieced_dma_ce: stream create failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }
    ds.ce_p2p_stream = static_cast<void*>(st);
    ds.initialized   = true;
    return true;
#else
    (void) src_dev;
    (void) ds;
    err = "pf_p2p_pieced_dma_ce: CUDA disabled";
    return false;
#endif
}

bool PfP2pPiecedDmaCeRouter::ensure_device(int src_dev, std::string& err) noexcept {
    if (src_dev < 0 || static_cast<size_t>(src_dev) >= kPfP2pPiecedMaxGpus) {
        err = "pf_p2p_pieced_dma_ce: invalid GPU index";
        return false;
    }
    DevState& ds = devs_[static_cast<size_t>(src_dev)];
    std::lock_guard<std::mutex> lk(ds.mu);
    return ensure_device_locked(src_dev, ds, err);
}

void* PfP2pPiecedDmaCeRouter::get_p2p_stream(int src_dev) noexcept {
    if (src_dev < 0 || static_cast<size_t>(src_dev) >= kPfP2pPiecedMaxGpus) return nullptr;
    DevState& ds = devs_[static_cast<size_t>(src_dev)];
    std::lock_guard<std::mutex> lk(ds.mu);
    return ds.initialized ? ds.ce_p2p_stream : nullptr;
}

bool PfP2pPiecedDmaCeRouter::enqueue_pieced_p2p_async(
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
    std::string& err) noexcept {
    err.clear();
    out_pieces_issued = 0;

#if STRATA_PF_P2P_PIECED_HAS_CUDA
    if (src_dev < 0 || static_cast<size_t>(src_dev) >= kPfP2pPiecedMaxGpus ||
        dst_dev < 0 || static_cast<size_t>(dst_dev) >= kPfP2pPiecedMaxGpus ||
        src_dev == dst_dev ||
        src_ptr == nullptr || dst_ptr == nullptr || out_done_ev == nullptr) {
        stat_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    int capped_pieces = requested_pieces > 0 ? requested_pieces : kPfP2pPiecedDefaultPieces;
    if (out_piece_evs == nullptr || max_piece_evs <= 1) {
        capped_pieces = 1;
    } else {
        capped_pieces = std::min(capped_pieces, max_piece_evs);
    }

    DevState& ds = devs_[static_cast<size_t>(src_dev)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (!ensure_device_locked(src_dev, ds, err)) {
        stat_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    ScopedDevSwitch sw(src_dev);
    if (!sw.ok) {
        err = "pf_p2p_pieced_dma_ce: cudaSetDevice failed";
        stat_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    const cudaStream_t ce_st = static_cast<cudaStream_t>(ds.ce_p2p_stream);
    const bool capturing = is_stream_capturing_safe(ce_st);
    const PfP2pPiecedPlan plan = pf_p2p_compute_pieced_plan(
        enabled(), /*p2p_available=*/true, capturing, num_tokens, row_bytes, capped_pieces, is_early_enqueue);
    if (!plan.active) {
        if (capturing) stat_capture_bypass_.fetch_add(1u, std::memory_order_relaxed);
        else stat_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    cudaError_t ce = cudaSuccess;
    if (pack_done_ev != nullptr) {
        ce = cudaStreamWaitEvent(ce_st, static_cast<cudaEvent_t>(pack_done_ev), 0u);
    }
    if (ce == cudaSuccess && dst_unpack_done_ev != nullptr) {
        // Cross-device event wait guarantees prior consumer read of `dst_ptr` slot completed
        // before DMA CE overwrites it (zero WAW/WAR race on double-buffered `d_bf16_in[slot]`).
        ce = cudaStreamWaitEvent(ce_st, static_cast<cudaEvent_t>(dst_unpack_done_ev), 0u);
    }

    const auto* sp = static_cast<const uint8_t*>(src_ptr);
    auto*       dp = static_cast<uint8_t*>(dst_ptr);
    for (int i = 0; ce == cudaSuccess && i < plan.num_pieces; ++i) {
        const PfP2pPieceRange& pc = plan.pieces[static_cast<size_t>(i)];
        if (pc.byte_len == 0u) continue;
        ce = cudaMemcpyPeerAsync(dp + pc.byte_offset, dst_dev, sp + pc.byte_offset, src_dev,
                                 pc.byte_len, ce_st);
        if (ce == cudaSuccess && out_piece_evs != nullptr && i < max_piece_evs && out_piece_evs[i] != nullptr) {
            ce = cudaEventRecord(static_cast<cudaEvent_t>(out_piece_evs[i]), ce_st);
        }
    }

    if (ce == cudaSuccess) {
        ce = cudaEventRecord(static_cast<cudaEvent_t>(out_done_ev), ce_st);
    }
    if (ce != cudaSuccess) {
        err = std::string("pf_p2p_pieced_dma_ce: peer copy/event enqueue failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        stat_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    // Non-blocking hardware queue kick so PCIe DMA begins immediately while producer/consumer run.
    (void) cudaStreamQuery(ce_st);

    out_pieces_issued = plan.num_pieces;
    if (is_early_enqueue) stat_early_.fetch_add(1u, std::memory_order_relaxed);
    else stat_deferred_.fetch_add(1u, std::memory_order_relaxed);
    stat_pieces_.fetch_add(static_cast<uint64_t>(plan.num_pieces), std::memory_order_relaxed);
    stat_bytes_.fetch_add(static_cast<uint64_t>(plan.total_bytes), std::memory_order_relaxed);
    return true;
#else
    (void) src_dev; (void) dst_dev; (void) src_ptr; (void) dst_ptr; (void) num_tokens;
    (void) row_bytes; (void) requested_pieces; (void) pack_done_ev; (void) dst_unpack_done_ev;
    (void) out_piece_evs; (void) max_piece_evs; (void) out_done_ev; (void) is_early_enqueue;
    stat_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
    return false;
#endif
}

bool PfP2pPiecedDmaCeRouter::sync_device(int src_dev) noexcept {
#if STRATA_PF_P2P_PIECED_HAS_CUDA
    if (src_dev < 0 || static_cast<size_t>(src_dev) >= kPfP2pPiecedMaxGpus) return true;
    DevState& ds = devs_[static_cast<size_t>(src_dev)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (!ds.initialized || ds.ce_p2p_stream == nullptr) return true;
    ScopedDevSwitch sw(src_dev);
    if (!sw.ok) return false;
    const cudaError_t e = cudaStreamSynchronize(static_cast<cudaStream_t>(ds.ce_p2p_stream));
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#else
    (void) src_dev;
    return true;
#endif
}

void PfP2pPiecedDmaCeRouter::shutdown() noexcept {
#if STRATA_PF_P2P_PIECED_HAS_CUDA
    int cur_dev = -1;
    const cudaError_t probe = cudaGetDevice(&cur_dev);
    if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) {
        return;
    }
    for (size_t d = 0u; d < kPfP2pPiecedMaxGpus; ++d) {
        DevState& ds = devs_[d];
        std::lock_guard<std::mutex> lk(ds.mu);
        if (!ds.initialized && ds.ce_p2p_stream == nullptr) continue;
        ScopedDevSwitch sw(static_cast<int>(d));
        if (!sw.ok) continue;
        if (ds.ce_p2p_stream != nullptr) {
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(ds.ce_p2p_stream));
            (void) cudaStreamDestroy(static_cast<cudaStream_t>(ds.ce_p2p_stream));
            ds.ce_p2p_stream = nullptr;
        }
        ds.initialized = false;
        (void) cudaGetLastError();
    }
#endif
}

PfP2pPiecedDmaCeStats PfP2pPiecedDmaCeRouter::stats() const noexcept {
    PfP2pPiecedDmaCeStats s{};
    s.early_enqueues    = stat_early_.load(std::memory_order_relaxed);
    s.deferred_enqueues = stat_deferred_.load(std::memory_order_relaxed);
    s.total_pieces      = stat_pieces_.load(std::memory_order_relaxed);
    s.total_bytes       = stat_bytes_.load(std::memory_order_relaxed);
    s.capture_bypasses  = stat_capture_bypass_.load(std::memory_order_relaxed);
    s.fallbacks         = stat_fallbacks_.load(std::memory_order_relaxed);
    return s;
}

void PfP2pPiecedDmaCeRouter::reset_stats() noexcept {
    stat_early_.store(0u, std::memory_order_relaxed);
    stat_deferred_.store(0u, std::memory_order_relaxed);
    stat_pieces_.store(0u, std::memory_order_relaxed);
    stat_bytes_.store(0u, std::memory_order_relaxed);
    stat_capture_bypass_.store(0u, std::memory_order_relaxed);
    stat_fallbacks_.store(0u, std::memory_order_relaxed);
}

PfP2pPiecedDmaCeRouter& global_pf_p2p_pieced_dma_ce_router() noexcept {
    static PfP2pPiecedDmaCeRouter* r = new PfP2pPiecedDmaCeRouter();
    return *r;
}

}  // namespace strata::agx
