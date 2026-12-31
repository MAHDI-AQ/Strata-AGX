// src/agx/core/lm_prefill_agx.cpp - Exact FP32 2-Slot Inter-Stage Ring (`STRATA_PF_LM_PP4_MICRO`)
// and Non-Borrowed Persistent `LmBufs` Slab Cache (`STRATA_PF_LM_PERSIST`).

#include "strata/agx/lm_prefill_agx.hpp"

#ifndef STRATA_LM_PREFILL_CPU_STANDALONE
#include "strata/core/on_device.hpp"
#include <cuda_runtime.h>
#endif

#include <cstring>
#include <limits>

namespace strata::agx {

namespace {

#ifndef STRATA_LM_PREFILL_CPU_STANDALONE
bool cuda_unloading() noexcept {
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaErrorCudartUnloading) return true;
    (void) cudaGetLastError();
    return false;
}
#endif

}  // namespace

LmPp4MicroFp32Ring::~LmPp4MicroFp32Ring() noexcept {
    release();
}

bool LmPp4MicroFp32Ring::ensure(int dst_dev, size_t max_rows, size_t row_floats,
                                uint64_t floor_bytes, std::string& err) noexcept {
#ifdef STRATA_LM_PREFILL_CPU_STANDALONE
    (void) dst_dev; (void) max_rows; (void) row_floats; (void) floor_bytes;
    err = "lm_pp4_micro: standalone CPU build";
    return false;
#else
    if (dst_dev < 0 || max_rows == 0u || row_floats == 0u) {
        err = "lm_pp4_micro: invalid geometry";
        return false;
    }
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    if (max_rows > kMaxSz / sizeof(float) ||
        row_floats > (kMaxSz / sizeof(float)) / max_rows) {
        err = "lm_pp4_micro: geometry byte size overflow";
        return false;
    }
    const size_t need_bytes = max_rows * row_floats * sizeof(float);
    if (dst_dev_ == dst_dev && cap_bytes_ >= need_bytes &&
        d_in_[0] != nullptr && d_in_[1] != nullptr) {
        return true;
    }
    if (dst_dev_ >= 0 && dst_dev_ != dst_dev) {
        release();
    }
    const strata::core::OnDevice on(dst_dev);
    size_t free_b = 0u, total_b = 0u;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lm_pp4_micro: cudaMemGetInfo failed";
        return false;
    }
    if (need_bytes > kMaxSz / static_cast<size_t>(kLmPp4MicroRingSlots)) {
        err = "lm_pp4_micro: ring byte size overflow";
        return false;
    }
    const size_t alloc_total = static_cast<size_t>(kLmPp4MicroRingSlots) * need_bytes;
    if (static_cast<uint64_t>(free_b) <= floor_bytes ||
        (static_cast<uint64_t>(free_b) - floor_bytes) < static_cast<uint64_t>(alloc_total)) {
        err = "lm_pp4_micro: free VRAM below safety floor";
        return false;
    }
    release();
    dst_dev_ = dst_dev;
    cudaStream_t dst_st = nullptr;
    if (cudaStreamCreateWithFlags(&dst_st, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        release();
        err = "lm_pp4_micro: dst H2D stream creation failed";
        return false;
    }
    dst_h2d_stream_ = static_cast<void*>(dst_st);
    for (int s = 0; s < kLmPp4MicroRingSlots; ++s) {
        cudaEvent_t ev_tx = nullptr, ev_rx = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_in_[s]), need_bytes) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_tx, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_rx, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            if (ev_tx) (void) cudaEventDestroy(ev_tx);
            if (ev_rx) (void) cudaEventDestroy(ev_rx);
            release();
            err = "lm_pp4_micro: FP32 2-slot ring allocation failed";
            return false;
        }
        ev_tx_done_[s] = static_cast<void*>(ev_tx);
        ev_tx_active_[s] = ev_tx_done_[s];
        ev_rx_done_[s] = static_cast<void*>(ev_rx);
        rx_pending_[s] = false;
    }
    cap_bytes_ = need_bytes;
    return true;
#endif
}

bool LmPp4MicroFp32Ring::send_fp32_slot(int slot, int src_dev, const float* src_on_src_dev,
                                        size_t rows, size_t row_floats, void* src_compute_stream,
                                        void* copy_stream, bool p2p_ok, std::string& err) noexcept {
#ifdef STRATA_LM_PREFILL_CPU_STANDALONE
    (void) slot; (void) src_dev; (void) src_on_src_dev; (void) rows; (void) row_floats;
    (void) src_compute_stream; (void) copy_stream; (void) p2p_ok;
    err = "lm_pp4_micro: standalone CPU build";
    return false;
#else
    if (slot < 0 || slot >= kLmPp4MicroRingSlots || dst_dev_ < 0 || src_dev < 0 ||
        d_in_[slot] == nullptr || src_on_src_dev == nullptr || rows == 0u || row_floats == 0u) {
        err = "lm_pp4_micro: invalid FP32 send arguments";
        return false;
    }
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    if (rows > kMaxSz / sizeof(float) ||
        row_floats > (kMaxSz / sizeof(float)) / rows) {
        err = "lm_pp4_micro: FP32 send byte size overflow";
        return false;
    }
    const size_t bytes = rows * row_floats * sizeof(float);
    if (bytes > cap_bytes_) {
        err = "lm_pp4_micro: FP32 payload exceeds ring slot capacity";
        return false;
    }
    auto src_cs = static_cast<cudaStream_t>(src_compute_stream);
    auto cp_s = static_cast<cudaStream_t>(copy_stream);
    auto ev_tx = static_cast<cudaEvent_t>(ev_tx_done_[slot]);
    auto ev_rx = static_cast<cudaEvent_t>(ev_rx_done_[slot]);

    // Ensure consumer finished reading previous use of this slot before overwriting `d_in_[slot]`.
    if (rx_pending_[slot]) {
        const strata::core::OnDevice on_src(src_dev);
        if (cudaStreamWaitEvent(cp_s, ev_rx, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lm_pp4_micro: wait on consumer ev_rx_done failed";
            return false;
        }
        rx_pending_[slot] = false;
    }

    // Order copy stream after producer compute stream on `src_dev` using persistent `ev_src_ready_[slot]`.
    {
        const strata::core::OnDevice on_src(src_dev);
        if (ev_src_dev_[slot] >= 0 && ev_src_dev_[slot] != src_dev) {
            // Only retire this slot's source events so sibling in-flight slots keep valid handles.
            const strata::core::OnDevice on_old(ev_src_dev_[slot]);
            if (ev_src_ready_[slot]) {
                (void) cudaEventSynchronize(static_cast<cudaEvent_t>(ev_src_ready_[slot]));
                (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_src_ready_[slot]));
                ev_src_ready_[slot] = nullptr;
            }
            if (ev_tx_src_[slot]) {
                if (ev_tx_active_[slot] == ev_tx_src_[slot]) {
                    ev_tx_active_[slot] = nullptr;
                }
                (void) cudaEventSynchronize(static_cast<cudaEvent_t>(ev_tx_src_[slot]));
                (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_tx_src_[slot]));
                ev_tx_src_[slot] = nullptr;
            }
            ev_src_dev_[slot] = -1;
        }
        if (ev_src_ready_[slot] == nullptr) {
            cudaEvent_t ev_sr = nullptr;
            if (cudaEventCreateWithFlags(&ev_sr, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "lm_pp4_micro: producer event create failed";
                return false;
            }
            ev_src_ready_[slot] = static_cast<void*>(ev_sr);
            ev_src_dev_[slot] = src_dev;
        }
        if (src_dev != dst_dev_ && ev_tx_src_[slot] == nullptr) {
            cudaEvent_t ev_ts = nullptr;
            if (cudaEventCreateWithFlags(&ev_ts, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "lm_pp4_micro: producer tx event create failed";
                return false;
            }
            ev_tx_src_[slot] = static_cast<void*>(ev_ts);
            ev_src_dev_[slot] = src_dev;
        }
        auto ev_sr = static_cast<cudaEvent_t>(ev_src_ready_[slot]);
        if (cudaEventRecord(ev_sr, src_cs) != cudaSuccess ||
            cudaStreamWaitEvent(cp_s, ev_sr, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lm_pp4_micro: producer compute fence failed";
            return false;
        }
    }

    // Exact 0-ULP FP32 copy (ZERO BF16 conversion).
    if (src_dev == dst_dev_) {
        const strata::core::OnDevice on_dst(dst_dev_);
        if (cudaMemcpyAsync(d_in_[slot], src_on_src_dev, bytes, cudaMemcpyDeviceToDevice, cp_s) != cudaSuccess ||
            cudaEventRecord(ev_tx, cp_s) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lm_pp4_micro: same-device FP32 D2D failed";
            return false;
        }
        ev_tx_active_[slot] = ev_tx_done_[slot];
        return true;
    }
    if (p2p_ok) {
        const strata::core::OnDevice on_src(src_dev);
        auto ev_ts = static_cast<cudaEvent_t>(ev_tx_src_[slot]);
        if (cudaMemcpyPeerAsync(d_in_[slot], dst_dev_, src_on_src_dev, src_dev, bytes, cp_s) != cudaSuccess ||
            cudaEventRecord(ev_ts, cp_s) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lm_pp4_micro: direct BAR1-P2P FP32 cudaMemcpyPeerAsync failed";
            return false;
        }
        ev_tx_active_[slot] = ev_tx_src_[slot];
        return true;
    }

    // Non-P2P fallback: exact FP32 pinned host bounce using dst_dev_'s own H2D stream.
    if (h_bounce_[slot] == nullptr) {
        if (cudaHostAlloc(reinterpret_cast<void**>(&h_bounce_[slot]), cap_bytes_, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lm_pp4_micro: pinned host bounce alloc failed";
            return false;
        }
    }
    {
        const strata::core::OnDevice on_src(src_dev);
        if (cudaMemcpyAsync(h_bounce_[slot], src_on_src_dev, bytes, cudaMemcpyDeviceToHost, cp_s) != cudaSuccess ||
            cudaStreamSynchronize(cp_s) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lm_pp4_micro: non-P2P FP32 D2H failed";
            return false;
        }
    }
    {
        const strata::core::OnDevice on_dst(dst_dev_);
        auto dst_cp = static_cast<cudaStream_t>(dst_h2d_stream_);
        if (cudaMemcpyAsync(d_in_[slot], h_bounce_[slot], bytes, cudaMemcpyHostToDevice, dst_cp) != cudaSuccess ||
            cudaEventRecord(ev_tx, dst_cp) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lm_pp4_micro: non-P2P FP32 H2D failed";
            return false;
        }
        ev_tx_active_[slot] = ev_tx_done_[slot];
    }
    return true;
#endif
}

bool LmPp4MicroFp32Ring::wait_rx_slot(int slot, void* dst_compute_stream, std::string& err) noexcept {
#ifdef STRATA_LM_PREFILL_CPU_STANDALONE
    (void) slot; (void) dst_compute_stream;
    err = "lm_pp4_micro: standalone CPU build";
    return false;
#else
    void* ev_wait = (slot >= 0 && slot < kLmPp4MicroRingSlots)
                        ? (ev_tx_active_[slot] != nullptr ? ev_tx_active_[slot] : ev_tx_done_[slot])
                        : nullptr;
    if (slot < 0 || slot >= kLmPp4MicroRingSlots || dst_dev_ < 0 || ev_wait == nullptr) {
        err = "lm_pp4_micro: wait_rx_slot invalid state";
        return false;
    }
    const strata::core::OnDevice on(dst_dev_);
    if (cudaStreamWaitEvent(static_cast<cudaStream_t>(dst_compute_stream),
                            static_cast<cudaEvent_t>(ev_wait), 0) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lm_pp4_micro: wait_rx_slot cudaStreamWaitEvent failed";
        return false;
    }
    return true;
#endif
}

bool LmPp4MicroFp32Ring::mark_rx_done(int slot, void* dst_compute_stream, std::string& err) noexcept {
#ifdef STRATA_LM_PREFILL_CPU_STANDALONE
    (void) slot; (void) dst_compute_stream;
    err = "lm_pp4_micro: standalone CPU build";
    return false;
#else
    if (slot < 0 || slot >= kLmPp4MicroRingSlots || dst_dev_ < 0 || ev_rx_done_[slot] == nullptr) {
        err = "lm_pp4_micro: mark_rx_done invalid state";
        return false;
    }
    const strata::core::OnDevice on(dst_dev_);
    if (cudaEventRecord(static_cast<cudaEvent_t>(ev_rx_done_[slot]),
                        static_cast<cudaStream_t>(dst_compute_stream)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lm_pp4_micro: mark_rx_done cudaEventRecord failed";
        return false;
    }
    rx_pending_[slot] = true;
    return true;
#endif
}

void LmPp4MicroFp32Ring::release() noexcept {
#ifndef STRATA_LM_PREFILL_CPU_STANDALONE
    if (dst_dev_ < 0 || cuda_unloading()) {
        dst_dev_ = -1;
        cap_bytes_ = 0;
        dst_h2d_stream_ = nullptr;
        for (int s = 0; s < kLmPp4MicroRingSlots; ++s) {
            d_in_[s] = nullptr;
            h_bounce_[s] = nullptr;
            ev_src_ready_[s] = nullptr;
            ev_tx_src_[s] = nullptr;
            ev_tx_done_[s] = nullptr;
            ev_tx_active_[s] = nullptr;
            ev_rx_done_[s] = nullptr;
            rx_pending_[s] = false;
            ev_src_dev_[s] = -1;
        }
        return;
    }
    for (int s = 0; s < kLmPp4MicroRingSlots; ++s) {
        if (ev_src_dev_[s] >= 0) {
            const strata::core::OnDevice on_s(ev_src_dev_[s]);
            if (ev_src_ready_[s]) {
                (void) cudaEventSynchronize(static_cast<cudaEvent_t>(ev_src_ready_[s]));
                (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_src_ready_[s]));
                ev_src_ready_[s] = nullptr;
            }
            if (ev_tx_src_[s]) {
                (void) cudaEventSynchronize(static_cast<cudaEvent_t>(ev_tx_src_[s]));
                (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_tx_src_[s]));
                ev_tx_src_[s] = nullptr;
            }
            ev_src_dev_[s] = -1;
        }
    }
    const strata::core::OnDevice on(dst_dev_);
    if (dst_h2d_stream_) {
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(dst_h2d_stream_));
        (void) cudaStreamDestroy(static_cast<cudaStream_t>(dst_h2d_stream_));
        dst_h2d_stream_ = nullptr;
    }
    for (int s = 0; s < kLmPp4MicroRingSlots; ++s) {
        if (ev_tx_done_[s]) (void) cudaEventSynchronize(static_cast<cudaEvent_t>(ev_tx_done_[s]));
        if (ev_rx_done_[s]) (void) cudaEventSynchronize(static_cast<cudaEvent_t>(ev_rx_done_[s]));
        ev_tx_active_[s] = nullptr;
        if (ev_tx_done_[s])   { (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_tx_done_[s]));   ev_tx_done_[s] = nullptr; }
        if (ev_rx_done_[s])   { (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_rx_done_[s]));   ev_rx_done_[s] = nullptr; }
        if (d_in_[s])         { (void) cudaFree(d_in_[s]); d_in_[s] = nullptr; }
        if (h_bounce_[s])     { (void) cudaFreeHost(h_bounce_[s]); h_bounce_[s] = nullptr; }
        rx_pending_[s] = false;
    }
    (void) cudaGetLastError();
#endif
    for (int s = 0; s < kLmPp4MicroRingSlots; ++s) ev_src_dev_[s] = -1;
    dst_dev_ = -1;
    cap_bytes_ = 0;
}

LmPersistSlabCache::~LmPersistSlabCache() noexcept {
    (void) release_all();
}

LmPersistAcquireResult LmPersistSlabCache::acquire(int dev,
                                                   int64_t s_use,
                                                   size_t need_bytes,
                                                   bool dev_borrowed,
                                                   uint64_t floor_bytes,
                                                   bool persist_env) noexcept {
    LmPersistAcquireResult res{};
    if (!persist_env || dev < 0 || dev >= kLmMaxDevices || need_bytes == 0u) return res;
    if (dev_borrowed) {
        ++borrowed_rejects_;
        return res;
    }
    if (s_use <= 0 || s_use > kLmPersistMaxTokens) {
        ++cap_rejects_;
        return res;
    }

    Entry& e = entries_[static_cast<size_t>(dev)];
    if (e.ptr != nullptr && !e.in_use && e.cap >= need_bytes) {
        e.in_use = true;
        ++hits_;
        res.ptr = e.ptr;
        res.bytes = e.cap;
        res.from_cache = true;
        res.cached = true;
        return res;
    }

    // Need a new or larger slab: release any idle smaller slab first so its bytes count as free.
    if (e.ptr != nullptr && !e.in_use) {
        (void) release_dev(dev);
    }
    if (e.in_use) return res;

    size_t free_b = 0u, total_b = 0u;
    bool mem_ok = false;
    if (mock_.mem_info) {
        mem_ok = mock_.mem_info(dev, free_b, total_b);
    } else {
#ifndef STRATA_LM_PREFILL_CPU_STANDALONE
        const strata::core::OnDevice on(dev);
        mem_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
        if (!mem_ok) (void) cudaGetLastError();
#endif
    }
    if (!mem_ok ||
        static_cast<uint64_t>(free_b) <= floor_bytes ||
        (static_cast<uint64_t>(free_b) - floor_bytes) < static_cast<uint64_t>(need_bytes)) {
        ++floor_declines_;
        return res;
    }

    void* p = nullptr;
    if (mock_.alloc_vram) {
        p = mock_.alloc_vram(dev, need_bytes);
    } else {
#ifndef STRATA_LM_PREFILL_CPU_STANDALONE
        const strata::core::OnDevice on(dev);
        if (cudaMalloc(&p, need_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            p = nullptr;
        }
#endif
    }
    if (p == nullptr) {
        ++floor_declines_;
        return res;
    }

    e.ptr = p;
    e.cap = need_bytes;
    e.in_use = true;
    ++misses_;
    res.ptr = p;
    res.bytes = need_bytes;
    res.from_cache = false;
    res.cached = true;
    return res;
}

void LmPersistSlabCache::checkin(int dev, void* ptr, bool dev_borrowed) noexcept {
    if (dev_borrowed || dev < 0 || dev >= kLmMaxDevices || ptr == nullptr) return;
    Entry& e = entries_[static_cast<size_t>(dev)];
    if (e.ptr == ptr) e.in_use = false;
}

size_t LmPersistSlabCache::release_dev(int dev) noexcept {
    if (dev < 0 || dev >= kLmMaxDevices) return 0u;
    Entry& e = entries_[static_cast<size_t>(dev)];
    if (e.ptr == nullptr || e.in_use) return 0u;
    const size_t freed = e.cap;
    if (mock_.free_vram) {
        mock_.free_vram(dev, e.ptr);
    } else {
#ifndef STRATA_LM_PREFILL_CPU_STANDALONE
        if (!cuda_unloading()) {
            const strata::core::OnDevice on(dev);
            (void) cudaFree(e.ptr);
            (void) cudaGetLastError();
        }
#endif
    }
    e.ptr = nullptr;
    e.cap = 0;
    e.in_use = false;
    return freed;
}

size_t LmPersistSlabCache::release_all() noexcept {
    size_t total = 0u;
    for (int d = 0; d < kLmMaxDevices; ++d) {
        total += release_dev(d);
    }
    return total;
}

}  // namespace strata::agx
