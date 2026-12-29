// src/agx/core/lm_prefill_agx.cpp - Exact FP32 2-Slot Inter-Stage Ring (`STRATA_PF_LM_PP4_MICRO`)
// and Non-Borrowed Persistent `LmBufs` Slab Cache (`STRATA_PF_LM_PERSIST`).

#include "strata/agx/lm_prefill_agx.hpp"

#ifndef STRATA_LM_PREFILL_CPU_STANDALONE
#include "strata/core/on_device.hpp"
#include <cuda_runtime.h>
#endif

#include <cstring>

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
    const size_t alloc_total = static_cast<size_t>(kLmPp4MicroRingSlots) * need_bytes;
    if (free_b < alloc_total + static_cast<size_t>(floor_bytes)) {
        err = "lm_pp4_micro: free VRAM below safety floor";
        return false;
    }
    release();
    dst_dev_ = dst_dev;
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
        if (src_dev_ >= 0 && src_dev_ != src_dev) {
            const strata::core::OnDevice on_old(src_dev_);
            for (int s = 0; s < kLmPp4MicroRingSlots; ++s) {
                if (ev_src_ready_[s]) {
                    (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_src_ready_[s]));
                    ev_src_ready_[s] = nullptr;
                }
            }
            src_dev_ = -1;
        }
        if (ev_src_ready_[slot] == nullptr) {
            cudaEvent_t ev_sr = nullptr;
            if (cudaEventCreateWithFlags(&ev_sr, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "lm_pp4_micro: producer event create failed";
                return false;
            }
            ev_src_ready_[slot] = static_cast<void*>(ev_sr);
            src_dev_ = src_dev;
        }
        auto ev_sr = static_cast<cudaEvent_t>(ev_src_ready_[slot]);
        if (cudaEventRecord(ev_sr, src_cs) != cudaSuccess ||
            cudaStreamWaitEvent(cp_s, ev_sr, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lm_pp4_micro: producer compute fence failed";
            return false;
        }
    }

    // Exact 0-ULP FP32 copy (ZERO BF16 conversion!).
    if (src_dev == dst_dev_) {
        const strata::core::OnDevice on_dst(dst_dev_);
        if (cudaMemcpyAsync(d_in_[slot], src_on_src_dev, bytes, cudaMemcpyDeviceToDevice, cp_s) != cudaSuccess ||
            cudaEventRecord(ev_tx, cp_s) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lm_pp4_micro: same-device FP32 D2D failed";
            return false;
        }
        return true;
    }
    if (p2p_ok) {
        const strata::core::OnDevice on_src(src_dev);
        if (cudaMemcpyPeerAsync(d_in_[slot], dst_dev_, src_on_src_dev, src_dev, bytes, cp_s) != cudaSuccess ||
            cudaEventRecord(ev_tx, cp_s) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lm_pp4_micro: direct BAR1-P2P FP32 cudaMemcpyPeerAsync failed";
            return false;
        }
        return true;
    }

    // Non-P2P fallback: exact FP32 pinned host bounce.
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
        if (cudaMemcpyAsync(d_in_[slot], h_bounce_[slot], bytes, cudaMemcpyHostToDevice, cp_s) != cudaSuccess ||
            cudaEventRecord(ev_tx, cp_s) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lm_pp4_micro: non-P2P FP32 H2D failed";
            return false;
        }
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
    if (slot < 0 || slot >= kLmPp4MicroRingSlots || dst_dev_ < 0 || ev_tx_done_[slot] == nullptr) {
        err = "lm_pp4_micro: wait_rx_slot invalid state";
        return false;
    }
    const strata::core::OnDevice on(dst_dev_);
    if (cudaStreamWaitEvent(static_cast<cudaStream_t>(dst_compute_stream),
                            static_cast<cudaEvent_t>(ev_tx_done_[slot]), 0) != cudaSuccess) {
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
        src_dev_ = -1;
        dst_dev_ = -1;
        cap_bytes_ = 0;
        for (int s = 0; s < kLmPp4MicroRingSlots; ++s) {
            d_in_[s] = nullptr;
            h_bounce_[s] = nullptr;
            ev_src_ready_[s] = nullptr;
            ev_tx_done_[s] = nullptr;
            ev_rx_done_[s] = nullptr;
            rx_pending_[s] = false;
        }
        return;
    }
    if (src_dev_ >= 0) {
        const strata::core::OnDevice on_s(src_dev_);
        for (int s = 0; s < kLmPp4MicroRingSlots; ++s) {
            if (ev_src_ready_[s]) {
                (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_src_ready_[s]));
                ev_src_ready_[s] = nullptr;
            }
        }
    }
    const strata::core::OnDevice on(dst_dev_);
    for (int s = 0; s < kLmPp4MicroRingSlots; ++s) {
        if (ev_tx_done_[s])   { (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_tx_done_[s]));   ev_tx_done_[s] = nullptr; }
        if (ev_rx_done_[s])   { (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_rx_done_[s]));   ev_rx_done_[s] = nullptr; }
        if (d_in_[s])         { (void) cudaFree(d_in_[s]); d_in_[s] = nullptr; }
        if (h_bounce_[s])     { (void) cudaFreeHost(h_bounce_[s]); h_bounce_[s] = nullptr; }
        rx_pending_[s] = false;
    }
    (void) cudaGetLastError();
#endif
    src_dev_ = -1;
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
    if (!mem_ok || free_b < need_bytes + static_cast<size_t>(floor_bytes)) {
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
