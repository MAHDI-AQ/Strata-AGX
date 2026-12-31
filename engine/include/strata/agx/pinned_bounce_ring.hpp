#pragma once
// include/strata/agx/pinned_bounce_ring.hpp - Pipelined Zero-Bounce Pinned Host Ring (STRATA_SEGPOOL_V2=1).
//
// Optimized for non-P2P multi-GPU topologies (WSL2 dual-GPU x16<->x4 and chipset-routed 4-GPU rigs):
// - Up to 8 x 64 MiB portable pinned host slabs (`cudaHostAllocPortable`), lazily sized & pool-recycled.
// - Double-buffered 2-slab GPU-event-chained D2H || H2D pipelining in `copy_d2d_staged`: overlaps
//   fast x16 D2H with slower x4 H2D across 4 MiB slices with ZERO mid-transfer host `cudaStreamSynchronize`
//   stalls (critical on WSL2 `/dev/dxg` WDDM submission overhead).
// - Per-slab completion event tracking (`done_ev` on consumer GPU) so async callers avoid CPU waits
//   while guaranteeing strict hazard safety on slab wrap-around and Anti-Xid teardown.
// - Opt-in chipset DMA pacing via `STRATA_BOUNCE_RING_CHIPSET_MASK` (default 0 = unthrottled so
//   dual-GPU x16<->x4 workstations never serialize GPU0; set e.g. `0x8` to pace chipset-routed GPU3).

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define STRATA_AGX_HAS_CUDA_BOUNCE_RING 1
#else
#define STRATA_AGX_HAS_CUDA_BOUNCE_RING 0
#endif

namespace strata::agx {

struct PinnedBounceRingConfig {
    size_t   slab_count = 8;                        // 8 portable pinned slabs
    size_t   slab_bytes = size_t(64) << 20;         // 64 MiB each -> 512 MiB ceiling
    size_t   pipe_slice_bytes = size_t(4) << 20;    // 4 MiB double-buffered D2H||H2D pipeline slice
    size_t   chipset_slice_bytes = size_t(8) << 20; // <= 8 MiB paced slices when chipset_gpu_mask matches
    uint32_t chipset_gpu_mask = 0u;                 // Opt-in bitmask of chipset-paced GPUs (STRATA_BOUNCE_RING_CHIPSET_MASK)
};

/// Pure helper (host-testable): choose pipelined D2H||H2D slice size for a staged D2D transfer.
/// Uses double-buffered `pipe_slice_bytes` when `bytes > pipe_slice_bytes` and `slab_count >= 2`
/// so fast x16 D2H overlaps with slower x4 H2D on non-P2P links.
inline size_t bounce_ring_select_slice_bytes(size_t bytes, const PinnedBounceRingConfig& cfg,
                                             bool pace_chipset) noexcept {
    if (bytes == 0) return 0;
    const size_t cap = pace_chipset ? std::min(cfg.slab_bytes, cfg.chipset_slice_bytes) : cfg.slab_bytes;
    if (pace_chipset) return std::min(bytes, cap);
    if (cfg.slab_count >= 2 && cfg.pipe_slice_bytes > 0 && bytes > cfg.pipe_slice_bytes) {
        return std::min(cap, cfg.pipe_slice_bytes);
    }
    return std::min(bytes, cap);
}

#if STRATA_AGX_HAS_CUDA_BOUNCE_RING

class PinnedBounceRing {
public:
    static constexpr size_t kMaxGpus = 8;
    static constexpr size_t kMaxSlots = 64;
    static constexpr size_t kComputeKinds = 3;  // 0=ver, 1=ver_b, 2=mtp

    explicit PinnedBounceRing(PinnedBounceRingConfig cfg = {}) : cfg_(cfg) {
        if (const char* v = std::getenv("STRATA_BOUNCE_RING_SLAB_MIB")) {
            const long long m = std::atoll(v);
            if (m >= 1 && m <= 64) cfg_.slab_bytes = static_cast<size_t>(m) << 20;
        }
        if (const char* v = std::getenv("STRATA_BOUNCE_RING_SLABS")) {
            const long long n = std::atoll(v);
            if (n >= 1 && n <= 16) cfg_.slab_count = static_cast<size_t>(n);
        }
        if (const char* v = std::getenv("STRATA_BOUNCE_RING_SLICE_MIB")) {
            const long long m = std::atoll(v);
            if (m >= 1 && m <= 64) {
                cfg_.pipe_slice_bytes = static_cast<size_t>(m) << 20;
                cfg_.chipset_slice_bytes = static_cast<size_t>(m) << 20;
            }
        }
        if (const char* v = std::getenv("STRATA_BOUNCE_RING_CHIPSET_MASK")) {
            char* end = nullptr;
            const unsigned long long mask = std::strtoull(v, &end, 0);
            if (end != v) cfg_.chipset_gpu_mask = static_cast<uint32_t>(mask & 0xffu);
        }
    }

    ~PinnedBounceRing() { shutdown(); }
    PinnedBounceRing(const PinnedBounceRing&) = delete;
    PinnedBounceRing& operator=(const PinnedBounceRing&) = delete;

    const PinnedBounceRingConfig& config() const noexcept { return cfg_; }

    bool ensure_gpu(int dev, std::string& error) {
        if (dev < 0 || static_cast<size_t>(dev) >= kMaxGpus) {
            error = "pinned bounce ring: invalid GPU index";
            return false;
        }
        std::lock_guard<std::mutex> lk(init_mu_);
        if (slabs_.empty()) {
            slabs_.resize(cfg_.slab_count);
            for (size_t i = 0; i < cfg_.slab_count; ++i) {
                void* p = nullptr;
                const cudaError_t ce = cudaHostAlloc(&p, cfg_.slab_bytes, cudaHostAllocPortable);
                if (ce != cudaSuccess) {
                    for (size_t j = 0; j < i; ++j) {
                        if (slabs_[j].ptr) (void) cudaFreeHost(slabs_[j].ptr);
                        slabs_[j].ptr = nullptr;
                    }
                    slabs_.clear();
                    (void) cudaGetLastError();
                    error = std::string("pinned bounce ring cudaHostAlloc failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                slabs_[i].ptr = static_cast<uint8_t*>(p);
                slabs_[i].in_use = false;
            }
        }
        GpuState& g = gpus_[static_cast<size_t>(dev)];
        if (g.park_stream == nullptr) {
            ScopedDev sd(dev);
            if (!sd.ok) {
                error = "pinned bounce ring cudaSetDevice failed";
                return false;
            }
            const cudaError_t sc = cudaStreamCreateWithFlags(&g.park_stream, cudaStreamNonBlocking);
            cudaError_t ec = cudaSuccess;
            if (sc == cudaSuccess) ec = cudaEventCreateWithFlags(&g.xfer_done, cudaEventDisableTiming);
            if (sc != cudaSuccess || ec != cudaSuccess) {
                if (g.xfer_done) { (void) cudaEventDestroy(g.xfer_done); g.xfer_done = nullptr; }
                if (g.park_stream) { (void) cudaStreamDestroy(g.park_stream); g.park_stream = nullptr; }
                (void) cudaGetLastError();
                error = "pinned bounce ring stream/event creation failed";
                return false;
            }
        }
        return true;
    }

    bool record_compute_retire(int dev, int slot_idx, int compute_kind, cudaStream_t compute_stream,
                               std::string& error) {
        if (dev < 0 || static_cast<size_t>(dev) >= kMaxGpus ||
            slot_idx < 0 || static_cast<size_t>(slot_idx) >= kMaxSlots ||
            compute_kind < 0 || static_cast<size_t>(compute_kind) >= kComputeKinds) {
            return true;
        }
        if (compute_stream == nullptr) return true;
        ScopedDev sd(dev);
        if (!sd.ok) {
            error = "pinned bounce ring cudaSetDevice failed";
            return false;
        }
        if (!assert_not_capturing(compute_stream, error)) return false;
        GpuState& g = gpus_[static_cast<size_t>(dev)];
        std::lock_guard<std::mutex> lk(g.fence_mu);
        cudaEvent_t& ev = g.retire_ev[static_cast<size_t>(slot_idx)][static_cast<size_t>(compute_kind)];
        if (ev == nullptr) {
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                ev = nullptr;
                (void) cudaGetLastError();
                error = "pinned bounce ring retire event create failed";
                return false;
            }
        }
        const cudaError_t re = cudaEventRecord(ev, compute_stream);
        if (re != cudaSuccess) {
            (void) cudaGetLastError();
            error = std::string("pinned bounce ring retire event record failed: ") + cudaGetErrorString(re);
            return false;
        }
        g.retire_recorded[static_cast<size_t>(slot_idx)][static_cast<size_t>(compute_kind)] = true;
        return true;
    }

    /// Copy `bytes` from device `src_dev` to host buffer `dst_host` via pinned bounce slab.
    bool copy_d2h(int src_dev, int slot_idx, void* dst_host, const void* src_dev_ptr, size_t bytes,
                  std::string& error) {
        if (bytes == 0) return true;
        if (!ensure_gpu(src_dev, error)) return false;
        GpuState& g = gpus_[static_cast<size_t>(src_dev)];
        if (!wait_compute_retire_on_park(src_dev, slot_idx, error)) return false;
        const size_t slab_idx = acquire_slab(error);
        if (slab_idx == SIZE_MAX) return false;
        uint8_t* slab = slabs_[slab_idx].ptr;
        const bool pace_chipset = is_chipset_gpu(src_dev);
        const size_t step_cap = pace_chipset ? std::min(cfg_.slab_bytes, cfg_.chipset_slice_bytes) : cfg_.slab_bytes;

        bool ok = true;
        size_t off = 0;
        while (off < bytes && ok) {
            const size_t n = std::min(bytes - off, step_cap);
            std::unique_lock<std::mutex> clk = pace_chipset
                ? std::unique_lock<std::mutex>(chipset_mu_)
                : std::unique_lock<std::mutex>();
            {
                ScopedDev sd(src_dev);
                if (!sd.ok || !assert_not_capturing(g.park_stream, error)) { ok = false; break; }
                const cudaError_t e1 = cudaMemcpyAsync(
                    slab, static_cast<const uint8_t*>(src_dev_ptr) + off, n, cudaMemcpyDeviceToHost, g.park_stream);
                const cudaError_t e2 = (e1 == cudaSuccess) ? cudaStreamSynchronize(g.park_stream) : e1;
                if (e2 != cudaSuccess) {
                    (void) cudaGetLastError();
                    error = std::string("pinned bounce ring D2H failed: ") + cudaGetErrorString(e2);
                    ok = false;
                    break;
                }
            }
            if (clk.owns_lock()) clk.unlock();
            std::memcpy(static_cast<uint8_t*>(dst_host) + off, slab, n);
            off += n;
        }
        release_slab(slab_idx);
        return ok;
    }

    /// Copy `bytes` from host buffer `src_host` to device `dst_dev` via pinned bounce slab.
    bool copy_h2d(int dst_dev, int slot_idx, void* dst_dev_ptr, const void* src_host, size_t bytes,
                  std::string& error) {
        if (bytes == 0) return true;
        if (!ensure_gpu(dst_dev, error)) return false;
        GpuState& g = gpus_[static_cast<size_t>(dst_dev)];
        if (!wait_compute_retire_on_park(dst_dev, slot_idx, error)) return false;
        const size_t slab_idx = acquire_slab(error);
        if (slab_idx == SIZE_MAX) return false;
        uint8_t* slab = slabs_[slab_idx].ptr;
        const bool pace_chipset = is_chipset_gpu(dst_dev);
        const size_t step_cap = pace_chipset ? std::min(cfg_.slab_bytes, cfg_.chipset_slice_bytes) : cfg_.slab_bytes;

        bool ok = true;
        size_t off = 0;
        while (off < bytes && ok) {
            const size_t n = std::min(bytes - off, step_cap);
            std::memcpy(slab, static_cast<const uint8_t*>(src_host) + off, n);
            std::unique_lock<std::mutex> clk = pace_chipset
                ? std::unique_lock<std::mutex>(chipset_mu_)
                : std::unique_lock<std::mutex>();
            {
                ScopedDev sd(dst_dev);
                if (!sd.ok || !assert_not_capturing(g.park_stream, error)) { ok = false; break; }
                const cudaError_t e1 = cudaMemcpyAsync(
                    static_cast<uint8_t*>(dst_dev_ptr) + off, slab, n, cudaMemcpyHostToDevice, g.park_stream);
                const cudaError_t e2 = (e1 == cudaSuccess) ? cudaStreamSynchronize(g.park_stream) : e1;
                if (e2 != cudaSuccess) {
                    (void) cudaGetLastError();
                    error = std::string("pinned bounce ring H2D failed: ") + cudaGetErrorString(e2);
                    ok = false;
                    break;
                }
            }
            off += n;
        }
        release_slab(slab_idx);
        return ok;
    }

    /// Pipelined zero-bounce GPU-to-GPU staged transfer across non-P2P links (`x16 <-> x4` / X570).
    /// - Single-slice (`bytes <= slice_bytes`): queues D2H on `src_stream` -> GPU event -> H2D on
    ///   `dst_stream` using 1 portable pinned slab with ZERO mid-transfer host syncs.
    /// - Multi-slice (`bytes > slice_bytes`, `slab_count >= 2` and not chipset-serialized): acquires
    ///   2 slabs and double-buffers GPU-event-chained D2H(slice k+1) || H2D(slice k) so fast x16 D2H
    ///   overlaps completely behind slower x4 H2D with zero intermediate `cudaStreamSynchronize`!
    /// - When both `src_stream` and `dst_stream` are non-null, slab release is deferred via the
    ///   slab's consumer `done_ev` (0 host sync on the hot path). When either stream is null
    ///   (synchronous callers/tests), synchronizes `s_dst` before returning.
    bool copy_d2d_staged(int src_dev, const void* src_ptr, int dst_dev, void* dst_ptr, size_t bytes,
                         cudaStream_t src_stream, cudaStream_t dst_stream, std::string& error) {
        if (bytes == 0) return true;
        if (!ensure_gpu(src_dev, error) || !ensure_gpu(dst_dev, error)) return false;

        const bool pace = is_chipset_gpu(src_dev) || is_chipset_gpu(dst_dev);
        const size_t step_cap = bounce_ring_select_slice_bytes(bytes, cfg_, pace);
        const bool sync_return = (src_stream == nullptr || dst_stream == nullptr);
        cudaStream_t s_src = src_stream ? src_stream : gpus_[static_cast<size_t>(src_dev)].park_stream;
        cudaStream_t s_dst = dst_stream ? dst_stream : gpus_[static_cast<size_t>(dst_dev)].park_stream;

        {
            ScopedDev sd_s(src_dev);
            if (!sd_s.ok || !assert_not_capturing(s_src, error)) return false;
        }
        {
            ScopedDev sd_d(dst_dev);
            if (!sd_d.ok || !assert_not_capturing(s_dst, error)) return false;
        }

        const int want_bufs = (!pace && (bytes > step_cap) && (slabs_.size() >= 2u)) ? 2 : 1;
        size_t sidx[2] = {SIZE_MAX, SIZE_MAX};
        int n_bufs = 0;
        if (!acquire_slabs(want_bufs, sidx, n_bufs, error)) {
            return false;
        }
        const bool use_double_buf = (n_bufs >= 2);
        for (int b = 0; b < n_bufs; ++b) {
            if (!ensure_slab_events(sidx[b], src_dev, dst_dev, error)) {
                for (int k = 0; k < n_bufs; ++k) release_slab(sidx[k]);
                return false;
            }
        }

        bool ok = true;
        bool slot_used[2] = {false, false};
        size_t off = 0;
        int iter = 0;
        while (off < bytes && ok) {
            const size_t n = std::min(bytes - off, step_cap);
            const int b = use_double_buf ? (iter & 1) : 0;
            Slab& sl = slabs_[sidx[b]];
            std::unique_lock<std::mutex> clk = pace
                ? std::unique_lock<std::mutex>(chipset_mu_)
                : std::unique_lock<std::mutex>();

            // 1. Producer D2H on src_dev (waits on prior H2D of THIS slab via GPU event if reusing).
            {
                ScopedDev sd_src(src_dev);
                if (!sd_src.ok) { ok = false; error = "pinned bounce ring src cudaSetDevice failed"; break; }
                cudaError_t e = cudaSuccess;
                if (slot_used[b] && sl.h2d_ev[static_cast<size_t>(dst_dev)] != nullptr) {
                    e = cudaStreamWaitEvent(s_src, sl.h2d_ev[static_cast<size_t>(dst_dev)], 0);
                }
                if (e == cudaSuccess) {
                    e = cudaMemcpyAsync(sl.ptr, static_cast<const uint8_t*>(src_ptr) + off, n,
                                        cudaMemcpyDeviceToHost, s_src);
                }
                if (e == cudaSuccess) {
                    e = cudaEventRecord(sl.d2h_ev[static_cast<size_t>(src_dev)], s_src);
                }
                if (e != cudaSuccess) {
                    (void) cudaGetLastError();
                    error = std::string("pinned bounce ring D2D(D2H) failed: ") + cudaGetErrorString(e);
                    ok = false;
                    break;
                }
            }
            // 2. Consumer H2D on dst_dev (waits on D2H GPU event -> overlaps with next slice's D2H).
            {
                ScopedDev sd_dst(dst_dev);
                if (!sd_dst.ok) { ok = false; error = "pinned bounce ring dst cudaSetDevice failed"; break; }
                cudaError_t e = cudaStreamWaitEvent(s_dst, sl.d2h_ev[static_cast<size_t>(src_dev)], 0);
                if (e == cudaSuccess) {
                    e = cudaMemcpyAsync(static_cast<uint8_t*>(dst_ptr) + off, sl.ptr, n,
                                        cudaMemcpyHostToDevice, s_dst);
                }
                if (e == cudaSuccess) {
                    e = cudaEventRecord(sl.h2d_ev[static_cast<size_t>(dst_dev)], s_dst);
                }
                if (e == cudaSuccess && pace) {
                    e = cudaEventSynchronize(sl.h2d_ev[static_cast<size_t>(dst_dev)]);
                }
                if (e != cudaSuccess) {
                    (void) cudaGetLastError();
                    error = std::string("pinned bounce ring D2D(H2D) failed: ") + cudaGetErrorString(e);
                    ok = false;
                    break;
                }
            }
            slot_used[b] = true;
            off += n;
            ++iter;
        }

        // Synchronize consumer stream when caller expects blocking completion; otherwise attach the
        // consumer H2D completion event to each used slab so the next `acquire_slab` syncs lazily.
        if (ok && sync_return) {
            ScopedDev sd_dst(dst_dev);
            const cudaError_t se = cudaStreamSynchronize(s_dst);
            if (se != cudaSuccess) {
                (void) cudaGetLastError();
                error = std::string("pinned bounce ring D2D sync failed: ") + cudaGetErrorString(se);
                ok = false;
            }
            for (int b = 0; b < n_bufs; ++b) release_slab(sidx[b]);
        } else if (ok) {
            for (int b = 0; b < n_bufs; ++b) {
                if (slot_used[b]) {
                    release_slab_async(sidx[b], dst_dev, slabs_[sidx[b]].h2d_ev[static_cast<size_t>(dst_dev)]);
                } else {
                    release_slab(sidx[b]);
                }
            }
        } else {
            // Failure path: drain streams before freeing slabs to stay Anti-Xid clean.
            { ScopedDev sd_s(src_dev); (void) cudaStreamSynchronize(s_src); }
            { ScopedDev sd_d(dst_dev); (void) cudaStreamSynchronize(s_dst); }
            for (int b = 0; b < n_bufs; ++b) release_slab(sidx[b]);
        }
        return ok;
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(init_mu_);
        int probe_dev = -1;
        const cudaError_t probe = cudaGetDevice(&probe_dev);
        if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) {
            {
                std::lock_guard<std::mutex> slk(slab_mu_);
                slabs_.clear();
            }
            for (size_t d = 0; d < kMaxGpus; ++d) {
                GpuState& g = gpus_[d];
                g.park_stream = nullptr;
                g.xfer_done = nullptr;
                std::lock_guard<std::mutex> flk(g.fence_mu);
                for (size_t s = 0; s < kMaxSlots; ++s) {
                    for (size_t k = 0; k < kComputeKinds; ++k) {
                        g.retire_ev[s][k] = nullptr;
                        g.retire_recorded[s][k] = false;
                    }
                }
            }
            return;
        }
        // Synchronize any async-released slabs before destroying events or freeing pinned slabs.
        {
            std::lock_guard<std::mutex> slk(slab_mu_);
            for (auto& sl : slabs_) {
                if (sl.pending_ev != nullptr && sl.pending_dev >= 0) {
                    ScopedDev sd(sl.pending_dev);
                    (void) cudaEventSynchronize(sl.pending_ev);
                    sl.pending_ev = nullptr;
                    sl.pending_dev = -1;
                }
            }
        }
        for (size_t d = 0; d < kMaxGpus; ++d) {
            GpuState& g = gpus_[d];
            if (g.park_stream != nullptr) {
                ScopedDev sd(static_cast<int>(d));
                (void) cudaStreamSynchronize(g.park_stream);
                if (g.xfer_done) { (void) cudaEventDestroy(g.xfer_done); g.xfer_done = nullptr; }
                (void) cudaStreamDestroy(g.park_stream);
                g.park_stream = nullptr;
            }
            std::lock_guard<std::mutex> flk(g.fence_mu);
            for (size_t s = 0; s < kMaxSlots; ++s) {
                for (size_t k = 0; k < kComputeKinds; ++k) {
                    if (g.retire_ev[s][k]) {
                        ScopedDev sd(static_cast<int>(d));
                        (void) cudaEventDestroy(g.retire_ev[s][k]);
                        g.retire_ev[s][k] = nullptr;
                    }
                    g.retire_recorded[s][k] = false;
                }
            }
        }
        for (auto& sl : slabs_) {
            for (size_t d = 0; d < kMaxGpus; ++d) {
                if (sl.d2h_ev[d] != nullptr) {
                    ScopedDev sd(static_cast<int>(d));
                    (void) cudaEventDestroy(sl.d2h_ev[d]);
                    sl.d2h_ev[d] = nullptr;
                }
                if (sl.h2d_ev[d] != nullptr) {
                    ScopedDev sd(static_cast<int>(d));
                    (void) cudaEventDestroy(sl.h2d_ev[d]);
                    sl.h2d_ev[d] = nullptr;
                }
            }
            if (sl.ptr) { (void) cudaFreeHost(sl.ptr); sl.ptr = nullptr; }
            sl.in_use = false;
            sl.pending_ev = nullptr;
            sl.pending_dev = -1;
        }
        slabs_.clear();
        next_rr_ = 0;
    }

private:
    struct Slab {
        uint8_t* ptr = nullptr;
        bool in_use = false;
        int pending_dev = -1;
        cudaEvent_t pending_ev = nullptr;
        std::array<cudaEvent_t, kMaxGpus> d2h_ev{};
        std::array<cudaEvent_t, kMaxGpus> h2d_ev{};
    };

    struct GpuState {
        cudaStream_t park_stream = nullptr;
        cudaEvent_t xfer_done = nullptr;
        std::mutex fence_mu;
        cudaEvent_t retire_ev[kMaxSlots][kComputeKinds] = {};
        bool retire_recorded[kMaxSlots][kComputeKinds] = {};
    };

    struct ScopedDev {
        int prev = -1;
        bool ok = true;
        explicit ScopedDev(int dev) {
            if (cudaGetDevice(&prev) != cudaSuccess) { prev = -1; (void) cudaGetLastError(); }
            if (prev != dev) {
                if (cudaSetDevice(dev) != cudaSuccess) { ok = false; (void) cudaGetLastError(); }
            }
        }
        ~ScopedDev() {
            if (prev >= 0) {
                if (cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
            }
        }
    };

    bool is_chipset_gpu(int dev) const noexcept {
        if (dev < 0 || static_cast<size_t>(dev) >= kMaxGpus) return false;
        return (cfg_.chipset_gpu_mask & (uint32_t(1u) << static_cast<uint32_t>(dev))) != 0u;
    }

    static bool assert_not_capturing(cudaStream_t s, std::string& error) {
        if (s == nullptr) return true;
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(s, &st);
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            error = std::string("pinned bounce ring capture query failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (st != cudaStreamCaptureStatusNone) {
            error = "pinned bounce ring: DMA refused during active CUDA graph capture";
            return false;
        }
        return true;
    }

    bool ensure_slab_events(size_t slab_idx, int src_dev, int dst_dev, std::string& error) {
        std::lock_guard<std::mutex> lk(init_mu_);
        Slab& sl = slabs_[slab_idx];
        if (sl.d2h_ev[static_cast<size_t>(src_dev)] == nullptr) {
            ScopedDev sd(src_dev);
            if (!sd.ok || cudaEventCreateWithFlags(&sl.d2h_ev[static_cast<size_t>(src_dev)],
                                                   cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                error = "pinned bounce ring d2h event create failed";
                return false;
            }
        }
        if (sl.h2d_ev[static_cast<size_t>(dst_dev)] == nullptr) {
            ScopedDev sd(dst_dev);
            if (!sd.ok || cudaEventCreateWithFlags(&sl.h2d_ev[static_cast<size_t>(dst_dev)],
                                                   cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                error = "pinned bounce ring h2d event create failed";
                return false;
            }
        }
        return true;
    }

    bool wait_compute_retire_on_park(int dev, int slot_idx, std::string& error) {
        if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= kMaxSlots) return true;
        GpuState& g = gpus_[static_cast<size_t>(dev)];
        std::lock_guard<std::mutex> lk(g.fence_mu);
        ScopedDev sd(dev);
        if (!sd.ok) { error = "pinned bounce ring cudaSetDevice failed"; return false; }
        for (size_t k = 0; k < kComputeKinds; ++k) {
            if (g.retire_recorded[static_cast<size_t>(slot_idx)][k] && g.retire_ev[static_cast<size_t>(slot_idx)][k]) {
                const cudaError_t we = cudaStreamWaitEvent(g.park_stream, g.retire_ev[static_cast<size_t>(slot_idx)][k], 0);
                if (we != cudaSuccess) {
                    (void) cudaGetLastError();
                    error = std::string("pinned bounce ring wait event failed: ") + cudaGetErrorString(we);
                    return false;
                }
                g.retire_recorded[static_cast<size_t>(slot_idx)][k] = false;
            }
        }
        return true;
    }

    bool acquire_slabs(int want_bufs, size_t out_idx[2], int& got_bufs, std::string& error) {
        const int want = (want_bufs >= 2) ? 2 : 1;
        out_idx[0] = SIZE_MAX;
        out_idx[1] = SIZE_MAX;
        got_bufs = 0;
        int wait_dev[2] = {-1, -1};
        cudaEvent_t wait_ev[2] = {nullptr, nullptr};
        {
            std::unique_lock<std::mutex> lk(slab_mu_);
            if (slabs_.empty()) {
                error = "pinned bounce ring: no slabs initialized";
                return false;
            }
            for (;;) {
                const size_t n = slabs_.size();
                size_t found[2] = {SIZE_MAX, SIZE_MAX};
                int n_found = 0;
                // Atomically inspect and acquire up to `want` free slabs under a single lock.
                // If only 1 slab is free when `want == 2`, degrade cleanly to 1 slab so N threads
                // on an N-slab ring can never hold slab #1 while waiting on slab #2 (no AB-BA deadlock).
                for (size_t step = 0; step < n && n_found < want; ++step) {
                    const size_t i = (next_rr_ + step) % n;
                    if (!slabs_[i].in_use) {
                        found[n_found++] = i;
                    }
                }
                if (n_found >= 1) {
                    for (int k = 0; k < n_found; ++k) {
                        const size_t idx = found[k];
                        slabs_[idx].in_use = true;
                        wait_dev[k] = slabs_[idx].pending_dev;
                        wait_ev[k] = slabs_[idx].pending_ev;
                        slabs_[idx].pending_dev = -1;
                        slabs_[idx].pending_ev = nullptr;
                        out_idx[k] = idx;
                    }
                    next_rr_ = (found[n_found - 1] + 1u) % n;
                    got_bufs = n_found;
                    break;
                }
                slab_cv_.wait(lk);
            }
        }
        for (int k = 0; k < got_bufs; ++k) {
            if (wait_ev[k] != nullptr && wait_dev[k] >= 0) {
                ScopedDev sd(wait_dev[k]);
                const cudaError_t se = sd.ok ? cudaEventSynchronize(wait_ev[k]) : cudaErrorInvalidDevice;
                if (se != cudaSuccess) {
                    (void) cudaGetLastError();
                    error = std::string("pinned bounce ring slab recycle sync failed: ") + cudaGetErrorString(se);
                    for (int j = 0; j < got_bufs; ++j) {
                        if (j > k && wait_ev[j] != nullptr && wait_dev[j] >= 0) {
                            release_slab_async(out_idx[j], wait_dev[j], wait_ev[j]);
                        } else {
                            release_slab(out_idx[j]);
                        }
                    }
                    out_idx[0] = SIZE_MAX;
                    out_idx[1] = SIZE_MAX;
                    got_bufs = 0;
                    return false;
                }
            }
        }
        return true;
    }

    size_t acquire_slab(std::string& error) {
        size_t idxs[2] = {SIZE_MAX, SIZE_MAX};
        int got = 0;
        if (!acquire_slabs(1, idxs, got, error) || got < 1) return SIZE_MAX;
        return idxs[0];
    }

    void release_slab(size_t idx) {
        {
            std::lock_guard<std::mutex> lk(slab_mu_);
            if (idx < slabs_.size()) {
                slabs_[idx].pending_dev = -1;
                slabs_[idx].pending_ev = nullptr;
                slabs_[idx].in_use = false;
            }
        }
        slab_cv_.notify_one();
    }

    void release_slab_async(size_t idx, int consumer_dev, cudaEvent_t done_ev) {
        {
            std::lock_guard<std::mutex> lk(slab_mu_);
            if (idx < slabs_.size()) {
                slabs_[idx].pending_dev = consumer_dev;
                slabs_[idx].pending_ev = done_ev;
                slabs_[idx].in_use = false;
            }
        }
        slab_cv_.notify_one();
    }

    PinnedBounceRingConfig cfg_;
    std::mutex init_mu_;
    std::mutex slab_mu_;
    std::condition_variable slab_cv_;
    std::mutex chipset_mu_;
    std::vector<Slab> slabs_;
    size_t next_rr_ = 0;
    std::array<GpuState, kMaxGpus> gpus_{};
};

inline PinnedBounceRing& global_pinned_bounce_ring() {
    static PinnedBounceRing ring;
    return ring;
}

#endif  // STRATA_AGX_HAS_CUDA_BOUNCE_RING

}  // namespace strata::agx
