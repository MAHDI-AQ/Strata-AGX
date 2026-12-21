#pragma once
// Phase 1A Pinned Bounce Ring (STRATA_SEGPOOL_V2=1, opt-in default 0, under STRATA_Q4_OPT):
// - Separate 512 MiB (8 x 64 MiB) cudaHostAllocPortable ring (NEVER pins SegPool pages!).
// - Coalesced 1-slab/GPU park_stream[g] D2H/H2D strictly outside CUDA graph capture.
// - Per-(gpu, slot) compute-retire WAR fence (ver + ver_b + mtp streams -> park_stream[g], NEVER self-waiting).
// - X570 chipset PCIe Gen4 x4 DMA pacing for {GPU0, GPU3} in <= 8 MiB slices (single shared chipset token).
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include "strata/core/conversation_segment_pool.hpp"

#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(STRATA_ENABLE_CUDA) || (!defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL))
#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#ifdef STRATA_Q4_OPT
#include "strata/core/on_device.hpp"
#endif
#define STRATA_HAS_CUDA_BOUNCE_RING 1
#endif
#endif

namespace strata::core {

struct PinnedBounceRingConfig {
    size_t slab_count = 8;                      // 8 slabs
    size_t slab_bytes = size_t(64) << 20;       // 64 MiB each -> 512 MiB total
    size_t chipset_slice_bytes = size_t(8) << 20; // <= 8 MiB slices on {GPU0, GPU3} X570 Gen4 x4 uplink
    int chipset_pair_dev_a = 0;                 // GPU0 (04:00.0)
    int chipset_pair_dev_b = 3;                 // GPU3 (41:00.0)
};

#if defined(STRATA_HAS_CUDA_BOUNCE_RING)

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
    }

    ~PinnedBounceRing() { shutdown(); }
    PinnedBounceRing(const PinnedBounceRing&) = delete;
    PinnedBounceRing& operator=(const PinnedBounceRing&) = delete;

    const PinnedBounceRingConfig& config() const noexcept { return cfg_; }

    /// Lazily allocate the 8 x 64 MiB cudaHostAllocPortable slabs (once) and park_stream[dev].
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
            int prev = -1;
            const bool had_prev = (cudaGetDevice(&prev) == cudaSuccess);
            if (!had_prev) (void) cudaGetLastError();
            if (!had_prev || prev != dev) {
#ifdef STRATA_Q4_OPT
                const cudaError_t sd = tls_cuda_set_device_force(dev);
#else
                const cudaError_t sd = cudaSetDevice(dev);
#endif
                if (sd != cudaSuccess) {
                    (void) cudaGetLastError();
                    error = std::string("pinned bounce ring cudaSetDevice failed: ") + cudaGetErrorString(sd);
                    return false;
                }
            }
            const cudaError_t sc = cudaStreamCreateWithFlags(&g.park_stream, cudaStreamNonBlocking);
            cudaError_t ec = cudaSuccess;
            if (sc == cudaSuccess) {
                ec = cudaEventCreateWithFlags(&g.xfer_done, cudaEventDisableTiming);
            }
#ifdef STRATA_Q4_OPT
            if (had_prev && prev >= 0 && prev != dev) (void) tls_cuda_set_device_force(prev);
#else
            if (had_prev && prev >= 0 && prev != dev) (void) cudaSetDevice(prev);
#endif
            if (sc != cudaSuccess || ec != cudaSuccess) {
                if (g.park_stream) { (void) cudaStreamDestroy(g.park_stream); g.park_stream = nullptr; }
                if (g.xfer_done) { (void) cudaEventDestroy(g.xfer_done); g.xfer_done = nullptr; }
                (void) cudaGetLastError();
                error = "pinned bounce ring stream/event creation failed";
                return false;
            }
        }
        return true;
    }

    bool is_chipset_x4_gpu(int dev) const noexcept {
        return dev == cfg_.chipset_pair_dev_a || dev == cfg_.chipset_pair_dev_b;
    }

    /// Guard: park_stream[g] D2H/H2D must NEVER execute inside an active CUDA graph capture.
    static bool assert_not_capturing(cudaStream_t s, std::string& error) {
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

    struct ScopedDev {
        int prev = -1;
        bool restore = false;
        bool ok = true;
        explicit ScopedDev(int dev) {
            const cudaError_t ge = cudaGetDevice(&prev);
            const bool had_prev = (ge == cudaSuccess);
            if (!had_prev) (void) cudaGetLastError();
            if (!had_prev || prev != dev) {
#ifdef STRATA_Q4_OPT
                if (tls_cuda_set_device_force(dev) != cudaSuccess) {
#else
                if (cudaSetDevice(dev) != cudaSuccess) {
#endif
                    (void) cudaGetLastError();
                    ok = false;
                    return;
                }
                restore = had_prev && prev >= 0;
            }
        }
        ~ScopedDev() {
#ifdef STRATA_Q4_OPT
            if (restore) (void) tls_cuda_set_device_force(prev);
#else
            if (restore) (void) cudaSetDevice(prev);
#endif
        }
        ScopedDev(const ScopedDev&) = delete;
        ScopedDev& operator=(const ScopedDev&) = delete;
    };

    /// Record compute retirement on ver (kind=0), ver_b (kind=1), or mtp (kind=2) stream for (dev, slot).
    /// Eliminates RAW/WAR hazards between compute/MTP kernels and park_stream[dev] DMA.
    bool record_compute_retired(int dev, int slot, int kind, cudaStream_t compute_stream, std::string& error) {
        if (dev < 0 || static_cast<size_t>(dev) >= kMaxGpus ||
            slot < 0 || static_cast<size_t>(slot) >= kMaxSlots ||
            kind < 0 || static_cast<size_t>(kind) >= kComputeKinds) {
            return true;
        }
        ScopedDev sd(dev);
        if (!sd.ok) {
            error = "pinned bounce ring record_compute_retired cudaSetDevice failed";
            return false;
        }
        if (!assert_not_capturing(compute_stream, error)) return false;
        GpuState& g = gpus_[static_cast<size_t>(dev)];
        std::lock_guard<std::mutex> lk(g.retire_mu);
        cudaEvent_t& ev = g.slot_retired[static_cast<size_t>(slot)][static_cast<size_t>(kind)];
        if (ev == nullptr) {
            const cudaError_t ec = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            if (ec != cudaSuccess) {
                (void) cudaGetLastError();
                error = std::string("pinned bounce ring retire event create failed: ") + cudaGetErrorString(ec);
                return false;
            }
        }
        const cudaError_t rc = cudaEventRecord(ev, compute_stream);
        if (rc != cudaSuccess) {
            (void) cudaGetLastError();
            error = std::string("pinned bounce ring retire event record failed: ") + cudaGetErrorString(rc);
            return false;
        }
        g.slot_retired_valid[static_cast<size_t>(slot)][static_cast<size_t>(kind)] = true;
        return true;
    }

    /// Make park_stream[dev] wait on all recorded compute retire events (ver + ver_b + mtp) for `slot`.
    bool wait_compute_retired(int dev, int slot, cudaStream_t park_stream, std::string& error) {
        if (dev < 0 || static_cast<size_t>(dev) >= kMaxGpus ||
            slot < 0 || static_cast<size_t>(slot) >= kMaxSlots) {
            return true;
        }
        ScopedDev sd(dev);
        if (!sd.ok) {
            error = "pinned bounce ring wait_compute_retired cudaSetDevice failed";
            return false;
        }
        GpuState& g = gpus_[static_cast<size_t>(dev)];
        std::lock_guard<std::mutex> lk(g.retire_mu);
        for (size_t k = 0; k < kComputeKinds; ++k) {
            if (!g.slot_retired_valid[static_cast<size_t>(slot)][k]) continue;
            cudaEvent_t ev = g.slot_retired[static_cast<size_t>(slot)][k];
            if (ev == nullptr) continue;
            const cudaError_t wc = cudaStreamWaitEvent(park_stream, ev, 0);
            if (wc != cudaSuccess) {
                (void) cudaGetLastError();
                error = std::string("pinned bounce ring wait compute retired failed: ") + cudaGetErrorString(wc);
                return false;
            }
        }
        return true;
    }

    /// Acquire one 64 MiB pinned slab (coalesced 1-slab/GPU pattern).
    size_t acquire_slab() {
        std::unique_lock<std::mutex> lk(slab_mu_);
        slab_cv_.wait(lk, [&] {
            for (const auto& s : slabs_) if (!s.in_use) return true;
            return false;
        });
        for (size_t i = 0; i < slabs_.size(); ++i) {
            if (!slabs_[i].in_use) {
                slabs_[i].in_use = true;
                return i;
            }
        }
        return 0;
    }

    void release_slab(size_t idx) {
        {
            std::lock_guard<std::mutex> lk(slab_mu_);
            if (idx < slabs_.size()) slabs_[idx].in_use = false;
        }
        slab_cv_.notify_one();
    }

    uint8_t* slab_ptr(size_t idx) const noexcept {
        return idx < slabs_.size() ? slabs_[idx].ptr : nullptr;
    }

    /// Paced D2H transfer through 1 coalesced pinned slab on park_stream[dev] -> unpinned dst_host (e.g. SegPool).
    /// Waits on slot_compute_retired[dev][slot] (RAW fence) and pins SegPool extents via IoExtentPin.
    /// For {GPU0, GPU3}, paces slices <= 8 MiB under the shared X570 chipset-pair token so PP4 handoffs are never starved.
    bool d2h_paced(int dev, int slot, void* dst_host, const void* src_dev, size_t bytes, std::string& error) {
        if (bytes == 0) return true;
        if (!ensure_gpu(dev, error)) return false;
        SegmentPool::IoExtentPin io_pin(segment_pool(), dst_host, bytes);
        GpuState& g = gpus_[static_cast<size_t>(dev)];
        std::lock_guard<std::mutex> gpu_lk(g.stream_mu);
        ScopedDev sd(dev);
        if (!sd.ok) {
            error = "pinned bounce ring d2h cudaSetDevice failed";
            return false;
        }
        if (!assert_not_capturing(g.park_stream, error)) return false;

        bool ok = wait_compute_retired(dev, slot, g.park_stream, error);
        if (!ok) return false;

        const size_t slab_idx = acquire_slab();
        uint8_t* slab = slab_ptr(slab_idx);
        const bool chipset_paced = is_chipset_x4_gpu(dev);
        const size_t max_chunk = chipset_paced ? std::min(cfg_.slab_bytes, cfg_.chipset_slice_bytes) : cfg_.slab_bytes;
        size_t off = 0;
        const auto* src_b = static_cast<const uint8_t*>(src_dev);
        auto* dst_b = static_cast<uint8_t*>(dst_host);
        while (off < bytes && ok) {
            const size_t chunk = std::min(bytes - off, max_chunk);
            {
                std::unique_lock<std::mutex> chip_lk(chipset_x4_mu_, std::defer_lock);
                if (chipset_paced) chip_lk.lock();
                const cudaError_t mc = cudaMemcpyAsync(slab, src_b + off, chunk, cudaMemcpyDeviceToHost, g.park_stream);
                if (mc != cudaSuccess) {
                    (void) cudaGetLastError();
                    error = std::string("pinned bounce ring D2H failed: ") + cudaGetErrorString(mc);
                    ok = false;
                } else {
                    const cudaError_t rc = cudaEventRecord(g.xfer_done, g.park_stream);
                    const cudaError_t sc = (rc == cudaSuccess) ? cudaEventSynchronize(g.xfer_done) : rc;
                    if (sc != cudaSuccess) {
                        (void) cudaGetLastError();
                        error = std::string("pinned bounce ring D2H sync failed: ") + cudaGetErrorString(sc);
                        ok = false;
                    }
                }
            }
            if (ok) {
                std::memcpy(dst_b + off, slab, chunk);
                d2h_bytes_.fetch_add(chunk, std::memory_order_relaxed);
                off += chunk;
            }
        }

        release_slab(slab_idx);
        return ok;
    }

    bool d2h_paced(int dev, void* dst_host, const void* src_dev, size_t bytes, std::string& error) {
        return d2h_paced(dev, 0, dst_host, src_dev, bytes, error);
    }

    /// Paced H2D transfer from unpinned src_host (e.g. SegPool) through 1 coalesced pinned slab on park_stream[dev].
    /// Pins SegPool extents via IoExtentPin and waits on slot_compute_retired[dev][slot] (ver + ver_b + mtp) BEFORE launching H2D.
    bool h2d_paced(int dev, int slot, void* dst_dev, const void* src_host, size_t bytes, std::string& error) {
        if (bytes == 0) return true;
        if (!ensure_gpu(dev, error)) return false;
        SegmentPool::IoExtentPin io_pin(segment_pool(), src_host, bytes);
        GpuState& g = gpus_[static_cast<size_t>(dev)];
        std::lock_guard<std::mutex> gpu_lk(g.stream_mu);
        ScopedDev sd(dev);
        if (!sd.ok) {
            error = "pinned bounce ring h2d cudaSetDevice failed";
            return false;
        }
        if (!assert_not_capturing(g.park_stream, error)) return false;

        bool ok = wait_compute_retired(dev, slot, g.park_stream, error);
        if (!ok) return false;
        const size_t slab_idx = acquire_slab();
        uint8_t* slab = slab_ptr(slab_idx);
        const bool chipset_paced = is_chipset_x4_gpu(dev);
        const size_t max_chunk = chipset_paced ? std::min(cfg_.slab_bytes, cfg_.chipset_slice_bytes) : cfg_.slab_bytes;

        size_t off = 0;
        const auto* src_b = static_cast<const uint8_t*>(src_host);
        auto* dst_b = static_cast<uint8_t*>(dst_dev);
        while (off < bytes && ok) {
            const size_t chunk = std::min(bytes - off, max_chunk);
            std::memcpy(slab, src_b + off, chunk);
            {
                std::unique_lock<std::mutex> chip_lk(chipset_x4_mu_, std::defer_lock);
                if (chipset_paced) chip_lk.lock();
                const cudaError_t mc = cudaMemcpyAsync(dst_b + off, slab, chunk, cudaMemcpyHostToDevice, g.park_stream);
                if (mc != cudaSuccess) {
                    (void) cudaGetLastError();
                    error = std::string("pinned bounce ring H2D failed: ") + cudaGetErrorString(mc);
                    ok = false;
                } else {
                    const cudaError_t rc = cudaEventRecord(g.xfer_done, g.park_stream);
                    const cudaError_t sc = (rc == cudaSuccess) ? cudaEventSynchronize(g.xfer_done) : rc;
                    if (sc != cudaSuccess) {
                        (void) cudaGetLastError();
                        error = std::string("pinned bounce ring H2D sync failed: ") + cudaGetErrorString(sc);
                        ok = false;
                    }
                }
            }
            if (ok) {
                h2d_bytes_.fetch_add(chunk, std::memory_order_relaxed);
                off += chunk;
            }
        }

        release_slab(slab_idx);
        return ok;
    }

    uint64_t d2h_bytes() const noexcept { return d2h_bytes_.load(std::memory_order_relaxed); }
    uint64_t h2d_bytes() const noexcept { return h2d_bytes_.load(std::memory_order_relaxed); }
    size_t allocated_bytes() const {
        std::lock_guard<std::mutex> lk(init_mu_);
        return slabs_.size() * cfg_.slab_bytes;
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(init_mu_);
        int prev = -1;
        const cudaError_t probe = cudaGetDevice(&prev);
        const bool cuda_alive = (probe != cudaErrorCudartUnloading);
        const bool had_prev = (probe == cudaSuccess);
        if (probe != cudaSuccess && cuda_alive) (void) cudaGetLastError();

        for (size_t d = 0; d < kMaxGpus; ++d) {
            GpuState& g = gpus_[d];
            bool has_res = (g.park_stream != nullptr || g.xfer_done != nullptr);
            if (!has_res) {
                for (size_t s = 0; s < kMaxSlots && !has_res; ++s)
                    for (size_t k = 0; k < kComputeKinds; ++k)
                        if (g.slot_retired[s][k] != nullptr) { has_res = true; break; }
            }
            if (!has_res) continue;
            bool dev_ok = false;
            if (cuda_alive) {
#ifdef STRATA_Q4_OPT
                const cudaError_t se = tls_cuda_set_device_force(static_cast<int>(d));
#else
                const cudaError_t se = cudaSetDevice(static_cast<int>(d));
#endif
                dev_ok = (se == cudaSuccess);
                if (!dev_ok && se != cudaErrorCudartUnloading) (void) cudaGetLastError();
            }
            if (g.park_stream) {
                if (dev_ok) {
                    (void) cudaStreamSynchronize(g.park_stream);
                    (void) cudaStreamDestroy(g.park_stream);
                }
                g.park_stream = nullptr;
            }
            if (g.xfer_done) {
                if (dev_ok) (void) cudaEventDestroy(g.xfer_done);
                g.xfer_done = nullptr;
            }
            for (size_t s = 0; s < kMaxSlots; ++s) {
                for (size_t k = 0; k < kComputeKinds; ++k) {
                    if (g.slot_retired[s][k]) {
                        if (dev_ok) (void) cudaEventDestroy(g.slot_retired[s][k]);
                        g.slot_retired[s][k] = nullptr;
                        g.slot_retired_valid[s][k] = false;
                    }
                }
            }
        }
#ifdef STRATA_Q4_OPT
        if (cuda_alive && had_prev && prev >= 0) (void) tls_cuda_set_device_force(prev);
#else
        if (cuda_alive && had_prev && prev >= 0) (void) cudaSetDevice(prev);
#endif
        for (auto& s : slabs_) {
            if (s.ptr) {
                if (cuda_alive) (void) cudaFreeHost(s.ptr);
                s.ptr = nullptr;
            }
            s.in_use = false;
        }
        slabs_.clear();
    }

private:
    struct Slab {
        uint8_t* ptr = nullptr;
        bool in_use = false;
    };
    struct GpuState {
        std::mutex stream_mu;
        cudaStream_t park_stream = nullptr;
        cudaEvent_t xfer_done = nullptr;
        std::mutex retire_mu;
        std::array<std::array<cudaEvent_t, kComputeKinds>, kMaxSlots> slot_retired{};
        std::array<std::array<bool, kComputeKinds>, kMaxSlots> slot_retired_valid{};
    };

    PinnedBounceRingConfig cfg_;
    mutable std::mutex init_mu_;
    std::vector<Slab> slabs_;
    std::mutex slab_mu_;
    std::condition_variable slab_cv_;
    std::mutex chipset_x4_mu_;  // Serializes {GPU0, GPU3} <= 8 MiB slices across shared X570 Gen4 x4 uplink
    std::array<GpuState, kMaxGpus> gpus_{};
    std::atomic<uint64_t> d2h_bytes_{0};
    std::atomic<uint64_t> h2d_bytes_{0};
};

inline PinnedBounceRing& global_pinned_bounce_ring() {
    static PinnedBounceRing ring;
    return ring;
}

#endif  // STRATA_HAS_CUDA_BOUNCE_RING

}  // namespace strata::core
