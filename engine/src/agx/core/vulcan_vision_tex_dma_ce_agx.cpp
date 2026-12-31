// src/agx/core/vulcan_vision_tex_dma_ce_agx.cpp - Dedicated Hardware DMA Copy Engine (CE)
// Asynchronous Stream Router (`STRATA_VULCAN_DMA_CE=1`, `STRATA_VULCAN_DMA_CE_MIN_KIB`, default OFF).
//
// Self-contained host C++ sidecar TU auto-globbed into `strata_engine`.
// Zero `__global__` kernels (1-thread release semaphore lives in `vulcan_vision_tex_dma_agx.cu`).
//
// Guarantees:
//   - Payload crossover enforced (`>= max(32 KiB, STRATA_VULCAN_DMA_CE_MIN_KIB * 1024)`).
//   - Zero silent pageable host sync: verifies `cudaPointerGetAttributes`; pageable host buffers
//     stage through bounded 2 x 4 MiB portable pinned slabs (<= 16 MiB WSL2 /dev/dxg safe cap).
//   - Strict cross-device event ordering: every `cudaEvent_t` is created on the device whose stream
//     records it; only `cudaStreamWaitEvent` crosses devices.
//   - Strict WAW/WAR prevention: every CE transfer waits on `caller_stream`'s `ev_src_ready` before
//     reading sources and fences back via `ev_ce_done` before caller mutates source buffers.
//   - Dynamic `cudaDevAttrAsyncEngineCount` adaptation (`2` -> dedicated direction streams;
//     `1` under WSL2 -> shared non-blocking CE stream avoiding stream bloat).
//   - Anti-Xid clean teardown: `shutdown()` syncs all active CE streams before releasing handles.

#include "strata/agx/vulcan_vision_tex_dma_ce.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/env.hpp"

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#define STRATA_VULCAN_DMA_CE_HAS_CUDA 1
#else
#define STRATA_VULCAN_DMA_CE_HAS_CUDA 0
#endif

#include <algorithm>
#include <cstring>

namespace strata::agx {
namespace {

#if STRATA_VULCAN_DMA_CE_HAS_CUDA

struct ScopedDevGuard {
    int prev = 0;
    bool restore = false;
    bool ok = false;

    explicit ScopedDevGuard(int target_dev) noexcept {
        const cudaError_t ge = cudaGetDevice(&prev);
        if (ge == cudaSuccess && prev == target_dev) {
            ok = true;
            return;
        }
        if (cudaSetDevice(target_dev) == cudaSuccess) {
            ok = true;
            restore = (ge == cudaSuccess && prev != target_dev);
        } else {
            (void) cudaGetLastError();
        }
    }

    ~ScopedDevGuard() noexcept {
        if (restore) {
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

inline VulcanHostMemClass classify_host_ptr(const void* ptr) noexcept {
    if (ptr == nullptr) return VulcanHostMemClass::kUnknown;
    ScopedCaptureRelaxed relaxed;
    cudaPointerAttributes attr{};
    const cudaError_t e = cudaPointerGetAttributes(&attr, ptr);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return VulcanHostMemClass::kPageableHost;
    }
    if (attr.type == cudaMemoryTypeHost) return VulcanHostMemClass::kPinnedHost;
    if (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged) {
        return VulcanHostMemClass::kDeviceOrPeer;
    }
    return VulcanHostMemClass::kPageableHost;
}

#endif  // STRATA_VULCAN_DMA_CE_HAS_CUDA

}  // namespace

VulcanDmaCeRouter::~VulcanDmaCeRouter() {
    shutdown();
}

bool VulcanDmaCeRouter::enabled() const noexcept {
    const int ov = override_enabled_.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return env().vulcan_dma_ce;
}

size_t VulcanDmaCeRouter::min_bytes() const noexcept {
    const size_t ov = override_min_bytes_.load(std::memory_order_acquire);
    if (ov > 0u) return vulcan_dma_ce_clamp_min_bytes(ov);
    const int kib = env().vulcan_dma_ce_min_kib;
    const size_t raw = (kib > 0) ? (static_cast<size_t>(kib) * 1024u) : kVulcanDmaCeDefaultMinBytes;
    return vulcan_dma_ce_clamp_min_bytes(raw);
}

void VulcanDmaCeRouter::set_override_for_tests(int enabled_override, size_t min_bytes_override) noexcept {
    override_enabled_.store(enabled_override, std::memory_order_release);
    override_min_bytes_.store(min_bytes_override, std::memory_order_release);
}

int VulcanDmaCeRouter::query_async_engine_count(int device) noexcept {
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    if (device < 0 || static_cast<size_t>(device) >= kVulcanDmaCeMaxGpus) return 0;
    DevState& ds = devs_[static_cast<size_t>(device)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (ds.async_engine_count > 0) return ds.async_engine_count;
    ScopedCaptureRelaxed relaxed;
    int ae = 0;
    if (cudaDeviceGetAttribute(&ae, cudaDevAttrAsyncEngineCount, device) == cudaSuccess) {
        ds.async_engine_count = ae;
        return ae;
    }
    (void) cudaGetLastError();
    return 0;
#else
    (void) device;
    return 0;
#endif
}

bool VulcanDmaCeRouter::ensure_device_locked(int device, DevState& ds, std::string& err) noexcept {
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    if (ds.initialized) return true;
    ScopedDevGuard dg(device);
    if (!dg.ok) {
        err = "vulcan_dma_ce: cudaSetDevice failed";
        return false;
    }
    {
        ScopedCaptureRelaxed relaxed;
        int ae = 0;
        if (cudaDeviceGetAttribute(&ae, cudaDevAttrAsyncEngineCount, device) == cudaSuccess) {
            ds.async_engine_count = ae;
        } else {
            (void) cudaGetLastError();
            ds.async_engine_count = 1;
        }
    }

    cudaStream_t s_h2d = nullptr;
    cudaStream_t s_d2h = nullptr;
    cudaStream_t s_p2p = nullptr;
    cudaStream_t s_d2d = nullptr;
    cudaEvent_t ev_r[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t ev_d[4] = {nullptr, nullptr, nullptr, nullptr};

    cudaError_t ce = cudaStreamCreateWithFlags(&s_h2d, cudaStreamNonBlocking);
    for (int i = 0; ce == cudaSuccess && i < 4; ++i) {
        ce = cudaEventCreateWithFlags(&ev_r[i], cudaEventDisableTiming);
        if (ce == cudaSuccess) ce = cudaEventCreateWithFlags(&ev_d[i], cudaEventDisableTiming);
    }

    if (ce == cudaSuccess && ds.async_engine_count >= 2) {
        ce = cudaStreamCreateWithFlags(&s_d2h, cudaStreamNonBlocking);
        if (ce == cudaSuccess) ce = cudaStreamCreateWithFlags(&s_p2p, cudaStreamNonBlocking);
        if (ce == cudaSuccess) ce = cudaStreamCreateWithFlags(&s_d2d, cudaStreamNonBlocking);
    } else if (ce == cudaSuccess) {
        // Single async copy engine (e.g. WSL2 /dev/dxg): share one non-blocking CE stream to avoid
        // redundant stream overhead while preserving full compute || copy overlap.
        s_d2h = s_h2d;
        s_p2p = s_h2d;
        s_d2d = s_h2d;
    }

    if (ce != cudaSuccess) {
        if (s_d2d != nullptr && s_d2d != s_h2d) (void) cudaStreamDestroy(s_d2d);
        if (s_p2p != nullptr && s_p2p != s_h2d) (void) cudaStreamDestroy(s_p2p);
        if (s_d2h != nullptr && s_d2h != s_h2d) (void) cudaStreamDestroy(s_d2h);
        if (s_h2d != nullptr) (void) cudaStreamDestroy(s_h2d);
        for (int i = 0; i < 4; ++i) {
            if (ev_r[i] != nullptr) (void) cudaEventDestroy(ev_r[i]);
            if (ev_d[i] != nullptr) (void) cudaEventDestroy(ev_d[i]);
        }
        err = std::string("vulcan_dma_ce: stream/event init failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }

    ds.ce_h2d = static_cast<void*>(s_h2d);
    ds.ce_d2h = static_cast<void*>(s_d2h);
    ds.ce_p2p = static_cast<void*>(s_p2p);
    ds.ce_d2d = static_cast<void*>(s_d2d);
    for (int i = 0; i < 4; ++i) {
        ds.ev_src_ready[static_cast<size_t>(i)] = static_cast<void*>(ev_r[i]);
        ds.ev_ce_done[static_cast<size_t>(i)] = static_cast<void*>(ev_d[i]);
        ds.ev_ce_recorded[static_cast<size_t>(i)] = false;
    }
    ds.initialized = true;
    std::fprintf(stderr, "[strata-agx] dma_ce: active (dev=%d, min_kib=%d)\n",
                 device, env().vulcan_dma_ce_min_kib);
    return true;
#else
    (void) device; (void) ds;
    err = "vulcan_dma_ce: CUDA disabled";
    return false;
#endif
}

bool VulcanDmaCeRouter::ensure_bounce_locked(int device, DevState& ds, std::string& err) noexcept {
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    if (ds.pinned_slabs[0] != nullptr && ds.pinned_slabs[1] != nullptr) return true;
    ScopedDevGuard dg(device);
    if (!dg.ok) {
        err = "vulcan_dma_ce: cudaSetDevice failed for bounce";
        return false;
    }
    const size_t slice = std::min(kVulcanDmaCeBounceSliceBytes, kVulcanDmaCeMaxPinnedBounceBytes / 2u);
    for (size_t i = 0u; i < 2u; ++i) {
        void* p = nullptr;
        cudaEvent_t ev = nullptr;
        cudaError_t ce = cudaHostAlloc(&p, slice, cudaHostAllocPortable);
        if (ce == cudaSuccess) ce = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        if (ce != cudaSuccess) {
            if (p != nullptr) (void) cudaFreeHost(p);
            if (ev != nullptr) (void) cudaEventDestroy(ev);
            for (size_t j = 0u; j < i; ++j) {
                if (ds.pinned_slabs[j] != nullptr) { (void) cudaFreeHost(ds.pinned_slabs[j]); ds.pinned_slabs[j] = nullptr; }
                if (ds.slab_done_ev[j] != nullptr) { (void) cudaEventDestroy(static_cast<cudaEvent_t>(ds.slab_done_ev[j])); ds.slab_done_ev[j] = nullptr; }
            }
            err = std::string("vulcan_dma_ce: cudaHostAlloc bounce failed: ") + cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return false;
        }
        ds.pinned_slabs[i] = p;
        ds.slab_done_ev[i] = static_cast<void*>(ev);
    }
    ds.slab_bytes = slice;
    return true;
#else
    (void) device; (void) ds;
    err = "vulcan_dma_ce: CUDA disabled";
    return false;
#endif
}

bool VulcanDmaCeRouter::ensure_device(int device, std::string& err) noexcept {
    if (device < 0 || static_cast<size_t>(device) >= kVulcanDmaCeMaxGpus) {
        err = "vulcan_dma_ce: invalid GPU index";
        return false;
    }
    DevState& ds = devs_[static_cast<size_t>(device)];
    std::lock_guard<std::mutex> lk(ds.mu);
    return ensure_device_locked(device, ds, err);
}

void* VulcanDmaCeRouter::get_ce_stream(int device, VulcanDmaTransferKind kind) noexcept {
    if (device < 0 || static_cast<size_t>(device) >= kVulcanDmaCeMaxGpus) return nullptr;
    DevState& ds = devs_[static_cast<size_t>(device)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (!ds.initialized) return nullptr;
    switch (kind) {
        case VulcanDmaTransferKind::kH2D: return ds.ce_h2d;
        case VulcanDmaTransferKind::kD2H: return ds.ce_d2h;
        case VulcanDmaTransferKind::kP2P: return ds.ce_p2p;
        default:                          return ds.ce_d2d;
    }
}

bool VulcanDmaCeRouter::try_copy_d2d_async(
    int device, void* dst, const void* src, size_t bytes,
    void* caller_stream, bool fence_back_to_caller, std::string& err,
    bool allow_same_dev_d2d) noexcept {
    err.clear();
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    if (device < 0 || static_cast<size_t>(device) >= kVulcanDmaCeMaxGpus || dst == nullptr || src == nullptr) {
        return false;
    }
    const cudaStream_t caller_st = static_cast<cudaStream_t>(caller_stream);
    const bool capturing = is_stream_capturing_safe(caller_st);
    const int ae = query_async_engine_count(device);

    VulcanDmaRouteRequest req{};
    req.kind = VulcanDmaTransferKind::kD2D;
    req.bytes = bytes;
    req.contiguous = true;
    req.is_capturing = capturing;
    req.host_mem = VulcanHostMemClass::kDeviceOrPeer;
    req.async_engine_count = ae;
    req.min_ce_bytes = min_bytes();
    req.enabled = enabled();
    req.allow_same_dev_d2d = allow_same_dev_d2d;

    const VulcanDmaRouteDecision dec = vulcan_dma_ce_decide(req);
    if (!dec.use_ce) {
        if (capturing) stat_capture_bypass_.fetch_add(1u, std::memory_order_relaxed);
        else stat_sm_fallback_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    DevState& ds = devs_[static_cast<size_t>(device)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (!ensure_device_locked(device, ds, err)) return false;

    ScopedDevGuard dg(device);
    if (!dg.ok) {
        err = "vulcan_dma_ce: cudaSetDevice failed";
        return false;
    }

    const cudaStream_t ce_st = static_cast<cudaStream_t>(ds.ce_d2d);
    const cudaEvent_t ev_ready = static_cast<cudaEvent_t>(ds.ev_src_ready[3]);
    const cudaEvent_t ev_done = static_cast<cudaEvent_t>(ds.ev_ce_done[3]);

    cudaError_t ce = cudaEventRecord(ev_ready, caller_st);
    if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ce_st, ev_ready, 0u);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, ce_st);
    if (ce == cudaSuccess) {
        ce = cudaEventRecord(ev_done, ce_st);
        if (ce == cudaSuccess) ds.ev_ce_recorded[3] = true;
    }
    if (ce == cudaSuccess && fence_back_to_caller) {
        ce = cudaStreamWaitEvent(caller_st, ev_done, 0u);
    }
    if (ce != cudaSuccess) {
        err = std::string("vulcan_dma_ce: try_copy_d2d_async failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }

    stat_d2d_.fetch_add(1u, std::memory_order_relaxed);
    stat_bytes_.fetch_add(static_cast<uint64_t>(bytes), std::memory_order_relaxed);
    return true;
#else
    (void) device; (void) dst; (void) src; (void) bytes; (void) caller_stream; (void) fence_back_to_caller;
    return false;
#endif
}

bool VulcanDmaCeRouter::try_copy_d2d_and_signal_async(
    int device, void* dst, const void* src, size_t bytes,
    void* caller_stream, uint32_t* d_signal_sem, uint32_t gen, std::string& err,
    bool allow_same_dev_d2d) noexcept {
    err.clear();
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    if (device < 0 || static_cast<size_t>(device) >= kVulcanDmaCeMaxGpus || dst == nullptr || src == nullptr) {
        return false;
    }
    const cudaStream_t caller_st = static_cast<cudaStream_t>(caller_stream);
    const bool capturing = is_stream_capturing_safe(caller_st);
    const int ae = query_async_engine_count(device);

    VulcanDmaRouteRequest req{};
    req.kind = VulcanDmaTransferKind::kD2D;
    req.bytes = bytes;
    req.contiguous = true;
    req.is_capturing = capturing;
    req.host_mem = VulcanHostMemClass::kDeviceOrPeer;
    req.async_engine_count = ae;
    req.min_ce_bytes = min_bytes();
    req.enabled = enabled();
    req.allow_same_dev_d2d = allow_same_dev_d2d;

    const VulcanDmaRouteDecision dec = vulcan_dma_ce_decide(req);
    if (!dec.use_ce) {
        if (capturing) stat_capture_bypass_.fetch_add(1u, std::memory_order_relaxed);
        else stat_sm_fallback_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    DevState& ds = devs_[static_cast<size_t>(device)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (!ensure_device_locked(device, ds, err)) return false;

    ScopedDevGuard dg(device);
    if (!dg.ok) {
        err = "vulcan_dma_ce: cudaSetDevice failed";
        return false;
    }

    const cudaStream_t ce_st = static_cast<cudaStream_t>(ds.ce_d2d);
    const cudaEvent_t ev_ready = static_cast<cudaEvent_t>(ds.ev_src_ready[3]);
    const cudaEvent_t ev_done = static_cast<cudaEvent_t>(ds.ev_ce_done[3]);

    cudaError_t ce = cudaEventRecord(ev_ready, caller_st);
    if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ce_st, ev_ready, 0u);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, ce_st);
    if (ce != cudaSuccess) {
        err = std::string("vulcan_dma_ce: d2d_and_signal memcpy failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }
    if (d_signal_sem != nullptr) {
        if (!cuda::vulcan_dma_ce_signal_sem_agx(d_signal_sem, gen, static_cast<void*>(ce_st))) {
            err = "vulcan_dma_ce: d2d_and_signal 1-thread sem release failed";
            return false;
        }
    }
    ce = cudaEventRecord(ev_done, ce_st);
    if (ce == cudaSuccess) ds.ev_ce_recorded[3] = true;
    if (ce == cudaSuccess) ce = cudaStreamWaitEvent(caller_st, ev_done, 0u);
    if (ce != cudaSuccess) {
        err = std::string("vulcan_dma_ce: d2d_and_signal event fence failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }

    stat_d2d_.fetch_add(1u, std::memory_order_relaxed);
    stat_bytes_.fetch_add(static_cast<uint64_t>(bytes), std::memory_order_relaxed);
    return true;
#else
    (void) device; (void) dst; (void) src; (void) bytes; (void) caller_stream; (void) d_signal_sem; (void) gen;
    return false;
#endif
}

bool VulcanDmaCeRouter::try_copy_batch_d2d_async(
    int device, const void* const* srcs, void* const* dsts,
    const uint64_t* bytes_arr, int n, void* caller_stream,
    bool fence_back_to_caller, std::string& err, bool allow_same_dev_d2d) noexcept {
    err.clear();
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    if (device < 0 || static_cast<size_t>(device) >= kVulcanDmaCeMaxGpus ||
        srcs == nullptr || dsts == nullptr || bytes_arr == nullptr || n <= 0) {
        return false;
    }
    size_t total_bytes = 0u;
    size_t min_item = static_cast<size_t>(-1);
    for (int i = 0; i < n; ++i) {
        if (bytes_arr[i] == 0ull) continue;
        if (srcs[i] == nullptr || dsts[i] == nullptr) return false;
        const size_t b = static_cast<size_t>(bytes_arr[i]);
        total_bytes += b;
        if (b < min_item) min_item = b;
    }
    if (total_bytes == 0u) return true;

    const cudaStream_t caller_st = static_cast<cudaStream_t>(caller_stream);
    const bool capturing = is_stream_capturing_safe(caller_st);
    const int ae = query_async_engine_count(device);

    VulcanDmaRouteRequest req{};
    req.kind = VulcanDmaTransferKind::kD2D;
    req.bytes = min_item;  // require each contiguous slab >= crossover (e.g. 2.2 MiB GDN layer >= 64 KiB)
    req.contiguous = true;
    req.is_capturing = capturing;
    req.host_mem = VulcanHostMemClass::kDeviceOrPeer;
    req.async_engine_count = ae;
    req.min_ce_bytes = min_bytes();
    req.enabled = enabled();
    req.allow_same_dev_d2d = allow_same_dev_d2d;

    const VulcanDmaRouteDecision dec = vulcan_dma_ce_decide(req);
    if (!dec.use_ce) {
        if (capturing) stat_capture_bypass_.fetch_add(1u, std::memory_order_relaxed);
        else stat_sm_fallback_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    DevState& ds = devs_[static_cast<size_t>(device)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (!ensure_device_locked(device, ds, err)) return false;

    ScopedDevGuard dg(device);
    if (!dg.ok) {
        err = "vulcan_dma_ce: cudaSetDevice failed";
        return false;
    }

    const cudaStream_t ce_st = static_cast<cudaStream_t>(ds.ce_d2d);
    const cudaEvent_t ev_ready = static_cast<cudaEvent_t>(ds.ev_src_ready[3]);
    const cudaEvent_t ev_done = static_cast<cudaEvent_t>(ds.ev_ce_done[3]);

    cudaError_t ce = cudaEventRecord(ev_ready, caller_st);
    if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ce_st, ev_ready, 0u);
    for (int i = 0; ce == cudaSuccess && i < n; ++i) {
        if (bytes_arr[i] == 0ull || srcs[i] == dsts[i]) continue;
        ce = cudaMemcpyAsync(dsts[i], srcs[i], static_cast<size_t>(bytes_arr[i]),
                             cudaMemcpyDeviceToDevice, ce_st);
    }
    if (ce == cudaSuccess) {
        ce = cudaEventRecord(ev_done, ce_st);
        if (ce == cudaSuccess) ds.ev_ce_recorded[3] = true;
    }
    if (ce == cudaSuccess && fence_back_to_caller) {
        ce = cudaStreamWaitEvent(caller_st, ev_done, 0u);
    }
    if (ce != cudaSuccess) {
        err = std::string("vulcan_dma_ce: try_copy_batch_d2d_async failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }

    stat_d2d_.fetch_add(1u, std::memory_order_relaxed);
    stat_bytes_.fetch_add(static_cast<uint64_t>(total_bytes), std::memory_order_relaxed);
    return true;
#else
    (void) device; (void) srcs; (void) dsts; (void) bytes_arr; (void) n; (void) caller_stream; (void) fence_back_to_caller;
    return false;
#endif
}

bool VulcanDmaCeRouter::try_copy_p2p_async(
    int dst_dev, void* dst, int src_dev, const void* src, size_t bytes,
    void* src_caller_stream, void* dst_caller_stream,
    uint32_t* peer_ready_sem, uint32_t sem_gen, std::string& err) noexcept {
    err.clear();
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    if (src_dev < 0 || static_cast<size_t>(src_dev) >= kVulcanDmaCeMaxGpus ||
        dst_dev < 0 || static_cast<size_t>(dst_dev) >= kVulcanDmaCeMaxGpus ||
        dst == nullptr || src == nullptr) {
        return false;
    }
    const cudaStream_t src_st = static_cast<cudaStream_t>(src_caller_stream);
    const bool capturing = is_stream_capturing_safe(src_st);
    const int ae = query_async_engine_count(src_dev);

    VulcanDmaRouteRequest req{};
    req.kind = VulcanDmaTransferKind::kP2P;
    req.bytes = bytes;
    req.contiguous = true;
    req.is_capturing = capturing;
    req.host_mem = VulcanHostMemClass::kDeviceOrPeer;
    req.async_engine_count = ae;
    req.min_ce_bytes = min_bytes();
    req.enabled = enabled();

    const VulcanDmaRouteDecision dec = vulcan_dma_ce_decide(req);
    if (!dec.use_ce) {
        if (capturing) stat_capture_bypass_.fetch_add(1u, std::memory_order_relaxed);
        else stat_sm_fallback_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    DevState& ds = devs_[static_cast<size_t>(src_dev)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (!ensure_device_locked(src_dev, ds, err)) return false;

    cudaEvent_t ev_done = nullptr;
    {
        ScopedDevGuard dg_src(src_dev);
        if (!dg_src.ok) {
            err = "vulcan_dma_ce: cudaSetDevice(src) failed";
            return false;
        }
        const cudaStream_t ce_st = static_cast<cudaStream_t>(ds.ce_p2p);
        const cudaEvent_t ev_ready = static_cast<cudaEvent_t>(ds.ev_src_ready[2]);
        ev_done = static_cast<cudaEvent_t>(ds.ev_ce_done[2]);

        cudaError_t ce = cudaEventRecord(ev_ready, src_st);
        if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ce_st, ev_ready, 0u);
        if (ce == cudaSuccess) {
            ce = (src_dev == dst_dev)
                ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, ce_st)
                : cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, ce_st);
        }
        if (ce != cudaSuccess) {
            err = std::string("vulcan_dma_ce: P2P copy failed: ") + cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return false;
        }
        // Stream order on ce_st strictly guarantees cudaMemcpyPeerAsync completes before the
        // 1-thread release semaphore signal fires (zero WAW/WAR race with consumer).
        if (peer_ready_sem != nullptr) {
            if (!cuda::vulcan_dma_ce_signal_sem_agx(peer_ready_sem, sem_gen, static_cast<void*>(ce_st))) {
                err = "vulcan_dma_ce: P2P 1-thread sem release failed";
                return false;
            }
        }
        ce = cudaEventRecord(ev_done, ce_st);
        if (ce == cudaSuccess) ds.ev_ce_recorded[2] = true;
        if (ce != cudaSuccess) {
            err = std::string("vulcan_dma_ce: P2P event record failed: ") + cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return false;
        }
    }

    if (dst_caller_stream != nullptr) {
        ScopedDevGuard dg_dst(dst_dev);
        if (!dg_dst.ok) {
            err = "vulcan_dma_ce: cudaSetDevice(dst) failed";
            return false;
        }
        const cudaError_t we = cudaStreamWaitEvent(static_cast<cudaStream_t>(dst_caller_stream), ev_done, 0u);
        if (we != cudaSuccess) {
            err = std::string("vulcan_dma_ce: dst cudaStreamWaitEvent failed: ") + cudaGetErrorString(we);
            (void) cudaGetLastError();
            return false;
        }
    }

    stat_p2p_.fetch_add(1u, std::memory_order_relaxed);
    stat_bytes_.fetch_add(static_cast<uint64_t>(bytes), std::memory_order_relaxed);
    return true;
#else
    (void) dst_dev; (void) dst; (void) src_dev; (void) src; (void) bytes;
    (void) src_caller_stream; (void) dst_caller_stream; (void) peer_ready_sem; (void) sem_gen;
    return false;
#endif
}

bool VulcanDmaCeRouter::try_copy_h2d_async(
    int device, void* dst_dev, const void* src_host, size_t bytes,
    void* caller_stream, bool fence_back_to_caller, std::string& err) noexcept {
    err.clear();
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    if (device < 0 || static_cast<size_t>(device) >= kVulcanDmaCeMaxGpus ||
        dst_dev == nullptr || src_host == nullptr) {
        return false;
    }
    const cudaStream_t caller_st = static_cast<cudaStream_t>(caller_stream);
    const bool capturing = is_stream_capturing_safe(caller_st);
    const int ae = query_async_engine_count(device);
    const VulcanHostMemClass hclass = classify_host_ptr(src_host);

    VulcanDmaRouteRequest req{};
    req.kind = VulcanDmaTransferKind::kH2D;
    req.bytes = bytes;
    req.contiguous = true;
    req.is_capturing = capturing;
    req.host_mem = hclass;
    req.async_engine_count = ae;
    req.min_ce_bytes = min_bytes();
    req.enabled = enabled();

    const VulcanDmaRouteDecision dec = vulcan_dma_ce_decide(req);
    if (!dec.use_ce) {
        if (capturing) stat_capture_bypass_.fetch_add(1u, std::memory_order_relaxed);
        else stat_sm_fallback_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    DevState& ds = devs_[static_cast<size_t>(device)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (!ensure_device_locked(device, ds, err)) return false;

    ScopedDevGuard dg(device);
    if (!dg.ok) {
        err = "vulcan_dma_ce: cudaSetDevice failed";
        return false;
    }

    const cudaStream_t ce_st = static_cast<cudaStream_t>(ds.ce_h2d);
    const cudaEvent_t ev_ready = static_cast<cudaEvent_t>(ds.ev_src_ready[0]);
    const cudaEvent_t ev_done = static_cast<cudaEvent_t>(ds.ev_ce_done[0]);

    cudaError_t ce = cudaEventRecord(ev_ready, caller_st);
    if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ce_st, ev_ready, 0u);

    if (!dec.use_pinned_bounce) {
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, ce_st);
        }
    } else {
        if (!ensure_bounce_locked(device, ds, err)) return false;
        const uint8_t* sp = static_cast<const uint8_t*>(src_host);
        uint8_t* dp = static_cast<uint8_t*>(dst_dev);
        size_t off = 0u;
        size_t idx = 0u;
        while (ce == cudaSuccess && off < bytes) {
            const size_t k = std::min(ds.slab_bytes, bytes - off);
            const size_t sidx = idx & 1u;
            // Ensure previous H2D from this slab completed before refilling it.
            if (idx >= 2u) {
                ce = cudaEventSynchronize(static_cast<cudaEvent_t>(ds.slab_done_ev[sidx]));
                if (ce != cudaSuccess) break;
            }
            std::memcpy(ds.pinned_slabs[sidx], sp + off, k);
            ce = cudaMemcpyAsync(dp + off, ds.pinned_slabs[sidx], k, cudaMemcpyHostToDevice, ce_st);
            if (ce == cudaSuccess) {
                ce = cudaEventRecord(static_cast<cudaEvent_t>(ds.slab_done_ev[sidx]), ce_st);
            }
            off += k;
            ++idx;
        }
        // Wait for the final 1-2 slab DMA reads so subsequent callers can reuse pinned_slabs safely.
        const size_t used = std::min<size_t>(idx, 2u);
        for (size_t u = 0u; ce == cudaSuccess && u < used; ++u) {
            ce = cudaEventSynchronize(static_cast<cudaEvent_t>(ds.slab_done_ev[u]));
        }
        if (ce != cudaSuccess && idx > 0u) {
            // Drain any in-flight slab DMAs before releasing ds.mu so pinned_slabs cannot race reuse.
            (void) cudaStreamSynchronize(ce_st);
        }
        stat_bounce_.fetch_add(1u, std::memory_order_relaxed);
    }

    if (ce == cudaSuccess) {
        ce = cudaEventRecord(ev_done, ce_st);
        if (ce == cudaSuccess) ds.ev_ce_recorded[0] = true;
    }
    if (ce == cudaSuccess && fence_back_to_caller) {
        ce = cudaStreamWaitEvent(caller_st, ev_done, 0u);
    }
    if (ce != cudaSuccess) {
        err = std::string("vulcan_dma_ce: try_copy_h2d_async failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }

    stat_h2d_.fetch_add(1u, std::memory_order_relaxed);
    stat_bytes_.fetch_add(static_cast<uint64_t>(bytes), std::memory_order_relaxed);
    return true;
#else
    (void) device; (void) dst_dev; (void) src_host; (void) bytes; (void) caller_stream; (void) fence_back_to_caller;
    return false;
#endif
}

bool VulcanDmaCeRouter::try_copy_d2h_async(
    int device, void* dst_host, const void* src_dev, size_t bytes,
    void* caller_stream, bool sync_before_return, std::string& err) noexcept {
    err.clear();
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    if (device < 0 || static_cast<size_t>(device) >= kVulcanDmaCeMaxGpus ||
        dst_host == nullptr || src_dev == nullptr) {
        return false;
    }
    const cudaStream_t caller_st = static_cast<cudaStream_t>(caller_stream);
    const bool capturing = is_stream_capturing_safe(caller_st);
    const int ae = query_async_engine_count(device);
    const VulcanHostMemClass hclass = classify_host_ptr(dst_host);

    VulcanDmaRouteRequest req{};
    req.kind = VulcanDmaTransferKind::kD2H;
    req.bytes = bytes;
    req.contiguous = true;
    req.is_capturing = capturing;
    req.host_mem = hclass;
    req.async_engine_count = ae;
    req.min_ce_bytes = min_bytes();
    req.enabled = enabled();

    const VulcanDmaRouteDecision dec = vulcan_dma_ce_decide(req);
    if (!dec.use_ce) {
        if (capturing) stat_capture_bypass_.fetch_add(1u, std::memory_order_relaxed);
        else stat_sm_fallback_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    DevState& ds = devs_[static_cast<size_t>(device)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (!ensure_device_locked(device, ds, err)) return false;

    ScopedDevGuard dg(device);
    if (!dg.ok) {
        err = "vulcan_dma_ce: cudaSetDevice failed";
        return false;
    }

    const cudaStream_t ce_st = static_cast<cudaStream_t>(ds.ce_d2h);
    const cudaEvent_t ev_ready = static_cast<cudaEvent_t>(ds.ev_src_ready[1]);
    const cudaEvent_t ev_done = static_cast<cudaEvent_t>(ds.ev_ce_done[1]);

    cudaError_t ce = cudaEventRecord(ev_ready, caller_st);
    if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ce_st, ev_ready, 0u);

    if (!dec.use_pinned_bounce) {
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost, ce_st);
        }
        if (ce == cudaSuccess) {
            ce = cudaEventRecord(ev_done, ce_st);
            if (ce == cudaSuccess) ds.ev_ce_recorded[1] = true;
        }
        if (ce == cudaSuccess && sync_before_return) {
            ce = cudaEventSynchronize(ev_done);
        }
    } else {
        if (!ensure_bounce_locked(device, ds, err)) return false;
        uint8_t* dp = static_cast<uint8_t*>(dst_host);
        const uint8_t* sp = static_cast<const uint8_t*>(src_dev);
        size_t off = 0u;
        size_t idx = 0u;
        size_t prev_off = 0u;
        size_t prev_len = 0u;
        while (ce == cudaSuccess && off < bytes) {
            const size_t k = std::min(ds.slab_bytes, bytes - off);
            const size_t sidx = idx & 1u;
            ce = cudaMemcpyAsync(ds.pinned_slabs[sidx], sp + off, k, cudaMemcpyDeviceToHost, ce_st);
            if (ce == cudaSuccess) {
                ce = cudaEventRecord(static_cast<cudaEvent_t>(ds.slab_done_ev[sidx]), ce_st);
            }
            // Overlap copying previous slab to pageable dst while current slab DMAs on CE.
            if (ce == cudaSuccess && idx > 0u) {
                const size_t pidx = (idx - 1u) & 1u;
                ce = cudaEventSynchronize(static_cast<cudaEvent_t>(ds.slab_done_ev[pidx]));
                if (ce == cudaSuccess) {
                    std::memcpy(dp + prev_off, ds.pinned_slabs[pidx], prev_len);
                }
            }
            prev_off = off;
            prev_len = k;
            off += k;
            ++idx;
        }
        if (ce == cudaSuccess && idx > 0u) {
            const size_t last_idx = (idx - 1u) & 1u;
            ce = cudaEventSynchronize(static_cast<cudaEvent_t>(ds.slab_done_ev[last_idx]));
            if (ce == cudaSuccess) {
                std::memcpy(dp + prev_off, ds.pinned_slabs[last_idx], prev_len);
            }
        }
        if (ce != cudaSuccess && idx > 0u) {
            // Drain any in-flight slab DMAs before releasing ds.mu so pinned_slabs cannot race reuse.
            (void) cudaStreamSynchronize(ce_st);
        }
        if (ce == cudaSuccess) {
            ce = cudaEventRecord(ev_done, ce_st);
            if (ce == cudaSuccess) ds.ev_ce_recorded[1] = true;
        }
        stat_bounce_.fetch_add(1u, std::memory_order_relaxed);
    }

    if (ce != cudaSuccess) {
        err = std::string("vulcan_dma_ce: try_copy_d2h_async failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }

    stat_d2h_.fetch_add(1u, std::memory_order_relaxed);
    stat_bytes_.fetch_add(static_cast<uint64_t>(bytes), std::memory_order_relaxed);
    return true;
#else
    (void) device; (void) dst_host; (void) src_dev; (void) bytes; (void) caller_stream; (void) sync_before_return;
    return false;
#endif
}

bool VulcanDmaCeRouter::wait_last_done_on_stream(int device, void* target_stream, std::string& err) noexcept {
    err.clear();
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    if (device < 0 || static_cast<size_t>(device) >= kVulcanDmaCeMaxGpus) return true;
    DevState& ds = devs_[static_cast<size_t>(device)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (!ds.initialized) return true;
    ScopedDevGuard dg(device);
    if (!dg.ok) {
        err = "vulcan_dma_ce: wait_last_done_on_stream cudaSetDevice failed";
        return false;
    }
    for (size_t i = 0; i < 4u; ++i) {
        if (!ds.ev_ce_recorded[i] || ds.ev_ce_done[i] == nullptr) continue;
        const cudaError_t ce = cudaStreamWaitEvent(static_cast<cudaStream_t>(target_stream),
                                                   static_cast<cudaEvent_t>(ds.ev_ce_done[i]), 0u);
        if (ce != cudaSuccess) {
            err = std::string("vulcan_dma_ce: wait_last_done_on_stream failed: ") + cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
#else
    (void) device; (void) target_stream;
    return true;
#endif
}

bool VulcanDmaCeRouter::sync_device(int device) noexcept {
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    if (device < 0 || static_cast<size_t>(device) >= kVulcanDmaCeMaxGpus) return true;
    DevState& ds = devs_[static_cast<size_t>(device)];
    std::lock_guard<std::mutex> lk(ds.mu);
    if (!ds.initialized) return true;
    ScopedDevGuard dg(device);
    if (!dg.ok) return false;
    bool ok = true;
    auto sync_one = [&](void* s) {
        if (s != nullptr && cudaStreamSynchronize(static_cast<cudaStream_t>(s)) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
        }
    };
    sync_one(ds.ce_h2d);
    if (ds.ce_d2h != ds.ce_h2d) sync_one(ds.ce_d2h);
    if (ds.ce_p2p != ds.ce_h2d) sync_one(ds.ce_p2p);
    if (ds.ce_d2d != ds.ce_h2d) sync_one(ds.ce_d2d);
    return ok;
#else
    (void) device;
    return true;
#endif
}

void VulcanDmaCeRouter::shutdown() noexcept {
#if STRATA_VULCAN_DMA_CE_HAS_CUDA
    int probe_dev = -1;
    const cudaError_t probe = cudaGetDevice(&probe_dev);
    if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) {
        return;
    }
    for (size_t d = 0u; d < kVulcanDmaCeMaxGpus; ++d) {
        DevState& ds = devs_[d];
        std::lock_guard<std::mutex> lk(ds.mu);
        if (!ds.initialized && ds.pinned_slabs[0] == nullptr) continue;
        ScopedDevGuard dg(static_cast<int>(d));
        if (!dg.ok) continue;

        auto sync_and_destroy = [&](void*& s, void* base) {
            if (s != nullptr) {
                (void) cudaStreamSynchronize(static_cast<cudaStream_t>(s));
                if (s != base) (void) cudaStreamDestroy(static_cast<cudaStream_t>(s));
                s = nullptr;
            }
        };
        void* base = ds.ce_h2d;
        sync_and_destroy(ds.ce_d2d, base);
        sync_and_destroy(ds.ce_p2p, base);
        sync_and_destroy(ds.ce_d2h, base);
        if (ds.ce_h2d != nullptr) {
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(ds.ce_h2d));
            (void) cudaStreamDestroy(static_cast<cudaStream_t>(ds.ce_h2d));
            ds.ce_h2d = nullptr;
        }
        for (size_t i = 0u; i < 4u; ++i) {
            if (ds.ev_src_ready[i] != nullptr) {
                (void) cudaEventDestroy(static_cast<cudaEvent_t>(ds.ev_src_ready[i]));
                ds.ev_src_ready[i] = nullptr;
            }
            if (ds.ev_ce_done[i] != nullptr) {
                (void) cudaEventDestroy(static_cast<cudaEvent_t>(ds.ev_ce_done[i]));
                ds.ev_ce_done[i] = nullptr;
            }
            ds.ev_ce_recorded[i] = false;
        }
        for (size_t i = 0u; i < 2u; ++i) {
            if (ds.slab_done_ev[i] != nullptr) {
                (void) cudaEventDestroy(static_cast<cudaEvent_t>(ds.slab_done_ev[i]));
                ds.slab_done_ev[i] = nullptr;
            }
            if (ds.pinned_slabs[i] != nullptr) {
                (void) cudaFreeHost(ds.pinned_slabs[i]);
                ds.pinned_slabs[i] = nullptr;
            }
        }
        ds.slab_bytes = 0u;
        ds.initialized = false;
        (void) cudaGetLastError();
    }
#endif
}

VulcanDmaCeStats VulcanDmaCeRouter::stats() const noexcept {
    VulcanDmaCeStats s{};
    s.d2d_ce_calls = stat_d2d_.load(std::memory_order_relaxed);
    s.h2d_ce_calls = stat_h2d_.load(std::memory_order_relaxed);
    s.d2h_ce_calls = stat_d2h_.load(std::memory_order_relaxed);
    s.p2p_ce_calls = stat_p2p_.load(std::memory_order_relaxed);
    s.pinned_bounce_calls = stat_bounce_.load(std::memory_order_relaxed);
    s.sm_fallback_calls = stat_sm_fallback_.load(std::memory_order_relaxed);
    s.capture_bypass_calls = stat_capture_bypass_.load(std::memory_order_relaxed);
    s.ce_bytes_total = stat_bytes_.load(std::memory_order_relaxed);
    return s;
}

void VulcanDmaCeRouter::reset_stats() noexcept {
    stat_d2d_.store(0u, std::memory_order_relaxed);
    stat_h2d_.store(0u, std::memory_order_relaxed);
    stat_d2h_.store(0u, std::memory_order_relaxed);
    stat_p2p_.store(0u, std::memory_order_relaxed);
    stat_bounce_.store(0u, std::memory_order_relaxed);
    stat_sm_fallback_.store(0u, std::memory_order_relaxed);
    stat_capture_bypass_.store(0u, std::memory_order_relaxed);
    stat_bytes_.store(0u, std::memory_order_relaxed);
}

VulcanDmaCeRouter& global_vulcan_dma_ce_router() noexcept {
    static VulcanDmaCeRouter* r = new VulcanDmaCeRouter();  // process-lifetime to avoid static-dtor teardown races
    return *r;
}

}  // namespace strata::agx
