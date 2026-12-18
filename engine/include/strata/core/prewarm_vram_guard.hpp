#pragma once
#ifdef STRATA_Q4_OPT

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "strata/core/on_device.hpp"
#include "strata/core/q4_opt.hpp"

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

namespace strata::core {

/// One-shot boot helper to read physical GPU free VRAM via NVML (dynamically loaded; never linked,
/// never polled on teardown). Returns false if NVML is unavailable so callers fall back to cuda_delta.
inline bool qwen4_nvml_device_free_bytes(int dev, uint64_t& out_free) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    struct NvmlMemory {
        unsigned long long total;
        unsigned long long free;
        unsigned long long used;
    };
    using InitFn = int (*)();
    using ByBusFn = int (*)(const char*, void**);
    using MemFn = int (*)(void*, NvmlMemory*);
    struct NvmlLib {
        ByBusFn by_bus = nullptr;
        MemFn mem = nullptr;
        NvmlLib() {
#if defined(_WIN32)
            HMODULE h = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (h == nullptr) return;
            const auto init = reinterpret_cast<InitFn>(reinterpret_cast<void*>(GetProcAddress(h, "nvmlInit_v2")));
            const auto bus = reinterpret_cast<ByBusFn>(
                reinterpret_cast<void*>(GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2")));
            const auto m = reinterpret_cast<MemFn>(
                reinterpret_cast<void*>(GetProcAddress(h, "nvmlDeviceGetMemoryInfo")));
#else
            void* h = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (h == nullptr) return;
            const auto init = reinterpret_cast<InitFn>(dlsym(h, "nvmlInit_v2"));
            const auto bus = reinterpret_cast<ByBusFn>(dlsym(h, "nvmlDeviceGetHandleByPciBusId_v2"));
            const auto m = reinterpret_cast<MemFn>(dlsym(h, "nvmlDeviceGetMemoryInfo"));
#endif
            if (init == nullptr || bus == nullptr || m == nullptr || init() != 0) return;
            by_bus = bus;
            mem = m;
        }
    };
    static const NvmlLib lib;
    if (lib.by_bus == nullptr || lib.mem == nullptr) return false;
    char pci_bus[64] = {};
    if (cudaDeviceGetPCIBusId(pci_bus, static_cast<int>(sizeof(pci_bus)), dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    void* handle = nullptr;
    NvmlMemory m{};
    if (lib.by_bus(pci_bus, &handle) != 0 || handle == nullptr) return false;
    if (lib.mem(handle, &m) != 0) return false;
    out_free = static_cast<uint64_t>(m.free);
    return true;
#else
    (void) dev;
    (void) out_free;
    return false;
#endif
}

inline int& qwen4_prewarm_vram_guard_depth() noexcept {
    static thread_local int depth = 0;
    return depth;
}

/// Accounts boot prewarm VRAM consumption across either a single device (`device >= 0`) or ALL active
/// CUDA devices (`device == -1`; pass `device == -2` for a disabled no-op guard) so prefill W8/W8I8/W16
/// promotion thresholds stay bit-identical to baseline (`STRATA_QWEN4_BATCH_GROUP_GRAPHS=0`).
/// Always switches via `cudaSetDevice(d)` and restores the caller's device before returning.
/// Nesting-safe: only the outermost guard adds to `qwen4_boot_prewarm_vram_bytes` (zero double-counting),
/// while inner per-stage guards still populate their own `delta`/`cuda_delta`/`nvml_delta` for logging.
struct PrewarmVramGuard {
    static constexpr int kMaxDevs = 16;

    int dev = 0;
    int dev_count = 0;
    int devs[kMaxDevs]{};
    size_t fb0[kMaxDevs]{};
    uint64_t nvml0[kMaxDevs]{};
    bool have_cuda0[kMaxDevs]{};
    bool have_nvml0[kMaxDevs]{};
    bool slab_flush = true;
    uint64_t max_credit_per_dev = 0;  // 0 = uncapped
    bool owns_accounting = false;
    bool active = false;
    uint64_t dev_cuda_delta[kMaxDevs]{};
    uint64_t dev_nvml_delta[kMaxDevs]{};
    uint64_t dev_delta[kMaxDevs]{};
    uint64_t dev_credit[kMaxDevs]{};
    uint64_t cuda_delta = 0;
    uint64_t nvml_delta = 0;
    uint64_t delta = 0;

    explicit PrewarmVramGuard(int device = -1, bool enable_slab_flush = true, uint64_t max_credit_per_device = 0)
        : dev(device >= 0 ? device : 0), slab_flush(enable_slab_flush), max_credit_per_dev(max_credit_per_device) {
        if (device == -2) return;  // explicitly disabled no-op guard

        int saved_dev = -1;
        const bool have_saved = (cudaGetDevice(&saved_dev) == cudaSuccess);
        if (!have_saved) (void) cudaGetLastError();

        if (device < 0) {
            int n_dev = 0;
            if (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev > 0) {
                dev_count = std::min(n_dev, kMaxDevs);
                for (int i = 0; i < dev_count; ++i) devs[i] = i;
            } else {
                (void) cudaGetLastError();
            }
        } else if (device < kMaxDevs) {
            dev_count = 1;
            devs[0] = device;
        }

        for (int i = 0; i < dev_count; ++i) {
            const int d = devs[i];
            if (tls_cuda_set_device(d) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            if (cudaDeviceSynchronize() != cudaSuccess) (void) cudaGetLastError();
            size_t tb0 = 0;
            have_cuda0[i] = (cudaMemGetInfo(&fb0[i], &tb0) == cudaSuccess);
            if (!have_cuda0[i]) (void) cudaGetLastError();
            have_nvml0[i] = qwen4_nvml_device_free_bytes(d, nvml0[i]);
            if (have_cuda0[i] || have_nvml0[i]) active = true;
        }

        if (have_saved && saved_dev >= 0) {
            if (tls_cuda_set_device(saved_dev) != cudaSuccess) (void) cudaGetLastError();
        }

        if (active) {
            owns_accounting = (qwen4_prewarm_vram_guard_depth() == 0);
            if (owns_accounting) ++qwen4_prewarm_vram_guard_depth();
        }
    }

    PrewarmVramGuard(const PrewarmVramGuard&) = delete;
    PrewarmVramGuard& operator=(const PrewarmVramGuard&) = delete;

    void record() {
        if (!active) return;
        active = false;

        int saved_dev = -1;
        const bool have_saved = (cudaGetDevice(&saved_dev) == cudaSuccess);
        if (!have_saved) (void) cudaGetLastError();

        cuda_delta = 0;
        nvml_delta = 0;
        delta = 0;

        for (int i = 0; i < dev_count; ++i) {
            if (!have_cuda0[i] && !have_nvml0[i]) continue;
            const int d = devs[i];
            if (tls_cuda_set_device(d) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            if (cudaDeviceSynchronize() != cudaSuccess) (void) cudaGetLastError();
            if (owns_accounting && slab_flush) {
                // Flush the small-object cudaMalloc sub-allocator (~128 KiB, retained 2-MiB slab),
                // a fresh non-blocking stream + async memset, and a 1 MiB user-heap probe (zero lazy CUBIN loads)
                // so any depleted tail 2-MiB CUDA driver chunk commits inside this guard rather than
                // spilling on boot_weight_crc or the first prefill W8 promotion.
                cudaStream_t flush_st = nullptr;
                const bool have_st = (cudaStreamCreateWithFlags(&flush_st, cudaStreamNonBlocking) == cudaSuccess);
                if (!have_st) (void) cudaGetLastError();
                void* small_probe = nullptr;
                if (cudaMalloc(&small_probe, 128ULL << 10) == cudaSuccess) {
                    if (have_st) {
                        (void) cudaMemsetAsync(small_probe, 0, 128ULL << 10, flush_st);
                        (void) cudaStreamSynchronize(flush_st);
                    } else {
                        (void) cudaMemset(small_probe, 0, 128ULL << 10);
                    }
                    (void) cudaFree(small_probe);
                } else {
                    (void) cudaGetLastError();
                }
                if (have_st) (void) cudaStreamDestroy(flush_st);
                void* probe = nullptr;
                if (cudaMalloc(&probe, 1ULL << 20) == cudaSuccess) {
                    (void) cudaFree(probe);
                } else {
                    (void) cudaGetLastError();
                }
                if (cudaDeviceSynchronize() != cudaSuccess) (void) cudaGetLastError();
            }
            if (have_cuda0[i]) {
                size_t fb1 = 0, tb1 = 0;
                if (cudaMemGetInfo(&fb1, &tb1) == cudaSuccess) {
                    if (fb0[i] > fb1) dev_cuda_delta[d] = static_cast<uint64_t>(fb0[i] - fb1);
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (have_nvml0[i]) {
                uint64_t nvml1 = 0;
                if (qwen4_nvml_device_free_bytes(d, nvml1) && nvml0[i] > nvml1) {
                    dev_nvml_delta[d] = nvml0[i] - nvml1;
                }
            }
            dev_delta[d] = std::max(dev_cuda_delta[d], dev_nvml_delta[d]);
            dev_credit[d] = (max_credit_per_dev > 0) ? std::min(dev_delta[d], max_credit_per_dev) : dev_delta[d];
            cuda_delta += dev_cuda_delta[d];
            nvml_delta += dev_nvml_delta[d];
            delta += dev_delta[d];
            if (owns_accounting && dev_credit[d] > 0) {
                strata::core::qwen4_add_boot_prewarm_vram_bytes(d, dev_credit[d]);
            }
        }

        if (have_saved && saved_dev >= 0) {
            if (tls_cuda_set_device(saved_dev) != cudaSuccess) (void) cudaGetLastError();
        }

        if (owns_accounting) {
            owns_accounting = false;
            if (qwen4_prewarm_vram_guard_depth() > 0) --qwen4_prewarm_vram_guard_depth();
        }
    }

    ~PrewarmVramGuard() { record(); }
};

}  // namespace strata::core

#endif
