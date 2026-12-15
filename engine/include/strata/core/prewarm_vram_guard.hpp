#pragma once
#ifdef STRATA_Q4_OPT

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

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

/// Accounts boot graph-prewarm VRAM consumption on `dev` so prefill W8 parity thresholds stay aligned
/// with baseline (`STRATA_QWEN4_BATCH_GROUP_GRAPHS=0`). Syncs before sampling, runs a one-shot 1 MiB
/// slab-flush probe before sampling `fb1` so any sub-2 MiB CUDA allocator overhang is captured inside
/// the guard, and cross-checks against one-shot NVML `nvmlDeviceGetMemoryInfo` (`max(cuda, nvml)`).
struct PrewarmVramGuard {
    int dev = 0;
    size_t fb0 = 0;
    uint64_t nvml0 = 0;
    bool have_cuda0 = false;
    bool have_nvml0 = false;
    bool active = false;
    uint64_t cuda_delta = 0;
    uint64_t nvml_delta = 0;
    uint64_t delta = 0;

    explicit PrewarmVramGuard(int device) : dev(device), active(true) {
        if (cudaDeviceSynchronize() != cudaSuccess) (void) cudaGetLastError();
        size_t tb0 = 0;
        have_cuda0 = (cudaMemGetInfo(&fb0, &tb0) == cudaSuccess);
        if (!have_cuda0) (void) cudaGetLastError();
        have_nvml0 = qwen4_nvml_device_free_bytes(dev, nvml0);
        active = have_cuda0 || have_nvml0;
    }

    void record() {
        if (!active) return;
        active = false;
        if (cudaDeviceSynchronize() != cudaSuccess) (void) cudaGetLastError();
        void* probe = nullptr;
        if (cudaMalloc(&probe, 1ULL << 20) == cudaSuccess) {
            (void) cudaFree(probe);
        } else {
            (void) cudaGetLastError();
        }
        if (cudaDeviceSynchronize() != cudaSuccess) (void) cudaGetLastError();
        if (have_cuda0) {
            size_t fb1 = 0, tb1 = 0;
            if (cudaMemGetInfo(&fb1, &tb1) == cudaSuccess) {
                if (fb0 > fb1) cuda_delta = static_cast<uint64_t>(fb0 - fb1);
            } else {
                (void) cudaGetLastError();
            }
        }
        if (have_nvml0) {
            uint64_t nvml1 = 0;
            if (qwen4_nvml_device_free_bytes(dev, nvml1) && nvml0 > nvml1) {
                nvml_delta = nvml0 - nvml1;
            }
        }
        delta = std::max(cuda_delta, nvml_delta);
        if (delta > 0) {
            strata::core::qwen4_add_boot_prewarm_vram_bytes(dev, delta);
        }
    }

    ~PrewarmVramGuard() { record(); }
};

}  // namespace strata::core

#endif
