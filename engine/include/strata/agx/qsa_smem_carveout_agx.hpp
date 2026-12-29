#pragma once
// include/strata/agx/qsa_smem_carveout_agx.hpp - Opt-in 100 KiB SMEM carveout helper for QSA decode
// attention on sm_80+ (Ampere sm_86 RTX 3090 & Ada sm_89 RTX 4090).
//
// Strictly opt-in via STRATA_QSA_SMEM_CARVEOUT=1 (default 0 -> byte-identical to upstream v0.2.42).
// Setting cudaFuncAttributePreferredSharedMemoryCarveout = cudaSharedmemCarveoutMaxShared on sm_86
// raises QSA chunk attention occupancy from 4 -> 6 CTAs/SM (~11.5 KiB x 6 <= 100 KiB, 48 warps/SM)
// and FP16-TC INT8-KV chunk attention from 3 -> 6 CTAs/SM (~15.4 KiB x 6 <= 100 KiB), 0-ULP bit-exact.

#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/env.hpp"

#include <cuda_runtime.h>

#include <atomic>

namespace strata::agx {

template <typename Fn>
inline void qsa_set_max_smem_carveout_one(Fn fn) noexcept {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

/// Apply 100 KiB SMEM carveout once per CUDA device (sm_80+) for an arbitrary pack of kernel symbols.
/// 100% CUDA-Graph capture safe via ScopedCaptureRelaxed; fast-path atomic check costs 1 relaxed load.
template <int SiteId, typename... KernelFns>
inline void qsa_apply_smem_carveout_once_agx(KernelFns... fns) noexcept {
    if (!env().qsa_smem_carveout) return;
    static std::atomic<int> done[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    if (done[dev].load(std::memory_order_acquire) != 0) return;
    ScopedCaptureRelaxed capture_guard;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) {
        (qsa_set_max_smem_carveout_one(fns), ...);
    } else {
        (void) cudaGetLastError();
    }
    done[dev].store(1, std::memory_order_release);
}

}  // namespace strata::agx
