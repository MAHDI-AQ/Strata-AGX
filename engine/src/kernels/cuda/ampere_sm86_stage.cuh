// engine/src/kernels/cuda/ampere_sm86_stage.cuh - Opt-in Ampere sm_86 cp.async.cg SMEM staging helpers.
//
// MIT License
// Adapted from alesha-pro/Strata (commits a91af5eca, f00e2deb1, MIT License).
//
// Strictly opt-in via STRATA_AMPERE_SM86_STAGE bitmask (default 0, #ifdef STRATA_Q4_OPT):
//   bit 0 (1):  Q5_K/Q6_K SMEM-staged MMVQ for n_in == 2048
//   bit 1 (2):  AoS Hyper-Connection down via gr_down_q8_sm70_v2_kernel (only when SoA128 is off)
//   bit 2 (4):  AoS Hyper-Connection up via gr_mid_q8_tc_q4_kernel + gr_up_q8_tc_q4_8_kernel (only when SoA128 is off)
//   bit 3 (8):  Q8_0 SMEM-staged MMVQ for n_in == 2048, n_out in {2048, 4096, 8192}, NC in [2..8]
//   bit 4 (16): AoS Hyper-Connection down via gr_down_q8_q4_kernel (only when SoA128 is off)
//   bit 5 (32): allow cross-arch parity/sanitizer test execution on any sm_80+ device
#pragma once
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
#include <cuda_runtime.h>
#include <atomic>
#include <cstdlib>

namespace strata::kernels {

inline unsigned ampere_sm86_stage_mask() {
    static const unsigned requested = [] {
        const char* p = std::getenv("STRATA_AMPERE_SM86_STAGE");
        return (p && p[0]) ? static_cast<unsigned>(std::strtoul(p, nullptr, 0)) : 0u;
    }();
    if (!requested) return 0u;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0u;
    }
    static std::atomic<int> cap[64]{};
    int cur = cap[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        if (!swapped) (void) cudaGetLastError();
        int major = 0, minor = 0, sms = 0;
        const bool ok =
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        if (swapped) {
            if (cudaThreadExchangeStreamCaptureMode(&prev_mode) != cudaSuccess) (void) cudaGetLastError();
        }
        cur = ok ? ((major == 8 && minor == 6 && sms >= 68) ? 2 : (major >= 8 ? 1 : -1)) : -1;
        cap[dev].store(cur, std::memory_order_release);
    }
    if (cur == 2 || ((requested & 32u) && cur > 0)) return requested & 31u;
    return 0u;
}

template <int V>
__device__ __forceinline__ void ampere_sm86_stage_row(uint4 (&dst)[V],
                                                      const uint4* __restrict__ src, int lane) {
#pragma unroll
    for (int i = lane; i < V; i += 32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(addr), "l"(src + i) : "memory");
#else
        dst[i] = src[i];
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
#endif
    __syncwarp();
}

}  // namespace strata::kernels
#endif
