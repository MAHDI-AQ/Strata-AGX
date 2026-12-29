// src/agx/cuda/vulcan_vision_tex_dma_agx.cu - 1-thread system-scope semaphore release kernel
// for dedicated Hardware DMA Copy Engine (CE) bulk P2P/D2D routing (`STRATA_VULCAN_DMA_CE=1`).
//
// Self-contained -rdc=false CUDA sidecar TU auto-globbed into `strata_kernels`.
// Guarantees:
//   - 0 register spills (STACK=0, LOCAL=0, REG <= 8) on sm_86 and sm_89.
//   - Replaces 128-CTA SM copy+publish kernels with `cudaMemcpyPeerAsync` / `cudaMemcpyAsync`
//     on a dedicated non-blocking DMA Copy Engine stream followed by this 1-thread release signal.

#include "strata/agx/vulcan_vision_tex_dma_ce.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::agx {
namespace {

__global__ void __launch_bounds__(32, 1)
vulcan_dma_ce_signal_sem_agx_kernel(uint32_t* __restrict__ d_sem, uint32_t gen) {
    if (blockIdx.x == 0u && threadIdx.x == 0u && d_sem != nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(d_sem), "r"(gen) : "memory");
#else
        __threadfence_system();
        *d_sem = gen;
#endif
    }
}

}  // namespace

namespace cuda {

bool vulcan_dma_ce_signal_sem_agx(uint32_t* d_sem, uint32_t gen, void* stream) noexcept {
    if (d_sem == nullptr) return true;
    vulcan_dma_ce_signal_sem_agx_kernel<<<1u, 1u, 0u, static_cast<cudaStream_t>(stream)>>>(d_sem, gen);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace cuda

}  // namespace strata::agx
