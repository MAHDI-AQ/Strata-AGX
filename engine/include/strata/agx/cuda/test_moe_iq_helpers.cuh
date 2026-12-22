// include/strata/agx/cuda/test_moe_iq_helpers.cuh - Test-only __global__ helper kernels kept under
// engine/include/strata/agx/cuda/ so engine/tests/ carries 0 __global__ kernels outside agx/.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strata::agx::test_helpers {

__device__ __forceinline__ uint32_t ref_unpack_ksigns_dev(uint32_t x) {
    const uint32_t v = x & 0x7Fu;
    return v | ((__popc(v) & 1u) << 7);
}

__device__ __forceinline__ int ref_neg4_dev(uint32_t g, uint32_t nib) {
    const uint32_t s = ((nib & 0x01u) ? 0x000000FFu : 0u) |
                       ((nib & 0x02u) ? 0x0000FF00u : 0u) |
                       ((nib & 0x04u) ? 0x00FF0000u : 0u) |
                       ((nib & 0x08u) ? 0xFF000000u : 0u);
    return __vsub4((int) (g ^ s), (int) s);
}

__device__ __forceinline__ int swar_neg4_dev(uint32_t g, uint32_t nib) {
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (int) ((g ^ m) + b);
}

static __global__ void test_iq3_swar_exhaustive_kernel(unsigned* err_cnt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 255 * 16) {
        const uint32_t bval = (uint32_t) (1 + (idx / 16));
        const uint32_t nib = (uint32_t) (idx & 15);
        const uint32_t b0 = bval;
        const uint32_t b1 = ((bval * 3u) % 255u) + 1u;
        const uint32_t b2 = ((bval * 7u) % 255u) + 1u;
        const uint32_t b3 = ((bval * 13u) % 255u) + 1u;
        const uint32_t g = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (ref_neg4_dev(g, nib) != swar_neg4_dev(g, nib)) atomicAdd(err_cnt, 1u);
    }
    if (idx < 128 * 16) {
        const uint32_t v = (uint32_t) (idx / 16);
        const uint32_t s = ref_unpack_ksigns_dev(v);
        const uint32_t base = (uint32_t) (4 + (idx & 15) * 15);
        const uint32_t g = base | (((base + 1) & 0xFFu | 1u) << 8) |
                           (((base + 3) & 0xFFu | 1u) << 16) | (((base + 7) & 0xFFu | 1u) << 24);
        if (ref_neg4_dev(g, s & 0xFu) != swar_neg4_dev(g, s & 0xFu)) atomicAdd(err_cnt, 1u);
        if (ref_neg4_dev(g, s >> 4) != swar_neg4_dev(g, s >> 4)) atomicAdd(err_cnt, 1u);
    }
}

static __global__ void l2_flush_kernel(uint4* buf, std::size_t n_vec, uint32_t seed) {
    const std::size_t idx = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t stride = (std::size_t) gridDim.x * blockDim.x;
    for (std::size_t i = idx; i < n_vec; i += stride) {
        uint4 v = buf[i];
        v.x ^= seed;
        buf[i] = v;
    }
}

}  // namespace strata::agx::test_helpers
