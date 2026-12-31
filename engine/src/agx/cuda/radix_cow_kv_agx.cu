// src/agx/cuda/radix_cow_kv_agx.cu - Zero-Reg-Spill Batched GPU Copy-on-Write, Scattered Page Clone,
// and Fragmented Gather/Scatter Kernels for the Radix-COW Paged KV Pool.
//
// Self-contained -rdc=false CUDA sidecar TU compiled into strata_kernels by agx_extensions.cmake.
// Design guarantees:
//   - 0 register spills (STACK=0, LOCAL=0) on sm_86 (Ampere) and sm_89 (Ada).
//   - 1D flattened / grid-stride work scheduling (zero 2D dead-CTA waste).
//   - 128-bit vectorized uint4 x4 ILP streaming loads/stores with exact byte-tail & unaligned fallback.
//   - All descriptors passed via __grid_constant__ (<= 2048 B) so constant-cache LDC instructions
//     avoid stack-frame spills completely.

#include "strata/agx/radix_cow_kv_pool.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace strata::agx {
namespace {

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_AGX_RADIX_GRID_CONSTANT const __grid_constant__
#else
#define STRATA_AGX_RADIX_GRID_CONSTANT const
#endif

constexpr uint32_t kSubpageCtaThreads = 128u;
constexpr uint32_t kPageCopyThreads = 256u;
constexpr uint32_t kPageCopyWarpsPerCta = kPageCopyThreads / 32u;

__device__ __forceinline__ void copy_range_cta(uint8_t* dst, const uint8_t* src, uint32_t nbytes) {
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(src);
    const uintptr_t d_addr = reinterpret_cast<uintptr_t>(dst);
    if (((s_addr | d_addr) & 15u) == 0u) {
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
        const uint32_t n4 = nbytes >> 4;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            d4[i] = s4[i];
        }
        const uint32_t tail = nbytes & 15u;
        if (tail != 0u && threadIdx.x < tail) {
            const uint32_t off = (n4 << 4) + threadIdx.x;
            dst[off] = src[off];
        }
        return;
    }
    for (uint32_t i = threadIdx.x; i < nbytes; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ void copy_range_warp(uint8_t* dst, const uint8_t* src, uint32_t nbytes, int lane) {
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(src);
    const uintptr_t d_addr = reinterpret_cast<uintptr_t>(dst);
    if (((s_addr | d_addr) & 15u) == 0u) {
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
        const uint32_t n4 = nbytes >> 4;
        uint32_t i = static_cast<uint32_t>(lane);
        for (; i + 96u < n4; i += 128u) {
            const uint4 v0 = s4[i];
            const uint4 v1 = s4[i + 32u];
            const uint4 v2 = s4[i + 64u];
            const uint4 v3 = s4[i + 96u];
            d4[i] = v0;
            d4[i + 32u] = v1;
            d4[i + 64u] = v2;
            d4[i + 96u] = v3;
        }
        for (; i < n4; i += 32u) {
            d4[i] = s4[i];
        }
        const uint32_t tail = nbytes & 15u;
        if (tail != 0u && static_cast<uint32_t>(lane) < tail) {
            const uint32_t off = (n4 << 4) + static_cast<uint32_t>(lane);
            dst[off] = src[off];
        }
        return;
    }
    for (uint32_t i = static_cast<uint32_t>(lane); i < nbytes; i += 32u) {
        dst[i] = src[i];
    }
}

/// 1. Single-launch batched D2D sub-page / full-page CoW copy across all layers, arrays, and idx_pooled.
/// 1D grid-stride over `(copy_idx, plane_idx)` work items eliminates per-page cudaMemcpy2DAsync loops.
__global__ void __launch_bounds__(kSubpageCtaThreads, 4)
radix_cow_copy_subpage_batch_agx_kernel(STRATA_AGX_RADIX_GRID_CONSTANT RadixCowSubpageBatchDesc desc) {
    const int32_t n_planes = desc.n_planes;
    const int32_t n_copies = desc.n_copies;
    if (n_planes <= 0 || n_copies <= 0) return;

    const int32_t total_items = n_copies * n_planes;
    for (int32_t item = static_cast<int32_t>(blockIdx.x); item < total_items;
         item += static_cast<int32_t>(gridDim.x)) {
        const int32_t copy_idx = item / n_planes;
        const int32_t plane_idx = item - copy_idx * n_planes;

        uint8_t* const base = static_cast<uint8_t*>(desc.plane_base[plane_idx]);
        const uint32_t pb = desc.plane_page_bytes[plane_idx];
        const int32_t src_p = desc.src_phys[copy_idx];
        const int32_t dst_p = desc.dst_phys[copy_idx];
        if (base == nullptr || pb == 0u || src_p < 0 || dst_p < 0 || src_p == dst_p) continue;

        const uint8_t is_idx = desc.plane_is_idx[plane_idx];
        if (is_idx != 0u) {
            if (desc.copy_idx[copy_idx] == 0u) continue;
            uint8_t* const dst_page = base + static_cast<size_t>(dst_p) * static_cast<size_t>(pb);
            const uint8_t* const src_page = base + static_cast<size_t>(src_p) * static_cast<size_t>(pb);
            copy_range_cta(dst_page, src_page, pb);
            continue;
        }

        const uint32_t keep = static_cast<uint32_t>(desc.copy_tokens[copy_idx]);
        if (keep == 0u) continue;

        uint8_t* const dst_page = base + static_cast<size_t>(dst_p) * static_cast<size_t>(pb);
        const uint8_t* const src_page = base + static_cast<size_t>(src_p) * static_cast<size_t>(pb);
        const uint32_t cell_b = desc.plane_cell_bytes[plane_idx];
        if (keep >= static_cast<uint32_t>(desc.page_size) || cell_b == 0u) {
            copy_range_cta(dst_page, src_page, pb);
        } else {
            const uint32_t h_stride = desc.plane_head_stride[plane_idx];
            const uint32_t width_b = keep * cell_b;
            for (int32_t h = 0; h < desc.n_heads; ++h) {
                copy_range_cta(dst_page + static_cast<size_t>(h) * static_cast<size_t>(h_stride),
                               src_page + static_cast<size_t>(h) * static_cast<size_t>(h_stride),
                               width_b);
            }
        }
    }
}

/// 2. Single-launch 128-bit uint4 scattered-to-scattered page clone across all layers, arrays, and idx_pooled.
/// 1D warp-level grid-stride loop eliminates per-run cudaMemcpyAsync fragmentation completely.
__global__ void __launch_bounds__(kPageCopyThreads, 4)
radix_kv_clone_pages_agx_kernel(STRATA_AGX_RADIX_GRID_CONSTANT RadixKvPlaneTable planes,
                                const int32_t* __restrict__ d_src_pages,
                                const int32_t* __restrict__ d_dst_pages,
                                int32_t n_pages) {
    const int32_t n_planes = planes.n_planes;
    if (n_planes <= 0 || n_pages <= 0) return;

    const int64_t total_tasks = static_cast<int64_t>(n_planes) * static_cast<int64_t>(n_pages);
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                             static_cast<int64_t>(threadIdx.x)) >> 5;
    const int64_t num_warps = (static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x)) >> 5;
    const int lane = static_cast<int>(threadIdx.x & 31u);

    for (int64_t task = warp_id; task < total_tasks; task += num_warps) {
        const int32_t plane_idx = static_cast<int32_t>(task / static_cast<int64_t>(n_pages));
        const int32_t page_idx = static_cast<int32_t>(task - static_cast<int64_t>(plane_idx) * static_cast<int64_t>(n_pages));

        const int32_t src_p = d_src_pages[page_idx];
        const int32_t dst_p = d_dst_pages[page_idx];
        if (src_p < 0 || dst_p < 0 || src_p == dst_p) continue;

        uint8_t* const base = static_cast<uint8_t*>(planes.pool_base[plane_idx]);
        const uint32_t pb = planes.page_bytes[plane_idx];
        if (base == nullptr || pb == 0u) continue;

        copy_range_warp(base + static_cast<size_t>(dst_p) * static_cast<size_t>(pb),
                        base + static_cast<size_t>(src_p) * static_cast<size_t>(pb),
                        pb, lane);
    }
}

/// 3. Single-launch 128-bit uint4 GPU gather (UNPACK=false: scattered phys -> contiguous buffer)
/// and scatter (UNPACK=true: contiguous buffer -> scattered phys) for fragmented bulk save/restore.
template <bool UNPACK>
__global__ void __launch_bounds__(kPageCopyThreads, 4)
radix_kv_pack_unpack_agx_kernel(STRATA_AGX_RADIX_GRID_CONSTANT RadixKvPlaneTable planes,
                                const int32_t* __restrict__ d_page_table,
                                int32_t n_pages) {
    const int32_t n_planes = planes.n_planes;
    if (n_planes <= 0 || n_pages <= 0) return;

    const int64_t total_tasks = static_cast<int64_t>(n_planes) * static_cast<int64_t>(n_pages);
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                             static_cast<int64_t>(threadIdx.x)) >> 5;
    const int64_t num_warps = (static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x)) >> 5;
    const int lane = static_cast<int>(threadIdx.x & 31u);

    for (int64_t task = warp_id; task < total_tasks; task += num_warps) {
        const int32_t plane_idx = static_cast<int32_t>(task / static_cast<int64_t>(n_pages));
        const int32_t page_idx = static_cast<int32_t>(task - static_cast<int64_t>(plane_idx) * static_cast<int64_t>(n_pages));

        const int32_t phys = d_page_table[page_idx];
        if (phys < 0) continue;

        uint8_t* const pool_base = static_cast<uint8_t*>(planes.pool_base[plane_idx]);
        uint8_t* const flat_base = static_cast<uint8_t*>(planes.flat_base[plane_idx]);
        const uint32_t pb = planes.page_bytes[plane_idx];
        if (pool_base == nullptr || flat_base == nullptr || pb == 0u) continue;

        uint8_t* const pool_ptr = pool_base + static_cast<size_t>(phys) * static_cast<size_t>(pb);
        uint8_t* const flat_ptr = flat_base + static_cast<size_t>(page_idx) * static_cast<size_t>(pb);
        if constexpr (!UNPACK) {
            copy_range_warp(flat_ptr, pool_ptr, pb, lane);
        } else {
            copy_range_warp(pool_ptr, flat_ptr, pb, lane);
        }
    }
}

}  // namespace

namespace cuda {

bool radix_cow_copy_subpage_batch_cuda(const RadixCowSubpageBatchDesc& desc, void* stream) noexcept {
    if (desc.n_planes <= 0 || desc.n_copies <= 0) return true;
    if (desc.n_planes > kRadixCowMaxPlanes || desc.n_copies > kRadixCowMaxSubpageCopies) return false;
    const int64_t total_items = static_cast<int64_t>(desc.n_planes) * static_cast<int64_t>(desc.n_copies);
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(total_items, 1024));
    radix_cow_copy_subpage_batch_agx_kernel<<<blocks, kSubpageCtaThreads, 0, static_cast<cudaStream_t>(stream)>>>(desc);
    return cudaGetLastError() == cudaSuccess;
}

bool radix_kv_clone_pages_cuda(const RadixKvPlaneTable& planes,
                               const int32_t* d_src_pages,
                               const int32_t* d_dst_pages,
                               int32_t n_pages,
                               void* stream) noexcept {
    if (planes.n_planes <= 0 || n_pages <= 0) return true;
    if (planes.n_planes > kRadixCowMaxPlanes || d_src_pages == nullptr || d_dst_pages == nullptr) return false;
    const int64_t total_tasks = static_cast<int64_t>(planes.n_planes) * static_cast<int64_t>(n_pages);
    const int64_t needed_ctas = (total_tasks + static_cast<int64_t>(kPageCopyWarpsPerCta) - 1) /
                                static_cast<int64_t>(kPageCopyWarpsPerCta);
    const uint32_t blocks = static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>(needed_ctas, 2048)));
    radix_kv_clone_pages_agx_kernel<<<blocks, kPageCopyThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        planes, d_src_pages, d_dst_pages, n_pages);
    return cudaGetLastError() == cudaSuccess;
}

bool radix_kv_pack_unpack_cuda(const RadixKvPlaneTable& planes,
                               const int32_t* d_page_table,
                               int32_t n_pages,
                               bool unpack,
                               void* stream) noexcept {
    if (planes.n_planes <= 0 || n_pages <= 0) return true;
    if (planes.n_planes > kRadixCowMaxPlanes || d_page_table == nullptr) return false;
    const int64_t total_tasks = static_cast<int64_t>(planes.n_planes) * static_cast<int64_t>(n_pages);
    const int64_t needed_ctas = (total_tasks + static_cast<int64_t>(kPageCopyWarpsPerCta) - 1) /
                                static_cast<int64_t>(kPageCopyWarpsPerCta);
    const uint32_t blocks = static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>(needed_ctas, 2048)));
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (!unpack) {
        radix_kv_pack_unpack_agx_kernel<false><<<blocks, kPageCopyThreads, 0, cs>>>(planes, d_page_table, n_pages);
    } else {
        radix_kv_pack_unpack_agx_kernel<true><<<blocks, kPageCopyThreads, 0, cs>>>(planes, d_page_table, n_pages);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool radix_cow_stream_is_capturing(void* stream) noexcept {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed
    }
    return st != cudaStreamCaptureStatusNone;
}

}  // namespace cuda

}  // namespace strata::agx
