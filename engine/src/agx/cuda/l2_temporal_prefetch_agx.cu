// src/agx/cuda/l2_temporal_prefetch_agx.cu - Zero-Lock Temporal L2 Prefetch Kernel.
//
// Issues pure asynchronous hardware `prefetch.global.L2` hints (128 B cache-line stride on
// sm_86/sm_89, `cp.async.bulk.prefetch.L2.global` on sm_90+) over Layer L+1 dense/HC/router/shared
// weights on an idle side stream. Uses 0 B SMEM, 0 MiB pinned L2, 0 B ptxas reg-spills on sm_86/sm_89, and
// performs zero memory writes -> mathematically KL == 0.0 bit-identical.

#include "strata/agx/l2_temporal_prefetch_agx.hpp"

#include <cuda_runtime.h>
#include <algorithm>

namespace strata::agx::cuda {
namespace {

constexpr unsigned kL2TemporalChunkBytes = 16384u;

__global__ void __launch_bounds__(128, 4)
k_prefetch_l2_ranges_agx(const L2TemporalPrefetchSpanSet s, unsigned total_chunks) {
#if !defined(__HIPCC__)
    const unsigned stride = gridDim.x * blockDim.x;
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < total_chunks; c += stride) {
        int r = 0;
        while (r + 1 < s.n && s.first_chunk[r + 1] <= c) ++r;
        const unsigned long long off =
            static_cast<unsigned long long>(c - s.first_chunk[r]) * kL2TemporalChunkBytes;
        const unsigned long long rem = s.bytes[r] - off;
        const unsigned long long len = (rem < kL2TemporalChunkBytes) ? rem : kL2TemporalChunkBytes;
        const unsigned long long a = s.ptr[r] + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"(static_cast<unsigned>(len)) : "memory");
#else
        for (unsigned long long o = 0ull; o < len; o += 128ull) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(a + o));
        }
#endif
    }
#else
    (void) s;
    (void) total_chunks;
#endif
}

}  // namespace

void launch_l2_temporal_prefetch_agx(const L2TemporalPrefetchSpanSet& spans, int blocks, void* stream) noexcept {
    if (spans.n <= 0 || spans.n > L2TemporalPrefetchSpanSet::kMaxSpans || stream == nullptr) return;
    L2TemporalPrefetchSpanSet s = spans;
    unsigned total = 0u;
    for (int i = 0; i < s.n; ++i) {
        s.first_chunk[i] = total;
        total += static_cast<unsigned>((s.bytes[i] + kL2TemporalChunkBytes - 1ull) / kL2TemporalChunkBytes);
    }
    s.first_chunk[s.n] = total;
    if (total == 0u) return;
    const unsigned grid = static_cast<unsigned>(std::max(1, std::min(blocks, 16)));
    k_prefetch_l2_ranges_agx<<<grid, 128u, 0u, static_cast<cudaStream_t>(stream)>>>(s, total);
}

}  // namespace strata::agx::cuda
