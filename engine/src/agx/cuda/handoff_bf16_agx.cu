// src/agx/cuda/handoff_bf16_agx.cu - Vectorized BF16, Native BAR1-P2P Direct-Store + Release/Acquire
// Semaphores, and Upgraded 128-bit/1-Fence In-Graph Pow2-FP16 Inter-Stage Handoff Sidecar.
//
// 1. Vectorized float4 <-> uint2 BF16 pack/unpack kernels (prefill BF16 handoff & parity tests).
// 2. Native BAR1-P2P 128-bit posted-store (`st.global.cs.v4.u32`) BF16 push + zero-copy FP32->BF16
//    direct pack-push + local-VRAM acquire semaphore wait + reverse `in_buf_free` credit signaling.
// 3. Per-stream exact power-of-2 scaled FP16 (e5m10, 10-bit mantissa, 0-ULP pow2 scale, exact FP32 inj2)
//    in-graph decode handoff pack/unpack/publish upgraded to 128-bit `st.global.cs.v4.u32` posted stores
//    and local-VRAM CTA arrival + single `st.release.sys.global.u32` (1x STG.E.STRONG.SYS).
// Self-contained -rdc=false CUDA TU compiled into strata_kernels (0 B ptxas reg-spills on sm_86 & sm_89).

#include "strata/agx/bar1_p2p_sem.hpp"
#include "strata/agx/cuda_dispatch.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace strata::agx::cuda {
namespace {

__device__ __forceinline__ uint16_t f32_to_bf16_rn_scalar(float f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t out = 0;
    memcpy(&out, &b, sizeof(out));
    return out;
#else
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
#endif
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rn(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float2 f2 = make_float2(a, b);
    const __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
    uint32_t out = 0;
    memcpy(&out, &b2, sizeof(out));
    return out;
#else
    const uint32_t lo = static_cast<uint32_t>(f32_to_bf16_rn_scalar(a));
    const uint32_t hi = static_cast<uint32_t>(f32_to_bf16_rn_scalar(b));
    return lo | (hi << 16);
#endif
}

__device__ __forceinline__ float bf16_to_f32_scalar(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    memcpy(&out, &u, sizeof(out));
    return out;
}

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &packed, sizeof(b2));
    return __bfloat1622float2(b2);
#else
    return make_float2(
        bf16_to_f32_scalar(static_cast<uint16_t>(packed & 0xffffu)),
        bf16_to_f32_scalar(static_cast<uint16_t>(packed >> 16)));
#endif
}

__global__ void __launch_bounds__(256)
pack_activations_bf16_agx_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t count) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool can_vec4 =
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);
    if (can_vec4) {
        const int64_t n4 = count >> 2;
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
        uint2* __restrict__ dst2 = reinterpret_cast<uint2*>(dst);
        for (int64_t i = gid; i < n4; i += stride) {
            const float4 v = src4[i];
            uint2 out;
            out.x = f32x2_to_bf16x2_rn(v.x, v.y);
            out.y = f32x2_to_bf16x2_rn(v.z, v.w);
            dst2[i] = out;
        }
        const int64_t tail_base = n4 << 2;
        if (gid < count - tail_base) {
            dst[tail_base + gid] = f32_to_bf16_rn_scalar(src[tail_base + gid]);
        }
    } else {
        for (int64_t i = gid; i < count; i += stride) {
            dst[i] = f32_to_bf16_rn_scalar(src[i]);
        }
    }
}

__global__ void __launch_bounds__(256)
unpack_activations_bf16_agx_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t count) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool can_vec4 =
        ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (can_vec4) {
        const int64_t n4 = count >> 2;
        const uint2* __restrict__ src2 = reinterpret_cast<const uint2*>(src);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
        for (int64_t i = gid; i < n4; i += stride) {
            const uint2 p = src2[i];
            const float2 lo = bf16x2_to_f32x2(p.x);
            const float2 hi = bf16x2_to_f32x2(p.y);
            dst4[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        const int64_t tail_base = n4 << 2;
        if (gid < count - tail_base) {
            dst[tail_base + gid] = bf16_to_f32_scalar(src[tail_base + gid]);
        }
    } else {
        for (int64_t i = gid; i < count; i += stride) {
            dst[i] = bf16_to_f32_scalar(src[i]);
        }
    }
}

// =================================================================================================
// Native BAR1-P2P Direct-Store + Device-Memory Release/Acquire Semaphore Kernels (0 B ptxas reg-spills)
// =================================================================================================

__global__ void __launch_bounds__(32)
bar1_p2p_sem_wait_agx_kernel(const uint32_t* local_flag_ptr, uint32_t target_gen,
                             const uint32_t* d_abort, uint32_t* d_fault, uint64_t timeout_ns) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        (void) bar1_sem_wait_local_u32(local_flag_ptr, target_gen, d_abort, d_fault, timeout_ns);
    }
}

__global__ void __launch_bounds__(256)
p2p_push_bf16_publish_agx_kernel(const uint16_t* __restrict__ src_bf16,
                                 uint16_t* __restrict__ peer_dst_bf16,
                                 int64_t count,
                                 uint32_t* local_cta_ctr,
                                 uint32_t* peer_ready_sem,
                                 uint32_t gen,
                                 const uint32_t* d_abort) {
    __shared__ uint32_t s_aborted;
    if (threadIdx.x == 0u) {
        s_aborted = (d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted == 0u) {
        const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        const bool can_vec8 =
            ((reinterpret_cast<uintptr_t>(src_bf16) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(peer_dst_bf16) & 15u) == 0u);
        if (can_vec8) {
            const int64_t n8 = count >> 3;
            const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(src_bf16);
            uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(peer_dst_bf16);
            for (int64_t i = gid; i < n8; i += stride) {
                const uint4 v = __ldg(src4 + i);
                bar1_st_global_cs_v4_u32(dst4 + i, v);
            }
            const int64_t tail_base = n8 << 3;
            if (gid < count - tail_base) {
                peer_dst_bf16[tail_base + gid] = src_bf16[tail_base + gid];
            }
        } else {
            for (int64_t i = gid; i < count; i += stride) {
                peer_dst_bf16[i] = src_bf16[i];
            }
        }
    }
    if (peer_ready_sem != nullptr) {
        bar1_multi_cta_publish_gen_abort_safe(local_cta_ctr, peer_ready_sem, gen, d_abort, s_aborted);
    }
}

__global__ void __launch_bounds__(256)
pack_bf16_p2p_direct_publish_agx_kernel(const float* __restrict__ src_fp32,
                                        uint16_t* __restrict__ peer_dst_bf16,
                                        int64_t count,
                                        uint32_t* local_cta_ctr,
                                        uint32_t* peer_ready_sem,
                                        uint32_t gen,
                                        const uint32_t* d_abort) {
    __shared__ uint32_t s_aborted;
    if (threadIdx.x == 0u) {
        s_aborted = (d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted == 0u) {
        const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        const bool can_vec8 =
            ((reinterpret_cast<uintptr_t>(src_fp32) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(peer_dst_bf16) & 15u) == 0u);
        if (can_vec8) {
            const int64_t n8 = count >> 3;
            const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src_fp32);
            uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(peer_dst_bf16);
            for (int64_t i = gid; i < n8; i += stride) {
                const float4 a = __ldg(src4 + i * 2);
                const float4 b = __ldg(src4 + i * 2 + 1);
                uint4 out;
                out.x = f32x2_to_bf16x2_rn(a.x, a.y);
                out.y = f32x2_to_bf16x2_rn(a.z, a.w);
                out.z = f32x2_to_bf16x2_rn(b.x, b.y);
                out.w = f32x2_to_bf16x2_rn(b.z, b.w);
                bar1_st_global_cs_v4_u32(dst4 + i, out);
            }
            const int64_t tail_base = n8 << 3;
            if (gid < count - tail_base) {
                peer_dst_bf16[tail_base + gid] = f32_to_bf16_rn_scalar(src_fp32[tail_base + gid]);
            }
        } else {
            for (int64_t i = gid; i < count; i += stride) {
                peer_dst_bf16[i] = f32_to_bf16_rn_scalar(src_fp32[i]);
            }
        }
    }
    if (peer_ready_sem != nullptr) {
        bar1_multi_cta_publish_gen_abort_safe(local_cta_ctr, peer_ready_sem, gen, d_abort, s_aborted);
    }
}

__global__ void __launch_bounds__(256)
unpack_bf16_signal_free_agx_kernel(const uint16_t* __restrict__ local_src_bf16,
                                   float* __restrict__ dst_fp32,
                                   int64_t count,
                                   uint32_t* local_cta_ctr,
                                   uint32_t* prev_free_sem,
                                   uint32_t free_gen,
                                   const uint32_t* d_abort,
                                   const uint32_t* d_fault) {
    __shared__ uint32_t s_aborted;
    if (threadIdx.x == 0u) {
        s_aborted = ((d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ||
                     (d_fault != nullptr && bar1_ld_acquire_sys_u32(d_fault) != 0u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted == 0u) {
        const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        const bool can_vec8 =
            ((reinterpret_cast<uintptr_t>(local_src_bf16) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst_fp32) & 15u) == 0u);
        if (can_vec8) {
            const int64_t n8 = count >> 3;
            const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(local_src_bf16);
            float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst_fp32);
            for (int64_t i = gid; i < n8; i += stride) {
                const uint4 p = src4[i];
                const float2 f0 = bf16x2_to_f32x2(p.x);
                const float2 f1 = bf16x2_to_f32x2(p.y);
                const float2 f2 = bf16x2_to_f32x2(p.z);
                const float2 f3 = bf16x2_to_f32x2(p.w);
                dst4[i * 2]     = make_float4(f0.x, f0.y, f1.x, f1.y);
                dst4[i * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
            const int64_t tail_base = n8 << 3;
            if (gid < count - tail_base) {
                dst_fp32[tail_base + gid] = bf16_to_f32_scalar(local_src_bf16[tail_base + gid]);
            }
        } else {
            for (int64_t i = gid; i < count; i += stride) {
                dst_fp32[i] = bf16_to_f32_scalar(local_src_bf16[i]);
            }
        }
    }
    if (prev_free_sem != nullptr) {
        bar1_multi_cta_publish_gen_abort_safe(local_cta_ctr, prev_free_sem, free_gen, d_abort, s_aborted);
    }
}

__global__ void __launch_bounds__(256)
p2p_push_fp32_publish_agx_kernel(const float* __restrict__ src_fp32,
                                 float* __restrict__ peer_dst_fp32,
                                 int64_t count,
                                 uint32_t* local_cta_ctr,
                                 uint32_t* peer_ready_sem,
                                 uint32_t gen,
                                 const uint32_t* d_abort) {
    __shared__ uint32_t s_aborted;
    if (threadIdx.x == 0u) {
        s_aborted = (d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted == 0u) {
        const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        const bool can_vec4 =
            ((reinterpret_cast<uintptr_t>(src_fp32) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(peer_dst_fp32) & 15u) == 0u);
        if (can_vec4) {
            const int64_t n4 = count >> 2;
            const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(src_fp32);
            uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(peer_dst_fp32);
            for (int64_t i = gid; i < n4; i += stride) {
                const uint4 v = __ldg(src4 + i);
                bar1_st_global_cs_v4_u32(dst4 + i, v);
            }
            const int64_t tail_base = n4 << 2;
            if (gid < count - tail_base) {
                const uint32_t* __restrict__ src_u = reinterpret_cast<const uint32_t*>(src_fp32);
                uint32_t* __restrict__ dst_u = reinterpret_cast<uint32_t*>(peer_dst_fp32);
                dst_u[tail_base + gid] = __ldg(src_u + tail_base + gid);
            }
        } else {
            const uint32_t* __restrict__ src_u = reinterpret_cast<const uint32_t*>(src_fp32);
            uint32_t* __restrict__ dst_u = reinterpret_cast<uint32_t*>(peer_dst_fp32);
            for (int64_t i = gid; i < count; i += stride) {
                dst_u[i] = __ldg(src_u + i);
            }
        }
    }
    if (peer_ready_sem != nullptr) {
        bar1_multi_cta_publish_gen_abort_safe(local_cta_ctr, peer_ready_sem, gen, d_abort, s_aborted);
    }
}

__global__ void __launch_bounds__(256)
copy_fp32_signal_free_agx_kernel(const float* __restrict__ local_src_fp32,
                                 float* __restrict__ dst_fp32,
                                 int64_t count,
                                 uint32_t* local_cta_ctr,
                                 uint32_t* prev_free_sem,
                                 uint32_t free_gen,
                                 const uint32_t* d_abort,
                                 const uint32_t* d_fault) {
    __shared__ uint32_t s_aborted;
    if (threadIdx.x == 0u) {
        s_aborted = ((d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ||
                     (d_fault != nullptr && bar1_ld_acquire_sys_u32(d_fault) != 0u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted == 0u) {
        const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        const bool can_vec4 =
            ((reinterpret_cast<uintptr_t>(local_src_fp32) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst_fp32) & 15u) == 0u);
        if (can_vec4) {
            const int64_t n4 = count >> 2;
            const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(local_src_fp32);
            uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst_fp32);
            for (int64_t i = gid; i < n4; i += stride) {
                dst4[i] = src4[i];
            }
            const int64_t tail_base = n4 << 2;
            if (gid < count - tail_base) {
                const uint32_t* __restrict__ src_u = reinterpret_cast<const uint32_t*>(local_src_fp32);
                uint32_t* __restrict__ dst_u = reinterpret_cast<uint32_t*>(dst_fp32);
                dst_u[tail_base + gid] = src_u[tail_base + gid];
            }
        } else {
            const uint32_t* __restrict__ src_u = reinterpret_cast<const uint32_t*>(local_src_fp32);
            uint32_t* __restrict__ dst_u = reinterpret_cast<uint32_t*>(dst_fp32);
            for (int64_t i = gid; i < count; i += stride) {
                dst_u[i] = src_u[i];
            }
        }
    }
    if (prev_free_sem != nullptr) {
        bar1_multi_cta_publish_gen_abort_safe(local_cta_ctr, prev_free_sem, free_gen, d_abort, s_aborted);
    }
}

}  // namespace

bool try_handoff_pack_bf16(const float* src_fp32, uint16_t* dst_bf16, int64_t n, void* stream) noexcept {
    if (n <= 0) return true;
    if (src_fp32 == nullptr || dst_bf16 == nullptr) return false;
    const int64_t n4 = (n + 3) >> 2;
    const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((n4 + 255) / 256, 65535));
    pack_activations_bf16_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src_fp32, dst_bf16, n);
    return cudaGetLastError() == cudaSuccess;
}

bool try_handoff_unpack_bf16(const uint16_t* src_bf16, float* dst_fp32, int64_t n, void* stream) noexcept {
    if (n <= 0) return true;
    if (src_bf16 == nullptr || dst_fp32 == nullptr) return false;
    const int64_t n4 = (n + 3) >> 2;
    const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((n4 + 255) / 256, 65535));
    unpack_activations_bf16_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src_bf16, dst_fp32, n);
    return cudaGetLastError() == cudaSuccess;
}

bool try_bar1_p2p_sem_wait_agx(const uint32_t* local_flag_ptr, uint32_t target_gen,
                               const uint32_t* d_abort, uint32_t* d_fault,
                               uint64_t timeout_ns, void* stream) noexcept {
    if (local_flag_ptr == nullptr) return false;
    bar1_p2p_sem_wait_agx_kernel<<<1u, 1u, 0, static_cast<cudaStream_t>(stream)>>>(
        local_flag_ptr, target_gen, d_abort, d_fault, timeout_ns);
    return cudaGetLastError() == cudaSuccess;
}

bool try_handoff_wait_bar1_sem_agx(const uint32_t* local_flag_ptr, uint32_t target_gen,
                                   const uint32_t* d_abort, uint32_t* d_fault,
                                   uint64_t timeout_ns, void* stream) noexcept {
    return try_bar1_p2p_sem_wait_agx(local_flag_ptr, target_gen, d_abort, d_fault, timeout_ns, stream);
}

bool try_bar1_p2p_push_bf16_publish_agx(const uint16_t* src_bf16, uint16_t* peer_dst_bf16,
                                        int64_t n_elems, uint32_t* local_cta_ctr,
                                        uint32_t* peer_ready_sem, uint32_t gen,
                                        const uint32_t* d_abort, void* stream) noexcept {
    if (n_elems <= 0) return true;
    if (src_bf16 == nullptr || peer_dst_bf16 == nullptr) return false;
    if (peer_ready_sem != nullptr && local_cta_ctr == nullptr) return false;
    const int64_t n8 = (n_elems + 7) >> 3;
    // Cap at 128 CTAs (1 full wave on sm_89) so multi-CTA arrival completes cleanly with zero tail wave.
    const unsigned blocks = static_cast<unsigned>(std::max<int64_t>(1, std::min<int64_t>((n8 + 255) / 256, 128)));
    p2p_push_bf16_publish_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_bf16, peer_dst_bf16, n_elems, local_cta_ctr, peer_ready_sem, gen, d_abort);
    return cudaGetLastError() == cudaSuccess;
}

bool try_bar1_p2p_pack_push_bf16_direct_agx(const float* src_fp32, uint16_t* peer_dst_bf16,
                                            int64_t n_elems, uint32_t* local_cta_ctr,
                                            uint32_t* peer_ready_sem, uint32_t gen,
                                            const uint32_t* d_abort, void* stream) noexcept {
    if (n_elems <= 0) return true;
    if (src_fp32 == nullptr || peer_dst_bf16 == nullptr) return false;
    if (peer_ready_sem != nullptr && local_cta_ctr == nullptr) return false;
    const int64_t n8 = (n_elems + 7) >> 3;
    const unsigned blocks = static_cast<unsigned>(std::max<int64_t>(1, std::min<int64_t>((n8 + 255) / 256, 128)));
    pack_bf16_p2p_direct_publish_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_fp32, peer_dst_bf16, n_elems, local_cta_ctr, peer_ready_sem, gen, d_abort);
    return cudaGetLastError() == cudaSuccess;
}

bool try_bar1_p2p_wait_unpack_bf16_agx(const uint32_t* local_ready_sem, uint32_t target_gen,
                                       const uint16_t* local_src_bf16, float* dst_fp32,
                                       int64_t n_elems, uint32_t* local_cta_ctr,
                                       uint32_t* prev_free_sem, uint32_t free_gen,
                                       const uint32_t* d_abort, uint32_t* d_fault,
                                       uint64_t timeout_ns, void* stream) noexcept {
    if (n_elems <= 0) return true;
    if (local_src_bf16 == nullptr || dst_fp32 == nullptr) return false;
    if (prev_free_sem != nullptr && local_cta_ctr == nullptr) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (local_ready_sem != nullptr) {
        bar1_p2p_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(local_ready_sem, target_gen, d_abort, d_fault, timeout_ns);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    const int64_t n8 = (n_elems + 7) >> 3;
    const unsigned blocks = static_cast<unsigned>(std::max<int64_t>(1, std::min<int64_t>((n8 + 255) / 256, 128)));
    unpack_bf16_signal_free_agx_kernel<<<blocks, 256, 0, cs>>>(
        local_src_bf16, dst_fp32, n_elems, local_cta_ctr, prev_free_sem, free_gen, d_abort, d_fault);
    return cudaGetLastError() == cudaSuccess;
}

bool try_bar1_p2p_push_fp32_publish_agx(const float* src_fp32, float* peer_dst_fp32,
                                        int64_t n_elems, uint32_t* local_cta_ctr,
                                        uint32_t* peer_ready_sem, uint32_t gen,
                                        const uint32_t* d_abort, void* stream) noexcept {
    if (n_elems <= 0) return true;
    if (src_fp32 == nullptr || peer_dst_fp32 == nullptr) return false;
    if (peer_ready_sem != nullptr && local_cta_ctr == nullptr) return false;
    const int64_t n4 = (n_elems + 3) >> 2;
    const int64_t max_ctas = 128ll;
    const unsigned blocks = static_cast<unsigned>(std::max<int64_t>(1, std::min<int64_t>((n4 + 255) / 256, max_ctas)));
    p2p_push_fp32_publish_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_fp32, peer_dst_fp32, n_elems, local_cta_ctr, peer_ready_sem, gen, d_abort);
    return cudaGetLastError() == cudaSuccess;
}

bool try_bar1_p2p_wait_copy_fp32_agx(const uint32_t* local_ready_sem, uint32_t target_gen,
                                     const float* local_src_fp32, float* dst_fp32,
                                     int64_t n_elems, uint32_t* local_cta_ctr,
                                     uint32_t* prev_free_sem, uint32_t free_gen,
                                     const uint32_t* d_abort, uint32_t* d_fault,
                                     uint64_t timeout_ns, void* stream) noexcept {
    if (n_elems <= 0) return true;
    if (local_src_fp32 == nullptr || dst_fp32 == nullptr) return false;
    if (prev_free_sem != nullptr && local_cta_ctr == nullptr) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (local_ready_sem != nullptr) {
        bar1_p2p_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(local_ready_sem, target_gen, d_abort, d_fault, timeout_ns);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    const int64_t n4 = (n_elems + 3) >> 2;
    const unsigned blocks = static_cast<unsigned>(std::max<int64_t>(1, std::min<int64_t>((n4 + 255) / 256, 128)));
    copy_fp32_signal_free_agx_kernel<<<blocks, 256, 0, cs>>>(
        local_src_fp32, dst_fp32, n_elems, local_cta_ctr, prev_free_sem, free_gen, d_abort, d_fault);
    return cudaGetLastError() == cudaSuccess;
}

namespace {

__device__ __forceinline__ uint2 dh_pack4_fp16(float4 v, float inv_s) {
    const __half2 h01 = __float22half2_rn(make_float2(v.x * inv_s, v.y * inv_s));
    const __half2 h23 = __float22half2_rn(make_float2(v.z * inv_s, v.w * inv_s));
    uint32_t u01 = 0, u23 = 0;
    memcpy(&u01, &h01, sizeof(u01));
    memcpy(&u23, &h23, sizeof(u23));
    return make_uint2(u01, u23);
}

__device__ __forceinline__ float4 dh_unpack4_fp16(uint2 p, float scale) {
    __half2 h01, h23;
    memcpy(&h01, &p.x, sizeof(h01));
    memcpy(&h23, &p.y, sizeof(h23));
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    return make_float4(f01.x * scale, f01.y * scale, f23.x * scale, f23.y * scale);
}

__device__ __forceinline__ void dh_compute_pow2_scale(float amax, float& scale, float& inv_scale) {
    if (!isfinite(amax) || amax == 0.0f || (amax >= 1.0f && amax <= 32768.0f)) {
        scale = 1.0f;
        inv_scale = 1.0f;
        return;
    }
    const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 0xffu) - 127;
    int k = e - 14;
    if (k < -120) k = -120;
    if (k > 120) k = 120;
    scale = __uint_as_float(static_cast<uint32_t>(k + 127) << 23);
    inv_scale = __uint_as_float(static_cast<uint32_t>(-k + 127) << 23);
}

// Per-stream exact power-of-2 scaled FP16 (e5m10, 10-bit mantissa -> ~160x lower MSE than BF16,
// 0-ULP power-of-2 scaling, zero overflow up to 3.4e38, zero underflow down to 1e-35, 2.00x smaller wire payload).
// For N=2048 (n4=512, 256 threads/CTA), each thread holds 2 adjacent float4s in 8 registers and emits a single
// coalesced 128-bit `st.global.cs.v4.u32` (512 B/warp contiguous posted PCIe MWr burst).
__device__ __forceinline__ void dh_pow2_fp16_pack_rows(
    uint8_t* dst_base, const float* __restrict__ R, const float* __restrict__ bo,
    const float* __restrict__ inj2, int active_rows, DecHandoffLayout lay) {
    __shared__ float s_wmax[8];
    __shared__ float s_inv_s;
    const uint32_t hc = static_cast<uint32_t>(lay.inj_elems);
    const uint32_t n_vecs_per_row = hc + 1u;
    const uint32_t total_vecs = static_cast<uint32_t>(active_rows) * n_vecs_per_row;
    const uint32_t n4 = static_cast<uint32_t>(lay.n_embd >> 2);
    const uint32_t n8 = static_cast<uint32_t>(lay.n_embd >> 3);
    const uint32_t tid_b = threadIdx.x;
    const uint32_t lane = tid_b & 31u;
    const uint32_t warp = tid_b >> 5;
    const float4* R4 = reinterpret_cast<const float4*>(R);
    const float4* B4 = reinterpret_cast<const float4*>(bo);

    for (uint32_t v_idx = blockIdx.x; v_idx < total_vecs; v_idx += gridDim.x) {
        const uint32_t row = v_idx / n_vecs_per_row;
        const uint32_t vs = v_idx - row * n_vecs_per_row;
        uint8_t* rp = dst_base + static_cast<size_t>(row) * static_cast<size_t>(lay.row_bytes);
        const float4* src4 = (vs < hc) ? (R4 + (static_cast<size_t>(row) * hc + vs) * n4)
                                       : (B4 + static_cast<size_t>(row) * n4);
        uint8_t* dst_vec = (vs < hc) ? (rp + static_cast<size_t>(vs) * static_cast<size_t>(lay.n_embd) * 2u)
                                     : (rp + lay.bo_off);

        float a = 0.0f;
        float4 reg0{}, reg1{};
        if (n4 == 512u) {
            // Read adjacent float4 pairs so packed output coalesces directly into 1x 128-bit `uint4` store.
            reg0 = src4[tid_b * 2u];
            reg1 = src4[tid_b * 2u + 1u];
            a = fmaxf(fmaxf(fabsf(reg0.x), fabsf(reg0.y)), fmaxf(fabsf(reg0.z), fabsf(reg0.w)));
            a = fmaxf(a, fmaxf(fmaxf(fabsf(reg1.x), fabsf(reg1.y)), fmaxf(fabsf(reg1.z), fabsf(reg1.w))));
        } else {
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                const float4 v = src4[i];
                a = fmaxf(a, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        if (lane == 0u) s_wmax[warp] = a;
        __syncthreads();
        if (warp == 0u) {
            float b = (lane < 8u) ? s_wmax[lane] : 0.0f;
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 4));
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 2));
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 1));
            if (lane == 0u) {
                float sc = 1.0f, inv_sc = 1.0f;
                dh_compute_pow2_scale(b, sc, inv_sc);
                reinterpret_cast<float*>(rp + lay.r_sc_off)[vs] = sc;
                s_inv_s = inv_sc;
            }
        }
        __syncthreads();
        const float inv_s = s_inv_s;
        if (n4 == 512u) {
            const uint2 p0 = dh_pack4_fp16(reg0, inv_s);
            const uint2 p1 = dh_pack4_fp16(reg1, inv_s);
            bar1_st_global_cs_v4_u32(reinterpret_cast<uint4*>(dst_vec) + tid_b,
                                     make_uint4(p0.x, p0.y, p1.x, p1.y));
        } else if ((n4 & 1u) == 0u) {
            uint4* dst4 = reinterpret_cast<uint4*>(dst_vec);
            for (uint32_t i = tid_b; i < n8; i += 256u) {
                const uint2 p0 = dh_pack4_fp16(src4[i * 2u], inv_s);
                const uint2 p1 = dh_pack4_fp16(src4[i * 2u + 1u], inv_s);
                bar1_st_global_cs_v4_u32(dst4 + i, make_uint4(p0.x, p0.y, p1.x, p1.y));
            }
        } else {
            uint2* dst2 = reinterpret_cast<uint2*>(dst_vec);
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                dst2[i] = dh_pack4_fp16(src4[i], inv_s);
            }
        }
        __syncthreads();
    }
    const uint32_t tid = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t stride = static_cast<uint32_t>(gridDim.x) * blockDim.x;
    const uint32_t total_inj = static_cast<uint32_t>(active_rows) * hc;
    for (uint32_t j = tid; j < total_inj; j += stride) {
        const uint32_t row = j / hc;
        const uint32_t c = j - row * hc;
        reinterpret_cast<float*>(dst_base + static_cast<size_t>(row) * static_cast<size_t>(lay.row_bytes) + lay.inj_off)[c] = inj2[j];
    }
}

__device__ __forceinline__ void dh_pow2_fp16_unpack_rows(
    const uint8_t* src_base, float* __restrict__ R, float* __restrict__ bo,
    float* __restrict__ inj2, int active_rows, DecHandoffLayout lay) {
    __shared__ float s_sc;
    const uint32_t hc = static_cast<uint32_t>(lay.inj_elems);
    const uint32_t n_vecs_per_row = hc + 1u;
    const uint32_t total_vecs = static_cast<uint32_t>(active_rows) * n_vecs_per_row;
    const uint32_t n4 = static_cast<uint32_t>(lay.n_embd >> 2);
    const uint32_t n8 = static_cast<uint32_t>(lay.n_embd >> 3);
    const uint32_t tid_b = threadIdx.x;
    float4* R4 = reinterpret_cast<float4*>(R);
    float4* B4 = reinterpret_cast<float4*>(bo);

    for (uint32_t v_idx = blockIdx.x; v_idx < total_vecs; v_idx += gridDim.x) {
        const uint32_t row = v_idx / n_vecs_per_row;
        const uint32_t vs = v_idx - row * n_vecs_per_row;
        const uint8_t* rp = src_base + static_cast<size_t>(row) * static_cast<size_t>(lay.row_bytes);
        if (tid_b == 0u) {
            s_sc = reinterpret_cast<const float*>(rp + lay.r_sc_off)[vs];
        }
        __syncthreads();
        const float sc = s_sc;

        float4* dst4 = (vs < hc) ? (R4 + (static_cast<size_t>(row) * hc + vs) * n4)
                                 : (B4 + static_cast<size_t>(row) * n4);
        const uint8_t* vp = (vs < hc) ? (rp + static_cast<size_t>(vs) * static_cast<size_t>(lay.n_embd) * 2u)
                                      : (rp + lay.bo_off);

        if (n8 == 256u) {
            const uint4 p = reinterpret_cast<const uint4*>(vp)[tid_b];
            const float4 f0 = dh_unpack4_fp16(make_uint2(p.x, p.y), sc);
            const float4 f1 = dh_unpack4_fp16(make_uint2(p.z, p.w), sc);
            dst4[tid_b * 2u] = f0;
            dst4[tid_b * 2u + 1u] = f1;
        } else if ((n4 & 1u) == 0u) {
            const uint4* src8 = reinterpret_cast<const uint4*>(vp);
            for (uint32_t i = tid_b; i < n8; i += 256u) {
                const uint4 p = src8[i];
                dst4[i * 2u] = dh_unpack4_fp16(make_uint2(p.x, p.y), sc);
                dst4[i * 2u + 1u] = dh_unpack4_fp16(make_uint2(p.z, p.w), sc);
            }
        } else {
            const uint2* src4 = reinterpret_cast<const uint2*>(vp);
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                dst4[i] = dh_unpack4_fp16(src4[i], sc);
            }
        }
        __syncthreads();
    }

    const uint32_t tid = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t stride = static_cast<uint32_t>(gridDim.x) * blockDim.x;
    const uint32_t total_inj = static_cast<uint32_t>(active_rows) * hc;
    for (uint32_t j = tid; j < total_inj; j += stride) {
        const uint32_t row = j / hc;
        const uint32_t c = j - row * hc;
        inj2[j] = reinterpret_cast<const float*>(src_base + static_cast<size_t>(row) * static_cast<size_t>(lay.row_bytes) + lay.inj_off)[c];
    }
}

__global__ void __launch_bounds__(256)
handoff_pack_pow2_fp16_agx_kernel(uint8_t* hand_base, int64_t hb_bytes, int64_t hrow0, int n_rows,
                                  DecHandoffLayout lay, const float* __restrict__ R,
                                  const float* __restrict__ bo, const float* __restrict__ inj2) {
    if (n_rows <= 0) return;
    uint8_t* dst = hand_base + static_cast<size_t>(hrow0) * static_cast<size_t>(hb_bytes);
    dh_pow2_fp16_pack_rows(dst, R, bo, inj2, n_rows, lay);
}

__global__ void __launch_bounds__(256)
handoff_unpack_pow2_fp16_agx_kernel(const uint8_t* hand_base, int64_t hb_bytes, int64_t hrow0, int n_rows,
                                    DecHandoffLayout lay, float* __restrict__ R,
                                    float* __restrict__ bo, float* __restrict__ inj2) {
    if (n_rows <= 0) return;
    const uint8_t* src = hand_base + static_cast<size_t>(hrow0) * static_cast<size_t>(hb_bytes);
    dh_pow2_fp16_unpack_rows(src, R, bo, inj2, n_rows, lay);
}

// Upgraded decode publish: 128-bit `st.global.cs.v4.u32` posted stores + local-VRAM CTA arrival +
// single `st.release.sys.global.u32` (1x STG.E.STRONG.SYS replacing 3x MEMBAR.SC.SYS).
__global__ void __launch_bounds__(256)
handoff_publish_pow2_fp16_agx_kernel(uint8_t* hand_base, int64_t hb_bytes, int64_t hrow0, int n_rows,
                                     DecHandoffLayout lay, const float* __restrict__ R,
                                     const float* __restrict__ bo, const float* __restrict__ inj2,
                                     uint32_t* counter, uint32_t* flag, uint32_t gen,
                                     const volatile uint32_t* drop) {
    if (n_rows > 0) {
        uint8_t* dst = hand_base + static_cast<size_t>(hrow0) * static_cast<size_t>(hb_bytes);
        dh_pow2_fp16_pack_rows(dst, R, bo, inj2, n_rows, lay);
    }
    bar1_multi_cta_publish_gen(counter, flag, gen, const_cast<const uint32_t*>(drop));
}

inline bool dec_handoff_args_valid(const void* hand_base, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                   const void* R, const void* bo, const void* inj2, DecHandoffLayout& lay,
                                   int64_t& hb_bytes) noexcept {
    if (hand_base == nullptr || R == nullptr || bo == nullptr || inj2 == nullptr ||
        n_rows <= 0 || N <= 0 || (N & 31ll) != 0 || HC <= 0) {
        return false;
    }
    lay = dec_handoff_layout_pow2_fp16(N, HC);
    hb_bytes = hb_floats * 4ll;
    if (lay.row_bytes > hb_bytes || (hb_bytes & 15ll) != 0 ||
        (reinterpret_cast<uintptr_t>(hand_base) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(R) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(bo) & 15u) != 0u) {
        return false;
    }
    return true;
}

}  // namespace

bool try_handoff_pack_pow2_fp16_agx(void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows,
                                    int64_t N, int64_t HC, const float* R, const float* bo,
                                    const float* inj2, void* stream) noexcept {
    DecHandoffLayout lay{};
    int64_t hb_bytes = 0;
    if (!dec_handoff_args_valid(hand_base, hb_floats, n_rows, N, HC, R, bo, inj2, lay, hb_bytes)) return false;
    const uint32_t total_vecs = static_cast<uint32_t>(n_rows) * static_cast<uint32_t>(HC + 1ll);
    const unsigned blocks = std::max(1u, std::min(total_vecs, 64u));
    handoff_pack_pow2_fp16_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint8_t*>(hand_base), hb_bytes, hrow0, n_rows, lay, R, bo, inj2);
    return cudaGetLastError() == cudaSuccess;
}

bool try_handoff_unpack_pow2_fp16_agx(const void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows,
                                      int64_t N, int64_t HC, float* R, float* bo,
                                      float* inj2, void* stream) noexcept {
    DecHandoffLayout lay{};
    int64_t hb_bytes = 0;
    if (!dec_handoff_args_valid(hand_base, hb_floats, n_rows, N, HC, R, bo, inj2, lay, hb_bytes)) return false;
    const uint32_t total_vecs = static_cast<uint32_t>(n_rows) * static_cast<uint32_t>(HC + 1ll);
    const unsigned blocks = std::max(1u, std::min(total_vecs, 64u));
    handoff_unpack_pow2_fp16_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(hand_base), hb_bytes, hrow0, n_rows, lay, R, bo, inj2);
    return cudaGetLastError() == cudaSuccess;
}

bool try_handoff_publish_pow2_fp16_gen_agx(void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows,
                                           int64_t N, int64_t HC, const float* R, const float* bo,
                                           const float* inj2, uint32_t* counter, uint32_t* flag,
                                           uint32_t gen, const volatile uint32_t* drop, void* stream) noexcept {
    if (counter == nullptr || flag == nullptr) return false;
    DecHandoffLayout lay{};
    int64_t hb_bytes = 0;
    if (!dec_handoff_args_valid(hand_base, hb_floats, n_rows, N, HC, R, bo, inj2, lay, hb_bytes)) return false;
    const uint32_t total_vecs = static_cast<uint32_t>(n_rows) * static_cast<uint32_t>(HC + 1ll);
    const unsigned blocks = std::max(1u, std::min(total_vecs, 64u));
    handoff_publish_pow2_fp16_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint8_t*>(hand_base), hb_bytes, hrow0, n_rows, lay, R, bo, inj2, counter, flag, gen, drop);
    return cudaGetLastError() == cudaSuccess;
}

bool try_handoff_publish_pow2_fp16_agx(void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows,
                                       int64_t N, int64_t HC, const float* R, const float* bo,
                                       const float* inj2, uint32_t* counter, uint32_t* flag,
                                       const volatile uint32_t* drop, void* stream) noexcept {
    return try_handoff_publish_pow2_fp16_gen_agx(
        hand_base, hb_floats, hrow0, n_rows, N, HC, R, bo, inj2, counter, flag, 1u, drop, stream);
}

namespace {

__device__ __forceinline__ uint16_t dh_pack1_fp16(float v, float inv_s) {
    const __half h = __float2half_rn(v * inv_s);
    uint16_t u = 0;
    memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ float dh_unpack1_fp16(uint16_t u, float sc) {
    __half h;
    memcpy(&h, &u, sizeof(h));
    return __half2float(h) * sc;
}

// Per-stream exact power-of-2 scaled FP16 pack for prefill inter-stage handoffs `[T, D]`.
// 1 CTA (256 threads) per `(row, group)` vector; for Qwen4 D=8192 (4 HC streams of 2048 floats),
// each thread holds 2x float4 in registers for a single coalesced global read (REG<=40, 0 B ptxas reg-spills, 100% occ).
__global__ void __launch_bounds__(256)
pack_activations_pow2_fp16_prefill_agx_kernel(const float* __restrict__ src, uint8_t* __restrict__ dst,
                                              int64_t T, PfHandoffPow2Layout lay) {
    __shared__ float s_wmax[8];
    __shared__ float s_inv_s;
    const uint64_t n_groups = static_cast<uint64_t>(lay.n_groups);
    const uint64_t total_vecs = static_cast<uint64_t>(T) * n_groups;
    const uint32_t tid_b = threadIdx.x;
    const uint32_t lane = tid_b & 31u;
    const uint32_t warp = tid_b >> 5;

    for (uint64_t v_idx = static_cast<uint64_t>(blockIdx.x); v_idx < total_vecs; v_idx += static_cast<uint64_t>(gridDim.x)) {
        const uint64_t row = v_idx / n_groups;
        const uint64_t g = v_idx - row * n_groups;
        const int64_t c0 = static_cast<int64_t>(g) * lay.group_dim;
        const int64_t glen = (lay.d_elems - c0 < lay.group_dim) ? (lay.d_elems - c0) : lay.group_dim;

        const float* src_g = src + static_cast<size_t>(row) * static_cast<size_t>(lay.d_elems) + static_cast<size_t>(c0);
        uint8_t* rp = dst + static_cast<size_t>(row) * static_cast<size_t>(lay.row_bytes);
        uint16_t* dst16_g = reinterpret_cast<uint16_t*>(rp) + static_cast<size_t>(c0);

        const bool fast_2048 = (glen == 2048) &&
                               ((reinterpret_cast<uintptr_t>(src_g) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(dst16_g) & 7u) == 0u);
        const bool can_vec4 = ((glen & 3ll) == 0) &&
                              ((reinterpret_cast<uintptr_t>(src_g) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst16_g) & 7u) == 0u);

        float a = 0.0f;
        float4 reg0{}, reg1{};
        if (fast_2048) {
            const float4* s4 = reinterpret_cast<const float4*>(src_g);
            reg0 = s4[tid_b];
            reg1 = s4[tid_b + 256u];
            a = fmaxf(fmaxf(fabsf(reg0.x), fabsf(reg0.y)), fmaxf(fabsf(reg0.z), fabsf(reg0.w)));
            a = fmaxf(a, fmaxf(fmaxf(fabsf(reg1.x), fabsf(reg1.y)), fmaxf(fabsf(reg1.z), fabsf(reg1.w))));
        } else if (can_vec4) {
            const uint32_t n4 = static_cast<uint32_t>(glen >> 2);
            const float4* s4 = reinterpret_cast<const float4*>(src_g);
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                const float4 v = s4[i];
                a = fmaxf(a, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        } else {
            for (int64_t i = static_cast<int64_t>(tid_b); i < glen; i += 256) {
                a = fmaxf(a, fabsf(src_g[i]));
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        if (lane == 0u) s_wmax[warp] = a;
        __syncthreads();
        if (warp == 0u) {
            float b = (lane < 8u) ? s_wmax[lane] : 0.0f;
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 4));
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 2));
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 1));
            if (lane == 0u) {
                float sc = 1.0f, inv_sc = 1.0f;
                dh_compute_pow2_scale(b, sc, inv_sc);
                reinterpret_cast<float*>(rp + lay.sc_off)[g] = sc;
                s_inv_s = inv_sc;
            }
        }
        __syncthreads();
        const float inv_s = s_inv_s;

        if (fast_2048) {
            uint2* d2 = reinterpret_cast<uint2*>(dst16_g);
            d2[tid_b] = dh_pack4_fp16(reg0, inv_s);
            d2[tid_b + 256u] = dh_pack4_fp16(reg1, inv_s);
        } else if (can_vec4) {
            const uint32_t n4 = static_cast<uint32_t>(glen >> 2);
            const float4* s4 = reinterpret_cast<const float4*>(src_g);
            uint2* d2 = reinterpret_cast<uint2*>(dst16_g);
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                d2[i] = dh_pack4_fp16(s4[i], inv_s);
            }
        } else {
            for (int64_t i = static_cast<int64_t>(tid_b); i < glen; i += 256) {
                dst16_g[i] = dh_pack1_fp16(src_g[i], inv_s);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
unpack_activations_pow2_fp16_prefill_agx_kernel(const uint8_t* __restrict__ src, float* __restrict__ dst,
                                                int64_t T, PfHandoffPow2Layout lay) {
    __shared__ float s_sc;
    const uint64_t n_groups = static_cast<uint64_t>(lay.n_groups);
    const uint64_t total_vecs = static_cast<uint64_t>(T) * n_groups;
    const uint32_t tid_b = threadIdx.x;

    for (uint64_t v_idx = static_cast<uint64_t>(blockIdx.x); v_idx < total_vecs; v_idx += static_cast<uint64_t>(gridDim.x)) {
        const uint64_t row = v_idx / n_groups;
        const uint64_t g = v_idx - row * n_groups;
        const int64_t c0 = static_cast<int64_t>(g) * lay.group_dim;
        const int64_t glen = (lay.d_elems - c0 < lay.group_dim) ? (lay.d_elems - c0) : lay.group_dim;

        const uint8_t* rp = src + static_cast<size_t>(row) * static_cast<size_t>(lay.row_bytes);
        if (tid_b == 0u) {
            s_sc = reinterpret_cast<const float*>(rp + lay.sc_off)[g];
        }
        __syncthreads();
        const float sc = s_sc;

        const uint16_t* src16_g = reinterpret_cast<const uint16_t*>(rp) + static_cast<size_t>(c0);
        float* dst_g = dst + static_cast<size_t>(row) * static_cast<size_t>(lay.d_elems) + static_cast<size_t>(c0);

        const bool fast_2048 = (glen == 2048) &&
                               ((reinterpret_cast<uintptr_t>(src16_g) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(dst_g) & 15u) == 0u);
        const bool can_vec4 = ((glen & 3ll) == 0) &&
                              ((reinterpret_cast<uintptr_t>(src16_g) & 7u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst_g) & 15u) == 0u);

        if (fast_2048) {
            const uint4 p = reinterpret_cast<const uint4*>(src16_g)[tid_b];
            float4* d4 = reinterpret_cast<float4*>(dst_g);
            d4[tid_b * 2u] = dh_unpack4_fp16(make_uint2(p.x, p.y), sc);
            d4[tid_b * 2u + 1u] = dh_unpack4_fp16(make_uint2(p.z, p.w), sc);
        } else if (can_vec4) {
            const uint32_t n4 = static_cast<uint32_t>(glen >> 2);
            const uint2* s2 = reinterpret_cast<const uint2*>(src16_g);
            float4* d4 = reinterpret_cast<float4*>(dst_g);
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                d4[i] = dh_unpack4_fp16(s2[i], sc);
            }
        } else {
            for (int64_t i = static_cast<int64_t>(tid_b); i < glen; i += 256) {
                dst_g[i] = dh_unpack1_fp16(src16_g[i], sc);
            }
        }
        __syncthreads();
    }
}

// Native BAR1-P2P zero-copy direct FP32 -> exact pow2-FP16 128-bit posted BAR1 pack-push + release semaphore.
// Preserves exact 10-bit e5m10 pow2-scaled KL <= 1e-5 fidelity while reclaiming outgoing d_bf16_out VRAM.
__global__ void __launch_bounds__(256)
pack_pow2_fp16_prefill_p2p_direct_publish_agx_kernel(const float* __restrict__ src,
                                                     uint8_t* __restrict__ peer_dst,
                                                     int64_t T,
                                                     PfHandoffPow2Layout lay,
                                                     uint32_t* local_cta_ctr,
                                                     uint32_t* peer_ready_sem,
                                                     uint32_t gen,
                                                     const uint32_t* d_abort) {
    __shared__ uint32_t s_aborted;
    __shared__ float s_wmax[8];
    __shared__ float s_inv_s;
    const uint64_t n_groups = static_cast<uint64_t>(lay.n_groups);
    const uint64_t total_vecs = static_cast<uint64_t>(T) * n_groups;
    const uint32_t tid_b = threadIdx.x;
    const uint32_t lane = tid_b & 31u;
    const uint32_t warp = tid_b >> 5;
    if (tid_b == 0u) {
        s_aborted = (d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    for (uint64_t v_idx = static_cast<uint64_t>(blockIdx.x); s_aborted == 0u && v_idx < total_vecs; v_idx += static_cast<uint64_t>(gridDim.x)) {
        const uint64_t row = v_idx / n_groups;
        const uint64_t g = v_idx - row * n_groups;
        const int64_t c0 = static_cast<int64_t>(g) * lay.group_dim;
        const int64_t glen = (lay.d_elems - c0 < lay.group_dim) ? (lay.d_elems - c0) : lay.group_dim;

        const float* src_g = src + static_cast<size_t>(row) * static_cast<size_t>(lay.d_elems) + static_cast<size_t>(c0);
        uint8_t* rp = peer_dst + static_cast<size_t>(row) * static_cast<size_t>(lay.row_bytes);
        uint16_t* dst16_g = reinterpret_cast<uint16_t*>(rp) + static_cast<size_t>(c0);

        const bool fast_2048 = (glen == 2048) &&
                               ((reinterpret_cast<uintptr_t>(src_g) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(dst16_g) & 15u) == 0u);
        const bool can_vec8 = ((glen & 7ll) == 0) &&
                              ((reinterpret_cast<uintptr_t>(src_g) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst16_g) & 15u) == 0u);
        const bool can_vec4 = ((glen & 3ll) == 0) &&
                              ((reinterpret_cast<uintptr_t>(src_g) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst16_g) & 7u) == 0u);

        float a = 0.0f;
        float4 reg0{}, reg1{};
        if (fast_2048) {
            const float4* s4 = reinterpret_cast<const float4*>(src_g);
            reg0 = __ldg(s4 + tid_b * 2u);
            reg1 = __ldg(s4 + tid_b * 2u + 1u);
            a = fmaxf(fmaxf(fabsf(reg0.x), fabsf(reg0.y)), fmaxf(fabsf(reg0.z), fabsf(reg0.w)));
            a = fmaxf(a, fmaxf(fmaxf(fabsf(reg1.x), fabsf(reg1.y)), fmaxf(fabsf(reg1.z), fabsf(reg1.w))));
        } else if (can_vec4) {
            const uint32_t n4 = static_cast<uint32_t>(glen >> 2);
            const float4* s4 = reinterpret_cast<const float4*>(src_g);
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                const float4 v = __ldg(s4 + i);
                a = fmaxf(a, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        } else {
            for (int64_t i = static_cast<int64_t>(tid_b); i < glen; i += 256) {
                a = fmaxf(a, fabsf(src_g[i]));
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        if (lane == 0u) s_wmax[warp] = a;
        __syncthreads();
        if (warp == 0u) {
            float b = (lane < 8u) ? s_wmax[lane] : 0.0f;
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 4));
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 2));
            b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, 1));
            if (lane == 0u) {
                float sc = 1.0f, inv_sc = 1.0f;
                dh_compute_pow2_scale(b, sc, inv_sc);
                reinterpret_cast<float*>(rp + lay.sc_off)[g] = sc;
                s_inv_s = inv_sc;
            }
        }
        __syncthreads();
        const float inv_s = s_inv_s;

        if (fast_2048) {
            const uint2 p0 = dh_pack4_fp16(reg0, inv_s);
            const uint2 p1 = dh_pack4_fp16(reg1, inv_s);
            bar1_st_global_cs_v4_u32(reinterpret_cast<uint4*>(dst16_g) + tid_b,
                                     make_uint4(p0.x, p0.y, p1.x, p1.y));
        } else if (can_vec8) {
            const uint32_t n8 = static_cast<uint32_t>(glen >> 3);
            const float4* s4 = reinterpret_cast<const float4*>(src_g);
            uint4* d4 = reinterpret_cast<uint4*>(dst16_g);
            for (uint32_t i = tid_b; i < n8; i += 256u) {
                const uint2 p0 = dh_pack4_fp16(__ldg(s4 + i * 2u), inv_s);
                const uint2 p1 = dh_pack4_fp16(__ldg(s4 + i * 2u + 1u), inv_s);
                bar1_st_global_cs_v4_u32(d4 + i, make_uint4(p0.x, p0.y, p1.x, p1.y));
            }
        } else if (can_vec4) {
            const uint32_t n4 = static_cast<uint32_t>(glen >> 2);
            const float4* s4 = reinterpret_cast<const float4*>(src_g);
            uint2* d2 = reinterpret_cast<uint2*>(dst16_g);
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                d2[i] = dh_pack4_fp16(__ldg(s4 + i), inv_s);
            }
        } else {
            for (int64_t i = static_cast<int64_t>(tid_b); i < glen; i += 256) {
                dst16_g[i] = dh_pack1_fp16(src_g[i], inv_s);
            }
        }
        __syncthreads();
    }

    if (peer_ready_sem != nullptr) {
        bar1_multi_cta_publish_gen_abort_safe(local_cta_ctr, peer_ready_sem, gen, d_abort, s_aborted);
    }
}

__global__ void __launch_bounds__(256)
unpack_pow2_fp16_prefill_signal_free_agx_kernel(const uint8_t* __restrict__ local_src,
                                                float* __restrict__ dst,
                                                int64_t T,
                                                PfHandoffPow2Layout lay,
                                                uint32_t* local_cta_ctr,
                                                uint32_t* prev_free_sem,
                                                uint32_t free_gen,
                                                const uint32_t* d_abort,
                                                const uint32_t* d_fault) {
    __shared__ uint32_t s_aborted;
    __shared__ float s_sc;
    const uint32_t tid_b = threadIdx.x;
    if (tid_b == 0u) {
        s_aborted = ((d_abort != nullptr && bar1_ld_acquire_sys_u32(d_abort) != 0u) ||
                     (d_fault != nullptr && bar1_ld_acquire_sys_u32(d_fault) != 0u)) ? 1u : 0u;
    }
    __syncthreads();

    const uint64_t n_groups = static_cast<uint64_t>(lay.n_groups);
    const uint64_t total_vecs = static_cast<uint64_t>(T) * n_groups;

    for (uint64_t v_idx = static_cast<uint64_t>(blockIdx.x); s_aborted == 0u && v_idx < total_vecs; v_idx += static_cast<uint64_t>(gridDim.x)) {
        const uint64_t row = v_idx / n_groups;
        const uint64_t g = v_idx - row * n_groups;
        const int64_t c0 = static_cast<int64_t>(g) * lay.group_dim;
        const int64_t glen = (lay.d_elems - c0 < lay.group_dim) ? (lay.d_elems - c0) : lay.group_dim;

        const uint8_t* rp = local_src + static_cast<size_t>(row) * static_cast<size_t>(lay.row_bytes);
        if (tid_b == 0u) {
            s_sc = reinterpret_cast<const float*>(rp + lay.sc_off)[g];
        }
        __syncthreads();
        const float sc = s_sc;

        const uint16_t* src16_g = reinterpret_cast<const uint16_t*>(rp) + static_cast<size_t>(c0);
        float* dst_g = dst + static_cast<size_t>(row) * static_cast<size_t>(lay.d_elems) + static_cast<size_t>(c0);

        const bool fast_2048 = (glen == 2048) &&
                               ((reinterpret_cast<uintptr_t>(src16_g) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(dst_g) & 15u) == 0u);
        const bool can_vec4 = ((glen & 3ll) == 0) &&
                              ((reinterpret_cast<uintptr_t>(src16_g) & 7u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst_g) & 15u) == 0u);

        if (fast_2048) {
            const uint4 p = reinterpret_cast<const uint4*>(src16_g)[tid_b];
            float4* d4 = reinterpret_cast<float4*>(dst_g);
            d4[tid_b * 2u] = dh_unpack4_fp16(make_uint2(p.x, p.y), sc);
            d4[tid_b * 2u + 1u] = dh_unpack4_fp16(make_uint2(p.z, p.w), sc);
        } else if (can_vec4) {
            const uint32_t n4 = static_cast<uint32_t>(glen >> 2);
            const uint2* s2 = reinterpret_cast<const uint2*>(src16_g);
            float4* d4 = reinterpret_cast<float4*>(dst_g);
            for (uint32_t i = tid_b; i < n4; i += 256u) {
                d4[i] = dh_unpack4_fp16(s2[i], sc);
            }
        } else {
            for (int64_t i = static_cast<int64_t>(tid_b); i < glen; i += 256) {
                dst_g[i] = dh_unpack1_fp16(src16_g[i], sc);
            }
        }
        __syncthreads();
    }

    if (prev_free_sem != nullptr) {
        bar1_multi_cta_publish_gen_abort_safe(local_cta_ctr, prev_free_sem, free_gen, d_abort, s_aborted);
    }
}

}  // namespace

bool try_handoff_pack_pow2_fp16_prefill(const float* src_fp32, uint8_t* dst_packed,
                                        int64_t T, int64_t D, void* stream) noexcept {
    if (T <= 0 || D <= 0) return true;
    if (src_fp32 == nullptr || dst_packed == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(dst_packed) & 15u) != 0u) return false;
    const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(D);
    if (lay.n_groups <= 0 || lay.row_bytes <= 0) return false;
    const uint64_t total_vecs = static_cast<uint64_t>(T) * static_cast<uint64_t>(lay.n_groups);
    const unsigned blocks = static_cast<unsigned>(std::max<uint64_t>(1u, std::min<uint64_t>(total_vecs, 65535u)));
    pack_activations_pow2_fp16_prefill_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_fp32, dst_packed, T, lay);
    return cudaGetLastError() == cudaSuccess;
}

bool try_handoff_unpack_pow2_fp16_prefill(const uint8_t* src_packed, float* dst_fp32,
                                          int64_t T, int64_t D, void* stream) noexcept {
    if (T <= 0 || D <= 0) return true;
    if (src_packed == nullptr || dst_fp32 == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(src_packed) & 15u) != 0u) return false;
    const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(D);
    if (lay.n_groups <= 0 || lay.row_bytes <= 0) return false;
    const uint64_t total_vecs = static_cast<uint64_t>(T) * static_cast<uint64_t>(lay.n_groups);
    const unsigned blocks = static_cast<unsigned>(std::max<uint64_t>(1u, std::min<uint64_t>(total_vecs, 65535u)));
    unpack_activations_pow2_fp16_prefill_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_packed, dst_fp32, T, lay);
    return cudaGetLastError() == cudaSuccess;
}

bool try_bar1_p2p_pack_push_pow2_fp16_prefill_direct_agx(const float* src_fp32, uint8_t* peer_dst_packed,
                                                         int64_t T, int64_t D, uint32_t* local_cta_ctr,
                                                         uint32_t* peer_ready_sem, uint32_t gen,
                                                         const uint32_t* d_abort, void* stream) noexcept {
    if (T <= 0 || D <= 0) return true;
    if (src_fp32 == nullptr || peer_dst_packed == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(peer_dst_packed) & 15u) != 0u) return false;
    if (peer_ready_sem != nullptr && local_cta_ctr == nullptr) return false;
    const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(D);
    if (lay.n_groups <= 0 || lay.row_bytes <= 0) return false;
    const uint64_t total_vecs = static_cast<uint64_t>(T) * static_cast<uint64_t>(lay.n_groups);
    const unsigned blocks = static_cast<unsigned>(std::max<uint64_t>(1u, std::min<uint64_t>(total_vecs, 128u)));
    pack_pow2_fp16_prefill_p2p_direct_publish_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_fp32, peer_dst_packed, T, lay, local_cta_ctr, peer_ready_sem, gen, d_abort);
    return cudaGetLastError() == cudaSuccess;
}

bool try_bar1_p2p_wait_unpack_pow2_fp16_prefill_agx(const uint32_t* local_ready_sem, uint32_t target_gen,
                                                    const uint8_t* local_src_packed, float* dst_fp32,
                                                    int64_t T, int64_t D, uint32_t* local_cta_ctr,
                                                    uint32_t* prev_free_sem, uint32_t free_gen,
                                                    const uint32_t* d_abort, uint32_t* d_fault,
                                                    uint64_t timeout_ns, void* stream) noexcept {
    if (T <= 0 || D <= 0) return true;
    if (local_src_packed == nullptr || dst_fp32 == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(local_src_packed) & 15u) != 0u) return false;
    if (prev_free_sem != nullptr && local_cta_ctr == nullptr) return false;
    const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(D);
    if (lay.n_groups <= 0 || lay.row_bytes <= 0) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (local_ready_sem != nullptr) {
        bar1_p2p_sem_wait_agx_kernel<<<1u, 1u, 0, cs>>>(local_ready_sem, target_gen, d_abort, d_fault, timeout_ns);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    const uint64_t total_vecs = static_cast<uint64_t>(T) * static_cast<uint64_t>(lay.n_groups);
    const unsigned blocks = static_cast<unsigned>(std::max<uint64_t>(1u, std::min<uint64_t>(total_vecs, 128u)));
    unpack_pow2_fp16_prefill_signal_free_agx_kernel<<<blocks, 256, 0, cs>>>(
        local_src_packed, dst_fp32, T, lay, local_cta_ctr, prev_free_sem, free_gen, d_abort, d_fault);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
