// engine/src/agx/cuda/handoff_bf16_agx.cu - Vectorized BF16 / Block-32 Q8_0 Inter-Stage Activation Handoff.
// Ported from 4be7c9604:engine/src/prefill/handoff_bf16.cu as a Lane A AGX sidecar TU.
// Strictly gated behind STRATA_AGX_EXT (q4_lite only -> flash_next 0-byte / 0-symbol diff).
#ifdef STRATA_AGX_EXT

#include "strata/agx/cuda/handoff_bf16.cuh"

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace strata::kernels::cuda {
namespace {

__device__ __forceinline__ uint16_t f32_to_bf16_rn_scalar(float f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t out = 0;
    std::memcpy(&out, &b, sizeof(out));
    return out;
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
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
    std::memcpy(&out, &b2, sizeof(out));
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
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    std::memcpy(&b2, &packed, sizeof(b2));
    return __bfloat1622float2(b2);
#else
    return make_float2(
        bf16_to_f32_scalar(static_cast<uint16_t>(packed & 0xffffu)),
        bf16_to_f32_scalar(static_cast<uint16_t>(packed >> 16))
    );
#endif
}

__global__ void __launch_bounds__(256) pack_activations_bf16_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t count
) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool can_vec4 =
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0);

    if (can_vec4) {
        const int64_t n4 = count / 4;
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
        uint2* __restrict__ dst2 = reinterpret_cast<uint2*>(dst);
        for (int64_t i = gid; i < n4; i += stride) {
            const float4 v = src4[i];
            uint2 out;
            out.x = f32x2_to_bf16x2_rn(v.x, v.y);
            out.y = f32x2_to_bf16x2_rn(v.z, v.w);
            dst2[i] = out;
        }
        const int64_t tail_base = n4 * 4;
        if (gid < count - tail_base) {
            const int64_t idx = tail_base + gid;
            dst[idx] = f32_to_bf16_rn_scalar(src[idx]);
        }
    } else {
        for (int64_t i = gid; i < count; i += stride) {
            dst[i] = f32_to_bf16_rn_scalar(src[i]);
        }
    }
}

__global__ void __launch_bounds__(256) unpack_activations_bf16_kernel(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    int64_t count
) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool can_vec4 =
        ((reinterpret_cast<uintptr_t>(src) & 7u) == 0) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);

    if (can_vec4) {
        const int64_t n4 = count / 4;
        const uint2* __restrict__ src2 = reinterpret_cast<const uint2*>(src);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
        for (int64_t i = gid; i < n4; i += stride) {
            const uint2 p = src2[i];
            const float2 lo = bf16x2_to_f32x2(p.x);
            const float2 hi = bf16x2_to_f32x2(p.y);
            dst4[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        const int64_t tail_base = n4 * 4;
        if (gid < count - tail_base) {
            const int64_t idx = tail_base + gid;
            dst[idx] = bf16_to_f32_scalar(src[idx]);
        }
    } else {
        for (int64_t i = gid; i < count; i += stride) {
            dst[i] = bf16_to_f32_scalar(src[i]);
        }
    }
}

__device__ __forceinline__ uint32_t pack_q8_word(uint32_t q_byte, int start_q) {
    const uint32_t b0 = __shfl_sync(0xffffffffu, q_byte, start_q & 31);
    const uint32_t b1 = __shfl_sync(0xffffffffu, q_byte, (start_q + 1) & 31);
    const uint32_t b2 = __shfl_sync(0xffffffffu, q_byte, (start_q + 2) & 31);
    const uint32_t b3 = __shfl_sync(0xffffffffu, q_byte, (start_q + 3) & 31);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__global__ void __launch_bounds__(256) pack_activations_q8_0_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst,
    int64_t n_blocks
) {
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int64_t warp_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
    const bool aligned4 = (dst_addr & 3u) == 0u;
    const bool aligned2 = (dst_addr & 1u) == 0u;

    for (int64_t blk = warp_id; blk < n_blocks; blk += warp_stride) {
        const float x = src[blk * 32 + lane];
        float amax = fabsf(x);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
        }
        const float d_raw = fminf(amax * (1.0f / 127.0f), 65504.0f);
        const __half d_h = __float2half_rn(d_raw);
        const uint16_t d_bits = __half_as_ushort(d_h);
        const bool d_ok = ((d_bits & 0x7fffu) != 0u) && ((d_bits & 0x7c00u) != 0x7c00u);
        const float d_q = __half2float(d_h);
        const float inv_d = d_ok ? (1.0f / d_q) : 0.0f;
        int q = isfinite(x) ? __float2int_rn(x * inv_d) : 0;
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        const uint32_t q_byte = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));

        uint8_t* __restrict__ blk_dst = dst + blk * kHandoffQ8BlockBytes;
        if (aligned4) {
            // kHandoffQ8BlockBytes == 34: even blocks sit at 0 mod 4, odd blocks at 2 mod 4.
            const bool even_blk = (blk & 1LL) == 0LL;
            const uint32_t w = pack_q8_word(q_byte, lane * 4 - (even_blk ? 2 : 0));
            if (even_blk) {
                uint32_t* __restrict__ wdst = reinterpret_cast<uint32_t*>(blk_dst);
                if (lane == 0) {
                    wdst[0] = (w & 0xffff0000u) | static_cast<uint32_t>(d_bits);
                } else if (lane < 8) {
                    wdst[lane] = w;
                } else if (lane == 8) {
                    reinterpret_cast<uint16_t*>(blk_dst)[16] = static_cast<uint16_t>(w & 0xffffu);
                }
            } else {
                if (lane == 0) {
                    reinterpret_cast<uint16_t*>(blk_dst)[0] = d_bits;
                }
                if (lane < 8) {
                    reinterpret_cast<uint32_t*>(blk_dst + 2)[lane] = w;
                }
            }
        } else if (aligned2) {
            if (lane == 0) {
                reinterpret_cast<uint16_t*>(blk_dst)[0] = d_bits;
            }
            const uint32_t q_hi = __shfl_down_sync(0xffffffffu, q_byte, 1);
            if ((lane & 1) == 0) {
                reinterpret_cast<uint16_t*>(blk_dst + 2)[lane >> 1] =
                    static_cast<uint16_t>(q_byte | (q_hi << 8));
            }
        } else {
            if (lane == 0) {
                blk_dst[0] = static_cast<uint8_t>(d_bits & 0xffu);
                blk_dst[1] = static_cast<uint8_t>(d_bits >> 8);
            }
            blk_dst[2 + lane] = static_cast<uint8_t>(q_byte);
        }
    }
}

__global__ void __launch_bounds__(256) unpack_activations_q8_0_kernel(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    int64_t n_blocks
) {
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int64_t warp_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src);
    const bool aligned4 = (src_addr & 3u) == 0u;
    const bool aligned2 = (src_addr & 1u) == 0u;

    for (int64_t blk = warp_id; blk < n_blocks; blk += warp_stride) {
        const uint8_t* __restrict__ blk_src = src + blk * kHandoffQ8BlockBytes;
        float d = 0.0f;
        int8_t q = 0;
        if (aligned4) {
            const bool even_blk = (blk & 1LL) == 0LL;
            if (even_blk) {
                uint32_t w = 0u;
                if (lane < 8) {
                    w = reinterpret_cast<const uint32_t*>(blk_src)[lane];
                } else if (lane == 8) {
                    w = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(blk_src)[16]);
                }
                const uint16_t d_bits = static_cast<uint16_t>(__shfl_sync(0xffffffffu, w, 0) & 0xffffu);
                d = __half2float(__ushort_as_half(d_bits));
                const int byte_pos = lane + 2;
                const uint32_t word = __shfl_sync(0xffffffffu, w, byte_pos >> 2);
                q = static_cast<int8_t>(static_cast<uint8_t>((word >> ((byte_pos & 3) * 8)) & 0xffu));
            } else {
                uint16_t d_bits = 0u;
                if (lane == 0) {
                    d_bits = reinterpret_cast<const uint16_t*>(blk_src)[0];
                }
                d_bits = __shfl_sync(0xffffffffu, d_bits, 0);
                d = __half2float(__ushort_as_half(d_bits));
                uint32_t w = 0u;
                if (lane < 8) {
                    w = reinterpret_cast<const uint32_t*>(blk_src + 2)[lane];
                }
                const uint32_t word = __shfl_sync(0xffffffffu, w, lane >> 2);
                q = static_cast<int8_t>(static_cast<uint8_t>((word >> ((lane & 3) * 8)) & 0xffu));
            }
        } else if (aligned2) {
            uint16_t d_bits = 0u;
            if (lane == 0) {
                d_bits = reinterpret_cast<const uint16_t*>(blk_src)[0];
            }
            d_bits = __shfl_sync(0xffffffffu, d_bits, 0);
            d = __half2float(__ushort_as_half(d_bits));
            uint32_t pair = 0u;
            if ((lane & 1) == 0) {
                pair = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(blk_src + 2)[lane >> 1]);
            }
            pair = __shfl_sync(0xffffffffu, pair, lane & ~1);
            q = static_cast<int8_t>(static_cast<uint8_t>((pair >> ((lane & 1) * 8)) & 0xffu));
        } else {
            if (lane == 0) {
                const uint16_t d_bits =
                    static_cast<uint16_t>(blk_src[0]) | (static_cast<uint16_t>(blk_src[1]) << 8);
                d = __half2float(__ushort_as_half(d_bits));
            }
            d = __shfl_sync(0xffffffffu, d, 0);
            q = static_cast<int8_t>(blk_src[2 + lane]);
        }
        dst[blk * 32 + lane] = static_cast<float>(q) * d;
    }
}

}  // namespace

void pack_activations_bf16(
    const float* src,
    uint16_t* dst,
    int64_t count,
    void* stream
) {
    if (count <= 0) return;
    const int64_t work = (count + 3) / 4;
    const unsigned blocks = static_cast<unsigned>(std::clamp<int64_t>((work + 255) / 256, 1, 8192));
    pack_activations_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, count);
}

void unpack_activations_bf16(
    const uint16_t* src,
    float* dst,
    int64_t count,
    void* stream
) {
    if (count <= 0) return;
    const int64_t work = (count + 3) / 4;
    const unsigned blocks = static_cast<unsigned>(std::clamp<int64_t>((work + 255) / 256, 1, 8192));
    unpack_activations_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, count);
}

void pack_activations_q8_0(
    const float* src,
    uint8_t* dst,
    int64_t count,
    void* stream
) {
    if (count <= 0) return;
    const int64_t n_blocks = count / kHandoffQ8BlockElems;
    if (n_blocks <= 0) return;
    const unsigned blocks = static_cast<unsigned>(std::clamp<int64_t>((n_blocks + 7) / 8, 1, 8192));
    pack_activations_q8_0_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, n_blocks);
}

void unpack_activations_q8_0(
    const uint8_t* src,
    float* dst,
    int64_t count,
    void* stream
) {
    if (count <= 0) return;
    const int64_t n_blocks = count / kHandoffQ8BlockElems;
    if (n_blocks <= 0) return;
    const unsigned blocks = static_cast<unsigned>(std::clamp<int64_t>((n_blocks + 7) / 8, 1, 8192));
    unpack_activations_q8_0_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, n_blocks);
}

}  // namespace strata::kernels::cuda

#endif  // !HIP && !METAL
#endif  // STRATA_AGX_EXT
