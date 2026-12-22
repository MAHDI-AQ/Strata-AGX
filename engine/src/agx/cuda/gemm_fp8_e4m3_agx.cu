// engine/src/agx/cuda/gemm_fp8_e4m3_agx.cu - Lane A Dense INT8 TC / K_GRP & Ada FP8 E4M3 sidecar.
//
// Standalone -rdc=false CUDA sidecar TU (0 new __global__ kernels in upstream gemm.cu).
// Transplants verified kernels from Strata-AGX main (977aa8f6c):
//   - FUSED_SCALE_EPILOGUE (+ OUT_BF16 for GDN_BF16OUT, T >= 256)
//   - K_GRP=256 (SHEXP_IMMA) & K_GRP=32 (native Q8_0) & K_GRP=128 (W8I8_KGRP=2|128 single-head GDN)
//   - Ada sm_89+ FP8 E4M3 dense weight cache (W8_SAFE=0..3) with strict sm_86 refusal guard (C-06)
//   - Per-stream activation-write epoch guard (B-05a) eliminating stale X_i8/X_fp8 reuse
//
// Strictly gated behind STRATA_AGX_EXT (q4_lite only -> flash_next 0-byte / 0-symbol diff)
// and runtime opt-in flags (default 0). 100% CUDA 12.4 legal (PTX <= 8.4), 0 register spills.

#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

#include "strata/agx/dispatch_prefill.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/ext_prefill.hpp"
#include "strata/agx/core/gemm_boot_budget.hpp"
#include "strata/core/emulate.hpp"
#include "strata/kernels/dequant_bf16.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#ifdef STRATA_AGX_HAVE_CUBLASLT
#include <cublasLt.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace strata::agx::prefill {
namespace {

inline bool pf_pool_barriers_enabled() noexcept { return flags().pf_pool_barriers; }

struct PrefillFp8Activation {
    const uint16_t* i8_X = nullptr;
    int64_t i8_T = 0;
    int64_t i8_K = 0;
    int64_t i8_ldx = 0;
    uint64_t x_i8_gen = 0;
    int i8_kgrp = 0;
    bool i8_valid = false;

    bool matches_i8(const uint16_t* X, int64_t T, int64_t K, int64_t ldx, uint64_t gen, int kgrp) const noexcept {
        return i8_valid && i8_X == X && i8_T == T && i8_K == K && i8_ldx == ldx &&
               x_i8_gen == gen && i8_kgrp == kgrp;
    }
};

#ifndef STRATA_Q4_OPT
#define STRATA_Q4_OPT 1
#define _STRATA_AGX_UNDEF_Q4_OPT 1
#endif

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* addr_as_int = (int*) addr;
    int old = *addr_as_int, assumed;
    while (val > __int_as_float(old)) {
        assumed = old;
        old = atomicCAS(addr_as_int, assumed, __float_as_int(val));
    }
}

__device__ __forceinline__ float warpReduceMax(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__global__ void w16_amax_kernel(const half* __restrict__ src, int64_t n, float* __restrict__ d_max) {

    float local_max = 0.0f;
    int tid = threadIdx.x;
    int wid = tid / 32;
    int lane = tid % 32;

    int64_t total_vec = n / 8;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    int64_t idx = (int64_t)blockDim.x * blockIdx.x + tid;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;

    for (int64_t i = idx; i < total_vec; i += stride) {
        uint4 v = src_v[i];
        const half2* h2 = reinterpret_cast<const half2*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __half22float2(h2[j]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        }
    }
    for (int64_t i = total_vec * 8 + idx; i < n; i += stride) {
        local_max = fmaxf(local_max, fabsf(__half2float(src[i])));
    }

    local_max = warpReduceMax(local_max);
    __shared__ float s_warp_max[8];
    if (lane == 0) s_warp_max[wid] = local_max;
    __syncthreads();

    if (wid == 0) {
        float block_max = (lane < (blockDim.x / 32)) ? s_warp_max[lane] : 0.0f;
        block_max = warpReduceMax(block_max);
        if (lane == 0 && block_max > 0.0f) {
            atomicMaxFloat(d_max, block_max);
        }
    }
}

__global__ void w16_scale_and_quantize_vectorized_kernel(
    const half* __restrict__ src, uint8_t* __restrict__ dst,
    int64_t n, const float* __restrict__ d_max, float* __restrict__ d_inv_scale_w) {

    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        float m = *d_max;
        if (m < 1e-8f) m = 1e-8f;
        float s = 448.0f / m;
        s_scale = s;
        if (blockIdx.x == 0 && d_inv_scale_w) {
            *d_inv_scale_w = 1.0f / s;
        }
    }
    __syncthreads();

    float s = s_scale;
    int tid = threadIdx.x;
    int64_t total_vec = n / 8;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint2* dst_v = reinterpret_cast<uint2*>(dst);
    int64_t idx = (int64_t)blockDim.x * blockIdx.x + tid;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;

    for (int64_t i = idx; i < total_vec; i += stride) {
        uint4 in_val = src_v[i];
        const half2* h2 = reinterpret_cast<const half2*>(&in_val);
        uint8_t out_b[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __half22float2(h2[j]);
            __nv_fp8_e4m3 q0(f2.x * s);
            __nv_fp8_e4m3 q1(f2.y * s);
            out_b[j * 2] = *reinterpret_cast<uint8_t*>(&q0);
            out_b[j * 2 + 1] = *reinterpret_cast<uint8_t*>(&q1);
        }
        dst_v[i] = *reinterpret_cast<uint2*>(out_b);
    }

    for (int64_t i = total_vec * 8 + idx; i < n; i += stride) {
        __nv_fp8_e4m3 q(__half2float(src[i]) * s);
        dst[i] = *reinterpret_cast<uint8_t*>(&q);
    }
}

__global__ void x16_amax_kernel(const half* __restrict__ src, int64_t T, int64_t K, int64_t ldx,
                                float* __restrict__ d_max) {

    float local_max = 0.0f;
    int tid = threadIdx.x;
    int wid = tid / 32;
    int lane = tid % 32;

    if (ldx == K) {
        int64_t total = T * K;
        int64_t total_vec = total / 8;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        int64_t idx = (int64_t)blockDim.x * blockIdx.x + tid;
        int64_t stride = (int64_t)blockDim.x * gridDim.x;
        for (int64_t i = idx; i < total_vec; i += stride) {
            uint4 v = src_v[i];
            const half2* h2 = reinterpret_cast<const half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
        for (int64_t i = total_vec * 8 + idx; i < total; i += stride) {
            local_max = fmaxf(local_max, fabsf(__half2float(src[i])));
        }
    } else {
        int64_t K_vec = K / 8;
        int64_t total_blocks = T * K_vec;
        int64_t idx = (int64_t)blockDim.x * blockIdx.x + tid;
        int64_t stride = (int64_t)blockDim.x * gridDim.x;
        for (int64_t i = idx; i < total_blocks; i += stride) {
            int64_t t = i / K_vec;
            int64_t k_block = (i % K_vec) * 8;
            const uint4* src_v = reinterpret_cast<const uint4*>(src + t * ldx + k_block);
            uint4 v = *src_v;
            const half2* h2 = reinterpret_cast<const half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
        int64_t rem = K - K_vec * 8;
        if (rem > 0) {
            for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
                for (int64_t k = K_vec * 8 + tid; k < K; k += blockDim.x) {
                    local_max = fmaxf(local_max, fabsf(__half2float(src[t * ldx + k])));
                }
            }
        }
    }

    local_max = warpReduceMax(local_max);
    __shared__ float s_warp_max[8];
    if (lane == 0) s_warp_max[wid] = local_max;
    __syncthreads();

    if (wid == 0) {
        float block_max = (lane < (blockDim.x / 32)) ? s_warp_max[lane] : 0.0f;
        block_max = warpReduceMax(block_max);
        if (lane == 0 && block_max > 0.0f) {
            atomicMaxFloat(d_max, block_max);
        }
    }
}

__global__ void x16_scale_and_quantize_vectorized_kernel(
    const half* __restrict__ src, uint8_t* __restrict__ dst,
    int64_t T, int64_t K, int64_t ldx,
    const float* __restrict__ d_max,
    float* __restrict__ d_scale_x,
    float* __restrict__ d_inv_scale_x) {

    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        float m = *d_max;
        if (m < 1e-8f) m = 1e-8f;
        float s = 448.0f / m;
        s_scale = s;
        if (blockIdx.x == 0) {
            if (d_scale_x) *d_scale_x = s;
            if (d_inv_scale_x) *d_inv_scale_x = 1.0f / s;
        }
    }
    __syncthreads();

    float s = s_scale;
    int tid = threadIdx.x;

    if (ldx == K) {
        int64_t total = T * K;
        int64_t total_vec = total / 8;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        uint2* dst_v = reinterpret_cast<uint2*>(dst);
        int64_t idx = (int64_t)blockDim.x * blockIdx.x + tid;
        int64_t stride = (int64_t)blockDim.x * gridDim.x;

        for (int64_t i = idx; i < total_vec; i += stride) {
            uint4 in_val = src_v[i];
            const half2* h2 = reinterpret_cast<const half2*>(&in_val);
            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                __nv_fp8_e4m3 q0(f2.x * s);
                __nv_fp8_e4m3 q1(f2.y * s);
                out_b[j * 2] = *reinterpret_cast<uint8_t*>(&q0);
                out_b[j * 2 + 1] = *reinterpret_cast<uint8_t*>(&q1);
            }
            dst_v[i] = *reinterpret_cast<uint2*>(out_b);
        }

        for (int64_t i = total_vec * 8 + idx; i < total; i += stride) {
            __nv_fp8_e4m3 q(__half2float(src[i]) * s);
            dst[i] = *reinterpret_cast<uint8_t*>(&q);
        }
    } else {
        int64_t K_vec = K / 8;
        int64_t total_blocks = T * K_vec;
        int64_t idx = (int64_t)blockDim.x * blockIdx.x + tid;
        int64_t stride = (int64_t)blockDim.x * gridDim.x;

        for (int64_t i = idx; i < total_blocks; i += stride) {
            int64_t t = i / K_vec;
            int64_t k_block = (i % K_vec) * 8;
            const uint4* in_ptr = reinterpret_cast<const uint4*>(src + t * ldx + k_block);
            uint2* out_ptr = reinterpret_cast<uint2*>(dst + t * K + k_block);

            uint4 in_val = *in_ptr;
            const half2* h2 = reinterpret_cast<const half2*>(&in_val);
            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                __nv_fp8_e4m3 q0(f2.x * s);
                __nv_fp8_e4m3 q1(f2.y * s);
                out_b[j * 2] = *reinterpret_cast<uint8_t*>(&q0);
                out_b[j * 2 + 1] = *reinterpret_cast<uint8_t*>(&q1);
            }
            *out_ptr = *reinterpret_cast<uint2*>(out_b);
        }

        int64_t rem = K - K_vec * 8;
        if (rem > 0) {
            for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
                for (int64_t k = K_vec * 8 + tid; k < K; k += blockDim.x) {
                    __nv_fp8_e4m3 q(__half2float(src[t * ldx + k]) * s);
                    dst[t * K + k] = *reinterpret_cast<uint8_t*>(&q);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) x16_per_token_quantize_e4m3_kernel(
    const half* __restrict__ src, uint8_t* __restrict__ dst,
    float* __restrict__ d_inv_scale_tok,
    int64_t T, int64_t K, int64_t ldx) {

    const int64_t t = (int64_t) blockIdx.x;
    if (t >= T) return;

    const int tid = threadIdx.x;
    const int wid = tid / 32;
    const int lane = tid % 32;

    const half* row_in = src + t * ldx;
    uint8_t* row_out = dst + t * K;
    const bool can_vec = ((reinterpret_cast<uintptr_t>(row_in) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(row_out) & 7u) == 0) &&
                         ((K & 7) == 0);

    uint4 reg_v0{}, reg_v1{};
    const bool reg_cached = can_vec && (K <= 4096);
    float local_max = 0.0f;
    if (reg_cached) {
        const int64_t K_vec = K / 8;
        const uint4* in_v = reinterpret_cast<const uint4*>(row_in);
        if (tid < K_vec) {
            reg_v0 = in_v[tid];
            const half2* h2 = reinterpret_cast<const half2*>(&reg_v0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
        if (tid + 256 < K_vec) {
            reg_v1 = in_v[tid + 256];
            const half2* h2 = reinterpret_cast<const half2*>(&reg_v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
    } else if (can_vec) {
        const int64_t K_vec = K / 8;
        const uint4* in_v = reinterpret_cast<const uint4*>(row_in);
        for (int64_t i = tid; i < K_vec; i += blockDim.x) {
            uint4 v = in_v[i];
            const half2* h2 = reinterpret_cast<const half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
    } else {
        for (int64_t k = tid; k < K; k += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(__half2float(row_in[k])));
        }
    }

    local_max = warpReduceMax(local_max);
    __shared__ float s_warp_max[8];
    if (lane == 0) s_warp_max[wid] = local_max;
    __syncthreads();

    __shared__ float s_scale;
    if (wid == 0) {
        float row_amax = (lane < (blockDim.x / 32)) ? s_warp_max[lane] : 0.0f;
        row_amax = warpReduceMax(row_amax);
        if (lane == 0) {
            const float inv_scale = (row_amax > 0.0f) ? fmaxf(row_amax * (1.0f / 448.0f), 1.0f / (448.0f * 512.0f)) : 0.0f;
            const float scale = (row_amax > 0.0f) ? (1.0f / inv_scale) : 0.0f;
            d_inv_scale_tok[t] = inv_scale;
            s_scale = scale;
        }
    }
    __syncthreads();

    const float scale = s_scale;
    if (reg_cached) {
        const int64_t K_vec = K / 8;
        uint2* out_v = reinterpret_cast<uint2*>(row_out);
        if (tid < K_vec) {
            const half2* h2 = reinterpret_cast<const half2*>(&reg_v0);
            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                __nv_fp8_e4m3 q0(f2.x * scale);
                __nv_fp8_e4m3 q1(f2.y * scale);
                out_b[j * 2] = *reinterpret_cast<uint8_t*>(&q0);
                out_b[j * 2 + 1] = *reinterpret_cast<uint8_t*>(&q1);
            }
            out_v[tid] = *reinterpret_cast<const uint2*>(out_b);
        }
        if (tid + 256 < K_vec) {
            const half2* h2 = reinterpret_cast<const half2*>(&reg_v1);
            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                __nv_fp8_e4m3 q0(f2.x * scale);
                __nv_fp8_e4m3 q1(f2.y * scale);
                out_b[j * 2] = *reinterpret_cast<uint8_t*>(&q0);
                out_b[j * 2 + 1] = *reinterpret_cast<uint8_t*>(&q1);
            }
            out_v[tid + 256] = *reinterpret_cast<const uint2*>(out_b);
        }
    } else if (can_vec) {
        const int64_t K_vec = K / 8;
        const uint4* in_v = reinterpret_cast<const uint4*>(row_in);
        uint2* out_v = reinterpret_cast<uint2*>(row_out);
        for (int64_t i = tid; i < K_vec; i += blockDim.x) {
            uint4 in_val = in_v[i];
            const half2* h2 = reinterpret_cast<const half2*>(&in_val);
            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                __nv_fp8_e4m3 q0(f2.x * scale);
                __nv_fp8_e4m3 q1(f2.y * scale);
                out_b[j * 2] = *reinterpret_cast<uint8_t*>(&q0);
                out_b[j * 2 + 1] = *reinterpret_cast<uint8_t*>(&q1);
            }
            out_v[i] = *reinterpret_cast<uint2*>(out_b);
        }
    } else {
        for (int64_t k = tid; k < K; k += blockDim.x) {
            __nv_fp8_e4m3 q(__half2float(row_in[k]) * scale);
            row_out[k] = *reinterpret_cast<uint8_t*>(&q);
        }
    }
}

// 1-pass per-row E4M3 weight quantize: 1 block (256 threads) per row n of W[N, K].
// Writes E4M3 row and per-row inverse scale d_inv_scale_w[n] = fmaxf(amax_n, 1e-8f) / 448.0f without global atomics.
__global__ void __launch_bounds__(256) w16_per_row_quantize_e4m3_kernel(
    const half* __restrict__ W, uint8_t* __restrict__ W8,
    float* __restrict__ d_inv_scale_w, int64_t N, int64_t K) {

    const int64_t n = (int64_t) blockIdx.x;
    if (n >= N) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const half* row_in = W + n * K;
    uint8_t* row_out = W8 + n * K;

    const bool can_vec = ((reinterpret_cast<uintptr_t>(row_in) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(row_out) & 7u) == 0) &&
                         ((K & 7) == 0);
    const bool reg_cached = can_vec && (K <= 4096);

    float local_max = 0.0f;
    uint4 reg_v0{}, reg_v1{};

    if (reg_cached) {
        const int64_t K_vec = K / 8;
        const uint4* in_v = reinterpret_cast<const uint4*>(row_in);
        if (tid < K_vec) {
            reg_v0 = in_v[tid];
            const half2* h2 = reinterpret_cast<const half2*>(&reg_v0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
        if (tid + 256 < K_vec) {
            reg_v1 = in_v[tid + 256];
            const half2* h2 = reinterpret_cast<const half2*>(&reg_v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
    } else if (can_vec) {
        const int64_t K_vec = K / 8;
        const uint4* in_v = reinterpret_cast<const uint4*>(row_in);
        for (int64_t i = tid; i < K_vec; i += blockDim.x) {
            const uint4 v = in_v[i];
            const half2* h2 = reinterpret_cast<const half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
    } else {
        for (int64_t k = tid; k < K; k += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(__half2float(row_in[k])));
        }
    }

    local_max = warpReduceMax(local_max);
    __shared__ float s_warp_max[8];
    if (lane == 0) s_warp_max[wid] = local_max;
    __syncthreads();

    __shared__ float s_scale;
    if (wid == 0) {
        float row_amax = (lane < (blockDim.x / 32)) ? s_warp_max[lane] : 0.0f;
        row_amax = warpReduceMax(row_amax);
        if (lane == 0) {
            const float safe_amax = fmaxf(row_amax, 1e-8f);
            const float inv_scale = safe_amax * (1.0f / 448.0f);
            const float scale = 448.0f / safe_amax;
            d_inv_scale_w[n] = inv_scale;
            s_scale = scale;
        }
    }
    __syncthreads();

    const float scale = s_scale;
    if (reg_cached) {
        const int64_t K_vec = K / 8;
        uint2* out_v = reinterpret_cast<uint2*>(row_out);
        if (tid < K_vec) {
            const half2* h2 = reinterpret_cast<const half2*>(&reg_v0);
            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                __nv_fp8_e4m3 q0(f2.x * scale);
                __nv_fp8_e4m3 q1(f2.y * scale);
                out_b[j * 2] = *reinterpret_cast<uint8_t*>(&q0);
                out_b[j * 2 + 1] = *reinterpret_cast<uint8_t*>(&q1);
            }
            out_v[tid] = *reinterpret_cast<const uint2*>(out_b);
        }
        if (tid + 256 < K_vec) {
            const half2* h2 = reinterpret_cast<const half2*>(&reg_v1);
            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                __nv_fp8_e4m3 q0(f2.x * scale);
                __nv_fp8_e4m3 q1(f2.y * scale);
                out_b[j * 2] = *reinterpret_cast<uint8_t*>(&q0);
                out_b[j * 2 + 1] = *reinterpret_cast<uint8_t*>(&q1);
            }
            out_v[tid + 256] = *reinterpret_cast<const uint2*>(out_b);
        }
    } else if (can_vec) {
        const int64_t K_vec = K / 8;
        const uint4* in_v = reinterpret_cast<const uint4*>(row_in);
        uint2* out_v = reinterpret_cast<uint2*>(row_out);
        for (int64_t i = tid; i < K_vec; i += blockDim.x) {
            const uint4 in_val = in_v[i];
            const half2* h2 = reinterpret_cast<const half2*>(&in_val);
            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __half22float2(h2[j]);
                __nv_fp8_e4m3 q0(f2.x * scale);
                __nv_fp8_e4m3 q1(f2.y * scale);
                out_b[j * 2] = *reinterpret_cast<uint8_t*>(&q0);
                out_b[j * 2 + 1] = *reinterpret_cast<uint8_t*>(&q1);
            }
            out_v[i] = *reinterpret_cast<uint2*>(out_b);
        }
    } else {
        for (int64_t k = tid; k < K; k += blockDim.x) {
            __nv_fp8_e4m3 q(__half2float(row_in[k]) * scale);
            row_out[k] = *reinterpret_cast<uint8_t*>(&q);
        }
    }
}

__global__ void __launch_bounds__(256) y32_per_token_scale_epilogue_kernel(
    float* __restrict__ Y, const float* __restrict__ d_inv_scale_tok,
    const float* __restrict__ d_inv_scale_w,
    int64_t T, int64_t N, int64_t ldy) {

    const int64_t t = (int64_t) blockIdx.x;
    if (t >= T) return;

    const float s = (d_inv_scale_tok != nullptr) ? d_inv_scale_tok[t] : 1.0f;
    float* row_y = Y + t * ldy;
    const bool can_vec = ((reinterpret_cast<uintptr_t>(row_y) & 15u) == 0) &&
                         (d_inv_scale_w == nullptr || (reinterpret_cast<uintptr_t>(d_inv_scale_w) & 15u) == 0) &&
                         ((N & 3) == 0);

    if (can_vec) {
        const int64_t N_vec = N / 4;
        float4* y_v = reinterpret_cast<float4*>(row_y);
        if (d_inv_scale_w != nullptr) {
            const float4* w_v = reinterpret_cast<const float4*>(d_inv_scale_w);
            for (int64_t i = threadIdx.x; i < N_vec; i += blockDim.x) {
                float4 v = y_v[i];
                const float4 w = w_v[i];
                v.x *= s * w.x;
                v.y *= s * w.y;
                v.z *= s * w.z;
                v.w *= s * w.w;
                y_v[i] = v;
            }
        } else {
            for (int64_t i = threadIdx.x; i < N_vec; i += blockDim.x) {
                float4 v = y_v[i];
                v.x *= s;
                v.y *= s;
                v.z *= s;
                v.w *= s;
                y_v[i] = v;
            }
        }
    } else if (d_inv_scale_w != nullptr) {
        for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
            row_y[n] *= s * d_inv_scale_w[n];
        }
    } else {
        for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
            row_y[n] *= s;
        }
    }
}

__global__ void __launch_bounds__(256) y32_per_token_accum_epilogue_kernel(
    float* __restrict__ Y, const float* __restrict__ y_tmp,
    const float* __restrict__ d_inv_scale_tok,
    const float* __restrict__ d_inv_scale_w,
    int64_t T, int64_t N, int64_t ldy, float beta) {

    const int64_t t = (int64_t) blockIdx.x;
    if (t >= T) return;

    const float s = (d_inv_scale_tok != nullptr) ? d_inv_scale_tok[t] : 1.0f;
    float* row_y = Y + t * ldy;
    const float* row_tmp = y_tmp + t * N;
    const bool can_vec = ((reinterpret_cast<uintptr_t>(row_y) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(row_tmp) & 15u) == 0) &&
                         (d_inv_scale_w == nullptr || (reinterpret_cast<uintptr_t>(d_inv_scale_w) & 15u) == 0) &&
                         ((N & 3) == 0);

    if (can_vec) {
        const int64_t N_vec = N / 4;
        float4* y_v = reinterpret_cast<float4*>(row_y);
        const float4* tmp_v = reinterpret_cast<const float4*>(row_tmp);
        if (d_inv_scale_w != nullptr) {
            const float4* w_v = reinterpret_cast<const float4*>(d_inv_scale_w);
            for (int64_t i = threadIdx.x; i < N_vec; i += blockDim.x) {
                float4 yv = y_v[i];
                const float4 tv = tmp_v[i];
                const float4 w = w_v[i];
                yv.x = beta * yv.x + tv.x * (s * w.x);
                yv.y = beta * yv.y + tv.y * (s * w.y);
                yv.z = beta * yv.z + tv.z * (s * w.z);
                yv.w = beta * yv.w + tv.w * (s * w.w);
                y_v[i] = yv;
            }
        } else {
            for (int64_t i = threadIdx.x; i < N_vec; i += blockDim.x) {
                float4 yv = y_v[i];
                const float4 tv = tmp_v[i];
                yv.x = beta * yv.x + tv.x * s;
                yv.y = beta * yv.y + tv.y * s;
                yv.z = beta * yv.z + tv.z * s;
                yv.w = beta * yv.w + tv.w * s;
                y_v[i] = yv;
            }
        }
    } else if (d_inv_scale_w != nullptr) {
        for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
            row_y[n] = beta * row_y[n] + row_tmp[n] * (s * d_inv_scale_w[n]);
        }
    } else {
        for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
            row_y[n] = beta * row_y[n] + row_tmp[n] * s;
        }
    }
}

__global__ void __launch_bounds__(256) y32_per_token_scale_copy_epilogue_kernel(
    float* __restrict__ Y, const float* __restrict__ y_tmp,
    const float* __restrict__ d_inv_scale_tok,
    const float* __restrict__ d_inv_scale_w,
    int64_t T, int64_t N, int64_t ldy) {

    const int64_t t = (int64_t) blockIdx.x;
    if (t >= T) return;

    const float s = (d_inv_scale_tok != nullptr) ? d_inv_scale_tok[t] : 1.0f;
    float* row_y = Y + t * ldy;
    const float* row_tmp = y_tmp + t * N;
    const bool can_vec = ((reinterpret_cast<uintptr_t>(row_y) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(row_tmp) & 15u) == 0) &&
                         (d_inv_scale_w == nullptr || (reinterpret_cast<uintptr_t>(d_inv_scale_w) & 15u) == 0) &&
                         ((N & 3) == 0);

    if (can_vec) {
        const int64_t N_vec = N / 4;
        float4* y_v = reinterpret_cast<float4*>(row_y);
        const float4* tmp_v = reinterpret_cast<const float4*>(row_tmp);
        if (d_inv_scale_w != nullptr) {
            const float4* w_v = reinterpret_cast<const float4*>(d_inv_scale_w);
            for (int64_t i = threadIdx.x; i < N_vec; i += blockDim.x) {
                const float4 tv = tmp_v[i];
                const float4 w = w_v[i];
                float4 yv;
                yv.x = tv.x * (s * w.x);
                yv.y = tv.y * (s * w.y);
                yv.z = tv.z * (s * w.z);
                yv.w = tv.w * (s * w.w);
                y_v[i] = yv;
            }
        } else {
            for (int64_t i = threadIdx.x; i < N_vec; i += blockDim.x) {
                const float4 tv = tmp_v[i];
                float4 yv;
                yv.x = tv.x * s;
                yv.y = tv.y * s;
                yv.z = tv.z * s;
                yv.w = tv.w * s;
                y_v[i] = yv;
            }
        }
    } else if (d_inv_scale_w != nullptr) {
        for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
            row_y[n] = row_tmp[n] * (s * d_inv_scale_w[n]);
        }
    } else {
        for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
            row_y[n] = row_tmp[n] * s;
        }
    }
}

__global__ void __launch_bounds__(256) y32_copy_or_accum_epilogue_kernel(
    float* __restrict__ Y, const float* __restrict__ y_tmp,
    int64_t T, int64_t N, int64_t ldy, float beta) {

    const int64_t t = (int64_t) blockIdx.x;
    if (t >= T) return;

    float* row_y = Y + t * ldy;
    const float* row_tmp = y_tmp + t * N;
    const bool can_vec = ((reinterpret_cast<uintptr_t>(row_y) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(row_tmp) & 15u) == 0) &&
                         ((N & 3) == 0);

    if (can_vec) {
        const int64_t N_vec = N / 4;
        float4* y_v = reinterpret_cast<float4*>(row_y);
        const float4* tmp_v = reinterpret_cast<const float4*>(row_tmp);
        if (beta == 0.0f) {
            for (int64_t i = threadIdx.x; i < N_vec; i += blockDim.x) {
                y_v[i] = tmp_v[i];
            }
        } else {
            for (int64_t i = threadIdx.x; i < N_vec; i += blockDim.x) {
                float4 yv = y_v[i];
                const float4 tv = tmp_v[i];
                yv.x = beta * yv.x + tv.x;
                yv.y = beta * yv.y + tv.y;
                yv.z = beta * yv.z + tv.z;
                yv.w = beta * yv.w + tv.w;
                y_v[i] = yv;
            }
        }
    } else {
        if (beta == 0.0f) {
            for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
                row_y[n] = row_tmp[n];
            }
        } else {
            for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
                row_y[n] = beta * row_y[n] + row_tmp[n];
            }
        }
    }
}

inline int64_t get_t_bucket(int64_t T) {
    static constexpr int64_t kBuckets[] = {16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096};
    for (int64_t b : kBuckets) {
        if (T <= b) return b;
    }
    return ((T + 1023) / 1024) * 1024;
}

inline int64_t pf_fp8_min_t() {
    const char* v = std::getenv("STRATA_PF_FP8_MIN_T");
    if (v != nullptr && v[0] != '\0') {
        const int64_t n = std::atoll(v);
        if (n >= 1) return n;
    }
    return 128;
}

bool env_is_1(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// A failed query counts as capture: do not time, and do not skip a quantize, inside a graph.
bool stream_capturing(void* stream) {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing((cudaStream_t) stream, &st) != cudaSuccess) return true;
    return st != cudaStreamCaptureStatusNone;
}

bool is_sticky_fatal_cuda_error(cudaError_t e) {
    switch (e) {
        case cudaErrorIllegalAddress:
        case cudaErrorLaunchFailure:
        case cudaErrorAssert:
        case cudaErrorHardwareStackError:
        case cudaErrorIllegalInstruction:
        case cudaErrorMisalignedAddress:
        case cudaErrorInvalidAddressSpace:
        case cudaErrorInvalidPc:
        case cudaErrorECCUncorrectable:
        case cudaErrorNvlinkUncorrectable:
            return true;
        default:
            return false;
    }
}


#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
__device__ __forceinline__ uint2 pack8_half_to_i8(const uint4& v, float inv) {
    const half2* h2 = reinterpret_cast<const half2*>(&v);
    const float2 f0 = __half22float2(h2[0]);
    const float2 f1 = __half22float2(h2[1]);
    const float2 f2 = __half22float2(h2[2]);
    const float2 f3 = __half22float2(h2[3]);
    const int q0 = max(-127, min(127, __float2int_rn(f0.x * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(f0.y * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(f1.x * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(f1.y * inv)));
    const int q4 = max(-127, min(127, __float2int_rn(f2.x * inv)));
    const int q5 = max(-127, min(127, __float2int_rn(f2.y * inv)));
    const int q6 = max(-127, min(127, __float2int_rn(f3.x * inv)));
    const int q7 = max(-127, min(127, __float2int_rn(f3.y * inv)));
    const uint32_t lo = (static_cast<uint32_t>(q0) & 0xFFu) |
                        ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                        ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                        ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    const uint32_t hi = (static_cast<uint32_t>(q4) & 0xFFu) |
                        ((static_cast<uint32_t>(q5) & 0xFFu) << 8) |
                        ((static_cast<uint32_t>(q6) & 0xFFu) << 16) |
                        ((static_cast<uint32_t>(q7) & 0xFFu) << 24);
    return make_uint2(lo, hi);
}

// Per-row symmetric INT8 quantizer for FP16 weights (R=N, ld=K) and FP16 activations (R=T, ld=ldx).
// Exact scale: d_scale[r] = max_abs / 127.0f; q = clamp(rint(x * 127.0f / max_abs), -127, 127).
__global__ void __launch_bounds__(256) f16_per_row_quantize_i8_kernel(
    const half* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ d_scale,
    int64_t R, int64_t K, int64_t ld) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= R) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const half* row_in = src + r * ld;
    int8_t* row_out = dst + r * K;
    const bool can_vec = ((reinterpret_cast<uintptr_t>(row_in) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(row_out) & 7u) == 0) &&
                         ((K & 7) == 0);
    const bool reg_cached = can_vec && (K <= 4096);

    uint4 reg_v0{}, reg_v1{};
    float local_max = 0.0f;
    if (reg_cached) {
        const int64_t K_vec = K / 8;
        const uint4* in_v = reinterpret_cast<const uint4*>(row_in);
        if (tid < K_vec) {
            reg_v0 = in_v[tid];
            const half2* h2 = reinterpret_cast<const half2*>(&reg_v0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
        if (tid + 256 < K_vec) {
            reg_v1 = in_v[tid + 256];
            const half2* h2 = reinterpret_cast<const half2*>(&reg_v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
    } else if (can_vec) {
        const int64_t K_vec = K / 8;
        const uint4* in_v = reinterpret_cast<const uint4*>(row_in);
        for (int64_t i = tid; i < K_vec; i += blockDim.x) {
            const uint4 v = in_v[i];
            const half2* h2 = reinterpret_cast<const half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
    } else {
        for (int64_t k = tid; k < K; k += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(__half2float(row_in[k])));
        }
    }

    local_max = warpReduceMax(local_max);
    __shared__ float s_warp_max[8];
    __shared__ float s_inv;
    if (lane == 0) s_warp_max[wid] = local_max;
    __syncthreads();

    if (wid == 0) {
        float row_max = (lane < 8) ? s_warp_max[lane] : 0.0f;
        row_max = warpReduceMax(row_max);
        if (lane == 0) {
            d_scale[r] = row_max * (1.0f / 127.0f);
            s_inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    if (reg_cached) {
        const int64_t K_vec = K / 8;
        uint2* out_v = reinterpret_cast<uint2*>(row_out);
        if (tid < K_vec) out_v[tid] = pack8_half_to_i8(reg_v0, inv);
        if (tid + 256 < K_vec) out_v[tid + 256] = pack8_half_to_i8(reg_v1, inv);
    } else if (can_vec) {
        const int64_t K_vec = K / 8;
        const uint4* in_v = reinterpret_cast<const uint4*>(row_in);
        uint2* out_v = reinterpret_cast<uint2*>(row_out);
        for (int64_t i = tid; i < K_vec; i += blockDim.x) {
            out_v[i] = pack8_half_to_i8(in_v[i], inv);
        }
    } else {
        for (int64_t k = tid; k < K; k += blockDim.x) {
            const int q = max(-127, min(127, __float2int_rn(__half2float(row_in[k]) * inv)));
            row_out[k] = static_cast<int8_t>(q);
        }
    }
}

// Per-K_GRP=256 head-grouped symmetric INT8 quantizer for FP16 weights (R=N, ld=K) and activations (R=T, ld=ldx).
// 1 warp per 256-element group (32 lanes x 8 halfs = 1 uint4/lane): single-pass register-cached, 0 SMEM, 0 spills.
// Writes group-major scales d_scale[grp * eff_scale_ld + scale_r0 + r] for coalesced warp loads in
// i8_gemm_kgrp256_fused_scale_epilogue_kernel (default scale_ld=0 -> R, scale_r0=0).
__global__ void __launch_bounds__(256) f16_per_kgrp256_quantize_i8_kernel(
    const half* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ d_scale,
    int64_t R, int64_t K, int64_t ld, int64_t scale_ld = 0, int64_t scale_r0 = 0) {
    const int64_t n_grp = K >> 8;
    const int64_t eff_sld = (scale_ld > 0) ? scale_ld : R;
    const int64_t wg = (static_cast<int64_t>(blockIdx.x) << 3) + static_cast<int64_t>(threadIdx.x >> 5);
    if (wg >= R * n_grp) return;

    const int lane = threadIdx.x & 31;
    const int64_t r = wg / n_grp;
    const int64_t g = wg - r * n_grp;
    const half* grp_in = src + r * ld + (g << 8);
    int8_t* grp_out = dst + r * K + (g << 8);

    const bool can_vec = ((reinterpret_cast<uintptr_t>(grp_in) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(grp_out) & 7u) == 0);
    if (can_vec) {
        const uint4 v = reinterpret_cast<const uint4*>(grp_in)[lane];
        const half2* h2 = reinterpret_cast<const half2*>(&v);
        float local_max = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __half22float2(h2[j]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        }
        const float gmax = warpReduceMax(local_max);
        const float inv = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
        if (lane == 0) d_scale[g * eff_sld + scale_r0 + r] = gmax * (1.0f / 127.0f);
        reinterpret_cast<uint2*>(grp_out)[lane] = pack8_half_to_i8(v, inv);
    } else {
        const int base = lane << 3;
        const float f0 = __half2float(grp_in[base + 0]);
        const float f1 = __half2float(grp_in[base + 1]);
        const float f2 = __half2float(grp_in[base + 2]);
        const float f3 = __half2float(grp_in[base + 3]);
        const float f4 = __half2float(grp_in[base + 4]);
        const float f5 = __half2float(grp_in[base + 5]);
        const float f6 = __half2float(grp_in[base + 6]);
        const float f7 = __half2float(grp_in[base + 7]);
        float local_max = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                                fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        const float gmax = warpReduceMax(local_max);
        const float inv = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
        if (lane == 0) d_scale[g * eff_sld + scale_r0 + r] = gmax * (1.0f / 127.0f);
        grp_out[base + 0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0 * inv))));
        grp_out[base + 1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1 * inv))));
        grp_out[base + 2] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2 * inv))));
        grp_out[base + 3] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f3 * inv))));
        grp_out[base + 4] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f4 * inv))));
        grp_out[base + 5] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f5 * inv))));
        grp_out[base + 6] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f6 * inv))));
        grp_out[base + 7] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f7 * inv))));
    }
}

__device__ __forceinline__ uint2 pack8_bf16_to_i8(uint4 v, float inv) {
    const int q0 = max(-127, min(127, __float2int_rn(__uint_as_float(v.x << 16) * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(__uint_as_float(v.x & 0xffff0000u) * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(__uint_as_float(v.y << 16) * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(__uint_as_float(v.y & 0xffff0000u) * inv)));
    const int q4 = max(-127, min(127, __float2int_rn(__uint_as_float(v.z << 16) * inv)));
    const int q5 = max(-127, min(127, __float2int_rn(__uint_as_float(v.z & 0xffff0000u) * inv)));
    const int q6 = max(-127, min(127, __float2int_rn(__uint_as_float(v.w << 16) * inv)));
    const int q7 = max(-127, min(127, __float2int_rn(__uint_as_float(v.w & 0xffff0000u) * inv)));
    const uint32_t lo = (static_cast<uint32_t>(q0) & 0xffu) |
                        ((static_cast<uint32_t>(q1) & 0xffu) << 8) |
                        ((static_cast<uint32_t>(q2) & 0xffu) << 16) |
                        ((static_cast<uint32_t>(q3) & 0xffu) << 24);
    const uint32_t hi = (static_cast<uint32_t>(q4) & 0xffu) |
                        ((static_cast<uint32_t>(q5) & 0xffu) << 8) |
                        ((static_cast<uint32_t>(q6) & 0xffu) << 16) |
                        ((static_cast<uint32_t>(q7) & 0xffu) << 24);
    return make_uint2(lo, hi);
}

// Per-K_GRP=64 symmetric INT8 quantizer for BF16 HC weights (hc_down) and activations (xn16 fallback).
// 8 lanes (1/4 warp) per 64-elem group (32 groups/block), group-major d_scale[g * eff_sld + r], 0 SMEM, 0 spills.
__global__ void __launch_bounds__(256) bf16_per_kgrp64_quantize_i8_kernel(
    const uint16_t* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ d_scale,
    int64_t R, int64_t K, int64_t ld, int64_t scale_ld = 0) {
    const int64_t n_grp = K >> 6;
    const int64_t eff_sld = (scale_ld > 0) ? scale_ld : R;
    const int64_t sg = (static_cast<int64_t>(blockIdx.x) << 5) + static_cast<int64_t>(threadIdx.x >> 3);
    if (sg >= R * n_grp) return;

    const int slane = threadIdx.x & 7;
    const unsigned smask = 0xffu << (threadIdx.x & 24);
    const int64_t r = sg / n_grp;
    const int64_t g = sg - r * n_grp;
    const uint16_t* grp_in = src + r * ld + (g << 6);
    int8_t* grp_out = dst + r * K + (g << 6);

    const bool can_vec = ((reinterpret_cast<uintptr_t>(grp_in) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(grp_out) & 7u) == 0);
    if (can_vec) {
        const uint4 v = reinterpret_cast<const uint4*>(grp_in)[slane];
        float gmax = fmaxf(
            fmaxf(fmaxf(fabsf(__uint_as_float(v.x << 16)), fabsf(__uint_as_float(v.x & 0xffff0000u))),
                  fmaxf(fabsf(__uint_as_float(v.y << 16)), fabsf(__uint_as_float(v.y & 0xffff0000u)))),
            fmaxf(fmaxf(fabsf(__uint_as_float(v.z << 16)), fabsf(__uint_as_float(v.z & 0xffff0000u))),
                  fmaxf(fabsf(__uint_as_float(v.w << 16)), fabsf(__uint_as_float(v.w & 0xffff0000u)))));
        gmax = fmaxf(gmax, __shfl_xor_sync(smask, gmax, 4));
        gmax = fmaxf(gmax, __shfl_xor_sync(smask, gmax, 2));
        gmax = fmaxf(gmax, __shfl_xor_sync(smask, gmax, 1));
        const float inv = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
        if (slane == 0) d_scale[g * eff_sld + r] = gmax * (1.0f / 127.0f);
        reinterpret_cast<uint2*>(grp_out)[slane] = pack8_bf16_to_i8(v, inv);
    } else {
        const int base = slane << 3;
        const float f0 = __uint_as_float(static_cast<uint32_t>(grp_in[base + 0]) << 16);
        const float f1 = __uint_as_float(static_cast<uint32_t>(grp_in[base + 1]) << 16);
        const float f2 = __uint_as_float(static_cast<uint32_t>(grp_in[base + 2]) << 16);
        const float f3 = __uint_as_float(static_cast<uint32_t>(grp_in[base + 3]) << 16);
        const float f4 = __uint_as_float(static_cast<uint32_t>(grp_in[base + 4]) << 16);
        const float f5 = __uint_as_float(static_cast<uint32_t>(grp_in[base + 5]) << 16);
        const float f6 = __uint_as_float(static_cast<uint32_t>(grp_in[base + 6]) << 16);
        const float f7 = __uint_as_float(static_cast<uint32_t>(grp_in[base + 7]) << 16);
        float gmax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                           fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        gmax = fmaxf(gmax, __shfl_xor_sync(smask, gmax, 4));
        gmax = fmaxf(gmax, __shfl_xor_sync(smask, gmax, 2));
        gmax = fmaxf(gmax, __shfl_xor_sync(smask, gmax, 1));
        const float inv = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
        if (slane == 0) d_scale[g * eff_sld + r] = gmax * (1.0f / 127.0f);
        grp_out[base + 0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0 * inv))));
        grp_out[base + 1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1 * inv))));
        grp_out[base + 2] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2 * inv))));
        grp_out[base + 3] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f3 * inv))));
        grp_out[base + 4] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f4 * inv))));
        grp_out[base + 5] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f5 * inv))));
        grp_out[base + 6] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f6 * inv))));
        grp_out[base + 7] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f7 * inv))));
    }
}

// Fast 1-warp-per-row symmetric INT8 quantizer for K=256 BF16 hc_up weights [R, 256], 0 SMEM, 0 spills.
__global__ void __launch_bounds__(256) bf16_per_row256_quantize_i8_kernel(
    const uint16_t* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ d_scale, int64_t R) {
    const int64_t r = (static_cast<int64_t>(blockIdx.x) << 3) + static_cast<int64_t>(threadIdx.x >> 5);
    if (r >= R) return;
    const int lane = threadIdx.x & 31;
    const uint16_t* row_in = src + r * 256;
    int8_t* row_out = dst + r * 256;
    const bool can_vec = ((reinterpret_cast<uintptr_t>(row_in) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(row_out) & 7u) == 0);
    if (can_vec) {
        const uint4 v = reinterpret_cast<const uint4*>(row_in)[lane];
        float local_max = fmaxf(
            fmaxf(fmaxf(fabsf(__uint_as_float(v.x << 16)), fabsf(__uint_as_float(v.x & 0xffff0000u))),
                  fmaxf(fabsf(__uint_as_float(v.y << 16)), fabsf(__uint_as_float(v.y & 0xffff0000u)))),
            fmaxf(fmaxf(fabsf(__uint_as_float(v.z << 16)), fabsf(__uint_as_float(v.z & 0xffff0000u))),
                  fmaxf(fabsf(__uint_as_float(v.w << 16)), fabsf(__uint_as_float(v.w & 0xffff0000u)))));
        const float rmax = warpReduceMax(local_max);
        const float inv = (rmax > 1e-30f) ? (127.0f / rmax) : 0.0f;
        if (lane == 0) d_scale[r] = rmax * (1.0f / 127.0f);
        reinterpret_cast<uint2*>(row_out)[lane] = pack8_bf16_to_i8(v, inv);
    } else {
        const int base = lane << 3;
        const float f0 = __uint_as_float(static_cast<uint32_t>(row_in[base + 0]) << 16);
        const float f1 = __uint_as_float(static_cast<uint32_t>(row_in[base + 1]) << 16);
        const float f2 = __uint_as_float(static_cast<uint32_t>(row_in[base + 2]) << 16);
        const float f3 = __uint_as_float(static_cast<uint32_t>(row_in[base + 3]) << 16);
        const float f4 = __uint_as_float(static_cast<uint32_t>(row_in[base + 4]) << 16);
        const float f5 = __uint_as_float(static_cast<uint32_t>(row_in[base + 5]) << 16);
        const float f6 = __uint_as_float(static_cast<uint32_t>(row_in[base + 6]) << 16);
        const float f7 = __uint_as_float(static_cast<uint32_t>(row_in[base + 7]) << 16);
        float local_max = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                                fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        const float rmax = warpReduceMax(local_max);
        const float inv = (rmax > 1e-30f) ? (127.0f / rmax) : 0.0f;
        if (lane == 0) d_scale[r] = rmax * (1.0f / 127.0f);
        row_out[base + 0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0 * inv))));
        row_out[base + 1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1 * inv))));
        row_out[base + 2] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2 * inv))));
        row_out[base + 3] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f3 * inv))));
        row_out[base + 4] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f4 * inv))));
        row_out[base + 5] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f5 * inv))));
        row_out[base + 6] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f6 * inv))));
        row_out[base + 7] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f7 * inv))));
    }
}

// General per-row symmetric INT8 quantizer for BF16 weights [R, K].
__global__ void __launch_bounds__(256) bf16_per_row_quantize_i8_kernel(
    const uint16_t* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ d_scale,
    int64_t R, int64_t K, int64_t ld) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= R) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* row_in = src + r * ld;
    int8_t* row_out = dst + r * K;
    float local_max = 0.0f;
    for (int64_t k = tid; k < K; k += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__uint_as_float(static_cast<uint32_t>(row_in[k]) << 16)));
    }
    local_max = warpReduceMax(local_max);
    __shared__ float s_warp_max[8];
    __shared__ float s_inv;
    if (lane == 0) s_warp_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float row_max = (lane < 8) ? s_warp_max[lane] : 0.0f;
        row_max = warpReduceMax(row_max);
        if (lane == 0) {
            d_scale[r] = row_max * (1.0f / 127.0f);
            s_inv = (row_max > 1e-30f) ? (127.0f / row_max) : 0.0f;
        }
    }
    __syncthreads();
    const float inv = s_inv;
    for (int64_t k = tid; k < K; k += blockDim.x) {
        const float f = __uint_as_float(static_cast<uint32_t>(row_in[k]) << 16);
        row_out[k] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f * inv))));
    }
}

// Per-K_GRP=128 single-head symmetric INT8 quantizer for FP16 weights (R=N, ld=K) and activations (R=T, ld=ldx).
// 16 lanes per 128-element group (2 groups/warp, 16 groups/CTA): single-pass register-cached, 0 SMEM, 0 spills.
// Uses warp-convergent 16-lane half-warp XOR max-reduce (no divergent early return before __shfl_xor_sync).
// Writes group-major scales d_scale[grp * eff_scale_ld + scale_r0 + r] for coalesced cp.async loads in
// i8_gemm_kgrp128_fused_scale_epilogue_kernel (default scale_ld=0 -> R, scale_r0=0).
__global__ void __launch_bounds__(256) f16_per_kgrp128_quantize_i8_kernel(
    const half* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ d_scale,
    int64_t R, int64_t K, int64_t ld, int64_t scale_ld = 0, int64_t scale_r0 = 0) {
    const int64_t n_grp = K >> 7;
    const int64_t total_grps = R * n_grp;
    const int64_t eff_sld = (scale_ld > 0) ? scale_ld : R;
    const int64_t grp_id = (static_cast<int64_t>(blockIdx.x) << 4) + static_cast<int64_t>(threadIdx.x >> 4);
    const int sub = threadIdx.x & 15;
    const bool active = grp_id < total_grps;

    int64_t r = 0, g = 0;
    const half* grp_in = nullptr;
    int8_t* grp_out = nullptr;
    bool can_vec = false;
    uint4 v_vec{};
    float f_sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float local_max = 0.0f;

    if (active) {
        r = grp_id / n_grp;
        g = grp_id - r * n_grp;
        grp_in = src + r * ld + (g << 7);
        grp_out = dst + r * K + (g << 7);
        can_vec = ((reinterpret_cast<uintptr_t>(grp_in) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(grp_out) & 7u) == 0u);
        if (can_vec) {
            v_vec = reinterpret_cast<const uint4*>(grp_in)[sub];
            const half2* h2 = reinterpret_cast<const half2*>(&v_vec);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        } else {
            const int base = sub << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                f_sc[j] = __half2float(grp_in[base + j]);
                local_max = fmaxf(local_max, fabsf(f_sc[j]));
            }
        }
    }

    // 16-lane half-warp isolated reduction (XOR 1, 2, 4, 8 never cross 16-lane group boundaries).
    float gmax = local_max;
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 1));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 4));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 8));

    if (!active) return;

    const float inv = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
    if (sub == 0) {
        d_scale[g * eff_sld + scale_r0 + r] = gmax * (1.0f / 127.0f);
    }
    if (can_vec) {
        reinterpret_cast<uint2*>(grp_out)[sub] = pack8_half_to_i8(v_vec, inv);
    } else {
        const int base = sub << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            grp_out[base + j] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f_sc[j] * inv))));
        }
    }
}

// Per-K_GRP=32 symmetric INT8 quantizer for FP16 weights (R=N, ld=K) and activations (R=T, ld=ldx).
// 4 lanes per 32-element group (8 groups/warp, 64 groups/CTA): single-pass register-cached, 0 SMEM, 0 spills.
// Uses warp-convergent 4-lane XOR max-reduce (no divergent early return before __shfl_xor_sync).
// Writes group-major scales d_scale[grp * eff_scale_ld + scale_r0 + r] for coalesced async loads in
// i8_gemm_kgrp32_fused_scale_epilogue_kernel (default scale_ld=0 -> R, scale_r0=0).
__global__ void __launch_bounds__(256) f16_per_kgrp32_quantize_i8_kernel(
    const half* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ d_scale,
    int64_t R, int64_t K, int64_t ld, int64_t scale_ld = 0, int64_t scale_r0 = 0) {
    const int64_t n_grp = K >> 5;
    const int64_t total_grps = R * n_grp;
    const int64_t eff_sld = (scale_ld > 0) ? scale_ld : R;
    const int64_t grp_id = (static_cast<int64_t>(blockIdx.x) << 6) + static_cast<int64_t>(threadIdx.x >> 2);
    const int sub = threadIdx.x & 3;
    const bool active = grp_id < total_grps;

    int64_t r = 0, g = 0;
    const half* grp_in = nullptr;
    int8_t* grp_out = nullptr;
    bool can_vec = false;
    uint4 v_vec{};
    float f_sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float local_max = 0.0f;

    if (active) {
        r = grp_id / n_grp;
        g = grp_id - r * n_grp;
        grp_in = src + r * ld + (g << 5);
        grp_out = dst + r * K + (g << 5);
        can_vec = ((reinterpret_cast<uintptr_t>(grp_in) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(grp_out) & 7u) == 0u);
        if (can_vec) {
            v_vec = reinterpret_cast<const uint4*>(grp_in)[sub];
            const half2* h2 = reinterpret_cast<const half2*>(&v_vec);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        } else {
            const int base = sub << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                f_sc[j] = __half2float(grp_in[base + j]);
                local_max = fmaxf(local_max, fabsf(f_sc[j]));
            }
        }
    }

    // 4-lane quad-isolated reduction (XOR 1 and 2 never cross 4-lane group boundaries; all 32 lanes converge).
    float gmax = local_max;
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 1));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));

    if (!active) return;

    const float inv = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
    if (sub == 0) {
        d_scale[g * eff_sld + scale_r0 + r] = gmax * (1.0f / 127.0f);
    }
    if (can_vec) {
        reinterpret_cast<uint2*>(grp_out)[sub] = pack8_half_to_i8(v_vec, inv);
    } else {
        const int base = sub << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            grp_out[base + j] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f_sc[j] * inv))));
        }
    }
}

// Direct zero-loss unpack of native GGML Q8_0 (type 8: 34 B/block = {fp16 d, int8_t qs[32]}) into
// contiguous row-major int8_t dst[R, K] + group-major FP32 d_scale[K/32, eff_sld].
// Preserves exact signed d (including d < 0) and exact int8 qs[-128..127] with 0 re-quantization error.
// 4 lanes per 32-element Q8_0 block (64 blocks/CTA): coalesced uint2 stores, alignment-safe loads, 0 spills.
__global__ void __launch_bounds__(256) q8_0_unpack_kgrp32_kernel(
    const uint8_t* __restrict__ src_q8, int8_t* __restrict__ dst, float* __restrict__ d_scale,
    int64_t R, int64_t K, int64_t scale_ld = 0, int64_t scale_r0 = 0) {
    const int64_t n_grp = K >> 5;
    const int64_t blk_id = (static_cast<int64_t>(blockIdx.x) << 6) + static_cast<int64_t>(threadIdx.x >> 2);
    if (blk_id >= R * n_grp) return;

    const int sub = threadIdx.x & 3;
    const int64_t r = blk_id / n_grp;
    const int64_t g = blk_id - r * n_grp;
    const int64_t eff_sld = (scale_ld > 0) ? scale_ld : R;
    const uint8_t* blk = src_q8 + blk_id * 34ll;
    int8_t* grp_out = dst + r * K + (g << 5);

    const bool aligned2 = ((reinterpret_cast<uintptr_t>(src_q8) & 1u) == 0u);
    if (sub == 0) {
        uint16_t dh = 0;
        if (aligned2) {
            dh = *reinterpret_cast<const uint16_t*>(blk);
        } else {
            dh = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        }
        d_scale[g * eff_sld + scale_r0 + r] = __half2float(__ushort_as_half(dh));
    }

    const uint8_t* qp = blk + 2 + (sub << 3);
    uint32_t lo = 0, hi = 0;
    if (aligned2) {
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(qp);
        lo = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);
        hi = static_cast<uint32_t>(q16[2]) | (static_cast<uint32_t>(q16[3]) << 16);
    } else {
        lo = static_cast<uint32_t>(qp[0]) | (static_cast<uint32_t>(qp[1]) << 8) |
             (static_cast<uint32_t>(qp[2]) << 16) | (static_cast<uint32_t>(qp[3]) << 24);
        hi = static_cast<uint32_t>(qp[4]) | (static_cast<uint32_t>(qp[5]) << 8) |
             (static_cast<uint32_t>(qp[6]) << 16) | (static_cast<uint32_t>(qp[7]) << 24);
    }

    if ((reinterpret_cast<uintptr_t>(grp_out) & 7u) == 0u) {
        reinterpret_cast<uint2*>(grp_out)[sub] = make_uint2(lo, hi);
    } else {
        const int base = sub << 3;
#pragma unroll
        for (int j = 0; j < 4; ++j) grp_out[base + j] = static_cast<int8_t>((lo >> (j * 8)) & 0xFFu);
#pragma unroll
        for (int j = 0; j < 4; ++j) grp_out[base + 4 + j] = static_cast<int8_t>((hi >> (j * 8)) & 0xFFu);
    }
}

// In-place INT32 accumulator -> FP32 output epilogue: Y[t, n] = float(acc_i32[t, n]) * (s_x[t] * s_w[n]).
__global__ void __launch_bounds__(256) y_i32_to_f32_scale_inplace_kernel(
    float* __restrict__ Y, const float* __restrict__ d_sx, const float* __restrict__ d_sw,
    int64_t T, int64_t N, int64_t ldy) {
    const int64_t t = (int64_t) blockIdx.x;
    if (t >= T) return;

    const float sx = d_sx[t];
    float* row_y = Y + t * ldy;
    const bool can_vec = ((reinterpret_cast<uintptr_t>(row_y) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(d_sw) & 15u) == 0) &&
                         ((N & 3) == 0);
    if (can_vec) {
        const int64_t N_vec = N / 4;
        const int4* acc_v = reinterpret_cast<const int4*>(row_y);
        const float4* sw_v = reinterpret_cast<const float4*>(d_sw);
        float4* y_v = reinterpret_cast<float4*>(row_y);
        for (int64_t i = threadIdx.x; i < N_vec; i += blockDim.x) {
            const int4 iv = acc_v[i];
            const float4 w = sw_v[i];
            float4 ov;
            ov.x = static_cast<float>(iv.x) * (sx * w.x);
            ov.y = static_cast<float>(iv.y) * (sx * w.y);
            ov.z = static_cast<float>(iv.z) * (sx * w.z);
            ov.w = static_cast<float>(iv.w) * (sx * w.w);
            y_v[i] = ov;
        }
    } else {
        int32_t* row_acc = reinterpret_cast<int32_t*>(row_y);
        for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
            row_y[n] = static_cast<float>(row_acc[n]) * (sx * d_sw[n]);
        }
    }
}

// Staged INT32 accumulator (stride N in y_tmp) -> FP32 output (stride ldy), supporting beta == 0 and beta != 0.
__global__ void __launch_bounds__(256) y_i32_to_f32_scale_copy_accum_kernel(
    float* __restrict__ Y, const int32_t* __restrict__ acc_tmp,
    const float* __restrict__ d_sx, const float* __restrict__ d_sw,
    int64_t T, int64_t N, int64_t ldy, float beta) {
    const int64_t t = (int64_t) blockIdx.x;
    if (t >= T) return;

    const float sx = d_sx[t];
    float* row_y = Y + t * ldy;
    const int32_t* row_acc = acc_tmp + t * N;
    const bool can_vec = ((reinterpret_cast<uintptr_t>(row_y) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(row_acc) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(d_sw) & 15u) == 0) &&
                         ((N & 3) == 0);
    if (can_vec) {
        const int64_t N_vec = N / 4;
        const int4* acc_v = reinterpret_cast<const int4*>(row_acc);
        const float4* sw_v = reinterpret_cast<const float4*>(d_sw);
        float4* y_v = reinterpret_cast<float4*>(row_y);
        if (beta == 0.0f) {
            for (int64_t i = threadIdx.x; i < N_vec; i += blockDim.x) {
                const int4 iv = acc_v[i];
                const float4 w = sw_v[i];
                float4 ov;
                ov.x = static_cast<float>(iv.x) * (sx * w.x);
                ov.y = static_cast<float>(iv.y) * (sx * w.y);
                ov.z = static_cast<float>(iv.z) * (sx * w.z);
                ov.w = static_cast<float>(iv.w) * (sx * w.w);
                y_v[i] = ov;
            }
        } else {
            for (int64_t i = threadIdx.x; i < N_vec; i += blockDim.x) {
                const int4 iv = acc_v[i];
                const float4 w = sw_v[i];
                float4 yv = y_v[i];
                yv.x = beta * yv.x + static_cast<float>(iv.x) * (sx * w.x);
                yv.y = beta * yv.y + static_cast<float>(iv.y) * (sx * w.y);
                yv.z = beta * yv.z + static_cast<float>(iv.z) * (sx * w.z);
                yv.w = beta * yv.w + static_cast<float>(iv.w) * (sx * w.w);
                y_v[i] = yv;
            }
        }
    } else if (beta == 0.0f) {
        for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
            row_y[n] = static_cast<float>(row_acc[n]) * (sx * d_sw[n]);
        }
    } else {
        for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
            row_y[n] = beta * row_y[n] + static_cast<float>(row_acc[n]) * (sx * d_sw[n]);
        }
    }
}

// Opt-in (STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE=1, default 0):
// Ampere/Ada (sm_80+) cp.async + XOR-swizzled ldmatrix + mma.m16n8k32 INT8 Tensor Core GEMM
// with fused per-row/per-col FP32 scale epilogue:
//   Y[t, n] = (beta == 0 ? 0 : beta * Y[t, n]) + float(acc_i32[t, n]) * (d_sx[t] * d_sw[n]).
// Eliminates the standalone INT32->FP32 scale DRAM read/write pass and temp staging buffer.
__device__ __forceinline__ uint32_t i8_smem_swizzle_off(int row, int chunk16) {
    const int sw_chunk = chunk16 ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row << 6) | (sw_chunk << 4));
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA, bool OUT_BF16 = false>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
i8_gemm_fused_scale_epilogue_kernel(
    const int8_t* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ d_sx,
    const float* __restrict__ d_sw,
    void* __restrict__ Y_raw,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK = 64;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int WM_TILES = WARP_M / 16;
    constexpr int WN_TILES = WARP_N / 8;
    constexpr int WN_PAIRS = WN_TILES / 2;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int B_ITERS = (BN * 4) / NT;
    constexpr int ROW_STRIDE = NT >> 2;
    constexpr uint32_t STAGE_A_BYTES = static_cast<uint32_t>(BM * BK);
    constexpr uint32_t STAGE_B_BYTES = static_cast<uint32_t>(BN * BK);
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES;

    static_assert(WARP_M % 16 == 0 && WARP_N % 16 == 0, "warp tile dims must align to m16n16");
    static_assert((BM * 4) % NT == 0 && (BN * 4) % NT == 0, "cp.async load chunks must divide NT");
    static_assert(STAGES >= 3, "pipeline assumes at least 3 stages");

    const int64_t grid_m = (T + BM - 1) / BM;
    const int64_t grid_n = (N + BN - 1) / BN;
    const int64_t linear_id = static_cast<int64_t>(blockIdx.x);
    if (linear_id >= grid_m * grid_n) return;

    // Group-M=8 L2 CTA swizzle so adjacent M-tiles share weight tiles in L2.
    constexpr int64_t kGroupM = 8;
    const int64_t group_tiles = kGroupM * grid_n;
    const int64_t group_id = linear_id / group_tiles;
    const int64_t first_m = group_id * kGroupM;
    const int64_t rem_m = grid_m - first_m;
    const int64_t group_m_size = rem_m < kGroupM ? rem_m : kGroupM;
    const int64_t rem = linear_id - group_id * group_tiles;
    const int64_t tile_n = rem / group_m_size;
    const int64_t tile_m = first_m + (rem - tile_n * group_m_size);
    const int64_t m0 = tile_m * BM;
    const int64_t n0 = tile_n * BN;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id / WN;
    const int warp_n = warp_id % WN;
    const int warp_m0 = warp_m * WARP_M;
    const int warp_n0 = warp_n * WARP_N;

    const int ld_row0 = tid >> 2;
    const int ld_chunk = tid & 3;
    const int a_lane_row = lane & 15;
    const int a_lane_c = (lane >> 4) & 1;
    const int b_lane_row = ((lane >> 4) << 3) | (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;

    int32_t acc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
            acc[mi][ni][2] = 0;
            acc[mi][ni][3] = 0;
        }
    }

    const int64_t kbt = (K + BK - 1) / BK;

    auto issue_stage = [&](int64_t kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const int64_t gk = kb * BK + (static_cast<int64_t>(ld_chunk) << 4);
        const bool k_ok = gk < K;
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int64_t gr = m0 + r;
            const bool ok = k_ok && (gr < T);
            const int8_t* src = ok ? (X + static_cast<size_t>(gr) * static_cast<size_t>(K) + static_cast<size_t>(gk)) : X;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_a + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int64_t gr = n0 + r;
            const bool ok = k_ok && (gr < N);
            const int8_t* src = ok ? (W + static_cast<size_t>(gr) * static_cast<size_t>(K) + static_cast<size_t>(gk)) : W;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_b + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
    };

    // Prologue: fill STAGES - 1 slots (always STAGES - 1 committed groups).
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (static_cast<int64_t>(s) < kbt) {
            issue_stage(static_cast<int64_t>(s), s);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

#pragma unroll 1
    for (int64_t kb = 0; kb < kbt; ++kb) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
        __syncthreads();

        const int cur_stage = static_cast<int>(kb % STAGES);
        const int64_t next_kb = kb + (STAGES - 1);
        if (next_kb < kbt) {
            issue_stage(next_kb, static_cast<int>(next_kb % STAGES));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        const uint32_t stage_a = smem_base + static_cast<uint32_t>(cur_stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[WM_TILES][4];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r = warp_m0 + mi * 16 + a_lane_row;
                const uint32_t addr = stage_a + i8_smem_swizzle_off(r, (ks << 1) | a_lane_c);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a_frag[mi][0]), "=r"(a_frag[mi][1]), "=r"(a_frag[mi][2]), "=r"(a_frag[mi][3])
                    : "r"(addr));
            }

            // Double-buffer B pairs across np to overlap ldmatrix.x4 latency with IMMA issue.
            uint32_t b_buf[2][4];
            {
                const int r0 = warp_n0 + b_lane_row;
                const uint32_t addr0 = stage_b + i8_smem_swizzle_off(r0, (ks << 1) | b_lane_c);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(b_buf[0][0]), "=r"(b_buf[0][1]), "=r"(b_buf[0][2]), "=r"(b_buf[0][3])
                    : "r"(addr0));
            }

#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                const int cur_b = np & 1;
                if (np + 1 < WN_PAIRS) {
                    const int r_next = warp_n0 + (np + 1) * 16 + b_lane_row;
                    const uint32_t addr_next = stage_b + i8_smem_swizzle_off(r_next, (ks << 1) | b_lane_c);
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                        : "=r"(b_buf[cur_b ^ 1][0]), "=r"(b_buf[cur_b ^ 1][1]),
                          "=r"(b_buf[cur_b ^ 1][2]), "=r"(b_buf[cur_b ^ 1][3])
                        : "r"(addr_next));
                }
                const int ni0 = np * 2;
                const int ni1 = ni0 + 1;
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(acc[mi][ni0][0]), "+r"(acc[mi][ni0][1]),
                          "+r"(acc[mi][ni0][2]), "+r"(acc[mi][ni0][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b_buf[cur_b][0]), "r"(b_buf[cur_b][1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(acc[mi][ni1][0]), "+r"(acc[mi][ni1][1]),
                          "+r"(acc[mi][ni1][2]), "+r"(acc[mi][ni1][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b_buf[cur_b][2]), "r"(b_buf[cur_b][3]));
                }
            }
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");

    // Direct register fused scale epilogue (zero extra sync/SMEM round-trip, 0-ULP bit-exact to y_i32_to_f32_scale_*).
    const int g = lane >> 2;
    const int t = lane & 3;
    float* const Y = reinterpret_cast<float*>(Y_raw);
    uint16_t* const Y_bf = reinterpret_cast<uint16_t*>(Y_raw);
    const bool vec2_ok = OUT_BF16
        ? (((ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(Y_raw) & 3u) == 0))
        : (((ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(Y_raw) & 7u) == 0));

    float sw0[WN_TILES], sw1[WN_TILES];
#pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int64_t c0 = n0 + warp_n0 + ni * 8 + t * 2;
        sw0[ni] = (c0 < N) ? d_sw[c0] : 0.0f;
        sw1[ni] = (c0 + 1 < N) ? d_sw[c0 + 1] : 0.0f;
    }

#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int64_t r0 = m0 + warp_m0 + mi * 16 + g;
        const int64_t r1 = r0 + 8;
        const float sx0 = (r0 < T) ? d_sx[r0] : 0.0f;
        const float sx1 = (r1 < T) ? d_sx[r1] : 0.0f;

        if (r0 < T) {
            if constexpr (OUT_BF16) {
                uint16_t* row_y0 = Y_bf + r0 * ldy;
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    const int64_t c0 = n0 + warp_n0 + ni * 8 + t * 2;
                    const float v0 = static_cast<float>(acc[mi][ni][0]) * (sx0 * sw0[ni]);
                    const float v1 = static_cast<float>(acc[mi][ni][1]) * (sx0 * sw1[ni]);
                    if (c0 + 1 < N && vec2_ok) {
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(row_y0 + c0) = *reinterpret_cast<const uint32_t*>(&b2);
                    } else {
                        if (c0 < N) row_y0[c0] = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
                        if (c0 + 1 < N) row_y0[c0 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
                    }
                }
            } else {
                float* row_y0 = Y + r0 * ldy;
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    const int64_t c0 = n0 + warp_n0 + ni * 8 + t * 2;
                    if (c0 + 1 < N && vec2_ok) {
                        float v0, v1;
                        if constexpr (HAS_BETA) {
                            const float2 old = *reinterpret_cast<const float2*>(row_y0 + c0);
                            v0 = beta * old.x + static_cast<float>(acc[mi][ni][0]) * (sx0 * sw0[ni]);
                            v1 = beta * old.y + static_cast<float>(acc[mi][ni][1]) * (sx0 * sw1[ni]);
                        } else {
                            v0 = static_cast<float>(acc[mi][ni][0]) * (sx0 * sw0[ni]);
                            v1 = static_cast<float>(acc[mi][ni][1]) * (sx0 * sw1[ni]);
                        }
                        *reinterpret_cast<float2*>(row_y0 + c0) = make_float2(v0, v1);
                    } else {
                        if (c0 < N) {
                            if constexpr (HAS_BETA) row_y0[c0] = beta * row_y0[c0] + static_cast<float>(acc[mi][ni][0]) * (sx0 * sw0[ni]);
                            else row_y0[c0] = static_cast<float>(acc[mi][ni][0]) * (sx0 * sw0[ni]);
                        }
                        if (c0 + 1 < N) {
                            if constexpr (HAS_BETA) row_y0[c0 + 1] = beta * row_y0[c0 + 1] + static_cast<float>(acc[mi][ni][1]) * (sx0 * sw1[ni]);
                            else row_y0[c0 + 1] = static_cast<float>(acc[mi][ni][1]) * (sx0 * sw1[ni]);
                        }
                    }
                }
            }
        }
        if (r1 < T) {
            if constexpr (OUT_BF16) {
                uint16_t* row_y1 = Y_bf + r1 * ldy;
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    const int64_t c0 = n0 + warp_n0 + ni * 8 + t * 2;
                    const float v0 = static_cast<float>(acc[mi][ni][2]) * (sx1 * sw0[ni]);
                    const float v1 = static_cast<float>(acc[mi][ni][3]) * (sx1 * sw1[ni]);
                    if (c0 + 1 < N && vec2_ok) {
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(row_y1 + c0) = *reinterpret_cast<const uint32_t*>(&b2);
                    } else {
                        if (c0 < N) row_y1[c0] = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
                        if (c0 + 1 < N) row_y1[c0 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
                    }
                }
            } else {
                float* row_y1 = Y + r1 * ldy;
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    const int64_t c0 = n0 + warp_n0 + ni * 8 + t * 2;
                    if (c0 + 1 < N && vec2_ok) {
                        float v0, v1;
                        if constexpr (HAS_BETA) {
                            const float2 old = *reinterpret_cast<const float2*>(row_y1 + c0);
                            v0 = beta * old.x + static_cast<float>(acc[mi][ni][2]) * (sx1 * sw0[ni]);
                            v1 = beta * old.y + static_cast<float>(acc[mi][ni][3]) * (sx1 * sw1[ni]);
                        } else {
                            v0 = static_cast<float>(acc[mi][ni][2]) * (sx1 * sw0[ni]);
                            v1 = static_cast<float>(acc[mi][ni][3]) * (sx1 * sw1[ni]);
                        }
                        *reinterpret_cast<float2*>(row_y1 + c0) = make_float2(v0, v1);
                    } else {
                        if (c0 < N) {
                            if constexpr (HAS_BETA) row_y1[c0] = beta * row_y1[c0] + static_cast<float>(acc[mi][ni][2]) * (sx1 * sw0[ni]);
                            else row_y1[c0] = static_cast<float>(acc[mi][ni][2]) * (sx1 * sw0[ni]);
                        }
                        if (c0 + 1 < N) {
                            if constexpr (HAS_BETA) row_y1[c0 + 1] = beta * row_y1[c0 + 1] + static_cast<float>(acc[mi][ni][3]) * (sx1 * sw1[ni]);
                            else row_y1[c0 + 1] = static_cast<float>(acc[mi][ni][3]) * (sx1 * sw1[ni]);
                        }
                    }
                }
            }
        }
    }
#else
    (void) X; (void) W; (void) d_sx; (void) d_sw; (void) Y_raw;
    (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA, bool OUT_BF16 = false>
static bool launch_i8_fused_tile(
    const int8_t* X, const int8_t* W, const float* d_sx, const float* d_sw,
    void* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
    int dev, cudaStream_t stream) {
    constexpr size_t kSmem = static_cast<size_t>(STAGES) * static_cast<size_t>(BM + BN) * 64u;
    constexpr int kThreads = WM * WN * 32;
    static std::atomic<uint64_t> attr_set_mask{0};
    const uint64_t bit = (dev >= 0 && dev < 64) ? (uint64_t{1} << dev) : uint64_t{0};
    if (bit != 0u && (attr_set_mask.load(std::memory_order_acquire) & bit) == 0u) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        const cudaError_t e1 = cudaFuncSetAttribute(
            i8_gemm_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA, OUT_BF16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
        const cudaError_t e2 = cudaFuncSetAttribute(
            i8_gemm_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA, OUT_BF16>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if (e1 != cudaSuccess || e2 != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (kSmem > 49152u && e1 != cudaSuccess) return false;
        attr_set_mask.fetch_or(bit, std::memory_order_release);
    }
    const int64_t grid_m = (T + BM - 1) / BM;
    const int64_t grid_n = (N + BN - 1) / BN;
    const int64_t total_tiles = grid_m * grid_n;
    if (total_tiles <= 0 || total_tiles > 2147483647ll) return false;
    i8_gemm_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA, OUT_BF16>
        <<<static_cast<unsigned>(total_tiles), kThreads, kSmem, stream>>>(
            X, W, d_sx, d_sw, Y, T, N, K, ldy, beta);
    const cudaError_t le = cudaPeekAtLastError();
    if (le != cudaSuccess) {
        if (!is_sticky_fatal_cuda_error(le)) (void) cudaGetLastError();
        return false;
    }
    return true;
}

static bool device_supports_sm80_i8_fused(int dev) {
    static std::atomic<int> cached_cc[64]{};
    if (dev < 0 || dev >= 64) return false;
    int cc = cached_cc[dev].load(std::memory_order_acquire);
    if (cc == 0) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        int maj = 0, min = 0;
        const cudaError_t e1 = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        const cudaError_t e2 = (e1 == cudaSuccess)
            ? cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev)
            : e1;
        cudaFuncAttributes fa{};
        const cudaError_t e3 = (e1 == cudaSuccess && e2 == cudaSuccess)
            ? cudaFuncGetAttributes(&fa, i8_gemm_fused_scale_epilogue_kernel<32, 64, 2, 2, 3, 4, false>)
            : e2;
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) return false;
        const bool bin_ok = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80);
        cc = bin_ok ? (maj * 10 + min) : -1;
        cached_cc[dev].store(cc, std::memory_order_release);
    }
    return cc >= 80;
}

static bool launch_i8_gemm_fused_scale_epilogue(
    const int8_t* X, const int8_t* W, const float* d_sx, const float* d_sw,
    float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
    int dev, cudaStream_t stream) {
    if (T <= 0 || N <= 0 || K <= 0 || ldy < N) return false;
    if (X == nullptr || W == nullptr || d_sx == nullptr || d_sw == nullptr || Y == nullptr) return false;
    if ((K & 15) != 0 || (N & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(X) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
    if (dev < 0 || dev >= 64) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        int cur = -1;
        const cudaError_t e = cudaGetDevice(&cur);
        if (e != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (e != cudaSuccess || cur < 0 || cur >= 64) return false;
        dev = cur;
    }
    if (!device_supports_sm80_i8_fused(dev)) return false;

    const cudaError_t pre_err = cudaPeekAtLastError();
    if (is_sticky_fatal_cuda_error(pre_err)) {
        std::fprintf(stderr,
            "strata int8 prefill: sticky fatal CUDA error before fused scale GEMM: %d (%s) "
            "(dev=%d T=%lld N=%lld K=%lld ldy=%lld)\n",
            (int) pre_err, cudaGetErrorString(pre_err), dev,
            (long long) T, (long long) N, (long long) K, (long long) ldy);
        std::fflush(stderr);
        std::exit(1);
    }
    if (pre_err != cudaSuccess) return false;

    const bool has_beta = (beta != 0.0f);
    const int64_t ctas_128x128 = ((T + 127) / 128) * ((N + 127) / 128);
    const int64_t ctas_64x128 = ((T + 63) / 64) * ((N + 127) / 128);
    if (T >= 256 && N >= 256 && ctas_128x128 >= 128) {
        return has_beta
            ? launch_i8_fused_tile<128, 128, 2, 4, 3, 2, true>(X, W, d_sx, d_sw, Y, T, N, K, ldy, beta, dev, stream)
            : launch_i8_fused_tile<128, 128, 2, 4, 3, 2, false>(X, W, d_sx, d_sw, Y, T, N, K, ldy, beta, dev, stream);
    }
    if (T >= 64 && N >= 128 && ctas_64x128 >= 64) {
        return has_beta
            ? launch_i8_fused_tile<64, 128, 2, 4, 3, 2, true>(X, W, d_sx, d_sw, Y, T, N, K, ldy, beta, dev, stream)
            : launch_i8_fused_tile<64, 128, 2, 4, 3, 2, false>(X, W, d_sx, d_sw, Y, T, N, K, ldy, beta, dev, stream);
    }
    return has_beta
        ? launch_i8_fused_tile<32, 64, 2, 2, 3, 4, true>(X, W, d_sx, d_sw, Y, T, N, K, ldy, beta, dev, stream)
        : launch_i8_fused_tile<32, 64, 2, 2, 3, 4, false>(X, W, d_sx, d_sw, Y, T, N, K, ldy, beta, dev, stream);
}

static bool launch_i8_gemm_fused_scale_epilogue_bf16(
    const int8_t* X, const int8_t* W, const float* d_sx, const float* d_sw,
    uint16_t* Y_bf16, int64_t T, int64_t N, int64_t K, int64_t ldy,
    int dev, cudaStream_t stream) {
    if (T <= 0 || N <= 0 || K <= 0 || ldy < N) return false;
    if (X == nullptr || W == nullptr || d_sx == nullptr || d_sw == nullptr || Y_bf16 == nullptr) return false;
    if ((K & 15) != 0 || (N & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(X) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
    if (dev < 0 || dev >= 64) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        int cur = -1;
        const cudaError_t e = cudaGetDevice(&cur);
        if (e != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (e != cudaSuccess || cur < 0 || cur >= 64) return false;
        dev = cur;
    }
    if (!device_supports_sm80_i8_fused(dev)) return false;

    const cudaError_t pre_err = cudaPeekAtLastError();
    if (is_sticky_fatal_cuda_error(pre_err)) {
        std::fprintf(stderr,
            "strata int8 bf16out prefill: sticky fatal CUDA error before fused scale GEMM: %d (%s) "
            "(dev=%d T=%lld N=%lld K=%lld ldy=%lld)\n",
            (int) pre_err, cudaGetErrorString(pre_err), dev,
            (long long) T, (long long) N, (long long) K, (long long) ldy);
        std::fflush(stderr);
        std::exit(1);
    }
    if (pre_err != cudaSuccess) return false;

    const int64_t ctas_128x128 = ((T + 127) / 128) * ((N + 127) / 128);
    const int64_t ctas_64x128 = ((T + 63) / 64) * ((N + 127) / 128);
    if (T >= 256 && N >= 256 && ctas_128x128 >= 128) {
        return launch_i8_fused_tile<128, 128, 2, 4, 3, 2, false, true>(X, W, d_sx, d_sw, Y_bf16, T, N, K, ldy, 0.0f, dev, stream);
    }
    if (T >= 64 && N >= 128 && ctas_64x128 >= 64) {
        return launch_i8_fused_tile<64, 128, 2, 4, 3, 2, false, true>(X, W, d_sx, d_sw, Y_bf16, T, N, K, ldy, 0.0f, dev, stream);
    }
    return launch_i8_fused_tile<32, 64, 2, 2, 3, 4, false, true>(X, W, d_sx, d_sw, Y_bf16, T, N, K, ldy, 0.0f, dev, stream);
}

// Opt-in (STRATA_QWEN4_PF_W8I8_KGRP=1, default 0):
// Ampere/Ada (sm_80+) cp.async + XOR-swizzled ldmatrix + mma.m16n8k32 INT8 Tensor Core GEMM
// with per-K_GRP=256 head-grouped FP32 rescaling (1 rescale per 4 BK=64 tiles):
//   Y[t, n] = (beta == 0 ? 0 : beta * Y[t, n]) + sum_{g=0..K/256-1} float(gacc_i32[g, t, n]) * (d_sx[g, t] * d_sw[g, n]).
// Isolates every QSA head (hd=256) and pair of GDN heads (2*128=256) with 0 spills on sm_86 and sm_89.
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
i8_gemm_kgrp256_fused_scale_epilogue_kernel(
    const int8_t* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ d_sx_grp,
    const float* __restrict__ d_sw_grp,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK = 64;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int WM_TILES = WARP_M / 16;
    constexpr int WN_TILES = WARP_N / 8;
    constexpr int WN_PAIRS = WN_TILES / 2;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int B_ITERS = (BN * 4) / NT;
    constexpr int ROW_STRIDE = NT >> 2;
    constexpr uint32_t STAGE_A_BYTES = static_cast<uint32_t>(BM * BK);
    constexpr uint32_t STAGE_B_BYTES = static_cast<uint32_t>(BN * BK);
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES;

    static_assert(WARP_M % 16 == 0 && WARP_N % 16 == 0, "warp tile dims must align to m16n16");
    static_assert((BM * 4) % NT == 0 && (BN * 4) % NT == 0, "cp.async load chunks must divide NT");
    static_assert(STAGES >= 3, "pipeline assumes at least 3 stages");

    const int grid_m = static_cast<int>((T + BM - 1) / BM);
    const int grid_n = static_cast<int>((N + BN - 1) / BN);
    const int linear_id = static_cast<int>(blockIdx.x);
    if (linear_id >= grid_m * grid_n) return;

    constexpr int kGroupM = 8;
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_id / group_tiles;
    const int first_m = group_id * kGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m_size = rem_m < kGroupM ? rem_m : kGroupM;
    const int rem = linear_id - group_id * group_tiles;
    const int tile_n = rem / group_m_size;
    const int tile_m = first_m + (rem - tile_n * group_m_size);
    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m0 = (warp_id / WN) * WARP_M;
    const int warp_n0 = (warp_id % WN) * WARP_N;
    const int T32 = static_cast<int>(T);
    const int N32 = static_cast<int>(N);
    const int K32 = static_cast<int>(K);

    int32_t gacc[WM_TILES][WN_TILES][4];
    float facc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            gacc[mi][ni][0] = 0;
            gacc[mi][ni][1] = 0;
            gacc[mi][ni][2] = 0;
            gacc[mi][ni][3] = 0;
            facc[mi][ni][0] = 0.0f;
            facc[mi][ni][1] = 0.0f;
            facc[mi][ni][2] = 0.0f;
            facc[mi][ni][3] = 0.0f;
        }
    }

    const int kbt = K32 / BK;  // K is guaranteed a positive multiple of 256 -> kbt multiple of 4.

    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const int ld_row0 = tid >> 2;
        const int ld_chunk = tid & 3;
        const int gk = kb * BK + (ld_chunk << 4);
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = m0 + r;
            const bool ok = gr < T32;
            const int8_t* src = ok ? (X + static_cast<size_t>(gr) * static_cast<size_t>(K32) + static_cast<size_t>(gk)) : X;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_a + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = n0 + r;
            const bool ok = gr < N32;
            const int8_t* src = ok ? (W + static_cast<size_t>(gr) * static_cast<size_t>(K32) + static_cast<size_t>(gk)) : W;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_b + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < kbt) {
            issue_stage(s, s);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

#pragma unroll 1
    for (int kb = 0; kb < kbt; ++kb) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
        __syncthreads();

        const int cur_stage = kb % STAGES;
        const int next_kb = kb + (STAGES - 1);
        if (next_kb < kbt) {
            issue_stage(next_kb, next_kb % STAGES);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        const uint32_t stage_a = smem_base + static_cast<uint32_t>(cur_stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const int a_lane_row = lane & 15;
        const int a_lane_c = (lane >> 4) & 1;
        const int b_lane_row = ((lane >> 4) << 3) | (lane & 7);
        const int b_lane_c = (lane >> 3) & 1;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                uint32_t b_frag[4];
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + i8_smem_swizzle_off(r_b, (ks << 1) | b_lane_c);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                    : "r"(addr_b));
                const int ni0 = np * 2;
                const int ni1 = ni0 + 1;
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    uint32_t a_frag[4];
                    const int r_a = warp_m0 + mi * 16 + a_lane_row;
                    const uint32_t addr_a = stage_a + i8_smem_swizzle_off(r_a, (ks << 1) | a_lane_c);
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                        : "=r"(a_frag[0]), "=r"(a_frag[1]), "=r"(a_frag[2]), "=r"(a_frag[3])
                        : "r"(addr_a));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(gacc[mi][ni0][0]), "+r"(gacc[mi][ni0][1]),
                          "+r"(gacc[mi][ni0][2]), "+r"(gacc[mi][ni0][3])
                        : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]),
                          "r"(b_frag[0]), "r"(b_frag[1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(gacc[mi][ni1][0]), "+r"(gacc[mi][ni1][1]),
                          "+r"(gacc[mi][ni1][2]), "+r"(gacc[mi][ni1][3])
                        : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]),
                          "r"(b_frag[2]), "r"(b_frag[3]));
                }
            }
        }

        // Rescale completed K_GRP=256 (4 x BK=64) INT32 accumulator into FP32 once per group.
        if ((kb & 3) == 3) {
            const int grp = kb >> 2;
            const int ep_g = lane >> 2;
            const int ep_t = lane & 3;
            const float* sx_g = d_sx_grp + static_cast<size_t>(grp) * static_cast<size_t>(T32);
            const float* sw_g = d_sw_grp + static_cast<size_t>(grp) * static_cast<size_t>(N32);
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int c0 = n0 + warp_n0 + ni * 8 + ep_t * 2;
                const float sw0 = (c0 < N32) ? __ldg(sw_g + c0) : 0.0f;
                const float sw1 = (c0 + 1 < N32) ? __ldg(sw_g + c0 + 1) : 0.0f;
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int r0 = m0 + warp_m0 + mi * 16 + ep_g;
                    const int r1 = r0 + 8;
                    const float sx0 = (r0 < T32) ? __ldg(sx_g + r0) : 0.0f;
                    const float sx1 = (r1 < T32) ? __ldg(sx_g + r1) : 0.0f;
                    facc[mi][ni][0] = fmaf(static_cast<float>(gacc[mi][ni][0]), sx0 * sw0, facc[mi][ni][0]);
                    facc[mi][ni][1] = fmaf(static_cast<float>(gacc[mi][ni][1]), sx0 * sw1, facc[mi][ni][1]);
                    facc[mi][ni][2] = fmaf(static_cast<float>(gacc[mi][ni][2]), sx1 * sw0, facc[mi][ni][2]);
                    facc[mi][ni][3] = fmaf(static_cast<float>(gacc[mi][ni][3]), sx1 * sw1, facc[mi][ni][3]);
                    gacc[mi][ni][0] = 0;
                    gacc[mi][ni][1] = 0;
                    gacc[mi][ni][2] = 0;
                    gacc[mi][ni][3] = 0;
                }
            }
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");

    const int ep_g = lane >> 2;
    const int ep_t = lane & 3;
    const bool vec2_ok = ((ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 7u) == 0);
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = m0 + warp_m0 + mi * 16 + ep_g;
        const int r1 = r0 + 8;
        if (r0 < T32) {
            float* row_y0 = Y + static_cast<int64_t>(r0) * ldy;
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int c0 = n0 + warp_n0 + ni * 8 + ep_t * 2;
                if (c0 + 1 < N32 && vec2_ok) {
                    float v0 = facc[mi][ni][0], v1 = facc[mi][ni][1];
                    if constexpr (HAS_BETA) {
                        const float2 old = *reinterpret_cast<const float2*>(row_y0 + c0);
                        v0 = fmaf(beta, old.x, v0);
                        v1 = fmaf(beta, old.y, v1);
                    }
                    *reinterpret_cast<float2*>(row_y0 + c0) = make_float2(v0, v1);
                } else {
                    if (c0 < N32) {
                        if constexpr (HAS_BETA) row_y0[c0] = fmaf(beta, row_y0[c0], facc[mi][ni][0]);
                        else row_y0[c0] = facc[mi][ni][0];
                    }
                    if (c0 + 1 < N32) {
                        if constexpr (HAS_BETA) row_y0[c0 + 1] = fmaf(beta, row_y0[c0 + 1], facc[mi][ni][1]);
                        else row_y0[c0 + 1] = facc[mi][ni][1];
                    }
                }
            }
        }
        if (r1 < T32) {
            float* row_y1 = Y + static_cast<int64_t>(r1) * ldy;
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int c0 = n0 + warp_n0 + ni * 8 + ep_t * 2;
                if (c0 + 1 < N32 && vec2_ok) {
                    float v0 = facc[mi][ni][2], v1 = facc[mi][ni][3];
                    if constexpr (HAS_BETA) {
                        const float2 old = *reinterpret_cast<const float2*>(row_y1 + c0);
                        v0 = fmaf(beta, old.x, v0);
                        v1 = fmaf(beta, old.y, v1);
                    }
                    *reinterpret_cast<float2*>(row_y1 + c0) = make_float2(v0, v1);
                } else {
                    if (c0 < N32) {
                        if constexpr (HAS_BETA) row_y1[c0] = fmaf(beta, row_y1[c0], facc[mi][ni][2]);
                        else row_y1[c0] = facc[mi][ni][2];
                    }
                    if (c0 + 1 < N32) {
                        if constexpr (HAS_BETA) row_y1[c0 + 1] = fmaf(beta, row_y1[c0 + 1], facc[mi][ni][3]);
                        else row_y1[c0 + 1] = facc[mi][ni][3];
                    }
                }
            }
        }
    }
#else
    (void) X; (void) W; (void) d_sx_grp; (void) d_sw_grp; (void) Y;
    (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA>
static bool launch_i8_kgrp256_tile(
    const int8_t* X, const int8_t* W, const float* d_sx_grp, const float* d_sw_grp,
    float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
    int dev, cudaStream_t stream) {
    constexpr size_t kSmem = static_cast<size_t>(STAGES) * static_cast<size_t>(BM + BN) * 64u;
    constexpr int kThreads = WM * WN * 32;
    static std::atomic<uint64_t> attr_set_mask{0};
    const uint64_t bit = (dev >= 0 && dev < 64) ? (uint64_t{1} << dev) : uint64_t{0};
    if (bit != 0u && (attr_set_mask.load(std::memory_order_acquire) & bit) == 0u) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        const cudaError_t e1 = cudaFuncSetAttribute(
            i8_gemm_kgrp256_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
        const cudaError_t e2 = cudaFuncSetAttribute(
            i8_gemm_kgrp256_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if (e1 != cudaSuccess || e2 != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (kSmem > 49152u && e1 != cudaSuccess) return false;
        attr_set_mask.fetch_or(bit, std::memory_order_release);
    }
    const int64_t grid_m = (T + BM - 1) / BM;
    const int64_t grid_n = (N + BN - 1) / BN;
    const int64_t total_tiles = grid_m * grid_n;
    if (total_tiles <= 0 || total_tiles > 2147483647ll) return false;
    i8_gemm_kgrp256_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA>
        <<<static_cast<unsigned>(total_tiles), kThreads, kSmem, stream>>>(
            X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta);
    const cudaError_t le = cudaPeekAtLastError();
    if (le != cudaSuccess) {
        if (!is_sticky_fatal_cuda_error(le)) (void) cudaGetLastError();
        return false;
    }
    return true;
}

static bool device_supports_sm80_i8_kgrp256(int dev) {
    static std::atomic<int> cached_cc[64]{};
    if (dev < 0 || dev >= 64) return false;
    int cc = cached_cc[dev].load(std::memory_order_acquire);
    if (cc == 0) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        int maj = 0, min = 0;
        const cudaError_t e1 = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        const cudaError_t e2 = (e1 == cudaSuccess)
            ? cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev)
            : e1;
        cudaFuncAttributes fa{};
        const cudaError_t e3 = (e1 == cudaSuccess && e2 == cudaSuccess)
            ? cudaFuncGetAttributes(&fa, i8_gemm_kgrp256_fused_scale_epilogue_kernel<32, 64, 2, 2, 3, 4, false>)
            : e2;
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) return false;
        const bool bin_ok = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80);
        cc = bin_ok ? (maj * 10 + min) : -1;
        cached_cc[dev].store(cc, std::memory_order_release);
    }
    return cc >= 80;
}

static bool launch_i8_gemm_kgrp256_fused(
    const int8_t* X, const int8_t* W, const float* d_sx_grp, const float* d_sw_grp,
    float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
    int dev, cudaStream_t stream) {
    if (T <= 0 || N <= 0 || K < 256 || ldy < N) return false;
    if (T > 2147483647ll || N > 2147483647ll || K > 2147483647ll) return false;
    if (X == nullptr || W == nullptr || d_sx_grp == nullptr || d_sw_grp == nullptr || Y == nullptr) return false;
    if ((K & 255) != 0 || (N & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(X) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
    if (dev < 0 || dev >= 64) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        int cur = -1;
        const cudaError_t e = cudaGetDevice(&cur);
        if (e != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (e != cudaSuccess || cur < 0 || cur >= 64) return false;
        dev = cur;
    }
    if (!device_supports_sm80_i8_kgrp256(dev)) return false;

    const cudaError_t pre_err = cudaPeekAtLastError();
    if (is_sticky_fatal_cuda_error(pre_err)) {
        std::fprintf(stderr,
            "strata int8 kgrp256 prefill: sticky fatal CUDA error before GEMM: %d (%s) "
            "(dev=%d T=%lld N=%lld K=%lld ldy=%lld)\n",
            (int) pre_err, cudaGetErrorString(pre_err), dev,
            (long long) T, (long long) N, (long long) K, (long long) ldy);
        std::fflush(stderr);
        std::exit(1);
    }
    if (pre_err != cudaSuccess) return false;

    const bool has_beta = (beta != 0.0f);
    const int64_t ctas_64x128 = ((T + 63) / 64) * ((N + 127) / 128);
    if (T >= 64 && N >= 128 && ctas_64x128 >= 64) {
        return has_beta
            ? launch_i8_kgrp256_tile<64, 128, 2, 4, 3, 2, true>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream)
            : launch_i8_kgrp256_tile<64, 128, 2, 4, 3, 2, false>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream);
    }
    return has_beta
        ? launch_i8_kgrp256_tile<32, 64, 2, 2, 3, 4, true>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream)
        : launch_i8_kgrp256_tile<32, 64, 2, 2, 3, 4, false>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream);
}

// Opt-in (STRATA_QWEN4_PF_W8I8_KGRP=1 / STRATA_QWEN4_PF_SHEXP_IMMA=1, default 0):
// Ampere/Ada (sm_80+) cp.async + XOR-swizzled ldmatrix + mma.m16n8k32 INT8 Tensor Core GEMM
// with native per-K_GRP=32 (1 MMA K-step = 1 Q8_0 block!) FP32 rescaling:
//   Y[t, n] = (beta == 0 ? 0 : beta * Y[t, n]) + sum_{g=0..K/32-1} float(mma_i32[g, t, n]) * (d_sx[g, t] * d_sw[g, n]).
// Eliminates persistent int32 gacc register array (-28 regs/thread vs K_GRP=256), stages sSx/sSw via
// 4-byte cp.async.ca inside each BK=64 stage, and achieves 0 spills on BOTH sm_86 and sm_89!
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
i8_gemm_kgrp32_fused_scale_epilogue_kernel(
    const int8_t* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ d_sx_grp,
    const float* __restrict__ d_sw_grp,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK = 64;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int WM_TILES = WARP_M / 16;
    constexpr int WN_TILES = WARP_N / 8;
    constexpr int WN_PAIRS = WN_TILES / 2;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int B_ITERS = (BN * 4) / NT;
    constexpr int ROW_STRIDE = NT >> 2;
    constexpr uint32_t STAGE_A_BYTES = static_cast<uint32_t>(BM * BK);
    constexpr uint32_t STAGE_B_BYTES = static_cast<uint32_t>(BN * BK);
    constexpr uint32_t STAGE_SX_BYTES = static_cast<uint32_t>(2 * BM * static_cast<int>(sizeof(float)));
    constexpr uint32_t STAGE_SW_BYTES = static_cast<uint32_t>(2 * BN * static_cast<int>(sizeof(float)));
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES + STAGE_SX_BYTES + STAGE_SW_BYTES;

    static_assert(WARP_M % 16 == 0 && WARP_N % 16 == 0, "warp tile dims must align to m16n16");
    static_assert((BM * 4) % NT == 0 && (BN * 4) % NT == 0, "cp.async load chunks must divide NT");
    static_assert(2 * BM <= NT && 2 * BN == NT, "scale staging assumes 2*BM <= NT and 2*BN == NT");
    static_assert(STAGES >= 3, "pipeline assumes at least 3 stages");

    const int grid_m = static_cast<int>((T + BM - 1) / BM);
    const int grid_n = static_cast<int>((N + BN - 1) / BN);
    const int linear_id = static_cast<int>(blockIdx.x);
    if (linear_id >= grid_m * grid_n) return;

    constexpr int kGroupM = 8;
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_id / group_tiles;
    const int first_m = group_id * kGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m_size = rem_m < kGroupM ? rem_m : kGroupM;
    const int rem = linear_id - group_id * group_tiles;
    const int tile_n = rem / group_m_size;
    const int tile_m = first_m + (rem - tile_n * group_m_size);
    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m0 = (warp_id / WN) * WARP_M;
    const int warp_n0 = (warp_id % WN) * WARP_N;
    const int T32 = static_cast<int>(T);
    const int N32 = static_cast<int>(N);
    const int K32 = static_cast<int>(K);

    float facc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            facc[mi][ni][0] = 0.0f;
            facc[mi][ni][1] = 0.0f;
            facc[mi][ni][2] = 0.0f;
            facc[mi][ni][3] = 0.0f;
        }
    }

    const int kbt = K32 / BK;  // K is guaranteed a positive multiple of 64.

    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const uint32_t stage_sx = stage_b + STAGE_B_BYTES;
        const uint32_t stage_sw = stage_sx + STAGE_SX_BYTES;
        const int ld_row0 = tid >> 2;
        const int ld_chunk = tid & 3;
        const int gk = kb * BK + (ld_chunk << 4);
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = m0 + r;
            const bool ok = gr < T32;
            const int8_t* src = ok ? (X + static_cast<size_t>(gr) * static_cast<size_t>(K32) + static_cast<size_t>(gk)) : X;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_a + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = n0 + r;
            const bool ok = gr < N32;
            const int8_t* src = ok ? (W + static_cast<size_t>(gr) * static_cast<size_t>(K32) + static_cast<size_t>(gk)) : W;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_b + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
        if (tid < 2 * BM) {
            const int ks_ld = (tid >= BM) ? 1 : 0;
            const int r_ld = tid - ks_ld * BM;
            const int gr = m0 + r_ld;
            const bool ok = gr < T32;
            const int grp = (kb << 1) + ks_ld;
            const float* src = ok ? (d_sx_grp + static_cast<size_t>(grp) * static_cast<size_t>(T32) + static_cast<size_t>(gr))
                                  : d_sx_grp;
            const unsigned sz = ok ? 4u : 0u;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                         :: "r"(stage_sx + static_cast<uint32_t>(tid << 2)), "l"(src), "r"(sz) : "memory");
        }
        {
            const int ks_ld = (tid >= BN) ? 1 : 0;
            const int c_ld = tid - ks_ld * BN;
            const int gc = n0 + c_ld;
            const bool ok = gc < N32;
            const int grp = (kb << 1) + ks_ld;
            const float* src = ok ? (d_sw_grp + static_cast<size_t>(grp) * static_cast<size_t>(N32) + static_cast<size_t>(gc))
                                  : d_sw_grp;
            const unsigned sz = ok ? 4u : 0u;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                         :: "r"(stage_sw + static_cast<uint32_t>(tid << 2)), "l"(src), "r"(sz) : "memory");
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < kbt) {
            issue_stage(s, s);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const int a_lane_row = lane & 15;
    const int a_lane_c = (lane >> 4) & 1;
    const int b_lane_row = ((lane >> 4) << 3) | (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    const int ep_g = lane >> 2;
    const int ep_t = lane & 3;

#pragma unroll 1
    for (int kb = 0; kb < kbt; ++kb) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
        __syncthreads();

        const int cur_stage = kb % STAGES;
        const int next_kb = kb + (STAGES - 1);
        if (next_kb < kbt) {
            issue_stage(next_kb, next_kb % STAGES);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        const uint32_t stage_off = static_cast<uint32_t>(cur_stage) * STAGE_BYTES;
        const uint32_t stage_a = smem_base + stage_off;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const float* stage_sx_ptr = reinterpret_cast<const float*>(smem_raw + stage_off + STAGE_A_BYTES + STAGE_B_BYTES);
        const float* stage_sw_ptr = reinterpret_cast<const float*>(smem_raw + stage_off + STAGE_A_BYTES + STAGE_B_BYTES + STAGE_SX_BYTES);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const float* sx_ks = stage_sx_ptr + ks * BM;
            const float* sw_ks = stage_sw_ptr + ks * BN;
            uint32_t a_frags[WM_TILES][4];
            float sx_v[WM_TILES][2];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_a = warp_m0 + mi * 16 + a_lane_row;
                const uint32_t addr_a = stage_a + i8_smem_swizzle_off(r_a, (ks << 1) | a_lane_c);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a_frags[mi][0]), "=r"(a_frags[mi][1]), "=r"(a_frags[mi][2]), "=r"(a_frags[mi][3])
                    : "r"(addr_a));
                const int sr0 = warp_m0 + mi * 16 + ep_g;
                sx_v[mi][0] = sx_ks[sr0];
                sx_v[mi][1] = sx_ks[sr0 + 8];
            }
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                uint32_t b_frag[4];
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + i8_smem_swizzle_off(r_b, (ks << 1) | b_lane_c);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                    : "r"(addr_b));
                const int ni0 = np * 2;
                const int ni1 = ni0 + 1;
                const int sc0 = warp_n0 + ni0 * 8 + ep_t * 2;
                const int sc1 = warp_n0 + ni1 * 8 + ep_t * 2;
                const float2 sw0 = *reinterpret_cast<const float2*>(sw_ks + sc0);
                const float2 sw1 = *reinterpret_cast<const float2*>(sw_ks + sc1);
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    int32_t d0_0 = 0, d0_1 = 0, d0_2 = 0, d0_3 = 0;
                    int32_t d1_0 = 0, d1_1 = 0, d1_2 = 0, d1_3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(d0_0), "=r"(d0_1), "=r"(d0_2), "=r"(d0_3)
                        : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                          "r"(b_frag[0]), "r"(b_frag[1]),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(d1_0), "=r"(d1_1), "=r"(d1_2), "=r"(d1_3)
                        : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                          "r"(b_frag[2]), "r"(b_frag[3]),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    const float sx0 = sx_v[mi][0];
                    const float sx1 = sx_v[mi][1];
                    facc[mi][ni0][0] = fmaf(static_cast<float>(d0_0), sx0 * sw0.x, facc[mi][ni0][0]);
                    facc[mi][ni0][1] = fmaf(static_cast<float>(d0_1), sx0 * sw0.y, facc[mi][ni0][1]);
                    facc[mi][ni0][2] = fmaf(static_cast<float>(d0_2), sx1 * sw0.x, facc[mi][ni0][2]);
                    facc[mi][ni0][3] = fmaf(static_cast<float>(d0_3), sx1 * sw0.y, facc[mi][ni0][3]);
                    facc[mi][ni1][0] = fmaf(static_cast<float>(d1_0), sx0 * sw1.x, facc[mi][ni1][0]);
                    facc[mi][ni1][1] = fmaf(static_cast<float>(d1_1), sx0 * sw1.y, facc[mi][ni1][1]);
                    facc[mi][ni1][2] = fmaf(static_cast<float>(d1_2), sx1 * sw1.x, facc[mi][ni1][2]);
                    facc[mi][ni1][3] = fmaf(static_cast<float>(d1_3), sx1 * sw1.y, facc[mi][ni1][3]);
                }
            }
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");

    const bool vec2_ok = ((ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 7u) == 0);
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = m0 + warp_m0 + mi * 16 + ep_g;
        const int r1 = r0 + 8;
        if (r0 < T32) {
            float* row_y0 = Y + static_cast<int64_t>(r0) * ldy;
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int c0 = n0 + warp_n0 + ni * 8 + ep_t * 2;
                if (c0 + 1 < N32 && vec2_ok) {
                    float v0 = facc[mi][ni][0], v1 = facc[mi][ni][1];
                    if constexpr (HAS_BETA) {
                        const float2 old = *reinterpret_cast<const float2*>(row_y0 + c0);
                        v0 = fmaf(beta, old.x, v0);
                        v1 = fmaf(beta, old.y, v1);
                    }
                    *reinterpret_cast<float2*>(row_y0 + c0) = make_float2(v0, v1);
                } else {
                    if (c0 < N32) {
                        if constexpr (HAS_BETA) row_y0[c0] = fmaf(beta, row_y0[c0], facc[mi][ni][0]);
                        else row_y0[c0] = facc[mi][ni][0];
                    }
                    if (c0 + 1 < N32) {
                        if constexpr (HAS_BETA) row_y0[c0 + 1] = fmaf(beta, row_y0[c0 + 1], facc[mi][ni][1]);
                        else row_y0[c0 + 1] = facc[mi][ni][1];
                    }
                }
            }
        }
        if (r1 < T32) {
            float* row_y1 = Y + static_cast<int64_t>(r1) * ldy;
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int c0 = n0 + warp_n0 + ni * 8 + ep_t * 2;
                if (c0 + 1 < N32 && vec2_ok) {
                    float v0 = facc[mi][ni][2], v1 = facc[mi][ni][3];
                    if constexpr (HAS_BETA) {
                        const float2 old = *reinterpret_cast<const float2*>(row_y1 + c0);
                        v0 = fmaf(beta, old.x, v0);
                        v1 = fmaf(beta, old.y, v1);
                    }
                    *reinterpret_cast<float2*>(row_y1 + c0) = make_float2(v0, v1);
                } else {
                    if (c0 < N32) {
                        if constexpr (HAS_BETA) row_y1[c0] = fmaf(beta, row_y1[c0], facc[mi][ni][2]);
                        else row_y1[c0] = facc[mi][ni][2];
                    }
                    if (c0 + 1 < N32) {
                        if constexpr (HAS_BETA) row_y1[c0 + 1] = fmaf(beta, row_y1[c0 + 1], facc[mi][ni][3]);
                        else row_y1[c0 + 1] = facc[mi][ni][3];
                    }
                }
            }
        }
    }
#else
    (void) X; (void) W; (void) d_sx_grp; (void) d_sw_grp; (void) Y;
    (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA>
static bool launch_i8_kgrp32_tile(
    const int8_t* X, const int8_t* W, const float* d_sx_grp, const float* d_sw_grp,
    float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
    int dev, cudaStream_t stream) {
    constexpr size_t kStageBytes = static_cast<size_t>(BM + BN) * 64u +
                                   static_cast<size_t>(2 * (BM + BN)) * sizeof(float);
    constexpr size_t kSmem = static_cast<size_t>(STAGES) * kStageBytes;
    constexpr int kThreads = WM * WN * 32;
    static std::atomic<uint64_t> attr_set_mask{0};
    const uint64_t bit = (dev >= 0 && dev < 64) ? (uint64_t{1} << dev) : uint64_t{0};
    if (bit != 0u && (attr_set_mask.load(std::memory_order_acquire) & bit) == 0u) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        const cudaError_t e1 = cudaFuncSetAttribute(
            i8_gemm_kgrp32_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
        const cudaError_t e2 = cudaFuncSetAttribute(
            i8_gemm_kgrp32_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if (e1 != cudaSuccess || e2 != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (kSmem > 49152u && e1 != cudaSuccess) return false;
        attr_set_mask.fetch_or(bit, std::memory_order_release);
    }
    const int64_t grid_m = (T + BM - 1) / BM;
    const int64_t grid_n = (N + BN - 1) / BN;
    const int64_t total_tiles = grid_m * grid_n;
    if (total_tiles <= 0 || total_tiles > 2147483647ll) return false;
    i8_gemm_kgrp32_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA>
        <<<static_cast<unsigned>(total_tiles), kThreads, kSmem, stream>>>(
            X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta);
    const cudaError_t le = cudaPeekAtLastError();
    if (le != cudaSuccess) {
        if (!is_sticky_fatal_cuda_error(le)) (void) cudaGetLastError();
        return false;
    }
    return true;
}

static bool device_supports_sm80_i8_kgrp32(int dev) {
    static std::atomic<int> cached_cc[64]{};
    if (dev < 0 || dev >= 64) return false;
    int cc = cached_cc[dev].load(std::memory_order_acquire);
    if (cc == 0) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        int maj = 0, min = 0;
        const cudaError_t e1 = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        const cudaError_t e2 = (e1 == cudaSuccess)
            ? cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev)
            : e1;
        cudaFuncAttributes fa{};
        const cudaError_t e3 = (e1 == cudaSuccess && e2 == cudaSuccess)
            ? cudaFuncGetAttributes(&fa, i8_gemm_kgrp32_fused_scale_epilogue_kernel<32, 64, 2, 2, 3, 4, false>)
            : e2;
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) return false;
        const bool bin_ok = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80);
        cc = bin_ok ? (maj * 10 + min) : -1;
        cached_cc[dev].store(cc, std::memory_order_release);
    }
    return cc >= 80;
}

static bool launch_i8_gemm_kgrp32_fused(
    const int8_t* X, const int8_t* W, const float* d_sx_grp, const float* d_sw_grp,
    float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
    int dev, cudaStream_t stream) {
    if (T <= 0 || N <= 0 || K < 64 || ldy < N) return false;
    if (T > 2147483647ll || N > 2147483647ll || K > 2147483647ll) return false;
    if (X == nullptr || W == nullptr || d_sx_grp == nullptr || d_sw_grp == nullptr || Y == nullptr) return false;
    if ((K & 63) != 0 || (N & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(X) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
    if (dev < 0 || dev >= 64) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        int cur = -1;
        const cudaError_t e = cudaGetDevice(&cur);
        if (e != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (e != cudaSuccess || cur < 0 || cur >= 64) return false;
        dev = cur;
    }
    if (!device_supports_sm80_i8_kgrp32(dev)) return false;

    const cudaError_t pre_err = cudaPeekAtLastError();
    if (is_sticky_fatal_cuda_error(pre_err)) {
        std::fprintf(stderr,
            "strata int8 kgrp32 prefill: sticky fatal CUDA error before GEMM: %d (%s) "
            "(dev=%d T=%lld N=%lld K=%lld ldy=%lld)\n",
            (int) pre_err, cudaGetErrorString(pre_err), dev,
            (long long) T, (long long) N, (long long) K, (long long) ldy);
        std::fflush(stderr);
        std::exit(1);
    }
    if (pre_err != cudaSuccess) return false;

    const bool has_beta = (beta != 0.0f);
    const int64_t ctas_64x128 = ((T + 63) / 64) * ((N + 127) / 128);
    if (T >= 64 && N >= 128 && ctas_64x128 >= 64) {
        return has_beta
            ? launch_i8_kgrp32_tile<64, 128, 2, 4, 3, 2, true>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream)
            : launch_i8_kgrp32_tile<64, 128, 2, 4, 3, 2, false>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream);
    }
    return has_beta
        ? launch_i8_kgrp32_tile<32, 64, 2, 2, 3, 4, true>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream)
        : launch_i8_kgrp32_tile<32, 64, 2, 2, 3, 4, false>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream);
}

template <typename RetireFn, typename FlushFn>
static bool exec_gemm_i8_kgrp32(
    int8_t*& d_x_i8, int64_t& d_x_i8_bytes, float*& d_sx_i8, size_t& d_sx_i8_cap,
    uint64_t& x_i8_gen, bool& x_i8_padded, bool has_retired,
    RetireFn&& retire_or_free, FlushFn&& flush_retired,
    int dev, void* stream,
    const uint16_t* X, const int8_t* W8I, const float* d_scale_w_grp, float* Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx,
    PrefillFp8Activation* act_ticket) {
    if (T <= 0 || N <= 0 || K < 64) return false;
    if ((N & 3) != 0 || (K & 63) != 0) return false;
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;
    if (dev >= 0) {
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != dev) return false;
    }

    static constexpr int64_t kXI8TailGuardBytes = 64ll << 10;
    const bool pool_barriers = pf_pool_barriers_enabled();
    const int64_t want_bytes = T * K;
    if (d_x_i8_bytes < want_bytes) {
        if (stream_capturing(stream)) return false;
        if (d_x_i8) retire_or_free(d_x_i8, pool_barriers);
        d_x_i8 = nullptr;
        d_x_i8_bytes = 0;
        x_i8_padded = false;
        ++x_i8_gen;
        int64_t alloc_bytes = std::max<int64_t>(want_bytes, 4ll << 20);
        if (pool_barriers && T >= 1024) {
            alloc_bytes = std::max<int64_t>(alloc_bytes, T * 8192ll);
        }
        if (cudaMalloc((void**) &d_x_i8, (size_t) alloc_bytes + (size_t) kXI8TailGuardBytes) != cudaSuccess) {
            (void) cudaGetLastError();
            d_x_i8 = nullptr;
            const int64_t fallback_bytes = std::max<int64_t>(want_bytes, 4ll << 20);
            if (alloc_bytes > fallback_bytes &&
                cudaMalloc((void**) &d_x_i8, (size_t) fallback_bytes + (size_t) kXI8TailGuardBytes) == cudaSuccess) {
                alloc_bytes = fallback_bytes;
            } else {
                (void) cudaGetLastError();
                d_x_i8 = nullptr;
                if (pool_barriers && has_retired) {
                    flush_retired();
                    alloc_bytes = fallback_bytes;
                    if (cudaMalloc((void**) &d_x_i8, (size_t) alloc_bytes + (size_t) kXI8TailGuardBytes) != cudaSuccess) {
                        (void) cudaGetLastError();
                        d_x_i8 = nullptr;
                        return false;
                    }
                } else {
                    return false;
                }
            }
        }
        (void) cudaMemsetAsync(d_x_i8 + alloc_bytes, 0, (size_t) kXI8TailGuardBytes, (cudaStream_t) stream);
        d_x_i8_bytes = alloc_bytes;
    }

    const int64_t n_grp = K >> 5;
    const size_t want_scales = static_cast<size_t>(T) * static_cast<size_t>(n_grp);
    if (d_sx_i8_cap < want_scales) {
        if (stream_capturing(stream)) return false;
        if (d_sx_i8) retire_or_free(d_sx_i8, pool_barriers);
        d_sx_i8 = nullptr;
        d_sx_i8_cap = 0;
        x_i8_padded = false;
        ++x_i8_gen;
        static constexpr size_t kScaleGuardBytes = 4096u;
        const size_t alloc_elems = std::max<size_t>(want_scales, 4096u);
        const size_t usable_bytes = alloc_elems * sizeof(float);
        if (cudaMalloc((void**) &d_sx_i8, usable_bytes + kScaleGuardBytes) != cudaSuccess) {
            (void) cudaGetLastError();
            d_sx_i8 = nullptr;
            return false;
        }
        (void) cudaMemsetAsync(reinterpret_cast<uint8_t*>(d_sx_i8) + usable_bytes, 0,
                               kScaleGuardBytes, (cudaStream_t) stream);
        d_sx_i8_cap = alloc_elems;
    }

    const bool ticket_reuse = act_ticket != nullptr &&
                              act_ticket->matches_i8(X, T, K, ldx, x_i8_gen, 32);
    if (!ticket_reuse) {
        ++x_i8_gen;
        x_i8_padded = false;
        const int64_t total_grps = T * n_grp;
        const unsigned q_blocks = static_cast<unsigned>((total_grps + 63) / 64);
        f16_per_kgrp32_quantize_i8_kernel<<<q_blocks, 256, 0, (cudaStream_t) stream>>>(
            (const half*) X, d_x_i8, d_sx_i8, T, K, ldx);
        if (act_ticket != nullptr) {
            act_ticket->i8_X = X;
            act_ticket->i8_T = T;
            act_ticket->i8_K = K;
            act_ticket->i8_ldx = ldx;
            act_ticket->x_i8_gen = x_i8_gen;
            act_ticket->i8_kgrp = 32;
            act_ticket->i8_valid = true;
        }
    }

    return launch_i8_gemm_kgrp32_fused(
        d_x_i8, W8I, d_sx_i8, d_scale_w_grp, Y, T, N, K, ldy, beta, dev, (cudaStream_t) stream);
}

// Opt-in (STRATA_QWEN4_PF_W8I8_KGRP=2|128, default 0):
// Ampere/Ada (sm_80+) cp.async + XOR-swizzled ldmatrix + mma.m16n8k32 INT8 Tensor Core GEMM
// with per-K_GRP=128 single-head FP32 rescaling (1 rescale per 2 BK=64 stages = 4 K32 MMAs):
//   Y[t, n] = (beta == 0 ? 0 : beta * Y[t, n]) + sum_{g=0..K/128-1} float(gacc_i32[g, t, n]) * (d_sx[g, t] * d_sw[g, n]).
// Matches exact 1 GDN head (S=128) and exact half QSA head (256/2=128), stages scales via cp.async.ca
// on odd kb stages, hoists A fragments across np pairs, and achieves 0 spills on BOTH sm_86 and sm_89.
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
i8_gemm_kgrp128_fused_scale_epilogue_kernel(
    const int8_t* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ d_sx_grp,
    const float* __restrict__ d_sw_grp,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK = 64;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int WM_TILES = WARP_M / 16;
    constexpr int WN_TILES = WARP_N / 8;
    constexpr int WN_PAIRS = WN_TILES / 2;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int B_ITERS = (BN * 4) / NT;
    constexpr int ROW_STRIDE = NT >> 2;
    constexpr uint32_t STAGE_A_BYTES = static_cast<uint32_t>(BM * BK);
    constexpr uint32_t STAGE_B_BYTES = static_cast<uint32_t>(BN * BK);
    constexpr uint32_t STAGE_SX_BYTES = static_cast<uint32_t>(BM * static_cast<int>(sizeof(float)));
    constexpr uint32_t STAGE_SW_BYTES = static_cast<uint32_t>(BN * static_cast<int>(sizeof(float)));
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES + STAGE_SX_BYTES + STAGE_SW_BYTES;

    static_assert(WARP_M % 16 == 0 && WARP_N % 16 == 0, "warp tile dims must align to m16n16");
    static_assert((BM * 4) % NT == 0 && (BN * 4) % NT == 0, "cp.async load chunks must divide NT");
    static_assert(BM + BN <= NT, "scale staging assumes BM + BN <= NT");
    static_assert(STAGES >= 3, "pipeline assumes at least 3 stages");

    const int grid_m = static_cast<int>((T + BM - 1) / BM);
    const int grid_n = static_cast<int>((N + BN - 1) / BN);
    const int linear_id = static_cast<int>(blockIdx.x);
    if (linear_id >= grid_m * grid_n) return;

    constexpr int kGroupM = 8;
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_id / group_tiles;
    const int first_m = group_id * kGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m_size = rem_m < kGroupM ? rem_m : kGroupM;
    const int rem = linear_id - group_id * group_tiles;
    const int tile_n = rem / group_m_size;
    const int tile_m = first_m + (rem - tile_n * group_m_size);
    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m0 = (warp_id / WN) * WARP_M;
    const int warp_n0 = (warp_id % WN) * WARP_N;
    const int T32 = static_cast<int>(T);
    const int N32 = static_cast<int>(N);
    const int K32 = static_cast<int>(K);

    int32_t gacc[WM_TILES][WN_TILES][4];
    float facc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            gacc[mi][ni][0] = 0;
            gacc[mi][ni][1] = 0;
            gacc[mi][ni][2] = 0;
            gacc[mi][ni][3] = 0;
            facc[mi][ni][0] = 0.0f;
            facc[mi][ni][1] = 0.0f;
            facc[mi][ni][2] = 0.0f;
            facc[mi][ni][3] = 0.0f;
        }
    }

    const int kbt = K32 / BK;  // K is guaranteed a positive multiple of 128 -> kbt even.

    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const int ld_row0 = tid >> 2;
        const int ld_chunk = tid & 3;
        const int gk = kb * BK + (ld_chunk << 4);
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = m0 + r;
            const bool ok = gr < T32;
            const int8_t* src = ok ? (X + static_cast<size_t>(gr) * static_cast<size_t>(K32) + static_cast<size_t>(gk)) : X;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_a + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = n0 + r;
            const bool ok = gr < N32;
            const int8_t* src = ok ? (W + static_cast<size_t>(gr) * static_cast<size_t>(K32) + static_cast<size_t>(gk)) : W;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_b + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
        if ((kb & 1) != 0) {
            const int grp = kb >> 1;
            const uint32_t stage_sx = stage_b + STAGE_B_BYTES;
            const uint32_t stage_sw = stage_sx + STAGE_SX_BYTES;
            if (tid < BM) {
                const int gr = m0 + tid;
                const bool ok = gr < T32;
                const float* src = ok ? (d_sx_grp + static_cast<size_t>(grp) * static_cast<size_t>(T32) + static_cast<size_t>(gr))
                                      : d_sx_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sx + static_cast<uint32_t>(tid << 2)), "l"(src), "r"(sz) : "memory");
            } else if (tid < BM + BN) {
                const int c_ld = tid - BM;
                const int gc = n0 + c_ld;
                const bool ok = gc < N32;
                const float* src = ok ? (d_sw_grp + static_cast<size_t>(grp) * static_cast<size_t>(N32) + static_cast<size_t>(gc))
                                      : d_sw_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sw + static_cast<uint32_t>(c_ld << 2)), "l"(src), "r"(sz) : "memory");
            }
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < kbt) {
            issue_stage(s, s);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const int a_lane_row = lane & 15;
    const int a_lane_c = (lane >> 4) & 1;
    const int b_lane_row = ((lane >> 4) << 3) | (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    const int ep_g = lane >> 2;
    const int ep_t = lane & 3;

#pragma unroll 1
    for (int kb = 0; kb < kbt; ++kb) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
        __syncthreads();

        const int cur_stage = kb % STAGES;
        const int next_kb = kb + (STAGES - 1);
        if (next_kb < kbt) {
            issue_stage(next_kb, next_kb % STAGES);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        const uint32_t stage_off = static_cast<uint32_t>(cur_stage) * STAGE_BYTES;
        const uint32_t stage_a = smem_base + stage_off;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frags[WM_TILES][4];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_a = warp_m0 + mi * 16 + a_lane_row;
                const uint32_t addr_a = stage_a + i8_smem_swizzle_off(r_a, (ks << 1) | a_lane_c);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a_frags[mi][0]), "=r"(a_frags[mi][1]), "=r"(a_frags[mi][2]), "=r"(a_frags[mi][3])
                    : "r"(addr_a));
            }
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                uint32_t b_frag[4];
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + i8_smem_swizzle_off(r_b, (ks << 1) | b_lane_c);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                    : "r"(addr_b));
                const int ni0 = np * 2;
                const int ni1 = ni0 + 1;
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(gacc[mi][ni0][0]), "+r"(gacc[mi][ni0][1]),
                          "+r"(gacc[mi][ni0][2]), "+r"(gacc[mi][ni0][3])
                        : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                          "r"(b_frag[0]), "r"(b_frag[1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(gacc[mi][ni1][0]), "+r"(gacc[mi][ni1][1]),
                          "+r"(gacc[mi][ni1][2]), "+r"(gacc[mi][ni1][3])
                        : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                          "r"(b_frag[2]), "r"(b_frag[3]));
                }
            }
        }

        // Rescale completed K_GRP=128 (2 x BK=64) INT32 accumulator into FP32 once per group.
        if ((kb & 1) != 0) {
            const float* stage_sx_ptr = reinterpret_cast<const float*>(smem_raw + stage_off + STAGE_A_BYTES + STAGE_B_BYTES);
            const float* stage_sw_ptr = reinterpret_cast<const float*>(smem_raw + stage_off + STAGE_A_BYTES + STAGE_B_BYTES + STAGE_SX_BYTES);
            float sx_v[WM_TILES][2];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int sr0 = warp_m0 + mi * 16 + ep_g;
                sx_v[mi][0] = stage_sx_ptr[sr0];
                sx_v[mi][1] = stage_sx_ptr[sr0 + 8];
            }
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int sc0 = warp_n0 + ni * 8 + ep_t * 2;
                const float2 sw = *reinterpret_cast<const float2*>(stage_sw_ptr + sc0);
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const float sx0 = sx_v[mi][0];
                    const float sx1 = sx_v[mi][1];
                    facc[mi][ni][0] = fmaf(static_cast<float>(gacc[mi][ni][0]), sx0 * sw.x, facc[mi][ni][0]);
                    facc[mi][ni][1] = fmaf(static_cast<float>(gacc[mi][ni][1]), sx0 * sw.y, facc[mi][ni][1]);
                    facc[mi][ni][2] = fmaf(static_cast<float>(gacc[mi][ni][2]), sx1 * sw.x, facc[mi][ni][2]);
                    facc[mi][ni][3] = fmaf(static_cast<float>(gacc[mi][ni][3]), sx1 * sw.y, facc[mi][ni][3]);
                    gacc[mi][ni][0] = 0;
                    gacc[mi][ni][1] = 0;
                    gacc[mi][ni][2] = 0;
                    gacc[mi][ni][3] = 0;
                }
            }
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");

    const bool vec2_ok = ((ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 7u) == 0);
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = m0 + warp_m0 + mi * 16 + ep_g;
        const int r1 = r0 + 8;
        if (r0 < T32) {
            float* row_y0 = Y + static_cast<int64_t>(r0) * ldy;
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int c0 = n0 + warp_n0 + ni * 8 + ep_t * 2;
                if (c0 + 1 < N32 && vec2_ok) {
                    float v0 = facc[mi][ni][0], v1 = facc[mi][ni][1];
                    if constexpr (HAS_BETA) {
                        const float2 old = *reinterpret_cast<const float2*>(row_y0 + c0);
                        v0 = fmaf(beta, old.x, v0);
                        v1 = fmaf(beta, old.y, v1);
                    }
                    *reinterpret_cast<float2*>(row_y0 + c0) = make_float2(v0, v1);
                } else {
                    if (c0 < N32) {
                        if constexpr (HAS_BETA) row_y0[c0] = fmaf(beta, row_y0[c0], facc[mi][ni][0]);
                        else row_y0[c0] = facc[mi][ni][0];
                    }
                    if (c0 + 1 < N32) {
                        if constexpr (HAS_BETA) row_y0[c0 + 1] = fmaf(beta, row_y0[c0 + 1], facc[mi][ni][1]);
                        else row_y0[c0 + 1] = facc[mi][ni][1];
                    }
                }
            }
        }
        if (r1 < T32) {
            float* row_y1 = Y + static_cast<int64_t>(r1) * ldy;
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int c0 = n0 + warp_n0 + ni * 8 + ep_t * 2;
                if (c0 + 1 < N32 && vec2_ok) {
                    float v0 = facc[mi][ni][2], v1 = facc[mi][ni][3];
                    if constexpr (HAS_BETA) {
                        const float2 old = *reinterpret_cast<const float2*>(row_y1 + c0);
                        v0 = fmaf(beta, old.x, v0);
                        v1 = fmaf(beta, old.y, v1);
                    }
                    *reinterpret_cast<float2*>(row_y1 + c0) = make_float2(v0, v1);
                } else {
                    if (c0 < N32) {
                        if constexpr (HAS_BETA) row_y1[c0] = fmaf(beta, row_y1[c0], facc[mi][ni][2]);
                        else row_y1[c0] = facc[mi][ni][2];
                    }
                    if (c0 + 1 < N32) {
                        if constexpr (HAS_BETA) row_y1[c0 + 1] = fmaf(beta, row_y1[c0 + 1], facc[mi][ni][3]);
                        else row_y1[c0 + 1] = facc[mi][ni][3];
                    }
                }
            }
        }
    }
#else
    (void) X; (void) W; (void) d_sx_grp; (void) d_sw_grp; (void) Y;
    (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA>
static bool launch_i8_kgrp128_tile(
    const int8_t* X, const int8_t* W, const float* d_sx_grp, const float* d_sw_grp,
    float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
    int dev, cudaStream_t stream) {
    constexpr size_t kStageBytes = static_cast<size_t>(BM + BN) * 64u +
                                   static_cast<size_t>(BM + BN) * sizeof(float);
    constexpr size_t kSmem = static_cast<size_t>(STAGES) * kStageBytes;
    constexpr int kThreads = WM * WN * 32;
    static std::atomic<uint64_t> attr_set_mask{0};
    const uint64_t bit = (dev >= 0 && dev < 64) ? (uint64_t{1} << dev) : uint64_t{0};
    if (bit != 0u && (attr_set_mask.load(std::memory_order_acquire) & bit) == 0u) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        const cudaError_t e1 = cudaFuncSetAttribute(
            i8_gemm_kgrp128_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
        const cudaError_t e2 = cudaFuncSetAttribute(
            i8_gemm_kgrp128_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if (e1 != cudaSuccess || e2 != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (kSmem > 49152u && e1 != cudaSuccess) return false;
        attr_set_mask.fetch_or(bit, std::memory_order_release);
    }
    const int64_t grid_m = (T + BM - 1) / BM;
    const int64_t grid_n = (N + BN - 1) / BN;
    const int64_t total_tiles = grid_m * grid_n;
    if (total_tiles <= 0 || total_tiles > 2147483647ll) return false;
    i8_gemm_kgrp128_fused_scale_epilogue_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA>
        <<<static_cast<unsigned>(total_tiles), kThreads, kSmem, stream>>>(
            X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta);
    const cudaError_t le = cudaPeekAtLastError();
    if (le != cudaSuccess) {
        if (!is_sticky_fatal_cuda_error(le)) (void) cudaGetLastError();
        return false;
    }
    return true;
}

static bool device_supports_sm80_i8_kgrp128(int dev) {
    static std::atomic<int> cached_cc[64]{};
    if (dev < 0 || dev >= 64) return false;
    int cc = cached_cc[dev].load(std::memory_order_acquire);
    if (cc == 0) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        int maj = 0, min = 0;
        const cudaError_t e1 = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        const cudaError_t e2 = (e1 == cudaSuccess)
            ? cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev)
            : e1;
        cudaFuncAttributes fa{};
        const cudaError_t e3 = (e1 == cudaSuccess && e2 == cudaSuccess)
            ? cudaFuncGetAttributes(&fa, i8_gemm_kgrp128_fused_scale_epilogue_kernel<32, 64, 2, 2, 3, 4, false>)
            : e2;
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) return false;
        const bool bin_ok = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80);
        cc = bin_ok ? (maj * 10 + min) : -1;
        cached_cc[dev].store(cc, std::memory_order_release);
    }
    return cc >= 80;
}

static bool launch_i8_gemm_kgrp128_fused(
    const int8_t* X, const int8_t* W, const float* d_sx_grp, const float* d_sw_grp,
    float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
    int dev, cudaStream_t stream) {
    if (T <= 0 || N <= 0 || K < 128 || ldy < N) return false;
    if (T > 2147483647ll || N > 2147483647ll || K > 2147483647ll) return false;
    if (X == nullptr || W == nullptr || d_sx_grp == nullptr || d_sw_grp == nullptr || Y == nullptr) return false;
    if ((K & 127) != 0 || (N & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(X) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
    if (dev < 0 || dev >= 64) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        int cur = -1;
        const cudaError_t e = cudaGetDevice(&cur);
        if (e != cudaSuccess) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (e != cudaSuccess || cur < 0 || cur >= 64) return false;
        dev = cur;
    }
    if (!device_supports_sm80_i8_kgrp128(dev)) return false;

    const cudaError_t pre_err = cudaPeekAtLastError();
    if (is_sticky_fatal_cuda_error(pre_err)) {
        std::fprintf(stderr,
            "strata int8 kgrp128 prefill: sticky fatal CUDA error before GEMM: %d (%s) "
            "(dev=%d T=%lld N=%lld K=%lld ldy=%lld)\n",
            (int) pre_err, cudaGetErrorString(pre_err), dev,
            (long long) T, (long long) N, (long long) K, (long long) ldy);
        std::fflush(stderr);
        std::exit(1);
    }
    if (pre_err != cudaSuccess) return false;

    const bool has_beta = (beta != 0.0f);
    const int64_t ctas_64x128 = ((T + 63) / 64) * ((N + 127) / 128);
    if (T >= 64 && N >= 128 && ctas_64x128 >= 64) {
        return has_beta
            ? launch_i8_kgrp128_tile<64, 128, 2, 4, 3, 2, true>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream)
            : launch_i8_kgrp128_tile<64, 128, 2, 4, 3, 2, false>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream);
    }
    return has_beta
        ? launch_i8_kgrp128_tile<32, 64, 2, 2, 3, 4, true>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream)
        : launch_i8_kgrp128_tile<32, 64, 2, 2, 3, 4, false>(X, W, d_sx_grp, d_sw_grp, Y, T, N, K, ldy, beta, dev, stream);
}

template <typename RetireFn, typename FlushFn>
static bool exec_gemm_i8_kgrp128(
    int8_t*& d_x_i8, int64_t& d_x_i8_bytes, float*& d_sx_i8, size_t& d_sx_i8_cap,
    uint64_t& x_i8_gen, bool& x_i8_padded, bool has_retired,
    RetireFn&& retire_or_free, FlushFn&& flush_retired,
    int dev, void* stream,
    const uint16_t* X, const int8_t* W8I, const float* d_scale_w_grp, float* Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx,
    PrefillFp8Activation* act_ticket) {
    if (T <= 0 || N <= 0 || K < 128) return false;
    if ((N & 3) != 0 || (K & 127) != 0) return false;
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;
    if (dev >= 0) {
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != dev) return false;
    }

    static constexpr int64_t kXI8TailGuardBytes = 64ll << 10;
    const bool pool_barriers = pf_pool_barriers_enabled();
    const int64_t want_bytes = T * K;
    if (d_x_i8_bytes < want_bytes) {
        if (stream_capturing(stream)) return false;
        if (d_x_i8) retire_or_free(d_x_i8, pool_barriers);
        d_x_i8 = nullptr;
        d_x_i8_bytes = 0;
        x_i8_padded = false;
        ++x_i8_gen;
        int64_t alloc_bytes = std::max<int64_t>(want_bytes, 4ll << 20);
        if (pool_barriers && T >= 1024) {
            alloc_bytes = std::max<int64_t>(alloc_bytes, T * 8192ll);
        }
        if (cudaMalloc((void**) &d_x_i8, (size_t) alloc_bytes + (size_t) kXI8TailGuardBytes) != cudaSuccess) {
            (void) cudaGetLastError();
            d_x_i8 = nullptr;
            const int64_t fallback_bytes = std::max<int64_t>(want_bytes, 4ll << 20);
            if (alloc_bytes > fallback_bytes &&
                cudaMalloc((void**) &d_x_i8, (size_t) fallback_bytes + (size_t) kXI8TailGuardBytes) == cudaSuccess) {
                alloc_bytes = fallback_bytes;
            } else {
                (void) cudaGetLastError();
                d_x_i8 = nullptr;
                if (pool_barriers && has_retired) {
                    flush_retired();
                    alloc_bytes = fallback_bytes;
                    if (cudaMalloc((void**) &d_x_i8, (size_t) alloc_bytes + (size_t) kXI8TailGuardBytes) != cudaSuccess) {
                        (void) cudaGetLastError();
                        d_x_i8 = nullptr;
                        return false;
                    }
                } else {
                    return false;
                }
            }
        }
        (void) cudaMemsetAsync(d_x_i8 + alloc_bytes, 0, (size_t) kXI8TailGuardBytes, (cudaStream_t) stream);
        d_x_i8_bytes = alloc_bytes;
    }

    const int64_t n_grp = K >> 7;
    const size_t want_scales = static_cast<size_t>(T) * static_cast<size_t>(n_grp);
    if (d_sx_i8_cap < want_scales) {
        if (stream_capturing(stream)) return false;
        if (d_sx_i8) retire_or_free(d_sx_i8, pool_barriers);
        d_sx_i8 = nullptr;
        d_sx_i8_cap = 0;
        x_i8_padded = false;
        ++x_i8_gen;
        static constexpr size_t kScaleGuardBytes = 4096u;
        const size_t alloc_elems = std::max<size_t>(want_scales, 4096u);
        const size_t usable_bytes = alloc_elems * sizeof(float);
        if (cudaMalloc((void**) &d_sx_i8, usable_bytes + kScaleGuardBytes) != cudaSuccess) {
            (void) cudaGetLastError();
            d_sx_i8 = nullptr;
            return false;
        }
        (void) cudaMemsetAsync(reinterpret_cast<uint8_t*>(d_sx_i8) + usable_bytes, 0,
                               kScaleGuardBytes, (cudaStream_t) stream);
        d_sx_i8_cap = alloc_elems;
    }

    const bool ticket_reuse = act_ticket != nullptr &&
                              act_ticket->matches_i8(X, T, K, ldx, x_i8_gen, 128);
    if (!ticket_reuse) {
        ++x_i8_gen;
        x_i8_padded = false;
        const int64_t total_grps = T * n_grp;
        const unsigned q_blocks = static_cast<unsigned>((total_grps + 15) / 16);
        f16_per_kgrp128_quantize_i8_kernel<<<q_blocks, 256, 0, (cudaStream_t) stream>>>(
            (const half*) X, d_x_i8, d_sx_i8, T, K, ldx);
        if (act_ticket != nullptr) {
            act_ticket->i8_X = X;
            act_ticket->i8_T = T;
            act_ticket->i8_K = K;
            act_ticket->i8_ldx = ldx;
            act_ticket->x_i8_gen = x_i8_gen;
            act_ticket->i8_kgrp = 128;
            act_ticket->i8_valid = true;
        }
    }

    return launch_i8_gemm_kgrp128_fused(
        d_x_i8, W8I, d_sx_i8, d_scale_w_grp, Y, T, N, K, ldy, beta, dev, (cudaStream_t) stream);
}
#endif


#ifdef _STRATA_AGX_UNDEF_Q4_OPT
#undef STRATA_Q4_OPT
#undef _STRATA_AGX_UNDEF_Q4_OPT
#endif

// ---- Per-Gemm* sidecar state registry (zero new fields in upstream Gemm class!) ----
std::mutex g_gemm_mu;
std::unordered_map<const void*, std::unique_ptr<GemmLaneAState>> g_gemm_states;

GemmLaneAState* get_or_create_gemm_state(const void* key) {
    std::lock_guard<std::mutex> lk(g_gemm_mu);
    auto& slot = g_gemm_states[key];
    if (!slot) slot = std::make_unique<GemmLaneAState>();
    return slot.get();
}

int query_device_cc(int& out_dev) noexcept {
    int dev = -1, maj = 0, mn = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    out_dev = dev;
    return strata::cc_of(maj, mn);
}

void retire_or_free_ptr(GemmLaneAState& st, void* p) noexcept {
    if (!p) return;
    if (pf_pool_barriers_enabled()) st.retired_ptrs.push_back(p);
    else (void) cudaFree(p);
}

void flush_retired_ptrs(GemmLaneAState& st) noexcept {
    if (st.retired_ptrs.empty()) return;
    (void) cudaDeviceSynchronize();
    for (void* p : st.retired_ptrs) (void) cudaFree(p);
    st.retired_ptrs.clear();
}

void destroy_gemm_state(GemmLaneAState& st) noexcept {
    for (auto& e : st.w8_entries) {
        if (e.w8) (void) cudaFree(e.w8);
        if (e.d_inv_scale_w) (void) cudaFree(e.d_inv_scale_w);
    }
    for (auto& e : st.w8i_entries) {
        if (e.w8i) (void) cudaFree(e.w8i);
        if (e.d_scale_w) (void) cudaFree(e.d_scale_w);
    }
    if (st.x_buf) (void) cudaFree(st.x_buf);
    if (st.x_scale_buf) (void) cudaFree(st.x_scale_buf);
    if (st.y_i32_buf) (void) cudaFree(st.y_i32_buf);
    for (void* p : st.retired_ptrs) (void) cudaFree(p);
#ifdef STRATA_AGX_HAVE_CUBLASLT
    if (st.lt_pref) (void) cublasLtMatmulPreferenceDestroy(static_cast<cublasLtMatmulPreference_t>(st.lt_pref));
    if (st.lt_handle) (void) cublasLtDestroy(static_cast<cublasLtHandle_t>(st.lt_handle));
#endif
}

bool ensure_buf(GemmLaneAState& st, void*& buf, size_t& cap, size_t need, void* stream) noexcept {
    if (cap >= need && buf != nullptr) return true;
    if (stream_capturing(stream)) return false;
    retire_or_free_ptr(st, buf);
    buf = nullptr;
    cap = 0;
    const size_t alloc = std::max<size_t>((need + 65535u) & ~size_t{65535u}, 4ull << 20);
    if (cudaMalloc(&buf, alloc) != cudaSuccess) {
        (void) cudaGetLastError();
        if (pf_pool_barriers_enabled() && !st.retired_ptrs.empty()) {
            flush_retired_ptrs(st);
            if (cudaMalloc(&buf, alloc) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        } else {
            return false;
        }
    }
    cap = alloc;
    return true;
}

bool dequant_and_cache_w8i(GemmLaneAState& st, int ggml_type, const void* W_blocks,
                           int64_t N, int64_t K, int k_grp, uint16_t* scratch, int64_t scratch_elems,
                           void* stream, const W8ICacheEntry*& out_entry) noexcept {
    for (const auto& e : st.w8i_entries) {
        if (e.key == W_blocks && e.type == ggml_type && e.n == N && e.k == K && e.k_grp == k_grp) {
            out_entry = &e;
            return true;
        }
    }
    if (stream_capturing(stream) || scratch == nullptr || N * K > scratch_elems) {
        static std::atomic<bool> logged_scr{false};
        if (!stream_capturing(stream) && !logged_scr.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "strata-agx prefill w8i: skip cache (scratch=%p, need=%lld, cap=%lld)\n",
                         (const void*) scratch, (long long) (N * K), (long long) scratch_elems);
        }
        return false;
    }
    const int64_t n_sc = (k_grp > 0) ? (N * (K / k_grp)) : N;
    const int64_t w_bytes = N * K;
    const int64_t sc_bytes = n_sc * (int64_t) sizeof(float);
    size_t fb = 0, tot = 0;
    if (cudaMemGetInfo(&fb, &tot) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (!strata::prefill::live_physical_floor_ok(fb, w_bytes + sc_bytes, w_bytes + sc_bytes)) {
        static std::atomic<bool> logged_flr{false};
        if (!logged_flr.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "strata-agx prefill w8i: skip cache (fb=%zu MiB, need=%lld MiB, floor=800 MiB)\n",
                         fb >> 20, (long long) ((w_bytes + sc_bytes) >> 20));
        }
        return false;
    }

    int8_t* w8i = nullptr;
    float* d_sw = nullptr;
    if (cudaMalloc(&w8i, (size_t) w_bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (cudaMalloc(&d_sw, (size_t) sc_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(w8i);
        return false;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    if (k_grp == 32 && ggml_type == 8) {
        q8_0_unpack_kgrp32_kernel<<<(unsigned)((N * (K / 32) + 7) / 8), 256, 0, cs>>>(
            static_cast<const uint8_t*>(W_blocks), w8i, d_sw, N, K);
    } else {
        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch, stream);
        if (k_grp == 128) {
            const unsigned qb = (unsigned)((N * (K / 128) + 15) / 16);
            f16_per_kgrp128_quantize_i8_kernel<<<qb, 256, 0, cs>>>(
                reinterpret_cast<const half*>(scratch), w8i, d_sw, N, K, K);
        } else if (k_grp == 256) {
            const unsigned qb = (unsigned)((N * (K / 256) + 7) / 8);
            f16_per_kgrp256_quantize_i8_kernel<<<qb, 256, 0, cs>>>(
                reinterpret_cast<const half*>(scratch), w8i, d_sw, N, K, K);
        } else {
            f16_per_row_quantize_i8_kernel<<<(unsigned) N, 256, 0, cs>>>(
                reinterpret_cast<const half*>(scratch), w8i, d_sw, N, K, K);
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaFree(w8i);
        (void) cudaFree(d_sw);
        return false;
    }
    st.w8i_entries.push_back({W_blocks, ggml_type, N, K, k_grp, w8i, d_sw, w_bytes + sc_bytes});
    st.w8i_used += w_bytes + sc_bytes;
    static std::atomic<bool> logged_ok{false};
    if (!logged_ok.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "strata-agx prefill w8i: active (first cached N=%lld K=%lld k_grp=%d type=%d fb_before=%zu MiB)\n",
                     (long long) N, (long long) K, k_grp, ggml_type, fb >> 20);
    }
    out_entry = &st.w8i_entries.back();
    return true;
}

#ifdef STRATA_AGX_HAVE_CUBLASLT
bool ensure_lt_handles(GemmLaneAState& st, size_t ws_bytes) noexcept {
    if (st.lt_handle != nullptr && st.lt_pref != nullptr) return true;
    cublasLtHandle_t lt = nullptr;
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        (void) cublasLtDestroy(lt);
        return false;
    }
    (void) cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &ws_bytes, sizeof(ws_bytes));
    st.lt_handle = lt;
    st.lt_pref = pref;
    return true;
}

bool try_ada_fp8_dense_cache(GemmLaneAState& st, int dev, int cc, void* stream,
                             uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                             const uint16_t* X, int ggml_type, const void* W_blocks, float* Y,
                             int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx) noexcept {
    const auto& fl = flags();
    if (!fl.pf_w8_cache) return false;
    // C-06 mandatory sm_86 guard: refuse Ada FP8 dense cache on Ampere / < sm_89!
    if (!fp8_dense_allowed_on_cc(cc)) {
        if (!st.logged_sm86_fp8_guard) {
            st.logged_sm86_fp8_guard = true;
            std::fprintf(stderr, "agx prefill [C-06]: refusing Ada FP8 dense cache on sm_%d (device %d); using exact FP16\n",
                         cc, dev);
        }
        return false;
    }
    if (T < fp8_dense_min_t_effective() || N < 512 || K < 512 || ((N | K) & 15) != 0) return false;
    const bool safe_for_e4m3 = (N > K) && (ggml_type != 14) && (ggml_type != 8);
    if (strata::prefill::gemm_w8_safe_skip_e4m3(fl.w8_safe_mode, safe_for_e4m3)) return false;
    if (!ensure_lt_handles(st, ws_bytes) || scratch == nullptr || N * K > scratch_elems) return false;

    const bool per_row = fl.pf_w8_per_row || fl.pf_fp8_per_token;
    const W8CacheEntry* found = nullptr;
    for (const auto& e : st.w8_entries) {
        if (e.key == W_blocks && e.type == ggml_type && e.n == N && e.k == K && e.per_row == per_row) {
            found = &e;
            break;
        }
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (found == nullptr) {
        if (st.w8_frozen || stream_capturing(stream)) return false;
        const int64_t w_bytes = N * K;
        const int64_t sc_bytes = per_row ? (N * (int64_t) sizeof(float)) : (int64_t) sizeof(float);
        const int64_t phys = strata::prefill::gemm_w8_entry_phys_bytes(w_bytes);
        const int64_t budget = fl.pf_w8_cache_mib > 0 ? (fl.pf_w8_cache_mib << 20) : (4096ll << 20);
        if (st.w8_used + w_bytes + sc_bytes > budget) return false;
        const int64_t min_bytes = fl.pf_w8_min_weight_mib > 0 ? (fl.pf_w8_min_weight_mib << 20) : 0;
        if (w_bytes < min_bytes) return false;
        const int64_t reserve = fl.w8_reserve_mib > 0 ? (fl.w8_reserve_mib << 20) : strata::prefill::kGemmBootMinLiveFloorBytes;
        size_t fb = 0, tot = 0;
        if (cudaMemGetInfo(&fb, &tot) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (!strata::prefill::live_physical_floor_ok(fb, w_bytes + sc_bytes, phys, reserve)) return false;

        uint8_t* w8 = nullptr;
        float* d_inv = nullptr;
        if (cudaMalloc(&w8, (size_t) w_bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (cudaMalloc(&d_inv, (size_t) sc_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFree(w8);
            return false;
        }
        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch, stream);
        if (per_row) {
            w16_per_row_quantize_e4m3_kernel<<<(unsigned) N, 256, 0, cs>>>(
                reinterpret_cast<const half*>(scratch), w8, d_inv, N, K);
        } else {
            float* d_amax = d_inv;
            (void) cudaMemsetAsync(d_amax, 0, sizeof(float), cs);
            w16_amax_kernel<<<256, 256, 0, cs>>>(reinterpret_cast<const half*>(scratch), N * K, d_amax);
            w16_scale_and_quantize_vectorized_kernel<<<256, 256, 0, cs>>>(
                reinterpret_cast<const half*>(scratch), w8, N * K, d_amax, d_inv);
        }
        if (cudaGetLastError() != cudaSuccess) {
            (void) cudaFree(w8);
            (void) cudaFree(d_inv);
            return false;
        }
        st.w8_entries.push_back({W_blocks, ggml_type, N, K, w8, d_inv, per_row, w_bytes + sc_bytes, phys});
        st.w8_used += w_bytes + sc_bytes;
        st.w8_phys_used += phys;
        st.w8_scale_bytes += sc_bytes;
        found = &st.w8_entries.back();
    }

    const int64_t eff_ldx = ldx > 0 ? ldx : K;
    const int64_t eff_ldy = ldy > 0 ? ldy : N;
    const size_t x8_bytes = (size_t) T * (size_t) K;
    const size_t xsc_bytes = (size_t) (per_row ? T : 1) * sizeof(float);
    const size_t y_bytes = (size_t) T * (size_t) N * sizeof(float);
    if (!ensure_buf(st, st.x_buf, st.x_cap, x8_bytes, stream) ||
        !ensure_buf(st, st.x_scale_buf, st.x_scale_cap, xsc_bytes, stream) ||
        (per_row && !ensure_buf(st, st.y_i32_buf, st.y_i32_cap, y_bytes, stream))) {
        return false;
    }

    auto* x8 = static_cast<uint8_t*>(st.x_buf);
    auto* d_sx = static_cast<float*>(st.x_scale_buf);
    if (per_row) {
        x16_per_token_quantize_e4m3_kernel<<<(unsigned) T, 256, 0, cs>>>(
            reinterpret_cast<const half*>(X), x8, d_sx, T, K, eff_ldx);
    } else {
        (void) cudaMemsetAsync(d_sx, 0, sizeof(float), cs);
        x16_amax_kernel<<<256, 256, 0, cs>>>(reinterpret_cast<const half*>(X), T, K, eff_ldx, d_sx);
        x16_scale_and_quantize_vectorized_kernel<<<256, 256, 0, cs>>>(
            reinterpret_cast<const half*>(X), x8, T, K, eff_ldx, d_sx, d_sx, d_sx);
    }

    cublasLtMatmulDescOpaque_t opDesc{};
    cublasLtMatmulDescInit(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(&opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(&opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    if (fl.fp8_fast_accum) {
        const int8_t fast_acc = 1;
        cublasLtMatmulDescSetAttribute(&opDesc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc, sizeof(fast_acc));
    }
    if (!per_row) {
        cublasLtMatmulDescSetAttribute(&opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                       &found->d_inv_scale_w, sizeof(found->d_inv_scale_w));
        cublasLtMatmulDescSetAttribute(&opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_sx, sizeof(d_sx));
    }

    cublasLtMatrixLayoutOpaque_t aLayout{}, bLayout{}, cLayout{};
    cublasLtMatrixLayoutInit(&aLayout, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) N, (int64_t) K);
    cublasLtMatrixLayoutInit(&bLayout, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) T, (int64_t) K);
    cublasLtMatrixLayoutInit(&cLayout, CUDA_R_32F, (uint64_t) N, (uint64_t) T, per_row ? (int64_t) N : (int64_t) eff_ldy);

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    if (cublasLtMatmulAlgoGetHeuristic(static_cast<cublasLtHandle_t>(st.lt_handle), &opDesc,
                                       &aLayout, &bLayout, &cLayout, &cLayout,
                                       static_cast<cublasLtMatmulPreference_t>(st.lt_pref),
                                       1, &heur, &returned) != CUBLAS_STATUS_SUCCESS || returned == 0) {
        return false;
    }

    const float alpha = 1.0f;
    const float lt_beta = per_row ? 0.0f : beta;
    void* out_ptr = per_row ? st.y_i32_buf : static_cast<void*>(Y);
    if (cublasLtMatmul(static_cast<cublasLtHandle_t>(st.lt_handle), &opDesc,
                       &alpha, found->w8, &aLayout, x8, &bLayout,
                       &lt_beta, out_ptr, &cLayout, out_ptr, &cLayout,
                       &heur.algo, workspace, ws_bytes, cs) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    if (per_row) {
        if (beta == 0.0f) {
            y32_per_token_scale_copy_epilogue_kernel<<<(unsigned) T, 256, 0, cs>>>(
                Y, static_cast<const float*>(st.y_i32_buf), d_sx, found->d_inv_scale_w, T, N, eff_ldy);
        } else {
            y32_per_token_accum_epilogue_kernel<<<(unsigned) T, 256, 0, cs>>>(
                Y, static_cast<const float*>(st.y_i32_buf), d_sx, found->d_inv_scale_w, T, N, eff_ldy, beta);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}
#endif

}  // namespace

void gemm_destroy(const void* gemm_key) noexcept {
    std::unique_ptr<GemmLaneAState> owned;
    {
        std::lock_guard<std::mutex> lk(g_gemm_mu);
        auto it = g_gemm_states.find(gemm_key);
        if (it == g_gemm_states.end()) return;
        owned = std::move(it->second);
        g_gemm_states.erase(it);
    }
    if (owned) destroy_gemm_state(*owned);
}

void gemm_invalidate_x(const void* gemm_key) noexcept {
    std::lock_guard<std::mutex> lk(g_gemm_mu);
    auto it = g_gemm_states.find(gemm_key);
    if (it != g_gemm_states.end() && it->second) {
        it->second->cached_x = nullptr;
        it->second->cached_kgrp = -1;
        ++it->second->cached_act_epoch;
    }
}

void gemm_rebind(const void* gemm_key, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) noexcept {
    gemm_invalidate_x(gemm_key);
    std::lock_guard<std::mutex> lk(g_gemm_mu);
    auto& slot = g_gemm_states[gemm_key];
    if (!slot) slot = std::make_unique<GemmLaneAState>();
    slot->scratch = scratch;
    slot->scratch_elems = scratch_elems;
    slot->workspace = workspace;
    slot->ws_bytes = ws_bytes;
}

bool gemm_check_and_sync_act_epoch(const void* gemm_key, const void* stream) noexcept {
    const uint64_t cur = current_act_write_epoch(stream);
    std::lock_guard<std::mutex> lk(g_gemm_mu);
    auto& slot = g_gemm_states[gemm_key];
    if (!slot) {
        slot = std::make_unique<GemmLaneAState>();
        slot->last_upstream_act_epoch = cur;
        return false;
    }
    if (slot->last_upstream_act_epoch != cur) {
        slot->last_upstream_act_epoch = cur;
        slot->cached_x = nullptr;
        slot->cached_kgrp = -1;
        ++slot->cached_act_epoch;
        return true;
    }
    return false;
}

bool try_gemm_native(const void* gemm_key, void*, void* stream,
                     uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                     const uint16_t* X, int ggml_type, const void* W_blocks, float* Y,
                     int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx) {
    const auto& fl = flags();
    const bool any_i8 = fl.gemm_fused_scale_epilogue || fl.shexp_imma || fl.w8i8_mode > 0 ||
                        fl.w8i8_t256 > 0 || fl.w8i8_kgrp > 0;
    const bool any_fp8 = fl.pf_w8_cache;
    if (!any_i8 && !any_fp8) return false;
    if (T <= 0 || N <= 0 || K <= 0 || X == nullptr || W_blocks == nullptr || Y == nullptr) return false;
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;

    int dev = -1;
    const int cc = query_device_cc(dev);
    if (cc < 80) return false;

    GemmLaneAState* st = get_or_create_gemm_state(gemm_key);
    st->device = dev;
    st->cc = cc;

    const int eff_kgrp = w8i8_kgrp_effective(T);
    const bool shexp_q8_ok = T >= 256 &&
        strata::prefill::gemm_w8i_shexp_q8_eligible(fl.shexp_imma, ggml_type, N, K);
    const bool kgrp128_ok = (eff_kgrp == 2) &&
        (K >= N) && (K >= 128) && ((K & 127) == 0) && ((N & 3) == 0);
    const bool kgrp256_ok = (eff_kgrp == 1 || shexp_q8_ok) &&
        (K >= 256) && ((K & 255) == 0) && ((N & 3) == 0) &&
        (shexp_q8_ok || strata::prefill::gemm_w8i_kgrp_eligible(eff_kgrp == 1, N, K));

    if (any_i8 && T >= 256) {
        if (fl.w8_safe_mode > 0 && strata::prefill::gemm_w8i_shexp_down_shape(ggml_type, N, K)) {
            return false;
        }
        if (shexp_q8_ok && ggml_type == 8 && (K & 63) == 0 && (N & 3) == 0 && device_supports_sm80_i8_kgrp32(dev)) {
            const W8ICacheEntry* ent = nullptr;
            if (dequant_and_cache_w8i(*st, ggml_type, W_blocks, N, K, 32, scratch, scratch_elems, stream, ent)) {
                auto* x_p = reinterpret_cast<int8_t*>(st->x_buf);
                int64_t x_b = (int64_t) st->x_cap;
                auto* sx_p = static_cast<float*>(st->x_scale_buf);
                size_t sx_c = st->x_scale_cap / sizeof(float);
                bool x_pad = false;
                auto retire = [&](void* p, bool) { retire_or_free_ptr(*st, p); };
                auto flush = [&]() { flush_retired_ptrs(*st); };
                const bool ok = exec_gemm_i8_kgrp32(
                    x_p, x_b, sx_p, sx_c, st->cached_act_epoch, x_pad, !st->retired_ptrs.empty(),
                    retire, flush, dev, stream, X, ent->w8i, ent->d_scale_w, Y, T, N, K, ldy, beta, ldx, nullptr);
                st->x_buf = x_p;
                st->x_cap = (size_t) x_b;
                st->x_scale_buf = sx_p;
                st->x_scale_cap = sx_c * sizeof(float);
                if (ok) return true;
            }
        }
        if (kgrp128_ok && device_supports_sm80_i8_kgrp128(dev)) {
            const W8ICacheEntry* ent = nullptr;
            if (dequant_and_cache_w8i(*st, ggml_type, W_blocks, N, K, 128, scratch, scratch_elems, stream, ent)) {
                auto* x_p = reinterpret_cast<int8_t*>(st->x_buf);
                int64_t x_b = (int64_t) st->x_cap;
                auto* sx_p = static_cast<float*>(st->x_scale_buf);
                size_t sx_c = st->x_scale_cap / sizeof(float);
                bool x_pad = false;
                auto retire = [&](void* p, bool) { retire_or_free_ptr(*st, p); };
                auto flush = [&]() { flush_retired_ptrs(*st); };
                const bool ok = exec_gemm_i8_kgrp128(
                    x_p, x_b, sx_p, sx_c, st->cached_act_epoch, x_pad, !st->retired_ptrs.empty(),
                    retire, flush, dev, stream, X, ent->w8i, ent->d_scale_w, Y, T, N, K, ldy, beta, ldx, nullptr);
                st->x_buf = x_p;
                st->x_cap = (size_t) x_b;
                st->x_scale_buf = sx_p;
                st->x_scale_cap = sx_c * sizeof(float);
                if (ok) return true;
            }
        }
        if (kgrp256_ok && device_supports_sm80_i8_kgrp256(dev)) {
            const W8ICacheEntry* ent = nullptr;
            if (dequant_and_cache_w8i(*st, ggml_type, W_blocks, N, K, 256, scratch, scratch_elems, stream, ent)) {
                const int64_t n_grp = K >> 8;
                if (ensure_buf(*st, st->x_buf, st->x_cap, (size_t)(T * K), stream) &&
                    ensure_buf(*st, st->x_scale_buf, st->x_scale_cap, (size_t)(T * n_grp) * sizeof(float), stream)) {
                    const unsigned qb = (unsigned)((T * n_grp + 7) / 8);
                    f16_per_kgrp256_quantize_i8_kernel<<<qb, 256, 0, static_cast<cudaStream_t>(stream)>>>(
                        reinterpret_cast<const half*>(X), static_cast<int8_t*>(st->x_buf),
                        static_cast<float*>(st->x_scale_buf), T, K, ldx);
                    if (launch_i8_gemm_kgrp256_fused(
                            static_cast<int8_t*>(st->x_buf), ent->w8i,
                            static_cast<float*>(st->x_scale_buf), ent->d_scale_w,
                            Y, T, N, K, ldy, beta, dev, static_cast<cudaStream_t>(stream))) {
                        return true;
                    }
                }
            }
        }
        const bool per_row_safe = strata::prefill::gemm_w8i_t256_shape_safe(fl.w8_safe_mode, N, K);
        if ((fl.gemm_fused_scale_epilogue || fl.w8i8_mode > 0 || fl.w8i8_t256 > 0) &&
            per_row_safe && N >= 512 && K >= 512 && ((N | K) & 3) == 0 &&
            device_supports_sm80_i8_fused(dev)) {
            const W8ICacheEntry* ent = nullptr;
            if (dequant_and_cache_w8i(*st, ggml_type, W_blocks, N, K, 0, scratch, scratch_elems, stream, ent)) {
                if (ensure_buf(*st, st->x_buf, st->x_cap, (size_t)(T * K), stream) &&
                    ensure_buf(*st, st->x_scale_buf, st->x_scale_cap, (size_t) T * sizeof(float), stream)) {
                    f16_per_row_quantize_i8_kernel<<<(unsigned) T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
                        reinterpret_cast<const half*>(X), static_cast<int8_t*>(st->x_buf),
                        static_cast<float*>(st->x_scale_buf), T, K, ldx);
                    if (launch_i8_gemm_fused_scale_epilogue(
                            static_cast<int8_t*>(st->x_buf), ent->w8i,
                            static_cast<float*>(st->x_scale_buf), ent->d_scale_w,
                            Y, T, N, K, ldy, beta, dev, static_cast<cudaStream_t>(stream))) {
                        return true;
                    }
                }
            }
        }
    }

#ifdef STRATA_AGX_HAVE_CUBLASLT
    if (any_fp8) {
        if (try_ada_fp8_dense_cache(*st, dev, cc, stream, scratch, scratch_elems, workspace, ws_bytes,
                                    X, ggml_type, W_blocks, Y, T, N, K, ldy, beta, ldx)) {
            return true;
        }
    }
#else
    (void) workspace; (void) ws_bytes;
    if (any_fp8 && !fp8_dense_allowed_on_cc(cc) && !st->logged_sm86_fp8_guard) {
        st->logged_sm86_fp8_guard = true;
        std::fprintf(stderr, "agx prefill [C-06]: refusing Ada FP8 dense cache on sm_%d (device %d)\n", cc, dev);
    }
#endif
    return false;
}

bool try_gemm_native_i8_bf16_out(const void* gemm_key, void* stream,
                                 uint16_t* scratch, int64_t scratch_elems,
                                 const uint16_t* X, int ggml_type, const void* W_blocks,
                                 uint16_t* Y_bf16, int64_t T, int64_t N, int64_t K) {
    if (!gdn_bf16out_effective(T) || !X || !W_blocks || !Y_bf16) return false;
    if (N < 512 || K < 512 || ((N | K) & 3) != 0) return false;
    int dev = -1;
    const int cc = query_device_cc(dev);
    if (cc < 80 || !device_supports_sm80_i8_fused(dev)) return false;

    GemmLaneAState* st = get_or_create_gemm_state(gemm_key);
    if (scratch == nullptr || scratch_elems <= 0) {
        scratch = st->scratch;
        scratch_elems = st->scratch_elems;
    }
    const W8ICacheEntry* ent = nullptr;
    if (!dequant_and_cache_w8i(*st, ggml_type, W_blocks, N, K, 0, scratch, scratch_elems, stream, ent)) return false;
    if (!ensure_buf(*st, st->x_buf, st->x_cap, (size_t)(T * K), stream) ||
        !ensure_buf(*st, st->x_scale_buf, st->x_scale_cap, (size_t) T * sizeof(float), stream)) {
        return false;
    }
    f16_per_row_quantize_i8_kernel<<<(unsigned) T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const half*>(X), static_cast<int8_t*>(st->x_buf),
        static_cast<float*>(st->x_scale_buf), T, K, K);
    return launch_i8_gemm_fused_scale_epilogue_bf16(
        static_cast<int8_t*>(st->x_buf), ent->w8i,
        static_cast<float*>(st->x_scale_buf), ent->d_scale_w,
        Y_bf16, T, N, K, N, dev, static_cast<cudaStream_t>(stream));
}

bool launch_i8_gemm_fused_scale_epilogue_agx(const int8_t* X_i8, const float* scale_x,
                                             const int8_t* W_i8, const float* scale_w,
                                             float* Y, int64_t T, int64_t N, int64_t K,
                                             int64_t ldy, float beta, void* stream) {
    int dev = -1;
    if (query_device_cc(dev) < 80) return false;
    return launch_i8_gemm_fused_scale_epilogue(
        X_i8, W_i8, scale_x, scale_w, Y, T, N, K, ldy > 0 ? ldy : N, beta, dev, static_cast<cudaStream_t>(stream));
}

bool launch_i8_gemm_kgrp128_agx(const uint16_t* X_f16, const int8_t* W_i8, const float* scale_w_grp,
                                float* Y, int64_t T, int64_t N, int64_t K,
                                int64_t ldy, float beta, void* stream) {
    int dev = -1;
    if (query_device_cc(dev) < 80 || (K & 127) != 0) return false;
    GemmLaneAState st;
    const int64_t n_grp = K >> 7;
    if (!ensure_buf(st, st.x_buf, st.x_cap, (size_t)(T * K), stream) ||
        !ensure_buf(st, st.x_scale_buf, st.x_scale_cap, (size_t)(T * n_grp) * sizeof(float), stream)) {
        destroy_gemm_state(st);
        return false;
    }
    const unsigned qb = (unsigned)((T * n_grp + 15) / 16);
    f16_per_kgrp128_quantize_i8_kernel<<<qb, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const half*>(X_f16), static_cast<int8_t*>(st.x_buf),
        static_cast<float*>(st.x_scale_buf), T, K, K);
    const bool ok = launch_i8_gemm_kgrp128_fused(
        static_cast<int8_t*>(st.x_buf), W_i8,
        static_cast<float*>(st.x_scale_buf), scale_w_grp,
        Y, T, N, K, ldy > 0 ? ldy : N, beta, dev, static_cast<cudaStream_t>(stream));
    (void) cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    destroy_gemm_state(st);
    return ok;
}

bool launch_i8_gemm_kgrp256_agx(const uint16_t* X_f16, const int8_t* W_i8, const float* scale_w_grp,
                                float* Y, int64_t T, int64_t N, int64_t K,
                                int64_t ldy, float beta, void* stream) {
    int dev = -1;
    if (query_device_cc(dev) < 80 || (K & 255) != 0) return false;
    GemmLaneAState st;
    const int64_t n_grp = K >> 8;
    if (!ensure_buf(st, st.x_buf, st.x_cap, (size_t)(T * K), stream) ||
        !ensure_buf(st, st.x_scale_buf, st.x_scale_cap, (size_t)(T * n_grp) * sizeof(float), stream)) {
        destroy_gemm_state(st);
        return false;
    }
    const unsigned qb = (unsigned)((T * n_grp + 7) / 8);
    f16_per_kgrp256_quantize_i8_kernel<<<qb, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const half*>(X_f16), static_cast<int8_t*>(st.x_buf),
        static_cast<float*>(st.x_scale_buf), T, K, K);
    const bool ok = launch_i8_gemm_kgrp256_fused(
        static_cast<int8_t*>(st.x_buf), W_i8,
        static_cast<float*>(st.x_scale_buf), scale_w_grp,
        Y, T, N, K, ldy > 0 ? ldy : N, beta, dev, static_cast<cudaStream_t>(stream));
    (void) cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    destroy_gemm_state(st);
    return ok;
}

bool launch_i8_gemm_kgrp32_q8_agx(const uint16_t* X_f16, const void* W_q8_0,
                                  float* Y, int64_t T, int64_t N, int64_t K,
                                  int64_t ldy, float beta, void* stream) {
    int dev = -1;
    if (query_device_cc(dev) < 80 || (K & 63) != 0) return false;
    GemmLaneAState st;
    int8_t* w8i = nullptr;
    float* d_sw = nullptr;
    const size_t n_sc = (size_t)(N * (K / 32));
    if (cudaMalloc(&w8i, (size_t)(N * K)) != cudaSuccess) return false;
    if (cudaMalloc(&d_sw, n_sc * sizeof(float)) != cudaSuccess) { (void) cudaFree(w8i); return false; }
    auto cs = static_cast<cudaStream_t>(stream);
    q8_0_unpack_kgrp32_kernel<<<(unsigned)((n_sc + 7) / 8), 256, 0, cs>>>(
        static_cast<const uint8_t*>(W_q8_0), w8i, d_sw, N, K);
    const size_t n_xsc = (size_t)(T * (K / 32));
    bool ok = false;
    if (ensure_buf(st, st.x_buf, st.x_cap, (size_t)(T * K), stream) &&
        ensure_buf(st, st.x_scale_buf, st.x_scale_cap, n_xsc * sizeof(float), stream)) {
        const unsigned qb = (unsigned)((n_xsc + 31) / 32);
        f16_per_kgrp32_quantize_i8_kernel<<<qb, 256, 0, cs>>>(
            reinterpret_cast<const half*>(X_f16), static_cast<int8_t*>(st.x_buf),
            static_cast<float*>(st.x_scale_buf), T, K, K);
        ok = launch_i8_gemm_kgrp32_fused(
            static_cast<int8_t*>(st.x_buf), w8i,
            static_cast<float*>(st.x_scale_buf), d_sw,
            Y, T, N, K, ldy > 0 ? ldy : N, beta, dev, cs);
    }
    (void) cudaStreamSynchronize(cs);
    (void) cudaFree(w8i);
    (void) cudaFree(d_sw);
    destroy_gemm_state(st);
    return ok;
}

}  // namespace strata::agx::prefill

#endif  // STRATA_AGX_EXT && !HIP
