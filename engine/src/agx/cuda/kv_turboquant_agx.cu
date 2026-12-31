// src/agx/cuda/kv_turboquant_agx.cu - Zero-Reg-Spill sm_86 / sm_89 Online RHT-256 TurboQuant KV Compression
// & Fused QSA Decode Attention Sidecar (opt-in STRATA_KV_TURBOQUANT=1..6, default=0).
//
// Self-contained -rdc=false CUDA TU compiled into strata_kernels by agx_extensions.cmake.
// Design invariants for guaranteed 0 B ptxas reg-spills on sm_86 and sm_89:
//   - 1 warp (32 lanes) owns 1 head (256 dims = 8 registers/lane); 0 shared memory needed.
//   - Orthonormal FWHT-256 in registers fused with 1-cycle Rademacher sign XOR (D_rot / D_qjl).
//   - Branchless binary-search Lloyd-Max Beta(256) encoders (compile-time float constants).
//   - 1-instruction warp-shuffle centroid LUT (__shfl_sync) for dequantize (0 SMEM, 0 local arrays).
//   - Coalesced lane-major bit-packed structs (32B/64B/128B warp transactions, 4B aligned).

#include "strata/agx/env.hpp"
#include "strata/agx/kv_turboquant.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace strata::agx::cuda {
namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

/// In-register orthonormal 256-point Fast Walsh-Hadamard Transform (scale = 1/16, self-inverse).
/// Lane `lane` holds elements `i * 32 + lane` for i = 0..7.
__device__ __forceinline__ void warp_fwht256_inplace(float (&reg)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] *= (1.0f / 16.0f);

    // Low 5 butterfly stages across warp lanes.
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = reg[j];
            const float v2 = __shfl_xor_sync(0xFFFFFFFFu, v, h, 32);
            reg[j] = ((lane & h) == 0) ? (v + v2) : (v2 - v);
        }
    }

    // High 3 butterfly stages across each lane's 8 registers.
#pragma unroll
    for (int h = 32; h < 256; h <<= 1) {
        const int step = h >> 5;
#pragma unroll
        for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

/// Apply Rademacher D_rot sign flip to lane's 8 registers (1-cycle XOR per element).
__device__ __forceinline__ void warp_apply_rht_signs(float (&reg)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        reg[i] = tq_apply_sign_bit(reg[i], tq_rht_sign_word(i), lane);
    }
}

/// Apply independent Rademacher D_qjl sign flip to lane's 8 registers.
__device__ __forceinline__ void warp_apply_qjl_signs(float (&reg)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        reg[i] = tq_apply_sign_bit(reg[i], tq_qjl_sign_word(i), lane);
    }
}

/// Preload per-lane centroid register for 1-instruction __shfl_sync LUT dequantize (0 B ptxas reg-spills).
__device__ __forceinline__ float preload_lut_2b(int lane) { return tq_centroid_2b(static_cast<uint32_t>(lane & 3)); }
__device__ __forceinline__ float preload_lut_3b(int lane) { return tq_centroid_3b(static_cast<uint32_t>(lane & 7)); }
__device__ __forceinline__ float preload_lut_4b(int lane) { return tq_centroid_4b(static_cast<uint32_t>(lane & 15)); }

__device__ __forceinline__ uint16_t f32_to_f16_dev(float x) {
    if (isfinite(x)) {
        x = fminf(fmaxf(x, -65504.0f), 65504.0f);
    }
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ float f16_to_f32_dev(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// =================================================================================================
// 1. Standalone Randomized Hadamard Transform RHT-256 (Forward & Inverse)
// =================================================================================================

template <bool INVERSE>
__global__ void __launch_bounds__(128, 4)
tq_rht256_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float* rsrc = src + r * kTqHeadDim;
    float* rdst = dst + r * kTqHeadDim;

    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = rsrc[i * 32 + lane];

    if constexpr (!INVERSE) {
        warp_apply_rht_signs(reg, lane);
        warp_fwht256_inplace(reg, lane);
    } else {
        warp_fwht256_inplace(reg, lane);
        warp_apply_rht_signs(reg, lane);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) rdst[i * 32 + lane] = reg[i];
}

// =================================================================================================
// 2. 4-Bit & 3-Bit Beta(256) Lloyd-Max MSE Quantize / Dequantize Kernels
// =================================================================================================

template <bool APPLY_RHT>
__global__ void __launch_bounds__(128, 4)
tq_quantize_4mse_kernel(const float* __restrict__ src, TqHead4Mse* __restrict__ dst, int64_t n_rows) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float* rsrc = src + r * kTqHeadDim;

    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = rsrc[i * 32 + lane];

    if constexpr (APPLY_RHT) {
        warp_apply_rht_signs(reg, lane);
        warp_fwht256_inplace(reg, lane);
    }

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(reg[i], reg[i], ss);
    const float norm = sqrtf(warp_sum_f32(ss));
    const uint16_t nf16 = f32_to_f16_dev(norm);
    const float norm_q = f16_to_f32_dev(nf16);
    const float inv = (norm_q > 0.0f) ? (16.0f / norm_q) : 0.0f;

    uint32_t packed = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed |= (tq_encode_4b(reg[i] * inv) << (4 * i));
    }

    TqHead4Mse* out = dst + r;
    if (lane == 0) {
        out->norm_f16 = nf16;
        out->pad_f16 = 0u;
    }
    out->q4[lane] = packed;
}

template <bool APPLY_INV_RHT>
__global__ void __launch_bounds__(128, 4)
tq_dequantize_4mse_kernel(const TqHead4Mse* __restrict__ src, float* __restrict__ dst, int64_t n_rows) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float lut4 = preload_lut_4b(lane);

    const TqHead4Mse* in = src + r;
    const float sc = f16_to_f32_dev(in->norm_f16) * (1.0f / 16.0f);
    const uint32_t packed = in->q4[lane];

    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = (packed >> (4 * i)) & 15u;
        reg[i] = __shfl_sync(0xFFFFFFFFu, lut4, static_cast<int>(code)) * sc;
    }

    if constexpr (APPLY_INV_RHT) {
        warp_fwht256_inplace(reg, lane);
        warp_apply_rht_signs(reg, lane);
    }

    float* rdst = dst + r * kTqHeadDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) rdst[i * 32 + lane] = reg[i];
}

template <bool APPLY_RHT>
__global__ void __launch_bounds__(128, 4)
tq_quantize_3mse_kernel(const float* __restrict__ src, TqHead3Mse* __restrict__ dst, int64_t n_rows) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float* rsrc = src + r * kTqHeadDim;

    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = rsrc[i * 32 + lane];

    if constexpr (APPLY_RHT) {
        warp_apply_rht_signs(reg, lane);
        warp_fwht256_inplace(reg, lane);
    }

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(reg[i], reg[i], ss);
    const float norm = sqrtf(warp_sum_f32(ss));
    const uint16_t nf16 = f32_to_f16_dev(norm);
    const float norm_q = f16_to_f32_dev(nf16);
    const float inv = (norm_q > 0.0f) ? (16.0f / norm_q) : 0.0f;

    uint32_t p_lo2 = 0u;
    uint32_t p_hi1 = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = tq_encode_3b(reg[i] * inv);
        p_lo2 |= ((code & 3u) << (2 * i));
        p_hi1 |= (((code >> 2) & 1u) << i);
    }

    TqHead3Mse* out = dst + r;
    if (lane == 0) {
        out->norm_f16 = nf16;
        out->pad_f16 = 0u;
    }
    out->lo2[lane] = static_cast<uint16_t>(p_lo2);
    out->hi1[lane] = static_cast<uint8_t>(p_hi1);
}

template <bool APPLY_INV_RHT>
__global__ void __launch_bounds__(128, 4)
tq_dequantize_3mse_kernel(const TqHead3Mse* __restrict__ src, float* __restrict__ dst, int64_t n_rows) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float lut3 = preload_lut_3b(lane);

    const TqHead3Mse* in = src + r;
    const float sc = f16_to_f32_dev(in->norm_f16) * (1.0f / 16.0f);
    const uint32_t p_lo2 = static_cast<uint32_t>(in->lo2[lane]);
    const uint32_t p_hi1 = static_cast<uint32_t>(in->hi1[lane]);

    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = ((p_lo2 >> (2 * i)) & 3u) | (((p_hi1 >> i) & 1u) << 2);
        reg[i] = __shfl_sync(0xFFFFFFFFu, lut3, static_cast<int>(code)) * sc;
    }

    if constexpr (APPLY_INV_RHT) {
        warp_fwht256_inplace(reg, lane);
        warp_apply_rht_signs(reg, lane);
    }

    float* rdst = dst + r * kTqHeadDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) rdst[i * 32 + lane] = reg[i];
}

// =================================================================================================
// 3. Single-Pass Fused TurboQuant_prod Quantizers (RHT-256 -> Lloyd-Max -> Residual -> Orth-SRHT-QJL)
// =================================================================================================

template <bool APPLY_RHT>
__global__ void __launch_bounds__(128, 4)
tq_quantize_3prod_kernel(const float* __restrict__ src, TqHead3Prod* __restrict__ dst, int64_t n_rows) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float lut2 = preload_lut_2b(lane);
    const float* rsrc = src + r * kTqHeadDim;

    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = rsrc[i * 32 + lane];

    if constexpr (APPLY_RHT) {
        warp_apply_rht_signs(reg, lane);
        warp_fwht256_inplace(reg, lane);
    }

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(reg[i], reg[i], ss);
    const uint16_t nf16 = f32_to_f16_dev(sqrtf(warp_sum_f32(ss)));
    const float norm_q = f16_to_f32_dev(nf16);
    const float inv = (norm_q > 0.0f) ? (16.0f / norm_q) : 0.0f;
    const float sc = norm_q * (1.0f / 16.0f);

    uint32_t p_q2 = 0u;
    float rss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = tq_encode_2b(reg[i] * inv);
        p_q2 |= (code << (2 * i));
        const float hat = __shfl_sync(0xFFFFFFFFu, lut2, static_cast<int>(code)) * sc;
        reg[i] -= hat;  // residual in-place.
        rss = fmaf(reg[i], reg[i], rss);
    }

    const uint16_t rnf16 = f32_to_f16_dev(sqrtf(warp_sum_f32(rss)));
    warp_apply_qjl_signs(reg, lane);
    warp_fwht256_inplace(reg, lane);

    uint32_t qbits = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (reg[i] >= 0.0f) qbits |= (1u << i);
    }

    TqHead3Prod* out = dst + r;
    if (lane == 0) {
        out->norm_f16 = nf16;
        out->rnorm_f16 = rnf16;
    }
    out->q2[lane] = static_cast<uint16_t>(p_q2);
    out->qjl[lane] = static_cast<uint8_t>(qbits);
}

template <bool APPLY_RHT>
__global__ void __launch_bounds__(128, 4)
tq_quantize_4prod_kernel(const float* __restrict__ src, TqHead4Prod* __restrict__ dst, int64_t n_rows) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float lut3 = preload_lut_3b(lane);
    const float* rsrc = src + r * kTqHeadDim;

    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = rsrc[i * 32 + lane];

    if constexpr (APPLY_RHT) {
        warp_apply_rht_signs(reg, lane);
        warp_fwht256_inplace(reg, lane);
    }

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(reg[i], reg[i], ss);
    const uint16_t nf16 = f32_to_f16_dev(sqrtf(warp_sum_f32(ss)));
    const float norm_q = f16_to_f32_dev(nf16);
    const float inv = (norm_q > 0.0f) ? (16.0f / norm_q) : 0.0f;
    const float sc = norm_q * (1.0f / 16.0f);

    uint32_t p_lo2 = 0u;
    uint32_t p_hi1 = 0u;
    float rss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = tq_encode_3b(reg[i] * inv);
        p_lo2 |= ((code & 3u) << (2 * i));
        p_hi1 |= (((code >> 2) & 1u) << i);
        const float hat = __shfl_sync(0xFFFFFFFFu, lut3, static_cast<int>(code)) * sc;
        reg[i] -= hat;
        rss = fmaf(reg[i], reg[i], rss);
    }

    const uint16_t rnf16 = f32_to_f16_dev(sqrtf(warp_sum_f32(rss)));
    warp_apply_qjl_signs(reg, lane);
    warp_fwht256_inplace(reg, lane);

    uint32_t qbits = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (reg[i] >= 0.0f) qbits |= (1u << i);
    }

    TqHead4Prod* out = dst + r;
    if (lane == 0) {
        out->norm_f16 = nf16;
        out->rnorm_f16 = rnf16;
    }
    out->lo2[lane] = static_cast<uint16_t>(p_lo2);
    out->hi1_qjl[lane] = static_cast<uint16_t>(p_hi1 | (qbits << 8));
}

template <bool APPLY_RHT>
__global__ void __launch_bounds__(128, 4)
tq_quantize_5prod_kernel(const float* __restrict__ src, TqHead5Prod* __restrict__ dst, int64_t n_rows) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float lut4 = preload_lut_4b(lane);
    const float* rsrc = src + r * kTqHeadDim;

    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = rsrc[i * 32 + lane];

    if constexpr (APPLY_RHT) {
        warp_apply_rht_signs(reg, lane);
        warp_fwht256_inplace(reg, lane);
    }

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(reg[i], reg[i], ss);
    const uint16_t nf16 = f32_to_f16_dev(sqrtf(warp_sum_f32(ss)));
    const float norm_q = f16_to_f32_dev(nf16);
    const float inv = (norm_q > 0.0f) ? (16.0f / norm_q) : 0.0f;
    const float sc = norm_q * (1.0f / 16.0f);

    uint32_t p_q4 = 0u;
    float rss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = tq_encode_4b(reg[i] * inv);
        p_q4 |= (code << (4 * i));
        const float hat = __shfl_sync(0xFFFFFFFFu, lut4, static_cast<int>(code)) * sc;
        reg[i] -= hat;
        rss = fmaf(reg[i], reg[i], rss);
    }

    const uint16_t rnf16 = f32_to_f16_dev(sqrtf(warp_sum_f32(rss)));
    warp_apply_qjl_signs(reg, lane);
    warp_fwht256_inplace(reg, lane);

    uint32_t qbits = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (reg[i] >= 0.0f) qbits |= (1u << i);
    }

    TqHead5Prod* out = dst + r;
    if (lane == 0) {
        out->norm_f16 = nf16;
        out->rnorm_f16 = rnf16;
    }
    out->q4[lane] = p_q4;
    out->qjl[lane] = static_cast<uint8_t>(qbits);
}

// =================================================================================================
// 4. Fused Warp Inner-Product Scoring & Online-Softmax Decode Attention Helpers
// =================================================================================================

template <int MODE_INT>
__device__ __forceinline__ float tq_dot_key_warp(const float (&q_rot)[8], const float (&q_qjl)[8],
                                                 const void* k_packed, size_t kv_idx,
                                                 int lane, float lut_k) {
    if constexpr (MODE_INT == static_cast<int>(TqMode::kTq4Prod) ||
                  MODE_INT == static_cast<int>(TqMode::kTq35Prod)) {
        const TqHead4Prod* kp = static_cast<const TqHead4Prod*>(k_packed) + kv_idx;
        const float sc = f16_to_f32_dev(kp->norm_f16) * (1.0f / 16.0f);
        const float rsc = f16_to_f32_dev(kp->rnorm_f16) * kQjlScale256;
        const uint32_t p_lo2 = static_cast<uint32_t>(kp->lo2[lane]);
        const uint32_t hq = static_cast<uint32_t>(kp->hi1_qjl[lane]);
        const uint32_t p_hi1 = hq & 0xFFu;
        const uint32_t qb = hq >> 8;
        float dm = 0.0f;
        float dq = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t code = ((p_lo2 >> (2 * i)) & 3u) | (((p_hi1 >> i) & 1u) << 2);
            const float c = __shfl_sync(0xFFFFFFFFu, lut_k, static_cast<int>(code));
            dm = fmaf(q_rot[i], c, dm);
            const float sgn = ((qb >> i) & 1u) ? 1.0f : -1.0f;
            dq = fmaf(q_qjl[i], sgn, dq);
        }
        return warp_sum_f32(dm * sc + dq * rsc);
    } else if constexpr (MODE_INT == static_cast<int>(TqMode::kTq3Prod)) {
        const TqHead3Prod* kp = static_cast<const TqHead3Prod*>(k_packed) + kv_idx;
        const float sc = f16_to_f32_dev(kp->norm_f16) * (1.0f / 16.0f);
        const float rsc = f16_to_f32_dev(kp->rnorm_f16) * kQjlScale256;
        const uint32_t p_q2 = static_cast<uint32_t>(kp->q2[lane]);
        const uint32_t qb = static_cast<uint32_t>(kp->qjl[lane]);
        float dm = 0.0f;
        float dq = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t code = (p_q2 >> (2 * i)) & 3u;
            const float c = __shfl_sync(0xFFFFFFFFu, lut_k, static_cast<int>(code));
            dm = fmaf(q_rot[i], c, dm);
            const float sgn = ((qb >> i) & 1u) ? 1.0f : -1.0f;
            dq = fmaf(q_qjl[i], sgn, dq);
        }
        return warp_sum_f32(dm * sc + dq * rsc);
    } else if constexpr (MODE_INT == static_cast<int>(TqMode::kTq4Qjl)) {
        const TqHead5Prod* kp = static_cast<const TqHead5Prod*>(k_packed) + kv_idx;
        const float sc = f16_to_f32_dev(kp->norm_f16) * (1.0f / 16.0f);
        const float rsc = f16_to_f32_dev(kp->rnorm_f16) * kQjlScale256;
        const uint32_t p_q4 = kp->q4[lane];
        const uint32_t qb = static_cast<uint32_t>(kp->qjl[lane]);
        float dm = 0.0f;
        float dq = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t code = (p_q4 >> (4 * i)) & 15u;
            const float c = __shfl_sync(0xFFFFFFFFu, lut_k, static_cast<int>(code));
            dm = fmaf(q_rot[i], c, dm);
            const float sgn = ((qb >> i) & 1u) ? 1.0f : -1.0f;
            dq = fmaf(q_qjl[i], sgn, dq);
        }
        return warp_sum_f32(dm * sc + dq * rsc);
    } else if constexpr (MODE_INT == static_cast<int>(TqMode::kTq4Mse)) {
        const TqHead4Mse* kp = static_cast<const TqHead4Mse*>(k_packed) + kv_idx;
        const float sc = f16_to_f32_dev(kp->norm_f16) * (1.0f / 16.0f);
        const uint32_t p_q4 = kp->q4[lane];
        float dm = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t code = (p_q4 >> (4 * i)) & 15u;
            const float c = __shfl_sync(0xFFFFFFFFu, lut_k, static_cast<int>(code));
            dm = fmaf(q_rot[i], c, dm);
        }
        return warp_sum_f32(dm * sc);
    } else {  // kTq3Mse
        const TqHead3Mse* kp = static_cast<const TqHead3Mse*>(k_packed) + kv_idx;
        const float sc = f16_to_f32_dev(kp->norm_f16) * (1.0f / 16.0f);
        const uint32_t p_lo2 = static_cast<uint32_t>(kp->lo2[lane]);
        const uint32_t p_hi1 = static_cast<uint32_t>(kp->hi1[lane]);
        float dm = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t code = ((p_lo2 >> (2 * i)) & 3u) | (((p_hi1 >> i) & 1u) << 2);
            const float c = __shfl_sync(0xFFFFFFFFu, lut_k, static_cast<int>(code));
            dm = fmaf(q_rot[i], c, dm);
        }
        return warp_sum_f32(dm * sc);
    }
}

template <int MODE_INT>
__device__ __forceinline__ float preload_lut_k_for_mode(int lane) {
    if constexpr (MODE_INT == static_cast<int>(TqMode::kTq3Prod)) return preload_lut_2b(lane);
    else if constexpr (MODE_INT == static_cast<int>(TqMode::kTq4Prod) ||
                       MODE_INT == static_cast<int>(TqMode::kTq35Prod) ||
                       MODE_INT == static_cast<int>(TqMode::kTq3Mse)) return preload_lut_3b(lane);
    else return preload_lut_4b(lane);
}

template <int MODE_INT>
constexpr bool kModeUsesV3 =
    (MODE_INT == static_cast<int>(TqMode::kTq35Prod) ||
     MODE_INT == static_cast<int>(TqMode::kTq3Prod) ||
     MODE_INT == static_cast<int>(TqMode::kTq3Mse));

template <int MODE_INT>
constexpr bool kModeUsesQjl =
    (MODE_INT == static_cast<int>(TqMode::kTq4Prod) ||
     MODE_INT == static_cast<int>(TqMode::kTq35Prod) ||
     MODE_INT == static_cast<int>(TqMode::kTq3Prod) ||
     MODE_INT == static_cast<int>(TqMode::kTq4Qjl));

template <int MODE_INT>
__global__ void __launch_bounds__(128, 3)
tq_score_prod_kernel(const float* __restrict__ q_rot,
                     const float* __restrict__ q_qjl,
                     const void* __restrict__ k_packed,
                     const int32_t* __restrict__ topk_idx,
                     float* __restrict__ scores_out,
                     int n_heads, int n_kv_heads, int topk, float scale) {
    const int h = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    if (h >= n_heads || j >= topk) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int32_t pos = topk_idx[j];
    if (pos < 0) {
        if (lane == 0) scores_out[static_cast<size_t>(h) * topk + j] = -FLT_MAX;
        return;
    }

    const int kv_h = (h * n_kv_heads) / n_heads;
    const size_t kv_idx = static_cast<size_t>(pos) * n_kv_heads + kv_h;
    const float* qr_row = q_rot + static_cast<size_t>(h) * kTqHeadDim;
    const float* qq_row = nullptr;
    if constexpr (kModeUsesQjl<MODE_INT>) {
        if (q_qjl == nullptr) return;
        qq_row = q_qjl + static_cast<size_t>(h) * kTqHeadDim;
    }

    float qr[8];
    float qq[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qr[i] = qr_row[i * 32 + lane];
        qq[i] = kModeUsesQjl<MODE_INT> ? qq_row[i * 32 + lane] : 0.0f;
    }

    const float lut_k = preload_lut_k_for_mode<MODE_INT>(lane);
    const float score = tq_dot_key_warp<MODE_INT>(qr, qq, k_packed, kv_idx, lane, lut_k) * scale;
    if (lane == 0) scores_out[static_cast<size_t>(h) * topk + j] = score;
}

/// Fused warp-level QSA decode attention over TurboQuant K/V pools (0 SMEM, 0 B ptxas reg-spills sm_86/sm_89).
/// Grid: (n_heads, batch), Block: (32, 1) -> 1 warp owns 1 query head end-to-end.
template <int MODE_INT>
__global__ void __launch_bounds__(32, 8)
tq_decode_attn_kernel(const float* __restrict__ q_raw,
                      const void* __restrict__ k_packed,
                      const void* __restrict__ v_packed,
                      const int32_t* __restrict__ topk_idx,
                      float* __restrict__ out_raw,
                      int batch, int n_heads, int n_kv_heads, int topk, float scale) {
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= batch || h >= n_heads) return;

    const int lane = static_cast<int>(threadIdx.x);
    const int kv_h = (h * n_kv_heads) / n_heads;
    const size_t q_off = (static_cast<size_t>(b) * n_heads + h) * kTqHeadDim;

    // 1. Load raw query into 8 regs/lane and apply forward RHT-256 -> q_rot.
    float q_rot[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q_rot[i] = q_raw[q_off + i * 32 + lane];
    warp_apply_rht_signs(q_rot, lane);
    warp_fwht256_inplace(q_rot, lane);

    // 2. If QJL-enabled, compute q_qjl = H_256 * D_qjl * q_rot ONCE (amortized across all topk keys).
    float q_qjl[8];
    if constexpr (kModeUsesQjl<MODE_INT>) {
#pragma unroll
        for (int i = 0; i < 8; ++i) q_qjl[i] = q_rot[i];
        warp_apply_qjl_signs(q_qjl, lane);
        warp_fwht256_inplace(q_qjl, lane);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) q_qjl[i] = 0.0f;
    }

    const float lut_k = preload_lut_k_for_mode<MODE_INT>(lane);
    const float lut_v = kModeUsesV3<MODE_INT> ? preload_lut_3b(lane) : preload_lut_4b(lane);
    const int32_t* idx_row = topk_idx + static_cast<size_t>(b) * topk;

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int j = 0; j < topk; ++j) {
        const int32_t pos = idx_row[j];
        if (pos < 0) continue;
        const size_t kv_idx = static_cast<size_t>(pos) * n_kv_heads + kv_h;

        const float score = tq_dot_key_warp<MODE_INT>(q_rot, q_qjl, k_packed, kv_idx, lane, lut_k) * scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        if constexpr (kModeUsesV3<MODE_INT>) {
            const TqHead3Mse* vp = static_cast<const TqHead3Mse*>(v_packed) + kv_idx;
            const float vsc = f16_to_f32_dev(vp->norm_f16) * (1.0f / 16.0f) * p;
            const uint32_t lo2 = static_cast<uint32_t>(vp->lo2[lane]);
            const uint32_t hi1 = static_cast<uint32_t>(vp->hi1[lane]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t code = ((lo2 >> (2 * i)) & 3u) | (((hi1 >> i) & 1u) << 2);
                const float c = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(code));
                o_acc[i] = fmaf(vsc, c, o_acc[i] * alpha);
            }
        } else {
            const TqHead4Mse* vp = static_cast<const TqHead4Mse*>(v_packed) + kv_idx;
            const float vsc = f16_to_f32_dev(vp->norm_f16) * (1.0f / 16.0f) * p;
            const uint32_t q4 = vp->q4[lane];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t code = (q4 >> (4 * i)) & 15u;
                const float c = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(code));
                o_acc[i] = fmaf(vsc, c, o_acc[i] * alpha);
            }
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[i] *= inv_l;

    // 3. Fused inverse RHT-256 directly in registers (no extra kernel launch or global roundtrip).
    warp_fwht256_inplace(o_acc, lane);
    warp_apply_rht_signs(o_acc, lane);

#pragma unroll
    for (int i = 0; i < 8; ++i) out_raw[q_off + i * 32 + lane] = o_acc[i];
}

}  // namespace

// =================================================================================================
// 5. Public Host Dispatch Entry Points (Opt-In Guarded, Capture-Safe)
// =================================================================================================

bool tq_rht256_forward_cuda(const float* src, float* dst, int64_t n_rows, void* stream) noexcept {
    if (src == nullptr || dst == nullptr || n_rows <= 0) return false;
    constexpr int kRowsPerBlk = 4;
    const unsigned blocks = static_cast<unsigned>((n_rows + kRowsPerBlk - 1) / kRowsPerBlk);
    tq_rht256_kernel<false><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, static_cast<cudaStream_t>(stream)>>>(
        src, dst, n_rows);
    return cudaGetLastError() == cudaSuccess;
}

bool tq_rht256_inverse_cuda(const float* src, float* dst, int64_t n_rows, void* stream) noexcept {
    if (src == nullptr || dst == nullptr || n_rows <= 0) return false;
    constexpr int kRowsPerBlk = 4;
    const unsigned blocks = static_cast<unsigned>((n_rows + kRowsPerBlk - 1) / kRowsPerBlk);
    tq_rht256_kernel<true><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, static_cast<cudaStream_t>(stream)>>>(
        src, dst, n_rows);
    return cudaGetLastError() == cudaSuccess;
}

bool tq_quantize_4mse_cuda(const float* src, TqHead4Mse* dst, int64_t n_rows, bool apply_rht, void* stream) noexcept {
    if (src == nullptr || dst == nullptr || n_rows <= 0) return false;
    constexpr int kRowsPerBlk = 4;
    const unsigned blocks = static_cast<unsigned>((n_rows + kRowsPerBlk - 1) / kRowsPerBlk);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (apply_rht) tq_quantize_4mse_kernel<true><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    else           tq_quantize_4mse_kernel<false><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    return cudaGetLastError() == cudaSuccess;
}

bool tq_dequantize_4mse_cuda(const TqHead4Mse* src, float* dst, int64_t n_rows, bool apply_inv_rht, void* stream) noexcept {
    if (src == nullptr || dst == nullptr || n_rows <= 0) return false;
    constexpr int kRowsPerBlk = 4;
    const unsigned blocks = static_cast<unsigned>((n_rows + kRowsPerBlk - 1) / kRowsPerBlk);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (apply_inv_rht) tq_dequantize_4mse_kernel<true><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    else               tq_dequantize_4mse_kernel<false><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    return cudaGetLastError() == cudaSuccess;
}

bool tq_quantize_3mse_cuda(const float* src, TqHead3Mse* dst, int64_t n_rows, bool apply_rht, void* stream) noexcept {
    if (src == nullptr || dst == nullptr || n_rows <= 0) return false;
    constexpr int kRowsPerBlk = 4;
    const unsigned blocks = static_cast<unsigned>((n_rows + kRowsPerBlk - 1) / kRowsPerBlk);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (apply_rht) tq_quantize_3mse_kernel<true><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    else           tq_quantize_3mse_kernel<false><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    return cudaGetLastError() == cudaSuccess;
}

bool tq_dequantize_3mse_cuda(const TqHead3Mse* src, float* dst, int64_t n_rows, bool apply_inv_rht, void* stream) noexcept {
    if (src == nullptr || dst == nullptr || n_rows <= 0) return false;
    constexpr int kRowsPerBlk = 4;
    const unsigned blocks = static_cast<unsigned>((n_rows + kRowsPerBlk - 1) / kRowsPerBlk);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (apply_inv_rht) tq_dequantize_3mse_kernel<true><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    else               tq_dequantize_3mse_kernel<false><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    return cudaGetLastError() == cudaSuccess;
}

bool tq_quantize_3prod_cuda(const float* src, TqHead3Prod* dst, int64_t n_rows, bool apply_rht, void* stream) noexcept {
    if (src == nullptr || dst == nullptr || n_rows <= 0) return false;
    constexpr int kRowsPerBlk = 4;
    const unsigned blocks = static_cast<unsigned>((n_rows + kRowsPerBlk - 1) / kRowsPerBlk);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (apply_rht) tq_quantize_3prod_kernel<true><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    else           tq_quantize_3prod_kernel<false><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    return cudaGetLastError() == cudaSuccess;
}

bool tq_quantize_4prod_cuda(const float* src, TqHead4Prod* dst, int64_t n_rows, bool apply_rht, void* stream) noexcept {
    if (src == nullptr || dst == nullptr || n_rows <= 0) return false;
    constexpr int kRowsPerBlk = 4;
    const unsigned blocks = static_cast<unsigned>((n_rows + kRowsPerBlk - 1) / kRowsPerBlk);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (apply_rht) tq_quantize_4prod_kernel<true><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    else           tq_quantize_4prod_kernel<false><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    return cudaGetLastError() == cudaSuccess;
}

bool tq_quantize_5prod_cuda(const float* src, TqHead5Prod* dst, int64_t n_rows, bool apply_rht, void* stream) noexcept {
    if (src == nullptr || dst == nullptr || n_rows <= 0) return false;
    constexpr int kRowsPerBlk = 4;
    const unsigned blocks = static_cast<unsigned>((n_rows + kRowsPerBlk - 1) / kRowsPerBlk);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (apply_rht) tq_quantize_5prod_kernel<true><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    else           tq_quantize_5prod_kernel<false><<<dim3(blocks), dim3(32, kRowsPerBlk), 0, cs>>>(src, dst, n_rows);
    return cudaGetLastError() == cudaSuccess;
}

bool tq_score_prod_cuda(TqMode mode, const float* q_rot, const float* q_qjl,
                        const void* k_packed, const int32_t* topk_idx,
                        float* scores_out, int n_heads, int n_kv_heads, int topk,
                        float scale, void* stream) noexcept {
    if (!tq_mode_valid(static_cast<int>(mode))) return false;
    const bool uses_qjl = (mode == TqMode::kTq4Prod || mode == TqMode::kTq35Prod ||
                           mode == TqMode::kTq3Prod || mode == TqMode::kTq4Qjl);
    if (q_rot == nullptr || (uses_qjl && q_qjl == nullptr) ||
        k_packed == nullptr || topk_idx == nullptr || scores_out == nullptr) return false;
    if (n_heads <= 0 || n_kv_heads <= 0 || n_kv_heads > n_heads || (n_heads % n_kv_heads) != 0 || topk <= 0) return false;
    constexpr int kRowsPerBlk = 4;
    const dim3 grid(static_cast<unsigned>((topk + kRowsPerBlk - 1) / kRowsPerBlk),
                    static_cast<unsigned>(n_heads));
    const dim3 block(32u, kRowsPerBlk);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    switch (mode) {
        case TqMode::kTq4Prod:
            tq_score_prod_kernel<static_cast<int>(TqMode::kTq4Prod)><<<grid, block, 0, cs>>>(
                q_rot, q_qjl, k_packed, topk_idx, scores_out, n_heads, n_kv_heads, topk, scale);
            break;
        case TqMode::kTq4Mse:
            tq_score_prod_kernel<static_cast<int>(TqMode::kTq4Mse)><<<grid, block, 0, cs>>>(
                q_rot, q_qjl, k_packed, topk_idx, scores_out, n_heads, n_kv_heads, topk, scale);
            break;
        case TqMode::kTq35Prod:
            tq_score_prod_kernel<static_cast<int>(TqMode::kTq35Prod)><<<grid, block, 0, cs>>>(
                q_rot, q_qjl, k_packed, topk_idx, scores_out, n_heads, n_kv_heads, topk, scale);
            break;
        case TqMode::kTq3Prod:
            tq_score_prod_kernel<static_cast<int>(TqMode::kTq3Prod)><<<grid, block, 0, cs>>>(
                q_rot, q_qjl, k_packed, topk_idx, scores_out, n_heads, n_kv_heads, topk, scale);
            break;
        case TqMode::kTq4Qjl:
            tq_score_prod_kernel<static_cast<int>(TqMode::kTq4Qjl)><<<grid, block, 0, cs>>>(
                q_rot, q_qjl, k_packed, topk_idx, scores_out, n_heads, n_kv_heads, topk, scale);
            break;
        case TqMode::kTq3Mse:
            tq_score_prod_kernel<static_cast<int>(TqMode::kTq3Mse)><<<grid, block, 0, cs>>>(
                q_rot, q_qjl, k_packed, topk_idx, scores_out, n_heads, n_kv_heads, topk, scale);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool tq_decode_attn_cuda(TqMode mode, const float* q_raw, const void* k_packed, const void* v_packed,
                         const int32_t* topk_idx, float* out_raw,
                         int batch, int n_heads, int n_kv_heads, int topk, void* stream) noexcept {
    if (env().kv_turboquant == 0 && mode == TqMode::kOff) return false;
    if (!tq_mode_valid(static_cast<int>(mode))) return false;
    if (q_raw == nullptr || k_packed == nullptr || v_packed == nullptr ||
        topk_idx == nullptr || out_raw == nullptr) return false;
    if (batch <= 0 || n_heads <= 0 || n_kv_heads <= 0 ||
        n_kv_heads > n_heads || (n_heads % n_kv_heads) != 0 || topk <= 0) return false;

    const float scale = 1.0f / 16.0f;  // 1 / sqrt(256)
    const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(batch));
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    switch (mode) {
        case TqMode::kTq4Prod:
            tq_decode_attn_kernel<static_cast<int>(TqMode::kTq4Prod)><<<grid, 32u, 0, cs>>>(
                q_raw, k_packed, v_packed, topk_idx, out_raw, batch, n_heads, n_kv_heads, topk, scale);
            break;
        case TqMode::kTq4Mse:
            tq_decode_attn_kernel<static_cast<int>(TqMode::kTq4Mse)><<<grid, 32u, 0, cs>>>(
                q_raw, k_packed, v_packed, topk_idx, out_raw, batch, n_heads, n_kv_heads, topk, scale);
            break;
        case TqMode::kTq35Prod:
            tq_decode_attn_kernel<static_cast<int>(TqMode::kTq35Prod)><<<grid, 32u, 0, cs>>>(
                q_raw, k_packed, v_packed, topk_idx, out_raw, batch, n_heads, n_kv_heads, topk, scale);
            break;
        case TqMode::kTq3Prod:
            tq_decode_attn_kernel<static_cast<int>(TqMode::kTq3Prod)><<<grid, 32u, 0, cs>>>(
                q_raw, k_packed, v_packed, topk_idx, out_raw, batch, n_heads, n_kv_heads, topk, scale);
            break;
        case TqMode::kTq4Qjl:
            tq_decode_attn_kernel<static_cast<int>(TqMode::kTq4Qjl)><<<grid, 32u, 0, cs>>>(
                q_raw, k_packed, v_packed, topk_idx, out_raw, batch, n_heads, n_kv_heads, topk, scale);
            break;
        case TqMode::kTq3Mse:
            tq_decode_attn_kernel<static_cast<int>(TqMode::kTq3Mse)><<<grid, 32u, 0, cs>>>(
                q_raw, k_packed, v_packed, topk_idx, out_raw, batch, n_heads, n_kv_heads, topk, scale);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
