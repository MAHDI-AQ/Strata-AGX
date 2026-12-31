// src/agx/cuda/vulcan_sparsity_vit_fp8_vit.cu - sm_89 FP8 E4M3 Tensor-Core GEMM for ViT
// (`STRATA_VIT_FP8_TC=1|2`, default 0). Named `*_vit.cu` so it attaches to `strata_vit_own`
// via `agx_vulcan_sparsity.cmake` rather than `strata_kernels`.
//   - Mode 1: cuBLASLt FP8 E4M3 TN with per-tensor dynamic scaling (`STRATA_VIT_FP8_FAST_ACCUM`,
//     default 1; `0` uses FP32 accumulation) and `ceil16(M)` scratch padding for odd M.
//   - Mode 2: 0 B ptxas reg-spill sm_89 `QMMA.16832.F32.E4M3.E4M3` per-row x per-channel GEMM.
// Guarded by `__CUDA_ARCH__ >= 890`; `cc < 89` returns false and falls back to upstream FP16 cuBLAS.

#ifndef STRATA_AGX_VULCAN_VIT_FP8
#define STRATA_AGX_VULCAN_VIT_FP8 1
#endif
#include "strata/agx/vulcan_sparsity_vit_fp8.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace strata::agx {
namespace {

constexpr int    kMaxDevs   = 32;
constexpr size_t kLtWsBytes = size_t(32) << 20;  // 32 MiB cuBLASLt workspace (required for FP8 TN)

// =================================================================================================
// Device FP8 E4M3 (`satfinite`) Conversion & Custom sm_89 QMMA.16832.F32.E4M3.E4M3 Primitives
// =================================================================================================

__device__ __forceinline__ float load_src16_as_f32(const uint16_t* p, int dtype) {
    if (dtype == kVulcanVitBF16) return __uint_as_float(static_cast<uint32_t>(*p) << 16);
    return __half2float(__ushort_as_half(*p));
}

__device__ __forceinline__ uint16_t cvt_2f32_to_e4m3x2_sat(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const float fa = isfinite(a) ? a : 0.0f;
    const float fb = isfinite(b) ? b : 0.0f;
    uint16_t out = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(fa), "f"(fb));
    return out;
#else
    (void) a; (void) b;
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t cvt_4f32_to_e4m3x4_sat(float a0, float a1, float a2, float a3) {
    const uint16_t lo = cvt_2f32_to_e4m3x2_sat(a0, a1);
    const uint16_t hi = cvt_2f32_to_e4m3x2_sat(a2, a3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float vit_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void atomic_max_nonneg_f32(float* addr, float val) {
    const uint32_t bits = __float_as_uint(val);
    atomicMax(reinterpret_cast<uint32_t*>(addr), bits);
}

__device__ __forceinline__ void unpack_4src16(const uint2& s4, int dtype,
                                              float& f0, float& f1, float& f2, float& f3) {
    if (dtype == kVulcanVitBF16) {
        f0 = __uint_as_float((s4.x & 0xFFFFu) << 16);
        f1 = __uint_as_float(s4.x & 0xFFFF0000u);
        f2 = __uint_as_float((s4.y & 0xFFFFu) << 16);
        f3 = __uint_as_float(s4.y & 0xFFFF0000u);
    } else {
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&s4.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&s4.y));
        f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
    }
}

// ---- Per-Tensor Amax + Fused Scale-Finalize + Quantize Kernels (Mode 1 cuBLASLt, ceil16(M) pad) ----

__global__ void __launch_bounds__(256, 4)
k_vit_fp8_amax_16_kernel(const uint16_t* __restrict__ src, size_t n, int dtype,
                         float* __restrict__ d_amax) {
    __shared__ float sm[8];
    float mx = 0.0f;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((n & 7u) == 0u)) {
        const size_t n8 = n >> 3;
        const uint4* src8 = reinterpret_cast<const uint4*>(src);
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += stride) {
            const uint4 v = src8[i];
            float f0, f1, f2, f3, f4, f5, f6, f7;
            unpack_4src16(make_uint2(v.x, v.y), dtype, f0, f1, f2, f3);
            unpack_4src16(make_uint2(v.z, v.w), dtype, f4, f5, f6, f7);
            if (isfinite(f0)) mx = fmaxf(mx, fabsf(f0));
            if (isfinite(f1)) mx = fmaxf(mx, fabsf(f1));
            if (isfinite(f2)) mx = fmaxf(mx, fabsf(f2));
            if (isfinite(f3)) mx = fmaxf(mx, fabsf(f3));
            if (isfinite(f4)) mx = fmaxf(mx, fabsf(f4));
            if (isfinite(f5)) mx = fmaxf(mx, fabsf(f5));
            if (isfinite(f6)) mx = fmaxf(mx, fabsf(f6));
            if (isfinite(f7)) mx = fmaxf(mx, fabsf(f7));
        }
    } else {
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
            const float v = load_src16_as_f32(src + i, dtype);
            if (isfinite(v)) mx = fmaxf(mx, fabsf(v));
        }
    }
    mx = vit_warp_max(mx);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        mx = (lane < 8) ? sm[lane] : 0.0f;
        mx = vit_warp_max(mx);
        if (lane == 0 && mx > 0.0f) atomic_max_nonneg_f32(d_amax, mx);
    }
}

[[maybe_unused]] __device__ __forceinline__ float vit_fp8_finite_scale(float s) {
    return isfinite(s) ? s : 0.0f;
}

__global__ void __launch_bounds__(256, 4)
k_vit_fp8_quant_pt_pad16_kernel(const uint16_t* __restrict__ src, int M, int M_pad, int K,
                                int dtype, const float* __restrict__ d_amax,
                                float* __restrict__ d_scale_out,
                                uint8_t* __restrict__ dst) {
    const float a_raw = *d_amax;
    const float a = (isfinite(a_raw) && a_raw > 1e-30f) ? a_raw : 0.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_scale_out != nullptr) {
        *d_scale_out = (a > 0.0f) ? (a * (1.0f / kVulcanFp8E4M3Max)) : 1.0f;
    }
    const float inv = (a > 0.0f) ? (kVulcanFp8E4M3Max / a) : 0.0f;
    const size_t total8 = (static_cast<size_t>(M_pad) * static_cast<size_t>(K)) >> 3;
    const size_t valid8 = (static_cast<size_t>(M) * static_cast<size_t>(K)) >> 3;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool src_aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    const uint4* src8 = reinterpret_cast<const uint4*>(src);
    uint2* dst8 = reinterpret_cast<uint2*>(dst);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total8; idx += stride) {
        if (idx >= valid8) {
            dst8[idx] = make_uint2(0u, 0u);
        } else {
            float f0, f1, f2, f3, f4, f5, f6, f7;
            if (src_aligned16) {
                const uint4 v = src8[idx];
                unpack_4src16(make_uint2(v.x, v.y), dtype, f0, f1, f2, f3);
                unpack_4src16(make_uint2(v.z, v.w), dtype, f4, f5, f6, f7);
            } else {
                const size_t base = idx << 3;
                f0 = load_src16_as_f32(src + base + 0, dtype);
                f1 = load_src16_as_f32(src + base + 1, dtype);
                f2 = load_src16_as_f32(src + base + 2, dtype);
                f3 = load_src16_as_f32(src + base + 3, dtype);
                f4 = load_src16_as_f32(src + base + 4, dtype);
                f5 = load_src16_as_f32(src + base + 5, dtype);
                f6 = load_src16_as_f32(src + base + 6, dtype);
                f7 = load_src16_as_f32(src + base + 7, dtype);
            }
            const uint32_t q0 = cvt_4f32_to_e4m3x4_sat(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
            const uint32_t q1 = cvt_4f32_to_e4m3x4_sat(f4 * inv, f5 * inv, f6 * inv, f7 * inv);
            dst8[idx] = make_uint2(q0, q1);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
k_vit_fp8_widen_f16_to_f32_kernel(const uint16_t* __restrict__ src_f16,
                                  float* __restrict__ dst_f32,
                                  size_t n_elems) {
    const size_t n4 = n_elems >> 2;
    const uint2* src4 = reinterpret_cast<const uint2*>(src_f16);
    const bool dst_aligned16 = ((reinterpret_cast<uintptr_t>(dst_f32) & 15u) == 0u);
    float4* dst4 = reinterpret_cast<float4*>(dst_f32);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const uint2 v = src4[i];
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        if (dst_aligned16) {
            dst4[i] = make_float4(p0.x, p0.y, p1.x, p1.y);
        } else {
            const size_t base = i << 2;
            dst_f32[base + 0] = p0.x;
            dst_f32[base + 1] = p0.y;
            dst_f32[base + 2] = p1.x;
            dst_f32[base + 3] = p1.y;
        }
    }
}

// ---- Single-Pass Register-Cached Per-Row / Per-Channel Dynamic E4M3 Quantizer (Mode 2 QMMA) ----
// 1 CTA (256 threads) per row `r`; caches <= 5 uint2s/thread (K <= 5120 -> ALL ViT shapes) in
// SSA scalar registers via compile-time unroll -> 0 B ptxas reg-spills, 2x less global memory traffic.
__global__ void __launch_bounds__(256, 4)
k_vit_fp8_quant_per_row_kernel(const uint16_t* __restrict__ src, int rows, int cols, int dtype,
                               uint8_t* __restrict__ dst_e4m3, float* __restrict__ dst_scale) {
    __shared__ float sm[8];
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const uint16_t* srow = src + static_cast<size_t>(r) * cols;
    uint32_t* drow4 = reinterpret_cast<uint32_t*>(dst_e4m3 + static_cast<size_t>(r) * cols);
    const int cols4 = cols >> 2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    float mx = 0.0f;
    if (cols4 <= 1280) {
        uint2 rcache[5];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int i = threadIdx.x + j * 256;
            uint2 s4 = make_uint2(0u, 0u);
            if (i < cols4) {
                s4 = *reinterpret_cast<const uint2*>(srow + (i << 2));
                float f0, f1, f2, f3;
                unpack_4src16(s4, dtype, f0, f1, f2, f3);
                if (isfinite(f0)) mx = fmaxf(mx, fabsf(f0));
                if (isfinite(f1)) mx = fmaxf(mx, fabsf(f1));
                if (isfinite(f2)) mx = fmaxf(mx, fabsf(f2));
                if (isfinite(f3)) mx = fmaxf(mx, fabsf(f3));
            }
            rcache[j] = s4;
        }
        mx = vit_warp_max(mx);
        if (lane == 0) sm[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            mx = (lane < 8) ? sm[lane] : 0.0f;
            mx = vit_warp_max(mx);
            if (lane == 0) {
                sm[0] = mx;
                dst_scale[r] = (mx > 1e-30f) ? (mx * (1.0f / kVulcanFp8E4M3Max)) : 0.0f;
            }
        }
        __syncthreads();
        const float amax = sm[0];
        const float inv = (amax > 1e-30f) ? (kVulcanFp8E4M3Max / amax) : 0.0f;
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int i = threadIdx.x + j * 256;
            if (i < cols4) {
                float f0, f1, f2, f3;
                unpack_4src16(rcache[j], dtype, f0, f1, f2, f3);
                drow4[i] = cvt_4f32_to_e4m3x4_sat(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
            }
        }
        return;
    }

    for (int i = threadIdx.x; i < cols4; i += 256) {
        const uint2 s4 = *reinterpret_cast<const uint2*>(srow + (i << 2));
        float f0, f1, f2, f3;
        unpack_4src16(s4, dtype, f0, f1, f2, f3);
        if (isfinite(f0)) mx = fmaxf(mx, fabsf(f0));
        if (isfinite(f1)) mx = fmaxf(mx, fabsf(f1));
        if (isfinite(f2)) mx = fmaxf(mx, fabsf(f2));
        if (isfinite(f3)) mx = fmaxf(mx, fabsf(f3));
    }
    mx = vit_warp_max(mx);
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        mx = (lane < 8) ? sm[lane] : 0.0f;
        mx = vit_warp_max(mx);
        if (lane == 0) {
            sm[0] = mx;
            dst_scale[r] = (mx > 1e-30f) ? (mx * (1.0f / kVulcanFp8E4M3Max)) : 0.0f;
        }
    }
    __syncthreads();
    const float amax = sm[0];
    const float inv = (amax > 1e-30f) ? (kVulcanFp8E4M3Max / amax) : 0.0f;

    for (int i = threadIdx.x; i < cols4; i += 256) {
        const uint2 s4 = *reinterpret_cast<const uint2*>(srow + (i << 2));
        float f0, f1, f2, f3;
        unpack_4src16(s4, dtype, f0, f1, f2, f3);
        drow4[i] = cvt_4f32_to_e4m3x4_sat(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
    }
}

// =================================================================================================
// Mode 2: Custom 0-Reg-Spill AD102 sm_89 QMMA.16832.F32.E4M3.E4M3 Per-Row x Per-Channel GEMM
// Tile: BM=128, BN=64, BK=64, 2-stage cp.async.cg (fast interior 16B + safe boundary), 24 KiB SMEM,
// 0-way bank-conflict XOR swizzle (`sw_c = c ^ ((r >> 1) & 3)`), 256 threads (8 warps, each 32x32),
// vectorized float2 epilogue (`STG.E.64`), arbitrary odd M/N.
// =================================================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
__device__ __forceinline__ void qmma_cp_async_16_full(void* dst_smem, const void* src_glob) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(d), "l"(src_glob) : "memory");
}
__device__ __forceinline__ void qmma_cp_async_16(void* dst_smem, const void* src_glob, int src_bytes) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(d), "l"(src_glob), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void qmma_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void qmma_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void qmma_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                 const void* src_smem) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(src_smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void qmma_m16n8k32_e4m3(float& d0, float& d1, float& d2, float& d3,
                                                   uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void qmma_stage_tiles_128x64(uint8_t (&sA)[2][128][64],
                                                        uint8_t (&sW)[2][64][64],
                                                        int st, int k0,
                                                        const uint8_t* A_e4m3, const uint8_t* W_e4m3,
                                                        int M, int N, int K,
                                                        int bm, int bn, int ld_r, int ld_c, int sw_c,
                                                        bool full_mn) {
    const int gk = k0 + (ld_c << 4);
    if (full_mn && (k0 + 64 <= K)) {
        qmma_cp_async_16_full(&sA[st][ld_r][sw_c << 4],
                              A_e4m3 + static_cast<size_t>(bm + ld_r) * K + gk);
        qmma_cp_async_16_full(&sA[st][ld_r + 64][sw_c << 4],
                              A_e4m3 + static_cast<size_t>(bm + ld_r + 64) * K + gk);
        qmma_cp_async_16_full(&sW[st][ld_r][sw_c << 4],
                              W_e4m3 + static_cast<size_t>(bn + ld_r) * K + gk);
    } else {
        const bool k_ok = (gk < K);
        const int gk_safe = k_ok ? gk : 0;
        const int k_rem = k_ok ? min(16, K - gk) : 0;
        const int gm0 = bm + ld_r;
        const int gm1 = gm0 + 64;
        const int gn  = bn + ld_r;
        qmma_cp_async_16(&sA[st][ld_r][sw_c << 4],
                         A_e4m3 + static_cast<size_t>(min(gm0, M - 1)) * K + gk_safe,
                         (gm0 < M) ? k_rem : 0);
        qmma_cp_async_16(&sA[st][ld_r + 64][sw_c << 4],
                         A_e4m3 + static_cast<size_t>(min(gm1, M - 1)) * K + gk_safe,
                         (gm1 < M) ? k_rem : 0);
        qmma_cp_async_16(&sW[st][ld_r][sw_c << 4],
                         W_e4m3 + static_cast<size_t>(min(gn, N - 1)) * K + gk_safe,
                         (gn < N) ? k_rem : 0);
    }
    qmma_cp_commit();
}
#endif

__global__ void __launch_bounds__(256, 2)
k_vit_fp8_qmma_per_row_kernel(const uint8_t* __restrict__ A_e4m3,
                              const float* __restrict__ scale_x,
                              const uint8_t* __restrict__ W_e4m3,
                              const float* __restrict__ scale_w,
                              float* __restrict__ Y_f32,
                              int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    // 2 stages x (128x64 A + 64x64 W) = 24,576 B static SMEM -> 2x weight reuse, 3 CTAs/SM.
    __shared__ __align__(16) uint8_t sA[2][128][64];
    __shared__ __align__(16) uint8_t sW[2][64][64];

    const int bm = static_cast<int>(blockIdx.y) * 128;
    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;        // 0..7
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;  // 0, 32, 64, 96
    const int wn = (warp & 1) * 32;   // 0, 32

    // Loader mapping: 256 threads -> ld_r in [0..63], ld_c in [0..3] (16B chunk in K=64).
    // Note ((ld_r + 64) >> 1) & 3 == (ld_r >> 1) & 3 so sw_c is identical for both A halves & W.
    const int ld_r = tid >> 2;
    const int ld_c = tid & 3;
    const int sw_c = ld_c ^ ((ld_r >> 1) & 3);
    const bool full_mn = (bm + 128 <= M) && (bn + 64 <= N);

    // 32 FP32 accumulators per thread (2 M-tiles x 4 N-tiles x 4 floats)
    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;

    const int n_kt = (K + 63) >> 6;
    if (n_kt <= 0) return;

    qmma_stage_tiles_128x64(sA, sW, 0, 0, A_e4m3, W_e4m3, M, N, K, bm, bn, ld_r, ld_c, sw_c, full_mn);
    const int ldm_r = lane & 15;
    const int ldm_h = lane >> 4;  // 0 or 1 (16B chunk within K=32)

    for (int kt = 0; kt < n_kt; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < n_kt) {
            qmma_stage_tiles_128x64(sA, sW, nxt, (kt + 1) << 6, A_e4m3, W_e4m3, M, N, K, bm, bn, ld_r, ld_c, sw_c, full_mn);
        }
        if (kt + 1 < n_kt) qmma_cp_wait<1>();
        else               qmma_cp_wait<0>();
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c_chunk = (ks << 1) | ldm_h;
            uint32_t a0[4], a1[4];
            {
                const int rA0 = wm + ldm_r;
                const int rA1 = wm + 16 + ldm_r;
                qmma_ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &sA[cur][rA0][(c_chunk ^ ((rA0 >> 1) & 3)) << 4]);
                qmma_ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &sA[cur][rA1][(c_chunk ^ ((rA1 >> 1) & 3)) << 4]);
            }
            uint32_t b0[4], b1[4];
            {
                const int rW0 = wn + ldm_r;
                const int rW1 = wn + 16 + ldm_r;
                qmma_ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &sW[cur][rW0][(c_chunk ^ ((rW0 >> 1) & 3)) << 4]);
                qmma_ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &sW[cur][rW1][(c_chunk ^ ((rW1 >> 1) & 3)) << 4]);
            }
            // ldmatrix.x4 for 16x32B B: {b[0], b[2]} = first n8 tile, {b[1], b[3]} = second n8 tile.
            qmma_m16n8k32_e4m3(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[2]);
            qmma_m16n8k32_e4m3(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], a0[0], a0[1], a0[2], a0[3], b0[1], b0[3]);
            qmma_m16n8k32_e4m3(acc[0][2][0], acc[0][2][1], acc[0][2][2], acc[0][2][3], a0[0], a0[1], a0[2], a0[3], b1[0], b1[2]);
            qmma_m16n8k32_e4m3(acc[0][3][0], acc[0][3][1], acc[0][3][2], acc[0][3][3], a0[0], a0[1], a0[2], a0[3], b1[1], b1[3]);

            qmma_m16n8k32_e4m3(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[2]);
            qmma_m16n8k32_e4m3(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], a1[0], a1[1], a1[2], a1[3], b0[1], b0[3]);
            qmma_m16n8k32_e4m3(acc[1][2][0], acc[1][2][1], acc[1][2][2], acc[1][2][3], a1[0], a1[1], a1[2], a1[3], b1[0], b1[2]);
            qmma_m16n8k32_e4m3(acc[1][3][0], acc[1][3][1], acc[1][3][2], acc[1][3][3], a1[0], a1[1], a1[2], a1[3], b1[1], b1[3]);
        }
        __syncthreads();
    }

    // Fused per-row x per-channel FP32 dequantize epilogue (vectorized float2 STG.E.64, odd M safe)
    const int gid = lane >> 2;
    const int tig = lane & 3;
    float2 sw_v[4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col0 = bn + wn + ni * 8 + (tig << 1);
        if (col0 < N) {
            const float2 raw = *reinterpret_cast<const float2*>(scale_w + col0);
            sw_v[ni] = make_float2(vit_fp8_finite_scale(raw.x), vit_fp8_finite_scale(raw.y));
        } else {
            sw_v[ni] = make_float2(0.0f, 0.0f);
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = bm + wm + mi * 16 + gid;
        const int r1 = r0 + 8;
        const float sx0 = (r0 < M) ? vit_fp8_finite_scale(scale_x[r0]) : 0.0f;
        const float sx1 = (r1 < M) ? vit_fp8_finite_scale(scale_x[r1]) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = bn + wn + ni * 8 + (tig << 1);
            if (col0 < N) {
                if (r0 < M) {
                    *reinterpret_cast<float2*>(Y_f32 + static_cast<size_t>(r0) * N + col0) =
                        make_float2(acc[mi][ni][0] * sx0 * sw_v[ni].x, acc[mi][ni][1] * sx0 * sw_v[ni].y);
                }
                if (r1 < M) {
                    *reinterpret_cast<float2*>(Y_f32 + static_cast<size_t>(r1) * N + col0) =
                        make_float2(acc[mi][ni][2] * sx1 * sw_v[ni].x, acc[mi][ni][3] * sx1 * sw_v[ni].y);
                }
            }
        }
    }
#else
    (void) A_e4m3; (void) scale_x; (void) W_e4m3; (void) scale_w; (void) Y_f32; (void) M; (void) N; (void) K;
#endif
}

// =================================================================================================
// Device Registry, cuBLASLt Plan Cache, and Non-Owning Weight Table (ZERO Double-Free)
// =================================================================================================

struct Fp8WeightEntry {
    const void* key_ptr = nullptr;     // Non-owning key (VitGpuImpl's DevW::p) — NEVER freed here.
    int rows = 0;
    int cols = 0;
    int src_dtype = kVulcanVitF16;
    const void* src_ptr = nullptr;     // Non-owning source for lazy mode-2 init in explicit A/B tests
    uint8_t* d_w_pt = nullptr;         // Per-tensor E4M3 [rows, cols]
    float*   d_scale_w_pt = nullptr;   // Device scalar scale (amax/448)
    uint8_t* d_w_pc = nullptr;         // Per-channel E4M3 [rows, cols]
    float*   d_scale_w_pc = nullptr;   // Device vector [rows]
};

struct LtFp8Plan {
    bool ok = false;
    cublasLtMatmulDesc_t   op = nullptr;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;
    cublasLtMatmulAlgo_t   algo{};
};

struct ScopedCudaDevice {
    int prev = -1;
    bool switched = false;
    bool ok = false;

    explicit ScopedCudaDevice(int target) noexcept {
        if (target < 0) return;
        const cudaError_t gd = cudaGetDevice(&prev);
        if (gd == cudaErrorCudartUnloading || gd == cudaErrorContextIsDestroyed) return;
        if (gd != cudaSuccess) {
            prev = -1;
            (void) cudaGetLastError();
        }
        if (prev == target) {
            ok = true;
            return;
        }
        if (cudaSetDevice(target) == cudaSuccess) {
            switched = true;
            ok = true;
        } else {
            (void) cudaGetLastError();
        }
    }

    ~ScopedCudaDevice() noexcept {
        if (switched && prev >= 0) {
            (void) cudaSetDevice(prev);
            (void) cudaGetLastError();
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

bool vit_fp8_stream_is_capturing(cudaStream_t st) noexcept {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed: never cudaMalloc/cudaFree on capture query error
    }
    return cap_st != cudaStreamCaptureStatusNone;
}

struct VitFp8DevState {
    int cc = 0;
    cublasLtHandle_t lt = nullptr;
    void*     d_lt_ws = nullptr;
    uint8_t*  d_act_e4m3 = nullptr;
    size_t    act_e4m3_cap = 0;
    float*    d_act_scale_vec = nullptr;  // [M_cap] for per-row; [0] also holds per-tensor amax, [1] scale
    size_t    act_scale_cap = 0;
    float*    d_c_pad = nullptr;          // [M_pad * N] when M % 16 != 0 and out_f16 == false
    size_t    c_pad_cap = 0;
    uint16_t* d_c_f16 = nullptr;          // [M_pad * N] when out_f16 == true (CUDA_R_16F + widen)
    size_t    c_f16_cap = 0;
    uint64_t  scratch_epoch = 0;
    std::vector<Fp8WeightEntry> weights;
    std::map<std::tuple<int, int, int, int>, LtFp8Plan> lt_plans;
    VulcanVitFp8Stats stats{};
};

struct VitFp8Global {
    std::mutex mu;
    VitFp8DevState dev[kMaxDevs]{};
};

VitFp8Global& vit_fp8_global() noexcept {
    static VitFp8Global g;
    return g;
}

int query_cc_locked(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return 0;
    auto& ds = vit_fp8_global().dev[dev];
    if (ds.cc != 0) return ds.cc;
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        ds.cc = maj * 10 + min;
    } else {
        (void) cudaGetLastError();
    }
    return ds.cc;
}

void destroy_lt_plan(LtFp8Plan& p) noexcept {
    if (p.op)   (void) cublasLtMatmulDescDestroy(p.op);
    if (p.layA) (void) cublasLtMatrixLayoutDestroy(p.layA);
    if (p.layB) (void) cublasLtMatrixLayoutDestroy(p.layB);
    if (p.layC) (void) cublasLtMatrixLayoutDestroy(p.layC);
    p = LtFp8Plan{};
}

bool ensure_act_scratch_locked(VitFp8DevState& ds, size_t act_bytes, size_t rows_need,
                               size_t c_pad_elems, size_t c_f16_elems,
                               bool capturing, cudaStream_t st) noexcept {
    const size_t sc_need = std::max<size_t>(rows_need + 4u, 256u);
    const bool need_act   = (ds.d_act_e4m3 == nullptr || ds.act_e4m3_cap < act_bytes);
    const bool need_sc    = (ds.d_act_scale_vec == nullptr || ds.act_scale_cap < sc_need);
    const bool need_cpad  = (c_pad_elems > 0 && (ds.d_c_pad == nullptr || ds.c_pad_cap < c_pad_elems));
    const bool need_cf16  = (c_f16_elems > 0 && (ds.d_c_f16 == nullptr || ds.c_f16_cap < c_f16_elems));
    if (!need_act && !need_sc && !need_cpad && !need_cf16) return true;
    if (capturing) return false;

    const bool freeing_old = (need_act && ds.d_act_e4m3 != nullptr) ||
                             (need_sc && ds.d_act_scale_vec != nullptr) ||
                             (need_cpad && ds.d_c_pad != nullptr) ||
                             (need_cf16 && ds.d_c_f16 != nullptr);
    if (freeing_old) {
        (void) st;
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }

    if (need_act) {
        const size_t cap = std::max(act_bytes, size_t(16) << 20);
        uint8_t* nb = nullptr;
        if (cudaMalloc(&nb, cap) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (ds.d_act_e4m3) (void) cudaFree(ds.d_act_e4m3);
        ds.d_act_e4m3 = nb;
        ds.act_e4m3_cap = cap;
        ++ds.scratch_epoch;
    }
    if (need_sc) {
        float* ns = nullptr;
        if (cudaMalloc(&ns, sc_need * sizeof(float)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (ds.d_act_scale_vec) (void) cudaFree(ds.d_act_scale_vec);
        ds.d_act_scale_vec = ns;
        ds.act_scale_cap = sc_need;
        ++ds.scratch_epoch;
    }
    if (need_cpad) {
        float* nc = nullptr;
        if (cudaMalloc(&nc, c_pad_elems * sizeof(float)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (ds.d_c_pad) (void) cudaFree(ds.d_c_pad);
        ds.d_c_pad = nc;
        ds.c_pad_cap = c_pad_elems;
        ++ds.scratch_epoch;
    }
    if (need_cf16) {
        uint16_t* nh = nullptr;
        if (cudaMalloc(&nh, c_f16_elems * sizeof(uint16_t)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (ds.d_c_f16) (void) cudaFree(ds.d_c_f16);
        ds.d_c_f16 = nh;
        ds.c_f16_cap = c_f16_elems;
        ++ds.scratch_epoch;
    }
    return true;
}

bool ensure_lt_ready_locked(VitFp8DevState& ds, bool capturing) noexcept {
    if (ds.lt != nullptr && ds.d_lt_ws != nullptr) return true;
    if (capturing) return false;
    if (ds.lt == nullptr) {
        if (cublasLtCreate(&ds.lt) != CUBLAS_STATUS_SUCCESS) {
            ds.lt = nullptr;
            return false;
        }
    }
    if (ds.d_lt_ws == nullptr) {
        if (cudaMalloc(&ds.d_lt_ws, kLtWsBytes) != cudaSuccess) {
            (void) cudaGetLastError();
            ds.d_lt_ws = nullptr;
            return false;
        }
    }
    return true;
}

bool ensure_weight_pt_locked(Fp8WeightEntry& e, cudaStream_t st, bool capturing) noexcept {
    if (e.d_w_pt != nullptr && e.d_scale_w_pt != nullptr) return true;
    if (capturing || e.src_ptr == nullptr || e.rows <= 0 || e.cols <= 0 || (e.cols % 8) != 0) return false;
    const size_t elems = static_cast<size_t>(e.rows) * static_cast<size_t>(e.cols);
    uint8_t* wbuf = nullptr;
    float* scbuf = nullptr;  // [0]=amax, [1]=scale_w
    if (cudaMalloc(&wbuf, elems) != cudaSuccess ||
        cudaMalloc(&scbuf, 2 * sizeof(float)) != cudaSuccess) {
        if (wbuf)  (void) cudaFree(wbuf);
        if (scbuf) (void) cudaFree(scbuf);
        (void) cudaGetLastError();
        return false;
    }
    if (cudaMemsetAsync(scbuf, 0, 2 * sizeof(float), st) != cudaSuccess) {
        (void) cudaFree(wbuf); (void) cudaFree(scbuf); (void) cudaGetLastError();
        return false;
    }
    const unsigned b1 = static_cast<unsigned>(std::max<size_t>(1u, std::min<size_t>(((elems >> 3) + 255) / 256, 2048)));
    k_vit_fp8_amax_16_kernel<<<b1, 256, 0, st>>>(static_cast<const uint16_t*>(e.src_ptr), elems, e.src_dtype, scbuf);
    const unsigned b2 = static_cast<unsigned>(std::max<size_t>(1u, std::min<size_t>(((elems >> 3) + 255) / 256, 4096)));
    k_vit_fp8_quant_pt_pad16_kernel<<<b2, 256, 0, st>>>(
        static_cast<const uint16_t*>(e.src_ptr), e.rows, e.rows, e.cols, e.src_dtype, scbuf, scbuf + 1, wbuf);
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaStreamSynchronize(st);
        (void) cudaFree(wbuf); (void) cudaFree(scbuf);
        return false;
    }
    e.d_w_pt = wbuf;
    e.d_scale_w_pt = scbuf;  // scale lives at scbuf + 1.
    return true;
}

bool ensure_weight_pc_locked(Fp8WeightEntry& e, cudaStream_t st, bool capturing) noexcept {
    if (e.d_w_pc != nullptr && e.d_scale_w_pc != nullptr) return true;
    if (capturing || e.src_ptr == nullptr || e.rows <= 0 || e.cols <= 0 || (e.cols % 4) != 0 ||
        (reinterpret_cast<uintptr_t>(e.src_ptr) & 7u) != 0u) return false;
    const size_t elems = static_cast<size_t>(e.rows) * static_cast<size_t>(e.cols);
    uint8_t* wbuf = nullptr;
    float* scbuf = nullptr;
    if (cudaMalloc(&wbuf, elems) != cudaSuccess ||
        cudaMalloc(&scbuf, static_cast<size_t>(e.rows) * sizeof(float)) != cudaSuccess) {
        if (wbuf)  (void) cudaFree(wbuf);
        if (scbuf) (void) cudaFree(scbuf);
        (void) cudaGetLastError();
        return false;
    }
    k_vit_fp8_quant_per_row_kernel<<<static_cast<unsigned>(e.rows), 256, 0, st>>>(
        static_cast<const uint16_t*>(e.src_ptr), e.rows, e.cols, e.src_dtype, wbuf, scbuf);
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaStreamSynchronize(st);
        (void) cudaFree(wbuf); (void) cudaFree(scbuf);
        return false;
    }
    e.d_w_pc = wbuf;
    e.d_scale_w_pc = scbuf;
    return true;
}

LtFp8Plan& get_lt_plan_locked(VitFp8DevState& ds, int N, int M_pad, int K, bool fast_accum,
                              bool out_f16, const float* scale_a_ptr, const float* scale_b_ptr,
                              const void* d_w_pt, const void* d_act_e4m3, void* d_c_tune,
                              cudaStream_t st) noexcept {
    const int flags = (fast_accum ? 1 : 0) | (out_f16 ? 2 : 0);
    const auto key = std::make_tuple(N, M_pad, K, flags);
    auto it = ds.lt_plans.find(key);
    if (it != ds.lt_plans.end()) return it->second;

    LtFp8Plan& p = ds.lt_plans[key];
    const cublasOperation_t opT = CUBLAS_OP_T;
    const cublasOperation_t opN = CUBLAS_OP_N;
    const int8_t fa = fast_accum ? 1 : 0;
    const cudaDataType_t c_type = out_f16 ? CUDA_R_16F : CUDA_R_32F;

    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a_ptr, sizeof(scale_a_ptr)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_ptr, sizeof(scale_b_ptr)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_8F_E4M3, K, M_pad, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&p.layC, c_type, N, M_pad, N) != CUBLAS_STATUS_SUCCESS) {
        destroy_lt_plan(p);
        return p;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    const size_t ws = kLtWsBytes;
    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulHeuristicResult_t res[8];
        int got = 0;
        if (cublasLtMatmulAlgoGetHeuristic(ds.lt, p.op, p.layA, p.layB, p.layC, p.layC,
                                           pref, 8, res, &got) == CUBLAS_STATUS_SUCCESS) {
            const bool can_tune = (got > 1 && d_w_pt != nullptr && d_act_e4m3 != nullptr && d_c_tune != nullptr &&
                                   !vit_fp8_stream_is_capturing(st));
            if (can_tune) {
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                const bool ev_ok = (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess);
                float best_ms = 1e30f;
                const float alpha = 1.0f, beta = 0.0f;
                for (int i = 0; i < got; ++i) {
                    if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > kLtWsBytes) continue;
                    // Verify candidate actually executes cleanly before timing
                    if (cublasLtMatmul(ds.lt, p.op, &alpha, d_w_pt, p.layA, d_act_e4m3, p.layB,
                                       &beta, d_c_tune, p.layC, d_c_tune, p.layC,
                                       &res[i].algo, ds.d_lt_ws, kLtWsBytes, st) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    if (!ev_ok) {
                        p.algo = res[i].algo;
                        p.ok = true;
                        break;
                    }
                    (void) cudaEventRecord(ev0, st);
                    bool run_ok = true;
                    for (int r = 0; r < 3; ++r) {
                        if (cublasLtMatmul(ds.lt, p.op, &alpha, d_w_pt, p.layA, d_act_e4m3, p.layB,
                                           &beta, d_c_tune, p.layC, d_c_tune, p.layC,
                                           &res[i].algo, ds.d_lt_ws, kLtWsBytes, st) != CUBLAS_STATUS_SUCCESS) {
                            run_ok = false;
                            break;
                        }
                    }
                    (void) cudaEventRecord(ev1, st);
                    if (run_ok && cudaEventSynchronize(ev1) == cudaSuccess) {
                        float ms = 1e30f;
                        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < best_ms) {
                            best_ms = ms;
                            p.algo = res[i].algo;
                            p.ok = true;
                        }
                    }
                }
                if (ev0) (void) cudaEventDestroy(ev0);
                if (ev1) (void) cudaEventDestroy(ev1);
            }
            if (!p.ok) {
                for (int i = 0; i < got; ++i) {
                    if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= kLtWsBytes) {
                        p.algo = res[i].algo;
                        p.ok = true;
                        break;
                    }
                }
            }
        }
    }
    if (pref) (void) cublasLtMatmulPreferenceDestroy(pref);
    if (!p.ok) destroy_lt_plan(p);
    return p;
}

VitFp8Kgrp128Ops& kgrp128_bound_ops() noexcept {
    static VitFp8Kgrp128Ops ops{};
    return ops;
}

}  // namespace

void vit_fp8_kgrp128_bind_ops(const VitFp8Kgrp128Ops& ops) noexcept {
    kgrp128_bound_ops() = ops;
}

bool vulcan_vit_fp8_tc_active(int device) noexcept {
    const int mode = vulcan_vit_fp8_tc_mode();
    if (mode <= 0 || device < 0 || device >= kMaxDevs) return false;
    if (mode == 3) {
#if defined(STRATA_AGX_VIT_FP8_KGRP128)
        return vit_fp8_kgrp128_active(device);
#else
        if (kgrp128_bound_ops().gemm == nullptr) return false;
#endif
    }
    std::lock_guard<std::mutex> lk(vit_fp8_global().mu);
    return query_cc_locked(device) >= 89;
}

bool vulcan_vit_fp8_register_weight(int device, const void* key_ptr, const void* d_src_16,
                                    int src_dtype, int rows, int cols, const char* name,
                                    void* stream) noexcept {
    if (device < 0 || device >= kMaxDevs || key_ptr == nullptr || d_src_16 == nullptr) return false;
    if (src_dtype != kVulcanVitF16 && src_dtype != kVulcanVitBF16) return false;
    if (!vulcan_vit_fp8_weight_eligible_level(name, rows, cols, vulcan_vit_fp8_protect_ends_level())) return false;

    const int mode = vulcan_vit_fp8_tc_mode();
    if (mode == 3) {
#if defined(STRATA_AGX_VIT_FP8_KGRP128)
        return vit_fp8_kgrp128_register_weight(device, key_ptr, d_src_16, src_dtype, rows, cols, name, stream);
#else
        auto fn = kgrp128_bound_ops().register_weight;
        return (fn != nullptr) ? fn(device, key_ptr, d_src_16, src_dtype, rows, cols, name, stream) : false;
#endif
    }

    std::lock_guard<std::mutex> lk(vit_fp8_global().mu);
    if (query_cc_locked(device) < 89) return false;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) return false;

    auto& ds = vit_fp8_global().dev[device];
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (vit_fp8_stream_is_capturing(st)) return false;
    if (rows <= 0 || cols <= 0 || (cols % 8) != 0) return false;
    if (mode == 2 && (reinterpret_cast<uintptr_t>(d_src_16) & 7u) != 0u) return false;

    for (auto& e : ds.weights) {
        if (e.key_ptr == key_ptr) {
            // Caller may have freed and reallocated key_ptr with a new matrix/shape: flush cached FP8 copies.
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (e.d_w_pt)       { (void) cudaFree(e.d_w_pt);       e.d_w_pt = nullptr; }
            if (e.d_scale_w_pt) { (void) cudaFree(e.d_scale_w_pt); e.d_scale_w_pt = nullptr; }
            if (e.d_w_pc)       { (void) cudaFree(e.d_w_pc);       e.d_w_pc = nullptr; }
            if (e.d_scale_w_pc) { (void) cudaFree(e.d_scale_w_pc); e.d_scale_w_pc = nullptr; }
            ++ds.scratch_epoch;
            (void) cudaGetLastError();
            e.rows = rows;
            e.cols = cols;
            e.src_dtype = src_dtype;
            e.src_ptr = d_src_16;
            const bool ok = (mode == 2) ? ensure_weight_pc_locked(e, st, /*capturing=*/false)
                                        : ensure_weight_pt_locked(e, st, /*capturing=*/false);
            if (ok && st == nullptr) (void) cudaStreamSynchronize(nullptr);
            return ok;
        }
    }

    Fp8WeightEntry ne{};
    ne.key_ptr = key_ptr;
    ne.rows = rows;
    ne.cols = cols;
    ne.src_dtype = src_dtype;
    ne.src_ptr = d_src_16;
    bool ok = (mode == 2) ? ensure_weight_pc_locked(ne, st, /*capturing=*/false)
                          : ensure_weight_pt_locked(ne, st, /*capturing=*/false);
    if (!ok) return false;
    if (st == nullptr) (void) cudaStreamSynchronize(nullptr);
    ds.weights.push_back(ne);
    ds.stats.weight_count = ds.weights.size();
    ds.stats.weight_fp8_bytes += static_cast<size_t>(rows) * static_cast<size_t>(cols);
    return true;
}

bool vulcan_vit_fp8_gemm_explicit(int device, const void* key_ptr, const void* d_a_16, int a_dtype,
                                  int M, int N, int K, float* d_y_f32, int mode, bool fast_accum,
                                  std::string& err, void* stream, bool out_f16) noexcept {
    if (mode == 3) {
#if defined(STRATA_AGX_VIT_FP8_KGRP128)
        return vit_fp8_kgrp128_gemm(device, key_ptr, d_a_16, a_dtype, M, N, K, d_y_f32, err, stream);
#else
        auto fn = kgrp128_bound_ops().gemm;
        return (fn != nullptr) ? fn(device, key_ptr, d_a_16, a_dtype, M, N, K, d_y_f32, err, stream) : false;
#endif
    }
    if (device < 0 || device >= kMaxDevs || key_ptr == nullptr || d_a_16 == nullptr || d_y_f32 == nullptr ||
        M <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0) {
        return false;
    }
    if (a_dtype != kVulcanVitF16 && a_dtype != kVulcanVitBF16) return false;
    if (mode == 2 && (((reinterpret_cast<uintptr_t>(d_a_16) & 7u) != 0u) ||
                      ((reinterpret_cast<uintptr_t>(d_y_f32) & 7u) != 0u))) {
        return false;
    }

    std::lock_guard<std::mutex> lk(vit_fp8_global().mu);
    if (query_cc_locked(device) < 89) return false;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) return false;
    auto& ds = vit_fp8_global().dev[device];

    Fp8WeightEntry* we = nullptr;
    for (auto& e : ds.weights) {
        if (e.key_ptr == key_ptr && e.rows == N && e.cols == K) { we = &e; break; }
    }
    if (we == nullptr) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = vit_fp8_stream_is_capturing(st);
    if (mode == 2) {
        if (!ensure_weight_pc_locked(*we, st, capturing)) { ++ds.stats.fallbacks; return false; }
        const size_t act_bytes = static_cast<size_t>(M) * static_cast<size_t>(K);
        if (!ensure_act_scratch_locked(ds, act_bytes, static_cast<size_t>(M), 0u, 0u, capturing, st)) {
            ++ds.stats.fallbacks;
            return false;
        }
        k_vit_fp8_quant_per_row_kernel<<<static_cast<unsigned>(M), 256, 0, st>>>(
            static_cast<const uint16_t*>(d_a_16), M, K, a_dtype, ds.d_act_e4m3, ds.d_act_scale_vec);
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 127) / 128));
        k_vit_fp8_qmma_per_row_kernel<<<grid, 256, 0, st>>>(
            ds.d_act_e4m3, ds.d_act_scale_vec, we->d_w_pc, we->d_scale_w_pc, d_y_f32, M, N, K);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("vulcan vit fp8 qmma: ") + cudaGetErrorString(e);
            ++ds.stats.fallbacks;
            return false;
        }
        ++ds.stats.qmma_per_row_calls;
        return true;
    }

    // Mode 1: cuBLASLt FP8 E4M3 TN with automatic ceil16(M) scratch pad + optional CUDA_R_16F output.
    const int M_pad = vulcan_vit_fp8_ceil16(M);
    if (!out_f16 && M_pad == M && ((reinterpret_cast<uintptr_t>(d_y_f32) & 15u) != 0u)) {
        ++ds.stats.fallbacks;
        return false;
    }
    if (!ensure_lt_ready_locked(ds, capturing) || !ensure_weight_pt_locked(*we, st, capturing)) {
        ++ds.stats.fallbacks;
        return false;
    }
    const size_t act_bytes = static_cast<size_t>(M_pad) * static_cast<size_t>(K);
    const size_t pad_out_elems = static_cast<size_t>(M_pad) * static_cast<size_t>(N);
    const size_t c_pad_elems = (!out_f16 && M_pad != M) ? pad_out_elems : 0u;
    const size_t c_f16_elems = out_f16 ? pad_out_elems : 0u;
    if (!ensure_act_scratch_locked(ds, act_bytes, 4u, c_pad_elems, c_f16_elems, capturing, st)) {
        ++ds.stats.fallbacks;
        return false;
    }

    float* const d_a_amax  = ds.d_act_scale_vec;
    float* const d_a_scale = ds.d_act_scale_vec + 1;
    const float* const d_w_scale = we->d_scale_w_pt + 1;
    if (cudaMemsetAsync(d_a_amax, 0, 2 * sizeof(float), st) != cudaSuccess) {
        (void) cudaGetLastError();
        ++ds.stats.fallbacks;
        return false;
    }

    const size_t valid_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
    const unsigned b1 = static_cast<unsigned>(std::max<size_t>(1u, std::min<size_t>(((valid_elems >> 3) + 255) / 256, 2048)));
    k_vit_fp8_amax_16_kernel<<<b1, 256, 0, st>>>(static_cast<const uint16_t*>(d_a_16), valid_elems, a_dtype, d_a_amax);
    const size_t pad_elems8 = (static_cast<size_t>(M_pad) * static_cast<size_t>(K)) >> 3;
    const unsigned b2 = static_cast<unsigned>(std::max<size_t>(1u, std::min<size_t>((pad_elems8 + 255) / 256, 4096)));
    k_vit_fp8_quant_pt_pad16_kernel<<<b2, 256, 0, st>>>(
        static_cast<const uint16_t*>(d_a_16), M, M_pad, K, a_dtype, d_a_amax, d_a_scale, ds.d_act_e4m3);
    if (cudaGetLastError() != cudaSuccess) { ++ds.stats.fallbacks; return false; }

    void* const c_out = out_f16 ? static_cast<void*>(ds.d_c_f16)
                                : static_cast<void*>((M_pad == M) ? d_y_f32 : ds.d_c_pad);
    LtFp8Plan& plan = get_lt_plan_locked(ds, N, M_pad, K, fast_accum, out_f16, d_w_scale, d_a_scale,
                                         we->d_w_pt, ds.d_act_e4m3, c_out, st);
    if (!plan.ok) { ++ds.stats.fallbacks; return false; }

    // Update scale pointers per call (different weight matrices have different d_w_scale)
    (void) cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale, sizeof(d_w_scale));
    (void) cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_a_scale, sizeof(d_a_scale));

    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t s = cublasLtMatmul(
        ds.lt, plan.op, &alpha,
        we->d_w_pt, plan.layA,
        ds.d_act_e4m3, plan.layB,
        &beta, c_out, plan.layC, c_out, plan.layC,
        &plan.algo, ds.d_lt_ws, kLtWsBytes, st);
    if (s != CUBLAS_STATUS_SUCCESS) {
        ++ds.stats.fallbacks;
        return false;
    }
    if (out_f16) {
        const size_t valid_out = static_cast<size_t>(M) * static_cast<size_t>(N);
        const unsigned bw = static_cast<unsigned>(std::max<size_t>(1u, std::min<size_t>(((valid_out >> 2) + 255) / 256, 4096)));
        k_vit_fp8_widen_f16_to_f32_kernel<<<bw, 256, 0, st>>>(ds.d_c_f16, d_y_f32, valid_out);
        if (cudaGetLastError() != cudaSuccess) { ++ds.stats.fallbacks; return false; }
    } else if (M_pad != M) {
        if (cudaMemcpyAsync(d_y_f32, ds.d_c_pad, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            (void) cudaGetLastError();
            ++ds.stats.fallbacks;
            return false;
        }
    }
    ++ds.stats.lt_calls;
    return true;
}

bool vulcan_vit_fp8_gemm_only_prequant(int device, const void* key_ptr, int M, int N, int K,
                                       float* d_y_f32, int mode, bool fast_accum, bool out_f16,
                                       std::string& err, void* stream) noexcept {
    if (device < 0 || device >= kMaxDevs || key_ptr == nullptr || d_y_f32 == nullptr ||
        M <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0) {
        return false;
    }
    if (mode == 2 && ((reinterpret_cast<uintptr_t>(d_y_f32) & 7u) != 0u)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(vit_fp8_global().mu);
    if (query_cc_locked(device) < 89) return false;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) return false;
    auto& ds = vit_fp8_global().dev[device];
    if (ds.d_act_e4m3 == nullptr || ds.d_act_scale_vec == nullptr) return false;

    Fp8WeightEntry* we = nullptr;
    for (auto& e : ds.weights) {
        if (e.key_ptr == key_ptr && e.rows == N && e.cols == K) { we = &e; break; }
    }
    if (we == nullptr) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (mode == 2) {
        const size_t act_bytes = static_cast<size_t>(M) * static_cast<size_t>(K);
        if (ds.act_e4m3_cap < act_bytes || ds.act_scale_cap < static_cast<size_t>(M)) return false;
        if (we->d_w_pc == nullptr || we->d_scale_w_pc == nullptr) return false;
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 127) / 128));
        k_vit_fp8_qmma_per_row_kernel<<<grid, 256, 0, st>>>(
            ds.d_act_e4m3, ds.d_act_scale_vec, we->d_w_pc, we->d_scale_w_pc, d_y_f32, M, N, K);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("vulcan vit fp8 qmma gemm-only: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    if (we->d_w_pt == nullptr || we->d_scale_w_pt == nullptr || ds.lt == nullptr || ds.d_lt_ws == nullptr) return false;
    const int M_pad = vulcan_vit_fp8_ceil16(M);
    const size_t act_bytes = static_cast<size_t>(M_pad) * static_cast<size_t>(K);
    const size_t pad_out_elems = static_cast<size_t>(M_pad) * static_cast<size_t>(N);
    if (ds.act_e4m3_cap < act_bytes || ds.act_scale_cap < 2u) return false;
    if (out_f16) {
        if (ds.d_c_f16 == nullptr || ds.c_f16_cap < pad_out_elems) return false;
    } else if (M_pad != M) {
        if (ds.d_c_pad == nullptr || ds.c_pad_cap < pad_out_elems) return false;
    } else if ((reinterpret_cast<uintptr_t>(d_y_f32) & 15u) != 0u) {
        return false;
    }
    const float* const d_w_scale = we->d_scale_w_pt + 1;
    const float* const d_a_scale = ds.d_act_scale_vec + 1;
    void* const c_out = out_f16 ? static_cast<void*>(ds.d_c_f16)
                                : static_cast<void*>((M_pad == M) ? d_y_f32 : ds.d_c_pad);
    if (c_out == nullptr) return false;
    LtFp8Plan& plan = get_lt_plan_locked(ds, N, M_pad, K, fast_accum, out_f16, d_w_scale, d_a_scale,
                                         we->d_w_pt, ds.d_act_e4m3, c_out, st);
    if (!plan.ok) return false;
    (void) cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale, sizeof(d_w_scale));
    (void) cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_a_scale, sizeof(d_a_scale));
    const float alpha = 1.0f, beta = 0.0f;
    if (cublasLtMatmul(ds.lt, plan.op, &alpha,
                       we->d_w_pt, plan.layA,
                       ds.d_act_e4m3, plan.layB,
                       &beta, c_out, plan.layC, c_out, plan.layC,
                       &plan.algo, ds.d_lt_ws, kLtWsBytes, st) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    return true;
}

bool vulcan_vit_fp8_gemm(int device, const void* key_ptr, const void* d_a_16, int a_dtype,
                         int M, int N, int K, float* d_y_f32, std::string& err,
                         void* stream, int mode_override) noexcept {
    const int mode = (mode_override > 0) ? mode_override : vulcan_vit_fp8_tc_mode();
    if (mode <= 0) return false;
    const bool ok = vulcan_vit_fp8_gemm_explicit(device, key_ptr, d_a_16, a_dtype, M, N, K, d_y_f32,
                                                 mode, vulcan_vit_fp8_fast_accum_enabled(), err, stream,
                                                 vulcan_vit_fp8_out_f16_enabled());
    if (ok) {
        static bool s_logged_vit_fp8 = false;
        if (!s_logged_vit_fp8) {
            s_logged_vit_fp8 = true;
            std::fprintf(stderr, "[strata-agx] vit_fp8_tc: active (mode=%d, protect_ends=%d)\n",
                         mode, vulcan_vit_fp8_protect_ends_enabled() ? 1 : 0);
        }
    }
    return ok;
}

uint64_t vulcan_vit_fp8_scratch_epoch(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return 0ull;
    std::lock_guard<std::mutex> lk(vit_fp8_global().mu);
    return vit_fp8_global().dev[device].scratch_epoch;
}

void vulcan_vit_fp8_release_device(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return;
#if defined(STRATA_AGX_VIT_FP8_KGRP128)
    vit_fp8_kgrp128_release_device(device);
#else
    if (auto fn = kgrp128_bound_ops().release_device; fn != nullptr) fn(device);
#endif
    std::lock_guard<std::mutex> lk(vit_fp8_global().mu);
    auto& ds = vit_fp8_global().dev[device];
    const int cc_keep = ds.cc;
    const uint64_t next_epoch = ds.scratch_epoch + 1ull;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) {
        ds = VitFp8DevState{};
        ds.cc = cc_keep;
        ds.scratch_epoch = next_epoch;
        return;
    }
    (void) cudaDeviceSynchronize();
    for (auto& kv : ds.lt_plans) destroy_lt_plan(kv.second);
    ds.lt_plans.clear();
    for (auto& e : ds.weights) {
        if (e.d_w_pt)       (void) cudaFree(e.d_w_pt);
        if (e.d_scale_w_pt) (void) cudaFree(e.d_scale_w_pt);
        if (e.d_w_pc)       (void) cudaFree(e.d_w_pc);
        if (e.d_scale_w_pc) (void) cudaFree(e.d_scale_w_pc);
    }
    ds.weights.clear();
    if (ds.d_lt_ws)         (void) cudaFree(ds.d_lt_ws);
    if (ds.d_act_e4m3)      (void) cudaFree(ds.d_act_e4m3);
    if (ds.d_act_scale_vec) (void) cudaFree(ds.d_act_scale_vec);
    if (ds.d_c_pad)         (void) cudaFree(ds.d_c_pad);
    if (ds.d_c_f16)         (void) cudaFree(ds.d_c_f16);
    if (ds.lt)              (void) cublasLtDestroy(ds.lt);
    ds = VitFp8DevState{};
    ds.cc = cc_keep;
    ds.scratch_epoch = next_epoch;
    (void) cudaGetLastError();
}

VulcanVitFp8Stats vulcan_vit_fp8_stats(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return VulcanVitFp8Stats{};
    std::lock_guard<std::mutex> lk(vit_fp8_global().mu);
    return vit_fp8_global().dev[device].stats;
}

}  // namespace strata::agx
