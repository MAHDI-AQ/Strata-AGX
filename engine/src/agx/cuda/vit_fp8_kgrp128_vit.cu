// src/agx/cuda/vit_fp8_kgrp128_vit.cu - Ada (sm_89) K_GRP=128 Block-Scaled FP8 E4M3
// Tensor-Core GEMM (`QMMA.16832.F32.E4M3.E4M3`) for Vision Transformer (`STRATA_VIT_FP8_TC=3`).
//
// NOTE: File ends with `*_vit.cu` so it does NOT auto-glob into `strata_kernels`; attached cleanly
// to `strata_vit_own` (`agx_vit_fa2.cmake`) and `agx_vit_fp8_kgrp128_gpu_test` (`agx_arch_perf_tests.cmake`).
//
// Zero-Reg-Spill Microarchitecture (`sm_86` clean stub; `sm_89` 0 B STACK / 0 B LOCAL):
//   - Quantizer (`k_vit_fp8_quant_kgrp128_kernel`): 1 warp = 128 elements (4 elems/lane), 0 B SMEM,
//     0 `__syncthreads()`, single global read, exact Prime-269 zero-padding (`K -> ceil128(K)`,
//     `4304 -> 4352 = 34 * 128`), writes group-major `scale[g * rows + r]`.
//   - GEMM (`k_vit_fp8_qmma_kgrp128_kernel`): Tile BM=64, BN=64, BK=64, 256 threads (4x2 warps,
//     16x32/warp -> 16 total_acc + 16 grp_acc regs -> ~72 regs/thread, 0 B ptxas reg-spills), 16 KiB SMEM
//     (3 CTAs/SM = 50% occupancy), 2-stage `cp.async.cg` with bank-conflict-free XOR swizzle,
//     coalesced group-major `scale_x`/`scale_w` fold after every K_GRP=128 group, vectorized
//     `float2` (`STG.E.64`) epilogue with exact arbitrary odd-M/N bounds masking.
//   - Zero device lambdas (compiles cleanly with standard C++17 NVCC without `--extended-lambda`).

#ifndef STRATA_AGX_VIT_FP8_KGRP128
#define STRATA_AGX_VIT_FP8_KGRP128 1
#endif
#include "strata/agx/vit_fp8_kgrp128.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace strata::agx {
namespace {

constexpr int    kMaxDevs           = 32;
constexpr size_t kInitActFp8Bytes   = size_t(40) << 20;   // 40 MiB (covers M=8192 x K_pad=4608 = 36.0 MiB w/o capture realloc)
constexpr size_t kInitActScaleElems = size_t(524288);     // 2 MiB (covers M=8192 x n_grp=36 = 294,912 w/o capture realloc)

std::atomic<bool> g_kgrp128_logged{false};
std::atomic<bool> g_kgrp128_3stage_logged{false};

void kgrp128_log_active_once(int device, int protect_ends) noexcept {
    bool expected = false;
    if (g_kgrp128_logged.compare_exchange_strong(expected, true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] vit_fp8_tc: active (mode=3, dev=%d, protect_ends=%d, kgrp=128)\n",
                     device, protect_ends);
    }
}

void kgrp128_log_3stage_once(int device, bool linear_cta) noexcept {
    bool expected = false;
    if (g_kgrp128_3stage_logged.compare_exchange_strong(expected, true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] vit_fp8_kgrp128: 3stage cp.async active (dev=%d, sm_89+, grid_128>=128, linear_cta=%d)\n",
                     device, linear_cta ? 1 : 0);
    }
}

// =================================================================================================
// Device FP8 E4M3 (`satfinite`) Conversion & sm_89 QMMA.16832.F32.E4M3.E4M3 Primitives
// =================================================================================================

__device__ __forceinline__ float kgrp_load_src16_f32(const uint16_t* p, int dtype) {
    if (dtype == kVitFp8SrcBF16) return __uint_as_float(static_cast<uint32_t>(*p) << 16);
    return __half2float(__ushort_as_half(*p));
}

__device__ __forceinline__ void kgrp_unpack_4src16(const uint2& s4, int dtype,
                                                   float& f0, float& f1, float& f2, float& f3) {
    if (dtype == kVitFp8SrcBF16) {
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

__device__ __forceinline__ uint16_t kgrp_cvt_2f32_to_e4m3x2_sat(float a, float b) {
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

__device__ __forceinline__ uint32_t kgrp_cvt_4f32_to_e4m3x4_sat(float a0, float a1, float a2, float a3) {
    const uint16_t lo = kgrp_cvt_2f32_to_e4m3x2_sat(a0, a1);
    const uint16_t hi = kgrp_cvt_2f32_to_e4m3x2_sat(a2, a3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

[[maybe_unused]] __device__ __forceinline__ float kgrp_finite_scale(float s) {
    return isfinite(s) ? s : 0.0f;
}

__device__ __forceinline__ float kgrp_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// =================================================================================================
// Kernel 1: 1-Warp = 128-Elem Zero-SMEM Block Quantizer with Exact Prime-269 Zero-Padding
// Grid: dim3(n_grp, (rows + 7) / 8), Block: 256 (8 warps = 8 rows per CTA).
// Output:
//   - dst_e4m3[rows, K_pad] (row-major; exact 0x00 in [K .. K_pad - 1], 0 OOB reads)
//   - dst_scale[n_grp, rows] (group-major `dst_scale[g * rows + r] = amax / 448.0f`)
// =================================================================================================

__global__ void __launch_bounds__(256, 4)
k_vit_fp8_quant_kgrp128_kernel(const uint16_t* __restrict__ src,
                               int rows, int K, int K_pad, int dtype,
                               uint8_t* __restrict__ dst_e4m3,
                               float* __restrict__ dst_scale) {
    const int g = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.y) * 8 + warp;
    if (r >= rows) return;

    const int k = g * kVitFp8KGrpSize + (lane << 2);
    const uint16_t* srow = src + static_cast<size_t>(r) * K;
    uint32_t* drow4 = reinterpret_cast<uint32_t*>(dst_e4m3 + static_cast<size_t>(r) * K_pad);

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    if (k + 4 <= K && ((reinterpret_cast<uintptr_t>(srow + k) & 7u) == 0u)) {
        const uint2 s4 = *reinterpret_cast<const uint2*>(srow + k);
        kgrp_unpack_4src16(s4, dtype, f0, f1, f2, f3);
    } else if (k < K) {
        if (k + 0 < K) f0 = kgrp_load_src16_f32(srow + k + 0, dtype);
        if (k + 1 < K) f1 = kgrp_load_src16_f32(srow + k + 1, dtype);
        if (k + 2 < K) f2 = kgrp_load_src16_f32(srow + k + 2, dtype);
        if (k + 3 < K) f3 = kgrp_load_src16_f32(srow + k + 3, dtype);
    }

    float mx = 0.0f;
    if (isfinite(f0)) mx = fmaxf(mx, fabsf(f0));
    if (isfinite(f1)) mx = fmaxf(mx, fabsf(f1));
    if (isfinite(f2)) mx = fmaxf(mx, fabsf(f2));
    if (isfinite(f3)) mx = fmaxf(mx, fabsf(f3));
    mx = kgrp_warp_max(mx);

    const float sc  = (mx > 1e-30f) ? (mx * (1.0f / kVitFp8E4M3Max)) : 0.0f;
    const float inv = (mx > 1e-30f) ? (kVitFp8E4M3Max / mx) : 0.0f;
    if (lane == 0) {
        dst_scale[static_cast<size_t>(g) * rows + r] = sc;
    }

    const int out_idx4 = (g << 5) + lane;
    if (k < K) {
        drow4[out_idx4] = kgrp_cvt_4f32_to_e4m3x4_sat(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
    } else {
        drow4[out_idx4] = 0u;
    }
}

// =================================================================================================
// Kernel 2: Zero-Reg-Spill Ada sm_89 K_GRP=128 Block-Scaled QMMA.16832.F32.E4M3.E4M3 GEMM
// Tile: BM=64, BN=64, BK=64, 256 threads (4x2 warps -> 16x32/warp), 16 KiB SMEM (3 CTAs/SM).
// =================================================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
__device__ __forceinline__ void kgrp_cp_async_16_full(void* dst_smem, const void* src_glob) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(d), "l"(src_glob) : "memory");
}
__device__ __forceinline__ void kgrp_cp_async_16_pred(void* dst_smem, const void* src_glob, int src_bytes) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(d), "l"(src_glob), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void kgrp_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void kgrp_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void kgrp_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                 const void* src_smem) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(src_smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void kgrp_qmma_m16n8k32_e4m3(float& d0, float& d1, float& d2, float& d3,
                                                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void kgrp_stage_tile64(uint8_t (&sA)[2][64][64],
                                                  uint8_t (&sW)[2][64][64],
                                                  int st, int k0,
                                                  const uint8_t* A_e4m3, const uint8_t* W_e4m3,
                                                  int M, int N, int K_pad,
                                                  int bm, int bn, int ld_r, int ld_c, int sw_c,
                                                  bool full_mn) {
    const int gk = k0 + (ld_c << 4);
    if (full_mn) {
        kgrp_cp_async_16_full(&sA[st][ld_r][sw_c << 4],
                              A_e4m3 + static_cast<size_t>(bm + ld_r) * K_pad + gk);
        kgrp_cp_async_16_full(&sW[st][ld_r][sw_c << 4],
                              W_e4m3 + static_cast<size_t>(bn + ld_r) * K_pad + gk);
    } else {
        const int gm = bm + ld_r;
        const int gn = bn + ld_r;
        kgrp_cp_async_16_pred(&sA[st][ld_r][sw_c << 4],
                              A_e4m3 + static_cast<size_t>(min(gm, M - 1)) * K_pad + gk,
                              (gm < M) ? 16 : 0);
        kgrp_cp_async_16_pred(&sW[st][ld_r][sw_c << 4],
                              W_e4m3 + static_cast<size_t>(min(gn, N - 1)) * K_pad + gk,
                              (gn < N) ? 16 : 0);
    }
    kgrp_cp_commit();
}

__device__ __forceinline__ void kgrp_mma_tile64(const uint8_t (&sA)[2][64][64],
                                                const uint8_t (&sW)[2][64][64],
                                                int st, int wm, int wn, int ldm_r, int ldm_h,
                                                float (&grp_acc)[4][4]) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int c_chunk = (ks << 1) | ldm_h;
        uint32_t a[4];
        const int rA = wm + ldm_r;
        kgrp_ldmatrix_x4(a[0], a[1], a[2], a[3], &sA[st][rA][(c_chunk ^ ((rA >> 1) & 3)) << 4]);

        uint32_t b0[4], b1[4];
        const int rW0 = wn + ldm_r;
        const int rW1 = wn + 16 + ldm_r;
        kgrp_ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &sW[st][rW0][(c_chunk ^ ((rW0 >> 1) & 3)) << 4]);
        kgrp_ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &sW[st][rW1][(c_chunk ^ ((rW1 >> 1) & 3)) << 4]);

        kgrp_qmma_m16n8k32_e4m3(grp_acc[0][0], grp_acc[0][1], grp_acc[0][2], grp_acc[0][3], a[0], a[1], a[2], a[3], b0[0], b0[2]);
        kgrp_qmma_m16n8k32_e4m3(grp_acc[1][0], grp_acc[1][1], grp_acc[1][2], grp_acc[1][3], a[0], a[1], a[2], a[3], b0[1], b0[3]);
        kgrp_qmma_m16n8k32_e4m3(grp_acc[2][0], grp_acc[2][1], grp_acc[2][2], grp_acc[2][3], a[0], a[1], a[2], a[3], b1[0], b1[2]);
        kgrp_qmma_m16n8k32_e4m3(grp_acc[3][0], grp_acc[3][1], grp_acc[3][2], grp_acc[3][3], a[0], a[1], a[2], a[3], b1[1], b1[3]);
    }
}
#endif

__global__ void __launch_bounds__(256, 2)
k_vit_fp8_qmma_kgrp128_kernel(const uint8_t* __restrict__ A_e4m3,
                              const float* __restrict__ scale_x,
                              const uint8_t* __restrict__ W_e4m3,
                              const float* __restrict__ scale_w,
                              float* __restrict__ Y_f32,
                              int M, int N, int K_pad) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    // 2 stages x (64x64 A + 64x64 W) = 16,384 B SMEM -> 3 CTAs/SM = 50% occupancy, 0 B ptxas reg-spills.
    __shared__ __align__(16) uint8_t sA[2][64][64];
    __shared__ __align__(16) uint8_t sW[2][64][64];

    const int bm = static_cast<int>(blockIdx.y) * 64;
    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;        // 0..7
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;  // 0, 16, 32, 48
    const int wn = (warp & 1) * 32;   // 0, 32

    const int ld_r = tid >> 2;        // 0..63
    const int ld_c = tid & 3;         // 0..3 (16B chunk in BK=64)
    const int sw_c = ld_c ^ ((ld_r >> 1) & 3);
    const bool full_mn = (bm + 64 <= M) && (bn + 64 <= N);

    const int n_grp = K_pad >> 7;     // K_pad / 128 (>= 1)
    if (n_grp <= 0) return;

    float total_acc[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) total_acc[ni][e] = 0.0f;

    const int ldm_r = lane & 15;
    const int ldm_h = lane >> 4;
    const int gid   = lane >> 2;
    const int tig   = lane & 3;
    const int r0    = bm + wm + gid;
    const int r1    = r0 + 8;

    // Prologue: load group 0, half 0 (k=0..63) into stage 0
    kgrp_stage_tile64(sA, sW, 0, 0, A_e4m3, W_e4m3, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);

    for (int g = 0; g < n_grp; ++g) {
        float grp_acc[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) grp_acc[ni][e] = 0.0f;

        // Half 0 (k = g*128 .. g*128+63 in stage 0); overlap prefetch of Half 1 into stage 1
        kgrp_stage_tile64(sA, sW, 1, (g << 7) + 64, A_e4m3, W_e4m3, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
        kgrp_cp_wait<1>();
        __syncthreads();
        kgrp_mma_tile64(sA, sW, 0, wm, wn, ldm_r, ldm_h, grp_acc);
        __syncthreads();

        // Half 1 (k = g*128+64 .. g*128+127 in stage 1); overlap prefetch of group g+1 Half 0 into stage 0
        if (g + 1 < n_grp) {
            kgrp_stage_tile64(sA, sW, 0, (g + 1) << 7, A_e4m3, W_e4m3, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
            kgrp_cp_wait<1>();
        } else {
            kgrp_cp_wait<0>();
        }
        __syncthreads();

        // Hoist coalesced group-major scale loads ahead of Half 1 QMMAs to hide L2/DRAM latency.
        const size_t sx_off = static_cast<size_t>(g) * static_cast<size_t>(M);
        const size_t sw_off = static_cast<size_t>(g) * static_cast<size_t>(N);
        const float sx0 = (r0 < M) ? kgrp_finite_scale(scale_x[sx_off + r0]) : 0.0f;
        const float sx1 = (r1 < M) ? kgrp_finite_scale(scale_x[sx_off + r1]) : 0.0f;
        float2 sw_v[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = bn + wn + ni * 8 + (tig << 1);
            if (col0 < N) {
                const float2 raw = *reinterpret_cast<const float2*>(scale_w + sw_off + col0);
                sw_v[ni] = make_float2(kgrp_finite_scale(raw.x), kgrp_finite_scale(raw.y));
            } else {
                sw_v[ni] = make_float2(0.0f, 0.0f);
            }
        }

        kgrp_mma_tile64(sA, sW, 1, wm, wn, ldm_r, ldm_h, grp_acc);

        // Register-only scale fold (immune to scale-product underflow); hides warp skew before barrier.
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            total_acc[ni][0] = fmaf(grp_acc[ni][0] * sx0, sw_v[ni].x, total_acc[ni][0]);
            total_acc[ni][1] = fmaf(grp_acc[ni][1] * sx0, sw_v[ni].y, total_acc[ni][1]);
            total_acc[ni][2] = fmaf(grp_acc[ni][2] * sx1, sw_v[ni].x, total_acc[ni][2]);
            total_acc[ni][3] = fmaf(grp_acc[ni][3] * sx1, sw_v[ni].y, total_acc[ni][3]);
        }
        if (g + 1 < n_grp) __syncthreads();
    }

    // Vectorized float2 (`STG.E.64`) FP32 epilogue with exact odd-M/N bounds masking
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col0 = bn + wn + ni * 8 + (tig << 1);
        if (col0 < N) {
            if (r0 < M) {
                *reinterpret_cast<float2*>(Y_f32 + static_cast<size_t>(r0) * N + col0) =
                    make_float2(total_acc[ni][0], total_acc[ni][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<float2*>(Y_f32 + static_cast<size_t>(r1) * N + col0) =
                    make_float2(total_acc[ni][2], total_acc[ni][3]);
            }
        }
    }
#else
    (void) A_e4m3; (void) scale_x; (void) W_e4m3; (void) scale_w; (void) Y_f32;
    (void) M; (void) N; (void) K_pad;
#endif
}

// =================================================================================================
// Kernel 2B: Upgraded 128x128x64 16-Warp (512T, 32 KiB SMEM, 0 B ptxas reg-spills) Ada sm_89 QMMA GEMM
// Doubles L2/DRAM reuse (64 vs 32 FLOPs/B) for large ViT linear layers (M >= 128 && N >= 128).
// Each of 512 threads issues 1 cp.async.16 for sA and 1 for sW (0 staging loop, 0 .L2::cache_hint).
// =================================================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
__device__ __forceinline__ void kgrp_stage_tile128(uint8_t (&sA)[2][128][64],
                                                   uint8_t (&sW)[2][128][64],
                                                   int st, int k0,
                                                   const uint8_t* A_e4m3, const uint8_t* W_e4m3,
                                                   int M, int N, int K_pad,
                                                   int bm, int bn, int ld_r, int ld_c, int sw_c,
                                                   bool full_mn) {
    const int gk = k0 + (ld_c << 4);
    if (full_mn) {
        kgrp_cp_async_16_full(&sA[st][ld_r][sw_c << 4],
                              A_e4m3 + static_cast<size_t>(bm + ld_r) * K_pad + gk);
        kgrp_cp_async_16_full(&sW[st][ld_r][sw_c << 4],
                              W_e4m3 + static_cast<size_t>(bn + ld_r) * K_pad + gk);
    } else {
        const int gm = bm + ld_r;
        const int gn = bn + ld_r;
        kgrp_cp_async_16_pred(&sA[st][ld_r][sw_c << 4],
                              A_e4m3 + static_cast<size_t>(min(gm, M - 1)) * K_pad + gk,
                              (gm < M) ? 16 : 0);
        kgrp_cp_async_16_pred(&sW[st][ld_r][sw_c << 4],
                              W_e4m3 + static_cast<size_t>(min(gn, N - 1)) * K_pad + gk,
                              (gn < N) ? 16 : 0);
    }
    kgrp_cp_commit();
}

__device__ __forceinline__ void kgrp_mma_tile128(const uint8_t (&sA)[2][128][64],
                                                 const uint8_t (&sW)[2][128][64],
                                                 int st, int wm, int wn, int ldm_r, int ldm_h,
                                                 float (&grp_acc)[2][4][4]) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int c_chunk = (ks << 1) | ldm_h;
        uint32_t b0[4], b1[4];
        const int rW0 = wn + ldm_r;
        const int rW1 = wn + 16 + ldm_r;
        kgrp_ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &sW[st][rW0][(c_chunk ^ ((rW0 >> 1) & 3)) << 4]);
        kgrp_ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &sW[st][rW1][(c_chunk ^ ((rW1 >> 1) & 3)) << 4]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            uint32_t a[4];
            const int rA = wm + mi * 16 + ldm_r;
            kgrp_ldmatrix_x4(a[0], a[1], a[2], a[3], &sA[st][rA][(c_chunk ^ ((rA >> 1) & 3)) << 4]);
            kgrp_qmma_m16n8k32_e4m3(grp_acc[mi][0][0], grp_acc[mi][0][1], grp_acc[mi][0][2], grp_acc[mi][0][3], a[0], a[1], a[2], a[3], b0[0], b0[2]);
            kgrp_qmma_m16n8k32_e4m3(grp_acc[mi][1][0], grp_acc[mi][1][1], grp_acc[mi][1][2], grp_acc[mi][1][3], a[0], a[1], a[2], a[3], b0[1], b0[3]);
            kgrp_qmma_m16n8k32_e4m3(grp_acc[mi][2][0], grp_acc[mi][2][1], grp_acc[mi][2][2], grp_acc[mi][2][3], a[0], a[1], a[2], a[3], b1[0], b1[2]);
            kgrp_qmma_m16n8k32_e4m3(grp_acc[mi][3][0], grp_acc[mi][3][1], grp_acc[mi][3][2], grp_acc[mi][3][3], a[0], a[1], a[2], a[3], b1[1], b1[3]);
        }
    }
}
#endif

__global__ void __launch_bounds__(512, 1)
k_vit_fp8_qmma_kgrp128_128x128_kernel(const uint8_t* __restrict__ A_e4m3,
                                      const float* __restrict__ scale_x,
                                      const uint8_t* __restrict__ W_e4m3,
                                      const float* __restrict__ scale_w,
                                      float* __restrict__ Y_f32,
                                      int M, int N, int K_pad) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __shared__ __align__(16) uint8_t sA[2][128][64];
    __shared__ __align__(16) uint8_t sW[2][128][64];

    const int bm   = static_cast<int>(blockIdx.y) * 128;
    const int bn   = static_cast<int>(blockIdx.x) * 128;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;          // 0..15
    const int lane = tid & 31;
    const int wm   = (warp >> 2) * 32;  // 0, 32, 64, 96
    const int wn   = (warp & 3) * 32;   // 0, 32, 64, 96

    const int ld_r = tid >> 2;          // 0..127
    const int ld_c = tid & 3;           // 0..3
    const int sw_c = ld_c ^ ((ld_r >> 1) & 3);
    const bool full_mn = (bm + 128 <= M) && (bn + 128 <= N);
    const int n_grp = K_pad >> 7;
    if (n_grp <= 0) return;

    float total_acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) total_acc[mi][ni][e] = 0.0f;

    const int ldm_r = lane & 15;
    const int ldm_h = lane >> 4;
    const int gid   = lane >> 2;
    const int tig   = lane & 3;

    kgrp_stage_tile128(sA, sW, 0, 0, A_e4m3, W_e4m3, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);

    for (int g = 0; g < n_grp; ++g) {
        float grp_acc[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int e = 0; e < 4; ++e) grp_acc[mi][ni][e] = 0.0f;

        kgrp_stage_tile128(sA, sW, 1, (g << 7) + 64, A_e4m3, W_e4m3, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
        kgrp_cp_wait<1>();
        __syncthreads();
        kgrp_mma_tile128(sA, sW, 0, wm, wn, ldm_r, ldm_h, grp_acc);
        __syncthreads();

        if (g + 1 < n_grp) {
            kgrp_stage_tile128(sA, sW, 0, (g + 1) << 7, A_e4m3, W_e4m3, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
            kgrp_cp_wait<1>();
        } else {
            kgrp_cp_wait<0>();
        }
        __syncthreads();

        const size_t sx_off = static_cast<size_t>(g) * static_cast<size_t>(M);
        const size_t sw_off = static_cast<size_t>(g) * static_cast<size_t>(N);
        float2 sw_v[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = bn + wn + ni * 8 + (tig << 1);
            if (col0 < N) {
                const float2 raw = *reinterpret_cast<const float2*>(scale_w + sw_off + col0);
                sw_v[ni] = make_float2(kgrp_finite_scale(raw.x), kgrp_finite_scale(raw.y));
            } else {
                sw_v[ni] = make_float2(0.0f, 0.0f);
            }
        }

        kgrp_mma_tile128(sA, sW, 1, wm, wn, ldm_r, ldm_h, grp_acc);

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = bm + wm + mi * 16 + gid;
            const int r1 = r0 + 8;
            const float sx0 = (r0 < M) ? kgrp_finite_scale(scale_x[sx_off + r0]) : 0.0f;
            const float sx1 = (r1 < M) ? kgrp_finite_scale(scale_x[sx_off + r1]) : 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                total_acc[mi][ni][0] = fmaf(grp_acc[mi][ni][0] * sx0, sw_v[ni].x, total_acc[mi][ni][0]);
                total_acc[mi][ni][1] = fmaf(grp_acc[mi][ni][1] * sx0, sw_v[ni].y, total_acc[mi][ni][1]);
                total_acc[mi][ni][2] = fmaf(grp_acc[mi][ni][2] * sx1, sw_v[ni].x, total_acc[mi][ni][2]);
                total_acc[mi][ni][3] = fmaf(grp_acc[mi][ni][3] * sx1, sw_v[ni].y, total_acc[mi][ni][3]);
            }
        }
        if (g + 1 < n_grp) __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = bm + wm + mi * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = bn + wn + ni * 8 + (tig << 1);
            if (col0 < N) {
                if (r0 < M) {
                    *reinterpret_cast<float2*>(Y_f32 + static_cast<size_t>(r0) * N + col0) =
                        make_float2(total_acc[mi][ni][0], total_acc[mi][ni][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<float2*>(Y_f32 + static_cast<size_t>(r1) * N + col0) =
                        make_float2(total_acc[mi][ni][2], total_acc[mi][ni][3]);
                }
            }
        }
    }
#else
    (void) A_e4m3; (void) scale_x; (void) W_e4m3; (void) scale_w; (void) Y_f32;
    (void) M; (void) N; (void) K_pad;
#endif
}

// =================================================================================================
// Kernel 2C: Ada sm_89 128x128x64 3-Stage cp.async.cg + Linear CTA Order (default; set
// `STRATA_VIT_FP8_KGRP128_LINEAR_CTA=0` for kGroupM=8 L2 Swizzle)
// (`STRATA_VIT_FP8_KGRP128_3STAGE=1`, default=0).
//   - 3 stages x (128x64 A + 128x64 W) = 49,152 B SMEM, __launch_bounds__(512, 1) (1 CTA/SM by
//     register budget ~118 regs x 512 = 61,440 <= 65,536; default SMEM carveout retains 80 KiB L1
//     vs 28 KiB with MaxShared, 0 B ptxas reg-spills, overlapping 2 BK=64 tiles).
//   - True rotating 1-BK=64-tile/step 3-stage ring (st0, st1, st2) using cp_wait<1>(): 2 barriers
//     per K_GRP=128 (vs 4 in 2-stage baseline), unconditional cp.async.commit_group every step
//     (including empty tail groups) so cp_wait<1>() drains the final 2 stages with 0 SMEM hazards.
//   - Full B-reuse kgrp_mma_tile128_3stage (16 ldmatrix.x4/grp, reusing b0[4]/b1[4] across mi=0,1),
//     full_mn unpredicated cp.async.cg fast path, hoisted scale_x/scale_w ahead of Half-1 QMMAs,
//     and strict 0-ULP QMMA accumulation order.
//   - Direct register -> float2 (STG.E.64) epilogue on <F32, false> (0 STS / 0 LDS / 0 epilogue
//     barriers); 2-pass 64x136x4 B = 34,816 B SMEM-reused coalesced STG.128 epilogue on fused
//     <F32,true>/<F16,true>/<BF16,true> outputs.
// =================================================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
__device__ __forceinline__ void kgrp_stage_tile128_3stage(
    uint8_t (&sA)[3][128][64], uint8_t (&sW)[3][128][64],
    int st, int k0,
    const uint8_t* A_e4m3, const uint8_t* W_e4m3,
    int M, int N, int K_pad,
    int bm, int bn, int ld_r, int ld_c, int sw_c,
    bool full_mn) {
    const int gk = k0 + (ld_c << 4);
    if (full_mn) {
        kgrp_cp_async_16_full(&sA[st][ld_r][sw_c << 4],
                              A_e4m3 + static_cast<size_t>(bm + ld_r) * static_cast<size_t>(K_pad) + gk);
        kgrp_cp_async_16_full(&sW[st][ld_r][sw_c << 4],
                              W_e4m3 + static_cast<size_t>(bn + ld_r) * static_cast<size_t>(K_pad) + gk);
    } else {
        const int gm = bm + ld_r;
        const int gn = bn + ld_r;
        kgrp_cp_async_16_pred(&sA[st][ld_r][sw_c << 4],
                              A_e4m3 + static_cast<size_t>(min(gm, M - 1)) * static_cast<size_t>(K_pad) + gk,
                              (gm < M) ? 16 : 0);
        kgrp_cp_async_16_pred(&sW[st][ld_r][sw_c << 4],
                              W_e4m3 + static_cast<size_t>(min(gn, N - 1)) * static_cast<size_t>(K_pad) + gk,
                              (gn < N) ? 16 : 0);
    }
}

template <int ImmOff>
__device__ __forceinline__ void kgrp_ldmatrix_x4_imm(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                     uint32_t smem_base) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4 + %5];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_base), "n"(ImmOff));
}

__device__ __forceinline__ void kgrp_mma_tile128_3stage(
    uint32_t sA_st, uint32_t sW_st,
    float (&grp_acc)[2][4][4]) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const uint32_t sA_k = (ks == 0) ? sA_st : (sA_st ^ 32u);
        const uint32_t sW_k = (ks == 0) ? sW_st : (sW_st ^ 32u);
        uint32_t b0[4], b1[4];
        kgrp_ldmatrix_x4_imm<0>(b0[0], b0[1], b0[2], b0[3], sW_k);
        kgrp_ldmatrix_x4_imm<1024>(b1[0], b1[1], b1[2], b1[3], sW_k);

        uint32_t a0[4];
        kgrp_ldmatrix_x4_imm<0>(a0[0], a0[1], a0[2], a0[3], sA_k);
        kgrp_qmma_m16n8k32_e4m3(grp_acc[0][0][0], grp_acc[0][0][1], grp_acc[0][0][2], grp_acc[0][0][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[2]);
        kgrp_qmma_m16n8k32_e4m3(grp_acc[0][1][0], grp_acc[0][1][1], grp_acc[0][1][2], grp_acc[0][1][3], a0[0], a0[1], a0[2], a0[3], b0[1], b0[3]);
        kgrp_qmma_m16n8k32_e4m3(grp_acc[0][2][0], grp_acc[0][2][1], grp_acc[0][2][2], grp_acc[0][2][3], a0[0], a0[1], a0[2], a0[3], b1[0], b1[2]);
        kgrp_qmma_m16n8k32_e4m3(grp_acc[0][3][0], grp_acc[0][3][1], grp_acc[0][3][2], grp_acc[0][3][3], a0[0], a0[1], a0[2], a0[3], b1[1], b1[3]);

        uint32_t a1[4];
        kgrp_ldmatrix_x4_imm<1024>(a1[0], a1[1], a1[2], a1[3], sA_k);
        kgrp_qmma_m16n8k32_e4m3(grp_acc[1][0][0], grp_acc[1][0][1], grp_acc[1][0][2], grp_acc[1][0][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[2]);
        kgrp_qmma_m16n8k32_e4m3(grp_acc[1][1][0], grp_acc[1][1][1], grp_acc[1][1][2], grp_acc[1][1][3], a1[0], a1[1], a1[2], a1[3], b0[1], b0[3]);
        kgrp_qmma_m16n8k32_e4m3(grp_acc[1][2][0], grp_acc[1][2][1], grp_acc[1][2][2], grp_acc[1][2][3], a1[0], a1[1], a1[2], a1[3], b1[0], b1[2]);
        kgrp_qmma_m16n8k32_e4m3(grp_acc[1][3][0], grp_acc[1][3][1], grp_acc[1][3][2], grp_acc[1][3][3], a1[0], a1[1], a1[2], a1[3], b1[1], b1[3]);
    }
}

__device__ __forceinline__ uint32_t kgrp_swizzle_pack_tile_mn() {
    constexpr int kGroupM = 8;
    const int gm = static_cast<int>(gridDim.y);
    const int gn = static_cast<int>(gridDim.x);
    const int lin = static_cast<int>(blockIdx.y) * gn + static_cast<int>(blockIdx.x);
    const int g_tiles = kGroupM * gn;
    const int group_id = lin / g_tiles;
    const int first_m = group_id * kGroupM;
    const int group_m_size = min(gm - first_m, kGroupM);
    const int rem = lin - group_id * g_tiles;
    const int tile_n = rem / group_m_size;
    const int tile_m = first_m + (rem - tile_n * group_m_size);
    return (static_cast<uint32_t>(tile_m) << 16) | static_cast<uint32_t>(tile_n & 0xFFFF);
}

__device__ __forceinline__ uint32_t kgrp_cvt_2f32_to_f16x2_rn(float a, float b) {
    uint32_t out = 0u;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint32_t kgrp_cvt_2f32_to_bf16x2_rn(float a, float b) {
    uint32_t out = 0u;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}
#endif

template <int OutDtype, bool HasBias>
__global__ void __launch_bounds__(512, 1)
vit_gemm_fp8_e4m3_kgrp128_128x128_3stage_cpasync_sm89_kernel(
    const uint8_t* __restrict__ A_e4m3,
    const float* __restrict__ scale_x,
    const uint8_t* __restrict__ W_e4m3,
    const float* __restrict__ scale_w,
    const float* __restrict__ bias,
    void* __restrict__ Y_out,
    int M, int N, int K_pad,
    bool linear_cta) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    union alignas(64) SmemUnion {
        struct {
            uint8_t sA[3][128][64];
            uint8_t sW[3][128][64];
        } mainloop;
        float sEpi[64][136];
    };
    static_assert(sizeof(SmemUnion) == 49152u, "3-stage SMEM union must be exactly 49,152 B");
    static_assert(alignof(SmemUnion) >= 64u, "SmemUnion must be 64B-aligned for bit-5 XOR swizzle");
    static_assert(sizeof(SmemUnion::sEpi) == 34816u && sizeof(SmemUnion::sEpi) <= sizeof(SmemUnion),
                  "2-pass epilogue tile must be 64x136x4 B = 34,816 B <= 49,152 B");
    __shared__ SmemUnion smem;

    const int n_grp = K_pad >> 7;
    if (n_grp <= 0) return;
    const int n_tiles = n_grp << 1;

    // Default linear CTA order (STRATA_VIT_FP8_KGRP128_LINEAR_CTA=1); set =0 for kGroupM=8 L2 CTA swizzle.
    int bm, bn;
    if (linear_cta) {
        bm = static_cast<int>(blockIdx.y) * 128;
        bn = static_cast<int>(blockIdx.x) * 128;
    } else {
        const uint32_t tile_mn = kgrp_swizzle_pack_tile_mn();
        bm = static_cast<int>(tile_mn >> 16) * 128;
        bn = static_cast<int>(tile_mn & 0xFFFFu) * 128;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;          // 0..15
    const int lane = tid & 31;
    const int wm   = (warp >> 2) * 32;  // 0, 32, 64, 96
    const int wn   = (warp & 3) * 32;   // 0, 32, 64, 96

    const int ld_r = tid >> 2;          // 0..127
    const int ld_c = tid & 3;           // 0..3
    const int sw_c = ld_c ^ ((ld_r >> 1) & 3);
    const bool full_mn = (bm + 128 <= M) && (bn + 128 <= N);

    // Precompute ldmatrix.x4 SMEM base addresses (swizzle is invariant to +16 rows and +stage).
    const int ldm_r = lane & 15;
    const int ldm_h = lane >> 4;
    const uint32_t sA_ld_base = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.mainloop.sA[0][wm + ldm_r][(ldm_h ^ ((ldm_r >> 1) & 3)) << 4]));
    const uint32_t sW_ld_base = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.mainloop.sW[0][wn + ldm_r][(ldm_h ^ ((ldm_r >> 1) & 3)) << 4]));

    const int gid   = lane >> 2;
    const int tig   = lane & 3;
    const int r0_m0 = bm + wm + gid;
    const int r1_m0 = r0_m0 + 8;
    const int r0_m1 = r0_m0 + 16;
    const int r1_m1 = r0_m1 + 8;

    float total_acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) total_acc[mi][ni][e] = 0.0f;

    // Prologue: prefetch tile 0 -> stage 0 and tile 1 -> stage 1; drain stage 0 (wait_group<1>).
    kgrp_stage_tile128_3stage(smem.mainloop.sA, smem.mainloop.sW, 0, 0,
                              A_e4m3, W_e4m3, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
    kgrp_cp_commit();
    kgrp_stage_tile128_3stage(smem.mainloop.sA, smem.mainloop.sW, 1, 64,
                              A_e4m3, W_e4m3, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
    kgrp_cp_commit();
    kgrp_cp_wait<1>();
    __syncthreads();

    int st0 = 0;
    int st1 = 1;
    int st2 = 2;

    // Rotating 1-BK=64-tile/step 3-stage mainloop (2 barriers per K_GRP=128, 0 RAW/WAR/WAW hazards).
#pragma unroll 1
    for (int g = 0; g < n_grp; ++g) {
        const int t0 = g << 1;

        // Even tile t = t0 (Half 0 of group g): prefetch t0+2 into free stage st2.
        if (t0 + 2 < n_tiles) {
            kgrp_stage_tile128_3stage(smem.mainloop.sA, smem.mainloop.sW, st2, (t0 + 2) << 6,
                                      A_e4m3, W_e4m3, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
        }
        // Unconditional commit_group (incl. empty tail group) so cp_wait<1>() drains tile t0+1.
        kgrp_cp_commit();

        float grp_acc[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int e = 0; e < 4; ++e) grp_acc[mi][ni][e] = 0.0f;

        kgrp_mma_tile128_3stage(sA_ld_base + (static_cast<uint32_t>(st0) << 13),
                                sW_ld_base + (static_cast<uint32_t>(st0) << 13),
                                grp_acc);

        kgrp_cp_wait<1>();
        __syncthreads();  // Barrier 1/2: st0 reads done, st1 (Half 1 of group g) ready.
        {
            const int next_st0 = st1;
            st1 = st2;
            st2 = st0;
            st0 = next_st0;
        }

        // Odd tile t = t0 + 1 (Half 1 of group g): prefetch t0+3 into free stage st2.
        if (t0 + 3 < n_tiles) {
            kgrp_stage_tile128_3stage(smem.mainloop.sA, smem.mainloop.sW, st2, (t0 + 3) << 6,
                                      A_e4m3, W_e4m3, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
        }
        // Unconditional commit_group (incl. empty tail group) so cp_wait<1>() drains tile t0+2.
        kgrp_cp_commit();

        // Hoist coalesced group-major scale_x and scale_w loads ahead of Half-1 QMMAs.
        const size_t sx_off = static_cast<size_t>(g) * static_cast<size_t>(M);
        const size_t sw_off = static_cast<size_t>(g) * static_cast<size_t>(N);
        const float sx0_m0 = (r0_m0 < M) ? kgrp_finite_scale(scale_x[sx_off + r0_m0]) : 0.0f;
        const float sx1_m0 = (r1_m0 < M) ? kgrp_finite_scale(scale_x[sx_off + r1_m0]) : 0.0f;
        const float sx0_m1 = (r0_m1 < M) ? kgrp_finite_scale(scale_x[sx_off + r0_m1]) : 0.0f;
        const float sx1_m1 = (r1_m1 < M) ? kgrp_finite_scale(scale_x[sx_off + r1_m1]) : 0.0f;
        float2 sw_v[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = bn + wn + ni * 8 + (tig << 1);
            if (col0 < N) {
                const float2 raw = *reinterpret_cast<const float2*>(scale_w + sw_off + col0);
                sw_v[ni] = make_float2(kgrp_finite_scale(raw.x), kgrp_finite_scale(raw.y));
            } else {
                sw_v[ni] = make_float2(0.0f, 0.0f);
            }
        }

        kgrp_mma_tile128_3stage(sA_ld_base + (static_cast<uint32_t>(st0) << 13),
                                sW_ld_base + (static_cast<uint32_t>(st0) << 13),
                                grp_acc);

        // Register-only scale fold (strict 0-ULP order matching baseline 128x128).
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            total_acc[0][ni][0] = fmaf(grp_acc[0][ni][0] * sx0_m0, sw_v[ni].x, total_acc[0][ni][0]);
            total_acc[0][ni][1] = fmaf(grp_acc[0][ni][1] * sx0_m0, sw_v[ni].y, total_acc[0][ni][1]);
            total_acc[0][ni][2] = fmaf(grp_acc[0][ni][2] * sx1_m0, sw_v[ni].x, total_acc[0][ni][2]);
            total_acc[0][ni][3] = fmaf(grp_acc[0][ni][3] * sx1_m0, sw_v[ni].y, total_acc[0][ni][3]);
            total_acc[1][ni][0] = fmaf(grp_acc[1][ni][0] * sx0_m1, sw_v[ni].x, total_acc[1][ni][0]);
            total_acc[1][ni][1] = fmaf(grp_acc[1][ni][1] * sx0_m1, sw_v[ni].y, total_acc[1][ni][1]);
            total_acc[1][ni][2] = fmaf(grp_acc[1][ni][2] * sx1_m1, sw_v[ni].x, total_acc[1][ni][2]);
            total_acc[1][ni][3] = fmaf(grp_acc[1][ni][3] * sx1_m1, sw_v[ni].y, total_acc[1][ni][3]);
        }

        kgrp_cp_wait<1>();
        __syncthreads();  // Barrier 2/2: st0 reads done, st1 (Half 0 of group g+1) ready.
        {
            const int next_st0 = st1;
            st1 = st2;
            st2 = st0;
            st0 = next_st0;
        }
    }

    // Drain final empty commit group before exiting or reusing mainloop SMEM.
    kgrp_cp_wait<0>();

    if constexpr (OutDtype == kVitFp8SrcF32 && !HasBias) {
        // Direct register -> float2 (`STG.E.64`) epilogue matching baseline 128x128 (0 STS/LDS/BAR).
        float* Y_f32 = static_cast<float*>(Y_out);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = bm + wm + mi * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col0 = bn + wn + ni * 8 + (tig << 1);
                if (col0 < N) {
                    if (r0 < M) {
                        *reinterpret_cast<float2*>(Y_f32 + static_cast<size_t>(r0) * static_cast<size_t>(N) + col0) =
                            make_float2(total_acc[mi][ni][0], total_acc[mi][ni][1]);
                    }
                    if (r1 < M) {
                        *reinterpret_cast<float2*>(Y_f32 + static_cast<size_t>(r1) * static_cast<size_t>(N) + col0) =
                            make_float2(total_acc[mi][ni][2], total_acc[mi][ni][3]);
                    }
                }
            }
        }
    } else {
        // Fence all mainloop SMEM reads before two-pass 64x136x4 B = 34,816 B epilogue reuse.
        // Host entry guarantees (N % 16) == 0, 16B alignment on F32 Y_out / bias, and 8B alignment on F16/BF16 Y_out.
        __syncthreads();
        const int warp_m  = warp >> 2;
        const int epi_col = lane << 2;  // 0, 4, ..., 124
        const int gc      = bn + epi_col;

        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) __syncthreads();
            if ((pass == 0) ? (warp_m < 2) : (warp_m >= 2)) {
                const int local_wm = (warp_m & 1) * 32;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int sr0 = local_wm + mi * 16 + gid;
                    const int sr1 = sr0 + 8;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int sc0 = wn + ni * 8 + (tig << 1);
                        *reinterpret_cast<float2*>(&smem.sEpi[sr0][sc0]) =
                            make_float2(total_acc[mi][ni][0], total_acc[mi][ni][1]);
                        *reinterpret_cast<float2*>(&smem.sEpi[sr1][sc0]) =
                            make_float2(total_acc[mi][ni][2], total_acc[mi][ni][3]);
                    }
                }
            }
            __syncthreads();

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (HasBias) {
                if (bias != nullptr && gc + 4 <= N) {
                    bv = *reinterpret_cast<const float4*>(bias + gc);
                }
            }

#pragma unroll 1
            for (int r_step = 0; r_step < 4; ++r_step) {
                const int sr = warp + r_step * 16;
                const int gr = bm + pass * 64 + sr;
                if (gr < M && gc + 4 <= N) {
                    float4 v = *reinterpret_cast<const float4*>(&smem.sEpi[sr][epi_col]);
                    if constexpr (HasBias) {
                        v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
                    }
                    const size_t y_elem = static_cast<size_t>(gr) * static_cast<size_t>(N) + static_cast<size_t>(gc);
                    if constexpr (OutDtype == kVitFp8SrcF32) {
                        *reinterpret_cast<float4*>(static_cast<float*>(Y_out) + y_elem) = v;
                    } else if constexpr (OutDtype == kVitFp8SrcF16) {
                        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(Y_out) + y_elem) =
                            make_uint2(kgrp_cvt_2f32_to_f16x2_rn(v.x, v.y), kgrp_cvt_2f32_to_f16x2_rn(v.z, v.w));
                    } else {
                        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(Y_out) + y_elem) =
                            make_uint2(kgrp_cvt_2f32_to_bf16x2_rn(v.x, v.y), kgrp_cvt_2f32_to_bf16x2_rn(v.z, v.w));
                    }
                }
            }
        }
    }
#else
    (void) A_e4m3; (void) scale_x; (void) W_e4m3; (void) scale_w; (void) bias; (void) Y_out;
    (void) M; (void) N; (void) K_pad; (void) linear_cta;
#endif
}

// =================================================================================================
// Per-Device Non-Owning Weight Registry & Capture-Safe Activation Scratch
// =================================================================================================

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

struct Kgrp128WeightEntry {
    const void* key_ptr = nullptr;     // Non-owning key (VitGpuImpl's DevW::p) — NEVER freed here.
    int         rows    = 0;
    int         cols    = 0;
    int         k_pad   = 0;
    int         n_grp   = 0;
    uint8_t*    d_w_fp8 = nullptr;     // [rows, k_pad]
    float*      d_w_sc  = nullptr;     // [n_grp, rows] (group-major)
};

struct Kgrp128DevState {
    int          cc                  = 0;
    uint8_t*     d_act_e4m3          = nullptr;
    size_t       act_e4m3_cap        = 0;
    float*       d_act_scale         = nullptr;
    size_t       act_scale_cap       = 0;
    uint64_t     scratch_epoch       = 0;
    bool         has_last_stream     = false;
    cudaStream_t last_stream         = nullptr;
    cudaEvent_t  scratch_done_ev     = nullptr;
    std::vector<Kgrp128WeightEntry> weights;
    VitFp8Kgrp128Stats stats{};
};

struct Kgrp128Global {
    std::mutex mu;
    Kgrp128DevState dev[kMaxDevs]{};
};

Kgrp128Global& kgrp128_global() noexcept {
    static Kgrp128Global g;
    return g;
}

int kgrp128_query_cc_locked(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return 0;
    auto& ds = kgrp128_global().dev[dev];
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

// Order cross-stream reuse of per-device activation scratch cleanly without stalling the common
// single-stream / CUDA-Graph capture path.
bool kgrp128_fence_stream_locked(Kgrp128DevState& ds, cudaStream_t st, bool capturing) noexcept {
    if (!ds.has_last_stream || ds.last_stream == st) return true;
    if (capturing) return false;
    if (ds.scratch_done_ev != nullptr) {
        if (cudaStreamWaitEvent(st, ds.scratch_done_ev, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void kgrp128_record_stream_locked(Kgrp128DevState& ds, cudaStream_t st, bool capturing) noexcept {
    ds.has_last_stream = true;
    ds.last_stream = st;
    if (capturing) return;
    if (ds.scratch_done_ev == nullptr) {
        if (cudaEventCreateWithFlags(&ds.scratch_done_ev, cudaEventDisableTiming) != cudaSuccess) {
            ds.scratch_done_ev = nullptr;
            (void) cudaGetLastError();
            return;
        }
    }
    if (cudaEventRecord(ds.scratch_done_ev, st) != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

bool kgrp128_ensure_scratch_locked(Kgrp128DevState& ds, size_t act_bytes, size_t scale_elems,
                                   bool capturing, cudaStream_t st) noexcept {
    const bool need_act = (ds.d_act_e4m3 == nullptr || ds.act_e4m3_cap < act_bytes);
    const bool need_sc  = (ds.d_act_scale == nullptr || ds.act_scale_cap < scale_elems);
    if (!need_act && !need_sc) {
        return kgrp128_fence_stream_locked(ds, st, capturing);
    }
    if (capturing) return false;
    // Drain any in-flight work using the old scratch buffers BEFORE calling cudaFree on resize.
    const bool freeing_old = (need_act && ds.d_act_e4m3 != nullptr) || (need_sc && ds.d_act_scale != nullptr);
    if (freeing_old) {
        const cudaError_t se = (ds.has_last_stream && ds.last_stream != st)
            ? cudaDeviceSynchronize()
            : cudaStreamSynchronize(st);
        if (se != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    } else if (!kgrp128_fence_stream_locked(ds, st, /*capturing=*/false)) {
        return false;
    }
    if (need_act) {
        const size_t cap = std::max(act_bytes, kInitActFp8Bytes);
        uint8_t* nb = nullptr;
        if (cudaMalloc(&nb, cap) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (ds.d_act_e4m3 != nullptr) (void) cudaFree(ds.d_act_e4m3);
        ds.d_act_e4m3 = nb;
        ds.act_e4m3_cap = cap;
        ++ds.scratch_epoch;
    }
    if (need_sc) {
        const size_t cap = std::max(scale_elems, kInitActScaleElems);
        float* ns = nullptr;
        if (cudaMalloc(&ns, cap * sizeof(float)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (ds.d_act_scale != nullptr) (void) cudaFree(ds.d_act_scale);
        ds.d_act_scale = ns;
        ds.act_scale_cap = cap;
        ++ds.scratch_epoch;
    }
    return true;
}

bool kgrp128_quantize_weight_locked(Kgrp128WeightEntry& e, const void* d_src_16, int src_dtype,
                                    cudaStream_t st) noexcept {
    const size_t w_bytes = static_cast<size_t>(e.rows) * static_cast<size_t>(e.k_pad);
    const size_t sc_elems = static_cast<size_t>(e.n_grp) * static_cast<size_t>(e.rows);
    uint8_t* wbuf = nullptr;
    float* scbuf = nullptr;
    if (cudaMalloc(&wbuf, w_bytes) != cudaSuccess ||
        cudaMalloc(&scbuf, sc_elems * sizeof(float)) != cudaSuccess) {
        if (wbuf)  (void) cudaFree(wbuf);
        if (scbuf) (void) cudaFree(scbuf);
        (void) cudaGetLastError();
        return false;
    }
    const dim3 qgrid(static_cast<unsigned>(e.n_grp), static_cast<unsigned>((e.rows + 7) / 8));
    k_vit_fp8_quant_kgrp128_kernel<<<qgrid, 256, 0, st>>>(
        static_cast<const uint16_t*>(d_src_16), e.rows, e.cols, e.k_pad, src_dtype, wbuf, scbuf);
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaFree(wbuf);
        (void) cudaFree(scbuf);
        return false;
    }
    if (st == nullptr) (void) cudaStreamSynchronize(nullptr);
    e.d_w_fp8 = wbuf;
    e.d_w_sc  = scbuf;
    return true;
}

bool kgrp128_3stage_env_on() noexcept {
    const char* v = std::getenv("STRATA_VIT_FP8_KGRP128_3STAGE");
    if (v == nullptr || v[0] == '\0') return false;
    return (v[0] == '1' && v[1] == '\0') ||
           std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
           std::strcmp(v, "yes") == 0 || std::strcmp(v, "on") == 0;
}

bool kgrp128_3stage_linear_cta_env_on() noexcept {
    static std::atomic<int> cached{-1};
    int val = cached.load(std::memory_order_relaxed);
    if (val < 0) {
        const char* v = std::getenv("STRATA_VIT_FP8_KGRP128_LINEAR_CTA");
        bool on = true;  // default=1 (linear CTA order); set =0/false/no/off for kGroupM=8 swizzle
        if (v != nullptr && v[0] != '\0') {
            if ((v[0] == '0' && v[1] == '\0') ||
                std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
                std::strcmp(v, "no") == 0 || std::strcmp(v, "off") == 0) {
                on = false;
            }
        }
        val = on ? 1 : 0;
        cached.store(val, std::memory_order_relaxed);
    }
    return val != 0;
}

bool kgrp128_launch_gemm_locked(Kgrp128DevState& ds, const Kgrp128WeightEntry* we,
                                int M, int N, float* d_y_f32,
                                cudaStream_t st) noexcept {
    if (M >= 128 && N >= 128) {
        const unsigned gx = static_cast<unsigned>((N + 127) / 128);
        const unsigned gy = static_cast<unsigned>((M + 127) / 128);
        const dim3 ggrid(gx, gy);
        const size_t grid_128 = static_cast<size_t>(gx) * static_cast<size_t>(gy);
        if (kgrp128_3stage_env_on() && grid_128 >= 128u) {
            // 1 CTA/SM by register budget (~118 regs x 512); default carveout retains 80 KiB L1 vs 28 KiB MaxShared.
            vit_gemm_fp8_e4m3_kgrp128_128x128_3stage_cpasync_sm89_kernel<kVitFp8SrcF32, false>
                <<<ggrid, 512, 0, st>>>(
                    ds.d_act_e4m3, ds.d_act_scale, we->d_w_fp8, we->d_w_sc,
                    nullptr, static_cast<void*>(d_y_f32), M, N, we->k_pad,
                    kgrp128_3stage_linear_cta_env_on());
            return true;
        }
        k_vit_fp8_qmma_kgrp128_128x128_kernel<<<ggrid, 512, 0, st>>>(
            ds.d_act_e4m3, ds.d_act_scale, we->d_w_fp8, we->d_w_sc, d_y_f32, M, N, we->k_pad);
        return false;
    }
    const dim3 ggrid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
    k_vit_fp8_qmma_kgrp128_kernel<<<ggrid, 256, 0, st>>>(
        ds.d_act_e4m3, ds.d_act_scale, we->d_w_fp8, we->d_w_sc, d_y_f32, M, N, we->k_pad);
    return false;
}

// Auto-bind Mode 3 ops into the vision FP8 dispatcher at process load (zero CUDA calls here).
struct Kgrp128AutoBind {
    Kgrp128AutoBind() noexcept {
        VitFp8Kgrp128Ops ops{};
        ops.register_weight = &vit_fp8_kgrp128_register_weight;
        ops.gemm            = &vit_fp8_kgrp128_gemm;
        ops.release_device  = &vit_fp8_kgrp128_release_device;
        vit_fp8_kgrp128_bind_ops(ops);
    }
};
Kgrp128AutoBind g_kgrp128_auto_bind;

}  // namespace

bool vit_fp8_kgrp128_active(int device) noexcept {
    if (vit_fp8_tc_mode_env() != 3 || device < 0 || device >= kMaxDevs) return false;
    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    return kgrp128_query_cc_locked(device) >= 89;
}

bool vit_fp8_kgrp128_register_weight(int device, const void* key_ptr, const void* d_src_16,
                                     int src_dtype, int rows, int cols, const char* name,
                                     void* stream) noexcept {
    if (device < 0 || device >= kMaxDevs || key_ptr == nullptr || d_src_16 == nullptr) return false;
    if (rows <= 0 || cols <= 0 || (cols % 4) != 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(d_src_16) & 7u) != 0u) return false;
    if (src_dtype != kVitFp8SrcF16 && src_dtype != kVitFp8SrcBF16) return false;
    const int protect_ends = vit_fp8_protect_ends_level_env();
    if (!vit_fp8_weight_eligible(name, rows, cols, protect_ends)) return false;

    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    if (kgrp128_query_cc_locked(device) < 89) return false;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) return false;

    auto& ds = kgrp128_global().dev[device];
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }
    // Pre-warm capture-safe activation scratch once outside graph capture.
    (void) kgrp128_ensure_scratch_locked(ds, kInitActFp8Bytes, kInitActScaleElems, /*capturing=*/false, st);

    const int k_pad = vit_fp8_ceil128(cols);
    const int n_grp = k_pad / kVitFp8KGrpSize;

    for (auto it = ds.weights.begin(); it != ds.weights.end(); ++it) {
        if (it->key_ptr == key_ptr) {
            const cudaError_t se = (ds.has_last_stream && ds.last_stream != st)
                ? cudaDeviceSynchronize()
                : cudaStreamSynchronize(st);
            if (se != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            const size_t old_fp8 = static_cast<size_t>(it->rows) * static_cast<size_t>(it->k_pad);
            const size_t old_sc  = static_cast<size_t>(it->n_grp) * static_cast<size_t>(it->rows) * sizeof(float);
            if (it->d_w_fp8) {
                (void) cudaFree(it->d_w_fp8);
                it->d_w_fp8 = nullptr;
                if (ds.stats.weight_fp8_bytes >= old_fp8) ds.stats.weight_fp8_bytes -= old_fp8;
            }
            if (it->d_w_sc) {
                (void) cudaFree(it->d_w_sc);
                it->d_w_sc = nullptr;
                if (ds.stats.weight_scale_bytes >= old_sc) ds.stats.weight_scale_bytes -= old_sc;
            }
            (void) cudaGetLastError();
            it->rows  = rows;
            it->cols  = cols;
            it->k_pad = k_pad;
            it->n_grp = n_grp;
            if (!kgrp128_quantize_weight_locked(*it, d_src_16, src_dtype, st)) {
                ds.weights.erase(it);
                ds.stats.weight_count = ds.weights.size();
                return false;
            }
            ds.stats.weight_count = ds.weights.size();
            ds.stats.weight_fp8_bytes   += static_cast<size_t>(rows) * static_cast<size_t>(k_pad);
            ds.stats.weight_scale_bytes += static_cast<size_t>(n_grp) * static_cast<size_t>(rows) * sizeof(float);
            kgrp128_log_active_once(device, protect_ends);
            return true;
        }
    }

    Kgrp128WeightEntry ne{};
    ne.key_ptr = key_ptr;
    ne.rows    = rows;
    ne.cols    = cols;
    ne.k_pad   = k_pad;
    ne.n_grp   = n_grp;
    if (!kgrp128_quantize_weight_locked(ne, d_src_16, src_dtype, st)) return false;
    ds.weights.push_back(ne);
    ds.stats.weight_count = ds.weights.size();
    ds.stats.weight_fp8_bytes   += static_cast<size_t>(rows) * static_cast<size_t>(k_pad);
    ds.stats.weight_scale_bytes += static_cast<size_t>(n_grp) * static_cast<size_t>(rows) * sizeof(float);
    kgrp128_log_active_once(device, protect_ends);
    return true;
}

bool vit_fp8_kgrp128_gemm(int device, const void* key_ptr, const void* d_a_16, int a_dtype,
                          int M, int N, int K, float* d_y_f32, std::string& err,
                          void* stream) noexcept {
    if (device < 0 || device >= kMaxDevs || key_ptr == nullptr || d_a_16 == nullptr || d_y_f32 == nullptr ||
        M <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(d_a_16) & 7u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(d_y_f32) & 7u) != 0u) {
        return false;
    }
    if (a_dtype != kVitFp8SrcF16 && a_dtype != kVitFp8SrcBF16) return false;

    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    if (kgrp128_query_cc_locked(device) < 89) return false;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) return false;
    auto& ds = kgrp128_global().dev[device];

    const Kgrp128WeightEntry* we = nullptr;
    for (const auto& e : ds.weights) {
        if (e.key_ptr == key_ptr && e.rows == N && e.cols == K) { we = &e; break; }
    }
    if (we == nullptr || we->d_w_fp8 == nullptr || we->d_w_sc == nullptr) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(st, &cap_st);
    bool capturing = true;
    if (cap_err == cudaSuccess) {
        capturing = (cap_st != cudaStreamCaptureStatusNone);
    } else {
        (void) cudaGetLastError();
    }

    const size_t act_bytes   = static_cast<size_t>(M) * static_cast<size_t>(we->k_pad);
    const size_t scale_elems = static_cast<size_t>(we->n_grp) * static_cast<size_t>(M);
    if (!kgrp128_ensure_scratch_locked(ds, act_bytes, scale_elems, capturing, st)) {
        ++ds.stats.fallbacks;
        return false;
    }

    const dim3 qgrid(static_cast<unsigned>(we->n_grp), static_cast<unsigned>((M + 7) / 8));
    k_vit_fp8_quant_kgrp128_kernel<<<qgrid, 256, 0, st>>>(
        static_cast<const uint16_t*>(d_a_16), M, K, we->k_pad, a_dtype, ds.d_act_e4m3, ds.d_act_scale);

    const bool used_3stage = kgrp128_launch_gemm_locked(ds, we, M, N, d_y_f32, st);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("vit fp8 kgrp128 qmma: ") + cudaGetErrorString(e);
        ++ds.stats.fallbacks;
        return false;
    }
    kgrp128_record_stream_locked(ds, st, capturing);
    if (!capturing) {
        kgrp128_log_active_once(device, vit_fp8_protect_ends_level_env());
        if (used_3stage) {
            kgrp128_log_3stage_once(device, kgrp128_3stage_linear_cta_env_on());
        }
    }
    ++ds.stats.gemm_calls;
    return true;
}

bool vit_fp8_kgrp128_fused_prequant_enabled() noexcept {
    const char* v = std::getenv("STRATA_VIT_FP8_FUSED_PREQUANT");
    if (v == nullptr || v[0] == '\0') return false;
    return (v[0] == '1' && v[1] == '\0') ||
           std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
           std::strcmp(v, "yes") == 0 || std::strcmp(v, "on") == 0;
}

bool vit_fp8_kgrp128_is_registered(int device, const void* key_ptr, int N, int K) noexcept {
    if (device < 0 || device >= kMaxDevs || key_ptr == nullptr ||
        N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    if (kgrp128_query_cc_locked(device) < 89) return false;
    const auto& ds = kgrp128_global().dev[device];
    for (const auto& e : ds.weights) {
        if (e.key_ptr == key_ptr && e.rows == N && e.cols == K) {
            return e.d_w_fp8 != nullptr && e.d_w_sc != nullptr;
        }
    }
    return false;
}

uint64_t vit_fp8_kgrp128_scratch_epoch(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return 0ull;
    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    return kgrp128_global().dev[device].scratch_epoch;
}

bool vit_fp8_kgrp128_acquire_prequant_scratch(int device, const void* key_ptr,
                                              int M, int N, int K, void* stream,
                                              uint8_t** out_act_e4m3,
                                              float** out_act_scale,
                                              int* out_k_pad,
                                              int* out_n_grp) noexcept {
    if (out_act_e4m3 != nullptr)  *out_act_e4m3  = nullptr;
    if (out_act_scale != nullptr) *out_act_scale = nullptr;
    if (out_k_pad != nullptr)     *out_k_pad     = 0;
    if (out_n_grp != nullptr)     *out_n_grp     = 0;
    if (device < 0 || device >= kMaxDevs || key_ptr == nullptr ||
        out_act_e4m3 == nullptr || out_act_scale == nullptr ||
        out_k_pad == nullptr || out_n_grp == nullptr ||
        M <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0) {
        return false;
    }

    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    if (kgrp128_query_cc_locked(device) < 89) return false;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) return false;
    auto& ds = kgrp128_global().dev[device];

    const Kgrp128WeightEntry* we = nullptr;
    for (const auto& e : ds.weights) {
        if (e.key_ptr == key_ptr && e.rows == N && e.cols == K) { we = &e; break; }
    }
    if (we == nullptr || we->d_w_fp8 == nullptr || we->d_w_sc == nullptr) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(st, &cap_st);
    bool capturing = true;
    if (cap_err == cudaSuccess) {
        capturing = (cap_st != cudaStreamCaptureStatusNone);
    } else {
        (void) cudaGetLastError();
    }

    const size_t act_bytes   = static_cast<size_t>(M) * static_cast<size_t>(we->k_pad);
    const size_t scale_elems = static_cast<size_t>(we->n_grp) * static_cast<size_t>(M);
    if (!kgrp128_ensure_scratch_locked(ds, act_bytes, scale_elems, capturing, st)) {
        ++ds.stats.fallbacks;
        return false;
    }
    kgrp128_record_stream_locked(ds, st, capturing);

    *out_act_e4m3  = ds.d_act_e4m3;
    *out_act_scale = ds.d_act_scale;
    *out_k_pad     = we->k_pad;
    *out_n_grp     = we->n_grp;
    return true;
}

bool vit_fp8_kgrp128_gemm_only_prequant(int device, const void* key_ptr, int M, int N, int K,
                                        float* d_y_f32, std::string& err,
                                        void* stream) noexcept {
    if (device < 0 || device >= kMaxDevs || key_ptr == nullptr || d_y_f32 == nullptr ||
        M <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(d_y_f32) & 7u) != 0u) {
        return false;
    }
    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    if (kgrp128_query_cc_locked(device) < 89) return false;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) return false;
    auto& ds = kgrp128_global().dev[device];

    const Kgrp128WeightEntry* we = nullptr;
    for (const auto& e : ds.weights) {
        if (e.key_ptr == key_ptr && e.rows == N && e.cols == K) { we = &e; break; }
    }
    if (we == nullptr || we->d_w_fp8 == nullptr || we->d_w_sc == nullptr) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(st, &cap_st);
    bool capturing = true;
    if (cap_err == cudaSuccess) {
        capturing = (cap_st != cudaStreamCaptureStatusNone);
    } else {
        (void) cudaGetLastError();
    }

    const size_t act_bytes   = static_cast<size_t>(M) * static_cast<size_t>(we->k_pad);
    const size_t scale_elems = static_cast<size_t>(we->n_grp) * static_cast<size_t>(M);
    // Guard prequant scratch without reallocating over caller-populated data (capture-safe).
    if (!kgrp128_ensure_scratch_locked(ds, act_bytes, scale_elems, /*capturing=*/true, st)) {
        ++ds.stats.fallbacks;
        return false;
    }

    const bool used_3stage = kgrp128_launch_gemm_locked(ds, we, M, N, d_y_f32, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("vit fp8 kgrp128 gemm-only: ") + cudaGetErrorString(e);
        ++ds.stats.fallbacks;
        return false;
    }
    kgrp128_record_stream_locked(ds, st, capturing);
    if (!capturing) {
        kgrp128_log_active_once(device, vit_fp8_protect_ends_level_env());
        if (used_3stage) {
            kgrp128_log_3stage_once(device, kgrp128_3stage_linear_cta_env_on());
        }
    }
    ++ds.stats.gemm_calls;
    return true;
}

bool vit_fp8_kgrp128_3stage_enabled() noexcept {
    return kgrp128_3stage_env_on();
}

/// Optional fused bias + FP32/FP16/BF16 epilogue entry using the Ada sm_89 3-stage 128x128 kernel.
/// Preserves existing `vit_fp8_kgrp128_gemm` (`d_y_f32`) ABI unchanged; returns false cleanly when
/// `STRATA_VIT_FP8_KGRP128_3STAGE` is unset, `cc < 89`, `M < 128`, `N < 128`, or `grid_128 < 128`
/// so callers fall back.
bool vit_fp8_kgrp128_gemm_epilogue(int device, const void* key_ptr, const void* d_a_16, int a_dtype,
                                   int M, int N, int K, const float* d_bias, void* d_y_out,
                                   int out_dtype, std::string& err, void* stream) noexcept {
    if (!kgrp128_3stage_env_on()) return false;
    if (device < 0 || device >= kMaxDevs || key_ptr == nullptr || d_a_16 == nullptr || d_y_out == nullptr ||
        M < 128 || N < 128 || K <= 0 || (N % 16) != 0 || (K % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(d_a_16) & 7u) != 0u) {
        return false;
    }
    const unsigned gx = static_cast<unsigned>((N + 127) / 128);
    const unsigned gy = static_cast<unsigned>((M + 127) / 128);
    const size_t grid_128 = static_cast<size_t>(gx) * static_cast<size_t>(gy);
    if (grid_128 < 128u) return false;
    if (a_dtype != kVitFp8SrcF16 && a_dtype != kVitFp8SrcBF16) return false;
    if (out_dtype != kVitFp8SrcF32 && out_dtype != kVitFp8SrcF16 && out_dtype != kVitFp8SrcBF16) return false;
    const std::uintptr_t out_align = (out_dtype == kVitFp8SrcF32) ? 15u : 7u;
    if ((reinterpret_cast<std::uintptr_t>(d_y_out) & out_align) != 0u) return false;
    if (d_bias != nullptr && (reinterpret_cast<std::uintptr_t>(d_bias) & 15u) != 0u) return false;

    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    if (kgrp128_query_cc_locked(device) < 89) return false;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) return false;
    auto& ds = kgrp128_global().dev[device];

    const Kgrp128WeightEntry* we = nullptr;
    for (const auto& e : ds.weights) {
        if (e.key_ptr == key_ptr && e.rows == N && e.cols == K) { we = &e; break; }
    }
    if (we == nullptr || we->d_w_fp8 == nullptr || we->d_w_sc == nullptr) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(st, &cap_st);
    bool capturing = true;
    if (cap_err == cudaSuccess) {
        capturing = (cap_st != cudaStreamCaptureStatusNone);
    } else {
        (void) cudaGetLastError();
    }

    const size_t act_bytes   = static_cast<size_t>(M) * static_cast<size_t>(we->k_pad);
    const size_t scale_elems = static_cast<size_t>(we->n_grp) * static_cast<size_t>(M);
    if (!kgrp128_ensure_scratch_locked(ds, act_bytes, scale_elems, capturing, st)) {
        ++ds.stats.fallbacks;
        return false;
    }

    const dim3 qgrid(static_cast<unsigned>(we->n_grp), static_cast<unsigned>((M + 7) / 8));
    k_vit_fp8_quant_kgrp128_kernel<<<qgrid, 256, 0, st>>>(
        static_cast<const uint16_t*>(d_a_16), M, K, we->k_pad, a_dtype, ds.d_act_e4m3, ds.d_act_scale);

    const bool linear_cta = kgrp128_3stage_linear_cta_env_on();
    const dim3 ggrid(gx, gy);
    if (out_dtype == kVitFp8SrcF32) {
        if (d_bias != nullptr) {
            vit_gemm_fp8_e4m3_kgrp128_128x128_3stage_cpasync_sm89_kernel<kVitFp8SrcF32, true>
                <<<ggrid, 512, 0, st>>>(
                    ds.d_act_e4m3, ds.d_act_scale, we->d_w_fp8, we->d_w_sc,
                    d_bias, d_y_out, M, N, we->k_pad, linear_cta);
        } else {
            vit_gemm_fp8_e4m3_kgrp128_128x128_3stage_cpasync_sm89_kernel<kVitFp8SrcF32, false>
                <<<ggrid, 512, 0, st>>>(
                    ds.d_act_e4m3, ds.d_act_scale, we->d_w_fp8, we->d_w_sc,
                    nullptr, d_y_out, M, N, we->k_pad, linear_cta);
        }
    } else if (out_dtype == kVitFp8SrcF16) {
        vit_gemm_fp8_e4m3_kgrp128_128x128_3stage_cpasync_sm89_kernel<kVitFp8SrcF16, true>
            <<<ggrid, 512, 0, st>>>(
                ds.d_act_e4m3, ds.d_act_scale, we->d_w_fp8, we->d_w_sc,
                d_bias, d_y_out, M, N, we->k_pad, linear_cta);
    } else {
        vit_gemm_fp8_e4m3_kgrp128_128x128_3stage_cpasync_sm89_kernel<kVitFp8SrcBF16, true>
            <<<ggrid, 512, 0, st>>>(
                ds.d_act_e4m3, ds.d_act_scale, we->d_w_fp8, we->d_w_sc,
                d_bias, d_y_out, M, N, we->k_pad, linear_cta);
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("vit fp8 kgrp128 3stage epilogue: ") + cudaGetErrorString(e);
        ++ds.stats.fallbacks;
        return false;
    }
    kgrp128_record_stream_locked(ds, st, capturing);
    if (!capturing) {
        kgrp128_log_active_once(device, vit_fp8_protect_ends_level_env());
        kgrp128_log_3stage_once(device, linear_cta);
    }
    ++ds.stats.gemm_calls;
    return true;
}

void vit_fp8_kgrp128_release_device(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return;
    int cur_dev = -1;
    const cudaError_t gd = cudaGetDevice(&cur_dev);
    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    auto& ds = kgrp128_global().dev[device];
    const int cc_keep = ds.cc;
    const uint64_t next_epoch = ds.scratch_epoch + 1ull;
    // Skip CUDA calls if runtime is unloading or context was already reset/destroyed.
    if (gd == cudaErrorCudartUnloading || gd == cudaErrorContextIsDestroyed) {
        ds = Kgrp128DevState{};
        ds.cc = cc_keep;
        ds.scratch_epoch = next_epoch;
        return;
    }
    const cudaError_t sd = cudaSetDevice(device);
    if (sd != cudaSuccess) {
        if (sd == cudaErrorContextIsDestroyed) {
            ds = Kgrp128DevState{};
            ds.cc = cc_keep;
            ds.scratch_epoch = next_epoch;
            return;
        }
        (void) cudaGetLastError();
        return;
    }
    const bool has_allocs = ds.scratch_done_ev != nullptr || ds.d_act_e4m3 != nullptr ||
                            ds.d_act_scale != nullptr || !ds.weights.empty();
    if (has_allocs) {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se == cudaErrorContextIsDestroyed) {
            ds = Kgrp128DevState{};
            ds.cc = cc_keep;
            ds.scratch_epoch = next_epoch;
            return;
        }
    }
    if (ds.scratch_done_ev) (void) cudaEventDestroy(ds.scratch_done_ev);
    for (auto& e : ds.weights) {
        if (e.d_w_fp8) (void) cudaFree(e.d_w_fp8);
        if (e.d_w_sc)  (void) cudaFree(e.d_w_sc);
    }
    ds.weights.clear();
    if (ds.d_act_e4m3)  (void) cudaFree(ds.d_act_e4m3);
    if (ds.d_act_scale) (void) cudaFree(ds.d_act_scale);
    ds = Kgrp128DevState{};
    ds.cc = cc_keep;
    ds.scratch_epoch = next_epoch;
    if (gd == cudaSuccess && cur_dev >= 0 && cur_dev != device) {
        (void) cudaSetDevice(cur_dev);
    }
    (void) cudaGetLastError();
}

VitFp8Kgrp128Stats vit_fp8_kgrp128_stats(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return VitFp8Kgrp128Stats{};
    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    return kgrp128_global().dev[device].stats;
}

}  // namespace strata::agx
