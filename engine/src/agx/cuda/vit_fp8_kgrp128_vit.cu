// src/agx/cuda/vit_fp8_kgrp128_vit.cu - Ada (sm_89) K_GRP=128 Block-Scaled FP8 E4M3
// Tensor-Core GEMM (`QMMA.16832.F32.E4M3.E4M3`) for Vision Transformer (`STRATA_VIT_FP8_TC=3`).
//
// NOTE: File ends with `*_vit.cu` so it does NOT auto-glob into `strata_kernels`; attached cleanly
// to `strata_vit_own` (`agx_vit_fa2.cmake`) and `agx_vit_fp8_kgrp128_gpu_test` (`agx_arch_perf_tests.cmake`).
//
// Zero-Spill Microarchitecture (`sm_86` clean stub; `sm_89` 0 B STACK / 0 B LOCAL):
//   - Quantizer (`k_vit_fp8_quant_kgrp128_kernel`): 1 warp = 128 elements (4 elems/lane), 0 B SMEM,
//     0 `__syncthreads()`, single global read, exact Prime-269 zero-padding (`K -> ceil128(K)`,
//     `4304 -> 4352 = 34 * 128`), writes group-major `scale[g * rows + r]`.
//   - GEMM (`k_vit_fp8_qmma_kgrp128_kernel`): Tile BM=64, BN=64, BK=64, 256 threads (4x2 warps,
//     16x32/warp -> 16 total_acc + 16 grp_acc regs -> ~72 regs/thread, 0 spills!), 16 KiB SMEM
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
#include <cstring>
#include <mutex>
#include <vector>

namespace strata::agx {
namespace {

constexpr int    kMaxDevs           = 32;
constexpr size_t kInitActFp8Bytes   = size_t(40) << 20;   // 40 MiB (covers M=8192 x K_pad=4608 = 36.0 MiB w/o capture realloc)
constexpr size_t kInitActScaleElems = size_t(524288);     // 2 MiB (covers M=8192 x n_grp=36 = 294,912 w/o capture realloc)

std::atomic<bool> g_kgrp128_logged{false};

void kgrp128_log_active_once(int device, int protect_ends) noexcept {
    bool expected = false;
    if (g_kgrp128_logged.compare_exchange_strong(expected, true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] vit_fp8_tc: active (mode=3, dev=%d, protect_ends=%d, kgrp=128)\n",
                     device, protect_ends);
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

__device__ __forceinline__ float kgrp_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// =================================================================================================
// Kernel 1: 1-Warp = 128-Elem Zero-SMEM Block Quantizer with Exact Prime-269 Zero-Padding
// Grid: dim3(n_grp, (rows + 7) / 8), Block: 256 (8 warps = 8 rows per CTA).
// Output:
//   - dst_e4m3[rows, K_pad] (row-major; exact 0x00 in [K .. K_pad - 1], 0 OOB reads!)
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
    if (k + 4 <= K) {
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
// Kernel 2: Zero-Spill Ada sm_89 K_GRP=128 Block-Scaled QMMA.16832.F32.E4M3.E4M3 GEMM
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
    // 2 stages x (64x64 A + 64x64 W) = 16,384 B SMEM -> 3 CTAs/SM = 50% occupancy, 0 spills!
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
        const float sx0 = (r0 < M) ? scale_x[sx_off + r0] : 0.0f;
        const float sx1 = (r1 < M) ? scale_x[sx_off + r1] : 0.0f;
        float2 sw_v[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = bn + wn + ni * 8 + (tig << 1);
            sw_v[ni] = (col0 < N)
                ? *reinterpret_cast<const float2*>(scale_w + sw_off + col0)
                : make_float2(0.0f, 0.0f);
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
// Kernel 2B: Upgraded 128x128x64 16-Warp (512T, 32 KiB SMEM, 0 B Spills) Ada sm_89 QMMA GEMM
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
            sw_v[ni] = (col0 < N)
                ? *reinterpret_cast<const float2*>(scale_w + sw_off + col0)
                : make_float2(0.0f, 0.0f);
        }

        kgrp_mma_tile128(sA, sW, 1, wm, wn, ldm_r, ldm_h, grp_acc);

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = bm + wm + mi * 16 + gid;
            const int r1 = r0 + 8;
            const float sx0 = (r0 < M) ? scale_x[sx_off + r0] : 0.0f;
            const float sx1 = (r1 < M) ? scale_x[sx_off + r1] : 0.0f;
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
// Per-Device Non-Owning Weight Registry & Capture-Safe Activation Scratch
// =================================================================================================

struct Kgrp128WeightEntry {
    const void* key_ptr = nullptr;     // Non-owning key (VitGpuImpl's DevW::p) — NEVER freed here!
    int         rows    = 0;
    int         cols    = 0;
    int         k_pad   = 0;
    int         n_grp   = 0;
    uint8_t*    d_w_fp8 = nullptr;     // [rows, k_pad]
    float*      d_w_sc  = nullptr;     // [n_grp, rows] (group-major)
};

struct Kgrp128DevState {
    int        cc            = 0;
    uint8_t*   d_act_e4m3    = nullptr;
    size_t     act_e4m3_cap  = 0;
    float*     d_act_scale   = nullptr;
    size_t     act_scale_cap = 0;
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

bool kgrp128_ensure_scratch_locked(Kgrp128DevState& ds, size_t act_bytes, size_t scale_elems,
                                   bool capturing) noexcept {
    const bool need_act = (ds.d_act_e4m3 == nullptr || ds.act_e4m3_cap < act_bytes);
    const bool need_sc  = (ds.d_act_scale == nullptr || ds.act_scale_cap < scale_elems);
    if (!need_act && !need_sc) return true;
    if (capturing) return false;
    if (need_act) {
        const size_t cap = std::max(act_bytes, kInitActFp8Bytes);
        uint8_t* nb = nullptr;
        if (cudaMalloc(&nb, cap) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (ds.d_act_e4m3 != nullptr) (void) cudaFree(ds.d_act_e4m3);
        ds.d_act_e4m3 = nb;
        ds.act_e4m3_cap = cap;
    }
    if (need_sc) {
        const size_t cap = std::max(scale_elems, kInitActScaleElems);
        float* ns = nullptr;
        if (cudaMalloc(&ns, cap * sizeof(float)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (ds.d_act_scale != nullptr) (void) cudaFree(ds.d_act_scale);
        ds.d_act_scale = ns;
        ds.act_scale_cap = cap;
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
    if ((reinterpret_cast<std::uintptr_t>(d_src_16) & 7u) != 0u) return false;
    if (src_dtype != kVitFp8SrcF16 && src_dtype != kVitFp8SrcBF16) return false;
    const int protect_ends = vit_fp8_protect_ends_level_env();
    if (!vit_fp8_weight_eligible(name, rows, cols, protect_ends)) return false;

    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    if (kgrp128_query_cc_locked(device) < 89) return false;
    if (cudaSetDevice(device) != cudaSuccess) { (void) cudaGetLastError(); return false; }

    auto& ds = kgrp128_global().dev[device];
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    // Pre-warm capture-safe activation scratch once outside graph capture.
    (void) kgrp128_ensure_scratch_locked(ds, kInitActFp8Bytes, kInitActScaleElems, /*capturing=*/false);

    const int k_pad = vit_fp8_ceil128(cols);
    const int n_grp = k_pad / kVitFp8KGrpSize;

    for (auto it = ds.weights.begin(); it != ds.weights.end(); ++it) {
        if (it->key_ptr == key_ptr) {
            if (st != nullptr) (void) cudaStreamSynchronize(st);
            else               (void) cudaStreamSynchronize(nullptr);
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
    if (!kgrp128_ensure_scratch_locked(ds, act_bytes, scale_elems, capturing)) {
        ++ds.stats.fallbacks;
        return false;
    }

    const dim3 qgrid(static_cast<unsigned>(we->n_grp), static_cast<unsigned>((M + 7) / 8));
    k_vit_fp8_quant_kgrp128_kernel<<<qgrid, 256, 0, st>>>(
        static_cast<const uint16_t*>(d_a_16), M, K, we->k_pad, a_dtype, ds.d_act_e4m3, ds.d_act_scale);

    if (M >= 128 && N >= 128) {
        const dim3 ggrid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
        k_vit_fp8_qmma_kgrp128_128x128_kernel<<<ggrid, 512, 0, st>>>(
            ds.d_act_e4m3, ds.d_act_scale, we->d_w_fp8, we->d_w_sc, d_y_f32, M, N, we->k_pad);
    } else {
        const dim3 ggrid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        k_vit_fp8_qmma_kgrp128_kernel<<<ggrid, 256, 0, st>>>(
            ds.d_act_e4m3, ds.d_act_scale, we->d_w_fp8, we->d_w_sc, d_y_f32, M, N, we->k_pad);
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("vit fp8 kgrp128 qmma: ") + cudaGetErrorString(e);
        ++ds.stats.fallbacks;
        return false;
    }
    if (!capturing) {
        kgrp128_log_active_once(device, vit_fp8_protect_ends_level_env());
    }
    ++ds.stats.gemm_calls;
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
    auto& ds = kgrp128_global().dev[device];
    if (ds.d_act_e4m3 == nullptr || ds.d_act_scale == nullptr) return false;

    const Kgrp128WeightEntry* we = nullptr;
    for (const auto& e : ds.weights) {
        if (e.key_ptr == key_ptr && e.rows == N && e.cols == K) { we = &e; break; }
    }
    if (we == nullptr || we->d_w_fp8 == nullptr || we->d_w_sc == nullptr) return false;

    const size_t act_bytes   = static_cast<size_t>(M) * static_cast<size_t>(we->k_pad);
    const size_t scale_elems = static_cast<size_t>(we->n_grp) * static_cast<size_t>(M);
    if (ds.act_e4m3_cap < act_bytes || ds.act_scale_cap < scale_elems) {
        err = "vit fp8 kgrp128 gemm-only: prequant scratch capacity too small";
        return false;
    }

    if (M >= 128 && N >= 128) {
        const dim3 ggrid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
        k_vit_fp8_qmma_kgrp128_128x128_kernel<<<ggrid, 512, 0, static_cast<cudaStream_t>(stream)>>>(
            ds.d_act_e4m3, ds.d_act_scale, we->d_w_fp8, we->d_w_sc, d_y_f32, M, N, we->k_pad);
    } else {
        const dim3 ggrid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        k_vit_fp8_qmma_kgrp128_kernel<<<ggrid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            ds.d_act_e4m3, ds.d_act_scale, we->d_w_fp8, we->d_w_sc, d_y_f32, M, N, we->k_pad);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("vit fp8 kgrp128 gemm-only: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

void vit_fp8_kgrp128_release_device(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return;
    int cur_dev = -1;
    const cudaError_t gd = cudaGetDevice(&cur_dev);
    if (gd == cudaErrorCudartUnloading) return;
    std::lock_guard<std::mutex> lk(kgrp128_global().mu);
    auto& ds = kgrp128_global().dev[device];
    if (cudaSetDevice(device) != cudaSuccess) { (void) cudaGetLastError(); return; }
    for (auto& e : ds.weights) {
        if (e.d_w_fp8) (void) cudaFree(e.d_w_fp8);
        if (e.d_w_sc)  (void) cudaFree(e.d_w_sc);
    }
    ds.weights.clear();
    if (ds.d_act_e4m3)  (void) cudaFree(ds.d_act_e4m3);
    if (ds.d_act_scale) (void) cudaFree(ds.d_act_scale);
    const int cc_keep = ds.cc;
    ds = Kgrp128DevState{};
    ds.cc = cc_keep;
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
