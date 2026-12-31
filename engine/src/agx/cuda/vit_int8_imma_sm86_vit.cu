// src/agx/cuda/vit_int8_imma_sm86_vit.cu - Ampere/Ada (`sm_80+` / `sm_86` RTX 3090 284 TOPS)
// K_GRP=128 Block-Scaled INT8 Tensor-Core GEMM (`IMMA.16832.S8.S8`) for Vision Transformer
// (`STRATA_VIT_INT8_TC=1`, default=0).
//
// NOTE: Ends with `*_vit.cu` so it does NOT auto-glob into `strata_kernels`; attached cleanly
// to `strata_vit_own` (`agx_vit_fa2.cmake`) and GPU parity tests (`agx_arch_perf_tests.cmake`).
//
// Zero-Reg-Spill Microarchitecture (`sm_86` & `sm_89`: 0 B STACK / 0 B LOCAL, 0 `.L2::cache_hint`):
//   - Supports FP16, BF16, AND compact Q8_0 weights (including row-unaligned `K=4304` Q8_0 blocks)
//     with exact Prime-269 zero-padding (`K=4304 -> K_pad=4352 = 34 * 128`).
//   - 1-warp = 128-elem zero-SMEM activation quantizer (`amax / 127.0f`, symmetric `[-127, 127]`).
//   - Dual IMMA tiles:
//       * `128x128x64` (512T = 16 warps, 32 KiB SMEM, 1 CTA/SM = 4 warps/sub-partition) for `M>=128, N>=128`
//       * `64x64x64`   (256T = 8 warps, 16 KiB SMEM, 2-3 CTAs/SM) for smaller odd shapes.
//   - Zero int32 overflow risk: max group acc = 128 * 127 * 127 = 2,064,512 (1,040x below INT32_MAX).

#ifndef STRATA_AGX_VIT_INT8_IMMA_SM86
#define STRATA_AGX_VIT_INT8_IMMA_SM86 1
#endif
#include "strata/agx/vit_int8_imma_sm86.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

namespace strata::agx {
namespace {

constexpr int    kMaxDevs           = 32;
constexpr size_t kInitActI8Bytes    = size_t(40) << 20;   // 40 MiB (covers M=8192 x K_pad=4608 = 36.0 MiB w/o capture realloc)
constexpr size_t kInitActScaleElems = size_t(524288);     // 2 MiB (covers M=8192 x n_grp=36 = 294,912 w/o capture realloc)

std::atomic<bool> g_i8_logged{false};

void i8_log_active_once(int device, int cc, int protect_ends) noexcept {
    bool expected = false;
    if (g_i8_logged.compare_exchange_strong(expected, true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] vit_int8_tc: active (dev=%d, sm_%d, protect_ends=%d, kgrp=128, IMMA.16832.S8)\n",
                     device, cc, protect_ends);
    }
}

__device__ __forceinline__ float i8_load_src16_f32(const uint16_t* p, int dtype) {
    if (dtype == kVitInt8SrcBF16) return __uint_as_float(static_cast<uint32_t>(*p) << 16);
    return __half2float(__ushort_as_half(*p));
}

__device__ __forceinline__ void i8_unpack_4src16(const uint2& s4, int dtype,
                                                 float& f0, float& f1, float& f2, float& f3) {
    if (dtype == kVitInt8SrcBF16) {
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

__device__ __forceinline__ float i8_load_q8_0_elem(const uint8_t* src_q8, size_t idx) {
    const size_t blk = idx >> 5;
    const size_t q   = idx & 31u;
    const uint8_t* bp = src_q8 + blk * 34u;
    const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
    const float d = __half2float(__ushort_as_half(d_bits));
    const int8_t v = static_cast<int8_t>(bp[2u + q]);
    return d * static_cast<float>(v);
}

__device__ __forceinline__ uint8_t i8_cvt_f32_sat_byte(float x) {
    const float fx = isfinite(x) ? fmaxf(-127.0f, fminf(127.0f, x)) : 0.0f;
    const int iv = __float2int_rn(fx);
    return static_cast<uint8_t>(static_cast<int8_t>(iv));
}

__device__ __forceinline__ uint32_t i8_pack_4f32_sat(float a0, float a1, float a2, float a3) {
    return static_cast<uint32_t>(i8_cvt_f32_sat_byte(a0)) |
           (static_cast<uint32_t>(i8_cvt_f32_sat_byte(a1)) << 8) |
           (static_cast<uint32_t>(i8_cvt_f32_sat_byte(a2)) << 16) |
           (static_cast<uint32_t>(i8_cvt_f32_sat_byte(a3)) << 24);
}

__device__ __forceinline__ float i8_finite_scale(float s) {
    return isfinite(s) ? s : 0.0f;
}

__device__ __forceinline__ float i8_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// =================================================================================================
// Quantizer Kernel 1A (FP16/BF16) & 1B (Compact Q8_0): 1-Warp = 128 Elems, Prime-269 Zero-Pad
// =================================================================================================

__global__ void __launch_bounds__(256, 4)
k_vit_int8_quant_16_kgrp128_kernel(const uint16_t* __restrict__ src,
                                   int rows, int K, int K_pad, int dtype,
                                   int8_t* __restrict__ dst_i8,
                                   float* __restrict__ dst_scale) {
    const int g = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.y) * 8 + warp;
    if (r >= rows) return;

    const int k = g * kVitInt8KGrpSize + (lane << 2);
    const uint16_t* srow = src + static_cast<size_t>(r) * K;
    uint32_t* drow4 = reinterpret_cast<uint32_t*>(dst_i8 + static_cast<size_t>(r) * K_pad);

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    if (k + 4 <= K && ((reinterpret_cast<uintptr_t>(srow + k) & 7u) == 0u)) {
        const uint2 s4 = *reinterpret_cast<const uint2*>(srow + k);
        i8_unpack_4src16(s4, dtype, f0, f1, f2, f3);
    } else if (k < K) {
        if (k + 0 < K) f0 = i8_load_src16_f32(srow + k + 0, dtype);
        if (k + 1 < K) f1 = i8_load_src16_f32(srow + k + 1, dtype);
        if (k + 2 < K) f2 = i8_load_src16_f32(srow + k + 2, dtype);
        if (k + 3 < K) f3 = i8_load_src16_f32(srow + k + 3, dtype);
    }

    float mx = 0.0f;
    if (isfinite(f0)) mx = fmaxf(mx, fabsf(f0));
    if (isfinite(f1)) mx = fmaxf(mx, fabsf(f1));
    if (isfinite(f2)) mx = fmaxf(mx, fabsf(f2));
    if (isfinite(f3)) mx = fmaxf(mx, fabsf(f3));
    mx = i8_warp_max(mx);

    const float sc  = (mx > 1e-30f) ? (mx * (1.0f / kVitInt8Max)) : 0.0f;
    const float inv = (mx > 1e-30f) ? (kVitInt8Max / mx) : 0.0f;
    if (lane == 0) {
        dst_scale[static_cast<size_t>(g) * rows + r] = sc;
    }

    const int out_idx4 = (g << 5) + lane;
    if (k < K) {
        drow4[out_idx4] = i8_pack_4f32_sat(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
    } else {
        drow4[out_idx4] = 0u;
    }
}

__global__ void __launch_bounds__(256, 4)
k_vit_int8_quant_q8_0_kgrp128_kernel(const uint8_t* __restrict__ src_q8,
                                     int rows, int K, int K_pad,
                                     int8_t* __restrict__ dst_i8,
                                     float* __restrict__ dst_scale) {
    const int g = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.y) * 8 + warp;
    if (r >= rows) return;

    const int k = g * kVitInt8KGrpSize + (lane << 2);
    const size_t row_base = static_cast<size_t>(r) * static_cast<size_t>(K);
    uint32_t* drow4 = reinterpret_cast<uint32_t*>(dst_i8 + static_cast<size_t>(r) * K_pad);

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    if (k + 0 < K) f0 = i8_load_q8_0_elem(src_q8, row_base + static_cast<size_t>(k + 0));
    if (k + 1 < K) f1 = i8_load_q8_0_elem(src_q8, row_base + static_cast<size_t>(k + 1));
    if (k + 2 < K) f2 = i8_load_q8_0_elem(src_q8, row_base + static_cast<size_t>(k + 2));
    if (k + 3 < K) f3 = i8_load_q8_0_elem(src_q8, row_base + static_cast<size_t>(k + 3));

    float mx = 0.0f;
    if (isfinite(f0)) mx = fmaxf(mx, fabsf(f0));
    if (isfinite(f1)) mx = fmaxf(mx, fabsf(f1));
    if (isfinite(f2)) mx = fmaxf(mx, fabsf(f2));
    if (isfinite(f3)) mx = fmaxf(mx, fabsf(f3));
    mx = i8_warp_max(mx);

    const float sc  = (mx > 1e-30f) ? (mx * (1.0f / kVitInt8Max)) : 0.0f;
    const float inv = (mx > 1e-30f) ? (kVitInt8Max / mx) : 0.0f;
    if (lane == 0) {
        dst_scale[static_cast<size_t>(g) * rows + r] = sc;
    }

    const int out_idx4 = (g << 5) + lane;
    if (k < K) {
        drow4[out_idx4] = i8_pack_4f32_sat(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
    } else {
        drow4[out_idx4] = 0u;
    }
}

// =================================================================================================
// sm_80+ (`sm_86` / `sm_89`) IMMA.16832.S8.S8 Primitives (zero `.L2::cache_hint` on cp.async)
// =================================================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ void i8_cp_async_16_full(void* dst_smem, const void* src_glob) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(d), "l"(src_glob) : "memory");
}
__device__ __forceinline__ void i8_cp_async_16_pred(void* dst_smem, const void* src_glob, int src_bytes) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(d), "l"(src_glob), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void i8_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void i8_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void i8_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                               const void* src_smem) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(src_smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void i8_imma_m16n8k32_s8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int TileDim>
__device__ __forceinline__ void i8_stage_tile(int8_t (&sA)[2][TileDim][64],
                                              int8_t (&sW)[2][TileDim][64],
                                              int st, int k0,
                                              const int8_t* A_i8, const int8_t* W_i8,
                                              int M, int N, int K_pad,
                                              int bm, int bn, int ld_r, int ld_c, int sw_c,
                                              bool full_mn) {
    const int gk = k0 + (ld_c << 4);
    if (full_mn) {
        i8_cp_async_16_full(&sA[st][ld_r][sw_c << 4], A_i8 + static_cast<size_t>(bm + ld_r) * K_pad + gk);
        i8_cp_async_16_full(&sW[st][ld_r][sw_c << 4], W_i8 + static_cast<size_t>(bn + ld_r) * K_pad + gk);
    } else {
        const int gm = bm + ld_r;
        const int gn = bn + ld_r;
        i8_cp_async_16_pred(&sA[st][ld_r][sw_c << 4],
                            A_i8 + static_cast<size_t>(min(gm, M - 1)) * K_pad + gk,
                            (gm < M) ? 16 : 0);
        i8_cp_async_16_pred(&sW[st][ld_r][sw_c << 4],
                            W_i8 + static_cast<size_t>(min(gn, N - 1)) * K_pad + gk,
                            (gn < N) ? 16 : 0);
    }
    i8_cp_commit();
}

#endif

// Kernel 2A: 64x64x64 8-warp (256T, 16 KiB SMEM, 0 B ptxas reg-spills on sm_86;sm_89) for small/odd shapes.
__global__ void __launch_bounds__(256, 2)
k_vit_int8_imma_kgrp128_64x64_kernel(const int8_t* __restrict__ A_i8,
                                     const float* __restrict__ scale_x,
                                     const int8_t* __restrict__ W_i8,
                                     const float* __restrict__ scale_w,
                                     float* __restrict__ Y_f32,
                                     int M, int N, int K_pad) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) int8_t sA[2][64][64];
    __shared__ __align__(16) int8_t sW[2][64][64];

    const int bm   = static_cast<int>(blockIdx.y) * 64;
    const int bn   = static_cast<int>(blockIdx.x) * 64;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = (warp >> 1) * 16;
    const int wn   = (warp & 1) * 32;

    const int ld_r = tid >> 2;
    const int ld_c = tid & 3;
    const int sw_c = ld_c ^ ((ld_r >> 1) & 3);
    const bool full_mn = (bm + 64 <= M) && (bn + 64 <= N);
    const int n_grp = K_pad >> 7;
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

    i8_stage_tile<64>(sA, sW, 0, 0, A_i8, W_i8, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);

    for (int g = 0; g < n_grp; ++g) {
        int32_t grp_acc[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) grp_acc[ni][e] = 0;

        i8_stage_tile<64>(sA, sW, 1, (g << 7) + 64, A_i8, W_i8, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
        i8_cp_wait<1>();
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c_chunk = (ks << 1) | ldm_h;
            uint32_t a[4], b0[4], b1[4];
            const int rA = wm + ldm_r;
            const int rW0 = wn + ldm_r;
            const int rW1 = wn + 16 + ldm_r;
            i8_ldmatrix_x4(a[0], a[1], a[2], a[3], &sA[0][rA][(c_chunk ^ ((rA >> 1) & 3)) << 4]);
            i8_ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &sW[0][rW0][(c_chunk ^ ((rW0 >> 1) & 3)) << 4]);
            i8_ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &sW[0][rW1][(c_chunk ^ ((rW1 >> 1) & 3)) << 4]);
            i8_imma_m16n8k32_s8(grp_acc[0][0], grp_acc[0][1], grp_acc[0][2], grp_acc[0][3], a[0], a[1], a[2], a[3], b0[0], b0[2]);
            i8_imma_m16n8k32_s8(grp_acc[1][0], grp_acc[1][1], grp_acc[1][2], grp_acc[1][3], a[0], a[1], a[2], a[3], b0[1], b0[3]);
            i8_imma_m16n8k32_s8(grp_acc[2][0], grp_acc[2][1], grp_acc[2][2], grp_acc[2][3], a[0], a[1], a[2], a[3], b1[0], b1[2]);
            i8_imma_m16n8k32_s8(grp_acc[3][0], grp_acc[3][1], grp_acc[3][2], grp_acc[3][3], a[0], a[1], a[2], a[3], b1[1], b1[3]);
        }
        __syncthreads();

        if (g + 1 < n_grp) {
            i8_stage_tile<64>(sA, sW, 0, (g + 1) << 7, A_i8, W_i8, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
            i8_cp_wait<1>();
        } else {
            i8_cp_wait<0>();
        }
        __syncthreads();

        const size_t sx_off = static_cast<size_t>(g) * static_cast<size_t>(M);
        const size_t sw_off = static_cast<size_t>(g) * static_cast<size_t>(N);
        const float sx0 = (r0 < M) ? i8_finite_scale(scale_x[sx_off + r0]) : 0.0f;
        const float sx1 = (r1 < M) ? i8_finite_scale(scale_x[sx_off + r1]) : 0.0f;
        float2 sw_v[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = bn + wn + ni * 8 + (tig << 1);
            if (col0 < N) {
                const float2 raw = *reinterpret_cast<const float2*>(scale_w + sw_off + col0);
                sw_v[ni] = make_float2(i8_finite_scale(raw.x), i8_finite_scale(raw.y));
            } else {
                sw_v[ni] = make_float2(0.0f, 0.0f);
            }
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c_chunk = (ks << 1) | ldm_h;
            uint32_t a[4], b0[4], b1[4];
            const int rA = wm + ldm_r;
            const int rW0 = wn + ldm_r;
            const int rW1 = wn + 16 + ldm_r;
            i8_ldmatrix_x4(a[0], a[1], a[2], a[3], &sA[1][rA][(c_chunk ^ ((rA >> 1) & 3)) << 4]);
            i8_ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &sW[1][rW0][(c_chunk ^ ((rW0 >> 1) & 3)) << 4]);
            i8_ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &sW[1][rW1][(c_chunk ^ ((rW1 >> 1) & 3)) << 4]);
            i8_imma_m16n8k32_s8(grp_acc[0][0], grp_acc[0][1], grp_acc[0][2], grp_acc[0][3], a[0], a[1], a[2], a[3], b0[0], b0[2]);
            i8_imma_m16n8k32_s8(grp_acc[1][0], grp_acc[1][1], grp_acc[1][2], grp_acc[1][3], a[0], a[1], a[2], a[3], b0[1], b0[3]);
            i8_imma_m16n8k32_s8(grp_acc[2][0], grp_acc[2][1], grp_acc[2][2], grp_acc[2][3], a[0], a[1], a[2], a[3], b1[0], b1[2]);
            i8_imma_m16n8k32_s8(grp_acc[3][0], grp_acc[3][1], grp_acc[3][2], grp_acc[3][3], a[0], a[1], a[2], a[3], b1[1], b1[3]);
        }

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            total_acc[ni][0] = fmaf(static_cast<float>(grp_acc[ni][0]) * sx0, sw_v[ni].x, total_acc[ni][0]);
            total_acc[ni][1] = fmaf(static_cast<float>(grp_acc[ni][1]) * sx0, sw_v[ni].y, total_acc[ni][1]);
            total_acc[ni][2] = fmaf(static_cast<float>(grp_acc[ni][2]) * sx1, sw_v[ni].x, total_acc[ni][2]);
            total_acc[ni][3] = fmaf(static_cast<float>(grp_acc[ni][3]) * sx1, sw_v[ni].y, total_acc[ni][3]);
        }
        if (g + 1 < n_grp) __syncthreads();
    }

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
    (void) A_i8; (void) scale_x; (void) W_i8; (void) scale_w; (void) Y_f32; (void) M; (void) N; (void) K_pad;
#endif
}

// Kernel 2B: 128x128x64 16-warp (512T, 32 KiB SMEM, 0 B ptxas reg-spills on sm_86;sm_89, 2x L2 reuse).
// 4x4 warp grid (32x32/warp = 2 M-tiles x 4 N-tiles = 32 outputs/thread -> ~104 regs/thread <= 128).
__global__ void __launch_bounds__(512, 1)
k_vit_int8_imma_kgrp128_128x128_kernel(const int8_t* __restrict__ A_i8,
                                       const float* __restrict__ scale_x,
                                       const int8_t* __restrict__ W_i8,
                                       const float* __restrict__ scale_w,
                                       float* __restrict__ Y_f32,
                                       int M, int N, int K_pad) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) int8_t sA[2][128][64];
    __shared__ __align__(16) int8_t sW[2][128][64];

    const int bm   = static_cast<int>(blockIdx.y) * 128;
    const int bn   = static_cast<int>(blockIdx.x) * 128;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;         // 0..15
    const int lane = tid & 31;
    const int wm   = (warp >> 2) * 32; // 0, 32, 64, 96
    const int wn   = (warp & 3) * 32;  // 0, 32, 64, 96

    const int ld_r = tid >> 2;         // 0..127 (exact 1:1 with 512 threads)
    const int ld_c = tid & 3;          // 0..3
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

    i8_stage_tile<128>(sA, sW, 0, 0, A_i8, W_i8, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);

    for (int g = 0; g < n_grp; ++g) {
        int32_t grp_acc[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int e = 0; e < 4; ++e) grp_acc[mi][ni][e] = 0;

        i8_stage_tile<128>(sA, sW, 1, (g << 7) + 64, A_i8, W_i8, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
        i8_cp_wait<1>();
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c_chunk = (ks << 1) | ldm_h;
            uint32_t b0[4], b1[4];
            const int rW0 = wn + ldm_r;
            const int rW1 = wn + 16 + ldm_r;
            i8_ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &sW[0][rW0][(c_chunk ^ ((rW0 >> 1) & 3)) << 4]);
            i8_ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &sW[0][rW1][(c_chunk ^ ((rW1 >> 1) & 3)) << 4]);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a[4];
                const int rA = wm + mi * 16 + ldm_r;
                i8_ldmatrix_x4(a[0], a[1], a[2], a[3], &sA[0][rA][(c_chunk ^ ((rA >> 1) & 3)) << 4]);
                i8_imma_m16n8k32_s8(grp_acc[mi][0][0], grp_acc[mi][0][1], grp_acc[mi][0][2], grp_acc[mi][0][3], a[0], a[1], a[2], a[3], b0[0], b0[2]);
                i8_imma_m16n8k32_s8(grp_acc[mi][1][0], grp_acc[mi][1][1], grp_acc[mi][1][2], grp_acc[mi][1][3], a[0], a[1], a[2], a[3], b0[1], b0[3]);
                i8_imma_m16n8k32_s8(grp_acc[mi][2][0], grp_acc[mi][2][1], grp_acc[mi][2][2], grp_acc[mi][2][3], a[0], a[1], a[2], a[3], b1[0], b1[2]);
                i8_imma_m16n8k32_s8(grp_acc[mi][3][0], grp_acc[mi][3][1], grp_acc[mi][3][2], grp_acc[mi][3][3], a[0], a[1], a[2], a[3], b1[1], b1[3]);
            }
        }
        __syncthreads();

        if (g + 1 < n_grp) {
            i8_stage_tile<128>(sA, sW, 0, (g + 1) << 7, A_i8, W_i8, M, N, K_pad, bm, bn, ld_r, ld_c, sw_c, full_mn);
            i8_cp_wait<1>();
        } else {
            i8_cp_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c_chunk = (ks << 1) | ldm_h;
            uint32_t b0[4], b1[4];
            const int rW0 = wn + ldm_r;
            const int rW1 = wn + 16 + ldm_r;
            i8_ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &sW[1][rW0][(c_chunk ^ ((rW0 >> 1) & 3)) << 4]);
            i8_ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &sW[1][rW1][(c_chunk ^ ((rW1 >> 1) & 3)) << 4]);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a[4];
                const int rA = wm + mi * 16 + ldm_r;
                i8_ldmatrix_x4(a[0], a[1], a[2], a[3], &sA[1][rA][(c_chunk ^ ((rA >> 1) & 3)) << 4]);
                i8_imma_m16n8k32_s8(grp_acc[mi][0][0], grp_acc[mi][0][1], grp_acc[mi][0][2], grp_acc[mi][0][3], a[0], a[1], a[2], a[3], b0[0], b0[2]);
                i8_imma_m16n8k32_s8(grp_acc[mi][1][0], grp_acc[mi][1][1], grp_acc[mi][1][2], grp_acc[mi][1][3], a[0], a[1], a[2], a[3], b0[1], b0[3]);
                i8_imma_m16n8k32_s8(grp_acc[mi][2][0], grp_acc[mi][2][1], grp_acc[mi][2][2], grp_acc[mi][2][3], a[0], a[1], a[2], a[3], b1[0], b1[2]);
                i8_imma_m16n8k32_s8(grp_acc[mi][3][0], grp_acc[mi][3][1], grp_acc[mi][3][2], grp_acc[mi][3][3], a[0], a[1], a[2], a[3], b1[1], b1[3]);
            }
        }

        const size_t sx_off = static_cast<size_t>(g) * static_cast<size_t>(M);
        const size_t sw_off = static_cast<size_t>(g) * static_cast<size_t>(N);
        float2 sw_v[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = bn + wn + ni * 8 + (tig << 1);
            if (col0 < N) {
                const float2 raw = *reinterpret_cast<const float2*>(scale_w + sw_off + col0);
                sw_v[ni] = make_float2(i8_finite_scale(raw.x), i8_finite_scale(raw.y));
            } else {
                sw_v[ni] = make_float2(0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = bm + wm + mi * 16 + gid;
            const int r1 = r0 + 8;
            const float sx0 = (r0 < M) ? i8_finite_scale(scale_x[sx_off + r0]) : 0.0f;
            const float sx1 = (r1 < M) ? i8_finite_scale(scale_x[sx_off + r1]) : 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                total_acc[mi][ni][0] = fmaf(static_cast<float>(grp_acc[mi][ni][0]) * sx0, sw_v[ni].x, total_acc[mi][ni][0]);
                total_acc[mi][ni][1] = fmaf(static_cast<float>(grp_acc[mi][ni][1]) * sx0, sw_v[ni].y, total_acc[mi][ni][1]);
                total_acc[mi][ni][2] = fmaf(static_cast<float>(grp_acc[mi][ni][2]) * sx1, sw_v[ni].x, total_acc[mi][ni][2]);
                total_acc[mi][ni][3] = fmaf(static_cast<float>(grp_acc[mi][ni][3]) * sx1, sw_v[ni].y, total_acc[mi][ni][3]);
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
    (void) A_i8; (void) scale_x; (void) W_i8; (void) scale_w; (void) Y_f32; (void) M; (void) N; (void) K_pad;
#endif
}

// =================================================================================================
// Per-Device Non-Owning Weight Registry & Capture-Safe Activation Scratch
// =================================================================================================

struct Int8WeightEntry {
    const void* key_ptr = nullptr;
    int         rows    = 0;
    int         cols    = 0;
    int         k_pad   = 0;
    int         n_grp   = 0;
    int8_t*     d_w_i8  = nullptr;
    float*      d_w_sc  = nullptr;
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

bool i8_stream_is_capturing(cudaStream_t st) noexcept {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed: never cudaMalloc/cudaFree on capture query error
    }
    return cap_st != cudaStreamCaptureStatusNone;
}

struct Int8DevState {
    int       cc            = 0;
    int8_t*   d_act_i8      = nullptr;
    size_t    act_i8_cap    = 0;
    float*    d_act_scale   = nullptr;
    size_t    act_scale_cap = 0;
    uint64_t  scratch_epoch = 0;
    std::vector<Int8WeightEntry> weights;
    VitInt8ImmaStats stats{};
};

struct Int8Global {
    std::mutex mu;
    Int8DevState dev[kMaxDevs]{};
};

Int8Global& i8_global() noexcept {
    static Int8Global g;
    return g;
}

int i8_query_cc_locked(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return 0;
    auto& ds = i8_global().dev[dev];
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

bool i8_ensure_scratch_locked(Int8DevState& ds, size_t act_bytes, size_t scale_elems,
                              bool capturing, cudaStream_t st) noexcept {
    const bool need_act = (ds.d_act_i8 == nullptr || ds.act_i8_cap < act_bytes);
    const bool need_sc  = (ds.d_act_scale == nullptr || ds.act_scale_cap < scale_elems);
    if (!need_act && !need_sc) return true;
    if (capturing) return false;
    const bool freeing_old = (need_act && ds.d_act_i8 != nullptr) || (need_sc && ds.d_act_scale != nullptr);
    if (freeing_old) {
        (void) st;
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (need_act) {
        const size_t cap = std::max(act_bytes, kInitActI8Bytes);
        int8_t* nb = nullptr;
        if (cudaMalloc(&nb, cap) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (ds.d_act_i8 != nullptr) (void) cudaFree(ds.d_act_i8);
        ds.d_act_i8 = nb;
        ds.act_i8_cap = cap;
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

bool i8_quantize_weight_locked(Int8WeightEntry& e, const void* d_src, int src_dtype,
                               cudaStream_t st) noexcept {
    const size_t w_bytes  = static_cast<size_t>(e.rows) * static_cast<size_t>(e.k_pad);
    const size_t sc_elems = static_cast<size_t>(e.n_grp) * static_cast<size_t>(e.rows);
    int8_t* wbuf = nullptr;
    float* scbuf = nullptr;
    if (cudaMalloc(&wbuf, w_bytes) != cudaSuccess ||
        cudaMalloc(&scbuf, sc_elems * sizeof(float)) != cudaSuccess) {
        if (wbuf)  (void) cudaFree(wbuf);
        if (scbuf) (void) cudaFree(scbuf);
        (void) cudaGetLastError();
        return false;
    }
    const dim3 qgrid(static_cast<unsigned>(e.n_grp), static_cast<unsigned>((e.rows + 7) / 8));
    if (src_dtype == kVitInt8SrcQ8_0) {
        k_vit_int8_quant_q8_0_kgrp128_kernel<<<qgrid, 256, 0, st>>>(
            static_cast<const uint8_t*>(d_src), e.rows, e.cols, e.k_pad, wbuf, scbuf);
    } else {
        k_vit_int8_quant_16_kgrp128_kernel<<<qgrid, 256, 0, st>>>(
            static_cast<const uint16_t*>(d_src), e.rows, e.cols, e.k_pad, src_dtype, wbuf, scbuf);
    }
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaFree(wbuf);
        (void) cudaFree(scbuf);
        return false;
    }
    if (st == nullptr) (void) cudaStreamSynchronize(nullptr);
    e.d_w_i8 = wbuf;
    e.d_w_sc = scbuf;
    return true;
}

}  // namespace

bool vit_int8_imma_sm86_active(int device) noexcept {
    if (!vit_int8_tc_enabled() || device < 0 || device >= kMaxDevs) return false;
    std::lock_guard<std::mutex> lk(i8_global().mu);
    const int cc = i8_query_cc_locked(device);
    if (cc < 80) return false;
    if (cc >= 89 && vit_fp8_tc_mode_env() != 0) return false;
    return true;
}

bool vit_int8_imma_sm86_register_weight(int device, const void* key_ptr, const void* d_src,
                                        int src_dtype, int rows, int cols, const char* name,
                                        void* stream) noexcept {
    if (device < 0 || device >= kMaxDevs || key_ptr == nullptr || d_src == nullptr) return false;
    if (rows <= 0 || cols <= 0 || (cols % 4) != 0) return false;
    if (src_dtype != kVitInt8SrcF16 && src_dtype != kVitInt8SrcBF16 && src_dtype != kVitInt8SrcQ8_0) {
        return false;
    }
    if (src_dtype != kVitInt8SrcQ8_0 && ((reinterpret_cast<std::uintptr_t>(d_src) & 7u) != 0u)) {
        return false;
    }
    const int protect_ends = vit_int8_protect_ends_level_env();
    if (!vit_int8_weight_eligible(name, rows, cols, protect_ends)) return false;

    std::lock_guard<std::mutex> lk(i8_global().mu);
    const int cc = i8_query_cc_locked(device);
    if (cc < 80) return false;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) return false;

    auto& ds = i8_global().dev[device];
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (i8_stream_is_capturing(st)) return false;
    (void) i8_ensure_scratch_locked(ds, kInitActI8Bytes, kInitActScaleElems, /*capturing=*/false, st);

    const int k_pad = vit_fp8_ceil128(cols);
    const int n_grp = k_pad / kVitInt8KGrpSize;

    for (auto it = ds.weights.begin(); it != ds.weights.end(); ++it) {
        if (it->key_ptr == key_ptr) {
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            const size_t old_i8 = static_cast<size_t>(it->rows) * static_cast<size_t>(it->k_pad);
            const size_t old_sc = static_cast<size_t>(it->n_grp) * static_cast<size_t>(it->rows) * sizeof(float);
            if (it->d_w_i8) { (void) cudaFree(it->d_w_i8); it->d_w_i8 = nullptr; if (ds.stats.weight_i8_bytes >= old_i8) ds.stats.weight_i8_bytes -= old_i8; }
            if (it->d_w_sc) { (void) cudaFree(it->d_w_sc); it->d_w_sc = nullptr; if (ds.stats.weight_scale_bytes >= old_sc) ds.stats.weight_scale_bytes -= old_sc; }
            (void) cudaGetLastError();
            it->rows  = rows;
            it->cols  = cols;
            it->k_pad = k_pad;
            it->n_grp = n_grp;
            if (!i8_quantize_weight_locked(*it, d_src, src_dtype, st)) {
                ds.weights.erase(it);
                ds.stats.weight_count = ds.weights.size();
                return false;
            }
            ds.stats.weight_count       = ds.weights.size();
            ds.stats.weight_i8_bytes    += static_cast<size_t>(rows) * static_cast<size_t>(k_pad);
            ds.stats.weight_scale_bytes += static_cast<size_t>(n_grp) * static_cast<size_t>(rows) * sizeof(float);
            i8_log_active_once(device, cc, protect_ends);
            return true;
        }
    }

    Int8WeightEntry ne{};
    ne.key_ptr = key_ptr;
    ne.rows    = rows;
    ne.cols    = cols;
    ne.k_pad   = k_pad;
    ne.n_grp   = n_grp;
    if (!i8_quantize_weight_locked(ne, d_src, src_dtype, st)) return false;
    ds.weights.push_back(ne);
    ds.stats.weight_count       = ds.weights.size();
    ds.stats.weight_i8_bytes    += static_cast<size_t>(rows) * static_cast<size_t>(k_pad);
    ds.stats.weight_scale_bytes += static_cast<size_t>(n_grp) * static_cast<size_t>(rows) * sizeof(float);
    i8_log_active_once(device, cc, protect_ends);
    return true;
}

bool vit_int8_imma_sm86_gemm(int device, const void* key_ptr, const void* d_a_16, int a_dtype,
                             int M, int N, int K, float* d_y_f32, std::string& err,
                             void* stream) noexcept {
    if (device < 0 || device >= kMaxDevs || key_ptr == nullptr || d_a_16 == nullptr || d_y_f32 == nullptr ||
        M <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(d_a_16) & 7u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(d_y_f32) & 7u) != 0u) {
        return false;
    }
    if (a_dtype != kVitInt8SrcF16 && a_dtype != kVitInt8SrcBF16) return false;

    std::lock_guard<std::mutex> lk(i8_global().mu);
    const int cc = i8_query_cc_locked(device);
    if (cc < 80) return false;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) return false;
    auto& ds = i8_global().dev[device];

    const Int8WeightEntry* we = nullptr;
    for (const auto& e : ds.weights) {
        if (e.key_ptr == key_ptr && e.rows == N && e.cols == K) { we = &e; break; }
    }
    if (we == nullptr || we->d_w_i8 == nullptr || we->d_w_sc == nullptr) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = i8_stream_is_capturing(st);

    const size_t act_bytes   = static_cast<size_t>(M) * static_cast<size_t>(we->k_pad);
    const size_t scale_elems = static_cast<size_t>(we->n_grp) * static_cast<size_t>(M);
    if (!i8_ensure_scratch_locked(ds, act_bytes, scale_elems, capturing, st)) {
        ++ds.stats.fallbacks;
        return false;
    }

    const dim3 qgrid(static_cast<unsigned>(we->n_grp), static_cast<unsigned>((M + 7) / 8));
    k_vit_int8_quant_16_kgrp128_kernel<<<qgrid, 256, 0, st>>>(
        static_cast<const uint16_t*>(d_a_16), M, K, we->k_pad, a_dtype, ds.d_act_i8, ds.d_act_scale);

    if (M >= 128 && N >= 128) {
        const dim3 ggrid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
        k_vit_int8_imma_kgrp128_128x128_kernel<<<ggrid, 512, 0, st>>>(
            ds.d_act_i8, ds.d_act_scale, we->d_w_i8, we->d_w_sc, d_y_f32, M, N, we->k_pad);
    } else {
        const dim3 ggrid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        k_vit_int8_imma_kgrp128_64x64_kernel<<<ggrid, 256, 0, st>>>(
            ds.d_act_i8, ds.d_act_scale, we->d_w_i8, we->d_w_sc, d_y_f32, M, N, we->k_pad);
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("vit int8 imma kgrp128: ") + cudaGetErrorString(e);
        ++ds.stats.fallbacks;
        return false;
    }
    if (!capturing) {
        i8_log_active_once(device, cc, vit_int8_protect_ends_level_env());
    }
    ++ds.stats.gemm_calls;
    return true;
}

uint64_t vit_int8_imma_sm86_scratch_epoch(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return 0ull;
    std::lock_guard<std::mutex> lk(i8_global().mu);
    return i8_global().dev[device].scratch_epoch;
}

void vit_int8_imma_sm86_release_device(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return;
    std::lock_guard<std::mutex> lk(i8_global().mu);
    auto& ds = i8_global().dev[device];
    const int cc_keep = ds.cc;
    const uint64_t next_epoch = ds.scratch_epoch + 1ull;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok) {
        ds = Int8DevState{};
        ds.cc = cc_keep;
        ds.scratch_epoch = next_epoch;
        return;
    }
    (void) cudaDeviceSynchronize();
    for (auto& e : ds.weights) {
        if (e.d_w_i8) (void) cudaFree(e.d_w_i8);
        if (e.d_w_sc) (void) cudaFree(e.d_w_sc);
    }
    ds.weights.clear();
    if (ds.d_act_i8)    (void) cudaFree(ds.d_act_i8);
    if (ds.d_act_scale) (void) cudaFree(ds.d_act_scale);
    ds = Int8DevState{};
    ds.cc = cc_keep;
    ds.scratch_epoch = next_epoch;
    (void) cudaGetLastError();
}

VitInt8ImmaStats vit_int8_imma_sm86_stats(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return VitInt8ImmaStats{};
    std::lock_guard<std::mutex> lk(i8_global().mu);
    return i8_global().dev[device].stats;
}

}  // namespace strata::agx
