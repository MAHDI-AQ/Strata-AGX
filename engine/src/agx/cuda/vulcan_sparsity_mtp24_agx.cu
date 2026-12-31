// src/agx/cuda/vulcan_sparsity_mtp24_agx.cu - Real-Silicon 2:4 Structured Sparsity Tensor-Core
// Kernels (`IMMA.SP.16832.S8.S8`, `IMMA.SP.16864.S8.S8`, `HMMA.SP.16832.F32.BF16`) + On-GPU Wanda
// 2:4 Compressor & Atomic Fast-Miss blk.40 MTP Registry (`STRATA_MTP_24_SPARSE=1..5`, default=0).
//
// Self-contained `-rdc=false` CUDA TU compiled into `strata_kernels` (NO `-use_fast_math`):
//   - 0 B ptxas reg-spills on both Ampere sm_86 and Ada sm_89.
//   - ZERO shared memory required in the INT8/W4A8/BF16 2:4 GEMV/GEMM mainloops: tile-major
//     MMA-lane-aligned weights stream via 100%-coalesced 128B sectors directly into registers,
//     and Q8_1 block scales broadcast across warp lanes via 2 `__shfl_sync` ops.
//   - Exact 1:1 Q8_1 K_GRP=32 scale matching via `IMMA.SP.16832.S8.S8` (fSel=0x0 then 0x1),
//     plus double-K `IMMA.SP.16864.S8.S8` with in-register `dx_64 = max(dx0, dx1)` rescaling.
//   - 100% CUDA-Graph-capture safe (zero cudaMalloc or host sync on hot execution path).

#include "strata/agx/vulcan_sparsity_mtp24.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/on_device.hpp"
#include "strata/quant/types.hpp"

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

namespace strata::agx::cuda {
namespace {

constexpr int   kMagicI  = 0x4B400000;   // 1.5 * 2^23 = 12582912.0f (0-ULP exact int32->f32 for |d| <= 2^22)
constexpr float kMagicF  = 12582912.0f;

// =================================================================================================
// Real-Silicon Sparse MMA PTX Primitives (Verified Offline & Test-0 on nvcc 12.4.131 sm_86/sm_89)
// =================================================================================================

template <int FSEL>
__device__ __forceinline__ void mma_sp_s8_m16n8k32(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                   uint32_t a0, uint32_t a1,
                                                   uint32_t b0, uint32_t b1,
                                                   uint32_t e) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (FSEL == 0) {
        asm volatile(
            "mma.sp.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%0, %1, %2, %3}, %8, 0x0;\n"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "r"(e));
    } else {
        asm volatile(
            "mma.sp.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%0, %1, %2, %3}, %8, 0x1;\n"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "r"(e));
    }
#else
    (void) d0; (void) d1; (void) d2; (void) d3;
    (void) a0; (void) a1; (void) b0; (void) b1; (void) e;
#endif
}

__device__ __forceinline__ void mma_sp_s8_m16n8k64(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                   uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
                                                   uint32_t e) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sp.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%0, %1, %2, %3}, %12, 0x0;\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(e));
#else
    (void) d0; (void) d1; (void) d2; (void) d3;
    (void) a0; (void) a1; (void) a2; (void) a3;
    (void) b0; (void) b1; (void) b2; (void) b3; (void) e;
#endif
}

__device__ __forceinline__ void mma_sp_bf16_m16n8k32(float& d0, float& d1, float& d2, float& d3,
                                                     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
                                                     uint32_t e) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sp.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%0, %1, %2, %3}, %12, 0x0;\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(e));
#else
    (void) d0; (void) d1; (void) d2; (void) d3;
    (void) a0; (void) a1; (void) a2; (void) a3;
    (void) b0; (void) b1; (void) b2; (void) b3; (void) e;
#endif
}

/// 3-op branchless sign-extension of 4 signed 4-bit nibbles sitting in even nibbles (bits 3:0 of each byte)
/// into 4 signed int8 bytes (0 borrow, 0 overflow, 0 B ptxas reg-spills).
__device__ __forceinline__ uint32_t unpack4_s4_even_to_s8(uint32_t x) {
    const uint32_t lo = x & 0x0F0F0F0Fu;
    const uint32_t sign_mask = ((lo & 0x08080808u) >> 3) * 0xF0u;
    return lo | sign_mask;
}

/// Rescale 4 packed int8 values by ratio `r` (0 < r <= 1.0) in registers for K_GRP=64 IMMA.SP.16864.
__device__ __forceinline__ uint32_t rescale_i8x4(uint32_t v, float r) {
    const int32_t s0 = static_cast<int8_t>(v & 0xFFu);
    const int32_t s1 = static_cast<int8_t>((v >> 8) & 0xFFu);
    const int32_t s2 = static_cast<int8_t>((v >> 16) & 0xFFu);
    const int32_t s3 = static_cast<int8_t>((v >> 24) & 0xFFu);
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(static_cast<float>(s0) * r))))));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(static_cast<float>(s1) * r))))));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(static_cast<float>(s2) * r))))));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(static_cast<float>(s3) * r))))));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void load_q8_1_k32(const uint8_t* __restrict__ blk_ptr, int tid,
                                              uint32_t& b_lo, uint32_t& b_hi, float& dx) {
    uint16_t d16;
    d16 = *reinterpret_cast<const uint16_t*>(blk_ptr);
    dx = __half2float(__ushort_as_half(d16));
    const uint32_t* qs = reinterpret_cast<const uint32_t*>(blk_ptr + 4);
    b_lo = qs[tid];
    b_hi = qs[4 + tid];
}

// =================================================================================================
// Kernel 1A: INT8 2:4 K_GRP=32 (5.50 bpw) via IMMA.SP.16832.S8.S8 (Exact 1:1 Q8_1 Scale Match)
// 128 threads/CTA (4 split-K warps per 16-row tile -> 100% SM saturation even on 2048x4096 o_proj),
// 1,536 B SMEM epilogue reduction, 0 B ptxas reg-spills on sm_86 & sm_89.
// =================================================================================================

__global__ void __launch_bounds__(128, 6)
vulcan_int8_24_k32_kernel(const VulcanSpInt8K32Tile* __restrict__ tiles,
                          const uint8_t* __restrict__ x_q8_1,
                          float* __restrict__ y_f32,
                          int n_out, int n_in, int ncols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;  // 0..7
    const int tid  = lane & 3;   // 0..3

    const int mt = static_cast<int>(blockIdx.x);
    const int row0 = mt * 16;
    if (row0 >= n_out) return;

    const int col0 = static_cast<int>(blockIdx.y) * 8;
    const int my_col = col0 + gid;
    const bool col_valid = my_col < ncols;

    const int n_kt = n_in >> 6;
    const int n_blk = n_in >> 5;
    const size_t x_col_stride = static_cast<size_t>(n_blk) * 36u;
    const uint8_t* x_col_base = col_valid ? (x_q8_1 + static_cast<size_t>(my_col) * x_col_stride) : nullptr;

    const VulcanSpInt8K32Tile* t_row = tiles + static_cast<size_t>(mt) * static_cast<size_t>(n_kt);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int shfl_c0 = tid << 3;
    const int shfl_c1 = shfl_c0 + 4;

    for (int kt = warp; kt < n_kt; kt += 4) {
        const VulcanSpInt8K32Tile* tp = t_row + kt;
        const uint4 wv = *reinterpret_cast<const uint4*>(&tp->comp[lane][0]);
        const uint32_t e = tp->meta[lane];

        const uint32_t sh2_lo = tp->scales_h2[gid];
        const uint32_t sh2_hi = tp->scales_h2[gid + 8];
        const float2 sw_lo = __half22float2(*reinterpret_cast<const __half2*>(&sh2_lo));
        const float2 sw_hi = __half22float2(*reinterpret_cast<const __half2*>(&sh2_hi));

        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        float dx0 = 0.0f, dx1 = 0.0f;
        if (col_valid) {
            const uint8_t* bp = x_col_base + static_cast<size_t>(kt * 2) * 36u;
            load_q8_1_k32(bp, tid, b0, b1, dx0);
            load_q8_1_k32(bp + 36u, tid, b2, b3, dx1);
        }

        // First K=32 half (exact Q8_1 scale dx0, fSel=0x0)
        int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
        mma_sp_s8_m16n8k32<0>(d0, d1, d2, d3, wv.x, wv.y, b0, b1, e);
        const float dx0_c0 = __shfl_sync(0xffffffffu, dx0, shfl_c0);
        const float dx0_c1 = __shfl_sync(0xffffffffu, dx0, shfl_c1);
        acc0 = fmaf(__int_as_float(d0) - kMagicF, sw_lo.x * dx0_c0, acc0);
        acc1 = fmaf(__int_as_float(d1) - kMagicF, sw_lo.x * dx0_c1, acc1);
        acc2 = fmaf(__int_as_float(d2) - kMagicF, sw_hi.x * dx0_c0, acc2);
        acc3 = fmaf(__int_as_float(d3) - kMagicF, sw_hi.x * dx0_c1, acc3);

        // Second K=32 half (exact Q8_1 scale dx1, fSel=0x1)
        d0 = kMagicI; d1 = kMagicI; d2 = kMagicI; d3 = kMagicI;
        mma_sp_s8_m16n8k32<1>(d0, d1, d2, d3, wv.z, wv.w, b2, b3, e);
        const float dx1_c0 = __shfl_sync(0xffffffffu, dx1, shfl_c0);
        const float dx1_c1 = __shfl_sync(0xffffffffu, dx1, shfl_c1);
        acc0 = fmaf(__int_as_float(d0) - kMagicF, sw_lo.y * dx1_c0, acc0);
        acc1 = fmaf(__int_as_float(d1) - kMagicF, sw_lo.y * dx1_c1, acc1);
        acc2 = fmaf(__int_as_float(d2) - kMagicF, sw_hi.y * dx1_c0, acc2);
        acc3 = fmaf(__int_as_float(d3) - kMagicF, sw_hi.y * dx1_c1, acc3);
    }

    __shared__ float4 s_red[3][32];
    if (warp > 0) {
        s_red[warp - 1][lane] = make_float4(acc0, acc1, acc2, acc3);
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < 3; ++w) {
            const float4 v = s_red[w][lane];
            acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
        }
        const int c0 = col0 + (tid << 1);
        const int c1 = c0 + 1;
        const int r0 = row0 + gid;
        const int r1 = r0 + 8;
        if (c0 < ncols) {
            if (r0 < n_out) y_f32[static_cast<size_t>(c0) * n_out + r0] = acc0;
            if (r1 < n_out) y_f32[static_cast<size_t>(c0) * n_out + r1] = acc2;
        }
        if (c1 < ncols) {
            if (r0 < n_out) y_f32[static_cast<size_t>(c1) * n_out + r0] = acc1;
            if (r1 < n_out) y_f32[static_cast<size_t>(c1) * n_out + r1] = acc3;
        }
    }
}

// =================================================================================================
// Kernel 1B: INT8 2:4 K_GRP=64 (5.25 bpw) via IMMA.SP.16864.S8.S8 (Double-K + dx_64 Rescale)
// =================================================================================================

__global__ void __launch_bounds__(128, 6)
vulcan_int8_24_k64_kernel(const VulcanSpInt8K64Tile* __restrict__ tiles,
                          const uint8_t* __restrict__ x_q8_1,
                          float* __restrict__ y_f32,
                          int n_out, int n_in, int ncols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int mt = static_cast<int>(blockIdx.x);
    const int row0 = mt * 16;
    if (row0 >= n_out) return;

    const int col0 = static_cast<int>(blockIdx.y) * 8;
    const int my_col = col0 + gid;
    const bool col_valid = my_col < ncols;

    const int n_kt = n_in >> 6;
    const int n_blk = n_in >> 5;
    const size_t x_col_stride = static_cast<size_t>(n_blk) * 36u;
    const uint8_t* x_col_base = col_valid ? (x_q8_1 + static_cast<size_t>(my_col) * x_col_stride) : nullptr;
    const VulcanSpInt8K64Tile* t_row = tiles + static_cast<size_t>(mt) * static_cast<size_t>(n_kt);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int shfl_c0 = tid << 3;
    const int shfl_c1 = shfl_c0 + 4;

    for (int kt = warp; kt < n_kt; kt += 4) {
        const VulcanSpInt8K64Tile* tp = t_row + kt;
        const uint4 wv = *reinterpret_cast<const uint4*>(&tp->comp[lane][0]);
        const uint32_t e = tp->meta[lane];
        const float sw_lo = __half2float(__ushort_as_half(tp->scales_h[gid]));
        const float sw_hi = __half2float(__ushort_as_half(tp->scales_h[gid + 8]));

        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        float dx64 = 0.0f;
        if (col_valid) {
            const uint8_t* bp = x_col_base + static_cast<size_t>(kt * 2) * 36u;
            float dx0 = 0.0f, dx1 = 0.0f;
            load_q8_1_k32(bp, tid, b0, b1, dx0);
            load_q8_1_k32(bp + 36u, tid, b2, b3, dx1);
            dx64 = fmaxf(dx0, dx1);
            if (dx64 > 1e-30f) {
                if (dx0 < dx64) {
                    const float r0 = dx0 / dx64;
                    b0 = rescale_i8x4(b0, r0);
                    b1 = rescale_i8x4(b1, r0);
                }
                if (dx1 < dx64) {
                    const float r1 = dx1 / dx64;
                    b2 = rescale_i8x4(b2, r1);
                    b3 = rescale_i8x4(b3, r1);
                }
            }
        }

        int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
        mma_sp_s8_m16n8k64(d0, d1, d2, d3, wv.x, wv.y, wv.z, wv.w, b0, b1, b2, b3, e);
        const float dx_c0 = __shfl_sync(0xffffffffu, dx64, shfl_c0);
        const float dx_c1 = __shfl_sync(0xffffffffu, dx64, shfl_c1);
        acc0 = fmaf(__int_as_float(d0) - kMagicF, sw_lo * dx_c0, acc0);
        acc1 = fmaf(__int_as_float(d1) - kMagicF, sw_lo * dx_c1, acc1);
        acc2 = fmaf(__int_as_float(d2) - kMagicF, sw_hi * dx_c0, acc2);
        acc3 = fmaf(__int_as_float(d3) - kMagicF, sw_hi * dx_c1, acc3);
    }

    __shared__ float4 s_red[3][32];
    if (warp > 0) {
        s_red[warp - 1][lane] = make_float4(acc0, acc1, acc2, acc3);
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < 3; ++w) {
            const float4 v = s_red[w][lane];
            acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
        }
        const int c0 = col0 + (tid << 1);
        const int c1 = c0 + 1;
        const int r0 = row0 + gid;
        const int r1 = r0 + 8;
        if (c0 < ncols) {
            if (r0 < n_out) y_f32[static_cast<size_t>(c0) * n_out + r0] = acc0;
            if (r1 < n_out) y_f32[static_cast<size_t>(c0) * n_out + r1] = acc2;
        }
        if (c1 < ncols) {
            if (r0 < n_out) y_f32[static_cast<size_t>(c1) * n_out + r0] = acc1;
            if (r1 < n_out) y_f32[static_cast<size_t>(c1) * n_out + r1] = acc3;
        }
    }
}

// =================================================================================================
// Kernel 1C: Sparse-Marlin W4A8 2:4 K_GRP=32 (3.50 bpw, -22.2% vs Q4_0) via IMMA.SP.16832.S8.S8
// =================================================================================================

__global__ void __launch_bounds__(128, 6)
vulcan_w4a8_24_k32_kernel(const VulcanSpW4A8K32Tile* __restrict__ tiles,
                          const uint8_t* __restrict__ x_q8_1,
                          float* __restrict__ y_f32,
                          int n_out, int n_in, int ncols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int mt = static_cast<int>(blockIdx.x);
    const int row0 = mt * 16;
    if (row0 >= n_out) return;

    const int col0 = static_cast<int>(blockIdx.y) * 8;
    const int my_col = col0 + gid;
    const bool col_valid = my_col < ncols;

    const int n_kt = n_in >> 6;
    const int n_blk = n_in >> 5;
    const size_t x_col_stride = static_cast<size_t>(n_blk) * 36u;
    const uint8_t* x_col_base = col_valid ? (x_q8_1 + static_cast<size_t>(my_col) * x_col_stride) : nullptr;
    const VulcanSpW4A8K32Tile* t_row = tiles + static_cast<size_t>(mt) * static_cast<size_t>(n_kt);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int shfl_c0 = tid << 3;
    const int shfl_c1 = shfl_c0 + 4;

    for (int kt = warp; kt < n_kt; kt += 4) {
        const VulcanSpW4A8K32Tile* tp = t_row + kt;
        const uint2 p8 = *reinterpret_cast<const uint2*>(&tp->comp4[lane][0]);
        const uint32_t e = tp->meta[lane];

        const uint32_t sh2_lo = tp->scales_h2[gid];
        const uint32_t sh2_hi = tp->scales_h2[gid + 8];
        const float2 sw_lo = __half22float2(*reinterpret_cast<const __half2*>(&sh2_lo));
        const float2 sw_hi = __half22float2(*reinterpret_cast<const __half2*>(&sh2_hi));

        // 3-op branchless s4 -> s8 sign extension in registers (0 SMEM, 0 B ptxas reg-spills)
        const uint32_t a0 = unpack4_s4_even_to_s8(p8.x);
        const uint32_t a1 = unpack4_s4_even_to_s8(p8.x >> 4);
        const uint32_t a2 = unpack4_s4_even_to_s8(p8.y);
        const uint32_t a3 = unpack4_s4_even_to_s8(p8.y >> 4);

        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        float dx0 = 0.0f, dx1 = 0.0f;
        if (col_valid) {
            const uint8_t* bp = x_col_base + static_cast<size_t>(kt * 2) * 36u;
            load_q8_1_k32(bp, tid, b0, b1, dx0);
            load_q8_1_k32(bp + 36u, tid, b2, b3, dx1);
        }

        int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
        mma_sp_s8_m16n8k32<0>(d0, d1, d2, d3, a0, a1, b0, b1, e);
        const float dx0_c0 = __shfl_sync(0xffffffffu, dx0, shfl_c0);
        const float dx0_c1 = __shfl_sync(0xffffffffu, dx0, shfl_c1);
        acc0 = fmaf(__int_as_float(d0) - kMagicF, sw_lo.x * dx0_c0, acc0);
        acc1 = fmaf(__int_as_float(d1) - kMagicF, sw_lo.x * dx0_c1, acc1);
        acc2 = fmaf(__int_as_float(d2) - kMagicF, sw_hi.x * dx0_c0, acc2);
        acc3 = fmaf(__int_as_float(d3) - kMagicF, sw_hi.x * dx0_c1, acc3);

        d0 = kMagicI; d1 = kMagicI; d2 = kMagicI; d3 = kMagicI;
        mma_sp_s8_m16n8k32<1>(d0, d1, d2, d3, a2, a3, b2, b3, e);
        const float dx1_c0 = __shfl_sync(0xffffffffu, dx1, shfl_c0);
        const float dx1_c1 = __shfl_sync(0xffffffffu, dx1, shfl_c1);
        acc0 = fmaf(__int_as_float(d0) - kMagicF, sw_lo.y * dx1_c0, acc0);
        acc1 = fmaf(__int_as_float(d1) - kMagicF, sw_lo.y * dx1_c1, acc1);
        acc2 = fmaf(__int_as_float(d2) - kMagicF, sw_hi.y * dx1_c0, acc2);
        acc3 = fmaf(__int_as_float(d3) - kMagicF, sw_hi.y * dx1_c1, acc3);
    }

    __shared__ float4 s_red[3][32];
    if (warp > 0) {
        s_red[warp - 1][lane] = make_float4(acc0, acc1, acc2, acc3);
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < 3; ++w) {
            const float4 v = s_red[w][lane];
            acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
        }
        const int c0 = col0 + (tid << 1);
        const int c1 = c0 + 1;
        const int r0 = row0 + gid;
        const int r1 = r0 + 8;
        if (c0 < ncols) {
            if (r0 < n_out) y_f32[static_cast<size_t>(c0) * n_out + r0] = acc0;
            if (r1 < n_out) y_f32[static_cast<size_t>(c0) * n_out + r1] = acc2;
        }
        if (c1 < ncols) {
            if (r0 < n_out) y_f32[static_cast<size_t>(c1) * n_out + r0] = acc1;
            if (r1 < n_out) y_f32[static_cast<size_t>(c1) * n_out + r1] = acc3;
        }
    }
}

// =================================================================================================
// Kernel 1D: BF16 2:4 K_GRP=32 (9.00 bpw, -43.75% vs BF16) via HMMA.SP.16832.F32.BF16
// =================================================================================================

__global__ void __launch_bounds__(128, 6)
vulcan_bf16_24_k32_kernel(const VulcanSpBf16K32TileCompact* __restrict__ tiles,
                          const uint16_t* __restrict__ x_bf16,
                          float* __restrict__ y_f32,
                          int n_out, int n_in, int ncols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int mt = static_cast<int>(blockIdx.x);
    const int row0 = mt * 16;
    if (row0 >= n_out) return;

    const int col0 = static_cast<int>(blockIdx.y) * 8;
    const int my_col = col0 + gid;
    const bool col_valid = my_col < ncols;

    const int n_kt = n_in >> 5;
    const uint16_t* x_col_base = col_valid ? (x_bf16 + static_cast<size_t>(my_col) * static_cast<size_t>(n_in)) : nullptr;
    const VulcanSpBf16K32TileCompact* t_row = tiles + static_cast<size_t>(mt) * static_cast<size_t>(n_kt);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int kt = warp; kt < n_kt; kt += 4) {
        const VulcanSpBf16K32TileCompact* tp = t_row + kt;
        const uint4 wv = *reinterpret_cast<const uint4*>(&tp->comp_bf16[lane][0]);
        const uint32_t e = (tid < 2) ? tp->meta[gid * 2 + tid] : 0u;

        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        if (col_valid) {
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_col_base + static_cast<size_t>(kt) * 32u);
            b0 = xp[tid];
            b1 = xp[4 + tid];
            b2 = xp[8 + tid];
            b3 = xp[12 + tid];
        }
        mma_sp_bf16_m16n8k32(acc0, acc1, acc2, acc3, wv.x, wv.y, wv.z, wv.w, b0, b1, b2, b3, e);
    }

    __shared__ float4 s_red[3][32];
    if (warp > 0) {
        s_red[warp - 1][lane] = make_float4(acc0, acc1, acc2, acc3);
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < 3; ++w) {
            const float4 v = s_red[w][lane];
            acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
        }
        const int c0 = col0 + (tid << 1);
        const int c1 = c0 + 1;
        const int r0 = row0 + gid;
        const int r1 = r0 + 8;
        if (c0 < ncols) {
            if (r0 < n_out) y_f32[static_cast<size_t>(c0) * n_out + r0] = acc0;
            if (r1 < n_out) y_f32[static_cast<size_t>(c0) * n_out + r1] = acc2;
        }
        if (c1 < ncols) {
            if (r0 < n_out) y_f32[static_cast<size_t>(c1) * n_out + r0] = acc1;
            if (r1 < n_out) y_f32[static_cast<size_t>(c1) * n_out + r1] = acc3;
        }
    }
}

// =================================================================================================
// On-GPU Wanda Activation-Norm Accumulator & Fast Q8_0 -> 2:4 Compressor (0 B ptxas reg-spills)
// =================================================================================================

__global__ void __launch_bounds__(256, 4)
vulcan_wanda_accum_f32_kernel(const float* __restrict__ x_f32, float* __restrict__ sum_sq,
                              int n_in, int ncols) {
    const int j = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= n_in) return;
    float s = 0.0f;
    for (int c = 0; c < ncols; ++c) {
        const float v = x_f32[static_cast<size_t>(c) * n_in + j];
        if (isfinite(v)) s = fmaf(v, v, s);
    }
    atomicAdd(&sum_sq[j], s);
}

__device__ __forceinline__ void dev_select_24(float w0, float w1, float w2, float w3,
                                              float r0, float r1, float r2, float r3,
                                              int& i0, int& i1, uint32_t& nib, float& k0, float& k1) {
    const float s0 = fabsf(w0) * r0;
    const float s1 = fabsf(w1) * r1;
    const float s2 = fabsf(w2) * r2;
    const float s3 = fabsf(w3) * r3;
    int b0 = 0;
    float best0 = s0;
    if (s1 > best0) { b0 = 1; best0 = s1; }
    if (s2 > best0) { b0 = 2; best0 = s2; }
    if (s3 > best0) { b0 = 3; best0 = s3; }
    int b1 = -1;
    float best1 = -1.0f;
    if (b0 != 0 && s0 > best1) { b1 = 0; best1 = s0; }
    if (b0 != 1 && s1 > best1) { b1 = 1; best1 = s1; }
    if (b0 != 2 && s2 > best1) { b1 = 2; best1 = s2; }
    if (b0 != 3 && s3 > best1) { b1 = 3; best1 = s3; }
    if (b1 < 0) b1 = (b0 == 0) ? 1 : 0;
    if (b0 > b1) { const int t = b0; b0 = b1; b1 = t; }
    i0 = b0;
    i1 = b1;
    nib = static_cast<uint32_t>((b1 << 2) | b0);
    k0 = (b0 == 0) ? w0 : ((b0 == 1) ? w1 : ((b0 == 2) ? w2 : w3));
    k1 = (b1 == 0) ? w0 : ((b1 == 1) ? w1 : ((b1 == 2) ? w2 : w3));
}

// 16 threads per tile (1 thread per output row in the 16x64 tile) -> coalesced, 0 SMEM, 0 B ptxas reg-spills.
template <bool IS_W4A8>
__global__ void __launch_bounds__(128, 4)
vulcan_compress_q8_0_to_24_kernel(const uint8_t* __restrict__ q8_0,
                                  const float* __restrict__ x_rms,
                                  void* __restrict__ tiles_out,
                                  int n_out, int n_in) {
    const int n_mt = n_out >> 4;
    const int n_kt = n_in >> 6;
    const int total_rows = n_mt * n_kt * 16;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_rows) return;

    const int tile_idx = idx >> 4;
    const int r = idx & 15;
    const int mt = tile_idx / n_kt;
    const int kt = tile_idx - mt * n_kt;
    const int gid = r & 7;
    const int r_hi = r >> 3;

    const int n_blk = n_in >> 5;
    const uint8_t* row_q8 = q8_0 + (static_cast<size_t>(mt * 16 + r) * n_blk + kt * 2) * 34u;

    uint16_t sc16[2] = {0u, 0u};
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const uint8_t* blk = row_q8 + kh * 34u;
        const float d_src = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xr = (x_rms != nullptr) ? (x_rms + kt * 64 + kh * 32) : nullptr;

        float kept[16];
        uint32_t e_word = 0u;
        float amax = 0.0f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float w0 = d_src * static_cast<float>(qs[g * 4 + 0]);
            const float w1 = d_src * static_cast<float>(qs[g * 4 + 1]);
            const float w2 = d_src * static_cast<float>(qs[g * 4 + 2]);
            const float w3 = d_src * static_cast<float>(qs[g * 4 + 3]);
            const float xr0 = xr ? fabsf(xr[g * 4 + 0]) : 1.0f;
            const float xr1 = xr ? fabsf(xr[g * 4 + 1]) : 1.0f;
            const float xr2 = xr ? fabsf(xr[g * 4 + 2]) : 1.0f;
            const float xr3 = xr ? fabsf(xr[g * 4 + 3]) : 1.0f;
            int i0, i1;
            uint32_t nib;
            float k0, k1;
            dev_select_24(w0, w1, w2, w3, xr0, xr1, xr2, xr3, i0, i1, nib, k0, k1);
            kept[g * 2 + 0] = k0;
            kept[g * 2 + 1] = k1;
            amax = fmaxf(amax, fmaxf(fabsf(k0), fabsf(k1)));
            e_word |= (nib << (g * 4));
        }

        if constexpr (IS_W4A8) {
            auto* tile = reinterpret_cast<VulcanSpW4A8K32Tile*>(tiles_out) + tile_idx;
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 7.0f)) : 0.0f;
            const float inv = (amax > 1e-30f) ? (7.0f / amax) : 0.0f;
            sc16[kh] = __half_as_ushort(__float2half_rn(sc));
            tile->meta[gid * 4 + r_hi + kh * 2] = e_word;
#pragma unroll
            for (int tid = 0; tid < 4; ++tid) {
                uint32_t part = 0u;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int q = max(-7, min(7, __float2int_rn(kept[tid * 4 + b] * inv)));
                    part |= (static_cast<uint32_t>(q) & 0xFu) << (b * 8 + r_hi * 4);
                }
                atomicOr(&tile->comp4[gid * 4 + tid][kh], part);
            }
        } else {
            auto* tile = reinterpret_cast<VulcanSpInt8K32Tile*>(tiles_out) + tile_idx;
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            sc16[kh] = __half_as_ushort(__float2half_rn(sc));
            tile->meta[gid * 4 + r_hi + kh * 2] = e_word;
            const int reg = r_hi + kh * 2;
#pragma unroll
            for (int tid = 0; tid < 4; ++tid) {
                uint32_t w4 = 0u;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int q = max(-127, min(127, __float2int_rn(kept[tid * 4 + b] * inv)));
                    w4 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (b * 8);
                }
                tile->comp[gid * 4 + tid][reg] = w4;
            }
        }
    }

    const uint32_t h2 = static_cast<uint32_t>(sc16[0]) | (static_cast<uint32_t>(sc16[1]) << 16);
    if constexpr (IS_W4A8) {
        reinterpret_cast<VulcanSpW4A8K32Tile*>(tiles_out)[tile_idx].scales_h2[r] = h2;
    } else {
        reinterpret_cast<VulcanSpInt8K32Tile*>(tiles_out)[tile_idx].scales_h2[r] = h2;
    }
}

// =================================================================================================
// Kernel 6: Capture-Safe Zero-Reg-Spill Q8_1 Activation-RMS Collector (`STRATA_MTP_24_SPARSE=5` W24C)
// =================================================================================================
// Dequantizes `x_q8_1` (`36 B/blk`: half d, half s, int8[32]) in registers and accumulates
// `d_sum_sq[j] += sum_c (dx * qs)^2` + `d_tok_cnt += ncols` with 0 SMEM, 0 B ptxas reg-spills, 0 LDG.CONSTANT.
__global__ void __launch_bounds__(32, 8)
vulcan_wanda_accum_q8_1_kernel(const uint8_t* x_q8_1, float* d_sum_sq, uint64_t* d_tok_cnt,
                               int n_in, int ncols) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int j   = blk * 32 + tid;
    if (j >= n_in) return;
    const int n_blk = n_in >> 5;
    const size_t col_stride = static_cast<size_t>(n_blk) * 36u;
    float ss = 0.0f;
    for (int c = 0; c < ncols; ++c) {
        const uint8_t* bp = x_q8_1 + static_cast<size_t>(c) * col_stride + static_cast<size_t>(blk) * 36u;
        const float dx = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const float v  = dx * static_cast<float>(reinterpret_cast<const int8_t*>(bp + 4)[tid]);
        ss = fmaf(v, v, ss);
    }
    atomicAdd(d_sum_sq + j, ss);
    if (j == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(d_tok_cnt),
                  static_cast<unsigned long long>(ncols));
    }
}

// =================================================================================================
// blk.40 MTP Weight Registry (atomic fast-miss bounds check; mutex-guarded hit lookup & lifecycle)
// =================================================================================================

struct Mtp24RegEntry {
    const void*     key_ptr   = nullptr;
    void*           d_tiles   = nullptr;
    float*          d_sum_sq  = nullptr;   // Mode 5 W24C collector accumulator [n_in]
    uint64_t*       d_tok_cnt = nullptr;   // Mode 5 W24C collector token count [1]
    uint64_t        name_hash = 0;
    std::string     calib_path;
    VulcanSparseFmt fmt       = VulcanSparseFmt::kNone;
    int             n_out     = 0;
    int             n_in      = 0;
    int             device    = 0;
    bool            owned     = false;
};

struct Mtp24Registry {
    std::mutex mu;
    std::vector<Mtp24RegEntry> entries;
};

Mtp24Registry& mtp24_reg() noexcept {
    static Mtp24Registry r;
    return r;
}

void mtp24_free_entry_locked(Mtp24RegEntry& e) noexcept {
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaErrorCudartUnloading) return;
    if (e.owned && (e.d_tiles != nullptr || e.d_sum_sq != nullptr || e.d_tok_cnt != nullptr)) {
        const strata::core::OnDevice on(e.device);
        if (e.d_tiles   != nullptr) (void) cudaFree(e.d_tiles);
        if (e.d_sum_sq  != nullptr) (void) cudaFree(e.d_sum_sq);
        if (e.d_tok_cnt != nullptr) (void) cudaFree(e.d_tok_cnt);
        (void) cudaGetLastError();
    }
    e.d_tiles = nullptr;
    e.d_sum_sq = nullptr;
    e.d_tok_cnt = nullptr;
}

void mtp24_flush_calib_locked(Mtp24Registry& r, int device) noexcept {
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaErrorCudartUnloading) return;
    std::string out_path;
    bool has_collectors = false;
    for (const auto& e : r.entries) {
        if (e.device == device && e.fmt == VulcanSparseFmt::kCollectCalib &&
            e.d_sum_sq != nullptr && e.d_tok_cnt != nullptr && !e.calib_path.empty()) {
            has_collectors = true;
            if (out_path.empty()) out_path = e.calib_path;
        }
    }
    if (!has_collectors || out_path.empty()) return;

    const strata::core::OnDevice on(device);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }

    VulcanWandaCalibTable tbl;
    uint64_t min_toks = ~uint64_t(0u);
    uint64_t max_toks = 0u;
    for (const auto& e : r.entries) {
        if (e.device != device || e.fmt != VulcanSparseFmt::kCollectCalib ||
            e.d_sum_sq == nullptr || e.d_tok_cnt == nullptr || e.n_in <= 0) {
            continue;
        }
        uint64_t tok_cnt = 0u;
        if (cudaMemcpy(&tok_cnt, e.d_tok_cnt, sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            tok_cnt == 0u) {
            (void) cudaGetLastError();
            continue;
        }
        std::vector<float> sum_sq(static_cast<size_t>(e.n_in), 0.0f);
        if (cudaMemcpy(sum_sq.data(), e.d_sum_sq, static_cast<size_t>(e.n_in) * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        VulcanWandaCalibEntry ce{};
        ce.name_hash = e.name_hash;
        ce.k_in      = static_cast<uint32_t>(e.n_in);
        ce.x_rms.resize(static_cast<size_t>(e.n_in));
        const double inv_n = 1.0 / static_cast<double>(tok_cnt);
        for (int j = 0; j < e.n_in; ++j) {
            const double v = static_cast<double>(sum_sq[j]) * inv_n;
            ce.x_rms[j] = (std::isfinite(v) && v > 0.0) ? static_cast<float>(std::sqrt(v)) : 0.0f;
        }
        tbl.entries.push_back(std::move(ce));
        min_toks = std::min(min_toks, tok_cnt);
        max_toks = std::max(max_toks, tok_cnt);
    }
    if (tbl.entries.empty()) return;
    std::string err;
    if (vulcan_wanda_calib_save(out_path, tbl, err)) {
        std::fprintf(stderr,
                     "[vulcan-mtp24] saved W24C '%s' (%zu tensors, min_toks=%llu, max_toks=%llu)\n",
                     out_path.c_str(), tbl.entries.size(),
                     static_cast<unsigned long long>(min_toks),
                     static_cast<unsigned long long>(max_toks));
    } else {
        std::fprintf(stderr, "[vulcan-mtp24] WARNING: failed to save W24C '%s' (%s)\n",
                     out_path.c_str(), err.c_str());
    }
}

std::atomic<int> g_mtp24_reg_count{0};
std::atomic<uintptr_t> g_mtp24_min_ptr{~uintptr_t(0u)};
std::atomic<uintptr_t> g_mtp24_max_ptr{0u};

void mtp24_refresh_bounds_locked(const Mtp24Registry& r) noexcept {
    uintptr_t lo = ~uintptr_t(0u);
    uintptr_t hi = 0u;
    for (const auto& e : r.entries) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(e.key_ptr);
        if (a < lo) lo = a;
        if (a > hi) hi = a;
    }
    g_mtp24_min_ptr.store(lo, std::memory_order_release);
    g_mtp24_max_ptr.store(hi, std::memory_order_release);
    g_mtp24_reg_count.store(static_cast<int>(r.entries.size()), std::memory_order_release);
}

}  // namespace

bool launch_vulcan_int8_24_k32_mmvq(const void* d_tiles, const void* x_q8_1, float* y_f32,
                                    int n_out, int n_in, int ncols, void* stream) noexcept {
    if (d_tiles == nullptr || x_q8_1 == nullptr || y_f32 == nullptr ||
        n_out <= 0 || n_in <= 0 || ncols <= 0 || (n_out % 16) != 0 || (n_in % 64) != 0 ||
        ((ncols + 7) / 8) > 65535) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(d_tiles) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_f32) & 3u) != 0u) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>(n_out / 16),
                    static_cast<unsigned>((ncols + 7) / 8));
    vulcan_int8_24_k32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const VulcanSpInt8K32Tile*>(d_tiles),
        static_cast<const uint8_t*>(x_q8_1), y_f32, n_out, n_in, ncols);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_vulcan_int8_24_k64_mmvq(const void* d_tiles, const void* x_q8_1, float* y_f32,
                                    int n_out, int n_in, int ncols, void* stream) noexcept {
    if (d_tiles == nullptr || x_q8_1 == nullptr || y_f32 == nullptr ||
        n_out <= 0 || n_in <= 0 || ncols <= 0 || (n_out % 16) != 0 || (n_in % 64) != 0 ||
        ((ncols + 7) / 8) > 65535) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(d_tiles) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_f32) & 3u) != 0u) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>(n_out / 16),
                    static_cast<unsigned>((ncols + 7) / 8));
    vulcan_int8_24_k64_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const VulcanSpInt8K64Tile*>(d_tiles),
        static_cast<const uint8_t*>(x_q8_1), y_f32, n_out, n_in, ncols);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_vulcan_w4a8_24_k32_mmvq(const void* d_tiles, const void* x_q8_1, float* y_f32,
                                    int n_out, int n_in, int ncols, void* stream) noexcept {
    if (d_tiles == nullptr || x_q8_1 == nullptr || y_f32 == nullptr ||
        n_out <= 0 || n_in <= 0 || ncols <= 0 || (n_out % 16) != 0 || (n_in % 64) != 0 ||
        ((ncols + 7) / 8) > 65535) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(d_tiles) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_f32) & 3u) != 0u) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>(n_out / 16),
                    static_cast<unsigned>((ncols + 7) / 8));
    vulcan_w4a8_24_k32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const VulcanSpW4A8K32Tile*>(d_tiles),
        static_cast<const uint8_t*>(x_q8_1), y_f32, n_out, n_in, ncols);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_vulcan_bf16_24_k32_gemm(const void* d_tiles, const uint16_t* x_bf16, float* y_f32,
                                    int n_out, int n_in, int ncols, void* stream) noexcept {
    if (d_tiles == nullptr || x_bf16 == nullptr || y_f32 == nullptr ||
        n_out <= 0 || n_in <= 0 || ncols <= 0 || (n_out % 16) != 0 || (n_in % 32) != 0 ||
        ((ncols + 7) / 8) > 65535) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(d_tiles) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_bf16) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_f32) & 3u) != 0u) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>(n_out / 16),
                    static_cast<unsigned>((ncols + 7) / 8));
    vulcan_bf16_24_k32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const VulcanSpBf16K32TileCompact*>(d_tiles),
        x_bf16, y_f32, n_out, n_in, ncols);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_vulcan_wanda_accum_f32(const float* x_f32, float* d_sum_sq, int n_in, int ncols,
                                   void* stream) noexcept {
    if (x_f32 == nullptr || d_sum_sq == nullptr || n_in <= 0 || ncols <= 0) return false;
    const unsigned blocks = static_cast<unsigned>((n_in + 255) / 256);
    vulcan_wanda_accum_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_f32, d_sum_sq, n_in, ncols);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_vulcan_compress_q8_0_to_24(const void* d_q8_0, const float* d_x_rms,
                                       void* d_tiles_out, VulcanSparseFmt fmt,
                                       int n_out, int n_in, void* stream) noexcept {
    if (d_q8_0 == nullptr || d_tiles_out == nullptr ||
        n_out <= 0 || n_in <= 0 || (n_out % 16) != 0 || (n_in % 64) != 0) {
        return false;
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const size_t n_tiles = static_cast<size_t>(n_out / 16) * static_cast<size_t>(n_in / 64);
    const unsigned blocks = static_cast<unsigned>((n_tiles * 16u + 127u) / 128u);
    if (fmt == VulcanSparseFmt::kW4A8_24_K32) {
        if (cudaMemsetAsync(d_tiles_out, 0, n_tiles * sizeof(VulcanSpW4A8K32Tile), st) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        vulcan_compress_q8_0_to_24_kernel<true><<<blocks, 128, 0, st>>>(
            static_cast<const uint8_t*>(d_q8_0), d_x_rms, d_tiles_out, n_out, n_in);
        return cudaGetLastError() == cudaSuccess;
    }
    if (fmt == VulcanSparseFmt::kInt8_24_K32) {
        vulcan_compress_q8_0_to_24_kernel<false><<<blocks, 128, 0, st>>>(
            static_cast<const uint8_t*>(d_q8_0), d_x_rms, d_tiles_out, n_out, n_in);
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
}

bool vulcan_mtp24_register_device_weight_impl(const void* key_ptr, const void* d_src_weight,
                                              const char* name, int src_ggml_type,
                                              int runtime_ggml_type, int n_out, int n_in,
                                              const float* host_x_rms, int device) noexcept {
    // Support modes 1..4 (1=Wanda W4A8, 2=Mag W4A8, 3=Wanda INT8 on Q8_0, 4=Mag INT8 on Q8_0).
    // Note: Q4_0/Q4_K runtime tensors ALWAYS select W4A8 (3.50 bpw < 4.50 bpw) even in modes 3/4.
    const int mode = env().vulcan_mtp_24_sparse;
    if (mode <= 0 || key_ptr == nullptr || d_src_weight == nullptr || name == nullptr) return false;
    const bool want_wanda  = (mode == 1 || mode == 3);
    const bool prefer_w4a8 = (mode == 1 || mode == 2);
    const VulcanSparseFmt fmt = vulcan_mtp24_choose_fmt(
        name, runtime_ggml_type, n_out, n_in, vulcan_mtp24_tier_mask(), prefer_w4a8);
    if (fmt == VulcanSparseFmt::kNone) return false;

    const strata::core::OnDevice on(device);
    constexpr int kQ8_0 = static_cast<int>(strata::quant::Type::Q8_0);
    constexpr int kQ4_0 = static_cast<int>(strata::quant::Type::Q4_0);
    if (src_ggml_type != kQ8_0 && src_ggml_type != kQ4_0) return false;

    // Dequantize on host cleanly (load-time only, outside graph capture) and pack via Wanda/magnitude.
    const size_t blk_bytes = (src_ggml_type == kQ8_0) ? 34u : 18u;
    const size_t n_blk_row = static_cast<size_t>(n_in) / 32u;
    const size_t raw_bytes = static_cast<size_t>(n_out) * n_blk_row * blk_bytes;
    std::vector<uint8_t> raw(raw_bytes);
    if (cudaMemcpy(raw.data(), d_src_weight, raw_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    std::vector<float> wf(static_cast<size_t>(n_out) * static_cast<size_t>(n_in), 0.0f);
    for (int r = 0; r < n_out; ++r) {
        float* dst = wf.data() + static_cast<size_t>(r) * n_in;
        const uint8_t* src = raw.data() + static_cast<size_t>(r) * n_blk_row * blk_bytes;
        for (size_t b = 0; b < n_blk_row; ++b) {
            const uint8_t* bp = src + b * blk_bytes;
            uint16_t d16 = 0u;
            std::memcpy(&d16, bp, 2);
            const float d = vulcan_host_f16_to_f32(d16);
            if (src_ggml_type == kQ8_0) {
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * static_cast<float>(qs[i]);
            } else {
                const uint8_t* qs = bp + 2;
                for (int i = 0; i < 16; ++i) {
                    dst[b * 32 + i]      = d * static_cast<float>(static_cast<int>(qs[i] & 0xFu) - 8);
                    dst[b * 32 + 16 + i] = d * static_cast<float>(static_cast<int>(qs[i] >> 4) - 8);
                }
            }
        }
    }

    const float* xr = want_wanda ? host_x_rms : nullptr;
    void* d_tiles = nullptr;
    size_t tile_bytes = 0u;
    if (fmt == VulcanSparseFmt::kW4A8_24_K32) {
        std::vector<VulcanSpW4A8K32Tile> tiles;
        if (!vulcan_pack_w4a8_24_k32_host(wf.data(), xr, n_out, n_in, tiles)) return false;
        tile_bytes = tiles.size() * sizeof(VulcanSpW4A8K32Tile);
        if (cudaMalloc(&d_tiles, tile_bytes) != cudaSuccess ||
            cudaMemcpy(d_tiles, tiles.data(), tile_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            if (d_tiles) (void) cudaFree(d_tiles);
            (void) cudaGetLastError();
            return false;
        }
    } else if (fmt == VulcanSparseFmt::kInt8_24_K32) {
        std::vector<VulcanSpInt8K32Tile> tiles;
        if (!vulcan_pack_int8_24_k32_host(wf.data(), xr, n_out, n_in, tiles)) return false;
        tile_bytes = tiles.size() * sizeof(VulcanSpInt8K32Tile);
        if (cudaMalloc(&d_tiles, tile_bytes) != cudaSuccess ||
            cudaMemcpy(d_tiles, tiles.data(), tile_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            if (d_tiles) (void) cudaFree(d_tiles);
            (void) cudaGetLastError();
            return false;
        }
    } else {
        return false;
    }

    if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
        (void) cudaFree(d_tiles);
        (void) cudaGetLastError();
        return false;
    }

    if (!vulcan_mtp24_register_prebuilt(key_ptr, d_tiles, fmt, n_out, n_in, device, /*take_ownership=*/true)) {
        (void) cudaFree(d_tiles);
        return false;
    }

    // Explicit load-time registration telemetry so Wanda vs Magnitude & W4A8 vs INT8 NEVER masquerade silently.
    static std::atomic<uint32_t> s_cnt_w4a8{0};
    static std::atomic<uint32_t> s_cnt_int8{0};
    static std::atomic<uint32_t> s_cnt_wanda{0};
    static std::atomic<uint32_t> s_cnt_mag_fb{0};
    if (fmt == VulcanSparseFmt::kW4A8_24_K32) s_cnt_w4a8.fetch_add(1u, std::memory_order_relaxed);
    else                                      s_cnt_int8.fetch_add(1u, std::memory_order_relaxed);
    const char* sel_tag = "magnitude";
    if (want_wanda) {
        if (xr != nullptr) {
            s_cnt_wanda.fetch_add(1u, std::memory_order_relaxed);
            sel_tag = "wanda_w24c";
        } else {
            s_cnt_mag_fb.fetch_add(1u, std::memory_order_relaxed);
            sel_tag = "magnitude_fallback";
        }
    }
    std::fprintf(stderr,
                 "[vulcan-mtp24] registered '%s' [%dx%d] mode=%d fmt=%s sel=%s "
                 "(totals: w4a8=%u int8=%u wanda=%u mag_fallback=%u)\n",
                 name, n_out, n_in, mode,
                 (fmt == VulcanSparseFmt::kW4A8_24_K32) ? "w4a8_24" : "int8_24",
                 sel_tag,
                 s_cnt_w4a8.load(std::memory_order_relaxed),
                 s_cnt_int8.load(std::memory_order_relaxed),
                 s_cnt_wanda.load(std::memory_order_relaxed),
                 s_cnt_mag_fb.load(std::memory_order_relaxed));
    return true;
}

bool vulcan_mtp24_register_device_weight(const void* gguf_weight_ptr, const char* name,
                                         int ggml_type, int n_out, int n_in,
                                         const float* host_x_rms, int device) noexcept {
    return vulcan_mtp24_register_device_weight_impl(
        gguf_weight_ptr, gguf_weight_ptr, name, ggml_type, ggml_type, n_out, n_in, host_x_rms, device);
}

bool vulcan_mtp24_register_device_weight_with_key(const void* key_ptr, const void* d_src_weight,
                                                  const char* name, int src_ggml_type,
                                                  int runtime_ggml_type, int n_out, int n_in,
                                                  int device) noexcept {
    const auto& e = env();
    if (e.vulcan_mtp_24_sparse == 5) {
        if (e.vulcan_mtp_24_calib_path.empty()) {
            static bool s_mode5_warned = false;
            if (!s_mode5_warned) {
                std::fprintf(stderr,
                             "[vulcan-mtp24] WARNING: mode=5 W24C collector requires "
                             "STRATA_MTP_24_CALIB_PATH -> collector disabled!\n");
                s_mode5_warned = true;
            }
            return false;
        }
        // Collect BOTH Tier-1 and Tier-2 blk.40 tensors in one live pass (Tier-3 k/v/gate stay excluded).
        const uint32_t collect_mask = vulcan_mtp24_tier_mask() | kMtp24Tier1Primary | kMtp24Tier2Bridges;
        if (vulcan_mtp24_choose_fmt(name, runtime_ggml_type, n_out, n_in, collect_mask, true) ==
            VulcanSparseFmt::kNone) {
            return false;
        }
        return vulcan_mtp24_register_calib_collector(
            key_ptr, name, n_out, n_in, device, e.vulcan_mtp_24_calib_path.c_str());
    }

    const float* x_rms = nullptr;
    const bool want_wanda = (e.vulcan_mtp_24_sparse == 1 || e.vulcan_mtp_24_sparse == 3);
    if (want_wanda) {
        static std::mutex s_calib_mu;
        static std::string s_calib_loaded_path;
        static bool s_calib_warned = false;
        static VulcanWandaCalibTable s_calib_tbl;
        std::lock_guard<std::mutex> lk(s_calib_mu);
        if (e.vulcan_mtp_24_calib_path.empty()) {
            if (!s_calib_warned) {
                std::fprintf(stderr,
                             "[vulcan-mtp24] WARNING: mode=%d requests Wanda 2:4 but STRATA_MTP_24_CALIB_PATH "
                             "is unset -> falling back to magnitude 2:4!\n",
                             e.vulcan_mtp_24_sparse);
                s_calib_warned = true;
            }
        } else {
            if (s_calib_loaded_path != e.vulcan_mtp_24_calib_path) {
                VulcanWandaCalibTable tmp;
                std::string err;
                if (vulcan_wanda_calib_load(e.vulcan_mtp_24_calib_path, tmp, err)) {
                    s_calib_tbl = std::move(tmp);
                    std::fprintf(stderr, "[vulcan-mtp24] loaded W24C calib '%s' (%zu entries)\n",
                                 e.vulcan_mtp_24_calib_path.c_str(), s_calib_tbl.entries.size());
                } else {
                    s_calib_tbl.entries.clear();
                    std::fprintf(stderr,
                                 "[vulcan-mtp24] WARNING: failed to load W24C calib '%s' (%s) "
                                 "-> falling back to magnitude 2:4!\n",
                                 e.vulcan_mtp_24_calib_path.c_str(), err.c_str());
                }
                s_calib_loaded_path = e.vulcan_mtp_24_calib_path;
            }
            x_rms = s_calib_tbl.find(name, n_in);
        }
    }
    return vulcan_mtp24_register_device_weight_impl(
        key_ptr, d_src_weight, name, src_ggml_type, runtime_ggml_type, n_out, n_in, x_rms, device);
}

bool vulcan_mtp24_register_prebuilt(const void* key_ptr, const void* d_tiles,
                                    VulcanSparseFmt fmt, int n_out, int n_in,
                                    int device, bool take_ownership) noexcept {
    if (key_ptr == nullptr || d_tiles == nullptr || fmt == VulcanSparseFmt::kNone ||
        n_out <= 0 || n_in <= 0 || device < 0) {
        return false;
    }
    const size_t align_mask = (fmt == VulcanSparseFmt::kW4A8_24_K32) ? 7u : 15u;
    if ((reinterpret_cast<uintptr_t>(d_tiles) & align_mask) != 0u) return false;
    auto& r = mtp24_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    for (auto& e : r.entries) {
        if (e.key_ptr == key_ptr) {
            if (e.owned && (e.d_tiles != nullptr || e.d_sum_sq != nullptr || e.d_tok_cnt != nullptr)) {
                const strata::core::OnDevice on(e.device);
                if (e.d_tiles != nullptr && e.d_tiles != d_tiles) (void) cudaFree(e.d_tiles);
                if (e.d_sum_sq != nullptr) (void) cudaFree(e.d_sum_sq);
                if (e.d_tok_cnt != nullptr) (void) cudaFree(e.d_tok_cnt);
                (void) cudaGetLastError();
            }
            e.d_tiles = const_cast<void*>(d_tiles);
            e.d_sum_sq = nullptr;
            e.d_tok_cnt = nullptr;
            e.name_hash = 0;
            e.calib_path.clear();
            e.fmt = fmt;
            e.n_out = n_out;
            e.n_in = n_in;
            e.device = device;
            e.owned = take_ownership;
            return true;
        }
    }
    Mtp24RegEntry ne{};
    ne.key_ptr = key_ptr;
    ne.d_tiles = const_cast<void*>(d_tiles);
    ne.fmt = fmt;
    ne.n_out = n_out;
    ne.n_in = n_in;
    ne.device = device;
    ne.owned = take_ownership;
    r.entries.push_back(ne);
    mtp24_refresh_bounds_locked(r);
    return true;
}

bool vulcan_mtp24_register_calib_collector(const void* key_ptr, const char* name,
                                           int n_out, int n_in, int device,
                                           const char* calib_path) noexcept {
    if (key_ptr == nullptr || name == nullptr || calib_path == nullptr || calib_path[0] == '\0' ||
        n_out <= 0 || n_in <= 0 || (n_in % 32) != 0 || device < 0) {
        return false;
    }
    const strata::core::OnDevice on(device);
    float* d_sum_sq = nullptr;
    uint64_t* d_tok_cnt = nullptr;
    const size_t sq_bytes = static_cast<size_t>(n_in) * sizeof(float);
    if (cudaMalloc(&d_sum_sq, sq_bytes) != cudaSuccess ||
        cudaMalloc(&d_tok_cnt, sizeof(uint64_t)) != cudaSuccess ||
        cudaMemset(d_sum_sq, 0, sq_bytes) != cudaSuccess ||
        cudaMemset(d_tok_cnt, 0, sizeof(uint64_t)) != cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess) {
        if (d_sum_sq)  (void) cudaFree(d_sum_sq);
        if (d_tok_cnt) (void) cudaFree(d_tok_cnt);
        (void) cudaGetLastError();
        return false;
    }

    auto& r = mtp24_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    for (auto& e : r.entries) {
        if (e.key_ptr == key_ptr) {
            mtp24_free_entry_locked(e);
            e.d_sum_sq   = d_sum_sq;
            e.d_tok_cnt  = d_tok_cnt;
            e.name_hash  = vulcan_fnv1a_64(name);
            e.calib_path = calib_path;
            e.fmt        = VulcanSparseFmt::kCollectCalib;
            e.n_out      = n_out;
            e.n_in       = n_in;
            e.device     = device;
            e.owned      = true;
            std::fprintf(stderr, "[vulcan-mtp24] calib-collector armed '%s' [%dx%d] -> '%s'\n",
                         name, n_out, n_in, calib_path);
            return true;
        }
    }
    Mtp24RegEntry ne{};
    ne.key_ptr    = key_ptr;
    ne.d_sum_sq   = d_sum_sq;
    ne.d_tok_cnt  = d_tok_cnt;
    ne.name_hash  = vulcan_fnv1a_64(name);
    ne.calib_path = calib_path;
    ne.fmt        = VulcanSparseFmt::kCollectCalib;
    ne.n_out      = n_out;
    ne.n_in       = n_in;
    ne.device     = device;
    ne.owned      = true;
    r.entries.push_back(std::move(ne));
    mtp24_refresh_bounds_locked(r);
    std::fprintf(stderr, "[vulcan-mtp24] calib-collector armed '%s' [%dx%d] -> '%s'\n",
                 name, n_out, n_in, calib_path);
    return true;
}

void vulcan_mtp24_unregister_weight(const void* key_ptr) noexcept {
    if (key_ptr == nullptr || g_mtp24_reg_count.load(std::memory_order_acquire) == 0) return;
    auto& r = mtp24_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    for (auto it = r.entries.begin(); it != r.entries.end(); ) {
        if (it->key_ptr == key_ptr) {
            mtp24_free_entry_locked(*it);
            it = r.entries.erase(it);
        } else {
            ++it;
        }
    }
    mtp24_refresh_bounds_locked(r);
}

void vulcan_mtp24_release_device(int device) noexcept {
    if (g_mtp24_reg_count.load(std::memory_order_acquire) == 0) return;
    auto& r = mtp24_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    mtp24_flush_calib_locked(r, device);
    for (auto it = r.entries.begin(); it != r.entries.end(); ) {
        if (it->device == device) {
            mtp24_free_entry_locked(*it);
            it = r.entries.erase(it);
        } else {
            ++it;
        }
    }
    mtp24_refresh_bounds_locked(r);
}

bool vulcan_mtp24_any_registered() noexcept {
    return g_mtp24_reg_count.load(std::memory_order_relaxed) > 0;
}

bool try_vulcan_mtp24_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                           int n_in, int n_out, int ncols, void* stream) noexcept {
    // Lock-free atomic fast-miss for trunk layers 0..39 and when STRATA_MTP_24_SPARSE==0 (hits acquire r.mu).
    if (g_mtp24_reg_count.load(std::memory_order_relaxed) == 0 || weights == nullptr ||
        x_q8_1 == nullptr || y == nullptr || n_in <= 0 || n_out <= 0 || ncols <= 0) {
        return false;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(weights);
    if (addr < g_mtp24_min_ptr.load(std::memory_order_relaxed) ||
        addr > g_mtp24_max_ptr.load(std::memory_order_relaxed)) {
        return false;
    }
    (void) ggml_type;
    Mtp24RegEntry match{};
    bool found = false;
    {
        auto& r = mtp24_reg();
        std::lock_guard<std::mutex> lk(r.mu);
        for (const auto& e : r.entries) {
            if (e.key_ptr == weights && e.n_in == n_in && e.n_out == n_out) {
                match = e;
                found = true;
                break;
            }
        }
    }
    if (!found) return false;
    switch (match.fmt) {
        case VulcanSparseFmt::kW4A8_24_K32:
            return launch_vulcan_w4a8_24_k32_mmvq(match.d_tiles, x_q8_1, y, n_out, n_in, ncols, stream);
        case VulcanSparseFmt::kInt8_24_K32:
            return launch_vulcan_int8_24_k32_mmvq(match.d_tiles, x_q8_1, y, n_out, n_in, ncols, stream);
        case VulcanSparseFmt::kInt8_24_K64:
            return launch_vulcan_int8_24_k64_mmvq(match.d_tiles, x_q8_1, y, n_out, n_in, ncols, stream);
        case VulcanSparseFmt::kCollectCalib:
            if (match.d_sum_sq != nullptr && match.d_tok_cnt != nullptr &&
                x_q8_1 != nullptr && ncols > 0 && (n_in % 32) == 0 &&
                (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) == 0u) {
                vulcan_wanda_accum_q8_1_kernel<<<static_cast<unsigned>(n_in / 32), 32, 0,
                                                 static_cast<cudaStream_t>(stream)>>>(
                    static_cast<const uint8_t*>(x_q8_1), match.d_sum_sq, match.d_tok_cnt, n_in, ncols);
                (void) cudaGetLastError();
            }
            return false;  // Pass through to upstream dense native_mmvq.
        default:
            return false;
    }
}

}  // namespace strata::agx::cuda
