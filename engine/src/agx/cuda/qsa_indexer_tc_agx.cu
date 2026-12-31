// src/agx/cuda/qsa_indexer_tc_agx.cu - QSA Sparse Indexer Tensor-Core Block Scoring
// (sm_86/sm_89 INT8 K_GRP=32 mma.m16n8k32 & sm_89 FP8 E4M3 mma.m16n8k32) + Fused
// In-Register Warp Bitonic Top-K Selection Sidecar (opt-in STRATA_QSA_INDEXER_TC, default 0).
//
// Self-contained -rdc=false CUDA TU compiled into strata_kernels:
//   - 0 B ptxas reg-spills on both Ampere sm_86 and Ada sm_89.
//   - .L2::evict_first hardware streaming policy (createpolicy.fractional.L2::evict_first.b64)
//     so 131K-262K indexer block scans never evict hot MoE / KV weights from L2 cache.
//   - 100% CUDA-Graph-capture safe (zero cudaMalloc or host sync inside capture; device-resident
//     steps[n_kv, n_bid, width] drive all bounds and early-exit paths).

#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/agx/vulcan_sparsity_qsa_s4.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

namespace strata::agx::cuda {
namespace {

constexpr int kD        = kQsaTcIdxDim;      // 128
constexpr int kH        = kQsaTcIdxHeads;    // 4
constexpr int kR        = kQsaTcIdxBlock;    // 4
constexpr int kNumGrps  = kQsaTcNumKGrps;    // 4
constexpr int kKeepK    = kQsaTcKeepK;       // 640
constexpr int kBufCap   = 256;               // Staging buffer per query in Kernel 1 (640 + 256 = 896 <= 1024)
constexpr int kMagicI   = 0x4B400000;        // 1.5 * 2^23 = 12582912.0f (bit-exact for |d| <= 516,128)
constexpr float kMagicF = 12582912.0f;
constexpr int kMaxDevs  = 32;

// =================================================================================================
// Device Bitwise, Cache-Policy, Tensor-Core MMA, and In-Register Warp Bitonic Primitives
// =================================================================================================

__device__ __forceinline__ uint32_t tc_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ bool key_gt(uint32_t oka, uint32_t iba, uint32_t okb, uint32_t ibb) {
    return (oka > okb) || (oka == okb && iba > ibb);
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_evict_first_u4(const uint4* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 r;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(policy));
    return r;
#else
    (void) policy;
    return *ptr;
#endif
}

__device__ __forceinline__ float4 ld_evict_first_f4(const float4* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 r;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(ptr), "l"(policy));
    return r;
#else
    (void) policy;
    return *ptr;
#endif
}

__device__ __forceinline__ float ld_evict_first_f1(const float* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float r;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.f32 %0, [%1], %2;"
                 : "=f"(r) : "l"(ptr), "l"(policy));
    return r;
#else
    (void) policy;
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t pack4_i8(float x0, float x1, float x2, float x3, float inv) {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x0 * inv))))));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x1 * inv))))));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x2 * inv))))));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x3 * inv))))));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint32_t pack4_e4m3_sm89(float x0, float x1, float x2, float x3, float inv) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t lo = 0u, hi = 0u;
    const float a0 = isfinite(x0) ? (x0 * inv) : 0.0f;
    const float a1 = isfinite(x1) ? (x1 * inv) : 0.0f;
    const float a2 = isfinite(x2) ? (x2 * inv) : 0.0f;
    const float a3 = isfinite(x3) ? (x3 * inv) : 0.0f;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a0), "f"(a1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(a2), "f"(a3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    (void) x0; (void) x1; (void) x2; (void) x3; (void) inv;
    return 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_addr));
#else
    (void) smem_addr;
    a0 = a1 = a2 = a3 = 0u;
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d0; (void) d1; (void) d2; (void) d3; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void mma_e4m3_m16n8k32(float& d0, float& d1, float& d2, float& d3,
                                                  uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d0; (void) d1; (void) d2; (void) d3; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// 15-stage In-Register Warp Bitonic Sort (32 lanes, 0 SMEM, 0 B ptxas reg-spills).
template <bool ASC>
__device__ __forceinline__ void warp_bitonic_sort32(uint32_t& ok, uint32_t& ib, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir_asc = (((lane & size) == 0) == ASC);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const uint32_t pok = __shfl_xor_sync(0xffffffffu, ok, stride);
            const uint32_t pib = __shfl_xor_sync(0xffffffffu, ib, stride);
            const bool i_hi = (lane & stride) != 0;
            const bool p_gt = key_gt(pok, pib, ok, ib);
            const bool m_gt = key_gt(ok, ib, pok, pib);
            const bool want_max = (i_hi == dir_asc);
            const bool do_swap = want_max ? p_gt : m_gt;
            if (do_swap) {
                ok = pok;
                ib = pib;
            }
        }
    }
}

// 5-stage In-Register Warp Bitonic Half-Cleaner (stride 16..1) for a 32-element bitonic sequence.
template <bool ASC>
__device__ __forceinline__ void warp_bitonic_merge32(uint32_t& ok, uint32_t& ib, int lane) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const uint32_t pok = __shfl_xor_sync(0xffffffffu, ok, stride);
        const uint32_t pib = __shfl_xor_sync(0xffffffffu, ib, stride);
        const bool i_hi = (lane & stride) != 0;
        const bool p_gt = key_gt(pok, pib, ok, ib);
        const bool m_gt = key_gt(ok, ib, pok, pib);
        const bool want_max = (i_hi == ASC);
        const bool do_swap = want_max ? p_gt : m_gt;
        if (do_swap) {
            ok = pok;
            ib = pib;
        }
    }
}

// In-Register Warp Bitonic Sort/Merge for packed uint32_t keys (used for ascending block_id sort).
template <bool ASC>
__device__ __forceinline__ void warp_bitonic_sort32_u32(uint32_t& v, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir_asc = (((lane & size) == 0) == ASC);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const uint32_t pv = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool i_hi = (lane & stride) != 0;
            const bool want_max = (i_hi == dir_asc);
            if (want_max ? (pv > v) : (v > pv)) v = pv;
        }
    }
}

template <bool ASC>
__device__ __forceinline__ void warp_bitonic_merge32_u32(uint32_t& v, int lane) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const uint32_t pv = __shfl_xor_sync(0xffffffffu, v, stride);
        const bool i_hi = (lane & stride) != 0;
        const bool want_max = (i_hi == ASC);
        if (want_max ? (pv > v) : (v > pv)) v = pv;
    }
}

// CTA-wide Bitonic Sort on 256 (ok, invb) elements -> ASCENDING (for forming 1024-elem bitonic sequence).
template <int NT>
__device__ __forceinline__ void cta_bitonic_sort256_asc(uint32_t* s_ok, uint32_t* s_ib, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = NT >> 5;

    // 1. Sort each 32-element block in registers (alternating ASC/DESC for size=64 bitonic pairs).
    for (int blk = warp; blk < 8; blk += kWarps) {
        const int idx = (blk << 5) + lane;
        uint32_t ok = s_ok[idx];
        uint32_t ib = s_ib[idx];
        if ((blk & 1) == 0) warp_bitonic_sort32<true>(ok, ib, lane);
        else                warp_bitonic_sort32<false>(ok, ib, lane);
        s_ok[idx] = ok;
        s_ib[idx] = ib;
    }
    __syncthreads();

    // 2. Sizes 64, 128, 256: SMEM compare-exchange for stride >= 32, then in-register warp merge32.
#pragma unroll
    for (int size = 64; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            for (int pair = tid; pair < 128; pair += NT) {
                const int block_lo = pair & (stride - 1);
                const int i = ((pair - block_lo) << 1) + block_lo;
                const int j = i + stride;
                const bool dir_asc = ((i & size) == 0);
                const uint32_t oki = s_ok[i], ibi = s_ib[i];
                const uint32_t okj = s_ok[j], ibj = s_ib[j];
                const bool do_swap = dir_asc ? key_gt(oki, ibi, okj, ibj) : key_gt(okj, ibj, oki, ibi);
                if (do_swap) {
                    s_ok[i] = okj; s_ib[i] = ibj;
                    s_ok[j] = oki; s_ib[j] = ibi;
                }
            }
            __syncthreads();
        }
        for (int blk = warp; blk < 8; blk += kWarps) {
            const int idx = (blk << 5) + lane;
            uint32_t ok = s_ok[idx];
            uint32_t ib = s_ib[idx];
            const bool dir_asc = (((blk << 5) & size) == 0);
            if (dir_asc) warp_bitonic_merge32<true>(ok, ib, lane);
            else         warp_bitonic_merge32<false>(ok, ib, lane);
            s_ok[idx] = ok;
            s_ib[idx] = ib;
        }
        __syncthreads();
    }
}

// CTA-wide 1024-Element Descending Bitonic Merge (5 SMEM stages + 5 warp-shuffle stages, 0 B ptxas reg-spills).
template <int NT>
__device__ __forceinline__ void cta_bitonic_merge1024_desc(uint32_t* s_ok, uint32_t* s_ib, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = NT >> 5;

#pragma unroll
    for (int stride = 512; stride >= 32; stride >>= 1) {
        for (int pair = tid; pair < 512; pair += NT) {
            const int block_lo = pair & (stride - 1);
            const int i = ((pair - block_lo) << 1) + block_lo;
            const int j = i + stride;
            const uint32_t oki = s_ok[i], ibi = s_ib[i];
            const uint32_t okj = s_ok[j], ibj = s_ib[j];
            if (key_gt(okj, ibj, oki, ibi)) {
                s_ok[i] = okj; s_ib[i] = ibj;
                s_ok[j] = oki; s_ib[j] = ibi;
            }
        }
        __syncthreads();
    }
    for (int blk = warp; blk < 32; blk += kWarps) {
        const int idx = (blk << 5) + lane;
        uint32_t ok = s_ok[idx];
        uint32_t ib = s_ib[idx];
        warp_bitonic_merge32<false>(ok, ib, lane);
        s_ok[idx] = ok;
        s_ib[idx] = ib;
    }
    __syncthreads();
}

// CTA-wide 1024-Element Full Descending Bitonic Sort on (ok, invb) (used after exact FP32 rescore).
template <int NT>
__device__ __forceinline__ void cta_bitonic_sort1024_desc(uint32_t* s_ok, uint32_t* s_ib, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = NT >> 5;

    for (int blk = warp; blk < 32; blk += kWarps) {
        const int idx = (blk << 5) + lane;
        uint32_t ok = s_ok[idx];
        uint32_t ib = s_ib[idx];
        if ((blk & 1) == 0) warp_bitonic_sort32<false>(ok, ib, lane);
        else                warp_bitonic_sort32<true>(ok, ib, lane);
        s_ok[idx] = ok;
        s_ib[idx] = ib;
    }
    __syncthreads();

#pragma unroll
    for (int size = 64; size <= 1024; size <<= 1) {
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            for (int pair = tid; pair < 512; pair += NT) {
                const int block_lo = pair & (stride - 1);
                const int i = ((pair - block_lo) << 1) + block_lo;
                const int j = i + stride;
                const bool dir_desc = ((i & size) == 0);
                const uint32_t oki = s_ok[i], ibi = s_ib[i];
                const uint32_t okj = s_ok[j], ibj = s_ib[j];
                const bool do_swap = dir_desc ? key_gt(okj, ibj, oki, ibi) : key_gt(oki, ibi, okj, ibj);
                if (do_swap) {
                    s_ok[i] = okj; s_ib[i] = ibj;
                    s_ok[j] = oki; s_ib[j] = ibi;
                }
            }
            __syncthreads();
        }
        for (int blk = warp; blk < 32; blk += kWarps) {
            const int idx = (blk << 5) + lane;
            uint32_t ok = s_ok[idx];
            uint32_t ib = s_ib[idx];
            const bool dir_desc = (((blk << 5) & size) == 0);
            if (dir_desc) warp_bitonic_merge32<false>(ok, ib, lane);
            else          warp_bitonic_merge32<true>(ok, ib, lane);
            s_ok[idx] = ok;
            s_ib[idx] = ib;
        }
        __syncthreads();
    }
}

// CTA-wide 1024-Element Full Ascending Bitonic Sort on uint32_t packed (block_id << 3 | take).
template <int NT>
__device__ __forceinline__ void cta_bitonic_sort1024_u32_asc(uint32_t* s_v, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = NT >> 5;

    for (int blk = warp; blk < 32; blk += kWarps) {
        const int idx = (blk << 5) + lane;
        uint32_t v = s_v[idx];
        if ((blk & 1) == 0) warp_bitonic_sort32_u32<true>(v, lane);
        else                warp_bitonic_sort32_u32<false>(v, lane);
        s_v[idx] = v;
    }
    __syncthreads();

#pragma unroll
    for (int size = 64; size <= 1024; size <<= 1) {
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            for (int pair = tid; pair < 512; pair += NT) {
                const int block_lo = pair & (stride - 1);
                const int i = ((pair - block_lo) << 1) + block_lo;
                const int j = i + stride;
                const bool dir_asc = ((i & size) == 0);
                const uint32_t vi = s_v[i], vj = s_v[j];
                if (dir_asc ? (vi > vj) : (vj > vi)) {
                    s_v[i] = vj;
                    s_v[j] = vi;
                }
            }
            __syncthreads();
        }
        for (int blk = warp; blk < 32; blk += kWarps) {
            const int idx = (blk << 5) + lane;
            uint32_t v = s_v[idx];
            const bool dir_asc = (((blk << 5) & size) == 0);
            if (dir_asc) warp_bitonic_merge32_u32<true>(v, lane);
            else         warp_bitonic_merge32_u32<false>(v, lane);
            s_v[idx] = v;
        }
        __syncthreads();
    }
}

// =================================================================================================
// 1. Incremental & Batch Pooled Key Quantization Kernels (0 SMEM, 0 B ptxas reg-spills, Capturable)
// =================================================================================================

template <bool IS_FP8>
__device__ __forceinline__ void quantize_pooled_row_warp(const float* __restrict__ pooled,
                                                         uint8_t* __restrict__ codes,
                                                         float* __restrict__ scales,
                                                         int64_t row, int lane) {
    const float4 v = reinterpret_cast<const float4*>(pooled + static_cast<size_t>(row) * kD)[lane];
    const float x0 = isfinite(v.x) ? v.x : 0.0f;
    const float x1 = isfinite(v.y) ? v.y : 0.0f;
    const float x2 = isfinite(v.z) ? v.z : 0.0f;
    const float x3 = isfinite(v.w) ? v.w : 0.0f;
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));

    if constexpr (IS_FP8) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc  = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        if (lane == 0) scales[row] = sc;
        reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(row) * kD)[lane] =
            pack4_e4m3_sm89(x0, x1, x2, x3, inv);
    } else {
        // K_GRP = 32: 8 lanes per 32-element group (lane 0..7 -> g0, 8..15 -> g1, 16..23 -> g2, 24..31 -> g3)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float sc  = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        if ((lane & 7) == 0) scales[static_cast<size_t>(row) * kNumGrps + (lane >> 3)] = sc;
        reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(row) * kD)[lane] =
            pack4_i8(x0, x1, x2, x3, inv);
    }
}

template <bool IS_FP8>
__global__ void __launch_bounds__(256)
qsa_idx_tc_quant_range_kernel(const float* __restrict__ pooled, uint8_t* __restrict__ codes,
                              float* __restrict__ scales, int64_t row_begin, int64_t row_count) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t r = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (r >= row_count) return;
    quantize_pooled_row_warp<IS_FP8>(pooled, codes, scales, row_begin + r, lane);
}

template <bool IS_FP8>
__global__ void __launch_bounds__(32)
qsa_idx_tc_quant_steps_kernel(const float* __restrict__ pooled, uint8_t* __restrict__ codes,
                              float* __restrict__ scales, const int32_t* __restrict__ pos_dev,
                              int pos_stride, int n_steps, int64_t max_cells, int64_t cap_rows) {
    const int lane = threadIdx.x & 31;
    for (int s = 0; s < n_steps; ++s) {
        const int pos = pos_dev[static_cast<size_t>(s) * pos_stride];
        if (pos >= 0 && pos < max_cells && (pos == 0 || (pos & (kR - 1)) == (kR - 1))) {
            const int64_t b = pos / kR;
            if (b < cap_rows) quantize_pooled_row_warp<IS_FP8>(pooled, codes, scales, b, lane);
        }
    }
}

struct QsaTcQuantGroupArgs {
    const float*   pooled[32]  = {};
    uint8_t*       codes[32]   = {};
    float*         scales[32]  = {};
    const int32_t* pos_ptr[32] = {};
    int            first[32]   = {};
    int            ntok[32]    = {};
    int            max_cells[32] = {};
    int            cap_rows[32]  = {};
    int            ng = 0;
};
static_assert(sizeof(QsaTcQuantGroupArgs) <= 2048, "QsaTcQuantGroupArgs fits sm_86 4KB param limit");

template <bool IS_FP8>
__global__ void __launch_bounds__(32)
qsa_idx_tc_quant_groups_kernel(QsaTcQuantGroupArgs args, const int32_t* __restrict__ shared_pos, int shared_stride) {
    const int g = static_cast<int>(blockIdx.x);
    if (g >= args.ng) return;
    const float* pooled = args.pooled[0];
    uint8_t* codes = args.codes[0];
    float* scales = args.scales[0];
    const int32_t* pos_ptr = args.pos_ptr[0];
    int first = args.first[0], ntok = args.ntok[0], max_cells = args.max_cells[0], cap_rows = args.cap_rows[0];
#pragma unroll
    for (int i = 1; i < 32; ++i) {
        if (g == i) {
            pooled = args.pooled[i]; codes = args.codes[i]; scales = args.scales[i];
            pos_ptr = args.pos_ptr[i]; first = args.first[i]; ntok = args.ntok[i];
            max_cells = args.max_cells[i]; cap_rows = args.cap_rows[i];
        }
    }
    if (pooled == nullptr || codes == nullptr || scales == nullptr) return;
    const int32_t* gpos = (pos_ptr != nullptr) ? pos_ptr : (shared_pos + static_cast<size_t>(first) * shared_stride);
    const int gstride = (pos_ptr != nullptr) ? 1 : shared_stride;
    const int lane = threadIdx.x & 31;
    for (int s = 0; s < ntok; ++s) {
        const int pos = gpos[static_cast<size_t>(s) * gstride];
        if (pos >= 0 && pos < max_cells && (pos == 0 || (pos & (kR - 1)) == (kR - 1))) {
            const int64_t b = pos / kR;
            if (b < cap_rows) quantize_pooled_row_warp<IS_FP8>(pooled, codes, scales, b, lane);
        }
    }
}

// =================================================================================================
// 2. Kernel 1: Streaming TC Block Scoring (.L2::evict_first) + Fused In-Register Warp Bitonic Top-K
// =================================================================================================
//
// Orientation B:
//   A = 16 Key Blocks x 32 K-elements (loaded via ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32
//       into 2 KiB/warp XOR-swizzled SMEM -> ldmatrix.sync.aligned.m8n8.x4.shared.b16).
//   B = 8 Columns (2 Queries x 4 Indexer Heads) x 32 K-elements, quantized on-chip once into
//       8 persistent registers/thread (b_reg[4][2]) for the entire 131K-262K scan.
//   2x M=16 tiles = 32 blocks/warp mapped 1-per-lane directly in registers -> fast threshold reject
//   -> 15-stage In-Register Warp Bitonic Sort -> 1024-Element CTA Bitonic Merge into Top-576.

union QsaTcSmemStage {
    // Active during MMA: 4 warps x 16 rows x 128 B = 8,192 B (16B-aligned XOR-swizzled).
    uint8_t  a_tile[4][16][kD];
    // Active during Bitonic Merge: 1024 x 8 B = 8,192 B (zero extra SMEM).
    struct {
        uint32_t ok[1024];
        uint32_t ib[1024];
    } work;
};
static_assert(sizeof(QsaTcSmemStage) == 8192, "QsaTcSmemStage exact 8 KiB union");

template <bool IS_FP8>
__global__ void __launch_bounds__(128, 4)
qsa_idx_tc_score_bitonic_kernel(QsaTcPairDesc desc,
                                const float* __restrict__ q_idx,
                                const int32_t* __restrict__ steps,
                                int64_t max_blocks,
                                uint32_t* __restrict__ cand_ok,
                                uint32_t* __restrict__ cand_ib,
                                int32_t* __restrict__ cand_cnt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 890)
    if constexpr (IS_FP8) return;  // sm_86 routes to INT8 TC at host dispatch; zero traps/spills on sm_86
#endif
    __shared__ __align__(16) QsaTcSmemStage s_stage;                 //  8,192 B (union A-tile / merge work)
    __shared__ uint32_t s_top_ok[2][kKeepK];                         //  4,608 B
    __shared__ uint32_t s_top_ib[2][kKeepK];                         //  4,608 B
    __shared__ uint32_t s_buf_ok[2][kBufCap];                        //  2,048 B
    __shared__ uint32_t s_buf_ib[2][kBufCap];                        //  2,048 B
    __shared__ int32_t  s_buf_cnt[2];                                //      8 B
    __shared__ int32_t  s_nkv[2], s_nbid[2], s_width[2];             //     24 B
    __shared__ float    s_qsc[8][4];                                 //    128 B (per-head K_GRP=32 query scales)
    // Total static SMEM = 21,664 B (~21.1 KiB -> 4 CTAs/SM on both sm_86 and sm_89)

    const int pair_idx = static_cast<int>(blockIdx.y);
    if (pair_idx >= desc.n_pairs) return;

    // Unrolled constant-memory select (prevents local-memory stack copy on sm_86)
    const uint8_t* k_codes = desc.codes[0];
    const float*   k_scales = desc.scales[0];
    int q0 = desc.q0[0];
    int q1 = desc.q1[0];
#pragma unroll
    for (int i = 1; i < kQsaTcMaxPairs; ++i) {
        if (pair_idx == i) {
            k_codes  = desc.codes[i];
            k_scales = desc.scales[i];
            q0       = desc.q0[i];
            q1       = desc.q1[i];
        }
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int tig  = lane & 3;    // 0..3
    const int gx   = static_cast<int>(blockIdx.x);
    const int G_x  = static_cast<int>(gridDim.x);

    if (tid == 0) {
        s_nkv[0]   = steps[static_cast<int64_t>(q0) * kQsaTcIdxBlock + strata::kernels::kStepNKv];
        s_nbid[0]  = steps[static_cast<int64_t>(q0) * kQsaTcIdxBlock + strata::kernels::kStepNBid];
        s_width[0] = steps[static_cast<int64_t>(q0) * kQsaTcIdxBlock + strata::kernels::kStepWidth];
        if (q1 >= 0) {
            s_nkv[1]   = steps[static_cast<int64_t>(q1) * kQsaTcIdxBlock + strata::kernels::kStepNKv];
            s_nbid[1]  = steps[static_cast<int64_t>(q1) * kQsaTcIdxBlock + strata::kernels::kStepNBid];
            s_width[1] = steps[static_cast<int64_t>(q1) * kQsaTcIdxBlock + strata::kernels::kStepWidth];
        } else {
            s_nkv[1] = 0; s_nbid[1] = 0; s_width[1] = 0;
        }
        s_buf_cnt[0] = 0;
        s_buf_cnt[1] = 0;
    }
    __syncthreads();

    const int nbid0 = (s_nkv[0] > s_width[0] && s_nbid[0] > 0) ? min(s_nbid[0], static_cast<int>(max_blocks)) : 0;
    const int nbid1 = (q1 >= 0 && s_nkv[1] > s_width[1] && s_nbid[1] > 0) ? min(s_nbid[1], static_cast<int>(max_blocks)) : 0;
    const int top_nbid = max(nbid0, nbid1);

    // CTA early exit inside captured graphs when context is short or n_kv <= width.
    if (top_nbid <= gx * 128) {
        if (tid == 0) {
            cand_cnt[static_cast<size_t>(q0) * G_x + gx] = 0;
            if (q1 >= 0) cand_cnt[static_cast<size_t>(q1) * G_x + gx] = 0;
        }
        return;
    }

    // Initialize Top-576 arrays to empty sentinel (0, 0).
    for (int i = tid; i < kKeepK; i += 128) {
        s_top_ok[0][i] = 0u; s_top_ib[0][i] = 0u;
        s_top_ok[1][i] = 0u; s_top_ib[1][i] = 0u;
    }
    __syncthreads();

    // ---- On-chip Query Quantization directly into persistent MMA B-registers (0 SMEM) ----
    // Matrix B has N = 8 columns: gid 0..3 = (q0, h=0..3), gid 4..7 = (q1, h=0..3).
    // For each K=32 slice ks in 0..3, the 4 lanes sharing `gid` (tig = 0..3) cover all 32 elems.
    const int my_q = (gid < 4) ? q0 : q1;
    const int my_h = gid & 3;
    const float* q_row = (my_q >= 0) ? (q_idx + (static_cast<size_t>(my_q) * kH + my_h) * kD) : nullptr;

    uint32_t b_reg0_0 = 0u, b_reg0_1 = 0u;
    uint32_t b_reg1_0 = 0u, b_reg1_1 = 0u;
    uint32_t b_reg2_0 = 0u, b_reg2_1 = 0u;
    uint32_t b_reg3_0 = 0u, b_reg3_1 = 0u;
    float sq0_fp8 = 0.0f, sq1_fp8 = 0.0f;

    if constexpr (IS_FP8) {
        // Per-head FP8 E4M3 scale across K = 128 (2 fast L1-cached passes over 8 floats/thread).
        float amax = 0.0f;
        if (q_row != nullptr) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const float4 v0 = *reinterpret_cast<const float4*>(q_row + ks * 32 + tig * 4);
                const float4 v1 = *reinterpret_cast<const float4*>(q_row + ks * 32 + 16 + tig * 4);
                if (isfinite(v0.x)) amax = fmaxf(amax, fabsf(v0.x));
                if (isfinite(v0.y)) amax = fmaxf(amax, fabsf(v0.y));
                if (isfinite(v0.z)) amax = fmaxf(amax, fabsf(v0.z));
                if (isfinite(v0.w)) amax = fmaxf(amax, fabsf(v0.w));
                if (isfinite(v1.x)) amax = fmaxf(amax, fabsf(v1.x));
                if (isfinite(v1.y)) amax = fmaxf(amax, fabsf(v1.y));
                if (isfinite(v1.z)) amax = fmaxf(amax, fabsf(v1.z));
                if (isfinite(v1.w)) amax = fmaxf(amax, fabsf(v1.w));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float qsc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        sq0_fp8 = __shfl_sync(0xffffffffu, qsc, (2 * tig) * 4);
        sq1_fp8 = __shfl_sync(0xffffffffu, qsc, (2 * tig + 1) * 4);
        if (q_row != nullptr) {
            auto load_pack_fp8 = [&](int ks, uint32_t& r0, uint32_t& r1) {
                const float4 v0 = *reinterpret_cast<const float4*>(q_row + ks * 32 + tig * 4);
                const float4 v1 = *reinterpret_cast<const float4*>(q_row + ks * 32 + 16 + tig * 4);
                r0 = pack4_e4m3_sm89(v0.x, v0.y, v0.z, v0.w, inv);
                r1 = pack4_e4m3_sm89(v1.x, v1.y, v1.z, v1.w, inv);
            };
            load_pack_fp8(0, b_reg0_0, b_reg0_1);
            load_pack_fp8(1, b_reg1_0, b_reg1_1);
            load_pack_fp8(2, b_reg2_0, b_reg2_1);
            load_pack_fp8(3, b_reg3_0, b_reg3_1);
        }
    } else {
        // K_GRP = 32 symmetric INT8 query quantization directly into b_reg & 128 B s_qsc SMEM.
        auto load_pack_i8 = [&](int ks, uint32_t& r0, uint32_t& r1) {
            float amax = 0.0f;
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q_row != nullptr) {
                v0 = *reinterpret_cast<const float4*>(q_row + ks * 32 + tig * 4);
                v1 = *reinterpret_cast<const float4*>(q_row + ks * 32 + 16 + tig * 4);
                if (!isfinite(v0.x)) v0.x = 0.f; if (!isfinite(v0.y)) v0.y = 0.f;
                if (!isfinite(v0.z)) v0.z = 0.f; if (!isfinite(v0.w)) v0.w = 0.f;
                if (!isfinite(v1.x)) v1.x = 0.f; if (!isfinite(v1.y)) v1.y = 0.f;
                if (!isfinite(v1.z)) v1.z = 0.f; if (!isfinite(v1.w)) v1.w = 0.f;
                amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float qsc = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            r0 = pack4_i8(v0.x, v0.y, v0.z, v0.w, inv);
            r1 = pack4_i8(v1.x, v1.y, v1.z, v1.w, inv);
            if (warp == 0 && tig == 0) s_qsc[gid][ks] = qsc;
        };
        load_pack_i8(0, b_reg0_0, b_reg0_1);
        load_pack_i8(1, b_reg1_0, b_reg1_1);
        load_pack_i8(2, b_reg2_0, b_reg2_1);
        load_pack_i8(3, b_reg3_0, b_reg3_1);
        __syncthreads();
    }

    const uint64_t l2_pol = make_evict_first_policy();
    const uint32_t warp_smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_stage.a_tile[warp][0][0]));
    const int ld_r0 = lane >> 3;   // 0..3 (8 lanes read one full 128-byte block row coalesced)
    const int ld_c  = lane & 7;    // 0..7 (chunk16 index)
    const int ldm_row = lane & 15; // 0..15 for ldmatrix.x4
    const int ldm_half = lane >> 4; // 0 or 1

    // Helper: flush s_buf[qi] into sorted s_top[qi][0..575] using 1024-elem CTA Bitonic Merge.
    auto flush_query_buf = [&](int qi) {
        const int cnt = min(s_buf_cnt[qi], kBufCap);
        if (cnt <= 0) return;
        for (int i = tid; i < kBufCap; i += 128) {
            if (i >= cnt) {
                s_buf_ok[qi][i] = 0u;
                s_buf_ib[qi][i] = 0u;
            }
        }
        __syncthreads();
        cta_bitonic_sort256_asc<128>(s_buf_ok[qi], s_buf_ib[qi], tid);
        for (int i = tid; i < 1024; i += 128) {
            if (i < kKeepK) {
                s_stage.work.ok[i] = s_top_ok[qi][i];
                s_stage.work.ib[i] = s_top_ib[qi][i];
            } else if (i < 768) {
                s_stage.work.ok[i] = 0u;
                s_stage.work.ib[i] = 0u;
            } else {
                s_stage.work.ok[i] = s_buf_ok[qi][i - 768];
                s_stage.work.ib[i] = s_buf_ib[qi][i - 768];
            }
        }
        __syncthreads();
        cta_bitonic_merge1024_desc<128>(s_stage.work.ok, s_stage.work.ib, tid);
        for (int i = tid; i < kKeepK; i += 128) {
            s_top_ok[qi][i] = s_stage.work.ok[i];
            s_top_ib[qi][i] = s_stage.work.ib[i];
        }
        if (tid == 0) s_buf_cnt[qi] = 0;
        __syncthreads();
    };

    // Helper: score one 16-block tile [b_tile, b_tile + 16) via TC MMA + .L2::evict_first.
    auto score_tile16 = [&](int b_tile, float& s_row0_out, float& s_row1_out) {
        // 1. Coalesced 128-bit streaming load (4 cache lines per iteration x 4 = 16 blocks = 2 KiB/warp)
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int row = (p << 2) + ld_r0;
            const int gb  = b_tile + row;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gb < top_nbid) {
                v = ld_evict_first_u4(
                    reinterpret_cast<const uint4*>(k_codes + static_cast<size_t>(gb) * kD) + ld_c, l2_pol);
            }
            const int sw_c = ld_c ^ (row & 7);
            *reinterpret_cast<uint4*>(&s_stage.a_tile[warp][row][sw_c << 4]) = v;
        }
        __syncwarp();

        const int gb0 = b_tile + gid;
        const int gb1 = b_tile + gid + 8;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if constexpr (IS_FP8) {
            const float sk0 = (gb0 < top_nbid) ? ld_evict_first_f1(k_scales + gb0, l2_pol) : 0.0f;
            const float sk1 = (gb1 < top_nbid) ? ld_evict_first_f1(k_scales + gb1, l2_pol) : 0.0f;
            uint32_t a0, a1, a2, a3;
            auto step_fp8 = [&](int ks, uint32_t br0, uint32_t br1) {
                const int c16 = (ks << 1) | ldm_half;
                const int sw_c = c16 ^ (ldm_row & 7);
                ldmatrix_x4(a0, a1, a2, a3, warp_smem_base + static_cast<uint32_t>((ldm_row << 7) | (sw_c << 4)));
                mma_e4m3_m16n8k32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, br0, br1);
            };
            step_fp8(0, b_reg0_0, b_reg0_1);
            step_fp8(1, b_reg1_0, b_reg1_1);
            step_fp8(2, b_reg2_0, b_reg2_1);
            step_fp8(3, b_reg3_0, b_reg3_1);
            acc0 *= (sk0 * sq0_fp8);
            acc1 *= (sk0 * sq1_fp8);
            acc2 *= (sk1 * sq0_fp8);
            acc3 *= (sk1 * sq1_fp8);
        } else {
            const float4 sk0 = (gb0 < top_nbid)
                ? ld_evict_first_f4(reinterpret_cast<const float4*>(k_scales) + gb0, l2_pol)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 sk1 = (gb1 < top_nbid)
                ? ld_evict_first_f4(reinterpret_cast<const float4*>(k_scales) + gb1, l2_pol)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            const int c0 = tig << 1;
            const int c1 = c0 | 1;
            uint32_t a0, a1, a2, a3;
            auto step_i8 = [&](int ks, uint32_t br0, uint32_t br1, float sk0_g, float sk1_g) {
                const int c16 = (ks << 1) | ldm_half;
                const int sw_c = c16 ^ (ldm_row & 7);
                ldmatrix_x4(a0, a1, a2, a3, warp_smem_base + static_cast<uint32_t>((ldm_row << 7) | (sw_c << 4)));
                int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, br0, br1);
                const float sq0_g = s_qsc[c0][ks];
                const float sq1_g = s_qsc[c1][ks];
                const float f0 = __int_as_float(d0) - kMagicF;
                const float f1 = __int_as_float(d1) - kMagicF;
                const float f2 = __int_as_float(d2) - kMagicF;
                const float f3 = __int_as_float(d3) - kMagicF;
                acc0 = fmaf(f0, sk0_g * sq0_g, acc0);
                acc1 = fmaf(f1, sk0_g * sq1_g, acc1);
                acc2 = fmaf(f2, sk1_g * sq0_g, acc2);
                acc3 = fmaf(f3, sk1_g * sq1_g, acc3);
            };
            step_i8(0, b_reg0_0, b_reg0_1, sk0.x, sk1.x);
            step_i8(1, b_reg1_0, b_reg1_1, sk0.y, sk1.y);
            step_i8(2, b_reg2_0, b_reg2_1, sk0.z, sk1.z);
            step_i8(3, b_reg3_0, b_reg3_1, sk0.w, sk1.w);
        }

        // Per-head ReLU + single-shuffle 4-head sum (tig=0,1 -> q0; tig=2,3 -> q1)
        const float r0 = fmaxf(acc0, 0.0f) + fmaxf(acc1, 0.0f);
        const float r1 = fmaxf(acc2, 0.0f) + fmaxf(acc3, 0.0f);
        s_row0_out = r0 + __shfl_xor_sync(0xffffffffu, r0, 1);
        s_row1_out = r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
    };

    // ---- Main Streaming Loop over 131K-262K Blocks (128 blocks/CTA/iter = 32 blocks/warp) ----
    const int cta_stride = G_x * 128;
    for (int cta_b = gx * 128; cta_b < top_nbid; cta_b += cta_stride) {
        const int b_base = cta_b + (warp << 5);
        float t0_r0 = 0.0f, t0_r1 = 0.0f, t1_r0 = 0.0f, t1_r1 = 0.0f;
#pragma unroll 1
        for (int tb = 0; tb < 2; ++tb) {
            float r0 = 0.0f, r1 = 0.0f;
            score_tile16(b_base + (tb << 4), r0, r1);
            if (tb == 0) { t0_r0 = r0; t0_r1 = r1; }
            else         { t1_r0 = r0; t1_r1 = r1; }
        }

        // Map all 32 blocks 1-per-lane in registers across lanes 0..31 for BOTH q0 and q1.
        const float q0_t0    = (tig == 0) ? t0_r0 : t0_r1;
        const float q1_t0    = (tig == 2) ? t0_r0 : t0_r1;
        const float q1_t0_lo = __shfl_xor_sync(0xffffffffu, q1_t0, 2);

        const float q0_t1    = (tig == 0) ? t1_r0 : t1_r1;
        const float q1_t1    = (tig == 2) ? t1_r0 : t1_r1;
        const float q0_t1_hi = __shfl_xor_sync(0xffffffffu, q0_t1, 2);

        const float sc_q0 = (tig < 2) ? q0_t0 : q0_t1_hi;
        const float sc_q1 = (tig < 2) ? q1_t0_lo : q1_t1;
        const int   my_blk = b_base + gid + (tig << 3);

        // ---- Fused In-Register Warp Bitonic Top-K Pre-Filter & Push ----
        auto push_warp_candidates = [&](int qi, float sc, int q_nbid) {
            const uint32_t th_ok = s_top_ok[qi][kKeepK - 1];
            const uint32_t th_ib = s_top_ib[qi][kKeepK - 1];
            uint32_t my_ok = 0u, my_ib = 0u;
            bool pass = false;
            if (my_blk < q_nbid) {
                const float clean = isfinite(sc) ? sc : 0.0f;
                my_ok = tc_order_key(clean);
                my_ib = ~static_cast<uint32_t>(my_blk);
                pass  = key_gt(my_ok, my_ib, th_ok, th_ib);
            }
            const unsigned mask = __ballot_sync(0xffffffffu, pass);
            if (mask != 0u) {
                if (!pass) { my_ok = 0u; my_ib = 0u; }
                // 15-stage In-Register Warp Bitonic Sort puts all surviving items in lanes 0..cnt-1.
                warp_bitonic_sort32<false>(my_ok, my_ib, lane);
                const int cnt = __popc(mask);
                int dst_base = 0;
                if (lane == 0) dst_base = atomicAdd(&s_buf_cnt[qi], cnt);
                dst_base = __shfl_sync(0xffffffffu, dst_base, 0);
                if (lane < cnt && dst_base + lane < kBufCap) {
                    s_buf_ok[qi][dst_base + lane] = my_ok;
                    s_buf_ib[qi][dst_base + lane] = my_ib;
                }
            }
        };

        if (nbid0 > 0) push_warp_candidates(0, sc_q0, nbid0);
        if (nbid1 > 0) push_warp_candidates(1, sc_q1, nbid1);
        __syncthreads();

        const bool is_last = (cta_b + cta_stride >= top_nbid);
#pragma unroll 1
        for (int qi = 0; qi < 2; ++qi) {
            if (s_buf_cnt[qi] >= (is_last ? 1 : 128)) flush_query_buf(qi);
        }
    }

    // Write ONLY surviving Top-<=576 per-CTA candidates to compact L2-resident staging.
    auto emit_cta_top = [&](int qi, int q_global, int q_nbid) {
        if (q_global < 0) return;
        const size_t base = (static_cast<size_t>(q_global) * G_x + gx) * kKeepK;
        if (q_nbid <= 0) {
            if (tid == 0) cand_cnt[static_cast<size_t>(q_global) * G_x + gx] = 0;
            return;
        }
        int valid = 0;
        for (int i = tid; i < kKeepK; i += 128) {
            const uint32_t ok = s_top_ok[qi][i];
            const uint32_t ib = s_top_ib[qi][i];
            cand_ok[base + i] = ok;
            cand_ib[base + i] = ib;
            if ((ok | ib) != 0u) ++valid;
        }
        // Warp + CTA reduction for exact valid count written by this CTA
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) valid += __shfl_xor_sync(0xffffffffu, valid, o);
        __syncthreads();
        if (tid == 0) s_buf_cnt[qi] = 0;
        __syncthreads();
        if (lane == 0) atomicAdd(&s_buf_cnt[qi], valid);
        __syncthreads();
        if (tid == 0) cand_cnt[static_cast<size_t>(q_global) * G_x + gx] = s_buf_cnt[qi];
    };

    emit_cta_top(0, q0, nbid0);
    emit_cta_top(1, q1, nbid1);
}

// =================================================================================================
// 3. Kernel 2: Multi-CTA Bitonic Merge + Optional Exact FP32 Top-576 Rescore + Ascending Cell Emit
// =================================================================================================

template <bool EXACT_RESCORE>
__global__ void __launch_bounds__(256, 2)
qsa_idx_tc_merge_emit_kernel(QsaTcPairDesc desc,
                             const float* __restrict__ q_idx,
                             const int32_t* __restrict__ steps,
                             int64_t cap,
                             int G_x,
                             const uint32_t* __restrict__ cand_ok,
                             const uint32_t* __restrict__ cand_ib,
                             const int32_t* __restrict__ cand_cnt,
                             int32_t* __restrict__ ids) {
    __shared__ uint32_t s_top_ok[kKeepK];              //  2,304 B
    __shared__ uint32_t s_top_ib[kKeepK];              //  2,304 B
    __shared__ uint32_t s_buf_ok[kBufCap];             //  1,024 B
    __shared__ uint32_t s_buf_ib[kBufCap];             //  1,024 B
    __shared__ uint32_t s_work_ok[1024];               //  4,096 B
    __shared__ uint32_t s_work_ib[1024];               //  4,096 B
    __shared__ __align__(16) float s_q[kH * kD];       //  2,048 B
    __shared__ float s_tail_score;
    __shared__ int32_t s_n_sel;
    __shared__ int32_t s_take_pref[1024];              //  4,096 B
    // Total static SMEM = ~21.0 KiB -> 4 CTAs/SM on both sm_86 and sm_89.

    const int qi  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int32_t* st = steps + static_cast<int64_t>(qi) * strata::kernels::kStepCount;
    const int n_kv  = st[strata::kernels::kStepNKv];
    const int n_bid = st[strata::kernels::kStepNBid];
    const int width = st[strata::kernels::kStepWidth];
    int32_t* out = ids + static_cast<int64_t>(qi) * cap;

    // Fast identity path when n_kv <= width (<= 2051 cells): bit-identical to block_topk_kernel.
    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    // Resolve owning slot's (pooled_fp32, dead) via unrolled constant-memory select (0 B ptxas reg-spills).
    const float* pooled_fp32 = nullptr;
    const float* dead_fp32   = nullptr;
#pragma unroll
    for (int p = 0; p < kQsaTcMaxPairs; ++p) {
        if (p < desc.n_pairs && (desc.q0[p] == qi || desc.q1[p] == qi)) {
            pooled_fp32 = desc.pooled_fp32[p];
            dead_fp32   = desc.dead[p];
        }
    }

    // Load query q_idx[qi] into SMEM for exact tail scoring and optional exact FP32 top-576 rescore.
    const float* q_src = q_idx + static_cast<size_t>(qi) * kH * kD;
    for (int i = tid; i < kH * kD; i += 256) s_q[i] = q_src[i];

    // Initialize s_top from CTA 0's sorted list (or zeros if empty).
    const int c0 = cand_cnt[static_cast<size_t>(qi) * G_x];
    const size_t base0 = static_cast<size_t>(qi) * G_x * kKeepK;
    for (int i = tid; i < kKeepK; i += 256) {
        if (i < c0) {
            s_top_ok[i] = cand_ok[base0 + i];
            s_top_ib[i] = cand_ib[base0 + i];
        } else {
            s_top_ok[i] = 0u;
            s_top_ib[i] = 0u;
        }
    }
    __syncthreads();

    auto merge_buf_into_top = [&](int cnt) {
        if (cnt <= 0) return;
        for (int i = tid; i < kBufCap; i += 256) {
            if (i >= cnt) { s_buf_ok[i] = 0u; s_buf_ib[i] = 0u; }
        }
        __syncthreads();
        cta_bitonic_sort256_asc<256>(s_buf_ok, s_buf_ib, tid);
        for (int i = tid; i < 1024; i += 256) {
            if (i < kKeepK) {
                s_work_ok[i] = s_top_ok[i];
                s_work_ib[i] = s_top_ib[i];
            } else if (i < 768) {
                s_work_ok[i] = 0u;
                s_work_ib[i] = 0u;
            } else {
                s_work_ok[i] = s_buf_ok[i - 768];
                s_work_ib[i] = s_buf_ib[i - 768];
            }
        }
        __syncthreads();
        cta_bitonic_merge1024_desc<256>(s_work_ok, s_work_ib, tid);
        for (int i = tid; i < kKeepK; i += 256) {
            s_top_ok[i] = s_work_ok[i];
            s_top_ib[i] = s_work_ib[i];
        }
        __syncthreads();
    };

    // Threshold-pruned streaming merge across remaining CTAs gx = 1 .. G_x - 1.
    // Each CTA's list is sorted descending, so we stop scanning gx as soon as item <= s_top[575].
    int mcnt = 0;
    for (int gx = 1; gx < G_x; ++gx) {
        const int cg = cand_cnt[static_cast<size_t>(qi) * G_x + gx];
        if (cg <= 0) continue;
        const size_t baseg = (static_cast<size_t>(qi) * G_x + gx) * kKeepK;
        const uint32_t th_ok = s_top_ok[kKeepK - 1];
        const uint32_t th_ib = s_top_ib[kKeepK - 1];
        // Quick skip if even CTA gx's #1 element cannot beat global 576th.
        const uint32_t top0_ok = cand_ok[baseg];
        const uint32_t top0_ib = cand_ib[baseg];
        if (!key_gt(top0_ok, top0_ib, th_ok, th_ib)) continue;

        // Stream chunks of up to 256 from CTA gx until hitting threshold.
        for (int off = 0; off < cg; off += 256) {
            const int idx = off + tid;
            bool pass = false;
            uint32_t ok = 0u, ib = 0u;
            if (idx < cg) {
                ok = cand_ok[baseg + idx];
                ib = cand_ib[baseg + idx];
                pass = key_gt(ok, ib, s_top_ok[kKeepK - 1], s_top_ib[kKeepK - 1]);
            }
            // Count passing items in this 256-item chunk (since sorted desc, passing items are a prefix [0..chunk_pass))
            // Use block-wide ballot/sum of pass flags.
            const unsigned pm = __ballot_sync(0xffffffffu, pass);
            const int wpass = __popc(pm);
            if (lane == 0) s_take_pref[warp] = wpass;
            __syncthreads();
            int chunk_pass = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) chunk_pass += s_take_pref[w];
            __syncthreads();
            if (chunk_pass == 0) break;

            // If mcnt + chunk_pass > 256, flush current s_buf first, then fill.
            if (mcnt + chunk_pass > kBufCap) {
                merge_buf_into_top(mcnt);
                mcnt = 0;
                // Re-check against tightened threshold
                if (idx < cg) pass = key_gt(ok, ib, s_top_ok[kKeepK - 1], s_top_ib[kKeepK - 1]);
                const int wp2 = __popc(__ballot_sync(0xffffffffu, pass));
                if (lane == 0) s_take_pref[warp] = wp2;
                __syncthreads();
                chunk_pass = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) chunk_pass += s_take_pref[w];
                __syncthreads();
                if (chunk_pass == 0) break;
            }
            if (pass && tid < chunk_pass) {
                s_buf_ok[mcnt + tid] = ok;
                s_buf_ib[mcnt + tid] = ib;
            }
            mcnt += chunk_pass;
            __syncthreads();
            if (mcnt >= kBufCap) {
                merge_buf_into_top(mcnt);
                mcnt = 0;
            }
            if (chunk_pass < 256) break;
        }
    }
    if (mcnt > 0) merge_buf_into_top(mcnt);

    // ---- Optional Exact FP32 Top-576 Candidate Rescore (0-ULP bit-identical to block_scores_kernel) ----
    if constexpr (EXACT_RESCORE) {
        if (pooled_fp32 != nullptr) {
            for (int i = tid; i < 1024; i += 256) {
                s_work_ok[i] = 0u;
                s_work_ib[i] = 0u;
            }
            __syncthreads();
            for (int i = warp; i < kKeepK; i += 8) {
                const uint32_t ok = s_top_ok[i];
                const uint32_t ib = s_top_ib[i];
                if ((ok | ib) != 0u) {
                    const int32_t b = static_cast<int32_t>(~ib);
                    const float4 k4 = reinterpret_cast<const float4*>(pooled_fp32 + static_cast<size_t>(b) * kD)[lane];
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < kH; ++h) {
                        const float4 q4 = reinterpret_cast<const float4*>(s_q + h * kD)[lane];
                        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                        score += (d > 0.0f) ? d : 0.0f;
                    }
                    if (lane == 0) {
                        s_work_ok[i] = tc_order_key(score);
                        s_work_ib[i] = ib;
                    }
                }
            }
            __syncthreads();
            cta_bitonic_sort1024_desc<256>(s_work_ok, s_work_ib, tid);
            for (int i = tid; i < kKeepK; i += 256) {
                s_top_ok[i] = s_work_ok[i];
                s_top_ib[i] = s_work_ib[i];
            }
            __syncthreads();
        }
    }

    // ---- Exact Incomplete Tail Block (b = n_bid, +1e9f when w_tail > 0) ----
    const int w_tail = n_kv - n_bid * kR;
    if (w_tail > 0 && warp == 0 && dead_fp32 != nullptr) {
        const float4 k4 = reinterpret_cast<const float4*>(dead_fp32)[lane];
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < kH; ++h) {
            const float4 q4 = reinterpret_cast<const float4*>(s_q + h * kD)[lane];
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            score += (d > 0.0f) ? d : 0.0f;
        }
        if (lane == 0) s_tail_score = score + 1e9f;
    }
    __syncthreads();

    // ---- Cell-Weighted Cutoff -> Pack (block_id << 3 | take) -> Ascending 1024-Elem Bitonic Sort ----
    for (int i = tid; i < 1024; i += 256) s_work_ok[i] = 0xFFFFFFFFu;
    __syncthreads();

    if (tid == 0) {
        const uint32_t tail_ok = (w_tail > 0) ? tc_order_key(s_tail_score) : 0u;
        const uint32_t tail_ib = (w_tail > 0) ? ~static_cast<uint32_t>(n_bid) : 0u;
        bool tail_used = (w_tail <= 0);
        int rem = width;
        int n_sel = 0;
        int idx = 0;
        while (rem > 0 && (idx < kKeepK || !tail_used)) {
            bool pick_tail = false;
            if (!tail_used) {
                if (idx >= kKeepK || (s_top_ok[idx] | s_top_ib[idx]) == 0u) {
                    pick_tail = true;
                } else {
                    pick_tail = key_gt(tail_ok, tail_ib, s_top_ok[idx], s_top_ib[idx]);
                }
            }
            if (pick_tail) {
                const int take = (rem < w_tail) ? rem : w_tail;
                s_work_ok[n_sel++] = (static_cast<uint32_t>(n_bid) << 3) | static_cast<uint32_t>(take);
                rem -= take;
                tail_used = true;
            } else {
                const uint32_t ok = s_top_ok[idx];
                const uint32_t ib = s_top_ib[idx];
                ++idx;
                if ((ok | ib) == 0u) break;
                const int32_t b = static_cast<int32_t>(~ib);
                const int take = (rem < kR) ? rem : kR;
                s_work_ok[n_sel++] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(take);
                rem -= take;
            }
        }
        s_n_sel = n_sel;
    }
    __syncthreads();

    // Sort selected blocks strictly in ASCENDING block_id order via 1024-element Bitonic Sort.
    cta_bitonic_sort1024_u32_asc<256>(s_work_ok, tid);

    // Compute exact output offsets and emit cells [0 .. width-1] in parallel.
    const int n_sel = s_n_sel;
    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < n_sel; ++i) {
            s_take_pref[i] = acc;
            acc += static_cast<int>(s_work_ok[i] & 7u);
        }
    }
    __syncthreads();

    for (int i = tid; i < n_sel; i += 256) {
        const uint32_t packed = s_work_ok[i];
        const int32_t b = static_cast<int32_t>(packed >> 3);
        const int take  = static_cast<int>(packed & 7u);
        const int off   = s_take_pref[i];
        for (int c = 0; c < take; ++c) {
            out[off + c] = b * kR + c;
        }
    }
}

// =================================================================================================
// 4. Sidecar Shadow Registry, Per-Device Scratch Pool, and CUDA-Graph-Safe Host Dispatch
// =================================================================================================

struct ShadowEntry {
    const float* pooled_fp32 = nullptr;
    uint8_t*     codes       = nullptr;
    float*       scales      = nullptr;
    int64_t      cap_rows    = 0;
    int          device      = -1;
    bool         is_fp8      = false;
};

struct DevScratch {
    uint32_t* cand_ok   = nullptr;
    uint32_t* cand_ib   = nullptr;
    int32_t*  cand_cnt  = nullptr;
    int64_t   nq_cap    = 0;
    int       cc        = 0;
};

struct QsaTcRegistry {
    std::mutex mu;
    std::vector<ShadowEntry> shadows;
    DevScratch scratch[kMaxDevs]{};
};

QsaTcRegistry& registry() {
    static QsaTcRegistry* r = new QsaTcRegistry();
    return *r;
}

inline bool ptr_aligned16(const void* p) noexcept {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

bool stream_is_capturing(cudaStream_t st) noexcept {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess) {
        return cap_st != cudaStreamCaptureStatusNone;
    }
    (void) cudaGetLastError();
    return true;  // Fail closed on capture query error.
}

int query_device_cc(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return 0;
    static std::mutex cc_mu;
    static std::atomic<int> cc_dev[kMaxDevs]{};
    int cc = cc_dev[dev].load(std::memory_order_acquire);
    if (cc > 0) return cc;
    std::lock_guard<std::mutex> lk(cc_mu);
    cc = cc_dev[dev].load(std::memory_order_relaxed);
    if (cc > 0) return cc;
    ScopedCaptureRelaxed relax;
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        cc = maj * 10 + min;
        cc_dev[dev].store(cc, std::memory_order_release);
    } else {
        (void) cudaGetLastError();
    }
    return cc;
}

bool use_fp8_for_device(int dev) noexcept {
    const int mode = qsa_indexer_tc_mode();
    if (mode != kQsaTcFp8Exact && mode != kQsaTcFp8Fast) return false;
    return query_device_cc(dev) >= 89;
}

bool use_exact_rescore() noexcept {
    const int mode = qsa_indexer_tc_mode();
    return mode == kQsaTcInt8Exact || mode == kQsaTcFp8Exact;
}

bool ensure_device_scratch_locked(int dev, int64_t nq_need, bool capturing, DevScratch& out) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    auto& ds = registry().scratch[dev];
    if (ds.cand_ok != nullptr && ds.nq_cap >= nq_need) {
        out = ds;
        return true;
    }
    if (capturing) return false;  // Strictly never cudaMalloc inside CUDA graph capture.

    const strata::core::OnDevice on(dev);
    const int64_t alloc_nq = std::max<int64_t>(nq_need, 32);
    const size_t cand_elems = static_cast<size_t>(alloc_nq) * kQsaTcMaxGx * kKeepK;
    const size_t cnt_elems  = static_cast<size_t>(alloc_nq) * kQsaTcMaxGx;
    uint32_t* new_ok  = nullptr;
    uint32_t* new_ib  = nullptr;
    int32_t*  new_cnt = nullptr;
    if (cudaMalloc(&new_ok,  cand_elems * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&new_ib,  cand_elems * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&new_cnt, cnt_elems  * sizeof(int32_t))  != cudaSuccess) {
        if (new_ok)  (void) cudaFree(new_ok);
        if (new_ib)  (void) cudaFree(new_ib);
        if (new_cnt) (void) cudaFree(new_cnt);
        (void) cudaGetLastError();
        return false;
    }
    if (ds.cand_ok || ds.cand_ib || ds.cand_cnt) {
        (void) cudaDeviceSynchronize();
        if (ds.cand_ok)  (void) cudaFree(ds.cand_ok);
        if (ds.cand_ib)  (void) cudaFree(ds.cand_ib);
        if (ds.cand_cnt) (void) cudaFree(ds.cand_cnt);
        (void) cudaGetLastError();
    }
    ds.cand_ok  = new_ok;
    ds.cand_ib  = new_ib;
    ds.cand_cnt = new_cnt;
    ds.nq_cap   = alloc_nq;
    out = ds;
    return true;
}

bool lookup_or_create_shadow(const float* pooled, int64_t need_rows, int dev, bool is_fp8,
                             bool capturing, cudaStream_t st, ShadowEntry& out, bool& newly_created) noexcept {
    newly_created = false;
    if (pooled == nullptr || need_rows <= 0 || dev < 0 || dev >= kMaxDevs) return false;
    auto& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (auto& e : reg.shadows) {
        if (e.pooled_fp32 == pooled && e.device == dev) {
            if (e.cap_rows >= need_rows && e.is_fp8 == is_fp8) {
                out = e;
                return true;
            }
            if (capturing) return false;
            const strata::core::OnDevice on(dev);
            const size_t sc_per_row = is_fp8 ? 1u : static_cast<size_t>(kNumGrps);
            uint8_t* new_codes  = nullptr;
            float*   new_scales = nullptr;
            if (cudaMalloc(&new_codes,  static_cast<size_t>(need_rows) * kD) != cudaSuccess ||
                cudaMalloc(&new_scales, static_cast<size_t>(need_rows) * sc_per_row * sizeof(float)) != cudaSuccess) {
                if (new_codes)  (void) cudaFree(new_codes);
                if (new_scales) (void) cudaFree(new_scales);
                (void) cudaGetLastError();
                return false;
            }
            if (e.codes || e.scales) {
                (void) cudaDeviceSynchronize();
                if (e.codes)  (void) cudaFree(e.codes);
                if (e.scales) (void) cudaFree(e.scales);
                (void) cudaGetLastError();
            }
            e.codes    = new_codes;
            e.scales   = new_scales;
            e.cap_rows = need_rows;
            e.is_fp8   = is_fp8;
            out = e;
            newly_created = true;
            (void) st;
            return true;
        }
    }
    if (capturing) return false;
    const strata::core::OnDevice on(dev);
    ShadowEntry ne{};
    ne.pooled_fp32 = pooled;
    ne.device = dev;
    ne.is_fp8 = is_fp8;
    const size_t sc_per_row = is_fp8 ? 1u : static_cast<size_t>(kNumGrps);
    if (cudaMalloc(&ne.codes,  static_cast<size_t>(need_rows) * kD) != cudaSuccess ||
        cudaMalloc(&ne.scales, static_cast<size_t>(need_rows) * sc_per_row * sizeof(float)) != cudaSuccess) {
        if (ne.codes)  (void) cudaFree(ne.codes);
        if (ne.scales) (void) cudaFree(ne.scales);
        (void) cudaGetLastError();
        return false;
    }
    ne.cap_rows = need_rows;
    reg.shadows.push_back(ne);
    out = ne;
    newly_created = true;
    (void) st;
    return true;
}

bool lookup_shadow_readonly(const float* pooled, int dev, bool is_fp8, ShadowEntry& out) noexcept {
    if (pooled == nullptr) return false;
    auto& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (const auto& e : reg.shadows) {
        if (e.pooled_fp32 == pooled && e.device == dev && e.is_fp8 == is_fp8 &&
            e.codes != nullptr && e.scales != nullptr) {
            out = e;
            return true;
        }
    }
    return false;
}

void launch_quant_range(const float* pooled, uint8_t* codes, float* scales,
                        int64_t row_begin, int64_t row_count, bool is_fp8, cudaStream_t st) noexcept {
    if (row_count <= 0) return;
    const unsigned grid = static_cast<unsigned>((row_count + 7) / 8);
    if (is_fp8) {
        qsa_idx_tc_quant_range_kernel<true><<<grid, 256, 0, st>>>(pooled, codes, scales, row_begin, row_count);
    } else {
        qsa_idx_tc_quant_range_kernel<false><<<grid, 256, 0, st>>>(pooled, codes, scales, row_begin, row_count);
    }
    (void) cudaGetLastError();
}

int choose_gx(int64_t max_blocks, int n_pairs) noexcept {
    // Fixed solely from graph-constant (max_blocks, n_pairs) for 100% CUDA-Graph capture safety.
    int gx = 16;
    if (n_pairs <= 2)       gx = 32;
    else if (n_pairs <= 8)  gx = 16;
    else                    gx = 8;
    const int max_useful = static_cast<int>(std::max<int64_t>(1, (max_blocks + 127) / 128));
    gx = std::min(gx, std::min(kQsaTcMaxGx, max_useful));
    return std::max(1, gx);
}

bool launch_fused_tc_select(const QsaTcPairDesc& desc, const float* q_idx, const int32_t* steps,
                            int64_t nq, int64_t max_blocks, int64_t cap,
                            int32_t* ids, int dev, bool is_fp8, bool capturing, cudaStream_t st) noexcept {
    if (desc.n_pairs <= 0 || nq <= 0 || nq > kQsaTcMaxQueries || max_blocks <= 0) return false;
    DevScratch ds{};
    {
        std::lock_guard<std::mutex> lk(registry().mu);
        if (!ensure_device_scratch_locked(dev, nq, capturing, ds)) return false;
    }

    const int G_x = choose_gx(max_blocks, desc.n_pairs);
    const dim3 grid1(static_cast<unsigned>(G_x), static_cast<unsigned>(desc.n_pairs));
    if (is_fp8) {
        qsa_idx_tc_score_bitonic_kernel<true><<<grid1, 128, 0, st>>>(
            desc, q_idx, steps, max_blocks, ds.cand_ok, ds.cand_ib, ds.cand_cnt);
    } else {
        qsa_idx_tc_score_bitonic_kernel<false><<<grid1, 128, 0, st>>>(
            desc, q_idx, steps, max_blocks, ds.cand_ok, ds.cand_ib, ds.cand_cnt);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    if (use_exact_rescore()) {
        qsa_idx_tc_merge_emit_kernel<true><<<static_cast<unsigned>(nq), 256, 0, st>>>(
            desc, q_idx, steps, cap, G_x, ds.cand_ok, ds.cand_ib, ds.cand_cnt, ids);
    } else {
        qsa_idx_tc_merge_emit_kernel<false><<<static_cast<unsigned>(nq), 256, 0, st>>>(
            desc, q_idx, steps, cap, G_x, ds.cand_ok, ds.cand_ib, ds.cand_cnt, ids);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

// =================================================================================================
// Public Sidecar Entry Points
// =================================================================================================

int qsa_indexer_tc_mode() noexcept {
    return strata::agx::env().qsa_indexer_tc;
}

bool qsa_indexer_tc_enabled() noexcept {
    return qsa_indexer_tc_mode() != kQsaTcOff;
}

bool qsa_indexer_tc_prepare_scratch(int device, int64_t nq_cap, int64_t max_blocks) noexcept {
    (void) max_blocks;
    if (!qsa_indexer_tc_enabled() || device < 0 || device >= kMaxDevs) return true;
    int prev = -1;
    (void) cudaGetDevice(&prev);
    if (cudaSetDevice(device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    (void) query_device_cc(device);
    DevScratch ds{};
    bool ok = false;
    {
        std::lock_guard<std::mutex> lk(registry().mu);
        ok = ensure_device_scratch_locked(device, std::max<int64_t>(nq_cap, 32), false, ds);
    }
    if (prev >= 0 && prev != device) (void) cudaSetDevice(prev);
    return ok;
}

void qsa_indexer_tc_release_device(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return;
    auto& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto& ds = reg.scratch[device];
    bool has_any = (ds.cand_ok != nullptr || ds.cand_ib != nullptr || ds.cand_cnt != nullptr);
    if (!has_any) {
        for (const auto& sh : reg.shadows) {
            if (sh.device == device && (sh.codes != nullptr || sh.scales != nullptr)) {
                has_any = true;
                break;
            }
        }
    }
    if (!has_any) {
        ds.nq_cap = 0;
        return;
    }

    const strata::core::OnDevice on(device);
    (void) cudaDeviceSynchronize();
    if (ds.cand_ok)  (void) cudaFree(ds.cand_ok);
    if (ds.cand_ib)  (void) cudaFree(ds.cand_ib);
    if (ds.cand_cnt) (void) cudaFree(ds.cand_cnt);
    ds.cand_ok = nullptr; ds.cand_ib = nullptr; ds.cand_cnt = nullptr; ds.nq_cap = 0;

    for (size_t i = 0; i < reg.shadows.size(); ) {
        if (reg.shadows[i].device == device) {
            if (reg.shadows[i].codes)  (void) cudaFree(reg.shadows[i].codes);
            if (reg.shadows[i].scales) (void) cudaFree(reg.shadows[i].scales);
            reg.shadows[i] = reg.shadows.back();
            reg.shadows.pop_back();
        } else {
            ++i;
        }
    }
    (void) cudaGetLastError();
}

void qsa_indexer_tc_release_pooled(const float* pooled) noexcept {
    vulcan_qsa_s4_release_pooled(pooled);
    if (pooled == nullptr) return;
    auto& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (size_t i = 0; i < reg.shadows.size(); ) {
        if (reg.shadows[i].pooled_fp32 == pooled) {
            const int sh_dev = reg.shadows[i].device;
            const strata::core::OnDevice on(sh_dev);
            (void) cudaDeviceSynchronize();
            if (reg.shadows[i].codes)  (void) cudaFree(reg.shadows[i].codes);
            if (reg.shadows[i].scales) (void) cudaFree(reg.shadows[i].scales);
            (void) cudaGetLastError();
            reg.shadows[i] = reg.shadows.back();
            reg.shadows.pop_back();
        } else {
            ++i;
        }
    }
}

void qsa_indexer_tc_on_zero_pooled(const float* pooled, void* stream) noexcept {
    if (env().qsa_indexer_tc_zeroshadow == kQsaZsOff && env().vulcan_qsa_coarse_s4 > 0) {
        vulcan_qsa_s4_on_zero_pooled(pooled, stream);
    }
    if (!qsa_indexer_tc_enabled() || pooled == nullptr) return;
    auto& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    int cur_dev = -1;
    (void) cudaGetDevice(&cur_dev);
    for (const auto& e : reg.shadows) {
        if (e.pooled_fp32 == pooled && e.codes != nullptr && e.scales != nullptr && e.cap_rows > 0) {
            if (cs != nullptr && cur_dev >= 0 && e.device != cur_dev) continue;
            const strata::core::OnDevice on(e.device);
            const size_t sc_per_row = e.is_fp8 ? 1u : static_cast<size_t>(kNumGrps);
            (void) cudaMemsetAsync(e.codes, 0, static_cast<size_t>(e.cap_rows) * kD, cs);
            (void) cudaMemsetAsync(e.scales, 0, static_cast<size_t>(e.cap_rows) * sc_per_row * sizeof(float), cs);
            (void) cudaGetLastError();
            return;
        }
    }
}

void qsa_indexer_tc_on_resync_pooled(const float* pooled, int64_t row_begin, int64_t row_count,
                                     void* stream, bool sync_stream) noexcept {
    if (env().qsa_indexer_tc_zeroshadow == kQsaZsOff && env().vulcan_qsa_coarse_s4 > 0) {
        vulcan_qsa_s4_on_resync_pooled(pooled, row_begin, row_count, stream, sync_stream);
    }
    if (!qsa_indexer_tc_enabled() || !ptr_aligned16(pooled) || row_begin < 0 || row_count <= 0) return;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    int cur_dev = -1;
    (void) cudaGetDevice(&cur_dev);
    int target_dev = -1;
    {
        auto& reg = registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        for (const auto& e : reg.shadows) {
            if (e.pooled_fp32 == pooled && e.codes != nullptr && e.scales != nullptr && e.cap_rows > 0) {
                if (cs != nullptr && cur_dev >= 0 && e.device != cur_dev) continue;
                const int64_t count = std::min(row_count, e.cap_rows - row_begin);
                if (count <= 0) return;
                const strata::core::OnDevice on(e.device);
                launch_quant_range(pooled, e.codes, e.scales, row_begin, count, e.is_fp8, cs);
                target_dev = e.device;
                break;
            }
        }
    }
    if (target_dev >= 0 && sync_stream && !stream_is_capturing(cs)) {
        const strata::core::OnDevice on(target_dev);
        (void) cudaStreamSynchronize(cs);
        (void) cudaGetLastError();
    }
}

void qsa_indexer_tc_on_append_steps(const int32_t* relative_pos_device, int pos_stride, int n_steps,
                                    const strata::kernels::QsaIndexerBuffers& b, int64_t max_cells,
                                    void* stream) noexcept {
    if (env().qsa_indexer_tc_zeroshadow == kQsaZsOff && env().vulcan_qsa_coarse_s4 > 0) {
        vulcan_qsa_s4_on_append_steps(relative_pos_device, pos_stride, n_steps, b, max_cells, stream);
    }
    if (!qsa_indexer_tc_enabled() || !ptr_aligned16(b.pooled) || b.page_table != nullptr || n_steps <= 0 || stream == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(st);
    const bool is_fp8 = use_fp8_for_device(dev);
    const int64_t cap_rows = max_cells / kR + 1;
    ShadowEntry sh{};
    bool created = false;
    if (!lookup_or_create_shadow(b.pooled, cap_rows, dev, is_fp8, capturing, st, sh, created)) return;
    if (created && !capturing) {
        launch_quant_range(b.pooled, sh.codes, sh.scales, 0, sh.cap_rows, is_fp8, st);
        return;
    }
    if (is_fp8) {
        qsa_idx_tc_quant_steps_kernel<true><<<1, 32, 0, st>>>(
            b.pooled, sh.codes, sh.scales, relative_pos_device, pos_stride, n_steps, max_cells, sh.cap_rows);
    } else {
        qsa_idx_tc_quant_steps_kernel<false><<<1, 32, 0, st>>>(
            b.pooled, sh.codes, sh.scales, relative_pos_device, pos_stride, n_steps, max_cells, sh.cap_rows);
    }
    (void) cudaGetLastError();
}

void qsa_indexer_tc_on_append_batch(int64_t n, int64_t p0,
                                    const strata::kernels::QsaIndexerBuffers& b, int64_t max_cells,
                                    void* stream) noexcept {
    if (env().qsa_indexer_tc_zeroshadow == kQsaZsOff && env().vulcan_qsa_coarse_s4 > 0) {
        vulcan_qsa_s4_on_append_batch(n, p0, b, max_cells, stream);
    }
    if (!qsa_indexer_tc_enabled() || !ptr_aligned16(b.pooled) || b.page_table != nullptr || n <= 0 || stream == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(st);
    const bool is_fp8 = use_fp8_for_device(dev);
    const int64_t cap_rows = max_cells / kR + 1;
    ShadowEntry sh{};
    bool created = false;
    if (!lookup_or_create_shadow(b.pooled, cap_rows, dev, is_fp8, capturing, st, sh, created)) return;
    if (created && !capturing) {
        launch_quant_range(b.pooled, sh.codes, sh.scales, 0, sh.cap_rows, is_fp8, st);
        return;
    }
    if (p0 == 0) {
        launch_quant_range(b.pooled, sh.codes, sh.scales, 0, 1, is_fp8, st);
    }
    const int64_t first = (p0 <= kR - 1) ? 0 : (p0 - (kR - 1) + kR - 1) / kR;
    const int64_t hi    = (p0 + n - 1 >= kR - 1) ? (p0 + n - 1 - (kR - 1)) / kR : -1;
    if (hi >= first) {
        const int64_t count = std::min(hi - first + 1, sh.cap_rows - first);
        if (count > 0) launch_quant_range(b.pooled, sh.codes, sh.scales, first, count, is_fp8, st);
    }
}

void qsa_indexer_tc_on_append_groups(const int32_t* pos, int pos_stride,
                                     const strata::kernels::QsaIndexerAppendGroups& groups,
                                     void* stream) noexcept {
    if (env().qsa_indexer_tc_zeroshadow == kQsaZsOff && env().vulcan_qsa_coarse_s4 > 0) {
        vulcan_qsa_s4_on_append_groups(pos, pos_stride, groups, stream);
    }
    if (!qsa_indexer_tc_enabled() || groups.ng <= 0 || stream == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(st);
    const bool is_fp8 = use_fp8_for_device(dev);
    QsaTcQuantGroupArgs qargs{};
    for (int i = 0; i < groups.ng && qargs.ng < 32; ++i) {
        const auto& g = groups.group[i];
        if (!ptr_aligned16(g.buffers.pooled) || g.buffers.page_table != nullptr) continue;
        ShadowEntry sh{};
        bool created = false;
        if (!lookup_or_create_shadow(g.buffers.pooled, g.max_cells / kR + 1, dev, is_fp8, capturing, st, sh, created)) continue;
        if (created && !capturing) {
            launch_quant_range(g.buffers.pooled, sh.codes, sh.scales, 0, sh.cap_rows, is_fp8, st);
            continue;
        }
        const int k = qargs.ng++;
        qargs.pooled[k]    = g.buffers.pooled;
        qargs.codes[k]     = sh.codes;
        qargs.scales[k]    = sh.scales;
        qargs.pos_ptr[k]   = g.pos_ptr;
        qargs.first[k]     = g.first;
        qargs.ntok[k]      = g.ntok;
        qargs.max_cells[k] = static_cast<int>(g.max_cells);
        qargs.cap_rows[k]  = static_cast<int>(sh.cap_rows);
    }
    if (qargs.ng <= 0) return;
    if (is_fp8) {
        qsa_idx_tc_quant_groups_kernel<true><<<static_cast<unsigned>(qargs.ng), 32, 0, st>>>(qargs, pos, pos_stride);
    } else {
        qsa_idx_tc_quant_groups_kernel<false><<<static_cast<unsigned>(qargs.ng), 32, 0, st>>>(qargs, pos, pos_stride);
    }
    (void) cudaGetLastError();
}

void qsa_indexer_tc_on_commit_groups(const strata::kernels::QsaIndexerCommitGroups& groups,
                                     void* stream) noexcept {
    if (env().qsa_indexer_tc_zeroshadow == kQsaZsOff && env().vulcan_qsa_coarse_s4 > 0) {
        vulcan_qsa_s4_on_commit_groups(groups, stream);
    }
    if (!qsa_indexer_tc_enabled() || groups.ng <= 0 || stream == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(st);
    const bool is_fp8 = use_fp8_for_device(dev);
    QsaTcQuantGroupArgs qargs{};
    for (int i = 0; i < groups.ng && qargs.ng < 32; ++i) {
        const auto& g = groups.group[i];
        if (!ptr_aligned16(g.buffers.pooled) || g.buffers.page_table != nullptr) continue;
        ShadowEntry sh{};
        bool created = false;
        if (!lookup_or_create_shadow(g.buffers.pooled, static_cast<int64_t>(g.max_cells) / kR + 1, dev, is_fp8, capturing, st, sh, created)) continue;
        if (created && !capturing) {
            launch_quant_range(g.buffers.pooled, sh.codes, sh.scales, 0, sh.cap_rows, is_fp8, st);
            continue;
        }
        const int k = qargs.ng++;
        qargs.pooled[k]    = g.buffers.pooled;
        qargs.codes[k]     = sh.codes;
        qargs.scales[k]    = sh.scales;
        qargs.pos_ptr[k]   = g.pos;
        qargs.first[k]     = 0;
        qargs.ntok[k]      = g.ntok;
        qargs.max_cells[k] = g.max_cells;
        qargs.cap_rows[k]  = static_cast<int>(sh.cap_rows);
    }
    if (qargs.ng <= 0) return;
    if (is_fp8) {
        qsa_idx_tc_quant_groups_kernel<true><<<static_cast<unsigned>(qargs.ng), 32, 0, st>>>(qargs, nullptr, 1);
    } else {
        qsa_idx_tc_quant_groups_kernel<false><<<static_cast<unsigned>(qargs.ng), 32, 0, st>>>(qargs, nullptr, 1);
    }
    (void) cudaGetLastError();
}

void qsa_indexer_tc_on_append_layers(const int32_t* relative_pos_device, int pos_stride, int n_steps,
                                     const strata::kernels::QsaIndexerLayers& layers, int n_layers,
                                     int64_t max_cells, void* stream) noexcept {
    if (env().qsa_indexer_tc_zeroshadow == kQsaZsOff && env().vulcan_qsa_coarse_s4 > 0) {
        vulcan_qsa_s4_on_append_layers(relative_pos_device, pos_stride, n_steps, layers, n_layers, max_cells, stream);
    }
    if (!qsa_indexer_tc_enabled() || n_layers <= 0 || n_steps <= 0 || stream == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(st);
    const bool is_fp8 = use_fp8_for_device(dev);
    QsaTcQuantGroupArgs qargs{};
    for (int i = 0; i < n_layers && qargs.ng < 32; ++i) {
        if (!ptr_aligned16(layers.pooled[i]) || layers.page_table[i] != nullptr) continue;
        ShadowEntry sh{};
        bool created = false;
        if (!lookup_or_create_shadow(layers.pooled[i], max_cells / kR + 1, dev, is_fp8, capturing, st, sh, created)) continue;
        if (created && !capturing) {
            launch_quant_range(layers.pooled[i], sh.codes, sh.scales, 0, sh.cap_rows, is_fp8, st);
            continue;
        }
        const int k = qargs.ng++;
        qargs.pooled[k]    = layers.pooled[i];
        qargs.codes[k]     = sh.codes;
        qargs.scales[k]    = sh.scales;
        qargs.pos_ptr[k]   = nullptr;
        qargs.first[k]     = 0;
        qargs.ntok[k]      = n_steps;
        qargs.max_cells[k] = static_cast<int>(max_cells);
        qargs.cap_rows[k]  = static_cast<int>(sh.cap_rows);
    }
    if (qargs.ng <= 0) return;
    if (is_fp8) {
        qsa_idx_tc_quant_groups_kernel<true><<<static_cast<unsigned>(qargs.ng), 32, 0, st>>>(qargs, relative_pos_device, pos_stride);
    } else {
        qsa_idx_tc_quant_groups_kernel<false><<<static_cast<unsigned>(qargs.ng), 32, 0, st>>>(qargs, relative_pos_device, pos_stride);
    }
    (void) cudaGetLastError();
}

bool try_qsa_indexer_tc_select_single(const float* pooled, const float* dead, const float* q_idx,
                                      const int32_t* steps, int64_t nq, int64_t max_blocks,
                                      int64_t cap, const strata::kernels::QsaShapes& s,
                                      int32_t* ids, void* stream) noexcept {
    if (!qsa_indexer_tc_enabled()) return false;
    if (!ptr_aligned16(pooled) || !ptr_aligned16(dead) || !ptr_aligned16(q_idx) || steps == nullptr || ids == nullptr || stream == nullptr) return false;
    if (nq <= 0 || nq > kQsaTcMaxQueries || max_blocks <= 0) return false;
    if (s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR || s.idx_top_k != kQsaTcTopKCells) return false;
    if (cap < kQsaTcMaxWidth) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (query_device_cc(dev) < 80) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(st);
    const bool is_fp8 = use_fp8_for_device(dev);

    ShadowEntry sh{};
    bool created = false;
    if (capturing) {
        if (!lookup_shadow_readonly(pooled, dev, is_fp8, sh) || sh.cap_rows < max_blocks) return false;
    } else {
        if (!lookup_or_create_shadow(pooled, max_blocks, dev, is_fp8, false, st, sh, created)) return false;
        if (created) launch_quant_range(pooled, sh.codes, sh.scales, 0, sh.cap_rows, is_fp8, st);
    }

    QsaTcPairDesc desc{};
    for (int q = 0; q < static_cast<int>(nq); q += 2) {
        if (desc.n_pairs >= kQsaTcMaxPairs) return false;
        const int p = desc.n_pairs++;
        desc.pooled_fp32[p] = pooled;
        desc.codes[p]       = sh.codes;
        desc.scales[p]      = sh.scales;
        desc.dead[p]        = dead;
        desc.q0[p]          = static_cast<int16_t>(q);
        desc.q1[p]          = (q + 1 < static_cast<int>(nq)) ? static_cast<int16_t>(q + 1) : static_cast<int16_t>(-1);
    }
    return launch_fused_tc_select(desc, q_idx, steps, nq, max_blocks, cap, ids, dev, is_fp8, capturing, st);
}

bool try_qsa_indexer_tc_select_groups(const strata::kernels::QsaScoreGroups& groups, const float* q_idx,
                                      const int32_t* steps, int64_t max_blocks, int64_t cap,
                                      const strata::kernels::QsaShapes& s,
                                      int32_t* ids, void* stream) noexcept {
    if (!qsa_indexer_tc_enabled()) return false;
    if (groups.ng <= 0 || !ptr_aligned16(q_idx) || steps == nullptr || ids == nullptr || stream == nullptr) return false;
    if (s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR || s.idx_top_k != kQsaTcTopKCells) return false;
    if (cap < kQsaTcMaxWidth) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (query_device_cc(dev) < 80) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(st);
    const bool is_fp8 = use_fp8_for_device(dev);

    QsaTcPairDesc desc{};
    int64_t total_nq = 0;
    bool covered[kQsaTcMaxQueries] = {};
    int64_t covered_cnt = 0;
    for (int g = 0; g < groups.ng; ++g) {
        const float* pooled = groups.pooled[g];
        const float* dead   = groups.dead[g];
        const int first     = groups.first[g];
        const int ntok      = groups.ntok[g];
        if (!ptr_aligned16(pooled) || !ptr_aligned16(dead) || first < 0 || ntok <= 0) return false;
        if (static_cast<int64_t>(first) + static_cast<int64_t>(ntok) > kQsaTcMaxQueries) return false;
        total_nq = std::max<int64_t>(total_nq, static_cast<int64_t>(first + ntok));
        for (int q = first; q < first + ntok; ++q) {
            if (covered[q]) return false;
            covered[q] = true;
            ++covered_cnt;
        }

        ShadowEntry sh{};
        bool created = false;
        if (capturing) {
            if (!lookup_shadow_readonly(pooled, dev, is_fp8, sh) || sh.cap_rows < max_blocks) return false;
        } else {
            if (!lookup_or_create_shadow(pooled, max_blocks, dev, is_fp8, false, st, sh, created)) return false;
            if (created) launch_quant_range(pooled, sh.codes, sh.scales, 0, sh.cap_rows, is_fp8, st);
        }

        for (int off = 0; off < ntok; off += 2) {
            if (desc.n_pairs >= kQsaTcMaxPairs) return false;
            const int p = desc.n_pairs++;
            desc.pooled_fp32[p] = pooled;
            desc.codes[p]       = sh.codes;
            desc.scales[p]      = sh.scales;
            desc.dead[p]        = dead;
            desc.q0[p]          = static_cast<int16_t>(first + off);
            desc.q1[p]          = (off + 1 < ntok) ? static_cast<int16_t>(first + off + 1) : static_cast<int16_t>(-1);
        }
    }
    if (total_nq <= 0 || covered_cnt != total_nq) return false;
    return launch_fused_tc_select(desc, q_idx, steps, total_nq, max_blocks, cap, ids, dev, is_fp8, capturing, st);
}

bool try_qsa_indexer_tc_select_slots(const float* const* pooled, const float* const* dead,
                                     const float* q_idx, const int32_t* steps, int64_t nq,
                                     int64_t max_blocks, int64_t cap, const strata::kernels::QsaShapes& s,
                                     int32_t* ids, void* stream) noexcept {
    if (!qsa_indexer_tc_enabled()) return false;
    if (pooled == nullptr || dead == nullptr || !ptr_aligned16(q_idx) || steps == nullptr || ids == nullptr || stream == nullptr) return false;
    if (nq <= 0 || nq > kQsaTcMaxQueries || max_blocks <= 0) return false;
    if (s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR || s.idx_top_k != kQsaTcTopKCells) return false;
    if (cap < kQsaTcMaxWidth) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (query_device_cc(dev) < 80) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(st);
    const bool is_fp8 = use_fp8_for_device(dev);

    // Group adjacent rows sharing the same slot pointer into 2-query pairs for 2x key reuse.
    QsaTcPairDesc desc{};
    for (int i = 0; i < static_cast<int>(nq); ) {
        const float* p_i = pooled[i];
        const float* d_i = dead[i];
        if (!ptr_aligned16(p_i) || !ptr_aligned16(d_i)) return false;
        ShadowEntry sh{};
        bool created = false;
        if (capturing) {
            if (!lookup_shadow_readonly(p_i, dev, is_fp8, sh) || sh.cap_rows < max_blocks) return false;
        } else {
            if (!lookup_or_create_shadow(p_i, max_blocks, dev, is_fp8, false, st, sh, created)) return false;
            if (created) launch_quant_range(p_i, sh.codes, sh.scales, 0, sh.cap_rows, is_fp8, st);
        }
        if (desc.n_pairs >= kQsaTcMaxPairs) return false;
        const int pair = desc.n_pairs++;
        desc.pooled_fp32[pair] = p_i;
        desc.codes[pair]       = sh.codes;
        desc.scales[pair]      = sh.scales;
        desc.dead[pair]        = d_i;
        desc.q0[pair]          = static_cast<int16_t>(i);
        if (i + 1 < static_cast<int>(nq) && pooled[i + 1] == p_i && dead[i + 1] == d_i) {
            desc.q1[pair] = static_cast<int16_t>(i + 1);
            i += 2;
        } else {
            desc.q1[pair] = static_cast<int16_t>(-1);
            i += 1;
        }
    }
    return launch_fused_tc_select(desc, q_idx, steps, nq, max_blocks, cap, ids, dev, is_fp8, capturing, st);
}

}  // namespace strata::agx::cuda
